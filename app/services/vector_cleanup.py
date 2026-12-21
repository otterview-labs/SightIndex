"""Bounded orphan reconciliation. SQL evidence is retained until remote delete succeeds."""

from datetime import datetime, timedelta

from sqlalchemy import String, cast, delete, or_, select
from sqlalchemy.exc import IntegrityError

from app.models.media import Image, PersonCrop
from app.models.vector_cleanup import VectorCleanupJob
from app.models.vectors import VLEmbedding
from app.services.vector_index import MilvusVectorIndex


class VectorCleanupService:
    def __init__(self, db, settings, index=None):
        self.db, self.settings = db, settings
        self.index = index or MilvusVectorIndex(settings)

    def _exists(self, target, object_id):
        record = Image if target in {"image", "mobileclip_image"} else PersonCrop
        return self.db.get(record, object_id) is not None

    def _stage(self, target, object_id, collection):
        existing = self.db.scalar(
            select(VectorCleanupJob).where(
                VectorCleanupJob.collection_name == collection,
                VectorCleanupJob.object_type == target,
                VectorCleanupJob.object_id == object_id,
            )
        )
        if existing:
            return
        try:
            with self.db.begin_nested():
                self.db.add(
                    VectorCleanupJob(
                        collection_name=collection, object_type=target, object_id=object_id
                    )
                )
                self.db.flush()
        except IntegrityError:
            pass

    def reconcile(self, *, limit=100, collection=None, offset=0, uuid_prefix=""):
        """Visit one bounded SQL page plus one external collection page.

        Caller advances offset for live-heavy collections and resets after a completed sweep.
        Deletions can shift offsets, so repeat sweeps eventually revisit skipped positions.
        """
        limit = max(1, min(limit, 500))
        if not 0 <= offset <= 16000:
            raise ValueError("offset must be between 0 and 16000")
        removed = 0
        import re

        if re.fullmatch(r"[0-9a-f-]{0,36}", uuid_prefix) is None:
            raise ValueError("Invalid UUID prefix")
        stmt = select(VLEmbedding).order_by(VLEmbedding.id)
        if uuid_prefix:
            stmt = stmt.where(cast(VLEmbedding.object_id, String).like(uuid_prefix + "%"))
        markers = list(self.db.scalars(stmt.offset(offset).limit(limit)))
        for marker in markers:
            target = marker.object_type.split("@", 1)[0]
            if target not in {
                "image",
                "person_crop",
                "reid_person_crop",
                "mobileclip_image",
                "mobileclip_person_crop",
            }:
                continue
            if self._exists(target, marker.object_id):
                continue
            if target.startswith("mobileclip_"):
                self.db.delete(marker)
                removed += 1
            else:
                name = self.index._collection_name(target)
                if target == "reid_person_crop":
                    parts = marker.embedding_model.split("|")
                    if len(parts) >= 6 and self.index._cleanup_collection_allowed(target, parts[5]):
                        name = parts[5]
                self._stage(target, marker.object_id, name)
        self.db.commit()
        external_error = None
        inventory = {}
        scanned = 0
        if self.settings.milvus_enabled:
            try:
                inventory = self.index.managed_cleanup_collections()
                name = collection or next(iter(sorted(inventory)), None)
                if name is not None:
                    if name not in inventory:
                        raise ValueError("collection is outside the configured namespace")
                    target = inventory[name]
                    ids = self.index.cleanup_object_ids(
                        target, name, limit=limit, offset=offset, uuid_prefix=uuid_prefix
                    )
                    scanned = len(ids)
                    for object_id in ids:
                        if not self._exists(target, object_id):
                            self._stage(target, object_id, name)
                    self.db.commit()
            except Exception as exc:
                self.db.rollback()
                external_error = str(exc)[:500]
        return {
            "sql_markers_scanned": len(markers),
            "mobileclip_orphans_removed": removed,
            "external_records_scanned": scanned,
            "collections": inventory,
            "next_offset": offset + limit,
            "uuid_prefix": uuid_prefix,
            "external_error": external_error,
        }

    def drain(self, *, limit=100, now=None):
        now = now or datetime.now().replace(tzinfo=None)
        jobs = list(
            self.db.scalars(
                select(VectorCleanupJob)
                .where(
                    or_(
                        VectorCleanupJob.next_run_at.is_(None), VectorCleanupJob.next_run_at <= now
                    ),
                )
                .order_by(VectorCleanupJob.created_at)
                .limit(max(1, min(limit, 500)))
            )
        )
        result = {"deleted": 0, "retry": 0, "cancelled": 0}
        for job in jobs:
            # Re-check source immediately before touching the external store.
            if self._exists(job.object_type, job.object_id):
                self.db.delete(job)
                self.db.commit()
                result["cancelled"] += 1
                continue
            try:
                self.index.delete_object_ids(
                    job.object_type, [job.object_id], collection_name=job.collection_name
                )
                self.db.expire_all()
                if not self._exists(job.object_type, job.object_id):
                    self.db.execute(
                        delete(VLEmbedding).where(
                            VLEmbedding.object_type == job.object_type,
                            VLEmbedding.object_id == job.object_id,
                        )
                    )
                self.db.delete(job)
                self.db.commit()
                result["deleted"] += 1
            except Exception as exc:
                self.db.rollback()
                job = self.db.get(VectorCleanupJob, job.id)
                if job is None:
                    continue
                job.attempts += 1
                job.last_error = str(exc)[:1000]
                job.next_run_at = now + timedelta(seconds=min(3600, 2 ** min(job.attempts, 12)))
                self.db.commit()
                result["retry"] += 1
        return result

"""No real Milvus calls: verify durable orphan evidence and exact-ID cleanup retries."""

import uuid
from datetime import datetime, timedelta

from sqlalchemy import select
from test_mobileclip_incremental import runtime as runtime_fixture
from test_mobileclip_incremental import seed

runtime = runtime_fixture


class Index:
    def __init__(self):
        self.failed = True
        self.deleted = []
        self.external_ids = []

    def _collection_name(self, target):
        return target + "_owned"

    def _cleanup_collection_allowed(self, target, name):
        return name == self._collection_name(target)

    def managed_cleanup_collections(self):
        return {"reid_person_crop_owned": "reid_person_crop"}

    def cleanup_object_ids(self, target, collection, **kwargs):
        return self.external_ids

    def delete_object_ids(self, target, ids, **kwargs):
        if self.failed:
            raise RuntimeError("synthetic Milvus failure")
        self.deleted.extend(ids)


def test_orphan_remote_failure_keeps_marker_and_success_clears_it(runtime):
    from app.models.vector_cleanup import VectorCleanupJob
    from app.models.vectors import VLEmbedding
    from app.services.vector_cleanup import VectorCleanupService

    _, sessions, settings, _ = runtime
    key = uuid.uuid4()
    index = Index()
    with sessions() as db:
        marker = VLEmbedding(
            object_type="reid_person_crop",
            object_id=key,
            embedding_model="legacy",
            embedding_dim=4096,
        )
        db.add(marker)
        db.commit()
        service = VectorCleanupService(db, settings, index)
        service.reconcile()
        now = datetime(2026, 12, 2)
        assert service.drain(now=now)["retry"] == 1
        assert db.get(VLEmbedding, marker.id) is not None
        job = db.scalar(select(VectorCleanupJob))
        assert job.attempts == 1 and "synthetic" in job.last_error
        index.failed = False
        assert service.drain(now=now + timedelta(seconds=3))["deleted"] == 1
        assert db.scalar(select(VectorCleanupJob)) is None
        assert db.scalar(select(VLEmbedding)) is None
        assert index.deleted == [key]


def test_mobileclip_versioned_orphans_deleted_but_live_vector_retained(runtime):
    from app.models.vectors import VLEmbedding
    from app.services.vector_cleanup import VectorCleanupService

    _, sessions, settings, _ = runtime
    live = seed(runtime, 1)[0]
    with sessions() as db:
        for target, key in (
            ("mobileclip_image@checkpoint-a", uuid.uuid4()),
            ("mobileclip_person_crop@checkpoint-b", uuid.uuid4()),
            ("mobileclip_image@checkpoint-c", live),
        ):
            db.add(
                VLEmbedding(
                    object_type=target,
                    object_id=key,
                    embedding_model="model",
                    embedding_dim=512,
                    embedding=[1.0],
                )
            )
        db.commit()
        report = VectorCleanupService(db, settings, Index()).reconcile()
        assert report["mobileclip_orphans_removed"] == 2
        assert [row.object_id for row in db.scalars(select(VLEmbedding))] == [live]


def test_external_only_orphans_and_live_sources_are_rechecked(runtime):
    from app.models.media import PersonCrop
    from app.models.vector_cleanup import VectorCleanupJob
    from app.services.vector_cleanup import VectorCleanupService

    _, sessions, settings, _ = runtime
    image_id = seed(runtime, 1)[0]
    missing = uuid.uuid4()
    index = Index()
    index.external_ids = [missing]
    with sessions() as db:
        service = VectorCleanupService(
            db, settings.model_copy(update={"milvus_enabled": True}), index
        )
        report = service.reconcile()
        assert report["external_records_scanned"] == 1
        # A source restored before deletion cancels the job instead of deleting its vector.
        db.add(PersonCrop(id=missing, image_id=image_id, crop_url="/data/frame0.png", bbox={}))
        db.commit()
        assert service.drain()["cancelled"] == 1
        assert db.scalar(select(VectorCleanupJob)) is None
        assert index.deleted == []


def test_exact_delete_rejects_foreign_namespace_before_network(runtime):
    import pytest

    from app.services.vector_index import MilvusVectorIndex, VectorIndexError

    _, _, settings, _ = runtime
    index = MilvusVectorIndex(settings)
    with pytest.raises(VectorIndexError, match="outside"):
        index.delete_object_ids(
            "reid_person_crop", [uuid.uuid4()], collection_name="foreign_all_people"
        )
    stored = settings.model_copy(update={"reid_crop_mode": "stored"})
    native = settings.model_copy(update={"reid_crop_mode": "native"})
    from app.services.index_identity import milvus_collection_name

    assert index._cleanup_collection_allowed(
        "reid_person_crop", milvus_collection_name(stored, "reid_person_crop")
    )
    assert index._cleanup_collection_allowed(
        "reid_person_crop", milvus_collection_name(native, "reid_person_crop")
    )

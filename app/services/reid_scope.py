"""Retrieve independently within each eligible camera using the active ReID space."""

from __future__ import annotations

import uuid
from collections import defaultdict
from heapq import nlargest
from itertools import groupby, islice, zip_longest
from typing import TYPE_CHECKING

from sqlalchemy import func, select

from app.models.media import Image, PersonCrop
from app.models.vectors import VLEmbedding
from app.schemas.media import SearchFilters
from app.services.reid_index import REID_OBJECT_TYPE, ReidMatch
from app.services.time_utils import database_search_filters

if TYPE_CHECKING:
    from app.services.reid_index import ReidIndexService


def search_camera_gallery(
    service: ReidIndexService,
    crops,
    limit: int,
    filters: SearchFilters,
    *,
    exclude_camera: uuid.UUID | None = None,
    query_path=None,
):
    """Use SQL camera/time metadata, including for existing, metadata-free Milvus collections."""
    filters = database_search_filters(filters, service.settings, service.db.get_bind().dialect.name)
    camera = func.coalesce(PersonCrop.camera_id, Image.camera_id)
    timestamp = func.coalesce(PersonCrop.captured_at, Image.captured_at)
    stmt = (
        select(camera, PersonCrop.id)
        .select_from(PersonCrop)
        .join(Image, Image.id == PersonCrop.image_id)
        .join(VLEmbedding, VLEmbedding.object_id == PersonCrop.id)
        .where(
            VLEmbedding.object_type == REID_OBJECT_TYPE,
            VLEmbedding.embedding_model == service.fingerprint,
            VLEmbedding.embedding_dim == service.settings.reid_embedding_dim,
        )
    )
    if exclude_camera is not None:
        stmt = stmt.where(camera != exclude_camera)
    if filters.camera_id is not None:
        stmt = stmt.where(camera == filters.camera_id)
    if filters.start_time is not None:
        stmt = stmt.where(timestamp >= filters.start_time)
    if filters.end_time is not None:
        stmt = stmt.where(timestamp <= filters.end_time)
    if crops:
        stmt = stmt.where(PersonCrop.id.not_in([c.id for c in crops]))
    # Fetch existing query vectors once. Encode only missing crop vectors.
    vectors = (
        service.crop_vectors(crops)
        if query_path is None
        else [service.reid.embed_image(query_path)]
    )
    if not vectors:
        return []
    denom = min(len(vectors), service.settings.reid_gallery_top_k)
    by_camera = []
    camera_rows = service.db.execute(
        stmt.order_by(camera, PersonCrop.id).execution_options(yield_per=512)
    )
    try:
        for _, members in groupby(camera_rows, key=lambda row: row[0]):
            # Merge each query's top hits across batches before combining gallery votes.
            winners = [[] for _ in vectors]
            while batch := list(islice(members, 512)):
                ids = [row[1] for row in batch]
                for j, vector in enumerate(vectors):
                    hits = service.index.search_vector_for_objects(
                        REID_OBJECT_TYPE, vector, min(limit, len(ids)), ids
                    )
                    winners[j] = nlargest(limit, [*winners[j], *hits], key=lambda h: h.score)
            votes = defaultdict(list)
            for ranked in winners:
                for hit in ranked:
                    votes[hit.object_id].append(hit.score)
            ranked = [
                ReidMatch(crop_id=cid, score=sum(nlargest(denom, scores)) / denom)
                for cid, scores in votes.items()
            ]
            if ranked:
                by_camera.append(nlargest(limit, ranked, key=lambda m: m.score))
    finally:
        camera_rows.close()
    # Bound the subsequent face and occurrence work, reserving a seat for each camera.
    by_camera.sort(key=lambda hits: hits[0].score, reverse=True)
    rounds = (hit for group in zip_longest(*by_camera) for hit in group if hit is not None)
    matches = islice(rounds, max(limit, len(by_camera)))
    return sorted(matches, key=lambda m: (-m.score, m.crop_id))

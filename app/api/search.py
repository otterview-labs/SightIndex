import logging
import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Response

from app.api.deps import AppSettings, DBSession
from app.schemas.common import SearchFilters
from app.schemas.media import (
    ImageSearchRequest,
    IndexRebuildResponse,
    ObservationIndexItem,
    ObservationIndexResponse,
    SearchResponse,
    VisualSearchRequest,
)
from app.schemas.semantic_search import (
    SemanticSearchRequest,
    SemanticSearchResponse,
    SemanticSearchStatus,
)
from app.services.observation_index import ObservationIndexService
from app.services.search import VisualSearchService
from app.services.semantic_search import SemanticSearchService, SemanticSearchUnavailable
from app.services.vector_index import VectorIndexingService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/search", tags=["search"])


def _public_label_query_error(exc: ValueError) -> str:
    """Keep known query validation actionable without publishing provider details."""

    for message in (
        "该否定或未知条件暂不支持，请使用明确的标签条件，不会忽略条件继续检索",
        "暂不支持“或”条件，请拆分查询；多个标签默认同时满足",
        "同一标签包含矛盾条件，请拆分查询",
        "开始时间不能晚于结束时间",
    ):
        if exc.args == (message,):
            return message
    return "Unable to search person crops; check the query and server logs"


@router.get("/semantic/status", response_model=SemanticSearchStatus)
def semantic_search_status(db: DBSession, settings: AppSettings) -> SemanticSearchStatus:
    return SemanticSearchService(db, settings).status()


@router.post("/semantic/person-crops", response_model=SemanticSearchResponse)
def semantic_search_person_crops(
    payload: SemanticSearchRequest, db: DBSession, settings: AppSettings
) -> SemanticSearchResponse:
    try:
        return SemanticSearchService(db, settings).search(payload)
    except SemanticSearchUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/images", response_model=SearchResponse)
def search_images(
    payload: VisualSearchRequest,
    db: DBSession,
    settings: AppSettings,
) -> SearchResponse:
    try:
        return SemanticSearchService(db, settings).search_images(payload)
    except SemanticSearchUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("Visual search failed", exc_info=True)
        raise HTTPException(status_code=400, detail=_public_label_query_error(exc)) from exc


@router.post("/person-crops", response_model=SearchResponse)
def search_person_crops(
    payload: VisualSearchRequest,
    db: DBSession,
    settings: AppSettings,
) -> SearchResponse:
    payload.target = "person_crop"
    try:
        return VisualSearchService(db, settings).search(payload)
    except ValueError as exc:
        logger.warning("Visual search failed", exc_info=True)
        raise HTTPException(status_code=400, detail=_public_label_query_error(exc)) from exc


@router.post("/index/rebuild", response_model=IndexRebuildResponse)
def rebuild_search_index(
    db: DBSession,
    settings: AppSettings,
    target: str = Query(default="person_crop", pattern="^(image|person_crop)$"),
    limit: int = Query(default=500, ge=1, le=10000),
) -> IndexRebuildResponse:
    try:
        result = VectorIndexingService(db, settings).rebuild(target=target, limit=limit)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return IndexRebuildResponse(**result)


@router.post("/observations/rebuild")
def rebuild_observation_index(
    db: DBSession,
    settings: AppSettings,
    limit: int = Query(default=1000, ge=1, le=100000),
) -> dict[str, object]:
    return ObservationIndexService(db, settings).rebuild(limit=limit)


@router.get("/observations", response_model=ObservationIndexResponse)
def list_observations(
    db: DBSession,
    settings: AppSettings,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    query: str | None = None,
    person_id: uuid.UUID | None = None,
    crop_id: uuid.UUID | None = None,
    camera_id: uuid.UUID | None = None,
    location_id: uuid.UUID | None = None,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
    only_named: bool = False,
    only_face_vector: bool = False,
    only_vl_vector: bool = False,
    only_labeled: bool = False,
    group_by_track: bool = False,
) -> ObservationIndexResponse:
    filters = SearchFilters(
        person_id=person_id,
        camera_id=camera_id,
        location_id=location_id,
        start_time=start_time,
        end_time=end_time,
    )
    try:
        rows, total = ObservationIndexService(db, settings).list_rows(
            limit=limit,
            offset=offset,
            query=query,
            crop_id=crop_id,
            filters=filters,
            only_named=only_named,
            only_face_vector=only_face_vector,
            only_vl_vector=only_vl_vector,
            only_labeled=only_labeled,
            group_by_track=group_by_track,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ObservationIndexResponse(
        items=[ObservationIndexItem.model_validate(row, from_attributes=True) for row in rows],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("/videos", response_model=SearchResponse)
def search_videos() -> SearchResponse:
    return SearchResponse(items=[])


@router.post("/by-image", response_model=SearchResponse)
def search_by_image(
    payload: ImageSearchRequest,
    response: Response,
    db: DBSession,
    settings: AppSettings,
) -> SearchResponse:
    from app.services.t04_retrieval import model_directory, pilot_directory

    root = pilot_directory()
    available = bool(root and (model_directory(root) / "clip-fx16.pt").is_file())
    response.headers["X-Search-Available"] = str(available).lower()
    if not available:
        response.headers["X-Search-Notice"] = "mobileclip_not_configured"
        return SearchResponse(items=[])
    try:
        return VisualSearchService(db, settings).search_by_image(payload)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(503, "MobileCLIP 图片检索暂不可用") from exc


@router.get("/tracks/{track_id}/members", response_model=ObservationIndexResponse)
def track_members(
    track_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> ObservationIndexResponse:
    from app.models.media import SingleCameraTrack
    from app.services.tracks import TrackService

    if db.get(SingleCameraTrack, track_id) is None:
        raise HTTPException(status_code=404, detail="Track not found")
    crops = TrackService(db).members(track_id)
    rows_by_id = ObservationIndexService(db, settings).rows_by_crop_ids(
        [crop.id for crop in crops], SearchFilters()
    )
    rows = TrackService(db).decorate(
        [rows_by_id[crop.id] for crop in crops if crop.id in rows_by_id]
    )
    return ObservationIndexResponse(
        items=[ObservationIndexItem.model_validate(row, from_attributes=True) for row in rows],
        total=len(rows),
        limit=100,
        offset=0,
    )

from enum import StrEnum
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.api.deps import AppSettings, DBSession
from app.models.media import Image as ImageRow
from app.schemas.media import ImageSearchRequest, SearchResultItem
from app.services.t04_retrieval import (
    PilotUnavailable,
    load_pixels,
    media_path,
    pilot_directory,
    read_plates_by_image,
    search_pilot,
)

router = APIRouter(prefix="/search/t04", tags=["T04 pilot"])


class VectorKind(StrEnum):
    mobileclip = "mobileclip"
    reid = "reid"
    face = "face"


class PilotSearchResult(BaseModel):
    items: list[SearchResultItem]
    model: str
    query_ms: float
    total_ms: float


@router.post("/similar-images", response_model=PilotSearchResult)
def similar_images(
    payload: ImageSearchRequest,
    db: DBSession,
    settings: AppSettings,
    model: VectorKind = VectorKind.mobileclip,
) -> PilotSearchResult:
    root = pilot_directory()
    if root is None:
        raise HTTPException(503, "T04 实验索引未启用")
    try:
        items, query_ms, total_ms = search_pilot(db, settings, root, payload, model.value)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(
            503, str(exc) if isinstance(exc, PilotUnavailable) else "T04 图像或索引暂不可用"
        ) from exc
    return PilotSearchResult(items=items, model=model.value, query_ms=query_ms, total_ms=total_ms)


class PlateRequest(BaseModel):
    image_id: UUID


@router.post("/plates")
def plates(payload: PlateRequest, db: DBSession, settings: AppSettings) -> dict:
    root = pilot_directory()
    if root is None:
        raise HTTPException(503, "T04 实验模型未启用")
    try:
        found = read_plates_by_image(db, settings, root, payload.image_id)
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(503, "T04 车牌模型暂不可用") from exc
    from app.services.plate_ocr import domestic_ocr_configured

    return {
        "items": found,
        "ocr": "separate_latin_and_domestic_candidates",
        "domestic_ocr_configured": domestic_ocr_configured(),
        "domestic_ocr_available": any(item.get("domestic_text") for item in found),
        "notice": "国内整牌仅来自配置的适配服务；英数候选不能代替国内完整车牌。",
    }


class AnalyzeRequest(BaseModel):
    image_ids: list[UUID] = Field(min_length=1, max_length=120)
    detector_size: Literal[320, 384] = 384
    include_clip: bool = False
    pose_enabled: bool = False


@router.post("/analyze")
def analyze(payload: AnalyzeRequest, db: DBSession, settings: AppSettings) -> dict:
    from app.services.focusai_pipeline import FocusAIAnalyzer

    root = pilot_directory()
    if root is None:
        raise HTTPException(503, "T04 实验模型未启用")
    analyzer = FocusAIAnalyzer(root, size=payload.detector_size, pose_enabled=payload.pose_enabled)
    rows = [db.get(ImageRow, key) for key in payload.image_ids]
    if any(row is None for row in rows):
        raise HTTPException(404, "有一张或多张图片不存在")
    if len(rows) > 1 and (
        any(row.captured_at is None or not row.camera_id for row in rows)
        or len({row.camera_id for row in rows}) != 1
    ):
        raise HTTPException(400, "多帧分析需要同一相机并带有抓拍时间的图片")
    frames = []
    for row in rows:
        path = media_path(settings.data_dir, row.image_url)
        if path is None:
            raise HTTPException(404, "源图片文件不存在")
        timestamp = row.captured_at.timestamp() if row.captured_at else 0.0
        try:
            frame = analyzer.process(
                load_pixels(path), timestamp, include_clip=payload.include_clip
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except (OSError, RuntimeError) as exc:
            raise HTTPException(503, "T04 模型或图片暂不可用") from exc
        vector = frame.pop("image_vector", None)
        if vector is not None:
            frame["image_vector_dim"] = len(vector)
        for item in frame["observations"]:
            recognition = item["recognition"]
            for key in ("face_vector", "body_vector"):
                vector = recognition.pop(key, None)
                if vector is not None:
                    recognition[f"{key}_dim"] = len(vector)
        frames.append({"image_id": str(row.id), "image_url": row.image_url, **frame})
    return {"profile": "focusai-t04", "frames": frames}


@router.get("/mobileclip/status")
def mobileclip_status(db: DBSession, settings: AppSettings) -> dict:
    from sqlalchemy import func, select

    from app.models.vectors import VLEmbedding
    from app.services.mobileclip_index import model_signature

    root = pilot_directory()
    try:
        signature = model_signature(root) if root else None
    except (OSError, PilotUnavailable):
        signature = None
    counts = dict(
        db.execute(
            select(VLEmbedding.object_type, func.count())
            .where(
                VLEmbedding.object_type.in_(
                    (
                        "mobileclip_image",
                        "mobileclip_person_crop",
                        "mobileclip_image@" + str(signature),
                        "mobileclip_person_crop@" + str(signature),
                    )
                ),
                VLEmbedding.embedding_model == signature,
            )
            .group_by(VLEmbedding.object_type)
        ).all()
    )
    return {
        "configured": signature is not None,
        "model": signature,
        "indexed_images": sum(
            value for key, value in counts.items() if key.split("@", 1)[0] == "mobileclip_image"
        ),
        "indexed_crops": sum(
            value
            for key, value in counts.items()
            if key.split("@", 1)[0] == "mobileclip_person_crop"
        ),
        "automatic_on_ingest": signature is not None,
    }


@router.post("/mobileclip/enqueue")
def enqueue_mobileclip(
    db: DBSession,
    settings: AppSettings,
    target: Literal["image", "person_crop"] = "image",
    limit: int = 500,
) -> dict:
    from sqlalchemy import select

    from app.models.media import PersonCrop
    from app.models.vectors import VectorIndexJob, VLEmbedding
    from app.services.mobileclip_index import model_signature
    from app.services.vector_index_queue import VectorQueueFullError, vector_index_queue

    if not 1 <= limit <= 10000:
        raise HTTPException(400, "limit 必须在 1 至 10000 之间")
    root = pilot_directory()
    try:
        signature = model_signature(root) if root else None
    except (OSError, PilotUnavailable) as exc:
        raise HTTPException(503, "MobileCLIP 图片编码器缺失") from exc
    if signature is None:
        raise HTTPException(503, "MobileCLIP 图片编码器未配置")
    kind = "mobileclip_" + target
    record = ImageRow if target == "image" else PersonCrop
    indexed = select(VLEmbedding.object_id).where(
        VLEmbedding.object_type.in_((kind, kind + "@" + signature)),
        VLEmbedding.embedding_model == signature,
    )
    pending = select(VectorIndexJob.object_id).where(
        VectorIndexJob.target == kind,
        VectorIndexJob.status.in_(("pending", "running")),
    )
    ids = list(
        db.scalars(
            select(record.id)
            .where(
                record.id.not_in(indexed),
                record.id.not_in(pending),
            )
            .order_by(record.created_at)
            .limit(limit)
        )
    )
    try:
        vector_index_queue.enqueue_many_in_session(db, [(kind, key) for key in ids], settings)
        db.commit()
    except VectorQueueFullError as exc:
        db.rollback()
        raise HTTPException(429, str(exc)) from exc
    vector_index_queue.wake(settings)
    return {"queued": len(ids), "target": target, "model": signature}


@router.get("/vehicles")
def vehicle_observations(
    db: DBSession,
    settings: AppSettings,
    camera_id: UUID | None = None,
    color: str | None = None,
    vehicle_type: str | None = None,
    start_time: str | None = None,
    end_time: str | None = None,
    limit: int = 100,
) -> dict:
    from sqlalchemy import select

    from app.models.vehicle_observations import VehicleObservation
    from app.schemas.common import SearchFilters
    from app.services.time_utils import database_search_filters

    if not 1 <= limit <= 500:
        raise HTTPException(400, "limit 必须在 1 至 500 之间")
    try:
        filters = database_search_filters(
            SearchFilters(
                camera_id=camera_id,
                start_time=start_time,
                end_time=end_time,
            ),
            settings,
            db.get_bind().dialect.name,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    stmt = select(VehicleObservation).order_by(
        VehicleObservation.captured_at.desc(), VehicleObservation.id
    )
    if filters.camera_id:
        stmt = stmt.where(VehicleObservation.camera_id == filters.camera_id)
    if filters.start_time:
        stmt = stmt.where(VehicleObservation.captured_at >= filters.start_time)
    if filters.end_time:
        stmt = stmt.where(VehicleObservation.captured_at <= filters.end_time)
    if vehicle_type:
        stmt = stmt.where(VehicleObservation.label == vehicle_type)
    if color:
        stmt = stmt.where(
            VehicleObservation.attributes["vehicle-color"]["label"].as_string() == color,
            VehicleObservation.attributes["vehicle-color"]["score"].as_float() >= 0.6,
        )
    items = [
        {
            "id": str(row.id),
            "image_id": str(row.image_id),
            "crop_url": row.crop_url,
            "label": row.label,
            "confidence": row.confidence,
            "bbox": row.bbox,
            "camera_id": str(row.camera_id) if row.camera_id else None,
            "captured_at": row.captured_at,
            "attributes": row.attributes,
        }
        for row in db.scalars(stmt.limit(limit))
    ]
    return {
        "items": items,
        "domestic_ocr_available": any(
            item["attributes"].get("domestic_ocr_available") for item in items
        ),
        "notice": "仅查询已入库车辆；国内完整车牌依赖配置的适配服务，具体状态见每条观察。",
    }


@router.post("/indexes/reconcile-orphans")
def reconcile_orphan_vectors(
    db: DBSession,
    settings: AppSettings,
    limit: int = 100,
    collection: str | None = None,
    offset: int = 0,
    uuid_prefix: str = "",
):
    from app.services.vector_cleanup import VectorCleanupService

    if not (settings.app_basic_auth_username and settings.app_basic_auth_password):
        raise HTTPException(503, "向量清退维护需要启用部署认证")
    if not 1 <= limit <= 500 or not 0 <= offset <= 16000:
        raise HTTPException(400, "limit/offset 超出有界扫描范围")
    service = VectorCleanupService(db, settings)
    try:
        report = service.reconcile(
            limit=limit, collection=collection, offset=offset, uuid_prefix=uuid_prefix
        )
        return {**report, "cleanup": service.drain(limit=limit)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

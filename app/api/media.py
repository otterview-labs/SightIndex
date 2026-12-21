import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import func, select

from app.api.deps import AppSettings, DBSession
from app.models.media import Image, PersonCrop, VideoAsset
from app.schemas.media import (
    CameraRecordingCreate,
    CameraRecordingRead,
    ImageDeletionCounts,
    ImageDeletionResponse,
    ImageRead,
    MediaCounts,
    PersonCropRead,
    StreamActionResponse,
    StreamSamplingBudgetRead,
    VideoPlaybackRead,
    VideoProcessResponse,
    VideoStreamCountingLineUpdate,
    VideoStreamCreate,
    VideoStreamRead,
    VideoStreamSamplingUpdate,
)
from app.services.frame_processing import FrameProcessingService
from app.services.media import MediaService
from app.services.media_deletion import MediaDeletionService, MediaDeletionUnavailable
from app.services.statistics import StatisticsService
from app.services.storage import StorageService
from app.services.stream_runtime import stream_runtime
from app.services.vector_index_queue import VectorQueueFullError
from app.services.video_playback import video_playback_for_image
from app.services.video_preparation import VideoPreparationError
from app.services.video_processing import (
    VideoProcessingBackpressureError,
    VideoProcessingService,
)

router = APIRouter(tags=["media"])
UploadImage = Annotated[UploadFile, File(...)]


@router.post("/images/upload", response_model=ImageRead)
def upload_image(
    db: DBSession,
    settings: AppSettings,
    file: UploadImage,
    source_type: str = "upload",
    camera_id: uuid.UUID | None = None,
    location_id: uuid.UUID | None = None,
    captured_at: datetime | None = None,
) -> ImageRead:
    storage = StorageService(settings)
    image_url = storage.save_upload(file)
    try:
        return MediaService(db, settings).create_image_from_url(
            image_url=image_url,
            source_type=source_type,
            camera_id=camera_id,
            location_id=location_id,
            captured_at=captured_at,
        )
    except VectorQueueFullError as exc:
        db.rollback()
        storage.remove_data_url(image_url)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception:
        db.rollback()
        storage.remove_data_url(image_url)
        raise


@router.get("/images", response_model=list[ImageRead])
def list_images(
    db: DBSession,
    settings: AppSettings,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    has_crops: bool = False,
) -> list[ImageRead]:
    return MediaService(db, settings).list_images(
        limit=limit,
        has_crops=has_crops,
        offset=offset,
    )


@router.get("/media/counts", response_model=MediaCounts)
def get_media_counts(db: DBSession, settings: AppSettings) -> MediaCounts:
    return MediaCounts.model_validate(MediaService(db, settings).media_counts())


@router.get("/images/{image_id}", response_model=ImageRead)
def get_image(
    image_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> ImageRead:
    image = MediaService(db, settings).get_image(image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return image


@router.delete("/images/{image_id}", response_model=ImageDeletionResponse)
def delete_image(
    image_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
    dry_run: bool = Query(default=False),
    delete_files: bool = Query(default=True),
    reason: str | None = Query(default=None, max_length=200),
) -> ImageDeletionResponse:
    """Delete one image together with its derived rows, vectors and files."""

    try:
        result = MediaDeletionService(db, settings).delete_image(
            image_id,
            dry_run=dry_run,
            delete_files=delete_files,
            reason=reason,
        )
    except MediaDeletionUnavailable as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail="Milvus 当前不可用，已中止删除") from exc
    if result is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return ImageDeletionResponse(
        image_id=result.image_id,
        dry_run=result.dry_run,
        deleted=ImageDeletionCounts(**result.counts),
        warnings=result.warnings,
    )


@router.get("/person-crops", response_model=list[PersonCropRead])
def list_person_crops(
    db: DBSession,
    settings: AppSettings,
    image_id: uuid.UUID | None = None,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> list[PersonCropRead]:
    return MediaService(db, settings).list_person_crops(
        image_id=image_id,
        limit=limit,
        offset=offset,
    )


@router.get("/images/{image_id}/playback", response_model=VideoPlaybackRead)
def get_image_playback(
    image_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> VideoPlaybackRead:
    """Locate an extracted frame in its stored source video, when provenance exists."""

    image = db.get(Image, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    asset = (
        db.scalar(select(VideoAsset).where(VideoAsset.playback_video_url == image.source_video_url))
        if image.source_video_url
        else None
    )
    if image.source_type in {"stream", "stream_frame", "stream_snapshot"}:
        from app.services.camera_recordings import CameraRecordingService

        return CameraRecordingService(db, settings).for_image(image)
    return video_playback_for_image(image, settings, asset)


@router.get("/person-crops/{crop_id}/playback", response_model=VideoPlaybackRead)
def get_person_crop_playback(
    crop_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> VideoPlaybackRead:
    """Resolve a crop through its actual parent frame, not its filename or timestamp."""

    crop = db.get(PersonCrop, crop_id)
    if crop is None:
        raise HTTPException(status_code=404, detail="Person crop not found")
    image = db.get(Image, crop.image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Source image not found")
    asset = (
        db.scalar(select(VideoAsset).where(VideoAsset.playback_video_url == image.source_video_url))
        if image.source_video_url
        else None
    )
    if image.source_type in {"stream", "stream_frame", "stream_snapshot"}:
        from app.services.camera_recordings import CameraRecordingService

        return CameraRecordingService(db, settings).for_image(image)
    return video_playback_for_image(image, settings, asset)


@router.get("/person-crops/{crop_id}", response_model=PersonCropRead)
def get_person_crop(crop_id: uuid.UUID, db: DBSession) -> PersonCropRead:
    """One crop by id, so a page can show the image a search was run from."""

    crop = db.get(PersonCrop, crop_id)
    if crop is None:
        raise HTTPException(status_code=404, detail="Person crop not found")
    return PersonCropRead.model_validate(crop)


@router.post("/images/{image_id}/process", response_model=list[PersonCropRead])
def process_image(
    image_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> list[PersonCropRead]:
    image = MediaService(db, settings).get_image(image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    try:
        return FrameProcessingService(db, settings).process_image(image)
    except VectorQueueFullError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.post("/videos/upload", response_model=VideoProcessResponse)
def upload_video(
    db: DBSession,
    settings: AppSettings,
    file: UploadImage,
    frame_interval_seconds: float = Query(default=1.0, ge=0.1, le=3600),
    max_frames: int = Query(default=120, ge=1, le=2000),
    store_empty_frames: bool | None = None,
    line_x1: float | None = Query(default=None, ge=0.0, le=1.0),
    line_y1: float | None = Query(default=None, ge=0.0, le=1.0),
    line_x2: float | None = Query(default=None, ge=0.0, le=1.0),
    line_y2: float | None = Query(default=None, ge=0.0, le=1.0),
    camera_id: uuid.UUID | None = None,
    location_id: uuid.UUID | None = None,
    captured_at: datetime | None = None,
) -> VideoProcessResponse:
    try:
        return VideoProcessingService(db, settings).process_upload(
            file=file,
            frame_interval_seconds=frame_interval_seconds,
            max_frames=max_frames,
            store_empty_frames=store_empty_frames,
            counting_line=VideoProcessingService.create_counting_line(
                line_x1,
                line_y1,
                line_x2,
                line_y2,
            ),
            camera_id=camera_id,
            location_id=location_id,
            captured_at=captured_at,
        )
    except VideoProcessingBackpressureError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=exc.api_detail()) from exc
    except VideoPreparationError as exc:
        db.rollback()
        raise HTTPException(status_code=exc.status_code, detail=exc.api_detail()) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/videos/{video_id}/clips")
def list_video_clips(
    video_id: uuid.UUID,
    db: DBSession,
    limit: int = Query(default=100, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> dict[str, object]:
    """Read actual prepared-upload frames, never imply a legacy video association exists."""
    asset = db.get(VideoAsset, video_id)
    if asset is None:
        raise HTTPException(status_code=404, detail="Video asset not found")
    statement = select(Image).where(Image.source_video_url == asset.playback_video_url)
    images = (
        list(
            db.scalars(
                statement.order_by(Image.video_offset_seconds, Image.created_at, Image.id)
                .offset(offset)
                .limit(limit)
            )
        )
        if asset.playback_video_url
        else []
    )
    total = (
        db.scalar(select(func.count()).select_from(statement.subquery()))
        if asset.playback_video_url
        else 0
    )
    crops = (
        list(
            db.scalars(
                select(PersonCrop).where(PersonCrop.image_id.in_([image.id for image in images]))
            )
        )
        if images
        else []
    )
    crops_by_image: dict[uuid.UUID, list[str]] = {}
    for crop in crops:
        crops_by_image.setdefault(crop.image_id, []).append(str(crop.id))
    return {
        "video_id": str(asset.id),
        "original_video_url": asset.original_video_url,
        "video_url": asset.playback_video_url,
        "compatibility_status": asset.preparation_status,
        "processing_status": asset.processing_status,
        "reason": asset.reason,
        "has_audio": asset.has_audio,
        "total": int(total or 0),
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "image_id": str(image.id),
                "image_url": image.image_url,
                "offset_seconds": image.video_offset_seconds,
                "captured_at": image.captured_at,
                "crop_ids": crops_by_image.get(image.id, []),
            }
            for image in images
        ],
    }


@router.post("/streams", response_model=VideoStreamRead)
def create_stream(
    payload: VideoStreamCreate,
    db: DBSession,
    settings: AppSettings,
) -> VideoStreamRead:
    try:
        return MediaService(db, settings).create_stream(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/streams", response_model=list[VideoStreamRead])
def list_streams(
    db: DBSession,
    settings: AppSettings,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[VideoStreamRead]:
    return MediaService(db, settings).list_streams(limit=limit)


@router.get("/streams/{stream_id}", response_model=VideoStreamRead)
def get_stream(
    stream_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> VideoStreamRead:
    stream = MediaService(db, settings).get_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail="Stream not found")
    return stream


@router.delete("/streams/{stream_id}", response_model=StreamActionResponse)
def delete_stream(
    stream_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> StreamActionResponse:
    service = MediaService(db, settings)
    stream = service.get_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail="Stream not found")
    message = stream_runtime.stop(stream_id)
    if not stream_runtime.wait_stopped(stream_id):
        raise HTTPException(status_code=409, detail="Stream is still stopping")
    service.delete_stream(stream)
    return StreamActionResponse(stream_id=stream_id, status="deleted", message=message)


@router.patch("/streams/{stream_id}/counting-line", response_model=VideoStreamRead)
def update_stream_counting_line(
    stream_id: uuid.UUID,
    payload: VideoStreamCountingLineUpdate,
    db: DBSession,
    settings: AppSettings,
) -> VideoStreamRead:
    service = MediaService(db, settings)
    stream = service.get_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail="Stream not found")
    line = payload.counting_line.model_dump() if payload.counting_line else None
    try:
        return service.update_stream_counting_line(stream, line)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/streams/{stream_id}/counts")
def get_stream_counts(
    stream_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
    start_time: datetime | None = None,
    end_time: datetime | None = None,
) -> dict[str, object]:
    stream = MediaService(db, settings).get_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail="Stream not found")
    summary = StatisticsService(db).count_summary(
        start_time=start_time,
        end_time=end_time,
        stream_id=stream_id,
    )
    total_summary = StatisticsService(db).count_summary(
        start_time=start_time,
        end_time=end_time,
    )
    return {
        "stream_id": str(stream_id),
        "stream_name": stream.name,
        "counting_event_count": summary.counting_event_count,
        "total_counting_event_count": total_summary.counting_event_count,
        "start_time": start_time.isoformat() if start_time else None,
        "end_time": end_time.isoformat() if end_time else None,
    }


@router.post("/streams/{stream_id}/snapshot", response_model=ImageRead)
def capture_stream_snapshot(
    stream_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> ImageRead:
    service = MediaService(db, settings)
    stream = service.get_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail="Stream not found")
    try:
        return service.capture_stream_snapshot(stream)
    except VectorQueueFullError as exc:
        db.rollback()
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/streams/{stream_id}/mjpeg")
def stream_mjpeg_preview(
    stream_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
    fps: float = Query(default=6.0, ge=0.2, le=15.0),
    jpeg_quality: int = Query(default=92, ge=30, le=100),
) -> StreamingResponse:
    service = MediaService(db, settings)
    stream = service.get_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail="Stream not found")
    stream_url = stream.stream_url
    db.close()
    try:
        frames = service.stream_mjpeg_frames(
            stream_url,
            fps=fps,
            jpeg_quality=jpeg_quality,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return StreamingResponse(
        frames,
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/streams/{stream_id}/start", response_model=StreamActionResponse)
def start_stream(
    stream_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> StreamActionResponse:
    service = MediaService(db, settings)
    stream = service.get_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail="Stream not found")
    if stream_runtime.is_running(stream_id):
        service.update_stream_status(stream, "running", last_error=None)
        return StreamActionResponse(
            stream_id=stream_id,
            status="running",
            message="already running",
        )
    service.update_stream_status(stream, "starting", last_error=None)
    message = stream_runtime.start(stream_id)
    return StreamActionResponse(stream_id=stream_id, status="starting", message=message)


@router.post("/streams/{stream_id}/stop", response_model=StreamActionResponse)
def stop_stream(
    stream_id: uuid.UUID,
    db: DBSession,
    settings: AppSettings,
) -> StreamActionResponse:
    service = MediaService(db, settings)
    stream = service.get_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail="Stream not found")
    message = stream_runtime.stop(stream_id)
    service.update_stream_status(stream, "stopped")
    return StreamActionResponse(stream_id=stream_id, status="stopped", message=message)


@router.post("/camera-recordings", response_model=CameraRecordingRead)
def register_camera_recording(payload: CameraRecordingCreate, db: DBSession, settings: AppSettings):
    from app.services.camera_recordings import CameraRecordingService

    try:
        row = CameraRecordingService(db, settings).register(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    db.commit()
    db.refresh(row)
    return row


@router.get("/camera-recordings", response_model=list[CameraRecordingRead])
def list_camera_recordings(db: DBSession, camera_id: uuid.UUID | None = None):
    from app.models.media import CameraRecordingSegment

    stmt = select(CameraRecordingSegment).order_by(CameraRecordingSegment.start_at.desc())
    if camera_id is not None:
        stmt = stmt.where(CameraRecordingSegment.camera_id == camera_id)
    return list(db.scalars(stmt.limit(500)))


@router.delete("/camera-recordings/{segment_id}")
def delete_camera_recording(segment_id: uuid.UUID, db: DBSession):
    from app.models.media import CameraRecordingSegment

    row = db.get(CameraRecordingSegment, segment_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Recording segment not found")
    db.delete(row)
    db.commit()
    return {"deleted": True}


@router.patch("/streams/{stream_id}/sampling", response_model=VideoStreamRead)
def update_stream_sampling(
    stream_id: uuid.UUID,
    payload: VideoStreamSamplingUpdate,
    db: DBSession,
    settings: AppSettings,
):
    stream = MediaService(db, settings).get_stream(stream_id)
    if stream is None:
        raise HTTPException(status_code=404, detail="Video stream not found")
    changes = payload.model_dump(exclude_none=True)
    if not changes:
        raise HTTPException(status_code=400, detail="Provide a sampling or reconnect interval")
    for key, value in changes.items():
        setattr(stream, key, value)
    db.commit()
    db.refresh(stream)
    return stream


@router.patch("/streams/{stream_id}/budget", response_model=StreamSamplingBudgetRead)
def update_stream_budget(
    stream_id: uuid.UUID,
    payload: StreamSamplingBudgetRead,
    db: DBSession,
    settings: AppSettings,
):
    from app.models.media import StreamSamplingBudget

    if MediaService(db, settings).get_stream(stream_id) is None:
        raise HTTPException(status_code=404, detail="Video stream not found")
    row = db.get(StreamSamplingBudget, stream_id)
    if row is None:
        row = StreamSamplingBudget(stream_id=stream_id)
        db.add(row)
    for key, value in payload.model_dump(exclude_unset=True).items():
        setattr(row, key, value)
    db.commit()
    db.refresh(row)
    return row

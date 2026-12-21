import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field, field_validator

from app.schemas.common import ORMModel, SearchFilters


class ImageRead(ORMModel):
    id: uuid.UUID
    image_url: str
    thumbnail_url: str | None
    source_type: str
    camera_id: uuid.UUID | None
    location_id: uuid.UUID | None
    location_name: str | None = None
    captured_at: datetime | None
    created_at: datetime


class PersonCropRead(ORMModel):
    id: uuid.UUID
    image_id: uuid.UUID
    crop_url: str
    bbox: dict[str, Any]
    attributes: dict[str, Any] | None = None
    person_id: uuid.UUID | None
    camera_id: uuid.UUID | None
    location_id: uuid.UUID | None
    captured_at: datetime | None
    created_at: datetime


class VideoPlaybackRead(BaseModel):
    """A verified stored-video location, or an explicit reason playback is unavailable."""

    recording_segment_id: uuid.UUID | None = None
    time_basis: str = "unknown"
    available: bool
    source_type: str
    video_url: str | None = None
    offset_seconds: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    captured_at: datetime | None = None
    reason: str | None = None
    video_id: uuid.UUID | None = None
    original_video_url: str | None = None
    compatibility_status: str = "unknown"
    has_audio: bool | None = None


class MediaCounts(BaseModel):
    """Untruncated totals for the monitor/search overview."""

    image_with_crops_count: int
    person_crop_count: int


class VisualSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=20, ge=1, le=100)
    target: str = "person_crop"
    filters: SearchFilters = Field(default_factory=SearchFilters)
    rerank: bool = False


class ImageSearchRequest(BaseModel):
    source_crop_id: uuid.UUID | None = None
    image_id: uuid.UUID
    top_k: int = Field(default=20, ge=1, le=100)
    target: str = "person_crop"
    filters: SearchFilters = Field(default_factory=SearchFilters)


class SearchResultItem(BaseModel):
    crop_id: uuid.UUID | None = None
    image_id: uuid.UUID | None = None
    image_url: str | None = None
    crop_url: str | None = None
    score: float
    original_score: float | None = None
    embedding_rerank_score: float | None = None
    rerank_score: float | None = None
    rerank_reason: str | None = None
    captured_at: datetime | None = None
    location_id: uuid.UUID | None = None
    location_name: str | None = None
    camera_id: uuid.UUID | None = None
    camera_name: str | None = None
    person_id: uuid.UUID | None = None
    person_name: str | None = None
    attributes: dict[str, Any] | None = None
    labels_zh: dict[str, Any] | None = None
    labels_en: dict[str, Any] | None = None


class SearchResponse(BaseModel):
    items: list[SearchResultItem]


class ObservationIndexItem(ORMModel):
    track_id: uuid.UUID | None = None
    stream_session_id: uuid.UUID | None = None
    first_seen: datetime | None = None
    last_seen: datetime | None = None
    first_crop_id: uuid.UUID | None = None
    last_crop_id: uuid.UUID | None = None
    best_crop_id: uuid.UUID | None = None
    member_crop_ids: list[uuid.UUID] = []
    received_at: datetime | None = None
    source_at: datetime | None = None
    source_offset_seconds: float | None = None
    source_first_seen: datetime | None = None
    source_last_seen: datetime | None = None
    source_time_basis: str | None = None
    time_basis: str = "unknown"
    id: uuid.UUID
    crop_id: uuid.UUID
    image_id: uuid.UUID | None = None
    person_id: uuid.UUID | None = None
    person_name: str | None = None
    person_is_vip: bool = False
    employee_no: str | None = None
    department: str | None = None
    recognition_result_type: str | None = None
    face_similarity: float | None = None
    face_confidence: float | None = None
    face_embedding_id: uuid.UUID | None = None
    face_embedding_model: str | None = None
    camera_id: uuid.UUID | None = None
    camera_name: str | None = None
    location_id: uuid.UUID | None = None
    location_name: str | None = None
    captured_at: datetime | None = None
    image_url: str | None = None
    crop_url: str | None = None
    thumbnail_url: str | None = None
    bbox: dict[str, Any] | None = None
    attributes: dict[str, Any] | None = None
    labels_zh: dict[str, Any] | None = None
    labels_en: dict[str, Any] | None = None
    search_text: str | None = None
    vl_embedding_id: uuid.UUID | None = None
    vl_embedding_model: str | None = None
    vl_embedding_dim: int | None = None
    milvus_collection: str | None = None
    milvus_object_id: str | None = None
    has_face_embedding: bool
    has_vl_embedding: bool
    created_at: datetime
    updated_at: datetime


class ObservationIndexResponse(BaseModel):
    items: list[ObservationIndexItem]
    total: int
    limit: int
    offset: int


class IndexRebuildResponse(BaseModel):
    target: str
    requested: int
    seen: int
    indexed: int
    errors: list[str] = Field(default_factory=list)


class CountingLineConfig(BaseModel):
    x1: float = Field(ge=0.0, le=1.0)
    y1: float = Field(ge=0.0, le=1.0)
    x2: float = Field(ge=0.0, le=1.0)
    y2: float = Field(ge=0.0, le=1.0)


class VideoStreamCreate(BaseModel):
    name: str
    stream_url: str
    protocol: str = "rtsp"
    camera_id: uuid.UUID | None = None
    location_id: uuid.UUID | None = None
    location_name: str | None = None
    frame_interval_seconds: float = Field(default=2.0, ge=0.2, le=3600)
    reconnect_interval_seconds: int = Field(default=5, ge=1, le=300)
    counting_line: CountingLineConfig | None = None


class VideoStreamCountingLineUpdate(BaseModel):
    counting_line: CountingLineConfig | None = None


class StreamPipelineHealthRead(ORMModel):
    last_capture_at: datetime | None = None
    last_detection_at: datetime | None = None
    last_ingest_at: datetime | None = None
    capture_ms: float | None = None
    detection_ms: float | None = None
    ingest_ms: float | None = None
    stage: str
    skipped_detection_frames: int = 0
    last_skip_reason: str | None = None
    error_stage: str | None = None
    error: str | None = None

    @field_validator("last_capture_at", "last_detection_at", "last_ingest_at")
    @classmethod
    def utc_health_stamp(cls, value: datetime | None) -> datetime | None:
        return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value


class StreamSamplingBudgetRead(ORMModel):
    motion_enabled: bool = False
    motion_threshold: float = Field(default=3, ge=0, le=255)
    full_frame_interval_seconds: float = Field(default=30, ge=1, le=3600)
    detection_budget_ms_per_minute: float = Field(default=0, ge=0, le=60000)


class VideoStreamRead(ORMModel):
    sampling_budget: StreamSamplingBudgetRead | None = None
    pipeline_health: StreamPipelineHealthRead | None = None
    id: uuid.UUID
    name: str
    stream_url: str
    protocol: str
    status: str
    camera_id: uuid.UUID | None
    location_id: uuid.UUID | None
    location_name: str | None
    frame_interval_seconds: float
    reconnect_interval_seconds: int
    counting_line: CountingLineConfig | None
    last_frame_image_id: uuid.UUID | None
    last_error: str | None
    last_frame_read_at: datetime | None = None
    consecutive_read_failures: int = 0
    started_at: datetime | None
    stopped_at: datetime | None
    created_at: datetime
    updated_at: datetime

    @computed_field
    @property
    def capture_health(self) -> str:
        if self.status in {"stopped", "error"}:
            return self.status
        if self.status == "starting" or self.last_frame_read_at is None:
            return "unverified"
        stamp = self.last_frame_read_at
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=UTC)
        age = (datetime.now(UTC) - stamp).total_seconds()
        return "stalled" if age > max(30, self.frame_interval_seconds * 3) else "healthy"


class StreamActionResponse(BaseModel):
    stream_id: uuid.UUID
    status: str
    message: str


class VideoProcessResponse(BaseModel):
    video_url: str
    video_id: uuid.UUID | None = None
    original_video_url: str | None = None
    compatibility_status: str = "unknown"
    has_audio: bool | None = None
    frame_interval_seconds: float
    frames_read: int
    frames_sampled: int
    images_created: int
    crops_created: int
    counting_events_created: int
    image_ids: list[uuid.UUID]
    crop_ids: list[uuid.UUID]


class ImageDeletionCounts(BaseModel):
    """Rows, files and vectors affected by an image deletion."""

    images: int = 0
    person_crops: int = 0
    person_observation_index: int = 0
    crop_face_extractions: int = 0
    reid_match_feedback: int = 0
    recognition_events: int = 0
    counting_events: int = 0
    face_embeddings: int = 0
    vl_embeddings: int = 0
    vector_index_jobs: int = 0
    files: int = 0
    milvus: dict[str, int] = Field(default_factory=dict)


class ImageDeletionResponse(BaseModel):
    image_id: uuid.UUID
    dry_run: bool
    deleted: ImageDeletionCounts
    warnings: list[str] = Field(default_factory=list)


class CameraRecordingCreate(BaseModel):
    camera_id: uuid.UUID
    video_url: str
    start_at: datetime
    end_at: datetime
    # An operator must declare the clock used by the manifest.
    time_basis: Literal["received", "source"]
    clock_offset_seconds: float = Field(default=0, allow_inf_nan=False)
    expires_at: datetime | None = None


class CameraRecordingRead(CameraRecordingCreate, ORMModel):
    id: uuid.UUID


class VideoStreamSamplingUpdate(BaseModel):
    frame_interval_seconds: float | None = Field(default=None, ge=0.2, le=3600)
    reconnect_interval_seconds: int | None = Field(default=None, ge=1, le=300)

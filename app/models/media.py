import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base
from app.models.types import GUID, json_type


class VideoAsset(Base):
    """Explicit ownership of one new upload and its optional browser playback derivative."""

    __tablename__ = "video_assets"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    original_video_url: Mapped[str] = mapped_column(String, nullable=False, unique=True)
    original_sha256: Mapped[str | None] = mapped_column(String, nullable=True)
    playback_video_url: Mapped[str | None] = mapped_column(String, nullable=True, unique=True)
    preparation_status: Mapped[str] = mapped_column(String, nullable=False, default="preparing")
    processing_status: Mapped[str] = mapped_column(String, nullable=False, default="pending")
    reason: Mapped[str | None] = mapped_column(String, nullable=True)
    codec: Mapped[str | None] = mapped_column(String, nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    has_audio: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    preparation_version: Mapped[str] = mapped_column(String, nullable=False, default="browser-v1")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class Image(Base):
    __tablename__ = "images"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    image_url: Mapped[str] = mapped_column(String, nullable=False)
    thumbnail_url: Mapped[str | None] = mapped_column(String, nullable=True)
    source_type: Mapped[str] = mapped_column(String, nullable=False, default="upload")
    # Explicit provenance only: old frames remain unknown rather than guessing from names.
    source_video_url: Mapped[str | None] = mapped_column(String, nullable=True)
    video_offset_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    camera_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True, index=True)
    location_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True, index=True)
    captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # Legacy upload metadata remains nullable so existing rows and stream frames keep working.
    # The upload API still accepts these values and the ORM must retain them on new images.
    video_url: Mapped[str | None] = mapped_column(String, nullable=True)
    video_offset_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    crop_reason: Mapped[dict[str, Any] | None] = mapped_column(json_type(), nullable=True)
    folderid: Mapped[str | None] = mapped_column(String, nullable=True)
    typenum: Mapped[str | None] = mapped_column(String, nullable=True)
    original_file_name: Mapped[str | None] = mapped_column(String, nullable=True)
    image_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    image_tags: Mapped[list["ImageTag"]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )

    @property
    def tags(self) -> list[str]:
        return [tag.name for tag in self.image_tags]


class ImageTag(Base):
    """A normalized operator-assigned tag for an image."""

    __tablename__ = "image_tags"
    __table_args__ = (
        UniqueConstraint("image_id", "name", name="uq_image_tags_image_name"),
        Index("ix_image_tags_name_image", "name", "image_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    image_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("images.id", ondelete="CASCADE"), nullable=False, index=True
    )
    name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    image: Mapped[Image] = relationship(back_populates="image_tags")


class PersonCrop(Base):
    __tablename__ = "person_crops"
    __table_args__ = (
        Index("ix_person_crops_person_created", "person_id", "created_at"),
        Index("ix_person_crops_captured_at", "captured_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    image_id: Mapped[uuid.UUID] = mapped_column(GUID(), ForeignKey("images.id"), nullable=False)
    crop_url: Mapped[str] = mapped_column(String, nullable=False)
    bbox: Mapped[dict[str, Any]] = mapped_column(json_type(), nullable=False)
    attributes: Mapped[dict[str, Any] | None] = mapped_column(json_type(), nullable=True)
    person_id: Mapped[uuid.UUID | None] = mapped_column(
        GUID(), ForeignKey("persons.id"), nullable=True
    )
    person_id_source: Mapped[str | None] = mapped_column(String, nullable=True)
    camera_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True, index=True)
    location_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True, index=True)
    captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    @property
    def identity_is_protected(self) -> bool:
        return self.person_id_source == "manual" or (
            self.person_id_source is None and self.person_id is not None
        )


class PersonObservationIndex(Base):
    __tablename__ = "person_observation_index"
    __table_args__ = (
        Index("ix_person_observation_crop", "crop_id", unique=True),
        Index("ix_person_observation_person_time", "person_id", "captured_at"),
        Index("ix_person_observation_captured_at", "captured_at"),
        Index("ix_person_observation_camera_time", "camera_id", "captured_at"),
        Index("ix_person_observation_location_time", "location_id", "captured_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    crop_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("person_crops.id"), nullable=False
    )
    image_id: Mapped[uuid.UUID | None] = mapped_column(
        GUID(), ForeignKey("images.id"), nullable=True
    )
    person_id: Mapped[uuid.UUID | None] = mapped_column(
        GUID(), ForeignKey("persons.id"), nullable=True
    )
    person_name: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    # Denormalized from Person.is_vip the same way person_name is, so a search row never needs a
    # join just to show the tag. set_vip() re-stamps existing rows when the flag changes.
    person_is_vip: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    employee_no: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    department: Mapped[str | None] = mapped_column(String, nullable=True)
    recognition_result_type: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    face_similarity: Mapped[float | None] = mapped_column(Float, nullable=True)
    face_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    face_embedding_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True)
    face_embedding_model: Mapped[str | None] = mapped_column(String, nullable=True)
    camera_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True, index=True)
    camera_name: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    location_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True, index=True)
    location_name: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    captured_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    image_url: Mapped[str | None] = mapped_column(String, nullable=True)
    # Denormalized from Image so search and observation responses avoid a second image query.
    source_video_url: Mapped[str | None] = mapped_column(String, nullable=True)
    video_offset_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    crop_reason: Mapped[dict[str, Any] | None] = mapped_column(json_type(), nullable=True)
    crop_url: Mapped[str | None] = mapped_column(String, nullable=True)
    thumbnail_url: Mapped[str | None] = mapped_column(String, nullable=True)
    bbox: Mapped[dict[str, Any] | None] = mapped_column(json_type(), nullable=True)
    attributes: Mapped[dict[str, Any] | None] = mapped_column(json_type(), nullable=True)
    labels_zh: Mapped[dict[str, Any] | None] = mapped_column(json_type(), nullable=True)
    labels_en: Mapped[dict[str, Any] | None] = mapped_column(json_type(), nullable=True)
    search_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    vl_embedding_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True)
    vl_embedding_model: Mapped[str | None] = mapped_column(String, nullable=True)
    vl_embedding_dim: Mapped[int | None] = mapped_column(Integer, nullable=True)
    milvus_collection: Mapped[str | None] = mapped_column(String, nullable=True)
    milvus_object_id: Mapped[str | None] = mapped_column(String, nullable=True)
    has_face_embedding: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_vl_embedding: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class VideoStream(Base):
    sampling_budget: Mapped["StreamSamplingBudget | None"] = relationship(
        "StreamSamplingBudget", uselist=False, lazy="selectin", viewonly=True
    )
    pipeline_health: Mapped["StreamPipelineHealth | None"] = relationship(
        "StreamPipelineHealth", uselist=False, lazy="selectin", viewonly=True
    )
    __tablename__ = "video_streams"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String, nullable=False, index=True)
    stream_url: Mapped[str] = mapped_column(String, nullable=False)
    protocol: Mapped[str] = mapped_column(String, nullable=False, default="rtsp")
    status: Mapped[str] = mapped_column(String, nullable=False, default="stopped", index=True)
    camera_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True, index=True)
    location_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True, index=True)
    # There is no Location entity; camera_name already resolves from the stream's own name, and
    # without this the observation table shows a raw UUID where the place should be.
    location_name: Mapped[str | None] = mapped_column(String, nullable=True, index=True)
    frame_interval_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=2.0)
    reconnect_interval_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    counting_line: Mapped[dict[str, Any] | None] = mapped_column(json_type(), nullable=True)
    last_frame_image_id: Mapped[uuid.UUID | None] = mapped_column(
        GUID(), ForeignKey("images.id"), nullable=True
    )
    last_error: Mapped[str | None] = mapped_column(String, nullable=True)
    last_frame_read_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    consecutive_read_failures: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default="0",
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    stopped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )


class StreamCaptureSession(Base):
    """One decoder connection; reconnects never reuse a track namespace."""

    __tablename__ = "stream_capture_sessions"
    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    stream_id: Mapped[uuid.UUID] = mapped_column(GUID(), nullable=False, index=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class SingleCameraTrack(Base):
    """A continuous positional appearance, never a named person identity."""

    __tablename__ = "single_camera_tracks"
    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True)
    session_id: Mapped[uuid.UUID] = mapped_column(GUID(), nullable=False, index=True)
    camera_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), index=True)
    location_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), index=True)
    first_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # RTSP PTS is an offset, not a source wall-clock timestamp. NULL means unavailable.
    source_first_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    source_last_seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    first_crop_id: Mapped[uuid.UUID | None] = mapped_column(GUID())
    last_crop_id: Mapped[uuid.UUID | None] = mapped_column(GUID())
    best_crop_id: Mapped[uuid.UUID | None] = mapped_column(GUID())
    best_quality: Mapped[float | None] = mapped_column(Float)


class TrackMember(Base):
    __tablename__ = "track_members"
    track_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("single_camera_tracks.id", ondelete="CASCADE"), primary_key=True
    )
    crop_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("person_crops.id", ondelete="CASCADE"), primary_key=True, unique=True
    )
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    source_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    source_offset_seconds: Mapped[float | None] = mapped_column(Float)
    source_time_basis: Mapped[str | None] = mapped_column(String)
    quality: Mapped[float | None] = mapped_column(Float)


class CameraRecordingSegment(Base):
    """A locally registered recording interval; registration never contacts a camera."""

    __tablename__ = "camera_recording_segments"
    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    camera_id: Mapped[uuid.UUID] = mapped_column(GUID(), nullable=False, index=True)
    video_url: Mapped[str] = mapped_column(String, nullable=False)
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    time_basis: Mapped[str] = mapped_column(String, nullable=False)
    clock_offset_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class StreamPipelineHealth(Base):
    __tablename__ = "stream_pipeline_health"
    stream_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("video_streams.id", ondelete="CASCADE"), primary_key=True
    )
    last_capture_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_detection_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    last_ingest_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    capture_ms: Mapped[float | None] = mapped_column(Float)
    detection_ms: Mapped[float | None] = mapped_column(Float)
    ingest_ms: Mapped[float | None] = mapped_column(Float)
    stage: Mapped[str] = mapped_column(String, nullable=False, default="starting")
    skipped_detection_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_skip_reason: Mapped[str | None] = mapped_column(String)
    error_stage: Mapped[str | None] = mapped_column(String)
    error: Mapped[str | None] = mapped_column(String)


class StreamSamplingBudget(Base):
    __tablename__ = "stream_sampling_budgets"
    stream_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("video_streams.id", ondelete="CASCADE"), primary_key=True
    )
    motion_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    motion_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=3.0)
    full_frame_interval_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=30.0)
    detection_budget_ms_per_minute: Mapped[float] = mapped_column(Float, nullable=False, default=0)

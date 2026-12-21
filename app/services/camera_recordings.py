"""Resolve camera/time into controlled local segments, with explicit gaps and clocks."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config.settings import Settings
from app.models.media import CameraRecordingSegment, Image, PersonCrop, TrackMember
from app.schemas.media import CameraRecordingCreate, VideoPlaybackRead
from app.services.time_utils import database_datetime
from app.services.video_playback import video_playback_for_image


class CameraRecordingService:
    def __init__(self, db: Session, settings: Settings):
        self.db, self.settings = db, settings

    def _time(self, value: datetime) -> datetime:
        return database_datetime(value, self.settings, self.db.get_bind().dialect.name)

    def register(self, payload: CameraRecordingCreate) -> CameraRecordingSegment:
        # Reuse the playback path checks, including links/traversal and passive suffixes.
        check = video_playback_for_image(
            Image(
                image_url="",
                source_type="video_frame",
                source_video_url=payload.video_url,
                video_offset_seconds=0,
            ),
            self.settings,
        )
        if not check.available:
            raise ValueError(f"Recording unavailable: {check.reason}")
        values = payload.model_dump()
        for key in ("start_at", "end_at", "expires_at"):
            if values[key] is not None:
                values[key] = self._time(values[key])
        if values["end_at"] <= values["start_at"]:
            raise ValueError("end_at must be after start_at")
        existing = self.db.scalar(
            select(CameraRecordingSegment).where(
                CameraRecordingSegment.camera_id == payload.camera_id,
                CameraRecordingSegment.video_url == payload.video_url,
                CameraRecordingSegment.start_at == values["start_at"],
            )
        )
        if existing is not None:
            for key, value in values.items():
                setattr(existing, key, value)
            return existing
        row = CameraRecordingSegment(**values)
        self.db.add(row)
        self.db.flush()
        return row

    def for_image(self, image: Image) -> VideoPlaybackRead:
        if image.camera_id is None or image.captured_at is None:
            configured = (
                image.camera_id is not None
                and self.db.scalar(
                    select(CameraRecordingSegment.id)
                    .where(CameraRecordingSegment.camera_id == image.camera_id)
                    .limit(1)
                )
                is not None
            )
            return VideoPlaybackRead(
                available=False,
                source_type=image.source_type,
                reason="capture_time_unknown" if configured else "recording_not_configured",
            )
        return self.resolve(image.camera_id, image.captured_at, image=image)

    def resolve(
        self,
        camera_id: uuid.UUID,
        captured_at: datetime,
        *,
        image: Image | None = None,
    ) -> VideoPlaybackRead:
        rows = list(
            self.db.scalars(
                select(CameraRecordingSegment)
                .where(CameraRecordingSegment.camera_id == camera_id)
                .order_by(CameraRecordingSegment.start_at.desc(), CameraRecordingSegment.id)
            )
        )
        source_type = image.source_type if image is not None else "stream_frame"

        def unavailable(reason):
            return VideoPlaybackRead(
                available=False, source_type=source_type, captured_at=captured_at, reason=reason
            )

        if not rows:
            return unavailable("recording_not_configured")
        source_at = None
        if image is not None:
            source_at = self.db.scalar(
                select(TrackMember.source_at)
                .join(PersonCrop, PersonCrop.id == TrackMember.crop_id)
                .where(PersonCrop.image_id == image.id, TrackMember.source_at.is_not(None))
                .limit(1)
            )
        missing_source = False
        for segment in rows:
            if segment.time_basis == "source" and source_at is None:
                missing_source = True
                continue
            stamp = self._time(source_at if segment.time_basis == "source" else captured_at)
            adjusted = stamp + timedelta(seconds=segment.clock_offset_seconds)
            if not segment.start_at <= adjusted < segment.end_at:
                continue
            if segment.expires_at is not None and segment.expires_at <= self._time(
                datetime.now(UTC)
            ):
                return unavailable("recording_expired")
            result = video_playback_for_image(
                Image(
                    image_url="",
                    source_type="video_frame",
                    source_video_url=segment.video_url,
                    video_offset_seconds=(adjusted - segment.start_at).total_seconds(),
                    captured_at=captured_at,
                ),
                self.settings,
            )
            return result.model_copy(
                update={
                    "source_type": source_type,
                    "time_basis": segment.time_basis,
                    "recording_segment_id": segment.id,
                }
            )
        return unavailable("source_timestamp_unknown" if missing_source else "recording_gap")

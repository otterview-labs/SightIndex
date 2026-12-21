"""Persistent single-camera appearances. This service never assigns person identities."""

from __future__ import annotations

import math
import uuid
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config.settings import get_settings
from app.models.media import PersonCrop, SingleCameraTrack, StreamCaptureSession, TrackMember
from app.services.time_utils import database_datetime


class TrackService:
    def __init__(self, db: Session) -> None:
        self.db = db

    def _time(self, value: datetime) -> datetime:
        return database_datetime(value, get_settings(), self.db.get_bind().dialect.name)

    def start_session(self, stream_id: uuid.UUID, now: datetime) -> StreamCaptureSession:
        now = self._time(now)
        session = StreamCaptureSession(stream_id=stream_id, started_at=now)
        self.db.add(session)
        self.db.flush()
        return session

    def observe(
        self,
        track_ids: list[str],
        session: StreamCaptureSession,
        now: datetime,
        camera_id: uuid.UUID | None,
        location_id: uuid.UUID | None,
        *,
        source_at: datetime | None = None,
    ) -> None:
        now = self._time(now)
        source_at = self._time(source_at) if source_at is not None else None
        for value in set(track_ids):
            track_id = uuid.UUID(value)
            track = self.db.get(SingleCameraTrack, track_id)
            if track is None:
                track = SingleCameraTrack(
                    id=track_id,
                    session_id=session.id,
                    camera_id=camera_id,
                    location_id=location_id,
                    first_seen=now,
                    last_seen=now,
                    source_first_seen=source_at,
                    source_last_seen=source_at,
                )
                self.db.add(track)
            elif track.session_id != session.id:
                raise ValueError("A track cannot span decoder sessions")
            else:
                track.last_seen = now
                if source_at is not None:
                    track.source_first_seen = track.source_first_seen or source_at
                    track.source_last_seen = source_at
        self.db.flush()

    def record_samples(
        self,
        crops: list[PersonCrop],
        session: StreamCaptureSession,
        now: datetime,
        *,
        source_at: datetime | None = None,
        source_offset_seconds: float | None = None,
        source_time_basis: str | None = None,
    ) -> None:
        now = self._time(now)
        source_at = self._time(source_at) if source_at is not None else None
        for crop in crops:
            value = (crop.bbox or {}).get("track_id")
            if not value:
                continue  # Legacy crops have no persisted track; never infer one from a token.
            track = self.db.get(SingleCameraTrack, uuid.UUID(str(value)))
            if track is None or track.session_id != session.id:
                raise ValueError("Sample must belong to an observed track in this session")
            if self.db.get(TrackMember, (track.id, crop.id)) is not None:
                continue
            raw_quality = (crop.bbox.get("roi_quality") or {}).get("score")
            quality = (
                float(raw_quality)
                if isinstance(raw_quality, (int, float))
                and not isinstance(raw_quality, bool)
                and math.isfinite(raw_quality)
                and raw_quality >= 0
                else None
            )
            self.db.add(
                TrackMember(
                    track_id=track.id,
                    crop_id=crop.id,
                    received_at=now,
                    source_at=source_at,
                    source_offset_seconds=source_offset_seconds,
                    source_time_basis=source_time_basis,
                    quality=quality,
                )
            )
            track.first_crop_id = track.first_crop_id or crop.id
            track.last_crop_id = crop.id
            if track.best_crop_id is None or (
                quality is not None and (track.best_quality is None or quality > track.best_quality)
            ):
                track.best_crop_id, track.best_quality = crop.id, quality
            if source_at is not None:
                track.source_first_seen = track.source_first_seen or source_at
                track.source_last_seen = source_at
        self.db.flush()

    def members(self, track_id: uuid.UUID, *, limit: int = 100) -> list[PersonCrop]:
        """Return retained crops in capture order; deleted samples are naturally excluded."""
        return list(
            self.db.scalars(
                select(PersonCrop)
                .join(TrackMember, TrackMember.crop_id == PersonCrop.id)
                .where(TrackMember.track_id == track_id)
                .order_by(TrackMember.received_at, TrackMember.crop_id)
                .limit(limit)
            )
        )

    def members_for_crop(self, crop_id: uuid.UUID, *, limit: int = 3) -> list[PersonCrop]:
        track_id = self.db.scalar(
            select(TrackMember.track_id).where(TrackMember.crop_id == crop_id)
        )
        if track_id is None:
            crop = self.db.get(PersonCrop, crop_id)
            return [crop] if crop is not None else []
        return self.members(track_id, limit=limit)

    def decorate(self, rows: list) -> list:
        """Attach optional response facts without changing the legacy observation table."""
        if not rows:
            return rows
        pairs = self.db.execute(
            select(TrackMember, SingleCameraTrack)
            .join(SingleCameraTrack, SingleCameraTrack.id == TrackMember.track_id)
            .where(TrackMember.crop_id.in_([row.crop_id for row in rows]))
        ).all()
        by_crop = {member.crop_id: (member, track) for member, track in pairs}
        track_ids = [track.id for _, track in pairs]
        members: dict[uuid.UUID, list[uuid.UUID]] = {}
        if track_ids:
            for track_id, crop_id in self.db.execute(
                select(TrackMember.track_id, TrackMember.crop_id)
                .join(PersonCrop, PersonCrop.id == TrackMember.crop_id)
                .where(TrackMember.track_id.in_(track_ids))
                .order_by(TrackMember.received_at, TrackMember.crop_id)
            ):
                members.setdefault(track_id, []).append(crop_id)
        for row in rows:
            pair = by_crop.get(row.crop_id)
            if pair is None:
                continue
            member, track = pair
            row.track_id = track.id
            row.stream_session_id = track.session_id
            row.first_seen = track.first_seen
            row.last_seen = track.last_seen
            row.first_crop_id = track.first_crop_id
            row.best_crop_id = track.best_crop_id
            row.last_crop_id = track.last_crop_id
            row.member_crop_ids = members.get(track.id, [])
            row.received_at = member.received_at
            row.source_at = member.source_at
            row.source_offset_seconds = member.source_offset_seconds
            row.time_basis = "received"
            row.source_first_seen = track.source_first_seen
            row.source_last_seen = track.source_last_seen
            row.source_time_basis = member.source_time_basis
        return rows

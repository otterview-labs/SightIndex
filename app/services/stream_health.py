"""Small persisted per-stream stage timings; camera loops retain independent ownership."""

import uuid
from datetime import datetime

from sqlalchemy.orm import Session

from app.models.media import StreamPipelineHealth


class StreamHealthService:
    def __init__(self, db: Session):
        self.db = db

    def record(self, stream_id: uuid.UUID, stage: str, now: datetime, elapsed_ms: float) -> None:
        if stage not in {"capture", "detection", "ingest"}:
            raise ValueError("Unknown stream stage")
        row = self.db.get(StreamPipelineHealth, stream_id)
        if row is None:
            row = StreamPipelineHealth(stream_id=stream_id)
            self.db.add(row)
        setattr(row, f"last_{stage}_at", now)
        setattr(row, f"{stage}_ms", max(elapsed_ms, 0))
        row.stage = stage
        if row.error_stage == stage:
            row.error = row.error_stage = None
        self.db.flush()

    def skip(self, stream_id: uuid.UUID, reason: str) -> None:
        row = self.db.get(StreamPipelineHealth, stream_id)
        if row is None:
            row = StreamPipelineHealth(stream_id=stream_id)
            self.db.add(row)
        row.skipped_detection_frames = (row.skipped_detection_frames or 0) + 1
        row.last_skip_reason = reason
        self.db.flush()

    def fail(self, stream_id: uuid.UUID, stage: str, message: str) -> None:
        row = self.db.get(StreamPipelineHealth, stream_id)
        if row is None:
            row = StreamPipelineHealth(stream_id=stream_id)
            self.db.add(row)
        row.stage, row.error_stage, row.error = "error", stage, message
        self.db.flush()

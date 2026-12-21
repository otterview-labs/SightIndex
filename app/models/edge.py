"""Isolated edge evidence and vector namespace; no production identity writes."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, String, UniqueConstraint, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base
from app.models.types import GUID, json_type


class EdgeEvent(Base):
    __tablename__ = "edge_events"
    __table_args__ = (UniqueConstraint("space_id", "device_id", "event_id"),)

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    space_id: Mapped[str] = mapped_column(String, index=True)
    device_id: Mapped[str] = mapped_column(String, index=True)
    event_id: Mapped[str] = mapped_column(String)
    model_version: Mapped[str] = mapped_column(String, index=True)
    preprocessing_version: Mapped[str] = mapped_column(String, index=True)
    fingerprint: Mapped[str] = mapped_column(String)
    payload: Mapped[dict] = mapped_column(json_type())
    evidence: Mapped[dict] = mapped_column(json_type(), default=dict)
    captured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

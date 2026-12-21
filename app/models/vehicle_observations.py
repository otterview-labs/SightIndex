"""Vehicle observations share frame provenance but never enter person identity tables."""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.session import Base
from app.models.types import GUID, json_type


class VehicleObservation(Base):
    __tablename__ = "vehicle_observations"

    id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    image_id: Mapped[uuid.UUID] = mapped_column(GUID(), ForeignKey("images.id"), index=True)
    camera_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True, index=True)
    location_id: Mapped[uuid.UUID | None] = mapped_column(GUID(), nullable=True)
    captured_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )
    crop_url: Mapped[str] = mapped_column(String)
    label: Mapped[str] = mapped_column(String, index=True)
    confidence: Mapped[float] = mapped_column(Float)
    bbox: Mapped[dict] = mapped_column(json_type())
    attributes: Mapped[dict] = mapped_column(json_type(), default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

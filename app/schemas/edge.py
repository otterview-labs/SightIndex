from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, FiniteFloat


class EdgeProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    device_id: str = Field(min_length=1, max_length=120)
    camera_id: str | None = None
    enabled: bool = False
    hardware: Literal["rk3588", "rk3576", "rtx5090", "generic"]
    backend: Literal["rknn", "onnxruntime", "torchscript", "tensorrt"]
    model_version: str = Field(min_length=1, max_length=200)
    model_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    preprocessing_version: str = Field(min_length=1, max_length=200)
    input_size: tuple[int, int] = Field(min_length=2, max_length=2)
    embedding_dim: int = Field(ge=1, le=4096)
    validation_status: Literal["pending_device_validation", "verified"] = (
        "pending_device_validation"
    )
    known_limits: list[str] = Field(default_factory=list)


class EdgeEventRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    space_id: str = Field(min_length=1, max_length=120)
    device_id: str = Field(min_length=1, max_length=120)
    event_id: str = Field(min_length=1, max_length=200)
    camera_id: str | None = None
    captured_at: AwareDatetime
    object_type: Literal["person", "vehicle", "other"]
    model_version: str = Field(min_length=1, max_length=200)
    preprocessing_version: str = Field(min_length=1, max_length=200)
    bbox: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat] | None = None
    vector: list[FiniteFloat] | None = Field(default=None, min_length=1, max_length=4096)
    attributes: dict = Field(default_factory=dict)


class EdgeSearchRequest(BaseModel):
    space_id: str
    model_version: str
    preprocessing_version: str
    vector: list[FiniteFloat] = Field(min_length=1, max_length=4096)
    top_k: int = Field(default=10, ge=1, le=100)
    object_type: Literal["person", "vehicle", "other"] = "person"
    camera_id: str | None = None
    start_time: AwareDatetime | None = None
    end_time: AwareDatetime | None = None

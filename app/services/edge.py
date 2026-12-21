"""Cloud ingest contract for edge metadata/evidence, with strict deployment profiles."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from app.schemas.edge import EdgeProfile


def profiles() -> list[EdgeProfile]:
    path = os.environ.get("SIGHTINDEX_EDGE_DEVICE_CONFIG")
    if not path:
        return []
    rows = json.loads(Path(path).read_text())
    profiles = [EdgeProfile.model_validate(row) for row in rows]
    if len({profile.device_id for profile in profiles}) != len(profiles):
        raise ValueError("边缘设备配置的 device_id 重复")
    if any(min(profile.input_size) <= 0 for profile in profiles):
        raise ValueError("模型输入尺寸必须为正数")
    return profiles


def canonical(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()

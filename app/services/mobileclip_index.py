"""Durable MobileCLIP image/crop vectors, separate from VL and identity spaces."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
from sqlalchemy import select

from app.models.media import Image, PersonCrop
from app.models.vectors import VLEmbedding
from app.services.t04_retrieval import (
    PilotUnavailable,
    T04Models,
    load_pixels,
    media_path,
    model_directory,
)

TARGETS = ("mobileclip_image", "mobileclip_person_crop")


@lru_cache(maxsize=8)
def _signature(path: Path, modified: int, size: int) -> str:
    return "mobileclip-t04-fx16-v1:" + hashlib.sha256(path.read_bytes()).hexdigest()


def model_signature(root: Path) -> str:
    path = model_directory(root) / "clip-fx16.pt"
    if not path.is_file():
        raise PilotUnavailable("MobileCLIP 图片编码器缺失")
    stat = path.stat()
    return _signature(path, stat.st_mtime_ns, stat.st_size)


def write_vector(db, settings, root: Path, target: str, object_id):
    if root is None:
        raise PilotUnavailable("MobileCLIP 图片编码器未配置")
    record = Image if target == TARGETS[0] else PersonCrop
    row = db.get(record, object_id)
    if row is None:
        return None
    path = media_path(settings.data_dir, row.image_url if record is Image else row.crop_url)
    if path is None:
        raise PilotUnavailable("MobileCLIP 源图片文件缺失")
    signature = model_signature(root)
    vector = T04Models(root).embed("mobileclip", load_pixels(path))
    if model_signature(root) != signature:
        raise PilotUnavailable("MobileCLIP 模型在编码期间发生变化，请重试")
    return signature, vector.tolist()


def record_vector(db, target, object_id, result):
    storage_target = target + "@" + result[0]
    row = db.scalar(
        select(VLEmbedding).where(
            VLEmbedding.object_type == storage_target,
            VLEmbedding.object_id == object_id,
        )
    )
    if row is None:
        row = VLEmbedding(object_type=storage_target, object_id=object_id)
        db.add(row)
    row.embedding_model, row.embedding = result
    row.embedding_dim = 512


def read_vectors(db, root: Path, target: str):
    rows = db.scalars(
        select(VLEmbedding).where(
            VLEmbedding.object_type.in_(
                ("mobileclip_" + target, "mobileclip_" + target + "@" + model_signature(root))
            ),
            VLEmbedding.embedding_model == model_signature(root),
            VLEmbedding.embedding_dim == 512,
        )
    )
    valid = []
    for row in rows:
        vector = np.asarray(row.embedding, dtype=np.float32)
        if vector.shape == (512,) and np.isfinite(vector).all():
            valid.append((row.object_id, vector))
    return valid

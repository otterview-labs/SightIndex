"""Small, versioned T04 pilot indexes. Live identity tables are read only."""

from __future__ import annotations

import math
import os
import uuid
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.media import Image as ImageRow
from app.models.media import PersonCrop
from app.schemas.media import ImageSearchRequest, SearchResultItem
from app.services.time_utils import database_search_filters

MODEL_FILES = {
    "mobileclip": "clip-fx16",
    "reid": "reid",
    "face": "face-embedding",
    "face-det": "face-det",
    "plate-det": "plate-det",
    "plate-read": "plate-read",
    "pose": "pose",
    "clothes-upper": "clothes-upper",
    "clothes-lower": "clothes-lower",
    "vehicle-color": "vehicle-color",
    "vehicle-utility": "vehicle-utility",
}
INDEX_VERSION = "t04-fx16-bpbreid-face-v1"
NATIVE_REID_INDEX_VERSION = "focusai-t04-bpbreid-native-box-v1"
# Referenced by the LPR decoder at ai_grpc_server:0x68714.
PLATE_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_MODEL_LOCK = Lock()


class PilotUnavailable(RuntimeError):
    pass


def pilot_directory() -> Path | None:
    value = os.environ.get("SIGHTINDEX_T04_PILOT_DIR")
    return Path(value) if value else None


def media_path(root: Path, url: str | None) -> Path | None:
    if not url or not url.startswith("/data/"):
        return None
    root = root.resolve()
    path = (root / url.removeprefix("/data/")).resolve()
    return path if path.is_relative_to(root) and path.is_file() else None


def load_pixels(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def native_person_crop(frame: Image.Image, bbox: dict) -> Image.Image:
    x, y, width, height = (float(bbox[key]) for key in ("x", "y", "width", "height"))
    if bbox.get("frame_width", frame.width) != frame.width or (
        bbox.get("frame_height", frame.height) != frame.height
    ):
        raise ValueError("人体框与原图尺寸不一致")
    rect = (
        max(0, math.floor(x)),
        max(0, math.floor(y)),
        min(frame.width, math.ceil(x + width)),
        min(frame.height, math.ceil(y + height)),
    )
    if rect[0] >= rect[2] or rect[1] >= rect[3]:
        raise ValueError("无有效人体框")
    return frame.crop(rect)


def model_directory(root: Path) -> Path:
    """Accept the pilot layout, the extracted delivery tree, or its direct weights directory."""
    candidates = (root / "models", root / "analysis" / "T04-PyTorch模型", root)
    for path in candidates:
        if (path / "clip-fx16.pt").is_file():
            return path
    return next(
        (
            path
            for path in candidates
            if any((path / f"{name}.pt").is_file() for name in MODEL_FILES.values())
        ),
        candidates[0],
    )


@lru_cache(maxsize=len(MODEL_FILES))
def _load_model(root: Path, kind: str, device: str, signature=None):
    import torch

    model_path = model_directory(root) / (MODEL_FILES[kind] + ".pt")
    if not model_path.is_file():
        raise PilotUnavailable(f"T04 {kind} 模型文件缺失")
    return torch.jit.load(str(model_path), map_location=device).eval()


class T04Models:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.device = os.environ.get("SIGHTINDEX_T04_DEVICE", "cpu")

    def run(self, kind: str, photo: Image.Image, size: tuple[int, int], *, fit: bool = False):
        import torch

        resized = (
            ImageOps.fit(photo, size, method=Image.Resampling.BICUBIC)
            if fit
            else photo.resize(size, Image.Resampling.BILINEAR)
        )
        tensor = torch.from_numpy(np.array(resized, dtype=np.uint8)[None]).to(self.device)
        with _MODEL_LOCK:
            model_path = model_directory(self.root) / (MODEL_FILES[kind] + ".pt")
            stat = model_path.stat() if model_path.is_file() else None
            signature = (stat.st_mtime_ns, stat.st_size) if stat else None
            model = _load_model(self.root, kind, self.device, signature)
        with torch.inference_mode():
            outputs = model(tensor)
        if isinstance(outputs, torch.Tensor):
            outputs = (outputs,)
        return tuple(out.float().cpu().numpy() for out in outputs)

    def embed(self, kind: str, photo: Image.Image) -> np.ndarray | None:
        if kind == "mobileclip":
            out = self.run(kind, photo, (224, 224), fit=True)[0]
        elif kind == "reid":
            out = self.run(kind, photo, (128, 256))[0]
        elif kind == "face":
            face = self.face_crop(photo)
            if face is None:
                return None
            out = self.run(kind, face, (112, 112))[0]
        else:
            raise ValueError("未知的 T04 向量类型")
        vec = out.reshape(-1)
        norm = np.linalg.norm(vec)
        if vec.size != 512 or not np.isfinite(norm) or norm <= 0:
            raise PilotUnavailable(f"T04 {kind} 返回无效向量")
        return vec / norm

    def face_crop(self, photo: Image.Image, *, minimum_side: int = 24) -> Image.Image | None:
        # The firmware face head exports three raw levels. Layout is DFL(64), class(1),
        # then five landmark triplets(15). Keep the highest confidence usable face.
        scores = []
        levels = self.run("face-det", photo, (320, 320))
        for level in levels:
            plane = level[0, 64]
            y, x = np.unravel_index(plane.argmax(), plane.shape)
            scores.append((float(plane[y, x]), level[0, :, y, x], x, y, 320 / plane.shape[0]))
        logit, head, x, y, stride = max(scores, key=lambda item: item[0])
        if logit < np.log(0.555 / (1 - 0.555)):
            return None
        logits = head[:64].reshape(4, 16)
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        d = (probabilities @ np.arange(16)) / probabilities.sum(axis=1)
        sx, sy = photo.width / 320, photo.height / 320
        x0, y0, x1, y1 = (
            np.array([x + 0.5 - d[0], y + 0.5 - d[1], x + 0.5 + d[2], y + 0.5 + d[3]])
            * stride
            * [sx, sy, sx, sy]
        )
        if min(x1 - x0, y1 - y0) < minimum_side:
            return None
        # Landmark ordering/alignment has not been calibrated on this graph. Use the face box
        # with a small margin for candidate evaluation.
        pad = min(x1 - x0, y1 - y0) * 0.12
        box = (
            max(0, x0 - pad),
            max(0, y0 - pad),
            min(photo.width, x1 + pad),
            min(photo.height, y1 + pad),
        )
        return photo.crop(box)

    def plates(self, photo: Image.Image, alphabet: str | None = None) -> list[dict]:
        boxes, confs = self.run("plate-det", photo, (320, 320))
        centers, sizes = np.split(boxes.reshape(-1, 4), 2, axis=1)
        boxes = np.concatenate((centers - sizes / 2, centers + sizes / 2), axis=1)
        confs = confs.ravel()
        ordered = np.flatnonzero(confs >= 0.75)
        ordered = ordered[np.argsort(-confs[ordered], kind="stable")]
        kept: list[np.ndarray] = []
        results = []
        for i in ordered:
            box = boxes[i]
            if any(_iou(box, previous) > 0.5 for previous in kept):
                continue
            kept.append(box)
            scaled = box * np.array([photo.width / 320, photo.height / 320] * 2)
            x0, y0, x1, y1 = np.clip(scaled, 0, [photo.width, photo.height] * 2).astype(int)
            if x1 - x0 < 12 or y1 - y0 < 8:
                continue
            result = {
                "box": [int(x0), int(y0), int(x1), int(y1)],
                "score": float(confs[i]),
            }
            try:
                scores = self.run("plate-read", photo.crop((x0, y0, x1, y1)), (94, 36))[0]
                indices = _ctc_indices(scores[:, 0])
                result["character_indices"] = indices
                if alphabet and len(alphabet) == len(set(alphabet)) == 36:
                    result["text"] = "".join(alphabet[j] for j in indices)
                    result["text_kind"] = "latin_alphanumeric"
            except (OSError, RuntimeError, ValueError):
                result["latin_status"] = "model_unavailable"
            from app.services.plate_ocr import recognize_domestic

            result["domestic_ocr"] = recognize_domestic(photo.crop((x0, y0, x1, y1)))
            if result["domestic_ocr"].get("status") == "available":
                result["domestic_text"] = result["domestic_ocr"]["text"]
                result["domestic_confidence"] = result["domestic_ocr"]["confidence"]
            results.append(result)
            if len(results) == 10:
                break
        return results


def read_plates_by_image(db: Session, settings, root: Path, image_id: uuid.UUID) -> list[dict]:
    row = db.get(ImageRow, image_id)
    path = media_path(settings.data_dir, row.image_url) if row else None
    if path is None:
        raise LookupError("源图片文件不存在")
    return T04Models(root).plates(load_pixels(path), PLATE_ALPHABET)


def _iou(a, b) -> float:
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = float(np.prod(overlap))
    union = np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - intersection
    return intersection / union if union > 0 else 0.0


def _ctc_indices(scores: np.ndarray) -> list[int]:
    path = scores.argmax(axis=1)
    return [
        int(value)
        for i, value in enumerate(path)
        if value != 36 and (i == 0 or value != path[i - 1])
    ]


@lru_cache(maxsize=16)
def _read_index(
    path: Path, file_signature: tuple[int, int], index_version: str = INDEX_VERSION
) -> tuple[list[uuid.UUID], np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        if str(data["version"].item()) != index_version:
            raise PilotUnavailable("T04 索引版本不兼容")
        ids = [uuid.UUID(value) for value in data["ids"].tolist()]
        vectors = data["vectors"]
        if vectors.shape != (len(ids), 512) or not np.isfinite(vectors).all():
            raise PilotUnavailable("T04 索引向量维度或数值无效")
        return ids, vectors


_INDEX_FILES = {
    ("mobileclip", "image"): "mobileclip-image.npz",
    ("mobileclip", "person_crop"): "mobileclip-person_crop.npz",
    ("reid", "person_crop"): "reid-person_crop.npz",
    ("reid-native", "person_crop"): "reid-native-person_crop.npz",
    ("face", "person_crop"): "face-person_crop.npz",
}


def index_path(root: Path, kind: str, target: str) -> Path:
    filename = _INDEX_FILES.get((kind, target))
    if filename is None:
        raise ValueError("检索类型与图片目标不匹配")
    directory = root / "pilot"
    path = directory / filename
    if directory.is_symlink() or path.is_symlink():
        raise PilotUnavailable("实验索引目录或文件不可用")
    return path


def search_pilot(db: Session, settings, root: Path, payload: ImageSearchRequest, kind: str):
    started = perf_counter()
    is_crop = payload.target == "person_crop"
    if payload.target not in {"person_crop", "image"} or (kind != "mobileclip" and not is_crop):
        raise ValueError("检索类型与图片目标不匹配")
    filters = database_search_filters(payload.filters, settings, db.get_bind().dialect.name)
    if filters.extra:
        raise ValueError("相似度检索不支持额外标签")
    use_native_reid = kind == "reid" and os.environ.get("SIGHTINDEX_FOCUSAI_NATIVE_REID") == "1"
    file = index_path(root, "reid-native" if use_native_reid else kind, payload.target)
    ids, vectors = [], np.empty((0, 512), dtype=np.float32)
    if file.is_file():
        stat = file.stat()
        index_version = NATIVE_REID_INDEX_VERSION if use_native_reid else INDEX_VERSION
        ids, vectors = _read_index(file, (stat.st_mtime_ns, stat.st_size), index_version)
    if kind == "mobileclip":
        from app.services.mobileclip_index import read_vectors

        merged = dict(zip(ids, vectors, strict=True))
        merged.update(read_vectors(db, root, payload.target))
        ids = list(merged)
        vectors = np.asarray(list(merged.values()), dtype=np.float32).reshape(-1, 512)
    elif not file.is_file():
        raise PilotUnavailable(f"{kind} 实验索引尚未建立")
    image = db.get(ImageRow, payload.image_id)
    if image is None:
        raise LookupError("源图片不存在")
    source_url = image.image_url
    native_box = None
    if is_crop:
        crops = db.scalars(select(PersonCrop).where(PersonCrop.image_id == image.id)).all()
        if payload.source_crop_id is not None:
            crops = [crop for crop in crops if crop.id == payload.source_crop_id]
            if not crops:
                raise ValueError("所选人体裁剪不属于源图片")
        elif len(crops) > 1:
            raise ValueError("源图片包含多个人，请先选择一个人物")
        if crops:
            if use_native_reid:
                native_box = crops[0].bbox
            else:
                source_url = crops[0].crop_url
    source = media_path(settings.data_dir, source_url)
    if source is None:
        raise LookupError("源图片文件不存在")
    photo = load_pixels(source)
    if native_box is not None:
        photo = native_person_crop(photo, native_box)
    query = T04Models(root).embed(kind, photo)
    embed_ms = (perf_counter() - started) * 1000
    if query is None:
        return [], embed_ms, (perf_counter() - started) * 1000
    record = PersonCrop if is_crop else ImageRow
    stmt = select(record).where(record.id.in_(ids))
    for name in ("camera_id", "location_id", "person_id"):
        value = getattr(filters, name)
        if value is not None:
            if not hasattr(record, name):
                raise ValueError("整帧相似度检索不支持人员筛选")
            stmt = stmt.where(getattr(record, name) == value)
    if filters.start_time is not None:
        stmt = stmt.where(record.captured_at >= filters.start_time)
    if filters.end_time is not None:
        stmt = stmt.where(record.captured_at <= filters.end_time)
    rows = {row.id: row for row in db.scalars(stmt)}
    scored = vectors @ query
    ranked = []
    seen = set()
    for i in np.argsort(-scored, kind="stable"):
        row = rows.get(ids[i])
        if row is None:
            continue
        target_image_id = row.image_id if is_crop else row.id
        if target_image_id == image.id or target_image_id in seen:
            continue
        target_image = db.get(ImageRow, target_image_id) if is_crop else row
        url = row.crop_url if is_crop else row.image_url
        if target_image is None or media_path(settings.data_dir, url) is None:
            continue
        seen.add(target_image_id)
        ranked.append(
            SearchResultItem(
                crop_id=row.id if is_crop else None,
                image_id=target_image_id,
                image_url=target_image.thumbnail_url or target_image.image_url,
                crop_url=url if is_crop else None,
                score=float(scored[i]),
                captured_at=row.captured_at,
                camera_id=row.camera_id,
                location_id=row.location_id,
            )
        )
        if len(ranked) == payload.top_k:
            break
    return ranked, embed_ms, (perf_counter() - started) * 1000

"""Recheck person accessories in native image regions using the configured visual encoder."""
from collections import OrderedDict
from threading import Lock
from pathlib import Path
from tempfile import TemporaryDirectory

from sqlalchemy import select

from app.models.media import Image, PersonCrop
from app.services.vector_index import VectorSearchHit

ACCESSORIES = {
    "glasses": {"眼镜", "戴眼镜", "戴眼镜的人", "戴眼镜的人员", "戴着眼镜的人"},
    "shades": {"墨镜", "太阳镜", "戴墨镜", "戴墨镜的人", "戴太阳镜的人", "戴着墨镜的人"},
    "bag": {"手提包", "手拎包", "拿手提包的人", "提着包的人", "手提包的人", "拿着手提包的人"},
}
EYE_PROMPTS = (
    "a close-up of a face wearing eyeglasses with clear lenses",
    "a face wearing dark sunglasses",
    "a face without eyewear",
)
BAG_PROMPTS = (
    "a hand holding a handbag or briefcase by its handles",
    "a person standing with empty hands",
)


def accessory_kind(term):
    return next((key for key, terms in ACCESSORIES.items() if term in terms), None)


def region_score(kind, scores):
    if kind == "bag":
        bag, empty = scores
        return bag if bag >= 0.30 and bag > empty + 0.04 else None
    clear, dark, bare = scores
    if kind == "shades" and dark <= clear + 0.02:
        return None
    eyewear = max(clear, dark)
    return eyewear if eyewear >= 0.38 and eyewear > bare + 0.01 else None


_cache = OrderedDict()
_cache_lock = Lock()


def _cached_region(service, path, rect, directory):
    from PIL import Image as Photo
    settings = service.settings
    key = (path, path.stat().st_mtime_ns, rect, settings.visual_embedding_model,
           settings.visual_embedding_service_url, settings.visual_embedding_instruction,
           settings.visual_embedding_dim, settings.visual_embedding_provider)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    with Photo.open(path) as photo, TemporaryDirectory(dir=directory) as folder:
        dest = Path(folder) / "region.jpg"
        photo.crop(rect).convert("RGB").save(dest, quality=95)
        vector = service.index.visual_embedding.embed_image(dest)
    with _cache_lock:
        _cache[key] = vector
        if len(_cache) > 512:
            _cache.popitem(last=False)
    return vector


def accessory_hits(service, hits, kind, person_id):
    import numpy as np

    prompts = BAG_PROMPTS if kind == "bag" else EYE_PROMPTS
    matrix = np.asarray([service.index._embed_text_query(text) for text in prompts])
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    candidates = {hit.object_id: hit.score for hit in hits}
    stmt = select(Image.id, Image.image_url, PersonCrop.bbox).join(
        PersonCrop, PersonCrop.image_id == Image.id
    ).where(Image.id.in_(candidates))
    if person_id:
        stmt = stmt.where(PersonCrop.person_id == person_id)
    root = service.settings.data_dir.resolve()
    best = {}
    for key, url, box in service.db.execute(stmt):
        if not url.startswith("/data/") or not isinstance(box, dict):
            continue
        path = (root / url.removeprefix("/data/")).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            continue
        try:
            x, y, w, h = (int(box[k]) for k in ("x", "y", "width", "height"))
            if min(w, h) < 32:
                continue
            from PIL import Image as Photo
            with Photo.open(path) as photo:
                width, height = photo.size
            if kind == "bag":
                rect = (0, y + int(0.35 * h), width, min(height, y + h))
            else:
                rect = (max(0, x), max(0, y), min(width, x+w), min(height, y+int(min(0.55*h, 0.88*w))))
            if rect[2] <= rect[0] or rect[3] <= rect[1]:
                continue
            vector = _cached_region(service, path, rect, root)
        except (KeyError, TypeError, ValueError, OSError, OverflowError):
            continue
        score = region_score(kind, matrix @ vector / max(float(np.linalg.norm(vector)), 1e-12))
        if score is not None:
            best[key] = max(best.get(key, 0.0), float(score))
    return [VectorSearchHit(object_id=key, score=score) for key, score in best.items()]

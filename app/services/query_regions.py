"""Use the same oriented pixels for interactive person selection and the query embedding."""

import json
from pathlib import Path

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.services.storage import _open_supported_image


def oriented_query(file: UploadFile, settings) -> Image.Image:
    try:
        with _open_supported_image(file.file) as raw:
            if raw.width * raw.height > settings.upload_image_max_pixels:
                raise HTTPException(413, "图片尺寸超出限制")
            return ImageOps.exif_transpose(raw).convert("RGB")
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "无法读取查询图片") from exc


def save_query_region(file: UploadFile, settings, region: str, path: Path) -> None:
    with oriented_query(file, settings) as photo:
        try:
            box = json.loads(region)
            if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
                raise ValueError
            x, y, w, h = box
            if min(x, y) < 0 or min(w, h) < 1 or x + w > photo.width or y + h > photo.height:
                raise ValueError
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, "所选人体框超出图片范围") from exc
        photo.crop((x, y, x + w, y + h)).save(path, format="PNG")

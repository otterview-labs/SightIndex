from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import anyio
from PIL import Image
from starlette.datastructures import Headers, QueryParams
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse, Response
from starlette.staticfiles import StaticFiles
from starlette.types import Scope

from app.services.storage import IMAGE_SUFFIXES, VIDEO_SUFFIXES, _open_supported_image

PREVIEW_SIZES = {"320": 320, "640": 640}


@lru_cache(maxsize=128)
def _preview_jpeg(path: str, source_etag: str, size: int) -> bytes:
    # source_etag is part of the cache key so replacing a frame invalidates the preview.
    with Path(path).open("rb") as file, _open_supported_image(file) as source:
        source.thumbnail((size, size), Image.Resampling.LANCZOS)
        with BytesIO() as output:
            source.convert("RGB").save(output, format="JPEG", quality=76, optimize=True)
            return output.getvalue()


class MediaStaticFiles(StaticFiles):
    """Serve passive media and bounded, cached JPEG previews on the same auth boundary."""

    _preview_limiter = anyio.CapacityLimiter(4)

    async def get_response(self, path: str, scope: Scope) -> Response:
        suffix = Path(path).suffix.lower()
        if suffix not in IMAGE_SUFFIXES | VIDEO_SUFFIXES:
            raise HTTPException(status_code=404)
        requested = QueryParams(scope.get("query_string", b"")).get("preview")
        if requested is None:
            response = await super().get_response(path, scope)
        else:
            size = PREVIEW_SIZES.get(requested)
            if suffix not in IMAGE_SUFFIXES or size is None:
                raise HTTPException(status_code=400)
            response = await self._get_preview(path, scope, size)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'none'; sandbox"
        return response

    async def _get_preview(self, path: str, scope: Scope, size: int) -> Response:
        # Let StaticFiles resolve and validate the original path, but don't apply the
        # original file's conditional/range request to the transformed representation.
        source = await super().get_response(path, {**scope, "headers": []})
        if not isinstance(source, FileResponse):
            raise HTTPException(status_code=404)

        source_etag = source.headers["etag"]
        revision = sha256(f"{source_etag}:{size}:jpeg-v1".encode()).hexdigest()
        headers = {
            "ETag": f'"{revision}"',
            "Cache-Control": "private, max-age=3600",
        }
        request_headers = Headers(scope=scope)
        if self.is_not_modified(Headers(headers), request_headers):
            return Response(status_code=304, headers=headers)
        try:
            data = await anyio.to_thread.run_sync(
                _preview_jpeg, str(source.path), source_etag, size, limiter=self._preview_limiter
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404) from exc
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(status_code=422, detail="Image preview unavailable") from exc
        headers["Content-Length"] = str(len(data))
        return Response(
            content=data if scope["method"] == "GET" else b"",
            headers=headers,
            media_type="image/jpeg",
        )

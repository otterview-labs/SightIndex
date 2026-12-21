import base64
import binascii
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.api.media_files import MediaStaticFiles
from app.api.router import api_router, openai_compatible_router
from app.api.scene_summary import router as scene_summary_router
from app.api.upload_limits import UploadSizeLimitMiddleware
from app.config.settings import Settings, get_settings
from app.db.session import SessionLocal, init_db
from app.models.media import VideoStream
from app.public_demo import PublicDemoGuard, validate_public_demo
from app.services.reid_timings import ReidTimingMiddleware
from app.services.storage import InvalidUploadError, StorageService
from app.services.stream_runtime import stream_runtime
from app.services.vector_index_queue import attribute_queue, vector_index_queue

logger = logging.getLogger(__name__)

NO_CACHE_HEADERS = {"Cache-Control": "no-store"}
# Built by `npm run build` in frontend/ at deploy time; not committed.
FRONTEND_DIST = Path(__file__).parent / "frontend" / "dist"
AUTH_EXEMPT_PATHS = {
    "/health",
    "/v1/embeddings",
    "/api/embeddings/visual",
    "/api/embeddings/image-vector",
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    StorageService(settings).ensure_dirs()
    if settings.auto_create_tables:
        init_db()
    vector_index_queue.start(settings)
    attribute_queue.start(settings)
    if settings.stream_autostart_running:
        _autostart_running_streams()
    try:
        yield
    finally:
        stream_runtime.stop_all()
        attribute_queue.stop()
        vector_index_queue.stop()


def create_app() -> FastAPI:
    settings = get_settings()
    if settings.public_demo_read_only:
        validate_public_demo(settings)
    StorageService(settings).ensure_dirs()
    app = FastAPI(
        title=settings.app_name,
        lifespan=lifespan,
        docs_url=None if settings.public_demo_read_only else "/docs",
        redoc_url=None if settings.public_demo_read_only else "/redoc",
        openapi_url=None if settings.public_demo_read_only else "/openapi.json",
    )
    app.add_middleware(UploadSizeLimitMiddleware, settings=settings)
    app.add_middleware(ReidTimingMiddleware)

    @app.exception_handler(InvalidUploadError)
    async def invalid_upload(_: Request, exc: InvalidUploadError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    if settings.app_basic_auth_username and settings.app_basic_auth_password:
        app.middleware("http")(_basic_auth_middleware(settings))
    if settings.public_demo_read_only:
        app.add_middleware(PublicDemoGuard)
    app.include_router(api_router)
    app.include_router(openai_compatible_router)
    app.include_router(scene_summary_router)
    app.mount("/data", MediaStaticFiles(directory=settings.data_dir), name="data")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    _mount_frontend(app)
    return app


def _mount_frontend(app: FastAPI) -> None:
    """Serve the built Vue SPA, or explain how to build it if the bundle is missing.

    Hashed assets under /assets are immutable and cached hard; index.html is not, so a redeploy
    is picked up on the next load. Every other unmatched GET falls back to index.html because
    the router runs in history mode -- without that, opening /faces directly would 404.
    """

    index_file = FRONTEND_DIST / "index.html"

    @app.get("/api/{missing_path:path}", include_in_schema=False)
    def missing_api(missing_path: str) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "API endpoint not found"})

    @app.get("/v1/{missing_path:path}", include_in_schema=False)
    def missing_openai_api(missing_path: str) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": "API endpoint not found"})

    if index_file.is_symlink() or not index_file.is_file():
        logger.warning(
            "frontend bundle missing at %s; run `npm ci && npm run build` in frontend/",
            FRONTEND_DIST,
        )

        @app.get("/{_path:path}", include_in_schema=False)
        def frontend_missing(_path: str) -> Response:
            return Response(
                status_code=503,
                media_type="text/plain; charset=utf-8",
                content="前端未构建。请在 frontend/ 执行:\n  npm ci && npm run build\n",
            )

        return

    assets_dir = FRONTEND_DIST / "assets"
    if not assets_dir.is_symlink() and assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    # Only expose public entry files from the build. Client routes never become paths.
    public_files = {
        name: FRONTEND_DIST / name
        for name in (
            "favicon.ico",
            "favicon.svg",
            "favicon.png",
            "robots.txt",
            "apple-touch-icon.png",
            "manifest.webmanifest",
            "site.webmanifest",
        )
    }

    @app.get("/{spa_path:path}", include_in_schema=False)
    def spa(spa_path: str) -> FileResponse:
        candidate = public_files.get(spa_path)
        if candidate is not None and not candidate.is_symlink() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(index_file, headers=NO_CACHE_HEADERS)


def _basic_auth_middleware(settings: Settings):
    async def middleware(request: Request, call_next):
        if request.url.path in AUTH_EXEMPT_PATHS and (
            request.url.path == "/health" or settings.visual_embedding_service_api_key
        ):
            return await call_next(request)
        if _is_basic_auth_valid(request.headers.get("authorization"), settings):
            return await call_next(request)
        return Response(
            status_code=401,
            headers={"WWW-Authenticate": 'Basic realm="SightIndex"'},
            content="Authentication required",
        )

    return middleware


def _is_basic_auth_valid(authorization: str | None, settings: Settings) -> bool:
    if not authorization:
        return False
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "basic" or not token:
        return False
    try:
        decoded = base64.b64decode(token, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return False
    username, separator, password = decoded.partition(":")
    if not separator:
        return False
    expected_username = settings.app_basic_auth_username or ""
    expected_password = settings.app_basic_auth_password or ""
    return secrets.compare_digest(
        username.encode("utf-8"), expected_username.encode("utf-8")
    ) and secrets.compare_digest(
        password.encode("utf-8"),
        expected_password.encode("utf-8"),
    )


def _autostart_running_streams() -> int:
    started_count = 0
    with SessionLocal() as db:
        streams = (
            db.query(VideoStream)
            .filter(VideoStream.status.in_(["running", "starting"]))
            .all()
        )
    for stream in streams:
        if stream_runtime.start(stream.id) == "started":
            started_count += 1
    return started_count


app = create_app()

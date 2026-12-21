"""FastAPI app factory.

Run with::

    uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000

The factory loads ``.env`` at runtime (only when no explicit Settings object is
passed); importing this module never reads ``.env``.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from .config import Settings
from .errors import JobError
from .jobs import JobStore
from .routes import router
from .security import SettingsError, derive_fernet

logger = logging.getLogger("app")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

_JOB_ERROR_STATUS = {
    "too_many_jobs": 429,
    "url_not_allowed": 400,
    "invalid_state": 409,
    "no_api_key": 400,
    "invalid_settings": 400,
}


async def _janitor_loop(store: JobStore) -> None:
    while True:
        await asyncio.sleep(60)
        try:
            store.janitor_pass()
        except Exception:  # pragma: no cover - defensive
            logger.exception("Job janitor pass failed")


def create_app(settings: Settings | None = None) -> FastAPI:
    if settings is None:
        from dotenv import load_dotenv

        load_dotenv()
        settings = Settings.from_env(os.environ)

    resolved_settings: Settings = settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        Path(resolved_settings.tmp_root).mkdir(parents=True, exist_ok=True)
        store = JobStore(resolved_settings)
        store.sweep_orphans()
        app.state.store = store
        app.state.http_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=10.0, write=60.0, read=600.0, pool=10.0)
        )
        if resolved_settings.secret_is_ephemeral:
            logger.warning(
                "APP_SECRET is not set; using an ephemeral secret. "
                "Saved API keys will be forgotten when the server restarts."
            )
        if resolved_settings.app_env == "development":
            logger.info(
                "APP_ENV=development: server-side api_token fallback is enabled when set."
            )
        janitor = asyncio.create_task(_janitor_loop(store))
        try:
            yield
        finally:
            janitor.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await janitor
            await store.shutdown()
            await app.state.http_client.aclose()

    app = FastAPI(
        title="Whisper Web UI",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = resolved_settings
    app.state.cipher = derive_fernet(resolved_settings.app_secret)
    app.state.templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.middleware("http")
    async def add_headers(request: Request, call_next):
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "same-origin")
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        detail = exc.detail
        if isinstance(detail, dict) and "code" in detail and "message" in detail:
            payload = {"error": detail}
        else:
            payload = {"error": {"code": "http_error", "message": str(detail)}}
        return JSONResponse(
            payload, status_code=exc.status_code, headers=getattr(exc, "headers", None)
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        errors = exc.errors()
        first = errors[0] if errors else {}
        location = ".".join(str(part) for part in first.get("loc", []) if part != "body")
        message = str(first.get("msg", "Invalid request."))
        if location:
            message = f"{location}: {message}"
        return JSONResponse(
            {"error": {"code": "invalid_request", "message": message}}, status_code=422
        )

    @app.exception_handler(SettingsError)
    async def settings_error_handler(request: Request, exc: SettingsError):
        return JSONResponse(
            {"error": {"code": "invalid_settings", "message": str(exc)}}, status_code=400
        )

    @app.exception_handler(JobError)
    async def job_error_handler(request: Request, exc: JobError):
        status = _JOB_ERROR_STATUS.get(exc.code, 400)
        return JSONResponse({"error": exc.to_dict()}, status_code=status)

    app.include_router(router)
    return app

"""HTTP routes: page, settings, meta, plan preview, jobs."""

from __future__ import annotations

import asyncio
import importlib.util
import math
import mimetypes
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel
from starlette.datastructures import UploadFile as StarletteUploadFile

from . import languages, pipeline
from .config import COOKIE_NAME, Settings
from .errors import JobError, UrlNotAllowed
from .jobs import TERMINAL_STATES, JobStore
from .languages import LANGUAGE_CODES
from .media import classify_url, inspect_media, list_formats
from .plan import format_bytes, make_plan
from .security import (
    SettingsError,
    build_updated_config,
    cookie_config,
    cookie_response_kwargs,
    decrypt_config,
    effective_base_url,
    effective_model,
    encrypt_config,
    public_settings,
    public_settings_from_config,
    resolve_api_key,
    validate_base_url,
    validate_model,
)
from .ssrf import parse_url as parse_direct_url
from .ssrf import validate_direct_url

router = APIRouter()


class SettingsUpdate(BaseModel):
    api_key: str | None = None
    clear_key: bool = False
    base_url: str | None = None
    model: str | None = None


class PlanRequest(BaseModel):
    duration_s: float
    size_bytes: int = 0
    speedup_enabled: bool = False
    speedup_factor: float = 1.0
    audio_streams: int = 1
    video_streams: int = 0


class SpeedupOptions(BaseModel):
    enabled: bool = False
    factor: float = 1.0


class TranscribeRequest(BaseModel):
    model: str | None = None
    language: str | None = None
    speedup: SpeedupOptions | None = None
    base_url: str | None = None


class FormatsRequest(BaseModel):
    url: str


_FORMAT_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,64}$")
_EXT_RE = re.compile(r"^[A-Za-z0-9]{1,8}$")
_BEST_VIDEO_SELECTOR = "bestvideo*+bestaudio/best"


def _merged_selector(format_id: str, ext: str | None) -> str:
    """Pair a video-only format with the best audio (matching container first).

    ``ext`` is the container the user picked in the format list; matching the
    audio container keeps the merged file in that container (e.g. mp4 video +
    m4a audio stays mp4 instead of falling back to mkv).
    """
    if ext == "mp4":
        return f"{format_id}+bestaudio[ext=m4a]/{format_id}+bestaudio/{format_id}"
    if ext == "webm":
        return f"{format_id}+bestaudio[ext=webm]/{format_id}+bestaudio/{format_id}"
    return f"{format_id}+bestaudio/{format_id}"


def _settings(request: Request) -> Settings:
    return request.app.state.settings


def _cipher(request: Request):
    return request.app.state.cipher


def _store(request: Request) -> JobStore:
    return request.app.state.store


def _http_error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def _display_filename(raw: str | None) -> str:
    name = Path((raw or "").replace("\\", "/")).name
    cleaned = "".join(ch for ch in name if ch.isprintable() and ch not in "/\\")
    cleaned = cleaned.strip()[:200]
    return cleaned or "upload"


def _safe_extension(filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix and len(suffix) <= 11 and suffix[1:].isalnum():
        return suffix
    return ".bin"


# ----------------------------------------------------------------------- page


@router.get("/", response_class=HTMLResponse)
async def index(request: Request):
    settings = _settings(request)
    cipher = _cipher(request)
    bootstrap = {
        "models": list(settings.models),
        "default_model": settings.default_model,
        "default_base_url": settings.groq_base_url,
        "languages": languages.to_list(),
        "limits": settings.limits.to_public_dict(),
        "defaults": {
            "max_speedup": settings.max_speedup,
            "max_chunks": settings.max_chunks,
            "max_upload_bytes": settings.max_upload_bytes,
            "max_download_bytes": settings.max_download_bytes,
        },
        "platform_hosts": list(settings.allowed_platform_hosts),
        "settings": public_settings(request, settings, cipher),
    }
    templates = request.app.state.templates
    return templates.TemplateResponse(request, "index.html", {"bootstrap": bootstrap})


@router.get("/healthz")
async def healthz(request: Request):
    settings = _settings(request)
    return {
        "ok": True,
        "tools": {
            "ffmpeg": bool(shutil.which(settings.ffmpeg_bin)),
            "ffprobe": bool(shutil.which(settings.ffprobe_bin)),
            "yt_dlp": importlib.util.find_spec("yt_dlp") is not None,
        },
    }


@router.get("/api/meta")
async def meta(request: Request):
    settings = _settings(request)
    return {
        "models": list(settings.models),
        "default_model": settings.default_model,
        "default_base_url": settings.groq_base_url,
        "languages": languages.to_list(),
        "limits": settings.limits.to_public_dict(),
        "max_speedup": settings.max_speedup,
        "max_chunks": settings.max_chunks,
        "max_upload_bytes": settings.max_upload_bytes,
        "max_download_bytes": settings.max_download_bytes,
        "platform_hosts": list(settings.allowed_platform_hosts),
    }


# ------------------------------------------------------------------- settings


@router.get("/api/settings")
async def get_settings(request: Request):
    settings = _settings(request)
    cipher = _cipher(request)
    payload = public_settings(request, settings, cipher)
    response = JSONResponse(payload)
    token = request.cookies.get(COOKIE_NAME)
    if token and decrypt_config(cipher, token) is None:
        response.delete_cookie(COOKIE_NAME, path="/")
    return response


@router.put("/api/settings")
async def put_settings(request: Request, body: SettingsUpdate):
    settings = _settings(request)
    cipher = _cipher(request)
    existing = cookie_config(request, cipher)
    data = body.model_dump(exclude_unset=True)

    kwargs: dict = {}
    if data.get("clear_key"):
        kwargs["clear_key"] = True
    if "api_key" in data and data["api_key"] is not None:
        kwargs["api_key"] = data["api_key"]
    if "base_url" in data and data["base_url"] is not None:
        kwargs["base_url"] = data["base_url"]
    if "model" in data and data["model"] is not None:
        kwargs["model"] = data["model"]

    config = build_updated_config(existing, settings=settings, **kwargs)
    token = encrypt_config(cipher, config)
    payload = public_settings_from_config(request, settings, config)
    response = JSONResponse(payload)
    response.set_cookie(COOKIE_NAME, token, **cookie_response_kwargs(request, settings))
    return response


# ----------------------------------------------------------------------- plan


@router.post("/api/plan")
async def plan_preview(request: Request, body: PlanRequest):
    settings = _settings(request)
    if not math.isfinite(body.duration_s) or body.duration_s <= 0:
        raise _http_error(400, "invalid_request", "duration_s must be a positive number.")
    if body.size_bytes < 0:
        raise _http_error(400, "invalid_request", "size_bytes must not be negative.")
    factor = 1.0
    if body.speedup_enabled:
        factor = float(body.speedup_factor)
        if not math.isfinite(factor) or factor < 1.0 or factor > settings.max_speedup:
            raise _http_error(
                400,
                "invalid_speedup",
                f"Speed-up factor must be between 1.0 and {settings.max_speedup:g}.",
            )
    plan = make_plan(
        body.duration_s,
        body.size_bytes,
        limits=settings.limits,
        speedup_factor=factor,
        max_chunks=settings.max_chunks,
        max_speedup=settings.max_speedup,
        audio_streams=max(1, body.audio_streams),
        video_streams=max(0, body.video_streams),
    )
    return plan.to_dict()


# ----------------------------------------------------------------------- formats


@router.post("/api/formats")
async def get_formats(request: Request, body: FormatsRequest):
    settings = _settings(request)
    url = body.url.strip() if isinstance(body.url, str) else ""
    if not url:
        raise _http_error(400, "invalid_request", "Provide a 'url' string.")
    try:
        kind = classify_url(url, settings)
    except UrlNotAllowed as exc:
        raise _http_error(400, exc.code, exc.message) from None
    if kind != "platform":
        raise _http_error(
            400,
            "invalid_request",
            "Format selection is only available for supported platform URLs "
            "(YouTube, Vimeo, SoundCloud).",
        )
    return await list_formats(url, settings)


# ----------------------------------------------------------------------- jobs


@router.post("/api/jobs", status_code=202)
async def create_job(request: Request):
    content_type = request.headers.get("content-type", "").lower()
    if content_type.startswith("multipart/form-data"):
        return await _create_upload_job(request)
    if content_type.startswith("application/json"):
        return await _create_url_job(request)
    raise _http_error(
        415,
        "unsupported_media_type",
        "Send multipart/form-data with a 'file' field, or application/json with a 'url' field.",
    )


async def _create_upload_job(request: Request) -> JSONResponse:
    settings = _settings(request)
    store = _store(request)

    content_length = request.headers.get("content-length")
    if content_length:
        try:
            length = int(content_length)
        except ValueError:
            length = None
        if length is not None and length > settings.max_upload_bytes + 5 * 1024 * 1024:
            raise _http_error(
                413,
                "upload_too_large",
                f"The upload exceeds the {format_bytes(settings.max_upload_bytes)} limit.",
            )

    try:
        form = await request.form()
    except Exception:
        raise _http_error(400, "invalid_request", "Could not parse the uploaded form.") from None
    upload = form.get("file")
    if not isinstance(upload, StarletteUploadFile):
        raise _http_error(400, "invalid_request", "No file was provided in the 'file' field.")

    display_name = _display_filename(upload.filename)
    try:
        job = store.create(
            source_kind="upload",
            source={"kind": "upload", "filename": display_name, "url": None},
        )
    except JobError as exc:
        await upload.close()
        raise _http_error(429, exc.code, exc.message) from None

    dest = job.dir / f"source{_safe_extension(display_name)}"
    total = 0
    try:
        with dest.open("wb") as out:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > settings.max_upload_bytes:
                    raise JobError(
                        "upload_too_large",
                        f"The upload exceeds the {format_bytes(settings.max_upload_bytes)} limit.",
                    )
                out.write(chunk)
    except JobError as exc:
        store.remove(job.id)
        store.cleanup_dir(job)
        raise _http_error(413, exc.code, exc.message) from None
    except Exception:
        store.remove(job.id)
        store.cleanup_dir(job)
        raise _http_error(500, "upload_failed", "Could not save the uploaded file.") from None
    finally:
        await upload.close()

    if total == 0:
        store.remove(job.id)
        store.cleanup_dir(job)
        raise _http_error(400, "invalid_request", "The uploaded file is empty.")

    job.source_path = dest
    job.set_state("inspecting", detail="Inspecting media…", percent=None)
    try:
        info = await inspect_media(dest, settings)
    except JobError as err:
        job.fail(err)
        store.cleanup_dir(job)
        return JSONResponse(job.snapshot(), status_code=202)

    job.media = info
    job.plan = pipeline.plan_for(info, settings)
    job.set_progress(percent=0.0, chunk_index=0, chunk_count=0)
    job.set_state(
        "awaiting_confirmation",
        detail="Ready. Review the summary and options, then start transcription.",
        percent=0.0,
    )
    return JSONResponse(job.snapshot(), status_code=202)


async def _create_url_job(request: Request) -> JSONResponse:
    settings = _settings(request)
    store = _store(request)
    try:
        body = await request.json()
    except Exception:
        raise _http_error(400, "invalid_request", "Request body must be valid JSON.") from None
    url = body.get("url") if isinstance(body, dict) else None
    if not isinstance(url, str) or not url.strip():
        raise _http_error(400, "invalid_request", "Provide a 'url' string.")
    url = url.strip()
    try:
        kind = classify_url(url, settings)
        parsed = parse_direct_url(url)
        if kind == "direct":
            await validate_direct_url(url)
    except UrlNotAllowed as exc:
        raise _http_error(400, exc.code, exc.message) from None
    except JobError as exc:
        raise _http_error(400, exc.code, exc.message) from None

    mode = body.get("mode", "transcribe")
    if mode not in ("transcribe", "download"):
        raise _http_error(400, "invalid_request", "mode must be 'transcribe' or 'download'.")
    selector: str | None = None
    if mode == "download":
        if kind != "platform":
            raise _http_error(
                400,
                "invalid_request",
                "Video download is only available for supported platform URLs "
                "(YouTube, Vimeo, SoundCloud).",
            )
        raw_format_id = body.get("format_id")
        merge = bool(body.get("merge", False))
        raw_ext = body.get("ext")
        if raw_format_id in (None, "", "best"):
            selector = _BEST_VIDEO_SELECTOR
        else:
            if not isinstance(raw_format_id, str) or not _FORMAT_ID_RE.fullmatch(raw_format_id):
                raise _http_error(400, "invalid_format", "Invalid format id.")
            ext: str | None = None
            if isinstance(raw_ext, str) and raw_ext:
                if not _EXT_RE.fullmatch(raw_ext):
                    raise _http_error(400, "invalid_format", "Invalid format extension.")
                ext = raw_ext.lower()
            selector = _merged_selector(raw_format_id, ext) if merge else raw_format_id

    job = store.create(
        source_kind=kind,
        source={
            "kind": "url",
            "filename": None,
            # Platform URLs keep their query (e.g. YouTube's ?v=); direct URLs
            # are displayed without query strings so tokens are not echoed.
            "url": url if kind == "platform" else parsed.display_url,
        },
        source_url=url,
    )
    if mode == "download":
        job.kind = "download"
        job.download_selector = selector
        job.set_state("downloading", detail="Downloading video…", percent=None)
        job.task = asyncio.create_task(pipeline.run_download_job(job, settings=settings))
    else:
        job.set_state("downloading", detail="Starting download…", percent=None)
        job.task = asyncio.create_task(pipeline.prepare_url_job(job, settings))
    return JSONResponse(job.snapshot(), status_code=202)


@router.get("/api/jobs/{job_id}")
async def get_job(job_id: str, request: Request):
    job = _store(request).get(job_id)
    if job is None:
        raise _http_error(404, "job_not_found", "This job does not exist or has expired.")
    return job.snapshot()


@router.get("/api/jobs/{job_id}/file")
async def get_job_file(job_id: str, request: Request):
    job = _store(request).get(job_id)
    if job is None or job.kind != "download":
        raise _http_error(404, "file_not_found", "This download is no longer available.")
    if job.state != "done" or job.download_path is None or not job.download_path.is_file():
        raise _http_error(404, "file_not_found", "This download is not ready or has expired.")
    result = job.result or {}
    filename = result.get("filename") or job.download_path.name
    media_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    return FileResponse(job.download_path, filename=filename, media_type=media_type)


@router.post("/api/jobs/{job_id}/transcribe", status_code=202)
async def start_transcription(job_id: str, request: Request, body: TranscribeRequest):
    settings = _settings(request)
    store = _store(request)
    cipher = _cipher(request)
    job = store.get(job_id)
    if job is None:
        raise _http_error(404, "job_not_found", "This job does not exist or has expired.")
    if job.state != "awaiting_confirmation":
        raise _http_error(
            409, "invalid_state", f"Cannot start transcription while the job is '{job.state}'."
        )
    api_key, _source = resolve_api_key(request, settings, cipher)
    if not api_key:
        raise _http_error(400, "no_api_key", "Add your API key in Settings first.")

    config = cookie_config(request, cipher)
    try:
        model = (
            validate_model(body.model, settings)
            if body.model is not None
            else effective_model(config, settings)
        )
        base_url = (
            validate_base_url(body.base_url)
            if body.base_url is not None
            else effective_base_url(config, settings)
        )
    except SettingsError as exc:
        raise _http_error(400, "invalid_settings", str(exc)) from None

    language = body.language.strip() if isinstance(body.language, str) else None
    if language == "":
        language = None
    if language is not None and language not in LANGUAGE_CODES:
        raise _http_error(400, "invalid_language", "Unsupported language code.")

    factor = 1.0
    if body.speedup is not None and body.speedup.enabled:
        factor = float(body.speedup.factor)
        if not math.isfinite(factor) or factor < 1.0 or factor > settings.max_speedup:
            raise _http_error(
                400,
                "invalid_speedup",
                f"Speed-up factor must be between 1.0 and {settings.max_speedup:g}.",
            )

    job.options = {
        "model": model,
        "language": language,
        "speedup": {"enabled": factor > 1.0, "factor": factor},
    }
    job.set_state("preprocessing", detail="Preparing…", percent=0.0)
    job.task = asyncio.create_task(
        pipeline.run_transcription(
            job,
            settings=settings,
            client=request.app.state.http_client,
            api_key=api_key,
            base_url=base_url,
            model=model,
            language=language,
            speedup_factor=factor,
            store=store,
        )
    )
    return JSONResponse(job.snapshot(), status_code=202)


@router.delete("/api/jobs/{job_id}")
async def delete_job(job_id: str, request: Request):
    store = _store(request)
    job = store.get(job_id)
    if job is None:
        raise _http_error(404, "job_not_found", "This job does not exist or has expired.")
    if job.state in TERMINAL_STATES:
        state = job.state
        store.remove(job_id)
        store.cleanup_dir(job)
        return {"ok": True, "state": state}
    job.cancel()
    if job.task is None or job.task.done():
        store.cleanup_dir(job)
    return {"ok": True, "state": "cancelled"}

"""Media inspection and processing via ffprobe / ffmpeg / yt-dlp subprocesses."""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .config import MIN_AUDIO_SECONDS, Settings
from .errors import JobCancelled, JobError, UrlNotAllowed
from .plan import atempo_chain, format_bytes
from .ssrf import parse_url

_ANSI_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
_URL_QUERY_RE = re.compile(r"(https?://[^\s?]+)\?[^\s]*")


@dataclass(frozen=True)
class MediaInfo:
    duration_s: float
    size_bytes: int
    container: str
    audio_codec: str | None
    channels: int | None
    sample_rate: int | None
    bitrate_kbps: int | None
    audio_streams: int
    video_streams: int
    title: str | None = None

    def to_dict(self) -> dict:
        return {
            "duration_s": self.duration_s,
            "size_bytes": self.size_bytes,
            "container": self.container,
            "audio_codec": self.audio_codec,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "bitrate_kbps": self.bitrate_kbps,
            "audio_streams": self.audio_streams,
            "video_streams": self.video_streams,
            "title": self.title,
        }


@dataclass(frozen=True)
class ProcessOutput:
    returncode: int
    stdout: bytes
    stderr: str


@dataclass(frozen=True)
class AudioChunkFile:
    path: Path
    offset: float  # seconds into the processed (possibly sped-up) audio
    duration_s: float


# --------------------------------------------------------------------- sanitize


def sanitize_tool_output(text: str, max_len: int = 300) -> str:
    """Make third-party CLI stderr safe and short for display."""
    if not text:
        return ""
    cleaned = _ANSI_RE.sub("", text)
    cleaned = _URL_QUERY_RE.sub(r"\1?…", cleaned)
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    joined = " | ".join(lines[-3:]) if lines else ""
    if len(joined) > max_len:
        joined = joined[: max_len - 1] + "…"
    return joined


# ------------------------------------------------------------------ ffprobe/JSON


def _as_float(value) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result or result < 0:  # NaN
        return None
    return result


def _as_int(value) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def parse_ffprobe_json(
    data: dict,
    *,
    size_bytes: int | None = None,
    min_audio_seconds: float = MIN_AUDIO_SECONDS,
) -> MediaInfo:
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    if not isinstance(streams, list):
        streams = []

    audio_streams = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"]
    if not audio_streams:
        raise JobError("no_audio_stream", "The file has no audio stream.")

    video_streams = [
        s
        for s in streams
        if isinstance(s, dict)
        and s.get("codec_type") == "video"
        and not (isinstance(s.get("disposition"), dict) and s["disposition"].get("attached_pic"))
    ]

    duration = _as_float(fmt.get("duration"))
    if duration is None:
        candidates = [_as_float(s.get("duration")) for s in streams if isinstance(s, dict)]
        candidates = [c for c in candidates if c is not None]
        duration = max(candidates) if candidates else None
    if duration is None:
        raise JobError("unknown_duration", "Could not determine the media duration.")
    if duration < min_audio_seconds:
        raise JobError(
            "audio_too_short",
            f"The audio is too short (minimum {min_audio_seconds:g} s).",
        )

    audio = audio_streams[0]
    bitrate = _as_int(audio.get("bit_rate"))
    if bitrate is None:
        bitrate = _as_int(fmt.get("bit_rate"))
    size = _as_int(fmt.get("size")) or size_bytes or 0
    tags = fmt.get("tags") if isinstance(fmt.get("tags"), dict) else {}
    title = tags.get("title") if isinstance(tags.get("title"), str) else None

    return MediaInfo(
        duration_s=duration,
        size_bytes=int(size),
        container=str(fmt.get("format_name") or ""),
        audio_codec=audio.get("codec_name") if isinstance(audio.get("codec_name"), str) else None,
        channels=_as_int(audio.get("channels")),
        sample_rate=_as_int(audio.get("sample_rate")),
        bitrate_kbps=int(bitrate // 1000) if bitrate else None,
        audio_streams=len(audio_streams),
        video_streams=len(video_streams),
        title=title,
    )


# ------------------------------------------------------------------- subprocesses


async def run_process(
    args: list[str],
    *,
    timeout_s: float = 600.0,
    cancel_event: asyncio.Event | None = None,
    stdout_handler: Callable[[str], None] | None = None,
    timeout_code: str = "processing_timeout",
    timeout_message: str = "The media tool timed out.",
) -> ProcessOutput:
    """Run a subprocess, streaming stdout lines to a handler when given.

    Kills the process on timeout or cancellation. Raises JobError/JobCancelled.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        raise JobError("tool_missing", f"Required tool not found: {args[0]}") from None
    except PermissionError:
        raise JobError("tool_missing", f"Required tool is not executable: {args[0]}") from None

    stdout_buf = bytearray()
    stderr_buf = bytearray()

    async def read_stdout() -> None:
        if stdout_handler is None:
            while True:
                chunk = await proc.stdout.read(65536)  # type: ignore[union-attr]
                if not chunk:
                    return
                if len(stdout_buf) < 16 * 1024 * 1024:
                    stdout_buf.extend(chunk)
            return
        while True:
            line = await proc.stdout.readline()  # type: ignore[union-attr]
            if not line:
                return
            try:
                stdout_handler(line.decode("utf-8", "replace").rstrip("\r\n"))
            except Exception:  # a handler bug must not wedge the pipe
                pass

    async def read_stderr() -> None:
        while True:
            chunk = await proc.stderr.read(4096)  # type: ignore[union-attr]
            if not chunk:
                return
            stderr_buf.extend(chunk)
            if len(stderr_buf) > 65536:
                del stderr_buf[: len(stderr_buf) - 16384]

    readers = [asyncio.create_task(read_stdout()), asyncio.create_task(read_stderr())]
    wait_task = asyncio.create_task(proc.wait())
    cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    try:
        waiters: set[asyncio.Task] = {wait_task}
        if cancel_task is not None:
            waiters.add(cancel_task)
        done, _ = await asyncio.wait(waiters, timeout=timeout_s, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            proc.kill()
            await proc.wait()
            raise JobError(timeout_code, timeout_message)
        if cancel_task is not None and cancel_task in done and cancel_task.result():
            proc.kill()
            await proc.wait()
            raise JobCancelled()
        await asyncio.gather(*readers, return_exceptions=True)
        return ProcessOutput(
            returncode=proc.returncode if proc.returncode is not None else -1,
            stdout=bytes(stdout_buf),
            stderr=bytes(stderr_buf).decode("utf-8", "replace"),
        )
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await proc.wait()
            except Exception:
                pass
        for task in [wait_task, *readers]:
            if not task.done():
                task.cancel()


async def run_ffprobe(path: Path, settings: Settings) -> dict:
    output = await run_process(
        [
            settings.ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        timeout_s=60.0,
        timeout_code="unreadable_media",
        timeout_message="ffprobe timed out while inspecting the media.",
    )
    if output.returncode != 0:
        tail = sanitize_tool_output(output.stderr)
        message = "Could not read the media file." + (f" ({tail})" if tail else "")
        raise JobError("unreadable_media", message)
    try:
        data = json.loads(output.stdout.decode("utf-8", "replace"))
    except ValueError:
        raise JobError("unreadable_media", "Could not read the media file.") from None
    if not isinstance(data, dict):
        raise JobError("unreadable_media", "Could not read the media file.")
    return data


async def inspect_media(path: Path, settings: Settings) -> MediaInfo:
    data = await run_ffprobe(path, settings)
    size = path.stat().st_size if path.exists() else None
    return parse_ffprobe_json(data, size_bytes=size)


# ------------------------------------------------------------------------ ffmpeg


def build_normalize_args(
    settings: Settings,
    input_path: Path,
    output_path: Path,
    target_kbps: int,
    speedup_factor: float = 1.0,
) -> list[str]:
    filters = atempo_chain(speedup_factor)
    args = [
        settings.ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
    ]
    if filters:
        args += ["-af", ",".join(filters)]
    args += [
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        f"{target_kbps}k",
        "-write_xing",
        "0",
        "-id3v2_version",
        "0",
        "-map_metadata",
        "-1",
        "-progress",
        "pipe:1",
        "-nostats",
        str(output_path),
    ]
    return args


async def normalize_audio(
    input_path: Path,
    output_path: Path,
    *,
    settings: Settings,
    target_kbps: int,
    speedup_factor: float = 1.0,
    expected_duration_s: float | None = None,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[float], None] | None = None,
) -> None:
    """Transcode to 16 kHz mono MP3 at the target bitrate (stripping video)."""
    args = build_normalize_args(settings, input_path, output_path, target_kbps, speedup_factor)
    finished = {"value": False}

    def handle_line(line: str) -> None:
        if on_progress is None:
            return
        if line.startswith("out_time_us="):
            try:
                us = int(line.split("=", 1)[1])
            except ValueError:
                return
            if expected_duration_s and expected_duration_s > 0:
                on_progress(max(0.0, min(1.0, (us / 1_000_000) / expected_duration_s)))
        elif line == "progress=end":
            finished["value"] = True
            on_progress(1.0)

    timeout_s = max(300.0, (expected_duration_s or 0.0) * 2.0)
    output = await run_process(
        args,
        timeout_s=timeout_s,
        cancel_event=cancel_event,
        stdout_handler=handle_line if on_progress is not None else None,
        timeout_code="preprocessing_failed",
        timeout_message="Audio preprocessing timed out.",
    )
    if output.returncode != 0:
        tail = sanitize_tool_output(output.stderr)
        raise JobError(
            "preprocessing_failed",
            "Audio preprocessing failed." + (f" ({tail})" if tail else ""),
        )
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise JobError("preprocessing_failed", "Audio preprocessing produced no output.")


def build_split_args(
    settings: Settings,
    processed_path: Path,
    job_dir: Path,
    chunk_duration_s: float,
) -> list[str]:
    return [
        settings.ffmpeg_bin,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(processed_path),
        "-map",
        "0:a:0",
        "-c",
        "copy",
        "-f",
        "segment",
        "-segment_time",
        f"{chunk_duration_s:.3f}",
        "-reset_timestamps",
        "1",
        "-map_metadata",
        "-1",
        str(job_dir / "chunk_%03d.mp3"),
    ]


async def split_audio(
    processed_path: Path,
    job_dir: Path,
    chunk_duration_s: float,
    *,
    settings: Settings,
    cancel_event: asyncio.Event | None = None,
) -> list[Path]:
    args = build_split_args(settings, processed_path, job_dir, chunk_duration_s)
    output = await run_process(
        args,
        timeout_s=300.0,
        cancel_event=cancel_event,
        timeout_code="preprocessing_failed",
        timeout_message="Splitting the audio timed out.",
    )
    if output.returncode != 0:
        tail = sanitize_tool_output(output.stderr)
        raise JobError(
            "preprocessing_failed",
            "Splitting the audio failed." + (f" ({tail})" if tail else ""),
        )
    chunks = sorted(p for p in job_dir.glob("chunk_*.mp3") if p.is_file())
    if not chunks:
        raise JobError("preprocessing_failed", "Splitting the audio produced no files.")
    return chunks


# ------------------------------------------------------------------------ yt-dlp


class _YtDlpAbort(Exception):
    """Raised inside a yt-dlp progress hook to abort a cancelled/timed-out download."""


@dataclass(frozen=True)
class DownloadedMedia:
    path: Path
    title: str | None = None
    ext: str | None = None
    duration_s: float | None = None
    width: int | None = None
    height: int | None = None
    format_id: str | None = None


@dataclass(frozen=True)
class FormatOption:
    format_id: str
    label: str
    ext: str | None
    width: int | None
    height: int | None
    fps: float | None
    vcodec: str | None
    acodec: str | None
    filesize: int | None
    needs_merge: bool
    audio_only: bool

    def to_dict(self) -> dict:
        return {
            "format_id": self.format_id,
            "label": self.label,
            "ext": self.ext,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "vcodec": self.vcodec,
            "acodec": self.acodec,
            "filesize": self.filesize,
            "needs_merge": self.needs_merge,
            "audio_only": self.audio_only,
        }


def _match_filter(info_dict: dict, incomplete: bool = False):
    if info_dict.get("is_live"):
        return "Skipping live streams."
    return None


def _ffmpeg_location(settings: Settings) -> str | None:
    """Pass an explicit ffmpeg path to yt-dlp only when it is not a bare name."""
    value = settings.ffmpeg_bin
    if os.sep in value or (os.altsep and os.altsep in value):
        return value
    return None


def build_ydl_options(
    job_dir: Path,
    *,
    max_download_bytes: int,
    progress_hooks: list[Callable[[dict], None]] | None = None,
    logger=None,
    remote_components: tuple[str, ...] = (),
    extractor_args: dict | None = None,
    cookiefile: str | None = None,
    cookies_from_browser: str | None = None,
    format_selector: str | None = None,
    filename_template: str = "source.%(ext)s",
    ffmpeg_location: str | None = None,
) -> dict:
    """Options for ``yt_dlp.YoutubeDL`` (the bundled Python library)."""
    options: dict = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "restrictfilenames": True,
        "socket_timeout": 15,
        "retries": 2,
        "max_filesize": max_download_bytes,
        "format": format_selector
        or f"bestaudio[filesize<=?{max_download_bytes}]/bestaudio/best",
        "match_filter": _match_filter,
        "outtmpl": str(job_dir / filename_template),
        # Use whichever supported JS runtime is installed to solve YouTube challenges.
        "js_runtimes": {"deno": {}, "node": {}},
    }
    if remote_components:
        options["remote_components"] = list(remote_components)
    if extractor_args:
        options["extractor_args"] = extractor_args
    if cookiefile:
        options["cookiefile"] = cookiefile
    if cookies_from_browser:
        options["cookiesfrombrowser"] = (cookies_from_browser,)
    if ffmpeg_location:
        options["ffmpeg_location"] = ffmpeg_location
    if progress_hooks:
        options["progress_hooks"] = progress_hooks
    if logger is not None:
        options["logger"] = logger
    return options


def build_client_attempts(settings: Settings) -> list[dict | None]:
    """Extractor args for each YouTube extraction attempt, in order.

    The first attempt uses the configured ``YTDLP_PLAYER_CLIENT`` or yt-dlp's
    default clients. If the media request is rejected (HTTP 403 — often because
    a client requires a GVS PO token), later attempts force alternative clients
    that work without a token provider.
    """
    attempts: list[dict | None] = []
    if settings.ytdlp_player_client:
        attempts.append({"youtube": {"player_client": list(settings.ytdlp_player_client)}})
    else:
        attempts.append(None)
    for client in settings.ytdlp_player_client_fallbacks:
        attempts.append({"youtube": {"player_client": [client]}})
    return attempts


_RETRYABLE_YTDLP_MARKERS = (
    "403",
    "forbidden",
    "unable to download video data",
    "no video formats found",
    "requested format is not available",
)


def _is_retryable_ytdlp_error(detail: str) -> bool:
    lower = detail.lower()
    return any(marker in lower for marker in _RETRYABLE_YTDLP_MARKERS)


class _YtDlpAttemptFailed(Exception):
    def __init__(self, error: JobError, *, retryable: bool) -> None:
        super().__init__(error.message)
        self.error = error
        self.retryable = retryable


def _clear_downloads(job_dir: Path, prefix: str = "source") -> None:
    for path in job_dir.glob(f"{prefix}.*"):
        if path.is_file():
            path.unlink(missing_ok=True)


class _YtDlpLogger:
    """Captures yt-dlp error lines without printing to stdout/stderr."""

    def __init__(self) -> None:
        self.errors: list[str] = []

    def debug(self, message: str) -> None:
        pass

    def info(self, message: str) -> None:
        pass

    def warning(self, message: str) -> None:
        pass

    def error(self, message: str) -> None:
        if message:
            self.errors.append(str(message))


def _downloaded_path(info: dict | None, job_dir: Path, prefix: str = "source") -> Path | None:
    if isinstance(info, dict):
        for item in info.get("requested_downloads") or []:
            if isinstance(item, dict):
                candidate = item.get("filepath")
                if candidate and Path(candidate).is_file():
                    return Path(candidate)
        for key in ("filepath", "_filename"):
            candidate = info.get(key)
            if isinstance(candidate, str) and Path(candidate).is_file():
                return Path(candidate)
    files = [
        p
        for p in job_dir.glob(f"{prefix}.*")
        if p.is_file() and p.suffix not in {".part", ".ytdl"}
    ]
    return max(files, key=lambda p: p.stat().st_size) if files else None


def _optional_str(info, key: str) -> str | None:
    if isinstance(info, dict):
        value = info.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _optional_float(info, key: str) -> float | None:
    if isinstance(info, dict):
        try:
            value = float(info.get(key))
        except (TypeError, ValueError):
            return None
        if value == value and value >= 0:  # not NaN
            return value
    return None


async def _attempt_download(
    url: str,
    job_dir: Path,
    settings: Settings,
    *,
    extractor_args: dict | None,
    cancel_event: asyncio.Event | None,
    on_progress: Callable[[int, int | None], None] | None,
    loop: asyncio.AbstractEventLoop,
    deadline: float,
    format_selector: str | None,
    filename_template: str,
) -> dict | None:
    flags = {"cancelled": False, "timed_out": False}
    logger = _YtDlpLogger()

    def safe_progress(written: int, total: int | None) -> None:
        if on_progress is not None:
            try:
                on_progress(written, total)
            except Exception:
                pass

    def progress_hook(status: dict) -> None:
        if cancel_event is not None and cancel_event.is_set():
            flags["cancelled"] = True
            raise _YtDlpAbort()
        if time.monotonic() > deadline:
            flags["timed_out"] = True
            raise _YtDlpAbort()
        if on_progress is None:
            return
        state = status.get("status")
        if state == "downloading":
            downloaded = int(status.get("downloaded_bytes") or 0)
            total = status.get("total_bytes") or status.get("total_bytes_estimate")
            loop.call_soon_threadsafe(safe_progress, downloaded, int(total) if total else None)
        elif state == "finished":
            total_bytes = int(status.get("total_bytes") or status.get("downloaded_bytes") or 0)
            loop.call_soon_threadsafe(safe_progress, total_bytes, total_bytes)

    options = build_ydl_options(
        job_dir,
        max_download_bytes=settings.max_download_bytes,
        progress_hooks=[progress_hook],
        logger=logger,
        remote_components=settings.ytdlp_remote_components,
        extractor_args=extractor_args,
        cookiefile=settings.ytdlp_cookiefile,
        cookies_from_browser=settings.ytdlp_cookies_from_browser,
        format_selector=format_selector,
        filename_template=filename_template,
        ffmpeg_location=_ffmpeg_location(settings),
    )

    def run() -> dict | None:
        import yt_dlp  # bundled pip package: no PATH binary needed

        with yt_dlp.YoutubeDL(options) as ydl:
            return ydl.extract_info(url, download=True)

    timeout_error = JobError("download_timeout", "Timed out while downloading the media.")
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise timeout_error
    try:
        info = await asyncio.wait_for(asyncio.to_thread(run), timeout=remaining)
    except _YtDlpAbort:
        if flags["cancelled"]:
            raise JobCancelled() from None
        raise timeout_error from None
    except (asyncio.TimeoutError, TimeoutError):
        raise timeout_error from None
    except Exception as exc:
        if flags["cancelled"] or (cancel_event is not None and cancel_event.is_set()):
            raise JobCancelled() from None
        if flags["timed_out"]:
            raise timeout_error from None
        detail = sanitize_tool_output(str(exc))
        if not detail and logger.errors:
            detail = sanitize_tool_output(" | ".join(logger.errors))
        message = "Could not download the media from that platform." + (
            f" ({detail})" if detail else ""
        )
        raise _YtDlpAttemptFailed(
            JobError("download_failed", message),
            retryable=_is_retryable_ytdlp_error(detail),
        ) from None

    if flags["cancelled"] or (cancel_event is not None and cancel_event.is_set()):
        raise JobCancelled()
    return info


async def download_media(
    url: str,
    job_dir: Path,
    settings: Settings,
    *,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
    timeout_s: float = 900.0,
    format_selector: str | None = None,
    filename_template: str = "source.%(ext)s",
    prefix: str = "source",
) -> DownloadedMedia:
    """Download media with the bundled yt-dlp library and return path + metadata.

    Retries with alternative YouTube player clients when the media request is
    rejected with HTTP 403; the total time budget is shared across attempts.
    """
    if cancel_event is not None and cancel_event.is_set():
        raise JobCancelled()

    loop = asyncio.get_running_loop()
    deadline = time.monotonic() + timeout_s
    attempts = build_client_attempts(settings)
    info: dict | None = None

    for index, extractor_args in enumerate(attempts):
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled()
        if index > 0:
            _clear_downloads(job_dir, prefix)
        try:
            info = await _attempt_download(
                url,
                job_dir,
                settings,
                extractor_args=extractor_args,
                cancel_event=cancel_event,
                on_progress=on_progress,
                loop=loop,
                deadline=deadline,
                format_selector=format_selector,
                filename_template=filename_template,
            )
            break
        except _YtDlpAttemptFailed as failure:
            if not failure.retryable or index == len(attempts) - 1:
                raise failure.error from None

    path = _downloaded_path(info, job_dir, prefix)
    if path is None:
        raise JobError("download_failed", "No media file was downloaded from that URL.")
    if path.stat().st_size > settings.max_download_bytes:
        path.unlink(missing_ok=True)
        raise JobError(
            "download_too_large",
            f"The download exceeded the {settings.max_download_bytes // (1024 * 1024)} MB limit.",
        )
    return DownloadedMedia(
        path=path,
        title=_optional_str(info, "title"),
        ext=_optional_str(info, "ext") or (path.suffix.lstrip(".") or None),
        duration_s=_optional_float(info, "duration"),
        width=_as_int(info.get("width")) if isinstance(info, dict) else None,
        height=_as_int(info.get("height")) if isinstance(info, dict) else None,
        format_id=_optional_str(info, "format_id"),
    )


async def download_with_ytdlp(
    url: str,
    job_dir: Path,
    settings: Settings,
    cancel_event: asyncio.Event | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
    timeout_s: float = 900.0,
) -> Path:
    """Download the best audio track (transcription flow); returns the file path."""
    result = await download_media(
        url,
        job_dir,
        settings,
        cancel_event=cancel_event,
        on_progress=on_progress,
        timeout_s=timeout_s,
    )
    return result.path


# -------------------------------------------------------------------- yt-dlp formats


def _format_option(raw: dict) -> FormatOption | None:
    format_id = raw.get("format_id")
    if not isinstance(format_id, str) or not format_id:
        return None
    vcodec_raw = raw.get("vcodec")
    acodec_raw = raw.get("acodec")
    vcodec = None if vcodec_raw in (None, "none") else str(vcodec_raw)
    acodec = None if acodec_raw in (None, "none") else str(acodec_raw)
    if vcodec is None and acodec is None:
        return None  # storyboards / images have no codecs
    ext = raw.get("ext") if isinstance(raw.get("ext"), str) else None
    width = _as_int(raw.get("width"))
    height = _as_int(raw.get("height"))
    fps = _as_float(raw.get("fps"))
    filesize = _as_int(raw.get("filesize")) or _as_int(raw.get("filesize_approx"))
    audio_only = vcodec is None and acodec is not None
    needs_merge = (not audio_only) and acodec is None

    parts: list[str] = []
    if audio_only:
        abr = _as_int(raw.get("abr"))
        parts.append("Audio only" + (f" {abr} kbps" if abr else ""))
        parts.append(ext or "?")
        if acodec:
            parts.append(acodec.split(".")[0])
    else:
        if height:
            resolution = f"{height}p"
        elif width and height:
            resolution = f"{width}x{height}"
        else:
            resolution = "Video"
        if fps and fps > 30:
            resolution += f" {int(fps)}fps"
        parts.append(resolution)
        parts.append(ext or "?")
        codec_tag = "+".join(
            c for c in (vcodec and vcodec.split(".")[0], acodec and acodec.split(".")[0]) if c
        )
        if codec_tag:
            parts.append(codec_tag)
        if needs_merge:
            parts.append("video only, merges with best audio")
    if filesize:
        parts.append("~" + format_bytes(filesize))
    return FormatOption(
        format_id=format_id,
        label=" · ".join(parts),
        ext=ext,
        width=width,
        height=height,
        fps=fps,
        vcodec=vcodec,
        acodec=acodec,
        filesize=filesize,
        needs_merge=needs_merge,
        audio_only=audio_only,
    )


def _formats_payload(info: dict) -> dict:
    raw_formats = info.get("formats") if isinstance(info, dict) else None
    options: list[FormatOption] = []
    seen: set[str] = set()
    for raw in raw_formats or []:
        if not isinstance(raw, dict):
            continue
        option = _format_option(raw)
        if option is None or option.format_id in seen:
            continue
        seen.add(option.format_id)
        options.append(option)
    options.sort(
        key=lambda o: (1 if o.audio_only else 0, -(o.height or 0), -(o.filesize or 0))
    )
    return {
        "title": _optional_str(info, "title"),
        "uploader": _optional_str(info, "uploader"),
        "duration_s": _optional_float(info, "duration"),
        "formats": [o.to_dict() for o in options[:100]],
    }


async def list_formats(url: str, settings: Settings) -> dict:
    """List downloadable formats for a platform URL (metadata only, no download)."""
    deadline = time.monotonic() + 120.0
    attempts = build_client_attempts(settings)
    for index, extractor_args in enumerate(attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise JobError("download_timeout", "Timed out while reading the available formats.")
        logger = _YtDlpLogger()
        options = build_ydl_options(
            Path("."),
            max_download_bytes=settings.max_download_bytes,
            logger=logger,
            remote_components=settings.ytdlp_remote_components,
            extractor_args=extractor_args,
            cookiefile=settings.ytdlp_cookiefile,
            cookies_from_browser=settings.ytdlp_cookies_from_browser,
            ffmpeg_location=_ffmpeg_location(settings),
        )
        for key in ("outtmpl", "format", "match_filter", "max_filesize"):
            options.pop(key, None)

        def run() -> dict | None:
            import yt_dlp

            with yt_dlp.YoutubeDL(options) as ydl:
                return ydl.extract_info(url, download=False)

        try:
            info = await asyncio.wait_for(asyncio.to_thread(run), timeout=remaining)
            return _formats_payload(info if isinstance(info, dict) else {})
        except (asyncio.TimeoutError, TimeoutError):
            raise JobError(
                "download_timeout", "Timed out while reading the available formats."
            ) from None
        except Exception as exc:
            detail = sanitize_tool_output(str(exc))
            if not detail and logger.errors:
                detail = sanitize_tool_output(" | ".join(logger.errors))
            error = JobError(
                "download_failed",
                "Could not read the available formats for that URL."
                + (f" ({detail})" if detail else ""),
            )
            if _is_retryable_ytdlp_error(detail) and index < len(attempts) - 1:
                continue
            raise error from None
    raise JobError("download_failed", "Could not read the available formats for that URL.")


# -------------------------------------------------------------- URL classification


def normalize_host(host: str) -> str:
    value = (host or "").strip().lower().rstrip(".")
    if value.startswith("www."):
        value = value[4:]
    return value


def host_matches_allowlist(host: str, allowed: Iterable[str]) -> bool:
    candidate = normalize_host(host)
    if not candidate:
        return False
    for entry in allowed:
        allowed_host = normalize_host(entry)
        if not allowed_host:
            continue
        if candidate == allowed_host or candidate.endswith("." + allowed_host):
            return True
    return False


def classify_url(url: str, settings: Settings) -> str:
    """Return ``"platform"`` (yt-dlp) or ``"direct"`` (SSRF-safe fetch).

    Raises UrlNotAllowed on invalid syntax. Syntax validation is shared with
    the direct-URL fetcher.
    """
    parsed = parse_url(url)
    if host_matches_allowlist(parsed.host, settings.allowed_platform_hosts):
        return "platform"
    return "direct"

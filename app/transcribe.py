"""OpenAI-compatible transcription client (Groq Whisper by default).

One ``verbose_json`` request returns both the full text and segment
timestamps, which is enough to build both .txt and .srt outputs. Rate-limit
headers and 429 responses are parsed into structured info for the UI, and all
error text is sanitized so the API key can never leak into messages or logs.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping

import httpx

from .config import Settings
from .errors import JobCancelled, JobError
from .plan import format_duration
from .srt import Segment

_REDACT_RE = re.compile(r"(?i)\bbearer\s+\S+|\b(?:gsk_|sk-)[A-Za-z0-9_\-]{8,}")
_QUERY_RE = re.compile(r"(https?://[^\s?]+)\?[^\s]*")
_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ns|us|µs|ms|s|m|h)")

_UNIT_SECONDS = {
    "ns": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
}


@dataclass(frozen=True)
class RateLimitInfo:
    limit_requests: int | None = None
    remaining_requests: int | None = None
    reset_requests_s: float | None = None
    limit_tokens: int | None = None
    remaining_tokens: int | None = None
    reset_tokens_s: float | None = None
    retry_after_s: float | None = None

    def to_dict(self) -> dict:
        data = {
            "limit_requests": self.limit_requests,
            "remaining_requests": self.remaining_requests,
            "reset_requests_s": self.reset_requests_s,
            "limit_tokens": self.limit_tokens,
            "remaining_tokens": self.remaining_tokens,
            "reset_tokens_s": self.reset_tokens_s,
            "retry_after_s": self.retry_after_s,
        }
        return {k: v for k, v in data.items() if v is not None}

    def is_empty(self) -> bool:
        return not self.to_dict()


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    segments: tuple[Segment, ...]
    language: str | None
    duration_s: float | None
    rate_limit: RateLimitInfo | None = None
    segments_fallback: bool = False


# ---------------------------------------------------------------------- parsing


def parse_duration(value: str | None) -> float | None:
    """Parse a Go-style duration (``2m59.56s``) or plain seconds into seconds."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    try:
        number = float(text)
    except ValueError:
        pass
    else:
        if number != number or number < 0:  # NaN
            return None
        return number
    position = 0
    total = 0.0
    matched = False
    for match in _DURATION_PART_RE.finditer(text):
        if match.start() != position:
            return None
        number = float(match.group(1))
        total += number * _UNIT_SECONDS[match.group(2)]
        position = match.end()
        matched = True
    if not matched or position != len(text):
        return None
    return total


def parse_rate_limit_headers(headers: Mapping[str, str]) -> RateLimitInfo:
    def get(name: str) -> str | None:
        value = headers.get(name)
        if value is None:
            # Tolerate non-lowercase mappings (e.g. plain dicts in tests).
            lower = name.lower()
            for key, candidate in headers.items():
                if key.lower() == lower:
                    return candidate
            return None
        return value

    def get_int(name: str) -> int | None:
        raw = get(name)
        if raw is None:
            return None
        try:
            return int(raw.strip())
        except ValueError:
            return None

    return RateLimitInfo(
        limit_requests=get_int("x-ratelimit-limit-requests"),
        remaining_requests=get_int("x-ratelimit-remaining-requests"),
        reset_requests_s=parse_duration(get("x-ratelimit-reset-requests")),
        limit_tokens=get_int("x-ratelimit-limit-tokens"),
        remaining_tokens=get_int("x-ratelimit-remaining-tokens"),
        reset_tokens_s=parse_duration(get("x-ratelimit-reset-tokens")),
        retry_after_s=parse_duration(get("retry-after")),
    )


def sanitize_error_message(text: str, api_key: str | None = None, max_len: int = 500) -> str:
    """Remove credentials and query strings; collapse and truncate."""
    if not text:
        return ""
    cleaned = str(text)
    if api_key:
        cleaned = cleaned.replace(api_key, "[redacted]")
    cleaned = _REDACT_RE.sub("[redacted]", cleaned)
    cleaned = _QUERY_RE.sub(r"\1?…", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1] + "…"
    return cleaned


def _extract_error_detail(body: bytes) -> str:
    try:
        data = json.loads(body.decode("utf-8", "replace"))
    except (ValueError, UnicodeError):
        return ""
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict) and isinstance(error.get("message"), str):
            return error["message"]
        if isinstance(error, str):
            return error
        if isinstance(data.get("message"), str):
            return data["message"]
    return ""


def _fmt_wait(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds:.1f}s"
    return format_duration(seconds)


def rate_limit_message(info: RateLimitInfo, model: str | None = None) -> str:
    if info.remaining_requests == 0 and info.reset_requests_s is not None:
        return (
            "Rate limit reached: the request allowance is used up. "
            f"Try again in {_fmt_wait(info.reset_requests_s)}."
        )
    if info.retry_after_s is not None:
        return (
            "Rate limit reached: too many requests. "
            f"Retry in {_fmt_wait(info.retry_after_s)}."
        )
    if info.reset_requests_s is not None:
        return f"Rate limit reached. Try again in {_fmt_wait(info.reset_requests_s)}."
    return "Rate limit reached: too many requests. Try again shortly."


# ----------------------------------------------------------------- async helpers


async def _await_cancelable(coro, cancel_event: asyncio.Event | None):
    if cancel_event is None:
        return await coro
    task = asyncio.ensure_future(coro)
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done, _ = await asyncio.wait({task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
        if cancel_task in done and cancel_task.result() and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
            raise JobCancelled()
        return task.result()
    finally:
        if not cancel_task.done():
            cancel_task.cancel()
        if task.done() and not task.cancelled():
            # Retrieve exceptions so asyncio doesn't warn about them.
            task.exception()


async def sleep_cancelable(seconds: float, cancel_event: asyncio.Event | None) -> None:
    if seconds <= 0:
        return
    if cancel_event is None:
        await asyncio.sleep(seconds)
        return
    if cancel_event.is_set():
        raise JobCancelled()
    try:
        await asyncio.wait_for(cancel_event.wait(), timeout=seconds)
    except TimeoutError:
        return
    raise JobCancelled()


# ------------------------------------------------------------------------ client


def build_endpoint(base_url: str) -> str:
    return base_url.rstrip("/") + "/audio/transcriptions"


def _build_fields(model: str, language: str | None, include_granularities: bool) -> dict[str, str]:
    fields: dict[str, str] = {
        "model": model,
        "response_format": "verbose_json",
    }
    if include_granularities:
        fields["timestamp_granularities[]"] = "segment"
    if language:
        fields["language"] = language
    return fields


async def _post_once(
    client: httpx.AsyncClient,
    endpoint: str,
    headers: dict[str, str],
    fields: dict[str, str],
    audio_path: Path,
    *,
    cancel_event: asyncio.Event | None,
    overall_timeout_s: float,
) -> tuple[int, dict[str, str], bytes]:
    try:
        async with asyncio.timeout(overall_timeout_s):
            with audio_path.open("rb") as fh:
                files = {"file": (audio_path.name, fh, "audio/mpeg")}
                async with client.stream(
                    "POST", endpoint, headers=headers, data=fields, files=files
                ) as response:
                    body = await _await_cancelable(response.aread(), cancel_event)
                    return response.status_code, dict(response.headers), body
    except TimeoutError:
        raise JobError("upstream_timeout", "The transcription service timed out.") from None
    except httpx.TimeoutException:
        raise JobError("upstream_timeout", "The transcription service timed out.") from None
    except httpx.HTTPError as exc:
        raise JobError(
            "upstream_error",
            f"Could not reach the transcription service ({type(exc).__name__}).",
        ) from None


async def transcribe_chunk(
    client: httpx.AsyncClient,
    audio_path: Path,
    *,
    base_url: str,
    api_key: str,
    model: str,
    language: str | None,
    settings: Settings,
    cancel_event: asyncio.Event | None = None,
    on_rate_limit: Callable[[RateLimitInfo], None] | None = None,
    overall_timeout_s: float = 900.0,
) -> TranscriptionResult:
    endpoint = build_endpoint(base_url)
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    include_granularities = True
    granularities_retried = False
    rate_retries = 0

    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise JobCancelled()
        fields = _build_fields(model, language, include_granularities)
        status, response_headers, body = await _post_once(
            client,
            endpoint,
            headers,
            fields,
            audio_path,
            cancel_event=cancel_event,
            overall_timeout_s=overall_timeout_s,
        )
        info = parse_rate_limit_headers(response_headers)
        if on_rate_limit is not None and not info.is_empty():
            on_rate_limit(info)

        if status == 429:
            retry_after = info.retry_after_s
            if (
                rate_retries < 2
                and retry_after is not None
                and retry_after <= settings.auto_retry_max_wait_s
            ):
                rate_retries += 1
                await sleep_cancelable(retry_after, cancel_event)
                continue
            raise JobError(
                "rate_limited",
                rate_limit_message(info, model),
                retry_after_s=retry_after,
                rate_limit=info.to_dict(),
            )

        if status == 400 and include_granularities and not granularities_retried:
            # Some OpenAI-compatible servers reject timestamp_granularities.
            if b"timestamp_granularities" in body.lower() or b"granularit" in body.lower():
                granularities_retried = True
                include_granularities = False
                continue

        if status >= 400:
            raise _error_for_status(status, body, api_key)

        try:
            data = json.loads(body.decode("utf-8", "replace"))
        except (ValueError, UnicodeError):
            raise JobError(
                "upstream_error", "The transcription service returned an invalid response."
            ) from None
        if not isinstance(data, dict):
            raise JobError(
                "upstream_error", "The transcription service returned an invalid response."
            )

        text = data.get("text")
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        segments, fallback = _parse_segments(data, text)
        language_out = data.get("language")
        if not isinstance(language_out, str) or not language_out.strip():
            language_out = None
        duration = data.get("duration")
        try:
            duration_s = float(duration) if duration is not None else None
        except (TypeError, ValueError):
            duration_s = None
        return TranscriptionResult(
            text=text,
            segments=segments,
            language=language_out,
            duration_s=duration_s,
            rate_limit=None if info.is_empty() else info,
            segments_fallback=fallback,
        )


def _parse_segments(data: dict, text: str) -> tuple[tuple[Segment, ...], bool]:
    raw = data.get("segments")
    segments: list[Segment] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                start = float(item.get("start", 0.0))
                end = float(item.get("end", start))
            except (TypeError, ValueError):
                continue
            seg_text = item.get("text")
            if not isinstance(seg_text, str):
                seg_text = ""
            segments.append(Segment(start=start, end=max(start, end), text=seg_text))
    if segments:
        return tuple(segments), False
    # Fallback: a single segment spanning the reported duration.
    try:
        duration = float(data.get("duration", 0.0))
    except (TypeError, ValueError):
        duration = 0.0
    fallback_segments = (Segment(start=0.0, end=max(duration, 0.0), text=text),) if text else ()
    return fallback_segments, bool(fallback_segments)


def _error_for_status(status: int, body: bytes, api_key: str) -> JobError:
    detail = sanitize_error_message(_extract_error_detail(body), api_key)
    suffix = f" ({detail})" if detail else ""
    if status in (401, 403):
        return JobError(
            "invalid_api_key",
            f"The transcription service rejected the API key (HTTP {status}). Check the key in Settings."
            + suffix,
        )
    if status == 413:
        return JobError(
            "file_too_large",
            "The audio file is too large for the transcription service (HTTP 413)." + suffix,
        )
    if status == 404:
        return JobError(
            "bad_request",
            "The transcription endpoint or model was not found (HTTP 404). Check the base URL and model."
            + suffix,
        )
    if status == 400:
        return JobError("bad_request", f"The transcription service rejected the request (HTTP 400).{suffix}")
    return JobError("upstream_error", f"The transcription service returned HTTP {status}.{suffix}")

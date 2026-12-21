import asyncio
import json

import httpx
import pytest

from app.config import Settings
from app.errors import JobCancelled, JobError
from app.transcribe import (
    RateLimitInfo,
    build_endpoint,
    parse_duration,
    parse_rate_limit_headers,
    rate_limit_message,
    sanitize_error_message,
    transcribe_chunk,
)
from app.srt import Segment

API_KEY = "gsk_test_secret_key_1234567890"
BASE = "https://api.groq.com/openai/v1"


@pytest.fixture
def settings():
    return Settings.from_env({"APP_ENV": "development", "APP_SECRET": "x"})


@pytest.fixture
def audio_file(tmp_path):
    path = tmp_path / "audio.mp3"
    path.write_bytes(b"ID3fake-mp3-bytes")
    return path


def ok_payload(segments=True):
    data = {"text": " Hello world", "language": "en", "duration": 2.5}
    if segments:
        data["segments"] = [
            {"id": 0, "start": 0.0, "end": 1.2, "text": " Hello"},
            {"id": 1, "start": 1.2, "end": 2.5, "text": " world"},
        ]
    return data


def make_client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


# ---- parsing -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2m59.56s", 179.56),
        ("450ms", 0.45),
        ("1h2m3s", 3723.0),
        ("6s", 6.0),
        ("30", 30.0),
        ("1.5", 1.5),
        ("0", 0.0),
        ("1m", 60.0),
        ("500us", 0.0005),
        ("1h", 3600.0),
    ],
)
def test_parse_duration_valid(raw, expected):
    assert parse_duration(raw) == pytest.approx(expected)


@pytest.mark.parametrize("raw", [None, "", "   ", "bad", "1m30", "-5", "5x", "1s2"])
def test_parse_duration_invalid(raw):
    assert parse_duration(raw) is None


def test_parse_rate_limit_headers():
    headers = {
        "retry-after": "30",
        "x-ratelimit-limit-requests": "100",
        "x-ratelimit-remaining-requests": "9",
        "x-ratelimit-reset-requests": "2m59.56s",
        "x-ratelimit-limit-tokens": "18000",
        "x-ratelimit-remaining-tokens": "17997",
        "x-ratelimit-reset-tokens": "7.66s",
    }
    info = parse_rate_limit_headers(headers)
    assert info == RateLimitInfo(
        limit_requests=100,
        remaining_requests=9,
        reset_requests_s=pytest.approx(179.56),
        limit_tokens=18000,
        remaining_tokens=17997,
        reset_tokens_s=pytest.approx(7.66),
        retry_after_s=30.0,
    )
    assert info.to_dict()["remaining_requests"] == 9


def test_parse_rate_limit_headers_empty_and_case_insensitive():
    assert parse_rate_limit_headers({}).is_empty()
    info = parse_rate_limit_headers({"X-RateLimit-Remaining-Requests": "5", "Retry-After": "10"})
    assert info.remaining_requests == 5
    assert info.retry_after_s == 10.0


def test_rate_limit_messages():
    assert "4h 12m" in rate_limit_message(
        RateLimitInfo(remaining_requests=0, reset_requests_s=15120.0)
    )
    assert "30s" in rate_limit_message(RateLimitInfo(retry_after_s=30.0))
    assert "1m" in rate_limit_message(RateLimitInfo(reset_requests_s=60.0))
    assert "shortly" in rate_limit_message(RateLimitInfo())


def test_sanitize_error_message():
    text = f"Bearer {API_KEY} failed with {API_KEY} at https://x.example/a?token=abc\nmore   spaces"
    cleaned = sanitize_error_message(text, api_key=API_KEY)
    assert API_KEY not in cleaned
    assert "token=abc" not in cleaned
    assert "[redacted]" in cleaned
    assert "https://x.example/a?…" in cleaned
    assert "\n" not in cleaned
    assert len(sanitize_error_message("x" * 2000)) <= 500


def test_build_endpoint():
    assert build_endpoint("https://api.groq.com/openai/v1") == BASE + "/audio/transcriptions"
    assert build_endpoint("https://api.groq.com/openai/v1/") == BASE + "/audio/transcriptions"
    assert build_endpoint("http://localhost:8000/v1") == "http://localhost:8000/v1/audio/transcriptions"


# ---- transcribe_chunk ----------------------------------------------------------


async def test_success_request_shape_and_result(settings, audio_file):
    seen = []
    rate_limits = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json=ok_payload(),
            headers={
                "content-type": "application/json",
                "x-ratelimit-limit-requests": "100",
                "x-ratelimit-remaining-requests": "99",
                "x-ratelimit-reset-requests": "1m",
            },
        )

    async with make_client(handler) as client:
        result = await transcribe_chunk(
            client,
            audio_file,
            base_url=BASE,
            api_key=API_KEY,
            model="whisper-large-v3",
            language=None,
            settings=settings,
            on_rate_limit=rate_limits.append,
        )

    assert len(seen) == 1
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == BASE + "/audio/transcriptions"
    assert request.headers["authorization"] == f"Bearer {API_KEY}"
    content_type = request.headers["content-type"]
    assert content_type.startswith("multipart/form-data; boundary=")
    body = request.content
    assert b'name="model"' in body and b"whisper-large-v3" in body
    assert b'name="response_format"' in body and b"verbose_json" in body
    assert b'name="timestamp_granularities[]"' in body and b"segment" in body
    assert b'name="file"' in body and b'filename="audio.mp3"' in body
    assert b'name="language"' not in body  # auto-detect omits the field

    assert result.text == " Hello world"
    assert result.language == "en"
    assert result.duration_s == pytest.approx(2.5)
    assert [s.text for s in result.segments] == [" Hello", " world"]
    assert result.segments[1].start == pytest.approx(1.2)
    assert result.segments_fallback is False
    assert result.rate_limit is not None
    assert result.rate_limit.remaining_requests == 99
    assert rate_limits and rate_limits[0].remaining_requests == 99


async def test_language_field_present_when_selected(settings, audio_file):
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=ok_payload())

    async with make_client(handler) as client:
        result = await transcribe_chunk(
            client,
            audio_file,
            base_url=BASE,
            api_key=API_KEY,
            model="whisper-large-v3-turbo",
            language="de",
            settings=settings,
        )
    body = seen[0].content
    assert b'name="language"' in body and b"de" in body
    assert result.rate_limit is None


async def test_rate_limit_retry_after_small_auto_retries(settings, audio_file):
    calls = {"n": 0}
    infos = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "Too many requests"}},
                headers={"retry-after": "0.01", "x-ratelimit-remaining-requests": "0"},
            )
        return httpx.Response(200, json=ok_payload())

    async with make_client(handler) as client:
        result = await transcribe_chunk(
            client,
            audio_file,
            base_url=BASE,
            api_key=API_KEY,
            model="whisper-large-v3",
            language=None,
            settings=settings,
            on_rate_limit=infos.append,
        )
    assert calls["n"] == 2
    assert result.text == " Hello world"
    # Only the 429 response carried rate-limit headers.
    assert len(infos) == 1
    assert infos[0].retry_after_s == pytest.approx(0.01)


async def test_rate_limit_long_wait_raises(settings, audio_file):
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            429,
            json={"error": {"message": "Rate limit reached"}},
            headers={
                "retry-after": "120",
                "x-ratelimit-remaining-requests": "0",
                "x-ratelimit-reset-requests": "4h12m",
                "x-ratelimit-limit-requests": "100",
            },
        )

    async with make_client(handler) as client:
        with pytest.raises(JobError) as exc:
            await transcribe_chunk(
                client,
                audio_file,
                base_url=BASE,
                api_key=API_KEY,
                model="whisper-large-v3",
                language=None,
                settings=settings,
            )
    assert calls["n"] == 1
    err = exc.value
    assert err.code == "rate_limited"
    assert err.retry_after_s == 120.0
    assert "4h 12m" in err.message
    assert err.rate_limit["limit_requests"] == 100
    assert err.rate_limit["remaining_requests"] == 0


async def test_rate_limit_without_retry_after_raises_immediately(settings, audio_file):
    calls = {"n": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    async with make_client(handler) as client:
        with pytest.raises(JobError) as exc:
            await transcribe_chunk(
                client,
                audio_file,
                base_url=BASE,
                api_key=API_KEY,
                model="whisper-large-v3",
                language=None,
                settings=settings,
            )
    assert calls["n"] == 1
    assert exc.value.code == "rate_limited"
    assert "shortly" in exc.value.message


async def test_invalid_api_key_redacts_key(settings, audio_file):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"error": {"message": f"Invalid API Key {API_KEY} (Authorization: Bearer {API_KEY})"}},
        )

    async with make_client(handler) as client:
        with pytest.raises(JobError) as exc:
            await transcribe_chunk(
                client,
                audio_file,
                base_url=BASE,
                api_key=API_KEY,
                model="whisper-large-v3",
                language=None,
                settings=settings,
            )
    assert exc.value.code == "invalid_api_key"
    dumped = json.dumps(exc.value.to_dict())
    assert API_KEY not in exc.value.message
    assert API_KEY not in dumped
    assert "rejected the API key" in exc.value.message


async def test_bad_request_message_is_sanitized(settings, audio_file):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "unsupported format for file"}})

    async with make_client(handler) as client:
        with pytest.raises(JobError) as exc:
            await transcribe_chunk(
                client,
                audio_file,
                base_url=BASE,
                api_key=API_KEY,
                model="whisper-large-v3",
                language=None,
                settings=settings,
            )
    assert exc.value.code == "bad_request"
    assert "unsupported format" in exc.value.message


async def test_retries_without_timestamp_granularities_on_400(settings, audio_file):
    bodies = []

    async def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(request.content)
        if len(bodies) == 1:
            return httpx.Response(
                400, json={"error": {"message": "Unknown parameter: timestamp_granularities[]"}}
            )
        return httpx.Response(200, json=ok_payload())

    async with make_client(handler) as client:
        result = await transcribe_chunk(
            client,
            audio_file,
            base_url=BASE,
            api_key=API_KEY,
            model="whisper-large-v3",
            language=None,
            settings=settings,
        )
    assert len(bodies) == 2
    assert b"timestamp_granularities" in bodies[0]
    assert b"timestamp_granularities" not in bodies[1]
    assert result.text == " Hello world"


async def test_missing_segments_fallback(settings, audio_file):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"text": "hello there", "duration": 5.0})

    async with make_client(handler) as client:
        result = await transcribe_chunk(
            client,
            audio_file,
            base_url=BASE,
            api_key=API_KEY,
            model="whisper-large-v3",
            language=None,
            settings=settings,
        )
    assert result.segments_fallback is True
    assert result.segments == (Segment(start=0.0, end=5.0, text="hello there"),)


async def test_invalid_json_response(settings, audio_file):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json at all")

    async with make_client(handler) as client:
        with pytest.raises(JobError) as exc:
            await transcribe_chunk(
                client,
                audio_file,
                base_url=BASE,
                api_key=API_KEY,
                model="whisper-large-v3",
                language=None,
                settings=settings,
            )
    assert exc.value.code == "upstream_error"


async def test_server_error(settings, audio_file):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "boom"}})

    async with make_client(handler) as client:
        with pytest.raises(JobError) as exc:
            await transcribe_chunk(
                client,
                audio_file,
                base_url=BASE,
                api_key=API_KEY,
                model="whisper-large-v3",
                language=None,
                settings=settings,
            )
    assert exc.value.code == "upstream_error"
    assert "500" in exc.value.message


async def test_network_error_and_timeout(settings, audio_file):
    async def connect_error(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    async def read_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    async with make_client(connect_error) as client:
        with pytest.raises(JobError) as exc:
            await transcribe_chunk(
                client, audio_file, base_url=BASE, api_key=API_KEY,
                model="whisper-large-v3", language=None, settings=settings,
            )
    assert exc.value.code == "upstream_error"

    async with make_client(read_timeout) as client:
        with pytest.raises(JobError) as exc:
            await transcribe_chunk(
                client, audio_file, base_url=BASE, api_key=API_KEY,
                model="whisper-large-v3", language=None, settings=settings,
            )
    assert exc.value.code == "upstream_timeout"


async def test_cancel_before_call(settings, audio_file):
    cancel = asyncio.Event()
    cancel.set()

    async def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("should not be called")

    async with make_client(handler) as client:
        with pytest.raises(JobCancelled):
            await transcribe_chunk(
                client, audio_file, base_url=BASE, api_key=API_KEY,
                model="whisper-large-v3", language=None, settings=settings,
                cancel_event=cancel,
            )

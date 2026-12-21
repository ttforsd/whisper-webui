import json
from pathlib import Path

import pytest

from app import pipeline
from app.config import Settings
from app.errors import JobCancelled, JobError
from app.jobs import JobStore
from app.media import DownloadedMedia, MediaInfo
from app.plan import Plan
from app.srt import Segment
from app.ssrf import FetchResult
from app.transcribe import RateLimitInfo, TranscriptionResult

API_KEY = "gsk_test_secret_key_1234567890"


@pytest.fixture
def settings(tmp_path):
    return Settings.from_env(
        {
            "APP_ENV": "development",
            "APP_SECRET": "x",
            "TMP_ROOT": str(tmp_path),
            "GROQ_RPM": "100000",
            "MAX_CONCURRENT_JOBS": "2",
        }
    )


def make_media(duration=12.0, size=100000, audio_streams=1, video_streams=0):
    return MediaInfo(
        duration_s=duration,
        size_bytes=size,
        container="mp3",
        audio_codec="mp3",
        channels=1,
        sample_rate=16000,
        bitrate_kbps=64,
        audio_streams=audio_streams,
        video_streams=video_streams,
    )


def make_job(store, media=None):
    job = store.create(
        source_kind="upload", source={"kind": "upload", "filename": "a.mp3", "url": None}
    )
    job.source_path = job.dir / "source.mp3"
    job.source_path.write_bytes(b"source-bytes")
    job.media = media or make_media()
    job.plan = pipeline.plan_for(job.media, store.settings)
    job.set_state("awaiting_confirmation")
    return job


def make_normalize_fake(record, size_fn):
    async def fake_normalize(
        input_path,
        output_path,
        *,
        settings,
        target_kbps,
        speedup_factor=1.0,
        expected_duration_s=None,
        cancel_event=None,
        on_progress=None,
    ):
        record.append(
            {"kbps": target_kbps, "factor": speedup_factor, "expected": expected_duration_s}
        )
        output_path.write_bytes(b"x" * size_fn(target_kbps))
        if on_progress is not None:
            on_progress(0.5)
            on_progress(1.0)

    return fake_normalize


def make_inspect_fake(durations=None):
    async def fake_inspect(path, settings):
        name = Path(path).name
        duration = (durations or {}).get(name, 10.0)
        return MediaInfo(
            duration_s=duration,
            size_bytes=Path(path).stat().st_size if Path(path).exists() else 0,
            container="mp3",
            audio_codec="mp3",
            channels=1,
            sample_rate=16000,
            bitrate_kbps=64,
            audio_streams=1,
            video_streams=0,
        )

    return fake_inspect


def make_transcribe_fake(calls, result_fn, rate_limit=True):
    async def fake_transcribe(
        client,
        audio_path,
        *,
        base_url,
        api_key,
        model,
        language,
        settings,
        cancel_event=None,
        on_rate_limit=None,
        overall_timeout_s=900.0,
    ):
        calls.append(
            {
                "path": Path(audio_path).name,
                "api_key": api_key,
                "model": model,
                "language": language,
                "base_url": base_url,
            }
        )
        if on_rate_limit is not None and rate_limit:
            on_rate_limit(RateLimitInfo(limit_requests=100, remaining_requests=99))
        return result_fn(Path(audio_path).name)

    return fake_transcribe


async def run(job, settings, store, speedup=1.0, language=None, model="whisper-large-v3"):
    await pipeline.run_transcription(
        job,
        settings=settings,
        client=None,
        api_key=API_KEY,
        base_url="https://api.groq.com/openai/v1",
        model=model,
        language=language,
        speedup_factor=speedup,
        store=store,
    )


# ---- single-chunk success ------------------------------------------------------


async def test_single_chunk_success(settings, monkeypatch):
    store = JobStore(settings)
    job = make_job(store)
    norm_record = []
    calls = []

    def result_fn(name):
        return TranscriptionResult(
            text=" Hello world",
            segments=(Segment(0.0, 1.0, "Hello"), Segment(1.0, 2.2, "world")),
            language="en",
            duration_s=12.0,
        )

    monkeypatch.setattr(pipeline, "normalize_audio", make_normalize_fake(norm_record, lambda kbps: 800))
    monkeypatch.setattr(pipeline, "inspect_media", make_inspect_fake({"processed.mp3": 12.0}))
    monkeypatch.setattr(pipeline, "transcribe_chunk", make_transcribe_fake(calls, result_fn))

    await run(job, settings, store)

    assert job.state == "done"
    assert norm_record == [{"kbps": 128, "factor": 1.0, "expected": 12.0}]
    assert len(calls) == 1
    assert calls[0]["path"] == "processed.mp3"
    assert calls[0]["model"] == "whisper-large-v3"
    assert calls[0]["language"] is None
    assert calls[0]["api_key"] == API_KEY

    result = job.result
    assert result["text"] == "Hello world"
    assert "00:00:00,000 --> 00:00:01,000" in result["srt"]
    assert "Hello" in result["srt"]
    assert result["language"] == "en"
    assert result["duration_s"] == 12.0
    assert result["processed_duration_s"] == 12.0
    assert result["segments"] == 2
    assert result["chunks"] == 1
    assert result["speedup_factor"] == 1.0
    assert result["target_kbps"] == 128
    assert result["processed_bytes"] == 800
    assert result["elapsed_ms"] >= 0

    assert job.rate_limit == {"limit_requests": 100, "remaining_requests": 99}
    assert job.options == {
        "model": "whisper-large-v3",
        "language": None,
        "speedup": {"enabled": False, "factor": 1.0},
    }
    # Temp files are removed after transcription completes.
    assert not job.dir.exists()
    # The API key is never stored on the job or its snapshot.
    assert API_KEY not in json.dumps(job.snapshot())
    assert not hasattr(job, "api_key")


async def test_language_passed_through(settings, monkeypatch):
    store = JobStore(settings)
    job = make_job(store)
    calls = []

    def result_fn(name):
        return TranscriptionResult(
            text="hallo", segments=(Segment(0, 1, "hallo"),), language="de", duration_s=10.0
        )

    monkeypatch.setattr(pipeline, "normalize_audio", make_normalize_fake([], lambda kbps: 100))
    monkeypatch.setattr(pipeline, "inspect_media", make_inspect_fake({}))
    monkeypatch.setattr(pipeline, "transcribe_chunk", make_transcribe_fake(calls, result_fn))
    await run(job, settings, store, language="de")
    assert calls[0]["language"] == "de"
    assert job.result["language"] == "de"


# ---- chunked + speedup ---------------------------------------------------------


async def test_chunked_with_speedup_rescales_timestamps(settings, monkeypatch):
    store = JobStore(settings)
    job = make_job(store)
    plan = Plan(
        mode="chunked",
        speedup_factor=2.0,
        processed_duration_s=60.0,
        processed_bytes_est=480000,
        target_kbps=64,
        chunk_count=2,
        chunk_duration_s=30.0,
        estimated_billed_seconds=60.0,
    )

    norm_record = []
    calls = []
    split_calls = []

    async def fake_split(processed_path, job_dir, chunk_duration_s, *, settings, cancel_event=None):
        split_calls.append(chunk_duration_s)
        paths = []
        for i in range(2):
            p = job_dir / f"chunk_{i:03d}.mp3"
            p.write_bytes(b"x" * 500)
            paths.append(p)
        return paths

    def result_fn(name):
        if name == "chunk_000.mp3":
            return TranscriptionResult(
                text=" first", segments=(Segment(0.0, 10.0, "first"),), language="en", duration_s=30.0
            )
        return TranscriptionResult(
            text=" second", segments=(Segment(0.0, 5.0, "second"),), language="en", duration_s=30.0
        )

    monkeypatch.setattr(pipeline, "make_plan", lambda *a, **k: plan)
    monkeypatch.setattr(pipeline, "normalize_audio", make_normalize_fake(norm_record, lambda kbps: 2000))
    monkeypatch.setattr(
        pipeline,
        "inspect_media",
        make_inspect_fake({"processed.mp3": 60.0, "chunk_000.mp3": 30.0, "chunk_001.mp3": 30.0}),
    )
    monkeypatch.setattr(pipeline, "split_audio", fake_split)
    monkeypatch.setattr(pipeline, "transcribe_chunk", make_transcribe_fake(calls, result_fn))

    await run(job, settings, store, speedup=2.0)

    assert job.state == "done"
    assert norm_record[0]["factor"] == 2.0
    assert norm_record[0]["expected"] == 60.0
    assert split_calls == [30.0]
    assert [c["path"] for c in calls] == ["chunk_000.mp3", "chunk_001.mp3"]

    result = job.result
    assert result["text"] == "first second"
    assert result["chunks"] == 2
    assert result["speedup_factor"] == 2.0
    assert result["target_kbps"] == 64
    assert result["processed_duration_s"] == 60.0
    assert result["segments"] == 2

    # chunk_000: (0+0..10)*2 = 0..20 ; chunk_001: (30+0..5)*2 = 60..70
    srt = result["srt"]
    assert "00:00:00,000 --> 00:00:20,000" in srt
    assert "00:01:00,000 --> 00:01:10,000" in srt
    assert srt.index("first") < srt.index("second")

    assert job.options["speedup"] == {"enabled": True, "factor": 2.0}
    assert not job.dir.exists()


# ---- failures and cancellation ---------------------------------------------------


async def test_rate_limit_failure(settings, monkeypatch):
    store = JobStore(settings)
    job = make_job(store)

    async def failing_transcribe(client, audio_path, **kwargs):
        raise JobError(
            "rate_limited",
            "Rate limit reached. Try again in 2m.",
            retry_after_s=120.0,
            rate_limit={"remaining_requests": 0},
        )

    monkeypatch.setattr(pipeline, "normalize_audio", make_normalize_fake([], lambda kbps: 100))
    monkeypatch.setattr(pipeline, "inspect_media", make_inspect_fake({}))
    monkeypatch.setattr(pipeline, "transcribe_chunk", failing_transcribe)

    await run(job, settings, store)

    assert job.state == "failed"
    assert job.error["code"] == "rate_limited"
    assert job.error["retry_after_s"] == 120.0
    assert job.error["rate_limit"] == {"remaining_requests": 0}
    assert job.result is None
    assert not job.dir.exists()


async def test_cancel_during_transcription(settings, monkeypatch):
    store = JobStore(settings)
    job = make_job(store)

    async def cancelling_transcribe(client, audio_path, **kwargs):
        job.cancel_event.set()
        raise JobCancelled()

    monkeypatch.setattr(pipeline, "normalize_audio", make_normalize_fake([], lambda kbps: 100))
    monkeypatch.setattr(pipeline, "inspect_media", make_inspect_fake({}))
    monkeypatch.setattr(pipeline, "transcribe_chunk", cancelling_transcribe)

    await run(job, settings, store)

    assert job.state == "cancelled"
    assert job.result is None
    assert job.error is None
    assert not job.dir.exists()


async def test_unexpected_exception_becomes_internal_error(settings, monkeypatch):
    store = JobStore(settings)
    job = make_job(store)

    async def boom(client, audio_path, **kwargs):
        raise RuntimeError("secret internal detail xyz")

    monkeypatch.setattr(pipeline, "normalize_audio", make_normalize_fake([], lambda kbps: 100))
    monkeypatch.setattr(pipeline, "inspect_media", make_inspect_fake({}))
    monkeypatch.setattr(pipeline, "transcribe_chunk", boom)

    await run(job, settings, store)
    assert job.state == "failed"
    assert job.error["code"] == "internal_error"
    assert "secret internal detail xyz" not in job.error["message"]
    assert not job.dir.exists()


async def test_segments_fallback_warning(settings, monkeypatch):
    store = JobStore(settings)
    job = make_job(store)
    calls = []

    def result_fn(name):
        return TranscriptionResult(
            text="whole text",
            segments=(Segment(0.0, 12.0, "whole text"),),
            language="en",
            duration_s=12.0,
            segments_fallback=True,
        )

    monkeypatch.setattr(pipeline, "normalize_audio", make_normalize_fake([], lambda kbps: 100))
    monkeypatch.setattr(pipeline, "inspect_media", make_inspect_fake({}))
    monkeypatch.setattr(pipeline, "transcribe_chunk", make_transcribe_fake(calls, result_fn))
    await run(job, settings, store)
    assert job.state == "done"
    assert any(w["code"] == "segments_unavailable" for w in job.warnings)


# ---- bitrate step-down -------------------------------------------------------------


async def test_step_down_when_output_too_large(settings, monkeypatch):
    small_limits = Settings.from_env(
        {
            "APP_ENV": "development",
            "APP_SECRET": "x",
            "TMP_ROOT": str(settings.tmp_root),
            "GROQ_RPM": "100000",
            "GROQ_MAX_UPLOAD_MB": "0.01",  # 10485 bytes
        }
    )
    store = JobStore(small_limits)
    job = make_job(store)
    norm_record = []
    calls = []

    def size_fn(kbps):
        return 20000 if kbps == 128 else 5000

    plan = Plan(
        mode="single",
        speedup_factor=1.0,
        processed_duration_s=10.0,
        processed_bytes_est=160000,
        target_kbps=128,
        chunk_count=1,
        chunk_duration_s=10.0,
        estimated_billed_seconds=10.0,
    )

    def result_fn(name):
        return TranscriptionResult(
            text="ok", segments=(Segment(0, 1, "ok"),), language="en", duration_s=10.0
        )

    monkeypatch.setattr(pipeline, "make_plan", lambda *a, **k: plan)
    monkeypatch.setattr(pipeline, "normalize_audio", make_normalize_fake(norm_record, size_fn))
    monkeypatch.setattr(pipeline, "inspect_media", make_inspect_fake({}))
    monkeypatch.setattr(pipeline, "transcribe_chunk", make_transcribe_fake(calls, result_fn))

    await run(job, small_limits, store)

    assert job.state == "done"
    assert [r["kbps"] for r in norm_record] == [128, 96]
    assert job.result["target_kbps"] == 96
    assert job.plan.target_kbps == 96
    assert not job.dir.exists()


async def test_fails_when_still_too_large_after_step_down(settings, monkeypatch):
    small_limits = Settings.from_env(
        {
            "APP_ENV": "development",
            "APP_SECRET": "x",
            "TMP_ROOT": str(settings.tmp_root),
            "GROQ_RPM": "100000",
            "GROQ_MAX_UPLOAD_MB": "0.01",
        }
    )
    store = JobStore(small_limits)
    job = make_job(store)
    norm_record = []
    plan = Plan(
        mode="single",
        speedup_factor=1.0,
        processed_duration_s=10.0,
        processed_bytes_est=160000,
        target_kbps=128,
        chunk_count=1,
        chunk_duration_s=10.0,
        estimated_billed_seconds=10.0,
    )
    monkeypatch.setattr(pipeline, "make_plan", lambda *a, **k: plan)
    monkeypatch.setattr(pipeline, "normalize_audio", make_normalize_fake(norm_record, lambda kbps: 999999))
    monkeypatch.setattr(pipeline, "inspect_media", make_inspect_fake({}))

    await run(job, small_limits, store)

    assert job.state == "failed"
    assert job.error["code"] == "preprocessing_failed"
    assert [r["kbps"] for r in norm_record] == [128, 96, 64]
    assert not job.dir.exists()


# ---- URL preparation ---------------------------------------------------------------


async def test_prepare_url_job_direct_success(settings, monkeypatch):
    store = JobStore(settings)
    job = store.create(
        source_kind="url",
        source={"kind": "url", "filename": None, "url": "https://example.com/media.mp3"},
        source_url="https://example.com/media.mp3?token=secret",
    )
    progress = {}

    async def fake_fetch(url, dest, *, max_bytes, cancel_event=None, on_progress=None, **kwargs):
        on_progress(50, 100)
        dest.write_bytes(b"media-bytes")
        return FetchResult(
            path=dest,
            size_bytes=11,
            content_type="audio/mpeg",
            final_url="https://example.com/media.mp3",
            display_url="https://example.com/media.mp3",
            filename="media.mp3",
        )

    async def fake_inspect(path, settings):
        assert path.exists()
        return make_media()

    monkeypatch.setattr(pipeline, "safe_fetch", fake_fetch)
    monkeypatch.setattr(pipeline, "inspect_media", fake_inspect)

    await pipeline.prepare_url_job(job, settings)

    assert job.state == "awaiting_confirmation"
    assert job.media.duration_s == 12.0
    assert job.plan is not None
    assert job.source["filename"] == "media.mp3"
    assert job.source_path == job.dir / "source.bin"
    assert job.dir.exists()  # kept until transcription finishes
    assert job.source_url == "https://example.com/media.mp3?token=secret"
    assert "token=secret" not in json.dumps(job.snapshot())


async def test_prepare_url_job_platform_success(settings, monkeypatch):
    store = JobStore(settings)
    job = store.create(
        source_kind="platform",
        source={"kind": "url", "filename": None, "url": "https://www.youtube.com/watch?v=abc"},
        source_url="https://www.youtube.com/watch?v=abc",
    )

    async def fake_ytdlp(url, job_dir, settings, cancel_event=None, on_progress=None):
        if on_progress is not None:
            on_progress(5, 10)
        path = job_dir / "source.webm"
        path.write_bytes(b"media")
        return path

    async def fake_inspect(path, settings):
        return make_media()

    monkeypatch.setattr(pipeline, "download_with_ytdlp", fake_ytdlp)
    monkeypatch.setattr(pipeline, "inspect_media", fake_inspect)

    await pipeline.prepare_url_job(job, settings)
    assert job.state == "awaiting_confirmation"
    assert job.source["filename"] is None
    assert job.plan is not None
    assert job.dir.exists()


async def test_prepare_url_job_failure_cleans_up(settings, monkeypatch):
    store = JobStore(settings)
    job = store.create(
        source_kind="url",
        source={"kind": "url", "filename": None, "url": "https://example.com/x"},
        source_url="https://example.com/x",
    )

    async def failing_fetch(*args, **kwargs):
        raise JobError("download_too_large", "The file is too big.")

    monkeypatch.setattr(pipeline, "safe_fetch", failing_fetch)
    await pipeline.prepare_url_job(job, settings)
    assert job.state == "failed"
    assert job.error["code"] == "download_too_large"
    assert not job.dir.exists()


async def test_prepare_url_job_cancel_cleans_up(settings, monkeypatch):
    store = JobStore(settings)
    job = store.create(
        source_kind="url",
        source={"kind": "url", "filename": None, "url": "https://example.com/x"},
        source_url="https://example.com/x",
    )

    async def cancelling_fetch(*args, **kwargs):
        raise JobCancelled()

    monkeypatch.setattr(pipeline, "safe_fetch", cancelling_fetch)
    await pipeline.prepare_url_job(job, settings)
    assert job.state == "cancelled"
    assert not job.dir.exists()


# ---- video download jobs (format selection) ------------------------------------------


async def test_run_download_job_success(settings, monkeypatch):
    store = JobStore(settings)
    job = store.create(
        source_kind="platform",
        source={"kind": "url", "filename": None, "url": "https://www.youtube.com/watch?v=abc"},
        source_url="https://www.youtube.com/watch?v=abc",
    )
    job.kind = "download"
    job.download_selector = "137+bestaudio/137"
    calls = {}

    async def fake_download_media(
        url, job_dir, settings, *, cancel_event=None, on_progress=None,
        timeout_s=900.0, format_selector=None, filename_template="source.%(ext)s", prefix="source"
    ):
        calls.update(
            url=url, format_selector=format_selector,
            filename_template=filename_template, prefix=prefix,
        )
        path = job_dir / "video.mp4"
        path.write_bytes(b"VIDEO-BYTES")
        if on_progress is not None:
            on_progress(5, 10)
            on_progress(11, 11)
        return DownloadedMedia(
            path=path, title="My: Video/Title?", ext="mp4",
            duration_s=42.5, width=1280, height=720, format_id="137+140",
        )

    monkeypatch.setattr(pipeline, "download_media", fake_download_media)
    await pipeline.run_download_job(job, settings=settings)

    assert job.state == "done"
    assert calls == {
        "url": "https://www.youtube.com/watch?v=abc",
        "format_selector": "137+bestaudio/137",
        "filename_template": "video.%(ext)s",
        "prefix": "video",
    }
    result = job.result
    assert result["kind"] == "download"
    assert result["filename"] == "My VideoTitle.mp4"
    assert result["size_bytes"] == 11
    assert result["width"] == 1280 and result["height"] == 720
    assert result["duration_s"] == pytest.approx(42.5)
    assert result["format_id"] == "137+140"
    assert result["download_url"] == f"/api/jobs/{job.id}/file"
    # The downloaded file is kept for the browser to save; the dir is not cleaned.
    assert job.download_path == job.dir / "video.mp4"
    assert job.download_path.read_bytes() == b"VIDEO-BYTES"
    assert job.dir.exists()
    assert job.snapshot()["kind"] == "download"


async def test_run_download_job_failure_cleans_up(settings, monkeypatch):
    store = JobStore(settings)
    job = store.create(
        source_kind="platform",
        source={"kind": "url", "filename": None, "url": "https://www.youtube.com/watch?v=abc"},
        source_url="https://www.youtube.com/watch?v=abc",
    )
    job.kind = "download"

    async def failing_download_media(*args, **kwargs):
        raise JobError("download_too_large", "The file is too big.")

    monkeypatch.setattr(pipeline, "download_media", failing_download_media)
    await pipeline.run_download_job(job, settings=settings)
    assert job.state == "failed"
    assert job.error["code"] == "download_too_large"
    assert not job.dir.exists()


async def test_run_download_job_cancel_cleans_up(settings, monkeypatch):
    store = JobStore(settings)
    job = store.create(
        source_kind="platform",
        source={"kind": "url", "filename": None, "url": "https://www.youtube.com/watch?v=abc"},
        source_url="https://www.youtube.com/watch?v=abc",
    )
    job.kind = "download"

    async def cancelling_download_media(*args, **kwargs):
        raise JobCancelled()

    monkeypatch.setattr(pipeline, "download_media", cancelling_download_media)
    await pipeline.run_download_job(job, settings=settings)
    assert job.state == "cancelled"
    assert not job.dir.exists()

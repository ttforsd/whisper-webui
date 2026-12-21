import json
import time

import pytest

from app.config import Settings
from app.errors import JobError
from app.jobs import ACTIVE_STATES, TERMINAL_STATES, JobStore
from app.media import MediaInfo
from app.plan import make_plan
from app.transcribe import RateLimitInfo


@pytest.fixture
def settings(tmp_path):
    return Settings.from_env(
        {
            "APP_ENV": "development",
            "APP_SECRET": "x",
            "TMP_ROOT": str(tmp_path),
            "MAX_JOBS": "2",
            "JOB_TTL_S": "100",
            "CONFIRM_TTL_S": "50",
        }
    )


def make_media():
    return MediaInfo(
        duration_s=12.0,
        size_bytes=100000,
        container="mp3",
        audio_codec="mp3",
        channels=1,
        sample_rate=16000,
        bitrate_kbps=64,
        audio_streams=1,
        video_streams=0,
    )


def test_store_create_get_remove(settings):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={"kind": "upload", "filename": "a.mp3", "url": None})
    assert job.id in store.jobs
    assert job.dir.is_dir()
    assert job.dir.name == f"job-{job.id}"
    assert store.get(job.id) is job
    snap = job.snapshot()
    assert snap["id"] == job.id
    assert snap["state"] == "created"
    assert snap["source"]["filename"] == "a.mp3"
    assert snap["preflight"] is None
    assert snap["result"] is None
    assert snap["error"] is None
    assert snap["progress"]["phase"] == "created"

    removed = store.remove(job.id)
    assert removed is job
    assert store.get(job.id) is None
    store.cleanup_dir(job)
    assert not job.dir.exists()


def test_store_max_jobs(settings):
    store = JobStore(settings)
    store.create(source_kind="upload", source={})
    store.create(source_kind="upload", source={})
    with pytest.raises(JobError) as exc:
        store.create(source_kind="upload", source={})
    assert exc.value.code == "too_many_jobs"


def test_state_transitions_and_terminal_guards(settings):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={})
    assert job.state in ACTIVE_STATES

    assert job.set_state("awaiting_confirmation", detail="ready") is True
    assert job.state == "awaiting_confirmation"
    assert job.detail == "ready"

    assert job.set_state("preprocessing", detail="prep") is True
    assert job.set_state("transcribing", detail="stt") is True
    job.set_progress(percent=50.0, chunk_index=1, chunk_count=2)
    assert job.progress_percent == 50.0
    assert job.chunk_index == 1 and job.chunk_count == 2

    assert job.finish({"text": "hi"}) is True
    assert job.state == "done"
    assert job.state in TERMINAL_STATES
    assert job.progress_percent == 100.0
    assert job.result == {"text": "hi"}
    # Once terminal, everything is ignored.
    assert job.fail(JobError("x", "y")) is False
    assert job.cancel() is False
    assert job.set_state("preprocessing") is False
    job.set_progress(percent=10.0)
    assert job.progress_percent == 100.0
    assert job.state == "done"


def test_fail_and_cancel(settings):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={})
    assert job.fail(JobError("rate_limited", "Slow down", retry_after_s=30.0, rate_limit={"remaining_requests": 0})) is True
    assert job.state == "failed"
    assert job.error["code"] == "rate_limited"
    assert job.error["retry_after_s"] == 30.0
    assert job.detail == "Slow down"

    job2 = store.create(source_kind="upload", source={})
    assert not job2.cancel_event.is_set()
    assert job2.cancel() is True
    assert job2.state == "cancelled"
    assert job2.cancel_event.is_set()
    assert job2.snapshot()["progress"]["phase"] == "cancelled"


def test_warnings_dedupe_and_rate_limit(settings):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={})
    job.add_warning("segments_unavailable", "first")
    job.add_warning("segments_unavailable", "second")
    assert job.warnings == [{"code": "segments_unavailable", "message": "first"}]
    job.add_warning("other", "third")
    assert len(job.warnings) == 2

    job.set_rate_limit(RateLimitInfo(limit_requests=100, remaining_requests=9))
    assert job.rate_limit == {"limit_requests": 100, "remaining_requests": 9}
    job.set_rate_limit({"remaining_requests": 8})
    assert job.rate_limit == {"remaining_requests": 8}


def test_snapshot_with_preflight(settings):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={"kind": "upload", "filename": "a.mp3", "url": None})
    job.media = make_media()
    job.plan = make_plan(12.0, 100000, limits=settings.limits)
    job.options = {"model": "whisper-large-v3", "language": "en", "speedup": {"enabled": False, "factor": 1.0}}
    snap = job.snapshot()
    assert snap["preflight"]["media"]["duration_s"] == 12.0
    assert snap["preflight"]["plan"]["mode"] == "single"
    assert snap["options"]["model"] == "whisper-large-v3"
    json.dumps(snap)  # must be JSON serializable


def test_job_ids_are_unguessable_and_dirs_isolated(settings):
    store = JobStore(settings)
    a = store.create(source_kind="upload", source={})
    b = store.create(source_kind="upload", source={})
    assert a.id != b.id
    assert len(a.id) >= 16
    assert a.dir != b.dir


def test_janitor_removes_terminal_after_ttl(settings):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={})
    job.finish({"text": "x"})
    assert job.dir.is_dir()
    store.janitor_pass(now=time.monotonic() + 60)  # below job_ttl_s (100)
    assert store.get(job.id) is job
    store.janitor_pass(now=time.monotonic() + 150)
    assert store.get(job.id) is None
    assert not job.dir.exists()


def test_janitor_removes_stale_awaiting_confirmation(settings):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={})
    job.set_state("awaiting_confirmation")
    store.janitor_pass(now=time.monotonic() + 10)
    assert store.get(job.id) is job
    store.janitor_pass(now=time.monotonic() + 60)  # confirm_ttl_s = 50
    assert store.get(job.id) is None
    assert job.state == "cancelled"
    assert not job.dir.exists()


def test_janitor_cancels_stale_active_job(settings):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={})
    job.set_state("downloading")
    store.janitor_pass(now=time.monotonic() + 60)
    assert store.get(job.id) is job
    store.janitor_pass(now=time.monotonic() + 150)
    assert store.get(job.id) is None
    assert job.state == "cancelled"
    assert not job.dir.exists()


def test_sweep_orphans(settings, tmp_path):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={})
    orphan = tmp_path / "job-orphan"
    orphan.mkdir()
    (orphan / "stale.bin").write_bytes(b"x")
    other = tmp_path / "keep-me"
    other.mkdir()
    store.sweep_orphans()
    assert not orphan.exists()
    assert other.exists()
    assert job.dir.exists()


async def test_shutdown_cleans_everything(settings):
    store = JobStore(settings)
    job = store.create(source_kind="upload", source={})
    (job.dir / "x").write_bytes(b"x")
    await store.shutdown()
    assert store.jobs == {}
    assert not job.dir.exists()

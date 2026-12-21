"""In-memory job model, store, temp-directory lifecycle and janitor.

Everything runs on the single event-loop thread, so Job mutations are plain
synchronous attribute updates (no awaits inside a transition) and cannot be
interleaved with snapshots.
"""

from __future__ import annotations

import asyncio
import secrets
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import Settings
from .errors import JobError
from .media import MediaInfo
from .plan import Plan
from .transcribe import RateLimitInfo

TERMINAL_STATES = frozenset({"done", "failed", "cancelled"})
ACTIVE_STATES = frozenset(
    {
        "created",
        "downloading",
        "inspecting",
        "awaiting_confirmation",
        "preprocessing",
        "transcribing",
        "formatting",
    }
)
STATES = TERMINAL_STATES | ACTIVE_STATES
_KEEP = object()


@dataclass
class Job:
    id: str
    dir: Path
    created_at: float
    updated_at: float
    state: str = "created"
    source: dict = field(default_factory=dict)
    source_kind: str = "upload"  # "upload" | "url"
    kind: str = "transcribe"  # "transcribe" | "download"
    source_url: str | None = None
    source_path: Path | None = None
    download_selector: str | None = None
    download_path: Path | None = None
    media: MediaInfo | None = None
    plan: Plan | None = None
    options: dict = field(
        default_factory=lambda: {
            "model": None,
            "language": None,
            "speedup": {"enabled": False, "factor": 1.0},
        }
    )
    warnings: list[dict] = field(default_factory=list)
    progress_phase: str | None = None
    progress_percent: float | None = None
    chunk_index: int = 0
    chunk_count: int = 0
    detail: str | None = None
    rate_limit: dict | None = None
    error: dict | None = None
    result: dict | None = None
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None

    def _touch(self) -> None:
        self.updated_at = time.monotonic()

    # ---- transitions -------------------------------------------------------

    def set_state(self, state: str, *, detail: str | None = None, percent=_KEEP) -> bool:
        if self.state in TERMINAL_STATES:
            return False
        self.state = state
        self.progress_phase = state
        if detail is not None:
            self.detail = detail
        if percent is not _KEEP:
            self.progress_percent = percent
        self._touch()
        return True

    def set_progress(
        self,
        *,
        percent=_KEEP,
        detail=_KEEP,
        chunk_index=_KEEP,
        chunk_count=_KEEP,
    ) -> None:
        if self.state in TERMINAL_STATES:
            return
        if percent is not _KEEP:
            self.progress_percent = percent
        if detail is not _KEEP:
            self.detail = detail
        if chunk_index is not _KEEP:
            self.chunk_index = chunk_index
        if chunk_count is not _KEEP:
            self.chunk_count = chunk_count
        self._touch()

    def add_warning(self, code: str, message: str) -> None:
        if any(w.get("code") == code for w in self.warnings):
            return
        self.warnings.append({"code": code, "message": message})
        self._touch()

    def set_rate_limit(self, info: RateLimitInfo | dict) -> None:
        self.rate_limit = info.to_dict() if isinstance(info, RateLimitInfo) else dict(info)
        self._touch()

    def fail(self, error: JobError) -> bool:
        if self.state in TERMINAL_STATES:
            return False
        self.state = "failed"
        self.error = error.to_dict()
        self.progress_phase = "failed"
        self.detail = error.message
        self._touch()
        return True

    def finish(self, result: dict, detail: str = "Transcription complete.") -> bool:
        if self.state in TERMINAL_STATES:
            return False
        self.state = "done"
        self.result = result
        self.progress_phase = "done"
        self.progress_percent = 100.0
        self.detail = detail
        self._touch()
        return True

    def cancel(self) -> bool:
        if self.state in TERMINAL_STATES:
            return False
        self.state = "cancelled"
        self.progress_phase = "cancelled"
        self.detail = "Cancelled."
        self.cancel_event.set()
        self._touch()
        return True

    # ---- view ---------------------------------------------------------------

    def snapshot(self) -> dict:
        preflight = None
        if self.media is not None:
            preflight = {
                "media": self.media.to_dict(),
                "plan": self.plan.to_dict() if self.plan is not None else None,
            }
        return {
            "id": self.id,
            "kind": self.kind,
            "state": self.state,
            "source": dict(self.source),
            "progress": {
                "phase": self.progress_phase or self.state,
                "percent": self.progress_percent,
                "chunk_index": self.chunk_index,
                "chunk_count": self.chunk_count,
                "detail": self.detail,
            },
            "preflight": preflight,
            "options": {
                "model": self.options.get("model"),
                "language": self.options.get("language"),
                "speedup": dict(self.options.get("speedup") or {}),
            },
            "warnings": [dict(w) for w in self.warnings],
            "rate_limit": self.rate_limit,
            "error": self.error,
            "result": self.result,
        }


class JobStore:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.jobs: dict[str, Job] = {}
        self.semaphore = asyncio.Semaphore(settings.max_concurrent_jobs)

    def create(self, *, source_kind: str, source: dict, source_url: str | None = None) -> Job:
        if len(self.jobs) >= self.settings.max_jobs:
            raise JobError(
                "too_many_jobs",
                "Too many jobs are in progress. Wait for some to finish or remove old ones.",
            )
        job_id = secrets.token_urlsafe(16)
        job_dir = Path(self.settings.tmp_root) / f"job-{job_id}"
        job_dir.mkdir(parents=True, exist_ok=False)
        now = time.monotonic()
        job = Job(
            id=job_id,
            dir=job_dir,
            created_at=now,
            updated_at=now,
            source=dict(source),
            source_kind=source_kind,
            source_url=source_url,
        )
        self.jobs[job_id] = job
        return job

    def get(self, job_id: str) -> Job | None:
        return self.jobs.get(job_id)

    def remove(self, job_id: str) -> Job | None:
        return self.jobs.pop(job_id, None)

    def cleanup_dir(self, job: Job) -> None:
        shutil.rmtree(job.dir, ignore_errors=True)

    def sweep_orphans(self) -> None:
        """Delete job-* temp dirs left over from a previous process."""
        root = Path(self.settings.tmp_root)
        if not root.exists():
            return
        for entry in root.iterdir():
            if entry.is_dir() and entry.name.startswith("job-"):
                job_id = entry.name[len("job-") :]
                if job_id not in self.jobs:
                    shutil.rmtree(entry, ignore_errors=True)

    def janitor_pass(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        for job_id, job in list(self.jobs.items()):
            age = now - job.updated_at
            if job.state in TERMINAL_STATES:
                if age > self.settings.job_ttl_s:
                    self.remove(job_id)
                    self.cleanup_dir(job)
            elif job.state == "awaiting_confirmation":
                if age > self.settings.confirm_ttl_s:
                    job.cancel()
                    self.remove(job_id)
                    self.cleanup_dir(job)
            elif age > self.settings.job_ttl_s:
                # Stuck active job: cancel, drop it, clean up its files.
                job.cancel()
                if job.task is not None and not job.task.done():
                    job.task.cancel()
                self.remove(job_id)
                self.cleanup_dir(job)

    async def shutdown(self) -> None:
        for job_id, job in list(self.jobs.items()):
            job.cancel_event.set()
            job.cancel()
            if job.task is not None and not job.task.done():
                job.task.cancel()
        self.jobs.clear()
        root = Path(self.settings.tmp_root)
        if root.exists():
            for entry in root.iterdir():
                if entry.is_dir() and entry.name.startswith("job-"):
                    shutil.rmtree(entry, ignore_errors=True)

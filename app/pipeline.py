"""Job orchestration: URL acquisition, preprocessing, chunked transcription, formatting."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
from dataclasses import replace

import httpx

from .config import Settings
from .errors import JobCancelled, JobError
from .jobs import Job, JobStore
from .media import (
    AudioChunkFile,
    DownloadedMedia,
    MediaInfo,
    download_media,
    download_with_ytdlp,
    inspect_media,
    normalize_audio,
    split_audio,
)
from .plan import BUDGET_MARGIN, Plan, format_bytes, make_plan
from .srt import TimedChunk, build_srt, merge_chunks
from .ssrf import safe_fetch
from .transcribe import sleep_cancelable, transcribe_chunk

logger = logging.getLogger(__name__)


def cleanup_job_dir(job: Job) -> None:
    shutil.rmtree(job.dir, ignore_errors=True)


def plan_for(media: MediaInfo, settings: Settings, speedup_factor: float = 1.0) -> Plan:
    return make_plan(
        media.duration_s,
        media.size_bytes,
        limits=settings.limits,
        speedup_factor=speedup_factor,
        max_chunks=settings.max_chunks,
        max_speedup=settings.max_speedup,
        audio_streams=media.audio_streams,
        video_streams=media.video_streams,
    )


async def _run_cancelled_cleanup(job: Job) -> None:
    job.cancel()
    cleanup_job_dir(job)


# ------------------------------------------------------------------ URL acquire


async def prepare_url_job(job: Job, settings: Settings) -> None:
    """Download (yt-dlp or SSRF-safe fetch) and inspect a URL job."""
    try:
        assert job.source_url is not None

        def on_progress(written: int, total: int | None) -> None:
            if total:
                percent = round(min(100.0, written / total * 100.0), 1)
                detail = f"Downloading… {format_bytes(written)} of {format_bytes(total)}"
            else:
                percent = None
                detail = f"Downloading… {format_bytes(written)}"
            job.set_progress(percent=percent, detail=detail)

        job.set_state("downloading", detail="Downloading media…", percent=None)
        if job.source_kind == "platform":
            path = await download_with_ytdlp(
                job.source_url,
                job.dir,
                settings,
                cancel_event=job.cancel_event,
                on_progress=on_progress,
            )
        else:
            result = await safe_fetch(
                job.source_url,
                job.dir / "source.bin",
                max_bytes=settings.max_download_bytes,
                cancel_event=job.cancel_event,
                on_progress=on_progress,
            )
            path = result.path
            if result.filename:
                job.source = {**job.source, "filename": result.filename[:200]}

        job.source_path = path
        job.set_state("inspecting", detail="Inspecting media…", percent=None)
        info = await inspect_media(path, settings)
        job.media = info
        job.plan = plan_for(info, settings)
        job.set_progress(percent=0.0, chunk_index=0, chunk_count=0)
        job.set_state(
            "awaiting_confirmation",
            detail="Ready. Review the summary and options, then start transcription.",
            percent=0.0,
        )
    except JobCancelled:
        await _run_cancelled_cleanup(job)
    except JobError as err:
        job.fail(err)
        cleanup_job_dir(job)
    except asyncio.CancelledError:
        await _run_cancelled_cleanup(job)
        raise
    except Exception:
        logger.exception("URL job preparation failed")
        job.fail(JobError("internal_error", "An unexpected error occurred while preparing the media."))
        cleanup_job_dir(job)


# --------------------------------------------------------------- video download


def download_filename(media: DownloadedMedia) -> str:
    """A user-friendly filename for a downloaded video (also sent as attachment)."""
    base = media.title or "video"
    base = "".join(
        ch for ch in base if ch.isprintable() and ch not in '\\/:*?"<>|'
    )
    base = " ".join(base.split())[:120].strip() or "video"
    ext = media.ext or media.path.suffix.lstrip(".") or "bin"
    return f"{base}.{ext}"


async def run_download_job(job: Job, *, settings: Settings) -> None:
    """Download the user-chosen video format; keep the file until saved or expired."""
    try:
        assert job.source_url is not None

        def on_progress(written: int, total: int | None) -> None:
            if total:
                percent = round(min(100.0, written / total * 100.0), 1)
                detail = f"Downloading… {format_bytes(written)} of {format_bytes(total)}"
            else:
                percent = None
                detail = f"Downloading… {format_bytes(written)}"
            job.set_progress(percent=percent, detail=detail)

        job.set_state("downloading", detail="Downloading video…", percent=None)
        media = await download_media(
            job.source_url,
            job.dir,
            settings,
            cancel_event=job.cancel_event,
            on_progress=on_progress,
            format_selector=job.download_selector,
            filename_template="video.%(ext)s",
            prefix="video",
        )
        filename = download_filename(media)
        job.download_path = media.path
        job.finish(
            {
                "kind": "download",
                "filename": filename,
                "size_bytes": media.path.stat().st_size,
                "title": media.title,
                "ext": media.ext,
                "width": media.width,
                "height": media.height,
                "duration_s": media.duration_s,
                "format_id": media.format_id,
                "download_url": f"/api/jobs/{job.id}/file",
            },
            detail="Video downloaded.",
        )
    except JobCancelled:
        job.cancel()
        cleanup_job_dir(job)
    except JobError as err:
        job.fail(err)
        cleanup_job_dir(job)
    except asyncio.CancelledError:
        job.cancel()
        cleanup_job_dir(job)
        raise
    except Exception:
        logger.exception("Video download job failed unexpectedly")
        job.fail(JobError("internal_error", "An unexpected error occurred during the download."))
        cleanup_job_dir(job)


# -------------------------------------------------------------------- processing


async def _preprocess(
    job: Job, plan: Plan, settings: Settings, speedup_factor: float
) -> tuple[int, float]:
    """Transcode to MP3, stepping down the bitrate ladder if the output is too big.

    Returns ``(actual_kbps, measured_processed_duration_s)``.
    """
    assert job.source_path is not None
    ladder = sorted(settings.limits.ladder_kbps, reverse=True)
    try:
        index = ladder.index(plan.target_kbps)
    except ValueError:
        index = len(ladder) - 1
    budget = int(settings.limits.max_upload_bytes * BUDGET_MARGIN)
    processed_path = job.dir / "processed.mp3"

    attempts = 0
    kbps = ladder[index]
    while True:
        attempts += 1
        kbps = ladder[index]

        def handle_progress(fraction: float) -> None:
            pct = max(0.0, min(1.0, fraction)) * 100.0
            job.set_progress(percent=round(pct, 1), detail=f"Preprocessing audio… {int(pct)}%")

        await normalize_audio(
            job.source_path,
            processed_path,
            settings=settings,
            target_kbps=kbps,
            speedup_factor=speedup_factor,
            expected_duration_s=plan.processed_duration_s,
            cancel_event=job.cancel_event,
            on_progress=handle_progress,
        )
        size = processed_path.stat().st_size
        if plan.mode == "single" and size > budget and index < len(ladder) - 1 and attempts < 3:
            index += 1
            job.set_progress(
                percent=0.0,
                detail=f"Output was {format_bytes(size)}; re-encoding at {ladder[index]} kbps…",
            )
            continue
        break

    size = processed_path.stat().st_size
    if plan.mode == "single" and size > settings.limits.max_upload_bytes:
        raise JobError(
            "preprocessing_failed",
            "Could not compress the audio below the upload limit. Try enabling speed-up.",
        )
    info = await inspect_media(processed_path, settings)
    return kbps, info.duration_s


async def _build_chunks(
    job: Job,
    plan: Plan,
    processed_path,
    processed_duration: float,
    settings: Settings,
) -> list[AudioChunkFile]:
    if plan.mode == "single":
        return [AudioChunkFile(path=processed_path, offset=0.0, duration_s=processed_duration)]

    job.set_progress(detail="Splitting audio into parts…")
    paths = await split_audio(
        processed_path,
        job.dir,
        plan.chunk_duration_s,
        settings=settings,
        cancel_event=job.cancel_event,
    )
    chunks: list[AudioChunkFile] = []
    offset = 0.0
    for path in paths:
        if path.stat().st_size > settings.limits.max_upload_bytes:
            raise JobError(
                "preprocessing_failed",
                "A split part still exceeds the upload limit. Try enabling speed-up.",
            )
        info = await inspect_media(path, settings)
        chunks.append(AudioChunkFile(path=path, offset=offset, duration_s=info.duration_s))
        offset += info.duration_s
    if len(chunks) > plan.chunk_count:
        job.add_warning(
            "chunk_count_adjusted",
            f"The audio was split into {len(chunks)} parts instead of the estimated {plan.chunk_count}.",
        )
    return chunks


async def _acquire_cancelable(semaphore: asyncio.Semaphore, cancel_event: asyncio.Event) -> None:
    acquire_task = asyncio.create_task(semaphore.acquire())
    cancel_task = asyncio.create_task(cancel_event.wait())
    try:
        done, _ = await asyncio.wait(
            {acquire_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED
        )
        if acquire_task in done and acquire_task.result():
            return
        acquire_task.cancel()
        try:
            await acquire_task
        except (asyncio.CancelledError, Exception):
            pass
        raise JobCancelled()
    finally:
        if not cancel_task.done():
            cancel_task.cancel()


async def run_transcription(
    job: Job,
    *,
    settings: Settings,
    client: httpx.AsyncClient,
    api_key: str,
    base_url: str,
    model: str,
    language: str | None,
    speedup_factor: float,
    store: JobStore | None = None,
) -> None:
    """Preprocess, transcribe (possibly in chunks), format, and clean up."""
    started = time.monotonic()
    acquired = False
    semaphore = store.semaphore if store is not None else None

    try:
        if job.media is None or job.source_path is None:
            raise JobError("invalid_state", "This job has no media to transcribe.")

        f = max(1.0, float(speedup_factor))
        plan = plan_for(job.media, settings, f)
        job.plan = plan
        job.options = {
            "model": model,
            "language": language,
            "speedup": {"enabled": f > 1.0, "factor": f},
        }
        queued = semaphore is not None and semaphore.locked()
        job.set_state(
            "preprocessing",
            detail="Queued behind another job…" if queued else "Preprocessing audio…",
            percent=0.0,
        )

        if semaphore is not None:
            await _acquire_cancelable(semaphore, job.cancel_event)
            acquired = True
            if job.cancel_event.is_set():
                raise JobCancelled()
            job.set_progress(detail="Preprocessing audio…")

        # ---- preprocess ----------------------------------------------------
        kbps, processed_duration = await _preprocess(job, plan, settings, f)
        if kbps != plan.target_kbps:
            plan = replace(
                plan,
                target_kbps=kbps,
                processed_bytes_est=int(plan.processed_duration_s * kbps * 1000 / 8),
            )
            job.plan = plan
        processed_path = job.dir / "processed.mp3"

        # ---- chunks --------------------------------------------------------
        chunks = await _build_chunks(job, plan, processed_path, processed_duration, settings)
        multi = len(chunks) > 1
        job.set_progress(chunk_index=0, chunk_count=len(chunks))

        # ---- transcribe ----------------------------------------------------
        job.set_state(
            "transcribing",
            detail=(f"Transcribing part 1 of {len(chunks)}…" if multi else "Transcribing audio…"),
            percent=0.0,
        )
        results = []
        rate_interval = 60.0 / max(1, settings.limits.rpm)
        last_start: float | None = None
        for index, chunk in enumerate(chunks):
            if job.cancel_event.is_set():
                raise JobCancelled()
            if last_start is not None:
                wait = rate_interval - (time.monotonic() - last_start)
                if wait > 0:
                    job.set_progress(
                        detail=f"Waiting {wait:.0f}s before the next request (rate limit)…"
                    )
                    await sleep_cancelable(wait, job.cancel_event)
            last_start = time.monotonic()
            detail = (
                f"Transcribing part {index + 1} of {len(chunks)}…"
                if multi
                else "Transcribing audio…"
            )
            job.set_progress(chunk_index=index + 1, detail=detail)
            result = await transcribe_chunk(
                client,
                chunk.path,
                base_url=base_url,
                api_key=api_key,
                model=model,
                language=language,
                settings=settings,
                cancel_event=job.cancel_event,
                on_rate_limit=job.set_rate_limit,
            )
            results.append((chunk, result))
            job.set_progress(percent=round((index + 1) / len(chunks) * 100.0, 1))
            if result.segments_fallback:
                job.add_warning(
                    "segments_unavailable",
                    "The transcription service returned no segment timestamps; the SRT "
                    "contains a single segment covering the whole file.",
                )

        # ---- format --------------------------------------------------------
        job.set_state("formatting", detail="Building the transcript and subtitles…", percent=100.0)
        text_out = " ".join(r.text.strip() for _, r in results if r.text and r.text.strip())
        timed = [TimedChunk(offset=chunk.offset, segments=r.segments) for chunk, r in results]
        merged = merge_chunks(timed, speed_factor=f)
        srt_out = build_srt(merged)
        detected_language = next((r.language for _, r in results if r.language), None)
        processed_total = sum(chunk.duration_s for chunk, _ in results)
        processed_bytes = 0
        for chunk, _ in results:
            try:
                processed_bytes += chunk.path.stat().st_size
            except OSError:
                pass
        result_dict = {
            "text": text_out,
            "srt": srt_out,
            "language": detected_language or language,
            "duration_s": job.media.duration_s,
            "processed_duration_s": processed_total,
            "segments": len(merged),
            "model": model,
            "chunks": len(chunks),
            "speedup_factor": f,
            "target_kbps": kbps,
            "processed_bytes": processed_bytes,
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }
        job.finish(result_dict)
    except JobCancelled:
        job.cancel()
    except JobError as err:
        job.fail(err)
    except asyncio.CancelledError:
        job.cancel()
        raise
    except Exception:
        logger.exception("Transcription job failed unexpectedly")
        job.fail(JobError("internal_error", "An unexpected error occurred during transcription."))
    finally:
        if acquired and semaphore is not None:
            semaphore.release()
        # Files are deleted right after transcription completes, fails or is cancelled.
        cleanup_job_dir(job)

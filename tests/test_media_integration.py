"""Real ffmpeg/ffprobe smoke tests. Skipped when the tools are unavailable."""

import asyncio
import shutil

import pytest

from app.config import Settings
from app.errors import JobCancelled, JobError
from app.media import (
    inspect_media,
    normalize_audio,
    run_process,
    split_audio,
)

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
    reason="ffmpeg/ffprobe not installed",
)


@pytest.fixture
def settings():
    return Settings.from_env({"APP_ENV": "development", "APP_SECRET": "x"})


async def synth_wav(path, seconds):
    out = await run_process(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            str(path),
        ]
    )
    assert out.returncode == 0, out.stderr
    return path


async def synth_video(path, seconds):
    out = await run_process(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc=size=64x64:rate=5:duration={seconds}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-map", "0:v", "-map", "1:a",
            "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(path),
        ]
    )
    assert out.returncode == 0, out.stderr
    return path


async def test_inspect_wav(tmp_path, settings):
    wav = await synth_wav(tmp_path / "tone.wav", 3)
    info = await inspect_media(wav, settings)
    assert info.duration_s == pytest.approx(3.0, abs=0.1)
    assert info.audio_streams == 1
    assert info.video_streams == 0
    assert info.channels == 1
    assert info.size_bytes == wav.stat().st_size


async def test_inspect_rejects_garbage(tmp_path, settings):
    bad = tmp_path / "bad.mp3"
    bad.write_text("this is not media")
    with pytest.raises(JobError) as exc:
        await inspect_media(bad, settings)
    assert exc.value.code == "unreadable_media"


async def test_inspect_video_only_has_no_audio(tmp_path, settings):
    video = tmp_path / "silent.mp4"
    out = await run_process(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=64x64:rate=5:duration=1",
            "-c:v", "mpeg4", str(video),
        ]
    )
    assert out.returncode == 0, out.stderr
    with pytest.raises(JobError) as exc:
        await inspect_media(video, settings)
    assert exc.value.code == "no_audio_stream"


async def test_normalize_strips_video_and_downmixes(tmp_path, settings):
    video = await synth_video(tmp_path / "clip.mp4", 3)
    info = await inspect_media(video, settings)
    assert info.video_streams == 1

    out_path = tmp_path / "processed.mp3"
    progress = []
    await normalize_audio(
        video,
        out_path,
        settings=settings,
        target_kbps=32,
        expected_duration_s=info.duration_s,
        on_progress=lambda p: progress.append(p),
    )
    processed = await inspect_media(out_path, settings)
    assert processed.video_streams == 0
    assert processed.audio_streams == 1
    assert processed.channels == 1
    assert processed.sample_rate == 16000
    assert processed.audio_codec == "mp3"
    assert processed.duration_s == pytest.approx(info.duration_s, abs=0.25)
    assert progress and progress[-1] == 1.0
    # 3 s at 32 kbps ~ 12 kB plus small container overhead.
    assert out_path.stat().st_size < 32 * 1000 / 8 * 3 * 1.3 + 4096


async def test_normalize_speedup_halves_duration(tmp_path, settings):
    wav = await synth_wav(tmp_path / "tone.wav", 4)
    out_path = tmp_path / "fast.mp3"
    await normalize_audio(
        wav, out_path, settings=settings, target_kbps=32, speedup_factor=2.0, expected_duration_s=2.0
    )
    processed = await inspect_media(out_path, settings)
    assert processed.duration_s == pytest.approx(2.0, abs=0.25)


async def test_normalize_cancel(tmp_path, settings):
    wav = await synth_wav(tmp_path / "tone.wav", 10)
    cancel = asyncio.Event()
    cancel.set()
    with pytest.raises(JobCancelled):
        await normalize_audio(
            wav, tmp_path / "out.mp3", settings=settings, target_kbps=32, cancel_event=cancel
        )


async def test_split_audio_produces_separate_chunks(tmp_path, settings):
    wav = await synth_wav(tmp_path / "tone.wav", 9)
    processed = tmp_path / "processed.mp3"
    await normalize_audio(wav, processed, settings=settings, target_kbps=24, expected_duration_s=9)

    chunks = await split_audio(processed, tmp_path, 3.0, settings=settings)
    # The segment muxer cuts on MP3 frame boundaries, so an extra short tail
    # chunk is possible; the pipeline measures actual chunk durations.
    assert len(chunks) in (3, 4)
    durations = []
    for chunk in chunks:
        info = await inspect_media(chunk, settings)
        durations.append(info.duration_s)
    assert sum(durations) == pytest.approx(9.0, abs=0.4)
    assert all(0 < d <= 3.2 for d in durations)
    assert sum(1 for d in durations if d > 2.0) >= 3
    # Cumulative offsets are monotonically increasing.
    offsets = [0.0]
    for d in durations[:-1]:
        offsets.append(offsets[-1] + d)
    assert offsets == sorted(offsets)
    assert offsets[1] == pytest.approx(durations[0])

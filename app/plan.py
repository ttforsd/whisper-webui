"""Pure preprocessing decision logic: bitrate, chunking, speed-up suggestions.

No I/O here so every rule is unit-testable. All sizes are bytes; durations
seconds. The budget leaves a 3 % margin under the provider's upload limit for
MP3 framing/ID3 overhead; the pipeline additionally verifies the real output
size and steps down a bitrate rung if the estimate was optimistic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .config import Limits

BUDGET_MARGIN = 0.97


@dataclass(frozen=True)
class PlanWarning:
    code: str
    message: str
    suggested_speedup: float | None = None

    def to_dict(self) -> dict:
        out: dict = {"code": self.code, "message": self.message}
        if self.suggested_speedup is not None:
            out["suggested_speedup"] = self.suggested_speedup
        return out


@dataclass(frozen=True)
class Plan:
    mode: str  # "single" | "chunked"
    speedup_factor: float
    processed_duration_s: float
    processed_bytes_est: int
    target_kbps: int
    chunk_count: int
    chunk_duration_s: float
    estimated_billed_seconds: float
    suggestions: dict[str, float] = field(default_factory=dict)  # ash / asd / size
    warnings: tuple[PlanWarning, ...] = ()

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "speedup_factor": self.speedup_factor,
            "processed_duration_s": self.processed_duration_s,
            "processed_bytes_est": self.processed_bytes_est,
            "target_kbps": self.target_kbps,
            "chunk_count": self.chunk_count,
            "chunk_duration_s": self.chunk_duration_s,
            "estimated_billed_seconds": self.estimated_billed_seconds,
            "suggestions": self.suggestions,
            "warnings": [w.to_dict() for w in self.warnings],
        }


def format_duration(seconds: float) -> str:
    """Compact human duration: ``1h 30m``, ``45m``, ``30s``."""
    total = int(round(seconds))
    if total >= 3600:
        hours, rem = divmod(total, 3600)
        minutes = rem // 60
        return f"{hours}h {minutes:02d}m" if minutes else f"{hours}h"
    if total >= 60:
        minutes, secs = divmod(total, 60)
        return f"{minutes}m {secs:02d}s" if secs else f"{minutes}m"
    return f"{total}s"


def format_bytes(size: float) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def atempo_chain(factor: float) -> list[str]:
    """FFmpeg filter chain for pitch-preserving speed-up (portable <= 2x steps)."""
    if factor <= 1.000001:
        return []
    parts: list[str] = []
    remaining = float(factor)
    while remaining > 2.0:
        parts.append("atempo=2.0")
        remaining /= 2.0
    parts.append(f"atempo={remaining:.6f}")
    return parts


def _round_up_tenth(value: float) -> float:
    return math.ceil(value * 10 - 1e-9) / 10


def make_plan(
    duration_s: float,
    size_bytes: int,
    *,
    limits: Limits,
    speedup_factor: float = 1.0,
    max_chunks: int = 24,
    max_speedup: float = 4.0,
    audio_streams: int = 1,
    video_streams: int = 0,
) -> Plan:
    if duration_s <= 0 or duration_s != duration_s:
        raise ValueError("duration_s must be a positive number")
    f = float(speedup_factor)
    if f < 1.0:
        f = 1.0

    budget = int(limits.max_upload_bytes * BUDGET_MARGIN)
    processed = duration_s / f
    ladder = tuple(sorted(limits.ladder_kbps, reverse=True))
    min_kbps = ladder[-1]

    max_kbps = math.floor(budget * 8 / (processed * 1000)) if processed > 0 else 0
    single_kbps = next((b for b in ladder if b <= max_kbps), None)

    warnings: list[PlanWarning] = []

    if single_kbps is not None:
        mode = "single"
        target_kbps = single_kbps
        chunk_count = 1
        chunk_duration_s = processed
    else:
        mode = "chunked"
        chosen: tuple[int, int] | None = None
        for b in ladder:
            max_chunk_s = budget * 8 / (b * 1000)
            n = max(1, math.ceil(processed / max_chunk_s))
            if n <= max_chunks:
                chosen = (b, n)
                break
        if chosen is None:
            max_chunk_s = budget * 8 / (min_kbps * 1000)
            n = max(1, math.ceil(processed / max_chunk_s))
            chosen = (min_kbps, n)
            warnings.append(
                PlanWarning(
                    code="too_many_chunks",
                    message=(
                        f"This recording needs {n} parts even at the lowest bitrate; "
                        f"the limit is {max_chunks}. Try speeding the audio up."
                    ),
                )
            )
        target_kbps, chunk_count = chosen
        chunk_duration_s = processed / chunk_count

    processed_bytes_est = int(math.ceil(processed * target_kbps * 1000 / 8))
    estimated_billed = chunk_count * max(limits.min_billed_seconds, chunk_duration_s)

    suggested_ash = 1.0
    suggested_asd = 1.0
    if processed > limits.ash_seconds:
        suggested_ash = max(1.0, _round_up_tenth(duration_s / (0.99 * limits.ash_seconds)))
        over_cap = (
            f" — even at the maximum {max_speedup:g}x it stays above the limit."
            if suggested_ash > max_speedup
            else f" — try speeding the audio up to about {suggested_ash:g}x."
        )
        warnings.append(
            PlanWarning(
                code="exceeds_ash",
                message=(
                    f"Audio is {format_duration(processed)}, above the provider's hourly "
                    f"audio allowance of {format_duration(limits.ash_seconds)}{over_cap}"
                ),
                suggested_speedup=suggested_ash,
            )
        )
    if processed > limits.asd_seconds:
        suggested_asd = max(1.0, _round_up_tenth(duration_s / (0.99 * limits.asd_seconds)))
        warnings.append(
            PlanWarning(
                code="exceeds_asd",
                message=(
                    f"Audio is {format_duration(processed)}, above the provider's daily "
                    f"audio allowance of {format_duration(limits.asd_seconds)}"
                ),
                suggested_speedup=suggested_asd,
            )
        )

    suggested_size = 1.0
    if mode == "chunked":
        # Speed-up that would let the file fit a single request at 32 kbps (or
        # the ladder minimum if the ladder is lower).
        comfort_kbps = 32 if any(b == 32 for b in ladder) else min_kbps
        needed = duration_s * (comfort_kbps * 1000 / 8) / budget
        suggested_size = max(1.0, _round_up_tenth(needed))
        if suggested_size > max_speedup:
            suggested_size = float(max_speedup)
        warnings.append(
            PlanWarning(
                code="chunking_required",
                message=(
                    f"The audio is too long for one upload even at {target_kbps} kbps, so it "
                    f"will be split into {chunk_count} parts ({chunk_count} API requests). "
                    f"Speeding it up about {suggested_size:g}x would fit it in a single request."
                ),
                suggested_speedup=suggested_size,
            )
        )

    if chunk_count > limits.rpd:
        warnings.append(
            PlanWarning(
                code="chunks_exceed_rpd",
                message=(
                    f"{chunk_count} parts exceed the provider's daily request allowance "
                    f"of {limits.rpd}."
                ),
            )
        )

    if f > 1.0:
        warnings.append(
            PlanWarning(
                code="speedup_accuracy",
                message=(
                    f"Speeding audio up {f:g}x may reduce transcription accuracy; "
                    "subtitle timestamps will be rescaled to the original duration."
                ),
            )
        )

    if audio_streams > 1:
        warnings.append(
            PlanWarning(
                code="multi_track_first_only",
                message=(
                    f"The file has {audio_streams} audio tracks; only the first one "
                    "will be transcribed."
                ),
            )
        )
    if video_streams > 0:
        warnings.append(
            PlanWarning(
                code="video_stripped",
                message="Video tracks will be removed during preprocessing.",
            )
        )

    return Plan(
        mode=mode,
        speedup_factor=f,
        processed_duration_s=processed,
        processed_bytes_est=processed_bytes_est,
        target_kbps=target_kbps,
        chunk_count=chunk_count,
        chunk_duration_s=chunk_duration_s,
        estimated_billed_seconds=estimated_billed,
        suggestions={"ash": suggested_ash, "asd": suggested_asd, "size": suggested_size},
        warnings=tuple(warnings),
    )

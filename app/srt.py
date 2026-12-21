"""Pure helpers for transcript formatting: plain text, SRT, timestamp rescaling.

A segment's ``start``/``end`` are always expressed in the *original* media
timeline once passed through ``merge_chunks``. Chunk offsets are measured in
"processed" (possibly sped-up) seconds; the rescale happens exactly once here:
``original_ts = (chunk_offset + segment_ts) * speed_factor``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TimedChunk:
    """Transcript of one uploaded chunk; ``offset`` is in processed seconds."""

    offset: float
    segments: tuple[Segment, ...]


def format_timestamp(seconds: float) -> str:
    """Format seconds as an SRT timestamp ``HH:MM:SS,mmm``."""
    if seconds <= 0 or seconds != seconds:  # also catches NaN
        total_ms = 0
    else:
        total_ms = int(round(seconds * 1000))
    hours, remainder = divmod(total_ms, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _clean_text(text: str) -> str:
    lines = [line.strip() for line in (text or "").replace("\r\n", "\n").split("\n")]
    return "\n".join(line for line in lines if line)


def build_srt(segments: Iterable[Segment]) -> str:
    """Build an SRT document from segments (already in the original timeline)."""
    blocks: list[str] = []
    index = 0
    for seg in segments:
        text = _clean_text(seg.text)
        if not text:
            continue
        start = max(0.0, seg.start)
        end = max(start, seg.end)
        index += 1
        blocks.append(
            f"{index}\n{format_timestamp(start)} --> {format_timestamp(end)}\n{text}\n"
        )
    return "\n".join(blocks)


def segments_to_text(segments: Iterable[Segment]) -> str:
    """Join segment texts into a single plain-text transcript line/paragraph."""
    parts = [seg.text.strip() for seg in segments if seg.text and seg.text.strip()]
    return " ".join(parts)


def rescale_segment(seg: Segment, offset: float, speed_factor: float) -> Segment:
    """Map a segment from processed/chunk time back to the original timeline."""
    start = (offset + seg.start) * speed_factor
    end = (offset + seg.end) * speed_factor
    return Segment(start=max(0.0, start), end=max(start, end), text=seg.text)


def merge_chunks(chunks: Sequence[TimedChunk], speed_factor: float = 1.0) -> list[Segment]:
    """Flatten chunk transcripts, applying chunk offsets and the speed rescale."""
    merged: list[Segment] = []
    for chunk in chunks:
        for seg in chunk.segments:
            merged.append(rescale_segment(seg, chunk.offset, speed_factor))
    merged.sort(key=lambda s: s.start)
    return merged

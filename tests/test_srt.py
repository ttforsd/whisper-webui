import pytest

from app.srt import (
    Segment,
    TimedChunk,
    build_srt,
    format_timestamp,
    merge_chunks,
    rescale_segment,
    segments_to_text,
)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "00:00:00,000"),
        (1.5, "00:00:01,500"),
        (59.9996, "00:01:00,000"),
        (3661.5, "01:01:01,500"),
        (360000.0, "100:00:00,000"),
        (-5, "00:00:00,000"),
        (float("nan"), "00:00:00,000"),
        (0.0004, "00:00:00,000"),
        (0.0006, "00:00:00,001"),
    ],
)
def test_format_timestamp(seconds, expected):
    assert format_timestamp(seconds) == expected


def test_build_srt_basic():
    segments = [
        Segment(0.0, 2.5, " Hello world "),
        Segment(2.5, 4.0, "Second line"),
    ]
    srt = build_srt(segments)
    assert srt == (
        "1\n"
        "00:00:00,000 --> 00:00:02,500\n"
        "Hello world\n"
        "\n"
        "2\n"
        "00:00:02,500 --> 00:00:04,000\n"
        "Second line\n"
    )


def test_build_srt_skips_empty_clamps_bad_ranges():
    segments = [
        Segment(0, 1, "   "),
        Segment(5, 2, "Reversed end"),
        Segment(6, 7, ""),
        Segment(8, 9, "Kept"),
    ]
    srt = build_srt(segments)
    assert "Reversed end" in srt
    assert "00:00:05,000 --> 00:00:05,000" in srt
    assert srt.count("-->") == 2
    assert srt.lstrip().startswith("1\n")


def test_build_srt_empty():
    assert build_srt([]) == ""


def test_segments_to_text():
    segs = [Segment(0, 1, " one "), Segment(1, 2, ""), Segment(2, 3, "two\nlines")]
    assert segments_to_text(segs) == "one two\nlines"


def test_rescale_segment():
    seg = Segment(1.0, 2.0, "x")
    out = rescale_segment(seg, offset=10.0, speed_factor=2.0)
    assert out.start == pytest.approx(22.0)
    assert out.end == pytest.approx(24.0)


def test_merge_chunks_offsets_and_speed():
    chunks = [
        TimedChunk(offset=0.0, segments=(Segment(0.0, 10.0, "first"),)),
        TimedChunk(offset=10.0, segments=(Segment(0.0, 5.0, "second"), Segment(5.0, 9.0, "third"))),
        TimedChunk(offset=19.0, segments=(Segment(1.0, 2.0, "fourth"),)),
    ]
    merged = merge_chunks(chunks, speed_factor=2.0)
    assert [s.text for s in merged] == ["first", "second", "third", "fourth"]
    assert merged[0].start == pytest.approx(0.0)
    assert merged[0].end == pytest.approx(20.0)
    assert merged[1].start == pytest.approx((10.0 + 0.0) * 2.0)
    assert merged[2].start == pytest.approx((10.0 + 5.0) * 2.0)
    assert merged[3].start == pytest.approx((19.0 + 1.0) * 2.0)
    starts = [s.start for s in merged]
    assert starts == sorted(starts)


def test_merge_chunks_default_speed_is_identity():
    chunks = [TimedChunk(offset=30.0, segments=(Segment(1.0, 2.0, "a"),))]
    merged = merge_chunks(chunks)
    assert merged[0].start == pytest.approx(31.0)
    assert merged[0].end == pytest.approx(32.0)

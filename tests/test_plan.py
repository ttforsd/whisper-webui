import pytest

from app.config import Limits
from app.plan import atempo_chain, format_bytes, format_duration, make_plan

MB = 1024 * 1024


def codes(plan):
    return [w.code for w in plan.warnings]


@pytest.fixture
def limits():
    return Limits()


@pytest.mark.parametrize(
    ("factor", "expected"),
    [
        (1.0, []),
        (1.0000005, []),
        (1.5, ["atempo=1.500000"]),
        (2.0, ["atempo=2.000000"]),
        (2.5, ["atempo=2.0", "atempo=1.250000"]),
        (3.0, ["atempo=2.0", "atempo=1.500000"]),
        (4.0, ["atempo=2.0", "atempo=2.000000"]),
    ],
)
def test_atempo_chain(factor, expected):
    assert atempo_chain(factor) == expected


def test_single_file_picks_bitrate_from_ladder(limits):
    plan = make_plan(3600, 500 * MB, limits=limits)
    assert plan.mode == "single"
    assert plan.target_kbps == 48
    assert plan.chunk_count == 1
    assert plan.processed_bytes_est == 3600 * 48000 // 8
    assert plan.estimated_billed_seconds == pytest.approx(3600)
    # 3600 s exceeds the 1800 s hourly allowance.
    assert "exceeds_ash" in codes(plan)
    assert plan.suggestions["ash"] == pytest.approx(2.1)


def test_short_file_uses_top_rung(limits):
    plan = make_plan(10, 1 * MB, limits=limits)
    assert plan.mode == "single"
    assert plan.target_kbps == 128
    assert plan.estimated_billed_seconds == pytest.approx(10)
    assert plan.warnings == ()
    assert plan.suggestions == {"ash": 1.0, "asd": 1.0, "size": 1.0}


def test_single_file_at_lowest_rung(limits):
    # ~2h47m: only 16 kbps fits in one file.
    plan = make_plan(10000, 100 * MB, limits=limits)
    assert plan.mode == "single"
    assert plan.target_kbps == 16
    assert "chunking_required" not in codes(plan)
    assert "exceeds_ash" in codes(plan)
    assert "exceeds_asd" in codes(plan)
    w_ash = next(w for w in plan.warnings if w.code == "exceeds_ash")
    assert "maximum 4x" in w_ash.message


def test_chunked_when_lowest_bitrate_does_not_fit(limits):
    # 4 h: > 3.53 h threshold where even 16 kbps exceeds the 25 MB budget.
    plan = make_plan(14400, 4000 * MB, limits=limits)
    assert plan.mode == "chunked"
    assert plan.target_kbps == 128
    assert plan.chunk_count == 10
    assert plan.chunk_duration_s == pytest.approx(1440.0)
    assert plan.processed_bytes_est == 14400 * 128000 // 8
    assert plan.estimated_billed_seconds == pytest.approx(14400)
    assert "chunking_required" in codes(plan)
    assert plan.suggestions["size"] == pytest.approx(2.3)


def test_chunked_respects_max_chunks(limits):
    plan = make_plan(14400, 4000 * MB, limits=limits, max_chunks=2)
    assert plan.mode == "chunked"
    assert plan.target_kbps == 24
    assert plan.chunk_count == 2
    assert plan.chunk_duration_s == pytest.approx(7200.0)


def test_too_many_chunks_warns(limits):
    plan = make_plan(14400, 4000 * MB, limits=limits, max_chunks=1)
    assert plan.mode == "chunked"
    assert plan.target_kbps == 16
    assert plan.chunk_count == 2
    assert "too_many_chunks" in codes(plan)


def test_speedup_changes_processed_duration(limits):
    plan = make_plan(3600, 500 * MB, limits=limits, speedup_factor=2.0)
    assert plan.processed_duration_s == pytest.approx(1800.0)
    assert plan.target_kbps == 96
    assert plan.processed_bytes_est == 1800 * 96000 // 8
    assert "speedup_accuracy" in codes(plan)
    # Processed duration equals the hourly allowance, so no warning.
    assert "exceeds_ash" not in codes(plan)
    assert plan.estimated_billed_seconds == pytest.approx(1800)


def test_speedup_can_avoid_chunking(limits):
    plan = make_plan(14400, 4000 * MB, limits=limits, speedup_factor=2.4)
    assert plan.mode == "single"
    assert plan.chunk_count == 1
    assert plan.target_kbps == 32
    assert "speedup_accuracy" in codes(plan)


def test_minimum_billed_seconds_for_short_chunks(limits):
    plan = make_plan(20, 1 * MB, limits=limits)
    assert plan.estimated_billed_seconds == pytest.approx(20)
    # Artificially small limit forces tiny chunks -> billed floor kicks in.
    tiny = Limits(max_upload_bytes=20_000)
    plan2 = make_plan(20, 1 * MB, limits=tiny)
    assert plan2.mode == "chunked"
    assert plan2.estimated_billed_seconds == pytest.approx(plan2.chunk_count * 10.0)


def test_stream_warnings(limits):
    plan = make_plan(30, 1 * MB, limits=limits, audio_streams=2, video_streams=1)
    assert "multi_track_first_only" in codes(plan)
    assert "video_stripped" in codes(plan)


def test_limits_override_changes_selection():
    small = Limits(max_upload_bytes=1_000_000)
    plan = make_plan(100, 1_000_000, limits=small)
    # budget = 970000 -> max_kbps = floor(970000*8/100000) = 77 -> 64 kbps
    assert plan.mode == "single"
    assert plan.target_kbps == 64


def test_invalid_duration(limits):
    with pytest.raises(ValueError):
        make_plan(0, 1000, limits=limits)
    with pytest.raises(ValueError):
        make_plan(-5, 1000, limits=limits)


def test_plan_to_dict_shape(limits):
    plan = make_plan(3600, 500 * MB, limits=limits)
    d = plan.to_dict()
    assert d["mode"] == "single"
    assert isinstance(d["warnings"], list)
    assert {"code", "message"} <= set(d["warnings"][0])
    assert set(d["suggestions"]) == {"ash", "asd", "size"}


def test_format_helpers():
    assert format_duration(45) == "45s"
    assert format_duration(90) == "1m 30s"
    assert format_duration(3600) == "1h"
    assert format_duration(5400) == "1h 30m"
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"
    assert format_bytes(25 * MB) == "25.0 MB"

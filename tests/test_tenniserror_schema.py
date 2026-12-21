"""Unit tests for TennisError pure-Python schemas, coordinate mappings, and ingest."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from courtside.chart_ingest import (
    load_manifest,
    load_manifest_csv,
    load_manifest_json,
    validate_manifest_integrity,
)
from courtside.tenniserror_map import (
    SINGLES_CENTER_X_M,
    map_legacy_court_zone,
    map_legacy_outcome,
    map_legacy_received,
    map_legacy_runway,
    map_legacy_strike_zone,
    parse_court_zone_alias,
    parse_runway_alias,
    parse_strike_zone_alias,
    resolve_wing,
    tenniserror_court_zone,
    tenniserror_runway,
    tenniserror_strike_zone,
)
from courtside.tenniserror_schema import (
    ACCEPTANCE_GATE_MATCH_ID,
    ALLOW_CLIP_DOWNLOAD_DEFAULT,
    CLIP_FLAG_REASONS,
    CLIP_FLIGHT_FALLBACK_S,
    CLIP_LONG_WIDE_FLIGHT_S,
    CLIP_MAX_WINDOW_S,
    CLIP_NET_FLIGHT_S,
    CLIP_POST_RESULT_S,
    CLIP_PRE_SHOT_S,
    ENABLE_GPU_TRACKING,
    ENABLE_VLM,
    SCHEMA_VERSION,
    ChartedErrorInput,
    ChartedMatchManifest,
    ClipQARecord,
    ClipTimingConfig,
    MeasuredValue,
    TennisError7Tap,
    TennisErrorConfig,
    TennisErrorServeRow,
    TrackedPlayerProfile,
    make_measured,
)


def _sample_player(**overrides) -> TrackedPlayerProfile:
    data = {
        "player_id": "p1",
        "display_name": "Tracked Player",
        "shirt_color": "white",
        "handedness": "left",
        "opponent_shirt_color": "black",
        "opponent_handedness": "right",
    }
    data.update(overrides)
    return TrackedPlayerProfile(**data)


def _sample_taps(**overrides) -> TennisError7Tap:
    data = {
        "ball_received": make_measured("normal", source="manual_chart"),
        "court_zone": make_measured(3, source="manual_chart"),
        "runway": make_measured("B", source="manual_chart"),
        "runway_side": make_measured("left", source="manual_chart"),
        "wing": make_measured("FH", source="manual_chart"),
        "strike_zone": make_measured(3, source="manual_chart"),
        "return_of_serve": make_measured(False, source="manual_chart"),
        "result": make_measured("wide", source="manual_chart"),
    }
    data.update(overrides)
    return TennisError7Tap(**data)


# ---------------------------------------------------------------------------
# Lightweight import guardrail
# ---------------------------------------------------------------------------


def test_schema_module_has_no_heavy_cv_imports() -> None:
    code = (
        "import sys; "
        "import courtside.tenniserror_schema; "
        "bad = [m for m in ('cv2', 'torch', 'ultralytics', 'numpy') if m in sys.modules]; "
        "assert not bad, f'forbidden imports loaded: {bad}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


# ---------------------------------------------------------------------------
# MeasuredValue & make_measured invariants
# ---------------------------------------------------------------------------


def test_measured_value_invariants_and_extra_forbid() -> None:
    mv = MeasuredValue[str](value=None, source="gpu_cv", reason="occluded")
    assert mv.uncertain is True
    assert mv.display_value() == "Uncertain"

    with pytest.raises(ValidationError):
        MeasuredValue[str](value=None, uncertain=False, source="gpu_cv")

    with pytest.raises(ValidationError):
        MeasuredValue[str](value="FH", uncertain=False, source="gpu_cv", extra_field=1)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        MeasuredValue[str](value="FH", uncertain=False, confidence=1.2, source="gpu_cv")

    with pytest.raises(ValidationError):
        MeasuredValue[str](value="FH", uncertain=False, confidence=-0.1, source="gpu_cv")


def test_make_measured_confidence_gating() -> None:
    ok = make_measured(
        "FH",
        source="gpu_cv",
        confidence=0.82,
        min_confidence=0.6,
        evidence_frame_idx=42,
    )
    assert ok.value == "FH"
    assert ok.uncertain is False
    assert ok.evidence_frame_idx == 42
    assert ok.display_value() == "FH"

    low = make_measured(
        "FH",
        source="gpu_cv",
        confidence=0.45,
        min_confidence=0.6,
        evidence_frame_idx=42,
    )
    assert low.value is None
    assert low.uncertain is True
    assert low.reason == "below_confidence_threshold"
    assert low.display_value() == "Uncertain"

    missing_conf = make_measured(
        3,
        source="gpu_cv",
        confidence=None,
        min_confidence=0.5,
    )
    assert missing_conf.value is None
    assert missing_conf.uncertain is True

    none_val = make_measured(None, source="manual_chart")
    assert none_val.value is None
    assert none_val.uncertain is True
    assert none_val.reason == "missing_value"


def test_measured_value_bool_display() -> None:
    assert make_measured(True, source="manual_chart").display_value() == "Yes"
    assert make_measured(False, source="manual_chart").display_value() == "No"


# ---------------------------------------------------------------------------
# 7-tap error schema & derived error_class
# ---------------------------------------------------------------------------


def test_tenniserror_7tap_error_class_derivation() -> None:
    easy = _sample_taps(ball_received=make_measured("easy", source="manual_chart"))
    normal = _sample_taps(ball_received=make_measured("normal", source="manual_chart"))
    difficult = _sample_taps(ball_received=make_measured("difficult", source="manual_chart"))
    uncertain = _sample_taps(ball_received=make_measured(None, source="manual_chart"))

    assert easy.error_class == "unforced"
    assert normal.error_class == "unforced"
    assert difficult.error_class == "forced"
    assert uncertain.error_class is None


def test_tenniserror_7tap_rejects_out_of_range_values() -> None:
    with pytest.raises(ValidationError):
        _sample_taps(court_zone=make_measured(6, source="manual_chart"))
    with pytest.raises(ValidationError):
        _sample_taps(strike_zone=make_measured(0, source="manual_chart"))
    with pytest.raises(ValidationError):
        _sample_taps(runway=make_measured("D", source="manual_chart"))
    with pytest.raises(ValidationError):
        _sample_taps(wing=make_measured("OH", source="manual_chart"))
    with pytest.raises(ValidationError):
        _sample_taps(result=make_measured("in_play", source="manual_chart"))


# ---------------------------------------------------------------------------
# Serve schema invariants
# ---------------------------------------------------------------------------


def test_serve_row_double_fault_invariant() -> None:
    first_fault = TennisErrorServeRow(
        serve_id="s1",
        point_index=1,
        player_id="p1",
        t_s=10.0,
        serve_number=1,
        court=make_measured("deuce", source="manual_chart"),
        missed=make_measured(True, source="manual_chart"),
        intended_direction=make_measured("T", source="manual_chart"),
        double_fault=False,
        source="manual_chart",
    )
    assert first_fault.double_fault is False

    df = TennisErrorServeRow(
        serve_id="s2",
        point_index=1,
        player_id="p1",
        t_s=22.0,
        serve_number=2,
        court=make_measured("deuce", source="manual_chart"),
        missed=make_measured(True, source="manual_chart"),
        intended_direction=make_measured("body", source="manual_chart"),
        double_fault=True,
        first_serve_fault_ref="s1",
        source="manual_chart",
    )
    assert df.double_fault is True
    assert df.first_serve_fault_ref == "s1"

    # 1st serve can NEVER be a double fault
    with pytest.raises(ValidationError):
        TennisErrorServeRow(
            serve_id="s_bad1",
            player_id="p1",
            t_s=10.0,
            serve_number=1,
            court=make_measured("ad", source="manual_chart"),
            missed=make_measured(True, source="manual_chart"),
            double_fault=True,
            source="manual_chart",
        )

    # 2nd serve that went IN cannot be a double fault
    with pytest.raises(ValidationError):
        TennisErrorServeRow(
            serve_id="s_bad2",
            player_id="p1",
            t_s=22.0,
            serve_number=2,
            court=make_measured("ad", source="manual_chart"),
            missed=make_measured(False, source="manual_chart"),
            double_fault=True,
            source="manual_chart",
        )

    # 2nd serve with uncertain missed cannot be a double fault
    with pytest.raises(ValidationError):
        TennisErrorServeRow(
            serve_id="s_bad3",
            player_id="p1",
            t_s=22.0,
            serve_number=2,
            court=make_measured("ad", source="manual_chart"),
            missed=make_measured(None, source="manual_chart"),
            double_fault=True,
            source="manual_chart",
        )


# ---------------------------------------------------------------------------
# Clip QA record & structural anti-substitution invariant
# ---------------------------------------------------------------------------


def test_clip_qa_record_and_flag_reasons() -> None:
    assert len(CLIP_FLAG_REASONS) == 14
    expected_reasons = {
        "timestamp_missing",
        "timestamp_out_of_range",
        "source_video_missing",
        "ffmpeg_cut_failed",
        "thumbnail_extraction_failed",
        "wrong_player",
        "wrong_wing",
        "wrong_shot_type",
        "contact_not_visible",
        "result_not_visible",
        "ball_occluded_at_result",
        "multiple_errors_ambiguous",
        "chart_video_mismatch",
        "other",
    }
    assert set(CLIP_FLAG_REASONS) == expected_reasons

    qa = ClipQARecord(status="flagged", reasons=["wrong_player", "result_not_visible"])
    assert qa.substituted is False

    with pytest.raises(ValidationError):
        ClipQARecord(status="attached", substituted=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Config flags & timing defaults (Section 9 / Plan §8)
# ---------------------------------------------------------------------------


def test_config_defaults_and_timing() -> None:
    assert SCHEMA_VERSION == "tenniserror.v1"
    assert ALLOW_CLIP_DOWNLOAD_DEFAULT is False
    assert ENABLE_GPU_TRACKING is False
    assert ENABLE_VLM is True
    assert CLIP_PRE_SHOT_S == 2.0
    assert CLIP_POST_RESULT_S == 1.5
    assert CLIP_FLIGHT_FALLBACK_S == 1.8
    assert CLIP_MAX_WINDOW_S == 20.0
    assert CLIP_NET_FLIGHT_S == 0.9
    assert CLIP_LONG_WIDE_FLIGHT_S == 2.0
    assert ACCEPTANCE_GATE_MATCH_ID is None

    timing = ClipTimingConfig()
    assert timing.flight_for_result("net") == 0.9
    assert timing.flight_for_result("long") == 2.0
    assert timing.flight_for_result("wide") == 2.0
    assert timing.flight_for_result(None) == 1.8

    with pytest.raises(ValidationError):
        timing.pre_shot_s = 3.0  # type: ignore[misc]

    cfg = TennisErrorConfig(acceptance_gate_match_id="match_40")
    assert cfg.allow_clip_download_default is False
    assert cfg.enable_gpu_tracking is False
    assert cfg.enable_vlm is True
    assert cfg.acceptance_gate_match_id == "match_40"


def test_manifest_expected_error_count_immutable() -> None:
    manifest = ChartedMatchManifest(
        match_id="m1",
        video_filename="match.mp4",
        tracked_player=_sample_player(),
        expected_error_count=1,
        errors=[
            ChartedErrorInput(
                error_id="e1",
                player_id="p1",
                t_contact_s=12.5,
                taps=_sample_taps(),
            )
        ],
    )
    assert manifest.schema_version == "tenniserror.v1"
    with pytest.raises(ValidationError):
        manifest.expected_error_count = 99  # type: ignore[misc]


# ---------------------------------------------------------------------------
# TennisError mapping tests
# ---------------------------------------------------------------------------


def test_tenniserror_court_zone_all_bands() -> None:
    assert tenniserror_court_zone(1.5) == 1
    assert tenniserror_court_zone(2.5) == 1
    assert tenniserror_court_zone(5.0) == 2
    assert tenniserror_court_zone(9.5) == 2
    assert tenniserror_court_zone(10.5) == 3
    assert tenniserror_court_zone(11.885, depth_behind_baseline_m=0.0) == 3
    assert tenniserror_court_zone(12.1, depth_behind_baseline_m=0.3) == 3
    assert tenniserror_court_zone(12.5, depth_behind_baseline_m=0.6) == 4
    assert tenniserror_court_zone(13.7, depth_behind_baseline_m=1.83) == 4
    assert tenniserror_court_zone(14.5, depth_behind_baseline_m=2.5) == 5


def test_tenniserror_runway_and_displacement_refinement() -> None:
    assert tenniserror_runway(SINGLES_CENTER_X_M) == ("A", "center")
    assert tenniserror_runway(SINGLES_CENTER_X_M - 1.0) == ("A", "center")
    assert tenniserror_runway(SINGLES_CENTER_X_M - 2.5) == ("B", "left")
    assert tenniserror_runway(SINGLES_CENTER_X_M + 2.5) == ("B", "right")
    assert tenniserror_runway(0.8) == ("C", "left")
    assert tenniserror_runway(10.2) == ("C", "right")

    # Displacement refinement upgrades B -> C when player moved far laterally
    assert tenniserror_runway(SINGLES_CENTER_X_M + 2.5, lateral_displacement_m=3.0) == ("C", "right")
    assert tenniserror_runway(SINGLES_CENTER_X_M - 2.5, lateral_displacement_m=1.0) == ("B", "left")


def test_tenniserror_strike_zone_and_no_wrist_proxy() -> None:
    lines = {"shoulder": 100.0, "hip": 200.0, "knee": 280.0, "ankle": 350.0}
    assert tenniserror_strike_zone(70.0, lines, confidence=0.9) == 1
    assert tenniserror_strike_zone(100.0, lines, confidence=0.9) == 2
    assert tenniserror_strike_zone(185.0, lines, confidence=0.9) == 3
    assert tenniserror_strike_zone(280.0, lines, confidence=0.9) == 4
    assert tenniserror_strike_zone(345.0, lines, confidence=0.9) == 5
    assert tenniserror_strike_zone(370.0, lines, confidence=0.9) == 5

    # Without explicit ankle line, estimation still works cleanly
    no_ankle = {"shoulder": 100.0, "hip": 200.0, "knee": 280.0}
    assert tenniserror_strike_zone(180.0, no_ankle) == 3
    assert tenniserror_strike_zone(360.0, no_ankle) == 5

    # NEVER emit wrist_proxy as a measured strike zone
    assert tenniserror_strike_zone(180.0, lines, is_wrist_proxy=True, confidence=0.99) is None

    # Low confidence or invalid inputs -> None
    assert tenniserror_strike_zone(180.0, lines, confidence=0.3, min_confidence=0.5) is None
    assert tenniserror_strike_zone(None, lines) is None
    assert tenniserror_strike_zone(180.0, None) is None
    assert tenniserror_strike_zone(180.0, {"shoulder": 200.0, "hip": 100.0, "knee": 280.0}) is None


def test_resolve_wing_by_handedness() -> None:
    assert resolve_wing("right", "right") == "FH"
    assert resolve_wing("left", "right") == "BH"
    assert resolve_wing("left", "left") == "FH"
    assert resolve_wing("right", "left") == "BH"
    assert resolve_wing("center", "right") is None
    assert resolve_wing(None, "left") is None
    assert resolve_wing("left", None) is None


def test_legacy_mapping_helpers() -> None:
    assert map_legacy_court_zone(1) == 1
    assert map_legacy_court_zone(2) == 2
    assert map_legacy_court_zone(3) == 2
    assert map_legacy_court_zone(4) == 3
    assert map_legacy_court_zone(5) == 4
    assert map_legacy_court_zone(5, strict_ambiguous=True) is None
    assert map_legacy_court_zone(4, dist_from_net_m=14.0, depth_behind_baseline_m=2.1) == 5
    assert map_legacy_court_zone("no-man's land") == 2

    assert map_legacy_runway("C-L") == ("C", "left")
    assert map_legacy_runway("B-L") == ("B", "left")
    assert map_legacy_runway("A") == ("A", "center")
    assert map_legacy_runway("B-R") == ("B", "right")
    assert map_legacy_runway("C-R") == ("C", "right")
    assert map_legacy_runway("wide_right") == ("C", "right")

    assert map_legacy_strike_zone("above_head") == 1
    assert map_legacy_strike_zone("shoulder_to_head") == 1
    assert map_legacy_strike_zone("chest_to_shoulder") == 2
    assert map_legacy_strike_zone("hip_to_chest") == 3
    assert map_legacy_strike_zone("knee_to_hip") == 4
    assert map_legacy_strike_zone("below_knee") == 5
    assert map_legacy_strike_zone("hip_to_chest", method="wrist_proxy") is None

    assert map_legacy_outcome("out_wide") == "wide"
    assert map_legacy_outcome("out_long") == "long"
    assert map_legacy_outcome("net") == "net"
    assert map_legacy_outcome("in_play") is None
    assert map_legacy_received("difficult") == "difficult"
    assert map_legacy_received("unknown") is None

    assert parse_court_zone_alias("4") == 4
    assert parse_court_zone_alias("deep") == 5
    assert parse_strike_zone_alias("knee_to_hip") == 4
    assert parse_strike_zone_alias(2, method="wrist_proxy") is None
    assert parse_runway_alias("b") == ("B", "center")
    assert parse_runway_alias("C-L") == ("C", "left")


# ---------------------------------------------------------------------------
# chart_ingest tests
# ---------------------------------------------------------------------------


def test_load_manifest_json_and_dispatch(tmp_path: Path) -> None:
    manifest = ChartedMatchManifest(
        match_id="m_json",
        video_filename="match.mp4",
        tracked_player=_sample_player(),
        expected_error_count=2,
        errors=[
            ChartedErrorInput(
                error_id="err_1",
                point_index=1,
                player_id="p1",
                t_contact_s=12.0,
                t_result_s=13.2,
                taps=_sample_taps(),
            ),
            ChartedErrorInput(
                error_id="err_2",
                point_index=2,
                player_id="p1",
                t_contact_s=28.5,
                taps=_sample_taps(
                    ball_received=make_measured(None, source="manual_chart", reason="not_charted")
                ),
            ),
        ],
    )
    p = tmp_path / "manifest.json"
    p.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    loaded = load_manifest_json(p, strict=True)
    assert loaded.expected_error_count == 2
    assert [e.error_id for e in loaded.errors] == ["err_1", "err_2"]
    assert loaded.errors[1].taps.error_class is None

    dispatched = load_manifest(p, strict=True)
    assert dispatched == loaded


def test_load_manifest_csv_preserves_rows_and_blanks(tmp_path: Path) -> None:
    csv_path = tmp_path / "chart.csv"
    csv_path.write_text(
        "error_id,t_contact_s,ball_received,court_zone,runway,wing,strike_zone,return_of_serve,result\n"
        "e1,10.5,normal,3,C-L,forehand,3,no,out_wide\n"
        "e2,,uncertain,,B,BH,,yes,net\n"
        "e1,bad_ts,difficult,5,A,backhand,below_knee,false,long\n",
        encoding="utf-8",
    )

    manifest = load_manifest_csv(
        csv_path,
        match_id="m_csv",
        video_filename="match.mp4",
        tracked_player=_sample_player(),
        expected_error_count=4,  # intentional mismatch preserved immutably!
    )
    # ZERO dropping / merging / deduplicating
    assert len(manifest.errors) == 3
    assert manifest.expected_error_count == 4
    assert [e.error_id for e in manifest.errors] == ["e1", "e2", "e1"]
    assert "parse_warnings" in manifest.metadata

    e1, e2, e3 = manifest.errors
    assert e1.taps.runway.value == "C"
    assert e1.taps.runway_side is not None and e1.taps.runway_side.value == "left"
    assert e1.taps.wing.value == "FH"
    assert e1.taps.return_of_serve.value is False
    assert e1.taps.result.value == "wide"

    assert e2.t_contact_s is None
    assert e2.taps.ball_received.value is None and e2.taps.ball_received.uncertain is True
    assert e2.taps.court_zone.value is None and e2.taps.court_zone.uncertain is True
    assert e2.taps.strike_zone.value is None and e2.taps.strike_zone.uncertain is True
    assert e2.taps.return_of_serve.value is True

    assert e3.t_contact_s is None
    assert e3.taps.ball_received.value == "difficult"
    assert e3.taps.error_class == "forced"
    assert e3.taps.strike_zone.value == 5

    issues = validate_manifest_integrity(manifest)
    assert any("error_count_mismatch" in i for i in issues)
    assert any("duplicate_error_id" in i for i in issues)
    assert sum("timestamp_missing" in i for i in issues) == 2

    with pytest.raises(ValueError):
        load_manifest(
            csv_path,
            match_id="m_csv",
            video_filename="match.mp4",
            tracked_player=_sample_player(),
            expected_error_count=4,
            strict=True,
        )


def test_load_manifest_dispatch_errors(tmp_path: Path) -> None:
    bad = tmp_path / "chart.yaml"
    bad.write_text("foo: bar\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported manifest"):
        load_manifest(bad)

    csv_path = tmp_path / "chart.csv"
    csv_path.write_text("error_id,t_contact_s\ne1,1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="requires match_id"):
        load_manifest(csv_path)


def test_validate_manifest_integrity_timestamps_and_serves() -> None:
    manifest = ChartedMatchManifest(
        match_id="m_val",
        video_filename="match.mp4",
        tracked_player=_sample_player(),
        expected_error_count=3,
        errors=[
            ChartedErrorInput(
                error_id="ok",
                player_id="p1",
                t_contact_s=5.0,
                t_result_s=4.0,  # inverted!
                rally_start_s=6.0,
                rally_end_s=3.0,  # inverted!
                taps=_sample_taps(),
            ),
            ChartedErrorInput(
                error_id="neg",
                player_id="p1",
                t_contact_s=-2.0,
                taps=_sample_taps(),
            ),
            ChartedErrorInput(
                error_id="late",
                player_id="p1",
                t_contact_s=120.0,
                taps=_sample_taps(),
            ),
        ],
        serves=[
            TennisErrorServeRow(
                serve_id="s1",
                player_id="p1",
                t_s=-1.0,
                serve_number=1,
                court=make_measured("deuce", source="manual_chart"),
                missed=make_measured(True, source="manual_chart"),
                source="manual_chart",
            ),
            TennisErrorServeRow(
                serve_id="s1",
                player_id="p1",
                t_s=90.0,
                serve_number=2,
                court=make_measured("deuce", source="manual_chart"),
                missed=make_measured(False, source="manual_chart"),
                source="manual_chart",
            ),
        ],
    )
    issues = validate_manifest_integrity(manifest, video_duration_s=60.0)
    assert any("invalid_result_time" in i for i in issues)
    assert any("invalid_rally_window" in i for i in issues)
    assert any("timestamp_negative: error 'neg'" in i for i in issues)
    assert any("timestamp_out_of_range: error 'late'" in i for i in issues)
    assert any("duplicate_serve_id: 's1'" in i for i in issues)
    assert any("timestamp_negative: serve 's1'" in i for i in issues)
    assert any("timestamp_out_of_range: serve 's1'" in i for i in issues)
    assert len(manifest.errors) == 3  # nothing dropped or mutated


# ---------------------------------------------------------------------------
# TEM Singles Player Identification (Dec 21, 2026 spec)
# ---------------------------------------------------------------------------


def test_tem_11_color_palette_and_headwear_validation():
    from courtside.tenniserror_schema import (
        CLOTHING_COLORS,
        HEADWEAR_CHOICES,
        NO_HAT,
        OpponentIdentity,
        SinglesPlayerIdentification,
        normalize_clothing_color,
        normalize_headwear,
    )

    assert len(CLOTHING_COLORS) == 11
    assert set(CLOTHING_COLORS) == {
        "white", "black", "grey", "navy", "blue", "red",
        "pink", "green", "yellow", "orange", "purple",
    }
    assert NO_HAT == "no hat"
    assert len(HEADWEAR_CHOICES) == 12

    for col in CLOTHING_COLORS:
        assert normalize_clothing_color(col) == col
        assert normalize_headwear(col) == col
    assert normalize_clothing_color("gray") == "grey"
    assert normalize_clothing_color("  NAVY ") == "navy"
    assert normalize_headwear("No Hat") == "no hat"
    assert normalize_headwear("no_hat") == "no hat"
    assert normalize_headwear("gray") == "grey"

    for bad in ("teal", "neon", "beige", "", "unknown"):
        with pytest.raises(ValueError):
            normalize_clothing_color(bad)
        with pytest.raises(ValueError):
            normalize_headwear(bad)

    # Full valid intake (nested opponent)
    pid = SinglesPlayerIdentification(
        player_name="Maddie",
        handedness="left",
        shirt="white",
        shorts="navy",
        headwear="no hat",
        match_date="2026-12-21",
        opponent=OpponentIdentity(shirt="red", headwear="white", name="Elena"),
    )
    assert pid.player_name == "Maddie"
    assert pid.handedness == "left"
    assert pid.opponent.name == "Elena"

    # Optional match_date and opponent.name may be omitted
    pid_min = SinglesPlayerIdentification(
        player_name="Maddie",
        handedness="right",
        shirt="gray",
        shorts="black",
        headwear="green",
        opponent={"shirt": "pink", "headwear": "no hat"},
    )
    assert pid_min.shirt == "grey"
    assert pid_min.match_date is None
    assert pid_min.opponent.name is None

    # Flat opponent aliases also parse cleanly
    pid_flat = SinglesPlayerIdentification.model_validate({
        "player_name": "Maddie",
        "handedness": "left",
        "shirt_color": "blue",
        "shorts_color": "white",
        "headwear": "yellow",
        "opponent_shirt": "orange",
        "opponent_headwear": "purple",
    })
    assert pid_flat.opponent.shirt == "orange"
    assert pid_flat.opponent.headwear == "purple"


def test_singles_player_id_hard_gate_rejects_missing_or_defaulted_fields():
    from courtside.tenniserror_schema import (
        PlayerIdentificationError,
        TrackedPlayerProfile,
        validate_singles_player_identification,
    )

    # None -> all 7 required fields reported missing
    with pytest.raises(PlayerIdentificationError) as exc_all:
        validate_singles_player_identification(None)
    assert exc_all.value.code == "incomplete_player_identification"
    assert exc_all.value.missing_fields == [
        "player_name",
        "handedness",
        "shirt",
        "shorts",
        "headwear",
        "opponent.shirt",
        "opponent.headwear",
    ]

    # Handedness is NEVER pre-selected / defaulted
    with pytest.raises(PlayerIdentificationError) as exc_hand:
        validate_singles_player_identification({
            "player_name": "Maddie",
            "shirt": "white",
            "shorts": "navy",
            "headwear": "no hat",
            "opponent": {"shirt": "black", "headwear": "no hat"},
        })
    assert exc_hand.value.missing_fields == ["handedness"]

    # Legacy TrackedPlayerProfile missing TEM fields fails the hard gate
    legacy = TrackedPlayerProfile(player_id="p1", shirt_color="white", handedness="right")
    with pytest.raises(PlayerIdentificationError) as exc_leg:
        validate_singles_player_identification(legacy)
    assert set(exc_leg.value.missing_fields) == {
        "player_name",
        "shorts",
        "headwear",
        "opponent.shirt",
        "opponent.headwear",
    }

    # Complete TrackedPlayerProfile passes the hard gate
    complete = TrackedPlayerProfile(
        player_id="p1",
        player_name="Maddie",
        shirt_color="white",
        shorts_color="navy",
        headwear="white",
        handedness="left",
        opponent_shirt_color="black",
        opponent_headwear="no hat",
    )
    validated = complete.to_singles_identification()
    assert validated.player_name == "Maddie"
    assert validated.shorts == "navy"
    assert validated.opponent.headwear == "no hat"

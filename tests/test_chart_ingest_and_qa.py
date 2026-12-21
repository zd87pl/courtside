"""End-to-end tests for TennisError Job 1 chart ingest, full-quality clip cutting,
thumbnail-from-clip verification, QA workflow, and CLI --attach-chart VLM bypass."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from courtside.analyze import main as analyze_main
from courtside.chart_ingest import (
    load_manifest,
    load_manifest_csv,
    load_manifest_json,
    validate_manifest_integrity,
)
from courtside.clip_qa import (
    approve_clip,
    build_qa_manifest_summary,
    check_frame_visibility,
    flag_clip,
    load_qa_report,
    save_qa_report,
    validate_post_cut,
    validate_pre_cut,
    verify_thumbnail_matches_clip,
)
from courtside.clips import (
    compute_manifest_window,
    cut_error_clip,
    cut_manifest_clips,
    extract_clip_thumbnail,
    ffprobe_clip_metadata,
)
from courtside.tenniserror_schema import (
    ChartedErrorInput,
    ChartedMatchManifest,
    ClipQARecord,
    ClipTimingConfig,
    TennisError7Tap,
    TrackedPlayerProfile,
    make_measured,
)


def _require_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe required")


def _make_synthetic_video(path: Path, *, width: int = 640, height: int = 360, duration_s: int = 6) -> None:
    """Generate a real H.264/AAC MP4 with visually varying frames over time."""
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"testsrc2=duration={duration_s}:size={width}x{height}:rate=24",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_s}",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest",
            str(path),
        ],
        check=True,
    )


def _player(shirt: str = "white", hand: str = "left") -> TrackedPlayerProfile:
    return TrackedPlayerProfile(
        player_id="p1",
        display_name="Tracked Player",
        shirt_color=shirt,
        handedness=hand,  # type: ignore[arg-type]
        opponent_shirt_color="black",
        opponent_handedness="right",
    )


def _taps(result: str | None = "long", *, zone: int | None = 3) -> TennisError7Tap:
    return TennisError7Tap(
        ball_received=make_measured("normal", source="manual_chart"),
        court_zone=make_measured(zone, source="manual_chart"),  # type: ignore[arg-type]
        runway=make_measured("B", source="manual_chart"),
        wing=make_measured("FH", source="manual_chart"),
        strike_zone=make_measured(3, source="manual_chart"),
        return_of_serve=make_measured(False, source="manual_chart"),
        result=make_measured(result, source="manual_chart"),  # type: ignore[arg-type]
    )


def _sample_manifest(video_name: str = "match.mp4") -> ChartedMatchManifest:
    return ChartedMatchManifest(
        match_id="test_match_01",
        video_filename=video_name,
        tracked_player=_player(),
        expected_error_count=4,
        errors=[
            ChartedErrorInput(
                error_id="err_01",
                point_index=1,
                player_id="p1",
                t_contact_s=2.0,
                t_result_s=3.2,
                taps=_taps("long", zone=3),
                source_row_ref="row_1",
            ),
            # Duplicate timestamp on purpose: must NEVER be deduped/merged!
            ChartedErrorInput(
                error_id="err_02",
                point_index=2,
                player_id="p1",
                t_contact_s=2.0,
                taps=_taps("net", zone=2),
                source_row_ref="row_2",
            ),
            # Missing timestamp: must be flagged, never dropped!
            ChartedErrorInput(
                error_id="err_03",
                point_index=3,
                player_id="p1",
                t_contact_s=None,
                taps=_taps("wide", zone=4),
                source_row_ref="row_3",
            ),
            # Out-of-range timestamp: must be flagged, NEVER clamped or substituted!
            ChartedErrorInput(
                error_id="err_04",
                point_index=4,
                player_id="p1",
                t_contact_s=99.5,
                taps=_taps("long", zone=5),
                source_row_ref="row_4",
            ),
        ],
    )


def test_json_and_csv_ingest_preserves_count_order_and_zero_dedup(tmp_path: Path):
    manifest = _sample_manifest()
    json_path = tmp_path / "manifest.json"
    json_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    loaded = load_manifest_json(json_path)
    assert loaded.expected_error_count == 4
    assert [e.error_id for e in loaded.errors] == ["err_01", "err_02", "err_03", "err_04"]
    assert loaded.errors[0].t_contact_s == 2.0
    assert loaded.errors[1].t_contact_s == 2.0  # preserved, zero dedup

    # expected_error_count is frozen/immutable.
    with pytest.raises(ValidationError):
        loaded.expected_error_count = 2  # type: ignore[misc]

    # Integrity reports missing & out-of-range timestamps without dropping rows.
    issues = validate_manifest_integrity(loaded, video_duration_s=6.0)
    assert any("timestamp_missing" in s for s in issues)
    assert any("timestamp_out_of_range" in s for s in issues)
    assert len(loaded.errors) == 4

    # CSV ingest preserves order, duplicate timestamps, and blank uncertain fields.
    csv_path = tmp_path / "errors.csv"
    csv_path.write_text(
        "error_id,t_contact_s,ball_received,court_zone,runway,wing,strike_zone,return_of_serve,result\n"
        "c1,1.5,normal,3,A,FH,3,no,long\n"
        "c2,1.5,difficult,4,C,BH,,yes,wide\n"
        "c3,,easy,1,B,FH,2,no,net\n",
        encoding="utf-8",
    )
    csv_manifest = load_manifest_csv(
        csv_path,
        match_id="csv_match",
        video_filename="match.mp4",
        tracked_player=_player(),
    )
    assert csv_manifest.expected_error_count == 3
    assert [e.error_id for e in csv_manifest.errors] == ["c1", "c2", "c3"]
    assert csv_manifest.errors[1].taps.strike_zone.value is None
    assert csv_manifest.errors[1].taps.strike_zone.uncertain is True
    assert csv_manifest.errors[2].t_contact_s is None

    dispatched = load_manifest(csv_path, match_id="csv_match", video_filename="match.mp4", tracked_player=_player())
    assert dispatched.expected_error_count == 3


def test_compute_manifest_window_timing_and_no_clamping():
    timing = ClipTimingConfig(
        pre_shot_s=2.0,
        post_result_s=1.5,
        fallback_flight_s=1.8,
        net_flight_s=0.9,
        long_wide_flight_s=2.1,
        max_window_s=20.0,
    )

    # Explicit t_result_s honored.
    e_res = ChartedErrorInput(error_id="a", player_id="p1", t_contact_s=10.0, t_result_s=11.3, taps=_taps("long"))
    assert compute_manifest_window(e_res, 60.0, timing) == (8.0, 12.8)

    # Result-specific flight when t_result_s is None.
    e_net = ChartedErrorInput(error_id="b", player_id="p1", t_contact_s=10.0, taps=_taps("net"))
    assert compute_manifest_window(e_net, 60.0, timing) == (8.0, 12.4)  # 10 + 0.9 + 1.5

    e_wide = ChartedErrorInput(error_id="c", player_id="p1", t_contact_s=10.0, taps=_taps("wide"))
    assert compute_manifest_window(e_wide, 60.0, timing) == (8.0, 13.6)  # 10 + 2.1 + 1.5

    e_unk = ChartedErrorInput(error_id="d", player_id="p1", t_contact_s=10.0, taps=_taps(None))
    assert compute_manifest_window(e_unk, 60.0, timing) == (8.0, 13.3)  # 10 + 1.8 + 1.5

    # Missing or out-of-range timestamps MUST return None (never silently clamp!).
    e_miss = ChartedErrorInput(error_id="e", player_id="p1", t_contact_s=None, taps=_taps("long"))
    assert compute_manifest_window(e_miss, 60.0, timing) is None

    e_neg = ChartedErrorInput(error_id="f", player_id="p1", t_contact_s=-0.5, taps=_taps("long"))
    assert compute_manifest_window(e_neg, 60.0, timing) is None

    e_oob = ChartedErrorInput(error_id="g", player_id="p1", t_contact_s=65.0, taps=_taps("long"))
    assert compute_manifest_window(e_oob, 60.0, timing) is None


def test_full_quality_cut_thumbnail_match_and_qa_workflow(tmp_path: Path):
    _require_ffmpeg()
    video = tmp_path / "match.mp4"
    _make_synthetic_video(video, width=640, height=360, duration_s=6)

    manifest = _sample_manifest("match.mp4")
    out_dir = tmp_path / "out"
    timing = ClipTimingConfig(pre_shot_s=1.0, post_result_s=0.8, fallback_flight_s=1.0, net_flight_s=0.7, long_wide_flight_s=1.0)

    # Cut all 4 rows 1:1.
    results = cut_manifest_clips(manifest, video, out_dir, timing=timing, full_quality=True, crf=18)
    assert len(results) == 4
    assert [r["error_id"] for r in results] == ["err_01", "err_02", "err_03", "err_04"]

    # err_01 & err_02 succeeded at full native 640x360 resolution (NO downscale, NO crop).
    r0 = results[0]
    assert r0["ok"] is True
    assert r0["clip_path"] is not None
    assert r0["thumbnail_path"] is not None
    meta0 = ffprobe_clip_metadata(Path(r0["clip_path"]))
    assert meta0["ok"] is True
    assert meta0["width"] == 640
    assert meta0["height"] == 360
    assert meta0["codec_name"] == "h264"
    assert meta0["nb_frames"] > 0
    assert meta0["size_bytes"] > 0
    assert abs(meta0["duration_s"] - r0["expected_duration_s"]) <= 0.15

    # Compare against legacy downscaled mode (full_quality=False) to verify no regression.
    legacy_out = tmp_path / "legacy_clip.mp4"
    cut_error_clip(video, 1.0, 3.0, legacy_out, max_side=320, full_quality=False)
    legacy_meta = ffprobe_clip_metadata(legacy_out)
    assert legacy_meta["ok"] is True
    assert legacy_meta["width"] == 320 and legacy_meta["height"] == 180

    # err_03 flagged timestamp_missing, err_04 flagged timestamp_out_of_range (NOT clamped!).
    assert results[2]["ok"] is False and results[2]["error_reason"] == "timestamp_missing"
    assert results[2]["clip_path"] is None
    assert results[3]["ok"] is False and results[3]["error_reason"] == "timestamp_out_of_range"
    assert results[3]["clip_path"] is None

    # Thumbnail visually matches the frame in the cut MP4 at thumbnail_offset_s.
    clip_p = Path(r0["clip_path"])
    thumb_p = Path(r0["thumbnail_path"])
    vis = check_frame_visibility(thumb_p)
    assert vis["ok"] is True

    match_ok = verify_thumbnail_matches_clip(clip_p, thumb_p, r0["thumbnail_offset_s"], ssim_threshold=0.90)
    assert match_ok["ok"] is True, match_ok
    assert match_ok["ssim"] >= 0.90

    # Sanity: comparing the same thumbnail against a distant frame detects mismatch.
    wrong_thumb = tmp_path / "wrong_offset.jpg"
    extract_clip_thumbnail(clip_p, 2.8, wrong_thumb)
    match_bad = verify_thumbnail_matches_clip(clip_p, wrong_thumb, 0.2, ssim_threshold=0.95, max_mae=8.0)
    assert match_bad["ok"] is False

    # Post-cut QA records: automated pass -> "needs_review"; failures -> "flagged"; substituted always False.
    qa_records = [
        validate_post_cut(err, res, full_quality=True, check_visual=True, verify_thumbnail_match=True)
        for err, res in zip(manifest.errors, results)
    ]
    assert qa_records[0].status == "needs_review"
    assert qa_records[0].substituted is False
    assert qa_records[0].automated_checks["resolution_match"] is True
    assert qa_records[0].automated_checks["thumbnail_matches_clip"] is True
    assert qa_records[1].status == "needs_review"
    assert qa_records[2].status == "flagged" and "timestamp_missing" in qa_records[2].reasons
    assert qa_records[3].status == "flagged" and "timestamp_out_of_range" in qa_records[3].reasons

    # Human reviewer transitions: approve -> "attached", flag -> "flagged".
    approved = approve_clip(qa_records[0], reviewed_by="qa_lead", notes="contact & bounce clear")
    assert approved.status == "attached"
    assert approved.reviewed_by == "qa_lead"
    assert approved.reviewed_at is not None
    assert approved.reasons == []
    assert approved.substituted is False

    flagged = flag_clip(qa_records[1], ["wrong_wing"], reviewed_by="qa_lead", notes="shows BH")
    assert flagged.status == "flagged"
    assert flagged.reasons == ["wrong_wing"]
    assert flagged.substituted is False

    with pytest.raises(ValueError):
        flag_clip(qa_records[1], [], reviewed_by="qa_lead")

    # Structural invariant: substituted=True is forbidden by Pydantic schema.
    with pytest.raises(ValidationError):
        ClipQARecord(status="attached", substituted=True)  # type: ignore[arg-type]

    # Resolution mismatch flagged when full_quality=True.
    bad_res = dict(r0)
    bad_res["metadata"] = {**meta0, "width": 320, "height": 180}
    qa_bad_res = validate_post_cut(manifest.errors[0], bad_res, full_quality=True, check_visual=False)
    assert qa_bad_res.status == "flagged"
    assert qa_bad_res.automated_checks["resolution_match"] is False

    # Summary enforces exact expected_error_count parity.
    qa_records[0] = approved
    qa_records[1] = flagged
    summary = build_qa_manifest_summary(manifest, qa_records)
    assert summary["expected_error_count"] == 4
    assert summary["actual_error_count"] == 4
    assert summary["all_accounted_for"] is True
    assert summary["zero_substitutions"] is True
    assert summary["counts"]["attached"] == 1
    assert summary["counts"]["flagged"] == 3

    with pytest.raises(ValueError):
        build_qa_manifest_summary(manifest, qa_records[:3])

    # Pre-cut validator flags missing source video without clamping/substituting.
    pre_missing = validate_pre_cut(manifest.errors[0], tmp_path / "does_not_exist.mp4", 6.0)
    assert pre_missing is not None
    assert pre_missing.status == "flagged"
    assert pre_missing.reasons == ["source_video_missing"]
    assert pre_missing.substituted is False

    # Missing source video via cut_manifest_clips preserves all 4 rows cleanly.
    miss_results = cut_manifest_clips(manifest, tmp_path / "missing.mp4", tmp_path / "miss_out")
    assert len(miss_results) == 4
    assert all(r["error_reason"] == "source_video_missing" for r in miss_results)

    # Save & load QA report round-trip.
    entries = [{"error_id": e.error_id, "qa": q.model_dump(mode="json")} for e, q in zip(manifest.errors, qa_records)]
    qa_file = save_qa_report(out_dir / "error_clips_qa.json", manifest, entries, allow_clip_download=False)
    loaded_qa = load_qa_report(qa_file)
    assert loaded_qa["expected_error_count"] == 4
    assert loaded_qa["allow_clip_download"] is False
    assert len(loaded_qa["entries"]) == 4


def test_cli_attach_chart_bypasses_vlm_and_segment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _require_ffmpeg()
    video = tmp_path / "match.mp4"
    _make_synthetic_video(video, width=640, height=360, duration_s=6)

    manifest = _sample_manifest("match.mp4")
    manifest_path = tmp_path / "chart.json"
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    # Ensure zero API key and blow up if segment.py or VLM classes are ever invoked!
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def _boom(*_args, **_kwargs):
        raise AssertionError("VLM/segmentation must NEVER run in --attach-chart mode!")

    monkeypatch.setattr("courtside.analyze.detect_segments", _boom)
    monkeypatch.setattr("courtside.analyze._activity_curve", _boom)
    monkeypatch.setattr("courtside.analyze.LocalVLM", _boom)
    monkeypatch.setattr("courtside.analyze.ServerVLM", _boom)

    out_dir = tmp_path / "session_out"
    rc = analyze_main([
        str(video),
        "--attach-chart", str(manifest_path),
        "--full-quality",
        "--pre-pad", "1.0",
        "--post-pad", "0.8",
        "--clip-flight", "1.0",
        "--out", str(out_dir),
    ])
    assert rc == 0

    assert (out_dir / "chart_manifest.json").is_file()
    assert (out_dir / "error_clips_qa.json").is_file()
    assert (out_dir / "session.json").is_file()
    assert (out_dir / "error_clips" / "err_01.mp4").is_file()
    assert (out_dir / "error_clips" / "err_01.jpg").is_file()
    assert (out_dir / "error_clips" / "err_02.mp4").is_file()
    assert not (out_dir / "error_clips" / "err_03.mp4").exists()
    assert not (out_dir / "error_clips" / "err_04.mp4").exists()

    qa = json.loads((out_dir / "error_clips_qa.json").read_text(encoding="utf-8"))
    assert qa["expected_error_count"] == 4
    assert qa["allow_clip_download"] is False
    assert qa["summary"]["counts"]["needs_review"] == 2
    assert qa["summary"]["counts"]["flagged"] == 2

    session_doc = json.loads((out_dir / "session.json").read_text(encoding="utf-8"))
    assert session_doc["mode"] == "chart_attach"
    assert session_doc["allow_clip_download"] is False
    assert session_doc["run_stats"]["total_tokens"] == 0
    assert len(session_doc["error_clips"]) == 4
    assert session_doc["tenniserror_manifest"]["expected_error_count"] == 4

    # Verify native resolution on cut clip.
    meta = ffprobe_clip_metadata(out_dir / "error_clips" / "err_01.mp4")
    assert meta["ok"] is True
    assert meta["width"] == 640 and meta["height"] == 360

    # Verify --allow-clip-download toggles allow_clip_download cleanly.
    out_dl = tmp_path / "session_dl"
    rc_dl = analyze_main([
        str(video),
        "--attach-chart", str(manifest_path),
        "--allow-clip-download",
        "--out", str(out_dl),
    ])
    assert rc_dl == 0
    session_dl = json.loads((out_dl / "session.json").read_text(encoding="utf-8"))
    assert session_dl["allow_clip_download"] is True
    assert all(e["download_allowed"] is True for e in session_dl["error_clips"])

    # Verify CSV ingest via CLI works without VLM.
    csv_path = tmp_path / "chart.csv"
    csv_path.write_text(
        "error_id,t_contact_s,ball_received,court_zone,runway,wing,strike_zone,return_of_serve,result\n"
        "csv_01,2.0,normal,3,B,FH,3,no,long\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "session_csv"
    rc_csv = analyze_main([
        str(video),
        "--attach-chart", str(csv_path),
        "--tracked-shirt", "white",
        "--tracked-hand", "left",
        "--out", str(out_csv),
    ])
    assert rc_csv == 0
    csv_session = json.loads((out_csv / "session.json").read_text(encoding="utf-8"))
    assert csv_session["tenniserror_manifest"]["tracked_player"]["shirt_color"] == "white"
    assert csv_session["tenniserror_manifest"]["tracked_player"]["handedness"] == "left"
    assert len(csv_session["error_clips"]) == 1

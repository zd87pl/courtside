"""Tests for courtside.eval_harness (Section 6 acceptance harness & QA HTML)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from courtside.eval_harness import (
    SEVEN_TAPS,
    _load_decision_records,
    evaluate_acceptance,
    evaluate_error_detection,
    generate_qa_checklist_html,
    main as eval_main,
)
from courtside.tenniserror_schema import (
    ChartedErrorInput,
    ChartedMatchManifest,
    TennisError7Tap,
    TennisErrorServeRow,
    TrackedPlayerProfile,
    make_measured,
)


def _make_taps(idx: int) -> TennisError7Tap:
    return TennisError7Tap(
        ball_received=make_measured(
            ("easy", "normal", "difficult")[idx % 3], source="manual_chart"
        ),
        court_zone=make_measured(((idx % 5) + 1), source="manual_chart"),
        runway=make_measured(("A", "B", "C")[idx % 3], source="manual_chart"),
        wing=make_measured(("FH", "BH")[idx % 2], source="manual_chart"),
        strike_zone=make_measured(((idx % 5) + 1), source="manual_chart"),
        return_of_serve=make_measured((idx % 4 == 0), source="manual_chart"),
        result=make_measured(("wide", "long", "net")[idx % 3], source="manual_chart"),
    )


def _make_gt_40(
    *,
    match_id: str = "test_match_40",
    error_prefix: str = "err_",
    video_duration_s: float = 600.0,
) -> ChartedMatchManifest:
    player = TrackedPlayerProfile(
        player_id="p1",
        display_name="White LH",
        shirt_color="white",
        handedness="left",
        opponent_shirt_color="black",
        opponent_handedness="right",
    )
    errors = []
    for i in range(40):
        t_contact = 10.0 + i * 10.0
        errors.append(
            ChartedErrorInput(
                error_id=f"{error_prefix}{i + 1:03d}",
                point_index=i + 1,
                rally_index=i + 1,
                player_id="p1",
                t_contact_s=t_contact,
                t_result_s=t_contact + 1.2,
                taps=_make_taps(i),
            )
        )
    serves = [
        TennisErrorServeRow(
            serve_id="srv_001",
            point_index=1,
            player_id="p1",
            t_s=5.0,
            serve_number=1,
            court=make_measured("deuce", source="manual_chart"),
            missed=make_measured(True, source="manual_chart"),
            intended_direction=make_measured("wide", source="manual_chart"),
            double_fault=False,
            source="manual_chart",
        ),
        TennisErrorServeRow(
            serve_id="srv_002",
            point_index=1,
            player_id="p1",
            t_s=8.0,
            serve_number=2,
            court=make_measured("deuce", source="manual_chart"),
            missed=make_measured(True, source="manual_chart"),
            intended_direction=make_measured("T", source="manual_chart"),
            double_fault=True,
            first_serve_fault_ref="srv_001",
            source="manual_chart",
        ),
    ]
    return ChartedMatchManifest(
        match_id=match_id,
        video_filename="test_40.mp4",
        tracked_player=player,
        expected_error_count=40,
        errors=errors,
        serves=serves,
        metadata={"video_duration_s": video_duration_s},
    )


def _make_qa_rows(
    gt: ChartedMatchManifest,
    *,
    src_width: int = 1920,
    src_height: int = 1080,
    pre_s: float = 2.0,
    post_result_s: float = 1.5,
) -> list[dict]:
    rows = []
    for err in gt.errors:
        assert err.t_contact_s is not None
        assert err.t_result_s is not None
        start_s = err.t_contact_s - pre_s
        end_s = err.t_result_s + post_result_s
        rows.append(
            {
                "error_id": err.error_id,
                "player_id": err.player_id,
                "t_contact_s": err.t_contact_s,
                "t_result_s": err.t_result_s,
                "start_s": start_s,
                "end_s": end_s,
                "thumbnail_offset_s": err.t_contact_s - start_s,
                "clip_relpath": f"error_clips/{err.error_id}.mp4",
                "thumbnail_relpath": f"error_clips/{err.error_id}.jpg",
                "clip_width": src_width,
                "clip_height": src_height,
                "qa": {
                    "status": "attached",
                    "reasons": [],
                    "notes": "",
                    "substituted": False,
                },
            }
        )
    return rows


def _write_qa(out_dir: Path, rows: list[dict], **meta) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"entries": rows, **meta}
    (out_dir / "error_clips_qa.json").write_text(json.dumps(payload), encoding="utf-8")


def test_perfect_40_of_40_pass(tmp_path: Path) -> None:
    gt = _make_gt_40()
    rows = _make_qa_rows(gt)
    # Mark one row validly flagged with a reason — still 40/40 accounted for!
    rows[39]["qa"] = {
        "status": "flagged",
        "reasons": ["ball_occluded_at_result"],
        "notes": "sun glare",
        "substituted": False,
    }
    _write_qa(tmp_path, rows, src_width=1920, src_height=1080)

    report = evaluate_acceptance(gt, tmp_path, src_width=1920, src_height=1080)
    assert report["gate_status"] == "pass"
    assert report["passed"] is True
    assert (tmp_path / "eval_report.json").exists()

    cov = report["criteria"]["coverage"]
    assert cov["passed"] is True
    assert cov["expected_error_count"] == 40
    assert cov["actual_row_count"] == 40
    assert cov["attached_count"] == 39
    assert cov["flagged_count"] == 1
    assert cov["missing_ids"] == []
    assert cov["duplicate_ids"] == []
    assert cov["flagged_without_reason"] == []

    corr = report["criteria"]["correct_error_and_player"]
    assert corr["passed"] is True
    assert corr["serves_excluded_count"] == 2
    assert corr["serve_leaks"] == []

    vis = report["criteria"]["contact_and_result_visibility"]
    assert vis["passed"] is True
    assert vis["resolution_checked_count"] == 39

    # No MP4s in unit test -> skipped cleanly
    assert report["criteria"]["thumbnail_match"]["status"] == "skipped"
    assert report["criteria"]["occlusion_honesty"]["status"] == "skipped"
    assert report["criteria"]["uncertainty_calibration"]["status"] == "skipped"


def test_missing_and_duplicate_error_failure(tmp_path: Path) -> None:
    gt = _make_gt_40()
    rows = _make_qa_rows(gt)
    # Drop err_005 and duplicate err_002 so count stays 40!
    rows = [r for r in rows if r["error_id"] != "err_005"]
    rows.append(dict(rows[1]))
    _write_qa(tmp_path, rows)

    report = evaluate_acceptance(gt, tmp_path)
    assert report["gate_status"] == "fail"
    assert report["passed"] is False
    cov = report["criteria"]["coverage"]
    assert cov["passed"] is False
    assert cov["missing_ids"] == ["err_005"]
    assert cov["duplicate_ids"] == ["err_002"]
    assert report["criteria"]["correct_error_and_player"]["passed"] is False


def test_flagged_without_reason_and_substitution_caught(tmp_path: Path) -> None:
    gt = _make_gt_40()
    rows = _make_qa_rows(gt)
    rows[0]["qa"] = {"status": "flagged", "reasons": [], "notes": "", "substituted": False}
    rows[1]["qa"] = {"status": "attached", "reasons": [], "notes": "", "substituted": True}
    _write_qa(tmp_path, rows)

    report = evaluate_acceptance(gt, tmp_path)
    assert report["gate_status"] == "fail"
    cov = report["criteria"]["coverage"]
    assert cov["flagged_without_reason"] == ["err_001"]
    assert cov["substituted_ids"] == ["err_002"]


def test_serve_leak_and_visibility_failures(tmp_path: Path) -> None:
    gt = _make_gt_40()
    rows = _make_qa_rows(gt, src_width=1920, src_height=1080)
    # Contact too close to start_s (margin violation)
    rows[0]["start_s"] = rows[0]["t_contact_s"] - 0.2
    # Resolution downscaled (full quality violation)
    rows[1]["clip_width"] = 1280
    rows[1]["clip_height"] = 720
    # End cuts off result hold
    rows[2]["end_s"] = rows[2]["t_result_s"] + 0.5
    # Replace one error row with a serve ID
    rows[3]["error_id"] = "srv_001"
    _write_qa(tmp_path, rows)

    report = evaluate_acceptance(gt, tmp_path, src_width=1920, src_height=1080, contact_margin_s=0.5)
    assert report["gate_status"] == "fail"
    assert report["criteria"]["correct_error_and_player"]["serve_leaks"] == ["srv_001"]
    vis = report["criteria"]["contact_and_result_visibility"]
    assert vis["passed"] is False
    assert [f["error_id"] for f in vis["contact_margin_failures"]] == ["err_001"]
    assert [f["error_id"] for f in vis["resolution_failures"]] == ["err_002"]
    assert [f["error_id"] for f in vis["result_tail_failures"]] == ["err_003"]


def test_occlusion_dishonesty_detection(tmp_path: Path) -> None:
    gt = _make_gt_40()
    rows = _make_qa_rows(gt)
    _write_qa(tmp_path, rows)
    tracking_dir = tmp_path / "tracking"
    tracking_dir.mkdir()

    # Honest file
    (tracking_dir / "err_001.json").write_text(
        json.dumps(
            {
                "observations": [
                    {"frame_idx": 0, "t_s": 0.0, "state": "observed", "x_px": 100.0, "y_px": 200.0},
                    {"frame_idx": 1, "t_s": 0.03, "state": "occluded", "x_px": None, "y_px": None},
                    {"frame_idx": 2, "t_s": 0.06, "state": "lost", "x_px": None, "y_px": None},
                ]
            }
        ),
        encoding="utf-8",
    )
    report_ok = evaluate_acceptance(gt, tmp_path)
    assert report_ok["criteria"]["occlusion_honesty"]["passed"] is True
    assert report_ok["criteria"]["occlusion_honesty"]["violation_count"] == 0

    # Dishonest file: non-null x_px during occluded state!
    (tracking_dir / "err_002.json").write_text(
        json.dumps(
            {
                "observations": [
                    {"frame_idx": 0, "t_s": 0.0, "state": "observed", "x_px": 100.0, "y_px": 200.0},
                    {"frame_idx": 1, "t_s": 0.03, "state": "occluded", "x_px": 112.5, "y_px": None},
                ]
            }
        ),
        encoding="utf-8",
    )
    report_bad = evaluate_acceptance(gt, tmp_path)
    assert report_bad["gate_status"] == "fail"
    occ = report_bad["criteria"]["occlusion_honesty"]
    assert occ["passed"] is False
    assert occ["violation_count"] == 1
    assert occ["violations"][0]["error_id"] == "err_002"
    assert occ["violations"][0]["frame_idx"] == 1
    assert occ["violations"][0]["x_px"] == 112.5


def test_uncertainty_calibration_metrics(tmp_path: Path) -> None:
    gt = _make_gt_40()
    rows = _make_qa_rows(gt)
    _write_qa(tmp_path, rows)
    tracking_dir = tmp_path / "tracking"
    tracking_dir.mkdir()

    # Create predictions for first 4 errors
    # err_001: wing exact match (high conf 0.92)
    # err_002: wing abstained (value=None)
    # err_003: wing wrong + HIGH conf (0.88 -> wrong_confident!)
    # err_004: wing wrong + LOW conf (0.55 -> NOT wrong_confident)
    for i, err in enumerate(gt.errors[:4]):
        wing_gt = err.taps.wing.value
        wrong_wing = "BH" if wing_gt == "FH" else "FH"
        if i == 0:
            wing_pred = {"value": wing_gt, "uncertain": False, "confidence": 0.92, "source": "gpu_cv"}
        elif i == 1:
            wing_pred = {"value": None, "uncertain": True, "confidence": 0.2, "source": "gpu_cv", "reason": "occluded"}
        elif i == 2:
            wing_pred = {"value": wrong_wing, "uncertain": False, "confidence": 0.88, "source": "gpu_cv"}
        else:
            wing_pred = {"value": wrong_wing, "uncertain": False, "confidence": 0.55, "source": "gpu_cv"}

        taps = {
            tap: (
                wing_pred
                if tap == "wing"
                else {
                    "value": getattr(err.taps, tap).value,
                    "uncertain": False,
                    "confidence": 0.95,
                    "source": "gpu_cv",
                }
            )
            for tap in SEVEN_TAPS
        }
        (tracking_dir / f"{err.error_id}.json").write_text(
            json.dumps({"observations": [], "predicted_taps": taps}), encoding="utf-8"
        )

    report = evaluate_acceptance(gt, tmp_path, confidence_threshold=0.7)
    cal = report["criteria"]["uncertainty_calibration"]
    assert cal["status"] == "evaluated"
    assert cal["rows_with_predictions"] == 4
    assert set(cal["per_tap"].keys()) == set(SEVEN_TAPS)

    wing = cal["per_tap"]["wing"]
    assert wing["gt_labeled"] == 4
    assert wing["abstained"] == 1
    assert wing["answered"] == 3
    assert wing["exact_matches"] == 1
    assert wing["exact_match_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert wing["abstention_rate"] == pytest.approx(0.25, abs=1e-3)
    assert wing["wrong_confident_count"] == 1
    assert wing["wrong_confident_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert wing["ece"] is not None
    assert len(wing["reliability_buckets"]) == 4

    # Other taps are 100% exact match
    assert cal["per_tap"]["court_zone"]["exact_match_rate"] == 1.0
    assert cal["per_tap"]["court_zone"]["wrong_confident_count"] == 0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_thumbnail_match_with_synthetic_ffmpeg_clip(tmp_path: Path) -> None:
    gt = _make_gt_40()
    # Focus test check on err_001 with real MP4 + JPG; others have no MP4 so skipped cleanly
    rows = _make_qa_rows(gt, src_width=320, src_height=240)
    clip_dir = tmp_path / "error_clips"
    clip_dir.mkdir()
    mp4 = clip_dir / "err_001.mp4"
    jpg_good = clip_dir / "err_001.jpg"
    rows[0]["thumbnail_offset_s"] = 1.0

    # Generate tiny 3s color-changing MP4
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc=duration=3:size=320x240:rate=15",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(mp4),
        ],
        check=True,
        capture_output=True,
    )
    # Extract frame at 1.0s
    subprocess.run(
        ["ffmpeg", "-y", "-ss", "1.0", "-i", str(mp4), "-frames:v", "1", "-q:v", "2", str(jpg_good)],
        check=True,
        capture_output=True,
    )
    _write_qa(tmp_path, rows)

    rep_pass = evaluate_acceptance(gt, tmp_path, src_width=320, src_height=240, ssim_threshold=0.95)
    tm = rep_pass["criteria"]["thumbnail_match"]
    assert tm["status"] == "pass"
    assert tm["checked_count"] == 1
    assert tm["skipped_count"] == 39
    assert tm["min_ssim"] >= 0.95

    # Replace thumbnail with a different frame (2.5s) -> should fail SSIM!
    subprocess.run(
        ["ffmpeg", "-y", "-ss", "2.5", "-i", str(mp4), "-frames:v", "1", "-q:v", "2", str(jpg_good)],
        check=True,
        capture_output=True,
    )
    rep_fail = evaluate_acceptance(gt, tmp_path, src_width=320, src_height=240, ssim_threshold=0.95)
    assert rep_fail["gate_status"] == "fail"
    assert rep_fail["criteria"]["thumbnail_match"]["status"] == "fail"


def test_html_qa_checklist_40_rows_and_escaping(tmp_path: Path) -> None:
    gt = _make_gt_40(match_id='match</script><img src=x onerror=1>&"q"')
    # Inject special chars into one error_id and notes
    gt.errors[0] = gt.errors[0].model_copy(update={"error_id": 'err_<script>&"1"'})
    rows = _make_qa_rows(gt)
    rows[0]["qa"]["notes"] = '<script>alert("xss")</script> & ok'
    _write_qa(tmp_path, rows)

    report = evaluate_acceptance(gt, tmp_path)
    out_html = tmp_path / "eval_qa.html"
    written = generate_qa_checklist_html(report, gt, out_html)
    assert written == out_html
    content = out_html.read_text(encoding="utf-8")

    # All 40 rows rendered
    assert content.count('class="qa-row"') == 40
    # Raw unescaped XSS payloads must NOT appear
    assert '<script>alert("xss")</script>' not in content
    assert "<img src=x onerror=1>" not in content
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in content
    # Inline JS literal escaped </script>
    assert "</script><img" not in content
    assert "Export QA JSON" in content
    assert "qa-approve" in content
    assert "qa-flag" in content


def test_corrupted_mp4_returns_error_status(tmp_path: Path) -> None:
    gt = _make_gt_40()
    rows = _make_qa_rows(gt)
    clip_dir = tmp_path / "error_clips"
    clip_dir.mkdir()
    (clip_dir / "err_001.mp4").write_bytes(b"not a valid mp4 file")
    (clip_dir / "err_001.jpg").write_bytes(b"not a valid jpeg")
    _write_qa(tmp_path, rows)

    rep = evaluate_acceptance(gt, tmp_path, ssim_threshold=0.95)
    assert rep["gate_status"] == "fail"
    tm = rep["criteria"]["thumbnail_match"]
    assert tm["status"] == "fail"
    err1 = next(r for r in tm["results"] if r["error_id"] == "err_001")
    assert err1["status"] == "error"
    assert err1["passed"] is False
    assert err1.get("error")


def test_cli_main_entrypoint(tmp_path: Path) -> None:
    gt = _make_gt_40()
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(gt.model_dump_json(indent=2), encoding="utf-8")
    out_dir = tmp_path / "out"
    _write_qa(out_dir, _make_qa_rows(gt))

    rc = eval_main([str(gt_path), str(out_dir)])
    assert rc == 0
    assert (out_dir / "eval_report.json").exists()
    assert (out_dir / "eval_qa.html").exists()


def _make_small_gt_manifest(n: int = 4) -> ChartedMatchManifest:
    player = TrackedPlayerProfile(
        player_id="p1",
        display_name="White LH",
        shirt_color="white",
        handedness="left",
        opponent_shirt_color="black",
        opponent_handedness="right",
    )
    results = ("wide", "long", "net", "wide")
    errors = []
    for i in range(n):
        t_contact = 10.0 + i * 10.0
        taps = TennisError7Tap(
            ball_received=make_measured("normal", source="manual_chart"),
            court_zone=make_measured(1, source="manual_chart"),
            runway=make_measured("A", source="manual_chart"),
            wing=make_measured("FH", source="manual_chart"),
            strike_zone=make_measured(3, source="manual_chart"),
            return_of_serve=make_measured(False, source="manual_chart"),
            result=make_measured(results[i % len(results)], source="manual_chart"),
        )
        errors.append(
            ChartedErrorInput(
                error_id=f"err_{i + 1:03d}",
                point_index=i + 1,
                rally_index=i + 1,
                player_id="p1",
                t_contact_s=t_contact,
                t_result_s=t_contact + 1.0,
                taps=taps,
            )
        )
    return ChartedMatchManifest(
        match_id="det_test_match",
        video_filename="det.mp4",
        tracked_player=player,
        expected_error_count=n,
        errors=errors,
        serves=[],
        metadata={
            "video_duration_s": 120.0,
            "non_error_events": [
                {"candidate_id": "ne_rally_1", "t_event_s": 50.0},
                {"candidate_id": "ne_rally_2", "t_event_s": 60.0},
            ],
        },
    )


def test_evaluate_error_detection_exact_arithmetic_inline_labels() -> None:
    # 10 candidates:
    # GT errors (6): 3 TP (1 wide->wide, 1 long->long, 1 net->wide type confusion),
    #                1 FN (rejected_non_error on wide),
    #                2 uncertain_on_error (1 net, 1 double_fault)
    # GT non-errors (4): 1 FP (confirmed_error long),
    #                    2 TN (rejected_non_error),
    #                    1 uncertain_on_non_error
    decisions = [
        {"candidate_id": "c1", "decision": "confirmed_error", "result": "wide", "confidence": 0.92,
         "reason_codes": ["bounce_out_wide_verified"], "gt_label": "error", "gt_error_type": "wide"},
        {"candidate_id": "c2", "decision": "confirmed_error", "result": "long", "confidence": 0.88,
         "reason_codes": ["bounce_out_long_verified", "multi_signal_consensus"],
         "gt_label": "error", "gt_error_type": "long"},
        {"candidate_id": "c3", "decision": "confirmed_error", "result": "wide", "confidence": 0.81,
         "reason_codes": ["bounce_out_wide_verified"], "gt_label": "error", "gt_error_type": "net"},
        {"candidate_id": "c4", "decision": "rejected_non_error", "result": None, "confidence": 0.85,
         "reason_codes": ["rally_continued_after_shot"], "gt_label": "error", "gt_error_type": "wide"},
        {"candidate_id": "c5", "decision": "uncertain", "result": None, "confidence": 0.45,
         "reason_codes": ["ball_occluded_at_event"], "gt_label": "error", "gt_error_type": "net"},
        {"candidate_id": "c6", "decision": "uncertain", "result": None, "confidence": 0.50,
         "reason_codes": ["ball_occluded_at_event"], "gt_label": "error", "gt_error_type": "double_fault"},
        {"candidate_id": "c7", "decision": "confirmed_error", "result": "long", "confidence": 0.79,
         "reason_codes": ["bounce_out_long_verified"], "gt_label": "non_error", "gt_error_type": "non_error"},
        {"candidate_id": "c8", "decision": "rejected_non_error", "result": None, "confidence": 0.95,
         "reason_codes": ["rally_continued_after_shot"], "gt_label": "non_error"},
        {"candidate_id": "c9", "decision": "rejected_non_error", "result": None, "confidence": 0.90,
         "reason_codes": ["bounce_in_bounds_verified"], "gt_label": "non_error"},
        {"candidate_id": "c10", "decision": "uncertain", "result": None, "confidence": 0.40,
         "primary_reason": "too_close_to_line_for_monocular_cv", "gt_label": "non_error"},
    ]

    res = evaluate_error_detection(decisions)
    assert res["status"] == "evaluated"
    assert res["passed"] is None
    assert res["tp"] == 3
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["tn"] == 2
    assert res["uncertain_on_error"] == 2
    assert res["uncertain_on_non_error"] == 1
    assert res["uncertain_total"] == 3
    assert res["unmatched_gt_errors"] == 0
    assert res["total_candidates"] == 10
    assert res["gt_errors"] == 6
    assert res["gt_non_errors"] == 4
    assert res["decided_count"] == 7

    assert res["precision"] == pytest.approx(3 / 4)
    assert res["recall"] == pytest.approx(3 / 4)
    assert res["recall_over_all_gt"] == pytest.approx(3 / 6)
    assert res["f1"] == pytest.approx(3 / 4)
    assert res["fpr"] == pytest.approx(1 / 3)
    assert res["uncertain_rate"] == pytest.approx(3 / 10)
    assert res["uncertain_rate_on_errors"] == pytest.approx(2 / 6)
    assert res["uncertain_rate_on_non_errors"] == pytest.approx(1 / 4)
    assert res["coverage"] == pytest.approx(7 / 10)

    rc = res["by_reason_code"]
    assert rc["bounce_out_wide_verified"] == {
        "count": 2, "tp": 2, "fp": 0, "fn": 0, "tn": 0, "uncertain": 0, "error_rate": 0.0
    }
    assert rc["bounce_out_long_verified"] == {
        "count": 2, "tp": 1, "fp": 1, "fn": 0, "tn": 0, "uncertain": 0, "error_rate": 0.5
    }
    assert rc["rally_continued_after_shot"] == {
        "count": 2, "tp": 0, "fp": 0, "fn": 1, "tn": 1, "uncertain": 0, "error_rate": 0.5
    }
    assert rc["ball_occluded_at_event"] == {
        "count": 2, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "uncertain": 2, "error_rate": None
    }
    assert rc["too_close_to_line_for_monocular_cv"] == {
        "count": 1, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "uncertain": 1, "error_rate": None
    }
    assert rc["bounce_in_bounds_verified"]["tn"] == 1
    assert rc["multi_signal_consensus"]["tp"] == 1

    cm = res["error_type_confusion"]
    assert cm["wide"]["wide"] == 1
    assert cm["wide"]["rejected_non_error"] == 1
    assert cm["long"]["long"] == 1
    assert cm["net"]["wide"] == 1
    assert cm["net"]["uncertain"] == 1
    assert cm["double_fault"]["uncertain"] == 1
    assert cm["non_error"]["long"] == 1
    assert cm["non_error"]["rejected_non_error"] == 2
    assert cm["non_error"]["uncertain"] == 1


def test_evaluate_error_detection_gt_labels_priority_and_timestamp() -> None:
    # Explicit gt_labels dict and list take priority over inline gt_label
    decisions = [
        {"candidate_id": "d1", "t_event_s": 10.0, "decision": "confirmed_error", "result": "wide",
         "gt_label": "non_error", "reason_codes": ["bounce_out_wide_verified"]},
        {"candidate_id": "d2", "t_event_s": 20.2, "decision": "rejected_non_error",
         "reason_codes": ["bounce_in_bounds_verified"]},
    ]
    gt_dict = {"d1": {"label": "error", "error_type": "wide"}}
    res_dict = evaluate_error_detection(decisions, gt_labels=gt_dict)
    assert res_dict["tp"] == 1
    assert res_dict["fp"] == 0
    assert res_dict["unlabeled_count"] == 1

    gt_list = [
        {"error_id": "d1", "gt_label": "error", "gt_error_type": "wide"},
        {"t_event_s": 20.0, "gt_label": "non_error"},
    ]
    res_list = evaluate_error_detection(decisions, gt_labels=gt_list, match_tol_s=0.5)
    assert res_list["tp"] == 1
    assert res_list["tn"] == 1
    assert res_list["unlabeled_count"] == 0
    assert res_list["precision"] == 1.0
    assert res_list["fpr"] == 0.0


def test_evaluate_error_detection_gt_manifest_with_missed_error() -> None:
    gt = _make_small_gt_manifest(4)
    # err_001 (wide @ 10/11s): matched by error_id -> TP
    # err_002 (long @ 20/21s): matched by t_event_s=21.3s within 0.5s -> TP
    # err_003 (net  @ 30/31s): matched by t_contact_s=30.0s -> uncertain_on_error
    # err_004 (wide @ 40/41s): COMPLETELY ABSENT -> unmatched_gt_errors=1, fn=1, missed=1!
    # ne_rally_1 (@ 50.0s): matched -> TN
    # extra_fp (@ 75.0s): unmatched under manifest -> non_error -> FP
    decisions = [
        {"error_id": "err_001", "decision": "confirmed_error", "result": "wide",
         "reason_codes": ["bounce_out_wide_verified"]},
        {"candidate_id": "cand_2", "t_event_s": 21.3, "decision": "confirmed_error", "result": "long",
         "reason_codes": ["bounce_out_long_verified"]},
        {"candidate_id": "cand_3", "t_contact_s": 30.0, "decision": "uncertain",
         "reason_codes": ["ball_occluded_at_event"]},
        {"candidate_id": "ne_rally_1", "t_event_s": 50.0, "decision": "rejected_non_error",
         "reason_codes": ["rally_continued_after_shot"]},
        {"candidate_id": "extra_fp", "t_event_s": 75.0, "decision": "confirmed_error", "result": "net",
         "reason_codes": ["net_contact_verified"]},
    ]
    res = evaluate_error_detection(decisions, gt_manifest=gt, match_tol_s=0.5)
    assert res["tp"] == 2
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["tn"] == 1
    assert res["unmatched_gt_errors"] == 1
    assert res["unmatched_gt_error_ids"] == ["err_004"]
    assert res["uncertain_on_error"] == 1
    assert res["gt_errors"] == 4
    assert res["gt_non_errors"] == 2
    assert res["total_candidates"] == 5
    assert res["decided_count"] == 4
    assert res["precision"] == pytest.approx(2 / 3)
    assert res["recall"] == pytest.approx(2 / 3)
    assert res["recall_over_all_gt"] == pytest.approx(2 / 4)
    assert res["f1"] == pytest.approx(2 / 3)
    assert res["fpr"] == pytest.approx(0.5)
    assert res["uncertain_rate"] == pytest.approx(1 / 5)
    assert res["uncertain_rate_on_errors"] == pytest.approx(1 / 4)
    assert res["uncertain_rate_on_non_errors"] == pytest.approx(0.0)
    assert res["coverage"] == pytest.approx(4 / 5)

    cm = res["error_type_confusion"]
    assert cm["wide"]["wide"] == 1
    assert cm["wide"]["missed"] == 1
    assert cm["long"]["long"] == 1
    assert cm["net"]["uncertain"] == 1
    assert cm["non_error"]["net"] == 1
    assert cm["non_error"]["rejected_non_error"] == 1


def test_evaluate_error_detection_zero_denominator_edge_cases() -> None:
    # Empty
    empty = evaluate_error_detection([])
    assert empty["status"] == "skipped"
    assert empty["passed"] is None
    assert empty["reason"] == "no_decision_outputs"
    assert empty["precision"] is None
    assert empty["recall"] is None
    assert empty["f1"] is None
    assert empty["fpr"] is None

    # All-uncertain
    all_unc = evaluate_error_detection([
        {"candidate_id": "u1", "decision": "uncertain", "gt_label": "error", "gt_error_type": "net"},
        {"candidate_id": "u2", "decision": "uncertain", "gt_label": "non_error"},
    ])
    assert all_unc["status"] == "evaluated"
    assert all_unc["precision"] is None
    assert all_unc["recall"] is None
    assert all_unc["recall_over_all_gt"] == 0.0
    assert all_unc["f1"] is None
    assert all_unc["fpr"] is None
    assert all_unc["uncertain_rate"] == 1.0
    assert all_unc["uncertain_rate_on_errors"] == 1.0
    assert all_unc["uncertain_rate_on_non_errors"] == 1.0
    assert all_unc["coverage"] == 0.0

    # All-negative
    all_neg = evaluate_error_detection([
        {"candidate_id": "n1", "decision": "rejected_non_error", "gt_label": "non_error"},
        {"candidate_id": "n2", "decision": "rejected_non_error", "gt_label": "non_error"},
    ])
    assert all_neg["precision"] is None
    assert all_neg["recall"] is None
    assert all_neg["recall_over_all_gt"] is None
    assert all_neg["f1"] is None
    assert all_neg["fpr"] == 0.0
    assert all_neg["uncertain_rate_on_errors"] is None
    assert all_neg["uncertain_rate_on_non_errors"] == 0.0
    assert all_neg["coverage"] == 1.0

    # Undefined precision fails when min_precision is set
    gated = evaluate_error_detection(
        [{"candidate_id": "n1", "decision": "rejected_non_error", "gt_label": "non_error"}],
        min_precision=0.8,
    )
    assert gated["status"] == "fail"
    assert gated["passed"] is False
    assert gated["failures"]


def test_autoload_decision_records_sources(tmp_path: Path) -> None:
    # 1. error_decisions.json
    d_dir = tmp_path / "case_file"
    d_dir.mkdir()
    (d_dir / "error_decisions.json").write_text(
        json.dumps({"decisions": [{"candidate_id": "e1", "decision": "confirmed_error", "result": "wide"}]}),
        encoding="utf-8",
    )
    recs, src = _load_decision_records(d_dir)
    assert src == "error_decisions.json"
    assert len(recs) == 1 and recs[0]["candidate_id"] == "e1"

    # 2. tracking/*.json
    t_dir = tmp_path / "case_track"
    (t_dir / "tracking").mkdir(parents=True)
    (t_dir / "tracking" / "err_001.json").write_text(
        json.dumps({"observations": [], "error_decision": {"decision": "confirmed_error", "result": "long"}}),
        encoding="utf-8",
    )
    recs_t, src_t = _load_decision_records(t_dir)
    assert src_t == "tracking/*.json"
    assert len(recs_t) == 1
    assert recs_t[0]["error_id"] == "err_001"
    assert recs_t[0]["result"] == "long"

    # 3. session.json["error_decisions"]
    s1_dir = tmp_path / "case_sess_dec"
    s1_dir.mkdir()
    (s1_dir / "session.json").write_text(
        json.dumps({"error_decisions": [{"candidate_id": "s1", "decision": "rejected_non_error"}]}),
        encoding="utf-8",
    )
    recs_s1, src_s1 = _load_decision_records(s1_dir)
    assert src_s1 == "session.json:error_decisions"
    assert len(recs_s1) == 1 and recs_s1[0]["candidate_id"] == "s1"

    # 4. session.json["errors"] carrying "decision"
    s2_dir = tmp_path / "case_sess_err"
    s2_dir.mkdir()
    (s2_dir / "session.json").write_text(
        json.dumps({
            "errors": [
                {"error_id": "legacy_only", "outcome": "net"},
                {"error_id": "with_dec", "decision": "confirmed_error", "result": "net"},
            ]
        }),
        encoding="utf-8",
    )
    recs_s2, src_s2 = _load_decision_records(s2_dir)
    assert src_s2 == "session.json:errors"
    assert [r["error_id"] for r in recs_s2] == ["with_dec"]

    # 5. explicit decisions_path overrides error_decisions.json
    override = tmp_path / "custom.json"
    override.write_text(
        json.dumps([{"candidate_id": "ov1", "decision": "uncertain"}]),
        encoding="utf-8",
    )
    recs_ov, src_ov = _load_decision_records(d_dir, decisions_path=override)
    assert src_ov == str(override)
    assert recs_ov[0]["candidate_id"] == "ov1"


def test_cli_error_detection_thresholds_pass_and_fail(tmp_path: Path) -> None:
    gt = _make_gt_40()
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(gt.model_dump_json(indent=2), encoding="utf-8")
    out_dir = tmp_path / "out"
    _write_qa(out_dir, _make_qa_rows(gt))

    # Build decisions matching all 40 GT errors + 4 non-errors (1 FP, 3 TN -> P=40/41, R=1.0, FPR=0.25)
    decisions = [
        {
            "error_id": err.error_id,
            "decision": "confirmed_error",
            "result": err.taps.result.value,
            "reason_codes": ["bounce_out_wide_verified"],
        }
        for err in gt.errors
    ] + [
        {"candidate_id": "fp_1", "t_event_s": 500.0, "decision": "confirmed_error", "result": "long",
         "reason_codes": ["bounce_out_long_verified"]},
        {"candidate_id": "tn_1", "t_event_s": 510.0, "decision": "rejected_non_error"},
        {"candidate_id": "tn_2", "t_event_s": 520.0, "decision": "rejected_non_error"},
        {"candidate_id": "tn_3", "t_event_s": 530.0, "decision": "rejected_non_error"},
    ]
    (out_dir / "error_decisions.json").write_text(json.dumps(decisions), encoding="utf-8")

    # Without thresholds -> evaluated, passed=None, gate_status stays pass
    rc_eval = eval_main([str(gt_path), str(out_dir)])
    assert rc_eval == 0
    rep_eval = json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))
    assert rep_eval["gate_status"] == "pass"
    assert rep_eval["criteria"]["error_detection"]["status"] == "evaluated"
    assert rep_eval["criteria"]["error_detection"]["passed"] is None
    assert rep_eval["criteria"]["error_detection"]["source"] == "error_decisions.json"

    # Passing thresholds -> rc=0, status="pass"
    rc_pass = eval_main([
        str(gt_path), str(out_dir),
        "--min-precision", "0.95",
        "--min-recall", "0.95",
        "--max-fpr", "0.30",
    ])
    assert rc_pass == 0
    rep_pass = json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))
    assert rep_pass["gate_status"] == "pass"
    assert rep_pass["criteria"]["error_detection"]["status"] == "pass"
    assert rep_pass["criteria"]["error_detection"]["passed"] is True

    # Failing max-fpr -> rc=1, gate_status="fail"
    rc_fail = eval_main([
        str(gt_path), str(out_dir),
        "--min-precision", "0.95",
        "--max-fpr", "0.10",
    ])
    assert rc_fail == 1
    rep_fail = json.loads((out_dir / "eval_report.json").read_text(encoding="utf-8"))
    assert rep_fail["gate_status"] == "fail"
    assert rep_fail["criteria"]["error_detection"]["status"] == "fail"
    assert rep_fail["criteria"]["error_detection"]["passed"] is False


def test_html_error_detection_card_xss_and_40_rows(tmp_path: Path) -> None:
    gt = _make_gt_40()
    _write_qa(tmp_path, _make_qa_rows(gt))
    decisions = [
        {
            "error_id": err.error_id,
            "decision": "confirmed_error",
            "result": err.taps.result.value,
            "reason_codes": ["bounce_out_wide_verified"],
        }
        for err in gt.errors
    ]
    report = evaluate_acceptance(gt, tmp_path, decisions=decisions, min_precision=0.9)
    # Inject XSS payload into error_detection section to verify escaping
    report["criteria"]["error_detection"]["failures"] = ['<script>alert("det")</script>']
    report["criteria"]["error_detection"]["error_type_confusion"]['<img src=x onerror=1>'] = {
        '<b>bad</b>': 1
    }

    out_html = tmp_path / "eval_qa.html"
    generate_qa_checklist_html(report, gt, out_html)
    content = out_html.read_text(encoding="utf-8")

    # Still exactly 40 .qa-row elements
    assert content.count('class="qa-row"') == 40
    # Error detection summary card & confusion matrix rendered
    assert "Error Detection" in content
    assert "Error Detection Confusion Matrix" in content
    assert "cm-table" in content
    # XSS payloads escaped
    assert '<script>alert("det")</script>' not in content
    assert "&lt;script&gt;alert(&quot;det&quot;)&lt;/script&gt;" in content
    assert "<img src=x onerror=1>" not in content
    assert "&lt;img src=x onerror=1&gt;" in content
    assert "<b>bad</b>" not in content
    assert "&lt;b&gt;bad&lt;/b&gt;" in content


def test_html_no_error_detection_card_when_skipped(tmp_path: Path) -> None:
    gt = _make_gt_40()
    _write_qa(tmp_path, _make_qa_rows(gt))
    report = evaluate_acceptance(gt, tmp_path)
    assert report["criteria"]["error_detection"]["status"] == "skipped"

    out_html = tmp_path / "eval_qa.html"
    generate_qa_checklist_html(report, gt, out_html)
    content = out_html.read_text(encoding="utf-8")
    assert content.count('class="qa-row"') == 40
    assert "Error Detection Confusion Matrix" not in content

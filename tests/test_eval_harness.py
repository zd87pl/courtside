"""Tests for courtside.eval_harness (Section 6 acceptance harness & QA HTML)."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from courtside.eval_harness import (
    SEVEN_TAPS,
    evaluate_acceptance,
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

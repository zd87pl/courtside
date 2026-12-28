"""End-to-end integration tests wiring Wave 1 modules across the Courtside pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import courtside.analyze as analyze_mod
import courtside.tracking as tracking_pkg
from courtside.eval_harness import evaluate_error_detection
from courtside.pose import FramePose, L_ANK, L_HIP, L_KNE, L_SHO, L_WRI, R_ANK, R_HIP, R_KNE, R_SHO, R_WRI
from courtside.schema import ClipAnalysis, Stroke
from courtside.tenniserror_schema import (
    CLIP_FLAG_REASONS,
    ChartedErrorInput,
    ChartedMatchManifest,
    TennisError7Tap,
    TrackedPlayerProfile,
    make_measured,
)
from courtside.tracking import (
    CourtCalibration,
    ErrorCandidate,
    ErrorDecision,
    ErrorEvidence,
    PersonDetection,
    build_7tap_measurement,
    default_decision_model,
    detect_court_calibration,
    run_gpu_tracking,
)
from courtside.tracking.ball_tracker import BallEvent, BallObservation, CallableBallBackend
from courtside.tracking.measurements import _estimate_ball_received
from courtside.vlm import GenStats, verify_candidate_with_vlm


def _empty_taps() -> TennisError7Tap:
    return TennisError7Tap(
        ball_received=make_measured(None, source="manual_chart"),
        court_zone=make_measured(None, source="manual_chart"),
        runway=make_measured(None, source="manual_chart"),
        wing=make_measured(None, source="manual_chart"),
        strike_zone=make_measured(None, source="manual_chart"),
        return_of_serve=make_measured(None, source="manual_chart"),
        result=make_measured(None, source="manual_chart"),
    )


def _make_manifest(
    errors: list[ChartedErrorInput],
    *,
    handedness: str = "right",
    metadata: dict | None = None,
) -> ChartedMatchManifest:
    return ChartedMatchManifest(
        match_id="m_int",
        video_filename="match.mp4",
        tracked_player=TrackedPlayerProfile(
            player_id="p1",
            player_name="Alex Rivera",
            shirt_color="red",
            shorts_color="white",
            headwear="no hat",
            handedness=handedness,  # type: ignore[arg-type]
            opponent_shirt_color="blue",
            opponent_headwear="no hat",
        ),
        expected_error_count=len(errors),
        errors=errors,
        metadata=metadata or {},
    )


def _make_pose_kpts(
    cx: float,
    *,
    shoulder_half_w: float = 22.0,
    l_sho_x: float | None = None,
    r_sho_x: float | None = None,
    sho_y: float = 155.0,
    hip_y: float = 212.0,
    kne_y: float = 260.0,
    ank_y: float = 305.0,
    facing_camera: bool = False,
) -> np.ndarray:
    k = np.zeros((17, 3), dtype=np.float32)
    k[0] = [cx, sho_y - 30.0, 0.95]
    if l_sho_x is not None and r_sho_x is not None:
        k[L_SHO] = [l_sho_x, sho_y, 0.95]
        k[R_SHO] = [r_sho_x, sho_y, 0.95]
    elif facing_camera:
        k[L_SHO] = [cx + shoulder_half_w, sho_y, 0.95]
        k[R_SHO] = [cx - shoulder_half_w, sho_y, 0.95]
    else:
        k[L_SHO] = [cx - shoulder_half_w, sho_y, 0.95]
        k[R_SHO] = [cx + shoulder_half_w, sho_y, 0.95]
    k[L_HIP] = [cx - 14.0, hip_y, 0.95]
    k[R_HIP] = [cx + 14.0, hip_y, 0.95]
    k[L_WRI] = [cx - 28.0, sho_y + 40.0, 0.90]
    k[R_WRI] = [cx + 30.0, sho_y + 30.0, 0.90]
    k[L_KNE] = [cx - 14.0, kne_y, 0.95]
    k[R_KNE] = [cx + 14.0, kne_y, 0.95]
    k[L_ANK] = [cx - 14.0, ank_y, 0.95]
    k[R_ANK] = [cx + 14.0, ank_y, 0.95]
    return k


def _make_court_cal(frame_w: int = 640, frame_h: int = 360, *, line_support: float = 0.80) -> CourtCalibration:
    """Build a valid perspective CourtCalibration covering (frame_w, frame_h)."""
    sx = frame_w / 640.0
    sy = frame_h / 360.0
    corners = [
        (160.0 * sx, 40.0 * sy),   # far_left  (0, 0)
        (480.0 * sx, 40.0 * sy),   # far_right (10.97, 0)
        (580.0 * sx, 330.0 * sy),  # near_right (10.97, 23.77)
        (60.0 * sx, 330.0 * sy),   # near_left  (0, 23.77)
    ]
    base = detect_court_calibration(np.zeros((frame_h, frame_w, 3), dtype=np.uint8), manual_corners=corners)
    assert base is not None
    return CourtCalibration(
        H=base.H,
        H_inv=base.H_inv,
        reprojection_score=0.95,
        line_support_score=line_support,
        method="manual_corners",
        uncertainty_m=0.14,
        frame_size=(frame_w, frame_h),
    )


def _court_to_px(cal: CourtCalibration, x_m: float, y_m: float) -> tuple[float, float]:
    pt = cv2.perspectiveTransform(
        np.array([[[float(x_m), float(y_m)]]], dtype=np.float64),
        np.asarray(cal.H_inv, dtype=np.float64),
    )[0, 0]
    return float(pt[0]), float(pt[1])


def _write_two_player_clip(
    clip_path: Path,
    *,
    w: int = 640,
    h: int = 360,
    n_frames: int = 24,
    fps: float = 30.0,
    p1_box: tuple[int, int, int, int] = (280, 45, 360, 120),
    p2_box: tuple[int, int, int, int] = (280, 220, 360, 320),
    p1_shirt_bgr: tuple[int, int, int] = (25, 25, 225),   # red
    p1_shorts_bgr: tuple[int, int, int] = (235, 235, 235),  # white
    p2_shirt_bgr: tuple[int, int, int] = (225, 70, 25),   # blue
    p2_shorts_bgr: tuple[int, int, int] = (25, 25, 25),   # black
) -> None:
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened()
    for _ in range(n_frames):
        frame = np.full((h, w, 3), (45, 95, 45), dtype=np.uint8)
        for (x1, y1, x2, y2), shirt, shorts in (
            (p1_box, p1_shirt_bgr, p1_shorts_bgr),
            (p2_box, p2_shirt_bgr, p2_shorts_bgr),
        ):
            ym = (y1 + y2) // 2
            frame[y1:ym, x1:x2] = shirt
            frame[ym:y2, x1:x2] = shorts
        writer.write(frame)
    writer.release()


# ---------------------------------------------------------------------------
# 1) Tracking package exports
# ---------------------------------------------------------------------------


def test_tracking_package_exports_new_symbols():
    for name in (
        "KinematicStopCandidate",
        "detect_kinematic_stops",
        "detect_rally_continuation",
        "detect_scene_cuts",
        "refine_contact_frame",
        "refine_exit_states",
        "NET_Y_M",
        "compute_bounce_clearance",
        "image_to_court_m",
        "is_valid_homography_geometry",
        "point_in_polygon",
        "project_net_band_polygon",
        "project_player_position",
        "uncertainty_at_point",
        "check_post_event_rally_continuation",
        "DecisionModelConfig",
        "DecisionReasonCode",
        "ErrorCandidate",
        "ErrorDecision",
        "ErrorEvidence",
        "decide_errors",
        "default_decision_model",
        "extract_error_evidence",
        "generate_error_candidates",
        "verify_error_candidate",
    ):
        assert hasattr(tracking_pkg, name), f"missing export: {name}"
        assert name in tracking_pkg.__all__, f"missing in __all__: {name}"


# ---------------------------------------------------------------------------
# 2) measurements.build_7tap_measurement upgrades
# ---------------------------------------------------------------------------


def test_measurements_build_7tap_with_decision_rally_half_and_res_scaling():
    ev = ErrorEvidence(observed_frames=8, observed_coverage=1.0, ball_confidence_mean=0.9)
    cand = ErrorCandidate(candidate_id="c1", source="tracking_bounce", t_event_s=1.0, proposed_result="wide")

    dec_confirm = ErrorDecision(
        candidate_id="c1",
        decision="confirmed_error",
        result="wide",
        confidence=0.93,
        raw_probability=0.93,
        reason_codes=["bounce_out_wide_verified"],
        primary_reason="bounce_out_wide_verified",
        evidence=ev,
        stage1_sources=["tracking_bounce"],
        model_version="test-v1",
    )
    dec_reject = ErrorDecision(
        candidate_id="c1",
        decision="rejected_non_error",
        result=None,
        confidence=0.91,
        raw_probability=0.09,
        reason_codes=["rally_continued_after_shot"],
        primary_reason="rally_continued_after_shot",
        evidence=ev,
        stage1_sources=["tracking_bounce"],
        model_version="test-v1",
    )

    # error_decision overrides bounce_call cleanly
    taps_ok = build_7tap_measurement(
        error_decision=dec_confirm,
        bounce_call=make_measured("long", source="gpu_cv", confidence=0.8),
    )
    assert taps_ok.result.value == "wide"
    assert taps_ok.result.uncertain is False

    taps_rej = build_7tap_measurement(error_decision=dec_reject)
    assert taps_rej.result.value is None
    assert taps_rej.result.uncertain is True
    assert taps_rej.result.reason == "rejected_non_error:rally_continued_after_shot"

    # rally_continued=True when error_decision is None
    taps_cont = build_7tap_measurement(
        bounce_call=make_measured("out_wide", source="gpu_cv", confidence=0.9),
        rally_continued=True,
    )
    assert taps_cont.result.value is None
    assert taps_cont.result.uncertain is True
    assert taps_cont.result.reason == "rally_continued_after_shot"

    # Legacy behavior preserved when new kwargs are all None
    taps_legacy = build_7tap_measurement(
        bounce_call=make_measured("out_long", source="gpu_cv", confidence=0.85),
    )
    assert taps_legacy.result.value == "long"
    assert taps_legacy.result.uncertain is False

    # player_half overrides sideways/flipped L_SHO.x >= R_SHO.x ordering
    pose_near_flipped = FramePose(
        kpts=_make_pose_kpts(307.5, l_sho_x=315.0, r_sho_x=300.0),
        bbox=(280, 120, 340, 310),
    )
    ball_right = BallObservation(frame_idx=5, t_s=0.17, state="observed", x_px=380.0, y_px=180.0, confidence=0.9)
    taps_near = build_7tap_measurement(
        contact_pose=pose_near_flipped,
        contact_ball_obs=ball_right,
        handedness="right",
        player_half="near",
    )
    assert taps_near.wing.value == "FH" and not taps_near.wing.uncertain

    pose_far_flipped = FramePose(
        kpts=_make_pose_kpts(307.5, l_sho_x=300.0, r_sho_x=315.0),
        bbox=(280, 120, 340, 310),
    )
    ball_left = BallObservation(frame_idx=5, t_s=0.17, state="observed", x_px=240.0, y_px=180.0, confidence=0.9)
    taps_far = build_7tap_measurement(
        contact_pose=pose_far_flipped,
        contact_ball_obs=ball_left,
        handedness="right",
        player_half="far",
    )
    assert taps_far.wing.value == "FH" and not taps_far.wing.uncertain

    # Narrow shoulder width abstains at 1080p (< 12 px) but passes at 360p (< 4 px)
    pose_narrow = FramePose(
        kpts=_make_pose_kpts(304.0, l_sho_x=300.0, r_sho_x=308.0),  # width = 8 px
        bbox=(290, 120, 320, 310),
    )
    taps_1080 = build_7tap_measurement(
        contact_pose=pose_narrow,
        contact_ball_obs=ball_right,
        handedness="right",
        player_half="near",
        frame_height=1080,
    )
    assert taps_1080.wing.value is None and taps_1080.wing.uncertain is True

    taps_360 = build_7tap_measurement(
        contact_pose=pose_narrow,
        contact_ball_obs=ball_right,
        handedness="right",
        player_half="near",
        frame_height=360,
    )
    assert taps_360.wing.value == "FH" and taps_360.wing.uncertain is False

    # _estimate_ball_received scales px/s by frame_height / 1080.0
    # Speed = 360 px/s -> slow at 1080p (<= 320? no, normal at 1080p); fast at 360p (>= 300 px/s = 900 * 1/3)!
    incoming_360 = [
        BallObservation(frame_idx=i, t_s=i / 30.0, state="observed", x_px=100.0 + i * 12.0, y_px=180.0, confidence=0.9)
        for i in range(6)
    ]
    recv_360 = _estimate_ball_received(incoming_360, frame_height=360)
    assert recv_360.value == "difficult" and not recv_360.uncertain
    recv_1080 = _estimate_ball_received(incoming_360, frame_height=1080)
    assert recv_1080.value is None and recv_1080.uncertain is True

    # Court-plane m/s preferred when valid court_cal + lateral_displacement_m are supplied
    cal = _make_court_cal(640, 360, line_support=0.80)
    fast_mps_pts = [_court_to_px(cal, 5.0, 2.0 + i * 0.9) for i in range(6)]  # ~27 m/s at 30 fps
    incoming_mps = [
        BallObservation(frame_idx=i, t_s=i / 30.0, state="observed", x_px=x, y_px=y, confidence=0.9)
        for i, (x, y) in enumerate(fast_mps_pts)
    ]
    recv_mps = _estimate_ball_received(
        incoming_mps,
        lateral_displacement_m=1.8,
        court_cal=cal,
        frame_height=360,
    )
    assert recv_mps.value == "difficult" and not recv_mps.uncertain
    assert recv_mps.reason is not None and recv_mps.reason.endswith("_mps")


# ---------------------------------------------------------------------------
# 3) run_gpu_tracking end-to-end integration tests
# ---------------------------------------------------------------------------


def _make_far_hitter_wide_bounce_setup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    drift_ok: bool = True,
    rally_continued: bool = False,
    static_ball: bool = False,
):
    cal = _make_court_cal(640, 360, line_support=0.85)
    manifest = _make_manifest(
        [
            ChartedErrorInput(
                error_id="err_far_01",
                player_id="p1",
                t_contact_s=5.0,
                t_result_s=5.27,
                taps=_empty_taps(),
            )
        ]
    )
    out_dir = tmp_path / "run"
    # Tracked player P1 stands on FAR half (y_m = 4.0 < 11.885); Opponent P2 stands on NEAR half (y_m = 21.0)
    p1_ank = _court_to_px(cal, 5.5, 4.0)   # ~(320, 72)
    p2_ank = _court_to_px(cal, 5.5, 21.0)  # ~(321, 279)
    # Draw shirt/shorts aligned tightly with each player's shoulder->hip->knee keypoints
    p1_box = (int(p1_ank[0]) - 40, int(p1_ank[1]) - 55, int(p1_ank[0]) + 40, int(p1_ank[1]) - 5)
    p2_box = (int(p2_ank[0]) - 40, int(p2_ank[1]) - 55, int(p2_ank[0]) + 40, int(p2_ank[1]) - 5)
    _write_two_player_clip(
        out_dir / "error_clips" / "err_far_01.mp4",
        n_frames=20,
        fps=30.0,
        p1_box=p1_box,
        p2_box=p2_box,
    )

    k1 = _make_pose_kpts(
        p1_ank[0],
        sho_y=p1_ank[1] - 50.0,
        hip_y=p1_ank[1] - 28.0,
        kne_y=p1_ank[1] - 14.0,
        ank_y=p1_ank[1],
        facing_camera=True,
    )
    k2 = _make_pose_kpts(
        p2_ank[0],
        sho_y=p2_ank[1] - 50.0,
        hip_y=p2_ank[1] - 28.0,
        kne_y=p2_ank[1] - 14.0,
        ank_y=p2_ank[1],
        facing_camera=False,
    )

    def _fake_players(frames, **kwargs):
        dets: list[PersonDetection] = []
        for idx in range(len(frames)):
            dets.append(
                PersonDetection(
                    frame_idx=idx,
                    t_s=idx / 30.0,
                    bbox=(float(p1_box[0]), float(p1_box[1]) - 10.0, float(p1_box[2]), float(p1_ank[1]) + 5.0),
                    confidence=0.95,
                    kpts=k1,
                    track_id=1,
                )
            )
            dets.append(
                PersonDetection(
                    frame_idx=idx,
                    t_s=idx / 30.0,
                    bbox=(float(p2_box[0]), float(p2_box[1]) - 10.0, float(p2_box[2]), float(p2_ank[1]) + 5.0),
                    confidence=0.95,
                    kpts=k2,
                    track_id=2,
                )
            )
        return dets

    # Bounce apex at frame 10 -> near-half court point clearly OUT WIDE (x_m = 11.2 > 9.60, y_m = 18.0 > 11.885)
    bx_px, by_px = _court_to_px(cal, 11.2, 18.0)

    def _ball_fn(_frames, idx):
        if static_ball:
            return [(320.0, 180.0, 0.90)]
        if rally_continued:
            # Smooth parabola rising back across the net plane toward the far hitter
            y = by_px - 1.5 * (idx - 10) ** 2
            x = bx_px + (idx - 10) * 6.0
            return [(x, y, 0.92)]
        # Clean out-wide bounce that stays deep/wide on near half (never crosses back over net)
        if idx <= 10:
            y = by_px - 1.0 * (10 - idx) ** 2
            x = bx_px + (idx - 10) * 6.0
            return [(x, y, 0.92)]
        y = by_px - 0.65 * (idx - 10) ** 2
        x = bx_px + (idx - 10) * 6.0
        return [(x, y, 0.92)]

    monkeypatch.setattr("courtside.tracking.detect_court_calibration", lambda *_a, **_kw: cal)
    monkeypatch.setattr(
        "courtside.tracking.verify_calibration_drift",
        lambda *_a, **_kw: {
            "ok": drift_ok,
            "reason": "ok" if drift_ok else "camera_drift_detected",
            "start_score": 0.85,
            "mid_score": 0.85 if drift_ok else 0.15,
            "end_score": 0.85 if drift_ok else 0.15,
            "min_score": 0.85 if drift_ok else 0.15,
            "max_drift": 0.0 if drift_ok else 0.70,
        },
    )
    monkeypatch.setattr("courtside.tracking.detect_court_players", _fake_players)
    return manifest, out_dir, CallableBallBackend(_ball_fn, name="syn_wide")


def test_run_gpu_tracking_far_half_dynamic_target_and_error_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    manifest, out_dir, backend = _make_far_hitter_wide_bounce_setup(tmp_path, monkeypatch, drift_ok=True)
    res = run_gpu_tracking(
        manifest,
        tmp_path / "match.mp4",
        out_dir,
        device="cpu",
        ball_backend=backend,
        pre_shot_s=0.10,
    )
    assert res["tracked_count"] == res["expected_error_count"] == 1
    assert len(res["error_decisions"]) == 1

    doc = json.loads((out_dir / "tracking" / "err_far_01.json").read_text())
    assert doc["target_half"] == "near"
    assert doc["clip_start_s"] == pytest.approx(4.9)
    assert "t_contact_refined" in doc
    assert "rally_continuation" in doc
    assert "point_context" in doc
    assert "kinematic_stops" in doc
    assert doc["error_decision"]["decision"] == "confirmed_error"
    assert doc["error_decision"]["result"] == "wide"
    assert doc["measured_taps"]["result"]["value"] == "wide"
    assert doc["measured_taps"]["result"]["uncertain"] is False
    assert doc["error_decision"]["error_id"] == "err_far_01"
    # Absolute timestamp exported cleanly for eval_harness matching
    assert doc["error_decision"]["t_event_s"] > 4.9


def test_run_gpu_tracking_drift_false_and_rally_continued_and_static_suppression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # Case A: drift_ok=False -> uncertain (camera_drift_detected)
    m_drift, out_drift, b_drift = _make_far_hitter_wide_bounce_setup(tmp_path / "drift", monkeypatch, drift_ok=False)
    res_drift = run_gpu_tracking(m_drift, tmp_path / "match.mp4", out_drift, device="cpu", ball_backend=b_drift, pre_shot_s=0.10)
    assert res_drift["tracked_count"] == 1
    doc_drift = json.loads((out_drift / "tracking" / "err_far_01.json").read_text())
    assert doc_drift["error_decision"]["decision"] == "uncertain"
    assert "camera_drift_detected" in doc_drift["error_decision"]["reason_codes"]
    assert doc_drift["measured_taps"]["result"]["value"] is None
    assert doc_drift["measured_taps"]["result"]["uncertain"] is True

    # Case B: rally_continued=True -> rejected_non_error, zero drops/substitutions
    m_cont, out_cont, b_cont = _make_far_hitter_wide_bounce_setup(
        tmp_path / "cont", monkeypatch, drift_ok=True, rally_continued=True
    )
    res_cont = run_gpu_tracking(m_cont, tmp_path / "match.mp4", out_cont, device="cpu", ball_backend=b_cont, pre_shot_s=0.10)
    assert res_cont["tracked_count"] == res_cont["expected_error_count"] == 1
    doc_cont = json.loads((out_cont / "tracking" / "err_far_01.json").read_text())
    assert doc_cont["rally_continuation"]["continued"] is True
    assert doc_cont["error_decision"]["decision"] == "rejected_non_error"
    assert "rally_continued_after_shot" in doc_cont["error_decision"]["reason_codes"]
    assert doc_cont["measured_taps"]["result"]["value"] is None
    assert doc_cont["measured_taps"]["result"]["uncertain"] is True

    # Case C: stationary distractor suppressed by refine_exit_states
    m_stat, out_stat, b_stat = _make_far_hitter_wide_bounce_setup(
        tmp_path / "stat", monkeypatch, drift_ok=True, static_ball=True
    )
    run_gpu_tracking(m_stat, tmp_path / "match.mp4", out_stat, device="cpu", ball_backend=b_stat, pre_shot_s=0.10)
    doc_stat = json.loads((out_stat / "tracking" / "err_far_01.json").read_text())
    assert doc_stat["ball_events"] == []
    assert all(o["state"] != "observed" for o in doc_stat["ball_observations"])
    assert doc_stat["error_decision"]["decision"] != "confirmed_error"


def test_run_gpu_tracking_recalibrates_on_scene_cut_between_clips(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cal = _make_court_cal(640, 360, line_support=0.80)
    calls = {"count": 0}

    def _counting_cal(*_a, **_kw):
        calls["count"] += 1
        return cal

    manifest = _make_manifest(
        [
            ChartedErrorInput(error_id="c1", player_id="p1", t_contact_s=2.0, taps=_empty_taps()),
            ChartedErrorInput(error_id="c2", player_id="p1", t_contact_s=6.0, taps=_empty_taps()),
        ]
    )
    out_dir = tmp_path / "cut_run"
    _write_two_player_clip(out_dir / "error_clips" / "c1.mp4", n_frames=8, fps=15.0)
    # Distinct bright blue background forces a scene cut between clip 1 and clip 2
    p2_path = out_dir / "error_clips" / "c2.mp4"
    p2_path.parent.mkdir(parents=True, exist_ok=True)
    wr = cv2.VideoWriter(str(p2_path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
    for _ in range(8):
        wr.write(np.full((360, 640, 3), (220, 180, 100), dtype=np.uint8))
    wr.release()

    monkeypatch.setattr("courtside.tracking.detect_court_calibration", _counting_cal)
    monkeypatch.setattr("courtside.tracking.verify_calibration_drift", lambda *_a, **_kw: {"ok": True, "reason": "ok"})
    monkeypatch.setattr("courtside.tracking.detect_court_players", lambda *_a, **_kw: [])

    run_gpu_tracking(
        manifest,
        tmp_path / "match.mp4",
        out_dir,
        device="cpu",
        ball_backend=CallableBallBackend(lambda _f, _i: [], name="empty"),
    )
    assert calls["count"] == 2


# ---------------------------------------------------------------------------
# 4) vlm.verify_candidate_with_vlm
# ---------------------------------------------------------------------------


class _FakeVLM:
    def __init__(self, reply: str | Exception):
        self.reply = reply
        self.calls: list[dict] = []

    def generate(self, prompt, images=None, max_tokens=256, temperature=0.0, json_schema=None):
        self.calls.append({"prompt": prompt, "images": list(images or []), "max_tokens": max_tokens})
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply, GenStats()


def test_vlm_verify_candidate_with_vlm():
    imgs = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(12)]
    info = {"candidate_id": "cand_1", "t_event_s": 4.2, "proposed_result": "wide"}

    # Error verdict + think block + markdown fence + subsampling to max_frames=8
    vlm_err = _FakeVLM(
        '<think>checking bounce</think>\n```json\n'
        '{"verdict": "error", "confidence": 0.87, "rally_continued": false, '
        '"suggested_result": "out_wide", "reason": "clearly outside sideline"}\n```'
    )
    out = verify_candidate_with_vlm(vlm_err, imgs, info, max_frames=8)
    assert out == {
        "verdict": "error",
        "confidence": pytest.approx(0.87),
        "rally_continued": False,
        "suggested_result": "wide",
        "reason": "clearly outside sideline",
    }
    assert len(vlm_err.calls) == 1
    assert len(vlm_err.calls[0]["images"]) == 8

    # Non-error + rally_continued
    vlm_cont = _FakeVLM(
        '{"verdict": "non_error", "confidence": 0.9, "rally_continued": true, '
        '"suggested_result": null, "reason": "opponent hit it back"}'
    )
    out_cont = verify_candidate_with_vlm(vlm_cont, imgs[:4], info)
    assert out_cont is not None
    assert out_cont["verdict"] == "non_error"
    assert out_cont["rally_continued"] is True
    assert out_cont["suggested_result"] is None

    # Graceful None on malformed JSON, exception, vlm=None, empty frames
    assert verify_candidate_with_vlm(_FakeVLM("not json at all"), imgs[:2], info) is None
    assert verify_candidate_with_vlm(_FakeVLM('{"verdict": "maybe", "confidence": 0.5}'), imgs[:2], info) is None
    assert verify_candidate_with_vlm(_FakeVLM(RuntimeError("boom")), imgs[:2], info) is None
    assert verify_candidate_with_vlm(None, imgs[:2], info) is None
    assert verify_candidate_with_vlm(vlm_err, [], info) is None


# ---------------------------------------------------------------------------
# 5) analyze._attach_chart decision surfacing & QA mapping
# ---------------------------------------------------------------------------


def test_attach_chart_surfaces_decisions_and_qa_flags_without_mutating_taps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    video = tmp_path / "match.mp4"
    video.write_bytes(b"fake")
    dm_path = tmp_path / "decision_model.json"
    default_decision_model().save_json(dm_path)

    orig_taps = TennisError7Tap(
        ball_received=make_measured("normal", source="manual_chart"),
        court_zone=make_measured(2, source="manual_chart"),
        runway=make_measured("B", source="manual_chart"),
        wing=make_measured("FH", source="manual_chart"),
        strike_zone=make_measured(3, source="manual_chart"),
        return_of_serve=make_measured(False, source="manual_chart"),
        result=make_measured("wide", source="manual_chart"),
    )
    manifest = _make_manifest(
        [
            ChartedErrorInput(error_id="err_01", player_id="p1", t_contact_s=1.0, t_result_s=2.0, taps=orig_taps),
            ChartedErrorInput(error_id="err_02", player_id="p1", t_contact_s=5.0, t_result_s=6.0, taps=orig_taps),
        ]
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")

    captured: dict = {}

    def _fake_run(m, v, out_dir, **kwargs):
        captured["kwargs"] = kwargs
        tr_dir = Path(out_dir) / "tracking"
        tr_dir.mkdir(parents=True, exist_ok=True)
        (tr_dir / "err_01.json").write_text(
            json.dumps(
                {
                    "error_id": "err_01",
                    "measured_taps": {"result": {"value": None, "uncertain": True, "source": "gpu_cv"}},
                    "error_decision": {
                        "candidate_id": "err_01",
                        "error_id": "err_01",
                        "decision": "rejected_non_error",
                        "result": None,
                        "reason_codes": ["rally_continued_after_shot"],
                        "primary_reason": "rally_continued_after_shot",
                    },
                }
            )
        )
        (tr_dir / "err_02.json").write_text(
            json.dumps(
                {
                    "error_id": "err_02",
                    "measured_taps": {"result": {"value": None, "uncertain": True, "source": "gpu_cv"}},
                    "error_decision": {
                        "candidate_id": "err_02",
                        "error_id": "err_02",
                        "decision": "uncertain",
                        "result": None,
                        "reason_codes": ["ball_occluded_at_event"],
                        "primary_reason": "ball_occluded_at_event",
                    },
                }
            )
        )
        return {}

    monkeypatch.setattr("courtside.analyze.require_tools", lambda: None)
    monkeypatch.setattr("courtside.analyze.probe_duration", lambda _p: 20.0)
    monkeypatch.setattr("courtside.analyze.probe_resolution", lambda _p: (1920, 1080))
    monkeypatch.setattr(
        "courtside.clips.cut_manifest_clips",
        lambda m, *_a, **_kw: [{"taps": e.taps.model_dump(mode="json")} for e in m.errors],
    )
    monkeypatch.setattr("courtside.tracking.run_gpu_tracking", _fake_run)
    monkeypatch.setattr("courtside.analyze.write_html_report", lambda d, _doc: Path(d) / "report.html")

    out_dir = tmp_path / "out"
    rc = analyze_mod.main(
        [
            str(video),
            "--attach-chart", str(manifest_path),
            "--gpu-track",
            "--decision-model", str(dm_path),
            "--out", str(out_dir),
        ]
    )
    assert rc == 0
    assert captured["kwargs"]["decision_model_path"] == dm_path.resolve()

    session = json.loads((out_dir / "session.json").read_text())
    entries = session["error_clips"]
    assert len(entries) == 2
    for entry in entries:
        # Immutable manifest taps preserved verbatim, zero substitution
        assert entry["taps"]["result"]["value"] == "wide"
        assert entry["substituted"] is False
        assert "error_decision" in entry
        assert "tracking_measured_taps" in entry
        for r in entry["qa_reasons"]:
            assert r in CLIP_FLAG_REASONS

    assert "other" in entries[0]["qa_reasons"]
    assert "rally_continued_after_shot" in entries[0]["qa_notes"]
    assert "ball_occluded_at_result" in entries[1]["qa_reasons"]
    assert "ball_occluded_at_event" in entries[1]["qa_notes"]


# ---------------------------------------------------------------------------
# 6) analyze.verify_session_errors + eval_harness precision/recall >= 0.90
# ---------------------------------------------------------------------------


def _obs_window(t_center: float, *, n: int = 9, fps: float = 30.0, occluded_center: bool = False) -> list[BallObservation]:
    out: list[BallObservation] = []
    half = n // 2
    for k in range(-half, half + 1):
        t = t_center + k / fps
        fidx = int(round(t * fps))
        if occluded_center and k == 0:
            out.append(BallObservation(frame_idx=fidx, t_s=t, state="occluded", source="syn"))
        else:
            out.append(BallObservation(frame_idx=fidx, t_s=t, state="observed", x_px=300.0 + k * 5.0, y_px=180.0, confidence=0.9, source="syn"))
    return out


def test_analyze_verify_session_errors_and_eval_harness_gates(tmp_path: Path):
    cal = _make_court_cal(640, 360, line_support=0.85)
    ball_obs: list[BallObservation] = []
    ball_events: list[BallEvent] = []
    vlm_strokes: list[Stroke] = []
    serve_rows: list[dict] = []
    clearances: dict = {}
    continuations: dict = {}
    target_halves: dict = {}
    frames_by_cand: dict = {}
    gt_labels: dict[str, dict] = {}
    initial_session_errors: list[dict] = []

    # 10 true confirmed errors (including 3 tracking-only errors VLM completely missed!)
    for i in range(10):
        t_s = 10.0 + i * 3.0
        fidx = int(round(t_s * 30.0))
        ball_obs.extend(_obs_window(t_s))
        if i % 2 == 0:
            ev = BallEvent(
                kind="bounce_candidate",
                frame_idx=fidx,
                t_s=t_s,
                x_px=500.0,
                y_px=240.0,
                x_m=11.0,
                y_m=18.0,
                confidence=0.92,
                kinematics={"observed_frames_window": 9, "max_gap_window": 0},
            )
            cid = f"tracking_bounce_{fidx}"
            clearances[cid] = {
                "signed_clearance_m": -1.2,
                "abs_clearance_m": 1.2,
                "on_target_half": True,
                "candidate_result": "wide",
                "uncertainty_m": 0.14,
            }
            target_halves[cid] = "near"
            gt_type = "wide"
        else:
            ev = BallEvent(
                kind="net_contact_candidate",
                frame_idx=fidx,
                t_s=t_s,
                x_px=320.0,
                y_px=150.0,
                x_m=5.5,
                y_m=11.9,
                confidence=0.90,
                kinematics={
                    "in_net_band": True,
                    "speed_drop_ratio": 0.25,
                    "downward_deflection": True,
                    "post_drop_frames": 3,
                    "observed_frames_window": 9,
                    "max_gap_window": 0,
                },
            )
            cid = f"tracking_net_{fidx}"
            gt_type = "net"
        ball_events.append(ev)
        gt_labels[cid] = {"gt_label": "error", "gt_error_type": gt_type}
        if i >= 3:
            # VLM sees errors 3..9; misses 0..2 completely!
            vlm_strokes.append(
                Stroke(
                    t_s=t_s,
                    player="near",
                    stroke="forehand",
                    outcome="out_wide" if gt_type == "wide" else "net",
                    outcome_confidence="high",
                )
            )
            initial_session_errors.append({"id": f"vlm_err_{i}", "t_s": t_s})

    # 1 double fault (serve 2) VLM missed
    serve_rows.append({"serve_id": "df_01", "t_s": 42.0, "double_fault": True, "serve_number": 2})
    ball_obs.extend(_obs_window(42.0))
    gt_labels["df_01"] = {"gt_label": "error", "gt_error_type": "double_fault"}

    # 5 in-bounds bounces wrongly claimed as errors by VLM (must be rejected_non_error)
    for j in range(5):
        t_s = 50.0 + j * 3.0
        fidx = int(round(t_s * 30.0))
        ball_obs.extend(_obs_window(t_s))
        cid = f"tracking_bounce_{fidx}"
        ball_events.append(
            BallEvent(
                kind="bounce_candidate",
                frame_idx=fidx,
                t_s=t_s,
                x_px=320.0,
                y_px=240.0,
                x_m=5.5,
                y_m=18.0,
                confidence=0.90,
                kinematics={"observed_frames_window": 9, "max_gap_window": 0},
            )
        )
        clearances[cid] = {
            "signed_clearance_m": 1.5,
            "abs_clearance_m": 1.5,
            "on_target_half": True,
            "candidate_result": "in",
            "uncertainty_m": 0.14,
        }
        target_halves[cid] = "near"
        vlm_strokes.append(Stroke(t_s=t_s, player="near", stroke="backhand", outcome="out_long", outcome_confidence="medium"))
        initial_session_errors.append({"id": f"vlm_in_{j}", "t_s": t_s})
        gt_labels[cid] = {"gt_label": "non_error", "gt_error_type": "non_error"}

    # 3 pure VLM hallucinations with clean tracking coverage and NO physical event
    for k in range(3):
        t_s = 70.0 + k * 3.0
        ball_obs.extend(_obs_window(t_s))
        vlm_strokes.append(Stroke(t_s=t_s, player="near", stroke="forehand", outcome="out_wide", outcome_confidence="low"))
        initial_session_errors.append({"id": f"vlm_hall_{k}", "t_s": t_s})
        gt_labels[f"vlm_proposal_{len(vlm_strokes) - 1}"] = {"gt_label": "non_error", "gt_error_type": "non_error"}

    # 2 rally-continued bounces (must be rejected_non_error)
    for m in range(2):
        t_s = 82.0 + m * 3.0
        fidx = int(round(t_s * 30.0))
        ball_obs.extend(_obs_window(t_s))
        cid = f"tracking_bounce_{fidx}"
        ball_events.append(
            BallEvent(
                kind="bounce_candidate",
                frame_idx=fidx,
                t_s=t_s,
                x_px=500.0,
                y_px=240.0,
                x_m=11.0,
                y_m=18.0,
                confidence=0.90,
                kinematics={"observed_frames_window": 9, "max_gap_window": 0},
            )
        )
        clearances[cid] = {
            "signed_clearance_m": -1.2,
            "abs_clearance_m": 1.2,
            "on_target_half": True,
            "candidate_result": "wide",
            "uncertainty_m": 0.14,
        }
        target_halves[cid] = "near"
        continuations[cid] = {"continued": True, "continuation_frames": 4, "net_crossed_back": True}
        gt_labels[cid] = {"gt_label": "non_error", "gt_error_type": "non_error"}

    # 1 occluded VLM-only candidate (must be uncertain, NOT invented and NOT rejected!)
    t_occ = 92.0
    ball_obs.extend(_obs_window(t_occ, occluded_center=True))
    vlm_strokes.append(Stroke(t_s=t_occ, player="near", stroke="forehand", outcome="out_wide", outcome_confidence="high"))
    initial_session_errors.append({"id": "vlm_occ", "t_s": t_occ})

    # 1 borderline candidate (in (tau_reject, tau_confirm)) -> tie-breaker VLM called ONLY ONCE!
    t_border = 98.0
    f_border = int(round(t_border * 30.0))
    border_cid = f"tracking_stop_{f_border}"
    ball_obs.extend(_obs_window(t_border))
    # Configure custom threshold slightly above the default kinematic-stop probability so it lands borderline
    from courtside.tracking.error_decision import extract_error_evidence, score_error_probability

    stop_dict = {"frame_idx": f_border, "t_s": t_border, "x_px": 320.0, "y_px": 200.0, "speed_drop_ratio": 0.2, "static_after_frames": 4, "confidence": 0.85, "reason": "abrupt_deceleration_stop"}
    border_cand = ErrorCandidate(
        candidate_id=border_cid,
        source="tracking_stop",
        t_event_s=t_border,
        frame_idx=f_border,
        proposed_result="net",
        metadata={"kinematic_stop": stop_dict},
    )
    border_ev = extract_error_evidence(candidate=border_cand, ball_observations=ball_obs, kinematic_stop=stop_dict, vlm_available=True)
    # Default model: kinematic stop with vlm_available=True, no bounce/net_band -> compute p, put tau_confirm just above p
    base_cfg = default_decision_model()
    p_border = score_error_probability(border_ev, base_cfg)
    assert 0.30 < p_border < 0.78, f"expected borderline probability, got {p_border}"

    frames_by_cand[border_cid] = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(4)]
    tb_vlm = _FakeVLM(
        '{"verdict": "error", "confidence": 0.9, "rally_continued": false, '
        '"suggested_result": "net", "reason": "ball dies in net"}'
    )
    # Pass a tracking-only VLM-missed candidate as vlm_strokes=vlm_strokes plus border stop
    analysis = ClipAnalysis(start_s=0.0, end_s=120.0, rally_summary="test", strokes=vlm_strokes, confidence="high")
    session_doc = {"errors": list(initial_session_errors), "clips": []}

    out_dir = tmp_path / "auto_verify"
    payload = analyze_mod.verify_session_errors(
        out_dir,
        [analysis],
        session_doc,
        ball_events=ball_events,
        kinematic_stops=[stop_dict],
        ball_observations=ball_obs,
        serve_rows=serve_rows,
        court_cal=cal,
        drift_ok=True,
        target_half=target_halves,
        bounce_clearances=clearances,
        rally_continuations=continuations,
        decision_model=base_cfg,
        vlm=tb_vlm,
        frames_by_candidate=frames_by_cand,
    )

    assert (out_dir / "error_decisions.json").is_file()
    assert session_doc["error_verification"]["decisions_relpath"] == "error_decisions.json"
    # Tie-breaker VLM invoked strictly on the single borderline candidate!
    assert len(tb_vlm.calls) == 1

    # Check specific decisions
    by_id = {d["candidate_id"]: d for d in payload["decisions"]}
    # Tracking-only errors VLM missed were confirmed and appended to session_doc["errors"]!
    assert by_id[f"tracking_bounce_{int(round(10.0 * 30.0))}"]["decision"] == "confirmed_error"
    assert by_id["df_01"]["decision"] == "confirmed_error"
    assert session_doc["error_verification"]["tracking_only_added"] >= 4

    # Check occluded VLM-only candidate is uncertain
    occ_dec = next(d for d in payload["decisions"] if d["t_event_s"] == pytest.approx(t_occ))
    assert occ_dec["decision"] == "uncertain"
    assert "vlm_only_ball_occluded" in occ_dec["reason_codes"]

    # Check hallucinations rejected
    hall_decs = [d for d in payload["decisions"] if d["t_event_s"] in (70.0, 73.0, 76.0)]
    assert len(hall_decs) == 3
    assert all(d["decision"] == "rejected_non_error" for d in hall_decs)
    assert all("vlm_only_uncorroborated_rejected" in d["reason_codes"] for d in hall_decs)

    # Check session_doc["errors"] received optional verification fields
    for err_entry in session_doc["errors"]:
        assert err_entry["decision"] in ("confirmed_error", "rejected_non_error", "uncertain")
        assert "verification_sources" in err_entry

    # Evaluate output via eval_harness and confirm precision >= 0.90 and recall >= 0.90
    eval_res = evaluate_error_detection(
        payload["decisions"],
        gt_labels=gt_labels,
        min_precision=0.90,
        min_recall=0.90,
        max_fpr=0.10,
    )
    assert eval_res["precision"] >= 0.90
    assert eval_res["recall"] >= 0.90
    assert eval_res["status"] == "pass"

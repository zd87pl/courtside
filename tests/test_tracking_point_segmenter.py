"""Tests for point segmentation, serve/double-fault FSM, and 7-tap honesty."""

from __future__ import annotations

import numpy as np

from courtside.pose import FramePose
from courtside.tracking.ball_tracker import BallObservation
from courtside.tracking.court_geom import detect_court_calibration
from courtside.tracking.measurements import build_7tap_measurement
from courtside.tracking.point_segmenter import (
    PointEventInput,
    classify_live_play_frames,
    detect_serve_direction,
    infer_serve_side,
    is_overhead_serve_pose,
    segment_points,
)


def test_first_serve_fault_then_second_serve_in_then_rally():
    events = [
        PointEventInput(kind="serve", t_s=1.0, player_id="P1", serve_court="deuce", serve_missed=True, intended_direction="wide"),
        PointEventInput(kind="serve", t_s=4.0, player_id="P1", serve_court="deuce", serve_missed=False, intended_direction="body"),
        PointEventInput(kind="stroke", t_s=4.6, player_id="opponent"),  # return of serve!
        PointEventInput(kind="stroke", t_s=5.8, player_id="P1"),        # rally stroke
        PointEventInput(kind="point_end", t_s=7.0, player_id="P1"),
    ]
    res = segment_points(events)
    assert res.first_serve_faults == 1
    assert res.double_faults == 0
    assert res.points_completed == 1
    assert len(res.serves) == 2

    s1, s2 = res.serves
    assert s1.serve_number == 1 and s1.missed.value is True and s1.double_fault is False
    assert s2.serve_number == 2 and s2.missed.value is False and s2.double_fault is False
    assert s2.first_serve_fault_ref == s1.serve_id

    assert len(res.stroke_tags) == 2
    assert res.stroke_tags[0].return_of_serve.value is True
    assert res.stroke_tags[1].return_of_serve.value is False


def test_double_fault_links_to_first_fault_and_ends_point():
    events = [
        PointEventInput(kind="serve", t_s=1.0, player_id="P1", serve_court="ad", serve_missed=True, intended_direction="T"),
        PointEventInput(kind="serve", t_s=4.0, player_id="P1", serve_court="ad", serve_missed=True, intended_direction="wide"),
        # Next serve starts a NEW point (point 2) as 1st serve again!
        PointEventInput(kind="serve", t_s=10.0, player_id="P1", serve_court="deuce", serve_missed=False),
    ]
    res = segment_points(events)
    assert res.first_serve_faults == 1
    assert res.double_faults == 1
    assert res.points_completed == 1
    assert len(res.serves) == 3

    s1, s2, s3 = res.serves
    assert s1.double_fault is False and s1.serve_number == 1
    assert s2.double_fault is True and s2.serve_number == 2
    assert s2.first_serve_fault_ref == s1.serve_id
    assert s3.serve_number == 1 and s3.point_index == 2


def test_ambiguous_serve_and_unknown_point_start_abstain():
    events = [
        # Stroke before any serve -> return_of_serve MUST abstain
        PointEventInput(kind="stroke", t_s=0.5, player_id="P1"),
        # Occluded / ambiguous serve landing -> MUST NOT fabricate fault or DF
        PointEventInput(kind="serve", t_s=2.0, player_id="P1", serve_court="deuce", serve_missed=None, reason="ball_occluded"),
    ]
    res = segment_points(events)
    assert res.double_faults == 0
    assert res.first_serve_faults == 0
    assert res.ambiguous_events == 2
    assert res.stroke_tags[0].return_of_serve.value is None
    assert res.stroke_tags[0].return_of_serve.uncertain is True
    assert res.serves[0].missed.value is None
    assert res.serves[0].missed.uncertain is True
    assert res.serves[0].double_fault is False


def test_live_vs_downtime_and_serve_helpers():
    positions = [
        [(5.0, 22.0), (5.0, 1.0)],   # live: both on court, opposing halves
        [(5.0, 22.0), (5.0, 1.0)],   # downtime: low motion and no observed ball
        [(16.0, 12.0), (15.0, 12.0)],  # downtime: sitting at changeover bench
        [(5.0, 22.0)],               # uncertain: only 1 player visible
    ]
    ball_obs = [
        BallObservation(frame_idx=0, t_s=0.0, state="observed", x_px=100.0, y_px=100.0, confidence=0.9, source="s"),
        BallObservation(frame_idx=1, t_s=0.1, state="lost", source="s"),
        BallObservation(frame_idx=2, t_s=0.2, state="lost", source="s"),
        BallObservation(frame_idx=3, t_s=0.3, state="lost", source="s"),
    ]
    phases = classify_live_play_frames(positions, ball_obs, motion_scores=[0.8, 0.02, 0.05, 0.4])
    assert phases == ["live", "downtime", "downtime", "uncertain"]

    assert infer_serve_side(7.5, 24.0) == "deuce"
    assert infer_serve_side(3.5, 24.0) == "ad"
    assert infer_serve_side(3.5, -0.5) == "deuce"
    assert infer_serve_side(7.5, -0.5) == "ad"

    assert detect_serve_direction(5.6, "deuce", "far") == "T"
    assert detect_serve_direction(2.0, "deuce", "far") == "wide"
    assert detect_serve_direction(3.6, "deuce", "far", receiver_x_m=3.5) == "body"

    assert is_overhead_serve_pose(24.0, ball_y_px=60.0, shoulder_y_px=120.0) is True
    assert is_overhead_serve_pose(15.0, ball_y_px=60.0, shoulder_y_px=120.0) is False


def test_build_7tap_measurement_never_uses_wrist_proxy_and_abstains():
    # Standing pose with clear body lines
    k = np.zeros((17, 3), dtype=np.float32)
    coords = {
        5: (110, 100), 6: (90, 100),
        9: (130, 150), 10: (70, 150),
        11: (108, 160), 12: (92, 160),
        13: (108, 200), 14: (92, 200),
        15: (108, 240), 16: (92, 240),
    }
    for idx, (x, y) in coords.items():
        k[idx] = (x, y, 0.95)
    pose = FramePose(kpts=k, bbox=(65, 90, 135, 250))

    # Occluded ball at contact -> strike_zone MUST be None (NO wrist_proxy!)
    occ = BallObservation(frame_idx=5, t_s=0.5, state="occluded", source="syn")
    taps_occ = build_7tap_measurement(
        contact_pose=pose,
        contact_ball_obs=occ,
        incoming_ball_obs=None,
        court_cal=None,
        handedness="left",
    )
    assert taps_occ.strike_zone.value is None and taps_occ.strike_zone.uncertain is True
    assert "occluded" in (taps_occ.strike_zone.reason or "")
    assert taps_occ.ball_received.value is None and taps_occ.ball_received.uncertain is True
    assert taps_occ.court_zone.value is None and taps_occ.court_zone.uncertain is True
    assert taps_occ.wing.value is None and taps_occ.wing.uncertain is True
    assert taps_occ.return_of_serve.value is None and taps_occ.return_of_serve.uncertain is True
    assert taps_occ.result.value is None and taps_occ.result.uncertain is True

    # Observed ball at chest/waist height to player's left side (image right -> dx > 0)
    # Left-handed player hitting on left side -> FH!
    obs = BallObservation(frame_idx=5, t_s=0.5, state="observed", x_px=135.0, y_px=145.0, confidence=0.9, source="syn")
    cal = detect_court_calibration(None, manual_corners=[(40, 20), (160, 20), (190, 250), (10, 250)])
    taps_obs = build_7tap_measurement(
        contact_pose=pose,
        contact_ball_obs=obs,
        incoming_ball_obs=[],
        court_cal=cal,
        handedness="left",
    )
    assert taps_obs.strike_zone.value == 3 and taps_obs.strike_zone.uncertain is False
    assert taps_obs.wing.value == "FH" and taps_obs.wing.uncertain is False
    assert taps_obs.ball_received.value is None and taps_obs.ball_received.uncertain is True

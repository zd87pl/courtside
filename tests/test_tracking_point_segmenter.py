"""Tests for point segmentation, serve/double-fault FSM, and 7-tap honesty."""

from __future__ import annotations

import numpy as np

from courtside.pose import FramePose
from courtside.tracking.ball_tracker import BallObservation
from courtside.tracking.court_geom import detect_court_calibration
from courtside.tracking.measurements import build_7tap_measurement
from courtside.tracking.point_segmenter import (
    PointEventInput,
    PointStateMachine,
    check_post_event_rally_continuation,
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


def test_let_serve_replays_current_serve_without_fault_or_advance():
    fsm = PointStateMachine()
    fsm.process(PointEventInput(kind="serve", t_s=1.0, player_id="P1", serve_court="deuce", outcome="let"))
    assert fsm.state == "FIRST_SERVE"
    assert fsm.result.first_serve_faults == 0
    assert fsm.result.double_faults == 0
    assert fsm.result.points_completed == 0
    assert fsm.result.lets_replayed == 1
    assert fsm.result.serves == []

    # Replayed 1st serve faults -> SECOND_SERVE
    fsm.process(PointEventInput(kind="serve", t_s=4.0, player_id="P1", serve_court="deuce", serve_missed=True))
    assert fsm.state == "SECOND_SERVE"
    assert fsm.result.first_serve_faults == 1

    # Let on 2nd serve stays on SECOND_SERVE
    fsm.process(PointEventInput(kind="serve", t_s=7.0, player_id="P1", serve_court="deuce", is_let=True))
    assert fsm.state == "SECOND_SERVE"
    assert fsm.result.double_faults == 0
    assert fsm.result.lets_replayed == 2
    assert fsm.result.points_completed == 0

    # Replayed 2nd serve faults -> double fault linked to 1st fault
    fsm.process(PointEventInput(kind="serve", t_s=10.0, player_id="P1", serve_court="deuce", serve_missed=True))
    assert fsm.result.double_faults == 1
    assert fsm.result.points_completed == 1
    assert fsm.result.serves[1].double_fault is True
    assert fsm.result.serves[1].first_serve_fault_ref == fsm.result.serves[0].serve_id


def test_serve_debounce_ignores_duplicate_triggers():
    events = [
        PointEventInput(kind="serve", t_s=1.0, player_id="P1", serve_court="deuce", serve_missed=True),
        # Duplicate trigger 0.8s later (< 2.0s debounce) must NOT trigger a double fault!
        PointEventInput(kind="serve", t_s=1.8, player_id="P1", serve_court="deuce", serve_missed=True),
        # Real 2nd serve 3.5s after 1st serve -> IN
        PointEventInput(kind="serve", t_s=4.5, player_id="P1", serve_court="deuce", serve_missed=False),
    ]
    res = segment_points(events, min_serve_debounce_s=2.0)
    assert res.debounced_serves == 1
    assert res.first_serve_faults == 1
    assert res.double_faults == 0
    assert len(res.serves) == 2
    assert res.serves[1].serve_number == 2 and res.serves[1].missed.value is False


def test_ambiguous_first_serve_guard_prevents_silent_mislabeling():
    fsm = PointStateMachine()
    fsm.process(
        PointEventInput(
            kind="serve",
            t_s=1.0,
            player_id="P1",
            serve_court="deuce",
            serve_missed=None,
            reason="ball_occluded",
        )
    )
    assert fsm.state == "UNKNOWN_SERVE"
    assert fsm.ambiguous_first_serve is True
    assert fsm.result.ambiguous_events == 1

    # Subsequent fault MUST record ambiguity instead of silently counting a clean 1st fault or DF
    fsm.process(
        PointEventInput(
            kind="serve",
            t_s=4.5,
            player_id="P1",
            serve_court="deuce",
            serve_missed=True,
        )
    )
    assert fsm.result.first_serve_faults == 0
    assert fsm.result.double_faults == 0
    assert fsm.result.ambiguous_events == 2
    assert fsm.result.serves[1].missed.value is None
    assert fsm.result.serves[1].missed.uncertain is True
    assert fsm.result.serves[1].missed.reason == "ambiguous_first_serve_context"
    assert fsm.result.serves[1].double_fault is False
    assert fsm.state == "UNKNOWN_SERVE"

    # Explicit point_end resets ambiguous_first_serve context cleanly for next point
    fsm.process(PointEventInput(kind="point_end", t_s=6.0, player_id="P1"))
    assert fsm.ambiguous_first_serve is False
    assert fsm.state == "POINT_IDLE"

    fsm.process(PointEventInput(kind="serve", t_s=9.0, player_id="P1", serve_court="ad", serve_missed=True))
    assert fsm.result.first_serve_faults == 1
    assert fsm.state == "SECOND_SERVE"

    # Also test ambiguous 1st serve followed by an IN serve -> transitions to RALLY with ambiguity tag
    fsm2 = PointStateMachine()
    fsm2.process(PointEventInput(kind="serve", t_s=1.0, player_id="P1", serve_court="deuce", serve_missed=None))
    fsm2.process(PointEventInput(kind="serve", t_s=4.0, player_id="P1", serve_court="deuce", serve_missed=False))
    assert fsm2.state == "RALLY"
    assert fsm2.result.serves[1].missed.reason == "ambiguous_first_serve_context"
    assert fsm2.result.ambiguous_events == 2


def test_classify_live_play_frames_widened_bounds_and_no_false_live():
    positions = [
        [(5.0, 22.0), (5.0, 1.0)],     # ball lost & motion_scores=None -> uncertain (NOT live!)
        [(-2.2, 28.8), (13.1, -5.0)],  # widened x in [-2.5,13.5], y in [-5.5, 29.27] with ball_live -> live
        [(-3.0, 22.0), (5.0, 1.0)],    # outside widened x bound -> downtime
    ]
    ball_obs = [
        BallObservation(frame_idx=0, t_s=0.0, state="lost", source="s"),
        BallObservation(frame_idx=1, t_s=0.1, state="observed", x_px=100.0, y_px=100.0, confidence=0.9, source="s"),
        BallObservation(frame_idx=2, t_s=0.2, state="observed", x_px=100.0, y_px=100.0, confidence=0.9, source="s"),
    ]
    phases = classify_live_play_frames(positions, ball_obs, motion_scores=None)
    assert phases == ["uncertain", "live", "downtime"]

    # Active motion without ball observation still classifies live
    phases_motion = classify_live_play_frames([[(5.0, 22.0), (5.0, 1.0)]], [], motion_scores=[0.45])
    assert phases_motion == ["live"]


def test_check_post_event_rally_continuation():
    # Opposing-player stroke within 2.0s after candidate error -> continued=True
    events = [
        PointEventInput(kind="stroke", t_s=2.0, player_id="P1", outcome="out_long"),
        PointEventInput(kind="stroke", t_s=2.9, player_id="opponent"),
        PointEventInput(kind="point_end", t_s=4.5, player_id="opponent"),
    ]
    cont = check_post_event_rally_continuation(events, 0, max_window_s=2.0)
    assert cont["continued"] is True
    assert cont["continuation_event_idx"] == 1
    assert cont["dt_s"] == 0.9
    assert cont["reason"] == "opposing_player_stroke"

    # Dict events with opposing half
    dict_events = [
        {"kind": "bounce", "t_s": 5.0, "half": "far"},
        {"kind": "stroke", "t_s": 6.1, "half": "near"},
    ]
    cont_d = check_post_event_rally_continuation(dict_events, 0, max_window_s=2.0)
    assert cont_d["continued"] is True
    assert cont_d["continuation_event_idx"] == 1
    assert cont_d["reason"] == "opposing_half_stroke"

    # Terminated by point_end / downtime / new serve / outside window
    end_events = [
        PointEventInput(kind="stroke", t_s=2.0, player_id="P1", outcome="net"),
        PointEventInput(kind="point_end", t_s=2.8, player_id="P1"),
        PointEventInput(kind="stroke", t_s=3.2, player_id="opponent"),
    ]
    assert check_post_event_rally_continuation(end_events, 0)["continued"] is False

    late_events = [
        PointEventInput(kind="stroke", t_s=2.0, player_id="P1", outcome="out_wide"),
        PointEventInput(kind="stroke", t_s=5.0, player_id="opponent"),
    ]
    assert check_post_event_rally_continuation(late_events, 0, max_window_s=2.0)["continued"] is False

    new_serve_events = [
        PointEventInput(kind="stroke", t_s=2.0, player_id="P1", outcome="out_wide"),
        PointEventInput(kind="serve", t_s=3.5, player_id="opponent", serve_court="deuce", serve_missed=False),
    ]
    assert check_post_event_rally_continuation(new_serve_events, 0)["continued"] is False

    # Out-of-bounds index
    assert check_post_event_rally_continuation(events, 99)["continued"] is False

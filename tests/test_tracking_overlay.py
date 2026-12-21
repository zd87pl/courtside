"""Unit tests for the polished TennisError evidence overlay renderer."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from courtside.tenniserror_schema import MeasuredValue, TennisError7Tap, TrackedPlayerProfile
from courtside.tracking.ball_tracker import BallEvent, BallObservation
from courtside.tracking.court_geom import detect_court_calibration
from courtside.tracking.overlay import (
    _extract_tap_value,
    _format_backend_label,
    _hud_lines,
    _resolve_backend_label,
    draw_evidence_frame,
    render_evidence_clip,
)
from courtside.tracking.player_id import PlayerTrackObservation


def _sample_cal(w: int, h: int):
    corners = [
        (w * 0.24, h * 0.28),
        (w * 0.76, h * 0.28),
        (w * 0.90, h * 0.92),
        (w * 0.10, h * 0.92),
    ]
    return detect_court_calibration(None, manual_corners=corners)


def _sample_taps(*, uncertain_all: bool = False) -> TennisError7Tap:
    if uncertain_all:
        return TennisError7Tap(
            ball_received=MeasuredValue(value=None, uncertain=True, source="gpu_cv", reason="missing"),
            court_zone=MeasuredValue(value=None, uncertain=True, source="gpu_cv", reason="missing"),
            runway=MeasuredValue(value=None, uncertain=True, source="gpu_cv", reason="missing"),
            runway_side=MeasuredValue(value=None, uncertain=True, source="gpu_cv", reason="missing"),
            wing=MeasuredValue(value=None, uncertain=True, source="gpu_cv", reason="missing"),
            strike_zone=MeasuredValue(value=None, uncertain=True, source="gpu_cv", reason="missing"),
            return_of_serve=MeasuredValue(value=None, uncertain=True, source="gpu_cv", reason="missing"),
            result=MeasuredValue(value=None, uncertain=True, source="gpu_cv", reason="missing"),
        )
    return TennisError7Tap(
        ball_received=MeasuredValue(value="difficult", uncertain=False, confidence=0.82, source="gpu_cv"),
        court_zone=MeasuredValue(value=4, uncertain=False, confidence=0.90, source="gpu_cv"),
        runway=MeasuredValue(value="B", uncertain=False, confidence=0.88, source="gpu_cv"),
        runway_side=MeasuredValue(value="right", uncertain=False, confidence=0.85, source="gpu_cv"),
        wing=MeasuredValue(value="FH", uncertain=False, confidence=0.91, source="gpu_cv"),
        strike_zone=MeasuredValue(value=None, uncertain=True, confidence=0.30, source="gpu_cv", reason="occluded"),
        return_of_serve=MeasuredValue(value=False, uncertain=False, confidence=0.77, source="gpu_cv"),
        result=MeasuredValue(value="wide", uncertain=False, confidence=0.86, source="gpu_cv"),
    )


@pytest.mark.parametrize("w,h", [(1280, 720), (640, 360), (1920, 1080), (320, 240)])
def test_render_standard_frame_sizes_without_error(w: int, h: int):
    frame = np.full((h, w, 3), (38, 62, 36), dtype=np.uint8)
    orig = frame.copy()
    cal = _sample_cal(w, h)
    obs = [
        BallObservation(frame_idx=i, t_s=i / 30.0, state="observed", x_px=w * (0.2 + 0.04 * i), y_px=h * 0.55, confidence=0.92, source="tracknetv4_onnx")
        for i in range(6)
    ]
    player = PlayerTrackObservation(
        frame_idx=5,
        t_s=5 / 30.0,
        track_id=1,
        bbox=(w * 0.38, h * 0.52, w * 0.50, h * 0.88),
        kpts=None,
        player_id="player_a",
        role="tracked",
        confidence=0.94,
        uncertain=False,
        reason="shirt_color_match",
        label="Alcaraz",
    )
    events = [
        BallEvent(kind="bounce_candidate", frame_idx=4, t_s=4 / 30.0, x_px=w * 0.36, y_px=h * 0.55, confidence=0.88),
    ]
    out = draw_evidence_frame(
        frame,
        5,
        5 / 30.0,
        obs,
        court_cal=cal,
        player_obs=[player],
        bounce_events=events,
        taps=_sample_taps(),
    )
    assert out.shape == (h, w, 3)
    assert out.dtype == np.uint8
    # Must never mutate caller's frame
    assert np.array_equal(frame, orig)
    # Must visibly draw annotations
    assert not np.array_equal(out, frame)


@pytest.mark.parametrize("gap_state", ["occluded", "lost", "out_of_frame"])
def test_trail_breaks_cleanly_across_gap_states(gap_state: str):
    w, h = 1280, 720
    bg = np.full((h, w, 3), (32, 48, 32), dtype=np.uint8)
    obs: list[BallObservation] = []
    # Left observed run: x = 160..320 at y = 400
    for i in range(0, 5):
        obs.append(
            BallObservation(
                frame_idx=i,
                t_s=i / 30.0,
                state="observed",
                x_px=160.0 + i * 40.0,
                y_px=400.0,
                confidence=0.95,
                source="tracknetv4_onnx",
            )
        )
    # Gap: frames 5, 6, 7 have NO coordinates
    for i in range(5, 8):
        obs.append(
            BallObservation(
                frame_idx=i,
                t_s=i / 30.0,
                state=gap_state,  # type: ignore[arg-type]
                x_px=None,
                y_px=None,
                confidence=0.0,
                source="tracknetv4_onnx",
                predicted_px_internal_only=(360.0 + (i - 5) * 40.0, 400.0),
            )
        )
    # Right observed run: x = 680..800 at y = 400
    for i in range(8, 12):
        obs.append(
            BallObservation(
                frame_idx=i,
                t_s=i / 30.0,
                state="observed",
                x_px=680.0 + (i - 8) * 40.0,
                y_px=400.0,
                confidence=0.95,
                source="tracknetv4_onnx",
            )
        )

    out = draw_evidence_frame(bg, 11, 11 / 30.0, obs, trail_len=14)
    # Strictly NO bridging line segment across the gap (x in 380..620, y in 380..420)
    gap_patch = out[380:420, 380:620]
    assert np.all(gap_patch == np.array([32, 48, 32], dtype=np.uint8))

    # Left run MUST still have trail pixels drawn
    assert np.any(out[390:410, 175:310] != np.array([32, 48, 32], dtype=np.uint8))
    # Right run MUST have trail pixels and current ball ring drawn
    assert np.any(out[390:410, 690:805] != np.array([32, 48, 32], dtype=np.uint8))


def test_trail_breaks_across_missing_frame_indices():
    w, h = 1280, 720
    bg = np.full((h, w, 3), (32, 48, 32), dtype=np.uint8)
    obs = [
        BallObservation(frame_idx=0, t_s=0.0, state="observed", x_px=200.0, y_px=380.0, confidence=0.9, source="syn"),
        BallObservation(frame_idx=1, t_s=1 / 30.0, state="observed", x_px=240.0, y_px=380.0, confidence=0.9, source="syn"),
        # Frames 2, 3, 4 completely omitted from observation list
        BallObservation(frame_idx=5, t_s=5 / 30.0, state="observed", x_px=720.0, y_px=380.0, confidence=0.9, source="syn"),
        BallObservation(frame_idx=6, t_s=6 / 30.0, state="observed", x_px=760.0, y_px=380.0, confidence=0.9, source="syn"),
    ]
    out = draw_evidence_frame(bg, 6, 6 / 30.0, obs, trail_len=10)
    assert np.all(out[365:395, 300:660] == np.array([32, 48, 32], dtype=np.uint8))


def test_hud_handles_none_and_uncertain_taps():
    assert _extract_tap_value(None, "result") == "Uncertain"
    uncertain_taps = _sample_taps(uncertain_all=True)
    for field in ("court_zone", "runway", "wing", "strike_zone", "return_of_serve", "ball_received", "result"):
        assert _extract_tap_value(uncertain_taps, field) == "Uncertain"

    lines = _hud_lines(2.5, uncertain_taps)
    assert any("Uncertain" in line for line in lines)

    mixed_taps = _sample_taps(uncertain_all=False)
    assert _extract_tap_value(mixed_taps, "wing") == "FH"
    assert _extract_tap_value(mixed_taps, "strike_zone") == "Uncertain"
    assert _extract_tap_value(mixed_taps, "return_of_serve") == "No"
    assert _extract_tap_value(mixed_taps, "result") == "wide"

    # Dict-style taps also supported cleanly
    dict_taps = {"result": {"value": None, "uncertain": True}, "wing": {"value": "BH", "uncertain": False}}
    assert _extract_tap_value(dict_taps, "result") == "Uncertain"
    assert _extract_tap_value(dict_taps, "wing") == "BH"

    # Render frame with None taps and occluded state without crashing
    frame = np.full((720, 1280, 3), (30, 36, 42), dtype=np.uint8)
    obs = [BallObservation(frame_idx=3, t_s=0.1, state="occluded", source="tracknetv4_onnx")]
    out_none = draw_evidence_frame(frame, 3, 0.1, obs, taps=None)
    out_unc = draw_evidence_frame(frame, 3, 0.1, obs, taps=uncertain_taps)
    assert out_none.shape == frame.shape
    assert out_unc.shape == frame.shape
    # Top HUD bar modified pixels in both cases, play area untouched
    assert np.any(out_none[:70, :] != frame[:70, :])
    assert np.all(out_none[120:, :] == frame[120:, :])


def test_player_bbox_and_badge_render_only_when_present(monkeypatch):
    import cv2

    captured_texts: list[str] = []
    orig_put_text = cv2.putText

    def _spy(img, text, *args, **kwargs):
        captured_texts.append(str(text))
        return orig_put_text(img, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", _spy)

    frame = np.full((720, 1280, 3), (35, 55, 35), dtype=np.uint8)
    profile = TrackedPlayerProfile(player_id="p1", shirt_color="white", handedness="right")

    # Without player_obs (even with tracked_player profile passed) -> no bbox, no TRACKED PLAYER badge
    out_without = draw_evidence_frame(frame, 2, 0.06, [], tracked_player=profile, player_obs=None)
    assert "TRACKED PLAYER" not in captured_texts
    assert np.all(out_without[250:650, 400:700] == frame[250:650, 400:700])

    # With player_obs for a different frame -> still omitted cleanly
    other_frame_p = PlayerTrackObservation(
        frame_idx=99,
        t_s=3.3,
        track_id=1,
        bbox=(480, 320, 620, 620),
        kpts=None,
        player_id="p1",
        role="tracked",
        confidence=0.9,
        uncertain=False,
        reason="shirt_color_match",
    )
    out_other = draw_evidence_frame(frame, 2, 0.06, [], player_obs=[other_frame_p])
    assert "TRACKED PLAYER" not in captured_texts
    assert np.all(out_other[250:650, 400:700] == frame[250:650, 400:700])

    # With matching frame player_obs -> renders bbox and TRACKED PLAYER badge
    matching_p = PlayerTrackObservation(
        frame_idx=2,
        t_s=0.06,
        track_id=1,
        bbox=(480, 320, 620, 620),
        kpts=None,
        player_id="p1",
        role="tracked",
        confidence=0.9,
        uncertain=False,
        reason="shirt_color_match",
    )
    out_with = draw_evidence_frame(frame, 2, 0.06, [], player_obs=[matching_p])
    assert "TRACKED PLAYER" in captured_texts
    assert np.any(out_with[315:625, 475:625] != frame[315:625, 475:625])


def test_court_lines_ball_ring_and_hit_bounce_net_markers(monkeypatch):
    import cv2

    captured_texts: list[str] = []
    orig_put_text = cv2.putText

    def _spy(img, text, *args, **kwargs):
        captured_texts.append(str(text))
        return orig_put_text(img, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", _spy)

    w, h = 1280, 720
    frame = np.full((h, w, 3), (28, 42, 48), dtype=np.uint8)
    cal = _sample_cal(w, h)
    obs = [
        BallObservation(frame_idx=10, t_s=10 / 30.0, state="observed", x_px=640.0, y_px=340.0, confidence=0.95, source="tracknetv4_onnx")
    ]
    events = [
        BallEvent(kind="hit_candidate", frame_idx=8, t_s=8 / 30.0, x_px=420.0, y_px=520.0, confidence=0.88),  # type: ignore[arg-type]
        BallEvent(kind="bounce_candidate", frame_idx=10, t_s=10 / 30.0, x_px=760.0, y_px=260.0, confidence=0.86),
        BallEvent(kind="net_contact_candidate", frame_idx=11, t_s=11 / 30.0, x_px=600.0, y_px=390.0, confidence=0.82),
    ]
    out = draw_evidence_frame(frame, 10, 10 / 30.0, obs, court_cal=cal, bounce_events=events)
    assert out.shape == frame.shape
    assert "HIT" in captured_texts
    assert "BOUNCE" in captured_texts
    assert "NET" in captured_texts
    # Court net/service/singles lines and ball ring all draw visibly
    assert np.any(out[330:350, 630:650] != frame[330:350, 630:650])
    assert np.any(out[200:215, 300:980] != frame[200:215, 300:980])


def test_tracker_backend_badge_mapping_and_honesty(monkeypatch):
    import cv2

    assert _format_backend_label("tracknetv4_onnx") == "TrackNetV4"
    assert _format_backend_label("TrackNet_V4") == "TrackNetV4"
    assert _format_backend_label("tracknetv3_onnx") == "TrackNetV3"
    assert _format_backend_label("motion_color_fallback") == "Motion+Color"
    assert _format_backend_label("custom_detector_v2") == "custom_detector_v2"
    assert _format_backend_label("") is None
    assert _format_backend_label(None) is None

    obs_v4 = [BallObservation(frame_idx=0, t_s=0.0, state="occluded", source="tracknetv4_onnx")]
    assert _resolve_backend_label(None, obs_v4[0], obs_v4) == "TrackNetV4"
    assert _resolve_backend_label("my_custom_backend", obs_v4[0], obs_v4) == "my_custom_backend"
    assert _resolve_backend_label(None, None, []) is None

    captured_texts: list[str] = []
    orig_put_text = cv2.putText

    def _spy(img, text, *args, **kwargs):
        captured_texts.append(str(text))
        return orig_put_text(img, text, *args, **kwargs)

    monkeypatch.setattr(cv2, "putText", _spy)
    frame = np.full((720, 1280, 3), (30, 34, 40), dtype=np.uint8)
    draw_evidence_frame(frame, 0, 0.0, obs_v4)
    assert "TrackNetV4" in captured_texts
    assert "OCCLUDED" in captured_texts

    captured_texts.clear()
    draw_evidence_frame(frame, 0, 0.0, [])
    assert "TrackNetV4" not in captured_texts
    assert "NO TRACK" in captured_texts


def test_public_signature_backward_compatibility():
    draw_sig = inspect.signature(draw_evidence_frame)
    for param in (
        "frame_bgr",
        "frame_idx",
        "t_s",
        "observations",
        "court_cal",
        "player_obs",
        "bounce_events",
        "taps",
        "tracked_player",
        "trail_len",
        "event_hold_frames",
    ):
        assert param in draw_sig.parameters

    render_sig = inspect.signature(render_evidence_clip)
    for param in (
        "clip_path",
        "out_path",
        "observations",
        "court_cal",
        "player_tracks",
        "bounce_events",
        "taps",
        "tracked_player",
        "trail_len",
        "crf",
        "codec",
    ):
        assert param in render_sig.parameters

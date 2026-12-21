"""Tests for ball tracking, occlusion honesty, bounce/net detection, and overlay."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from courtside.tracking import resolve_device, run_gpu_tracking, tracking_available
from courtside.tracking.ball_tracker import (
    BallEvent,
    BallObservation,
    CallableBallBackend,
    MotionColorFallbackBackend,
    TrackNetONNXBackend,
    create_ball_backend,
    detect_ball_events,
    onnxruntime_available,
    track_ball_sequence,
)
from courtside.tracking.court_geom import detect_court_calibration
from courtside.tracking.overlay import draw_evidence_frame, render_evidence_clip


def test_observation_honesty_invariant_enforced():
    # Non-observed states strictly forbid x_px / y_px
    for bad_state in ("occluded", "out_of_frame", "lost"):
        with pytest.raises(ValueError, match="honesty violation"):
            BallObservation(frame_idx=0, t_s=0.0, state=bad_state, x_px=10.0, y_px=20.0)
        with pytest.raises(ValueError, match="honesty violation"):
            BallObservation(frame_idx=0, t_s=0.0, state=bad_state, x_px=None, y_px=20.0)

    # Observed requires both coords
    with pytest.raises(ValueError, match="requires finite"):
        BallObservation(frame_idx=0, t_s=0.0, state="observed", x_px=None, y_px=20.0)

    # to_dict never leaks predicted_px_internal_only
    obs = BallObservation(
        frame_idx=3,
        t_s=0.1,
        state="occluded",
        x_px=None,
        y_px=None,
        predicted_px_internal_only=(123.4, 56.7),
    )
    d = obs.to_dict()
    assert d["x_px"] is None and d["y_px"] is None
    assert "predicted_px_internal_only" not in d


def test_occlusion_lost_and_out_of_frame_states():
    w, h = 320, 240
    frames = [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(25)]

    # Observed frames 0..4 moving right inside frame, occluded 5..14 (> max_missed=4 -> lost!),
    # then re-appears near edge and exits frame.
    def fake_detect(_frames, idx):
        if 0 <= idx <= 4:
            return [(50.0 + idx * 10.0, 120.0, 0.9)]
        if 15 <= idx <= 17:
            return [(310.0 + (idx - 15) * 6.0, 120.0, 0.9)]
        return []

    backend = CallableBallBackend(fake_detect, name="synthetic")
    obs = track_ball_sequence(frames, backend, fps=30.0, max_missed=4, frame_size=(w, h))

    # Every non-observed frame MUST have x_px=None and y_px=None
    for o in obs:
        if o.state != "observed":
            assert o.x_px is None and o.y_px is None

    assert all(obs[i].state == "observed" for i in range(5))
    assert all(obs[i].state == "occluded" for i in range(5, 9))
    # Internal prediction kept strictly separate during occlusion
    assert obs[5].predicted_px_internal_only is not None
    assert obs[5].to_dict()["x_px"] is None
    # Exceeding max_missed transitions cleanly to lost
    assert obs[9].state == "lost"
    assert obs[14].state == "lost"
    # Exiting right frame bound produces out_of_frame
    assert any(o.state == "out_of_frame" for o in obs[17:])


def test_bounce_detection_and_occlusion_gap_rejection():
    fps = 30.0
    # Clean observed parabolic bounce at frame 5 (image y grows downward -> peaks at y=200)
    clean_obs: list[BallObservation] = []
    for i in range(11):
        y = 200.0 - 4.0 * (i - 5) ** 2
        clean_obs.append(
            BallObservation(
                frame_idx=i,
                t_s=i / fps,
                state="observed",
                x_px=100.0 + 10.0 * i,
                y_px=y,
                confidence=0.9,
                source="synthetic",
            )
        )
    events = detect_ball_events(clean_obs)
    bounces = [e for e in events if e.kind == "bounce_candidate"]
    assert len(bounces) == 1
    assert bounces[0].frame_idx == 5

    # Now occlude frames 3..7 right across the bounce apex -> MUST reject bounce!
    gapped_obs: list[BallObservation] = []
    for i in range(11):
        if 3 <= i <= 7:
            gapped_obs.append(
                BallObservation(frame_idx=i, t_s=i / fps, state="occluded", source="synthetic")
            )
        else:
            y = 200.0 - 4.0 * (i - 5) ** 2
            gapped_obs.append(
                BallObservation(
                    frame_idx=i,
                    t_s=i / fps,
                    state="observed",
                    x_px=100.0 + 10.0 * i,
                    y_px=y,
                    confidence=0.9,
                    source="synthetic",
                )
            )
    gapped_events = detect_ball_events(gapped_obs, max_occluded_gap=1)
    assert [e for e in gapped_events if e.kind == "bounce_candidate"] == []


def test_net_contact_candidate_detection():
    fps = 30.0
    # Ball approaching net (x=100,120,140) then sharply decelerating & reversing x and dropping y
    pts = [
        (0, 100.0, 100.0),
        (1, 120.0, 100.0),
        (2, 140.0, 100.0),
        (3, 138.0, 112.0),
        (4, 136.0, 126.0),
    ]
    obs = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.88, source="syn")
        for i, x, y in pts
    ]
    events = detect_ball_events(obs, court_cal=None, min_vertical_vel_px_s=40.0)
    net_events = [e for e in events if e.kind == "net_contact_candidate"]
    assert len(net_events) >= 1
    assert net_events[0].frame_idx == 2


def test_motion_color_fallback_backend_synthetic_opencv():
    backend = MotionColorFallbackBackend()
    frames = []
    # Yellow/green tennis ball BGR ~(40, 235, 220) moving across dark court background
    for i in range(7):
        img = np.full((240, 320, 3), (35, 70, 35), dtype=np.uint8)
        cx = 60 + i * 28
        cy = 120
        cv2.circle(img, (cx, cy), 6, (40, 235, 220), -1)
        frames.append(img)

    cands = backend.detect(frames, 3)
    assert len(cands) >= 1
    bx, by, conf = cands[0]
    assert abs(bx - (60 + 3 * 28)) < 6.0
    assert abs(by - 120.0) < 6.0
    assert conf >= 0.50

    obs = track_ball_sequence(frames, backend, fps=30.0)
    # Interior frames 1..5 are observed cleanly
    assert sum(1 for o in obs if o.state == "observed") >= 4


def test_missing_onnxruntime_and_weights_fallback(tmp_path):
    fake_weights = tmp_path / "missing_tracknet.onnx"
    assert not TrackNetONNXBackend.is_available(fake_weights)

    if not onnxruntime_available():
        with pytest.raises(ImportError, match="onnxruntime"):
            TrackNetONNXBackend(fake_weights)
    else:
        with pytest.raises(FileNotFoundError, match="not found"):
            TrackNetONNXBackend(fake_weights)

    # Default factory falls back cleanly to MotionColorFallbackBackend
    fb = create_ball_backend(fake_weights, prefer_onnx=True, fallback_on_missing=True)
    assert isinstance(fb, MotionColorFallbackBackend)


def test_overlay_render_native_res_and_occlusion_honesty(tmp_path):
    src_mp4 = tmp_path / "clip.mp4"
    out_mp4 = tmp_path / "evidence.mp4"
    w, h, n_frames = 320, 240, 18

    # Create synthetic MP4 via ffmpeg
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"color=c=0x2a5c34:s={w}x{h}:r=15:d={n_frames/15:.2f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src_mp4),
        ],
        check=True,
    )

    obs: list[BallObservation] = []
    for i in range(n_frames):
        if 6 <= i <= 11:
            obs.append(BallObservation(frame_idx=i, t_s=i / 15.0, state="occluded", source="syn"))
        else:
            obs.append(
                BallObservation(
                    frame_idx=i,
                    t_s=i / 15.0,
                    state="observed",
                    x_px=50.0 + i * 10.0,
                    y_px=120.0,
                    confidence=0.9,
                    source="syn",
                )
            )

    events = [BallEvent(kind="bounce_candidate", frame_idx=4, t_s=4 / 15.0, x_px=90.0, y_px=120.0, confidence=0.8)]
    cal = detect_court_calibration(None, manual_corners=[(60, 40), (260, 40), (300, 220), (20, 220)])

    # Check draw_evidence_frame leaves occluded frames free of ball dot (center region unchanged)
    blank = np.full((h, w, 3), (40, 90, 40), dtype=np.uint8)
    marked_occ = draw_evidence_frame(blank, 8, 8 / 15.0, obs)
    # Near occluded predicted x=130,y=120 there must be NO yellow ball dot!
    patch = marked_occ[105:135, 115:145]
    assert np.all(patch == np.array([40, 90, 40], dtype=np.uint8))

    # Full MP4 render preserves native resolution
    result_path = render_evidence_clip(src_mp4, out_mp4, obs, court_cal=cal, bounce_events=events)
    assert result_path.is_file() and result_path.stat().st_size > 0

    cap = cv2.VideoCapture(str(result_path))
    assert cap.isOpened()
    rw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    rh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    assert (rw, rh) == (w, h)
    assert rc >= 10


def test_resolve_device_and_tracking_available():
    assert tracking_available() is True
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in ("cuda", "mps", "cpu")

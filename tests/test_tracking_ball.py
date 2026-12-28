"""Tests for ball tracking, occlusion honesty, bounce/net detection, and overlay."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from courtside.tracking import resolve_device, run_gpu_tracking, tracking_available
import courtside.tracking.ball_tracker as ball_tracker_mod
from courtside.tracking.ball_tracker import (
    BallEvent,
    BallObservation,
    CallableBallBackend,
    ENV_TRACKNET_ONNX,
    ENV_TRACKNET_WEIGHTS,
    KinematicStopCandidate,
    MotionColorFallbackBackend,
    TrackNetONNXBackend,
    _ParabolicKalman2D,
    create_ball_backend,
    detect_ball_events,
    detect_kinematic_stops,
    detect_rally_continuation,
    detect_scene_cuts,
    onnxruntime_available,
    refine_contact_frame,
    refine_exit_states,
    resolve_ball_model_path,
    select_onnx_providers,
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


# ---------------- TrackNetV4 Type B ONNX unit tests ----------------


class _FakeORTInput:
    def __init__(self, name: str = "input", shape=(None, 9, 288, 512)):
        self.name = name
        self.shape = shape


class _FakeORTSession:
    def __init__(self, fn, input_shape=("batch", 9, 288, 512)):
        self._fn = fn
        self._input = _FakeORTInput(name="input", shape=input_shape)
        self.calls: list[np.ndarray] = []

    def get_inputs(self):
        return [self._input]

    def run(self, _output_names, feed):
        arr = feed["input"]
        self.calls.append(arr.copy())
        return [self._fn(arr)]


def _make_stub_tracknet_backend(
    fn,
    *,
    heatmap_threshold: float = 0.5,
    batch_size: int = 1,
) -> tuple[TrackNetONNXBackend, _FakeORTSession]:
    backend = object.__new__(TrackNetONNXBackend)
    backend.weights_path = Path("stub_tracknetv4.onnx")
    backend.input_width = 512
    backend.input_height = 288
    backend.heatmap_threshold = heatmap_threshold
    backend.temporal_frames = 3
    backend.batch_size = batch_size
    backend.providers = ["CPUExecutionProvider"]
    sess = _FakeORTSession(fn)
    backend.session = sess
    backend._input_name = "input"
    backend._input_shape = ("batch", 9, 288, 512)
    return backend, sess


def test_tracknetv4_preprocess_rgb_nchw_and_normalization():
    # Create 3 BGR frames with distinct (B, G, R) values to catch channel swaps.
    f0 = np.full((1080, 1920, 3), (0, 0, 255), dtype=np.uint8)     # pure Red in BGR -> RGB=(1,0,0)
    f1 = np.full((1080, 1920, 3), (0, 255, 0), dtype=np.uint8)     # pure Green in BGR -> RGB=(0,1,0)
    f2 = np.full((1080, 1920, 3), (255, 128, 0), dtype=np.uint8)   # BGR=(255,128,0) -> RGB=(0,128/255,1)

    backend, sess = _make_stub_tracknet_backend(
        lambda x: np.zeros((x.shape[0], 3, 288, 512), dtype=np.float32)
    )
    out = backend.detect_sequence([f0, f1, f2])
    assert len(out) == 3
    assert len(sess.calls) == 1
    tensor = sess.calls[0]
    assert tensor.dtype == np.float32
    assert tensor.shape == (1, 9, 288, 512)
    assert float(tensor.min()) >= 0.0 and float(tensor.max()) <= 1.0

    # Frame 0 -> channels 0:3 (R=1, G=0, B=0)
    np.testing.assert_allclose(tensor[0, 0], 1.0, atol=1e-5)
    np.testing.assert_allclose(tensor[0, 1], 0.0, atol=1e-5)
    np.testing.assert_allclose(tensor[0, 2], 0.0, atol=1e-5)
    # Frame 1 -> channels 3:6 (R=0, G=1, B=0)
    np.testing.assert_allclose(tensor[0, 3], 0.0, atol=1e-5)
    np.testing.assert_allclose(tensor[0, 4], 1.0, atol=1e-5)
    np.testing.assert_allclose(tensor[0, 5], 0.0, atol=1e-5)
    # Frame 2 -> channels 6:9 (R=0, G=128/255, B=1)
    np.testing.assert_allclose(tensor[0, 6], 0.0, atol=1e-5)
    np.testing.assert_allclose(tensor[0, 7], 128.0 / 255.0, atol=1e-4)
    np.testing.assert_allclose(tensor[0, 8], 1.0, atol=1e-5)


@pytest.mark.parametrize("n_frames, expected_windows", [(4, 2), (5, 2), (1, 1), (2, 1)])
def test_tracknetv4_trailing_frame_padding_and_slicing(n_frames: int, expected_windows: int):
    # Encode frame index in Red channel (BGR index 2) so we can verify padding directly.
    frames = [
        np.full((288, 512, 3), (0, 0, i * 40 + 10), dtype=np.uint8)
        for i in range(n_frames)
    ]

    def _emit_indexed(x: np.ndarray) -> np.ndarray:
        bsz = x.shape[0]
        hm = np.zeros((bsz, 3, 288, 512), dtype=np.float32)
        for b in range(bsz):
            for s in range(3):
                # Place a blob whose x-coordinate encodes the frame's red value
                r_val = float(x[b, s * 3, 144, 256]) * 255.0
                ix = int(round(r_val))
                hm[b, s, 144, ix] = 0.9
        return hm

    backend, sess = _make_stub_tracknet_backend(_emit_indexed)
    seq_res = backend.detect_sequence(frames)
    assert len(seq_res) == n_frames
    assert len(sess.calls) == expected_windows

    # Verify trailing slots in final window were padded with the last frame
    last_win = sess.calls[-1]
    last_red = (n_frames - 1) * 40 + 10
    n_valid_last = n_frames - (expected_windows - 1) * 3
    for slot in range(n_valid_last, 3):
        np.testing.assert_allclose(last_win[0, slot * 3], last_red / 255.0, atol=1e-3)

    # Verify every frame decoded the exact aligned heatmap slot
    for i in range(n_frames):
        assert len(seq_res[i]) == 1
        cx, cy, conf = seq_res[i][0]
        assert abs(cx - (i * 40 + 10)) < 1.5
        assert abs(cy - 144.0) < 1.5
        assert conf == pytest.approx(0.9, abs=1e-4)

    # Single-frame detect() aligns to the same 3-frame window slot
    single = backend.detect(frames, n_frames - 1)
    assert single == seq_res[n_frames - 1]


def test_tracknetv4_centroid_scaling_and_multiple_contours():
    orig_w, orig_h = 1920, 1080
    hm = np.zeros((288, 512), dtype=np.float32)

    # Stronger tennis-ball blob centered at (256, 144) with peak 0.92
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            dist2 = dx * dx + dy * dy
            hm[144 + dy, 256 + dx] = max(0.0, 0.92 - 0.10 * dist2)

    # Weaker/smaller distractor at (50, 40) with peak 0.58 (1x1)
    hm[40, 50] = 0.58

    # Nearby second blob close to bbox corners to ensure contour masking isolates peaks
    hm[144, 270] = 0.65
    hm[144, 271] = 0.65

    backend, _ = _make_stub_tracknet_backend(lambda x: x, heatmap_threshold=0.5)
    cands = backend._decode_heatmap(hm, orig_w, orig_h)
    assert len(cands) >= 2
    bx, by, conf = cands[0]
    expected_x = 256.0 * (orig_w / 512.0)
    expected_y = 144.0 * (orig_h / 288.0)
    assert abs(bx - expected_x) < 1.5
    assert abs(by - expected_y) < 1.5
    assert conf == pytest.approx(0.92, abs=1e-4)


def test_tracknetv4_honesty_empty_and_below_threshold_and_source():
    frames = [np.zeros((288, 512, 3), dtype=np.uint8) for _ in range(6)]

    def _sparse_hm(x: np.ndarray) -> np.ndarray:
        # Call 0 (frames 0..2): frame 0 has strong hit, frame 1 empty, frame 2 below threshold (0.49)
        # Call 1 (frames 3..5): all empty
        hm = np.zeros((x.shape[0], 3, 288, 512), dtype=np.float32)
        if not hasattr(_sparse_hm, "called"):
            _sparse_hm.called = True
            hm[0, 0, 140:143, 200:203] = 0.88
            hm[0, 2, 140:143, 220:223] = 0.49
        return hm

    backend, _ = _make_stub_tracknet_backend(_sparse_hm, heatmap_threshold=0.5)
    assert backend.name == "tracknetv4_onnx"

    # Single-hit legacy occlusion-decay check (default confirm_hits=3 rejects isolated 1-frame hits)
    obs = track_ball_sequence(frames, backend, fps=30.0, max_missed=2, confirm_hits=1)
    assert len(obs) == 6
    assert all(o.source == "tracknetv4_onnx" for o in obs)

    assert obs[0].state == "observed"
    assert obs[0].confidence == pytest.approx(0.88, abs=1e-4)
    assert obs[0].x_px is not None and obs[0].y_px is not None

    for idx in (1, 2, 3, 4, 5):
        assert obs[idx].state in ("occluded", "out_of_frame", "lost")
        assert obs[idx].x_px is None and obs[idx].y_px is None
        d = obs[idx].to_dict()
        assert d["x_px"] is None and d["y_px"] is None
        assert "predicted_px_internal_only" not in d
    # Frames 1..2 occluded, frames 3..5 exceed max_missed=2 -> lost
    assert obs[1].state == "occluded"
    assert obs[2].state == "occluded"
    assert obs[3].state == "lost"


def test_select_onnx_providers_priority():
    assert select_onnx_providers(
        ["CPUExecutionProvider", "CUDAExecutionProvider", "CoreMLExecutionProvider", "AzureExecutionProvider"]
    ) == ["CoreMLExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    assert select_onnx_providers(["CPUExecutionProvider", "CUDAExecutionProvider"]) == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert select_onnx_providers(["AzureExecutionProvider"]) == ["CPUExecutionProvider"]


def test_ball_model_path_precedence_and_autodiscovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(ENV_TRACKNET_ONNX, raising=False)
    monkeypatch.delenv(ENV_TRACKNET_WEIGHTS, raising=False)

    auto_file = tmp_path / "weights" / "tracknetv4_type_b_tennis.onnx"
    auto_file.parent.mkdir(parents=True)
    auto_file.write_bytes(b"auto")

    env_weights_file = tmp_path / "env_weights.onnx"
    env_weights_file.write_bytes(b"weights")

    env_onnx_file = tmp_path / "env_onnx.onnx"
    env_onnx_file.write_bytes(b"onnx")

    explicit_file = tmp_path / "explicit.onnx"
    explicit_file.write_bytes(b"explicit")

    # Point default discovery at tmp_path (hermetic regardless of repo weights/)
    monkeypatch.setattr(ball_tracker_mod, "DEFAULT_TRACKNET_ONNX_PATH", auto_file)

    # 4) Auto-discovered default
    assert resolve_ball_model_path(None) == auto_file

    # 3) COURTSIDE_TRACKNET_WEIGHTS overrides auto-discovery
    monkeypatch.setenv(ENV_TRACKNET_WEIGHTS, str(env_weights_file))
    assert resolve_ball_model_path(None) == env_weights_file

    # 2) COURTSIDE_TRACKNET_ONNX overrides COURTSIDE_TRACKNET_WEIGHTS
    monkeypatch.setenv(ENV_TRACKNET_ONNX, str(env_onnx_file))
    assert resolve_ball_model_path(None) == env_onnx_file

    # 1) Explicit arg overrides everything
    assert resolve_ball_model_path(explicit_file) == explicit_file

    # Missing auto-discovery returns None and factory falls back cleanly
    monkeypatch.delenv(ENV_TRACKNET_ONNX, raising=False)
    monkeypatch.delenv(ENV_TRACKNET_WEIGHTS, raising=False)
    monkeypatch.setattr(ball_tracker_mod, "DEFAULT_TRACKNET_ONNX_PATH", tmp_path / "absent.onnx")
    assert resolve_ball_model_path(None) is None
    fb = create_ball_backend(None, prefer_onnx=True, fallback_on_missing=True)
    assert isinstance(fb, MotionColorFallbackBackend)


def test_analyze_cli_passes_ball_model_to_run_gpu_tracking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import courtside.analyze as analyze_mod
    from courtside.tenniserror_schema import (
        ChartedErrorInput,
        ChartedMatchManifest,
        TennisError7Tap,
        TrackedPlayerProfile,
        make_measured,
    )

    video = tmp_path / "match.mp4"
    video.write_bytes(b"fake")
    taps = TennisError7Tap(
        ball_received=make_measured(None, source="manual_chart"),
        court_zone=make_measured(None, source="manual_chart"),
        runway=make_measured(None, source="manual_chart"),
        wing=make_measured(None, source="manual_chart"),
        strike_zone=make_measured(None, source="manual_chart"),
        return_of_serve=make_measured(None, source="manual_chart"),
        result=make_measured(None, source="manual_chart"),
    )
    manifest = ChartedMatchManifest(
        match_id="m1",
        video_filename="match.mp4",
        tracked_player=TrackedPlayerProfile(
            player_id="p1",
            player_name="Alex Rivera",
            shirt_color="blue",
            shorts_color="white",
            headwear="no hat",
            handedness="right",
            opponent_shirt_color="black",
            opponent_headwear="white",
        ),
        expected_error_count=1,
        errors=[ChartedErrorInput(error_id="err_01", player_id="p1", t_contact_s=1.0, t_result_s=2.0, taps=taps)],
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.model_dump_json(), encoding="utf-8")
    ball_model = tmp_path / "custom_tracknet.onnx"
    ball_model.write_bytes(b"onnx")

    captured: dict = {}

    def _fake_gpu_track(m, v, out_dir, **kwargs):
        captured["kwargs"] = kwargs
        return {}

    monkeypatch.setattr("courtside.analyze.require_tools", lambda: None)
    monkeypatch.setattr("courtside.analyze.probe_duration", lambda _p: 10.0)
    monkeypatch.setattr("courtside.analyze.probe_resolution", lambda _p: (640, 360))
    monkeypatch.setattr("courtside.clips.cut_manifest_clips", lambda *_a, **_kw: [{}])
    monkeypatch.setattr("courtside.tracking.run_gpu_tracking", _fake_gpu_track)
    monkeypatch.setattr(
        "courtside.analyze.write_html_report",
        lambda out_dir, _doc: Path(out_dir) / "report.html",
    )

    rc = analyze_mod.main([
        str(video),
        "--attach-chart", str(manifest_path),
        "--gpu-track",
        "--ball-model", str(ball_model),
        "--out", str(tmp_path / "out"),
    ])
    assert rc == 0
    assert captured["kwargs"]["model_weights"] == ball_model.resolve()


# ---------------- physics-hardened ball tracking & event tests ----------------


def _make_pose_at(
    *,
    sho_y: float = 400.0,
    hip_y: float = 520.0,
    ankle_y: float = 700.0,
    cx: float = 500.0,
    wrist_xy: tuple[float, float] = (540.0, 460.0),
):
    from types import SimpleNamespace

    kpts = np.zeros((17, 3), dtype=np.float32)
    kpts[5] = [cx - 30.0, sho_y, 0.95]   # L_SHO
    kpts[6] = [cx + 30.0, sho_y, 0.95]   # R_SHO
    kpts[9] = [cx - 50.0, sho_y + 40.0, 0.95]  # L_WRI
    kpts[10] = [wrist_xy[0], wrist_xy[1], 0.95]  # R_WRI
    kpts[11] = [cx - 25.0, hip_y, 0.95]  # L_HIP
    kpts[12] = [cx + 25.0, hip_y, 0.95]  # R_HIP
    kpts[15] = [cx - 25.0, ankle_y, 0.95]  # L_ANK
    kpts[16] = [cx + 25.0, ankle_y, 0.95]  # R_ANK
    return SimpleNamespace(kpts=kpts, bbox=(cx - 60.0, sho_y - 40.0, cx + 60.0, ankle_y + 10.0))


def test_track_birth_rejects_one_frame_flash_and_promotes_coherent_ball():
    frames = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(10)]

    def fake_detect(_frames, idx):
        cands = []
        # Bright 1-frame logo flash at frame 0 (must be rejected)
        if idx == 0:
            cands.append((1500.0, 120.0, 0.99))
        # Brief 2-frame blip at distant location frames 1..2 (must stay unconfirmed lost)
        if idx in (1, 2):
            cands.append((900.0 + (idx - 1) * 15.0, 820.0, 0.95))
        # Real coherent ball starting at frame 4..8 (must confirm & retroactively promote 4..5)
        if 4 <= idx <= 8:
            cands.append((300.0 + (idx - 4) * 30.0, 500.0 + (idx - 4) * 10.0, 0.80))
        return cands

    obs = track_ball_sequence(frames, CallableBallBackend(fake_detect), fps=30.0, frame_size=(1920, 1080))
    for idx in (0, 1, 2, 3, 9):
        assert obs[idx].state == "lost" or (idx == 9 and obs[idx].state in ("occluded", "lost"))
        assert obs[idx].x_px is None and obs[idx].y_px is None
    assert all(obs[idx].state == "observed" for idx in range(4, 9))
    assert obs[4].x_px == pytest.approx(300.0)


def test_track_birth_rejects_incoherent_zigzag_within_window():
    frames = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(5)]

    def fake_zigzag(_frames, idx):
        pts = [(500.0, 500.0), (540.0, 500.0), (500.0, 502.0), (540.0, 498.0), (500.0, 501.0)]
        return [(pts[idx][0], pts[idx][1], 0.9)]

    obs = track_ball_sequence(frames, CallableBallBackend(fake_zigzag), fps=30.0, frame_size=(1920, 1080))
    assert all(o.state == "lost" and o.x_px is None and o.y_px is None for o in obs)


def test_tracknetv4_area_penalty_suppresses_large_glare_blob():
    hm = np.zeros((288, 512), dtype=np.float32)
    # Huge 14x14 glare blob (196 px) with peak 0.99
    hm[20:34, 20:34] = 0.99
    # Compact real tennis-ball blob (3x3 = 9 px) with lower peak 0.68
    hm[140:143, 250:253] = 0.68

    backend, _ = _make_stub_tracknet_backend(lambda x: x, heatmap_threshold=0.5)
    cands = backend._decode_heatmap(hm, 1920, 1080)
    assert len(cands) == 2
    # Compact ball MUST beat huge glare blob under area-penalized scoring
    assert cands[0][2] == pytest.approx(0.68, abs=1e-4)
    assert abs(cands[0][0] - 251.0 * (1920.0 / 512.0)) < 3.0

    # Stricter max_ball_area_hm penalizes medium 6x6 blob relative to 2x2 blob
    hm2 = np.zeros((288, 512), dtype=np.float32)
    hm2[40:46, 40:46] = 0.90  # 36 px
    hm2[140:142, 200:202] = 0.65  # 4 px
    cands2 = backend._decode_heatmap(hm2, 512, 288, max_ball_area_hm=6.0)
    assert cands2[0][2] == pytest.approx(0.65, abs=1e-4)


@pytest.mark.parametrize("stride, fusion", [(1, "max"), (1, "mean"), (2, "max")])
def test_tracknetv4_temporal_stride_overlapping_fusion(stride: int, fusion: str):
    frames = [np.zeros((288, 512, 3), dtype=np.uint8) for _ in range(5)]
    call_idx = {"k": 0}

    def _vary(x: np.ndarray) -> np.ndarray:
        bsz = x.shape[0]
        hm = np.zeros((bsz, 3, 288, 512), dtype=np.float32)
        k = call_idx["k"]
        call_idx["k"] += 1
        # Emit peak 0.9 on first window, 0.5 on subsequent windows at same location
        val = 0.9 if k == 0 else 0.5
        hm[:, :, 100:102, 200:202] = val
        return hm

    backend, sess = _make_stub_tracknet_backend(_vary, heatmap_threshold=0.45)
    backend.temporal_stride = stride
    backend.overlap_fusion = fusion
    res = backend.detect_sequence(frames)
    assert len(res) == 5
    # 5 frames with t=3: stride 1 -> 3 windows, stride 2 -> 2 overlapping windows ([0,1,2], [2,3,4])
    expected_calls = 3 if stride == 1 else 2
    assert len(sess.calls) == expected_calls
    assert res[2]
    if fusion == "max":
        assert res[2][0][2] == pytest.approx(0.9, abs=1e-4)
    else:
        assert 0.5 < res[2][0][2] < 0.9


def test_motion_color_fallback_ignore_boxes_and_conf_cap_and_saturation():
    backend = MotionColorFallbackBackend(motion_only_conf_cap=0.38)
    frames = []
    for i in range(5):
        img = np.full((1080, 1920, 3), (35, 70, 35), dtype=np.uint8)
        # Yellow distractor inside player ignore box (x~400, y~500)
        cv2.circle(img, (380 + i * 35, 500), 10, (40, 235, 220), -1)
        # Pale desaturated near-white circle (S < 80 -> motion-only, capped <= 0.38)
        cv2.circle(img, (900 + i * 40, 300), 10, (200, 220, 220), -1)
        # Real yellow tennis ball outside ignore box
        cv2.circle(img, (1300 + i * 40, 600), 10, (40, 235, 220), -1)
        frames.append(img)

    ignore = [(350.0, 460.0, 560.0, 540.0)]
    cands = backend.detect(frames, 2, ignore_boxes=ignore)
    assert len(cands) >= 2
    # Distractor inside ignore box must be suppressed
    assert all(not (340.0 <= x <= 570.0 and 450.0 <= y <= 550.0) for x, y, _ in cands)
    # Top candidate is the saturated real ball
    assert abs(cands[0][0] - (1300 + 2 * 40)) < 8.0
    assert cands[0][2] >= 0.55
    # Desaturated non-yellow candidate is capped strictly at motion_only_conf_cap
    pale = [c for x, y, c in cands if abs(x - (900 + 2 * 40)) < 15.0]
    assert pale and pale[0] <= 0.38 + 1e-6


def test_motion_color_fallback_area_scales_at_4k():
    backend = MotionColorFallbackBackend(max_area=900.0)
    frames_4k = []
    for i in range(5):
        img = np.full((2160, 3840, 3), (35, 70, 35), dtype=np.uint8)
        # Large 4K ball radius 24 -> area ~1800 px^2 (rejected at 1080p max_area=900, allowed at 4K max_area=3600)
        cv2.circle(img, (600 + i * 120, 900), 24, (40, 235, 220), -1)
        frames_4k.append(img)

    cands_4k = backend.detect(frames_4k, 2)
    assert len(cands_4k) == 1
    assert cands_4k[0][2] >= 0.55
    # Explicitly telling backend frame_h=1080 rejects the 1800 px^2 blob
    cands_1080_scale = backend.detect(frames_4k, 2, frame_h=1080)
    assert cands_1080_scale == []


def test_kalman_continuous_time_joseph_psd():
    for fps in (15.0, 30.0, 60.0):
        dt = 1.0 / fps
        kf = _ParabolicKalman2D(dt=dt, s_h=1.0)
        assert kf.F[4, 4] == pytest.approx(np.exp(-dt / 0.25), abs=1e-6)
        kf.init_state(100.0, 200.0, vx=300.0, vy=-150.0)
        for step in range(1, 12):
            kf.predict()
            kf.update(100.0 + 300.0 * step * dt, 200.0 - 150.0 * step * dt)
            # Joseph form guarantees symmetric PSD covariance
            np.testing.assert_allclose(kf.P, kf.P.T, atol=1e-8)
            eigs = np.linalg.eigvalsh(kf.P)
            assert float(eigs.min()) >= -1e-8
        assert kf.mahalanobis_sq(kf.x[0], kf.x[1]) < kf.mahalanobis_sq(kf.x[0] + 100.0, kf.x[1])


def test_kalman_mahalanobis_speed_accel_outlier_rejection():
    frames = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(10)]

    def fake_detect(_frames, idx):
        bx = 400.0 + idx * 25.0
        by = 500.0
        if idx == 5:
            # Inject 1-frame impossible spike (huge accel & Mahalanobis distance)
            return [(bx, by + 180.0, 0.99)]
        if idx == 6:
            # Competing off-axis distractor near gate vs true ball continuing straight
            return [(bx, by + 18.0, 0.85), (bx, by, 0.84)]
        return [(bx, by, 0.90)]

    obs = track_ball_sequence(
        frames,
        CallableBallBackend(fake_detect),
        fps=30.0,
        frame_size=(1920, 1080),
        gate_radius_px=300.0,
    )
    assert all(obs[i].state == "observed" for i in range(5))
    # Outlier at frame 5 MUST be rejected honestly as occluded with None coords
    assert obs[5].state == "occluded"
    assert obs[5].x_px is None and obs[5].y_px is None
    # Re-acquires true continuing ball at frame 6
    assert obs[6].state == "observed"
    assert abs(float(obs[6].y_px) - 500.0) < 2.0


def test_detect_scene_cuts_and_tracker_reset():
    frames = [np.full((240, 320, 3), (30, 80, 30), dtype=np.uint8) for _ in range(8)]
    # Hard cut at frame 4 to bright blue court/crowd
    for i in range(4, 8):
        frames[i] = np.full((240, 320, 3), (200, 140, 100), dtype=np.uint8)

    cuts = detect_scene_cuts(frames)
    assert cuts == [4]

    def fake_detect(_frames, idx):
        if idx < 4:
            return [(60.0 + idx * 10.0, 120.0, 0.9)]
        # Post-cut: only 1 hit continuing pre-cut velocity (must NOT be accepted after cut reset)
        if idx == 4:
            return [(100.0, 120.0, 0.9)]
        return []

    obs_reset = track_ball_sequence(
        frames, CallableBallBackend(fake_detect), fps=30.0, reset_on_scene_cuts=True
    )
    assert all(obs_reset[i].state == "observed" for i in range(4))
    assert obs_reset[4].state == "lost" and obs_reset[4].x_px is None

    obs_no_reset = track_ball_sequence(
        frames, CallableBallBackend(fake_detect), fps=30.0, reset_on_scene_cuts=False
    )
    assert obs_no_reset[4].state == "observed"


def test_refine_exit_states_sliding_centroid_persistent_bg_and_apex_preserved():
    # 1) Dead ball oscillating within 5 px radius over 7 frames at 30fps (1080p)
    dead = [
        BallObservation(
            frame_idx=i,
            t_s=i / 30.0,
            state="observed",
            x_px=800.0 + 4.5 * np.cos(i * 1.4),
            y_px=600.0 + 4.5 * np.sin(i * 1.4),
            confidence=0.85,
        )
        for i in range(8)
    ]
    out_dead = refine_exit_states(dead, 1920, 1080, fps=30.0)
    assert all(o.state == "lost" and o.x_px is None and o.y_px is None for o in out_dead)

    # 2) Persistent background distractor reappearing at same (x,y) across disjoint gaps
    bg_obs = [
        BallObservation(frame_idx=i, t_s=i / 30.0, state="lost")
        for i in range(25)
    ]
    for i in (1, 2, 10, 11, 20, 21):
        bg_obs[i] = BallObservation(
            frame_idx=i, t_s=i / 30.0, state="observed", x_px=1200.0 + (i % 2), y_px=300.0, confidence=0.8
        )
    out_bg = refine_exit_states(bg_obs, 1920, 1080, fps=30.0)
    assert all(o.state == "lost" and o.x_px is None for o in out_bg)

    # 3) Genuine brief bounce apex stays observed
    apex_obs = [
        BallObservation(
            frame_idx=i,
            t_s=i / 30.0,
            state="observed",
            x_px=600.0 + i * 16.0,
            y_px=700.0 - 12.0 * (i - 5) ** 2,
            confidence=0.9,
        )
        for i in range(11)
    ]
    out_apex = refine_exit_states(apex_obs, 1920, 1080, fps=30.0)
    assert all(o.state == "observed" for o in out_apex)


def test_refine_contact_frame_pose_and_occluded_fallback():
    fps = 30.0
    obs = []
    # Incoming right->left slowly, sharp reversal + surge at frame 6 near player wrist (540, 460)
    for i in range(12):
        if i <= 6:
            x = 660.0 - 20.0 * i
            y = 460.0
        else:
            x = 540.0 + 45.0 * (i - 6)
            y = 460.0 - 15.0 * (i - 6)
        obs.append(BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9))

    poses = {i: _make_pose_at(wrist_xy=(545.0, 462.0)) for i in range(12)}
    res = refine_contact_frame(obs, t_nominal_s=4 / fps, player_poses=poses, fps=fps)
    assert res["refined"] is True
    assert res["frame_idx"] == 6
    assert res["dist_torso"] is not None and res["dist_torso"] <= 2.2
    assert res["turn_angle_deg"] is not None and res["turn_angle_deg"] >= 45.0
    assert res["reason"] == "pose_velocity_peak"

    # Occluded window -> honest fallback to nominal
    occ = [BallObservation(frame_idx=i, t_s=i / fps, state="occluded") for i in range(12)]
    fb = refine_contact_frame(occ, t_nominal_s=5 / fps, player_poses=poses, fps=fps)
    assert fb["refined"] is False
    assert fb["frame_idx"] == 5
    assert fb["reason"] == "nominal_timestamp_unrefined"


def test_ball_event_kinematics_omitted_on_legacy_and_populated_on_detect():
    legacy = BallEvent(kind="bounce_candidate", frame_idx=3, t_s=0.1, x_px=100.0, y_px=200.0, confidence=0.8)
    assert "kinematics" not in legacy.to_dict()

    fps = 30.0
    obs = [
        BallObservation(
            frame_idx=i,
            t_s=i / fps,
            state="observed",
            x_px=200.0 + 14.0 * i,
            y_px=700.0 - 6.0 * (i - 5) ** 2,
            confidence=0.9,
        )
        for i in range(11)
    ]
    events = detect_ball_events(obs, frame_size=(1920, 1080), fps=fps)
    bounces = [e for e in events if e.kind == "bounce_candidate"]
    assert len(bounces) == 1
    kin = bounces[0].kinematics
    assert kin is not None
    expected_keys = {
        "vy_pre", "vy_post", "vx_pre", "vx_post",
        "speed_before", "speed_after", "speed_drop_ratio",
        "curvature_peak", "delta_vy", "in_net_band",
        "horiz_brake", "horiz_reversal", "downward_deflection",
        "post_drop_frames", "ball_radius_px", "is_static_distractor",
        "is_velocity_outlier", "observed_frames_window", "max_gap_window",
        "gap_bridged",
    }
    assert expected_keys.issubset(kin.keys())
    assert bounces[0].to_dict()["kinematics"]["gap_bridged"] is False


def test_bounce_vs_racquet_hit_jitter_floor_and_two_frame_gap_bridge():
    fps = 30.0
    # 1) Ball reversing near wrist ABOVE ankle line -> suppressed as racquet hit
    obs = [
        BallObservation(
            frame_idx=i,
            t_s=i / fps,
            state="observed",
            x_px=470.0 + 14.0 * i,
            y_px=460.0 - 6.0 * (i - 5) ** 2,
            confidence=0.9,
        )
        for i in range(11)
    ]
    poses = {5: _make_pose_at(sho_y=400.0, hip_y=520.0, ankle_y=700.0, cx=500.0, wrist_xy=(540.0, 460.0))}
    assert detect_ball_events(obs, player_poses=poses, frame_size=(1920, 1080), fps=fps) == []
    # Without poses, same reversal is a bounce candidate
    assert len(detect_ball_events(obs, frame_size=(1920, 1080), fps=fps)) == 1

    # 2) Tiny vertical jitter (< 4 px/frame at 1080p) rejected at default threshold;
    #    non-static gentle vertical reversal allowed with explicit low min_vertical_vel_px_s override
    jitter = [
        BallObservation(
            frame_idx=i,
            t_s=i / fps,
            state="observed",
            x_px=500.0 + 0.5 * i,
            y_px=700.0 - 1.5 * abs(i - 5),
            confidence=0.9,
        )
        for i in range(11)
    ]
    assert detect_ball_events(jitter, frame_size=(1920, 1080), fps=fps) == []
    gentle_moving = [
        BallObservation(
            frame_idx=i,
            t_s=i / fps,
            state="observed",
            x_px=500.0 + 10.0 * i,
            y_px=700.0 - 1.0 * abs(i - 5),
            confidence=0.9,
        )
        for i in range(11)
    ]
    assert detect_ball_events(gentle_moving, frame_size=(1920, 1080), fps=fps) == []
    assert len(detect_ball_events(gentle_moving, frame_size=(1920, 1080), fps=fps, min_vertical_vel_px_s=15.0)) == 1

    # 3) Two-frame gap bridging emits low-confidence event tagged gap_bridged without fabricating observations
    gap2 = []
    for i in range(11):
        if i in (5, 6):
            gap2.append(BallObservation(frame_idx=i, t_s=i / fps, state="occluded"))
        else:
            y = 700.0 - 14.0 * abs(i - 5.5)
            gap2.append(BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=300.0 + 18.0 * i, y_px=y, confidence=0.9))
    assert detect_ball_events(gap2, max_occluded_gap=1, allow_two_frame_gap=False, fps=fps) == []
    bridged = detect_ball_events(gap2, max_occluded_gap=1, allow_two_frame_gap=True, fps=fps)
    assert len(bridged) == 1
    assert bridged[0].kinematics is not None and bridged[0].kinematics["gap_bridged"] is True
    assert bridged[0].confidence <= 0.42
    assert gap2[5].x_px is None and gap2[6].x_px is None


def test_net_contact_image_band_polygon_and_uncalibrated_strictness(monkeypatch: pytest.MonkeyPatch):
    import courtside.tracking.court_geom as cg_mod

    fps = 30.0
    cal = detect_court_calibration(None, manual_corners=[(200, 150), (1080, 150), (1240, 680), (40, 680)])
    # Elevated net-band polygon covering x in [100, 1180], y in [220, 340]
    poly = [(100.0, 220.0), (1180.0, 220.0), (1180.0, 340.0), (100.0, 340.0)]
    monkeypatch.setattr(cg_mod, "project_net_band_polygon", lambda _c: poly, raising=False)
    monkeypatch.setattr(
        cg_mod,
        "point_in_polygon",
        lambda x, y, p: (100.0 <= x <= 1180.0) and (220.0 <= y <= 340.0),
        raising=False,
    )

    pts = [
        (0, 500.0, 270.0),
        (1, 560.0, 272.0),
        (2, 620.0, 275.0),
        (3, 615.0, 292.0),
        (4, 610.0, 315.0),
    ]
    obs = [BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9) for i, x, y in pts]
    ev_cal = detect_ball_events(obs, court_cal=cal, fps=fps, frame_size=(1280, 720))
    net_cal = [e for e in ev_cal if e.kind == "net_contact_candidate"]
    assert len(net_cal) == 1
    assert net_cal[0].kinematics is not None and net_cal[0].kinematics["in_net_band"] is True

    # Uncalibrated 1-frame spike (no 2nd downward post frame) MUST NOT fire
    spike = obs[:4]
    assert [e for e in detect_ball_events(spike, court_cal=None, fps=fps) if e.kind == "net_contact_candidate"] == []

    # Uncalibrated sustained 2-frame drop fires with in_net_band=False & low confidence
    net_uncal = [e for e in detect_ball_events(obs, court_cal=None, fps=fps) if e.kind == "net_contact_candidate"]
    assert len(net_uncal) == 1
    assert net_uncal[0].kinematics is not None and net_uncal[0].kinematics["in_net_band"] is False
    assert net_uncal[0].confidence <= 0.48


def test_detect_rally_continuation():
    fps = 30.0
    cal = detect_court_calibration(None, manual_corners=[(200, 150), (1080, 150), (1240, 680), (40, 680)])
    # Ball travels near -> far (decreasing y_px), then crosses back far -> near (increasing y_px) after frame 5
    pts = [
        (0, 640.0, 600.0), (1, 640.0, 540.0), (2, 640.0, 480.0), (3, 640.0, 420.0), (4, 640.0, 360.0),
        (5, 640.0, 320.0),
        (10, 640.0, 300.0), (12, 640.0, 370.0), (14, 640.0, 450.0), (16, 640.0, 540.0),
    ]
    obs = [BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9) for i, x, y in pts]
    res = detect_rally_continuation(obs, 5, court_cal=cal, hit_half="near", fps=fps)
    assert res["continued"] is True
    assert res["continuation_frames"] >= 3
    assert res["net_crossed_back"] is True or res["direction_reversed"] is True

    # Opponent stroke inside post-event window
    opp_poses = {12: _make_pose_at(sho_y=260.0, hip_y=360.0, ankle_y=470.0, cx=630.0, wrist_xy=(642.0, 368.0))}
    pts_stroke = [
        (0, 600.0, 600.0), (2, 610.0, 500.0), (4, 620.0, 400.0), (5, 625.0, 350.0),
        (10, 635.0, 340.0), (12, 640.0, 365.0), (14, 520.0, 460.0), (16, 400.0, 550.0),
    ]
    obs_stroke = [BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9) for i, x, y in pts_stroke]
    res_s = detect_rally_continuation(obs_stroke, 5, opponent_poses=opp_poses, fps=fps)
    assert res_s["continued"] is True
    assert res_s["post_event_stroke_detected"] is True

    # Dead point (< 3 post frames)
    dead_res = detect_rally_continuation(obs[:7], 5, court_cal=cal, hit_half="near", fps=fps)
    assert dead_res["continued"] is False


def test_detect_kinematic_stops():
    fps = 30.0
    # Fast moving ball suddenly stopping at frame 4 and remaining near (400, 300)
    pts = [
        (0, 280.0, 300.0), (1, 310.0, 300.0), (2, 340.0, 300.0), (3, 370.0, 300.0),
        (4, 400.0, 300.0), (5, 402.0, 301.0), (6, 403.0, 301.0), (7, 403.0, 302.0),
    ]
    obs = [BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9) for i, x, y in pts]
    stops = detect_kinematic_stops(obs, fps=fps, frame_size=(1920, 1080))
    assert len(stops) == 1
    assert isinstance(stops[0], KinematicStopCandidate)
    assert stops[0].frame_idx in (4, 5)
    assert stops[0].static_after_frames >= 2
    assert stops[0].speed_drop_ratio <= 0.35
    d = stops[0].to_dict()
    assert d["frame_idx"] == stops[0].frame_idx and d["static_after_frames"] == stops[0].static_after_frames

    # Uniform fast motion -> no stops
    steady = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=100.0 + 30.0 * i, y_px=300.0, confidence=0.9)
        for i in range(10)
    ]
    assert detect_kinematic_stops(steady, fps=fps, frame_size=(1920, 1080)) == []


@pytest.mark.parametrize("w, h", [(640, 360), (1920, 1080), (3840, 2160)])
def test_resolution_scaling_uniformity_360p_1080p_4k(w: int, h: int):
    fps = 30.0
    s = h / 1080.0
    frames = [np.zeros((h, w, 3), dtype=np.uint8) for _ in range(11)]

    def fake_detect(_frames, idx):
        x = (300.0 + 18.0 * idx) * s
        y = (700.0 - 8.0 * (idx - 5) ** 2) * s
        return [(x, y, 0.90)]

    obs = track_ball_sequence(frames, CallableBallBackend(fake_detect), fps=fps, frame_size=(w, h))
    assert all(o.state == "observed" for o in obs)
    events = detect_ball_events(obs, fps=fps, frame_size=(w, h))
    bounces = [e for e in events if e.kind == "bounce_candidate"]
    assert len(bounces) == 1
    assert bounces[0].frame_idx == 5


def test_real_footage_sharp_bounce_reversal_tracked_without_dropping():
    # Mirrors real 1080p TrackNetV4 bounces (~51k-72k px/s^2 vertical reversals)
    # from alcaraz_long_src.mp4 (vy: +1509 -> -189) and alcaraz_sv2_src.mp4 (+1464 -> -936).
    frames = [np.zeros((1080, 1920, 3), dtype=np.uint8) for _ in range(11)]
    pts_sv2 = [
        (1210.0, 580.0), (1217.0, 630.0), (1224.0, 681.0), (1230.7, 732.7),
        (1237.5, 781.5),  # bounce apex (vy_in ~ +1464 px/s)
        (1240.0, 750.3),  # sharp rebound (vy_out ~ -936 px/s -> ~72k px/s^2!)
        (1245.6, 714.7), (1252.0, 676.0), (1260.0, 634.0), (1268.0, 592.0), (1276.0, 550.0),
    ]

    def fake_sv2(_frames, idx):
        x, y = pts_sv2[idx]
        c = 0.71 if idx == 5 else 0.90
        if idx == 5:
            # Competing low-conf far position-teleport distractor must still be ignored
            return [(x, y, c), (x + 220.0, y + 180.0, 0.99)]
        return [(x, y, c)]

    obs = track_ball_sequence(
        frames, CallableBallBackend(fake_sv2), fps=30.0, frame_size=(1920, 1080)
    )
    assert all(o.state == "observed" for o in obs), [(o.frame_idx, o.state) for o in obs]
    events = detect_ball_events(obs, fps=30.0, frame_size=(1920, 1080))
    bounces = [e for e in events if e.kind == "bounce_candidate"]
    assert len(bounces) == 1
    assert bounces[0].frame_idx == 4

    # Huge position-teleport outlier is still rejected honestly
    pts_long_bad = list(pts_sv2)
    pts_long_bad[5] = (1480.0, 990.0)
    obs_bad = track_ball_sequence(
        frames,
        CallableBallBackend(lambda _f, i: [(pts_long_bad[i][0], pts_long_bad[i][1], 0.99)]),
        fps=30.0,
        frame_size=(1920, 1080),
    )
    assert obs_bad[5].state == "occluded" and obs_bad[5].x_px is None and obs_bad[5].y_px is None


def test_uncalibrated_net_contact_rejects_speeding_up_top_of_frame_lob():
    fps = 30.0
    # Mirrors courtlevel_1200_1500 f=148: top 15% of 1080p frame (y=157),
    # low |vx_pre| (~41 px/s), slight vx wobble (+41 -> -14), speeding UP (drop=1.10).
    pts_top_lob = [
        (0, 941.0, 117.0),
        (1, 942.8, 137.0),
        (2, 944.2, 157.3),
        (3, 943.7, 179.4),
        (4, 943.3, 202.0),
        (5, 942.9, 226.0),
    ]
    obs_top = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9)
        for i, x, y in pts_top_lob
    ]
    events_top = detect_ball_events(obs_top, court_cal=None, fps=fps, frame_size=(1920, 1080))
    assert [e for e in events_top if e.kind == "net_contact_candidate"] == []

    # Same kinematics shifted to mid-frame (y=500) still rejected (no speed drop + low vx_pre)
    obs_mid = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y + 340.0, confidence=0.9)
        for i, x, y in pts_top_lob
    ]
    events_mid = detect_ball_events(obs_mid, court_cal=None, fps=fps, frame_size=(1920, 1080))
    assert [e for e in events_mid if e.kind == "net_contact_candidate"] == []

    # Genuine mid-frame horizontal net impact (speed drops >45%, |vx_pre|>>80, reversal, downward >=2f) still fires
    pts_real_net = [
        (0, 600.0, 500.0), (1, 640.0, 500.0), (2, 680.0, 500.0),
        (3, 675.0, 515.0), (4, 670.0, 535.0),
    ]
    obs_real = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9)
        for i, x, y in pts_real_net
    ]
    events_real = detect_ball_events(obs_real, court_cal=None, fps=fps, frame_size=(1920, 1080))
    net_real = [e for e in events_real if e.kind == "net_contact_candidate"]
    assert len(net_real) == 1
    assert net_real[0].confidence <= 0.48


def test_uncalibrated_rally_continuation_requires_sustained_return_arc():
    fps = 30.0
    # Short 4-frame post-event reversal without court_cal or opponent_poses -> ambiguous!
    pts_short = [
        (0, 640.0, 600.0), (1, 640.0, 560.0), (2, 640.0, 520.0), (3, 640.0, 480.0),
        (9, 640.0, 490.0), (10, 640.0, 505.0), (11, 640.0, 520.0), (12, 640.0, 535.0),
    ]
    obs_short = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9)
        for i, x, y in pts_short
    ]
    res_short = detect_rally_continuation(obs_short, 3, court_cal=None, opponent_poses=None, fps=fps, frame_size=(1920, 1080))
    assert res_short["continued"] is False
    assert res_short["reason"] == "uncalibrated_ambiguous_reversal"

    # Sustained coherent return arc (>=5 post frames, >=120 px net displacement, consistent heading) -> continued!
    pts_long = [
        (0, 640.0, 600.0), (1, 640.0, 560.0), (2, 640.0, 520.0), (3, 640.0, 480.0),
        (9, 640.0, 470.0), (10, 645.0, 510.0), (11, 650.0, 550.0), (12, 655.0, 595.0), (13, 660.0, 640.0),
    ]
    obs_long = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9)
        for i, x, y in pts_long
    ]
    res_long = detect_rally_continuation(obs_long, 3, court_cal=None, opponent_poses=None, fps=fps, frame_size=(1920, 1080))
    assert res_long["continued"] is True
    assert res_long["reason"] == "sustained_return_arc_uncalibrated"


def test_rally_continuation_rejects_horizon_and_supersonic_net_crossing():
    fps = 30.0
    # Use identity-like homography scaled to pixels: x_m = x_px / 40, y_m = y_px / 40
    # so NET_Y_M = 11.885m corresponds to y_px = 475.4, court y in [0, 950.8].
    H = np.diag([1.0 / 40.0, 1.0 / 40.0, 1.0]).astype(np.float64)
    cal = type("SimpleCal", (), {"H": H, "frame_size": (1920, 1080)})()

    # 1) Above-horizon / >55 m/s jump right after near-baseline bounce (23.1m -> -1.0m -> 9.0m in 2 frames)
    bad_pts = [
        (0, 200.0, 760.0), (1, 200.0, 820.0), (2, 200.0, 880.0), (3, 200.0, 924.0),  # y_m=23.1m
        (8, 200.0, -40.0),   # above horizon y_m=-1.0m (out of corridor!)
        (9, 200.0, 360.0),   # y_m=9.0m (jump > 55 m/s from 23.1m!)
        (10, 200.0, 350.0),
        (11, 200.0, 340.0),
    ]
    obs_bad = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9)
        for i, x, y in bad_pts
    ]
    res_bad = detect_rally_continuation(obs_bad, 3, court_cal=cal, hit_half="near", fps=fps)
    assert res_bad["net_crossed_back"] is False
    assert res_bad["continued"] is False

    # 2) Single-frame dip across net without >=2 consecutive opposite-side frames -> False
    single_dip = [
        (0, 200.0, 560.0), (1, 200.0, 520.0), (2, 200.0, 480.0), (3, 200.0, 440.0),  # y_m=11.0m
        (8, 200.0, 460.0), (9, 200.0, 505.0),  # only 1 frame >= 12.385m (505/40 = 12.625)
        (10, 200.0, 465.0), (11, 200.0, 450.0),
    ]
    obs_dip = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9)
        for i, x, y in single_dip
    ]
    res_dip = detect_rally_continuation(obs_dip, 3, court_cal=cal, hit_half="near", fps=fps)
    assert res_dip["net_crossed_back"] is False

    # 3) Realistic multi-frame return crossing NET_Y_M at ~20 m/s (~0.67m/frame = 26.7 px/frame)
    good_pts = [
        (0, 200.0, 560.0), (1, 200.0, 533.0), (2, 200.0, 506.0), (3, 200.0, 440.0),  # far side y_m=11.0m
        (8, 200.0, 470.0),   # 11.75m
        (9, 200.0, 498.0),   # 12.45m (>= 12.385m)
        (10, 200.0, 525.0),  # 13.125m (>= 12.385m) -> 2 consecutive!
        (11, 200.0, 552.0),  # 13.80m
    ]
    obs_good = [
        BallObservation(frame_idx=i, t_s=i / fps, state="observed", x_px=x, y_px=y, confidence=0.9)
        for i, x, y in good_pts
    ]
    res_good = detect_rally_continuation(obs_good, 3, court_cal=cal, hit_half="near", fps=fps)
    assert res_good["net_crossed_back"] is True
    assert res_good["continued"] is True

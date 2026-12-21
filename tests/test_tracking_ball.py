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
    MotionColorFallbackBackend,
    TrackNetONNXBackend,
    create_ball_backend,
    detect_ball_events,
    onnxruntime_available,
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

    obs = track_ball_sequence(frames, backend, fps=30.0, max_missed=2)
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

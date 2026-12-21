"""Frame-by-frame small-fast-object ball tracking with honest occlusion state.

Tracks a tennis ball across point/error windows without ever fabricating
coordinates during occlusion, blur, or disappearance:

- ``state == "observed"``: direct detector hit within the Kalman gate.
  ``x_px`` and ``y_px`` hold the detected pixel coordinates.
- ``state in ("occluded", "out_of_frame", "lost")``: ``x_px`` and ``y_px``
  are ALWAYS ``None``. Internal Kalman predictions live strictly in
  ``predicted_px_internal_only`` for re-acquisition gating and are omitted
  from exported JSON (``to_dict()``).

Supports:
- ``TrackNetONNXBackend``: TrackNetV3-class temporal heatmap model via ONNX
  Runtime when ``onnxruntime`` and a weights file are available.
- ``MotionColorFallbackBackend``: genuine OpenCV 3-frame double differencing
  fused with yellow/green HSV tennis-ball contour detection (works with zero
  external weights).
- ``CallableBallBackend``: deterministic callable wrapper for unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence, runtime_checkable

import cv2
import numpy as np

BallFrameState = Literal["observed", "occluded", "out_of_frame", "lost"]
BallEventKind = Literal["bounce_candidate", "net_contact_candidate"]

NET_Y_M = 23.77 / 2.0  # 11.885 m


def onnxruntime_available() -> bool:
    """Return True if onnxruntime can be imported."""
    try:
        import onnxruntime  # noqa: F401

        return True
    except ImportError:
        return False


@dataclass
class BallObservation:
    """Single-frame ball tracking record.

    Strict honesty invariant: ``x_px`` and ``y_px`` MUST be ``None`` whenever
    ``state != "observed"``.
    """

    frame_idx: int
    t_s: float
    state: BallFrameState
    x_px: float | None = None
    y_px: float | None = None
    confidence: float = 0.0
    source: str = ""
    predicted_px_internal_only: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.state != "observed":
            if self.x_px is not None or self.y_px is not None:
                raise ValueError(
                    f"BallObservation honesty violation at frame {self.frame_idx}: "
                    f"state={self.state!r} requires x_px=None and y_px=None, "
                    f"got ({self.x_px}, {self.y_px})"
                )
        else:
            if self.x_px is None or self.y_px is None:
                raise ValueError(
                    f"BallObservation at frame {self.frame_idx}: "
                    f"state='observed' requires finite x_px and y_px"
                )
        self.confidence = float(np.clip(self.confidence, 0.0, 1.0))

    def to_dict(self) -> dict[str, Any]:
        """Export JSON-safe dict strictly excluding internal Kalman predictions."""
        return {
            "frame_idx": int(self.frame_idx),
            "t_s": round(float(self.t_s), 4),
            "state": self.state,
            "x_px": round(float(self.x_px), 2) if self.x_px is not None else None,
            "y_px": round(float(self.y_px), 2) if self.y_px is not None else None,
            "confidence": round(float(self.confidence), 4),
            "source": self.source,
        }


@dataclass(frozen=True)
class BallEvent:
    """Candidate physical event inferred from observed ball kinematics."""

    kind: BallEventKind
    frame_idx: int
    t_s: float
    x_px: float
    y_px: float
    x_m: float | None = None
    y_m: float | None = None
    confidence: float = 0.0
    reason: str = ""
    pre_frame_idx: int | None = None
    post_frame_idx: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "frame_idx": int(self.frame_idx),
            "t_s": round(float(self.t_s), 4),
            "x_px": round(float(self.x_px), 2),
            "y_px": round(float(self.y_px), 2),
            "x_m": round(float(self.x_m), 3) if self.x_m is not None else None,
            "y_m": round(float(self.y_m), 3) if self.y_m is not None else None,
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
            "pre_frame_idx": self.pre_frame_idx,
            "post_frame_idx": self.post_frame_idx,
        }


# ---------------- detector backends ----------------


@runtime_checkable
class BallDetectorBackend(Protocol):
    """Protocol implemented by all ball detector backends."""

    name: str

    def detect(
        self, frames: Sequence[np.ndarray], frame_idx: int
    ) -> list[tuple[float, float, float]]:
        """Return candidate detections ``[(x_px, y_px, confidence), ...]``."""
        ...


class CallableBallBackend:
    """Adapter wrapping a callable ``(frames, frame_idx) -> [(x, y, conf), ...]``.

    Useful for unit tests and synthetic trajectories.
    """

    def __init__(
        self,
        fn: Callable[[Sequence[np.ndarray], int], list[tuple[float, float, float]]],
        name: str = "synthetic",
    ) -> None:
        self._fn = fn
        self.name = name

    def detect(
        self, frames: Sequence[np.ndarray], frame_idx: int
    ) -> list[tuple[float, float, float]]:
        return list(self._fn(frames, frame_idx))


class TrackNetONNXBackend:
    """TrackNetV3-class temporal heatmap ball detector via ONNX Runtime.

    Accepts a 3-frame temporal stack and decodes the peak heatmap response back
    into native frame pixel coordinates. Fails cleanly when ``onnxruntime`` is
    not installed or the supplied weights path does not exist.
    """

    name = "tracknet_onnx"

    def __init__(
        self,
        weights_path: str | Path,
        *,
        providers: Sequence[str] | None = None,
        input_width: int = 512,
        input_height: int = 288,
        heatmap_threshold: float = 0.5,
        temporal_frames: int = 3,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "TrackNetONNXBackend requires 'onnxruntime' (install with "
                "pip install 'courtside[tracking]') or use MotionColorFallbackBackend."
            ) from exc

        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"TrackNet ONNX weights not found: {path}"
            )

        self.weights_path = path
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.heatmap_threshold = float(heatmap_threshold)
        self.temporal_frames = max(1, int(temporal_frames))

        if providers is None:
            avail = set(ort.get_available_providers())
            chosen = [
                p
                for p in ("CUDAExecutionProvider", "CoreMLExecutionProvider", "CPUExecutionProvider")
                if p in avail
            ]
            providers = chosen or ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(str(path), providers=list(providers))
        inp = self.session.get_inputs()[0]
        self._input_name = inp.name
        self._input_shape = inp.shape

    @staticmethod
    def is_available(weights_path: str | Path | None = None) -> bool:
        if not onnxruntime_available():
            return False
        if weights_path is None:
            return False
        return Path(weights_path).is_file()

    def _preprocess(self, frames: Sequence[np.ndarray], frame_idx: int) -> np.ndarray:
        half = self.temporal_frames // 2
        imgs: list[np.ndarray] = []
        n = len(frames)
        for offset in range(-half, -half + self.temporal_frames):
            idx = int(np.clip(frame_idx + offset, 0, n - 1))
            f = frames[idx]
            if f.ndim == 2:
                rgb = cv2.cvtColor(f, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(
                rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR
            )
            imgs.append(resized.astype(np.float32) / 255.0)
        stacked = np.concatenate(imgs, axis=2)  # (H, W, 3*T)
        # Adapt to NCHW (default for PyTorch/TrackNet exports) vs NHWC
        if len(self._input_shape) == 4 and self._input_shape[1] in (3 * self.temporal_frames, 3):
            tensor = np.transpose(stacked, (2, 0, 1))[None, ...]
        else:
            tensor = stacked[None, ...]
        return np.ascontiguousarray(tensor, dtype=np.float32)

    def _decode_heatmap(
        self, output: np.ndarray, orig_w: int, orig_h: int
    ) -> list[tuple[float, float, float]]:
        hm = np.asarray(output, dtype=np.float32)
        while hm.ndim > 2:
            if hm.shape[0] == 1:
                hm = hm[0]
            else:
                hm = hm[-1]  # last channel/frame heatmap
        if hm.max() > 1.0 or hm.min() < 0.0:
            hm = 1.0 / (1.0 + np.exp(-np.clip(hm, -20.0, 20.0)))
        mask = (hm >= self.heatmap_threshold).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        sx = orig_w / float(hm.shape[1])
        sy = orig_h / float(hm.shape[0])
        cands: list[tuple[float, float, float]] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            patch = hm[y : y + h, x : x + w]
            peak = float(patch.max())
            m = cv2.moments(patch)
            if m["m00"] > 1e-6:
                cx = (x + m["m10"] / m["m00"]) * sx
                cy = (y + m["m01"] / m["m00"]) * sy
            else:
                cx = (x + w / 2.0) * sx
                cy = (y + h / 2.0) * sy
            cands.append((cx, cy, peak))
        cands.sort(key=lambda r: -r[2])
        return cands[:5]

    def detect(
        self, frames: Sequence[np.ndarray], frame_idx: int
    ) -> list[tuple[float, float, float]]:
        if not frames or not (0 <= frame_idx < len(frames)):
            return []
        cur = frames[frame_idx]
        orig_h, orig_w = cur.shape[:2]
        inp = self._preprocess(frames, frame_idx)
        out = self.session.run(None, {self._input_name: inp})
        return self._decode_heatmap(out[0], orig_w, orig_h)


class MotionColorFallbackBackend:
    """OpenCV 3-frame double differencing + yellow/green HSV ball color filter.

    Requires zero external model weights; works cleanly on both real court
    footage and synthetic BGR/grayscale OpenCV test frames.
    """

    name = "motion_color_fallback"

    def __init__(
        self,
        *,
        diff_threshold: int = 20,
        min_area: float = 4.0,
        max_area: float = 900.0,
        max_aspect_ratio: float = 4.0,
        hsv_low: tuple[int, int, int] = (20, 60, 100),
        hsv_high: tuple[int, int, int] = (55, 255, 255),
        min_color_frac: float = 0.20,
        allow_motion_only: bool = True,
    ) -> None:
        self.diff_threshold = int(diff_threshold)
        self.min_area = float(min_area)
        self.max_area = float(max_area)
        self.max_aspect_ratio = float(max_aspect_ratio)
        self.hsv_low = hsv_low
        self.hsv_high = hsv_high
        self.min_color_frac = float(min_color_frac)
        self.allow_motion_only = bool(allow_motion_only)

    @staticmethod
    def _to_gray(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def detect(
        self, frames: Sequence[np.ndarray], frame_idx: int
    ) -> list[tuple[float, float, float]]:
        n = len(frames)
        if n < 3 or frame_idx <= 0 or frame_idx >= n - 1:
            return []
        prev_f, cur_f, next_f = frames[frame_idx - 1], frames[frame_idx], frames[frame_idx + 1]
        if prev_f.shape[:2] != cur_f.shape[:2] or next_f.shape[:2] != cur_f.shape[:2]:
            return []

        g_prev = self._to_gray(prev_f)
        g_cur = self._to_gray(cur_f)
        g_next = self._to_gray(next_f)

        d1 = cv2.absdiff(g_cur, g_prev)
        d2 = cv2.absdiff(g_cur, g_next)
        motion = cv2.bitwise_and(d1, d2)
        _, th = cv2.threshold(motion, self.diff_threshold, 255, cv2.THRESH_BINARY)
        th = cv2.dilate(th, np.ones((3, 3), np.uint8), iterations=1)

        color_mask: np.ndarray | None = None
        if cur_f.ndim == 3 and cur_f.shape[2] == 3:
            hsv = cv2.cvtColor(cur_f, cv2.COLOR_BGR2HSV)
            color_mask = cv2.inRange(hsv, self.hsv_low, self.hsv_high)

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands: list[tuple[float, float, float]] = []
        for c in contours:
            area = cv2.contourArea(c)
            if not (self.min_area <= area <= self.max_area):
                continue
            x, y, w, h = cv2.boundingRect(c)
            aspect = max(w, h) / max(1, min(w, h))
            if aspect > self.max_aspect_ratio:
                continue
            peri = cv2.arcLength(c, True)
            circularity = (4.0 * np.pi * area / (peri * peri)) if peri > 1e-6 else 0.0
            cx = x + w / 2.0
            cy = y + h / 2.0

            color_frac = 0.0
            if color_mask is not None:
                patch = color_mask[y : y + h, x : x + w]
                color_frac = float(np.count_nonzero(patch)) / max(1, patch.size)

            if color_mask is not None and color_frac >= self.min_color_frac:
                conf = float(np.clip(0.45 + 0.35 * color_frac + 0.20 * min(1.0, circularity), 0.0, 0.92))
            elif self.allow_motion_only:
                # Motion-only candidate (lower confidence than color-confirmed hit)
                conf = float(np.clip(0.32 + 0.22 * min(1.0, circularity), 0.0, 0.60))
            else:
                continue

            cands.append((cx, cy, conf))

        cands.sort(key=lambda r: -r[2])
        return cands[:5]


def create_ball_backend(
    weights_path: str | Path | None = None,
    *,
    prefer_onnx: bool = True,
    fallback_on_missing: bool = True,
) -> BallDetectorBackend:
    """Create the best available ball detector backend."""
    if prefer_onnx and weights_path is not None:
        if TrackNetONNXBackend.is_available(weights_path):
            return TrackNetONNXBackend(weights_path)
        if not fallback_on_missing:
            # Trigger the informative ImportError / FileNotFoundError
            return TrackNetONNXBackend(weights_path)
    return MotionColorFallbackBackend()


# ---------------- parabolic / constant-acceleration Kalman filter ----------------


class _ParabolicKalman2D:
    """6-state constant-acceleration Kalman filter: [x, y, vx, vy, ax, ay]."""

    def __init__(self, dt: float = 1.0 / 30.0) -> None:
        self.dt = max(1e-4, float(dt))
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 1e3
        self.initialized = False
        self._build_matrices(self.dt)

    def _build_matrices(self, dt: float) -> None:
        dt2 = 0.5 * dt * dt
        self.F = np.array(
            [
                [1.0, 0.0, dt, 0.0, dt2, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0, dt2],
                [0.0, 0.0, 1.0, 0.0, dt, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.0, 0.0, 0.90, 0.0],  # mild accel damping
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.90],
            ],
            dtype=np.float64,
        )
        self.H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        self.Q = np.diag([4.0, 4.0, 4.0e4, 4.0e4, 1.0e5, 1.0e5])
        self.R = np.diag([4.0, 4.0])

    def init_state(self, x: float, y: float) -> None:
        self.x[:] = [x, y, 0.0, 0.0, 0.0, 0.0]
        self.P = np.diag([4.0, 4.0, 2.5e6, 2.5e6, 1.0e5, 1.0e5])
        self.initialized = True

    def reset(self) -> None:
        self.x[:] = 0.0
        self.P = np.eye(6, dtype=np.float64) * 1e3
        self.initialized = False

    def predict(self) -> tuple[float, float]:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return float(self.x[0]), float(self.x[1])

    def update(self, mx: float, my: float) -> tuple[float, float]:
        z = np.array([mx, my], dtype=np.float64)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I = np.eye(6, dtype=np.float64)
        self.P = (I - K @ self.H) @ self.P
        return float(self.x[0]), float(self.x[1])


def track_ball_sequence(
    frames: Sequence[np.ndarray],
    backend: BallDetectorBackend,
    *,
    fps: float = 30.0,
    start_t_s: float = 0.0,
    min_conf: float = 0.25,
    max_missed: int = 8,
    gate_radius_px: float = 120.0,
    gate_expand_per_miss_px: float = 25.0,
    frame_size: tuple[int, int] | None = None,
) -> list[BallObservation]:
    """Track a tennis ball across ``frames`` with strict occlusion honesty.

    Occluded, out-of-frame, and lost frames ALWAYS have ``x_px=None`` and
    ``y_px=None``. Internal Kalman predictions are stored solely in
    ``predicted_px_internal_only`` for re-acquisition gating.
    """
    if not frames:
        return []
    eff_fps = float(fps) if fps > 0 else 30.0
    if frame_size is not None:
        fw, fh = int(frame_size[0]), int(frame_size[1])
    else:
        fh, fw = frames[0].shape[:2]

    kf = _ParabolicKalman2D(dt=1.0 / eff_fps)
    observations: list[BallObservation] = []
    missed = 0

    for idx in range(len(frames)):
        t_s = start_t_s + idx / eff_fps
        raw_cands = backend.detect(frames, idx)
        cands = [
            (float(x), float(y), float(c))
            for x, y, c in raw_cands
            if float(c) >= min_conf
        ]

        pred_xy: tuple[float, float] | None = None
        if kf.initialized:
            pred_xy = kf.predict()

        matched: tuple[float, float, float] | None = None
        if cands:
            if not kf.initialized:
                matched = max(cands, key=lambda r: r[2])
            else:
                assert pred_xy is not None
                px, py = pred_xy
                radius = gate_radius_px + missed * gate_expand_per_miss_px
                in_gate = [
                    (np.hypot(x - px, y - py), x, y, c)
                    for x, y, c in cands
                    if np.hypot(x - px, y - py) <= radius
                ]
                if in_gate:
                    # Prefer close, high-confidence match
                    _, mx, my, mc = min(in_gate, key=lambda r: r[0] - 20.0 * r[3])
                    matched = (mx, my, mc)

        if matched is not None:
            mx, my, mc = matched
            if not kf.initialized:
                kf.init_state(mx, my)
            else:
                kf.update(mx, my)
            missed = 0
            observations.append(
                BallObservation(
                    frame_idx=idx,
                    t_s=t_s,
                    state="observed",
                    x_px=mx,
                    y_px=my,
                    confidence=mc,
                    source=backend.name,
                    predicted_px_internal_only=pred_xy,
                )
            )
            continue

        # No matched observation — NEVER emit x_px/y_px!
        if not kf.initialized:
            observations.append(
                BallObservation(
                    frame_idx=idx,
                    t_s=t_s,
                    state="lost",
                    x_px=None,
                    y_px=None,
                    confidence=0.0,
                    source=backend.name,
                    predicted_px_internal_only=None,
                )
            )
            continue

        assert pred_xy is not None
        px, py = pred_xy
        missed += 1

        if px < 0.0 or px >= fw or py < 0.0 or py >= fh:
            state: BallFrameState = "out_of_frame"
            if missed > max_missed:
                kf.reset()
        elif missed <= max_missed:
            state = "occluded"
        else:
            state = "lost"
            kf.reset()

        observations.append(
            BallObservation(
                frame_idx=idx,
                t_s=t_s,
                state=state,
                x_px=None,
                y_px=None,
                confidence=0.0,
                source=backend.name,
                predicted_px_internal_only=(round(px, 2), round(py, 2)),
            )
        )

    return observations


# ---------------- bounce & net-contact event detection ----------------


def detect_ball_events(
    observations: Sequence[BallObservation],
    court_cal: Any | None = None,
    *,
    max_occluded_gap: int = 1,
    min_vertical_vel_px_s: float = 40.0,
    min_speed_drop_ratio: float = 0.55,
    net_band_m: float = 1.6,
    min_separation_frames: int = 5,
) -> list[BallEvent]:
    """Detect bounce and net-contact candidates from observed ball frames.

    Honesty rule: NEVER emits a bounce or net contact purely inside an
    occluded gap. If the gap between the nearest observed frames surrounding a
    velocity reversal exceeds ``max_occluded_gap``, the candidate is rejected.
    """
    obs = [o for o in observations if o.state == "observed" and o.x_px is not None and o.y_px is not None]
    if len(obs) < 3:
        return []

    def _project_court(x_px: float, y_px: float) -> tuple[float | None, float | None]:
        if court_cal is None:
            return None, None
        H = getattr(court_cal, "H", court_cal)
        if H is None:
            return None, None
        pt = cv2.perspectiveTransform(
            np.array([[[x_px, y_px]]], dtype=np.float32), np.asarray(H, dtype=np.float32)
        )[0, 0]
        xm, ym = float(pt[0]), float(pt[1])
        if -5.0 <= xm <= 16.0 and -5.0 <= ym <= 29.0:
            return xm, ym
        return None, None

    events: list[BallEvent] = []
    last_bounce_frame = -10_000
    last_net_frame = -10_000

    for i in range(1, len(obs) - 1):
        prev_o, cur_o, next_o = obs[i - 1], obs[i], obs[i + 1]
        gap_before = cur_o.frame_idx - prev_o.frame_idx - 1
        gap_after = next_o.frame_idx - cur_o.frame_idx - 1
        # Reject events spanning an occluded gap
        if gap_before > max_occluded_gap or gap_after > max_occluded_gap:
            continue

        dt1 = max(1e-4, cur_o.t_s - prev_o.t_s)
        dt2 = max(1e-4, next_o.t_s - cur_o.t_s)
        assert prev_o.x_px is not None and prev_o.y_px is not None
        assert cur_o.x_px is not None and cur_o.y_px is not None
        assert next_o.x_px is not None and next_o.y_px is not None

        vx1 = (cur_o.x_px - prev_o.x_px) / dt1
        vy1 = (cur_o.y_px - prev_o.y_px) / dt1
        vx2 = (next_o.x_px - cur_o.x_px) / dt2
        vy2 = (next_o.y_px - cur_o.y_px) / dt2
        s1 = float(np.hypot(vx1, vy1))
        s2 = float(np.hypot(vx2, vy2))

        xm, ym = _project_court(cur_o.x_px, cur_o.y_px)

        # 1) Bounce candidate: sharp downward->upward reversal in image plane (y down)
        if (
            vy1 >= min_vertical_vel_px_s
            and vy2 <= -min_vertical_vel_px_s
            and (cur_o.frame_idx - last_bounce_frame) >= min_separation_frames
        ):
            mag = min(1.0, (abs(vy1) + abs(vy2)) / 600.0)
            conf = float(np.clip(0.55 * min(prev_o.confidence, cur_o.confidence, next_o.confidence) + 0.45 * mag, 0.25, 0.95))
            events.append(
                BallEvent(
                    kind="bounce_candidate",
                    frame_idx=cur_o.frame_idx,
                    t_s=cur_o.t_s,
                    x_px=cur_o.x_px,
                    y_px=cur_o.y_px,
                    x_m=xm,
                    y_m=ym,
                    confidence=conf,
                    reason="vertical_velocity_reversal",
                    pre_frame_idx=prev_o.frame_idx,
                    post_frame_idx=next_o.frame_idx,
                )
            )
            last_bounce_frame = cur_o.frame_idx
            continue

        # 2) Net contact candidate: sudden speed drop / horizontal braking or reversal + drop near net plane
        near_net = ym is not None and abs(ym - NET_Y_M) <= net_band_m
        speed_drop = s1 >= min_vertical_vel_px_s and (s2 / max(1e-4, s1)) <= (1.0 - min_speed_drop_ratio)
        horiz_brake = abs(vx1) >= min_vertical_vel_px_s * 0.5 and abs(vx2) <= 0.35 * abs(vx1)
        horiz_reversal = (vx1 * vx2 < 0.0) and abs(vx1) >= min_vertical_vel_px_s * 0.5
        dropping_after = vy2 >= 0.0

        if (
            (near_net and (speed_drop or horiz_brake or horiz_reversal) and dropping_after)
            or (court_cal is None and (speed_drop or horiz_brake) and horiz_reversal and dropping_after)
        ) and (cur_o.frame_idx - last_net_frame) >= min_separation_frames:
            drop_strength = float(np.clip(1.0 - min(s2 / max(1e-4, s1), abs(vx2) / max(1e-4, abs(vx1))), 0.0, 1.0))
            conf = float(np.clip(0.45 * min(prev_o.confidence, cur_o.confidence, next_o.confidence) + 0.45 * drop_strength + (0.10 if near_net else 0.0), 0.20, 0.92))
            events.append(
                BallEvent(
                    kind="net_contact_candidate",
                    frame_idx=cur_o.frame_idx,
                    t_s=cur_o.t_s,
                    x_px=cur_o.x_px,
                    y_px=cur_o.y_px,
                    x_m=xm,
                    y_m=ym,
                    confidence=conf,
                    reason="net_plane_deceleration_drop" if near_net else "deceleration_reversal_drop",
                    pre_frame_idx=prev_o.frame_idx,
                    post_frame_idx=next_o.frame_idx,
                )
            )
            last_net_frame = cur_o.frame_idx

    return events

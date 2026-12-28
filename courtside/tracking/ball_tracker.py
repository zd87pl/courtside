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
- ``TrackNetONNXBackend``: TrackNetV4 Type B temporal heatmap model via ONNX
  Runtime (``(B, 9, 288, 512)`` RGB NCHW -> ``(B, 3, 288, 512)`` sigmoid
  heatmaps) when ``onnxruntime`` and a weights file are available.
- ``MotionColorFallbackBackend``: genuine OpenCV 3-frame double differencing
  fused with yellow/green HSV tennis-ball contour detection (works with zero
  external weights).
- ``CallableBallBackend``: deterministic callable wrapper for unit tests.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Protocol, Sequence, runtime_checkable

import cv2
import numpy as np

BallFrameState = Literal["observed", "occluded", "out_of_frame", "lost"]
BallEventKind = Literal["bounce_candidate", "net_contact_candidate"]

NET_Y_M = 23.77 / 2.0  # 11.885 m

_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACKNET_ONNX_PATH = Path("weights/tracknetv4_type_b_tennis.onnx")
ENV_TRACKNET_ONNX = "COURTSIDE_TRACKNET_ONNX"
ENV_TRACKNET_WEIGHTS = "COURTSIDE_TRACKNET_WEIGHTS"
_PROVIDER_PRIORITY = (
    "CoreMLExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)

# COCO-17 pose keypoint indices & confidence floor (matching courtside.pose)
_POSE_CONF_MIN = 0.5
_L_SHO, _R_SHO = 5, 6
_L_WRI, _R_WRI = 9, 10
_L_HIP, _R_HIP = 11, 12
_L_ANK, _R_ANK = 15, 16


def _resolution_scale(frame_h: int | float | None) -> float:
    """Height scale relative to 1080p reference."""
    if frame_h is None or float(frame_h) <= 0.0:
        return 1.0
    return float(max(0.15, float(frame_h) / 1080.0))


def _infer_fps(observations: Sequence[BallObservation], default: float = 30.0) -> float:
    """Estimate fps from median positive frame delta across observations."""
    obs = sorted((o for o in observations if math.isfinite(o.t_s)), key=lambda o: o.frame_idx)
    dts: list[float] = []
    for a, b in zip(obs[:-1], obs[1:]):
        df = b.frame_idx - a.frame_idx
        dt = b.t_s - a.t_s
        if df > 0 and dt > 1e-5:
            dts.append(dt / df)
    if not dts:
        return float(default) if default > 0 else 30.0
    med_dt = float(np.median(dts))
    return float(np.clip(1.0 / med_dt, 5.0, 240.0)) if med_dt > 1e-5 else float(default)


def _infer_frame_size(
    court_cal: Any | None = None,
    frame_size: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    if frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
        return int(frame_size[0]), int(frame_size[1])
    if court_cal is not None:
        fs = getattr(court_cal, "frame_size", None)
        if fs is not None and len(fs) == 2 and fs[0] > 0 and fs[1] > 0:
            return int(fs[0]), int(fs[1])
    return None


def _project_court_pt(
    court_cal: Any | None, x_px: float, y_px: float
) -> tuple[float | None, float | None]:
    """Project image pixels to court meters using ``court_cal.H`` or raw H."""
    if court_cal is None:
        return None, None
    H = getattr(court_cal, "H", court_cal)
    if H is None:
        return None, None
    H_arr = np.asarray(H, dtype=np.float32)
    if H_arr.shape != (3, 3):
        return None, None
    pt = cv2.perspectiveTransform(
        np.array([[[float(x_px), float(y_px)]]], dtype=np.float32), H_arr
    )[0, 0]
    xm, ym = float(pt[0]), float(pt[1])
    if math.isfinite(xm) and math.isfinite(ym) and -5.0 <= xm <= 16.0 and -5.0 <= ym <= 29.0:
        return xm, ym
    return None, None


def _extract_poses_at_frame(player_poses: Any | None, frame_idx: int) -> list[Any]:
    """Normalize dict/list/single FramePose-like containers at ``frame_idx``."""
    if player_poses is None:
        return []
    entry: Any = None
    if isinstance(player_poses, dict):
        entry = player_poses.get(frame_idx)
    elif isinstance(player_poses, (list, tuple)):
        if 0 <= frame_idx < len(player_poses):
            entry = player_poses[frame_idx]
    else:
        return []
    if entry is None:
        return []
    if isinstance(entry, (list, tuple)):
        return [p for p in entry if p is not None and getattr(p, "kpts", None) is not None]
    if getattr(entry, "kpts", None) is not None:
        return [entry]
    return []


def _pose_geometry(pose: Any, s_h: float = 1.0) -> dict[str, Any] | None:
    """Extract torso length, center, wrist points, and ankle line from COCO-17 pose."""
    kpts_raw = getattr(pose, "kpts", None)
    if kpts_raw is None:
        return None
    k = np.asarray(kpts_raw, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] < 17 or k.shape[1] < 3:
        return None

    def _valid(idx: int) -> tuple[float, float] | None:
        x, y, c = float(k[idx, 0]), float(k[idx, 1]), float(k[idx, 2])
        if c >= _POSE_CONF_MIN and math.isfinite(x) and math.isfinite(y):
            return (x, y)
        return None

    ls, rs = _valid(_L_SHO), _valid(_R_SHO)
    lh, rh = _valid(_L_HIP), _valid(_R_HIP)
    la, ra = _valid(_L_ANK), _valid(_R_ANK)
    wrists = [p for p in (_valid(_L_WRI), _valid(_R_WRI)) if p is not None]

    sho_pts = [p for p in (ls, rs) if p is not None]
    hip_pts = [p for p in (lh, rh) if p is not None]
    ank_pts = [p for p in (la, ra) if p is not None]

    sho_c = (
        (float(np.mean([p[0] for p in sho_pts])), float(np.mean([p[1] for p in sho_pts])))
        if sho_pts
        else None
    )
    hip_c = (
        (float(np.mean([p[0] for p in hip_pts])), float(np.mean([p[1] for p in hip_pts])))
        if hip_pts
        else None
    )

    bbox = getattr(pose, "bbox", None)
    tlen: float | None = None
    if sho_c is not None and hip_c is not None:
        d = math.hypot(sho_c[0] - hip_c[0], sho_c[1] - hip_c[1])
        if d > 2.0:
            tlen = d
    if tlen is None and bbox is not None and len(bbox) == 4:
        bh = float(bbox[3]) - float(bbox[1])
        if bh > 8.0:
            tlen = 0.28 * bh
    if tlen is None:
        tlen = 50.0 * s_h

    torso_c = (
        ((sho_c[0] + hip_c[0]) * 0.5, (sho_c[1] + hip_c[1]) * 0.5)
        if (sho_c is not None and hip_c is not None)
        else sho_c or hip_c
    )
    ankle_y = float(np.mean([p[1] for p in ank_pts])) if ank_pts else None
    if ankle_y is None and bbox is not None and len(bbox) == 4:
        ankle_y = float(bbox[3])
    hip_y = hip_c[1] if hip_c is not None else None

    return {
        "torso_len": float(tlen),
        "torso_center": torso_c,
        "wrists": wrists,
        "ankle_y": ankle_y,
        "hip_y": hip_y,
    }


def _angle_deg_between(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_a = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return float(math.degrees(math.acos(cos_a)))


def select_onnx_providers(available_providers: Sequence[str]) -> list[str]:
    """Filter ONNX Runtime providers in TrackNetV4 priority order."""
    avail = set(available_providers)
    chosen = [p for p in _PROVIDER_PRIORITY if p in avail]
    return chosen or ["CPUExecutionProvider"]


def resolve_ball_model_path(weights_path: str | Path | None = None) -> Path | None:
    """Resolve TrackNet ONNX model path with explicit precedence:

    1. explicit ``weights_path`` argument (e.g. ``--ball-model``)
    2. ``COURTSIDE_TRACKNET_ONNX`` environment variable
    3. ``COURTSIDE_TRACKNET_WEIGHTS`` environment variable (backward-compat)
    4. auto-discovered ``weights/tracknetv4_type_b_tennis.onnx`` if present
    """
    if weights_path is not None and str(weights_path).strip():
        return Path(weights_path)

    for env_name in (ENV_TRACKNET_ONNX, ENV_TRACKNET_WEIGHTS):
        env_val = os.environ.get(env_name, "").strip()
        if env_val:
            return Path(env_val)

    default_path = Path(DEFAULT_TRACKNET_ONNX_PATH)
    candidates = [default_path]
    if not default_path.is_absolute():
        repo_candidate = _REPO_ROOT / default_path
        if repo_candidate != default_path:
            candidates.append(repo_candidate)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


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
            if (
                self.x_px is None
                or self.y_px is None
                or not math.isfinite(float(self.x_px))
                or not math.isfinite(float(self.y_px))
            ):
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
    kinematics: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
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
        if self.kinematics is not None:
            out["kinematics"] = dict(self.kinematics)
        return out


@dataclass(frozen=True)
class KinematicStopCandidate:
    """Candidate abrupt ball deceleration/stop inferred from observed kinematics."""

    frame_idx: int
    t_s: float
    x_px: float
    y_px: float
    x_m: float | None = None
    y_m: float | None = None
    speed_before_px_s: float = 0.0
    speed_after_px_s: float = 0.0
    speed_drop_ratio: float = 0.0
    static_after_frames: int = 0
    confidence: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_idx": int(self.frame_idx),
            "t_s": round(float(self.t_s), 4),
            "x_px": round(float(self.x_px), 2),
            "y_px": round(float(self.y_px), 2),
            "x_m": round(float(self.x_m), 3) if self.x_m is not None else None,
            "y_m": round(float(self.y_m), 3) if self.y_m is not None else None,
            "speed_before_px_s": round(float(self.speed_before_px_s), 2),
            "speed_after_px_s": round(float(self.speed_after_px_s), 2),
            "speed_drop_ratio": round(float(self.speed_drop_ratio), 4),
            "static_after_frames": int(self.static_after_frames),
            "confidence": round(float(self.confidence), 4),
            "reason": self.reason,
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
    """TrackNetV4 Type B temporal heatmap ball detector via ONNX Runtime.

    Contract:
      - Input: float32 ``(B, 9, 288, 512)`` in ``[0.0, 1.0]``, RGB channel order
        with 3 consecutive frames stacked in NCHW (``frame0_RGB, frame1_RGB,
        frame2_RGB``).
      - Output: float32 ``(B, 3, 288, 512)`` sigmoid heatmaps, one per input
        frame.

    Processes video frames in 3-frame windows (default stride 3; strides 1 or 2
    enable overlapping fusion via ``max`` or ``mean``). Padding trailing 1-2
    frames with the last frame and slicing valid outputs. Fails cleanly when
    ``onnxruntime`` is not installed or the weights path does not exist.
    """

    name = "tracknetv4_onnx"

    def __init__(
        self,
        weights_path: str | Path | None = None,
        *,
        providers: Sequence[str] | None = None,
        input_width: int = 512,
        input_height: int = 288,
        heatmap_threshold: float = 0.5,
        temporal_frames: int = 3,
        temporal_stride: int = 3,
        overlap_fusion: Literal["max", "mean"] = "max",
        max_ball_area_hm: float = 20.0,
        batch_size: int = 1,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "TrackNetONNXBackend requires 'onnxruntime' (install with "
                "pip install 'courtside[tracking]') or use MotionColorFallbackBackend."
            ) from exc

        resolved = resolve_ball_model_path(weights_path)
        if resolved is None:
            raise FileNotFoundError(
                f"TrackNet ONNX weights not found (checked --ball-model, "
                f"${ENV_TRACKNET_ONNX}, ${ENV_TRACKNET_WEIGHTS}, and {DEFAULT_TRACKNET_ONNX_PATH})"
            )
        path = Path(resolved)
        if not path.is_file():
            raise FileNotFoundError(f"TrackNet ONNX weights not found: {path}")

        self.weights_path = path
        self.input_width = int(input_width)
        self.input_height = int(input_height)
        self.heatmap_threshold = float(heatmap_threshold)
        self.temporal_frames = max(1, int(temporal_frames))
        self.temporal_stride = int(max(1, min(self.temporal_frames, int(temporal_stride))))
        self.overlap_fusion: Literal["max", "mean"] = overlap_fusion
        self.max_ball_area_hm = max(1.0, float(max_ball_area_hm))
        self.batch_size = max(1, int(batch_size))

        if providers is None:
            providers = select_onnx_providers(ort.get_available_providers())
        self.providers = list(providers)

        self.session = ort.InferenceSession(str(path), providers=self.providers)
        inp = self.session.get_inputs()[0]
        self._input_name = inp.name
        self._input_shape = inp.shape

    @staticmethod
    def is_available(weights_path: str | Path | None = None) -> bool:
        if not onnxruntime_available():
            return False
        resolved = resolve_ball_model_path(weights_path)
        if resolved is None:
            return False
        return Path(resolved).is_file()

    def _is_nchw(self) -> bool:
        expected_c = 3 * self.temporal_frames
        if len(self._input_shape) == 4:
            if self._input_shape[1] in (expected_c, 3):
                return True
            if self._input_shape[3] == expected_c and self._input_shape[1] != expected_c:
                return False
        return True

    def _preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(
            rgb, (self.input_width, self.input_height), interpolation=cv2.INTER_LINEAR
        )
        return resized.astype(np.float32) / 255.0

    def _preprocess_window(self, window_frames: Sequence[np.ndarray]) -> np.ndarray:
        if not window_frames:
            raise ValueError("window_frames must be non-empty")
        padded = list(window_frames[: self.temporal_frames])
        while len(padded) < self.temporal_frames:
            padded.append(padded[-1])
        imgs = [self._preprocess_frame(f) for f in padded]
        stacked = np.concatenate(imgs, axis=2)  # (H, W, 3*T) in RGB order
        if self._is_nchw():
            tensor = np.transpose(stacked, (2, 0, 1))  # (3*T, H, W)
        else:
            tensor = stacked
        return np.ascontiguousarray(tensor, dtype=np.float32)

    def _preprocess(self, frames: Sequence[np.ndarray], frame_idx: int) -> np.ndarray:
        n = len(frames)
        t = self.temporal_frames
        win_start = (int(frame_idx) // t) * t
        win = [frames[min(win_start + k, n - 1)] for k in range(t)]
        return np.ascontiguousarray(self._preprocess_window(win)[None, ...], dtype=np.float32)

    def _extract_window_heatmaps(
        self, output: np.ndarray, batch_idx: int, n_valid: int
    ) -> list[np.ndarray]:
        arr = np.asarray(output, dtype=np.float32)
        t = self.temporal_frames
        if arr.ndim == 4:
            if arr.shape[1] == t or arr.shape[-1] != t:
                sample = arr[batch_idx]  # (T, H, W)
            else:
                sample = np.transpose(arr[batch_idx], (2, 0, 1))  # (H, W, T) -> (T, H, W)
        elif arr.ndim == 3:
            sample = arr  # (T, H, W)
        elif arr.ndim == 2:
            sample = arr[None, ...]
        else:
            raise ValueError(f"Unexpected TrackNet output shape: {arr.shape}")
        return [sample[k] for k in range(min(n_valid, sample.shape[0]))]

    def _decode_heatmap(
        self,
        output: np.ndarray,
        orig_w: int,
        orig_h: int,
        *,
        max_ball_area_hm: float | None = None,
    ) -> list[tuple[float, float, float]]:
        hm = np.asarray(output, dtype=np.float32)
        while hm.ndim > 2:
            if hm.shape[0] == 1:
                hm = hm[0]
            else:
                hm = hm[-1]
        if hm.size == 0:
            return []
        if float(hm.max()) > 1.0 or float(hm.min()) < 0.0:
            hm = 1.0 / (1.0 + np.exp(-np.clip(hm, -20.0, 20.0)))
        mask = (hm >= self.heatmap_threshold).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return []
        area_cap = (
            float(getattr(self, "max_ball_area_hm", 20.0))
            if max_ball_area_hm is None
            else max(1.0, float(max_ball_area_hm))
        )
        sx = float(orig_w) / float(hm.shape[1])
        sy = float(orig_h) / float(hm.shape[0])
        scored: list[tuple[float, float, float, float, float]] = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            contour_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(contour_mask, [c], -1, 255, thickness=-1, offset=(-x, -y))
            patch = hm[y : y + h, x : x + w]
            masked_patch = np.where(contour_mask > 0, patch, 0.0).astype(np.float32)
            peak = float(np.clip(masked_patch.max(), 0.0, 1.0))
            area = float(cv2.contourArea(c))
            pixel_count = float(np.count_nonzero(contour_mask))
            eff_area = max(area, pixel_count, 1.0)
            m = cv2.moments(masked_patch)
            if m["m00"] > 1e-6:
                cx = (x + m["m10"] / m["m00"]) * sx
                cy = (y + m["m01"] / m["m00"]) * sy
            else:
                cx = (x + (w - 1) / 2.0) * sx
                cy = (y + (h - 1) / 2.0) * sy
            # Compactness/area-penalized score suppresses large glare/shirt blobs
            area_penalty = math.exp(-max(0.0, eff_area - area_cap) / 8.0)
            score = peak * area_penalty
            scored.append((score, peak, cx, cy, peak))
        scored.sort(key=lambda r: (-r[0], -r[1]))
        return [(cx, cy, conf) for _, _, cx, cy, conf in scored[:5]]

    def detect_sequence(
        self,
        frames: Sequence[np.ndarray],
        *,
        batch_size: int | None = None,
        temporal_stride: int | None = None,
        overlap_fusion: Literal["max", "mean"] | None = None,
    ) -> list[list[tuple[float, float, float]]]:
        """Run batched temporal-window inference over ``frames``.

        Default ``temporal_stride=3`` performs non-overlapping windows (padding
        trailing 1-2 frames with the final frame). ``temporal_stride`` of 1 or
        2 fuses overlapping frame heatmaps using ``overlap_fusion`` (``"max"``
        or ``"mean"``).
        """
        n = len(frames)
        if n == 0:
            return []
        t = self.temporal_frames
        stride_raw = (
            int(getattr(self, "temporal_stride", t))
            if temporal_stride is None
            else int(temporal_stride)
        )
        stride = max(1, min(t, stride_raw))
        fusion = (
            getattr(self, "overlap_fusion", "max")
            if overlap_fusion is None
            else overlap_fusion
        )
        bs = max(1, int(batch_size if batch_size is not None else self.batch_size))

        starts: list[int] = []
        s_idx = 0
        while s_idx < n:
            starts.append(s_idx)
            if s_idx + t >= n:
                break
            s_idx += stride

        windows: list[tuple[int, int, np.ndarray]] = []
        for start in starts:
            valid_len = min(t, n - start)
            win_frames = [frames[min(start + k, n - 1)] for k in range(t)]
            windows.append((start, valid_len, self._preprocess_window(win_frames)))

        if stride == t:
            results: list[list[tuple[float, float, float]]] = [[] for _ in range(n)]
            for i in range(0, len(windows), bs):
                chunk = windows[i : i + bs]
                batch_tensor = np.ascontiguousarray(
                    np.stack([w[2] for w in chunk], axis=0), dtype=np.float32
                )
                raw_out = self.session.run(None, {self._input_name: batch_tensor})[0]
                for b_idx, (start, valid_len, _) in enumerate(chunk):
                    heatmaps = self._extract_window_heatmaps(raw_out, b_idx, valid_len)
                    for offset, hm in enumerate(heatmaps):
                        f_idx = start + offset
                        orig_h, orig_w = frames[f_idx].shape[:2]
                        results[f_idx] = self._decode_heatmap(hm, orig_w, orig_h)
            return results

        # Overlapping stride fusion across windows covering each frame
        hm_accum: list[np.ndarray | None] = [None] * n
        hm_counts = [0] * n
        for i in range(0, len(windows), bs):
            chunk = windows[i : i + bs]
            batch_tensor = np.ascontiguousarray(
                np.stack([w[2] for w in chunk], axis=0), dtype=np.float32
            )
            raw_out = self.session.run(None, {self._input_name: batch_tensor})[0]
            for b_idx, (start, valid_len, _) in enumerate(chunk):
                heatmaps = self._extract_window_heatmaps(raw_out, b_idx, valid_len)
                for offset, hm in enumerate(heatmaps):
                    f_idx = start + offset
                    hm_f = np.asarray(hm, dtype=np.float32)
                    while hm_f.ndim > 2:
                        hm_f = hm_f[0] if hm_f.shape[0] == 1 else hm_f[-1]
                    if hm_accum[f_idx] is None:
                        hm_accum[f_idx] = hm_f.copy()
                    elif fusion == "mean":
                        hm_accum[f_idx] = hm_accum[f_idx] + hm_f  # type: ignore[operator]
                    else:
                        hm_accum[f_idx] = np.maximum(hm_accum[f_idx], hm_f)  # type: ignore[arg-type]
                    hm_counts[f_idx] += 1

        results = [[] for _ in range(n)]
        for f_idx in range(n):
            acc = hm_accum[f_idx]
            if acc is None or hm_counts[f_idx] <= 0:
                continue
            fused = acc / float(hm_counts[f_idx]) if fusion == "mean" else acc
            orig_h, orig_w = frames[f_idx].shape[:2]
            results[f_idx] = self._decode_heatmap(fused, orig_w, orig_h)
        return results

    def detect(
        self, frames: Sequence[np.ndarray], frame_idx: int
    ) -> list[tuple[float, float, float]]:
        if not frames or not (0 <= frame_idx < len(frames)):
            return []
        n = len(frames)
        t = self.temporal_frames
        win_start = (int(frame_idx) // t) * t
        slot = int(frame_idx) - win_start
        valid_len = min(t, n - win_start)
        orig_h, orig_w = frames[frame_idx].shape[:2]
        inp = self._preprocess(frames, frame_idx)
        out = self.session.run(None, {self._input_name: inp})[0]
        heatmaps = self._extract_window_heatmaps(out, 0, valid_len)
        return self._decode_heatmap(heatmaps[slot], orig_w, orig_h)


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
        hsv_low: tuple[int, int, int] = (20, 80, 100),
        hsv_high: tuple[int, int, int] = (55, 255, 255),
        min_color_frac: float = 0.20,
        allow_motion_only: bool = True,
        motion_only_conf_cap: float = 0.40,
        ignore_box_pad_px: float | None = None,
        scale_area_by_res: bool = True,
    ) -> None:
        self.diff_threshold = int(diff_threshold)
        self.min_area = float(min_area)
        self.max_area = float(max_area)
        self.max_aspect_ratio = float(max_aspect_ratio)
        self.hsv_low = hsv_low
        self.hsv_high = hsv_high
        self.min_color_frac = float(min_color_frac)
        self.allow_motion_only = bool(allow_motion_only)
        self.motion_only_conf_cap = float(np.clip(motion_only_conf_cap, 0.0, 1.0))
        self.ignore_box_pad_px = float(ignore_box_pad_px) if ignore_box_pad_px is not None else None
        self.scale_area_by_res = bool(scale_area_by_res)

    @staticmethod
    def _to_gray(img: np.ndarray) -> np.ndarray:
        if img.ndim == 2:
            return img
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def detect(
        self,
        frames: Sequence[np.ndarray],
        frame_idx: int,
        *,
        ignore_boxes: Sequence[tuple[float, float, float, float]] | dict[int, Sequence[tuple[float, float, float, float]]] | None = None,
        frame_h: int | None = None,
    ) -> list[tuple[float, float, float]]:
        n = len(frames)
        if n < 3 or frame_idx <= 0 or frame_idx >= n - 1:
            return []
        prev_f, cur_f, next_f = frames[frame_idx - 1], frames[frame_idx], frames[frame_idx + 1]
        if prev_f.shape[:2] != cur_f.shape[:2] or next_f.shape[:2] != cur_f.shape[:2]:
            return []

        cur_h, cur_w = cur_f.shape[:2]
        eff_h = int(frame_h) if (frame_h is not None and frame_h > 0) else int(cur_h)
        s_h = _resolution_scale(eff_h)
        if self.scale_area_by_res:
            s_sq = s_h * s_h
            eff_min_area = max(min(self.min_area, 3.0), self.min_area * s_sq)
            # Keep low-res synthetic balls (~180 px^2 at 240p) valid while scaling up at 4K
            eff_max_area = max(min(self.max_area, 220.0), self.max_area * s_sq)
        else:
            eff_min_area = self.min_area
            eff_max_area = self.max_area

        g_prev = self._to_gray(prev_f)
        g_cur = self._to_gray(cur_f)
        g_next = self._to_gray(next_f)

        d1 = cv2.absdiff(g_cur, g_prev)
        d2 = cv2.absdiff(g_cur, g_next)
        motion = cv2.bitwise_and(d1, d2)
        _, th = cv2.threshold(motion, self.diff_threshold, 255, cv2.THRESH_BINARY)
        th = cv2.dilate(th, np.ones((3, 3), np.uint8), iterations=1)

        # Mask out dilated player bounding boxes to suppress body/limb motion distractors
        boxes_for_frame: Sequence[tuple[float, float, float, float]] = ()
        if isinstance(ignore_boxes, dict):
            boxes_for_frame = ignore_boxes.get(frame_idx, ())
        elif ignore_boxes is not None:
            boxes_for_frame = ignore_boxes
        if boxes_for_frame:
            pad = self.ignore_box_pad_px if self.ignore_box_pad_px is not None else max(4.0, 10.0 * s_h)
            for bx in boxes_for_frame:
                if len(bx) != 4:
                    continue
                x1 = max(0, int(math.floor(float(bx[0]) - pad)))
                y1 = max(0, int(math.floor(float(bx[1]) - pad)))
                x2 = min(cur_w, int(math.ceil(float(bx[2]) + pad)))
                y2 = min(cur_h, int(math.ceil(float(bx[3]) + pad)))
                if x2 > x1 and y2 > y1:
                    th[y1:y2, x1:x2] = 0

        color_mask: np.ndarray | None = None
        if cur_f.ndim == 3 and cur_f.shape[2] == 3:
            hsv = cv2.cvtColor(cur_f, cv2.COLOR_BGR2HSV)
            color_mask = cv2.inRange(hsv, self.hsv_low, self.hsv_high)

        contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands: list[tuple[float, float, float]] = []
        for c in contours:
            area = cv2.contourArea(c)
            if not (eff_min_area <= area <= eff_max_area):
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
                conf = float(
                    np.clip(0.45 + 0.35 * color_frac + 0.20 * min(1.0, circularity), 0.0, 0.92)
                )
            elif self.allow_motion_only:
                # Motion-only candidate capped strictly lower than color-confirmed hits
                raw_conf = 0.24 + 0.18 * min(1.0, circularity)
                conf = float(np.clip(raw_conf, 0.0, self.motion_only_conf_cap))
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
    """Create the best available ball detector backend.

    Model path precedence: explicit ``weights_path`` >
    ``$COURTSIDE_TRACKNET_ONNX`` > ``$COURTSIDE_TRACKNET_WEIGHTS`` >
    auto-discovered ``weights/tracknetv4_type_b_tennis.onnx``.
    """
    resolved = resolve_ball_model_path(weights_path)
    if prefer_onnx:
        if resolved is not None and TrackNetONNXBackend.is_available(resolved):
            return TrackNetONNXBackend(resolved)
        if not fallback_on_missing:
            # Trigger the informative ImportError / FileNotFoundError
            return TrackNetONNXBackend(resolved)
    return MotionColorFallbackBackend()


# ---------------- scene-cut detection ----------------


def detect_scene_cuts(
    frames: Sequence[np.ndarray],
    *,
    bhattacharyya_threshold: float = 0.35,
    luma_diff_threshold: float = 28.0,
) -> list[int]:
    """Detect frame indices where a hard camera/scene cut occurs."""
    n = len(frames)
    if n < 2:
        return []

    def _frame_sig(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fh, fw = frame.shape[:2]
        scale = min(1.0, 160.0 / max(1, max(fh, fw)))
        if scale < 1.0:
            small = cv2.resize(
                frame,
                (max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame
        if small.ndim == 3 and small.shape[2] == 3:
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
        else:
            gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist, 1.0, 0.0, cv2.NORM_L1)
        return hist, gray.astype(np.float32)

    cuts: list[int] = []
    prev_hist, prev_gray = _frame_sig(frames[0])
    for idx in range(1, n):
        cur_hist, cur_gray = _frame_sig(frames[idx])
        if cur_gray.shape != prev_gray.shape:
            cuts.append(idx)
        else:
            bhatt = float(cv2.compareHist(prev_hist, cur_hist, cv2.HISTCMP_BHATTACHARYYA))
            luma_diff = float(np.mean(np.abs(cur_gray - prev_gray)))
            if bhatt >= bhattacharyya_threshold or luma_diff >= luma_diff_threshold:
                cuts.append(idx)
        prev_hist, prev_gray = cur_hist, cur_gray
    return cuts


# ---------------- parabolic / constant-acceleration Kalman filter ----------------


class _ParabolicKalman2D:
    """6-state continuous-time damped constant-acceleration Kalman filter.

    State vector: ``[x, y, vx, vy, ax, ay]``.
    Uses exponential acceleration damping ``alpha = exp(-dt / 0.25)``,
    dt-scaled discrete white-noise jerk process covariance ``Q``,
    ``np.linalg.solve`` (no raw matrix inverse), and Joseph-form covariance
    updates for numerical stability and PSD preservation.
    """

    def __init__(self, dt: float = 1.0 / 30.0, s_h: float = 1.0) -> None:
        self.dt = max(1e-4, float(dt))
        self.s_h = max(0.15, float(s_h))
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64) * 1e3
        self.initialized = False
        self._build_matrices(self.dt)

    def _build_matrices(self, dt: float) -> None:
        dt2 = 0.5 * dt * dt
        dt3 = (dt * dt * dt) / 6.0
        alpha = math.exp(-dt / 0.25)
        self.F = np.array(
            [
                [1.0, 0.0, dt, 0.0, dt2, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0, dt2],
                [0.0, 0.0, 1.0, 0.0, dt, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.0, 0.0, alpha, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, alpha],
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
        # Discrete white-noise jerk Q = sigma_j^2 * (G @ G^T) per axis + tiny pos floor
        sigma_j = 1.5e5 * self.s_h
        g = np.array([dt3, dt2, dt], dtype=np.float64)
        q1 = np.outer(g, g) * (sigma_j * sigma_j)
        q1[0, 0] += (2.0 * self.s_h) ** 2
        q1[1, 1] += (120.0 * self.s_h) ** 2
        q1[2, 2] += (3000.0 * self.s_h) ** 2

        Q = np.zeros((6, 6), dtype=np.float64)
        for r_i, r_s in enumerate((0, 2, 4)):
            for c_i, c_s in enumerate((0, 2, 4)):
                Q[r_s, c_s] = q1[r_i, c_i]
                Q[r_s + 1, c_s + 1] = q1[r_i, c_i]
        self.Q = Q
        r_var = (2.0 * self.s_h) ** 2
        self.R = np.diag([r_var, r_var])

    def init_state(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> None:
        self.x[:] = [x, y, vx, vy, 0.0, 0.0]
        p_var = (2.0 * self.s_h) ** 2
        # Tighter velocity prior when seeded from a confirmed tracklet
        seeded = (vx != 0.0 or vy != 0.0)
        v_var = ((1200.0 if seeded else 3000.0) * self.s_h) ** 2
        a_var = (10000.0 * self.s_h) ** 2
        self.P = np.diag([p_var, p_var, v_var, v_var, a_var, a_var])
        self.initialized = True

    def reset(self) -> None:
        self.x[:] = 0.0
        self.P = np.eye(6, dtype=np.float64) * 1e3
        self.initialized = False

    def predict(self) -> tuple[float, float]:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.P = 0.5 * (self.P + self.P.T)
        return float(self.x[0]), float(self.x[1])

    def mahalanobis_sq(self, mx: float, my: float) -> float:
        z = np.array([mx, my], dtype=np.float64)
        innov = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        try:
            sol = np.linalg.solve(S, innov)
            return float(max(0.0, innov @ sol))
        except np.linalg.LinAlgError:
            return float("inf")

    def update(self, mx: float, my: float) -> tuple[float, float]:
        z = np.array([mx, my], dtype=np.float64)
        innov = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        HP = self.H @ self.P
        try:
            K = np.linalg.solve(S, HP).T
        except np.linalg.LinAlgError:
            K = HP.T @ np.linalg.pinv(S)
        self.x = self.x + K @ innov
        I = np.eye(6, dtype=np.float64)
        I_KH = I - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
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
    confirm_hits: int = 3,
    confirm_window: int = 4,
    max_speed_px_s: float | None = None,
    max_accel_px_s2: float | None = None,
    mahalanobis_gate_sq: float = 16.0,
    enable_static_suppression: bool = True,
    reset_on_scene_cuts: bool = True,
) -> list[BallObservation]:
    """Track a tennis ball across ``frames`` with strict occlusion honesty.

    Hardened with:
    - Resolution- and dt-normalized continuous-time Kalman gating
      (Mahalanobis ``d_M^2 <= mahalanobis_gate_sq`` intersected with speed cap
      and acceleration outlier rejection outside impact frames).
    - N-of-M tracklet confirmation (``confirm_hits`` within ``confirm_window``
      with coherent speed/heading); unconfirmed tentative detections are emitted
      as ``lost`` with ``x_px=y_px=None``.
    - Scene-cut Kalman resets when ``reset_on_scene_cuts=True``.
    - Optional static/dead-ball/persistent-background suppression via
      ``refine_exit_states``.

    Occluded, out-of-frame, and lost frames ALWAYS have ``x_px=None`` and
    ``y_px=None``. Internal Kalman predictions are stored solely in
    ``predicted_px_internal_only`` for re-acquisition gating.
    """
    if not frames:
        return []
    eff_fps = float(fps) if fps > 0 else 30.0
    dt = 1.0 / eff_fps
    if frame_size is not None:
        fw, fh = int(frame_size[0]), int(frame_size[1])
    else:
        fh, fw = frames[0].shape[:2]
    s_h = _resolution_scale(fh)

    c_hits = max(1, int(confirm_hits))
    c_win = max(c_hits, int(confirm_window))
    eff_max_speed = (
        float(max_speed_px_s) if max_speed_px_s is not None else 3000.0 * max(0.30, s_h)
    )
    eff_gap_cap = (
        max(260.0 * s_h, eff_max_speed * dt)
        if max_speed_px_s is not None
        else 260.0 * s_h
    )
    eff_max_accel = (
        float(max_accel_px_s2) if max_accel_px_s2 is not None else 120000.0 * max(0.30, s_h)
    )
    maha_sq_limit = max(0.0, float(mahalanobis_gate_sq))

    kf = _ParabolicKalman2D(dt=dt, s_h=s_h)
    observations: list[BallObservation] = []
    missed = 0
    # Confirmed observation history [(frame_idx, t_s, x, y, conf), ...]
    obs_hist: list[tuple[int, float, float, float, float]] = []
    # Active tentative tracklets before confirmation
    tentative: list[list[tuple[int, float, float, float, float]]] = []

    cut_frames: set[int] = set()
    if reset_on_scene_cuts and len(frames) >= 2:
        cut_frames = set(detect_scene_cuts(frames))

    detect_seq = getattr(backend, "detect_sequence", None)
    batched_cands = detect_seq(frames) if callable(detect_seq) else None

    def _max_step_for_gap(gap_frames: int) -> float:
        return min(eff_max_speed * dt * max(1, gap_frames), eff_gap_cap)

    for idx in range(len(frames)):
        t_s = start_t_s + idx * dt
        if idx in cut_frames:
            kf.reset()
            tentative.clear()
            obs_hist.clear()
            missed = 0

        raw_cands = (
            batched_cands[idx] if batched_cands is not None else backend.detect(frames, idx)
        )
        cands = [
            (float(x), float(y), float(c))
            for x, y, c in raw_cands
            if float(c) >= min_conf and math.isfinite(float(x)) and math.isfinite(float(y))
        ]

        # ---- Unconfirmed tracklet birth phase ----
        if not kf.initialized:
            if c_hits <= 1:
                if cands:
                    mx, my, mc = max(cands, key=lambda r: r[2])
                    kf.init_state(mx, my)
                    obs_hist = [(idx, t_s, mx, my, mc)]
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
                            predicted_px_internal_only=None,
                        )
                    )
                    continue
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

            # Prune expired tentative tracklets outside confirm_window
            min_keep_idx = idx - c_win + 1
            tentative = [
                [pt for pt in tr if pt[0] >= min_keep_idx]
                for tr in tentative
            ]
            tentative = [tr for tr in tentative if tr]

            used_cand_indices: set[int] = set()
            for tr in tentative:
                last_idx, _last_t, lx, ly, _lc = tr[-1]
                gap_f = idx - last_idx
                if gap_f <= 0 or gap_f > c_win:
                    continue
                step_cap = _max_step_for_gap(gap_f)
                prev_dir: tuple[float, float] | None = None
                prev_step: tuple[float, float] | None = None
                if len(tr) >= 2:
                    gf_prev = max(1, last_idx - tr[-2][0])
                    dvx = (lx - tr[-2][2]) / gf_prev
                    dvy = (ly - tr[-2][3]) / gf_prev
                    if math.hypot(dvx, dvy) > 1.0 * s_h:
                        prev_dir = (dvx, dvy)
                        prev_step = (dvx, dvy)

                best_ci = -1
                best_cost = float("inf")
                for ci, (cx, cy, cc) in enumerate(cands):
                    dist = math.hypot(cx - lx, cy - ly)
                    if dist > step_cap:
                        continue
                    if prev_dir is not None and dist >= 1.0 * s_h:
                        turn = _angle_deg_between(prev_dir, (cx - lx, cy - ly))
                        if turn >= 90.0:
                            continue
                    if prev_step is not None and gap_f > 1:
                        pred_x = lx + prev_step[0] * gap_f
                        pred_y = ly + prev_step[1] * gap_f
                        prev_spd_f = math.hypot(prev_step[0], prev_step[1])
                        coh_tol = min(0.75 * step_cap, max(25.0 * s_h, 0.60 * prev_spd_f * gap_f))
                        if math.hypot(cx - pred_x, cy - pred_y) > coh_tol:
                            continue
                    cost = dist - 10.0 * s_h * cc
                    if cost < best_cost:
                        best_cost = cost
                        best_ci = ci
                if best_ci >= 0:
                    cx, cy, cc = cands[best_ci]
                    tr.append((idx, t_s, cx, cy, cc))
                    used_cand_indices.add(best_ci)

            # Seed new tentative tracklets from unmatched candidates (capped at 5)
            for ci, (cx, cy, cc) in sorted(
                enumerate(cands), key=lambda item: -item[1][2]
            ):
                if ci in used_cand_indices:
                    continue
                if len(tentative) < 5:
                    tentative.append([(idx, t_s, cx, cy, cc)])

            confirmed_tr = [tr for tr in tentative if len(tr) >= c_hits]
            if confirmed_tr:
                best_tr = max(
                    confirmed_tr,
                    key=lambda tr: (len(tr), sum(p[4] for p in tr) / len(tr)),
                )
                # Retroactively promote confirmed tentative hits to observed
                for f_i, f_t, fx, fy, fc in best_tr[:-1]:
                    observations[f_i] = BallObservation(
                        frame_idx=f_i,
                        t_s=f_t,
                        state="observed",
                        x_px=fx,
                        y_px=fy,
                        confidence=fc,
                        source=backend.name,
                        predicted_px_internal_only=None,
                    )
                last_i, last_t, mx, my, mc = best_tr[-1]
                vx0, vy0 = 0.0, 0.0
                if len(best_tr) >= 2:
                    p_i, p_t, px0, py0, _ = best_tr[-2]
                    dt_seed = max(1e-4, last_t - p_t)
                    vx0 = (mx - px0) / dt_seed
                    vy0 = (my - py0) / dt_seed
                    spd = math.hypot(vx0, vy0)
                    if spd > eff_max_speed and spd > 1e-6:
                        vx0 *= eff_max_speed / spd
                        vy0 *= eff_max_speed / spd
                kf.init_state(mx, my, vx=vx0, vy=vy0)
                obs_hist = list(best_tr[-4:])
                tentative.clear()
                missed = 0
                observations.append(
                    BallObservation(
                        frame_idx=last_i,
                        t_s=last_t,
                        state="observed",
                        x_px=mx,
                        y_px=my,
                        confidence=mc,
                        source=backend.name,
                        predicted_px_internal_only=None,
                    )
                )
                continue

            # Unconfirmed tentative detections MUST be emitted as lost with None coords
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

        # ---- Confirmed Kalman tracking phase ----
        pred_xy = kf.predict()
        px, py = pred_xy
        gap_frames = missed + 1
        speed_cap_px = _max_step_for_gap(gap_frames)
        # Legacy radial cap scaled cleanly with resolution
        rad_cap_px = (gate_radius_px + missed * gate_expand_per_miss_px) * (
            s_h if frame_size is not None else 1.0
        )

        matched: tuple[float, float, float] | None = None
        if cands:
            last_pt = obs_hist[-1] if obs_hist else None
            prev_vel: tuple[float, float] | None = None
            if len(obs_hist) >= 2:
                a_i, a_t, ax0, ay0, _ = obs_hist[-2]
                b_i, b_t, bx0, by0, _ = obs_hist[-1]
                dt_ab = max(1e-4, b_t - a_t)
                if b_i - a_i <= 2:
                    prev_vel = ((bx0 - ax0) / dt_ab, (by0 - ay0) / dt_ab)

            gated: list[tuple[float, float, float, float, bool, float, float]] = []
            for cx, cy, cc in cands:
                vx_cand, vy_cand = 0.0, 0.0
                is_impact_reversal = False
                # 1) Hard speed cap relative to last confirmed observation
                if last_pt is not None:
                    d_last = math.hypot(cx - last_pt[2], cy - last_pt[3])
                    dt_last = max(1e-4, t_s - last_pt[1])
                    if d_last > speed_cap_px:
                        continue
                    if (d_last / dt_last) > eff_max_speed * 1.001:
                        continue
                    vx_cand = (cx - last_pt[2]) / dt_last
                    vy_cand = (cy - last_pt[3]) / dt_last
                    # 2) Acceleration outlier rejection outside impact/recovery frames
                    if missed == 0 and prev_vel is not None:
                        acc = math.hypot(vx_cand - prev_vel[0], vy_cand - prev_vel[1]) / dt_last
                        if acc > eff_max_accel:
                            continue
                        # Genuine spatially continuous bounce/net/hit reversal
                        # (e.g. 50k-120k px/s^2 on real 1080p TrackNetV4 bounces)
                        vert_flip = (
                            prev_vel[1] > 150.0 * s_h and vy_cand < -50.0 * s_h
                        )
                        horiz_flip = (
                            prev_vel[0] * vx_cand < 0.0
                            and abs(prev_vel[0]) > 200.0 * s_h
                            and abs(vx_cand) > 50.0 * s_h
                        )
                        if (vert_flip or horiz_flip) and cc >= 0.55:
                            is_impact_reversal = True

                # 3) Radial gate (widened for verified high-conf impact reversals
                #    whose pre-impact KF prediction coasts into the ground)
                d_pred = math.hypot(cx - px, cy - py)
                eff_rad_cap = (
                    max(rad_cap_px, speed_cap_px * 1.5, 25.0)
                    if is_impact_reversal
                    else max(rad_cap_px, 25.0)
                )
                if d_pred > eff_rad_cap:
                    continue

                # 4) Mahalanobis gate (bypassed only for high-conf spatially
                #    continuous impact reversals inside speed cap & accel limit)
                d_m_sq = kf.mahalanobis_sq(cx, cy)
                impact_bypass = False
                if d_m_sq > maha_sq_limit:
                    if is_impact_reversal:
                        impact_bypass = True
                    else:
                        continue

                # 5) Heading tie-breaker
                heading_pen = 0.0
                if prev_vel is not None and last_pt is not None and not impact_bypass:
                    pv_n = math.hypot(prev_vel[0], prev_vel[1])
                    dvx = cx - last_pt[2]
                    dvy = cy - last_pt[3]
                    dv_n = math.hypot(dvx, dvy)
                    if pv_n > 20.0 * s_h and dv_n > 1.0 * s_h:
                        cos_h = max(
                            -1.0,
                            min(1.0, (prev_vel[0] * dvx + prev_vel[1] * dvy) / (pv_n * dv_n)),
                        )
                        heading_pen = (1.0 - cos_h) * 0.35

                cost = (
                    (math.sqrt(min(d_m_sq, maha_sq_limit)) + 2.5 if impact_bypass else math.sqrt(d_m_sq))
                    + heading_pen
                    - 0.8 * cc
                )
                gated.append((cost, cx, cy, cc, is_impact_reversal, vx_cand, vy_cand))

            if gated:
                _, mx, my, mc, matched_impact, matched_vx, matched_vy = min(gated, key=lambda r: r[0])
                matched = (mx, my, mc)
            else:
                matched_impact = False
                matched_vx, matched_vy = 0.0, 0.0
        else:
            matched_impact = False
            matched_vx, matched_vy = 0.0, 0.0

        if matched is not None:
            mx, my, mc = matched
            if matched_impact:
                # Re-seed KF velocity/accel after an accepted sharp reversal so
                # the filter tracks the post-bounce upward arc immediately instead
                # of coasting downward and losing subsequent detections.
                kf.init_state(mx, my, vx=matched_vx, vy=matched_vy)
            else:
                kf.update(mx, my)
            missed = 0
            obs_hist.append((idx, t_s, mx, my, mc))
            if len(obs_hist) > 6:
                obs_hist = obs_hist[-6:]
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
        missed += 1
        if px < 0.0 or px >= fw or py < 0.0 or py >= fh:
            state: BallFrameState = "out_of_frame"
            if missed > max_missed:
                kf.reset()
                obs_hist.clear()
        elif missed <= max_missed:
            state = "occluded"
        else:
            state = "lost"
            kf.reset()
            obs_hist.clear()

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

    if enable_static_suppression and observations:
        observations = refine_exit_states(
            observations,
            fw,
            fh,
            fps=eff_fps,
        )
    return observations


# ---------------- contact refinement & kinematic event detection ----------------


def _fit_arc_velocity(
    pts: Sequence[BallObservation],
    t_eval: float,
    *,
    enable_quadratic: bool = True,
) -> tuple[float, float, float, float]:
    """Return ``(vx, vy, ax, ay)`` at ``t_eval`` using quadratic polyfit when ``>=3`` pts."""
    if len(pts) < 2:
        return 0.0, 0.0, 0.0, 0.0
    if enable_quadratic and len(pts) >= 3:
        ts = np.array([float(p.t_s) - float(t_eval) for p in pts], dtype=np.float64)
        xs = np.array([float(p.x_px) for p in pts], dtype=np.float64)  # type: ignore[arg-type]
        ys = np.array([float(p.y_px) for p in pts], dtype=np.float64)  # type: ignore[arg-type]
        if float(ts.max() - ts.min()) > 1e-4 and len(np.unique(np.round(ts, 6))) >= 3:
            cx = np.polyfit(ts, xs, 2)
            cy = np.polyfit(ts, ys, 2)
            if np.all(np.isfinite(cx)) and np.all(np.isfinite(cy)):
                return float(cx[1]), float(cy[1]), float(2.0 * cx[0]), float(2.0 * cy[0])
    p0, p1 = pts[0], pts[-1]
    dt = max(1e-4, float(p1.t_s) - float(p0.t_s))
    return (
        (float(p1.x_px) - float(p0.x_px)) / dt,  # type: ignore[arg-type]
        (float(p1.y_px) - float(p0.y_px)) / dt,  # type: ignore[arg-type]
        0.0,
        0.0,
    )


def refine_contact_frame(
    observations: Sequence[BallObservation],
    t_nominal_s: float,
    player_poses: Any | None = None,
    *,
    window_s: float = 0.35,
    fps: float = 30.0,
    start_t_s: float = 0.0,
    min_turn_deg: float = 45.0,
    min_speed_surge: float = 1.35,
) -> dict[str, Any]:
    """Refine a nominal strike/contact timestamp using ball kinematics & player wrists.

    Falls back honestly to the nominal frame (``refined=False``,
    ``reason="nominal_timestamp_unrefined"``) when occluded or when no coherent
    velocity change / wrist-proximity peak is found.
    """
    eff_fps = float(fps) if fps > 0 else _infer_fps(observations)
    nom_idx = int(round((float(t_nominal_s) - float(start_t_s)) * eff_fps))
    nom_t = float(t_nominal_s)
    if observations:
        closest = min(observations, key=lambda o: abs(o.t_s - t_nominal_s))
        if abs(closest.t_s - t_nominal_s) <= 1.0 / max(1.0, eff_fps):
            nom_idx = int(closest.frame_idx)
            nom_t = float(closest.t_s)

    def _fallback() -> dict[str, Any]:
        return {
            "frame_idx": nom_idx,
            "t_s": nom_t,
            "refined": False,
            "dist_torso": None,
            "turn_angle_deg": None,
            "speed_surge": None,
            "reason": "nominal_timestamp_unrefined",
        }

    if not observations:
        return _fallback()

    obs = sorted(
        (
            o
            for o in observations
            if o.state == "observed"
            and o.x_px is not None
            and o.y_px is not None
            and abs(o.t_s - t_nominal_s) <= window_s
        ),
        key=lambda o: o.frame_idx,
    )
    if len(obs) < 3:
        return _fallback()

    best: tuple[float, dict[str, Any]] | None = None
    has_any_pose = player_poses is not None

    for i in range(1, len(obs) - 1):
        prev_o, cur_o, next_o = obs[i - 1], obs[i], obs[i + 1]
        if (cur_o.frame_idx - prev_o.frame_idx) > 3 or (next_o.frame_idx - cur_o.frame_idx) > 3:
            continue
        dt1 = max(1e-4, cur_o.t_s - prev_o.t_s)
        dt2 = max(1e-4, next_o.t_s - cur_o.t_s)
        v1 = (
            (float(cur_o.x_px) - float(prev_o.x_px)) / dt1,  # type: ignore[arg-type]
            (float(cur_o.y_px) - float(prev_o.y_px)) / dt1,  # type: ignore[arg-type]
        )
        v2 = (
            (float(next_o.x_px) - float(cur_o.x_px)) / dt2,  # type: ignore[arg-type]
            (float(next_o.y_px) - float(cur_o.y_px)) / dt2,  # type: ignore[arg-type]
        )
        s1 = math.hypot(v1[0], v1[1])
        s2 = math.hypot(v2[0], v2[1])
        if max(s1, s2) < 1e-3:
            continue
        turn_deg = _angle_deg_between(v1, v2)
        surge = s2 / max(1e-3, s1)
        if turn_deg < min_turn_deg and surge < min_speed_surge:
            continue

        dist_torso: float | None = None
        if has_any_pose:
            poses_here = _extract_poses_at_frame(player_poses, cur_o.frame_idx)
            best_dt = float("inf")
            for p in poses_here:
                pg = _pose_geometry(p)
                if pg is None:
                    continue
                anchors = pg["wrists"] or (
                    [pg["torso_center"]] if pg["torso_center"] is not None else []
                )
                for ax, ay in anchors:
                    d_px = math.hypot(float(cur_o.x_px) - ax, float(cur_o.y_px) - ay)  # type: ignore[arg-type]
                    dt_norm = d_px / max(1.0, pg["torso_len"])
                    if dt_norm < best_dt:
                        best_dt = dt_norm
            if not math.isfinite(best_dt) or best_dt > 2.2:
                continue
            dist_torso = float(best_dt)

        t_pen = abs(cur_o.t_s - t_nominal_s) / max(0.05, window_s)
        prox_score = (2.2 - dist_torso) / 2.2 if dist_torso is not None else 0.0
        kin_score = min(1.5, turn_deg / 120.0) + min(1.5, max(0.0, surge - 1.0))
        score = 1.2 * prox_score + kin_score - 0.35 * t_pen
        payload = {
            "frame_idx": int(cur_o.frame_idx),
            "t_s": float(cur_o.t_s),
            "refined": True,
            "dist_torso": round(dist_torso, 4) if dist_torso is not None else None,
            "turn_angle_deg": round(turn_deg, 2),
            "speed_surge": round(surge, 4),
            "reason": "pose_velocity_peak" if dist_torso is not None else "velocity_peak_no_pose",
        }
        if best is None or score > best[0]:
            best = (score, payload)

    return best[1] if best is not None else _fallback()


def detect_ball_events(
    observations: Sequence[BallObservation],
    court_cal: Any | None = None,
    *,
    max_occluded_gap: int = 1,
    min_vertical_vel_px_s: float = 40.0,
    min_speed_drop_ratio: float = 0.55,
    net_band_m: float = 1.6,
    min_separation_frames: int = 5,
    player_poses: Any | None = None,
    fps: float | None = None,
    frame_size: tuple[int, int] | None = None,
    use_net_band_polygon: bool = True,
    enable_quadratic_fit: bool = True,
    allow_two_frame_gap: bool = False,
) -> list[BallEvent]:
    """Detect bounce and net-contact candidates from observed ball kinematics.

    Honesty rule: NEVER fabricates ``BallObservation`` coordinates across gaps.
    By default rejects events spanning occluded gaps larger than
    ``max_occluded_gap``; when ``allow_two_frame_gap=True``, permits a strictly
    low-confidence ray-intersection bounce candidate across a 2-frame gap tagged
    with ``kinematics["gap_bridged"] = True``.
    """
    obs = sorted(
        (
            o
            for o in observations
            if o.state == "observed" and o.x_px is not None and o.y_px is not None
        ),
        key=lambda o: o.frame_idx,
    )
    if len(obs) < 3:
        return []

    eff_fps = float(fps) if (fps is not None and fps > 0) else _infer_fps(obs)
    dt_nom = 1.0 / eff_fps
    eff_fs = _infer_frame_size(court_cal=court_cal, frame_size=frame_size)
    s_h = _resolution_scale(eff_fs[1] if eff_fs is not None else None)
    half_win = 3 if eff_fps < 20.0 else max(3, int(round(0.10 * eff_fps)))
    eff_min_vy = float(min_vertical_vel_px_s) * s_h
    low_override = float(min_vertical_vel_px_s) < 40.0
    disp_floor = (
        min(4.0 * s_h, max(0.5 * s_h, eff_min_vy * dt_nom * 0.5))
        if low_override
        else 4.0 * s_h
    )
    delta_vy_floor = (
        2.0 * eff_min_vy if low_override else max(2.0 * eff_min_vy, 80.0 * s_h)
    )
    static_win_len = max(5, int(round(0.20 * eff_fps)))
    static_rad = max(4.0, 6.0 * s_h)
    outlier_speed = 3500.0 * s_h

    # Guarded import of image-space net-band polygon (parallel module)
    net_poly: list[tuple[float, float]] | None = None
    point_in_poly_fn: Callable[[float, float, Any], bool] | None = None
    if use_net_band_polygon and court_cal is not None:
        try:
            from .court_geom import (
                point_in_polygon as _pip,
                project_net_band_polygon as _pnbp,
            )

            poly_cand = _pnbp(court_cal)
            if poly_cand and len(poly_cand) >= 3:
                net_poly = list(poly_cand)
                point_in_poly_fn = _pip
        except (ImportError, AttributeError, Exception):
            net_poly = None
            point_in_poly_fn = None

    def _is_racquet_hit(frame_idx: int, bx: float, by: float) -> bool:
        if player_poses is None:
            return False
        for pose in _extract_poses_at_frame(player_poses, frame_idx):
            pg = _pose_geometry(pose, s_h=s_h)
            if pg is None or not pg["wrists"]:
                continue
            tlen = pg["torso_len"]
            ankle_y = pg["ankle_y"]
            hip_y = pg["hip_y"]
            above_floor = (
                by < ankle_y - 0.3 * tlen
                if ankle_y is not None
                else (by < hip_y + 0.5 * tlen if hip_y is not None else True)
            )
            if not above_floor:
                continue
            for wx, wy in pg["wrists"]:
                if math.hypot(bx - wx, by - wy) <= 1.8 * tlen:
                    return True
        return False

    def _is_static_local(center_idx: int) -> bool:
        half = max(2, static_win_len // 2)
        lo = max(0, center_idx - half)
        hi = min(len(obs), center_idx + half + 1)
        win = obs[lo:hi]
        if len(win) < static_win_len:
            return False
        if (win[-1].frame_idx - win[0].frame_idx) > static_win_len + 2:
            return False
        med_x = float(np.median([float(o.x_px) for o in win]))  # type: ignore[arg-type]
        med_y = float(np.median([float(o.y_px) for o in win]))  # type: ignore[arg-type]
        max_d = max(math.hypot(float(o.x_px) - med_x, float(o.y_px) - med_y) for o in win)  # type: ignore[arg-type]
        return max_d <= static_rad

    events: list[BallEvent] = []
    last_bounce_frame = -10_000
    last_net_frame = -10_000

    for i in range(1, len(obs) - 1):
        prev_o, cur_o, next_o = obs[i - 1], obs[i], obs[i + 1]
        gap_before = cur_o.frame_idx - prev_o.frame_idx - 1
        gap_after = next_o.frame_idx - cur_o.frame_idx - 1
        if gap_before > max_occluded_gap or gap_after > max_occluded_gap:
            continue

        # Build contiguous pre/post windows (never bridging gaps > max_occluded_gap)
        pre_pts = [cur_o]
        for j in range(i - 1, max(-1, i - half_win - 1), -1):
            g = pre_pts[0].frame_idx - obs[j].frame_idx - 1
            if g > max_occluded_gap:
                break
            pre_pts.insert(0, obs[j])
        post_pts = [cur_o]
        for j in range(i + 1, min(len(obs), i + half_win + 1)):
            g = obs[j].frame_idx - post_pts[-1].frame_idx - 1
            if g > max_occluded_gap:
                break
            post_pts.append(obs[j])

        win_all = pre_pts + post_pts[1:]
        max_gap_win = max(
            (b.frame_idx - a.frame_idx - 1 for a, b in zip(win_all[:-1], win_all[1:])),
            default=0,
        )

        dt1 = max(1e-4, cur_o.t_s - prev_o.t_s)
        dt2 = max(1e-4, next_o.t_s - cur_o.t_s)
        assert prev_o.x_px is not None and prev_o.y_px is not None
        assert cur_o.x_px is not None and cur_o.y_px is not None
        assert next_o.x_px is not None and next_o.y_px is not None

        t_pre_eval = cur_o.t_s - 0.5 * dt1
        t_post_eval = cur_o.t_s + 0.5 * dt2
        vx_pre, vy_pre, _ax1, _ay1 = _fit_arc_velocity(
            pre_pts, t_pre_eval, enable_quadratic=enable_quadratic_fit
        )
        vx_post, vy_post, _ax2, _ay2 = _fit_arc_velocity(
            post_pts, t_post_eval, enable_quadratic=enable_quadratic_fit
        )

        # Raw 3-point velocities for peak & sanity cross-check
        vy1_raw = (cur_o.y_px - prev_o.y_px) / dt1
        vy2_raw = (next_o.y_px - cur_o.y_px) / dt2
        s1 = math.hypot(vx_pre, vy_pre)
        s2 = math.hypot(vx_post, vy_post)
        speed_drop_ratio = s2 / max(1e-4, s1)
        delta_vy = vy_pre - vy_post
        curvature_peak = delta_vy / max(1e-4, 0.5 * (dt1 + dt2))

        disp_pre = math.hypot(cur_o.x_px - prev_o.x_px, cur_o.y_px - prev_o.y_px) / max(
            1, cur_o.frame_idx - prev_o.frame_idx
        )
        disp_post = math.hypot(next_o.x_px - cur_o.x_px, next_o.y_px - cur_o.y_px) / max(
            1, next_o.frame_idx - cur_o.frame_idx
        )

        is_static = _is_static_local(i)
        is_outlier = (s1 > outlier_speed) or (s2 > outlier_speed)

        r_raw = getattr(cur_o, "radius_px", None)
        if r_raw is not None and math.isfinite(float(r_raw)):
            ball_radius_px = float(np.clip(float(r_raw), 2.0 * s_h, 12.0 * s_h))
        else:
            ball_radius_px = 0.0

        xm, ym = _project_court_pt(court_cal, cur_o.x_px, cur_o.y_px + ball_radius_px)

        if net_poly is not None and point_in_poly_fn is not None:
            in_net_band = bool(point_in_poly_fn(cur_o.x_px, cur_o.y_px, net_poly))
        else:
            in_net_band = ym is not None and abs(ym - NET_Y_M) <= net_band_m

        # Sustained downward drop count after cur_o
        post_drop_frames = 0
        for j in range(i, len(obs) - 1):
            a_o, b_o = obs[j], obs[j + 1]
            if (b_o.frame_idx - a_o.frame_idx - 1) > max_occluded_gap:
                break
            if float(b_o.y_px) > float(a_o.y_px):  # type: ignore[arg-type]
                post_drop_frames += 1
            else:
                break

        speed_drop = s1 >= eff_min_vy and speed_drop_ratio <= (1.0 - min_speed_drop_ratio)
        brake_ratio = 0.45 if (court_cal is not None and in_net_band) else 0.35
        horiz_brake = abs(vx_pre) >= eff_min_vy * 0.5 and abs(vx_post) <= brake_ratio * abs(vx_pre)
        horiz_reversal = (vx_pre * vx_post < 0.0) and abs(vx_pre) >= eff_min_vy * 0.5
        downward_deflection = (
            vy_post >= max(vy_pre, 0.0) + (80.0 * s_h if not low_override else eff_min_vy * 0.5)
        ) or (vy_post >= 0.0 and post_drop_frames >= 2)

        kin = {
            "vy_pre": round(float(vy_pre), 2),
            "vy_post": round(float(vy_post), 2),
            "vx_pre": round(float(vx_pre), 2),
            "vx_post": round(float(vx_post), 2),
            "speed_before": round(float(s1), 2),
            "speed_after": round(float(s2), 2),
            "speed_drop_ratio": round(float(speed_drop_ratio), 4),
            "curvature_peak": round(float(curvature_peak), 2),
            "delta_vy": round(float(delta_vy), 2),
            "in_net_band": bool(in_net_band),
            "horiz_brake": bool(horiz_brake),
            "horiz_reversal": bool(horiz_reversal),
            "downward_deflection": bool(downward_deflection),
            "post_drop_frames": int(post_drop_frames),
            "ball_radius_px": round(float(ball_radius_px), 2),
            "is_static_distractor": bool(is_static),
            "is_velocity_outlier": bool(is_outlier),
            "observed_frames_window": int(len(win_all)),
            "max_gap_window": int(max_gap_win),
            "gap_bridged": False,
        }

        if is_static or is_outlier:
            continue

        # 1) Bounce candidate: downward->upward reversal, local y peak, positive curvature,
        #    displacement floor, and not a racquet hit near wrist above ankle line.
        local_y_peak = cur_o.y_px >= prev_o.y_px and cur_o.y_px >= next_o.y_px
        raw_reversal = vy1_raw > 0.0 and vy2_raw < 0.0
        rev_strong = (vy_pre >= eff_min_vy and vy_post <= -eff_min_vy) or (
            vy_pre >= 140.0 * s_h and vy_post <= -0.35 * 140.0 * s_h
        )
        disp_ok = max(disp_pre, disp_post) >= disp_floor and min(disp_pre, disp_post) >= disp_floor * 0.5
        if (
            local_y_peak
            and raw_reversal
            and rev_strong
            and delta_vy >= delta_vy_floor
            and disp_ok
            and (cur_o.frame_idx - last_bounce_frame) >= min_separation_frames
            and not _is_racquet_hit(cur_o.frame_idx, cur_o.x_px, cur_o.y_px)
        ):
            mag = min(1.0, (abs(vy_pre) + abs(vy_post)) / max(1.0, 600.0 * s_h))
            conf = float(
                np.clip(
                    0.55 * min(prev_o.confidence, cur_o.confidence, next_o.confidence)
                    + 0.45 * mag,
                    0.25,
                    0.95,
                )
            )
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
                    kinematics=kin,
                )
            )
            last_bounce_frame = cur_o.frame_idx
            continue

        # 2) Net contact candidate:
        #    - With calibration: inside image-space net band (or fallback ground band)
        #      + deceleration/brake/reversal + downward deflection.
        #    - Without calibration: never fire on 1-frame spikes, speeding-up balls,
        #      low horizontal-speed arcs, or extreme top/bottom image edges.
        net_hit_cal = court_cal is not None and in_net_band and (
            speed_drop or horiz_brake or horiz_reversal
        ) and downward_deflection
        uncal_speed_drop_ok = (speed_drop_ratio < 0.90) and (
            (speed_drop_ratio <= min_speed_drop_ratio)
            or (horiz_brake and speed_drop_ratio <= 0.65)
        )
        uncal_vx_ok = abs(vx_pre) >= 80.0 * s_h
        uncal_defl_ok = vy_post >= max(vy_pre, 0.0) + (
            40.0 * s_h if not low_override else eff_min_vy * 0.5
        )
        uncal_not_edge = (
            True if eff_fs is None else (0.20 * eff_fs[1] <= cur_o.y_px <= 0.92 * eff_fs[1])
        )
        net_hit_uncal = court_cal is None and (
            uncal_speed_drop_ok
            and uncal_vx_ok
            and horiz_reversal
            and uncal_defl_ok
            and post_drop_frames >= 2
            and uncal_not_edge
        )
        if (net_hit_cal or net_hit_uncal) and (cur_o.frame_idx - last_net_frame) >= min_separation_frames:
            drop_strength = float(
                np.clip(
                    1.0 - min(speed_drop_ratio, abs(vx_post) / max(1e-4, abs(vx_pre))),
                    0.0,
                    1.0,
                )
            )
            raw_conf = (
                0.45 * min(prev_o.confidence, cur_o.confidence, next_o.confidence)
                + 0.45 * drop_strength
                + (0.10 if in_net_band else 0.0)
            )
            if court_cal is None:
                conf = float(np.clip(raw_conf, 0.20, 0.48))
                reason = "deceleration_reversal_drop_uncalibrated"
            else:
                conf = float(np.clip(raw_conf, 0.20, 0.92))
                reason = "net_band_deceleration_drop" if net_poly is not None else "net_plane_deceleration_drop"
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
                    reason=reason,
                    pre_frame_idx=prev_o.frame_idx,
                    post_frame_idx=next_o.frame_idx,
                    kinematics=kin,
                )
            )
            last_net_frame = cur_o.frame_idx

    # Optional 2-frame gap ray-intersection bounce check (never fabricates BallObservation)
    if allow_two_frame_gap and max_occluded_gap < 2:
        for i in range(1, len(obs) - 2):
            a_prev, a_o, b_o, b_next = obs[i - 1], obs[i], obs[i + 1], obs[i + 2]
            gap = b_o.frame_idx - a_o.frame_idx - 1
            if gap != 2:
                continue
            if (a_o.frame_idx - a_prev.frame_idx - 1) > max_occluded_gap:
                continue
            if (b_next.frame_idx - b_o.frame_idx - 1) > max_occluded_gap:
                continue
            dt_pre = max(1e-4, a_o.t_s - a_prev.t_s)
            dt_post = max(1e-4, b_next.t_s - b_o.t_s)
            vx_pre = (float(a_o.x_px) - float(a_prev.x_px)) / dt_pre  # type: ignore[arg-type]
            vy_pre = (float(a_o.y_px) - float(a_prev.y_px)) / dt_pre  # type: ignore[arg-type]
            vx_post = (float(b_next.x_px) - float(b_o.x_px)) / dt_post  # type: ignore[arg-type]
            vy_post = (float(b_next.y_px) - float(b_o.y_px)) / dt_post  # type: ignore[arg-type]
            if not (vy_pre >= eff_min_vy and vy_post <= -eff_min_vy):
                continue
            denom = vy_pre - vy_post
            if abs(denom) < 1e-4:
                continue
            t_hit = (
                (float(b_o.y_px) - float(a_o.y_px)) + vy_pre * a_o.t_s - vy_post * b_o.t_s  # type: ignore[arg-type]
            ) / denom
            if not (a_o.t_s < t_hit < b_o.t_s):
                continue
            x_hit = 0.5 * (
                float(a_o.x_px) + vx_pre * (t_hit - a_o.t_s)  # type: ignore[arg-type]
                + float(b_o.x_px) + vx_post * (t_hit - b_o.t_s)  # type: ignore[arg-type]
            )
            y_hit = float(a_o.y_px) + vy_pre * (t_hit - a_o.t_s)  # type: ignore[arg-type]
            if y_hit < max(float(a_o.y_px), float(b_o.y_px)):  # type: ignore[arg-type]
                continue
            f_hit = int(round(a_o.frame_idx + (t_hit - a_o.t_s) * eff_fps))
            f_hit = max(a_o.frame_idx + 1, min(b_o.frame_idx - 1, f_hit))
            if any(abs(e.frame_idx - f_hit) < min_separation_frames for e in events if e.kind == "bounce_candidate"):
                continue
            if _is_racquet_hit(f_hit, x_hit, y_hit):
                continue
            s1 = math.hypot(vx_pre, vy_pre)
            s2 = math.hypot(vx_post, vy_post)
            if s1 > outlier_speed or s2 > outlier_speed:
                continue
            xm, ym = _project_court_pt(court_cal, x_hit, y_hit)
            kin_gap = {
                "vy_pre": round(float(vy_pre), 2),
                "vy_post": round(float(vy_post), 2),
                "vx_pre": round(float(vx_pre), 2),
                "vx_post": round(float(vx_post), 2),
                "speed_before": round(float(s1), 2),
                "speed_after": round(float(s2), 2),
                "speed_drop_ratio": round(float(s2 / max(1e-4, s1)), 4),
                "curvature_peak": round(float((vy_pre - vy_post) / max(1e-4, 0.5 * (dt_pre + dt_post))), 2),
                "delta_vy": round(float(vy_pre - vy_post), 2),
                "in_net_band": bool(ym is not None and abs(ym - NET_Y_M) <= net_band_m),
                "horiz_brake": bool(abs(vx_pre) >= eff_min_vy * 0.5 and abs(vx_post) <= 0.35 * abs(vx_pre)),
                "horiz_reversal": bool(vx_pre * vx_post < 0.0 and abs(vx_pre) >= eff_min_vy * 0.5),
                "downward_deflection": False,
                "post_drop_frames": 0,
                "ball_radius_px": 0.0,
                "is_static_distractor": False,
                "is_velocity_outlier": False,
                "observed_frames_window": 4,
                "max_gap_window": 2,
                "gap_bridged": True,
            }
            events.append(
                BallEvent(
                    kind="bounce_candidate",
                    frame_idx=f_hit,
                    t_s=float(t_hit),
                    x_px=float(x_hit),
                    y_px=float(y_hit),
                    x_m=xm,
                    y_m=ym,
                    confidence=float(np.clip(0.35 * min(a_o.confidence, b_o.confidence) + 0.10, 0.20, 0.42)),
                    reason="gap_bridged_vertical_reversal",
                    pre_frame_idx=a_o.frame_idx,
                    post_frame_idx=b_o.frame_idx,
                    kinematics=kin_gap,
                )
            )
        events.sort(key=lambda e: e.frame_idx)

    return events


def detect_rally_continuation(
    observations: Sequence[BallObservation],
    event_frame_idx: int,
    *,
    court_cal: Any | None = None,
    opponent_poses: Any | None = None,
    hit_half: str | None = None,
    fps: float = 30.0,
    min_delay_s: float = 0.15,
    max_window_s: float = 1.8,
    min_observed_frames: int = 3,
    frame_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Check whether play continued after a candidate bounce/net event.

    Inspects observed frames in ``[t_e + min_delay_s, t_e + max_window_s]`` for
    at least ``min_observed_frames`` showing the ball crossing ``NET_Y_M`` back
    toward the hitter's half, reversing direction toward the hitter, or being
    struck by the opponent.
    """
    eff_fps = float(fps) if fps > 0 else _infer_fps(observations)
    obs = sorted(
        (
            o
            for o in observations
            if o.state == "observed" and o.x_px is not None and o.y_px is not None
        ),
        key=lambda o: o.frame_idx,
    )
    if not obs:
        return {
            "continued": False,
            "continuation_frames": 0,
            "net_crossed_back": False,
            "post_event_stroke_detected": False,
            "direction_reversed": False,
            "reason": "no_observations",
        }

    t_e: float | None = None
    for o in observations:
        if o.frame_idx == event_frame_idx:
            t_e = float(o.t_s)
            break
    if t_e is None:
        ref = observations[0]
        t_e = float(ref.t_s) + (event_frame_idx - ref.frame_idx) / eff_fps

    pre_obs = [o for o in obs if o.frame_idx <= event_frame_idx][-4:]
    post_obs = [
        o for o in obs if (t_e + min_delay_s) <= o.t_s <= (t_e + max_window_s)
    ]
    n_post = len(post_obs)

    # Pre-event velocity & half estimate
    pre_vx, pre_vy = 0.0, 0.0
    if len(pre_obs) >= 2:
        dt_p = max(1e-4, pre_obs[-1].t_s - pre_obs[0].t_s)
        pre_vx = (float(pre_obs[-1].x_px) - float(pre_obs[0].x_px)) / dt_p  # type: ignore[arg-type]
        pre_vy = (float(pre_obs[-1].y_px) - float(pre_obs[0].y_px)) / dt_p  # type: ignore[arg-type]

    def _project_corridor(o: BallObservation) -> tuple[float, float, float] | None:
        xm, ym = _project_court_pt(court_cal, float(o.x_px), float(o.y_px))  # type: ignore[arg-type]
        if xm is None or ym is None:
            return None
        if -2.0 <= xm <= 13.0 and 0.0 <= ym <= 23.77:
            return (float(o.t_s), float(xm), float(ym))
        return None

    def _within_court_speed(
        a: tuple[float, float, float], b: tuple[float, float, float]
    ) -> bool:
        dt_m = abs(b[0] - a[0])
        if dt_m <= 1e-4:
            return False
        dx_m = b[1] - a[1]
        dy_m = b[2] - a[2]
        return (abs(dy_m) / dt_m) <= 55.0 and (math.hypot(dx_m, dy_m) / dt_m) <= 65.0

    def _has_consec_pair(vals: Sequence[float], pred: Callable[[float], bool]) -> int | None:
        for idx_v in range(len(vals) - 1):
            if pred(vals[idx_v]) and pred(vals[idx_v + 1]):
                return idx_v
        return None

    hitter_half = hit_half if hit_half in ("near", "far") else None
    pre_court: list[tuple[float, float, float]] = []
    pre_ym_vals: list[float] = []
    if court_cal is not None:
        for o in pre_obs:
            pt = _project_corridor(o)
            if pt is None:
                continue
            if pre_court and not _within_court_speed(pre_court[-1], pt):
                continue
            pre_court.append(pt)
            pre_ym_vals.append(pt[2])
        if hitter_half is None and pre_ym_vals:
            hitter_half = "near" if pre_ym_vals[0] > NET_Y_M else "far"

    # Post-event court-Y crossing back into hitter's half:
    # guard against above-horizon / fast airborne ground-plane projections by
    # enforcing strict court corridor bounds, physical step speeds (<=55 m/s
    # longitudinal, <=65 m/s total), and >=2 consecutive buffered opposite-side frames.
    net_buf_m = 0.5
    far_thresh_m = NET_Y_M - net_buf_m   # 11.385 m
    near_thresh_m = NET_Y_M + net_buf_m  # 12.385 m
    net_crossed_back = False
    post_court: list[tuple[float, float, float]] = []
    post_ym_vals: list[float] = []
    if court_cal is not None and post_obs:
        anchor = pre_court[-1] if pre_court else None
        for o in post_obs:
            pt = _project_corridor(o)
            if pt is None:
                continue
            ref_pt = post_court[-1] if post_court else anchor
            if ref_pt is not None and not _within_court_speed(ref_pt, pt):
                continue
            post_court.append(pt)
            post_ym_vals.append(pt[2])
        if len(post_ym_vals) >= 2:
            if hitter_half == "near":
                far_pre = any(y <= far_thresh_m for y in pre_ym_vals[-1:])
                far_post_idx = _has_consec_pair(post_ym_vals, lambda y: y <= far_thresh_m)
                if far_pre and _has_consec_pair(post_ym_vals, lambda y: y >= near_thresh_m) is not None:
                    net_crossed_back = True
                elif (
                    far_post_idx is not None
                    and _has_consec_pair(post_ym_vals[far_post_idx + 2 :], lambda y: y >= near_thresh_m) is not None
                ):
                    net_crossed_back = True
            elif hitter_half == "far":
                near_pre = any(y >= near_thresh_m for y in pre_ym_vals[-1:])
                near_post_idx = _has_consec_pair(post_ym_vals, lambda y: y >= near_thresh_m)
                if near_pre and _has_consec_pair(post_ym_vals, lambda y: y <= far_thresh_m) is not None:
                    net_crossed_back = True
                elif (
                    near_post_idx is not None
                    and _has_consec_pair(post_ym_vals[near_post_idx + 2 :], lambda y: y <= far_thresh_m) is not None
                ):
                    net_crossed_back = True
            else:
                far_idx = _has_consec_pair(post_ym_vals, lambda y: y <= far_thresh_m)
                near_idx = _has_consec_pair(post_ym_vals, lambda y: y >= near_thresh_m)
                if far_idx is not None and near_idx is not None and abs(far_idx - near_idx) >= 2:
                    net_crossed_back = True

    # Velocity reversal toward hitter's half
    direction_reversed = False
    if len(pre_obs) >= 2 and len(post_obs) >= 2:
        dt_q = max(1e-4, post_obs[-1].t_s - post_obs[0].t_s)
        post_vx = (float(post_obs[-1].x_px) - float(post_obs[0].x_px)) / dt_q  # type: ignore[arg-type]
        post_vy = (float(post_obs[-1].y_px) - float(post_obs[0].y_px)) / dt_q  # type: ignore[arg-type]
        pre_spd = math.hypot(pre_vx, pre_vy)
        post_spd = math.hypot(post_vx, post_vy)
        if pre_spd >= 20.0 and post_spd >= 20.0:
            cos_r = (pre_vx * post_vx + pre_vy * post_vy) / (pre_spd * post_spd)
            if cos_r <= -0.35:
                direction_reversed = True
    # Also check any mid-window reversal across consecutive post-obs triplets
    if not direction_reversed and len(post_obs) >= 3 and len(pre_obs) >= 2:
        for j in range(1, len(post_obs)):
            a_o, b_o = post_obs[j - 1], post_obs[j]
            dt_ab = max(1e-4, b_o.t_s - a_o.t_s)
            pvx = (float(b_o.x_px) - float(a_o.x_px)) / dt_ab  # type: ignore[arg-type]
            pvy = (float(b_o.y_px) - float(a_o.y_px)) / dt_ab  # type: ignore[arg-type]
            pre_spd = math.hypot(pre_vx, pre_vy)
            post_spd = math.hypot(pvx, pvy)
            if pre_spd >= 20.0 and post_spd >= 20.0:
                if ((pre_vx * pvx + pre_vy * pvy) / (pre_spd * post_spd)) <= -0.5:
                    direction_reversed = True
                    break

    # Opponent racquet stroke inside post-event window
    post_event_stroke_detected = False
    if opponent_poses is not None and n_post >= 2:
        for j, cur_o in enumerate(post_obs):
            poses_here = _extract_poses_at_frame(opponent_poses, cur_o.frame_idx)
            if not poses_here:
                continue
            near_wrist = False
            for pose in poses_here:
                pg = _pose_geometry(pose)
                if pg is None:
                    continue
                for wx, wy in pg["wrists"]:
                    if math.hypot(float(cur_o.x_px) - wx, float(cur_o.y_px) - wy) <= 2.0 * pg["torso_len"]:  # type: ignore[arg-type]
                        near_wrist = True
                        break
                if near_wrist:
                    break
            if not near_wrist:
                continue
            # Check velocity change or surge at this frame
            if 0 < j < len(post_obs) - 1:
                p_o, n_o = post_obs[j - 1], post_obs[j + 1]
                dt1 = max(1e-4, cur_o.t_s - p_o.t_s)
                dt2 = max(1e-4, n_o.t_s - cur_o.t_s)
                v1 = ((float(cur_o.x_px) - float(p_o.x_px)) / dt1, (float(cur_o.y_px) - float(p_o.y_px)) / dt1)  # type: ignore[arg-type]
                v2 = ((float(n_o.x_px) - float(cur_o.x_px)) / dt2, (float(n_o.y_px) - float(cur_o.y_px)) / dt2)  # type: ignore[arg-type]
                turn = _angle_deg_between(v1, v2)
                surge = math.hypot(*v2) / max(1e-3, math.hypot(*v1))
                if turn >= 40.0 or surge >= 1.30:
                    post_event_stroke_detected = True
                    break
            elif n_post >= 2:
                # Edge frame near opponent wrist still counts if overall direction reversed
                if direction_reversed:
                    post_event_stroke_detected = True
                    break

    eff_fs = _infer_frame_size(court_cal=court_cal, frame_size=frame_size)
    s_h = _resolution_scale(eff_fs[1] if eff_fs is not None else None)
    moving_to_hitter = False
    uncal_sustained_arc = False
    if direction_reversed:
        if court_cal is not None and post_ym_vals and hitter_half is not None:
            if hitter_half == "near":
                moving_to_hitter = post_ym_vals[-1] > post_ym_vals[0] + 0.5
            else:
                moving_to_hitter = post_ym_vals[-1] < post_ym_vals[0] - 0.5
        elif court_cal is None:
            # Without court calibration, a short bare reversal is ambiguous.
            # Require a sustained coherent return arc (>= max(5, min_observed_frames)
            # observed frames, >= 120 * s_h px net displacement, consistent heading).
            sustained_min = max(5, int(min_observed_frames))
            if n_post >= sustained_min:
                dx_net = float(post_obs[-1].x_px) - float(post_obs[0].x_px)  # type: ignore[arg-type]
                dy_net = float(post_obs[-1].y_px) - float(post_obs[0].y_px)  # type: ignore[arg-type]
                disp_net = math.hypot(dx_net, dy_net)
                if disp_net >= 120.0 * s_h:
                    step_cos: list[float] = []
                    for a_o, b_o in zip(post_obs[:-1], post_obs[1:]):
                        sx = float(b_o.x_px) - float(a_o.x_px)  # type: ignore[arg-type]
                        sy = float(b_o.y_px) - float(a_o.y_px)  # type: ignore[arg-type]
                        sn = math.hypot(sx, sy)
                        if sn >= 2.0 * s_h:
                            step_cos.append((sx * dx_net + sy * dy_net) / (sn * disp_net))
                    if step_cos and float(np.median(step_cos)) >= 0.70:
                        uncal_sustained_arc = True

    continued = (n_post >= min_observed_frames) and (
        net_crossed_back or post_event_stroke_detected or moving_to_hitter or uncal_sustained_arc
    )
    if not continued:
        if n_post < min_observed_frames:
            reason = "insufficient_post_event_frames"
        elif court_cal is None and direction_reversed:
            reason = "uncalibrated_ambiguous_reversal"
        else:
            reason = "no_continuation_cue"
    elif post_event_stroke_detected:
        reason = "opponent_stroke_detected"
    elif net_crossed_back:
        reason = "net_crossed_back"
    elif uncal_sustained_arc:
        reason = "sustained_return_arc_uncalibrated"
    else:
        reason = "direction_reversed_toward_hitter"

    return {
        "continued": bool(continued),
        "continuation_frames": int(n_post),
        "net_crossed_back": bool(net_crossed_back),
        "post_event_stroke_detected": bool(post_event_stroke_detected),
        "direction_reversed": bool(direction_reversed),
        "reason": reason,
    }


def detect_kinematic_stops(
    observations: Sequence[BallObservation],
    *,
    court_cal: Any | None = None,
    fps: float = 30.0,
    min_separation_frames: int = 5,
    frame_size: tuple[int, int] | None = None,
) -> list[KinematicStopCandidate]:
    """Detect abrupt ball deceleration/stop candidates from observed frames."""
    obs = sorted(
        (
            o
            for o in observations
            if o.state == "observed" and o.x_px is not None and o.y_px is not None
        ),
        key=lambda o: o.frame_idx,
    )
    if len(obs) < 4:
        return []

    eff_fps = float(fps) if fps > 0 else _infer_fps(obs)
    eff_fs = _infer_frame_size(court_cal=court_cal, frame_size=frame_size)
    s_h = _resolution_scale(eff_fs[1] if eff_fs is not None else None)
    min_pre_speed = 150.0 * s_h
    stop_rad = max(6.0, 10.0 * s_h)

    stops: list[KinematicStopCandidate] = []
    last_stop_frame = -10_000

    for i in range(1, len(obs) - 2):
        cur_o = obs[i]
        if (cur_o.frame_idx - last_stop_frame) < min_separation_frames:
            continue

        pre_pts = [cur_o]
        for j in range(i - 1, max(-1, i - 4), -1):
            if (pre_pts[0].frame_idx - obs[j].frame_idx - 1) > 1:
                break
            pre_pts.insert(0, obs[j])
        post_pts = [cur_o]
        for j in range(i + 1, min(len(obs), i + 4)):
            if (obs[j].frame_idx - post_pts[-1].frame_idx - 1) > 1:
                break
            post_pts.append(obs[j])
        if len(pre_pts) < 2 or len(post_pts) < 2:
            continue

        pre_speeds = [
            math.hypot(float(b.x_px) - float(a.x_px), float(b.y_px) - float(a.y_px))  # type: ignore[arg-type]
            / max(1e-4, b.t_s - a.t_s)
            for a, b in zip(pre_pts[:-1], pre_pts[1:])
        ]
        post_speeds = [
            math.hypot(float(b.x_px) - float(a.x_px), float(b.y_px) - float(a.y_px))  # type: ignore[arg-type]
            / max(1e-4, b.t_s - a.t_s)
            for a, b in zip(post_pts[:-1], post_pts[1:])
        ]
        s_before = float(np.median(pre_speeds))
        s_after = float(np.median(post_speeds))
        if s_before < min_pre_speed:
            continue
        ratio = s_after / max(1e-4, s_before)
        if ratio > 0.35:
            continue

        static_after = 0
        cx, cy = float(cur_o.x_px), float(cur_o.y_px)  # type: ignore[arg-type]
        for j in range(i + 1, len(obs)):
            if (obs[j].frame_idx - obs[j - 1].frame_idx - 1) > 1:
                break
            d = math.hypot(float(obs[j].x_px) - cx, float(obs[j].y_px) - cy)  # type: ignore[arg-type]
            if d <= stop_rad or (
                d / max(1e-4, obs[j].t_s - cur_o.t_s) <= 0.35 * s_before
            ):
                static_after += 1
            else:
                break
        if static_after < 2:
            continue

        xm, ym = _project_court_pt(court_cal, cx, cy)
        drop_strength = float(np.clip(1.0 - ratio, 0.0, 1.0))
        persist_bonus = min(1.0, static_after / max(3.0, 0.20 * eff_fps))
        conf = float(
            np.clip(
                0.45 * cur_o.confidence + 0.35 * drop_strength + 0.20 * persist_bonus,
                0.25,
                0.95,
            )
        )
        stops.append(
            KinematicStopCandidate(
                frame_idx=int(cur_o.frame_idx),
                t_s=float(cur_o.t_s),
                x_px=cx,
                y_px=cy,
                x_m=xm,
                y_m=ym,
                speed_before_px_s=s_before,
                speed_after_px_s=s_after,
                speed_drop_ratio=ratio,
                static_after_frames=static_after,
                confidence=conf,
                reason="abrupt_deceleration_stop",
            )
        )
        last_stop_frame = int(cur_o.frame_idx)

    return stops


def refine_exit_states(
    observations: Sequence[BallObservation],
    frame_w: int,
    frame_h: int,
    *,
    edge_margin_px: float = 60.0,
    static_px: float = 4.0,
    static_min_run: int = 6,
    fps: float = 30.0,
) -> list[BallObservation]:
    """Honesty post-pass over a tracked sequence.

    1. Static / dead-ball false positives:
       - Consecutive run of ``>= static_min_run`` observed frames whose total
         spread per frame is ``< static_px``.
       - Sliding-window centroid-radius check: any window of
         ``max(5, round(0.20 * fps))`` observed frames whose max distance to
         the window median is ``<= max(static_px, 6.0 * s_h)``.
       - Persistent background cluster across gaps: stationary ``(x, y)``
         cluster reappearing across multiple disjoint runs.
    2. Edge exits: when the ball's last observed position is within
       ``edge_margin_px`` of the frame boundary, or a 2-point ballistic vector
       exits the frame during the following gap, label the exiting gap frames
       ``"out_of_frame"``. Mid-frame ``"out_of_frame"`` guesses are demoted to
       ``"occluded"``.
    Coordinates are always ``None`` on non-observed frames.
    """
    obs = list(observations)
    n = len(obs)
    if n == 0:
        return obs

    eff_fps = float(fps) if fps > 0 else _infer_fps(obs)
    s_h = _resolution_scale(frame_h)
    slide_win = max(5, int(round(0.20 * eff_fps)))
    slide_rad = max(float(static_px), 6.0 * s_h)
    cluster_rad = max(float(static_px) * 1.5, 8.0 * s_h)
    extrap_steps = max(4, int(round(8.0 * eff_fps / 30.0)))

    def _strip(o: BallObservation, state: BallFrameState) -> BallObservation:
        return BallObservation(
            frame_idx=o.frame_idx,
            t_s=o.t_s,
            state=state,
            x_px=None,
            y_px=None,
            confidence=0.0,
            source=o.source,
            predicted_px_internal_only=o.predicted_px_internal_only,
        )

    obs_idx = [i for i, o in enumerate(obs) if o.state == "observed"]
    demote: set[int] = set()

    # 1a) Contiguous-run spread check
    runs: list[list[int]] = []
    for i in obs_idx:
        if runs and i - runs[-1][-1] <= 6:
            p = obs[runs[-1][-1]]
            o = obs[i]
            d = math.hypot(float(o.x_px) - float(p.x_px), float(o.y_px) - float(p.y_px))  # type: ignore[arg-type]
            if d < 40.0 * s_h * (i - runs[-1][-1]) or d < 40.0 * (i - runs[-1][-1]):
                runs[-1].append(i)
                continue
        runs.append([i])
    for rr in runs:
        if len(rr) >= static_min_run:
            xs = [float(obs[k].x_px) for k in rr]  # type: ignore[arg-type]
            ys = [float(obs[k].y_px) for k in rr]  # type: ignore[arg-type]
            spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
            if spread / max(1, rr[-1] - rr[0]) < static_px:
                for k in range(rr[0], rr[-1] + 1):
                    demote.add(k)

    # 1b) Sliding-window centroid-radius static / dead-ball suppression
    if len(obs_idx) >= slide_win:
        max_win_span = max(slide_win + 2, int(round(slide_win * 1.5)))
        for start in range(0, len(obs_idx) - slide_win + 1):
            win_idxs = obs_idx[start : start + slide_win]
            if (obs[win_idxs[-1]].frame_idx - obs[win_idxs[0]].frame_idx) > max_win_span:
                continue
            xs = [float(obs[k].x_px) for k in win_idxs]  # type: ignore[arg-type]
            ys = [float(obs[k].y_px) for k in win_idxs]  # type: ignore[arg-type]
            med_x = float(np.median(xs))
            med_y = float(np.median(ys))
            max_d = max(math.hypot(x - med_x, y - med_y) for x, y in zip(xs, ys))
            if max_d <= slide_rad:
                for k in win_idxs:
                    demote.add(k)

    # 1c) Persistent background cluster suppression across disjoint runs
    if len(obs_idx) >= 3:
        clusters: list[list[int]] = []
        centroids: list[tuple[float, float]] = []
        for idx in obs_idx:
            x = float(obs[idx].x_px)  # type: ignore[arg-type]
            y = float(obs[idx].y_px)  # type: ignore[arg-type]
            best_c = -1
            best_d = cluster_rad
            for ci, (cx, cy) in enumerate(centroids):
                d = math.hypot(x - cx, y - cy)
                if d <= best_d:
                    best_d = d
                    best_c = ci
            if best_c >= 0:
                clusters[best_c].append(idx)
                m = clusters[best_c]
                centroids[best_c] = (
                    float(np.median([float(obs[k].x_px) for k in m])),  # type: ignore[arg-type]
                    float(np.median([float(obs[k].y_px) for k in m])),  # type: ignore[arg-type]
                )
            else:
                clusters.append([idx])
                centroids.append((x, y))

        min_cluster_pts = max(3, static_min_run // 2)
        for cl in clusters:
            if len(cl) < min_cluster_pts:
                continue
            # Split into disjoint runs separated by >= 2 frame gap
            sub_runs: list[list[int]] = []
            for k in sorted(cl):
                if sub_runs and obs[k].frame_idx - obs[sub_runs[-1][-1]].frame_idx <= 2:
                    sub_runs[-1].append(k)
                else:
                    sub_runs.append([k])
            if len(sub_runs) < 2:
                continue
            cx = float(np.median([float(obs[k].x_px) for k in cl]))  # type: ignore[arg-type]
            cy = float(np.median([float(obs[k].y_px) for k in cl]))  # type: ignore[arg-type]
            max_d = max(
                math.hypot(float(obs[k].x_px) - cx, float(obs[k].y_px) - cy) for k in cl  # type: ignore[arg-type]
            )
            if max_d > cluster_rad:
                continue
            # Ensure we don't delete a fast flying ball merely crossing the same pixel twice:
            # require either >=3 disjoint appearances or at least one stationary sub-run (>=2 pts).
            if len(sub_runs) >= 3 or any(len(sr) >= 2 for sr in sub_runs):
                for k in cl:
                    demote.add(k)

    for k in demote:
        obs[k] = _strip(obs[k], "lost")

    # 2) Edge-exit relabelling
    i = 0
    while i < n:
        if obs[i].state == "observed":
            i += 1
            continue
        j = i
        while j < n and obs[j].state != "observed":
            j += 1
        prev = obs[i - 1] if i > 0 and obs[i - 1].state == "observed" else None
        near_edge = False
        if prev is not None:
            x, y = float(prev.x_px), float(prev.y_px)  # type: ignore[arg-type]
            mx = max(edge_margin_px, 0.09 * frame_w)
            my = max(edge_margin_px, 0.09 * frame_h)
            near_edge = x < mx or y < my or x > frame_w - mx or y > frame_h - my
        # Never trust a mid-frame "out_of_frame" guess
        for k in range(i, j):
            if obs[k].state == "out_of_frame":
                obs[k] = _strip(obs[k], "occluded")
        exit_from = i if near_edge else None
        if exit_from is None and prev is not None and i >= 2 and obs[i - 2].state == "observed":
            pp = obs[i - 2]
            vx = float(prev.x_px) - float(pp.x_px)  # type: ignore[arg-type]
            vy = float(prev.y_px) - float(pp.y_px)  # type: ignore[arg-type]
            if math.hypot(vx, vy) >= max(2.0, 6.0 * s_h):
                x, y = float(prev.x_px), float(prev.y_px)  # type: ignore[arg-type]
                for k in range(i, min(j, i + extrap_steps)):
                    x += vx
                    y += vy
                    if x < 0 or y < 0 or x >= frame_w or y >= frame_h:
                        exit_from = k
                        break
        if exit_from is not None:
            for k in range(exit_from, j):
                obs[k] = _strip(obs[k], "out_of_frame")
        i = j
    return obs

"""ITF singles court geometry, service boxes, calibration, and bounce calls.

Extends ``courtside.court`` without modifying it:
- Canonical ITF singles boundaries: ``x in [1.37, 9.60]``, ``y in [0.0, 23.77]``
- All 4 service boxes: ``far_deuce``, ``far_ad``, ``near_deuce``, ``near_ad``
- Net line: ``y = 11.885`` m
- ``CourtCalibration`` with reprojection & line-support confidence scores
- ``classify_bounce()`` returning ``MeasuredValue[BounceCall]`` with strict
  monocular uncertainty abstention when a landing is too close to a line
- ``project_player_position()`` separating player standing zone (1-5 / A-C)
  from ball landing position.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from ..court import (
    ALLEY_M,
    COURT_L,
    COURT_W,
    SINGLES_W,
    _MODEL_PTS,
    _SL,
    _detect_court_lines,
    _detect_court_quad,
    homography_from_corners,
)
from ..tenniserror_map import (
    tenniserror_court_zone,
    tenniserror_runway,
)
from ..tenniserror_schema import (
    CourtZone,
    MeasuredValue,
    Runway,
    RunwaySide,
    make_measured,
)

# Canonical court geometry constants (meters, camera behind near end looking far)
NET_Y_M: float = COURT_L / 2.0               # 11.885 m
SERVICE_LINE_FROM_BASELINE_M: float = _SL    # 5.485 m
FAR_SERVICE_LINE_Y_M: float = _SL            # 5.485 m
NEAR_SERVICE_LINE_Y_M: float = COURT_L - _SL # 18.285 m
SINGLES_X_MIN_M: float = ALLEY_M             # 1.37 m
SINGLES_X_MAX_M: float = COURT_W - ALLEY_M   # 9.60 m
CENTER_X_M: float = COURT_W / 2.0            # 5.485 m

SINGLES_BOUNDS: tuple[float, float, float, float] = (
    SINGLES_X_MIN_M,
    0.0,
    SINGLES_X_MAX_M,
    COURT_L,
)

# Service boxes as (x_min, y_min, x_max, y_max) from each player's own perspective.
# Camera is behind the near baseline (y = 23.77) facing the far baseline (y = 0).
SERVICE_BOXES: dict[str, tuple[float, float, float, float]] = {
    "far_deuce": (SINGLES_X_MIN_M, FAR_SERVICE_LINE_Y_M, CENTER_X_M, NET_Y_M),
    "far_ad": (CENTER_X_M, FAR_SERVICE_LINE_Y_M, SINGLES_X_MAX_M, NET_Y_M),
    "near_deuce": (CENTER_X_M, NET_Y_M, SINGLES_X_MAX_M, NEAR_SERVICE_LINE_Y_M),
    "near_ad": (SINGLES_X_MIN_M, NET_Y_M, CENTER_X_M, NEAR_SERVICE_LINE_Y_M),
}

BounceCall = Literal["in", "out_long", "out_wide", "net"]
TargetHalf = Literal["far", "near"]
ServiceBoxName = Literal["far_deuce", "far_ad", "near_deuce", "near_ad"]


@dataclass
class CourtCalibration:
    """Verified image-to-court homography with quality & uncertainty estimates."""

    H: np.ndarray
    H_inv: np.ndarray
    reprojection_score: float
    line_support_score: float
    method: str  # "manual_corners" | "quad_detector" | "line_model"
    uncertainty_m: float = 0.15
    frame_size: tuple[int, int] | None = None  # (width, height)

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "reprojection_score": round(float(self.reprojection_score), 4),
            "line_support_score": round(float(self.line_support_score), 4),
            "uncertainty_m": round(float(self.uncertainty_m), 4),
            "frame_size": list(self.frame_size) if self.frame_size else None,
            "H": np.asarray(self.H, dtype=np.float64).tolist(),
        }


def _white_ridge_support(img_bgr: np.ndarray) -> np.ndarray:
    """Compute dilated white-line ridge mask matching courtside.court."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.int16)
    d = max(3, w // 220)
    sh = np.roll
    diff_h = np.minimum(gray - sh(gray, d, axis=1), gray - sh(gray, -d, axis=1))
    diff_v = np.minimum(gray - sh(gray, d, axis=0), gray - sh(gray, -d, axis=0))
    ridge = (((diff_h > 18) | (diff_v > 18)) & (gray > 110)).astype(np.uint8)
    ridge[:d, :] = 0
    ridge[-d:, :] = 0
    ridge[:, :d] = 0
    ridge[:, -d:] = 0
    mask = ridge * 255
    return cv2.dilate(mask, np.ones((7, 7), np.uint8))


def compute_line_support_score(img_bgr: np.ndarray, H_inv: np.ndarray) -> float:
    """Fraction of projected canonical court-model samples landing on white lines."""
    if img_bgr is None or img_bgr.size == 0:
        return 0.0
    h, w = img_bgr.shape[:2]
    support = _white_ridge_support(img_bgr)
    proj = cv2.perspectiveTransform(
        _MODEL_PTS.reshape(-1, 1, 2).astype(np.float64),
        np.asarray(H_inv, dtype=np.float64),
    ).reshape(-1, 2)
    inside = (
        (proj[:, 0] >= 0)
        & (proj[:, 0] < w)
        & (proj[:, 1] >= 0)
        & (proj[:, 1] < h)
    )
    inside_frac = float(inside.mean())
    if inside_frac < 0.25:
        return 0.0
    pi = proj[inside].astype(int)
    hit = support[pi[:, 1], pi[:, 0]] > 0
    return float(hit.mean()) * inside_frac


def _reprojection_score(H: np.ndarray, H_inv: np.ndarray, corners_px: Sequence[tuple[float, float]] | None = None) -> float:
    """Check round-trip geometric consistency in [0, 1]."""
    try:
        prod = np.asarray(H, dtype=np.float64) @ np.asarray(H_inv, dtype=np.float64)
        prod /= prod[2, 2] if abs(prod[2, 2]) > 1e-12 else 1.0
        err = float(np.linalg.norm(prod - np.eye(3)))
    except np.linalg.LinAlgError:
        return 0.0
    base_score = float(np.clip(1.0 - min(1.0, err * 100.0), 0.0, 1.0))

    if corners_px is not None and len(corners_px) == 4:
        dst_m = np.array(
            [[0.0, 0.0], [COURT_W, 0.0], [COURT_W, COURT_L], [0.0, COURT_L]],
            dtype=np.float64,
        )
        proj_m = cv2.perspectiveTransform(
            np.asarray(corners_px, dtype=np.float64).reshape(-1, 1, 2),
            np.asarray(H, dtype=np.float64),
        ).reshape(-1, 2)
        mean_err_m = float(np.mean(np.linalg.norm(proj_m - dst_m, axis=1)))
        corner_score = float(np.clip(1.0 - mean_err_m / 0.5, 0.0, 1.0))
        return float(min(base_score, corner_score))
    return base_score


def _uncertainty_from_scores(line_support: float, method: str) -> float:
    """Conservative monocular line-call uncertainty margin in meters."""
    if method == "manual_corners":
        return 0.12 if line_support >= 0.45 else 0.18
    if line_support >= 0.65:
        return 0.14
    if line_support >= 0.45:
        return 0.22
    return 0.35


def detect_court_calibration(
    frame_bgr: np.ndarray | None,
    manual_corners: Sequence[tuple[float, float]] | None = None,
    *,
    min_line_support: float = 0.30,
) -> CourtCalibration | None:
    """Detect or build a ``CourtCalibration`` reusing ``courtside.court``.

    ``manual_corners`` (optional): 4 doubles-court corners in frame pixels
    ordered ``[far_left, far_right, near_right, near_left]``.
    """
    frame_size: tuple[int, int] | None = None
    if frame_bgr is not None and frame_bgr.size > 0:
        fh, fw = frame_bgr.shape[:2]
        frame_size = (fw, fh)

    if manual_corners is not None:
        if len(manual_corners) != 4:
            raise ValueError(f"manual_corners requires exactly 4 points, got {len(manual_corners)}")
        H = homography_from_corners(list(manual_corners)).astype(np.float64)
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None
        reproj = _reprojection_score(H, H_inv, corners_px=manual_corners)
        support = compute_line_support_score(frame_bgr, H_inv) if frame_bgr is not None else 0.0
        return CourtCalibration(
            H=H,
            H_inv=H_inv,
            reprojection_score=reproj,
            line_support_score=support,
            method="manual_corners",
            uncertainty_m=_uncertainty_from_scores(support, "manual_corners"),
            frame_size=frame_size,
        )

    if frame_bgr is None or frame_bgr.size == 0:
        return None

    scale = 1.0
    work = frame_bgr
    if max(frame_bgr.shape[:2]) > 1600:
        scale = 1600.0 / max(frame_bgr.shape[:2])
        work = cv2.resize(
            frame_bgr,
            (int(frame_bgr.shape[1] * scale), int(frame_bgr.shape[0] * scale)),
            interpolation=cv2.INTER_AREA,
        )

    method = "quad_detector"
    H = _detect_court_quad(work)
    if H is None:
        method = "line_model"
        H = _detect_court_lines(work)
    if H is None:
        return None

    H = np.asarray(H, dtype=np.float64)
    if scale != 1.0:
        H = H @ np.diag([scale, scale, 1.0])
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None

    reproj = _reprojection_score(H, H_inv)
    support = compute_line_support_score(frame_bgr, H_inv)
    if support < min_line_support:
        return None

    return CourtCalibration(
        H=H,
        H_inv=H_inv,
        reprojection_score=reproj,
        line_support_score=support,
        method=method,
        uncertainty_m=_uncertainty_from_scores(support, method),
        frame_size=frame_size,
    )


def verify_calibration_drift(
    frames: Sequence[np.ndarray],
    cal: CourtCalibration,
    *,
    min_support_score: float = 0.30,
    max_allowed_drift: float = 0.25,
) -> dict[str, Any]:
    """Check court line support at start, middle, and end frames of a clip."""
    if not frames:
        return {
            "ok": False,
            "reason": "no_frames",
            "start_score": 0.0,
            "mid_score": 0.0,
            "end_score": 0.0,
            "min_score": 0.0,
            "max_drift": 0.0,
            "method": cal.method,
        }
    idxs = (0, len(frames) // 2, len(frames) - 1)
    scores = [compute_line_support_score(frames[i], cal.H_inv) for i in idxs]
    min_s = float(min(scores))
    drift = float(max(scores) - min_s)
    ok = min_s >= min_support_score and drift <= max_allowed_drift
    reason = "ok"
    if min_s < min_support_score:
        reason = "low_line_support"
    elif drift > max_allowed_drift:
        reason = "camera_drift_detected"
    return {
        "ok": ok,
        "reason": reason,
        "start_score": round(scores[0], 4),
        "mid_score": round(scores[1], 4),
        "end_score": round(scores[2], 4),
        "min_score": round(min_s, 4),
        "max_drift": round(drift, 4),
        "method": cal.method,
    }


def image_to_court_m(
    cal: CourtCalibration, xy_px: tuple[float, float], *, margin_m: float = 5.0
) -> tuple[float, float] | None:
    """Project an image pixel ``(x, y)`` into court meters ``(x_m, y_m)``."""
    pt = cv2.perspectiveTransform(
        np.array([[xy_px]], dtype=np.float64),
        np.asarray(cal.H, dtype=np.float64),
    )[0, 0]
    xm, ym = float(pt[0]), float(pt[1])
    if not (np.isfinite(xm) and np.isfinite(ym)):
        return None
    if -margin_m <= xm <= COURT_W + margin_m and -margin_m <= ym <= COURT_L + margin_m:
        return xm, ym
    return None


def _resolve_target_rect(
    target_half: TargetHalf,
    target_box: str | None,
) -> tuple[float, float, float, float, bool]:
    """Return ``(x_min, y_min, x_max, y_max, is_service_box)``."""
    if target_box is not None:
        key = target_box.strip().lower()
        if key in SERVICE_BOXES:
            x0, y0, x1, y1 = SERVICE_BOXES[key]
            return x0, y0, x1, y1, True
        if key in ("deuce", "ad"):
            full_key = f"{target_half}_{key}"
            x0, y0, x1, y1 = SERVICE_BOXES[full_key]
            return x0, y0, x1, y1, True
        raise ValueError(f"Unknown target_box: {target_box!r}")

    if target_half == "far":
        return SINGLES_X_MIN_M, 0.0, SINGLES_X_MAX_M, NET_Y_M, False
    return SINGLES_X_MIN_M, NET_Y_M, SINGLES_X_MAX_M, COURT_L, False


def classify_bounce(
    x_m: float | None,
    y_m: float | None,
    target_half: TargetHalf,
    cal: CourtCalibration | None,
    *,
    target_box: str | None = None,
    uncertainty_m: float | None = None,
    is_net_contact: bool = False,
    evidence_frame_idx: int | None = None,
    min_reprojection_score: float = 0.70,
) -> MeasuredValue[BounceCall]:
    """Classify a ball bounce or net contact against singles / service box bounds.

    Returns ``value=None, uncertain=True, reason="too_close_to_line_for_monocular_cv"``
    whenever distance to the relevant line is smaller than the uncertainty margin.
    """
    if is_net_contact:
        return make_measured(
            "net",
            source="gpu_cv",
            confidence=0.85 if cal is None else min(0.92, 0.55 + 0.35 * cal.reprojection_score),
            reason="net_contact_detected",
            evidence_frame_idx=evidence_frame_idx,
        )

    if x_m is None or y_m is None:
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.0,
            source="gpu_cv",
            reason="missing_bounce_coordinates",
            evidence_frame_idx=evidence_frame_idx,
        )

    if cal is None or cal.reprojection_score < min_reprojection_score:
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.0 if cal is None else round(float(cal.reprojection_score * 0.5), 3),
            source="gpu_cv",
            reason="homography_low_score",
            evidence_frame_idx=evidence_frame_idx,
        )

    margin = float(uncertainty_m if uncertainty_m is not None else cal.uncertainty_m)
    x_min, y_min, x_max, y_max, is_service = _resolve_target_rect(target_half, target_box)

    # Signed distances inside target boundary (> 0 inside, < 0 outside)
    d_left = x_m - x_min
    d_right = x_max - x_m
    d_wide = min(d_left, d_right)

    if is_service:
        d_long = min(y_m - y_min, y_max - y_m)
    elif target_half == "far":
        # Long past far baseline (y < 0). Net side checked separately.
        d_long = y_m - y_min
    else:
        # Long past near baseline (y > 23.77).
        d_long = y_max - y_m

    min_abs_dist = min(abs(d_wide), abs(d_long))
    if min_abs_dist < margin:
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=round(float(np.clip(min_abs_dist / max(margin, 1e-6) * 0.5, 0.0, 0.49)), 3),
            source="gpu_cv",
            reason="too_close_to_line_for_monocular_cv",
            evidence_frame_idx=evidence_frame_idx,
        )

    if d_wide >= 0.0 and d_long >= 0.0:
        call: BounceCall = "in"
    elif d_wide < 0.0 and d_long < 0.0:
        call = "out_wide" if abs(d_wide) >= abs(d_long) else "out_long"
    elif d_wide < 0.0:
        call = "out_wide"
    else:
        call = "out_long"

    clearance = min_abs_dist - margin
    conf = float(np.clip(0.65 + 0.30 * min(1.0, clearance / max(margin, 0.15)), 0.65, 0.95))
    return make_measured(
        call,
        source="gpu_cv",
        confidence=conf,
        min_confidence=0.5,
        reason=f"line_clearance_{min_abs_dist:.2f}m",
        evidence_frame_idx=evidence_frame_idx,
    )


def project_player_position(
    ankle_px: tuple[float, float] | None,
    cal: CourtCalibration | None,
    *,
    lateral_displacement_m: float | None = None,
    min_reprojection_score: float = 0.70,
    min_line_support: float = 0.30,
) -> dict[str, Any]:
    """Project player ankle midpoint to court meters & TennisError zone/runway.

    Strictly separate from ball landing classification!
    """
    if ankle_px is None or cal is None:
        return {
            "x_m": None,
            "y_m": None,
            "half": None,
            "court_zone": None,
            "runway": None,
            "runway_side": None,
            "uncertain": True,
            "reason": "missing_ankle_or_calibration",
            "confidence": 0.0,
        }

    if cal.reprojection_score < min_reprojection_score or (
        cal.method != "manual_corners" and cal.line_support_score < min_line_support
    ):
        return {
            "x_m": None,
            "y_m": None,
            "half": None,
            "court_zone": None,
            "runway": None,
            "runway_side": None,
            "uncertain": True,
            "reason": "homography_low_score",
            "confidence": 0.0,
        }

    xy_m = image_to_court_m(cal, ankle_px)
    if xy_m is None:
        return {
            "x_m": None,
            "y_m": None,
            "half": None,
            "court_zone": None,
            "runway": None,
            "runway_side": None,
            "uncertain": True,
            "reason": "projected_out_of_court_bounds",
            "confidence": 0.0,
        }

    xm, ym = xy_m
    near = ym > NET_Y_M
    dist_from_net = abs(ym - NET_Y_M)
    depth_behind_baseline = (ym - COURT_L) if near else (0.0 - ym)
    # Mirror x for far-side player so left/right match player's perspective
    x_persp = xm if near else (COURT_W - xm)

    cz: CourtZone = tenniserror_court_zone(dist_from_net, depth_behind_baseline)
    rw: Runway
    rside: RunwaySide
    rw, rside = tenniserror_runway(x_persp, lateral_displacement_m=lateral_displacement_m)
    conf = float(np.clip(0.60 * cal.reprojection_score + 0.40 * max(0.5, cal.line_support_score), 0.5, 0.96))
    return {
        "x_m": round(xm, 3),
        "y_m": round(ym, 3),
        "half": "near" if near else "far",
        "court_zone": cz,
        "runway": rw,
        "runway_side": rside,
        "uncertain": False,
        "reason": "homography_projected",
        "confidence": round(conf, 4),
    }

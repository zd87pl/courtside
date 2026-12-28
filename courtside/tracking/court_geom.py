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


def _project_homogeneous(
    mat: np.ndarray, xy: tuple[float, float]
) -> tuple[float, float, float] | None:
    """Project a single 2D point via 3x3 matrix returning ``(x, y, w)``."""
    M = np.asarray(mat, dtype=np.float64)
    if M.shape != (3, 3) or not np.all(np.isfinite(M)):
        return None
    with np.errstate(all="ignore"):
        vec = M @ np.array([float(xy[0]), float(xy[1]), 1.0], dtype=np.float64)
        if not np.all(np.isfinite(vec)):
            return None
        w = float(vec[2])
        if abs(w) <= 1e-9:
            return None
        x, y = float(vec[0] / w), float(vec[1] / w)
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return x, y, w


def _is_valid_homography_matrices(
    H: np.ndarray,
    H_inv: np.ndarray,
    *,
    frame_size: tuple[int, int] | None = None,
) -> bool:
    """Validate homography convexity, winding, finiteness, and scale sanity."""
    Hm = np.asarray(H, dtype=np.float64)
    Hi = np.asarray(H_inv, dtype=np.float64)
    if Hm.shape != (3, 3) or Hi.shape != (3, 3):
        return False
    if not (np.all(np.isfinite(Hm)) and np.all(np.isfinite(Hi))):
        return False

    scale_h = float(np.max(np.abs(Hm)))
    scale_hi = float(np.max(np.abs(Hi)))
    if not (np.isfinite(scale_h) and np.isfinite(scale_hi)) or scale_h <= 0.0 or scale_hi <= 0.0:
        return False

    try:
        with np.errstate(all="ignore"):
            # Normalize by max entry so projective scale never triggers det overflow/underflow.
            det_h = float(np.linalg.det(Hm / scale_h))
            det_hi = float(np.linalg.det(Hi / scale_hi))
    except np.linalg.LinAlgError:
        return False
    if not (np.isfinite(det_h) and np.isfinite(det_hi)):
        return False
    if abs(det_h) <= 1e-15 or abs(det_hi) <= 1e-15:
        return False

    corners_m = (
        (0.0, 0.0),
        (COURT_W, 0.0),
        (COURT_W, COURT_L),
        (0.0, COURT_L),
    )
    proj: list[tuple[float, float]] = []
    ws: list[float] = []
    for cm in corners_m:
        res = _project_homogeneous(Hi, cm)
        if res is None:
            return False
        proj.append((res[0], res[1]))
        ws.append(res[2])

    # All corners must lie on the same side of the camera plane (no horizon flip).
    if not (all(w > 0.0 for w in ws) or all(w < 0.0 for w in ws)):
        return False

    pts = np.asarray(proj, dtype=np.float64)
    if not np.all(np.isfinite(pts)):
        return False

    # Positive signed area in image coords (+x right, +y down) matches clockwise
    # [far_left, far_right, near_right, near_left] ordering.
    xs = pts[:, 0]
    ys = pts[:, 1]
    signed_area = 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
    if not np.isfinite(signed_area) or signed_area <= 10.0:
        return False

    # Strict convexity + consistent positive winding across all 4 vertices.
    edges = np.roll(pts, -1, axis=0) - pts
    edge_lens = np.linalg.norm(edges, axis=1)
    if float(np.min(edge_lens)) <= 1e-3:
        return False
    crosses = [
        float(edges[i, 0] * edges[(i + 1) % 4, 1] - edges[i, 1] * edges[(i + 1) % 4, 0])
        for i in range(4)
    ]
    if any(c <= 1e-3 for c in crosses):
        return False

    # Edge-ratio and bounding-box aspect sanity (catches sliver / vanished quads).
    min_edge = float(np.min(edge_lens))
    max_edge = float(np.max(edge_lens))
    if min_edge / max(max_edge, 1e-6) < 0.05:
        return False
    top_len, right_len, bot_len, left_len = (float(x) for x in edge_lens)
    if max(top_len, bot_len) / max(min(top_len, bot_len), 1e-6) > 12.0:
        return False
    if max(left_len, right_len) / max(min(left_len, right_len), 1e-6) > 12.0:
        return False

    bw = float(xs.max() - xs.min())
    bh = float(ys.max() - ys.min())
    if min(bw, bh) <= 1.0 or max(bw, bh) / max(min(bw, bh), 1e-6) > 15.0:
        return False

    if frame_size is not None and len(frame_size) == 2:
        fw, fh = float(frame_size[0]), float(frame_size[1])
        if fw > 0.0 and fh > 0.0:
            frame_area = fw * fh
            if signed_area < 0.015 * frame_area or signed_area > 15.0 * frame_area:
                return False
            if min_edge < 0.01 * min(fw, fh):
                return False
            if (
                float(xs.min()) < -5.0 * fw
                or float(xs.max()) > 6.0 * fw
                or float(ys.min()) < -5.0 * fh
                or float(ys.max()) > 6.0 * fh
            ):
                return False

    return True


def is_valid_homography_geometry(cal: CourtCalibration) -> bool:
    """Return True if ``cal`` projects the doubles court cleanly without degeneracy."""
    if cal is None:
        return False
    return _is_valid_homography_matrices(
        cal.H, cal.H_inv, frame_size=cal.frame_size
    )


def _reprojection_score(
    H: np.ndarray,
    H_inv: np.ndarray,
    corners_px: Sequence[tuple[float, float]] | None = None,
    *,
    frame_size: tuple[int, int] | None = None,
) -> float:
    """Check round-trip and geometric consistency in [0, 1]."""
    if not _is_valid_homography_matrices(H, H_inv, frame_size=frame_size):
        return 0.0
    try:
        Hm = np.asarray(H, dtype=np.float64)
        Hi = np.asarray(H_inv, dtype=np.float64)
        scale_h = float(np.max(np.abs(Hm)))
        scale_hi = float(np.max(np.abs(Hi)))
        if scale_h <= 0.0 or scale_hi <= 0.0:
            return 0.0
        with np.errstate(all="ignore"):
            prod = (Hm / scale_h) @ (Hi / scale_hi)
            if not np.all(np.isfinite(prod)):
                return 0.0
            denom = prod[2, 2]
            if not np.isfinite(denom) or abs(denom) <= 1e-12:
                return 0.0
            prod = prod / denom
            err = float(np.linalg.norm(prod - np.eye(3)))
        if not np.isfinite(err):
            return 0.0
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
        reproj = _reprojection_score(
            H, H_inv, corners_px=manual_corners, frame_size=frame_size
        )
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

    if not _is_valid_homography_matrices(H, H_inv, frame_size=frame_size):
        return None

    reproj = _reprojection_score(H, H_inv, frame_size=frame_size)
    if reproj <= 0.0:
        return None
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


def _estimate_shift_px(
    ref_gray: np.ndarray, cur_gray: np.ndarray, hann: np.ndarray, scale: float
) -> float | None:
    """Estimate global translation magnitude in original frame pixels."""
    if ref_gray.shape != cur_gray.shape:
        return None
    if float(np.std(ref_gray)) < 1e-3 or float(np.std(cur_gray)) < 1e-3:
        return None
    try:
        (dx, dy), _resp = cv2.phaseCorrelate(ref_gray, cur_gray, hann)
    except cv2.error:
        return None
    if not (np.isfinite(dx) and np.isfinite(dy)):
        return None
    return float(np.hypot(dx, dy) / max(scale, 1e-6))


def verify_calibration_drift(
    frames: Sequence[np.ndarray],
    cal: CourtCalibration,
    *,
    min_support_score: float = 0.30,
    max_allowed_drift: float = 0.25,
    sample_step_s: float = 0.5,
    fps: float = 30.0,
) -> dict[str, Any]:
    """Check court line support and global pixel shift across sampled clip frames."""
    if not frames:
        return {
            "ok": False,
            "reason": "no_frames",
            "start_score": 0.0,
            "mid_score": 0.0,
            "end_score": 0.0,
            "min_score": 0.0,
            "max_drift": 0.0,
            "scores": [],
            "sampled_indices": [],
            "median_shift_px": None,
            "method": cal.method,
        }

    n = len(frames)
    mid_idx = n // 2
    end_idx = n - 1
    step = max(1, int(round(max(float(sample_step_s), 1e-3) * max(float(fps), 1.0))))
    cand = sorted(set(range(0, n, step)) | {0, mid_idx, end_idx})

    max_samples = 12
    if len(cand) > max_samples:
        pick = {
            cand[int(round(pos))]
            for pos in np.linspace(0, len(cand) - 1, max_samples)
        }
        pick.update({0, mid_idx, end_idx})
        while len(pick) > max_samples:
            removable = sorted(i for i in pick if i not in (0, mid_idx, end_idx))
            if not removable:
                break
            # Drop the interior index closest to a neighbor to keep coverage even.
            best_drop = min(
                removable,
                key=lambda idx: min(abs(idx - other) for other in pick if other != idx),
            )
            pick.remove(best_drop)
        sampled_indices = sorted(pick)
    else:
        sampled_indices = cand

    scores_raw = [compute_line_support_score(frames[i], cal.H_inv) for i in sampled_indices]
    score_by_idx = dict(zip(sampled_indices, scores_raw))
    min_s = float(min(scores_raw))
    drift = float(max(scores_raw) - min_s)
    ok = min_s >= min_support_score and drift <= max_allowed_drift
    reason = "ok"
    if min_s < min_support_score:
        reason = "low_line_support"
    elif drift > max_allowed_drift:
        reason = "camera_drift_detected"

    median_shift_px: float | None = None
    ref_frame = frames[0]
    if ref_frame is not None and ref_frame.size > 0 and len(sampled_indices) > 1:
        ref_h, ref_w = ref_frame.shape[:2]
        shift_scale = min(1.0, 640.0 / max(ref_h, ref_w, 1))
        sw = max(8, int(round(ref_w * shift_scale)))
        sh = max(8, int(round(ref_h * shift_scale)))
        if ref_frame.ndim == 3:
            ref_gray = cv2.cvtColor(ref_frame, cv2.COLOR_BGR2GRAY)
        else:
            ref_gray = ref_frame
        if shift_scale < 1.0:
            ref_gray = cv2.resize(ref_gray, (sw, sh), interpolation=cv2.INTER_AREA)
        ref_gray_f = ref_gray.astype(np.float32)
        hann = cv2.createHanningWindow((ref_gray_f.shape[1], ref_gray_f.shape[0]), cv2.CV_32F)
        shifts: list[float] = []
        for idx in sampled_indices[1:]:
            fr = frames[idx]
            if fr is None or fr.size == 0 or fr.shape[:2] != (ref_h, ref_w):
                continue
            cur_gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY) if fr.ndim == 3 else fr
            if shift_scale < 1.0:
                cur_gray = cv2.resize(cur_gray, (sw, sh), interpolation=cv2.INTER_AREA)
            val = _estimate_shift_px(ref_gray_f, cur_gray.astype(np.float32), hann, shift_scale)
            if val is not None:
                shifts.append(val)
        if shifts:
            median_shift_px = round(float(np.median(shifts)), 3)

    return {
        "ok": ok,
        "reason": reason,
        "start_score": round(score_by_idx[0], 4),
        "mid_score": round(score_by_idx[mid_idx], 4),
        "end_score": round(score_by_idx[end_idx], 4),
        "min_score": round(min_s, 4),
        "max_drift": round(drift, 4),
        "scores": [round(float(s), 4) for s in scores_raw],
        "sampled_indices": sampled_indices,
        "median_shift_px": median_shift_px,
        "method": cal.method,
    }


def uncertainty_at_point(
    cal: CourtCalibration | None,
    x_m: float,
    y_m: float,
    *,
    sigma_px: float = 2.5,
    low_fps: bool = False,
) -> tuple[float, float]:
    """Estimate anisotropic monocular ``(sigma_x_m, sigma_y_m)`` at ``(x_m, y_m)``."""
    scale_fps = 1.35 if low_fps else 1.0
    if (
        cal is None
        or not (np.isfinite(x_m) and np.isfinite(y_m))
        or not is_valid_homography_geometry(cal)
    ):
        return (0.25 * scale_fps, 0.25 * scale_fps)

    floor_m = max(0.0, float(cal.uncertainty_m))
    center = _project_homogeneous(cal.H_inv, (float(x_m), float(y_m)))
    if center is None:
        base = max(0.25, floor_m)
        return (base * scale_fps, base * scale_fps)

    u, v, _w = center
    eps = 0.5
    p_xp = _project_homogeneous(cal.H, (u + eps, v))
    p_xm = _project_homogeneous(cal.H, (u - eps, v))
    p_yp = _project_homogeneous(cal.H, (u, v + eps))
    p_ym = _project_homogeneous(cal.H, (u, v - eps))
    if p_xp is None or p_xm is None or p_yp is None or p_ym is None:
        base = max(0.25, floor_m)
        return (base * scale_fps, base * scale_fps)

    ws = (p_xp[2], p_xm[2], p_yp[2], p_ym[2])
    if not (all(w > 0.0 for w in ws) or all(w < 0.0 for w in ws)):
        base = max(0.25, floor_m)
        return (base * scale_fps, base * scale_fps)

    dx_du = (p_xp[0] - p_xm[0]) / (2.0 * eps)
    dy_du = (p_xp[1] - p_xm[1]) / (2.0 * eps)
    dx_dv = (p_yp[0] - p_ym[0]) / (2.0 * eps)
    dy_dv = (p_yp[1] - p_ym[1]) / (2.0 * eps)

    sig_px = max(0.0, float(sigma_px))
    sigma_x = max(floor_m, float(np.hypot(dx_du, dx_dv) * sig_px))
    sigma_y = max(floor_m, float(np.hypot(dy_du, dy_dv) * sig_px))
    return (sigma_x * scale_fps, sigma_y * scale_fps)


def project_net_band_polygon(
    cal: CourtCalibration | None,
    *,
    height_pad_frac: float = 0.25,
    net_center_m: float = 0.914,
    net_post_m: float = 1.07,
) -> list[tuple[float, float]] | None:
    """Return an image-space polygon covering the net band above ``y = NET_Y_M``."""
    if cal is None or not is_valid_homography_geometry(cal):
        return None

    xs = [0.0, COURT_W * 0.25, CENTER_X_M, COURT_W * 0.75, COURT_W]
    base_pts: list[tuple[float, float]] = []
    for x in xs:
        res = _project_homogeneous(cal.H_inv, (x, NET_Y_M))
        if res is None:
            return None
        base_pts.append((res[0], res[1]))

    near_mid = _project_homogeneous(cal.H_inv, (CENTER_X_M, COURT_L))
    if near_mid is None:
        return None
    net_mid = base_pts[2]

    net_w_px = float(
        np.hypot(base_pts[-1][0] - base_pts[0][0], base_pts[-1][1] - base_pts[0][1])
    )
    near_to_net_px = float(
        np.hypot(near_mid[0] - net_mid[0], near_mid[1] - net_mid[1])
    )
    if net_w_px <= 1.0 or near_to_net_px <= 1.0:
        return None

    scale_px_per_m = net_w_px / COURT_W
    min_h_px = max(4.0, 0.08 * near_to_net_px)
    max_h_px = max(min_h_px, 0.35 * near_to_net_px)
    pad_frac = max(0.0, float(height_pad_frac))

    top_pts: list[tuple[float, float]] = []
    bot_pts: list[tuple[float, float]] = []
    for x, (bx, by) in zip(xs, base_pts):
        sag_frac = ((x - CENTER_X_M) / CENTER_X_M) ** 2
        net_h_m = float(net_center_m) + (float(net_post_m) - float(net_center_m)) * sag_frac
        h_net_px = float(np.clip(net_h_m * scale_px_per_m, min_h_px, max_h_px))
        pad_px = pad_frac * h_net_px
        top_pts.append((float(bx), float(by - h_net_px - pad_px)))
        bot_pts.append((float(bx), float(by + pad_px)))

    return top_pts + list(reversed(bot_pts))


def point_in_polygon(
    x_px: float,
    y_px: float,
    poly: Sequence[tuple[float, float]],
) -> bool:
    """Pure-Python ray-casting point-in-polygon check (no OpenCV dependency)."""
    n = len(poly)
    if n < 3 or not (np.isfinite(x_px) and np.isfinite(y_px)):
        return False

    x = float(x_px)
    y = float(y_px)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i][0]), float(poly[i][1])
        xj, yj = float(poly[j][0]), float(poly[j][1])
        if not (np.isfinite(xi) and np.isfinite(yi) and np.isfinite(xj) and np.isfinite(yj)):
            return False

        # Treat points lying on an edge as inside.
        dx = xj - xi
        dy = yj - yi
        cross = (x - xi) * dy - (y - yi) * dx
        if abs(cross) <= 1e-9:
            if min(xi, xj) - 1e-9 <= x <= max(xi, xj) + 1e-9 and min(yi, yj) - 1e-9 <= y <= max(yi, yj) + 1e-9:
                return True

        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-12 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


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


def compute_bounce_clearance(
    x_m: float,
    y_m: float,
    target_half: TargetHalf,
    *,
    target_box: str | None = None,
    line_half_w_m: float = 0.025,
    baseline_half_w_m: float = 0.05,
    ball_contact_pad_m: float = 0.015,
) -> dict[str, Any]:
    """Compute ITF line-width-adjusted bounce clearances for ``target_half``."""
    x_min, y_min, x_max, y_max, is_service = _resolve_target_rect(target_half, target_box)
    side_pad = max(0.0, float(line_half_w_m)) + max(0.0, float(ball_contact_pad_m))
    base_pad = max(0.0, float(baseline_half_w_m)) + max(0.0, float(ball_contact_pad_m))
    service_pad = side_pad

    x_lo = x_min - side_pad
    x_hi = x_max + side_pad
    d_wide_m = float(min(x_m - x_lo, x_hi - x_m))

    if is_service:
        y_lo = y_min - service_pad
        y_hi = y_max + service_pad
        d_long_m = float(min(y_m - y_lo, y_hi - y_m))
    elif target_half == "far":
        y_lo = y_min - base_pad
        y_hi = y_max
        d_long_m = float(y_m - y_lo)
    else:
        y_lo = y_min
        y_hi = y_max + base_pad
        d_long_m = float(y_hi - y_m)

    on_target_half = (y_m <= NET_Y_M) if target_half == "far" else (y_m >= NET_Y_M)
    if not on_target_half:
        overshoot = float(abs(y_m - NET_Y_M))
        signed_clearance_m = -overshoot
        abs_clearance_m = overshoot
        candidate_result = "wrong_half"
    else:
        signed_clearance_m = float(min(d_wide_m, d_long_m))
        abs_clearance_m = float(abs(signed_clearance_m))
        if d_wide_m >= 0.0 and d_long_m >= 0.0:
            candidate_result = "in"
        elif d_wide_m < 0.0 and d_long_m < 0.0:
            candidate_result = "wide" if abs(d_wide_m) >= abs(d_long_m) else "long"
        elif d_wide_m < 0.0:
            candidate_result = "wide"
        else:
            candidate_result = "long"

    return {
        "d_wide_m": d_wide_m,
        "d_long_m": d_long_m,
        "signed_clearance_m": signed_clearance_m,
        "abs_clearance_m": abs_clearance_m,
        "on_target_half": on_target_half,
        "candidate_result": candidate_result,
        "effective_bounds": (float(x_lo), float(y_lo), float(x_hi), float(y_hi)),
    }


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
    min_line_support: float = 0.30,
    drift_ok: bool | None = None,
    net_verified: bool | None = None,
    low_fps: bool = False,
    ball_radius_px: float | None = None,
    use_anisotropic_uncertainty: bool = True,
) -> MeasuredValue[BounceCall]:
    """Classify a ball bounce or net contact against singles / service box bounds.

    Returns ``value=None, uncertain=True, reason="too_close_to_line_for_monocular_cv"``
    whenever distance to the relevant line is smaller than the uncertainty margin.
    """
    if drift_ok is False:
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.0,
            source="gpu_cv",
            reason="camera_drift_detected",
            evidence_frame_idx=evidence_frame_idx,
        )

    if is_net_contact:
        if net_verified is False or (cal is None and net_verified is not True):
            return MeasuredValue(
                value=None,
                uncertain=True,
                confidence=0.0,
                source="gpu_cv",
                reason="net_contact_unverified_no_homography",
                evidence_frame_idx=evidence_frame_idx,
            )
        if net_verified is not True and cal is not None:
            if not is_valid_homography_geometry(cal):
                return MeasuredValue(
                    value=None,
                    uncertain=True,
                    confidence=0.0,
                    source="gpu_cv",
                    reason="net_contact_unverified_no_homography",
                    evidence_frame_idx=evidence_frame_idx,
                )
            if cal.reprojection_score < min_reprojection_score or (
                cal.method != "manual_corners" and cal.line_support_score < min_line_support
            ):
                return MeasuredValue(
                    value=None,
                    uncertain=True,
                    confidence=round(float(cal.reprojection_score * 0.5), 3),
                    source="gpu_cv",
                    reason="homography_low_score",
                    evidence_frame_idx=evidence_frame_idx,
                )
        return make_measured(
            "net",
            source="gpu_cv",
            confidence=0.85 if cal is None else min(0.92, 0.55 + 0.35 * cal.reprojection_score),
            reason="net_contact_detected",
            evidence_frame_idx=evidence_frame_idx,
        )

    if x_m is None or y_m is None or not (np.isfinite(x_m) and np.isfinite(y_m)):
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

    if not is_valid_homography_geometry(cal):
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.0,
            source="gpu_cv",
            reason="homography_invalid_geometry",
            evidence_frame_idx=evidence_frame_idx,
        )

    if cal.method != "manual_corners" and cal.line_support_score < min_line_support:
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=round(float(cal.line_support_score * 0.5), 3),
            source="gpu_cv",
            reason="homography_low_score",
            evidence_frame_idx=evidence_frame_idx,
        )

    x_use = float(x_m)
    y_use = float(y_m)
    if ball_radius_px is not None and np.isfinite(ball_radius_px) and float(ball_radius_px) > 0.0:
        r_px = float(np.clip(ball_radius_px, 0.0, 20.0))
        img_pt = _project_homogeneous(cal.H_inv, (x_use, y_use))
        if img_pt is not None:
            adj_pt = _project_homogeneous(cal.H, (img_pt[0], img_pt[1] + r_px))
            if adj_pt is not None:
                x_use, y_use = adj_pt[0], adj_pt[1]

    clr = compute_bounce_clearance(x_use, y_use, target_half, target_box=target_box)
    if not clr["on_target_half"]:
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.0,
            source="gpu_cv",
            reason="bounce_on_hitter_half",
            evidence_frame_idx=evidence_frame_idx,
        )

    if uncertainty_m is not None:
        base_margin = float(uncertainty_m) * (1.35 if low_fps else 1.0)
        margin_x = base_margin
        margin_y = base_margin
    elif use_anisotropic_uncertainty:
        margin_x, margin_y = uncertainty_at_point(cal, x_use, y_use, low_fps=low_fps)
    else:
        base_margin = float(cal.uncertainty_m) * (1.35 if low_fps else 1.0)
        margin_x = base_margin
        margin_y = base_margin

    d_wide = float(clr["d_wide_m"])
    d_long = float(clr["d_long_m"])
    min_abs_dist = min(abs(d_wide), abs(d_long))
    if abs(d_wide) < margin_x or abs(d_long) < margin_y:
        ratio = min(
            abs(d_wide) / max(margin_x, 1e-6),
            abs(d_long) / max(margin_y, 1e-6),
        )
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=round(float(np.clip(ratio * 0.5, 0.0, 0.49)), 3),
            source="gpu_cv",
            reason="too_close_to_line_for_monocular_cv",
            evidence_frame_idx=evidence_frame_idx,
        )

    cand = clr["candidate_result"]
    if cand == "in":
        call: BounceCall = "in"
    elif cand == "wide":
        call = "out_wide"
    else:
        call = "out_long"

    clearance = min(abs(d_wide) - margin_x, abs(d_long) - margin_y)
    ref_margin = max(min(margin_x, margin_y), 0.15)
    conf = float(np.clip(0.65 + 0.30 * min(1.0, clearance / ref_margin), 0.65, 0.95))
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

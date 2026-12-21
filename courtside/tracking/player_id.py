"""Persistent player identity tracking across end changes.

Matches tracked player vs opponent using two complementary signals:
  1. Upper-torso jersey color appearance descriptor (LAB + HSV) extracted
     from COCO-17 shoulder/hip keypoints (or upper-torso bbox fallback).
  2. Dominant striking wrist kinematics (handedness) compared against
     ``TrackedPlayerProfile.handedness``.

End-change invariant:
  NEVER assumes the tracked player stands on the ``"near"`` or ``"far"`` side.
  Side is derived dynamically per observation from court projection or bbox.

Honesty / conflict rule:
  If shirt color says Player A but handedness strongly disagrees — or if jersey
  color is ambiguous between players — emits an uncertain match
  (``player_id=None, uncertain=True``) rather than guessing.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from ..pose import CONF_MIN, L_HIP, L_SHO, L_WRI, R_HIP, R_SHO, R_WRI, torso_len

_NOSE = 0
_L_EYE = 1
_R_EYE = 2
_L_EAR = 3
_R_EAR = 4
_L_KNE = 13
_R_KNE = 14

Handedness = Literal["left", "right"]

# Canonical shirt color reference descriptors in OpenCV LAB space (L, a, b in 0..255)
# and HSV expectations (low/high saturation/value ranges).
_COLOR_PROFILES: dict[str, dict[str, Any]] = {
    "white": {"lab": np.array([225.0, 128.0, 128.0]), "sat_max": 55.0, "val_min": 165.0},
    "black": {"lab": np.array([30.0, 128.0, 128.0]), "sat_max": 85.0, "val_max": 75.0},
    "gray": {"lab": np.array([128.0, 128.0, 128.0]), "sat_max": 45.0, "val_min": 70.0, "val_max": 185.0},
    "grey": {"lab": np.array([128.0, 128.0, 128.0]), "sat_max": 45.0, "val_min": 70.0, "val_max": 185.0},
    "red": {"hsv_ranges": [((0, 90, 60), (12, 255, 255)), ((168, 90, 60), (180, 255, 255))]},
    "orange": {"hsv_ranges": [((10, 90, 70), (24, 255, 255))]},
    "yellow": {"hsv_ranges": [((22, 80, 80), (38, 255, 255))]},
    "green": {"hsv_ranges": [((38, 60, 50), (88, 255, 255))]},
    "blue": {"hsv_ranges": [((92, 70, 50), (132, 255, 255))]},
    "navy": {"hsv_ranges": [((98, 60, 20), (132, 255, 130))]},
    "purple": {"hsv_ranges": [((128, 55, 45), (160, 255, 255))]},
    "pink": {"hsv_ranges": [((148, 45, 90), (175, 255, 255))]},
}


@dataclass(frozen=True)
class ShirtDescriptor:
    """Compact LAB + HSV color descriptor of a player's clothing region."""

    lab_median: tuple[float, float, float]
    hsv_median: tuple[float, float, float]
    hsv_hist: np.ndarray  # normalized 2D (H x S) histogram
    pixel_count: int
    source: str  # "torso_polygon" | "shorts_polygon" | "head_region" | "bbox_fallback"


@dataclass(frozen=True)
class OutfitDescriptor:
    """Multi-part TEM clothing descriptor (shirt, shorts/skirt, headwear)."""

    shirt: ShirtDescriptor | None = None
    shorts: ShirtDescriptor | None = None
    headwear: ShirtDescriptor | None = None


@dataclass
class PersonDetection:
    """Per-frame detected person (with optional COCO-17 keypoints)."""

    frame_idx: int
    t_s: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float = 1.0
    kpts: np.ndarray | None = None  # (17, 3) float array
    track_id: int | None = None


@dataclass
class IdentityMatch:
    """Result of matching a spatial track against the tracked/opponent profiles."""

    track_id: int
    player_id: str | None  # None when uncertain / abstained
    role: Literal["tracked", "opponent", "uncertain"]
    confidence: float
    uncertain: bool
    reason: str
    color_score_tracked: float
    color_score_opponent: float
    observed_handedness: Handedness | None = None
    handedness_confidence: float = 0.0
    shirt_descriptor: ShirtDescriptor | None = None
    shorts_score_tracked: float | None = None
    headwear_score_tracked: float | None = None
    headwear_score_opponent: float | None = None


@dataclass
class PlayerTrackObservation:
    """Frame-level player observation with persistent identity badge info."""

    frame_idx: int
    t_s: float
    track_id: int
    bbox: tuple[float, float, float, float]
    kpts: np.ndarray | None
    player_id: str | None
    role: Literal["tracked", "opponent", "uncertain"]
    confidence: float
    uncertain: bool
    reason: str
    court_side: Literal["near", "far"] | None = None
    label: str = ""


def _profile_attr(profile: Any, name: str, default: Any = None) -> Any:
    if isinstance(profile, dict):
        return profile.get(name, default)
    return getattr(profile, name, default)


def _normalize_color_name(color: str | None) -> str:
    if not color:
        return ""
    c = str(color).strip().lower()
    for key in _COLOR_PROFILES:
        if key in c:
            return key
    return c


def _torso_mask(
    frame_shape: tuple[int, ...],
    bbox: tuple[float, float, float, float],
    kpts: np.ndarray | None = None,
) -> tuple[np.ndarray, str] | None:
    """Return binary torso mask + source label, using keypoints when confident."""
    fh, fw = frame_shape[:2]
    mask = np.zeros((fh, fw), dtype=np.uint8)

    if kpts is not None and kpts.shape[0] >= 13:
        pts_idx = (L_SHO, R_SHO, R_HIP, L_HIP)
        if all(float(kpts[i, 2]) >= CONF_MIN for i in pts_idx):
            poly = np.array(
                [[float(kpts[i, 0]), float(kpts[i, 1])] for i in pts_idx],
                dtype=np.float32,
            )
            # Shrink slightly inward to avoid arms, skin, and background edges.
            center = poly.mean(axis=0)
            shrunk = center + 0.72 * (poly - center)
            shrunk[:, 0] = np.clip(shrunk[:, 0], 0, fw - 1)
            shrunk[:, 1] = np.clip(shrunk[:, 1], 0, fh - 1)
            cv2.fillConvexPoly(mask, shrunk.astype(np.int32), 255)
            if int(np.count_nonzero(mask)) >= 20:
                return mask, "torso_polygon"

    # Fallback: central upper-torso rectangle of person bbox
    x1, y1, x2, y2 = bbox
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    if bw < 6.0 or bh < 10.0:
        return None
    tx1 = int(np.clip(x1 + 0.25 * bw, 0, fw - 1))
    tx2 = int(np.clip(x1 + 0.75 * bw, tx1 + 1, fw))
    ty1 = int(np.clip(y1 + 0.18 * bh, 0, fh - 1))
    ty2 = int(np.clip(y1 + 0.52 * bh, ty1 + 1, fh))
    if tx2 <= tx1 or ty2 <= ty1:
        return None
    mask[ty1:ty2, tx1:tx2] = 255
    if int(np.count_nonzero(mask)) < 16:
        return None
    return mask, "bbox_fallback"


def _descriptor_from_mask(
    frame_bgr: np.ndarray,
    mask: np.ndarray,
    source: str,
    *,
    min_pixels: int = 16,
) -> ShirtDescriptor | None:
    ys, xs = np.nonzero(mask)
    if len(xs) < min_pixels:
        return None

    lab_img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    hsv_img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    lab_px = lab_img[ys, xs].astype(np.float32)
    hsv_px = hsv_img[ys, xs].astype(np.float32)

    lab_med = tuple(float(v) for v in np.median(lab_px, axis=0))
    hsv_med = tuple(float(v) for v in np.median(hsv_px, axis=0))

    hist = cv2.calcHist([hsv_img], [0, 1], mask, [18, 8], [0, 180, 0, 256]).astype(np.float32)
    total = float(hist.sum())
    if total > 0:
        hist /= total

    return ShirtDescriptor(
        lab_median=lab_med,
        hsv_median=hsv_med,
        hsv_hist=hist,
        pixel_count=int(len(xs)),
        source=source,
    )


def extract_shirt_descriptor(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    kpts: np.ndarray | None = None,
) -> ShirtDescriptor | None:
    """Extract LAB/HSV shirt descriptor from upper torso region."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return None
    res = _torso_mask(frame_bgr.shape, bbox, kpts)
    if res is None:
        return None
    mask, source = res
    return _descriptor_from_mask(frame_bgr, mask, source, min_pixels=16)


def _shorts_mask(
    frame_shape: tuple[int, ...],
    bbox: tuple[float, float, float, float],
    kpts: np.ndarray | None = None,
) -> tuple[np.ndarray, str] | None:
    """Return binary lower-body (shorts/skirt) mask + source label."""
    fh, fw = frame_shape[:2]
    mask = np.zeros((fh, fw), dtype=np.uint8)

    if kpts is not None and kpts.shape[0] >= 15:
        pts_idx = (L_HIP, R_HIP, _R_KNE, _L_KNE)
        if all(float(kpts[i, 2]) >= CONF_MIN for i in pts_idx):
            poly = np.array(
                [[float(kpts[i, 0]), float(kpts[i, 1])] for i in pts_idx],
                dtype=np.float32,
            )
            center = poly.mean(axis=0)
            shrunk = center + 0.78 * (poly - center)
            shrunk[:, 0] = np.clip(shrunk[:, 0], 0, fw - 1)
            shrunk[:, 1] = np.clip(shrunk[:, 1], 0, fh - 1)
            cv2.fillConvexPoly(mask, shrunk.astype(np.int32), 255)
            if int(np.count_nonzero(mask)) >= 16:
                return mask, "shorts_polygon"

    x1, y1, x2, y2 = bbox
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    if bw < 6.0 or bh < 10.0:
        return None
    sx1 = int(np.clip(x1 + 0.22 * bw, 0, fw - 1))
    sx2 = int(np.clip(x1 + 0.78 * bw, sx1 + 1, fw))
    sy1 = int(np.clip(y1 + 0.52 * bh, 0, fh - 1))
    sy2 = int(np.clip(y1 + 0.78 * bh, sy1 + 1, fh))
    if sx2 <= sx1 or sy2 <= sy1:
        return None
    mask[sy1:sy2, sx1:sx2] = 255
    if int(np.count_nonzero(mask)) < 12:
        return None
    return mask, "bbox_fallback"


def extract_shorts_descriptor(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    kpts: np.ndarray | None = None,
) -> ShirtDescriptor | None:
    """Extract LAB/HSV shorts/skirt descriptor from lower-body region."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return None
    res = _shorts_mask(frame_bgr.shape, bbox, kpts)
    if res is None:
        return None
    mask, source = res
    return _descriptor_from_mask(frame_bgr, mask, source, min_pixels=12)


def _headwear_mask(
    frame_shape: tuple[int, ...],
    bbox: tuple[float, float, float, float],
    kpts: np.ndarray | None = None,
) -> tuple[np.ndarray, str] | None:
    """Return binary head/crown mask for hat colour vs 'no hat' matching."""
    fh, fw = frame_shape[:2]
    mask = np.zeros((fh, fw), dtype=np.uint8)

    x1, y1, x2, y2 = bbox
    bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
    if bw < 6.0 or bh < 10.0:
        return None

    hx1 = int(np.clip(x1 + 0.25 * bw, 0, fw - 1))
    hx2 = int(np.clip(x1 + 0.75 * bw, hx1 + 1, fw))
    hy1 = int(np.clip(y1, 0, fh - 1))
    hy2 = int(np.clip(y1 + 0.16 * bh, hy1 + 1, fh))

    if kpts is not None and kpts.shape[0] >= 5:
        head_pts = [kpts[i, :2] for i in (_NOSE, _L_EYE, _R_EYE, _L_EAR, _R_EAR) if float(kpts[i, 2]) >= CONF_MIN]
        if head_pts:
            mean_x = float(np.mean([p[0] for p in head_pts]))
            min_y = float(np.min([p[1] for p in head_pts]))
            half_w = max(4.0, 0.22 * bw)
            crown_h = max(4.0, 0.12 * bh)
            khx1 = int(np.clip(mean_x - half_w, 0, fw - 1))
            khx2 = int(np.clip(mean_x + half_w, khx1 + 1, fw))
            khy1 = int(np.clip(min_y - crown_h, 0, fh - 1))
            khy2 = int(np.clip(min_y + 0.02 * bh, khy1 + 1, fh))
            if khx2 > khx1 and khy2 > khy1:
                mask[khy1:khy2, khx1:khx2] = 255
                if int(np.count_nonzero(mask)) >= 8:
                    return mask, "head_region"

    if hx2 <= hx1 or hy2 <= hy1:
        return None
    mask[hy1:hy2, hx1:hx2] = 255
    if int(np.count_nonzero(mask)) < 8:
        return None
    return mask, "bbox_fallback"


def extract_headwear_descriptor(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    kpts: np.ndarray | None = None,
) -> ShirtDescriptor | None:
    """Extract LAB/HSV descriptor from head/crown region for headwear matching."""
    if frame_bgr is None or frame_bgr.size == 0 or frame_bgr.ndim != 3:
        return None
    res = _headwear_mask(frame_bgr.shape, bbox, kpts)
    if res is None:
        return None
    mask, source = res
    return _descriptor_from_mask(frame_bgr, mask, source, min_pixels=8)


def extract_outfit_descriptor(
    frame_bgr: np.ndarray,
    bbox: tuple[float, float, float, float],
    kpts: np.ndarray | None = None,
) -> OutfitDescriptor:
    """Extract full TEM multi-part outfit descriptor (shirt, shorts, headwear)."""
    return OutfitDescriptor(
        shirt=extract_shirt_descriptor(frame_bgr, bbox, kpts),
        shorts=extract_shorts_descriptor(frame_bgr, bbox, kpts),
        headwear=extract_headwear_descriptor(frame_bgr, bbox, kpts),
    )


def _score_headwear_against_choice(
    desc: ShirtDescriptor,
    choice: str | None,
) -> float:
    """Score a head-region descriptor against a TEM HeadwearChoice ('no hat' or colour)."""
    if not choice:
        return 0.5
    norm = " ".join(str(choice).strip().lower().split())
    if norm in ("no hat", "no_hat", "no-hat"):
        L, _a, _b = desc.lab_median
        H, S, V = desc.hsv_median
        if L >= 205.0 and S <= 45.0 and V >= 205.0:
            return 0.15
        if (6.0 <= H <= 26.0) and (S <= 135.0) and (40.0 <= V <= 205.0):
            return 0.84
        if S >= 85.0 and V >= 55.0:
            hat_likelihood = float(np.clip((S - 60.0) / 130.0, 0.45, 0.88))
            return float(np.clip(1.0 - hat_likelihood, 0.12, 0.55))
        return 0.80
    return _score_color_against_name(desc, norm)


def _score_color_against_name(
    desc: ShirtDescriptor,
    color_name: str | None,
    hsv_range: Sequence[Sequence[int]] | None = None,
) -> float:
    """Return similarity score in [0, 1] between shirt descriptor and target color."""
    if hsv_range and len(hsv_range) == 2:
        lo = np.asarray(hsv_range[0], dtype=np.float32)
        hi = np.asarray(hsv_range[1], dtype=np.float32)
        med = np.asarray(desc.hsv_median, dtype=np.float32)
        in_box = np.all((med >= lo) & (med <= hi))
        if in_box:
            return 0.92
        dist = float(np.linalg.norm(np.maximum(0.0, np.maximum(lo - med, med - hi))) / 180.0)
        return float(np.clip(0.85 - dist, 0.0, 0.85))

    key = _normalize_color_name(color_name)
    prof = _COLOR_PROFILES.get(key)
    if prof is None:
        return 0.5  # unknown color label -> neutral

    L, a, b = desc.lab_median
    H, S, V = desc.hsv_median

    if "lab" in prof:
        target = prof["lab"]
        l_diff = abs(L - float(target[0])) / 255.0
        ab_diff = float(np.hypot(a - float(target[1]), b - float(target[2]))) / 180.0
        score = 1.0 - (1.35 * l_diff + 0.85 * ab_diff)
        if "sat_max" in prof and S > prof["sat_max"]:
            score -= min(0.45, (S - prof["sat_max"]) / 160.0)
        if "val_min" in prof and V < prof["val_min"]:
            score -= min(0.55, (prof["val_min"] - V) / 140.0)
        if "val_max" in prof and V > prof["val_max"]:
            score -= min(0.55, (V - prof["val_max"]) / 140.0)
        return float(np.clip(score, 0.0, 1.0))

    # Chromatic colors via HSV ranges
    best = 0.0
    for lo_t, hi_t in prof["hsv_ranges"]:
        lo = np.asarray(lo_t, dtype=np.float32)
        hi = np.asarray(hi_t, dtype=np.float32)
        med = np.asarray([H, S, V], dtype=np.float32)
        if np.all((med >= lo) & (med <= hi)):
            return 0.92
        dh = min(abs(H - (lo[0] + hi[0]) * 0.5), 180.0 - abs(H - (lo[0] + hi[0]) * 0.5)) / 90.0
        ds = max(0.0, lo[1] - S, S - hi[1]) / 255.0
        dv = max(0.0, lo[2] - V, V - hi[2]) / 255.0
        sc = 0.88 - (0.9 * dh + 0.7 * ds + 0.6 * dv)
        best = max(best, float(np.clip(sc, 0.0, 0.88)))
    return best


def _score_against_prototype(desc: ShirtDescriptor, proto: ShirtDescriptor) -> float:
    """Similarity in [0, 1] between a descriptor and a rolling player prototype."""
    lab_d = float(np.linalg.norm(np.array(desc.lab_median) - np.array(proto.lab_median))) / 255.0
    lab_sim = float(np.clip(1.0 - 1.5 * lab_d, 0.0, 1.0))
    hist_sim = float(cv2.compareHist(desc.hsv_hist, proto.hsv_hist, cv2.HISTCMP_INTERSECT))
    return float(np.clip(0.65 * lab_sim + 0.35 * hist_sim, 0.0, 1.0))


def _blend_descriptors(descriptors: Sequence[ShirtDescriptor]) -> ShirtDescriptor | None:
    if not descriptors:
        return None
    lab = tuple(float(v) for v in np.median([d.lab_median for d in descriptors], axis=0))
    hsv = tuple(float(v) for v in np.median([d.hsv_median for d in descriptors], axis=0))
    hist = np.mean([d.hsv_hist for d in descriptors], axis=0).astype(np.float32)
    s = float(hist.sum())
    if s > 0:
        hist /= s
    return ShirtDescriptor(
        lab_median=lab,
        hsv_median=hsv,
        hsv_hist=hist,
        pixel_count=int(sum(d.pixel_count for d in descriptors)),
        source=descriptors[0].source,
    )


def estimate_handedness(
    detections: Sequence[PersonDetection],
    ball_observations: Sequence[Any] | None = None,
    *,
    min_peak_speed_torso: float = 0.12,
    min_dominance_ratio: float = 1.25,
) -> tuple[Handedness | None, float, int]:
    """Infer dominant striking wrist across a track from wrist kinematics.

    Returns ``(handedness, confidence, evidence_count)``.
    Returns ``(None, 0.0, 0)`` when kinematics are insufficient or ambiguous.
    """
    ordered = sorted(detections, key=lambda d: d.frame_idx)
    if len(ordered) < 2:
        return None, 0.0, 0

    ball_by_frame: dict[int, tuple[float, float]] = {}
    if ball_observations:
        for b in ball_observations:
            state = getattr(b, "state", None)
            bx = getattr(b, "x_px", None)
            by = getattr(b, "y_px", None)
            fidx = getattr(b, "frame_idx", None)
            if state == "observed" and bx is not None and by is not None and fidx is not None:
                ball_by_frame[int(fidx)] = (float(bx), float(by))

    left_votes = 0.0
    right_votes = 0.0
    evidence = 0

    for i in range(1, len(ordered)):
        a, b = ordered[i - 1], ordered[i]
        if a.kpts is None or b.kpts is None:
            continue
        if b.frame_idx - a.frame_idx > 3:
            continue
        t = torso_len(b.kpts) or torso_len(a.kpts)
        if not t:
            continue

        def _w_speed(wi: int) -> float | None:
            if a.kpts[wi, 2] < CONF_MIN or b.kpts[wi, 2] < CONF_MIN:
                return None
            return float(np.linalg.norm(b.kpts[wi, :2] - a.kpts[wi, :2])) / t

        ls = _w_speed(L_WRI)
        rs = _w_speed(R_WRI)
        if ls is None and rs is None:
            continue
        ls_v = ls or 0.0
        rs_v = rs or 0.0
        if max(ls_v, rs_v) < min_peak_speed_torso:
            continue

        weight = 1.0
        # Boost vote when an observed ball is right near the faster wrist
        if b.frame_idx in ball_by_frame:
            bx, by = ball_by_frame[b.frame_idx]
            dl = float(np.hypot(b.kpts[L_WRI, 0] - bx, b.kpts[L_WRI, 1] - by)) if ls is not None else 1e9
            dr = float(np.hypot(b.kpts[R_WRI, 0] - bx, b.kpts[R_WRI, 1] - by)) if rs is not None else 1e9
            if min(dl, dr) <= 2.2 * t:
                weight = 2.0
                if dl < 0.7 * dr:
                    left_votes += weight
                    evidence += 1
                    continue
                if dr < 0.7 * dl:
                    right_votes += weight
                    evidence += 1
                    continue

        if ls_v > rs_v * min_dominance_ratio:
            left_votes += weight
            evidence += 1
        elif rs_v > ls_v * min_dominance_ratio:
            right_votes += weight
            evidence += 1

    total = left_votes + right_votes
    if evidence == 0 or total <= 0.0:
        return None, 0.0, 0

    margin = abs(left_votes - right_votes) / total
    if margin < 0.25:
        return None, float(np.clip(margin, 0.0, 0.4)), evidence

    dom: Handedness = "left" if left_votes > right_votes else "right"
    count_factor = min(1.0, total / 3.0)
    conf = float(np.clip(0.45 + 0.40 * margin + 0.15 * count_factor, 0.0, 0.96))
    return dom, conf, evidence


def _infer_court_side(
    bbox: tuple[float, float, float, float],
    kpts: np.ndarray | None,
    frame_h: int | None = None,
    court_cal: Any | None = None,
) -> Literal["near", "far"] | None:
    """Dynamically determine which court end a player currently stands on."""
    if court_cal is not None:
        H = getattr(court_cal, "H", court_cal)
        if H is not None:
            px = (bbox[0] + bbox[2]) * 0.5
            py = bbox[3]
            if kpts is not None and kpts.shape[0] >= 17:
                pts = [kpts[i, :2] for i in (15, 16) if float(kpts[i, 2]) >= CONF_MIN]
                if pts:
                    m = np.mean(pts, axis=0)
                    px, py = float(m[0]), float(m[1])
            pt = cv2.perspectiveTransform(
                np.array([[[px, py]]], dtype=np.float32), np.asarray(H, dtype=np.float32)
            )[0, 0]
            ym = float(pt[1])
            if -5.0 <= ym <= 29.0:
                return "near" if ym > (23.77 / 2.0) else "far"
    if frame_h and frame_h > 0:
        return "near" if bbox[3] >= 0.55 * frame_h else "far"
    return None


def _short_label(player_id: str, shirt_color: str | None, handedness: Handedness | None) -> str:
    sc = (shirt_color or "?")[0].upper()
    hh = "LH" if handedness == "left" else ("RH" if handedness == "right" else "?")
    return f"{player_id} ({sc}/{hh})"


class IdentityMatcher:
    """Multi-part clothing + handedness persistent identity resolver across end changes.

    Matches tracked player vs opponent using TEM Singles Player Identification:
      - Tracked player: shirt + shorts (shorts/skirt) + headwear (colour or "no hat")
      - Opponent: opponent.shirt + opponent.headwear (colour or "no hat")
      - Handedness: conflict check against TrackedPlayerProfile.handedness

    Never assumes near/far court end. Marks ambiguous or conflicting outfits as
    uncertain=True (player_id=None) rather than guessing.
    """

    def __init__(
        self,
        profile: Any,
        *,
        min_color_score: float = 0.55,
        min_color_margin: float = 0.14,
        handedness_conflict_min_conf: float = 0.55,
        prototype_update_min_conf: float = 0.78,
        max_prototype_samples: int = 24,
    ) -> None:
        self.profile = profile
        self.tracked_id: str = str(_profile_attr(profile, "player_id", "tracked_player"))
        self.player_name: str | None = (
            _profile_attr(profile, "player_name", None)
            or _profile_attr(profile, "display_name", None)
        )
        self.tracked_color: str = str(
            _profile_attr(profile, "shirt_color", None)
            or _profile_attr(profile, "shirt", "")
        )
        self.tracked_shorts: str | None = (
            _profile_attr(profile, "shorts_color", None)
            or _profile_attr(profile, "shorts", None)
        )
        self.tracked_headwear: str | None = _profile_attr(profile, "headwear", None)
        self.tracked_hsv_range = _profile_attr(profile, "shirt_color_hsv_range", None)
        self.tracked_hand: Handedness | None = _profile_attr(profile, "handedness", None)

        opp_obj = _profile_attr(profile, "opponent", None)
        self.opponent_id: str = "opponent"
        self.opponent_name: str | None = (
            _profile_attr(profile, "opponent_name", None)
            or (_profile_attr(opp_obj, "name", None) if opp_obj is not None else None)
        )
        self.opponent_color: str | None = (
            _profile_attr(profile, "opponent_shirt_color", None)
            or _profile_attr(profile, "opponent_shirt", None)
            or (_profile_attr(opp_obj, "shirt", None) if opp_obj is not None else None)
        )
        self.opponent_headwear: str | None = (
            _profile_attr(profile, "opponent_headwear", None)
            or (_profile_attr(opp_obj, "headwear", None) if opp_obj is not None else None)
        )
        self.opponent_hand: Handedness | None = (
            _profile_attr(profile, "opponent_handedness", None)
            or (_profile_attr(opp_obj, "handedness", None) if opp_obj is not None else None)
        )

        self.min_color_score = float(min_color_score)
        self.min_color_margin = float(min_color_margin)
        self.handedness_conflict_min_conf = float(handedness_conflict_min_conf)
        self.prototype_update_min_conf = float(prototype_update_min_conf)
        self.max_prototype_samples = max(1, int(max_prototype_samples))

        # Rolling high-confidence appearance prototypes retained across changeovers
        self._tracked_samples: list[ShirtDescriptor] = []
        self._opponent_samples: list[ShirtDescriptor] = []
        self._tracked_shorts_samples: list[ShirtDescriptor] = []
        self._tracked_headwear_samples: list[ShirtDescriptor] = []
        self._opponent_headwear_samples: list[ShirtDescriptor] = []
        # Ephemeral spatial track -> match mapping reset at downtime/changeover boundaries
        self._spatial_matches: dict[int, IdentityMatch] = {}

    @property
    def _has_multipart_outfit(self) -> bool:
        return bool(self.tracked_shorts or self.tracked_headwear or self.opponent_headwear)

    @property
    def tracked_prototype(self) -> ShirtDescriptor | None:
        return _blend_descriptors(self._tracked_samples)

    @property
    def opponent_prototype(self) -> ShirtDescriptor | None:
        return _blend_descriptors(self._opponent_samples)

    def reset_spatial_tracks(self) -> None:
        """Clear spatial track IDs at point/downtime/changeover boundaries.

        Retains rolling high-confidence appearance prototypes so players are
        re-identified purely by clothing + handedness when play resumes.
        """
        self._spatial_matches.clear()

    def _update_prototype(
        self,
        role: Literal["tracked", "opponent"],
        desc: ShirtDescriptor,
        *,
        shorts_desc: ShirtDescriptor | None = None,
        headwear_desc: ShirtDescriptor | None = None,
    ) -> None:
        bucket = self._tracked_samples if role == "tracked" else self._opponent_samples
        bucket.append(desc)
        if len(bucket) > self.max_prototype_samples:
            del bucket[0 : len(bucket) - self.max_prototype_samples]
        if role == "tracked" and shorts_desc is not None:
            self._tracked_shorts_samples.append(shorts_desc)
            if len(self._tracked_shorts_samples) > self.max_prototype_samples:
                del self._tracked_shorts_samples[0 : len(self._tracked_shorts_samples) - self.max_prototype_samples]
        if headwear_desc is not None:
            hb = self._tracked_headwear_samples if role == "tracked" else self._opponent_headwear_samples
            hb.append(headwear_desc)
            if len(hb) > self.max_prototype_samples:
                del hb[0 : len(hb) - self.max_prototype_samples]

    def _color_score_role(
        self, desc: ShirtDescriptor, role: Literal["tracked", "opponent"]
    ) -> float:
        if role == "tracked":
            profile_score = _score_color_against_name(
                desc, self.tracked_color, self.tracked_hsv_range
            )
            proto = self.tracked_prototype
        else:
            profile_score = _score_color_against_name(desc, self.opponent_color)
            proto = self.opponent_prototype

        if proto is None:
            return profile_score
        proto_score = _score_against_prototype(desc, proto)
        return float(0.60 * profile_score + 0.40 * proto_score)

    def _outfit_scores(
        self,
        shirt_desc: ShirtDescriptor,
        shorts_desc: ShirtDescriptor | None,
        headwear_desc: ShirtDescriptor | None,
    ) -> tuple[float, float, float | None, float | None, float | None]:
        """Compute weighted multi-part outfit scores for tracked player and opponent."""
        s_tracked_shirt = self._color_score_role(shirt_desc, "tracked")
        s_opp_shirt = (
            self._color_score_role(shirt_desc, "opponent")
            if self.opponent_color
            else max(0.0, 1.0 - s_tracked_shirt)
        )

        shorts_score_tracked: float | None = None
        head_score_tracked: float | None = None
        head_score_opp: float | None = None

        use_shorts = bool(self.tracked_shorts and shorts_desc is not None)
        use_headwear = bool(
            (self.tracked_headwear or self.opponent_headwear) and headwear_desc is not None
        )

        if not use_shorts and not use_headwear:
            return s_tracked_shirt, s_opp_shirt, None, None, None

        w_shirt = 0.45
        w_shorts = 0.30 if use_shorts else 0.0
        w_head = 0.25 if use_headwear else 0.0
        w_sum = w_shirt + w_shorts + w_head
        w_shirt /= w_sum
        w_shorts /= w_sum
        w_head /= w_sum

        s_tracked = w_shirt * s_tracked_shirt
        s_opp = w_shirt * s_opp_shirt

        if use_shorts and shorts_desc is not None:
            shorts_score_tracked = _score_color_against_name(shorts_desc, self.tracked_shorts)
            s_tracked += w_shorts * shorts_score_tracked
            opp_shorts_neutral = 0.40 if shorts_score_tracked >= 0.65 else max(0.45, 1.0 - shorts_score_tracked)
            s_opp += w_shorts * opp_shorts_neutral

        if use_headwear and headwear_desc is not None:
            head_score_tracked = (
                _score_headwear_against_choice(headwear_desc, self.tracked_headwear)
                if self.tracked_headwear
                else 0.50
            )
            head_score_opp = (
                _score_headwear_against_choice(headwear_desc, self.opponent_headwear)
                if self.opponent_headwear
                else max(0.0, 1.0 - head_score_tracked)
            )
            s_tracked += w_head * head_score_tracked
            s_opp += w_head * head_score_opp

        return (
            float(np.clip(s_tracked, 0.0, 1.0)),
            float(np.clip(s_opp, 0.0, 1.0)),
            round(shorts_score_tracked, 4) if shorts_score_tracked is not None else None,
            round(head_score_tracked, 4) if head_score_tracked is not None else None,
            round(head_score_opp, 4) if head_score_opp is not None else None,
        )

    def match_track(
        self,
        track_id: int,
        descriptors: Sequence[ShirtDescriptor],
        *,
        shorts_descriptors: Sequence[ShirtDescriptor] | None = None,
        headwear_descriptors: Sequence[ShirtDescriptor] | None = None,
        observed_handedness: Handedness | None = None,
        handedness_confidence: float = 0.0,
    ) -> IdentityMatch:
        """Match a single spatial track using multi-part clothing + handedness."""
        blended = _blend_descriptors(descriptors)
        if blended is None:
            match = IdentityMatch(
                track_id=track_id,
                player_id=None,
                role="uncertain",
                confidence=0.0,
                uncertain=True,
                reason="missing_appearance_descriptor",
                color_score_tracked=0.0,
                color_score_opponent=0.0,
                observed_handedness=observed_handedness,
                handedness_confidence=handedness_confidence,
                shirt_descriptor=None,
            )
            self._spatial_matches[track_id] = match
            return match

        blended_shorts = _blend_descriptors(shorts_descriptors or [])
        blended_head = _blend_descriptors(headwear_descriptors or [])

        s_tracked, s_opp, s_shorts_t, s_head_t, s_head_o = self._outfit_scores(
            blended, blended_shorts, blended_head
        )

        best_role: Literal["tracked", "opponent"] = "tracked" if s_tracked >= s_opp else "opponent"
        best_score = max(s_tracked, s_opp)
        margin = abs(s_tracked - s_opp)

        # Ambiguity check on clothing appearance
        if best_score < self.min_color_score or margin < self.min_color_margin:
            ambig_reason = (
                "ambiguous_outfit"
                if (blended_shorts is not None or blended_head is not None) and self._has_multipart_outfit
                else "ambiguous_shirt_color"
            )
            match = IdentityMatch(
                track_id=track_id,
                player_id=None,
                role="uncertain",
                confidence=round(float(min(0.45, best_score * 0.6)), 4),
                uncertain=True,
                reason=ambig_reason,
                color_score_tracked=round(s_tracked, 4),
                color_score_opponent=round(s_opp, 4),
                observed_handedness=observed_handedness,
                handedness_confidence=round(handedness_confidence, 4),
                shirt_descriptor=blended,
                shorts_score_tracked=s_shorts_t,
                headwear_score_tracked=s_head_t,
                headwear_score_opponent=s_head_o,
            )
            self._spatial_matches[track_id] = match
            return match

        # Conflict check: clothing says Player A, handedness strongly disagrees -> abstain!
        expected_hand = self.tracked_hand if best_role == "tracked" else self.opponent_hand
        if (
            expected_hand is not None
            and observed_handedness is not None
            and handedness_confidence >= self.handedness_conflict_min_conf
            and observed_handedness != expected_hand
        ):
            match = IdentityMatch(
                track_id=track_id,
                player_id=None,
                role="uncertain",
                confidence=round(float(min(0.35, 1.0 - handedness_confidence)), 4),
                uncertain=True,
                reason="color_handedness_conflict",
                color_score_tracked=round(s_tracked, 4),
                color_score_opponent=round(s_opp, 4),
                observed_handedness=observed_handedness,
                handedness_confidence=round(handedness_confidence, 4),
                shirt_descriptor=blended,
                shorts_score_tracked=s_shorts_t,
                headwear_score_tracked=s_head_t,
                headwear_score_opponent=s_head_o,
            )
            self._spatial_matches[track_id] = match
            return match

        # Combine clothing confidence + margin + handedness agreement bonus
        conf = 0.60 * best_score + 0.30 * min(1.0, margin / 0.45)
        if expected_hand is not None and observed_handedness == expected_hand:
            conf += 0.10 * handedness_confidence
        conf = float(np.clip(conf, 0.0, 0.99))

        pid = self.tracked_id if best_role == "tracked" else self.opponent_id
        if expected_hand is not None and observed_handedness == expected_hand:
            reason = "color_and_handedness_match"
        elif self._has_multipart_outfit and (s_shorts_t is not None or s_head_t is not None):
            reason = "outfit_match"
        else:
            reason = "shirt_color_match"

        if conf >= self.prototype_update_min_conf:
            self._update_prototype(
                best_role,
                blended,
                shorts_desc=blended_shorts,
                headwear_desc=blended_head,
            )

        match = IdentityMatch(
            track_id=track_id,
            player_id=pid,
            role=best_role,
            confidence=round(conf, 4),
            uncertain=False,
            reason=reason,
            color_score_tracked=round(s_tracked, 4),
            color_score_opponent=round(s_opp, 4),
            observed_handedness=observed_handedness,
            handedness_confidence=round(handedness_confidence, 4),
            shirt_descriptor=blended,
            shorts_score_tracked=s_shorts_t,
            headwear_score_tracked=s_head_t,
            headwear_score_opponent=s_head_o,
        )
        self._spatial_matches[track_id] = match
        return match

    def resolve_segment(
        self,
        frames: Sequence[np.ndarray],
        detections: Sequence[PersonDetection],
        *,
        ball_observations: Sequence[Any] | None = None,
        court_cal: Any | None = None,
        reset_tracks: bool = True,
    ) -> tuple[dict[int, IdentityMatch], list[PlayerTrackObservation]]:
        """Resolve persistent player identities across a point/clip segment."""
        if reset_tracks:
            self.reset_spatial_tracks()

        by_track: dict[int, list[PersonDetection]] = {}
        for d in detections:
            tid = 0 if d.track_id is None else int(d.track_id)
            by_track.setdefault(tid, []).append(d)

        matches: dict[int, IdentityMatch] = {}
        for tid, t_dets in sorted(by_track.items()):
            shirt_descs: list[ShirtDescriptor] = []
            shorts_descs: list[ShirtDescriptor] = []
            head_descs: list[ShirtDescriptor] = []
            for d in t_dets:
                if 0 <= d.frame_idx < len(frames):
                    frame = frames[d.frame_idx]
                    sd = extract_shirt_descriptor(frame, d.bbox, d.kpts)
                    if sd is not None:
                        shirt_descs.append(sd)
                    if self.tracked_shorts:
                        shd = extract_shorts_descriptor(frame, d.bbox, d.kpts)
                        if shd is not None:
                            shorts_descs.append(shd)
                    if self.tracked_headwear or self.opponent_headwear:
                        hd = extract_headwear_descriptor(frame, d.bbox, d.kpts)
                        if hd is not None:
                            head_descs.append(hd)
            obs_hand, hand_conf, _n = estimate_handedness(t_dets, ball_observations=ball_observations)
            matches[tid] = self.match_track(
                tid,
                shirt_descs,
                shorts_descriptors=shorts_descs or None,
                headwear_descriptors=head_descs or None,
                observed_handedness=obs_hand,
                handedness_confidence=hand_conf,
            )

        # Pairwise conflict honesty check: in singles, two simultaneous tracks on court
        # cannot both be the same player with indistinguishable outfit scores.
        for role_check in ("tracked", "opponent"):
            claiming = [
                tid for tid, m in matches.items()
                if not m.uncertain and m.role == role_check
            ]
            if len(claiming) >= 2:
                frame_sets = {
                    tid: {d.frame_idx for d in by_track[tid]} for tid in claiming
                }
                has_overlap = any(
                    bool(frame_sets[a] & frame_sets[b])
                    for idx, a in enumerate(claiming)
                    for b in claiming[idx + 1 :]
                )
                if has_overlap:
                    score_key = (
                        (lambda m: m.color_score_tracked)
                        if role_check == "tracked"
                        else (lambda m: m.color_score_opponent)
                    )
                    ranked = sorted(claiming, key=lambda tid: score_key(matches[tid]), reverse=True)
                    top_s = score_key(matches[ranked[0]])
                    second_s = score_key(matches[ranked[1]])
                    if (top_s - second_s) < self.min_color_margin:
                        for tid in claiming:
                            m = matches[tid]
                            ambig = IdentityMatch(
                                track_id=m.track_id,
                                player_id=None,
                                role="uncertain",
                                confidence=round(min(0.40, m.confidence * 0.5), 4),
                                uncertain=True,
                                reason="conflicting_outfit_ambiguous",
                                color_score_tracked=m.color_score_tracked,
                                color_score_opponent=m.color_score_opponent,
                                observed_handedness=m.observed_handedness,
                                handedness_confidence=m.handedness_confidence,
                                shirt_descriptor=m.shirt_descriptor,
                                shorts_score_tracked=m.shorts_score_tracked,
                                headwear_score_tracked=m.headwear_score_tracked,
                                headwear_score_opponent=m.headwear_score_opponent,
                            )
                            matches[tid] = ambig
                            self._spatial_matches[tid] = ambig

        frame_h = frames[0].shape[0] if frames else None
        out_obs: list[PlayerTrackObservation] = []
        for d in sorted(detections, key=lambda x: (x.frame_idx, x.track_id or 0)):
            tid = 0 if d.track_id is None else int(d.track_id)
            m = matches[tid]
            side = _infer_court_side(d.bbox, d.kpts, frame_h=frame_h, court_cal=court_cal)
            if m.role == "tracked":
                label = _short_label(self.player_name or self.tracked_id, self.tracked_color, self.tracked_hand)
            elif m.role == "opponent":
                label = _short_label(self.opponent_name or self.opponent_id, self.opponent_color, self.opponent_hand)
            else:
                label = f"? ({m.reason})"
            out_obs.append(
                PlayerTrackObservation(
                    frame_idx=d.frame_idx,
                    t_s=d.t_s,
                    track_id=tid,
                    bbox=d.bbox,
                    kpts=d.kpts,
                    player_id=m.player_id,
                    role=m.role,
                    confidence=m.confidence,
                    uncertain=m.uncertain,
                    reason=m.reason,
                    court_side=side,
                    label=label,
                )
            )
        return matches, out_obs


# ---------------- lightweight IoU associator ----------------


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 0 else 0.0


def associate_person_detections(
    per_frame_detections: Sequence[Sequence[PersonDetection]],
    *,
    min_iou: float = 0.25,
    max_missed: int = 10,
) -> list[PersonDetection]:
    """Assign spatial track IDs frame-to-frame via greedy IoU association."""
    active: dict[int, tuple[tuple[float, float, float, float], int]] = {}  # tid -> (bbox, missed)
    next_id = 1
    out: list[PersonDetection] = []

    for dets in per_frame_detections:
        used_tracks: set[int] = set()
        # Sort highest confidence first
        for d in sorted(dets, key=lambda x: -x.confidence):
            best_tid: int | None = None
            best_iou = min_iou
            for tid, (last_bbox, _m) in active.items():
                if tid in used_tracks:
                    continue
                iou = _bbox_iou(d.bbox, last_bbox)
                if iou >= best_iou:
                    best_iou = iou
                    best_tid = tid
            if best_tid is None:
                best_tid = next_id
                next_id += 1
            used_tracks.add(best_tid)
            active[best_tid] = (d.bbox, 0)
            out.append(
                PersonDetection(
                    frame_idx=d.frame_idx,
                    t_s=d.t_s,
                    bbox=d.bbox,
                    confidence=d.confidence,
                    kpts=d.kpts,
                    track_id=best_tid,
                )
            )
        # Age unmatched tracks
        for tid in list(active.keys()):
            if tid not in used_tracks:
                bbox, missed = active[tid]
                if missed + 1 > max_missed:
                    del active[tid]
                else:
                    active[tid] = (bbox, missed + 1)
    return out


def smooth_person_detections(
    detections: Sequence[PersonDetection],
    *,
    alpha: float = 0.45,
) -> list[PersonDetection]:
    """Apply per-track exponential moving average smoothing to player bboxes."""
    if not detections or alpha >= 1.0:
        return list(detections)
    a = float(np.clip(alpha, 0.05, 1.0))
    prev: dict[int, tuple[float, float, float, float]] = {}
    out: list[PersonDetection] = []
    for d in sorted(detections, key=lambda x: (x.frame_idx, x.track_id or 0)):
        tid = 0 if d.track_id is None else int(d.track_id)
        bx = tuple(float(v) for v in d.bbox)
        if tid in prev:
            px = prev[tid]
            bx = tuple(a * c + (1.0 - a) * p for c, p in zip(bx, px))  # type: ignore[assignment]
        prev[tid] = bx  # type: ignore[assignment]
        out.append(
            PersonDetection(
                frame_idx=d.frame_idx,
                t_s=d.t_s,
                bbox=bx,  # type: ignore[arg-type]
                confidence=d.confidence,
                kpts=d.kpts,
                track_id=d.track_id,
            )
        )
    return out


ENV_POSE_MODEL = "COURTSIDE_POSE_MODEL"
ENV_POSE_AUTO_DOWNLOAD = "COURTSIDE_POSE_AUTO_DOWNLOAD"
DEFAULT_POSE_MODEL_NAME = "yolo11n-pose.pt"
DEFAULT_POSE_WEIGHTS_PATH = Path("weights/yolo11n-pose.pt")
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _pose_auto_download_enabled(allow_download: bool | None) -> bool:
    if allow_download is not None:
        return bool(allow_download)
    if os.environ.get("COURTSIDE_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return False
    if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
        return False
    if os.environ.get(ENV_POSE_AUTO_DOWNLOAD, "").strip().lower() in ("0", "false", "no"):
        return False
    return True


def resolve_pose_model_path(model_path: str | Path | None = None) -> Path | None:
    """Resolve an existing local YOLO pose/person weight file with explicit precedence:

    1. explicit model_path argument (if it points to an existing file)
    2. COURTSIDE_POSE_MODEL environment variable (if it points to an existing file)
    3. local auto-discovery in CWD, repo root, and /opt/courtside
       (weights/yolo11n-pose.pt, yolo11n-pose.pt, and fallback yolo11n.pt)
    """
    candidates: list[Path] = []
    if model_path is not None and str(model_path).strip():
        candidates.append(Path(model_path).expanduser())

    env_val = os.environ.get(ENV_POSE_MODEL, "").strip()
    if env_val:
        candidates.append(Path(env_val).expanduser())

    default_rel = Path(DEFAULT_POSE_WEIGHTS_PATH)
    candidates.extend([
        default_rel,
        Path(DEFAULT_POSE_MODEL_NAME),
        _REPO_ROOT / default_rel,
        _REPO_ROOT / DEFAULT_POSE_MODEL_NAME,
        Path("/opt/courtside") / DEFAULT_POSE_MODEL_NAME,
        Path("weights/yolo11n.pt"),
        Path("yolo11n.pt"),
        _REPO_ROOT / "weights" / "yolo11n.pt",
        _REPO_ROOT / "yolo11n.pt",
    ])

    seen: set[str] = set()
    for c in candidates:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        if c.is_file():
            return c
    return None


_resolve_local_pose_weights = resolve_pose_model_path


def _pose_download_target(model_path: str | Path | None = None) -> str:
    """Choose the Ultralytics model target for first-run auto-download.

    Prefers storing yolo11n-pose.pt under <repo>/weights/ when writable
    so the working directory stays clean and subsequent runs find it locally.
    """
    raw: str = ""
    if model_path is not None and str(model_path).strip():
        raw = str(model_path).strip()
    else:
        raw = os.environ.get(ENV_POSE_MODEL, "").strip()

    bare_name = Path(raw).name if raw and Path(raw).name == raw else DEFAULT_POSE_MODEL_NAME
    if raw and Path(raw).name != raw:
        target = Path(raw).expanduser()
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            return str(target)
        except OSError:
            return bare_name

    weights_dir = _REPO_ROOT / "weights"
    try:
        weights_dir.mkdir(parents=True, exist_ok=True)
        if os.access(weights_dir, os.W_OK):
            return str(weights_dir / bare_name)
    except OSError:
        pass
    return bare_name


def detect_court_players(
    frames: Sequence[np.ndarray],
    *,
    fps: float = 30.0,
    court_cal: Any | None = None,
    model_path: str | Path | None = None,
    conf_thresh: float = 0.25,
    smooth_alpha: float = 0.45,
    device: str | None = None,
    allow_download: bool | None = None,
) -> list[PersonDetection]:
    """Detect and temporally track up to two active singles players (near + far).

    Resolves local YOLO pose weights via model_path, COURTSIDE_POSE_MODEL,
    or weights/yolo11n-pose.pt; when ultralytics is installed and local
    weights are absent, auto-downloads yolo11n-pose.pt into weights/
    unless disabled via allow_download=False, COURTSIDE_POSE_AUTO_DOWNLOAD=0,
    or COURTSIDE_OFFLINE=1. Filters spectators/ball-kids using court
    homography when court_cal is supplied.
    """
    if not frames:
        return []
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]
    except ImportError:
        return []

    weights = resolve_pose_model_path(model_path)
    if weights is not None:
        model_target = str(weights)
    elif _pose_auto_download_enabled(allow_download):
        model_target = _pose_download_target(model_path)
    else:
        return []

    try:
        model = YOLO(model_target)
    except Exception:
        return []
    h, w = frames[0].shape[:2]
    per_frame: list[list[PersonDetection]] = []

    for idx, frame in enumerate(frames):
        t_s = idx / max(float(fps), 1e-6)
        kwargs: dict[str, Any] = {"verbose": False, "conf": conf_thresh, "classes": [0]}
        if device:
            kwargs["device"] = device
        res_list = model.predict(frame, **kwargs)
        cands_near: list[tuple[float, PersonDetection]] = []
        cands_far: list[tuple[float, PersonDetection]] = []
        if res_list:
            r0 = res_list[0]
            boxes = getattr(r0, "boxes", None)
            kpts_obj = getattr(r0, "keypoints", None)
            kpts_data = kpts_obj.data.cpu().numpy() if kpts_obj is not None and kpts_obj.data is not None else None
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                for bi in range(len(xyxy)):
                    x1, y1, x2, y2 = [float(v) for v in xyxy[bi]]
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 10 or bh < 20:
                        continue
                    cx, foot_y = 0.5 * (x1 + x2), y2
                    conf = float(confs[bi])
                    kpts = kpts_data[bi] if (kpts_data is not None and bi < len(kpts_data)) else None

                    side: str | None = None
                    score = conf * (bw * bh) ** 0.25
                    if court_cal is not None and hasattr(court_cal, "pixel_to_court"):
                        cm = court_cal.pixel_to_court(cx, foot_y)
                        if cm is not None:
                            xm, ym = float(cm[0]), float(cm[1])
                            if -2.5 <= xm <= 13.5 and -6.5 <= ym <= 29.5:
                                center_pen = abs(xm - 5.485)
                                score = conf * 2.0 - 0.08 * center_pen
                                side = "near" if foot_y > h * 0.55 else "far"
                    else:
                        if 0.08 * w <= cx <= 0.92 * w and foot_y >= 0.20 * h:
                            side = "near" if foot_y > h * 0.55 else "far"

                    if side is None:
                        continue
                    det = PersonDetection(
                        frame_idx=idx,
                        t_s=t_s,
                        bbox=(x1, y1, x2, y2),
                        confidence=conf,
                        kpts=kpts,
                    )
                    if side == "near":
                        cands_near.append((score, det))
                    else:
                        cands_far.append((score, det))

        chosen: list[PersonDetection] = []
        if cands_near:
            chosen.append(max(cands_near, key=lambda x: x[0])[1])
        if cands_far:
            chosen.append(max(cands_far, key=lambda x: x[0])[1])
        per_frame.append(chosen)

    associated = associate_person_detections(per_frame, min_iou=0.15, max_missed=15)
    return smooth_person_detections(associated, alpha=smooth_alpha)

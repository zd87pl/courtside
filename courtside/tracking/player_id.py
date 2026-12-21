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

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from ..pose import CONF_MIN, L_HIP, L_SHO, L_WRI, R_HIP, R_SHO, R_WRI, torso_len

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
    """Compact LAB + HSV color descriptor of a player's upper torso."""

    lab_median: tuple[float, float, float]
    hsv_median: tuple[float, float, float]
    hsv_hist: np.ndarray  # normalized 2D (H x S) histogram
    pixel_count: int
    source: str  # "torso_polygon" | "bbox_fallback"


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
    ys, xs = np.nonzero(mask)
    if len(xs) < 16:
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
    """Appearance + handedness persistent identity resolver across end changes."""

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
        self.tracked_color: str = str(_profile_attr(profile, "shirt_color", ""))
        self.tracked_hsv_range = _profile_attr(profile, "shirt_color_hsv_range", None)
        self.tracked_hand: Handedness | None = _profile_attr(profile, "handedness", None)

        self.opponent_id: str = "opponent"
        self.opponent_color: str | None = _profile_attr(profile, "opponent_shirt_color", None)
        self.opponent_hand: Handedness | None = _profile_attr(profile, "opponent_handedness", None)

        self.min_color_score = float(min_color_score)
        self.min_color_margin = float(min_color_margin)
        self.handedness_conflict_min_conf = float(handedness_conflict_min_conf)
        self.prototype_update_min_conf = float(prototype_update_min_conf)
        self.max_prototype_samples = max(1, int(max_prototype_samples))

        # Rolling high-confidence appearance prototypes retained across changeovers
        self._tracked_samples: list[ShirtDescriptor] = []
        self._opponent_samples: list[ShirtDescriptor] = []
        # Ephemeral spatial track -> match mapping reset at downtime/changeover boundaries
        self._spatial_matches: dict[int, IdentityMatch] = {}

    @property
    def tracked_prototype(self) -> ShirtDescriptor | None:
        return _blend_descriptors(self._tracked_samples)

    @property
    def opponent_prototype(self) -> ShirtDescriptor | None:
        return _blend_descriptors(self._opponent_samples)

    def reset_spatial_tracks(self) -> None:
        """Clear spatial track IDs at point/downtime/changeover boundaries.

        Retains rolling high-confidence appearance prototypes so players are
        re-identified purely by shirt color + handedness when play resumes.
        """
        self._spatial_matches.clear()

    def _update_prototype(self, role: Literal["tracked", "opponent"], desc: ShirtDescriptor) -> None:
        bucket = self._tracked_samples if role == "tracked" else self._opponent_samples
        bucket.append(desc)
        if len(bucket) > self.max_prototype_samples:
            del bucket[0 : len(bucket) - self.max_prototype_samples]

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

    def match_track(
        self,
        track_id: int,
        descriptors: Sequence[ShirtDescriptor],
        *,
        observed_handedness: Handedness | None = None,
        handedness_confidence: float = 0.0,
    ) -> IdentityMatch:
        """Match a single spatial track using shirt color + handedness."""
        blended = _blend_descriptors(descriptors)
        if blended is None:
            match = IdentityMatch(
                track_id=track_id,
                player_id=None,
                role="uncertain",
                confidence=0.0,
                uncertain=True,
                reason="no_torso_appearance",
                color_score_tracked=0.0,
                color_score_opponent=0.0,
                observed_handedness=observed_handedness,
                handedness_confidence=handedness_confidence,
                shirt_descriptor=None,
            )
            self._spatial_matches[track_id] = match
            return match

        s_tracked = self._color_score_role(blended, "tracked")
        s_opp = (
            self._color_score_role(blended, "opponent")
            if self.opponent_color or self.opponent_prototype is not None
            else (1.0 - s_tracked)
        )

        best_role: Literal["tracked", "opponent"] = "tracked" if s_tracked >= s_opp else "opponent"
        best_score = max(s_tracked, s_opp)
        margin = abs(s_tracked - s_opp)

        # Ambiguity check on jersey color
        if best_score < self.min_color_score or margin < self.min_color_margin:
            match = IdentityMatch(
                track_id=track_id,
                player_id=None,
                role="uncertain",
                confidence=round(float(min(0.45, best_score * 0.6)), 4),
                uncertain=True,
                reason="ambiguous_shirt_color",
                color_score_tracked=round(s_tracked, 4),
                color_score_opponent=round(s_opp, 4),
                observed_handedness=observed_handedness,
                handedness_confidence=round(handedness_confidence, 4),
                shirt_descriptor=blended,
            )
            self._spatial_matches[track_id] = match
            return match

        # Conflict check: shirt color says Player A, handedness strongly disagrees -> abstain!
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
            )
            self._spatial_matches[track_id] = match
            return match

        # Combine color confidence + margin + handedness agreement bonus
        conf = 0.60 * best_score + 0.30 * min(1.0, margin / 0.45)
        if expected_hand is not None and observed_handedness == expected_hand:
            conf += 0.10 * handedness_confidence
        conf = float(np.clip(conf, 0.0, 0.99))

        pid = self.tracked_id if best_role == "tracked" else self.opponent_id
        reason = "color_and_handedness_match" if (
            expected_hand is not None and observed_handedness == expected_hand
        ) else "shirt_color_match"

        if conf >= self.prototype_update_min_conf:
            self._update_prototype(best_role, blended)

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
            descs: list[ShirtDescriptor] = []
            for d in t_dets:
                if 0 <= d.frame_idx < len(frames):
                    desc = extract_shirt_descriptor(frames[d.frame_idx], d.bbox, d.kpts)
                    if desc is not None:
                        descs.append(desc)
            obs_hand, hand_conf, _n = estimate_handedness(t_dets, ball_observations=ball_observations)
            matches[tid] = self.match_track(
                tid,
                descs,
                observed_handedness=obs_hand,
                handedness_confidence=hand_conf,
            )

        frame_h = frames[0].shape[0] if frames else None
        out_obs: list[PlayerTrackObservation] = []
        for d in sorted(detections, key=lambda x: (x.frame_idx, x.track_id or 0)):
            tid = 0 if d.track_id is None else int(d.track_id)
            m = matches[tid]
            side = _infer_court_side(d.bbox, d.kpts, frame_h=frame_h, court_cal=court_cal)
            if m.role == "tracked":
                label = _short_label(self.tracked_id, self.tracked_color, self.tracked_hand)
            elif m.role == "opponent":
                label = _short_label(self.opponent_id, self.opponent_color, self.opponent_hand)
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


def _resolve_local_pose_weights(model_path: str | Path | None = None) -> Path | None:
    """Return an existing local YOLO pose/person weight file without triggering downloads."""
    from pathlib import Path as _Path

    candidates: list[_Path] = []
    if model_path is not None:
        candidates.append(_Path(model_path))
    repo_root = _Path(__file__).resolve().parents[2]
    candidates.extend([
        repo_root / "yolo11n-pose.pt",
        repo_root / "weights" / "yolo11n-pose.pt",
        repo_root / "yolo11n.pt",
        repo_root / "weights" / "yolo11n.pt",
    ])
    for c in candidates:
        if c.is_file():
            return c
    return None


def detect_court_players(
    frames: Sequence[np.ndarray],
    *,
    fps: float = 30.0,
    court_cal: Any | None = None,
    model_path: str | Path | None = None,
    conf_thresh: float = 0.25,
    smooth_alpha: float = 0.45,
    device: str | None = None,
) -> list[PersonDetection]:
    """Detect and temporally track up to two active singles players (near + far).

    Uses local YOLO pose/person weights when available (never forces a download).
    Filters spectators/ball-kids using court homography when court_cal is supplied.
    """
    if not frames:
        return []
    weights = _resolve_local_pose_weights(model_path)
    if weights is None:
        return []
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]
    except ImportError:
        return []

    model = YOLO(str(weights))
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

"""Full-native-resolution marked evidence clip renderer.

Renders ``evidence_clips/{error_id}.mp4`` preserving exact source resolution
(no downscale, no crop) and re-encoding H.264 ``yuv420p`` + ``+faststart`` via
``ffmpeg`` for instant browser playback.

Visual honesty invariants:
- Ball ring and fading trajectory trail are drawn ONLY across consecutive
  frames with ``state == "observed"`` (and finite non-null ``x_px``, ``y_px``).
  Trail segments break cleanly across occluded/lost/out_of_frame gaps or
  missing frames — never bridged or interpolated.
- On ``occluded`` / ``out_of_frame`` / ``lost`` frames, NO ball marker is drawn
  and the top HUD state pill honestly reports the actual tracking state.
- Any uncertain / ``None`` 7-tap value is rendered as ``"Uncertain"`` in the HUD
  — never guessed or substituted.
- Tracker backend badge reflects the actual provided backend or observation
  ``source`` (e.g. ``tracknetv4_onnx`` -> ``TrackNetV4``), never fabricated.
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .ball_tracker import BallEvent, BallObservation
from .player_id import PlayerTrackObservation

# Cohesive executive BGR palette (distinct hues across court/ball/player/events)
_COURT_SINGLES = (215, 200, 35)      # crisp cyan/teal (#23C8D7)
_COURT_SERVICE = (195, 180, 45)      # softer teal
_COURT_NET = (255, 235, 110)         # bright ice-cyan (#6EEBFF)

_BALL_RING = (50, 250, 230)          # bright optic lime/yellow (#E6FA32)
_BALL_CORE = (225, 255, 250)         # crisp bright center highlight
_BALL_SHADOW = (14, 18, 16)          # dark contrast ring for bright courts
_BALL_TRAIL_HEAD = (50, 250, 230)    # bright lime/yellow near current frame
_BALL_TRAIL_TAIL = (155, 195, 55)    # cooler teal-lime fading tail

_EVENT_HIT = (30, 165, 255)          # electric amber-orange (#FFA51E)
_EVENT_BOUNCE_OK = (110, 235, 100)   # crisp emerald (#64EB6E)
_EVENT_BOUNCE_UNC = (50, 185, 255)   # amber (#FFB932)
_EVENT_NET = (75, 85, 250)           # vivid coral-red (#FA554B)

_PLAYER_TRACKED = (115, 230, 75)     # emerald green (#4BE673)
_PLAYER_OPPONENT = (235, 175, 95)    # sky slate (#5FAFEB)
_PLAYER_UNCERTAIN = (70, 180, 250)   # amber (#FAB446)

_HUD_BG = (18, 20, 24)               # deep slate charcoal
_HUD_BORDER = (68, 76, 86)           # subtle hairline divider
_HUD_TEXT = (244, 246, 248)          # crisp off-white
_HUD_MUTED = (158, 166, 176)         # secondary label gray
_HUD_UNCERTAIN = (115, 192, 245)     # warm amber-muted for Uncertain values

_STATE_COLORS: dict[str, tuple[str, tuple[int, int, int], tuple[int, int, int]]] = {
    "observed": ("OBSERVED", (110, 235, 120), (26, 56, 34)),
    "occluded": ("OCCLUDED", (65, 195, 255), (28, 48, 66)),
    "lost": ("LOST", (85, 95, 250), (32, 28, 62)),
    "out_of_frame": ("OUT OF FRAME", (85, 95, 250), (32, 28, 62)),
}
_STATE_UNKNOWN = ("NO TRACK", (170, 176, 184), (36, 40, 46))


def _is_finite_point(x: float | None, y: float | None) -> bool:
    return x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y))


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    radius: int,
    thickness: int = -1,
    line_type: int = cv2.LINE_AA,
) -> None:
    """Draw a rounded rectangle (filled when thickness < 0, stroked otherwise)."""
    x1, y1 = pt1
    x2, y2 = pt2
    if x2 <= x1 or y2 <= y1:
        return
    r = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))
    if r <= 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, line_type)
        return

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1, line_type)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1, line_type)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1, line_type)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1, line_type)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, line_type)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, line_type)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, line_type)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, line_type)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, line_type)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, line_type)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, line_type)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, line_type)


def _draw_badge(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    font_scale: float = 0.50,
    fg: tuple[int, int, int] = _HUD_TEXT,
    bg: tuple[int, int, int] = _HUD_BG,
    border: tuple[int, int, int] | None = None,
    dot_color: tuple[int, int, int] | None = None,
    thickness: int = 1,
    alpha: float = 0.78,
    pad_x: int = 8,
    pad_y: int = 5,
    radius: int = 6,
) -> tuple[int, int]:
    """Draw a sleek translucent rounded pill badge anchored at baseline ``org``."""
    h, w = img.shape[:2]
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    dot_w = 0
    dot_r = max(2, int(round(th * 0.34)))
    if dot_color is not None:
        dot_w = dot_r * 2 + max(4, pad_x // 2 + 1)

    x, y = int(org[0]), int(org[1])
    x1 = max(0, x - pad_x)
    y1 = max(0, y - th - pad_y)
    x2 = min(w - 1, x + dot_w + tw + pad_x)
    y2 = min(h - 1, y + baseline + pad_y)

    if x2 > x1 and y2 > y1:
        layer = img.copy()
        _draw_rounded_rect(layer, (x1, y1), (x2, y2), bg, radius=radius, thickness=-1)
        cv2.addWeighted(layer, float(alpha), img, 1.0 - float(alpha), 0, img)
        if border is not None:
            _draw_rounded_rect(img, (x1, y1), (x2, y2), border, radius=radius, thickness=1)

    tx = x + dot_w
    if dot_color is not None:
        cy = int(round((y1 + y2) * 0.5))
        cx = x + dot_r
        cv2.circle(img, (cx, cy), dot_r, dot_color, -1, cv2.LINE_AA)

    cv2.putText(
        img,
        text,
        (tx, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        fg,
        thickness,
        cv2.LINE_AA,
    )
    return (x2, y2)


def _format_timestamp(t_s: float) -> str:
    t = max(0.0, float(t_s))
    mins = int(t // 60)
    secs = t - mins * 60
    return f"{mins:02d}:{secs:05.2f}"


def _format_backend_label(raw: str | None) -> str | None:
    """Map raw backend/source strings to crisp display names honestly."""
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    low = s.lower()
    if "tracknetv4" in low or "tracknet_v4" in low or "tracknet4" in low:
        return "TrackNetV4"
    if "tracknetv3" in low or "tracknet_v3" in low or "tracknet3" in low:
        return "TrackNetV3"
    if low == "tracknet_onnx":
        return "TrackNet ONNX"
    if low == "motion_color_fallback":
        return "Motion+Color"
    return s


def _resolve_backend_label(
    tracker_backend: str | None,
    cur_obs: BallObservation | None,
    observations: Sequence[BallObservation],
) -> str | None:
    if tracker_backend and str(tracker_backend).strip():
        return _format_backend_label(tracker_backend)
    if cur_obs is not None and cur_obs.source and cur_obs.source.strip():
        return _format_backend_label(cur_obs.source)
    sources = [o.source.strip() for o in observations if getattr(o, "source", None) and o.source.strip()]
    if sources:
        most_common = Counter(sources).most_common(1)[0][0]
        return _format_backend_label(most_common)
    return None


def _draw_court_overlay(img: np.ndarray, court_cal: Any, alpha: float = 0.55) -> None:
    """Draw anti-aliased alpha-blended cyan/teal singles lines, net, & service boxes."""
    H_inv = getattr(court_cal, "H_inv", None)
    if H_inv is None:
        H = getattr(court_cal, "H", court_cal)
        if H is None:
            return
        try:
            H_inv = np.linalg.inv(np.asarray(H, dtype=np.float64))
        except np.linalg.LinAlgError:
            return
    H_inv = np.asarray(H_inv, dtype=np.float64)
    if H_inv.shape != (3, 3) or not np.all(np.isfinite(H_inv)):
        return

    h, w = img.shape[:2]
    scale = max(0.5, min(1.6, w / 1280.0))

    # Canonical ITF dimensions (mirrors court_geom.py constants cleanly)
    cw, cl, alley, sl = 10.97, 23.77, 1.37, 5.485
    cx_m = cw / 2.0
    net_y = cl / 2.0

    singles_lines = [
        ((alley, 0.0), (cw - alley, 0.0)),      # far baseline
        ((alley, cl), (cw - alley, cl)),        # near baseline
        ((alley, 0.0), (alley, cl)),            # left singles sideline
        ((cw - alley, 0.0), (cw - alley, cl)),  # right singles sideline
    ]
    service_lines = [
        ((alley, sl), (cw - alley, sl)),        # far service line
        ((alley, cl - sl), (cw - alley, cl - sl)),  # near service line
        ((cx_m, sl), (cx_m, cl - sl)),          # center service line
        ((cx_m, 0.0), (cx_m, 0.15)),            # far center mark
        ((cx_m, cl - 0.15), (cx_m, cl)),        # near center mark
    ]
    net_line = ((alley, net_y), (cw - alley, net_y))

    def _proj_pt(p0: tuple[float, float], p1: tuple[float, float]) -> tuple[tuple[int, int], tuple[int, int]] | None:
        pts = np.array([[p0, p1]], dtype=np.float64)
        proj = cv2.perspectiveTransform(pts, H_inv)[0]
        if not np.all(np.isfinite(proj)):
            return None
        return (
            (int(round(proj[0, 0])), int(round(proj[0, 1]))),
            (int(round(proj[1, 0])), int(round(proj[1, 1]))),
        )

    # Subtle wide soft glow pass behind singles + net lines for executive legibility
    glow = img.copy()
    glow_t = max(4, int(round(5 * scale)))
    for p0, p1 in singles_lines:
        seg = _proj_pt(p0, p1)
        if seg is not None:
            cv2.line(glow, seg[0], seg[1], _COURT_SINGLES, glow_t, cv2.LINE_AA)
    net_seg = _proj_pt(*net_line)
    if net_seg is not None:
        cv2.line(glow, net_seg[0], net_seg[1], _COURT_NET, glow_t + 1, cv2.LINE_AA)
    cv2.addWeighted(glow, alpha * 0.25, img, 1.0 - alpha * 0.25, 0, img)

    # Crisp service boxes (softer alpha)
    svc_layer = img.copy()
    svc_t = max(1, int(round(1.5 * scale)))
    for p0, p1 in service_lines:
        seg = _proj_pt(p0, p1)
        if seg is not None:
            cv2.line(svc_layer, seg[0], seg[1], _COURT_SERVICE, svc_t, cv2.LINE_AA)
    cv2.addWeighted(svc_layer, alpha * 0.78, img, 1.0 - alpha * 0.78, 0, img)

    # Crisp singles sidelines, baselines, and net line
    core = img.copy()
    core_t = max(1, int(round(2.0 * scale)))
    for p0, p1 in singles_lines:
        seg = _proj_pt(p0, p1)
        if seg is not None:
            cv2.line(core, seg[0], seg[1], _COURT_SINGLES, core_t, cv2.LINE_AA)
    if net_seg is not None:
        cv2.line(core, net_seg[0], net_seg[1], _COURT_NET, max(2, core_t + 1), cv2.LINE_AA)
        # Small net post ticks at singles sideline intersections
        tick = max(3, int(round(5 * scale)))
        for pt in net_seg:
            cv2.circle(core, pt, tick, _COURT_NET, -1, cv2.LINE_AA)
    cv2.addWeighted(core, alpha, img, 1.0 - alpha, 0, img)


def _draw_dashed_circle(
    img: np.ndarray,
    center: tuple[int, int],
    radius: int,
    color: tuple[int, int, int],
    thickness: int = 2,
    segments: int = 16,
) -> None:
    cx, cy = center
    for i in range(0, segments, 2):
        a0 = 2.0 * np.pi * i / segments
        a1 = 2.0 * np.pi * (i + 1) / segments
        p0 = (int(round(cx + radius * np.cos(a0))), int(round(cy + radius * np.sin(a0))))
        p1 = (int(round(cx + radius * np.cos(a1))), int(round(cy + radius * np.sin(a1))))
        cv2.line(img, p0, p1, color, thickness, cv2.LINE_AA)


def _blend_color(
    c0: tuple[int, int, int],
    c1: tuple[int, int, int],
    t: float,
) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, float(t)))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * t)),
        int(round(c0[1] + (c1[1] - c0[1]) * t)),
        int(round(c0[2] + (c1[2] - c0[2]) * t)),
    )


def _draw_ball_trail(
    img: np.ndarray,
    obs_by_idx: dict[int, BallObservation],
    frame_idx: int,
    trail_len: int,
    scale: float,
) -> None:
    """Draw fading lime/yellow trail strictly across consecutive observed frames."""
    if trail_len <= 0:
        return
    start_k = max(0, frame_idx - trail_len)
    denom = float(max(1, trail_len))

    # Build contiguous runs of strictly observed frames (adjacent integer frame_idx)
    runs: list[list[tuple[int, int, int]]] = []
    current: list[tuple[int, int, int]] = []
    for k in range(start_k, frame_idx + 1):
        ok = obs_by_idx.get(k)
        if (
            ok is None
            or ok.state != "observed"
            or not _is_finite_point(ok.x_px, ok.y_px)
        ):
            if len(current) >= 2:
                runs.append(current)
            current = []
            continue
        assert ok.x_px is not None and ok.y_px is not None
        current.append((int(round(ok.x_px)), int(round(ok.y_px)), k))
    if len(current) >= 2:
        runs.append(current)

    if not runs:
        return

    # Composite each segment with smooth age-based alpha fade and tapered thickness
    for run in runs:
        for j in range(1, len(run)):
            x0, y0, _k0 = run[j - 1]
            x1, y1, k1 = run[j]
            age = frame_idx - k1  # 0 at newest head, trail_len at oldest tail
            recency = max(0.0, min(1.0, 1.0 - age / denom))
            seg_alpha = 0.34 + 0.62 * (recency ** 1.2)
            seg_thick = max(1, int(round((1.4 + 2.6 * recency) * scale)))
            seg_color = _blend_color(_BALL_TRAIL_TAIL, _BALL_TRAIL_HEAD, recency)

            # Soft outer glow on the freshest portion of the trail
            if recency > 0.35:
                glow = img.copy()
                cv2.line(glow, (x0, y0), (x1, y1), seg_color, seg_thick + 2, cv2.LINE_AA)
                cv2.addWeighted(glow, seg_alpha * 0.28, img, 1.0 - seg_alpha * 0.28, 0, img)

            layer = img.copy()
            cv2.line(layer, (x0, y0), (x1, y1), seg_color, seg_thick, cv2.LINE_AA)
            cv2.addWeighted(layer, seg_alpha, img, 1.0 - seg_alpha, 0, img)


def _draw_ball_marker(
    img: np.ndarray,
    x_px: float,
    y_px: float,
    scale: float,
) -> None:
    """Draw crisp bright lime/yellow tracked ball ring with subtle contrast halo."""
    bx, by = int(round(x_px)), int(round(y_px))
    r = max(5, int(round(10 * scale)))
    ring_t = max(2, int(round(2.4 * scale)))

    # Subtle translucent outer glow
    glow = img.copy()
    cv2.circle(glow, (bx, by), r + max(3, int(round(4 * scale))), _BALL_RING, -1, cv2.LINE_AA)
    cv2.addWeighted(glow, 0.22, img, 0.78, 0, img)

    # Dark contrast outline for legibility over bright white court lines
    cv2.circle(img, (bx, by), r + 1, _BALL_SHADOW, ring_t + 1, cv2.LINE_AA)
    # Crisp bright lime/yellow outer ring
    cv2.circle(img, (bx, by), r, _BALL_RING, ring_t, cv2.LINE_AA)
    # Crisp center dot
    cv2.circle(img, (bx, by), max(2, int(round(2.8 * scale))), _BALL_CORE, -1, cv2.LINE_AA)


def _classify_event_style(ev: BallEvent) -> tuple[str, tuple[int, int, int], bool]:
    """Return ``(label, color_bgr, is_dashed)`` for a BallEvent."""
    kind = (getattr(ev, "kind", "") or "").lower()
    conf = float(getattr(ev, "confidence", 0.0))
    if "hit" in kind or ("contact" in kind and "net" not in kind):
        return ("HIT", _EVENT_HIT, conf < 0.55)
    if "net" in kind:
        return ("NET", _EVENT_NET, conf < 0.55)
    if conf >= 0.65:
        return ("BOUNCE", _EVENT_BOUNCE_OK, conf < 0.75)
    return ("BOUNCE?", _EVENT_BOUNCE_UNC, True)


def _draw_event_marker(
    img: np.ndarray,
    ev: BallEvent,
    frame_idx: int,
    event_hold_frames: int,
    scale: float,
    hud_h: int,
) -> None:
    if not _is_finite_point(ev.x_px, ev.y_px):
        return
    h, w = img.shape[:2]
    delta = abs(frame_idx - ev.frame_idx)
    if delta > event_hold_frames:
        return

    # Full crispness during initial frames, gentle fade near end of hold window
    fade = 1.0 if delta <= 3 else max(0.50, 1.0 - (delta - 3) / max(1.0, event_hold_frames - 2))
    ex, ey = int(round(ev.x_px)), int(round(ev.y_px))
    r = max(9, int(round(16 * scale)))
    label, color, dashed = _classify_event_style(ev)

    layer = img.copy()
    if label == "HIT":
        # Diamond ring + crisp radiating crosshair for HIT
        d = r + max(2, int(round(3 * scale)))
        diamond = np.array([[ex, ey - d], [ex + d, ey], [ex, ey + d], [ex - d, ey]], dtype=np.int32)
        cv2.polylines(layer, [diamond], True, color, max(2, int(round(2 * scale))), cv2.LINE_AA)
        cv2.circle(layer, (ex, ey), max(3, int(round(4 * scale))), color, -1, cv2.LINE_AA)
        if dashed:
            _draw_dashed_circle(layer, (ex, ey), d + 5, color, thickness=1)
    elif label == "NET":
        # Horizontal impact bar + bold cross for NET
        cv2.drawMarker(layer, (ex, ey), color, cv2.MARKER_TILTED_CROSS, r, max(2, int(round(2 * scale))), cv2.LINE_AA)
        cv2.circle(layer, (ex, ey), r + 3, color, max(2, int(round(2 * scale))), cv2.LINE_AA)
    else:
        # Concentric ring + cross for BOUNCE
        cv2.drawMarker(layer, (ex, ey), color, cv2.MARKER_CROSS, r, max(2, int(round(2 * scale))), cv2.LINE_AA)
        if dashed:
            _draw_dashed_circle(layer, (ex, ey), r + 5, color, thickness=max(1, int(round(1.6 * scale))))
        else:
            cv2.circle(layer, (ex, ey), r + 3, color, max(2, int(round(2 * scale))), cv2.LINE_AA)
    cv2.addWeighted(layer, fade, img, 1.0 - fade, 0, img)

    font_scale = max(0.36, 0.46 * scale + 0.04)
    thick = 1 if font_scale < 0.65 else 2
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
    bx = ex + r + 10
    if bx + tw + 14 >= w:
        bx = max(10, ex - r - tw - 20)
    by = max(hud_h + th + 10, min(h - 10, ey + th // 2))
    _draw_badge(
        img,
        label,
        (bx, by),
        font_scale=font_scale,
        fg=color,
        bg=_HUD_BG,
        border=color,
        alpha=min(0.92, 0.88 * max(0.65, fade)),
        thickness=thick,
        pad_x=max(5, int(round(7 * scale))),
        pad_y=max(3, int(round(4 * scale))),
        radius=max(4, int(round(5 * scale))),
    )


def _draw_player_overlay(
    img: np.ndarray,
    p: PlayerTrackObservation,
    scale: float,
    hud_h: int,
) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = p.bbox
    if not all(math.isfinite(float(v)) for v in (x1, y1, x2, y2)):
        return
    ix1 = max(0, min(w - 1, int(round(x1))))
    iy1 = max(0, min(h - 1, int(round(y1))))
    ix2 = max(0, min(w - 1, int(round(x2))))
    iy2 = max(0, min(h - 1, int(round(y2))))
    bw = ix2 - ix1
    bh = iy2 - iy1
    if bw < 4 or bh < 6:
        return

    if p.role == "tracked":
        color = _PLAYER_TRACKED
        badge_text = p.label.strip() if p.label and p.label.strip() else "TRACKED PLAYER"
    elif p.role == "opponent":
        color = _PLAYER_OPPONENT
        badge_text = p.label.strip() if p.label and p.label.strip() else "OPPONENT"
    else:
        color = _PLAYER_UNCERTAIN
        badge_text = p.label.strip() if p.label and p.label.strip() else "PLAYER ?"

    # Subtle translucent interior tint on tracked player bbox
    if p.role == "tracked":
        tint = img.copy()
        cv2.rectangle(tint, (ix1, iy1), (ix2, iy2), color, -1)
        cv2.addWeighted(tint, 0.06, img, 0.94, 0, img)

    # Clean thin anti-aliased bounding box
    box_layer = img.copy()
    cv2.rectangle(box_layer, (ix1, iy1), (ix2, iy2), color, max(1, int(round(1.5 * scale))), cv2.LINE_AA)
    cv2.addWeighted(box_layer, 0.72, img, 0.28, 0, img)

    # Crisp corner brackets for executive broadcast framing
    clen = max(7, min(28, int(round(min(bw, bh) * 0.22))))
    cthick = max(2, int(round(2.8 * scale)))
    corners = [
        ((ix1, iy1), (ix1 + clen, iy1), (ix1, iy1 + clen)),
        ((ix2, iy1), (ix2 - clen, iy1), (ix2, iy1 + clen)),
        ((ix1, iy2), (ix1 + clen, iy2), (ix1, iy2 - clen)),
        ((ix2, iy2), (ix2 - clen, iy2), (ix2, iy2 - clen)),
    ]
    for corner, h_end, v_end in corners:
        cv2.line(img, corner, h_end, color, cthick, cv2.LINE_AA)
        cv2.line(img, corner, v_end, color, cthick, cv2.LINE_AA)

    # Grounded foot ellipse at bottom-center of bbox
    fx, fy = int(round((ix1 + ix2) * 0.5)), iy2
    cv2.ellipse(
        img,
        (fx, fy),
        (max(10, int(round(bw * 0.30))), max(4, int(round(bw * 0.10)))),
        0.0,
        0.0,
        360.0,
        color,
        max(1, int(round(2 * scale))),
        cv2.LINE_AA,
    )

    # Pill badge anchored neatly above bbox (or tucked inside top if HUD is close)
    font_scale = max(0.34, 0.42 * scale + 0.04)
    thick = 1 if font_scale < 0.65 else 2
    (_tw, th), baseline = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
    pad_x = max(5, int(round(7 * scale)))
    pad_y = max(3, int(round(4 * scale)))
    bx = max(pad_x + 4, min(w - _tw - pad_x - 4, ix1 + pad_x))
    by = iy1 - baseline - pad_y - 4
    if by - th - pad_y < hud_h + 4:
        by = min(h - baseline - 4, iy1 + th + pad_y + 6)
    _draw_badge(
        img,
        badge_text,
        (bx, by),
        font_scale=font_scale,
        fg=(18, 22, 18) if p.role == "tracked" else _HUD_TEXT,
        bg=color if p.role == "tracked" else _HUD_BG,
        border=color,
        alpha=0.90 if p.role == "tracked" else 0.80,
        thickness=thick,
        pad_x=pad_x,
        pad_y=pad_y,
        radius=max(4, int(round(5 * scale))),
    )


def _extract_tap_value(taps: Any, key: str) -> str:
    """Format a MeasuredValue tap strictly as ``'Uncertain'`` when uncertain or None."""
    if taps is None:
        return "Uncertain"
    mv = taps.get(key) if isinstance(taps, dict) else getattr(taps, key, None)
    if mv is None:
        return "Uncertain"
    if isinstance(mv, dict):
        uncertain = bool(mv.get("uncertain", False))
        val = mv.get("value")
    else:
        uncertain = bool(getattr(mv, "uncertain", False))
        val = getattr(mv, "value", None)
    if uncertain or val is None:
        return "Uncertain"
    if isinstance(val, bool):
        return "Yes" if val else "No"
    return str(val)


def _tap_items(taps: Any, compact: bool = False) -> list[tuple[str, str]]:
    if compact:
        specs = [
            ("Z", "court_zone"),
            ("R", "runway"),
            ("W", "wing"),
            ("SZ", "strike_zone"),
            ("ROS", "return_of_serve"),
            ("RCV", "ball_received"),
            ("RES", "result"),
        ]
    else:
        specs = [
            ("ZONE", "court_zone"),
            ("RUNWAY", "runway"),
            ("WING", "wing"),
            ("STRIKE", "strike_zone"),
            ("ROS", "return_of_serve"),
            ("RECV", "ball_received"),
            ("RESULT", "result"),
        ]
    return [(label, _extract_tap_value(taps, key)) for label, key in specs]


def _hud_lines(t_s: float, taps: Any) -> list[str]:
    """Return textual HUD summary lines (preserving honest 'Uncertain' labels)."""
    lines = [_format_timestamp(t_s)]
    items = _tap_items(taps, compact=True)
    lines.append(" ".join(f"{k}:{v}" for k, v in items[:5]))
    lines.append(" ".join(f"{k}:{v}" for k, v in items[5:]))
    return lines


def _draw_top_hud(
    img: np.ndarray,
    t_s: float,
    cur_obs: BallObservation | None,
    taps: Any,
    backend_label: str | None,
    scale: float,
) -> int:
    """Draw sleek dark translucent top HUD bar. Returns its pixel height."""
    h, w = img.shape[:2]

    state_key = cur_obs.state if cur_obs is not None else ""
    state_label, state_fg, state_bg = _STATE_COLORS.get(state_key, _STATE_UNKNOWN)
    result_val = _extract_tap_value(taps, "result")
    ts_text = _format_timestamp(t_s)

    if w < 600:
        # Ultra-compact layout for narrow clips (e.g., 320x240)
        hud_h = min(46, max(34, int(round(h * 0.18))))
        bar = img.copy()
        cv2.rectangle(bar, (0, 0), (w, hud_h), _HUD_BG, -1)
        cv2.addWeighted(bar, 0.86, img, 0.14, 0, img)
        cv2.line(img, (0, hud_h), (w, hud_h), _HUD_BORDER, 1)
        cv2.rectangle(img, (0, 0), (3, hud_h), _COURT_SINGLES, -1)

        fs = 0.34
        y1 = 14
        cv2.putText(img, ts_text, (8, y1), cv2.FONT_HERSHEY_SIMPLEX, fs, _HUD_TEXT, 1, cv2.LINE_AA)
        (ts_w, _), _ = cv2.getTextSize(ts_text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        sx = 8 + ts_w + 10
        end_x, _ = _draw_badge(
            img,
            state_label,
            (sx, y1),
            font_scale=0.30,
            fg=state_fg,
            bg=state_bg,
            border=state_fg,
            dot_color=state_fg,
            alpha=0.92,
            pad_x=5,
            pad_y=2,
            radius=4,
        )
        if backend_label:
            (bw, _), _ = cv2.getTextSize(backend_label, cv2.FONT_HERSHEY_SIMPLEX, 0.30, 1)
            bx = w - bw - 14
            if bx > end_x + 8:
                _draw_badge(
                    img,
                    backend_label,
                    (bx, y1),
                    font_scale=0.30,
                    fg=_COURT_NET,
                    bg=(28, 36, 44),
                    border=_COURT_SINGLES,
                    alpha=0.88,
                    pad_x=5,
                    pad_y=2,
                    radius=4,
                )

        y2 = hud_h - 7
        res_text = f"OUTCOME: {result_val}"
        res_color = _HUD_UNCERTAIN if result_val == "Uncertain" else _HUD_TEXT
        cv2.putText(img, res_text, (8, y2), cv2.FONT_HERSHEY_SIMPLEX, 0.31, res_color, 1, cv2.LINE_AA)
        return hud_h

    # Standard / HD / 4K executive two-row translucent HUD bar
    row1_h = max(34, int(round(42 * scale)))
    row2_h = max(25, int(round(30 * scale)))
    hud_h = row1_h + row2_h
    accent_w = max(3, int(round(4 * scale)))

    bar = img.copy()
    cv2.rectangle(bar, (0, 0), (w, hud_h), _HUD_BG, -1)
    cv2.addWeighted(bar, 0.86, img, 0.14, 0, img)

    # Hairline borders & left brand accent stripe
    cv2.line(img, (accent_w, row1_h), (w, row1_h), _HUD_BORDER, 1)
    cv2.line(img, (0, hud_h), (w, hud_h), _HUD_BORDER, 1)
    cv2.rectangle(img, (0, 0), (accent_w, hud_h), _COURT_SINGLES, -1)

    pad_left = max(14, int(round(20 * scale)))
    pad_right = max(14, int(round(20 * scale)))

    # Row 1: Timestamp | State Pill | Backend Badge  ....  OUTCOME pill (right)
    fs_ts = max(0.42, 0.56 * scale)
    t_ts = 1 if fs_ts < 0.70 else 2
    (_ts_w, ts_h), _ = cv2.getTextSize(ts_text, cv2.FONT_HERSHEY_SIMPLEX, fs_ts, t_ts)
    y1 = int(round((row1_h + ts_h) * 0.5))

    x_cur = pad_left
    if w >= 1020:
        brand = "TEM"
        fs_b = max(0.38, 0.48 * scale)
        cv2.putText(img, brand, (x_cur, y1), cv2.FONT_HERSHEY_SIMPLEX, fs_b, _COURT_SINGLES, 2 if fs_b >= 0.6 else 1, cv2.LINE_AA)
        (brand_w, _), _ = cv2.getTextSize(brand, cv2.FONT_HERSHEY_SIMPLEX, fs_b, 2 if fs_b >= 0.6 else 1)
        x_cur += brand_w + max(8, int(round(12 * scale)))
        cv2.line(img, (x_cur, int(row1_h * 0.24)), (x_cur, int(row1_h * 0.76)), _HUD_BORDER, 1)
        x_cur += max(10, int(round(14 * scale)))

    cv2.putText(img, ts_text, (x_cur, y1), cv2.FONT_HERSHEY_SIMPLEX, fs_ts, _HUD_TEXT, t_ts, cv2.LINE_AA)
    x_cur += _ts_w + max(14, int(round(20 * scale)))

    # Ball state pill (OBSERVED / OCCLUDED / LOST / OUT OF FRAME)
    fs_pill = max(0.34, 0.43 * scale)
    t_pill = 1 if fs_pill < 0.65 else 2
    pill_px = max(7, int(round(10 * scale)))
    pill_py = max(3, int(round(5 * scale)))
    state_end_x, _ = _draw_badge(
        img,
        state_label,
        (x_cur, y1),
        font_scale=fs_pill,
        fg=state_fg,
        bg=state_bg,
        border=state_fg,
        dot_color=state_fg,
        alpha=0.92,
        thickness=t_pill,
        pad_x=pill_px,
        pad_y=pill_py,
        radius=max(5, int(round(7 * scale))),
    )
    x_cur = state_end_x + max(14, int(round(18 * scale)))

    # Tracker backend badge (honest: only drawn when known)
    if backend_label:
        _draw_badge(
            img,
            backend_label,
            (x_cur, y1),
            font_scale=fs_pill,
            fg=_COURT_NET,
            bg=(28, 36, 44),
            border=_COURT_SINGLES,
            alpha=0.88,
            thickness=1,
            pad_x=pill_px,
            pad_y=pill_py,
            radius=max(5, int(round(7 * scale))),
        )

    # Right-aligned outcome pill
    out_label = "OUTCOME:"
    out_val_fg = _HUD_UNCERTAIN if result_val == "Uncertain" else _EVENT_BOUNCE_OK
    out_val_text = result_val.upper() if result_val != "Uncertain" else "Uncertain"
    fs_out = max(0.34, 0.44 * scale)
    t_out = 1 if fs_out < 0.65 else 2
    (ov_w, _), _ = cv2.getTextSize(out_val_text, cv2.FONT_HERSHEY_SIMPLEX, fs_out, t_out)
    (ol_w, _), _ = cv2.getTextSize(out_label, cv2.FONT_HERSHEY_SIMPLEX, fs_out * 0.92, 1)
    vx = w - pad_right - ov_w - pill_px
    _draw_badge(
        img,
        out_val_text,
        (vx, y1),
        font_scale=fs_out,
        fg=out_val_fg,
        bg=(30, 34, 42),
        border=out_val_fg,
        alpha=0.90,
        thickness=t_out,
        pad_x=pill_px,
        pad_y=pill_py,
        radius=max(5, int(round(7 * scale))),
    )
    lx = vx - pill_px - ol_w - max(6, int(round(8 * scale)))
    if lx > x_cur + 80:
        cv2.putText(img, out_label, (lx, y1), cv2.FONT_HERSHEY_SIMPLEX, fs_out * 0.92, _HUD_MUTED, 1, cv2.LINE_AA)

    # Row 2: 7-tap summary strip (explicit "Uncertain" for any None/uncertain value)
    compact = w < 1020
    items = _tap_items(taps, compact=compact)
    fs_tap = max(0.32, 0.42 * scale)
    (_dw, tap_h), _ = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, fs_tap, 1)
    y2 = row1_h + int(round((row2_h + tap_h) * 0.5))

    x_tap = pad_left
    sep_gap = max(10, int(round(14 * scale)))
    for i, (k, v) in enumerate(items):
        k_txt = f"{k}:"
        (kw, _), _ = cv2.getTextSize(k_txt, cv2.FONT_HERSHEY_SIMPLEX, fs_tap, 1)
        (vw, _), _ = cv2.getTextSize(v, cv2.FONT_HERSHEY_SIMPLEX, fs_tap, 1)
        if x_tap + kw + vw + 4 > w - pad_right:
            break
        cv2.putText(img, k_txt, (x_tap, y2), cv2.FONT_HERSHEY_SIMPLEX, fs_tap, _HUD_MUTED, 1, cv2.LINE_AA)
        x_tap += kw + max(3, int(round(5 * scale)))
        v_col = _HUD_UNCERTAIN if v == "Uncertain" else _HUD_TEXT
        cv2.putText(img, v, (x_tap, y2), cv2.FONT_HERSHEY_SIMPLEX, fs_tap, v_col, 1, cv2.LINE_AA)
        x_tap += vw
        if i < len(items) - 1:
            sep_x = x_tap + sep_gap // 2
            if sep_x < w - pad_right - 10:
                cv2.line(img, (sep_x, row1_h + 6), (sep_x, hud_h - 6), _HUD_BORDER, 1)
            x_tap += sep_gap

    return hud_h


def draw_evidence_frame(
    frame_bgr: np.ndarray,
    frame_idx: int,
    t_s: float,
    observations: Sequence[BallObservation],
    *,
    court_cal: Any | None = None,
    player_obs: Sequence[PlayerTrackObservation] | None = None,
    bounce_events: Sequence[BallEvent] | None = None,
    taps: Any | None = None,
    tracked_player: Any | None = None,
    trail_len: int = 12,
    event_hold_frames: int = 12,
    tracker_backend: str | None = None,
) -> np.ndarray:
    """Draw occlusion-honest evidence annotations onto a copy of ``frame_bgr``."""
    del tracked_player  # Reserved for caller compatibility; bboxes come strictly from player_obs.

    img = frame_bgr.copy()
    h, w = img.shape[:2]
    scale = max(0.45, min(1.5, w / 1280.0))

    # 1) Court geometry overlay (underneath ball, players, and events)
    if court_cal is not None:
        _draw_court_overlay(img, court_cal)

    # Index observations by frame_idx for O(1) lookup
    obs_by_idx = {o.frame_idx: o for o in observations}
    cur_obs = obs_by_idx.get(frame_idx)

    # 2) Top translucent HUD bar (computes hud_h so badges below avoid overlap)
    backend_label = _resolve_backend_label(tracker_backend, cur_obs, observations)
    hud_h = _draw_top_hud(img, t_s, cur_obs, taps, backend_label, scale)

    # 3) Player bounding boxes + TRACKED PLAYER badge (only when player_obs exists)
    if player_obs:
        for p in player_obs:
            if p.frame_idx == frame_idx:
                _draw_player_overlay(img, p, scale, hud_h)

    # 4) Fading ball trajectory trail ONLY across consecutive observed frames
    # Trail is drawn only on frames where the ball is observed, so the HUD
    # state pill and the on-ball graphics can never disagree.
    if cur_obs is not None and cur_obs.state == "observed" and _is_finite_point(cur_obs.x_px, cur_obs.y_px):
        _draw_ball_trail(img, obs_by_idx, frame_idx, trail_len, scale)

    # 5) HIT / BOUNCE / NET markers
    if bounce_events:
        for ev in bounce_events:
            _draw_event_marker(img, ev, frame_idx, event_hold_frames, scale, hud_h)

    # 6) Current-frame ball marker ONLY when observed with finite coordinates
    if (
        cur_obs is not None
        and cur_obs.state == "observed"
        and _is_finite_point(cur_obs.x_px, cur_obs.y_px)
    ):
        assert cur_obs.x_px is not None and cur_obs.y_px is not None
        _draw_ball_marker(img, cur_obs.x_px, cur_obs.y_px, scale)

    return img


def _has_audio_stream(video_path: Path) -> bool:
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.returncode == 0 and "audio" in res.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def render_evidence_clip(
    clip_path: str | Path,
    out_path: str | Path,
    observations: Sequence[BallObservation],
    *,
    court_cal: Any | None = None,
    player_tracks: Sequence[PlayerTrackObservation] | None = None,
    bounce_events: Sequence[BallEvent] | None = None,
    taps: Any | None = None,
    tracked_player: Any | None = None,
    trail_len: int = 12,
    crf: int = 18,
    codec: str = "libx264",
    tracker_backend: str | None = None,
) -> Path:
    """Render full-native-resolution marked evidence MP4 (H.264 + faststart)."""
    src = Path(clip_path)
    dst = Path(out_path)
    if not src.is_file():
        raise FileNotFoundError(f"Source clip not found: {src}")

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open clip: {src}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Invalid clip dimensions for {src}: {width}x{height}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.parent / f".tmp_{uuid.uuid4().hex}_{dst.name}"

    with tempfile.TemporaryDirectory() as td:
        raw_mp4 = Path(td) / "raw_overlay.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_mp4), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to initialize OpenCV VideoWriter for {raw_mp4}")

        frame_idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                # Guarantee native resolution is preserved verbatim
                if frame.shape[1] != width or frame.shape[0] != height:
                    raise RuntimeError(
                        f"Frame size drift at idx {frame_idx}: {frame.shape[1]}x{frame.shape[0]} != {width}x{height}"
                    )
                t_s = frame_idx / fps
                marked = draw_evidence_frame(
                    frame,
                    frame_idx,
                    t_s,
                    observations,
                    court_cal=court_cal,
                    player_obs=player_tracks,
                    bounce_events=bounce_events,
                    taps=taps,
                    tracked_player=tracked_player,
                    trail_len=trail_len,
                    tracker_backend=tracker_backend,
                )
                writer.write(marked)
                frame_idx += 1
        finally:
            writer.release()
            cap.release()

        if frame_idx == 0:
            raise RuntimeError(f"Source clip contained zero readable frames: {src}")

        has_audio = _has_audio_stream(src)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(raw_mp4),
        ]
        if has_audio:
            cmd += ["-i", str(src), "-map", "0:v:0", "-map", "1:a:0", "-c:a", "aac", "-b:a", "128k"]
        else:
            cmd += ["-map", "0:v:0"]

        cmd += ["-c:v", codec]
        if codec == "libx264":
            cmd += ["-preset", "medium", "-crf", str(int(crf))]
        cmd += [
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "cfr",
            "-movflags",
            "+faststart",
            str(tmp_dst),
        ]
        try:
            subprocess.run(cmd, check=True)
        except Exception:
            if tmp_dst.exists():
                tmp_dst.unlink(missing_ok=True)
            raise

    os.replace(tmp_dst, dst)
    return dst

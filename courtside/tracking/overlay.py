"""Full-native-resolution marked evidence clip renderer.

Renders ``evidence_clips/{error_id}.mp4`` preserving exact source resolution
(no downscale, no crop) and re-encoding H.264 ``yuv420p`` + ``+faststart`` via
``ffmpeg`` for instant browser playback.

Visual honesty invariants:
- Ball dot and fading trail are drawn ONLY on frames with
  ``state == "observed"`` (and non-null ``x_px``, ``y_px``). Trail segments
  break cleanly across occlusion gaps — never bridged/interpolated!
- On ``occluded`` / ``out_of_frame`` / ``lost`` frames, NO ball dot is drawn
  and a subtle status badge (``"BALL OCCLUDED"`` / ``"BALL LOST"`` /
  ``"BALL OUT OF FRAME"``) is shown instead.
- Any uncertain / ``None`` 7-tap value is rendered as ``"—"`` in the HUD.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .ball_tracker import BallEvent, BallObservation
from .player_id import PlayerTrackObservation

# BGR colors
_BALL_DOT = (40, 235, 255)
_BALL_TRAIL = (60, 200, 240)
_COURT_LINE = (235, 225, 190)
_SERVICE_LINE = (190, 215, 235)
_BOUNCE_OK = (80, 220, 100)
_BOUNCE_UNCERTAIN = (60, 180, 255)
_NET_MARKER = (80, 90, 240)
_PLAYER_TRACKED = (80, 225, 120)
_PLAYER_OPPONENT = (220, 175, 80)
_PLAYER_UNCERTAIN = (110, 150, 255)
_BADGE_BG = (20, 20, 24)
_BADGE_TEXT = (245, 245, 245)


def _draw_badge(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    *,
    font_scale: float = 0.55,
    fg: tuple[int, int, int] = _BADGE_TEXT,
    bg: tuple[int, int, int] = _BADGE_BG,
    thickness: int = 1,
) -> tuple[int, int]:
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x, y = int(org[0]), int(org[1])
    pad_x, pad_y = 7, 5
    x1 = max(0, x - pad_x)
    y1 = max(0, y - th - pad_y)
    x2 = min(img.shape[1] - 1, x + tw + pad_x)
    y2 = min(img.shape[0] - 1, y + baseline + pad_y)
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), bg, -1)
    cv2.addWeighted(overlay, 0.72, img, 0.28, 0, img)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, fg, thickness, cv2.LINE_AA)
    return (x2, y2)


def _draw_court_overlay(img: np.ndarray, court_cal: Any, alpha: float = 0.35) -> None:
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

    # Canonical ITF dimensions (mirrors court_geom.py constants cleanly)
    cw, cl, alley, sl = 10.97, 23.77, 1.37, 5.485
    singles_lines = [
        ((alley, 0.0), (cw - alley, 0.0)),
        ((alley, cl), (cw - alley, cl)),
        ((alley, 0.0), (alley, cl)),
        ((cw - alley, 0.0), (cw - alley, cl)),
        ((alley, cl / 2.0), (cw - alley, cl / 2.0)),
    ]
    service_lines = [
        ((alley, sl), (cw - alley, sl)),
        ((alley, cl - sl), (cw - alley, cl - sl)),
        ((cw / 2.0, sl), (cw / 2.0, cl - sl)),
    ]

    layer = img.copy()
    for p0, p1 in singles_lines:
        pts = np.array([[p0, p1]], dtype=np.float64)
        proj = cv2.perspectiveTransform(pts, H_inv)[0]
        cv2.line(
            layer,
            (int(round(proj[0, 0])), int(round(proj[0, 1]))),
            (int(round(proj[1, 0])), int(round(proj[1, 1]))),
            _COURT_LINE,
            2,
            cv2.LINE_AA,
        )
    for p0, p1 in service_lines:
        pts = np.array([[p0, p1]], dtype=np.float64)
        proj = cv2.perspectiveTransform(pts, H_inv)[0]
        cv2.line(
            layer,
            (int(round(proj[0, 0])), int(round(proj[0, 1]))),
            (int(round(proj[1, 0])), int(round(proj[1, 1]))),
            _SERVICE_LINE,
            1,
            cv2.LINE_AA,
        )
    cv2.addWeighted(layer, alpha, img, 1.0 - alpha, 0, img)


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


def _extract_tap_value(taps: Any, key: str) -> str:
    """Format a MeasuredValue tap strictly as '—' when uncertain or None."""
    if taps is None:
        return "—"
    mv = taps.get(key) if isinstance(taps, dict) else getattr(taps, key, None)
    if mv is None:
        return "—"
    if isinstance(mv, dict):
        uncertain = bool(mv.get("uncertain", False))
        val = mv.get("value")
    else:
        uncertain = bool(getattr(mv, "uncertain", False))
        val = getattr(mv, "value", None)
    if uncertain or val is None:
        return "—"
    if isinstance(val, bool):
        return "Y" if val else "N"
    return str(val)


def _hud_lines(t_s: float, taps: Any) -> list[str]:
    lines = [f"t={t_s:.2f}s"]
    if taps is not None:
        zone = _extract_tap_value(taps, "court_zone")
        runway = _extract_tap_value(taps, "runway")
        wing = _extract_tap_value(taps, "wing")
        sz = _extract_tap_value(taps, "strike_zone")
        ros = _extract_tap_value(taps, "return_of_serve")
        recv = _extract_tap_value(taps, "ball_received")
        res = _extract_tap_value(taps, "result")
        lines.append(f"Z:{zone} R:{runway} W:{wing} SZ:{sz} ROS:{ros}")
        lines.append(f"Recv:{recv} Res:{res}")
    return lines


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
) -> np.ndarray:
    """Draw occlusion-honest evidence annotations onto a copy of ``frame_bgr``."""
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    scale = max(0.45, min(1.0, w / 1280.0))

    if court_cal is not None:
        _draw_court_overlay(img, court_cal)

    # Index observations by frame_idx for O(1) lookup
    obs_by_idx = {o.frame_idx: o for o in observations}
    cur_obs = obs_by_idx.get(frame_idx)

    # Ball trail ONLY on observed frames; never bridge across occluded gaps.
    trail_pts: list[tuple[int, int, int]] = []
    for k in range(max(0, frame_idx - trail_len), frame_idx + 1):
        ok = obs_by_idx.get(k)
        if ok is None or ok.state != "observed" or ok.x_px is None or ok.y_px is None:
            # Break trail chain explicitly on missing/occluded frames
            if len(trail_pts) >= 2:
                for j in range(1, len(trail_pts)):
                    cv2.line(
                        img,
                        (trail_pts[j - 1][0], trail_pts[j - 1][1]),
                        (trail_pts[j][0], trail_pts[j][1]),
                        _BALL_TRAIL,
                        max(1, int(round(2 * scale))),
                        cv2.LINE_AA,
                    )
            trail_pts.clear()
            continue
        trail_pts.append((int(round(ok.x_px)), int(round(ok.y_px)), k))
    if len(trail_pts) >= 2:
        for j in range(1, len(trail_pts)):
            cv2.line(
                img,
                (trail_pts[j - 1][0], trail_pts[j - 1][1]),
                (trail_pts[j][0], trail_pts[j][1]),
                _BALL_TRAIL,
                max(1, int(round(2 * scale))),
                cv2.LINE_AA,
            )

    # Current-frame ball marker OR honest status badge
    if (
        cur_obs is not None
        and cur_obs.state == "observed"
        and cur_obs.x_px is not None
        and cur_obs.y_px is not None
    ):
        bx, by = int(round(cur_obs.x_px)), int(round(cur_obs.y_px))
        r = max(5, int(round(9 * scale)))
        cv2.circle(img, (bx, by), r, _BALL_DOT, max(2, int(round(2 * scale))), cv2.LINE_AA)
        cv2.circle(img, (bx, by), max(2, int(round(3 * scale))), _BALL_DOT, -1, cv2.LINE_AA)
    elif cur_obs is not None:
        badge_map = {
            "occluded": "BALL OCCLUDED",
            "out_of_frame": "BALL OUT OF FRAME",
            "lost": "BALL LOST",
        }
        badge_text = badge_map.get(cur_obs.state, "BALL UNKNOWN")
        bw = max(140, int(190 * scale))
        _draw_badge(
            img,
            badge_text,
            (max(12, w - bw), int(28 * scale) + 8),
            font_scale=0.52 * scale + 0.08,
            fg=(120, 210, 255),
        )

    # Bounce / net-contact markers with uncertainty ring
    if bounce_events:
        for ev in bounce_events:
            if abs(frame_idx - ev.frame_idx) > event_hold_frames:
                continue
            ex, ey = int(round(ev.x_px)), int(round(ev.y_px))
            r = max(10, int(round(16 * scale)))
            if ev.kind == "net_contact_candidate":
                color = _NET_MARKER
                label = "NET"
            else:
                color = _BOUNCE_OK if ev.confidence >= 0.65 else _BOUNCE_UNCERTAIN
                label = "BOUNCE" if ev.confidence >= 0.65 else "BOUNCE?"
            cv2.drawMarker(img, (ex, ey), color, cv2.MARKER_CROSS, r, 2, cv2.LINE_AA)
            if ev.confidence < 0.75:
                _draw_dashed_circle(img, (ex, ey), r + 6, color, thickness=1)
            else:
                cv2.circle(img, (ex, ey), r + 2, color, 2, cv2.LINE_AA)
            _draw_badge(
                img,
                label,
                (min(w - 110, ex + r + 4), max(22, ey)),
                font_scale=0.45 * scale + 0.08,
                fg=color,
            )

    # Persistent player ID badges + foot markers
    if player_obs:
        for p in player_obs:
            if p.frame_idx != frame_idx:
                continue
            x1, y1, x2, y2 = p.bbox
            if p.role == "tracked":
                color = _PLAYER_TRACKED
            elif p.role == "opponent":
                color = _PLAYER_OPPONENT
            else:
                color = _PLAYER_UNCERTAIN
            fx, fy = int(round((x1 + x2) * 0.5)), int(round(y2))
            cv2.ellipse(
                img,
                (fx, fy),
                (max(12, int((x2 - x1) * 0.28)), max(5, int((x2 - x1) * 0.10))),
                0.0,
                0.0,
                360.0,
                color,
                2,
                cv2.LINE_AA,
            )
            label = p.label
            if not label and p.player_id:
                label = p.player_id
            elif not label:
                label = "ID ?"
            _draw_badge(
                img,
                label,
                (int(max(8, x1)), int(max(22, y1 - 6))),
                font_scale=0.48 * scale + 0.08,
                fg=color,
            )

    # Top-left HUD with explicit '—' for any None/uncertain tap
    y_cur = int(26 * scale) + 8
    for line in _hud_lines(t_s, taps):
        _draw_badge(img, line, (12, y_cur), font_scale=0.48 * scale + 0.08)
        y_cur += int(24 * scale) + 6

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

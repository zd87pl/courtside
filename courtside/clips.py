"""Unified error catalog and on-demand/batch video clip extraction.

Turns the errors already marked in ``session.json`` (technique/tactical flags,
AI-called ball-outcome errors, and poor contact quality) into a normalized list
of replayable ``ErrorEvent`` dicts and cuts short browser-safe H.264/AAC MP4
clips (default +/-3s around each error) from the source recording.

Used in two modes:
  - lazy cut-and-cache by ``courtside-ui`` on click (instant tryout on existing
    sessions, zero upfront encode, adjustable padding)
  - eager batch pre-cut by the CLI (``--error-clips`` / ``--clips-only``) or a
    worker before source cleanup
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .schema import normalize_flag_code

if TYPE_CHECKING:
    from .tenniserror_schema import ChartedErrorInput, ChartedMatchManifest, ClipTimingConfig


def _crop_filter(crop: tuple[int, int, int, int] | None) -> str:
    if not crop:
        return ""
    x, y, w, h = crop
    return f"crop={w}:{h}:{x}:{y},"

DEFAULT_PRE_S = 3.0
DEFAULT_POST_S = 3.0
MIN_PAD_S = 0.5
MAX_PAD_S = 15.0
MAX_WINDOW_S = 30.0
DEFAULT_MAX_SIDE = 1280

BAD_OUTCOMES = ("net", "out_long", "out_wide")
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}

_SEV_RANK = {"low": 1, "medium": 2, "high": 3}
_ERROR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,48}$")


class ClipError(RuntimeError):
    """Raised when a clip cannot be cut or parameters are invalid."""


class SourceMissingError(ClipError):
    """Raised when an uncached clip requires a source recording not on disk."""


def _num(x: Any) -> float | None:
    if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x):
        return float(x)
    return None


def _dget(obj: Any, key: str, default: Any = None) -> Any:
    return obj.get(key, default) if isinstance(obj, dict) else default


def clamp_pad(value: Any, default: float) -> float:
    """Parse and clamp a pre/post padding value into [MIN_PAD_S, MAX_PAD_S]."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return round(min(MAX_PAD_S, max(MIN_PAD_S, v)), 1)


def compute_window(
    t_anchor: float,
    pre_s: float = DEFAULT_PRE_S,
    post_s: float = DEFAULT_POST_S,
    video_duration_s: float = 0.0,
) -> dict[str, float]:
    """Compute a clamped [start_s, end_s] window around ``t_anchor``."""
    t_a = max(0.0, float(t_anchor))
    pre = clamp_pad(pre_s, DEFAULT_PRE_S)
    post = clamp_pad(post_s, DEFAULT_POST_S)
    start_s = max(0.0, t_a - pre)
    end_s = t_a + post
    if video_duration_s > 0:
        if t_a > video_duration_s:
            t_a = video_duration_s
            start_s = max(0.0, t_a - pre)
        end_s = min(video_duration_s, end_s)
    if end_s - start_s > MAX_WINDOW_S:
        half = MAX_WINDOW_S / 2.0
        start_s = max(0.0, t_a - half)
        end_s = start_s + MAX_WINDOW_S
        if video_duration_s > 0:
            end_s = min(video_duration_s, end_s)
    if end_s <= start_s:
        end_s = start_s + 1.0
    start_r = round(start_s, 2)
    end_r = round(end_s, 2)
    marker_offset = round(max(0.0, min(end_r - start_r, t_a - start_r)), 2)
    return {
        "pre_s": pre,
        "post_s": post,
        "start_s": start_r,
        "end_s": end_r,
        "duration_s": round(max(0.1, end_r - start_r), 2),
        "marker_offset_s": marker_offset,
    }


def clamp_range(
    start_s: float,
    end_s: float,
    video_duration_s: float = 0.0,
) -> tuple[float, float]:
    """Clamp an explicit [start_s, end_s] clip range to safe duration bounds."""
    if not (math.isfinite(start_s) and math.isfinite(end_s)):
        raise ClipError("Invalid clip timestamps.")
    s = max(0.0, float(start_s))
    e = max(s + 0.5, float(end_s))
    if video_duration_s > 0:
        if s >= video_duration_s:
            s = max(0.0, video_duration_s - 2.0)
        e = min(video_duration_s, e)
        if e <= s:
            e = min(video_duration_s, s + 0.5)
    if e - s > MAX_WINDOW_S:
        e = s + MAX_WINDOW_S
    return round(s, 2), round(e, 2)


def format_mmss(seconds: float, *, tenths: bool = False) -> str:
    """Format seconds as M:SS (or M:SS.d when tenths=True)."""
    s = max(0.0, float(seconds))
    mins = int(s // 60)
    rem = s - mins * 60
    if tenths:
        return f"{mins}:{rem:04.1f}"
    return f"{mins}:{int(rem):02d}"


def session_duration(session_doc: dict[str, Any]) -> float:
    """Best-known duration (s) of the source recording from session.json."""
    dur = _num(_dget(session_doc, "video_duration_s"))
    if dur and dur > 0:
        return dur
    mx = 0.0
    for c in _dget(session_doc, "clips") or []:
        if isinstance(c, dict):
            a = c.get("analysis")
            if isinstance(a, dict):
                e = _num(a.get("end_s"))
                if e and e > mx:
                    mx = e
    return mx


def _match_nearest(
    items: list[dict[str, Any]],
    t_s: float,
    player: str | None = None,
    tol_s: float = 0.35,
    t_key: str = "t_s",
) -> tuple[int | None, dict[str, Any] | None]:
    best_idx: int | None = None
    best_item: dict[str, Any] | None = None
    best_dt = tol_s
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        it_t = _num(item.get(t_key))
        if it_t is None:
            continue
        if player and item.get("player") and item.get("player") not in ("unknown", player):
            continue
        dt = abs(it_t - t_s)
        if dt <= best_dt:
            best_dt = dt
            best_idx = idx
            best_item = item
    return best_idx, best_item


def build_error_catalog(
    session_doc: dict[str, Any],
    *,
    pre_s: float = DEFAULT_PRE_S,
    post_s: float = DEFAULT_POST_S,
) -> list[dict[str, Any]]:
    """Build a deterministic, chronological list of replayable errors.

    Pure Python, zero model calls; works on both legacy and new session.json
    files without modifying them. One entry per erroneous stroke (merging
    multiple flags on the same stroke so a single moment is never cut twice).
    """
    if not isinstance(session_doc, dict):
        return []

    duration = session_duration(session_doc)
    moments = [m for m in (_dget(session_doc, "moments") or []) if isinstance(m, dict)]
    contact_strokes = [
        r for r in (_dget(_dget(session_doc, "contact_quality") or {}, "strokes") or [])
        if isinstance(r, dict)
    ]
    matrix_positions = [
        p for p in (_dget(_dget(session_doc, "error_matrix") or {}, "positions") or [])
        if isinstance(p, dict)
    ]

    used_ids: set[str] = set()
    used_contact: set[int] = set()
    events: list[dict[str, Any]] = []

    def _unique_id(base: str) -> str:
        eid = base
        suffix = 2
        while eid in used_ids:
            eid = f"{base}_{suffix}"
            suffix += 1
        used_ids.add(eid)
        return eid

    clips = _dget(session_doc, "clips") or []
    for pos_idx, clip in enumerate(clips):
        if not isinstance(clip, dict):
            continue
        if clip.get("status", "ok") != "ok":
            continue
        analysis = clip.get("analysis")
        if not isinstance(analysis, dict):
            continue

        clip_idx = clip.get("index")
        if not isinstance(clip_idx, int):
            clip_idx = pos_idx
        rally_start = _num(analysis.get("start_s")) or 0.0
        rally_end = _num(analysis.get("end_s")) or rally_start
        frame_dir = str(clip.get("frame_dir") or f"clip_{clip_idx:03d}")
        fps_used = _num(clip.get("fps_used")) or 0.0

        for s_idx, stroke in enumerate(analysis.get("strokes") or []):
            if not isinstance(stroke, dict):
                continue
            t_s = _num(stroke.get("t_s"))
            if t_s is None:
                continue

            player = str(stroke.get("player") or "unknown")
            stroke_type = str(stroke.get("stroke") or "unknown")
            outcome = str(stroke.get("outcome") or "unknown")
            received = str(stroke.get("received") or "unknown")
            unforced = outcome in BAD_OUTCOMES and received in ("easy", "normal")

            flags: list[dict[str, str]] = []
            for kind, field in (("technique", "technique_flags"), ("tactical", "tactical_flags")):
                for f in stroke.get(field) or []:
                    if not isinstance(f, dict):
                        continue
                    raw_code = str(f.get("code") or "").strip()
                    if not raw_code:
                        continue
                    sev = str(f.get("severity") or "low").lower()
                    if sev not in _SEV_RANK:
                        sev = "low"
                    flags.append({
                        "kind": kind,
                        "code": raw_code,
                        "canonical_code": normalize_flag_code(raw_code),
                        "severity": sev,
                        "evidence": str(f.get("evidence") or ""),
                    })
            flags.sort(key=lambda fl: -_SEV_RANK.get(fl["severity"], 1))

            c_idx, c_rec = _match_nearest(contact_strokes, t_s, player=player)
            contact_info = _dget(c_rec, "contact") or {}
            contact_quality = str(contact_info.get("quality") or "")
            contact_zone = str(contact_info.get("zone") or "")

            _, m_pos = _match_nearest(matrix_positions, t_s, player=player)
            _, mom = _match_nearest(moments, t_s, player=player)

            causes: list[str] = []
            if outcome in BAD_OUTCOMES:
                causes.append(outcome)
            if flags:
                causes.append("flag")
            if contact_quality == "poor":
                causes.append("poor_contact")

            if not causes:
                continue

            if c_idx is not None:
                used_contact.add(c_idx)

            # Effective severity combines flags, ball-outcome errors, and poor contact
            sev_rank = max((_SEV_RANK.get(fl["severity"], 1) for fl in flags), default=0)
            if outcome in BAD_OUTCOMES:
                sev_rank = max(sev_rank, 3 if unforced else 2)
            elif contact_quality == "poor":
                sev_rank = max(sev_rank, 2)
            severity = {3: "high", 2: "medium", 1: "low"}.get(sev_rank, "low")

            t_anchor = _num(_dget(mom, "contact_t_s")) if mom else None
            if t_anchor is None:
                t_anchor = t_s

            window = compute_window(t_anchor, pre_s=pre_s, post_s=post_s, video_duration_s=duration)
            eid = _unique_id(f"c{clip_idx:03d}_s{s_idx:02d}")

            mom_assets = _dget(mom, "assets") if mom else None
            events.append({
                "id": eid,
                "clip_index": clip_idx,
                "stroke_index": s_idx,
                "frame_dir": frame_dir,
                "fps_used": fps_used,
                "t_s": round(t_s, 2),
                "t_anchor": round(t_anchor, 2),
                "rally_start_s": round(rally_start, 2),
                "rally_end_s": round(rally_end, 2),
                "player": player,
                "stroke": stroke_type,
                "outcome": outcome,
                "received": received,
                "unforced": unforced,
                "severity": severity,
                "causes": causes,
                "flags": flags,
                "primary_code": (
                    flags[0]["code"] if flags
                    else (outcome if outcome in BAD_OUTCOMES else "poor_contact")
                ),
                "court_cell": str(_dget(m_pos, "cell") or ""),
                "contact_zone": contact_zone,
                "contact_quality": contact_quality,
                "moment_index": mom.get("index") if isinstance(mom, dict) and isinstance(mom.get("index"), int) else None,
                "moment_assets": dict(mom_assets) if isinstance(mom_assets, dict) else {},
                "default_window": window,
            })

    # Include any poor-contact sweep entries that did not attach to a stroke above
    for j, c_rec in enumerate(contact_strokes):
        if j in used_contact:
            continue
        contact_info = _dget(c_rec, "contact") or {}
        if contact_info.get("quality") != "poor":
            continue
        t_s = _num(c_rec.get("t_s"))
        if t_s is None:
            continue
        player = str(c_rec.get("player") or "unknown")
        _, m_pos = _match_nearest(matrix_positions, t_s, player=player)
        window = compute_window(t_s, pre_s=pre_s, post_s=post_s, video_duration_s=duration)
        eid = _unique_id(f"p{j:03d}")
        events.append({
            "id": eid,
            "clip_index": None,
            "stroke_index": None,
            "frame_dir": "",
            "fps_used": 0.0,
            "t_s": round(t_s, 2),
            "t_anchor": round(t_s, 2),
            "rally_start_s": window["start_s"],
            "rally_end_s": window["end_s"],
            "player": player,
            "stroke": str(c_rec.get("stroke") or "unknown"),
            "outcome": "unknown",
            "received": "unknown",
            "unforced": False,
            "severity": "medium",
            "causes": ["poor_contact"],
            "flags": [],
            "primary_code": "poor_contact",
            "court_cell": str(_dget(m_pos, "cell") or ""),
            "contact_zone": str(contact_info.get("zone") or ""),
            "contact_quality": "poor",
            "moment_index": None,
            "moment_assets": {},
            "default_window": window,
        })

    events.sort(key=lambda e: (e["t_s"], e["id"]))
    return events


def match_error_for_time(
    errors: list[dict[str, Any]],
    t_s: float,
    tol_s: float = 0.6,
) -> dict[str, Any] | None:
    """Find the closest error event to ``t_s`` within ``tol_s`` seconds."""
    best: dict[str, Any] | None = None
    best_dt = tol_s
    for err in errors:
        dt = min(abs(err["t_s"] - t_s), abs(err["t_anchor"] - t_s))
        if dt <= best_dt:
            best_dt = dt
            best = err
    return best


def select_errors_for_precut(
    errors: list[dict[str, Any]],
    max_clips: int = 0,
) -> list[dict[str, Any]]:
    """Select up to ``max_clips`` errors (0 = all), prioritizing highest impact.

    Preserves chronological order in the returned list.
    """
    if max_clips <= 0 or len(errors) <= max_clips:
        return list(errors)
    ranked = sorted(
        errors,
        key=lambda e: (
            1 if e.get("outcome") in BAD_OUTCOMES else 0,
            _SEV_RANK.get(str(e.get("severity") or "low"), 1),
            len(e.get("flags") or []),
            -float(e.get("t_s") or 0.0),
        ),
        reverse=True,
    )
    chosen_ids = {e["id"] for e in ranked[:max_clips]}
    return [e for e in errors if e["id"] in chosen_ids]


def resolve_source_video(
    session_dir: Path,
    session_doc: dict[str, Any],
    roots: list[Path] | None = None,
) -> Path | None:
    """Locate the full source recording on disk for a local session.

    Checks in priority order:
      1. ``session_dir / video`` (portion cut created by ``--from-ts/--to-ts``)
      2. ``session_doc["source_video"]`` (persisted on new local runs)
      3. ``session_dir.parent / video`` (default ``<stem>_courtside`` layout)
      4. matching filename inside any configured workspace root
    """
    if not isinstance(session_doc, dict):
        return None

    def _valid_video(p: Path) -> Path | None:
        try:
            rp = p.resolve()
            if rp.is_file() and rp.suffix.lower() in VIDEO_EXTS:
                return rp
        except OSError:
            return None
        return None

    raw_video = str(session_doc.get("video") or "").strip()
    video_name = Path(raw_video).name if raw_video else ""
    safe_name = bool(video_name and video_name == raw_video and video_name not in (".", ".."))

    if safe_name:
        found = _valid_video(session_dir / video_name)
        if found:
            return found

    src = session_doc.get("source_video")
    if isinstance(src, str) and src.strip():
        found = _valid_video(Path(src.strip()).expanduser())
        if found:
            return found

    if safe_name:
        found = _valid_video(session_dir.parent / video_name)
        if found:
            return found

        for root in roots or []:
            if not root.is_dir():
                continue
            found = _valid_video(root / video_name)
            if found:
                return found

    return None


def session_crop_box(session_doc: dict[str, Any]) -> tuple[int, int, int, int] | None:
    """Extract a valid (x, y, w, h) crop tuple from session.json settings, if any."""
    crop = _dget(_dget(session_doc, "settings") or {}, "crop")
    if isinstance(crop, (list, tuple)) and len(crop) == 4:
        try:
            vals = tuple(int(v) for v in crop)
            if vals[2] > 0 and vals[3] > 0 and vals[0] >= 0 and vals[1] >= 0:
                return vals  # type: ignore[return-value]
        except (TypeError, ValueError):
            pass
    return None


def cut_error_clip(
    video: Path,
    start_s: float,
    end_s: float,
    out_path: Path,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    crop: tuple[int, int, int, int] | None = None,
    timeout_s: int = 120,
    full_quality: bool = False,
    crf: int = 18,
    codec: str = "libx264",
    max_window_s: float | None = None,
) -> Path:
    """Cut a short, browser-playable H.264/AAC MP4 slice around an error.

    Re-encodes only the requested window so iPhone HEVC ``.mov`` and 4K files
    play reliably across Safari, Chrome, Firefox, and mobile WebViews.
    Writes atomically via a temporary file in ``out_path.parent``.

    When ``full_quality=True`` (TennisError Job 1 mode):
      - uses two-stage frame-accurate streaming seek (coarse ``-ss`` before
        ``-i``, fine ``-ss`` after ``-i``)
      - preserves native resolution (NO downscale, NO crop)
      - encodes with ``libx264 -preset medium -crf <crf>`` (or optional macOS
        ``h264_videotoolbox``), ``yuv420p``, ``aac 128k``, ``-fps_mode cfr``,
        and ``-movflags +faststart``.
    """
    src = video.resolve()
    if not src.is_file():
        raise SourceMissingError(f"Source video not found: {src}")

    cap = MAX_WINDOW_S if max_window_s is None else max(0.5, float(max_window_s))
    min_dur = 0.1 if full_quality else 0.5
    dur = max(min_dur, min(cap, float(end_s) - float(start_s)))
    start = max(0.0, float(start_s))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".tmp_{uuid.uuid4().hex[:10]}_{out_path.name}")

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if full_quality:
        coarse = max(0.0, start - 2.0)
        fine = max(0.0, start - coarse)
        cmd.extend(["-ss", f"{coarse:.3f}", "-i", str(src)])
        if fine > 0.0:
            cmd.extend(["-ss", f"{fine:.3f}"])
        cmd.extend(["-t", f"{dur:.3f}"])
        cmd.extend(["-map", "0:v:0", "-map", "0:a:0?"])
        if codec == "h264_videotoolbox":
            vt_q = max(1, min(100, int(round(100 - int(crf) * 1.8))))
            cmd.extend(["-c:v", "h264_videotoolbox", "-q:v", str(vt_q), "-pix_fmt", "yuv420p"])
        elif codec == "libx264":
            cmd.extend([
                "-c:v", "libx264", "-preset", "medium",
                "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
            ])
        else:
            cmd.extend(["-c:v", str(codec), "-pix_fmt", "yuv420p"])
        cmd.extend([
            "-c:a", "aac", "-b:a", "128k", "-ac", "2",
            "-fps_mode", "cfr",
            "-movflags", "+faststart",
            "-f", "mp4",
            str(tmp_path),
        ])
    else:
        vf = (
            f"{_crop_filter(crop)}"
            f"scale='min({max_side},iw)':'min({max_side},ih)'"
            f":force_original_aspect_ratio=decrease:force_divisible_by=2:flags=lanczos"
        )
        cmd.extend([
            "-ss", f"{start:.3f}",
            "-i", str(src),
            "-t", f"{dur:.3f}",
            "-map", "0:v:0", "-map", "0:a:0?",
            "-vf", vf,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-ac", "2",
            "-movflags", "+faststart",
            "-f", "mp4",
            str(tmp_path),
        ])

    try:
        subprocess.run(cmd, check=True, timeout=timeout_s, capture_output=True)
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise ClipError("ffmpeg produced an empty clip")
        os.replace(tmp_path, out_path)
        return out_path
    except subprocess.TimeoutExpired as e:
        tmp_path.unlink(missing_ok=True)
        raise ClipError("ffmpeg timed out while cutting error clip") from e
    except subprocess.CalledProcessError as e:
        tmp_path.unlink(missing_ok=True)
        stderr = (e.stderr or b"").decode(errors="replace").strip()
        raise ClipError(f"ffmpeg failed ({e.returncode}): {stderr[:240]}") from e
    except OSError as e:
        tmp_path.unlink(missing_ok=True)
        raise ClipError(f"could not run ffmpeg: {e}") from e


def _safe_clip_stem(error_id: str) -> str:
    """Validate an external manifest ``error_id`` for safe filename usage."""
    eid = (error_id or "").strip()
    if (
        not eid
        or eid in (".", "..")
        or ".." in eid
        or "/" in eid
        or "\\" in eid
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", eid)
    ):
        raise ClipError(f"Unsafe or invalid manifest error_id: {error_id!r}")
    return eid


def compute_manifest_window(
    error: ChartedErrorInput,
    video_duration_s: float,
    timing: ClipTimingConfig,
) -> tuple[float, float] | None:
    """Compute ``(start_s, end_s)`` for a charted error without clamping OOB timestamps.

    Returns ``None`` whenever ``t_contact_s`` is missing, non-finite, negative,
    or exceeds ``video_duration_s`` (when ``video_duration_s > 0``) so callers
    flag ``timestamp_out_of_range`` rather than silently shifting or clamping.
    """
    t_contact = _num(error.t_contact_s)
    if t_contact is None or t_contact < 0.0:
        return None
    if video_duration_s > 0.0 and t_contact > video_duration_s:
        return None

    t_result = _num(error.t_result_s)
    result_val = None
    if error.taps is not None and error.taps.result is not None:
        result_val = error.taps.result.value
    flight_s = timing.flight_for_result(result_val)

    start_s = max(0.0, t_contact - float(timing.pre_shot_s))
    if t_result is not None:
        if t_result < 0.0:
            return None
        anchor_end = max(t_contact, t_result)
        end_s = anchor_end + float(timing.post_result_s)
    else:
        end_s = t_contact + float(flight_s) + float(timing.post_result_s)

    if video_duration_s > 0.0:
        end_s = min(float(video_duration_s), end_s)

    max_win = float(timing.max_window_s)
    if end_s - start_s > max_win:
        end_s = start_s + max_win
        if t_contact > end_s - 0.5:
            end_s = min(video_duration_s, t_contact + 0.5) if video_duration_s > 0.0 else t_contact + 0.5
            start_s = max(0.0, end_s - max_win)

    start_r = round(start_s, 3)
    end_r = round(end_s, 3)
    if end_r <= start_r:
        return None
    return (start_r, end_r)


def ffprobe_clip_metadata(path: Path) -> dict[str, Any]:
    """Inspect a cut clip with ``ffprobe`` and return structured metadata."""
    p = Path(path)
    meta: dict[str, Any] = {
        "path": str(p),
        "ok": False,
        "duration_s": 0.0,
        "width": 0,
        "height": 0,
        "codec_name": "",
        "nb_frames": 0,
        "size_bytes": 0,
        "error": None,
    }
    if not p.is_file():
        meta["error"] = "file_missing"
        return meta
    try:
        size_bytes = p.stat().st_size
    except OSError as e:
        meta["error"] = str(e)
        return meta
    meta["size_bytes"] = size_bytes
    if size_bytes <= 0:
        meta["error"] = "empty_file"
        return meta

    try:
        proc = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries",
                "stream=width,height,codec_name,nb_frames,duration,avg_frame_rate:stream_side_data=rotation:format=duration,size",
                "-of", "json", str(p),
            ],
            capture_output=True, text=True, check=False, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        meta["error"] = f"ffprobe_failed: {e}"
        return meta

    if proc.returncode != 0:
        meta["error"] = (proc.stderr or "").strip()[:240] or f"ffprobe_exit_{proc.returncode}"
        return meta

    try:
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        if not streams:
            meta["error"] = "no_video_stream"
            return meta
        stream = streams[0]
        fmt = data.get("format") or {}

        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        rot = 0
        for sd in stream.get("side_data_list") or []:
            if "rotation" in sd:
                rot = int(sd["rotation"])
        if abs(rot) % 180 == 90:
            width, height = height, width

        dur_raw = fmt.get("duration") or stream.get("duration")
        duration_s = 0.0
        try:
            duration_s = float(dur_raw)
        except (TypeError, ValueError):
            duration_s = 0.0
        if not math.isfinite(duration_s):
            duration_s = 0.0

        nb_frames = 0
        nb_raw = stream.get("nb_frames")
        try:
            nb_frames = int(nb_raw)
        except (TypeError, ValueError):
            nb_frames = 0

        if nb_frames <= 0:
            pkt_proc = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-count_packets", "-show_entries", "stream=nb_read_packets",
                    "-of", "default=noprint_wrappers=1:nokey=1", str(p),
                ],
                capture_output=True, text=True, check=False, timeout=30,
            )
            try:
                nb_frames = int(pkt_proc.stdout.strip())
            except (TypeError, ValueError):
                nb_frames = 0

        meta["duration_s"] = round(duration_s, 4)
        meta["width"] = width
        meta["height"] = height
        meta["codec_name"] = str(stream.get("codec_name") or "")
        meta["nb_frames"] = nb_frames
        meta["ok"] = width > 0 and height > 0 and duration_s > 0.0 and nb_frames > 0
        if not meta["ok"] and not meta["error"]:
            meta["error"] = "invalid_stream_metadata"
        return meta
    except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        meta["error"] = f"ffprobe_parse_error: {e}"
        return meta


def extract_clip_thumbnail(
    clip_path: Path,
    offset_s: float,
    out_path: Path,
    *,
    max_side: int = 960,
    quality: int = 2,
) -> Path:
    """Extract a representative JPEG still directly from the cut clip MP4 itself.

    NEVER reads the full source video — guarantees by construction that the
    thumbnail matches what the viewer sees when tapping the error clip.
    Uses output-seeking (``-i clip -ss offset``) for frame-exact alignment on
    short CFR clips and atomic temp write + ``os.replace()``.
    """
    src = Path(clip_path).resolve()
    if not src.is_file() or src.stat().st_size == 0:
        raise ClipError(f"Cut clip missing or empty: {src}")

    meta = ffprobe_clip_metadata(src)
    clip_dur = meta["duration_s"] if meta.get("ok") else 0.0
    raw_off = _num(offset_s)
    off = 0.0 if raw_off is None else max(0.0, raw_off)
    if clip_dur > 0.0:
        off = min(off, max(0.0, clip_dur - 0.1))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".tmp_{uuid.uuid4().hex[:10]}_{out_path.name}")

    vf = (
        f"scale='if(gte(iw,ih),min({int(max_side)},iw),-2)'"
        f":'if(gte(iw,ih),-2,min({int(max_side)},ih))':flags=lanczos"
    )
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-ss", f"{off:.3f}",
        "-frames:v", "1",
        "-q:v", str(int(quality)),
        "-vf", vf,
        str(tmp_path),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=60, capture_output=True)
        if not tmp_path.is_file() or tmp_path.stat().st_size == 0:
            raise ClipError("ffmpeg produced an empty thumbnail")
        os.replace(tmp_path, out_path)
        return out_path
    except subprocess.TimeoutExpired as e:
        tmp_path.unlink(missing_ok=True)
        raise ClipError("ffmpeg timed out while extracting thumbnail") from e
    except subprocess.CalledProcessError as e:
        tmp_path.unlink(missing_ok=True)
        stderr = (e.stderr or b"").decode(errors="replace").strip()
        raise ClipError(f"thumbnail extraction failed ({e.returncode}): {stderr[:240]}") from e
    except OSError as e:
        tmp_path.unlink(missing_ok=True)
        raise ClipError(f"could not extract thumbnail: {e}") from e


def cut_manifest_clips(
    manifest: ChartedMatchManifest,
    source_video: Path,
    out_dir: Path,
    *,
    timing: ClipTimingConfig | None = None,
    full_quality: bool = True,
    crf: int = 18,
    codec: str = "libx264",
) -> list[dict[str, Any]]:
    """Cut one clip + thumbnail per charted error preserving exact order & count.

    Strict TennisError Job 1 invariants:
      - ``len(results) == len(manifest.errors)`` (1:1; zero drops/dedup/substitutions)
      - never silently clamps out-of-range timestamps
      - thumbnail is extracted strictly from the cut clip MP4 itself
    """
    from .frames import probe_duration, probe_resolution
    from .tenniserror_schema import ClipTimingConfig as _ClipTimingConfig

    cfg = timing if timing is not None else _ClipTimingConfig()
    out_root = Path(out_dir)
    clips_dir = out_root / "error_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    src_path = Path(source_video)
    src_exists = src_path.is_file()
    src_dur = 0.0
    src_w = 0
    src_h = 0
    if src_exists:
        try:
            src_dur = probe_duration(src_path)
        except (subprocess.CalledProcessError, OSError):
            src_dur = 0.0
        res = probe_resolution(src_path)
        if res:
            src_w, src_h = res

    results: list[dict[str, Any]] = []
    for err in manifest.errors:
        base: dict[str, Any] = {
            "error_id": err.error_id,
            "player_id": err.player_id,
            "point_index": err.point_index,
            "rally_index": err.rally_index,
            "t_contact_s": err.t_contact_s,
            "t_result_s": err.t_result_s,
            "start_s": None,
            "end_s": None,
            "expected_duration_s": None,
            "duration_s": None,
            "marker_offset_s": None,
            "thumbnail_offset_s": None,
            "clip_path": None,
            "clip_relpath": None,
            "thumbnail_path": None,
            "thumbnail_relpath": None,
            "metadata": None,
            "source_width": src_w or None,
            "source_height": src_h or None,
            "full_quality": full_quality,
            "ok": False,
            "error_reason": None,
            "error_message": "",
            "source_row_ref": err.source_row_ref,
            "taps": err.taps.model_dump(mode="json"),
        }

        if not src_exists:
            base["error_reason"] = "source_video_missing"
            base["error_message"] = f"Source video not found: {src_path}"
            results.append(base)
            continue

        if err.t_contact_s is None:
            base["error_reason"] = "timestamp_missing"
            base["error_message"] = f"Error '{err.error_id}' is missing t_contact_s"
            results.append(base)
            continue

        win = compute_manifest_window(err, src_dur, cfg)
        if win is None:
            base["error_reason"] = "timestamp_out_of_range"
            base["error_message"] = (
                f"Error '{err.error_id}' t_contact_s={err.t_contact_s} "
                f"is outside [0, {src_dur:.3f}]"
            )
            results.append(base)
            continue

        start_s, end_s = win
        expected_dur = round(end_s - start_s, 3)
        base["start_s"] = start_s
        base["end_s"] = end_s
        base["expected_duration_s"] = expected_dur
        base["marker_offset_s"] = round(max(0.0, min(expected_dur, float(err.t_contact_s) - start_s)), 3)

        try:
            stem = _safe_clip_stem(err.error_id)
        except ClipError as e:
            base["error_reason"] = "other"
            base["error_message"] = str(e)
            results.append(base)
            continue

        clip_path = clips_dir / f"{stem}.mp4"
        thumb_path = clips_dir / f"{stem}.jpg"

        try:
            cut_error_clip(
                src_path,
                start_s,
                end_s,
                clip_path,
                full_quality=full_quality,
                crf=crf,
                codec=codec,
                max_window_s=cfg.max_window_s,
            )
        except ClipError as e:
            base["error_reason"] = "ffmpeg_cut_failed"
            base["error_message"] = str(e)
            results.append(base)
            continue

        meta = ffprobe_clip_metadata(clip_path)
        clip_dur = meta["duration_s"] if meta.get("ok") else expected_dur
        thumb_off = round(max(0.0, min(max(0.0, clip_dur - 0.1), float(err.t_contact_s) - start_s)), 3)
        base["clip_path"] = str(clip_path)
        base["clip_relpath"] = f"error_clips/{clip_path.name}"
        base["metadata"] = meta
        base["duration_s"] = meta["duration_s"] if meta.get("ok") else None
        base["thumbnail_offset_s"] = thumb_off

        if not meta.get("ok"):
            base["error_reason"] = "ffmpeg_cut_failed"
            base["error_message"] = f"ffprobe validation failed: {meta.get('error')}"
            results.append(base)
            continue

        try:
            extract_clip_thumbnail(clip_path, thumb_off, thumb_path)
            base["thumbnail_path"] = str(thumb_path)
            base["thumbnail_relpath"] = f"error_clips/{thumb_path.name}"
            base["ok"] = True
        except ClipError as e:
            base["error_reason"] = "thumbnail_extraction_failed"
            base["error_message"] = str(e)

        results.append(base)

    return results


def validate_error_id(error_id: str) -> str:
    if not _ERROR_ID_RE.match(error_id):
        raise ClipError("Invalid error clip ID.")
    return error_id


class ClipCache:
    """Thread-safe lazy cut-and-cache manager for per-session error clips."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[Path, threading.Lock] = {}

    def _lock_for(self, path: Path) -> threading.Lock:
        key = path.resolve()
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    @staticmethod
    def cache_dir(session_dir: Path) -> Path:
        return session_dir / "error_clips"

    @classmethod
    def path_for_error(
        cls,
        session_dir: Path,
        error_id: str,
        pre_s: float = DEFAULT_PRE_S,
        post_s: float = DEFAULT_POST_S,
        *,
        crop: bool = False,
    ) -> Path:
        eid = validate_error_id(error_id)
        pre = clamp_pad(pre_s, DEFAULT_PRE_S)
        post = clamp_pad(post_s, DEFAULT_POST_S)
        suffix = "_crop" if crop else ""
        return cls.cache_dir(session_dir) / f"{eid}_pre{pre:.1f}_post{post:.1f}{suffix}.mp4"

    @classmethod
    def path_for_window(
        cls,
        session_dir: Path,
        start_s: float,
        end_s: float,
        *,
        crop: bool = False,
    ) -> Path:
        suffix = "_crop" if crop else ""
        return cls.cache_dir(session_dir) / f"win_{start_s:.1f}_{end_s:.1f}{suffix}.mp4"

    @classmethod
    def list_cached_names(cls, session_dir: Path) -> set[str]:
        cdir = cls.cache_dir(session_dir)
        if not cdir.is_dir():
            return set()
        try:
            return {
                p.name for p in cdir.iterdir()
                if p.is_file() and p.suffix == ".mp4" and not p.name.startswith(".tmp_")
                and p.stat().st_size > 0
            }
        except OSError:
            return set()

    def get_or_cut(
        self,
        dest_path: Path,
        source_video: Path | None,
        start_s: float,
        end_s: float,
        *,
        max_side: int = DEFAULT_MAX_SIDE,
        crop: tuple[int, int, int, int] | None = None,
    ) -> Path:
        """Return cached MP4 immediately, or serialize one ffmpeg cut on miss."""
        if dest_path.is_file():
            try:
                if dest_path.stat().st_size > 0:
                    return dest_path
            except OSError:
                pass

        with self._lock_for(dest_path):
            if dest_path.is_file():
                try:
                    if dest_path.stat().st_size > 0:
                        return dest_path
                except OSError:
                    pass
            if source_video is None or not source_video.is_file():
                raise SourceMissingError("Original source recording is not available on disk.")
            return cut_error_clip(
                source_video, start_s, end_s, dest_path, max_side=max_side, crop=crop,
            )

    def precut_errors(
        self,
        session_dir: Path,
        source_video: Path,
        errors: list[dict[str, Any]],
        *,
        pre_s: float = DEFAULT_PRE_S,
        post_s: float = DEFAULT_POST_S,
        video_duration_s: float = 0.0,
        max_side: int = DEFAULT_MAX_SIDE,
        crop: tuple[int, int, int, int] | None = None,
        max_workers: int = 3,
        log=None,
    ) -> dict[str, Path]:
        """Batch pre-cut clips for all supplied errors in parallel."""
        if not errors:
            return {}
        results: dict[str, Path] = {}
        workers = max(1, min(max_workers, len(errors)))

        def _one(err: dict[str, Any]) -> tuple[str, Path]:
            win = compute_window(
                err["t_anchor"], pre_s=pre_s, post_s=post_s, video_duration_s=video_duration_s,
            )
            dest = self.path_for_error(
                session_dir, err["id"], win["pre_s"], win["post_s"], crop=crop is not None,
            )
            path = self.get_or_cut(
                dest, source_video, win["start_s"], win["end_s"], max_side=max_side, crop=crop,
            )
            return err["id"], path

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_one, err): err for err in errors}
            for done_i, fut in enumerate(as_completed(futs), 1):
                err = futs[fut]
                try:
                    eid, path = fut.result()
                    results[eid] = path
                    if log:
                        log(f"  error clip {done_i}/{len(errors)}: {eid} (t={err['t_s']:.1f}s) -> {path.name}")
                except Exception as e:  # noqa: BLE001 - one failed clip must not kill the batch
                    if log:
                        log(f"  error clip {err['id']} failed: {e}")
        return results

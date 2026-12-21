"""TennisError "Flag, Never Substitute" clip QA validation & review workflow.

Validates every charted error row before and after clip cutting:
  - Pre-cut checks: ``source_video_missing``, ``timestamp_missing``,
    ``timestamp_out_of_range`` (NEVER clamps, shifts, or substitutes).
  - Post-cut checks: ``ffprobe`` metadata, duration within +/-0.15s, native
    source resolution when ``full_quality=True``, non-empty thumbnail extracted
    from the cut clip itself, optional non-black visual check and SSIM/MAE
    thumbnail-to-clip verification.
  - Review state transitions: automated pass -> ``"needs_review"``; human
    reviewer -> ``approve_clip()`` (``"attached"``) or ``flag_clip()``
    (``"flagged"`` with >=1 reason). Structural invariant: ``substituted=False``.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .clips import compute_manifest_window, ffprobe_clip_metadata
from .tenniserror_schema import (
    ALLOW_CLIP_DOWNLOAD_DEFAULT,
    CLIP_FLAG_REASONS,
    SCHEMA_VERSION,
    ChartedErrorInput,
    ChartedMatchManifest,
    ClipFlagReason,
    ClipQARecord,
    ClipTimingConfig,
)

DEFAULT_DURATION_TOL_S = 0.15


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _compute_ssim_mae(img_a: Any, img_b: Any) -> tuple[float, float]:
    """Compute grayscale global-window SSIM and RGB MAE between two uint8 arrays."""
    import numpy as np

    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)
    mae = float(np.mean(np.abs(a - b)))

    if a.ndim == 3:
        ga = 0.114 * a[..., 0] + 0.587 * a[..., 1] + 0.299 * a[..., 2]
        gb = 0.114 * b[..., 0] + 0.587 * b[..., 1] + 0.299 * b[..., 2]
    else:
        ga, gb = a, b

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    try:
        import cv2

        mu1 = cv2.GaussianBlur(ga, (11, 11), 1.5)
        mu2 = cv2.GaussianBlur(gb, (11, 11), 1.5)
        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2
        sigma1_sq = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu1_sq
        sigma2_sq = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu2_sq
        sigma12 = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu1_mu2
        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        ssim = float(np.mean(num / np.where(den == 0.0, 1.0, den)))
    except Exception:
        mu1 = float(np.mean(ga))
        mu2 = float(np.mean(gb))
        s1 = float(np.var(ga))
        s2 = float(np.var(gb))
        s12 = float(np.mean((ga - mu1) * (gb - mu2)))
        num = (2.0 * mu1 * mu2 + c1) * (2.0 * s12 + c2)
        den = (mu1 * mu1 + mu2 * mu2 + c1) * (s1 + s2 + c2)
        ssim = float(num / den) if den else 1.0
    return max(-1.0, min(1.0, ssim)), mae


def check_frame_visibility(
    image_path: str | Path,
    *,
    min_mean_luma: float = 5.0,
    min_std: float = 3.0,
) -> dict[str, Any]:
    """Check that a thumbnail image is decodable and not solid black/blank."""
    p = Path(image_path)
    if not p.is_file() or p.stat().st_size == 0:
        return {"ok": False, "mean_luma": None, "std_luma": None, "error": "file_missing_or_empty"}
    try:
        import cv2
        import numpy as np
    except ImportError:
        return {"ok": None, "mean_luma": None, "std_luma": None, "error": "cv2_unavailable"}

    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return {"ok": False, "mean_luma": None, "std_luma": None, "error": "decode_failed"}
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mean_l = float(np.mean(gray))
    std_l = float(np.std(gray))
    ok = mean_l >= min_mean_luma and std_l >= min_std
    return {
        "ok": ok,
        "mean_luma": round(mean_l, 2),
        "std_luma": round(std_l, 2),
        "error": None if ok else "frame_too_dark_or_flat",
    }


def verify_thumbnail_matches_clip(
    clip_path: str | Path,
    thumb_path: str | Path,
    offset_s: float,
    *,
    ssim_threshold: float = 0.90,
    max_mae: float = 25.0,
) -> dict[str, Any]:
    """Verify that ``thumb_path`` visually matches the frame in ``clip_path`` at ``offset_s``."""
    clip_p = Path(clip_path)
    thumb_p = Path(thumb_path)
    if not clip_p.is_file() or clip_p.stat().st_size == 0:
        return {"ok": False, "ssim": None, "mae": None, "error": "clip_missing"}
    if not thumb_p.is_file() or thumb_p.stat().st_size == 0:
        return {"ok": False, "ssim": None, "mae": None, "error": "thumbnail_missing"}
    try:
        import cv2
    except ImportError:
        return {"ok": None, "ssim": None, "mae": None, "error": "cv2_unavailable"}

    thumb = cv2.imread(str(thumb_p), cv2.IMREAD_COLOR)
    if thumb is None or thumb.size == 0:
        return {"ok": False, "ssim": None, "mae": None, "error": "thumbnail_decode_failed"}

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
        ref_path = Path(tf.name)
    try:
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(clip_p),
            "-ss", f"{max(0.0, float(offset_s)):.3f}",
            "-frames:v", "1",
            str(ref_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
        if proc.returncode != 0 or not ref_path.is_file() or ref_path.stat().st_size == 0:
            return {"ok": False, "ssim": None, "mae": None, "error": "ref_frame_extract_failed"}
        ref = cv2.imread(str(ref_path), cv2.IMREAD_COLOR)
        if ref is None or ref.size == 0:
            return {"ok": False, "ssim": None, "mae": None, "error": "ref_frame_decode_failed"}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"ok": False, "ssim": None, "mae": None, "error": str(e)}
    finally:
        ref_path.unlink(missing_ok=True)

    th, tw = thumb.shape[:2]
    if ref.shape[:2] != (th, tw):
        ref = cv2.resize(ref, (tw, th), interpolation=cv2.INTER_AREA)

    ssim, mae = _compute_ssim_mae(ref, thumb)
    ok = ssim >= ssim_threshold and mae <= max_mae
    return {
        "ok": ok,
        "ssim": round(ssim, 4),
        "mae": round(mae, 2),
        "error": None if ok else f"thumbnail_mismatch (ssim={ssim:.3f}, mae={mae:.1f})",
    }


def validate_pre_cut(
    error: ChartedErrorInput,
    source_video: Path | None,
    video_duration_s: float,
    timing: ClipTimingConfig | None = None,
) -> ClipQARecord | None:
    """Validate pre-cut eligibility for a charted error without clamping or substituting.

    Returns a flagged ``ClipQARecord`` if pre-cut validation fails, or ``None``
    when the row is eligible to be cut.
    """
    checks: dict[str, bool | None] = {
        "source_video_exists": None,
        "timestamp_present": None,
        "in_duration": None,
    }
    if source_video is None or not Path(source_video).is_file():
        checks["source_video_exists"] = False
        return ClipQARecord(
            status="flagged",
            reasons=["source_video_missing"],
            notes=f"Source video missing for error '{error.error_id}'",
            automated_checks=checks,
            substituted=False,
        )
    checks["source_video_exists"] = True

    if error.t_contact_s is None:
        checks["timestamp_present"] = False
        return ClipQARecord(
            status="flagged",
            reasons=["timestamp_missing"],
            notes=f"Missing t_contact_s for error '{error.error_id}'",
            automated_checks=checks,
            substituted=False,
        )
    checks["timestamp_present"] = True

    cfg = timing if timing is not None else ClipTimingConfig()
    win = compute_manifest_window(error, video_duration_s, cfg)
    if win is None:
        checks["in_duration"] = False
        return ClipQARecord(
            status="flagged",
            reasons=["timestamp_out_of_range"],
            notes=(
                f"t_contact_s={error.t_contact_s} is out of range for video duration "
                f"{video_duration_s:.3f}s (not clamped or substituted)"
            ),
            automated_checks=checks,
            substituted=False,
        )
    checks["in_duration"] = True
    return None


def validate_post_cut(
    error: ChartedErrorInput,
    cut_result: dict[str, Any],
    *,
    full_quality: bool = True,
    duration_tol_s: float = DEFAULT_DURATION_TOL_S,
    check_visual: bool = True,
    verify_thumbnail_match: bool = False,
    ssim_threshold: float = 0.90,
) -> ClipQARecord:
    """Validate a cut clip + thumbnail and produce an honest ``ClipQARecord``.

    Automated pass always transitions to ``"needs_review"`` (never auto-claims
    full human acceptance as ``"attached"``). Any failure transitions to
    ``"flagged"`` with structured reasons. ``substituted`` is always ``False``.
    """
    reasons: list[ClipFlagReason] = []
    notes_parts: list[str] = []
    checks: dict[str, bool | None] = {
        "in_duration": None,
        "ffprobe_ok": None,
        "duration_match": None,
        "resolution_match": None,
        "thumbnail_exists": None,
        "visual_non_black": None,
        "thumbnail_matches_clip": None,
        "contact_visible": None,
        "result_visible": None,
    }

    def _add_reason(r: ClipFlagReason, note: str = "") -> None:
        if r not in reasons:
            reasons.append(r)
        if note:
            notes_parts.append(note)

    pre_reason = cut_result.get("error_reason")
    clip_path_raw = cut_result.get("clip_path")
    if pre_reason in ("source_video_missing", "timestamp_missing", "timestamp_out_of_range"):
        if pre_reason == "timestamp_out_of_range":
            checks["in_duration"] = False
        _add_reason(pre_reason, str(cut_result.get("error_message") or pre_reason))
        return ClipQARecord(
            status="flagged",
            reasons=reasons,
            notes="; ".join(notes_parts),
            automated_checks=checks,
            substituted=False,
        )

    if not clip_path_raw or pre_reason == "ffmpeg_cut_failed":
        checks["ffprobe_ok"] = False
        msg = str(cut_result.get("error_message") or "ffmpeg cut failed")
        _add_reason("ffmpeg_cut_failed", msg)
        return ClipQARecord(
            status="flagged",
            reasons=reasons,
            notes="; ".join(notes_parts),
            automated_checks=checks,
            substituted=False,
        )

    checks["in_duration"] = True
    clip_path = Path(clip_path_raw)
    meta = cut_result.get("metadata")
    if not isinstance(meta, dict):
        meta = ffprobe_clip_metadata(clip_path)

    ffprobe_ok = bool(meta.get("ok")) and int(meta.get("size_bytes") or 0) > 0 and int(meta.get("nb_frames") or 0) > 0
    checks["ffprobe_ok"] = ffprobe_ok
    if not ffprobe_ok:
        _add_reason("ffmpeg_cut_failed", f"Invalid clip metadata: {meta.get('error')}")

    expected_dur = cut_result.get("expected_duration_s")
    actual_dur = meta.get("duration_s")
    if expected_dur is not None and actual_dur is not None and ffprobe_ok:
        diff = abs(float(actual_dur) - float(expected_dur))
        dur_ok = diff <= float(duration_tol_s)
        checks["duration_match"] = dur_ok
        if not dur_ok:
            _add_reason(
                "ffmpeg_cut_failed",
                f"Clip duration {float(actual_dur):.3f}s differs from expected "
                f"{float(expected_dur):.3f}s by {diff:.3f}s (tol={duration_tol_s:.2f}s)",
            )

    src_w = cut_result.get("source_width")
    src_h = cut_result.get("source_height")
    if full_quality and src_w and src_h and ffprobe_ok:
        res_ok = int(meta.get("width") or 0) == int(src_w) and int(meta.get("height") or 0) == int(src_h)
        checks["resolution_match"] = res_ok
        if not res_ok:
            _add_reason(
                "ffmpeg_cut_failed",
                f"Full-quality resolution mismatch: clip {meta.get('width')}x{meta.get('height')} "
                f"!= source {src_w}x{src_h}",
            )
    elif not full_quality:
        checks["resolution_match"] = None

    thumb_path_raw = cut_result.get("thumbnail_path")
    thumb_path = Path(thumb_path_raw) if thumb_path_raw else None
    thumb_ok = (
        thumb_path is not None
        and thumb_path.is_file()
        and thumb_path.stat().st_size > 0
    )
    checks["thumbnail_exists"] = thumb_ok
    if not thumb_ok:
        msg = str(cut_result.get("error_message") or "thumbnail missing or empty")
        _add_reason("thumbnail_extraction_failed", msg)
    else:
        if check_visual:
            vis = check_frame_visibility(thumb_path)
            checks["visual_non_black"] = vis["ok"]
            if vis["ok"] is False:
                _add_reason("contact_not_visible", str(vis.get("error") or "dark/flat thumbnail"))
        if verify_thumbnail_match and ffprobe_ok:
            off_s = float(cut_result.get("thumbnail_offset_s") or 0.0)
            match = verify_thumbnail_matches_clip(
                clip_path, thumb_path, off_s, ssim_threshold=ssim_threshold,
            )
            checks["thumbnail_matches_clip"] = match["ok"]
            if match["ok"] is False:
                _add_reason("thumbnail_extraction_failed", str(match.get("error") or "thumbnail mismatch"))

    if pre_reason == "other" and "other" not in reasons:
        _add_reason("other", str(cut_result.get("error_message") or "unexpected error"))

    status = "flagged" if reasons else "needs_review"
    return ClipQARecord(
        status=status,
        reasons=reasons,
        notes="; ".join(notes_parts),
        automated_checks=checks,
        substituted=False,
    )


def approve_clip(
    record: ClipQARecord,
    reviewed_by: str,
    notes: str = "",
) -> ClipQARecord:
    """Transition a QA record to ``"attached"`` after human verification."""
    reviewer = (reviewed_by or "").strip()
    if not reviewer:
        raise ValueError("reviewed_by must be non-empty when approving a clip")
    return ClipQARecord(
        status="attached",
        reasons=[],
        notes=notes,
        automated_checks=dict(record.automated_checks),
        reviewed_by=reviewer,
        reviewed_at=_now_utc(),
        substituted=False,
    )


def flag_clip(
    record: ClipQARecord,
    reasons: list[ClipFlagReason],
    reviewed_by: str,
    notes: str = "",
) -> ClipQARecord:
    """Transition a QA record to ``"flagged"`` with >=1 structured reason."""
    reviewer = (reviewed_by or "").strip()
    if not reviewer:
        raise ValueError("reviewed_by must be non-empty when flagging a clip")
    if not reasons:
        raise ValueError("flag_clip requires at least one ClipFlagReason")
    valid_set = set(CLIP_FLAG_REASONS)
    deduped: list[ClipFlagReason] = []
    for r in reasons:
        if r not in valid_set:
            raise ValueError(f"Unknown ClipFlagReason: {r!r}")
        if r not in deduped:
            deduped.append(r)
    return ClipQARecord(
        status="flagged",
        reasons=deduped,
        notes=notes,
        automated_checks=dict(record.automated_checks),
        reviewed_by=reviewer,
        reviewed_at=_now_utc(),
        substituted=False,
    )


def build_qa_manifest_summary(
    manifest: ChartedMatchManifest,
    qa_records: list[ClipQARecord],
) -> dict[str, Any]:
    """Summarize QA records and enforce exact ``expected_error_count`` parity."""
    if len(qa_records) != manifest.expected_error_count:
        raise ValueError(
            f"QA record count mismatch: expected {manifest.expected_error_count}, "
            f"got {len(qa_records)}"
        )

    status_counts = {"pending": 0, "attached": 0, "needs_review": 0, "flagged": 0}
    reason_counts: dict[str, int] = {}
    attached_ids: list[str] = []
    needs_review_ids: list[str] = []
    flagged_ids: list[str] = []
    zero_substitutions = True

    for idx, rec in enumerate(qa_records):
        if rec.substituted is not False:
            zero_substitutions = False
        status_counts[rec.status] = status_counts.get(rec.status, 0) + 1
        for r in rec.reasons:
            reason_counts[r] = reason_counts.get(r, 0) + 1
        eid = manifest.errors[idx].error_id if idx < len(manifest.errors) else f"idx_{idx}"
        if rec.status == "attached":
            attached_ids.append(eid)
        elif rec.status == "needs_review":
            needs_review_ids.append(eid)
        elif rec.status == "flagged":
            flagged_ids.append(eid)

    if not zero_substitutions:
        raise ValueError("Structural invariant violated: substituted must always be False")

    return {
        "schema_version": SCHEMA_VERSION,
        "match_id": manifest.match_id,
        "expected_error_count": manifest.expected_error_count,
        "actual_error_count": len(qa_records),
        "all_accounted_for": len(qa_records) == manifest.expected_error_count,
        "zero_substitutions": zero_substitutions,
        "counts": status_counts,
        "reason_counts": reason_counts,
        "attached_ids": attached_ids,
        "needs_review_ids": needs_review_ids,
        "flagged_ids": flagged_ids,
    }


def save_qa_report(
    path: str | Path,
    manifest: ChartedMatchManifest,
    entries: list[dict[str, Any]],
    *,
    allow_clip_download: bool = ALLOW_CLIP_DOWNLOAD_DEFAULT,
) -> Path:
    """Persist ``error_clips_qa.json`` atomically with integrity summary."""
    qa_records: list[ClipQARecord] = []
    for entry in entries:
        qa_raw = entry.get("qa")
        if isinstance(qa_raw, ClipQARecord):
            qa_records.append(qa_raw)
        elif isinstance(qa_raw, dict):
            qa_records.append(ClipQARecord.model_validate(qa_raw))
        else:
            qa_records.append(
                ClipQARecord(
                    status=entry.get("qa_status", "pending"),
                    reasons=list(entry.get("qa_reasons") or []),
                    notes=str(entry.get("qa_notes") or ""),
                    substituted=False,
                )
            )

    summary = build_qa_manifest_summary(manifest, qa_records)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "match_id": manifest.match_id,
        "video_filename": manifest.video_filename,
        "expected_error_count": manifest.expected_error_count,
        "allow_clip_download": bool(allow_clip_download),
        "summary": summary,
        "entries": entries,
    }

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".tmp_{uuid.uuid4().hex[:10]}_{dest.name}")
    try:
        tmp.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, dest)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def load_qa_report(path: str | Path) -> dict[str, Any]:
    """Load an ``error_clips_qa.json`` report from disk."""
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


__all__ = [
    "DEFAULT_DURATION_TOL_S",
    "approve_clip",
    "build_qa_manifest_summary",
    "check_frame_visibility",
    "flag_clip",
    "load_qa_report",
    "save_qa_report",
    "validate_post_cut",
    "validate_pre_cut",
    "verify_thumbnail_matches_clip",
]

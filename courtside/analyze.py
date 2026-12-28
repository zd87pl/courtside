"""courtside CLI - segment a session video, analyze clips with a local VLM,
and write a coaching report (Markdown + self-contained HTML).

Examples
--------
# quick plumbing check, no model load:
courtside match.mp4 --dry-run

# default run (Qwen3-VL-32B 8-bit, auto rally detection):
courtside match.mp4

# fast smoke test on the first 3 clips with the 8B model:
courtside match.mp4 --model qwen3-vl-8b --max-clips 3

# provably offline (airplane-mode demo): weights must already be cached
courtside match.mp4 --offline

# re-render reports from a previous run with ZERO model calls (instant demo):
courtside --from-dir match_courtside

# resume a crashed run, skipping clips already analyzed:
courtside match.mp4 --resume

# against a running server (mlx_vlm.server / LM Studio), with strict schema:
courtside match.mp4 --server-url http://localhost:8080/v1 --server-model Qwen/Qwen3-VL-32B-Instruct
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from . import __version__, config, report
from .fetch import fetch_video, is_url
from .frames import ClipFrames, extract_clip_frames, probe_duration, probe_resolution, require_tools
from .prompts import SYSTEM, build_clip_prompt, build_report_prompt, limitations_footer
from .report_html import write_html_report
from .schema import CANONICAL_FLAG_CODES, ClipAnalysis, clip_json_schema
from .segment import ActivityCurve, Segment, _activity_curve, detect_segments, fixed_windows, from_file
from .vlm import LocalVLM, ServerVLM, extract_json, strip_think

_FLAG_VOCAB = ", ".join(sorted(CANONICAL_FLAG_CODES))


def _log(msg: str) -> None:
    print(msg, flush=True)


def _clamp_timestamps(analysis: ClipAnalysis, seg: Segment) -> int:
    """Clamp each stroke's t_s into the clip window; return #corrections.

    Guards the classic VLM clip-relative-vs-absolute confusion, which otherwise
    poisons report citations (finding: Stroke.t_s unvalidated)."""
    fixed = 0
    lo, hi = seg.start_s, seg.end_s
    for st in analysis.strokes:
        if st.t_s < lo or st.t_s > hi:
            st.t_s = min(max(st.t_s, lo), hi)
            fixed += 1
    return fixed


def _snippet(text: str) -> str:
    """A short, readable preview of raw model output for failure logs."""
    s = (text or "").strip()
    return repr(s[:280] + (" ..." if len(s) > 280 else "")) if s else "<empty output>"


def analyze_clip(vlm, clip_frames: ClipFrames, schema: dict, max_tokens: int,
                 stream: bool = False, raw_path: Path | None = None) -> tuple[ClipAnalysis, dict]:
    seg = clip_frames.segment
    prompt = SYSTEM + "\n\n" + build_clip_prompt(
        n_frames=len(clip_frames.frames),
        start_s=seg.start_s,
        end_s=seg.end_s,
        schema=schema,
        timestamps=clip_frames.timestamps(),
        flag_vocab=_FLAG_VOCAB,
    )
    on_token = (lambda t: print(t, end="", flush=True)) if stream else None
    text, stats = vlm.generate(
        prompt, images=clip_frames.frames, max_tokens=max_tokens,
        temperature=0.0, json_schema=schema, on_token=on_token,
    )
    if stream:
        print(flush=True)
    try:
        parsed = ClipAnalysis.model_validate(extract_json(text))
    except (ValueError, ValidationError) as e:
        # surface what the model actually produced - saved to disk and logged so
        # a parse failure is diagnosable instead of opaque
        if raw_path is not None:
            try:
                raw_path.write_text(text or "")
            except OSError:
                pass
        _log(f"    ! invalid JSON ({type(e).__name__}); model said: {_snippet(text)}")
        # one repair round: keep the frames AND the schema in view so the model
        # can actually correct against them.
        repair = (
            "Your previous output was invalid JSON for the required schema.\n"
            f"Error: {e}\n\nRequired JSON schema:\n{json.dumps(schema)}\n\n"
            f"Previous output:\n{strip_think(text)[:2000]}\n\n"
            "Look at the frames again and return ONLY the corrected JSON object, nothing else."
        )
        text2, stats2 = vlm.generate(repair, images=clip_frames.frames, max_tokens=max_tokens,
                                     temperature=0.0, json_schema=schema)
        stats.wall_s += stats2.wall_s
        try:
            parsed = ClipAnalysis.model_validate(extract_json(text2))
        except (ValueError, ValidationError) as e2:
            if raw_path is not None:
                try:
                    raw_path.with_suffix(".repair.txt").write_text(text2 or "")
                except OSError:
                    pass
            raise ValueError(
                f"model did not return valid JSON after one repair "
                f"({type(e2).__name__}). repair output: {_snippet(text2)}"
            ) from e2
    # trust the pipeline's clip boundaries over the model's
    parsed.start_s, parsed.end_s = seg.start_s, seg.end_s
    n_fixed = _clamp_timestamps(parsed, seg)
    if n_fixed:
        _log(f"    clamped {n_fixed} out-of-window timestamp(s)")
    return parsed, {
        "wall_s": round(stats.wall_s, 2),
        "prompt_tokens": stats.prompt_tokens,
        "generation_tokens": stats.generation_tokens,
        "prompt_tps": round(stats.prompt_tps, 1) if stats.prompt_tps else None,
        "generation_tps": round(stats.generation_tps, 1) if stats.generation_tps else None,
        "peak_gb": round(stats.peak_gb, 2) if stats.peak_gb else None,
    }


def parse_ts(ts: str) -> float:
    """'90', '1:30', or '1:02:03' -> seconds."""
    import math
    parts = ts.strip().split(":")
    if not 1 <= len(parts) <= 3 or not all(p.strip() for p in parts):
        raise ValueError(f"bad time '{ts}' (use seconds, MM:SS, or HH:MM:SS)")
    secs = 0.0
    for i, p in enumerate(parts):
        try:
            v = float(p)
        except ValueError:
            raise ValueError(f"bad time '{ts}' (use seconds, MM:SS, or HH:MM:SS)") from None
        if not math.isfinite(v) or v < 0:
            raise ValueError(f"bad time '{ts}' (parts must be non-negative numbers)")
        if i > 0 and v >= 60:
            raise ValueError(f"bad time '{ts}' (minutes/seconds must be < 60)")
        secs = secs * 60 + v
    return secs


def cut_portion(video: Path, from_s: float, to_s: float, out_dir: Path) -> Path:
    """Fast stream-copy cut so a 5-minute test slice of a 3GB 4K file is cheap.

    -ss before -i snaps to the previous keyframe (fine for analysis); no
    re-encode means the cut takes seconds even on 4K sources.
    """
    import subprocess
    if to_s <= from_s:
        raise ValueError("--to-ts must be after --from-ts")
    src_dur = probe_duration(video)
    if src_dur and from_s >= src_dur:
        raise ValueError(
            f"--from-ts ({from_s:.0f}s) is at or past the end of the video "
            f"({src_dur:.0f}s)")
    if src_dur and to_s > src_dur:
        to_s = src_dur
    out_dir.mkdir(parents=True, exist_ok=True)
    dest = out_dir / f"portion_{int(from_s)}s_{int(to_s)}s{video.suffix or '.mp4'}"
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{from_s:.3f}", "-to", f"{to_s:.3f}", "-i", str(video),
           "-c", "copy", "-avoid_negative_ts", "make_zero", str(dest)]
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"portion cut failed (ffmpeg exit {e.returncode})") from e
    if not dest.exists() or dest.stat().st_size == 0:
        raise RuntimeError("portion cut produced no output")
    return dest


def _model_is_cached(repo: str) -> bool:
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo, local_files_only=True)
        return True
    except Exception:
        return False


def _preflight_model(repo: str, key: str, offline: bool) -> None:
    """Warn about a cold cache / insufficient RAM before spending minutes on
    segmentation + extraction (findings: silent 35GB download; no RAM pre-flight)."""
    weights = config.model_weights_gb(key)
    ram = config.total_ram_gb()
    if ram and weights and weights * 1.3 > ram:
        _log(f"  ! WARNING: {key} needs ~{weights:.0f} GB weights; this machine has "
             f"~{ram:.0f} GB RAM. Expect Metal OOM or swapping. Consider --model qwen3-vl-8b.")
    if not _model_is_cached(repo):
        size = f"~{weights:.0f} GB" if weights else "several GB"
        if offline:
            raise SystemExit(
                f"--offline set but '{repo}' is not in the local Hugging Face cache. "
                f"Pre-fetch it first: courtside --prefetch {key}"
            )
        _log(f"  ! '{repo}' is not cached; the first run will download {size} from Hugging Face.")


def _prefetch(repo: str) -> int:
    from huggingface_hub import snapshot_download
    _log(f"prefetching {repo} ...")
    snapshot_download(repo)
    _log("done - weights are cached; you can now run --offline.")
    return 0


# ---------------- report building ----------------

def _generate_markdown(vlm, analyses: list[ClipAnalysis], facts: dict, res_s: float) -> str:
    """Model pass that writes the prose coaching report (Markdown)."""
    _log("generating session report ...")
    session_dicts = [a.model_dump() for a in analyses]
    report_text, _ = vlm.generate(
        SYSTEM + "\n\n" + build_report_prompt(session_dicts, facts),
        images=None, max_tokens=2400, temperature=0.4,
    )
    return strip_think(report_text).strip() + "\n" + limitations_footer(res_s)


def _finalize_reports(out_dir: Path, session_doc: dict, markdown: str | None) -> None:
    """Persist session.json, the Markdown report, and the self-contained HTML."""
    if markdown is not None:
        (out_dir / "session_report.md").write_text(markdown)
    (out_dir / "session.json").write_text(json.dumps(session_doc, indent=2))
    html_path = write_html_report(out_dir, session_doc)
    _log(f"reports written: {out_dir / 'session_report.md'} + {html_path.name}")


def _replay(out_dir: Path) -> int:
    """Rebuild session.json + HTML from cached clip data - zero model calls."""
    doc_path = out_dir / "session.json"
    if not doc_path.exists():
        _log(f"no session.json in {out_dir} - nothing to replay")
        return 1
    session_doc = json.loads(doc_path.read_text())
    # session.json may predate the envelope format (bare list); wrap minimally.
    if isinstance(session_doc, list):
        analyses = [ClipAnalysis.model_validate(c) for c in session_doc]
        facts = report.compute_session_facts(analyses)
        session_doc = report.build_session_doc(
            version=__version__, video_name=out_dir.name, video_duration_s=0.0,
            model="(unknown)", backend="local", settings={}, created_at=None,
            run_stats={"total_tokens": None}, facts=facts,
            clips=[{"index": i, "frame_dir": f"clip_{i:03d}", "fps_used": config.DEFAULT_FPS,
                    "status": "ok", "analysis": a.model_dump()} for i, a in enumerate(analyses)],
        )
    html_path = write_html_report(out_dir, session_doc)
    _log(f"replayed {out_dir} -> {html_path} (no model loaded)")
    return 0


def _clips_only(out_dir: Path, video_override: str | None, pre_s: float, post_s: float,
                max_error_clips: int = 0) -> int:
    """Pre-cut replayable error clips for an existing session directory - zero model calls."""
    from .clips import (
        ClipCache, build_error_catalog, clamp_pad, resolve_source_video,
        select_errors_for_precut, session_duration,
    )

    doc_path = out_dir / "session.json"
    if not doc_path.is_file():
        _log(f"no session.json in {out_dir} - nothing to cut")
        return 1
    try:
        require_tools()
    except RuntimeError as e:
        _log(f"error: {e}")
        return 2

    session_doc = json.loads(doc_path.read_text())
    if not isinstance(session_doc, dict):
        _log(f"unsupported session.json format in {out_dir}")
        return 1
    source = Path(video_override).expanduser().resolve() if video_override else resolve_source_video(
        out_dir, session_doc, [out_dir.parent, Path.cwd()],
    )
    if source is None or not source.is_file():
        _log(f"error: source video not found for {out_dir} (pass the video path explicitly)")
        return 2

    pre = clamp_pad(pre_s, 3.0)
    post = clamp_pad(post_s, 3.0)
    errors = build_error_catalog(session_doc, pre_s=pre, post_s=post)
    if not errors:
        _log("no marked errors found in session.json")
        return 0
    selected = select_errors_for_precut(errors, max_error_clips)
    _log(f"cutting {len(selected)} error clip(s) (-{pre:.1f}s / +{post:.1f}s) from {source.name} ...")
    cache = ClipCache()
    results = cache.precut_errors(
        out_dir, source, selected, pre_s=pre, post_s=post,
        video_duration_s=session_duration(session_doc), log=_log,
    )
    _log(f"done: {len(results)}/{len(selected)} clips ready in {out_dir / 'error_clips'}")
    return 0 if results else 1


_REASON_CODE_TO_CLIP_FLAG: dict[str, str] = {
    "ball_occluded_at_event": "ball_occluded_at_result",
    "vlm_only_ball_occluded": "ball_occluded_at_result",
    "insufficient_observed_frames": "ball_occluded_at_result",
    "homography_unavailable_or_low_score": "result_not_visible",
    "too_close_to_line_for_monocular_cv": "result_not_visible",
    "camera_drift_detected": "result_not_visible",
    "net_contact_unverified_no_homography": "result_not_visible",
    "ambiguous_target_half": "result_not_visible",
    "bounce_on_hitter_half": "result_not_visible",
    "tracking_vlm_conflict": "multiple_errors_ambiguous",
    "ambiguous_error_type": "multiple_errors_ambiguous",
    "borderline_vlm_tiebreak_unresolved": "multiple_errors_ambiguous",
    "player_identity_uncertain": "wrong_player",
}


def _decision_to_qa_flags(decision_dict: dict) -> tuple[list[str], str]:
    """Map ErrorDecision reason_codes cleanly to valid CLIP_FLAG_REASONS + QA note."""
    codes = [str(c) for c in (decision_dict.get("reason_codes") or []) if c]
    if not codes and decision_dict.get("primary_reason"):
        codes = [str(decision_dict["primary_reason"])]
    mapped: list[str] = []
    for code in codes:
        flag = _REASON_CODE_TO_CLIP_FLAG.get(code, "other")
        if flag not in mapped:
            mapped.append(flag)
    if not mapped:
        mapped = ["other"]
    dec_label = str(decision_dict.get("decision") or "uncertain")
    note = f"error_verification:{dec_label} ({', '.join(codes) if codes else 'unspecified'})"
    return mapped, note


def verify_session_errors(
    out_dir: Path,
    analyses: list[ClipAnalysis],
    session_doc: dict,
    *,
    ball_events: list | None = None,
    kinematic_stops: list | None = None,
    ball_observations: list | None = None,
    serve_rows: list | None = None,
    court_cal=None,
    drift_ok: bool | None = None,
    target_half=None,
    bounce_clearances=None,
    bounce_calls=None,
    rally_continuations=None,
    contact_infos=None,
    player_identities=None,
    point_contexts=None,
    decision_model_path: Path | str | None = None,
    decision_model=None,
    vlm=None,
    frames_by_candidate: dict | None = None,
    clip_frames_map: dict | None = None,
    dedupe_window_s: float = 0.5,
    match_tol_s: float = 0.5,
    low_fps: bool = False,
) -> dict:
    """Run opt-in Stage 1 + Stage 2 error verification for autonomous VLM mode.

    Writes ``<out_dir>/error_decisions.json``, sets ``session_doc["error_verification"]``,
    annotates matched ``session_doc["errors"]`` entries with optional verification
    fields, and appends tracking-confirmed errors VLM missed.
    """
    from .tracking.error_decision import (
        MODEL_SCHEMA_VERSION,
        DecisionModelConfig,
        decide_errors,
        default_decision_model,
    )
    from .vlm import verify_candidate_with_vlm

    if decision_model is not None:
        cfg = decision_model.validate()
    elif decision_model_path is not None:
        cfg = DecisionModelConfig.load_json(decision_model_path)
    else:
        cfg = default_decision_model()

    vlm_strokes: list[dict] = []
    for analysis in analyses:
        for st in analysis.strokes:
            vlm_strokes.append(st.model_dump() if hasattr(st, "model_dump") else dict(st))

    clips_meta = session_doc.get("clips") if isinstance(session_doc.get("clips"), list) else []

    def _frames_for_candidate(candidate) -> list | None:
        if frames_by_candidate and candidate.candidate_id in frames_by_candidate:
            return list(frames_by_candidate[candidate.candidate_id])
        if clip_frames_map:
            for c_meta in clips_meta:
                c_idx = c_meta.get("index")
                c_an = c_meta.get("analysis") if isinstance(c_meta, dict) else None
                if c_idx in clip_frames_map and isinstance(c_an, dict):
                    lo = c_an.get("start_s")
                    hi = c_an.get("end_s")
                    if lo is not None and hi is not None and float(lo) <= candidate.t_event_s <= float(hi):
                        return list(clip_frames_map[c_idx])
        return None

    def _tiebreaker(candidate, evidence, raw_p: float):
        burst = _frames_for_candidate(candidate)
        if not burst:
            return None
        info = {
            "candidate_id": candidate.candidate_id,
            "t_event_s": round(float(candidate.t_event_s), 3),
            "proposed_result": candidate.proposed_result,
            "raw_probability": round(float(raw_p), 4),
            "observed_coverage": round(float(evidence.observed_coverage), 3),
            "bounce_result_hint": evidence.bounce_result_hint,
            "is_net_event": bool(evidence.is_net_event),
        }
        resp = verify_candidate_with_vlm(vlm, burst, info, max_frames=8)
        if resp is None:
            return None
        if resp.get("rally_continued") is True:
            return {"rally_continued": True, "reason": resp.get("reason") or "vlm_rally_continued"}
        verdict = resp.get("verdict")
        conf = float(resp.get("confidence", 0.5))
        if verdict == "error":
            return {"delta": 0.12 * conf, "reason": resp.get("reason") or "vlm_error"}
        if verdict == "non_error":
            return {"delta": -0.12 * conf, "reason": resp.get("reason") or "vlm_non_error"}
        return None

    decisions = decide_errors(
        ball_events=ball_events,
        kinematic_stops=kinematic_stops,
        vlm_strokes=vlm_strokes,
        serve_rows=serve_rows,
        ball_observations=ball_observations,
        court_cal=court_cal,
        drift_ok=drift_ok,
        target_half=target_half,
        bounce_clearances=bounce_clearances,
        bounce_calls=bounce_calls,
        rally_continuations=rally_continuations,
        contact_infos=contact_infos,
        player_identities=player_identities,
        point_contexts=point_contexts,
        model=cfg,
        vlm_tiebreaker=_tiebreaker if vlm is not None else None,
        vlm_available=(vlm is not None),
        dedupe_window_s=dedupe_window_s,
        low_fps=low_fps,
    )
    decision_dicts = [d.to_dict() for d in decisions]

    counts = {
        "total": len(decision_dicts),
        "confirmed_error": sum(1 for d in decision_dicts if d["decision"] == "confirmed_error"),
        "rejected_non_error": sum(1 for d in decision_dicts if d["decision"] == "rejected_non_error"),
        "uncertain": sum(1 for d in decision_dicts if d["decision"] == "uncertain"),
    }
    payload = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_version": cfg.model_version,
        "counts": counts,
        "decisions": decision_dicts,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    decisions_path = out_dir / "error_decisions.json"
    decisions_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    # Annotate matching session errors[] entries and append tracking-confirmed misses.
    err_list = list(session_doc.get("errors") or [])
    used_err_idxs: set[int] = set()
    added_count = 0

    for dec in decision_dicts:
        dec_times = [
            float(dec[k]) for k in ("t_event_s", "t_contact_s") if dec.get(k) is not None
        ]
        best_idx: int | None = None
        best_dt = float("inf")
        for idx, entry in enumerate(err_list):
            if idx in used_err_idxs:
                continue
            entry_t = entry.get("t_s")
            if entry_t is None:
                continue
            for dt_ref in dec_times:
                dt = abs(float(entry_t) - dt_ref)
                if dt <= match_tol_s and dt < best_dt:
                    best_dt = dt
                    best_idx = idx

        if best_idx is not None:
            used_err_idxs.add(best_idx)
            err_list[best_idx]["decision"] = dec["decision"]
            err_list[best_idx]["decision_confidence"] = dec["confidence"]
            err_list[best_idx]["reason_codes"] = list(dec["reason_codes"])
            err_list[best_idx]["verification_sources"] = list(dec["stage1_sources"])
        elif dec["decision"] == "confirmed_error":
            err_list.append(
                {
                    "id": dec["candidate_id"],
                    "t_s": dec["t_event_s"],
                    "result": dec["result"],
                    "outcome": dec["result"],
                    "decision": dec["decision"],
                    "decision_confidence": dec["confidence"],
                    "reason_codes": list(dec["reason_codes"]),
                    "verification_sources": list(dec["stage1_sources"]),
                    "source": "error_verification",
                }
            )
            used_err_idxs.add(len(err_list) - 1)
            added_count += 1

    if err_list:
        session_doc["errors"] = err_list
    summary = {
        "schema_version": MODEL_SCHEMA_VERSION,
        "model_version": cfg.model_version,
        "decisions_relpath": "error_decisions.json",
        "counts": counts,
        "tracking_only_added": added_count,
    }
    session_doc["error_verification"] = summary
    return payload


def _attach_chart(
    video: Path,
    manifest_path: Path,
    out_dir: Path,
    *,
    full_quality: bool = True,
    gpu_track: bool = False,
    pre_shot_s: float | None = None,
    post_result_s: float | None = None,
    flight_s: float | None = None,
    allow_clip_download: bool = False,
    device: str = "auto",
    ball_model: Path | None = None,
    decision_model_path: Path | None = None,
    player_name: str | None = None,
    tracked_shirt: str | None = None,
    player_shorts: str | None = None,
    player_headwear: str | None = None,
    tracked_hand: str | None = None,
    match_date: str | None = None,
    opponent_shirt: str | None = None,
    opponent_headwear: str | None = None,
    opponent_name: str | None = None,
    clip_crf: int = 18,
    clip_codec: str = "libx264",
    eval_ground_truth: Path | None = None,
) -> int:
    """TennisError Job 1 (+ optional Job 2) chart-attach pipeline.

    Short-circuits completely BEFORE ``segment.py`` and any VLM calls:
    zero OpenRouter / local VLM model load or API key required.
    """
    from .chart_ingest import load_manifest, validate_manifest_integrity
    from .clip_qa import build_qa_manifest_summary, save_qa_report, validate_post_cut
    from .clips import cut_manifest_clips
    from .tenniserror_schema import (
        CLIP_FLIGHT_FALLBACK_S,
        CLIP_POST_RESULT_S,
        CLIP_PRE_SHOT_S,
        ClipTimingConfig,
        PlayerIdentificationError,
        TrackedPlayerProfile,
        validate_singles_player_identification,
    )

    if not manifest_path.is_file():
        _log(f"error: manifest not found: {manifest_path}")
        return 2

    tracked_player: TrackedPlayerProfile | None = None
    if manifest_path.suffix.lower() == ".csv":
        if not tracked_shirt or not tracked_hand:
            _log(
                "error: CSV manifests require explicit --player-shirt/--tracked-shirt "
                "and --handedness/--tracked-hand (handedness is never defaulted)"
            )
            return 2
        try:
            tracked_player = TrackedPlayerProfile(
                player_id="tracked_player",
                player_name=player_name,
                shirt_color=tracked_shirt,
                shorts_color=player_shorts,
                headwear=player_headwear,
                handedness=tracked_hand,
                match_date=match_date,
                opponent_shirt_color=opponent_shirt,
                opponent_headwear=opponent_headwear,
                opponent_name=opponent_name,
            )
        except Exception as e:
            _log(f"error: invalid player identification for CSV manifest: {e}")
            return 2

    try:
        manifest = load_manifest(
            manifest_path,
            match_id=video.stem,
            video_filename=video.name,
            tracked_player=tracked_player,
        )
    except Exception as e:
        _log(f"error: failed to load manifest {manifest_path}: {e}")
        return 2

    if any((
        player_name,
        tracked_shirt,
        player_shorts,
        player_headwear,
        tracked_hand,
        match_date,
        opponent_shirt,
        opponent_headwear,
        opponent_name,
    )):
        tp_data = manifest.tracked_player.model_dump()
        tp_data.pop("opponent", None)
        if player_name:
            tp_data["player_name"] = player_name
            tp_data["display_name"] = player_name
        if tracked_shirt:
            tp_data["shirt_color"] = tracked_shirt
        if player_shorts:
            tp_data["shorts_color"] = player_shorts
        if player_headwear:
            tp_data["headwear"] = player_headwear
        if tracked_hand:
            tp_data["handedness"] = tracked_hand
        if match_date:
            tp_data["match_date"] = match_date
        if opponent_shirt:
            tp_data["opponent_shirt_color"] = opponent_shirt
        if opponent_headwear:
            tp_data["opponent_headwear"] = opponent_headwear
        if opponent_name:
            tp_data["opponent_name"] = opponent_name
        try:
            manifest = manifest.model_copy(
                update={"tracked_player": TrackedPlayerProfile.model_validate(tp_data)}
            )
        except Exception as e:
            _log(f"error: invalid player identification override: {e}")
            return 2

    if gpu_track:
        try:
            validated_id = validate_singles_player_identification(manifest)
            manifest = manifest.model_copy(update={"player_identification": validated_id})
        except PlayerIdentificationError as e:
            _log(f"error: {e}")
            return 2

    duration = probe_duration(video)
    src_res = probe_resolution(video)
    integrity_issues = validate_manifest_integrity(manifest, video_duration_s=duration if duration > 0 else None)
    if integrity_issues:
        _log(f"  ! manifest integrity notes ({len(integrity_issues)}):")
        for issue in integrity_issues[:10]:
            _log(f"    - {issue}")
        if len(integrity_issues) > 10:
            _log(f"    ... (+{len(integrity_issues) - 10} more)")

    timing = ClipTimingConfig(
        pre_shot_s=CLIP_PRE_SHOT_S if pre_shot_s is None else max(0.0, float(pre_shot_s)),
        post_result_s=CLIP_POST_RESULT_S if post_result_s is None else max(0.0, float(post_result_s)),
        fallback_flight_s=CLIP_FLIGHT_FALLBACK_S if flight_s is None else max(0.0, float(flight_s)),
    )

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    # Persist immutable copy of the input manifest for audit trail.
    (out_dir / "chart_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )

    _log(
        f"chart attach: match={manifest.match_id} expected_errors={manifest.expected_error_count} "
        f"full_quality={full_quality} (pre={timing.pre_shot_s:.1f}s, "
        f"flight={timing.fallback_flight_s:.1f}s, post={timing.post_result_s:.1f}s)"
    )

    cut_results = cut_manifest_clips(
        manifest,
        video,
        out_dir,
        timing=timing,
        full_quality=full_quality,
        crf=clip_crf,
        codec=clip_codec,
    )

    entries: list[dict] = []
    qa_records = []
    for err, res in zip(manifest.errors, cut_results):
        qa = validate_post_cut(
            err,
            res,
            full_quality=full_quality,
            check_visual=True,
        )
        qa_records.append(qa)
        meta = res.get("metadata") if isinstance(res.get("metadata"), dict) else {}
        clip_rel = res.get("clip_relpath")
        thumb_rel = res.get("thumbnail_relpath")
        entry = {
            "error_id": err.error_id,
            "id": err.error_id,
            "player_id": err.player_id,
            "point_index": err.point_index,
            "rally_index": err.rally_index,
            "t_contact_s": err.t_contact_s,
            "t_result_s": err.t_result_s,
            "start_s": res.get("start_s"),
            "end_s": res.get("end_s"),
            "expected_duration_s": res.get("expected_duration_s"),
            "duration_s": res.get("duration_s"),
            "marker_offset_s": res.get("marker_offset_s"),
            "thumbnail_offset_s": res.get("thumbnail_offset_s"),
            "clip_relpath": clip_rel,
            "thumbnail_relpath": thumb_rel,
            "evidence_clip_relpath": None,
            "tracking_relpath": None,
            "clip_url": clip_rel,
            "thumbnail_url": thumb_rel,
            "evidence_clip_url": None,
            "width": meta.get("width") or None,
            "height": meta.get("height") or None,
            "source_width": res.get("source_width"),
            "source_height": res.get("source_height"),
            "size_bytes": meta.get("size_bytes") or None,
            "codec_name": meta.get("codec_name") or None,
            "nb_frames": meta.get("nb_frames") or None,
            "metadata": meta or None,
            "full_quality": full_quality,
            "source_row_ref": err.source_row_ref,
            "taps": res.get("taps"),
            "qa": qa.model_dump(mode="json"),
            "qa_status": qa.status,
            "qa_reasons": list(qa.reasons),
            "qa_notes": qa.notes,
            "substituted": False,
            "download_allowed": bool(allow_clip_download),
        }
        entries.append(entry)

    # Optional Job 2 GPU tracking (never required for Job 1 chart_attach).
    if gpu_track:
        _log(f"running GPU tracking (device={device}) ...")
        try:
            from .tracking import run_gpu_tracking

            track_kwargs: dict = {"device": device, "model_weights": ball_model}
            if decision_model_path is not None:
                track_kwargs["decision_model_path"] = decision_model_path
            run_gpu_tracking(manifest, video, out_dir, **track_kwargs)
        except Exception as e:
            _log(f"  ! GPU tracking failed ({type(e).__name__}: {e}) - continuing with Job 1 outputs")
        else:
            for idx, entry in enumerate(entries):
                eid = entry["error_id"]
                ev_path = out_dir / "evidence_clips" / f"{eid}.mp4"
                tr_path = out_dir / "tracking" / f"{eid}.json"
                if ev_path.is_file() and ev_path.stat().st_size > 0:
                    entry["evidence_clip_relpath"] = f"evidence_clips/{eid}.mp4"
                    entry["evidence_clip_url"] = f"evidence_clips/{eid}.mp4"
                if tr_path.is_file() and tr_path.stat().st_size > 0:
                    entry["tracking_relpath"] = f"tracking/{eid}.json"
                    try:
                        tr_doc = json.loads(tr_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if not isinstance(tr_doc, dict):
                        continue
                    if isinstance(tr_doc.get("measured_taps"), dict):
                        entry["tracking_measured_taps"] = tr_doc["measured_taps"]
                    dec = tr_doc.get("error_decision")
                    if isinstance(dec, dict):
                        entry["error_decision"] = dec
                        if dec.get("decision") in ("rejected_non_error", "uncertain"):
                            mapped_reasons, note = _decision_to_qa_flags(dec)
                            cur_reasons = list(entry.get("qa_reasons") or [])
                            for r in mapped_reasons:
                                if r not in cur_reasons:
                                    cur_reasons.append(r)
                            cur_notes = entry.get("qa_notes")
                            merged_notes = f"{cur_notes}; {note}" if cur_notes else note
                            entry["qa_reasons"] = cur_reasons
                            entry["qa_notes"] = merged_notes
                            entry["substituted"] = False
                            qa_rec = qa_records[idx].model_copy(
                                update={
                                    "reasons": cur_reasons,
                                    "notes": merged_notes,
                                    "substituted": False,
                                }
                            )
                            qa_records[idx] = qa_rec
                            entry["qa"] = qa_rec.model_dump(mode="json")

    qa_path = save_qa_report(
        out_dir / "error_clips_qa.json",
        manifest,
        entries,
        allow_clip_download=allow_clip_download,
    )
    qa_summary = build_qa_manifest_summary(manifest, qa_records)
    qa_payload = json.loads(qa_path.read_text(encoding="utf-8"))

    total_wall_s = time.perf_counter() - t0
    session_doc = {
        "courtside_version": __version__,
        "mode": "chart_attach",
        "video": video.name,
        "video_duration_s": round(duration, 3) if duration else 0.0,
        "model": "none (chart_attach)",
        "backend": "chart_attach",
        "on_device": True,
        "settings": {
            "full_quality": full_quality,
            "gpu_track": gpu_track,
            "device": device,
            "clip_crf": clip_crf,
            "clip_codec": clip_codec,
            "clip_timing": timing.model_dump(mode="json"),
            "allow_clip_download": bool(allow_clip_download),
            "source_width": src_res[0] if src_res else None,
            "source_height": src_res[1] if src_res else None,
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_stats": {
            "total_tokens": 0,
            "total_wall_s": round(total_wall_s, 2),
            "video_duration_s": round(duration, 3) if duration else 0.0,
            "realtime_factor": round(duration / total_wall_s, 2) if (duration and total_wall_s > 0) else None,
            "cloud_equiv_usd": 0.0,
            "on_device_usd": 0.0,
            "bytes_uploaded": 0,
            "clips_ok": qa_summary["counts"]["needs_review"] + qa_summary["counts"]["attached"],
            "clips_failed": qa_summary["counts"]["flagged"],
        },
        "facts": {
            "total_strokes": 0,
            "clips_analyzed": 0,
            "expected_error_count": manifest.expected_error_count,
            "qa_summary": qa_summary,
        },
        "clips": [],
        "allow_clip_download": bool(allow_clip_download),
        "tenniserror_manifest": manifest.model_dump(mode="json"),
        "error_clips": entries,
        "error_clips_qa": qa_payload,
        "tenniserror_rows": entries,
    }
    if not os.environ.get("COURTSIDE_JOB_ID"):
        session_doc["source_video"] = str(video)

    (out_dir / "session.json").write_text(json.dumps(session_doc, indent=2, default=str), encoding="utf-8")

    # Optional acceptance evaluation against manual ground truth.
    if eval_ground_truth is not None:
        try:
            from .eval_harness import evaluate_acceptance, generate_qa_checklist_html

            gt_manifest = load_manifest(
                eval_ground_truth,
                match_id=manifest.match_id,
                video_filename=video.name,
                tracked_player=manifest.tracked_player,
            )
            eval_report = evaluate_acceptance(
                gt_manifest,
                out_dir,
                src_width=src_res[0] if src_res else None,
                src_height=src_res[1] if src_res else None,
            )
            (out_dir / "eval_report.json").write_text(
                json.dumps(eval_report, indent=2, default=str), encoding="utf-8"
            )
            generate_qa_checklist_html(eval_report, gt_manifest, out_dir / "eval_qa.html")
            _log(f"eval report written: {out_dir / 'eval_report.json'} + eval_qa.html")
        except Exception as e:
            _log(f"  ! eval harness failed ({type(e).__name__}: {e})")

    try:
        html_path = write_html_report(out_dir, session_doc)
        _log(f"report written: {html_path.name}")
    except Exception as e:
        _log(f"  ! report.html render warning ({type(e).__name__}: {e})")

    counts = qa_summary["counts"]
    _log(
        f"done (chart_attach): {manifest.expected_error_count}/{manifest.expected_error_count} errors "
        f"(needs_review={counts['needs_review']}, attached={counts['attached']}, flagged={counts['flagged']}) "
        f"-> {out_dir}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="courtside", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", nargs="?",
                   help="local video file, or a YouTube/any yt-dlp-supported URL")
    p.add_argument("--model", default=config.DEFAULT_MODEL_KEY,
                   help=f"registry key or HF repo/local path (default: {config.DEFAULT_MODEL_KEY}; "
                        f"keys: {', '.join(config.MODELS)})")
    p.add_argument("--segment", choices=["auto", "fixed", "file"], default="auto")
    p.add_argument("--window", type=float, default=20.0, help="window seconds for --segment fixed")
    p.add_argument("--segments-file", type=Path, help="JSON segments for --segment file")
    p.add_argument("--fps", type=float, default=config.DEFAULT_FPS)
    p.add_argument("--max-frames", type=int, default=config.DEFAULT_MAX_FRAMES)
    p.add_argument("--max-side", type=int, default=None,
                   help=f"long-side pixels for model frames (default {config.DEFAULT_MAX_SIDE}; "
                        "auto-raised to 1008 for 4K-class sources)")
    p.add_argument("--crop", choices=("auto", "off"), default="auto",
                   help="auto-zoom analysis to the detected active court region "
                        "of high-res footage (default: auto)")
    p.add_argument("--max-clips", type=int, default=0, help="limit clips (0 = all)")
    # generation CAP, not spend: long rally clips carry 8-12 strokes of JSON
    # and overflowed the old 1400 cap mid-object (finding: truncated JSON on
    # long clips); short outputs still bill only what they generate
    p.add_argument("--max-tokens", type=int, default=2600)
    p.add_argument("--kv-bits", type=int, default=None, help="KV cache quantization bits (e.g. 4 or 8)")
    p.add_argument("--out", type=Path, default=None, help="output dir (default: <video>_courtside)")
    p.add_argument("--dry-run", action="store_true", help="segment + extract frames only, no model")
    p.add_argument("--resume", action="store_true", help="skip clips whose clip_NNN.json already exists")
    p.add_argument("--from-dir", type=Path, default=None,
                   help="re-render reports from a previous run dir (no model)")
    p.add_argument("--clips-only", type=Path, default=None, metavar="DIR",
                   help="pre-cut +/- error replay clips for an existing session dir (no model)")
    p.add_argument("--error-clips", action="store_true",
                   help="pre-cut +/- replay MP4 clips for every marked error into error_clips/")
    p.add_argument("--clip-pre", "--pre-pad", dest="clip_pre", type=float, default=None, metavar="SEC",
                   help="seconds before each error in replay clips (default: 3.0 legacy / 2.0 chart_attach)")
    p.add_argument("--clip-post", type=float, default=3.0, metavar="SEC",
                   help="seconds after each error in legacy VLM replay clips (default: 3.0)")
    p.add_argument("--attach-chart", type=Path, default=None, metavar="MANIFEST",
                   help="TennisError Job 1: attach an external charted-error manifest (JSON/CSV), bypassing VLM")
    p.add_argument("--full-quality", action="store_true",
                   help="cut native-resolution, uncropped H.264/AAC CRF-18 error clips")
    p.add_argument("--clip-crf", type=int, default=18, metavar="CRF",
                   help="x264 CRF for --full-quality clips (default: 18)")
    p.add_argument("--clip-codec", default="libx264", metavar="CODEC",
                   help="video encoder for --full-quality clips (default: libx264; macOS: h264_videotoolbox)")
    p.add_argument("--clip-post-result", "--post-pad", dest="clip_post_result", type=float, default=None, metavar="SEC",
                   help="seconds to hold after bounce/net result in --attach-chart clips (default: 1.5)")
    p.add_argument("--clip-flight", type=float, default=None, metavar="SEC",
                   help="fallback ball-flight seconds when t_result_s is omitted (default: 1.8)")
    dl_group = p.add_mutually_exclusive_group()
    dl_group.add_argument("--allow-clip-download", "--allow-download", dest="allow_clip_download",
                          action="store_true", default=False,
                          help="allow clip file downloads in report/UI (default: report-only playback)")
    dl_group.add_argument("--no-download", dest="allow_clip_download",
                          action="store_false",
                          help="disallow clip file downloads (report-only playback, default)")
    p.add_argument("--gpu-track", action="store_true",
                   help="TennisError Job 2: run GPU ball/court/player tracking after chart attach")
    p.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto",
                   help="compute device for --gpu-track (default: auto)")
    p.add_argument("--ball-model", type=Path, default=None, metavar="ONNX",
                   help="TrackNetV4 ONNX model weights for --gpu-track "
                        "(overrides $COURTSIDE_TRACKNET_ONNX / $COURTSIDE_TRACKNET_WEIGHTS / auto-discovery)")
    p.add_argument("--verify-errors", action="store_true", default=False,
                   help="opt-in Stage 1 + Stage 2 error verification in autonomous VLM mode")
    p.add_argument("--decision-model", type=Path, default=None, metavar="JSON",
                   help="calibrated JSON decision model config for error verification")
    p.add_argument("--player-name", default=None, metavar="NAME",
                   help="tracked player full name (TEM Singles Player Identification)")
    p.add_argument("--tracked-shirt", "--player-shirt", dest="tracked_shirt", default=None, metavar="COLOR",
                   help="tracked player shirt colour from 11-colour TEM palette")
    p.add_argument("--player-shorts", default=None, metavar="COLOR",
                   help="tracked player shorts/skirt colour from 11-colour TEM palette")
    p.add_argument("--player-headwear", default=None, metavar="HEADWEAR",
                   help="tracked player headwear (11-colour TEM palette or 'no hat')")
    p.add_argument("--tracked-hand", "--player-hand", "--handedness", dest="tracked_hand",
                   choices=("left", "right"), default=None,
                   help="tracked player handedness (left/right; never defaulted)")
    p.add_argument("--match-date", default=None, metavar="DATE",
                   help="optional match date (e.g. 2026-12-21)")
    p.add_argument("--opponent-shirt", default=None, metavar="COLOR",
                   help="opponent shirt colour from 11-colour TEM palette")
    p.add_argument("--opponent-headwear", default=None, metavar="HEADWEAR",
                   help="opponent headwear (11-colour TEM palette or 'no hat')")
    p.add_argument("--opponent-name", default=None, metavar="NAME",
                   help="optional opponent name (used to title opponent weaknesses & game plan)")
    p.add_argument("--eval-ground-truth", type=Path, default=None, metavar="MANIFEST",
                   help="run acceptance eval harness against a ground-truth manifest")
    p.add_argument("--max-error-clips", type=int, default=0, metavar="N",
                   help="cap pre-cut error clips (0 = all; highest severity first when capped)")
    p.add_argument("--prefetch", metavar="MODEL", default=None,
                   help="download a model's weights to the HF cache and exit")
    p.add_argument("--download-dir", type=Path, default=None,
                   help="where URL inputs are downloaded (default: current directory)")
    p.add_argument("--offline", action="store_true",
                   help="forbid any network access (weights must be pre-cached)")
    p.add_argument("--stream", action="store_true", help="echo model tokens live during analysis")
    p.add_argument("--moments", type=int, default=6, metavar="N",
                   help="deep-dive the top N flagged strokes with slow-mo + biomechanics "
                        "+ coaching cards (0 disables; default 6)")
    p.add_argument("--no-pose", action="store_true",
                   help="skip pose/biomechanics even if the [pose] extra is installed")
    p.add_argument("--smooth-slowmo", action="store_true",
                   help="motion-interpolated slow-mo (nicer, much slower to render)")
    p.add_argument("--heatmap", action="store_true",
                   help="EXPERIMENTAL: map flagged-moment positions onto a court diagram "
                        "(fixed camera + [pose] extra required)")
    p.add_argument("--from-ts", default=None, metavar="TS",
                   help="analyze only a portion: start time (seconds or MM:SS / HH:MM:SS)")
    p.add_argument("--to-ts", default=None, metavar="TS",
                   help="portion end time (with --from-ts); fast stream-copy cut, no re-encode")
    p.add_argument("--server-url", default=None, help="OpenAI-compatible base URL instead of local load "
                   "(e.g. https://openrouter.ai/api/v1)")
    p.add_argument("--server-model", default=None, help="model name for --server-url")
    p.add_argument("--api-key", default=None,
                   help="API key for --server-url (default: $OPENROUTER_API_KEY or $OPENAI_API_KEY)")
    args = p.parse_args(argv)

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if args.prefetch:
        return _prefetch(config.resolve_model(args.prefetch))

    if args.from_dir:
        return _replay(args.from_dir)

    if args.clips_only:
        legacy_pre = 3.0 if args.clip_pre is None else args.clip_pre
        return _clips_only(args.clips_only, args.video, legacy_pre, args.clip_post,
                           max_error_clips=max(0, args.max_error_clips))

    if args.video is None:
        p.error("video is required (or use --from-dir DIR / --clips-only DIR / --attach-chart MANIFEST / --prefetch MODEL)")

    if is_url(args.video):
        if args.offline:
            p.error("--offline forbids downloading; pass a local file instead of a URL")
        _log(f"fetching {args.video} ...")
        try:
            video = fetch_video(args.video, args.download_dir or Path.cwd(), on_line=_log)
        except RuntimeError as e:
            _log(f"error: {e}")
            return 2
        _log(f"downloaded: {video.name}")
    else:
        video = Path(args.video)
    if not video.exists():
        p.error(f"video not found: {video}")
    # absolute path: ffmpeg/ffprobe/cv2 would parse a leading-dash filename as
    # a flag (pathlib normalizes "./-x.mp4" to "-x.mp4", so "./" doesn't help)
    video = video.resolve()

    try:
        require_tools()
    except RuntimeError as e:
        _log(f"error: {e}")
        return 2

    out_dir = args.out or video.with_name(video.stem + "_courtside")
    out_dir.mkdir(parents=True, exist_ok=True)

    # TennisError Job 1 short-circuit: bypass segment.py & VLM completely.
    if args.attach_chart is not None:
        return _attach_chart(
            video,
            args.attach_chart.expanduser().resolve(),
            out_dir,
            full_quality=True if (args.full_quality or args.attach_chart is not None) else False,
            gpu_track=args.gpu_track,
            pre_shot_s=args.clip_pre,
            post_result_s=args.clip_post_result,
            flight_s=args.clip_flight,
            allow_clip_download=args.allow_clip_download,
            device=args.device,
            ball_model=args.ball_model.expanduser().resolve() if args.ball_model else None,
            decision_model_path=args.decision_model.expanduser().resolve() if args.decision_model else None,
            player_name=args.player_name,
            tracked_shirt=args.tracked_shirt,
            player_shorts=args.player_shorts,
            player_headwear=args.player_headwear,
            tracked_hand=args.tracked_hand,
            match_date=args.match_date,
            opponent_shirt=args.opponent_shirt,
            opponent_headwear=args.opponent_headwear,
            opponent_name=args.opponent_name,
            clip_crf=args.clip_crf,
            clip_codec=args.clip_codec,
            eval_ground_truth=args.eval_ground_truth.expanduser().resolve() if args.eval_ground_truth else None,
        )

    portion_note = ""
    if args.from_ts or args.to_ts:
        if not (args.from_ts and args.to_ts):
            p.error("--from-ts and --to-ts must be used together")
        try:
            f_s, t_s = parse_ts(args.from_ts), parse_ts(args.to_ts)
        except ValueError as e:
            p.error(str(e))
        _log(f"cutting portion {args.from_ts} - {args.to_ts} (stream copy, no re-encode) ...")
        try:
            video = cut_portion(video, f_s, t_s, out_dir)
        except (ValueError, RuntimeError) as e:
            p.error(str(e))
        portion_note = f" (portion {args.from_ts}-{args.to_ts} of original)"

    duration = probe_duration(video)
    _log(f"video: {video.name}  ({duration/60:.1f} min){portion_note}")

    # true end-to-end wall clock starts here (segmentation onward)
    pipeline_t0 = time.perf_counter()

    # 1) segment (reuse the activity curve for the report timeline)
    t0 = time.perf_counter()
    curve: ActivityCurve | None = None
    if args.segment == "auto":
        curve = _activity_curve(video)
        segments = detect_segments(video, min_rally_s=config.DEFAULT_MIN_RALLY_S,
                                   max_clip_s=config.DEFAULT_MAX_CLIP_S, curve=curve)
        if not segments:
            _log("  auto-segmentation found nothing usable; falling back to fixed 20s windows")
            segments = fixed_windows(video, 20.0)
    elif args.segment == "fixed":
        segments = fixed_windows(video, args.window)
    else:
        if not args.segments_file:
            p.error("--segment file requires --segments-file")
        segments = from_file(args.segments_file)
    # coverage is judged on everything DETECTED, before any --max-clips
    # truncation - play we chose not to analyze is not "dead time"
    detected_active_s = sum(s.duration for s in segments)
    downtime_s = max(0.0, duration - detected_active_s) if duration else 0.0
    n_detected = len(segments)
    if args.max_clips:
        segments = segments[: args.max_clips]
    segment_s = time.perf_counter() - t0
    active_s = sum(s.duration for s in segments)
    _log(f"segments: {len(segments)} active clips "
         f"({active_s:.0f}s of play, {segment_s:.1f}s to detect)")
    if len(segments) < n_detected:
        _log(f"  ! PARTIAL RUN: analyzing only the first {len(segments)} of "
             f"{n_detected} detected rallies (--max-clips). Results cover "
             f"{active_s/60:.1f} of {detected_active_s/60:.1f} min of play.")
    if duration and downtime_s >= 30:
        _log(f"  dead time removed: {downtime_s/60:.1f} min of {duration/60:.1f} min "
             f"({100*detected_active_s/duration:.0f}% of the footage is active play)")
    if not segments:
        _log("no segments found - try --segment fixed --window 15")
        return 1
    if curve is not None:
        (out_dir / "activity.json").write_text(json.dumps({"times": curve.times, "scores": curve.scores}))

    # auto-crop: zoom every downstream stage to the active court region of
    # high-resolution distant-camera footage (players/ball otherwise shrink
    # into invisibility at model input sizes)
    crop: tuple[int, int, int, int] | None = None
    src_res = probe_resolution(video)
    if args.crop == "auto" and curve is not None and src_res:
        from .segment import motion_crop_box
        crop = motion_crop_box(curve, src_res[0], src_res[1])
        if crop:
            _log(f"  auto-crop: analyzing {crop[2]}x{crop[3]} active region of "
                 f"{src_res[0]}x{src_res[1]} (use --crop off to disable)")

    # adaptive frame detail: a 4K source (even after crop) carries enough real
    # resolution that the default 784px cap visibly costs accuracy
    max_side = args.max_side
    if max_side is None:
        eff_w = crop[2] if crop else (src_res[0] if src_res else 0)
        max_side = 1008 if eff_w >= 2000 else config.DEFAULT_MAX_SIDE
        if max_side != config.DEFAULT_MAX_SIDE:
            _log(f"  high-res source: frame detail raised to {max_side}px "
                 f"(override with --max-side)")

    # 2) frames
    t_extract = time.perf_counter()
    clips: list[ClipFrames] = []
    for i, seg in enumerate(segments):
        try:
            cf = extract_clip_frames(video, seg, out_dir / f"clip_{i:03d}",
                                     fps=args.fps, max_frames=args.max_frames, max_side=max_side,
                                     crop=crop)
        except Exception as e:  # one bad segment must not abort the run
            _log(f"  clip {i:03d}  extraction FAILED: {e} - skipping")
            continue
        clips.append(cf)
        _log(f"  clip {i:03d}  {seg.start_s:7.1f}-{seg.end_s:7.1f}s  {len(cf.frames)} frames @ {cf.fps_used:.2f} fps")
    extract_s = time.perf_counter() - t_extract

    if args.dry_run:
        _log("dry run complete - frames are on disk, no model loaded")
        return 0
    if not clips:
        _log("no frames extracted - aborting")
        return 1

    # 3) VLM backend
    backend = "server" if args.server_url else "local"
    model_load_s = 0.0
    if args.server_url:
        if not args.server_model:
            p.error("--server-url requires --server-model")
        vlm = ServerVLM(args.server_url, args.server_model, api_key=args.api_key)
        try:
            vlm.ping()
        except Exception as e:
            _log(f"error: cannot reach server {args.server_url}: {e}")
            return 2
        model_name = args.server_model
        _log(f"backend: server {args.server_url}  model={model_name}")
    else:
        repo = config.resolve_model(args.model)
        _preflight_model(repo, args.model, args.offline)
        _log(f"backend: local mlx-vlm  model={repo}  (loading, this can take a minute...)")
        try:
            vlm = LocalVLM(repo, kv_bits=args.kv_bits)
        except ImportError:
            _log("error: mlx-vlm is not installed. On Apple Silicon: pip install -e '.[local]'. "
                 "Off-Mac, use --server-url against an OpenAI-compatible endpoint.")
            return 2
        model_name = repo
        model_load_s = vlm.load_s
        _log(f"loaded in {vlm.load_s:.1f}s")

    schema = clip_json_schema()
    analyses: list[ClipAnalysis] = []
    per_clip_stats: list[dict] = []
    clip_records: list[dict] = []
    clips_failed = 0
    interrupted = False
    try:
        for i, cf in enumerate(clips):
            clip_json_path = out_dir / f"clip_{i:03d}.json"
            stats_path = out_dir / f"clip_{i:03d}.stats.json"
            if args.resume and clip_json_path.exists():
                try:
                    analysis = ClipAnalysis.model_validate_json(clip_json_path.read_text())
                    analyses.append(analysis)
                    # reload cached timing/token stats so a resumed run still
                    # reports honest totals (finding: resume undercounted metrics)
                    if stats_path.exists():
                        try:
                            per_clip_stats.append(json.loads(stats_path.read_text()))
                        except (ValueError, OSError):
                            pass
                    clip_records.append({"index": i, "frame_dir": f"clip_{i:03d}",
                                         "fps_used": cf.fps_used, "n_frames": len(cf.frames),
                                         "status": "ok", "analysis": analysis.model_dump()})
                    _log(f"[{i+1}/{len(clips)}] resume: reusing {clip_json_path.name}")
                    continue
                except (ValueError, ValidationError):
                    pass  # fall through to re-analyze
            _log(f"[{i+1}/{len(clips)}] analyzing clip {cf.segment.start_s:.1f}-{cf.segment.end_s:.1f}s ...")
            try:
                analysis, stats = analyze_clip(vlm, cf, schema, args.max_tokens, stream=args.stream,
                                               raw_path=out_dir / f"clip_{i:03d}.raw.txt")
            except KeyboardInterrupt:
                interrupted = True
                _log("\n  interrupted - finishing with the clips completed so far")
                break
            except Exception as e:  # per-clip recovery: never let one clip kill the run
                clips_failed += 1
                _log(f"    ! clip {i:03d} failed: {type(e).__name__}: {e} - skipping")
                clip_records.append({"index": i, "frame_dir": f"clip_{i:03d}", "fps_used": cf.fps_used,
                                     "n_frames": len(cf.frames), "status": "failed",
                                     "error": f"{type(e).__name__}: {e}", "analysis": None})
                continue
            analyses.append(analysis)
            per_clip_stats.append(stats)
            clip_json_path.write_text(analysis.model_dump_json(indent=2))
            stats_path.write_text(json.dumps(stats))
            if os.environ.get("COURTSIDE_JOB_ID"):
                try:
                    from courtside_api.checkpoints import save
                    save(out_dir)
                except Exception:
                    _log("    checkpoint could not be persisted; completed clip remains local")
            clip_records.append({"index": i, "frame_dir": f"clip_{i:03d}", "fps_used": cf.fps_used,
                                 "n_frames": len(cf.frames), "status": "ok", "analysis": analysis.model_dump()})
            n_flags = sum(len(s.technique_flags) + len(s.tactical_flags) for s in analysis.strokes)
            _log(f"    {len(analysis.strokes)} strokes, {n_flags} flags, conf={analysis.confidence}  "
                 f"({stats['wall_s']}s, prefill {stats['prompt_tps'] or '?'} t/s, "
                 f"decode {stats['generation_tps'] or '?'} t/s, peak {stats['peak_gb'] or '?'} GB)")

        # 4) reports - always reached, built from whatever succeeded
        if not analyses:
            _log("no clips analyzed successfully - no report generated")
            if backend == "local":
                _log(
                    "  hint: run `courtside-doctor` to isolate this in one shot (it tests\n"
                    "  1/8/32-frame generation directly and prints a specific diagnosis).\n"
                    "  Common causes: an mlx-vlm >=0.6.4 Qwen regression (workaround:\n"
                    "  pip install --force-reinstall --no-deps 'mlx-vlm==0.6.3'), or the\n"
                    f"  {args.max_frames}-frame prefill exceeding GPU memory (try --max-frames 12\n"
                    "  --max-side 672, or raise iogpu.wired_limit_mb - see README).\n"
                    "  Cloud fallback: courtside <video> --server-url https://openrouter.ai/api/v1 \\\n"
                    "    --server-model qwen/qwen3.8-27b   (needs $OPENROUTER_API_KEY)\n"
                    "  raw model output for each clip was saved to clip_NNN.raw.txt."
                )
            return 1

        facts = report.compute_session_facts(analyses)
        if len(segments) < n_detected:
            facts["partial"] = {
                "rallies_detected": n_detected,
                "rallies_analyzed": len(segments),
                "note": "quick/max-clips run - only the first rallies were analyzed",
            }
        if duration and downtime_s >= 30:
            # the dead-time-removal story, stated as facts the report can cite
            facts["coverage"] = {
                "video_min": round(duration / 60, 1),
                "active_play_min": round(detected_active_s / 60, 1),
                "downtime_removed_min": round(downtime_s / 60, 1),
                "active_pct": round(100 * detected_active_s / duration),
            }
        fps_used_values = [c["fps_used"] for c in clip_records if c.get("fps_used")]
        res_s = report.frame_resolution_s(fps_used_values)

        # 4a) deep-dive moments + contact-quality sweep
        moments: list[dict] = []
        contact_quality: dict = {}
        if args.moments > 0 and not interrupted:
            from .moments import build_moments
            _log("building flagged-moment deep dives ...")
            try:
                moments, contact_quality = build_moments(
                    video, analyses, out_dir, vlm=vlm,
                    cap=args.moments, use_pose=not args.no_pose,
                    smooth_slowmo=args.smooth_slowmo, crop=crop, log=_log)
            except Exception as e:  # noqa: BLE001 - deep dives must never kill the report
                _log(f"  moments failed ({type(e).__name__}: {e}) - continuing without")
        if contact_quality.get("summary"):
            # the report prompt sees the measured strike-zone stats as facts
            facts["contact_quality"] = contact_quality["summary"]

        # serve & return analysis: positions by court zone + return-height zones
        serve_return: dict = {}
        if contact_quality.get("strokes"):
            try:
                from .court import build_serve_return_map
                flagged_ts = {s.t_s for a in analyses for s in a.strokes
                              if s.technique_flags or s.tactical_flags}
                anchors = sorted(out_dir.glob("court_anchor*.jpg"))
                serve_return = build_serve_return_map(
                    anchors or None,
                    contact_quality["strokes"], flagged_ts,
                    out_dir / "serve_return.json")
                if not any(serve_return["counts"].values()):
                    _log("  serve/return: none detected in this footage - skipped")
                    serve_return = {}
                else:
                    n_pos = len(serve_return.get("positions", []))
                    _log(f"  serve/return: {serve_return['counts']['serves']} serves, "
                         f"{serve_return['counts']['returns']} returns"
                         + (f", {n_pos} court positions mapped" if serve_return.get("court_detected")
                            else " (court not detected - height zones only)"))
                    facts["serve_return"] = {"counts": serve_return["counts"],
                                             "return_height": serve_return["return_height"]}
            except Exception as e:  # noqa: BLE001 - never fatal
                _log(f"  serve/return analysis failed ({type(e).__name__}) - skipped")

        # depth x lane error matrix over all measured strokes
        error_matrix: dict = {}
        if contact_quality.get("strokes"):
            try:
                from .court import build_error_matrix

                def _max_sev(s) -> str:
                    rank = {"low": 1, "medium": 2, "high": 3}
                    sevs = [f.severity for f in s.technique_flags + s.tactical_flags]
                    return max(sevs, key=lambda v: rank.get(v, 0)) if sevs else ""

                stroke_info = [{"t_s": s.t_s,
                                "outcome": getattr(s, "outcome", "unknown"),
                                "received": getattr(s, "received", "unknown"),
                                "max_severity": _max_sev(s)}
                               for a in analyses for s in a.strokes]
                anchors = sorted(out_dir.glob("court_anchor*.jpg"))
                error_matrix = build_error_matrix(
                    anchors or None,
                    contact_quality["strokes"], stroke_info,
                    out_dir / "error_matrix.json")
                if error_matrix.get("court_detected"):
                    n_err = sum(p["errors"] for p in error_matrix["players"].values())
                    n_meas = sum(p["measured"] for p in error_matrix["players"].values())
                    _log(f"  error matrix: {n_err} errors across {n_meas} measured strokes")
                    facts["error_matrix"] = {"worst_cells": error_matrix["worst_cells"][:3],
                                             "errors": n_err, "measured": n_meas}
                else:
                    _log("  error matrix: court not detected - skipped")
                    error_matrix = {}
            except Exception as e:  # noqa: BLE001 - never fatal
                _log(f"  error matrix failed ({type(e).__name__}) - skipped")
                error_matrix = {}

        t_report = time.perf_counter()
        markdown = _generate_markdown(vlm, analyses, facts, res_s)
        report_s = time.perf_counter() - t_report

        # honest end-to-end wall clock: everything since segmentation began,
        # including model load, frame extraction, inference, and this report pass
        total_wall_s = time.perf_counter() - pipeline_t0
        run_stats = report.aggregate_run_stats(
            per_clip_stats, video_duration_s=duration, segment_s=segment_s,
            clips_ok=len(analyses), clips_failed=clips_failed,
            total_wall_s=total_wall_s,
            timings={"segment_s": segment_s, "extract_s": extract_s,
                     "model_load_s": model_load_s, "report_s": report_s},
            on_device=(backend == "local"),
        )
        session_doc = report.build_session_doc(
            version=__version__, video_name=video.name, video_duration_s=duration,
            model=model_name, backend=backend,
            settings={"fps": args.fps, "max_frames": args.max_frames, "max_side": max_side,
                      "crop": list(crop) if crop else None,
                      "segment": args.segment, "kv_bits": args.kv_bits},
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            run_stats=run_stats, facts=facts, clips=clip_records,
        )
        if not os.environ.get("COURTSIDE_JOB_ID"):
            session_doc["source_video"] = str(video)
        if moments:
            session_doc["moments"] = moments
        if contact_quality:
            session_doc["contact_quality"] = contact_quality
        if serve_return:
            session_doc["serve_return"] = serve_return
        if error_matrix:
            session_doc["error_matrix"] = error_matrix
        from .clips import ClipCache, build_error_catalog, clamp_pad, select_errors_for_precut
        pre = clamp_pad(3.0 if args.clip_pre is None else args.clip_pre, 3.0)
        post = clamp_pad(args.clip_post, 3.0)
        err_events = build_error_catalog(session_doc, pre_s=pre, post_s=post)
        if err_events:
            if args.error_clips and not interrupted:
                try:
                    selected_errs = select_errors_for_precut(err_events, max(0, args.max_error_clips))
                    _log(f"cutting {len(selected_errs)} error replay clip(s) (-{pre:.1f}s / +{post:.1f}s) ...")
                    cut_map = ClipCache().precut_errors(
                        out_dir, video, selected_errs, pre_s=pre, post_s=post,
                        video_duration_s=duration, log=_log,
                    )
                    for e in err_events:
                        if e["id"] in cut_map:
                            p = cut_map[e["id"]]
                            e["clip_relpath"] = f"error_clips/{p.name}"
                            try:
                                e["clip_bytes"] = p.stat().st_size
                            except OSError:
                                pass
                except Exception as e:  # noqa: BLE001 - clip pre-cut must never kill the report
                    _log(f"  error clips failed ({type(e).__name__}: {e}) - continuing without")
            session_doc["errors"] = err_events
        if args.verify_errors:
            try:
                verify_session_errors(
                    out_dir,
                    analyses,
                    session_doc,
                    decision_model_path=args.decision_model.expanduser().resolve() if args.decision_model else None,
                    vlm=vlm,
                    clip_frames_map={i: cf.frames for i, cf in enumerate(clips)},
                )
                ev_counts = session_doc.get("error_verification", {}).get("counts", {})
                _log(
                    f"  error verification: confirmed={ev_counts.get('confirmed_error', 0)}, "
                    f"rejected={ev_counts.get('rejected_non_error', 0)}, "
                    f"uncertain={ev_counts.get('uncertain', 0)}"
                )
            except Exception as e:  # noqa: BLE001 - opt-in verification must never kill the report
                _log(f"  error verification failed ({type(e).__name__}: {e}) - continuing without")
        if args.heatmap:
            try:
                from .court import build_courtmap
                anchored = [m for m in moments if m.get("contact_frame") and m.get("contact_px")]
                if anchored:
                    cm = build_courtmap(
                        out_dir / anchored[0]["contact_frame"],
                        [{"t_s": m["t_s"], "player": m["player"], "code": m["code"],
                          "severity": m["severity"], "xy": m["contact_px"]} for m in anchored],
                        out_dir / "courtmap.json")
                    _log("  court map: " + (f"{len(cm['positions'])} positions mapped"
                                            if cm else "court not detected - skipped"))
            except Exception as e:  # noqa: BLE001 - experimental, never fatal
                _log(f"  court map failed ({type(e).__name__}) - skipped")
        _finalize_reports(out_dir, session_doc, markdown)
        _log("\n" + report.cost_summary_line(run_stats))
    finally:
        vlm.close()

    total_strokes = sum(len(a.strokes) for a in analyses)
    tail = " (interrupted)" if interrupted else ""
    _log(f"done{tail}: {len(analyses)} clips, {total_strokes} strokes, {clips_failed} skipped -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

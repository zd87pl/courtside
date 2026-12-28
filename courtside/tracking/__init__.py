"""Optional GPU tracking pipeline for TennisError Job 2 (SOW §10).

Selects ``cuda`` -> ``mps`` (Apple Silicon) -> ``cpu`` automatically and runs
frame-by-frame ball tracking, court calibration, persistent player identity
across end changes, serve/point segmentation, uncertainty-gated 7-tap
measurement extraction, and full-resolution marked evidence clips.

Falls back cleanly to OpenCV/NumPy when optional ONNX/TrackNet weights are not
supplied, and resolves local or auto-downloaded yolo11n-pose.pt weights via
COURTSIDE_POSE_MODEL / weights/yolo11n-pose.pt when ultralytics is installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Sequence

import cv2
import numpy as np

from .ball_tracker import (
    DEFAULT_TRACKNET_ONNX_PATH,
    BallDetectorBackend,
    BallObservation,
    KinematicStopCandidate,
    TrackNetONNXBackend,
    create_ball_backend,
    detect_ball_events,
    detect_kinematic_stops,
    detect_rally_continuation,
    detect_scene_cuts,
    refine_contact_frame,
    refine_exit_states,
    resolve_ball_model_path,
    track_ball_sequence,
)
from .court_geom import (
    NET_Y_M,
    CourtCalibration,
    classify_bounce,
    compute_bounce_clearance,
    detect_court_calibration,
    image_to_court_m,
    is_valid_homography_geometry,
    point_in_polygon,
    project_net_band_polygon,
    project_player_position,
    uncertainty_at_point,
    verify_calibration_drift,
)
from .error_decision import (
    DEFAULT_FEATURE_NAMES,
    DEFAULT_MODEL_VERSION,
    DecisionModelConfig,
    DecisionReasonCode,
    ErrorCandidate,
    ErrorDecision,
    ErrorDecisionLabel,
    ErrorEvidence,
    ErrorOutcomeType,
    MODEL_SCHEMA_VERSION,
    compute_brier_score,
    compute_nll,
    decide_errors,
    default_decision_model,
    extract_error_evidence,
    fit_logistic_weights,
    generate_error_candidates,
    score_error_probability,
    verify_error_candidate,
)
from ..pose import FramePose, ankle_midpoint
from .measurements import build_7tap_measurement
from .overlay import render_evidence_clip
from .player_id import (
    IdentityMatcher,
    PersonDetection,
    PlayerTrackObservation,
    associate_person_detections,
    detect_court_players,
    resolve_pose_model_path,
)
from .point_segmenter import (
    PointEventInput,
    check_post_event_rally_continuation,
    segment_points,
)

DeviceName = Literal["cuda", "mps", "cpu"]


def resolve_device(preference: str = "auto") -> DeviceName:
    """Resolve compute device: ``cuda`` -> ``mps`` (Apple Silicon) -> ``cpu``."""
    pref = (preference or "auto").strip().lower()
    if pref == "cpu":
        return "cpu"

    has_cuda = False
    has_mps = False
    try:
        import torch

        has_cuda = bool(torch.cuda.is_available())
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        has_mps = bool(mps_backend is not None and mps_backend.is_available())
    except ImportError:
        pass

    if pref == "cuda":
        return "cuda" if has_cuda else "cpu"
    if pref == "mps":
        return "mps" if has_mps else "cpu"
    # auto
    if has_cuda:
        return "cuda"
    if has_mps:
        return "mps"
    return "cpu"


def tracking_available() -> bool:
    """Return True if core tracking dependencies (cv2 + numpy) are importable."""
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401

        return True
    except ImportError:
        return False


def _load_clip_frames(clip_path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        return [], 30.0
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0:
        fps = 30.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def _extract_source_window(
    source_video: Path,
    start_s: float,
    end_s: float,
    out_clip: Path,
) -> Path | None:
    """Cut a native-res window from source_video when error clip does not yet exist."""
    import subprocess

    dur = max(0.5, float(end_s) - float(start_s))
    out_clip.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{max(0.0, start_s):.3f}",
        "-i",
        str(source_video),
        "-t",
        f"{dur:.3f}",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_clip),
    ]
    try:
        subprocess.run(cmd, check=True)
        return out_clip if out_clip.is_file() else None
    except (OSError, subprocess.CalledProcessError):
        return None


def select_contact_pose(
    player_obs: Sequence[PlayerTrackObservation],
    contact_idx: int,
    *,
    max_frame_delta: int = 3,
) -> tuple[FramePose | None, dict[str, Any]]:
    """Select the tracked player's pose at or nearest to contact_idx.

    Preserves TEM honesty rules: never returns a pose for an uncertain or
    non-tracked player, and returns an explicit reason when contact_pose
    must remain None.
    """
    if not player_obs:
        return None, {"available": False, "frame_idx": None, "reason": "no_player_detections"}

    def _valid_kpts(kpts: np.ndarray | None) -> bool:
        if kpts is None:
            return False
        arr = np.asarray(kpts)
        return arr.ndim == 2 and arr.shape[0] >= 17 and arr.shape[1] >= 3

    near_obs = [o for o in player_obs if abs(int(o.frame_idx) - int(contact_idx)) <= max_frame_delta]
    tracked_near = [o for o in near_obs if o.role == "tracked" and not o.uncertain]
    tracked_with_kpts = [o for o in tracked_near if _valid_kpts(o.kpts)]

    if tracked_with_kpts:
        best = min(
            tracked_with_kpts,
            key=lambda o: (abs(int(o.frame_idx) - int(contact_idx)), -float(o.confidence)),
        )
        delta = int(best.frame_idx) - int(contact_idx)
        pose = FramePose(
            kpts=np.asarray(best.kpts, dtype=np.float32)[:17, :3],
            bbox=tuple(float(v) for v in best.bbox),  # type: ignore[arg-type]
        )
        return pose, {
            "available": True,
            "frame_idx": int(best.frame_idx),
            "frame_delta": delta,
            "track_id": int(best.track_id),
            "player_id": best.player_id,
            "confidence": round(float(best.confidence), 4),
            "reason": "matched_tracked_player" if delta == 0 else "matched_tracked_player_nearest_frame",
        }

    if tracked_near:
        return None, {
            "available": False,
            "frame_idx": None,
            "reason": "tracked_player_missing_keypoints",
        }

    uncertain_obs = [o for o in near_obs if o.uncertain] or [o for o in player_obs if o.uncertain]
    if uncertain_obs:
        first_reason = uncertain_obs[0].reason or "ambiguous_identity"
        return None, {
            "available": False,
            "frame_idx": None,
            "reason": f"player_identity_uncertain:{first_reason}",
        }

    if any(o.role == "tracked" and not o.uncertain for o in player_obs):
        return None, {
            "available": False,
            "frame_idx": None,
            "reason": "tracked_player_not_detected_near_contact",
        }

    return None, {
        "available": False,
        "frame_idx": None,
        "reason": "tracked_player_not_matched",
    }


def _build_manifest_point_context(manifest: Any) -> tuple[Any | None, list[dict[str, Any]]]:
    """Build optional point segmentation & chronological timeline from manifest metadata."""
    meta = getattr(manifest, "metadata", None)
    seg_result = None
    if isinstance(meta, dict):
        raw_events = meta.get("point_events")
        if isinstance(raw_events, list) and raw_events:
            parsed: list[PointEventInput] = []
            for item in raw_events:
                if isinstance(item, PointEventInput):
                    parsed.append(item)
                elif isinstance(item, dict) and item.get("kind") and item.get("t_s") is not None:
                    try:
                        parsed.append(
                            PointEventInput(
                                kind=item["kind"],
                                t_s=float(item["t_s"]),
                                player_id=str(item.get("player_id") or manifest.tracked_player.player_id),
                                serve_court=item.get("serve_court"),
                                serve_missed=item.get("serve_missed"),
                                serve_confidence=float(item.get("serve_confidence", 0.8)),
                                intended_direction=item.get("intended_direction"),
                                direction_confidence=float(item.get("direction_confidence", 0.7)),
                                reason=item.get("reason"),
                                evidence_frame_idx=item.get("evidence_frame_idx"),
                                outcome=item.get("outcome"),
                                is_let=bool(item.get("is_let", False)),
                            )
                        )
                    except (TypeError, ValueError):
                        continue
            if parsed:
                seg_result = segment_points(parsed)

    timeline: list[dict[str, Any]] = []
    if isinstance(meta, dict) and isinstance(meta.get("point_events"), list):
        for item in meta["point_events"]:
            if isinstance(item, dict) and item.get("t_s") is not None:
                timeline.append(dict(item))
    for err in getattr(manifest, "errors", ()):
        if err.t_contact_s is None:
            continue
        res_val = err.taps.result.value if getattr(err, "taps", None) is not None else None
        timeline.append(
            {
                "kind": "stroke",
                "error_id": err.error_id,
                "t_s": float(err.t_contact_s),
                "player_id": err.player_id,
                "outcome": str(res_val) if res_val is not None else None,
                "is_error": True,
            }
        )
    timeline.sort(key=lambda e: float(e.get("t_s", 0.0)))
    return seg_result, timeline


def _make_clip_vlm_tiebreaker(
    vlm: Any,
    frames: Sequence[np.ndarray],
    fps: float,
    clip_start_s: float,
    *,
    max_frames: int = 8,
):
    """Build bounded VLM tie-breaker callback for borderline Stage 2 candidates."""
    from ..vlm import verify_candidate_with_vlm

    def _tiebreaker(candidate: ErrorCandidate, evidence: ErrorEvidence, raw_p: float) -> dict[str, Any] | None:
        if not frames:
            return None
        center_idx = (
            int(candidate.frame_idx)
            if candidate.frame_idx is not None
            else int(round(candidate.t_event_s * max(1.0, fps)))
        )
        half = max(2, max_frames // 2)
        lo = max(0, center_idx - half)
        hi = min(len(frames), center_idx + half + 1)
        burst = frames[lo:hi]
        if not burst:
            return None
        info = {
            "candidate_id": candidate.candidate_id,
            "error_id": candidate.error_id,
            "t_event_s": round(clip_start_s + float(candidate.t_event_s), 3),
            "proposed_result": candidate.proposed_result,
            "raw_probability": round(float(raw_p), 4),
            "observed_coverage": round(float(evidence.observed_coverage), 3),
            "bounce_result_hint": evidence.bounce_result_hint,
            "is_net_event": bool(evidence.is_net_event),
        }
        resp = verify_candidate_with_vlm(vlm, burst, info, max_frames=max_frames)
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

    return _tiebreaker


def _export_decision_dict(
    decision: ErrorDecision,
    clip_start_s: float,
) -> dict[str, Any]:
    """Serialize an ErrorDecision with absolute timestamps alongside clip-local metadata."""
    dec_dict = decision.to_dict()
    meta = dict(dec_dict.get("metadata") or {})
    if decision.t_event_s is not None:
        meta.setdefault("t_event_local_s", round(float(decision.t_event_s), 4))
        dec_dict["t_event_s"] = round(float(clip_start_s) + float(decision.t_event_s), 4)
    if decision.t_contact_s is not None:
        meta.setdefault("t_contact_local_s", round(float(decision.t_contact_s), 4))
        dec_dict["t_contact_s"] = round(float(clip_start_s) + float(decision.t_contact_s), 4)
    dec_dict["metadata"] = meta
    return dec_dict


def run_gpu_tracking(
    manifest: Any,
    source_video: str | Path,
    out_dir: str | Path,
    *,
    device: str = "auto",
    model_weights: str | Path | None = None,
    ball_model: str | Path | None = None,
    pose_model: str | Path | None = None,
    allow_pose_download: bool | None = None,
    manual_corners: Sequence[tuple[float, float]] | None = None,
    ball_backend: BallDetectorBackend | None = None,
    pre_shot_s: float = 2.0,
    post_result_s: float = 1.5,
    flight_fallback_s: float = 1.8,
    require_complete_player_id: bool = True,
    decision_model_path: str | Path | None = None,
    decision_model: DecisionModelConfig | None = None,
    enable_error_verification: bool = True,
    vlm: Any | None = None,
) -> dict[str, Any]:
    """Run Job 2 tracking pipeline over every error in ``manifest``.

    Writes:
      - ``{out_dir}/tracking/{error_id}.json``
      - ``{out_dir}/evidence_clips/{error_id}.mp4`` (full native resolution)

    Strict honesty guarantee: every exported ball observation with
    ``state != "observed"`` has ``x_px=None, y_px=None``, and internal Kalman
    predictions are excluded from exported JSON.
    """
    if require_complete_player_id:
        from ..tenniserror_schema import validate_singles_player_identification

        validate_singles_player_identification(manifest)

    src = Path(source_video)
    root = Path(out_dir)
    tracking_dir = root / "tracking"
    evidence_dir = root / "evidence_clips"
    clips_dir = root / "error_clips"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = resolve_device(device)
    explicit_model = ball_model if ball_model is not None else model_weights
    backend = ball_backend or create_ball_backend(explicit_model, fallback_on_missing=True)
    matcher = IdentityMatcher(manifest.tracked_player)

    active_decision_model: DecisionModelConfig | None = None
    if enable_error_verification:
        if decision_model is not None:
            active_decision_model = decision_model.validate()
        elif decision_model_path is not None:
            active_decision_model = DecisionModelConfig.load_json(decision_model_path)
        else:
            active_decision_model = default_decision_model()

    seg_result, manifest_timeline = _build_manifest_point_context(manifest)

    results: list[dict[str, Any]] = []
    error_decisions_out: list[dict[str, Any]] = []
    cached_cal: CourtCalibration | None = None
    prev_last_frame: np.ndarray | None = None

    for err in manifest.errors:
        error_id = err.error_id
        t_contact = err.t_contact_s
        out_json = tracking_dir / f"{error_id}.json"
        out_ev = evidence_dir / f"{error_id}.mp4"

        if t_contact is None:
            doc = {
                "error_id": error_id,
                "device": resolved_device,
                "status": "skipped_timestamp_missing",
                "ball_backend": backend.name,
                "ball_observations": [],
                "ball_events": [],
                "court_calibration": None,
                "identity_matches": {},
                "measured_taps": None,
                "evidence_clip_relpath": None,
                "error_decision": None,
            }
            out_json.write_text(json.dumps(doc, indent=2))
            results.append(doc)
            continue

        clip_start_s = max(0.0, float(t_contact) - pre_shot_s)
        clip_path = clips_dir / f"{error_id}.mp4"
        if not clip_path.is_file():
            end_s = (
                float(err.t_result_s) + post_result_s
                if err.t_result_s is not None
                else float(t_contact) + flight_fallback_s + post_result_s
            )
            created = _extract_source_window(src, clip_start_s, end_s, clip_path)
            if created is None:
                doc = {
                    "error_id": error_id,
                    "device": resolved_device,
                    "status": "clip_unavailable",
                    "ball_backend": backend.name,
                    "ball_observations": [],
                    "ball_events": [],
                    "court_calibration": None,
                    "identity_matches": {},
                    "measured_taps": None,
                    "evidence_clip_relpath": None,
                    "error_decision": None,
                }
                out_json.write_text(json.dumps(doc, indent=2))
                results.append(doc)
                continue

        frames, fps = _load_clip_frames(clip_path)
        if not frames:
            doc = {
                "error_id": error_id,
                "device": resolved_device,
                "status": "unreadable_clip",
                "ball_backend": backend.name,
                "ball_observations": [],
                "ball_events": [],
                "court_calibration": None,
                "identity_matches": {},
                "measured_taps": None,
                "evidence_clip_relpath": None,
                "error_decision": None,
            }
            out_json.write_text(json.dumps(doc, indent=2))
            results.append(doc)
            continue

        fh, fw = frames[0].shape[:2]

        # 1) Per-clip scene cuts, court calibration reuse guard, and drift verification
        scene_cuts = detect_scene_cuts(frames)
        inter_clip_cut = bool(
            prev_last_frame is not None and detect_scene_cuts([prev_last_frame, frames[0]])
        )
        can_reuse_cal = (
            manual_corners is None
            and cached_cal is not None
            and not inter_clip_cut
            and is_valid_homography_geometry(cached_cal)
            and cached_cal.line_support_score >= 0.35
            and (cached_cal.frame_size is None or cached_cal.frame_size == (fw, fh))
        )
        if can_reuse_cal:
            cal = cached_cal
        else:
            cal = detect_court_calibration(frames[0], manual_corners=manual_corners)
            if (
                cal is not None
                and is_valid_homography_geometry(cal)
                and cal.line_support_score >= 0.35
            ):
                cached_cal = cal
            else:
                cached_cal = None
        prev_last_frame = frames[-1]

        drift = verify_calibration_drift(frames, cal, fps=fps) if cal is not None else None
        drift_ok: bool | None = bool(drift.get("ok")) if isinstance(drift, dict) else None

        # 2) Frame-by-frame ball tracking + exit/static state refinement
        ball_obs: list[BallObservation] = track_ball_sequence(
            frames, backend, fps=fps, frame_size=(fw, fh)
        )
        ball_obs = refine_exit_states(ball_obs, fw, fh, fps=fps)

        # 3) Player pose detection & persistent identity tracking (multi-region outfit + handedness)
        matches: dict[int, Any] = {}
        player_obs: list[PlayerTrackObservation] = []
        matcher.reset_spatial_tracks()
        person_dets = detect_court_players(
            frames,
            fps=fps,
            court_cal=cal,
            model_path=pose_model,
            device=resolved_device,
            allow_download=allow_pose_download,
        )
        if person_dets:
            matches, player_obs = matcher.resolve_segment(
                frames, person_dets, ball_observations=ball_obs, court_cal=cal
            )

        all_poses_by_frame: dict[int, list[FramePose]] = {}
        tracked_poses_by_frame: dict[int, list[FramePose]] = {}
        opponent_poses_by_frame: dict[int, list[FramePose]] = {}
        for p_obs in player_obs:
            kpts = p_obs.kpts
            if kpts is None:
                continue
            arr = np.asarray(kpts)
            if arr.ndim != 2 or arr.shape[0] < 17 or arr.shape[1] < 3:
                continue
            fp = FramePose(
                kpts=np.asarray(arr, dtype=np.float32)[:17, :3],
                bbox=tuple(float(v) for v in p_obs.bbox),  # type: ignore[arg-type]
            )
            fidx = int(p_obs.frame_idx)
            all_poses_by_frame.setdefault(fidx, []).append(fp)
            if p_obs.role == "tracked" and not p_obs.uncertain:
                tracked_poses_by_frame.setdefault(fidx, []).append(fp)
            elif p_obs.role == "opponent" and not p_obs.uncertain:
                opponent_poses_by_frame.setdefault(fidx, []).append(fp)

        # 4) Refine contact frame kinematically & resolve dynamic player/target court half
        clip_dur_s = max(0.0, (len(frames) - 1) / max(1e-4, fps))
        t_nominal_local_s = max(0.0, min(clip_dur_s, float(t_contact) - clip_start_s))
        contact_refined = refine_contact_frame(
            ball_obs,
            t_nominal_local_s,
            player_poses=tracked_poses_by_frame or None,
            fps=fps,
            start_t_s=0.0,
        )
        contact_idx = (
            max(0, min(len(ball_obs) - 1, int(contact_refined["frame_idx"])))
            if ball_obs
            else 0
        )
        t_contact_refined_doc = dict(contact_refined)
        t_contact_refined_doc["t_local_s"] = round(float(contact_refined["t_s"]), 4)
        t_contact_refined_doc["t_s"] = round(clip_start_s + float(contact_refined["t_s"]), 4)

        contact_ball = ball_obs[contact_idx] if ball_obs else None
        incoming = ball_obs[:contact_idx] if contact_idx > 0 else []
        contact_pose, contact_pose_meta = select_contact_pose(player_obs, contact_idx)

        tracked_player_half: Literal["near", "far"] | None = None
        if contact_pose is not None and cal is not None and is_valid_homography_geometry(cal):
            ank_px = ankle_midpoint(contact_pose)
            if ank_px is not None:
                player_xy_m = image_to_court_m(cal, ank_px)
                if player_xy_m is not None:
                    tracked_player_half = "near" if player_xy_m[1] >= NET_Y_M else "far"
        target_half: Literal["near", "far"] | None = (
            "far"
            if tracked_player_half == "near"
            else ("near" if tracked_player_half == "far" else None)
        )

        # 5) Detect hardened ball events & kinematic stops
        events = detect_ball_events(
            ball_obs,
            court_cal=cal,
            player_poses=all_poses_by_frame or None,
            fps=fps,
            frame_size=(fw, fh),
            use_net_band_polygon=True,
            enable_quadratic_fit=True,
        )
        kinematic_stops = detect_kinematic_stops(
            ball_obs,
            court_cal=cal,
            fps=fps,
            frame_size=(fw, fh),
        )

        # 6) Pick post-contact candidate event, continuation, clearance, & bounce call
        post_events = [e for e in events if e.frame_idx >= contact_idx]
        if not post_events:
            bounce_ev = None
        elif err.t_result_s is not None:
            t_res_local = float(err.t_result_s) - clip_start_s
            bounce_ev = min(post_events, key=lambda e: (abs(e.t_s - t_res_local), e.frame_idx))
        else:
            bounce_ev = post_events[0]

        post_stops = [s for s in kinematic_stops if s.frame_idx >= contact_idx]
        stop_ev = post_stops[0] if post_stops else None

        low_fps = bool(fps < 20.0)
        cont_frame_idx = (
            bounce_ev.frame_idx
            if bounce_ev is not None
            else (stop_ev.frame_idx if stop_ev is not None else None)
        )
        rally_cont = (
            detect_rally_continuation(
                ball_obs,
                cont_frame_idx,
                court_cal=cal,
                opponent_poses=opponent_poses_by_frame or None,
                hit_half=tracked_player_half,
                fps=fps,
            )
            if cont_frame_idx is not None
            else None
        )

        # Point segmentation context (return_of_serve / double_fault / manifest rally continuation)
        return_of_serve_mv = None
        point_context: dict[str, Any] = {
            "tracked_player_half": tracked_player_half,
            "target_half": target_half,
            "return_of_serve": None,
            "double_fault": False,
            "serve_number": None,
            "manifest_rally_continuation": None,
        }
        if seg_result is not None:
            near_tags = [
                st for st in seg_result.stroke_tags if abs(float(st.t_s) - float(t_contact)) <= 0.5
            ]
            if near_tags:
                best_tag = min(near_tags, key=lambda st: abs(float(st.t_s) - float(t_contact)))
                return_of_serve_mv = best_tag.return_of_serve
                point_context["return_of_serve"] = best_tag.return_of_serve.model_dump(mode="json")
                point_context["state_at_stroke"] = best_tag.state_at_stroke
            t_df_ref = float(err.t_result_s) if err.t_result_s is not None else float(t_contact)
            near_dfs = [
                sr
                for sr in seg_result.serves
                if sr.double_fault and abs(float(sr.t_s) - t_df_ref) <= 1.0
            ]
            if near_dfs:
                best_df = min(near_dfs, key=lambda sr: abs(float(sr.t_s) - t_df_ref))
                point_context["double_fault"] = True
                point_context["serve_number"] = int(best_df.serve_number)
                point_context["serve_id"] = best_df.serve_id

        manifest_ev_idx = next(
            (i for i, item in enumerate(manifest_timeline) if item.get("error_id") == error_id),
            None,
        )
        if manifest_ev_idx is not None:
            m_cont = check_post_event_rally_continuation(
                manifest_timeline, manifest_ev_idx, max_window_s=2.0
            )
            point_context["manifest_rally_continuation"] = m_cont
            if m_cont.get("continued") is True and (rally_cont is None or not rally_cont.get("continued")):
                rally_cont = {
                    "continued": True,
                    "continuation_frames": int(rally_cont.get("continuation_frames", 0)) if rally_cont else 0,
                    "net_crossed_back": bool(rally_cont.get("net_crossed_back", False)) if rally_cont else False,
                    "post_event_stroke_detected": True,
                    "direction_reversed": bool(rally_cont.get("direction_reversed", False)) if rally_cont else False,
                    "reason": str(m_cont.get("reason") or "manifest_rally_continued"),
                }

        bounce_clearance_info: dict[str, Any] | None = None
        bounce_call = None
        if bounce_ev is not None:
            raw_rad = (bounce_ev.kinematics or {}).get("ball_radius_px")
            ball_radius_px = float(raw_rad) if (raw_rad is not None and float(raw_rad) > 0.0) else None
            if bounce_ev.kind == "net_contact_candidate":
                net_verified = (
                    bool((bounce_ev.kinematics or {}).get("in_net_band"))
                    if cal is not None
                    else False
                )
                bounce_call = classify_bounce(
                    bounce_ev.x_m,
                    bounce_ev.y_m,
                    target_half or "far",
                    cal,
                    is_net_contact=True,
                    evidence_frame_idx=bounce_ev.frame_idx,
                    drift_ok=drift_ok,
                    net_verified=net_verified,
                    low_fps=low_fps,
                    ball_radius_px=ball_radius_px,
                )
            elif target_half is not None:
                if bounce_ev.x_m is not None and bounce_ev.y_m is not None:
                    bounce_clearance_info = dict(
                        compute_bounce_clearance(bounce_ev.x_m, bounce_ev.y_m, target_half)
                    )
                    sx_m, sy_m = uncertainty_at_point(
                        cal, bounce_ev.x_m, bounce_ev.y_m, low_fps=low_fps
                    )
                    bounce_clearance_info["sigma_x_m"] = sx_m
                    bounce_clearance_info["sigma_y_m"] = sy_m
                bounce_call = classify_bounce(
                    bounce_ev.x_m,
                    bounce_ev.y_m,
                    target_half,
                    cal,
                    evidence_frame_idx=bounce_ev.frame_idx,
                    drift_ok=drift_ok,
                    low_fps=low_fps,
                    ball_radius_px=ball_radius_px,
                )
            else:
                from ..tenniserror_schema import MeasuredValue

                bounce_call = MeasuredValue(
                    value=None,
                    uncertain=True,
                    confidence=0.0,
                    source="gpu_cv",
                    reason="ambiguous_target_half",
                    evidence_frame_idx=bounce_ev.frame_idx,
                )

        # 7) Stage 2 calibrated error verification (preserving immutable manifest row)
        error_dec: ErrorDecision | None = None
        error_dec_dict: dict[str, Any] | None = None
        if enable_error_verification and active_decision_model is not None:
            manifest_res = err.taps.result.value if getattr(err, "taps", None) is not None else None
            prov = ["manifest_row"]
            if point_context.get("double_fault"):
                prov.append("double_fault")
            if bounce_ev is not None:
                prov.append("tracking_net" if bounce_ev.kind == "net_contact_candidate" else "tracking_bounce")
            if stop_ev is not None:
                prov.append("tracking_stop")

            ev_local_t = (
                float(bounce_ev.t_s)
                if bounce_ev is not None
                else (float(stop_ev.t_s) if stop_ev is not None else float(contact_refined["t_s"]))
            )
            ev_frame_idx = (
                int(bounce_ev.frame_idx)
                if bounce_ev is not None
                else (int(stop_ev.frame_idx) if stop_ev is not None else int(contact_idx))
            )
            cand_meta: dict[str, Any] = {}
            if stop_ev is not None:
                cand_meta["kinematic_stop"] = stop_ev.to_dict()

            cand = ErrorCandidate(
                candidate_id=error_id,
                source="manifest_row",
                t_event_s=ev_local_t,
                t_contact_s=float(contact_refined["t_s"]),
                frame_idx=ev_frame_idx,
                proposed_result=(
                    "double_fault"
                    if point_context.get("double_fault")
                    else (str(manifest_res) if manifest_res is not None else "unknown")
                ),
                ball_event=bounce_ev.to_dict() if bounce_ev is not None else None,
                provenance=prov,
                error_id=error_id,
                metadata=cand_meta,
            )

            player_id_info: dict[str, Any] | None = None
            if contact_pose_meta.get("available") is True:
                player_id_info = {
                    "confidence": contact_pose_meta.get("confidence"),
                    "role": "tracked",
                    "uncertain": False,
                    "reason": contact_pose_meta.get("reason"),
                }
            elif "player_identity_uncertain" in str(contact_pose_meta.get("reason") or ""):
                player_id_info = {
                    "confidence": 0.0,
                    "role": "uncertain",
                    "uncertain": True,
                    "reason": contact_pose_meta.get("reason"),
                }

            tb_fn = (
                _make_clip_vlm_tiebreaker(vlm, frames, fps, clip_start_s)
                if vlm is not None
                else None
            )
            decs = decide_errors(
                candidates=[cand],
                ball_observations=ball_obs,
                court_cal=cal,
                drift_ok=drift_ok,
                target_half=target_half,
                bounce_clearances={cand.candidate_id: bounce_clearance_info} if bounce_clearance_info is not None else None,
                bounce_calls={cand.candidate_id: bounce_call} if bounce_call is not None else None,
                rally_continuations={cand.candidate_id: rally_cont} if rally_cont is not None else None,
                contact_infos={cand.candidate_id: contact_refined},
                player_identities={cand.candidate_id: player_id_info} if player_id_info is not None else None,
                point_contexts={cand.candidate_id: point_context},
                model=active_decision_model,
                vlm_tiebreaker=tb_fn,
                vlm_available=(vlm is not None),
                low_fps=low_fps,
            )
            if decs:
                error_dec = decs[0]
                error_dec_dict = _export_decision_dict(error_dec, clip_start_s)
                error_decisions_out.append(error_dec_dict)

        measured_taps = build_7tap_measurement(
            contact_pose=contact_pose,
            contact_ball_obs=contact_ball,
            incoming_ball_obs=incoming,
            court_cal=cal,
            handedness=manifest.tracked_player.handedness,
            bounce_call=bounce_call,
            return_of_serve=return_of_serve_mv,
            evidence_frame_idx=contact_idx,
            error_decision=error_dec,
            player_half=tracked_player_half,
            rally_continued=bool(rally_cont.get("continued")) if rally_cont is not None else None,
            frame_height=fh,
        )

        # 8) Render full-native-res evidence overlay clip
        render_evidence_clip(
            clip_path,
            out_ev,
            ball_obs,
            court_cal=cal,
            player_tracks=player_obs,
            bounce_events=events,
            taps=measured_taps,
            tracked_player=manifest.tracked_player,
        )

        observed_count = sum(1 for o in ball_obs if o.state == "observed")
        occluded_count = sum(1 for o in ball_obs if o.state == "occluded")
        lost_count = sum(1 for o in ball_obs if o.state in ("lost", "out_of_frame"))

        doc = {
            "error_id": error_id,
            "device": resolved_device,
            "status": "ok",
            "ball_backend": backend.name,
            "fps": round(fps, 3),
            "frame_count": len(frames),
            "clip_start_s": round(clip_start_s, 4),
            "t_contact_refined": t_contact_refined_doc,
            "target_half": target_half,
            "rally_continuation": rally_cont,
            "point_context": point_context,
            "scene_cuts": scene_cuts,
            "summary": {
                "observed_frames": observed_count,
                "occluded_frames": occluded_count,
                "lost_or_oof_frames": lost_count,
            },
            "ball_observations": [o.to_dict() for o in ball_obs],
            "ball_events": [e.to_dict() for e in events],
            "kinematic_stops": [s.to_dict() for s in kinematic_stops],
            "court_calibration": cal.to_dict() if cal is not None else None,
            "calibration_drift": drift,
            "identity_matches": {
                str(tid): {
                    "player_id": m.player_id,
                    "role": m.role,
                    "confidence": m.confidence,
                    "uncertain": m.uncertain,
                    "reason": m.reason,
                }
                for tid, m in matches.items()
            },
            "contact_pose": contact_pose_meta,
            "measured_taps": measured_taps.model_dump(mode="json"),
            "error_decision": error_dec_dict,
            "evidence_clip_relpath": f"evidence_clips/{error_id}.mp4",
        }
        out_json.write_text(json.dumps(doc, indent=2))
        results.append(doc)

    return {
        "match_id": manifest.match_id,
        "device": resolved_device,
        "ball_backend": backend.name,
        "tracked_count": len(results),
        "expected_error_count": manifest.expected_error_count,
        "results": results,
        "error_decisions": error_decisions_out,
    }


__all__ = [
    "BallDetectorBackend",
    "BallObservation",
    "CourtCalibration",
    "DEFAULT_FEATURE_NAMES",
    "DEFAULT_MODEL_VERSION",
    "DEFAULT_TRACKNET_ONNX_PATH",
    "DecisionModelConfig",
    "DecisionReasonCode",
    "DeviceName",
    "ErrorCandidate",
    "ErrorDecision",
    "ErrorDecisionLabel",
    "ErrorEvidence",
    "ErrorOutcomeType",
    "IdentityMatcher",
    "KinematicStopCandidate",
    "MODEL_SCHEMA_VERSION",
    "NET_Y_M",
    "PersonDetection",
    "PlayerTrackObservation",
    "PointEventInput",
    "TrackNetONNXBackend",
    "associate_person_detections",
    "build_7tap_measurement",
    "check_post_event_rally_continuation",
    "classify_bounce",
    "compute_bounce_clearance",
    "compute_brier_score",
    "compute_nll",
    "create_ball_backend",
    "decide_errors",
    "default_decision_model",
    "detect_ball_events",
    "detect_court_calibration",
    "detect_court_players",
    "detect_kinematic_stops",
    "detect_rally_continuation",
    "detect_scene_cuts",
    "extract_error_evidence",
    "fit_logistic_weights",
    "generate_error_candidates",
    "image_to_court_m",
    "is_valid_homography_geometry",
    "point_in_polygon",
    "project_net_band_polygon",
    "project_player_position",
    "refine_contact_frame",
    "refine_exit_states",
    "render_evidence_clip",
    "resolve_ball_model_path",
    "resolve_device",
    "resolve_pose_model_path",
    "run_gpu_tracking",
    "score_error_probability",
    "segment_points",
    "select_contact_pose",
    "track_ball_sequence",
    "tracking_available",
    "uncertainty_at_point",
    "verify_calibration_drift",
    "verify_error_candidate",
]

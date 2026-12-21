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
    TrackNetONNXBackend,
    create_ball_backend,
    detect_ball_events,
    resolve_ball_model_path,
    track_ball_sequence,
)
from .court_geom import (
    CourtCalibration,
    classify_bounce,
    detect_court_calibration,
    verify_calibration_drift,
)
from ..pose import FramePose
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
from .point_segmenter import PointEventInput, segment_points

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

    results: list[dict[str, Any]] = []
    cached_cal: CourtCalibration | None = None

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
            }
            out_json.write_text(json.dumps(doc, indent=2))
            results.append(doc)
            continue

        clip_path = clips_dir / f"{error_id}.mp4"
        if not clip_path.is_file():
            start_s = max(0.0, float(t_contact) - pre_shot_s)
            end_s = (
                float(err.t_result_s) + post_result_s
                if err.t_result_s is not None
                else float(t_contact) + flight_fallback_s + post_result_s
            )
            created = _extract_source_window(src, start_s, end_s, clip_path)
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
            }
            out_json.write_text(json.dumps(doc, indent=2))
            results.append(doc)
            continue

        # 1) Court calibration + drift check
        if cached_cal is None:
            cached_cal = detect_court_calibration(frames[0], manual_corners=manual_corners)
        cal = cached_cal
        drift = verify_calibration_drift(frames, cal) if cal is not None else None

        # 2) Frame-by-frame ball tracking (honest occlusion states)
        ball_obs: list[BallObservation] = track_ball_sequence(frames, backend, fps=fps)
        events = detect_ball_events(ball_obs, court_cal=cal)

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

        # 4) Choose contact frame near mid-clip / nominal offset & build 7-tap measurements
        contact_idx = min(len(ball_obs) - 1, max(0, int(round(pre_shot_s * fps))))
        contact_ball = ball_obs[contact_idx] if ball_obs else None
        incoming = ball_obs[:contact_idx] if contact_idx > 0 else []
        contact_pose, contact_pose_meta = select_contact_pose(player_obs, contact_idx)

        bounce_ev = next((e for e in events if e.frame_idx >= contact_idx), None)
        bounce_call = None
        if bounce_ev is not None:
            if bounce_ev.kind == "net_contact_candidate":
                bounce_call = classify_bounce(
                    bounce_ev.x_m, bounce_ev.y_m, "far", cal, is_net_contact=True, evidence_frame_idx=bounce_ev.frame_idx
                )
            else:
                bounce_call = classify_bounce(
                    bounce_ev.x_m, bounce_ev.y_m, "far", cal, evidence_frame_idx=bounce_ev.frame_idx
                )

        measured_taps = build_7tap_measurement(
            contact_pose=contact_pose,
            contact_ball_obs=contact_ball,
            incoming_ball_obs=incoming,
            court_cal=cal,
            handedness=manifest.tracked_player.handedness,
            bounce_call=bounce_call,
            evidence_frame_idx=contact_idx,
        )

        # 5) Render full-native-res evidence overlay clip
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
            "summary": {
                "observed_frames": observed_count,
                "occluded_frames": occluded_count,
                "lost_or_oof_frames": lost_count,
            },
            "ball_observations": [o.to_dict() for o in ball_obs],
            "ball_events": [e.to_dict() for e in events],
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
    }


__all__ = [
    "BallDetectorBackend",
    "BallObservation",
    "CourtCalibration",
    "DEFAULT_TRACKNET_ONNX_PATH",
    "DeviceName",
    "IdentityMatcher",
    "PersonDetection",
    "PlayerTrackObservation",
    "PointEventInput",
    "TrackNetONNXBackend",
    "associate_person_detections",
    "build_7tap_measurement",
    "classify_bounce",
    "create_ball_backend",
    "detect_ball_events",
    "detect_court_calibration",
    "detect_court_players",
    "render_evidence_clip",
    "resolve_ball_model_path",
    "resolve_device",
    "resolve_pose_model_path",
    "run_gpu_tracking",
    "segment_points",
    "select_contact_pose",
    "track_ball_sequence",
    "tracking_available",
    "verify_calibration_drift",
]

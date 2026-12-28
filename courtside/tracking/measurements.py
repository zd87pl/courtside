"""Assemble strict TennisError 7-tap measurements from GPU CV outputs.

Every uncertain, occluded, low-homography, or low-confidence measurement is
returned as ``MeasuredValue(value=None, uncertain=True, reason=...)`` — NEVER
guessed or filled with a proxy.

Crucially:
- ``strike_zone`` NEVER falls back to ``wrist_proxy``.
- ``ball_received`` conservatively abstains when the incoming ball track is
  missing or ambiguous.
- ``court_zone`` and ``runway`` come strictly from player ankle coordinates,
  never from ball landing position.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence

import numpy as np

from ..ball import body_lines
from ..pose import CONF_MIN, FramePose, L_ANK, L_HIP, L_SHO, L_WRI, R_ANK, R_HIP, R_SHO, R_WRI, ankle_midpoint
from ..tenniserror_map import resolve_wing, tenniserror_strike_zone
from ..tenniserror_schema import (
    BallReceived,
    CourtZone,
    ErrorResult,
    Handedness,
    MeasuredValue,
    Runway,
    RunwaySide,
    StrikeZone,
    TennisError7Tap,
    Wing,
    make_measured,
)
from .ball_tracker import BallObservation
from .court_geom import (
    CourtCalibration,
    image_to_court_m,
    is_valid_homography_geometry,
    project_player_position,
)


def _res_scale(frame_height: int | None) -> float:
    if frame_height is None or float(frame_height) <= 0.0:
        return 1.0
    return float(max(0.15, float(frame_height) / 1080.0))


def _infer_frame_height(
    frame_height: int | None,
    court_cal: CourtCalibration | None,
) -> int | None:
    if frame_height is not None and int(frame_height) > 0:
        return int(frame_height)
    if court_cal is not None and court_cal.frame_size is not None and len(court_cal.frame_size) == 2:
        fh = int(court_cal.frame_size[1])
        if fh > 0:
            return fh
    return None


def _ankle_line_y(pose: FramePose) -> float | None:
    ys = [float(pose.kpts[i, 1]) for i in (L_ANK, R_ANK) if float(pose.kpts[i, 2]) >= CONF_MIN]
    return float(np.mean(ys)) if ys else None


def _contact_side_relative_to_torso(
    pose: FramePose,
    ball_obs: BallObservation | None,
    *,
    player_half: str | None = None,
    frame_height: int | None = None,
) -> tuple[str | None, float]:
    """Determine ``left``/``right`` striking side relative to torso center."""
    k = pose.kpts
    if (
        float(k[L_SHO, 2]) < CONF_MIN
        or float(k[R_SHO, 2]) < CONF_MIN
    ):
        return None, 0.0
    torso_cx = float((k[L_SHO, 0] + k[R_SHO, 0]) * 0.5)
    shoulder_w = abs(float(k[R_SHO, 0] - k[L_SHO, 0]))
    s_h = _res_scale(frame_height)
    if shoulder_w < 12.0 * s_h:
        return None, 0.0

    # Use observed ball position at contact if available (most reliable)
    if ball_obs is not None and ball_obs.state == "observed" and ball_obs.x_px is not None:
        dx = float(ball_obs.x_px) - torso_cx
        if abs(dx) < 0.35 * shoulder_w:
            # Too frontal/centered — abstain!
            return None, 0.25
        # Prefer explicit court half over image shoulder ordering:
        # near-half player faces away from camera (own right = image-right);
        # far-half player faces camera (own right = image-left).
        if player_half == "near":
            side = "right" if dx > 0 else "left"
        elif player_half == "far":
            side = "right" if dx < 0 else "left"
        else:
            facing_camera = True
            if float(k[L_HIP, 2]) >= CONF_MIN and float(k[R_HIP, 2]) >= CONF_MIN:
                # Standard COCO convention: when player faces camera, L_SHO is image-right
                facing_camera = float(k[L_SHO, 0]) >= float(k[R_SHO, 0])
            if facing_camera:
                side = "right" if dx < 0 else "left"
            else:
                side = "right" if dx > 0 else "left"
        conf = float(np.clip(0.55 + 0.35 * min(1.0, abs(dx) / (1.5 * shoulder_w)), 0.55, 0.90))
        return side, conf

    # Without observed ball, do not guess wing from ambiguous wrists alone
    if float(k[L_WRI, 2]) < CONF_MIN and float(k[R_WRI, 2]) < CONF_MIN:
        return None, 0.0
    return None, 0.0


def _estimate_ball_received(
    incoming_observations: Sequence[BallObservation] | None,
    *,
    lateral_displacement_m: float | None = None,
    contact_ball_obs: BallObservation | None = None,
    pose: FramePose | None = None,
    court_cal: CourtCalibration | None = None,
    frame_height: int | None = None,
    min_observed_points: int = 4,
    min_confidence: float = 0.55,
) -> MeasuredValue[BallReceived]:
    """Conservatively classify incoming ball difficulty (easy/normal/difficult).

    Returns ``value=None, uncertain=True`` when incoming ball track is missing
    or ambiguous. Prefers court-plane m/s when a valid ``court_cal`` is
    available; otherwise scales px/s thresholds by ``frame_h / 1080.0``.
    """
    if not incoming_observations:
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.0,
            source="gpu_cv",
            reason="incoming_ball_track_missing",
        )

    obs = [
        o for o in incoming_observations
        if o.state == "observed" and o.x_px is not None and o.y_px is not None
    ]
    if len(obs) < min_observed_points:
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.0,
            source="gpu_cv",
            reason="insufficient_incoming_ball_observations",
        )

    obs.sort(key=lambda o: o.frame_idx)
    dt = max(1e-4, obs[-1].t_s - obs[0].t_s)
    eff_frame_h = _infer_frame_height(frame_height, court_cal)
    s_h = _res_scale(eff_frame_h)

    speeds_px: list[float] = []
    for a, b in zip(obs[:-1], obs[1:]):
        ddt = max(1e-4, b.t_s - a.t_s)
        assert a.x_px is not None and a.y_px is not None
        assert b.x_px is not None and b.y_px is not None
        speeds_px.append(float(np.hypot(b.x_px - a.x_px, b.y_px - a.y_px)) / ddt)
    median_speed_px = float(np.median(speeds_px)) if speeds_px else 0.0

    used_court_mps = False
    median_speed_m: float | None = None
    if (
        court_cal is not None
        and lateral_displacement_m is not None
        and court_cal.reprojection_score >= 0.70
        and (court_cal.method == "manual_corners" or court_cal.line_support_score >= 0.30)
        and is_valid_homography_geometry(court_cal)
    ):
        court_pts = [
            image_to_court_m(court_cal, (float(o.x_px), float(o.y_px)))  # type: ignore[arg-type]
            for o in obs
        ]
        speeds_m: list[float] = []
        for a_o, b_o, a_m, b_m in zip(obs[:-1], obs[1:], court_pts[:-1], court_pts[1:]):
            if a_m is None or b_m is None:
                continue
            ddt = max(1e-4, b_o.t_s - a_o.t_s)
            speeds_m.append(float(np.hypot(b_m[0] - a_m[0], b_m[1] - a_m[1])) / ddt)
        if len(speeds_m) >= 2:
            median_speed_m = float(np.median(speeds_m))
            used_court_mps = True

    # Score clear cues conservatively
    score = 0.0
    if lateral_displacement_m is not None:
        if lateral_displacement_m >= 3.0:
            score += 2.0
        elif lateral_displacement_m >= 1.5:
            score += 1.0
        elif lateral_displacement_m <= 0.6:
            score -= 1.0

    if used_court_mps and median_speed_m is not None:
        if median_speed_m >= 22.0:
            score += 1.5
        elif median_speed_m <= 11.0:
            score -= 1.0
    else:
        if median_speed_px >= 900.0 * s_h:
            score += 1.5
        elif median_speed_px <= 320.0 * s_h:
            score -= 1.0

    # Require contact ball to be known for high/low height difficulty cues
    if contact_ball_obs is not None and contact_ball_obs.state == "observed" and pose is not None:
        lines = body_lines(pose)
        if lines and contact_ball_obs.y_px is not None:
            if contact_ball_obs.y_px > lines["knee"] or contact_ball_obs.y_px < lines["shoulder"] - 20.0 * s_h:
                score += 1.0

    if dt < 0.08 or lateral_displacement_m is None:
        # Missing movement context -> abstain on borderline cases
        if score >= 1.5:
            return make_measured(
                "difficult",
                source="gpu_cv",
                confidence=0.60,
                min_confidence=min_confidence,
                reason="high_incoming_speed_cue",
            )
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.35,
            source="gpu_cv",
            reason="ambiguous_incoming_ball_difficulty",
        )

    if score >= 2.0:
        val: BallReceived = "difficult"
        conf = 0.72
    elif score <= -1.25:
        val = "easy"
        conf = 0.68
    else:
        val = "normal"
        conf = 0.62

    reason_suffix = "_mps" if used_court_mps else ""
    return make_measured(
        val,
        source="gpu_cv",
        confidence=conf,
        min_confidence=min_confidence,
        reason=f"cue_score_{score:.2f}{reason_suffix}",
    )


def build_7tap_measurement(
    *,
    contact_pose: FramePose | None = None,
    contact_ball_obs: BallObservation | None = None,
    incoming_ball_obs: Sequence[BallObservation] | None = None,
    court_cal: CourtCalibration | None = None,
    handedness: Handedness | None = None,
    lateral_displacement_m: float | None = None,
    bounce_call: MeasuredValue[str] | None = None,
    return_of_serve: MeasuredValue[bool] | None = None,
    evidence_frame_idx: int | None = None,
    min_confidence: float = 0.5,
    error_decision: Any | None = None,
    player_half: str | None = None,
    rally_continued: bool | None = None,
    frame_height: int | None = None,
) -> TennisError7Tap:
    """Assemble ``TennisError7Tap`` with strict blank/``None`` uncertainty gating.

    NEVER uses ``wrist_proxy`` fallback for ``strike_zone``.
    """
    eff_frame_h = _infer_frame_height(frame_height, court_cal)

    # 1) Player standing court_zone (1..5), runway (A..C), runway_side
    ankle_px = ankle_midpoint(contact_pose) if contact_pose is not None else None
    pos = project_player_position(ankle_px, court_cal, lateral_displacement_m=lateral_displacement_m)
    if pos["uncertain"] or pos["court_zone"] is None:
        cz_mv: MeasuredValue[CourtZone] = MeasuredValue(
            value=None,
            uncertain=True,
            confidence=pos["confidence"],
            source="gpu_cv",
            reason=pos["reason"],
            evidence_frame_idx=evidence_frame_idx,
        )
        rw_mv: MeasuredValue[Runway] = MeasuredValue(
            value=None,
            uncertain=True,
            confidence=pos["confidence"],
            source="gpu_cv",
            reason=pos["reason"],
            evidence_frame_idx=evidence_frame_idx,
        )
        rside_mv: MeasuredValue[RunwaySide] = MeasuredValue(
            value=None,
            uncertain=True,
            confidence=pos["confidence"],
            source="gpu_cv",
            reason=pos["reason"],
            evidence_frame_idx=evidence_frame_idx,
        )
    else:
        cz_mv = make_measured(
            pos["court_zone"],
            source="gpu_cv",
            confidence=pos["confidence"],
            min_confidence=min_confidence,
            reason=pos["reason"],
            evidence_frame_idx=evidence_frame_idx,
        )
        rw_mv = make_measured(
            pos["runway"],
            source="gpu_cv",
            confidence=pos["confidence"],
            min_confidence=min_confidence,
            reason=pos["reason"],
            evidence_frame_idx=evidence_frame_idx,
        )
        rside_mv = make_measured(
            pos["runway_side"],
            source="gpu_cv",
            confidence=pos["confidence"],
            min_confidence=min_confidence,
            reason=pos["reason"],
            evidence_frame_idx=evidence_frame_idx,
        )

    # 2) Wing (FH / BH) relative to handedness
    wing_val: Wing | None = None
    wing_conf = 0.0
    wing_reason = "missing_pose_or_handedness"
    if contact_pose is not None and handedness is not None:
        side, side_conf = _contact_side_relative_to_torso(
            contact_pose,
            contact_ball_obs,
            player_half=player_half,
            frame_height=eff_frame_h,
        )
        if side is None:
            wing_reason = "contact_side_ambiguous_or_ball_occluded"
        else:
            wing_val = resolve_wing(side, handedness)
            wing_conf = side_conf
            wing_reason = "resolved_from_observed_ball_and_handedness" if wing_val else "wing_resolution_failed"
    wing_mv: MeasuredValue[Wing] = make_measured(
        wing_val,
        source="gpu_cv",
        confidence=wing_conf,
        min_confidence=min_confidence,
        reason=wing_reason,
        evidence_frame_idx=evidence_frame_idx,
    )

    # 3) Strike zone (1..5): NEVER wrist_proxy!
    sz_val: StrikeZone | None = None
    sz_conf = 0.0
    sz_reason = "ball_occluded_at_contact"
    if contact_ball_obs is None or contact_ball_obs.state != "observed" or contact_ball_obs.y_px is None:
        sz_reason = (
            f"ball_{contact_ball_obs.state}_at_contact"
            if contact_ball_obs is not None
            else "ball_missing_at_contact"
        )
    elif contact_pose is None:
        sz_reason = "missing_pose_at_contact"
    else:
        lines = body_lines(contact_pose)
        if lines is None:
            sz_reason = "missing_body_lines"
        else:
            ank_y = _ankle_line_y(contact_pose)
            if ank_y is not None:
                lines["ankle"] = ank_y
            sz_val = tenniserror_strike_zone(
                contact_ball_obs.y_px,
                lines,
                is_wrist_proxy=False,
                confidence=contact_ball_obs.confidence,
                min_confidence=min_confidence,
            )
            sz_conf = contact_ball_obs.confidence if sz_val is not None else min(contact_ball_obs.confidence, 0.45)
            sz_reason = "measured_from_observed_ball" if sz_val is not None else "below_confidence_threshold"
    sz_mv: MeasuredValue[StrikeZone] = make_measured(
        sz_val,
        source="gpu_cv",
        confidence=sz_conf,
        min_confidence=min_confidence,
        reason=sz_reason,
        evidence_frame_idx=evidence_frame_idx,
    )

    # 4) Incoming ball received difficulty (easy / normal / difficult)
    recv_mv = _estimate_ball_received(
        incoming_ball_obs,
        lateral_displacement_m=lateral_displacement_m,
        contact_ball_obs=contact_ball_obs,
        pose=contact_pose,
        court_cal=court_cal,
        frame_height=eff_frame_h,
        min_confidence=min_confidence,
    )

    # 5) Return of serve
    if return_of_serve is not None:
        ros_mv = return_of_serve
    else:
        ros_mv = MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.0,
            source="gpu_cv",
            reason="point_context_missing",
            evidence_frame_idx=evidence_frame_idx,
        )

    # 6) Result (wide / long / net)
    if error_decision is not None:
        res_mv = error_decision.to_measured_result(
            source="gpu_cv",
            evidence_frame_idx=evidence_frame_idx,
        )
    elif rally_continued is True:
        res_mv = MeasuredValue(
            value=None,
            uncertain=True,
            confidence=0.0,
            source="gpu_cv",
            reason="rally_continued_after_shot",
            evidence_frame_idx=evidence_frame_idx,
        )
    else:
        result_map: dict[str, ErrorResult] = {
            "out_wide": "wide",
            "wide": "wide",
            "out_long": "long",
            "long": "long",
            "net": "net",
        }
        if bounce_call is None or bounce_call.uncertain or bounce_call.value is None:
            res_mv = MeasuredValue(
                value=None,
                uncertain=True,
                confidence=0.0 if bounce_call is None else (bounce_call.confidence or 0.0),
                source="gpu_cv",
                reason=bounce_call.reason if bounce_call is not None else "bounce_result_missing",
                evidence_frame_idx=evidence_frame_idx,
            )
        else:
            mapped_res = result_map.get(str(bounce_call.value))
            if mapped_res is None:
                # e.g., bounce was "in" — not a wide/long/net error
                res_mv = MeasuredValue(
                    value=None,
                    uncertain=True,
                    confidence=bounce_call.confidence or 0.0,
                    source="gpu_cv",
                    reason=f"non_error_bounce_call:{bounce_call.value}",
                    evidence_frame_idx=evidence_frame_idx,
                )
            else:
                res_mv = make_measured(
                    mapped_res,
                    source="gpu_cv",
                    confidence=bounce_call.confidence,
                    min_confidence=min_confidence,
                    reason=bounce_call.reason,
                    evidence_frame_idx=evidence_frame_idx,
                )

    return TennisError7Tap(
        ball_received=recv_mv,
        court_zone=cz_mv,
        runway=rw_mv,
        runway_side=rside_mv,
        wing=wing_mv,
        strike_zone=sz_mv,
        return_of_serve=ros_mv,
        result=res_mv,
    )

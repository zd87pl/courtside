"""Pure-stdlib calibrated error decision model for Courtside x TennisError.

Two-stage architecture:
- Stage 1 (``generate_error_candidates``): high-recall union + temporal
  deduplication across tracking bounces, net-contact candidates, kinematic
  stops, double-fault serve states, VLM proposals (including low-confidence),
  and immutable manifest rows.
- Stage 2 (``verify_error_candidate`` / ``decide_errors``): strict deterministic
  TEM physics & honesty hard gates followed by a calibrated L2-regularized
  logistic scorer with temperature scaling.

CRITICAL: This module uses Python standard library ONLY at import time (no
``numpy``, ``scipy``, ``sklearn``, ``cv2``, ``torch``, or ``ultralytics``).
``ErrorDecision.to_measured_result()`` lazily imports ``MeasuredValue`` from
``courtside.tenniserror_schema``, which is itself free of heavy CV libraries.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Sequence

MODEL_SCHEMA_VERSION: str = "error_decision.v1"
DEFAULT_MODEL_VERSION: str = "tem-logistic-v1.0"

ErrorDecisionLabel = Literal["confirmed_error", "rejected_non_error", "uncertain"]
ErrorOutcomeType = Literal["wide", "long", "net", "double_fault"]

_VALID_DECISIONS: tuple[str, ...] = (
    "confirmed_error",
    "rejected_non_error",
    "uncertain",
)
_VALID_OUTCOMES: tuple[str, ...] = ("wide", "long", "net", "double_fault")
_VALID_TENNISERROR_RESULTS: tuple[str, ...] = ("wide", "long", "net")
_VALID_SOURCES: tuple[str, ...] = (
    "tracking_bounce",
    "tracking_net",
    "tracking_stop",
    "vlm_proposal",
    "manifest_row",
    "double_fault",
    "fusion",
)
_VLM_CONF_STR_MAP: dict[str, float] = {
    "low": 0.33,
    "medium": 0.66,
    "high": 0.90,
}
_SOURCE_PRIORITY: dict[str, int] = {
    "manifest_row": 0,
    "double_fault": 1,
    "tracking_net": 2,
    "tracking_bounce": 3,
    "tracking_stop": 4,
    "fusion": 5,
    "vlm_proposal": 6,
}
_NON_OBSERVED_STATES: frozenset[str] = frozenset({"occluded", "out_of_frame", "lost"})
_BORDERLINE_TIEBREAK_MAX_DELTA: float = 0.12
_NET_SPEED_DROP_MAX: float = 0.65
_VLM_HIGH_CONFLICT_CONF: float = 0.80


class DecisionReasonCode:
    """Machine-readable snake_case reason codes for Stage 2 error verification."""

    # Confirming
    NET_CONTACT_VERIFIED = "net_contact_verified"
    BOUNCE_OUT_WIDE_VERIFIED = "bounce_out_wide_verified"
    BOUNCE_OUT_LONG_VERIFIED = "bounce_out_long_verified"
    DOUBLE_FAULT_VERIFIED = "double_fault_verified"
    KINEMATIC_STOP_AND_DEAD_BALL = "kinematic_stop_and_dead_ball"
    MULTI_SIGNAL_CONSENSUS = "multi_signal_consensus"

    # Rejecting
    RALLY_CONTINUED_AFTER_SHOT = "rally_continued_after_shot"
    BOUNCE_IN_BOUNDS_VERIFIED = "bounce_in_bounds_verified"
    STATIC_DISTRACTOR_REJECTED = "static_distractor_rejected"
    STATIONARY_BALL_REJECTED = "stationary_ball_rejected"
    VELOCITY_OUTLIER_REJECTED = "velocity_outlier_rejected"
    NO_KINEMATIC_EVENT_IN_WINDOW = "no_kinematic_event_in_window"
    VLM_ONLY_UNCORROBORATED_REJECTED = "vlm_only_uncorroborated_rejected"

    # Uncertain
    HOMOGRAPHY_UNAVAILABLE_OR_LOW_SCORE = "homography_unavailable_or_low_score"
    TOO_CLOSE_TO_LINE_FOR_MONOCULAR_CV = "too_close_to_line_for_monocular_cv"
    BALL_OCCLUDED_AT_EVENT = "ball_occluded_at_event"
    INSUFFICIENT_OBSERVED_FRAMES = "insufficient_observed_frames"
    PLAYER_IDENTITY_UNCERTAIN = "player_identity_uncertain"
    TRACKING_VLM_CONFLICT = "tracking_vlm_conflict"
    CAMERA_DRIFT_DETECTED = "camera_drift_detected"
    AMBIGUOUS_TARGET_HALF = "ambiguous_target_half"
    BOUNCE_ON_HITTER_HALF = "bounce_on_hitter_half"
    NET_CONTACT_UNVERIFIED_NO_HOMOGRAPHY = "net_contact_unverified_no_homography"
    LOW_CALIBRATED_CONFIDENCE = "low_calibrated_confidence"
    VLM_ONLY_BALL_OCCLUDED = "vlm_only_ball_occluded"
    VLM_UNAVAILABLE = "vlm_unavailable"
    AMBIGUOUS_ERROR_TYPE = "ambiguous_error_type"
    BORDERLINE_VLM_TIEBREAK_UNRESOLVED = "borderline_vlm_tiebreak_unresolved"


DEFAULT_FEATURE_NAMES: tuple[str, ...] = (
    "observed_coverage",
    "ball_confidence_mean",
    "ball_occluded_at_event",
    "contact_refined",
    "bounce_out_evidence",
    "bounce_in_evidence",
    "bounce_out_margin_clamped",
    "bounce_in_margin_clamped",
    "homography_quality",
    "net_verified_evidence",
    "net_speed_loss",
    "net_downward_frames_norm",
    "kinematic_stop_signal",
    "double_fault_signal",
    "distractor_penalty",
    "rally_continuation_signal",
    "vlm_error_support",
    "vlm_result_match",
    "vlm_in_play_penalty",
    "player_identity_uncertain_flag",
)

# Conservative, physically interpretable default weights (means=0, stds=1).
_DEFAULT_WEIGHTS: tuple[float, ...] = (
    0.45,   # observed_coverage
    0.35,   # ball_confidence_mean
    -1.50,  # ball_occluded_at_event
    0.25,   # contact_refined
    2.85,   # bounce_out_evidence
    -2.60,  # bounce_in_evidence
    0.95,   # bounce_out_margin_clamped
    -0.80,  # bounce_in_margin_clamped
    0.35,   # homography_quality
    2.80,   # net_verified_evidence
    0.65,   # net_speed_loss
    0.45,   # net_downward_frames_norm
    1.85,   # kinematic_stop_signal
    5.20,   # double_fault_signal
    -3.60,  # distractor_penalty
    -3.40,  # rally_continuation_signal
    0.85,   # vlm_error_support
    0.45,   # vlm_result_match
    -1.25,  # vlm_in_play_penalty
    -0.70,  # player_identity_uncertain_flag
)
_DEFAULT_BIAS: float = -2.15


# ---------------------------------------------------------------------------
# Pure-stdlib helpers
# ---------------------------------------------------------------------------


def _is_finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _as_float(value: Any, default: float | None = None) -> float | None:
    if _is_finite(value):
        return float(value)
    return default


def _as_int(value: Any, default: int | None = None) -> int | None:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if _is_finite(value):
        return int(round(float(value)))
    return default


def _clamp(value: float, lo: float, hi: float) -> float:
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        if z > 60.0:
            return 1.0
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    if z < -60.0:
        return 0.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _obj_to_dict(obj: Any) -> dict[str, Any] | None:
    if obj is None:
        return None
    if isinstance(obj, dict):
        return _json_safe(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _json_safe(obj.to_dict())
    if hasattr(obj, "model_dump") and callable(obj.model_dump):
        return _json_safe(obj.model_dump(mode="json"))
    if hasattr(obj, "__dict__"):
        return _json_safe(dict(vars(obj)))
    return None


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return _json_safe(value.to_dict())
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return _json_safe(value.model_dump(mode="json"))
    return str(value)


def _normalize_outcome(value: Any) -> str:
    if value is None:
        return "unknown"
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "wide": "wide",
        "out_wide": "wide",
        "long": "long",
        "out_long": "long",
        "net": "net",
        "double_fault": "double_fault",
        "df": "double_fault",
        "in": "in_play",
        "in_play": "in_play",
        "in_bounds": "in_play",
    }
    return mapping.get(text, "unknown")


def _parse_vlm_confidence(value: Any) -> float:
    if isinstance(value, str):
        return _VLM_CONF_STR_MAP.get(value.strip().lower(), 0.0)
    num = _as_float(value)
    if num is None:
        return 0.0
    return _clamp(num, 0.0, 1.0)


def _dedupe_codes(codes: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for code in codes:
        if code and code not in seen:
            seen.add(code)
            out.append(code)
    return out


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ErrorCandidate:
    """Stage 1 error candidate produced from tracking, VLM, or manifest inputs."""

    candidate_id: str
    source: str
    t_event_s: float
    t_contact_s: float | None = None
    frame_idx: int | None = None
    proposed_result: str = "unknown"
    ball_event: dict[str, Any] | None = None
    vlm_stroke: dict[str, Any] | None = None
    window_s: float = 0.5
    provenance: list[str] = field(default_factory=list)
    error_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in _VALID_SOURCES:
            raise ValueError(
                f"Invalid ErrorCandidate.source {self.source!r}; expected one of {_VALID_SOURCES}"
            )
        if not _is_finite(self.t_event_s):
            raise ValueError(f"t_event_s must be finite, got {self.t_event_s!r}")
        self.t_event_s = float(self.t_event_s)
        if self.t_contact_s is not None:
            if not _is_finite(self.t_contact_s):
                raise ValueError(f"t_contact_s must be finite, got {self.t_contact_s!r}")
            self.t_contact_s = float(self.t_contact_s)
        if not _is_finite(self.window_s) or float(self.window_s) <= 0.0:
            raise ValueError(f"window_s must be positive finite, got {self.window_s!r}")
        self.window_s = float(self.window_s)
        norm_res = _normalize_outcome(self.proposed_result)
        self.proposed_result = norm_res if norm_res in _VALID_OUTCOMES else "unknown"
        if not self.provenance:
            self.provenance = [self.source]
        else:
            self.provenance = _dedupe_codes(self.provenance)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "source": self.source,
            "t_event_s": self.t_event_s,
            "t_contact_s": self.t_contact_s,
            "frame_idx": self.frame_idx,
            "proposed_result": self.proposed_result,
            "ball_event": _json_safe(self.ball_event),
            "vlm_stroke": _json_safe(self.vlm_stroke),
            "window_s": self.window_s,
            "provenance": list(self.provenance),
            "error_id": self.error_id,
            "metadata": _json_safe(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ErrorCandidate":
        return cls(
            candidate_id=str(data["candidate_id"]),
            source=str(data["source"]),
            t_event_s=float(data["t_event_s"]),
            t_contact_s=_as_float(data.get("t_contact_s")),
            frame_idx=_as_int(data.get("frame_idx")),
            proposed_result=str(data.get("proposed_result", "unknown")),
            ball_event=dict(data["ball_event"]) if isinstance(data.get("ball_event"), dict) else None,
            vlm_stroke=dict(data["vlm_stroke"]) if isinstance(data.get("vlm_stroke"), dict) else None,
            window_s=float(data.get("window_s", 0.5)),
            provenance=list(data.get("provenance") or []),
            error_id=str(data["error_id"]) if data.get("error_id") is not None else None,
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class ErrorEvidence:
    """Explicit interpretable multi-signal features for Stage 2 verification."""

    # Trajectory continuity / coverage
    observed_frames: int = 0
    observed_coverage: float = 0.0
    max_occluded_gap: int = 0
    ball_confidence_min: float = 0.0
    ball_confidence_mean: float = 0.0
    ball_occluded_at_event: bool = False

    # Racket-contact kinematics
    contact_refined: bool = False
    contact_dist_torso: float | None = None
    contact_angle_deg: float | None = None

    # Bounce geometry
    has_bounce_coords: bool = False
    homography_score: float = 0.0
    line_support_score: float = 0.0
    drift_ok: bool | None = None
    target_half_known: bool = False
    bounce_on_target_half: bool | None = None
    signed_clearance_m: float | None = None
    abs_clearance_m: float | None = None
    uncertainty_m: float = 0.25
    line_margin_ratio: float | None = None
    bounce_result_hint: str | None = None  # in|wide|long|wrong_half|None

    # Net-band kinematics
    is_net_event: bool = False
    in_net_band: bool | None = None
    speed_drop_ratio: float | None = None
    downward_deflection: bool = False
    horiz_brake_or_reversal: bool = False
    post_net_drop_frames: int = 0
    vy_reversal_mag: float | None = None
    curvature_peak: float | None = None

    # Distractor & rally continuation
    is_static_distractor: bool = False
    is_stationary_ball: bool = False
    is_velocity_outlier: bool = False
    is_kinematic_stop: bool = False
    rally_continued: bool = False
    rally_continuation_frames: int = 0
    post_event_stroke_detected: bool = False
    net_crossed_back: bool = False
    is_double_fault: bool = False
    serve_number: int | None = None

    # Player identity / pose
    player_identity_conf: float | None = None
    player_identity_uncertain: bool = False

    # VLM context
    vlm_available: bool = False
    vlm_agrees_error: bool | None = None
    vlm_agrees_result: bool | None = None
    vlm_outcome_confidence: float = 0.0
    vlm_in_play_signal: bool = False

    def __post_init__(self) -> None:
        self.observed_frames = max(0, int(self.observed_frames))
        self.observed_coverage = _clamp(float(self.observed_coverage), 0.0, 1.0)
        self.max_occluded_gap = max(0, int(self.max_occluded_gap))
        self.ball_confidence_min = _clamp(float(self.ball_confidence_min), 0.0, 1.0)
        self.ball_confidence_mean = _clamp(float(self.ball_confidence_mean), 0.0, 1.0)
        unc = _as_float(self.uncertainty_m, 0.25)
        self.uncertainty_m = max(1e-6, unc if unc is not None else 0.25)
        self.post_net_drop_frames = max(0, int(self.post_net_drop_frames))
        self.rally_continuation_frames = max(0, int(self.rally_continuation_frames))
        self.homography_score = _clamp(float(self.homography_score), 0.0, 1.0)
        self.line_support_score = _clamp(float(self.line_support_score), 0.0, 1.0)
        self.vlm_outcome_confidence = _clamp(float(self.vlm_outcome_confidence), 0.0, 1.0)
        if self.player_identity_conf is not None and _is_finite(self.player_identity_conf):
            self.player_identity_conf = _clamp(float(self.player_identity_conf), 0.0, 1.0)
        if self.abs_clearance_m is None and self.signed_clearance_m is not None:
            self.abs_clearance_m = abs(float(self.signed_clearance_m))
        if self.line_margin_ratio is None and self.abs_clearance_m is not None:
            self.line_margin_ratio = float(self.abs_clearance_m) / max(self.uncertainty_m, 1e-6)
        if self.bounce_result_hint is not None:
            hint = str(self.bounce_result_hint).strip().lower()
            self.bounce_result_hint = hint if hint in ("in", "wide", "long", "wrong_half") else None

    def _derived_features(self) -> dict[str, float]:
        margin = self.line_margin_ratio
        if margin is None and self.abs_clearance_m is not None:
            margin = self.abs_clearance_m / max(self.uncertainty_m, 1e-6)
        margin_norm = _clamp(float(margin), 0.0, 5.0) / 5.0 if margin is not None else 0.0

        bounce_out = (
            self.has_bounce_coords
            and self.bounce_on_target_half is True
            and self.bounce_result_hint in ("wide", "long")
            and (self.signed_clearance_m is None or self.signed_clearance_m < 0.0)
            and (margin is None or margin >= 0.0)
        )
        bounce_in = (
            self.has_bounce_coords
            and self.bounce_on_target_half is True
            and self.bounce_result_hint == "in"
            and (self.signed_clearance_m is None or self.signed_clearance_m > 0.0)
        )

        has_geom = self.has_bounce_coords or (self.in_net_band is True)
        line_factor = 1.0 if self.line_support_score >= 0.30 else (self.line_support_score / 0.30)
        homography_quality = (self.homography_score * line_factor) if has_geom else 0.0

        has_net_decel = (
            (self.speed_drop_ratio is not None and self.speed_drop_ratio <= _NET_SPEED_DROP_MAX)
            or self.horiz_brake_or_reversal
        )
        has_net_drop = self.downward_deflection or self.post_net_drop_frames >= 2
        net_verified = self.is_net_event and self.in_net_band is True and has_net_decel and has_net_drop

        net_speed_loss = (
            _clamp(1.0 - float(self.speed_drop_ratio), 0.0, 1.0)
            if (self.is_net_event and self.speed_drop_ratio is not None)
            else 0.0
        )
        net_drop_norm = _clamp(self.post_net_drop_frames / 3.0, 0.0, 1.0) if self.is_net_event else 0.0

        distractor = (
            self.is_static_distractor
            or self.is_stationary_ball
            or self.is_velocity_outlier
        )
        rally_cont = (
            self.rally_continued
            or self.net_crossed_back
            or self.post_event_stroke_detected
        )
        vlm_err_support = (
            self.vlm_outcome_confidence
            if (self.vlm_available and self.vlm_agrees_error is True)
            else 0.0
        )
        vlm_res_match = (
            1.0 if (self.vlm_available and self.vlm_agrees_result is True) else 0.0
        )
        vlm_in_play_pen = (
            self.vlm_outcome_confidence
            if (self.vlm_available and self.vlm_in_play_signal)
            else 0.0
        )
        double_fault_sig = (
            1.0 if (self.is_double_fault and self.serve_number in (2, None)) else 0.0
        )

        return {
            "observed_coverage": self.observed_coverage,
            "ball_confidence_mean": self.ball_confidence_mean,
            "ball_occluded_at_event": 1.0 if self.ball_occluded_at_event else 0.0,
            "contact_refined": 1.0 if self.contact_refined else 0.0,
            "bounce_out_evidence": 1.0 if bounce_out else 0.0,
            "bounce_in_evidence": 1.0 if bounce_in else 0.0,
            "bounce_out_margin_clamped": margin_norm if bounce_out else 0.0,
            "bounce_in_margin_clamped": margin_norm if bounce_in else 0.0,
            "homography_quality": homography_quality,
            "net_verified_evidence": 1.0 if net_verified else 0.0,
            "net_speed_loss": net_speed_loss,
            "net_downward_frames_norm": net_drop_norm,
            "kinematic_stop_signal": 1.0 if self.is_kinematic_stop else 0.0,
            "double_fault_signal": double_fault_sig,
            "distractor_penalty": 1.0 if distractor else 0.0,
            "rally_continuation_signal": 1.0 if rally_cont else 0.0,
            "vlm_error_support": vlm_err_support,
            "vlm_result_match": vlm_res_match,
            "vlm_in_play_penalty": vlm_in_play_pen,
            "player_identity_uncertain_flag": 1.0 if self.player_identity_uncertain else 0.0,
        }

    def to_feature_vector(self, feature_names: Sequence[str] | None = None) -> list[float]:
        names = list(feature_names) if feature_names is not None else list(DEFAULT_FEATURE_NAMES)
        derived = self._derived_features()
        vec: list[float] = []
        for name in names:
            if name in derived:
                vec.append(float(derived[name]))
                continue
            if hasattr(self, name):
                raw = getattr(self, name)
                if raw is None:
                    vec.append(0.0)
                elif isinstance(raw, bool):
                    vec.append(1.0 if raw else 0.0)
                elif _is_finite(raw):
                    vec.append(float(raw))
                else:
                    raise ValueError(f"Non-numeric feature {name!r} with value {raw!r}")
                continue
            raise KeyError(f"Unknown ErrorEvidence feature name: {name!r}")
        return vec

    def to_dict(self) -> dict[str, Any]:
        return {
            "observed_frames": self.observed_frames,
            "observed_coverage": self.observed_coverage,
            "max_occluded_gap": self.max_occluded_gap,
            "ball_confidence_min": self.ball_confidence_min,
            "ball_confidence_mean": self.ball_confidence_mean,
            "ball_occluded_at_event": self.ball_occluded_at_event,
            "contact_refined": self.contact_refined,
            "contact_dist_torso": self.contact_dist_torso,
            "contact_angle_deg": self.contact_angle_deg,
            "has_bounce_coords": self.has_bounce_coords,
            "homography_score": self.homography_score,
            "line_support_score": self.line_support_score,
            "drift_ok": self.drift_ok,
            "target_half_known": self.target_half_known,
            "bounce_on_target_half": self.bounce_on_target_half,
            "signed_clearance_m": self.signed_clearance_m,
            "abs_clearance_m": self.abs_clearance_m,
            "uncertainty_m": self.uncertainty_m,
            "line_margin_ratio": self.line_margin_ratio,
            "bounce_result_hint": self.bounce_result_hint,
            "is_net_event": self.is_net_event,
            "in_net_band": self.in_net_band,
            "speed_drop_ratio": self.speed_drop_ratio,
            "downward_deflection": self.downward_deflection,
            "horiz_brake_or_reversal": self.horiz_brake_or_reversal,
            "post_net_drop_frames": self.post_net_drop_frames,
            "vy_reversal_mag": self.vy_reversal_mag,
            "curvature_peak": self.curvature_peak,
            "is_static_distractor": self.is_static_distractor,
            "is_stationary_ball": self.is_stationary_ball,
            "is_velocity_outlier": self.is_velocity_outlier,
            "is_kinematic_stop": self.is_kinematic_stop,
            "rally_continued": self.rally_continued,
            "rally_continuation_frames": self.rally_continuation_frames,
            "post_event_stroke_detected": self.post_event_stroke_detected,
            "net_crossed_back": self.net_crossed_back,
            "is_double_fault": self.is_double_fault,
            "serve_number": self.serve_number,
            "player_identity_conf": self.player_identity_conf,
            "player_identity_uncertain": self.player_identity_uncertain,
            "vlm_available": self.vlm_available,
            "vlm_agrees_error": self.vlm_agrees_error,
            "vlm_agrees_result": self.vlm_agrees_result,
            "vlm_outcome_confidence": self.vlm_outcome_confidence,
            "vlm_in_play_signal": self.vlm_in_play_signal,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ErrorEvidence":
        return cls(
            observed_frames=_as_int(data.get("observed_frames"), 0) or 0,
            observed_coverage=float(data.get("observed_coverage", 0.0)),
            max_occluded_gap=_as_int(data.get("max_occluded_gap"), 0) or 0,
            ball_confidence_min=float(data.get("ball_confidence_min", 0.0)),
            ball_confidence_mean=float(data.get("ball_confidence_mean", 0.0)),
            ball_occluded_at_event=bool(data.get("ball_occluded_at_event", False)),
            contact_refined=bool(data.get("contact_refined", False)),
            contact_dist_torso=_as_float(data.get("contact_dist_torso")),
            contact_angle_deg=_as_float(data.get("contact_angle_deg")),
            has_bounce_coords=bool(data.get("has_bounce_coords", False)),
            homography_score=float(data.get("homography_score", 0.0)),
            line_support_score=float(data.get("line_support_score", 0.0)),
            drift_ok=data.get("drift_ok") if isinstance(data.get("drift_ok"), bool) else None,
            target_half_known=bool(data.get("target_half_known", False)),
            bounce_on_target_half=(
                data.get("bounce_on_target_half")
                if isinstance(data.get("bounce_on_target_half"), bool)
                else None
            ),
            signed_clearance_m=_as_float(data.get("signed_clearance_m")),
            abs_clearance_m=_as_float(data.get("abs_clearance_m")),
            uncertainty_m=float(data.get("uncertainty_m", 0.25)),
            line_margin_ratio=_as_float(data.get("line_margin_ratio")),
            bounce_result_hint=data.get("bounce_result_hint"),
            is_net_event=bool(data.get("is_net_event", False)),
            in_net_band=data.get("in_net_band") if isinstance(data.get("in_net_band"), bool) else None,
            speed_drop_ratio=_as_float(data.get("speed_drop_ratio")),
            downward_deflection=bool(data.get("downward_deflection", False)),
            horiz_brake_or_reversal=bool(data.get("horiz_brake_or_reversal", False)),
            post_net_drop_frames=_as_int(data.get("post_net_drop_frames"), 0) or 0,
            vy_reversal_mag=_as_float(data.get("vy_reversal_mag")),
            curvature_peak=_as_float(data.get("curvature_peak")),
            is_static_distractor=bool(data.get("is_static_distractor", False)),
            is_stationary_ball=bool(data.get("is_stationary_ball", False)),
            is_velocity_outlier=bool(data.get("is_velocity_outlier", False)),
            is_kinematic_stop=bool(data.get("is_kinematic_stop", False)),
            rally_continued=bool(data.get("rally_continued", False)),
            rally_continuation_frames=_as_int(data.get("rally_continuation_frames"), 0) or 0,
            post_event_stroke_detected=bool(data.get("post_event_stroke_detected", False)),
            net_crossed_back=bool(data.get("net_crossed_back", False)),
            is_double_fault=bool(data.get("is_double_fault", False)),
            serve_number=_as_int(data.get("serve_number")),
            player_identity_conf=_as_float(data.get("player_identity_conf")),
            player_identity_uncertain=bool(data.get("player_identity_uncertain", False)),
            vlm_available=bool(data.get("vlm_available", False)),
            vlm_agrees_error=(
                data.get("vlm_agrees_error")
                if isinstance(data.get("vlm_agrees_error"), bool)
                else None
            ),
            vlm_agrees_result=(
                data.get("vlm_agrees_result")
                if isinstance(data.get("vlm_agrees_result"), bool)
                else None
            ),
            vlm_outcome_confidence=float(data.get("vlm_outcome_confidence", 0.0)),
            vlm_in_play_signal=bool(data.get("vlm_in_play_signal", False)),
        )


@dataclass
class DecisionModelConfig:
    """Versioned, JSON-serializable configuration for the logistic decision scorer."""

    model_version: str
    schema_version: str
    feature_names: list[str]
    means: list[float]
    stds: list[float]
    weights: list[float]
    bias: float
    temperature: float = 1.0
    tau_confirm: float = 0.78
    tau_reject: float = 0.30
    min_coverage: float = 0.40
    min_observed_frames: int = 4
    min_homography_score: float = 0.70
    min_line_support: float = 0.30
    max_occluded_gap: int = 1
    min_line_margin_ratio: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> "DecisionModelConfig":
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        if self.schema_version != MODEL_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {self.schema_version!r}; expected {MODEL_SCHEMA_VERSION!r}"
            )
        if not self.feature_names:
            raise ValueError("feature_names must be non-empty")
        if len(set(self.feature_names)) != len(self.feature_names):
            raise ValueError("feature_names must not contain duplicates")
        n = len(self.feature_names)
        if len(self.means) != n or len(self.stds) != n or len(self.weights) != n:
            raise ValueError(
                f"Vector length mismatch: features={n}, means={len(self.means)}, "
                f"stds={len(self.stds)}, weights={len(self.weights)}"
            )
        for label, vec in (("means", self.means), ("stds", self.stds), ("weights", self.weights)):
            for i, v in enumerate(vec):
                if not _is_finite(v):
                    raise ValueError(f"{label}[{i}] must be finite, got {v!r}")
        for i, s in enumerate(self.stds):
            if float(s) <= 0.0:
                raise ValueError(f"stds[{i}] must be > 0, got {s!r}")
        if not _is_finite(self.bias):
            raise ValueError(f"bias must be finite, got {self.bias!r}")
        if not _is_finite(self.temperature) or float(self.temperature) <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature!r}")
        if not (_is_finite(self.tau_reject) and _is_finite(self.tau_confirm)):
            raise ValueError("tau_reject and tau_confirm must be finite")
        if not (0.0 <= float(self.tau_reject) < float(self.tau_confirm) <= 1.0):
            raise ValueError(
                f"Expected 0 <= tau_reject < tau_confirm <= 1, "
                f"got tau_reject={self.tau_reject}, tau_confirm={self.tau_confirm}"
            )
        if not _is_finite(self.min_coverage) or not (0.0 <= float(self.min_coverage) <= 1.0):
            raise ValueError(f"min_coverage must be in [0, 1], got {self.min_coverage!r}")
        if isinstance(self.min_observed_frames, bool) or int(self.min_observed_frames) < 1:
            raise ValueError(f"min_observed_frames must be >= 1, got {self.min_observed_frames!r}")
        if not _is_finite(self.min_homography_score) or not (0.0 <= float(self.min_homography_score) <= 1.0):
            raise ValueError(
                f"min_homography_score must be in [0, 1], got {self.min_homography_score!r}"
            )
        if not _is_finite(self.min_line_support) or not (0.0 <= float(self.min_line_support) <= 1.0):
            raise ValueError(
                f"min_line_support must be in [0, 1], got {self.min_line_support!r}"
            )
        if isinstance(self.max_occluded_gap, bool) or int(self.max_occluded_gap) < 0:
            raise ValueError(f"max_occluded_gap must be >= 0, got {self.max_occluded_gap!r}")
        if not _is_finite(self.min_line_margin_ratio) or float(self.min_line_margin_ratio) < 0.0:
            raise ValueError(
                f"min_line_margin_ratio must be >= 0, got {self.min_line_margin_ratio!r}"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "model_version": self.model_version,
            "schema_version": self.schema_version,
            "feature_names": list(self.feature_names),
            "means": [float(x) for x in self.means],
            "stds": [float(x) for x in self.stds],
            "weights": [float(x) for x in self.weights],
            "bias": float(self.bias),
            "temperature": float(self.temperature),
            "tau_confirm": float(self.tau_confirm),
            "tau_reject": float(self.tau_reject),
            "min_coverage": float(self.min_coverage),
            "min_observed_frames": int(self.min_observed_frames),
            "min_homography_score": float(self.min_homography_score),
            "min_line_support": float(self.min_line_support),
            "max_occluded_gap": int(self.max_occluded_gap),
            "min_line_margin_ratio": float(self.min_line_margin_ratio),
            "metadata": _json_safe(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DecisionModelConfig":
        if not isinstance(data, dict):
            raise ValueError(f"DecisionModelConfig JSON must be an object, got {type(data).__name__}")
        required = ("model_version", "schema_version", "feature_names", "means", "stds", "weights", "bias")
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"DecisionModelConfig missing required keys: {', '.join(missing)}")
        for k in ("feature_names", "means", "stds", "weights"):
            if not isinstance(data[k], list):
                raise ValueError(f"DecisionModelConfig.{k} must be a list")
        cfg = cls(
            model_version=str(data["model_version"]),
            schema_version=str(data["schema_version"]),
            feature_names=[str(x) for x in data["feature_names"]],
            means=[float(x) for x in data["means"]],
            stds=[float(x) for x in data["stds"]],
            weights=[float(x) for x in data["weights"]],
            bias=float(data["bias"]),
            temperature=float(data.get("temperature", 1.0)),
            tau_confirm=float(data.get("tau_confirm", 0.78)),
            tau_reject=float(data.get("tau_reject", 0.30)),
            min_coverage=float(data.get("min_coverage", 0.40)),
            min_observed_frames=int(data.get("min_observed_frames", 4)),
            min_homography_score=float(data.get("min_homography_score", 0.70)),
            min_line_support=float(data.get("min_line_support", 0.30)),
            max_occluded_gap=int(data.get("max_occluded_gap", 1)),
            min_line_margin_ratio=float(data.get("min_line_margin_ratio", 1.0)),
            metadata=dict(data.get("metadata") or {}),
        )
        return cfg.validate()

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "DecisionModelConfig":
        source = Path(path)
        data = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass
class ErrorDecision:
    """Calibrated, auditable Stage 2 verification result for one error candidate."""

    candidate_id: str
    decision: ErrorDecisionLabel
    result: ErrorOutcomeType | None
    confidence: float
    raw_probability: float
    reason_codes: list[str]
    primary_reason: str
    evidence: ErrorEvidence
    stage1_sources: list[str]
    model_version: str
    t_event_s: float | None = None
    t_contact_s: float | None = None
    error_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.decision not in _VALID_DECISIONS:
            raise ValueError(f"Invalid decision label: {self.decision!r}")
        if self.decision == "confirmed_error":
            if self.result not in _VALID_OUTCOMES:
                raise ValueError(
                    f"confirmed_error requires result in {_VALID_OUTCOMES}, got {self.result!r}"
                )
        elif self.result is not None:
            raise ValueError(
                f"result must be None when decision is {self.decision!r}, got {self.result!r}"
            )
        self.confidence = _clamp(float(self.confidence), 0.0, 1.0)
        self.raw_probability = _clamp(float(self.raw_probability), 0.0, 1.0)
        self.reason_codes = _dedupe_codes(self.reason_codes)
        if not self.primary_reason:
            raise ValueError("primary_reason must be non-empty")
        if self.primary_reason not in self.reason_codes:
            self.reason_codes.insert(0, self.primary_reason)
        self.stage1_sources = _dedupe_codes(self.stage1_sources)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MODEL_SCHEMA_VERSION,
            "candidate_id": self.candidate_id,
            "decision": self.decision,
            "result": self.result,
            "confidence": self.confidence,
            "raw_probability": self.raw_probability,
            "reason_codes": list(self.reason_codes),
            "primary_reason": self.primary_reason,
            "evidence": self.evidence.to_dict(),
            "stage1_sources": list(self.stage1_sources),
            "model_version": self.model_version,
            "t_event_s": self.t_event_s,
            "t_contact_s": self.t_contact_s,
            "error_id": self.error_id,
            "metadata": _json_safe(self.metadata),
        }

    def to_measured_result(
        self,
        *,
        source: str = "gpu_cv",
        evidence_frame_idx: int | None = None,
    ) -> Any:
        """Convert to ``courtside.tenniserror_schema.MeasuredValue[ErrorResult]``.

        Strictly honors the TennisError honesty invariant:
        ``value is None => uncertain is True``.
        ``double_fault`` lives in ``TennisErrorServeRow`` rather than
        ``ErrorResult`` (``wide|long|net``), so it returns
        ``MeasuredValue(value=None, uncertain=True, reason="double_fault_verified")``.
        """
        from courtside.tenniserror_schema import MeasuredValue

        if self.decision == "confirmed_error" and self.result in _VALID_TENNISERROR_RESULTS:
            return MeasuredValue(
                value=self.result,
                uncertain=False,
                confidence=self.confidence,
                source=source,  # type: ignore[arg-type]
                reason=self.primary_reason,
                evidence_frame_idx=evidence_frame_idx,
            )
        if self.decision == "confirmed_error" and self.result == "double_fault":
            return MeasuredValue(
                value=None,
                uncertain=True,
                confidence=self.confidence,
                source=source,  # type: ignore[arg-type]
                reason=self.primary_reason or DecisionReasonCode.DOUBLE_FAULT_VERIFIED,
                evidence_frame_idx=evidence_frame_idx,
            )
        if self.decision == "rejected_non_error":
            return MeasuredValue(
                value=None,
                uncertain=True,
                confidence=self.confidence,
                source=source,  # type: ignore[arg-type]
                reason=f"rejected_non_error:{self.primary_reason}",
                evidence_frame_idx=evidence_frame_idx,
            )
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=self.confidence,
            source=source,  # type: ignore[arg-type]
            reason=self.primary_reason,
            evidence_frame_idx=evidence_frame_idx,
        )


# ---------------------------------------------------------------------------
# Default model & calibrated scoring
# ---------------------------------------------------------------------------


def default_decision_model() -> DecisionModelConfig:
    """Return the default conservative, physically grounded logistic model."""
    n = len(DEFAULT_FEATURE_NAMES)
    return DecisionModelConfig(
        model_version=DEFAULT_MODEL_VERSION,
        schema_version=MODEL_SCHEMA_VERSION,
        feature_names=list(DEFAULT_FEATURE_NAMES),
        means=[0.0] * n,
        stds=[1.0] * n,
        weights=list(_DEFAULT_WEIGHTS),
        bias=_DEFAULT_BIAS,
        temperature=1.0,
        tau_confirm=0.78,
        tau_reject=0.30,
        min_coverage=0.40,
        min_observed_frames=4,
        min_homography_score=0.70,
        min_line_support=0.30,
        max_occluded_gap=1,
        min_line_margin_ratio=1.0,
        metadata={"kind": "hand_calibrated_logistic_prior"},
    ).validate()


def score_error_probability(
    evidence: ErrorEvidence,
    model: DecisionModelConfig | None = None,
) -> float:
    """Compute calibrated error probability ``sigmoid((w·z + b) / T)``."""
    cfg = model.validate() if model is not None else default_decision_model()
    x = evidence.to_feature_vector(cfg.feature_names)
    logit = cfg.bias
    for xi, mean_i, std_i, wi in zip(x, cfg.means, cfg.stds, cfg.weights):
        zi = (xi - mean_i) / std_i
        logit += wi * zi
    return _sigmoid(logit / cfg.temperature)


# ---------------------------------------------------------------------------
# Calibration helpers & pure-stdlib logistic fitting
# ---------------------------------------------------------------------------


def compute_nll(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Compute binary negative log-likelihood (log-loss) with numeric clamping."""
    if len(probs) != len(labels) or not probs:
        raise ValueError("probs and labels must be non-empty and have equal length")
    eps = 1e-12
    total = 0.0
    for p, y in zip(probs, labels):
        pc = _clamp(float(p), eps, 1.0 - eps)
        yf = float(y)
        total += -(yf * math.log(pc) + (1.0 - yf) * math.log(1.0 - pc))
    return total / float(len(probs))


def compute_brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Compute Brier score (mean squared probability error)."""
    if len(probs) != len(labels) or not probs:
        raise ValueError("probs and labels must be non-empty and have equal length")
    total = 0.0
    for p, y in zip(probs, labels):
        diff = float(p) - float(y)
        total += diff * diff
    return total / float(len(probs))


def _unpack_labeled_sample(item: Any) -> tuple[ErrorEvidence, int]:
    if isinstance(item, dict):
        raw_ev = item["evidence"]
        raw_y = item["label"]
    elif isinstance(item, (tuple, list)) and len(item) == 2:
        raw_ev, raw_y = item
    else:
        raise ValueError(
            "Each labeled sample must be (ErrorEvidence, 0|1) or {'evidence': ..., 'label': 0|1}"
        )
    ev = raw_ev if isinstance(raw_ev, ErrorEvidence) else ErrorEvidence.from_dict(dict(raw_ev))
    if isinstance(raw_y, bool):
        y = 1 if raw_y else 0
    elif raw_y in (0, 1):
        y = int(raw_y)
    else:
        raise ValueError(f"Label must be 0 or 1, got {raw_y!r}")
    return ev, y


def _fit_temperature(
    logits: Sequence[float],
    labels: Sequence[int],
    *,
    t_min: float = 0.25,
    t_max: float = 5.0,
) -> float:
    """Find temperature ``T in [t_min, t_max]`` minimizing validation NLL."""

    def _nll_at(temp: float) -> float:
        probs = [_sigmoid(z / temp) for z in logits]
        return compute_nll(probs, labels)

    # Coarse log-spaced grid search
    best_t = 1.0
    best_loss = _nll_at(1.0)
    log_min = math.log(t_min)
    log_max = math.log(t_max)
    steps = 40
    for i in range(steps + 1):
        t = math.exp(log_min + (log_max - log_min) * (i / float(steps)))
        loss = _nll_at(t)
        if loss < best_loss:
            best_loss = loss
            best_t = t

    # Golden-section refinement around best grid point in log-T space
    span = (log_max - log_min) / float(steps) * 2.0
    a = max(log_min, math.log(best_t) - span)
    b = min(log_max, math.log(best_t) + span)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc = _nll_at(math.exp(c))
    fd = _nll_at(math.exp(d))
    for _ in range(28):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _nll_at(math.exp(c))
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _nll_at(math.exp(d))
    opt_t = math.exp(0.5 * (a + b))
    if _nll_at(opt_t) <= best_loss:
        return opt_t
    return best_t


def fit_logistic_weights(
    labeled_samples: Iterable[Any],
    *,
    l2_reg: float = 1.0,
    lr: float = 0.15,
    epochs: int = 500,
    base_config: DecisionModelConfig | None = None,
    val_samples: Iterable[Any] | None = None,
    model_version: str | None = None,
) -> DecisionModelConfig:
    """Fit L2-regularized logistic regression weights using pure Python stdlib.

    Standardization (means/stds) is computed strictly from ``labeled_samples``.
    When ``val_samples`` is provided and non-empty, applies temperature scaling
    over ``T in [0.25, 5.0]`` minimizing validation NLL.
    """
    train_pairs = [_unpack_labeled_sample(s) for s in labeled_samples]
    if not train_pairs:
        raise ValueError("labeled_samples must be non-empty")
    if l2_reg < 0.0 or not _is_finite(l2_reg):
        raise ValueError(f"l2_reg must be finite and >= 0, got {l2_reg!r}")
    if lr <= 0.0 or not _is_finite(lr):
        raise ValueError(f"lr must be finite and > 0, got {lr!r}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs!r}")

    base = base_config.validate() if base_config is not None else default_decision_model()
    feature_names = list(base.feature_names)
    d = len(feature_names)
    n = len(train_pairs)

    X = [ev.to_feature_vector(feature_names) for ev, _ in train_pairs]
    y = [lbl for _, lbl in train_pairs]

    # Per-feature training standardization
    means: list[float] = []
    stds: list[float] = []
    for j in range(d):
        col = [row[j] for row in X]
        m = sum(col) / float(n)
        var = sum((v - m) ** 2 for v in col) / float(n)
        s = math.sqrt(var)
        means.append(m)
        stds.append(s if s > 1e-9 else 1.0)

    Z = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in X]

    weights = [0.0] * d
    pos_count = sum(y)
    # Initialize bias to regularized log-odds for faster stable convergence.
    p0 = _clamp((pos_count + 0.5) / (n + 1.0), 1e-4, 1.0 - 1e-4)
    bias = math.log(p0 / (1.0 - p0))

    inv_n = 1.0 / float(n)
    reg_scale = float(l2_reg) * inv_n
    for _ in range(epochs):
        grad_w = [0.0] * d
        grad_b = 0.0
        for zi, yi in zip(Z, y):
            logit = bias
            for j in range(d):
                logit += weights[j] * zi[j]
            err = _sigmoid(logit) - float(yi)
            grad_b += err
            for j in range(d):
                grad_w[j] += err * zi[j]
        bias -= lr * grad_b * inv_n
        for j in range(d):
            weights[j] -= lr * (grad_w[j] * inv_n + reg_scale * weights[j])

    train_probs = [
        _sigmoid(bias + sum(weights[j] * zi[j] for j in range(d))) for zi in Z
    ]
    metadata: dict[str, Any] = {
        "kind": "fitted_logistic_stdlib",
        "n_train": n,
        "pos_train": pos_count,
        "l2_reg": float(l2_reg),
        "lr": float(lr),
        "epochs": int(epochs),
        "train_nll": compute_nll(train_probs, y),
        "train_brier": compute_brier_score(train_probs, y),
    }

    temperature = 1.0
    if val_samples is not None:
        val_pairs = [_unpack_labeled_sample(s) for s in val_samples]
        if val_pairs:
            val_X = [ev.to_feature_vector(feature_names) for ev, _ in val_pairs]
            val_y = [lbl for _, lbl in val_pairs]
            val_logits = [
                bias + sum(weights[j] * ((row[j] - means[j]) / stds[j]) for j in range(d))
                for row in val_X
            ]
            before_probs = [_sigmoid(z) for z in val_logits]
            temperature = _fit_temperature(val_logits, val_y)
            after_probs = [_sigmoid(z / temperature) for z in val_logits]
            metadata.update(
                {
                    "n_val": len(val_pairs),
                    "val_nll_before_temp": compute_nll(before_probs, val_y),
                    "val_brier_before_temp": compute_brier_score(before_probs, val_y),
                    "val_nll_after_temp": compute_nll(after_probs, val_y),
                    "val_brier_after_temp": compute_brier_score(after_probs, val_y),
                }
            )

    return DecisionModelConfig(
        model_version=model_version or f"{base.model_version}-fit",
        schema_version=MODEL_SCHEMA_VERSION,
        feature_names=feature_names,
        means=means,
        stds=stds,
        weights=weights,
        bias=bias,
        temperature=temperature,
        tau_confirm=base.tau_confirm,
        tau_reject=base.tau_reject,
        min_coverage=base.min_coverage,
        min_observed_frames=base.min_observed_frames,
        min_homography_score=base.min_homography_score,
        min_line_support=base.min_line_support,
        max_occluded_gap=base.max_occluded_gap,
        min_line_margin_ratio=base.min_line_margin_ratio,
        metadata=metadata,
    ).validate()


# ---------------------------------------------------------------------------
# Evidence extraction
# ---------------------------------------------------------------------------


def _event_kinematics(ball_event: Any) -> dict[str, Any]:
    kin = _get(ball_event, "kinematics")
    return kin if isinstance(kin, dict) else {}


def _obs_window_stats(
    ball_observations: Sequence[Any],
    t_event_s: float,
    window_s: float,
    event_frame_idx: int | None,
) -> dict[str, Any]:
    win = [
        o for o in ball_observations
        if _is_finite(_get(o, "t_s")) and abs(float(_get(o, "t_s")) - t_event_s) <= window_s
    ]
    if not win:
        return {
            "observed_frames": 0,
            "observed_coverage": 0.0,
            "max_occluded_gap": 0,
            "ball_confidence_min": 0.0,
            "ball_confidence_mean": 0.0,
            "ball_occluded_at_event": True,
        }
    win.sort(key=lambda o: float(_get(o, "t_s", 0.0)))
    obs_confs: list[float] = []
    cur_gap = 0
    max_gap = 0
    observed_count = 0
    for o in win:
        state = str(_get(o, "state", "lost")).strip().lower()
        if state == "observed":
            observed_count += 1
            cur_gap = 0
            c = _as_float(_get(o, "confidence"), 0.0) or 0.0
            obs_confs.append(_clamp(c, 0.0, 1.0))
        else:
            cur_gap += 1
            if cur_gap > max_gap:
                max_gap = cur_gap

    # Determine occlusion right at the event frame / nearest timestamp
    closest = None
    if event_frame_idx is not None:
        exact = [o for o in win if _as_int(_get(o, "frame_idx")) == event_frame_idx]
        if exact:
            closest = exact[0]
    if closest is None:
        closest = min(win, key=lambda o: abs(float(_get(o, "t_s", 0.0)) - t_event_s))
    closest_state = str(_get(closest, "state", "lost")).strip().lower()
    occluded_at_event = closest_state in _NON_OBSERVED_STATES

    return {
        "observed_frames": observed_count,
        "observed_coverage": observed_count / float(len(win)),
        "max_occluded_gap": max_gap,
        "ball_confidence_min": min(obs_confs) if obs_confs else 0.0,
        "ball_confidence_mean": (sum(obs_confs) / float(len(obs_confs))) if obs_confs else 0.0,
        "ball_occluded_at_event": occluded_at_event,
    }


def extract_error_evidence(
    *,
    candidate: ErrorCandidate | None = None,
    ball_observations: Sequence[Any] | None = None,
    ball_event: Any | None = None,
    bounce_clearance: dict[str, Any] | None = None,
    bounce_call: Any | None = None,
    court_cal: Any | None = None,
    drift_ok: bool | None = None,
    target_half: str | None = None,
    rally_continuation: dict[str, Any] | None = None,
    contact_info: dict[str, Any] | None = None,
    player_identity: Any | None = None,
    vlm_stroke: Any | None = None,
    point_context: Any | None = None,
    kinematic_stop: Any | None = None,
    vlm_available: bool | None = None,
    window_s: float | None = None,
    low_fps: bool = False,
) -> ErrorEvidence:
    """Extract interpretable ``ErrorEvidence`` from dicts or tracking objects."""
    ev_obj = ball_event if ball_event is not None else (candidate.ball_event if candidate else None)
    vlm_obj = vlm_stroke if vlm_stroke is not None else (candidate.vlm_stroke if candidate else None)
    kin = _event_kinematics(ev_obj)

    t_event_s = (
        candidate.t_event_s
        if candidate is not None
        else (
            _as_float(_get(ev_obj, "t_s"))
            or _as_float(_get(kinematic_stop, "t_s"))
            or _as_float(_get(vlm_obj, "t_s"))
            or 0.0
        )
    )
    event_frame_idx = (
        candidate.frame_idx
        if (candidate is not None and candidate.frame_idx is not None)
        else _as_int(_get(ev_obj, "frame_idx"), _as_int(_get(kinematic_stop, "frame_idx")))
    )
    win_s = (
        float(window_s)
        if window_s is not None
        else (candidate.window_s if candidate is not None else 0.5)
    )

    # 1. Trajectory continuity / coverage
    if ball_observations is not None:
        obs_stats = _obs_window_stats(ball_observations, t_event_s, win_s, event_frame_idx)
    elif kin:
        obs_win = _as_int(kin.get("observed_frames_window"), 0) or 0
        gap_win = _as_int(kin.get("max_gap_window"), 0) or 0
        conf = _as_float(_get(ev_obj, "confidence"), 0.0) or 0.0
        obs_stats = {
            "observed_frames": obs_win,
            "observed_coverage": 1.0 if (obs_win > 0 and gap_win == 0) else (obs_win / float(max(obs_win + gap_win, 1))),
            "max_occluded_gap": gap_win,
            "ball_confidence_min": _clamp(conf, 0.0, 1.0),
            "ball_confidence_mean": _clamp(conf, 0.0, 1.0),
            "ball_occluded_at_event": bool(kin.get("gap_bridged", False)) and obs_win == 0,
        }
    else:
        obs_stats = {
            "observed_frames": 0,
            "observed_coverage": 0.0,
            "max_occluded_gap": 0,
            "ball_confidence_min": 0.0,
            "ball_confidence_mean": 0.0,
            "ball_occluded_at_event": False,
        }

    # 2. Racket-contact kinematics
    contact_refined = bool(_get(contact_info, "refined", False))
    contact_dist_torso = _as_float(_get(contact_info, "dist_torso"))
    contact_angle_deg = _as_float(_get(contact_info, "turn_angle_deg"))

    # 3. Calibration & bounce geometry
    homography_score = _as_float(_get(court_cal, "reprojection_score"), 0.0) or 0.0
    line_support_score = _as_float(_get(court_cal, "line_support_score"), 0.0) or 0.0
    cal_unc = _as_float(_get(court_cal, "uncertainty_m"), 0.25) or 0.25
    bc_unc = _as_float(_get(bounce_clearance, "uncertainty_m"))
    sx = _as_float(_get(bounce_clearance, "sigma_x_m"))
    sy = _as_float(_get(bounce_clearance, "sigma_y_m"))
    hint_raw = _get(bounce_clearance, "candidate_result")
    bounce_result_hint = str(hint_raw).strip().lower() if hint_raw is not None else None
    if bounce_result_hint is None and bounce_call is not None:
        bval = _get(bounce_call, "value")
        if bval in ("wide", "long"):
            bounce_result_hint = str(bval)
        elif bval == "in":
            bounce_result_hint = "in"
        elif str(_get(bounce_call, "reason", "")) == "bounce_on_hitter_half":
            bounce_result_hint = "wrong_half"

    if bc_unc is not None:
        uncertainty_m = bc_unc
    elif bounce_result_hint == "wide" and sx is not None:
        uncertainty_m = max(sx, cal_unc)
    elif bounce_result_hint == "long" and sy is not None:
        uncertainty_m = max(sy, cal_unc)
    elif sx is not None and sy is not None:
        uncertainty_m = max(sx, sy, cal_unc)
    else:
        uncertainty_m = cal_unc
    if low_fps:
        uncertainty_m *= 1.35

    xm = _as_float(_get(ev_obj, "x_m"))
    ym = _as_float(_get(ev_obj, "y_m"))
    signed_clearance_m = _as_float(_get(bounce_clearance, "signed_clearance_m"))
    abs_clearance_m = _as_float(_get(bounce_clearance, "abs_clearance_m"))
    if abs_clearance_m is None and signed_clearance_m is not None:
        abs_clearance_m = abs(signed_clearance_m)
    has_bounce_coords = (xm is not None and ym is not None) or (signed_clearance_m is not None)

    on_target_raw = _get(bounce_clearance, "on_target_half")
    bounce_on_target_half = on_target_raw if isinstance(on_target_raw, bool) else None
    target_half_known = (
        str(target_half).strip().lower() in ("near", "far")
        if target_half is not None
        else (bounce_on_target_half is not None)
    )
    if bounce_result_hint == "wrong_half":
        bounce_on_target_half = False
    line_margin_ratio = (
        abs_clearance_m / max(uncertainty_m, 1e-6) if abs_clearance_m is not None else None
    )

    # 4. Net-band kinematics
    ev_kind = str(_get(ev_obj, "kind", "")).strip().lower()
    is_net_event = (
        ev_kind == "net_contact_candidate"
        or (candidate is not None and candidate.source == "tracking_net")
        or (candidate is not None and candidate.proposed_result == "net" and ev_kind != "bounce_candidate")
    )
    in_net_band_raw = kin.get("in_net_band")
    in_net_band = in_net_band_raw if isinstance(in_net_band_raw, bool) else None
    speed_drop_ratio = _as_float(
        kin.get("speed_drop_ratio"),
        _as_float(_get(kinematic_stop, "speed_drop_ratio")),
    )
    downward_deflection = bool(kin.get("downward_deflection", False))
    horiz_brake_or_reversal = bool(kin.get("horiz_brake", False) or kin.get("horiz_reversal", False))
    post_net_drop_frames = _as_int(kin.get("post_drop_frames"), 0) or 0
    vy_reversal_mag = _as_float(kin.get("delta_vy"))
    if vy_reversal_mag is None:
        vy_pre = _as_float(kin.get("vy_pre"))
        vy_post = _as_float(kin.get("vy_post"))
        if vy_pre is not None and vy_post is not None:
            vy_reversal_mag = abs(vy_pre - vy_post)
    curvature_peak = _as_float(kin.get("curvature_peak"))

    # 5. Distractors, kinematic stop, rally continuation & double fault
    is_static_distractor = bool(kin.get("is_static_distractor", False))
    is_velocity_outlier = bool(kin.get("is_velocity_outlier", False))
    stop_reason = str(_get(kinematic_stop, "reason", "")).lower()
    is_stationary_ball = bool(
        kin.get("is_stationary_ball", False) or ("stationary" in stop_reason)
    )
    is_kinematic_stop = kinematic_stop is not None or (
        candidate is not None and candidate.source == "tracking_stop"
    )
    if is_kinematic_stop and not is_stationary_ball:
        static_after = _as_int(_get(kinematic_stop, "static_after_frames"), 0) or 0
        if static_after > 0 and speed_drop_ratio is None:
            speed_drop_ratio = _as_float(_get(kinematic_stop, "speed_drop_ratio"))

    rally_continued = bool(_get(rally_continuation, "continued", False))
    rally_continuation_frames = _as_int(_get(rally_continuation, "continuation_frames"), 0) or 0
    post_event_stroke_detected = bool(_get(rally_continuation, "post_event_stroke_detected", False))
    net_crossed_back = bool(_get(rally_continuation, "net_crossed_back", False))

    is_double_fault = bool(
        _get(point_context, "double_fault", False)
        or _get(point_context, "is_double_fault", False)
        or (candidate is not None and candidate.source == "double_fault")
    )
    serve_number = _as_int(_get(point_context, "serve_number"))
    if serve_number is None and is_double_fault:
        serve_number = 2

    # 6. Player identity / pose
    player_identity_conf = _as_float(_get(player_identity, "confidence"))
    role_raw = _get(player_identity, "role")
    role_str = str(role_raw).strip().lower() if role_raw is not None else ""
    player_identity_uncertain = bool(
        _get(player_identity, "uncertain", False)
        or role_str == "uncertain"
        or (
            player_identity is not None
            and "uncertain" in str(_get(player_identity, "reason", "")).lower()
        )
    )

    # 7. VLM context
    vlm_avail = bool(vlm_available) if vlm_available is not None else (vlm_obj is not None)
    vlm_outcome = _normalize_outcome(_get(vlm_obj, "outcome")) if vlm_obj is not None else "unknown"
    vlm_conf = _parse_vlm_confidence(_get(vlm_obj, "outcome_confidence")) if vlm_obj is not None else 0.0
    vlm_in_play_signal = vlm_avail and (vlm_outcome == "in_play")
    vlm_agrees_error: bool | None = None
    if vlm_avail and vlm_outcome in _VALID_OUTCOMES:
        vlm_agrees_error = True
    elif vlm_avail and vlm_outcome == "in_play":
        vlm_agrees_error = False

    ref_result = None
    if is_double_fault:
        ref_result = "double_fault"
    elif is_net_event:
        ref_result = "net"
    elif bounce_result_hint in ("wide", "long"):
        ref_result = bounce_result_hint
    elif candidate is not None and candidate.proposed_result in _VALID_OUTCOMES:
        ref_result = candidate.proposed_result

    vlm_agrees_result: bool | None = None
    if vlm_avail and ref_result is not None:
        if vlm_outcome == ref_result:
            vlm_agrees_result = True
        elif vlm_outcome in _VALID_OUTCOMES or vlm_outcome == "in_play":
            vlm_agrees_result = False

    return ErrorEvidence(
        observed_frames=obs_stats["observed_frames"],
        observed_coverage=obs_stats["observed_coverage"],
        max_occluded_gap=obs_stats["max_occluded_gap"],
        ball_confidence_min=obs_stats["ball_confidence_min"],
        ball_confidence_mean=obs_stats["ball_confidence_mean"],
        ball_occluded_at_event=obs_stats["ball_occluded_at_event"],
        contact_refined=contact_refined,
        contact_dist_torso=contact_dist_torso,
        contact_angle_deg=contact_angle_deg,
        has_bounce_coords=has_bounce_coords,
        homography_score=homography_score,
        line_support_score=line_support_score,
        drift_ok=drift_ok,
        target_half_known=target_half_known,
        bounce_on_target_half=bounce_on_target_half,
        signed_clearance_m=signed_clearance_m,
        abs_clearance_m=abs_clearance_m,
        uncertainty_m=uncertainty_m,
        line_margin_ratio=line_margin_ratio,
        bounce_result_hint=bounce_result_hint,
        is_net_event=is_net_event,
        in_net_band=in_net_band,
        speed_drop_ratio=speed_drop_ratio,
        downward_deflection=downward_deflection,
        horiz_brake_or_reversal=horiz_brake_or_reversal,
        post_net_drop_frames=post_net_drop_frames,
        vy_reversal_mag=vy_reversal_mag,
        curvature_peak=curvature_peak,
        is_static_distractor=is_static_distractor,
        is_stationary_ball=is_stationary_ball,
        is_velocity_outlier=is_velocity_outlier,
        is_kinematic_stop=is_kinematic_stop,
        rally_continued=rally_continued,
        rally_continuation_frames=rally_continuation_frames,
        post_event_stroke_detected=post_event_stroke_detected,
        net_crossed_back=net_crossed_back,
        is_double_fault=is_double_fault,
        serve_number=serve_number,
        player_identity_conf=player_identity_conf,
        player_identity_uncertain=player_identity_uncertain,
        vlm_available=vlm_avail,
        vlm_agrees_error=vlm_agrees_error,
        vlm_agrees_result=vlm_agrees_result,
        vlm_outcome_confidence=vlm_conf,
        vlm_in_play_signal=vlm_in_play_signal,
    )


# ---------------------------------------------------------------------------
# Stage 1: High-recall candidate generation + temporal deduplication
# ---------------------------------------------------------------------------


def _can_merge_candidates(anchor: ErrorCandidate, other: ErrorCandidate, dedupe_window_s: float) -> bool:
    # Never collapse two distinct immutable manifest rows.
    if anchor.error_id and other.error_id and anchor.error_id != other.error_id:
        return False
    # Never merge a double-fault serve row with an unrelated tracking event.
    anchor_is_df = "double_fault" in anchor.provenance or anchor.source == "double_fault"
    other_is_df = "double_fault" in other.provenance or other.source == "double_fault"
    if anchor_is_df != other_is_df:
        matches_df_label = (
            anchor_is_df
            and other.source in ("vlm_proposal", "manifest_row")
            and other.proposed_result == "double_fault"
        ) or (
            other_is_df
            and anchor.source in ("vlm_proposal", "manifest_row")
            and anchor.proposed_result == "double_fault"
        )
        if not matches_df_label:
            return False
    return abs(anchor.t_event_s - other.t_event_s) <= dedupe_window_s


def _merge_pair(base: ErrorCandidate, other: ErrorCandidate) -> ErrorCandidate:
    prov = _dedupe_codes([*base.provenance, *other.provenance])
    src_set = set(prov)
    if len(src_set) > 1:
        merged_source = "fusion"
    else:
        merged_source = base.source

    # Prefer stronger physical ball event (net/bounce over stop/None)
    merged_ball_event = base.ball_event
    if merged_ball_event is None and other.ball_event is not None:
        merged_ball_event = other.ball_event
    elif base.source == "tracking_stop" and other.source in ("tracking_net", "tracking_bounce") and other.ball_event is not None:
        merged_ball_event = other.ball_event

    # Prefer higher-confidence VLM stroke
    merged_vlm = base.vlm_stroke
    if merged_vlm is None and other.vlm_stroke is not None:
        merged_vlm = other.vlm_stroke
    elif merged_vlm is not None and other.vlm_stroke is not None:
        c_base = _parse_vlm_confidence(_get(merged_vlm, "outcome_confidence"))
        c_other = _parse_vlm_confidence(_get(other.vlm_stroke, "outcome_confidence"))
        if c_other > c_base:
            merged_vlm = other.vlm_stroke

    # Proposed result priority: manifest_row > double_fault > net > wide/long > unknown
    merged_result = base.proposed_result
    if merged_result == "unknown" and other.proposed_result in _VALID_OUTCOMES:
        merged_result = other.proposed_result
    elif other.source == "manifest_row" and other.proposed_result in _VALID_OUTCOMES:
        merged_result = other.proposed_result

    meta = dict(base.metadata)
    for k, v in other.metadata.items():
        if k not in meta:
            meta[k] = v

    return ErrorCandidate(
        candidate_id=base.candidate_id,
        source=merged_source,
        t_event_s=base.t_event_s,
        t_contact_s=base.t_contact_s if base.t_contact_s is not None else other.t_contact_s,
        frame_idx=base.frame_idx if base.frame_idx is not None else other.frame_idx,
        proposed_result=merged_result,
        ball_event=merged_ball_event,
        vlm_stroke=merged_vlm,
        window_s=max(base.window_s, other.window_s),
        provenance=prov,
        error_id=base.error_id or other.error_id,
        metadata=meta,
    )


def generate_error_candidates(
    *,
    ball_events: Sequence[Any] | None = None,
    kinematic_stops: Sequence[Any] | None = None,
    vlm_strokes: Sequence[Any] | None = None,
    manifest_rows: Sequence[Any] | None = None,
    serve_rows: Sequence[Any] | None = None,
    dedupe_window_s: float = 0.5,
    window_s: float = 0.5,
) -> list[ErrorCandidate]:
    """Generate high-recall error candidates and temporally deduplicate them."""
    raw: list[ErrorCandidate] = []

    for idx, row in enumerate(manifest_rows or []):
        error_id = _get(row, "error_id")
        t_res = _as_float(_get(row, "t_result_s"))
        t_con = _as_float(_get(row, "t_contact_s"))
        t_ev = t_res if t_res is not None else (t_con if t_con is not None else _as_float(_get(row, "rally_end_s"), 0.0) or 0.0)
        taps = _get(row, "taps")
        res_mv = _get(taps, "result") if taps is not None else _get(row, "result")
        res_val = _get(res_mv, "value") if (isinstance(res_mv, dict) or hasattr(res_mv, "value")) else res_mv
        norm_res = _normalize_outcome(res_val)
        raw.append(
            ErrorCandidate(
                candidate_id=str(error_id or f"manifest_{idx}"),
                source="manifest_row",
                t_event_s=t_ev,
                t_contact_s=t_con,
                proposed_result=norm_res if norm_res in _VALID_OUTCOMES else "unknown",
                window_s=window_s,
                provenance=["manifest_row"],
                error_id=str(error_id) if error_id is not None else None,
                metadata={"manifest_row": _obj_to_dict(row)},
            )
        )

    for idx, srow in enumerate(serve_rows or []):
        if not bool(_get(srow, "double_fault", False)):
            continue
        t_ev = _as_float(_get(srow, "t_s"), 0.0) or 0.0
        serve_id = _get(srow, "serve_id")
        raw.append(
            ErrorCandidate(
                candidate_id=str(serve_id or f"df_{idx}"),
                source="double_fault",
                t_event_s=t_ev,
                t_contact_s=t_ev,
                proposed_result="double_fault",
                window_s=window_s,
                provenance=["double_fault"],
                error_id=str(serve_id) if serve_id is not None else None,
                metadata={"serve_row": _obj_to_dict(srow), "serve_number": _as_int(_get(srow, "serve_number"), 2)},
            )
        )

    for idx, ev in enumerate(ball_events or []):
        kind = str(_get(ev, "kind", "")).strip().lower()
        t_ev = _as_float(_get(ev, "t_s"))
        if t_ev is None:
            continue
        frame_idx = _as_int(_get(ev, "frame_idx"))
        if kind == "net_contact_candidate":
            src = "tracking_net"
            prop = "net"
        else:
            src = "tracking_bounce"
            prop = "unknown"
        raw.append(
            ErrorCandidate(
                candidate_id=f"{src}_{frame_idx if frame_idx is not None else idx}",
                source=src,
                t_event_s=t_ev,
                frame_idx=frame_idx,
                proposed_result=prop,
                ball_event=_obj_to_dict(ev),
                window_s=window_s,
                provenance=[src],
            )
        )

    for idx, stop in enumerate(kinematic_stops or []):
        t_ev = _as_float(_get(stop, "t_s"))
        if t_ev is None:
            continue
        frame_idx = _as_int(_get(stop, "frame_idx"))
        raw.append(
            ErrorCandidate(
                candidate_id=f"tracking_stop_{frame_idx if frame_idx is not None else idx}",
                source="tracking_stop",
                t_event_s=t_ev,
                frame_idx=frame_idx,
                proposed_result="unknown",
                window_s=window_s,
                provenance=["tracking_stop"],
                metadata={"kinematic_stop": _obj_to_dict(stop)},
            )
        )

    for idx, stroke in enumerate(vlm_strokes or []):
        norm_out = _normalize_outcome(_get(stroke, "outcome"))
        if norm_out not in _VALID_OUTCOMES:
            continue
        # High recall: include even low-confidence VLM proposals for Stage 2 gating.
        t_ev = _as_float(_get(stroke, "t_s"))
        if t_ev is None:
            continue
        raw.append(
            ErrorCandidate(
                candidate_id=f"vlm_proposal_{idx}",
                source="vlm_proposal",
                t_event_s=t_ev,
                t_contact_s=t_ev,
                proposed_result=norm_out,
                vlm_stroke=_obj_to_dict(stroke),
                window_s=window_s,
                provenance=["vlm_proposal"],
            )
        )

    # Sort deterministically by time then source priority, and cluster against anchor time.
    raw.sort(key=lambda c: (c.t_event_s, _SOURCE_PRIORITY.get(c.source, 99), c.candidate_id))
    merged: list[ErrorCandidate] = []
    for cand in raw:
        matched_idx: int | None = None
        best_dt = float("inf")
        for i, existing in enumerate(merged):
            if _can_merge_candidates(existing, cand, dedupe_window_s):
                dt = abs(existing.t_event_s - cand.t_event_s)
                if dt < best_dt:
                    best_dt = dt
                    matched_idx = i
        if matched_idx is None:
            merged.append(cand)
        else:
            existing = merged[matched_idx]
            # Put higher-priority source as base while keeping anchor timestamp deterministic.
            if _SOURCE_PRIORITY.get(cand.source, 99) < _SOURCE_PRIORITY.get(existing.source, 99):
                promoted = _merge_pair(cand, existing)
                promoted.t_event_s = existing.t_event_s
                merged[matched_idx] = promoted
            else:
                merged[matched_idx] = _merge_pair(existing, cand)

    merged.sort(key=lambda c: (c.t_event_s, c.candidate_id))
    return merged


# ---------------------------------------------------------------------------
# Stage 2: Hard deterministic gates + calibrated probabilistic scorer
# ---------------------------------------------------------------------------


def _make_decision(
    candidate: ErrorCandidate,
    evidence: ErrorEvidence,
    cfg: DecisionModelConfig,
    *,
    decision: ErrorDecisionLabel,
    result: ErrorOutcomeType | None,
    confidence: float,
    raw_probability: float,
    primary_reason: str,
    reason_codes: list[str] | None = None,
    stage1_sources: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> ErrorDecision:
    codes = _dedupe_codes([primary_reason, *(reason_codes or [])])
    return ErrorDecision(
        candidate_id=candidate.candidate_id,
        decision=decision,
        result=result if decision == "confirmed_error" else None,
        confidence=confidence,
        raw_probability=raw_probability,
        reason_codes=codes,
        primary_reason=primary_reason,
        evidence=evidence,
        stage1_sources=list(stage1_sources if stage1_sources is not None else candidate.provenance),
        model_version=cfg.model_version,
        t_event_s=candidate.t_event_s,
        t_contact_s=candidate.t_contact_s,
        error_id=candidate.error_id,
        metadata=dict(metadata or {}),
    )


def _resolve_verified_outcome(
    candidate: ErrorCandidate,
    evidence: ErrorEvidence,
) -> ErrorOutcomeType | None:
    if evidence.is_double_fault and evidence.serve_number in (2, None):
        return "double_fault"
    if evidence.is_net_event and evidence.in_net_band is True:
        return "net"
    if evidence.has_bounce_coords and evidence.bounce_result_hint in ("wide", "long"):
        return evidence.bounce_result_hint  # type: ignore[return-value]
    if evidence.is_kinematic_stop and candidate.proposed_result in _VALID_TENNISERROR_RESULTS:
        return candidate.proposed_result  # type: ignore[return-value]
    return None


def _parse_tiebreaker_response(
    response: Any,
) -> tuple[float | None, bool, str | None]:
    """Return ``(bounded_delta, is_conflict, note)`` from VLM tie-breaker output."""
    if response is None:
        return None, False, None
    if isinstance(response, (int, float)) and not isinstance(response, bool):
        if math.isfinite(float(response)):
            return _clamp(float(response), -_BORDERLINE_TIEBREAK_MAX_DELTA, _BORDERLINE_TIEBREAK_MAX_DELTA), False, None
        return None, False, None
    if isinstance(response, str):
        tok = response.strip().lower()
        if tok in ("conflict", "in_play", "rally_continued"):
            return None, True, tok
        if tok in ("confirm", "error", "agrees", "agree"):
            return 0.08, False, tok
        if tok in ("reject", "non_error", "no_error"):
            return -0.08, False, tok
        return None, False, tok
    if isinstance(response, dict):
        if response.get("conflict") or response.get("rally_continued"):
            return None, True, str(response.get("reason") or "vlm_conflict")
        for key in ("delta", "p_adjustment", "nudge", "adjustment"):
            val = _as_float(response.get(key))
            if val is not None:
                return (
                    _clamp(val, -_BORDERLINE_TIEBREAK_MAX_DELTA, _BORDERLINE_TIEBREAK_MAX_DELTA),
                    False,
                    str(response.get("reason") or key),
                )
        if isinstance(response.get("agrees"), bool):
            return (0.08 if response["agrees"] else -0.08), False, str(response.get("reason") or "agrees")
        if "outcome" in response:
            norm = _normalize_outcome(response.get("outcome"))
            if norm == "in_play":
                return None, True, "vlm_in_play"
            if norm in _VALID_OUTCOMES:
                return 0.08, False, f"vlm_{norm}"
    return None, False, None


def verify_error_candidate(
    candidate: ErrorCandidate,
    evidence: ErrorEvidence,
    model: DecisionModelConfig | None = None,
    *,
    vlm_tiebreaker: Callable[[ErrorCandidate, ErrorEvidence, float], Any] | None = None,
    strict_no_vlm_invention: bool = True,
    require_player_identity: bool = False,
) -> ErrorDecision:
    """Verify one Stage 1 candidate using hard TEM gates + calibrated scorer."""
    cfg = model.validate() if model is not None else default_decision_model()
    raw_p = score_error_probability(evidence, cfg)
    stage1_sources = list(candidate.provenance) if candidate.provenance else [candidate.source]
    is_vlm_only = (set(stage1_sources) == {"vlm_proposal"}) and (not evidence.is_double_fault)
    is_double_fault = evidence.is_double_fault or candidate.source == "double_fault"

    # ------------------------------------------------------------------
    # Stage 2a: Hard deterministic TEM physics & honesty gates
    # ------------------------------------------------------------------

    # Gate 1: distractors, stationary balls, ballistic outliers
    if evidence.is_static_distractor:
        return _make_decision(
            candidate, evidence, cfg,
            decision="rejected_non_error",
            result=None,
            confidence=1.0 - raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.STATIC_DISTRACTOR_REJECTED,
            stage1_sources=stage1_sources,
        )
    if evidence.is_stationary_ball:
        return _make_decision(
            candidate, evidence, cfg,
            decision="rejected_non_error",
            result=None,
            confidence=1.0 - raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.STATIONARY_BALL_REJECTED,
            stage1_sources=stage1_sources,
        )
    if evidence.is_velocity_outlier:
        return _make_decision(
            candidate, evidence, cfg,
            decision="rejected_non_error",
            result=None,
            confidence=1.0 - raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.VELOCITY_OUTLIER_REJECTED,
            stage1_sources=stage1_sources,
        )

    # Gate 2: rally continuation veto
    continuation_active = (
        evidence.rally_continued
        or evidence.net_crossed_back
        or evidence.post_event_stroke_detected
    )
    if continuation_active:
        strong_cont = (
            evidence.rally_continuation_frames >= 3
            or evidence.net_crossed_back
            or evidence.post_event_stroke_detected
        )
        if strong_cont:
            return _make_decision(
                candidate, evidence, cfg,
                decision="rejected_non_error",
                result=None,
                confidence=1.0 - raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.RALLY_CONTINUED_AFTER_SHOT,
                stage1_sources=stage1_sources,
            )
        # Weak continuation (1-2 frames): abstain honestly
        weak_primary = (
            DecisionReasonCode.TRACKING_VLM_CONFLICT
            if (evidence.vlm_available and evidence.vlm_agrees_error is True and evidence.vlm_outcome_confidence >= _VLM_HIGH_CONFLICT_CONF)
            else DecisionReasonCode.RALLY_CONTINUED_AFTER_SHOT
        )
        return _make_decision(
            candidate, evidence, cfg,
            decision="uncertain",
            result=None,
            confidence=raw_p,
            raw_probability=raw_p,
            primary_reason=weak_primary,
            reason_codes=[weak_primary, DecisionReasonCode.RALLY_CONTINUED_AFTER_SHOT, DecisionReasonCode.LOW_CALIBRATED_CONFIDENCE],
            stage1_sources=stage1_sources,
        )

    # Gate 3: strict no-VLM-invention rule
    if strict_no_vlm_invention and is_vlm_only:
        tracking_clean = (
            evidence.observed_coverage >= cfg.min_coverage
            and not evidence.ball_occluded_at_event
            and evidence.observed_frames >= cfg.min_observed_frames
            and evidence.max_occluded_gap <= cfg.max_occluded_gap
        )
        if tracking_clean:
            return _make_decision(
                candidate, evidence, cfg,
                decision="rejected_non_error",
                result=None,
                confidence=1.0 - raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.VLM_ONLY_UNCORROBORATED_REJECTED,
                reason_codes=[
                    DecisionReasonCode.VLM_ONLY_UNCORROBORATED_REJECTED,
                    DecisionReasonCode.NO_KINEMATIC_EVENT_IN_WINDOW,
                ],
                stage1_sources=stage1_sources,
            )
        aux_codes = [DecisionReasonCode.VLM_ONLY_BALL_OCCLUDED]
        if evidence.ball_occluded_at_event:
            aux_codes.append(DecisionReasonCode.BALL_OCCLUDED_AT_EVENT)
        if evidence.observed_frames < cfg.min_observed_frames or evidence.observed_coverage < cfg.min_coverage:
            aux_codes.append(DecisionReasonCode.INSUFFICIENT_OBSERVED_FRAMES)
        return _make_decision(
            candidate, evidence, cfg,
            decision="uncertain",
            result=None,
            confidence=raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.VLM_ONLY_BALL_OCCLUDED,
            reason_codes=aux_codes,
            stage1_sources=stage1_sources,
        )

    # Gate 4: player identity honesty
    if evidence.player_identity_uncertain or (require_player_identity and evidence.player_identity_conf is None):
        return _make_decision(
            candidate, evidence, cfg,
            decision="uncertain",
            result=None,
            confidence=raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.PLAYER_IDENTITY_UNCERTAIN,
            stage1_sources=stage1_sources,
        )

    # Gate 5: verified double fault (exempt from ball-occlusion/homography requirements)
    if is_double_fault and evidence.is_double_fault and evidence.serve_number in (2, None):
        codes = [DecisionReasonCode.DOUBLE_FAULT_VERIFIED]
        if evidence.vlm_available and evidence.vlm_agrees_result is True:
            codes.append(DecisionReasonCode.MULTI_SIGNAL_CONSENSUS)
        if raw_p >= cfg.tau_confirm:
            return _make_decision(
                candidate, evidence, cfg,
                decision="confirmed_error",
                result="double_fault",
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.DOUBLE_FAULT_VERIFIED,
                reason_codes=codes,
                stage1_sources=stage1_sources,
            )

    # Gate 6: occlusion / insufficient observed frames
    if evidence.ball_occluded_at_event:
        codes = [DecisionReasonCode.BALL_OCCLUDED_AT_EVENT]
        if not evidence.vlm_available:
            codes.append(DecisionReasonCode.VLM_UNAVAILABLE)
        return _make_decision(
            candidate, evidence, cfg,
            decision="uncertain",
            result=None,
            confidence=raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.BALL_OCCLUDED_AT_EVENT,
            reason_codes=codes,
            stage1_sources=stage1_sources,
        )
    if (
        evidence.observed_frames < cfg.min_observed_frames
        or evidence.observed_coverage < cfg.min_coverage
        or evidence.max_occluded_gap > cfg.max_occluded_gap
    ):
        codes = [DecisionReasonCode.INSUFFICIENT_OBSERVED_FRAMES]
        if not evidence.vlm_available:
            codes.append(DecisionReasonCode.VLM_UNAVAILABLE)
        return _make_decision(
            candidate, evidence, cfg,
            decision="uncertain",
            result=None,
            confidence=raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.INSUFFICIENT_OBSERVED_FRAMES,
            reason_codes=codes,
            stage1_sources=stage1_sources,
        )

    # Gate 7: camera drift check
    if evidence.drift_ok is False:
        return _make_decision(
            candidate, evidence, cfg,
            decision="uncertain",
            result=None,
            confidence=raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.CAMERA_DRIFT_DETECTED,
            stage1_sources=stage1_sources,
        )

    # Gate 8: net contact verification
    if evidence.is_net_event:
        if evidence.in_net_band is None:
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.NET_CONTACT_UNVERIFIED_NO_HOMOGRAPHY,
                stage1_sources=stage1_sources,
            )
        if evidence.in_net_band is False:
            if evidence.homography_score < cfg.min_homography_score:
                return _make_decision(
                    candidate, evidence, cfg,
                    decision="uncertain",
                    result=None,
                    confidence=raw_p,
                    raw_probability=raw_p,
                    primary_reason=DecisionReasonCode.NET_CONTACT_UNVERIFIED_NO_HOMOGRAPHY,
                    stage1_sources=stage1_sources,
                )
            return _make_decision(
                candidate, evidence, cfg,
                decision="rejected_non_error",
                result=None,
                confidence=1.0 - raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.NO_KINEMATIC_EVENT_IN_WINDOW,
                stage1_sources=stage1_sources,
            )
        has_decel = (
            (evidence.speed_drop_ratio is not None and evidence.speed_drop_ratio <= _NET_SPEED_DROP_MAX)
            or evidence.horiz_brake_or_reversal
        )
        has_drop = evidence.downward_deflection or evidence.post_net_drop_frames >= 2
        if not has_decel and not has_drop:
            return _make_decision(
                candidate, evidence, cfg,
                decision="rejected_non_error",
                result=None,
                confidence=1.0 - raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.NO_KINEMATIC_EVENT_IN_WINDOW,
                stage1_sources=stage1_sources,
            )
        if not (has_decel and has_drop):
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.LOW_CALIBRATED_CONFIDENCE,
                stage1_sources=stage1_sources,
            )
        # Strong tracking vs VLM conflict on verified net hit
        if (
            evidence.vlm_available
            and evidence.vlm_outcome_confidence >= _VLM_HIGH_CONFLICT_CONF
            and (evidence.vlm_in_play_signal or evidence.vlm_agrees_result is False)
        ):
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.TRACKING_VLM_CONFLICT,
                stage1_sources=stage1_sources,
            )

    # Gate 9: bounce geometry verification
    expects_bounce_geom = (not evidence.is_net_event) and (
        evidence.has_bounce_coords
        or candidate.source == "tracking_bounce"
        or (candidate.proposed_result in ("wide", "long") and not evidence.is_kinematic_stop)
    )
    if expects_bounce_geom:
        if (
            not evidence.has_bounce_coords
            or evidence.homography_score < cfg.min_homography_score
            or evidence.line_support_score < cfg.min_line_support
        ):
            codes = [DecisionReasonCode.HOMOGRAPHY_UNAVAILABLE_OR_LOW_SCORE]
            if not evidence.vlm_available:
                codes.append(DecisionReasonCode.VLM_UNAVAILABLE)
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.HOMOGRAPHY_UNAVAILABLE_OR_LOW_SCORE,
                reason_codes=codes,
                stage1_sources=stage1_sources,
            )
        if not evidence.target_half_known:
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.AMBIGUOUS_TARGET_HALF,
                stage1_sources=stage1_sources,
            )
        if evidence.bounce_on_target_half is False or evidence.bounce_result_hint == "wrong_half":
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.BOUNCE_ON_HITTER_HALF,
                stage1_sources=stage1_sources,
            )
        margin = evidence.line_margin_ratio
        if margin is None and evidence.abs_clearance_m is not None:
            margin = evidence.abs_clearance_m / max(evidence.uncertainty_m, 1e-6)
        if margin is not None and margin < cfg.min_line_margin_ratio:
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.TOO_CLOSE_TO_LINE_FOR_MONOCULAR_CV,
                stage1_sources=stage1_sources,
            )
        if evidence.bounce_result_hint == "in":
            if evidence.signed_clearance_m is not None and evidence.signed_clearance_m > evidence.uncertainty_m:
                return _make_decision(
                    candidate, evidence, cfg,
                    decision="rejected_non_error",
                    result=None,
                    confidence=1.0 - raw_p,
                    raw_probability=raw_p,
                    primary_reason=DecisionReasonCode.BOUNCE_IN_BOUNDS_VERIFIED,
                    stage1_sources=stage1_sources,
                )
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.TOO_CLOSE_TO_LINE_FOR_MONOCULAR_CV,
                stage1_sources=stage1_sources,
            )
        if (
            evidence.bounce_result_hint in ("wide", "long")
            and evidence.vlm_available
            and evidence.vlm_outcome_confidence >= _VLM_HIGH_CONFLICT_CONF
            and (evidence.vlm_in_play_signal or evidence.vlm_agrees_result is False)
        ):
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.TRACKING_VLM_CONFLICT,
                stage1_sources=stage1_sources,
            )

    # Gate 10: no physical kinematic event at all
    if (
        not evidence.is_net_event
        and not evidence.has_bounce_coords
        and not evidence.is_kinematic_stop
        and not (is_double_fault and evidence.is_double_fault)
    ):
        return _make_decision(
            candidate, evidence, cfg,
            decision="rejected_non_error",
            result=None,
            confidence=1.0 - raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.NO_KINEMATIC_EVENT_IN_WINDOW,
            stage1_sources=stage1_sources,
        )

    # ------------------------------------------------------------------
    # Stage 2b: Calibrated probabilistic scorer (+ bounded VLM tie-break)
    # ------------------------------------------------------------------

    resolved_result = _resolve_verified_outcome(candidate, evidence)
    confirm_codes: list[str] = []
    if resolved_result == "double_fault":
        confirm_codes.append(DecisionReasonCode.DOUBLE_FAULT_VERIFIED)
    elif resolved_result == "net":
        confirm_codes.append(DecisionReasonCode.NET_CONTACT_VERIFIED)
    elif resolved_result == "wide":
        confirm_codes.append(DecisionReasonCode.BOUNCE_OUT_WIDE_VERIFIED)
    elif resolved_result == "long":
        confirm_codes.append(DecisionReasonCode.BOUNCE_OUT_LONG_VERIFIED)
    if evidence.is_kinematic_stop:
        confirm_codes.append(DecisionReasonCode.KINEMATIC_STOP_AND_DEAD_BALL)

    independent_signals = 0
    if evidence.is_net_event and evidence.in_net_band is True:
        independent_signals += 1
    if evidence.has_bounce_coords and evidence.bounce_result_hint in ("wide", "long"):
        independent_signals += 1
    if evidence.is_kinematic_stop:
        independent_signals += 1
    if evidence.contact_refined:
        independent_signals += 1
    if evidence.vlm_available and evidence.vlm_agrees_error is True:
        independent_signals += 1
    if independent_signals >= 2 and confirm_codes:
        confirm_codes.append(DecisionReasonCode.MULTI_SIGNAL_CONSENSUS)

    primary_confirm = confirm_codes[0] if confirm_codes else DecisionReasonCode.MULTI_SIGNAL_CONSENSUS

    if raw_p >= cfg.tau_confirm:
        if resolved_result is None:
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.AMBIGUOUS_ERROR_TYPE,
                stage1_sources=stage1_sources,
            )
        return _make_decision(
            candidate, evidence, cfg,
            decision="confirmed_error",
            result=resolved_result,
            confidence=raw_p,
            raw_probability=raw_p,
            primary_reason=primary_confirm,
            reason_codes=confirm_codes,
            stage1_sources=stage1_sources,
        )

    if raw_p <= cfg.tau_reject:
        rej_reason = (
            DecisionReasonCode.BOUNCE_IN_BOUNDS_VERIFIED
            if evidence.bounce_result_hint == "in"
            else DecisionReasonCode.NO_KINEMATIC_EVENT_IN_WINDOW
        )
        return _make_decision(
            candidate, evidence, cfg,
            decision="rejected_non_error",
            result=None,
            confidence=1.0 - raw_p,
            raw_probability=raw_p,
            primary_reason=rej_reason,
            stage1_sources=stage1_sources,
        )

    # Borderline zone: tau_reject < raw_p < tau_confirm
    if vlm_tiebreaker is not None:
        tb_raw = vlm_tiebreaker(candidate, evidence, raw_p)
        delta, is_conflict, note = _parse_tiebreaker_response(tb_raw)
        meta: dict[str, Any] = {"vlm_tiebreak_note": note}
        if is_conflict:
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=raw_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.TRACKING_VLM_CONFLICT,
                stage1_sources=stage1_sources,
                metadata=meta,
            )
        if delta is not None:
            adj_p = _clamp(raw_p + delta, 0.0, 1.0)
            meta["vlm_tiebreak_delta"] = delta
            if adj_p >= cfg.tau_confirm:
                if resolved_result is None:
                    return _make_decision(
                        candidate, evidence, cfg,
                        decision="uncertain",
                        result=None,
                        confidence=adj_p,
                        raw_probability=raw_p,
                        primary_reason=DecisionReasonCode.AMBIGUOUS_ERROR_TYPE,
                        stage1_sources=stage1_sources,
                        metadata=meta,
                    )
                return _make_decision(
                    candidate, evidence, cfg,
                    decision="confirmed_error",
                    result=resolved_result,
                    confidence=adj_p,
                    raw_probability=raw_p,
                    primary_reason=primary_confirm,
                    reason_codes=confirm_codes,
                    stage1_sources=stage1_sources,
                    metadata=meta,
                )
            if adj_p <= cfg.tau_reject:
                rej_reason = (
                    DecisionReasonCode.BOUNCE_IN_BOUNDS_VERIFIED
                    if evidence.bounce_result_hint == "in"
                    else DecisionReasonCode.NO_KINEMATIC_EVENT_IN_WINDOW
                )
                return _make_decision(
                    candidate, evidence, cfg,
                    decision="rejected_non_error",
                    result=None,
                    confidence=1.0 - adj_p,
                    raw_probability=raw_p,
                    primary_reason=rej_reason,
                    stage1_sources=stage1_sources,
                    metadata=meta,
                )
            return _make_decision(
                candidate, evidence, cfg,
                decision="uncertain",
                result=None,
                confidence=adj_p,
                raw_probability=raw_p,
                primary_reason=DecisionReasonCode.BORDERLINE_VLM_TIEBREAK_UNRESOLVED,
                reason_codes=[
                    DecisionReasonCode.BORDERLINE_VLM_TIEBREAK_UNRESOLVED,
                    DecisionReasonCode.LOW_CALIBRATED_CONFIDENCE,
                ],
                stage1_sources=stage1_sources,
                metadata=meta,
            )
        return _make_decision(
            candidate, evidence, cfg,
            decision="uncertain",
            result=None,
            confidence=raw_p,
            raw_probability=raw_p,
            primary_reason=DecisionReasonCode.BORDERLINE_VLM_TIEBREAK_UNRESOLVED,
            reason_codes=[
                DecisionReasonCode.BORDERLINE_VLM_TIEBREAK_UNRESOLVED,
                DecisionReasonCode.LOW_CALIBRATED_CONFIDENCE,
            ],
            stage1_sources=stage1_sources,
            metadata=meta,
        )

    codes = [DecisionReasonCode.LOW_CALIBRATED_CONFIDENCE]
    if not evidence.vlm_available:
        codes.append(DecisionReasonCode.VLM_UNAVAILABLE)
    return _make_decision(
        candidate, evidence, cfg,
        decision="uncertain",
        result=None,
        confidence=raw_p,
        raw_probability=raw_p,
        primary_reason=DecisionReasonCode.LOW_CALIBRATED_CONFIDENCE,
        reason_codes=codes,
        stage1_sources=stage1_sources,
    )


# ---------------------------------------------------------------------------
# End-to-end Stage 1 + Stage 2 runner
# ---------------------------------------------------------------------------


def _lookup_per_candidate(source: Any, candidate: ErrorCandidate) -> Any:
    if source is None:
        return None
    if callable(source):
        return source(candidate)
    if isinstance(source, dict):
        if candidate.candidate_id in source:
            return source[candidate.candidate_id]
        if candidate.error_id is not None and candidate.error_id in source:
            return source[candidate.error_id]
        if candidate.frame_idx is not None and candidate.frame_idx in source:
            return source[candidate.frame_idx]
        return None
    return source


def decide_errors(
    *,
    candidates: Sequence[ErrorCandidate] | None = None,
    ball_observations: Sequence[Any] | None = None,
    ball_events: Sequence[Any] | None = None,
    kinematic_stops: Sequence[Any] | None = None,
    vlm_strokes: Sequence[Any] | None = None,
    manifest_rows: Sequence[Any] | None = None,
    serve_rows: Sequence[Any] | None = None,
    court_cal: Any | None = None,
    drift_ok: bool | None = None,
    target_half: Any | None = None,
    bounce_clearances: Any | None = None,
    bounce_calls: Any | None = None,
    rally_continuations: Any | None = None,
    contact_infos: Any | None = None,
    player_identities: Any | None = None,
    point_contexts: Any | None = None,
    evidence_by_candidate: dict[str, ErrorEvidence] | None = None,
    model: DecisionModelConfig | None = None,
    vlm_tiebreaker: Callable[[ErrorCandidate, ErrorEvidence, float], Any] | None = None,
    vlm_available: bool | None = None,
    strict_no_vlm_invention: bool = True,
    require_player_identity: bool = False,
    dedupe_window_s: float = 0.5,
    window_s: float = 0.5,
    low_fps: bool = False,
) -> list[ErrorDecision]:
    """Run Stage 1 candidate generation and Stage 2 verification end to end."""
    cfg = model.validate() if model is not None else default_decision_model()
    cands = (
        list(candidates)
        if candidates is not None
        else generate_error_candidates(
            ball_events=ball_events,
            kinematic_stops=kinematic_stops,
            vlm_strokes=vlm_strokes,
            manifest_rows=manifest_rows,
            serve_rows=serve_rows,
            dedupe_window_s=dedupe_window_s,
            window_s=window_s,
        )
    )

    decisions: list[ErrorDecision] = []
    for cand in cands:
        if evidence_by_candidate is not None and cand.candidate_id in evidence_by_candidate:
            ev = evidence_by_candidate[cand.candidate_id]
        else:
            p_ctx = _lookup_per_candidate(point_contexts, cand)
            if p_ctx is None and cand.source == "double_fault":
                p_ctx = {
                    "double_fault": True,
                    "serve_number": cand.metadata.get("serve_number", 2),
                }
            k_stop = cand.metadata.get("kinematic_stop")
            ev = extract_error_evidence(
                candidate=cand,
                ball_observations=ball_observations,
                ball_event=cand.ball_event,
                bounce_clearance=_lookup_per_candidate(bounce_clearances, cand),
                bounce_call=_lookup_per_candidate(bounce_calls, cand),
                court_cal=court_cal,
                drift_ok=drift_ok,
                target_half=_lookup_per_candidate(target_half, cand),
                rally_continuation=_lookup_per_candidate(rally_continuations, cand),
                contact_info=_lookup_per_candidate(contact_infos, cand),
                player_identity=_lookup_per_candidate(player_identities, cand),
                vlm_stroke=cand.vlm_stroke,
                point_context=p_ctx,
                kinematic_stop=k_stop,
                vlm_available=vlm_available,
                window_s=cand.window_s,
                low_fps=low_fps,
            )
        decisions.append(
            verify_error_candidate(
                cand,
                ev,
                cfg,
                vlm_tiebreaker=vlm_tiebreaker,
                strict_no_vlm_invention=strict_no_vlm_invention,
                require_player_identity=require_player_identity,
            )
        )
    return decisions


__all__ = [
    "DEFAULT_FEATURE_NAMES",
    "DEFAULT_MODEL_VERSION",
    "DecisionModelConfig",
    "DecisionReasonCode",
    "ErrorCandidate",
    "ErrorDecision",
    "ErrorDecisionLabel",
    "ErrorEvidence",
    "ErrorOutcomeType",
    "MODEL_SCHEMA_VERSION",
    "compute_brier_score",
    "compute_nll",
    "decide_errors",
    "default_decision_model",
    "extract_error_evidence",
    "fit_logistic_weights",
    "generate_error_candidates",
    "score_error_probability",
    "verify_error_candidate",
]

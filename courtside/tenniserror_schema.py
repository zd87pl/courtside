"""Pure-Python / Pydantic contracts for the Courtside x TennisError extension.

This module MUST stay free of heavy CV dependencies (no ``cv2``, ``torch``,
``ultralytics``, or ``numpy`` imports) so ``api/courtside_api/`` can import it
directly inside lightweight CPU/API deployments.

Existing VLM schemas in ``courtside/schema.py`` are intentionally untouched.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Section 8 / SOW §9 configuration flags & defaults
# ---------------------------------------------------------------------------

SCHEMA_VERSION: Literal["tenniserror.v1"] = "tenniserror.v1"

ALLOW_CLIP_DOWNLOAD_DEFAULT: bool = False
ENABLE_GPU_TRACKING: bool = False
ENABLE_VLM: bool = True

CLIP_PRE_SHOT_S: float = 2.0
CLIP_POST_RESULT_S: float = 1.5
CLIP_FLIGHT_FALLBACK_S: float = 1.8
CLIP_MAX_WINDOW_S: float = 20.0
CLIP_NET_FLIGHT_S: float = 0.9
CLIP_LONG_WIDE_FLIGHT_S: float = 2.0

ACCEPTANCE_GATE_MATCH_ID: str | None = None

# ---------------------------------------------------------------------------
# Shared vocabularies (Preface p.3-4 & Plan §2)
# ---------------------------------------------------------------------------

MeasurementSource = Literal[
    "manual_chart",
    "external_analysis",
    "gpu_cv",
    "vlm_legacy",
]
ConfidenceLevel = Literal["low", "medium", "high"]

BallReceived = Literal["easy", "normal", "difficult"]
ErrorClass = Literal["unforced", "forced"]
CourtZone = Literal[1, 2, 3, 4, 5]
Runway = Literal["A", "B", "C"]
RunwaySide = Literal["left", "center", "right"]
Wing = Literal["FH", "BH"]
StrikeZone = Literal[1, 2, 3, 4, 5]
ErrorResult = Literal["wide", "long", "net"]
Handedness = Literal["left", "right"]

ServeSide = Literal["ad", "deuce"]
ServeDirection = Literal["T", "body", "wide"]

ClipQAStatus = Literal[
    "pending",
    "attached",
    "needs_review",
    "flagged",
]

ClipFlagReason = Literal[
    "timestamp_missing",
    "timestamp_out_of_range",
    "source_video_missing",
    "ffmpeg_cut_failed",
    "thumbnail_extraction_failed",
    "wrong_player",
    "wrong_wing",
    "wrong_shot_type",
    "contact_not_visible",
    "result_not_visible",
    "ball_occluded_at_result",
    "multiple_errors_ambiguous",
    "chart_video_mismatch",
    "other",
]

CLIP_FLAG_REASONS: tuple[ClipFlagReason, ...] = (
    "timestamp_missing",
    "timestamp_out_of_range",
    "source_video_missing",
    "ffmpeg_cut_failed",
    "thumbnail_extraction_failed",
    "wrong_player",
    "wrong_wing",
    "wrong_shot_type",
    "contact_not_visible",
    "result_not_visible",
    "ball_occluded_at_result",
    "multiple_errors_ambiguous",
    "chart_video_mismatch",
    "other",
)


# ---------------------------------------------------------------------------
# 2.1 Uncertainty & provenance envelope
# ---------------------------------------------------------------------------


class MeasuredValue(BaseModel, Generic[T]):
    """Strict TennisError semantics: uncertain => value is None, never guessed."""

    model_config = ConfigDict(extra="forbid")

    value: T | None = None
    uncertain: bool = True
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source: MeasurementSource
    reason: str | None = None
    evidence_frame_idx: int | None = None

    @model_validator(mode="after")
    def _check_uncertainty_invariant(self) -> "MeasuredValue[T]":
        if self.value is None and not self.uncertain:
            raise ValueError("uncertain must be True whenever value is None")
        return self

    def display_value(self, blank: str = "Uncertain") -> str:
        """Human-facing representation; never invents a fallback label."""
        if self.value is None or self.uncertain:
            return blank
        if isinstance(self.value, bool):
            return "Yes" if self.value else "No"
        return str(self.value)


def make_measured(
    value: T | None,
    *,
    source: MeasurementSource,
    confidence: float | None = None,
    min_confidence: float | None = None,
    reason: str | None = None,
    evidence_frame_idx: int | None = None,
) -> MeasuredValue[T]:
    """Construct a ``MeasuredValue`` with optional confidence gating.

    When ``value`` is ``None`` or ``confidence`` falls below ``min_confidence``
    (or is missing while ``min_confidence`` is required), the returned value is
    cleared to ``None`` with ``uncertain=True``.
    """
    if value is None:
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=confidence,
            source=source,
            reason=reason or "missing_value",
            evidence_frame_idx=evidence_frame_idx,
        )
    if min_confidence is not None and (
        confidence is None or confidence < min_confidence
    ):
        return MeasuredValue(
            value=None,
            uncertain=True,
            confidence=confidence,
            source=source,
            reason=reason or "below_confidence_threshold",
            evidence_frame_idx=evidence_frame_idx,
        )
    return MeasuredValue(
        value=value,
        uncertain=False,
        confidence=confidence,
        source=source,
        reason=reason,
        evidence_frame_idx=evidence_frame_idx,
    )


# ---------------------------------------------------------------------------
# 2.2 Tracked player profile & 7-tap error schema
# ---------------------------------------------------------------------------


class TrackedPlayerProfile(BaseModel):
    """Match-scoped player identity profile (independent of near/far end)."""

    model_config = ConfigDict(extra="forbid")

    player_id: str
    display_name: str | None = None
    shirt_color: str
    shirt_color_hsv_range: list[tuple[int, int, int]] | None = None
    handedness: Handedness
    opponent_shirt_color: str | None = None
    opponent_handedness: Handedness | None = None


class TennisError7Tap(BaseModel):
    """Preface p.3 — exact 7 taps. Uncertain measurements stay ``value=None``."""

    model_config = ConfigDict(extra="forbid")

    ball_received: MeasuredValue[BallReceived]
    court_zone: MeasuredValue[CourtZone]
    runway: MeasuredValue[Runway]
    runway_side: MeasuredValue[RunwaySide] | None = None
    wing: MeasuredValue[Wing]
    strike_zone: MeasuredValue[StrikeZone]
    return_of_serve: MeasuredValue[bool]
    result: MeasuredValue[ErrorResult]

    @property
    def error_class(self) -> ErrorClass | None:
        if self.ball_received.value is None:
            return None
        return "forced" if self.ball_received.value == "difficult" else "unforced"


# ---------------------------------------------------------------------------
# 2.4 Clip QA record ("Flag, Never Substitute")
# ---------------------------------------------------------------------------


class ClipQARecord(BaseModel):
    """Per-clip QA status record with structural anti-substitution invariant."""

    model_config = ConfigDict(extra="forbid")

    status: ClipQAStatus = "pending"
    reasons: list[ClipFlagReason] = Field(default_factory=list)
    notes: str = ""
    automated_checks: dict[str, bool | None] = Field(default_factory=dict)
    reviewed_by: str | None = None
    reviewed_at: datetime | None = None
    substituted: Literal[False] = False


# ---------------------------------------------------------------------------
# 2.3 Separate serve schema
# ---------------------------------------------------------------------------


class TennisErrorServeRow(BaseModel):
    """Serve tracking row, strictly separate from ``TennisError7Tap``."""

    model_config = ConfigDict(extra="forbid")

    serve_id: str
    point_index: int | None = None
    player_id: str
    t_s: float
    serve_number: Literal[1, 2]
    court: MeasuredValue[ServeSide]
    missed: MeasuredValue[bool]
    intended_direction: MeasuredValue[ServeDirection] | None = None
    double_fault: bool = False
    first_serve_fault_ref: str | None = None
    source: MeasurementSource
    clip_qa: ClipQARecord | None = None

    @model_validator(mode="after")
    def _check_double_fault_invariant(self) -> "TennisErrorServeRow":
        if self.double_fault and (
            self.serve_number != 2 or self.missed.value is not True
        ):
            raise ValueError(
                "double_fault may only be True when serve_number == 2 "
                "and missed.value is True"
            )
        return self


# ---------------------------------------------------------------------------
# 2.5 External charted-error manifest
# ---------------------------------------------------------------------------


class ChartedErrorInput(BaseModel):
    """One externally charted error row (immutable ID and tap specification)."""

    model_config = ConfigDict(extra="forbid")

    error_id: str
    point_index: int | None = None
    rally_index: int | None = None
    player_id: str
    t_contact_s: float | None = None
    rally_start_s: float | None = None
    rally_end_s: float | None = None
    t_result_s: float | None = None
    taps: TennisError7Tap
    source_row_ref: str | None = None


class ChartedMatchManifest(BaseModel):
    """Immutable manifest for a charted match (``schema_version='tenniserror.v1'``)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["tenniserror.v1"] = SCHEMA_VERSION
    match_id: str
    video_filename: str
    video_sha256: str | None = None
    tracked_player: TrackedPlayerProfile
    expected_error_count: int = Field(ge=0, frozen=True)
    errors: list[ChartedErrorInput]
    serves: list[TennisErrorServeRow] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 3.2 & 8 Timing and feature-flag configuration models
# ---------------------------------------------------------------------------


class ClipTimingConfig(BaseModel):
    """Timing rules for evidence/thumbnail clip cutting (SOW §4.3, §9.2)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pre_shot_s: float = Field(default=CLIP_PRE_SHOT_S, ge=0.0)
    post_result_s: float = Field(default=CLIP_POST_RESULT_S, ge=0.0)
    fallback_flight_s: float = Field(default=CLIP_FLIGHT_FALLBACK_S, ge=0.0)
    max_window_s: float = Field(default=CLIP_MAX_WINDOW_S, gt=0.0)
    net_flight_s: float = Field(default=CLIP_NET_FLIGHT_S, ge=0.0)
    long_wide_flight_s: float = Field(default=CLIP_LONG_WIDE_FLIGHT_S, ge=0.0)

    def flight_for_result(self, result: ErrorResult | None) -> float:
        """Select flight-duration fallback based on charted result type."""
        if result == "net":
            return self.net_flight_s
        if result in ("long", "wide"):
            return self.long_wide_flight_s
        return self.fallback_flight_s


class TennisErrorConfig(BaseModel):
    """Section 9 / Plan §8 owner-decision configuration envelope."""

    model_config = ConfigDict(extra="forbid")

    enable_vlm: bool = ENABLE_VLM
    enable_gpu_tracking: bool = ENABLE_GPU_TRACKING
    allow_clip_download_default: bool = ALLOW_CLIP_DOWNLOAD_DEFAULT
    worker_kind: Literal["cpu", "gpu"] = "cpu"
    clip_crf: int = Field(default=18, ge=0, le=51)
    clip_timing: ClipTimingConfig = Field(default_factory=ClipTimingConfig)
    acceptance_gate_match_id: str | None = ACCEPTANCE_GATE_MATCH_ID
    retain_source_after_analysis: bool = True


__all__ = [
    "ACCEPTANCE_GATE_MATCH_ID",
    "ALLOW_CLIP_DOWNLOAD_DEFAULT",
    "BallReceived",
    "CLIP_FLAG_REASONS",
    "CLIP_FLIGHT_FALLBACK_S",
    "CLIP_LONG_WIDE_FLIGHT_S",
    "CLIP_MAX_WINDOW_S",
    "CLIP_NET_FLIGHT_S",
    "CLIP_POST_RESULT_S",
    "CLIP_PRE_SHOT_S",
    "ChartedErrorInput",
    "ChartedMatchManifest",
    "ClipFlagReason",
    "ClipQARecord",
    "ClipQAStatus",
    "ClipTimingConfig",
    "ConfidenceLevel",
    "CourtZone",
    "ENABLE_GPU_TRACKING",
    "ENABLE_VLM",
    "ErrorClass",
    "ErrorResult",
    "Handedness",
    "MeasuredValue",
    "MeasurementSource",
    "Runway",
    "RunwaySide",
    "SCHEMA_VERSION",
    "ServeDirection",
    "ServeSide",
    "StrikeZone",
    "TennisError7Tap",
    "TennisErrorConfig",
    "TennisErrorServeRow",
    "TrackedPlayerProfile",
    "Wing",
    "make_measured",
]

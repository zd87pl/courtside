"""Pure-Python / Pydantic contracts for the Courtside x TennisError extension.

This module MUST stay free of heavy CV dependencies (no ``cv2``, ``torch``,
``ultralytics``, or ``numpy`` imports) so ``api/courtside_api/`` can import it
directly inside lightweight CPU/API deployments.

Existing VLM schemas in ``courtside/schema.py`` are intentionally untouched.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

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
# Shared vocabularies (Preface p.3-4, Plan §2, & TEM Singles Player ID Spec)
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

# Exact 11-colour TEM Singles Player Identification palette
CLOTHING_COLORS: tuple[str, ...] = (
    "white",
    "black",
    "grey",
    "navy",
    "blue",
    "red",
    "pink",
    "green",
    "yellow",
    "orange",
    "purple",
)
ClothingColor = Literal[
    "white",
    "black",
    "grey",
    "navy",
    "blue",
    "red",
    "pink",
    "green",
    "yellow",
    "orange",
    "purple",
]

NO_HAT: Literal["no hat"] = "no hat"
HEADWEAR_CHOICES: tuple[str, ...] = (NO_HAT, *CLOTHING_COLORS)
HeadwearChoice = Literal[
    "no hat",
    "white",
    "black",
    "grey",
    "navy",
    "blue",
    "red",
    "pink",
    "green",
    "yellow",
    "orange",
    "purple",
]

_COLOR_ALIASES: dict[str, str] = {
    "gray": "grey",
}

_HEADWEAR_ALIASES: dict[str, str] = {
    "gray": "grey",
    "no_hat": "no hat",
    "no-hat": "no hat",
    "nohat": "no hat",
}


def normalize_clothing_color(value: Any) -> ClothingColor:
    """Normalize and validate against the exact 11-colour TEM clothing palette."""
    if not isinstance(value, str):
        raise ValueError(
            f"Clothing colour must be one of {list(CLOTHING_COLORS)}, got {type(value).__name__}"
        )
    norm = " ".join(value.strip().lower().split())
    norm = _COLOR_ALIASES.get(norm, norm)
    if norm not in CLOTHING_COLORS:
        raise ValueError(
            f"Invalid clothing colour {value!r}; must be one of {list(CLOTHING_COLORS)}"
        )
    return norm  # type: ignore[return-value]


def normalize_headwear(value: Any) -> HeadwearChoice:
    """Normalize and validate headwear (one of the 11 TEM colours or 'no hat')."""
    if not isinstance(value, str):
        raise ValueError(
            f"Headwear must be 'no hat' or one of {list(CLOTHING_COLORS)}, got {type(value).__name__}"
        )
    norm = " ".join(value.strip().lower().split())
    norm = _HEADWEAR_ALIASES.get(norm, norm)
    if norm not in HEADWEAR_CHOICES:
        raise ValueError(
            f"Invalid headwear {value!r}; must be 'no hat' or one of {list(CLOTHING_COLORS)}"
        )
    return norm  # type: ignore[return-value]


def _normalize_handedness(value: Any) -> Handedness:
    if not isinstance(value, str):
        raise ValueError("Handedness must be 'left' or 'right' (never pre-selected)")
    norm = value.strip().lower()
    if norm not in ("left", "right"):
        raise ValueError(f"Invalid handedness {value!r}; must be 'left' or 'right'")
    return norm  # type: ignore[return-value]


def _clean_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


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
# 2.2 Singles Player Identification (TEM Dec 21, 2026 spec) & TrackedPlayerProfile
# ---------------------------------------------------------------------------


class PlayerIdentificationError(ValueError):
    """Raised when required TEM Singles Player Identification fields are missing/invalid."""

    code: str = "incomplete_player_identification"

    def __init__(
        self,
        message: str,
        *,
        missing_fields: list[str] | None = None,
        invalid_fields: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.missing_fields: list[str] = list(missing_fields or [])
        self.invalid_fields: dict[str, str] = dict(invalid_fields or {})

    def to_detail(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": str(self),
            "missing_fields": self.missing_fields,
            "invalid_fields": self.invalid_fields,
        }


class OpponentIdentity(BaseModel):
    """Opponent clothing & optional name (TEM Singles Player Identification).

    The opponent does NOT receive an error report; ``name`` is optional and used
    only to title opponent weaknesses and game-plan notes.
    """

    model_config = ConfigDict(extra="forbid")

    shirt: ClothingColor
    headwear: HeadwearChoice
    name: str | None = None
    handedness: Handedness | None = None

    @field_validator("shirt", mode="before")
    @classmethod
    def _val_shirt(cls, v: Any) -> ClothingColor:
        return normalize_clothing_color(v)

    @field_validator("headwear", mode="before")
    @classmethod
    def _val_headwear(cls, v: Any) -> HeadwearChoice:
        return normalize_headwear(v)

    @field_validator("name", mode="before")
    @classmethod
    def _val_name(cls, v: Any) -> str | None:
        return _clean_optional_str(v)

    @field_validator("handedness", mode="before")
    @classmethod
    def _val_handedness(cls, v: Any) -> Handedness | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return _normalize_handedness(v)


class SinglesPlayerIdentification(BaseModel):
    """Strict 4-step TEM Singles Player Identification pre-charting intake.

    Nothing is pre-selected or defaulted: ``player_name``, ``handedness``,
    ``shirt``, ``shorts``, ``headwear``, ``opponent.shirt``, and
    ``opponent.headwear`` are all strictly required before charting can begin.
    """

    model_config = ConfigDict(extra="forbid")

    player_name: str
    handedness: Handedness
    shirt: ClothingColor
    shorts: ClothingColor
    headwear: HeadwearChoice
    match_date: str | None = None
    opponent: OpponentIdentity

    @model_validator(mode="before")
    @classmethod
    def _accept_flat_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "shirt" not in out and "shirt_color" in out:
            out["shirt"] = out.pop("shirt_color")
        if "shorts" not in out and "shorts_color" in out:
            out["shorts"] = out.pop("shorts_color")
        if "player_name" not in out and "display_name" in out:
            out["player_name"] = out.pop("display_name")

        # Build nested opponent dict from flat opponent_* keys if needed
        opp_flat_keys = (
            ("opponent_shirt", "shirt"),
            ("opponent_shirt_color", "shirt"),
            ("opponent_headwear", "headwear"),
            ("opponent_name", "name"),
            ("opponent_handedness", "handedness"),
        )
        if "opponent" not in out:
            opp: dict[str, Any] = {}
            for src_key, dst_key in opp_flat_keys:
                if src_key in out:
                    val = out.pop(src_key)
                    if dst_key not in opp and val is not None:
                        opp[dst_key] = val
            if opp:
                out["opponent"] = opp
        else:
            for src_key, _ in opp_flat_keys:
                out.pop(src_key, None)
        return out

    @field_validator("player_name", mode="before")
    @classmethod
    def _val_player_name(cls, v: Any) -> str:
        cleaned = _clean_optional_str(v)
        if not cleaned:
            raise ValueError("player_name is required and must be non-empty")
        return cleaned

    @field_validator("handedness", mode="before")
    @classmethod
    def _val_handedness(cls, v: Any) -> Handedness:
        return _normalize_handedness(v)

    @field_validator("shirt", "shorts", mode="before")
    @classmethod
    def _val_clothing_color(cls, v: Any) -> ClothingColor:
        return normalize_clothing_color(v)

    @field_validator("headwear", mode="before")
    @classmethod
    def _val_headwear(cls, v: Any) -> HeadwearChoice:
        return normalize_headwear(v)

    @field_validator("match_date", mode="before")
    @classmethod
    def _val_match_date(cls, v: Any) -> str | None:
        return _clean_optional_str(v)


class TrackedPlayerProfile(BaseModel):
    """Match-scoped player identity profile (independent of near/far end).

    Supports both legacy fields (``shirt_color``, ``opponent_shirt_color``) and
    the full TEM Singles Player Identification fields (``player_name``,
    ``shorts_color``/``shorts``, ``headwear``, ``match_date``, and
    ``opponent`` / ``opponent_headwear`` / ``opponent_name``).
    """

    model_config = ConfigDict(extra="forbid")

    player_id: str
    display_name: str | None = None
    player_name: str | None = None
    shirt_color: ClothingColor
    shorts_color: ClothingColor | None = None
    headwear: HeadwearChoice | None = None
    shirt_color_hsv_range: list[tuple[int, int, int]] | None = None
    handedness: Handedness
    match_date: str | None = None
    opponent_shirt_color: ClothingColor | None = None
    opponent_headwear: HeadwearChoice | None = None
    opponent_name: str | None = None
    opponent_handedness: Handedness | None = None
    opponent: OpponentIdentity | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_aliases(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "shirt_color" not in out and "shirt" in out:
            out["shirt_color"] = out.pop("shirt")
        if "shorts_color" not in out and "shorts" in out:
            out["shorts_color"] = out.pop("shorts")
        if "opponent_shirt_color" not in out and "opponent_shirt" in out:
            out["opponent_shirt_color"] = out.pop("opponent_shirt")

        # Sync nested opponent object with flat opponent_* fields
        opp = out.get("opponent")
        if isinstance(opp, OpponentIdentity):
            opp_dict = opp.model_dump()
        elif isinstance(opp, dict):
            opp_dict = dict(opp)
        else:
            opp_dict = None

        if opp_dict is not None:
            if out.get("opponent_shirt_color") is None and opp_dict.get("shirt") is not None:
                out["opponent_shirt_color"] = opp_dict["shirt"]
            if out.get("opponent_headwear") is None and opp_dict.get("headwear") is not None:
                out["opponent_headwear"] = opp_dict["headwear"]
            if out.get("opponent_name") is None and opp_dict.get("name") is not None:
                out["opponent_name"] = opp_dict["name"]
            if out.get("opponent_handedness") is None and opp_dict.get("handedness") is not None:
                out["opponent_handedness"] = opp_dict["handedness"]

        # Sync player_name <-> display_name
        pname = _clean_optional_str(out.get("player_name"))
        dname = _clean_optional_str(out.get("display_name"))
        if pname and not dname:
            out["display_name"] = pname
        elif dname and not pname:
            out["player_name"] = dname

        return out

    @field_validator("shirt_color", mode="before")
    @classmethod
    def _val_shirt_color(cls, v: Any) -> ClothingColor:
        return normalize_clothing_color(v)

    @field_validator("shorts_color", "opponent_shirt_color", mode="before")
    @classmethod
    def _val_optional_color(cls, v: Any) -> ClothingColor | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return normalize_clothing_color(v)

    @field_validator("headwear", "opponent_headwear", mode="before")
    @classmethod
    def _val_optional_headwear(cls, v: Any) -> HeadwearChoice | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return normalize_headwear(v)

    @field_validator("handedness", mode="before")
    @classmethod
    def _val_handedness(cls, v: Any) -> Handedness:
        return _normalize_handedness(v)

    @field_validator("opponent_handedness", mode="before")
    @classmethod
    def _val_opp_handedness(cls, v: Any) -> Handedness | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        return _normalize_handedness(v)

    @field_validator("display_name", "player_name", "match_date", "opponent_name", mode="before")
    @classmethod
    def _val_opt_str(cls, v: Any) -> str | None:
        return _clean_optional_str(v)

    @model_validator(mode="after")
    def _populate_opponent_if_complete(self) -> "TrackedPlayerProfile":
        if (
            self.opponent is None
            and self.opponent_shirt_color is not None
            and self.opponent_headwear is not None
        ):
            self.opponent = OpponentIdentity(
                shirt=self.opponent_shirt_color,
                headwear=self.opponent_headwear,
                name=self.opponent_name,
                handedness=self.opponent_handedness,
            )
        return self

    def to_singles_identification(self) -> SinglesPlayerIdentification:
        """Strictly validate and convert to ``SinglesPlayerIdentification``."""
        return validate_singles_player_identification(self)


def validate_singles_player_identification(
    source: ChartedMatchManifest
    | TrackedPlayerProfile
    | SinglesPlayerIdentification
    | dict[str, Any]
    | None,
) -> SinglesPlayerIdentification:
    """Enforce the TEM Singles Player Identification hard pre-charting gate.

    All 7 required fields must be present and valid before charting can start:
      1. ``player_name`` (non-empty)
      2. ``handedness`` ('left' or 'right', never pre-selected)
      3. ``shirt`` (11-colour palette)
      4. ``shorts`` (11-colour palette)
      5. ``headwear`` (11-colour palette or 'no hat')
      6. ``opponent.shirt`` (11-colour palette)
      7. ``opponent.headwear`` (11-colour palette or 'no hat')

    Raises ``PlayerIdentificationError`` listing exact ``missing_fields`` and
    ``invalid_fields`` if the intake is incomplete.
    """
    if isinstance(source, SinglesPlayerIdentification):
        return source

    if isinstance(source, ChartedMatchManifest):
        if source.player_identification is not None:
            return source.player_identification
        source = source.tracked_player

    if source is None:
        missing = [
            "player_name",
            "handedness",
            "shirt",
            "shorts",
            "headwear",
            "opponent.shirt",
            "opponent.headwear",
        ]
        raise PlayerIdentificationError(
            "Singles Player Identification is required before charting can start: "
            f"missing {', '.join(missing)}.",
            missing_fields=missing,
        )

    if isinstance(source, TrackedPlayerProfile):
        raw: dict[str, Any] = {
            "player_name": source.player_name or source.display_name,
            "handedness": source.handedness,
            "shirt": source.shirt_color,
            "shorts": source.shorts_color,
            "headwear": source.headwear,
            "match_date": source.match_date,
            "opponent": {
                "shirt": source.opponent.shirt if source.opponent else source.opponent_shirt_color,
                "headwear": source.opponent.headwear if source.opponent else source.opponent_headwear,
                "name": source.opponent.name if source.opponent else source.opponent_name,
                "handedness": source.opponent.handedness if source.opponent else source.opponent_handedness,
            },
        }
    elif isinstance(source, dict):
        opp_raw = source.get("opponent") if isinstance(source.get("opponent"), dict) else {}
        raw = {
            "player_name": source.get("player_name") or source.get("display_name"),
            "handedness": source.get("handedness"),
            "shirt": source.get("shirt") if source.get("shirt") is not None else source.get("shirt_color"),
            "shorts": source.get("shorts") if source.get("shorts") is not None else source.get("shorts_color"),
            "headwear": source.get("headwear"),
            "match_date": source.get("match_date"),
            "opponent": {
                "shirt": (
                    opp_raw.get("shirt")
                    if opp_raw.get("shirt") is not None
                    else (
                        source.get("opponent_shirt")
                        if source.get("opponent_shirt") is not None
                        else source.get("opponent_shirt_color")
                    )
                ),
                "headwear": (
                    opp_raw.get("headwear")
                    if opp_raw.get("headwear") is not None
                    else source.get("opponent_headwear")
                ),
                "name": (
                    opp_raw.get("name")
                    if opp_raw.get("name") is not None
                    else source.get("opponent_name")
                ),
                "handedness": (
                    opp_raw.get("handedness")
                    if opp_raw.get("handedness") is not None
                    else source.get("opponent_handedness")
                ),
            },
        }
    else:
        raise PlayerIdentificationError(
            f"Unsupported player identification payload: {type(source).__name__}",
            invalid_fields={"player_identification": "invalid_type"},
        )

    missing_fields: list[str] = []
    invalid_fields: dict[str, str] = {}

    pname = _clean_optional_str(raw.get("player_name"))
    if not pname:
        missing_fields.append("player_name")

    raw_hand = raw.get("handedness")
    hand_val: Handedness | None = None
    if raw_hand is None or (isinstance(raw_hand, str) and not raw_hand.strip()):
        missing_fields.append("handedness")
    else:
        try:
            hand_val = _normalize_handedness(raw_hand)
        except ValueError as exc:
            invalid_fields["handedness"] = str(exc)

    raw_shirt = raw.get("shirt")
    shirt_val: ClothingColor | None = None
    if raw_shirt is None or (isinstance(raw_shirt, str) and not raw_shirt.strip()):
        missing_fields.append("shirt")
    else:
        try:
            shirt_val = normalize_clothing_color(raw_shirt)
        except ValueError as exc:
            invalid_fields["shirt"] = str(exc)

    raw_shorts = raw.get("shorts")
    shorts_val: ClothingColor | None = None
    if raw_shorts is None or (isinstance(raw_shorts, str) and not raw_shorts.strip()):
        missing_fields.append("shorts")
    else:
        try:
            shorts_val = normalize_clothing_color(raw_shorts)
        except ValueError as exc:
            invalid_fields["shorts"] = str(exc)

    raw_headwear = raw.get("headwear")
    headwear_val: HeadwearChoice | None = None
    if raw_headwear is None or (isinstance(raw_headwear, str) and not raw_headwear.strip()):
        missing_fields.append("headwear")
    else:
        try:
            headwear_val = normalize_headwear(raw_headwear)
        except ValueError as exc:
            invalid_fields["headwear"] = str(exc)

    opp = raw.get("opponent") or {}
    raw_opp_shirt = opp.get("shirt")
    opp_shirt_val: ClothingColor | None = None
    if raw_opp_shirt is None or (isinstance(raw_opp_shirt, str) and not raw_opp_shirt.strip()):
        missing_fields.append("opponent.shirt")
    else:
        try:
            opp_shirt_val = normalize_clothing_color(raw_opp_shirt)
        except ValueError as exc:
            invalid_fields["opponent.shirt"] = str(exc)

    raw_opp_headwear = opp.get("headwear")
    opp_headwear_val: HeadwearChoice | None = None
    if raw_opp_headwear is None or (isinstance(raw_opp_headwear, str) and not raw_opp_headwear.strip()):
        missing_fields.append("opponent.headwear")
    else:
        try:
            opp_headwear_val = normalize_headwear(raw_opp_headwear)
        except ValueError as exc:
            invalid_fields["opponent.headwear"] = str(exc)

    opp_hand_val: Handedness | None = None
    raw_opp_hand = opp.get("handedness")
    if raw_opp_hand is not None and not (isinstance(raw_opp_hand, str) and not raw_opp_hand.strip()):
        try:
            opp_hand_val = _normalize_handedness(raw_opp_hand)
        except ValueError as exc:
            invalid_fields["opponent.handedness"] = str(exc)

    if missing_fields or invalid_fields:
        parts: list[str] = []
        if missing_fields:
            parts.append(f"missing required fields: {', '.join(missing_fields)}")
        if invalid_fields:
            parts.append(f"invalid fields: {', '.join(sorted(invalid_fields))}")
        raise PlayerIdentificationError(
            "Incomplete Singles Player Identification — charting cannot start ("
            + "; ".join(parts)
            + ").",
            missing_fields=missing_fields,
            invalid_fields=invalid_fields,
        )

    return SinglesPlayerIdentification(
        player_name=pname,  # type: ignore[arg-type]
        handedness=hand_val,  # type: ignore[arg-type]
        shirt=shirt_val,  # type: ignore[arg-type]
        shorts=shorts_val,  # type: ignore[arg-type]
        headwear=headwear_val,  # type: ignore[arg-type]
        match_date=_clean_optional_str(raw.get("match_date")),
        opponent=OpponentIdentity(
            shirt=opp_shirt_val,  # type: ignore[arg-type]
            headwear=opp_headwear_val,  # type: ignore[arg-type]
            name=_clean_optional_str(opp.get("name")),
            handedness=opp_hand_val,
        ),
    )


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
    player_identification: SinglesPlayerIdentification | None = None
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
    "CLOTHING_COLORS",
    "ChartedErrorInput",
    "ChartedMatchManifest",
    "ClipFlagReason",
    "ClipQARecord",
    "ClipQAStatus",
    "ClipTimingConfig",
    "ClothingColor",
    "ConfidenceLevel",
    "CourtZone",
    "ENABLE_GPU_TRACKING",
    "ENABLE_VLM",
    "ErrorClass",
    "ErrorResult",
    "HEADWEAR_CHOICES",
    "Handedness",
    "HeadwearChoice",
    "MeasuredValue",
    "MeasurementSource",
    "NO_HAT",
    "OpponentIdentity",
    "PlayerIdentificationError",
    "Runway",
    "RunwaySide",
    "SCHEMA_VERSION",
    "ServeDirection",
    "ServeSide",
    "SinglesPlayerIdentification",
    "StrikeZone",
    "TennisError7Tap",
    "TennisErrorConfig",
    "TennisErrorServeRow",
    "TrackedPlayerProfile",
    "Wing",
    "make_measured",
    "normalize_clothing_color",
    "normalize_headwear",
    "validate_singles_player_identification",
]

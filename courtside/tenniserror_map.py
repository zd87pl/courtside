"""Explicit coordinate & label mappings for TennisError vs. Courtside legacy.

This module isolates TennisError's Preface p.3 definitions (Court zone 1-5,
Runway A-C, Strike zone 1-5, handedness-aware Wing FH/BH) without mutating
``courtside/court.py``, ``courtside/ball.py``, or ``courtside/schema.py``.

All boundary constants are exported at module level so they can be calibrated
directly against the 40-error manual ground truth.
"""

from __future__ import annotations

from collections.abc import Mapping

from .tenniserror_schema import (
    BallReceived,
    CourtZone,
    ErrorResult,
    Handedness,
    Runway,
    RunwaySide,
    StrikeZone,
    Wing,
)

# ---------------------------------------------------------------------------
# ITF court geometry constants (kept in sync with courtside/court.py)
# ---------------------------------------------------------------------------

COURT_W_M: float = 10.97
COURT_L_M: float = 23.77
ALLEY_M: float = 1.37
SINGLES_W_M: float = COURT_W_M - 2.0 * ALLEY_M  # 8.23m
HALF_COURT_L_M: float = COURT_L_M / 2.0         # 11.885m
SINGLES_CENTER_X_M: float = COURT_W_M / 2.0     # 5.485m

# ---------------------------------------------------------------------------
# Tunable TennisError court-zone boundaries (Plan §2.2)
# ---------------------------------------------------------------------------

ZONE_1_NET_MAX_M: float = 2.5
ZONE_2_MID_MAX_M: float = 9.5
ZONE_3_INSIDE_BASELINE_M: float = 1.2
ZONE_3_BEHIND_BASELINE_M: float = 0.3
ZONE_4_BEHIND_BASELINE_MAX_M: float = 1.83  # 6 ft behind baseline

TENNISERROR_COURT_ZONE_NAMES: dict[CourtZone, str] = {
    1: "at net",
    2: "mid-court",
    3: "at baseline",
    4: "baseline to 6ft behind",
    5: "deep toward fence",
}

# ---------------------------------------------------------------------------
# Tunable TennisError runway boundaries (Plan §2.2)
# ---------------------------------------------------------------------------

RUNWAY_A_HALF_WIDTH_M: float = SINGLES_W_M / 6.0  # ~1.37m from singles center
RUNWAY_B_HALF_WIDTH_M: float = SINGLES_W_M / 2.0  # 4.115m (singles sideline)
RUNWAY_DISP_B_MAX_M: float = 2.5                  # refines B -> C when starting off-center

TENNISERROR_RUNWAY_NAMES: dict[Runway, str] = {
    "A": "centre",
    "B": "one step wide",
    "C": "fully wide",
}

# ---------------------------------------------------------------------------
# Tunable TennisError strike-zone boundaries (Plan §2.2, image y grows DOWN)
# ---------------------------------------------------------------------------

STRIKE_ABOVE_SHOULDER_MARGIN_TORSO: float = 0.15
STRIKE_SHOULDER_LOWER_TORSO: float = 0.25
STRIKE_KNEE_BAND_TORSO: float = 0.35
STRIKE_ANKLE_ESTIMATE_KNEE_RATIO: float = 0.85
STRIKE_ANKLE_MARGIN_TORSO: float = 0.20

TENNISERROR_STRIKE_ZONE_NAMES: dict[StrikeZone, str] = {
    1: "above shoulder",
    2: "shoulder",
    3: "waist",
    4: "knee",
    5: "at/below ankle",
}

# ---------------------------------------------------------------------------
# Legacy Courtside -> TennisError alias tables (explicit & loss-documented)
# ---------------------------------------------------------------------------

# Legacy court.py ZONE_NAMES: {1:"net", 2:"mid-court", 3:"no-man's land", 4:"baseline", 5:"back"}
# Note: legacy zone 5 ("back": depth > 0.5m) spans TennisError zones 4 & 5.
LEGACY_COURT_ZONE_TO_TENNISERROR: dict[int, CourtZone] = {
    1: 1,
    2: 2,
    3: 2,
    4: 3,
    5: 4,
}

LEGACY_COURT_ZONE_LABEL_TO_TENNISERROR: dict[str, CourtZone] = {
    "net": 1,
    "at_net": 1,
    "at net": 1,
    "mid-court": 2,
    "midcourt": 2,
    "mid_court": 2,
    "no-man's land": 2,
    "no_mans_land": 2,
    "baseline": 3,
    "at_baseline": 3,
    "at baseline": 3,
    "back": 4,
    "behind_baseline": 4,
    "baseline_to_6ft": 4,
    "deep": 5,
    "fence": 5,
    "deep_fence": 5,
}

# Legacy court.py RUNWAYS & LANES -> (Runway, RunwaySide)
LEGACY_RUNWAY_TO_TENNISERROR: dict[str, tuple[Runway, RunwaySide]] = {
    "C-L": ("C", "left"),
    "B-L": ("B", "left"),
    "A": ("A", "center"),
    "B-R": ("B", "right"),
    "C-R": ("C", "right"),
    "wide_left": ("C", "left"),
    "left": ("B", "left"),
    "center": ("A", "center"),
    "centre": ("A", "center"),
    "right": ("B", "right"),
    "wide_right": ("C", "right"),
    "B": ("B", "center"),
    "C": ("C", "center"),
}

# Legacy ball.py 6 body zones -> TennisError 5 strike zones.
# Note: "shoulder_to_head" and "above_head" both collapse to 1 (above shoulder).
LEGACY_BALL_ZONE_TO_TENNISERROR: dict[str, StrikeZone] = {
    "above_head": 1,
    "shoulder_to_head": 1,
    "above_shoulder": 1,
    "chest_to_shoulder": 2,
    "shoulder": 2,
    "hip_to_chest": 3,
    "waist": 3,
    "knee_to_hip": 4,
    "knee": 4,
    "below_knee": 5,
    "ankle": 5,
    "below_ankle": 5,
    "low": 5,
}

# Legacy schema.py Outcome -> TennisError ErrorResult (only error outcomes map)
LEGACY_OUTCOME_TO_RESULT: dict[str, ErrorResult] = {
    "wide": "wide",
    "out_wide": "wide",
    "long": "long",
    "out_long": "long",
    "net": "net",
}

LEGACY_RECEIVED_TO_TENNISERROR: dict[str, BallReceived] = {
    "easy": "easy",
    "normal": "normal",
    "difficult": "difficult",
}

_HANDEDNESS_FH_SIDE: dict[Handedness, str] = {
    "right": "right",
    "left": "left",
}


# ---------------------------------------------------------------------------
# Canonical TennisError mapping functions (Plan §2.2)
# ---------------------------------------------------------------------------


def tenniserror_court_zone(
    dist_from_net_m: float,
    depth_behind_baseline_m: float = 0.0,
) -> CourtZone:
    """Map player standing position to TennisError court zone ``1..5``.

    - ``1``: at net (``dist_from_net_m <= 2.5``)
    - ``2``: mid-court (``2.5 < dist_from_net_m <= 9.5``)
    - ``3``: at baseline (beyond mid-court up to ``+0.3m`` behind baseline)
    - ``4``: baseline to 6 ft behind (``+0.3m < depth <= +1.83m``)
    - ``5``: deep toward fence (``depth > +1.83m``)

    Depth behind baseline is checked before ``dist_from_net_m`` for zones 4/5;
    net/mid-court checks run before the zone-3 baseline catch-all so omitting
    ``depth_behind_baseline_m`` (default ``0.0``) works naturally.
    """
    if depth_behind_baseline_m > ZONE_4_BEHIND_BASELINE_MAX_M:
        return 5
    if depth_behind_baseline_m > ZONE_3_BEHIND_BASELINE_M:
        return 4
    if dist_from_net_m <= ZONE_1_NET_MAX_M:
        return 1
    if dist_from_net_m <= ZONE_2_MID_MAX_M:
        return 2
    return 3


def tenniserror_runway(
    x_player_m: float,
    lateral_displacement_m: float | None = None,
) -> tuple[Runway, RunwaySide]:
    """Map player lateral court coordinate (meters, doubles frame) to ``(Runway, RunwaySide)``.

    Singles-centered symmetric buckets:
    - ``A``: centre third of singles width (``|x - center| <= SINGLES_W/6``)
    - ``B``: outer singles thirds ("one step wide")
    - ``C``: beyond singles sidelines / doubles alley+ ("fully wide")

    If ``lateral_displacement_m`` is provided and ``|disp| >= RUNWAY_DISP_B_MAX_M``,
    a ``B`` position is refined to ``C`` (player moved fully wide from an
    off-center start).
    """
    dx = x_player_m - SINGLES_CENTER_X_M
    abs_dx = abs(dx)

    if abs_dx <= RUNWAY_A_HALF_WIDTH_M:
        runway: Runway = "A"
        side: RunwaySide = "center"
    elif abs_dx <= RUNWAY_B_HALF_WIDTH_M:
        runway = "B"
        side = "left" if dx < 0 else "right"
    else:
        runway = "C"
        side = "left" if dx < 0 else "right"

    if (
        lateral_displacement_m is not None
        and runway == "B"
        and abs(lateral_displacement_m) >= RUNWAY_DISP_B_MAX_M
    ):
        runway = "C"

    return runway, side


def tenniserror_strike_zone(
    ball_y: float | None,
    body_lines: Mapping[str, float] | None,
    *,
    is_wrist_proxy: bool = False,
    confidence: float | None = None,
    min_confidence: float = 0.5,
) -> StrikeZone | None:
    """Map actual ball contact height (image ``y``, growing downward) to ``1..5``.

    NEVER emits ``wrist_proxy`` as a measured strike zone — returns ``None``
    immediately when ``is_wrist_proxy=True``. Also returns ``None`` if
    confidence is below ``min_confidence`` or required body lines are invalid.
    """
    if is_wrist_proxy:
        return None
    if ball_y is None or body_lines is None:
        return None
    if confidence is not None and confidence < min_confidence:
        return None

    shoulder = body_lines.get("shoulder")
    hip = body_lines.get("hip")
    knee = body_lines.get("knee")
    if shoulder is None or hip is None or knee is None:
        return None
    if hip <= shoulder:
        return None

    torso = hip - shoulder
    ankle = body_lines.get("ankle")
    if ankle is None:
        thigh = max(knee - hip, 0.5 * torso)
        ankle = knee + STRIKE_ANKLE_ESTIMATE_KNEE_RATIO * thigh

    above_shoulder_y = shoulder - STRIKE_ABOVE_SHOULDER_MARGIN_TORSO * torso
    shoulder_lower_y = shoulder + STRIKE_SHOULDER_LOWER_TORSO * torso
    knee_upper_y = min(knee - STRIKE_KNEE_BAND_TORSO * torso, (hip + knee) / 2.0)
    ankle_upper_y = ankle - STRIKE_ANKLE_MARGIN_TORSO * torso

    if ball_y < above_shoulder_y:
        return 1
    if ball_y <= shoulder_lower_y:
        return 2
    if ball_y < knee_upper_y:
        return 3
    if ball_y < ankle_upper_y:
        return 4
    return 5


def resolve_wing(
    contact_side_relative_to_torso: str | None,
    handedness: Handedness | None,
) -> Wing | None:
    """Resolve forehand/backhand using tracked player's handedness.

    - Right-handed: ``right`` -> ``FH``, ``left`` -> ``BH``.
    - Left-handed: ``left`` -> ``FH``, ``right`` -> ``BH``.
    - Ambiguous / missing / unknown side or handedness -> ``None``.
    """
    if contact_side_relative_to_torso is None or handedness is None:
        return None
    fh_side = _HANDEDNESS_FH_SIDE.get(handedness)
    if fh_side is None:
        return None
    side = contact_side_relative_to_torso.strip().lower()
    if side not in ("left", "right"):
        return None
    return "FH" if side == fh_side else "BH"


# ---------------------------------------------------------------------------
# Explicit legacy Courtside <-> TennisError conversion helpers
# ---------------------------------------------------------------------------


def map_legacy_court_zone(
    zone: int | str | None,
    *,
    dist_from_net_m: float | None = None,
    depth_behind_baseline_m: float | None = None,
    strict_ambiguous: bool = False,
) -> CourtZone | None:
    """Map legacy ``court.py`` zone number/label to TennisError ``1..5``.

    If exact meter coordinates are supplied, delegates to
    ``tenniserror_court_zone``. When ``strict_ambiguous=True``, legacy zone ``5``
    (``"back"`` / ``"behind_baseline"``, which spans TennisError 4 & 5) returns
    ``None`` instead of collapsing to ``4``.
    """
    if dist_from_net_m is not None:
        return tenniserror_court_zone(
            dist_from_net_m,
            0.0 if depth_behind_baseline_m is None else depth_behind_baseline_m,
        )
    if zone is None:
        return None
    if isinstance(zone, int) and not isinstance(zone, bool):
        if strict_ambiguous and zone == 5:
            return None
        return LEGACY_COURT_ZONE_TO_TENNISERROR.get(zone)
    label = str(zone).strip().lower()
    if strict_ambiguous and label in ("back", "behind_baseline"):
        return None
    return LEGACY_COURT_ZONE_LABEL_TO_TENNISERROR.get(label)


def map_legacy_runway(legacy_runway: str | None) -> tuple[Runway, RunwaySide] | None:
    """Map legacy ``court.py`` runway/lane label to ``(Runway, RunwaySide)``."""
    if legacy_runway is None:
        return None
    cleaned = str(legacy_runway).strip()
    if cleaned in LEGACY_RUNWAY_TO_TENNISERROR:
        return LEGACY_RUNWAY_TO_TENNISERROR[cleaned]
    return LEGACY_RUNWAY_TO_TENNISERROR.get(cleaned.lower())


def map_legacy_strike_zone(
    legacy_zone: str | None,
    *,
    method: str | None = None,
) -> StrikeZone | None:
    """Map legacy ``ball.py`` 6-zone label to TennisError ``1..5``.

    Refuses ``method="wrist_proxy"`` and returns ``None``.
    """
    if method == "wrist_proxy":
        return None
    if legacy_zone is None:
        return None
    key = str(legacy_zone).strip().lower().replace(" ", "_").replace("-", "_")
    return LEGACY_BALL_ZONE_TO_TENNISERROR.get(key)


def map_legacy_outcome(outcome: str | None) -> ErrorResult | None:
    """Map legacy ``schema.py`` ``Outcome`` string to ``ErrorResult`` or ``None``."""
    if outcome is None:
        return None
    return LEGACY_OUTCOME_TO_RESULT.get(str(outcome).strip().lower())


def map_legacy_received(received: str | None) -> BallReceived | None:
    """Map legacy ``schema.py`` ``Received`` string to ``BallReceived`` or ``None``."""
    if received is None:
        return None
    return LEGACY_RECEIVED_TO_TENNISERROR.get(str(received).strip().lower())


def parse_court_zone_alias(raw: int | str | None) -> CourtZone | None:
    """Parse a TennisError 1-5 zone value or common chart alias."""
    if raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw if raw in (1, 2, 3, 4, 5) else None  # type: ignore[return-value]
    s = str(raw).strip().lower()
    if s in ("1", "2", "3", "4", "5"):
        return int(s)  # type: ignore[return-value]
    return LEGACY_COURT_ZONE_LABEL_TO_TENNISERROR.get(s)


def parse_strike_zone_alias(
    raw: int | str | None,
    *,
    method: str | None = None,
) -> StrikeZone | None:
    """Parse a TennisError 1-5 strike zone or legacy 6-zone alias."""
    if method == "wrist_proxy" or raw is None:
        return None
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw if raw in (1, 2, 3, 4, 5) else None  # type: ignore[return-value]
    s = str(raw).strip().lower()
    if s in ("1", "2", "3", "4", "5"):
        return int(s)  # type: ignore[return-value]
    return map_legacy_strike_zone(s, method=method)


def parse_runway_alias(raw: str | None) -> tuple[Runway, RunwaySide] | None:
    """Parse TennisError A/B/C or legacy C-L/B-L/A/B-R/C-R runway alias."""
    if raw is None:
        return None
    s = str(raw).strip()
    upper = s.upper()
    if upper in ("A", "B", "C"):
        side: RunwaySide = "center"
        return upper, side  # type: ignore[return-value]
    return map_legacy_runway(s)


__all__ = [
    "ALLEY_M",
    "COURT_L_M",
    "COURT_W_M",
    "HALF_COURT_L_M",
    "LEGACY_BALL_ZONE_TO_TENNISERROR",
    "LEGACY_COURT_ZONE_LABEL_TO_TENNISERROR",
    "LEGACY_COURT_ZONE_TO_TENNISERROR",
    "LEGACY_OUTCOME_TO_RESULT",
    "LEGACY_RECEIVED_TO_TENNISERROR",
    "LEGACY_RUNWAY_TO_TENNISERROR",
    "RUNWAY_A_HALF_WIDTH_M",
    "RUNWAY_B_HALF_WIDTH_M",
    "RUNWAY_DISP_B_MAX_M",
    "SINGLES_CENTER_X_M",
    "SINGLES_W_M",
    "STRIKE_ABOVE_SHOULDER_MARGIN_TORSO",
    "STRIKE_ANKLE_ESTIMATE_KNEE_RATIO",
    "STRIKE_ANKLE_MARGIN_TORSO",
    "STRIKE_KNEE_BAND_TORSO",
    "STRIKE_SHOULDER_LOWER_TORSO",
    "TENNISERROR_COURT_ZONE_NAMES",
    "TENNISERROR_RUNWAY_NAMES",
    "TENNISERROR_STRIKE_ZONE_NAMES",
    "ZONE_1_NET_MAX_M",
    "ZONE_2_MID_MAX_M",
    "ZONE_3_BEHIND_BASELINE_M",
    "ZONE_3_INSIDE_BASELINE_M",
    "ZONE_4_BEHIND_BASELINE_MAX_M",
    "map_legacy_court_zone",
    "map_legacy_outcome",
    "map_legacy_received",
    "map_legacy_runway",
    "map_legacy_strike_zone",
    "parse_court_zone_alias",
    "parse_runway_alias",
    "parse_strike_zone_alias",
    "resolve_wing",
    "tenniserror_court_zone",
    "tenniserror_runway",
    "tenniserror_strike_zone",
]

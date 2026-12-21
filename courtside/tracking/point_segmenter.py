"""Live play vs. downtime, serve detection, and 1st-fault / double-fault FSM.

Enforces TennisError Preface p.4 strictly:
- 1st-serve fault emits ``TennisErrorServeRow(serve_number=1, missed=True,
  double_fault=False)`` and transitions to ``SECOND_SERVE`` — NEVER counted
  as a double fault or a 7-tap error!
- 2nd-serve fault emits ``TennisErrorServeRow(serve_number=2, missed=True,
  double_fault=True, first_serve_fault_ref=...)`` and ends the point.
- First stroke immediately after an ``in`` serve is tagged
  ``return_of_serve=True``; subsequent rally strokes get ``False``.
- When serve landing or point end is ambiguous/occluded, emits
  ``uncertain=True`` (``value=None``) rather than fabricating a fault.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from ..tenniserror_schema import (
    MeasuredValue,
    ServeDirection,
    ServeSide,
    TennisErrorServeRow,
    make_measured,
)
from .court_geom import CENTER_X_M, COURT_L, NET_Y_M

PointState = Literal["POINT_IDLE", "FIRST_SERVE", "SECOND_SERVE", "RALLY", "POINT_OVER"]
PlayPhase = Literal["live", "downtime", "uncertain"]


@dataclass(frozen=True)
class PointEventInput:
    """Normalized event consumed by the serve / point state machine."""

    kind: Literal["serve", "stroke", "point_end", "downtime"]
    t_s: float
    player_id: str
    serve_court: ServeSide | None = None
    serve_missed: bool | None = None  # None = ambiguous / occluded!
    serve_confidence: float = 0.8
    intended_direction: ServeDirection | None = None
    direction_confidence: float = 0.7
    reason: str | None = None
    evidence_frame_idx: int | None = None


@dataclass
class StrokeTag:
    """Return-of-serve classification emitted for each non-serve stroke."""

    t_s: float
    point_index: int
    player_id: str
    return_of_serve: MeasuredValue[bool]
    state_at_stroke: PointState


@dataclass
class PointSegmentResult:
    """Structured output of running the point & serve state machine."""

    serves: list[TennisErrorServeRow] = field(default_factory=list)
    stroke_tags: list[StrokeTag] = field(default_factory=list)
    points_completed: int = 0
    double_faults: int = 0
    first_serve_faults: int = 0
    ambiguous_events: int = 0


def classify_live_play_frames(
    player_positions_m: Sequence[Sequence[tuple[float, float]]],
    ball_observations: Sequence[Any] | None = None,
    *,
    motion_scores: Sequence[float] | None = None,
    min_active_motion: float = 0.15,
    baseline_tolerance_m: float = 3.5,
) -> list[PlayPhase]:
    """Classify each frame as ``live``, ``downtime``, or ``uncertain``.

    Uses both players' court bounds + ball activity + optional motion curve.
    """
    n = len(player_positions_m)
    if n == 0:
        return []

    obs_by_idx: dict[int, Any] = {}
    if ball_observations:
        for b in ball_observations:
            fidx = getattr(b, "frame_idx", None)
            if fidx is not None:
                obs_by_idx[int(fidx)] = b

    out: list[PlayPhase] = []
    for i in range(n):
        pts = player_positions_m[i]
        if len(pts) < 2:
            # Cannot tell whether both players are on court without detections
            ms = motion_scores[i] if (motion_scores and i < len(motion_scores)) else None
            if ms is not None and ms < min_active_motion * 0.5:
                out.append("downtime")
            else:
                out.append("uncertain")
            continue

        # Check whether players occupy active court zones (near & far halves)
        in_court = [
            (-1.5 <= x <= 12.5) and (-baseline_tolerance_m <= y <= COURT_L + baseline_tolerance_m)
            for x, y in pts
        ]
        ys = [y for _x, y in pts]
        opposing_halves = any(y < NET_Y_M for y in ys) and any(y > NET_Y_M for y in ys)

        ball_obs = obs_by_idx.get(i)
        ball_live = ball_obs is not None and getattr(ball_obs, "state", None) == "observed"
        ms = motion_scores[i] if (motion_scores and i < len(motion_scores)) else None
        motion_low = ms is not None and ms < min_active_motion

        if all(in_court) and opposing_halves and (ball_live or not motion_low):
            out.append("live")
        elif not all(in_court) or not opposing_halves:
            out.append("downtime")
        elif motion_low and not ball_live:
            out.append("downtime")
        else:
            out.append("uncertain")

    return out


def infer_serve_side(server_x_m: float, server_y_m: float) -> ServeSide:
    """Infer ``deuce`` or ``ad`` side from server court coordinates."""
    near = server_y_m > NET_Y_M
    if near:
        # Near server facing far end: deuce is right side (x >= center)
        return "deuce" if server_x_m >= CENTER_X_M else "ad"
    # Far server facing near end: deuce is far player's right (camera left, x <= center)
    return "deuce" if server_x_m <= CENTER_X_M else "ad"


def detect_serve_direction(
    bounce_x_m: float | None,
    serve_court: ServeSide | None,
    server_half: Literal["near", "far"],
    receiver_x_m: float | None = None,
) -> ServeDirection | None:
    """Classify serve direction as ``T``, ``body``, or ``wide`` when unambiguous."""
    if bounce_x_m is None or serve_court is None:
        return None
    if receiver_x_m is not None and abs(bounce_x_m - receiver_x_m) <= 0.45:
        return "body"
    dist_center = abs(bounce_x_m - CENTER_X_M)
    if dist_center <= 0.9:
        return "T"
    if dist_center >= 2.8:
        return "wide"
    return "body"


def is_overhead_serve_pose(
    server_y_m: float,
    ball_y_px: float | None,
    shoulder_y_px: float | None,
    *,
    near_baseline_margin_m: float = 2.8,
) -> bool:
    """Heuristic serve contact cue: behind baseline + overhead contact."""
    behind_near = server_y_m >= (COURT_L - near_baseline_margin_m)
    behind_far = server_y_m <= near_baseline_margin_m
    if not (behind_near or behind_far):
        return False
    if ball_y_px is None or shoulder_y_px is None:
        return False
    # Image y grows downward: overhead means ball strictly above shoulder
    return ball_y_px < shoulder_y_px


class PointStateMachine:
    """Explicit state machine separating 1st-serve faults from double faults."""

    def __init__(self, *, source: str = "gpu_cv") -> None:
        self.source = source
        self.state: PointState = "POINT_IDLE"
        self.point_index: int = 1
        self._first_serve_fault_id: str | None = None
        self._awaiting_return: bool = False
        self._serve_seq: int = 0
        self.result = PointSegmentResult()

    def _next_serve_id(self, serve_number: int) -> str:
        self._serve_seq += 1
        return f"p{self.point_index:03d}_s{serve_number}_{self._serve_seq:04d}"

    def _advance_point(self) -> None:
        self.result.points_completed += 1
        self.point_index += 1
        self._first_serve_fault_id = None
        self._awaiting_return = False
        self.state = "POINT_IDLE"

    def process(self, event: PointEventInput) -> None:
        if event.kind == "downtime":
            if self.state == "RALLY":
                # Downtime ends an open rally
                self._advance_point()
            elif self.state in ("FIRST_SERVE", "POINT_OVER"):
                self.state = "POINT_IDLE"
                self._first_serve_fault_id = None
                self._awaiting_return = False
            return

        if event.kind == "point_end":
            self._advance_point()
            return

        if event.kind == "serve":
            if self.state == "SECOND_SERVE":
                serve_num: Literal[1, 2] = 2
            else:
                if self.state == "RALLY":
                    # Implicit previous point finished before new serve
                    self._advance_point()
                serve_num = 1
                self.state = "FIRST_SERVE"
                self._first_serve_fault_id = None
                self._awaiting_return = False

            serve_id = self._next_serve_id(serve_num)
            court_mv: MeasuredValue[ServeSide] = make_measured(
                event.serve_court,
                source=self.source,  # type: ignore[arg-type]
                confidence=event.serve_confidence if event.serve_court is not None else 0.0,
                min_confidence=0.5,
                reason=event.reason or ("serve_side_missing" if event.serve_court is None else None),
                evidence_frame_idx=event.evidence_frame_idx,
            )
            missed_mv: MeasuredValue[bool] = make_measured(
                event.serve_missed,
                source=self.source,  # type: ignore[arg-type]
                confidence=event.serve_confidence if event.serve_missed is not None else 0.0,
                min_confidence=0.5,
                reason=event.reason or ("serve_landing_ambiguous" if event.serve_missed is None else None),
                evidence_frame_idx=event.evidence_frame_idx,
            )
            dir_mv: MeasuredValue[ServeDirection] | None = None
            if event.intended_direction is not None:
                dir_mv = make_measured(
                    event.intended_direction,
                    source=self.source,  # type: ignore[arg-type]
                    confidence=event.direction_confidence,
                    min_confidence=0.5,
                    evidence_frame_idx=event.evidence_frame_idx,
                )

            if missed_mv.value is None:
                # Honest abstention: NEVER fabricate fault or double fault!
                self.result.ambiguous_events += 1
                row = TennisErrorServeRow(
                    serve_id=serve_id,
                    point_index=self.point_index,
                    player_id=event.player_id,
                    t_s=event.t_s,
                    serve_number=serve_num,
                    court=court_mv,
                    missed=missed_mv,
                    intended_direction=dir_mv,
                    double_fault=False,
                    first_serve_fault_ref=self._first_serve_fault_id if serve_num == 2 else None,
                    source=self.source,  # type: ignore[arg-type]
                )
                self.result.serves.append(row)
                self._awaiting_return = False
                return

            if serve_num == 1 and missed_mv.value is True:
                # 1st serve fault: NEVER double fault, transition to SECOND_SERVE
                row = TennisErrorServeRow(
                    serve_id=serve_id,
                    point_index=self.point_index,
                    player_id=event.player_id,
                    t_s=event.t_s,
                    serve_number=1,
                    court=court_mv,
                    missed=missed_mv,
                    intended_direction=dir_mv,
                    double_fault=False,
                    first_serve_fault_ref=None,
                    source=self.source,  # type: ignore[arg-type]
                )
                self.result.serves.append(row)
                self.result.first_serve_faults += 1
                self._first_serve_fault_id = serve_id
                self._awaiting_return = False
                self.state = "SECOND_SERVE"
                return

            if serve_num == 2 and missed_mv.value is True:
                # Double fault: links back to 1st serve fault and ENDS point
                row = TennisErrorServeRow(
                    serve_id=serve_id,
                    point_index=self.point_index,
                    player_id=event.player_id,
                    t_s=event.t_s,
                    serve_number=2,
                    court=court_mv,
                    missed=missed_mv,
                    intended_direction=dir_mv,
                    double_fault=True,
                    first_serve_fault_ref=self._first_serve_fault_id,
                    source=self.source,  # type: ignore[arg-type]
                )
                self.result.serves.append(row)
                self.result.double_faults += 1
                self.state = "POINT_OVER"
                self._advance_point()
                return

            # Serve is IN -> transition to RALLY, next stroke is return of serve
            row = TennisErrorServeRow(
                serve_id=serve_id,
                point_index=self.point_index,
                player_id=event.player_id,
                t_s=event.t_s,
                serve_number=serve_num,
                court=court_mv,
                missed=missed_mv,
                intended_direction=dir_mv,
                double_fault=False,
                first_serve_fault_ref=self._first_serve_fault_id if serve_num == 2 else None,
                source=self.source,  # type: ignore[arg-type]
            )
            self.result.serves.append(row)
            self._awaiting_return = True
            self.state = "RALLY"
            return

        if event.kind == "stroke":
            if self.state == "RALLY":
                is_ros = self._awaiting_return
                self._awaiting_return = False
                mv = make_measured(
                    is_ros,
                    source=self.source,  # type: ignore[arg-type]
                    confidence=0.88 if is_ros else 0.85,
                    min_confidence=0.5,
                    reason="first_stroke_after_in_serve" if is_ros else "rally_stroke",
                    evidence_frame_idx=event.evidence_frame_idx,
                )
            else:
                # Start of point unknown -> abstain honestly
                self.result.ambiguous_events += 1
                mv = MeasuredValue(
                    value=None,
                    uncertain=True,
                    confidence=0.0,
                    source=self.source,  # type: ignore[arg-type]
                    reason="point_start_unknown",
                    evidence_frame_idx=event.evidence_frame_idx,
                )
            self.result.stroke_tags.append(
                StrokeTag(
                    t_s=event.t_s,
                    point_index=self.point_index,
                    player_id=event.player_id,
                    return_of_serve=mv,
                    state_at_stroke=self.state,
                )
            )


def segment_points(
    events: Sequence[PointEventInput],
    *,
    source: str = "gpu_cv",
) -> PointSegmentResult:
    """Run the point & serve state machine over chronologically ordered events."""
    fsm = PointStateMachine(source=source)
    for ev in sorted(events, key=lambda e: e.t_s):
        fsm.process(ev)
    return fsm.result

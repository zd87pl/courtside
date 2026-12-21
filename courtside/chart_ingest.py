"""External charted-error manifest ingestion & integrity validation.

Loads TennisError ``tenniserror.v1`` JSON manifests and CSV spreadsheet exports
without re-charting, deduplicating, merging, or dropping rows. Pure Python +
Pydantic (no heavy CV imports).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .tenniserror_map import (
    map_legacy_outcome,
    map_legacy_received,
    parse_court_zone_alias,
    parse_runway_alias,
    parse_strike_zone_alias,
)
from .tenniserror_schema import (
    ChartedErrorInput,
    ChartedMatchManifest,
    MeasurementSource,
    RunwaySide,
    TennisError7Tap,
    TrackedPlayerProfile,
    Wing,
    make_measured,
)

_BLANK_TOKENS = {"", "none", "null", "n/a", "na", "uncertain", "unknown", "?", "-"}


def _is_blank(raw: str | None) -> bool:
    return raw is None or raw.strip().lower() in _BLANK_TOKENS


def _parse_float(raw: str | None) -> tuple[float | None, bool]:
    """Return ``(value, parse_error)`` for an optional numeric CSV cell."""
    if _is_blank(raw):
        return None, False
    assert raw is not None
    try:
        return float(raw.strip()), False
    except ValueError:
        return None, True


def _parse_int(raw: str | None) -> int | None:
    if _is_blank(raw):
        return None
    assert raw is not None
    try:
        return int(raw.strip())
    except ValueError:
        try:
            f = float(raw.strip())
            return int(f) if f.is_integer() else None
        except ValueError:
            return None


def _parse_bool(raw: str | None) -> bool | None:
    if _is_blank(raw):
        return None
    assert raw is not None
    tok = raw.strip().lower()
    if tok in ("true", "yes", "y", "1"):
        return True
    if tok in ("false", "no", "n", "0"):
        return False
    return None


def _parse_wing(raw: str | None) -> Wing | None:
    if _is_blank(raw):
        return None
    assert raw is not None
    tok = raw.strip().lower()
    if tok in ("fh", "forehand"):
        return "FH"
    if tok in ("bh", "backhand"):
        return "BH"
    return None


def _parse_runway_side(raw: str | None) -> RunwaySide | None:
    if _is_blank(raw):
        return None
    assert raw is not None
    tok = raw.strip().lower()
    if tok in ("left", "l"):
        return "left"
    if tok in ("center", "centre", "c"):
        return "center"
    if tok in ("right", "r"):
        return "right"
    return None


def _row_get(row: dict[str, str | None], *names: str) -> str | None:
    for name in names:
        if name in row:
            return row[name]
    return None


def _normalize_row(raw_row: dict[Any, Any]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for k, v in raw_row.items():
        if k is None:
            continue
        key = str(k).strip().lower().replace(" ", "_").replace("-", "_")
        out[key] = None if v is None else str(v)
    return out


def validate_manifest_integrity(
    manifest: ChartedMatchManifest,
    *,
    video_duration_s: float | None = None,
) -> list[str]:
    """Validate manifest integrity WITHOUT dropping, merging, or mutating rows.

    Returns a list of human-readable integrity errors (empty list == valid).
    Checks:
    - ``len(manifest.errors) == manifest.expected_error_count``
    - non-empty and unique ``error_id`` values (preserving order)
    - missing or negative ``t_contact_s`` (and out-of-range vs ``video_duration_s``)
    - invalid ``t_result_s`` / ``rally_start_s`` / ``rally_end_s`` ordering
    - duplicate ``serve_id`` values or invalid/negative serve timestamps
    """
    issues: list[str] = []

    if len(manifest.errors) != manifest.expected_error_count:
        issues.append(
            f"error_count_mismatch: expected {manifest.expected_error_count}, "
            f"got {len(manifest.errors)}"
        )

    seen_ids: dict[str, int] = {}
    for idx, err in enumerate(manifest.errors):
        eid = (err.error_id or "").strip()
        if not eid:
            issues.append(f"error[{idx}]: empty error_id")
        elif eid in seen_ids:
            issues.append(
                f"duplicate_error_id: '{eid}' at indices {seen_ids[eid]} and {idx}"
            )
        else:
            seen_ids[eid] = idx

        label = eid or f"index={idx}"
        if err.t_contact_s is None:
            issues.append(f"timestamp_missing: error '{label}' has no t_contact_s")
        elif err.t_contact_s < 0:
            issues.append(
                f"timestamp_negative: error '{label}' has t_contact_s={err.t_contact_s}"
            )
        elif video_duration_s is not None and err.t_contact_s > video_duration_s:
            issues.append(
                f"timestamp_out_of_range: error '{label}' has "
                f"t_contact_s={err.t_contact_s} > duration={video_duration_s}"
            )

        if err.t_result_s is not None:
            if err.t_result_s < 0:
                issues.append(
                    f"timestamp_negative: error '{label}' has t_result_s={err.t_result_s}"
                )
            elif err.t_contact_s is not None and err.t_result_s < err.t_contact_s:
                issues.append(
                    f"invalid_result_time: error '{label}' has "
                    f"t_result_s={err.t_result_s} < t_contact_s={err.t_contact_s}"
                )
            elif video_duration_s is not None and err.t_result_s > video_duration_s:
                issues.append(
                    f"timestamp_out_of_range: error '{label}' has "
                    f"t_result_s={err.t_result_s} > duration={video_duration_s}"
                )

        if (
            err.rally_start_s is not None
            and err.rally_end_s is not None
            and err.rally_start_s > err.rally_end_s
        ):
            issues.append(
                f"invalid_rally_window: error '{label}' has "
                f"rally_start_s={err.rally_start_s} > rally_end_s={err.rally_end_s}"
            )

    seen_serve_ids: dict[str, int] = {}
    for idx, srv in enumerate(manifest.serves):
        sid = (srv.serve_id or "").strip()
        if not sid:
            issues.append(f"serve[{idx}]: empty serve_id")
        elif sid in seen_serve_ids:
            issues.append(
                f"duplicate_serve_id: '{sid}' at indices {seen_serve_ids[sid]} and {idx}"
            )
        else:
            seen_serve_ids[sid] = idx

        slabel = sid or f"index={idx}"
        if srv.t_s < 0:
            issues.append(f"timestamp_negative: serve '{slabel}' has t_s={srv.t_s}")
        elif video_duration_s is not None and srv.t_s > video_duration_s:
            issues.append(
                f"timestamp_out_of_range: serve '{slabel}' has "
                f"t_s={srv.t_s} > duration={video_duration_s}"
            )

    return issues


def load_manifest_json(
    path: str | Path,
    *,
    strict: bool = False,
) -> ChartedMatchManifest:
    """Load and validate a ``tenniserror.v1`` JSON manifest."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    manifest = ChartedMatchManifest.model_validate(data)
    if strict:
        issues = validate_manifest_integrity(manifest)
        if issues:
            raise ValueError(
                f"Manifest integrity check failed for {p}: " + "; ".join(issues)
            )
    return manifest


def load_manifest_csv(
    path: str | Path,
    *,
    match_id: str,
    video_filename: str,
    tracked_player: TrackedPlayerProfile,
    expected_error_count: int | None = None,
    source: MeasurementSource = "manual_chart",
    metadata: dict[str, Any] | None = None,
    strict: bool = False,
) -> ChartedMatchManifest:
    """Load a CSV spreadsheet export of charted errors into a ``ChartedMatchManifest``.

    Every row is preserved 1:1 in exact input order — rows are NEVER dropped,
    merged, or deduplicated. Blank/uncertain cells become ``value=None`` with
    ``uncertain=True``.
    """
    p = Path(path)
    errors: list[ChartedErrorInput] = []
    parse_warnings: list[str] = []

    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row_idx, raw_row in enumerate(reader, start=1):
            row = _normalize_row(raw_row)

            raw_eid = _row_get(row, "error_id", "id", "row_id")
            error_id = f"row_{row_idx}" if _is_blank(raw_eid) else raw_eid.strip()  # type: ignore[union-attr]

            raw_pid = _row_get(row, "player_id", "player")
            player_id = (
                tracked_player.player_id
                if _is_blank(raw_pid)
                else raw_pid.strip()  # type: ignore[union-attr]
            )

            t_contact_s, t_err = _parse_float(
                _row_get(row, "t_contact_s", "contact_s", "timestamp_s", "time_s", "t_s")
            )
            if t_err:
                parse_warnings.append(
                    f"row {row_idx} ({error_id}): invalid t_contact_s"
                )
            t_result_s, tr_err = _parse_float(
                _row_get(row, "t_result_s", "result_s", "bounce_s")
            )
            if tr_err:
                parse_warnings.append(
                    f"row {row_idx} ({error_id}): invalid t_result_s"
                )
            rally_start_s, _ = _parse_float(_row_get(row, "rally_start_s"))
            rally_end_s, _ = _parse_float(_row_get(row, "rally_end_s"))

            raw_received = _row_get(row, "ball_received", "received")
            ball_received_val = (
                None if _is_blank(raw_received) else map_legacy_received(raw_received)
            )
            ball_received_reason = (
                "blank_in_csv"
                if _is_blank(raw_received)
                else ("unrecognized_value" if ball_received_val is None else None)
            )

            raw_zone = _row_get(row, "court_zone", "zone")
            court_zone_val = (
                None if _is_blank(raw_zone) else parse_court_zone_alias(raw_zone)
            )
            court_zone_reason = (
                "blank_in_csv"
                if _is_blank(raw_zone)
                else ("unrecognized_value" if court_zone_val is None else None)
            )

            raw_runway = _row_get(row, "runway", "lane")
            parsed_runway = (
                None if _is_blank(raw_runway) else parse_runway_alias(raw_runway)
            )
            runway_val = parsed_runway[0] if parsed_runway is not None else None
            inferred_side = parsed_runway[1] if parsed_runway is not None else None
            runway_reason = (
                "blank_in_csv"
                if _is_blank(raw_runway)
                else ("unrecognized_value" if runway_val is None else None)
            )

            raw_side = _row_get(row, "runway_side")
            side_val = _parse_runway_side(raw_side) if not _is_blank(raw_side) else inferred_side
            runway_side = (
                make_measured(
                    side_val,
                    source=source,
                    reason="blank_in_csv" if side_val is None else None,
                )
                if (raw_side is not None or (parsed_runway is not None and raw_runway.strip().upper() not in ("B", "C")))  # type: ignore[union-attr]
                else None
            )

            raw_wing = _row_get(row, "wing", "stroke_wing", "side")
            wing_val = _parse_wing(raw_wing)
            wing_reason = (
                "blank_in_csv"
                if _is_blank(raw_wing)
                else ("unrecognized_value" if wing_val is None else None)
            )

            raw_strike = _row_get(row, "strike_zone", "contact_zone", "height_zone")
            strike_val = (
                None if _is_blank(raw_strike) else parse_strike_zone_alias(raw_strike)
            )
            strike_reason = (
                "blank_in_csv"
                if _is_blank(raw_strike)
                else ("unrecognized_value" if strike_val is None else None)
            )

            raw_ros = _row_get(row, "return_of_serve", "is_return", "return")
            ros_val = _parse_bool(raw_ros)
            ros_reason = (
                "blank_in_csv"
                if _is_blank(raw_ros)
                else ("unrecognized_value" if ros_val is None else None)
            )

            raw_result = _row_get(row, "result", "outcome", "error_result")
            result_val = (
                None if _is_blank(raw_result) else map_legacy_outcome(raw_result)
            )
            result_reason = (
                "blank_in_csv"
                if _is_blank(raw_result)
                else ("unrecognized_value" if result_val is None else None)
            )

            taps = TennisError7Tap(
                ball_received=make_measured(
                    ball_received_val, source=source, reason=ball_received_reason
                ),
                court_zone=make_measured(
                    court_zone_val, source=source, reason=court_zone_reason
                ),
                runway=make_measured(
                    runway_val, source=source, reason=runway_reason
                ),
                runway_side=runway_side,
                wing=make_measured(wing_val, source=source, reason=wing_reason),
                strike_zone=make_measured(
                    strike_val, source=source, reason=strike_reason
                ),
                return_of_serve=make_measured(
                    ros_val, source=source, reason=ros_reason
                ),
                result=make_measured(
                    result_val, source=source, reason=result_reason
                ),
            )

            raw_ref = _row_get(row, "source_row_ref", "row_ref")
            source_row_ref = f"csv_row_{row_idx}" if _is_blank(raw_ref) else raw_ref.strip()  # type: ignore[union-attr]

            errors.append(
                ChartedErrorInput(
                    error_id=error_id,
                    point_index=_parse_int(_row_get(row, "point_index", "point")),
                    rally_index=_parse_int(_row_get(row, "rally_index", "rally")),
                    player_id=player_id,
                    t_contact_s=t_contact_s,
                    rally_start_s=rally_start_s,
                    rally_end_s=rally_end_s,
                    t_result_s=t_result_s,
                    taps=taps,
                    source_row_ref=source_row_ref,
                )
            )

    meta: dict[str, Any] = dict(metadata) if metadata else {}
    if parse_warnings:
        meta["parse_warnings"] = parse_warnings

    manifest = ChartedMatchManifest(
        match_id=match_id,
        video_filename=video_filename,
        tracked_player=tracked_player,
        expected_error_count=(
            len(errors) if expected_error_count is None else expected_error_count
        ),
        errors=errors,
        metadata=meta,
    )
    if strict:
        issues = validate_manifest_integrity(manifest)
        if issues:
            raise ValueError(
                f"Manifest integrity check failed for {p}: " + "; ".join(issues)
            )
    return manifest


def load_manifest(
    path: str | Path,
    *,
    match_id: str | None = None,
    video_filename: str | None = None,
    tracked_player: TrackedPlayerProfile | None = None,
    expected_error_count: int | None = None,
    source: MeasurementSource = "manual_chart",
    metadata: dict[str, Any] | None = None,
    strict: bool = False,
) -> ChartedMatchManifest:
    """Load a TennisError manifest, dispatching by file suffix (``.json`` / ``.csv``)."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".json":
        return load_manifest_json(p, strict=strict)
    if suffix == ".csv":
        if match_id is None or video_filename is None or tracked_player is None:
            raise ValueError(
                "load_manifest(.csv) requires match_id, video_filename, and tracked_player"
            )
        return load_manifest_csv(
            p,
            match_id=match_id,
            video_filename=video_filename,
            tracked_player=tracked_player,
            expected_error_count=expected_error_count,
            source=source,
            metadata=metadata,
            strict=strict,
        )
    raise ValueError(f"Unsupported manifest file suffix: {p.suffix!r} (expected .json or .csv)")


__all__ = [
    "load_manifest",
    "load_manifest_csv",
    "load_manifest_json",
    "validate_manifest_integrity",
]

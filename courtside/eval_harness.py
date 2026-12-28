"""Section 6 automated acceptance harness & interactive QA checklist generator.

Compares Job 1 outputs (``error_clips_qa.json``, ``error_clips/{id}.mp4``,
``error_clips/{id}.jpg``) and optional Job 2 outputs (``tracking/{id}.json``,
``evidence_clips/{id}.mp4``, predicted 7-tap measurements) against a manual
ground-truth ``ChartedMatchManifest`` (e.g., the 40-error acceptance match).

Usage::

    python -m courtside.eval_harness <gt_manifest.json> <output_dir>
"""

from __future__ import annotations

import argparse
import html
import json
import math
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .chart_ingest import load_manifest_json
from .tenniserror_schema import (
    CLIP_FLAG_REASONS,
    CLIP_POST_RESULT_S,
    ChartedErrorInput,
    ChartedMatchManifest,
    ClipTimingConfig,
)

SEVEN_TAPS: tuple[str, ...] = (
    "ball_received",
    "court_zone",
    "runway",
    "wing",
    "strike_zone",
    "return_of_serve",
    "result",
)

_RELIABILITY_BINS: tuple[tuple[str, float, float], ...] = (
    ("0.00-0.50", 0.0, 0.5),
    ("0.50-0.70", 0.5, 0.7),
    ("0.70-0.85", 0.7, 0.85),
    ("0.85-1.00", 0.85, 1.0001),
)

_VALID_FLAG_REASONS = set(CLIP_FLAG_REASONS)

_VALID_DECISIONS: tuple[str, ...] = ("confirmed_error", "rejected_non_error", "uncertain")
_ERROR_TYPES: tuple[str, ...] = ("wide", "long", "net", "double_fault")
_CONFUSION_GT_TYPES: tuple[str, ...] = ("wide", "long", "net", "double_fault", "non_error")
_CONFUSION_PRED_LABELS: tuple[str, ...] = (
    "wide",
    "long",
    "net",
    "double_fault",
    "rejected_non_error",
    "uncertain",
    "missed",
)
_RESULT_ALIASES: dict[str, str] = {
    "wide": "wide",
    "out_wide": "wide",
    "long": "long",
    "out_long": "long",
    "net": "net",
    "double_fault": "double_fault",
    "df": "double_fault",
}
_GT_LABEL_ALIASES: dict[str, str] = {
    "error": "error",
    "confirmed_error": "error",
    "positive": "error",
    "non_error": "non_error",
    "rejected_non_error": "non_error",
    "in_play": "non_error",
    "negative": "non_error",
    "uncertain": "uncertain",
}


# ---------------------------------------------------------------------------
# Loading helpers (accept flexible Job 1 / Job 2 JSON envelopes)
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_qa_rows(out_dir: Path) -> tuple[list[dict[str, Any]], str | None, dict[str, Any]]:
    """Return ``(rows, source_file, metadata)`` from ``error_clips_qa.json`` or ``session.json``."""
    qa_path = out_dir / "error_clips_qa.json"
    if qa_path.exists():
        data = _load_json(qa_path)
        if isinstance(data, list):
            return [dict(r) for r in data], str(qa_path.name), {}
        if isinstance(data, dict):
            for key in ("entries", "rows", "clips", "errors"):
                val = data.get(key)
                if isinstance(val, list):
                    meta = {k: v for k, v in data.items() if k != key}
                    return [dict(r) for r in val], str(qa_path.name), meta
            # Map of error_id -> record
            if data and all(isinstance(v, dict) for v in data.values()):
                rows = []
                for eid, rec in data.items():
                    row = dict(rec)
                    row.setdefault("error_id", eid)
                    rows.append(row)
                return rows, str(qa_path.name), {}
        return [], str(qa_path.name), {}

    session_path = out_dir / "session.json"
    if session_path.exists():
        data = _load_json(session_path)
        if isinstance(data, dict):
            for key in ("error_clips_qa", "tenniserror_rows", "error_clips"):
                val = data.get(key)
                if isinstance(val, list):
                    return [dict(r) for r in val], f"session.json:{key}", data
    return [], None, {}


def _row_error_id(row: dict[str, Any]) -> str | None:
    for key in ("error_id", "id", "clip_id"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _row_qa_record(row: dict[str, Any]) -> dict[str, Any]:
    qa = row.get("qa") or row.get("clip_qa")
    return qa if isinstance(qa, dict) else {}


def _row_qa_status(row: dict[str, Any]) -> str:
    qa = _row_qa_record(row)
    status = qa.get("status") or row.get("qa_status") or row.get("status") or "pending"
    return str(status).strip().lower()


def _row_qa_reasons(row: dict[str, Any]) -> list[str]:
    qa = _row_qa_record(row)
    reasons = qa.get("reasons")
    if reasons is None:
        reasons = row.get("qa_reasons")
    if reasons is None:
        reasons = row.get("reasons")
    if isinstance(reasons, list):
        return [str(r) for r in reasons if r is not None]
    if isinstance(reasons, str) and reasons.strip():
        return [reasons.strip()]
    return []


def _row_substituted(row: dict[str, Any]) -> bool:
    qa = _row_qa_record(row)
    return bool(qa.get("substituted", row.get("substituted", False)))


def _as_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _as_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _row_meta(row: dict[str, Any]) -> dict[str, Any]:
    m = row.get("metadata") or row.get("probe") or row.get("ffprobe")
    return m if isinstance(m, dict) else {}


def _row_clip_dims(row: dict[str, Any]) -> tuple[int | None, int | None]:
    meta = _row_meta(row)
    w = _as_int(row.get("clip_width") or row.get("width") or meta.get("width"))
    h = _as_int(row.get("clip_height") or row.get("height") or meta.get("height"))
    return w, h


def _row_window(row: dict[str, Any]) -> tuple[float | None, float | None]:
    start_s = _as_float(row.get("start_s"))
    end_s = _as_float(row.get("end_s"))
    if start_s is not None and end_s is None:
        dur = _as_float(row.get("duration_s") or _row_meta(row).get("duration_s"))
        if dur is not None:
            end_s = start_s + dur
    return start_s, end_s


def _load_tracking_files(out_dir: Path) -> dict[str, dict[str, Any]]:
    tracking_dir = out_dir / "tracking"
    if not tracking_dir.is_dir():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(tracking_dir.glob("*.json")):
        try:
            data = _load_json(p)
        except Exception as exc:  # pragma: no cover - defensive
            out[p.stem] = {"_load_error": str(exc)}
            continue
        if isinstance(data, list):
            out[p.stem] = {"observations": data}
        elif isinstance(data, dict):
            out[p.stem] = data
        else:
            out[p.stem] = {"_load_error": f"unexpected JSON root type: {type(data).__name__}"}
    return out


# ---------------------------------------------------------------------------
# Error-detection evaluation (Stage 1 / Stage 2 ErrorDecision metrics)
# ---------------------------------------------------------------------------


def _normalize_decision(val: Any) -> str:
    if val is None:
        return "uncertain"
    s = str(val).strip().lower()
    return s if s in _VALID_DECISIONS else "uncertain"


def _normalize_error_type(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    return _RESULT_ALIASES.get(s)


def _normalize_gt_label(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return "error" if val else "non_error"
    s = str(val).strip().lower()
    return _GT_LABEL_ALIASES.get(s)


def _extract_decision_id(rec: dict[str, Any]) -> str | None:
    for key in ("candidate_id", "error_id", "id"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_decision_ids(rec: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for key in ("error_id", "candidate_id", "id"):
        val = rec.get(key)
        if isinstance(val, str) and val.strip():
            s = val.strip()
            if s not in ids:
                ids.append(s)
    return ids


def _extract_times(rec: dict[str, Any], keys: tuple[str, ...] = ("t_event_s", "t_contact_s", "t_result_s", "t_s")) -> list[float]:
    times: list[float] = []
    for key in keys:
        t = _as_float(rec.get(key))
        if t is not None and t not in times:
            times.append(t)
    return times


def _extract_reason_codes(rec: dict[str, Any]) -> list[str]:
    codes: list[str] = []
    raw = rec.get("reason_codes")
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if item is not None:
                s = str(item).strip()
                if s and s not in codes:
                    codes.append(s)
    elif isinstance(raw, str) and raw.strip():
        codes.append(raw.strip())
    if not codes:
        primary = rec.get("primary_reason")
        if isinstance(primary, str) and primary.strip():
            codes.append(primary.strip())
    return codes


def _normalize_decision_records(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    items: list[Any]
    if isinstance(raw, dict):
        for key in ("decisions", "error_decisions", "entries", "rows"):
            val = raw.get(key)
            if isinstance(val, list):
                items = val
                break
        else:
            if raw and all(isinstance(v, dict) for v in raw.values()):
                items = []
                for key_id, rec in raw.items():
                    copy = dict(rec)
                    copy.setdefault("candidate_id", str(key_id))
                    items.append(copy)
            elif "decision" in raw:
                items = [raw]
            else:
                items = []
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return []

    out: list[dict[str, Any]] = []
    for item in items:
        if hasattr(item, "to_dict") and callable(item.to_dict):
            d = item.to_dict()
            if isinstance(d, dict):
                out.append(dict(d))
        elif isinstance(item, dict):
            out.append(dict(item))
    return out


def _load_decision_records(
    output_dir: str | Path,
    decisions_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """Load ``ErrorDecision`` records from explicit path, ``error_decisions.json``,
    ``tracking/*.json``, or ``session.json``.
    """
    out_dir = Path(output_dir)
    if decisions_path is not None:
        p = Path(decisions_path)
        data = _load_json(p)
        return _normalize_decision_records(data), str(p)

    decisions_file = out_dir / "error_decisions.json"
    if decisions_file.exists():
        data = _load_json(decisions_file)
        return _normalize_decision_records(data), decisions_file.name

    tracking_data = _load_tracking_files(out_dir)
    if tracking_data:
        records: list[dict[str, Any]] = []
        for error_id, payload in sorted(tracking_data.items()):
            if "_load_error" in payload:
                continue
            dec = payload.get("error_decision")
            if not isinstance(dec, dict):
                cand = payload.get("decision")
                if isinstance(cand, dict) and "decision" in cand:
                    dec = cand
            if isinstance(dec, dict):
                rec = dict(dec)
                rec.setdefault("error_id", error_id)
                rec.setdefault("candidate_id", error_id)
                records.append(rec)
        if records:
            return records, "tracking/*.json"

    session_path = out_dir / "session.json"
    if session_path.exists():
        data = _load_json(session_path)
        if isinstance(data, dict):
            if "error_decisions" in data:
                recs = _normalize_decision_records(data.get("error_decisions"))
                if recs:
                    return recs, "session.json:error_decisions"
            errors = data.get("errors")
            if isinstance(errors, list):
                recs = [
                    dict(e)
                    for e in errors
                    if isinstance(e, dict) and e.get("decision") is not None
                ]
                if recs:
                    return recs, "session.json:errors"

    return [], None


def _safe_div(num: float, den: float) -> float | None:
    return (num / den) if den > 0 else None


def _parse_gt_labels(gt_labels: dict[str, Any] | Sequence[Any] | None) -> list[dict[str, Any]]:
    """Normalize explicit ``gt_labels`` dict or list into matchable GT entries."""
    pool: list[dict[str, Any]] = []
    if gt_labels is None:
        return pool
    if isinstance(gt_labels, dict):
        for key, val in gt_labels.items():
            ids = [str(key).strip()] if str(key).strip() else []
            if isinstance(val, dict):
                lbl = _normalize_gt_label(val.get("gt_label", val.get("label")))
                err_type = _normalize_error_type(
                    val.get("gt_error_type", val.get("error_type", val.get("result")))
                )
                for extra_id in _extract_decision_ids(val):
                    if extra_id not in ids:
                        ids.append(extra_id)
                times = _extract_times(val)
            else:
                lbl = _normalize_gt_label(val)
                err_type = None
                times = []
            if lbl is None:
                continue
            if lbl == "non_error" and err_type is None:
                err_type = "non_error"
            pool.append({"ids": ids, "times": times, "gt_label": lbl, "gt_error_type": err_type})
    elif isinstance(gt_labels, Sequence) and not isinstance(gt_labels, (str, bytes)):
        for item in gt_labels:
            if not isinstance(item, dict):
                continue
            lbl = _normalize_gt_label(item.get("gt_label", item.get("label")))
            if lbl is None:
                continue
            err_type = _normalize_error_type(
                item.get("gt_error_type", item.get("error_type", item.get("result")))
            )
            if lbl == "non_error" and err_type is None:
                err_type = "non_error"
            pool.append(
                {
                    "ids": _extract_decision_ids(item),
                    "times": _extract_times(item),
                    "gt_label": lbl,
                    "gt_error_type": err_type,
                }
            )
    return pool


def _min_time_dist(times_a: Sequence[float], times_b: Sequence[float]) -> float | None:
    best: float | None = None
    for ta in times_a:
        for tb in times_b:
            dt = abs(ta - tb)
            if best is None or dt < best:
                best = dt
    return best


def _match_entries_1to1(
    candidate_indices: Sequence[int],
    entries: Sequence[dict[str, Any]],
    pool: Sequence[dict[str, Any]],
    *,
    match_tol_s: float,
    already_used_pool: set[int] | None = None,
) -> dict[int, int]:
    """Greedy 1:1 matching: exact ID matches first, then closest timestamp <= ``match_tol_s``."""
    matched: dict[int, int] = {}
    used_entries: set[int] = set()
    used_pool: set[int] = set(already_used_pool or ())

    # Pass 1: exact ID match
    for ei in candidate_indices:
        e_ids = entries[ei]["ids"]
        if not e_ids:
            continue
        for pi, item in enumerate(pool):
            if pi in used_pool:
                continue
            p_ids = item["ids"]
            if p_ids and any(eid in p_ids for eid in e_ids):
                matched[ei] = pi
                used_entries.add(ei)
                used_pool.add(pi)
                break

    # Pass 2: closest timestamp within match_tol_s
    pairs: list[tuple[float, int, int]] = []
    for ei in candidate_indices:
        if ei in used_entries:
            continue
        e_times = entries[ei]["times"]
        if not e_times:
            continue
        for pi, item in enumerate(pool):
            if pi in used_pool:
                continue
            p_times = item["times"]
            if not p_times:
                continue
            dt = _min_time_dist(e_times, p_times)
            if dt is not None and dt <= match_tol_s:
                pairs.append((dt, ei, pi))

    pairs.sort(key=lambda x: (x[0], x[1], x[2]))
    for _, ei, pi in pairs:
        if ei in used_entries or pi in used_pool:
            continue
        matched[ei] = pi
        used_entries.add(ei)
        used_pool.add(pi)

    return matched


def _empty_confusion_matrix() -> dict[str, dict[str, int]]:
    return {
        gt_t: {pred_t: 0 for pred_t in _CONFUSION_PRED_LABELS}
        for gt_t in _CONFUSION_GT_TYPES
    }


def evaluate_error_detection(
    decisions: Sequence[Any] | dict[str, Any] | None,
    *,
    gt_manifest: ChartedMatchManifest | str | Path | None = None,
    gt_labels: dict[str, Any] | Sequence[Any] | None = None,
    match_tol_s: float = 0.5,
    min_precision: float | None = None,
    min_recall: float | None = None,
    max_fpr: float | None = None,
) -> dict[str, Any]:
    """Evaluate Stage 1/2 error-detection decisions against ground truth.

    Ground-truth priority per decision record:
      1. Explicit ``gt_labels`` dict/list (exact ID, then timestamp within ``match_tol_s``).
      2. Inline ``gt_label`` (and optional ``gt_error_type``) on the decision record.
      3. ``gt_manifest`` (``gt.errors`` matched by ID or ``t_contact_s``/``t_result_s``
         within ``match_tol_s``, plus optional ``gt.metadata["non_error_events"]``).

    When ``gt_manifest`` is provided, unmatched ``gt.errors`` are counted as ``fn``
    (and ``missed`` in ``error_type_confusion``). In ``by_reason_code``, ``error_rate``
    is ``(fp + fn) / (tp + fp + fn + tn)`` (decided classification error rate).
    """
    decision_list = _normalize_decision_records(decisions)
    if not decision_list:
        return {
            "status": "skipped",
            "passed": None,
            "reason": "no_decision_outputs",
            "match_tol_s": match_tol_s,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "uncertain_on_error": 0,
            "uncertain_on_non_error": 0,
            "uncertain_total": 0,
            "unmatched_gt_errors": 0,
            "unmatched_gt_error_ids": [],
            "unlabeled_count": 0,
            "total_candidates": 0,
            "gt_errors": 0,
            "gt_non_errors": 0,
            "decided_count": 0,
            "precision": None,
            "recall": None,
            "recall_over_all_gt": None,
            "f1": None,
            "fpr": None,
            "uncertain_rate": None,
            "uncertain_rate_on_errors": None,
            "uncertain_rate_on_non_errors": None,
            "coverage": None,
            "by_reason_code": {},
            "error_type_confusion": {},
            "thresholds": {},
            "failures": [],
        }

    gt_obj: ChartedMatchManifest | None
    if gt_manifest is None:
        gt_obj = None
    elif isinstance(gt_manifest, ChartedMatchManifest):
        gt_obj = gt_manifest
    else:
        gt_obj = load_manifest_json(gt_manifest, strict=False)

    entries: list[dict[str, Any]] = []
    for rec in decision_list:
        entries.append(
            {
                "rec": rec,
                "ids": _extract_decision_ids(rec),
                "id": _extract_decision_id(rec),
                "times": _extract_times(rec),
                "decision": _normalize_decision(rec.get("decision")),
                "result": _normalize_error_type(rec.get("result")),
                "reason_codes": _extract_reason_codes(rec),
            }
        )

    n = len(entries)
    resolved_gt: list[tuple[str | None, str | None]] = [(None, None)] * n

    # Priority (a): explicit gt_labels
    gt_label_pool = _parse_gt_labels(gt_labels)
    if gt_label_pool:
        matched_a = _match_entries_1to1(range(n), entries, gt_label_pool, match_tol_s=match_tol_s)
        for ei, pi in matched_a.items():
            item = gt_label_pool[pi]
            resolved_gt[ei] = (item["gt_label"], item["gt_error_type"])

    # Priority (b): inline gt_label on decision dict
    for ei, entry in enumerate(entries):
        if resolved_gt[ei][0] is not None:
            continue
        rec = entry["rec"]
        inline_lbl = _normalize_gt_label(rec.get("gt_label"))
        if inline_lbl is not None:
            inline_type = _normalize_error_type(rec.get("gt_error_type"))
            if inline_lbl == "non_error" and inline_type is None:
                inline_type = "non_error"
            resolved_gt[ei] = (inline_lbl, inline_type)

    # Priority (c): gt_manifest
    manifest_errors: list[dict[str, Any]] = []
    manifest_matched_errors: set[int] = set()
    if gt_obj is not None:
        for err in gt_obj.errors:
            times: list[float] = []
            if err.t_contact_s is not None and math.isfinite(err.t_contact_s):
                times.append(float(err.t_contact_s))
            if err.t_result_s is not None and math.isfinite(err.t_result_s):
                t_res = float(err.t_result_s)
                if t_res not in times:
                    times.append(t_res)
            manifest_errors.append(
                {
                    "error_id": err.error_id,
                    "ids": [err.error_id],
                    "times": times,
                    "gt_label": "error",
                    "gt_error_type": _normalize_error_type(err.taps.result.value),
                }
            )

        # Track which manifest errors are already represented by (a)/(b) entries
        # (exact ID always; timestamp only when the entry's resolved GT is "error").
        if manifest_errors:
            pre_exact_indices = [ei for ei in range(n) if resolved_gt[ei][0] is not None]
            for ei in pre_exact_indices:
                e_ids = entries[ei]["ids"]
                if not e_ids:
                    continue
                for pi, item in enumerate(manifest_errors):
                    if pi in manifest_matched_errors:
                        continue
                    if any(eid in item["ids"] for eid in e_ids):
                        manifest_matched_errors.add(pi)
                        if resolved_gt[ei][1] is None and item["gt_error_type"] is not None:
                            resolved_gt[ei] = (resolved_gt[ei][0], item["gt_error_type"])
                        break
            pre_error_indices = [
                ei for ei in range(n) if resolved_gt[ei][0] == "error" and entries[ei]["times"]
            ]
            pre_pairs: list[tuple[float, int, int]] = []
            for ei in pre_error_indices:
                for pi, item in enumerate(manifest_errors):
                    if pi in manifest_matched_errors or not item["times"]:
                        continue
                    dt = _min_time_dist(entries[ei]["times"], item["times"])
                    if dt is not None and dt <= match_tol_s:
                        pre_pairs.append((dt, ei, pi))
            pre_pairs.sort(key=lambda x: (x[0], x[1], x[2]))
            used_pre_e: set[int] = set()
            for _, ei, pi in pre_pairs:
                if ei in used_pre_e or pi in manifest_matched_errors:
                    continue
                manifest_matched_errors.add(pi)
                used_pre_e.add(ei)
                if resolved_gt[ei][1] is None and manifest_errors[pi]["gt_error_type"] is not None:
                    resolved_gt[ei] = ("error", manifest_errors[pi]["gt_error_type"])

            unresolved_indices = [ei for ei in range(n) if resolved_gt[ei][0] is None]
            matched_c = _match_entries_1to1(
                unresolved_indices,
                entries,
                manifest_errors,
                match_tol_s=match_tol_s,
                already_used_pool=manifest_matched_errors,
            )
            for ei, pi in matched_c.items():
                manifest_matched_errors.add(pi)
                item = manifest_errors[pi]
                resolved_gt[ei] = ("error", item["gt_error_type"])

        # Match remaining unresolved entries against metadata non_error_events (optional)
        raw_non_errors = gt_obj.metadata.get("non_error_events") if isinstance(gt_obj.metadata, dict) else None
        non_error_pool: list[dict[str, Any]] = []
        if isinstance(raw_non_errors, Sequence) and not isinstance(raw_non_errors, (str, bytes)):
            for ne in raw_non_errors:
                if isinstance(ne, dict):
                    non_error_pool.append(
                        {"ids": _extract_decision_ids(ne), "times": _extract_times(ne)}
                    )
                else:
                    t_ne = _as_float(ne)
                    if t_ne is not None:
                        non_error_pool.append({"ids": [], "times": [t_ne]})
        if non_error_pool:
            still_unresolved = [ei for ei in range(n) if resolved_gt[ei][0] is None]
            matched_ne = _match_entries_1to1(
                still_unresolved, entries, non_error_pool, match_tol_s=match_tol_s
            )
            for ei in matched_ne:
                resolved_gt[ei] = ("non_error", "non_error")

        # Remaining unmatched candidates under a complete manifest are non-errors.
        for ei in range(n):
            if resolved_gt[ei][0] is None:
                resolved_gt[ei] = ("non_error", "non_error")

    tp = fp = fn = tn = 0
    uncertain_on_error = uncertain_on_non_error = 0
    uncertain_total = 0
    decided_count = 0
    unlabeled_count = 0
    confusion = _empty_confusion_matrix()
    reason_stats: dict[str, dict[str, Any]] = {}

    def _bump_reason(codes: list[str], outcome: str | None) -> None:
        for code in codes:
            st = reason_stats.setdefault(
                code,
                {"count": 0, "tp": 0, "fp": 0, "fn": 0, "tn": 0, "uncertain": 0},
            )
            st["count"] += 1
            if outcome is not None:
                st[outcome] += 1

    for ei, entry in enumerate(entries):
        decision = entry["decision"]
        pred_result = entry["result"]
        codes = entry["reason_codes"]
        gt_label, gt_err_type = resolved_gt[ei]

        if decision in ("confirmed_error", "rejected_non_error"):
            decided_count += 1
        else:
            uncertain_total += 1

        outcome_key: str | None = None
        if gt_label is None:
            unlabeled_count += 1
            if decision == "uncertain":
                outcome_key = "uncertain"
        elif gt_label == "uncertain":
            if decision == "uncertain":
                outcome_key = "uncertain"
        elif gt_label == "error":
            gt_key = gt_err_type if gt_err_type in _ERROR_TYPES else "unknown"
            row = confusion.setdefault(
                gt_key, {pred_t: 0 for pred_t in _CONFUSION_PRED_LABELS}
            )
            if decision == "confirmed_error":
                tp += 1
                outcome_key = "tp"
                pred_col = pred_result if pred_result in _ERROR_TYPES else "unknown"
                row[pred_col] = row.get(pred_col, 0) + 1
            elif decision == "rejected_non_error":
                fn += 1
                outcome_key = "fn"
                row["rejected_non_error"] += 1
            else:
                uncertain_on_error += 1
                outcome_key = "uncertain"
                row["uncertain"] += 1
        elif gt_label == "non_error":
            row = confusion["non_error"]
            if decision == "confirmed_error":
                fp += 1
                outcome_key = "fp"
                pred_col = pred_result if pred_result in _ERROR_TYPES else "unknown"
                row[pred_col] = row.get(pred_col, 0) + 1
            elif decision == "rejected_non_error":
                tn += 1
                outcome_key = "tn"
                row["rejected_non_error"] += 1
            else:
                uncertain_on_non_error += 1
                outcome_key = "uncertain"
                row["uncertain"] += 1

        _bump_reason(codes, outcome_key)

    unmatched_gt_error_ids: list[str] = []
    for pi, item in enumerate(manifest_errors):
        if pi in manifest_matched_errors:
            continue
        unmatched_gt_error_ids.append(item["error_id"])
        fn += 1
        gt_key = item["gt_error_type"] if item["gt_error_type"] in _ERROR_TYPES else "unknown"
        row = confusion.setdefault(gt_key, {pred_t: 0 for pred_t in _CONFUSION_PRED_LABELS})
        row["missed"] += 1

    unmatched_gt_errors = len(unmatched_gt_error_ids)
    total_candidates = n
    gt_errors = tp + fn + uncertain_on_error
    gt_non_errors = fp + tn + uncertain_on_non_error

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    recall_over_all_gt = _safe_div(tp, tp + fn + uncertain_on_error)
    f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision is not None and recall is not None and (precision + recall) > 0)
        else None
    )
    fpr = _safe_div(fp, fp + tn)
    uncertain_rate = _safe_div(uncertain_total, total_candidates)
    uncertain_rate_on_errors = _safe_div(uncertain_on_error, gt_errors)
    uncertain_rate_on_non_errors = _safe_div(uncertain_on_non_error, gt_non_errors)
    coverage = _safe_div(decided_count, total_candidates)

    by_reason_code: dict[str, dict[str, Any]] = {}
    for code in sorted(reason_stats):
        st = reason_stats[code]
        decided_code = st["tp"] + st["fp"] + st["fn"] + st["tn"]
        by_reason_code[code] = {
            "count": st["count"],
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
            "tn": st["tn"],
            "uncertain": st["uncertain"],
            "error_rate": _safe_div(st["fp"] + st["fn"], decided_code),
        }

    thresholds: dict[str, float] = {}
    failures: list[str] = []
    if min_precision is not None:
        thresholds["min_precision"] = min_precision
        if precision is None:
            failures.append(f"precision undefined (required >= {min_precision:.4f})")
        elif precision < min_precision:
            failures.append(f"precision {precision:.4f} < min_precision {min_precision:.4f}")
    if min_recall is not None:
        thresholds["min_recall"] = min_recall
        if recall is None:
            failures.append(f"recall undefined (required >= {min_recall:.4f})")
        elif recall < min_recall:
            failures.append(f"recall {recall:.4f} < min_recall {min_recall:.4f}")
    if max_fpr is not None:
        thresholds["max_fpr"] = max_fpr
        if fpr is None:
            failures.append(f"fpr undefined (required <= {max_fpr:.4f})")
        elif fpr > max_fpr:
            failures.append(f"fpr {fpr:.4f} > max_fpr {max_fpr:.4f}")

    if thresholds:
        passed: bool | None = len(failures) == 0
        status = "pass" if passed else "fail"
    else:
        passed = None
        status = "evaluated"

    return {
        "status": status,
        "passed": passed,
        "match_tol_s": match_tol_s,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "uncertain_on_error": uncertain_on_error,
        "uncertain_on_non_error": uncertain_on_non_error,
        "uncertain_total": uncertain_total,
        "unmatched_gt_errors": unmatched_gt_errors,
        "unmatched_gt_error_ids": unmatched_gt_error_ids,
        "unlabeled_count": unlabeled_count,
        "total_candidates": total_candidates,
        "gt_errors": gt_errors,
        "gt_non_errors": gt_non_errors,
        "decided_count": decided_count,
        "precision": precision,
        "recall": recall,
        "recall_over_all_gt": recall_over_all_gt,
        "f1": f1,
        "fpr": fpr,
        "uncertain_rate": uncertain_rate,
        "uncertain_rate_on_errors": uncertain_rate_on_errors,
        "uncertain_rate_on_non_errors": uncertain_rate_on_non_errors,
        "coverage": coverage,
        "by_reason_code": by_reason_code,
        "error_type_confusion": confusion,
        "thresholds": thresholds,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# SSIM / thumbnail-from-clip verification
# ---------------------------------------------------------------------------


def _to_luma(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float64)
    # OpenCV images are BGR
    b, g, r = img[..., 0].astype(np.float64), img[..., 1].astype(np.float64), img[..., 2].astype(np.float64)
    return 0.114 * b + 0.587 * g + 0.299 * r


def _gaussian_blur_2d(arr: np.ndarray, ksize: int = 11, sigma: float = 1.5) -> np.ndarray:
    try:
        import cv2

        return cv2.GaussianBlur(arr, (ksize, ksize), sigma, borderType=cv2.BORDER_REFLECT)
    except Exception:
        # Pure NumPy separable Gaussian fallback
        half = ksize // 2
        xs = np.arange(-half, half + 1, dtype=np.float64)
        kernel = np.exp(-(xs * xs) / (2.0 * sigma * sigma))
        kernel /= kernel.sum()
        pad_x = np.pad(arr, ((0, 0), (half, half)), mode="reflect")
        tmp = np.apply_along_axis(lambda r: np.convolve(r, kernel, mode="valid"), 1, pad_x)
        pad_y = np.pad(tmp, ((half, half), (0, 0)), mode="reflect")
        return np.apply_along_axis(lambda c: np.convolve(c, kernel, mode="valid"), 0, pad_y)


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute structural similarity (SSIM) in ``[-1, 1]`` on two BGR/gray images."""
    a = _to_luma(img_a)
    b = _to_luma(img_b)
    if a.shape != b.shape:
        try:
            import cv2

            b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        except Exception as exc:
            raise ValueError(f"Cannot resize mismatched shapes {a.shape} vs {b.shape}: {exc}") from exc

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    if min(a.shape[0], a.shape[1]) < 11:
        mu_a = float(np.mean(a))
        mu_b = float(np.mean(b))
        var_a = float(np.var(a))
        var_b = float(np.var(b))
        cov = float(np.mean((a - mu_a) * (b - mu_b)))
        num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)
        den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2)
        return float(num / den) if den != 0 else 1.0

    mu_a = _gaussian_blur_2d(a)
    mu_b = _gaussian_blur_2d(b)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a2 = _gaussian_blur_2d(a * a) - mu_a2
    sigma_b2 = _gaussian_blur_2d(b * b) - mu_b2
    sigma_ab = _gaussian_blur_2d(a * b) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sigma_a2 + sigma_b2 + c2)
    ssim_map = num / den
    return float(np.mean(ssim_map))


def _extract_frame_from_clip(clip_path: Path, offset_s: float) -> np.ndarray:
    """Extract a single BGR frame from ``clip_path`` at ``offset_s`` seconds."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("cv2 is required to decode video frames for thumbnail check") from exc

    cap = cv2.VideoCapture(str(clip_path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Could not open clip MP4: {clip_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_offset = max(0.0, float(offset_s))
        if fps > 0 and total > 0:
            idx = min(total - 1, max(0, int(round(target_offset * fps))))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        else:
            cap.set(cv2.CAP_PROP_POS_MSEC, target_offset * 1000.0)
        ok, frame = cap.read()
        if ok and frame is not None:
            return frame
        # Fallback: try clamping slightly earlier if seeking landed past EOF
        if total > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, total - 1))
            ok, frame = cap.read()
            if ok and frame is not None:
                return frame
    finally:
        cap.release()

    # Second fallback: ffmpeg single-frame extraction (handles unusual codecs/VFR)
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, float(offset_s)):.4f}",
        "-i",
        str(clip_path),
        "-frames:v",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=15)
    except OSError as exc:
        raise RuntimeError(f"Failed to read frame from {clip_path}: {exc}") from exc
    if proc.returncode != 0 or not proc.stdout:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed to decode frame at {offset_s:.3f}s from {clip_path}: {stderr}")
    arr = np.frombuffer(proc.stdout, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError(f"ffmpeg output could not be decoded for {clip_path}")
    return decoded


def _read_image_bgr(path: Path) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("cv2 is required to read thumbnail JPEG") from exc
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Could not read thumbnail image: {path}")
    return img


def _check_thumbnail_match(
    error_id: str,
    row: dict[str, Any] | None,
    gt_error: ChartedErrorInput,
    out_dir: Path,
    ssim_threshold: float,
) -> dict[str, Any]:
    clip_rel = (row or {}).get("clip_relpath") or f"error_clips/{error_id}.mp4"
    thumb_rel = (row or {}).get("thumbnail_relpath") or f"error_clips/{error_id}.jpg"
    clip_path = out_dir / str(clip_rel)
    thumb_path = out_dir / str(thumb_rel)

    if not clip_path.exists():
        return {
            "error_id": error_id,
            "status": "skipped",
            "reason": "clip_mp4_missing",
            "clip_path": str(clip_rel),
            "thumbnail_path": str(thumb_rel),
        }
    if not thumb_path.exists():
        return {
            "error_id": error_id,
            "status": "skipped",
            "reason": "thumbnail_missing",
            "clip_path": str(clip_rel),
            "thumbnail_path": str(thumb_rel),
        }

    offset_s = _as_float((row or {}).get("thumbnail_offset_s"))
    if offset_s is None:
        start_s, _ = _row_window(row or {})
        if start_s is not None and gt_error.t_contact_s is not None:
            offset_s = max(0.0, gt_error.t_contact_s - start_s)
        else:
            offset_s = 0.0

    try:
        import cv2

        frame = _extract_frame_from_clip(clip_path, offset_s)
        thumb = _read_image_bgr(thumb_path)
        if frame.shape[:2] != thumb.shape[:2]:
            frame_cmp = cv2.resize(
                frame, (thumb.shape[1], thumb.shape[0]), interpolation=cv2.INTER_AREA
            )
        else:
            frame_cmp = frame
        ssim = compute_ssim(thumb, frame_cmp)
        mae = float(np.mean(np.abs(_to_luma(thumb) - _to_luma(frame_cmp))))
        norm_sim = max(0.0, min(1.0, 1.0 - mae / 255.0))
        passed = ssim >= ssim_threshold
        return {
            "error_id": error_id,
            "status": "pass" if passed else "fail",
            "passed": passed,
            "offset_s": round(offset_s, 4),
            "ssim": round(ssim, 6),
            "mae": round(mae, 4),
            "normalized_similarity": round(norm_sim, 6),
            "threshold": ssim_threshold,
            "clip_path": str(clip_rel),
            "thumbnail_path": str(thumb_rel),
        }
    except Exception as exc:
        return {
            "error_id": error_id,
            "status": "error",
            "passed": False,
            "error": str(exc),
            "offset_s": round(offset_s, 4),
            "clip_path": str(clip_rel),
            "thumbnail_path": str(thumb_rel),
        }


# ---------------------------------------------------------------------------
# Occlusion honesty & uncertainty calibration (Job 2)
# ---------------------------------------------------------------------------


def _check_occlusion_honesty(tracking_data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if not tracking_data:
        return {
            "status": "skipped",
            "passed": None,
            "reason": "no_tracking_outputs",
            "files_checked": 0,
            "frames_checked": 0,
            "observed_frames": 0,
            "non_observed_frames": 0,
            "violations": [],
        }

    violations: list[dict[str, Any]] = []
    frames_checked = 0
    observed_frames = 0
    non_observed_frames = 0
    load_errors: list[dict[str, str]] = []

    for error_id, payload in sorted(tracking_data.items()):
        if "_load_error" in payload:
            load_errors.append({"error_id": error_id, "error": str(payload["_load_error"])})
            continue
        obs_list = (
            payload.get("observations")
            or payload.get("ball_observations")
            or payload.get("frames")
            or []
        )
        if not isinstance(obs_list, list):
            continue
        for idx, obs in enumerate(obs_list):
            if not isinstance(obs, dict):
                continue
            frames_checked += 1
            state = str(obs.get("state", "unknown")).strip().lower()
            if state == "observed":
                observed_frames += 1
                continue
            non_observed_frames += 1
            x_px = obs.get("x_px")
            y_px = obs.get("y_px")
            ball_px = obs.get("ball_px")
            has_xy = x_px is not None or y_px is not None
            has_ball_px = ball_px is not None
            if has_xy or has_ball_px:
                violations.append(
                    {
                        "error_id": error_id,
                        "frame_idx": obs.get("frame_idx", idx),
                        "t_s": obs.get("t_s"),
                        "state": state,
                        "x_px": x_px,
                        "y_px": y_px,
                        "ball_px": ball_px,
                    }
                )

    passed = len(violations) == 0 and len(load_errors) == 0
    return {
        "status": "pass" if passed else "fail",
        "passed": passed,
        "files_checked": len(tracking_data),
        "frames_checked": frames_checked,
        "observed_frames": observed_frames,
        "non_observed_frames": non_observed_frames,
        "violation_count": len(violations),
        "violations": violations,
        "load_errors": load_errors,
    }


def _extract_predicted_taps(
    error_id: str,
    tracking_data: dict[str, dict[str, Any]],
    row: dict[str, Any] | None,
) -> dict[str, Any] | None:
    tdata = tracking_data.get(error_id)
    if isinstance(tdata, dict):
        for key in ("predicted_taps", "taps", "measurements", "tenniserror_taps"):
            val = tdata.get(key)
            if isinstance(val, dict):
                return val
    if isinstance(row, dict):
        for key in ("predicted_taps", "gpu_taps", "measured_taps"):
            val = row.get(key)
            if isinstance(val, dict):
                return val
    return None


def _unwrap_measured(entry: Any) -> tuple[Any, float | None, bool]:
    """Return ``(value, confidence, uncertain)`` from a MeasuredValue dict or raw scalar."""
    if isinstance(entry, dict) and ("value" in entry or "uncertain" in entry):
        val = entry.get("value")
        conf = _as_float(entry.get("confidence"))
        unc = bool(entry.get("uncertain", val is None))
        return val, conf, unc
    return entry, None, entry is None


def _compute_reliability_buckets(
    conf_samples: list[tuple[float, bool]],
) -> tuple[list[dict[str, Any]], float | None]:
    buckets: list[dict[str, Any]] = []
    total = len(conf_samples)
    ece = 0.0
    for label, lo, hi in _RELIABILITY_BINS:
        group = [(c, ok) for c, ok in conf_samples if lo <= c < hi]
        n = len(group)
        if n == 0:
            buckets.append(
                {
                    "bucket": label,
                    "low": lo,
                    "high": min(1.0, hi),
                    "count": 0,
                    "correct": 0,
                    "accuracy": None,
                    "avg_confidence": None,
                    "gap": None,
                }
            )
            continue
        correct = sum(1 for _, ok in group if ok)
        acc = correct / n
        avg_conf = sum(c for c, _ in group) / n
        gap = abs(acc - avg_conf)
        ece += (n / total) * gap if total > 0 else 0.0
        buckets.append(
            {
                "bucket": label,
                "low": lo,
                "high": min(1.0, hi),
                "count": n,
                "correct": correct,
                "accuracy": round(acc, 4),
                "avg_confidence": round(avg_conf, 4),
                "gap": round(gap, 4),
            }
        )
    return buckets, (round(ece, 4) if total > 0 else None)


def _check_uncertainty_calibration(
    gt_manifest: ChartedMatchManifest,
    tracking_data: dict[str, dict[str, Any]],
    rows_by_id: dict[str, dict[str, Any]],
    *,
    confidence_threshold: float = 0.7,
) -> dict[str, Any]:
    pred_map: dict[str, dict[str, Any]] = {}
    for err in gt_manifest.errors:
        preds = _extract_predicted_taps(err.error_id, tracking_data, rows_by_id.get(err.error_id))
        if preds is not None:
            pred_map[err.error_id] = preds

    if not pred_map:
        return {
            "status": "skipped",
            "passed": None,
            "reason": "no_job2_predictions",
            "confidence_threshold": confidence_threshold,
            "rows_with_predictions": 0,
            "per_tap": {},
            "overall": {},
        }

    per_tap: dict[str, dict[str, Any]] = {}
    all_conf_samples: list[tuple[float, bool]] = []
    tot_gt_labeled = 0
    tot_answered = 0
    tot_exact = 0
    tot_abstained = 0
    tot_wrong_conf = 0

    for tap in SEVEN_TAPS:
        gt_labeled = 0
        gt_missing = 0
        abstained = 0
        answered = 0
        exact_matches = 0
        wrong_confident = 0
        conf_samples: list[tuple[float, bool]] = []
        disagreements: list[dict[str, Any]] = []

        for err in gt_manifest.errors:
            preds = pred_map.get(err.error_id)
            if preds is None:
                continue
            gt_mv = getattr(err.taps, tap)
            gt_val = gt_mv.value
            if gt_val is None:
                gt_missing += 1
                continue
            gt_labeled += 1
            pred_val, pred_conf, _ = _unwrap_measured(preds.get(tap))
            if pred_val is None:
                abstained += 1
                continue
            answered += 1
            is_match = pred_val == gt_val
            if is_match:
                exact_matches += 1
            else:
                is_conf = pred_conf is not None and pred_conf >= confidence_threshold
                if is_conf:
                    wrong_confident += 1
                disagreements.append(
                    {
                        "error_id": err.error_id,
                        "gt": gt_val,
                        "predicted": pred_val,
                        "confidence": pred_conf,
                        "confident_wrong": is_conf,
                    }
                )
            if pred_conf is not None:
                sample = (max(0.0, min(1.0, pred_conf)), is_match)
                conf_samples.append(sample)
                all_conf_samples.append(sample)

        buckets, ece = _compute_reliability_buckets(conf_samples)
        per_tap[tap] = {
            "gt_labeled": gt_labeled,
            "gt_missing": gt_missing,
            "answered": answered,
            "abstained": abstained,
            "exact_matches": exact_matches,
            "exact_match_rate": round(exact_matches / answered, 4) if answered > 0 else None,
            "abstention_rate": round(abstained / gt_labeled, 4) if gt_labeled > 0 else None,
            "wrong_confident_count": wrong_confident,
            "wrong_confident_rate": (
                round(wrong_confident / answered, 4) if answered > 0 else None
            ),
            "wrong_confident_of_total_rate": (
                round(wrong_confident / gt_labeled, 4) if gt_labeled > 0 else None
            ),
            "ece": ece,
            "reliability_buckets": buckets,
            "disagreements": disagreements,
        }

        tot_gt_labeled += gt_labeled
        tot_answered += answered
        tot_exact += exact_matches
        tot_abstained += abstained
        tot_wrong_conf += wrong_confident

    overall_buckets, overall_ece = _compute_reliability_buckets(all_conf_samples)
    return {
        "status": "evaluated",
        "passed": True,
        "confidence_threshold": confidence_threshold,
        "rows_with_predictions": len(pred_map),
        "per_tap": per_tap,
        "overall": {
            "gt_labeled": tot_gt_labeled,
            "answered": tot_answered,
            "abstained": tot_abstained,
            "exact_matches": tot_exact,
            "exact_match_rate": (
                round(tot_exact / tot_answered, 4) if tot_answered > 0 else None
            ),
            "abstention_rate": (
                round(tot_abstained / tot_gt_labeled, 4) if tot_gt_labeled > 0 else None
            ),
            "wrong_confident_count": tot_wrong_conf,
            "wrong_confident_rate": (
                round(tot_wrong_conf / tot_answered, 4) if tot_answered > 0 else None
            ),
            "ece": overall_ece,
            "reliability_buckets": overall_buckets,
        },
    }


# ---------------------------------------------------------------------------
# Main acceptance evaluation
# ---------------------------------------------------------------------------


def evaluate_acceptance(
    ground_truth_manifest: ChartedMatchManifest | str | Path,
    output_dir: str | Path,
    *,
    src_width: int | None = None,
    src_height: int | None = None,
    contact_margin_s: float = 0.5,
    ssim_threshold: float = 0.95,
    post_result_s: float = CLIP_POST_RESULT_S,
    timing: ClipTimingConfig | None = None,
    confidence_threshold: float = 0.7,
    write_report: bool = True,
    decisions: Sequence[Any] | dict[str, Any] | None = None,
    decisions_path: str | Path | None = None,
    gt_labels: dict[str, Any] | Sequence[Any] | None = None,
    match_tol_s: float = 0.5,
    min_precision: float | None = None,
    min_recall: float | None = None,
    max_fpr: float | None = None,
) -> dict[str, Any]:
    """Run all Section 6 automated acceptance checks and save ``eval_report.json``."""
    if isinstance(ground_truth_manifest, ChartedMatchManifest):
        gt = ground_truth_manifest
    else:
        gt = load_manifest_json(ground_truth_manifest, strict=False)

    out_dir = Path(output_dir)
    timing_cfg = timing or ClipTimingConfig(post_result_s=post_result_s)
    rows, qa_source, qa_meta = _load_qa_rows(out_dir)
    tracking_data = _load_tracking_files(out_dir)

    video_duration_s = _as_float(
        qa_meta.get("video_duration_s") or gt.metadata.get("video_duration_s")
    )
    eff_src_w = src_width if src_width is not None else _as_int(qa_meta.get("src_width"))
    eff_src_h = src_height if src_height is not None else _as_int(qa_meta.get("src_height"))

    gt_ids = [e.error_id for e in gt.errors]
    gt_id_counts = Counter(gt_ids)
    gt_duplicates = sorted(eid for eid, c in gt_id_counts.items() if c > 1)
    gt_by_id = {e.error_id: e for e in gt.errors}
    serve_ids = {s.serve_id for s in gt.serves}

    row_ids: list[str] = []
    rows_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        eid = _row_error_id(row)
        if eid is not None:
            row_ids.append(eid)
            if eid not in rows_by_id:
                rows_by_id[eid] = row

    row_id_counts = Counter(row_ids)
    duplicate_ids = sorted(eid for eid, c in row_id_counts.items() if c > 1)
    missing_ids = sorted(set(gt_ids) - set(row_ids))
    extra_ids = sorted(set(row_ids) - set(gt_ids))
    serve_leaks = sorted(set(row_ids) & serve_ids)

    # 1. Coverage
    attached_ids: list[str] = []
    flagged_ids: list[str] = []
    needs_review_ids: list[str] = []
    pending_ids: list[str] = []
    flagged_without_reason: list[str] = []
    invalid_flag_reasons: list[dict[str, Any]] = []
    substituted_ids: list[str] = []

    for row in rows:
        eid = _row_error_id(row) or "<missing_id>"
        status = _row_qa_status(row)
        reasons = _row_qa_reasons(row)
        if _row_substituted(row):
            substituted_ids.append(eid)
        if status == "attached":
            attached_ids.append(eid)
        elif status == "flagged":
            flagged_ids.append(eid)
            if not reasons:
                flagged_without_reason.append(eid)
            bad_reasons = [r for r in reasons if r not in _VALID_FLAG_REASONS]
            if bad_reasons:
                invalid_flag_reasons.append({"error_id": eid, "reasons": bad_reasons})
        elif status == "needs_review":
            needs_review_ids.append(eid)
        else:
            pending_ids.append(eid)

    coverage_passed = (
        len(gt.errors) == gt.expected_error_count
        and len(rows) == gt.expected_error_count
        and not gt_duplicates
        and not duplicate_ids
        and not missing_ids
        and not extra_ids
        and not flagged_without_reason
        and not invalid_flag_reasons
        and not substituted_ids
        and not needs_review_ids
        and not pending_ids
    )
    # Distinguish "only unreviewed" from hard structural failures for gate_status
    coverage_hard_fail = (
        len(gt.errors) != gt.expected_error_count
        or len(rows) != gt.expected_error_count
        or bool(gt_duplicates)
        or bool(duplicate_ids)
        or bool(missing_ids)
        or bool(extra_ids)
        or bool(flagged_without_reason)
        or bool(invalid_flag_reasons)
        or bool(substituted_ids)
    )

    coverage = {
        "status": (
            "pass"
            if coverage_passed
            else ("fail" if coverage_hard_fail else "needs_review")
        ),
        "passed": coverage_passed,
        "expected_error_count": gt.expected_error_count,
        "gt_error_count": len(gt.errors),
        "actual_row_count": len(rows),
        "attached_count": len(attached_ids),
        "flagged_count": len(flagged_ids),
        "needs_review_count": len(needs_review_ids),
        "pending_count": len(pending_ids),
        "missing_ids": missing_ids,
        "extra_ids": extra_ids,
        "duplicate_ids": duplicate_ids,
        "gt_duplicate_ids": gt_duplicates,
        "flagged_without_reason": flagged_without_reason,
        "invalid_flag_reasons": invalid_flag_reasons,
        "substituted_ids": substituted_ids,
    }

    # 2. Correct error & player
    player_mismatches: list[dict[str, Any]] = []
    timestamp_issues: list[dict[str, Any]] = []
    jersey_mismatches: list[dict[str, Any]] = []
    handedness_mismatches: list[dict[str, Any]] = []

    for err in gt.errors:
        row = rows_by_id.get(err.error_id)
        if row is None:
            continue
        status = _row_qa_status(row)
        row_pid = row.get("player_id")
        if row_pid is not None and row_pid != err.player_id:
            player_mismatches.append(
                {
                    "error_id": err.error_id,
                    "expected_player_id": err.player_id,
                    "actual_player_id": row_pid,
                }
            )
        if status == "attached":
            t_contact = err.t_contact_s
            if t_contact is None:
                t_contact = _as_float(row.get("t_contact_s"))
            if t_contact is None:
                timestamp_issues.append(
                    {"error_id": err.error_id, "issue": "attached_without_t_contact_s"}
                )
            elif t_contact < 0:
                timestamp_issues.append(
                    {"error_id": err.error_id, "issue": "negative_timestamp", "t_contact_s": t_contact}
                )
            elif video_duration_s is not None and t_contact > video_duration_s:
                timestamp_issues.append(
                    {
                        "error_id": err.error_id,
                        "issue": "timestamp_after_video_end",
                        "t_contact_s": t_contact,
                        "video_duration_s": video_duration_s,
                    }
                )

        # Optional Job 2 player identity metadata
        tdata = tracking_data.get(err.error_id)
        if isinstance(tdata, dict):
            ident = tdata.get("player_identity") or tdata.get("identity") or {}
            if isinstance(ident, dict):
                if ident.get("jersey_match") is False or (
                    ident.get("matched_shirt_color") is not None
                    and str(ident.get("matched_shirt_color")).lower()
                    != gt.tracked_player.shirt_color.lower()
                ):
                    jersey_mismatches.append(
                        {
                            "error_id": err.error_id,
                            "expected": gt.tracked_player.shirt_color,
                            "actual": ident.get("matched_shirt_color"),
                            "jersey_match": ident.get("jersey_match"),
                        }
                    )
                if ident.get("handedness_match") is False or (
                    ident.get("matched_handedness") is not None
                    and str(ident.get("matched_handedness")).lower()
                    != gt.tracked_player.handedness.lower()
                ):
                    handedness_mismatches.append(
                        {
                            "error_id": err.error_id,
                            "expected": gt.tracked_player.handedness,
                            "actual": ident.get("matched_handedness"),
                            "handedness_match": ident.get("handedness_match"),
                        }
                    )

    correct_error_passed = (
        not missing_ids
        and not extra_ids
        and not duplicate_ids
        and not serve_leaks
        and not player_mismatches
        and not timestamp_issues
        and not jersey_mismatches
        and not handedness_mismatches
        and not substituted_ids
    )
    correct_error_and_player = {
        "status": "pass" if correct_error_passed else "fail",
        "passed": correct_error_passed,
        "ids_match_1to1": not missing_ids and not extra_ids and not duplicate_ids,
        "serves_excluded_count": len(gt.serves),
        "serve_leaks": serve_leaks,
        "player_mismatches": player_mismatches,
        "timestamp_issues": timestamp_issues,
        "jersey_mismatches": jersey_mismatches,
        "handedness_mismatches": handedness_mismatches,
        "substituted_ids": substituted_ids,
    }

    # 3. Contact & result visibility
    contact_margin_failures: list[dict[str, Any]] = []
    resolution_failures: list[dict[str, Any]] = []
    result_tail_failures: list[dict[str, Any]] = []
    checked_visibility_count = 0
    resolution_checked_count = 0

    for err in gt.errors:
        row = rows_by_id.get(err.error_id)
        if row is None or _row_qa_status(row) != "attached":
            continue
        checked_visibility_count += 1
        start_s, end_s = _row_window(row)
        t_contact = err.t_contact_s if err.t_contact_s is not None else _as_float(row.get("t_contact_s"))

        if start_s is not None and end_s is not None and t_contact is not None:
            lo = start_s + contact_margin_s
            hi = end_s - contact_margin_s
            if not (lo < t_contact < hi):
                contact_margin_failures.append(
                    {
                        "error_id": err.error_id,
                        "start_s": start_s,
                        "end_s": end_s,
                        "t_contact_s": t_contact,
                        "required_range": [round(lo, 4), round(hi, 4)],
                        "margin_s": contact_margin_s,
                    }
                )
            # Result tail check: end_s must cover flight + post_result_s (unless capped by video end)
            t_result = err.t_result_s if err.t_result_s is not None else _as_float(row.get("t_result_s"))
            if t_result is not None:
                required_end = t_result + timing_cfg.post_result_s
            else:
                flight = timing_cfg.flight_for_result(err.taps.result.value)
                required_end = t_contact + flight + timing_cfg.post_result_s
            if video_duration_s is not None:
                required_end = min(required_end, video_duration_s)
            if end_s < required_end - 0.15:
                result_tail_failures.append(
                    {
                        "error_id": err.error_id,
                        "end_s": end_s,
                        "required_min_end_s": round(required_end, 4),
                        "t_contact_s": t_contact,
                        "t_result_s": t_result,
                        "post_result_s": timing_cfg.post_result_s,
                    }
                )

        if eff_src_w is not None and eff_src_h is not None:
            clip_w, clip_h = _row_clip_dims(row)
            if clip_w is not None and clip_h is not None:
                resolution_checked_count += 1
                if clip_w != eff_src_w or clip_h != eff_src_h:
                    resolution_failures.append(
                        {
                            "error_id": err.error_id,
                            "expected": [eff_src_w, eff_src_h],
                            "actual": [clip_w, clip_h],
                        }
                    )

    visibility_passed = (
        not contact_margin_failures
        and not resolution_failures
        and not result_tail_failures
    )
    contact_and_result_visibility = {
        "status": "pass" if visibility_passed else "fail",
        "passed": visibility_passed,
        "contact_margin_s": contact_margin_s,
        "post_result_s": timing_cfg.post_result_s,
        "checked_attached_count": checked_visibility_count,
        "resolution_checked_count": resolution_checked_count,
        "expected_resolution": (
            [eff_src_w, eff_src_h] if (eff_src_w is not None and eff_src_h is not None) else None
        ),
        "contact_margin_failures": contact_margin_failures,
        "resolution_failures": resolution_failures,
        "result_tail_failures": result_tail_failures,
    }

    # 4. Thumbnail match
    thumb_results = [
        _check_thumbnail_match(err.error_id, rows_by_id.get(err.error_id), err, out_dir, ssim_threshold)
        for err in gt.errors
    ]
    thumb_checked = [r for r in thumb_results if r["status"] in ("pass", "fail", "error")]
    thumb_skipped = [r for r in thumb_results if r["status"] == "skipped"]
    thumb_failed = [r for r in thumb_results if r["status"] in ("fail", "error")]
    if not thumb_checked:
        thumb_status = "skipped"
        thumb_passed: bool | None = None
    elif thumb_failed:
        thumb_status = "fail"
        thumb_passed = False
    else:
        thumb_status = "pass"
        thumb_passed = True

    thumbnail_match = {
        "status": thumb_status,
        "passed": thumb_passed,
        "ssim_threshold": ssim_threshold,
        "checked_count": len(thumb_checked),
        "skipped_count": len(thumb_skipped),
        "failed_count": len(thumb_failed),
        "min_ssim": (
            round(min(r["ssim"] for r in thumb_checked if "ssim" in r), 6)
            if any("ssim" in r for r in thumb_checked)
            else None
        ),
        "results": thumb_results,
    }

    # 5. Occlusion honesty (Job 2)
    occlusion_honesty = _check_occlusion_honesty(tracking_data)

    # 6. Uncertainty calibration (Job 2)
    uncertainty_calibration = _check_uncertainty_calibration(
        gt, tracking_data, rows_by_id, confidence_threshold=confidence_threshold
    )

    # 7. Optional error-detection evaluation (Stage 1/2 ErrorDecision records)
    if decisions is not None:
        decision_records = _normalize_decision_records(decisions)
        decision_source: str | None = "arg"
    else:
        decision_records, decision_source = _load_decision_records(
            out_dir, decisions_path=decisions_path
        )
    error_detection = evaluate_error_detection(
        decision_records,
        gt_manifest=gt,
        gt_labels=gt_labels,
        match_tol_s=match_tol_s,
        min_precision=min_precision,
        min_recall=min_recall,
        max_fpr=max_fpr,
    )
    if decision_source is not None:
        error_detection["source"] = decision_source

    # Overall gate status
    hard_checks = [
        not coverage_hard_fail,
        correct_error_and_player["passed"],
        contact_and_result_visibility["passed"],
        thumbnail_match["passed"] is not False,
        occlusion_honesty["passed"] is not False,
        error_detection.get("status") != "fail",
    ]
    if not all(hard_checks):
        gate_status = "fail"
    elif needs_review_ids or pending_ids:
        gate_status = "needs_review"
    else:
        gate_status = "pass"

    # Per-row merged summary (handy for HTML QA checklist)
    per_row: list[dict[str, Any]] = []
    thumb_by_id = {r["error_id"]: r for r in thumb_results}
    for err in gt.errors:
        row = rows_by_id.get(err.error_id)
        status = _row_qa_status(row) if row is not None else "missing"
        reasons = _row_qa_reasons(row) if row is not None else []
        start_s, end_s = _row_window(row) if row is not None else (None, None)
        clip_rel = (row or {}).get("clip_relpath") or f"error_clips/{err.error_id}.mp4"
        thumb_rel = (row or {}).get("thumbnail_relpath") or f"error_clips/{err.error_id}.jpg"
        ev_rel = (row or {}).get("evidence_clip_relpath")
        if not ev_rel and (out_dir / "evidence_clips" / f"{err.error_id}.mp4").exists():
            ev_rel = f"evidence_clips/{err.error_id}.mp4"
        per_row.append(
            {
                "error_id": err.error_id,
                "player_id": err.player_id,
                "t_contact_s": err.t_contact_s,
                "t_result_s": err.t_result_s,
                "start_s": start_s,
                "end_s": end_s,
                "qa_status": status,
                "qa_reasons": reasons,
                "qa_notes": (_row_qa_record(row).get("notes") if row else "") or ((row or {}).get("qa_notes") or ""),
                "clip_url": (row or {}).get("clip_url") or str(clip_rel),
                "thumbnail_url": (row or {}).get("thumbnail_url") or str(thumb_rel),
                "evidence_clip_url": (row or {}).get("evidence_clip_url") or ev_rel,
                "thumbnail_check": thumb_by_id.get(err.error_id, {}).get("status"),
                "thumbnail_ssim": thumb_by_id.get(err.error_id, {}).get("ssim"),
                "taps": {
                    tap: getattr(err.taps, tap).display_value() for tap in SEVEN_TAPS
                },
                "error_class": err.taps.error_class or "Uncertain",
            }
        )

    report: dict[str, Any] = {
        "schema_version": "tenniserror.eval.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "match_id": gt.match_id,
        "output_dir": str(out_dir),
        "qa_source": qa_source,
        "gate_status": gate_status,
        "passed": gate_status == "pass",
        "criteria": {
            "coverage": coverage,
            "correct_error_and_player": correct_error_and_player,
            "contact_and_result_visibility": contact_and_result_visibility,
            "thumbnail_match": thumbnail_match,
            "occlusion_honesty": occlusion_honesty,
            "uncertainty_calibration": uncertainty_calibration,
            "error_detection": error_detection,
        },
        "rows": per_row,
    }

    if write_report:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=False), encoding="utf-8"
        )

    return report


# ---------------------------------------------------------------------------
# Self-contained interactive HTML manual QA checklist (eval_qa.html)
# ---------------------------------------------------------------------------


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _js_literal(val: Any) -> str:
    """JSON-encode a value safely for embedding inside an inline ``<script>`` block."""
    return (
        json.dumps(val)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _badge_class(status: str) -> str:
    s = status.lower()
    if s in ("attached", "pass"):
        return "badge-pass"
    if s in ("flagged", "fail", "missing", "error"):
        return "badge-fail"
    if s in ("needs_review", "pending"):
        return "badge-warn"
    return "badge-skip"


def generate_qa_checklist_html(
    eval_report: dict[str, Any],
    ground_truth_manifest: ChartedMatchManifest | str | Path,
    out_path: str | Path,
) -> Path:
    """Generate a self-contained interactive HTML manual QA checklist (``eval_qa.html``)."""
    if isinstance(ground_truth_manifest, ChartedMatchManifest):
        gt = ground_truth_manifest
    else:
        gt = load_manifest_json(ground_truth_manifest, strict=False)

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    gate_status = str(eval_report.get("gate_status", "needs_review")).lower()
    criteria = eval_report.get("criteria", {})
    cov = criteria.get("coverage", {})
    corr = criteria.get("correct_error_and_player", {})
    vis = criteria.get("contact_and_result_visibility", {})
    thumb = criteria.get("thumbnail_match", {})
    occ = criteria.get("occlusion_honesty", {})
    cal = criteria.get("uncertainty_calibration", {})
    det = criteria.get("error_detection", {})
    det_active = str(det.get("status", "skipped")) in {"evaluated", "pass", "fail"}

    rows_by_id = {
        r["error_id"]: r for r in eval_report.get("rows", []) if isinstance(r, dict) and "error_id" in r
    }

    reason_options_html = "".join(
        f'<option value="{_esc(r)}">{_esc(r)}</option>' for r in CLIP_FLAG_REASONS
    )

    row_html_parts: list[str] = []
    for idx, err in enumerate(gt.errors, start=1):
        r = rows_by_id.get(err.error_id, {})
        eid = err.error_id
        status = str(r.get("qa_status", "pending"))
        reasons = r.get("qa_reasons") or []
        notes = r.get("qa_notes") or ""
        t_contact = f"{err.t_contact_s:.2f}s" if err.t_contact_s is not None else "—"
        start_s = r.get("start_s")
        end_s = r.get("end_s")
        window_str = (
            f"{start_s:.2f}–{end_s:.2f}s"
            if isinstance(start_s, (int, float)) and isinstance(end_s, (int, float))
            else "—"
        )
        clip_url = r.get("clip_url") or f"error_clips/{eid}.mp4"
        thumb_url = r.get("thumbnail_url") or f"error_clips/{eid}.jpg"
        ev_url = r.get("evidence_clip_url")
        ssim_val = r.get("thumbnail_ssim")
        ssim_str = f"{ssim_val:.4f}" if isinstance(ssim_val, (int, float)) else str(r.get("thumbnail_check") or "—")

        tap_summary = " · ".join(
            [
                f"Z:{getattr(err.taps, 'court_zone').display_value()}",
                f"R:{getattr(err.taps, 'runway').display_value()}",
                f"W:{getattr(err.taps, 'wing').display_value()}",
                f"SZ:{getattr(err.taps, 'strike_zone').display_value()}",
                f"BR:{getattr(err.taps, 'ball_received').display_value()}",
                f"ROS:{getattr(err.taps, 'return_of_serve').display_value()}",
                f"Res:{getattr(err.taps, 'result').display_value()}",
            ]
        )

        ev_link = (
            f' <a class="vid-link" href="{_esc(ev_url)}" target="_blank" rel="noopener">Evidence</a>'
            if ev_url
            else ""
        )
        reasons_badge = (
            f'<div class="reasons">{_esc(", ".join(reasons))}</div>' if reasons else ""
        )

        row_html_parts.append(
            f'<tr class="qa-row" data-error-id="{_esc(eid)}" data-status="{_esc(status)}">'
            f'<td class="col-idx">{idx}</td>'
            f'<td class="col-id"><strong>{_esc(eid)}</strong>'
            f'<div class="meta">t={_esc(t_contact)} | win={_esc(window_str)}</div>'
            f'<div class="meta">player: {_esc(err.player_id)}</div></td>'
            f'<td class="col-thumb">'
            f'<img src="{_esc(thumb_url)}" alt="thumb {_esc(eid)}" loading="lazy" '
            f'onerror="this.style.display=\'none\';this.nextElementSibling.style.display=\'block\';">'
            f'<div class="thumb-miss" style="display:none">no thumb</div>'
            f'<div class="links"><a class="vid-link" href="{_esc(clip_url)}" target="_blank" rel="noopener">Clip</a>{ev_link}</div>'
            f'<div class="meta">SSIM: {_esc(ssim_str)}</div></td>'
            f'<td class="col-taps"><div class="taps">{_esc(tap_summary)}</div>'
            f'<div class="meta">class: {_esc(err.taps.error_class or "Uncertain")}</div></td>'
            f'<td class="col-status"><span class="badge {_badge_class(status)}">{_esc(status)}</span>{reasons_badge}</td>'
            f'<td class="col-review">'
            f'<label class="chk"><input type="checkbox" class="qa-approve" data-id="{_esc(eid)}"'
            f'{" checked" if status == "attached" else ""}> Approve</label> '
            f'<label class="chk"><input type="checkbox" class="qa-flag" data-id="{_esc(eid)}"'
            f'{" checked" if status == "flagged" else ""}> Flag</label>'
            f'<select class="qa-reason" data-id="{_esc(eid)}"><option value="">-- reason --</option>{reason_options_html}</select>'
            f'<textarea class="qa-notes" data-id="{_esc(eid)}" rows="2" placeholder="QA notes...">{_esc(notes)}</textarea>'
            f'</td></tr>'
        )

    def _summary_card(title: str, sec: dict[str, Any], detail: str) -> str:
        st = str(sec.get("status", "skipped"))
        return (
            f'<div class="card"><div class="card-title">{_esc(title)}</div>'
            f'<div class="card-status"><span class="badge {_badge_class(st)}">{_esc(st)}</span></div>'
            f'<div class="card-detail">{_esc(detail)}</div></div>'
        )

    def _fmt_rate(val: Any) -> str:
        return f"{val:.3f}" if isinstance(val, (int, float)) else "—"

    det_card_html = ""
    det_section_html = ""
    if det_active:
        det_card_html = _summary_card(
            "Error Detection",
            det,
            f"P={_fmt_rate(det.get('precision'))} · R={_fmt_rate(det.get('recall'))} · "
            f"F1={_fmt_rate(det.get('f1'))} · FPR={_fmt_rate(det.get('fpr'))} · "
            f"unc={_fmt_rate(det.get('uncertain_rate'))}",
        )
        cm = det.get("error_type_confusion") or {}
        if isinstance(cm, dict) and cm:
            col_order: list[str] = list(_CONFUSION_PRED_LABELS)
            for row_dict in cm.values():
                if isinstance(row_dict, dict):
                    for col in row_dict:
                        if col not in col_order:
                            col_order.append(str(col))
            row_order = [r for r in _CONFUSION_GT_TYPES if r in cm] + [
                str(r) for r in cm if r not in _CONFUSION_GT_TYPES
            ]
            head_cells = "".join(f"<th>{_esc(c)}</th>" for c in col_order)
            body_rows: list[str] = []
            for gt_t in row_order:
                row_vals = cm.get(gt_t) if isinstance(cm.get(gt_t), dict) else {}
                cells = "".join(f"<td>{_esc(row_vals.get(c, 0))}</td>" for c in col_order)
                body_rows.append(f'<tr class="cm-row"><th>{_esc(gt_t)}</th>{cells}</tr>')
            failures_list = det.get("failures") or []
            failures_html = (
                f'<div class="reasons">{_esc("; ".join(str(x) for x in failures_list))}</div>'
                if failures_list
                else ""
            )
            det_section_html = (
                f'<section class="det-summary">'
                f'<div class="card-title">Error Detection Confusion Matrix '
                f'(TP={_esc(det.get("tp", 0))}, FP={_esc(det.get("fp", 0))}, '
                f'FN={_esc(det.get("fn", 0))}, TN={_esc(det.get("tn", 0))}, '
                f'uncertain={_esc(det.get("uncertain_total", 0))})</div>'
                f'{failures_html}'
                f'<table class="cm-table"><thead><tr><th>GT \\ Pred</th>{head_cells}</tr></thead>'
                f'<tbody>{"".join(body_rows)}</tbody></table>'
                f'</section>'
            )

    cards_html = "".join(
        [
            _summary_card(
                "Coverage",
                cov,
                f"{cov.get('actual_row_count', 0)}/{cov.get('expected_error_count', gt.expected_error_count)} "
                f"(attached={cov.get('attached_count', 0)}, flagged={cov.get('flagged_count', 0)})",
            ),
            _summary_card(
                "Correct Error & Player",
                corr,
                f"1:1={corr.get('ids_match_1to1')} · serves_excl={corr.get('serves_excluded_count', 0)}",
            ),
            _summary_card(
                "Contact & Result",
                vis,
                f"margin={vis.get('contact_margin_s', 0.5)}s · checked={vis.get('checked_attached_count', 0)}",
            ),
            _summary_card(
                "Thumbnail Match",
                thumb,
                f"checked={thumb.get('checked_count', 0)} · skipped={thumb.get('skipped_count', 0)} · min_ssim={thumb.get('min_ssim')}",
            ),
            _summary_card(
                "Occlusion Honesty (Job 2)",
                occ,
                f"violations={occ.get('violation_count', 0)} · frames={occ.get('frames_checked', 0)}",
            ),
            _summary_card(
                "Uncertainty Calibration",
                cal,
                f"rows={cal.get('rows_with_predictions', 0)} · ece={(cal.get('overall') or {}).get('ece')}",
            ),
            det_card_html,
        ]
    )

    storage_key = f"courtside_qa_{gt.match_id}"
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TennisError QA Checklist — {_esc(gt.match_id)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 0; padding: 20px; background: #0f1115; color: #e8eaed; }}
  h1 {{ margin: 0 0 6px; font-size: 20px; }}
  .sub {{ color: #9aa0a6; font-size: 13px; margin-bottom: 16px; }}
  .gate {{ display: flex; align-items: center; gap: 12px; padding: 12px 16px; border-radius: 8px; margin-bottom: 16px; background: #1a1d24; border: 1px solid #2b303a; }}
  .gate-pass {{ border-color: #16a34a; }}
  .gate-fail {{ border-color: #e5484d; }}
  .gate-needs_review {{ border-color: #f5a623; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 10px; margin-bottom: 16px; }}
  .card {{ background: #1a1d24; border: 1px solid #2b303a; border-radius: 8px; padding: 10px 12px; }}
  .card-title {{ font-size: 12px; color: #9aa0a6; margin-bottom: 6px; }}
  .card-detail {{ font-size: 12px; color: #cfd4dc; margin-top: 6px; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 12px; }}
  button {{ background: #262b35; color: #e8eaed; border: 1px solid #3a4150; border-radius: 6px; padding: 6px 10px; cursor: pointer; font-size: 12px; }}
  button:hover {{ background: #323846; }}
  button.primary {{ background: #2563eb; border-color: #2563eb; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; text-transform: uppercase; }}
  .badge-pass {{ background: #14532d; color: #86efac; }}
  .badge-fail {{ background: #7f1d1d; color: #fca5a5; }}
  .badge-warn {{ background: #78350f; color: #fde68a; }}
  .badge-skip {{ background: #2b303a; color: #9aa0a6; }}
  table {{ width: 100%; border-collapse: collapse; background: #15181e; border: 1px solid #2b303a; border-radius: 8px; overflow: hidden; }}
  th, td {{ border-bottom: 1px solid #232730; padding: 8px 10px; text-align: left; vertical-align: top; font-size: 12px; }}
  th {{ background: #1a1d24; color: #9aa0a6; font-weight: 600; position: sticky; top: 0; }}
  .col-thumb img {{ width: 132px; max-height: 78px; object-fit: cover; border-radius: 4px; border: 1px solid #2b303a; display: block; }}
  .thumb-miss {{ width: 132px; height: 50px; line-height: 50px; text-align: center; background: #232730; color: #9aa0a6; border-radius: 4px; font-size: 11px; }}
  .meta {{ color: #9aa0a6; font-size: 11px; margin-top: 3px; }}
  .reasons {{ color: #fca5a5; font-size: 11px; margin-top: 4px; }}
  .links {{ margin-top: 4px; }}
  .vid-link {{ color: #60a5fa; text-decoration: none; font-size: 11px; margin-right: 6px; }}
  .vid-link:hover {{ text-decoration: underline; }}
  .taps {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }}
  .chk {{ display: inline-block; margin-right: 6px; font-size: 12px; }}
  .qa-reason {{ display: block; width: 100%; margin-top: 4px; background: #0f1115; color: #e8eaed; border: 1px solid #3a4150; border-radius: 4px; padding: 3px; font-size: 11px; }}
  .qa-notes {{ display: block; width: 100%; margin-top: 4px; background: #0f1115; color: #e8eaed; border: 1px solid #3a4150; border-radius: 4px; padding: 4px; font-size: 11px; box-sizing: border-box; }}
  .live-counts {{ margin-left: auto; font-size: 12px; color: #cfd4dc; }}
  .det-summary {{ background: #1a1d24; border: 1px solid #2b303a; border-radius: 8px; padding: 10px 12px; margin-bottom: 16px; overflow-x: auto; }}
  .cm-table {{ margin-top: 8px; width: auto; min-width: 520px; }}
  .cm-table th, .cm-table td {{ padding: 4px 8px; font-size: 11px; text-align: center; }}
</style>
</head>
<body>
  <h1>TennisError Manual QA Checklist</h1>
  <div class="sub">Match: <strong>{_esc(gt.match_id)}</strong> · Video: {_esc(gt.video_filename)} · Expected errors: {gt.expected_error_count} · Tracked player: {_esc(gt.tracked_player.player_id)} ({_esc(gt.tracked_player.shirt_color)} / {_esc(gt.tracked_player.handedness)}-handed)</div>

  <div class="gate gate-{_esc(gate_status)}">
    <span class="badge {_badge_class(gate_status)}">GATE: {_esc(gate_status.upper())}</span>
    <span>Generated {_esc(eval_report.get("generated_at", ""))} · QA source: {_esc(eval_report.get("qa_source") or "none")} · Invariant: <code>substituted = false</code></span>
  </div>

  <div class="cards">{cards_html}</div>
  {det_section_html}

  <div class="toolbar">
    <button type="button" data-filter="all">All ({len(gt.errors)})</button>
    <button type="button" data-filter="attached">Attached</button>
    <button type="button" data-filter="needs_review">Needs Review</button>
    <button type="button" data-filter="flagged">Flagged</button>
    <button type="button" id="btn-export" class="primary">Export QA JSON</button>
    <button type="button" id="btn-reset">Reset Local Edits</button>
    <span class="live-counts" id="live-counts"></span>
  </div>

  <table id="qa-table">
    <thead>
      <tr>
        <th>#</th>
        <th>Error</th>
        <th>Thumbnail &amp; Video</th>
        <th>Ground-Truth 7-Tap</th>
        <th>Automated Status</th>
        <th>Manual Review</th>
      </tr>
    </thead>
    <tbody>
      {"".join(row_html_parts)}
    </tbody>
  </table>

<script>
(function() {{
  const MATCH_ID = {_js_literal(gt.match_id)};
  const EXPECTED_COUNT = {int(gt.expected_error_count)};
  const STORAGE_KEY = {_js_literal(storage_key)};

  function loadState() {{
    try {{ return JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}"); }}
    catch (_) {{ return {{}}; }}
  }}
  function saveState(state) {{
    try {{ localStorage.setItem(STORAGE_KEY, JSON.stringify(state)); }} catch (_) {{}}
  }}
  function updateCounts() {{
    const rows = document.querySelectorAll("tr.qa-row");
    let approved = 0, flagged = 0, pending = 0;
    rows.forEach(tr => {{
      const ap = tr.querySelector(".qa-approve").checked;
      const fl = tr.querySelector(".qa-flag").checked;
      if (ap) approved++;
      else if (fl) flagged++;
      else pending++;
    }});
    document.getElementById("live-counts").textContent =
      "Local review: " + approved + " approved · " + flagged + " flagged · " + pending + " unreviewed";
  }}

  const state = loadState();
  document.querySelectorAll("tr.qa-row").forEach(tr => {{
    const id = tr.dataset.errorId;
    const ap = tr.querySelector(".qa-approve");
    const fl = tr.querySelector(".qa-flag");
    const rs = tr.querySelector(".qa-reason");
    const nt = tr.querySelector(".qa-notes");
    if (state[id]) {{
      ap.checked = !!state[id].approved;
      fl.checked = !!state[id].flagged;
      if (state[id].reason) rs.value = state[id].reason;
      if (typeof state[id].notes === "string") nt.value = state[id].notes;
    }}
    function persist() {{
      state[id] = {{ approved: ap.checked, flagged: fl.checked, reason: rs.value, notes: nt.value, substituted: false }};
      saveState(state);
      updateCounts();
    }}
    ap.addEventListener("change", () => {{ if (ap.checked) fl.checked = false; persist(); }});
    fl.addEventListener("change", () => {{ if (fl.checked) ap.checked = false; persist(); }});
    rs.addEventListener("change", persist);
    nt.addEventListener("input", persist);
  }});

  document.querySelectorAll("button[data-filter]").forEach(btn => {{
    btn.addEventListener("click", () => {{
      const mode = btn.dataset.filter;
      document.querySelectorAll("tr.qa-row").forEach(tr => {{
        const st = tr.dataset.status;
        tr.style.display = (mode === "all" || st === mode) ? "" : "none";
      }});
    }});
  }});

  document.getElementById("btn-export").addEventListener("click", () => {{
    const reviews = [];
    document.querySelectorAll("tr.qa-row").forEach(tr => {{
      const id = tr.dataset.errorId;
      const ap = tr.querySelector(".qa-approve").checked;
      const fl = tr.querySelector(".qa-flag").checked;
      const rs = tr.querySelector(".qa-reason").value;
      const nt = tr.querySelector(".qa-notes").value;
      reviews.push({{
        error_id: id,
        status: ap ? "attached" : (fl ? "flagged" : tr.dataset.status),
        reasons: fl && rs ? [rs] : [],
        notes: nt,
        substituted: false
      }});
    }});
    const payload = {{
      match_id: MATCH_ID,
      expected_error_count: EXPECTED_COUNT,
      exported_at: new Date().toISOString(),
      reviews: reviews
    }};
    const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = MATCH_ID + "_qa_reviews.json";
    a.click();
    URL.revokeObjectURL(url);
  }});

  document.getElementById("btn-reset").addEventListener("click", () => {{
    try {{ localStorage.removeItem(STORAGE_KEY); }} catch (_) {{}}
    location.reload();
  }});

  updateCounts();
}})();
</script>
</body>
</html>
"""
    dest.write_text(doc, encoding="utf-8")
    return dest


# ---------------------------------------------------------------------------
# Standalone CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m courtside.eval_harness",
        description="Evaluate Job 1 / Job 2 TennisError outputs against a ground-truth manifest.",
    )
    p.add_argument("gt_manifest", help="Path to ground-truth ChartedMatchManifest JSON")
    p.add_argument("output_dir", help="Directory containing error_clips_qa.json / error_clips/ / tracking/")
    p.add_argument("--src-width", type=int, default=None, help="Expected native source video width")
    p.add_argument("--src-height", type=int, default=None, help="Expected native source video height")
    p.add_argument("--contact-margin", type=float, default=0.5, help="Required margin around t_contact_s (default: 0.5s)")
    p.add_argument("--ssim-threshold", type=float, default=0.95, help="Minimum thumbnail SSIM (default: 0.95)")
    p.add_argument("--post-result-s", type=float, default=CLIP_POST_RESULT_S, help="Required post-result hold (default: 1.5s)")
    p.add_argument("--confidence-threshold", type=float, default=0.7, help="Confidence threshold for wrong_confident_rate")
    p.add_argument("--decisions", default=None, help="Optional path to ErrorDecision JSON file")
    p.add_argument("--match-tol-s", type=float, default=0.5, help="Timestamp match tolerance in seconds for error detection (default: 0.5)")
    p.add_argument("--min-precision", type=float, default=None, help="Optional minimum error-detection precision threshold")
    p.add_argument("--min-recall", type=float, default=None, help="Optional minimum error-detection recall threshold")
    p.add_argument("--max-fpr", type=float, default=None, help="Optional maximum error-detection FPR threshold")
    p.add_argument("--html-out", default=None, help="Output path for eval_qa.html (default: <output_dir>/eval_qa.html)")
    p.add_argument("--no-html", action="store_true", help="Skip generating eval_qa.html")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    gt = load_manifest_json(args.gt_manifest, strict=False)
    out_dir = Path(args.output_dir)
    report = evaluate_acceptance(
        gt,
        out_dir,
        src_width=args.src_width,
        src_height=args.src_height,
        contact_margin_s=args.contact_margin,
        ssim_threshold=args.ssim_threshold,
        post_result_s=args.post_result_s,
        confidence_threshold=args.confidence_threshold,
        write_report=True,
        decisions_path=args.decisions,
        match_tol_s=args.match_tol_s,
        min_precision=args.min_precision,
        min_recall=args.min_recall,
        max_fpr=args.max_fpr,
    )
    if not args.no_html:
        html_path = Path(args.html_out) if args.html_out else (out_dir / "eval_qa.html")
        generate_qa_checklist_html(report, gt, html_path)

    cov = report["criteria"]["coverage"]
    print(
        f"[{report['gate_status'].upper()}] match={report['match_id']} "
        f"coverage={cov['actual_row_count']}/{cov['expected_error_count']} "
        f"(attached={cov['attached_count']}, flagged={cov['flagged_count']}, "
        f"needs_review={cov['needs_review_count']})"
    )
    det = report["criteria"].get("error_detection", {})
    if det.get("status") in {"evaluated", "pass", "fail"}:
        fmt = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "n/a"
        print(
            f"ErrorDetection[{det['status'].upper()}]: "
            f"P={fmt(det.get('precision'))} R={fmt(det.get('recall'))} "
            f"F1={fmt(det.get('f1'))} FPR={fmt(det.get('fpr'))} "
            f"uncertain={fmt(det.get('uncertain_rate'))}"
        )
    print(f"Report: {out_dir / 'eval_report.json'}")
    if not args.no_html:
        print(f"Checklist: {html_path}")
    return 0 if report["gate_status"] != "fail" else 1


if __name__ == "__main__":
    raise SystemExit(main())

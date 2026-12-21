"""Self-contained HTML report - the visual layer for the demo.

Renders a single file (inline CSS, base64-embedded JPEGs, stdlib only) from a
session doc plus the frames already on disk:
  - header with on-device badge + the cost/throughput line
  - an SVG timeline (rally blocks + stroke ticks colored by max flag severity)
  - per-clip cards with thumbnails and rally summary
  - a "Flagged Moments" gallery: the nearest keyframe to each medium/high flag,
    with a severity chip and the model's evidence quote
  - the LLM Markdown report, embedded

Everything here is derived from structured data + frame files, so it can be
(re)built with zero model calls (finding: no visual layer; no instant demo mode).
"""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path
from typing import Any

_SEV_COLOR = {"high": "#e5484d", "medium": "#f5a623", "low": "#8a8f98"}


def _img_data_uri(path: Path) -> str | None:
    try:
        b64 = base64.b64encode(path.read_bytes()).decode()
        return f"data:image/jpeg;base64,{b64}"
    except OSError:
        return None


_VIDEO_EMBED_CAP = 2_500_000  # bytes per clip: keep the export shareable


def _video_data_uri(path: Path) -> str | None:
    try:
        if path.stat().st_size > _VIDEO_EMBED_CAP:
            return None
        b64 = base64.b64encode(path.read_bytes()).decode()
        return f"data:video/mp4;base64,{b64}"
    except OSError:
        return None


def _clip_frames(out_dir: Path, clip: dict[str, Any]) -> list[Path]:
    frame_dir = out_dir / clip.get("frame_dir", f"clip_{clip.get('index', 0):03d}")
    return sorted(frame_dir.glob("frame_*.jpg"))


def _frame_for_time(frames: list[Path], start_s: float, fps_used: float, t_s: float) -> Path | None:
    if not frames:
        return None
    if not fps_used or fps_used <= 0:
        return frames[len(frames) // 2]
    idx = round((t_s - start_s) * fps_used)
    idx = max(0, min(len(frames) - 1, idx))
    return frames[idx]


_TS_CITATION_RE = re.compile(
    r"\bt=(\d+(?:\.\d+)?)(?:\s*[\u2013\u2014-]\s*(\d+(?:\.\d+)?))?s\b"
)


def _md_to_html(md: str, ts_linker=None) -> str:
    """Tiny Markdown subset -> HTML (headers, bold, hr, bullet lists, paragraphs).

    Consecutive plain lines join into one paragraph, and a wrapped line inside a
    list continues its <li> - source-wrapped prose must not fragment.
    When ``ts_linker(start_s, end_s_or_none, raw_text)`` is supplied, timestamp
    citations such as ``t=143.05s`` and ``t=2232–2238s`` are transformed via it.
    """
    out: list[str] = []
    list_tag: str | None = None  # "ul" | "ol" | None
    para: list[str] = []
    _ordered = re.compile(r"^\d+\.\s+")

    def close_para() -> None:
        if para:
            out.append(f"<p>{_inline(' '.join(para), ts_linker=ts_linker)}</p>")
            para.clear()

    def close_list() -> None:
        nonlocal list_tag
        if list_tag:
            out.append(f"</{list_tag}>")
            list_tag = None

    def open_list(tag: str, start: int = 1) -> None:
        nonlocal list_tag
        if list_tag != tag:
            close_list()
            # honor the source numbering so "1./2./3." split by blank lines
            # doesn't render as 1./1./1.
            out.append(f'<ol start="{start}">' if tag == "ol" and start != 1 else f"<{tag}>")
            list_tag = tag

    for raw in md.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            close_para()
            close_list()
            continue
        m_ord = _ordered.match(stripped)
        if line.startswith(("# ", "## ", "### ")) or stripped == "---":
            close_para()
            close_list()
            if line.startswith("### "):
                out.append(f"<h3>{html.escape(line[4:])}</h3>")
            elif line.startswith("## "):
                out.append(f"<h2>{html.escape(line[3:])}</h2>")
            elif line.startswith("# "):
                out.append(f"<h1>{html.escape(line[2:])}</h1>")
            else:
                out.append("<hr>")
        elif line.lstrip().startswith(("- ", "* ")):
            close_para()
            open_list("ul")
            out.append(f"<li>{_inline(line.lstrip()[2:], ts_linker=ts_linker)}</li>")
        elif m_ord:
            close_para()
            open_list("ol", start=int(m_ord.group().rstrip(". ") or 1))
            out.append(f"<li>{_inline(stripped[m_ord.end():], ts_linker=ts_linker)}</li>")
        elif list_tag:
            # continuation of a wrapped list item
            out[-1] = out[-1][:-5] + " " + _inline(stripped, ts_linker=ts_linker) + "</li>"
        else:
            para.append(stripped)
    close_para()
    close_list()
    return "\n".join(out)


def _inline(text: str, ts_linker=None) -> str:
    esc = html.escape(text)
    esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
    esc = re.sub(r"`(.+?)`", r"<code>\1</code>", esc)
    if ts_linker is not None:
        def _repl(m: re.Match[str]) -> str:
            t0 = float(m.group(1))
            t1 = float(m.group(2)) if m.group(2) is not None else None
            linked = ts_linker(t0, t1, m.group(0))
            return linked if linked is not None else m.group(0)
        esc = _TS_CITATION_RE.sub(_repl, esc)
    return esc


def _severity_rank(flag: dict[str, Any]) -> int:
    return {"low": 1, "medium": 2, "high": 3}.get(flag.get("severity", "low"), 1)


def _timeline_svg(session: dict[str, Any], activity: dict[str, Any] | None) -> str:
    clips = session.get("clips", [])
    duration = session.get("video_duration_s") or 1.0
    W, H = 960, 90
    pad = 8
    inner_w = W - 2 * pad

    def x(t: float) -> float:
        return pad + inner_w * max(0.0, min(1.0, t / duration))

    parts = [f'<svg viewBox="0 0 {W} {H}" width="100%" preserveAspectRatio="none" role="img" aria-label="session timeline">']
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="var(--panel)" rx="8"/>')

    # activity sparkline (motion energy) as background
    if activity and activity.get("times") and activity.get("scores"):
        ts, sc = activity["times"], activity["scores"]
        mx = max(sc) or 1.0
        base = H - 22
        pts = " ".join(f"{x(t):.1f},{base - (s / mx) * (base - pad):.1f}" for t, s in zip(ts, sc))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="var(--muted)" stroke-width="1" opacity="0.55"/>')

    # rally blocks
    for c in clips:
        if not isinstance(c, dict):
            continue
        a = c.get("analysis")
        if not isinstance(a, dict):
            continue
        s0, s1 = a.get("start_s", 0.0), a.get("end_s", 0.0)
        parts.append(
            f'<rect x="{x(s0):.1f}" y="{H-20}" width="{max(2, x(s1)-x(s0)):.1f}" height="12" '
            f'fill="var(--accent)" opacity="0.35" rx="2"/>'
        )
        # stroke ticks colored by worst flag severity
        for st in a.get("strokes", []):
            flags = (st.get("technique_flags", []) or []) + (st.get("tactical_flags", []) or [])
            worst = max((f.get("severity", "low") for f in flags), key=lambda s: {"low": 1, "medium": 2, "high": 3}.get(s, 1), default="low") if flags else None
            color = _SEV_COLOR.get(worst, "var(--fg)") if worst else "var(--fg)"
            tx = x(st.get("t_s", s0))
            parts.append(f'<line x1="{tx:.1f}" y1="{pad}" x2="{tx:.1f}" y2="{H-22}" stroke="{color}" stroke-width="1.5" opacity="0.85"/>')
    parts.append("</svg>")
    return "".join(parts)


def collect_flag_moments(
    out_dir: Path,
    session: dict[str, Any],
    min_sev: str = "medium",
    cap: int = 12,
    img_fn=None,
) -> list[dict[str, Any]]:
    """Flagged strokes paired with their nearest keyframe.

    ``img_fn(frame_path) -> str | None`` controls how the image is referenced;
    the default embeds a base64 data URI (self-contained export). The web UI
    passes a URL builder instead.
    """
    if img_fn is None:
        img_fn = _img_data_uri
    order = {"low": 1, "medium": 2, "high": 3}
    threshold = order[min_sev]
    moments: list[dict[str, Any]] = []
    for c in session.get("clips", []):
        if not isinstance(c, dict):
            continue
        a = c.get("analysis")
        if not isinstance(a, dict):
            continue
        frames = _clip_frames(out_dir, c)
        for st in a.get("strokes", []):
            for kind in ("technique_flags", "tactical_flags"):
                for f in st.get(kind, []) or []:
                    if order.get(f.get("severity", "low"), 1) >= threshold:
                        fp = _frame_for_time(frames, a.get("start_s", 0.0), c.get("fps_used", 0.0), st.get("t_s", 0.0))
                        moments.append({
                            "code": f.get("code", ""),
                            "severity": f.get("severity", "low"),
                            "evidence": f.get("evidence", ""),
                            "t_s": st.get("t_s", 0.0),
                            "stroke": st.get("stroke", "unknown"),
                            "player": st.get("player", "unknown"),
                            "kind": "technique" if kind == "technique_flags" else "tactical",
                            "img": img_fn(fp) if fp else None,
                        })
    moments.sort(key=lambda m: order.get(m["severity"], 1), reverse=True)
    return moments[:cap]


_collect_flag_moments = collect_flag_moments  # back-compat alias


_CSS = """
:root{--bg:#0f1115;--fg:#e6e8eb;--muted:#8a8f98;--panel:#181b21;--accent:#3b82f6;--border:#262a31;}
@media (prefers-color-scheme: light){:root{--bg:#f7f8fa;--fg:#1b1d21;--muted:#6b7280;--panel:#ffffff;--accent:#2563eb;--border:#e5e7eb;}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif}
.wrap{max-width:1000px;margin:0 auto;padding:32px 20px 80px}
h1,h2,h3{line-height:1.25}
.hd{display:flex;flex-wrap:wrap;align-items:baseline;gap:12px;justify-content:space-between}
.title{font-size:26px;font-weight:700;margin:0}
.sub{color:var(--muted);font-size:14px}
.badge{display:inline-block;background:var(--panel);border:1px solid var(--border);border-radius:999px;padding:4px 12px;font-size:12px;color:var(--muted)}
.badge.on{color:#16a34a;border-color:#16a34a55}
.cost{margin:18px 0 6px;padding:14px 16px;background:var(--panel);border:1px solid var(--border);border-radius:10px;font-size:15px}
.panel{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;margin:16px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.thumb{width:100%;border-radius:6px;display:block;border:1px solid var(--border)}
.chip{display:inline-block;border-radius:6px;padding:1px 8px;font-size:12px;font-weight:600;color:#fff}
.mcard{background:var(--panel);border:1px solid var(--border);border-radius:12px;overflow:hidden}
.mcard img{width:100%;display:block;aspect-ratio:16/9;object-fit:cover;background:#000}
.mbody{padding:10px 12px}
.mcode{font-weight:600;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px}
.mev{color:var(--muted);font-size:13px;margin-top:4px}
.mgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}
.stat{display:inline-block;margin-right:22px}
.stat b{font-size:22px;display:block}
.stat span{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.rep h1{font-size:22px;border-bottom:1px solid var(--border);padding-bottom:8px}
.rep h2{font-size:18px;margin-top:24px}
code{background:var(--panel);border:1px solid var(--border);border-radius:4px;padding:1px 5px;font-size:13px}
.muted{color:var(--muted)}
/* bridge: tokens + classes the live-app panels (webui) style against, so the
   serve/return and error-map cards render identically in this export */
:root{--surface:var(--panel);--ink:var(--fg);--ink-2:var(--muted);--border-2:var(--border);
--crit:#e0483e;--warn:#e2a336;--good:#3fa860;--accent-wash:rgba(59,130,246,.10)}
.card{background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:16px;margin:16px 0}
.card h2{margin-top:0}
.hint{color:var(--muted);font-size:13px;margin:2px 0 12px}
.kicker{font-size:11px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;color:var(--muted)}
.tnum{font-variant-numeric:tabular-nums}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--muted);align-items:center}
.legend .sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.crumb{color:var(--muted);font-size:12px}
[data-tip]{cursor:default}
summary{cursor:pointer;font-weight:650}
"""


_ANGLE_LABELS = {
    "elbow_right_deg": "R elbow", "elbow_left_deg": "L elbow",
    "knee_right_deg": "R knee", "knee_left_deg": "L knee",
    "hip_shoulder_separation_deg": "hip-shoulder",
    "stance_width_ratio": "stance width", "contact_height_ratio": "contact height",
}


def _deep_moment_html(out_dir: Path, m: dict[str, Any]) -> str:
    """Self-contained coaching-moment card: media embedded as data URIs."""
    assets = m.get("assets") or {}
    media: list[str] = []
    for key, label in (("overlay_video", "Biomechanics"), ("ghost_video", "vs your best"),
                       ("slowmo", "Slow motion")):
        rel = assets.get(key)
        if not rel:
            continue
        uri = _video_data_uri(out_dir / rel)
        if uri:
            media.append(f'<div style="position:relative"><video src="{uri}" autoplay loop muted '
                         f'playsinline style="width:100%;display:block;background:#000"></video>'
                         f'<span style="position:absolute;top:6px;left:6px;background:rgba(0,0,0,.55);'
                         f'color:#fff;font-size:10px;padding:2px 7px;border-radius:5px">{label}</span></div>')
        if len(media) >= 2:
            break
    if not media and assets.get("overlay"):
        uri = _img_data_uri(out_dir / assets["overlay"])
        if uri:
            media.append(f'<img src="{uri}" style="width:100%;display:block" alt="contact frame">')
    media_html = ("<div style='display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));"
                  f"gap:2px'>{''.join(media)}</div>") if media else ""

    angles = m.get("angles") or {}
    chips = " ".join(
        f'<code>{lbl}: {angles[k]}</code>'
        for k, lbl in _ANGLE_LABELS.items() if isinstance(angles, dict) and angles.get(k) is not None)
    color = _SEV_COLOR.get(m.get("severity", "low"), "#8a8f98")
    card = m.get("card") or {}
    drill = card.get("drill") or {}
    body = ""
    if card:
        body = (f"<p><b>What happened:</b> {html.escape(card.get('what_happened', ''))}</p>"
                f"<p><b>Why it matters:</b> {html.escape(card.get('why_it_matters', ''))}</p>"
                f"<p><b>The correction:</b> {html.escape(card.get('correction', ''))}</p>"
                f"<p><b>Target:</b> {html.escape(card.get('target', ''))}</p>"
                f"<p><b>Drill - {html.escape(drill.get('name', ''))}:</b> "
                f"{html.escape(drill.get('setup', ''))} "
                f"<i>Success: {html.escape(drill.get('success_criterion', ''))}</i></p>")
    else:
        body = f"<p>{html.escape(str(m.get('evidence', '')))}</p>"
    t = m.get("contact_t_s") or m.get("t_s") or 0
    return (f'<div class="panel">{media_html}'
            f'<div style="margin-top:10px"><span class="chip" style="background:{color}">'
            f'{html.escape(str(m.get("severity", "")))}</span> '
            f'<span class="mcode">{html.escape(str(m.get("code", "")))}</span> '
            f'<span class="muted">{html.escape(str(m.get("stroke", "")))} '
            f'({html.escape(str(m.get("player", "")))}) @ t={t:.1f}s</span></div>'
            + (f'<div class="muted" style="font-size:12px;margin:6px 0">{chips} '
               f'<i>2D image-plane</i></div>' if chips else "")
            + body + "</div>")


def _safe_local_file(base: Path, rel: str | Path | None) -> Path | None:
    """Resolve a relative path safely under base; return the Path if it is a file."""
    if not rel:
        return None
    try:
        p = Path(rel)
        if p.is_absolute():
            target = p.resolve()
        else:
            target = (base / p).resolve()
        base_r = base.resolve()
    except OSError:
        return None
    if target != base_r and base_r not in target.parents:
        return None
    return target if target.is_file() else None


def is_tenniserror_session(session: dict[str, Any]) -> bool:
    """Return True if session_doc contains TennisError manifest/QA/row data."""
    if not isinstance(session, dict):
        return False
    return bool(
        session.get("tenniserror_manifest")
        or session.get("error_clips_qa")
        or session.get("tenniserror_rows")
        or session.get("mode") == "chart_attach"
    )


def tenniserror_download_allowed(session: dict[str, Any]) -> bool:
    """Resolve allow_clip_download policy (default False for TennisError, True for legacy VLM)."""
    if not isinstance(session, dict):
        return False
    if "allow_clip_download" in session and session["allow_clip_download"] is not None:
        return bool(session["allow_clip_download"])
    if "download_allowed" in session and session["download_allowed"] is not None:
        return bool(session["download_allowed"])
    return not is_tenniserror_session(session)


def _extract_qa_map(raw_qa: Any) -> dict[str, dict[str, Any]]:
    """Normalize error_clips_qa (list, dict wrapper, or id-keyed map) to {error_id: entry}."""
    qa_map: dict[str, dict[str, Any]] = {}
    if isinstance(raw_qa, list):
        for item in raw_qa:
            if isinstance(item, dict) and item.get("error_id") is not None:
                qa_map[str(item["error_id"])] = item
    elif isinstance(raw_qa, dict):
        for key in ("entries", "records", "rows", "items", "clips"):
            seq = raw_qa.get(key)
            if isinstance(seq, list):
                for item in seq:
                    if isinstance(item, dict) and item.get("error_id") is not None:
                        qa_map[str(item["error_id"])] = item
                if qa_map:
                    return qa_map
            elif isinstance(seq, dict):
                for eid, item in seq.items():
                    if isinstance(item, dict):
                        qa_map[str(eid)] = item
                if qa_map:
                    return qa_map
        # id-keyed dict fallback (skip obvious summary keys)
        _skip = {"schema_version", "match_id", "expected_error_count", "summary", "qa_summary",
                 "generated_at", "metadata", "allow_clip_download", "download_allowed"}
        for k, v in raw_qa.items():
            if k not in _skip and isinstance(v, dict):
                qa_map[str(k)] = v
    return qa_map


def _normalize_qa_record(entry: dict[str, Any] | None) -> dict[str, Any]:
    """Extract normalized {status, reasons, notes, reviewed_by, reviewed_at, substituted}."""
    if not isinstance(entry, dict):
        return {"status": "pending", "reasons": [], "notes": "", "reviewed_by": None, "reviewed_at": None, "substituted": False}
    nested = entry.get("qa") if isinstance(entry.get("qa"), dict) else (
        entry.get("clip_qa") if isinstance(entry.get("clip_qa"), dict) else None
    )
    src = nested if nested is not None else entry
    status = str(src.get("status") or src.get("qa_status") or entry.get("qa_status") or "pending")
    if status not in ("pending", "attached", "needs_review", "flagged"):
        status = "pending"
    reasons_raw = src.get("reasons") if src.get("reasons") is not None else entry.get("qa_reasons")
    reasons = [str(r) for r in reasons_raw if r] if isinstance(reasons_raw, list) else []
    notes = str(src.get("notes") if src.get("notes") is not None else (entry.get("qa_notes") or ""))
    return {
        "status": status,
        "reasons": reasons,
        "notes": notes,
        "reviewed_by": src.get("reviewed_by"),
        "reviewed_at": src.get("reviewed_at"),
        "automated_checks": src.get("automated_checks") if isinstance(src.get("automated_checks"), dict) else {},
        "substituted": False,
    }


def _measured_parts(mv: Any) -> tuple[Any, bool, str | None]:
    """Return (value, uncertain, reason) for a MeasuredValue dict or raw scalar."""
    if isinstance(mv, dict) and ("value" in mv or "uncertain" in mv or "source" in mv):
        val = mv.get("value")
        unc = bool(mv.get("uncertain", val is None))
        if val is None:
            unc = True
        reason = mv.get("reason")
        return val, unc, str(reason) if reason else None
    if mv is None:
        return None, True, None
    return mv, False, None


def _fmt_measured_text(mv: Any, *, kind: str = "raw") -> tuple[str, bool, str | None]:
    """Format a MeasuredValue for display. Never coerces None/uncertain into a guessed value."""
    val, unc, reason = _measured_parts(mv)
    if unc or val is None:
        return "Uncertain", True, reason
    if kind == "bool":
        return ("Yes" if val else "No"), False, reason
    if kind == "ball_received":
        return str(val).capitalize(), False, reason
    if kind == "error_class":
        return str(val).capitalize(), False, reason
    if kind == "result":
        return str(val).capitalize(), False, reason
    return str(val), False, reason


def collect_tenniserror_rows(
    out_dir: Path | None,
    session: dict[str, Any],
    *,
    sid: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build normalized TennisError rows + metadata summary from session_doc (and optional disk QA file)."""
    manifest = session.get("tenniserror_manifest") if isinstance(session.get("tenniserror_manifest"), dict) else {}
    raw_qa = session.get("error_clips_qa")
    if raw_qa is None and out_dir is not None:
        qa_file = out_dir / "error_clips_qa.json"
        if qa_file.is_file():
            try:
                raw_qa = json.loads(qa_file.read_text())
            except (OSError, json.JSONDecodeError):
                raw_qa = None
    qa_map = _extract_qa_map(raw_qa)

    clips_meta_raw = session.get("error_clips")
    clips_meta_map = _extract_qa_map(clips_meta_raw)

    explicit_rows = session.get("tenniserror_rows") if isinstance(session.get("tenniserror_rows"), list) else None
    manifest_errors = manifest.get("errors") if isinstance(manifest.get("errors"), list) else None

    dl_default = tenniserror_download_allowed(session)

    # Choose canonical row source while preserving exact ordering (never dedup/drop!)
    base_rows: list[dict[str, Any]] = []
    if explicit_rows is not None and len(explicit_rows) > 0:
        base_rows = [r for r in explicit_rows if isinstance(r, dict)]
    elif manifest_errors is not None and len(manifest_errors) > 0:
        base_rows = [r for r in manifest_errors if isinstance(r, dict)]
    elif explicit_rows is not None:
        base_rows = []
    elif manifest_errors is not None:
        base_rows = []
    elif qa_map:
        base_rows = [{"error_id": eid, **entry} for eid, entry in qa_map.items()]

    # Also build quick lookup from explicit_rows if both manifest and rows exist
    rows_by_id: dict[str, dict[str, Any]] = {}
    if explicit_rows:
        for r in explicit_rows:
            if isinstance(r, dict) and r.get("error_id") is not None:
                rows_by_id[str(r["error_id"])] = r

    normalized: list[dict[str, Any]] = []
    counts = {"attached": 0, "needs_review": 0, "flagged": 0, "pending": 0}
    for idx, src in enumerate(base_rows):
        eid = str(src.get("error_id") if src.get("error_id") is not None else f"err_{idx + 1:03d}")
        qa_entry = qa_map.get(eid)
        clip_meta = clips_meta_map.get(eid)
        extra_row = rows_by_id.get(eid) if rows_by_id else None

        # Merge tap source (prefer src, fallback to extra_row/qa_entry)
        taps = src.get("taps")
        if not isinstance(taps, dict) and isinstance(extra_row, dict):
            taps = extra_row.get("taps") or extra_row.get("tenniserror_taps")
        if not isinstance(taps, dict) and isinstance(qa_entry, dict):
            taps = qa_entry.get("taps") or qa_entry.get("tenniserror_taps")
        if not isinstance(taps, dict):
            taps = src.get("tenniserror_taps") if isinstance(src.get("tenniserror_taps"), dict) else {}

        t_val = src.get("t_contact_s")
        if t_val is None:
            t_val = src.get("t_s")
        if t_val is None and isinstance(qa_entry, dict):
            t_val = qa_entry.get("t_contact_s", qa_entry.get("t_s"))

        qa = _normalize_qa_record(qa_entry if qa_entry is not None else src)
        counts[qa["status"]] = counts.get(qa["status"], 0) + 1

        # Resolve local files and URLs
        thumb_rel = (
            src.get("thumb_relpath")
            or src.get("thumbnail_relpath")
            or (qa_entry or {}).get("thumb_relpath")
            or (qa_entry or {}).get("thumbnail_relpath")
            or (clip_meta or {}).get("thumb_relpath")
            or (clip_meta or {}).get("thumbnail_relpath")
            or f"error_clips/{eid}.jpg"
        )
        clip_rel = (
            src.get("clip_relpath")
            or (qa_entry or {}).get("clip_relpath")
            or (clip_meta or {}).get("clip_relpath")
            or f"error_clips/{eid}.mp4"
        )
        evidence_rel = (
            src.get("evidence_relpath")
            or src.get("evidence_clip_relpath")
            or (qa_entry or {}).get("evidence_relpath")
            or (qa_entry or {}).get("evidence_clip_relpath")
            or (clip_meta or {}).get("evidence_relpath")
            or (clip_meta or {}).get("evidence_clip_relpath")
            or f"evidence_clips/{eid}.mp4"
        )

        thumb_path = _safe_local_file(out_dir, thumb_rel) if out_dir is not None else None
        if thumb_path is None and out_dir is not None:
            thumb_path = _safe_local_file(out_dir, f"error_clips/{eid}.jpg")
        clip_path = _safe_local_file(out_dir, clip_rel) if out_dir is not None else None
        if clip_path is None and out_dir is not None:
            clip_path = _safe_local_file(out_dir, f"error_clips/{eid}.mp4")
        evidence_path = _safe_local_file(out_dir, evidence_rel) if out_dir is not None else None
        if evidence_path is None and out_dir is not None:
            evidence_path = _safe_local_file(out_dir, f"evidence_clips/{eid}.mp4")

        explicit_thumb_url = (
            src.get("thumbnail_url")
            or (qa_entry or {}).get("thumbnail_url")
            or (clip_meta or {}).get("thumbnail_url")
        )
        explicit_clip_url = (
            src.get("clip_url")
            or (qa_entry or {}).get("clip_url")
            or (clip_meta or {}).get("clip_url")
        )
        explicit_ev_url = (
            src.get("evidence_clip_url")
            or (qa_entry or {}).get("evidence_clip_url")
            or (clip_meta or {}).get("evidence_clip_url")
        )

        def _is_web_url(u: Any) -> bool:
            return isinstance(u, str) and u.startswith(("/", "http://", "https://", "data:"))

        if sid:
            thumb_url = (explicit_thumb_url if _is_web_url(explicit_thumb_url) else None) or (f"/thumbs/{sid}/{eid}.jpg" if thumb_path else None)
            clip_url = (explicit_clip_url if _is_web_url(explicit_clip_url) else None) or (f"/clips/{sid}/{eid}.mp4" if clip_path else None)
            evidence_url = (explicit_ev_url if _is_web_url(explicit_ev_url) else None) or (f"/evidence/{sid}/{eid}.mp4" if evidence_path else None)
        else:
            thumb_url = explicit_thumb_url or (thumb_rel if thumb_path else None)
            clip_url = explicit_clip_url or (clip_rel if clip_path else None)
            evidence_url = explicit_ev_url or (evidence_rel if evidence_path else None)

        row_dl = src.get("download_allowed")
        if row_dl is None and isinstance(qa_entry, dict):
            row_dl = qa_entry.get("download_allowed")
        if row_dl is None and isinstance(clip_meta, dict):
            row_dl = clip_meta.get("download_allowed")
        download_allowed = bool(row_dl) if row_dl is not None else dl_default

        # Derive error_class strictly from ball_received (never imputed)
        br_val, br_unc, _ = _measured_parts(taps.get("ball_received"))
        if br_unc or br_val is None:
            derived_class = None
        else:
            derived_class = "forced" if str(br_val) == "difficult" else "unforced"

        normalized.append({
            "error_id": eid,
            "point_index": src.get("point_index"),
            "rally_index": src.get("rally_index"),
            "player_id": src.get("player_id"),
            "t_contact_s": float(t_val) if isinstance(t_val, (int, float)) and not isinstance(t_val, bool) else None,
            "t_result_s": src.get("t_result_s"),
            "taps": taps,
            "error_class": derived_class,
            "qa": qa,
            "thumb_path": thumb_path,
            "thumb_relpath": thumb_rel if thumb_path else None,
            "thumbnail_url": thumb_url,
            "clip_path": clip_path,
            "clip_relpath": clip_rel if clip_path else None,
            "clip_url": clip_url,
            "evidence_path": evidence_path,
            "evidence_relpath": evidence_rel if evidence_path else None,
            "evidence_clip_url": evidence_url,
            "download_allowed": download_allowed,
            "thumbnail_offset_s": src.get("thumbnail_offset_s", (qa_entry or {}).get("thumbnail_offset_s")),
            "start_s": src.get("start_s", (qa_entry or {}).get("start_s")),
            "end_s": src.get("end_s", (qa_entry or {}).get("end_s")),
        })

    expected = manifest.get("expected_error_count")
    if expected is None and isinstance(raw_qa, dict):
        expected = raw_qa.get("expected_error_count")
    if expected is None:
        expected = len(normalized)

    summary = {
        "match_id": manifest.get("match_id") or (raw_qa.get("match_id") if isinstance(raw_qa, dict) else None),
        "video_filename": manifest.get("video_filename") or session.get("video"),
        "tracked_player": manifest.get("tracked_player"),
        "expected_error_count": expected,
        "total_rows": len(normalized),
        "counts": counts,
        "download_allowed": dl_default,
        "serves": manifest.get("serves") if isinstance(manifest.get("serves"), list) else [],
    }
    return normalized, summary


def _qa_badge_html(qa: dict[str, Any]) -> str:
    status = str(qa.get("status") or "pending")
    reasons = [str(r) for r in (qa.get("reasons") or []) if r]
    if status == "attached":
        return '<span class="te-qa te-qa-attached">Attached</span>'
    if status == "needs_review":
        return '<span class="te-qa te-qa-review">Needs review</span>'
    if status == "flagged":
        label = "Flagged: " + ", ".join(reasons) if reasons else "Flagged"
        return f'<span class="te-qa te-qa-flagged">{html.escape(label)}</span>'
    return '<span class="te-qa te-qa-pending">Pending</span>'


def _te_tap_cell_html(mv: Any, *, kind: str = "raw", extra: str = "") -> str:
    text, unc, reason = _fmt_measured_text(mv, kind=kind)
    if unc:
        title_attr = f' title="{html.escape(reason, quote=True)}"' if reason else ""
        return f'<td><span class="te-uncertain"{title_attr}>Uncertain</span></td>'
    return f'<td><span class="te-val">{html.escape(text)}</span>{extra}</td>'


_TE_CSS = """
.te-summary{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:8px 0 14px}
.te-table-wrap{overflow-x:auto;border:1px solid var(--border);border-radius:10px}
.te-table{width:100%;border-collapse:collapse;font-size:13px}
.te-table th,.te-table td{padding:9px 10px;border-bottom:1px solid var(--border);text-align:left;vertical-align:top}
.te-table th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);background:var(--bg);white-space:nowrap}
.te-table tr:last-child td{border-bottom:0}
.te-thumb{width:112px;aspect-ratio:16/9;object-fit:cover;border-radius:6px;border:1px solid var(--border);display:block;background:#000}
.te-video{width:220px;max-width:100%;border-radius:6px;background:#000;display:block}
.te-uncertain{display:inline-block;padding:1px 6px;border-radius:5px;font-size:11px;color:var(--muted);border:1px dashed var(--border);font-style:italic}
.te-class{display:block;font-size:11px;color:var(--muted);margin-top:2px}
.te-qa{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;font-weight:600;white-space:nowrap}
.te-qa-attached{background:rgba(22,163,74,.16);color:#16a34a;border:1px solid rgba(22,163,74,.35)}
.te-qa-review{background:rgba(245,166,35,.16);color:#d97706;border:1px solid rgba(245,166,35,.35)}
.te-qa-flagged{background:rgba(229,72,77,.16);color:#e5484d;border:1px solid rgba(229,72,77,.35)}
.te-qa-pending{background:rgba(138,143,152,.14);color:var(--muted);border:1px solid var(--border)}
.te-toggle{display:inline-flex;border:1px solid var(--border);border-radius:6px;overflow:hidden;margin-top:6px}
.te-toggle button{border:0;background:transparent;color:var(--muted);padding:3px 8px;font-size:11px;cursor:pointer}
.te-toggle button.on{background:var(--accent);color:#fff}
.te-dl{display:inline-block;margin-top:6px;padding:3px 8px;font-size:11px;border-radius:6px;border:1px solid var(--border);color:var(--accent);text-decoration:none}
"""


_TE_JS = """
<script>
(function(){
  document.addEventListener('click',function(ev){
    var btn=ev.target.closest('[data-te-src]');
    if(!btn)return;
    var row=btn.closest('[data-te-row]');
    if(!row)return;
    var vid=row.querySelector('video.te-video');
    if(!vid)return;
    var nextSrc=btn.getAttribute('data-te-src');
    if(!nextSrc)return;
    var wasPlaying=!vid.paused;
    vid.src=nextSrc;
    vid.load();
    if(wasPlaying)vid.play().catch(function(){});
    row.querySelectorAll('[data-te-src]').forEach(function(b){b.classList.toggle('on',b===btn);});
    var dl=row.querySelector('a.te-dl');
    if(dl){dl.setAttribute('href',nextSrc);}
  });
})();
</script>
"""


def _render_tenniserror_section(out_dir: Path, session: dict[str, Any]) -> str:
    """Render TennisError 7-tap error-row table with embedded thumbnails and on-tap external video playback."""
    rows, summary = collect_tenniserror_rows(out_dir, session)
    counts = summary["counts"]
    expected = summary["expected_error_count"]
    match_id = summary.get("match_id")
    tp = summary.get("tracked_player") if isinstance(summary.get("tracked_player"), dict) else None

    meta_bits: list[str] = []
    if match_id:
        meta_bits.append(f'<span>Match <code>{html.escape(str(match_id))}</code></span>')
    if tp:
        tp_desc = " / ".join(
            str(x) for x in (tp.get("display_name") or tp.get("player_id"), tp.get("shirt_color"), tp.get("handedness"))
            if x
        )
        if tp_desc:
            meta_bits.append(f'<span>Tracked: <b>{html.escape(tp_desc)}</b></span>')
    meta_bits.append(f'<span class="tnum"><b>{summary["total_rows"]} / {expected}</b> errors accounted for</span>')
    meta_bits.append(f'<span class="te-qa te-qa-attached">Attached: {counts.get("attached", 0)}</span>')
    meta_bits.append(f'<span class="te-qa te-qa-review">Needs review: {counts.get("needs_review", 0)}</span>')
    meta_bits.append(f'<span class="te-qa te-qa-flagged">Flagged: {counts.get("flagged", 0)}</span>')
    if counts.get("pending", 0):
        meta_bits.append(f'<span class="te-qa te-qa-pending">Pending: {counts.get("pending", 0)}</span>')

    tr_parts: list[str] = []
    for r in rows:
        eid = html.escape(str(r["error_id"]))
        t_contact = r["t_contact_s"]
        t_html = f'<span class="tnum">{t_contact:.2f}s</span>' if t_contact is not None else '<span class="te-uncertain">Uncertain</span>'
        taps = r["taps"]

        # Ball received + derived Forced/Unforced
        err_cls = r.get("error_class")
        cls_extra = (
            f'<span class="te-class">{html.escape(err_cls.capitalize())}</span>'
            if err_cls else '<span class="te-class te-uncertain">Uncertain</span>'
        )
        ball_td = _te_tap_cell_html(taps.get("ball_received"), kind="ball_received", extra=cls_extra)

        # Runway + optional runway_side
        rs_val, rs_unc, _ = _measured_parts(taps.get("runway_side"))
        runway_extra = f'<span class="te-class">{html.escape(str(rs_val))}</span>' if (not rs_unc and rs_val is not None) else ""
        runway_td = _te_tap_cell_html(taps.get("runway"), extra=runway_extra)

        zone_td = _te_tap_cell_html(taps.get("court_zone"))
        wing_td = _te_tap_cell_html(taps.get("wing"))
        strike_td = _te_tap_cell_html(taps.get("strike_zone"))
        ros_td = _te_tap_cell_html(taps.get("return_of_serve"), kind="bool")
        result_td = _te_tap_cell_html(taps.get("result"), kind="result")

        # Thumbnail still: prefer embedded base64 JPEG from disk; fall back to thumbnail_url
        poster_src: str | None = None
        if r.get("thumb_path") is not None:
            poster_src = _img_data_uri(r["thumb_path"])
        if poster_src is None and r.get("thumbnail_url"):
            poster_src = str(r["thumbnail_url"])

        clip_url = r.get("clip_url")
        ev_url = r.get("evidence_clip_url")
        dl_allowed = bool(r.get("download_allowed"))

        if clip_url:
            poster_attr = f' poster="{html.escape(poster_src, quote=True)}"' if poster_src else ""
            media_html = (
                f'<video class="te-video" preload="none" controls playsinline{poster_attr} '
                f'src="{html.escape(str(clip_url), quote=True)}"></video>'
            )
            if ev_url:
                media_html += (
                    '<div class="te-toggle" role="group" aria-label="Clip view">'
                    f'<button type="button" class="on" data-te-src="{html.escape(str(clip_url), quote=True)}">Clean clip</button>'
                    f'<button type="button" data-te-src="{html.escape(str(ev_url), quote=True)}">Marked evidence</button>'
                    '</div>'
                )
            if dl_allowed:
                media_html += (
                    f'<div><a class="te-dl" href="{html.escape(str(clip_url), quote=True)}" download>Download clip</a></div>'
                )
        elif ev_url:
            poster_attr = f' poster="{html.escape(poster_src, quote=True)}"' if poster_src else ""
            media_html = (
                f'<video class="te-video" preload="none" controls playsinline{poster_attr} '
                f'src="{html.escape(str(ev_url), quote=True)}"></video>'
            )
            if dl_allowed:
                media_html += (
                    f'<div><a class="te-dl" href="{html.escape(str(ev_url), quote=True)}" download>Download clip</a></div>'
                )
        elif poster_src:
            media_html = f'<img class="te-thumb" src="{html.escape(poster_src, quote=True)}" alt="Thumbnail for {eid}">'
        else:
            media_html = '<span class="muted" style="font-size:12px">No clip attached</span>'

        qa = r["qa"]
        qa_html = _qa_badge_html(qa)
        if qa.get("notes"):
            qa_html += f'<div class="muted" style="font-size:11px;margin-top:4px">{html.escape(str(qa["notes"]))}</div>'

        tr_parts.append(
            f'<tr data-te-row="{eid}">'
            f'<td><code>{eid}</code><div style="margin-top:4px">{t_html}</div></td>'
            f'<td>{media_html}</td>'
            f'{ball_td}{zone_td}{runway_td}{wing_td}{strike_td}{ros_td}{result_td}'
            f'<td>{qa_html}</td>'
            f'</tr>'
        )

    return (
        f'<style>{_TE_CSS}</style>'
        '<div class="panel" id="tenniserror-report">'
        '<h2 style="margin-top:0">TennisError 7-tap error rows</h2>'
        f'<div class="te-summary">{"".join(meta_bits)}</div>'
        '<div class="te-table-wrap"><table class="te-table">'
        '<thead><tr>'
        '<th>Error / Time</th><th>Thumbnail &amp; Clip</th>'
        '<th>Ball Received</th><th>Zone</th><th>Runway</th><th>Wing</th>'
        '<th>Strike Zone</th><th>ROS</th><th>Result</th><th>QA Status</th>'
        '</tr></thead>'
        f'<tbody>{"".join(tr_parts)}</tbody>'
        '</table></div>'
        '</div>'
        f'{_TE_JS}'
    )


def render_html(out_dir: Path, session: dict[str, Any]) -> str:
    activity = None
    apath = out_dir / "activity.json"
    if apath.exists():
        try:
            activity = json.loads(apath.read_text())
        except (OSError, json.JSONDecodeError):
            activity = None

    rs = session.get("run_stats", {})
    facts = session.get("facts", {})
    split = facts.get("player_split", {})
    on_device = session.get("on_device", False)

    from .report import cost_summary_line
    cost_line = cost_summary_line(rs) if rs.get("total_tokens") is not None else ""

    parts: list[str] = []
    parts.append(f"<style>{_CSS}</style>")
    parts.append('<div class="wrap">')

    # header
    badge = '<span class="badge on">on-device - network not used</span>' if on_device else '<span class="badge">server backend</span>'
    parts.append('<div class="hd">')
    parts.append(f'<h1 class="title">Courtside - Session Analysis</h1>{badge}</div>')
    parts.append(
        f'<div class="sub">{html.escape(str(session.get("video", "")))} - '
        f'model {html.escape(str(session.get("model", "")))} - '
        f'{html.escape(str(session.get("created_at") or ""))}</div>'
    )
    if cost_line:
        parts.append(f'<div class="cost">{html.escape(cost_line)}</div>')

    # stat row
    parts.append('<div class="panel">')
    parts.append(f'<span class="stat"><b>{facts.get("total_strokes", 0)}</b><span>strokes</span></span>')
    parts.append(f'<span class="stat"><b>{facts.get("clips_analyzed", 0)}</b><span>rallies</span></span>')
    parts.append(f'<span class="stat"><b>{split.get("near", 0)}/{split.get("far", 0)}</b><span>near / far</span></span>')
    if rs.get("realtime_factor"):
        parts.append(f'<span class="stat"><b>{rs["realtime_factor"]}x</b><span>realtime</span></span>')
    if rs.get("peak_gb"):
        parts.append(f'<span class="stat"><b>{rs["peak_gb"]} GB</b><span>peak memory</span></span>')
    if rs.get("clips_failed"):
        parts.append(f'<span class="stat"><b>{rs["clips_failed"]}</b><span>clips skipped</span></span>')
    parts.append("</div>")

    # dedicated TennisError 7-tap error rows (when manifest / QA / rows present)
    te_mode = is_tenniserror_session(session)
    if te_mode:
        parts.append(_render_tenniserror_section(out_dir, session))

    # timeline (skip empty shell only for pure TennisError sessions with no VLM clips)
    clips_all = [c for c in session.get("clips", []) if isinstance(c, dict)]
    if clips_all or not te_mode:
        parts.append('<div class="panel"><h2 style="margin-top:0">Session timeline</h2>')
        parts.append('<div class="muted" style="font-size:13px;margin-bottom:8px">Rally blocks below; stroke ticks above, colored by worst flag (red high / amber medium).</div>')
        parts.append(_timeline_svg(session, activity))
        parts.append("</div>")

    # the flagship analyses, same renderers as the live app (deferred import:
    # webui imports from this module at load time)
    from .webui import _contact_quality_panel, _error_matrix_panel, _serve_return_panel
    cq = (session.get("contact_quality") or {}).get("summary") or {}
    if cq.get("strokes_measured"):
        parts.append(_contact_quality_panel(cq))
    sr = session.get("serve_return") or {}
    counts = sr.get("counts") or {}
    if isinstance(counts, dict) and any(v for v in counts.values() if isinstance(v, (int, float))):
        parts.append(_serve_return_panel(sr))
    em = session.get("error_matrix") or {}
    if em.get("court_detected") and em.get("players"):
        parts.append(_error_matrix_panel(em))

    # deep-dive coaching moments (slow-mo + biomechanics + cards), when present
    deep = [m for m in (session.get("moments") or []) if isinstance(m, dict)]
    if deep:
        parts.append("<h2>Coaching moments</h2>")
        for m in deep:
            parts.append(_deep_moment_html(out_dir, m))

    # flagged moments (fallback gallery when no deep dives exist)
    moments = [] if deep else _collect_flag_moments(out_dir, session)
    if moments:
        parts.append('<h2>Flagged moments</h2><div class="mgrid">')
        for m in moments:
            color = _SEV_COLOR.get(m["severity"], "#8a8f98")
            img = f'<img src="{m["img"]}" alt="frame">' if m["img"] else '<div style="aspect-ratio:16/9;background:#000"></div>'
            parts.append(
                f'<div class="mcard">{img}<div class="mbody">'
                f'<span class="chip" style="background:{color}">{html.escape(m["severity"])}</span> '
                f'<span class="mcode">{html.escape(m["code"])}</span>'
                f'<div class="mev">{html.escape(m["stroke"])} ({html.escape(m["player"])}) @ t={m["t_s"]:.1f}s</div>'
                f'<div class="mev">{html.escape(m["evidence"])}</div>'
                f'</div></div>'
            )
        parts.append("</div>")

    # per-clip cards: rallies with errors/flags first, the rest collapsed so a
    # 150-rally match stays scannable (and the file stays small - thumbnails
    # are embedded only for the noteworthy rallies)
    def _clip_card(c: dict, with_thumbs: bool = True) -> str:
        a = c.get("analysis", {})
        out = ['<div class="panel">',
               f'<b>Clip {c.get("index", "?")}</b> <span class="muted">{a.get("start_s", 0):.1f}-{a.get("end_s", 0):.1f}s - '
               f'{len(a.get("strokes", []))} strokes - confidence {html.escape(str(a.get("confidence", "")))}</span>']
        if a.get("rally_summary"):
            out.append(f'<p style="margin:8px 0">{html.escape(a["rally_summary"])}</p>')
        if with_thumbs:
            frames = _clip_frames(out_dir, c)
            thumbs = frames[:: max(1, len(frames) // 4)][:4] if frames else []
            if thumbs:
                out.append('<div class="grid">')
                for t in thumbs:
                    uri = _img_data_uri(t)
                    if uri:
                        out.append(f'<img class="thumb" src="{uri}" alt="frame">')
                out.append("</div>")
        out.append("</div>")
        return "".join(out)

    def _noteworthy(c: dict) -> bool:
        for s in (c.get("analysis") or {}).get("strokes", []):
            if not isinstance(s, dict):
                continue
            if s.get("technique_flags") or s.get("tactical_flags") \
                    or s.get("outcome") in ("net", "out_long", "out_wide"):
                return True
        return False

    clips_all = [c for c in session.get("clips", []) if isinstance(c, dict)]
    ok_clips = [c for c in clips_all if c.get("status", "ok") == "ok"]
    skipped = [c for c in clips_all if c not in ok_clips]
    active = [c for c in ok_clips if (c.get("analysis") or {}).get("strokes")]
    quiet = [c for c in ok_clips if c not in active]
    notable = [c for c in active if _noteworthy(c)] or active[:8]
    routine = [c for c in active if c not in notable]

    if clips_all or not te_mode:
        parts.append("<h2>Rallies</h2>")
        if len(notable) < len(active):
            parts.append(f'<div class="muted" style="font-size:13px;margin-bottom:8px">'
                         f'{len(notable)} of {len(ok_clips)} rallies carry errors or flags - shown first.</div>')
        parts.extend(_clip_card(c) for c in notable)
        if routine:
            parts.append(f'<details><summary>Show {len(routine)} more rallies (no flags or error outcomes)</summary>'
                         + "".join(_clip_card(c, with_thumbs=False) for c in routine) + "</details>")
        if quiet or skipped:
            lines = [f'<div class="muted" style="padding:2px 0">Clip {c.get("index", "?")} - '
                     f'{(c.get("analysis") or {}).get("start_s", 0):.1f}-'
                     f'{(c.get("analysis") or {}).get("end_s", 0):.1f}s - no strokes</div>'
                     for c in quiet]
            lines += [f'<div class="muted" style="padding:2px 0">Clip {c.get("index", "?")} - '
                      f'skipped ({html.escape(str(c.get("error", "")))})</div>' for c in skipped]
            parts.append(f'<details><summary>{len(quiet)} quiet clips (no strokes)'
                         f'{" - " + str(len(skipped)) + " skipped" if skipped else ""}</summary>'
                         f'<div class="panel" style="margin-top:8px">{"".join(lines)}</div></details>')

    # embedded markdown report
    md_path = out_dir / "session_report.md"
    if md_path.exists():
        parts.append('<div class="rep">')
        parts.append(_md_to_html(md_path.read_text()))
        parts.append("</div>")

    parts.append("</div>")
    return "<!-- courtside report -->\n" + "".join(parts)


def write_html_report(out_dir: Path, session: dict[str, Any]) -> Path:
    path = out_dir / "report.html"
    path.write_text(render_html(out_dir, session))
    return path

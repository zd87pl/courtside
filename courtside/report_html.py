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

    # timeline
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

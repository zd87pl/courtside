"""courtside-ui - a local SaaS-style web app over the courtside pipeline.

Serves a dashboard on 127.0.0.1: sessions overview, an analyze-from-browser
flow with live progress, and a rich per-session view (timeline, flagged
moments, coaching report). The "backend" is this laptop - the app binds to
localhost only and uploads nothing, which is the product story.

stdlib-only by design (http.server + threads + subprocess): no new deps, no
frameworks, works wherever the core package installs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from . import config
from .clips import (
    DEFAULT_POST_S, DEFAULT_PRE_S, MAX_WINDOW_S, ClipCache, ClipError,
    SourceMissingError, build_error_catalog, clamp_pad, clamp_range,
    compute_window, resolve_source_video, session_crop_box, session_duration,
)
from .fetch import gdrive_id, is_url, video_slug, ytdlp_available
from .webui import render_dashboard, render_run_page, render_session

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}


# ---------------- session discovery ----------------

@dataclass
class SessionRef:
    sid: str
    dir: Path
    doc: dict
    is_sample: bool = False

    @property
    def title(self) -> str:
        return self.doc.get("video") or self.dir.name


def _sid_for(path: Path) -> str:
    return hashlib.md5(str(path.resolve()).encode()).hexdigest()[:10]


def scan_sessions(roots: list[Path], max_depth: int = 2) -> dict[str, SessionRef]:
    """Find run directories (anything holding a session.json) under the roots."""
    found: dict[str, SessionRef] = {}

    def visit(d: Path, depth: int) -> None:
        sj = d / "session.json"
        if sj.is_file():
            try:
                doc = json.loads(sj.read_text())
            except (OSError, json.JSONDecodeError):
                return
            if isinstance(doc, list):  # legacy bare-list format (dict clips only)
                doc = {"clips": [{"index": i, "frame_dir": f"clip_{i:03d}",
                                  "status": "ok", "analysis": c}
                                 for i, c in enumerate(doc) if isinstance(c, dict)],
                       "video": d.name, "facts": {}, "run_stats": {}}
            if not isinstance(doc, dict):
                return  # scalar/null session.json: skip, don't poison every page
            is_sample = any(part == "examples" for part in d.parts)
            ref = SessionRef(sid=_sid_for(d), dir=d, doc=doc, is_sample=is_sample)
            found[ref.sid] = ref
            return  # a run dir doesn't nest more run dirs
        if depth >= max_depth:
            return
        try:
            children = sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith("."))
        except OSError:
            return
        for c in children:
            if c.name in {"node_modules", ".git", ".venv", "__pycache__"}:
                continue
            visit(c, depth + 1)

    for root in roots:
        if root.is_dir():
            visit(root, 0)
    return found


def discover_videos(roots: list[Path]) -> list[Path]:
    vids: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        try:
            for p in sorted(root.iterdir()):
                if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                    vids.append(p)
        except OSError:
            continue
    return vids


def safe_child(base: Path, rel: str) -> Path | None:
    """Resolve rel under base, refusing traversal outside it."""
    try:
        target = (base / rel).resolve()
        base_r = base.resolve()
    except OSError:
        return None
    if target == base_r or base_r in target.parents:
        return target
    return None


# ---------------- run manager ----------------

@dataclass
class Run:
    rid: str
    argv: list[str]
    out_dir: Path
    video: str
    started_at: float = field(default_factory=time.time)
    status: str = "running"  # running | done | failed | cancelled
    returncode: int | None = None
    cancelled: bool = False
    log: list[str] = field(default_factory=list)
    proc: subprocess.Popen | None = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def append(self, line: str) -> None:
        with self._lock:
            self.log.append(line.rstrip("\n"))
            if len(self.log) > 800:
                del self.log[: len(self.log) - 800]

    def tail(self, n: int = 400) -> list[str]:
        with self._lock:
            return self.log[-n:]


_PHASES = ["queued", "downloading", "segmenting", "extracting", "analyzing", "reporting", "done"]
_ANALYZE_RE = re.compile(r"\[(\d+)/(\d+)\]\s+analyzing")


def derive_progress(run: "Run") -> tuple[str, int]:
    """Infer a coarse phase + percentage from the child's log for the UI bar."""
    phase, pct = "queued", 4
    for line in run.tail(800):
        s = line.strip()
        if s.startswith("fetching") or s.startswith("[download]") or s.startswith("[youtube]"):
            phase, pct = "downloading", max(pct, 10)
        elif s.startswith("segments:") or "auto-segmentation" in s:
            phase, pct = "segmenting", max(pct, 24)
        elif re.match(r"clip \d+\s", s):
            phase, pct = "extracting", max(pct, 34)
        elif "analyzing clip" in s:
            m = _ANALYZE_RE.search(s)
            if m:
                i, n = int(m.group(1)), max(int(m.group(2)), 1)
                phase, pct = "analyzing", 40 + int(50 * (i - 1) / n)
        elif "generating session report" in s:
            phase, pct = "reporting", 93
    if run.status == "done":
        return "done", 100
    if run.status in ("failed", "cancelled"):
        return run.status, pct
    return phase, min(pct, 98)


class RunManager:
    """One analysis at a time - a laptop only fits one VLM anyway."""

    def __init__(self) -> None:
        self.runs: dict[str, Run] = {}
        self._lock = threading.Lock()

    def active(self) -> Run | None:
        with self._lock:
            for r in self.runs.values():
                if r.status == "running":
                    return r
        return None

    def start(self, argv: list[str], out_dir: Path, video: str) -> Run:
        with self._lock:
            for r in self.runs.values():
                if r.status == "running":
                    raise RuntimeError("an analysis is already running")
            rid = hashlib.md5(f"{time.time()}-{video}".encode()).hexdigest()[:8]
            run = Run(rid=rid, argv=argv, out_dir=out_dir, video=video)
            self.runs[rid] = run
        threading.Thread(target=self._work, args=(run,), daemon=True).start()
        return run

    def cancel(self, rid: str) -> bool:
        run = self.runs.get(rid)
        if not run or run.status != "running":
            return False
        run.cancelled = True
        run.append("cancelled by user")
        proc = run.proc
        if proc is not None:
            proc.terminate()
        return True

    def terminate_all(self) -> None:
        """Kill any live child on server shutdown (no orphaned analyses)."""
        for run in self.runs.values():
            if run.status == "running" and run.proc is not None:
                run.cancelled = True
                try:
                    run.proc.terminate()
                except OSError:
                    pass

    def _work(self, run: Run) -> None:
        run.append("$ " + " ".join(run.argv))
        try:
            # errors="replace": child tools (ffmpeg, yt-dlp, odd filenames) can
            # emit non-UTF-8 bytes; a strict decode would kill this thread and
            # leave the run stuck in "running" forever.
            proc = subprocess.Popen(run.argv, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True,
                                    errors="replace", bufsize=1)
            run.proc = proc
            assert proc.stdout is not None
            for line in proc.stdout:
                run.append(line)
            run.returncode = proc.wait()
        except Exception as e:  # noqa: BLE001 - any escape would wedge the manager
            run.append(f"runner error: {type(e).__name__}: {e}")
            if run.returncode is None:
                run.returncode = -1
        finally:
            if run.cancelled:
                run.status = "cancelled"
            else:
                run.status = "done" if run.returncode == 0 else "failed"


# ---------------- HTTP layer ----------------

class AppState:
    def __init__(self, roots: list[Path]):
        self.roots = roots
        self.runs = RunManager()
        self.clips = ClipCache()
        self._cache: tuple[float, dict[str, SessionRef]] | None = None
        self._cache_lock = threading.Lock()
        self._prewarm: dict[str, dict] = {}
        self._prewarm_lock = threading.Lock()

    def source_video_for(self, ref: SessionRef) -> Path | None:
        return resolve_source_video(ref.dir, ref.doc, self.roots)

    def prewarm_status(self, sid: str) -> dict:
        with self._prewarm_lock:
            st = self._prewarm.get(sid)
            return dict(st) if st else {"running": False, "done": 0, "total": 0, "failed": 0}

    def start_prewarm(
        self,
        ref: SessionRef,
        errors: list[dict],
        *,
        pre_s: float = DEFAULT_PRE_S,
        post_s: float = DEFAULT_POST_S,
        use_crop: bool = False,
    ) -> dict:
        source = self.source_video_for(ref)
        if source is None:
            raise SourceMissingError("Original source recording is not available on disk.")
        if not errors:
            return {"running": False, "done": 0, "total": 0, "failed": 0}

        with self._prewarm_lock:
            cur = self._prewarm.get(ref.sid)
            if cur and cur.get("running"):
                return dict(cur)
            st = {"running": True, "done": 0, "total": len(errors), "failed": 0}
            self._prewarm[ref.sid] = st

        crop = session_crop_box(ref.doc) if use_crop else None
        dur = session_duration(ref.doc)

        def _worker() -> None:
            try:
                for err in errors:
                    win = compute_window(
                        err["t_anchor"], pre_s=pre_s, post_s=post_s, video_duration_s=dur,
                    )
                    dest = self.clips.path_for_error(
                        ref.dir, err["id"], win["pre_s"], win["post_s"], crop=crop is not None,
                    )
                    try:
                        self.clips.get_or_cut(
                            dest, source, win["start_s"], win["end_s"], crop=crop,
                        )
                    except Exception:  # noqa: BLE001
                        with self._prewarm_lock:
                            st["failed"] += 1
                    finally:
                        with self._prewarm_lock:
                            st["done"] += 1
            finally:
                with self._prewarm_lock:
                    st["running"] = False

        threading.Thread(target=_worker, daemon=True).start()
        return dict(st)

    def _scan(self) -> dict[str, SessionRef]:
        found = scan_sessions(self.roots)
        # runs may write outside the scan roots (video anywhere on disk):
        # include their out_dirs so completed runs are always reachable
        extra = [r.out_dir for r in self.runs.runs.values()
                 if r.status == "done" and (r.out_dir / "session.json").is_file()]
        if extra:
            found.update(scan_sessions(extra, max_depth=0))
        return found

    def sessions(self, max_age_s: float = 1.5) -> dict[str, SessionRef]:
        """Discovered sessions, cached briefly so a page with N thumbnails
        doesn't trigger N filesystem rescans (each frame request resolves a
        session)."""
        with self._cache_lock:
            now = time.time()
            if self._cache and now - self._cache[0] < max_age_s:
                return self._cache[1]
            found = self._scan()
            self._cache = (now, found)
            return found

    def invalidate(self) -> None:
        with self._cache_lock:
            self._cache = None

    def videos(self) -> list[str]:
        return [str(v) for v in discover_videos(self.roots)]


# the only form fields the UI offers; anything else in a POST body is dropped.
# A raw server_url is still never accepted - the only cloud path is the
# explicit OpenRouter option below, clearly labeled in the UI, keyed by an env
# var on the server process (never by a form value).
ALLOWED_FORM_FIELDS = {"video", "model", "quick", "offline", "dry_run",
                       "use_openrouter", "cloud_model"}

OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_CLOUD_MODEL = "qwen/qwen3.8-27b"


def _analyze_argv(form: dict[str, str], out_dir: Path) -> list[str]:
    argv = [sys.executable, "-m", "courtside.analyze", "--out", str(out_dir)]
    model = form.get("model") or config.DEFAULT_MODEL_KEY
    argv += ["--model", model]
    if form.get("quick"):
        argv += ["--max-clips", "3"]
    if form.get("offline"):
        argv += ["--offline"]
    if form.get("dry_run"):
        argv += ["--dry-run"]
    if form.get("download_dir"):
        argv += ["--download-dir", form["download_dir"]]
    if form.get("server_url"):  # set internally only (OpenRouter path)
        argv += ["--server-url", form["server_url"],
                 "--server-model", form.get("server_model") or DEFAULT_CLOUD_MODEL]
    # "--" ends option parsing so a filename like "-weird.mp4" can't be
    # mistaken for a flag by the child's argparse
    argv += ["--", form["video"]]
    return argv


def recalibrate_session(sdir: Path, corners: list) -> dict:
    """Rebuild the court analyses from a manual 4-corner calibration.

    Uses only data already in session.json (measured contact strokes + stored
    clip analyses) - zero model calls, instant. Corner order: far-left,
    far-right, near-right, near-left of the DOUBLES court, source pixels."""
    from .court import build_error_matrix, build_serve_return_map, homography_from_corners

    doc = json.loads((sdir / "session.json").read_text())
    records = (doc.get("contact_quality") or {}).get("strokes") or []
    if not records:
        raise ValueError("This session has no measured strokes to place on the court.")
    H = homography_from_corners([tuple(map(float, c)) for c in corners])

    rank = {"low": 1, "medium": 2, "high": 3}
    flagged: set[float] = set()
    info: list[dict] = []
    for c in doc.get("clips") or []:
        for s in (c.get("analysis") or {}).get("strokes") or []:
            flags = (s.get("technique_flags") or []) + (s.get("tactical_flags") or [])
            if flags:
                flagged.add(float(s.get("t_s") or 0))
            sevs = [f.get("severity", "low") for f in flags if isinstance(f, dict)]
            info.append({"t_s": s.get("t_s"),
                         "outcome": s.get("outcome", "unknown"),
                         "received": s.get("received", "unknown"),
                         "max_severity": max(sevs, key=lambda v: rank.get(v, 0)) if sevs else ""})

    sr = build_serve_return_map(None, records, flagged, sdir / "serve_return.json", H=H)
    em = build_error_matrix(None, records, info, sdir / "error_matrix.json", H=H)
    (sdir / "court_manual.json").write_text(json.dumps({"corners_px": corners}))

    facts = doc.setdefault("facts", {})
    if any(sr["counts"].values()):
        doc["serve_return"] = sr
        facts["serve_return"] = {"counts": sr["counts"], "return_height": sr["return_height"]}
    if em.get("court_detected") and em.get("players"):
        doc["error_matrix"] = em
        n_err = sum(p["errors"] for p in em["players"].values())
        n_meas = sum(p["measured"] for p in em["players"].values())
        facts["error_matrix"] = {"worst_cells": em["worst_cells"][:3],
                                 "errors": n_err, "measured": n_meas}
    doc["court_calibration"] = "manual"
    (sdir / "session.json").write_text(json.dumps(doc, indent=2))

    ok = bool(em.get("court_detected") or (sr.get("court_detected") and sr.get("positions")))
    return {"ok": True, "court_detected": ok,
            "positions": len(sr.get("positions") or []) + len(em.get("positions") or []),
            "note": em.get("note") if not ok else ""}


def build_analysis_request(form: dict[str, str], roots: list[Path]) -> tuple[list[str], Path, str]:
    """Validate the analyze form and produce (argv, out_dir, display label).

    Raises ValueError with a user-facing message on bad input. Accepts either
    a local video path or a YouTube / yt-dlp-supported URL.
    """
    video = (form.get("video") or "").strip()
    if not video:
        raise ValueError("Choose a video, or enter a path or YouTube URL.")

    if form.get("use_openrouter"):
        import os
        if form.get("offline"):
            raise ValueError("Offline mode and the OpenRouter cloud backend are mutually exclusive.")
        if not (os.environ.get("OPENROUTER_API_KEY") or "").strip():
            raise ValueError("OpenRouter needs an API key: restart the app with "
                             "OPENROUTER_API_KEY=sk-or-... courtside-ui")
        form = dict(form, server_url=OPENROUTER_URL,
                    server_model=(form.get("cloud_model") or DEFAULT_CLOUD_MODEL).strip())

    if is_url(video):
        if form.get("offline"):
            raise ValueError("Offline mode can't download a URL - clear one or the other.")
        # Google Drive links download directly (stdlib) - no yt-dlp required
        if gdrive_id(video) is None and not ytdlp_available():
            raise ValueError("URL input needs yt-dlp: pip install 'courtside[youtube]' and restart.")
        workspace = roots[0] if roots else Path.cwd()
        out_dir = workspace / f"yt_{video_slug(video)}_courtside"
        form = dict(form, video=video, download_dir=str(workspace))
        return _analyze_argv(form, out_dir), out_dir, video

    vp = Path(video).expanduser()
    if not vp.is_file():
        raise ValueError(f"Video not found: {vp}")
    if vp.suffix.lower() not in VIDEO_EXTS:
        raise ValueError(f"Not a video file: {vp.name}")
    out_dir = vp.with_name(vp.stem + "_courtside")
    form = dict(form, video=str(vp))
    return _analyze_argv(form, out_dir), out_dir, vp.name


_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def parse_byte_range(header: str | None, total_size: int) -> tuple[int, int] | None:
    """Parse a single HTTP byte Range header into inclusive (start, end).

    Returns None when no Range header is present. Raises ValueError for an
    unsatisfiable or malformed single-range header so the caller can reply 416.
    """
    if not header:
        return None
    spec = header.strip()
    if "," in spec:
        # Multi-range requests are uncommon for <video>; fall back to full 200
        return None
    m = _RANGE_RE.match(spec)
    if not m or total_size <= 0:
        raise ValueError("invalid range")
    s_raw, e_raw = m.group(1), m.group(2)
    if not s_raw and not e_raw:
        raise ValueError("empty range")
    if not s_raw:
        suffix = int(e_raw)
        if suffix <= 0:
            raise ValueError("invalid suffix")
        start = max(0, total_size - suffix)
        end = total_size - 1
    else:
        start = int(s_raw)
        end = int(e_raw) if e_raw else total_size - 1
        if start >= total_size:
            raise ValueError("range start past EOF")
        end = min(end, total_size - 1)
        if end < start:
            raise ValueError("range end before start")
    return start, end


def make_handler(state: AppState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "courtside-ui"

        # ---- helpers ----
        def _send(self, body: bytes, ctype: str = "text/html; charset=utf-8",
                  code: int = 200, extra: dict[str, str] | None = None,
                  head_only: bool = False) -> None:
            self.send_response(code)
            # extra overrides the defaults (never emit a header twice)
            headers = {"Content-Type": ctype, "Content-Length": str(len(body)),
                       "Cache-Control": "no-store", **(extra or {})}
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            if not head_only:
                self.wfile.write(body)

        def _send_file(self, path: Path, ctype: str,
                       extra: dict[str, str] | None = None,
                       head_only: bool = False) -> None:
            """Stream a file with HTTP Range (206 Partial Content) support."""
            try:
                size = path.stat().st_size
            except OSError:
                return self._notfound()

            range_hdr = self.headers.get("Range")
            try:
                byte_range = parse_byte_range(range_hdr, size)
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            headers = {
                "Content-Type": ctype,
                "Accept-Ranges": "bytes",
                "Cache-Control": "max-age=3600",
                **(extra or {}),
            }
            if byte_range is not None:
                start, end = byte_range
                length = end - start + 1
                code = 206
                headers["Content-Range"] = f"bytes {start}-{end}/{size}"
                headers["Content-Length"] = str(length)
            else:
                start, length, code = 0, size, 200
                headers["Content-Length"] = str(size)

            self.send_response(code)
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            if head_only or length <= 0:
                return

            remaining = length
            with path.open("rb") as fh:
                if start:
                    fh.seek(start)
                while remaining > 0:
                    chunk = fh.read(min(65536, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)

        def _html(self, text: str, code: int = 200, head_only: bool = False) -> None:
            self._send(text.encode(), code=code, head_only=head_only)

        def _json(self, obj, code: int = 200, head_only: bool = False) -> None:
            self._send(json.dumps(obj).encode(), "application/json", code, head_only=head_only)

        def _redirect(self, loc: str) -> None:
            self._send(b"", code=303, extra={"Location": loc})

        def _notfound(self, head_only: bool = False) -> None:
            self._html("<h1>404</h1>", 404, head_only=head_only)

        def log_message(self, fmt, *args):  # quiet access log
            pass

        # ---- routes ----
        def do_HEAD(self) -> None:
            self._dispatch_get(head_only=True)

        def do_GET(self) -> None:
            self._dispatch_get(head_only=False)

        def _dispatch_get(self, *, head_only: bool) -> None:
            url = urlparse(self.path)
            parts = [unquote(p) for p in url.path.split("/") if p]
            query = parse_qs(url.query)
            try:
                if not parts:
                    return self._dashboard(head_only=head_only)
                if parts[0] == "session" and len(parts) == 2:
                    return self._session(parts[1], head_only=head_only)
                if parts[0] == "frames" and len(parts) >= 3:
                    return self._frame(parts[1], "/".join(parts[2:]), head_only=head_only)
                if parts[0] == "clips" and len(parts) == 3:
                    return self._clip(parts[1], parts[2], query, head_only=head_only)
                if parts[0] == "export" and len(parts) == 2:
                    return self._export(parts[1])
                if parts[0] == "run" and len(parts) == 2:
                    return self._run_page(parts[1])
                if parts[0] == "api" and len(parts) == 3 and parts[1] == "runs":
                    return self._run_status(parts[2])
                if parts[0] == "api" and parts[1:] == ["sessions"]:
                    return self._json([{"sid": s.sid, "title": s.title} for s in state.sessions().values()],
                                      head_only=head_only)
                if parts[0] == "api" and len(parts) == 4 and parts[1] == "sessions" and parts[3] == "errors":
                    return self._session_errors(parts[2], head_only=head_only)
                if parts[0] == "api" and len(parts) == 4 and parts[1] == "sessions" and parts[3] == "prewarm":
                    return self._json(state.prewarm_status(parts[2]), head_only=head_only)
                return self._notfound(head_only=head_only)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self) -> None:
            url = urlparse(self.path)
            parts = [unquote(p) for p in url.path.split("/") if p]
            if parts[:2] == ["api", "sessions"] and len(parts) == 4 and parts[3] == "prewarm":
                return self._prewarm(parts[2])
            if url.path.startswith("/cancel/"):
                rid = url.path[len("/cancel/"):]
                return self._json({"cancelled": state.runs.cancel(rid)})
            if url.path.startswith("/calibrate/"):
                sid = unquote(url.path[len("/calibrate/"):])
                ref = state.sessions(max_age_s=0).get(sid)
                if not ref:
                    return self._notfound()
                try:
                    length = int(self.headers.get("Content-Length") or 0)
                    data = json.loads(self.rfile.read(min(max(length, 0), 1 << 16)) or b"{}")
                    corners = data.get("corners")
                    if (not isinstance(corners, list) or len(corners) != 4
                            or not all(isinstance(c, (list, tuple)) and len(c) == 2
                                       and all(isinstance(v, (int, float))
                                               and math.isfinite(v) and 0 <= v < 1e5 for v in c)
                                       for c in corners)):
                        raise ValueError("calibration needs 4 [x, y] pixel corners")
                    result = recalibrate_session(ref.dir, corners)
                except (ValueError, KeyError, json.JSONDecodeError) as e:
                    return self._json({"ok": False, "error": str(e)}, 400)
                state.invalidate()
                return self._json(result)
            if url.path != "/analyze":
                return self._notfound()
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return self._html(render_dashboard(state, error="Malformed request."), 400)
            raw = self.rfile.read(min(max(length, 0), 1 << 20)).decode(errors="replace")
            form = {k: v[0] for k, v in parse_qs(raw).items() if k in ALLOWED_FORM_FIELDS}
            try:
                argv, out_dir, label = build_analysis_request(form, state.roots)
            except ValueError as e:
                return self._html(render_dashboard(state, error=str(e)), 400)
            try:
                run = state.runs.start(argv, out_dir, label)
            except RuntimeError as e:
                return self._html(render_dashboard(state, error=str(e)), 409)
            return self._redirect(f"/run/{run.rid}")

        # ---- views ----
        def _dashboard(self, head_only: bool = False) -> None:
            self._html(render_dashboard(state), head_only=head_only)

        def _session(self, sid: str, head_only: bool = False) -> None:
            ref = state.sessions(max_age_s=0).get(sid)  # fresh: navigation target
            if not ref:
                return self._notfound(head_only=head_only)
            source_ok = state.source_video_for(ref) is not None
            self._html(render_session(ref, source_available=source_ok), head_only=head_only)

        _MEDIA_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                        ".png": "image/png", ".mp4": "video/mp4"}

        def _frame(self, sid: str, rel: str, head_only: bool = False) -> None:
            ref = state.sessions().get(sid)
            if not ref:
                return self._notfound(head_only=head_only)
            target = safe_child(ref.dir, rel)
            if target is None or not target.is_file():
                return self._notfound(head_only=head_only)
            ctype = self._MEDIA_TYPES.get(target.suffix.lower())
            if ctype is None:
                return self._notfound(head_only=head_only)
            self._send_file(target, ctype, extra={"Cache-Control": "max-age=3600"}, head_only=head_only)

        def _clip(self, sid: str, name: str, query: dict[str, list[str]],
                  head_only: bool = False) -> None:
            """Serve a short error clip (lazy cut-and-cache + HTTP 206 Range)."""
            ref = state.sessions().get(sid)
            if not ref or not name.endswith(".mp4"):
                return self._notfound(head_only=head_only)

            def _q(key: str, default: str | None = None) -> str | None:
                vals = query.get(key)
                return vals[0] if vals else default

            use_crop = _q("crop") in ("1", "true", "yes")
            crop_box = session_crop_box(ref.doc) if use_crop else None
            dur = session_duration(ref.doc)
            source = state.source_video_for(ref)
            stem = name[:-4]

            try:
                if stem == "window":
                    start_raw, end_raw, t_raw = _q("start"), _q("end"), _q("t")
                    if start_raw is not None and end_raw is not None:
                        start_s, end_s = clamp_range(float(start_raw), float(end_raw), dur)
                    elif t_raw is not None:
                        pre = clamp_pad(_q("pre"), DEFAULT_PRE_S)
                        post = clamp_pad(_q("post"), DEFAULT_POST_S)
                        win = compute_window(float(t_raw), pre_s=pre, post_s=post, video_duration_s=dur)
                        start_s, end_s = win["start_s"], win["end_s"]
                    else:
                        return self._json({"error": "Specify ?t=<sec> or ?start=<sec>&end=<sec>."}, 400,
                                          head_only=head_only)
                    dest = state.clips.path_for_window(ref.dir, start_s, end_s, crop=crop_box is not None)
                else:
                    errors = build_error_catalog(ref.doc)
                    err = next((e for e in errors if e["id"] == stem), None)
                    if err is None:
                        return self._json({"error": f"Unknown error id: {stem}"}, 404, head_only=head_only)
                    mode = _q("mode")
                    if mode == "rally":
                        r0, r1 = float(err["rally_start_s"]), float(err["rally_end_s"])
                        if r1 - r0 > MAX_WINDOW_S:
                            half = MAX_WINDOW_S / 2.0
                            r0 = max(r0, err["t_anchor"] - half)
                            r1 = min(r1, r0 + MAX_WINDOW_S)
                        start_s, end_s = clamp_range(r0, r1, dur)
                        dest = state.clips.path_for_window(ref.dir, start_s, end_s, crop=crop_box is not None)
                    else:
                        pre = clamp_pad(_q("pre"), DEFAULT_PRE_S)
                        post = clamp_pad(_q("post"), DEFAULT_POST_S)
                        win = compute_window(err["t_anchor"], pre_s=pre, post_s=post, video_duration_s=dur)
                        start_s, end_s = win["start_s"], win["end_s"]
                        dest = state.clips.path_for_error(
                            ref.dir, stem, win["pre_s"], win["post_s"], crop=crop_box is not None,
                        )

                clip_path = state.clips.get_or_cut(dest, source, start_s, end_s, crop=crop_box)
            except ValueError:
                return self._json({"error": "Invalid numeric parameter."}, 400, head_only=head_only)
            except SourceMissingError:
                return self._json(
                    {
                        "error": "source_video_missing",
                        "expected": ref.doc.get("video"),
                        "detail": f"Original recording '{ref.doc.get('video') or ''}' was not found in workspace.",
                    },
                    404,
                    head_only=head_only,
                )
            except ClipError as e:
                return self._json({"error": str(e)}, 500, head_only=head_only)

            extra = {"Cache-Control": "max-age=86400"}
            if _q("download") in ("1", "true"):
                safe_dl = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{Path(ref.title).stem}_{stem}.mp4")
                extra["Content-Disposition"] = f'attachment; filename="{safe_dl}"'
            self._send_file(clip_path, "video/mp4", extra=extra, head_only=head_only)

        def _session_errors(self, sid: str, head_only: bool = False) -> None:
            ref = state.sessions(max_age_s=0).get(sid)
            if not ref:
                return self._notfound(head_only=head_only)
            errors = build_error_catalog(ref.doc)
            cached = sorted(state.clips.list_cached_names(ref.dir))
            self._json({
                "sid": sid,
                "video": ref.doc.get("video"),
                "duration_s": session_duration(ref.doc),
                "source_available": state.source_video_for(ref) is not None,
                "crop_available": session_crop_box(ref.doc) is not None,
                "cached_count": len(cached),
                "prewarm": state.prewarm_status(sid),
                "errors": errors,
            }, head_only=head_only)

        def _prewarm(self, sid: str) -> None:
            ref = state.sessions(max_age_s=0).get(sid)
            if not ref:
                return self._notfound()
            try:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(max(length, 0), 1 << 16)) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("JSON object expected")
            except (ValueError, json.JSONDecodeError):
                return self._json({"error": "Invalid JSON body."}, 400)

            pre = clamp_pad(body.get("pre"), DEFAULT_PRE_S)
            post = clamp_pad(body.get("post"), DEFAULT_POST_S)
            use_crop = bool(body.get("crop"))
            all_errors = build_error_catalog(ref.doc)
            ids = body.get("ids")
            if isinstance(ids, list) and ids:
                wanted = {str(x) for x in ids[:8]}
                target_errors = [e for e in all_errors if e["id"] in wanted]
                # Lightweight prefetch for 1-8 upcoming errors: don't block main prewarm tracker
                source = state.source_video_for(ref)
                if source is None:
                    return self._json({"error": "source_video_missing"}, 404)
                crop = session_crop_box(ref.doc) if use_crop else None
                dur = session_duration(ref.doc)

                def _prefetch() -> None:
                    for err in target_errors:
                        win = compute_window(err["t_anchor"], pre_s=pre, post_s=post, video_duration_s=dur)
                        dest = state.clips.path_for_error(
                            ref.dir, err["id"], win["pre_s"], win["post_s"], crop=crop is not None,
                        )
                        try:
                            state.clips.get_or_cut(dest, source, win["start_s"], win["end_s"], crop=crop)
                        except Exception:  # noqa: BLE001
                            pass

                threading.Thread(target=_prefetch, daemon=True).start()
                return self._json({"queued": [e["id"] for e in target_errors]}, 202)

            try:
                status = state.start_prewarm(ref, all_errors, pre_s=pre, post_s=post, use_crop=use_crop)
            except SourceMissingError:
                return self._json({"error": "source_video_missing"}, 404)
            return self._json(status, 202)

        def _export(self, sid: str) -> None:
            """Regenerate + serve the self-contained report.html for sharing."""
            ref = state.sessions(max_age_s=0).get(sid)
            if not ref:
                return self._notfound()
            from .report_html import render_html
            self._send(render_html(ref.dir, ref.doc).encode(),
                       extra={"Content-Disposition": 'attachment; filename="courtside_report.html"'})

        def _run_page(self, rid: str) -> None:
            run = state.runs.runs.get(rid)
            if not run:
                return self._notfound()
            self._html(render_run_page(run))

        def _run_status(self, rid: str) -> None:
            run = state.runs.runs.get(rid)
            if not run:
                return self._json({"error": "unknown run"}, 404)
            # only link a session when THIS run produced one: a dry run leaves
            # no session.json, and a stale file from an earlier run shouldn't
            # count either - require it newer than the run start
            sid = None
            if run.status == "done":
                sj = run.out_dir / "session.json"
                try:
                    if sj.is_file() and sj.stat().st_mtime >= run.started_at - 1:
                        sid = _sid_for(run.out_dir)
                except OSError:
                    pass
            phase, pct = derive_progress(run)
            self._json({
                "rid": run.rid, "status": run.status, "returncode": run.returncode,
                "elapsed_s": round(time.time() - run.started_at, 1),
                "phase": phase, "pct": pct,
                "log": run.tail(), "session": sid, "video": run.video,
            })

    return Handler


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="courtside-ui", description=__doc__)
    p.add_argument("--root", type=Path, action="append", default=None,
                   help="workspace dir(s) to scan for videos and runs (default: cwd)")
    p.add_argument("--port", type=int, default=8799)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args(argv)

    roots = args.root or [Path.cwd()]
    # always include the bundled sample if we can find it (repo checkout)
    for cand in [Path.cwd() / "examples", Path(__file__).resolve().parent.parent / "examples"]:
        if cand.is_dir() and cand not in roots:
            roots.append(cand)

    state = AppState(roots)
    try:
        httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    except OSError as e:
        print(f"could not start on port {args.port}: {e}\n"
              f"another courtside-ui may be running - try:  courtside-ui --port {args.port + 1}")
        return 1
    url = f"http://127.0.0.1:{args.port}"
    print(f"courtside-ui serving {url}  (roots: {', '.join(str(r) for r in roots)})")
    print("local only - nothing leaves this machine. Ctrl+C to stop.")
    if not args.no_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping - terminating any running analysis ...")
    finally:
        state.runs.terminate_all()
    return 0


if __name__ == "__main__":
    sys.exit(main())

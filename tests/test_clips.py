"""Error catalog, lazy clip cutting, Range streaming, and clickable report UI."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from courtside.analyze import main as analyze_main
from courtside.clips import (
    ClipCache, build_error_catalog, clamp_range, compute_window,
    match_error_for_time, resolve_source_video,
)
from courtside.report_html import _md_to_html
from courtside.webapp import AppState, make_handler, parse_byte_range
from courtside.webui import render_session


def _call_handler(handler_cls, method: str, path: str,
                  headers: dict[str, str] | None = None,
                  body: bytes = b"") -> tuple[int, dict[str, str], bytes]:
    """Invoke a BaseHTTPRequestHandler subclass directly over in-memory buffers."""
    hdrs = {"Host": "127.0.0.1", **(headers or {})}
    if body:
        hdrs.setdefault("Content-Length", str(len(body)))
    head = f"{method} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
    raw_in = head.encode() + body

    class _FakeSock:
        def __init__(self, data: bytes) -> None:
            self._r = io.BytesIO(data)
            self._w = io.BytesIO()

        def makefile(self, mode: str, *_args, **_kwargs):
            return self._r if "r" in mode else self._w

        def sendall(self, data: bytes) -> None:
            self._w.write(data)

        def close(self) -> None:
            pass

    sock = _FakeSock(raw_in)
    handler_cls(sock, ("127.0.0.1", 0), None)
    raw_out = sock._w.getvalue()
    head_bytes, _, resp_body = raw_out.partition(b"\r\n\r\n")
    lines = head_bytes.decode("iso-8859-1").split("\r\n")
    status = int(lines[0].split(" ", 2)[1])
    resp_headers: dict[str, str] = {}
    for ln in lines[1:]:
        if ":" in ln:
            k, v = ln.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return status, resp_headers, resp_body


def _sample_doc(video: str = "match.mp4") -> dict:
    return {
        "courtside_version": "0.1.0",
        "video": video,
        "video_duration_s": 12.0,
        "model": "test-model",
        "backend": "local",
        "on_device": True,
        "settings": {"crop": [10, 10, 280, 160]},
        "created_at": "2026-08-01T00:00:00+00:00",
        "run_stats": {
            "total_tokens": 1000, "total_wall_s": 5.0, "video_duration_s": 12.0,
            "realtime_factor": 2.4, "cloud_equiv_usd": 0.01, "on_device_usd": 0.0,
            "bytes_uploaded": 0, "clips_ok": 1, "clips_failed": 0,
        },
        "facts": {
            "total_strokes": 4, "clips_analyzed": 1,
            "player_split": {"near": 3, "far": 1, "unknown": 0},
            "top_technique_flags": {"poor_balance": 1, "contact_point_late": 1},
            "top_tactical_flags": {"poor_recovery_position": 1},
        },
        "clips": [{
            "index": 0,
            "frame_dir": "clip_000",
            "fps_used": 4.0,
            "status": "ok",
            "analysis": {
                "start_s": 1.0,
                "end_s": 11.0,
                "confidence": "high",
                "rally_summary": "Baseline rally ending in a net error.",
                "notes": "",
                "strokes": [
                    {
                        "t_s": 1.2, "player": "near", "stroke": "serve",
                        "outcome": "in_play", "received": "easy",
                        "technique_flags": [], "tactical_flags": [],
                    },
                    {
                        "t_s": 5.0, "player": "near", "stroke": "forehand",
                        "outcome": "in_play", "received": "difficult",
                        "technique_flags": [
                            {"code": "contact_point_late", "severity": "medium", "evidence": "late hit"},
                            {"code": "poor_balance", "severity": "high", "evidence": "off balance"},
                        ],
                        "tactical_flags": [
                            {"code": "poor_recovery_position", "severity": "medium", "evidence": "stuck wide"},
                        ],
                    },
                    {
                        "t_s": 8.4, "player": "far", "stroke": "backhand",
                        "outcome": "net", "received": "normal",
                        "technique_flags": [], "tactical_flags": [],
                    },
                    {
                        "t_s": 10.5, "player": "near", "stroke": "forehand",
                        "outcome": "in_play", "received": "normal",
                        "technique_flags": [], "tactical_flags": [],
                    },
                ],
            },
        }],
        "moments": [{
            "index": 0,
            "t_s": 5.0,
            "contact_t_s": 4.8,
            "stroke": "forehand",
            "player": "near",
            "code": "poor_balance",
            "severity": "high",
            "kind": "technique",
            "evidence": "off balance",
            "assets": {"slowmo": "moments/moment_00_slowmo.mp4"},
        }],
        "contact_quality": {
            "summary": {"strokes_measured": 2, "pct_ideal": 50},
            "strokes": [
                {"t_s": 5.0, "player": "near", "stroke": "forehand",
                 "contact": {"zone": "shoulder_to_head", "quality": "poor"}},
                {"t_s": 10.5, "player": "near", "stroke": "forehand",
                 "contact": {"zone": "below_knee", "quality": "poor"}},
            ],
        },
        "error_matrix": {
            "court_detected": True,
            "zones": {"1": "net", "2": "mid-court", "3": "no-man's land", "4": "baseline", "5": "back"},
            "runways": ["C-L", "B-L", "A", "B-R", "C-R"],
            "players": {"near": {"measured": 2, "errors": 2, "cells": {
                "z5:B-R": {"measured": 2, "errors": 2, "net": 0, "out_long": 0,
                           "out_wide": 0, "flagged": 1, "poor_contact": 2},
            }}},
            "worst_cells": [{"player": "near", "cell": "z5:B-R", "errors": 2, "measured": 2}],
            "positions": [
                {"t_s": 5.0, "player": "near", "stroke": "forehand",
                 "x_m": 8.0, "y_m": 24.0, "cell": "z5:B-R", "zone_number": 5,
                 "runway": "B-R", "causes": ["flag", "poor_contact"]},
            ],
        },
    }


def test_build_error_catalog_groups_flags_outcomes_and_poor_contact():
    doc = _sample_doc()
    errors = build_error_catalog(doc)
    # Clean serve at t=1.2s excluded; 3 error strokes included:
    # t=5.0s (3 flags + poor contact + moment + cell), t=8.4s (unforced net), t=10.5s (poor contact only)
    assert len(errors) == 3
    assert [e["id"] for e in errors] == ["c000_s01", "c000_s02", "c000_s03"]

    e0 = errors[0]
    assert e0["t_s"] == 5.0
    assert e0["t_anchor"] == 4.8  # refined from moment.contact_t_s
    assert e0["severity"] == "high"
    assert len(e0["flags"]) == 3
    assert e0["flags"][0]["code"] == "poor_balance"  # highest severity first
    assert e0["court_cell"] == "z5:B-R"
    assert e0["moment_index"] == 0
    assert e0["moment_assets"]["slowmo"] == "moments/moment_00_slowmo.mp4"
    assert e0["default_window"]["start_s"] == 1.8
    assert e0["default_window"]["end_s"] == 7.8
    assert e0["default_window"]["marker_offset_s"] == 3.0

    e1 = errors[1]
    assert e1["outcome"] == "net"
    assert e1["unforced"] is True
    assert e1["severity"] == "high"
    assert e1["primary_code"] == "net"

    e2 = errors[2]
    assert e2["causes"] == ["poor_contact"]
    assert e2["primary_code"] == "poor_contact"
    assert e2["default_window"]["end_s"] == 12.0  # clamped to video_duration_s

    assert match_error_for_time(errors, 5.1)["id"] == "c000_s01"
    assert match_error_for_time(errors, 4.85)["id"] == "c000_s01"
    assert match_error_for_time(errors, 2.0) is None


def test_compute_window_and_clamp_range_boundaries():
    w0 = compute_window(1.2, pre_s=3.0, post_s=3.0, video_duration_s=60.0)
    assert w0["start_s"] == 0.0
    assert w0["end_s"] == 4.2
    assert w0["marker_offset_s"] == 1.2

    s, e = clamp_range(10.0, 999.0, video_duration_s=500.0)
    assert s == 10.0 and e == 40.0  # capped to MAX_WINDOW_S (30s)


def test_resolve_source_video_fallback_chain(tmp_path):
    sibling = tmp_path / "match.mp4"
    sibling.write_bytes(b"fake")
    sdir = tmp_path / "match_courtside"
    sdir.mkdir()
    doc = {"video": "match.mp4"}
    assert resolve_source_video(sdir, doc) == sibling.resolve()

    # Portion file inside session_dir wins over sibling
    portion = sdir / "match.mp4"
    portion.write_bytes(b"portion")
    assert resolve_source_video(sdir, doc) == portion.resolve()
    portion.unlink()

    # Different directory found via roots (yt_*_courtside layout)
    other_dir = tmp_path / "sub" / "yt_abc_courtside"
    other_dir.mkdir(parents=True)
    assert resolve_source_video(other_dir, doc, roots=[tmp_path]) == sibling.resolve()

    # Non-video files are refused even if listed in source_video
    secret = tmp_path / "secret.txt"
    secret.write_text("no")
    assert resolve_source_video(other_dir, {"video": "missing.mp4", "source_video": str(secret)}) is None


def test_parse_byte_range():
    assert parse_byte_range(None, 1000) is None
    assert parse_byte_range("bytes=0-99", 1000) == (0, 99)
    assert parse_byte_range("bytes=100-", 1000) == (100, 999)
    assert parse_byte_range("bytes=-50", 1000) == (950, 999)
    assert parse_byte_range("bytes=900-5000", 1000) == (900, 999)
    for bad in ("bytes=1000-1005", "bytes=50-10", "bytes=-", "items=0-10", "bytes=-0"):
        with pytest.raises(ValueError):
            parse_byte_range(bad, 1000)


def test_md_timestamp_linking():
    md = "- t=143.05s (forehand)\n- Cluster at t=2232\u20132238s and t=10-15s."
    plain = _md_to_html(md)
    assert "t=143.05s" in plain and "<button" not in plain

    seen = []

    def linker(t0, t1, raw):
        seen.append((t0, t1, raw))
        return f'<button data-t="{t0}">{raw}</button>'

    linked = _md_to_html(md, ts_linker=linker)
    assert len(seen) == 3
    assert seen[0][0] == 143.05 and seen[0][1] is None
    assert seen[1][:2] == (2232.0, 2238.0)
    assert seen[2][:2] == (10.0, 15.0)
    assert '<button data-t="143.05">t=143.05s</button>' in linked


def _make_synthetic_video(path: Path, duration_s: int = 12) -> None:
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=duration={duration_s}:size=320x180:rate=24",
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration_s}",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest",
        str(path),
    ], check=True)


def test_http_clip_serving_range_and_ui_end_to_end(tmp_path):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe required for clip extraction test")

    vid = tmp_path / "match.mp4"
    _make_synthetic_video(vid, duration_s=12)

    sdir = tmp_path / "match_courtside"
    (sdir / "clip_000").mkdir(parents=True)
    (sdir / "clip_000" / "frame_0001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    doc = _sample_doc("match.mp4")
    (sdir / "session.json").write_text(json.dumps(doc))
    (sdir / "session_report.md").write_text(
        "# Session Analysis\n## Technique Themes\n- t=5.0s (poor_balance)\n- Cluster t=4\u20139s\n"
    )

    state = AppState([tmp_path])
    ref = next(iter(state.sessions().values()))
    html_page = render_session(ref, source_available=True)
    assert "Errors to review" in html_page
    assert 'data-error-id="c000_s01"' in html_page
    assert 'data-play-start="4.00" data-play-end="9.00"' in html_page
    assert 'data-cell-key="z5:B-R"' in html_page
    assert 'id="cs-clip-backdrop"' in html_page

    handler_cls = make_handler(state)

    # 1) Errors JSON API
    status, _hdrs, raw = _call_handler(handler_cls, "GET", f"/api/sessions/{ref.sid}/errors")
    body = json.loads(raw)
    assert status == 200
    assert body["source_available"] is True
    assert len(body["errors"]) == 3

    # 2) First click cuts and caches the error clip
    status, hdrs, mp4 = _call_handler(handler_cls, "GET", f"/clips/{ref.sid}/c000_s01.mp4?pre=2&post=2")
    assert status == 200
    assert hdrs["content-type"] == "video/mp4"
    assert hdrs["accept-ranges"] == "bytes"
    assert len(mp4) > 1000
    cached_file = ClipCache.path_for_error(sdir, "c000_s01", 2.0, 2.0)
    assert cached_file.is_file() and cached_file.stat().st_size == len(mp4)

    # Verify actual cut clip duration with ffprobe (~4s, NOT full 12s!)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(cached_file)],
        capture_output=True, text=True, check=True,
    )
    clip_dur = float(probe.stdout.strip())
    assert 3.5 <= clip_dur <= 4.5

    # 3) HTTP Range (206 Partial Content) for Safari/Chrome seeking
    status, hdrs, part = _call_handler(
        handler_cls, "GET", f"/clips/{ref.sid}/c000_s01.mp4?pre=2&post=2",
        headers={"Range": "bytes=0-1023"},
    )
    assert status == 206
    assert len(part) == 1024
    assert hdrs["content-range"] == f"bytes 0-1023/{len(mp4)}"
    assert part == mp4[:1024]

    # 4) HEAD request returns headers with empty body
    status, hdrs, head_body = _call_handler(
        handler_cls, "HEAD", f"/clips/{ref.sid}/c000_s01.mp4?pre=2&post=2",
    )
    assert status == 200
    assert head_body == b""
    assert int(hdrs["content-length"]) == len(mp4)

    # 5) Invalid Range -> 416
    status, _hdrs, _ = _call_handler(
        handler_cls, "GET", f"/clips/{ref.sid}/c000_s01.mp4?pre=2&post=2",
        headers={"Range": f"bytes={len(mp4) + 50}-"},
    )
    assert status == 416

    # 6) Ad-hoc window clip for cited range t=4-9s
    status, _hdrs, w_bytes = _call_handler(
        handler_cls, "GET", f"/clips/{ref.sid}/window.mp4?start=4&end=8",
    )
    assert status == 200 and len(w_bytes) > 1000

    # 7) Full-rally mode and download header
    status, hdrs, r_bytes = _call_handler(
        handler_cls, "GET", f"/clips/{ref.sid}/c000_s01.mp4?mode=rally&download=1",
    )
    assert status == 200 and len(r_bytes) > 1000
    assert "attachment;" in hdrs.get("content-disposition", "")

    # 8) Unknown error ID -> 404
    status, _hdrs, _ = _call_handler(handler_cls, "GET", f"/clips/{ref.sid}/does_not_exist.mp4")
    assert status == 404

    # 9) Missing source video for an uncached error -> clear 404 JSON
    vid.unlink()
    status, _hdrs, raw_err = _call_handler(
        handler_cls, "GET", f"/clips/{ref.sid}/c000_s02.mp4?pre=2&post=2",
    )
    err_json = json.loads(raw_err)
    assert status == 404
    assert err_json["error"] == "source_video_missing"


def test_cli_clips_only_backfill(tmp_path):
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe required")
    vid = tmp_path / "match.mp4"
    _make_synthetic_video(vid, duration_s=12)
    sdir = tmp_path / "match_courtside"
    sdir.mkdir()
    (sdir / "session.json").write_text(json.dumps(_sample_doc("match.mp4")))

    rc = analyze_main(["--clips-only", str(sdir), "--clip-pre", "2", "--clip-post", "2"])
    assert rc == 0
    clips = sorted((sdir / "error_clips").glob("*.mp4"))
    assert len(clips) == 3

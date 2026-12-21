"""Tests for TennisError UI rendering, local webapp routes, QA persistence, and download gating."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from courtside.report_html import render_html
from courtside.tenniserror_schema import (
    CLIP_FLAG_REASONS,
    ChartedErrorInput,
    ChartedMatchManifest,
    ClipQARecord,
    TennisError7Tap,
    TrackedPlayerProfile,
    make_measured,
)
from courtside.webapp import AppState, _sid_for, make_handler
from courtside.webui import _clip_drawer_html, _errors_panel, render_session


def _sample_manifest(*, include_uncertain: bool = True) -> ChartedMatchManifest:
    player = TrackedPlayerProfile(
        player_id="p1",
        display_name="Alex",
        shirt_color="white",
        handedness="left",
        opponent_shirt_color="black",
        opponent_handedness="right",
    )
    taps_full = TennisError7Tap(
        ball_received=make_measured("difficult", source="manual_chart"),
        court_zone=make_measured(4, source="manual_chart"),
        runway=make_measured("B", source="manual_chart"),
        runway_side=make_measured("right", source="manual_chart"),
        wing=make_measured("FH", source="manual_chart"),
        strike_zone=make_measured(3, source="manual_chart"),
        return_of_serve=make_measured(False, source="manual_chart"),
        result=make_measured("long", source="manual_chart"),
    )
    taps_unc = TennisError7Tap(
        ball_received=make_measured(None, source="gpu_cv", reason="occluded_incoming"),
        court_zone=make_measured(3, source="manual_chart"),
        runway=make_measured("A", source="manual_chart"),
        wing=make_measured("BH", source="manual_chart"),
        strike_zone=make_measured(None, source="gpu_cv", reason="occluded_at_contact"),
        return_of_serve=make_measured(True, source="manual_chart"),
        result=make_measured(None, source="gpu_cv", reason="too_close_to_line_for_monocular_cv"),
    )
    errors = [
        ChartedErrorInput(
            error_id="e01",
            point_index=1,
            player_id="p1",
            t_contact_s=12.5,
            t_result_s=14.1,
            taps=taps_full,
        ),
        ChartedErrorInput(
            error_id="e02",
            point_index=2,
            player_id="p1",
            t_contact_s=28.0 if include_uncertain else 28.5,
            taps=taps_unc if include_uncertain else taps_full,
        ),
        ChartedErrorInput(
            error_id="e03",
            point_index=3,
            player_id="p1",
            t_contact_s=None,
            taps=taps_full,
        ),
    ]
    return ChartedMatchManifest(
        match_id="match_40_test",
        video_filename="match.mp4",
        tracked_player=player,
        expected_error_count=3,
        errors=errors,
    )


def _make_te_session(
    root: Path,
    *,
    name: str = "te_courtside",
    allow_clip_download: bool | None = None,
    with_evidence: bool = True,
    with_e01_clip: bool = True,
    with_e02_clip: bool = False,
    with_large_mp4: bool = False,
) -> tuple[Path, str]:
    sdir = root / name
    (sdir / "error_clips").mkdir(parents=True)
    if with_evidence:
        (sdir / "evidence_clips").mkdir(parents=True)

    manifest = _sample_manifest()
    (sdir / "error_clips" / "e01.jpg").write_bytes(b"\xff\xd8\xff\xe0thumb1\xff\xd9")
    if with_e01_clip:
        payload = (b"0123456789" * 300_000) if with_large_mp4 else b"0123456789"
        (sdir / "error_clips" / "e01.mp4").write_bytes(payload)
    if with_e02_clip:
        (sdir / "error_clips" / "e02.mp4").write_bytes(b"abcdefghij")
    if with_evidence:
        (sdir / "evidence_clips" / "e01.mp4").write_bytes(b"EVD0123456")

    qa_doc = {
        "schema_version": "tenniserror.v1",
        "match_id": manifest.match_id,
        "expected_error_count": manifest.expected_error_count,
        "entries": [
            {
                "error_id": "e01",
                "clip_relpath": "error_clips/e01.mp4" if with_e01_clip else None,
                "thumb_relpath": "error_clips/e01.jpg",
                "evidence_relpath": "evidence_clips/e01.mp4" if with_evidence else None,
                "qa": ClipQARecord(status="needs_review").model_dump(mode="json"),
            },
            {
                "error_id": "e02",
                "qa": ClipQARecord(
                    status="flagged",
                    reasons=["wrong_player", "result_not_visible"],
                    notes="Opponent in black shirt visible.",
                ).model_dump(mode="json"),
            },
            {
                "error_id": "e03",
                "qa": ClipQARecord(
                    status="flagged",
                    reasons=["timestamp_missing"],
                    notes="Missing timestamp in manifest.",
                ).model_dump(mode="json"),
            },
        ],
    }
    (sdir / "error_clips_qa.json").write_text(json.dumps(qa_doc, indent=2))
    (sdir / "chart_manifest.json").write_text(manifest.model_dump_json(indent=2))

    session_doc = {
        "courtside_version": "0.1.0",
        "mode": "chart_attach",
        "video": "match.mp4",
        "video_duration_s": 120.0,
        "model": "chart_attach",
        "backend": "local",
        "on_device": True,
        "created_at": "2026-12-21T00:00:00+00:00",
        "facts": {"total_strokes": 0, "clips_analyzed": 0, "player_split": {"near": 0, "far": 0}},
        "run_stats": {},
        "clips": [],
        "tenniserror_manifest": manifest.model_dump(mode="json"),
        "error_clips_qa": qa_doc,
    }
    if allow_clip_download is not None:
        session_doc["allow_clip_download"] = allow_clip_download

    (sdir / "session.json").write_text(json.dumps(session_doc, indent=2))
    return sdir, _sid_for(sdir)


def _make_vlm_session(root: Path, name: str = "vlm_courtside") -> tuple[Path, str]:
    sdir = root / name
    (sdir / "clip_000").mkdir(parents=True)
    (sdir / "clip_000" / "frame_0001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    doc = {
        "courtside_version": "0.1.0",
        "video": "vlm.mp4",
        "video_duration_s": 60.0,
        "model": "qwen",
        "backend": "local",
        "on_device": True,
        "created_at": "2026-12-21T00:00:00+00:00",
        "run_stats": {"total_tokens": 100, "total_wall_s": 2.0, "video_duration_s": 60.0,
                      "realtime_factor": 30.0, "cloud_equiv_usd": 0.01, "on_device_usd": 0.0,
                      "bytes_uploaded": 0, "clips_ok": 1, "clips_failed": 0, "peak_gb": 1.0},
        "facts": {"total_strokes": 1, "clips_analyzed": 1,
                  "player_split": {"near": 1, "far": 0, "unknown": 0},
                  "top_technique_flags": {"late_preparation": 1}, "top_tactical_flags": {}},
        "clips": [{"index": 0, "frame_dir": "clip_000", "fps_used": 4.0, "status": "ok",
                   "analysis": {"start_s": 5.0, "end_s": 12.0, "confidence": "high",
                                "rally_summary": "legacy rally", "notes": "",
                                "strokes": [{"t_s": 6.0, "player": "near", "stroke": "forehand",
                                             "technique_flags": [{"code": "late_preparation",
                                                                  "severity": "high", "evidence": "ev"}],
                                             "tactical_flags": []}]}}],
    }
    (sdir / "session.json").write_text(json.dumps(doc, indent=2))
    return sdir, _sid_for(sdir)


# ---------------- report_html.py tests ----------------

def test_report_html_tenniserror_table_uncertain_and_no_video_bloat(tmp_path):
    sdir, _ = _make_te_session(tmp_path, allow_clip_download=False, with_large_mp4=True)
    session = json.loads((sdir / "session.json").read_text())

    out = render_html(sdir, session)

    assert 'id="tenniserror-report"' in out
    assert "match_40_test" in out
    assert "3 / 3" in out
    # 7-tap values + derived Forced class
    assert "Difficult" in out
    assert "Forced" in out
    assert "FH" in out
    assert "BH" in out
    assert "Long" in out
    # Uncertain fields rendered explicitly (never coerced/imputed)
    assert out.count("Uncertain") >= 4
    # Thumbnail embedded as small JPEG data URI
    assert "data:image/jpeg;base64," in out
    # NO >2.5MB inline base64 MP4 bloat!
    assert "data:video/mp4;base64," not in out
    assert len(out) < 100_000
    # On-tap external video with preload="none"
    assert 'preload="none"' in out
    assert 'src="error_clips/e01.mp4"' in out
    # Clean / Marked evidence clip toggle markup
    assert "Clean clip" in out
    assert "Marked evidence" in out
    assert 'data-te-src="evidence_clips/e01.mp4"' in out
    # QA status badges
    assert "Needs review" in out
    assert "Flagged: wrong_player, result_not_visible" in out
    assert "Flagged: timestamp_missing" in out
    # Download button hidden when allow_clip_download=False
    assert "Download clip" not in out


def test_report_html_download_gate_true_shows_download_button(tmp_path):
    sdir, _ = _make_te_session(tmp_path, allow_clip_download=True)
    session = json.loads((sdir / "session.json").read_text())

    out = render_html(sdir, session)
    assert "Download clip" in out
    assert 'class="te-dl"' in out


def test_report_html_default_download_is_false_and_loads_disk_qa(tmp_path):
    sdir, _ = _make_te_session(tmp_path, allow_clip_download=None)
    session = json.loads((sdir / "session.json").read_text())
    session.pop("error_clips_qa", None)  # force loading from error_clips_qa.json on disk

    out = render_html(sdir, session)
    assert "Download clip" not in out
    assert "Flagged: wrong_player, result_not_visible" in out


def test_report_html_vlm_no_regression(tmp_path):
    sdir, _ = _make_vlm_session(tmp_path)
    session = json.loads((sdir / "session.json").read_text())
    out = render_html(sdir, session)
    assert "tenniserror-report" not in out
    assert "Session timeline" in out
    assert "late_preparation" in out
    assert "Rallies" in out
    assert "http://" not in out and "https://" not in out


def test_report_html_escapes_untrusted_qa_notes(tmp_path):
    sdir, _ = _make_te_session(tmp_path)
    session = json.loads((sdir / "session.json").read_text())
    session["error_clips_qa"]["entries"][1]["qa"]["notes"] = "<script>alert(1)</script>"
    out = render_html(sdir, session)
    assert "<script>alert(1)</script>" not in out
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in out


# ---------------- webui.py tests ----------------

def test_webui_tenniserror_panel_and_drawer(tmp_path):
    sdir, sid = _make_te_session(tmp_path, allow_clip_download=False)
    state = AppState([tmp_path])
    ref = state.sessions(max_age_s=0)[sid]

    page = render_session(ref)
    assert f"/thumbs/{sid}/e01.jpg" in page
    assert "Uncertain" in page
    assert "Needs review" in page
    assert "Flagged: wrong_player, result_not_visible" in page
    assert "data-qa-approve=" in page
    assert "data-qa-flag=" in page
    for reason in CLIP_FLAG_REASONS:
        assert f'value="{reason}"' in page
    # Clean / evidence toggle present in drawer
    assert 'id="cs-clip-view-toggle"' in page
    assert 'data-clip-view="clean"' in page
    assert 'data-clip-view="evidence"' in page
    # Download button hidden/disabled when allow_clip_download=False
    assert 'id="cs-clip-dl" style="display:none" aria-disabled="true"' in page

    # When download_allowed=True, download link is visible & enabled
    drawer_on = _clip_drawer_html(
        sid, ref.doc, [], source_available=False, crop_available=False, download_allowed=True,
    )
    assert 'id="cs-clip-dl" href="#"' in drawer_on
    assert 'aria-disabled="true"' not in drawer_on

    # Legacy _errors_panel() call signature stays backward compatible
    legacy_panel = _errors_panel(sid, [], source_available=False, video_name="v.mp4")
    assert "Errors to review" in legacy_panel


# ---------------- webapp.py HTTP route tests ----------------

def _start_server(root: Path):
    state = AppState([root])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def _http_get(url: str, headers: dict | None = None):
    req = urllib.request.Request(url, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _http_post_json(url: str, body: dict):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method="POST", headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_webapp_thumbs_evidence_range_and_traversal(tmp_path):
    sdir, sid = _make_te_session(tmp_path, allow_clip_download=False)
    (tmp_path / "secret.jpg").write_bytes(b"SECRET")
    (sdir / "secret.mp4").write_bytes(b"SECRET")

    srv, base = _start_server(tmp_path)
    try:
        # Thumbnail serves cleanly
        code, hdrs, body = _http_get(f"{base}/thumbs/{sid}/e01.jpg")
        assert code == 200
        assert hdrs["Content-Type"] == "image/jpeg"
        assert body == b"\xff\xd8\xff\xe0thumb1\xff\xd9"

        # Path traversal blocked on /thumbs/ and /evidence/
        for bad in ("..%2F..%2Fsecret.jpg", "..%2Fsecret.jpg", "sub%2Fe01.jpg"):
            code, _, _ = _http_get(f"{base}/thumbs/{sid}/{bad}")
            assert code == 404
        for bad in ("..%2Fsecret.mp4", "..%2F..%2Fsecret.mp4", "sub%2Fe01.mp4"):
            code, _, _ = _http_get(f"{base}/evidence/{sid}/{bad}")
            assert code == 404

        # Evidence clip serves with HTTP 206 Range support
        code, hdrs, body = _http_get(
            f"{base}/evidence/{sid}/e01.mp4", headers={"Range": "bytes=3-6"},
        )
        assert code == 206
        assert hdrs["Content-Range"] == "bytes 3-6/10"
        assert body == b"0123"

        # Pre-cut TennisError clip serves with HTTP 206 Range support
        code, hdrs, body = _http_get(
            f"{base}/clips/{sid}/e01.mp4", headers={"Range": "bytes=2-5"},
        )
        assert code == 206
        assert hdrs["Content-Range"] == "bytes 2-5/10"
        assert body == b"2345"

        # ?download=1 returns 403 when allow_clip_download=False
        code, _, raw = _http_get(f"{base}/clips/{sid}/e01.mp4?download=1")
        assert code == 403
        assert json.loads(raw)["error"] == "clip_download_disabled"

        code, _, raw = _http_get(f"{base}/evidence/{sid}/e01.mp4?download=1")
        assert code == 403
        assert json.loads(raw)["error"] == "clip_download_disabled"
    finally:
        srv.shutdown()
        srv.server_close()


def test_webapp_download_allowed_true_and_legacy_vlm_unchanged(tmp_path):
    _, te_sid = _make_te_session(tmp_path, name="te_dl", allow_clip_download=True)
    _, vlm_sid = _make_vlm_session(tmp_path, name="vlm_legacy")

    srv, base = _start_server(tmp_path)
    try:
        code, hdrs, body = _http_get(f"{base}/clips/{te_sid}/e01.mp4?download=1")
        assert code == 200
        assert "attachment" in hdrs.get("Content-Disposition", "")
        assert body == b"0123456789"

        code, hdrs, body = _http_get(f"{base}/evidence/{te_sid}/e01.mp4?download=1")
        assert code == 200
        assert "attachment" in hdrs.get("Content-Disposition", "")
        assert body == b"EVD0123456"

        # Legacy VLM session is NOT 403-blocked on ?download=1 (returns 404 unknown/source missing, not 403)
        code, _, _ = _http_get(f"{base}/clips/{vlm_sid}/window.mp4?t=6&download=1")
        assert code != 403
    finally:
        srv.shutdown()
        srv.server_close()


def test_webapp_tenniserror_api_and_qa_persistence(tmp_path):
    sdir, te_sid = _make_te_session(tmp_path, name="te_api", allow_clip_download=False)
    _, vlm_sid = _make_vlm_session(tmp_path, name="vlm_api")

    srv, base = _start_server(tmp_path)
    try:
        # GET /api/sessions/{sid}/tenniserror returns 404 for VLM session
        code, _, _ = _http_get(f"{base}/api/sessions/{vlm_sid}/tenniserror")
        assert code == 404

        # Returns summary/manifest/rows for TennisError session
        code, _, raw = _http_get(f"{base}/api/sessions/{te_sid}/tenniserror")
        assert code == 200
        data = json.loads(raw)
        assert data["match_id"] == "match_40_test"
        assert data["expected_error_count"] == 3
        assert data["download_allowed"] is False
        assert len(data["rows"]) == 3
        assert data["qa_summary"]["counts"]["needs_review"] == 1
        assert data["qa_summary"]["counts"]["flagged"] == 2

        # Validation: substituted=True rejected
        code, raw = _http_post_json(
            f"{base}/api/sessions/{te_sid}/qa/e01",
            {"status": "attached", "reasons": [], "substituted": True},
        )
        assert code == 400

        # Validation: flagged without reasons rejected
        code, raw = _http_post_json(
            f"{base}/api/sessions/{te_sid}/qa/e01",
            {"status": "flagged", "reasons": []},
        )
        assert code == 400

        # Validation: invalid reason code rejected
        code, raw = _http_post_json(
            f"{base}/api/sessions/{te_sid}/qa/e01",
            {"status": "flagged", "reasons": ["not_a_real_reason"]},
        )
        assert code == 400

        # Validation: cannot mark attached without clip file on disk (e02 has no mp4)
        code, raw = _http_post_json(
            f"{base}/api/sessions/{te_sid}/qa/e02",
            {"status": "attached", "reasons": []},
        )
        assert code == 400

        # Unknown error_id -> 404
        code, raw = _http_post_json(
            f"{base}/api/sessions/{te_sid}/qa/does_not_exist",
            {"status": "flagged", "reasons": ["other"]},
        )
        assert code == 404

        # Valid approve on e01 (clip file exists)
        code, raw = _http_post_json(
            f"{base}/api/sessions/{te_sid}/qa/e01",
            {"status": "attached", "reasons": [], "notes": "Verified shot & player", "reviewed_by": "qa_user"},
        )
        assert code == 200
        res = json.loads(raw)
        assert res["ok"] is True
        assert res["qa"]["status"] == "attached"
        assert res["qa"]["substituted"] is False
        assert res["expected_error_count"] == 3
        assert res["qa_summary"]["counts"]["attached"] == 1

        # Verify persisted atomically to both error_clips_qa.json and session.json
        qa_disk = json.loads((sdir / "error_clips_qa.json").read_text())
        assert qa_disk["expected_error_count"] == 3
        e01_qa = next(e for e in qa_disk["entries"] if e["error_id"] == "e01")["qa"]
        assert e01_qa["status"] == "attached"
        assert e01_qa["reviewed_by"] == "qa_user"
        assert e01_qa["substituted"] is False

        sess_disk = json.loads((sdir / "session.json").read_text())
        assert sess_disk["tenniserror_manifest"]["expected_error_count"] == 3
        e01_sess = next(e for e in sess_disk["error_clips_qa"]["entries"] if e["error_id"] == "e01")["qa"]
        assert e01_sess["status"] == "attached"

        # Valid flag update on e01
        code, raw = _http_post_json(
            f"{base}/api/sessions/{te_sid}/qa/e01",
            {"status": "flagged", "reasons": ["wrong_wing"], "notes": "Looks like BH", "reviewed_by": "qa_user"},
        )
        assert code == 200
        res2 = json.loads(raw)
        assert res2["qa"]["status"] == "flagged"
        assert res2["qa"]["reasons"] == ["wrong_wing"]
        assert res2["expected_error_count"] == 3
        assert res2["qa_summary"]["counts"]["flagged"] == 3
        assert res2["qa_summary"]["counts"]["attached"] == 0
    finally:
        srv.shutdown()
        srv.server_close()

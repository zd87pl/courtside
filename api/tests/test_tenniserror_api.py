"""TennisError API, worker, queue routing, QA, manifest, and migration tests.

Runs completely pure-Python (zero cv2/torch/ultralytics/numpy, zero live DB/S3).
"""

from __future__ import annotations

import json
import subprocess
import sys
import uuid
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from courtside.tenniserror_schema import (
    ChartedErrorInput,
    ChartedMatchManifest,
    TennisError7Tap,
    TrackedPlayerProfile,
    make_measured,
)
from courtside_api import auth, checkpoints, db, jobs, privacy, storage, worker
from courtside_api.app import ARTIFACT_NAMES, app
from courtside_api.config import settings
from courtside_api.models import ClipQAReviewRequest, JobOptions
from courtside_api.phases import PHASES, Progress

from .test_api import ACCOUNT, PRINCIPAL, make_row


# ---------------------------------------------------------------- helpers

def _sample_taps(*, result: str = "wide", wing: str = "BH") -> TennisError7Tap:
    return TennisError7Tap(
        ball_received=make_measured("normal", source="manual_chart"),
        court_zone=make_measured(3, source="manual_chart"),
        runway=make_measured("B", source="manual_chart"),
        wing=make_measured(wing, source="manual_chart"),
        strike_zone=make_measured(None, source="manual_chart", reason="occluded_at_contact"),
        return_of_serve=make_measured(False, source="manual_chart"),
        result=make_measured(result, source="manual_chart"),
    )


def _sample_manifest(*, expected_count: int = 2, error_ids: list[str] | None = None) -> dict:
    ids = error_ids or ["e001", "e002"]
    manifest = ChartedMatchManifest(
        match_id="match_test_40",
        video_filename="match.mp4",
        tracked_player=TrackedPlayerProfile(
            player_id="p1",
            player_name="Maddie",
            shirt_color="white",
            shorts_color="navy",
            headwear="white",
            handedness="left",
            match_date="2026-12-21",
            opponent_shirt_color="black",
            opponent_headwear="no hat",
            opponent_name="Elena",
            opponent_handedness="right",
        ),
        expected_error_count=expected_count,
        errors=[
            ChartedErrorInput(
                error_id=eid,
                player_id="p1",
                t_contact_s=10.0 + idx * 5.0,
                taps=_sample_taps(),
            )
            for idx, eid in enumerate(ids)
        ],
    )
    return manifest.model_dump(mode="json")


def _tenniserror_session(*, allow_clip_download: bool | None = False) -> dict:
    taps = _sample_taps().model_dump(mode="json")
    doc = {
        "video": "match.mp4",
        "video_duration_s": 120.0,
        "facts": {"clips_analyzed": 1, "total_strokes": 2, "outcomes": {"errors": 2}},
        "errors": [
            {
                "id": "e001",
                "t_s": 10.0,
                "t_anchor": 10.0,
                "rally_start_s": 8.0,
                "rally_end_s": 13.0,
                "player": "p1",
                "stroke": "backhand",
                "outcome": "out_wide",
                "received": "normal",
                "unforced": True,
                "severity": "high",
                "causes": ["out_wide"],
                "primary_code": "out_wide",
                "flags": [],
                "clip_relpath": "error_clips/e001.mp4",
                "thumbnail_relpath": "error_clips/e001.jpg",
                "thumbnail_offset_s": 2.0,
                "evidence_clip_relpath": "evidence_clips/e001.mp4",
                "qa_status": "needs_review",
                "qa_reasons": [],
                "qa_notes": "",
                "tenniserror_taps": taps,
                "default_window": {
                    "pre_s": 2.0, "post_s": 3.3, "start_s": 8.0, "end_s": 13.3,
                    "duration_s": 5.3, "marker_offset_s": 2.0,
                },
            },
            {
                "id": "e002",
                "t_s": 25.0,
                "t_anchor": 25.0,
                "rally_start_s": 23.0,
                "rally_end_s": 28.0,
                "player": "p1",
                "stroke": "forehand",
                "outcome": "net",
                "received": "difficult",
                "unforced": False,
                "severity": "medium",
                "causes": ["net"],
                "primary_code": "net",
                "flags": [],
                "qa_status": "flagged",
                "qa_reasons": ["timestamp_out_of_range"],
                "qa_notes": "Beyond end of video",
                "default_window": {
                    "pre_s": 2.0, "post_s": 2.4, "start_s": 23.0, "end_s": 27.4,
                    "duration_s": 4.4, "marker_offset_s": 2.0,
                },
            },
        ],
        "_error_clips": {
            "e001": {
                "relpath": "error_clips/e001.mp4",
                "size_bytes": 204800,
                "content_type": "video/mp4",
                "thumbnail_relpath": "error_clips/e001.jpg",
                "thumbnail_bytes": 24000,
                "thumbnail_offset_s": 2.0,
            },
        },
        "_evidence_clips": {
            "e001": {
                "relpath": "evidence_clips/e001.mp4",
                "size_bytes": 307200,
                "content_type": "video/mp4",
            },
        },
    }
    if allow_clip_download is not None:
        doc["allow_clip_download"] = allow_clip_download
    return doc


@pytest.fixture
def client(monkeypatch):
    app.dependency_overrides[auth.require_account] = lambda: PRINCIPAL
    monkeypatch.setattr(storage, "presign_put", lambda *a, **k: "https://bucket/put")
    monkeypatch.setattr(storage, "presign_get",
                        lambda key, ttl=None, filename=None: f"https://bucket/{key}" + (f"?dl={filename}" if filename else ""))
    monkeypatch.setattr(storage, "head", lambda key: {"size": 1024, "content_type": "video/mp4", "etag": "e1"})
    monkeypatch.setattr(jobs, "month_usage", lambda a: (0.0, 0))
    monkeypatch.setattr(jobs, "running_count", lambda a: 0)
    monkeypatch.setattr(jobs, "mark_uploaded", lambda j, a, s: make_row(id=j, video_bytes=s))
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


class _FakeCursor:
    def __init__(self, row=None, rows=None):
        self._row = row
        self._rows = rows or []

    def fetchone(self):
        return self._row

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, handler=None):
        self.calls: list[tuple[str, tuple]] = []
        self._handler = handler

    @contextmanager
    def transaction(self):
        yield self

    def execute(self, sql, params=()):
        self.calls.append((sql, params))
        if self._handler:
            return self._handler(sql, params)
        return _FakeCursor()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


# ----------------------------------------------------------- 1. pure python

def test_api_imports_without_heavy_cv_dependencies():
    code = (
        "import sys; sys.path.insert(0, 'api'); "
        "import courtside_api.app, courtside_api.worker, courtside.tenniserror_schema; "
        "bad = [m for m in ('cv2', 'torch', 'ultralytics', 'numpy') if m in sys.modules]; "
        "assert not bad, f'heavy deps imported: {bad}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr + proc.stdout


# ----------------------------------------------------------- 2. migration

def test_migration_004_tenniserror_sql_is_idempotent_and_valid():
    path = Path(__file__).resolve().parents[1] / "courtside_api" / "migrations" / "004_tenniserror.sql"
    assert path.is_file()
    stmts = db._statements(path.read_text())
    joined = " ".join(stmts)
    for col in ("job_type", "worker_kind", "retain_source_after_job"):
        assert f"ADD COLUMN IF NOT EXISTS {col}" in joined
    assert "CREATE INDEX IF NOT EXISTS jobs_queue_kind_idx ON jobs (worker_kind, queued_at)" in joined
    assert "WHERE status = 'queued' AND cancel_requested = false" in joined
    assert "CREATE TABLE IF NOT EXISTS clip_qa_reviews" in joined
    assert "CHECK (substituted = false)" in joined
    assert "clip_qa_reviews_job_clip_idx" in joined
    for stmt in stmts:
        assert not stmt.startswith("--")
        assert "IF NOT EXISTS" in stmt.upper()


# ----------------------------------------------------------- 3. config & models

def test_tenniserror_config_defaults(monkeypatch):
    for key in (
        "WORKER_KIND", "ENABLE_GPU_TRACKING", "ENABLE_VLM",
        "ALLOW_CLIP_DOWNLOAD_DEFAULT", "CLIP_CRF", "CLIP_PRE_SHOT_S",
        "CLIP_POST_RESULT_S", "CLIP_FLIGHT_FALLBACK_S",
        "RETAIN_SOURCE_AFTER_ANALYSIS", "ACCEPTANCE_GATE_MATCH_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    cfg = settings.__wrapped__()
    assert cfg.worker_kind == "cpu"
    assert cfg.enable_gpu_tracking is False
    assert cfg.enable_vlm is True
    assert cfg.allow_clip_download_default is False
    assert cfg.clip_crf == 18
    assert cfg.clip_pre_shot_s == 2.0
    assert cfg.clip_post_result_s == 1.5
    assert cfg.clip_flight_fallback_s == 1.8
    assert cfg.retain_source_after_analysis is False
    assert cfg.acceptance_gate_match_id is None


def test_job_options_chart_attach_and_gpu_track_argv():
    profile = TrackedPlayerProfile(player_id="p1", shirt_color="white", handedness="left")
    opts = JobOptions(
        job_type="chart_attach",
        full_quality=True,
        allow_clip_download=False,
        clip_pre_s=2.0,
        clip_post_result_s=1.5,
        clip_flight_s=1.8,
        retain_source_after_job=True,
        tracked_player=profile,
        manifest_key="manifests/a/b/chart_manifest.json",
    )
    argv = opts.to_argv("/w/match.mp4", "/w/out", "https://openrouter.ai/api/v1", "qwen/qwen3.8-27b",
                        manifest_path="/w/input/chart_manifest.json")
    assert "--attach-chart" in argv
    assert "--full-quality" in argv
    assert "--no-download" in argv
    assert "--tracked-shirt" in argv and "white" in argv
    assert "--tracked-hand" in argv and "left" in argv
    assert "--server-url" not in argv
    assert "--server-model" not in argv
    assert argv[-2:] == ["--", "/w/match.mp4"]

    gpu_argv = JobOptions(job_type="gpu_track", allow_clip_download=True).to_argv(
        "/w/match.mp4", "/w/out", "https://openrouter.ai/api/v1", "qwen/qwen3.8-27b"
    )
    assert "--gpu-track" in gpu_argv
    assert "--allow-download" in gpu_argv
    assert "--server-url" not in gpu_argv


def test_manifest_key_and_qa_request_validation():
    with pytest.raises(ValidationError):
        JobOptions(manifest_key="../etc/passwd")
    with pytest.raises(ValidationError):
        JobOptions(manifest_key="/abs/path.json")
    with pytest.raises(ValidationError):
        ClipQAReviewRequest(status="flagged", reasons=["wrong_player"], substituted=True)
    with pytest.raises(ValidationError):
        ClipQAReviewRequest(status="flagged", reasons=["not_a_real_reason"])
    ok = ClipQAReviewRequest(status="attached", reviewed_by="reviewer-1")
    assert ok.substituted is False


# ----------------------------------------------------------- 4. queue routing

def test_queue_routing_enqueue_and_claim_by_worker_kind(monkeypatch):
    assert jobs.worker_kind_for_job_type("vlm_analyze") == "cpu"
    assert jobs.worker_kind_for_job_type("chart_attach") == "cpu"
    assert jobs.worker_kind_for_job_type("gpu_track") == "gpu"

    captured_enqueue = []
    def enqueue_handler(sql, params):
        if "monthly_usd_cap" in sql:
            return _FakeCursor(row={"monthly_usd_cap": 100.0})
        if "SELECT" in sql and "FOR UPDATE" in sql:
            return _FakeCursor(row=make_row(status="awaiting_upload"))
        if "COUNT(*)" in sql:
            return _FakeCursor(row={"active": 0, "spent": 0})
        if "COALESCE(sum(" in sql:
            return _FakeCursor(row={"spent": 0})
        if "UPDATE jobs SET status = 'queued'" in sql:
            captured_enqueue.append((sql, params))
            return _FakeCursor(row=make_row(status="queued", job_type=params[3], worker_kind=params[4]))
        return _FakeCursor()

    monkeypatch.setattr(jobs.db, "conn", lambda: _FakeConn(enqueue_handler))
    monkeypatch.setattr(jobs.controls, "rate", lambda *a, **k: None)

    jobs.enqueue(uuid.uuid4(), ACCOUNT, {"job_type": "chart_attach", "retain_source_after_job": True}, None)
    assert captured_enqueue[-1][1][3] == "chart_attach"
    assert captured_enqueue[-1][1][4] == "cpu"
    assert captured_enqueue[-1][1][5] is True

    jobs.enqueue(uuid.uuid4(), ACCOUNT, {"job_type": "gpu_track"}, None)
    assert captured_enqueue[-1][1][3] == "gpu_track"
    assert captured_enqueue[-1][1][4] == "gpu"
    assert captured_enqueue[-1][1][5] is False

    claim_calls = []
    def claim_handler(sql, params):
        claim_calls.append((sql, params))
        return _FakeCursor(row=None)

    monkeypatch.setattr(jobs.db, "conn", lambda: _FakeConn(claim_handler))
    jobs.claim("cpu-w1")
    assert "worker_kind = %s" in claim_calls[-1][0]
    assert "FOR UPDATE SKIP LOCKED" in claim_calls[-1][0]
    assert claim_calls[-1][1][-1] == "cpu"

    jobs.claim("gpu-w1", worker_kind="gpu")
    assert claim_calls[-1][1][-1] == "gpu"


# ----------------------------------------------------------- 5. worker

def test_worker_main_skips_openrouter_check_for_gpu_or_no_vlm(monkeypatch, tmp_path):
    for wk, enable_vlm in (("gpu", True), ("cpu", False)):
        cfg = replace(worker.settings(), worker_kind=wk, enable_vlm=enable_vlm,
                      openrouter_api_key="", work_dir=str(tmp_path))
        monkeypatch.setattr(worker, "settings", lambda c=cfg: c)
        monkeypatch.setattr(worker.db, "bootstrap", lambda: None)
        monkeypatch.setattr(worker.db, "close", lambda: None)
        monkeypatch.setattr(worker.signal, "signal", lambda *a: None)
        worker._shutdown.set()
        try:
            assert worker.main() == 0
        finally:
            worker._shutdown.clear()


def test_worker_publish_uploads_thumbnails_evidence_manifest_qa_and_tracking(monkeypatch, tmp_path):
    job = make_row(status="running", worker_id="w", attempts=1, job_type="gpu_track")
    out = tmp_path / "out"
    (out / "error_clips").mkdir(parents=True)
    (out / "evidence_clips").mkdir(parents=True)
    (out / "tracking").mkdir(parents=True)
    (out / "error_clips" / "e001.mp4").write_bytes(b"mp4data")
    (out / "error_clips" / "e001.jpg").write_bytes(b"jpgdata")
    (out / "evidence_clips" / "e001.mp4").write_bytes(b"evdata")
    (out / "tracking" / "e001.json").write_text(json.dumps({"frames": []}))
    (out / "chart_manifest.json").write_text(json.dumps(_sample_manifest()))
    (out / "error_clips_qa.json").write_text(json.dumps({"entries": []}))
    (tmp_path / "secret.jpg").write_bytes(b"secret")

    doc = {
        "errors": [
            {
                "id": "e001",
                "clip_relpath": "error_clips/e001.mp4",
                "thumbnail_relpath": "error_clips/e001.jpg",
                "thumbnail_offset_s": 2.0,
                "evidence_clip_relpath": "evidence_clips/e001.mp4",
            },
            {
                "id": "evil",
                "thumbnail_relpath": "error_clips/../../secret.jpg",
            },
        ],
    }
    (out / "session.json").write_text(json.dumps(doc))

    uploaded = []
    monkeypatch.setattr(worker.storage, "upload",
                        lambda p, key, ctype, callback=None: uploaded.append((key, ctype)) or key)
    lease = worker.Lease(job)
    prefix, published = worker._publish(job, out, lease)
    keys = {k for k, _ in uploaded}
    assert f"{prefix}/chart_manifest.json" in keys
    assert f"{prefix}/error_clips_qa.json" in keys
    assert f"{prefix}/error_clips/e001.mp4" in keys
    assert f"{prefix}/error_clips/e001.jpg" in keys
    assert f"{prefix}/evidence_clips/e001.mp4" in keys
    assert f"{prefix}/tracking/e001.json" in keys
    assert not any("secret.jpg" in k for k in keys)
    assert published["_error_clips"]["e001"]["thumbnail_relpath"] == "error_clips/e001.jpg"
    assert published["_evidence_clips"]["e001"]["relpath"] == "evidence_clips/e001.mp4"
    assert published["_tracking_files"] == ["tracking/e001.json"]
    assert "thumbnail_relpath" not in published["errors"][1]


def test_worker_honors_retain_source_after_job(monkeypatch, tmp_path):
    cfg = replace(worker.settings(), work_dir=str(tmp_path), heartbeat_s=1.0,
                  delete_source_after_analysis=True, retain_source_after_analysis=False)
    monkeypatch.setattr(worker, "settings", lambda: cfg)
    monkeypatch.setattr(worker.billing, "summary", lambda *a: {"confirmed_usd": 0, "reserved_usd": 0})
    monkeypatch.setattr(worker.webhooks, "deliver", lambda *a: None)
    monkeypatch.setattr(worker.jobs, "heartbeat", lambda *a, **k: True)
    monkeypatch.setattr(worker.jobs, "finish", lambda *a, **kw: dict(job, **kw))

    doc = _tenniserror_session()
    def fake_pipeline(j, work, lease):
        out = work / "out"
        out.mkdir(parents=True, exist_ok=True)
        (out / "session.json").write_text(json.dumps(doc))
        (out / "error_clips_qa.json").write_text("{}")
        return 0, [], lease.progress

    deleted = []
    monkeypatch.setattr(worker, "_run_pipeline", fake_pipeline)
    monkeypatch.setattr(worker, "_publish", lambda *a: ("reports/a/b", doc))
    monkeypatch.setattr(worker.storage, "delete_prefix", lambda p: deleted.append(p))

    job = make_row(status="running", worker_id="w", attempts=1,
                   job_type="chart_attach", retain_source_after_job=True,
                   options={"job_type": "chart_attach", "retain_source_after_job": True})
    worker.process(job)
    assert deleted == []


# ----------------------------------------------------------- 6. checkpoints & phases & privacy

def test_checkpoints_allow_qa_and_tracking_and_reject_traversal(monkeypatch, tmp_path):
    out = tmp_path / "out"
    (out / "tracking").mkdir(parents=True)
    (out / "clip_001.json").write_text(json.dumps({"ok": True}))
    (out / "error_clips_qa.json").write_text(json.dumps({"entries": []}))
    (out / "tracking" / "e001.json").write_text(json.dumps({"obs": []}))
    (tmp_path / "checkpoint-context.json").write_text(json.dumps({"format": 1}))

    stored = {}
    class FakeS3:
        def put_object(self, Bucket, Key, Body, ContentType):
            stored[Key] = Body

        def get_object(self, Bucket, Key):
            class _Body:
                def read(self, n=-1): return stored[Key]
                def close(self): pass
            return {"Body": _Body()}

    monkeypatch.setattr(checkpoints.storage, "client", lambda: FakeS3())
    monkeypatch.setattr(checkpoints, "pipeline_hash", lambda: "hash1")
    monkeypatch.setenv("COURTSIDE_JOB_ID", str(uuid.uuid4()))
    monkeypatch.setenv("COURTSIDE_JOB_ATTEMPT", "1")
    monkeypatch.setenv("COURTSIDE_JOB_WORKER", "w1")
    saved_key = {}
    def handler(sql, params):
        if "SELECT account_id" in sql:
            return _FakeCursor(row={"account_id": ACCOUNT})
        if "UPDATE jobs SET checkpoint_key" in sql:
            saved_key["key"] = params[0]
        return _FakeCursor()
    monkeypatch.setattr(checkpoints.db, "conn", lambda: _FakeConn(handler))
    checkpoints.save(out)
    payload = json.loads(stored[saved_key["key"]])
    assert set(payload["files"].keys()) == {"clip_001.json", "error_clips_qa.json", "tracking/e001.json"}
    assert checkpoints._is_safe_checkpoint_name("tracking/../evil.json") is False
    assert checkpoints._is_safe_checkpoint_name("clip_001.json") is True


def test_phases_include_tenniserror_stages():
    for name in ("cutting_clips", "tracking_players", "tracking_ball", "qa_validation"):
        assert name in PHASES
    p = Progress()
    p.feed("cutting manifest clip 1/40")
    assert p.phase == "cutting_clips"
    p.feed("tracking players across frame window")
    assert p.phase == "tracking_players"
    p.feed("tracking ball trajectory")
    assert p.phase == "tracking_ball"
    p.feed("qa validation complete")
    assert p.phase == "qa_validation"


def test_privacy_sweep_respects_retain_source_after_job(monkeypatch):
    now = datetime.now(timezone.utc)
    jid_retain = uuid.uuid4()
    jid_delete = uuid.uuid4()
    purged = []
    monkeypatch.setattr(privacy.storage, "purge_prefix", lambda p: purged.append(p))
    rows_by_id = {
        jid_retain: {
            "id": jid_retain, "account_id": ACCOUNT, "status": "succeeded",
            "deletion_requested_at": None, "retain_source_after_job": True,
            "expires_at": now - timedelta(hours=1),
        },
        jid_delete: {
            "id": jid_delete, "account_id": ACCOUNT, "status": "succeeded",
            "deletion_requested_at": now, "retain_source_after_job": True,
            "expires_at": now - timedelta(hours=1),
        },
    }
    select_sqls = []
    def handler(sql, params):
        if "SELECT now() AS t" in sql:
            return _FakeCursor(row={"t": now})
        if "SELECT id FROM jobs WHERE" in sql:
            select_sqls.append(sql)
            return _FakeCursor(rows=[{"id": jid_retain}, {"id": jid_delete}])
        if "SELECT * FROM jobs WHERE id = %s" in sql:
            return _FakeCursor(row=rows_by_id[params[0]])
        return _FakeCursor()

    monkeypatch.setattr(privacy.db, "conn", lambda: _FakeConn(handler))
    done = privacy.sweep()
    assert "retain_source_after_job" in select_sqls[0]
    assert done == 1
    assert not any(str(jid_retain) in p for p in purged)
    assert any(p == f"uploads/{ACCOUNT}/{jid_delete}/" for p in purged)
    assert any(p == f"manifests/{ACCOUNT}/{jid_delete}/" for p in purged)
    assert any(p == f"reports/{ACCOUNT}/{jid_delete}/" for p in purged)


# ----------------------------------------------------------- 7. API routes

def test_oversized_upload_softens_message_for_full_quality_chart_attach(client):
    r = client.post("/v1/uploads", json={
        "filename": "match_4k.mov",
        "size_bytes": 99 * 1024**3,
        "full_quality": True,
        "job_type": "chart_attach",
    })
    assert r.status_code == 413
    detail = r.json()["detail"].lower()
    assert "do not downscale" in detail
    assert "720p" not in detail


def test_start_chart_attach_skips_model_allowlist_and_gpu_track_requires_flag(client, monkeypatch):
    row = make_row()
    monkeypatch.setattr(jobs, "get", lambda *a: row)
    captured = {}
    monkeypatch.setattr(jobs, "enqueue",
                        lambda j, a, o, w: captured.update(o) or make_row(id=j, status="queued", options=o))

    r = client.post(f"/v1/jobs/{row['id']}/start", json={"options": {"job_type": "chart_attach"}})
    assert r.status_code == 200
    assert captured["job_type"] == "chart_attach"
    assert captured["model"] is None
    assert captured["allow_clip_download"] is False

    r_gpu = client.post(f"/v1/jobs/{row['id']}/start", json={"options": {"job_type": "gpu_track"}})
    assert r_gpu.status_code == 422

    cfg = replace(settings(), enable_gpu_tracking=True)
    monkeypatch.setattr("courtside_api.app.settings", lambda: cfg)

    # Hard pre-charting gate: gpu_track without Singles Player Identification -> 422
    r_gpu_missing = client.post(f"/v1/jobs/{row['id']}/start", json={"options": {"job_type": "gpu_track"}})
    assert r_gpu_missing.status_code == 422
    detail = r_gpu_missing.json()["detail"]
    assert detail["code"] == "incomplete_player_identification"
    for field in ("player_name", "handedness", "shirt", "shorts", "headwear", "opponent.shirt", "opponent.headwear"):
        assert field in detail["missing_fields"]

    # Partial tracked_player (missing shorts, headwear, opponent.headwear) -> 422
    r_gpu_partial = client.post(f"/v1/jobs/{row['id']}/start", json={
        "options": {
            "job_type": "gpu_track",
            "tracked_player": {
                "player_id": "p1",
                "player_name": "Maddie",
                "shirt_color": "white",
                "handedness": "left",
                "opponent_shirt_color": "black",
            },
        }
    })
    assert r_gpu_partial.status_code == 422
    p_detail = r_gpu_partial.json()["detail"]
    assert p_detail["code"] == "incomplete_player_identification"
    assert set(p_detail["missing_fields"]) == {"shorts", "headwear", "opponent.headwear"}

    # Complete TEM Singles Player Identification -> 200 queued
    r_gpu_ok = client.post(f"/v1/jobs/{row['id']}/start", json={
        "options": {
            "job_type": "gpu_track",
            "player_identification": {
                "player_name": "Maddie",
                "handedness": "left",
                "shirt": "white",
                "shorts": "navy",
                "headwear": "no hat",
                "match_date": "2026-12-21",
                "opponent": {
                    "shirt": "black",
                    "headwear": "red",
                    "name": "Elena",
                },
            },
        }
    })
    assert r_gpu_ok.status_code == 200
    assert r_gpu_ok.json()["status"] == "queued"


def test_tenniserror_artifacts_thumbnail_evidence_and_download_gate(client, monkeypatch):
    assert {"chart_manifest.json", "error_clips_qa.json"} <= ARTIFACT_NAMES
    row = make_row(
        status="succeeded",
        report_prefix="reports/a/b/attempt-1",
        job_type="chart_attach",
        options={"job_type": "chart_attach", "allow_clip_download": False},
        session_json=_tenniserror_session(allow_clip_download=False),
    )
    monkeypatch.setattr(jobs, "get", lambda *a: row)

    # New report artifacts
    for art in ("chart_manifest.json", "error_clips_qa.json"):
        ra = client.get(f"/v1/jobs/{row['id']}/report/{art}", follow_redirects=False)
        assert ra.status_code == 307 and ra.headers["location"].endswith(f"/{art}")

    # Clip list exposes new optional fields
    body = client.get(f"/v1/jobs/{row['id']}/clips").json()
    assert body["total_errors"] == 2
    assert body["clips_available"] == 1
    c0, c1 = body["clips"]
    assert c0["thumbnail_url"].endswith("/error_clips/e001.jpg")
    assert c0["thumbnail_offset_s"] == 2.0
    assert c0["evidence_clip_url"].endswith("/evidence_clips/e001.mp4")
    assert c0["qa_status"] == "needs_review"
    assert c0["download_allowed"] is False
    assert c0["tenniserror_taps"]["strike_zone"]["value"] is None
    assert c0["tenniserror_taps"]["strike_zone"]["uncertain"] is True
    assert c1["qa_status"] == "flagged"
    assert c1["qa_reasons"] == ["timestamp_out_of_range"]

    # Thumbnail redirect
    rt = client.get(f"/v1/jobs/{row['id']}/clips/e001/thumbnail", follow_redirects=False)
    assert rt.status_code == 307 and rt.headers["location"].endswith("/error_clips/e001.jpg")
    assert client.get(f"/v1/jobs/{row['id']}/clips/e002/thumbnail").status_code == 404

    # Evidence redirect + download gate (403 when False)
    re = client.get(f"/v1/jobs/{row['id']}/clips/e001/evidence", follow_redirects=False)
    assert re.status_code == 307 and re.headers["location"].endswith("/evidence_clips/e001.mp4")
    assert client.get(f"/v1/jobs/{row['id']}/clips/e001/evidence?download=1").status_code == 403
    assert client.get(f"/v1/jobs/{row['id']}/clips/e001?download=1").status_code == 403

    # When allow_clip_download=True, ?download=1 redirects with attachment filename
    row_allow = dict(row, options={"job_type": "chart_attach", "allow_clip_download": True},
                     session_json=_tenniserror_session(allow_clip_download=True))
    monkeypatch.setattr(jobs, "get", lambda *a: row_allow)
    assert client.get(f"/v1/jobs/{row['id']}/clips/e001?download=1", follow_redirects=False).status_code == 307
    assert client.get(f"/v1/jobs/{row['id']}/clips/e001/evidence?download=1", follow_redirects=False).status_code == 307


def test_qa_review_endpoint_updates_without_substitution_or_count_change(client, monkeypatch):
    row = make_row(status="succeeded", report_prefix="reports/a/b",
                   session_json=_tenniserror_session(allow_clip_download=False))
    monkeypatch.setattr(jobs, "get", lambda *a: row)

    now = datetime.now(timezone.utc)
    recorded = []
    def fake_record(jid, aid, cid, *, status, reasons, notes="", reviewed_by=None):
        recorded.append((cid, status, reasons, notes, reviewed_by))
        return {
            "id": uuid.uuid4(), "job_id": jid, "clip_id": cid, "status": status,
            "reasons": reasons, "notes": notes, "reviewed_by": reviewed_by,
            "reviewed_at": now, "substituted": False,
        }
    monkeypatch.setattr(jobs, "record_clip_qa_review", fake_record)

    r = client.post(f"/v1/jobs/{row['id']}/clips/e001/qa", json={
        "status": "flagged",
        "reasons": ["wrong_player"],
        "notes": "Opponent shown",
        "reviewed_by": "ken",
    })
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "flagged"
    assert body["reasons"] == ["wrong_player"]
    assert body["substituted"] is False
    assert len(row["session_json"]["errors"]) == 2  # count untouched

    # Substitution structurally rejected
    assert client.post(f"/v1/jobs/{row['id']}/clips/e001/qa", json={
        "status": "attached", "substituted": True,
    }).status_code == 422

    # Unknown clip rejected
    assert client.post(f"/v1/jobs/{row['id']}/clips/does_not_exist/qa", json={
        "status": "attached",
    }).status_code == 404


def test_manifest_upload_and_expected_error_count_validation(client, monkeypatch):
    row = make_row(status="awaiting_upload")
    monkeypatch.setattr(jobs, "get", lambda *a: row)
    uploaded = {}
    class FakeS3:
        def put_object(self, Bucket, Key, Body, ContentType):
            uploaded[Key] = (Body, ContentType)
    monkeypatch.setattr(storage, "client", lambda: FakeS3())
    updated_opts = {}
    monkeypatch.setattr(jobs, "update_options",
                        lambda j, a, o: updated_opts.update(o) or make_row(id=j, options=o))

    # Valid manifest
    r = client.post(f"/v1/jobs/{row['id']}/manifest", json=_sample_manifest(expected_count=2))
    assert r.status_code == 200
    body = r.json()
    assert body["expected_error_count"] == 2 and body["errors_count"] == 2
    assert body["manifest_key"] in uploaded
    assert updated_opts["manifest_key"] == body["manifest_key"]

    # Mismatched expected_error_count rejected with 422
    r_bad = client.post(f"/v1/jobs/{row['id']}/manifest", json=_sample_manifest(expected_count=40))
    assert r_bad.status_code == 422
    assert "mismatch" in r_bad.json()["detail"].lower()

    # Duplicate error_id rejected with 422
    r_dup = client.post(f"/v1/jobs/{row['id']}/manifest",
                        json=_sample_manifest(expected_count=2, error_ids=["dup", "dup"]))
    assert r_dup.status_code == 422
    assert "duplicate" in r_dup.json()["detail"].lower()

    # Non-awaiting_upload job rejected with 409
    monkeypatch.setattr(jobs, "get", lambda *a: make_row(id=row["id"], status="running"))
    assert client.post(f"/v1/jobs/{row['id']}/manifest", json=_sample_manifest()).status_code == 409


def test_exported_openapi_json_matches_live_app():
    openapi_path = Path(__file__).resolve().parents[1] / "openapi.json"
    exported = json.loads(openapi_path.read_text())
    live = app.openapi()
    for p in (
        "/v1/jobs/{job_id}/clips/{clip_id}/thumbnail",
        "/v1/jobs/{job_id}/clips/{clip_id}/evidence",
        "/v1/jobs/{job_id}/clips/{clip_id}/qa",
        "/v1/jobs/{job_id}/manifest",
    ):
        assert p in exported["paths"]
        assert p in live["paths"]
    assert exported["paths"].keys() == live["paths"].keys()


def test_chart_attach_analyze_session_shape_round_trips_through_publish_and_api(client, monkeypatch, tmp_path):
    """Ensure API/worker consume the exact session.json shape emitted by courtside/analyze.py --attach-chart."""
    out = tmp_path / "out"
    (out / "error_clips").mkdir(parents=True)
    (out / "error_clips" / "err_01.mp4").write_bytes(b"mp4")
    (out / "error_clips" / "err_01.jpg").write_bytes(b"jpg")
    doc = {
        "mode": "chart_attach",
        "video": "match.mp4",
        "video_duration_s": 60.0,
        "allow_clip_download": False,
        "facts": {"expected_error_count": 1, "qa_summary": {"counts": {"needs_review": 1, "attached": 0}}},
        "tenniserror_rows": [
            {
                "error_id": "err_01",
                "id": "err_01",
                "player_id": "p1",
                "t_contact_s": 12.0,
                "start_s": 10.0,
                "end_s": 15.3,
                "duration_s": 5.3,
                "marker_offset_s": 2.0,
                "thumbnail_offset_s": 2.0,
                "clip_relpath": "error_clips/err_01.mp4",
                "thumbnail_relpath": "error_clips/err_01.jpg",
                "taps": _sample_taps().model_dump(mode="json"),
                "qa": {"status": "needs_review", "reasons": [], "notes": "", "substituted": False},
            }
        ],
    }
    (out / "session.json").write_text(json.dumps(doc))
    (out / "error_clips_qa.json").write_text(json.dumps({"entries": doc["tenniserror_rows"]}))
    monkeypatch.setattr(worker.storage, "upload", lambda *a, **k: "ok")
    job = make_row(status="running", worker_id="w", attempts=1, job_type="chart_attach")
    prefix, published = worker._publish(job, out, worker.Lease(job))
    assert published["_error_clips"]["err_01"]["relpath"] == "error_clips/err_01.mp4"
    assert published["_error_clips"]["err_01"]["thumbnail_relpath"] == "error_clips/err_01.jpg"

    done_row = make_row(
        id=job["id"], status="succeeded", report_prefix=prefix,
        job_type="chart_attach", options={"job_type": "chart_attach"},
        session_json=published,
    )
    monkeypatch.setattr(jobs, "get", lambda *a: done_row)
    body = client.get(f"/v1/jobs/{done_row['id']}/clips").json()
    assert body["total_errors"] == 1
    assert body["clips_available"] == 1
    clip = body["clips"][0]
    assert clip["id"] == "err_01"
    assert clip["player"] == "p1"
    assert clip["t_s"] == 12.0
    assert clip["window"]["marker_offset_s"] == 2.0
    assert clip["qa_status"] == "needs_review"
    assert clip["download_allowed"] is False
    assert clip["thumbnail_url"].endswith("/error_clips/err_01.jpg")
    assert client.get(f"/v1/jobs/{done_row['id']}/clips/err_01?download=1").status_code == 403


def test_manifest_upload_rejects_incomplete_singles_player_id(client, monkeypatch):
    row = make_row(status="awaiting_upload")
    monkeypatch.setattr(jobs, "get", lambda *a: row)

    bad_manifest = _sample_manifest(expected_count=2)
    bad_manifest["tracked_player"] = {
        "player_id": "p1",
        "shirt_color": "white",
        "handedness": "left",
    }
    r = client.post(f"/v1/jobs/{row['id']}/manifest", json=bad_manifest)
    assert r.status_code == 422
    detail = r.json()["detail"]
    assert detail["code"] == "incomplete_player_identification"
    assert set(detail["missing_fields"]) == {
        "player_name",
        "shorts",
        "headwear",
        "opponent.shirt",
        "opponent.headwear",
    }


def test_job_options_forwards_singles_player_identification_to_argv():
    from courtside.tenniserror_schema import OpponentIdentity, SinglesPlayerIdentification

    pid = SinglesPlayerIdentification(
        player_name="Maddie",
        handedness="left",
        shirt="white",
        shorts="navy",
        headwear="no hat",
        match_date="2026-12-21",
        opponent=OpponentIdentity(shirt="black", headwear="red", name="Elena"),
    )
    opts = JobOptions(job_type="gpu_track", player_identification=pid)
    argv = opts.to_argv("/w/match.mp4", "/w/out", "https://openrouter.ai/api/v1", "qwen/qwen3.8-27b")
    for flag, val in (
        ("--player-name", "Maddie"),
        ("--tracked-shirt", "white"),
        ("--player-shorts", "navy"),
        ("--player-headwear", "no hat"),
        ("--tracked-hand", "left"),
        ("--match-date", "2026-12-21"),
        ("--opponent-shirt", "black"),
        ("--opponent-headwear", "red"),
        ("--opponent-name", "Elena"),
    ):
        assert flag in argv and argv[argv.index(flag) + 1] == val

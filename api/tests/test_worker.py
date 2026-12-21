import json
import sys
import time
from dataclasses import replace

import pytest

from courtside_api import worker
from courtside_api.models import JobOptions
from .test_api import make_row


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    worker_settings = worker.settings()
    monkeypatch.setattr(worker, "settings", lambda: replace(
        worker_settings, work_dir=str(tmp_path), heartbeat_s=0.02, job_timeout_s=5))
    monkeypatch.setattr(worker.storage, "head", lambda *a: {"etag": "source"})
    monkeypatch.setattr(worker.checkpoints, "restore", lambda *a: None)
    monkeypatch.setattr(worker.billing, "summary", lambda *a: {"confirmed_usd": 0, "reserved_usd": 0})
    monkeypatch.setattr(worker.storage, "download", lambda key, dest, callback=None: None)
    monkeypatch.setattr(JobOptions, "to_argv", lambda *a: [
        sys.executable, "-c", "import time; time.sleep(0.5)", "--"])
    worker._shutdown.clear()
    yield tmp_path
    worker._shutdown.clear()


def test_silent_child_still_heartbeats(runtime, monkeypatch):
    beats = []
    monkeypatch.setattr(worker.jobs, "heartbeat", lambda *a, **kw: beats.append(kw) or True)
    job = make_row(status="running", worker_id="w", attempts=1)
    lease = worker.Lease(job)
    lease.thread.start()
    try:
        rc, _, _ = worker._run_pipeline(job, runtime, lease)
        assert rc == 0
        assert len(beats) >= 3
        assert beats[0]["worker_id"] == "w" and beats[0]["attempt"] == 1
    finally:
        lease.done.set()
        lease.thread.join()


@pytest.mark.parametrize("reason", ["timeout", "cancelled", "shutdown"])
def test_silent_child_is_interrupted(runtime, monkeypatch, reason):
    monkeypatch.setattr(JobOptions, "to_argv", lambda *a: [
        sys.executable, "-c", "import time; time.sleep(20)", "--"])
    lease = worker.Lease(make_row(worker_id="w", attempts=1))
    calls = 0
    original = lease.check
    def check(*a):
        nonlocal calls
        calls += 1
        if calls >= 3:
            if reason == "timeout":
                lease.deadline = 0
            elif reason == "shutdown":
                worker._shutdown.set()
            else:
                lease.reason = reason
        original()
    monkeypatch.setattr(lease, "check", check)
    started = time.monotonic()
    with pytest.raises(worker.JobStopped, match=reason):
        worker._run_pipeline(lease.job, runtime, lease)
    assert time.monotonic() - started < 4


def test_cleanup_failure_does_not_erase_success(runtime, monkeypatch):
    job = make_row(status="running", worker_id="w", attempts=1)
    doc = {"clips": [{"status": "ok"}, {"status": "failed"}], "facts": {}}
    def pipeline(job, work, lease):
        out = work / "out"
        out.mkdir()
        for name in ("session.json", "report.html", "session_report.md"):
            (out / name).write_text(json.dumps(doc))
        return 0, [], lease.progress
    results = []
    monkeypatch.setattr(worker, "_run_pipeline", pipeline)
    monkeypatch.setattr(worker, "_publish", lambda *a: ("reports/test", doc))
    monkeypatch.setattr(worker.jobs, "heartbeat", lambda *a, **k: True)
    monkeypatch.setattr(worker.jobs, "finish", lambda *a, **kw: results.append(kw) or dict(job, **kw))
    monkeypatch.setattr(worker.storage, "delete_prefix", lambda *a: (_ for _ in ()).throw(RuntimeError("S3 unavailable")))
    monkeypatch.setattr(worker.webhooks, "deliver", lambda *a: None)
    worker.process(job)
    assert len(results) == 1
    assert results[0]["status"] == "succeeded"
    assert results[0]["clips_total"] == 2 and results[0]["clips_done"] == 1


def test_missing_openrouter_key_fails_before_connecting_to_infrastructure(monkeypatch):
    config = replace(worker.settings(), openrouter_api_key="")
    monkeypatch.setattr(worker, "settings", lambda: config)
    def unexpected():
        pytest.fail("must reject a missing model key before bootstrapping the database")
    monkeypatch.setattr(worker.db, "bootstrap", unexpected)
    assert worker.main() == 2


def test_publish_uploads_valid_error_clips_and_rejects_traversal(monkeypatch, tmp_path):
    job = make_row(status="running", worker_id="w", attempts=1)
    out = tmp_path / "out"
    (out / "error_clips").mkdir(parents=True)
    clip_file = out / "error_clips" / "c001_s00_pre3.0_post3.0.mp4"
    clip_file.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"x" * 200)
    (tmp_path / "outside.mp4").write_bytes(b"secret")

    doc = {
        "video": "match.mp4",
        "facts": {},
        "clips": [],
        "errors": [
            {"id": "c001_s00", "t_s": 12.0, "clip_relpath": "error_clips/c001_s00_pre3.0_post3.0.mp4"},
            {"id": "evil", "t_s": 15.0, "clip_relpath": "error_clips/../../outside.mp4"},
            {"id": "missing", "t_s": 18.0, "clip_relpath": "error_clips/nope.mp4"},
        ],
    }
    (out / "session.json").write_text(json.dumps(doc))
    (out / "report.html").write_text("<html>ok</html>")
    (out / "session_report.md").write_text("# Report")

    uploaded = []
    monkeypatch.setattr(worker.storage, "upload",
                        lambda p, key, ctype, callback=None: uploaded.append((p.name, key, ctype)) or key)
    lease = worker.Lease(job)
    prefix, published = worker._publish(job, out, lease)

    assert any(key == f"{prefix}/error_clips/c001_s00_pre3.0_post3.0.mp4" and ctype == "video/mp4"
               for _, key, ctype in uploaded)
    assert not any("outside.mp4" in key for _, key, _ in uploaded)
    assert list(published["_error_clips"].keys()) == ["c001_s00"]
    assert published["_error_clips"]["c001_s00"]["size_bytes"] == clip_file.stat().st_size
    assert "clip_relpath" not in published["errors"][1]
    assert "clip_relpath" not in published["errors"][2]
    assert worker._summary_from_session(published)["error_clips"] == 1


@pytest.mark.parametrize("job_type", ["chart_attach", "gpu_track"])
def test_non_vlm_job_with_none_manifest_key_fails_fast_without_vlm(runtime, monkeypatch, job_type):
    def forbidden(*a, **kw):
        pytest.fail(f"{job_type} with manifest_key=None must fail before invoking storage or pipeline")

    monkeypatch.setattr(worker.storage, "head", forbidden)
    monkeypatch.setattr(worker.storage, "download", forbidden)
    monkeypatch.setattr(JobOptions, "to_argv", forbidden)
    monkeypatch.setattr(worker.subprocess, "Popen", forbidden)

    job = make_row(
        status="running",
        worker_id="w",
        attempts=1,
        job_type=job_type,
        options={"job_type": job_type, "manifest_key": None},
    )
    lease = worker.Lease(job)
    with pytest.raises(ValueError, match=rf"{job_type}.*manifest_key"):
        worker._run_pipeline(job, runtime, lease)


@pytest.mark.parametrize("job_type", ["chart_attach", "gpu_track"])
def test_process_records_failure_for_non_vlm_job_missing_manifest_key(runtime, monkeypatch, job_type):
    def forbidden(*a, **kw):
        pytest.fail(f"{job_type} without manifest_key must fail before invoking storage or pipeline")

    monkeypatch.setattr(worker.storage, "head", forbidden)
    monkeypatch.setattr(worker.storage, "download", forbidden)
    monkeypatch.setattr(JobOptions, "to_argv", forbidden)
    monkeypatch.setattr(worker.subprocess, "Popen", forbidden)
    monkeypatch.setattr(worker.jobs, "heartbeat", lambda *a, **k: True)
    monkeypatch.setattr(worker.webhooks, "deliver", lambda *a: None)

    results = []
    monkeypatch.setattr(worker.jobs, "finish", lambda *a, **kw: results.append(kw) or dict(job, **kw))

    job = make_row(
        status="running",
        worker_id="w",
        attempts=1,
        job_type=job_type,
        options={"job_type": job_type, "manifest_key": None},
    )
    worker.process(job)

    assert len(results) == 1
    assert results[0]["status"] == "failed"
    assert results[0]["phase"] == "failed"
    assert results[0]["error_code"] == "missing_manifest"
    assert job_type in results[0]["error"]
    assert "manifest_key" in results[0]["error"]


def test_row_job_type_without_options_manifest_key_fails_fast(runtime, monkeypatch):
    monkeypatch.setattr(worker.storage, "head", lambda *a: pytest.fail("must fail before storage.head"))
    monkeypatch.setattr(JobOptions, "to_argv", lambda *a, **kw: pytest.fail("must not enter VLM pipeline"))

    job = make_row(status="running", worker_id="w", attempts=1, job_type="chart_attach", options={})
    lease = worker.Lease(job)
    with pytest.raises(ValueError, match=r"chart_attach.*manifest_key"):
        worker._run_pipeline(job, runtime, lease)


def test_chart_attach_with_empty_manifest_key_fails_fast(runtime, monkeypatch):
    monkeypatch.setattr(worker.storage, "head", lambda *a: pytest.fail("must fail before storage.head"))
    monkeypatch.setattr(JobOptions, "to_argv", lambda *a, **kw: pytest.fail("must not enter VLM pipeline"))

    job = make_row(
        status="running",
        worker_id="w",
        attempts=1,
        job_type="chart_attach",
        options={"job_type": "chart_attach", "manifest_key": ""},
    )
    lease = worker.Lease(job)
    with pytest.raises(ValueError, match="manifest_key"):
        worker._run_pipeline(job, runtime, lease)

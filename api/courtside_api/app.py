"""FastAPI surface for the Courtside job API.

Video analysis runs asynchronously on a worker. Processing time depends on the
footage, model, and options; upload bytes go directly to object storage. The flow is:

    POST /v1/uploads              -> job id + presigned URL(s)
    PUT  <presigned url>          -> phone uploads straight to object storage
    POST /v1/uploads/{id}/complete -> finish multipart uploads only
    POST /v1/jobs/{id}/start      -> queued
    GET  /v1/jobs/{id}            -> poll phase/progress, or take the webhook
    GET  /v1/jobs/{id}/report     -> session facts + signed artifact URLs
    GET  /v1/jobs/{id}/clips      -> marked errors + signed MP4 replay clip URLs
    GET  /v1/jobs/{id}/clips/{clip_id} -> 307 redirect to one signed error clip

Interactive docs live at /docs.
"""

from __future__ import annotations

import logging
import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import FastAPI, Header, HTTPException, Query, Response, status, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from courtside.tenniserror_schema import (
    ChartedMatchManifest,
    PlayerIdentificationError,
    TennisError7Tap,
    validate_singles_player_identification,
)

from . import __version__, auth, db, jobs, storage
from .config import settings
from .models import (AttachManifestResponse, ClipQAReviewRequest, ClipQAReviewResponse,
                     CompleteUploadRequest, CreateAccountRequest, CreatedKey,
                     CreateUploadRequest, CreateUploadResponse, ErrorClip,
                     ErrorClipList, ErrorClipWindow, ErrorFlag, Job, JobList,
                     JobReport, JobSummary, LogResponse, PartUrl,
                     StartJobRequest, UsageResponse, UploadedPartsResponse,
                     DeletionStatus, JobExport, JobUsage)

log = logging.getLogger("courtside.api")

ARTIFACT_NAMES = {
    "report.html", "session.json", "session_report.md",
    "court_anchor.jpg", "chart_manifest.json", "error_clips_qa.json",
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(name)s %(message)s")
    db.bootstrap()
    log.info("courtside-api %s ready", __version__)
    yield
    db.close()


app = FastAPI(
    title="Courtside API",
    version=__version__,
    description=__doc__,
    lifespan=lifespan,
)

@app.exception_handler(jobs.AdmissionError)
async def admission_error(request: Request, exc: jobs.AdmissionError):
    from fastapi.responses import JSONResponse
    return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})


if settings().cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings().cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Courtside-User-Id"],
    )


# --------------------------------------------------------------- serializing

def _eta_s(row: dict) -> int | None:
    """Crude but honest: elapsed / fraction-done, minus elapsed.

    Progress is not linear in time (analysis dominates), so this is a hint for a
    progress label, not a promise. Below 8% there is nothing to extrapolate from.
    """
    if row["status"] != "running" or not row.get("started_at") or row["progress"] < 8:
        return None
    elapsed = (datetime.now(timezone.utc) - row["started_at"]).total_seconds()
    total = elapsed / (row["progress"] / 100.0)
    return max(0, int(total - elapsed))


_SEV_RANK = {"low": 1, "medium": 2, "high": 3}


def _error_clips_index(doc: dict) -> dict[str, dict]:
    """Authoritative map of clip_id -> {relpath, size_bytes, content_type, ...} in S3."""
    raw = doc.get("_error_clips")
    out: dict[str, dict] = {}
    if isinstance(raw, dict):
        for cid, meta in raw.items():
            if not isinstance(cid, str) or not isinstance(meta, dict):
                continue
            rel = meta.get("relpath")
            thumb_rel = meta.get("thumbnail_relpath")
            valid_mp4 = (isinstance(rel, str) and rel.startswith("error_clips/")
                         and rel.endswith(".mp4") and ".." not in rel)
            valid_thumb = (isinstance(thumb_rel, str) and thumb_rel.startswith("error_clips/")
                           and thumb_rel.endswith(".jpg") and ".." not in thumb_rel)
            if valid_mp4 or valid_thumb:
                entry = {
                    "relpath": rel if valid_mp4 else None,
                    "size_bytes": meta.get("size_bytes") if valid_mp4 else None,
                    "content_type": (meta.get("content_type") or "video/mp4") if valid_mp4 else None,
                }
                if valid_thumb:
                    entry["thumbnail_relpath"] = thumb_rel
                    entry["thumbnail_bytes"] = meta.get("thumbnail_bytes")
                if meta.get("thumbnail_offset_s") is not None:
                    entry["thumbnail_offset_s"] = meta.get("thumbnail_offset_s")
                out[cid] = entry
        return out
    # Fallback for session docs that carry clip_relpath directly on errors[] / tenniserror_rows[]
    for err in (doc.get("errors") or doc.get("tenniserror_rows") or doc.get("error_clips") or []):
        if not isinstance(err, dict):
            continue
        cid = err.get("id") or err.get("error_id")
        rel = err.get("clip_relpath")
        thumb_rel = err.get("thumbnail_relpath")
        valid_mp4 = (isinstance(rel, str) and rel.startswith("error_clips/")
                     and rel.endswith(".mp4") and ".." not in rel)
        valid_thumb = (isinstance(thumb_rel, str) and thumb_rel.startswith("error_clips/")
                       and thumb_rel.endswith(".jpg") and ".." not in thumb_rel)
        if isinstance(cid, str) and (valid_mp4 or valid_thumb):
            entry = {
                "relpath": rel if valid_mp4 else None,
                "size_bytes": err.get("clip_bytes") if valid_mp4 else None,
                "content_type": "video/mp4" if valid_mp4 else None,
            }
            if valid_thumb:
                entry["thumbnail_relpath"] = thumb_rel
            if err.get("thumbnail_offset_s") is not None:
                entry["thumbnail_offset_s"] = err.get("thumbnail_offset_s")
            out[cid] = entry
    return out


def _evidence_clips_index(doc: dict) -> dict[str, dict]:
    """Authoritative map of clip_id -> {relpath, size_bytes, content_type} for GPU evidence MP4s."""
    raw = doc.get("_evidence_clips")
    out: dict[str, dict] = {}
    if isinstance(raw, dict):
        for cid, meta in raw.items():
            if not isinstance(cid, str) or not isinstance(meta, dict):
                continue
            rel = meta.get("relpath")
            if (isinstance(rel, str) and rel.startswith("evidence_clips/")
                    and rel.endswith(".mp4") and ".." not in rel):
                out[cid] = {
                    "relpath": rel,
                    "size_bytes": meta.get("size_bytes"),
                    "content_type": meta.get("content_type") or "video/mp4",
                }
        return out
    for err in (doc.get("errors") or doc.get("tenniserror_rows") or doc.get("error_clips") or []):
        if not isinstance(err, dict):
            continue
        cid = err.get("id") or err.get("error_id")
        rel = err.get("evidence_clip_relpath")
        if (isinstance(cid, str) and isinstance(rel, str)
                and rel.startswith("evidence_clips/") and rel.endswith(".mp4") and ".." not in rel):
            out[cid] = {
                "relpath": rel,
                "size_bytes": err.get("evidence_clip_bytes"),
                "content_type": "video/mp4",
            }
    return out


def _download_allowed(row: dict) -> bool:
    opts = row.get("options")
    if isinstance(opts, dict) and opts.get("allow_clip_download") is not None:
        return bool(opts["allow_clip_download"])
    doc = row.get("session_json") or {}
    if isinstance(doc, dict) and doc.get("allow_clip_download") is not None:
        return bool(doc["allow_clip_download"])
    job_type = (row.get("job_type")
                or (opts.get("job_type") if isinstance(opts, dict) else None)
                or "vlm_analyze")
    if job_type == "vlm_analyze":
        return True
    return bool(settings().allow_clip_download_default)


_BAD_OUTCOMES = ("net", "out_long", "out_wide")


def _build_legacy_errors(doc: dict) -> list[dict]:
    """Pure-Python fallback for legacy session_json docs lacking an errors[] list.

    Keeps the API package decoupled from the full courtside/cv2 pipeline deps.
    """
    dur = float(doc.get("video_duration_s") or 0.0)
    out: list[dict] = []
    for pos_idx, clip in enumerate(doc.get("clips") or []):
        if not isinstance(clip, dict) or clip.get("status", "ok") != "ok":
            continue
        analysis = clip.get("analysis")
        if not isinstance(analysis, dict):
            continue
        clip_idx = clip.get("index") if isinstance(clip.get("index"), int) else pos_idx
        r0 = float(analysis.get("start_s") or 0.0)
        r1 = float(analysis.get("end_s") or r0)
        for s_idx, st in enumerate(analysis.get("strokes") or []):
            if not isinstance(st, dict) or st.get("t_s") is None:
                continue
            t_s = float(st["t_s"])
            outcome = str(st.get("outcome") or "unknown")
            received = str(st.get("received") or "unknown")
            unforced = outcome in _BAD_OUTCOMES and received in ("easy", "normal")
            flags = []
            for kind, field in (("technique", "technique_flags"), ("tactical", "tactical_flags")):
                for f in st.get(field) or []:
                    if not isinstance(f, dict) or not f.get("code"):
                        continue
                    raw_code = str(f["code"]).strip()
                    sev = str(f.get("severity") or "low").lower()
                    if sev not in _SEV_RANK:
                        sev = "low"
                    flags.append({
                        "kind": kind,
                        "code": raw_code,
                        "canonical_code": raw_code.lower().replace(" ", "_").replace("-", "_"),
                        "severity": sev,
                        "evidence": str(f.get("evidence") or ""),
                    })
            flags.sort(key=lambda fl: -_SEV_RANK.get(fl["severity"], 1))
            causes = ([outcome] if outcome in _BAD_OUTCOMES else []) + (["flag"] if flags else [])
            if not causes:
                continue
            sev_rank = max((_SEV_RANK.get(fl["severity"], 1) for fl in flags), default=0)
            if outcome in _BAD_OUTCOMES:
                sev_rank = max(sev_rank, 3 if unforced else 2)
            severity = {3: "high", 2: "medium", 1: "low"}.get(sev_rank, "low")
            start_s = round(max(0.0, t_s - 3.0), 2)
            end_s = round(min(dur, t_s + 3.0) if dur > 0 else t_s + 3.0, 2)
            if end_s <= start_s:
                end_s = round(start_s + 1.0, 2)
            out.append({
                "id": f"c{clip_idx:03d}_s{s_idx:02d}",
                "clip_index": clip_idx,
                "stroke_index": s_idx,
                "t_s": round(t_s, 2),
                "t_anchor": round(t_s, 2),
                "rally_start_s": round(r0, 2),
                "rally_end_s": round(r1, 2),
                "player": str(st.get("player") or "unknown"),
                "stroke": str(st.get("stroke") or "unknown"),
                "outcome": outcome,
                "received": received,
                "unforced": unforced,
                "severity": severity,
                "causes": causes,
                "primary_code": flags[0]["code"] if flags else outcome,
                "flags": flags,
                "court_cell": "",
                "default_window": {
                    "pre_s": 3.0, "post_s": 3.0, "start_s": start_s, "end_s": end_s,
                    "duration_s": round(max(0.1, end_s - start_s), 2),
                    "marker_offset_s": round(max(0.0, t_s - start_s), 2),
                },
            })
    out.sort(key=lambda e: (e["t_s"], e["id"]))
    return out


def _session_errors(doc: dict) -> list[dict]:
    """Return normalized error events from session_json (chart_attach or legacy fallback)."""
    raw = doc.get("errors")
    if isinstance(raw, list):
        return [e for e in raw if isinstance(e, dict) and isinstance(e.get("id"), str)]
    te_raw = doc.get("tenniserror_rows") or doc.get("error_clips")
    if isinstance(te_raw, list):
        out = []
        for e in te_raw:
            if not isinstance(e, dict):
                continue
            eid = e.get("id") or e.get("error_id")
            if isinstance(eid, str) and eid:
                item = dict(e)
                item.setdefault("id", eid)
                out.append(item)
        return out
    if doc.get("clips"):
        return _build_legacy_errors(doc)
    return []


def _to_error_clip(
    err: dict,
    *,
    prefix: str,
    uploaded: dict | None,
    ttl: int,
    include_url: bool,
    expires_at: datetime,
    evidence_meta: dict | None = None,
    qa_override: dict | None = None,
    download_allowed: bool = False,
) -> ErrorClip:
    raw_win = err.get("default_window") if isinstance(err.get("default_window"), dict) else {}
    t_raw = err.get("t_s") if err.get("t_s") is not None else err.get("t_contact_s")
    t_anchor_raw = err.get("t_anchor") if err.get("t_anchor") is not None else t_raw
    t_anchor = float(t_anchor_raw or 0.0)
    start_s = float(raw_win.get("start_s", err.get("start_s") if err.get("start_s") is not None else max(0.0, t_anchor - 3.0)))
    end_s = float(raw_win.get("end_s", err.get("end_s") if err.get("end_s") is not None else t_anchor + 3.0))
    dur_s = float(raw_win.get("duration_s", err.get("duration_s") if err.get("duration_s") is not None else max(0.1, end_s - start_s)))
    marker_off = raw_win.get("marker_offset_s", err.get("marker_offset_s"))
    window = ErrorClipWindow(
        pre_s=float(raw_win.get("pre_s", 3.0)),
        post_s=float(raw_win.get("post_s", 3.0)),
        start_s=start_s,
        end_s=end_s,
        duration_s=dur_s,
        marker_offset_s=float(marker_off if marker_off is not None else max(0.0, t_anchor - start_s)),
    )
    flags = [
        ErrorFlag(
            kind=f["kind"] if f.get("kind") in ("technique", "tactical") else "technique",
            code=str(f.get("code") or ""),
            canonical_code=str(f.get("canonical_code") or f.get("code") or ""),
            severity=f["severity"] if f.get("severity") in _SEV_RANK else "low",
            evidence=str(f.get("evidence") or ""),
        )
        for f in (err.get("flags") or [])
        if isinstance(f, dict) and f.get("code")
    ]
    sev = err.get("severity") if err.get("severity") in _SEV_RANK else "low"
    has_clip = uploaded is not None and bool(uploaded.get("relpath"))
    clip_url = (
        storage.presign_get(f"{prefix}/{uploaded['relpath']}", ttl)
        if has_clip and include_url else None
    )
    thumb_rel = (uploaded or {}).get("thumbnail_relpath") or err.get("thumbnail_relpath")
    has_thumb = (isinstance(thumb_rel, str) and thumb_rel.startswith("error_clips/")
                 and thumb_rel.endswith(".jpg") and ".." not in thumb_rel)
    thumbnail_url = (
        storage.presign_get(f"{prefix}/{thumb_rel}", ttl)
        if has_thumb and include_url else None
    )
    thumbnail_offset_s = err.get("thumbnail_offset_s")
    if thumbnail_offset_s is None and uploaded is not None:
        thumbnail_offset_s = uploaded.get("thumbnail_offset_s")
    has_evidence = evidence_meta is not None and bool(evidence_meta.get("relpath"))
    evidence_clip_url = (
        storage.presign_get(f"{prefix}/{evidence_meta['relpath']}", ttl)
        if has_evidence and include_url else None
    )
    qa_src = qa_override if isinstance(qa_override, dict) else (
        err.get("clip_qa") if isinstance(err.get("clip_qa"), dict) else (
            err.get("qa") if isinstance(err.get("qa"), dict) else {}
        )
    )
    qa_status = qa_src.get("status") or err.get("qa_status")
    qa_reasons = qa_src.get("reasons") if qa_src.get("reasons") is not None else err.get("qa_reasons")
    qa_notes = qa_src.get("notes") if qa_src.get("notes") is not None else err.get("qa_notes")
    raw_taps = err.get("tenniserror_taps") or err.get("taps")
    taps = None
    if isinstance(raw_taps, dict):
        try:
            taps = TennisError7Tap.model_validate(raw_taps)
        except Exception:
            taps = None
    return ErrorClip(
        id=err["id"],
        clip_index=err.get("clip_index") if isinstance(err.get("clip_index"), int) else None,
        stroke_index=err.get("stroke_index") if isinstance(err.get("stroke_index"), int) else None,
        t_s=float(t_raw or 0.0),
        t_anchor=t_anchor,
        rally_start_s=float(err.get("rally_start_s") if err.get("rally_start_s") is not None else start_s),
        rally_end_s=float(err.get("rally_end_s") if err.get("rally_end_s") is not None else end_s),
        player=str(err.get("player") or err.get("player_id") or "unknown"),
        stroke=str(err.get("stroke") or "unknown"),
        outcome=str(err.get("outcome") or "unknown"),
        received=str(err.get("received") or "unknown"),
        unforced=bool(err.get("unforced", False)),
        severity=sev,
        causes=[str(c) for c in (err.get("causes") or []) if isinstance(c, str)],
        primary_code=str(err.get("primary_code") or "error"),
        flags=flags,
        court_cell=str(err["court_cell"]) if err.get("court_cell") else None,
        contact_zone=str(err["contact_zone"]) if err.get("contact_zone") else None,
        contact_quality=str(err["contact_quality"]) if err.get("contact_quality") else None,
        window=window,
        has_clip=has_clip,
        content_type=uploaded.get("content_type") if has_clip else None,
        size_bytes=uploaded.get("size_bytes") if has_clip else None,
        clip_url=clip_url,
        expires_at=expires_at if (clip_url or thumbnail_url or evidence_clip_url) else None,
        thumbnail_url=thumbnail_url,
        thumbnail_offset_s=float(thumbnail_offset_s) if isinstance(thumbnail_offset_s, (int, float)) else None,
        evidence_clip_url=evidence_clip_url,
        qa_status=qa_status if qa_status in ("pending", "attached", "needs_review", "flagged") else None,
        qa_reasons=[str(r) for r in (qa_reasons or []) if isinstance(r, str)],
        qa_notes=str(qa_notes) if qa_notes is not None else None,
        download_allowed=download_allowed,
        tenniserror_taps=taps,
    )


def _report_urls(row: dict) -> JobReport:
    prefix = row.get("report_prefix")
    if row["status"] != "succeeded" or not prefix:
        return JobReport()
    ttl = settings().download_url_ttl_s
    doc = row.get("session_json") or {}
    artifacts = doc.get("_artifacts", [])
    clip_count = sum(1 for v in _error_clips_index(doc).values() if v.get("relpath"))
    return JobReport(
        report_html_url=storage.presign_get(f"{prefix}/report.html", ttl),
        session_json_url=storage.presign_get(f"{prefix}/session.json", ttl),
        report_markdown_url=storage.presign_get(f"{prefix}/session_report.md", ttl),
        court_anchor_url=(storage.presign_get(f"{prefix}/court_anchor.jpg", ttl)
                          if "court_anchor.jpg" in artifacts else None),
        error_clips_count=clip_count,
    )


def _summary(row: dict) -> JobSummary:
    doc = row.get("session_json") or {}
    facts = doc.get("facts") or {}
    clip_count = (sum(1 for v in _error_clips_index(doc).values() if v.get("relpath"))
                  if row.get("status") == "succeeded" else None)
    return JobSummary(
        video_duration_s=row.get("video_duration_s"),
        clips_total=row.get("clips_total"),
        clips_done=row.get("clips_done"),
        cost_usd=float(row["cost_usd"]) if row.get("cost_usd") is not None else None,
        rallies=facts.get("clips_analyzed", facts.get("rallies")),
        strokes=facts.get("total_strokes", facts.get("strokes")),
        errors=(facts.get("outcomes") or {}).get("errors", facts.get("errors")),
        error_clips=clip_count,
    )


def _job(row: dict, *, urls: bool = True) -> Job:
    return Job(
        id=str(row["id"]),
        status=row["status"],
        phase=row["phase"],
        progress=row["progress"],
        filename=row.get("filename"),
        video_bytes=row.get("video_bytes"),
        options=row.get("options") or {},
        error=row.get("error"),
        error_code=row.get("error_code"),
        summary=_summary(row),
        report=_report_urls(row) if urls else JobReport(),
        created_at=row["created_at"],
        started_at=row.get("started_at"),
        finished_at=row.get("finished_at"),
        eta_s=_eta_s(row),
    )


def _uuid(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such job.") from None


def _load(job_id: str, principal: auth.Principal) -> dict:
    row = jobs.get(_uuid(job_id), principal.account_id)
    if row is None or (principal.owner_id is not None and row.get("owner_id") != principal.owner_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such job.")
    return row


# -------------------------------------------------------------------- health

@app.get("/healthz", include_in_schema=False)
def healthz() -> dict:
    return {"ok": True, "version": __version__}


@app.get("/readyz", include_in_schema=False)
def readyz(response: Response) -> dict:
    checks = {"database": db.ping(), "storage": storage.ping()}
    ok = all(checks.values())
    if not ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {"ok": ok, "checks": checks, "version": __version__}


# ------------------------------------------------------------------- uploads

@app.post("/v1/uploads", response_model=CreateUploadResponse, status_code=201,
          tags=["uploads"], summary="Reserve a job and get a presigned upload URL")
def create_upload(body: CreateUploadRequest,
                  idempotency_key: str | None = Header(default=None, min_length=8, max_length=200, pattern=r"^[A-Za-z0-9._:-]+$"),
                  principal: auth.Principal = auth.AccountDep) -> CreateUploadResponse:
    """Step 1. The video is PUT straight to object storage, not through this API.

    Pass `multipart: true` with `size_bytes` for a resumable chunked upload --
    on cellular that is the difference between retrying one 32 MiB part and
    re-sending the whole match.
    """
    s = settings()
    if body.size_bytes and body.size_bytes > s.max_upload_bytes:
        if body.full_quality or body.job_type in ("chart_attach", "gpu_track"):
            raise HTTPException(
                413,
                f"Video exceeds the {s.max_upload_bytes} byte limit. "
                "Use multipart upload or raise MAX_UPLOAD_BYTES; do not downscale "
                "full-quality TennisError source footage.",
            )
        raise HTTPException(413,
                            f"Video exceeds the {s.max_upload_bytes} byte limit. "
                            "Downscale to 720p before uploading; the pipeline samples "
                            "frames at ~784px and gains nothing from a larger source.")
    if body.multipart and not body.size_bytes:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "size_bytes is required when multipart is true.")
    if not body.multipart and body.size_bytes and body.size_bytes > 5 * 1024**3:
        raise HTTPException(400, "Use multipart for files larger than 5 GiB.")

    row = jobs.create(principal.account_id, filename=body.filename,
                      content_type=body.content_type, video_key_fn=storage.video_key,
                      owner_id=principal.owner_id, idempotency_key=idempotency_key,
                      request_hash=hashlib.sha256(json.dumps(body.model_dump(), sort_keys=True).encode()).hexdigest(),
                      requested_bytes=body.size_bytes, upload_multipart=body.multipart)
    return _upload_plan(row)


def _upload_plan(row: dict) -> CreateUploadResponse:
    ttl = min(settings().upload_url_ttl_s,
              int((row["expires_at"] - datetime.now(timezone.utc)).total_seconds()))
    if ttl <= 0 or row["status"] != "awaiting_upload":
        raise HTTPException(409, "Upload reservation expired or already started.")
    data = dict(job_id=str(row["id"]), status=row["status"],
                expires_at=datetime.now(timezone.utc) + timedelta(seconds=ttl),
                max_upload_bytes=settings().max_upload_bytes)
    if not row.get("upload_multipart"):
        return CreateUploadResponse(**data, upload_url=storage.presign_put(
            row["video_key"], row["content_type"], expires=ttl))
    # Serialize multipart initialization/refresh so a retry reuses the upload ID.
    with db.conn() as c, c.transaction():
        current = c.execute("SELECT * FROM jobs WHERE id = %s FOR UPDATE", (row["id"],)).fetchone()
        if current["status"] != "awaiting_upload" or current["deletion_requested_at"]:
            raise HTTPException(409, "Reservation is no longer uploadable.")
        ttl = min(settings().upload_url_ttl_s, int((current["expires_at"] - datetime.now(timezone.utc)).total_seconds()))
        if ttl <= 0:
            raise HTTPException(409, "Upload reservation expired.")
        if current["multipart_id"]:
            plan = storage.resume_multipart(current["video_key"], current["multipart_id"],
                                             current["requested_bytes"], ttl)
        else:
            plan = storage.plan_multipart(current["video_key"], current["requested_bytes"],
                                          current["content_type"], expires=ttl)
            c.execute("UPDATE jobs SET multipart_id = %s WHERE id = %s", (plan.upload_id, row["id"]))
    return CreateUploadResponse(**data, multipart_id=plan.upload_id, part_size=plan.part_size,
                                parts=[PartUrl(**p) for p in plan.urls])


@app.post("/v1/uploads/{job_id}/refresh", response_model=CreateUploadResponse, tags=["uploads"])
def refresh_upload(job_id: str, principal: auth.Principal = auth.AccountDep):
    """Reissue signed URLs within the original reservation's lifetime."""
    return _upload_plan(_load(job_id, principal))


@app.get("/v1/uploads/{job_id}/parts", response_model=UploadedPartsResponse, tags=["uploads"])
def uploaded_parts(job_id: str, principal: auth.Principal = auth.AccountDep):
    """List completed multipart parts and ETags for interrupted device uploads."""
    row = _load(job_id, principal)
    if row["status"] != "awaiting_upload" or not row["multipart_id"]:
        raise HTTPException(409, "No active multipart upload.")
    return {"job_id": job_id, "parts": storage.list_parts(row["video_key"], row["multipart_id"])}


@app.post("/v1/uploads/{job_id}/complete", response_model=Job, tags=["uploads"],
          summary="Finish a multipart upload")
def complete_upload(job_id: str, body: CompleteUploadRequest,
                    principal: auth.Principal = auth.AccountDep) -> Job:
    """Step 1b, multipart only. `parts` carries the ETag each PUT returned."""
    row = _load(job_id, principal)
    if row["status"] != "awaiting_upload":
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"This job is already {row['status']}.")
    if not row["multipart_id"]:
        raise HTTPException(status.HTTP_400_BAD_REQUEST,
                            "This job was created for a single PUT, not a multipart upload.")
    if not body.parts:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "No parts supplied.")

    try:
        storage.complete_multipart(row["video_key"], row["multipart_id"],
                                   [p.model_dump() for p in body.parts])
    except storage.StorageError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e)) from e

    meta = storage.head(row["video_key"])
    return _job(jobs.mark_uploaded(_uuid(job_id), principal.account_id,
                                   meta["size"] if meta else None) or row)


# ---------------------------------------------------------------------- jobs

@app.post("/v1/jobs/{job_id}/start", response_model=Job, tags=["jobs"],
          summary="Queue the analysis")
def start_job(job_id: str, body: StartJobRequest,
              principal: auth.Principal = auth.AccountDep) -> Job:
    """Step 2. Returns immediately; the analysis runs on a worker.

    Omit options.model to use the configured OpenRouter Qwen3.8 27B default.
    The selected model is saved in options.model before queuing, so a deployment
    change cannot switch an already queued job to a different default model.
    Use options.max_clips=3 for a preview; latency and provider charges vary.
    """
    row = _load(job_id, principal)
    if row["status"] == "queued":
        return _job(row)  # retrying start must not replace options or fail a cap check
    if row["status"] in jobs.TERMINAL or row["status"] == "running":
        raise HTTPException(status.HTTP_409_CONFLICT, f"This job is already {row['status']}.")

    meta = storage.head(row["video_key"])
    if meta is None:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "No video at this job's upload location yet. Complete the "
                            "upload before starting the analysis.")
    if meta["size"] > settings().max_upload_bytes:
        raise HTTPException(413, "Uploaded video is too large.")

    spent, _ = jobs.month_usage(principal.account_id)
    if spent >= principal.monthly_usd_cap:
        raise HTTPException(
            status.HTTP_402_PAYMENT_REQUIRED,
            f"Monthly accounted spend/reservation cap reached (${spent:.2f} of ${principal.monthly_usd_cap:.2f}).")
    if jobs.running_count(principal.account_id) >= settings().max_concurrent_jobs_per_account:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS,
                            "Too many analyses in flight for this account. Wait for one to finish.")

    jobs.mark_uploaded(_uuid(job_id), principal.account_id, meta["size"])
    options = body.options.model_dump(mode="json")
    job_type = options.get("job_type") or "vlm_analyze"
    if job_type == "gpu_track" and not settings().enable_gpu_tracking:
        raise HTTPException(422, "GPU tracking is disabled; the operator must enable ENABLE_GPU_TRACKING.")
    if job_type == "vlm_analyze":
        options["model"] = body.options.model or settings().default_model
        allowed = settings().allowed_models or (settings().default_model,)
        if options["model"] not in allowed:
            raise HTTPException(422, "Model is not in the operator's ALLOWED_MODELS.")
        if (options["pose"] or options["heatmap"]) and not settings().enable_pose:
            raise HTTPException(422, "Pose is disabled; the operator must enable a pose-capable image.")
    else:
        options["model"] = None
        if options.get("allow_clip_download") is None:
            options["allow_clip_download"] = settings().allow_clip_download_default
        existing_opts = row.get("options") if isinstance(row.get("options"), dict) else {}
        if not options.get("manifest_key") and existing_opts.get("manifest_key"):
            options["manifest_key"] = existing_opts["manifest_key"]
        if not options.get("player_identification") and existing_opts.get("player_identification"):
            options["player_identification"] = existing_opts["player_identification"]
        if not options.get("tracked_player") and existing_opts.get("tracked_player"):
            options["tracked_player"] = existing_opts["tracked_player"]
        if job_type == "gpu_track":
            pid_source = options.get("player_identification") or options.get("tracked_player")
            try:
                validated_id = validate_singles_player_identification(pid_source)
            except PlayerIdentificationError as exc:
                raise HTTPException(422, detail=exc.to_detail()) from exc
            options["player_identification"] = validated_id.model_dump(mode="json")
    try:
        row = jobs.enqueue(_uuid(job_id), principal.account_id,
                           options, body.webhook_url)
    except jobs.AdmissionError as e:
        raise HTTPException(e.status_code, str(e)) from e
    if row is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This job can no longer be started.")
    return _job(row)


@app.get("/v1/jobs/{job_id}", response_model=Job, tags=["jobs"],
         summary="Poll a job")
def get_job(job_id: str, principal: auth.Principal = auth.AccountDep) -> Job:
    """Step 3. Poll every few seconds and back off in the background.

    Optional signed webhooks use a durable outbox; polling is still needed for recovery.
    """
    return _job(_load(job_id, principal))


@app.get("/v1/jobs", response_model=JobList, tags=["jobs"], summary="List jobs")
def list_jobs(principal: auth.Principal = auth.AccountDep,
              limit: int = Query(default=25, ge=1, le=100),
              before: datetime | None = None,
              job_status: str | None = Query(default=None, alias="status")) -> JobList:
    rows = jobs.list_for_account(principal.account_id, limit=limit,
                                 before=before, status=job_status, owner_id=principal.owner_id)
    # No presigned URLs in a list: signing four URLs per row would turn a
    # 100-row page into 400 signatures for links nobody clicked.
    return JobList(
        jobs=[_job(r, urls=False) for r in rows],
        next_cursor=rows[-1]["created_at"].isoformat() if len(rows) == limit else None,
    )


@app.get("/v1/jobs/{job_id}/report", tags=["jobs"], summary="Fetch the finished report")
def get_report(job_id: str, principal: auth.Principal = auth.AccountDep) -> dict:
    """Step 4. Session facts inline, plus signed URLs for the artifacts.

    `report.html` is fully self-contained (CSS, keyframes and clips are embedded)
    so it renders in a WKWebView / WebView straight from the signed URL.
    """
    row = _load(job_id, principal)
    if row["status"] != "succeeded":
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"No report: this job is {row['status']}.")
    return {
        "job_id": str(row["id"]),
        "summary": _summary(row).model_dump(),
        "report": _report_urls(row).model_dump(),
        "session": row.get("session_json") or {},
    }


@app.get("/v1/jobs/{job_id}/report/{artifact}", tags=["jobs"],
         summary="Redirect to one signed artifact", response_class=RedirectResponse)
def get_artifact(job_id: str, artifact: str,
                 principal: auth.Principal = auth.AccountDep) -> RedirectResponse:
    """A stable URL a WebView can load directly; 307s to a short-lived signed URL."""
    if artifact not in ARTIFACT_NAMES:
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            f"Unknown artifact. Available: {sorted(ARTIFACT_NAMES)}")
    row = _load(job_id, principal)
    if row["status"] != "succeeded" or not row.get("report_prefix"):
        raise HTTPException(status.HTTP_409_CONFLICT, f"No report: this job is {row['status']}.")
    return RedirectResponse(
        storage.presign_get(f"{row['report_prefix']}/{artifact}"),
        status_code=status.HTTP_307_TEMPORARY_REDIRECT,
    )


@app.get("/v1/jobs/{job_id}/clips", response_model=ErrorClipList, tags=["clips"],
         summary="List marked errors and their short replay clips")
def list_error_clips(
    job_id: str,
    principal: auth.Principal = auth.AccountDep,
    min_severity: Literal["low", "medium", "high"] | None = Query(
        default=None, description="Only return errors at or above this severity.",
    ),
    player: Literal["near", "far", "unknown"] | None = Query(
        default=None, description="Filter errors by player side.",
    ),
    code: str | None = Query(
        default=None, max_length=80,
        description="Filter by flag code (raw or canonical, e.g. 'contact_point_late') or primary error code.",
    ),
    court_cell: str | None = Query(
        default=None, max_length=24,
        description="Filter by error-matrix court cell (e.g. 'z5:B-R').",
    ),
    has_clip: bool | None = Query(
        default=None, description="When true, return only errors that have a stored MP4 clip.",
    ),
    include_urls: bool = Query(
        default=True,
        description="Sign short-lived storage playback URLs inline; set false to fetch metadata only.",
    ),
) -> ErrorClipList:
    """List every marked error from a finished job alongside its short replay clip.

    Each item includes exact timestamps, flags/outcomes, `window.marker_offset_s`
    (the offset of the error moment inside the clip), and a short-lived signed
    `clip_url` pointing directly to an H.264/AAC MP4 in object storage (supports
    HTTP Range / 206 seeking). Never forward Courtside `Authorization` headers to
    `clip_url`. Call this endpoint again to refresh expired URLs.
    """
    row = _load(job_id, principal)
    if row["status"] != "succeeded" or not row.get("report_prefix"):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"No clips: this job is {row['status']}.")
    doc = row.get("session_json") or {}
    prefix = row["report_prefix"]
    uploaded = _error_clips_index(doc)
    evidence_idx = _evidence_clips_index(doc)
    qa_map = doc.get("_clip_qa") if isinstance(doc.get("_clip_qa"), dict) else {}
    allow_dl = _download_allowed(row)
    raw_errors = _session_errors(doc)

    ttl = settings().download_url_ttl_s
    expires_at = datetime.now(timezone.utc) + timedelta(seconds=ttl)
    min_rank = _SEV_RANK[min_severity] if min_severity else 0
    want_code = code.strip().lower() if code else None
    want_cell = court_cell.strip() if court_cell else None

    items: list[ErrorClip] = []
    for err in raw_errors:
        clip_meta = uploaded.get(err["id"])
        has_mp4 = clip_meta is not None and bool(clip_meta.get("relpath"))
        if has_clip is not None and has_mp4 != has_clip:
            continue
        sev = err.get("severity") if err.get("severity") in _SEV_RANK else "low"
        if min_rank and _SEV_RANK[sev] < min_rank:
            continue
        if player is not None and err.get("player") != player:
            continue
        if want_cell is not None and (err.get("court_cell") or "") != want_cell:
            continue
        if want_code is not None:
            codes = {str(err.get("primary_code") or "").lower()}
            for f in err.get("flags") or []:
                if isinstance(f, dict):
                    codes.add(str(f.get("code") or "").lower())
                    codes.add(str(f.get("canonical_code") or "").lower())
            if want_code not in codes:
                continue
        items.append(_to_error_clip(
            err, prefix=prefix, uploaded=clip_meta, ttl=ttl,
            include_url=include_urls, expires_at=expires_at,
            evidence_meta=evidence_idx.get(err["id"]),
            qa_override=qa_map.get(err["id"]),
            download_allowed=allow_dl,
        ))

    return ErrorClipList(
        job_id=str(row["id"]),
        video_duration_s=row.get("video_duration_s") or doc.get("video_duration_s"),
        total_errors=len(raw_errors),
        clips_available=sum(1 for v in uploaded.values() if v.get("relpath")),
        clips=items,
    )


@app.get("/v1/jobs/{job_id}/clips/{clip_id}", tags=["clips"],
         summary="Redirect to one signed error replay clip", response_class=RedirectResponse)
def get_error_clip(
    job_id: str,
    clip_id: str,
    principal: auth.Principal = auth.AccountDep,
    download: bool = Query(default=False, description="Force Content-Disposition: attachment."),
) -> RedirectResponse:
    """Stable authenticated route for a single error clip; 307s to a short-lived signed MP4 URL.

    Do not forward the Courtside `Authorization` header across the redirect.
    """
    row = _load(job_id, principal)
    if row["status"] != "succeeded" or not row.get("report_prefix"):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"No clips: this job is {row['status']}.")
    if download and not _download_allowed(row):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Clip downloads are disabled for this job (report-only playback).",
        )
    uploaded = _error_clips_index(row.get("session_json") or {})
    meta = uploaded.get(clip_id)
    if meta is None or not meta.get("relpath"):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such error clip.")
    filename = f"{clip_id}.mp4" if download else None
    return RedirectResponse(
        storage.presign_get(f"{row['report_prefix']}/{meta['relpath']}", filename=filename),
        status_code=status.HTTP_307_TEMPORARY_REDIRECT,
    )


@app.get("/v1/jobs/{job_id}/clips/{clip_id}/thumbnail", tags=["clips"],
         summary="Redirect to one signed contact thumbnail JPEG", response_class=RedirectResponse)
def get_error_clip_thumbnail(
    job_id: str,
    clip_id: str,
    principal: auth.Principal = auth.AccountDep,
) -> RedirectResponse:
    """Stable route for a clip's contact thumbnail JPEG; 307s to a short-lived signed URL."""
    row = _load(job_id, principal)
    if row["status"] != "succeeded" or not row.get("report_prefix"):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"No thumbnails: this job is {row['status']}.")
    doc = row.get("session_json") or {}
    uploaded = _error_clips_index(doc)
    meta = uploaded.get(clip_id) or {}
    thumb_rel = meta.get("thumbnail_relpath")
    if not thumb_rel:
        for err in _session_errors(doc):
            if err.get("id") == clip_id:
                cand = err.get("thumbnail_relpath")
                if (isinstance(cand, str) and cand.startswith("error_clips/")
                        and cand.endswith(".jpg") and ".." not in cand):
                    thumb_rel = cand
                break
    if not thumb_rel:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such clip thumbnail.")
    return RedirectResponse(
        storage.presign_get(f"{row['report_prefix']}/{thumb_rel}"),
        status_code=status.HTTP_307_TEMPORARY_REDIRECT,
    )


@app.get("/v1/jobs/{job_id}/clips/{clip_id}/evidence", tags=["clips"],
         summary="Redirect to one signed marked GPU evidence clip", response_class=RedirectResponse)
def get_error_clip_evidence(
    job_id: str,
    clip_id: str,
    principal: auth.Principal = auth.AccountDep,
    download: bool = Query(default=False, description="Force Content-Disposition: attachment."),
) -> RedirectResponse:
    """Stable route for a marked GPU evidence MP4 clip; gates ?download=1 behind allow_clip_download."""
    row = _load(job_id, principal)
    if row["status"] != "succeeded" or not row.get("report_prefix"):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"No evidence clips: this job is {row['status']}.")
    if download and not _download_allowed(row):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Clip downloads are disabled for this job (report-only playback).",
        )
    evidence_idx = _evidence_clips_index(row.get("session_json") or {})
    meta = evidence_idx.get(clip_id)
    if meta is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such evidence clip.")
    filename = f"{clip_id}_evidence.mp4" if download else None
    return RedirectResponse(
        storage.presign_get(f"{row['report_prefix']}/{meta['relpath']}", filename=filename),
        status_code=status.HTTP_307_TEMPORARY_REDIRECT,
    )


@app.post("/v1/jobs/{job_id}/clips/{clip_id}/qa", response_model=ClipQAReviewResponse,
          tags=["clips"], summary="Record a QA review for one clip without altering error counts")
def review_error_clip_qa(
    job_id: str,
    clip_id: str,
    body: ClipQAReviewRequest,
    principal: auth.Principal = auth.AccountDep,
) -> ClipQAReviewResponse:
    """Update QA status, structured flag reasons, and notes for one error clip.

    Substitution is structurally forbidden (`substituted` is always `false`), and
    recording a review never changes the job's charted error count.
    """
    row = _load(job_id, principal)
    doc = row.get("session_json") or {}
    known_ids = {e["id"] for e in _session_errors(doc)}
    if known_ids and clip_id not in known_ids:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such error clip.")
    if ".." in clip_id or "/" in clip_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such error clip.")
    try:
        review = jobs.record_clip_qa_review(
            _uuid(job_id),
            principal.account_id,
            clip_id,
            status=body.status,
            reasons=list(body.reasons),
            notes=body.notes,
            reviewed_by=body.reviewed_by or principal.owner_id,
        )
    except LookupError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such job.") from None
    return ClipQAReviewResponse(
        id=str(review["id"]),
        job_id=str(review["job_id"]),
        clip_id=review["clip_id"],
        status=review["status"],
        reasons=list(review.get("reasons") or []),
        notes=str(review.get("notes") or ""),
        reviewed_by=review.get("reviewed_by"),
        reviewed_at=review["reviewed_at"],
        substituted=False,
    )


@app.post("/v1/jobs/{job_id}/manifest", response_model=AttachManifestResponse,
          tags=["jobs"], summary="Attach an external ChartedMatchManifest JSON to a job")
def attach_manifest(
    job_id: str,
    body: ChartedMatchManifest,
    principal: auth.Principal = auth.AccountDep,
) -> AttachManifestResponse:
    """Validate and store a TennisError ChartedMatchManifest JSON before starting the job.

    Enforces `len(errors) == expected_error_count` and unique `error_id` values
    without dropping, merging, or modifying any charted rows.
    """
    row = _load(job_id, principal)
    if row["status"] != "awaiting_upload":
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            f"Cannot attach manifest while job is {row['status']}.",
        )
    if len(body.errors) != body.expected_error_count:
        raise HTTPException(
            422,
            f"Manifest error count mismatch: expected {body.expected_error_count}, got {len(body.errors)}.",
        )
    seen_ids: set[str] = set()
    dupes: list[str] = []
    for err in body.errors:
        if err.error_id in seen_ids:
            dupes.append(err.error_id)
        seen_ids.add(err.error_id)
    if dupes:
        raise HTTPException(
            422,
            f"Duplicate error_id values in manifest: {sorted(set(dupes))}",
        )
    try:
        validated_id = validate_singles_player_identification(body)
    except PlayerIdentificationError as exc:
        raise HTTPException(422, detail=exc.to_detail()) from exc
    body = body.model_copy(update={"player_identification": validated_id})
    key = f"manifests/{principal.account_id}/{row['id']}/chart_manifest.json"
    payload = body.model_dump_json(indent=2).encode("utf-8")
    storage.client().put_object(
        Bucket=storage.bucket(),
        Key=key,
        Body=payload,
        ContentType="application/json",
    )
    opts = dict(row.get("options") or {})
    opts["manifest_key"] = key
    opts["player_identification"] = validated_id.model_dump(mode="json")
    if "tracked_player" not in opts:
        opts["tracked_player"] = body.tracked_player.model_dump(mode="json")
    jobs.update_options(_uuid(job_id), principal.account_id, opts)
    return AttachManifestResponse(
        job_id=str(row["id"]),
        manifest_key=key,
        match_id=body.match_id,
        expected_error_count=body.expected_error_count,
        errors_count=len(body.errors),
        serves_count=len(body.serves),
    )


@app.get("/v1/jobs/{job_id}/logs", response_model=LogResponse, tags=["jobs"],
         summary="Tail the pipeline log")
def get_logs(job_id: str, principal: auth.Principal = auth.AccountDep,
             lines: int = Query(default=100, ge=1, le=400)) -> LogResponse:
    row = _load(job_id, principal)
    tail = (row.get("log_tail") or "").splitlines()[-lines:]
    return LogResponse(job_id=str(row["id"]), status=row["status"], phase=row["phase"],
                       progress=row["progress"], lines=tail)


@app.post("/v1/jobs/{job_id}/cancel", response_model=Job, tags=["jobs"],
          summary="Cancel a queued or running job")
def cancel_job(job_id: str, principal: auth.Principal = auth.AccountDep) -> Job:
    """Queued jobs stop at once; a running job is killed at its next heartbeat."""
    _load(job_id, principal)
    row = jobs.request_cancel(_uuid(job_id), principal.account_id)
    if row is None:
        existing = _load(job_id, principal)
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"This job is already {existing['status']}.")
    return _job(row)


@app.get("/v1/usage", response_model=UsageResponse, tags=["account"],
         summary="Month-to-date spend against the cap")
def usage(principal: auth.Principal = auth.AccountDep) -> UsageResponse:
    spent, n = jobs.month_usage(principal.account_id)
    return UsageResponse(
        account=principal.account_name,
        month=datetime.now(timezone.utc).strftime("%Y-%m"),
        spent_usd=round(spent, 4),
        cap_usd=principal.monthly_usd_cap,
        remaining_usd=round(max(0.0, principal.monthly_usd_cap - spent), 4),
        jobs_run=n,
    )


# --------------------------------------------------------------------- admin

@app.post("/v1/admin/accounts", response_model=CreatedKey, status_code=201,
          tags=["admin"], dependencies=[auth.AdminDep],
          summary="Create an account and its first API key")
def create_account(body: CreateAccountRequest) -> CreatedKey:
    key, prefix, key_hash = auth.generate_key()
    account_id, key_id = uuid.uuid4(), uuid.uuid4()
    with db.conn() as c, c.transaction():
        c.execute(
            "INSERT INTO accounts (id, name, email, monthly_usd_cap) VALUES (%s, %s, %s, %s)",
            (account_id, body.name, body.email, body.monthly_usd_cap),
        )
        c.execute(
            "INSERT INTO api_keys (id, account_id, prefix, key_hash) VALUES (%s, %s, %s, %s)",
            (key_id, account_id, prefix, key_hash),
        )
    return CreatedKey(account_id=str(account_id), key_id=str(key_id), name=body.name,
                      api_key=key, prefix=prefix)


@app.post("/v1/admin/accounts/{account_id}/keys", response_model=CreatedKey, status_code=201,
          tags=["admin"], dependencies=[auth.AdminDep], summary="Mint another API key")
def create_key(account_id: str, name: str = Query(default="default", max_length=120)) -> CreatedKey:
    acct_uuid = _uuid(account_id)
    key, prefix, key_hash = auth.generate_key()
    key_id = uuid.uuid4()
    with db.conn() as c:
        acct = c.execute("SELECT name FROM accounts WHERE id = %s", (acct_uuid,)).fetchone()
        if acct is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such account.")
        c.execute(
            "INSERT INTO api_keys (id, account_id, name, prefix, key_hash) VALUES (%s, %s, %s, %s, %s)",
            (key_id, acct_uuid, name, prefix, key_hash),
        )
    return CreatedKey(account_id=account_id, key_id=str(key_id), name=acct["name"], api_key=key, prefix=prefix)


@app.delete("/v1/admin/keys/{key_id}", status_code=204, tags=["admin"],
            dependencies=[auth.AdminDep], summary="Revoke an API key")
def revoke_key(key_id: str) -> Response:
    with db.conn() as c:
        row = c.execute(
            "UPDATE api_keys SET revoked_at = now() WHERE id = %s AND revoked_at IS NULL RETURNING id",
            (_uuid(key_id),),
        ).fetchone()
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such active key.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@app.delete("/v1/jobs/{job_id}", status_code=202, response_model=DeletionStatus, tags=["privacy"])
def delete_job(job_id: str, principal: auth.Principal = auth.AccountDep):
    """Hide results immediately and queue live-store erasure, including object versions."""
    from .privacy import request_delete
    return request_delete(_uuid(job_id), principal)


@app.get("/v1/deletions/{job_id}", response_model=DeletionStatus, tags=["privacy"])
def deletion_status(job_id: str, principal: auth.Principal = auth.AccountDep):
    from .privacy import deletion_status as status_for
    return status_for(_uuid(job_id), principal)


@app.get("/v1/jobs/{job_id}/export", response_model=JobExport, tags=["privacy"])
def export_job(job_id: str, principal: auth.Principal = auth.AccountDep):
    """Owner-authorized metadata export; signed URLs link to complete result artifacts."""
    row = _load(job_id, principal)
    return {"job": _job(row), "session": row.get("session_json")}


@app.get("/v1/jobs/{job_id}/usage", response_model=JobUsage, tags=["account"])
def job_usage(job_id: str, principal: auth.Principal = auth.AccountDep):
    from .billing import summary
    row = _load(job_id, principal)
    return summary(principal.account_id, row["id"])


@app.get("/v1/admin/operations", dependencies=[auth.AdminDep], tags=["admin"])
def operations():
    """Monitor queue age, stale leases, worker capacity, outbox failures and unresolved costs."""
    from .operations import snapshot
    return snapshot()


@app.post("/v1/admin/webhooks/{delivery_id}/retry", dependencies=[auth.AdminDep], tags=["admin"])
def retry_webhook(delivery_id: str):
    """Retry a failed outbox item after fixing the receiver; preserves its delivery ID."""
    with db.conn() as c:
        row = c.execute("""UPDATE webhook_outbox SET attempts = 0, failed_at = NULL,
            error = NULL, next_attempt_at = now(), lease_until = NULL, lease_token = NULL
            WHERE id = %s AND failed_at IS NOT NULL AND delivered_at IS NULL RETURNING id""",
            (_uuid(delivery_id),)).fetchone()
    if not row:
        raise HTTPException(409, "Delivery is not in the failed outbox.")
    return {"delivery_id": str(row["id"]), "status": "pending"}


@app.get("/v1/admin/usage/unsettled", dependencies=[auth.AdminDep], tags=["admin"])
def unsettled_usage(limit: int = Query(default=100, ge=1, le=1000)):
    """Inspect retained reservations; reconcile unknown costs with provider records."""
    with db.conn() as c:
        return c.execute("""SELECT id, account_id, job_id, attempt, model, state,
            reserved_usd, provider_id, created_at FROM model_usage WHERE actual_usd IS NULL
            ORDER BY created_at LIMIT %s""", (limit,)).fetchall()

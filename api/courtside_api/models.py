"""Request/response models and the options -> CLI argv mapping.

Every option that reaches a subprocess argument is validated here. The worker
never builds a shell string -- argv is a list and `--` terminates option
parsing -- but a strict allowlist on top of that keeps a hostile `model` or
`from_ts` from being read as a flag by the child's argparse.
"""

from __future__ import annotations

import re
import sys
from datetime import datetime
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator

from courtside.tenniserror_schema import (
    ClipFlagReason,
    ClipQAStatus,
    SinglesPlayerIdentification,
    TennisError7Tap,
    TrackedPlayerProfile,
)

from .config import DEFAULT_OPENROUTER_MODEL, settings

# Must START alphanumeric: a leading "-" would be consumed as a flag by the
# child's argparse rather than read as the value of --server-model.
MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/@:-]{0,119}$")
TS_RE = re.compile(r"^\d{1,3}(:\d{2}){0,2}(\.\d+)?$")
MANIFEST_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,511}$")

JobType = Literal["vlm_analyze", "chart_attach", "gpu_track"]
JobStatus = Literal["awaiting_upload", "queued", "running",
                    "succeeded", "failed", "cancelled", "expired"]


class JobOptions(BaseModel):
    """Analysis knobs, mapped 1:1 onto `courtside` CLI flags."""

    model_config = ConfigDict(extra="forbid")

    model: str | None = Field(
        default=None,
        description="Optional OpenRouter vision model ID. Omit to use the server's "
                    f"DEFAULT_MODEL ({DEFAULT_OPENROUTER_MODEL} out of the box). "
                    "Overrides must be in the operator's ALLOWED_MODELS. "
                    "The resolved model is returned in the queued job's options.model.",
        examples=[DEFAULT_OPENROUTER_MODEL],
    )
    max_clips: int = Field(
        default=0, ge=0, le=1000,
        description="Cap the clips analyzed. 0 = the whole video. Use 3 for a "
                    "limited preview; processing time and provider charges vary "
                    "with footage, model, and options.",
    )
    pose: bool = Field(default=False, description="Run pose overlays; requires an operator-enabled pose image.")
    heatmap: bool = Field(default=False, description="Render the court heatmap graphic.")
    moments: int = Field(default=6, ge=0, le=40, description="Flagged-moment deep dives to build.")
    error_clips: bool = Field(
        default=True,
        description="Cut a short H.264/AAC MP4 replay clip around each marked error while the "
                    "source recording is available on the worker (before source cleanup).",
    )
    clip_pre_s: float = Field(
        default=3.0, ge=0.5, le=15.0,
        description="Seconds before each marked error to include in its replay clip.",
    )
    clip_post_s: float = Field(
        default=3.0, ge=0.5, le=15.0,
        description="Seconds after each marked error to include in its replay clip.",
    )
    max_error_clips: int = Field(
        default=60, ge=1, le=200,
        description="Maximum number of error replay clips to cut and store per job "
                    "(highest severity and ball-outcome errors first when capped).",
    )
    fps: float = Field(default=4.0, gt=0, le=30)
    max_frames: int = Field(default=32, ge=4, le=128)
    max_side: int | None = Field(default=None, ge=224, le=2048)
    segment: Literal["auto", "fixed"] = "auto"
    window: float = Field(default=20.0, ge=2, le=120, description="Window seconds when segment=fixed.")
    from_ts: str | None = Field(default=None, description="Analyze from this timestamp, e.g. '12:30'.")
    to_ts: str | None = Field(default=None, description="Analyze up to this timestamp.")

    # --- TennisError optional extensions (backward-compatible defaults) ---
    job_type: JobType = Field(
        default="vlm_analyze",
        description="Pipeline mode: 'vlm_analyze' (default VLM), 'chart_attach' (Job 1 full-quality clips, zero VLM), or 'gpu_track' (Job 2 GPU tracking).",
    )
    full_quality: bool = Field(
        default=False,
        description="Cut native-resolution error clips with no downscaling or auto-cropping (CRF 18).",
    )
    allow_clip_download: bool | None = Field(
        default=None,
        description="Allow ?download=1 attachment downloads on clips. Defaults to server ALLOW_CLIP_DOWNLOAD_DEFAULT (False) for TennisError jobs.",
    )
    clip_post_result_s: float | None = Field(
        default=None, ge=0.2, le=10.0,
        description="Optional hold duration after bounce / net contact (seconds).",
    )
    clip_flight_s: float | None = Field(
        default=None, ge=0.2, le=10.0,
        description="Optional fallback ball flight time when t_result_s is unknown (seconds).",
    )
    retain_source_after_job: bool = Field(
        default=False,
        description="Keep the uploaded full-quality source video after completion so follow-up jobs (e.g. GPU tracking) can run.",
    )
    tracked_player: TrackedPlayerProfile | None = Field(
        default=None,
        description="Tracked-player identity profile (shirt, shorts, headwear, handedness, opponent outfit).",
    )
    player_identification: SinglesPlayerIdentification | None = Field(
        default=None,
        description="Strict TEM 4-step Singles Player Identification payload (required before gpu_track charting).",
    )
    manifest_key: str | None = Field(
        default=None,
        description="Optional storage key for an attached ChartedMatchManifest JSON.",
    )

    @field_validator("manifest_key")
    @classmethod
    def _check_manifest_key(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if not MANIFEST_KEY_RE.match(v) or ".." in v.split("/"):
            raise ValueError("manifest_key must be a safe relative object key without '..'")
        return v

    @field_validator("model")
    @classmethod
    def _check_model(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if not MODEL_RE.match(v):
            raise ValueError("model must look like 'vendor/model-name'")
        return v

    @field_validator("from_ts", "to_ts")
    @classmethod
    def _check_ts(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        if not TS_RE.match(v):
            raise ValueError("timestamps look like 'SS', 'MM:SS' or 'HH:MM:SS'")
        return v

    def to_argv(self, video: str, out_dir: str, server_url: str, default_model: str,
                *, manifest_path: str | None = None) -> list[str]:
        """Render the CLI invocation. `video` and `out_dir` are server-controlled paths."""
        if self.job_type in ("chart_attach", "gpu_track"):
            argv = [
                sys.executable, "-m", "courtside.analyze",
                "--out", out_dir,
            ]
            if manifest_path:
                argv += ["--attach-chart", manifest_path]
            if self.full_quality or self.job_type == "chart_attach":
                argv += ["--full-quality"]
            if self.job_type == "gpu_track":
                argv += ["--gpu-track"]
            argv += ["--clip-pre", str(self.clip_pre_s)]
            if self.clip_post_result_s is not None:
                argv += ["--clip-post-result", str(self.clip_post_result_s)]
            if self.clip_flight_s is not None:
                argv += ["--clip-flight", str(self.clip_flight_s)]
            if self.allow_clip_download is True:
                argv += ["--allow-download"]
            elif self.allow_clip_download is False:
                argv += ["--no-download"]
            if self.player_identification is not None:
                pid = self.player_identification
                argv += [
                    "--player-name", pid.player_name,
                    "--tracked-shirt", pid.shirt,
                    "--player-shorts", pid.shorts,
                    "--player-headwear", pid.headwear,
                    "--tracked-hand", pid.handedness,
                    "--opponent-shirt", pid.opponent.shirt,
                    "--opponent-headwear", pid.opponent.headwear,
                ]
                if pid.match_date:
                    argv += ["--match-date", pid.match_date]
                if pid.opponent.name:
                    argv += ["--opponent-name", pid.opponent.name]
            elif self.tracked_player is not None:
                tp = self.tracked_player
                argv += [
                    "--tracked-shirt", tp.shirt_color,
                    "--tracked-hand", tp.handedness,
                ]
                if tp.player_name or tp.display_name:
                    argv += ["--player-name", tp.player_name or tp.display_name]
                if tp.shorts_color:
                    argv += ["--player-shorts", tp.shorts_color]
                if tp.headwear:
                    argv += ["--player-headwear", tp.headwear]
                if tp.match_date:
                    argv += ["--match-date", tp.match_date]
                if tp.opponent_shirt_color:
                    argv += ["--opponent-shirt", tp.opponent_shirt_color]
                if tp.opponent_headwear:
                    argv += ["--opponent-headwear", tp.opponent_headwear]
                if tp.opponent_name:
                    argv += ["--opponent-name", tp.opponent_name]
            argv += ["--", video]
            return argv

        argv = [
            sys.executable, "-m", "courtside.analyze",
            "--out", out_dir,
            "--server-url", server_url,
            "--server-model", self.model or default_model,
            "--segment", self.segment,
            "--fps", str(self.fps),
            "--max-frames", str(self.max_frames),
            "--moments", str(self.moments),
        ]
        if self.segment == "fixed":
            argv += ["--window", str(self.window)]
        if self.max_clips:
            argv += ["--max-clips", str(self.max_clips)]
        if self.max_side:
            argv += ["--max-side", str(self.max_side)]
        if not self.pose:
            argv += ["--no-pose"]
        if self.heatmap:
            argv += ["--heatmap"]
        if self.error_clips:
            argv += [
                "--error-clips",
                "--clip-pre", str(self.clip_pre_s),
                "--clip-post", str(self.clip_post_s),
                "--max-error-clips", str(self.max_error_clips),
            ]
        if self.from_ts:
            argv += ["--from-ts", self.from_ts]
        if self.to_ts:
            argv += ["--to-ts", self.to_ts]
        # "--" ends option parsing so a path can never be read as a flag.
        argv += ["--", video]
        return argv


# ------------------------------------------------------------------ requests

class CreateUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    filename: str = Field(min_length=1, max_length=255, examples=["match.mp4"])
    content_type: str = Field(default="video/mp4", max_length=100)
    size_bytes: int | None = Field(
        default=None, ge=1,
        description="Required for a resumable multipart upload; omit for a single PUT.",
    )
    multipart: bool = Field(
        default=False,
        description="Resumable chunked upload. Strongly recommended on cellular.",
    )
    full_quality: bool = Field(
        default=False,
        description="Set true when uploading full-resolution footage for chart_attach or gpu_track.",
    )
    job_type: JobType = Field(
        default="vlm_analyze",
        description="Intended job type for upload validation messaging.",
    )


class PartUrl(BaseModel):
    part_number: int
    url: str


class CreateUploadResponse(BaseModel):
    job_id: str
    status: JobStatus
    upload_url: str | None = None
    multipart_id: str | None = None
    part_size: int | None = None
    parts: list[PartUrl] | None = None
    expires_at: datetime
    max_upload_bytes: int


class CompletedPart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    part_number: int = Field(ge=1, le=10_000)
    etag: str = Field(min_length=1, max_length=200)


class CompleteUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    parts: list[CompletedPart] = Field(default_factory=list, max_length=10_000)

    @field_validator("parts")
    @classmethod
    def _unique_parts(cls, parts):
        numbers = sorted(p.part_number for p in parts)
        if numbers and numbers != list(range(1, len(parts) + 1)):
            raise ValueError("Include consecutive part numbers starting at 1, without duplicates")
        return parts


class UploadedPart(CompletedPart):
    size_bytes: int


class UploadedPartsResponse(BaseModel):
    job_id: str
    parts: list[UploadedPart]


class StartJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    options: JobOptions = Field(default_factory=JobOptions)
    webhook_url: str | None = Field(
        default=None, max_length=2000,
        description="POSTed on completion, signed with X-Courtside-Signature.",
    )

    @field_validator("webhook_url")
    @classmethod
    def _check_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        url = urlsplit(v)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.fragment or url.port not in (None, 443)):
            raise ValueError("webhook_url must use HTTPS on port 443 without credentials or a fragment")
        if not settings().webhook_secret:
            raise ValueError("Webhooks are disabled: WEBHOOK_SECRET is not configured")
        if url.hostname.lower() not in settings().webhook_allowed_hosts:
            raise ValueError("webhook_url host is not in WEBHOOK_ALLOWED_HOSTS")
        return v


# ----------------------------------------------------------------- responses

class JobReport(BaseModel):
    report_html_url: str | None = None
    session_json_url: str | None = None
    report_markdown_url: str | None = None
    court_anchor_url: str | None = None
    error_clips_count: int = Field(
        default=0,
        description="Number of pre-cut error replay clips available via GET /v1/jobs/{job_id}/clips.",
    )


class ErrorFlag(BaseModel):
    kind: Literal["technique", "tactical"]
    code: str
    canonical_code: str
    severity: Literal["low", "medium", "high"]
    evidence: str = ""


class ErrorClipWindow(BaseModel):
    pre_s: float = Field(description="Seconds requested before the marked error.")
    post_s: float = Field(description="Seconds requested after the marked error.")
    start_s: float = Field(description="Clip start timestamp in the full recording (seconds).")
    end_s: float = Field(description="Clip end timestamp in the full recording (seconds).")
    duration_s: float = Field(description="Clip duration in seconds.")
    marker_offset_s: float = Field(
        description="Seconds from the start of the clip to the exact marked error moment "
                    "(useful for drawing a marker on a player progress bar).",
    )


class ErrorClip(BaseModel):
    """One marked error from the session, with its short replay clip when available."""

    id: str = Field(description="Stable error/clip identifier within this job (e.g. 'c014_s02').")
    clip_index: int | None = None
    stroke_index: int | None = None
    t_s: float = Field(description="Marked stroke timestamp in the full recording (seconds).")
    t_anchor: float = Field(description="Contact timestamp the clip is centered on (pose-refined when available).")
    rally_start_s: float
    rally_end_s: float
    player: str
    stroke: str
    outcome: str = "unknown"
    received: str = "unknown"
    unforced: bool = False
    severity: Literal["low", "medium", "high"]
    causes: list[str] = Field(default_factory=list)
    primary_code: str
    flags: list[ErrorFlag] = Field(default_factory=list)
    court_cell: str | None = None
    contact_zone: str | None = None
    contact_quality: str | None = None
    window: ErrorClipWindow
    has_clip: bool = Field(
        default=False,
        description="True when a pre-cut MP4 clip is stored and streamable for this error.",
    )
    content_type: str | None = Field(default=None, examples=["video/mp4"])
    size_bytes: int | None = None
    clip_url: str | None = Field(
        default=None,
        description="Short-lived presigned storage URL for direct MP4 playback (supports HTTP Range/206). "
                    "Do not forward Courtside Authorization headers to this URL.",
    )
    expires_at: datetime | None = Field(
        default=None,
        description="UTC timestamp when clip_url expires; call GET /v1/jobs/{job_id}/clips again to refresh.",
    )
    thumbnail_url: str | None = Field(
        default=None,
        description="Short-lived presigned storage URL for the contact thumbnail JPEG extracted from the cut clip.",
    )
    thumbnail_offset_s: float | None = Field(
        default=None,
        description="Seconds from the start of the clip where the thumbnail still was extracted.",
    )
    evidence_clip_url: str | None = Field(
        default=None,
        description="Short-lived presigned storage URL for the marked GPU evidence MP4 clip (when available).",
    )
    qa_status: ClipQAStatus | None = Field(
        default=None,
        description="Clip QA status ('pending' | 'attached' | 'needs_review' | 'flagged').",
    )
    qa_reasons: list[str] = Field(
        default_factory=list,
        description="Structured flag reason codes explaining why a clip is flagged or needs review.",
    )
    qa_notes: str | None = Field(
        default=None,
        description="Reviewer notes on this clip.",
    )
    download_allowed: bool = Field(
        default=False,
        description="Whether ?download=1 attachment downloads are permitted for this clip.",
    )
    tenniserror_taps: TennisError7Tap | None = Field(
        default=None,
        description="Optional TennisError 7-tap metadata (uncertain fields stay value=None).",
    )


class ClipQAReviewRequest(BaseModel):
    """Reviewer QA update for one error clip. Substitution is structurally forbidden."""

    model_config = ConfigDict(extra="forbid")

    status: ClipQAStatus
    reasons: list[ClipFlagReason] = Field(default_factory=list)
    notes: str = Field(default="", max_length=2000)
    reviewed_by: str | None = Field(default=None, max_length=200)
    substituted: Literal[False] = False


class ClipQAReviewResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    job_id: str
    clip_id: str
    status: ClipQAStatus
    reasons: list[str] = Field(default_factory=list)
    notes: str = ""
    reviewed_by: str | None = None
    reviewed_at: datetime
    substituted: Literal[False] = False


class AttachManifestResponse(BaseModel):
    job_id: str
    manifest_key: str
    match_id: str
    expected_error_count: int
    errors_count: int
    serves_count: int = 0


class ErrorClipList(BaseModel):
    job_id: str
    video_duration_s: float | None = None
    total_errors: int = Field(description="Total marked errors in this job (before query filters).")
    clips_available: int = Field(description="Total errors in this job that have a stored MP4 replay clip.")
    clips: list[ErrorClip] = Field(description="Filtered list of errors and their replay clips.")


class JobSummary(BaseModel):
    """The numbers a mobile client shows without downloading the full session."""

    video_duration_s: float | None = None
    clips_total: int | None = None
    clips_done: int | None = None
    cost_usd: float | None = None
    rallies: int | None = None
    strokes: int | None = None
    errors: int | None = None
    error_clips: int | None = None


class Job(BaseModel):
    id: str
    status: JobStatus
    phase: str
    progress: int
    filename: str | None = None
    video_bytes: int | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    error_code: str | None = None
    summary: JobSummary = Field(default_factory=JobSummary)
    report: JobReport = Field(default_factory=JobReport)
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    eta_s: int | None = Field(default=None, description="Rough seconds remaining, running jobs only.")


class JobList(BaseModel):
    jobs: list[Job]
    next_cursor: str | None = None


class JobExport(BaseModel):
    job: Job
    session: dict[str, Any] | None = None


class DeletionStatus(BaseModel):
    job_id: str
    state: Literal["not_requested", "pending", "deleted"]
    requested_at: datetime | None = None
    deleted_at: datetime | None = None
    upload_authorizations_expire_by: datetime | None = None


class JobUsage(BaseModel):
    confirmed_usd: float
    reserved_usd: float
    unsettled_requests: int
    requests: int


class LogResponse(BaseModel):
    job_id: str
    status: JobStatus
    phase: str
    progress: int
    lines: list[str]


class UsageResponse(BaseModel):
    account: str
    month: str
    spent_usd: float
    cap_usd: float
    remaining_usd: float
    jobs_run: int


class ErrorBody(BaseModel):
    detail: str
    code: str | None = None


# ------------------------------------------------------------------- admin

class CreateAccountRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, Field(min_length=1, max_length=120)]
    email: str | None = Field(default=None, max_length=254)
    monthly_usd_cap: float = Field(default_factory=lambda: settings().default_monthly_usd_cap,
                                  ge=0, le=100_000)


class CreatedKey(BaseModel):
    account_id: str
    key_id: str
    name: str
    api_key: str = Field(description="Shown once. Store it now; only the hash is kept.")
    prefix: str

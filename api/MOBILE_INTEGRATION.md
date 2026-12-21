# Mobile integration contract

Use [openapi.json](openapi.json) for offline client generation, or fetch
`/openapi.json` from your deployed version. Regenerate after API changes with
`python api/scripts/export_openapi.py > api/openapi.json` from the repository root
(with the API dependencies installed).

## Ownership and authentication

Use this topology:

```text
Phone ── user login/token ──> Your backend ── account API key ──> Courtside API
Phone ── short-lived signed PUT/GET ──────────────────────────> Object storage
Courtside worker ── optional signed callback ──> Your backend ── APNs/FCM ──> Phone
```

Courtside authenticates your backend with an **account key** and scopes jobs to
a delegated user identity. Store `cs_live_...` keys in your backend secret manager.
Never compile these, `ADMIN_TOKEN`, storage credentials, or the OpenRouter key into
an app. Derive `X-Courtside-User-Id` from your verified app login/session and send
it on every account-authenticated request. Never forward a caller-selected ID.
The header is required by default (1–200 characters); it does not verify a JWT
or perform login. A compromised account key can impersonate users in its account.
Persist `app_user_id → job_id → courtside_account_id` and authorize requests before
proxying. Sign-up/login, push notifications, billing, and a mobile SDK belong to
your product. Existing deployments must follow the [ownership upgrade](OPERATIONS.md#upgrade-from-the-original-handoff).

API calls use `Authorization: Bearer <account-key>` and
`X-Courtside-User-Id: <verified-app-user-id>`. Admin routes instead require
`X-Admin-Token`. Creating an account or an additional key returns `account_id`,
`key_id`, `api_key`, `name`, and `prefix`; plaintext keys are returned once. Rotate
by minting a new key, updating your backend, then calling
`DELETE /v1/admin/keys/{key_id}`. Admin-token rotation does not revoke account keys.

## Upload and start

1. Your backend calls `POST /v1/uploads`, preferably with an `Idempotency-Key`
   generated once per intended upload (a UUID works). Store it before the call:

   ```json
   {"filename":"match.mp4","content_type":"video/mp4","size_bytes":70000000,"multipart":true}
   ```

   Persist `job_id` immediately. The response supplies `multipart_id`, `part_size`,
   `parts: [{part_number,url}]`, `expires_at`, and `max_upload_bytes`. The default
   limit is 8 GiB. Prefer exporting a short 720p/1080p MP4 for an initial test.
2. The phone reads contiguous chunks of `part_size` bytes and PUTs each to its
   corresponding URL; the final chunk can be smaller. Send the raw bytes, not
   `multipart/form-data`. Save the response `ETag` including its quotes and its
   part number. Limit parallel transfers (e.g. 2–3) and retry failed parts with
   exponential backoff before expiry. **Do not add the Courtside Authorization
   header to storage requests or change the signed host/query string.**
3. Your backend calls `POST /v1/uploads/{job_id}/complete`:

   ```json
   {"parts":[{"part_number":1,"etag":"\"etag-from-storage\""}]}
   ```

   Include every part exactly once. Retrying a completed upload is supported
   while its object exists. Completion leaves the job `awaiting_upload`; it does
   not queue analysis.
4. Your backend calls `POST /v1/jobs/{job_id}/start`:

   ```json
   {"options":{"max_clips":3,"pose":false,"moments":0,"error_clips":true,"clip_pre_s":3.0,"clip_post_s":3.0,"max_error_clips":60}}
   ```

   The example omits `options.model` intentionally: the default is
   `qwen/qwen3.8-27b` through OpenRouter. Your phone/backend needs
   no model-provider credentials in the request; the service operator configures
   `OPENROUTER_API_KEY`. The response's `options.model` records the selected model.
   Your backend may select an image-capable override only from the operator's
   `ALLOWED_MODELS`; by default only `DEFAULT_MODEL` is accepted.

   Returns immediately with `queued`. `max_clips: 0` means the whole match;
   pose defaults off, moments default to six, and **error replay clips default on**
   (`error_clips: true`, `±3.0s`, capped at `max_error_clips: 60` highest-impact
   errors per job). Pose/heatmaps require an explicitly enabled pose image; use
   the limited preview before enabling additional work. Set `"error_clips": false`
   when you do not need per-error MP4 clips stored alongside the report.
   Every analyzed clip may incur provider charges. See `/docs` for all options.

For small uploads, omit `multipart` (or set false); PUT the file to `upload_url`
with the exact `Content-Type` declared when reserving it, then call start.
Single PUTs are limited to 5 GiB by S3; use multipart above that size. Upload URL
expiry defaults to six hours. `POST /v1/uploads/{id}/refresh` returns fresh URLs
within the original 24-hour reservation window, and `GET /v1/uploads/{id}/parts`
returns stored part numbers, ETags, and sizes. Keep the original chunk boundaries.
After the reservation expires, start a new upload with a new key.

An `Idempotency-Key` must be 8–200 letters/digits or `._:-`. Identical retries
return the same reservation and multipart ID. Reusing it with another body/user,
or after the reservation starts/expires/is deleted, returns 409. Without a key,
a lost response can leave an abandoned reservation. Maintenance and bucket
lifecycle handle abandoned data. Queued start retries return the original options;
retries after running/terminal return 409, so poll the existing job.

## Polling, results and cancellation

Poll `GET /v1/jobs/{job_id}` every 3–5 seconds in the foreground; back off in the
background and resume on app launch. Treat these statuses as follows:

| Status | Client action |
|---|---|
| `awaiting_upload` | Finish upload, then request start |
| `queued` | Waiting for worker capacity |
| `running` | Show phase and progress; `eta_s` is a rough estimate or null |
| `succeeded` | Fetch `/v1/jobs/{id}/report` |
| `failed` | Display a retry option; record job ID and `error_code` for support |
| `cancelled` | Terminal; a new analysis needs a new reservation |
| `expired` | Reservation expired; upload again with a new reservation |

`progress` is 0–100 and may reset on a worker retry. Reports can be partial if
some clips fail. `summary.clips_done` counts successful clips; inspect session
facts and clip statuses rather than assuming every detected rally succeeded.
`rallies` counts analyzed clips, `strokes` are sampled estimates, and `errors`
reflect model judgments. These are not authoritative match statistics.

`GET /v1/jobs/{id}/report` returns `{job_id, summary, report, session}`. `report`
contains signed `report_html_url`, `session_json_url`, `report_markdown_url`,
optional `court_anchor_url` (null when unavailable), and `error_clips_count`
(number of stored error replay clips). `session` is a reduced server copy; use
`session_json_url` for the full pipeline document. API v1 has a stable HTTP
envelope; the internal session schema may gain fields.

Load the HTML signed URL directly in WKWebView/Android WebView without account
credentials. It embeds CSS, images, and short clips and can be large. Disable
unneeded JavaScript/native bridges and restrict external navigation. Signed URLs
expire after one hour by default; fetch the report endpoint again for fresh URLs.
They are bearer credentials: anyone holding a URL can use it until expiry.
The authenticated `/report/report.html` route returns a 307 to the same storage
URL; do not forward an account Authorization header across that redirect.

## Error replay clips

When `options.error_clips` is enabled (the default), the worker cuts a short
browser- and mobile-playable **H.264/AAC MP4** (`-movflags +faststart`, up to
720p, preserving audio when present) centered on every marked error **before**
the full source video is cleaned up (`DELETE_SOURCE_AFTER_ANALYSIS`). This lets
your app link each error listed in a report directly to just the few seconds
before and after that stroke, without retaining or streaming the full recording.

### List and filter errors (`GET /v1/jobs/{id}/clips`)

```bash
curl --fail-with-body "https://your-api.example/v1/jobs/${JOB_ID}/clips?min_severity=medium" \
  -H "Authorization: Bearer ${COURTSIDE_API_KEY}" \
  -H "X-Courtside-User-Id: ${APP_USER_ID}"
```

Optional query parameters:

| Parameter | Values | Purpose |
|---|---|---|
| `min_severity` | `low` \| `medium` \| `high` | Return errors at or above this severity |
| `player` | `near` \| `far` \| `unknown` | Filter by player side |
| `code` | e.g. `contact_point_late`, `net` | Match raw/canonical flag code or primary error code |
| `court_cell` | e.g. `z5:B-R` | Return errors from one error-matrix cell |
| `has_clip` | `true` \| `false` | Filter to entries that have a stored MP4 clip |
| `include_urls` | `true` (default) \| `false` | Omit presigned URLs for metadata-only lists |

Example response:

```json
{
  "job_id": "2c8d3b0b-...",
  "video_duration_s": 2416.6,
  "total_errors": 66,
  "clips_available": 60,
  "clips": [
    {
      "id": "c014_s02",
      "clip_index": 14,
      "stroke_index": 2,
      "t_s": 143.05,
      "t_anchor": 142.55,
      "rally_start_s": 138.0,
      "rally_end_s": 148.5,
      "player": "near",
      "stroke": "forehand",
      "outcome": "in_play",
      "received": "difficult",
      "unforced": false,
      "severity": "high",
      "causes": ["flag", "poor_contact"],
      "primary_code": "poor_balance",
      "flags": [
        {
          "kind": "technique",
          "code": "poor_balance",
          "canonical_code": "poor_balance",
          "severity": "high",
          "evidence": "Player loses balance on wide reach."
        }
      ],
      "court_cell": "z5:B-R",
      "contact_zone": "shoulder_to_head",
      "contact_quality": "poor",
      "window": {
        "pre_s": 3.0,
        "post_s": 3.0,
        "start_s": 139.55,
        "end_s": 145.55,
        "duration_s": 6.0,
        "marker_offset_s": 3.0
      },
      "has_clip": true,
      "content_type": "video/mp4",
      "size_bytes": 532480,
      "clip_url": "https://storage.example/...",
      "expires_at": "2026-12-06T23:30:00Z"
    }
  ]
}
```

### Playback and integration notes

- **Direct player streaming:** Pass `clip_url` straight to `<video>`, `AVPlayer`,
  or `ExoPlayer`. Object storage serves MP4 clips with native HTTP `Range` (`206
  Partial Content`) seeking. **Never forward Courtside `Authorization` or
  `X-Courtside-User-Id` headers to `clip_url`.**
- **Single-clip redirect (`GET /v1/jobs/{id}/clips/{clip_id}`):** Stable
  authenticated endpoint that responds `307 Temporary Redirect` to a fresh
  signed MP4 URL. Add `?download=1` to force `Content-Disposition: attachment`
  for sharing clips. Do not forward account credentials across the redirect.
- **Marking the error moment on your scrubber:** Use `window.marker_offset_s`
  (seconds from the start of the clip to the flagged contact) to highlight the
  exact error moment on your player timeline or offer a "Jump to error" button.
  Near the start of a recording (`t_anchor < clip_pre_s`), `marker_offset_s` is
  smaller than `pre_s`.
- **URL expiry:** `clip_url` shares `DOWNLOAD_URL_TTL_S` (default 1 hour) and
  reports `expires_at`. Re-call `GET /v1/jobs/{id}/clips` (or fetch
  `/v1/jobs/{id}/clips/{clip_id}`) to refresh expired links.
- **Capping & prioritization:** When a match has more marked errors than
  `options.max_error_clips` (default `60`, max `200`), clips are cut for the
  highest-impact errors first (ball-outcome errors and highest severity). All
  remaining errors still appear in `clips` with `has_clip: false` and their
  exact `t_s` timestamps.
- **Privacy & erasure:** Error clips are stored under the job's report prefix
  (`reports/{account_id}/{job_id}/...`) and are automatically purged along with
  reports on `DELETE /v1/jobs/{id}` and `REPORT_RETENTION_DAYS` sweeps.

`POST /v1/jobs/{id}/cancel` cancels queued/reserved jobs immediately and requests
interruption of running work. Poll until terminal. Already-paid inference cannot
be refunded by cancellation. `GET /v1/jobs?limit=25&before=<next_cursor>` lists
the authenticated account/user's jobs newest first; URL-encode the timestamp cursor. List responses omit
signed artifact URLs. `/v1/jobs/{id}/logs` is a support endpoint, not UI copy.

## Usage, export, and deletion

`GET /v1/jobs/{id}/usage` reports confirmed provider cost separately from unresolved
reservations; `cost_usd` includes both. It is not an invoice. For data access, call
`GET /v1/jobs/{id}/export` to obtain job/session metadata and available signed
artifacts, and download artifacts before their URLs expire.

`DELETE /v1/jobs/{id}` returns 202, hides the job immediately, requests cancellation,
and schedules content erasure. Poll `GET /v1/deletions/{id}` with the same user ID.
Erasure includes live objects/versions, multipart uploads, checkpoints, and stored
content; opaque ownership/accounting/audit records remain. Old signed PUTs can
survive temporarily, so cleanup remains pending until the original upload window
plus a five-minute margin ends. Backup/provider retention is an operator policy;
see [deletion operations](OPERATIONS.md#deletion-and-retention).

## Errors and retries

| HTTP | Meaning |
|---|---|
| 400 | Missing/invalid user identity or invalid upload plan/completion, such as missing multipart size or using single PUT above 5 GiB |
| 401 | Missing, invalid, or revoked account key |
| 403 | Disabled account or invalid admin token |
| 404 | Unknown/deleted job, or job belonging to another account/user |
| 409 | Upload missing, idempotency conflict, or state transition not allowed; poll the job |
| 402 | Monthly spend plus unresolved reservations reached the account cap |
| 413 | Source too large |
| 422 | Request validation failed (including an unapproved webhook host) |
| 429 | Account concurrency/pending-upload limit or hourly upload/start allowance; wait for capacity/window reset |
| 5xx | Service/dependency error; retry reads with bounded backoff |

FastAPI errors use `detail`, which may be a string or validation-error array.
Do not display raw backend logs to app users. Network uncertainty on a mutating
request should be resolved by checking the known job first.

## Optional webhooks

Configure `WEBHOOK_SECRET` and `WEBHOOK_ALLOWED_HOSTS=api.your-company.example`
on the service, then pass `webhook_url` to start. Hosts are an exact allowlist
(no wildcards), HTTPS port 443 only; credentials, fragments, redirects, and
ambient HTTP proxies are rejected/disabled. Only allow domains controlled by
your backend team, not tenant-controlled hosts. Apply network egress controls
if your environment requires protection against compromised DNS.

The worker POSTs a `job.completed` event with stable `delivery_id`, `job_id`, `status`, `phase`,
`progress`, `error_code`, optional cost/counts, and `finished_at`.
Verify before parsing/acting:

```text
X-Courtside-Signature: t=<unix-seconds>,v1=<hex>
expected = HMAC-SHA256(WEBHOOK_SECRET, ASCII(t) + "." + raw_request_body)
```

Use constant-time comparison and reject timestamps outside ±300 seconds.
`courtside_api.webhooks.verify` is a Python reference. Deduplicate by
`delivery_id`, return 2xx promptly, then poll the authoritative job and send
your push notification. The secret is deployment-wide and should be shared only
with your trusted backend, not with individual customers.

A durable Postgres outbox retries delivery across worker restarts, up to five
attempts by default. Lost responses can produce duplicates. Exhausted or permanent
failures remain recorded; an operator can replay failed events after fixing the
receiver. Deletion removes pending callbacks, though an in-flight request can
still arrive. Polling remains necessary for app recovery.

## TennisError extensions (Job 1 `chart_attach` & Job 2 `gpu_track`)

The v1 API remains fully backward compatible with existing `vlm_analyze` jobs
while adding opt-in routes and fields for TennisError's external-chart clip
attachment (Job 1, zero VLM/OpenRouter calls) and GPU tracking (Job 2, routed
to `worker_kind='gpu'` workers).

### Job options and queue routing

Pass `options.job_type` on `POST /v1/jobs/{job_id}/start`:

| Field | Default | Purpose |
|---|---|---|
| `job_type` | `"vlm_analyze"` | `"vlm_analyze"` (CPU VLM), `"chart_attach"` (CPU full-quality clips, zero VLM), or `"gpu_track"` (GPU worker tier) |
| `full_quality` | `false` | Cut native-resolution error clips with no downscaling or auto-cropping (CRF 18) |
| `allow_clip_download` | server default (`false` for TennisError jobs) | Gate `?download=1` attachment downloads; `false` returns `403` (report-only playback) |
| `clip_post_result_s` | `null` | Hold duration after ball bounce / net contact (seconds) |
| `clip_flight_s` | `null` | Fallback ball flight duration when `t_result_s` is unknown (seconds) |
| `retain_source_after_job` | `false` | Keep the uploaded full-quality source video after completion so follow-up jobs (e.g. `gpu_track`) can run; explicit `DELETE /v1/jobs/{job_id}` still erases everything |
| `tracked_player` | `null` | `TrackedPlayerProfile` (`player_id`, `shirt_color`, `handedness`, optional opponent profile) |
| `manifest_key` | `null` | Storage key returned by `POST /v1/jobs/{job_id}/manifest` |

When uploading full-resolution TennisError source video, include
`"full_quality": true, "job_type": "chart_attach"` (or `"gpu_track"`) on
`POST /v1/uploads` so oversized-upload guidance instructs callers to use
multipart upload rather than downscaling to 720p.

### Attach an external charted manifest (`POST /v1/jobs/{job_id}/manifest`)

Upload a `tenniserror.v1` `ChartedMatchManifest` JSON while the job is
`awaiting_upload`. The endpoint enforces `len(errors) == expected_error_count`
and rejects duplicate `error_id` values (`422`), stores the immutable manifest
under `manifests/{account_id}/{job_id}/chart_manifest.json`, and persists
`options.manifest_key` for the worker.

### Thumbnails, marked evidence clips, and QA reviews

`GET /v1/jobs/{job_id}/clips` includes optional backward-compatible fields on
each `ErrorClip`:

- `thumbnail_url` / `thumbnail_offset_s`: contact JPEG extracted from the cut MP4 itself
- `evidence_clip_url`: marked GPU evidence MP4 clip when present (`evidence_clips/{error_id}.mp4`)
- `qa_status` (`"pending" | "attached" | "needs_review" | "flagged"`), `qa_reasons`, `qa_notes`
- `download_allowed`: mirrors whether `?download=1` is permitted
- `tenniserror_taps`: optional 7-tap metadata (uncertain fields stay `value: null`)

New routes:

- `GET /v1/jobs/{job_id}/clips/{clip_id}/thumbnail` — `307` redirect to presigned contact JPEG.
- `GET /v1/jobs/{job_id}/clips/{clip_id}/evidence` — `307` redirect to presigned evidence MP4; `?download=1` returns `403` when `allow_clip_download` is `false`.
- `POST /v1/jobs/{job_id}/clips/{clip_id}/qa` — append a reviewer QA decision (`status`, `reasons`, `notes`, `reviewed_by`). Substitution is structurally forbidden (`substituted` is always `false`) and error counts are never altered.
- `GET /v1/jobs/{job_id}/report/{artifact}` now also serves `chart_manifest.json` and `error_clips_qa.json`.

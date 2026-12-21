# Courtside × TennisError Integration & Operations Guide

This guide covers the **TennisError** extension added alongside Courtside's
existing VLM coaching pipeline. Existing VLM analysis (`courtside match.mp4`),
legacy schemas (`courtside/schema.py`), and CPU API deployments remain intact.

- **Job 1 (`chart_attach`)**: Ingests an existing trusted charted error list
  (`ChartedMatchManifest` JSON or CSV), cuts **full-quality, uncropped**
  per-error MP4 clips, extracts contact thumbnails directly from each cut clip,
  runs automated QA, and attaches clips 1:1 to report rows. **Zero VLM calls**
  and **zero OpenRouter spend**.
- **Job 2 (`gpu_track`, optional)**: Runs frame-by-frame **TrackNetV4 Type B**
  ONNX ball tracking with honest occlusion/exit handling, singles/service-box
  court homography, EMA-smoothed changeover-proof player detection & identity
  (shirt color + handedness), serve/point state machine, uncertainty-gated
  7-tap measurements, and marked evidence clips.

---

## 1. Honest AI & Schema Guarantees

Every TennisError job enforces five structural invariants in code
([courtside/tenniserror_schema.py](../courtside/tenniserror_schema.py),
[courtside/tracking/ball_tracker.py](../courtside/tracking/ball_tracker.py),
[courtside/tracking/overlay.py](../courtside/tracking/overlay.py)):

1. **Blank = uncertain, never guessed**: Every tap field uses
   `MeasuredValue[T]`. Whenever `value is None`, `uncertain=True` is enforced
   automatically; the pipeline never fabricates a guess.
2. **Flag, never substitute**: `ClipQARecord.substituted` and the Postgres
   `clip_qa_reviews.substituted` column are structurally `false`
   (`Literal[False]` / `CHECK (substituted = false)`). Missing or bad
   timestamps are flagged with structured reasons — never clamped or replaced
   with another shot or rally.
3. **Immutable error count**: `len(errors) == manifest.expected_error_count`.
   Charted rows are never dropped, merged, or deduplicated.
4. **Separate serve schema**: `TennisErrorServeRow` is stored in
   `manifest.serves` and never mixed into 7-tap error counts (a missed 1st serve
   is never counted as a double fault).
5. **Honest ball tracking states**: Every tracked frame carries one of four
   states — `observed`, `occluded`, `out_of_frame`, or `lost`.
   - Coordinates (`x_px`, `y_px`) are strictly `null` whenever
     `state != "observed"`.
   - `refine_exit_states()` demotes static false-positive runs (logos, lights,
     line artifacts) to `lost` and marks gaps as `out_of_frame` only when the
     ball exits from the frame edge (within edge margin) or via velocity-based
     boundary exit — keeping mid-court net stops honestly `occluded`.
   - Evidence overlays draw the ball trajectory trail strictly on `observed`
     frames so the top HUD status pill always matches what is drawn on screen.

---

## 2. Enabling TrackNetV4 Type B ONNX & GPU Tracking

### Install the tracking extra

```bash
# Apple Silicon (CoreML + MPS) or CPU:
python -m pip install -e '.[tracking]'

# NVIDIA CUDA hosts (replace CPU onnxruntime with GPU build):
python -m pip install -e '.[tracking]'
python -m pip install --force-reinstall onnxruntime-gpu

# Verify device resolution & available ONNX Runtime providers:
python -c "
import onnxruntime as ort
from courtside.tracking import resolve_device, tracking_available
from courtside.tracking.ball_tracker import select_onnx_providers
print('device:', resolve_device('auto'), 'tracking:', tracking_available())
print('ort providers:', select_onnx_providers(ort.get_available_providers()))
"
```

### ONNX Runtime provider priority

`TrackNetONNXBackend` automatically selects the fastest available ONNX Runtime
execution provider in priority order:

1. `CoreMLExecutionProvider` (Apple Silicon — ~150–200+ FPS on M-series Macs)
2. `CUDAExecutionProvider` (NVIDIA GPUs)
3. `CPUExecutionProvider` (fallback)

### Obtaining & placing the TrackNetV4 Type B weights

`TrackNetONNXBackend` expects a TrackNetV4 Type B temporal heatmap ONNX model:

- **Input**: `float32 (B, 9, 288, 512)` in `[0.0, 1.0]`, RGB channel order,
  3 consecutive frames stacked in NCHW (`frame0_RGB, frame1_RGB, frame2_RGB`).
- **Output**: `float32 (B, 3, 288, 512)` sigmoid heatmaps, one per input frame.

To convert the official MIT-licensed **TrackNetV4 New Tennis Type B** Keras
checkpoint (`best_model_V2_NF_RIO_1m_e8.keras`) to ONNX:

```bash
mkdir -p weights
# In an environment with keras/tensorflow + tf2onnx installed, export the
# Type B checkpoint to ONNX with NCHW input (B, 9, 288, 512) and place it at:
#   weights/tracknetv4_type_b_tennis.onnx
```

`weights/` and `*.onnx` / `*.keras` files are gitignored and never committed.

### Model weight resolution order

`resolve_ball_model_path()` checks locations in strict priority order:

1. `--ball-model <path>` CLI flag (or `ball_model=...` in Python)
2. `COURTSIDE_TRACKNET_ONNX` environment variable
3. `COURTSIDE_TRACKNET_WEIGHTS` environment variable (backward-compat alias)
4. Auto-discovered `weights/tracknetv4_type_b_tennis.onnx` in the working directory

If neither `onnxruntime` nor ONNX weights are present, `create_ball_backend()`
falls back cleanly to `MotionColorFallbackBackend` (OpenCV 3-frame double
differencing + HSV contour detection).

---

## 3. CLI Quickstart & Flag Reference

```bash
# Job 1: Full-quality clip attach from a trusted JSON manifest (no VLM / no OpenRouter key)
courtside match.mp4 \
  --attach-chart test_match_40.json \
  --full-quality \
  --pre-pad 2.0 \
  --post-pad 1.5

# Job 1 from CSV (supply tracked player identity for CSV ingestion)
courtside match.mp4 \
  --attach-chart errors.csv \
  --full-quality \
  --tracked-shirt white \
  --tracked-hand left

# Job 1 + Job 2 GPU tracking with explicit TrackNetV4 ONNX model
courtside match.mp4 \
  --attach-chart test_match_40.json \
  --full-quality \
  --gpu-track \
  --device auto \
  --ball-model weights/tracknetv4_type_b_tennis.onnx \
  --eval-ground-truth test_match_40.json

# Run standalone 40-error acceptance evaluation harness
python -m courtside.eval_harness test_match_40.json match_courtside/ \
  --src-width 1920 --src-height 1080 \
  --contact-margin 0.5 --ssim-threshold 0.95
```

| Flag | Alias(es) | Default | Description |
|---|---|---|---|
| `--attach-chart MANIFEST` | — | `None` | Job 1 mode: attach external JSON/CSV manifest, bypassing `segment.py` and VLM |
| `--full-quality` | — | `False` | Cut native-resolution, uncropped H.264/AAC CFR clips with two-stage frame-accurate seek |
| `--clip-crf CRF` | — | `18` | H.264 CRF quality for `--full-quality` clips |
| `--clip-codec CODEC` | — | `libx264` | Video encoder (`libx264` default; `h264_videotoolbox` optional on macOS) |
| `--clip-pre SEC` | `--pre-pad` | `2.0` (`chart_attach`) / `3.0` (legacy) | Seconds before `t_contact_s` |
| `--clip-post-result SEC` | `--post-pad` | `1.5` | Seconds held **after** bounce/net result |
| `--clip-flight SEC` | — | `1.8` | Fallback ball-flight duration when `t_result_s` is omitted |
| `--allow-clip-download` | `--allow-download` | `False` | Enable clip downloads / `Content-Disposition: attachment` |
| `--no-download` | — | default | Report-only streaming playback (`?download=1` returns `403`) |
| `--gpu-track` | — | `False` | Run Job 2 tracking (`courtside.tracking.run_gpu_tracking`) |
| `--device` | — | `auto` | `auto` \| `mps` \| `cuda` \| `cpu` |
| `--ball-model ONNX` | — | auto | TrackNetV4 ONNX weights path (overrides `COURTSIDE_TRACKNET_ONNX` / `COURTSIDE_TRACKNET_WEIGHTS` / auto-discovery) |
| `--player-name NAME` | — | `None` | Tracked player full name (required before `--gpu-track` charting) |
| `--tracked-shirt COLOR` | `--player-shirt` | `None` | Tracked player shirt colour from the 11-colour TEM palette |
| `--player-shorts COLOR` | — | `None` | Tracked player shorts/skirt colour from the 11-colour TEM palette |
| `--player-headwear CHOICE` | — | `None` | Tracked player headwear (11-colour TEM palette or `'no hat'`) |
| `--tracked-hand` | `--player-hand`, `--handedness` | `None` | `left` \| `right` handedness (never defaulted) |
| `--match-date DATE` | — | `None` | Optional match date (e.g. `2026-12-21`) |
| `--opponent-shirt COLOR` | — | `None` | Opponent shirt colour from the 11-colour TEM palette |
| `--opponent-headwear CHOICE` | — | `None` | Opponent headwear (11-colour TEM palette or `'no hat'`) |
| `--opponent-name NAME` | — | `None` | Optional opponent name (used to title opponent weaknesses & game plan) |
| `--eval-ground-truth MANIFEST` | — | `None` | Run acceptance evaluation harness after processing |

### Pose weights (`yolo11n-pose.pt`) & player tracking (Python API)

By default, `run_gpu_tracking()` auto-detects singles/service lines via
`court_geom.py`, runs YOLO11n-pose player detection & multi-region outfit
identity matching via `player_id.py`, and passes the matched tracked player's
pose at contact (`contact_pose`) into `build_7tap_measurement()` (leaving
`contact_pose=None` whenever identity is uncertain).

**Why `yolo11n-pose.pt` is not committed to git:** this repository is
MIT-licensed while Ultralytics `yolo11n-pose.pt` is separately licensed
(AGPL-3.0 / Enterprise; see [third-party licensing](third-party.md)), and
binary model weights (`*.pt`, `weights/`) are gitignored.

**Pose weight resolution order:**
1. Explicit `pose_model` argument to `run_gpu_tracking()`
2. `COURTSIDE_POSE_MODEL` environment variable
3. Local auto-discovery (`weights/yolo11n-pose.pt`, `yolo11n-pose.pt`, `/opt/courtside/yolo11n-pose.pt`)
4. **Automatic first-run download:** when `ultralytics` is installed and no local
   file is present, `detect_court_players()` automatically downloads
   `yolo11n-pose.pt` (~6 MB) into `weights/yolo11n-pose.pt` (disable with
   `COURTSIDE_POSE_AUTO_DOWNLOAD=0` or `COURTSIDE_OFFLINE=1`).

To pre-fetch `yolo11n-pose.pt` explicitly before running offline:

```bash
mkdir -p weights && curl -fsSL -o weights/yolo11n-pose.pt \
  https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n-pose.pt
```

To supply known court corners explicitly (e.g. fixed-camera club installations):

```python
from courtside.tracking import run_gpu_tracking

summary = run_gpu_tracking(
    manifest,
    "match.mp4",
    "match_courtside",
    device="auto",
    ball_model="weights/tracknetv4_type_b_tennis.onnx",
    manual_corners=[(x_tl, y_tl), (x_tr, y_tr), (x_br, y_br), (x_bl, y_bl)],
)
```

---

## 4. REST API Reference & `curl` Examples

All account-authenticated endpoints require:
- `Authorization: Bearer $COURTSIDE_API_KEY`
- `X-Courtside-User-Id: <verified-user-id>`

### Endpoint summary

| Method & Path | Purpose |
|---|---|
| `POST /v1/uploads` | Reserve a job and get presigned S3/R2 upload URL(s). Accepts `job_type` (`vlm_analyze` \| `chart_attach` \| `gpu_track`) and `full_quality`. |
| `POST /v1/uploads/{job_id}/complete` | Finalize a multipart upload. |
| `POST /v1/jobs/{job_id}/manifest` | Validate and attach a `ChartedMatchManifest` JSON while job is `awaiting_upload`. Returns `manifest_key`. |
| `POST /v1/jobs/{job_id}/start` | Queue the job with `options.job_type`, `options.manifest_key`, `options.full_quality`, etc. |
| `GET /v1/jobs/{job_id}` | Poll status (`queued` → `running` → `succeeded` / `failed`), `error_code`, and `summary`. |
| `GET /v1/jobs/{job_id}/clips` | List errors with presigned `clip_url`, `thumbnail_url`, `evidence_clip_url`, `qa_status`, `qa_reasons`, `download_allowed`, and `tenniserror_taps`. |
| `GET /v1/jobs/{job_id}/clips/{clip_id}` | `307` redirect to signed error MP4. `?download=1` returns `403` unless `allow_clip_download=true`. |
| `GET /v1/jobs/{job_id}/clips/{clip_id}/thumbnail` | `307` redirect to signed contact JPEG thumbnail extracted from the cut clip. |
| `GET /v1/jobs/{job_id}/clips/{clip_id}/evidence` | `307` redirect to signed marked GPU evidence MP4 (`gpu_track` jobs). `?download=1` gated by `allow_clip_download`. |
| `POST /v1/jobs/{job_id}/clips/{clip_id}/qa` | Record an immutable-substitution QA review (`pending` \| `attached` \| `needs_review` \| `flagged`). |

### Step-by-step `curl` walkthrough

```bash
BASE="http://localhost:8080"
AUTH=(-H "Authorization: Bearer $COURTSIDE_API_KEY" -H "X-Courtside-User-Id: coach-42")

# 1. Reserve a full-quality upload for a TennisError job
UPLOAD=$(curl -fsS -X POST "$BASE/v1/uploads" "${AUTH[@]}" \
  -H "Content-Type: application/json" \
  -d '{
    "filename": "match.mp4",
    "content_type": "video/mp4",
    "full_quality": true,
    "job_type": "gpu_track"
  }')
JOB_ID=$(echo "$UPLOAD" | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")
UPLOAD_URL=$(echo "$UPLOAD" | python3 -c "import sys,json; print(json.load(sys.stdin)['upload_url'])")

# 2. Upload the video directly to S3 / Cloudflare R2 (do NOT send Authorization header)
curl -fsS -X PUT -H "Content-Type: video/mp4" --upload-file match.mp4 "$UPLOAD_URL"

# 3. Attach the ChartedMatchManifest JSON (enforces len(errors) == expected_error_count & unique error_id)
MANIFEST_RESP=$(curl -fsS -X POST "$BASE/v1/jobs/$JOB_ID/manifest" "${AUTH[@]}" \
  -H "Content-Type: application/json" \
  --data-binary @test_match_40.json)
MANIFEST_KEY=$(echo "$MANIFEST_RESP" | python3 -c "import sys,json; print(json.load(sys.stdin)['manifest_key'])")

# 4. Start the job (job_type: "chart_attach" for CPU Job 1, or "gpu_track" for GPU Job 2)
curl -fsS -X POST "$BASE/v1/jobs/$JOB_ID/start" "${AUTH[@]}" \
  -H "Content-Type: application/json" \
  -d "{
    \"options\": {
      \"job_type\": \"gpu_track\",
      \"full_quality\": true,
      \"manifest_key\": \"$MANIFEST_KEY\",
      \"clip_pre_s\": 2.0,
      \"clip_post_result_s\": 1.5,
      \"allow_clip_download\": false,
      \"retain_source_after_job\": true
    }
  }"

# 5. Poll until status is "succeeded" (or "failed")
curl -fsS "$BASE/v1/jobs/$JOB_ID" "${AUTH[@]}"

# 6. List clips, thumbnails, evidence clips, QA status, and 7-tap metadata
curl -fsS "$BASE/v1/jobs/$JOB_ID/clips" "${AUTH[@]}"

# 7. Fetch a single clip, thumbnail, or marked evidence clip (follow 307 without forwarding Auth)
curl -fsS -i "$BASE/v1/jobs/$JOB_ID/clips/err_001" "${AUTH[@]}"
curl -fsS -i "$BASE/v1/jobs/$JOB_ID/clips/err_001/thumbnail" "${AUTH[@]}"
curl -fsS -i "$BASE/v1/jobs/$JOB_ID/clips/err_001/evidence" "${AUTH[@]}"

# 8. Submit a human QA review (Approve or Flag; substituted is structurally false)
curl -fsS -X POST "$BASE/v1/jobs/$JOB_ID/clips/err_001/qa" "${AUTH[@]}" \
  -H "Content-Type: application/json" \
  -d '{
    "status": "flagged",
    "reasons": ["ball_occluded_at_result"],
    "notes": "Net post blocks bounce view",
    "reviewed_by": "coach-42"
  }'
```

### Response shapes & error codes

- **`POST /v1/jobs/{job_id}/manifest`** returns `AttachManifestResponse`:
  `{ job_id, manifest_key, match_id, expected_error_count, errors_count, serves_count }`.
- **`GET /v1/jobs/{job_id}/clips`** returns `ErrorClipList` where each
  `ErrorClip` includes `clip_url`, `thumbnail_url`, `thumbnail_offset_s`,
  `evidence_clip_url`, `qa_status`, `qa_reasons`, `qa_notes`,
  `download_allowed`, and `tenniserror_taps`.
- **`POST /v1/jobs/{job_id}/clips/{clip_id}/qa`** returns `ClipQAReviewResponse`:
  `{ id, job_id, clip_id, status, reasons, notes, reviewed_by, reviewed_at, substituted: false }`.

| HTTP / Worker Code | Meaning |
|---|---|
| `402 Payment Required` | Account monthly spend/reservation cap reached on `/start`. |
| `403 Forbidden` | `?download=1` requested on `/clips/{id}` or `/evidence` while `allow_clip_download=false`. |
| `404 Not Found` | Unknown job, clip, thumbnail, or evidence clip. |
| `409 Conflict` | Job not `awaiting_upload` (on `/manifest`), upload missing (on `/start`), or job not `succeeded` (on clip reads). |
| `413 Payload Too Large` | Uploaded video exceeds `MAX_UPLOAD_BYTES`. |
| `422 Unprocessable Entity` | `gpu_track` requested while `ENABLE_GPU_TRACKING=false`, manifest count mismatch / duplicate `error_id`, or `code: "incomplete_player_identification"` with `missing_fields` when required Singles Player Identification fields are missing. |
| `429 Too Many Requests` | Concurrent job limit reached for account. |
| Worker `error_code: "missing_manifest"` | `chart_attach` or `gpu_track` job reached worker without `manifest_key`. Worker fails fast and refuses to enter the VLM pipeline. |

---

## 5. `ChartedMatchManifest` Format (JSON & CSV)

Pure-Python/Pydantic models live in
[courtside/tenniserror_schema.py](../courtside/tenniserror_schema.py) (zero
`cv2`, `torch`, `ultralytics`, or `numpy` imports — safe for `api/`).
Ingestion lives in [courtside/chart_ingest.py](../courtside/chart_ingest.py).

### Singles Player Identification (Hard Pre-Charting Gate)

Before any singles match video can start charting (`POST /v1/jobs/{job_id}/manifest`,
`POST /v1/jobs/{job_id}/start` with `job_type: "gpu_track"`, or `run_gpu_tracking()`),
all 7 required **Singles Player Identification** fields must be explicitly provided.
Nothing is pre-selected or defaulted (especially `handedness`).

| Field | Entity | Required | Allowed values |
|---|---|---|---|
| `player_name` | Tracked player | **Yes** | Non-empty string (the player who receives the error report) |
| `handedness` | Tracked player | **Yes** | `"left"` \| `"right"` (never pre-selected; determines FH vs BH — for a left-hander, backhand is on their own right side) |
| `shirt` (`shirt_color`) | Tracked player | **Yes** | 11-colour palette below |
| `shorts` (`shorts_color`) | Tracked player | **Yes** | 11-colour palette below (shorts / skirt) |
| `headwear` | Tracked player | **Yes** | `"no hat"` or any of the 11 colours below |
| `match_date` | Match | Optional | Date string (e.g. `"2026-12-21"`) |
| `opponent.shirt` (`opponent_shirt_color`) | Opponent | **Yes** | 11-colour palette below |
| `opponent.headwear` (`opponent_headwear`) | Opponent | **Yes** | `"no hat"` or any of the 11 colours below |
| `opponent.name` (`opponent_name`) | Opponent | Optional | Used to title opponent weaknesses & game plan (opponent gets no error report) |

**Exact 11-colour clothing palette (`ClothingColor`):**
`white`, `black`, `grey` (`"gray"` normalized to `"grey"`), `navy`, `blue`, `red`, `pink`, `green`, `yellow`, `orange`, `purple`.
**Headwear (`HeadwearChoice`):** `"no hat"` or any of the 11 colours above.

**Runtime identification rules (`courtside/tracking/player_id.py`):**
- Players are matched across changeovers strictly by multi-part clothing (`shirt` + `shorts` + `headwear` vs opponent `shirt` + `headwear`), **never** by near/far court end.
- Same-shirt players are separated via shorts and headwear.
- If outfits conflict or are indistinguishable (e.g. identical outfits on both players) or handedness/contact side is ambiguous, the pipeline marks the observation `uncertain: true` (`player_id: null` / `wing.value: null`) rather than guessing.

**Example HTTP `422` pre-charting gate rejection:**

```json
{
  "detail": {
    "code": "incomplete_player_identification",
    "message": "Incomplete Singles Player Identification — charting cannot start (missing required fields: shorts, headwear, opponent.headwear).",
    "missing_fields": ["shorts", "headwear", "opponent.headwear"],
    "invalid_fields": {}
  }
}
```

### JSON (`schema_version: "tenniserror.v1"`)

```json
{
  "schema_version": "tenniserror.v1",
  "match_id": "test_match_40",
  "video_filename": "match.mp4",
  "video_sha256": null,
  "tracked_player": {
    "player_id": "p1",
    "player_name": "Maddie",
    "shirt_color": "white",
    "shorts_color": "navy",
    "headwear": "no hat",
    "handedness": "left",
    "match_date": "2026-12-21",
    "opponent": {
      "shirt": "black",
      "headwear": "red",
      "name": "Elena"
    }
  },
  "expected_error_count": 40,
  "errors": [
    {
      "error_id": "err_001",
      "point_index": 1,
      "rally_index": 1,
      "player_id": "p1",
      "t_contact_s": 12.40,
      "t_result_s": 13.65,
      "taps": {
        "ball_received": {"value": "normal", "uncertain": false, "source": "manual_chart"},
        "court_zone": {"value": 3, "uncertain": false, "source": "manual_chart"},
        "runway": {"value": "B", "uncertain": false, "source": "manual_chart"},
        "wing": {"value": "FH", "uncertain": false, "source": "manual_chart"},
        "strike_zone": {"value": 3, "uncertain": false, "source": "manual_chart"},
        "return_of_serve": {"value": false, "uncertain": false, "source": "manual_chart"},
        "result": {"value": "wide", "uncertain": false, "source": "manual_chart"}
      },
      "source_row_ref": "sheet_row_1"
    }
  ],
  "serves": [
    {
      "serve_id": "srv_001",
      "point_index": 1,
      "player_id": "p1",
      "t_s": 5.1,
      "serve_number": 1,
      "court": {"value": "deuce", "uncertain": false, "source": "manual_chart"},
      "missed": {"value": true, "uncertain": false, "source": "manual_chart"},
      "intended_direction": {"value": "wide", "uncertain": false, "source": "manual_chart"},
      "double_fault": false,
      "source": "manual_chart"
    }
  ],
  "metadata": {"video_duration_s": 5400.0}
}
```

### TennisError 7-Tap Schema

| Tap | Allowed Values | Notes |
|---|---|---|
| `ball_received` | `easy` \| `normal` \| `difficult` \| `null` | Derives `error_class`: `easy`/`normal` → `unforced`, `difficult` → `forced` |
| `court_zone` | `1`..`5` \| `null` | **Player standing position**: 1=net, 2=mid-court, 3=at baseline, 4=baseline to 6 ft behind, 5=deep/fence |
| `runway` | `A` \| `B` \| `C` \| `D` \| `null` | Lateral lane across court (optional `runway_side`: `left`/`right`) |
| `wing` | `FH` \| `BH` \| `null` | Forehand / Backhand |
| `strike_zone` | `1`..`5` \| `null` | Ball contact height zone |
| `return_of_serve` | `true` \| `false` \| `null` | Whether the error occurred on return of serve |
| `result` | `net` \| `wide` \| `long` \| `null` | Error outcome |

### CSV Ingestion

`load_manifest(path, tracked_player=...)` auto-detects `.csv` files, maps
flexible header aliases, and preserves every row 1:1 in input order. Blank
tokens (`""`, `none`, `null`, `n/a`, `na`, `uncertain`, `unknown`, `?`, `-`)
become `value=None, uncertain=True`.

| Field | Accepted CSV Header Aliases |
|---|---|
| `error_id` | `error_id`, `id`, `row_id` (defaults to `row_<N>` if blank) |
| `player_id` | `player_id`, `player` (defaults to `tracked_player.player_id`) |
| `point_index` / `rally_index` | `point_index`/`point`, `rally_index`/`rally` |
| `t_contact_s` | `t_contact_s`, `contact_s`, `timestamp_s`, `time_s`, `t_s` |
| `t_result_s` | `t_result_s`, `result_s`, `bounce_s` |
| `rally_start_s` / `rally_end_s` | `rally_start_s`, `rally_end_s` |
| `ball_received` | `ball_received`, `received` |
| `court_zone` | `court_zone`, `zone` |
| `runway` / `runway_side` | `runway`/`lane`, `runway_side` |
| `wing` | `wing`, `stroke_wing`, `side` |
| `strike_zone` | `strike_zone`, `contact_zone`, `height_zone` |
| `return_of_serve` | `return_of_serve`, `is_return`, `return` |
| `result` | `result`, `outcome`, `error_result` |
| `source_row_ref` | `source_row_ref`, `row_ref` |

---

## 6. QA Review Workflow ("Flag, Never Substitute")

Every charted row receives a `ClipQARecord`:

- **Statuses (`ClipQAStatus`)**: `pending` → `needs_review` (automated checks passed) → `attached` (human approved) or `flagged` (≥1 reason required).
- **Structural invariant**: `substituted` is always `false`.
- **Valid `ClipFlagReason` codes (14)**:
  `timestamp_missing`, `timestamp_out_of_range`, `source_video_missing`,
  `ffmpeg_cut_failed`, `thumbnail_extraction_failed`, `wrong_player`,
  `wrong_wing`, `wrong_shot_type`, `contact_not_visible`, `result_not_visible`,
  `ball_occluded_at_result`, `multiple_errors_ambiguous`,
  `chart_video_mismatch`, `other`.

Output artifacts under `<video>_courtside/` (and S3/R2 `report_prefix`):

- `chart_manifest.json` — immutable copy of the input manifest
- `error_clips/{error_id}.mp4` — clean full-quality clip
- `error_clips/{error_id}.jpg` — thumbnail extracted **from the cut MP4 itself**
- `error_clips_qa.json` — per-row status, timing, probe metadata, reasons, reviewer notes
- `evidence_clips/{error_id}.mp4` *(Job 2)* — full-resolution clip with occlusion-honest overlays
- `tracking/{error_id}.json` *(Job 2)* — per-frame ball observations (`x_px`/`y_px` strictly `null` when `state != "observed"`), events, and predicted 7-tap measurements
- `eval_report.json` & `eval_qa.html` — acceptance report and interactive manual QA checklist

---

## 7. Deployment: Database Migration, GPU Worker & S3 / Cloudflare R2

### Database migration (`004_tenniserror.sql`)

Startup applies checksummed migrations automatically via `db.bootstrap()`.
`api/courtside_api/migrations/004_tenniserror.sql` is idempotent and adds:

- `jobs.job_type` (`text NOT NULL DEFAULT 'vlm_analyze'`)
- `jobs.worker_kind` (`text NOT NULL DEFAULT 'cpu'`) + partial index `jobs_queue_kind_idx`
- `jobs.retain_source_after_job` (`boolean NOT NULL DEFAULT false`)
- `clip_qa_reviews` table with `CHECK (substituted = false)`

### Dedicated GPU worker (`api/Dockerfile.gpu`)

Build from the **repository root** (not `api/`):

```bash
docker build -f api/Dockerfile.gpu -t courtside-gpu-worker .
```

Run with TrackNetV4 weights mounted into the container:

```bash
docker run --gpus all --rm \
  -e DATABASE_URL="$DATABASE_URL" \
  -e WORKER_KIND=gpu \
  -e ENABLE_VLM=false \
  -e ENABLE_GPU_TRACKING=true \
  -e COURTSIDE_DEVICE=auto \
  -e COURTSIDE_TRACKNET_ONNX=/opt/courtside/tracknetv4_type_b_tennis.onnx \
  -e S3_BUCKET="$S3_BUCKET" \
  -e S3_ENDPOINT_URL="$S3_ENDPOINT_URL" \
  -e S3_PUBLIC_ENDPOINT_URL="$S3_PUBLIC_ENDPOINT_URL" \
  -e S3_REGION="auto" \
  -e S3_ACCESS_KEY_ID="$S3_ACCESS_KEY_ID" \
  -e S3_SECRET_ACCESS_KEY="$S3_SECRET_ACCESS_KEY" \
  -v /path/to/weights:/opt/courtside:ro \
  courtside-gpu-worker
```

- `WORKER_KIND=gpu` claims only `worker_kind='gpu'` (`job_type='gpu_track'`) jobs via `FOR UPDATE SKIP LOCKED`.
- `ENABLE_VLM=false` skips the `OPENROUTER_API_KEY` and provider-budget startup checks.
- Optional build arg `INSTALL_YOLO_WEIGHTS=true` bakes `yolo11n-pose.pt` into `/opt/courtside` (review [third-party licensing](third-party.md); for commercial deployments without AGPL obligations, use an MIT/Apache-2.0 ONNX person detector).

### S3 / Cloudflare R2 storage configuration

Courtside's worker is S3-compatible and works directly with **Cloudflare R2**
(zero egress fees for coach/player HD clip replays):

| Env Var | Example (Cloudflare R2) | Notes |
|---|---|---|
| `S3_BUCKET` | `courtside-clips` | Private bucket for uploads, manifests, clips, and reports |
| `S3_ENDPOINT_URL` | `https://<account-id>.r2.cloudflarestorage.com` | Internal S3 API endpoint |
| `S3_PUBLIC_ENDPOINT_URL` | `https://<account-id>.r2.cloudflarestorage.com` | Public endpoint used in presigned URLs |
| `S3_REGION` | `auto` | Default `auto` matches R2 |
| `S3_ACCESS_KEY_ID` | *(secret)* | R2 / S3 access key |
| `S3_SECRET_ACCESS_KEY` | *(secret)* | R2 / S3 secret key |
| `S3_FORCE_PATH_STYLE` | `false` | Set `true` for MinIO / Silo local stacks |

### Owner-decision config flags (SOW §9)

| Owner Decision | Python Constant / API Env | Default | Effect |
|---|---|---|---|
| 1. Job 1 vs Job 2 rollout | `ENABLE_VLM`, `ENABLE_GPU_TRACKING`, `WORKER_KIND` | `true`, `false`, `cpu` | Deploy `chart_attach` (zero GPU/OpenRouter) independently from `gpu_track` |
| 2. Pre-shot & post-result timing | `CLIP_PRE_SHOT_S`, `CLIP_POST_RESULT_S`, `CLIP_FLIGHT_FALLBACK_S` | `2.0s` / `1.5s` / `1.8s` | Pure config change; re-cut clips without code changes |
| 3. Download vs report-only | `ALLOW_CLIP_DOWNLOAD_DEFAULT` / `options.allow_clip_download` | `false` | Report-only playback; `?download=1` returns `403` |
| 4. Source video retention | `RETAIN_SOURCE_AFTER_ANALYSIS` / `options.retain_source_after_job` | `false` | Keep source video after Job 1 so Job 2 can run later; `DELETE /v1/jobs/{id}` still erases all data |

---

## 8. 40-Error Acceptance Gate (SOW §6)

`courtside/eval_harness.py` evaluates six criteria and writes `eval_report.json`
plus `eval_qa.html`:

| Criterion | Automated Check | Gate Requirement |
|---|---|---|
| **Coverage** | `len(rows) == expected_error_count`, zero missing/extra/duplicate IDs, zero `substituted=true`, every `flagged` row has ≥1 valid `ClipFlagReason` | **40/40 accounted for** (`attached` or validly `flagged`) |
| **Correct error & player** | 1:1 ID match, valid timestamps, `serves` excluded from 7-tap count, optional Job 2 shirt/handedness match | **100%** exact error & player (0 substitutions) |
| **Contact & result visibility** | `t_contact_s` strictly inside `[start_s + 0.5, end_s - 0.5]`, `clip_w == src_w` & `clip_h == src_h`, `end_s` covers flight + `post_result_s` | **100%** of `attached` clips |
| **Thumbnail match** | Extract frame from cut MP4 at `thumbnail_offset_s`, compute SSIM vs `error_clips/{id}.jpg` (`>= 0.95` default; skips cleanly when MP4 absent) | **100%** match cut clip |
| **Occlusion honesty (Job 2)** | Inspect all `tracking/{id}.json` frames: assert zero frames with `state != "observed"` have non-null `x_px`, `y_px`, or `ball_px` | **0 violations** |
| **Uncertainty calibration (Job 2)** | Per-tap `exact_match_rate`, `abstention_rate`, `wrong_confident_rate`, ECE & reliability buckets across all 7 taps | Tracked for owner sign-off; zero guessed values when uncertain |

Exit codes: `0` for `pass` or `needs_review`; `1` for `fail`.

# Courtside × TennisError Engineering & Operations Guide

This guide covers the **TennisError** extension added alongside Courtside's
existing VLM coaching pipeline. Existing VLM analysis (`courtside match.mp4`),
legacy schemas (`courtside/schema.py`), and CPU API deployments remain intact.

- **Job 1 (`chart_attach`)**: Ingests an existing trusted charted error list,
  cuts **full-quality, uncropped** per-error MP4 clips, extracts contact
  thumbnails directly from each cut clip, runs automated QA, and attaches clips
  1:1 to report rows. **Zero VLM calls** and **zero OpenRouter spend**.
- **Job 2 (`gpu_track`, optional)**: Runs frame-by-frame ball tracking with
  honest occlusion handling, singles/service-box court calibration,
  changeover-proof player identity (shirt color + handedness), serve/point
  state machine, uncertainty-gated 7-tap measurements, and marked evidence clips.

Core invariants enforced in code:
- **Blank = uncertain, never guessed** (`MeasuredValue.value is None` implies `uncertain=True`).
- **Flag, never substitute** (`ClipQARecord.substituted` is structurally `Literal[False]`).
- **Immutable error count** (`len(errors) == manifest.expected_error_count`; rows are never dropped, merged, or deduplicated).
- **Separate serve schema** (`TennisErrorServeRow` is never mixed into 7-tap error counts; a missed 1st serve is never counted as a double fault).

---

## 1. `ChartedMatchManifest` Format (JSON & CSV)

Pure-Python/Pydantic models live in [tenniserror_schema.py](../courtside/tenniserror_schema.py)
(zero `cv2`, `torch`, `ultralytics`, or `numpy` imports, safe for `api/`).
Ingestion lives in [chart_ingest.py](../courtside/chart_ingest.py).

### JSON (`schema_version: "tenniserror.v1"`)

```json
{
  "schema_version": "tenniserror.v1",
  "match_id": "test_match_40",
  "video_filename": "match.mp4",
  "video_sha256": null,
  "tracked_player": {
    "player_id": "p1",
    "display_name": "Tracked Player",
    "shirt_color": "white",
    "handedness": "left",
    "opponent_shirt_color": "black",
    "opponent_handedness": "right"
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
| `runway` | `A` \| `B` \| `C` \| `null` | Lateral movement: A=centre, B=one step wide, C=fully wide (optional `runway_side`: `left`/`center`/`right`) |
| `wing` | `FH` \| `BH` \| `null` | Resolved relative to `tracked_player.handedness` |
| `strike_zone` | `1`..`5` \| `null` | 1=above shoulder, 2=shoulder, 3=waist, 4=knee, 5=at/below ankle (`wrist_proxy` forbidden) |
| `return_of_serve` | `true` \| `false` \| `null` | First shot immediately after opponent's serve |
| `result` | `wide` \| `long` \| `net` \| `null` | Ball outcome |

### CSV Spreadsheet Export

`load_manifest_csv()` normalizes headers (case-insensitive, spaces/hyphens → underscores)
and preserves every row 1:1 in input order. Blank tokens (`""`, `none`, `null`, `n/a`,
`na`, `uncertain`, `unknown`, `?`, `-`) become `value=None, uncertain=True`.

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

## 2. CLI Flags & Common Workflows

```bash
# Job 1: Full-quality clip attach from trusted manifest (no VLM / no OpenRouter key needed)
courtside match.mp4 \
  --attach-chart test_match_40.json \
  --full-quality \
  --pre-pad 2.0 \
  --post-pad 1.5

# Job 1 from CSV (override player profile for CSV ingestion)
courtside match.mp4 \
  --attach-chart errors.csv \
  --full-quality \
  --tracked-shirt white \
  --tracked-hand left

# Job 1 + Job 2 GPU tracking (MPS on Apple Silicon M5 Max, CUDA on NVIDIA, CPU fallback)
courtside match.mp4 \
  --attach-chart test_match_40.json \
  --full-quality \
  --gpu-track \
  --device auto \
  --eval-ground-truth test_match_40.json

# Run standalone Section 6 acceptance harness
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
| `--tracked-shirt COLOR` | — | `None` | Tracked player shirt color override (used for CSV manifests) |
| `--tracked-hand` | — | `None` | `left` \| `right` handedness override |
| `--eval-ground-truth MANIFEST` | — | `None` | Run acceptance evaluation harness after processing |

---

## 3. QA Review Workflow ("Flag, Never Substitute")

Every charted row receives a `ClipQARecord`:
- **Statuses (`ClipQAStatus`)**: `pending` → `needs_review` (automated checks passed) → `attached` (human approved) or `flagged` (≥1 reason required).
- **Structural invariant**: `substituted` is always `false`. Missing/bad timestamps are **never** clamped or replaced with another shot or rally.
- **Valid `ClipFlagReason` codes (14)**:
  `timestamp_missing`, `timestamp_out_of_range`, `source_video_missing`,
  `ffmpeg_cut_failed`, `thumbnail_extraction_failed`, `wrong_player`,
  `wrong_wing`, `wrong_shot_type`, `contact_not_visible`, `result_not_visible`,
  `ball_occluded_at_result`, `multiple_errors_ambiguous`,
  `chart_video_mismatch`, `other`.

Output artifacts under `<video>_courtside/` (and S3 `report_prefix`):
- `chart_manifest.json` — immutable copy of the input manifest
- `error_clips/{error_id}.mp4` — clean full-quality clip
- `error_clips/{error_id}.jpg` — thumbnail extracted **from the cut MP4 itself**
- `error_clips_qa.json` — per-row status, timing, probe metadata, reasons, reviewer notes
- `evidence_clips/{error_id}.mp4` *(Job 2)* — full-resolution clip with occlusion-honest overlays
- `tracking/{error_id}.json` *(Job 2)* — per-frame ball observations (`x_px`/`y_px` strictly `null` when `state != "observed"`), events, and predicted 7-tap measurements
- `eval_report.json` & `eval_qa.html` — acceptance report and interactive manual QA checklist

**Reviewer steps:**
1. Open `eval_qa.html` directly (or use `courtside-ui` / `POST /api/sessions/{sid}/qa/{error_id}` locally, `POST /v1/jobs/{job_id}/clips/{clip_id}/qa` via API).
2. Inspect each row's thumbnail, clip, and (if Job 2 ran) marked evidence clip.
3. Mark **Approve (`attached`)** or **Flag (`<reason>`)** with notes.
4. Export the JSON review bundle from `eval_qa.html` (client-side `localStorage` persists progress).

---

## 4. Section 9 Owner-Decision Config Flags

| Owner Decision (SOW §9) | Python Constant / API Env | Default | Effect |
|---|---|---|---|
| 1. Budget & Job 1 vs Job 2 rollout | `ENABLE_VLM`, `ENABLE_GPU_TRACKING`, `WORKER_KIND` (`cpu`/`gpu`) | `ENABLE_VLM=true`, `ENABLE_GPU_TRACKING=false`, `WORKER_KIND=cpu` | Deploy Job 1 (`chart_attach`, zero GPU/OpenRouter) independently from Job 2 (`gpu_track`) |
| 2. Pre-shot & post-result timing | `CLIP_PRE_SHOT_S`, `CLIP_POST_RESULT_S`, `CLIP_FLIGHT_FALLBACK_S` (`CLIP_NET_FLIGHT_S=0.9`, `CLIP_LONG_WIDE_FLIGHT_S=2.0`) | `2.0s` / `1.5s` / `1.8s` | Pure config change; re-cut clips without code changes |
| 3. Download/share vs report-only | `ALLOW_CLIP_DOWNLOAD_DEFAULT` / `JobOptions.allow_clip_download` | `False` | Report-only playback; `?download=1` returns `403` and UI hides download button |
| 4. 40-error acceptance gate | `ACCEPTANCE_GATE_MATCH_ID` / `expected_error_count=40` | `None` (enforced via `eval_harness.py`) | Gate wider rollout on 40/40 sign-off |

Source retention: set `retain_source_after_job=true` (API job option / `retain_source_after_analysis`)
when Job 2 needs the original full-quality video after Job 1 completes. Explicit
`DELETE /v1/jobs/{job_id}` erasure still deletes all data.

---

## 5. GPU Worker & Apple Silicon M5 Max MPS Setup

### Local Development (Apple Silicon M5 Max / MPS)

```bash
python -m pip install -e '.[tracking]'
# Verify PyTorch MPS & device resolver
python -c "from courtside.tracking import resolve_device, tracking_available; print(resolve_device('auto'), tracking_available())"
```

- `--device auto` selects `cuda` on NVIDIA, `mps` on Apple Silicon, and `cpu` otherwise.
- When `onnxruntime` or TrackNetV3 weights are absent, `ball_tracker.py` falls back cleanly
  to `MotionColorFallbackBackend` (OpenCV 3-frame double differencing + HSV ball contour detection).
  Pass `--tracknet-weights` / `COURTSIDE_TRACKNET_WEIGHTS` when TrackNetV3 ONNX weights are mounted.

### Cloud GPU Worker (`api/Dockerfile.gpu`)

Build from the repository root (not `api/`):

```bash
docker build -f api/Dockerfile.gpu -t courtside-gpu-worker .
```

Runtime configuration:
- `WORKER_KIND=gpu` — claims only `worker_kind='gpu'` (`job_type='gpu_track'`) jobs using `FOR UPDATE SKIP LOCKED`.
- `ENABLE_VLM=false` — no `OPENROUTER_API_KEY` required.
- `ENABLE_GPU_TRACKING=true`
- `COURTSIDE_DEVICE=auto` (uses CUDA inside container)
- Optional weight mounts: `COURTSIDE_POSE_MODEL=/opt/courtside/yolo11n-pose.pt`, `COURTSIDE_TRACKNET_WEIGHTS=/opt/courtside/tracknetv3.onnx`.
- Optional build arg `INSTALL_YOLO_WEIGHTS=true` bakes `yolo11n-pose.pt` into `/opt/courtside` (review [third-party licensing](third-party.md)).

Apply database migration `api/courtside_api/migrations/004_tenniserror.sql` before
starting dual `cpu`/`gpu` workers.

---

## 6. 40-Error Acceptance Gate (SOW §6)

`courtside/eval_harness.py` evaluates six criteria and writes `eval_report.json`
plus `eval_qa.html`:

| Criterion | Automated Check | Gate Requirement |
|---|---|---|
| **Coverage** | `len(rows) == expected_error_count`, zero missing/extra/duplicate IDs, zero `substituted=true`, every `flagged` row has ≥1 valid `ClipFlagReason` | **40/40 accounted for** (`attached` or validly `flagged`) |
| **Correct error & player** | 1:1 ID match, valid timestamps, `serves` strictly excluded from 7-tap count, optional Job 2 jersey/handedness match | **100%** exact error & player (0 substitutions) |
| **Contact & result visibility** | `t_contact_s` strictly inside `[start_s + 0.5, end_s - 0.5]`, `clip_w == src_w` & `clip_h == src_h`, `end_s` covers flight + `post_result_s` | **100%** of `attached` clips |
| **Thumbnail match** | Extract frame from cut MP4 at `thumbnail_offset_s`, compute SSIM vs `error_clips/{id}.jpg` (`>= 0.95` default; skips cleanly when MP4 absent) | **100%** match cut clip |
| **Occlusion honesty (Job 2)** | Inspect all `tracking/{id}.json` frames: assert zero frames with `state != "observed"` have non-null `x_px`, `y_px`, or `ball_px` | **0 violations** |
| **Uncertainty calibration (Job 2)** | Per-tap `exact_match_rate`, `abstention_rate`, `wrong_confident_rate`, ECE & reliability buckets across all 7 taps | Tracked for owner sign-off; zero guessed values when uncertain |

Exit codes: `0` for `pass` or `needs_review`; `1` for `fail`.

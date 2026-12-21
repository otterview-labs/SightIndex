# SightIndex

[![Checks](https://github.com/otterview-labs/SightIndex/actions/workflows/checks.yml/badge.svg)](https://github.com/otterview-labs/SightIndex/actions/workflows/checks.yml)
[Apache-2.0 core](LICENSE_SCOPE.md)

[English](README.md) | [简体中文](README.zh-CN.md) | [First run](docs/first-run.md) | [Issues](https://github.com/otterview-labs/SightIndex/issues)

**Search images, video and camera footage in your own workspace.**

SightIndex turns media into source frames and person crops that you can inspect in a Vue console
or retrieve through an API. Start with a CPU-only local workflow; add embedding, VLM or ReID
services when you need semantic search or cross-camera candidates.

[Console tour](docs/showcase.md) · [Try the sample](docs/showcase.md#try-it-locally) ·
[Quick start](#quick-start) · [Deployment](docs/deployment.md) · [Release process](docs/release-process.md)

![Seven-page demo workspace](docs/assets/console-home.png)

[![SightIndex console: strict-label search over actual HOG crops](docs/assets/console-search.png)](docs/showcase.md)

*Actual console, public NASA sample, SQLite + OpenCV HOG. The query `深色` means “dark clothing”
and matches existing CV-derived labels. No semantic, face or ReID service is running.
[Sample credit and limitations](samples/README.md). UI shown in its current Chinese version.*

**Online demo** · Open the Website link under About on the [GitHub repository](https://github.com/otterview-labs/SightIndex). Try `深色` on Home and compare the two crops in Observations. Monitor plays a separate [Mux test stream](https://test-streams.mux.dev/). All seven pages are available. ReID, visual Q&A and the face library use browser simulations. Uploads, writes and live inference are disabled. [Deploy the demo](deploy/demo/README.md)

## Start here

| Explore the console | Run it locally | Integrate it |
| --- | --- | --- |
| [Console tour](docs/showcase.md) | [First run](docs/first-run.md) with the CPU sample | [API examples](#api-examples) and [deployment guide](docs/deployment.md) |

## From media to review

1. **Ingest** an image, a video file, or an RTSP/HTTP stream.
2. **Inspect** source frames, detector crops and the attributes available for each crop.
3. **Retrieve** by existing labels, or use separately configured semantic/ReID indexes for candidates.
4. **Review** the original evidence. Video-derived records can open their source video at the
   stored offset; a still-image upload has no video to play.

SightIndex is an experimental reference implementation. Results require human review; similarity
scores do not establish identity or a continuous path across cameras. For biometric features,
use an appropriate lawful basis, consent, access controls and retention limits.

## What is included

- Image, video, and live-stream ingestion.
- Person detection, crop generation, thumbnails, and counting lines.
- Person, face, visual, and structured-attribute search APIs.
- Optional InsightFace face embeddings.
- Optional Milvus indexes for visual and person ReID vectors.
- Optional SapiensID-based cross-camera candidate retrieval.
- A Vue 3 operator console served by the FastAPI process.
- PostgreSQL for normal deployments and SQLite for local evaluation.

SightIndex returns ranked evidence and confidence metadata. ReID results are candidates, not proof
of identity or a continuous path between cameras.

## Choose your first workflow

| Goal | Setup |
| --- | --- |
| Upload an image and inspect its record | Default SQLite configuration |
| Process an image and inspect detected people | Default OpenCV HOG detector; results depend on the image |
| Search by available labels | CV tone extraction needs local pose weights to produce basic appearance labels; richer attributes require a configured VLM |
| Retrieve candidates from a text description | Configure semantic embeddings, Milvus and an indexed collection |
| Compare people across cameras | Configure the optional ReID service and its index; verify candidates manually |

Start with the [first-run guide](docs/first-run.md). It separates a successful local startup from
a configured model pipeline and explains what an empty result means.

Use its [response checks](docs/first-run.md#check-the-responses) and
[troubleshooting table](docs/first-run.md#troubleshooting) to check ingestion, detection,
attribute analysis and indexing separately.

## Architecture

| Component | Role | Required |
| --- | --- | --- |
| FastAPI + Vue console | API, media ingestion, search, and operator UI | Yes |
| PostgreSQL or SQLite | Metadata and canonical records | Yes |
| Local filesystem | Uploaded media, frames, crops, thumbnails, and models | Yes |
| Milvus | Vector indexes for visual and ReID search | Optional |
| ReID service | SapiensID inference over person crops | Optional |
| Embedding/VLM services | Visual embeddings, reranking, and structured attributes | Optional |

The API process also owns stream-capture threads and the vector indexing queue. Run one API worker
per deployment unless those responsibilities are moved to separate workers.

## Quick start

Prerequisites:

- Python 3.11 or 3.12. The optional InsightFace stack still requires NumPy 1.x.
- Node.js 22.18 or newer for the locked frontend toolchain.
- The default CPU workflow uses prebuilt Python wheels on supported platforms. Optional
  model runtimes may require a C/C++ toolchain and platform-specific instructions.

Clone the public repository and create a local environment:

```bash
git clone https://github.com/otterview-labs/SightIndex.git
cd SightIndex
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.cpu.txt
cp .env.example .env
.venv/bin/python -m app.preflight
```

The CPU entry point runs SQLite + OpenCV HOG without Torch, InsightFace or a Milvus client.
HOG detects people; CV clothing labels additionally need the optional Ultralytics runtime and
a local pose checkpoint configured with `APPEARANCE_POSE_WEIGHTS`. The preflight reports missing
prerequisites without downloading weights or contacting services. It does not run inference.
See the [first-run guide](docs/first-run.md) before expecting label or semantic search results.

The requirements files share security version floors in `constraints.security.txt`; `uv.lock`
resolves the pyproject environment, rather than pinning this CPU requirements file.
Existing installations and container images need an update or rebuild
to pick up the [dependency security fixes](SECURITY_UPDATES.md).

The example configuration uses SQLite and disables external model services. Build the console and
start the API:

```bash
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Verify the process from another terminal:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/api/media/counts
```

Then open:

- Console: `http://127.0.0.1:8000/`
- OpenAPI: `http://127.0.0.1:8000/docs`

For frontend development, run `npm --prefix frontend run dev`; Vite listens on port `5173` and
proxies API calls to `http://127.0.0.1:8000` by default.

Try the bundled, credited public photograph against your own instance:

```bash
.venv/bin/python scripts/demo_walkthrough.py
```

This uploads one image, processes it, checks the stored record and verifies that a processing
retry reuses the same crops. It does not download model weights or call external models.
Open `/observations` to inspect the results. Detection counts vary; this is a workflow check,
not an accuracy benchmark. See the [console tour](docs/showcase.md) for screenshots and boundaries,
or [upload, process and inspect](docs/first-run.md#upload-process-and-inspect) for individual API calls.

## Deployment

The existing deployment assets use a source build managed by systemd, with PostgreSQL and
optionally Milvus managed by Docker Compose. An isolated container deployment is also available
in [`deploy/containers/README.md`](deploy/containers/README.md), including a multi-stage application
Dockerfile, private infrastructure, and an opt-in GPU ReID service. Fresh machines can use its
one-command entry point — `bash deploy/containers/install.sh` (preflight checks, mirror defaults
for restricted networks, offline bundles via `scripts/make_offline_bundle.sh`).

See the deployment guide in [English](docs/deployment.md) or
[简体中文](docs/deployment.zh-CN.md) for:

- host preparation and dependency order;
- environment ownership and secrets;
- PostgreSQL, Milvus, API, and optional GPU services;
- port and network exposure rules;
- health and business-level smoke checks;
- upgrades, backups, and rollback.

An RTX 5090 single-host profile is available under `deploy/rtx5090/`. Its wrapper builds a fresh
CUDA environment, validates model assets, backs up local SQLite or the matching repository-managed
PostgreSQL service, starts Milvus and systemd services in dependency order, and runs business-level
smoke checks. External databases require a separately verified backup. The wrapper does not update
the Git checkout for you; select and record a reviewed commit first, then follow the dedicated
[RTX 5090 section](docs/deployment.md#automated-rtx-5090-profile).

Jetson/AGX helper scripts live under `deploy/agx/`. Some optional YOLO and reranker helpers require
an operator-supplied container image and model path; they are integrations, not bundled images.

## Configuration

`.env.example` is the configuration template of record. Its default profile is intentionally small:

- SQLite database in the repository working directory;
- local `data/` storage;
- no Milvus, VLM, visual embedding, or ReID service;
- API bound by the command that starts Uvicorn.

For PostgreSQL development, set a strong `POSTGRES_PASSWORD`, update `DATABASE_URL`, and run:

```bash
docker compose config --quiet
docker compose up -d postgres
```

For Milvus:

```bash
docker compose -f deploy/milvus/docker-compose.yml config --quiet
docker compose -f deploy/milvus/docker-compose.yml up -d
curl --fail http://127.0.0.1:9091/healthz
MILVUS_ENABLED=true .venv/bin/python scripts/check_milvus.py
```

Milvus binds to loopback by default. Do not expose PostgreSQL, Milvus, model services, or raw media
storage directly to an untrusted network.

### ReID operational notes

- Enable with `REID_ENABLED`, `REID_SERVICE_URL`, `MILVUS_ENABLED`. `GET /api/reid/status`
  distinguishes configured (`enabled`) from actually usable (`ready`, service probed live) and
  reports index coverage and backlog for the current model.
- New crops index automatically through the persistent job queue when `REID_INDEX_ON_INGEST=true`
  (independent of the VL `VECTOR_INDEX_ON_INGEST` switches); `POST /api/reid/index/rebuild`
  backfills history in batches.
- Index markers are per model+dimension: switching `REID_MODEL` re-queues old crops rather than
  treating stale vectors as coverage. Vectors embedded before the square-pad preprocessing fix
  should be rebuilt once.
- ReID does not automatically assign `person_id`, and it is not a replacement for InsightFace
  face confirmation. Crops confirmed as another person are excluded from trajectory matches
  whatever their score.
- Crop identity provenance is stored in the additive `person_id_source` column. Manual labels
  and explicit unlabels take precedence over automatic face assignments; existing nonempty
  identities without provenance are preserved rather than guessed. Conflicting recognition
  events remain separate evidence, not replacement identities. Run schema initialization on
  upgrade; rolling back to an older application loses this protection.
- Line-counting track IDs are session-local position matches, not cross-camera identities.
  Tracks expire after two missed sampled frames or six seconds without an observation by
  default, configurable through `LINE_CROSSING_TRACK_MAX_MISSED_FRAMES` and
  `LINE_CROSSING_TRACK_IDLE_SECONDS`.
- Stored-crop searches expose pairwise `same person / different person` feedback. The labels are
  persisted separately from identities, can be exported at `/api/reid/feedback/export.csv`, and
  do not change live ranking until the exported set has been evaluated with
  `scripts/evaluate_reid_walkthrough.py`.
- Weights are not in git: `data/models/sapiensid_wb12m/` (1.5GB) plus `~/.cache/yolov8n-pose.pt`
  and the HuggingFace cache for the DFA face detector; see `deploy/agx/reid_service/README.md`.

Before scaling identity binding beyond candidate display, benchmark on a small labeled set from
real `person_crops` (two or more cameras, similar-clothing hard negatives, occlusion, time gaps)
and record Recall@1/5, mAP, false-match rate at fixed recall, latency and backlog. Phase 2 -
tracklets, camera topology and persistent global identities - is designed in
`docs/cross-camera-reid.md`.

## Upload safety and processing retries

Image uploads accept JPEG, PNG, WebP, BMP and GIF, decode the actual image, apply EXIF
orientation, and store a metadata-free RGB PNG (the first frame for animated images).
Extensions and declared MIME types alone do not establish image validity. The defaults are
20 MiB per image, including its normalized output, 25 million decoded pixels, and 128 MiB per
video. Adjust `UPLOAD_IMAGE_MAX_BYTES`, `UPLOAD_IMAGE_MAX_PIXELS` and `UPLOAD_VIDEO_MAX_BYTES`
for the deployment. Invalid content returns 400, unsupported formats 415, and excess size 413.
Request bodies are also bounded before multipart spooling, including chunked uploads; the
request allowance includes 64 KiB of framing and, outside video upload, base64 expansion.
These limits supplement authentication and gateway rate/concurrency limits, not replace them.

`/data` serves only supported image/video extensions with `nosniff` and a restrictive sandbox
CSP. Previously stored HTML, SVG and other non-media files now return 404; no legacy file is
deleted automatically.

Schema initialization adds nullable `images.processed_at`. Image processing retries, including
concurrent requests and images with no detections, reuse the completed result instead of creating
new crops or indexing jobs. Legacy images with existing crops also reuse them, preserving manual
labels. A failed pre-commit attempt rolls back its completion marker and removes only its new
files, allowing a retry. Historical duplicates are not deleted; re-detection after model changes
requires a separate, deliberate workflow rather than another `/process` call.

Name search never uses historical recognition events to override a crop's current identity or
explicit manual unlabel. Structured attribute search scans filtered history in stable pages,
rather than silently excluding records older than the latest 500.

## Model services

All heavyweight model files are runtime assets and should be downloaded deliberately before
service startup. Do not download models in request handlers.

- InsightFace model packs belong under a configured `FACE_INSIGHTFACE_ROOT`.
- Visual embedding and reranking providers are selected with the corresponding `.env` settings.
- The SapiensID checkpoint is not stored in this repository; see
  [deploy/agx/reid_service/README.md](deploy/agx/reid_service/README.md).
- The lightweight DFA aligner asset inside the vendored SapiensID subset is tracked under its
  upstream non-commercial license.

Keep vector collections separate when models, dimensions, preprocessing versions, or logical
namespaces change.

## API examples

Upload an image:

```bash
curl --fail -X POST http://127.0.0.1:8000/api/images/upload \
  -F 'file=@/path/to/image.jpg'
```

Register a stream using a placeholder URL:

```bash
curl --fail -X POST http://127.0.0.1:8000/api/streams \
  -H 'content-type: application/json' \
  -d '{
    "name": "entrance-camera",
    "stream_url": "rtsp://camera.example.test/stream1",
    "protocol": "rtsp",
    "frame_interval_seconds": 2
  }'
```

Start the registered stream:

```bash
curl --fail -X POST http://127.0.0.1:8000/api/streams/{stream_id}/start
```

Search person crops:

```bash
curl --fail -X POST http://127.0.0.1:8000/api/search/person-crops \
  -H 'content-type: application/json' \
  -d '{"query":"red jacket and backpack","top_k":20,"filters":{}}'
```

Credentials embedded in stream URLs are stored with the stream record. Use a dedicated camera
account, restrict database access, and avoid placing real credentials in shell history or logs.

## Development

Backend checks:

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
```

Frontend checks:

```bash
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

When the API contract changes, start the backend and regenerate/check the frontend schema:

```bash
npm --prefix frontend run gen:api
npm --prefix frontend run check:api
```

## Repository layout

```text
app/                   FastAPI routes, services, models, schemas, and settings
frontend/              Vue 3 console
tests/                 Backend tests
deploy/containers/     One-command container deployment (install.sh, deploy.sh, manage.sh)
deploy/milvus/         Local Milvus Compose stack
deploy/systemd/        Linux service templates
deploy/agx/            Optional Jetson/AGX and model-service helpers
deploy/rtx5090/        RTX 5090 environment, deployment, and verification helpers
docs/                  Architecture, API, calibration, and deployment notes
scripts/               Maintenance, import, model, and diagnostic tools
```

Further references:

- [Visual model APIs](docs/visual-ai-apis.md)
- [Cross-camera ReID design](docs/cross-camera-reid.md)
- [ReID walkthrough and calibration](docs/reid-walkthrough-calibration.md)
- [Multimodal retrieval notes](docs/multimodal-retrieval/README.md)
- [Implementation roadmap](docs/implementation-roadmap.md)

## Licensing and third-party code

Unless otherwise noted, original SightIndex code is licensed under the [Apache License 2.0](LICENSE).
See [LICENSE_SCOPE.md](LICENSE_SCOPE.md) for the scope and exclusions.

The vendored SapiensID inference subset is separately licensed under CC BY-NC 4.0. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the license retained beside that source before
using or redistributing it. Model weights may have additional terms.

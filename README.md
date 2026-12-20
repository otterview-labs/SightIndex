# SightIndex

[English](README.md) | [简体中文](README.zh-CN.md) | [First run](docs/first-run.md) | [Issues](https://github.com/otterview-labs/SightIndex/issues)

[![License](https://img.shields.io/github/license/otterview-labs/SightIndex)](LICENSE)
[![Stars](https://img.shields.io/github/stars/otterview-labs/SightIndex?style=flat)](https://github.com/otterview-labs/SightIndex/stargazers)
[![Issues](https://img.shields.io/github/issues/otterview-labs/SightIndex)](https://github.com/otterview-labs/SightIndex/issues)

![SightIndex console](docs/assets/sightindex-search-5090.png)

SightIndex is a self-hosted visual indexing and retrieval platform. It turns images, videos, and camera streams into searchable media records, person crops, and structured evidence, then exposes the results through a FastAPI API and Vue console.

Start with one image, then add structured attributes, face embeddings, Milvus, and cross-camera ReID as your workflow grows. Each result keeps source evidence for review and follow-up.

### Why SightIndex

- **Self-hosted**. Keep media, metadata, and models under your deployment controls with SQLite, PostgreSQL, or Milvus.
- **Image to video**. Ingest images, videos, and RTSP/HTTP streams with source-aware playback for uploaded video.
- **Identity candidates**. Add InsightFace face vectors and SapiensID person ReID when cross-camera candidate retrieval is needed.
- **Explainable retrieval**. Keep structured attributes, visual semantics, and human feedback separate so false matches can be investigated.
- **Built to extend**. FastAPI, Vue 3, and explicit deployment scripts make it practical to connect your own models and systems.

Use it to organize local media, inspect detected person crops, and retrieve candidate frames for
human review. The default setup lets you try ingestion and the console. Semantic search and
cross-camera candidate retrieval require additional model services and indexes.

The repository is an experimental reference implementation. Face recognition and person
re-identification process biometric data. Deploy them only with a lawful basis, appropriate
consent, access controls, retention limits, and human review.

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
| Search by parsed attributes | Analyze crops with a configured VLM; the default setup has no parsed attributes |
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

- Python 3.11 or newer.
- Node.js 22.18 or newer for the locked frontend toolchain.
- A C/C++ build toolchain for native Python dependencies.

Clone the public repository and create a local environment:

```bash
git clone https://github.com/otterview-labs/SightIndex.git
cd SightIndex
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.dev.txt
cp .env.example .env
```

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

Next, follow [upload, process and inspect](docs/first-run.md#upload-process-and-inspect).

## Deployment

Use `bash deploy.sh` from the repository root for containers, or add `--target rtx5090` for
the systemd profile. Prepare private configuration and offline model assets first; `--check`
performs a read-only preflight. See the [deployment/acceptance checklist](docs/one-click-deployment.zh-CN.md)
for supported capabilities and recovery boundaries.
Model-only checks, reviewed offline imports, explicit downloads, licensing and index migration
are covered by the [model deployment guide](docs/model-deployment.zh-CN.md).

The existing deployment assets use a source build managed by systemd, with PostgreSQL and
optionally Milvus managed by Docker Compose. An isolated container deployment is also available
in [`deploy/containers/README.md`](deploy/containers/README.md), including a multi-stage application
Dockerfile, private infrastructure, and an opt-in GPU ReID service.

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

This repository does not currently grant a project-wide open-source license. Public visibility
allows inspection but does not by itself grant reuse rights.

The vendored SapiensID inference subset is separately licensed under CC BY-NC 4.0. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and the license retained beside that source before
using or redistributing it. Model weights may have additional terms.

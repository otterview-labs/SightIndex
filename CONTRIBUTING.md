# Contributing

Use a branch and open a pull request against `main`. For a bug report, include the commit,
enabled services, reproduction steps and actual response. Use public samples or synthetic
fixtures; do not attach private footage, credentials or model checkpoints.

## CPU development environment

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.test.txt
cp .env.example .env
.venv/bin/python -m app.preflight
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m pytest -q -ra
npm --prefix frontend run test:search
npm --prefix frontend run test:observations
npm --prefix frontend run test:reid
npm --prefix frontend run test:api
npm --prefix frontend run test:playback
npm --prefix frontend audit --audit-level=low
```

Use Python 3.11 or 3.12 and Node.js 22.18+. Build the frontend before pytest so the source
bundle test can verify the compiled files. The CPU suite uses SQLite and test doubles for
external services. The vendored ReID preprocessing tests skip without Torch; the real
Ultralytics import check skips without that optional runtime. A green CPU job does not verify
GPU inference, model quality or a live Milvus/embedding/ReID deployment.

`requirements.dev.txt` is the existing heavier AGX/model development environment; it is not
required for the default HOG workflow. Optional model setup and licenses are described in the
[deployment guide](docs/deployment.md) and [license scope](LICENSE_SCOPE.md).

## Validation and CI

Repository checks run CPU tests on Python 3.11/3.12, frontend tests and a build, API call
compatibility against the current checkout, and a sample-only demo container smoke check.
The security job checks the uv lock, audits the runtime requirements and locked registry
packages, and runs npm audit including development dependencies.
It also resolves both GPU profiles and audits the CUDA 13.0 dependency set.
See the [known CUDA 12.8 findings](SECURITY_UPDATES.md#gpu-images) before release.
Model installation and downloads must not occur while handling an API request. Add a regression
at the affected boundary when changing behavior; use existing tests when they cover it.

To check API calls locally, export the spec without relying on an already running instance:

```bash
.venv/bin/python -c 'import json; from main import app; print(json.dumps(app.openapi()))' > /tmp/sightindex-openapi.json
node frontend/scripts/check-api.mjs /tmp/sightindex-openapi.json
OPENAPI_SRC=/tmp/sightindex-openapi.json npm --prefix frontend run gen:api
npm --prefix frontend run typecheck
```

Use the `openapi-typescript` version from the frontend lockfile. CI regenerates types from
the current OpenAPI schema and type-checks the frontend. Keep that check when changing
the generator or its dependencies.

Keep frontend changes consistent with the existing console and check both desktop and mobile.
Update the English and Chinese guides when changing installation, configuration or API behavior.
Check third-party notices before adding code, assets or model dependencies; the root Apache-2.0
license does not replace the separate licenses on vendored research code or checkpoints.

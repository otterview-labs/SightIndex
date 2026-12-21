# Dependency security updates

## 2026-12-21

This update closes the critical frontend advisory reported by GitHub and removes
the vulnerable Python lock entries that were present in the same dependency
resolution.

| Package | Previous lock | Updated lock | Result |
| --- | --- | --- | --- |
| vite | 8.3.5 | 8.3.7 | Fixes [GHSA-p4f5-76q4-ffq7](https://github.com/advisories/GHSA-p4f5-76q4-ffq7) |
| filelock | 4.2.7 | 4.7.0 | Removes all filelock advisories found by OSV |
| accelerate | 1.13.0 | 1.16.0 | Removes the vulnerable accelerate resolutions |
| pymilvus | 3.0.0 | 3.0.5 | Drops the vulnerable transitive `orjson` lock entry |

GitHub marked [alert 139](https://github.com/otterview-labs/SightIndex/security/dependabot/139)
and the 30 filelock alerts (109–138, five moderate and 25 low) as fixed.
The older accelerate alert (35) also closed. The lock contains 133 third-party
packages and the local project. The December 21 scan found no known vulnerabilities
in the 133 registry releases or the frontend dependency tree.

On pull requests and pushes to `main`, CI checks `uv lock --check`, audits runtime
requirements and every locked registry release with `pip-audit`, and runs
`npm audit --audit-level=low` including development dependencies.

### GPU images

The optional GPU image has its own dependency files. A Linux x86_64 resolution
with Python 3.12 on December 21 produced the following results.

| Profile | PyTorch / torchvision | Resolved packages | pip-audit |
| --- | --- | ---: | --- |
| CUDA 13.0 | 2.14.1 / 0.29.1 | 130 | No known findings |
| CUDA 12.8 (compatibility default) | 2.10.0 / 0.25.0 | 129 | Two findings in PyTorch |

The CUDA 12.8 profile is affected by [PYSEC-2026-139](https://osv.dev/vulnerability/PYSEC-2026-139)
and [PYSEC-2025-194](https://osv.dev/vulnerability/PYSEC-2025-194). The latter
corresponds to a previously dismissed Dependabot alert. These advisories are separate
from alerts 109–139. PyTorch 2.11.0 for CUDA 12.8 requires `setuptools<82`, which
conflicts with the project's security floor. Keep the floor in place.

Use the [CUDA 13.0 build](deploy/containers/README.md) on supported hosts and
verify GPU inference before promotion. CI resolves both profiles and audits the
CUDA 13.0 resolution. These package checks do not cover the base image's operating
system or validate a GPU driver. Running services require an image rebuild and rollout.

## 2026-10-19

This update addresses five GitHub Dependabot alerts in `uv.lock` by changing three
package versions. Other locked package versions are unchanged.

| Package | Previous lock | Updated lock | GitHub advisories |
| --- | --- | --- | --- |
| sentence-transformers | 5.5.0 | 5.6.0 | [GHSA-jhr6-gm9c-rqjv](https://github.com/advisories/GHSA-jhr6-gm9c-rqjv) |
| fsspec | 2026.4.0 | 2026.6.0 | [GHSA-27vj-qcqg-25rc](https://github.com/advisories/GHSA-27vj-qcqg-25rc) |
| urllib3 | 2.7.0 | 2.8.0 | [GHSA-8988-9cw3-xx77](https://github.com/advisories/GHSA-8988-9cw3-xx77), [GHSA-vxq7-64xx-v4gw](https://github.com/advisories/GHSA-vxq7-64xx-v4gw), [GHSA-gh4c-6fx4-qh6g](https://github.com/advisories/GHSA-gh4c-6fx4-qh6g) |

`constraints.security.txt` applies the patched version floors to pip installation
profiles, including the container requirements. The uv project carries matching
constraints for transitive dependencies and a sentence-transformers requirement
in the existing major version. Constraints do not enable optional model backends.

### Existing installations

Updating the repository does not change dependencies in a running service.

- **uv:** run `uv sync --locked` with the same extras used by the installation.
- **pip:** re-run the same requirements file used to install the service, then run
  `python -m pip check`. Preserve deployment-specific CUDA/PyTorch wheel choices.
- **Containers:** rebuild the service image from the updated sources, then recreate
  the container through the deployment's normal release process. Restarting an old
  image does not apply the dependency update.

Only load model code and local model directories from trusted sources. A dependency
update does not make arbitrary custom model code safe to execute.

No production services or GPU runtimes are changed by this repository update.

## 2026-11-03: public error responses

The person-crop search endpoint preserves known query validation messages while logging unexpected exceptions privately. Attribute backfill responses retain their error count without publishing provider exceptions, including errors restored from previous local task state. ReID warmup and image-decode failures return stable public messages; the service logs retain diagnostic details, and readiness remains HTTP 503 when loading fails.

Regression tests inject synthetic private paths and credentials into service errors and verify that HTTP responses do not contain them. ReID HTTP tests replace model imports with controlled stubs; they do not establish GPU inference readiness.

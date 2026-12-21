# Release process

SightIndex releases are built from a reviewed commit on `main`. A release must be
reproducible from the public repository without private footage, credentials, model weights,
host addresses or customer documents.

## Before opening a release pull request

1. Start from a clean branch and record the base commit.
2. Run the CPU test suite with `requirements.test.txt`.
3. Run the frontend tests, API contract check and production build.
4. Run `git diff --check` and the documentation link check.
5. Run `bash deploy.sh --check` for each deployment target that changed.
6. Review the diff for private addresses, credentials, tokens, absolute home directories,
   customer names, private media and model files.
7. Update the English and Chinese README files, the first-run guides and the changelog.

## Merge and publish

Merge the pull request only after required CI checks pass. Create an annotated tag such as
`v0.1.0` from the merge commit, then create a GitHub Release with the changelog, supported
Python and Node versions, deployment targets and known limitations.

The release notes must state whether GPU, ReID, face, VLM and Milvus paths were tested. A CPU
green build does not establish model accuracy or production throughput. Do not attach model
weights, private databases or deployment environment files to a release.

## Deployment verification

Use the release tag as the source revision. Run the selected installer in check mode first,
create or verify a backup, apply the release, then run health and business-level smoke checks.
Record the release tag, image digests, enabled stacks and verification results in the deployment
system. Keep the previous release marker until the new release passes its acceptance checks.

If a check fails, keep the previous active marker and follow the explicit rollback procedure in
the deployment guide. Do not delete media, model caches or new database rows as part of rollback.

## Public repository checklist

- README links work on GitHub.
- No fixed public or private host address appears in source or documentation.
- No secret, customer document or model checkpoint is tracked.
- `LICENSE`, `LICENSE_SCOPE.md`, `THIRD_PARTY_NOTICES.md` and `SECURITY_UPDATES.md` are current.
- The release includes a short changelog and a reproducible sample path.

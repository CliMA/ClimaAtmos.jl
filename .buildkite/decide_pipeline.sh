#!/bin/bash
# Decider step for non-`main` (and UPSTREAM_PACKAGES / FORCE_FULL_CI) climaatmos-ci
# builds (see .buildkite/pipeline.yml).
#
# Merge-queue fast path: when the merge group's only change over `main` is a
# single PR whose head already passed this Buildkite pipeline on the identical
# tree (see should_skip_merge_queue.sh), re-running the full pipeline would only
# reproduce an already-tested state. In that case upload nothing and let the
# build pass green -- a build must still report success for the merge queue to
# merge, but it need not repeat the PR's work.
#
# On merge to `main`, `.github/workflows/publish-references.yml` resolves that
# passing PR build and publishes its reference statistics and numerics metrics
# onto the `reproducibility-references` branch.
#
# Otherwise (ordinary PR build, stacked merge group, or no passing PR build)
# upload the full CI pipeline.
set -euo pipefail

if .buildkite/should_skip_merge_queue.sh; then
    buildkite-agent annotate --style success --context skip-ci \
        "Merge-queue CI skipped: reused this PR's passing Buildkite build." || true
    echo "Skipping full pipeline: reusing already-tested PR results."
    exit 0
fi

echo "--- Uploading full pipeline"
# Shared depot pinned to the version published at upload time.
shared="${BUILDKITE_BUILD_PATH}/climaatmos-ci/depot/shared"
SHARED_DEPOT="$(readlink -f "$shared" || echo "$shared")"
export SHARED_DEPOT
buildkite-agent pipeline upload .buildkite/full_pipeline.yml

#!/bin/bash
# Run Julia with per-process LCOV coverage for `src/` written into `$PWD/coverage/`.
set -euo pipefail
mkdir -p "$PWD/coverage"
exec julia --code-coverage="$PWD/coverage/${BUILDKITE_JOB_ID:-local}-%p.info" --code-coverage="@$PWD/src" "$@"

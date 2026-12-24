#!/bin/bash
# Decide whether the merge-queue build can reuse an already-tested PR's results.
#
# Exit 0  => skip full CI (reuse). Exit non-zero => run full CI.
#
# All of the following must hold to skip. ANY uncertainty (unparseable branch,
# failed fetch, API error, non-green status) falls through to running the full
# pipeline, so a wrong guess can never merge untested code:
#
#   1. This is a GitHub merge-queue build. Its branch has the form
#          gh-readonly-queue/main/pr-<pr_number>-<base_sha>
#      where <base_sha> is the commit the merge group is stacked on.
#
#   2. <base_sha> is a real commit on `main` (checked below with `is-ancestor`).
#      This is how we know the merge group is exactly ONE PR on top of `main`:
#
#      The merge queue tests PRs by stacking them. The group's <base_sha> is
#      whatever it was built on top of:
#        - front of the queue  -> stacked directly on `main`, so <base_sha> is
#          a commit on `main`.
#        - a PR behind another  -> stacked on the PR-ahead's temporary
#          gh-readonly-queue commit, which is synthetic and never reaches
#          `main`, so <base_sha> is NOT on `main`.
#
#      So "<base_sha> is on `main`" holds only when nothing is stacked beneath
#      this PR -- i.e. the group adds exactly this one PR. Groups that combine
#      multiple PRs fail this check and are never reused.
#
#   3. The merge group's tree equals the PR head's tree, i.e. the merged code is
#      identical to what the PR build tested. Needed to reject a stale PR: if
#      `main` advanced past what the PR contains, the trees differ and full CI
#      runs. Compares tree content, so it works for squash, rebase, and
#      merge-commit queue methods alike.
#
#   4. The PR head commit already has a passing GitHub commit status for this
#      Buildkite pipeline (`buildkite/<slug>` == `success`), proving the PR
#      build ran to green (including reference-statistics checks / any unblock)
#      on the exact tree being merged. On merge, `.github/workflows/publish-references.yml`
#      publishes that PR build's `.toml` and `numerics_metrics.json` artifacts
#      onto `reproducibility-references`.
set -euo pipefail

branch="${BUILDKITE_BRANCH:-}"

# (1) merge-queue branch + parse PR number and base sha.
[[ "$branch" =~ ^gh-readonly-queue/main/pr-([0-9]+)-([0-9a-fA-F]+)$ ]] || exit 1
pr_number="${BASH_REMATCH[1]}"
base_sha="${BASH_REMATCH[2]}"

# (2) <base_sha> must be a real commit on `main` (single-PR delta).
git fetch -q origin main || exit 1
git merge-base --is-ancestor "$base_sha" FETCH_HEAD || exit 1

# (3) the merge-group code must equal the PR head. Fetch the PR head
#     (GitHub exposes it at refs/pull/<n>/head) and require its tree to
#     match the checked-out merge commit (HEAD).
git fetch -q origin "refs/pull/${pr_number}/head" || exit 1
pr_head="$(git rev-parse FETCH_HEAD)" || exit 1
git diff --quiet "$pr_head" HEAD || exit 1

# (4) the PR head already has a passing status for this Buildkite pipeline.
#     SKIP_CI_STATUS_JSON overrides the GitHub API response for offline tests.
status_context="buildkite/${BUILDKITE_PIPELINE_SLUG:-climaatmos-ci}"
if [[ -n "${SKIP_CI_STATUS_JSON:-}" ]]; then
    status_json="$SKIP_CI_STATUS_JSON"
else
    repo="${GITHUB_REPOSITORY:-}"
    if [[ -z "$repo" ]]; then
        remote_url="${BUILDKITE_REPO:-$(git remote get-url origin 2>/dev/null || true)}"
        if [[ "$remote_url" =~ github\.com[:/]([^/]+/[^/.]+)(\.git)?$ ]]; then
            repo="${BASH_REMATCH[1]}"
        else
            repo="CliMA/ClimaAtmos.jl"
        fi
    fi
    token="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
    curl_args=(-fsS --connect-timeout 10 --max-time 30
        -H "Accept: application/vnd.github+json"
        -H "User-Agent: ClimaAtmos-CI")
    if [[ -n "$token" ]]; then
        curl_args+=(-H "Authorization: Bearer ${token}")
    fi
    status_json="$(curl "${curl_args[@]}" \
        "https://api.github.com/repos/${repo}/commits/${pr_head}/status")" || exit 1
fi

jq -e --arg ctx "$status_context" \
    '[.statuses[] | select(.context == $ctx and .state == "success")] | length > 0' \
    <<<"$status_json" >/dev/null || exit 1

exit 0

#!/bin/bash
# Publish `<job_id>.toml` reference statistics from the passing Buildkite build
# of a commit on `main` onto the `reproducibility-references` branch.
# Run from the repo root by `.github/workflows/publish-references.yml`.
# Exit immediately on command error (-e), unset variable (-u), or pipeline error (-o pipefail).
set -euo pipefail

# `${VAR:-}` expands to empty string if unset (required under `set -u`).
[[ -n "${BUILDKITE_API_TOKEN:-}" ]] || { echo "::error::BUILDKITE_API_TOKEN secret is not set"; exit 1; }

[[ "${GITHUB_REF:-}" == "refs/heads/main" ]] || { echo "::error::Must run on refs/heads/main (got ${GITHUB_REF:-unset})"; exit 1; }
git fetch -q origin main
target_sha="${INPUT_MAIN_SHA:-${GITHUB_SHA}}"
# `^{commit}` resolves tags/refs to a commit SHA and fails if not a commit.
main_sha="$(git rev-parse --verify "${target_sha}^{commit}")" || { echo "::error::Invalid main_sha: ${target_sha}"; exit 1; }
git merge-base --is-ancestor "$main_sha" origin/main || { echo "::error::${main_sha} is not an ancestor of origin/main"; exit 1; }
# `^{tree}` gives the root tree hash, which matches even when merge/squash SHAs differ.
main_tree="$(git rev-parse "${main_sha}^{tree}")"
api="https://api.buildkite.com/v2/organizations/clima/pipelines/climaatmos-ci"
bk_get() { curl -fsS --retry 3 --connect-timeout 15 --max-time 60 -H "Authorization: Bearer ${BUILDKITE_API_TOKEN}" "$1"; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
dl_dir="${tmp}/downloaded"

# Print passed, non-retried script job IDs if build JSON passed without UPSTREAM_PACKAGES.
# (Buildkite keeps failed original attempts in `.jobs[]`, so filter `.retried != true`.)
valid_build_jobs() {
    local bjson="$1"
    # `jq -e` exits non-zero if the expression evaluates to false or null; `<<<` passes a string on stdin.
    jq -e '.state == "passed" and ((.env.UPSTREAM_PACKAGES // "") == "")' <<<"$bjson" >/dev/null || return 1
    jq -r '[.jobs[] | select(.type == "script" and .retried != true and .state == "passed") | .id] | join("\n")' <<<"$bjson"
}

# Download `<job>/output_active/<job>.toml` artifacts belonging to `valid_jobs`
# into `dl_dir`.
# Return codes: 0 = downloaded >=1 file, 1 = no matching `.toml` artifacts, 2 = API/download error.
download_tomls() {
    local bnum="$1" valid_jobs="$2"
    local page=1 count=0 batch n rows jid path url
    rm -rf "$dl_dir" && mkdir -p "$dl_dir" || return 2
    while :; do
        batch="$(bk_get "${api}/builds/${bnum}/artifacts?per_page=100&page=${page}")" || return 2
        n="$(jq -e 'length' <<<"$batch")" || return 2
        [[ "$n" -gt 0 ]] || break
        rows="$(jq -r '.[] | [.job_id, .path, .download_url] | @tsv' <<<"$batch")" || return 2
        # Read tab-separated fields without backslash escaping (`-r`).
        while IFS=$'\t' read -r jid path url; do
            [[ -n "$jid" ]] || continue
            # `-Fxq`: match fixed whole line quietly against `valid_jobs`.
            grep -Fxq "$jid" <<<"$valid_jobs" || continue
            # Match `<job>/output_active/<job>.toml`; `BASH_REMATCH[1,2]` hold the two regex groups.
            [[ "$path" =~ ^([^/]+)/output_active/([^/]+)\.toml$ && "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]] || continue
            curl -fsSL --retry 3 --connect-timeout 15 --max-time 60 -H "Authorization: Bearer ${BUILDKITE_API_TOKEN}" \
                -o "${dl_dir}/${BASH_REMATCH[1]}.toml" "$url" || return 2
            count=$((count + 1))
        done <<<"$rows"
        page=$((page + 1))
    done
    [[ "$count" -gt 0 ]]
}

# Return 0 iff `bcommit`'s git tree equals `main_tree`.
build_tree_matches_main() {
    local bcommit="$1" btree=""
    [[ -n "$bcommit" ]] || return 1
    btree="$(git rev-parse --verify --quiet "${bcommit}^{tree}" 2>/dev/null || true)"
    if [[ -z "$btree" ]]; then
        btree="$(gh api "repos/${GITHUB_REPOSITORY}/git/commits/${bcommit}" --jq '.tree.sha // empty')" || return 1
    fi
    [[ "$btree" == "$main_tree" ]]
}

# Given candidate build numbers on stdin (one per line), download `.toml`
# artifacts into `dl_dir` for the first valid build whose commit tree equals
# `main_tree`, and print its build JSON to stdout.
# Return codes: 0 = found, 1 = no candidate matched, 2 = API/download error.
select_and_download() {
    local bnum bjson bcommit valid_jobs rc
    while IFS= read -r bnum; do
        [[ -n "$bnum" ]] || continue
        bjson="$(bk_get "${api}/builds/${bnum}")" || return 2
        bcommit="$(jq -r '.commit // empty' <<<"$bjson")" || return 2
        build_tree_matches_main "$bcommit" || continue
        valid_jobs="$(valid_build_jobs "$bjson")" || continue
        rc=0
        download_tomls "$bnum" "$valid_jobs" || rc=$?
        if (( rc == 0 )); then
            printf '%s\n' "$bjson"
            return 0
        elif (( rc == 2 )); then
            return 2
        fi
    done
    return 1
}

# Run `select_and_download` on `$1`, capturing build JSON into `selected_build`
# on match (0), leaving it empty on no-match (1), and exiting immediately on API error (2).
try_builds() {
    local rc=0
    selected_build="$(select_and_download <<<"$1")" || rc=$?
    (( rc == 0 || rc == 1 )) || exit "$rc"
}

# Fetch existing `reproducibility-references` branch and check out-of-order guard first.
wt_dir="${tmp}/wt"
has_ref_branch=false
last_main=""
if git ls-remote --exit-code --heads origin reproducibility-references >/dev/null 2>&1; then
    has_ref_branch=true
    git fetch -q origin reproducibility-references:refs/remotes/origin/reproducibility-references
    last_main="$(git log -1 --format='%(trailers:key=Main-Commit,valueonly,separator=%x20)' origin/reproducibility-references | awk '{print $1}')"
    if [[ -n "$last_main" ]] && ! git merge-base --is-ancestor "$last_main" "$main_sha"; then
        msg="Newer main commit (${last_main}) is already published on reproducibility-references; skipping ${main_sha}."
        if [[ "${GITHUB_EVENT_NAME:-}" == "workflow_dispatch" ]]; then
            echo "::error::${msg}"
            exit 1
        fi
        echo "$msg"
        exit 0
    fi
fi

pulls="$(gh api "repos/${GITHUB_REPOSITORY}/commits/${main_sha}/pulls")"
pr_obj="$(jq '([.[] | select(.base.ref == "main" and .merged_at != null)] | .[0]) // .[0] // empty' <<<"$pulls")"
pr_number="$(jq -r '.number // empty' <<<"$pr_obj")"
pr_title="$(jq -r '.title // empty' <<<"$pr_obj")"
pr_head_sha="$(jq -r '.head.sha // empty' <<<"$pr_obj")"

selected_build=""
if [[ -n "${INPUT_BUILD_NUMBER:-}" ]]; then
    try_builds "$INPUT_BUILD_NUMBER"
else
    # 1. Direct passing full build on main_sha (e.g. FORCE_FULL_CI=1).
    nums="$(bk_get "${api}/builds?commit=${main_sha}&state=passed&per_page=10&exclude_jobs=true" | jq -r '.[].number')"
    try_builds "$nums"
    # 2. Passing PR head build, if its tree matches main_sha (unstacked merge).
    if [[ -z "$selected_build" && -n "$pr_head_sha" && -n "$pr_number" ]]; then
        git fetch -q origin "refs/pull/${pr_number}/head" || true
        if build_tree_matches_main "$pr_head_sha"; then
            nums="$(bk_get "${api}/builds?commit=${pr_head_sha}&state=passed&per_page=10&exclude_jobs=true" | jq -r '.[].number')"
            try_builds "$nums"
        fi
    fi
    # 3. Passing merge-queue build for this PR (stacked merge-queue group).
    if [[ -z "$selected_build" && -n "$pr_number" ]]; then
        nums="$(bk_get "${api}/builds?branch=gh-readonly-queue%2Fmain%2Fpr-${pr_number}-*&state=passed&per_page=30&exclude_jobs=true" | jq -r --arg p "gh-readonly-queue/main/pr-${pr_number}-" '.[] | select((.branch // "") | startswith($p)) | .number')"
        try_builds "$nums"
    fi
fi

carry_forward=false
build_number=""
if [[ -n "$selected_build" ]]; then
    build_number="$(jq -r .number <<<"$selected_build")"
# Carry forward without a build if only docs, `.github/`, or Markdown files changed since `last_main`.
elif [[ -z "${INPUT_BUILD_NUMBER:-}" && -n "$last_main" ]] &&
     git diff --quiet "$last_main" "$main_sha" -- . ':!docs/' ':!.github/' ':!*.md'; then
    carry_forward=true
else
    echo "::error::No passing Buildkite build with reference statistics found for ${main_sha} (check logs above for any GitHub/Buildkite API errors). If CI did not run, trigger a manual Buildkite build on main with FORCE_FULL_CI=1, then re-run this workflow via workflow_dispatch with that build_number (and main_sha if main has moved on)."
    exit 1
fi

if [[ "$has_ref_branch" == "true" ]]; then
    git worktree add -q --no-track -B reproducibility-references "$wt_dir" origin/reproducibility-references
else
    git worktree add -q --orphan -b reproducibility-references "$wt_dir"
fi

if [[ "$carry_forward" == "false" ]]; then
    # Guard against partial/skipped builds silently wiping existing baselines.
    missing_baselines=()
    for existing in "$wt_dir"/*.toml; do
        # If no `.toml` files exist yet, the literal glob does not exist (`-e` is false).
        [[ -e "$existing" ]] || break
        base="$(basename "$existing")"
        [[ -f "${dl_dir}/${base}" ]] || missing_baselines+=("$base")
    done
    if [[ ${#missing_baselines[@]} -gt 0 && "${INPUT_ALLOW_DROPPED_BASELINES:-false}" != "true" ]]; then
        echo "::error::Build #${build_number} is missing existing baseline(s): ${missing_baselines[*]}. Re-run via workflow_dispatch with allow_dropped_baselines=true to drop them."
        exit 1
    fi

    find "$wt_dir" -maxdepth 1 -type f -name '*.toml' -delete
    cp "$dl_dir"/*.toml "$wt_dir"/
    git -C "$wt_dir" add -A
fi

# Advance the Main-Commit watermark even when TOMLs are identical (via an empty
# commit) so a delayed/rerun ancestor workflow cannot overwrite a newer commit.
allow_empty=""
if git -C "$wt_dir" diff --cached --quiet; then
    if [[ "$last_main" == "$main_sha" ]]; then
        echo "Reference statistics and Main-Commit (${main_sha}) already up to date; nothing to publish."
        exit 0
    fi
    # `${pr_number:+ (#${pr_number})}` appends ` (#123)` only when `pr_number` is non-empty.
    if [[ "$carry_forward" == "true" ]]; then
        title="Carry forward reference statistics (non-code change)${pr_number:+ (#${pr_number})}"
    else
        title="Record unchanged reference statistics${pr_number:+ (#${pr_number})}"
    fi
    allow_empty="--allow-empty"
else
    title="Update reference statistics${pr_number:+ (#${pr_number})}"
fi

{
    echo "$title"
    echo
    if [[ -n "$pr_title" ]]; then
        echo "$pr_title"
        echo
    fi
    echo "Main-Commit: ${main_sha}"
    if [[ -n "$build_number" ]]; then
        echo "Reference-Build: ${build_number}"
    fi
} > "${tmp}/commit_msg.txt"

# `${allow_empty:+"$allow_empty"}` omits the argument when empty instead of passing `""`.
git -C "$wt_dir" -c user.name="ClimaAtmos CI" -c user.email="climaatmos-ci@users.noreply.github.com" \
    commit -q ${allow_empty:+"$allow_empty"} -F "${tmp}/commit_msg.txt"
git -C "$wt_dir" push origin HEAD:refs/heads/reproducibility-references
if [[ "$carry_forward" == "true" ]]; then
    echo "Carried forward existing references for non-code commit ${main_sha} on reproducibility-references."
else
    echo "Published build #${build_number} references for ${main_sha} to reproducibility-references."
fi

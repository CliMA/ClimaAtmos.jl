#!/bin/bash
# Publish `<job_id>.toml` reference statistics from the passing Buildkite build
# of a commit on `main` onto the `reproducibility-references` branch.
# Run from the repo root by `.github/workflows/publish-references.yml`.
set -euo pipefail

[[ -n "${BUILDKITE_API_TOKEN:-}" ]] || { echo "::error::BUILDKITE_API_TOKEN secret is not set"; exit 1; }

[[ "${GITHUB_REF:-}" == "refs/heads/main" ]] || { echo "::error::Must run on refs/heads/main (got ${GITHUB_REF:-unset})"; exit 1; }
main_sha="$(git rev-parse "${GITHUB_SHA}^{commit}")"
git fetch -q origin main
git merge-base --is-ancestor "$main_sha" origin/main || { echo "::error::${main_sha} is not an ancestor of origin/main"; exit 1; }
main_tree="$(git rev-parse "${main_sha}^{tree}")"
api="https://api.buildkite.com/v2/organizations/clima/pipelines/climaatmos-ci"
bk_get() { curl -fsS -H "Authorization: Bearer ${BUILDKITE_API_TOKEN}" "$1"; }

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
dl_dir="${tmp}/downloaded"
selected_build=""

# Print passed, non-retried script job IDs if build JSON passed without UPSTREAM_PACKAGES.
# (Buildkite keeps failed original attempts in `.jobs[]`, so filter `.retried != true`.)
valid_build_jobs() {
    local bjson="$1"
    jq -e '.state == "passed" and ((.env.UPSTREAM_PACKAGES // "") == "")' <<<"$bjson" >/dev/null || return 1
    jq -r '[.jobs[] | select(.type == "script" and .retried != true and .state == "passed") | .id] | join("\n")' <<<"$bjson"
}

# Download `<job>/output_active/<job>.toml` artifacts belonging to `valid_jobs`
# into `dl_dir`; return 0 iff at least one file was downloaded without error.
# Called inside an `if`, where `set -e` is disabled, so check every exit status.
download_tomls() {
    local bnum="$1" valid_jobs="$2"
    local page=1 count=0 batch n rows jid path url
    rm -rf "$dl_dir" && mkdir -p "$dl_dir" || return 1
    while :; do
        batch="$(bk_get "${api}/builds/${bnum}/artifacts?per_page=100&page=${page}")" || return 1
        n="$(jq -e 'length' <<<"$batch")" || return 1
        [[ "$n" -gt 0 ]] || break
        rows="$(jq -r '.[] | [.job_id, .path, .download_url] | @tsv' <<<"$batch")" || return 1
        while IFS=$'\t' read -r jid path url; do
            [[ -n "$jid" ]] || continue
            grep -Fxq "$jid" <<<"$valid_jobs" || continue
            [[ "$path" =~ ^([^/]+)/output_active/([^/]+)\.toml$ && "${BASH_REMATCH[1]}" == "${BASH_REMATCH[2]}" ]] || continue
            curl -fsSL -H "Authorization: Bearer ${BUILDKITE_API_TOKEN}" \
                -o "${dl_dir}/${BASH_REMATCH[1]}.toml" "$url" || return 1
            count=$((count + 1))
        done <<<"$rows"
        page=$((page + 1))
    done
    [[ "$count" -gt 0 ]]
}

# Pick the first valid build on stdin (one build number per line) with `.toml` artifacts.
select_and_download() {
    local bnum bjson valid_jobs
    while IFS= read -r bnum; do
        [[ -n "$bnum" ]] || continue
        bjson="$(bk_get "${api}/builds/${bnum}")"
        valid_jobs="$(valid_build_jobs "$bjson")" || continue
        if download_tomls "$bnum" "$valid_jobs"; then
            selected_build="$bjson"
            return 0
        fi
    done
    return 0
}

pulls="$(gh api "repos/${GITHUB_REPOSITORY}/commits/${main_sha}/pulls" 2>/dev/null || echo '[]')"
pr_obj="$(jq '([.[] | select(.base.ref == "main" and .merged_at != null)] | .[0]) // .[0] // empty' <<<"$pulls")"
pr_number="$(jq -r '.number // empty' <<<"$pr_obj")"
pr_title="$(jq -r '.title // empty' <<<"$pr_obj")"
pr_head_sha="$(jq -r '.head.sha // empty' <<<"$pr_obj")"

if [[ -n "${INPUT_BUILD_NUMBER:-}" ]]; then
    select_and_download <<<"$INPUT_BUILD_NUMBER"
else
    # 1. Direct passing full build on main_sha (e.g. FORCE_FULL_CI=1).
    select_and_download < <(bk_get "${api}/builds?commit=${main_sha}&state=passed&per_page=5" | jq -r '.[].number')
    # 2. Passing PR head build, if its tree matches main_sha (unstacked merge).
    if [[ -z "$selected_build" && -n "$pr_head_sha" && -n "$pr_number" ]]; then
        if git fetch -q origin "refs/pull/${pr_number}/head" && [[ "$(git rev-parse 'FETCH_HEAD^{tree}')" == "$main_tree" ]]; then
            select_and_download < <(bk_get "${api}/builds?commit=${pr_head_sha}&state=passed&per_page=5" | jq -r '.[].number')
        fi
    fi
    # 3. Passing merge-queue build for this PR (stacked merge-queue group).
    if [[ -z "$selected_build" && -n "$pr_number" ]]; then
        select_and_download < <(bk_get "${api}/builds?state=passed&per_page=30" | jq -r --arg p "gh-readonly-queue/main/pr-${pr_number}-" '.[] | select((.branch // "") | startswith($p)) | .number')
    fi
fi

if [[ -z "$selected_build" ]]; then
    echo "::error::No passing Buildkite build with reference statistics found for ${main_sha}. Trigger a manual Buildkite build on main with FORCE_FULL_CI=1, then re-run this workflow via workflow_dispatch with that build_number."
    exit 1
fi

build_number="$(jq -r .number <<<"$selected_build")"

# Out-of-order guard and publish onto `reproducibility-references`.
wt_dir="${tmp}/wt"
if git ls-remote --exit-code --heads origin reproducibility-references >/dev/null 2>&1; then
    git fetch -q origin reproducibility-references:refs/remotes/origin/reproducibility-references
    last_main="$(git log -1 --format='%(trailers:key=Main-Commit,valueonly,separator=%x20)' origin/reproducibility-references | awk '{print $1}')"
    if [[ -n "$last_main" ]] && ! git merge-base --is-ancestor "$last_main" "$main_sha"; then
        echo "Newer main commit (${last_main}) is already published on reproducibility-references; skipping ${main_sha}."
        exit 0
    fi
    git worktree add -q -B reproducibility-references "$wt_dir" origin/reproducibility-references
else
    git worktree add -q --orphan -b reproducibility-references "$wt_dir"
fi

# Guard against partial/skipped builds silently wiping existing baselines.
missing_baselines=()
for existing in "$wt_dir"/*.toml; do
    [[ -e "$existing" ]] || break
    base="$(basename "$existing")"
    [[ -f "${dl_dir}/${base}" ]] || missing_baselines+=("$base")
done
if [[ ${#missing_baselines[@]} -gt 0 && -z "${INPUT_BUILD_NUMBER:-}" ]]; then
    echo "::error::Build #${build_number} is missing existing baseline(s): ${missing_baselines[*]}. Re-run via workflow_dispatch with build_number to drop them."
    exit 1
fi

find "$wt_dir" -maxdepth 1 -type f -name '*.toml' -delete
cp "$dl_dir"/*.toml "$wt_dir"/
git -C "$wt_dir" add -A
if git -C "$wt_dir" diff --cached --quiet; then
    echo "Reference statistics unchanged; nothing to publish."
    exit 0
fi

title="Update reference statistics${pr_number:+ (#${pr_number})}"
{
    echo "$title"
    echo
    [[ -n "$pr_title" ]] && { echo "$pr_title"; echo; }
    echo "Main-Commit: ${main_sha}"
    echo "Reference-Build: ${build_number}"
} > "${tmp}/commit_msg.txt"

git -C "$wt_dir" -c user.name="ClimaAtmos CI" -c user.email="climaatmos-ci@users.noreply.github.com" \
    commit -q -F "${tmp}/commit_msg.txt"
git -C "$wt_dir" push origin HEAD:refs/heads/reproducibility-references
echo "Published build #${build_number} references for ${main_sha} to reproducibility-references."

# User guide to reproducibility tests

This document outlines how reproducibility tests work and how to accept intentional output changes on a PR.

## How it works

Every reproducibility job (configs with `reproducibility_test: true`, plus `runscripts/rcemipii_box_CRM_1M.jl`) writes summary statistics of its final prognostic state to `<out_dir>/<job_id>.toml` via `reproducibility_tests/reference_statistics.jl`:

- Volume-weighted `mean`, `mean_abs`, `rms`, `min`, `max`
- Horizontal-mean vertical `profile` on spaces with vertical levels (omitted for 2D/0D surface fields)
- Eight unweighted `projections` onto smooth trigonometric patterns on non-column horizontal spaces (omitted for column and point spaces)

Values are written to 10 significant digits and uploaded as Buildkite artifacts.

Baselines live on the orphan `reproducibility-references` git branch (`<job_id>.toml` at branch root); `numerics_metrics.json` for the numerics suite is published separately to `numerics-baselines`.

After all simulation steps finish on a PR build, the `Check reference statistics` step (`reproducibility_tests/check_reference_statistics.jl`) downloads the build's `.toml` artifacts and compares them against the `reproducibility-references` commit matching the PR's merge-base with `origin/main` (tolerance `eps_factor * eps(Float32) * max(mean_abs, abs(ref_val))`, `eps_factor = 10`).

## Accepting intentional behavior changes

When a PR changes simulation output (or removes/renames a reproducibility job), `Check reference statistics` posts a Buildkite annotation with the drifted variables and statistics. There are two ways to accept the change:

1. **Ahead of time (auto-merge compatible):** add a line to the PR description:
   ```
   Update-References: <brief reason for the output change>
   ```
   When present with a non-empty reason, `Check reference statistics` logs the reason, posts an info annotation with the diff, and exits `0`.
2. **After the build finishes (zero simulation rerun):** if no `Update-References:` line was in the PR description, `Check reference statistics` uploads a Buildkite **Block** step (`Accept reference statistics changes`). Inspect the diff annotation and click **Unblock** with a reason.

In both cases, once the PR merges to `main`, `.github/workflows/publish-references.yml` (`reproducibility_tests/publish_reference_statistics.jl`) automatically fetches the merged PR's passing Buildkite `.toml` and `numerics_metrics.json` artifacts and commits them to `reproducibility-references` and `numerics-baselines` with the `Main-Commit`, `Reference-Build`, and change reason.

## Adding or removing a reproducibility test

- **Add a test:** set `reproducibility_test: true` in the config YAML (and ensure `<job_id>/output_active/*` is in the step's `artifact_paths` in `.buildkite/full_pipeline.yml`). New jobs are logged on the PR and added to `reproducibility-references` on merge.
- **Remove or rename a test:** `Check reference statistics` flags missing baseline jobs so accidental drops are caught. After merging with an accepted reason, run `publish-references.yml` via `workflow_dispatch` with `allow_dropped_baselines=true` so the old `<job_id>.toml` is pruned from `reproducibility-references`.

## Inspecting diffs locally

```bash
git show origin/reproducibility-references:<job_id>.toml > /tmp/ref.toml
julia --project=.buildkite reproducibility_tests/inspect_statistics.jl /tmp/ref.toml <job_id>/output_active/<job_id>.toml [--all]
```

## Manual baseline recovery

If a commit lands on `main` without a passing tree-matching Buildkite build (e.g. an admin merge or revert that changes code):

1. Trigger a manual Buildkite build on `main` with `FORCE_FULL_CI=1`.
2. Run `.github/workflows/publish-references.yml` via `workflow_dispatch`, passing `build_number` (plus `main_sha` if `main` has moved on, and `allow_dropped_baselines=true` if dropping removed/renamed jobs).

Pure docs / `.github/` / Markdown commits on `main` automatically carry forward existing baselines with a `Main-Commit` watermark commit.

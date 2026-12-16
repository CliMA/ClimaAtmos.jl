# Numerics suite

The numerics suite measures how well the time discretization solves the model's
equations: whether a simulation converges as the time step shrinks, how large the
error at the production time step is, whether the step is stable and free of
step-to-step oscillations, and whether an atmosphere at rest stays at rest. It runs in every Buildkite build of a
pull request and compares it with the suite results of the last merged commit.

Reproducibility tests ask whether a change alters the output. This suite asks whether it
makes the numerics better or worse, and reports the answer in the build.

The suite only uses public configuration keys and the time-stepper integrator, so it
runs unchanged on any branch. That matters most for changes to the time stepping
itself: such a change runs against the same experiments, metrics and gates as `main`.

## Running it

On Buildkite, the `Numerics` group of `.buildkite/full_pipeline.yml` runs one step per
experiment, in parallel. Each step writes the report of its experiment against the
baseline, `<experiment>/numerics_report.pdf`, as a build artifact as soon as it
finishes, so results are available even if the build is later canceled. A final step
merges the results, compares them with the baseline, checks the gates, and writes the
report of the whole suite, `numerics_report.pdf`. Nothing is posted to the build page.

## The report

The reports are PDFs. Outcomes are words: FAIL (an enforced gate fails), WARN (a
warning gate fails), NOTE (a metric is outside a reported bound), PASS.

- **The summary** (`numerics_report.pdf` of the final step) is short: a table with one
  row per experiment (outcome and the areas that do not pass, runs completed, largest
  stable step, error and order of `ρe_tot`, cost, each
  with its change against the baseline); the gated metrics that are worse, changed, or
  better than the baseline beyond tolerance, largest change first (a metric defined in
  only one of the two builds, such as an event that happens in one run only, counts as
  changed); one line per failing gate; and the history of key metrics over merged
  commits, when there is one. It has no figures of the experiments.
- **The report of an experiment** (`<experiment>/numerics_report.pdf`) starts the same
  way and then has a section per analysis, with its figures: whole-case stability;
  the convergence of every variable (error at the production step, order, with 10
  Newton iterations, and Float32 against Float64); the reference run's means and
  timing-insensitive features; oscillation and robustness of steps from a spun-up
  state; the atmosphere at rest, with the error of a
  run that failed; and the largest changes against the baseline. Every metric is in
  the metrics file next to it.

Each step costs about one compilation of its model per float type (the suite runs in
Float64 and compiles Float32 for the precision check), plus a few minutes of runs: the
convergence windows are short, and the longest runs are the whole-case stability runs
at the production step and above.

Locally:

```bash
# one experiment (or several, comma-separated, or `all`)
julia +1.13 --project=.buildkite numerics/run_suite.jl --experiment dycoms_rf01
# merge, compare with a baseline, check the gates, write the report
julia +1.13 --project=.buildkite numerics/compare.jl --baseline path/to/numerics_metrics.json
```

Results go to `numerics_suite/output_active/<experiment>/` (metrics file, figures, and
the experiment's report); `compare.jl` writes
`numerics_suite/output_active/numerics_report.pdf`, comparison figures, and
the merged results in
`numerics_suite/output_active/reproducibility_bundle/numerics_metrics.json`.

To compare two branches locally, run the suite on each (for example in two worktrees),
then pass the merged results of one as `--baseline` to `compare.jl` of the other.

## Experiments

Experiments are defined in [`experiments.yml`](experiments.yml). Each runs in its own
process, so that all of its simulations share one compilation. Runs are Float64, so
that round-off stays far below the time-step errors (in Float32 it reaches the errors
of the smallest steps); one Float32 run per start state measures the precision error.

| Experiment | What it runs |
|---|---|
| `bomex`, `dycoms_rf01`, `rico`, `trmm` | Prognostic EDMF + 1M column cases: convergence, oscillation and robustness analyses. Convergence starts from states in the developed phase of each case (RICO's cumulus phase, TRMM's deep convection after 4 h); every case runs 6 hours, except GABLS (9 hours) |
| `gabls` | Dry stable boundary layer: the same analyses without moist physics, which separates transport and turbulence errors from microphysics errors |
| `rest_state` | Dry isothermal column at rest (3 h steps) and the same column with prognostic EDMF and 1M microphysics (120 s steps) |

### Convergence (`convergence`)

**Reference run.** The case runs from the start at the reference step `reference_dt`
(0.5 s), with 5-minute means of `statistics` (LWP, precipitation, and profiles of
temperature, humidity, liquid, TKE, updraft area and updraft velocity; temperature,
TKE and wind for GABLS), sampled every minute. Their means over `averaging_window`, the
last 3 hours of the case (profiles summarized by their vertical mean, weighted by layer
thickness so that the thin near-surface layers of the stretched grid do not dominate), are
`reference_run.<statistic>.mean`, and the report compares them, their time series and
their profiles with the baseline's. At this step the solution is nearly converged, so a
change to the time stepping should change it little; a larger change means the
equations themselves changed (physics or spatial discretization), or is the case's
internal variability, which the history of these metrics over merged commits shows.

Because the cases are chaotic, a run can agree with the baseline up to a small time
shift and still differ from it at every instant. The reference run is therefore also
summarized by `features` (see `NumericsMetrics.feature_value`) that do not depend on
the exact timing: peaks (LWP, TKE, updraft velocity, the GABLS jet) and their heights;
the highest level reached by the updraft and the cloud; and the times of events (the
LWP peak, rain onset, and for TRMM the updraft reaching 12 km). Features are
`reference_run.feature.<name>`, compared within 10%, and times of events are
`reference_run.timing.<name>`, compared within 30 minutes; both are report-only, and
the report plots the heights reached over time against the baseline's.

**Windows.** Time-step convergence is measured over a short window from states of the
reference run, not over a whole simulation. Over hours, the cases are chaotic: any two
runs that differ, even by round-off, drift apart until they differ by the internal
variability of the case, and that difference hides the time-step error. Over a short
window from the same state, perturbations have no time to grow, so the difference
between two step sizes is the time-stepping error itself.

- Start states are spun up at `spinup_dt` (5 s, rather than `reference_dt = 0.5 s`, so
  rigid-lid columns damp high-frequency vertical acoustic modes before the short windows)
  and taken at every time of `start_times` (in the developed phase of the case).
- From each state, a fresh simulation (its own caches and callbacks, initialized at the
  start time) integrates exactly `window` seconds at every step of `ladder`
  (1, 2, 5, 15, 30, 60, 120 and 240 s), at the production step, and at the reference
  step. The window equals the largest ladder step, so it ranges from one step of 240 s
  to 480 steps of 0.5 s, and is a whole number of steps at every step size.
- The error of every prognostic variable (named by its place in the state, e.g.
  `c.ρe_tot`, `c.sgsʲs.1.ρa`, `f.u₃`) is the weighted RMS over its levels of the
  difference from the reference window at the end of the window, divided by the
  variable's scale (its largest weighted RMS over the start states and reference
  windows; variables that are zero everywhere are skipped). Each level is weighted by
  its layer thickness, so that the thin layers near the surface of the stretched grid
  count for their share of the column rather than one level each. The levels of a draft
  variable other than its `ρa` (`c.sgsʲs.1.q_tot`, `f.sgsʲs.1.u₃`, ...) are also
  weighted by the draft's `ρa` at the end of the reference window (interpolated to
  faces), so that its error counts by its effect on the grid mean and not where the
  draft has no area. The weights are fixed for each start state, so every step size is
  measured in the same norm. The scale of a water species is at least 10⁻⁴ of that of
  total water, so that a species that is nearly absent (ice in a warm case) is measured
  against total water rather than its own traces; the scale of grid-mean vertical velocity
  (`f.u₃.1`) is floored at `1e-2` m/s so tiny column expansion velocities do not inflate
  relative errors. Each metric is the largest over the start states.
- Minimum grid-mean water specific humidities (`convergence.min_q_tot`,
  `convergence.min_q_vap`, and for non-equilibrium microphysics `convergence.min_condensate`,
  in kg/kg) are recorded across all completed default-Newton convergence window runs.
- With `newton_iterations` (10), the ladder and production windows are repeated with
  that many Newton iterations instead of the default, from the same states. The
  convergence figure shows both; `v.newton_err`, the difference between the two at the
  production step, is the error of the inexact implicit solve.
- With `float32_check`, the production window is repeated in Float32.

Keys listed in `refine_with_dt` are refined with the step when they exist in the branch's
default configuration and are skipped otherwise; substep keys other than `dt` are capped
at their configured or default maximum (`min(dt, default)`), so production and coarser
steps keep their configured substeps while finer steps refine them together with `dt`.

For a variable `v`:

| Metric | Definition |
|---|---|
| `v.err_production` | relative error at the production step |
| `v.order` | the order `p` of a least-squares fit of `log(error)` to `log(C (dtᵖ − dt_refᵖ))` over the ladder steps up to `order_max_dt` (60 s; the larger steps are plotted but not fitted), ignoring errors below twice the round-off noise floor (`1e-11`); undefined (shown as —) with fewer than three usable errors. The errors are measured against the reference step `dt_ref`, so they are smaller than the true errors `C dtᵖ` by the factor `1 − (dt_ref/dt)ᵖ` (one half at 1 s for `p = 1`); a plain slope of `log(error)` against `log(dt)` would overestimate the order. Where the errors do not decrease with the step, or decrease too little for the fit to have a best `p` in (0, 6], the order is that slope |
| `v.order_points` | number of steps used for `v.order` |
| `v.float32_err` | Float32 against Float64 at the production step |
| `v.err_production_newton<n>`, `v.order_newton<n>` | the same with `newton_iterations` Newton iterations |
| `v.newton_err` | default against `newton_iterations` Newton iterations at the production step |

Run-level metrics: `reference.completed` and `window.dt<dt>.completed` (the window runs
of every start state), and, from runs of the whole case at the production step and at
every larger ladder step, `production.completed`, `full.dt<dt>.completed` (above the
production step), and `stable_max_dt` (the largest of these steps up to which every run
completed, 0 when the production run fails).
`production.wall_per_simulated_hour` is the wall time per simulated hour of the steps of
the whole case at the production step (180 steps for a 6-hour case at 120 s), after the
first step, which compiles and is not timed; it is not measured when that run fails. It
is reported, not gated: the build machines differ in speed.

A window that crosses a threshold of the model (a clamp, a branch on the updraft area)
converges at a lower order there. That is how the model behaves, not an artifact, which
is why the order is reported rather than enforced.

### Steps from a spun-up state (`step_map`)

The case is spun up for `spinup` at the production step, in Float64. Every step taken
from the spun-up state `Y₀`, or from a perturbation of it, is taken by a fresh
simulation started from that state, so no step depends on caches or callback state that
an earlier step left behind. Each part records its own failure as `<part>.completed`
and an error message, and the other still runs:

- **Step-to-step oscillations.** `oscillation_steps` production steps from `Y₀` (45 for
  the EDMF cases, 1.5 hours, so that every case ends within its own length); for every
  scalar variable at every level, the lag-1 autocorrelation in time of its increments
  (each variable divided by its RMS over the column, so that one threshold applies to
  all). A smooth trajectory with independent noise at every step has increments whose
  autocorrelation is -0.5 (consecutive increments share one noise term, with opposite
  signs); below it, increments alternate in sign more than noise does, as a 2Δt mode
  that the scheme does not damp. `oscillation.fraction_negative` is the fraction of
  components below -0.5; `oscillation.min_autocorr` is the smallest value. With `N`
  steps, the estimate is biased by about `-1/N`. The results keep the autocorrelation of every variable by level: the report
  shows the smallest in its summary table, the five smallest with their variables and
  levels, and a profile of every variable.
- **Robustness.** `robustness_samples` single production steps from `Y₀` with every
  entry multiplied by `1 + a u` (`u` uniform in [-1, 1], `a = robustness_amplitude`),
  which keeps the sign of every component. `robustness.finite_fraction` must be 1;
  `robustness.max_rel_dry_mass_change` is the largest relative change of dry-air mass
  `∫(ρ − ρq_tot) dV` in one step; for moist cases, `robustness.min_q_tot`,
  `robustness.min_q_vap`, and `robustness.min_condensate` record the minimum grid-mean
  water specific humidities (kg/kg) across the completed perturbed steps. Precipitation and surface water fluxes change the
  total mass `∫ρ dV` but not the dry-air mass. The prescribed large-scale moisture
  forcing of the forced cases (advective drying and subsidence), a tendency of `ρq_tot`
  alone, does change it, by about 10⁻⁶ per step in RICO, well below the bound of 10⁻⁵.

### Atmosphere at rest (`rest_state`)

From instantaneous diagnostics every `diagnostics_period`: over the first period, the
initial profile adjusts to the discrete hydrostatic balance (and, with EDMF, to the
subgrid state the model builds on it); `<variant>.adjustment_max_abs_w` and
`<variant>.adjustment_max_abs_dta` are the largest vertical velocity and temperature
change at its end, reported only. After it, `<variant>.max_abs_w` is the largest
vertical velocity, and `<variant>.max_abs_dta` the largest temperature change from the
adjusted profile.

## Gates

Gates (end of `experiments.yml`) are checked against every metric whose name
`<experiment>/<metric>` matches the glob in `metric`.

- `check: true`, `max`, `min`: bounds that hold independently of any baseline, such as
  "the production step runs to the end" or "an atmosphere at rest stays at rest".
- `check: no_increase`, `no_decrease`: regression against the baseline, with tolerance
  `rel_tol·|baseline| + abs_tol + noise_k·noise`, where `noise` is the larger of the two
  builds' `.noise` metric for the same quantity, when there is one. `two_sided: true`
  checks `|value − baseline|` instead.

`mode` decides what a failure does: `enforce` fails the build, `warn` is a soft failure
(the step exits with status 2, shown as a warning), `report` only lists the metric in the
report. A metric without a value in both builds (an undefined order, or no baseline) is
not applicable; one with a value in only one of them fails its comparison.

To start, every gate is a warning or report-only, so the suite never fails a build.
Promote a gate to `enforce` once its metric has proven stable over a few weeks of
builds (the history figure helps decide); the first candidates are that runs complete,
an atmosphere at rest stays at rest, and perturbed steps stay finite.

### When a change makes a metric worse on purpose

A change that trades accuracy for speed, or changes physics so that a converged answer
moves, fails a `warn` gate in its PR. Explain the trade-off in the PR description. Once
merged, its results become the baseline of later PRs. Since every PR is compared only
with the last merged commit, a sequence of small regressions could pass one by one: the
history figure (`numerics_history.png`, the last 30 baselines) is there to catch
that, and the absolute gates (`max`, `min`) never move.

## Baselines and publishing

The merged results of a PR build go into a `numerics_suite` bundle that
`reproducibility_tests/stage_output.jl` stages together with the reproducibility
bundles; when the PR merges, `reproducibility_tests/publish_reference.jl` moves them
into the reference store under the merge commit. `compare.jl` takes the newest
published results (by modification time) as the baseline, independently of the
reproducibility reference counter, since numerics metrics stay comparable when the
physics changes.

## Adding an experiment

1. Add it to `experiments.yml` with the config files and overrides, and its analyses.
   Overrides must be keys of `config/default_configs/default_config.yml`.
2. Add a step for it to the `Numerics` group of `.buildkite/full_pipeline.yml`, and to the
   `depends_on` list of the compare step. `test/unit_numerics_suite.jl` checks that the
   pipeline and `experiments.yml` list the same experiments.
3. Add gates for its metrics if the existing globs do not cover them.

## Files

| File | Contents |
|---|---|
| `experiments.yml` | experiments and gates |
| `metrics.jl` | pure functions: definitions, error norms, orders, oscillation metrics, gates, baselines (unit-tested in `test/unit_numerics_suite.jl`) |
| `report.jl` | the markdown report (part of `metrics.jl`'s module, unit-tested with it) |
| `publish.jl` | figures and report of a set of results, shared by `run_suite.jl` and `compare.jl` |
| `pdf.jl` | the report as a PDF (part of `plots.jl`'s module) |
| `simulations.jl` | the analyses that run ClimaAtmos |
| `plots.jl` | figures |
| `run_suite.jl` | runs experiments, writes their results, and publishes their report |
| `compare.jl` | merges results, finds the baseline, checks gates, writes the report |

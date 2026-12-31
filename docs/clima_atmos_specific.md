# ClimaAtmos-Specific Guide

This file contains everything specific to the ClimaAtmos.jl repository: directory layout, configuration system, test groups, Buildkite jobs, and reproducibility tooling. All other files in `docs/agents/` are intended to be portable across CliMA repositories.

## Codebase map

  - `src/ClimaAtmos.jl`: package entry point. It `include`s the main subsystems; start here when you need the owning source area.
  - `src/config/`: YAML→typed-object translation layer. `cli_options.jl` defines `--config_file` and `--job_id`; `yaml_helper.jl` loads `config/default_configs/default_config.yml` and merges overlay YAML; `atmos_config.jl` defines `AtmosConfig`; `model_getters.jl` and `type_getters.jl` translate config into a runnable model. `parsed_args` reads are confined to this folder.
  - `src/simulation/AtmosSimulations.jl`: high-level `AtmosSimulation(config)` construction; `integrator.jl` assembles the `ClimaTimeSteppers` problem and `solve.jl` runs it.
  - `src/cache/`: precomputed quantities allocated once per stage. Naming convention: `set_*_precomputed_quantities!(Y, p, t)` — never allocate inside these functions.
  - `src/prognostic_equations/`: tendency accumulation, implicit vertical wave-core solver, and post-ARK vertical transport and split column physics (`post_step_physics.jl`, `vertical_transport_step.jl`, and `column_physics_step.jl`, which sequences the operators in `column_physics/`: vertical diffusion, EDMF two-stream transport, TKE, water repair, slab ocean).
  - `src/parameterized_tendencies/`: parameterization implementations.
      + `microphysics/`: microphysics tendency orchestration, coupled microphysics-sedimentation sweep (`coupled_microphysics_sweep.jl`, with the 0M, 1M, and 2M column sweeps in `coupled_sweep/`), SGS quadrature, and limiters.
      + `radiation/`: RRTMGP wrappers and idealized radiation (`held_suarez.jl`).
      + `gravity_wave_drag/`: non-orographic and orographic GWD.
      + `les_sgs_models/`: Smagorinsky–Lilly, anisotropic minimum dissipation, constant horizontal diffusion.
      + `sponge/`: Rayleigh and viscous sponge tendencies.
  - EDMF code lives in `src/cache/prognostic_edmf_precomputed_quantities.jl`, `src/cache/edonly_precomputed_quantities.jl`, `src/prognostic_equations/edmfx_*.jl`, and `src/prognostic_equations/column_physics/edmf_*.jl`, not under `parameterized_tendencies/`.
  - `src/atmospheric_profiles_library/`: `AtmosphericProfilesLibrary` submodule (imported as `APL`) holding the published single-column case profiles (BOMEX, DYCOMS, Rico, TRMM-LBA, ...) that `src/setups/` builds on. It depends only on interpolation packages, not on the rest of ClimaAtmos. Tested in `test/atmospheric_profiles_library.jl`. `docs/src/atmospheric_profiles_library.md` plots every profile, and a new profile variable needs its units in `docs/src/atmospheric_profiles_library_plots.jl`.
  - `src/callbacks/`, `src/diagnostics/`, `src/setups/`, `src/surface_conditions/`, `src/topography/`, `src/parameters/`, `src/utils/`: remaining domain subtrees. Search by physics/runtime concept first.
  - `config/`: YAML/TOML config library. `default_configs/default_config.yml` is the schema baseline; `common_configs/` holds reusable numerics; `model_configs/`, `gpu_configs/`, `mpi_configs/`, `perf_configs/`, and `longrun_configs/` are scenario overlays.
  - `.buildkite/ci_driver.jl`: canonical run entry for CI-style simulations. It parses config, builds the simulation, runs `solve_atmos!`, and performs validation/output checks.
  - `.buildkite/pipeline.yml`: authoritative list of Buildkite jobs and their config combinations. Use it to see which config families are combined in automation. Branch dispatch is inline: each job step is gated `if: build.branch != "main"`, and a single `main`-only step moves reproducibility results into the reference store (so a merge does not re-run simulations). New top-level jobs must carry the `if: build.branch != "main"` gate.
  - `docs/make.jl` and `docs/src/`: Documenter entry point plus user/contributor docs. Good references for API usage and config recipes.
  - `perf/`: allocation and performance benchmarks, run as Buildkite jobs in `.buildkite/full_pipeline.yml`, separately from unit tests.
  - `numerics/`: numerics suite (convergence in `dt`, stability, step-to-step oscillations and robustness, rest state), run in every PR build as the Buildkite `Numerics` group and compared with the results of the last merged commit. Experiments and gates are in `numerics/experiments.yml`; see `numerics/README.md`.
  - `reproducibility_tests/`: reproducibility test infrastructure. `ref_counter.jl` holds a single integer counter that partitions commit history into reference bins — increment it when simulation output intentionally changes.
  - `post_processing/`, `calibration/`, `runscripts/`, `examples/`: analysis scripts, calibration workflows, launch scripts, and smaller usage examples.

## Mapping the architectural layers to ClimaAtmos directories

The universal layer model in [architectural_boundaries.md](architectural_boundaries.md) maps to ClimaAtmos as follows:

  - **Parameterizations layer**: `src/parameterized_tendencies/`. Defines *how* a physical tendency is computed.
  - **Infrastructure layer**: `src/cache/`, `src/prognostic_equations/`, `src/config/`, `src/simulation/`. Defines *where* results are stored and *how* the model time-steps them.

A file under `src/parameterized_tendencies/` should not contain orchestration logic; orchestration belongs in `src/prognostic_equations/` or `src/cache/`.

## Configuration

  - Config files use `.yml` and usually encode scenario/family in the filename, e.g. `single_column_*`, `prognostic_edmfx_*`.
  - Config wiring is layered: default config loads first, then each repeated `--config_file` overlay is merged in order, with later files winning on conflicts.
  - Common pattern: one numerics file from `config/common_configs/` plus one scenario file from `config/model_configs/` or another config family.
  - YAML can point at parameter TOML via `toml: [toml/... ]`.
  - `job_id` must be unique across `config/`; this is enforced in `test/config.jl`.
  - If you add keys to `config/default_configs/default_config.yml`, keep the `help` and `value` wrapper.

## Test groups

`test/runtests.jl` runs unit tests with `ParallelTestRunner` and groups them by `TEST_GROUP`: `infrastructure`, `diagnostics`, `dynamics`, `dynamics_edmfx`, `dynamics_split_vt`, `dynamics_split_vt_scalars`, `dynamics_split_col_diffusion`, `dynamics_split_col_edmf`, `dynamics_split_col_water`, `dynamics_split_col_stability` (aliased together as `dynamics_split_col`, and with the other `dynamics_split_*` groups as `split_dynamics`), `dynamics_split_e2e`, `dynamics_split_e2e_extra`, `parameterizations`, `restarts`, `era5`. Map your changes to the relevant group.

| Change area                                  | Test group                   | Example Buildkite job    |
|:-------------------------------------------- |:---------------------------- |:------------------------ |
| Prognostic equations & wave core             | `dynamics`                   | `baroclinic_wave`        |
| Split vertical scalar transport              | `dynamics_split_vt`          | `prognostic_edmfx_*`     |
| Split vertical transport scalar checks       | `dynamics_split_vt_scalars`  | `prognostic_edmfx_*`     |
| Split column physics step                    | `dynamics_split_col` (alias) | `prognostic_edmfx_*`     |
| Split simulation end-to-end (0M/1M)          | `dynamics_split_e2e`         | `prognostic_edmfx_*`     |
| Split simulation e2e (2M/3D terrain/Shipway) | `dynamics_split_e2e_extra`   | `prognostic_edmfx_*`     |
| EDMFX diffusion / limiters                   | `dynamics_edmfx`             | `prognostic_edmfx_*`     |
| Microphysics / EDMF                          | `parameterizations`          | `prognostic_edmfx_*`     |
| Restarts                                     | Buildkite only               | `Restarting` group       |
| Initialization from file                     | `restarts`                   | `test_init_with_file.jl` |
| Diagnostics                                  | `diagnostics`                | any `--diagnostics` job  |
| Config semantics                             | `infrastructure`             | `config.jl`              |

### Running a single test group

`test/runtests.jl` selects groups from `TEST_GROUP` (default `all`) or `--groups=` / `--exclude-groups=` CLI flags. `Pkg.test` inherits the calling process's environment, so set it inline:

```bash
TEST_GROUP=parameterizations julia +1.13 --project -e 'import Pkg; Pkg.test()'
```

Heavy unit tests run in parallel on Buildkite (`.buildkite/full_pipeline.yml`);
`.github/workflows/ci.yml` runs only `infrastructure` on GitHub Actions. The
full group list remains the default `test-groups` input of
`.github/workflows/test-groups.yml` for upstream packages
(`uses: CliMA/ClimaAtmos.jl/.github/workflows/test-groups.yml@main`).

### Test layout

  - `test/config/`, `test/diagnostics/`, `test/prognostic_equations/`, `test/parameterized_tendencies/`, `test/conservation/` mostly mirror the source layout.
  - `test/test_helpers.jl`: shared testing utilities.
  - `test/config.jl`: config invariants and uniqueness checks; inspect this before changing config semantics.

## Validation surfaces specific to ClimaAtmos

When reviewing or writing changes, name the validation surface explicitly:

  - **`test/runtests.jl` test groups** for unit-level coverage.
  - **`.buildkite/ci_driver.jl` jobs** for config or runtime-workflow changes. Check `.buildkite/pipeline.yml` to identify the affected jobs.
  - **`reproducibility_tests/`** for changes that may shift simulation output. The reference counter in `reproducibility_tests/ref_counter.jl` must be incremented when output intentionally changes; do not edit it without explicit direction from the user.
  - **`numerics/` suite** for changes to time stepping, splitting, implicit solves, limiters, or anything that may change accuracy or stability. It reports time-step errors (thickness- and draft-area-weighted), convergence orders, the largest stable step, and step-to-step oscillations against the last merged commit; for now every gate is a warning or report-only, so the suite does not fail the build.
  - **`perf/` allocation benchmarks** run on Buildkite only. For code not covered there, catch allocation regressions during review using the `@allocated` pattern.

## MSE / reproducibility

  - The reference counter lives in `reproducibility_tests/ref_counter.jl`. Increment it when intentionally changing simulation output. Never edit it without explicit user direction (see [agent_autonomy.md](agent_autonomy.md)).
  - Float32 simulations may have looser MSE thresholds. Document this explicitly when setting a new threshold.
  - `reproducibility_tests/reference_statistics.jl` writes per-variable summary statistics to `<out_dir>/<job_id>.toml` (from `export_reproducibility_results`), compares them against the `reproducibility-references` branch at the PR's merge-base, and writes diffs to a per-job Buildkite annotation without blocking. `.github/workflows/publish-references.yml` updates `reproducibility-references` on merge to `main`.
  - References are published **on merge** via a two-step **stage → publish** flow, not by a full `main` build. **Stage:** a green PR build's final step (`reproducibility_tests/stage_output.jl` → `stage_pr_data`) copies the bundle to `…/climaatmos-main-staging/pr-<n>/`. **Publish:** on `main`, `.buildkite/pipeline.yml` runs `reproducibility_tests/publish_reference.jl`, which moves it into the reference store. `move_data_to_save_dir` is the direct-publish path used only by a merge-queue build (dormant while a merge queue is off). See `reproducibility_tests/README.md`.

## Local commands

  - Prefer Julia 1.13.x for local work. GitHub CI runs every test group on 1.13 and only `infrastructure` on 1.10.
  - For runtime validation, prefer `julia +1.13 --project=.buildkite .buildkite/ci_driver.jl ...`.
  - For package tests, prefer `Pkg.test()` over manually `include`ing `test/runtests.jl` because test-only deps are loaded through the package test path.

## Self-correction

If this guide is discovered to be stale or missing a pattern, update it.

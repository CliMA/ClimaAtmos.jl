# Cloud fraction evaluation

Compares the cloud fraction closures of ClimaAtmos (`grid_scale`, the default
`quadrature`, and `MLCloud`) against LES in the GCM-driven single column, forced
by HadGEM2-A (amip, July) at the cfSites of `experiment_config.yml`. Each column
runs for 3 days; day 3 is compared with the last day of the LES.

- `configs/gcmdriven_<cloud_model>.yml` - model config of each closure. They are
  `config/model_configs/prognostic_edmfx_gcmdriven_column.yml` with 1M
  microphysics, a 3 day run and hourly-mean diagnostics, and differ only in
  `cloud_model` and, for `mlcloud`, in `configs/ml_cloud_params.toml`.
- `configs/gcmdriven_params.toml` - parameter overrides shared by every closure.
- `experiment_config.yml` - cfSites by forcing type (shallow or deep), the
  relaxation parameters of each type (`../scm_tomls`), cloud models, LES paths
  and averaging windows.

Run from this directory, with the `.buildkite` environment of the repository:

- `sbatch run_evaluation.sbatch` - runs every (cloud model, cfSite) pair
- `julia +1.13 --project=../../../../.buildkite run_evaluation.jl <cloud_model> <cfsite_number>` - runs one pair
- `julia +1.13 --project=../../../../.buildkite plot_evaluation.jl` - writes
  `output/evaluation_site<cfsite_number>.png`, with profiles of `ta`, `hus`,
  `clw`, `cli`, `cl` and bars of `pr`, `lwp`, `rsut`, `rlut`

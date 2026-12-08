# Configuring and Tuning PROPHET

[PROPHET](prophet.md) has a lot of configuration: about a dozen `edmfx_*` keys,
four that select the cloud and quadrature treatment, and some fifty closure
parameters in ClimaParams. This page says what each of them does, which
ones are worth changing, and how to tell whether a change did what you meant.
For the formulation itself, see [PROPHET: Overview and Equations](prophet.md) and
[PROPHET: Closures](prophet_closures.md).

The scheme is named `EDMFX` in the code, so the configuration keys and
diagnostic names below use `edmf`, `up` (updraft), and `en` (environment)
rather than `prophet`.

## Turning PROPHET on

The minimum is one key:

```yaml
turbconv: "prognostic_edmfx"
```

but that alone gives you subdomains that do not feed back on the resolved state.
A working configuration also needs the fluxes, the prognostic turbulence
kinetic energy, and an implicit treatment of diffusion:

```yaml
turbconv: "prognostic_edmfx"
prognostic_tke: true
edmfx_sgs_mass_flux: true          # coherent (mass-flux) SGS fluxes
edmfx_sgs_diffusive_flux: true     # diffusive (K-theory) SGS fluxes
edmfx_vertical_diffusion: true     # apply the diffusive tendency to the drafts too
edmfx_nh_pressure: true            # pressure (form) drag on the drafts
edmfx_filter: true                 # state filters on the draft variables
implicit_diffusion: true
approximate_linear_solve_iters: 2
```

Nearly all physics configurations in `config/model_configs/` set exactly this
list. The diagnostic case `prognostic_edmfx_adv_test_column.yml` switches off
everything except advection and the SGS mass flux,
`prognostic_edmfx_simpleplume_column.yml` deliberately switches the grid-mean
feedback off, and `prognostic_edmfx_bomex_fixtke_column.yml` runs with
`prognostic_tke: false`. Start from one of the physics configurations,
`prognostic_edmfx_bomex_column.yml` for a single column or
`prognostic_edmfx_aquaplanet.yml` for a sphere.

`turbconv: "edonly_edmfx"` selects
[`EDOnlyEDMFX`](@ref ClimaAtmos.EDOnlyEDMFX): the eddy-diffusivity and TKE
machinery with no drafts at all. It is useful as a reference for isolating the
mass-flux contribution, and as a lighter boundary-layer scheme.

## What each flag does

| Key                                   | Default           | Effect                                                                                                                                                                                                                 |
|:------------------------------------- |:----------------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `turbconv`                            | `~`               | `prognostic_edmfx` for the full scheme, `edonly_edmfx` for eddy diffusivity only.                                                                                                                                      |
| `updraft_number`                      | `1`               | Number of drafts ``M``. Single-draft legacy diagnostics without a numeric suffix (other than `arup`, which sums all drafts) still read draft 1; per-draft state diagnostics (`*up1`, `*up2`) cover ``j \in \{1, 2\}``. |
| `prognostic_tke`                      | `false`           | Carry ``\rho \kappa_{\mathrm{iso}}`` as a prognostic variable. Required for the mixing-length closure to be meaningful.                                                                                                |
| `edmfx_sgs_mass_flux`                 | `false`           | Apply the coherent mass-flux part of the SGS fluxes to the grid mean.                                                                                                                                                  |
| `edmfx_sgs_diffusive_flux`            | `false`           | Apply the diffusive part of the SGS fluxes to the grid mean, plus TKE transport and dissipation.                                                                                                                       |
| `edmfx_vertical_diffusion`            | `false`           | Diffuse each draft scalar down its own vertical gradient, and include the draft diffusive fluxes in the subdomain-decomposed grid-mean flux.                                                                           |
| `edmfx_nh_pressure`                   | `false`           | Include the form-drag term in the draft momentum equation. The virtual-mass buoyancy reduction ``(1-\alpha_b)`` is always applied.                                                                                     |
| `edmfx_filter`                        | `false`           | Run the draft state filters after each stage (see [Regularizations](prophet_numerics.md#Regularizations-and-state-filters)).                                                                                           |
| `edmfx_entr_model`                    | `"Generalized"`   | Entrainment closure: `Generalized` ([`InvZEntrainment`](@ref ClimaAtmos.InvZEntrainment)) or `PiGroups` ([`PiGroupsEntrainment`](@ref ClimaAtmos.PiGroupsEntrainment)).                                                |
| `edmfx_detr_model`                    | `"Generalized"`   | Detrainment closure. Only `Generalized` is implemented.                                                                                                                                                                |
| `edmfx_scale_blending`                | `"SmoothMinimum"` | How the mixing-length scales are blended; `HardMinimum` is the non-smooth alternative.                                                                                                                                 |
| `edmfx_upwinding`                     | `"first_order"`   | Vertical reconstruction of every draft scalar, in the draft equations and in the SGS mass flux applied to the grid mean (whose environment values use `grid_mean_upwinding`). `none` is central.                       |
| `edmfx_sgs_horizontal_diffusive_flux` | `false`           | Add the horizontal component of the diffusive SGS flux. See [Horizontal Diffusion](prophet_horizontal_diffusion.md).                                                                                                   |
| `edmfx_horizontal_diffusion`          | `false`           | Diffuse each draft scalar down its own horizontal gradient, and include the draft horizontal diffusive fluxes in the grid-mean flux. Requires the flag above.                                                          |
| `cloud_model`                         | `"quadrature"`    | `grid_scale` evaluates cloud fraction at the mean state; `quadrature` integrates over the SGS distribution; `MLCloud` uses a network.                                                                                  |
| `use_sgs_quadrature`                  | `true`            | Integrate microphysical rates over the SGS distribution rather than at the mean state.                                                                                                                                 |
| `sgs_distribution`                    | `"gaussian"`      | Assumed SGS distribution of ``(T, q_t)``: `gaussian` (the conditional-moment node rule for the 1M microphysics, Gauss–Hermite for 0M) or `mean`.                                                                       |
| `quadrature_order`                    | `3`               | Gauss–Hermite order per dimension, 1–5.                                                                                                                                                                                |
| `sgs_variance_curvature`              | `false`           | Evaluate the equilibrium condensate under the vertical displacement of the curved saturation-excess profile, which bounds the moist tail. See [Closures](prophet_closures.md).                                         |
| `sgs_variance_fidelity_model`         | `"equilibrium"`   | Closure for the variance fidelity ``\alpha``: `equilibrium` or `updraft` (from the updraft condensate; PrognosticEDMFX only). See [Closures](prophet_closures.md).                                                     |

The generated [Configuration Options](configuration_options.md) table is the
authoritative list; the help strings there come from
`config/default_configs/default_config.yml`.

Two combinations are rejected at model construction:
`edmfx_sgs_horizontal_diffusive_flux` together with a Smagorinsky–Lilly or
anisotropic-minimum-dissipation LES closure (both supply the same horizontal
diffusion), and `edmfx_horizontal_diffusion` without
`edmfx_sgs_horizontal_diffusive_flux`.

## Microphysics coupling

PROPHET carries whichever water species the grid-mean microphysics model does.
With `microphysics_model: "0M"`, a draft has only ``q_t^j`` and its condensate
follows from saturation adjustment; with `"1M"`, it adds `q_lcl`, `q_icl`,
`q_rai`, `q_sno`, and with `"2M"` the number concentrations `n_lcl` and `n_rai`
as well. Each of those is advected, entrained, sedimented,
and given its own microphysical sources inside the draft.

Every draft ``j \in \{1, \dots, M\}`` is advected, entrained, sedimented, and
coupled to `0M`, `1M`, or `2M` microphysics inside its own subdomain (with
each draft paired only with the environment in the pressure closure). Note that
per-draft diagnostics are currently registered only for the first two drafts
(``j \in \{1, 2\}``), and unsuffixed condensate/rate diagnostics such as `cdncup`
and `ncraup` still report draft 1.

Microphysical rates and cloud fraction are integrated over the SGS distribution
described in [Closures](prophet_closures.md#Variances-and-cloud-fraction). The
practical consequences:

  - `sgs_distribution: "mean"` (or `use_sgs_quadrature: false`) collapses the
    quadrature to the mean state. Use it to isolate the effect of the SGS
    integration, not for production.
  - The number of microphysics evaluations grows as the square of
    `quadrature_order`, and 3 already resolves the leading moments to within a
    few percent for typical variances [LopezGomez2022](@cite).
  - `cloud_model: "grid_scale"` bypasses the variance closure entirely, which is
    the right comparison when diagnosing whether a cloud-cover problem is in the
    variance closure or upstream of it.

## Parameters

Closure parameters live in ClimaParams. `toml/default_parameters.toml` (shared
by the 0M and 1M jobs) is applied to every run, and the `toml:` key overrides
it:

```yaml
toml: [my_closures.toml]
```

The tuned sets in `toml/` are the starting point:
`default_parameters.toml`, `prognostic_edmfx_calibrated.toml`, and
case-specific files such as `prognostic_edmfx_gcmdriven.toml`, which hold only
a case's differences from `default_parameters.toml`.
[Closures](prophet_closures.md#Parameters) maps each symbol in the formulation
onto its ClimaParams name.

If you are tuning by hand rather than calibrating, these are the parameters with
the largest effect, roughly in order:

  - `mixing_length_eddy_viscosity_coefficient` (``c_m``) sets the overall
    magnitude of the diffusive transport, and with it boundary-layer depth and
    cloud base.
  - `mixing_length_Ri_crit` (``\mathrm{Ri}_c``) sets where turbulence shuts
    off in stable stratification, and through
    ``c_d = c_m c_b / \mathrm{Ri}_c`` also the dissipation. It controls the
    sharpness of inversions and the stable-boundary-layer depth.
  - `entr_coeff`, `entr_buoy_coeff`, `entr_inv_tau`,
    `detr_buoy_coeff`, `detr_massflux_vertdiv_coeff` set the mass-flux
    profile: how quickly drafts dilute with height and where they terminate.
  - `diagnostic_covariance_coeff` (``c_\sigma``),
    `sgs_variance_vertical_velocity_floor` (``w_{\mathrm{ref}}``),
    `sgs_variance_floor_time_scale` (``\tau_0``) and
    `sgs_variance_horizontal_scale_factor` (``c_{\Delta x}``) control cloud
    fraction at fixed condensate.
  - `EDMF_min_area`, `EDMF_max_area`, `EDMF_max_surface_area` are
    bounds, not tuning knobs: moving them changes what the limiters do rather
    than the physics.

The calibration workflow under `calibration/` fits these against single-column
targets; see its `README.md`.

## Validation cases

The single-column cases in `config/model_configs/` cover the convective regimes
PROPHET is meant to span, and are the fastest way to see the effect of a change.
[Running Single-Column Cases](single_column.md) explains how to run them; the
regime each one probes is tabulated there.

| Regime                | Configuration                                                                                                                  |
|:--------------------- |:------------------------------------------------------------------------------------------------------------------------------ |
| Shallow cumulus       | `prognostic_edmfx_bomex_column.yml`, `prognostic_edmfx_soares_column.yml`                                                      |
| Stratocumulus         | `prognostic_edmfx_dycoms_rf01_column.yml`, `prognostic_edmfx_dycoms_rf02_column.yml`                                           |
| Precipitating cumulus | `prognostic_edmfx_rico_column.yml`, `prognostic_edmfx_rico_column_2M.yml`                                                      |
| Deep convection       | `prognostic_edmfx_trmm_column.yml`                                                                                             |
| Stable boundary layer | `prognostic_edmfx_gabls_column.yml`                                                                                            |
| Idealized plume       | `prognostic_edmfx_simpleplume_column.yml` (no SGS feedback on the grid mean)                                                   |
| Externally driven     | `prognostic_edmfx_gcmdriven_column.yml`, `prognostic_edmfx_armvaranal_column.yml`, `prognostic_edmfx_tv_era5driven_column.yml` |
| Global                | `prognostic_edmfx_aquaplanet.yml`                                                                                              |

`prognostic_edmfx_adv_test_column.yml` is diagnostic rather than physical
(setup [`UpdraftTracerAdvection`](@ref ClimaAtmos.Setups.UpdraftTracerAdvection)):
it fixes all velocities (`advection_test: true`), with a slowly subsiding grid
mean, and switches off entrainment, detrainment, and surface fluxes, so only
the grid-mean and draft advection and the grid-mean SGS mass flux act on the
draft total water, which stays far from saturation. In the
exact solution the grid-mean total water equals the draft content and the
environment stays dry. The
`*_sparse_autodiff` and
`*_dense_autodiff` variants exercise the automatic-differentiation Jacobians
against the hand-written one, and `prognostic_edmfx_bomex_fixtke_column.yml`
runs BOMEX with `prognostic_tke: false`.

A vertical-resolution sweep on DYCOMS and BOMEX is the discriminating test for
the treatment of
[unresolved inversions](prophet_closures.md#Unresolved-inversions): cloud
cover and inversion height should be insensitive to ``\Delta z``.

## Diagnostics

The PROPHET diagnostics are grouped by subdomain. Updraft variables end in
`up`, environment variables in `en`:

| Group              | Variables                                                                                                                         |
|:------------------ |:--------------------------------------------------------------------------------------------------------------------------------- |
| Draft state        | `arup` (combined area fraction), `rhoaup`, `waup`, `taup`, `thetaaup`, `haup`, `husup`, `hurup` (`rhoaup`–`hurup` report draft 1) |
| Per-draft state    | `arup<j>`, `waup<j>`, `taup<j>`, `husup<j>`, `clwup<j>`, `cliup<j>` (``j \in \{1, 2\}``)                                          |
| Draft condensate   | `clwup`, `cliup`, `husraup`, `hussnup`, `cdncup`, `ncraup` (report draft 1)                                                       |
| Environment        | `aren`, `rhoaen`, `waen`, `taen`, `thetaaen`, `haen`, `husen`, `huren`, `clwen`, `clien`, `husraen`, `hussnen`, `cdncen`          |
| Exchange rates     | `entr`, `turbentr`, `detr`                                                                                                        |
| Turbulence         | `tke`, `lmix`, `lmixw`, `lmixtke`, `lmixb`, `edt`, `evu`, `bgrad`, `strain`                                                       |
| Horizontal closure | `lmixh`, `edth`, `evuh`                                                                                                           |

The mixing-length components (`lmixw`, `lmixtke`, `lmixb` for the wall,
TKE-balance, and buoyancy scales) are what to look at when the blended `lmix` is
not doing what you expect. The
[Available Diagnostics](available_diagnostics.md) page lists units and long
names for all of them.

`config/common_configs/diagnostics_column_progedmf_0M.yml` and
`..._1M.yml` are ready-made diagnostic sets for single-column PROPHET runs,
including the per-subdomain microphysics process rates. Prepend one to a case
configuration:

```bash
julia +1.13 --project=.buildkite .buildkite/ci_driver.jl --config_file config/common_configs/diagnostics_column_progedmf_1M.yml --config_file config/model_configs/prognostic_edmfx_bomex_column.yml --job_id bomex
```

Later `--config_file` arguments win on conflicting keys; see
[Creating Custom Configurations](configuration.md).

## Troubleshooting

**The draft never develops.** Check the surface buoyancy flux. The surface mass
source vanishes with the positive part of ``z_i \overline{w'b'}_s``, so it is
identically zero in a stable boundary layer, by construction, and `arup` should
then decay to about `EDMF_min_area`, where the lower area limiter switches
detrainment off. If the
surface buoyancy flux is positive and `arup` still does not grow, look at `entr`
and `detr` in the lowest cells.

**The draft fills the cell.** `arup` saturating at `EDMF_max_area` means the
area limiters are doing the work rather than the closures. The environment
residual is then reconstructed from a small ``\hat{\rho}^0`` and the blend of
[Environment reconstruction](prophet_numerics.md#Environment-reconstruction)
starts substituting grid-mean values, so subdomain sums stop being exact. Treat
this as a closure problem, not a limiter problem.

**Timestep failures.** The physics configurations in `config/model_configs/`
all set
`implicit_diffusion: true` and `approximate_linear_solve_iters: 2`, because the
diffusive coupling between the grid mean and the drafts is stiff at the
timesteps of interest. Check those first, then that `edmfx_filter: true` is
set.

**Reproducibility.** Changing any PROPHET parameter or flag changes simulation
output, so the reference counter in `reproducibility_tests/ref_counter.jl` has
to be incremented when the change is intentional; see
`reproducibility_tests/README.md`.

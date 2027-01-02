508

# **README**
#
# What is the ref_counter?
#
# The ref_counter is part of reproducibility tests. The counter identifies a
# particular snapshot of our code, a "reference". Each PR is tested against this
# reference to check if it reproduces the expected behavior. This allows us to
# check that PRs that are expected to not modify the behavior do indeed preserve
# the previous behavior.
#
# When am I allowed to increase the ref_counter?
#
# If you know that your PR is changing some behavior (e.g., you are changing
# the numeric scheme), you MUST increase the reference counter. Note that
# structural changes to the testing infrastructure (like switching outputs from
# MSE to RMS) also require bumping the counter.
#
# What happens if I increase the ref_counter?
#
# The latest reference folder is saved, and a new one is created.
#
# Can we reduce the ref_counter?
#
# Never! Reverting broken commits still constitute as a state-change, and
# should therefore increment the reference counter.

# How to increase the ref counter:
# 1) Increment the number on the first line of this file.
# 2) Note the date alongside a brief description of the PR in question.
# 3) (optional) leave a link to the buildkite run that prompted this ref counter bump.

#=
508
- 2026-12-31 (PR #5081): Export updraft rain and snow into protected
  convective precipitation shafts in the coupled 1M `PrognosticEDMFX` sweep,
  with saturation-referenced support, diluted liquid-cloud rain support,
  connected snow-supply coherence, unresolved-plume scaling, and continuous
  support-weighted handoff. Changes 1M `PrognosticEDMFX` runs; dry, 0M, 2M,
  grid-mean 1M, and `DiagnosticEDMFX` runs are unchanged.

507
- 2026-12-27 (PR #5075): Hold ocean at sea level during the `EarthTopography`
  diffusion, using the coupler's land-sea mask.

506
- 2026-12-24 (PR #5079): Diagnose the SGS variances and T-q covariance, the
  moist buoyancy gradient, and the mixing length of 1M and 2M runs from cloud
  water `q_tot - q_rai - q_sno` and its liquid-ice potential temperature, and
  project 1M SGS quadrature nodes unconditionally onto cell water,
  sedimentation inflow, and energy. Changes 1M and 2M runs; dry and 0M runs are
  unchanged. The `PrecipitatingColumn` `q_tot` lower-bound fix also affects the
  non-reproducibility 1M and 2M precipitating-column configs above ~6.2 km.

505
- 2026-12-24: `prognostic_edmfx_aquaplanet` runs with `dt: 120secs`.

504
- 2026-12-21 (PR #5074): Clip `EarthTopography` bathymetry to sea level before
  the topography diffusion, not only after it.

503
- Make `BlockTridiagonalJacobian` the default implicit wave-core solver: the
  stage solve couples first-order upwind vertical advection of density,
  energy, and water to the acoustic-gravity blocks, and the post-ARK transport
  step restores pressure work from the stage work potential. Changes the
  output of every job that uses an implicit solver. (2026-12-20, PR #5071,
  https://buildkite.com/clima/climaatmos-ci/builds/33479)

502
- 2026-12-19 (PR #5064): Enable Strang splitting of turbulence-convection and
  microphysics-sedimentation (`column_physics_splitting: "strang"`) by default
  for moist `PrognosticEDMFX` models. Couple 1M updraft conversion to the
  implicit cloud-species solve with either splitting schedule.

501
- `PrognosticEDMFX`: replace the undamped fixed-point updraft `u₃¹` update with
  a gate-free two-point bracketed rational-secant solver solved with
  `RootSolvers.NewtonsMethodAD` from Picard round 2 onward (for
  `edmfx_updraft_picard_rounds >= 2`). Changes the output of `PrognosticEDMFX`
  jobs (`prognostic_edmfx_aquaplanet`, `prognostic_edmfx_dycoms_rf02_column`,
  `prognostic_edmfx_rico_column`, `prognostic_edmfx_trmm_column`). (2026-12-19,
  PR #5066, https://buildkite.com/clima/climaatmos-ci/builds/33464)

500
- 0M: falling snow melts into rain where the wet-bulb temperature is above
  freezing. Changes the output of 0M jobs with snow.

499
- Blend the unresolved in-cloud relative-variance floor of the shortwave
  effective-thickness factor between liquid
  (`cloud_liquid_relative_variance_floor`, default `0.20`, was `0.25`) and
  ice (`cloud_ice_relative_variance_floor`, new parameter,
  default `0.54`) by cloud-condensate mass fraction in the environment and in
  each updraft, tapered with horizontal grid spacing (`rv_floor_scale_factor`).
  Changes the output of jobs with `QuadratureCloud` and interactive clouds in
  all-sky radiation.

498
- Post-ARK Lie-split column physics (`step_column_physics!`), wave-core-only ARK Jacobian,
  Zalesak vertical FCT transport, relative two-stream EDMFX, and top-down coupled
  microphysics/sedimentation sweep.

497
- With 1M/2M microphysics, the final cloud-fraction update dispatches on the
  cloud model, so the quadrature closure no longer overwrites the
  `GridScaleCloud` and `MLCloud` cloud fractions. Changes the output of jobs
  with those cloud models and 1M/2M microphysics.

496
- Update RRTMGP to v1.3.0

495
- The SGS quadrature evaluates each normal density and exponential once, and
  unit `C3` vectors read `g³³` from the stored metric. These changes alter the
  output at roundoff.

494
- Fusing the implicit tendency, Jacobian, and microphysics loops of the AMIP
  configuration, and solving the coupled water blocks in one loop over columns,
  change the order of floating-point operations.
- More fused loops (the implicit-stage precomputed quantities, water advection,
  hyperdiffusion, explicit vertical advection, the microphysics Jacobian, surface
  and boundary statements) change the order of floating-point operations.

493
- Orographic gravity-wave drag matched to GFDL `topo_drag` with AM4 production
  settings and new `raw_topo` drag files (smoothing fraction 1.0, 7.5 km sampling,
  cell-averaged tensor and hpos, Float64 preprocessing, and build record). Changes
  the output of every run with orographic gravity-wave drag.

492
- Rewrite the PROPHET SGS mass flux as the transport by the subdomains minus
  the resolved transport of the grid-mean advection, with upwinded draft and
  environment reconstructions (and matching Jacobian blocks), and advect the
  draft scalars vertically by the draft mass flux. Changes the output of every
  `PrognosticEDMFX` job.

491
- Upgrades to CloudMicrophysics v0.51.1, which bounds the 1M cloud ice terminal
  velocity (Buildkite Manifest update for the v0.43.2 release).

490
- Remove 12 precomputed fields.

489
- Update ClimaCore from 1.0.8 to 1.1.0 in the Buildkite Manifest. The fused
  column reductions, accumulations, and solves of ClimaCore 1.0.9 change the
  output at roundoff.

488
- Add the 1M implicit microphysics vapor-coupling Jacobian blocks and solve the
  coupled water blocks with `_WaterCoupledSolve`. Changes the output of jobs
  with 1M microphysics and `implicit_microphysics`.

487
- Models without `PrognosticEDMFX` or the stage-weighted precipitation
  accumulator register no `initialize_imp!` hook, which removes one state DSS
  per implicit stage. Changes the output of such jobs with horizontal DSS at
  roundoff.

486
- Drop the `(ρe_tot, ρ)` and `(ρq_tot, ρ)` Jacobian blocks of the SGS mass flux
  and diffusion. Changes the output of `PrognosticEDMFX` jobs with
  `sgs_mass_flux`.

485
- Recalibrate the EDMF / 1M / SGS cloud defaults (`entr_coeff` 0.2, 1M
  still-air autoconversion and ice thresholds, collision efficiencies, cloud
  fraction steepness, constant SGS timescales, precipitation placement, snow
  `DepositionAndSublimation`) and remove the ML droplet number. Changes the
  output of the `PrognosticEDMFX` and 1M/2M jobs.

484
- Move energy/humidity/condensate upwinding into the Newton residual (2 Newton
  iterations by default) and delete the post-Newton advection correction.
  Solve the updraft `u₃` and `ρa` with their physical right-hand sides and
  manual Jacobian blocks instead of closed-form stage solves. Changes the
  output of every job with implicit vertical advection or `PrognosticEDMFX`.

483
- Change default 1-moment cloud-liquid and cloud-ice terminal velocities from `Fixed`
  to `Stokes` (`cloud_liquid_terminal_velocity: "Stokes"`) and `Chen2022`
  (`cloud_ice_terminal_velocity: "Chen2022"`). Changes the output of 1M runs that use
  the default cloud-condensate terminal velocities.

482
- `toml/default_parameters.toml` is applied to every run. Changes the output of
  the jobs that did not list it.

481
- 1-moment rain and snow sediment at the mass-weighted terminal velocity of the
  subgrid precipitation shaft and the rest of the cell
  (`shaft_weighted_terminal_velocity`). Changes the output of every 1M run
  under SGS quadrature.

480
- EDMF form drag computed from the plume radius, `α_d / 2 (1 / Rʲ + 1 / R⁰)` with
  `R = H √a`, instead of `α_d / (2 H) (1 / √aʲ + 1 / √a⁰)`: equal in exact
  arithmetic with the new parameters at their default `0`, but rounded
  differently, so prognostic EDMF jobs change by roundoff.
479
- Gravity-wave drag: each layer's non-orographic drag is divided by the mean mass of
  its two cells, the non-orographic damping layer spans at least the top three cells,
  the non-orographic drag is limited by its magnitude instead of per component, and the
  buoyancy frequency in the bottom and top cells uses a one-sided `dT/dz`
  (non-orographic and orographic). Changes the output of every run with gravity-wave
  drag enabled.

478
- Update to CloudMicrophysics 0.51: 1-moment rain collisions ramp rain freezing below freezing (`temperature_rain_collision_snow`), melt collected cloud ice above freezing (`S_accr_melt_icl_rai`), and melt snow in rain collisions only thermally; the other 1-moment tendencies change by roundoff.

477
- Switching off snow deposition growth when in clouds

476
- `toml/default_parameters.toml` sets `cloud_fraction_eps_rel = 0.05`, the
  floor of the cloud-fraction width at 5% of the subsaturation deficit, which
  lowers the cloud fraction of trace condensate in subsaturated air. Changes
  the output of the moist jobs that use this TOML with the `quadrature` cloud
  model.

475
- `toml/default_parameters.toml` (renamed from `prognostic_edmfx_1M.toml`)
  replaces most case parameter files.

474
- 1M `PrognosticEDMFX`: `toml/prognostic_edmfx_1M.toml` and
  `toml/prognostic_edmfx_1M_mlcloud.toml` set `edmf_buoyancy_clear_env_weight =
  1`, so the updraft buoyancy is referenced to the clear part of the
  environment, blended with its mean by the environment clear fraction.
  Changes the output of the jobs that use these TOMLs.

473
- `prognostic_edmfx_1M.toml` matches ClimaCoupler's `amip_progedmf_1m.toml`:
  Changes the output of every job that uses this parameter file.

472
- Tail entrainment on by default for the prognostic EDMF updraft
  (`edmf_tail_entr_fraction = 0.5`). Changes the output of every
  prognostic EDMF job with SGS covariances.

471
- The linearized saturation-excess width `σ_S` is evaluated as
  `sqrt((σ_q − γ σ_T)² + 2 γ σ_T σ_q (1 − corr))`, and the temperature
  regression on the saturation excess clamps the correlation of `T′` and `S′`
  to `[−1, 1]`. Changes the output of runs that use `σ_S` (the
  truncated-Gaussian cloud fraction and the 1M SGS closures): at rounding
  level in general, and in the node temperatures where `σ_q ≈ γ σ_T` and
  `corr ≈ 1`.

470
- Turbulent lateral entrainment `turb_entr_param_vec = [0.007, 400.0]` in
  `prognostic_edmfx_1M.toml` and `prognostic_edmfx_1M_mlcloud.toml`. Changes the
  output of every job that uses these parameter files.

469
- Non-orographic gravity-wave drag (AD99 and Beres): waves unstable at the launch
  level deposit their momentum in the first layer above it instead of being dropped,
  waves meeting an exact critical level deposit their momentum, and the momentum that
  escapes through the model top is spread over the damping layer as a mass-weighted
  uniform acceleration. Changes the output of every run with
  `non_orographic_gravity_wave` enabled.

468
- Orographic gravity-wave drag: the blocked (non-propagating) drag accumulates
  the WKB phase layer by layer and uses `wtsum = Σ Δp·weight` (GFDL
  `topo_drag`) with each cell's own pressure thickness (hydrostatic pressures on
  the bottom and top faces), starts the blocked layer in the first cell above the
  PBL-top cell and counts the phase from that cell's top face (as GFDL does) on any
  vertical grid, and the forcing limiter
  caps the vector magnitude at `3e-3·√2 m/s²` instead of clamping each component,
  and the turbulent
  orographic form drag (IFS form, `ogw_tofd_coefficient = 2.7` from ClimaParams
  1.3.9) is on by default when `topography` is `Earth`. Changes the output of
  `aquaplanet_equil_allsky_gw_raw`.

467
- Fused slab and column loops (advection, the turbulent and hyperdiffusive
  fluxes, the viscous sponge, the implicit-stage solves, the Jacobian, the
  gravity wave drag, AMD) change the order of floating-point operations.

466
- Two approximate linear-solve iterations and stage-wise state constraints
  by default; unified implicit vertical transport across dry and moist models
  with central `ᶠρ u³ ᶠinterp(e_tot) + u³ ᶠinterp(p)`, `q_tot`, and sedimenting
  microphysics tracers in the Newton residual (with central velocity Jacobian
  blocks), first-order upwind `ρtke` in the Newton residual with tridiagonal
  advection-diffusion-dissipation diagonal (omitting velocity blocks so `u³`
  sign reversals preserve M-matrix positivity), and post-Newton
  `1 + 2 C_γ`-weighted implicit first-order upwind dissipation plus
  Courant-limited `energy_humidity_upwinding` antidiffusion (Zalesak-limited for
  `vanleer_limiter`) on `e_tot - Φ`, `q_tot`, and sedimenting tracers at the
  solved velocity; `dt`-independent van Leer slopes (`zero(dt)`); stage-weighted
  surface precipitation fluxes and slab-ocean coupling; backward-Euler damping
  of parallel-decelerating orographic gravity-wave drag and `NaN` / zero-weight
  mask guard in `calc_nonpropagating_forcing!`; incremental implicit-stage
  condensate predictor, two-pass updraft area predictor, Picard cache refresh,
  per-species condensate and `q_tot` floors in 1M microphysics, Beres latent
  heating, and non-equilibrium thermodynamics, and floor plus proportional
  rescaling of updraft condensates to `q_totʲ` after the Picard microphysics
  increment (`rescale_condensates_to_total!`); stabilized implicit 1M
  microphysics Jacobian (`-Γ · C / q_sat` saturation feedback, `Float32`-safe
  denominator floors, `SGSQuadrature` `INP_limiter` unblocking, and
  `PrognosticEDMFX` `(c.ρq_x, c.sgsʲs.:(1).q_x)` off-diagonal coupling); and
  non-negative clamping of grid-mean, updraft, and environment sedimentation
  fluxes. All change results.

465
- The `TRMM_LBA` radiation takes the height profile at the current time and interpolates
  it in height on every device. This changes SCM TRMM results at the level of Float32
  rounding.

464
- Implicit Jacobian for 1M rain evaporation (`ρq_rai` diagonal: `tend/q_rai`)
  and snow sublimation/deposition (`ρq_sno` diagonal: `tend/q_sno` for
  sublimation; ventilation-integral prefactor `C = 4πn₀G/(ρλ²)·vent` for
  deposition, computed without dividing by S).

463
- `TRMM_LBA_RH` is a fraction instead of a percentage. This changes SCM TRMM
  results at the level of Float32 rounding.

462
- 1M rain and snow are placed on the precipitation shaft by default
  (`sgs_precip_incloud_fraction = 1`, `sgs_precip_fraction_floor = 0.1`).

461
- Update dependencies for v0.42.18

460
- CI moves from Julia 1.11 to 1.13.3, which changes results.

459
- When `diff_mode == Implicit()`, `edmfx_tke_tendency!` (shear, buoyancy,
  pressure-drag, detrainment shear-mixing) runs in the implicit stage next
  to `edmfx_sgs_diffusive_flux_tendency!`, so production and dissipation
  share the Newton iterate. The Jacobian is unchanged.
- Remove clipping of zenith angle

458
- Prescribed temperature tendencies (large-scale advection and radiative
  cooling, the TRMM-LBA heating rate, file-driven forcings and nudging) and
  the Held–Suarez thermal relaxation are converted to energy with the isobaric
  heat capacity (`cp_m`, `cp_d`), which changes `prognostic_edmfx_rico_column`,
  `prognostic_edmfx_trmm_column`, and `held_suarez_equil`.

457
- The 1M `rain_terminal_velocity` default flips from `Fixed` to `Chen2022`,
  so rain now falls at the state-dependent Chen et al. (2022) speed by
  default, matching snow.
- The implicit sedimentation Jacobian for rain and snow (`ρq_rai`, `ρq_sno`,
  and the first-updraft `q_rai`, `q_sno` under `PrognosticEDMFX`) uses the
  running column max of the species' terminal velocity in the derivative
  instead of the pointwise `w(q^n)`, so one Newton iteration carries
  rain/snow across multiple cells at CFL > 1. Tendency unchanged. Cloud
  liquid and cloud ice keep the pointwise `w`.

456
- Added smooth maximum on rain and snow sedimentation velocity. This changes
  SCM TRMM results

455
- `numerics_sphere_he6ze10.yml` stretches its 10 levels with `dz_top: 6500.0`,
  `prognostic_edmfx_aquaplanet` takes the 31-level grid of
  `numerics_sphere_he6ze31.yml`, and the single-column CI jobs on
  `numerics_column_ze63.yml` use `numerics_column_ze79.yml`.
- The prognostic EDMF column cases use stretched grids whose spacing follows
  `numerics_column_ze79.yml` up to their own `z_max`.

454
- `implicit_microphysics: true` (default) now additionally routes 1M
  `cloud_liquid_formation` and `cloud_ice_formation` to a second CM BMT
  call driven by `microphysics_1m_implicit_params`, applied as
  `ᶜmp_tendency_implicit` with a `−dtγ / τ_cond` and `−dtγ / τ_subl`
  Jacobian on the `q_lcl` / `q_icl` diagonals. The
  `cloud_liquid_formation: ImplicitCloudLiquidFormation` string is removed.
  The default of `update_cache_every` also flips from `"step"` to
  `"stage"`, so `set_precomputed_quantities!` fires once per IMEX stage
  instead of once per step; the 1M `allocs_limit` entries in `perf/flame.jl`
  (`flame_default_1m`, `flame_aquaplanet_progedmf_1m`) are bumped to
  accommodate this.

453
- The cloud-fraction width is floored by `σ_abs` alone; condensate is
  partitioned into its equilibrium part, normalized by that width, and the
  non-equilibrium excess, normalized with the subsaturation deficit of the
  cloud-available water; the updraft cover is evaluated against the updraft
  vapor deficit and sets the updraft's in-cloud variance in the shortwave
  inhomogeneity factor, and under `PrognosticEDMFX` the θ→T Jacobian, the
  curvature slope, the moisture-variance bound and the correlation guard are
  evaluated at the environment state.

452
- Stretched vertical grids use the two-scale
  `BoundaryLayerHyperbolicTangentStretching` rule with `dz_top` and `z_pbl`,
  so every stretched CI grid changes (#4949).

451
- The fused covariance loop reads the surface TKE at the first level, and
  `ᶜbuoygrad` is written for models without covariances.

450
- Fused column loops (`DataLayouts.foreach_column`) for the implicit and explicit
  tendencies, the precomputed quantities and caches (including the SGS covariance
  cache and cloud fraction), and the manual sparse Jacobian.

449
- Release v0.42.17: SurfaceFluxes v1.5.1 -> v1.6.0, ClimaCore v1.0.4 -> v1.0.6.

448
- 1M `cloud_liquid_formation` now defaults to `CloudLiquidFormation` (explicit
  via CM's bulk-averaged tendency); the new `ImplicitCloudLiquidFormation`
  routes it through an SGS-integrated implicit source with a `−dtγ / τ_cond`
  Jacobian diagonal.

447
- Snow falls at the Chen et al. (2022) speed by default;
  `toml/prognostic_edmfx_1M.toml` sets `snow_apparent_density` to 200.

446
- Include condensate and precipitation sedimentation enthalpy and mass-source
  dilution in `PrognosticEDMFX` updraft `mse` and `ρaʲ`, clamp laterally
  entrained environment sedimentation fluxes to non-negative values, refresh
  terminal velocities after the Picard updraft predictor, and fix 0M updraft
  precipitation removal `mse` weighting.

445
- `radiation_tendency!` for `RadiationDYCOMS` selects the inversion height `z_i`
  as the highest level with `q_tot >= 0.008` kg/kg (falling back to the closest
  level to `0.008` kg/kg when the entire column is drier), uses `p.precomputed.ᶜq_liq`,
  and applies `-ᶜdivᵥ(ᶠradiation_flux) / ᶜρʲ` to each updraft's `mse` under
  `PrognosticEDMFX`.

444
- Fix the sign of the environment lateral term in `updraft_sedimentation!`
  (where the updraft widens downward, environment sedimentation flux enters the
  updraft), and include the area fraction in its Jacobian diagonal.

443
- With the 1M microphysics and prognostic TKE, the turbulent flux of cloud
  liquid and ice blends down-gradient self-diffusion with the flux implied by
  the total-water and liquid–ice static energy fluxes (#4923).

442
- The implicit-stage Picard updraft tracer predictor includes lateral and
  turbulent entrainment toward the environment and the first-cell surface
  mass-flux source (`solve_sgs_updraft_tracers_implicit_stage_analytic!`).

441
- The equilibrium SGS condensate is evaluated under the Gaussian displacement
  truncated at `sgs_displacement_truncation` (3) standard deviations
  (`truncated_displacement_condensate`), which removes the tail condensate at
  the capping inversion of dry convective boundary layers.

440
- The SGS variance fidelity `ᶜα` is evaluated on the domain that carries the
  SGS closure (the environment under PrognosticEDMFX), and its equilibrium
  condensate uses the cloud-available excess `q_tot − q_rai − q_sno − q_sat`.

439
- Enable the EDMFX implicit-stage Picard sub-iteration by default
  (`edmfx_updraft_picard_rounds: 2`), and raise the TRMM reproducibility
  `dt` from 120 s to 180 s.

438
- TKE shear production matches the work of the SGS stresses: the vertical
  production uses `|∂_z uₕ|²/2` (no `(∂_z w)²`), and the horizontal production
  is `2 K_u,h S : Sₕ`, including the `∂ₓw ∂_z u` cross terms. The vertical
  production is the face product `2 ᶠK_u ‖𝔈‖²` interpolated to centers. The
  same shear norm enters `Ri` on the grid-mean (non-EDMF) Smagorinsky-Lilly
  path.

437
- The 1M microphysics is integrated over the Gaussian SGS distribution by the
  conditional-moment node rule; σ_S is the linearized width for the nodes, multipliers,
  cloud fraction and SGS saturation adjustment.

436
- Turbulent diffusion carries the enthalpy of each diffusing water phase
  (Yatunin et al. 2026, Eqs. 30 and 33), with the sensible heat at the heat
  capacity of the diffusing mixture, and diffuses suspended cloud species
  down their own gradients in all second-order closures and the viscous sponge;
  PROPHET grid-mean diffusive fluxes are assembled from environment and draft
  subdomain gradients; updraft mse diffusion and hyperdiffusion are invariant
  under Kirchhoff reference-temperature shifts.

435
- Smooth harmonic buoyancy bound and `1 / √(2 c_σ)` normalization for the
  turbulent vertical displacement in `materialized_displacement_length!`, with
  SGS displacement covariance defaults calibrated to MPAS DYAMOND moments on the
  model's own grid and operators (c_Δx 1.24, w_ref 1.08, τ_0 300 s, r 0.88/0.38/0.74).

434
- New version of SurfaceFluxes.jl v1.4.0 -> v1.5.1
- SGS (θ_li, q_tot) covariance from subgrid displacements (per-variable scales,
  floored buoyancy displacement), replacing the turbulent and geometric blocks;
  diagnosed T–q correlation by default; equilibrium condensate target λ_eq;
  snow falls at its fixed terminal velocity by default.

433
- Bound the along-surface SGS q variance by the variance of q_sat along the displacement.

432
- Combine the geometric vertical-displacement SGS variance with the turbulent block as a maximum
  instead of their sum.

431
- Fix sgs variance fidelity: estimate qc_eq by using the Gaussian approximation of eq condensate
- Restore per-subdomain QuadratureCloud: env condensate + EDMF updraft weighting.

430
- Snow falls at the Chen et al. (2022) speed by default; snow_apparent_density 300

429
- Local SGS variance fidelity α(TKE, l_mix, τ_mp, q_c/q_c^eq).

428
- Geometric SGS variance as a conditional parcel displacement on the
  θ_li surface
- Update to CloudMicrophysics v0.45 (joint relaxation of the vapor-driven phase changes is the default)

427
- Change the horizontal geometric SGS variance term to the isentropic form

426
- Update to CloudMicrophysics v0.44 from v0.43

425
- Add SGS T–q correlation closure and resolved vertical-gradient variance block.

424
- Van Leer-limited centered vertical gradients for θ_li and q_tot

423
- Update to SurfaceFluxes from 1.2.1 to 1.3.0

422
- Use LumpedRestriction for some horizontal gradients

421
- Change cloud fraction formulation and default ice depostion scheme

420
- Remove interface_effective_N² and interface_entrainment_diffusivity (fix GABLS)

419
- Add empirical l_TKE

418
- Compute the EDMF surface scalar coefficient and other constants in `FT`
  instead of Float64, which changes Float32 results in the last bits

417
- Update to ClimaParams 1.1.16, which changes the default of some SGS quadrature parameters.

416
- Update to ClimaParams 1.1.14 from ClimaParams 1.1.13, which changes the default
  `EDMF_interface_entr_efficiency` from 0.4 to 0.0 (2026-09-25)

415
- Share the pressure drag coefficient of the implicit updraft velocity solve with the
  TKE source, split the LES enthalpy flux, correct the AMD viscosity denominator, and
  turn hyperdiffusion off in the AMD configurations (2026-09-20)

414
- Changed the default N_ice number in vapor-ice transfer

413
- Changed solver in CloudMicrophysics.jl

412
- Add a bound for sgs variance

411
- Update to ClimaParams 1.1.9 from ClimaParams 1.1.6

410
- Add entr/detr shear-mixing source to the TKE budget and drop the stability-biased
  ᶜN²_eff in favor of the unbiased ᶜbuoygrad for center l_N, Pr_t, and the Smag-Lilly
  length scale.

410
- Update to ClimaCore 0.16

409
- Use vapor-ice timescale change, adding supercoole liquid freezing

408
- Guard against unphysical extrapolated ρa (u₃ is solved before ρa).

407
- Update dependencies: CloudMicrophysics v0.38.1 -> v0.38.3

406
- Add updraft pressure drag tke source

405
- SGS quadrature corrections: fit λ_lagrange to the discrete quadrature
  measure and add a second Newton step to _compute_z; correct the 0M
  energy sink by taking the covariance of dq_tot/dt and e_tot.

404
- SGS quadrature microphysics updates

403
- Viscous sponge: match hyperdiffusion and vertical diffusion. Energy is
  diffused as a dry-static-energy + h_eff-weighted q_tot_eff split rather
  than as total enthalpy. Water mass diffuses on q_tot_eff (rain and snow
  excluded); the aggregate tendency is distributed to the suspended cloud
  mass species (ρq_lcl, ρq_icl).

402
- Hyperdiffusion: subtract a hydrostatic reference state from the diffused
  scalars (dry-static-energy `sd_r(p)` and total-water `q_tot_r(p)`. Removes
  spurious mixing across topography from the coordinate-tilt part of `gradₕ`.

401
- Distribute the aggregate q_tot_eff diffusion of
  `edmfx_sgs_diffusive_flux_tendency!` to the suspended cloud mass and
  number species. The block was present but unreachable, so the species
  received no share of the vertical water diffusion.

400
- Update to ClimaCore 0.15.1 and Thermodynamics 1.3.0

399
- Change entrainment formula, which results in floating point differences due to
  changes in order of operations.

398
- Make rain sediment with non-constant velocity

397
- Change default ice formation to temperature dependent

396
- Make vertical water diffusion consistent: diffuse q_tot on q_tot_eff
  (excluding rain/snow), distribute the aggregate q_tot diffusion to
  suspended microphysics species (ρq_lcl, ρq_icl) via clipped ratio, and
  scale their number densities proportionally. Enthalpy uses a single-
  gradient h_eff-weighted form.

395
- Update to CloudMicrophysics 0.38.1

394
- Species-consistent hyperdiffusion.
- Apply sgs microphyiscs constraints.

393
- Change min_area_limiter_scale and turb_entr_param_vec in EDMF TOMLs

392
- Integrate the hydrostatic pressure of the single-column setups on a
  1000-element column instead of a 100-element column. Initial center
  pressures change by about 2e-4 to 4e-4 relative to the previous profile.

391
- Update SurfaceFluxes 1.0.1 → 1.1.0

390
- Remove precipitation from cloud fraction and radiation

389
- Add a temporary parameter for lateral sedimentation mixing

388
- Unify SGS vertical diffusion with grid mean. Each PrognosticEDMFX
  subdomain inherits the grid-mean specific tendency for mseⱼ, q_totⱼ,
  and matching auto-discovered SGS tracers.

387
- Change some EDMF parameters

386
- Per-subdomain SGS hyperdiffusion with the dry-static-energy +
  water-enthalpy split for mseʲ. Reverses the previous unification with
  grid-mean tendencies.

385
- Change cloud fraction formulation

384
- Unify SGS hyperdiffusion with grid mean: each PrognosticEDMFX subdomain
  inherits the grid-mean specific tendency (uniform hyperdiff in the grid
  box). Split the total-enthalpy flux into dry-static-energy + water-species
  contributions to avoid diffusing dry-air enthalpy along with water enthalpy.

383
- Add precipitation entrainment from environment into a widening updraft

382
- Update RRTMGP.jl

381
- EDMFX inversion reconstruction: harmonic-mean face interpolation of eddy
  diffusivities, stability-biased N², interface-aware effective stability
  with interfacial entrainment diffusivity, a face-native
  stability/diffusivity pipeline (also used for updraft internal diffusion),
  and the resolvability filter-scale cap max(Δx_h, Δz) on the mixing length.

380
- Reparameterize the TKE dissipation coefficient: c_d = c_m c_b / Ri_c with
  Ri_c = mixing_length_Ri_crit (default 0.25). Configurations using the
  repository TOMLs are preserved to within 1 ulp; at ClimaParams defaults
  the derived c_d is 0.224 instead of 0.22.

379
- By default update the cache once per step and not stage

378
- Apply ρe_tot/ρq_tot upwind correction as a post-Newton hook (`T_post_imp!`
  on `ClimaODEFunction`, requires ClimaTimeSteppers 0.10.4). Implicit vertical
  advection reverts to central-only; the upwind correction is evaluated on
  the Newton-solved velocity, so a sign flip of `ᶠu³` during the Newton step
  no longer produces a wrong-cell upwind flux.

377
- Carry the energy of sedimenting water at each subdomain's own value under
  PrognosticEDMFX: the grid-mean sedimentation energy flux equals the sum of
  the updraft and environment fluxes, each carrying its subdomain internal
  and kinetic energy.

376
- Implicit Jacobian only (tendencies unchanged): add the environment
  feedback to the entrainment-relaxation diagonal, and include the
  sedimentation velocity in the continuity-equation row. (The PGF Jacobian
  stencils are unchanged: the complete Exner-form linearization collapses
  analytically to the existing height-form blocks.)

375
- Remove coherent buoyancy production from TKE; decompose diffusive enthalpy
  flux into dry static energy + water enthalpy; damp the cloud-fraction floor
  as the subdomain mean saturates.

374
- Fix subsidence top BC (zero-gradient inflow at the lid instead of Extrapolate);
  remove the external-forcing top-cell tendency-zeroing workaround.

373
- Route enforce_physical_constraints! through ClimaTimeSteppers' new
  `constrain_state!` hook (per-step by default) and drop the separate
  callback. Frequencies are configurable via `update_cache_every` /
  `update_constrain_state_every`.

372
- Fix top boundary condition so total contravariant flux vanishes at the lid;
  add SGS mass flux of q_tot to continuity equation; transport SGS tracers in difference form.

371
- Update Insolation.jl to v1.2.0

370
- Move ρe_tot/ρq_tot upwind correction into implicit advection (Wfact unchanged)

369
- Clamp implicit ρa stage value to `[0, ρ·a_max]` per-cell in the column
  sweep so updraft area cannot exceed a_max when the explicit area
  limiters fail to prevent overshoot.

368
- Apply upper-area limiter to the implicit mass-flux-divergence detrainment
  prefactor so updraft area cannot grow past a_max via advection.

367
- SGS saturation moments: use linearized analytic μ_S and accumulate σ_S²
  as E[(S − μ_S)²] in one quadrature pass to avoid Float32 catastrophic
  cancellation when Var[S] ≪ (E[S])².

366
- Update to ClimaParams v1.1 (changing threshold_smooth_transition_steepness default value)

365
- PrognosticEDMFX: replace the prescribed surface-area BC with a
  surface-mass-flux BC.

364
- Change detr_massflux_vertdiv_coeff

363
- SGS cloud-fraction: non-dimensionalize variance floor.
  Replace hardcoded `σ_S_floor = 1e-6` with a scale-aware
  floor `σ_S_floor = sqrt((ε_rel · q_sat)² + σ_abs²)` that
  tracks local saturation humidity.

362
- Use ϵ_numerics(FT) (not eps(FT)) as the threshold in enforce_grid_mean_microphysics_constraints!
  and fall back to ratio = 0 (not 1) below it, so noise-level condensate is zeroed rather than
  left untouched. eps(FT) is too large for comparing agains q values close to the domain height
  where density is small (ρq / ρ can get larger than eps)

361
- SGS cloud-fraction: bugfix + smooth non-equilibrium floor. Floor `σ_S`
  at `ϵ_numerics(FT)` instead of `sqrt(ϵ_numerics(FT))` (old floor was
  ~1e-7 in Float32 and incorrectly clipped small `q_c`). Cloud fraction
  now uses an augmented `σ_aug = α · sqrt(σ_S² + σ_S_fix²)` with
  hardcoded `σ_S_fix = 1e-6` to prevent CF → 1 when both `q_c` and
  `σ_S` are tiny. `λ_lagrange` still uses `α · σ_S` for mass conservation.

360
- Changed the default snow autoconversion to NoSupersaturation

359
- Use 1D vertical column instead of minimal box for `config = column`

358
- Use the same scaling factor for diffusion and hyperdiffusion of condensate and precipitation

357
- Solve the updraft area-fraction (ρa) equation analytically at the IMEX implicit
  stage. Refactor entrainment/detrainment.

356
- Changed the default microphysics options
  - include cloud ice melt
  - make snow formation depend on supersaturation

355
- Add plots of some new diagnostics for prognostic EDMF test cases. There is no change in model behavior.

354
- Update to ClimaCore 0.14.54

353
- Remove q_tot diffusion contribution to updraft area tendency and its Jacobian entries.

352
- Truncated-Gaussian microphysics and cloud fraction closure.

351
- Add `@noinline` function barrier for SGS microphysics quadrature to improve
  GPU occupancy; this shifts codegen enough to affect reproducibility outputs.
  PR 4503; buildkite run: https://buildkite.com/clima/climaatmos-ci/builds/29967

350
- Update to CloudMicrophysics.jl v0.36 process-option API; restructured linearized
  solver introduces small floating-point rounding differences.

349
- Implicit entrainment and detrainment: split entr/detr into velocity-dependent
  coefficient and background terms; entr/detr rates updated after implicit u₃ solve.

348
- Update to ClimaCore v0.14.52

347
- Make the pressure drag term dependent on area fraction in prognostic EDMF.

346
- Remove explicit/implicit options for SGS advection, entr/detr, NH pressure drag,
  SGS vertical diffusion, and SGS mass flux. All SGS tendencies are now always
  implicit. DiagnosticEDMFX mass flux tendency moves from explicit to implicit stage.

345
- Remove duplicate `enforce_physical_constraints_callback` call

344
- Unify cloud fraction and microphysics quadrature via a shared sgs_moments
  pre-pass; replace Sommeria-Deardorff cloud fraction with hybrid logistic-CDF;
  use shape-function partition in 1M microphysics for exact mass conservation.

343
- Add three new reproducibility tests for 1M prognostic EDMFX SCM cases
  (RICO, TRMM, DYCOMS-RF02); unify and clean up their configurations.

342
- Add physical constrains callback for diagnostic EDMF

341
- Use two substeps for computing grid-mean microphysics tendencies to avoid fluctuations
  which can lead to grid-mean instabilities;
- Pass zero w_0 to entrainment and detrainment computations for prognostic EDMF to avoid
  artificial area fraction growth when wʲ ≈ 0.

340
- Update to ClimaTimeSteppers v 0.9
- Remove sgs u3 implicit subproblem tendency and Jacobian

339
- Unify prognostic EDMF parameters in 0M and 1M

338
- Add fixed terminal velocity option;
- Enforce physical constraints in a callback.

337
- Use time-averaged 1m microphysics tendencies and delete tendency limiters

336
- Introduce a smooth area-fraction limiter for generalized detrainment;
- Lower the area-fraction threshold for mixing SGS variables with the grid mean in the EDMF filter.

335
- Remove buoyancy clipping and allow negative buoyancy; solve sgs updraft velocity equation
  analytically in initialize_sgs_u₃ (and use 0 number of Newton iterations for solving this
  equation numerically by default.)

334
- Change prognostic variable names in 1M scheme: liq->lcl, ice->icl

333
- Bugfix in microphysics jacobian;
- Update edmf filter to ensure mass conservation in domain decomposition;
- Update microphysics to v0.33

332
- Change the 0M precipitation threshold to be based on supersaturation excess
  in all places

331
- Update Thermodynamics to 1.2

330
- Replace InitialConditions module with Setups module

329
- Fix mixing length computations; ignore l_tke when net production is negative.

328
- Downgrade to 1.11 due to CUDA misaligned memory error

327
- Refactor reproducibility infrastructure to use rms deviations in prognostic variables and only fail when rms deviation exceeds tolerance.
- Needs ref_counter update because reference table changes to rmse rather than mse.

326
- Update implicit timestepping for microphysics tendencies, with diagonal Jacobian entries.

325
- Update CI to 1.12

324
- Updating to SurfaceFluxesv1:
  - maxiter in surfacefluxes rootsolver calls is modified,
    solver is forced now to use 3 iterations
  - bugfix in evaporation q_tot -> q_vap

323
- Roundoff errors from change of order of operations - lazy bradcast vs caching values
  for aquaplanet equil allsky varying insol gravity wave (raw_topo) test.

322
- Fixed bug in non-orographic gravity wave parameterization where the same scratch field is used for both u and v forcings.

321
- Implicit timestepping for microphysics tendencies, with diagonal Jacobian entries.
- Change default `sgs_distribution` to `lognormal`. This affects
  SGS quadrature sampling of specific humidity for microphysics tendencies.

320
- PEDMF: solve sgs u₃ implicit equation first and then use the solution to converge other tracers in
  one Newton iteration.

319
- Clip divergence in detrainment

318
- Add GPU Orographic Gravity Wave implementation, refactor NOGW tests, add OGW tests and fix base fluxes

317
- SGS saturation quadrature fix: apply weight adjustment to prevent
  condensate from exceeding q_tot when quadrature points are clamped to zero.
  Affects all EquilMoistModel + QuadratureMicrophysics configurations.

316
- Use ARS222 as the default ODE solver for prognostic EDMF

315
- Reduce t_end of several jobs

314
- PEDMF: precompute sgs buoyancy; apply edmf filter as a callback; mix unphysical sgs with grid mean

313
- Change microphysics to using bulk microphysics tendencies, with limiters on total
   tendencies (rather than individual species tendencies).
- Change cloud fraction calculation to Sommeria-Deardorff moment-based approach, which
   underestimates cloud fraction without microphysics quadratures.

312
- Relax entr/detr limits for prognostic EDMF when entr/detr is treated implicitly

311
- Update from Thermodynamics 0.15.7 to 0.15.8

310
- Update RCEMIPII CRM box test and sponge tendencies.

309
- Stabilize prognostic-EDMF nightly build with reduced hyperdiff Prandtl number.

308
- PEDMF bugfix: return entr_detr_lim_tau for entr at the boundary when area fraction is negative

307
- Update to Insolation v1.1, with a small change in clipping of solar zenith angle.
Also change TOA flux and zenith angle for idealized insolation.

306
- Reduce default scalar hyperdiffusion coefficient (apply prandtl number parameter in the default yaml)

305
- Remove grid-scale thermo state from precomputed quantities and uses new thermodynamics functions.
(Fix main branch that is still breaking)

304
- Remove grid-scale thermo state from precomputed quantities and uses new thermodynamics functions.

303
- Remove thermo state from initial conditions, which changes the behavior of
prognostic EDMF case, possibly from the change in `enthalpy` function.

302
- Changing the diffusion used for the RCEMIPII CRM box test changes behavior.

301
- Using spacefillingcurve in SphereGrid changes order of operations, which
  will affect round-off errors in floating point calculations. Qualitatively,
  the simulations are identical. Hypothesis: this occurs in dss operations.

300
- Update to SurfaceFluxes v0.15

299
- Change single column simulations to use a minimal BoxGrid (x_elem=1, y_elem=1, nh_poly=1)

298
- Thermodynamics.jl v0.15.3 has behavioral changes, see: https://github.com/CliMA/Thermodynamics.jl/pull/293

297
- Add new dataset to reproducibility bundle : `baroclinic_wave_equil_amd/prog_state.hdf5`.

296
- Fix ρa tendencies due to vertical diffusion and hyperdiffusion of q_totʲ for PEDMF

295
- Update to SurfaceFluxes.jl v0.14.2

294
- Use grid-mean density in TKE surface fluxes

293
- Use split divergence in advection and pressure gradient

292
- Rename ρatke to ρtke and move it outside of sgs⁰ and fix a bug that there is no
hyperdiffusion of TKE when using EDOnlyEDMFX.

291
- Use grid-mean velocity in the advection of TKE

290
- Change jacobians related to the derivative of pressure with respect to density
and fix a bug in EDMF mass flux jacobian.

289
- Merging the trace gases PR again, which does change behavior slightly as a
result of reading values from params rather than from a file.

288
- Revert PR 4153, which changed ref_counter to 287

287
- Moving fixed trace gas parameters to params resulted in small changes to radiation,
likely due to slightly different float values. Additionally, added fixed trace gas
values to the RCE ci case as per Wing et. al. (2018).

286
- We don't know why, but a few (not all) cases seemed to not reproduce the reference.
  Maybe some files were not moved correctly.

285
- Use Gryanik surface flux parameters

284
- Use universal functions in SurfaceFluxes in the mixing length closure,
which changes the closure in the stable case (from Gryanik to Businger)

283
- Change the Jacobian terms related to dp_drhoq_tot

282
- Use ClimaCore.CommonSpaces constructors for Atmos spaces

281
- Clean up ci, remove some jobs

280
- Add 1M Cloud Resolving Model (CRM) RCEMIPII in a box test

279
- Use partial cloud fraction in buoyancy gradient calculation

278
- Add ∂/∂q elements to Jacobian

277
- Update to use SurfaceFluxes.jl@0.14.1. Supports Charnock-parameterization for aerodynamic roughness
(default is still user-prescribed ScalarRoughness). SurfaceFluxes catch for neutrally-stable boundary layers (ζ ≈ 0) removed.

276
- Update prognostic EDMF boundary conditions: apply equal surface fluxes to the
  updraft and grid mean, and enable entrainment of buoyant air in the first cell.

275
- Change order of GPU calculations for better performance, but it
  results in slightly different floating point rounding.  Artifacts
  all look the same.

274
- Remove unused calculation of TKE exchange in mixing length

273
- Updated deps

272
- Remove contribution from tke exchange in mixing length

271
- Change float(dt) to FT(dt) to improve type stability

270
- Introduce double sided limiters for microphysics

269
- Use the same time scale parameter for entrainment and detrainment when area fraction
  is negligible

268
- Updated deps, specifically SurfaceFluxes.jl

267
- Changed the pressure-gradient formulation to use the Exner function
  and virtual potential temperature.

266
- No behavior change, but some new diagnostics are added, and the reference
  simulations don't have those diagnostics for plotting

265
- Modify advection to discretely conserve vorticity

264
- Allow entrainment and detrainment when updraft area fraction is negligible

263
- Make vertical diffusion of updrafts implicit

262
- Add vertical diffusion to prognostic EDMF updrafts

261
- Ignore the implicit solver Jacobian for the tracer-density block from diffusion

260
- Change environment TKE to grid-mean TKE

259
- Fix env boundary values when setting implicit and explicit cache

258
- Update deps, specifically ClimaParams.jl and Thermodynamics.jl

257
- Redefine sedimentation velocity for Prognostic EDMF with 1-moment or 2-moment microphysics
  on the grid scale; fix a bug in EDMFx SGS mass flux.

256
- Fix a bug in EDMF diffusive flux

255
- Add radiation tendency to prognostic edmf updrafts

254
- Use rayleigh and viscous sponges in the prognostic_edmfx_aquaplanet

253
- Update deps, specifically ClimaParams.jl and Thermodynamics.jl

252
- Update deps, specifically RootSolvers.jl

252
- Limit the noise in ice and snow 1M microphysics scheme in cloud formation and
  limiter formulation.

251
- Remove ᶜtke⁰, ᶜh_tot, ᶜmse⁰, ᶜρ⁰, and specific quantities from precomputed quantities cache.
  Introduce helper functions to compute sums over draft, environmental volumetric variables,
  and specific env variables.

250
- Add ARG aerosol activation for 2M microphysics; increase the allocation limit for `flame_callbacks`
  from 391864 to 391942 to account for additional allocations when constructing `ClimaAtmosParameters`
  with the new aerosol parameters in `microphysics_2m_parameters`.

249
- Remove viscosity, diffusivity, and mixing length from precomputed quantities

248
- update deps: climacore 0.14.35

247
- Hyperdiffusion of enthalpy perturbation

246
- Prognostic edmf docstrings + refactor + scm_coriolis change

245
- Add 2M test case to the reproducibility job_id list

244
- Add a new test case: aquaplanet with 2M microphysics

243
- Consolidate eddy diffusivity logic in eddy_diffusion_closures.jl and mass flux
  logic in mass_flux_closures.jl, update buoyancy calculations to be consistent throughout
  (use geopotential gradient instead of g parameter), add helper functions for computing
  diffusivity/viscosity, adds l_grid to MixingLength output struct. Includes more docstrings
  and comments.

242
- Use ustar^3 surface tke boundary condition

241
- Add triangle inequality limiter from Horn (2012) and apply it in microphysics

240
- Fix a bug in viscous sponge

239
- Update mixing length formulation

238
- Limit by Pr_max = 10 (new default in ClimaParams v0.10.30)

237
- Changed the formulation of the Richardson and Prandtl numbers. We are now limiting by
  Pr_max = 100 instead of Ri_max = 0.25. Different behavior for stable and neutral conditions.

236
- Radiation fluxes in runs with the `deep_atmosphere` configuration now take into account the
  column expansion with height. Affects only cases with `DeepSphericalGlobalGeometry`.

235
- Related to #3775, the computation and update of non-orographic gravity wave (NOGW)
  are now separated into callback and tendencies update, affecting the NOGW-related
  tests.

234
- Move the virtual mass term in pressure closure to prognostic edmf momentum equation
  (This only affects prognostic edmf)

233
- modify the derivative of p and \rho with respect to qt

232
- Use lazy broadcasting instead of temp scalar in implicit solver for kappa_m vars,
  which fixes a bug that the temp scalar is updated before it is reused.
  (This only affects prognostic edmf)

231
- Add mass flux derivatives with respect to grid-mean u_3
  (This only affects prognostic edmf)

230
- Add u_{3,m} (updraft) Jacobians to updraft MSE, rho*a, and q_tot prognostic equations. Move sgs ∂ᶠu₃ʲ derivatives to BlockLowerTriangularSolve.
  (This only affects prognostic edmf)

229
- Remove derivatives with respect to grid mean rho in edmf implicit solver
  (This only affects prognostic edmf)

228
- Only treat the drag term in edmf pressure closure implicitly
  (This only affects prognostic edmf)

227
- Move nonhydrostatic pressure drag calculation to implicit precomputed quantities
  (This only affects prognostic edmf)

226
- Add updraft rho*a and u_{3,m} jacobian terms
  (This only affects prognostic edmf)

225
- Move nonhydrostatic pressure drag calculation to precomputed quantities and
  remove one reproducibility job
  (This only affects prognostic edmf)

224
- Machine precision differences due to https://github.com/CliMA/ClimaCore.jl/pull/2232

223
- Add some more jobs for reproductibility tests

222
- We don't know why, but aquaplanet_nonequil_allsky_gw_res and aquaplanet_equil_allsky_gw_raw_zonalasym
  seemed to not produce the same result between the merge-queue branch and the main branch.

221
- Change the way cloud liquid effective radius is computed for radiation

220
- Split out cached variables that should be treated implicitly, so that all
  other cached variables are no longer updated by the implicit solver

219
- Change the operations order in vertical advection upwinding

218
- Change surface flux tendency to fully explicit

217
- Change reconstruction of density on cell faces

216
- Change prescribed aerosols in `aquaplanet_nonequil_allsky_gw_res.yml`

215
- Update dependencies, including ClimaCore, which updated how metric terms are
  computed

214
- Rename some config files

213
- Update to deep-atmos eqns by default, fix vorticity diagnostic

212
- Update RRTMGP, which changes aerosol optics calculation

211
- Remove `FriersonDiffusion` and use `DecayWithHeightDiffusion` instead.

210
- Change prescribed aerosol dataset to MERRA2

209
- Floating point changes, with minor adjustments to how to sponge tendencies are
  added.

208
- Update RRTMGP to v0.19.2, which changes cloud optics slightly

207
- Changes in the CI for the working fluid

206
- Change default timestepper to ARS343

205
- A ClimaTimeSteppers update

204
- Change cloud ice effective radius

203
- Remove `override_precip_timescale`

202
- Slightly changed CO2 prescription

201
- Updated ClimaTimeSteppers to 0.7.39, slightly improving conservation properties

200
- Set NO2 in radiation to zero because there is potentially a bug in RRTMGP

199
- Moved CI to Julia 1.11

198
- Added terms to the implicit solver that result in changes in the
aquaplanet (ρe_tot) equil allsky monin_obukhov varying insol gravity wave (gfdl_restart) high top 1-moment

197
- Added single column hydrostatic balance reproducibility test

196
- Set bubble correction to false as default

195
- Use `vanleer_limiter` as default.

194
- Reproducibility infrastructure fixes.

193
- More reproducibility infrastructure fixes.

192
- Reproducibility infrastructure fixes.

191
- Reproducibility infrastructure debugging.

190
- Updated to new reproducibility infrastructure.

189
- We don't know why, but the regression tests are failing because there is no reference dataset.
  We are bumping the reference counter to see if this fixes the issue.

188
- Updated dependencies

187
- Change the model top for a few ci cases

186
- Topography dataset has been modified to the 60 arc-second ETOPO2022 dataset.
  This is behaviour changing for the gravity-wave (raw-topo) parameterization
  when computing `hmax` and `T tensor`.

185

184
- Changed default ozone profile.
  Jobs that failed:
  - Diagnostic EDMFX aquaplanet with TKE

183
- Change model top and vertical resolution

182
- We don't know why, but sphere_aquaplanet_rhoe_equilmoist_allsky_gw_raw_zonallyasymmetric
  seemed to not produce the same result between the merge-queue branch and the main branch,
  but now seems to be reproducing the same results.

181
- Ensure limit turbulent entrainment is positive

180
- Update Thermodynamics, which changes the definition of internal energy
  and enthalpy

179:
- Update Pi entr groups/ add parameter vectors

178:
- Added aerosol to one of the reproducibility tests

177:
- change numerics of non-orographic gravity waves

176:
- Switch to hyperbolic tangent stretching

175:
- Updated dependencies, DSS refactor may have different order of operations.

174:
- Reprodicibility test failed in main, try bumping the reference counter again

173:
- Refactor gravity wave parameterization

172:
- Updated dependencies

171:
- Changed start date

170:
- Moved precomputed quantities update of SSPKnoth from beginning of each timestep to end of previous timestep

169:
- Moved from Dierckx to Interpolations

168: Updated RRTMGP to v0.15.0
- Updated RRTMGP artifact
- Split solver into longwave and shortwave solvers

167:
- Removed the filter for radiative fluxes when zenith angle is close to 90 degrees

166:
- Move to SSPKnoth

165:
- Removed reference state for the dycore

164:
- Changed approximation for erf in calculation of some boundary conditions for EDMF.

163:
- Fixed bug introduced in 162

162:
- Changed the order of operations in surface conditions calculation.

161:
- Change domain top to 55 km in simulations with high top

160:
- Introduces initial conditions for the baroclinic-wave
  test case in a deep-atmosphere configuration. Modifies
  existing config to use `deep_atmosphere` mode.

159:
- Changed the boundary condition of edmf updraft properties
  to be dependent on the surface area

158:
 - Switched back the precipitation threshold definition in the
   0-moment scheme to specific humidity

157:
 - For the grid mean precipitation tendency in the 0-moment scheme:
    - added limiting by q_tot/dt
    - switched the precipitation threshold definition
      from specific humidity based to supersaturation based

156:
 - Changed start date (changes insolation)
=#

ClimaAtmos.jl Release Notes
============================

main
----
- [#5097](https://github.com/CliMA/ClimaAtmos.jl/pull/5097)
  ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] ![][badge-✨feature/enhancement]
  Limiters of the horizontal transport:
  - **Correction:** `apply_sem_quasimonotone_limiter` now uses the horizontally transported density.
    Before, it used the density at the start of the step,
    and changed even a uniform tracer where the horizontal flow converges or diverges.
    Runs with this key change.
  - **Selection:** `sem_quasimonotone_limiter_species` names the tracers that it limits (all by default).
    `sem_quasimonotone_limiter_bounds: nonnegative` removes only negative values,
    whereas `neighborhood`, the default, also clips maxima.
  - **Condensate:** the new key `apply_condensate_mass_limiter` keeps the condensate of 1-moment and 2-moment
    microphysics within the range of the neighboring elements. It moves the excess with its water and energy,
    so that it does not evaporate or condense water. With 2-moment microphysics, it also limits the numbers.
  - **Diffusion:** both limiters also act on the horizontal Smagorinsky-Lilly diffusion.
  - **Diagnostics:** in runs with either limiter, the horizontal mass-flux divergence is in the new diagnostic
    `tn_rho_hortraceradv`, and no longer in `tn_rho_hordyn`.
  - **Vertical water borrowing:** if `vertical_water_borrowing_species` contains `ρq_tot`,
    the limiter now corrects the density and the total energy, as it did without this key.
    1-moment runs without prognostic EDMF and with this key now compile for a GPU.
    A name that is not a tracer of the model now raises an error.
- [#5084](https://github.com/CliMA/ClimaAtmos.jl/pull/5084)
  ![][badge-✨feature/enhancement] Added diagnostics of the cloud optics inputs
  of all-sky radiation: `cdncrad`, the in-cloud droplet number concentration
  that sets the liquid effective radius, and `swcldchi`, the subgrid
  inhomogeneity factor on the in-cloud water paths in the shortwave. Results
  are bitwise unchanged.
- [#5082](https://github.com/CliMA/ClimaAtmos.jl/pull/5082)
  ![][badge-✨feature/enhancement] Added `initial_temperature_perturbation`
  (amplitude `A` in K, default `0.0`) and `initial_perturbation_seed` (default
  `0`), which add a reproducible random `±A` to the initial temperature of
  file-based setups (`AMIPFromERA5`, `MoistFromFile`, `WeatherModel`). The
  default leaves results bitwise unchanged.
- [#5083](https://github.com/CliMA/ClimaAtmos.jl/pull/5083)
  ![][badge-✨feature/enhancement] Added EDMF diagnostics for the first updraft:
  the convective mass flux `mc` (the CMIP name) and the entrainment and
  detrainment mass rates per unit volume, `mcentr` and `mcdetr`. The products
  are formed before time averaging, so their time means include the covariance
  of the factors.
- [#5075](https://github.com/CliMA/ClimaAtmos.jl/pull/5075)
  ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] `EarthTopography` holds ocean
  at sea level during the topography diffusion, using the ETOPO-derived
  land-sea mask that ClimaCoupler uses for its land fraction (the new
  `landsea_mask_60arcseconds` artifact). Free diffusion spread land out over
  the ocean, leaving 18–42% of the ocean area above 1 m (`h_elem = 16` and
  `30`) and up to 1.7 km of elevation off Peru and Chile. Ocean nodes are now
  exactly at sea level, and coastal land slopes down to them, which lowers the
  mean land elevation by 2–8%. The default `topography_damping_factor` drops
  from 5 to 2 (14 diffusion iterations instead of 32), which keeps more of the
  resolved mountain heights. Runs with Earth topography change.
- ![][badge-💥breaking] ![][badge-🔥behavioralΔ] With 1M and 2M microphysics, the
  SGS variances and T–q covariance, the moist buoyancy gradient, and the mixing
  length are diagnosed unconditionally from the gradients of cloud water
  `q_cloud = q_tot − q_rai − q_sno` (vapor plus cloud condensate) and of the
  liquid-ice potential temperature of cloud water at the air pressure, in place
  of total water and of the potential temperature that includes rain and snow,
  whose gradients include those of falling precipitation (dry and 0M models are
  unchanged). The coefficients of the buoyancy gradient take the phase partition
  of the cloud condensate. The `MLCloud` cloud fraction takes the means and the
  gradients of the same two scalars. For 1M and 2M models, the variance is output as
  `env_q_cloud_variance`, `env_q_cloud_temperature_covariance`, and
  `env_q_cloud_temperature_correlation`; requesting `env_q_tot_*` raises an
  error (`env_q_tot_*` remains valid for dry and 0M).
- ![][badge-💥breaking] ![][badge-🔥behavioralΔ] With 1M SGS quadrature, the
  post-freezing-split nodes are projected unconditionally onto the water,
  sedimentation inflow, and energy of their cell (`project_sgs_nodes!`), so that
  floors on single nodes do not supply water that the quadrature sum then has to
  give back (dry, 0M, and 2M microphysics steps are unchanged; see the
  `PrecipitatingColumn` entry below). Cells with no admissible multi-node state
  fall back to the single-node cell mean, and cells colder than `T_min_sgs` take
  that step at `T_min_sgs`; a cell that is not a valid state of moist air (not
  finite, density or temperature not positive, or no room for dry air) stops the
  simulation.
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] `PrecipitatingColumn` bounds
  `q_tot` below by the prescribed condensate where `Rico_q_tot` drops below it
  (above about 6.2 km), keeping the initial column a valid state of moist air
  (affects the 1M and 2M precipitating-column configs; neither is a
  reproducibility test).

0.44.1
------
- [#5074](https://github.com/CliMA/ClimaAtmos.jl/pull/5074)
  ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] `EarthTopography` clips
  bathymetry to zero before the topography diffusion, not only after it, so the
  ocean floor no longer drags coastal land down. At the default
  `topography_damping_factor`, this restores 13% (`h_elem = 30`) to 65%
  (`h_elem = 6`) of the global-mean surface elevation. Runs with Earth
  topography change.
- [#5071](https://github.com/CliMA/ClimaAtmos.jl/pull/5071)
  ![][badge-🔥behavioralΔ] ![][badge-✨feature/enhancement] Made
  `BlockTridiagonalJacobian` the default implicit wave-core solver. It couples
  vertical advection to acoustic and gravity waves to stabilize columns with
  large vertical Courant numbers. Select `jacobian_algorithm: "manual_sparse"`
  for the previous solver (Rosenbrock methods select it automatically).
- [#5066](https://github.com/CliMA/ClimaAtmos.jl/pull/5066)
  ![][badge-🔥behavioralΔ] Replaced undamped fixed-point EDMFX updraft `u₃¹`
  Picard updates (for `edmfx_updraft_picard_rounds >= 2`) with a gate-free
  two-point bracketed rational-secant solver backed by
  `RootSolvers.NewtonsMethodAD`, using paired mass-rate tracking,
  sign-preserving bracket shrinking, and a conservative empty-cell floor, and
  removed the fixed-point update path (no separate solver config key).
  Eliminates inflow-blocked two-cycles across sharp cloud-top inversions;
  default `PrognosticEDMFX` results change accordingly. Added `RootSolvers`
  (`compat = "1.1.1"`) as a direct dependency.
- [#5072](https://github.com/CliMA/ClimaAtmos.jl/pull/5072)
  ![][badge-🐛bugfix] The PROPHET updraft filter
  (`enforce_edmf_updraft_constraints!`), the updraft scalar solves, and the 0M,
  1M, and 2M updraft microphysics treat a cell as draft-free where `ρa` is below
  `negligible_updraft_ρa`, about `2.3e-13 kg/m³` in every float type, in place
  of `ϵ_numerics(FT)` (`2.8e-103` in Float64), so that Float32 and Float64 runs
  classify the same cells as draft-free. In Float64, a trace draft mass above a
  cumulus top kept its draft scalars and could hold the face below it closed
  where a Float32 run let the draft rise. Float32 results are unchanged;
  Float64 results with `PrognosticEDMFX` change.
- ![][badge-✨feature/enhancement] ![][badge-🔥behavioralΔ] Split turbulence
  and convection from microphysics and sedimentation in `step_column_physics!`
  with Strang splitting by default for moist `PrognosticEDMFX` models
  (`column_physics_splitting: "strang"`, `StrangColumnSplitting()`);
  `column_physics_splitting: "lie"` (`LieColumnSplitting()`) selects the
  sequential Lie splitting. With CloudMicrophysics 0.53 and first-order
  updraft transport, the 1-moment solver couples cloud formation,
  autoconversion, same-phase accretion, freezing, and precipitation–vapor
  exchange to transport. With centered updraft transport or a finite
  latent-heating cap, it couples cloud formation only. PR
  [#5064](https://github.com/CliMA/ClimaAtmos.jl/pull/5064).

0.44.0
------
- ![][badge-🔥behavioralΔ] 0M: snow falling into a cell whose wet-bulb
  temperature is above freezing melts into rain, up to the heat that brings the
  air from its wet-bulb temperature to freezing, and the energy of fusion comes
  from that cell. Without it, snow formed aloft reached warm ground and built up
  a snowpack on tropical land.
- ![][badge-💥breaking] Update to CloudMicrophysics 0.52 (module
  `MicrophysicsSolvers`). Remove the `mp1m_`, `mp1mup_`, and `mp1men_`
  diagnostics and the `heating_latent` field of `BeresSourceParams`;
  `nogw_beres_heating_latent: true` raises an error (temporarily unavailable).
- ![][badge-💥breaking] ![][badge-🔥behavioralΔ] ![][badge-✨feature/enhancement]
  Blend the unresolved in-cloud relative-variance floor of the shortwave
  effective-thickness factor (`set_sw_cloud_optical_depth_factor!`,
  `phase_blended_rv_floor`) linearly by cloud-condensate ice mass fraction
  between liquid (`cloud_liquid_relative_variance_floor`, default changed from
  `0.25` to `0.20`) and ice (`cloud_ice_relative_variance_floor`, new
  provisional parameter, default `0.54`), evaluated separately for the
  environment and for each cloudy updraft under `PrognosticEDMFX`, and taper the
  floors with horizontal grid spacing (`rv_floor_scale_factor`) below the
  `~16.7 km` mesoscale turnover scale of Boutle et al. (2014). Results with
  `QuadratureCloud` and interactive clouds in all-sky radiation change. The
  provisional parameter `cloud_condensate_relative_variance_floor` is renamed
  `cloud_liquid_relative_variance_floor`; TOML overrides must use the new name.
- ![][badge-💥breaking] Remove the `vapor_relaxation` configuration key;
  1-moment microphysics always uses joint vapor relaxation.
- ![][badge-💥breaking] Fix the Newton method of the IMEX-ARK stages to one
  iteration with the Jacobian updated each stage and solved directly
  (`wave_core_newtons_method()`); `args_integrator` rejects any other Newton
  method. Remove the config options `max_newton_iters_ode`,
  `update_jacobian_every`, `use_newton_rtol`, `newton_rtol`,
  `use_krylov_method`, `use_dynamic_krylov_rtol`, `krylov_rtol`,
  `eisenstat_walker_forcing_alpha`, `jvp_step_adjustment`,
  `use_dense_jacobian`, `use_auto_jacobian`, `auto_jacobian_padding_bands`,
  and `debug_jacobian`; the `jacobian` and `debug_jacobian` keywords of
  `AtmosSimulation`; `AutoDenseJacobian`, `AutoSparseJacobian`, and
  `SparseJacobian`; Krylov support in `Jacobian`; the autodiff CI jobs and
  configs; and `post_processing/jacobian_summary.jl`. `ode_configuration` takes
  only the algorithm name. `SparseMatrixColorings` is no longer a dependency,
  and `ForwardDiff` is a test-only dependency.
- ![][badge-💥breaking] Fix the callback cadences of the dynamics operator:
  `set_precomputed_quantities!` runs at every ARK stage and `constrain_state!`
  once per step after the post-ARK physics (every stage under
  `prescribed_flow`). Remove the config options and `AtmosSimulation` keywords
  `update_cache_every` and `update_constrain_state_every`, the
  `args_integrator` arguments of the same names,
  `update_cache_signal_handler`, `update_constrain_state_signal_handler`, and
  `WithDSSOnlyUpdateHandler`. Remove the `approximate_linear_solve_iters` and
  `implicit_diffusion` config options, `FIXED_VALUE_KEYS`, and
  `check_fixed_value_keys`; configurations that still set either key get the
  unused-key warning.
- ![][badge-💥breaking] Remove `none` from the `grid_mean_upwinding` options.
  It kept the central scalar transport of the ARK stages, which the single
  Newton iteration evaluates from stage-entry values, so it amplified.
  `AtmosNumerics` now rejects values other than `first_order`, `third_order`,
  and `vanleer_limiter`; `edmfx_upwinding: none` is unchanged.
- ![][badge-💥breaking] Remove the unused `AtmosWater.microphysics_tendency_timestepping`
  field (along with the `MTTS` type parameter of `AtmosWater`) and the
  `AbstractTimesteppingMode`, `Explicit`, and `Implicit` types. Remove the
  unused `AbstractEnvBuoyGradClosure`, `BuoyGradMean`, and `EnvBuoyGradVars`
  types.
- ![][badge-💥breaking] Remove the write-only `sfc_wₕhₜ` field from
  `p.precomputed` and add `col_unrepaired_water_deficit` (exposed via the
  `uwdef` diagnostic) for moist models, which changes the `p.precomputed`
  checkpoint layout.
- ![][badge-🔥behavioralΔ] Replace stage-wise implicit scalar transport,
  vertical diffusion, EDMFX updraft stage predictors, and implicit microphysics
  and sedimentation Jacobians with post-ARK Lie-split column operators
  (`step_post_ark_physics!`), invoked through
  `ClimaTimeSteppers.LieTrotterGodunov` (`post_ark_step!` /
  `finish_post_ark_step!`). Each ARK implicit stage solves only the vertical
  acoustic-gravity wave core via exact `BlockArrowheadSolve`
  (`max_newton_iters_ode` restored to `1`, `update_constrain_state_every`
  default changed to `"step"` and non-`"step"` cadences rejected with post-ARK
  non-equilibrium/constrained water transport or `edmfx_filter` so intermediate
  ARK stages never clip un-rewound water overshoots or read stale draft caches),
  followed once per realized step
  `Δt` by DSS-consistent vertical mass-flux reconstruction and independent
  per-species Zalesak FCT grid-mean scalar transport
  (`step_vertical_scalar_transport!`). Removes
  `ApproximateBlockArrowheadIterativeSolve`, `updraft_tendency.jl`,
  `update_*_jacobian!` for diffusion/SGS/microphysics/sedimentation,
  `microphysics/tendency.jl`, and non-split unit tests
  (`consistent_transport_tests.jl`, `edmfx_implicit_stage_tests.jl`,
  `surface_precipitation_budget_tests.jl`, `implicit_microphysics_split.jl`).
- ![][badge-🔥behavioralΔ] Move column vertical diffusion (with implicit Robin
  downward momentum drag linearization in both standalone and coupled runs,
  writing back and substep-averaging the realized surface stress in
  `sfc_conditions.ρ_flux_uₕ`), tridiagonal two-stream EDMFX transport, prognostic TKE (with implicit
  `l_mix(e^{n+1})` dissipation solved by pre-bracketed damped Newton iterations;
  `prognostic_tke: false` keeps `ρtke` fixed across split transport and TKE
  steps), conservative strictly-downward column water repair (controlled by the
  type-parameterized `AtmosNumerics.column_water_repair` / YAML
  `column_water_repair` option, adding `AbstractColumnWaterRepair` and
  `DownwardColumnWaterRepair`),
  and flux-exact `SlabOceanTemperature` exchange into `step_column_physics!`
  (subcycled at `Δt_sub ≤ dt_physics_substep` for `PrognosticEDMFX`, default
  `90secs`, with `dt_microphysics_substep` defaulting to `180secs` to run
  coupled microphysics on a coarser stride within those substeps, and
  `edmfx_updraft_picard_rounds`
  restored to `2`; `amip_target.yml` and the prognostic-EDMF aquaplanet
  longruns now inherit `ARS343` with `dt = 360secs` on `he16ze79`,
  `dt = 180secs` on `he30`, and `dt_nogw = 1hours`). Inside
  `step_column_physics!`, mid-step cloud-fraction and closure refreshes reuse
  the start-of-step DSSed horizontal-gradient invariants of the geometric SGS
  variance (`p.scratch.ᶜhgrad_inv_{q,θ,θq}`), keeping the column-physics step
  column-local with no mid-step horizontal gradients or MPI halo exchanges.
  Under `PrognosticEDMFX`, `step_edmf_and_env_turbulence!` advances draft
  scalars in
  mass-flux form consistent with `ρaʲ` continuity and unifies the resolved
  vertical mass flux `ᶠF̃` with `F¹` plus environment Zalesak FCT so draft-only
  scalars stay out of the environment. Column operators use level-parallel
  `DataLayouts.foreach_column` kernels and `ClimaCore.ColumnSolvers`
  (`implicit_vertical_diffusion!`, `implicit_vertical_transport!`, PCR
  tridiagonal solvers, and column reductions).
- ![][badge-🔥behavioralΔ] Integrate cloud microphysics and unbounded-Courant
  sedimentation jointly in a top-down column sweep
  (`step_coupled_microphysics_sedimentation!`), using `coupled_step_1m` and
  `coupled_step_2m` of `CloudMicrophysics.BulkMicrophysicsTendencies`. Adds
  compact conditional-moment quadrature for 1-moment schemes, GPU active-column
  compaction via `DataLayouts.IJHMask` for grid-mean and EDMFX 1-moment sweeps,
  and re-enables 2-moment microphysics configurations (subcycled at
  `dt_sub_2m = 30 s` with prescribed-aerosol activation).
- ![][badge-💥breaking] Remove `implicit_microphysics`,
  `microphysics_n_substeps`, and `microphysics_n_substeps_quadrature` from
  `default_config.yml`. The remaining compatibility keys that select nothing in
  the split step accept only their default and raise an `ArgumentError`
  otherwise: `implicit_diffusion: true` (now the default) and
  `approximate_linear_solve_iters: 2`. The configurations in `config/` no
  longer set them. `AtmosNumerics` loses `diff_mode`, and
  `NonEquilibriumMicrophysics1M` loses `n_substeps` and `n_substeps_quad`.
  Rosenbrock algorithms (e.g. `SSPKnoth`) are supported under
  `LieTrotterGodunov` via exact step-integrated mass-flux reconstruction on 1D
  columns and unlimited 2D/3D grids (`ClimaTimeSteppers`'s Rosenbrock solver
  does not apply horizontal tracer limiters).
  `ManualSparseJacobian` and `AutoSparseJacobian` lose the
  `approximate_solve_iters` keyword. IMEX tableaus with a non-uniform implicit
  diagonal (e.g. `HOMMEM1`) are accepted; `p.dtγ` is zero for them.
- ![][badge-🔥behavioralΔ] The `tn_<field>_<process>` tendency diagnostics
  report realized per-operator tendencies `(Y_after - Y_before) / Δt` of the
  most recent step for the operators `ark`, `vtrans`, `turb`, `wrepair`,
  `micro`, and `fixer`, which sum to the change of the state over the step;
  `RealizedIncrements` records them only after such a diagnostic is
  requested. The instantaneous ARK tendencies `iva`, `hordyn`,
  `hortraceradv`, `expvadv`, `hdiff`, and `additional` remain. Removes the
  `sgsvadv`, `vdiff`, `edmfdiff`, `entrdetr`, `edmfmflux`, `edmfbc`, and
  `tn_sgsrhoa_aggregate` diagnostics and the tendency functions only they
  called:
  `edmfx_sgs_vertical_advection_tendency!`,
  `vertical_diffusion_boundary_layer_tendency!`,
  `edmfx_sgs_diffusive_flux_tendency!`, `edmfx_sgs_mass_flux_tendency!`,
  `edmfx_entr_detr_tendency!`, `edmfx_boundary_condition_tendency!`,
  `edmfx_tke_tendency!`, `surface_flux_tendency!`, and
  `pressure_work_tendency!` (with `vertical_diffusion_boundary_layer.jl`,
  `surface_flux.jl`, `edmfx_tke.jl`, `pressure_work.jl`, and their unit tests).
- ![][badge-🔥behavioralΔ] 1M rain–ice collisions follow the
  `temperature_rain_collision_snow` ramp of `CloudMicrophysics`
  (`coupled_step_1m`), ramping accretion of cloud ice by rain to snow and
  rain freezing as temperature rises past `T_freeze`.
- ![][badge-🔥behavioralΔ] `toml/default_parameters.toml` sets
  `microphysics_max_latent_heating_rate = inf` by default (disabling the 1M
  latent-heating rate cap unless overridden). When a finite
  `max_latent_heating_rate` is set, the limiter bounds the temperature change of
  the cell step, `ΔT = (L_vl Δq_liq + L_vi Δq_ice) / c`, with internal-energy
  latent heats and the post-step `c_v` (`FixedDensityEnergy`) for the isochoric
  grid-mean and EDMF environment steps and enthalpy latent heats and `c_p`
  (`FixedPressureEnthalpy`) for EDMF updrafts, so freezing and riming heat enter
  through `L_vi - L_vl`.
- ![][badge-🔥behavioralΔ] 0M `PrognosticEDMFX`: each subdomain splits its
  precipitation removal into rain and snow by its own temperature, and passive
  updraft tracers are diluted by the removed water, `S_χ = -χ S_qt`.
- ![][badge-🔥behavioralΔ] The environment sedimentation energy flux carries
  the condensate kinetic energy at the environment terminal velocity, so the
  grid-mean flux is the sum of the subdomain fluxes.
- ![][badge-💥breaking] P3 (`microphysics_model: "2MP3"`) is not supported by
  the split column physics and raises an `ArgumentError`.
- ![][badge-🐛bugfix] With 1-moment or 2-moment microphysics, the final
  cloud-fraction update of `set_covariance_cache_and_cloud_fraction!`
  dispatches on the cloud model. It always applied the quadrature closure
  (`set_sgs_moments_and_cloud_fraction!`), which overwrote the `MLCloud` and
  `GridScaleCloud` cloud fractions. Under `PrognosticEDMFX`, `MLCloud` now
  predicts the environment cloud fraction (kept in `ᶜcloud_fraction⁰`) and
  combines it with the updraft cloudy area fractions, as the quadrature closure
  does, and `GridScaleCloud` sets `ᶜcloud_fraction⁰` to the binary cover of the
  environment cloud condensate. Results with `MLCloud` or `GridScaleCloud` and
  1M/2M microphysics change.
- ![][badge-🚀performance] On GPUs, the coupled 1-moment microphysics and
  sedimentation sweep with `PrognosticEDMFX` and SGS quadrature runs one level
  at a time (`coupled_sweep/worklist_1m.jl`): a kernel with one thread per
  column prepares the quadrature nodes of the level, kernels with one thread
  per active node and per active updraft cell take the microphysics steps, and
  a kernel with one thread per column commits the level. It is about twice as
  fast as the column sweep on a spun-up AMIP state. Its results agree with
  those of the column sweep to rounding error, so GPU results with this
  configuration change at that level. ClimaAtmos now depends on Atomix.jl.

0.43.3
------
- ![][badge-🚀performance] Optimize non-orographic gravity wave (AD99/Beres) GPU
  kernels by inverting column sweeps to register-resident `(n, k)` loops
  (`NOGWAD99WaveforcingSweep`, `NOGWBeresWaveforcingSweep`), replacing the
  materialized phase-speed `NTuple` with `UniformPhaseSpeeds` on uniform grids,
  fusing column preparation into `NOGWColumnPrepSweep`, and early-exiting
  inactive Beres columns. `BeresSourceParams` enforces `n_ν >= 5` and
  `0 <= ν_min < ν_max` at construction. Beres columns with no launch level
  (`ρ_source == 0`) get zero Beres drag and keep their AD99 drag (before, `a_cover / 0`
  gave `NaN`, and the limiter then zeroed the AD99 drag as well); other columns are
  unchanged.
- ![][badge-🔥behavioralΔ] The `mslp` diagnostic reduces the surface pressure to
  mean sea level with the ECMWF IFS method that gives ERA5's `msl` (Trenberth et
  al. 1993): the lowest-level temperature is extrapolated to the surface, and the
  air column below the surface is limited to 290.5 K over warm terrain and raised
  toward 255 K over cold terrain, with the dry gas constant. It reduced from the
  lowest model level with a fixed 6.5 K/km lapse rate, which, compared with the
  IFS method, overestimated `mslp` by up to ~30 hPa over cold high terrain
  (Antarctica, Greenland) and underestimated it by up to ~20 hPa over warm high
  terrain (Tibet in summer). Ocean points (zero surface altitude) are unchanged
  up to the hydrostatic half cell below the lowest level. `mslp` is now also
  available for dry models, and its standard name is
  `air_pressure_at_mean_sea_level`.
- ![][badge-🚀performance] ![][badge-💥breaking] The parameter structs, and the
  model structs with float parameters (e.g., hyperdiffusion, sponges, and
  topography), are defined with `ClimaParams.@params`. In the default "type"
  mode of ClimaParams, they are singletons that hold their values in a type
  parameter, so GPU kernels do not allocate any registers or parameter memory
  for them. Read parameter values with `getproperty`, since `getfield` returns
  `nothing` in "type" mode. Workflows that construct many parameter sets should
  set the `CLIMA_PARAMS_MODE` preference of ClimaParams to `"bits"`, which keeps
  parameter values in struct fields and avoids recompilation for every new set
  of values. The keyword constructor
  `PrognosticEDMFX(; n_updrafts, prognostic_tke, area_fraction)`, which conflicts
  with the keyword constructor that `@params` defines, is removed; use
  `PrognosticEDMFX{n_updrafts, prognostic_tke}(area_fraction)` instead.

- ![][badge-💥breaking] The vertical upwinding options are reduced to two:
  `grid_mean_upwinding` (default `vanleer_limiter`) replaces
  `energy_humidity_upwinding` and `tracer_upwinding`, and `edmfx_upwinding`
  (default `first_order`) replaces `edmfx_mse_humidity_upwinding`,
  `edmfx_tracer_upwinding`, and `edmfx_sgsflux_upwinding`. The draft values in
  the SGS mass flux onto the grid mean now take the reconstruction of the draft
  advection, so the draft content changes by the flux the grid mean receives,
  and `third_order` is no longer accepted for them. Results change only for
  configurations that set the merged options differently:
  `prognostic_edmfx_rico_column_2M` now advects its passive tracers with
  `vanleer_limiter` instead of `first_order`.
- ![][badge-🐛bugfix] The PROPHET SGS mass flux onto the grid mean is the
  transport by the subdomains minus the resolved transport of the grid-mean
  advection, `Σⱼ ρ̂aʲ u³ʲ (χ̂ʲ - χ̂⁰) + ρ̂ u³ (χ̂⁰ - χ̂)`, with `ρ̂aʲ u³ʲ` the mass
  flux of the draft continuity equation, so that the grid-mean advection plus the SGS flux is
  exactly the sum of the draft and environment fluxes and a scalar carried by
  the drafts alone stays out of the environment. The draft values are
  reconstructed with `edmfx_upwinding` and the draft velocity, and the
  environment and grid-mean values with `grid_mean_upwinding` and the
  environment and grid-mean velocities. It replaced per-subdomain transport of `aᵏ (χᵏ - χ)` by
  `u³ᵏ - u³`, which with `first_order` upwinding made the grid-mean tracer
  overshoot and the environment tracer negative in
  `prognostic_edmfx_adv_test_column`. The Jacobian blocks of the flux are
  linearized with the draft taken as upward and the environment and grid-mean
  values upwinded with their own velocities (first-order unless the scheme is
  `none`), so that, as in the residual, the resolved-flux terms cancel where
  the drafts vanish. The draft values use `first_order` by default, instead
  of the central reconstruction of the former SGS-flux default. Results
  change for every configuration with `edmfx_sgs_mass_flux: true`.
- ![][badge-🐛bugfix] The PROPHET draft scalars are advected vertically by the
  draft mass flux, `(-∂(F χ̂) + χ ∂F) / ρaʲ` with `F` the upwind `ρaʲ` flux,
  blended into the velocity form where the draft is thin with the weight of
  `specific`, instead of in the velocity form alone. The draft content then
  changes by the flux the grid mean receives from the SGS mass flux, so draft
  scalar content is no longer lost to the environment at draft fronts. The
  mass flux upwinds the upward part of the draft velocity and the non-negative
  part of `ρaʲ`, so that a Newton iterate with a negative draft velocity or mass
  does not carry draft scalar into a nearly empty cell with its weight
  `1 / ρaʲ`. The draft continuity equation and the SGS mass flux onto the grid
  mean use the same flux, with the draft and horizontal-wind parts upwinded and
  reconstructed separately, so the draft mass, the draft scalars, and the grid
  mean stay consistent at every Newton iterate, also over topography. With `ManualSparseJacobian`, the derivative of the draft scalar
  advection with respect to `u₃ʲ` is that of the velocity form and vanishes
  where `u₃ʲ ≤ 0`, so that a Newton update does not carry draft scalars far
  past their upwind values into a nearly empty cell. In
  advection tests (`advection_test: true`), the Newton warm start keeps the
  fixed draft velocity instead of predicting it from buoyancy. Results change
  for every `PrognosticEDMFX` configuration.
- ![][badge-🔥behavioralΔ] The `prognostic_edmfx_adv_test_column` job tests the
  consistency of the grid mean with the updraft (setup
  `UpdraftTracerAdvection`, replacing `MoistAdiabaticProfileEDMFX` there):
  subsaturated total water (350 K, no condensation) in a sine-mode updraft with
  fixed velocity through a dry, slowly subsiding grid mean, with no surface
  fluxes and only advection and the SGS mass flux active. In the exact solution
  the grid-mean total water stays equal to the updraft content and the
  environment stays dry.

0.43.2
------
- ![][badge-🔥behavioralΔ] Restrict the updraft rule of the variance fidelity
  (`sgs_variance_fidelity_model: updraft`) to environment cloud supplied by the
  updrafts: its blend weight is multiplied by `λ_env f_neq`, with
  `λ_env = q_lcl / (q_lcl + q_icl)` the liquid fraction of the environment
  condensate and `f_neq` its fraction in excess of the equilibrium condensate
  of the environment's own fluctuations (`env_detrained_condensate_fraction`).
  The default `equilibrium` fidelity is unchanged.
- ![][badge-🚀performance] Hyperdiffusion computes all its Laplacians,
  including those of passive grid-scale and SGS tracers, in one slab loop
  (`p.hyperdiff.ᶜ∇²` groups their fields), and one halo exchange for the DSS of
  all of them runs while the horizontal advection tendencies are computed. Dry runs carry no
  `∇²q_tot_eff`, and only passive tracers have Laplacian fields. Results are
  bitwise unchanged.
- ![][badge-🚀performance] The DSS of the state (`Y.c` and `Y.f`), of the
  hyperdiffusion Laplacians, and of the three horizontal-gradient invariants of
  `set_covariance_cache_and_cloud_fraction!` each sends one message per
  neighboring process, using the multi-field DSS buffers of ClimaCore 1.1
  (`Spaces.create_dss_buffer(field1, field2, ...)`). `p.ghost_buffer` is one
  `Topologies.MultiDSSBuffer` for `Y.c` and `Y.f`. Results are bitwise unchanged.
- ![][badge-💥breaking] `Jacobian(alg, Y, atmos)` allocates its two state-sized
  Krylov work vectors (`ΔY_krylov`, `R_krylov`) only with the new keyword
  `krylov = true`, which defaults to `false`. Code that constructs a `Jacobian`
  directly for a Newton method with a Krylov method must pass `krylov = true`;
  runs configured through `use_krylov_method` set it automatically.
- ![][badge-🚀performance] In multi-process runs, only the root process reads
  `graceful_exit.dat` and broadcasts the result, so all ranks stop at the same
  step. The check runs every `CLIMAATMOS_GRACEFUL_EXIT_NSTEPS` steps (default
  100). `graceful_exit_callback` takes the communications context as its second
  argument.
- ![][badge-✨feature/enhancement] Add `S_freeze_lcl_icl`, the freezing of cloud
  liquid to cloud ice, to the 1-moment process diagnostics (`mp1m_`, `mp1mup_`,
  `mp1men_`), so that they cover every process rate of the CloudMicrophysics
  1-moment scheme.
- ![][badge-🚀performance] Models without `PrognosticEDMFX` or the
  stage-weighted precipitation accumulator (dry and 0-moment microphysics)
  register no `initialize_imp!` stage hook
  (`initialize_implicit_stage_hook`), so ClimaTimeSteppers applies one state DSS
  per implicit stage fewer (3 of 10 per `ARS343` step), and one
  `constrain_state!` fewer with `update_constrain_state_every = "dss"`. Results
  with horizontal DSS change at roundoff, and by more where
  `TracerNonnegativityElementConstraint` limits tracers at the pre-implicit DSS
  (`"dss"`) or before an implicit first stage (`SSP222`, `SSP322`, `SSP332`,
  `SSP433`), as the Newton solve then starts from the limited state.
- ![][badge-🔥behavioralΔ] The `tas` diagnostic (near-surface air temperature)
  is the air temperature 2 m above the apparent sink for heat, reconstructed
  from the Monin-Obukhov profiles of the surface flux solve with
  `SurfaceFluxes.screen_level_values` and stored as `sfc_conditions.T_2m`. It
  was the temperature at the bottom cell center. With `ExchangeCoefficients`, or
  with prescribed fluxes, whose surface and interior states do not determine
  the fluxes, no profile is defined, and `tas` is still the bottom cell center
  temperature. When the coupler provides the surface (`flux_scheme ===
  nothing`), the coupler writes `T_2m`; until it does (at the initial time, or
  with a coupler that does not), `tas` is the bottom cell center temperature.
  Requires SurfaceFluxes 1.5.
- ![][badge-🐛bugfix] Forwarded `vapor_relaxation` into
  `microphysics_1m_implicit_params`, added 1-moment implicit vapor-coupling
  Jacobian blocks (`(q_μʲ, q_totʲ)`, `(ρq_μ, q_totʲ)`, `(ρq_μ, q_νʲ)`, and
  grid-mean `(ρq_μ, ρq_tot)` with cloud and rain gated on `not_quadrature`),
  and added `_WaterCoupledSolve` so the linear solve captures multi-species
  vapor competition while preserving sedimentation vapor invariance
  (`Δq_v = 0`). The solver applies the couplings between the condensates of one
  water block through `A[μ, ν] = −A[μ, q_tot]`, which holds for vapor exchange,
  so the matrix stores no `(μ, ν)` blocks.
- ![][badge-🐛bugfix] With `cloud_model: "MLCloud"`, `build_mlcloud` in the
  `ClimaAtmosFlux` extension reads only the network from the
  `Optimisers.Restructure` stored in the architecture file and rebuilds the
  restructure with `Flux.destructure`, so the file loads with Optimisers 0.4.13,
  whose `Restructure` has more fields than the one that wrote it. The network is
  bitwise unchanged.

0.43.1
------
- ![][badge-🔥behavioralΔ] Change the default parameters of the EDMF, 1-moment
  microphysics, and SGS cloud scheme.
- ![][badge-✨feature/enhancement] Add an optional prescribed-aerosol droplet
  number for the liquid cloud optics of `allsky` / `allskywithclear` radiation
  (`aerosol_radiation_nd`, default `false`). With it on, the droplet number in
  the Liu–Hallett effective radius is diagnosed from the submicron soluble CCN
  mass `M = ρ (SO4 + 0.5 OC2 + 0.1 OC1 + SSLT01 + 0.25 SSLT02)` as
  `N = N₀ (M / 4e-10)^β`, floored at 25 cm⁻³ and saturating smoothly toward
  350 cm⁻³, with the new parameters `aerosol_nd_reference_number` (`N₀`,
  9e7 m⁻³) and `aerosol_nd_mass_exponent` (`β`, 0.41). Radiation only; the
  microphysics is unchanged.
- ![][badge-💥breaking] Remove the ML-based aerosol droplet number of the liquid
  cloud optics (`ml_N_cloud_liquid_droplets`, `sum_aerosol_bins!`, the `aml`
  field of `cloud_parameters`). Its calibration coefficients
  (`dust_calibration_coefficient`, `seasalt_calibration_coefficient`,
  `ammonium_sulfate_calibration_coefficient`,
  `liquid_water_specific_humidity_calibration_coefficient`) are no longer read.
- ![][badge-✨feature/enhancement] Add a convective vertical velocity for the
  `Kessler1M` rain autoconversion of the `PrognosticEDMFX` environment
  (`env_autoconversion_velocity`). The fraction `f_neq` of the environment cloud
  condensate in excess of its SGS equilibrium value, which detrainment from
  updrafts supplies, converts at `max(w⁰, f_neq (c_w w_up + w_d))`, with `w_up`
  the area-weighted mean updraft velocity of the cell. The new provisional
  parameters `sgs_env_autoconversion_updraft_velocity_weight` (`c_w`) and
  `sgs_env_autoconversion_detrained_velocity` (`w_d`) are `0` by default, which
  keeps the environment vertical velocity `w⁰`. The `mp1men_` diagnostics are
  evaluated at the same velocity.
- ![][badge-🔥behavioralΔ] Change the default 1-moment cloud-condensate terminal
  velocities from `Fixed` to `Stokes` for cloud liquid
  (`cloud_liquid_terminal_velocity: "Stokes"`) and `Chen2022` for cloud ice
  (`cloud_ice_terminal_velocity: "Chen2022"`), matching the state-dependent
  `Chen2022` defaults used for rain and snow.
- ![][badge-🔥behavioralΔ] With 1-moment microphysics under SGS quadrature, rain and
  snow sediment at the mass-weighted mean of the terminal velocities in the
  precipitation shaft and in the rest of the cell (`shaft_weighted_terminal_velocity`),
  consistent with the shaft placement of the microphysics rates
  (`sgs_precip_incloud_fraction`, default `1`). In a shaft at the default floor of `0.1`
  of the cell, rain falls 1.2-1.7x faster (more for lighter rain) and snow ~1.2x faster
  than the same mass spread over the cell.
- ![][badge-✨feature/enhancement] The 1-moment cloud liquid and cloud ice terminal
  velocities can be evaluated at the in-cloud specific humidity `q / clamp(CF, c_min, 1)`,
  with `c_min` the new parameter `sgs_cloud_sedimentation_cf_floor` in `(0, 1]`. `q` and
  the cloud fraction `CF` are those of the cell or, with `PrognosticEDMFX`, of the
  environment. The default `1` keeps the velocities at the mean specific humidity.
- ![][badge-✨feature/enhancement] `InvZEntrainment` has an optional subsaturation term
  that raises dynamical entrainment where a draft is moister than its environment,
  `(c_sub / H) max(0, RHʲ - RH⁰ʲ)^p_sub` with `H` the pressure scale height and both
  relative humidities taken against saturation over the draft condensate. It is off by
  default (`entr_subsat_coeff = 0`); `entr_subsat_power` sets `p_sub`.
- ![][badge-🔥behavioralΔ] The relative-humidity contrast `Π₄` of `PiGroupsEntrainment`
  measures the environment against saturation over the draft condensate, the reference of
  the draft relative humidity. Below freezing, a condensate-free environment was measured
  against ice and a liquid draft against liquid, which shrank the contrast by a factor of
  about 3 at 258 K. This changes `PiGroups` runs with supercooled or mixed-phase drafts.
- ![][badge-✨feature/enhancement] EDMF updraft plume radius `R` (`plume_radius`)
  with a height-growing floor `min(c_R (z − z_sfc), R_max)`, shared by the form
  drag and a new TKE-driven turbulent entrainment `2 c_e √tke / R`, plus an
  optional Gaussian height taper of turbulent entrainment. New provisional
  parameters `pressure_drag_plume_radius_slope`, `pressure_drag_plume_radius_max`,
  `turb_entr_tke_coeff`, `turb_entr_height_scale`, all default `0` (off).
- ![][badge-🔥behavioralΔ] Set `Setups.ISDAC` surface sensible and latent heat
  fluxes to zero (`shf = 0`, `lhf = 0`) per Ovchinnikov et al. (2014), Appendix
  A2 (previously `MoninObukhov(; z0 = 4e-4)` computed interactive surface heat
  and moisture fluxes from `T_sfc = 267 K`, altering existing ISDAC runs such as
  `les_isdac_box.yml`), apply `RadiationISDAC` longwave heating consistently to
  `PrognosticEDMFX` updraft MSE, and add the `Setups.MPACE` single-layer Arctic
  mixed-phase cloud setup (`MPACEForcing`, `prognostic_edmfx_isdac_column.yml`,
  and `prognostic_edmfx_mpace_column.yml`).
- ![][badge-🔥behavioralΔ] ![][badge-✨feature/enhancement] `toml/default_parameters.toml`
  is applied to every `AtmosConfig` as a default layer: ClimaParams defaults, then this
  file, then the files under the `toml` config key. Its entries are not overrides, so
  `strict_params` does not flag unused ones. `ClimaAtmosParameters(FT)` (and so
  `AtmosModel`, `AtmosSimulation(model; ...)` and the presets) and the single-set `FT`
  constructors such as `TurbulenceConvectionParameters(FT)` also apply it. Runs that did
  not list it change results, and the shipped configs no longer list it. Its path is
  `ClimaAtmos.Parameters.DEFAULT_PARAMS_FILEPATH`, and
  `ClimaAtmos.create_toml_dict(FT; override_file)` builds a dictionary with the same
  layers.
- ![][badge-💥breaking] ![][badge-🔥behavioralΔ] Update to CloudMicrophysics 0.51.
  In 1-moment rain collisions with cloud ice and snow, collected rain freezes over a linear
  temperature ramp below freezing (`temperature_rain_collision_snow`), collected cloud ice
  melts into rain at and above freezing, and snow melts only by the sensible heat of the
  collected rain. In 1M process diagnostics (`mp1m_`, `mp1mup_`, `mp1men_`),
  `*_S_accr_rai_sno_warm` is removed and `*_S_accr_melt_icl_rai` is added.
- ![][badge-🚀performance] The parameter structs of CloudMicrophysics 0.51 are defined with
  `ClimaParams.@params`, so that they hold their values in a type parameter and GPU kernels do
  not allocate any registers or parameter memory for them. Its 1-moment tendencies do less work
  per point.
- ![][badge-🐛bugfix] Non-orographic gravity-wave drag (AD99 and Beres) now deposits
  exactly the momentum each layer gives up on stretched and deep-atmosphere grids. Each
  layer's flux is divided by the mean mass of the two cells it spans (the model's own
  `ρ·J/ΔA`, which grows with height on a deep-atmosphere grid) before being split between
  them, so the flux is per unit area of the bottom face. It was divided by
  `√(ρ_k ρ_{k+1})·Δz`, which left a second-order error on uniform and stretched grids and,
  on deep-atmosphere grids, an error equal to the area growth from the surface (about 1.6%
  at 50 km). This changes the results of every run with `non_orographic_gravity_wave`
  enabled.
- ![][badge-✨feature/enhancement] A warning is logged when `dt_nogw` or `dt_ogw` is not a
  whole number of model steps, giving the actual times between drag updates.
- ![][badge-🔥behavioralΔ] The non-orographic gravity-wave drag is limited by the magnitude
  of the drag vector, 3e-3·√2 m/s² as in the orographic scheme, so it keeps its direction
  where the limit binds. Each component was clipped to ±3e-3 m/s² separately, which rotated
  the drag. Non-finite values are still set to zero, and a `@debug` check reports them.
- ![][badge-🔥behavioralΔ] The non-orographic gravity-wave damping layer, which receives
  the momentum flux escaping the model top, now always spans at least the top three cells.
  With fewer levels above `nogw_damp_pressure` (e.g. the default 30 km top and 85 Pa), it was
  one or two top cells; a warning is now logged in that case. Single columns use the top three
  cells instead of the top cell.
- ![][badge-🐛bugfix] The non-orographic and orographic gravity-wave buoyancy frequency in
  the bottom and top cells now uses the one-sided `dT/dz` across the face to the neighbouring
  cell. Previously it was about half of that, as the boundary face took the end-cell
  temperature, so `N²` was about 10% too low in the top cell (stratospheric warming) and
  too high in the bottom cell (where temperature falls with height). This changes the
  results of every run with either scheme enabled.
- ![][badge-🔥behavioralΔ] The implicit stage is one Newton problem whose
  residual matches the ODE: `energy_humidity_upwinding` is applied in the
  residual, `post_newton_stage_update!` and
  `compensate_explicit_scalar_advection` are removed, and `max_newton_iters_ode`
  defaults to 2. Changes the output of every job with implicit vertical
  advection or `PrognosticEDMFX`.
- ![][badge-🔥behavioralΔ] The `PrognosticEDMFX` updraft `u₃` and `ρa` are Newton
  unknowns with physical right-hand sides (`updraft_tendency.jl`) and manual
  Jacobian blocks, replacing the closed-form stage solves and
  `edmfx_updraft_picard_rounds`. The Newton guess is the analytic `u₃` solve and
  one upward sweep of `ρa` and the draft scalars. The updraft's own velocity and
  the horizontal wind across sloping levels are upwinded separately.
- ![][badge-🔥behavioralΔ] `min_area_limiter_scale` and `max_area_limiter_scale`
  are removed. Bounds-restoring terms keep the updraft `ρa` in `[0, ρʲ a_max]`
  and `u₃ ≥ 0`, at 1 s⁻¹ (`1/dt` under `prescribed_flow`), and `edmfx_filter`
  clamps `ρa` to `ρʲ a_max`. `PrognosticEDMFX` without `edmfx_filter` errors on
  IMEX tableaus that evaluate the implicit tendency explicitly (SSP333,
  ARK437L2SA1, ARK548L2SA2, IMKG343a).
- ![][badge-🔥behavioralΔ] With `ManualSparseJacobian`, non-equilibrium
  precipitation, and `update_cache_every = "stage"`, the stage-weighted surface
  precipitation (and the slab ocean's share of it) is sampled by the first
  `cache!` call of each implicit stage, so the column-plus-slab water budget
  closes.
- ![][badge-💥breaking] Orographic gravity-wave drag (`raw_topo`, `raw_topo_online`,
  `gfdl_restart`) raises an error with `topography: "NoWarp"`, since a flat surface has no
  subgrid mountains; with `NoWarp` it used Earth's drag tensor. `gfdl_restart` also raises
  an error with any `topography` other than `Earth`, since it always reads Earth's drag
  file. Downstream configs (e.g. ClimaCoupler) that set `orographic_gravity_wave` with the
  default `topography` (`NoWarp`) now get this error. `aquaplanet_equil_allsky_gw_raw`,
  `bm_gravity_wave` and `prognostic_edmfx_aquaplanet_gpu` now use `topography: "Earth"`
  with `topo_smoothing`, and `aquaplanet_nonequil_allsky_gw_res_2M` no longer turns on
  orographic drag.
- ![][badge-🔥behavioralΔ] The orographic gravity-wave drag follows GFDL `topo_drag` in six
  more details, which changes every run with it: the base flux reads the low-level wind,
  density and buoyancy frequency one cell higher, in the first cell above the PBL-top cell;
  the wind curvature keeps its sign, so it can widen the effective obstacle width (up to
  2·L₀) as well as narrow it; the face wind along the drag direction is floored after
  interpolation; the blocked-drag weight is the center pressure minus the pressure at
  `z_ref` instead of interpolation across the faces; the PBL top is searched only where the
  pressure is at least half the surface (bottom-face) pressure, not half the lowest
  cell-center pressure; and the propagating flux is built on cell faces, so a wave breaking
  at its source no longer puts up to half of its drag into the PBL-top cell.
- ![][badge-🐛bugfix] The orographic gravity-wave preprocessing (`compute_OGW_info`, run by
  `raw_topo_online` and used to build the `raw_topo` artifacts) uses the true east-west grid
  spacing at every latitude: `cos(lat)` was floored at `cos 60°`, so east-west slopes were
  too small poleward of 60°. The drag tensor is now zero poleward of 88°. Longitude now
  wraps around: at the ±180° edge of the elevation grid, the windows and slopes use the
  terrain on the other side instead of stopping at the edge. This changes only terrain
  within about one smoothing window (about 200 km at `h_elem = 16`) of the 180° meridian.
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] The preprocessing averages the drag tensor and
  `max(0, h₀)^(2−γ)` over blocks about one model grid spacing wide before regridding, as
  GFDL remaps them conservatively, and only then converts the latter to `hmax`. The tensor
  at a single point acts against only some wind directions; the block means act against
  every wind direction on about 99.9% of the land area at `h_elem = 16`, up from about 64%
  with the artifacts on `main`. The elevation is sampled about every 7.5 km
  (`ogw_topography_stride`), a tuning choice, instead of at a quarter of the smoothing
  scale. The smoothing window grows with the model grid spacing while the sampling
  stays at 7.5 km, so the preprocessing (and `raw_topo_online` start-up) runs slower on
  coarser grids.
- ![][badge-🔥behavioralΔ] The `raw_topo` artifacts (`ogw_computed_drag_h*`) are rebuilt with
  the fixes above and the default smoothing fraction `ogw_smoothing_scale_fraction = 1.0`
  (they used 0.15), so `raw_topo` output changes. `hmax` is about 3 times larger, so more
  drag goes to blocked flow (low-level air that goes around a mountain, not over it). In one
  10-day run at `h_elem = 16`, the area-integrated stress relative to `main` was 1.25 times
  globally, 1.42 for blocked drag, 1.15 for propagating drag, and unchanged for turbulent
  orographic form drag (TOFD); Antarctica 2.80, partly from a known leftover (poleward
  overestimation of east-west drag); and Himalaya/Tibet 0.73. The runtime changes above,
  with `main`'s drag files, give 0.82 times the global total; the rest of the change comes
  from the new drag files. How this changes the winds and climate is not yet known; that
  needs longer runs. Each drag file stores a build record (preprocessing version, `h_elem`,
  `γ`, `h_frac`, `α_smoothing`, float types, elevation file); `raw_topo` now refuses a file
  whose build record is missing or whose version or `h_elem` differ.

0.43.0
------
- ![][badge-🔥behavioralΔ] ![][badge-🚀performance] Update to CloudMicrophysics 0.50.
  1-moment snow deposition defaults to `DepositionWithoutCloudCondensate` (no snow
  deposition where cloud liquid or cloud ice is present; sublimation is unchanged), and
  pointwise 1-moment all-zero early exits are delegated to
  `CloudMicrophysics.BulkMicrophysicsTendencies`.
- ![][badge-✨feature/enhancement] Subsaturation-deficit floor of the
  cloud-fraction width (provisional parameter `cloud_fraction_eps_rel`,
  `ε_rel`): `σ_aug = √((α σ_S)² + (ε_rel max(0, −μ_S))² + σ_abs²)`, which
  makes the cloud fraction of subsaturated air vanish with its condensate. The
  default `0` supersedes the ClimaParams value `0.02` and leaves results
  unchanged; `toml/default_parameters.toml` sets it to `0.05`.
- ![][badge-✨feature/enhancement] Parameter files listed under the `toml` key
  are merged in order, and a parameter set in more than one file takes the
  value from the last one with a warning. A case file can list only its differences:
  `toml: [toml/default_parameters.toml, my_case.toml]`.
- ![][badge-🔥behavioralΔ] `toml/prognostic_edmfx_1M.toml` is renamed to
  `toml/default_parameters.toml`. Most jobs are changed to use this toml.
- ![][badge-✨feature/enhancement] ![][badge-🔥behavioralΔ] Clear-environment
  updraft buoyancy reference for 1M `PrognosticEDMFX` (provisional parameter
  `edmf_buoyancy_clear_env_weight`, `f_ev ∈ [0, 1]`, default `0`): updrafts
  rise through the clear part of the environment, so the updraft buoyancy
  (`ᶜρ_diffʲs`) is taken against the grid-mean density plus the density excess
  of the environment with the fraction `f_ev (1 − cf⁰)` of its cloud liquid
  and ice, and their latent heat, removed, where `cf⁰` is the environment cloud
  fraction of the SGS closure (`set_updraft_reference_density_excess!`). The
  excess vanishes in clear and overcast environments. It enters the updraft
  momentum and area solves and the entrainment closures, which run after the
  cloud-fraction update of the same state, so restarts are reproducible;
  the pressure work in the updraft `mse` equation keeps the grid-mean density.
  `toml/prognostic_edmfx_1M.toml` and `toml/prognostic_edmfx_1M_mlcloud.toml`
  set `f_ev = 1`, which changes the results of the 1M EDMFX column jobs,
  `larcform1_1M_prognostic_edmfx`, and the 1M aquaplanet, AMIP target, and
  benchmark configurations; the 2M RICO job, which also reads the 1M TOML,
  ignores the weight.
- ![][badge-💥breaking] Flux is now a weak dependency, The `ClimaAtmosFlux`
  extension builds the `MLCloud` network (`build_mlcloud`) and loads when `Flux`
  is imported alongside ClimaAtmos. Configurations with `cloud_model: "MLCloud"`
  need `import Flux` before the simulation is built.
- ![][badge-🔥behavioralΔ] Tail entrainment for the prognostic EDMF updraft
  (provisional parameter `edmf_tail_entr_fraction`, default `0.5`): the air
  drawn in by the dynamical entrainment is the mean of the top fraction, in
  moist static energy, of the environment's Gaussian subgrid `(T, q_tot)`
  distribution instead of the environment mean (`tail_entrainment_increments`).
  The default entrains the upper half; `1` restores environment-mean
  entrainment, as do configurations without SGS covariances.
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] The linearized saturation-excess
  width `σ_S` (`_sgs_linear_sigma_S`) is evaluated as
  `sqrt((σ_q − γ σ_T)² + 2 γ σ_T σ_q (1 − corr))`. The expanded form
  `σ_q² − 2 γ corr σ_T σ_q + γ² σ_T²` lost its significant digits where
  `σ_q ≈ γ σ_T` and `corr ≈ 1`, which `Float32` runs reached in cloud layers.
  The temperature regression on the saturation excess
  (`sgs_temperature_regression`) clamps the correlation of `T′` and `S′` to
  `[−1, 1]`, which keeps the node temperatures of the 1M conditional-moment
  rule within `σ_T |S′| / σ_S` of the mean. With `σ_S` collapsed to its floor,
  nodes reached the temperature floor and formed cloud ice in warm clouds. The
  variance fidelity `ᶜα` takes its `σ_S` from `_sgs_linear_sigma_S`.
- [#4995](https://github.com/CliMA/ClimaAtmos.jl/pull/4995)
  ![][badge-🚀performance] 1M: the time-stepper hooks defer the tendencies that
  only the implicit solve reads. The SGS moments and the implicit 1M tendency
  were evaluated at every `cache_imp!` and `cache!` call (three times per
  implicit stage), and the updraft tendency of `PrognosticEDMFX` at every
  `cache!` call. `implicit_tendency!` and `update_jacobian!` now evaluate them
  at the same state when they read them (`ensure_1m_tendencies!`), so results
  are unchanged. `set_precomputed_quantities!` and
  `set_implicit_precomputed_quantities!` evaluate everything.
- [#4995](https://github.com/CliMA/ClimaAtmos.jl/pull/4995)
  ![][badge-🚀performance] 1M: cells without cloud condensate in which every
  process rate of the bulk parameter set vanishes at all quadrature nodes
  (`BMT.no_rates`) skip the node rule. With `implicit_microphysics: true`,
  whose bulk set holds no vapor exchange, those cells hold only rain, or only
  snow at or below freezing.
- ![][badge-🔥behavioralΔ] `toml/prognostic_edmfx_1M.toml` and
  `toml/prognostic_edmfx_1M_mlcloud.toml` set the turbulent lateral entrainment
  `turb_entr_param_vec = [c₁, c₂] = [0.007, 400.0]` (was `[0.001, 1e5]`), so the
  rate `c₁ exp(-c₂ a)` mixes tracers of narrow updrafts (`a ≲ 0.01`) with the
  environment and leaves broad updrafts undiluted.
- ![][badge-✨feature/enhancement] 0M: optional below-cloud evaporation and
  sublimation of the precipitation flux (`precipitation_evaporation_0m:
  "Kessler"`, default off) in the top-down 0M column sweep of
  `step_coupled_microphysics_sedimentation!`. Evaporated precipitation returns
  the energy it was removed with, so no energy reaches the surface without
  water. With
  `PrognosticEDMFX`, the updraft precipitation timescale is
  `precipitation_timescale_updraft_ratio * precipitation_timescale` (default
  ratio 1, unchanged). New diagnostics `prevap`, `tnhusevp` and `prup`. The
  TRMM 0M EDMF column job turns evaporation on.

0.42.19
-------
- ![][badge-💥breaking] The `linear` orographic gravity-wave option and the
  `LinearOrographicGravityWave` type are removed; they were unreachable (no cache fields,
  no tendency method). Use `raw_topo`, `raw_topo_online`, or `gfdl_restart`.
- ![][badge-🔥behavioralΔ] Non-orographic gravity waves (AD99 and Beres) no longer drop
  waves that are unstable at their launch level: these now deposit their momentum in the
  first layer above it, a deliberate departure from Alexander & Dunkerton (1999, Eq. 22)
  explained in the docs. Waves that meet a critical level exactly (`c = u`) now deposit
  their momentum instead of losing it.
- ![][badge-🐛bugfix] Non-orographic gravity-wave momentum that escapes through the model
  top is redistributed over the damping layer as a mass-weighted uniform acceleration, so
  it is deposited exactly; the old divisor spread one level more than the layer had and
  ignored the level masses.
- ![][badge-🐛bugfix] The orographic gravity-wave blocked (non-propagating) drag
  now matches GFDL `topo_drag`: the WKB phase is accumulated layer by layer
  (`Σ Δz·N/V_τ`) and the column weight sum is `Σ Δp·weight`, where each cell's
  pressure thickness `Δp` is the difference across its own two faces. The blocked
  layer starts where GFDL's does: its lowest cell is the first cell above the
  PBL-top cell, so no PBL cell gets blocked drag, and the phase is counted from
  that cell's top face, on stretched grids and where the surface lies below sea
  level too. The bottom and top face pressures are hydrostatic from the adjacent
  cell, so the lowest and highest cells get their full `Δp`. The blocked layer
  was too shallow and its tendency too large. This changes the results of every
  run with `orographic_gravity_wave` enabled.
- ![][badge-🔥behavioralΔ] The orographic gravity-wave forcing limiter caps the
  magnitude of the `(u, v)` tendency at `3e-3·√2 m/s²` instead of clamping each
  component to `±3e-3 m/s²`, so the drag keeps its direction where the limiter binds.
- ![][badge-✨feature/enhancement] ![][badge-🔥behavioralΔ] The orographic
  gravity-wave scheme includes the turbulent orographic form drag (TOFD) of
  Beljaars et al. (2004) in its IFS form, a near-surface drag from orography
  with scales below about 5 km. Its input, the standard deviation of the
  filtered orography, is computed at initialization from the 60 arc-second
  ETOPO 2022 elevation as in the IFS. It is on by default at 2.7 times the IFS
  amplitude (new ClimaParams parameter `ogw_tofd_coefficient = 2.7`, which
  requires ClimaParams 1.3.9; `1` gives the IFS drag and `0` disables it)
  whenever `topography` is `Earth` and the gravity-wave drag uses Earth
  orography, and it is applied every step with the current wind in a
  backward-Euler form, so one forward-Euler step cannot reverse the wind. See the
  Orographic Gravity Waves docs page.
- ![][badge-🔥behavioralΔ] Change the default `approximate_linear_solve_iters`
  from `1` to `2` and `update_constrain_state_every` from `step` to `stage` in
  `config/default_configs/default_config.yml` and the matching keyword defaults
  of `AtmosSimulation`, `ManualSparseJacobian`, and `AutoSparseJacobian` (in
  185 km coupled AMIP runs at `dt = 240 s` on one A100 GPU, `ARS222` and
  `ARS343` run at `~2.1` and `~1.5` SYPD).
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] Stabilize
  `update_implicit_microphysics_jacobian!` for 1-moment implicit phase changes:
  include the vapor-saturation and isobaric psychrometric latent-heating
  derivative `−Γ · C / q_sat` alongside pool depletion `tend / q` in rain
  evaporation and snow sublimation/deposition (and `−Γ_ice · C_sno / q_sat_ice`
  in snow deposition), floor denominators at `ϵ_numerics(FT)` (`q`) and
  `√floatmin(FT)` (`q_sat`) so cold `Float32` states (`q_sat_ice < eps(Float32)`
  below ~183 K) and trace condensates retain full damping without `Float32`
  overflow, fall back to the unblocked ice relaxation timescale `CMNe.τ_relax`
  when `SGSQuadrature` produces a nonzero ice tendency (`tend_icl ≠ 0`) on a
  cell-mean `INP_limiter`-blocked state, and accumulate the `PrognosticEDMFX`
  off-diagonal coupling `∂Yₜ_ρq / ∂qʲ = ρaʲ (rʲ − r⁰)` into
  `(c.ρq_x, c.sgsʲs.:(1).q_x)` so stiff updraft phase changes do not perturb
  inactive environment condensates.
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] Refresh
  `set_implicit_precomputed_quantities_core!` at the explicit predictor state
  entering `initialize_implicit_stage_problem!` when Picard rounds follow,
  clamp the stage-entering predictor updraft `ρa` to `[0, a_max ρʲ]` before
  snapshotting, diagnose the entrained environment in the Picard tracer sweep
  from the stage-start draft snapshot, evaluate the analytic updraft area
  predictor with a two-pass `solve_sgs_ρa_two_pass!` sweep inside and after the
  Picard loop, and apply `warm_start_grid_mean_tracers!` incrementally to the
  condensates, `ρq_tot`, and `ρe_tot`, so the Newton initial guess differs from
  the stage-entering state only by the updraft increment. In a single-iteration
  Newton solve with an inexact Jacobian, raising the guess above the
  stage-entering state enters `R(U^g)` as a source that the sedimentation
  Jacobian drains through the surface, which the incremental form and unclamped
  grid-mean guess avoid. Floor each condensate species at zero in
  `microphysics_tendencies_1m`, `_mp1m_source_term`, `_beres_latent_heating`,
  `_updraft_cloud_condensate_and_area!`, and the non-equilibrium grid-mean,
  draft, and environment thermodynamics (raising `q_tot` to at least their sum
  in the non-quadrature evaluations), and floor each updraft condensate at zero
  and proportionally rescale them so their sum does not exceed `q_totʲ` after
  the Picard microphysics increment (`rescale_condensates_to_total!`).
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] Accumulate `surface_rain_flux`,
  `surface_snow_flux`, and `col_integrated_precip_energy_tendency` across IMEX
  stages weighted by the tableau `b_imp` coefficients (and apply the matching
  pointwise stage flux plus post-Newton Jacobian increment to prognostic
  `SlabOceanTemperature` surfaces, converting level-1 velocity on the center
  space before slicing), matching the discrete column sedimentation sink under
  direct Newton solves without Krylov or line search
  (`update_jacobian_every = "solve"`, or `"stage"` when
  `max_newton_iters_ode == 1`) with `ManualSparseJacobian` and
  `constrain_state!` leaving column water unchanged at `ρq_tot ≥ 0` (Krylov,
  line search, `update_jacobian_every = "dt"`, `"stage"` with
  `max_newton_iters_ode > 1`, and autodiff disable the `w_jac` accumulator and
  leave a slab ocean on the pointwise stage flux with a one-time warning, and
  explicit-diagonal stage weights on `SSP` / `IMKG` tableaus are redistributed
  approximately in the diagnostic). Clamp negative tracer densities and draft
  areas to zero in the grid-mean, updraft, and environment sedimentation
  residual fluxes, and route cloud ice (`ᶜwᵢ`, `ᶜwᵢʲs`, and P3 `ᶜwnᵢ`) through
  `fill_column_max!` alongside rain and snow in `update_sedimentation_jacobian!`,
  `update_sgs_advection_jacobian!`, `updraft_sedimentation_matrix!`, and
  `record_stage_precipitation_linearization!` so `Chen2022` / P3 cloud-ice
  shafts (`CFL_sed > 1`) do not collapse their super-diagonal over empty or
  negative cells; because the cloud-ice, rain, and snow sedimentation Jacobians
  retain the column-maximum terminal velocity `w_jac` across empty and negative
  cells, the
  linearized flux is upward when `|w_jac| (ρq^g - ρq*) > |w_base| max(0, ρq^g)`
  (from a negative bottom cell with a net implicit sink and `w_jac > 0` or a
  positive bottom cell drained below `(1 - w_base / w_jac) ρq^g` in one stage,
  e.g. subcloud evaporation with `dtγ λ > w_base / (w_jac - w_base)`) or when
  negative `b_imp` stage weights (`ARS343`) outweigh positive stages, in each
  case equaling the discrete column sink.
- ![][badge-💥breaking] Rename the numerics keys `energy_q_tot_upwinding` to
  `energy_humidity_upwinding` and `edmfx_mse_q_tot_upwinding` to
  `edmfx_mse_humidity_upwinding` (YAML keys and `AtmosNumerics` keywords), since
  they govern the transport of energy, total water, and the sedimenting
  condensates and number concentrations (`edmfx_mse_humidity_upwinding` governs
  updraft scalars only; prognostic `ρtke` uses implicit first-order upwinding).
  `edmfx_mse_humidity_upwinding` and `edmfx_tracer_upwinding` accept `none` and
  `first_order` only; the updraft advection Jacobian and the stage predictor use
  first-order upwinding.
- ![][badge-🔥behavioralΔ] Unify the implicit vertical transport of specific
  internal-plus-kinetic energy `e_tot - Φ`, `q_tot`, and the sedimenting
  microphysics tracers, and move prognostic `ρtke` vertical advection to the
  implicit stage with first-order upwinding. The Newton residual evaluates
  `-∂ᵥ(ᶠρ u³ ᶠinterp(e_tot) + u³ ᶠinterp(p))` together with central transport
  of `q_tot` and the sedimenting tracers, using `-I` scalar advection blocks and
  central `ᶠinterp` `(·, u₃)` and `(·, uₕ)` velocity blocks, so the velocity
  Jacobian advances every flux to the solved velocity; prognostic `ρtke`
  evaluates `-∂ᵥ(ᶠρ ᶠupwind1(u³, tke))` directly in the residual, initializing
  its tridiagonal `(ρtke, ρtke)` block with `ᶠupwind1_matrix` (accumulated into
  by eddy diffusion and TKE dissipation when diffusion is implicit, omitting
  velocity blocks so `u³` sign reversals preserve M-matrix positivity) and using
  `ApproximateBlockArrowheadIterativeSolve` whenever `c.ρtke` is active
  (including dry explicit-diffusion runs). After the Newton solve, `T_post_imp!`
  (`correct_implicit_advection_tendency!`) applies to `e_tot - Φ`, `q_tot`, and
  the sedimenting tracers an implicit first-order upwind dissipation at the
  solved velocity, weighted by `1 + 2 C_γ` when the linear solve omits the
  scalar advection derivative (`ManualSparseJacobian`, or `AutoSparseJacobian`
  in dry explicit-diffusion runs, without `use_krylov_method`) and by `1`
  otherwise (avoiding `1 + 2 C_γ` over-damping under Krylov or autodiff scalar
  blocks, at the cost of `O(10⁻²)` undershoots on sharp spikes), followed by the
  Courant-limited (`min(1, 1 / C_γ)`) `energy_humidity_upwinding` antidiffusion
  relative to first-order upwind (`third_order` is linear and unlimited, so it
  is not positive on discontinuities). For `vanleer_limiter`, Zalesak
  flux-corrected transport bounds the antidiffusive flux against the local
  extrema of the dissipated profile `χ*`, preserving the bounds and monotonicity
  of `χ*` per implicit stage at every `C_γ > 0` (keeping the stage positive and
  monotone wherever the low-order stage `χ*` is, such as in nondivergent
  interior flow with uniform or decelerating Courant numbers, while diverging
  flow, face Courant jumps, or spikes next to a closed boundary can introduce
  `O(10⁻²)` extrema in `χ*`).
  Evaluating `u³ ᶠinterp(p)` centrally avoids pairing central `ᶠρ` with an
  upwind `p / ρ = R_m T` across moisture or temperature jumps at continuous `p`
  and gives `ρ (e_tot - Φ)` unit derivative with respect to `ρe_tot` in the
  shared `I - dtγ 𝒟` dissipation solve at fixed `ρ`; once `p / ρ` is split off
  centrally, excluding `Φ` keeps the hydrostatic pair `(p, Φ)` together on the
  central stencil (since `e_tot` without `p / ρ` lacks `+R_m T` to cancel `+g z`
  along an adiabat) and leaves `e_tot - Φ = e_int(T, q_tot, q_liq, q_ice) + K`
  affine in `(1, q_tot, q_liq, q_ice)` at uniform `(T, u)`. Linear
  reconstructions preserve arbitrary affine relations at any stage Courant
  number, and `vanleer_limiter` (with Zalesak limiting, both scale- and
  shift-equivariant) preserves uniform `(T, u)` across single-profile moisture
  or condensate variations and on smooth profiles free of limiter clipping
  (while active first-order upwind dissipation damps `e_int + K` rather than
  `h_tot`), matching the `energy_humidity_upwinding` flux at the solved velocity
  to leading order in `dtγ` for `C_γ ≤ 1` away from Zalesak-clamped faces;
  `energy_humidity_upwinding = first_order` gives positive first-order transport
  with the leading diffusivity of backward-Euler upwind, and `none` skips both
  post-Newton steps on `e_tot - Φ`, `q_tot`, and the condensates, leaving their
  vertical advection forward-Euler central (amplifying oscillatory modes without
  vertical diffusion). Dry and moist configurations share this path, and
  `tracer_upwinding` applies to the explicitly advected passive tracers. Under
  `PrognosticEDMFX`, the updraft water species follow
  `edmfx_mse_humidity_upwinding` and `edmfx_tracer_upwinding` covers the passive
  updraft tracers; a one-time log message reports when the two keys differ. With
  `prescribed_flow`, the fully explicit tendency applies the same corrections
  with `dtγ = 0`.
- ![][badge-🔥behavioralΔ] Evaluate `ᶠlin_vanleer` with `zero(dt)` across all
  `vanleer_limiter` vertical transports (passive tracers, EDMFX SGS mass flux,
  non-orographic gravity-wave heating, and the post-Newton corrections), making
  the spatial MUSCL reconstruction independent of `dt` (avoiding slope sign
  reversal for `C > 1` while narrowing single-step forward-Euler monotonicity on
  explicit paths from `C ≤ 1` to `C ≤ 1 / 2`).
- ![][badge-🔥behavioralΔ] Bound the parallel-decelerating component of
  explicit `OrographicGravityWave` drag with backward-Euler damping
  (`D_⊥ - û d s / (s + dt d)` in the orthogonal `(û, n̂)` basis,
  `d = max(0, -D ⋅ û)`), so in exact arithmetic a forward-Euler evaluation of
  size `dt` cannot reverse the horizontal wind at any wind speed while leaving
  the perpendicular turning component undamped, and guard
  `calc_nonpropagating_forcing!` against `NaN` reference pressures and zero
  weight sums.
- ![][badge-🐛bugfix] Synchronize `check_nans` across MPI ranks with
  `ClimaComms.allreduce` and log per-variable and per-updraft `NaN` counts on
  every rank that detects a `NaN`.
- ![][badge-✨feature/enhancement] Add subsurface volume reflectance `R_sub`
  (default `0`) to the sunlit (`cosθ > 0`) direct and diffuse ocean surface
  albedos `α_s` in `RegressionFunctionAlbedo`, as `α_s + (1 - α_s) R_sub`.
- ![][badge-🔥behavioralΔ] The 1M rain and snow are placed on the precipitation
  shaft of the SGS distribution by default (`sgs_precip_incloud_fraction = 1`,
  `sgs_precip_fraction_floor = 0.1`; previously `0`, uniform, and `0.5`). Spread
  uniformly over the cell, rain evaporates 2.5–4.5× the rate of 3.75 km MPAS
  truth within ne30 cells; the shaft brings it to about 0.9–1.4×.
- ![][badge-✨feature/enhancement] Opt-in `sgs_variance_fidelity_model: updraft`
  (PrognosticEDMFX with non-equilibrium microphysics; default `equilibrium`
  unchanged): sets the variance fidelity from the in-cloud condensate of the
  updrafts, `α σ_S = c_u q_c,up`, bounded to `[α_min, 1/(1 − w_eq)]` and blended
  in by the updrafts' cloud cover and lower area-limiter factor
  (`updraft_variance_fidelity`). New provisional parameters:
  `sgs_fidelity_updraft_coeff` and `sgs_fidelity_updraft_min`.
- ![][badge-🔥behavioralΔ] The non-orographic gravity wave forcing is clamped
  to ±3e-3 m/s² (with `NaN`/`Inf` set to zero) once per `dt_nogw` callback,
  when it is computed, instead of in every tendency evaluation that applies it,
  so the `utendnogw` and `vtendnogw` diagnostics report the clamped forcing.
  The wind tendencies are unchanged.

0.42.18
-------
- ![][badge-🔥behavioralΔ] When `diff_mode == Implicit()`, the EDMFX TKE
  production sources (shear, buoyancy, pressure-drag return-to-isotropy, and
  detrainment shear-mixing in `edmfx_tke_tendency!`) are now applied in the
  implicit stage next to `edmfx_sgs_diffusive_flux_tendency!`, so production
  and dissipation see the same `Y.c.ρtke` within the Newton solve. Previously
  production ran in `remaining_tendency!` while dissipation ran implicitly,
  which let `ρtke` inflate across IMEX sub-stages before the one implicit
  damping fired. The Jacobian is unchanged (`∂Yₜ/∂ρtke` still carries only the
  dissipation sink); `ᶠK_u`, `ᶠK_h`, `ᶠbuoygrad` are still refreshed only in
  `set_explicit_precomputed_quantities!` and stay frozen during Newton, so
  production is effectively `K_u`-frozen within a stage. For `diff_mode ==
  Explicit()` the sources stay in `remaining_tendency!` alongside the explicit
  diffusive-flux tendency and behavior is unchanged.
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] Prescribed temperature
  tendencies are converted to energy tendencies with the isobaric heat capacity
  `cp_m`: large-scale advection and radiative cooling (BOMEX, RICO), the
  TRMM-LBA prescribed heating rate, and the file-driven forcings and
  temperature nudging (`apply_Tq_forcing!`, including ISDAC). The tendencies
  are rates at constant pressure; with the isochoric `cv_m`, a single-column
  run realized about `cv_m / cp_m ≈ 0.72` of the prescribed
  potential-temperature tendency. The realized forcing increases by about 40%,
  which changes the `prognostic_edmfx_rico_column` and
  `prognostic_edmfx_trmm_column` references, and single-column calibrations
  against these cases need refitting. The Held–Suarez thermal relaxation is
  converted with `cp_d`, so potential temperature relaxes at the published
  rates `k_T` (it relaxed at `cv_d / cp_d ≈ 0.71 k_T` with `cv_d`); this
  changes the `held_suarez_equil` reference.
- AtmosphericProfilesLibrary.jl is now the `ClimaAtmos.AtmosphericProfilesLibrary`
  submodule, copied from AtmosphericProfilesLibrary.jl v0.1.10, and ClimaAtmos no
  longer depends on the standalone package. Replace
  `import AtmosphericProfilesLibrary as APL` with
  `import ClimaAtmos.AtmosphericProfilesLibrary as APL`.
- ![][badge-🐛bugfix] `AtmosphericProfilesLibrary.GATE_III_dqtdt` converts the
  GATE III mixing ratio forcing to a specific humidity tendency with
  `dq/dt = (dr/dt) / (1 + r)²`, using the mixing ratio of the initial profile.
  The tendency is up to 3.3% smaller. No ClimaAtmos setup uses this profile.
  `GATE_III_dqtdt` and `GATE_III_dTdt` also return the float type they are
  built with instead of always returning Float64.
- ![][badge-🐛bugfix] `AtmosphericProfilesLibrary.Bomex_dTdt` returns the float type
  it is built with. Float32 BOMEX runs no longer promote the large-scale cooling
  to Float64, which changes their output at the rounding level.
- ![][badge-🔥behavioralΔ] The 1M `rain_terminal_velocity` default flips from
  `Fixed` to `Chen2022` (Chen et al. 2022 rain), matching snow. Rain now
  falls at a state-dependent speed by default; set
  `rain_terminal_velocity: "Fixed"` to recover the previous behavior.
- ![][badge-🔥behavioralΔ] The implicit sedimentation Jacobian for rain and
  snow mass (`ρq_rai`, `ρq_sno`, and the first-updraft `q_rai`, `q_sno`
  under `PrognosticEDMFX`) now uses the running column max of the species'
  terminal velocity in the derivative instead of the pointwise `w(q^n)`.
  The tendency itself still uses pointwise `w`. The super-diagonal stays
  nonzero wherever rain or snow exists anywhere above the current cell, so
  a single Newton iteration can carry rain/snow across multiple cells at
  CFL > 1 and the leading-edge pile-up spikes disappear. Cloud liquid and
  cloud ice keep the pointwise-`w` Jacobian — they fall slowly enough that
  the pointwise stencil is stable.
- ![][badge-🔥behavioralΔ] 1M cloud-ice deposition / sublimation now shares
  the implicit path with cloud-liquid condensation / evaporation. A single
  `implicit_microphysics` toggle controls both: when `true` (default), the
  user's `cloud_liquid_formation` and `cloud_ice_formation` are moved from
  `microphysics_1m_params` (bulk CM BMT) to `microphysics_1m_implicit_params`,
  and a second CM BMT call with that implicit set fills a new
  `ᶜmp_tendency_implicit` cache. The implicit stage applies this cache
  tendency, with CM's state-dependent `τ_vap_to_q_lcl` / `τ_vap_to_q_icl`
  driving the Jacobian diagonals (so the ice diagonal tracks the configured
  ice-formation variant rather than the constant
  `sublimation_deposition_timescale` parameter). The Picard predictor reads
  the same cache, so the manual `τ·(1 − exp(−dtγ/τ))·S` damping is gone.
  The `cloud_liquid_formation: ImplicitCloudLiquidFormation` string is
  removed; `implicit_microphysics: false` reverts to the previous behavior
  (bulk CM BMT covers condensation).
- ![][badge-✨feature/enhancement] ![][badge-🔥behavioralΔ] Reformulate the
  non-equilibrium SGS cloud-fraction closure. The cloud-fraction width
  (`_sgs_augmented_sigma`) is the gradient width floored by `σ_abs` alone.
  Condensate up to the equilibrium amount `q_c_eq` is normalized by it, and
  the non-equilibrium excess `max(0, q_c − q_c_eq)` by `√(σ_aug² + δ_sub²)`
  with the subsaturation deficit `δ_sub = max(0, −μ_S)` of the cloud-available
  water (`_compute_cloud_fraction`), so the cloud fraction is `C¹`-smooth
  across saturation and saturated cloud decks reach overcast. Under
  `PrognosticEDMFX`, the θ→T Jacobian, the displacement curvature, the
  moisture-variance bound and the correlation round-off guard of
  `set_covariance_cache!` are evaluated at the environment state. The
  non-equilibrium updraft cloud fraction (`_updraft_cloud_fraction`) is the
  truncated-Gaussian cover against the updraft vapor subsaturation deficit.
  The conditional-moment node rule (`conditional_rule`) collapses a sliver
  interval between nearly coincident actual and equilibrium cloud edges onto
  the actual edge. In the shortwave cloud-inhomogeneity factor
  (`cloud_optical_depth_factor`), each non-equilibrium updraft has the
  in-cloud relative variance its cover implies. The parameters
  `cloud_fraction_eps_rel`, `cloud_fraction_floor_release_margin`,
  `cloud_fraction_floor_release_abs_margin`,
  `cloud_fraction_floor_release_sharpness` and `cloud_fraction_floor_residual`
  are removed. The provisional parameter `sgs_cloud_species_constant_timescales`
  (default `0`) is added: a positive value makes the 1M scheme use the constant
  `condensation_evaporation_timescale` and `sublimation_deposition_timescale`
  in the variance-fidelity Damköhler factor and the cloud-species flux blend.
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] Pass in-cloud liquid specific
  humidity `q_liq / cf` [kg/kg] to `ml_N_cloud_liquid_droplets` in
  `update_cloud_properties!`, bound the diagnosed droplet number concentration
  in `[N₀ / 3, 3 N₀]` with a hyperbolic-tangent log-saturation law, and
  zero-initialize `prescribed_aerosols_field` at cache construction. Aerosol
  species with no prescribed bins enter the closure at their reference
  concentration and leave the droplet number unchanged. Calibration
  coefficients `α` fitted to the linear closure need refitting; with the
  default `α = 0`, the droplet number and the radiative fluxes are unchanged.
  The liquid, ice, and snow effective radii, and the `reffclw` and `reffcli`
  diagnostics, are zero where the cloud fraction is zero.
- ![][badge-🔥behavioralΔ] ![][badge-✨feature/enhancement] Stretched vertical
  grids (`z_stretch: true`) use the two-scale
  `ClimaCore.Meshes.BoundaryLayerHyperbolicTangentStretching`, which refines the
  boundary layer with scale height `z_pbl` (new key, default 2200 m) while
  matching the layer thickness `dz_bottom` at the surface and `dz_top` (new key,
  default 3000 m) at the model top. The rule admits `z_elem` within a range set
  by these thicknesses and `z_max`, and building the grid raises an error that
  names the range otherwise. `numerics_sphere_he6ze31.yml`, the 200-level
  ERA5-driven column, and the RCEMIP box CRM set a `dz_top` inside the range
  the rule admits for them, and `numerics_sphere_he6ze10.yml` (6500 m) and the
  shallow LARC, ARM, and Schar-mountain cases set a `dz_top` near the top
  spacing they have under the single-scale rule. The CI jobs for the
  conservation, hydrostatic-balance, and MPI configurations pair them with
  `numerics_sphere_he6ze10.yml`, and the prognostic EDMF aquaplanet, Beres
  verification, gray radiative-equilibrium column, and performance benchmark
  configurations take the vertical grid of the common numerics configuration
  they are paired with in CI. The grid constructors `SphereGrid`,
  `ColumnGrid`, `BoxGrid`, and `PlaneGrid` default to `z_stretch = false`.
  Requires ClimaCore 1.0.8. The 63-level common configurations moved to 79
  levels with `dz_bottom: 28.0` and are renamed: `numerics_column_ze63.yml` to
  `numerics_column_ze79.yml`, `numerics_sphere_he16ze63.yml` to
  `numerics_sphere_he16ze79.yml`, and `numerics_sphere_he30ze63.yml` to
  `numerics_sphere_he30ze79.yml`. The prognostic EDMF column cases keep their
  `z_max` and use stretched grids (`dz_bottom: 28.0` and a `dz_top` and
  `z_elem` per case) whose spacing follows `numerics_column_ze79.yml` to within
  about 15%.
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] ERA5 forcing files take the
  sign of the horizontal advective tendencies from the coordinate order of the
  raw input. Raw CDS ERA5 latitude descends, so the meridional advection of
  temperature and humidity in previously generated `ReanalysisTimeVarying` and
  `ReanalysisMonthlyAveragedDiurnal` forcing files had the wrong sign; regenerate
  them.
- ![][badge-✨feature/enhancement] A column configuration can run several
  independent columns in one simulation: set `n_columns` with `config:
  "column"`, or use `MultiColumnGrid(FT; n_columns)`. NetCDF output gains a
  `column` dimension.
- ![][badge-✨feature/enhancement] `ForcingFromFile` and
  `ExternalDrivenTVForcing` take a vector of column data sources, one per column
  of a multi-column grid: each column is initialized and forced from its own
  source. In the configuration, one value per column can be given for
  `external_forcing_file` (with `initial_condition: "ForcingFromFile"` or
  `"GCM"`), `cfsite_number` (GCM), and `site_latitude` and `site_longitude`
  (ERA5).
- ![][badge-💥breaking] The `ColumnDatasets.extrapolation_bc` hook of column file
  formats returns a ClimaUtilities boundary method (`TimeVaryingInputs.Flat()`,
  `Linear()`, or `Throw()`) for above and below the file's levels, instead of a
  tuple of Interpolations.jl boundary conditions.

0.42.17
-------
- ![][badge-💥breaking] Update to ClimaDiagnostics v0.4. NetCDF diagnostics no
  longer have `date` and `date_bnds`, and `time` is in seconds since
  `start_date`. Time-reduced diagnostics no longer include the initial state,
  and the times saved for the `DictWriter` and `HDF5Writer` are saved at the
  start of the output window.
- ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] Default diagnostics pick their
  cadence from `t_end` rather than `t_end - dt`, so a run ending exactly on a
  threshold (1 hour, 1 day, 30 days, 90 days) gets that threshold's cadence
  instead of the next finer one. Because the output period also sets the compute
  schedule, `longrun_{dry,moist}_baroclinic_wave_he60` (`t_end: "30days"`,
  `dt: "30secs"`) were computing every default diagnostic every step for daily
  output; they now write ten-daily output sampled six-hourly. Runs of exactly one
  day (e.g. `held_suarez_equil`, `prognostic_edmfx_rico_column`,
  `prognostic_edmfx_dycoms_rf02_column`) now write one daily average instead of
  hourly ones, and runs of exactly one hour write one hourly average instead of
  none. Because `t_end` is relative to `start_date`, the cadence is also stable
  across a restart.

- ![][badge-✨feature/enhancement] add 1M microphysics options
  `rain_autoconversion: KK2000` and `cloud_liquid_rain_accretion: KK2000`.
- ![][badge-✨feature/enhancement] 1M cloud-liquid condensation / evaporation can now
  run through an SGS-integrated implicit source. Selected by
  `cloud_liquid_formation: ImplicitCloudLiquidFormation`, which routes CM's
  instantaneous `conv_q_vap_to_q_lcl` rate through
  `_add_implicit_lcl_condensation_*` with a `−dtγ / (τ_cond · Γₗ)` Jacobian
  diagonal and a forward-Euler updraft predictor.
  `cloud_liquid_formation: CloudLiquidFormation` (default) keeps the
  explicit bulk-averaged tendency; `~` disables condensation.

0.42.16
-------
- ![][badge-🔥behavioralΔ] Snow falls at the Chen et al. (2022) speed by default
  (`snow_terminal_velocity: Chen2022`); `toml/prognostic_edmfx_1M.toml` sets
  `snow_apparent_density` to 200 kg/m³. 1M configs that do not load that TOML use
  the ClimaParams value.
- Update to CloudMicrophysics 0.47.
- ![][badge-🐛bugfix] `get_state_restart` closes its `HDF5Reader` after reading. The
  reader was left to a GC finalizer; under MPI, closing the file is collective, so a
  finalizer that ran on one rank only could deadlock the next MPI exchange (seen on
  4–8 GPUs while `build_cache` set up the DSS buffers).
- ![][badge-🔥behavioralΔ] With `QuadratureCloud` and interactive clouds, the
  in-cloud liquid and ice water paths seen by the RRTMGP shortwave solve are
  scaled by the effective-thickness factor `χ` of the in-cloud condensate
  (`set_sw_cloud_optical_depth_factor!`); the longwave solve keeps the mean
  in-cloud paths, since the factor understates the emissivity of thin clouds
  (`RRTMGPInterface.solve_fluxes!` runs the two bands separately on the same
  McICA sample). The environment cloud is the
  truncated-Gaussian tail of the cloud-fraction closure, Gamma-matched, and
  under `PrognosticEDMFX` the cloudy updrafts enter as separate components of
  the mixture; `χ` is the larger of the mixture's geometric-mean ratio
  `exp(E[ln q]) / E[q]` and the Gamma factor of its mean and variance. An
  unresolved inhomogeneity of relative variance
  `cloud_condensate_relative_variance_floor` (new provisional parameter,
  default 0.25) multiplies every component, so overcast layers keep `χ ≈ 0.84`.
  Prescribed and idealized clouds, `GridScaleCloud`, and `MLCloud` are
  unscaled, and the new config key `cloud_inhomogeneity_in_sw_radiation: false`
  (field `sw_cloud_inhomogeneity` of the all-sky radiation modes) turns the
  scaling off for comparison runs.
- ![][badge-🔥behavioralΔ] 0M precipitation removal from a `PrognosticEDMFX`
  updraft increments `mse` by `dq_tot_dt (e_tot_hlpr - mse)`, the
  mass-consistent weight for removing condensate that carries its enthalpy
  plus `Φ`. The updraft loses the static energy that the grid mean loses, and
  `Tʲ` is unchanged when the condensate leaves at `Tʲ`. The weight
  `e_tot_hlpr - e_int_dry(Tʲ)` cooled the updraft by about
  `(Φ + R_d T + q_v L_v)/c_p` per unit mass removed (0.004–0.014 K per
  1e-4 kg/kg between 1.5 and 9 km), and the environment residual warmed by the
  same energy. With implicit microphysics (the default), the analytic ρa solve
  removes this mass from `ρaʲ`, not from the environment.
- ![][badge-🔥behavioralΔ] Updraft sedimentation of `q_lcl`, `q_icl`, `q_rai`,
  and `q_sno` is a mass source of the updraft `ρaʲ` in the analytic
  implicit-stage solve (`solve_sgs_ρa_implicit_stage_analytic!`), as it is of
  the grid-mean `ρ`. It is applied as the rate `Σ_μ Δq_μ / dtγ`
  (`updraft_sedimentation_rate!`), with `Δq_μ` the change of the updraft
  condensate in one linearized backward-Euler sedimentation step, so that at
  any Courant number the stage source matches the dilution by the condensate
  that the Newton solve sediments. Each intensive updraft scalar receives its
  own sedimentation source minus the dilution by the sedimented mass
  (`edmfx_sgs_vertical_advection_tendency!`), and `mse` receives the flux-form
  static energy tendency `(S_{h,μ}ʲ - mseʲ S_μʲ) / ρ̂ʲ`, where `S_{h,μ}ʲ` is the
  `updraft_sedimentation!` convergence of `q_μʲ (h_μ(Tʲ) + Φ)` with laterally
  entrained environment condensate carrying `h_μ(T⁰) + Φ`. The Jacobian
  (`update_sgs_advection_jacobian!`) includes the `(mse, q_μ)` and
  `(q_tot, q_μ)` couplings, with `h_μ(Tʲ) + Φ` at the donor cell,
  `h_μ(T⁰) + Φ` on the lateral diagonal (zero where the residual environment
  flux is clamped), and `-mseʲ` at the receiver cell. It also includes the
  dependence of `h_μ(Tʲ)` on `mse` (`∂Tʲ/∂mse = 1/cp_m`) and on every
  condensate at fixed `mse` and `q_tot` (`∂Tʲ/∂q_ν = L_ν(Tʲ)/cp_m`). The
  residual environment sedimentation flux `ᶜρ⁰w⁰χ⁰` and 2M number flux
  `ᶜρ⁰w⁰n⁰` are clamped to non-negative values in the lateral entrainment
  branch, and `initialize_implicit_stage_problem!` refreshes terminal
  velocities after the Picard updraft predictor before solving for `ρaʲ`.
  Sedimentation that changed `q_tot` at fixed `mse` and fixed `ρaʲ` acted as a
  spurious updraft heat source (for ice, the latent heat of fusion), which the
  environment residual absorbed with the opposite sign.
- ![][badge-🐛bugfix] Under `PrognosticEDMFX`, the 2-moment environment
  terminal velocity calls (`set_precipitation_velocities!`) convert the
  specific number concentrations `ᶜn_lcl⁰` and `ᶜn_rai⁰` (`[1/kg]`) to
  volumetric number concentrations (`[1/m³]`) by multiplying by `ᶜρ⁰`, matching
  the updraft calls and `CloudMicrophysics.Microphysics2M`. In addition,
  `update_implicit_microphysics_cache!` refreshes terminal velocities for 2M
  and 2M+P3 as well as 1M, and the `PrognosticEDMFX` column-integrated
  precipitation energy flux `ᶜwₕhₜ` includes the hydrometeor kinetic energy
  `Kin` (and uses the residual environment sedimentation flux in 2M), matching
  `water_advection.jl` and the non-EDMF path.
- ![][badge-🔥behavioralΔ] `radiation_tendency!` for `RadiationDYCOMS` selects the
  inversion height `z_i` as the highest level with `q_tot ≥ 0.008` kg/kg (falling
  back to the level closest to `0.008` kg/kg when the entire column is drier),
  and applies `-ᶜdivᵥ(ᶠradiation_flux) / ᶜρʲ` to each updraft's `mse` under
  `PrognosticEDMFX`, matching `AbstractRRTMGPMode`.
- ![][badge-🐛bugfix] The lateral term of the updraft sedimentation
  (`updraft_sedimentation!`) has the sign of its docstring and Jacobian: where
  the updraft widens downward (`∂a/∂z < 0`), sedimentation flux from the
  environment enters the updraft through the tilted boundary,
  `∂_z(a ρ w χ) − ∂a/∂z ρ⁰w⁰χ⁰`. The opposite sign, active since the lateral
  coefficient defaulted to 1, removed `|∂a/∂z| ρ⁰w⁰χ⁰` of rain, snow and cloud
  condensate from the updraft (and added it to the environment) wherever the
  updraft narrows with height. The corresponding Jacobian diagonal carries the
  area fraction of the exact derivative, `∂a/∂z a ρʲwʲ / (1 - a)`.
- ![][badge-🔥behavioralΔ] With the 1M microphysics and prognostic TKE, the
  turbulent flux of cloud liquid and ice blends down-gradient self-diffusion
  with the flux implied by the conserved-variable fluxes of total water and
  liquid–ice static energy, weighted by `λ = τ_e / (τ_e + τ_μ)` with the eddy
  turnover time `τ_e = l_mix / (c_d √tke)` and the relaxation time `τ_μ` of
  the 1M condensation or deposition process at the cell state
  (`add_cloud_species_diffusionᵥ!`). The equilibrium part uses the cloudy
  fraction `Φ(λ_eq/σ_S)` of the condensate the 1M microphysics relaxes toward
  (`ᶜsgs_moments`) and vanishes in clear air. The Damköhler factor of the SGS
  variance fidelity uses the same per-cell relaxation times of the 1M
  processes (`set_sgs_microphysics_timescale!`).
  The energy flux is unchanged, so a layer well mixed in `(s_l, q_t)` remains a
  fixed point, and its condensate flux now vanishes too. Under PrognosticEDMFX
  the environment cloud species take the blended flux; draft cloud species
  diffuse down their own gradients.
- ![][badge-🔥behavioralΔ] The implicit-stage Picard updraft tracer predictor
  (`solve_sgs_updraft_tracers_implicit_stage_analytic!`) includes lateral and
  turbulent entrainment `(ε + ε_turb) (χ⁰ − χʲ)` and the first-cell surface
  mass-flux source `F_sfc (χ_sfc − χʲ[1]) / max(ρa[1], ρʲ[1] a_min)` alongside
  upwind advection and 1M microphysics, and evaluates the draft
  thermodynamics and `ᶜmp_tendencyʲs` at the transported state before adding
  `dtγ` times the source to the condensate and precipitation tracers, so
  that the updraft buoyancy and microphysics tendencies passed to the final
  analytic `u₃` and `ρa` solves reflect entrainment dilution, surface
  injection, and condensation over the stage. The predictor's cell-1
  advection factor is zero, so the covariant `u₃` that
  `set_velocity_at_surface!` leaves at the surface over sloped terrain does
  not advect the first cell.
- ![][badge-🔥behavioralΔ] The equilibrium SGS condensate that the 1M
  condensate relaxes toward (`λ_eq`), the 0M SGS saturation adjustment, and the
  variance fidelity evaluate `E[max(0, S)]` under the Gaussian displacement
  truncated at `c` standard deviations and stretched to keep the variance of the
  covariance closure (`truncated_displacement_condensate`,
  `equilibrium_condensate`), with the new provisional parameter
  `sgs_displacement_truncation` (`c`, default 3, at least 1; `Inf` restores the
  Gaussian).
  The untruncated tail condensed traces of cloud at the capping inversion of
  dry convective boundary layers (Soares: LWP up to 1e-3 g m⁻², cloud fraction
  up to 1e-5), where the one-cell inversion makes `σ_q` up to three times the
  LES value and `μ_S ≈ −3.6 σ_S`; the truncation removes them and changes the
  equilibrium condensate of the moist SCM cases by 2 % or less, with LWP and
  RWP changes within the spread of a time-step perturbation. The
  curvature-aware condensate (`sgs_variance_curvature`) is unchanged.
- ![][badge-🔥behavioralΔ] The EDMF TKE shear production matches the resolved
  kinetic energy removed by the SGS stresses. The vertical production uses the
  vertical shear of the horizontal wind, `|∂_z uₕ|²/2`
  (`vertical_shear_norm_sqr`), without the `(∂_z w)²` term, since the vertical
  flux acts on the horizontal wind only; the same norm enters `Ri`, `Pr_t`, and
  the TKE-balance mixing length, and the Lilly stability factor of the
  grid-mean Smagorinsky-Lilly length without EDMF. The production is formed
  at the faces from `ᶠK_u` and the face strain rate of the momentum flux and
  interpolated to the centers, like the buoyancy production, so its column
  sum equals the kinetic energy the flux removes. With
  `edmfx_sgs_horizontal_diffusive_flux`, the horizontal production is
  `2 K_u,h S : Sₕ`, which adds the cross terms `K_u,h ∂ₓw ∂_z u` of the
  horizontal stress on `w`.
- ![][badge-🔥behavioralΔ] The 1M microphysics is integrated over the Gaussian
  SGS distribution (`sgs_distribution: "gaussian"`) by a conditional-moment
  node rule (`conditional_rule`) instead of the 3×3 Gauss–Hermite nodes. The
  nodes sit between the cloud, equilibrium-cloud and precipitation-shaft edges
  of the saturation excess, so the condensate means and the shaft fraction are
  integrated exactly for any cloud fraction; nodes whose temperature spread
  straddles the freezing point are split there.
- ![][badge-💥breaking] The lognormal SGS distribution, `LogNormalSGS` with
  `sgs_distribution: "lognormal"`, is removed.
- ![][badge-🔥behavioralΔ] All second-order turbulent diffusion closures
  (`vertical_diffusion_boundary_layer_tendency!`,
  `edmfx_sgs_diffusive_flux_tendency!`,
  `edmfx_sgs_horizontal_diffusive_flux_tendency!`,
  `horizontal_smagorinsky_lilly_tendency!`,
  `vertical_smagorinsky_lilly_tendency!`, `horizontal_amd_tendency!`,
  `vertical_amd_tendency!`, `horizontal_constant_diffusion_tendency!`, and
  `viscous_sponge_tendency!`)
  evaluate the enthalpy flux
  `F_h = -ρ K [c_p ∇T + ∇Φ + (h_v + Φ) ∇q_t + (h_l - h_v) ∇q_l + (h_i - h_v) ∇q_i]`
  (`add_sensible_heat_diffusionᵥ!`, `add_water_enthalpy_diffusionᵥ!`, and
  their horizontal counterparts): the water terms of Yatunin et al. (2026,
  Eqs. 30 and 33) with the sensible heat carried at the heat capacity `c_p` of
  the diffusing mixture (`ᶜcp_diffusing!`) in place of the dry-static-energy
  gradient `∇s_d = c_pd ∇T + ∇Φ`. The flux then equals the gradient of the
  moist static energy of the diffusing mixture plus the enthalpy of the moist
  mass that the water flux adds, so a moist adiabat, saturated or unsaturated,
  is a fixed point of diffusion; the neutral unsaturated lapse rate is
  `g / c_p`. Fourth-order hyperdiffusion uses the same split, with the cached
  Laplacians `ᶜ∇²T` and `ᶜ∇²Φ` (of the perturbations from the hydrostatic
  reference) replacing `ᶜ∇²s_d`. The grid-mean closures and the viscous sponge
  assemble their scalar diffusion through the shared
  `add_scalar_diffusion{ᵥ,ₕ}!`; the sponge's own energy, water, and tracer
  kernels (`viscous_sponge_tendency_ρe_tot_*`, `viscous_sponge_tendency_tracer`)
  are removed. The closures also
  diffuse each prognostic suspended cloud species (`ρq_lcl`, `ρq_icl`,
  `ρn_lcl`, `ρn_ice`, and the P3 `ρq_rim` and `ρb_rim`) down its own specific
  gradient with the same `ρ K` (`add_moisture_diffusionᵥ!`,
  `add_moisture_diffusionₕ!`, with self-diagonals in
  `update_diffusion_jacobian!`). The boundary-layer, PROPHET, and sponge
  closures diffuse `q_t = q_tot - q_rai - q_sno`, and rain and snow do not
  diffuse there; the LES closures (Smagorinsky–Lilly, AMD, and constant
  horizontal diffusion) diffuse `q_t = q_tot` and also diffuse rain, snow, and
  rain number down their own gradients, with rain and snow entering the
  enthalpy flux as liquid and ice. The `2MP3` microphysics model takes the same
  non-equilibrium path as `1M` and `2M` in all diffusion and hyperdiffusion
  tendencies (rain and snow excluded from the diffusing water).
- ![][badge-🔥behavioralΔ] Under `PrognosticEDMFX`, the grid-mean diffusive flux
  is assembled as the sum of the environment and draft diffusive fluxes
  (`w⁰ = ρa⁰ K_h`, and `wʲ = f_j K_h / interp(1 / max(ρaʲ, ε))` in the
  vertical, with `f_j = edmfx_updraft_kh_diffusion_factor`). With the default
  `edmfx_vertical_diffusion: false`, the grid mean therefore receives only the
  environment flux `-∇·(ρa⁰ K_h ∇χ⁰)`: weaker than the grid-mean flux
  `-∇·(ρ K_h ∇χ̄)` by the draft area fraction, and without the draft-interior
  and cross-area (`∇aʲ`) transport. This changes every PrognosticEDMFX
  configuration, and its calibrated parameters may need retuning. When
  `edmfx_vertical_diffusion` or `edmfx_horizontal_diffusion` is enabled, each
  draft scalar (`mse`, `q_tot`, suspended cloud species, and passive tracers)
  diffuses down its own gradient (`update_sgs_diffusion_jacobian!`), and the
  grid mean receives the same flux divergence; the horizontal draft weight
  `ρ f_j K_h_h âʲ` uses an element-wise power mean `âʲ` of the draft area
  (`ᶜupdraft_horizontal_diffusion_weight!`), which bounds the draft relaxation
  rate. Grid-scale species that the drafts do not carry, such as the P3 ice
  number and rime, diffuse down their grid-mean gradients. Updraft `mseʲ`
  hyperdiffusion weights the diffusing water flux by `h_effʲ - h_d(Tʲ)`
  (`ᶜh_eff_minus_h_d!`), preserving Kirchhoff reference-temperature shift
  invariance for intensive `mseʲ`. Because the grid-mean sensible-heat term
  uses the same heat capacity as the gradient of the draft moist static energy,
  the energy the diagnosed environment absorbs from draft diffusion is exactly
  the enthalpy of the dry air that the diffusing water displaces.
- ![][badge-💥breaking] `sgs_variance_vertical_scale_factor` and the provisional
  `sgs_variance_isentropic_depth` are removed; with `strict_params: true` (the
  default) a run TOML that still sets either now stops with an unused-parameter
  error. Remove them from run TOMLs.
- ![][badge-🔥behavioralΔ] Snow falls at its fixed terminal velocity by default
  (`snow_terminal_velocity: Fixed`); `Chen2022` remains available.
- ![][badge-✨feature/enhancement] CloudMicrophysics 0.46 is supported (compat `0.45, 0.46`).
- ![][badge-✨feature/enhancement] The equilibrium SGS condensate
  `E[max(0, S)]` can be evaluated under the vertical displacement acting on
  the curved profile of the saturation excess,
  `S = μ_S + lin x + ½ curv (x² − 1) + h` with `x` standard normal,
  `lin = ℓ_v ∂_z S̃`, `curv = ℓ_v² ∂_z² S̃` from the two bounding face gradients
  of `q_tot` and `θ_li` (`∂_z S̃ = ∂_z q_tot − r_{v,θ} γ ∂T/∂θ_li ∂_z θ_li`), and `h` the horizontal displacement part, with the
  variance of `S` matched to the `σ_S²` of the covariance closure
  (`displacement_curvature_coefficients`, `displacement_condensate`). For
  negative curvature, as at the cloud-base maximum of the mean saturation
  excess, the moist tail is bounded by the maximum the displaced profile
  reaches. Opt-in with `sgs_variance_curvature: true` (default `false`); it
  enters the 0M equilibrium condensate, the 1M relaxation target `λ_eq` and
  the equilibrium-ratio factor of the variance fidelity, and the cloud
  fraction keeps its truncated-Gaussian closure.
- ![][badge-🔥behavioralΔ] The SGS covariance of `(θ_li, q_tot)` is that of
  Gaussian subgrid displacements of the two scalars acting on the resolved
  gradients, `Σ_ψφ = ℓ_h² ∇_h ψ·∇_h φ + ℓ_v² ∂_z ψ ∂_z φ`
  (`displacement_covariance`), with per-variable scales `ℓ_{h,ψ}`, `ℓ_{v,ψ}`,
  horizontal cross-correlation `r_{h,θq}` and perfectly correlated vertical
  displacements. `ℓ_h² = c_g (c_Δx Δx_h)²`; `ℓ_v² = 2 c_σ l_d²`
  with `l_d = min(max(l_disp, l_b), z - z_s)` taking the larger of
  the buoyancy-bounded mixing length
  `l_disp = l_mix / √(1 + 2 c_σ max(N_disp², 0) l_mix² / (c_b κ_iso))` and the floor
  displacement
  `l_b = √(c_b κ_min) min(τ_N, l_disp/√(c_b κ_iso / (2 c_σ)), τ_0)` with `τ_N = 1/N_disp` for
  `N_disp² > 0` and `∞` otherwise (continuous at `N_disp² = 0`),
  `N_disp² = max(N_dry⁻², N_dry⁺²)`,
  `κ_min = w_min² / (2 c_σ c_b)`
  (`materialized_displacement_length!`): in stably stratified air
  the displacement of the unresolved vertical motions lasts until buoyancy, the
  turbulence (its Lagrangian time scale `l_disp / √(c_b κ_iso / (2 c_σ))`) or the
  quiescent limit `τ_0` decorrelates it, so without TKE it is `w_min / N_disp`;
  capped by the cell depth and the wall distance. The velocity
  scale grows with the horizontal grid scale,
  `w_min = w_ref (Δx_h / Δx_ref)^p`, as the spectral slope of the displaced
  fields requires. Defaults calibrated against the within-cell moments
  (`var q_tot`, `var θ_li`, their covariance) of 3.75 km global MPAS (DYAMOND)
  aggregated onto the model's cubed-sphere nodes, with the closure inputs from
  the model's own operators on the MPAS native levels (one set for ne16–ne60
  and the 130- and 63-level grids; `c_Δx` is specific to the model's gradient
  operator): `sgs_variance_horizontal_scale_factor` (`c_Δx`, `1.24`; this
  code default supersedes the ClimaParams value of `1`, and a run TOML that
  sets the parameter still wins),
  `sgs_variance_vertical_velocity_floor` (`w_ref`, `1.08` m/s),
  `sgs_variance_floor_reference_resolution` (`120` km),
  `sgs_variance_floor_resolution_exponent` (`p`, `2/3`),
  `sgs_variance_floor_time_scale` (`τ_0`, `300` s; bounded only from below),
  `sgs_variance_theta_horizontal_scale_ratio` (`0.88`),
  `sgs_variance_theta_vertical_scale_ratio` (`0.38`) and
  `sgs_variance_horizontal_cross_correlation` (`0.74`);
  the floor enters the variance only.
  This replaces the turbulent block and the geometric block (the along-surface
  (isentropic) part with its `q_sat`-variance bound, and the vertical
  uniform-box part). `tq_correlation_model` defaults to `diagnosed`, the covariance
  of the same displacements; `constant` keeps the prescribed value. The
  variance-fidelity Damköhler rate uses the same buoyancy-bounded mixing
  length `l_disp` as the displacement length. Equilibrium SGS saturation
  adjustment (`compute_sgs_saturation_adjustment`) and 1-moment non-equilibrium
  condensation (`Microphysics1MEvaluator`) evaluate equilibrium condensate via
  the analytic truncated-Gaussian expectation `truncated_gaussian_condensate`
  (mapped onto the quadrature nodes via `λ_eq` in `_compute_sgs_moments`),
  eliminating the discrete 3-point Gauss–Hermite support cutoff at
  `μ_S < −√3 σ_S`. The diagnosed T–q correlation (`sgs_correlation_Tq`) falls
  back to `Tq_correlation_coefficient` only where a variance vanishes relative
  to its grid mean (`q′q′ ≤ (ε q_tot)²` or `T′T′ ≤ (ε T)²`, `ε = eps(FT)`)
  instead of where `T′T′ q′q′ ≤ eps(FT)²`; the absolute floor replaced the
  diagnosed (negative) correlation by `+0.6` in the dry upper troposphere.

- ![][badge-🔥behavioralΔ] Added a Picard sub-iteration for the EDMFX
  implicit stage, enabled by default (`edmfx_updraft_picard_rounds: 2`;
  set to `0` for the previous single-pass behavior). Each round cycles
  `u₃` ↔ draft scalars ↔ buoyancy/microphysics at the same stage-initial
  state, tightening the within-stage coupling so the final analytic
  `u₃`/`ρa` solves run with Picard-converged inputs.
- ![][badge-🔥behavioralΔ] Bump the TRMM reproducibility-test `dt` from
  `120 s` to `180 s`. The short-`dt` TRMM variant moved to the new
  `prognostic_edmfx_trmm_column_short_dt` configuration.

0.42.15
-------

- ![][badge-🔥behavioralΔ] The along-surface part of the resolved-gradient SGS
  variance is bounded by the variance of `q_sat` along the displacement,
  `(∂_z q_sat|_ad)² ẑᵀD_cẑ`, with `∂_z q_sat|_ad` the dry-adiabatic rate
  (`adiabatic_q_sat_gradient`) and `ẑᵀD_cẑ` the vertical variance of the
  along-surface displacement.
- ![][badge-✨feature/enhancement] Precipitation-fraction placement of rain and
  snow over the SGS quadrature: a fraction `sgs_precip_incloud_fraction` of
  the cell-mean rain and snow is confined to the precipitation shaft, the moistest `a_p` of the PDF,
  where `a_p` is the overlap precipitation fraction diagnosed from the cloud cover
  above by a maximum-random overlap sweep.
- ![][badge-🔥behavioralΔ] The part of the geometric SGS variance block that
  needs a vertical displacement (the along-surface variance beyond its
  along-contour part, plus the across-surface uniform-box terms) and the
  turbulent block's vertical-displacement variance are combined as the larger
  of the two instead of their sum.
- ![][badge-🔥behavioralΔ] Cloud fraction: restore the per-subdomain closure
  for `PrognosticEDMFX`. The `QuadratureCloud` cover is again evaluated with
  the environment condensate (`_get_condensate_means`, consistent with the
  env-mean `(T⁰, ρ⁰, q⁰)` used throughout the SGS pipeline), weighted by the
  environment area fraction, and binary updraft contributions are added
  (`_apply_edmf_cloud_weighting!`).
- ![][badge-🔥behavioralΔ] One config key per species selects the sedimentation velocity of the
  1M microphysics tracers. `DiagnosticTerminalVelocity` is replaced by the closure-named modes
  `StokesTerminalVelocity`, `Blk1MTerminalVelocity` and `Chen2022TerminalVelocity`.
- ![][badge-💥breaking] The `fixed_terminal_velocity_{liquid,ice,rain,snow}`
  boolean config keys are removed. Use `cloud_liquid_terminal_velocity`
  (`Fixed`, `Stokes`), `cloud_ice_terminal_velocity` (`Fixed`, `Chen2022`),
  `rain_terminal_velocity` and `snow_terminal_velocity` (`Fixed`, `Blk1M`,
  `Chen2022`). `ClimaAtmos.DiagnosticTerminalVelocity` is removed.
- ![][badge-✨feature/enhancement] Adding Chen et al. (2022) fall speeds for rain and snow
- ![][badge-🔥behavioralΔ] Snow falls at the Chen et al. (2022) speed by default
  `toml/prognostic_edmfx_1M.toml` sets `snow_apparent_density` to 300 kg/m³.
   Rain falls at fixed terminal velocity.
- ![][badge-🔥behavioralΔ] The along-surface depth of the geometric SGS
  variance block is bounded by the height above the surface,
  `ℓ_a = min(H, z − z_sfc)`: in a neutral layer the along-surface
  displacement is the vertical eddy displacement, which cannot reach below
  the ground.
- ![][badge-🔥behavioralΔ] Make the SGS variance fidelity `α` a cached
  per-cell field `α = α_Da · α_eq`, refreshed inside `set_covariance_cache!`:
  Damköhler factor `α_Da = 1 / (1 + A · τ_mp · c_d · √TKE / max(l_mix, 1 m))`
  (quiescent → 1, well-mixed → 0) and equilibrium-ratio modulator
  `α_eq = r / (w + (1−w) r)` with `r = (q_c + q_min)/(q_c^eq + q_min)` and
  new provisional parameter `sgs_fidelity_equilibrium_weight` (default 0.5).
  CF uses `σ_aug = sqrt((α σ_S)² + σ_S_floor²)` — α scales only the
  equilibrium part. Microphysics timescales reuse the ClimaParams
  `condensation_evaporation_timescale` / `sublimation_deposition_timescale`.
- ![][badge-🔥behavioralΔ] The resolved-gradient (geometric) SGS variance block
  is the variance from a Gaussian subgrid parcel displacement with covariance
  `c_g diag(ℓ_h², ℓ_h², ℓ_v²)`, `ℓ_h = c_Δx Δx_h`, `ℓ_v = H`, split into
  the part along the local `θ_li` surface (q′q′ only, the conditional variance
  `gᵀDg − (gᵀDn)²/(nᵀDn)` with `g = ∇q_tot`, `n = ∇θ_li`) and the part across
  it (the vertical uniform-box terms, with the q gradient taken across the
  surface).
- ![][badge-🔥behavioralΔ] Update to CloudMicrophysics v0.45 and use joint
  relaxation of the vapor-driven phase changes. The new `vapor_relaxation`
  config key selects `Joint` (default) or `PerProcess`.
- ![][badge-💥breaking] CloudMicrophysics compat is v0.45 only; v0.43 and
  v0.44 are no longer supported.
- ![][badge-🔥behavioralΔ] The horizontal resolved-gradient (geometric) SGS variance
  term is now the isentropic form: `q′q′` carries `|∇_h q_tot − r ∇_h θ_li|²`, the
  gradient of `q_tot` along the `θ_li` surface with `r = (∂q_tot/∂z)/(∂θ_li/∂z)`, the
  stratification floored at the provisional `sgs_variance_isentropic_min_dtheta_dz`,
  there is no horizontal `θ′θ′` (or `θ′q′`) term, and the displacement along the surface
  is bounded by the cell, `ℓ² = Δx² / (1 + (s Δx / Δz)²)` with the surface slope
  `s = |∇_h θ_li| / ∂_z θ_li`. The `q′q′` and `θ′q′` terms of the vertical uniform-box block are
  scaled by the same factor, the share of the cell's vertical excursion not already
  sampled along the surface.

0.42.14
-------
- ![][badge-🔥behavioralΔ] Add a resolved vertical-gradient block
  `c_g (c_Δz Δz)² (∂_z ψ)²` to `σ_T²`, `σ_q²` (uniform-box exact with the
  defaults `c_g = 1/12`, `c_Δz = 1`; independent of `l_mix`), so the
  microphysics quadrature sees non-zero variability where the turbulent
  closure collapses. Set `sgs_variance_vertical_scale_factor = 0` to disable.
- ![][badge-✨feature/enhancement] New `tq_correlation_model`. `constant`
  (default) keeps the prescribed `Tq_correlation_coefficient`. `diagnosed`
  builds `T′q′ = ρ_turb σ_T,turb σ_q,turb + c_g (c_Δx Δx_h)² ∇_h θ · ∇_h q
  + c_g (c_Δz Δz)² ∂_z θ · ∂_z q` and forms
  `ρ = clamp(T′q′ / √(T′T′ q′q′), -1, 1)`, falling back to the prescribed
  value where the variances vanish. Reported via the existing
  `env_q_tot_temperature_{covariance,correlation}` diagnostics.
- ![][badge-🔥behavioralΔ] Remove the Richardson-number weight on the
  horizontal geometric SGS variance term: The
  `sgs_variance_geometric_Ri_factor` parameter is removed.
- ![][badge-🔥behavioralΔ] Update to ClimaParams with
  `sgs_variance_horizontal_scale_factor` default `3.0 → 1.0`.
- ![][badge-🔥behavioralΔ] Update to CloudMicrophysics v0.44 in compat and manifest.

0.42.13
-------
- ![][badge-🔥behavioralΔ] The horizontal-gradient invariants of the geometric SGS
  variance term (`hgrad_invariant!`) and the TKE shear production from horizontal
  gradients now use ClimaCore's `LumpedRestriction`: within each element the
  invariant of the nodal spectral-element gradient is replaced by its lumped GLL{2}
  restriction, which removes the systematic excess at element-boundary nodes
  while conserving each element's integral of the invariant.
- ![][badge-🔥behavioralΔ] Add empirical mixing length `l_TKE = l_0·sqrt(x)·(1+x)·exp(−x)`,
  `x = TKE/(l_inf/tau_eps)^2`, to the mixing-length closure.
- ![][badge-🔥behavioralΔ] Update to ClimaParams 1.1.16, which provides the
  SGS-quadrature parameters and changes the defaults.
  The SGS covariance, quadrature and cloud-fraction
  closure parameters move from `TurbulenceConvectionParameters` to a new
  `SGSQuadratureParameters` set, held as `sgs_quadrature_params`. `CAP.x(params)`
  accessors and TOML names are unchanged; code that reads these fields from
  `turbconv_params` must read them from `sgs_quadrature_params`.
- ![][badge-✨feature/enhancement] Two parameters,
  `sgs_liquid_uniform_fraction` and `sgs_ice_uniform_fraction`,
  blend the SGS-quadrature condensate reconstruction of the 1-moment
  microphysics between the excess split (a species sits only at supersaturated
  nodes, in proportion to its excess) and a uniform distribution (the
  subdomain mean at every node, like rain and snow).

0.42.12
-------
- ![][badge-🔥behavioralΔ] The CI environment updates to ClimaParams 1.1.14, which sets the
  default `EDMF_interface_entr_efficiency` to `0.0` (from `0.4`), turning off the interfacial
  cloud-top entrainment closure by default.
- ![][badge-🐛bugfix] File-based initial conditions (`WeatherModel`,
  `MoistFromFile`, `AMIPFromERA5`) now interpolate the face pressure to cell
  centers in log space (`exp(ᶜinterp(log(p)))`) when computing the initial
  density, instead of the arithmetic mean `ᶜinterp(p)`, which overestimated
  center pressure and left the initial column ~1 hPa too heavy.
- ![][badge-✨feature/enhancement] `WeatherModel` ERA5 IC filenames now use the
  `HHMM` of `start_date` (e.g. `start_date = "20191231-1200"` →  `..._1200.nc`),
  matching the ClimaCoupler subseasonal / WeatherQuest naming; date-only strings
  still default to `0000`.
- ![][badge-🐛bugfix] With several PROPHET updrafts, the entrainment, the physical-constraint
  clipping, the Rayleigh sponge, and the sedimentation cache act on the SGS tracers
  (microphysics species and passive tracers) of the updraft they are called for; they acted
  on updraft 1 throughout. The default single updraft is unaffected.
- ![][badge-🐛bugfix] The pressure drag coefficient is computed by the function
  `pressure_drag_coefficient` for the momentum equation and the TKE return-to-isotropy
  source, with the environment area clamped to `[1 - a_max, 1]` in both; the TKE source
  floored it at `a_min`.
- ![][badge-🐛bugfix] The AMD eddy viscosity divides by the norm of the unscaled velocity
  gradient. Its numerator and denominator shared one scratch tensor, so the denominator
  was evaluated after the filter-scaled derivative had overwritten it, leaving a
  viscosity smaller by roughly the square of the filter width (a factor of order `1e6`
  in a 3.2 km box) and with the units of an inverse time.
- ![][badge-🐛bugfix] The LES closures (Smagorinsky-Lilly, AMD, constant horizontal
  diffusion) diffuse energy through the split enthalpy flux
  `-ρ D [∇s_d + (h_eff + Φ) ∇q_tot_eff]` used by the other diffusive terms, in place of a
  lumped `h_tot`. The horizontal AMD scalar diffusivity divides by the physical norm of
  the gradient, as the vertical one already did.
- ![][badge-🐛bugfix] Hyperdiffusion scales the P3 ice number `ρn_ice`, rime mass `ρq_rim`, and
  rime volume `ρb_rim` with the cloud ice tendency; `ρn_ice` received that and a second
  full-strength `∇⁴` tendency, and the rime species received the latter only.
- ![][badge-🐛bugfix] The ERA5 forcing-file coverage checks report a file that does not
  cover the run, so a stale cached file is regenerated; they always reported success.
- ![][badge-🐛bugfix] `job_id_from_config_file` detects configuration files that share a base
  name; the comparison never matched.
- ![][badge-🐛bugfix] The ISDAC setup follows the shared convention `prognostic_tke ? 0 :
  prescribed profile`; its operands were reversed. `Setups.Larcform1` drops the
  `prognostic_tke` keyword it never read.
- ![][badge-🐛bugfix] A `Setups.DecayingProfile()` constructed without parameters builds a
  simulation, taking the thermodynamics parameters from the model.
- ![][badge-💥breaking] `SurfaceBoundaryOverrides` drops the `p` and `beta` fields, which were
  stored and never applied; the setups that set `p` no longer do. The `orographic_gravity_wave:
  "linear"` option and `LinearOrographicGravityWave` are removed; the option errored at
  runtime. `AtmosNumerics` and the `EDMFXModel` keyword constructor reject unrecognized
  keywords with a `MethodError`; they absorbed them.
- ![][badge-🔥behavioralΔ] `vert_diff` combined with `turbconv`, `amd_les`, or a vertically
  acting `smagorinsky_lilly` is rejected at model construction. The two AMD configurations
  set `hyperdiff: ~`, like the Smagorinsky ones.
- ![][badge-🐛bugfix] The vertical Smagorinsky-Lilly diffusion follows `implicit_diffusion`:
  with `implicit_diffusion: true` it is part of the implicit tendency, with the eddy viscosity
  refreshed on every Newton iterate, matching the Jacobian block that already existed for it.
  A vertically-acting Smagorinsky-Lilly closure now satisfies the implicit-diffusion
  configuration check on its own. Running the closure under the autodiff Jacobians
  (`use_auto_jacobian`, `use_dense_jacobian`) needs ClimaCore 1.0, whose tensor return
  types keep Dual storage; the default manual sparse Jacobian works on any supported
  ClimaCore.
- ![][badge-🐛bugfix] The number-density redistribution in vertical diffusion, hyperdiffusion,
  the viscous sponge, and the PROPHET diffusive flux looks up the P3 ice number field `ρn_ice`;
  it looked up `ρn_icl`, which no configuration carries, so the ice-number branches never ran.
- The four AMD precomputed fields that no tendency read are no longer allocated.

- ![][badge-💥breaking]![][badge-🚀performance] `AtmosNumerics` stores
  `test_dycore_consistency` and `reproducible_restart` as `Bool` fields instead
  of type parameters, and the `TestDycoreConsistency` and `ReproducibleRestart`
  marker types are removed. Pass `true`/`false` instead. Both switches reach the
  tendencies through `p.atmos`, so lifting them to the type domain gave any run
  that set them a private set of specializations; the restart tests, which set
  both, shared no compiled code with the rest of CI.

0.42.11
-------

- [#4802](https://github.com/CliMA/ClimaAtmos.jl/pull/4802) ![][badge-✨feature/enhancement] Horizontal resolved-gradient (geometric) SGS variance term
  `c_g (c_Δx Δx_h)² |∇_h ψ|²` for the SGS quadrature (`sgs_variance_horizontal_scale_factor` switches it on), with a closure-validity bound on
  σ_q (`sgs_variance_max_rel_std`); The new parameters default to the historical closure.
- [#4828](https://github.com/CliMA/ClimaAtmos.jl/pull/4828) Update to ClimaTimeSteppers v1 and update benchmark test
- [#4837](https://github.com/CliMA/ClimaAtmos.jl/pull/4837) ![][badge-✨feature/enhancement] Richardson-number stability weight on the geometric SGS
  variance term (`sgs_variance_geometric_Ri_factor`, 0 = off), built on the saturated moist buoyancy gradient and the strain rate, fading the
  term where the resolved flow is turbulent or conditionally unstable.

0.42.10
-------
- [#4803](https://github.com/CliMA/ClimaAtmos.jl/pull/4803)
  ![][badge-✨feature/enhancement] Generate comparison plots for the
  reproducibility tests, so a failing job shows the reference and the candidate
  side by side instead of only the RMSE table.
- [#4800](https://github.com/CliMA/ClimaAtmos.jl/pull/4800)
  ![][badge-🔥behavioralΔ] Add tke source due to entr/detr mixing; delete
  stability-biased buoygrad at cell centers and use unbiased buoygrad instead.

- [#4737](https://github.com/CliMA/ClimaAtmos.jl/pull/4737) ![][badge-💥breaking] `AtmosModel` is now built on a grid and owns the
  parameters and case setup. `AtmosSimulation` wraps a model and carries only
  run control:

  ```julia
  model = AtmosModel(grid; params, setup, microphysics_model = ..., ...)
  sim   = AtmosSimulation(model; dt, t_end, ...)
  ```

0.42.9
-------
- Update to ClimaCore.jl v0.16 (support for v0.15 is dropped). The biased
  interpolation operators are spelled `BottomBiased*`/`TopBiased*` instead of
  `LeftBiased*`/`RightBiased*`, and the correspondingly renamed abbreviations
  are `ᶠbottom_bias`, `ᶠtop_bias`, `ᶜbottom_bias` and `ᶜtop_bias`. The advection
  operators' one-sided boundary conditions are replaced by the generalized
  `Extrapolate{N}` ghost-point padding: `ᶠupwind3` uses `Extrapolate{1}` and
  `ᶠlin_vanleer` uses `Extrapolate{0}`. Both change results at the two faces
  nearest each boundary, so this is a behavioral change.

0.42.8
-------
- [#4779](https://github.com/CliMA/ClimaAtmos.jl/pull/4779) ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] Fit the SGS quadrature Lagrange multiplier to the discrete quadrature rule instead of the continuous Gaussian, so the reconstructed condensate mass hits its target. Also correct the 0-moment energy sink for the covariance of `dq_tot/dt` and `e_tot`.
- [#4751](https://github.com/CliMA/ClimaAtmos.jl/pull/4751) ![][badge-✨feature/enhancement] Move the 1-moment process selection into `NonEquilibriumMicrophysics1M`, so a model can be built in code rather than only from config keys. Constructor defaults are now `n_substeps = 3`, `n_substeps_quad = 2`.
- [#4718](https://github.com/CliMA/ClimaAtmos.jl/pull/4718) ![][badge-✨feature/enhancement] Add a CloudSat radar simulator to the COSP workflow, with the diagnostics `cloudsat_tcc` and `cloudsat_tcc2`. The default `netcdf_interpolation_num_points` z value changed from 256 to 100.
0.42.7
-------
- [#4702](https://github.com/CliMA/ClimaAtmos.jl/pull/4702) Add the shared helper `ᶜh_eff_plus_Φ!` for the mass-weighted water enthalpy of the single-gradient enthalpy flux, and the selectors `ᶜsuspended_water` and `ᶜdiffusing_water` for which water carries the enthalpy and which water diffuses, and use them in the EDMFX vertical and horizontal diffusive fluxes, the grid-mean and updraft hyperdiffusion, the vertical diffusion boundary layer, and the implicit Jacobian, which each assembled it separately. The EDMFX diffusive fluxes now also use the shared `ᶠgradᵥ`, `ᶜdiffdivᵥ` and `ᶜdiffusive_flux_divergenceᵥ` operators instead of local copies; the TKE flux keeps its dedicated divergence operator, since its bottom boundary has a nonzero surface TKE flux, but it now also uses the shared `ᶠgradᵥ`. Tendencies are unchanged.
- [#4657](https://github.com/CliMA/ClimaAtmos.jl/pull/4657) ![][badge-✨feature/enhancement] Add a horizontal component to the EDMFX SGS diffusive flux, enabled by the opt-in `edmfx_sgs_horizontal_diffusive_flux` config option (default `false`), for high-resolution configurations: scalar and TKE fluxes, the momentum stress `τ = -2 K_{u,h} S` with the full strain rate, the corresponding TKE shear production from horizontal gradients, and diagnostics `lmixh`, `edth`, and `evuh`. The water and enthalpy fluxes follow the vertical convention of [#4753](https://github.com/CliMA/ClimaAtmos.jl/pull/4753): `q_tot_eff = q_tot - q_rai - q_sno` diffuses as a single substance with the enthalpy flux `ρ K_{h,h} (∇ₕs_d + (h_eff + Φ) ∇ₕq_tot_eff)`, suspended cloud mass and number species take a proportional share of it, and rain and snow receive no horizontal transport. With prognostic updrafts and the separate opt-in `edmfx_horizontal_diffusion` config option (default `false`, requires `edmfx_sgs_horizontal_diffusive_flux`), the grid-mean horizontal specific tendencies are also applied to the updraft scalars (moist static energy, total specific humidity, cloud species, and SGS tracers), so each subdomain inherits the grid-mean horizontal diffusion.

0.42.6
-------
- [#4770](https://github.com/CliMA/ClimaAtmos.jl/pull/4770) ![][badge-🐛bugfix] ![][badge-🔥behavioralΔ] Distribute the aggregate `q_tot_eff` diffusion of `edmfx_sgs_diffusive_flux_tendency!` to the suspended cloud mass and number species. The distribution added in [#4753](https://github.com/CliMA/ClimaAtmos.jl/pull/4753) resolved its field names against `Y` rather than `Y.c`, so its guard was never satisfied and the block never ran: `ρq_tot` and `ρ` were tendencied while `ρq_lcl`, `ρq_icl` and their number densities were not. The hyperdiffusion and vertical-diffusion-boundary-layer paths already distributed correctly, so this removes an inconsistency between them.


0.42.5
-------
- [#4762](https://github.com/CliMA/ClimaAtmos.jl/pull/4762) Include more terms in the `InvZEntrainment` closure.
- [#4760](https://github.com/CliMA/ClimaAtmos.jl/pull/4760) Diffusion / hyperdiffusion cleanup after [#4753](https://github.com/CliMA/ClimaAtmos.jl/pull/4753) and [#4732](https://github.com/CliMA/ClimaAtmos.jl/pull/4732): remove the now-inert `α_vert_diff_tracer` parameter (and the corresponding `tracer_vertical_diffusion_factor` TOML entries in `longrun_aquaplanet_1M.toml`, `les_isdac.toml`, `prognostic_edmfx_1M.toml`, `prognostic_edmfx_1M_mlcloud.toml`, `single_column_precipitation_test.toml`), remove the also-inert `α_hyperdiff_tracer` parameter (no TOML entries were set), and delete the dead helper `ᶠtotal_enthalpy_gradientᵥ`.
- [#4744](https://github.com/CliMA/ClimaAtmos.jl/pull/4744) ![][badge-🔥behavioralΔ] Make rain sediment with non-constant velocity

0.42.4
-------
- [#4750](https://github.com/CliMA/ClimaAtmos.jl/pull/4750) ![][badge-✨feature/enhancement] Add the diagnostics `ssatl` and `ssati` (water-vapor supersaturation with respect to liquid and to ice), available for any moist microphysics model.
- [#4732](https://github.com/CliMA/ClimaAtmos.jl/pull/4732) ![][badge-🔥behavioralΔ] Make water hyperdiffusion species-consistent and enforce the SGS microphysics constraints.

0.42.3
-------
- [#4735](https://github.com/CliMA/ClimaAtmos.jl/pull/4735) ![][badge-🐛bugfix] Make the `topography_damping_factor` config default a float (`5.0` instead of `5`).
- [#4734](https://github.com/CliMA/ClimaAtmos.jl/pull/4734) ![][badge-🔥behavioralΔ] Update to CloudMicrophysics v0.38.
- [#4733](https://github.com/CliMA/ClimaAtmos.jl/pull/4733) ![][badge-🔥behavioralΔ] Change the min area limiter and turbulent entrainment parameters in the EDMFX TOML configs.
- [#4731](https://github.com/CliMA/ClimaAtmos.jl/pull/4731) ![][badge-🔥behavioralΔ] Remove the Rayleigh sponge from grid-mean microphysics tracers.
- [#4664](https://github.com/CliMA/ClimaAtmos.jl/pull/4664) ![][badge-🔥behavioralΔ] Initialize the AtmosphericProfilesLibrary single-column setups (Bomex, DYCOMS, GABLS, GATE_III, ISDAC, Larcform1, PrecipitatingColumn, Rico, Soares, ShipwayHill2012, TRMM_LBA) on GPU spaces. `hydrostatic_pressure_profile` integrates the hydrostatic initial value problem on a dedicated 1000-element column (previously 100) and returns a `ClimaInterpolations` interpolant over host arrays. Because the setup profiles are host-resident interpolants, the initial condition of these setups is evaluated on the host and copied to the device rather than broadcast on the device. Initial center pressures change by about `2e-4` to `4e-4` relative, dominated by the removed interpolation error of the coarser grid; the new profiles are within about `4e-6` relative of a reference solution on a 16 times finer grid. The `ShipwayHill2012` constructor now returns the setup type (its interface methods were previously unreachable).

0.42.2
-------
- [#4722](https://github.com/CliMA/ClimaAtmos.jl/pull/4722) ![][badge-🔥behavioralΔ] Exclude precipitation in cloud fraction and radiation. Cloud fraction no longer counts precipitating but condensate-free air (e.g. below cloud base) as cloudy, and radiation no longer treats falling rain/snow as cloud droplets/ice.
- [#4705](https://github.com/CliMA/ClimaAtmos.jl/pull/4705) ![][badge-✨feature/enhancement] Add a generic interface for driving single-column simulations from netCDF forcing files.
  - Add `ColumnDatasets` for reading column forcing files.
  - Compose external forcing from per-process terms (`HorizontalAdvection`, `VerticalFluctuation`, `Nudging`, `Subsidence`) assembled into `ExternalDrivenTVForcing`.
  - Rename the old large-scale-subsidence forcing to `LargeScaleSubsidence`, freeing the name `Subsidence` for the new per-process forcing term.


0.42.1
-------
- [#4693](https://github.com/CliMA/ClimaAtmos.jl/pull/4693) ![][badge-🔥behavioralΔ] Mix the sedimentation flux across subdomains under `PrognosticEDMFX`. The lateral transfer of each sedimenting updraft tracer across tilted updraft boundaries now includes both detrainment (where the updraft narrows with height) and entrainment of the environment sedimentation flux (where it widens), with the environment flux density `ρ⁰w⁰χ⁰` reconstructed from the grid-mean flux minus the updraft contribution. Applied to the condensate/precipitation masses and their number concentrations, with matching implicit-Jacobian updates.
- [#4699](https://github.com/CliMA/ClimaAtmos.jl/pull/4699) ![][badge-🔥behavioralΔ] Select the tracers that receive the `α_vert_diff_tracer` eddy-diffusivity scaling in the boundary-layer vertical diffusion from the shared `gs_sedimenting_tracer_candidates` list instead of a hardcoded tuple of species. The tracer diffusivity scaling is now consistent across the boundary-layer diffusion, the EDMFX SGS flux, the EDMFX updraft vertical diffusion, and the implicit Jacobian.
- [#4703](https://github.com/CliMA/ClimaAtmos.jl/pull/4703) ![][badge-🔥behavioralΔ] Unify SGS hyperdiffusion with the grid mean: each `PrognosticEDMFX` subdomain inherits the grid-mean specific tendency (uniform hyperdiffusion within the grid box). The total-enthalpy hyperdiffusive flux is split into dry-static-energy and water-species contributions so that dry-air enthalpy is no longer diffused along with water enthalpy.


0.42.0
-------
- [#4624](https://github.com/CliMA/ClimaAtmos.jl/pull/4624) ![][badge-💥breaking] Migrated the radiation interface to RRTMGP 0.22's redesigned API.
  The radiation cache now holds an `RRTMGP.RRTMGPSolver` (read/written through getters such as `RRTMGP.layer_temperature(solver)`)
  instead of the removed `RRTMGPModel` wrapper; host aerosol tracers are mapped to RRTMGP's canonical names, and the
  deep-atmosphere scaling is passed as `deep_atmosphere_inverse_scaling`. Radiation diagnostics now wrap the RRTMGP flux getters
  with `array2field` directly instead of `copy(getter(solver))`.

- [#4647](https://github.com/CliMA/ClimaAtmos.jl/pull/4647) ![][badge-🔥behavioralΔ] Make the EDMFX (PROPHET) boundary-layer representation less sensitive to vertical resolution by reconstructing subgrid inversion structure.
  - Interpolate center-based eddy diffusivities to faces with a harmonic mean, `1/interp(1/max(K, ϵ))`, instead of an arithmetic mean, at the diffusion sites that use cell-center diffusivities: the boundary-layer `VerticalDiffusion`/`DecayWithHeightDiffusion` path and EDMFX updraft-internal diffusion (Smagorinsky keeps arithmetic interpolation to match its tendency; the EDMFX grid-mean diffusivities are evaluated natively at faces instead — see below). At a face separating a turbulent layer from quiescent stratified air — a stratocumulus-capping inversion — the arithmetic mean assigns `~K_bl/2` to exactly the face with the largest gradients, producing systematic spurious entrainment; the harmonic mean is controlled by the smaller adjacent value.
  - Use a stability-biased buoyancy gradient (the more stable of the two one-sided gradients, `N²_stab = max(N²₋, N²₊)`) for the mixing length and turbulent Prandtl number, so a resolved inversion suppresses mixing from both sides.
  - Make the stability closure interface-aware: an effective `N²_eff = N² + [(Δb)₊]²/(c_b·κ_iso)` senses unresolved buoyancy jumps across faces, and a gated interfacial entrainment diffusivity `K_e = γ·w_e·Δz` (with `w_e = A√κ/max(Ri_b, 1)`) restores the physical, finite entrainment across the reconstructed inversion; `A` is the new calibratable parameter `EDMF_interface_entr_efficiency` (ClimaParams default 0.4, so the closure is active by default; `A = 0` disables it). The closure targets strong, mixed-layer-capping inversions, where cloud cover and inversion height converge under vertical refinement (DYCOMS, BOMEX); at weak, moisture-dominated trade inversions on coarse grids, equilibrium cloud cover remains resolution-dependent for any `A` (see the validity-domain note in the `set_face_diffusivities!` docstring), so `A` should be calibrated against equilibrium (≳ 24 h) targets rather than spin-up snapshots.
  - Evaluate the stability closure and eddy diffusivities natively at cell faces (`ᶠK_h`, `ᶠK_u`, `ᶠK_entr`, exact two-point differences) and cache the master mixing length (`ᶜl_mix`); factor the buoyancy-gradient thermodynamics into cloud-fraction-independent coefficients. The TKE budget uses the same face diffusivities as the fluxes. The `edt`/`evu` diagnostics now report these effective coefficients (including the interfacial entrainment contribution) instead of recomputing a center-based diffusivity, and the interfacial entrainment diffusivity is available on request as the new EDMFX diagnostic `kentr`.
  - Replace the vertical-only grid cap on the EDMFX mixing length (`l ≤ Δz`) with the resolvability filter scale `l ≤ Δ_f = max(Δx_h, Δz)`, where `Δx_h` is the horizontal node length scale (`Inf` for single columns): an (isotropic) eddy can be handed to the resolved dynamics only if it is resolvable in every direction, so the cap is set by the coarsest one. Single columns and GCM resolutions are uncapped — the mixing length is purely physical and convergent under vertical refinement; in the gray zone, the cap binds at `Δx_h`, and the isotropic LES limit retains the Deardorff-type `l ≤ Δ`.
  - Use the face-native `ᶠK_h` for the EDMFX updraft internal diffusion (tendency and Jacobian), replacing a separately evaluated center diffusivity with harmonic-mean face interpolation, so grid-mean and updraft diffusion share one diffusivity pipeline (`ᶠK_entr` remains excluded from updraft internal diffusion: interfacial entrainment of the updrafts is carried by the entrainment/detrainment closures). Use the EDMFX mixing length for the diagnostic covariance and ML-cloud closures under `EDOnlyEDMFX`, which previously fell back incorrectly to the Smagorinsky–Lilly grid-mean length.
- [#4678](https://github.com/CliMA/ClimaAtmos.jl/pull/4678) ![][badge-🔥behavioralΔ] Reparameterize the TKE dissipation coefficient in terms of a critical Richardson number: `c_d = c_m·c_b/Ri_c`, with `Ri_c` read from the ClimaParams parameter `mixing_length_Ri_crit` (default 0.25). In the buoyancy-limited branch of the mixing-length closure, local TKE balance reduces to the threshold `Ri_c = c_m·c_b/c_d`, so `(c_m, c_b, Ri_c)` form a nearly orthogonal calibration basis (flux magnitude, buoyancy-length/TKE partition, stability cutoff) and `c_d` is derived. TOML overrides of `mixing_length_diss_coeff` no longer have any effect — set `mixing_length_Ri_crit` instead. At ClimaParams defaults the derived `c_d` is 0.224 instead of 0.22.

0.41.3
-------

0.41.2
-------

- [#4648](https://github.com/CliMA/ClimaAtmos.jl/pull/4648) ![][badge-🔥behavioralΔ] Carry the energy of sedimenting water at each subdomain's own value under `PrognosticEDMFX`. Each sedimenting species transports its specific internal, potential, and kinetic energy `e_int(T) + Φ + Kin(w, u)`; the grid-mean sedimentation energy flux is set equal to the sum of the updraft and environment fluxes, each the subdomain sedimentation mass flux times its specific energy (with `Φ` common to all subdomains and the environment mass flux taken as the grid-mean residual `ρqw - ρaʲqʲwʲ`). The updraft kinetic energy uses the updraft velocities; the environment kinetic energy uses the grid-mean terminal velocity, since the environment terminal velocity is not stored separately.
- [#4653](https://github.com/CliMA/ClimaAtmos.jl/pull/4653) ![][badge-🔥behavioralΔ] Improve the manual implicit Jacobian (the tendencies are unchanged; behavior changes only through the single-Newton-iteration implicit solve).
  - Document that the existing height-form pressure-gradient-force Jacobian blocks are the exact linearization of the Exner-form tendency `cp_d θ_v ∇Π` (stencils unchanged): the thermal-buoyancy and pressure-buoyancy terms cancel via the equation-of-state identity `δρ/ρ = (1-κ_d) δp/p - δθ_v/θ_v`, leaving the acoustic operator `∇δp/ρ` in every column perturbed at fixed density plus a single buoyancy term in the `ρ` column, so sound and gravity waves are both treated fully implicitly.
  - Add the neglected environment feedback `∂χ⁰/∂χʲ = -w·ρaʲ/ρa⁰` to the entrainment-relaxation diagonal, scaling it by `(1 + w·ρaʲ/ρa⁰)` (the exact derivative of the regularized `specific` that diagnoses the environment relaxation target, with `w = sgs_weight_function(ρa⁰/ρ, a_half)`).
  - Include the sedimentation velocity in the continuity-equation (`ρ`-row) Jacobian, matching the SGS-water contribution to the moist-air-mass tendency; this required reordering the scalar solve (condensate masses precede `ρ`) and dropping the always-zero `(tracer, ρ)` diffusion blocks.
  - Enumerate the EDMFX grid-mean tracer diffusion from the grid-mean state instead of the updraft state, so grid-mean microphysics tracers are also diffused under `EDOnlyEDMFX` (which carries no SGS tracers); diffuse passive (non-water) tracers — grid-mean and SGS — with the unscaled `K_h`, matching the boundary-layer diffusion path, and give them the matching implicit-Jacobian diagonals, which were previously missing.
  - Gate the updraft-internal diffusion Jacobian on `edmfx_vertical_diffusion`, mirroring the tendency it linearizes (previously the updraft scalar diagonals could carry diffusion terms with no tendency counterpart when implicit diffusion was enabled without EDMFX vertical diffusion).
  - Document the remaining frozen-coefficient approximations in the Jacobian ledger: the diffusive fluxes' `ρ`-dependence, the `∂l_mix/∂tke` chain term in the TKE dissipation derivative, and the explicitly-treated EDMFX subdomain sedimentation-energy corrections.
- [#4644](https://github.com/CliMA/ClimaAtmos.jl/pull/4644) ![][badge-🔥behavioralΔ]
  - Remove the coherent (mass-flux) buoyancy production from the EDMFX TKE budget; the coherent updraft/environment buoyancy flux belongs to the resolved SGS circulation, not the isotropic turbulence that TKE represents.
  - Decompose the diffusive enthalpy flux into dry static energy + water enthalpy, `F_h = -K_h ∇s_d + Σ_μ h_tot,μ (-K_h ∇q_μ)` with unit turbulent Lewis number, at both diffusion sites; diffusing `h_tot` directly implied a spurious enthalpy flux carried by dry-air diffusion that systematically warmed entrained air across capping inversions. The implicit-Jacobian diffusion factors are updated to match.
  - Damp the relative part of the cloud-fraction floor as the subdomain mean saturates (`D = x/√(1+x²)`, `x = max(-μ_S, 0)/(ε_rel·q_sat)`), so an equilibrated overcast deck is no longer capped below full cloud cover by the patchiness floor. No new parameters.
- [#4638](https://github.com/CliMA/ClimaAtmos.jl/pull/4638) ![][badge-🔥behavioralΔ] Fix the subsidence top boundary condition: the advective-form subsidence operator now uses the zero-boundary-flux divergence (`ᶜadvdivᵥ`), which is equivalent to a zero-gradient inflow condition `χ = χ_top` above the lid, instead of `Extrapolate` (which copied the cell below into the top cell). Remove the two `external_forcing.jl` blocks that hard-zeroed the accumulated top-cell `ρe_tot`/`ρq_tot` tendencies to mask that defect; GCM/ERA5-driven top-cell tendencies (radiation, nudging, subsidence) are no longer discarded.
- [#4637](https://github.com/CliMA/ClimaAtmos.jl/pull/4637) ![][badge-🔥behavioralΔ]
  - Fix the spurious mass flux through the model top over sloped terrain-following coordinates: `set_velocity_at_top!` now cancels the contravariant projection of the horizontal wind (`u₃ = -uₕ³/g³³`, mirroring the surface treatment), and the continuity equation uses the same zero-boundary-flux divergence (`ᶜadvdivᵥ`) as the tracers, which also makes the `ρ`-row Jacobian exact.
  - Transport auto-discovered EDMFX SGS tracers (`q_lcl`, `q_icl`, `q_rai`, `q_sno`, `n_*`) like `mse` and `q_tot`: grid-mean vertical advection plus difference-form SGS corrections `ρᵏaᵏ(u³ᵏ-u³)(χᵏ-χ)`, which vanish for uniform fields, instead of absolute subdomain fluxes. These corrections now use the same `edmfx_sgsflux_upwinding` reconstruction as the `mse`/`q_tot` fluxes (central by default, previously first-order upwind for the tracer fluxes), and their implicit Jacobian uses the matching central, updraft-only linearization (environment contributions, which are `O(aʲ²)`, are dropped).
  - Add the moist-air-mass counterpart of the EDMFX SGS mass flux of `q_tot` to the continuity equation, mirroring the diffusive-flux treatment. A new tracer-mass consistency test asserts the `χ ≡ 1` identity for these transport pathways.

0.41.1
-------

- [#4622](https://github.com/CliMA/ClimaAtmos.jl/pull/4622) ![][badge-🔥behavioralΔ] Move the `ρe_tot`/`ρq_tot` upwind correction into the implicit advection tendency (the Wfact Jacobian is unchanged).
- [#4621](https://github.com/CliMA/ClimaAtmos.jl/pull/4621) ![][badge-🔥behavioralΔ] Clamp the implicit `ρa` stage value to `[0, ρ·a_max]` per-cell in the column sweep for stability, so updraft area cannot exceed `a_max` when the explicit area limiters fail to prevent overshoot.
- [#4623](https://github.com/CliMA/ClimaAtmos.jl/pull/4623) Hotfix: replace a rational exponent (`^(1 // 4)`) with `sqrt(sqrt(...))` in the Smagorinsky–Lilly stratification correction.
- [#4618](https://github.com/CliMA/ClimaAtmos.jl/pull/4618) Add a verbose logging option for `AtmosSimulation`.
- [#4606](https://github.com/CliMA/ClimaAtmos.jl/pull/4606) ![][badge-✨feature/enhancement] Add ARM VARANAL SCM forcing support.
- [#4615](https://github.com/CliMA/ClimaAtmos.jl/pull/4615) Add microphysics 1M tendency plots for the Larcform1 case.
- [#4610](https://github.com/CliMA/ClimaAtmos.jl/pull/4610) Add LES comparison plots for EDMF post-processing.

0.41.0
-------

- [#4607](https://github.com/CliMA/ClimaAtmos.jl/pull/4607) ![][badge-💥breaking] Promote hardcoded EDMF, cloud-fraction, and sponge parameters to calibratable parameters, and update to ClimaParams v1.1. Renames break existing TOML overrides and code: the ClimaParams keys `EDMF_surface_area` → `EDMF_max_surface_area` and `alpha_rayleigh_sgs_tracer` → `alpha_rayleigh_tracer`, and the `TurbulenceConvectionParameters` field `surface_area` → `max_surface_area`.
- [#4608](https://github.com/CliMA/ClimaAtmos.jl/pull/4608) ![][badge-🔥behavioralΔ] SGS saturation moments: use a linearized analytic `μ_S` and accumulate `σ_S²` as `E[(S − μ_S)²]` in a single quadrature pass, avoiding Float32 catastrophic cancellation when `Var[S] ≪ (E[S])²`.
- [#4600](https://github.com/CliMA/ClimaAtmos.jl/pull/4600) ![][badge-🔥behavioralΔ] Add new prognostic-EDMF column diagnostics and change the default `detr_massflux_vertdiv_coeff`.
- [#4596](https://github.com/CliMA/ClimaAtmos.jl/pull/4596) ![][badge-🔥behavioralΔ] PrognosticEDMFX: replace the prescribed surface-area boundary condition with a Deardorff surface mass-flux BC (`a_s = a_s_max·w*³/(w*³ + c_u·u*³)`, `F_surf = a_s·ρ·w*`) that drives `ρa`, `mse`, and `q_tot` at the first cell.
- [#4593](https://github.com/CliMA/ClimaAtmos.jl/pull/4593) ![][badge-✨feature/enhancement] Add an "explicit" Bomex prognostic-EDMF case with a passive tracer A.
- [#4567](https://github.com/CliMA/ClimaAtmos.jl/pull/4567/) ![][badge-✨feature/enhancement] Create the Larcform1 case (WIP).
- [#4516](https://github.com/CliMA/ClimaAtmos.jl/pull/4516) ![][badge-✨feature/enhancement] Add a perfect-model single-column (SCM) calibration experiment.

0.40.0
-------

- [#4594](https://github.com/CliMA/ClimaAtmos.jl/pull/4594) Remove the `diagnostic_edmfx` model configuration.
- [#4590](https://github.com/CliMA/ClimaAtmos.jl/pull/4590) ![][badge-🔥behavioralΔ] Non-dimensionalize the variance floor parameter in the truncated-Gaussian cloud-fraction closure. The hardcoded `σ_S_floor = 1e-6` is replaced with a scale-aware floor `σ_S_floor = sqrt((ε_rel · q_sat)² + σ_abs²)` that tracks local saturation humidity.

v0.39.5
-------

- [#4548](https://github.com/CliMA/ClimaAtmos.jl/pull/4548) ![][badge-✨feature/enhancement] Auto-discover SGS updraft tracers in prognostic EDMF tendency processes via `sgs_tracer_names(Y)`, so adding a passive SGS tracer no longer requires editing each tendency. New documentation in `docs/src/passive_tracers.md`.
- [#4578](https://github.com/CliMA/ClimaAtmos.jl/pull/4578) ![][badge-🔥behavioralΔ] Add the Rayleigh sponge tendency for microphysics tracers.

v0.39.4
-------

- [#4568](https://github.com/CliMA/ClimaAtmos.jl/pull/4568) ![][badge-🔥behavioralΔ] `config: column` simulations now use an actual single-column (FiniteDifference) geometry instead of a minimal 2×2 box.
- [#4558](https://github.com/CliMA/ClimaAtmos.jl/pull/4558) ![][badge-🔥behavioralΔ] Use an analytic area fraction in the implicit stage solve, and refactor entrainment/detrainment.
- [#4569](https://github.com/CliMA/ClimaAtmos.jl/pull/4569) ![][badge-🔥behavioralΔ] Use the same diffusion and hyperdiffusion scaling for condensate and precipitation.
- [#4570](https://github.com/CliMA/ClimaAtmos.jl/pull/4570) ![][badge-🔥behavioralΔ] Change the default microphysics process options.
- [#4556](https://github.com/CliMA/ClimaAtmos.jl/pull/4556) Move EDMF column/box diagnostics into shared common configs (`config/common_configs/diagnostics_column_*.yml`) and update the EDMF post-processing plots.

v0.39.3
-------

- [#4551](https://github.com/CliMA/ClimaAtmos.jl/pull/4551) Remove q_tot diffusion contribution to updraft area tendency and its Jacobian entries
- [#4546](https://github.com/CliMA/ClimaAtmos.jl/pull/4546) Add consistent non-eq microphysics and cloud fraction based on trancated gaussian distribution of condensates
- [#4455](https://github.com/CliMA/ClimaAtmos.jl/pull/4455) Refactor surface conditions
- [#4545](https://github.com/CliMA/ClimaAtmos.jl/pull/4545)  Add microphysics process tendency diagnostics

v0.39.2
-------

- [#4521](https://github.com/CliMA/ClimaAtmos.jl/pull/4521) Make entrainment and detrainment use updated (implicit) velocity
- [#4514](https://github.com/CliMA/ClimaAtmos.jl/pull/4514) Replace deprecated ClimaTimeSteppers backward-compatibility shims with canonical names (`DistributedODEIntegrator` → `TimeStepperIntegrator`, `CallbackSet(continuous_callbacks, discrete_callbacks)` → `CallbackSet(discrete_callbacks...)`).
- [#4512](https://github.com/CliMA/ClimaAtmos.jl/pull/4512) ![][badge-🔥behavioralΔ] Remove SGS explicit/implicit timestepping options; all SGS tendencies (advection, entrainment/detrainment, NH pressure drag, vertical diffusion, mass flux) are now always implicit.

v0.39.1
-------

- ![][badge-🔥behavioralΔ] Unify cloud fraction and microphysics SGS quadrature via a shared `sgs_moments` pre-pass. Replace the Sommeria–Deardorff cloud fraction with a hybrid CDF formula, with variances from quadratures, and introduce a mass-conserving shape-function partition in the `Microphysics1MEvaluator`.

v0.39.0
-------

- [#4486](https://github.com/CliMA/ClimaAtmos.jl/pull/4486) [badge-💥breaking]
  Updated YAML config schema:
  - `vert_diff: true` → `"VerticalDiffusion"`; `false` → `~`.
  - `hyperdiff: false` → `~`.
  - `prognostic_surface: true` → `"SlabOceanSST"`; `false` → `"PrescribedSST"`.
  - Removed keys: `subsidence`, `ls_adv`, `scm_coriolis`.
  - `rad`: dropped `"nothing"` string alias; use `~`.

v0.38.4
-------

v0.38.3
-------

- Added a `Presets` module with convenience constructors for common module/simulation configurations.
- Add a keyword-based constructor `AtmosSimulation(; kwargs)` that always runs with Float32.
- Set the existing keyword-based constructor `AtmosSimulation{FT}(;kwargs)` to always use ITime. Removed the `itime` kwarg.

v0.38.2
-------

v0.38.1
-------

v0.38.0
----

- Refactor names in 1M microphysics q_liq -> q_lcl, q_ice -> q_icl
- Refactor names in 0M microphysics q_liq_rai -> q_liq, q_ice_sno -> q_ice
- Refactor names in 0M microphysics q_tot_safe -> q_tot_nonneg

v0.37
----

- Replace `InitialConditions` module with `Setups` module. Remove `surface_temperature` config key.

- [#4361](https://github.com/CliMA/ClimaAtmos.jl/pull/4361) Refactor reproducibility infrastructure to use rms deviations in prognostic variables and only fail when rms deviation exceeds tolerance.

v0.36.1
-------

v0.36.0
-------

-[#4285](https://github.com/CliMA/ClimaAtmos.jl/pull/4320) Delete moisture_model.
Rename microphysics_models.

v0.35.4
-------

- [#4252](https://github.com/CliMA/ClimaAtmos.jl/pull/4252) Add option to write
  diagnostics in pressure coordinates

- [#4260](https://github.com/CliMA/ClimaAtmos.jl/pull/4260) Add option to use quadrature for
microphysics tendencies. Updated to CloudMicrophysics v0.31, and use the BulkMicrophysicsTendencies
API.

v0.35.2
-------

v0.35.1
-------

- [4276](https://github.com/CliMA/ClimaAtmos.jl/pull/4276) Create IC type to allow initializing AMIP with ERA5 on model levels. Add artifact which corresponds to default AMIP start date (Jan 1, 2010). Also removes unused ᶜspecific in the precomputed cache.

v0.35.0
-------

- [#4225](https://github.com/CliMA/ClimaAtmos.jl/pull/4225) Add an option for vertical water borrowing limiter. Configure via `tracer_nonnegativity_method: "vertical_water_borrowing"`
  and optionally `vertical_water_borrowing_species` (defaults to all tracers if not specified).
  The limiter enforces non-negativity using a single threshold (0.0) that applies uniformly to all selected tracers.

  Rename `limiter` to `sem_quasimonotone_limiter` in cache numerics for clarity.
  The cache now stores the quasi-monotone limiter instance as `sem_quasimonotone_limiter`
  to better distinguish it from other limiter types (e.g., `vertical_water_borrowing_limiter`).

- [#4231](https://github.com/CliMA/ClimaAtmos.jl/pull/4231) [badge-💥breaking] removes grid-scale
thermo state, including ᶜts in p.precomputed.sfc_conditions.

- [#4211](https://github.com/CliMA/ClimaAtmos.jl/pull/4211)
  add experimental methods to remove negative microphysical condensate values

- [#4245](https://github.com/CliMA/ClimaAtmos.jl/pull/4245) Refactor hyperdiffusion to use Prandtl number parameterization. The scalar hyperdiffusion
  coefficient is now computed as `ν₄_scalar = ν₄_vorticity / prandtl_number`, replacing the
  previous direct `ν₄_scalar_coeff` parameter. Configure via `hyperdiffusion_prandtl_number`
  (default: 1.0). The `CAM_SE` hyperdiffusion configuration maintains a 5x ratio between
  vorticity and scalar coefficients by using `prandtl_number = 0.2`.

v0.34.0
-------

- [#4198](https://github.com/CliMA/ClimaAtmos.jl/pull/4198) [badge-💥breaking] modifies surface conditions
to use SurfaceFluxes v0.15.

- [#4220](https://github.com/CliMA/ClimaAtmos.jl/pull/4220) modifies `SphereGrid` to use spacefillingcurve.

v0.33.2
-------

v0.33.1
-------

- PR [#4185](https://github.com/CliMA/ClimaAtmos.jl/pull/4185) adds a new cloud fraction parameterization `MLCloud`. It can be set in the toml under `cloud_model`.

- PR [#4191](https://github.com/CliMA/ClimaAtmos.jl/pull/4191) renames ρatke to ρtke and move it out of sgs⁰.

- PR [#4175](https://github.com/CliMA/ClimaAtmos.jl/pull/4175) adds support for lazy diagnostics, as introduced in [`ClimaDiagnostics.jl`](https://github.com/CliMA/ClimaDiagnostics.jl) v0.2.13.

v0.33.0
-------

- ![#4169](https://github.com/CliMA/ClimaAtmos.jl/pull/4169) [badge-💥breaking]
Remove the options `co2_model` and `prescribe_ozone`. These are both fixed by
default now, and can be set to time-varying by including one or both in the
option `time_varying_trace_gases: ["CO2", "O3]`.

v0.32.0
-------

- PR [#4162](https://github.com/CliMA/ClimaAtmos.jl/pull/4162) adds an option for
reproducible restart. It is set to false by default. This shouldn't affect restart
in the coupler as the coupler save the cache for restarting.

- PR [#4021](https://github.com/CliMA/ClimaAtmos.jl/pull/4021) uses ClimaCore
convenience constructors to create spaces without an AtmosConfig.

v0.31.9
-------

v0.31.8
-------

v0.31.7
-------

v0.31.6
-------

v0.31.5
-------

PR [#3975](https://github.com/CliMA/ClimaAtmos.jl/pull/3975) updates the pressure gradient formulation to subtract a reference state and use the Exner pressure.

v0.31.4
-------

v0.31.3
-------

v0.31.2
-------

### Add RWP diagnostic

PR [#3946](https://github.com/CliMA/ClimaAtmos.jl/pull/3946) adds rainwater path diagnostic variable.

v0.31.1
-------

PR [#3917](https://github.com/CliMA/ClimaAtmos.jl/pull/3917) adds common numerics configs for different resolutions.
These configurations are intended to serve as the default settings. Please modify them only if you are certain of the implications.

v0.31.0
-------

PR [#3886](https://github.com/CliMA/ClimaAtmos.jl/pull/3886) renames `PrognosticSurfaceTemperature` -> `SlabOceanSST`, `PrescribedSurfaceTemperature` -> `PrescribedSST` and deprecates the `prognostic_surface = "Prognostic/PrescribedSurfaceTemperature"` config argument

PR [#3883](https://github.com/CliMA/ClimaAtmos.jl/pull/3883) adds atmosphere initial condition for WeatherQuest from ERA5

PR [#3870](https://github.com/CliMA/ClimaAtmos.jl/pull/3870) adds externally driven SCM models forced by monthly-averaged ERA5
reanalysis which are less data intensive and more stable. The simulation also employs the new implicit solver yielding a several
factor speedup. The associated documentation section, "Single Column Model", was also improved.

v0.30.4
-------

PR [#3856](https://github.com/CliMA/ClimaAtmos.jl/pull/3856) adds number adjustment tendencies to the two-moment microphysics scheme.

v0.30.3
-------

### Add diagnostic for CAPE

PR [#3820](https://github.com/CliMA/ClimaAtmos.jl/pull/3820) adds support for computing convective available potential energy (CAPE), or the vertical integral of the buoyancy differential between a parcel lifted from the surface and the environment. Exemplified in the TRMM deep convection case.

v0.30.2
-------

### Add limiting by max Prandtl number

This is part of a larger refactoring of the Eddy Diffusivity code for EDMF

v0.30.1
-------

v0.30.0
-------

### Add support for reanalysis-driven single column model with time-varying forcing

PR [#3758](https://github.com/CliMA/ClimaAtmos.jl/pull/3758) adds support for driving single-column model (SCM) simulations with time-varying ERA5 reanalysis data. This extends the existing GCM-driven SCM interface to allow site-specific simulations that resolve the diurnal cycle and are suited for calibration against observations. Users can now run reanalysis-driven cases globally using only a date and lat/lon, thanks to integrated data handling via ClimaArtifacts.jl. See the updated “Single Column Model” docs page for details on setup, variable requirements, and how to prepare ERA5 input files.

### Non-orographic gravity wave tendency as a callback

PR[#3761](https://github.com/CliMA/ClimaAtmos.jl/pull/3761) introduces support for intermittent calls to update the computation of non-orographic gravity wave tendencies. This PR closes issue[#3434](https://github.com/CliMA/ClimaAtmos.jl/issues/3434).

### Remove `dt_save_to_sol`

The option to save the solution to the integrator object (`dt_save_to_sol`) was
removed from the configurable options.

v0.29.1
-------

### Remove contribution from condensate, precip diffusion in mass tendency

PR[#3721](https://github.com/CliMA/ClimaAtmos.jl/pull/3721)
Diffusion of condensate (liq, ice) and precip (rai, sno) vars no longer
contributes to the mass tendency terms (updates in vert diffusion boundary layer,
smag-lilly, implicit solver terms)

### Add support for non-zero `t_start`

Passing a non zero `t_start` is useful in conditions where one wants to have a
specific `start_date`, but start the simulation from a different point. This is
used by `ClimaCoupler` to restart simulations.

v0.29.0
-------

### Remove precipitation from cache

And move all the fields into precomputed

v0.28.6
-------

### Features

### Add a flag for disabling surface flux tendency

Surface flux tendency is not controlled by `vert_diff` or `edmfx_sgs_diffusive_flux` anymore.
Instead, it is controlled by the new flag `disable_surface_flux_tendency`. When it is set to
true, no surface flux tendency is applied, no matter what `surface_setup` is.
This flag is set to false by default. PR [3670](https://github.com/CliMA/ClimaAtmos.jl/pull/3670).

### Automatically determine diagnostic resolution based on model resolution

If `netcdf_interpolation_num_points` is not provided, `ClimaAtmos` will
determine it automatically by matching approximately the same number of points
as the model grid.

### Change reconstruction of density on cell faces for stretched grids

PR [3584](https://github.com/CliMA/ClimaAtmos.jl/pull/3584) changes the weighted
interpolation of density from centers to faces so that it uses `ᶜJ` and `ᶠJ`,
rather than `ᶜJ` and `ᶠint(ᶜJ)`. As of ClimaCore v0.14.25, `ᶠJ` is no longer
equivalent to `ᶠint(ᶜJ)` for stretched grids.

v0.28.5
-------

### Features

### Add EDOnlyEDMFX

PR [3622](https://github.com/CliMA/ClimaAtmos.jl/pull/3622) adds a new
simplified EDMF model that only implements the Eddy-Diffusivity part of the
scheme (not the Mass-Flux).

### Update default configuration to use deep-atmosphere eqns, fix diagnostic bug

PR [3422](https://github.com/CliMA/ClimaAtmos.jl/pull/3422)
Updates the `default_config` to set `deep_atmosphere=true`, and updates the
`rv` relative vorticity diagnostic to store the curl of horizontal velocity.

### Allow different sizes of dust and sea salt for radiation

Added functionality to allow five different size bins of dust and sea salt aerosols
for radiation calculation. This feature requires RRTMGP version v0.20.0 or later.
PR [3555](https://github.com/CliMA/ClimaAtmos.jl/pull/3555)

### Maintenance

### Rmove FriersonDiffusion option

The option `FriersonDiffusion` is removed from `vert_diff` config. Use `DecayWithHeightDiffusion` instead.
PR [3592](https://github.com/CliMA/ClimaAtmos.jl/pull/3592)

v0.28.4
-------

### Development

The `.dev` was deprecated. The two utilities in this folder can be replaced with
more established and better developed tools:

- instead of `clima_format`, use `JuliaFormatter`,
- instead of `up_deps`, use `PkgDevTools`.
See the [documentation](https://clima.github.io/ClimaAtmos.jl/dev/contributor_guide/#Formatting) for more information.

`ClimaAtmos` now only support equilibrium moisture + 0-moment microphysics and
nonequilibrium + 1-moment microphysics (No precipitation is still supported too).
PR [3557](https://github.com/CliMA/ClimaAtmos.jl/pull/3557)

### File Logging

`ClimaAtmos` now supports logging to stdout and file simultaneously using
`ClimaComms.FileLogger`. To enable, set the configuration with `log_to_file = false`.
See [ClimaComms documentation](https://clima.github.io/ClimaComms.jl/dev/logging/)
 for more background on logging.

v0.28.3
-------

### Read CO2 from file

`ClimaAtmos` now support using data from the Mauna Loa CO2 measurements to set
CO2 concentration. This is currently only relevant for radiation transfer with
RRTGMP.

### Maintenance

### Remove override_precip_timescale config

![][badge-🔥behavioralΔ] The override_precip_timescale config has been removed.
To recover the previous behavior, set `precipitation_timescale` to `dt` in the
toml. PR [3534](https://github.com/CliMA/ClimaAtmos.jl/pull/3534)

v0.28.2
-------

### Features

### Add van Leer class operator

Added a new vertical transport option `vanleer_limiter` (for tracer and energy
variables) which uses methods described in Lin et al. (1994) to apply
slope-limited upwinding. Adds operator

### Read initial conditions from NetCDF files

Added functionality to allow initial conditions to be overwritten by
interpolated NetCDF datasets.

To use this feature from the YAML interface, just pass the path of the file.
We expect the file to contain the following variables:

- `p`, for pressure,
- `t`, for temperature,
- `q`, for humidity,
- `u, v, w`, for velocity,
- `cswc, crwc` for snow and rain water content (for 1 moment microphysics).

For example, to use the DYAMONDSummer initial condition, set

```
initial_condition: "artifact\"DYAMONDSummer\"/DYAMOND_SUMMER_ICS_p98deg.nc"
```

in your configuration file.

### Write diagnostics to text files

Added functionality to write diagnostics in DictWriter to text files.
This is useful for outputting scalar diagnostics, such as total mass of
the atmosphere. PR [3476](https://github.com/CliMA/ClimaAtmos.jl/pull/3476)

v0.28.0
-------

v0.27.9
-------

### Features

### New option for vertical diffusion

When `vert_diff` is set to `DecayWithHeightDiffusion`, diffusion decays
exponentially with height.
PR [3475](https://github.com/CliMA/ClimaAtmos.jl/pull/3475)

v0.27.8
-------

### Features

### New option for prescribing clouds in radiation

When `prescribe_clouds_in_radiation` is set to true, clouds in radiation
is prescribed from a file (monthly cloud properties in 2010 from ERA5).
PR [3405](https://github.com/CliMA/ClimaAtmos.jl/pull/3405)

### ETOPO2022 60arc-second topography dataset

- Update artifacts to use 60arc-second ETOPO2022 ice-surface topography
  dataset. Update surface smoothing functions to rely only on spectral
  Laplacian operations. Update raw-topo gravity wave parameterization
  dataset. Update interfaces in `make_hybrid_spaces` to support new
  inputs using `SpaceVaryingInput` utility. Include a simple example
  to generate spectra from scalar variables.
  PR [3378](https://github.com/CliMA/ClimaAtmos.jl/pull/3378)

v0.27.7
-------

### Features

### Reproducible restarts for simulations with clouds with RRTMGP

- Reset the RNG seed before calling RRTGMP to a known value (the iteration number).
  When modeling cloud optics, RRTGMP uses a random number generator. Resetting
  the seed every time RRTGMP is called to a deterministic value ensures that the
  simulation is fully reproducible and can be restarted in a reproducible way.
  Disable this option when running production runs.

  Note: Setting this option to `true` is behavior-changing.
  PR [3382](https://github.com/CliMA/ClimaAtmos.jl/pull/3382)

### ![][badge-🐛bugfix] Bug fixes

- Update RRTMGP to v0.19.1, which fixes the sea salt aerosol lookup table.
  Sea salt aerosol is added to the target amip config.
  PR [3374](https://github.com/CliMA/ClimaAtmos.jl/pull/3374)

- Fixed radiation diagnostics conflicting with each other. Prior to this change,
  adding multiple diagnostics associated to the same variable would lead to
  incorrect results when the more diagnostics were output at the same time. PR
  [3365](https://github.com/CliMA/ClimaAtmos.jl/pull/3365)

- ClimaAtmos no longer fails when reading restart files generated with versions
  of ClimaAtmos prior to `0.27.6`. PR
  [3388](https://github.com/CliMA/ClimaAtmos.jl/pull/3388)

v0.27.6
-------

### Features

### Ozone model is now a dispatchable type

The `prescribe_ozone` flag was turned into a type, allowing for prescribing
arbitrary ozone concentrations. The two types that are currently implemented are
`IdealizedOzone` (implementing a static profile from Wing 2018), and
`PrescribedOzone` (reading from CMIP6 forcing files).

### Aerosol and ozone data can now be automatically downloaded

Prescribed aerosol and ozone concentrations require external files. Now, a
low-resolution version of such files is automatically downloaded when a
higher-resolution version is not available. Please, refer to ClimaArtifacts for
more information.

### ![][badge-🐛bugfix] Bug fixes

- Fixed incorrect time/date conversion in diagnostics when restarting a
  simulation. PR [3287](https://github.com/CliMA/ClimaAtmos.jl/pull/3287)

- ![][badge-🔥behavioralΔ] Switch to hyperbolic tangent grid stretching,
  which only requires z_elem and dz_bottom.
  PR [3260](https://github.com/CliMA/ClimaAtmos.jl/pull/3260)

- Fixed restarts with radiation and idealized ozone.

v0.27.5
-------

- Update RRTMGP and allow multiple aerosols for radiation.
  Note: Don't use sea salt as there is an issue with the lookup
  table. PR [#3264](https://github.com/CliMA/ClimaAtmos.jl/pull/3264)

v0.27.4
-------

- Add artifact decoding from YAML
  PR [#3256](https://github.com/CliMA/ClimaAtmos.jl/pull/3256)

v0.27.3
-------

- Add support for monthly calendar diagnostics
  PR [#3235](https://github.com/CliMA/ClimaAtmos.jl/pull/3241)
- Use period filling interpolation for aerosol time series
  PR [#3246] (<https://github.com/CliMA/ClimaAtmos.jl/pull/3246>)
- Add prescribe time and spatially varying ozone
  PR [#3241](https://github.com/CliMA/ClimaAtmos.jl/pull/3241)

v0.27.2
-------

- Use new aerosol artifact and change start date
  PR [#3216](https://github.com/CliMA/ClimaAtmos.jl/pull/3216)
- Add a gpu scaling job with diagnostics
  PR [#2852](https://github.com/CliMA/ClimaAtmos.jl/pull/2852)

v0.27.1
-------

- Allow different aerosol types for radiation.
  PR [#3180](https://github.com/CliMA/ClimaAtmos.jl/pull/3180)
- ![][badge-🔥behavioralΔ] Switch from `Dierckz` to `Interpolations`. `Interpolations`
  is type-stable and GPU compatible. The order of interpolation has decreased to first.
  PR [#3169](https://github.com/CliMA/ClimaAtmos.jl/pull/3169)

v0.27.0
-------

- ![][badge-💥breaking] Change `radiation_model` in the radiation cache to `rrtmgp_model`.
  PR [#3167](https://github.com/CliMA/ClimaAtmos.jl/pull/3167)
- ![][badge-💥breaking] Change the `idealized_insolation` argument to `insolation`,
  and add RCEMIP insolation. PR [#3150](https://github.com/CliMA/ClimaAtmos.jl/pull/3150)
- Add lookup table for aerosols
  PR [#3156](https://github.com/CliMA/ClimaAtmos.jl/pull/3156)

v0.26.3
-------

- Add ClimaCoupler downstream test.
  PR [#3152](https://github.com/CliMA/ClimaAtmos.jl/pull/3152)
- Add an option to use aerosol radiation. This is not fully working yet.
  PR [#3147](https://github.com/CliMA/ClimaAtmos.jl/pull/3147)
- Update to RRTMGP v0.17.0.
  PR [#3131](https://github.com/CliMA/ClimaAtmos.jl/pull/3131)
- Add diagnostic edmf cloud scheme.
  PR [#3126](https://github.com/CliMA/ClimaAtmos.jl/pull/3126)

v0.26.2
-------

- Limit temperature input to RRTMGP within the lookup table range.
  PR [#3124](https://github.com/CliMA/ClimaAtmos.jl/pull/3124)

v0.26.1
-------

- Updated RRTMGP compat from 0.15 to 0.16
  PR [#3114](https://github.com/CliMA/ClimaAtmos.jl/pull/3114)
- ![][badge-🔥behavioralΔ] Removed the filter for shortwave radiative fluxes.
  PR [#3099](https://github.com/CliMA/ClimaAtmos.jl/pull/3099).

v0.26.0
-------

- ![][badge-💥breaking] Add precipitation fluxes to 1M microphysics output.
  Rename col_integrated_rain (and snow) to surface_rain_flux (and snow)
  PR [#3084](https://github.com/CliMA/ClimaAtmos.jl/pull/3084).

v0.25.0
-------

- ![][badge-💥breaking] Remove reference state from the dycore and the
  relevant config. PR [#3074](https://github.com/CliMA/ClimaAtmos.jl/pull/3074).
- Make prognostic and diagnostic EDMF work with 1-moment microphysics on GPU
  PR [#3070](https://github.com/CliMA/ClimaAtmos.jl/pull/3070)
- Add precipitation heating terms for 1-moment microphysics
  PR [#3050](https://github.com/CliMA/ClimaAtmos.jl/pull/3050)

v0.24.2
-------

- ![][badge-🔥behavioralΔ] Fixed incorrect surface fluxes for uh. PR [#3064]
  (<https://github.com/CliMA/ClimaAtmos.jl/pull/3064>).

v0.24.1
-------

v0.24.0
-------

- ![][badge-💥breaking]. CPU/GPU runs can now share the same yaml files. The driver now calls `AtmosConfig` via `(; config_file, job_id) = ClimaAtmos.commandline_kwargs(); config = ClimaAtmos.AtmosConfig(config_file; job_id)`, which recovers the original behavior. PR [#2994](https://github.com/CliMA/ClimaAtmos.jl/pull/2994), issue [#2651](https://github.com/CliMA/ClimaAtmos.jl/issues/2651).
- Move config files for gpu jobs on ci to config/model_configs/.
  PR [#2948](https://github.com/CliMA/ClimaAtmos.jl/pull/2948).

v0.23.0
-------

- ![][badge-✨feature/enhancement]![][badge-💥breaking]. Use
  [ClimaUtilities](https://github.com/CliMA/ClimaUtilities.jl) for
  `TimeVaryingInputs` to read in prescribed aerosol mass concentrations. This PR
  is considered breaking because it changes `AtmosCache` adding a new field,
  `tracers`. PR [#2815](https://github.com/CliMA/ClimaAtmos.jl/pull/2815).

- ![][badge-✨feature/enhancement]![][badge-💥breaking]. Use
    [ClimaUtilities](https://github.com/CliMA/ClimaUtilities.jl) for
    `OutputPathGenerator` to handle where the output of a simulation should be
    saved. Previously, the output was saved to a folder named `$job_id`. Now, it
    is saved to `$job_id/output-active`, where `output-active` is a link that
    points to `$job_id/output-XXXX`, with `XXXX` a counter that increases ever
    time a simulation is run with this output directory. PR
    [#2606](https://github.com/CliMA/ClimaAtmos.jl/pull/2606).

v0.22.1
-------

- ![][badge-🚀performance] Reduced the number of allocations in the NetCDF
  writer. PRs [#2772](https://github.com/CliMA/ClimaAtmos.jl/pull/2772),
  [#2773](https://github.com/CliMA/ClimaAtmos.jl/pull/2773).
- Added a new script, `perf/benchmark_netcdf_io.jl` to test IO performance for
  the NetCDF writer. PR [#2773](https://github.com/CliMA/ClimaAtmos.jl/pull/2773).

<!--

Contributors are welcome to begin the description of changelog items with badge(s) below. Here is a brief description of when to use badges for a particular pull request / set of changes:

 - 🔥behavioralΔ - behavioral changes. For example: a new model is used, yielding more accurate results.
 - 🤖precisionΔ - machine-precision changes. For example, swapping the order of summed arguments can result in machine-precision changes.
 - 💥breaking - breaking changes. For example: removing deprecated functions/types, removing support for functionality, API changes.
 - 🚀performance - performance improvements. For example: improving type inference, reducing allocations, or code hoisting.
 - ✨feature - new feature added. For example: adding support for a cubed-sphere grid
 - 🐛bugfix - bugfix. For example: fixing incorrect logic, resulting in incorrect results, or fixing code that otherwise might give a `MethodError`.

-->

[badge-🔥behavioralΔ]: https://img.shields.io/badge/🔥behavioralΔ-orange.svg
[badge-💥breaking]: https://img.shields.io/badge/💥BREAKING-red.svg
[badge-🚀performance]: https://img.shields.io/badge/🚀performance-green.svg
[badge-✨feature/enhancement]: https://img.shields.io/badge/feature/enhancement-blue.svg
[badge-🐛bugfix]: https://img.shields.io/badge/🐛bugfix-purple.svg

# Implicit Solver

This page documents the solve at the heart of the timestepping split introduced
in [Discretization and Operators](discretization.md): the vertical acoustic–gravity
wave-core terms of the [governing equations](equations.md) are treated
implicitly inside ARK (`T_imp`), while vertical scalar transport and column
physics run sequentially afterward in `step_post_ark_physics!`.

## The implicit equation

The tendency ``T(Y) = \partial Y / \partial t`` is split into an implicit
(fast) and an explicit (slow) part,

```math
T(Y) = T_{imp}(Y) + T_{exp}(Y).
```

An implicit step starts from a state ``Y_{prev}``, assembled by the timestepper
from the explicit stages, and looks for a state ``Y`` that satisfies

```math
Y = Y_{prev} + \Delta t \, T_{imp}(Y).
```

Equivalently, ``Y`` is a root of the residual

```math
R(Y) = Y_{prev} + \Delta t \, T_{imp}(Y) - Y.
```

A higher-order Runge–Kutta scheme takes several stages per step, and the
coefficient multiplying the tendency in stage ``i`` is ``\Delta t \gamma_i``
rather than ``\Delta t``, where ``\gamma_i`` is the diagonal implicit
coefficient of the tableau. Everything below carries over with ``\Delta t``
replaced by ``\Delta t \gamma_i``; in the code this product is the argument
`dtγ`.

The root is found with Newton's method. Because ``Y_{prev}`` does not depend on
``Y``, the derivative of the residual is

```math
R'(Y) = \Delta t \, \frac{\partial T_{imp}}{\partial Y} - I .
```

Starting from ``Y[0] = Y_{prev}``, each Newton iteration evaluates the residual
and its derivative, solves the linear system

```math
R'(Y[k]) \, \Delta Y[k] = R(Y[k]) ,
```

and updates ``Y[k+1] = Y[k] - \Delta Y[k]``. The update follows from the
linearization ``R(Y - \Delta Y) \approx R(Y) - R'(Y) \Delta Y``, set to zero.

A single iteration is taken, so ``Y[1]`` is the solution of the implicit step.
The Jacobian is updated at the start of each stage and the linear system is
solved directly (`wave_core_newtons_method`). The stage equation holds only the
wave core, whose Jacobian is exact, so one iteration with a stage-entry
Jacobian solves it, and the stage-entry Jacobian is what the post-ARK transport
step undoes (see below).

The ARK implicit stage solves only the vertical acoustic-gravity wave core
(`implicit_tendency!`): resolved continuity, central energy transport plus
pressure work, central water transport, Exner pressure gradient, buoyancy, and
Rayleigh sponge damping. `initialize_implicit_stage_problem!` (`initialize_imp!`) records the stage-entry
`e_tot - Φ` on faces before each implicit solve
(`record_implicit_stage_entry_energy!`), and `implicit_tendency!` records it on
stages whose implicit tendency is evaluated explicitly; after the full ARK step
completes, the `ClimaTimeSteppers.LieTrotterGodunov` split step invokes
`post_ark_step!` (`step_post_ark_physics!`) over the realized step ``\Delta t``,
followed by `OperatorSplitFunction`'s end-of-step `dss!`, `constrain_state!`,
and `finish_post_ark_step!` (`set_end_of_step_precomputed_quantities!`). See
[Discretization and Operators](discretization.md).

## Post-ARK Lie-split column physics

Upwind and flux-limited vertical scalar transport is omitted from the ARK Newton
residual so that [`ManualSparseJacobian`](@ref ClimaAtmos.ManualSparseJacobian)
stays central, linear in velocity, and exact under `BlockArrowheadSolve` in a
single Newton iteration (`wave_core_newtons_method`). Placing upwind fluxes only
in the residual breaks Jacobian consistency and loses positivity and stability
at large vertical Courant numbers, while exact per-stage IMEX upwind solves
still violate unconditional positivity on higher-order tableaus (`ARS222`,
`ARS343`, `SSP333`) and make the active-scalar `u₃` Schur complement dense
(differentiating upwind fluxes with respect to the advected scalar turns the
scalar diagonal blocks tridiagonal, so their inverses fill in the `u₃` Schur
complement). A
single post-ARK column M-matrix and Zalesak FCT solve guarantees unconditional
positivity and monotonicity for every vertical Courant number ``C_z > 0``.

The central scalar transport of the ARK stages cannot stand on its own either.
The wave-core Jacobian keeps `-I` on the scalar diagonal, without the scalar
advection, so the single Newton iteration evaluates that transport at the
stage-entry state: for the advected scalars each stage is a forward-Euler step
of central advection, which amplifies every resolved mode at any time step.
The post-ARK step therefore always removes the stage transport and replaces
it, and `grid_mean_upwinding` selects only how (`first_order`, `third_order`,
or `vanleer_limiter`). The EDMF draft equations can use centered advection
(`edmfx_upwinding: none`) because they solve it with backward Euler, which
damps every mode.

Each realized ARK or Rosenbrock step ``\Delta t`` is followed by a Lie-split
post-step sequence in `post_step_physics.jl`:

 1. **Vertical scalar transport (`step_vertical_scalar_transport!`).**
    Reconstructs the step-mean vertical mass flux ``\tilde{F}`` from the
    step-integrated implicit density tendency ``D`` as the top-down column
    integral of ``D - \alpha \rho`` with
    ``\alpha = \sum_k J_k D_k / \sum_k J_k \rho_k``, so that ``\tilde{F}``
    vanishes at the surface and at the model top and, built from tendencies of
    DSSed stage states, is continuous across elements. For IMEX ARK methods,
    ``D = \sum_s b_{\mathrm{imp},s} \, T_{\mathrm{imp},s}^{\rho}``; Rosenbrock
    solvers (`SSPKnoth`, etc.) are supported under `LieTrotterGodunov` via the
    exact step-integrated reconstruction
    ``D_{\mathrm{imp}} = \sum_i b_i f_{\mathrm{imp}}(U_i) + J_W k_b`` on 1D
    columns and unlimited 2D/3D grids (`ClimaTimeSteppers`'s Rosenbrock solver
    does not apply horizontal tracer limiters). The step removes the central
    stage transport of ``e_{tot} - \Phi``, ``q_t``, and condensates, then
    advances grid-mean scalars over ``\Delta t`` with one implicit donor-cell
    M-matrix per column (`grid_mean_upwinding`: `first_order`, `third_order`, or
    `vanleer_limiter` via independent per-species Zalesak FCT on
    ``e_{tot} - \Phi``, ``\rho q_v = \rho q_t - \sum_c \rho q_c``, and each
    condensate ``\rho q_c`` with ``\rho q_t = \rho q_v + \sum_c \rho q_c``).

    `PrognosticEDMFX` draft states (`sgsʲs`) stay unchanged here and evolve in
    `step_column_physics!`. Under single-draft `PrognosticEDMFX` with
    `edmfx_sgs_mass_flux: true`, this step rewinds ``\rho`` to
    ``\rho^0 = \max(10^{-3}\rho^{n+1},\, \rho^{n+1} + \Delta t \, D^c[\tilde{F}])``,
    with the ``10^{-3}\rho`` non-conservative crash guard binding only if
    vertical divergence would remove over 99.9% of a cell's mass in one step,
    leaving prognostic `ρtke` and
    non-draft tracers at ``\rho^0`` as well, and passes ``\tilde{F}`` to the
    column two-stream sweep, which advances draft scalars, grid-mean scalars,
    and non-draft tracers together on every substep at consistent density (see
    [Discretization and Time Stepping](prophet_numerics.md)). The stage
    tendencies of ``q_t`` and the condensates are subtracted in full; the stage
    transport of ``e_{tot} - \Phi`` is rebuilt from the stage mass flux and the
    face energy recorded at stage entry, which matches the stage transport
    because the single Newton iteration evaluates `ManualSparseJacobian` at
    stage entry.

 2. **Precomputed cache refresh (`set_precomputed_quantities!`).** Updates
    thermodynamics, surface conditions, closures, and face diffusivities for
    the state produced by step 1.

 3. **Column physics (`step_column_physics!`).**

      + Under `PrognosticEDMFX`, subcycles at
        ``\Delta t_{\mathrm{sub}} = \Delta t / n_{\mathrm{sub}}`` with
        ``n_{\mathrm{sub}} = \max(1, \lceil \Delta t / \Delta t_{\max} \rceil)``
        and ``\Delta t_{\max}`` the config key `dt_physics_substep` (`90secs` by
        default):
        `step_edmf_and_env_turbulence!` (mass-flux updraft scalars consistent
        with ``\hat{\rho}^j`` continuity, followed by the conservative
        grid-mean two-stream transport ``F^1 \hat{\chi}^1 + (\tilde{F} - F^1) \hat{\chi}^0``
        with the environment reconstruction selected by `grid_mean_upwinding`
        and diffusion, each a tridiagonal solve) ``\to`` `step_prognostic_tke!`
        ``\to`` `_step_slab_ocean_turbulent!` ``\to``
        `repair_column_water_conservatively!` (when `column_water_repair` is
        enabled) ``\to``
        `enforce_edmf_updraft_constraints!` (with `edmfx_filter: true`). For
        moist models, `dt_microphysics_substep` (`180secs` by default) groups
        up to ``s = \text{microphysics\_substep\_stride}`` turbulence substeps
        into each of ``K`` intervals with durations ``h_1, \dots, h_K``. The
        last interval may be shorter. `null` gives one interval per substep;
        `Inf` gives one interval per time step.

        `column_physics_splitting` sets the schedule of the
        microphysics-sedimentation calls. With `"strang"`
        (`StrangColumnSplitting()`, the default), a call over ``h_1 / 2``
        precedes the first turbulence substep, a call over
        ``(h_j + h_{j+1}) / 2`` follows interval ``j < K``, and a call over
        ``h_K / 2`` follows the last substep (``K + 1`` calls). With `"lie"`
        (`LieColumnSplitting()`), a call over ``h_j`` follows interval ``j``
        (``K`` calls). Each call refreshes thermodynamics and cloud fraction
        (`refresh_pre_microphysics_thermo!`) and runs
        `step_coupled_microphysics_sedimentation!` ``\to``
        `_step_slab_ocean_precipitation!` ``\to``
        `repair_column_water_conservatively!`. The Strang opening follows
        water repair and updraft filtering; closures refresh before the first
        turbulence substep. With backward Euler subsolves, the step is
        first-order accurate in time under either schedule. Both schedules use
        `LieTrotterGodunov` between dynamics and column physics.

        Under either schedule, the 1-moment implicit updraft solve couples
        cloud formation, autoconversion, liquid–rain and ice–snow accretion,
        liquid freezing, and precipitation–vapor exchange to transport.
        The updraft microphysics sweep skips these processes. Cloud ice melt
        and liquid–snow and ice–rain collisions remain in the sweep to share
        its melt-energy bound. With a finite `max_latent_heating_rate`, the
        solve couples cloud formation only, and the sweep handles the other
        sources together so the limit applies to their combined heating. The
        same holds for centered updraft transport, because the active set of
        the threshold autoconversion requires a monotone transport matrix.

        Between substeps, the state constraints are applied
        (`enforce_physical_constraints!`) and thermodynamics, the slab surface
        temperature, column-local closures, and face diffusivities are refreshed
        (`refresh_closures_between_substeps!`). Surface conditions keep their
        start-of-step values across substeps, and surface precipitation,
        momentum stress, moisture, and enthalpy fluxes are averaged across
        substeps (time-weighted for precipitation).

      + For all other turbulence configurations, runs a single pass over ``\Delta t``:
        `step_vertical_diffusion_and_surface!` ``\to`` `step_prognostic_tke!`
        ``\to`` `_step_slab_ocean_turbulent!` ``\to``
        `repair_column_water_conservatively!` (when `column_water_repair` is
        enabled) ``\to``
        `refresh_pre_microphysics_thermo!` ``\to``, for moist models,
        `step_coupled_microphysics_sedimentation!` ``\to``
        `_step_slab_ocean_precipitation!` ``\to``
        `repair_column_water_conservatively!`.

      + Across both paths, `refresh_pre_microphysics_thermo!` and
        `refresh_closures_between_substeps!` reuse the DSSed horizontal-gradient
        invariants of the geometric SGS variance stored by
        `set_precomputed_quantities!` in step 2 so `step_column_physics!`
        remains column-local with no mid-step horizontal gradients or MPI halo
        exchanges.

 4. **Finalization (`OperatorSplitFunction` / `finish_post_ark_step!`).** Runs
    `dss!`, `constrain_state!`, and `set_end_of_step_precomputed_quantities!`.

Because the wave-core ARK step and the post-ARK column operators are composed
sequentially as a Lie splitting, the coupled step is first-order accurate in
time across the split.

## Jacobian algorithms

The matrix ``\partial R / \partial Y`` is held in a
[`ClimaAtmos.Jacobian`](@ref), and the method used to fill it and to solve its
linear system is a [`ClimaAtmos.JacobianAlgorithm`](@ref), namely
[`ClimaAtmos.ManualSparseJacobian`](@ref), whose entries are analytically
derived derivatives. The matrix is refreshed once per stage.

### Manual differentiation

Assumptions about the physical significance of each block in the Jacobian (see
[Yatunin2026](@cite), Appendix F) give a sparse matrix structure that admits an
efficient linear solver. The time and memory needed to build the matrix, and the
time needed to solve with it, then all scale linearly with the number ``N`` of
values in a column's state vector.

The [`ClimaAtmos.ManualSparseJacobian`](@ref) fills the wave-core Jacobian
blocks analytically (`advection_jacobian_blocks`, plus optional topography
metric couplings) and places `-I` identity diagonal blocks on every remaining
scalar, SGS, and surface variable. With `EquilibriumMicrophysics0M`, the
pressure derivatives blend the frozen derivative and the saturated derivative by
a cloud-saturated weight ``f \in [0, 1]``, giving
``x_{\mathrm{eff}} = (1 - f) x_{\mathrm{frozen}} + f x_{\mathrm{sat}}``
(computed by `_compute_moist_wave_jacobian_scratch!`). Eliminating all
non-`(uₕ, u₃)` blocks produces an exact Schur complement onto `f.u₃`, solved
directly with `MatrixFields.BlockArrowheadSolve`.

## Where this is implemented

| Concept                       | Source                                                                                                                                                                              |
|:----------------------------- |:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Implicit tendency             | [src/prognostic_equations/implicit/implicit_tendency.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/implicit_tendency.jl)                   |
| Moist 0M pressure derivatives | [src/prognostic_equations/implicit/moist_pressure_derivatives.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/moist_pressure_derivatives.jl) |
| Post-ARK split driver         | [src/prognostic_equations/post_step_physics.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/post_step_physics.jl)                                     |
| Jacobian wrapper and types    | [src/prognostic_equations/implicit/jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/jacobian.jl)                                     |
| Manual sparse algorithm       | [src/prognostic_equations/implicit/manual_sparse_jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/manual_sparse_jacobian.jl)         |
| Timestepper interface         | [ClimaTimeSteppers.jl](https://clima.github.io/ClimaTimeSteppers.jl/stable/)                                                                                                        |

The tendency split itself is described in
[Discretization and Operators](discretization.md), and the representation of
time in [Integer Time (ITime)](itime.md). The configuration keys named above are
listed in [Configuration Options](configuration_options.md).

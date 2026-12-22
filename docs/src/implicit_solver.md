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
from earlier stages, and looks for a state ``Y`` that satisfies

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

The residual derivative is

```math
R'(Y) = \Delta t \, \frac{\partial T_{imp}}{\partial Y} - I .
```

`wave_core_newtons_method` takes one modified Newton step from the stage-entry
state ``Y[0] = Y_{prev}``. It builds an approximation ``W \approx R'(Y[0])``
and computes

```math
W \, \Delta Y = R(Y[0]), \qquad Y[1] = Y[0] - \Delta Y .
```

The minus sign follows from ``R(Y - \Delta Y) \approx R(Y) - W\Delta Y``.
The column solver solves the reduced linear system directly. The resulting
stage state need not be a root of the nonlinear residual.

The ARK implicit stage solves only the vertical acoustic-gravity wave core
(`implicit_tendency!`): resolved continuity, central energy transport plus
pressure work, central water transport, Exner pressure gradient, buoyancy, and
Rayleigh sponge damping. `initialize_implicit_stage_problem!` advances the
stage index. For the default block solver, `refresh_implicit_stage_cache!`
records the stage data for energy reconstruction after updating pressure and
velocity. `implicit_tendency!` records the data for explicit-diagonal stages.
After the ARK step, `ClimaTimeSteppers.LieTrotterGodunov` invokes
`post_ark_step!` (`step_post_ark_physics!`) over the realized step ``\Delta t``,
followed by `OperatorSplitFunction`'s end-of-step `dss!`, `constrain_state!`,
and `finish_post_ark_step!` (`set_end_of_step_precomputed_quantities!`). See
[Discretization and Operators](discretization.md).

## Post-ARK Lie-split column physics

The residual uses central fluxes. The default Jacobian approximation uses
upwind scalar derivatives to damp fast vertical advection within a stage.
`ManualSparseJacobian` omits those derivatives, leaving the scalar mode
explicit in the single Newton update.

Neither stage solve guarantees monotone transport over a complete ARK step.
The post-ARK step replaces the stage scalar transport using the mass flux
realized by the dynamics. `grid_mean_upwinding` selects the replacement
(`first_order`, `third_order`, or `vanleer_limiter`).

Each realized ARK or Rosenbrock step ``\Delta t`` is followed by a Lie-split
post-step sequence in `post_step_physics.jl`:

 1. **Vertical scalar transport (`step_vertical_scalar_transport!`).**
    Reconstructs the step-mean vertical mass flux ``\tilde{F}`` from the
    step-mean implicit density tendency ``D`` as the top-down column
    integral of ``D - \alpha \rho`` with
    ``\alpha = \sum_k J_k D_k / \sum_k J_k \rho_k``, so that ``\tilde{F}``
    vanishes at the surface and at the model top and, built from tendencies of
    DSSed stage states, is continuous across elements. For IMEX ARK methods,
    ``D = \sum_s b_{\mathrm{imp},s} \, T_{\mathrm{imp},s}^{\rho}``; Rosenbrock
    solvers (`SSPKnoth`, etc.) are supported under `LieTrotterGodunov` via the
    step-mean reconstruction
    ``D_{\mathrm{imp}} = \sum_i b_i f_{\mathrm{imp}}(U_i) + J_W k_b`` on 1D
    columns and unlimited 2D/3D grids (`ClimaTimeSteppers`'s Rosenbrock solver
    does not apply horizontal tracer limiters).

    The step subtracts the full water and condensate increments. The block
    solver also subtracts the full energy increment and restores pressure
    work and geopotential transport. The manual solver removes only advection
    using the specific internal plus kinetic energy recorded at stage entry.
    Unless the EDMF sweep handles transport (see below), the step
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
    [Discretization and Time Stepping](prophet_numerics.md)).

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

The approximation ``W`` to ``\partial R / \partial Y`` is held in a
[`ClimaAtmos.Jacobian`](@ref), and the method used to fill it and to solve its
linear system is a [`ClimaAtmos.JacobianAlgorithm`](@ref): either
[`ClimaAtmos.BlockTridiagonalJacobian`](@ref) (the default) or
[`ClimaAtmos.ManualSparseJacobian`](@ref). The matrix is refreshed once per
stage.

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

### Coupled block-tridiagonal Jacobian

`jacobian_algorithm: "block_tridiagonal"` (the default; or
`AtmosNumerics(; jacobian_algorithm = :block_tridiagonal)`) uses
[`ClimaAtmos.BlockTridiagonalJacobian`](@ref), which replaces the `-I` scalar
diagonals of [`ClimaAtmos.ManualSparseJacobian`](@ref) with
a tridiagonal block ``-P_t``. For stage duration ``\tau = \Delta t a_{ii}``,
``P_t`` is the identity plus the flux divergence of volume-weighted increments
``J_c \delta\psi`` upwinded along ``\tau u^3``. Negative diagonal coefficients
reverse the donor. This does not change the time representation: `ITime`
requires stage times within the step, so `IMKG343a` (negative second stage
time) requires a floating-point time integrator.

Density, total energy, total water, and sedimenting condensates all share
``P_t``, preserving constant
specific ratios (``\delta(\rho\chi) = \chi_0 \delta\rho``) inside every ARK
stage as well as linear combinations such as energy minus a constant reference
energy times water mass.
Pressure derivatives remain in the vertical momentum row. Rosenbrock
methods automatically select [`ClimaAtmos.ManualSparseJacobian`](@ref)
(`jacobian_algorithm: "manual_sparse"`) because their flux reconstruction
assumes scalar diagonals of `-I`.

Eliminating the scalar blocks first would introduce their dense inverses
into the vertical velocity equation. Instead, the solver groups each cell
with its upper face:

```math
x_k = (\rho_k, (\rho e_{\mathrm{tot}})_k, [(\rho q_{\mathrm{tot}})_k,]
       u_{3,k+1})^T .
```

Each block row couples only neighboring levels. The lower boundary face is
eliminated separately using the first two entries of the first velocity
column. `MatrixFields.single_field_solve!` solves the resulting system with
``3\times3`` dry or ``4\times4`` moist blocks. ClimaCore selects serial
elimination or parallel cyclic reduction according to the backend and
available shared memory.

Sedimenting condensates share a batched solve with ``P_t``. To preserve
tridiagonal sparsity, only the velocity Schur term approximates the inverse:

```math
\sum_c J_{u,c} P_t^{-1} J_{c,u}
\;\approx\;
\sum_c J_{u,c} \operatorname{Diag}(1/\operatorname{diag} P_t) J_{c,u} .
```

This approximation is exact at zero vertical velocity. The right-hand side
and back substitution use the full tridiagonal inverse.

Upwinding makes ``D P_t D^{-1}``, with ``D = \mathrm{Diag}(J_c)``, a
strictly column-diagonally dominant M-matrix. Its diagonal is at least one,
its off-diagonals are nonpositive, and ``\|D P_t^{-1} D^{-1}\|_1 = 1``.
Zero boundary fluxes give ``J_c^T P_t = J_c^T`` for either donor direction.
These guarantees apply to the scalar block, not the full coupled step.

A central stencil fits the same sparsity and matches the density derivative
at fixed velocity. Under convergence its diagonal
``1 + \tau (u^3_{k+1/2} - u^3_{k-1/2})/2`` can vanish, even if the matrix is
invertible. Both the diagonal inverse in the condensate Schur term and the
unpivoted column solve depend on nonzero pivots. A central scalar block alone
also omits the coupled pressure-work and tracer derivatives, so it does not
make a single Newton update exact.

### Energy reconstruction for the block solver

The stage mass flux includes the upwind density increment. Multiplying it
by the uncorrected entry ratio ``p/\rho`` introduces a pressure-work error
at a moving moisture jump. The block solver subtracts the full stage energy
increment and restores the work and geopotential flux

```math
\sum_i b_i \, \tilde F_i ({}^f\mathrm{interp}(\Phi) + X_i^{(3)}), \qquad
X_i^{(0)} = \frac{{}^f\mathrm{interp}(p_i)}
    {{}^f\mathrm{interp}(\rho_i J_c)/J_f} .
```

Here ``\tilde F_i`` is the mass flux reconstructed from the projected
stage density tendency. At each face, three Jacobi iterations approximate
backward-Euler upwind advection of the specific pressure work:

```math
X_i^{(m+1)} = (1-r_i) X_i^{(0)} + r_i X_{i,\mathrm{up}}^{(m)},\qquad
r_i = \frac{|C_i|}{1+|C_i|}, \quad C_i = \Delta t\,a_{ii}\, u_i^3 .
```

The upstream face lies below for positive ``C_i`` and above for negative
``C_i``. Each iterate is a convex combination, and explicit-diagonal stages
retain the entry ratio. Three sweeps capture the small-Courant expansion
through cubic order without a second linear solve. At constant pressure
and uniform velocity, this reduces the error at a moving density jump, but
the term quadratic in the relative density contrast remains at first order
in the Courant number. The predictor does not solve the pressure equation.

The face flux vanishes at both boundaries, so its divergence conserves
column energy. Over terrain the entry pressure and contravariant velocity
can differ between duplicate nodes. One weighted DSS of the reconstructed
energy restores continuity while preserving the global integral.

## Where this is implemented

| Concept                       | Source                                                                                                                                                                              |
|:----------------------------- |:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Implicit tendency             | [src/prognostic_equations/implicit/implicit_tendency.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/implicit_tendency.jl)                   |
| Moist 0M pressure derivatives | [src/prognostic_equations/implicit/moist_pressure_derivatives.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/moist_pressure_derivatives.jl) |
| Post-ARK split driver         | [src/prognostic_equations/post_step_physics.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/post_step_physics.jl)                                     |
| Jacobian wrapper and types    | [src/prognostic_equations/implicit/jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/jacobian.jl)                                     |
| Manual sparse algorithm       | [src/prognostic_equations/implicit/manual_sparse_jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/manual_sparse_jacobian.jl)         |
| Block-tridiagonal Jacobian    | [src/prognostic_equations/implicit/block_tridiagonal_jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/block_tridiagonal_jacobian.jl) |
| Timestepper interface         | [ClimaTimeSteppers.jl](https://clima.github.io/ClimaTimeSteppers.jl/stable/)                                                                                                        |

The tendency split itself is described in
[Discretization and Operators](discretization.md), and the representation of
time in [Integer Time (ITime)](itime.md). The configuration keys named above are
listed in [Configuration Options](configuration_options.md).

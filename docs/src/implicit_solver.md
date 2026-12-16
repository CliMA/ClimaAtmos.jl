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

By default, a single iteration is taken (`max_newton_iters_ode`), so ``Y[1]`` is
the solution of the implicit step. Iterating to a tolerance instead is available
through `use_newton_rtol` and `newton_rtol`. The linear system is solved
directly by default; setting `use_krylov_method` solves it instead with a
Jacobian-free Krylov method, which forms Jacobian-vector products by finite
differences and uses the Jacobian below as a left preconditioner.

The ARK implicit stage solves only the vertical acoustic-gravity wave core
(`implicit_tendency!`): resolved continuity, central energy transport plus
pressure work, central water transport, Exner pressure gradient, buoyancy, and
Rayleigh sponge damping. Unless `grid_mean_upwinding` is `none`,
`initialize_implicit_stage_problem!` (`initialize_imp!`) records the stage-entry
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
single Newton iteration (`max_newton_iters_ode: 1`). Placing upwind fluxes only
in the residual breaks Jacobian consistency and loses positivity and stability
at large vertical Courant numbers, while exact per-stage IMEX upwind solves
still violate unconditional positivity on higher-order tableaus (`ARS222`,
`ARS343`, `SSP333`) and make the active-scalar `u₃` Schur complement dense
(differentiating upwind fluxes with respect to the advected scalar turns the
scalar diagonal blocks tridiagonal, so their inverses fill in the `u₃` Schur
complement). A
single post-ARK column M-matrix and Zalesak FCT solve guarantees unconditional
positivity and monotonicity for every vertical Courant number ``C_z > 0``.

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
    condensate ``\rho q_c`` with ``\rho q_t = \rho q_v + \sum_c \rho q_c``;
    `none` keeps the central wave-core transport of energy, total water, and
    condensates, transports `ρtke`, number, and rime species with FCT, and
    transports passive tracers with explicit central differences).

    `PrognosticEDMFX` draft states (`sgsʲs`) stay unchanged here and evolve in
    `step_column_physics!`. Under single-draft `PrognosticEDMFX` with
    `edmfx_sgs_mass_flux: true` and `grid_mean_upwinding` other than `none`,
    this step rewinds ``\rho`` to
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
    face energy recorded at stage entry, which matches the stage transport under
    `max_newton_iters_ode: 1` with `ManualSparseJacobian` evaluated at stage
    entry (`update_jacobian_every: solve` or `stage`). With more Newton
    iterations, a step-held Jacobian (`dt`), or automatic differentiation, the
    stage transports energy at a later iterate and the residual difference stays
    in the state as central transport of ``e_{tot} - \Phi``.

 2. **Precomputed cache refresh (`set_precomputed_quantities!`).** Updates
    thermodynamics, surface conditions, closures, and face diffusivities of the
    state step 1 produced, which the column physics holds fixed over its
    (sub)step.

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
        moist models, coupled microphysics and sedimentation run every
        ``s = \text{microphysics\_substep\_stride}`` substeps (and on the last
        substep), set by `dt_microphysics_substep` (`180secs` by default; `null`
        gives ``s = 1``), so each interval has duration at most
        ``\max(\Delta t_{\mathrm{sub}}, \text{dt\_microphysics\_substep})``:
        thermodynamics and cloud-fraction refresh
        (`refresh_pre_microphysics_thermo!`) ``\to``
        `step_coupled_microphysics_sedimentation!` (spanning the accumulated
        substep interval) ``\to`` `_step_slab_ocean_precipitation!` ``\to``
        `repair_column_water_conservatively!`. Between substeps, the state
        constraints are applied (`enforce_physical_constraints!`) and
        thermodynamics, the slab surface temperature, column-local closures,
        and face diffusivities are refreshed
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
linear system is a [`ClimaAtmos.JacobianAlgorithm`](@ref). Three are available:

| Algorithm                                 | Entries from                     | Selected by                                 |
|:----------------------------------------- |:-------------------------------- |:------------------------------------------- |
| [`ClimaAtmos.ManualSparseJacobian`](@ref) | Analytically derived derivatives | default                                     |
| [`ClimaAtmos.AutoSparseJacobian`](@ref)   | Automatic differentiation        | `use_auto_jacobian: true`                   |
| [`ClimaAtmos.AutoDenseJacobian`](@ref)    | Automatic differentiation        | `use_dense_jacobian: true` (takes priority) |

`update_jacobian_every` controls how often the matrix is refreshed — once per
linear solve (`"solve"`, the default), once per stage (`"stage"`), or once per
timestep (`"dt"`).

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

### Automatic differentiation

The alternative is to differentiate the tendency automatically, by replacing
every real number in the prognostic state with a dual number

```math
x^D = x + \hat{x}^1 \varepsilon_1 + \hat{x}^2 \varepsilon_2 + \ldots +
      \hat{x}^n \varepsilon_n ,
```

where ``x`` and ``\hat{x}^i`` are real and the ``\varepsilon_i`` are
infinitesimals satisfying ``\varepsilon_i \varepsilon_j = 0``. Passing
``x + \hat{x} \varepsilon`` to a function ``f`` yields

```math
f(x + \hat{x} \varepsilon) =
f(x) + \frac{\partial f(x)}{\partial x} \hat{x} \varepsilon ,
```

and the same holds componentwise for a vector ``X`` of length ``N`` seeded with
an ``N \times n`` matrix ``\hat{X}``:

```math
f(X + \hat{X} \mathcal{E}) =
f(X) + \frac{\partial f(X)}{\partial X} \hat{X} \mathcal{E} ,
\quad \mathcal{E} = (\varepsilon_1, \ldots, \varepsilon_n)^T .
```

Seeding the state as ``Y^D = Y + P \mathcal{E}`` and passing it to the implicit
tendency gives

```math
T_{imp}^D = T_{imp}(Y^D) =
T_{imp}(Y) + \frac{\partial T_{imp}(Y)}{\partial Y} P \mathcal{E} .
```

The ``\varepsilon`` components of ``T_{imp}^D`` therefore hold the compressed
derivative ``(\partial T_{imp} / \partial Y) P``, not the derivative itself. The
seed matrix ``P`` is chosen so that the individual entries can be recovered from
that product; multiplying by ``\Delta t`` and subtracting ``I`` then gives
``\partial R / \partial Y``. The two algorithms below differ only in the choice
of ``P``.

The tendency is evaluated in two calls: ``p_{imp}(Y)`` computes
the cached quantities that are treated implicitly, and ``T_{imp}(Y, p_{imp})``
computes the tendency from them. Dual numbers propagate through both, so
evaluating ``p_{imp}(Y^D)`` and then ``T_{imp}(Y^D, p_{imp}^D)`` accumulates the
chain rule automatically:

```math
\frac{\partial T_{imp}(Y)}{\partial Y} =
\frac{\partial T_{imp}(Y, p_{imp}(Y))}{\partial Y} +
\frac{\partial T_{imp}(Y, p_{imp}(Y))}{\partial p_{imp}(Y)}
\frac{\partial p_{imp}(Y)}{\partial Y} .
```

The single-argument notation ``\partial T_{imp}(Y)/\partial Y`` used above is
shorthand for this sum.

### Dense automatic differentiation

The simplest choice is ``P = I``, the ``N \times N`` identity, so that
``Y^D_i = Y_i + \varepsilon_i``. The coefficient of ``\varepsilon_j`` in the
``i``-th component of ``T_{imp}^D`` is then the entry in row ``i`` and column
``j`` of ``\partial T_{imp} / \partial Y``, read off directly.

Carrying ``n = N`` dual components at once is expensive to compile and often
slow to run, so [`ClimaAtmos.AutoDenseJacobian`](@ref) splits them into
partitions of ``n < N`` components, with ``n = 32`` by default. Each partition
sets ``P`` to an ``N \times n`` slice of the identity and recovers the
corresponding slice of the derivative matrix; the partitions together give the
full matrix.

Storing ``\partial R / \partial Y`` densely takes time and memory proportional
to ``N^2``. The linear system is solved by
[LU factorization](https://en.wikipedia.org/wiki/LU_decomposition), factorized
and back-substituted in parallel across columns; forming the factors scales as
``N^3`` and applying them as ``N^2``.

This algorithm is a reference rather than a production choice: it treats the
matrix as dense, so it is the standard against which the two sparse algorithms
are checked.

### Sparse automatic differentiation

Introducing sparsity only to avoid the LU factorization would not help much. The
dense matrix could be copied into the sparse structure and inverted with the
linear solver that scales as ``N``, which is faster on CPUs, but the ``N^2``
memory of the dense evaluation would remain — and on GPUs, where memory traffic
dominates, that is what matters.

Making the memory scale linearly with ``N`` requires a smaller seed matrix. With
``P`` an ``N \times c`` column coloring matrix, a binary matrix in which a 1 in
row ``i`` and column ``j`` assigns the derivative column of ``Y_i`` to color
``j``, the compressed product ``(\partial T_{imp} / \partial Y) P`` sums the
columns sharing each color. Two entries ``Y_a`` and ``Y_b`` of the state can
share a color only if ``\partial T_{imp,i} / \partial Y_a`` and
``\partial T_{imp,i} / \partial Y_b`` are never both nonzero in the same row
``i``; the smallest ``c`` for which this holds makes the compression lossless,
and every entry can be recovered exactly.

The requirement can be relaxed: ``Y_a`` and ``Y_b`` may share a color if their
derivatives never have comparable magnitudes. Summing a derivative with one that
is negligible beside it leaves the first essentially unchanged. When the two are
comparable, the sum approximates neither, and they need distinct colors.

Most of the derivatives the `ManualSparseJacobian` ignores are negligibly small
and can safely be left out of the coloring sparsity pattern. Some, though, are
ignored for a different reason and are not small. Derivatives with respect to
`ρ` tend to be much larger than derivatives with respect to `ρe_tot` — adding a
kilogram of air to a cubic meter does more than adding a joule of energy — but
in a simulation, changes of `δρ = 1 kg/m^3` are correspondingly rarer than
changes of `δρe_tot = 1 J/m^3`. The disparity in the perturbations outweighs the
disparity in the derivatives, so those entries can be dropped from the linear
solve even though they are large.

They cannot be dropped from the coloring. Every non-negligible derivative has to
appear in the sparsity pattern used to assign colors, whether or not it is used
in the solve; otherwise it pollutes the entries that share its color. Including
them sometimes requires additional colors and sometimes fits within the
existing ones.

[`ClimaAtmos.AutoSparseJacobian`](@ref) takes its sparsity structure and its
linear solver from a `ManualSparseJacobian`, and colors that structure with
[SparseMatrixColorings.jl](https://github.com/JuliaDiff/SparseMatrixColorings.jl).
Its memory scales as ``N c``, which can still exceed GPU memory when ``c`` is
large, so the ``c`` colors are split into partitions of ``n < c``. On GPUs, the
number of partitions is the smallest for which the result fits, allowing twice
the memory currently free to leave room for garbage collection; on CPUs a single
partition is always used.

To prevent coloring interference, the algorithm supports adding "padding bands"
to the coloring sparsity pattern, covering ignored off-diagonal derivatives. By
default, no bands are added: the only non-constant diagonal block of the
wave-core sparsity pattern is `(ᶠu₃, ᶠu₃)`, and the pattern includes
`(ᶠu₃, ρq_tot)` and the condensate mass blocks `(ᶠu₃, ρq_c)`
(`sedimenting_mass_names`). The option `auto_jacobian_padding_bands` adds a
fixed number of bands to every block.

## Debugging sparse automatic differentiation

Whenever the sparse and dense algorithms disagree on a nonzero entry, an ignored
derivative is almost always the cause.

Setting `debug_jacobian: true` prints block-by-block summary tables comparing
the available algorithms in the first column of the final state. The tables come
from `print_jacobian_summary` in
[post_processing/jacobian_summary.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/post_processing/jacobian_summary.jl),
which [.buildkite/ci_driver.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/.buildkite/ci_driver.jl)
calls after the run; they are skipped when `use_dense_jacobian` is `true`, since
the dense matrix is the reference. Magnitudes are reported per block as an RMS,
both unnormalized and normalized to units of s⁻¹.

If `use_auto_jacobian: true` makes a simulation unstable or inaccurate, work
through the tables as follows.

  - When a block differs between two algorithms, check whether the difference is
    significant, that is, whether its normalized magnitude exceeds ``1/\Delta t``.
  - If the `AutoSparseJacobian` and `ManualSparseJacobian` agree on a block but
    differ significantly from the `AutoDenseJacobian`, add the bands missing
    from that block's sparsity pattern to the `ManualSparseJacobian`; the
    `AutoSparseJacobian` inherits them.
  - If the two automatic algorithms agree but differ significantly from the
    `ManualSparseJacobian`, and the manual value is the more accurate one, find
    the tendency term whose derivative is at fault. Rewrite the term so that it
    differentiates accurately if possible; otherwise add a method for it that
    specializes on dual numbers tagged with [`ClimaAtmos.Jacobian`](@ref),
    overriding what `ForwardDiff.jl` generates.
  - If only the sparse and dense automatic algorithms differ, set
    `auto_jacobian_padding_bands` to a large number and check whether the
    discrepancy disappears.
      + If it does not, the block is missing non-padding bands; add them to the
        `ManualSparseJacobian`.
      + If it does, compare the sparse and dense sparsity patterns across the
        whole row containing this block. Any block or band missing from the
        sparse pattern whose unnormalized magnitude is significant beside this
        block is a candidate. Default padding is `0` for every block
        (`auto_sparse_jacobian.jl`), so permanent fixes belong in
        `ManualSparseJacobian` or an explicit `auto_jacobian_padding_bands`
        setting.

## Where this is implemented

| Concept                       | Source                                                                                                                                                                                                                                                                     |
|:----------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Implicit tendency             | [src/prognostic_equations/implicit/implicit_tendency.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/implicit_tendency.jl)                                                                                                          |
| Moist 0M pressure derivatives | [src/prognostic_equations/implicit/moist_pressure_derivatives.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/moist_pressure_derivatives.jl)                                                                                        |
| Post-ARK split driver         | [src/prognostic_equations/post_step_physics.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/post_step_physics.jl)                                                                                                                            |
| Jacobian wrapper and types    | [src/prognostic_equations/implicit/jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/jacobian.jl)                                                                                                                            |
| Manual sparse algorithm       | [src/prognostic_equations/implicit/manual_sparse_jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/manual_sparse_jacobian.jl)                                                                                                |
| Automatic algorithms          | [auto_dense_jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/auto_dense_jacobian.jl), [auto_sparse_jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/auto_sparse_jacobian.jl) |
| Dual-number support           | [src/prognostic_equations/implicit/autodiff_utils.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/autodiff_utils.jl)                                                                                                                |
| Timestepper interface         | [ClimaTimeSteppers.jl](https://clima.github.io/ClimaTimeSteppers.jl/stable/)                                                                                                                                                                                               |

The tendency split itself is described in
[Discretization and Operators](discretization.md), and the representation of
time in [Integer Time (ITime)](itime.md). The configuration keys named above are
listed in [Configuration Options](configuration_options.md).

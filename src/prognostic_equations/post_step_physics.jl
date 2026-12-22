import ClimaTimeSteppers as CTS
import UnrolledUtilities: unrolled_foreach

"""
    StageOnlyUpdateHandler

`ClimaTimeSteppers.UpdateSignalHandler` that returns `true` on intermediate
stage-ready signals (`EndOfStageSignal`) and `false` at the end of the step
(`EndOfStepSignal`) and on non-stage DSS signals (`WithDSSSignal`).

In `ClimaTimeSteppers`, `EndOfStep <: EndOfStage <: WithDSS <: UpdateSignal`.
Specializing `CTS.needs_update!` on `CTS.EndOfStep` overrides the
`CTS.EndOfStage` method when `EndOfStepSignal` fires at the end of `step_u!`,
avoiding duplicate `constrain_state!` and `set_precomputed_quantities!` calls
before `OperatorSplitFunction` finalizes the post-physics state.
"""
struct StageOnlyUpdateHandler <: CTS.UpdateSignalHandler end

CTS.needs_update!(::StageOnlyUpdateHandler, ::CTS.EndOfStage) = true
CTS.needs_update!(::StageOnlyUpdateHandler, ::CTS.EndOfStep) = false

"""
    PredictorOnlyUpdateHandler

`ClimaTimeSteppers.UpdateSignalHandler` that returns `true` only on the DSS
signal before an implicit stage solve (`WithDSSSignal`), and `false` on
stage-ready (`EndOfStageSignal`) and end-of-step (`EndOfStepSignal`) signals.
"""
struct PredictorOnlyUpdateHandler <: CTS.UpdateSignalHandler end

CTS.needs_update!(::PredictorOnlyUpdateHandler, ::CTS.WithDSS) = true
CTS.needs_update!(::PredictorOnlyUpdateHandler, ::CTS.EndOfStage) = false

"""
    NeverUpdateHandler

`ClimaTimeSteppers.UpdateSignalHandler` without a `needs_update!` method of its
own, for which the fallback method returns `false` on every `UpdateSignal`.
"""
struct NeverUpdateHandler <: CTS.UpdateSignalHandler end

# Wrapper holding a reference to `integrator.cache` in a field named `rc`.
# `ClimaCoupler`'s `Checkpointer.CacheIterator` skips `:rc` fields during cache
# traversal, keeping the RK stage buffers out of coupled checkpoints.
mutable struct IntegratorCacheBox
    rc::Any
end

# Concrete-typed box holding `(stage_index, T_imp[stage_index])` pairs for
# explicit-diagonal implicit stages (`a_imp[i, i] == 0 && b_imp[i] != 0`).
# Naming the field `:rc` keeps `Checkpointer.CacheIterator` from traversing
# RK stage buffers while avoiding dynamic dispatch inside `implicit_tendency!`.
mutable struct ExplicitImpStageRefBox{YT}
    const rc::Vector{Tuple{Int, YT}}
end

# Concrete-typed box holding `integrator.cache.U` so stage-cache trimming
# identifies ARK stage calls without dynamic dispatch, while `:rc` keeps
# `Checkpointer.CacheIterator` from traversing the stage buffer.
mutable struct StageStateRefBox{YT}
    rc::Union{Nothing, YT}
    StageStateRefBox{YT}(rc) where {YT} = new{YT}(rc)
end

"""
    PostStepPhysicsContext

Per-simulation state of the post-ARK vertical transport and column physics,
stored at `p.precomputed.post_step` and accessed through `post_step_context(p)`.
A cache `p` passed to `set_precomputed_quantities!`, the implicit tendency, or
the post-step operators holds one; a hand-built cache constructs it with
`PostStepPhysicsContext()`.

# Fields

  - `in_stage_loop`: `true` while advancing intermediate ARK stages between
    `bind_post_step_integrator!` / `finish_post_ark_step!` and `post_ark_step!`,
    gating stage-cache trimming in `set_precomputed_quantities!`.
  - `stage_imp_idx`: Running index of implicit stages within the current step,
    reset to `0` at initialization and at each `post_ark_step!` call.
  - `stage_dtγ`: Implicit duration `Δt a_imp[i, i]` [s] of the current
    implicit stage, stored by `initialize_implicit_stage_problem!` for the
    work potential of `write_work_potential!` and reset to `0.0` with the
    stage counter.
  - `last_dt`: Realized step length [s] stored by `post_ark_step!` for
    `finish_post_ark_step!` to normalize `RealizedIncrements`, then reset to
    `0.0` at the end of the step so checkpointed caches match freshly built
    caches on restart.
  - `cache_box`: Boxed reference to the dynamics `integrator.cache`, populated
    by `bind_post_step_integrator!` so stage hooks and `post_ark_step!` (which
    receive only `(Y, p, ...)`) can inspect `T_imp` and `tableau`.
  - `stage_state_ref`: Concrete-typed box holding the dynamics cache's `U` so
    stage trimming applies only to ARK stage states and leaves direct cache
    refreshes on `Y` untrimmed.
  - `imp_stage_map`: Tuple mapping 1-based implicit solve counter `k_imp` to the
    tableau stage index `i` with `a_imp[i, i] != 0`.
  - `explicit_imp_stages`: Concrete-typed box of `(i, T_imp[i])` pairs for
    explicit-diagonal stages (`a_imp[i, i] == 0 && b_imp[i] != 0`).
  - `ros_fU_imp_ref`: Concrete-typed box holding `RosenbrockCache.fU_imp` so
    `implicit_tendency!` identifies Rosenbrock stage evaluations without
    dynamic dispatch.
  - `ros_b`: Stage weights `b = mᵀ Γ` of a `RosenbrockAlgorithm` (padded with
    zeros to 8 slots).
  - `ros_γ`: Diagonal entry `Γ[1, 1]` of a `RosenbrockAlgorithm` (0 otherwise).
  - `hook!`: Optional callable `hook!(Y, p, t, Δt, integrator_cache)` invoked
    inside `step_post_ark_physics!`.
  - `increments`: Box holding the `RealizedIncrements` recorder of the realized
    tendency diagnostics, or `nothing` (see `enable_realized_increments!`).
"""
mutable struct PostStepPhysicsContext{H, YT}
    in_stage_loop::Bool
    stage_imp_idx::Int
    stage_dtγ::Float64
    last_dt::Float64
    const cache_box::IntegratorCacheBox
    const stage_state_ref::StageStateRefBox{YT}
    imp_stage_map::NTuple{8, Int}
    const explicit_imp_stages::ExplicitImpStageRefBox{YT}
    const ros_fU_imp_ref::StageStateRefBox{YT}
    ros_b::NTuple{8, Float64}
    ros_γ::Float64
    const hook!::H
    const increments::RealizedIncrementsBox
end

function PostStepPhysicsContext(;
    hook! = Returns(nothing),
    state_type::Type{YT} = Any,
) where {YT}
    return PostStepPhysicsContext{typeof(hook!), YT}(
        false,
        0,
        0.0,
        0.0,
        IntegratorCacheBox(nothing),
        StageStateRefBox{YT}(nothing),
        ntuple(_ -> 0, Val(8)),
        ExplicitImpStageRefBox{YT}(Tuple{Int, YT}[]),
        StageStateRefBox{YT}(nothing),
        ntuple(_ -> 0.0, Val(8)),
        0.0,
        hook!,
        RealizedIncrementsBox(nothing),
    )
end

contains_data_layout(::PostStepPhysicsContext) = false

"""
    post_step_context(p)

Return the `PostStepPhysicsContext` of the cache `p`, stored at
`p.precomputed.post_step` by `precomputed_quantities`.
"""
@inline post_step_context(p) = p.precomputed.post_step

"""
    is_stage_cache_update(Y, p)

Return `true` when `set_precomputed_quantities!` is evaluating an intermediate
ARK stage (`in_stage_loop` is active and `Y` is the integrator's stage buffer
`U`).
"""
@inline function is_stage_cache_update(Y, p)
    post_step = post_step_context(p)
    post_step.in_stage_loop || return false
    stage_U = post_step.stage_state_ref.rc
    return !isnothing(stage_U) && Y === stage_U
end

"""
    post_step_integrator_cache(p)

Return the `integrator.cache` bound to the post-step context of `p`, or
`nothing` if unbound.
"""
@inline post_step_integrator_cache(p) = post_step_context(p).cache_box.rc

"""
    reset_post_step_stage_index!(p)

Reset the implicit-stage counter of the post-step context of `p` to `0`.
"""
@inline function reset_post_step_stage_index!(p)
    post_step_context(p).stage_imp_idx = 0
    post_step_context(p).stage_dtγ = 0.0
    return nothing
end

"""
    advance_post_step_stage_index!(p)

Increment and return the 1-based implicit-stage counter of the post-step
context of `p`.
"""
@inline function advance_post_step_stage_index!(p)
    post_step = post_step_context(p)
    post_step.stage_imp_idx += 1
    return post_step.stage_imp_idx
end

"""
    dynamics_cache(integrator_or_cache)

Return the dynamics (ARK/ERK) integrator cache underlying `integrator_or_cache`:
for a `ClimaTimeSteppers.OperatorSplittingCache` (or a `TimeStepperIntegrator`
whose cache is one), this is the cache of the first operator; otherwise it is
the cache itself.
"""
@inline dynamics_cache(cache::CTS.OperatorSplittingCache) =
    first(cache.integrators).cache
@inline dynamics_cache(cache) =
    hasproperty(cache, :cache) ? dynamics_cache(cache.cache) : cache

"""
    has_implicit_stage_tendencies(integrator_cache)

Return `true` when `integrator_cache` (or the dynamics cache inside an
`OperatorSplittingCache`) has an IMEX tableau with `b_imp` weights and stage
implicit tendencies `T_imp` (both `IMEXARKCache` and `IMEXSSPRKCache`).
"""
@inline function has_implicit_stage_tendencies(integrator_cache)
    c = dynamics_cache(integrator_cache)
    return hasproperty(c, :tableau) &&
           hasproperty(c, :T_imp) &&
           hasproperty(c.tableau, :b_imp)
end

"""
    has_rosenbrock_implicit_stages(integrator_cache)

Return `true` when `integrator_cache` (or the dynamics cache inside an
`OperatorSplittingCache`) is a `ClimaTimeSteppers.RosenbrockCache` carrying a
Jacobian operator `W`.
"""
@inline function has_rosenbrock_implicit_stages(integrator_cache)
    c = dynamics_cache(integrator_cache)
    return c isa CTS.RosenbrockCache && !isnothing(c.W)
end

"""
    foreach_b_imp_stage(f, integrator_cache)

Call `f(i, b_imp_i, T_imp_i)` in stage order for each stage `i` whose implicit
Butcher weight `b_imp[i]` is non-zero.

Stages with `b_imp[i] == 0` are skipped before indexing `T_imp`, because
`SparseContainer` omits stages whose column in `a_imp` and entry in `b_imp`
both vanish (such as stage 1 of `ARS343`). Explicit-diagonal stages with
`a_imp[i, i] == 0` and `b_imp[i] != 0` (such as stage 1 of `SSP333`) are
allocated in `T_imp` and visited here.
"""
@inline function foreach_b_imp_stage(f::F, integrator_cache) where {F}
    c = dynamics_cache(integrator_cache)
    has_implicit_stage_tendencies(c) || return nothing
    b_imp = c.tableau.b_imp
    T_imp = c.T_imp
    unrolled_foreach(ntuple(identity, CTS.get_val_S(b_imp))) do i
        w_i = b_imp[i]
        if !iszero(w_i)
            f(i, w_i, T_imp[i])
        end
    end
    return nothing
end

@inline _dynamics_alg(integrator) =
    integrator.cache isa CTS.OperatorSplittingCache ?
    first(integrator.cache.integrators).alg : integrator.alg

function _bind_post_step_stage_refs!(
    post_step::PostStepPhysicsContext{H, YT},
    integrator_cache,
    dyn_alg = nothing,
) where {H, YT}
    empty!(post_step.explicit_imp_stages.rc)
    post_step.stage_state_ref.rc =
        (hasproperty(integrator_cache, :U) && integrator_cache.U isa YT) ?
        integrator_cache.U : nothing
    if integrator_cache isa CTS.RosenbrockCache &&
       dyn_alg isa CTS.RosenbrockAlgorithm
        post_step.ros_fU_imp_ref.rc =
            integrator_cache.fU_imp isa YT ? integrator_cache.fU_imp : nothing
        tab = dyn_alg.tableau
        s = CTS.n_stages(tab)
        s <= 8 || error(
            "PostStepPhysicsContext supports at most 8 Rosenbrock stages, got $s",
        )
        b_vec = vec(transpose(tab.m) * tab.Γ)
        post_step.ros_b = ntuple(i -> i <= s ? Float64(b_vec[i]) : 0.0, Val(8))
        post_step.ros_γ = Float64(tab.Γ[1, 1])
    else
        post_step.ros_fU_imp_ref.rc = nothing
        post_step.ros_b = ntuple(_ -> 0.0, Val(8))
        post_step.ros_γ = 0.0
    end
    if !has_implicit_stage_tendencies(integrator_cache)
        post_step.imp_stage_map = ntuple(_ -> 0, Val(8))
        return nothing
    end
    a_imp = integrator_cache.tableau.a_imp
    b_imp = integrator_cache.tableau.b_imp
    T_imp = integrator_cache.T_imp
    s = CTS.val_to_int(CTS.get_val_S(a_imp))
    s <= 8 ||
        error("PostStepPhysicsContext supports at most 8 ARK stages, got $s")
    post_step.imp_stage_map = ntuple(Val(8)) do k
        count = 0
        for i in 1:s
            if !iszero(a_imp[i, i])
                count += 1
                count == k && return i
            end
        end
        return 0
    end
    for i in 1:s
        if iszero(a_imp[i, i]) && !iszero(b_imp[i])
            T_imp[i] isa YT || error(
                "PostStepPhysicsContext{$YT} cannot hold the stage tendency \
                 T_imp[$i] of type $(typeof(T_imp[i]))",
            )
            push!(post_step.explicit_imp_stages.rc, (i, T_imp[i]))
        end
    end
    return nothing
end

"""
    bind_post_step_integrator!(integrator)

Reset the implicit-stage counter, bind the dynamics integrator cache of
`integrator` into `post_step_context(integrator.p)`, enter stage-loop mode, and
return `integrator`. Called once after `ClimaTimeSteppers.init`.
"""
function bind_post_step_integrator!(integrator)
    post_step = post_step_context(integrator.p)
    dyn_cache = dynamics_cache(integrator)
    reset_post_step_stage_index!(integrator.p)
    post_step.cache_box.rc = dyn_cache
    _bind_post_step_stage_refs!(post_step, dyn_cache, _dynamics_alg(integrator))
    post_step.in_stage_loop = true
    return integrator
end

# Whether the dynamics stages left a vertical mass flux for the post-ARK scalar
# transport: a prescribed flow advects the scalars in its own tendency, and an
# integrator without implicit or Rosenbrock stages has no stage mass flux.
@inline transports_scalars_post_ark(p, integrator_cache) =
    !(p.atmos.prescribed_flow isa PrescribedFlow) &&
    !isnothing(integrator_cache) &&
    (
        has_implicit_stage_tendencies(integrator_cache) ||
        has_rosenbrock_implicit_stages(integrator_cache)
    )

# Whether the post-ARK step unifies resolved vertical scalar transport (`ᶠF̃`)
# with the two-stream EDMF mass-flux sweep (`F¹` and `F⁰ = ᶠF̃ - F¹`) so that
# draft-carried scalars stay consistent with `ρa¹` continuity without splitting
# `ᶠF̃` ahead of the updraft advection.
@inline _unifies_edmf_vertical_transport(p, integrator_cache) =
    p.atmos.turbconv_model isa PrognosticEDMFX &&
    n_mass_flux_subdomains(p.atmos.turbconv_model) == 1 &&
    p.atmos.edmfx_model.sgs_mass_flux &&
    transports_scalars_post_ark(p, integrator_cache)

"""
    step_post_ark_physics!(Y, p, t, Δt, integrator_cache)

Apply the Lie-split operators that follow the ARK wave-core stages over the
realized step `Δt` [s], each acting on the state the previous one produced.
`t` is the time of the state the step produces.

 1. `step_vertical_scalar_transport!`: vertical transport of the grid-mean
    scalars by the mass flux `ᶠF̃` that the ARK stages realized.
 2. `set_precomputed_quantities!`: surface conditions and closures of the
    state step 1 produced, which the column physics holds fixed over its
    (sub)step.
 3. `step_column_physics!`: turbulence, convection, microphysics, and
    sedimentation, column by column.

Under `PrognosticEDMFX` with one updraft and an SGS mass flux
(`_unifies_edmf_vertical_transport`),
step 1 rewinds `ρ`, `ρe_tot`, `ρq_tot`, and condensates to their pre-transport
values and leaves all grid-mean scalars (including `ρtke` and tracers without
an updraft counterpart) unadvanced (`skip_edmf_scalars = true`). Step 3 then
transports every scalar together in each substep — draft-carried scalars with
the draft mass flux `F¹` and environment mass flux `F⁰ = ᶠF̃ - F¹`, and
grid-mean-only scalars with `ᶠF̃` (`advance_gm_flux = true`).

Mutates `Y` and `p` in place prior to the post-step `dss!`,
`constrain_state!`, and end-of-step cache finalization of
`finish_post_ark_step!`. A `hook!` of the post-step context other than
`Returns(nothing)` replaces all three steps.
"""
function step_post_ark_physics!(Y, p, t, Δt, integrator_cache)
    hook! = post_step_context(p).hook!
    if !(hook! isa Returns{Nothing})
        hook!(Y, p, t, Δt, integrator_cache)
        return nothing
    end
    unify_edmf = _unifies_edmf_vertical_transport(p, integrator_cache)
    # Vertical scalar transport: advances the grid-mean scalars of `Y.c` from
    # the stage tendencies in `integrator_cache`; returns the mass flux `ᶠF̃`.
    # Under unified EDMF transport, EDMF-carried scalars stay at their
    # pre-transport state and advance together with the drafts below.
    ᶠF̃ =
        transports_scalars_post_ark(p, integrator_cache) ?
        step_vertical_scalar_transport!(
            Y, p, Δt, integrator_cache; skip_edmf_scalars = unify_edmf,
        ) : nothing
    record_realized_increment!(Y, p, :vtrans)
    # Restore prescribed velocity, density, and energy before refreshing the
    # cache and running column physics (no-op when `prescribed_flow` is
    # `nothing`). Under `PrescribedFlow`, `StageOnlyUpdateHandler` suppresses
    # end-of-step `constrain_state!` on the explicit dynamics operator so
    # `post_ark_step!` otherwise sees the post-advection boundary divergence.
    prescribe_flow!(Y, p, t, p.atmos.prescribed_flow)
    # Cache refresh: surface conditions and closures of the transported state,
    # which the column physics holds fixed over its (sub)step.
    set_precomputed_quantities!(Y, p, t; update_precip_velocities = false)
    # Column physics: advances `Y.c`, `Y.f`, and `Y.sfc` from the transported
    # state; under `unify_edmf`, the two-stream EDMF sweep carries both `F¹`
    # and `F⁰ = ᶠF̃ - F¹`. Final-substep diffusivity refresh is deferred to
    # `set_end_of_step_precomputed_quantities!` in `finish_post_ark_step!`.
    step_column_physics!(
        Y,
        p,
        t,
        Δt;
        ᶠF̃,
        refresh_final_diffusivities = false,
        advance_gm_flux = unify_edmf,
    )
    return nothing
end

"""
    post_ark_step!(Y, p, t, dt)

`ClimaTimeSteppers.StepFunction` operator of the `LieTrotterGodunov` split step.
Exits stage-loop mode, resets the implicit-stage counter, opens the realized
increment window, and runs `step_post_ark_physics!` over `[t, t + dt]`.
`OperatorSplitFunction`'s `finish_split_step!` then runs `dss!`,
`constrain_state!`, and `finish_post_ark_step!`.
"""
NVTX.@annotate function post_ark_step!(Y, p, t, dt)
    post_step = post_step_context(p)
    integrator_cache = post_step_integrator_cache(p)
    if isnothing(integrator_cache) &&
       isnothing(p.atmos.prescribed_flow) &&
       post_step.hook! isa Returns{Nothing}
        error(
            "`post_ark_step!` requires `bind_post_step_integrator!(integrator)` " *
            "to be called after `ClimaTimeSteppers.init(args_integrator(...)...)`",
        )
    end
    post_step.in_stage_loop = false
    reset_post_step_stage_index!(p)
    FT = eltype(p.params)
    Δt = FT(dt)
    post_step.last_dt = Float64(Δt)
    begin_realized_increments!(Y, p)
    step_post_ark_physics!(Y, p, t + dt, Δt, integrator_cache)
    return nothing
end

"""
    finish_post_ark_step!(Y, p, t)

End-of-step `cache!` hook of `OperatorSplitFunction`: closes the realized
increment window after `dss!` and `constrain_state!`, runs
`set_end_of_step_precomputed_quantities!` (preserving realized turbulent
surface fluxes and bottom precipitation fluxes), and restores
`in_stage_loop = true` ahead of callbacks and the next ARK step.
"""
NVTX.@annotate function finish_post_ark_step!(Y, p, t)
    post_step = post_step_context(p)
    FT = eltype(p.params)
    finish_realized_increments!(Y, p, FT(post_step.last_dt))
    post_step.last_dt = 0.0
    p.precomputed.stage_face_quantity_mask[] = UInt16(0)
    set_end_of_step_precomputed_quantities!(Y, p, t)
    post_step.in_stage_loop = true
    return nothing
end

"""
    initialize_implicit_stage_problem!(Y, p, dtγ)

Advance the stage counter and store the signed stage duration `dtγ` [s].
For [`ManualSparseJacobian`](@ref), record the entry face energy here:
its energy row is linear in velocity at fixed specific energy.
[`BlockTridiagonalJacobian`](@ref) stages record their work potential in
`refresh_implicit_stage_cache!`, once the pressure and velocity of the stage
state are set. Leaves `Y` unchanged and returns `nothing`.

Registered as the `initialize_imp!` hook of `ClimaODEFunction` so it runs once
at the start of each implicit stage after the pre-implicit DSS (accepting the
post-hook `dss!`/`constrain_state!`/`cache_imp!` pass in `ClimaTimeSteppers`).
"""
function initialize_implicit_stage_problem!(Y, p, dtγ)
    isnothing(post_step_integrator_cache(p)) && return nothing
    post_step_context(p).stage_dtγ = Float64(dtγ)
    advance_post_step_stage_index!(p)
    if !restores_pressure_work(p.atmos.numerics.jacobian_algorithm)
        record_current_implicit_stage!(Y, p)
    end
    return nothing
end

"""
    refresh_implicit_stage_cache!(Y, p, t)

`cache_imp!` hook of `ClimaODEFunction`: run
`set_implicit_precomputed_quantities!` and, for
[`BlockTridiagonalJacobian`](@ref), record the work potential of the current
implicit stage (`record_current_implicit_stage!`) when `Y` is the integrator's
stage state. Returns `nothing`.

`ClimaTimeSteppers` calls the hook after `initialize_imp!` and the DSS of the
stage-entry state, and can call it again on the solved stage state; the stage
mask keeps the first record. Recording here keeps it out of
`update_jacobian!`, which also runs on single-column views
(`first_column_block_arrays`).
"""
function refresh_implicit_stage_cache!(Y, p, t)
    set_implicit_precomputed_quantities!(Y, p, t)
    if restores_pressure_work(p.atmos.numerics.jacobian_algorithm) &&
       is_stage_cache_update(Y, p)
        record_current_implicit_stage!(Y, p)
    end
    return nothing
end

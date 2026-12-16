import ClimaTimeSteppers as CTS
import ClimaUtilities.TimeManager: ITime
import LinearAlgebra

#####
##### ODE integrator construction. Takes typed inputs only, the YAML-shaped
##### entry points live in `config/type_getters.jl`.
#####

"""
    imex_gamma(ode_algo)

Return the single-`γ` implicit diagonal of `ode_algo`: for a single-`γ`
`IMEXAlgorithm` with at least one implicit stage, the common nonzero diagonal
of `a_imp` (skipping explicit zero-diagonal stages); for a
`RosenbrockAlgorithm`, `alg.tableau.Γ[1, 1]`; otherwise `nothing`. Used by
`build_cache` to resolve `dtγ`, which is zero when this returns `nothing`.
"""
imex_gamma(_) = nothing
imex_gamma(alg::CTS.RosenbrockAlgorithm) = alg.tableau.Γ[1, 1]
function imex_gamma(alg::CTS.IMEXAlgorithm)
    a = alg.tableau.a_imp
    nonzero_diags = filter(!iszero, LinearAlgebra.diag(a))
    isempty(nonzero_diags) && return nothing
    γ = first(nonzero_diags)
    all(x -> x ≈ γ, nonzero_diags) ? γ : nothing
end

"""
    get_jacobian(ode_algo, Y, atmos, jacobian::JacobianAlgorithm, debug_jacobian; verbose = false)

Build the `Jacobian` object for an `IMEXAlgorithm` with a Newton method or a
`RosenbrockAlgorithm`, and return `nothing` for algorithms without one (explicit
algorithms are `IMEXAlgorithm`s with `newtons_method = nothing`).

`jacobian` selects the algorithm (`ManualSparseJacobian`, `AutoSparseJacobian`, or
`AutoDenseJacobian`), `debug_jacobian` turns on the Jacobian's own verbose checks, and
`verbose` logs the chosen algorithm and its derivative flags. Called from
`args_integrator`.
"""
function get_jacobian(
    ode_algo, Y, atmos, jacobian::JacobianAlgorithm, debug_jacobian;
    verbose = false,
)
    is_imex = ode_algo isa CTS.IMEXAlgorithm && !isnothing(ode_algo.newtons_method)
    is_rosenbrock = ode_algo isa CTS.RosenbrockAlgorithm
    (is_imex || is_rosenbrock) || return nothing
    verbose && @info "Jacobian algorithm: $(summary_string(jacobian))"
    # Only a Krylov method solves with flat vectors, which need the work
    # vectors of the Jacobian's Krylov cache.
    krylov = is_imex && !isnothing(ode_algo.newtons_method.krylov_method)
    jac = Jacobian(jacobian, Y, atmos; verbose = debug_jacobian, krylov)
    if verbose && hasproperty(jac.cache, :derivative_flags)
        flags_str = join(
            ("$k = $(typeof(v).name.name)" for (k, v) in pairs(jac.cache.derivative_flags)),
            ", ",
        )
        @info "Jacobian derivative flags: $flags_str"
    end
    return jac
end

"""
    ode_configuration(::Type{FT}, ode_name, update_jacobian_every, max_newton_iters_ode,
                      use_krylov_method, use_dynamic_krylov_rtol,
                      eisenstat_walker_forcing_alpha, krylov_rtol, use_newton_rtol,
                      newton_rtol, jvp_step_adjustment) where {FT}

Build the ClimaTimeSteppers algorithm named by `ode_name`.

Explicit Runge-Kutta names give an `ExplicitAlgorithm`, Rosenbrock names (such
as `SSPKnoth`) give a `RosenbrockAlgorithm`, and IMEX-ARK names give an
`IMEXAlgorithm` configured with `NewtonsMethod`.

  - `update_jacobian_every`: `"dt"`, `"stage"`, or `"solve"`, mapped to updating the
    Jacobian at each new timestep, Newton solve, or Newton iteration respectively; any
    other value raises an error. Rosenbrock algorithms always update the Jacobian
    once per timestep and warn if another value is supplied.
  - `max_newton_iters_ode`: Maximum number of Newton iterations per solve.
  - `use_krylov_method`: Solve the linear system with a Jacobian-free Krylov method whose
    finite-difference step is scaled by `jvp_step_adjustment`. The relative tolerance is
    either the Eisenstat-Walker forcing term with exponent
    `eisenstat_walker_forcing_alpha` (when `use_dynamic_krylov_rtol`) or the constant
    `krylov_rtol`.
  - `use_newton_rtol`: Stop Newton iterations once the maximum relative error falls below
    `newton_rtol`, instead of always taking `max_newton_iters_ode` iterations.
"""
function ode_configuration(::Type{FT}, ode_name, update_jacobian_every,
    max_newton_iters_ode, use_krylov_method, use_dynamic_krylov_rtol,
    eisenstat_walker_forcing_alpha, krylov_rtol, use_newton_rtol, newton_rtol,
    jvp_step_adjustment,
) where {FT}
    ode_algo_name = getproperty(CTS, Symbol(ode_name))
    @info "Using ODE config: `$ode_algo_name`"
    return if ode_algo_name <: CTS.RosenbrockAlgorithmName
        if update_jacobian_every != "dt"
            @warn "Rosenbrock algorithm `$ode_algo_name` always updates the \
                   Jacobian once per timestep; ignoring \
                   `update_jacobian_every = $(repr(update_jacobian_every))`."
        end
        CTS.RosenbrockAlgorithm(CTS.tableau(ode_algo_name()))
    elseif ode_algo_name <: CTS.ERKAlgorithmName
        CTS.ExplicitAlgorithm(ode_algo_name())
    else
        @assert ode_algo_name <: CTS.IMEXARKAlgorithmName
        newtons_method = CTS.NewtonsMethod(;
            max_iters = max_newton_iters_ode,
            update_j = if update_jacobian_every == "dt"
                CTS.UpdateEvery(CTS.NewTimeStep)
            elseif update_jacobian_every == "stage"
                CTS.UpdateEvery(CTS.NewNewtonSolve)
            elseif update_jacobian_every == "solve"
                CTS.UpdateEvery(CTS.NewNewtonIteration)
            else
                error("Unknown value of `update_jacobian_every`: \
                        $(update_jacobian_every)")
            end,
            krylov_method = if use_krylov_method
                CTS.KrylovMethod(;
                    jacobian_free_jvp = CTS.ForwardDiffJVP(;
                        step_adjustment = FT(
                            jvp_step_adjustment,
                        ),
                    ),
                    forcing_term = if use_dynamic_krylov_rtol
                        α = FT(eisenstat_walker_forcing_alpha)
                        CTS.EisenstatWalkerForcing(; α)
                    else
                        CTS.ConstantForcing(FT(krylov_rtol))
                    end,
                )
            else
                nothing
            end,
            convergence_checker = if use_newton_rtol
                norm_condition = CTS.MaximumRelativeError(
                    FT(newton_rtol),
                )
                CTS.ConvergenceChecker(; norm_condition)
            else
                nothing
            end,
        )
        CTS.IMEXAlgorithm(ode_algo_name(), newtons_method)
    end
end

"""
    update_cache_signal_handler(freq_str)

Map a YAML frequency string (`"stage"`, `"step"`) to the matching
ClimaTimeSteppers `UpdateSignalHandler` for `ClimaODEFunction`'s
`update_cache` field. `"dss"` is not valid here because CTS only fires `cache!`
at state-ready (`EndOfStage`/`EndOfStep`) sites. End-of-step updates inside
`step_u!` are suppressed (`StageOnlyUpdateHandler` for `"stage"`,
`NeverUpdateHandler` for `"step"`) because `OperatorSplitFunction`'s
`finish_post_ark_step!` refreshes the cache after post-ARK physics.
"""
function update_cache_signal_handler(freq_str)
    if freq_str == "stage"
        return StageOnlyUpdateHandler()
    elseif freq_str == "step"
        return NeverUpdateHandler()
    else
        error("Unknown `update_cache_every = $(freq_str)`; expected `stage` or `step`")
    end
end

"""
    update_constrain_state_signal_handler(freq_str)

Map a YAML frequency string (`"stage"`, `"step"`, `"dss"`) to the matching
ClimaTimeSteppers `UpdateSignalHandler` for `ClimaODEFunction`'s
`update_constrain_state` field. `"dss"` fires `constrain_state!` at every
`dss!` site. End-of-step firing inside `step_u!` is suppressed
(`StageOnlyUpdateHandler` for `"stage"`, `NeverUpdateHandler` for `"step"`,
`WithDSSOnlyUpdateHandler` for `"dss"`) because `OperatorSplitFunction`
applies `constrain_state!` after post-ARK physics.
"""
function update_constrain_state_signal_handler(freq_str)
    if freq_str == "stage"
        return StageOnlyUpdateHandler()
    elseif freq_str == "step"
        return NeverUpdateHandler()
    elseif freq_str == "dss"
        return WithDSSOnlyUpdateHandler()
    else
        error(
            "Unknown `update_constrain_state_every = $(freq_str)`; expected `stage`, `step`, or `dss`",
        )
    end
end

"""
    _warn_nonpositive_humidity_upwinding(atmos, ode_algo = nothing)

Warn when a moist simulation uses an unlimited vertical transport mode
(`:third_order` or `:none`) for `grid_mean_upwinding`, or when `:none` is
paired with fewer than two Newton iterations (`max_iters < 2`), where wave-core
stage transport evaluates scalar advection from stage-entry values.
"""
function _warn_nonpositive_humidity_upwinding(atmos, ode_algo = nothing)
    upw = atmos.numerics.grid_mean_upwinding
    if !(atmos.microphysics_model isa DryModel) &&
       upw isa Union{Val{:third_order}, Val{:none}}
        mode = upw isa Val{:third_order} ? :third_order : :none
        @warn(
            "`grid_mean_upwinding = :$(mode)` does not preserve \
             positivity for moist species (water vapor and condensates); \
             prefer `:vanleer_limiter` or `:first_order` for monotone \
             positive vertical transport."
        )
    end
    if upw isa Val{:none} &&
       ode_algo isa CTS.IMEXAlgorithm &&
       !isnothing(ode_algo.newtons_method) &&
       ode_algo.newtons_method.max_iters < 2
        @warn(
            "`grid_mean_upwinding = :none` with `max_newton_iters_ode < 2` \
             advects wave-core scalars explicitly from stage-entry values; \
             prefer `max_newton_iters_ode >= 2` or `:vanleer_limiter`."
        )
    end
    return nothing
end

"""
    args_integrator(Y, p, tspan, ode_algo, callback, jacobian, debug_jacobian,
                    prescribed_flow, dt_integrator, update_cache_every,
                    update_constrain_state_every; verbose = false)

Assemble the positional arguments and keyword arguments for `ClimaTimeSteppers.init`.

The problem function is a `ClimaTimeSteppers.OperatorSplitFunction` of two
operators, advanced in sequence by
`LieTrotterGodunov((ode_algo, DirectStep()))`:

 1. The dynamics `ClimaODEFunction`, advanced by `ode_algo`. It holds the
    explicit and limited tendencies, the implicit tendency with its Jacobian
    (both replaced by `fully_explicit_tendency!` when `prescribed_flow` is set,
    so sound waves are not treated implicitly), the implicit-stage initializer
    (`initialize_implicit_stage_problem!`), `T_post_imp! = nothing`, the cache
    and implicit-cache updates, the limiter, DSS, and the state constraints.
    Its stage update frequencies come from `update_cache_signal_handler` and
    `update_constrain_state_signal_handler`.
 2. `StepFunction(post_ark_step!)`, the post-ARK vertical transport and column
    physics, advanced by `DirectStep`.

After both operators, the `OperatorSplitFunction` applies `dss!`,
`constrain_state!`, and `finish_post_ark_step!` on every step.

# Returns

`(args, kwargs)`: `args` is `(problem, split_algo)` with the `LieTrotterGodunov`
algorithm `split_algo`, and `kwargs` holds `saveat` (the two endpoints of
`tspan`), the `callback` set, and the promoted timestep `dt`. Callers that pass
`(args, kwargs)` directly to `ClimaTimeSteppers.init` must wrap the returned
integrator with `bind_post_step_integrator!` so `post_ark_step!` can read the
dynamics stage cache.
"""
function args_integrator(Y, p, tspan, ode_algo, callback,
    jacobian, debug_jacobian, prescribed_flow, dt_integrator,
    update_cache_every, update_constrain_state_every;
    verbose = false,
)
    (; atmos) = p
    if isnothing(prescribed_flow) && update_constrain_state_every != "step"
        tnm = atmos.water.tracer_nonnegativity_method
        has_stage_water_clip =
            atmos.numerics.limiter isa ZhangShuLimiter ||
            tnm isa TracerNonnegativityElementConstraint{true} ||
            (
                !(atmos.numerics.grid_mean_upwinding isa Val{:none}) && (
                    atmos.microphysics_model isa NonEquilibriumMicrophysics ||
                    tnm isa TracerNonnegativityConstraint
                )
            )
        has_stage_edmf_filter =
            atmos.turbconv_model isa PrognosticEDMFX &&
            atmos.edmfx_model.filter
        if has_stage_water_clip || has_stage_edmf_filter
            throw(
                ArgumentError(
                    "`update_constrain_state_every = " *
                    "$(repr(update_constrain_state_every))` is incompatible " *
                    "with post-ARK non-equilibrium/constrained water " *
                    "transport or `edmfx_filter`: stage-cadence " *
                    "`constrain_state!` clips un-rewound central-advection " *
                    "water overshoots before `T_imp` is finalized and clamps " *
                    "updrafts against stale cache quantities. Use " *
                    "`update_constrain_state_every = \"step\"`.",
                ),
            )
        end
    end
    if ode_algo isa CTS.IMEXAlgorithm &&
       ode_algo.name isa CTS.ERKAlgorithmName &&
       isnothing(prescribed_flow)
        throw(
            ArgumentError(
                "Explicit Runge-Kutta algorithm `$(typeof(ode_algo.name))` is " *
                "only supported with `prescribed_flow` (post-ARK vertical " *
                "scalar transport requires an IMEX-ARK or Rosenbrock " *
                "integrator with implicit stage tendencies).",
            ),
        )
    end
    if ode_algo isa CTS.RosenbrockAlgorithm
        if isnothing(prescribed_flow)
            jacobian isa SparseJacobian || throw(
                ArgumentError(
                    "Rosenbrock algorithms require a `SparseJacobian` \
                     (`ManualSparseJacobian` or `AutoSparseJacobian`), got \
                     `$(typeof(jacobian))`",
                ),
            )
            !isnothing(p.precomputed.rosenbrock) || throw(
                ArgumentError(
                    "Rosenbrock algorithms require building the cache with \
                     `ode_algo::RosenbrockAlgorithm` so \
                     `p.precomputed.rosenbrock` is allocated",
                ),
            )
        end
        if !isnothing(atmos.numerics.limiter) && !iscolumn(axes(Y.c))
            @warn "Rosenbrock algorithm `$(typeof(ode_algo))` does not apply \
                   horizontal tracer limiters (`lim!`); continuing without \
                   horizontal limiting."
        end
    end
    _warn_nonpositive_humidity_upwinding(atmos, ode_algo)
    @timed_log verbose "Built tendency function" begin
        if isnothing(prescribed_flow)

            # This is the default case
            T_exp_T_lim! = remaining_tendency!
            T_imp! = CTS.ODEFunction(
                implicit_tendency!;
                jac_prototype = get_jacobian(
                    ode_algo, Y, atmos, jacobian, debug_jacobian; verbose,
                ),
                Wfact = update_jacobian!,
            )
            cache_imp! = set_implicit_precomputed_quantities!
        else
            # `prescribed_flow` is an experimental case where the flow is prescribed,
            # so implicit tendencies are treated explicitly to avoid treatment of sound waves
            T_exp_T_lim! = fully_explicit_tendency!
            T_imp! = nothing
            cache_imp! = nothing
        end
        T_post_imp! = nothing
        # `PrescribedFlow` advances purely explicitly (`T_imp! = nothing`) and
        # imposes the analytic velocity/density profile at each RK stage via
        # `prescribe_flow!` inside `constrain_state!`, so it runs at stage
        # cadence even under the default `"step"` setting.
        stage_constrain_handler =
            !isnothing(prescribed_flow) &&
            update_constrain_state_every == "step" ?
            StageOnlyUpdateHandler() :
            update_constrain_state_signal_handler(update_constrain_state_every)
        # The Zhang–Shu limiter keeps each implicit-stage predictor admissible
        # for the DG interface fluxes. It acts before the stage copies its
        # predictor, so the implicit stage tendencies `T_imp` that the post-ARK
        # transport rewinds exclude it; `constrain_state!` limits the
        # end-of-step state.
        use_zhang_shu_predictor =
            !isnothing(p.numerics.zhang_shu_limiter) && isnothing(prescribed_flow)
        stage_constrain! =
            use_zhang_shu_predictor ? zhang_shu_predictor_limiter! : constrain_state!
        use_zhang_shu_predictor &&
            (stage_constrain_handler = PredictorOnlyUpdateHandler())
        tendency_function = CTS.ClimaODEFunction(;
            T_exp_T_lim!, T_imp!, T_post_imp!,
            cache! = set_precomputed_quantities!, cache_imp!,
            lim! = limiters_func!,
            dss!, constrain_state! = stage_constrain!,
            update_cache = update_cache_signal_handler(update_cache_every),
            update_constrain_state = stage_constrain_handler,
            initialize_imp! =
            (
                atmos.numerics.grid_mean_upwinding isa Val{:none} ||
                ode_algo isa CTS.RosenbrockAlgorithm
            ) ? nothing : initialize_implicit_stage_problem!,
        )
    end
    problem = CTS.ODEProblem(
        CTS.OperatorSplitFunction(
            (tendency_function, CTS.StepFunction(post_ark_step!));
            dss!,
            constrain_state!,
            cache! = finish_post_ark_step!,
        ),
        Y,
        tspan,
        p,
    )
    split_algo = CTS.LieTrotterGodunov((ode_algo, CTS.DirectStep()))
    # Promote to ensure t_begin, t_end, and dt_integrator all have the same type
    # (dt_integrator is ITime, p.dt is FT)
    t_begin, t_end, dt = promote(tspan[1], tspan[2], dt_integrator)
    # Save solution to integrator.sol at the beginning and end
    saveat = [t_begin, t_end]
    args = (problem, split_algo)
    kwargs = (; saveat, callback, dt)
    return (args, kwargs)
end

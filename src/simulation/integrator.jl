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
    get_jacobian(ode_algo, Y, atmos; verbose = false)

Build the `Jacobian` object using `atmos.numerics.jacobian_algorithm` for an
`IMEXAlgorithm` with a Newton method or a `RosenbrockAlgorithm`, and return
`nothing` for algorithms without one (explicit algorithms are `IMEXAlgorithm`s
with `newtons_method = nothing`). For a `RosenbrockAlgorithm`, automatically
select [`ManualSparseJacobian`](@ref) when `jacobian_algorithm` is
[`BlockTridiagonalJacobian`](@ref) (the default), since the Rosenbrock
post-step transport reconstruction assumes `-I` scalar Jacobian diagonals.
`verbose` logs the derivative flags. Called from `args_integrator`.
"""
function get_jacobian(ode_algo, Y, atmos; verbose = false)
    is_imex = ode_algo isa CTS.IMEXAlgorithm && !isnothing(ode_algo.newtons_method)
    is_rosenbrock = ode_algo isa CTS.RosenbrockAlgorithm
    (is_imex || is_rosenbrock) || return nothing
    alg = atmos.numerics.jacobian_algorithm
    if is_rosenbrock && alg isa BlockTridiagonalJacobian
        @info "Using `ManualSparseJacobian` for `RosenbrockAlgorithm` " *
              "(`BlockTridiagonalJacobian` is only supported with IMEX-ARK " *
              "algorithms); set `jacobian_algorithm: \"manual_sparse\"` to " *
              "request it explicitly."
        alg = ManualSparseJacobian()
    end
    jac = Jacobian(alg, Y, atmos)
    if verbose
        flags_str = join(
            ("$k = $(typeof(v).name.name)" for (k, v) in pairs(jac.cache.derivative_flags)),
            ", ",
        )
        @info "Jacobian derivative flags: $flags_str"
    end
    return jac
end

"""
    wave_core_newtons_method()

Take one modified Newton step per implicit stage. Refresh the approximate
wave-core Jacobian at stage entry and solve the reduced linear system
with [`BlockTridiagonalJacobian`](@ref) by default. The post-ARK step
reconstructs vertical scalar transport and advances column physics.
"""
wave_core_newtons_method() = CTS.NewtonsMethod(;
    max_iters = 1,
    update_j = CTS.UpdateEvery(CTS.NewNewtonIteration),
)

"""
    ode_configuration(ode_name)

Build the ClimaTimeSteppers algorithm named by `ode_name`.

Explicit Runge-Kutta names give an `ExplicitAlgorithm`, Rosenbrock names (such
as `SSPKnoth`) give a `RosenbrockAlgorithm`, and IMEX-ARK names give an
`IMEXAlgorithm` with `wave_core_newtons_method()`.
"""
function ode_configuration(ode_name)
    ode_algo_name = getproperty(CTS, Symbol(ode_name))
    @info "Using ODE config: `$ode_algo_name`"
    return if ode_algo_name <: CTS.RosenbrockAlgorithmName
        CTS.RosenbrockAlgorithm(CTS.tableau(ode_algo_name()))
    elseif ode_algo_name <: CTS.ERKAlgorithmName
        CTS.ExplicitAlgorithm(ode_algo_name())
    else
        @assert ode_algo_name <: CTS.IMEXARKAlgorithmName
        CTS.IMEXAlgorithm(ode_algo_name(), wave_core_newtons_method())
    end
end

"""
    _warn_nonpositive_humidity_upwinding(atmos)

Warn when a moist simulation uses the unlimited `:third_order` vertical
transport for `grid_mean_upwinding`.
"""
function _warn_nonpositive_humidity_upwinding(atmos)
    if !(atmos.microphysics_model isa DryModel) &&
       atmos.numerics.grid_mean_upwinding isa Val{:third_order}
        @warn(
            "`grid_mean_upwinding = :third_order` does not preserve \
             positivity for moist species (water vapor and condensates); \
             prefer `:vanleer_limiter` or `:first_order` for monotone \
             positive vertical transport."
        )
    end
    return nothing
end

"""
    args_integrator(Y, p, tspan, ode_algo, callback, prescribed_flow, dt_integrator;
                    verbose = false)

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
    `set_precomputed_quantities!` runs at the end of every stage
    (`StageOnlyUpdateHandler`), and not at the end of the ARK step, where
    `finish_post_ark_step!` refreshes the cache after the post-ARK physics.
    `constrain_state!` does not run inside the ARK step (`NeverUpdateHandler`),
    except under `prescribed_flow`, where it imposes the prescribed velocity
    and density at every stage (`StageOnlyUpdateHandler`). With a Zhang–Shu
    limiter, `zhang_shu_predictor_limiter!` takes its place on each
    implicit-stage predictor (`PredictorOnlyUpdateHandler`).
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
    prescribed_flow, dt_integrator;
    verbose = false,
)
    (; atmos) = p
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
    if ode_algo isa CTS.IMEXAlgorithm && !isnothing(ode_algo.newtons_method)
        (; max_iters, update_j, krylov_method, convergence_checker) =
            ode_algo.newtons_method
        (
            max_iters == 1 &&
            update_j == CTS.UpdateEvery(CTS.NewNewtonIteration) &&
            isnothing(krylov_method) && isnothing(convergence_checker)
        ) || throw(
            ArgumentError(
                "IMEX-ARK algorithms must use `wave_core_newtons_method()` \
                 (one Newton iteration, the Jacobian updated each stage, a \
                 direct linear solve), got `$(ode_algo.newtons_method)`",
            ),
        )
    end
    if ode_algo isa CTS.RosenbrockAlgorithm
        if isnothing(prescribed_flow)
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
    _warn_nonpositive_humidity_upwinding(atmos)
    @timed_log verbose "Built tendency function" begin
        if isnothing(prescribed_flow)

            # This is the default case
            T_exp_T_lim! = remaining_tendency!
            T_imp! = CTS.ODEFunction(
                implicit_tendency!;
                jac_prototype = get_jacobian(ode_algo, Y, atmos; verbose),
                Wfact = update_jacobian!,
            )
            cache_imp! = refresh_implicit_stage_cache!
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
        # `prescribe_flow!` inside `constrain_state!`. Otherwise
        # `constrain_state!` runs once per step, after the post-ARK physics:
        # at stage cadence it would clip un-rewound central-advection water
        # overshoots and clamp updrafts against stale cache quantities.
        stage_constrain_handler =
            isnothing(prescribed_flow) ? NeverUpdateHandler() :
            StageOnlyUpdateHandler()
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
            update_cache = StageOnlyUpdateHandler(),
            update_constrain_state = stage_constrain_handler,
            initialize_imp! =
            ode_algo isa CTS.RosenbrockAlgorithm ? nothing :
            initialize_implicit_stage_problem!,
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

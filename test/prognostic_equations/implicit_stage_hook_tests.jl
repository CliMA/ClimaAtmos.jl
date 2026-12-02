#=
Registration of the `initialize_imp!` stage hook (`initialize_implicit_stage_hook`).
`initialize_implicit_stage_problem!` acts on the stage only for `PrognosticEDMFX`
or with an active stage-weighted precipitation accumulator; other models
register `nothing`, so ClimaTimeSteppers skips the DSS, `constrain_state!`, and
`cache_imp!` calls that follow the hook. In a column, where DSS is the identity,
stepping with or without the hook gives the same state.
=#
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaTimeSteppers as CTS

include("../test_helpers.jl")

column_config(extra; job_id) = CA.AtmosConfig(
    Dict{String, Any}(
        "config" => "column",
        "FLOAT_TYPE" => "Float64",
        "dt" => "10secs",
        "z_stretch" => false,
        "initial_condition" => "PrecipitatingColumn",
        "use_itime" => false,
        "output_default_diagnostics" => false,
        extra...,
    );
    job_id,
)

with_initialize_imp(f, initialize_imp!) = CTS.ClimaODEFunction(;
    merge(
        NamedTuple(n => getfield(f, n) for n in fieldnames(typeof(f))),
        (; initialize_imp!),
    )...,
)

@testset "Hook registration" begin
    (; p, simulation) = generate_test_simulation(
        column_config(Dict("microphysics_model" => "0M"); job_id = "hook_0M"),
    )
    @test !CA.has_precip_stage_accumulator(p)
    @test simulation.integrator.sol.prob.f.initialize_imp! === nothing

    (; p, simulation) = generate_test_simulation(
        column_config(Dict("microphysics_model" => "1M"); job_id = "hook_1M"),
    )
    @test CA.has_precip_stage_accumulator(p)
    @test simulation.integrator.sol.prob.f.initialize_imp! ===
          CA.initialize_implicit_stage_problem!
end

@testset "Column steps match with and without the hook" begin
    # `SSP222` has an implicit first stage, whose solve then reuses the cache of
    # the end-of-step `cache!` call instead of calling `cache_imp!`.
    for algo_name in ("ARS343", "SSP222")
        states = map((nothing, CA.initialize_implicit_stage_problem!)) do hook
            config = column_config(
                Dict("microphysics_model" => "0M", "ode_algo" => algo_name);
                job_id = "hook_steps_$(algo_name)",
            )
            (; Y, p, simulation) = generate_test_simulation(config)
            FT = eltype(Y)
            # `ClimaTimeSteppers` IMEX-SSPRK steps with plain floating-point `t`.
            tspan, dt = if algo_name == "SSP222"
                ((FT(0), FT(100)), FT(p.dt))
            else
                (simulation.integrator.sol.prob.tspan, simulation.integrator.dt)
            end
            f = with_initialize_imp(simulation.integrator.sol.prob.f, hook)
            integrator = CTS.init(
                CTS.ODEProblem(f, Y, tspan, p),
                simulation.integrator.alg;
                dt,
                saveat = collect(tspan),
            )
            for _ in 1:3
                CTS.step!(integrator)
            end
            copy(integrator.u)
        end
        @test parent(states[1].c) == parent(states[2].c)
        @test parent(states[1].f) == parent(states[2].f)
    end
end

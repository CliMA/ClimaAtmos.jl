redirect_stderr(IOContext(stderr, :stacktrace_types_limited => Ref(false)))
import Random
import ClimaComms
ClimaComms.@import_required_backends
Random.seed!(1234)
import ClimaAtmos as CA

include("common.jl")

using CUDA, BenchmarkTools, OrderedCollections, StatsBase, PrettyTables # needed for CTS.benchmark_step
using Test
using ClimaComms
import ClimaTimeSteppers as CTS

(; config_file, job_id) = CA.commandline_kwargs()
config = CA.AtmosConfig(config_file; job_id)

simulation = CA.get_simulation(config);
(; integrator) = simulation;

device = ClimaComms.device(config.comms_ctx)
dyn_integrator = _dynamics_integrator(integrator)
(; summaries, trials) =
    CTS.benchmark_step(dyn_integrator, device; crop = false, hcrop = 168)

CTS.step!(integrator) # compile first

# Benchmark allocation tests
@testset "Benchmark allocation tests" begin
    if device isa ClimaComms.CPUSingleThreaded
        function compare_mem(trials, name, mem)
            if haskey(trials, name)
                if trials[name].memory ≤ mem
                    @warn "Allocation limits for $name can be reduced to $(trials[name].memory)."
                else
                    @info "trials[$name].memory: $(trials[name].memory)"
                end
                return trials[name].memory ≤ mem
            else
                @warn "key $name not found in `trials` dict."
                true
            end
        end
        @test compare_mem(trials, "Wfact!", 0)
        @test compare_mem(trials, "ldiv!", 0)
        @test compare_mem(trials, "T_imp!", 0)
        @test compare_mem(trials, "T_exp!", 27_168)
        @test compare_mem(trials, "lim!", 0)
        @test compare_mem(trials, "dss!", 0)
        @test compare_mem(trials, "constrain_state!", 0)
        # `initialize_imp!` is registered only when it acts on the stage
        # (`initialize_implicit_stage_hook`).
        isnothing(dyn_integrator.sol.prob.f.initialize_imp!) ||
            @test compare_mem(trials, "initialize_imp!", 0)
        @test compare_mem(trials, "cache!", 912)
        @test compare_mem(trials, "cache_imp!", 0)

        # It's difficult to guarantee zero allocations,
        # so let's just leave this as broken for now.
        @test_broken compare_mem(trials, "step!", 0)
    end
end

if get(ENV, "BUILDKITE", "") == "true"
    # Export summaries
    import JSON
    path = pkgdir(CA)
    open(joinpath(path, "perf_benchmark_$job_id.json"), "w") do io
        JSON.print(io, summaries)
    end
end

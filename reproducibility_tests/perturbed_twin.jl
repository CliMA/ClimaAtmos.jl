#=
Measure the roundoff noise floor of a reproducibility job.

Runs the simulation twice from the same configuration: a control, and a twin
whose initial state has every nonzero value moved to the next floating-point
number. The difference between the two final states is the growth of a
perturbation at the level of roundoff, which a reproducibility tolerance
should accept. The difference is reported against the tolerance of
`test_reproducibility` and against the per-component tolerance
`eps_factor * eps(Float32) * mean(|reference|)`.

    julia --project=.buildkite reproducibility_tests/perturbed_twin.jl \
        --config_file <config.yml> --job_id <job_id>

The final states and the report are written to `perturbed_twin/<job_id>/`.
=#
redirect_stderr(IOContext(stderr, :stacktrace_types_limited => Ref(false)))
haskey(ENV, "CI") && (using PrecompileCI)

import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields, InputOutput
import Flux # needed for MLCloud
import Printf: @sprintf
import Random

include(joinpath(@__DIR__, "reproducibility_tools.jl"))

"""
    perturb_one_ulp!(Y)

Move every nonzero value of the state `Y` to the next floating-point number.
Values that are exactly zero are kept, which preserves boundary conditions and
fields that are identically zero. Equal values stay equal, so the state stays
continuous across element boundaries.
"""
function perturb_one_ulp!(Y)
    next_nonzero(x) = iszero(x) ? x : nextfloat(x)
    for name in propertynames(Y)
        values = parent(getproperty(Y, name))
        values .= next_nonzero.(values)
    end
    return Y
end

"""
    run_twin(config_file, job_id, state_file; perturb)

Run the simulation described by `config_file` to its final time, perturbing the
initial state when `perturb` is true, and write the final state to
`state_file`.
"""
function run_twin(config_file, job_id, state_file; perturb)
    Random.seed!(1234)
    config = CA.AtmosConfig(config_file; job_id)
    simulation = CA.get_simulation(config)
    (; integrator) = simulation
    if perturb
        perturb_one_ulp!(integrator.u)
        CA.set_precomputed_quantities!(integrator.u, integrator.p, integrator.t)
    end
    sol_res = CA.solve_atmos!(simulation)
    sol_res.ret_code == :simulation_crashed &&
        error("The simulation `$job_id` has crashed.")
    hdfwriter = InputOutput.HDF5Writer(state_file, config.comms_ctx)
    InputOutput.write!(hdfwriter, sol_res.sol.u[end], "Y")
    Base.close(hdfwriter)
    return config.comms_ctx
end

"""
    covariant_component_dict(file, comms_ctx)

Read the state in `file` as one array per scalar property chain, keeping
vector fields in the components in which they are stored.
"""
function covariant_component_dict(file, comms_ctx)
    reader = InputOutput.HDF5Reader(file, comms_ctx)
    Y = InputOutput.read_field(reader, "Y")
    Base.close(reader)
    return Dict(
        prop_chain_key(pc) => vec(Array(parent(Fields.single_field(Y, pc)))) for
        pc in Fields.property_chains(Y)
    )
end

"""
    per_component_rows(dict_perturbed, dict_control; eps_factor = 10)

Rows `(variable, rms_diff, data_scale, tolerance)` for the tolerance
`eps_factor * eps(Float32) * mean(|reference|)` applied to each stored
component.
"""
function per_component_rows(dict_perturbed, dict_control; eps_factor = 10)
    return map(sort!(collect(keys(dict_control)))) do key
        control = dict_control[key]
        n = length(control)
        data_scale = sum(abs, control) / n
        rms_diff = sqrt(sum((dict_perturbed[key] .- control) .^ 2) / n)
        tolerance =
            iszero(data_scale) ? eps_factor * eps(Float32) :
            eps_factor * eps(Float32) * data_scale
        (key, Float64(rms_diff), Float64(data_scale), Float64(tolerance))
    end
end

function print_rows(io, title, rows)
    println(io, "\n── $title ──")
    header = ("Variable", "RMS diff", "Data scale", "Tolerance", "Diff/Tol", "")
    println(io, @sprintf("%-36s %12s %12s %12s %10s %s", header...))
    for (variable, rms_diff, data_scale, tolerance) in rows
        status = rms_diff ≤ tolerance ? "pass" : "FAIL"
        println(
            io,
            @sprintf(
                "%-36s %12.4e %12.4e %12.4e %10.3g %s",
                variable,
                rms_diff,
                data_scale,
                tolerance,
                rms_diff / tolerance,
                status,
            ),
        )
    end
    n_fail = count(row -> row[2] > row[4], rows)
    println(io, "$(n_fail) of $(length(rows)) variables exceed the tolerance")
end

function report_twins(io, job_id, control_file, perturbed_file, comms_ctx)
    println(io, "Perturbed twin: $job_id")
    println(io, "RMS difference between final states whose initial states")
    println(io, "differ by one unit in the last place.")

    dict_control = to_dict(control_file, "Y", comms_ctx)
    dict_perturbed = to_dict(perturbed_file, "Y", comms_ctx)
    rms_results = redirect_stdout(devnull) do
        compute_rms(;
            job_name = job_id,
            reference_keys = collect(keys(dict_control)),
            dict_computed = dict_perturbed,
            dict_reference = dict_control,
        )
    end
    repro = test_reproducibility(; rms_results)
    vector_rows = map(collect(keys(rms_results))) do key
        r = rms_results[key]
        (physical_var_label(key), r.rms_diff, r.data_scale, repro[key].tolerance)
    end
    print_rows(io, "Wind as one vector, RMS scale, 1 m/s floor", vector_rows)

    component_rows = per_component_rows(
        covariant_component_dict(perturbed_file, comms_ctx),
        covariant_component_dict(control_file, comms_ctx),
    )
    print_rows(io, "Per covariant component, mean-absolute scale", component_rows)
end

(; config_file, job_id) = CA.commandline_kwargs()
twin_dir = mkpath(joinpath("perturbed_twin", job_id))
control_file = joinpath(twin_dir, "control_prog_state.hdf5")
perturbed_file = joinpath(twin_dir, "perturbed_prog_state.hdf5")

comms_ctx =
    run_twin(config_file, job_id * "_control", control_file; perturb = false)
GC.gc()
run_twin(config_file, job_id * "_perturbed", perturbed_file; perturb = true)
GC.gc()

report = sprint() do io
    report_twins(io, job_id, control_file, perturbed_file, comms_ctx)
end
println(report)
write(joinpath(twin_dir, "report.txt"), report)

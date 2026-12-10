# Temporary check (not for merging): switches off the processes of the 1M microphysics in the
# point-loop kernel of perf/cm_grid.jl (variant grid_inline) while it keeps the ptxas hazard. The
# parameters are rebuilt from ClimaAtmos's parameter dictionary and process options, with each
# process in turn set to `nothing`; a process stays off if, after compiling the kernel to PTX once,
# some cap from 24 below its register count to one below it still has a hazard (see
# perf/ir_interesting.py). ORDER=reverse tries the processes in reverse order. The kernel without
# the processes that are off then runs with and without
# each cap that has a hazard, three times each, on inputs that make divisions take their slow path.
#
# Usage: julia -t 8 --project=.buildkite perf/cm_knockout.jl <config args>
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx
import ClimaAtmos as CA
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.Parameters as CMP

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const CUDACORE = loaded(:CUDACore)
const PTXAS = first(CUDACORE.CUDA_Compiler.ptxas().exec)
const OUT = mkpath(get(ENV, "SWEEP_OUT", "cm_knockout"))
const TEST = joinpath(@__DIR__, "ir_interesting.py")
const CONFIG = joinpath(OUT, "config.json")
write(CONFIG, """{"ptxas": "$PTXAS", "nvdisasm": "$(joinpath(dirname(PTXAS), "nvdisasm"))",
    "ptxas_flags": ["--generate-line-info", "--verbose", "--gpu-name", "sm_60"],
    "kernel": "mwe_", "window": 24, "min_cap": 16, "threads": $(Threads.nthreads())}""")

load(x::AbstractMatrix, i) = ntuple(k -> @inbounds(x[k, i]), Val(8))

@inline function tendencies((ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno), cmp, thp, dt, nsubs)
    q_lcl = max(0.0f0, q_lcl)
    q_icl = max(0.0f0, q_icl)
    q_rai = max(0.0f0, q_rai)
    q_sno = max(0.0f0, q_sno)
    q_tot = max(0.0f0, q_tot, q_lcl + q_icl + q_rai + q_sno)
    return BMT.bulk_microphysics_tendencies(
        BMT.LinearizedAverage(), BMT.Microphysics1Moment(), cmp, thp,
        ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
    )
end

function mwe_grid!(out, x, cmp, thp, dt, nsubs)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        r = tendencies(load(x, i), cmp, thp, dt, nsubs)
        @inbounds out[1, i] = r.dq_lcl_dt
        @inbounds out[2, i] = r.dq_icl_dt
        @inbounds out[3, i] = r.dq_rai_dt
        @inbounds out[4, i] = r.dq_sno_dt
        i += stride
    end
    return
end

# The extreme inputs of perf/cm_grid.jl: every condensate is drawn log-uniformly from 1e-38 to 1e-2,
# or zero, so that divisions often take the slow path.
function inputs(n)
    x = Array{Float32}(undef, 8, n)
    for j in 1:n
        h = (j * 0.6180339887) % 1
        lat, long, z = 180 * h - 90, Float32(j % 360), Float32(40000 * ((j * 0.7548776662) % 1))
        T = max(200.0f0, 300 - 0.0065f0 * z)
        ρ = 1.2f0 * exp(-z / 8000)
        w = 2 * sind(long) * cosd(lat)
        q = ntuple(k -> (j + k) % 9 == 0 ? 0.0f0 : 10.0f0^(-2 - 36 * ((j * k * 0.5698402910) % 1)), 4)
        q_tot = max(1.0f-5, 0.02f0 * exp(-z / 2500)) + sum(q)
        x[:, j] .= (ρ, T, w, q_tot, q...)
    end
    return CuArray(x)
end

function ptx(f, args)
    tt = Tuple{map(a -> Core.Typeof(CUDA.cudaconvert(a)), args)...}
    job = GPUC.CompilerJob(GPUC.methodinstance(typeof(f), tt), CUDACORE.compiler_config(CUDA.device(); name = "mwe_grid"))
    return GPUC.JuliaContext() do ctx
        first(GPUC.compile(:asm, job))
    end
end

(; config_file, job_id) = CA.commandline_kwargs()
config = CA.AtmosConfig(config_file; job_id)
params = CA.ClimaAtmosParameters(config)
const CMP0 = CA.Parameters.microphysics_1m_params(params)
const THP = CA.Parameters.thermodynamics_params(params)
const NSUBS = config.parsed_args["microphysics_n_substeps"]
const OPTIONS = (; (pn => getproperty(CMP0.processes, pn) for pn in propertynames(CMP0.processes))...)
const TOML = config.toml_dict
without(off) = CMP.Microphysics1MParams(TOML; merge(OPTIONS, NamedTuple{Tuple(off)}(ntuple(_ -> nothing, length(off))))...)

function sweep(off)
    label = isempty(off) ? "all" : join(off, "-")
    args = (CUDA.zeros(Float32, 4, 1), CUDA.zeros(Float32, 8, 1), without(off), THP, 10.0f0, NSUBS)
    code = ptx(mwe_grid!, args)
    file = joinpath(OUT, "$label.ptx")
    write(file, code)
    report = strip(read(`python3 $TEST --sweep $CONFIG $file $(joinpath(OUT, label))`, String))
    rm(file)
    caps = [parse(Int, m[1]) for m in eachmatch(r"(?:^|; )(\d+): ", split(report, "hazards at ")[end])]
    return caps, "$(count("div.rn.f32", code)) divisions, $(count('\n', code)) lines of PTX; $report"
end

function results(cmp, maxregs, out, x)
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_grid" mwe_grid!(out, x, cmp, THP, 10.0f0, NSUBS)
    (; blocks, threads) = CUDA.launch_configuration(kernel.fun)
    return map(1:3) do _
        fill!(out, 0)
        kernel(out, x, cmp, THP, 10.0f0, NSUBS; threads, blocks)
        Array(out)
    end
end
ndiff(a, b) = count(i -> a[i] !== b[i], eachindex(a, b))

println(CUDA.name(CUDA.device()), "; rebuilt parameters have the type of ClimaAtmos's: ",
    typeof(without(Symbol[])) === typeof(CMP0), "; processes on: ",
    join([pn for pn in keys(OPTIONS) if OPTIONS[pn] !== nothing], ", "))
off = Symbol[]
(caps, report) = sweep(off)
println("all processes: $report")
flush(stdout)
order = [pn for pn in keys(OPTIONS) if OPTIONS[pn] !== nothing]
get(ENV, "ORDER", "") == "reverse" && reverse!(order)
for pn in order
    trial = vcat(off, pn)
    (trial_caps, trial_report) = try
        sweep(trial)
    catch err
        (Int[], "failed: $(sprint(showerror, err)[1:min(end, 200)])")
    end
    println("without $(join(trial, ", ")): $trial_report")
    flush(stdout)
    if !isempty(trial_caps)
        global off = trial
        global caps = trial_caps
    end
end
println("\nprocesses off: $(join(off, ", ")); hazards at caps $(join(caps, ' '))")
(x, out) = (inputs(2^20), CUDA.zeros(Float32, 4, 2^20))
cmp = without(off)
reference = results(cmp, nothing, out, x)
for cap in caps
    counts = map(r -> ndiff(r, reference[1]), results(cmp, cap, out, x))
    println("cap $cap: results differ from the uncapped ones at $(join(counts, ' ')) of $(length(reference[1])) values; ",
        "reruns without a cap differ at $(ndiff(reference[2], reference[1])) $(ndiff(reference[3], reference[1]))")
end

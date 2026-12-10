# Temporary check (not for merging): simplifies functions of CloudMicrophysics in the point-loop
# kernel of perf/cm_knockout.jl, with only the processes that build 1014 kept on (cloud ice melt and
# rain autoconversion), while the kernel keeps the ptxas hazard. Each override redefines one function
# with a trivial body (constant size distributions, a linear ice melt, a threshold autoconversion
# without blending, no early exits, no limiters, a latent heating without the division by c_p);
# it stays if, after compiling the kernel to PTX once, some cap from 24 below its register count to
# one below it still has a hazard, and the original definition, read from the source of
# CloudMicrophysics, is restored otherwise. ORDER=reverse tries the overrides in reverse order. The
# kernel with the overrides that stay then runs with and without each cap that has a hazard, three
# times each, on inputs that make divisions take their slow path.
#
# Usage: julia -t 8 --project=.buildkite perf/cm_override.jl <config args>
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx
import ClimaAtmos as CA
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics
import CloudMicrophysics.Microphysics1M as CM1

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const CUDACORE = loaded(:CUDACore)
const PTXAS = first(CUDACORE.CUDA_Compiler.ptxas().exec)
const OUT = mkpath(get(ENV, "SWEEP_OUT", "cm_override"))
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

const OFF = [:vapor_relaxation, :rain_snow_accretion, :cloud_ice_snow_accretion, :cloud_ice_rain_accretion,
    :cloud_liquid_snow_accretion, :cloud_liquid_rain_accretion, :snow_melt, :snow_autoconversion, :cloud_liquid_freezing]
const ROOT = dirname(pathof(CloudMicrophysics))
function original(file, needle)
    text = read(joinpath(ROOT, file), String)
    return first(Meta.parse(text, first(findfirst(needle, text))))
end
const OVERRIDES = [
    ("constant size distributions", CM1, original("Microphysics1M.jl", "@inline function size_distr_parameters(mp, micro, thermo)"),
        "@inline size_distr_parameters(mp, micro, thermo) = (; λ_inv_rai = 1.0f-4, n0_rai = 1.6f7, v0_rai = 1.0f0, " *
        "λ_inv_sno = 1.0f-4, n0_sno = 1.6f7, v0_sno = 1.0f0, λ_inv_icl = 1.0f-5, n0_icl = 1.0f7)"),
    ("linear ice melt", CM1, original("Microphysics1M.jl", "@inline function conv_q_icl_to_q_lcl(\n    ::CMP.CloudIceMelt"),
        "@inline conv_q_icl_to_q_lcl(::CMP.CloudIceMelt, mp, tps, micro, thermo, sd = size_distr_parameters(mp, micro, thermo)) = " *
        "ifelse((micro.q_icl > 1.0f-13) & (thermo.T > 273.15f0), (thermo.T - 273.15f0) * 1.0f-6 / thermo.ρ, 0.0f0)"),
    ("threshold autoconversion", CM1, original("Microphysics1M.jl", "@inline function conv_q_lcl_to_q_rai(opt::CMP.Kessler1M"),
        "@inline conv_q_lcl_to_q_rai(opt::CMP.Kessler1M, mp, tps, micro, thermo) = max(micro.q_lcl - 5.0f-4, 0.0f0) / 1000.0f0"),
    ("no early exit without rates", BMT, original("BulkMicrophysicsTendencies.jl", "@inline function no_rates(\n"),
        "@inline no_rates(::Microphysics1Moment, mp::CMP.Microphysics1MParams, tps, T_hi, q_lcl, q_icl, q_rai, q_sno, " *
        "ϵ_precip = UT.ϵ_numerics(T_hi)) = false"),
    ("no early exit when clear", BMT, original("BulkMicrophysicsTendencies.jl", "@inline function _clear_and_subsaturated_1m("),
        "@inline _clear_and_subsaturated_1m(mp::CMP.Microphysics1MParams, tps, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno) = false"),
    ("no limiters", BMT, original("BulkMicrophysicsTendencies.jl", "@inline function _limiter_factors("),
        "@inline _limiter_factors(mp, tps, lin, Dpc, Dcol, q, q1, sf, q_tot, Δt) = " *
        "(; α_cap = one(eltype(q)), f_lim = one(eltype(q)), f_k = one.(q))"),
    ("no uniform scaling", BMT, original("BulkMicrophysicsTendencies.jl", "@inline function _uniform_scale("),
        "@inline _uniform_scale(mp, tps, q, q2, q_tot, Δt) = one(eltype(q))"),
    ("latent heating without the division", BMT, original("BulkMicrophysicsTendencies.jl", "@inline function _latent_heating("),
        "@inline _latent_heating(Δq::Condensates1M, tps) = 2.5f3 * (Δq.q_lcl + Δq.q_rai) + 2.8f3 * (Δq.q_icl + Δq.q_sno)"),
]
apply!(k, on) = Core.eval(OVERRIDES[k][2], on ? Meta.parse(OVERRIDES[k][4]) : OVERRIDES[k][3])

println(CUDA.name(CUDA.device()), "; rebuilt parameters have the type of ClimaAtmos's: ",
    typeof(without(Symbol[])) === typeof(CMP0), "; rain autoconversion: ", typeof(OPTIONS.rain_autoconversion))
(caps, report) = Base.invokelatest(sweep, OFF)
println("no overrides: $report")
flush(stdout)
order = collect(eachindex(OVERRIDES))
get(ENV, "ORDER", "") == "reverse" && reverse!(order)
kept = Int[]
for k in order
    apply!(k, true)
    (trial_caps, trial_report) = try
        Base.invokelatest(sweep, OFF)
    catch err
        (Int[], "failed: $(sprint(showerror, err)[1:min(end, 300)])")
    end
    println("with $(join(map(j -> OVERRIDES[j][1], vcat(kept, k)), ", ")): $trial_report")
    flush(stdout)
    if isempty(trial_caps)
        apply!(k, false)
    else
        push!(kept, k)
        global caps = trial_caps
    end
end
println("\noverrides kept: $(join(map(j -> OVERRIDES[j][1], kept), ", ")); hazards at caps $(join(caps, ' '))")
Base.invokelatest() do
    (x, out) = (inputs(2^20), CUDA.zeros(Float32, 4, 2^20))
    cmp = without(OFF)
    reference = results(cmp, nothing, out, x)
    for cap in caps
        counts = map(r -> ndiff(r, reference[1]), results(cmp, cap, out, x))
        println("cap $cap: results differ from the uncapped ones at $(join(counts, ' ')) of $(length(reference[1])) values; ",
            "reruns without a cap differ at $(ndiff(reference[2], reference[1])) $(ndiff(reference[3], reference[1]))")
    end
end

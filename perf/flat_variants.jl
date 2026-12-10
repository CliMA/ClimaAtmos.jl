# Temporary check (not for merging): the point-loop kernel with the microphysics of perf/cm_flat.jl
# (written out without CloudMicrophysics, with ClimaAtmos's parameter values), next to the kernel with
# CloudMicrophysics and the overrides that build 1015 kept, and variants of the written-out kernel
# that drop more of it. Each kernel is compiled to PTX once, and perf/ir_interesting.py compiles that
# PTX under every cap from 24 below its register count to one below it and checks each cubin. Kernels
# with hazards then run with and without each cap that has a hazard, three times each, on inputs
# that make divisions take their slow path. The source of each variant is kept in the output.
#
# Usage: julia -t 8 --project=.buildkite perf/flat_variants.jl <config args>
include("cm_flat.jl")
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx
import ClimaAtmos as CA
import CloudMicrophysics
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.Common as CO
import CloudMicrophysics.Utilities as UT
const TDP = CA.Thermodynamics.Parameters

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const CUDACORE = loaded(:CUDACore)
const PTXAS = first(CUDACORE.CUDA_Compiler.ptxas().exec)
const OUT = mkpath(get(ENV, "SWEEP_OUT", "flat_variants"))
const TEST = joinpath(@__DIR__, "ir_interesting.py")
const CONFIG = joinpath(OUT, "config.json")
write(CONFIG, """{"ptxas": "$PTXAS", "nvdisasm": "$(joinpath(dirname(PTXAS), "nvdisasm"))",
    "ptxas_flags": ["--generate-line-info", "--verbose", "--gpu-name", "sm_60"],
    "kernel": "mwe_", "window": 24, "min_cap": 16, "threads": $(Threads.nthreads())}""")

const KERNEL = raw"""
load(x::AbstractMatrix, i) = ntuple(k -> @inbounds(x[k, i]), Val(8))

function mwe_flat!(out, x, dt, nsubs)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        (ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno) = load(x, i)
        q_lcl = max(0.0f0, q_lcl)
        q_icl = max(0.0f0, q_icl)
        q_rai = max(0.0f0, q_rai)
        q_sno = max(0.0f0, q_sno)
        q_tot = max(0.0f0, q_tot, q_lcl + q_icl + q_rai + q_sno)
        r = flat_tendencies(ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs)
        @inbounds out[1, i] = r[1]
        @inbounds out[2, i] = r[2]
        @inbounds out[3, i] = r[3]
        @inbounds out[4, i] = r[4]
        i += stride
    end
    return
end
"""

# Variants of the written-out microphysics, as replacements in its source.
const ZERO_TERMS = [
    "    z_l = 0.0f0 / max({q_min}, q[1])\n" => "    z_l = 0.0f0\n",
    "    z_i = 0.0f0 / max({q_min}, q[2])\n" => "    z_i = 0.0f0\n",
    "    z_r = S_cold / max({q_min}, q[3])\n" => "    z_r = 0.0f0\n",
    "    z_s = 0.0f0 / max({q_min}, q[4])\n" => "    z_s = 0.0f0\n",
]
const PLAIN_LOG1PEXP = ["@inline function log1pexp(x::Float32)\n" => "@inline log1pexp(x::Float32) = log1p(exp(x))\n@inline function log1pexp_thresholds(x::Float32)\n"]
const NO_BLEND = ["    blend = w₊^2 / (w₊^2 + {w_0}^2)\n" => "    blend = 0.0f0 * w₊\n"]
const INLINE_LOAD = ["load(x::AbstractMatrix, i) =" => "@inline load(x::AbstractMatrix, i) ="]
const VARIANTS = [
    "written out" => [],
    "without zero transfers" => ZERO_TERMS,
    "with a plain log1pexp" => PLAIN_LOG1PEXP,
    "without blending" => NO_BLEND,
    "with an inlined load" => INLINE_LOAD,
    "with all four simplifications" => vcat(ZERO_TERMS, PLAIN_LOG1PEXP, NO_BLEND, INLINE_LOAD),
]

(; config_file, job_id) = CA.commandline_kwargs()
config = CA.AtmosConfig(config_file; job_id)
params = CA.ClimaAtmosParameters(config)
const CMP0 = CA.Parameters.microphysics_1m_params(params)
const THP = CA.Parameters.thermodynamics_params(params)
const NSUBS = config.parsed_args["microphysics_n_substeps"]
const OPTIONS = (; (pn => getproperty(CMP0.processes, pn) for pn in propertynames(CMP0.processes))...)
const OFF = [:vapor_relaxation, :rain_snow_accretion, :cloud_ice_snow_accretion, :cloud_ice_rain_accretion,
    :cloud_liquid_snow_accretion, :cloud_liquid_rain_accretion, :snow_melt, :snow_autoconversion, :cloud_liquid_freezing]
const MP = CMP.Microphysics1MParams(config.toml_dict; merge(OPTIONS, NamedTuple{Tuple(OFF)}(ntuple(_ -> nothing, length(OFF))))...)
const PP = CMP.process_params(MP, CMP.Kessler1M())
const P = (; PP.w_0, PP.q_threshold_slow, PP.q_threshold_fast, PP.τ_slow, PP.τ_fast, PP.k,
    trnslt = CO.logistic_translation(PP.k), ϵ = UT.ϵ_numerics(Float32), q_min = TDP.q_min(THP),
    T_freeze = TDP.T_freeze(THP), T_snow = MP.temperature_rain_collision_snow, LH_v0 = TDP.LH_v0(THP),
    LH_s0 = TDP.LH_s0(THP), cp_d = TDP.cp_d(THP), MP.max_latent_heating_rate)
println(CUDA.name(CUDA.device()), "; nsubs = $NSUBS; parameters: $P")

# The overrides that build 1015 kept, for the kernel with CloudMicrophysics
const ROOT = dirname(pathof(CloudMicrophysics))
Core.eval(CM1, Meta.parse("@inline size_distr_parameters(mp, micro, thermo) = (; λ_inv_rai = 1.0f-4, n0_rai = 1.6f7, " *
    "v0_rai = 1.0f0, λ_inv_sno = 1.0f-4, n0_sno = 1.6f7, v0_sno = 1.0f0, λ_inv_icl = 1.0f-5, n0_icl = 1.0f7)"))
Core.eval(CM1, Meta.parse("@inline conv_q_icl_to_q_lcl(::CMP.CloudIceMelt, mp, tps, micro, thermo, " *
    "sd = size_distr_parameters(mp, micro, thermo)) = ifelse((micro.q_icl > 1.0f-13) & (thermo.T > 273.15f0), " *
    "(thermo.T - 273.15f0) * 1.0f-6 / thermo.ρ, 0.0f0)"))
Core.eval(BMT, Meta.parse("@inline no_rates(::Microphysics1Moment, mp::CMP.Microphysics1MParams, tps, T_hi, q_lcl, " *
    "q_icl, q_rai, q_sno, ϵ_precip = UT.ϵ_numerics(T_hi)) = false"))
Core.eval(BMT, Meta.parse("@inline _clear_and_subsaturated_1m(mp::CMP.Microphysics1MParams, tps, ρ, T, q_tot, q_lcl, " *
    "q_icl, q_rai, q_sno) = false"))
Core.eval(BMT, Meta.parse("@inline _limiter_factors(mp, tps, lin, Dpc, Dcol, q, q1, sf, q_tot, Δt) = " *
    "(; α_cap = one(eltype(q)), f_lim = one(eltype(q)), f_k = one.(q))"))

load(x::AbstractMatrix, i) = ntuple(k -> @inbounds(x[k, i]), Val(8))
function mwe_grid!(out, x, cmp, thp, dt, nsubs)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        (ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno) = load(x, i)
        q_lcl = max(0.0f0, q_lcl)
        q_icl = max(0.0f0, q_icl)
        q_rai = max(0.0f0, q_rai)
        q_sno = max(0.0f0, q_sno)
        q_tot = max(0.0f0, q_tot, q_lcl + q_icl + q_rai + q_sno)
        r = BMT.bulk_microphysics_tendencies(BMT.LinearizedAverage(), BMT.Microphysics1Moment(), cmp, thp,
            ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs)
        @inbounds out[1, i] = r.dq_lcl_dt
        @inbounds out[2, i] = r.dq_icl_dt
        @inbounds out[3, i] = r.dq_rai_dt
        @inbounds out[4, i] = r.dq_sno_dt
        i += stride
    end
    return
end

# The extreme inputs of perf/cm_grid.jl.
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

function results(f, args, maxregs, out, x)
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_grid" f(out, x, args...)
    (; blocks, threads) = CUDA.launch_configuration(kernel.fun)
    return map(1:3) do _
        fill!(out, 0)
        kernel(out, x, args...; threads, blocks)
        Array(out)
    end
end
ndiff(a, b) = count(i -> a[i] !== b[i], eachindex(a, b))

const X = inputs(2^20)
const Y = CUDA.zeros(Float32, 4, 2^20)
function study(label, f, args)
    code = ptx(f, (CUDA.zeros(Float32, 4, 1), CUDA.zeros(Float32, 8, 1), args...))
    file = joinpath(OUT, "$label.ptx")
    write(file, code)
    report = strip(read(`python3 $TEST --sweep $CONFIG $file $(joinpath(OUT, label))`, String))
    println("$label: $(count("div.rn.f32", code)) divisions, $(count('\n', code)) lines of PTX; $report")
    reference = results(f, args, nothing, Y, X)
    for m in eachmatch(r"(?:^|; )(\d+): ", split(report, "hazards at ")[end])
        cap = parse(Int, m[1])
        counts = map(r -> ndiff(r, reference[1]), results(f, args, cap, Y, X))
        println("    $label, cap $cap: results differ from the uncapped ones at $(join(counts, ' ')) of ",
            "$(length(reference[1])) values; reruns without a cap differ at ",
            "$(ndiff(reference[2], reference[1])) $(ndiff(reference[3], reference[1]))")
    end
    flush(stdout)
end

Base.invokelatest(study, "with_cloudmicrophysics", mwe_grid!, (MP, THP, 10.0f0, NSUBS))
for (name, replacements) in VARIANTS
    label = replace(name, ' ' => '_')
    source = flat_source(P, replace(TEMPLATE * KERNEL, replacements...))
    write(joinpath(OUT, "$label.jl"), source)
    m = Module()
    Core.eval(m, :(using CUDA: blockIdx, blockDim, gridDim, threadIdx))
    Base.include_string(m, source)
    Base.invokelatest(study, label, Base.invokelatest(getproperty, m, :mwe_flat!), (10.0f0, NSUBS))
end

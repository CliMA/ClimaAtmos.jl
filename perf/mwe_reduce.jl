# Temporary check (not for merging): reduces the kernel of perf/mwe_base.jl (the two-process
# microphysics written out in plain Julia, which build 1016 found to give wrong results under
# register caps 29 to 38 on a P100). Each step of STEPS rewrites the source; a step stays if, after
# compiling the kernel to PTX once, some cap from 24 below its register count to one below it still
# has a hazard (see perf/ir_interesting.py). ORDER=reverse tries the steps in reverse order. The
# reduced kernel then runs with and without each cap that has a hazard, three times each, on inputs
# that make divisions take their slow path, and its source is printed.
#
# Usage: julia -t 8 --project=perf/mwe_env perf/mwe_reduce.jl
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const CUDACORE = loaded(:CUDACore)
const PTXAS = first(CUDACORE.CUDA_Compiler.ptxas().exec)
const OUT = mkpath(get(ENV, "SWEEP_OUT", "mwe_reduce"))
const TEST = joinpath(@__DIR__, "ir_interesting.py")
const CONFIG = joinpath(OUT, "config.json")
write(CONFIG, """{"ptxas": "$PTXAS", "nvdisasm": "$(joinpath(dirname(PTXAS), "nvdisasm"))",
    "ptxas_flags": ["--generate-line-info", "--verbose", "--gpu-name", "sm_60"],
    "kernel": "mwe_", "window": 24, "min_cap": 16, "threads": $(Threads.nthreads())}""")

const OUTER_CLAMPS = """
        q_lcl = max(0.0f0, q_lcl)
        q_icl = max(0.0f0, q_icl)
        q_rai = max(0.0f0, q_rai)
        q_sno = max(0.0f0, q_sno)
        q_tot = max(0.0f0, q_tot, q_lcl + q_icl + q_rai + q_sno)
"""
const STEPS = [
    "no vapor sources" => ["    s_vap = 0.0f0 / Δt\n" => "    s_vap = 0.0f0\n"],
    "no ice melt" => ["    S_melt = ifelse((q_icl > 1.0f-13) & (T > 273.15f0), (T - 273.15f0) * 1.0f-6 / ρ₊, 0.0f0)\n" =>
        "    S_melt = 0.0f0\n"],
    "constant threshold" => ["    q_thr = 0.000375f0 + (0.000125f0 - 0.000375f0) * blend\n" => "    q_thr = 0.000375f0\n"],
    "constant timescale" => ["    τ = 3000.0f0 + (1200.0f0 - 3000.0f0) * blend\n" => "    τ = 3000.0f0\n"],
    "threshold autoconversion" => ["    result = (log1pexp(kt) / 10.0f0 - 4.540096f-6) * x_0_safe\n" =>
        "    result = max(x - q_thr, 0.0f0)\n"],
    "no edge cases in the autoconversion" => [
        "    return ifelse(x < 2.2737368f-13, 0.0f0, ifelse(q_thr < 2.2737368f-13, x, result)) / τ\n" =>
        "    return result / τ\n"],
    "no uniform scaling" => ["    g = min(g_heat, g_vap) / Δt\n" => "    g = 1.0f0 / Δt\n"],
    "no heating scale" => ["    g = min(g_heat, g_vap) / Δt\n" => "    g = g_vap / Δt\n"],
    "no vapor scale" => ["    g = min(g_heat, g_vap) / Δt\n" => "    g = g_heat / Δt\n"],
    "no temperature update" => ["        T += latent_heating(dq_dt) * Δt_sub\n" => ""],
    "no final division" => ["    return map((x, x₀) -> (x - x₀) / Δt, q, q₀)\n" => "    return q\n"],
    "no clamps in the kernel" => [OUTER_CLAMPS => ""],
    "no clamps in the substep loop" => ["        q = map(x -> max(x, 0.0f0), q)\n" => ""],
    "no clamps in the step" => ["    q = map(x -> max(x, 0.0f0), q_in)\n" => "    q = q_in\n"],
    "no clamps of the rates" => ["    (q_lcl, q_icl, q_rai, q_sno) = map(clamp0, q)\n" => "    (q_lcl, q_icl, q_rai, q_sno) = q\n"],
    "no density clamp" => ["    ρ₊ = clamp0(ρ)\n" => "    ρ₊ = ρ\n"],
    "diagonal precipitation solve" => [
        "    det_p = muladd(-A34, A43, A33 * A44)\n    y1 = (r1 * A44 - A34 * r2) / det_p\n    y2 = (A33 * r2 - A43 * r1) / det_p\n" =>
        "    y1 = r1 / A33\n    y2 = r2 / A44\n"],
    "diagonal cloud solve" => [
        "    det_c = muladd(-A12, A21, A11 * A22)\n    x1 = (b[1] * A22 - A12 * b[2]) / det_c\n    x2 = (A11 * b[2] - A21 * b[1]) / det_c\n" =>
        "    x1 = b[1] / A11\n    x2 = b[2] / A22\n"],
    "constant total water" => ["    q_v0 = max(q_tot - (((q[1] + q[2]) + q[3]) + q[4]), 0.0f0)\n" =>
        "    q_v0 = max(0.02f0 - (((q[1] + q[2]) + q[3]) + q[4]), 0.0f0)\n"],
    "no f_liq" => [
        "    f_liq = ifelse(T >= 273.15f0, 1.0f0, ifelse(T <= 272.15f0, 0.0f0, (T - 272.15f0) / (273.15f0 - 272.15f0)))\n" => "",
        "    S_cold = (1 - f_liq) * 0.0f0\n" => ""],
    "only the first output" => ["        @inbounds out[2, i] = r[2]\n" => "", "        @inbounds out[3, i] = r[3]\n" => "",
        "        @inbounds out[4, i] = r[4]\n" => ""],
    "only the third output" => ["        @inbounds out[1, i] = r[1]\n" => "", "        @inbounds out[2, i] = r[2]\n" => "",
        "        @inbounds out[4, i] = r[4]\n" => ""],
    "one point per thread" => ["    while i <= size(out, 2)\n" => "    if i <= size(out, 2)\n", "        i += stride\n" => ""],
]

function ptx(f, args)
    tt = Tuple{map(a -> Core.Typeof(CUDA.cudaconvert(a)), args)...}
    job = GPUC.CompilerJob(GPUC.methodinstance(typeof(f), tt), CUDACORE.compiler_config(CUDA.device(); name = "mwe_grid"))
    return GPUC.JuliaContext() do ctx
        first(GPUC.compile(:asm, job))
    end
end

function kernel_of(source)
    m = Module()
    Core.eval(m, :(using CUDA: blockIdx, blockDim, gridDim, threadIdx))
    Base.include_string(m, source)
    return Base.invokelatest(getproperty, m, :mwe_flat!)
end

const TRIES = Ref(0)
function hazard_caps(source)
    TRIES[] += 1
    f = kernel_of(source)
    code = Base.invokelatest(ptx, f, (CUDA.zeros(Float32, 4, 1), CUDA.zeros(Float32, 8, 1), 10.0f0, 3))
    file = joinpath(OUT, "try$(TRIES[]).ptx")
    write(file, code)
    report = strip(read(`python3 $TEST --sweep $CONFIG $file $(joinpath(OUT, "try$(TRIES[])"))`, String))
    rm(file)
    caps = [parse(Int, m[1]) for m in eachmatch(r"(?:^|; )(\d+): ", split(report, "hazards at ")[end])]
    return caps, "$(count("div.rn.f32", code)) divisions; $report"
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

function results(f, maxregs, out, x)
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_grid" f(out, x, 10.0f0, 3)
    (; blocks, threads) = CUDA.launch_configuration(kernel.fun)
    return map(1:3) do _
        fill!(out, 0)
        kernel(out, x, 10.0f0, 3; threads, blocks)
        Array(out)
    end
end
ndiff(a, b) = count(i -> a[i] !== b[i], eachindex(a, b))

println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()))
source = read(joinpath(@__DIR__, "mwe_base.jl"), String)
(caps, report) = hazard_caps(source)
println("base: $report")
order = collect(eachindex(STEPS))
get(ENV, "ORDER", "") == "reverse" && reverse!(order)
for k in order
    (name, replacements) = STEPS[k]
    if !all(((a, _),) -> occursin(a, source), replacements)
        println("$name: does not apply")
        continue
    end
    candidate = replace(source, replacements...)
    (trial_caps, trial_report) = try
        hazard_caps(candidate)
    catch err
        (Int[], "failed: $(sprint(showerror, err)[1:min(end, 300)])")
    end
    println("$name: $trial_report")
    flush(stdout)
    if !isempty(trial_caps)
        global source = candidate
        global caps = trial_caps
    end
end
write(joinpath(OUT, "reduced.jl"), source)
println("\n--- reduced kernel, hazards at caps $(join(caps, ' ')):\n$source")
f = kernel_of(source)
Base.invokelatest() do
    (x, out) = (inputs(2^20), CUDA.zeros(Float32, 4, 2^20))
    reference = results(f, nothing, out, x)
    for cap in caps
        counts = map(r -> ndiff(r, reference[1]), results(f, cap, out, x))
        println("cap $cap: results differ from the uncapped ones at $(join(counts, ' ')) of $(length(reference[1])) values; ",
            "reruns without a cap differ at $(ndiff(reference[2], reference[1])) $(ndiff(reference[3], reference[1]))")
    end
end

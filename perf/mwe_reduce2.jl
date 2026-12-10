# Temporary check (not for merging): reduces the kernel of perf/mwe_c.jl (a minimal example that
# gives wrong results under register caps 19 to 23 on a P100). Each step of STEPS rewrites the source
# of the kernel, or returns `nothing` if it does not apply; a step stays if, after compiling the
# kernel to PTX once, some cap from 24 below its register count to one below it still has a hazard
# (see perf/ir_interesting.py), and if the kernel under one of the first three such caps gives
# results that differ from the uncapped ones, in three runs on inputs that make divisions take their
# slow path. ORDER=reverse tries the steps in reverse order. The source of the reduced kernel is
# printed.
#
# Usage: julia -t 8 --project=perf/mwe_env perf/mwe_reduce2.jl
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

sub(pattern, replacement) = src -> occursin(pattern, src) ? replace(src, pattern => replacement) : nothing
subs(pairs...) = src -> all(((a, _),) -> occursin(a, src), pairs) ? replace(src, pairs...) : nothing
line(prefix, replacement) = src -> begin
    lines = split(src, '\n'; keepempty = true)
    k = findfirst(l -> startswith(l, prefix), lines)
    k === nothing ? nothing : replace(src, lines[k] * "\n" => replacement)
end
const STEPS = [
    "no heating limit" => line("    g = ifelse", "    g = 1.0f0 / Δt\n"),
    "no clamp before the loop" => sub("    q = map(x -> max(x, 0.0f0), q)\n    Δt_sub", "    Δt_sub"),
    "no clamp in the loop" => sub("        q = map(x -> max(x, 0.0f0), q)\n", ""),
    "no snow" => subs(
        "2.8344f6 * (Δ[2] + Δ[4])" => "2.8344f6 * Δ[2]",
        "    Δ = (q_lcl - q[1], q_icl - q[2], D_a * Δt * q_lcl, 0.0f0)\n" => "    Δ = (q_lcl - q[1], q_icl - q[2], D_a * Δt * q_lcl)\n",
        "(q_lcl, q_icl, q_rai, q_sno), Δt, nsub)" => "(q_lcl, q_icl, q_rai), Δt, nsub)",
        "        @inbounds out[4, i] = q[4]\n" => ""),
    "no density" => sub("(T - 273.15f0) * 1.0f-6 / ρ", "(T - 273.15f0) * 1.0f-6"),
    "melt without the ice threshold" => sub("ifelse((q[2] > 1.0f-13) & (T > 273.15f0), ", "ifelse(T > 273.15f0, "),
    "exp without log1p" => sub("log1p(exp(kt))", "exp(kt)"),
    "linear autoconversion" => sub("log1p(exp(kt))", "max(kt, 0.0f0)"),
    "no clamps in the autoconversion" => line("    x = max(max(0.0f0, q)", "    x = q\n"),
    "only rain stored" => subs("        @inbounds out[1, i] = q[1]\n" => "", "        @inbounds out[2, i] = q[2]\n" => "",
        "        @inbounds out[4, i] = q[4]\n" => ""),
    "no temperature update" => sub("        T += heating(dq_dt) * Δt_sub\n", ""),
    "no ice melt" => line("    S_melt = ", "    S_melt = 0.0f0\n"),
    "plain denominators" => subs("autoconversion(q[1]) / max(1.0f-10, q[1])" => "autoconversion(q[1]) / q[1]",
        "S_melt / max(1.0f-10, q[2])" => "S_melt / q[2]"),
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
    return Base.invokelatest(getproperty, m, :kernel!)
end

# The inputs of perf/mwe_c.jl.
function inputs(n)
    x = zeros(Float32, 6, n)
    for j in 1:n
        x[1, j] = 0.1f0 + 1.1f0 * Float32((j * 0.6180339887) % 1)
        x[2, j] = 200.0f0 + 100.0f0 * Float32((j * 0.7548776662) % 1)
        for k in 1:4
            x[2 + k, j] = (j + k) % 9 == 0 ? 0.0f0 : 10.0f0^(-2 - 36 * ((j * k * 0.5698402910) % 1))
        end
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

const X = inputs(2^20)
const Y = CUDA.zeros(Float32, 4, 2^20)

# The caps among the first three with hazards under which the kernel gives wrong results.
function wrong_caps(f, caps)
    reference = results(f, nothing, Y, X)
    return filter(caps[1:min(end, 3)]) do cap
        counts = map(r -> ndiff(r, reference[1]), results(f, cap, Y, X))
        println("    cap $cap: results differ from the uncapped ones at $(join(counts, ' ')) of $(length(reference[1])) values")
        any(>(0), counts)
    end
end

const TRIES = Ref(0)
function hazard_caps(source)
    TRIES[] += 1
    f = kernel_of(source)
    code = Base.invokelatest(ptx, f, (CUDA.zeros(Float32, 4, 1), CUDA.zeros(Float32, 6, 1), 10.0f0, 3))
    file = joinpath(OUT, "try$(TRIES[]).ptx")
    write(file, code)
    report = strip(read(`python3 $TEST --sweep $CONFIG $file $(joinpath(OUT, "try$(TRIES[])"))`, String))
    rm(file)
    caps = [parse(Int, m[1]) for m in eachmatch(r"(?:^|; )(\d+): ", split(report, "hazards at ")[end])]
    println("  $(count("div.rn.f32", code)) divisions; $report")
    return isempty(caps) ? caps : Base.invokelatest(wrong_caps, f, caps)
end

println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()))
full = read(joinpath(@__DIR__, "mwe_c.jl"), String)
source = full[first(findfirst("@inline function autoconversion", full)):(first(findfirst("# Inputs:", full)) - 1)]
println("base:")
caps = hazard_caps(source)
order = collect(eachindex(STEPS))
get(ENV, "ORDER", "") == "reverse" && reverse!(order)
for k in order
    (name, rewrite) = STEPS[k]
    candidate = rewrite(source)
    if candidate === nothing
        println("$name: does not apply")
        continue
    end
    println("$name:")
    trial_caps = try
        hazard_caps(candidate)
    catch err
        println("  failed: $(sprint(showerror, err)[1:min(end, 300)])")
        Int[]
    end
    println("  ", isempty(trial_caps) ? "dropped" : "kept, wrong results under caps $(join(trial_caps, ' '))")
    flush(stdout)
    if !isempty(trial_caps)
        global source = candidate
        global caps = trial_caps
    end
end
write(joinpath(OUT, "reduced.jl"), source)
println("\n--- reduced kernel, wrong results under caps $(join(caps, ' ')):\n$source")

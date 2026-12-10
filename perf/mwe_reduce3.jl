# Temporary check (not for merging): simplifies perf/mwe_r1.jl, the minimal example of the ptxas
# restore race with every helper function inlined except `substeps`, with the steps of
# perf/mwe_steps3.jl. Each step maps the script to candidate scripts, and the first candidate that
# still gives wrong results replaces the script. A candidate gives wrong results if, after compiling
# its kernel to PTX once, some cap from 24 below its register count to one below it has a hazard
# (see perf/ir_interesting.py), and if its own `results` under one of the first three such caps
# differ from those without a cap. The reduced script is written to mwe_reduce3/reduced.jl.
#
# Usage: julia -t 8 --project=perf/mwe_env perf/mwe_reduce3.jl
import CUDA

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const CUDACORE = loaded(:CUDACore)
const PTXAS = first(CUDACORE.CUDA_Compiler.ptxas().exec)
const OUT = mkpath(get(ENV, "SWEEP_OUT", "mwe_reduce3"))
const TEST = joinpath(@__DIR__, "ir_interesting.py")
const CONFIG = joinpath(OUT, "config.json")
write(CONFIG, """{"ptxas": "$PTXAS", "nvdisasm": "$(joinpath(dirname(PTXAS), "nvdisasm"))",
    "ptxas_flags": ["--generate-line-info", "--verbose", "--gpu-name", "sm_60"],
    "kernel": "mwe_", "window": 24, "min_cap": 16, "threads": $(Threads.nthreads())}""")
include(joinpath(@__DIR__, "mwe_steps3.jl"))

function ptx(f, args)
    tt = Tuple{map(a -> Core.Typeof(CUDA.cudaconvert(a)), args)...}
    job = GPUC.CompilerJob(GPUC.methodinstance(typeof(f), tt), CUDACORE.compiler_config(CUDA.device(); name = "mwe_grid"))
    return GPUC.JuliaContext() do ctx
        first(GPUC.compile(:asm, job))
    end
end

# The definitions of the script and its `(x, out) = ...` line, evaluated in a new module.
function evaluate(source)
    cut = first(findfirst("\n(x, out) = ", source))
    m = Module()
    Base.include_string(m, source[1:cut])
    Base.include_string(m, source[(cut + 1):findnext('\n', source, cut + 1)])
    return m
end

global_of(m, name) = Base.invokelatest(getproperty, m, name)

function static_caps(m, source, tag)
    call = match(r"@cuda [^\n]*kernel!\(([^)]*)\)", source)[1]
    args = Core.eval(m, Meta.parse("($call,)"))
    code = Base.invokelatest(ptx, global_of(m, :kernel!), args)
    file = joinpath(OUT, "$tag.ptx")
    write(file, code)
    report = strip(read(`python3 $TEST --sweep $CONFIG $file $(joinpath(OUT, tag))`, String))
    rm(file)
    println("  $(count("div.rn.f32", code)) divisions; $report")
    return [parse(Int, c[1]) for c in eachmatch(r"(?:^|; )(\d+): ", split(report, "hazards at ")[end])]
end

function wrong_caps(m, caps)
    (results, out, x) = map(name -> global_of(m, name), (:results, :out, :x))
    reference = first(first(Base.invokelatest(results, nothing, out, x)))
    return filter(caps[1:min(end, 3)]) do cap
        (runs, registers) = Base.invokelatest(results, cap, out, x)
        counts = [count(r .!== reference) for r in runs]
        println("    cap $cap: $registers registers, results differ at $counts of $(length(reference)) values")
        any(>(0), counts)
    end
end

function test(source, tag)
    m = evaluate(source)
    try
        caps = static_caps(m, source, tag)
        return isempty(caps) ? caps : wrong_caps(m, caps)
    finally
        foreach(name -> CUDA.unsafe_free!(global_of(m, name)), (:out, :x))
        GC.gc()
    end
end

println(CUDA.name(CUDA.device()))
source = read(joinpath(@__DIR__, "mwe_r1.jl"), String)
println("base:")
caps = test(source, "base")
tries = 0
for (name, step) in STEPS
    candidates = step(source)
    if isempty(candidates)
        println("$name: does not apply")
        continue
    end
    for (k, candidate) in enumerate(candidates)
        println("$name ($k of $(length(candidates))):")
        global tries += 1
        trial = try
            test(candidate, "try$tries")
        catch err
            println("  failed: $(first(sprint(showerror, err), 300))")
            Int[]
        end
        println("  ", isempty(trial) ? "dropped" : "kept, wrong results under caps $(join(trial, ' '))")
        flush(stdout)
        if !isempty(trial)
            global (source, caps) = (candidate, trial)
            break
        end
    end
end
write(joinpath(OUT, "reduced.jl"), source)
println("\n--- reduced example, wrong results under caps $(join(caps, ' ')):\n$source")

# Temporary check (not for merging): simplifies perf/mwe_r1.jl, the minimal example of the ptxas
# restore race with every helper function inlined except `substeps`, with the steps of
# perf/mwe_steps4.jl. Each step maps the script to candidate scripts, and the first candidate that
# passes replaces the script. A candidate passes if its own sweep, run in a separate process under
# every cap from 16 to one above its register count, completes, repeats exactly without a cap, and
# gives at least THRESHOLD wrong values in each run under some cap. The hazards that
# perf/ir_interesting.py finds in each candidate are printed. The reduced script is written to
# mwe_reduce4/reduced.jl.
#
# Usage: julia -t 8 --project=perf/mwe_env perf/mwe_reduce4.jl
import CUDA

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const CUDACORE = loaded(:CUDACore)
const PTXAS = first(CUDACORE.CUDA_Compiler.ptxas().exec)
const OUT = mkpath(get(ENV, "SWEEP_OUT", "mwe_reduce4"))
const TEST = joinpath(@__DIR__, "ir_interesting.py")
const CONFIG = joinpath(OUT, "config.json")
const THRESHOLD = 10_000
const DEADLINE = time() + 85 * 60
write(CONFIG, """{"ptxas": "$PTXAS", "nvdisasm": "$(joinpath(dirname(PTXAS), "nvdisasm"))",
    "ptxas_flags": ["--generate-line-info", "--verbose", "--gpu-name", "sm_60"],
    "kernel": "mwe_", "window": 24, "min_cap": 16, "threads": $(Threads.nthreads())}""")
include(joinpath(@__DIR__, "mwe_steps4.jl"))

function ptx(f, args)
    tt = Tuple{map(a -> Core.Typeof(CUDA.cudaconvert(a)), args)...}
    job = GPUC.CompilerJob(GPUC.methodinstance(typeof(f), tt), CUDACORE.compiler_config(CUDA.device(); name = "mwe_grid"))
    return GPUC.JuliaContext() do ctx
        first(GPUC.compile(:asm, job))
    end
end

# The register count and static hazards of the script's kernel, compiled with arguments as small as
# those of its `(x, out) = ...` line allow.
function static_report(source, tag)
    cut = first(findfirst("\n(x, out) = ", source))
    m = Module()
    Base.include_string(m, source[1:cut])
    Base.include_string(m, replace(source[(cut + 1):findnext('\n', source, cut + 1)], "2^20" => "2"))
    call = match(r"@cuda [^\n]*kernel!\(([^)]*)\)", source)[1]
    args = Core.eval(m, Meta.parse("($call,)"))
    code = Base.invokelatest(ptx, Base.invokelatest(getproperty, m, :kernel!), args)
    file = joinpath(OUT, "$tag.ptx")
    write(file, code)
    report = strip(read(`python3 $TEST --sweep $CONFIG $file $(joinpath(OUT, tag))`, String))
    return parse(Int, match(r"^(\d+) registers", report)[1]), "$(count("div.rn.f32", code)) divisions; $report"
end

# Runs the script in a separate process, with its cap sweep ending one above its register count.
function sweep(source, registers, tag)
    file = joinpath(OUT, "$tag.jl")
    write(file, replace(source, "for cap in 16:40" => "for cap in 16:$(registers + 1)"))
    log = joinpath(OUT, "$tag.log")
    cmd = `$(Base.julia_cmd()) --color=no --project=$(Base.active_project()) $file`
    p = run(pipeline(ignorestatus(cmd); stdout = log, stderr = "$log.err"); wait = false)
    timedwait(() -> process_exited(p), 900.0) === :timed_out && kill(p)
    wait(p)
    return success(p), read(log, String), read("$log.err", String)
end

# The caps under which every run gives at least THRESHOLD wrong values, if the sweep completed and
# its uncapped reruns repeat exactly.
function strong_caps(ok, text, err)
    rows = [(parse(Int, m[1]), parse(Int, m[2]), parse.(Int, [m[3], m[4], m[5]])) for m in
            eachmatch(r"cap (\d+): (\d+) registers, results differ at \[(\d+), (\d+), (\d+)\]", text)]
    wrong = filter(r -> any(>(0), r[3]), rows)
    println("    ", isempty(wrong) ? "no wrong results" :
        join(("cap $(r[1]) ($(r[2]) registers): $(join(r[3], '/'))" for r in wrong), "; "))
    if !ok
        lines = split(err, '\n')
        k = something(findfirst(l -> occursin("ERROR", l), lines), lastindex(lines))
        println("    the sweep failed after ", isempty(rows) ? "no caps" : "cap $(rows[end][1])", ": ", first(lines[k], 200))
        return Int[]
    end
    nocap = match(r"no cap: (\d+) registers, reruns differ at \[(\d+), (\d+)\]", text)
    if nocap === nothing || parse(Int, nocap[2]) > 0 || parse(Int, nocap[3]) > 0
        println("    the uncapped reruns are missing or differ")
        return Int[]
    end
    return [r[1] for r in rows if minimum(r[3]) >= THRESHOLD]
end

function test(source, tag)
    (registers, report) = static_report(source, tag)
    println("  ", report)
    return strong_caps(sweep(source, registers, tag)...)
end

println(CUDA.name(CUDA.device()))
source = read(joinpath(@__DIR__, "mwe_r1.jl"), String)
println("base:")
caps = test(source, "base")
println("  ", isempty(caps) ? "the base fails" : "wrong results under caps $(join(caps, ' '))")
tries = 0
for (name, step) in STEPS
    candidates = step(source)
    if isempty(candidates)
        println("$name: does not apply")
        continue
    end
    if time() > DEADLINE
        println("$name: skipped, out of time")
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
        println("  ", isempty(trial) ? "dropped" : "kept, at least $THRESHOLD wrong values under caps $(join(trial, ' '))")
        flush(stdout)
        if !isempty(trial)
            global (source, caps) = (candidate, trial)
            break
        end
    end
end
write(joinpath(OUT, "reduced.jl"), source)
println("\n--- reduced example, at least $THRESHOLD wrong values under caps $(join(caps, ' ')):\n$source")

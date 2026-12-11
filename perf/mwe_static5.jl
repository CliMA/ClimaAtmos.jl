# Temporary check (not for merging): the hazards that perf/ir_interesting.py finds in the `kernel!`
# of the given script, which takes two 2-row Float32 matrices, under every cap from 24 below its
# register count to one below it.
#
# Usage: julia -t 8 --project=perf/mwe_env perf/mwe_static5.jl perf/mwe_final2.jl
import CUDA

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const CUDACORE = loaded(:CUDACore)
const PTXAS = first(CUDACORE.CUDA_Compiler.ptxas().exec)
const OUT = mkpath(get(ENV, "SWEEP_OUT", "mwe_static5"))
const TEST = joinpath(@__DIR__, "ir_interesting.py")
const CONFIG = joinpath(OUT, "config.json")
write(CONFIG, """{"ptxas": "$PTXAS", "nvdisasm": "$(joinpath(dirname(PTXAS), "nvdisasm"))",
    "ptxas_flags": ["--generate-line-info", "--verbose", "--gpu-name", "sm_60"],
    "kernel": "mwe_", "window": 24, "min_cap": 16, "threads": $(Threads.nthreads())}""")

function ptx(f, args)
    tt = Tuple{map(a -> Core.Typeof(CUDA.cudaconvert(a)), args)...}
    job = GPUC.CompilerJob(GPUC.methodinstance(typeof(f), tt), CUDACORE.compiler_config(CUDA.device(); name = "mwe_kernel"))
    return GPUC.JuliaContext() do ctx
        first(GPUC.compile(:asm, job))
    end
end

src = read(ARGS[1], String)
start = first(findfirst("function kernel!", src))
m = Module()
Core.eval(m, :(using CUDA))
Base.include_string(m, src[start:last(findnext("\nend\n", src, start))])
code = Base.invokelatest(ptx, Base.invokelatest(getproperty, m, :kernel!), (CUDA.zeros(Float32, 2, 1), CUDA.zeros(Float32, 2, 1)))
file = joinpath(OUT, "kernel.ptx")
write(file, code)
report = strip(read(`python3 $TEST --sweep $CONFIG $file $(joinpath(OUT, "kernel"))`, String))
println("$(basename(ARGS[1])): $(count("div.rn.f32", code)) divisions; $report")

# Temporary check (not for merging): the hazards that perf/ir_interesting.py finds in the kernels of
# the given examples (perf/mwe_a.jl, perf/mwe_b.jl and perf/mwe_c.jl by default), under every cap
# from 24 below their register count to one below it.
#
# Usage: julia -t 8 --project=perf/mwe_env perf/mwe_static.jl [mwe_final mwe_final_nozero]
import CUDA
using CUDA: CuArray, blockIdx, blockDim, gridDim, threadIdx

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const CUDACORE = loaded(:CUDACore)
const PTXAS = first(CUDACORE.CUDA_Compiler.ptxas().exec)
const OUT = mkpath(get(ENV, "SWEEP_OUT", "mwe_static"))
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

for name in (isempty(ARGS) ? ("mwe_a", "mwe_b", "mwe_c") : ARGS)
    src = read(joinpath(@__DIR__, "$name.jl"), String)
    kernel = src[findfirst("@inline function autoconversion", src)[1]:(findfirst("# Inputs:", src)[1] - 1)]
    m = Module()
    Core.eval(m, :(using CUDA: blockIdx, blockDim, gridDim, threadIdx))
    Base.include_string(m, kernel)
    nrows = parse(Int, match(r"Val\((\d+)\)", kernel)[1])
    out = occursin("length(out)", kernel) ? CUDA.zeros(Float32, 1) : CUDA.zeros(Float32, 4, 1)
    f = Base.invokelatest(getproperty, m, :kernel!)
    code = Base.invokelatest(ptx, f, (out, CUDA.zeros(Float32, nrows, 1), 10.0f0, 3))
    file = joinpath(OUT, "$name.ptx")
    write(file, code)
    report = strip(read(`python3 $TEST --sweep $CONFIG $file $(joinpath(OUT, name))`, String))
    println("$name: $(count("div.rn.f32", code)) divisions; $report")
    flush(stdout)
end

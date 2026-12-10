# Temporary check (not for merging): random kernels for the ptxas miscompilation on sm_60 under
# register caps. Each thread of one wave of blocks takes the points i, i + stride, ..., as a
# ClimaCore point loop does. For each point, the kernel loads P inputs and C carried values, through
# a function that is not inlined, as the kernel of perf/cm_grid.jl does, and an
# inner loop of `nsub` iterations clamps the carried values at zero, evaluates S random statements,
# and carries C of their values to the next iteration. Each statement defines a new value from
# earlier ones, mostly recent ones: a division `a / (1 + b * b)`, a weighted mean, a minimum, a
# maximum, or a selection `ifelse(a < b, c, d)`. None of these leaves the range of its operands, so
# subnormal inputs keep every value subnormal, and every division takes its slow path. For each seed
# in SEEDS, the script compiles the kernel to PTX once, and perf/ir_interesting.py compiles that
# PTX under every cap from 24 below its register count to one below it, and checks each cubin.
# Kernels with hazards also run with and without the cap, three times each, on subnormal inputs.
#
# Usage: SEEDS=1:100 julia -t 8 --project=perf/mwe_env perf/div_fuzz.jl
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx
using Random: Xoshiro, randexp

loaded(name) = only(filter(m -> nameof(m) === name, collect(values(Base.loaded_modules))))
const GPUC = loaded(:GPUCompiler)
const CUDACORE = loaded(:CUDACore)
const PTXAS = first(CUDACORE.CUDA_Compiler.ptxas().exec)
const OUT = mkpath(get(ENV, "SWEEP_OUT", "div_fuzz"))
const TEST = joinpath(@__DIR__, "ir_interesting.py")
const CONFIG = joinpath(OUT, "config.json")
write(CONFIG, """{"ptxas": "$PTXAS", "nvdisasm": "$(joinpath(dirname(PTXAS), "nvdisasm"))",
    "ptxas_flags": ["--generate-line-info", "--verbose", "--gpu-name", "sm_60"],
    "kernel": "mwe_", "window": 24, "min_cap": 16, "threads": $(Threads.nthreads())}""")

@noinline load(x, i, ::Val{M}) where {M} = ntuple(k -> @inbounds(x[k, i]), Val(M))

struct Program
    P::Int
    C::Int
    ops::Vector{Symbol}
    args::Vector{Vector{Int}}
    weights::Vector{Float32}
    updates::Vector{Int}
end

function generate(seed)
    rng = Xoshiro(seed)
    P = rand(rng, (4, 8, 16, 24))
    C = rand(rng, (2, 4, 8))
    S = rand(rng, (60, 100, 160, 240))
    share = rand(rng, (0.2, 0.35, 0.5))
    window = rand(rng, (6, 12, 24))
    (ops, args, weights) = (Symbol[], Vector{Int}[], Float32[])
    for s in 1:S
        n = P + C + s - 1
        pick() = rand(rng) < 0.2 ? rand(rng, 1:n) : max(1, n - floor(Int, randexp(rng) * window))
        op = rand(rng) < share ? :div : rand(rng, (:mean, :max, :min, :sel))
        push!(ops, op)
        push!(args, [pick() for _ in 1:(op === :sel ? 4 : 2)])
        push!(weights, Float32(rand(rng, 1:7)) / 8)
    end
    updates = [P + C + S - rand(rng, 0:min(S - 1, 2C)) for _ in 1:C]
    return Program(P, C, ops, args, weights, updates)
end

value(p, id) = id <= p.P ? Symbol(:p, id) : id <= p.P + p.C ? Symbol(:c, id - p.P) : Symbol(:t, id - p.P - p.C)

function statement(p, s)
    (op, a, w) = (p.ops[s], map(id -> value(p, id), p.args[s]), p.weights[s])
    rhs = op === :copy ? a[1] : op === :div ? :($(a[1]) / (1.0f0 + $(a[2]) * $(a[2]))) :
        op === :mean ? :($w * $(a[1]) + $(1 - w) * $(a[2])) :
        op === :max ? :(max($(a[1]), $(a[2]))) :
        op === :min ? :(min($(a[1]), $(a[2]))) : :(ifelse($(a[1]) < $(a[2]), $(a[3]), $(a[4])))
    return :($(value(p, p.P + p.C + s)) = $rhs)
end

function kernel_expr(p, name)
    carried = [Symbol(:c, j) for j in 1:p.C]
    loaded = [value(p, k) for k in 1:(p.P + p.C)]
    loads = [:(($(loaded...),) = load(x, i, Val($(p.P + p.C))))]
    clamps = [:($c = max($c, 0.0f0)) for c in carried]
    body = [statement(p, s) for s in eachindex(p.ops)]
    updates = [:($(carried[j]) = $(value(p, p.updates[j]))) for j in 1:p.C]
    stores = [:(@inbounds out[$j, i] = $(carried[j])) for j in 1:p.C]
    return :(function $name(out, x, nsub)
        stride = gridDim().x * blockDim().x
        i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
        while i <= size(out, 2)
            $(loads...)
            for _ in 1:nsub
                $(clamps...)
                $(body...)
                $(updates...)
            end
            $(stores...)
            i += stride
        end
        return
    end)
end

# The inputs of each point: subnormal (below floatmin(Float32), about 1.2e-38) in two of three
# points, zero in one of nine, and in [1, 2) otherwise.
function inputs(m, n)
    x = Array{Float32}(undef, m, n)
    for j in 1:n, k in 1:m
        v = 1 + Float32((7 * k + 3 * j) % 64) / 64
        x[k, j] = (j + k) % 9 == 0 ? 0.0f0 : j % 3 != 0 ? v * 1.0f-39 : v
    end
    return CuArray(x)
end

function ptx(f, args)
    tt = Tuple{map(a -> Core.Typeof(CUDA.cudaconvert(a)), args)...}
    job = GPUC.CompilerJob(GPUC.methodinstance(typeof(f), tt), CUDACORE.compiler_config(CUDA.device(); name = "mwe_fuzz"))
    return GPUC.JuliaContext() do ctx
        first(GPUC.compile(:asm, job))
    end
end

function results(f, maxregs, out, x)
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_fuzz" f(out, x, 3)
    (; blocks, threads) = CUDA.launch_configuration(kernel.fun)
    return map(1:3) do _
        fill!(out, 0)
        kernel(out, x, 3; threads, blocks)
        Array(out)
    end
end
ndiff(a, b) = count(i -> a[i] !== b[i], eachindex(a, b))

function study(seed, p, f, source)
    dir = joinpath(OUT, "seed$seed")
    file = joinpath(OUT, "seed$seed.ptx")
    write(file, ptx(f, (CUDA.zeros(Float32, 1, 1), CUDA.zeros(Float32, 1, 1), 3)))
    report = strip(read(`python3 $TEST --sweep $CONFIG $file $dir`, String))
    rm(file)
    println("seed $seed: P = $(p.P), C = $(p.C), S = $(length(p.ops)), $(count(==(:div), p.ops)) divisions; $report")
    isdir(dir) || return
    write(joinpath(dir, "kernel.jl"), source)
    (x, out) = (inputs(p.P + p.C, 2^20), CUDA.zeros(Float32, p.C, 2^20))
    reference = results(f, nothing, out, x)
    for m in eachmatch(r"(?:^|; )(\d+): ", split(report, "hazards at ")[end])
        cap = parse(Int, m[1])
        counts = map(r -> ndiff(r, reference[1]), results(f, cap, out, x))
        println("    seed $seed, cap $cap: results differ from the uncapped ones at $(join(counts, ' ')) ",
            "of $(length(reference[1])) values; reruns without a cap differ at ",
            "$(ndiff(reference[2], reference[1])) $(ndiff(reference[3], reference[1]))")
    end
end

println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()), ", ",
    Threads.nthreads(), " threads")
for seed in eval(Meta.parse(get(ENV, "SEEDS", "1:20")))
    p = generate(seed)
    def = kernel_expr(p, Symbol(:mwe_fuzz_, seed, :!))
    f = Core.eval(Main, def)
    try
        Base.invokelatest(study, seed, p, f, string(Base.remove_linenums!(def)))
    catch err
        println("seed $seed: ", sprint(showerror, err)[1:min(end, 300)])
    end
    flush(stdout)
end

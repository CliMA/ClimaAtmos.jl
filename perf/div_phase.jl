# Temporary check (not for merging): minimal kernels for the ptxas miscompilation on sm_60 under
# register caps, built so that the registers live across some call of the slow path of
# `div.rn.f32` outnumber those live across any one call. Each thread of one wave of blocks takes the
# points i, i + stride, ..., as a ClimaCore point loop does. For each point, an inner loop of `nsub`
# iterations carries N values, which it clamps at zero first thing in every iteration. Each
# iteration then derives K values a from them and updates a with two sweeps of K divisions, mixes a
# into K values b, updates b with two more sweeps, and folds b back into N values. With T = 1, a
# last division then updates the first of the N values, with only the other N - 1 live across it,
# so the registers that the slow path borrows are likely dead across that call. The
# values a are live across the first 2K divisions, and the values b across the last 2K, but all of
# them are live while a is mixed into b, so a and b take different registers. VARIANTS lists the
# triples (K, N, T), as "K:N:T" separated by spaces. Each kernel runs without a register cap and under each
# cap from 24 below its register count to one below it, three times, and each result is compared
# with the uncapped one. A wrapper keeps the cubin of each compiled kernel, and
# perf/ir_interesting.py lists the registers that a slow path restores with an LDL that is still
# pending when the kernel reads or writes them.
#
# Usage: VARIANTS="16:4:1 24:4:0" julia --project=perf/mwe_env perf/div_phase.jl
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx

@inline load(x, i, ::Val{N}) where {N} = ntuple(k -> @inbounds(x[k, i]), Val(N))
@inline store!(out, i, q::NTuple{N}) where {N} = ntuple(k -> (@inbounds out[k, i] = q[k]), Val(N))

# A sweep updates every value with the next one. For subnormal values, the quotient is subnormal,
# so the division takes its slow path, and the values stay subnormal.
@inline sweep(v::NTuple{K}) where {K} = ntuple(k -> 0.5f0 * v[k] + 0.25f0 * (v[k % K + 1] / (1 + v[k])), Val(K))

# K values from the N values, and the N values back from the K values, as the sums of the values
# k, k + N, ..., so K must be a multiple of N.
@inline expand(q::NTuple{N}, ::Val{K}) where {N, K} = ntuple(k -> q[(k - 1) % N + 1] * Float32(48 + k) / 64, Val(K))
@inline fold(b::NTuple{K}, ::Val{N}) where {K, N} = ntuple(k -> sum(ntuple(j -> b[k + (j - 1) * N], Val(K ÷ N))), Val(N))

@inline tail(q, ::Val{0}) = q
@inline tail(q, ::Val{1}) = Base.setindex(q, 0.5f0 * q[1] + 0.25f0 * (q[2] / (1 + q[1])), 1)

# Each value of b takes all values of a with its own weights, which differ for every pair (k, j)
# with K < 61, and which keep subnormal values subnormal.
@inline weighted(a::NTuple{K}, k) where {K} = sum(ntuple(j -> a[j] * Float32(1 + (k * j) % 61) / 2048, Val(K)))
@inline mix(a::NTuple{K}) where {K} = ntuple(@inline(k -> weighted(a, k)), Val(K))

function mwe_phase!(out, x, nsub, ::Val{K}, ::Val{N}, ::Val{T}) where {K, N, T}
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        q = load(x, i, Val(N))
        for _ in 1:nsub
            q = map(v -> max(v, 0.0f0), q)
            a = sweep(sweep(expand(q, Val(K))))
            b = sweep(sweep(mix(a)))
            q = tail(fold(b, Val(N)), Val(T))
        end
        store!(out, i, q)
        i += stride
    end
    return
end

# The N values of each point: subnormal (below floatmin(Float32), about 1.2e-38) in two of three
# points, zero in one of nine, and in [1, 2) otherwise.
function inputs(N, n)
    x = Array{Float32}(undef, N, n)
    for j in 1:n, k in 1:N
        v = 1 + Float32((7 * k + 3 * j) % 64) / 64
        x[k, j] = (j + k) % 9 == 0 ? 0.0f0 : j % 3 != 0 ? v * 1.0f-39 : v
    end
    return CuArray(x)
end

const OUT = mkpath(get(ENV, "SWEEP_OUT", "div_phase"))
const SAVED = mkpath(joinpath(OUT, "saved"))
cudacore = only(filter(m -> nameof(m) === :CUDACore, collect(values(Base.loaded_modules))))
compiler = cudacore.CUDA_Compiler
const PTXAS = first(compiler.ptxas().exec)
wrapper = joinpath(mktempdir(), "ptxas")
write(wrapper, """
    #!/bin/bash
    input="\${@: -1}"
    output=""; previous=""
    for arg in "\$@"; do [ "\$previous" = "--output-file" ] && output="\$arg"; previous="\$arg"; done
    $PTXAS "\$@" || exit \$?
    if [ -n "\$output" ] && grep -q "mwe_" "\$input"; then
        stamp=\$(date +%s%N)
        cp "\$input" "$SAVED/\$stamp.ptx"
        cp "\$output" "$SAVED/\$stamp.cubin"
    fi
    exit 0
    """)
chmod(wrapper, 0o755)
@eval compiler ptxas() = $(`$wrapper`)

function keep_cubin(name)
    files = sort(filter(f -> endswith(f, ".cubin"), readdir(SAVED)))
    isempty(files) && return println("    no cubin kept for ", name)
    stamp = first(splitext(last(files)))
    for ext in (".ptx", ".cubin")
        mv(joinpath(SAVED, stamp * ext), joinpath(OUT, name * ext); force = true)
    end
end

function run_mwe(maxregs, x, K, N, T; runs)
    out = CUDA.zeros(Float32, N, size(x, 2))
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_phase" mwe_phase!(out, x, 3, Val(K), Val(N), Val(T))
    (; blocks, threads) = CUDA.launch_configuration(kernel.fun)
    values = map(1:runs) do _
        fill!(out, 0)
        kernel(out, x, 3, Val(K), Val(N), Val(T); threads, blocks)
        Array(out)
    end
    return values, kernel
end
ndiff(a, b) = count(i -> a[i] !== b[i], eachindex(a, b))

const NVDISASM = joinpath(dirname(PTXAS), "nvdisasm")
const TEST = joinpath(@__DIR__, "ir_interesting.py")
hazards(name) = strip(read(ignorestatus(`python3 $TEST --cubin $NVDISASM $(joinpath(OUT, name * ".cubin")) mwe_`), String))

println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()))
n = 2^20
for variant in split(get(ENV, "VARIANTS", "16:4:1"))
    (K, N, T) = parse.(Int, split(variant, ':'))
    x = inputs(N, n)
    (reference, kernel) = run_mwe(nothing, x, K, N, T; runs = 3)
    name = "K$(K)_N$(N)_T$(T)"
    keep_cubin("$(name)_nocap")
    regs = CUDA.registers(kernel)
    println("--- K = $K, N = $N, T = $T: $regs registers without a cap; reruns differ at ",
        "$(ndiff(reference[2], reference[1])) $(ndiff(reference[3], reference[1])); ", hazards("$(name)_nocap"))
    (wrong, flagged, borrowing) = (Int[], Int[], Int[])
    for cap in max(16, regs - 24):(regs - 1)
        (runs, capped) = run_mwe(cap, x, K, N, T; runs = 3)
        keep_cubin("$(name)_cap$cap")
        counts = map(r -> ndiff(r, reference[1]), runs)
        any(>(0), counts) && push!(wrong, cap)
        report = hazards("$(name)_cap$cap")
        startswith(report, "0 ") || push!(flagged, cap)
        occursin(r" 0 slow-path local", report) || push!(borrowing, cap)
        println("$name, cap $cap: $(CUDA.registers(capped)) registers; differ from no cap at ",
            "$(join(counts, ' ')); $report")
        flush(stdout)
    end
    println("$name: caps with wrong results: ", isempty(wrong) ? "none" : join(wrong, ' '),
        "; caps with slow-path hazards: ", isempty(flagged) ? "none" : join(flagged, ' '),
        "; caps where the slow path borrows: ", isempty(borrowing) ? "none" : join(borrowing, ' '))
end

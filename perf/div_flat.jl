# Temporary check (not for merging): minimal kernels for the ptxas miscompilation on sm_60 under
# register caps, built so that the slow path of `div.rn.f32` runs short of registers. Each thread
# of one wave of blocks takes the points i, i + stride, ..., as a ClimaCore point loop does. For
# each point, an inner loop of `nsub` iterations carries N values, which it clamps at zero first
# thing in every iteration. Each iteration then makes M updates in sequence, and each update divides
# by one of K coefficients that the point loads once. Every coefficient is used in every
# iteration, so all K stay live across all M divisions, which keeps most registers live across every
# call of the slow path. VARIANTS lists the triples (K, N, M), as "K:N:M" separated by spaces. Each
# kernel runs without a register cap and under each cap from 24 below its register count to one
# below it, three times, and each result is compared with the uncapped one. A wrapper keeps the
# cubin of each compiled kernel, and perf/ir_interesting.py lists the registers that a slow path
# restores with an LDL that is still pending when the kernel reads or writes them.
#
# Usage: VARIANTS="32:4:32 48:8:64" julia --project=.buildkite perf/div_flat.jl
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx

@inline load(x, i, ::Val{first}, ::Val{K}) where {first, K} = ntuple(k -> @inbounds(x[first + k, i]), Val(K))
@inline store!(out, i, q::NTuple{N}) where {N} = ntuple(k -> (@inbounds out[k, i] = q[k]), Val(N))

# Update m changes value k = (m - 1) % N + 1 with coefficients j = (m - 1) % K + 1 and j % K + 1.
# For subnormal values, the quotient is subnormal, so the division takes its slow path, and the
# value stays of the same size.
@inline update(q::NTuple{N}, c::NTuple{K}, ::Val{0}) where {N, K} = q
@inline function update(q::NTuple{N}, c::NTuple{K}, ::Val{m}) where {N, K, m}
    q = update(q, c, Val(m - 1))
    (k, j) = ((m - 1) % N + 1, (m - 1) % K + 1)
    return Base.setindex(q, 0.5f0 * q[k] + 0.25f0 * c[j] * (q[k % N + 1] / (c[j % K + 1] + q[k])), k)
end

function mwe_flat!(out, x, nsub, ::Val{K}, ::Val{N}, ::Val{M}) where {K, N, M}
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        c = load(x, i, Val(0), Val(K))
        q = load(x, i, Val(K), Val(N))
        for _ in 1:nsub
            q = map(v -> max(v, 0.0f0), q)
            q = update(q, c, Val(M))
        end
        store!(out, i, q)
        i += stride
    end
    return
end

# The K coefficients of each point in [1, 2), then its N values, which are subnormal (below
# floatmin(Float32), about 1.2e-38) in two of three points, zero in one of nine, and in [1, 2)
# otherwise.
function inputs(K, N, n)
    x = Array{Float32}(undef, K + N, n)
    for j in 1:n, k in 1:(K + N)
        v = 1 + Float32((7 * k + 3 * j) % 64) / 64
        x[k, j] = k <= K ? v : (j + k) % 9 == 0 ? 0.0f0 : j % 3 != 0 ? v * 1.0f-39 : v
    end
    return CuArray(x)
end

const OUT = mkpath(get(ENV, "SWEEP_OUT", "div_flat"))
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

function run_mwe(maxregs, x, K, N, M; runs)
    out = CUDA.zeros(Float32, N, size(x, 2))
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_flat" mwe_flat!(out, x, 3, Val(K), Val(N), Val(M))
    (; blocks, threads) = CUDA.launch_configuration(kernel.fun)
    values = map(1:runs) do _
        fill!(out, 0)
        kernel(out, x, 3, Val(K), Val(N), Val(M); threads, blocks)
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
for variant in split(get(ENV, "VARIANTS", "32:4:32"))
    (K, N, M) = parse.(Int, split(variant, ':'))
    x = inputs(K, N, n)
    (reference, kernel) = run_mwe(nothing, x, K, N, M; runs = 3)
    name = "K$(K)_N$(N)_M$(M)"
    keep_cubin("$(name)_nocap")
    regs = CUDA.registers(kernel)
    println("--- K = $K, N = $N, M = $M: $regs registers without a cap; reruns differ at ",
        "$(ndiff(reference[2], reference[1])) $(ndiff(reference[3], reference[1])); ", hazards("$(name)_nocap"))
    (wrong, flagged) = (Int[], Int[])
    for cap in max(16, regs - 24):(regs - 1)
        (runs, capped) = run_mwe(cap, x, K, N, M; runs = 3)
        keep_cubin("$(name)_cap$cap")
        counts = map(r -> ndiff(r, reference[1]), runs)
        any(>(0), counts) && push!(wrong, cap)
        report = hazards("$(name)_cap$cap")
        startswith(report, "0 ") || push!(flagged, cap)
        println("$name, cap $cap: $(CUDA.registers(capped)) registers; differ from no cap at ",
            "$(join(counts, ' ')); $report")
        flush(stdout)
    end
    println("$name: caps with wrong results: ", isempty(wrong) ? "none" : join(wrong, ' '),
        "; caps with slow-path hazards: ", isempty(flagged) ? "none" : join(flagged, ' '))
end

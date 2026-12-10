# Temporary check (not for merging): minimal kernels with the loop structure of the updraft
# microphysics, for the ptxas miscompilation on sm_60 under register caps. Each thread of one wave
# of blocks takes the points i, i + stride, ..., as a ClimaCore point loop does. For each point, an
# inner loop of `nsub` iterations carries N values, which it clamps at zero first thing in every
# iteration, and divides them by M divisors that do not change, as the substep loop of
# CloudMicrophysics does with its condensates. Each division can call the slow path of
# `div.rn.f32`, so the kernel has M call sites of it. PAIRS lists the pairs (N, M), as "N:M"
# separated by spaces. For each pair, the kernel runs without a register cap and under each cap from
# 30 below its register count to one below it, three times on each of two sets of inputs, and each
# result is compared with the uncapped one. A wrapper keeps the cubin of each compiled kernel, and
# perf/sm60_hazards.py counts the registers that are read or written while an LDL on dependency
# barrier 5 is still pending.
#
# Usage: PAIRS="4:8 8:16" julia --project=.buildkite perf/div_nested.jl
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx

@inline load(x, i, ::Val{first}, ::Val{K}) where {first, K} = ntuple(k -> @inbounds(x[first + k, i]), Val(K))
@inline clamp_all(q) = map(v -> max(v, 0.0f0), q)
# Value k is divided by the divisors k, k + N, ..., so M must be a multiple of N.
@inline divide_all(q::NTuple{N}, d::NTuple{M}) where {N, M} = ntuple(k -> q[(k - 1) % N + 1] / d[k], Val(M))
# Each value gains a quarter of the quotients of its own divisions and loses an eighth of the next
# quotient, so that every quotient is used.
@inline update_all(q::NTuple{N}, r::NTuple{M}) where {N, M} = ntuple(Val(N)) do k
    gain = sum(ntuple(j -> r[k + (j - 1) * N], Val(M ÷ N)))
    q[k] + 0.25f0 * gain - 0.125f0 * r[k % M + 1]
end
@inline store!(out, i, q::NTuple{N}) where {N} = ntuple(k -> (@inbounds out[k, i] = q[k]), Val(N))

function mwe_nested!(out, x, nsub, ::Val{N}, ::Val{M}) where {N, M}
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        q = load(x, i, Val(0), Val(N))
        d = load(x, i, Val(N), Val(M))
        for _ in 1:nsub
            q = clamp_all(q)
            q = update_all(q, divide_all(q, d))
        end
        store!(out, i, q)
        i += stride
    end
    return
end

# The N values of each point, then its M divisors in [1, 2). With `subnormal`, the values are
# subnormal (below floatmin(Float32), about 1.2e-38) in two of three points, which makes their
# divisions take the slow path; otherwise they are in [1, 2).
function inputs(N, M, n; subnormal)
    x = Array{Float32}(undef, N + M, n)
    for j in 1:n, k in 1:(N + M)
        v = 1 + Float32((7 * k + 3 * j) % 64) / 64
        x[k, j] = k <= N && subnormal && j % 3 != 0 ? v * 1.0f-39 : v
    end
    return CuArray(x)
end

const OUT = mkpath(get(ENV, "SWEEP_OUT", "div_nested"))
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

function run_mwe(maxregs, x, N, M; runs)
    out = CUDA.zeros(Float32, N, size(x, 2))
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_nested" mwe_nested!(out, x, 3, Val(N), Val(M))
    (; blocks, threads) = CUDA.launch_configuration(kernel.fun)
    values = map(1:runs) do _
        fill!(out, 0)
        kernel(out, x, 3, Val(N), Val(M); threads, blocks)
        Array(out)
    end
    return values, kernel
end
ndiff(a, b) = count(i -> a[i] !== b[i], eachindex(a, b))

nvdisasm = joinpath(dirname(PTXAS), "nvdisasm")
checker = joinpath(@__DIR__, "sm60_hazards.py")
function hazards(name)
    cubin = joinpath(OUT, name * ".cubin")
    isfile(cubin) || return "no cubin"
    sass = joinpath(OUT, name * ".sass")
    try
        write(sass, read(`$nvdisasm -c -g $cubin`, String))
        report = read(ignorestatus(`python3 $checker $cubin $sass mwe_`), String)
        write(joinpath(OUT, name * ".hazards.txt"), report)
        lines = split(report, '\n')
        stop = something(findfirst(l -> startswith(l, "hazards if"), lines), length(lines) + 1)
        raw = filter(l -> occursin(r"(RAW|WAW) on SB5: \S+ LDL", l), lines[1:(stop - 1)])
        return isempty(raw) ? "no unwaited LDL reads" :
            "$(length(raw)) unwaited LDL accesses, first: $(strip(first(raw)))"
    catch err
        return "checker failed: $(sprint(showerror, err))"
    end
end

println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()))
n = 2^20
for pair in split(get(ENV, "PAIRS", "4:8 8:16"))
    (N, M) = parse.(Int, split(pair, ':'))
    sets = (; subnormal = inputs(N, M, n; subnormal = true), normal = inputs(N, M, n; subnormal = false))
    reference = map(x -> first(run_mwe(nothing, x, N, M; runs = 3)), sets)
    (_, kernel) = run_mwe(nothing, sets.subnormal, N, M; runs = 1)
    name = "N$(N)_M$(M)"
    keep_cubin("$(name)_nocap")
    regs = CUDA.registers(kernel)
    println("--- N = $N, M = $M: $regs registers without a cap; reruns differ at ",
        join(map(r -> "$(ndiff(r[2], r[1])) $(ndiff(r[3], r[1]))", reference), ", "), "; ",
        hazards("$(name)_nocap"))
    (wrong, flagged) = (Int[], Int[])
    for cap in max(16, regs - 30):(regs - 1)
        results = map(x -> run_mwe(cap, x, N, M; runs = 3), sets)
        keep_cubin("$(name)_cap$cap")
        counts = map((s, (runs, _)) -> map(r -> ndiff(r, reference[s][1]), runs), keys(sets), values(results))
        any(c -> any(>(0), c), counts) && push!(wrong, cap)
        report = hazards("$(name)_cap$cap")
        occursin(r"^\d+ unwaited", report) && push!(flagged, cap)
        println("N = $N, M = $M, cap $cap: $(CUDA.registers(last(results.subnormal))) registers; differ from no cap at ",
            "$(join(counts[1], ' ')) (subnormal), $(join(counts[2], ' ')) (normal); $report")
        flush(stdout)
    end
    println("N = $N, M = $M: caps with wrong results: ", isempty(wrong) ? "none" : join(wrong, ' '),
        "; caps with unwaited LDL accesses: ", isempty(flagged) ? "none" : join(flagged, ' '))
end

# Temporary check (not for merging): minimal kernels for the ptxas miscompilation on sm_60 under
# register caps. Each thread keeps N values in registers and divides two subnormal numbers, which
# takes the slow path of ptxas's div.rn.f32. A register cap only changes how ptxas allocates
# registers, so every capped kernel should give the results of the uncapped kernel bitwise, and every
# run the same results. In design line, the N values are read again straight after the division. In
# the loop designs, M loop-carried scalars (4 in scalars and two, 8 in scalars8) are updated first
# thing in every iteration and scale the N values, whose sum feeds a division at the end of the
# iteration (two divisions in two).
#
# Usage: julia --project=.buildkite perf/div_race_sweep.jl <design> N [first_cap last_cap]
#
# For each cap, the kernel runs three times on subnormal operands (the slow path) and once on normal
# operands (the fast path). With SWEEP_OUT set, CUDA.jl's ptxas runs through a wrapper that keeps the
# PTX and cubin of every compiled kernel of this file in SWEEP_OUT, and the script then disassembles
# each cubin with nvdisasm and checks its dependency barriers with perf/sm60_hazards.py.
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, threadIdx

function race_line!(out, x, ::Val{N}, steps) where {N}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(out)
        v = ntuple(k -> @inbounds(x[k, i]), Val(N))
        q = @inbounds(x[N + 1, i]) / (@inbounds(x[N + 2, i]) + 0.0f0 * sum(v))
        @inbounds out[i] = sum(v .* q)
    end
    return
end

# M loop-carried scalars, updated first thing in every iteration, scale the N values, whose sum feeds a
# division at the end of the iteration (two divisions in race_two!). The sums are taken by a function
# of the tuples, since a closure in the loop that captured the reassigned scalars would box them.
@inline weighted_sum(v::NTuple{N}, s::NTuple{M}, ::Val{shift}) where {N, M, shift} =
    sum(ntuple(k -> v[k] * s[(k - 1 + shift) % M + 1], Val(N)))

function race_scalars!(out, x, ::Val{N}, steps) where {N}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(out)
        v = ntuple(k -> @inbounds(x[k, i]), Val(N))
        s = ntuple(j -> @inbounds(x[j, i]) * 0.25f0, Val(4))
        a = @inbounds x[N + 1, i]
        b = @inbounds x[N + 2, i]
        acc = 0.0f0
        for _ in 1:steps
            s = map(t -> t * 0.5f0 + 1.0f0, s)
            w = weighted_sum(v, s, Val(0))
            acc += a / (b + 0.0f0 * w)
        end
        @inbounds out[i] = acc + sum(s)
    end
    return
end

function race_scalars8!(out, x, ::Val{N}, steps) where {N}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(out)
        v = ntuple(k -> @inbounds(x[k, i]), Val(N))
        s = ntuple(j -> @inbounds(x[j, i]) * 0.25f0, Val(8))
        a = @inbounds x[N + 1, i]
        b = @inbounds x[N + 2, i]
        acc = 0.0f0
        for _ in 1:steps
            s = map(t -> t * 0.5f0 + 1.0f0, s)
            w = weighted_sum(v, s, Val(0))
            acc += a / (b + 0.0f0 * w)
        end
        @inbounds out[i] = acc + sum(s)
    end
    return
end

function race_two!(out, x, ::Val{N}, steps) where {N}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(out)
        v = ntuple(k -> @inbounds(x[k, i]), Val(N))
        s = ntuple(j -> @inbounds(x[j, i]) * 0.25f0, Val(4))
        a = @inbounds x[N + 1, i]
        b = @inbounds x[N + 2, i]
        acc = 0.0f0
        for _ in 1:steps
            s = map(t -> t * 0.5f0 + 1.0f0, s)
            w1 = weighted_sum(v, s, Val(0))
            acc += a / (b + 0.0f0 * w1)
            w2 = weighted_sum(v, s, Val(1))
            acc += b / (a + 0.0f0 * w2)
        end
        @inbounds out[i] = acc + sum(s)
    end
    return
end

const KERNELS = Dict("line" => race_line!, "scalars" => race_scalars!, "scalars8" => race_scalars8!, "two" => race_two!)

# Columns of N values in [1, 2), then a numerator and a denominator that are subnormal (below
# floatmin(Float32), about 1.2e-38) or normal. Their quotient is between 1.7 and 3.8 either way.
function inputs(N, n; subnormal)
    scale = subnormal ? 1.0f-39 : 1.0f0
    x = Array{Float32}(undef, N + 2, n)
    for j in 1:n
        for k in 1:N
            x[k, j] = 1 + Float32((7 * k + 3 * j) % 64) / 64
        end
        x[N + 1, j] = scale * (3 + Float32(j % 13) / 16)
        x[N + 2, j] = scale * (1 + Float32(j % 7) / 8)
    end
    return CuArray(x)
end

const STEPS = Int32(16)

function run_race(f, N, maxregs, x; runs)
    out = CUDA.zeros(Float32, size(x, 2))
    kernel = @cuda launch = false maxregs = maxregs f(out, x, Val(N), STEPS)
    threads = CUDA.launch_configuration(kernel.fun).threads
    values = map(1:runs) do _
        fill!(out, 0)
        kernel(out, x, Val(N), STEPS; threads, blocks = cld(length(out), threads))
        Array(out)
    end
    return values, kernel
end

ndiff(a, b) = count(i -> a[i] !== b[i], eachindex(a, b))
local_bytes(kernel) =
    try
        CUDA.memory(kernel).local
    catch
        -1
    end

const OUT = get(ENV, "SWEEP_OUT", "")
const SAVED = isempty(OUT) ? "" : mkpath(joinpath(OUT, "saved"))
if !isempty(OUT)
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
        if [ -n "\$output" ] && grep -q "race_" "\$input"; then
            stamp=\$(date +%s%N)
            cp "\$input" "$SAVED/\$stamp.ptx"
            cp "\$output" "$SAVED/\$stamp.cubin"
        fi
        exit 0
        """)
    chmod(wrapper, 0o755)
    @eval compiler ptxas() = $(`$wrapper`)
    println("ptxas: ", PTXAS, ", ", last(readlines(`$PTXAS --version`)))
end

# Name the cubin that the last compilation kept.
function keep_cubin(name)
    isempty(OUT) && return
    files = sort(filter(f -> endswith(f, ".cubin"), readdir(SAVED)))
    isempty(files) && return println("    no cubin kept for ", name)
    stamp = first(splitext(last(files)))
    for ext in (".ptx", ".cubin")
        mv(joinpath(SAVED, stamp * ext), joinpath(OUT, name * ext); force = true)
    end
end

design = ARGS[1]
f = KERNELS[design]
N = parse(Int, ARGS[2])
n = 2^20
subnormal = inputs(N, n; subnormal = true)
normal = inputs(N, n; subnormal = false)
println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()))
prefix = "$(design)_N$(N)"
(reference, kernel) = run_race(f, N, nothing, subnormal; runs = 3)
keep_cubin("$(prefix)_nocap")
(reference_normal, _) = run_race(f, N, nothing, normal; runs = 1)
regs = CUDA.registers(kernel)
println("$design, N = $N, no cap: $regs registers, $(local_bytes(kernel)) bytes of local memory, ",
    "reruns differ at $(ndiff(reference[2], reference[1])) and $(ndiff(reference[3], reference[1])) of $n values")
first_cap, last_cap = length(ARGS) >= 4 ? parse.(Int, ARGS[3:4]) : (max(16, regs - 24), regs + 1)
println("design\tN\tcap\tregisters\tlocal bytes\tdiffer from no cap (runs 1, 2, 3)\tnormal operands differ")
wrong = Int[]
for cap in first_cap:last_cap
    (runs, kernel) = run_race(f, N, cap, subnormal; runs = 3)
    keep_cubin("$(prefix)_cap$cap")
    (runs_normal, _) = run_race(f, N, cap, normal; runs = 1)
    counts = map(r -> ndiff(r, reference[1]), runs)
    any(>(0), counts) && push!(wrong, cap)
    println(design, '\t', N, '\t', cap, '\t', CUDA.registers(kernel), '\t', local_bytes(kernel), '\t',
        join(counts, ' '), '\t', ndiff(runs_normal[1], reference_normal[1]))
    flush(stdout)
end
println("$design, N = $N: $regs registers without a cap; caps with wrong results: ",
    isempty(wrong) ? "none" : join(wrong, ' '))

# Disassemble the kept cubins and count the reads of registers that an LDL on dependency barrier 5
# leaves pending (see perf/sm60_hazards.py), with the first such read.
if !isempty(OUT)
    nvdisasm = joinpath(dirname(PTXAS), "nvdisasm")
    checker = joinpath(@__DIR__, "sm60_hazards.py")
    kernel_name = "race_$(design)_"
    flagged = Int[]
    for cap in [nothing; first_cap:last_cap]
        name = isnothing(cap) ? "$(prefix)_nocap" : "$(prefix)_cap$cap"
        cubin = joinpath(OUT, name * ".cubin")
        isfile(cubin) || continue
        sass = joinpath(OUT, name * ".sass")
        try
            write(sass, read(`$nvdisasm -c -g $cubin`, String))
            report = read(ignorestatus(`python3 $checker $cubin $sass $kernel_name`), String)
            write(joinpath(OUT, name * ".hazards.txt"), report)
            lines = split(report, '\n')
            stop = something(findfirst(l -> startswith(l, "hazards if"), lines), length(lines) + 1)
            raw = filter(l -> occursin(r"RAW on SB5: \S+ LDL", l), lines[1:(stop - 1)])
            isempty(raw) && continue
            isnothing(cap) || push!(flagged, cap)
            println("    $name: $(length(raw)) unwaited LDL reads, first: ", strip(first(raw)))
        catch err
            println("    $name: checker failed: ", sprint(showerror, err))
        end
    end
    println("$design, N = $N: caps with unwaited LDL reads: ", isempty(flagged) ? "none" : join(flagged, ' '))
end

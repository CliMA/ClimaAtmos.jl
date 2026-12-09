# Temporary check (not for merging): a minimal kernel for the ptxas miscompilation on sm_60 under
# register caps. Each thread loads N values, divides two subnormal numbers, which takes the slow path
# of ptxas's div.rn.f32, and adds the N values times the quotient. A register cap only changes how
# ptxas allocates registers, so every capped kernel should give the results of the uncapped kernel
# bitwise, and every run the same results.
#
# Usage: julia --project=.buildkite perf/div_race_sweep.jl N [first_cap last_cap]
#
# For each cap, the kernel runs three times on subnormal operands (the slow path) and once on normal
# operands (the fast path). With SWEEP_OUT set, CUDA.jl's ptxas runs through a wrapper that keeps the
# PTX and cubin of every compiled race! kernel in SWEEP_OUT, and the script then disassembles each
# cubin with nvdisasm and checks its dependency barriers with perf/sm60_hazards.py.
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, threadIdx

function race!(out, x, ::Val{N}) where {N}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= length(out)
        @inbounds begin
            v = ntuple(k -> x[k, i], Val(N))
            q = x[N + 1, i] / (x[N + 2, i] + 0.0f0 * sum(v))
            out[i] = sum(v .* q)
        end
    end
    return
end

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

function run_race(N, maxregs, x; runs)
    out = CUDA.zeros(Float32, size(x, 2))
    kernel = @cuda launch = false maxregs = maxregs race!(out, x, Val(N))
    threads = CUDA.launch_configuration(kernel.fun).threads
    values = map(1:runs) do _
        fill!(out, 0)
        kernel(out, x, Val(N); threads, blocks = cld(length(out), threads))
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

N = parse(Int, ARGS[1])
n = 2^20
subnormal = inputs(N, n; subnormal = true)
normal = inputs(N, n; subnormal = false)
println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()))
(reference, kernel) = run_race(N, nothing, subnormal; runs = 3)
keep_cubin("N$(N)_nocap")
(reference_normal, _) = run_race(N, nothing, normal; runs = 1)
regs = CUDA.registers(kernel)
println("N = $N, no cap: $regs registers, $(local_bytes(kernel)) bytes of local memory, ",
    "reruns differ at $(ndiff(reference[2], reference[1])) and $(ndiff(reference[3], reference[1])) of $n values")
first_cap, last_cap = length(ARGS) >= 3 ? parse.(Int, ARGS[2:3]) : (max(16, regs - 32), regs + 1)
println("N\tcap\tregisters\tlocal bytes\tdiffer from no cap (runs 1, 2, 3)\tnormal operands differ")
results = Dict{Int, Bool}()
for cap in first_cap:last_cap
    (runs, kernel) = run_race(N, cap, subnormal; runs = 3)
    keep_cubin("N$(N)_cap$cap")
    (runs_normal, _) = run_race(N, cap, normal; runs = 1)
    counts = map(r -> ndiff(r, reference[1]), runs)
    results[cap] = any(>(0), counts)
    println(N, '\t', cap, '\t', CUDA.registers(kernel), '\t', local_bytes(kernel), '\t',
        join(counts, ' '), '\t', ndiff(runs_normal[1], reference_normal[1]))
    flush(stdout)
end
wrong = sort([cap for (cap, w) in results if w])
println("N = $N: $regs registers without a cap; caps with wrong results: ",
    isempty(wrong) ? "none" : join(wrong, ' '))

# Disassemble the kept cubins and count the reads of registers that an LDL on dependency barrier 5
# leaves pending (see perf/sm60_hazards.py).
if !isempty(OUT)
    nvdisasm = joinpath(dirname(PTXAS), "nvdisasm")
    checker = joinpath(@__DIR__, "sm60_hazards.py")
    println("N\tcap\tunwaited LDL reads (RAW on SB5)\tfirst")
    for cap in [nothing; first_cap:last_cap]
        name = isnothing(cap) ? "N$(N)_nocap" : "N$(N)_cap$cap"
        cubin = joinpath(OUT, name * ".cubin")
        isfile(cubin) || continue
        sass = joinpath(OUT, name * ".sass")
        try
            write(sass, read(`$nvdisasm $cubin`, String))
            report = read(ignorestatus(`python3 $checker $cubin $sass race_`), String)
            lines = split(report, '\n')
            stop = something(findfirst(l -> startswith(l, "hazards if"), lines), length(lines) + 1)
            raw = filter(l -> occursin(r"RAW on SB5: \S+ LDL", l), lines[1:(stop - 1)])
            println(N, '\t', something(cap, "none"), '\t', length(raw), '\t',
                isempty(raw) ? "" : strip(first(raw)))
            write(joinpath(OUT, name * ".hazards.txt"), report)
        catch err
            println(N, '\t', something(cap, "none"), '\t', "checker failed: ", sprint(showerror, err))
        end
    end
end

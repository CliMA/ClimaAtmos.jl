# Temporary check (not for merging): the plain CUDA.jl kernel of perf/cm_repro.jl (variant ca), with
# K more values that stay live across the microphysics call. The kernel loads the K values first and
# adds zero times their sum to q_tot, so it cannot load them later. After the call, each value
# multiplies a tendency in an output of its own. LIVE lists the values of K. For each K, the kernel
# runs without a cap, and then under each cap from 24 below its register count to one below it. Each
# cap runs three times on each of two sets of inputs, and each result is compared with the uncapped
# one. A wrapper keeps the cubin of each compiled kernel, and perf/sm60_hazards.py counts the
# registers that are read while an LDL on dependency barrier 5 is still pending. The kernel is
# named `mwe_live`, since nvdisasm crashes on the long names that carry the types of the parameter
# structs.
#
# Usage: LIVE="0 4" julia --project=.buildkite perf/cm_live.jl <config args>
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, threadIdx
import ClimaAtmos as CA

function mwe_live!(out, x, extra, cmp, thp, dt, nsubs, ::Val{K}) where {K}
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= size(x, 2)
        v = ntuple(k -> @inbounds(extra[k, i]), Val(K))
        (ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno) = ntuple(k -> @inbounds(x[k, i]), Val(8))
        q_tot += 0.0f0 * +(0.0f0, v...)
        r = CA.microphysics_tendencies_1m(ρ, q_tot, q_lcl, q_icl, q_rai, q_sno, T, w, cmp, thp, dt, nsubs)
        @inbounds out[1, i] = r.dq_lcl_dt
        @inbounds out[2, i] = r.dq_icl_dt
        @inbounds out[3, i] = r.dq_rai_dt
        @inbounds out[4, i] = r.dq_sno_dt
        ntuple(k -> (@inbounds out[4 + k, i] = v[k] * r.dq_rai_dt), Val(K))
    end
    return
end

# Inputs (ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno) of each point, as in perf/cm_repro.jl. The
# profile set follows the condensate patterns of perf/cap_survey.jl on columns from the surface to 40
# km. The extreme set draws every condensate log-uniformly from 1e-38 to 1e-2, or zero, so that
# divisions often take the slow path.
function inputs(n; extreme)
    x = Array{Float32}(undef, 8, n)
    for j in 1:n
        h = (j * 0.6180339887) % 1
        lat, long, z = 180 * h - 90, Float32(j % 360), Float32(40000 * ((j * 0.7548776662) % 1))
        T = max(200.0f0, 300 - 0.0065f0 * z)
        ρ = 1.2f0 * exp(-z / 8000)
        w = 2 * sind(long) * cosd(lat)
        if extreme
            q = ntuple(k -> (j + k) % 9 == 0 ? 0.0f0 : 10.0f0^(-2 - 36 * ((j * k * 0.5698402910) % 1)), 4)
        else
            q = (
                5.0f-4 * (1 + sind(3 * long) * cosd(2 * lat)) * exp(-z / 4000),
                2.0f-4 * (1 - sind(4 * lat)) * (1 - exp(-z / 6000)),
                2.0f-4 * (1 + cosd(5 * long)) * exp(-z / 3000),
                1.0f-4 * (1 + sind(7 * long)) * (1 - exp(-z / 5000)),
            )
        end
        q_tot = max(1.0f-5, 0.02f0 * exp(-z / 2500)) + sum(q)
        x[:, j] .= (ρ, T, w, q_tot, q...)
    end
    return CuArray(x)
end
extra_values(K, n) = CuArray(Float32[1 + ((7 * k + 3 * j) % 64) / 64 for k in 1:K, j in 1:n])

const OUT = mkpath(get(ENV, "SWEEP_OUT", "cm_live"))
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

function run_mwe(maxregs, x, extra, K, args; runs)
    out = CUDA.zeros(Float32, 4 + K, size(x, 2))
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_live" mwe_live!(out, x, extra, args..., Val(K))
    threads = CUDA.launch_configuration(kernel.fun).threads
    values = map(1:runs) do _
        fill!(out, 0)
        kernel(out, x, extra, args..., Val(K); threads, blocks = cld(size(x, 2), threads))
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
        raw = filter(l -> occursin(r"RAW on SB5: \S+ LDL", l), lines[1:(stop - 1)])
        return isempty(raw) ? "no unwaited LDL reads" :
            "$(length(raw)) unwaited LDL reads, first: $(strip(first(raw)))"
    catch err
        return "checker failed: $(sprint(showerror, err))"
    end
end

(; config_file, job_id) = CA.commandline_kwargs()
config = CA.AtmosConfig(config_file; job_id)
params = CA.ClimaAtmosParameters(config)
(cmp, thp) = (CA.Parameters.microphysics_1m_params(params), CA.Parameters.thermodynamics_params(params))
args = (cmp, thp, 10.0f0, config.parsed_args["microphysics_n_substeps"])
println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()))
n = 2^20
sets = (; profile = inputs(n; extreme = false), extreme = inputs(n; extreme = true))
for K in parse.(Int, split(get(ENV, "LIVE", "0 4")))
    extra = extra_values(K, n)
    reference = map(x -> first(run_mwe(nothing, x, extra, K, args; runs = 3)), sets)
    (_, kernel) = run_mwe(nothing, sets.profile, extra, K, args; runs = 1)
    keep_cubin("K$(K)_nocap")
    regs = CUDA.registers(kernel)
    println("--- K = $K: $regs registers without a cap; reruns differ at ",
        join(map(r -> "$(ndiff(r[2], r[1])) $(ndiff(r[3], r[1]))", reference), ", "), "; ",
        hazards("K$(K)_nocap"))
    (wrong, flagged) = (Int[], Int[])
    for cap in max(32, regs - 24):(regs - 1)
        results = map(x -> run_mwe(cap, x, extra, K, args; runs = 3), sets)
        keep_cubin("K$(K)_cap$cap")
        counts = map((name, (runs, _)) -> map(r -> ndiff(r, reference[name][1]), runs), keys(sets), values(results))
        any(c -> any(>(0), c), counts) && push!(wrong, cap)
        report = hazards("K$(K)_cap$cap")
        occursin(r"^\d+ unwaited", report) && push!(flagged, cap)
        println("K = $K, cap $cap: $(CUDA.registers(last(results.profile))) registers; differ from no cap at ",
            "$(join(counts[1], ' ')) (profile), $(join(counts[2], ' ')) (extreme); $report")
        flush(stdout)
    end
    println("K = $K: caps with wrong results: ", isempty(wrong) ? "none" : join(wrong, ' '),
        "; caps with unwaited LDL reads: ", isempty(flagged) ? "none" : join(flagged, ' '))
end

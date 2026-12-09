# Temporary check (not for merging): a plain CUDA.jl kernel that evaluates the 1M microphysics of an
# EDMF updraft at each point, as set_updraft_microphysics_tendency_cache! does on a P100 under register
# caps 61 to 65, where its results vary from run to run. The kernel runs without a cap and under every
# cap below its register count, three times per cap on each of two sets of inputs, and each result is
# compared with the uncapped one. A wrapper keeps the cubin of every compiled kernel of this file, and
# perf/sm60_hazards.py counts the registers that are read while an LDL on dependency barrier 5 is
# still pending (the miscompilation of the division slow path).
#
# Usage: VARIANT=<ca|bmt|defaults> julia --project=.buildkite perf/cm_repro.jl <config args>
#   ca:       CA.microphysics_tendencies_1m with the parameters of the configuration;
#   bmt:      BMT.bulk_microphysics_tendencies on clamped inputs, as that wrapper calls it;
#   defaults: the same with the default parameters of CloudMicrophysics and Thermodynamics.
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, threadIdx
import ClimaAtmos as CA
import ClimaParams as CP
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.Parameters as CMP
# Thermodynamics is not a direct dependency of the .buildkite environment.
const TDP = CA.Thermodynamics.Parameters

function mwe_ca!(out, x, cmp, thp, dt, nsubs)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= size(x, 2)
        (ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno) = ntuple(k -> @inbounds(x[k, i]), Val(8))
        r = CA.microphysics_tendencies_1m(ρ, q_tot, q_lcl, q_icl, q_rai, q_sno, T, w, cmp, thp, dt, nsubs)
        @inbounds out[1, i] = r.dq_lcl_dt
        @inbounds out[2, i] = r.dq_icl_dt
        @inbounds out[3, i] = r.dq_rai_dt
        @inbounds out[4, i] = r.dq_sno_dt
    end
    return
end

function mwe_bmt!(out, x, cmp, thp, dt, nsubs)
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    if i <= size(x, 2)
        (ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno) = ntuple(k -> @inbounds(x[k, i]), Val(8))
        q_lcl = max(0.0f0, q_lcl)
        q_icl = max(0.0f0, q_icl)
        q_rai = max(0.0f0, q_rai)
        q_sno = max(0.0f0, q_sno)
        q_tot = max(0.0f0, q_tot, q_lcl + q_icl + q_rai + q_sno)
        r = BMT.bulk_microphysics_tendencies(
            BMT.LinearizedAverage(), BMT.Microphysics1Moment(), cmp, thp,
            ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
        )
        @inbounds out[1, i] = r.dq_lcl_dt
        @inbounds out[2, i] = r.dq_icl_dt
        @inbounds out[3, i] = r.dq_rai_dt
        @inbounds out[4, i] = r.dq_sno_dt
    end
    return
end

# Inputs (ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno) of each point. The profile set follows the
# condensate patterns of perf/cap_survey.jl on columns from the surface to 40 km. The extreme set draws
# every condensate log-uniformly from 1e-38 to 1e-2, or zero, so that divisions often take the slow path.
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

const OUT = mkpath(get(ENV, "SWEEP_OUT", "cm_sweep"))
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

function run_mwe(f, maxregs, x, args; runs)
    out = CUDA.zeros(Float32, 4, size(x, 2))
    kernel = @cuda launch = false maxregs = maxregs f(out, x, args...)
    threads = CUDA.launch_configuration(kernel.fun).threads
    values = map(1:runs) do _
        fill!(out, 0)
        kernel(out, x, args...; threads, blocks = cld(size(x, 2), threads))
        Array(out)
    end
    return values, kernel
end
ndiff(a, b) = count(i -> a[i] !== b[i], eachindex(a, b))

(; config_file, job_id) = CA.commandline_kwargs()
config = CA.AtmosConfig(config_file; job_id)
variant = ENV["VARIANT"]
FT = Float32
(cmp, thp) = if variant == "defaults"
    toml = CP.create_toml_dict(FT)
    (CMP.Microphysics1MParams(toml), TDP.ThermodynamicsParameters(toml))
else
    params = CA.ClimaAtmosParameters(config)
    (CA.Parameters.microphysics_1m_params(params), CA.Parameters.thermodynamics_params(params))
end
nsubs = config.parsed_args["microphysics_n_substeps"]
dt = FT(10)
f = variant == "ca" ? mwe_ca! : mwe_bmt!
args = (cmp, thp, dt, nsubs)
println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()),
    ", variant ", variant, ", nsubs ", nsubs, ", ", typeof(cmp).name.name, " ", sizeof(cmp), " bytes")
n = 2^20
sets = (; profile = inputs(n; extreme = false), extreme = inputs(n; extreme = true))
reference = map(x -> first(run_mwe(f, nothing, x, args; runs = 3)), sets)
(_, kernel) = run_mwe(f, nothing, sets.profile, args; runs = 1)
keep_cubin("$(variant)_nocap")
regs = CUDA.registers(kernel)
for (name, r) in pairs(reference)
    println("$name inputs, no cap: $regs registers, reruns differ at $(ndiff(r[2], r[1])) and ",
        "$(ndiff(r[3], r[1])) of $(length(r[1])) values; nonfinite $(count(!isfinite, r[1]))")
end
first_cap, last_cap = haskey(ENV, "CAPS") ? parse.(Int, split(ENV["CAPS"])) : (max(32, regs - 40), regs)
println("variant\tcap\tregisters\tprofile: differ from no cap (runs 1, 2, 3)\textreme: differ from no cap (runs 1, 2, 3)")
wrong = Int[]
for cap in first_cap:last_cap
    results = map(x -> run_mwe(f, cap, x, args; runs = 3), sets)
    keep_cubin("$(variant)_cap$cap")
    counts = map((name, (runs, _)) -> map(r -> ndiff(r, reference[name][1]), runs), keys(sets), values(results))
    any(c -> any(>(0), c), counts) && push!(wrong, cap)
    println(variant, '\t', cap, '\t', CUDA.registers(last(results.profile)), '\t', join(counts[1], ' '), '\t', join(counts[2], ' '))
    flush(stdout)
end
println("$variant: $regs registers without a cap; caps with wrong results: ", isempty(wrong) ? "none" : join(wrong, ' '))

nvdisasm = joinpath(dirname(PTXAS), "nvdisasm")
checker = joinpath(@__DIR__, "sm60_hazards.py")
flagged = Int[]
for cap in [nothing; first_cap:last_cap]
    name = isnothing(cap) ? "$(variant)_nocap" : "$(variant)_cap$cap"
    cubin = joinpath(OUT, name * ".cubin")
    isfile(cubin) || continue
    sass = joinpath(OUT, name * ".sass")
    try
        write(sass, read(`$nvdisasm -c -g $cubin`, String))
        report = read(ignorestatus(`python3 $checker $cubin $sass mwe_`), String)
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
println("$variant: caps with unwaited LDL reads: ", isempty(flagged) ? "none" : join(flagged, ' '))

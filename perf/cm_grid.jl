# Temporary check (not for merging): the plain CUDA.jl kernel of perf/cm_repro.jl, with the loop over
# points of a ClimaCore point loop. Each thread of one wave of blocks takes the points i, i + stride,
# ..., as `DataLayouts.foreach_point` does, and evaluates the 1M microphysics of each. VARIANT selects
# the kernel:
#   grid:     ClimaAtmos's microphysics_tendencies_1m on the columns of one input matrix;
#   grid_bmt: BMT.bulk_microphysics_tendencies on the same inputs;
#   grid_soa: microphysics_tendencies_1m on eight input vectors, like the fields of a point loop;
#   grid_inline: the clamps of microphysics_tendencies_1m written out, then BMT, with the parameters
#                of the ClimaAtmos configuration;
#   grid_inline_default: the same with the default parameters of CloudMicrophysics and
#                Thermodynamics, so that the kernel uses no ClimaAtmos code;
#   grid_inst:   grid_inline with the instantaneous tendencies of BMT, which have no substep loop.
# The kernel runs without a register cap, and then under each cap from 30 below its register count to
# one below it. Each cap runs three times on each of two sets of inputs, and each result is compared
# with the uncapped one. A wrapper keeps the cubin of each compiled kernel, and perf/sm60_hazards.py
# counts the registers that are read or written while an LDL on dependency barrier 5 is still
# pending. The
# kernel is named `mwe_grid`, since nvdisasm crashes on the long names that carry the types of the
# parameter structs.
#
# Usage: VARIANT=grid julia --project=.buildkite perf/cm_grid.jl <config args>
import CUDA
using CUDA: @cuda, CuArray, blockIdx, blockDim, gridDim, threadIdx
import ClimaAtmos as CA
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.Parameters as CMP
import ClimaParams as CP
# Thermodynamics is not a direct dependency of the .buildkite environment.
const TDP = CA.Thermodynamics.Parameters

load(x::AbstractMatrix, i) = ntuple(k -> @inbounds(x[k, i]), Val(8))
load(xs::Tuple, i) = map(x -> @inbounds(x[i]), xs)

@inline bmt_tendencies(ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, cmp, thp, dt, nsubs) =
    BMT.bulk_microphysics_tendencies(
        BMT.LinearizedAverage(), BMT.Microphysics1Moment(), cmp, thp,
        ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
    )
@inline tendencies((ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno), cmp, thp, dt, nsubs, ::Val{:ca}) =
    CA.microphysics_tendencies_1m(ρ, q_tot, q_lcl, q_icl, q_rai, q_sno, T, w, cmp, thp, dt, nsubs)
@inline tendencies((ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno), cmp, thp, dt, nsubs, ::Val{:bmt}) =
    bmt_tendencies(ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, cmp, thp, dt, nsubs)
@inline function tendencies((ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno), cmp, thp, dt, nsubs, ::Val{:inst})
    q_lcl = max(0.0f0, q_lcl)
    q_icl = max(0.0f0, q_icl)
    q_rai = max(0.0f0, q_rai)
    q_sno = max(0.0f0, q_sno)
    q_tot = max(0.0f0, q_tot, q_lcl + q_icl + q_rai + q_sno)
    return BMT.bulk_microphysics_tendencies(
        BMT.Instantaneous(), BMT.Microphysics1Moment(), cmp, thp,
        ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno,
    )
end
# The clamps of CA.microphysics_tendencies_1m, then BMT.
@inline function tendencies((ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno), cmp, thp, dt, nsubs, ::Val{:inline})
    q_lcl = max(0.0f0, q_lcl)
    q_icl = max(0.0f0, q_icl)
    q_rai = max(0.0f0, q_rai)
    q_sno = max(0.0f0, q_sno)
    q_tot = max(0.0f0, q_tot, q_lcl + q_icl + q_rai + q_sno)
    return bmt_tendencies(ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, cmp, thp, dt, nsubs)
end

function mwe_grid!(out, x, cmp, thp, dt, nsubs, mode)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        r = tendencies(load(x, i), cmp, thp, dt, nsubs, mode)
        @inbounds out[1, i] = r.dq_lcl_dt
        @inbounds out[2, i] = r.dq_icl_dt
        @inbounds out[3, i] = r.dq_rai_dt
        @inbounds out[4, i] = r.dq_sno_dt
        i += stride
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
const OUT = mkpath(get(ENV, "SWEEP_OUT", "cm_grid"))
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

function run_mwe(maxregs, x, args, mode; runs)
    out = CUDA.zeros(Float32, 4, 2^20)
    kernel = @cuda launch = false maxregs = maxregs name = "mwe_grid" mwe_grid!(out, x, args..., mode)
    (; blocks, threads) = CUDA.launch_configuration(kernel.fun)
    values = map(1:runs) do _
        fill!(out, 0)
        kernel(out, x, args..., mode; threads, blocks)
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

(; config_file, job_id) = CA.commandline_kwargs()
config = CA.AtmosConfig(config_file; job_id)
variant = ENV["VARIANT"]
(cmp, thp) = if variant == "grid_inline_default"
    toml = CP.create_toml_dict(Float32)
    (CMP.Microphysics1MParams(toml), TDP.ThermodynamicsParameters(toml))
else
    params = CA.ClimaAtmosParameters(config)
    (CA.Parameters.microphysics_1m_params(params), CA.Parameters.thermodynamics_params(params))
end
args = (cmp, thp, 10.0f0, config.parsed_args["microphysics_n_substeps"])
println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()), ", ",
    typeof(cmp).name.name, " ", sizeof(cmp), " bytes, nsubs ", args[4])
mode = Val(variant == "grid_bmt" ? :bmt : variant == "grid_inst" ? :inst : startswith(variant, "grid_inline") ? :inline : :ca)
soa(x) = variant == "grid_soa" ? Tuple(CuArray(Array(x)[k, :]) for k in 1:8) : x
n = 2^20
sets = (; profile = soa(inputs(n; extreme = false)), extreme = soa(inputs(n; extreme = true)))
reference = map(x -> first(run_mwe(nothing, x, args, mode; runs = 3)), sets)
(_, kernel) = run_mwe(nothing, sets.profile, args, mode; runs = 1)
keep_cubin("$(variant)_nocap")
regs = CUDA.registers(kernel)
println("--- $variant: $regs registers without a cap, ",
    "$(CUDA.launch_configuration(kernel.fun).blocks) blocks; reruns differ at ",
    join(map(r -> "$(ndiff(r[2], r[1])) $(ndiff(r[3], r[1]))", reference), ", "), "; ",
    hazards("$(variant)_nocap"))
(wrong, flagged) = (Int[], Int[])
for cap in max(32, regs - 30):(regs - 1)
    results = map(x -> run_mwe(cap, x, args, mode; runs = 3), sets)
    keep_cubin("$(variant)_cap$cap")
    counts = map((name, (runs, _)) -> map(r -> ndiff(r, reference[name][1]), runs), keys(sets), values(results))
    any(c -> any(>(0), c), counts) && push!(wrong, cap)
    report = hazards("$(variant)_cap$cap")
    occursin(r"^\d+ unwaited", report) && push!(flagged, cap)
    println("$variant, cap $cap: $(CUDA.registers(last(results.profile))) registers; differ from no cap at ",
        "$(join(counts[1], ' ')) (profile), $(join(counts[2], ' ')) (extreme); $report")
    flush(stdout)
end
println("$variant: caps with wrong results: ", isempty(wrong) ? "none" : join(wrong, ' '),
    "; caps with unwaited LDL accesses: ", isempty(flagged) ? "none" : join(flagged, ' '))

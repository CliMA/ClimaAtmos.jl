# Temporary check (not for merging): reduce the updraft microphysics point loop. On a P100, the
# results of this loop vary under register caps 61 to 65. The setup follows perf/cap_survey.jl: the
# 1M prognostic EDMF aquaplanet with smooth patterns of condensate. BODY lists the bodies of the
# point loop to check, separated by spaces:
#   full:     the body of set_updraft_microphysics_tendency_cache!;
#   no_state: the body with the q_tot of the draft instead of its thermodynamic state;
#   no_w:     the body with the draft density in place of the vertical velocity of the draft;
#   plain:    the body with both of these replacements;
#   const_dt: plain, with a literal time step instead of the time step of the cache;
#   bmt:      plain, with BMT.bulk_microphysics_tendencies called directly.
# On a GPU, each loop runs without a cap, and then twice under each cap from 40 below its register
# count to one below it. Each result is compared with the uncapped one. A wrapper keeps the cubin of
# each capped loop, and perf/sm60_hazards.py counts the registers that are read while an LDL on
# dependency barrier 5 is still pending. ClimaCore names the kernels from the stack trace
# (CLIMA_NAME_CUDA_KERNELS_FROM_STACK_TRACE), since nvdisasm crashes on the long names that
# carry the types of the parameter structs. On a CPU, each loop runs once, as a check of the
# script.
const START = time()
import ClimaComms
ClimaComms.@import_required_backends
import CUDA
import Logging
import ClimaCore
import ClimaAtmos as CA
import ClimaCore: DataLayouts, Fields
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
minutes() = round((time() - START) / 60; digits = 1)
const ON_GPU = ClimaComms.device() isa ClimaComms.CUDADevice
const OUT = mkpath(get(ENV, "SWEEP_OUT", "reduce"))
const SAVED = mkpath(joinpath(OUT, "saved"))
const CAPTURE = joinpath(OUT, "capture")

# The registers that ptxas reports for each compiled kernel, in the order of the compilations.
const REGISTERS = Int[]
struct PtxasLogger <: Logging.AbstractLogger end
Logging.min_enabled_level(::PtxasLogger) = Logging.Debug
Logging.shouldlog(::PtxasLogger, args...) = true
Logging.catch_exceptions(::PtxasLogger) = true
function Logging.handle_message(::PtxasLogger, level, message, args...; kwargs...)
    message isa AbstractString && startswith(message, "PTX compiler log") || return
    for line in split(message, '\n')
        m = match(r"Used (\d+) registers", line)
        isnothing(m) || push!(REGISTERS, parse(Int, m[1]))
    end
end

if ON_GPU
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
        if [ -n "\$output" ] && [ -f "$CAPTURE" ]; then
            stamp=\$(date +%s%N)
            cp "\$input" "$SAVED/\$stamp.ptx"
            cp "\$output" "$SAVED/\$stamp.cubin"
        fi
        exit 0
        """)
    chmod(wrapper, 0o755)
    @eval compiler ptxas() = $(`$wrapper`)
end

(; config_file, job_id) = CA.commandline_kwargs()
(; integrator) = CA.get_simulation(CA.AtmosConfig(config_file; job_id))
(Y, p, t) = (integrator.u, integrator.p, integrator.t)
(; microphysics_model, turbconv_model) = p.atmos
println(ON_GPU ? "$(CUDA.name(CUDA.device())), compute capability $(CUDA.capability(CUDA.device()))" :
    "CPU", ", ", eltype(Y), ", set up after ", minutes(), " min")

(; lat, long, z) = Fields.coordinate_field(Y.c)
lcl = @. 5.0f-4 * (1 + sind(3 * long) * cosd(2 * lat)) * exp(-z / 4000)
icl = @. 2.0f-4 * (1 - sind(4 * lat)) * (1 - exp(-z / 6000))
rai = @. 2.0f-4 * (1 + cosd(5 * long)) * exp(-z / 3000)
sno = @. 1.0f-4 * (1 + sind(7 * long)) * (1 - exp(-z / 5000))
sgs = Y.c.sgsʲs.:1
sgs.q_lcl .= lcl
sgs.q_icl .= icl
sgs.q_rai .= rai
sgs.q_sno .= sno
@. Y.c.ρq_lcl = Y.c.ρ * lcl / 2
@. Y.c.ρq_icl = Y.c.ρ * icl / 2
@. Y.c.ρq_rai = Y.c.ρ * rai / 2
@. Y.c.ρq_sno = Y.c.ρ * sno / 2
CA.set_precomputed_quantities!(Y, p, t)

# The fields of the first draft are bound to variables before each `@.`, so that the broadcast
# does not dot the property accesses.
function body_function(name, p, microphysics_model)
    thp = CA.Parameters.thermodynamics_params(p.params)
    cmp = CA.Parameters.microphysics_1m_params(p.params)
    nsubs = microphysics_model.n_substeps
    dt = CA.mp_averaging_dt(p, p.mp_averaging)
    draft_state = CA.draft_thermo_state_function(p)
    name == "full" && return (Yc, ᶜuʲs, ᶜmp, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp) -> begin
        (sgs, mp, ρ, T, u) = (Yc.sgsʲs.:1, ᶜmp.:1, ᶜρʲs.:1, ᶜTʲs.:1, ᶜuʲs.:1)
        (q_lcl, q_icl, q_rai, q_sno) = (sgs.q_lcl, sgs.q_icl, sgs.q_rai, sgs.q_sno)
        @. mp = CA.microphysics_tendencies_1m(
            ρ, CA.thermo_q_tot_nonneg(draft_state(sgs, ᶜΦ, ᶜp)), q_lcl, q_icl, q_rai, q_sno,
            T, CA.w_component(CA.WVec(u)), cmp, thp, dt, nsubs,
        )
    end
    name == "no_state" && return (Yc, ᶜuʲs, ᶜmp, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp) -> begin
        (sgs, mp, ρ, T, u) = (Yc.sgsʲs.:1, ᶜmp.:1, ᶜρʲs.:1, ᶜTʲs.:1, ᶜuʲs.:1)
        (q_tot, q_lcl, q_icl, q_rai, q_sno) =
            (sgs.q_tot, sgs.q_lcl, sgs.q_icl, sgs.q_rai, sgs.q_sno)
        @. mp = CA.microphysics_tendencies_1m(
            ρ, q_tot, q_lcl, q_icl, q_rai, q_sno, T, CA.w_component(CA.WVec(u)), cmp, thp,
            dt, nsubs,
        )
    end
    name == "no_w" && return (Yc, ᶜuʲs, ᶜmp, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp) -> begin
        (sgs, mp, ρ, T) = (Yc.sgsʲs.:1, ᶜmp.:1, ᶜρʲs.:1, ᶜTʲs.:1)
        (q_lcl, q_icl, q_rai, q_sno) = (sgs.q_lcl, sgs.q_icl, sgs.q_rai, sgs.q_sno)
        @. mp = CA.microphysics_tendencies_1m(
            ρ, CA.thermo_q_tot_nonneg(draft_state(sgs, ᶜΦ, ᶜp)), q_lcl, q_icl, q_rai, q_sno,
            T, ρ, cmp, thp, dt, nsubs,
        )
    end
    name == "plain" && return (Yc, ᶜuʲs, ᶜmp, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp) -> begin
        (sgs, mp, ρ, T) = (Yc.sgsʲs.:1, ᶜmp.:1, ᶜρʲs.:1, ᶜTʲs.:1)
        (q_tot, q_lcl, q_icl, q_rai, q_sno) =
            (sgs.q_tot, sgs.q_lcl, sgs.q_icl, sgs.q_rai, sgs.q_sno)
        @. mp = CA.microphysics_tendencies_1m(
            ρ, q_tot, q_lcl, q_icl, q_rai, q_sno, T, ρ, cmp, thp, dt, nsubs,
        )
    end
    name == "const_dt" && return (Yc, ᶜuʲs, ᶜmp, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp) -> begin
        (sgs, mp, ρ, T) = (Yc.sgsʲs.:1, ᶜmp.:1, ᶜρʲs.:1, ᶜTʲs.:1)
        (q_tot, q_lcl, q_icl, q_rai, q_sno) =
            (sgs.q_tot, sgs.q_lcl, sgs.q_icl, sgs.q_rai, sgs.q_sno)
        @. mp = CA.microphysics_tendencies_1m(
            ρ, q_tot, q_lcl, q_icl, q_rai, q_sno, T, ρ, cmp, thp, oftype(ρ, 150), nsubs,
        )
    end
    name == "bmt" && return (Yc, ᶜuʲs, ᶜmp, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp) -> begin
        (sgs, mp, ρ, T) = (Yc.sgsʲs.:1, ᶜmp.:1, ᶜρʲs.:1, ᶜTʲs.:1)
        (q_tot, q_lcl, q_icl, q_rai, q_sno) =
            (sgs.q_tot, sgs.q_lcl, sgs.q_icl, sgs.q_rai, sgs.q_sno)
        @. mp = BMT.bulk_microphysics_tendencies(
            BMT.LinearizedAverage(), BMT.Microphysics1Moment(), cmp, thp, ρ, T, ρ, q_tot,
            q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
        )
    end
    error("unknown body $name")
end

ᶜuʲs = CA.set_draft_velocities!(p.scratch.ᶜtemp_C123s, Y, p)
(; ᶜρʲs, ᶜTʲs, ᶜp, ᶜmp_tendencyʲs) = p.precomputed
args = (Y.c, ᶜuʲs, ᶜmp_tendencyʲs, ᶜρʲs, ᶜTʲs, p.core.ᶜΦ, ᶜp)
function run_loop(body, maxregs)
    fill!(parent(ᶜmp_tendencyʲs), 0)
    Logging.with_logger(PtxasLogger()) do
        DataLayouts.foreach_point(body, args...; maxregs)
    end
    return Array(parent(ᶜmp_tendencyʲs))
end
allocations(body, args) = @allocated DataLayouts.foreach_point(body, args...)
ndiff(a, b) = count(i -> !isequal(a[i], b[i]), eachindex(a, b))
summary_of(x) = "nonfinite $(count(!isfinite, x)), nonzero $(count(!iszero, x)) of $(length(x))"
nvdisasm = ON_GPU ? joinpath(dirname(PTXAS), "nvdisasm") : ""
checker = joinpath(@__DIR__, "sm60_hazards.py")

function check_body(name)
    body = body_function(name, p, microphysics_model)
    empty!(REGISTERS)
    reference = run_loop(body, Val(:none))
    if !ON_GPU
        allocations(body, args)
        println("$name on the CPU after $(minutes()) min: ", summary_of(reference),
            ", allocations of a rerun: ", allocations(body, args))
        return reference
    end
    regs = isempty(REGISTERS) ? 80 : last(REGISTERS)
    println("--- $name: $regs registers without a cap, after $(minutes()) min; ", summary_of(reference),
        "; a rerun differs at $(ndiff(run_loop(body, Val(:none)), reference))")
    (wrong, flagged) = (Int[], Int[])
    for cap in max(32, regs - 40):(regs - 1)
        foreach(f -> rm(joinpath(SAVED, f)), readdir(SAVED))
        empty!(REGISTERS)
        touch(CAPTURE)
        first_run = run_loop(body, Val(cap))
        rm(CAPTURE)
        second_run = run_loop(body, Val(cap))
        counts = (ndiff(first_run, reference), ndiff(second_run, first_run))
        any(>(0), counts) && push!(wrong, cap)
        cubins = filter(f -> endswith(f, ".cubin"), readdir(SAVED))
        hazards = "$(length(cubins)) cubins kept"
        if length(cubins) == 1
            cubin = joinpath(OUT, "$(name)_cap$cap.cubin")
            mv(joinpath(SAVED, only(cubins)), cubin; force = true)
            sass = joinpath(OUT, "$(name)_cap$cap.sass")
            hazards = try
                write(sass, read(`$nvdisasm -c -g $cubin`, String))
                report = read(ignorestatus(`python3 $checker $cubin $sass ""`), String)
                write(joinpath(OUT, "$(name)_cap$cap.hazards.txt"), report)
                lines = split(report, '\n')
                stop = something(findfirst(l -> startswith(l, "hazards if"), lines), length(lines) + 1)
                raw = filter(l -> occursin(r"RAW on SB5: \S+ LDL", l), lines[1:(stop - 1)])
                isempty(raw) || push!(flagged, cap)
                isempty(raw) ? "no unwaited LDL reads" :
                "$(length(raw)) unwaited LDL reads, first: $(strip(first(raw)))"
            catch err
                "checker failed: $(sprint(showerror, err))"
            end
        end
        println("$name cap $cap ($(join(REGISTERS, ' ')) registers): differs from no cap at ",
            "$(counts[1]), between runs at $(counts[2]); $hazards")
        flush(stdout)
    end
    println("$name: caps with wrong results: ", isempty(wrong) ? "none" : join(wrong, ' '),
        "; caps with unwaited LDL reads: ", isempty(flagged) ? "none" : join(flagged, ' '),
        "; done after ", minutes(), " min")
    return reference
end

results = Dict(name => check_body(name) for name in split(ENV["BODY"]))
for name in keys(results)
    haskey(results, "full") && println("$name vs full: differs at ", ndiff(results[name], results["full"]))
end

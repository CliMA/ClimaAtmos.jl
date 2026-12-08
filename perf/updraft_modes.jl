# Temporary check (not for merging): the loops of `set_updraft_microphysics_tendency_cache!`
# (`CA.UPDRAFT_MP_MODE`) on one state, after STEPS0 steps of a ClimaAtmos configuration and
# with the draft condensate set to smooth patterns. Each loop runs twice, and every result is
# compared with the first result of the uncapped point loop. The point loop runs with register
# caps from 32 to 255. The ptxas log of each new kernel is printed (registers, spills, stack
# frame). Last, the capped loops run again under a 64 KB stack limit per thread.
import ClimaComms
ClimaComms.@import_required_backends
import CUDA
import Logging
import ClimaAtmos as CA
import ClimaCore: Fields
import ClimaTimeSteppers as CTS

struct PtxasLogger <: Logging.AbstractLogger end
Logging.min_enabled_level(::PtxasLogger) = Logging.Debug
Logging.shouldlog(::PtxasLogger, args...) = true
Logging.catch_exceptions(::PtxasLogger) = true
Logging.handle_message(::PtxasLogger, level, message, args...; kwargs...) =
    message isa AbstractString && startswith(message, "PTX compiler log") &&
    foreach(l -> occursin(r"registers|spill|stack|Stack|lmem", l) && println("    ", strip(l)),
        split(message, '\n'))

(; config_file, job_id) = CA.commandline_kwargs()
(; integrator) = CA.get_simulation(CA.AtmosConfig(config_file; job_id))
foreach(_ -> CTS.step!(integrator), 1:parse(Int, get(ENV, "STEPS0", "3")))
(Y, p) = (integrator.u, integrator.p)
(; microphysics_model, turbconv_model) = p.atmos
function tendencies(mode, cap = 64)
    CA.UPDRAFT_MP_MODE[] = mode
    CA.UPDRAFT_MP_CAP[] = cap
    CA.set_updraft_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)
    return Array(parent(p.precomputed.ᶜmp_tendencyʲs))
end
function logged_tendencies(label, args...)
    println("$label: compiling and running")
    return Logging.with_logger(() -> tendencies(args...), PtxasLogger())
end

(; lat, long, z) = Fields.coordinate_field(Y.c)
sgs = Y.c.sgsʲs.:1
@. sgs.q_lcl = 5.0f-4 * (1 + sind(3 * long) * cosd(2 * lat)) * exp(-z / 4000)
@. sgs.q_icl = 2.0f-4 * (1 - sind(4 * lat)) * (1 - exp(-z / 6000))
@. sgs.q_rai = 2.0f-4 * (1 + cosd(5 * long)) * exp(-z / 3000)
@. sgs.q_sno = 1.0f-4 * (1 + sind(7 * long)) * (1 - exp(-z / 5000))

ulps(a, b) = abs(Float64(a) - Float64(b)) / eps(max(abs(a), abs(b)))
function report(label, result, base)
    pairs = filter(((a, b),) -> !isequal(a, b), collect(zip(result, base)))
    finite = filter(((a, b),) -> isfinite(a) && isfinite(b), pairs)
    d = map(((a, b),) -> ulps(a, b), finite)
    println(rpad(label, 48), " differ at ", length(pairs), " values (",
        length(pairs) - length(finite), " not finite, ", count(<=(2), d),
        " by at most 2 ulps)")
end

reference = logged_tendencies("point_nocap", :point_nocap)
println("tendencies of size ", size(reference), ", ", count(!iszero, reference), " nonzero")
loops = Tuple{String, Tuple}[("$mode", (mode,)) for mode in (:point_nocap, :column_nocap, :slab_nocap,
    :point_stored, :column_stored, :slab)]
append!(loops, [("point cap $cap", (:point_capvar, cap)) for cap in (32, 48, 64, 96, 128, 168, 255)])
first_run = Dict(label => logged_tendencies(label, args...) for (label, args) in loops)
for (label, args) in loops
    report("$label run 1 vs point_nocap", first_run[label], reference)
    report("$label run 2 vs run 1", tendencies(args...), first_run[label])
end

limits = parentmodule(CUDA.limit)
println("stack limit per thread: ", CUDA.limit(limits.CU_LIMIT_STACK_SIZE), " bytes")
CUDA.limit!(limits.CU_LIMIT_STACK_SIZE, 64 * 1024)
println("stack limit per thread: ", CUDA.limit(limits.CU_LIMIT_STACK_SIZE), " bytes")
for (label, args) in loops
    report("$label at a 64 KB stack vs point_nocap", tendencies(args...), reference)
end

# Temporary check (not for merging): the point loop of `set_updraft_microphysics_tendency_cache!`
# (`CA.UPDRAFT_MP_MODE = :point_capvar`) under register caps around 64, on one state after STEPS0
# steps of a ClimaAtmos configuration, with the draft condensate set to smooth patterns. Each loop
# runs twice, and every result is compared with the first result of the uncapped point loop. The
# caps of 64 and 48 also run with blocks of at most 960, 896, and 512 threads. The ptxas log of
# each new kernel (registers, spills, stack frame) and each new launch configuration are printed.
import ClimaComms
ClimaComms.@import_required_backends
import CUDA
import Logging
import ClimaCore
import ClimaAtmos as CA
import ClimaCore: Fields
import ClimaTimeSteppers as CTS

const CCEXT = Base.get_extension(ClimaCore, :ClimaCoreCUDAExt)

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

# Every launch configuration chosen since the last call, as (threads, blocks, limit).
seen_configs = Set(keys(CCEXT.LAUNCH_CONFIGURATION_CACHE))
function new_configs()
    new = setdiff(keys(CCEXT.LAUNCH_CONFIGURATION_CACHE), seen_configs)
    union!(seen_configs, new)
    return [CCEXT.LAUNCH_CONFIGURATION_CACHE[k] for k in new]
end
function tendencies(mode, cap = 64)
    CA.UPDRAFT_MP_MODE[] = mode
    CA.UPDRAFT_MP_CAP[] = cap
    CA.set_updraft_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)
    return Array(parent(p.precomputed.ᶜmp_tendencyʲs))
end
function logged_tendencies(label, args...)
    println("$label: compiling and running")
    result = Logging.with_logger(() -> tendencies(args...), PtxasLogger())
    foreach(c -> println("    launch: ", c), new_configs())
    return result
end
# Launch configurations with blocks of at most `threads` threads, from here on.
function limit_block_threads!(threads)
    attributes = CCEXT.device_attributes()
    CCEXT.DEVICE_ATTRIBUTE_CACHE[] = merge(attributes, (; max_threads_per_block = threads))
    empty!(CCEXT.LAUNCH_CONFIGURATION_CACHE)
    empty!(seen_configs)
    println("blocks of at most $threads threads")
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
function check(label, args...)
    first_run = logged_tendencies(label, args...)
    report("$label run 1 vs point_nocap", first_run, reference)
    report("$label run 2 vs run 1", tendencies(args...), first_run)
end

println(CUDA.name(CUDA.device()), ", compute capability ", CUDA.capability(CUDA.device()))
reference = logged_tendencies("point_nocap", :point_nocap)
println("tendencies of size ", size(reference), ", ", count(!iszero, reference), " nonzero")
for cap in (48, 56, 60, 63, 64)
    check("point cap $cap", :point_capvar, cap)
end
for threads in (960, 896, 512)
    limit_block_threads!(threads)
    check("point cap 64, blocks of at most $threads", :point_capvar, 64)
    check("point cap 48, blocks of at most $threads", :point_capvar, 48)
end

# Temporary A/B timing (not for merging): `set_updraft_microphysics_tendency_cache!` as a
# column loop and as a slab loop (`CA.SLAB_UPDRAFT_MP`), on the state of a ClimaAtmos
# configuration after STEPS0 steps, and again after the draft condensate is set to smooth
# patterns. In each state, the two loops are compared, and then timed in ROUNDS
# interleaved rounds of CALLS calls each.
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields
import ClimaTimeSteppers as CTS

(; config_file, job_id) = CA.commandline_kwargs()
(; integrator) = CA.get_simulation(CA.AtmosConfig(config_file; job_id))
steps0 = parse(Int, get(ENV, "STEPS0", "3"))
foreach(_ -> CTS.step!(integrator), 1:steps0)
(Y, p) = (integrator.u, integrator.p)
device = ClimaComms.device(Y.c)
(; microphysics_model, turbconv_model) = p.atmos
function update!(slab)
    CA.SLAB_UPDRAFT_MP[] = slab
    CA.set_updraft_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)
end
tendencies(slab) = (update!(slab); Array(parent(p.precomputed.ᶜmp_tendencyʲs)))
rounds = parse(Int, get(ENV, "ROUNDS", "20"))
calls = parse(Int, get(ENV, "CALLS", "10"))
med(x) = sort(x)[cld(length(x), 2)]

function compare_and_time(label)
    (column, slab) = (tendencies(false), tendencies(true))
    finite = isfinite.(column) .& isfinite.(slab)
    @info label device size(column) count(column .== slab) count(finite) count(
        !iszero,
        column,
    ) maximum(abs, (slab .- column)[finite]) maximum(abs, column[finite])
    ms = Dict(false => Float64[], true => Float64[])
    for _ in 1:rounds, slab in (false, true)
        elapsed = ClimaComms.elapsed(() -> foreach(_ -> update!(slab), 1:calls), device)
        push!(ms[slab], 1e3 * elapsed / calls)
    end
    for slab in (false, true)
        println(
            label, ": ", (slab ? "slab" : "column"), " loop: median ",
            round(med(ms[slab]); digits = 3), " ms, min ",
            round(minimum(ms[slab]); digits = 3), " ms per call over ", rounds,
            " rounds of ", calls, " calls",
        )
    end
    change = round(100 * (med(ms[true]) / med(ms[false]) - 1); digits = 1)
    println(label, ": slab vs column: ", change, "%")
end

compare_and_time("state after $steps0 steps")
(; lat, long, z) = Fields.coordinate_field(Y.c)
sgs = Y.c.sgsʲs.:1
@. sgs.q_lcl = 5.0f-4 * (1 + sind(3 * long) * cosd(2 * lat)) * exp(-z / 4000)
@. sgs.q_icl = 2.0f-4 * (1 - sind(4 * lat)) * (1 - exp(-z / 6000))
@. sgs.q_rai = 2.0f-4 * (1 + cosd(5 * long)) * exp(-z / 3000)
@. sgs.q_sno = 1.0f-4 * (1 + sind(7 * long)) * (1 - exp(-z / 5000))
compare_and_time("draft condensate set to smooth patterns")

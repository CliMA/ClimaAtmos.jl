# Temporary check (not for merging): the loops of `set_updraft_microphysics_tendency_cache!`
# (`CA.UPDRAFT_MP_MODE`) on one state, after STEPS0 steps of a ClimaAtmos configuration and
# with the draft condensate set to smooth patterns. Every mode runs in two rounds. Each result
# is compared with the first result of the uncapped slab loop (:slab_nocap), and each
# second-round result with the first-round result of its mode. The inputs of the loops are
# compared before and after all rounds, to detect writes outside the outputs.
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields
import ClimaTimeSteppers as CTS

(; config_file, job_id) = CA.commandline_kwargs()
(; integrator) = CA.get_simulation(CA.AtmosConfig(config_file; job_id))
foreach(_ -> CTS.step!(integrator), 1:parse(Int, get(ENV, "STEPS0", "3")))
(Y, p) = (integrator.u, integrator.p)
(; microphysics_model, turbconv_model) = p.atmos
modes = (:slab_nocap, :column_stored, :column_nocap, :point_stored, :point_nocap,
    :broadcast_stored, :slab, :column)
function tendencies(mode)
    CA.UPDRAFT_MP_MODE[] = mode
    CA.set_updraft_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)
    return Array(parent(p.precomputed.ᶜmp_tendencyʲs))
end

(; lat, long, z) = Fields.coordinate_field(Y.c)
sgs = Y.c.sgsʲs.:1
@. sgs.q_lcl = 5.0f-4 * (1 + sind(3 * long) * cosd(2 * lat)) * exp(-z / 4000)
@. sgs.q_icl = 2.0f-4 * (1 - sind(4 * lat)) * (1 - exp(-z / 6000))
@. sgs.q_rai = 2.0f-4 * (1 + cosd(5 * long)) * exp(-z / 3000)
@. sgs.q_sno = 1.0f-4 * (1 + sind(7 * long)) * (1 - exp(-z / 5000))

inputs() = map(x -> Array(parent(x)),
    (Y.c, Y.f, p.precomputed.ᶜρʲs, p.precomputed.ᶜTʲs, p.precomputed.ᶜp, p.core.ᶜΦ))
inputs_before = inputs()
first_round = Dict(mode => tendencies(mode) for mode in modes)
second_round = Dict(mode => tendencies(mode) for mode in modes)
inputs_after = inputs()
for (name, a, b) in zip((:Y_c, :Y_f, :ᶜρʲs, :ᶜTʲs, :ᶜp, :ᶜΦ), inputs_before, inputs_after)
    println("input ", rpad(string(name), 6), " changed at ", count(.!isequal.(a, b)), " of ",
        length(a), " values")
end

reference = first_round[:slab_nocap]
println("tendencies of size ", size(reference), " (levels, i, j, components, elements), ",
    count(!iszero, reference), " nonzero, max |value| ", maximum(abs, filter(isfinite, reference)))
ulps(a, b) = abs(Float64(a) - Float64(b)) / eps(max(abs(a), abs(b)))
function report(label, result, base)
    pairs = filter(((a, b),) -> !isequal(a, b), collect(zip(result, base)))
    finite = filter(((a, b),) -> isfinite(a) && isfinite(b), pairs)
    d = map(((a, b),) -> ulps(a, b), finite)
    flips = count(((a, b),) -> iszero(a) != iszero(b) || signbit(a) != signbit(b), finite)
    println(rpad(label, 42), " differ at ", length(pairs), " values (",
        length(pairs) - length(finite), " not finite): ", count(<=(2), d), " by at most 2 ulps, ",
        count(x -> 2 < x <= 1024, d), " by 3 to 1024 ulps, ", count(>(1024), d), " by more; ",
        flips, " zero or sign flips")
end
for mode in modes
    report("$mode round 1 vs slab_nocap round 1", first_round[mode], reference)
    report("$mode round 2 vs slab_nocap round 1", second_round[mode], reference)
    report("$mode round 2 vs $mode round 1", second_round[mode], first_round[mode])
end

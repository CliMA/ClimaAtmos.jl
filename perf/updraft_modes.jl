# Temporary check (not for merging): the loops of `set_updraft_microphysics_tendency_cache!`
# (`CA.UPDRAFT_MP_MODE`) on one state, after STEPS0 steps of a ClimaAtmos configuration and
# with the draft condensate set to smooth patterns. Every mode is compared with the column
# loop that reads the stored draft velocities (:column_stored), and the vertical velocity
# that the column loop computes from faces is compared with the one from stored velocities.
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: DataLayouts, Fields
import ClimaTimeSteppers as CTS

(; config_file, job_id) = CA.commandline_kwargs()
(; integrator) = CA.get_simulation(CA.AtmosConfig(config_file; job_id))
foreach(_ -> CTS.step!(integrator), 1:parse(Int, get(ENV, "STEPS0", "3")))
(Y, p) = (integrator.u, integrator.p)
(; microphysics_model, turbconv_model) = p.atmos
modes = (:column_stored, :column, :slab, :slab_nocap, :point_stored, :broadcast_stored)
function tendencies(mode)
    CA.UPDRAFT_MP_MODE[] = mode
    CA.set_updraft_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)
    return Array(parent(p.precomputed.ᶜmp_tendencyʲs))
end
differ(a, b) = .!isequal.(a, b)

(; lat, long, z) = Fields.coordinate_field(Y.c)
sgs = Y.c.sgsʲs.:1
@. sgs.q_lcl = 5.0f-4 * (1 + sind(3 * long) * cosd(2 * lat)) * exp(-z / 4000)
@. sgs.q_icl = 2.0f-4 * (1 - sind(4 * lat)) * (1 - exp(-z / 6000))
@. sgs.q_rai = 2.0f-4 * (1 + cosd(5 * long)) * exp(-z / 3000)
@. sgs.q_sno = 1.0f-4 * (1 + sind(7 * long)) * (1 - exp(-z / 5000))

results = Dict(mode => tendencies(mode) for mode in modes)
reference = results[:column_stored]
println("tendencies of size ", size(reference), " (levels, i, j, components, elements), ",
    count(!iszero, reference), " nonzero")
for mode in modes
    d = differ(results[mode], reference)
    finite = isfinite.(results[mode]) .& isfinite.(reference)
    maxdiff = maximum(abs, (results[mode] .- reference)[finite .& d]; init = 0.0f0)
    println(rpad(string(mode), 18), " differs from :column_stored at ", count(d), " values, max |diff| ", maxdiff)
    if count(d) > 0
        println("    per level: ", vec(sum(d; dims = (2, 3, 4, 5))))
        println("    per component: ", vec(sum(d; dims = (1, 2, 3, 5))))
    end
end

ᶜw_faces = similar(Y.c.ρ)
ᶜw_stored = similar(Y.c.ρ)
DataLayouts.foreach_column(ᶜw_faces, Y.c, Y.f) do ᶜw, Yc, Yf
    ᶜuʲ = CA.ᶜdraft_velocity(Yc.uₕ, Yf.sgsʲs.:(1).u₃)
    @. ᶜw = CA.w_component(CA.WVec(ᶜuʲ))
end
ᶜu1 = CA.set_draft_velocities!(p.scratch.ᶜtemp_C123s, Y, p).:(1)
@. ᶜw_stored = CA.w_component(CA.WVec(ᶜu1))
(a, b) = (Array(parent(ᶜw_faces)), Array(parent(ᶜw_stored)))
println("vertical velocity from faces vs stored: ", count(differ(a, b)), " of ", length(a),
    " values differ, max |diff| ", maximum(abs, a .- b), ", max |w| ", maximum(abs, a))

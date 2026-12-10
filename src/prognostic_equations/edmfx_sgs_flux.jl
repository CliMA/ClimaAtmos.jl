#####
##### Tendencies applied to the grid-mean atmospheric state due to subgrid-scale (SGS)
##### fluxes computed by the EDMFX scheme
#####

"""
    edmfx_sgs_mass_flux_tendency!(Yₜ, Y, p, t, turbconv_model)

Apply the divergence of the vertical SGS mass fluxes of the PROPHET scheme
(`EDMFX` in code) to the grid-mean prognostic variables.

The SGS flux of a specific scalar `χ` is the transport by the subdomains minus
the resolved transport of the grid-mean advection,

    F = Σⱼ ρ̂aʲ u³ʲ χ̂ʲ + (ρ̂ u³ - Σⱼ ρ̂aʲ u³ʲ) χ̂⁰ - ρ̂ u³ χ̂
      = Σⱼ ρ̂aʲ u³ʲ (χ̂ʲ - χ̂⁰) + ρ̂ u³ (χ̂⁰ - χ̂),

so that the grid-mean advection plus the SGS flux is exactly the sum of the
draft fluxes `ρ̂aʲ u³ʲ χ̂ʲ` and the environment flux, and a scalar carried by the
drafts alone stays out of the environment. Here `ρ̂ = ᶠinterp(ρ J) / J` is the
face density of the grid-mean advection, `ρ̂aʲ u³ʲ` is the mass flux of the
draft continuity equation (`updraft_ρa_fluxes`), and the face values are
reconstructed with each subdomain's velocity: `χ̂ʲ` with the
`edmfx_upwinding` scheme, separately for the two parts of the draft
mass flux (the draft's own velocity and the horizontal wind's component across
sloping levels), as in the draft advection, and the environment value `χ̂⁰` and the
grid-mean value `χ̂` with the scheme of the grid-mean advection,
`grid_mean_upwinding`, so that the flux
vanishes, and the grid mean keeps the accuracy of its scheme, as the drafts
vanish.

Tendencies are applied to `Yₜ.c.ρe_tot`, `Yₜ.c.ρq_tot`, and every
auto-discovered SGS tracer (microphysics species and passive tracers). For
energy, the reconstructed scalar is `h - Φ - p/ρ` in each subdomain
(`h = mse + K`) and `e_tot - Φ` for the grid mean, which the grid-mean advection
reconstructs while keeping `Φ` and `p` central, so the central parts cancel. The
`q_tot` flux also increments `Yₜ.c.ρ`, since SGS moisture transport moves
(moist) air mass, mirroring the diffusive-flux treatment. Vertical SGS momentum
fluxes are not yet included.

The `PrognosticEDMFX` method is gated on `p.atmos.edmfx_model.sgs_mass_flux`;
the generic method is a no-op. Mutates `Yₜ.c`; returns `nothing`. See the
"PROPHET: Overview and Equations" page (`docs/src/prophet.md`).
"""
edmfx_sgs_mass_flux_tendency!(Yₜ, Y, p, t, turbconv_model) = nothing

function edmfx_sgs_mass_flux_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model::PrognosticEDMFX,
)
    p.atmos.edmfx_model.sgs_mass_flux || return nothing
    # Fluxes of energy, total water, and the SGS tracers of all drafts in one fused column
    # loop. The face mass flux and the face values of each quantity are loop temporaries
    # (registers on GPUs) rather than scratch fields. The environment values enter the terms
    # of every draft. The resolved-transport term is the same for every draft, so it is
    # added only with the first one.
    (; ᶜh_tot, ᶜK) = p.precomputed
    (mass_flux_fields, mass_flux_consts) = sgs_mass_flux_inputs(Y, p)
    χ_names = sgs_tracer_names(Y)
    DataLayouts.foreach_column(
        Yₜ.c, Y.c, ᶜh_tot, ᶜK, mass_flux_fields,
    ) do Yₜc, Yc, ᶜh_tot, ᶜK, mass_flux_fields
        ᶜenv_values = environment_column_values(Yc, ᶜh_tot, ᶜK, χ_names, turbconv_model)
        add_drafts_sgs_mass_flux_tendencies!(
            Yₜc, Yc, ᶜenv_values, mass_flux_fields, χ_names, mass_flux_consts,
            turbconv_model,
        )
    end
    return nothing
end

"""
    sgs_mass_flux_inputs(Y, p)

The fields of the SGS mass-flux column bodies, and their constants
`(ρχ_names, edmfx_upwinding, grid_mean_upwinding)`. The fields are the named tuple
`(; ᶠu³, ᶠsgsʲs, ᶠu³⁰, ᶜK⁰, ᶜp, ᶜΦ)`, where `ᶠsgsʲs = Y.f.sgsʲs` holds the draft vertical
velocities.
"""
function sgs_mass_flux_inputs(Y, p)
    (; ᶠu³, ᶠu³⁰, ᶜK⁰, ᶜp) = p.precomputed
    (; ᶜΦ) = p.core
    (; edmfx_upwinding, grid_mean_upwinding) = p.atmos.numerics
    fields = (; ᶠu³, ᶠsgsʲs = Y.f.sgsʲs, ᶠu³⁰, ᶜK⁰, ᶜp, ᶜΦ)
    consts = (
        unrolled_map(get_ρχ_name, sgs_tracer_names(Y)),
        edmfx_upwinding,
        grid_mean_upwinding,
    )
    return (fields, consts)
end

# The SGS mass-flux tendencies of every draft in one column of a fused loop, with
# the environment values of `environment_column_values` and the fields of
# `sgs_mass_flux_inputs`.
@inline function add_drafts_sgs_mass_flux_tendencies!(
    Yₜc, Yc, (_, ᶜmse⁰, ᶜχ⁰s), fields, χ_names,
    (ρχ_names, draft_upwinding, gm_upwinding), turbconv_model,
)
    (; ᶠu³, ᶠsgsʲs, ᶠu³⁰, ᶜK⁰, ᶜp, ᶜΦ) = fields
    unrolled_foreach(StaticOneTo(n_mass_flux_subdomains(turbconv_model))) do j
        @inline
        ᶜsgsʲ = getproperty(Yc.sgsʲs, j)
        ᶠu₃ʲ = getproperty(ᶠsgsʲs, j).u₃
        ᶜχʲs = unrolled_map(name -> MatrixFields.get_field(ᶜsgsʲ, name), χ_names)
        ᶜKʲ = compute_kinetic(Yc.uₕ, ᶠu₃ʲ)
        add_sgs_mass_flux_tendencies!(
            Yₜc, Yc, ᶠu³, ᶠu₃ʲ, ᶠu³⁰, ᶜsgsʲ.ρa, ᶜsgsʲ.mse, ᶜKʲ, ᶜmse⁰, ᶜK⁰,
            ᶜsgsʲ.q_tot, first(ᶜχ⁰s), ᶜχʲs, Base.tail(ᶜχ⁰s), ρχ_names, ᶜp, ᶜΦ,
            Val(j == 1), draft_upwinding, gm_upwinding,
        )
    end
    return nothing
end

"""
    edmfx_entr_and_mass_flux_tendency!(Yₜ, Y, p, t, turbconv_model)

Add the tendencies of `edmfx_entr_detr_tendency!` and `edmfx_sgs_mass_flux_tendency!` in one
column loop. The mass fluxes and the entrainment of every draft share the environment values
of `environment_column_values`. Each component of `Yₜ` receives the terms of the two
functions in the same order as from separate calls. So the result does not depend on the
fusion. The generic method is a no-op.
"""
edmfx_entr_and_mass_flux_tendency!(Yₜ, Y, p, t, turbconv_model) = nothing

function edmfx_entr_and_mass_flux_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model::PrognosticEDMFX,
)
    (; ᶜh_tot, ᶜK) = p.precomputed
    χ_names = sgs_tracer_names(Y)
    (entr_fields, entr_consts) = entrainment_inputs(Y, p)
    (mass_flux_fields, mass_flux_consts) = sgs_mass_flux_inputs(Y, p)
    mass_flux = p.atmos.edmfx_model.sgs_mass_flux
    # The inputs share fields, which the loop takes once.
    DataLayouts.foreach_column(
        Yₜ.c, Y.c, ᶜh_tot, ᶜK, merge(entr_fields, mass_flux_fields),
    ) do Yₜc, Yc, ᶜh_tot, ᶜK, fields
        ᶜenv_values = environment_column_values(Yc, ᶜh_tot, ᶜK, χ_names, turbconv_model)
        mass_flux && add_drafts_sgs_mass_flux_tendencies!(
            Yₜc, Yc, ᶜenv_values, fields, χ_names, mass_flux_consts, turbconv_model,
        )
        add_entrainment_tendencies!(
            Yₜc, Yc, ᶜenv_values, fields, entr_consts, χ_names, turbconv_model,
        )
    end
    return nothing
end

"""
    add_sgs_mass_flux_tendencies!(Yₜc, Yc, ᶠu³, ᶠu₃ʲ, ᶠu³⁰, ᶜρaʲ, ᶜmseʲ, ᶜKʲ,
                                  ᶜmse⁰, ᶜK⁰, ᶜq_totʲ, ᶜq_tot⁰, ᶜχʲs, ᶜχ⁰s,
                                  ρχ_names, ᶜp, ᶜΦ, with_resolved,
                                  draft_upwinding, gm_upwinding)

Add the SGS mass-flux tendencies of one draft to the grid-mean `ρe_tot`,
`ρq_tot`, `ρ`, and the SGS tracers `ρχ_names` of one column: the draft term
`F (χ̂ʲ - χ̂⁰)`, with `F` the mass flux of the draft continuity
(`updraft_ρa_fluxes`, of the draft velocity `ᶠu₃ʲ` and the horizontal wind's
component across sloping levels), plus,
with `with_resolved = Val(true)`, the resolved-transport term `ρ̂ u³ (χ̂⁰ - χ̂)`
(see `edmfx_sgs_mass_flux_tendency!`). The draft values (suffix `ʲ`) are
reconstructed with `draft_upwinding`, separately for the two parts of `F` with
their velocities, as in the draft advection, and the environment
values (suffix `⁰`, with the environment velocity `ᶠu³⁰`) and grid-mean values
with `gm_upwinding`. Called inside the fused column loops of
`edmfx_sgs_mass_flux_tendency!` and `edmfx_entr_and_mass_flux_tendency!`.
"""
@inline function add_sgs_mass_flux_tendencies!(
    Yₜc,
    Yc,
    ᶠu³,
    ᶠu₃ʲ,
    ᶠu³⁰,
    ᶜρaʲ,
    ᶜmseʲ,
    ᶜKʲ,
    ᶜmse⁰,
    ᶜK⁰,
    ᶜq_totʲ,
    ᶜq_tot⁰,
    ᶜχʲs,
    ᶜχ⁰s,
    ρχ_names,
    ᶜp,
    ᶜΦ,
    with_resolved,
    draft_upwinding,
    gm_upwinding,
)
    ᶜJ = Fields.local_geometry_field(axes(Yc.ρ)).J
    ᶠJ = Fields.local_geometry_field(axes(ᶠu³)).J
    # The two parts of the draft mass flux, each with the velocity that orients
    # the draft face values it carries.
    ᶠuₕ³ = compute_ᶠuₕ³(Yc.uₕ, Yc.ρ)
    (ᶠflux_draft, ᶠflux_wind) = updraft_ρa_fluxes(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)
    ᶠdraft_fluxes = (
        (ᶠflux_draft, (@. lazy(upward_u³(CT3(ᶠu₃ʲ))))),
        (ᶠflux_wind, ᶠuₕ³),
    )
    ᶠresolved_flux =
        with_resolved isa Val{true} ? (@. lazy(ᶠinterp(Yc.ρ * ᶜJ) / ᶠJ * ᶠu³)) :
        nothing
    # Energy, with `Φ` and `p` central (see `add_energy_transport!`)
    ᶜp_over_ρ_plus_Φ = @. lazy(ᶜp / Yc.ρ + ᶜΦ)
    ᶜsʲ = @. lazy(ᶜmseʲ + ᶜKʲ - ᶜp_over_ρ_plus_Φ)
    ᶜs⁰ = @. lazy(ᶜmse⁰ + ᶜK⁰ - ᶜp_over_ρ_plus_Φ)
    ᶜs = @. lazy(specific(Yc.ρe_tot, Yc.ρ) - ᶜΦ)
    add_sgs_mass_flux_transport!(
        Yₜc.ρe_tot, ᶠdraft_fluxes, ᶠresolved_flux, ᶠu³⁰, ᶠu³,
        ᶜsʲ, ᶜs⁰, ᶜs, draft_upwinding, gm_upwinding,
    )
    if MatrixFields.has_field(Yc, @name(ρq_tot))
        ᶜq_tot = @. lazy(specific(Yc.ρq_tot, Yc.ρ))
        add_sgs_mass_flux_transport!(
            Yₜc.ρq_tot, ᶠdraft_fluxes, ᶠresolved_flux, ᶠu³⁰, ᶠu³,
            ᶜq_totʲ, ᶜq_tot⁰, ᶜq_tot, draft_upwinding, gm_upwinding,
        )
        # Effect of SGS water flux on (moist) air mass
        add_sgs_mass_flux_transport!(
            Yₜc.ρ, ᶠdraft_fluxes, ᶠresolved_flux, ᶠu³⁰, ᶠu³,
            ᶜq_totʲ, ᶜq_tot⁰, ᶜq_tot, draft_upwinding, gm_upwinding,
        )
    end
    MatrixFields.unrolled_foreach(
        map(tuple, ρχ_names, ᶜχʲs, ᶜχ⁰s),
    ) do (ρχ_name, ᶜχʲ, ᶜχ⁰)
        @inline
        ᶜρχ = MatrixFields.get_field(Yc, ρχ_name)
        ᶜρχₜ = MatrixFields.get_field(Yₜc, ρχ_name)
        ᶜχ = @. lazy(specific(ᶜρχ, Yc.ρ))
        add_sgs_mass_flux_transport!(
            ᶜρχₜ, ᶠdraft_fluxes, ᶠresolved_flux, ᶠu³⁰, ᶠu³,
            ᶜχʲ, ᶜχ⁰, ᶜχ, draft_upwinding, gm_upwinding,
        )
    end
    return nothing
end

# Add `-∂ᵥ(Σₖ Fₖ (χ̂ʲₖ - χ̂⁰) + ρ̂ u³ (χ̂⁰ - χ̂))` to `ᶜρχₜ`, where `ᶠdraft_fluxes`
# holds the parts `Fₖ` of the draft mass flux with the velocities that orient
# their draft face values `χ̂ʲₖ`, and the environment and grid-mean values take
# the scheme of the grid-mean advection; without the resolved term when
# `ᶠresolved_flux` is `nothing`. Inlined, since it runs inside loop bodies.
@inline function add_sgs_mass_flux_transport!(
    ᶜρχₜ, ᶠdraft_fluxes, ᶠresolved_flux, ᶠu³⁰, ᶠu³, ᶜχʲ, ᶜχ⁰, ᶜχ,
    draft_upwinding, gm_upwinding,
)
    ((ᶠflux_draft, ᶠu³_draft), (ᶠflux_wind, ᶠuₕ³)) = ᶠdraft_fluxes
    ᶠχʲ_draft = sgs_face_value(ᶠu³_draft, ᶜχʲ, draft_upwinding)
    ᶠχʲ_wind = sgs_face_value(ᶠuₕ³, ᶜχʲ, draft_upwinding)
    ᶠχ⁰ = sgs_face_value(ᶠu³⁰, ᶜχ⁰, gm_upwinding)
    ᶠdraft_term = @. lazy(
        ᶠflux_draft * (ᶠχʲ_draft - ᶠχ⁰) + ᶠflux_wind * (ᶠχʲ_wind - ᶠχ⁰),
    )
    if isnothing(ᶠresolved_flux)
        @. ᶜρχₜ -= ᶜadvdivᵥ(ᶠdraft_term)
    else
        ᶠχ = sgs_face_value(ᶠu³, ᶜχ, gm_upwinding)
        @. ᶜρχₜ -= ᶜadvdivᵥ(ᶠdraft_term + ᶠresolved_flux * (ᶠχ⁰ - ᶠχ))
    end
    return nothing
end

"""
    sgs_face_value(ᶠu³, ᶜχ, upwinding)

Return a lazy face field with the value of the center scalar `ᶜχ` reconstructed
on faces for transport by the velocity `ᶠu³`: the central interpolant for
`Val(:none)`, and otherwise the upwind-biased reconstruction of
`vertical_transport` (`Val(:first_order)`, `Val(:third_order)`, or
`Val(:vanleer_limiter)`, the latter without its Courant-number factor). Only the
direction of `ᶠu³` matters; a zero velocity is treated as upward.
"""
@inline sgs_face_value(ᶠu³, ᶜχ, ::Val{:none}) = @. lazy(ᶠinterp(ᶜχ))
@inline sgs_face_value(ᶠu³, ᶜχ, ::Val{:first_order}) =
    @. lazy(upwind_face_value(ᶠupwind1(unit_u³(ᶠu³), ᶜχ), ᶠu³))
@inline sgs_face_value(ᶠu³, ᶜχ, ::Val{:third_order}) =
    @. lazy(upwind_face_value(ᶠupwind3(unit_u³(ᶠu³), ᶜχ), ᶠu³))
@inline function sgs_face_value(ᶠu³, ᶜχ, ::Val{:vanleer_limiter})
    FT = Spaces.undertype(axes(ᶠu³))
    return @. lazy(
        upwind_face_value(ᶠlin_vanleer(unit_u³(ᶠu³), ᶜχ, $(zero(FT))), ᶠu³),
    )
end

# The unit contravariant velocity `±1` in the direction of `u³` (upward for a
# zero velocity), and the face value `χ̂` recovered from the upwind product
# `±χ̂` with it.
@inline unit_u³(u³) = CT3(u³_sign(u³))
@inline u³_sign(u³) =
    u³_component(u³) >= 0 ? one(u³_component(u³)) : -one(u³_component(u³))
@inline upwind_face_value(unit_product, u³) = u³_component(unit_product) * u³_sign(u³)

"""
    ᶜenv_diffusing_water(Y, p)

Return `(q_tot_eff⁰, q_lcl⁰, q_icl⁰)`, the diffusing total, liquid, and ice water
of the EDMFX environment (the subdomain counterpart of
`ᶜdiffusing_water_phases`). With non-equilibrium microphysics,
`q_tot_eff⁰ = q_tot⁰ - q_rai⁰ - q_sno⁰` and the suspended cloud species are the
diagnosed environment specific humidities; with an equilibrium scheme,
`q_tot_eff⁰ = q_tot⁰` and the cloud species are the diagnosed `ᶜq_liq⁰` and
`ᶜq_ice⁰` (`ᶜenv_thermo_fields`).
"""
function ᶜenv_diffusing_water(Y, p)
    (; turbconv_model, microphysics_model) = p.atmos
    (; ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
    ᶜρa⁰ = @. lazy(ρa⁰(Y.c.ρ, Y.c.sgsʲs, turbconv_model))
    nonequil_val = Val(microphysics_model isa NonEquilibriumMicrophysics)
    return env_diffusing_water(
        Y.c, ᶜρa⁰, ᶜq_liq⁰, ᶜq_ice⁰, turbconv_model, nonequil_val,
    )
end

# `ᶜenv_diffusing_water` of the grid-mean state `ᶜY`, a whole field or one
# column of a fused loop, with the environment mass `ᶜρa⁰` and the cached
# diagnostic `ᶜq_liq⁰` and `ᶜq_ice⁰`.
@inline function env_diffusing_water(ᶜY, ᶜρa⁰, _, _, turbconv_model, ::Val{true})
    ᶜq_tot⁰ = ᶜspecific_env_value(@name(q_tot), ᶜY, ᶜρa⁰, turbconv_model)
    ᶜq_rai⁰ = ᶜspecific_env_value(@name(q_rai), ᶜY, ᶜρa⁰, turbconv_model)
    ᶜq_sno⁰ = ᶜspecific_env_value(@name(q_sno), ᶜY, ᶜρa⁰, turbconv_model)
    return (
        (@. lazy(ᶜq_tot⁰ - ᶜq_rai⁰ - ᶜq_sno⁰)),
        ᶜspecific_env_value(@name(q_lcl), ᶜY, ᶜρa⁰, turbconv_model),
        ᶜspecific_env_value(@name(q_icl), ᶜY, ᶜρa⁰, turbconv_model),
    )
end
@inline env_diffusing_water(ᶜY, ᶜρa⁰, ᶜq_liq⁰, ᶜq_ice⁰, turbconv_model, ::Val{false}) =
    (ᶜspecific_env_value(@name(q_tot), ᶜY, ᶜρa⁰, turbconv_model), ᶜq_liq⁰, ᶜq_ice⁰)

"""
    ᶜupdraft_diffusing_water(Y, p, ::Val{j})

Return `(q_tot_effʲ, q_lclʲ, q_iclʲ)`, the diffusing total, liquid, and ice water
of updraft `j`. With non-equilibrium microphysics,
`q_tot_effʲ = q_totʲ - q_raiʲ - q_snoʲ` and the suspended cloud species are read
from `Y.c.sgsʲs.:(j)`; with an equilibrium scheme, `q_tot_effʲ = q_totʲ` and the
cloud species are the diagnosed `ᶜq_liqʲs.:(j)` and `ᶜq_iceʲs.:(j)`
(`ᶜdraft_thermo_tuples`).
"""
function ᶜupdraft_diffusing_water(Y, p, ::Val{j}) where {j}
    (; ᶜq_liqʲs, ᶜq_iceʲs) = ᶜdraft_thermo_tuples(Y, p)
    nonequil_val = Val(p.atmos.microphysics_model isa NonEquilibriumMicrophysics)
    return updraft_diffusing_water(
        Y.c.sgsʲs.:($j), ᶜq_liqʲs.:($j), ᶜq_iceʲs.:($j), nonequil_val,
    )
end

# `ᶜupdraft_diffusing_water` of the updraft state `ᶜsgsʲ`, a whole field or one
# column of a fused loop, with its cached diagnostic `ᶜq_liqʲ` and `ᶜq_iceʲ`.
@inline updraft_diffusing_water(ᶜsgsʲ, ᶜq_liqʲ, ᶜq_iceʲ, ::Val{true}) = (
    (@. lazy(ᶜsgsʲ.q_tot - ᶜsgsʲ.q_rai - ᶜsgsʲ.q_sno)),
    ᶜsgsʲ.q_lcl,
    ᶜsgsʲ.q_icl,
)
@inline updraft_diffusing_water(ᶜsgsʲ, ᶜq_liqʲ, ᶜq_iceʲ, ::Val{false}) =
    (ᶜsgsʲ.q_tot, ᶜq_liqʲ, ᶜq_iceʲ)

"""
    ᶜupdraft_diffusing_mse!(ᶜmse_eff, Y, p, ::Val{j})

Return the moist static energy of updraft `j` with the enthalpy of the
non-diffusing precipitation replaced by that of dry air,

    mse_effʲ = mseʲ - (h_l(Tʲ) - h_d(Tʲ)) q_raiʲ - (h_i(Tʲ) - h_d(Tʲ)) q_snoʲ,

written into `ᶜmse_eff` with non-equilibrium microphysics. With an equilibrium
scheme, return `Y.c.sgsʲs.:(j).mse` itself.
"""
ᶜupdraft_diffusing_mse!(ᶜmse_eff, Y, p, ::Val{j}) where {j} =
    updraft_diffusing_mse!(
        ᶜmse_eff,
        Y.c.sgsʲs.:($j),
        p.precomputed.ᶜTʲs.:($j),
        CAP.thermodynamics_params(p.params),
        Val(p.atmos.microphysics_model isa NonEquilibriumMicrophysics),
    )

# `ᶜupdraft_diffusing_mse!` of the updraft state `ᶜsgsʲ` at the temperature
# `ᶜTʲ`, a whole field or one column of a fused loop (see `materialize_into!`).
# In a fused loop (`ᶜmse_eff === nothing`), it is a register temporary with either
# microphysics model.
@inline updraft_diffusing_mse!(_, ᶜsgsʲ, _, _, ::Val{false}) = ᶜsgsʲ.mse
@inline updraft_diffusing_mse!(::Nothing, ᶜsgsʲ, _, _, ::Val{false}) =
    register_copy(ᶜsgsʲ.mse)
@inline updraft_diffusing_mse!(ᶜmse_eff, ᶜsgsʲ, ᶜTʲ, thermo_params, ::Val{true}) =
    materialize_into!(
        ᶜmse_eff,
        (@. lazy(
            ᶜsgsʲ.mse -
            (
                TD.enthalpy_liquid(thermo_params, ᶜTʲ) -
                TD.enthalpy_dry(thermo_params, ᶜTʲ)
            ) * ᶜsgsʲ.q_rai -
            (
                TD.enthalpy_ice(thermo_params, ᶜTʲ) -
                TD.enthalpy_dry(thermo_params, ᶜTʲ)
            ) * ᶜsgsʲ.q_sno,
        )),
    )

"""
    edmfx_diffused_scalars(Y)

Return the `(χ_name, ρχ_name)` pairs of the grid-scale scalars that the PROPHET
diffusive fluxes transport down their own gradients besides energy and total
water: the `suspended_cloud_species` present in `Y`, then the passive tracers.

A scalar that the updrafts carry diffuses down its subdomain gradients; one that
they do not (such as the P3 ice number and rime quantities) diffuses down its
grid-mean gradient.
"""
edmfx_diffused_scalars(Y) = (
    unrolled_filter(
        pair -> MatrixFields.has_field(Y.c, pair[2]),
        suspended_cloud_species,
    )...,
    unrolled_map(
        ρχ_name -> (specific_tracer_name(ρχ_name), ρχ_name),
        passive_gs_tracer_names(Y),
    )...,
)

"""
    ᶠupdraft_diffusion_weight!(ᶠwʲ, ᶜρaʲ, ᶠK_h, f_j)

Write into `ᶠwʲ` (or allocate a column register field when `ᶠwʲ` is `nothing`)
and return the face weight of the vertical updraft diffusive flux `-ᶠwʲ ∇χʲ`,

    ᶠwʲ = f_j K_h H(ρaʲ),    H(x, y) = 2 / (1/x + 1/y),

where `H` is the harmonic (series-conductance) face mean of the updraft mass
`ρaʲ` floored at `eps` and `f_j` is `edmfx_updraft_kh_diffusion_factor`.

The intensive updraft equation divides the flux divergence by the cell value
`ρaʲ_c`, which is exact because `ρaʲ` evolves only through advection,
entrainment, and detrainment. Since
`H(ρaʲ_c, ρaʲ_nb) / ρaʲ_c = 2 ρaʲ_nb / (ρaʲ_c + ρaʲ_nb) ≤ 2`, that division
cancels against the series conductance: the intensive tendency is a three-point
diffusion of `χʲ` with effective face diffusivities between `0` and `2 f_j K_h`,
so the updraft relaxes toward its vertical neighbors at most twice as fast as
grid-mean diffusion at the same `K_h` for every value of `ρaʲ_c`, and the
extensive flux through a face bounded by a draft-free cell vanishes. (An
arithmetic face mean amplifies the intensive tendency by `ρaʲ_nb / ρaʲ_c`.)
"""
@inline function ᶠupdraft_diffusion_weight!(ᶠwʲ, ᶜρaʲ, ᶠK_h, f_j)
    ϵ_FT = eps(eltype(ᶠwʲ))
    @. ᶠwʲ = f_j * ᶠK_h / ᶠinterp(1 / max(ᶜρaʲ, ϵ_FT))
    return ᶠwʲ
end
@inline function ᶠupdraft_diffusion_weight!(::Nothing, ᶜρaʲ, ᶠK_h, f_j)
    ϵ_FT = eps(eltype(ᶠK_h))
    return @. f_j * ᶠK_h / ᶠinterp(1 / max(ᶜρaʲ, ϵ_FT))
end

"""
    edmfx_sgs_diffusive_flux_tendency!(Yₜ, Y, p, t, turbconv_model)

Apply the divergence of the SGS diffusive (K-theory) fluxes of the PROPHET
scheme (`EDMFX` in code) to the grid-mean and updraft states.

All fluxes use the face-native eddy diffusivity/viscosity `ᶠK_h`/`ᶠK_u`
from `set_face_diffusivities!`:

  - Total enthalpy: the flux
    `F_h = -ρ K_h [c_p ∇T + ∇Φ + (h_v + Φ) ∇q_tot_eff + (h_l - h_v) ∇q_lcl + (h_i - h_v) ∇q_icl]`
    (`add_sensible_heat_diffusionᵥ!`, `add_water_enthalpy_diffusionᵥ!`), with
    `c_p` the heat capacity of the diffusing mixture and
    `q_tot_eff = q_tot - q_rai - q_sno` the water that diffuses, applied to
    `Yₜ.c.ρe_tot`.
  - Total water and suspended cloud species: `q_tot_eff` diffuses with `K_h`
    (mirrored to `Yₜ.c.ρ` for moist mass conservation), while the
    `suspended_cloud_species` diffuse down their own gradients and rain and
    snow do not diffuse.
  - Other grid-scale tracers: passive tracers diffuse down their own gradients
    with `K_h`.
  - Momentum: `-2 ρ K_u 𝔈` with the vertical strain rate, applied to `Yₜ.c.uₕ`.
  - TKE (when prognostic): turbulent transport plus dissipation
    (`tke_dissipation`), applied to `Yₜ.c.ρtke`; negative TKE is relaxed to
    zero within one time step.

For `PrognosticEDMFX`, the grid-mean diffusive flux is the subdomain sum
`a⁰ F⁰ + Σⱼ aʲ Fʲ`, and when `p.atmos.edmfx_model.vertical_diffusion` is
enabled each updraft scalar `χʲ` (`mse`, `q_tot`, suspended cloud species, and
passive tracers) diffuses down its own vertical gradient (using
`q_tot_effʲ = q_totʲ - q_raiʲ - q_snoʲ` for `q_totʲ`, matching the updraft
contribution to `Yₜ.c.ρq_tot`). The updraft mass `ρaʲ` evolves only through
advection, entrainment, and detrainment, so the intensive updraft tendency is
the extensive flux divergence divided by `ρaʲ`, with the harmonic face weight of
`ᶠupdraft_diffusion_weight!` bounding the intensive relaxation rate by
`2 f_j K_h / Δz²` for every value of `ρaʲ`. The grid mean receives the draft
flux with each subdomain's `c_p` and `(h_μ + Φ) ∇q_μʲ`, which exceeds `∇mse_effʲ`
by `(h_d + Φ) ∇q_tot_effʲ`: the moist mass that `q_tot` diffusion adds and the
enthalpy of the dry air it displaces are both absorbed by the environment
residual. When
`p.atmos.edmfx_model.vertical_diffusion` is `false`, `PrognosticEDMFX` reduces
to the environment diffusive flux `a⁰ F⁰`. Grid-scale scalars that the updrafts
do not carry diffuse down their grid-mean gradients with `ρ K_h`.

Methods: generic no-op, and `Union{EDOnlyEDMFX, PrognosticEDMFX}`. The diffusive fluxes of
the second method are gated on `p.atmos.edmfx_model.sgs_diffusive_flux`. Its TKE sources are
gated on `use_prognostic_tke`. With `PrognosticEDMFX`, the scalar fluxes take one column
loop. The momentum flux, the TKE flux, and the TKE sources share another column loop.
Mutates `Yₜ.c` and returns `nothing`.

# TKE sources

The sources of the isotropic (intra-subdomain) TKE are shear and buoyancy production for
every EDMF model. For `PrognosticEDMFX`, these are followed by two sources of every updraft:
the pressure-drag return-to-isotropy source (when `edmfx_nh_pressure` is on) and the
detrainment shear-mixing source.

Both production terms are formed at the faces from the same factors as the diffusive fluxes
they parameterize (`set_face_diffusivities!`). They are then interpolated to the centers. So
each is the interpolated energy content of its flux:

  - Buoyancy production/destruction `−ρ interp(ᶠK_h ᶠbuoygrad)`, with the
    face buoyancy gradient of the scalar fluxes.
  - Shear production `+2 ρ interp(ᶠK_u ‖𝔈‖²)`, with the face strain rate `𝔈` of the momentum
    flux `−2 ρ K_u 𝔈` (`compute_strain_rate_face_vertical` of the grid-mean `ᶜu`). That flux
    acts on the horizontal wind only, so `‖𝔈‖² = |∂_z uₕ|² / 2` (`vertical_shear_norm_sqr`).
    At a face, `2 K_u ‖𝔈‖² Δz` is the resolved kinetic energy that the flux removes between
    the two adjacent centers. Summed over a column, the production equals the kinetic energy
    loss, up to the interpolation of `ρ` between centers and faces. The center norm
    `ᶜstrain_rate_norm`, which enters `Ri` and the mixing lengths, has a wider stencil.

Only the diffusive (intra-subdomain) piece of the Favre-averaged buoyancy flux enters this
budget. The coherent (mass-flux) piece is `Σ_m ρa^m (w^m - w) b^m`. Together with the work
of the updraft–environment force pair of `set_updraft_reference_density_excess!` (where that
is active), it powers the inter-subdomain (coherent) kinetic energy. It does so through the
buoyancy term of the subdomain momentum equations, which the prognostic velocities already
carry. Adding it here would double-count buoyancy production and spuriously inflate K near
cloud tops with active drafts. See the "PROPHET: Closures" page
(`docs/src/prophet_closures.md`) for the TKE budget.
"""
edmfx_sgs_diffusive_flux_tendency!(Yₜ, Y, p, t, turbconv_model) = nothing

function edmfx_sgs_diffusive_flux_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model::Union{EDOnlyEDMFX, PrognosticEDMFX},
)

    FT = Spaces.undertype(axes(Y.c))
    (; dt, params) = p
    turbconv_params = CAP.turbconv_params(params)
    (; ᶜu) = p.precomputed

    if p.atmos.edmfx_model.sgs_diffusive_flux

        (; ᶠK_h) = p.precomputed
        if turbconv_model isa PrognosticEDMFX
            # The vertical diffusive fluxes of energy, total water, and the
            # `edmfx_diffused_scalars`: the environment fluxes, then those of
            # each updraft when `apply_sgs_updraft`, with the updraft weight
            # factor `f_j`. Every subdomain shares one fused column loop. Each tendency is updated in the same order as in separate
            # broadcasts, so the result does not depend on the fusion.
            apply_sgs_updraft = p.atmos.edmfx_model.vertical_diffusion
            f_j = CAP.edmfx_updraft_kh_diffusion_factor(turbconv_params)
            microphysics_model = p.atmos.microphysics_model
            ϵ_FT = eps(FT)
            nonequil_val = Val(microphysics_model isa NonEquilibriumMicrophysics)
            thermo_params = CAP.thermodynamics_params(p.params)
            (; ᶜT⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
            (; ᶜTʲs) = p.precomputed
            draft_state = draft_thermo_state_function(p)
            # The blended cloud-species flux needs the closures of the 1M scheme.
            blend = Val(blended_cloud_species_flux(Y, p))
            blend_fields =
                blend isa Val{true} ?
                (p.precomputed.ᶜl_mix, p.precomputed.ᶜp, p.precomputed.ᶜsgs_moments) : ()
            blend_params = blend isa Val{true} ? cloud_species_blend_params(p) : nothing
            χ_pairs = edmfx_diffused_scalars(Y)
            DataLayouts.foreach_column(
                Yₜ.c, Y.c, ᶠK_h, p.core.ᶜΦ, ᶜT⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜTʲs,
                p.precomputed.ᶜp, blend_fields,
            ) do Yₜc, Yc, ᶠK_h, ᶜΦ, ᶜT⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜTʲs, ᶜp_gm,
            blend_fields
                # Environment: each scalar down its environmental gradient, or its
                # grid-mean gradient if the updrafts do not carry it
                ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
                ᶠw⁰ = @. ᶠinterp(ᶜρa⁰) * ᶠK_h
                ᶜT⁰ = register_copy(ᶜT⁰)
                ᶜq_water⁰ =
                    !(microphysics_model isa DryModel) ?
                    unrolled_map(
                        register_copy,
                        env_diffusing_water(
                            Yc, ᶜρa⁰, ᶜq_liq⁰, ᶜq_ice⁰, turbconv_model, nonequil_val,
                        ),
                    ) : nothing
                add_sensible_heat_diffusionᵥ!(
                    Yₜc.ρe_tot, ᶠw⁰, ᶜT⁰, ᶜq_water⁰, thermo_params, ᶜΦ,
                )
                !(microphysics_model isa DryModel) && add_water_diffusionᵥ!(
                    Yₜc, nothing, ᶠw⁰, ᶜT⁰, ᶜq_water⁰, thermo_params, ᶜΦ,
                )
                # Face fluxes of total water and liquid–ice static energy for the
                # blended cloud-species flux
                ᶜq_tot⁰ = isnothing(ᶜq_water⁰) ? nothing : ᶜq_water⁰[1]
                (ᶠF_qt⁰, ᶠF_sl⁰) =
                    blend isa Val{true} ?
                    (
                        (@. -(ᶠw⁰ * ᶠgradᵥ(ᶜq_tot⁰))),
                        ᶠliquid_ice_static_energy_flux!(
                            nothing, ᶠw⁰, ᶜT⁰, ᶜq_water⁰, thermo_params, ᶜΦ,
                        ),
                    ) : (nothing, nothing)
                MatrixFields.unrolled_foreach(χ_pairs) do (χ_name, ρχ_name)
                    @inline
                    ᶜρχₜ = MatrixFields.get_field(Yₜc, ρχ_name)
                    phase = cloud_species_phase(χ_name)
                    blended = blend isa Val{true} && !isnothing(phase)
                    if blended || MatrixFields.has_field(Yc.sgsʲs.:(1), χ_name)
                        # The blend implies the 1M scheme, whose environment cloud
                        # liquid and ice are the last two diffusing water values.
                        ᶜχ⁰ =
                            blended ? ᶜq_water⁰[phase isa TD.Liquid ? 2 : 3] :
                            Base.materialize(
                                ᶜspecific_env_value(χ_name, Yc, ᶜρa⁰, turbconv_model),
                            )
                        if blended
                            (ᶜl_mix, ᶜp, ᶜsgs_moments) = blend_fields
                            add_cloud_species_diffusionᵥ!(
                                ᶜρχₜ, ᶠw⁰, ᶠF_qt⁰, ᶠF_sl⁰, ᶜT⁰, ᶜq_water⁰, ᶜsgs_moments,
                                ᶜχ⁰, phase, nothing, blend_params, ᶜl_mix, ᶜp,
                                (@. lazy(specific(Yc.ρtke, Yc.ρ))),
                            )
                        else
                            @. ᶜρχₜ -= ᶜdiffdivᵥ(-(ᶠw⁰ * ᶠgradᵥ(ᶜχ⁰)))
                        end
                    else
                        ᶜρχ = MatrixFields.get_field(Yc, ρχ_name)
                        @. ᶜρχₜ -= ᶜdiffdivᵥ(
                            -(ᶠinterp(Yc.ρ) * ᶠK_h * ᶠgradᵥ(specific(ᶜρχ, Yc.ρ))),
                        )
                    end
                end

                # Updrafts: each scalar down its own gradient, with the extensive flux
                # divergence added to the grid mean
                apply_sgs_updraft || return nothing
                for j in 1:n_mass_flux_subdomains(turbconv_model)
                    ᶜsgsʲ = Yc.sgsʲs.:($j)
                    ᶜsgsʲₜ = Yₜc.sgsʲs.:($j)
                    ᶜTʲ = register_copy(ᶜTʲs.:($j))
                    ᶠwʲ = ᶠupdraft_diffusion_weight!(nothing, ᶜsgsʲ.ρa, ᶠK_h, f_j)
                    ᶜinv_ρaʲ = @. 1 / max(ᶜsgsʲ.ρa, ϵ_FT)
                    ᶜstateʲ = @. lazy(draft_state(ᶜsgsʲ, ᶜΦ, ᶜp_gm))
                    ᶜq_waterʲ =
                        !(microphysics_model isa DryModel) ?
                        unrolled_map(
                            register_copy,
                            updraft_diffusing_water(
                                ᶜsgsʲ,
                                (@. lazy(thermo_q_liq(ᶜstateʲ))),
                                (@. lazy(thermo_q_ice(ᶜstateʲ))),
                                nonequil_val,
                            ),
                        ) : nothing
                    add_sensible_heat_diffusionᵥ!(
                        Yₜc.ρe_tot, ᶠwʲ, ᶜTʲ, ᶜq_waterʲ, thermo_params, ᶜΦ,
                    )
                    ᶜmse_effʲ = updraft_diffusing_mse!(
                        nothing, ᶜsgsʲ, ᶜTʲ, thermo_params, nonequil_val,
                    )
                    @. ᶜsgsʲₜ.mse -= ᶜinv_ρaʲ * ᶜdiffdivᵥ(-(ᶠwʲ * ᶠgradᵥ(ᶜmse_effʲ)))
                    !(microphysics_model isa DryModel) && add_water_diffusionᵥ!(
                        Yₜc, (ᶜsgsʲₜ.q_tot, ᶜinv_ρaʲ), ᶠwʲ, ᶜTʲ, ᶜq_waterʲ,
                        thermo_params, ᶜΦ,
                    )
                    MatrixFields.unrolled_foreach(χ_pairs) do (χ_name, ρχ_name)
                        @inline
                        MatrixFields.has_field(ᶜsgsʲ, χ_name) || return
                        ᶜχʲ = register_copy(MatrixFields.get_field(ᶜsgsʲ, χ_name))
                        ᶜχʲₜ = MatrixFields.get_field(ᶜsgsʲₜ, χ_name)
                        ᶜρχₜ = MatrixFields.get_field(Yₜc, ρχ_name)
                        ᶜρχₜ_diffusion = @. -(ᶜdiffdivᵥ(-(ᶠwʲ * ᶠgradᵥ(ᶜχʲ))))
                        @. ᶜρχₜ += ᶜρχₜ_diffusion
                        @. ᶜχʲₜ += ᶜinv_ρaʲ * ᶜρχₜ_diffusion
                    end
                end
            end
        else
            ᶠρK_h = p.scratch.ᶠtemp_scalar
            @. ᶠρK_h = ᶠinterp(Y.c.ρ) * ᶠK_h
            add_scalar_diffusionᵥ!(
                Yₜ,
                Y,
                p,
                ᶠρK_h,
                p.scratch.ᶜtemp_scalar_3,
                p.scratch.ᶜtemp_scalar,
            )
        end
    end

    # Momentum and TKE diffusion and the TKE sources, in one fused column loop
    # that accumulates the TKE tendency in a loop temporary
    diffusion = p.atmos.edmfx_model.sgs_diffusive_flux
    prognostic_tke = use_prognostic_tke(turbconv_model)
    (diffusion || prognostic_tke) || return nothing
    (; ᶠK_u) = p.precomputed
    zero_FT = zero(FT)
    # The draft states and geometry of the pressure-drag and detrainment sources
    (draft_fields, draft_consts) =
        prognostic_tke && turbconv_model isa PrognosticEDMFX &&
        n_mass_flux_subdomains(turbconv_model) > 0 ?
        (
            (
                p.precomputed.ᶜρʲs, p.precomputed.ᶜρ_diffʲs, Y.f.sgsʲs,
                ᶜenv_velocity(Y, p), p.core.ᶠgradᵥ_ᶜΦ,
                Fields.coordinate_field(Y.c).z,
                Fields.level(Fields.coordinate_field(Y.f).z, Fields.half),
                Fields.local_geometry_field(Y.c), Fields.local_geometry_field(Y.f),
            ),
            (;
                updraft_closure_consts(params)...,
                entr_detr_buoy_inv_tau_max = CAP.entr_detr_buoy_inv_tau_max(
                    turbconv_params,
                ),
                half_FT = FT(0.5),
                ᶠbottom_bias_zero_bot = Operators.BottomBiasedC2F(
                    bottom = Operators.SetValue(FT(0)),
                ),
                nh_pressure = p.atmos.edmfx_model.nh_pressure,
                detr_model = p.atmos.edmfx_model.detr_model,
            ),
        ) : ((), ())
    (tke_fields, source_fields) =
        prognostic_tke ?
        (
            (p.precomputed.ᶜl_mix, p.precomputed.ρtke_flux),
            (p.precomputed.ᶠbuoygrad, p.precomputed.ᶠK_h, draft_fields),
        ) : ((), ((), (), ()))
    DataLayouts.foreach_column(
        Yₜ.c, Y.c, ᶠK_u, ᶜu, tke_fields, source_fields,
        ; maxregs = Val(48),
    ) do Yₜc, Yc, ᶠK_u, ᶜu, tke_fields, (ᶠbuoygrad, ᶠK_h, draft_fields)
        ᶜρtkeₜ = isempty(tke_fields) ? nothing : register_copy(Yₜc.ρtke)
        ᶠstrain_rate = Base.materialize(compute_strain_rate_face_vertical(ᶜu))
        if diffusion
            ᶠρaK_u = @. ᶠinterp(Yc.ρ) * ᶠK_u
            if !isempty(tke_fields)
                (ᶜl_mix, ρtke_flux) = tke_fields
                ᶜtke = @. lazy(specific(Yc.ρtke, Yc.ρ))
                ᶜdivᵥ_ρtke = Operators.DivergenceF2C(
                    top = Operators.SetValue(C3(zero_FT)),
                    bottom = Operators.SetValue(ρtke_flux),
                )
                @. ᶜρtkeₜ -=
                    ᶜdivᵥ_ρtke(-(ᶠρaK_u * ᶠgradᵥ(ᶜtke))) + ifelse(
                        ᶜtke >= zero_FT,
                        tke_dissipation(turbconv_params, Yc.ρtke, ᶜtke, ᶜl_mix),
                        Yc.ρtke / dt,
                    )
            end
            @. Yₜc.uₕ -= C12(ᶜdivᵥ(-(2 * ᶠρaK_u * ᶠstrain_rate)) / Yc.ρ)
        end
        isempty(tke_fields) && return
        # Shear and buoyancy production, then the pressure-drag source and the
        # detrainment shear-mixing source of every updraft
        ᶠshear_production = @. 2 * ᶠK_u * vertical_shear_norm_sqr(ᶠstrain_rate)
        @. ᶜρtkeₜ += Yc.ρ * ᶜinterp(ᶠshear_production)
        @. ᶜρtkeₜ -= Yc.ρ * ᶜinterp(ᶠK_h * ᶠbuoygrad)
        if !isempty(draft_fields)
            (ᶜρʲs, ᶜρ_diffʲs, ᶠsgsʲs, ᶜu⁰, ᶠgradᵥ_ᶜΦ, ᶜz, z_sfc, ᶜlg, ᶠlg) =
                draft_fields
            (;
                α_d, a_min, a_max, c_R, R_max, scale_height, entr_detr_buoy_inv_tau_max,
                half_FT, ᶠbottom_bias_zero_bot, nh_pressure, detr_model,
            ) = draft_consts
            draft_indices = StaticOneTo(n_mass_flux_subdomains(turbconv_model))
            ᶜa⁰_col = @. a⁰(Yc.sgsʲs, ᶜρʲs, turbconv_model)
            nh_pressure && for j in draft_indices
                ᶜρa_dragʲ = Yc.sgsʲs.:($j).ρa
                ᶜa_dragʲ = @. draft_area(ᶜρa_dragʲ, ᶜρʲs.:($$j))
                ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, ᶠsgsʲs.:($j).u₃)
                ᶜΔw_dragʲ = @. get_physical_w(ᶜuʲ - ᶜu⁰, ᶜlg)
                ᶜdrag_coeff = @. lazy(
                    pressure_drag_coefficient(
                        α_d, scale_height, ᶜa_dragʲ, ᶜa⁰_col, a_min, a_max,
                        ᶜz, z_sfc, c_R, R_max,
                    ),
                )
                @. ᶜρtkeₜ += ᶜρa_dragʲ * ᶜa⁰_col * ᶜdrag_coeff * abs(ᶜΔw_dragʲ)^3
            end
            for j in draft_indices
                ᶜρaʲ = Yc.sgsʲs.:($j).ρa
                ᶜρʲ = ᶜρʲs.:($j)
                ᶜaʲ = @. draft_area(ᶜρaʲ, ᶜρʲ)
                ᶠu³ʲ = register_copy(compute_ᶠu³(Yc.uₕ, Yc.ρ, ᶠsgsʲs.:($j).u₃))
                ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, ᶠsgsʲs.:($j).u₃)
                ᶜΔw = @. get_physical_w(ᶜuʲ - ᶜu⁰, ᶜlg)
                ᶜbuoy_inv_time_scale = @. lazy(
                    ᶜinterp(
                        detr_buoy_inv_time_scale(
                            get_physical_w(ᶠu³ʲ, ᶠlg),
                            vertical_buoyancy_acceleration(
                                ᶠinterp(ᶜρ_diffʲs.:($$j)),
                                ᶠgradᵥ_ᶜΦ,
                                ᶠlg,
                            ),
                            entr_detr_buoy_inv_tau_max,
                        ),
                    ),
                )
                ᶜdetr = @. lazy(
                    compute_detrainment(
                        turbconv_params,
                        ᶜaʲ,
                        ᶜρaʲ,
                        ᶜbuoy_inv_time_scale,
                        ᶜdivᵥ(ᶠbottom_bias_zero_bot(ᶜρaʲ) * ᶠu³ʲ),
                        detr_model,
                    ),
                )
                @. ᶜρtkeₜ += half_FT * ᶜdetr * ᶜρaʲ * ᶜΔw^2
            end
        end
        @. Yₜc.ρtke = ᶜρtkeₜ
    end
    return nothing
end

"""
    add_water_diffusionᵥ!(Yₜc, sgs_q_totₜ, ᶠw, ᶜT, ᶜq_water, thermo_params, ᶜΦ)

Add the water part of the vertical diffusive enthalpy flux of a subdomain
(`add_water_enthalpy_diffusionᵥ!`) to `Yₜc.ρe_tot`, and the divergence of its
diffusive flux of total water `-ᶠw ∇q_tot` to `Yₜc.ρq_tot` and `Yₜc.ρ`, in one
column of a fused loop. For an updraft, `sgs_q_totₜ` is the pair of its total
water tendency and inverse mass `1 / ρaʲ`, which receives the intensive
tendency; for the environment, it is `nothing`.
"""
@inline function add_water_diffusionᵥ!(
    Yₜc,
    sgs_q_totₜ,
    ᶠw,
    ᶜT,
    ᶜq_water,
    thermo_params,
    ᶜΦ,
)
    add_water_enthalpy_diffusionᵥ!(
        Yₜc.ρe_tot, ᶠw, ᶜT, ᶜq_water, thermo_params, ᶜΦ,
    )
    ᶜq_tot = ᶜq_water[1]
    ᶜρq_totₜ = @. -(ᶜdiffdivᵥ(-(ᶠw * ᶠgradᵥ(ᶜq_tot))))
    @. Yₜc.ρq_tot += ᶜρq_totₜ
    @. Yₜc.ρ += ᶜρq_totₜ
    if !isnothing(sgs_q_totₜ)
        (ᶜq_totʲₜ, ᶜinv_ρaʲ) = sgs_q_totₜ
        @. ᶜq_totʲₜ += ᶜinv_ρaʲ * ᶜρq_totₜ
    end
    return nothing
end

"""
    ᶜupdraft_horizontal_diffusion_weight!(ᶜwʲ, ᶜρ, ᶜρaʲ, ᶜK_h_h, f_j)

Write into `ᶜwʲ` (or, when `ᶜwʲ` is `nothing`, materialize as a register
temporary of a fused slab loop) and return the center weight of the horizontal
updraft diffusive flux `-ᶜwʲ ∇ₕχʲ`,

    ᶜwʲ = ρ f_j K_h_h âʲ,    âʲ = ⟨max(aʲ, a_ε)⁻⁴⟩ₑ^(-1/4),

where `aʲ = ρaʲ / ρ` is the draft area fraction, `⟨·⟩ₑ` is the `WJ`-weighted
element mean (`element_meanₕ`), `a_ε = horizontal_draft_area_floor(FT)`, and
`f_j` is `edmfx_updraft_kh_diffusion_factor`.

The power mean `âʲ` is a smooth element-wise minimum of the draft area, the
spectral-element counterpart of the harmonic face mean of
`ᶠupdraft_diffusion_weight!`. The weak divergence at a node draws on the flux at
every node of its element, so with the nodal area `aʲ` in the weight, dividing
the flux divergence by the local `ρaʲ` would amplify the intensive tendency by
the area ratio between nodes. Since `⟨a⁻⁴⟩ₑ ≥ ωᵢ aᵢ⁻⁴` at every node `i`, with
`ωᵢ` the node's share of the element's `WJ`, `âʲ ≤ ωᵢ^(-1/4) aᵢʲ`: the updraft
relaxes toward its horizontal neighbors at most `ω_min^(-1/4)` times as fast as
grid-mean diffusion at the same `f_j K_h_h` (about 3.5 for `GLL{4}`) for every
value of `ρaʲ`, and an element containing a draft-free node carries almost no
updraft flux. The grid mean receives the same flux divergence as the updraft,
so the environment receives no residual.
"""
@inline function ᶜupdraft_horizontal_diffusion_weight!(ᶜwʲ, ᶜρ, ᶜρaʲ, ᶜK_h_h, f_j)
    a_ε = horizontal_draft_area_floor(eltype(ᶜK_h_h))
    return materialize_into!(
        ᶜwʲ,
        (@. lazy(
            ᶜρ * f_j * ᶜK_h_h /
            sqrt(sqrt(element_meanₕ(1 / max(ᶜρaʲ / ᶜρ, a_ε)^4))),
        )),
    )
end

"""
    horizontal_draft_area_floor(FT)

Return the draft area fraction `a_ε = 10⁻⁸` below which a node counts as
draft-free in horizontal updraft diffusion, small enough to leave the updraft
fluxes unaffected and large enough that `a_ε⁻⁴` stays finite in single
precision.
"""
horizontal_draft_area_floor(FT) = FT(1e-8)

# Add the energy flux divergences of a subdomain with the weight `ᶜw` to
# `ᶜYₜ.ᶜρe_totₜ` in a fused slab loop, and its total-water flux
# divergence to `ᶜYₜ.ᶜρq_totₜ` and `ᶜYₜ.ᶜρₜ`; return that divergence (`nothing` in
# dry configurations).
@inline function add_subdomain_diffusionₕ!(ᶜYₜ, ᶜw, ᶜT, ᶜq_water, thermo_params, ᶜΦ)
    (; ᶜρe_totₜ, ᶜρq_totₜ, ᶜρₜ) = ᶜYₜ
    ᶜT = register_copy(ᶜT)
    ᶜq_water = isnothing(ᶜq_water) ? nothing : unrolled_map(register_copy, ᶜq_water)
    add_sensible_heat_diffusionₕ!(ᶜρe_totₜ, ᶜw, ᶜT, ᶜq_water, thermo_params, ᶜΦ)
    isnothing(ᶜq_water) && return nothing
    add_water_enthalpy_diffusionₕ!(ᶜρe_totₜ, ᶜw, ᶜT, ᶜq_water, thermo_params, ᶜΦ)
    ᶜρq_totₜ_diffusion = diffusion_divₕ(ᶜw, ᶜq_water[1])
    @. ᶜρq_totₜ += ᶜρq_totₜ_diffusion
    @. ᶜρₜ += ᶜρq_totₜ_diffusion
    return ᶜρq_totₜ_diffusion
end

"""
    edmfx_sgs_horizontal_diffusive_flux_tendency!(Yₜ, Y, p, t, turbconv_model)

Apply the horizontal component of the PROPHET (`EDMFX`) SGS diffusive flux
tendency using the horizontal eddy viscosity `ᶜK_u_h` and diffusivity `ᶜK_h_h`
computed with the horizontal node spacing `Δx_h`:

  - **Momentum (`uₕ`, `u₃`)** and **TKE (`ρtke`)**: diffused on the grid mean
    with `ᶜK_u_h`.
  - **Thermodynamics, water, and tracers**: for `EDOnlyEDMFX`, diffused on the
    grid mean via `add_scalar_diffusionₕ!`; for `PrognosticEDMFX`, assembled
    from the environment (`ρa⁰ K_h_h ∇ₕψ⁰`) plus, when
    `edmfx_model.horizontal_diffusion` is active, the updraft fluxes
    `ᶜwʲ ∇ₕψʲ` with the weight of `ᶜupdraft_horizontal_diffusion_weight!`. Each
    updraft equation receives its flux divergence divided by `ρaʲ` and the
    grid mean the flux divergence itself, so the environment's scalars receive
    no residual; as in `edmfx_sgs_diffusive_flux_tendency!`, the moist mass
    that `q_tot` diffusion adds and the enthalpy `(h_d + Φ) ∇ₕq_tot_effʲ` of
    the dry air it displaces go to the environment. Grid-scale scalars that
    the updrafts do not carry diffuse down
    their grid-mean gradients with `ρ K_h_h`. Rain and snow do not diffuse.

Always explicit; applied in the explicit remainder independently of `diff_mode`.

The scalars, the TKE, and `uₕ` are updated in one center slab loop, and `u₃` in
one face slab loop and one column loop, with the vertical velocity differences
and the face `ρ K_u` stored by a first column loop in `p.scratch` (`ᶜtemp_UVW`,
`ᶠtemp_UVW`, and `ᶠtemp_scalar`).
"""
edmfx_sgs_horizontal_diffusive_flux_tendency!(Yₜ, Y, p, t, turbconv_model) =
    nothing

function edmfx_sgs_horizontal_diffusive_flux_tendency!(
    Yₜ, Y, p, t, turbconv_model::Union{EDOnlyEDMFX, PrognosticEDMFX},
)
    p.atmos.edmfx_model.sgs_diffusive_flux_horizontal isa Val{true} ||
        return nothing
    iscolumn(axes(Y.c)) && return nothing
    (; microphysics_model) = p.atmos
    (; ᶜK_u_h, ᶜK_h_h, ᶜu) = p.precomputed
    # (materialized: the slab loop below applies horizontal operators to it)
    ᶠu = p.scratch.ᶠtemp_CT123
    ᶠu .= compute_ᶠu(Y, p)
    thermo_params = CAP.thermodynamics_params(p.params)

    # The full strain rate `S` is the sum of the strain rates of the vertical
    # and horizontal velocity gradients. Slab loops cannot apply vertical
    # operators, so one column loop stores, for the slab loops below, the
    # vertical velocity differences at centers and faces (3 values per point,
    # rather than the 9 of their strain rates) and the face values of `ρ K_u`.
    ᶜΔu = p.scratch.ᶜtemp_UVW
    ᶠΔu = p.scratch.ᶠtemp_UVW
    ᶠρK_u_h = p.scratch.ᶠtemp_scalar
    ∇ᵥuvw_boundary = Geometry.outer(Geometry.WVector(0), UVW(0, 0, 0))
    ᶠgradᵥ_uvw = Operators.GradientC2F(
        bottom = Operators.SetGradient(∇ᵥuvw_boundary),
        top = Operators.SetGradient(∇ᵥuvw_boundary),
    )
    DataLayouts.foreach_column(
        ᶜΔu, ᶠΔu, ᶠρK_u_h, Y.c.ρ, ᶜK_u_h, ᶜu, ᶠu,
    ) do ᶜΔu, ᶠΔu, ᶠρK_u_h, ᶜρ, ᶜK_u_h, ᶜu, ᶠu
        @. ᶜΔu = vertical_difference(ᶜgradᵥ(UVW(ᶠu)))
        @. ᶠΔu = vertical_difference(ᶠgradᵥ_uvw(UVW(ᶜu)))
        @. ᶠρK_u_h = ᶠinterp(ᶜρ) * ᶠinterp(ᶜK_u_h)
    end

    # Turbulent TKE transport, and the shear production of the horizontal SGS
    # stress `τ = -2 K_u S`: the resolved kinetic energy it removes,
    # `-τ : ∇ₕu = 2 K_u S : Sₕ`, with `Sₕ` the strain rate of the horizontal
    # gradients alone. Its cross terms `K_u ∂ₓw ∂_z u` are sign-indefinite; the
    # total production, including `K_u,v |∂_z uₕ|²` from the TKE tendency, is
    # non-negative where `K_u,v ≥ K_u,h / 4`, which holds up to interpolation
    # because the vertical mixing length is capped at `max(Δx_h, Δz)` and the
    # horizontal one at `Δx_h`.
    # The strain-rate invariant of the nodal spectral-element gradient is too
    # large at element-boundary nodes and too small inside (the rectified
    # end-of-interval error of polynomial differentiation), so it is replaced
    # within each element by its lumped GLL{2} restriction (`lumpedₕ`), which
    # conserves the element's integral of the invariant.
    # Momentum: horizontal weak divergence of the SGS stress with the full
    # strain rate. The vertical stress divergence is handled by the vertical
    # diffusion pathway.
    # The center slab loop requests the shared memory of the `:medium` level,
    # which its lumped restrictions need, so that it is not first compiled
    # without it.
    turbconv_params = CAP.turbconv_params(p.params)
    apply_sgs_updraft = p.atmos.edmfx_model.horizontal_diffusion
    f_j = CAP.edmfx_updraft_kh_diffusion_factor(turbconv_params)
    χ_pairs = edmfx_diffused_scalars(Y)
    ρχ_names = self_diffused_tracer_names(Y, false)
    thermo_fields = if turbconv_model isa PrognosticEDMFX
        ᶜenv_fields = ᶜenv_thermo_fields(Y, p)
        (
            ᶜenv_fields.ᶜT⁰, ᶜenv_fields.ᶜq_liq⁰, ᶜenv_fields.ᶜq_ice⁰,
            p.precomputed.ᶜTʲs, p.precomputed.ᶜp,
        )
    else
        (p.precomputed.ᶜT, p.precomputed.ᶜq_liq, p.precomputed.ᶜq_ice)
    end
    draft_state = draft_thermo_state_function(p)
    DataLayouts.foreach_slab(
        Yₜ.c, Y.c, ᶜK_h_h, ᶜK_u_h, ᶜu, ᶜΔu, p.core.ᶜΦ, thermo_fields;
        shmem = Val(:medium),
    ) do Yₜc, Yc, ᶜK_h_h, ᶜK_u_h, ᶜu, ᶜΔu, ᶜΦ, thermo_fields
        if turbconv_model isa PrognosticEDMFX
            # The horizontal diffusive fluxes for energy, total water, and the
            # `edmfx_diffused_scalars`. The grid-mean tendencies accumulate the subdomain
            # fluxes in the order of separate broadcasts, and are stored after
            # all of them are computed.
            (ᶜT⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜTʲs, ᶜp_gm) = thermo_fields
            a_ε = horizontal_draft_area_floor(eltype(ᶜK_h_h))
            nonequil_val = Val(microphysics_model isa NonEquilibriumMicrophysics)
            draft_indices = StaticOneTo(n_mass_flux_subdomains(turbconv_model))
            ᶜΦ = register_copy(ᶜΦ)
            ᶜρe_totₜ = register_copy(Yₜc.ρe_tot)
            ᶜρq_totₜ =
                !(microphysics_model isa DryModel) ? register_copy(Yₜc.ρq_tot) : nothing
            ᶜρₜ = !(microphysics_model isa DryModel) ? register_copy(Yₜc.ρ) : nothing
            ᶜρχₜs = unrolled_map(χ_pairs) do (_, ρχ_name)
                @inline
                register_copy(MatrixFields.get_field(Yₜc, ρχ_name))
            end
            ᶜYₜ = (; ᶜρe_totₜ, ᶜρq_totₜ, ᶜρₜ)

            # Environment: every scalar down its environmental gradient, or its
            # grid-mean gradient if the updrafts do not carry it
            ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
            ᶜw⁰ = @. ᶜρa⁰ * ᶜK_h_h
            ᶜq_water⁰ =
                !(microphysics_model isa DryModel) ?
                env_diffusing_water(
                    Yc,
                    ᶜρa⁰,
                    ᶜq_liq⁰,
                    ᶜq_ice⁰,
                    turbconv_model,
                    nonequil_val,
                ) :
                nothing
            add_subdomain_diffusionₕ!(ᶜYₜ, ᶜw⁰, ᶜT⁰, ᶜq_water⁰, thermo_params, ᶜΦ)
            unrolled_foreach(χ_pairs, ᶜρχₜs) do (χ_name, ρχ_name), ᶜρχₜ
                @inline
                if MatrixFields.has_field(Yc.sgsʲs.:(1), χ_name)
                    ᶜχ⁰ = Base.materialize(
                        ᶜspecific_env_value(χ_name, Yc, ᶜρa⁰, turbconv_model),
                    )
                    @. ᶜρχₜ += wdivₕ(ᶜw⁰ * gradₕ(ᶜχ⁰))
                else
                    ᶜρχ = MatrixFields.get_field(Yc, ρχ_name)
                    ᶜχ = @. specific(ᶜρχ, Yc.ρ)
                    @. ᶜρχₜ += wdivₕ(Yc.ρ * ᶜK_h_h * gradₕ(ᶜχ))
                end
            end

            # Updrafts: every scalar down its own gradient, with the flux divergence
            # added to the grid mean
            apply_sgs_updraft isa Val{true} && for j in draft_indices
                ᶜsgsʲ = Yc.sgsʲs.:($j)
                ᶜsgsʲₜ = Yₜc.sgsʲs.:($j)
                ᶜwʲ =
                    ᶜupdraft_horizontal_diffusion_weight!(
                        nothing,
                        Yc.ρ,
                        ᶜsgsʲ.ρa,
                        ᶜK_h_h,
                        f_j,
                    )
                ᶜinv_ρaʲ = @. 1 / max(ᶜsgsʲ.ρa, a_ε * Yc.ρ)
                ᶜTʲ = register_copy(ᶜTʲs.:($j))
                ᶜstateʲ = @. lazy(draft_state(ᶜsgsʲ, ᶜΦ, ᶜp_gm))
                ᶜq_waterʲ =
                    !(microphysics_model isa DryModel) ?
                    updraft_diffusing_water(
                        ᶜsgsʲ,
                        (@. lazy(thermo_q_liq(ᶜstateʲ))),
                        (@. lazy(thermo_q_ice(ᶜstateʲ))),
                        nonequil_val,
                    ) :
                    nothing
                ᶜρq_totₜʲ =
                    add_subdomain_diffusionₕ!(ᶜYₜ, ᶜwʲ, ᶜTʲ, ᶜq_waterʲ, thermo_params, ᶜΦ)
                ᶜmse_effʲ =
                    updraft_diffusing_mse!(nothing, ᶜsgsʲ, ᶜTʲ, thermo_params, nonequil_val)
                @. ᶜsgsʲₜ.mse += ᶜinv_ρaʲ * wdivₕ(ᶜwʲ * gradₕ(ᶜmse_effʲ))
                isnothing(ᶜρq_totₜʲ) || @. ᶜsgsʲₜ.q_tot += ᶜinv_ρaʲ * ᶜρq_totₜʲ
                unrolled_foreach(χ_pairs, ᶜρχₜs) do (χ_name, _), ᶜρχₜ
                    @inline
                    MatrixFields.has_field(ᶜsgsʲ, χ_name) || return nothing
                    ᶜχʲ = register_copy(MatrixFields.get_field(ᶜsgsʲ, χ_name))
                    ᶜχʲₜ = MatrixFields.get_field(ᶜsgsʲₜ, χ_name)
                    ᶜρχₜʲ = diffusion_divₕ(ᶜwʲ, ᶜχʲ)
                    @. ᶜρχₜ += ᶜρχₜʲ
                    @. ᶜχʲₜ += ᶜinv_ρaʲ * ᶜρχₜʲ
                end
            end

            @. Yₜc.ρe_tot = ᶜρe_totₜ
            if !(microphysics_model isa DryModel)
                @. Yₜc.ρq_tot = ᶜρq_totₜ
                @. Yₜc.ρ = ᶜρₜ
            end
            unrolled_foreach(χ_pairs, ᶜρχₜs) do (_, ρχ_name), ᶜρχₜ
                @inline
                ᶜρχₜ_field = MatrixFields.get_field(Yₜc, ρχ_name)
                @. ᶜρχₜ_field = ᶜρχₜ
            end
        else
            (ᶜT, ᶜq_liq, ᶜq_ice) = thermo_fields
            ᶜq_water =
                diffusing_water_phases(Yc, ᶜq_liq, ᶜq_ice, microphysics_model, Val(false))
            ᶜρK_h_h = @. Yc.ρ * ᶜK_h_h
            add_scalar_diffusionₕ!(
                Yₜc, Yc, ᶜρK_h_h, ᶜT, ᶜΦ, ᶜq_water, thermo_params, ρχ_names,
            )
        end
        ᶜS_v = vertical_strain_rate(ᶜΔu)
        ᶜS_h = compute_strain_rate_horizontal(ᶜu)
        if use_prognostic_tke(turbconv_model)
            ᶜtke = @. specific(Yc.ρtke, Yc.ρ)
            ᶜρtkeₜ = register_copy(Yₜc.ρtke)
            @. ᶜρtkeₜ += wdivₕ(Yc.ρ * ᶜK_u_h * gradₕ(ᶜtke))
            # The integrand `S : Sₕ` of the shear production, with `S = S_v + Sₕ`, in one
            # pointwise call that reads `ᶜS_h` once
            shear_integrand = (S_v, S_h) -> strain_rate_inner(S_v + S_h, S_h)
            @. ᶜρtkeₜ += 2 * Yc.ρ * ᶜK_u_h * lumpedₕ(shear_integrand(ᶜS_v, ᶜS_h))
        end
        ᶜuₕₜ = @. C12(wdivₕ(Yc.ρ * (-2 * ᶜK_u_h * (ᶜS_v + ᶜS_h))) / Yc.ρ)
        use_prognostic_tke(turbconv_model) && @. Yₜc.ρtke = ᶜρtkeₜ
        @. Yₜc.uₕ -= ᶜuₕₜ
    end
    # The face slab loop overwrites `ρ K_u` with the stress divergence, which a
    # column loop divides by the face density (slab loops cannot interpolate it).
    DataLayouts.foreach_slab(ᶠu, ᶠΔu, ᶠρK_u_h) do ᶠu, ᶠΔu, ᶠρK_u_h
        ᶠS_v = vertical_strain_rate(ᶠΔu)
        ᶠS_h = compute_strain_rate_horizontal(ᶠu)
        ᶠρu₃ₜ = @. first(parent(C3(wdivₕ(-2 * ᶠρK_u_h * (ᶠS_v + ᶠS_h)))))
        @. ᶠρK_u_h = ᶠρu₃ₜ
    end
    DataLayouts.foreach_column(Yₜ.f.u₃, ᶠρK_u_h, Y.c.ρ) do ᶠu₃ₜ, ᶠρu₃ₜ, ᶜρ
        ᶠwₜ = ᶠu₃ₜ.components.data.:1
        @. ᶠwₜ -= ᶠρu₃ₜ / ᶠinterp(ᶜρ)
    end
    return nothing
end

# The components `Δu` of a vertical velocity gradient `C3 ⊗ UVW` (the velocity
# differences between the levels around a point), and the lazy strain rate of
# the gradient with the components `Δu`.
@inline vertical_difference(∇ᵥu) = UVW(parent(∇ᵥu)...)
@inline function vertical_strain_rate(Δu)
    axis_uvw = (Geometry.UVWAxis(),)
    return @. lazy(
        symmetric_part(Geometry.project(axis_uvw, vertical_gradient(Δu))),
    )
end
@inline vertical_gradient(Δu) =
    Geometry.outer(Geometry.Covariant3Vector(one(eltype(Δu))), Δu)

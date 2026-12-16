using ClimaCore: Fields
using ClimaCore.Utilities: half
using ClimaCore.MatrixFields
using ClimaCore

"""
    implicit_temporary_quantities(Y, atmos)

Allocate the subset of scratch fields that the implicit tendency needs.

Called by `jacobian_cache` for the autodiff Jacobian algorithms, which convert
the result to a `ForwardDiff.Dual` element type; the plain-`FT` scratch in
`p.scratch` from `temporary_quantities` cannot be written to under automatic
differentiation. Like all scratch, the returned fields hold no persistent state
and may be overwritten by any function, so they must never be assumed unchanged
between calls.

# Returns

A `NamedTuple` containing the scratch fields written during implicit
precomputation, forcing, and column-physics evaluation (`ᶠtemp_CT3` for face
contravariant vertical velocities).
"""
function implicit_temporary_quantities(Y, atmos)
    face_space = axes(Y.f)
    FT = Spaces.undertype(face_space)
    return (;
        ᶠtemp_CT3 = Fields.Field(CT3{FT}, face_space), # ᶠuₕ³
    )
end

"""
    temporary_quantities(Y, atmos)

Allocate the scratch fields stored in `p.scratch`.

These hold values that are used within a single function or post-ARK step
(`step_post_ark_physics!`) but cannot be computed on the fly. No entry persists
across ODE stages or time steps, so any caller outside a single post-ARK step
may freely overwrite `p.scratch`. Using scratch (or lazy broadcasting) is how
tendencies and cache setters avoid allocating `Field`s in the hot path.

Fields are named by location and type: a `ᶜ`/`ᶠ` prefix for cell centers/faces,
then the element type (`scalar`, `C3`, `CT3`, `UVWxUVW`), with a trailing `s`
for a tuple of values per point. Entries whose names end in `_data` or `_level`
are `Fields.field_values` or single levels rather than full fields. The trailing
comment on each entry records a representative use.

# Returns

A `NamedTuple` of scratch fields keyed by name.
"""
function temporary_quantities(Y, atmos)
    center_space, face_space = axes(Y.c), axes(Y.f)

    FT = Spaces.undertype(center_space)
    uvw_vec = UVW(FT(0), FT(0), FT(0))
    has_cov = uses_covariances(atmos)
    return (;
        ᶠF̃ = Fields.Field(CT3{FT}, face_space),
        temp_sfc_uₕ_level = atmos.turbconv_model isa PrognosticEDMFX ?
                            Fields.level(
            Fields.Field(typeof(C3(FT(0)) ⊗ C12(FT(0), FT(0))), center_space),
            1,
        ) : (),
        temp_sfc_q_level = atmos.turbconv_model isa PrognosticEDMFX ?
                           Fields.level(Fields.Field(C3{FT}, face_space), half) : (),
        temp_sfc_h_level = atmos.turbconv_model isa PrognosticEDMFX ?
                           Fields.level(Fields.Field(C3{FT}, face_space), half) : (),
        # Substep-mean surface precipitation accumulators across column-physics
        # substeps (`accumulate_substep_mean_precip_fluxes!`).
        temp_precip_rain_level = Fields.level(Fields.Field(FT, center_space), 1),
        temp_precip_snow_level = Fields.level(Fields.Field(FT, center_space), 1),
        temp_precip_energy_level = Fields.level(Fields.Field(FT, center_space), 1),
        # Surface moisture and enthalpy fluxes of the start of a step, which
        # each column-physics substep caps anew.
        temp_sfc_q_demand_level = atmos.turbconv_model isa PrognosticEDMFX ?
                                  Fields.level(Fields.Field(C3{FT}, face_space), half) :
                                  (),
        temp_sfc_h_demand_level = atmos.turbconv_model isa PrognosticEDMFX ?
                                  Fields.level(Fields.Field(C3{FT}, face_space), half) :
                                  (),
        coupled_1m_compact =
        let ρ_data = Fields.field_values(Y.c.ρ)
            if (ClimaComms.device(Y.c) isa ClimaComms.CUDADevice) &&
               (center_space isa Spaces.ExtrudedFiniteDifferenceSpace) &&
               (atmos.microphysics_model isa NonEquilibriumMicrophysics1M) &&
               (Spaces.get_mask(center_space) isa DataLayouts.NoMask) &&
               (ρ_data isa DataLayouts.VIJHWithF) &&
               (DataLayouts.nelems(ρ_data) > 0)
                _build_coupled_1m_compact_workspace(ρ_data)
            else
                nothing
            end
        end,
        # `ᶠp` in orographic gravity wave drag
        ᶠtemp_scalar = Fields.Field(FT, face_space),
        # `ᶠw_u` in vertical diffusion and `JF1_rel` in EDMF
        ᶠtemp_scalar_2 = Fields.Field(FT, face_space),
        # `ᶠu` in readers that apply horizontal operators to it
        ᶠtemp_CT123 = Fields.Field(CT123{FT}, face_space),
        ᶜtemp_scalar = Fields.Field(FT, center_space), # ᶜ1
        ᶜtemp_scalar_2 = Fields.Field(FT, center_space), # ᶜtke_exch
        ᶜtemp_scalar_3 = Fields.Field(FT, center_space),
        ᶜtemp_scalar_4 = Fields.Field(FT, center_space),
        ᶜtemp_scalar_5 = Fields.Field(FT, center_space),
        ᶜtemp_scalar_6 = Fields.Field(FT, center_space),
        # `ᶜq_precip` of the environment in the cloud fraction
        ᶜtemp_scalar_7 = Fields.Field(FT, center_space),
        cosp_temporary_quantities(Y, atmos.cosp)...,
        ᶠtemp_field_level = Fields.level(Fields.Field(FT, face_space), half),
        temp_field_level = Fields.level(Fields.Field(FT, center_space), 1),
        temp_data = Fields.field_values(Fields.Field(FT, center_space)),
        # DSS buffer for the three horizontal-gradient invariants of the
        # geometric SGS variance (`set_covariance_cache_and_cloud_fraction!`),
        # which share one halo exchange; `nothing` on spaces that need no DSS.
        ᶜinvariants_dss_buffer = (has_cov && do_dss(center_space)) ?
                                 Spaces.create_dss_buffer(
            ntuple(_ -> Fields.Field(FT, center_space), 3)...,
        ) : nothing,
        # Output of the SIPG horizontal diffusion (`diffusionₕ`) on DG spaces; `nothing`
        # on CG spaces, where the weak divergence stays lazy.
        ᶜdg_diffusion = is_dg_horizontal(center_space) ?
                        Fields.Field(FT, center_space) : nothing,
        # Lifted vertical vorticity of the horizontal advection on DG spaces (`dg_ω³!`)
        ᶜdg_ω³ = is_dg_horizontal(center_space) ?
                 Fields.Field(CT3{FT}, center_space) : nothing,
        # Cartesian-rotated stress of the DG horizontal stress divergence
        # (`dg_horizontal_stress_divergence!`); `nothing` on CG spaces
        ᶜdg_tensor = is_dg_horizontal(center_space) ?
                     Fields.Field(typeof(uvw_vec * uvw_vec'), center_space) : nothing,
        ᶠdg_tensor = is_dg_horizontal(face_space) ?
                     Fields.Field(typeof(uvw_vec * uvw_vec'), face_space) : nothing,
        # DSS buffer for scalar center fields (`vertical_transport_step.jl`);
        # `nothing` when no DSS is needed.
        ᶜscalar_dss_buffer = do_dss(center_space) ?
                             Spaces.create_dss_buffer(Fields.Field(FT, center_space)) :
                             nothing,
        ᶠtemp_CT3 = Fields.Field(CT3{FT}, face_space), # ᶠuₕ³
        ᶠtemp_CT12 = Fields.Field(CT12{FT}, face_space), # ᶠω¹²ₕ
        ᶠtemp_CT12ʲs = Fields.Field(
            NTuple{n_mass_flux_subdomains(atmos.turbconv_model), CT12{FT}},
            face_space,
        ), # ᶠω¹²ₕʲs
        ᶜtemp_C123s = Fields.Field(
            NTuple{n_mass_flux_subdomains(atmos.turbconv_model), C123{FT}},
            center_space,
        ), # ᶜuʲs in the horizontal advection and hyperdiffusion
        ᶜtemp_UVW = Fields.Field(typeof(uvw_vec), center_space), # ᶜΔu, vertical velocity differences
        ᶠtemp_UVW = Fields.Field(typeof(uvw_vec), face_space), # ᶠΔu, vertical velocity differences
        ᶜtemp_UVWxUVW = Fields.Field(typeof(uvw_vec * uvw_vec'), center_space), # ᶜstrain_rate
        ᶠtemp_UVWxUVW = Fields.Field(typeof(uvw_vec * uvw_vec'), face_space), # ᶠτ_smag
    )
end

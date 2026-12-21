using ClimaCore: Fields
using ClimaCore.Utilities: half
using ClimaCore.MatrixFields
using ClimaCore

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
    ρ_data = Fields.field_values(Y.c.ρ)
    # The device workspaces of the coupled 1M sweeps (compaction, and the
    # level-synchronous sweep) are built for the same grids.
    has_coupled_1m_gpu_workspaces =
        (ClimaComms.device(Y.c) isa ClimaComms.CUDADevice) &&
        (center_space isa Spaces.ExtrudedFiniteDifferenceSpace) &&
        (atmos.microphysics_model isa NonEquilibriumMicrophysics1M) &&
        (Spaces.get_mask(center_space) isa DataLayouts.NoMask) &&
        (ρ_data isa DataLayouts.VIJHWithF) &&
        (DataLayouts.nelems(ρ_data) > 0)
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
        coupled_1m_compact = has_coupled_1m_gpu_workspaces ?
                             _build_coupled_1m_compact_workspace(ρ_data) : nothing,
        # Staging arrays of the level-synchronous 1M EDMFX sweep with SGS
        # quadrature, which also uses `coupled_1m_compact`. The sweep runs only
        # with fall speeds that vanish in empty cells.
        coupled_1m_worklist = has_coupled_1m_gpu_workspaces &&
                              (atmos.turbconv_model isa PrognosticEDMFX) &&
                              !not_quadrature(atmos.sgs_quadrature) &&
                              has_zero_empty_fall_speeds(atmos.water) ?
                              build_coupled_1m_worklist_workspace(ρ_data) : nothing,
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
        # Coefficients and active-set mask of the coupled updraft cloud sources
        ᶜedmf_cloud_conversion = couples_updraft_condensation(atmos) ?
                                 Fields.Field(
            UpdraftConversionCoefficients{FT},
            center_space,
        ) : (),
        ᶜedmf_autoconversion_inactive = couples_updraft_condensation(atmos) ?
                                        Fields.Field(Bool, center_space) : (),
    )
end

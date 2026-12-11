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
precomputation and tendency evaluation (`ᶠtemp_CT3` for `ᶠuₕ³` in
`set_impenetrable_velocities!`).
"""
function implicit_temporary_quantities(Y, atmos)
    face_space = axes(Y.f)
    FT = Spaces.undertype(face_space)
    return (;
        ᶠtemp_CT3 = Fields.Field(CT3{FT}, face_space), # ᶠuₕ³
    )
end

"""
    temporary_quantities(
        Y, atmos;
        n_tableau_stages = 8,
        is_rosenbrock = false,
        post_step_hook! = Returns(nothing),
    )

Allocate the scratch fields stored in `p.scratch`.

These hold values that are used within a single function but cannot be computed
on the fly. Most entries hold no persistent state and may be overwritten by any
function, so a caller must never assume them unchanged across a call. The
exceptions that persist across ARK/Rosenbrock stages or within a step are
`post_step`, `rosenbrock`, `ᶠstage_entry_χ_e` and `stage_entry_χ_e_mask`, `ᶠF̃`,
`coupled_1m_compact`,
the `temp_sfc_*` levels (surface momentum/moisture/enthalpy fluxes across
column-physics substeps), and `temp_field_level`/`temp_field_level_2`/
`temp_field_level_3` (substep-mean surface rain, snow, and precipitation energy
fluxes across `PrognosticEDMFX` column-physics substeps).
Using scratch (or lazy broadcasting) is how tendencies and cache setters avoid
allocating `Field`s in the hot path.

Fields are named by location and type: a `ᶜ`/`ᶠ` prefix for cell centers/faces,
then the element type (`scalar`, `C3`, `CT3`, `UVWxUVW`), with a trailing `s`
for a tuple of values per point. Entries whose names end in `_data` or `_level`
are `Fields.field_values` or single levels rather than full fields. The trailing
comment on each entry records a representative use.

# Keyword Arguments

  - `n_tableau_stages = 8`: Number of stages in the IMEX or Rosenbrock tableau.
  - `is_rosenbrock = false`: Whether to allocate stage tendency scratch
    (`rosenbrock = (; ᶜD_stages, ᶜwater_accum)`) for `RosenbrockAlgorithm`.
  - `post_step_hook! = Returns(nothing)`: Optional override callable with
    signature `hook!(Y, p, t, Δt, integrator_cache)`. Any callable other than
    `Returns(nothing)` replaces both vertical scalar transport and column
    physics in `step_post_ark_physics!`.

# Returns

A `NamedTuple` of scratch fields keyed by name.
"""
function temporary_quantities(
    Y,
    atmos;
    n_tableau_stages::Int = 8,
    is_rosenbrock::Bool = false,
    post_step_hook! = Returns(nothing),
)
    center_space, face_space = axes(Y.c), axes(Y.f)

    FT = Spaces.undertype(center_space)
    uvw_vec = UVW(FT(0), FT(0), FT(0))
    # One stage-entry energy buffer per tableau stage when the post-ARK
    # transport recovers the stage energy transport (`grid_mean_upwinding` other
    # than `:none`); one unused buffer otherwise.
    n_stage_bufs =
        atmos.numerics.grid_mean_upwinding isa Val{:none} ? 1 :
        max(1, n_tableau_stages)
    rosenbrock = if is_rosenbrock
        water_names = (
            (MatrixFields.has_field(Y.c, @name(ρq_tot)) ? (@name(ρq_tot),) : ())...,
            sedimenting_mass_names(Y)...,
        )
        (;
            ᶜD_stages = ntuple(
                _ -> Fields.Field(FT, center_space),
                Val(max(1, n_tableau_stages)),
            ),
            ᶜwater_accum = ntuple(
                _ -> Fields.Field(FT, center_space),
                Val(length(water_names)),
            ),
        )
    else
        nothing
    end
    return (;
        post_step = PostStepPhysicsContext(;
            hook! = post_step_hook!,
            state_type = typeof(Y),
        ),
        rosenbrock,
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
               (atmos.microphysics_model isa NonEquilibriumMicrophysics1M) &&
               !(atmos.turbconv_model isa PrognosticEDMFX) &&
               (Spaces.get_mask(center_space) isa DataLayouts.NoMask) &&
               (ρ_data isa DataLayouts.VIJHWithF) &&
               (DataLayouts.nelems(ρ_data) > 0)
                _build_coupled_1m_compact_workspace(ρ_data)
            else
                nothing
            end
        end,
        ᶠstage_entry_χ_e = ntuple(
            _ -> Fields.Field(FT, face_space),
            Val(n_stage_bufs),
        ),
        stage_entry_χ_e_mask = Base.RefValue(UInt16(0)),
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
        temp_field_level_2 = Fields.level(Fields.Field(FT, center_space), 1),
        temp_field_level_3 = Fields.level(Fields.Field(FT, center_space), 1),
        temp_data = Fields.field_values(Fields.Field(FT, center_space)),
        # DSS buffer for the three horizontal-gradient invariants of the
        # geometric SGS variance (`set_covariance_cache_and_cloud_fraction!`),
        # which share one halo exchange; `nothing` on spaces that need no DSS.
        ᶜinvariants_dss_buffer = (uses_covariances(atmos) && do_dss(center_space)) ?
                                 Spaces.create_dss_buffer(
            ntuple(_ -> Fields.Field(FT, center_space), 3)...,
        ) : nothing,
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

#####
##### Precomputed quantities
#####
import Thermodynamics as TD
import ClimaCore: DataLayouts, Spaces, Fields

"""
    smagorinsky_lilly_fields(Y, model)

Allocate the precomputed fields of the Smagorinsky-Lilly closure: the center and
face strain-rate tensors `ᶜS`/`ᶠS`, the horizontal and vertical strain-rate norms,
mixing lengths, eddy viscosities, and eddy diffusivities. Return an empty
`NamedTuple` when `model` is `nothing`. The fields live with the explicit
precomputed quantities, since the wave-core implicit stage does not read them.
"""
smagorinsky_lilly_fields(Y, ::Nothing) = (;)
function smagorinsky_lilly_fields(Y, ::SmagorinskyLilly)
    FT = eltype(Y)
    uvw_vec = UVW(FT(0), FT(0), FT(0))
    return (;
        ᶜS = similar(Y.c, typeof(uvw_vec * uvw_vec')),
        ᶠS = similar(Y.f, typeof(uvw_vec * uvw_vec')),
        ᶜS_norm_h = similar(Y.c, FT), ᶜS_norm_v = similar(Y.c, FT),
        ᶜL_h = similar(Y.c, FT), ᶜL_v = similar(Y.c, FT),
        ᶜνₜ_h = similar(Y.c, FT), ᶜνₜ_v = similar(Y.c, FT),
        ᶜD_h = similar(Y.c, FT), ᶜD_v = similar(Y.c, FT),
    )
end

"""
    implicit_precomputed_quantities(Y, atmos)

Allocate the grid-mean precomputed quantities updated on each iteration of the
implicit wave-core solver (`set_implicit_precomputed_quantities!`). This
includes the grid-mean velocity and thermodynamic fields read by
`implicit_tendency!`.

# Returns

A `NamedTuple` of fields containing, on the grid scale:

  - `ᶜu`: Velocity on cell centers, in the local covariant basis
    (`Covariant123Vector`).
  - `ᶠu³`: Third contravariant component of the velocity on cell faces [1/s].
  - `ᶜK`: Specific kinetic energy on cell centers [m²/s²].
  - `ᶜT`: Air temperature on cell centers [K].
  - `ᶜh_tot`: Total specific enthalpy on cell centers [J/kg].
  - `ᶜp`: Air pressure on cell centers [Pa].
  - `ᶜq_tot_nonneg`: Total water specific humidity, clipped to ≥ 0 [kg/kg].
  - `ᶜq_liq`: Liquid water specific humidity (cloud liquid + rain), clipped to
    ≥ 0 [kg/kg].
  - `ᶜq_ice`: Ice water specific humidity (cloud ice + snow), clipped to ≥ 0 [kg/kg].
  - `ᶜsa_result`: Saturation-adjustment result `(; T, q_liq, q_ice)`; only for
    `EquilibriumMicrophysics0M`.
"""
function implicit_precomputed_quantities(Y, atmos)
    (; microphysics_model) = atmos
    FT = eltype(Y)
    gs_quantities = (;
        ᶜu = similar(Y.c, C123{FT}),
        ᶠu³ = similar(Y.f, CT3{FT}),
        ᶜK = similar(Y.c, FT),
        ᶜT = similar(Y.c, FT),
        ᶜh_tot = similar(Y.c, FT),
        ᶜp = similar(Y.c, FT),
    )
    # Moisture-related quantities depend on microphysics model:
    # - EquilibriumMicrophysics0M: allocate fields + thermo_state cache for saturation adjustment
    # - Others: allocate fields only
    sa_result_type = @NamedTuple{T::FT, q_liq::FT, q_ice::FT}
    moist_gs_quantities =
        if microphysics_model isa EquilibriumMicrophysics0M
            (;
                ᶜq_tot_nonneg = similar(Y.c, FT),
                ᶜq_liq = similar(Y.c, FT),
                ᶜq_ice = similar(Y.c, FT),
                ᶜsa_result = similar(Y.c, sa_result_type),
            )
        else  # DryModel or NonEquilibriumMicrophysics
            (;
                ᶜq_tot_nonneg = similar(Y.c, FT),
                ᶜq_liq = similar(Y.c, FT),
                ᶜq_ice = similar(Y.c, FT),
            )
        end

    return (; gs_quantities..., moist_gs_quantities...)
end

"""
    precomputed_quantities(
        Y, atmos;
        n_tableau_stages = 0,
        is_rosenbrock = false,
        post_step_hook! = Returns(nothing),
    )

Allocate all precomputed quantities, i.e., the contents of `p.precomputed`.

This includes the quantities treated implicitly (updated before each tendency
evaluation; see `implicit_precomputed_quantities`), the quantities treated
explicitly (updated only before explicit tendency evaluations), and the
step-scoped post-ARK transport and Rosenbrock buffers that persist across ODE
stages. Which fields are allocated depends on the model configuration:
microphysics scheme, turbulence-convection model, SGS quadrature, COSP, and LES
closures.

# Keyword Arguments

  - `n_tableau_stages = 0`: Number of stages in the IMEX or Rosenbrock tableau.
  - `is_rosenbrock = false`: Whether to allocate stage tendency buffers
    (`rosenbrock = (; ᶜD_stages, ᶜwater_accum)`) for `RosenbrockAlgorithm`.
  - `post_step_hook! = Returns(nothing)`: Optional override callable with
    signature `hook!(Y, p, t, Δt, integrator_cache)`. Any callable other than
    `Returns(nothing)` replaces both vertical scalar transport and column
    physics in `step_post_ark_physics!`.

# Returns

A `NamedTuple` of fields keyed by quantity name.

TODO: Reduce the number of cached values by computing them on the fly.
"""
function precomputed_quantities(
    Y,
    atmos;
    n_tableau_stages::Int = 0,
    is_rosenbrock::Bool = false,
    post_step_hook! = Returns(nothing),
)
    FT = eltype(Y)
    @assert !(atmos.microphysics_model isa DryModel) ||
            !(atmos.turbconv_model isa PrognosticEDMFX)
    @assert isnothing(atmos.turbconv_model) ||
            isnothing(atmos.vertical_diffusion)
    SCT = SurfaceConditions.surface_conditions_type(atmos, FT)
    n = n_mass_flux_subdomains(atmos.turbconv_model)
    n_prog = n_prognostic_mass_flux_subdomains(atmos.turbconv_model)
    @assert !(atmos.turbconv_model isa PrognosticEDMFX) || n_prog == 1
    gs_quantities = (;
        # Moist buoyancy gradient N² at centers; same physical quantity as the
        # face-native `ᶠK`-pipeline `ᶠbuoygrad`, built from the centered
        # (cloud-fraction-blended) vertical gradient instead of the two-point
        # face gradient.
        ᶜbuoygrad = similar(Y.c, FT),
        # Pointwise chain-rule coefficients of the moist buoyancy gradient
        # and exact two-point face gradients of (θ_li, q_tot); filled once
        # per update by `set_buoyancy_gradient_inputs!` and shared by the
        # centered, one-sided, and face-native buoyancy-gradient stencils.
        ᶜbg_coeffs = similar(
            Y.c,
            @NamedTuple{Cθ_unsat::FT, ΔCθ::FT, Cq_unsat::FT, ΔCq::FT}
        ),
        ᶠ∂θli∂z = similar(Y.f, FT),
        ᶠ∂qt∂z = similar(Y.f, FT),
        # Face-native moist buoyancy gradient, face-native eddy diffusivity/
        # viscosity, and the master mixing length at centers. Every consumer is an
        # AbstractEDMF path, so they are allocated only for AbstractEDMF;
        # other closures use the center ᶜK_h/ᶜK_u instead.
        # Evaluating the stability closure at the faces, where the fluxes
        # live, keeps the collapse of K at an unresolved inversion from
        # leaking to the adjacent interior face.
        #
        # All three face fields are written by `set_face_diffusivities!` on
        # every explicit update, and ᶜl_mix by `set_covariance_cache!` or the
        # explicit stage, before any read, so `similar` is safe.
        (
            atmos.turbconv_model isa AbstractEDMF ?
            (;
                ᶠbuoygrad = similar(Y.f, FT),
                ᶠK_h = similar(Y.f, FT),
                ᶠK_u = similar(Y.f, FT),
                ᶜl_mix = similar(Y.c, FT),
                # Horizontal eddy viscosity/diffusivity of the TKE-based
                # closure, with the mixing length limited by the horizontal
                # node spacing; written by `set_horizontal_diffusivities!`.
                (
                    atmos.edmfx_model.sgs_diffusive_flux_horizontal isa
                    Val{true} ||
                    atmos.edmfx_model.horizontal_diffusion isa Val{true} ?
                    (;
                        ᶜK_u_h = similar(Y.c, FT),
                        ᶜK_h_h = similar(Y.c, FT),
                    ) : (;)
                )...,
            ) : (;)
        )...,
        ᶜstrain_rate_norm = similar(Y.c, FT),
        sfc_conditions = similar(Spaces.level(Y.f, half), SCT),
    )
    # Cloud fraction is used to calculate buoyancy gradient, so we initialize it to 0 here.
    ᶜcloud_fraction = similar(Y.c, FT)
    @. ᶜcloud_fraction = FT(0)

    cosp_quantities = cosp_precomputed_quantities(Y, atmos.cosp)

    # SGS covariances for hybrid cloud fraction and microphysics quadrature.
    # NonEquilibriumMicrophysics1M/2M always route through the quadrature API
    # internally (with GridMeanSGS), so they also need covariance fields
    # allocated. This allocation guard must match the write guard in
    # `set_covariance_cache!` and the ᶜl_mix-caching guard in
    # `set_explicit_precomputed_quantities!`, so all three share the one
    # `uses_covariances` predicate.
    uses_sgs_quadrature = uses_covariances(atmos)
    uses_microphysics_quadrature_moments =
        atmos.microphysics_model isa
        Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
    # `ᶜsgs_moments` caches `(sigma_S, λ_lagrange, λ_eq)` — the SGS standard
    # deviation and the actual and equilibrium Lagrange multipliers used by
    # the coupled microphysics sweeps, cloud-fraction, and SGS diffusion
    # closures. Allocated only for 1M/2M schemes, together with `ᶜprecip_frac`,
    # the overlap precipitation fraction (`set_precip_fraction!`).
    SGSMomentsNT = @NamedTuple{sigma_S::FT, λ_lagrange::FT, λ_eq::FT}
    covariance_quantities = if uses_sgs_quadrature
        base = (;
            # σ²_T and σ²_q of the subgrid displacement acting on the
            # resolved gradients (`set_covariance_cache!`).
            ᶜT′T′ = zeros(axes(Y.c)),
            ᶜq′q′ = zeros(axes(Y.c)),
            # T–q correlation the quadrature actually samples (filled by
            # `set_covariance_cache!`): `T′q′ / √(T′T′ q′q′)` for
            # `tq_correlation_model: diagnosed`, or the prescribed
            # `Tq_correlation_coefficient` for `tq_correlation_model: constant`.
            ᶜcorr_Tq = zeros(axes(Y.c)),
            # Local SGS variance fidelity (see `sgs_variance_fidelity`),
            # refreshed inside `set_covariance_cache!`.
            ᶜα = zeros(axes(Y.c)),
            # Horizontal-gradient invariants `|∇ₕq_tot|²`, `|∇ₕθ_li|²`, and
            # `∇ₕθ_li · ∇ₕq_tot` of the geometric SGS variance
            # (`set_covariance_cache_and_cloud_fraction!`), reused across
            # column-physics substeps so `step_column_physics!` stays column-local.
            ᶜhgrad_inv_q = zeros(axes(Y.c)),
            ᶜhgrad_inv_θ = zeros(axes(Y.c)),
            ᶜhgrad_inv_θq = zeros(axes(Y.c)),
            # Face gradient of the cloud-available water `q_tot − q_rai − q_sno`
            # (`set_available_water_gradient!`), only where the variances are
            # those of that water (`uses_available_water_variance`).
            (
                uses_available_water_variance(atmos) ?
                (; ᶠ∂qa∂z = zeros(axes(Y.f))) : (;)
            )...,
            # Linear and curvature coefficients `(lin, curv)` of the saturation
            # excess under the vertical displacement, `S = μ_S + lin x +
            # ½ curv (x² − 1) + h` with `x` standard normal
            # (`displacement_curvature_coefficients`, set in
            # `set_covariance_cache!`); only for the curvature-aware
            # equilibrium condensate (`sgs_variance_curvature`).
            (
                atmos.sgs_variance_curvature ?
                (;
                    ᶜdisp_S = fill!(
                        similar(Y.c, @NamedTuple{lin::FT, curv::FT}),
                        (; lin = zero(FT), curv = zero(FT)),
                    ),
                ) : (;)
            )...,
        )
        uses_microphysics_quadrature_moments ?
        (;
            base...,
            ᶜsgs_moments = similar(Y.c, SGSMomentsNT),
            ᶜprecip_frac = zeros(axes(Y.c)),
            # The cloud fraction of the PrognosticEDMFX environment before the
            # updraft weighting, for the clear-air buoyancy reference
            # (`updraft_reference_density_excess` in
            # `set_prognostic_edmf_draft_closures!`).
            (
                atmos.turbconv_model isa PrognosticEDMFX &&
                atmos.microphysics_model isa NonEquilibriumMicrophysics1M ?
                (; ᶜcloud_fraction⁰ = zeros(axes(Y.c))) : (;)
            )...,
        ) : base
    else
        (;)
    end
    surface_precip_fluxes = (;
        surface_rain_flux = zeros(axes(Fields.level(Y.f, half))),
        surface_snow_flux = zeros(axes(Fields.level(Y.f, half))),
        (
            !(atmos.microphysics_model isa DryModel) ?
            (;
                col_integrated_precip_energy_tendency =
                zeros(axes(Fields.level(Y.f, half))),
                col_unrepaired_water_deficit = zeros(
                    axes(Fields.level(Y.f, half)),
                ),
            ) : (;)
        )...,
        (
            atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
            atmos.turbconv_model isa PrognosticEDMFX ?
            (;
                surface_updraft_precip_flux =
                zeros(axes(Fields.level(Y.f, half))),
                surface_env_precip_flux =
                zeros(axes(Fields.level(Y.f, half))),
                surface_shaft_precip_flux =
                zeros(axes(Fields.level(Y.f, half))),
            ) : (;)
        )...,
    )
    if atmos.microphysics_model isa EquilibriumMicrophysics0M
        # Step means of the 0M precipitation mass and energy tendencies
        # [kg m⁻³ s⁻¹] and [W m⁻³], below-cloud evaporation of the precipitation
        # flux [kg m⁻³ s⁻¹], its column integrals, and the column-integrated
        # updraft precipitation [kg m⁻² s⁻¹], written by
        # `step_coupled_microphysics_sedimentation!`. The evaporation stays
        # zero when it is off.
        ᶜprecip_evap = similar(Y.c, @NamedTuple{ρ_evap_rai::FT, ρ_evap_sno::FT})
        fill!(parent(ᶜprecip_evap), 0)
        precipitation_quantities = (;
            ᶜρ_dq_tot_dt = zeros(axes(Y.c)),
            ᶜρ_de_tot_dt = zeros(axes(Y.c)),
            ᶜprecip_evap,
            col_integrated_precip_evap_rai = zeros(axes(Fields.level(Y.f, half))),
            col_integrated_precip_evap_sno = zeros(axes(Fields.level(Y.f, half))),
            col_integrated_updraft_precip = zeros(axes(Fields.level(Y.f, half))),
        )
    elseif atmos.microphysics_model isa NonEquilibriumMicrophysics1M
        precipitation_quantities = (;
            ᶜwₗ = similar(Y.c, FT),
            ᶜwᵢ = similar(Y.c, FT),
            ᶜwᵣ = similar(Y.c, FT),
            ᶜwₛ = similar(Y.c, FT),
        )
    elseif atmos.microphysics_model isa
           Union{NonEquilibriumMicrophysics2M, NonEquilibriumMicrophysics2MP3}
        precipitation_quantities = (;
            ᶜwₗ = similar(Y.c, FT),
            ᶜwᵢ = similar(Y.c, FT),
            ᶜwᵣ = similar(Y.c, FT),
            ᶜwₛ = similar(Y.c, FT),
            ᶜwₙₗ = similar(Y.c, FT),
            ᶜwₙᵣ = similar(Y.c, FT),
        )
        if atmos.microphysics_model isa NonEquilibriumMicrophysics2MP3
            precipitation_quantities = (;
                precipitation_quantities...,
                ᶜwnᵢ = similar(Y.c, FT),
            )
        end
    else
        precipitation_quantities = (;)
    end
    if atmos.microphysics_model isa NonEquilibriumMicrophysics1M
        # `ᶜρq_rai_sh` and `ᶜρq_sno_sh` hold the part of `Y.c.ρq_rai` and
        # `Y.c.ρq_sno` that is in the protected convective precipitation shafts
        # from one microphysics step to the next, and `ᶜP_sno_sh` the snow
        # flux of the shaft for the diagnostic `psnsh`. The shaft masses are
        # state outside `Y`: a restart starts them at zero, which returns the
        # shaft precipitation to the environment and conserves water and
        # energy, but the restarted run differs from the continued one.
        precipitation_sgs_quantities = (;
            ᶜwₗʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwᵢʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwᵣʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwₛʲs = similar(Y.c, NTuple{n, FT}),
            (
                atmos.turbconv_model isa PrognosticEDMFX ?
                (;
                    ᶜρq_rai_sh = zeros(axes(Y.c)),
                    ᶜρq_sno_sh = zeros(axes(Y.c)),
                    ᶜP_sno_sh = zeros(axes(Y.c)),
                ) : (;)
            )...,
        )
    else
        precipitation_sgs_quantities = (;)
    end

    # Environment and draft thermodynamic/velocity fields updated by
    # `set_implicit_precomputed_quantities_core!` (outside the inner wave-core
    # Newton solve), together with explicit EDMFX closures. Draft velocities
    # and humidities are evaluated from `Y` on demand.
    advective_sgs_quantities =
        atmos.turbconv_model isa PrognosticEDMFX ?
        (;
            ᶜu⁰ = similar(Y.c, C123{FT}),
            ᶜK⁰ = similar(Y.c, FT),
            ᶜT⁰ = similar(Y.c, FT),
            ᶜq_tot_nonneg⁰ = similar(Y.c, FT),
            ᶜq_liq⁰ = similar(Y.c, FT),
            ᶜq_ice⁰ = similar(Y.c, FT),
            ᶜTʲs = similar(Y.c, NTuple{n, FT}),
            ᶜρʲs = similar(Y.c, NTuple{n, FT}),
            ρtke_flux = similar(Fields.level(Y.f, half), C3{FT}),
            ᶜentr_vel_scaleʲs = similar(Y.c, NTuple{n, FT}),
            ᶜentr_nonvel_rateʲs = similar(Y.c, NTuple{n, FT}),
            ᶜturb_entrʲs = similar(Y.c, NTuple{n, FT}),
            ᶜρ_diffʲs = similar(Y.c, NTuple{n, FT}),
            # Excess of the updraft reference density over the grid mean
            # (`updraft_reference_density_excess` in
            # `set_prognostic_edmf_draft_closures!`).
            ᶜρ_ref_excess = similar(Y.c, FT),
            # Per-updraft surface conditions at level 1.
            sfc_mass_flux_sourceʲs = similar(Fields.level(Y.c, 1), NTuple{n, FT}),
            sfc_mse_buoyantʲs = similar(Fields.level(Y.c, 1), NTuple{n, FT}),
            sfc_q_tot_buoyantʲs = similar(Fields.level(Y.c, 1), NTuple{n, FT}),
            precipitation_sgs_quantities...,
        ) : (;)

    edonly_quantities =
        atmos.turbconv_model isa EDOnlyEDMFX ?
        (; ρtke_flux = similar(Fields.level(Y.f, half), C3{FT}),) : (;)

    smagorinsky_lilly_quantities =
        smagorinsky_lilly_fields(Y, atmos.smagorinsky_lilly)
    rosenbrock = if is_rosenbrock
        water_names = wave_core_water_names(Y)
        (;
            ᶜD_stages = ntuple(
                _ -> zeros(axes(Y.c)),
                Val(max(1, n_tableau_stages)),
            ),
            ᶜwater_accum = ntuple(
                _ -> zeros(axes(Y.c)),
                Val(length(water_names)),
            ),
        )
    else
        nothing
    end
    post_step_quantities = (;
        post_step = PostStepPhysicsContext(;
            hook! = post_step_hook!,
            state_type = typeof(Y),
        ),
        rosenbrock,
        ᶠstage_face_quantity = ntuple(_ -> zeros(axes(Y.f)), Val(n_tableau_stages)),
        stage_face_quantity_mask = Base.RefValue(UInt16(0)),
    )
    return (;
        implicit_precomputed_quantities(Y, atmos)...,
        gs_quantities...,
        advective_sgs_quantities...,
        edonly_quantities...,
        precipitation_quantities...,
        surface_precip_fluxes...,
        ᶜcloud_fraction,
        cosp_quantities...,
        covariance_quantities...,
        smagorinsky_lilly_quantities...,
        post_step_quantities...,
    )
end

"""
    compute_ᶠuₕ³(ᶜuₕ, ᶜρ[, ᶜJ])

Return a lazy broadcast of the third contravariant component of the horizontal
velocity `ᶜuₕ`, interpolated from centers to faces with the mass-weighted
interpolation `ᶠwinterp(ρ J, ·)` [1/s]. The 3-argument method takes a
pre-extracted Jacobian field `ᶜJ` for use inside fused `foreach_column` loops.

This component is nonzero wherever the coordinate surfaces are sloped, and so
enters the impenetrability conditions applied by
`set_impenetrable_column_velocities!`.
"""
@inline compute_ᶠuₕ³(ᶜuₕ, ᶜρ, ᶜJ) = @. lazy(ᶠwinterp(ᶜρ * ᶜJ, CT3(ᶜuₕ)))
compute_ᶠuₕ³(ᶜuₕ, ᶜρ) = compute_ᶠuₕ³(ᶜuₕ, ᶜρ, Fields.local_geometry_field(ᶜρ).J)

"""
    compute_ᶠu³(ᶜuₕ, ᶜρ, ᶠu₃)

Return a lazy broadcast of the third contravariant component of the velocity at
faces, `ᶠuₕ³ + CT3(ᶠu₃)` [1/s], where `ᶠuₕ³ = compute_ᶠuₕ³(ᶜuₕ, ᶜρ)` comes from the
grid-mean horizontal velocity and density and `ᶠu₃` is the covariant vertical
velocity of the grid mean (`Y.f.u₃`) or of an EDMFX draft. The arguments are
whole fields or columns of a fused loop.
"""
@inline compute_ᶠu³(ᶜuₕ, ᶜρ, ᶠu₃) = @. lazy($(compute_ᶠuₕ³(ᶜuₕ, ᶜρ)) + CT3(ᶠu₃))

"""
    compute_ᶠu(Y, p)

Return a lazy broadcast of the velocity at faces in the local contravariant basis
(`CT123`), the mass-weighted interpolation of the horizontal part of the
precomputed `ᶜu` plus the precomputed contravariant vertical velocity `ᶠu³`.
"""
function compute_ᶠu(Y, p)
    ᶜJ = Fields.local_geometry_field(Y.c).J
    (; ᶜu, ᶠu³) = p.precomputed
    return @. lazy(CT123(ᶠwinterp(Y.c.ρ * ᶜJ, CT12(ᶜu))) + CT123(ᶠu³))
end

@inline _impenetrable_u3(uₕ³, g³³) = C3(-uₕ³.u³ / g³³)

"""
    set_impenetrable_column_velocities!(
        Yf, Yc, ᶜJ, ᶠg³³, prescribed_flow, turbconv_model,
    )

Inside a fused `DataLayouts.foreach_column` kernel, compute the contravariant
vertical velocity of the horizontal wind `ᶠuₕ³` and, unless
`prescribed_flow isa PrescribedFlow`, apply the impenetrable surface and
model-top boundary conditions (`u₃ = -uₕ³ / g³³`, making `ᶠu³ = 0` even over
sloped terrain) in-place to `Yf.u₃` and to each draft `Yf.sgsʲs.:(j).u₃` under
`PrognosticEDMFX`. Returns `(ᶠu₃, ᶠuₕ³)`.
"""
@inline function set_impenetrable_column_velocities!(
    Yf,
    Yc,
    ᶜJ,
    ᶠg³³,
    prescribed_flow,
    turbconv_model,
)
    ᶠuₕ³ = Base.materialize(compute_ᶠuₕ³(Yc.uₕ, Yc.ρ, ᶜJ))
    if !(prescribed_flow isa PrescribedFlow)
        top_idx = Operators.right_face_boundary_idx(axes(Yf.u₃))
        sfc_uₕ³ = Fields.level(ᶠuₕ³, half)
        sfc_g³³ = Fields.level(ᶠg³³, half)
        top_uₕ³ = Fields.level(ᶠuₕ³, top_idx)
        top_g³³ = Fields.level(ᶠg³³, top_idx)
        set_bc = Operators.SetBoundaryOperator(;
            bottom = Operators.SetValue(@. lazy(_impenetrable_u3(sfc_uₕ³, sfc_g³³))),
            top = Operators.SetValue(@. lazy(_impenetrable_u3(top_uₕ³, top_g³³))),
        )
        ᶠu₃ = @. set_bc(Yf.u₃)
        @. Yf.u₃ = ᶠu₃
        unrolled_foreach(
            StaticOneTo(n_prognostic_mass_flux_subdomains(turbconv_model)),
        ) do j
            @inline
            ᶠu₃ʲ = Yf.sgsʲs.:($j).u₃
            @. ᶠu₃ʲ = set_bc(ᶠu₃ʲ)
        end
        return (ᶠu₃, ᶠuₕ³)
    end
    return (register_copy(Yf.u₃), ᶠuₕ³)
end

"""
    set_velocity_quantities!(ᶜu, ᶠu³, ᶜK, ᶠu₃, ᶜuₕ, ᶠuₕ³)

Set the velocity `ᶜu` at centers, the contravariant vertical velocity `ᶠu³` at
faces, and the specific kinetic energy `ᶜK` at centers, from the vertical
velocity `ᶠu₃`, the horizontal velocity `ᶜuₕ`, and its contravariant vertical
component at faces `ᶠuₕ³`. Mutates its first three arguments and returns
`nothing`.
"""
@inline function set_velocity_quantities!(ᶜu, ᶠu³, ᶜK, ᶠu₃, ᶜuₕ, ᶠuₕ³)
    set_center_velocity_quantities!(ᶜu, ᶜK, ᶠu₃, ᶜuₕ)
    @. ᶠu³ = ᶠuₕ³ + CT3(ᶠu₃)
    return nothing
end

"""
    set_center_velocity_quantities!(ᶜu, ᶜK, ᶠu₃, ᶜuₕ)

Set the velocity `ᶜu` and the specific kinetic energy `ᶜK` at centers from the
vertical velocity `ᶠu₃` and the horizontal velocity `ᶜuₕ`. Mutates its first two
arguments and returns `nothing`.
"""
@inline function set_center_velocity_quantities!(ᶜu, ᶜK, ᶠu₃, ᶜuₕ)
    @. ᶜu = C123(ᶜuₕ) + ᶜinterp(C123(ᶠu₃))
    ᶜK .= compute_kinetic(ᶜuₕ, ᶠu₃)
    return nothing
end

"""
    set_grid_mean_column!(
        ᶜu, ᶠu³, ᶜK, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜh_tot, ᶜp,
        Yc, ᶠu₃, ᶠuₕ³, ᶜΦ, microphysics_model, thermo_params, T_min_sgs,
    )

Column body of the grid-mean velocities and kinetic energy and, with
non-equilibrium microphysics, of the thermodynamic state from the prognostic water
species, the total specific enthalpy, and the pressure.
"""
@inline function set_grid_mean_column!(
    ᶜu, ᶠu³, ᶜK, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜh_tot, ᶜp,
    Yc, ᶠu₃, ᶠuₕ³, ᶜΦ, microphysics_model, thermo_params, T_min_sgs,
)
    set_velocity_quantities!(ᶜu, ᶠu³, ᶜK, ᶠu₃, Yc.uₕ, ᶠuₕ³)
    microphysics_model isa NonEquilibriumMicrophysics || return nothing
    ᶜρ = register_copy(Yc.ρ)
    ᶜq_liq_reg = @. max(0, specific(Yc.ρq_lcl, ᶜρ)) + max(0, specific(Yc.ρq_rai, ᶜρ))
    ᶜq_ice_reg = @. max(0, specific(Yc.ρq_icl, ᶜρ)) + max(0, specific(Yc.ρq_sno, ᶜρ))
    ᶜq_tot_reg = @. max(ᶜq_liq_reg + ᶜq_ice_reg, specific(Yc.ρq_tot, ᶜρ))
    ᶜT_reg = @. max(
        T_min_sgs,
        TD.air_temperature(
            thermo_params,
            specific(Yc.ρe_tot, ᶜρ) - ᶜK - ᶜΦ,
            ᶜq_tot_reg,
            ᶜq_liq_reg,
            ᶜq_ice_reg,
        ),
    )
    @. ᶜq_liq = ᶜq_liq_reg
    @. ᶜq_ice = ᶜq_ice_reg
    @. ᶜq_tot_nonneg = ᶜq_tot_reg
    @. ᶜT = ᶜT_reg
    set_enthalpy_and_pressure!(
        ᶜh_tot, ᶜp, (; ρ = ᶜρ, Yc.ρe_tot), ᶜT_reg, ᶜq_tot_reg, ᶜq_liq_reg,
        ᶜq_ice_reg, thermo_params,
    )
    return nothing
end

"""
    set_enthalpy_and_pressure!(ᶜh_tot, ᶜp, Yc, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, thermo_params)

Set the total specific enthalpy `ᶜh_tot` and the pressure `ᶜp` from the state
`Yc` (`ρ`, `ρe_tot`), the temperature, and the water species. Also runs inside
the fused column loop of `set_implicit_precomputed_quantities!`, so it is
inlined.
"""
@inline function set_enthalpy_and_pressure!(
    ᶜh_tot,
    ᶜp,
    Yc,
    ᶜT,
    ᶜq_tot_nonneg,
    ᶜq_liq,
    ᶜq_ice,
    thermo_params,
)
    ᶜe_tot = @. lazy(specific(Yc.ρe_tot, Yc.ρ))
    @. ᶜh_tot =
        TD.total_enthalpy(
            thermo_params,
            ᶜe_tot,
            ᶜT,
            ᶜq_tot_nonneg,
            ᶜq_liq,
            ᶜq_ice,
        )
    @. ᶜp = TD.air_pressure(
        thermo_params,
        ᶜT,
        Yc.ρ,
        ᶜq_tot_nonneg,
        ᶜq_liq,
        ᶜq_ice,
    )
    return nothing
end

"""
    ᶠsgs_u₃(w_function, Yc, Yf, turbconv_model)

Return a lazy broadcast of an SGS vertical velocity at faces, which applies
`w_function` to the face-interpolated subdomain area-weighted densities, the subdomain
vertical velocities, the face-interpolated grid-mean density, and the grid-mean vertical
velocity. `Yc` and `Yf` are `Y.c` and `Y.f`, or their column slices in a fused loop.

Passing `u₃⁰` as `w_function` gives the environment vertical velocity from the grid
mean and the drafts.
"""
@inline function ᶠsgs_u₃(w_function, Yc, Yf, turbconv_model)
    ρaʲs(sgsʲs) = map(sgsʲ -> sgsʲ.ρa, sgsʲs)
    u₃ʲs(sgsʲs) = map(sgsʲ -> sgsʲ.u₃, sgsʲs)
    return @. lazy(
        w_function(
            ᶠinterp(ρaʲs(Yc.sgsʲs)),
            u₃ʲs(Yf.sgsʲs),
            ᶠinterp(Yc.ρ),
            Yf.u₃,
            turbconv_model,
        ),
    )
end

"""
    saturation_adjustment_tuple(thermo_params, ::TD.ρe, ρ, e_int, q_tot)

Return `(; T, q_liq, q_ice)` from a density-internal-energy saturation
adjustment.

Bundling the three outputs into one `NamedTuple` keeps `EquilibriumMicrophysics0M`
to a single `TD.saturation_adjustment` call per grid point. The `TD.ph`
counterpart used for the EDMFX subdomains lives in
`prognostic_edmf_precomputed_quantities.jl`.

# Arguments

  - `ρ`: Air density [kg/m³].
  - `e_int`: Specific internal energy [J/kg].
  - `q_tot`: Total water specific humidity [kg/kg].
"""
function saturation_adjustment_tuple(thermo_params, ::TD.ρe, ρ, e_int, q_tot)
    sa_result = TD.saturation_adjustment(thermo_params, TD.ρe(), ρ, e_int, q_tot)
    return (; T = sa_result.T, q_liq = sa_result.q_liq, q_ice = sa_result.q_ice)
end

"""
    eddy_diffusivity_coefficient_H(D₀, H, z_sfc, z)

Return the eddy diffusivity `D₀ exp(-(z - z_sfc) / H)` [m²/s], decaying
exponentially with height above the surface. Called from
`ᶜcompute_eddy_diffusivity_coefficient`.
"""
function eddy_diffusivity_coefficient_H(D₀, H, z_sfc, z)
    return D₀ * exp(-(z - z_sfc) / H)
end

"""
    eddy_diffusivity_coefficient(C_E, norm_v_a, z_a, p)

Return the eddy diffusivity `K_E = C_E |v_a| z_a` [m²/s] inside the planetary
boundary layer, tapered by a Gaussian in pressure above it.

The boundary layer top is fixed at 850 hPa and the taper scale is 100 hPa.
Called from `ᶜcompute_eddy_diffusivity_coefficient`.

# Arguments

  - `C_E`: Bulk transfer coefficient for the vertical diffusion scheme [-].
  - `norm_v_a`: Wind speed at the lowest model level [m/s].
  - `z_a`: Height scale of the lowest model level [m].
  - `p`: Air pressure [Pa].
"""
function eddy_diffusivity_coefficient(C_E, norm_v_a, z_a, p)
    p_pbl = 85000
    p_strato = 10000
    K_E = C_E * norm_v_a * z_a
    return p > p_pbl ? K_E : K_E * exp(-((p_pbl - p) / p_strato)^2)
end

"""
    set_implicit_precomputed_quantities!(Y, p, t)

Update only the grid-mean wave-core precomputed quantities (`ᶜu`, `ᶠu³`, `ᶜK`,
`ᶜT`, `ᶜq_tot_nonneg`, `ᶜq_liq`, `ᶜq_ice`, `ᶜh_tot`, `ᶜp`) from state `Y` at
time `t` and enforce impenetrable top and bottom velocity boundary conditions
(`set_impenetrable_column_velocities!`) in one fused column loop, skipping EDMF
draft and environment thermodynamics. Called during Newton inner stages
(`cache_imp!`), wave-core Jacobian evaluation, and the non-fused path of
`set_implicit_precomputed_quantities_core!`. Returns `nothing`.
"""
NVTX.@annotate function set_implicit_precomputed_quantities!(Y, p, t)
    (; microphysics_model, prescribed_flow, turbconv_model) = p.atmos
    (; ᶜΦ) = p.core
    (; ᶜu, ᶠu³, ᶜK, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜh_tot, ᶜp) =
        p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    T_min_sgs = CAP.T_min_sgs(p.params)
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠg³³ = g³³_field(axes(Y.f))
    grid_mean = (ᶜu, ᶠu³, ᶜK, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜh_tot, ᶜp)

    # Impenetrable boundary velocities, grid-mean velocities, and kinetic energy
    # in one fused column loop. With nonequilibrium microphysics, the same loop
    # then sets the thermodynamic state from the prognostic water species, the
    # total specific enthalpy, and the pressure.
    DataLayouts.foreach_column(
        grid_mean, Y.c, Y.f, ᶜJ, ᶠg³³, ᶜΦ,
    ) do grid_mean, Yc, Yf, ᶜJ, ᶠg³³, ᶜΦ
        ᶠu₃, ᶠuₕ³ = set_impenetrable_column_velocities!(
            Yf, Yc, ᶜJ, ᶠg³³, prescribed_flow, turbconv_model,
        )
        set_grid_mean_column!(
            grid_mean..., Yc, ᶠu₃, ᶠuₕ³, ᶜΦ, microphysics_model, thermo_params,
            T_min_sgs,
        )
    end
    if !(microphysics_model isa NonEquilibriumMicrophysics)
        ᶜe_int = @. lazy(specific(Y.c.ρe_tot, Y.c.ρ) - ᶜK - ᶜΦ)
        if microphysics_model isa EquilibriumMicrophysics0M
            # Compute thermodynamic state variables using combined getter function.
            # This avoids redundant saturation_adjustment calls for EquilibriumMicrophysics0M.
            @. ᶜq_tot_nonneg = max(0, specific(Y.c.ρq_tot, Y.c.ρ))
            (; ᶜsa_result) = p.precomputed
            @. ᶜsa_result =
                saturation_adjustment_tuple(
                    thermo_params,
                    TD.ρe(),
                    Y.c.ρ,
                    ᶜe_int,
                    ᶜq_tot_nonneg,
                )
            @. ᶜT = ᶜsa_result.T
            @. ᶜq_liq = ᶜsa_result.q_liq
            @. ᶜq_ice = ᶜsa_result.q_ice

            # Two-pass SGS: recompute condensate using SGS quadrature over (T, q_tot)
            sgs_quad = p.atmos.sgs_quadrature
            if !isnothing(sgs_quad)
                (; ᶜT′T′, ᶜq′q′, ᶜcorr_Tq) = p.precomputed
                # Displacement coefficients of the curvature-aware condensate,
                # zero where it is not configured.
                has_curvature = hasproperty(p.precomputed, :ᶜdisp_S)
                ᶜlin, ᶜcurv = if has_curvature
                    (p.precomputed.ᶜdisp_S.lin, p.precomputed.ᶜdisp_S.curv)
                else
                    (zero(eltype(ᶜT)), zero(eltype(ᶜT)))
                end
                c_trunc =
                    equilibrium_condensate_truncation(p.params, Val(has_curvature))
                @. ᶜsa_result = compute_sgs_saturation_adjustment(
                    thermo_params,
                    $(sgs_quad),
                    Y.c.ρ,
                    ᶜT,
                    ᶜq_tot_nonneg,
                    ᶜT′T′,
                    ᶜq′q′,
                    ᶜcorr_Tq,
                    ᶜlin,
                    ᶜcurv,
                    c_trunc,
                )
                @. ᶜq_liq = ᶜsa_result.q_liq
                @. ᶜq_ice = ᶜsa_result.q_ice
            end
        else  # DryModel: q values are set to zero
            @. ᶜq_tot_nonneg = zero(eltype(ᶜT))
            @. ᶜq_liq = zero(eltype(ᶜT))
            @. ᶜq_ice = zero(eltype(ᶜT))
            @. ᶜT = max(
                T_min_sgs,
                TD.air_temperature(
                    thermo_params,
                    ᶜe_int,
                    ᶜq_tot_nonneg,
                    ᶜq_liq,
                    ᶜq_ice,
                ),
            )
        end
        set_enthalpy_and_pressure!(
            ᶜh_tot, ᶜp, Y.c, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, thermo_params,
        )
    end

    return nothing
end

"""
    set_implicit_precomputed_quantities_core!(Y, p, t)

Update the grid-mean implicit precomputed quantities and, for
`PrognosticEDMFX`, the draft temperatures and densities and the environment
fields from state `Y` at time `t`. With `PrognosticEDMFX` and 1M/2M
microphysics, the impenetrable boundary velocities, grid mean, drafts, and
environment share one column loop
(`set_prognostic_edmf_nonequilibrium_quantities!`).

Applies the surface and model-top impenetrable velocity conditions on `ᶠu³` (and
each draft `u₃` under `PrognosticEDMFX`). Called from post-step column physics
and full cache refreshes (`set_precomputed_quantities!`,
`set_end_of_step_precomputed_quantities!`).
"""
NVTX.@annotate function set_implicit_precomputed_quantities_core!(Y, p, t)
    (; turbconv_model, microphysics_model) = p.atmos
    if turbconv_model isa PrognosticEDMFX &&
       microphysics_model isa
       Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
        set_prognostic_edmf_nonequilibrium_quantities!(Y, p)
    else
        set_implicit_precomputed_quantities!(Y, p, t)
        if turbconv_model isa PrognosticEDMFX
            set_prognostic_edmf_precomputed_quantities_draft!(Y, p)
            set_prognostic_edmf_precomputed_quantities_environment!(Y, p)
        end
    end
    return nothing
end

"""
    set_explicit_precomputed_quantities!(Y, p, t; keep_sfc_fluxes = false)

Update the precomputed quantities that are handled explicitly based on the
current state `Y`.

Updates surface conditions, EDMFX explicit closures, SGS covariances and
cloud fraction, EDMFX draft closures (`set_prognostic_edmf_draft_closures!`),
face diffusivities, mixing length, and Smagorinsky-Lilly quantities as active
on the current configuration.

When `is_stage_cache_update(Y, p)` is `true` (intermediate ARK stages), skips
surface conditions, vertical EDMF closures/diffusivities/mixing length, and
covariances, updating only the horizontal EDMF and Smagorinsky-Lilly
diffusivities (horizontal and vertical) read by `remaining_tendency!`.

When `keep_sfc_fluxes` is `true` (end-of-step finalization in
`finish_post_ark_step!`), the surface conditions update keeps the realized
turbulent surface fluxes and recomputes the other surface conditions from `Y`,
so that the closures below read the friction velocity and Obukhov length of the
state they are evaluated on, as they do after a restart.
"""
NVTX.@annotate function set_explicit_precomputed_quantities!(
    Y,
    p,
    t;
    keep_sfc_fluxes::Bool = false,
)
    (; turbconv_model) = p.atmos

    FT = eltype(p.params)

    if is_stage_cache_update(Y, p)
        if turbconv_model isa AbstractEDMF &&
           (
               p.atmos.edmfx_model.sgs_diffusive_flux_horizontal isa Val{true} ||
               p.atmos.edmfx_model.horizontal_diffusion isa Val{true}
           ) &&
           !iscolumn(axes(Y.c))
            thermo_params = CAP.thermodynamics_params(p.params)
            set_buoyancy_gradient_inputs!(Y, p, thermo_params, false)
            @. p.precomputed.ᶜbuoygrad = $(ᶜbuoyancy_gradient(p))
            set_strain_rate_norm!(Y, p)
            set_horizontal_diffusivities!(Y, p)
        end
        sl = p.atmos.smagorinsky_lilly
        if !isnothing(sl)
            set_smagorinsky_lilly_precomputed_quantities!(Y, p, sl)
        end
        return nothing
    end

    if !isnothing(p.sfc_setup)
        SurfaceConditions.update_surface_conditions!(
            Y, p, FT(t); keep_fluxes = keep_sfc_fluxes,
        )
    elseif keep_sfc_fluxes
        set_slab_surface_temperature!(Y, p)
    end

    set_column_closures!(Y, p, t)

    if turbconv_model isa AbstractEDMF && (
        p.atmos.edmfx_model.sgs_diffusive_flux_horizontal isa Val{true} ||
        p.atmos.edmfx_model.horizontal_diffusion isa Val{true}
    )
        set_horizontal_diffusivities!(Y, p)
    end

    set_smagorinsky_lilly_precomputed_quantities!(
        Y,
        p,
        p.atmos.smagorinsky_lilly,
    )

    return nothing
end

"""
    set_slab_surface_temperature!(Y, p)

Copy the slab ocean temperature `Y.sfc.T` into `sfc_conditions.T_sfc` when the
surface is a `SlabOceanTemperature` with a flux scheme, keeping the other
surface conditions.
"""
function set_slab_surface_temperature!(Y, p)
    if p.atmos.surface.temperature isa SurfaceConditions.SlabOceanTemperature &&
       !isnothing(p.atmos.surface.flux_scheme)
        p.precomputed.sfc_conditions.T_sfc .= Y.sfc.T
    end
    return nothing
end

"""
    set_column_closures!(Y, p, t; refresh_hgrad::Bool = true)

Update the closures of the column physics from the current state `Y` and the
surface conditions in the cache: the EDMF explicit and draft closures, the SGS
covariances and cloud fraction, the face diffusivities, and the mixing length.
When `refresh_hgrad` is `false`, `set_covariance_cache_and_cloud_fraction!`
reuses the horizontal-gradient invariants stored in `p.precomputed` by
`set_precomputed_quantities!` in `step_post_ark_physics!`.
"""
function set_column_closures!(Y, p, t; refresh_hgrad::Bool = true)
    (; turbconv_model) = p.atmos
    if turbconv_model isa PrognosticEDMFX
        set_prognostic_edmf_precomputed_quantities_explicit_closures!(Y, p, t)
    end
    if turbconv_model isa EDOnlyEDMFX
        set_edonly_precomputed_quantities_env_closures!(Y, p, t)
    end

    set_covariance_cache_and_cloud_fraction!(Y, p; refresh_hgrad)

    # The draft closures, whose buoyancy reference reads the environment cloud
    # fraction from the update above.
    if turbconv_model isa PrognosticEDMFX
        set_prognostic_edmf_draft_closures!(Y, p)
    end

    # Face-native diffusivities. Need the final cloud fraction from the
    # covariance/cloud-fraction update above.
    set_face_diffusivities!(Y, p)

    # Master mixing length at centers for consumers that live at centers
    # (TKE dissipation, covariance closure, updraft internal diffusion,
    # diagnostics). When the configuration uses (co)variances, ᶜl_mix is
    # materialized inside the covariance/cloud-fraction iteration (see
    # set_covariance_cache!), so it would be redundant to recompute it
    # here; `uses_covariances` is the shared predicate that keeps the two
    # paths from disagreeing.
    if !uses_covariances(p.atmos) && turbconv_model isa AbstractEDMF
        p.precomputed.ᶜl_mix .= ᶜmixing_length(Y, p)
    end
    return nothing
end

"""
    set_end_of_step_precomputed_quantities!(Y, p, t)

Refresh end-of-step precomputed quantities after post-step `dss!` and
`constrain_state!` without overwriting realized turbulent surface fluxes
(`sfc_conditions.ρ_flux_uₕ`, `ρ_flux_h_tot`, `ρ_flux_q_tot`) or bottom
precipitation fluxes (`surface_rain_flux`, `surface_snow_flux`,
`col_integrated_precip_energy_tendency`).
"""
function set_end_of_step_precomputed_quantities!(Y, p, t)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    set_explicit_precomputed_quantities!(Y, p, t; keep_sfc_fluxes = true)
    return nothing
end

"""
    set_precomputed_quantities!(
        Y,
        p,
        t;
        update_precip_velocities = !is_stage_cache_update(Y, p),
    )

Update all precomputed quantities in `p.precomputed` based on the current
state `Y` via `set_implicit_precomputed_quantities_core!`,
`set_explicit_precomputed_quantities!`, and, when `update_precip_velocities` is
`true`, `set_precipitation_velocities!`.
"""
function set_precomputed_quantities!(
    Y,
    p,
    t;
    update_precip_velocities::Bool = !is_stage_cache_update(Y, p),
)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    set_explicit_precomputed_quantities!(Y, p, t)
    if update_precip_velocities
        set_precipitation_velocities!(
            Y,
            p,
            p.atmos.microphysics_model,
            p.atmos.turbconv_model,
        )
    end
    return nothing
end

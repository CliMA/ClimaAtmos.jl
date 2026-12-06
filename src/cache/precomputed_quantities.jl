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
`NamedTuple` when `model` is `nothing`.

The fields live with the implicit precomputed quantities when the vertical
tendency is implicit (`diff_mode == Implicit()`) and with the explicit ones
otherwise, so that autodiff gets Dual-typed copies exactly when the implicit
stage writes to them.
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

Allocate the precomputed quantities that are treated implicitly, i.e., updated
on each iteration of the implicit solver. This includes all velocity and
thermodynamic quantities used in the implicit tendency.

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

If the `turbconv_model` is `PrognosticEDMFX`, there are also SGS versions of the
velocity and thermodynamic quantities (`ᶜp` is shared across all subdomains):

  - `_⁰` suffix: value for the environment (`ᶜu⁰`, `ᶠu³⁰`, `ᶜK⁰`, `ᶜT⁰`,
    `ᶜq_tot_nonneg⁰`, `ᶜq_liq⁰`, `ᶜq_ice⁰`).
  - `ᶜTʲs`, `ᶜρʲs`: tuples of the temperatures [K] and air densities [kg/m³] of the
    mass-flux subdomains.
  - `ᶠwʲ_maxs`: tuple of the velocities [m/s] that the implicit Jacobian advects
    each updraft's equations with, filled by `fill_jacobian_updraft_velocity!` at
    each Jacobian update.
  - `ᶜsgsʲs_stage_snapshot`: the stage-entering drafts `Y.c.sgsʲs` that the
    Newton predictor of `initialize_implicit_stage_problem!` diagnoses the
    environment from.

The draft velocities and humidities, and the subdomain vertical
velocities and kinetic energies are not stored: their readers evaluate them from
`Y` (`ᶜdraft_thermo_tuples`, `ᶜdraft_velocities`, `ᶠsgs_u₃`, `compute_ᶠu³`,
`compute_kinetic`).

For implicit microphysics, Dual-compatible copies are also allocated: the
density-weighted 0M sources `ᶜρ_dq_tot_dt` and `ᶜρ_de_tot_dt`, and (for all
non-dry models) `surface_rain_flux`, `surface_snow_flux`, and
`col_integrated_precip_energy_tendency`, which are rewritten from the current
Newton iterate during the implicit solve.
"""
function implicit_precomputed_quantities(Y, atmos)
    (; microphysics_model, turbconv_model) = atmos
    FT = eltype(Y)
    n = n_mass_flux_subdomains(turbconv_model)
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
    sgs_quantities = (;)
    prognostic_sgs_quantities =
        turbconv_model isa PrognosticEDMFX ?
        (;
            ᶜu⁰ = similar(Y.c, C123{FT}),
            ᶠu³⁰ = similar(Y.f, CT3{FT}),
            ᶜK⁰ = similar(Y.c, FT),
            ᶜT⁰ = similar(Y.c, FT),
            ᶜq_tot_nonneg⁰ = similar(Y.c, FT),
            ᶜq_liq⁰ = similar(Y.c, FT),
            ᶜq_ice⁰ = similar(Y.c, FT),
            ᶠwʲ_maxs = similar(Y.f, NTuple{n, FT}),
            ᶜTʲs = similar(Y.c, NTuple{n, FT}),
            ᶜρʲs = similar(Y.c, NTuple{n, FT}),
            ᶜsgsʲs_stage_snapshot = similar(Y.c.sgsʲs),
        ) : (;)
    # Density-weighted 0M microphysics sources: rewritten from the current
    # Newton iterate (through ρ, or ρaʲ/ρa⁰ under EDMF) by
    # update_implicit_microphysics_cache!, called from
    # set_implicit_precomputed_quantities_core!, so autodiff needs Dual-typed
    # copies. The same holds for the per-column factors that rescale the
    # below-cloud evaporation of rain and snow to at most the precipitation
    # produced in the column.
    implicit_mp_quantities =
        microphysics_model isa EquilibriumMicrophysics0M ?
        (;
            ᶜρ_dq_tot_dt = similar(Y.c, FT),
            ᶜρ_de_tot_dt = similar(Y.c, FT),
            precip_evap_scale_rai = ones(axes(Fields.level(Y.f, half))),
            precip_evap_scale_sno = ones(axes(Fields.level(Y.f, half))),
        ) : (;)

    # 1M implicit cache: `ensure_1m_tendencies!` rewrites `ᶜsgs_moments` (via
    # `set_sgs_moments!`) and `ᶜmp_tendency_implicit*` (via
    # `update_implicit_1m_tendency!`) from the current Newton iterate.
    # Live here so autodiff gets Dual-typed copies. Allocation guards match
    # the write guards in `set_sgs_moments!` and `update_implicit_1m_tendency!`
    # (1M, and 1M + PrognosticEDMFX for the subdomain variants).
    SGSMomentsNT = @NamedTuple{sigma_S::FT, λ_lagrange::FT, λ_eq::FT}
    MP1_NT = @NamedTuple{
        dq_lcl_dt::FT, dq_icl_dt::FT, dq_rai_dt::FT, dq_sno_dt::FT,
    }
    implicit_1m_moments =
        uses_covariances(atmos) &&
        microphysics_model isa NonEquilibriumMicrophysics1M ?
        (; ᶜsgs_moments = similar(Y.c, SGSMomentsNT)) : (;)
    implicit_1m_tendency_quantities =
        microphysics_model isa NonEquilibriumMicrophysics1M ?
        (;
            ᶜmp_tendency_implicit = (
                let f = similar(Y.c, MP1_NT)
                    fill!(parent(f), zero(FT))
                    f
                end
            ),
            (
                turbconv_model isa PrognosticEDMFX ?
                (;
                    ᶜmp_tendency_implicitʲs = (
                        let f = similar(Y.c, NTuple{n, MP1_NT})
                            fill!(parent(f), zero(FT))
                            f
                        end
                    ),
                    ᶜmp_tendency_implicit⁰ = (
                        let f = similar(Y.c, MP1_NT)
                            fill!(parent(f), zero(FT))
                            f
                        end
                    ),
                ) : (;)
            )...,
        ) : (;)

    # Surface precipitation fluxes need Dual-typed copies so that
    # set_precipitation_surface_fluxes! can be called during the implicit
    # stage (AD writes Dual values into these fields).
    implicit_sfc_precip_quantities =
        if !(microphysics_model isa DryModel)
            (;
                surface_rain_flux = zeros(axes(Fields.level(Y.f, half))),
                surface_snow_flux = zeros(axes(Fields.level(Y.f, half))),
                col_integrated_precip_energy_tendency = zeros(
                    axes(Fields.level(Geometry.WVector.(Y.f.u₃), half)),
                ),
            )
        else
            (;)
        end
    # The Smagorinsky-Lilly eddy viscosity is refreshed by the implicit stage
    # when its vertical tendency is implicit, so autodiff needs Dual-typed
    # copies of these fields in that case (and only in that case).
    implicit_smagorinsky_quantities =
        atmos.diff_mode == Implicit() ?
        smagorinsky_lilly_fields(Y, atmos.smagorinsky_lilly) : (;)

    return (;
        gs_quantities...,
        moist_gs_quantities...,
        sgs_quantities...,
        prognostic_sgs_quantities...,
        implicit_mp_quantities...,
        implicit_1m_moments...,
        implicit_1m_tendency_quantities...,
        implicit_sfc_precip_quantities...,
        implicit_smagorinsky_quantities...,
    )
end

"""
    precomputed_quantities(Y, atmos)

Allocate all precomputed quantities, i.e., the contents of `p.precomputed`.

This includes the quantities treated implicitly (updated before each tendency
evaluation; see `implicit_precomputed_quantities`) and the quantities treated
explicitly (updated only before explicit tendency evaluations). Which fields
are allocated depends on the model configuration: microphysics scheme,
turbulence-convection model, SGS quadrature, COSP, and LES closures.

# Returns

A `NamedTuple` of fields keyed by quantity name.

TODO: Reduce the number of cached values by computing them on the fly.
"""
function precomputed_quantities(Y, atmos)
    FT = eltype(Y)
    # TEMPORARY: 2M and 2M+P3 microphysics are broken under the
    # CloudMicrophysics 0.37 compat bump (missing required `q_tot` arg in - block
    # them here until that's fixed. Remove this assertion once compatibility
    # is restored.
    @assert !(
        atmos.microphysics_model isa
        Union{NonEquilibriumMicrophysics2M, NonEquilibriumMicrophysics2MP3}
    ) "2M and 2M+P3 microphysics are temporarily disabled: incompatible with CloudMicrophysics 0.37 pending a fix."
    @assert !(atmos.microphysics_model isa DryModel) ||
            !(atmos.turbconv_model isa PrognosticEDMFX)
    @assert isnothing(atmos.turbconv_model) ||
            isnothing(atmos.vertical_diffusion)
    SCT = SurfaceConditions.surface_conditions_type(atmos, FT)
    n = n_mass_flux_subdomains(atmos.turbconv_model)
    n_prog = n_prognostic_mass_flux_subdomains(atmos.turbconv_model)
    gs_quantities = (;
        # precipitation energy flux per unit mass in the bottom cell
        sfc_wₕhₜ = similar(Fields.level(Y.c, 1), FT),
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
    # `Microphysics1MEvaluator`. Allocated only for 1M/2M schemes, together
    # with `ᶜprecip_frac`, the overlap precipitation fraction
    # (`set_precip_fraction!`).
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
            # The displacement covariance `ᶜT′q′` is only allocated for the
            # diagnosed model.
            ᶜcorr_Tq = zeros(axes(Y.c)),
            # Local SGS variance fidelity (see `sgs_variance_fidelity`),
            # refreshed inside `set_covariance_cache!`.
            ᶜα = zeros(axes(Y.c)),
            (
                atmos.tq_correlation_model isa DiagnosedTqCorrelation ?
                (; ᶜT′q′ = zeros(axes(Y.c))) : (;)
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
            # `ᶜsgs_moments` for 1M lives in `implicit_precomputed_quantities`
            # so autodiff gets Dual copies. Allocate here only for 2M.
            (
                atmos.microphysics_model isa NonEquilibriumMicrophysics2M ?
                (; ᶜsgs_moments = similar(Y.c, SGSMomentsNT)) : (;)
            )...,
            ᶜprecip_frac = zeros(axes(Y.c)),
            # The cloud fraction of the PrognosticEDMFX environment before the
            # updraft weighting, for the clear-air buoyancy reference
            # (`set_updraft_reference_density_excess!`).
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
    )
    sedimentation_quantities =
        atmos.microphysics_model isa NonEquilibriumMicrophysics ?
        (; ᶜwₗ = similar(Y.c, FT), ᶜwᵢ = similar(Y.c, FT)) : (;)

    # Helper named tuples for microphysics cache
    MP0_NT = @NamedTuple{dq_tot_dt::FT, e_tot_hlpr::FT}
    MP1_NT = @NamedTuple{
        dq_lcl_dt::FT, dq_icl_dt::FT, dq_rai_dt::FT, dq_sno_dt::FT,
    }
    MP23_NT = @NamedTuple{
        dq_lcl_dt::FT, dn_lcl_dt::FT, dq_rai_dt::FT, dn_rai_dt::FT,
        dq_ice_dt::FT, dq_rim_dt::FT, db_rim_dt::FT,
    }

    if atmos.microphysics_model isa EquilibriumMicrophysics0M
        # ᶜρ_dq_tot_dt / ᶜρ_de_tot_dt (used in the implicit tendency and the
        # surface fluxes) live in implicit_precomputed_quantities: the
        # implicit microphysics refresh rewrites them from the Newton
        # iterate, so autodiff needs Dual-typed copies of them.
        # Below-cloud evaporation of the precipitation flux (ᶜprecip_evap) and
        # its column integrals: computed in the explicit stage and frozen
        # through the Newton iterations. Zero when evaporation is off.
        ᶜprecip_evap = similar(
            Y.c,
            @NamedTuple{
                ρ_evap_rai::FT, ρ_evap_sno::FT, ρe_evap_rai::FT, ρe_evap_sno::FT,
            }
        )
        fill!(parent(ᶜprecip_evap), 0)
        precipitation_quantities = (;
            ᶜmp_tendency = similar(Y.c, MP0_NT),
            ᶜprecip_evap,
            col_integrated_precip_evap_rai = zeros(axes(Fields.level(Y.f, half))),
            col_integrated_precip_evap_sno = zeros(axes(Fields.level(Y.f, half))),
        )
    elseif atmos.microphysics_model isa NonEquilibriumMicrophysics1M
        # `ᶜmp_tendency_implicit` lives in `implicit_precomputed_quantities`
        # (Newton overwrites it from Dual-typed Y during autodiff), spliced in
        # at the top of this NamedTuple.
        precipitation_quantities = (;
            ᶜwₗ = similar(Y.c, FT),
            ᶜwᵢ = similar(Y.c, FT),
            ᶜwᵣ = similar(Y.c, FT),
            ᶜwₛ = similar(Y.c, FT),
            ᶜmp_tendency = similar(Y.c, MP1_NT),
        )
    elseif atmos.microphysics_model isa
           Union{NonEquilibriumMicrophysics2M, NonEquilibriumMicrophysics2MP3}
        # 2-moment microphysics
        precipitation_quantities = (;
            ᶜwₗ = similar(Y.c, FT),
            ᶜwᵢ = similar(Y.c, FT),
            ᶜwᵣ = similar(Y.c, FT),
            ᶜwₛ = similar(Y.c, FT),
            ᶜwₙₗ = similar(Y.c, FT),
            ᶜwₙᵣ = similar(Y.c, FT),
            ᶜmp_tendency = similar(Y.c, MP23_NT),
        )
        # Add additional quantities for 2M + P3
        if atmos.microphysics_model isa NonEquilibriumMicrophysics2MP3
            precipitation_quantities = (;
                # liquid quantities (2M warm rain)
                precipitation_quantities...,
                # ice quantities (P3)
                ᶜwnᵢ = similar(Y.c, FT),
                ᶜScoll = similar(Y.c,
                    @NamedTuple{
                        ∂ₜq_c::FT, ∂ₜq_r::FT, ∂ₜN_c::FT, ∂ₜN_r::FT,
                        ∂ₜL_rim::FT, ∂ₜL_ice::FT, ∂ₜB_rim::FT,
                    }
                ),
            )
        end
    else
        precipitation_quantities = (;)
    end
    if atmos.microphysics_model isa EquilibriumMicrophysics0M
        precipitation_sgs_quantities = (;
            ᶜmp_tendencyʲs = similar(Y.c, NTuple{n, MP0_NT}),
        )
        if atmos.turbconv_model isa PrognosticEDMFX
            precipitation_sgs_quantities = (;
                precipitation_sgs_quantities...,
                ᶜmp_tendency⁰ = similar(Y.c, MP0_NT),
            )
        end
    elseif atmos.microphysics_model isa NonEquilibriumMicrophysics1M
        # `ᶜmp_tendency_implicitʲs` and `ᶜmp_tendency_implicit⁰` live in
        # `implicit_precomputed_quantities` so autodiff gets Dual copies.
        precipitation_sgs_quantities = (;
            ᶜmp_tendencyʲs = similar(Y.c, NTuple{n, MP1_NT}),
            ᶜwₗʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwᵢʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwᵣʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwₛʲs = similar(Y.c, NTuple{n, FT}),
        )
        if atmos.turbconv_model isa PrognosticEDMFX
            precipitation_sgs_quantities = (;
                precipitation_sgs_quantities...,
                ᶜmp_tendency⁰ = similar(Y.c, MP1_NT),
            )
        end
    elseif atmos.microphysics_model isa NonEquilibriumMicrophysics2M
        precipitation_sgs_quantities = (;
            ᶜmp_tendencyʲs = similar(Y.c, NTuple{n, MP23_NT}),
            ᶜwₗʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwᵢʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwᵣʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwₛʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwₙₗʲs = similar(Y.c, NTuple{n, FT}),
            ᶜwₙᵣʲs = similar(Y.c, NTuple{n, FT}),
        )
        if atmos.turbconv_model isa PrognosticEDMFX
            precipitation_sgs_quantities = (;
                precipitation_sgs_quantities...,
                ᶜmp_tendency⁰ = similar(Y.c, MP23_NT),
            )
        end
    else
        precipitation_sgs_quantities = (;)
    end

    advective_sgs_quantities =
        atmos.turbconv_model isa PrognosticEDMFX ?
        (;
            ρtke_flux = similar(Fields.level(Y.f, half), C3{FT}),
            ᶜentr_vel_scaleʲs = similar(Y.c, NTuple{n, FT}),
            ᶜentr_nonvel_rateʲs = similar(Y.c, NTuple{n, FT}),
            ᶜturb_entrʲs = similar(Y.c, NTuple{n, FT}),
            ᶜρ_diffʲs = similar(Y.c, NTuple{n, FT}),
            # Excess of the updraft reference density over the grid mean
            # (`set_updraft_reference_density_excess!`).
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

    # Allocated here only when the vertical Smagorinsky-Lilly tendency is
    # explicit; with `diff_mode == Implicit()` these fields are written by
    # `set_implicit_precomputed_quantities!` and so are allocated alongside the
    # other implicit quantities, which autodiff duplicates as Dual-typed copies.
    smagorinsky_lilly_quantities =
        atmos.diff_mode == Explicit() ?
        smagorinsky_lilly_fields(Y, atmos.smagorinsky_lilly) : (;)
    return (;
        implicit_precomputed_quantities(Y, atmos)...,
        gs_quantities...,
        advective_sgs_quantities...,
        edonly_quantities...,
        sedimentation_quantities...,
        precipitation_quantities...,
        surface_precip_fluxes...,
        ᶜcloud_fraction,
        cosp_quantities...,
        covariance_quantities...,
        smagorinsky_lilly_quantities...)
end

"""
    compute_ᶠuₕ³(ᶜuₕ, ᶜρ)

Return a lazy broadcast of the third contravariant component of the horizontal
velocity `ᶜuₕ`, interpolated from centers to faces with the mass-weighted
interpolation `ᶠwinterp(ρ J, ·)` [1/s].

This component is nonzero wherever the coordinate surfaces are sloped, and so
enters the impenetrability conditions applied by `set_velocity_at_surface!` and
`set_velocity_at_top!`.
"""
function compute_ᶠuₕ³(ᶜuₕ, ᶜρ)
    ᶜJ = Fields.local_geometry_field(ᶜρ).J
    return @. lazy(ᶠwinterp(ᶜρ * ᶜJ, CT3(ᶜuₕ)))
end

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

"""
    set_velocity_at_surface!(Y, ᶠuₕ³, turbconv_model)

Modify `Y.f.u₃` so that `ᶠu³` is 0 at the surface. Specifically, since
`u³ = uₕ³ + u³ = uₕ³ + u₃ * g³³`, setting `u³` to 0 gives `u₃ = -uₕ³ / g³³`. If
the `turbconv_model` is `PrognosticEDMFX`, the `Y.f.sgsʲs` are also modified so
that each `u₃ʲ` is equal to `u₃` at the surface. Returns `nothing`.
"""
function set_velocity_at_surface!(Y, ᶠuₕ³, turbconv_model)
    sfc_u₃ = Fields.level(Y.f.u₃.components.data.:1, half)
    sfc_u₃ .= surface_velocity(Y.f.u₃, ᶠuₕ³)
    if turbconv_model isa PrognosticEDMFX
        foreach_draft(turbconv_model) do val_j
            sfc_u₃ʲ = Fields.level(
                _draft_field(Y.f.sgsʲs, val_j).u₃.components.data.:1,
                half,
            )
            @. sfc_u₃ʲ = sfc_u₃
        end
    end
    return nothing
end

"""
    surface_velocity(ᶠu₃, ᶠuₕ³)

Return a lazy broadcast of the covariant vertical velocity component at the
surface that makes the contravariant vertical velocity vanish there,
`u₃ = -uₕ³ / g³³`. Called from `set_velocity_at_surface!`.
"""
function surface_velocity(ᶠu₃, ᶠuₕ³)
    sfc_u₃ = Fields.level(ᶠu₃.components.data.:1, half)
    sfc_uₕ³ = Fields.level(ᶠuₕ³.components.data.:1, half)
    sfc_g³³ = g³³_field(axes(sfc_u₃))
    return @. lazy(-sfc_uₕ³ / sfc_g³³) # u³ = uₕ³ + w³ = uₕ³ + w₃ * g³³
end

"""
    top_velocity(ᶠu₃, ᶠuₕ³)

Return a lazy broadcast of the covariant vertical velocity component at the model
top that makes the contravariant vertical velocity vanish there,
`u₃ = -uₕ³ / g³³`. Called from `set_velocity_at_top!`.
"""
function top_velocity(ᶠu₃, ᶠuₕ³)
    top_level = Spaces.nlevels(axes(ᶠu₃)) - half
    top_u₃ = Fields.level(ᶠu₃.components.data.:1, top_level)
    top_uₕ³ = Fields.level(ᶠuₕ³.components.data.:1, top_level)
    top_g³³ = g³³_field(axes(top_u₃))
    return @. lazy(-top_uₕ³ / top_g³³) # u³ = uₕ³ + w³ = uₕ³ + w₃ * g³³
end

"""
    set_velocity_at_top!(Y, ᶠuₕ³, turbconv_model)

Modify `Y.f.u₃` so that `ᶠu³` is 0 at the model top. As at the surface,
since `u³ = uₕ³ + u₃ * g³³`, setting `u³` to 0 gives `u₃ = -uₕ³ / g³³`. This
makes the total contravariant flux through the top boundary vanish even where
terrain-following coordinate surfaces are still sloped at the model top
(`g³ʰ ≠ 0`, so `uₕ³ ≠ 0`). If the `turbconv_model` is `PrognosticEDMFX`, the
`Y.f.sgsʲs` are also modified so that each `u₃ʲ` is equal to `u₃` at the model
top. Returns `nothing`.
"""
function set_velocity_at_top!(Y, ᶠuₕ³, turbconv_model)
    top_u₃ = Fields.level(
        Y.f.u₃.components.data.:1,
        Spaces.nlevels(axes(Y.c)) + half,
    )
    top_u₃ .= top_velocity(Y.f.u₃, ᶠuₕ³)
    if turbconv_model isa PrognosticEDMFX
        foreach_draft(turbconv_model) do val_j
            top_u₃ʲ = Fields.level(
                _draft_field(Y.f.sgsʲs, val_j).u₃.components.data.:1,
                Spaces.nlevels(axes(Y.c)) + half,
            )
            @. top_u₃ʲ = top_u₃
        end
    end
    return nothing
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
    @. ᶜu = C123(ᶜuₕ) + ᶜinterp(C123(ᶠu₃))
    @. ᶠu³ = ᶠuₕ³ + CT3(ᶠu₃)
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
    (ᶠu₃, ᶠuₕ³) = register_copy((ᶠu₃, ᶠuₕ³))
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
    ᶜe_tot = @inline @. lazy(specific(Yc.ρe_tot, Yc.ρ))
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
    add_sgs_ᶜK!(ᶜK, Y, ᶜρa⁰, ᶠu₃⁰, turbconv_model)

Add the SGS contributions to the grid-mean specific kinetic energy `ᶜK`, i.e. the
area-weighted variance of the environment and draft vertical velocities about the
grid mean. Mutates `ᶜK` and returns `nothing`.

!!! note

    Currently unused: the call in `set_implicit_precomputed_quantities!` is
    commented out because the exact increment depends circularly on `ᶜK` itself
    through the subdomain densities. See the comment at that call site.
"""
function add_sgs_ᶜK!(ᶜK, Y, ᶜρa⁰, ᶠu₃⁰, turbconv_model)
    draft_indices = StaticOneTo(n_mass_flux_subdomains(turbconv_model))
    DataLayouts.foreach_column(Y.c, Y.f, ᶜK, ᶜρa⁰, ᶠu₃⁰) do Yc, Yf, ᶜK, ᶜρa⁰, ᶠu₃⁰
        @. ᶜK += ᶜρa⁰ * ᶜinterp(dot(ᶠu₃⁰ - Yf.u₃, CT3(ᶠu₃⁰ - Yf.u₃))) / 2 / Yc.ρ
        MatrixFields.unrolled_foreach(draft_indices) do j
            @inline
            ᶜρaʲ = Yc.sgsʲs.:($j).ρa
            ᶠu₃ʲ = Yf.sgsʲs.:($j).u₃
            @. ᶜK +=
                ᶜρaʲ * ᶜinterp(dot(ᶠu₃ʲ - Yf.u₃, CT3(ᶠu₃ʲ - Yf.u₃))) / 2 / Yc.ρ
        end
    end
    return nothing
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
    set_implicit_precomputed_quantities_core!(Y, p, t)

The subset of the implicit precomputed quantities that depends only on `Y`,
not on the SGS covariances. Updates the velocity fields (`ᶜu`, `ᶠu³`, `ᶜK`)
and the thermodynamic fields (`ᶜT`, `ᶜq_tot_nonneg`, `ᶜq_liq`, `ᶜq_ice`,
`ᶜh_tot`, `ᶜp`), plus their EDMFX subdomain versions when the
`turbconv_model` is `PrognosticEDMFX`. Refreshes the density-weighted
microphysics sources and surface precipitation fluxes via
`update_implicit_microphysics_cache!`. When `p.atmos.diff_mode == Implicit()`,
also refreshes the Smagorinsky-Lilly eddy viscosity and diffusivity.

The 1M implicit tendency `ᶜmp_tendency_implicit*` is NOT refreshed here: it
depends on the SGS covariances, which `set_explicit_precomputed_quantities!`
owns. See `set_implicit_precomputed_quantities!` (the full version),
`set_precomputed_quantities!` (the step cache composite), and
`ensure_1m_tendencies!` (the evaluation in the Newton inner loop) for how the
covariance-dependent piece is sequenced.

This function also applies a "filter" to `Y` in order to ensure that `ᶠu³` is 0
at the surface and at the model top (i.e., to enforce the impenetrable boundary
conditions). If the `turbconv_model` is `PrognosticEDMFX`, the filter does the
same for each `ᶠu³ʲ`. In the future, we will probably want to move this
filtering elsewhere, but doing it here ensures that it occurs whenever the
precomputed quantities are updated.
"""
NVTX.@annotate function set_implicit_precomputed_quantities_core!(Y, p, t)
    (; turbconv_model, microphysics_model) = p.atmos
    (; ᶜΦ) = p.core
    (; ᶜu, ᶠu³, ᶜK, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜh_tot, ᶜp) =
        p.precomputed
    ᶠuₕ³ = p.scratch.ᶠtemp_CT3
    n = n_mass_flux_subdomains(turbconv_model)
    thermo_params = CAP.thermodynamics_params(p.params)

    @. ᶠuₕ³ = $compute_ᶠuₕ³(Y.c.uₕ, Y.c.ρ)

    # TODO: We might want to move this to constrain_state!
    if !(p.atmos.prescribed_flow isa PrescribedFlow)
        set_velocity_at_surface!(Y, ᶠuₕ³, turbconv_model)
        set_velocity_at_top!(Y, ᶠuₕ³, turbconv_model)
    end

    T_min_sgs = CAP.T_min_sgs(p.params)
    # With PrognosticEDMFX and 1M/2M microphysics, the grid mean, the drafts, and the
    # environment share one column loop.
    fused_edmf =
        turbconv_model isa PrognosticEDMFX &&
        microphysics_model isa
        Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
    if fused_edmf
        set_prognostic_edmf_nonequilibrium_quantities!(Y, p, ᶠuₕ³)
    else
        # Grid-mean velocities and kinetic energy in one fused column loop. With
        # nonequilibrium microphysics, the same loop then sets the thermodynamic
        # state from the prognostic water species, the total specific enthalpy, and
        # the pressure.
        DataLayouts.foreach_column(
            ᶜu, ᶠu³, ᶜK, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜh_tot, ᶜp,
            Y.c, Y.f.u₃, ᶠuₕ³, ᶜΦ,
        ) do ᶜu, ᶠu³, ᶜK, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜh_tot, ᶜp,
        Yc, ᶠu₃, ᶠuₕ³, ᶜΦ
            set_grid_mean_column!(
                ᶜu, ᶠu³, ᶜK, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜh_tot, ᶜp,
                Yc, ᶠu₃, ᶠuₕ³, ᶜΦ, microphysics_model, thermo_params, T_min_sgs,
            )
        end
    end
    if n > 0
        # TODO: In the following increments to ᶜK, we actually need to add
        # quantities of the form ᶜρaχ⁰ / ᶜρ⁰ and ᶜρaχʲ / ᶜρʲ to ᶜK, rather than
        # quantities of the form ᶜρaχ⁰ / ᶜρ and ᶜρaχʲ / ᶜρ. However, we cannot
        # compute ᶜρ⁰ and ᶜρʲ without first computing ᶜT⁰ and ᶜTʲ, both of
        # which depend on the value of ᶜp, which in turn depends on ᶜT. Since
        # ᶜT depends on ᶜK, this
        # means that the amount by which ᶜK needs to be incremented is a
        # function of ᶜK itself. So, unless we run a nonlinear solver here, this
        # circular dependency will prevent us from computing the exact value of
        # ᶜK. For now, we will make the anelastic approximation ᶜρ⁰ ≈ ᶜρʲ ≈ ᶜρ.
        # add_sgs_ᶜK!(ᶜK, Y, ᶜρa⁰, ᶠu₃⁰, turbconv_model)
        # @. ᶜK += Y.c.ρtke / Y.c.ρ
        # TODO: We should think more about these increments before we use them.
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
                ᶜlin, ᶜcurv = if p.atmos.sgs_variance_curvature
                    (p.precomputed.ᶜdisp_S.lin, p.precomputed.ᶜdisp_S.curv)
                else
                    (zero(eltype(ᶜT)), zero(eltype(ᶜT)))
                end
                c_trunc = equilibrium_condensate_truncation(p)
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

    if turbconv_model isa PrognosticEDMFX && !fused_edmf
        set_prognostic_edmf_precomputed_quantities_draft!(Y, p)
        set_prognostic_edmf_precomputed_quantities_environment!(Y, p, ᶠuₕ³)
    elseif !(isnothing(turbconv_model))
        # Do nothing for other turbconv models for now
    end

    # Microphysics is always treated implicitly: refresh ᶜρ_dq_tot_dt /
    # ᶜρ_de_tot_dt (0M) and the surface precipitation fluxes so they track
    # the Newton iterate. The surface flux fields have Dual-typed copies in
    # `implicit_precomputed_quantities`, so AD can write into them safely.
    update_implicit_microphysics_cache!(Y, p, microphysics_model, turbconv_model)

    # With implicit vertical diffusion, the vertical Smagorinsky-Lilly tendency
    # is part of `implicit_tendency!`, so its eddy viscosity has to follow the
    # Newton iterate rather than the stage-initial state.
    if p.atmos.diff_mode == Implicit()
        set_smagorinsky_lilly_precomputed_quantities!(
            Y,
            p,
            p.atmos.smagorinsky_lilly,
        )
    end
    return nothing
end

"""
    set_implicit_precomputed_quantities!(Y, p, t)

Update all implicit precomputed quantities for `Y` at time `t`. Calls
`set_implicit_precomputed_quantities_core!` and then — when
`has_implicit_1m_microphysics(p)` — refreshes the SGS moments (because Newton
moves `q_lcl + q_icl`, and `λ_lagrange` in `ᶜsgs_moments` follows that sum)
and overwrites the implicit 1M condensation / sublimation tendency
`ᶜmp_tendency_implicit*` at `Y`. The Newton inner loop (`cache_imp!`) calls
`set_implicit_precomputed_quantities_deferred!`, which leaves the 1M part to
its readers.

The SGS covariances `ᶜT′T′`, `ᶜq′q′`, `ᶜcorr_Tq`, `ᶜα` that
`update_implicit_1m_tendency!` reads are frozen through the Newton solve at
their last `set_explicit_precomputed_quantities!` values; only
`ᶜsgs_moments` and the 1M BMT call track the iterate.
"""
NVTX.@annotate function set_implicit_precomputed_quantities!(Y, p, t)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    if has_implicit_1m_microphysics(p)
        set_sgs_moments!(Y, p)
        update_implicit_1m_tendency!(
            Y, p, p.atmos.microphysics_model, p.atmos.turbconv_model,
        )
    end
    p.scratch.sgs_moments_are_stale[] = false
    p.scratch.implicit_1m_tendency_is_stale[] = false
    return nothing
end

"""
    set_implicit_precomputed_quantities_deferred!(Y, p, t)

Update the implicit precomputed quantities for `Y` at time `t` and defer the
SGS moments and the implicit 1M tendency to their first reader. This is the
`cache_imp!` hook of the implicit stage.

Calls `set_implicit_precomputed_quantities_core!` and marks `ᶜsgs_moments` and
`ᶜmp_tendency_implicit*` out of date (`p.scratch.sgs_moments_are_stale`,
`p.scratch.implicit_1m_tendency_is_stale`). `implicit_tendency!` and
`update_jacobian!`, the Newton residual and Jacobian, evaluate them at the same
`Y` (`ensure_1m_tendencies!`).

`ClimaTimeSteppers` calls `cache_imp!` before the Newton solve, at each Newton
iterate, and at the solved state. With
`update_cache_every = "stage"`, `cache!` follows the solve and overwrites both
fields, so the call at the solved state evaluates neither. With
`update_cache_every = "step"`, `remaining_tendency!` reads `ᶜsgs_moments` of
the solved state and evaluates them (`ensure_sgs_moments!`).
"""
NVTX.@annotate function set_implicit_precomputed_quantities_deferred!(Y, p, t)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    if has_implicit_1m_microphysics(p)
        p.scratch.sgs_moments_are_stale[] = true
        p.scratch.implicit_1m_tendency_is_stale[] = true
    end
    return nothing
end

"""
    ensure_1m_tendencies!(Y, p)

Evaluate the 1M tendencies that the stage hooks deferred, at the state `Y` of
their reader: `ᶜsgs_moments` and the implicit tendency `ᶜmp_tendency_implicit*`
(`set_implicit_precomputed_quantities_deferred!`,
`set_precomputed_quantities_deferred!`). Resets their flags in `p.scratch`.
Called from the readers of the
tendencies: `implicit_tendency!`, `update_jacobian!`, the first-column Jacobian
summaries, and the `microphys` tendency diagnostic. A no-op when the tendencies
are current. Returns `nothing`.

`Y` and `p` span the full domain: the flags in `p.scratch` hold for all columns.
"""
NVTX.@annotate function ensure_1m_tendencies!(Y, p)
    (; microphysics_model, turbconv_model) = p.atmos
    if p.scratch.implicit_1m_tendency_is_stale[]
        # The implicit tendency reads `ᶜsgs_moments`.
        ensure_sgs_moments!(Y, p)
        update_implicit_1m_tendency!(Y, p, microphysics_model, turbconv_model)
        p.scratch.implicit_1m_tendency_is_stale[] = false
    end
    return nothing
end

"""
    ensure_sgs_moments!(Y, p)

Evaluate `ᶜsgs_moments` at the state `Y` of their reader when
`set_implicit_precomputed_quantities_deferred!` deferred them, and leave the
implicit 1M tendency deferred. Called from `add_remaining_tendency!`, whose SGS
diffusive flux of the cloud condensate reads the moments; a no-op when they are
current. Returns `nothing`.
"""
function ensure_sgs_moments!(Y, p)
    if p.scratch.sgs_moments_are_stale[]
        set_sgs_moments!(Y, p)
        p.scratch.sgs_moments_are_stale[] = false
    end
    return nothing
end

"""
    set_explicit_precomputed_quantities!(Y, p, t)

Update the precomputed quantities that are handled explicitly based on the
current state `Y`. This is only called before each evaluation of
`remaining_tendency!`, though it includes quantities used in both
`implicit_tendency!` and `remaining_tendency!`.

Updates, in order: surface conditions, EDMFX explicit closures, SGS covariances
and cloud fraction, the EDMFX closures that depend on the environment cloud
fraction (`set_prognostic_edmf_draft_closures!`), face diffusivities, the
master mixing length `ᶜl_mix`, precipitation terminal velocities (unless they
depend on the state alone, in which case
`set_implicit_precomputed_quantities_core!` sets them; see
`state_dependent_precipitation_velocities`,
`sedimentation_reads_cloud_fraction`, and
`sedimentation_reads_precip_fraction`), the microphysics tendency cache, surface
precipitation fluxes, and, when
`p.atmos.diff_mode == Explicit()`, the Smagorinsky-Lilly quantities (each step
only when the corresponding model component is active). Reads the implicit
precomputed quantities, so it must follow
`set_implicit_precomputed_quantities_core!` at the same state. Returns
`nothing`.
"""
NVTX.@annotate function set_explicit_precomputed_quantities!(Y, p, t)
    (; turbconv_model) = p.atmos

    FT = eltype(p.params)

    if !isnothing(p.sfc_setup)
        SurfaceConditions.update_surface_conditions!(Y, p, FT(t))
    end

    if turbconv_model isa PrognosticEDMFX
        set_prognostic_edmf_precomputed_quantities_explicit_closures!(Y, p, t)
    end
    if turbconv_model isa EDOnlyEDMFX
        set_edonly_precomputed_quantities_env_closures!(Y, p, t)
        # TODO do I need env precipitation/cloud formation here?
    end

    set_covariance_cache_and_cloud_fraction!(Y, p)

    # The draft closures, whose buoyancy reference reads the environment cloud
    # fraction from the update above.
    if turbconv_model isa PrognosticEDMFX
        set_prognostic_edmf_draft_closures!(Y, p)
    end

    # Face-native diffusivities. Need the final cloud fraction from the
    # covariance/cloud-fraction update above.
    set_face_diffusivities!(Y, p)

    if turbconv_model isa AbstractEDMF && (
        p.atmos.edmfx_model.sgs_diffusive_flux_horizontal isa Val{true} ||
        p.atmos.edmfx_model.horizontal_diffusion isa Val{true}
    )
        set_horizontal_diffusivities!(Y, p)
    end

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

    # Cache precipitation terminal velocities for grid mean and prognostic EDMF
    # updrafts, unless `set_implicit_precomputed_quantities_core!` already set them
    # at this state. Velocities that read the cloud or precipitation fraction are
    # set here from the update above, so that they depend on `Y` alone.
    if !state_dependent_precipitation_velocities(p.atmos) ||
       sedimentation_reads_cloud_fraction(p.atmos, p.params) ||
       sedimentation_reads_precip_fraction(p.atmos, p.params)
        set_precipitation_velocities!(
            Y,
            p,
            p.atmos.microphysics_model,
            p.atmos.turbconv_model,
        )
    end
    # Compute microphysics sources from grid mean and sub-domains.
    # Always compute ᶜmp_tendency (and, for 0M, ᶜρ_dq_tot_dt / ᶜρ_de_tot_dt)
    # here so both are fresh. When microphysics is implicit, the implicit stage
    # will additionally refresh ᶜρ_dq_tot_dt / ᶜρ_de_tot_dt from the (now-fresh)
    # ᶜmp_tendency using the current Newton-iterate Y, avoiding the allocating
    # BMT broadcast.
    set_microphysics_tendency_cache!(
        Y,
        p,
        p.atmos.microphysics_model,
        p.atmos.turbconv_model,
    )
    # Accumulate stage-weighted sedimentation fluxes at the Newton-solved state,
    # once per implicit stage (see `reset_precip_stage_accumulator!`). The
    # accumulator is allocated only when cache! runs per stage
    # (`update_cache_every = "stage"`); otherwise set_precipitation_surface_fluxes!
    # below uses its pointwise surface flux. For a slab ocean this call also
    # writes `Y.sfc` (`add_stage_slab_precipitation_increment!`), the one place
    # where `cache!` modifies the state.
    accumulate_stage_precipitation_surface_fluxes!(Y, p, p.atmos.microphysics_model)
    # Compute surface precipitation fluxes (has to be after microphysics_sources_cache
    # because for the 0 moment microphysics it's an integral of the q_tot sink).
    set_precipitation_surface_fluxes!(Y, p, p.atmos.microphysics_model)

    # The Smagorinsky-Lilly quantities are set here only when the vertical
    # tendency is explicit; with `diff_mode == Implicit()` they are set in
    # `set_implicit_precomputed_quantities!`, which runs on every Newton
    # iterate, so recomputing them here would be redundant.
    if p.atmos.diff_mode == Explicit()
        set_smagorinsky_lilly_precomputed_quantities!(
            Y,
            p,
            p.atmos.smagorinsky_lilly,
        )
    end

    return nothing
end

"""
    set_precomputed_quantities!(Y, p, t)

Update all precomputed quantities in `p.precomputed` based on the current
state `Y`.

Calls, in order:

 1. `set_implicit_precomputed_quantities_core!` — the `Y`-only subset of
    implicit precomputed quantities (velocity + thermodynamics, surface
    precip, 0M density-weighted sources).
 2. `set_explicit_precomputed_quantities!` — the explicit cache, which
    includes `set_covariance_cache_and_cloud_fraction!` (refreshing
    `ᶜT′T′`, `ᶜq′q′`, `ᶜcorr_Tq`, `ᶜα`, `ᶜcloud_fraction`, `ᶜprecip_frac`,
    and `ᶜsgs_moments`).
 3. `update_implicit_1m_tendency!` when `has_implicit_1m_microphysics(p)`
    — the implicit 1M condensation / sublimation tendency, now evaluated
    against the fresh SGS covariances. `set_sgs_moments!` is NOT called
    here: step 2 already left `ᶜsgs_moments` current.

The time stepper calls `set_precomputed_quantities_deferred!` (`cache!`) and
`set_implicit_precomputed_quantities_deferred!` (`cache_imp!`), which leave the
1M tendencies that only the implicit solve reads to `ensure_1m_tendencies!`.

With a `SlabOceanTemperature` surface and the stage-weighted precipitation
accumulator, this function also modifies the state: the first call of each
implicit stage adds to `Y.sfc` the stage precipitation that the slab does not
receive inside the Newton solve (`add_stage_slab_precipitation_increment!`, via
`accumulate_stage_precipitation_surface_fluxes!`). `ClimaTimeSteppers` makes
that call after the Newton solve and before it forms the stage tendency
`(U* − U_start) / dtγ`, so the increment enters the slab's stage tendency and
the slab-plus-atmosphere water budget closes. Every other part of `Y` is left
unchanged.
"""
function set_precomputed_quantities!(Y, p, t)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    set_explicit_precomputed_quantities!(Y, p, t)
    if has_implicit_1m_microphysics(p)
        update_implicit_1m_tendency!(
            Y, p, p.atmos.microphysics_model, p.atmos.turbconv_model,
        )
    end
    p.scratch.sgs_moments_are_stale[] = false
    p.scratch.implicit_1m_tendency_is_stale[] = false
    return nothing
end

"""
    set_precomputed_quantities_deferred!(Y, p, t)

Update the precomputed quantities for `Y` at time `t` and defer the implicit
1M tendency, which the next implicit stage overwrites before it reads it. This
is the `cache!` hook of the time stepper.

Calls `set_implicit_precomputed_quantities_core!` and
`set_explicit_precomputed_quantities!`, and marks the implicit 1M tendency
`ᶜmp_tendency_implicit*` out of date in `p.scratch`: the Newton solve of the
next stage evaluates it at its own iterates.

A reader that follows with no implicit stage in between (such as
`fully_explicit_tendency!`) evaluates it at the same `Y`
(`ensure_1m_tendencies!`), so its result is that of
`set_precomputed_quantities!`.
"""
function set_precomputed_quantities_deferred!(Y, p, t)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    set_explicit_precomputed_quantities!(Y, p, t)
    # `set_explicit_precomputed_quantities!` evaluated `ᶜsgs_moments`.
    p.scratch.sgs_moments_are_stale[] = false
    p.scratch.implicit_1m_tendency_is_stale[] = has_implicit_1m_microphysics(p)
    return nothing
end

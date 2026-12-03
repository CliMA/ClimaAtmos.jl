#####
##### Implicit tendencies of the updraft vertical velocity and area
#####

"""
    u₃_linear_sink_rate(entr_nonvel_rate, turb_entr, a⁰_inv)

Rate [1/s] of the linear sink of the updraft vertical velocity from the
velocity-independent entrainment rates, `(entr_nonvel_rate + turb_entr) / a⁰`,
where the factor `1/a⁰` comes from eliminating the environment velocity with
`w⁰ − w ≈ −w / a⁰`. Shared by `sgs_u₃_implicit_tendency!`,
`predict_sgs_u₃!`, and `update_sgs_u₃_and_ρa_jacobian!`.
"""
@inline u₃_linear_sink_rate(entr_nonvel_rate, turb_entr, a⁰_inv) =
    (entr_nonvel_rate + turb_entr) * a⁰_inv

"""
    u₃_quadratic_sink_rate(
        entr_vel_scale, aʲ, a⁰, a⁰_inv, nh_pressure, α_d, scale_height, a_min, a_max,
        z, z_sfc, c_R, R_max,
    )

Coefficient [1/m] of the quadratic sink `w |w|` of the updraft vertical velocity:
the velocity-proportional entrainment `entr_vel_scale / a⁰²` plus, when
`nh_pressure` is set, the form drag `pressure_drag_coefficient(...) / a⁰`, whose
updraft radius has the height-growing floor of `plume_radius` at height `z`
above the surface height `z_sfc`.
Shared by `sgs_u₃_implicit_tendency!`, `predict_sgs_u₃!`,
and `update_sgs_u₃_and_ρa_jacobian!`.
"""
@inline function u₃_quadratic_sink_rate(
    entr_vel_scale, aʲ, a⁰, a⁰_inv, nh_pressure, α_d, scale_height, a_min, a_max,
    z, z_sfc, c_R, R_max,
)
    drag = ifelse(
        nh_pressure,
        pressure_drag_coefficient(
            α_d, scale_height, aʲ, a⁰, a_min, a_max, z, z_sfc, c_R, R_max,
        ),
        zero(a⁰),
    )
    return (entr_vel_scale * a⁰_inv + drag) * a⁰_inv
end

"""
    ρa_net_entr_detr_rate(
        entr_vel_scale, w, entr_nonvel_rate, lower_limiter_factor,
        detr_buoy_coeff, buoy_inv_time_scale,
    )

Net entrainment minus detrainment rate [1/s] of the updraft `ρa`, without the
mass-flux-divergence detrainment (which enters through
`ρa_mass_flux_detr_prefactor`): `|w|`-scaled and velocity-independent
entrainment minus the limited buoyancy detrainment. Shared by
`sgs_ρa_implicit_tendency!` and `update_sgs_u₃_and_ρa_jacobian!`.
"""
@inline ρa_net_entr_detr_rate(
    entr_vel_scale, w, entr_nonvel_rate, lower_limiter_factor,
    detr_buoy_coeff, buoy_inv_time_scale,
) =
    entr_vel_scale * abs(w) + entr_nonvel_rate -
    lower_limiter_factor * detr_buoy_coeff * buoy_inv_time_scale

"""
    ρa_mass_flux_detr_prefactor(
        div_ρa_flux, upper_limiter_factor, lower_limiter_factor,
        detr_massflux_vertdiv_coeff,
    )

Prefactor on the updraft mass-flux divergence in the `ρa` equation. Where the
flux converges (`div_ρa_flux < 0`), the fraction
`1 − upper_limiter_factor (1 − lower_limiter_factor detr_massflux_vertdiv_coeff)`
of the convergence is detrained, so all of it is detrained at the area limit
(`upper_limiter_factor = 0`); a diverging flux is applied in full. Shared by
`sgs_ρa_implicit_tendency!` and `update_sgs_u₃_and_ρa_jacobian!`.
"""
@inline ρa_mass_flux_detr_prefactor(
    div_ρa_flux, upper_limiter_factor, lower_limiter_factor,
    detr_massflux_vertdiv_coeff,
) = ifelse(
    div_ρa_flux < 0,
    upper_limiter_factor *
    (1 - lower_limiter_factor * detr_massflux_vertdiv_coeff),
    one(upper_limiter_factor),
)

"""
    ρa_bounds_restoring_rate(ρa, ρʲ, a_max)
    ∂ρa_bounds_restoring_rate_∂ρa(ρa, ρʲ, a_max)

The numerical bounds-restoring term `min(ρa, 0) + max(ρa − ρʲ a_max, 0)`
subtracted from the `ρa` tendency, which relaxes `ρa` back into `[0, ρʲ a_max]`
at 1 s⁻¹ (at `1/dt` under `prescribed_flow`, which evaluates it explicitly), and
the derivative the Jacobian uses for it (1 outside the open
interval `(0, ρʲ a_max)`, 0 inside). Shared by `sgs_ρa_implicit_tendency!` and
`update_sgs_u₃_and_ρa_jacobian!`.

The derivative is 1 on the bounds as well, where the tendency's derivative is
discontinuous. `initialize_implicit_stage_problem!` clamps `ρa` onto a bound
when the stage target lies outside it, and the derivative there must already
see the restoring term: with a derivative of 0 the first Newton step ignores
the restoring term and moves `ρa` almost all the way to the out-of-bounds
target, where with 1 it moves `ρa` by the target's excess divided by
`1 + dtγ`.
"""
@inline ρa_bounds_restoring_rate(ρa, ρʲ, a_max) =
    min(ρa, zero(ρa)) + max(ρa - ρʲ * a_max, zero(ρa))
@inline ∂ρa_bounds_restoring_rate_∂ρa(ρa, ρʲ, a_max) =
    ifelse(ρa <= 0, one(ρa), zero(ρa)) + ifelse(ρa >= ρʲ * a_max, one(ρa), zero(ρa))

"""
    sgs_u₃_implicit_tendency!(Yₜ, Y, p, t, turbconv_model)

Accumulate the SGS/updraft `u₃` ODE right-hand side into `Yₜ.f.sgsʲs.:(j).u₃`.

For `PrognosticEDMFX`, evaluates the buoyancy, entrainment damping, pressure drag, and
Rayleigh sponge terms at the current Newton iterate `Y`. Because `implicit_tendency!` zeros
`Yₜ` before it assigns this tendency (in `implicit_u₃_and_updraft_tendency!`), the
assignment is equivalent to accumulation. Since the tendency is assigned, any earlier
updraft `u₃` contribution would be discarded.

For all other `turbconv_model` subtypes this is a no-op. Mutates `Yₜ` and
returns `nothing`.
"""
sgs_u₃_implicit_tendency!(Yₜ, Y, p, t, _) = nothing

function sgs_u₃_implicit_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model::PrognosticEDMFX,
)
    (fields, consts) = sgs_u₃_inputs(Yₜ, Y, p, turbconv_model)
    DataLayouts.foreach_column(fields) do fields
        unrolled_foreach(StaticOneTo(n_mass_flux_subdomains(turbconv_model))) do j
            set_sgs_u₃_tendency!(fields, j, consts)
        end
    end
    return nothing
end

"""
    updraft_closure_consts(params)

The constants of the updraft pressure closure and area limits,
`(; α_b, α_d, a_min, a_max, c_R, R_max, scale_height)`.
"""
@inline function updraft_closure_consts(params)
    turbconv_params = CAP.turbconv_params(params)
    return (;
        α_b = CAP.pressure_normalmode_buoy_coeff1(turbconv_params),
        α_d = CAP.pressure_normalmode_drag_coeff(turbconv_params),
        a_min = CAP.min_area(turbconv_params),
        a_max = CAP.max_area(turbconv_params),
        c_R = CAP.pressure_drag_plume_radius_slope(turbconv_params),
        R_max = CAP.pressure_drag_plume_radius_max(turbconv_params),
        scale_height = CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params),
    )
end

# The rate [1/s] of the bounds-restoring terms of the updrafts. It is 1 s⁻¹, which the
# implicit solve integrates stably. Under `prescribed_flow`, every evaluation is explicit.
# The rate is then 1/dt, so forward Euler removes the excess in one step.
updraft_restoring_rate(p) =
    p.atmos.prescribed_flow isa PrescribedFlow ? one(eltype(p.params)) / p.dt :
    one(eltype(p.params))

"""
    sgs_u₃_inputs(Yₜ, Y, p, turbconv_model)

The fields that `set_sgs_u₃_tendency!` reads and writes in a column loop, and its constants.
The fields are a named tuple of whole fields, which the loop indexes by draft.
"""
function sgs_u₃_inputs(Yₜ, Y, p, turbconv_model)
    (; params) = p
    (; rayleigh_sponge) = p.atmos
    (; ᶜρʲs, ᶜρ_ref_excess) = p.precomputed
    (; ᶜturb_entrʲs, ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs) = p.precomputed
    # Empty tuple when no sponge so that foreach_column gets a consistent type.
    (sponge, ᶠz) =
        isnothing(rayleigh_sponge) ? ((), ()) :
        (
            (rayleigh_sponge, Spaces.z_max(axes(Y.f))),
            Fields.coordinate_field(Y.f).z,
        )
    consts = (;
        updraft_closure_consts(params)...,
        p.atmos.edmfx_model.nh_pressure,
        restoring_rate = updraft_restoring_rate(p),
        sponge,
        turbconv_model,
    )
    fields = (;
        Yₜf = Yₜ.f, Yc = Y.c, Yf = Y.f, ᶜρʲs, ᶜρ_ref_excess,
        p.core.ᶠgradᵥ_ᶜΦ, ᶠdz = Fields.Δz_field(axes(Y.f)), ᶠz,
        ᶜz = Fields.coordinate_field(Y.c).z,
        z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half),
        ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs, ᶜturb_entrʲs,
    )
    return (fields, consts)
end

"""
    set_sgs_u₃_tendency!(fields, j, consts)

Assign the `u₃` tendency of draft `j` in one column of a fused loop, with the
fields and constants of `sgs_u₃_inputs`.
"""
@inline function set_sgs_u₃_tendency!(fields, j, consts)
    (; Yₜf, Yc, Yf, ᶜρʲs, ᶜρ_ref_excess, ᶠgradᵥ_ᶜΦ, ᶠdz, ᶠz, ᶜz, z_sfc) = fields
    ᶠu₃ₜʲ = getproperty(Yₜf.sgsʲs, j).u₃
    ᶜρaʲ = getproperty(Yc.sgsʲs, j).ρa
    ᶠu₃ʲ = getproperty(Yf.sgsʲs, j).u₃
    ᶜρʲ = getproperty(ᶜρʲs, j)
    ᶜentr_vel_scaleʲ = getproperty(fields.ᶜentr_vel_scaleʲs, j)
    ᶜentr_nonvel_rateʲ = getproperty(fields.ᶜentr_nonvel_rateʲs, j)
    ᶜturb_entrʲ = getproperty(fields.ᶜturb_entrʲs, j)
    (ᶜsgsʲs, ᶜρ) = (Yc.sgsʲs, Yc.ρ)
    (;
        α_b, α_d, a_min, a_max, c_R, R_max, scale_height, nh_pressure, restoring_rate,
        sponge, turbconv_model,
    ) = consts
    FT = eltype(ᶜρ)
    (zero_FT, one_FT) = (zero(FT), one(FT))
    # Clamp a⁰ ∈ [1−a_max, 1] to guard out-of-range ρa during Newton.
    ᶜa⁰ = @. clamp(a⁰(ᶜsgsʲs, ᶜρʲs, turbconv_model), 1 - a_max, one_FT)
    ᶜa⁰_inv = @. one_FT / ᶜa⁰
    ᶜlinear_rate = @. u₃_linear_sink_rate(
        ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ, ᶜa⁰_inv,
    )
    ᶜquadratic_rate = @. u₃_quadratic_sink_rate(
        ᶜentr_vel_scaleʲ, draft_area(ᶜρaʲ, ᶜρʲ), ᶜa⁰, ᶜa⁰_inv,
        nh_pressure, α_d, scale_height, a_min, a_max, ᶜz, z_sfc, c_R, R_max,
    )
    ᶠu₃_data = @. ᶠu₃ʲ.components.data.:1
    # KE advection ∂(w²/2)/∂z: sign-based upwinding — from below for
    # upward flow (u₃ ≥ 0), from above for downward flow.
    ᶠKᵥʲ = @. lazy((adjoint(CT3(ᶠu₃ʲ)) * ᶠu₃ʲ) / 2)
    ᶜKE_grad = @. ᶜgradᵥ(ᶠKᵥʲ)
    ᶠKE_adv_b = @. ᶠbottom_bias(ᶜKE_grad)
    ᶠKE_adv_t = @. ᶠtop_bias(ᶜKE_grad)
    ᶠKE_adv_b_data = ᶠKE_adv_b.components.data.:1
    ᶠKE_adv_t_data = ᶠKE_adv_t.components.data.:1
    ᶠKE_adv_data =
        @. ifelse(ᶠu₃_data >= zero_FT, ᶠKE_adv_b_data, ᶠKE_adv_t_data)
    # RHS = buoyancy + KE advection + linear + quadratic damping.
    # Linear fixer: −min(u₃, 0) damps negative velocity at
    # `restoring_rate`.
    # Patankar barrier lives only in the Jacobian (virtual drag
    # −B/max(u₃, w_floor Δz) when B < 0, including u₃ ≤ 0), keeping the
    # tendency physical.
    # Buoyancy against the reference density ρ + Δρ (`ᶜρ_ref_excess`,
    # frozen at its last explicit update), as in `ᶜρ_diffʲs`.
    ᶠbuoyancy = @. -(1 - α_b) *
       ᶠinterp((ᶜρʲ - ᶜρ - ᶜρ_ref_excess) / ᶜρʲ) *
       ᶠgradᵥ_ᶜΦ.components.data.:1
    ᶠtend = @. (
        ᶠbuoyancy -
        ᶠKE_adv_data -
        ᶠinterp(ᶜlinear_rate) * ᶠu₃_data -
        ᶠinterp(ᶜquadratic_rate) / ᶠdz * ᶠu₃_data * abs(ᶠu₃_data) -
        restoring_rate * min(ᶠu₃_data, zero_FT)
    )
    if !isempty(sponge)
        (sponge_model, zmax) = sponge
        @. ᶠtend -= β_rayleigh_u₃(sponge_model, ᶠz, zmax) * ᶠu₃_data
    end
    # cache_imp! imposes the impenetrable u₃ (u³ = 0) on both boundary faces before every
    # Newton residual evaluation (set_boundary_velocities!).
    # `initialize_implicit_stage_problem!` imposes it on the guess. Zero the boundary face
    # tendencies here so the Newton residual is zero there.
    ᶠset_zero_bc = Operators.SetBoundaryOperator(
        bottom = Operators.SetValue(zero_FT),
        top = Operators.SetValue(zero_FT),
    )
    @. ᶠu₃ₜʲ = C3(ᶠset_zero_bc(ᶠtend))
    return nothing
end

"""
    sgs_ρa_implicit_tendency!(Yₜ, Y, p, t, turbconv_model)

Accumulate the updraft area-weighted density `ρa` ODE right-hand side into
`Yₜ.c.sgsʲs.:(j).ρa`.

For `PrognosticEDMFX`, evaluates the upwind mass-flux divergence (with the
mass-flux-divergence detrainment prefactor), the net entrainment minus detrainment, the
microphysics mass source, and the volumetric surface mass-flux source at the current Newton
iterate `Y`. Because `implicit_tendency!` zeros `Yₜ` before it assigns this tendency (in
`implicit_u₃_and_updraft_tendency!`), the assignment only discards the `ρa` tendency of
0-moment microphysics. The microphysics mass source here replaces that tendency.

For all other `turbconv_model` subtypes this is a no-op. Mutates `Yₜ` and
returns `nothing`.
"""
sgs_ρa_implicit_tendency!(Yₜ, Y, p, t, _) = nothing

function sgs_ρa_implicit_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model::PrognosticEDMFX,
)
    (fields, consts) = sgs_ρa_inputs(Yₜ, Y, p, turbconv_model)
    DataLayouts.foreach_column(fields) do fields
        unrolled_foreach(StaticOneTo(n_mass_flux_subdomains(turbconv_model))) do j
            set_sgs_ρa_tendency!(fields, j, consts)
        end
    end
    return nothing
end

"""
    sgs_ρa_inputs(Yₜ, Y, p, turbconv_model)

The fields that `set_sgs_ρa_tendency!` reads and writes in a column loop, and its constants.
The fields are a named tuple of whole fields, which the loop indexes by draft.

The mass source rate `r_mass` of a draft depends on the microphysics. With non-equilibrium
microphysics, it is the sedimentation mass source rate (`updraft_sedimentation_rate!`,
written to `p.scratch.ᶜtemp_scalar_5`). With 0-moment microphysics, it is the cached
precipitation removal rate `dq_tot_dt`. Otherwise, it is an empty tuple (no source).
"""
function sgs_ρa_inputs(Yₜ, Y, p, turbconv_model)
    (; ᶜρ_diffʲs, ᶜρʲs, sfc_mass_flux_sourceʲs) = p.precomputed
    (; ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs) = p.precomputed
    turbconv_params = CAP.turbconv_params(p.params)
    consts = (;
        turbconv_params,
        a_max = CAP.max_area(turbconv_params),
        restoring_rate = updraft_restoring_rate(p),
        detr_buoy_coeff = CAP.detr_buoy_coeff(turbconv_params),
        entr_detr_buoy_inv_tau_max = CAP.entr_detr_buoy_inv_tau_max(turbconv_params),
        detr_massflux_vertdiv_coeff = CAP.detr_massflux_vertdiv_coeff(turbconv_params),
    )
    draft_indices = StaticOneTo(n_mass_flux_subdomains(turbconv_model))
    ᶜr_masses =
        if p.atmos.microphysics_model isa
           Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
            n_mass_flux_subdomains(turbconv_model) == 1 ||
                error("Updraft sedimentation supports a single updraft")
            ᶜmass_source_rate = p.scratch.ᶜtemp_scalar_5
            updraft_sedimentation_rate!(ᶜmass_source_rate, Y, p, 1, p.dtγ)
            (ᶜmass_source_rate,)
        elseif p.atmos.microphysics_model isa EquilibriumMicrophysics0M
            unrolled_map(j -> p.precomputed.ᶜmp_tendencyʲs.:($j).dq_tot_dt, draft_indices)
        else
            unrolled_map(Returns(()), draft_indices)
        end
    fields = (;
        Yₜc = Yₜ.c, Yc = Y.c, Yf = Y.f, ᶜρʲs, ᶜρ_diffʲs, ᶜentr_vel_scaleʲs,
        ᶜentr_nonvel_rateʲs, ᶜr_masses, sfc_mass_flux_sourceʲs,
        p.core.ᶠgradᵥ_ᶜΦ, ᶜdz = Fields.Δz_field(axes(Y.c)),
    )
    return (fields, consts)
end

"""
    set_sgs_ρa_tendency!(fields, j, consts)

Assign the `ρa` tendency of draft `j` in one column of a fused loop, with the
fields and constants of `sgs_ρa_inputs`.
"""
@inline function set_sgs_ρa_tendency!(fields, j, consts)
    (; Yₜc, Yc, Yf, ᶜρʲs, ᶜρ_diffʲs, ᶠgradᵥ_ᶜΦ, ᶜdz) = fields
    ᶜρaₜʲ = getproperty(Yₜc.sgsʲs, j).ρa
    ᶜρaʲ = getproperty(Yc.sgsʲs, j).ρa
    ᶜρʲ = getproperty(ᶜρʲs, j)
    ᶜρ_diffʲ = getproperty(ᶜρ_diffʲs, j)
    ᶜentr_vel_scaleʲ = getproperty(fields.ᶜentr_vel_scaleʲs, j)
    ᶜentr_nonvel_rateʲ = getproperty(fields.ᶜentr_nonvel_rateʲs, j)
    ᶜr_mass_column = fields.ᶜr_masses[j]
    mass_flux_source = getproperty(fields.sfc_mass_flux_sourceʲs, j)
    ᶠu₃ʲ = getproperty(Yf.sgsʲs, j).u₃
    (ᶜuₕ, ᶜρ) = (Yc.uₕ, Yc.ρ)
    (;
        turbconv_params, a_max, restoring_rate, detr_buoy_coeff,
        entr_detr_buoy_inv_tau_max, detr_massflux_vertdiv_coeff,
    ) = consts
    FT = eltype(ᶜρ)
    (zero_FT, one_FT) = (zero(FT), one(FT))
    ᶜr_massʲ = ᶜr_mass_column === () ? zero_FT : ᶜr_mass_column
    ᶠlg = Fields.local_geometry_field(axes(ᶠu₃ʲ))
    # Physical vertical velocity of the updraft, from its covariant
    # component.
    ᶠw = @. get_physical_w(ᶠu₃ʲ, ᶠlg)
    # Draft area and area limiters evaluated at the current iterate.
    ᶜaʲ = @. draft_area(ᶜρaʲ, ᶜρʲ)
    ᶜlower_limiter_factor =
        @. lower_area_limiter_factor(ᶜaʲ, turbconv_params)
    ᶜupper_limiter_factor =
        @. upper_area_limiter_factor(ᶜaʲ, turbconv_params)
    # First-order upwind ρa flux (CT3 face field), which carries the non-negative part of ρa
    # (`updraft_ρa_fluxes`). The upward part of the draft's vertical velocity (from below)
    # and the horizontal wind's component across sloping levels are upwinded separately.
    ᶠuₕ³ = compute_ᶠuₕ³(ᶜuₕ, ᶜρ)
    ᶠρa_flux = updraft_ρa_flux(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)
    # Mass-flux-divergence detrainment prefactor: applied when the
    # flux is convergent (divergence < 0).  At the area limit
    # (upper_limiter → 0) all converging mass is detrained.
    ᶜone_minus_prefactor = @. ρa_mass_flux_detr_prefactor(
        ᶜadvdivᵥ(ᶠρa_flux), ᶜupper_limiter_factor, ᶜlower_limiter_factor,
        detr_massflux_vertdiv_coeff,
    )
    # Buoyancy-driven detrainment rate (negative buoyancy detrain).
    ᶜbuoy_inv_time_scale = @. ᶜinterp(
        detr_buoy_inv_time_scale(
            ᶠw,
            vertical_buoyancy_acceleration(
                ᶠinterp(ᶜρ_diffʲ),
                ᶠgradᵥ_ᶜΦ,
                ᶠlg,
            ),
            entr_detr_buoy_inv_tau_max,
        ),
    )
    # (ε − δ) without the mass-flux-divergence detrainment piece.
    ᶜexplicit_entr_minus_detr = @. ρa_net_entr_detr_rate(
        ᶜentr_vel_scaleʲ, ᶜinterp(ᶠw), ᶜentr_nonvel_rateʲ,
        ᶜlower_limiter_factor, detr_buoy_coeff, ᶜbuoy_inv_time_scale,
    )
    # Volumetric surface mass-flux source (non-zero at first cell only).
    ᶜone_first_cell =
        Operators.SetBoundaryOperator(
            bottom = Operators.SetValue(one_FT),
        )
    ᶜsource = @. ᶜone_first_cell(zero_FT * ᶜdz) * mass_flux_source
    # ρa ODE RHS: (ε−δ)·ρa + r_mass·ρa − prefactor·∇·(ρaʲ·u₃) + source.
    @. ᶜρaₜʲ =
        (ᶜexplicit_entr_minus_detr + ᶜr_massʲ) * ᶜρaʲ -
        ᶜone_minus_prefactor * ᶜadvdivᵥ(ᶠρa_flux) +
        ᶜsource
    # Bounds restoring: drag back to [0, ρʲ·a_max] when outside, at
    # `restoring_rate`. Not entrainment/detrainment — a numerical
    # stabilizer analogous to the negative-velocity drag on u₃.
    @. ᶜρaₜʲ -= restoring_rate * ρa_bounds_restoring_rate(ᶜρaʲ, ᶜρʲ, a_max)
    return nothing
end

"""
    implicit_u₃_and_updraft_tendency!(Yₜ, Y, p, t, turbconv_model)

Add the grid-mean `u₃` tendency of `implicit_vertical_advection_tendency!`
(`implicit_u₃_tendency!`) in one column loop. For `PrognosticEDMFX`, the same loop assigns
the updraft `u₃` and `ρa` tendencies of `sgs_u₃_implicit_tendency!` and
`sgs_ρa_implicit_tendency!`. With non-equilibrium microphysics, the column loops of
`updraft_sedimentation_rate!` run before this loop. Called from `implicit_tendency!` after
the microphysics tendencies, since the `ρa` tendency is assigned. Returns `nothing`.
"""
implicit_u₃_and_updraft_tendency!(Yₜ, Y, p, t, _) = implicit_u₃_tendency!(Yₜ, Y, p)

function implicit_u₃_and_updraft_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model::PrognosticEDMFX,
)
    (u₃_fields, u₃_consts) = implicit_u₃_inputs(Yₜ, Y, p)
    (u₃ʲ_fields, u₃ʲ_consts) = sgs_u₃_inputs(Yₜ, Y, p, turbconv_model)
    (ρa_fields, ρa_consts) = sgs_ρa_inputs(Yₜ, Y, p, turbconv_model)
    # The inputs share fields, which the loop takes once.
    DataLayouts.foreach_column(
        merge(u₃_fields, u₃ʲ_fields, ρa_fields);
        maxregs = Val(40),
    ) do fields
        add_implicit_u₃_tendency!(fields, u₃_consts)
        unrolled_foreach(StaticOneTo(n_mass_flux_subdomains(turbconv_model))) do j
            @inline
            set_sgs_u₃_tendency!(fields, j, u₃ʲ_consts)
            set_sgs_ρa_tendency!(fields, j, ρa_consts)
        end
    end
    return nothing
end

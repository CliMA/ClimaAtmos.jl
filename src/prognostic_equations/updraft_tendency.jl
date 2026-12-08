#####
##### Implicit tendencies of the updraft vertical velocity and area
#####

"""
    u₃_linear_sink_rate(entr_nonvel_rate, turb_entr, a⁰_inv)

Rate [1/s] of the linear sink of the updraft vertical velocity in the single-draft
(`N = 1`) path from the velocity-independent entrainment rates,
`(entr_nonvel_rate + turb_entr) / a⁰`, where `1/a⁰` eliminates the environment
velocity via `w⁰ − w ≈ −w / a⁰`. Shared by `sgs_u₃_implicit_tendency!`,
`predict_sgs_u₃!`, and `update_sgs_u₃_and_ρa_jacobian!` when `N = 1`.
"""
@inline u₃_linear_sink_rate(entr_nonvel_rate, turb_entr, a⁰_inv) =
    (entr_nonvel_rate + turb_entr) * a⁰_inv

"""
    u₃_quadratic_sink_rate(
        entr_vel_scale, aʲ, a⁰, a⁰_inv, nh_pressure, α_d, scale_height, a_min, a_max,
        z, z_sfc, c_R, R_max,
    )

Coefficient [1/m] of the quadratic sink `w |w|` of the updraft vertical velocity
in the single-draft (`N = 1`) path: the velocity-proportional entrainment
`entr_vel_scale / a⁰²` plus, when `nh_pressure` is set, the form drag
`pressure_drag_coefficient(...) / a⁰`, whose updraft radius has the
height-growing floor of `plume_radius` at height `z` above the surface height
`z_sfc`. Shared by `sgs_u₃_implicit_tendency!`, `predict_sgs_u₃!`, and
`update_sgs_u₃_and_ρa_jacobian!` when `N = 1`.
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
    _ρa_joint_bounds_restoring_rate(ρaʲ, ρʲ, a_tot, ρa_tot, ρ, a_max)
    _∂ρa_joint_bounds_restoring_rate_∂ρa(ρaʲ, ρʲ, a_tot, ρa_tot, ρ, a_max)

The bounds-restoring term of draft `j` with several drafts, which relaxes the
draft area into the joint bounds `Σₖ aᵏ ≤ a_max` and `Σₖ ρaᵏ ≤ ρ a_max`:
`min(ρaʲ, 0) + max(ρaʲ, 0) e`, where `e = max(e_a, e_m)` is the larger of the
excess fractions `e_a = max(a_tot - a_max, 0) / a_tot` and
`e_m = max(ρa_tot - ρ a_max, 0) / ρa_tot` of the totals `a_tot` and `ρa_tot` of
the non-negative draft areas and masses. Each draft above the bound thus gives
up its share of the excess.

The derivative is that of the term of draft `j` with respect to its own `ρaʲ`
(the Jacobian block is diagonal in the drafts): 1 where `ρaʲ ≤ 0` and, where
`ρaʲ > 0` and a bound is reached, `e_a + (aʲ / a_tot) (a_max / a_tot)` or
`e_m + (ρaʲ / ρa_tot) (ρ a_max / ρa_tot)` for the active bound, the larger of
the two where both are. On a bound, it is the draft's share `aʲ / a_tot` (or
`ρaʲ / ρa_tot`), nonzero for the same reason as the derivative of
`ρa_bounds_restoring_rate`; with one draft, it is 1 on and beyond the bound.
"""
@inline function _ρa_joint_bounds_restoring_rate(ρaʲ, ρʲ, a_tot, ρa_tot, ρ, a_max)
    FT = typeof(ρaʲ)
    zero_FT = zero(FT)
    ρa_pos = max(ρaʲ, zero_FT)
    ex_a = max(a_tot - a_max, zero_FT) / max(a_tot, floatmin(FT))
    ex_m = max(ρa_tot - max(ρ, zero_FT) * a_max, zero_FT) / max(ρa_tot, floatmin(FT))
    return min(ρaʲ, zero_FT) + ρa_pos * max(ex_a, ex_m)
end

@inline function _∂ρa_joint_bounds_restoring_rate_∂ρa(
    ρaʲ,
    ρʲ,
    a_tot,
    ρa_tot,
    ρ,
    a_max,
)
    FT = typeof(ρaʲ)
    zero_FT = zero(FT)
    one_FT = one(FT)
    ρa_pos = max(ρaʲ, zero_FT)
    ρa_max = max(ρ, zero_FT) * a_max
    a_tot_safe = max(a_tot, floatmin(FT))
    ρa_tot_safe = max(ρa_tot, floatmin(FT))
    ex_a = max(a_tot - a_max, zero_FT) / a_tot_safe
    ex_m = max(ρa_tot - ρa_max, zero_FT) / ρa_tot_safe
    ∂_a = ifelse(
        a_tot >= a_max,
        ex_a + draft_area(ρa_pos, ρʲ) / a_tot_safe * a_max / a_tot_safe,
        zero_FT,
    )
    ∂_m = ifelse(
        ρa_tot >= ρa_max,
        ex_m + ρa_pos / ρa_tot_safe * ρa_max / ρa_tot_safe,
        zero_FT,
    )
    ∂_excess = ifelse(ex_a > ex_m, ∂_a, ifelse(ex_m > ex_a, ∂_m, max(∂_a, ∂_m)))
    return ifelse(ρaʲ <= zero_FT, one_FT, ifelse(ρaʲ > zero_FT, ∂_excess, zero_FT))
end

"""
    sgs_u₃_implicit_tendency!(Yₜ, Y, p, t, turbconv_model)

Accumulate the SGS/updraft `u₃` ODE right-hand side into `Yₜ.f.sgsʲs.:(j).u₃`.

For `PrognosticEDMFX`, evaluates the buoyancy, entrainment damping, pressure
drag, and Rayleigh sponge terms at the current Newton iterate `Y`. Because
`implicit_tendency!` zeros `Yₜ` before calling this function, the assignment is
equivalent to accumulation. The tendency is assigned (not accumulated) so any
earlier updraft `u₃` contribution is discarded.

For all other `turbconv_model` subtypes this is a no-op. Mutates `Yₜ` and
returns `nothing`.
"""
sgs_u₃_implicit_tendency!(Yₜ, Y, p, t, _) = nothing

# The sum over the drafts k ≠ j of `ᶠinterp(max(aᵏ, 0)) u₃ᵏ`, as a lazy face
# field (zero with one draft).
@inline _other_drafts_u₃_num(
    ᶜsgsʲs,
    ᶠsgsʲs,
    ᶜρʲs,
    zero_FT,
    ::Val{J},
    ::StaticOneTo{1},
) where {J} =
    J == 1 ? (@inline @. lazy(zero_FT * ᶠsgsʲs.:(1).u₃.components.data.:1)) :
    (
        @inline @. lazy(
        ᶠinterp(max(zero_FT, draft_area(ᶜsgsʲs.:(1).ρa, ᶜρʲs.:(1)))) *
        ᶠsgsʲs.:(1).u₃.components.data.:1,
    )
    )

@inline function _other_drafts_u₃_num(
    ᶜsgsʲs,
    ᶠsgsʲs,
    ᶜρʲs,
    zero_FT,
    ::Val{J},
    ::StaticOneTo{K},
) where {J, K}
    if K == J
        return _other_drafts_u₃_num(
            ᶜsgsʲs, ᶠsgsʲs, ᶜρʲs, zero_FT, Val(J), StaticOneTo(K - 1),
        )
    end
    term = @inline @. lazy(
        ᶠinterp(max(zero_FT, draft_area(ᶜsgsʲs.:($$K).ρa, ᶜρʲs.:($$K)))) *
        ᶠsgsʲs.:($$K).u₃.components.data.:1,
    )
    if K == 2 && J == 1
        return term
    end
    prev = _other_drafts_u₃_num(
        ᶜsgsʲs, ᶠsgsʲs, ᶜρʲs, zero_FT, Val(J), StaticOneTo(K - 1),
    )
    return @inline @. lazy(prev + term)
end

"""
    _other_drafts_u₃_env(ᶜsgsʲs, ᶠsgsʲs, ᶜρʲs, ᶜa⁰, val_j, turbconv_model)

The part of the environment velocity from the drafts other than `j`,
`-Σₖ≠ⱼ aᵏ u₃ᵏ / a⁰` with the grid-mean velocity taken as zero, on faces, with
`ᶜa⁰` the clamped environment area. With the factor
`_draft_rel_vel_factor` `(a⁰ + aʲ) / a⁰` of draft `j`'s own velocity, the
relative velocity `γʲ u₃ʲ - ᶠu₃_other` is `u₃ʲ - u₃⁰` with the area-weighted
environment velocity `u₃⁰ = -Σₖ aᵏ u₃ᵏ / a⁰`. Zero with one draft.
"""
@inline function _other_drafts_u₃_env(
    ᶜsgsʲs,
    ᶠsgsʲs,
    ᶜρʲs,
    ᶜa⁰,
    ::Val{J},
    turbconv_model::PrognosticEDMFX{N},
) where {J, N}
    FT = eltype(ᶜa⁰)
    zero_FT = zero(FT)
    N == 1 && return zero_FT
    ᶠnum = _other_drafts_u₃_num(ᶜsgsʲs, ᶠsgsʲs, ᶜρʲs, zero_FT, Val(J), StaticOneTo(N))
    return @. -(ᶠnum) / ᶠinterp(ᶜa⁰)
end

@inline function _draft_rel_vel_factor(aʲ, a⁰, a⁰_inv, ::PrognosticEDMFX{N}) where {N}
    return N == 1 ? a⁰_inv : (a⁰ + aʲ) * a⁰_inv
end

function sgs_u₃_implicit_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model::PrognosticEDMFX,
)
    (; params) = p
    (; rayleigh_sponge) = p.atmos
    (; ᶜρʲs, ᶜρ_ref_excess) = p.precomputed
    (; ᶠgradᵥ_ᶜΦ) = p.core
    (;
        ᶜturb_entrʲs,
        ᶜentr_vel_scaleʲs,
        ᶜentr_nonvel_rateʲs,
    ) = p.precomputed
    FT = eltype(p.params)
    (zero_FT, one_FT) = (zero(FT), one(FT))

    turbconv_params = CAP.turbconv_params(params)
    α_b = CAP.pressure_normalmode_buoy_coeff1(turbconv_params)
    α_d_all = CAP.pressure_normalmode_drag_coeff(turbconv_params)
    a_min = CAP.min_area(turbconv_params)
    a_max = CAP.max_area(turbconv_params)
    c_R_all = CAP.pressure_drag_plume_radius_slope(turbconv_params)
    R_max_all = CAP.pressure_drag_plume_radius_max(turbconv_params)
    scale_height = CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params)
    nh_pressure = p.atmos.edmfx_model.nh_pressure
    ᶜz = Fields.coordinate_field(Y.c).z
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    # Rate [1/s] of the bounds-restoring terms: 1 s⁻¹, which the implicit solve
    # integrates stably, or 1/dt under `prescribed_flow`, where every
    # evaluation is explicit and forward Euler then removes the excess in one
    # step instead of overshooting.
    restoring_rate =
        p.atmos.prescribed_flow isa PrescribedFlow ? one_FT / p.dt : one_FT
    # Empty tuple when no sponge so that foreach_column gets a consistent type.
    (sponge, ᶠz) =
        isnothing(rayleigh_sponge) ? ((), ()) :
        (
            (rayleigh_sponge, Spaces.z_max(axes(Y.f))),
            Fields.coordinate_field(Y.f).z,
        )
    ᶠdz = Fields.Δz_field(axes(Y.f))
    n = n_mass_flux_subdomains(turbconv_model)

    foreach_draft(turbconv_model) do val_j
        j = _val_int(val_j)
        α_d = CAP.draft_param(α_d_all, j)
        c_R = CAP.draft_param(c_R_all, j)
        R_max = CAP.draft_param(R_max_all, j)
        rates = (
            _draft_field(ᶜentr_vel_scaleʲs, val_j),
            _draft_field(ᶜentr_nonvel_rateʲs, val_j),
            _draft_field(ᶜturb_entrʲs, val_j),
        )
        DataLayouts.foreach_column(
            _draft_field(Yₜ.f.sgsʲs, val_j).u₃,
            _draft_field(Y.c.sgsʲs, val_j).ρa,
            Y.c.sgsʲs,
            Y.f.sgsʲs,
            _draft_field(Y.f.sgsʲs, val_j).u₃,
            _draft_field(ᶜρʲs, val_j),
            ᶜρʲs,
            Y.c.ρ,
            ᶜρ_ref_excess,
            ᶠgradᵥ_ᶜΦ,
            ᶠdz,
            ᶠz,
            rates,
            ᶜz,
            z_sfc,
        ) do ᶠu₃ₜʲ, ᶜρaʲ, ᶜsgsʲs, ᶠsgsʲs, ᶠu₃ʲ, ᶜρʲ, ᶜρʲs, ᶜρ, ᶜρ_ref_excess,
        ᶠgradᵥ_ᶜΦ, ᶠdz, ᶠz, rates, ᶜz, z_sfc
            @inline
            (ᶜentr_vel_scaleʲ, ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ) = rates
            # Clamp a⁰ ∈ [1−a_max, 1] to guard out-of-range ρa during Newton.
            ᶜaʲ = @. draft_area(ᶜρaʲ, ᶜρʲ)
            ᶜa⁰ = @. clamp(a⁰(ᶜsgsʲs, ᶜρʲs, turbconv_model), 1 - a_max, one_FT)
            ᶜa⁰_inv = @. one_FT / ᶜa⁰
            ᶠu₃_data = @. ᶠu₃ʲ.components.data.:1
            # KE advection ∂(w²/2)/∂z: sign-based upwinding — from below for
            # upward flow (u₃ ≥ 0), from above for downward flow.
            ᶠKᵥʲ = @inline @. lazy((adjoint(CT3(ᶠu₃ʲ)) * ᶠu₃ʲ) / 2)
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
            ᶠtend = if turbconv_model isa PrognosticEDMFX{1}
                ᶜlinear_rate = @. u₃_linear_sink_rate(
                    ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ, ᶜa⁰_inv,
                )
                ᶜquadratic_rate = @. u₃_quadratic_sink_rate(
                    ᶜentr_vel_scaleʲ, ᶜaʲ, ᶜa⁰, ᶜa⁰_inv,
                    nh_pressure, α_d, scale_height, a_min, a_max, ᶜz, z_sfc, c_R,
                    R_max,
                )
                @. (
                    ᶠbuoyancy -
                    ᶠKE_adv_data -
                    ᶠinterp(ᶜlinear_rate) * ᶠu₃_data -
                    ᶠinterp(ᶜquadratic_rate) / ᶠdz * ᶠu₃_data * abs(ᶠu₃_data) -
                    restoring_rate * min(ᶠu₃_data, zero_FT)
                )
            else
                ᶜγʲ = @. _draft_rel_vel_factor(ᶜaʲ, ᶜa⁰, ᶜa⁰_inv, turbconv_model)
                ᶜlinear_base = @. ᶜentr_nonvel_rateʲ + ᶜturb_entrʲ
                ᶜdrag_coeff = @. ifelse(
                    nh_pressure,
                    pressure_drag_coefficient(
                        α_d, scale_height, ᶜaʲ, ᶜa⁰, a_min, a_max, ᶜz, z_sfc, c_R,
                        R_max,
                    ),
                    zero_FT,
                )
                ᶜquad_base = @. ᶜentr_vel_scaleʲ + ᶜa⁰ * ᶜdrag_coeff
                ᶠu₃_other = _other_drafts_u₃_env(
                    ᶜsgsʲs, ᶠsgsʲs, ᶜρʲs, ᶜa⁰, val_j, turbconv_model,
                )
                ᶠu₃_rel = @. ᶠinterp(ᶜγʲ) * ᶠu₃_data - ᶠu₃_other
                @. (
                    ᶠbuoyancy -
                    ᶠKE_adv_data -
                    ᶠinterp(ᶜlinear_base) * ᶠu₃_rel -
                    ᶠinterp(ᶜquad_base) / ᶠdz * ᶠu₃_rel * abs(ᶠu₃_rel) -
                    restoring_rate * min(ᶠu₃_data, zero_FT)
                )
            end
            if !isempty(sponge)
                (sponge_model, zmax) = sponge
                @. ᶠtend -= β_rayleigh_u₃(sponge_model, ᶠz, zmax) * ᶠu₃_data
            end
            # cache_imp! imposes the impenetrable u₃ (u³ = 0) on both boundary
            # faces before every Newton residual evaluation
            # (set_velocity_at_surface! / set_velocity_at_top!), and
            # `initialize_implicit_stage_problem!` imposes it on the guess.
            # Zero the boundary face tendencies here so the Newton residual is zero there.
            ᶠset_zero_bc = Operators.SetBoundaryOperator(
                bottom = Operators.SetValue(zero_FT),
                top = Operators.SetValue(zero_FT),
            )
            @. ᶠu₃ₜʲ = C3(ᶠset_zero_bc(ᶠtend))
        end
    end
    return nothing
end

"""
    sgs_ρa_implicit_tendency!(Yₜ, Y, p, t, turbconv_model)

Accumulate the updraft area-weighted density `ρa` ODE right-hand side into
`Yₜ.c.sgsʲs.:(j).ρa`.

For `PrognosticEDMFX`, evaluates the upwind mass-flux divergence (with the
mass-flux-divergence detrainment prefactor), the net entrainment minus
detrainment, the microphysics mass source, and the volumetric surface mass-flux
source at the current Newton iterate `Y`. Because `implicit_tendency!` zeros
`Yₜ` before calling this function, the assignment is equivalent to accumulation.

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
    (; ᶜρ_diffʲs, ᶜρʲs) = p.precomputed
    (; ᶠgradᵥ_ᶜΦ) = p.core
    (; ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs) = p.precomputed
    FT = eltype(p.params)
    (zero_FT, one_FT) = (zero(FT), one(FT))

    turbconv_params = CAP.turbconv_params(p.params)
    ᶜdz = Fields.Δz_field(axes(Y.c))
    a_max = CAP.max_area(turbconv_params)
    # Rate [1/s] of the bounds-restoring terms: 1 s⁻¹, which the implicit solve
    # integrates stably, or 1/dt under `prescribed_flow`, where every
    # evaluation is explicit and forward Euler then removes the excess in one
    # step instead of overshooting.
    restoring_rate =
        p.atmos.prescribed_flow isa PrescribedFlow ? one_FT / p.dt : one_FT
    detr_buoy_coeff = CAP.detr_buoy_coeff(turbconv_params)
    entr_detr_buoy_inv_tau_max = CAP.entr_detr_buoy_inv_tau_max(turbconv_params)
    detr_massflux_vertdiv_coeff =
        CAP.detr_massflux_vertdiv_coeff(turbconv_params)

    nonequilibrium_mp =
        p.atmos.microphysics_model isa
        Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
    implicit_0m_mp =
        p.atmos.microphysics_model isa EquilibriumMicrophysics0M
    dtγ = p.dtγ

    ᶜmass_source_rate = p.scratch.ᶜtemp_scalar_5
    n = n_mass_flux_subdomains(turbconv_model)
    val_n = Val(n)

    foreach_draft(turbconv_model) do val_j
        nonequilibrium_mp &&
            updraft_sedimentation_rate!(ᶜmass_source_rate, Y, p, val_j, dtγ)
        ᶜr_mass =
            nonequilibrium_mp ? ᶜmass_source_rate :
            implicit_0m_mp ? _draft_field(p.precomputed.ᶜmp_tendencyʲs, val_j).dq_tot_dt :
            ()
        rates = (
            _draft_field(ᶜentr_vel_scaleʲs, val_j),
            _draft_field(ᶜentr_nonvel_rateʲs, val_j),
        )
        sgs_joint =
            turbconv_model isa PrognosticEDMFX{1} ? () : (Y.c.sgsʲs, ᶜρʲs)
        DataLayouts.foreach_column(
            _draft_field(Yₜ.c.sgsʲs, val_j).ρa,
            _draft_field(Y.c.sgsʲs, val_j).ρa,
            _draft_field(ᶜρʲs, val_j),
            _draft_field(ᶜρ_diffʲs, val_j),
            rates,
            ᶜr_mass,
            _draft_field(p.precomputed.sfc_mass_flux_sourceʲs, val_j),
            ᶠgradᵥ_ᶜΦ,
            ᶜdz,
            _draft_field(Y.f.sgsʲs, val_j).u₃,
            Y.c.uₕ,
            Y.c.ρ,
            sgs_joint,
        ) do ᶜρaₜʲ, ᶜρaʲ, ᶜρʲ, ᶜρ_diffʲ, rates, ᶜr_mass_column,
        mass_flux_source, ᶠgradᵥ_ᶜΦ, ᶜdz, ᶠu₃ʲ, ᶜuₕ, ᶜρ, sgs_joint
            @inline
            (ᶜentr_vel_scaleʲ, ᶜentr_nonvel_rateʲ) = rates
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
            # First-order upwind ρa flux (CT3 face field), with the upward
            # part of the draft's vertical velocity (from below) and the
            # horizontal wind's component across sloping levels upwinded
            # separately, carrying the non-negative part of ρa
            # (`updraft_ρa_fluxes`).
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
            # Bounds restoring: drag back to [0, ρʲ·a_max] (and jointly back to
            # Σ aʲ ≤ a_max, Σ ρaʲ ≤ ρ·a_max for n ≥ 2) when outside, at
            # `restoring_rate`. Not entrainment/detrainment — a numerical
            # stabilizer analogous to the negative-velocity drag on u₃.
            if turbconv_model isa PrognosticEDMFX{1}
                @. ᶜρaₜʲ -=
                    restoring_rate * ρa_bounds_restoring_rate(ᶜρaʲ, ᶜρʲ, a_max)
            else
                (ᶜsgsʲs, ᶜρʲs_col) = sgs_joint
                ᶜa_tot = _col_total_pos_draft_area(ᶜsgsʲs, ᶜρʲs_col, val_n)
                ᶜρa_tot = _col_total_pos_draft_ρa(ᶜsgsʲs, val_n)
                @. ᶜρaₜʲ -=
                    restoring_rate * _ρa_joint_bounds_restoring_rate(
                        ᶜρaʲ, ᶜρʲ, ᶜa_tot, ᶜρa_tot, ᶜρ, a_max,
                    )
            end
        end
    end
    return nothing
end

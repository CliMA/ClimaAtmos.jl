# Divergence `(F1_{k+1/2} - F1_{k-1/2}) / J_k` of the draft mass flux with
# `_draft_face_conductance` and the full contravariant `u³¹`, zero through the
# surface and the top, matching the `ρa¹` solve in `edmf_updraft_dynamics.jl`.
@inline function _draft_mass_flux_divergence(
    ᶠu31_fv,
    ᶠuh3_fv,
    ᶠlg_fv,
    ᶜρa1_fv,
    ᶜρ1_fv,
    ᶜJ_fv,
    k::Int,
    nz::Int,
)
    FT = eltype(ᶜJ_fv)
    ε = eps(FT)
    @inbounds begin
        J_k = ᶜJ_fv[k]
        ρ1_k = max(ᶜρ1_fv[k], ε)
        mf_top = if k < nz
            u3_cont = _draft_face_u3_contravariant(
                ᶠuh3_fv[k + 1], ᶠlg_fv[k + 1], _c3_scalar(ᶠu31_fv[k + 1]),
            )
            c_top = _draft_face_conductance(
                u3_cont, ρ1_k, max(ᶜρ1_fv[k + 1], ε), J_k, ᶜJ_fv[k + 1],
            )
            c_top * ifelse(c_top >= zero(FT), ᶜρa1_fv[k], ᶜρa1_fv[k + 1])
        else
            zero(FT)
        end
        mf_bot = if k > 1
            u3_cont = _draft_face_u3_contravariant(
                ᶠuh3_fv[k], ᶠlg_fv[k], _c3_scalar(ᶠu31_fv[k]),
            )
            c_bot = _draft_face_conductance(
                u3_cont, max(ᶜρ1_fv[k - 1], ε), ρ1_k, ᶜJ_fv[k - 1], J_k,
            )
            c_bot * ifelse(c_bot >= zero(FT), ᶜρa1_fv[k - 1], ᶜρa1_fv[k])
        else
            zero(FT)
        end
    end
    return (mf_top - mf_bot) / J_k
end

"""
    TKEColumnSweep{HasEDMF, TurbParams, DetrModel, FT}

Column sweep of the backward-Euler step of the TKE equation: vertical
diffusion with `ρ ᶠK_u`, the surface TKE flux, shear and buoyancy production,
and, as linearized sinks on the diagonal, dissipation and buoyancy
destruction. With `HasEDMF`, the pressure drag work and the detrainment of
updraft kinetic energy add to the production. The sweep keeps `ρtke ≥ 0`.

# Fields

  - `turbconv_params`: turbulence and convection parameter set
  - `detr_model`: detrainment closure
  - `c_d`: TKE dissipation coefficient
  - `α_d`: drag coefficient of the nonhydrostatic pressure closure
  - `c_R`, `R_max`: slope and maximum of the plume radius of the pressure drag
  - `scale_height`: reference pressure scale height [m]
  - `a_min`, `a_max`: bounds of the updraft area fraction
  - `entr_detr_buoy_inv_tau_max`: upper bound of the inverse buoyancy
    timescale of the detrainment closure [1/s]
  - `Δt`: (sub)step [s]
  - `has_nh_drag`: the pressure drag work produces TKE
  - `has_diff`: TKE diffuses, dissipates, and takes up the surface flux
"""
struct TKEColumnSweep{HasEDMF, TurbParams, DetrModel, FT} <: ColumnSweep
    turbconv_params::TurbParams
    detr_model::DetrModel
    c_d::FT
    α_d::FT
    c_R::FT
    R_max::FT
    scale_height::FT
    a_min::FT
    a_max::FT
    entr_detr_buoy_inv_tau_max::FT
    Δt::FT
    has_nh_drag::Bool
    has_diff::Bool
end

@inline function (sw::TKEColumnSweep{HasEDMF})(
    Yc_col,
    Yf_col,
    geom_col,
    tke_pre_col,
    edmf_col,
    sfc_col,
) where {HasEDMF}
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    ε = eps(FT)
    # TKE denominator floor [m² s⁻²] for stabilizing buoyancy sink Patankar term.
    ε_tke = FT(1e-6)

    ᶜρ_fv = Yc_col.ρ
    ᶜρtke_fv = Yc_col.ρtke
    ᶜJ_fv = geom_col.ᶜJ
    ᶜz_fv = geom_col.ᶜz
    z_sfc_val = @inbounds geom_col.z_sfc[]
    ᶠlg_fv = geom_col.ᶠlg
    ᶜlg_fv = geom_col.ᶜlg
    ᶠK_u_fv = tke_pre_col.ᶠK_u
    ᶠK_h_fv = tke_pre_col.ᶠK_h
    ᶠbg_fv = tke_pre_col.ᶠbuoygrad
    ᶜl_mix_fv = tke_pre_col.ᶜl_mix
    ᶜshear_fv = tke_pre_col.ᶜshear_prod
    ρtke_flux_c3 = @inbounds sfc_col.ρtke_flux[]

    ᶜρa1_fv = HasEDMF ? Yc_col.sgsʲs.:(1).ρa : ᶜρ_fv
    ᶜρ1_fv = HasEDMF ? edmf_col.ᶜρ1 : ᶜρ_fv
    ᶜu1_fv = HasEDMF ? edmf_col.ᶜu1 : ᶜρ_fv
    ᶜu0_fv = HasEDMF ? edmf_col.ᶜu0 : ᶜρ_fv
    ᶠu31_fv = HasEDMF ? Yf_col.sgsʲs.:(1).u₃ : ᶠK_u_fv
    ᶜρ_diff1_fv = HasEDMF ? edmf_col.ᶜρ_diff1 : ᶜρ_fv
    ᶠgradΦ_fv = HasEDMF ? geom_col.ᶠgradᵥ_ᶜΦ : ᶠK_u_fv
    ᶠuh3_fv = HasEDMF ? geom_col.ᶠuₕ³ : ᶠK_u_fv

    upper_fv = column_buffer(FT, ᶜρ_fv)
    rhs_fv = column_buffer(FT, ᶜρ_fv)

    nz = column_length(Yc_col.ρ)

    @inbounds begin
        sfc_tke_rhs = if sw.has_diff
            sfc_factor = surface_c3_flux_factor(ᶠlg_fv[1])
            Δt * sfc_factor * max(zero(FT), _c3_scalar(ρtke_flux_c3))
        else
            zero(FT)
        end
        bg_bot = ᶠbg_fv[1]
        K_h_bot = ᶠK_h_fv[1]
        P_buoy_bot = K_h_bot * max(zero(FT), -bg_bot)
        D_buoy_bot = K_h_bot * max(zero(FT), bg_bot)

        G_bot = zero(FT)
        upper_prev = zero(FT)
        rhs_prev = zero(FT)
        bit_prev = zero(FT)
        bit_prev_valid = false

        for k in 1:nz
            J_k = ᶜJ_fv[k]
            ρ_k = ᶜρ_fv[k]
            ρtke_k = max(zero(FT), ᶜρtke_fv[k])
            tke_k = ρtke_k / max(ρ_k, ε)

            G_top = if sw.has_diff && k < nz
                ρ_top = (ρ_k + ᶜρ_fv[k + 1]) / 2
                vertical_face_conductance(ᶠlg_fv[k + 1], ρ_top * ᶠK_u_fv[k + 1])
            else
                zero(FT)
            end

            # An unstable buoyancy gradient (`bg < 0`) produces TKE on the
            # right-hand side; a stable one (`bg > 0`) destroys it through a
            # Patankar sink on the diagonal.
            bg_top = ᶠbg_fv[k + 1]
            K_h_top = ᶠK_h_fv[k + 1]
            P_buoy_top = K_h_top * max(zero(FT), -bg_top)
            D_buoy_top = K_h_top * max(zero(FT), bg_top)
            P_buoy = FT(0.5) * ρ_k * (P_buoy_top + P_buoy_bot)
            D_buoy = FT(0.5) * ρ_k * (D_buoy_top + D_buoy_bot)
            P_buoy_bot = P_buoy_top
            D_buoy_bot = D_buoy_top

            # 1 m lower bound [m] on mixing length avoids singular surface
            # dissipation.
            l_safe = max(ᶜl_mix_fv[k], one(FT))
            # D_diss / tke = c_d * ρ * √tke / max(l_mix, 1)
            sink_diss = sw.has_diff ? sw.c_d * ρ_k * sqrt(tke_k) / l_safe : zero(FT)
            sink_buoy = D_buoy / max(tke_k, ε_tke)
            sink_coeff = sink_diss + sink_buoy

            diag_k = J_k * ρ_k + Δt * (G_top + G_bot) + Δt * J_k * sink_coeff
            prod_k = ρ_k * max(zero(FT), ᶜshear_fv[k]) + P_buoy

            if HasEDMF
                ρa1_k = ᶜρa1_fv[k]
                if ρa1_k > zero(FT)
                    ρ1_k = max(ᶜρ1_fv[k], ε)
                    a1_k = draft_area(ρa1_k, ρ1_k)
                    a0_k = max(zero(FT), one(FT) - a1_k)
                    Δw_k = get_physical_w(ᶜu1_fv[k] - ᶜu0_fv[k], ᶜlg_fv[k])

                    if sw.has_nh_drag
                        drag_coeff = pressure_drag_coefficient(
                            sw.α_d,
                            sw.scale_height,
                            a1_k,
                            a0_k,
                            sw.a_min,
                            sw.a_max,
                            ᶜz_fv[k],
                            z_sfc_val,
                            sw.c_R,
                            sw.R_max,
                        )
                        prod_k += ρa1_k * a0_k * drag_coeff * abs(Δw_k)^3
                    end

                    bit_top = if k < nz
                        w_f_top = get_physical_w(ᶠu31_fv[k + 1], ᶠlg_fv[k + 1])
                        vb_top = vertical_buoyancy_acceleration(
                            (ᶜρ_diff1_fv[k] + ᶜρ_diff1_fv[k + 1]) / 2,
                            ᶠgradΦ_fv[k + 1],
                            ᶠlg_fv[k + 1],
                        )
                        detr_buoy_inv_time_scale(
                            w_f_top, vb_top, sw.entr_detr_buoy_inv_tau_max,
                        )
                    else
                        zero(FT)
                    end
                    bit_bot = if k > 1
                        if bit_prev_valid
                            bit_prev
                        else
                            w_f_bot = get_physical_w(ᶠu31_fv[k], ᶠlg_fv[k])
                            vb_bot = vertical_buoyancy_acceleration(
                                (ᶜρ_diff1_fv[k - 1] + ᶜρ_diff1_fv[k]) / 2,
                                ᶠgradΦ_fv[k],
                                ᶠlg_fv[k],
                            )
                            detr_buoy_inv_time_scale(
                                w_f_bot, vb_bot, sw.entr_detr_buoy_inv_tau_max,
                            )
                        end
                    else
                        zero(FT)
                    end
                    bit_prev = bit_top
                    bit_prev_valid = true
                    bit_k = FT(0.5) * (bit_top + bit_bot)
                    div_mf = _draft_mass_flux_divergence(
                        ᶠu31_fv, ᶠuh3_fv, ᶠlg_fv, ᶜρa1_fv, ᶜρ1_fv, ᶜJ_fv, k, nz,
                    )
                    detr_k = compute_detrainment(
                        sw.turbconv_params,
                        a1_k,
                        ρa1_k,
                        bit_k,
                        div_mf,
                        sw.detr_model,
                    )
                    prod_k += FT(0.5) * max(zero(FT), detr_k) * ρa1_k * (Δw_k * Δw_k)
                else
                    bit_prev_valid = false
                end
            end

            rhs_k = J_k * ρtke_k + Δt * J_k * prod_k
            if k == 1
                rhs_k += sfc_tke_rhs
            end

            # Forward elimination of the row; the matrix depends on the state
            # of the cell, so the sweep eliminates while it assembles.
            l_k = -Δt * G_bot
            w, upper_prev = thomas_pivot(diag_k, -Δt * G_top, l_k, upper_prev)
            rhs_prev = (rhs_k - l_k * rhs_prev) * w
            upper_fv[k] = upper_prev
            rhs_fv[k] = rhs_prev
            G_bot = G_top
        end

        x_next = rhs_prev
        ᶜρtke_fv[nz] = ᶜρ_fv[nz] * max(zero(FT), x_next)
        for k′ in 1:(nz - 1)
            k = nz - k′
            x_next = rhs_fv[k] - upper_fv[k] * x_next
            ᶜρtke_fv[k] = ᶜρ_fv[k] * max(zero(FT), x_next)
        end
    end

    return nothing
end

"""
    step_prognostic_tke!(Y, p, Δt; refresh_diffusivities = true)

Implicit tridiagonal diffusion of `ρtke` (`K_u`) with Patankar-linearized sinks
(dissipation and buoyancy destruction in stable stratification) over the
realized `Δt`. The right-hand side has the shear production, the buoyancy
production in unstable stratification, the surface flux, and, with EDMF, the
updraft drag and detrainment production. When `refresh_diffusivities` is
`true`, refresh `ᶠK_h` and `ᶠK_u` from `tke^{n+1}` via
`set_face_diffusivities!`.
"""
function step_prognostic_tke!(Y, p, Δt; refresh_diffusivities::Bool = true)
    MatrixFields.has_field(Y, @name(c.ρtke)) || return nothing

    FT = Spaces.undertype(axes(Y.c))
    Δt_FT = FT(Δt)
    Δt_FT <= zero(FT) && return nothing
    turbconv_model = p.atmos.turbconv_model
    turbconv_params = CAP.turbconv_params(p.params)

    n_drafts =
        turbconv_model isa PrognosticEDMFX ?
        n_mass_flux_subdomains(turbconv_model) : 0
    has_edmf = n_drafts > 0
    !has_edmf || n_drafts == 1 || error("step_prognostic_tke! supports a single updraft")

    # Precompute cell-center shear production (interpolated from faces) from
    # updated horizontal velocity, so shear production stays bounded by
    # dissipated mean kinetic energy.
    ᶜshear_prod = p.scratch.ᶜtemp_scalar
    ᶜu_cur = p.scratch.ᶜtemp_UVW
    @. ᶜu_cur = Geometry.UVWVector(Y.c.uₕ) + Geometry.UVWVector(ᶜinterp(Y.f.u₃))
    ᶠstrain_rate = compute_strain_rate_face_vertical(ᶜu_cur)
    @. ᶜshear_prod = ᶜinterp(
        2 * p.precomputed.ᶠK_u * vertical_shear_norm_sqr(ᶠstrain_rate),
    )

    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶜJ = ᶜlg.J
    ᶜz = Fields.coordinate_field(Y.c).z
    ᶠlg = Fields.local_geometry_field(Y.f)
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    ᶠuₕ³ = p.scratch.ᶠtemp_CT3
    if has_edmf
        @. ᶠuₕ³ = $compute_ᶠuₕ³(Y.c.uₕ, Y.c.ρ)
    end
    geom = (; ᶜJ, ᶜz, z_sfc, ᶜlg, ᶠlg, ᶠuₕ³, p.core.ᶠgradᵥ_ᶜΦ)

    tke_pre = (;
        ᶠK_u = p.precomputed.ᶠK_u,
        ᶠK_h = p.precomputed.ᶠK_h,
        ᶠbuoygrad = p.precomputed.ᶠbuoygrad,
        ᶜl_mix = p.precomputed.ᶜl_mix,
        ᶜshear_prod,
    )
    sfc = (; ρtke_flux = p.precomputed.ρtke_flux)

    has_nh_drag = has_edmf && p.atmos.edmfx_model.nh_pressure
    has_diff =
        !(turbconv_model isa AbstractEDMF) || p.atmos.edmfx_model.sgs_diffusive_flux
    detr_model = has_edmf ? p.atmos.edmfx_model.detr_model : nothing

    sw = TKEColumnSweep{
        has_edmf,
        typeof(turbconv_params),
        typeof(detr_model),
        FT,
    }(
        turbconv_params,
        detr_model,
        FT(tke_dissipation_coefficient(turbconv_params)),
        FT(CAP.pressure_normalmode_drag_coeff(turbconv_params)),
        FT(CAP.pressure_drag_plume_radius_slope(turbconv_params)),
        FT(CAP.pressure_drag_plume_radius_max(turbconv_params)),
        FT(CAP.R_d(p.params) * CAP.T_surf_ref(p.params) / CAP.grav(p.params)),
        FT(CAP.min_area(turbconv_params)),
        FT(CAP.max_area(turbconv_params)),
        FT(CAP.entr_detr_buoy_inv_tau_max(turbconv_params)),
        Δt_FT,
        has_nh_drag,
        has_diff,
    )

    if has_edmf
        edmf_col = (;
            ᶜρ1 = p.precomputed.ᶜρʲs.:(1),
            ᶜρ_diff1 = p.precomputed.ᶜρ_diffʲs.:(1),
            ᶜu1 = set_first_draft_velocity!(Y, p),
            ᶜu0 = p.precomputed.ᶜu⁰,
        )
        foreach_column_sweep(
            sw,
            Y.c,
            Y.f,
            geom,
            tke_pre,
            edmf_col,
            sfc,
        )
    else
        foreach_column_sweep(
            sw,
            Y.c,
            Y.f,
            geom,
            tke_pre,
            (),
            sfc,
        )
    end

    # Refresh face diffusivities ᶠK_h, ᶠK_u from updated tke^{n+1}.
    refresh_diffusivities && set_face_diffusivities!(Y, p)

    return nothing
end

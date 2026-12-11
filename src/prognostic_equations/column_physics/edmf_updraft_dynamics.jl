# Contravariant draft velocity `u³¹ = uₕ³ + g³³ u₃¹` at face `f`, built from
# the same `uₕ³` as the grid-mean `u³`, so that `u³¹ - u³ = g³³ (u₃¹ - u₃)`
# holds over sloped terrain.
@inline _draft_face_u3_contravariant(ᶠuh3_f, ᶠlg_f, u3_f) =
    ᶠuh3_f.u³ + parent(ᶠlg_f.gⁱʲ)[end] * u3_f

# Extensive face conductance `c = ⟨J ρ¹⟩_f u³¹ / ρ¹_donor` of the draft mass
# flux `c ρa¹_donor` through face `f`, with the `J`-weighted face density
# `⟨J ρ¹⟩_f = (J ρ¹)_{f-1/2} / 2 + (J ρ¹)_{f+1/2} / 2`.
@inline function _draft_face_conductance(
    u3_cont_f,
    ρ1_lo,
    ρ1_hi,
    J_lo,
    J_hi,
)
    FT = typeof(u3_cont_f)
    Jρ1_f = (J_lo * ρ1_lo + J_hi * ρ1_hi) / 2
    ρ1_don = ifelse(u3_cont_f >= zero(FT), ρ1_lo, ρ1_hi)
    return Jρ1_f * u3_cont_f / ρ1_don
end

# Two-stream extensive face fluxes `(F1_full, F1_gm, F0_gm, V1)` at face `f`:
#   - `F1_full = c1_f * ρa1_don`: exact draft mass flux of the `ρa¹` solve,
#     shared by draft scalar advection.
#   - `V1 = ᶠJ_f * u3_cont_1`: contravariant draft volume flux (empty-cell
#     velocity-form fallback).
#   - When `advance_gm_flux` is `true`, the grid-mean two-stream solve carries
#     the full resolved mass flux `JF_gm` together with the draft mass flux:
#     `F1_gm = F1_full` and `F0_gm = JF_gm - F1_full`.
#   - When `advance_gm_flux` is `false` (the resolved transport of the
#     grid-mean scalars already ran in `step_vertical_scalar_transport!`), the
#     grid-mean solve carries only the relative
#     mass flux `F1_gm = F1_full - JF_gm * a1_gm_don` and `F0_gm = -F1_gm`.
@inline function _draft_two_stream_face_fluxes(
    c1_f,
    u3_cont_1,
    JF_gm,
    ρa1_lo,
    ρa1_hi,
    ρ_lo,
    ρ_hi,
    ᶠJ_f,
    has_sgs_mass_flux::Bool,
    advance_gm_flux::Bool,
)
    FT = typeof(c1_f)
    ε_num = ϵ_numerics(FT)
    F1_full = c1_f * ifelse(c1_f >= zero(FT), ρa1_lo, ρa1_hi)
    V1 = ᶠJ_f * u3_cont_1
    if !has_sgs_mass_flux
        return (F1_full, zero(FT), zero(FT), V1)
    elseif advance_gm_flux
        return (F1_full, F1_full, JF_gm - F1_full, V1)
    else
        gm_up = JF_gm >= zero(FT)
        a1_gm_don =
            ifelse(gm_up, ρa1_lo, ρa1_hi) / max(ifelse(gm_up, ρ_lo, ρ_hi), ε_num)
        F_rel = F1_full - JF_gm * a1_gm_don
        return (F1_full, F_rel, -F_rel, V1)
    end
end

# Upward `u₃¹ ≥ 0` quadratic sweep from `(u3_in, ρa1_in)` followed by the
# 2-pass `ρa¹` M-matrix solve under the current `(ᶜρ1, ᶜρ_diff1)` iterate.
# On entry, `ᶜρa1_fv` holds the latest `ρa¹` iterate. The turbulent entrainment
# rate follows that iterate on every pass. The draft mass flux uses the full
# contravariant `u³¹` of `_draft_face_u3_contravariant`, which advects `ρa¹`
# through sloped coordinate surfaces with the grid-mean `uₕ³`. The solve bounds
# `ρa¹ ≤ min(a_max ρ¹, (1 - 10⁻⁴) ρ_cap)`, so that `ρa⁰ = ρ_cap - ρa¹ > 0` also
# when `ρ¹ > ρ_cap`.
@inline function _step_edmf_u3_and_rhoa!(
    sw::EDMFUpdraftPicardSweep{<:Any, <:Any, <:Any, HasTailEntr},
    out,
    state,
    geom,
    wk,
) where {HasTailEntr}
    (; u3_new, ᶜρa1_fv, JF1_fv, ε_tot_fv, b_work_col, tail_qt_fv) = out
    (;
        u3_in,
        ρa1_in,
        ᶜρ_fv,
        ᶜρ_cap_fv,
        ᶜρ1_fv,
        ᶜρ_diff1_fv,
        ᶜρ_ref_excess_fv,
        ᶜevs_fv,
        ᶜenr_fv,
        ᶜρtke_fv,
        ᶜT0_fv,
        tail_fvs,
    ) = state
    (;
        ᶜlg_fv,
        ᶜJ_fv,
        ᶜz_fv,
        z_sfc_val,
        ᶠlg_fv,
        ᶠdz_fv,
        ᶠz_fv,
        ᶠgradΦ_fv,
        ᶜgradΦ_fv,
        ᶠuh3_fv,
    ) = geom
    (; u1_blk, r1_blk, E_sfc, Δt, nz) = wk
    FT = typeof(E_sfc)
    ε = eps(FT)
    inv_Δt = inv(Δt)
    tcp = sw.turbconv_params
    a0_floor = one(FT) - sw.a_max

    @inbounds if sw.advection_test
        for f in 1:(nz + 1)
            u3_new[f] = u3_in[f]
        end
    else
        u3_new[1] = zero(FT)
        u3_new[nz + 1] = zero(FT)

        ρ_lo = max(ᶜρ1_fv[1], ε)
        a1_cur_lo = draft_area(ᶜρa1_fv[1], ρ_lo)
        a0_lo = clamp(one(FT) - a1_cur_lo, a0_floor, one(FT))
        a0_inv_lo = inv(a0_lo)
        z_lo = ᶜz_fv[1]
        tke_lo = max(zero(FT), ᶜρtke_fv[1] / max(ᶜρ_fv[1], ε))
        R_lo = plume_radius(
            sw.scale_height,
            a1_cur_lo,
            sw.a_min,
            sw.a_max,
            z_lo,
            z_sfc_val,
            sw.c_R,
            sw.R_max,
        )
        dc_lo = if sw.has_nh_drag
            pressure_drag_coefficient(
                sw.α_d,
                sw.scale_height,
                a1_cur_lo,
                a0_lo,
                sw.a_min,
                sw.a_max,
                z_lo,
                z_sfc_val,
                sw.c_R,
                sw.R_max,
            )
        else
            zero(FT)
        end
        te_lo = turbulent_entrainment(tcp, a1_cur_lo, z_lo, z_sfc_val, tke_lo, R_lo)
        b_lo = (ᶜenr_fv[1] + te_lo) * a0_inv_lo
        # Vertical kinetic energy `g³³ u₃² / 2` of the draft at the face
        # below, which the explicit stage removes from its kinetic-energy
        # gradient.
        Kᵥ_prev = zero(FT)

        for f in 2:nz
            dz_f = ᶠdz_fv[f]
            inv_dz_f = inv(dz_f)
            g³³_f = parent(ᶠlg_fv[f].gⁱʲ)[end]
            ρ_hi = max(ᶜρ1_fv[f], ε)
            a1_cur_hi = draft_area(ᶜρa1_fv[f], ρ_hi)
            a0_hi = clamp(one(FT) - a1_cur_hi, a0_floor, one(FT))
            a0_inv_hi = inv(a0_hi)
            z_hi = ᶜz_fv[f]
            tke_hi = max(zero(FT), ᶜρtke_fv[f] / max(ᶜρ_fv[f], ε))
            R_hi = plume_radius(
                sw.scale_height,
                a1_cur_hi,
                sw.a_min,
                sw.a_max,
                z_hi,
                z_sfc_val,
                sw.c_R,
                sw.R_max,
            )

            a_f =
                FT(0.5) *
                (
                    ᶜevs_fv[f - 1] * a0_inv_lo * a0_inv_lo +
                    ᶜevs_fv[f] * a0_inv_hi * a0_inv_hi
                ) *
                inv_dz_f + FT(0.5) * g³³_f
            dc_hi = if sw.has_nh_drag
                pressure_drag_coefficient(
                    sw.α_d,
                    sw.scale_height,
                    a1_cur_hi,
                    a0_hi,
                    sw.a_min,
                    sw.a_max,
                    z_hi,
                    z_sfc_val,
                    sw.c_R,
                    sw.R_max,
                )
            else
                zero(FT)
            end
            if sw.has_nh_drag
                a_f += FT(0.5) * (dc_lo * a0_inv_lo + dc_hi * a0_inv_hi) * inv_dz_f
            end

            te_hi = turbulent_entrainment(
                tcp, a1_cur_hi, z_hi, z_sfc_val, tke_hi, R_hi,
            )
            b_hi = (ᶜenr_fv[f] + te_hi) * a0_inv_hi
            b_f = inv_Δt + (b_lo + b_hi) / 2
            if !isnothing(sw.rayleigh_sponge)
                b_f += β_rayleigh_u₃(sw.rayleigh_sponge, ᶠz_fv[f], sw.z_max)
            end

            gradΦ_f = _c3_scalar(ᶠgradΦ_fv[f])
            ρ_diff_f = (ᶜρ_diff1_fv[f - 1] + ᶜρ_diff1_fv[f]) / 2
            c_f =
                -u3_in[f] * inv_Δt +
                (one(FT) - sw.α_b) * ρ_diff_f * gradΦ_f - Kᵥ_prev
            # Positive root of `a u² + b u + c = 0` for `c ≤ 0`, avoiding
            # cancellation in `-b + √disc` when `4a|c| ≪ b²`.
            c_neg = min(zero(FT), c_f)
            disc = max(zero(FT), b_f * b_f - 4 * a_f * c_neg)
            u3_new_f = max(zero(FT), -2 * c_neg / (b_f + sqrt(disc)))
            u3_new[f] = u3_new_f

            Kᵥ_prev = g³³_f * u3_new_f * u3_new_f / 2
            a0_inv_lo = a0_inv_hi
            dc_lo = dc_hi
            b_lo = b_hi
        end
    end

    # Face conductances of the draft mass flux, fixed during the passes.
    @inbounds begin
        JF1_fv[1] = zero(FT)
        JF1_fv[nz + 1] = zero(FT)
        for f in 2:nz
            u3_cont_f =
                _draft_face_u3_contravariant(ᶠuh3_fv[f], ᶠlg_fv[f], u3_new[f])
            JF1_fv[f] = _draft_face_conductance(
                u3_cont_f,
                max(ᶜρ1_fv[f - 1], ε),
                max(ᶜρ1_fv[f], ε),
                ᶜJ_fv[f - 1],
                ᶜJ_fv[f],
            )
        end
    end

    for _iter in 1:2
        @inbounds begin
            buoy_bot = zero(FT)
            c_bot = JF1_fv[1]
            ρa_eff_k = max(ρa1_in[1], ᶜρa1_fv[1])
            flux_bot_eff = zero(FT)
            w_bot = u3_new[1] / ᶠdz_fv[1]
            u_prev = zero(FT)
            r_prev = zero(FT)

            for k in 1:nz
                J_k = ᶜJ_fv[k]
                inv_J_k = inv(J_k)
                ρ1_k = max(ᶜρ1_fv[k], ε)
                ρa1_cur_k = ᶜρa1_fv[k]
                a_eff_k = draft_area(ρa_eff_k, ρ1_k)
                L_k = lower_area_limiter_factor(a_eff_k, tcp)
                U_k = upper_area_limiter_factor(a_eff_k, tcp)

                c_top = JF1_fv[k + 1]
                ρa_eff_kp1 = k < nz ? max(ρa1_in[k + 1], ᶜρa1_fv[k + 1]) : zero(FT)
                flux_top_eff = if k < nz
                    c_top * ifelse(c_top >= zero(FT), ρa_eff_k, ρa_eff_kp1)
                else
                    zero(FT)
                end
                div_eff = (flux_top_eff - flux_bot_eff) * inv_J_k
                # Detrain completely at the model top; under converging mass
                # flux, convergence detrainment scales only the upward-flux
                # terms (`c_top > 0`, `c_bot > 0`).
                one_minus_detr = if k == nz
                    zero(FT)
                elseif div_eff < zero(FT)
                    U_k * (one(FT) - L_k * sw.detr_massflux_vertdiv_coeff)
                else
                    one(FT)
                end

                w_top = u3_new[k + 1] / ᶠdz_fv[k + 1]
                buoy_top = if k < nz
                    vb_top = vertical_buoyancy_acceleration(
                        (ᶜρ_diff1_fv[k] + ᶜρ_diff1_fv[k + 1]) / 2,
                        ᶠgradΦ_fv[k + 1],
                        ᶠlg_fv[k + 1],
                    )
                    detr_buoy_inv_time_scale(
                        w_top, vb_top, sw.entr_detr_buoy_inv_tau_max,
                    )
                else
                    zero(FT)
                end
                buoy_inv_tau = (buoy_top + buoy_bot) / 2
                w_c = (w_bot + w_top) / 2

                entr_k = ᶜevs_fv[k] * abs(w_c) + ᶜenr_fv[k]
                detr_k = L_k * sw.detr_buoy_coeff * buoy_inv_tau

                out_top = one_minus_detr * max(zero(FT), c_top)
                out_bot = max(zero(FT), -c_bot)
                u_k = -max(zero(FT), -c_top) * inv_J_k
                l_k = -(one_minus_detr * max(zero(FT), c_bot)) * inv_J_k
                # The diagonal floor `0.1 / Δt` limits the growth of `ρa¹` by
                # net entrainment to a factor of 10 per step.
                d_k = max(
                    FT(0.1) * inv_Δt,
                    inv_Δt - (entr_k - detr_k) + (out_top + out_bot) * inv_J_k,
                )
                r_k = ρa1_in[k] * inv_Δt + (k == 1 ? E_sfc : zero(FT))

                w, u_prev = thomas_pivot(d_k, u_k, l_k, u_prev)
                r_prev = (r_k - l_k * r_prev) * w
                if k < nz
                    u1_blk[k] = u_prev
                    r1_blk[k] = r_prev
                end

                buoy_bot = buoy_top
                c_bot = c_top
                ρa_eff_k = ρa_eff_kp1
                flux_bot_eff = flux_top_eff
                w_bot = w_top
            end

            # Back substitution from the top row, whose solution is `r_prev`.
            x_next = r_prev
            for k′ in 1:nz
                k = nz + 1 - k′
                if k < nz
                    x_next = r1_blk[k] - u1_blk[k] * x_next
                end
                ρa1_max_k = min(
                    sw.a_max * max(ᶜρ1_fv[k], ε),
                    (1 - FT(1e-4)) * ᶜρ_cap_fv[k],
                )
                ᶜρa1_fv[k] = clamp(x_next, zero(FT), max(zero(FT), ρa1_max_k))
            end
        end
    end

    @inbounds begin
        u3_bot = u3_new[1]
        w_bot = u3_bot / ᶠdz_fv[1]
        for k in 1:nz
            ρ_k = ᶜρ_fv[k]
            ρ1_k = max(ᶜρ1_fv[k], ε)
            a1_k = draft_area(ᶜρa1_fv[k], ρ1_k)
            u3_top = u3_new[k + 1]
            w_top = u3_top / ᶠdz_fv[k + 1]
            w_c = (w_bot + w_top) / 2
            z_k = ᶜz_fv[k]
            tke_k = max(zero(FT), ᶜρtke_fv[k] / max(ρ_k, ε))
            R_k = plume_radius(
                sw.scale_height,
                a1_k,
                sw.a_min,
                sw.a_max,
                z_k,
                z_sfc_val,
                sw.c_R,
                sw.R_max,
            )
            te_k = turbulent_entrainment(tcp, a1_k, z_k, z_sfc_val, tke_k, R_k)
            entr_dyn_k = ᶜevs_fv[k] * abs(w_c) + ᶜenr_fv[k]
            ε_tot_fv[k] = entr_dyn_k + te_k
            u3_c = FT(0.5) * (u3_bot + u3_top)
            b_work =
                (u3_c * parent(ᶜlg_fv[k].gⁱʲ)[end]) *
                (ᶜρ_diff1_fv[k] + ᶜρ_ref_excess_fv[k] / ρ1_k) *
                _c3_scalar(ᶜgradΦ_fv[k])
            if HasTailEntr
                (ᶜqt0_fv, ᶜql0_fv, ᶜqi0_fv, ᶜTT_fv, ᶜqq_fv, ᶜcorr_fv) = tail_fvs
                ρa0_k = max(ρ_k - ᶜρa1_fv[k], zero(FT))
                tail_k = tail_entrainment_increments(
                    sw.thermo_params,
                    sw.f_tail,
                    ᶜT0_fv[k],
                    ᶜqt0_fv[k],
                    ᶜql0_fv[k],
                    ᶜqi0_fv[k],
                    ᶜTT_fv[k],
                    ᶜqq_fv[k],
                    ᶜcorr_fv[k],
                    ρa0_k,
                    ᶜρa1_fv[k],
                    entr_dyn_k,
                    Δt,
                )
                b_work += entr_dyn_k * tail_k.mse
                tail_qt_fv[k] = entr_dyn_k * tail_k.q_tot
            end
            b_work_col[k] = b_work
            u3_bot = u3_top
            w_bot = w_top
        end
    end
    return nothing
end

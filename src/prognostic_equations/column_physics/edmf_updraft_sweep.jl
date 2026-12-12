# Extract surface source, buoyancy boundary values, and surface moisture/enthalpy
# fluxes for the EDMF sweeps. The standalone downward moisture cap mutates
# `sfc_col` idempotently when called in both sweeps and ensures consistency when
# `n_picard == 0`.
@inline function _edmf_surface_terms(
    ::Val{HasQ},
    edmf_col,
    sfc_col,
    lg_sfc,
    J_1::FT,
    ρqt_eff_1::FT,
    Δt::FT,
    tps,
    has_sfc::Bool,
    is_standalone::Bool,
    is_prescribed_sfc::Bool,
) where {HasQ, FT}
    @inbounds begin
        E_sfc = max(zero(FT), edmf_col.sfc_mf_src[])
        mse_buoy = edmf_col.sfc_mse_buoy[]
        qt_buoy = HasQ ? edmf_col.sfc_qt_buoy[] : zero(FT)
        JF_sfc_q = if has_sfc && HasQ
            if is_standalone
                _cap_standalone_sfc_moisture_flux!(
                    sfc_col.ρ_flux_q_tot,
                    sfc_col.ρ_flux_h_tot,
                    sfc_col.T_sfc,
                    lg_sfc,
                    J_1 * ρqt_eff_1,
                    Δt,
                    tps,
                    is_prescribed_sfc,
                )
            else
                Geometry.Jcontravariant3(sfc_col.ρ_flux_q_tot[], lg_sfc)
            end
        else
            zero(FT)
        end
        JF_sfc_h =
            has_sfc ? Geometry.Jcontravariant3(sfc_col.ρ_flux_h_tot[], lg_sfc) :
            zero(FT)
    end
    return (E_sfc, mse_buoy, qt_buoy, JF_sfc_q, JF_sfc_h)
end

# Face-centered precipitation enthalpy gradient
# `(h_l - h_d)_f Δq_r + (h_i - h_d)_f Δq_s` and the upper-cell
# `(h_l - h_d, h_i - h_d)` values for carrying to the next face.
@inline function _precip_enthalpy_diff(
    tps,
    T_hi,
    hd_hi_raw,
    hld_lo,
    hid_lo,
    qr_lo,
    qr_hi,
    qs_lo,
    qs_hi,
)
    hld_hi = TD.enthalpy_liquid(tps, T_hi) - hd_hi_raw
    hid_hi = TD.enthalpy_ice(tps, T_hi) - hd_hi_raw
    qp_corr =
        ((hld_lo + hld_hi) / 2) * (qr_hi - qr_lo) +
        ((hid_lo + hid_hi) / 2) * (qs_hi - qs_lo)
    return (qp_corr, hld_hi, hid_hi)
end

function (sw::EDMFUpdraftPicardSweep{
    HasQ,
    HasNonEquil,
    FtildeMode,
    HasTailEntr,
    UpwMode,
    AdvanceGM,
})(
    Yc_col,
    Yf_col,
    geom_col,
    pre_col,
    edmf_col,
    scratch_col,
) where {
    HasQ,
    HasNonEquil,
    FtildeMode,
    HasTailEntr,
    UpwMode,
    AdvanceGM,
}
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    ε = eps(FT)
    tps = sw.thermo_params

    ᶜρ_fv = Yc_col.ρ
    ᶜρe_fv = Yc_col.ρe_tot
    ᶜρtke_fv = Yc_col.ρtke
    sgs1 = Yc_col.sgsʲs.:(1)
    ᶜρa1_fv = sgs1.ρa
    ᶜmse1_fv = sgs1.mse
    ᶠu31_fv = Yf_col.sgsʲs.:(1).u₃

    ᶜlg_fv = geom_col.ᶜlg
    ᶠlg_fv = geom_col.ᶠlg
    g_ᶜJ = ᶜlg_fv.J
    ᶜz_fv = ᶜlg_fv.coordinates.z
    ᶠz_fv = ᶠlg_fv.coordinates.z
    z_sfc_val = @inbounds ᶠz_fv[1]
    g_ᶠdz = geom_col.ᶠdz
    ᶜΦ_fv = geom_col.ᶜΦ
    ᶠgradΦ_fv = geom_col.ᶠgradᵥ_ᶜΦ
    ᶜgradΦ_fv = geom_col.ᶜgradᵥ_ᶠΦ
    ᶠuh3_fv = geom_col.ᶠuₕ³
    ᶜK_fv = pre_col.ᶜK
    sfc_col = pre_col.sfc
    ᶜT0_fv = edmf_col.ᶜT0
    g_ᶜρ1 = edmf_col.ᶜρ1
    g_ᶜρ_diff1 = edmf_col.ᶜρ_diff1
    ᶜρ_ref_excess_fv = edmf_col.ᶜρ_ref_excess
    g_ᶜevs = edmf_col.ᶜevs1
    g_ᶜenr = edmf_col.ᶜenr1
    ᶠK_h_fv = pre_col.ᶠK_h
    tail_fvs = if HasTailEntr
        (
            edmf_col.ᶜqt0,
            edmf_col.ᶜql0,
            edmf_col.ᶜqi0,
            edmf_col.ᶜTT,
            edmf_col.ᶜqq,
            edmf_col.ᶜcorr,
        )
    else
        ()
    end

    nz = column_length(Yc_col.ρ)

    # Inter-sweep outputs for `EDMFTwoStreamScalarSweep` and the extra-scalar
    # sweeps: the entry area densities are written with the entry state, the
    # others once at exit. All intra-sweep buffers live in thread-local
    # `MVector`s (warp-coalesced local memory on GPUs).
    g_ρa1_in = scratch_col.ρa1_in
    g_ρa0_in = scratch_col.ρa0_in
    g_ε_tot = scratch_col.ε_tot
    g_ρa0_new = scratch_col.ρa0_new
    g_b_work = scratch_col.b_work
    g_tail_qt = scratch_col.tail_qt
    g_V1 = scratch_col.V1
    JF1_gm_fv = scratch_col.JF1_rel
    JF0_gm_fv = scratch_col.JF0_rel
    g_F1_full = scratch_col.F1_full

    ρa1_in = column_buffer(FT, ᶜρ_fv)
    ρa0_in = column_buffer(FT, ᶜρ_fv)
    ρa1_cur = column_buffer(FT, ᶜρ_fv)
    ᶜρ_l = column_buffer(FT, ᶜρ_fv)
    ᶜρ_adv_l = column_buffer(FT, ᶜρ_fv)
    ᶜJ_fv = column_buffer(FT, ᶜρ_fv)
    ᶜρ1_fv = column_buffer(FT, ᶜρ_fv)
    ᶜρ_diff1_fv = column_buffer(FT, ᶜρ_fv)
    ᶜevs_fv = column_buffer(FT, ᶜρ_fv)
    ᶜenr_fv = column_buffer(FT, ᶜρ_fv)
    ᶠdz_fv = face_buffer(FT, ᶜρ_fv)
    ε_tot_fv = column_buffer(FT, ᶜρ_fv)
    b_work_col = column_buffer(FT, ᶜρ_fv)
    tail_qt_fv = column_buffer(FT, ᶜρ_fv)
    JF1_fv = face_buffer(FT, ᶜρ_fv)
    V1_p_fv = face_buffer(FT, ᶜρ_fv)
    JF_gm_fv = face_buffer(FT, ᶜρ_fv)
    u3_in = face_buffer(FT, ᶜρ_fv)
    u3_new = face_buffer(FT, ᶜρ_fv)
    G1_fv = face_buffer(FT, ᶜρ_fv)
    diag1_fv = column_buffer(FT, ᶜρ_fv)
    upper1_fv = column_buffer(FT, ᶜρ_fv)
    diag0_fv = column_buffer(FT, ᶜρ_fv)
    upper0_fv = column_buffer(FT, ᶜρ_fv)
    lower0_fv = column_buffer(FT, ᶜρ_fv)
    d00 = column_buffer(FT, ᶜρ_fv)
    u1_blk = column_buffer(FT, ᶜρ_fv)
    r1_blk = column_buffer(FT, ᶜρ_fv)
    r0_blk = column_buffer(FT, ᶜρ_fv)
    x0_blk = column_buffer(FT, ᶜρ_fv)
    η1_L_fv = column_buffer(FT, ᶜρ_fv)
    ρη_L_fv = column_buffer(FT, ᶜρ_fv)

    # Surface scalar BC values (single-level horizontal data layouts)
    ρqt_eff_1 = if HasQ
        @inbounds if HasNonEquil
            Yc_col.ρq_tot[1] - (
                Yc_col.ρq_rai[1] +
                Yc_col.ρq_sno[1]
            )
        else
            Yc_col.ρq_tot[1]
        end
    else
        zero(FT)
    end
    E_sfc, mse_buoy, qt_buoy, JF_sfc_q, JF_sfc_h = _edmf_surface_terms(
        Val(HasQ),
        edmf_col,
        sfc_col,
        @inbounds(ᶠlg_fv[1]),
        @inbounds(g_ᶜJ[1]),
        ρqt_eff_1,
        Δt,
        tps,
        sw.has_sfc,
        sw.is_standalone,
        sw.is_prescribed_sfc,
    )

    # Save clamped entry states and cache repeatedly-read column inputs in
    # warp-coalesced local memory, with `ρa⁰ ≥ 10⁻⁴ ρ` as in the `ρa¹` solve.
    @inbounds for k in 1:nz
        ρ_k = ᶜρ_fv[k]
        ᶜρ_l[k] = ρ_k
        ᶜJ_fv[k] = g_ᶜJ[k]
        ᶜρ1_fv[k] = g_ᶜρ1[k]
        ᶜρ_diff1_fv[k] = g_ᶜρ_diff1[k]
        ᶜevs_fv[k] = g_ᶜevs[k]
        ᶜenr_fv[k] = g_ᶜenr[k]
        ρa1_k = clamp(ᶜρa1_fv[k], zero(FT), (1 - FT(1e-4)) * ρ_k)
        ρa1_cur[k] = ρa1_k
        ρa1_in[k] = ρa1_k
        ρa0_in[k] = ρ_k - ρa1_k
        g_ρa1_in[k] = ρa1_k
        g_ρa0_in[k] = ρa0_in[k]
    end
    @inbounds begin
        ᶠdz_fv[1] = g_ᶠdz[1]
        u3_in[1] = sw.advection_test ? _c3_scalar(ᶠu31_fv[1]) : zero(FT)
        u3_new[1] = u3_in[1]
        for f in 2:nz
            ᶠdz_fv[f] = g_ᶠdz[f]
            u3_in[f] = _c3_scalar(ᶠu31_fv[f])
            u3_new[f] = u3_in[f]
        end
        ᶠdz_fv[nz + 1] = g_ᶠdz[nz + 1]
        u3_in[nz + 1] =
            sw.advection_test ? _c3_scalar(ᶠu31_fv[nz + 1]) : zero(FT)
        u3_new[nz + 1] = u3_in[nz + 1]
    end

    ᶠF̃_fv = FtildeMode === :gm_flux ? pre_col.ᶠF̃ : ᶠK_h_fv
    ᶠu3_gm_fv =
        FtildeMode === :gm_flux ? ᶠK_h_fv : pre_col.ᶠu3_gm
    @inbounds begin
        JF_gm_fv[1] = zero(FT)
        JF_gm_fv[nz + 1] = zero(FT)
        for f in 2:nz
            JF_gm_fv[f] = if FtildeMode === :gm_flux
                ColumnSolvers.extensive_face_flux(ᶠF̃_fv[f], ᶠlg_fv[f])
            else
                Jρ_gm_f =
                    (ᶜρ_l[f - 1] * ᶜJ_fv[f - 1] + ᶜρ_l[f] * ᶜJ_fv[f]) / 2
                Jρ_gm_f * ᶠu3_gm_fv[f].u³
            end
        end
        for k in 1:nz
            ᶜρ_adv_l[k] = if AdvanceGM
                ᶜρ_l[k] -
                (Δt / ᶜJ_fv[k]) * (JF_gm_fv[k + 1] - JF_gm_fv[k])
            else
                ᶜρ_l[k]
            end
        end
    end

    # Picard predictor rounds (`u₃¹ → ρa¹ → updraft scalars and 1M
    # phase relaxation → ρ_diff¹`), then final `u₃¹` and 2-pass `ρa¹` solves.
    ᶜp_fv = pre_col.ᶜp
    ᶜT1_fv = pre_col.ᶜT1

    # Without a draft or a surface mass-flux source, every `ρa¹` solve returns
    # `ρa¹ = 0`, and the predictor rounds change only the scalars of the empty
    # draft, which enter the grid-mean solves multiplied by `ρa¹`.
    has_draft = E_sfc > zero(FT)
    @inbounds for k in 1:nz
        has_draft |= ρa1_in[k] != zero(FT)
    end
    n_picard = has_draft ? Int(sw.n_picard) : 0

    # Arguments shared by the `u₃¹` and `ρa¹` solves of the Picard rounds and of
    # the final sweep, grouped into NamedTuples for compact argument passing.
    u3_out = (; u3_new, ᶜρa1_fv = ρa1_cur, JF1_fv, ε_tot_fv, b_work_col, tail_qt_fv)
    u3_state = (;
        u3_in,
        ρa1_in,
        ᶜρ_fv = ᶜρ_l,
        ᶜρ_cap_fv = ᶜρ_adv_l,
        ᶜρ1_fv,
        ᶜρ_diff1_fv,
        ᶜρ_ref_excess_fv,
        ᶜevs_fv,
        ᶜenr_fv,
        ᶜρtke_fv,
        ᶜT0_fv,
        tail_fvs,
    )
    u3_geom = (;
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
    )
    u3_wk = (; u1_blk, r1_blk, E_sfc, Δt, nz)
    # Per-column invariants of the predictor scalar solves.
    pc = (;
        ᶜρ_fv = ᶜρ_l,
        ρa1_in,
        ρa0_in,
        ᶜρa1_fv = ρa1_cur,
        F1_fv = JF1_fv,
        V1_fv = V1_p_fv,
        ε_tot_fv,
        G1_fv,
        ᶜJ_fv,
        χ1_in = η1_L_fv,
        χ0_in = ρη_L_fv,
        wk = (; upper1 = upper1_fv, r1 = r1_blk),
        factored_u = (u1_blk, diag1_fv, upper1_fv),
        E_sfc,
        Δt,
        nz,
        upw_mode = Val(UpwMode),
    )
    for _picard in 0:n_picard
        _step_edmf_u3_and_rhoa!(sw, u3_out, u3_state, u3_geom, u3_wk)
        _picard == n_picard && break

        @inbounds begin
            JF1_fv[1] = zero(FT)
            JF1_fv[nz + 1] = zero(FT)
            V1_p_fv[1] = zero(FT)
            V1_p_fv[nz + 1] = zero(FT)
            G1_fv[1] = zero(FT)
            G1_fv[nz + 1] = zero(FT)
            for f in 2:nz
                c1_f = JF1_fv[f]
                JF1_fv[f] =
                    c1_f * ifelse(c1_f >= zero(FT), ρa1_cur[f - 1], ρa1_cur[f])
                V1_p_fv[f] =
                    ᶠlg_fv[f].J * _draft_face_u3_contravariant(
                        ᶠuh3_fv[f], ᶠlg_fv[f], u3_new[f],
                    )
                G1_fv[f] = if sw.has_updraft_diff
                    _updraft_face_conductance(
                        ᶠlg_fv[f],
                        ρa1_cur[f - 1],
                        ρa1_cur[f],
                        ᶠK_h_fv[f],
                        sw.updraft_kh_factor,
                    )
                else
                    zero(FT)
                end
            end
        end

        @inbounds begin
            ρ1_1_p = max(ᶜρ1_fv[1], ε)
            r_sfc_p =
                sw.has_sfc ?
                edmfx_sfc_relaxation_rate(E_sfc, ρa1_in[1], ρ1_1_p, sw.a_min) :
                zero(FT)
        end

        mse1_p = diag0_fv
        qt1_p = upper0_fv
        ql1_p = lower0_fv
        qi1_p = d00
        qr1_p = r0_blk
        qs1_p = x0_blk

        _factor_edmf_updraft_matrix!(pc, sw.has_updraft_diff, sw.has_sfc, r_sfc_p)
        @inbounds for k in 1:nz
            mse1_old_k = ᶜmse1_fv[k]
            ρh_tot_k = ᶜρe_fv[k] + ᶜp_fv[k]
            pc.χ1_in[k] = mse1_old_k
            pc.χ0_in[k] =
                ((ρh_tot_k - ᶜρ_l[k] * ᶜK_fv[k]) - ρa1_in[k] * mse1_old_k) /
                max(ρa0_in[k], ε)
        end
        _solve_edmf_updraft_var_factored!(
            mse1_p,
            b_work_col,
            pc,
            (; apply_sfc = sw.has_sfc, has_extra_src1 = true, limit_pos = false),
            (;
                JF_sfc = JF_sfc_h,
                r_sfc_1 = r_sfc_p,
                ρ1_1 = ρ1_1_p,
                χ_buoyant = mse_buoy,
            ),
        )
        if HasQ
            ᶜqt1_p_fv = sgs1.q_tot
            ᶜρqt_p_fv = Yc_col.ρq_tot
            @inbounds for k in 1:nz
                qt1_k, qt0_k = _entry_updraft_env(
                    ᶜqt1_p_fv[k], ᶜρqt_p_fv[k], ρa1_in[k], ρa0_in[k],
                )
                pc.χ1_in[k] = qt1_k
                pc.χ0_in[k] = qt0_k
            end
            _solve_edmf_updraft_var_factored!(
                qt1_p,
                tail_qt_fv,
                pc,
                (;
                    apply_sfc = sw.has_sfc,
                    has_extra_src1 = HasTailEntr,
                    limit_pos = true,
                ),
                (;
                    JF_sfc = JF_sfc_q,
                    r_sfc_1 = r_sfc_p,
                    ρ1_1 = ρ1_1_p,
                    χ_buoyant = qt_buoy,
                ),
            )
        end

        if HasQ && HasNonEquil
            ᶜql1_sgs = sgs1.q_lcl
            ᶜρql_gs = Yc_col.ρq_lcl
            ᶜqi1_sgs = sgs1.q_icl
            ᶜρqi_gs = Yc_col.ρq_icl
            ᶜqr1_sgs = sgs1.q_rai
            ᶜρqr_gs = Yc_col.ρq_rai
            ᶜqs1_sgs = sgs1.q_sno
            ᶜρqs_gs = Yc_col.ρq_sno
            u2_factored = !(sw.has_sfc && r_sfc_p != zero(FT))
            u2_factored = _picard_edmf_species_step!(
                ql1_p, ᶜql1_sgs, ᶜρql_gs, sw.has_updraft_diff, pc, u2_factored,
            )
            u2_factored = _picard_edmf_species_step!(
                qi1_p, ᶜqi1_sgs, ᶜρqi_gs, sw.has_updraft_diff, pc, u2_factored,
            )
            u3_factored = !sw.has_updraft_diff && u2_factored
            u3_factored = _picard_edmf_species_step!(
                qr1_p, ᶜqr1_sgs, ᶜρqr_gs, false, pc, u3_factored,
            )
            _picard_edmf_species_step!(
                qs1_p, ᶜqs1_sgs, ᶜρqs_gs, false, pc, u3_factored,
            )
            if sw.couple_updraft_cond && !(sw.cmp === nothing)
                mp_1m_p = sw.cmp
                if _compute_updraft_1m_relax!(
                    Val(true),
                    u1_blk,
                    diag1_fv,
                    mp_1m_p,
                    tps,
                    sw.T_min_sgs,
                    ρa1_cur,
                    mse1_p,
                    qt1_p,
                    ql1_p,
                    qi1_p,
                    qr1_p,
                    qs1_p,
                    ᶜΦ_fv,
                    ᶜp_fv,
                    false,
                    nz,
                )
                    _edmf_species_entry!(ᶜql1_sgs, ᶜρql_gs, pc)
                    _solve_edmf_updraft_var_relax!(
                        ql1_p, pc, sw.has_updraft_diff, u1_blk, diag1_fv,
                    )
                end
                if _compute_updraft_1m_relax!(
                    Val(false),
                    u1_blk,
                    diag1_fv,
                    mp_1m_p,
                    tps,
                    sw.T_min_sgs,
                    ρa1_cur,
                    mse1_p,
                    qt1_p,
                    ql1_p,
                    qi1_p,
                    qr1_p,
                    qs1_p,
                    ᶜΦ_fv,
                    ᶜp_fv,
                    false,
                    nz,
                )
                    _edmf_species_entry!(ᶜqi1_sgs, ᶜρqi_gs, pc)
                    _solve_edmf_updraft_var_relax!(
                        qi1_p, pc, sw.has_updraft_diff, u1_blk, diag1_fv,
                    )
                end
            end
        end

        @inbounds for k in 1:nz
            h1_k = mse1_p[k] - ᶜΦ_fv[k]
            p_k = ᶜp_fv[k]
            T1_k, ρ1_k = if !HasQ
                T1 = max(sw.T_min_sgs, TD.air_temperature(tps, TD.ph(), h1_k))
                (T1, max(ε, TD.air_density(tps, T1, p_k)))
            elseif !HasNonEquil
                qt_nn = max(zero(FT), qt1_p[k])
                sa1 = TD.saturation_adjustment(
                    tps, TD.ph(), p_k, h1_k, qt_nn; maxiter = 4,
                )
                T1 = max(sw.T_min_sgs, sa1.T)
                (
                    T1,
                    max(
                        ε,
                        TD.air_density(
                            tps, T1, p_k, qt_nn, sa1.q_liq, sa1.q_ice,
                        ),
                    ),
                )
            else
                ql_tot_p = max(zero(FT), ql1_p[k]) + max(zero(FT), qr1_p[k])
                qi_tot_p = max(zero(FT), qi1_p[k]) + max(zero(FT), qs1_p[k])
                qt_nn_p = max(ql_tot_p + qi_tot_p, max(zero(FT), qt1_p[k]))
                T1 = max(
                    sw.T_min_sgs,
                    TD.air_temperature(
                        tps, TD.ph(), h1_k, qt_nn_p, ql_tot_p, qi_tot_p,
                    ),
                )
                (
                    T1,
                    max(
                        ε,
                        TD.air_density(
                            tps, T1, p_k, qt_nn_p, ql_tot_p, qi_tot_p,
                        ),
                    ),
                )
            end
            ᶜT1_fv[k] = T1_k
            ᶜρ1_fv[k] = ρ1_k
            ᶜρ_diff1_fv[k] = (ρ1_k - ᶜρ_l[k] - ᶜρ_ref_excess_fv[k]) / ρ1_k
        end
    end

    # Write final u₃¹, exact draft mass flux `F1_full`, two-stream grid-mean
    # mass fluxes `(JF1_gm, JF0_gm)`, and contravariant updraft volume flux
    # `V1` (`_draft_two_stream_face_fluxes`).
    @inbounds begin
        g_F1_full[1] = zero(FT)
        JF1_gm_fv[1] = zero(FT)
        JF0_gm_fv[1] = zero(FT)
        g_V1[1] = zero(FT)
        for f in 2:nz
            u3_f = u3_new[f]
            if !sw.advection_test
                ᶠu31_fv[f] = C3(u3_f)
            end
            u3_cont_1 =
                _draft_face_u3_contravariant(ᶠuh3_fv[f], ᶠlg_fv[f], u3_f)
            F1_full_f, F1_gm_f, F0_gm_f, V1_f = _draft_two_stream_face_fluxes(
                JF1_fv[f],
                u3_cont_1,
                JF_gm_fv[f],
                ρa1_cur[f - 1],
                ρa1_cur[f],
                ᶜρ_l[f - 1],
                ᶜρ_l[f],
                ᶠlg_fv[f].J,
                sw.has_sgs_mass_flux,
                AdvanceGM,
            )
            g_F1_full[f] = F1_full_f
            JF1_gm_fv[f] = F1_gm_f
            JF0_gm_fv[f] = F0_gm_f
            g_V1[f] = V1_f
        end
        g_F1_full[nz + 1] = zero(FT)
        JF1_gm_fv[nz + 1] = zero(FT)
        JF0_gm_fv[nz + 1] = zero(FT)
        g_V1[nz + 1] = zero(FT)

        for k in 1:nz
            ρa1_k = ρa1_cur[k]
            ᶜρa1_fv[k] = ρa1_k
            g_ρa0_new[k] = ᶜρ_adv_l[k] - ρa1_k
            g_ε_tot[k] = ε_tot_fv[k]
            g_b_work[k] = b_work_col[k]
            if n_picard > 0
                g_ᶜρ1[k] = ᶜρ1_fv[k]
                g_ᶜρ_diff1[k] = ᶜρ_diff1_fv[k]
            end
            if HasTailEntr
                g_tail_qt[k] = tail_qt_fv[k]
            end
        end
    end

    return nothing
end

function (sw::EDMFTwoStreamScalarSweep{
    HasQ,
    HasNonEquil,
    HasBlend,
    HasTailEntr,
    UpwMode,
    GMOrder,
    AdvanceGM,
})(
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    scratch_col,
) where {
    HasQ,
    HasNonEquil,
    HasBlend,
    HasTailEntr,
    UpwMode,
    GMOrder,
    AdvanceGM,
}
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    ε = eps(FT)
    ε_num = ϵ_numerics(FT)
    tps = sw.thermo_params

    ᶜρ_fv = Yc_col.ρ
    ᶜρe_fv = Yc_col.ρe_tot
    sgs1 = Yc_col.sgsʲs.:(1)
    g_ᶜρa1 = sgs1.ρa
    ᶜmse1_fv = sgs1.mse
    has_qp = HasQ && HasNonEquil
    ᶜρqt_fv = HasQ ? Yc_col.ρq_tot : ᶜρ_fv
    ᶜqt1_fv = HasQ ? sgs1.q_tot : ᶜmse1_fv
    ᶜρql_fv = has_qp ? Yc_col.ρq_lcl : ᶜρ_fv
    ᶜρqi_fv = has_qp ? Yc_col.ρq_icl : ᶜρ_fv
    ᶜρqr_fv = has_qp ? Yc_col.ρq_rai : ᶜρ_fv
    ᶜρqs_fv = has_qp ? Yc_col.ρq_sno : ᶜρ_fv
    ᶜql1_fv = has_qp ? sgs1.q_lcl : ᶜmse1_fv
    ᶜqi1_fv = has_qp ? sgs1.q_icl : ᶜmse1_fv
    ᶜqr1_fv = has_qp ? sgs1.q_rai : ᶜmse1_fv
    ᶜqs1_fv = has_qp ? sgs1.q_sno : ᶜmse1_fv

    g_ᶜJ = geom_col.ᶜJ
    ᶠlg_fv = geom_col.ᶠlg
    ᶜΦ_fv = geom_col.ᶜΦ
    ᶜK_fv = pre_col.ᶜK
    sfc_col = pre_col.sfc
    ᶜK1_fv = edmf_col.ᶜK1
    ᶜK0_fv = edmf_col.ᶜK0
    ᶜT0_fv = edmf_col.ᶜT0
    ᶜρ1_fv = edmf_col.ᶜρ1
    ᶠK_h_fv = pre_col.ᶠK_h

    nz = column_length(Yc_col.ρ)

    g_ρa1_in = scratch_col.ρa1_in
    g_ρa0_in = scratch_col.ρa0_in
    g_ε_tot = scratch_col.ε_tot
    g_ρa0_new = scratch_col.ρa0_new
    b_work_col = scratch_col.b_work
    tail_qt_fv = scratch_col.tail_qt

    g_V1 = scratch_col.V1
    g_JF1_gm = scratch_col.JF1_rel
    g_JF0_gm = scratch_col.JF0_rel
    g_F1_full = scratch_col.F1_full

    # Cache repeatedly-read inter-sweep column inputs once into warp-coalesced
    # thread-local `MVector`s; all intra-sweep scratch lives there too.
    ᶜJ_fv = column_buffer(FT, ᶜρ_fv)
    ᶜρa1_fv = column_buffer(FT, ᶜρ_fv)
    ρa1_in = column_buffer(FT, ᶜρ_fv)
    ρa0_in = column_buffer(FT, ᶜρ_fv)
    ε_tot_fv = column_buffer(FT, ᶜρ_fv)
    ρa0_new = column_buffer(FT, ᶜρ_fv)
    V1_fv = face_buffer(FT, ᶜρ_fv)
    JF1_gm_fv = face_buffer(FT, ᶜρ_fv)
    JF0_gm_fv = face_buffer(FT, ᶜρ_fv)
    F1_full_fv = face_buffer(FT, ᶜρ_fv)
    @inbounds for k in 1:nz
        ᶜJ_fv[k] = g_ᶜJ[k]
        ᶜρa1_fv[k] = g_ᶜρa1[k]
        ρa1_in[k] = g_ρa1_in[k]
        ρa0_in[k] = g_ρa0_in[k]
        ε_tot_fv[k] = g_ε_tot[k]
        ρa0_new[k] = g_ρa0_new[k]
    end
    @inbounds for f in 1:(nz + 1)
        V1_fv[f] = g_V1[f]
        JF1_gm_fv[f] = g_JF1_gm[f]
        JF0_gm_fv[f] = g_JF0_gm[f]
        F1_full_fv[f] = g_F1_full[f]
    end

    G0_fv = face_buffer(FT, ᶜρ_fv)
    G1_fv = face_buffer(FT, ᶜρ_fv)
    Φ1_fv = face_buffer(FT, ᶜρ_fv)
    G0_b_fv = face_buffer(FT, ᶜρ_fv)
    jf_extra_fv = face_buffer(FT, ᶜρ_fv)

    u1_inv_piv = column_buffer(FT, ᶜρ_fv)
    u1_lower = column_buffer(FT, ᶜρ_fv)
    u1_upper = column_buffer(FT, ᶜρ_fv)
    e0_inv_piv = column_buffer(FT, ᶜρ_fv)
    e0_lower = column_buffer(FT, ᶜρ_fv)
    e0_upper = column_buffer(FT, ᶜρ_fv)
    upper1_fv = column_buffer(FT, ᶜρ_fv)
    factored_u = (u1_inv_piv, u1_lower, u1_upper)
    factored_e = (e0_inv_piv, e0_lower, e0_upper)
    d00 = column_buffer(FT, ᶜρ_fv)
    extra_src1_col = column_buffer(FT, ᶜρ_fv)
    u1_blk = column_buffer(FT, ᶜρ_fv)
    r1_blk = column_buffer(FT, ᶜρ_fv)
    r0_blk = column_buffer(FT, ᶜρ_fv)
    x1_blk = column_buffer(FT, ᶜρ_fv)
    x0_blk = column_buffer(FT, ᶜρ_fv)
    χ1_in = column_buffer(FT, ᶜρ_fv)
    χ0_in = column_buffer(FT, ᶜρ_fv)
    η1_L_fv = column_buffer(FT, ᶜρ_fv)
    Δρ_col_fv = column_buffer(FT, ᶜρ_fv)

    A1_qv_fv = face_buffer(FT, ᶜρ_fv)
    A0_qv_fv = face_buffer(FT, ᶜρ_fv)
    A0_ql_fv = face_buffer(FT, ᶜρ_fv)
    A0_qi_fv = face_buffer(FT, ᶜρ_fv)
    A0_qt_fv = face_buffer(FT, ᶜρ_fv)

    ρqt_eff_1 = if HasQ
        @inbounds has_qp ? (ᶜρqt_fv[1] - (ᶜρqr_fv[1] + ᶜρqs_fv[1])) : ᶜρqt_fv[1]
    else
        zero(FT)
    end
    E_sfc, mse_buoy, qt_buoy, JF_sfc_q, JF_sfc_h = _edmf_surface_terms(
        Val(HasQ),
        edmf_col,
        sfc_col,
        @inbounds(ᶠlg_fv[1]),
        @inbounds(ᶜJ_fv[1]),
        ρqt_eff_1,
        Δt,
        tps,
        sw.has_sfc,
        sw.is_standalone,
        sw.is_prescribed_sfc,
    )
    @inbounds begin
        ρ1_1 = max(ᶜρ1_fv[1], ε)
        r_sfc_1 =
            sw.has_sfc ?
            edmfx_sfc_relaxation_rate(E_sfc, ρa1_in[1], ρ1_1, sw.a_min) : zero(FT)
    end

    wk = (;
        upper1 = upper1_fv,
        Φ1 = Φ1_fv,
        r1 = r1_blk,
        r0 = r0_blk,
        x1 = x1_blk,
        x0 = x0_blk,
    )
    # Per-column invariants of the scalar solves: areas, mass fluxes,
    # conductances, entry-value and work buffers, and factored matrices.
    ctx = (;
        ᶜρ_fv,
        ρa1_in,
        ρa0_in,
        ᶜρa1_fv,
        ρa0_new,
        F1_fv = F1_full_fv,
        V1_fv,
        ε_tot_fv,
        JF1_gm_fv,
        JF0_gm_fv,
        G1_fv,
        G0_fv,
        ᶜJ_fv,
        χ1_in,
        χ0_in,
        wk,
        factored_u,
        factored_e,
        E_sfc,
        Δt,
        nz,
        upw_mode = Val(UpwMode),
        gm_order = Val(GMOrder),
    )

    # Face diffusive conductances + decoupled scalar solves.
    _compute_edmf_face_conductances!(
        G0_fv,
        G1_fv,
        ρa0_new,
        ᶜρa1_fv,
        ᶠlg_fv,
        ᶠK_h_fv,
        sw.updraft_kh_factor,
        nz,
        true,
        sw.has_env_diff,
        sw.has_updraft_diff,
    )

    # Factor the shared diffusive updraft and environment matrices once for
    # `q_tot` and `mse`/`ρh_tot` (and cloud species when they share the matrix).
    _factor_edmf_updraft_matrix!(ctx, true, sw.has_sfc, r_sfc_1)
    _factor_edmf_env_matrix!(ctx, G0_fv, true)
    u2_factored = !(sw.has_sfc && r_sfc_1 != zero(FT))

    ᶜp_fv = pre_col.ᶜp
    ᶜT1_fv = pre_col.ᶜT1

    if HasQ
        @inbounds for k in 1:nz
            Δρ_col_fv[k] = ᶜρqt_fv[k]
        end
        qt_buoy_eff = qt_buoy

        if HasNonEquil
            # Conservative entry specific vapor `qv1_p` for the q_tot_eff
            # projection.
            @inbounds for k in 1:nz
                ρqv_gs = max(
                    zero(FT),
                    ᶜρqt_fv[k] - (
                        max(zero(FT), ᶜρql_fv[k]) +
                        max(zero(FT), ᶜρqi_fv[k]) +
                        max(zero(FT), ᶜρqr_fv[k]) +
                        max(zero(FT), ᶜρqs_fv[k])
                    ),
                )
                qv1_raw = max(
                    zero(FT),
                    ᶜqt1_fv[k] - (
                        max(zero(FT), ᶜql1_fv[k]) +
                        max(zero(FT), ᶜqi1_fv[k]) +
                        max(zero(FT), ᶜqr1_fv[k]) +
                        max(zero(FT), ᶜqs1_fv[k])
                    ),
                )
                ρa1_k = ρa1_in[k]
                qv1_p = ifelse(
                    ρa1_k > ε_num,
                    min(qv1_raw, ρqv_gs / ρa1_k),
                    qv1_raw,
                )

                # Reduce grid-mean ρq_tot to ρq_tot_eff before the
                # flux-divergence solve.
                ρqte_k = ᶜρqt_fv[k] - (ᶜρqr_fv[k] + ᶜρqs_fv[k])
                ᶜρqt_fv[k] = ρqte_k
                ql1_p = _entry_updraft_clamp(ᶜql1_fv[k], ᶜρql_fv[k], ρa1_k)
                qi1_p = _entry_updraft_clamp(ᶜqi1_fv[k], ᶜρqi_fv[k], ρa1_k)
                qte1_p, qte0_p = _entry_updraft_env(
                    qv1_p + ql1_p + qi1_p, ρqte_k, ρa1_k, ρa0_in[k],
                )
                χ1_in[k] = qte1_p
                χ0_in[k] = qte0_p
            end

            # Surface exchange acts on the full `q_tot¹`: in mass-flux form the
            # rain/snow surface mass source carries the environment cell-1
            # values `(qr0_1, qs0_1)`, while in the empty-cell velocity fallback
            # the draft relaxes toward `qt_buoy` from `(qr1_1, qs1_1)`.
            @inbounds begin
                _, _, _, is_empty_1 = _updraft_row_masses(
                    F1_full_fv,
                    ᶜJ_fv[1],
                    ᶜρ_fv[1],
                    ρa1_in[1],
                    ᶜρa1_fv[1],
                    E_sfc,
                    Δt,
                    1,
                    nz,
                )
                qr1_1_p, qr0_1_p = _entry_updraft_env(
                    ᶜqr1_fv[1], ᶜρqr_fv[1], ρa1_in[1], ρa0_in[1],
                )
                qs1_1_p, qs0_1_p = _entry_updraft_env(
                    ᶜqs1_fv[1], ᶜρqs_fv[1], ρa1_in[1], ρa0_in[1],
                )
                qt_buoy_eff =
                    qt_buoy - (
                        is_empty_1 ? (qr1_1_p + qs1_1_p) :
                        (max(zero(FT), qr0_1_p) + max(zero(FT), qs0_1_p))
                    )
            end
        else
            @inbounds for k in 1:nz
                qt1_p, qt0_p = _entry_updraft_env(
                    ᶜqt1_fv[k], ᶜρqt_fv[k], ρa1_in[k], ρa0_in[k],
                )
                χ1_in[k] = qt1_p
                χ0_in[k] = qt0_p
            end
        end

        # 1) q_tot_eff = q_tot - q_rai - q_sno (x0 saved into u1_blk for η)
        _solve_and_commit_edmf_var!(
            ᶜqt1_fv,
            ᶜρqt_fv,
            u1_blk,
            A0_qt_fv,
            ᶜρqt_fv,
            G0_fv,
            jf_extra_fv,
            ctx,
            (;
                apply_diff = true,
                apply_sfc = sw.has_sfc,
                has_jf_extra = false,
                save_x0 = true,
                limit_pos = true,
            ),
            (; JF_sfc = JF_sfc_q, r_sfc_1, ρ1_1, χ_buoyant = qt_buoy_eff),
            HasTailEntr,
            tail_qt_fv,
        )

        if HasBlend
            @inbounds for f in 2:nz
                A0_qv_fv[f] = -G0_fv[f] * (u1_blk[f] - u1_blk[f - 1])
            end
        end
    end

    # 2) Energy: solve intensive updraft `mse¹` directly with buoyancy work and
    # `mse_eff¹` diffusion, then solve conservative grid-mean `ρh_tot` with
    # `η¹ = mse¹ + K¹` and full subdomain enthalpy diffusion. `A0_ql_fv` is
    # free until Step 3 and holds `jf_p1_fv` here and `A0_η_fv` below.
    jf_p1_fv = A0_ql_fv
    @inbounds begin
        jf_p1_fv[1] = zero(FT)
        jf_p1_fv[nz + 1] = zero(FT)
        jf_extra_fv[1] = zero(FT)
        jf_extra_fv[nz + 1] = zero(FT)
        if nz >= 2
            hd0_lo = zero(FT)
            q0_lo = zero(FT)
            K0_lo = zero(FT)
            qr0_lo = zero(FT)
            qs0_lo = zero(FT)
            hld0_lo = zero(FT)
            hid0_lo = zero(FT)
            if sw.has_env_diff
                T0_1 = ᶜT0_fv[1]
                hd0_1 = TD.enthalpy_dry(tps, T0_1)
                hd0_lo = hd0_1 + ᶜΦ_fv[1]
                q0_lo = HasQ ? u1_blk[1] : zero(FT)
                K0_lo = ᶜK0_fv[1]
                if has_qp
                    _, qr0_lo = _entry_updraft_env(
                        ᶜqr1_fv[1], ᶜρqr_fv[1], ρa1_in[1], ρa0_in[1],
                    )
                    _, qs0_lo = _entry_updraft_env(
                        ᶜqs1_fv[1], ᶜρqs_fv[1], ρa1_in[1], ρa0_in[1],
                    )
                    hld0_lo = TD.enthalpy_liquid(tps, T0_1) - hd0_1
                    hid0_lo = TD.enthalpy_ice(tps, T0_1) - hd0_1
                end
            end

            hd1_lo = zero(FT)
            qt1_lo = zero(FT)
            qr1_lo = zero(FT)
            qs1_lo = zero(FT)
            hld1_lo = zero(FT)
            hid1_lo = zero(FT)
            if sw.has_updraft_diff
                T1_1 = ᶜT1_fv[1]
                hd1_1 = TD.enthalpy_dry(tps, T1_1)
                hd1_lo = hd1_1 + ᶜΦ_fv[1]
                qt1_lo = HasQ ? ᶜqt1_fv[1] : zero(FT)
                if has_qp
                    qr1_lo = ᶜqr1_fv[1]
                    qs1_lo = ᶜqs1_fv[1]
                    hld1_lo = TD.enthalpy_liquid(tps, T1_1) - hd1_1
                    hid1_lo = TD.enthalpy_ice(tps, T1_1) - hd1_1
                end
            end

            for f in 2:nz
                jf_c0_f = zero(FT)
                jf_p1_f = zero(FT)
                jf_c1_dq_f = zero(FT)
                if sw.has_env_diff
                    T0_hi = ᶜT0_fv[f]
                    hd0_hi_raw = TD.enthalpy_dry(tps, T0_hi)
                    hd0_hi = hd0_hi_raw + ᶜΦ_fv[f]
                    hd0_f = (hd0_lo + hd0_hi) / 2
                    q0_hi = HasQ ? u1_blk[f] : zero(FT)
                    dq0_f = HasQ ? (q0_hi - q0_lo) : zero(FT)
                    K0_hi = ᶜK0_fv[f]
                    corr0 = -(K0_hi - K0_lo) + hd0_f * dq0_f
                    hd0_lo = hd0_hi
                    q0_lo = q0_hi
                    K0_lo = K0_hi
                    if has_qp
                        _, qr0_hi = _entry_updraft_env(
                            ᶜqr1_fv[f], ᶜρqr_fv[f], ρa1_in[f], ρa0_in[f],
                        )
                        _, qs0_hi = _entry_updraft_env(
                            ᶜqs1_fv[f], ᶜρqs_fv[f], ρa1_in[f], ρa0_in[f],
                        )
                        qp_corr0_f, hld0_lo, hid0_lo = _precip_enthalpy_diff(
                            tps,
                            T0_hi,
                            hd0_hi_raw,
                            hld0_lo,
                            hid0_lo,
                            qr0_lo,
                            qr0_hi,
                            qs0_lo,
                            qs0_hi,
                        )
                        corr0 -= qp_corr0_f
                        if HasBlend
                            A1_qv_fv[f] = qp_corr0_f
                        end
                        qr0_lo = qr0_hi
                        qs0_lo = qs0_hi
                    end
                    jf_c0_f = -G0_fv[f] * corr0
                end
                if sw.has_updraft_diff
                    T1_hi = ᶜT1_fv[f]
                    hd1_hi_raw = TD.enthalpy_dry(tps, T1_hi)
                    hd1_hi = hd1_hi_raw + ᶜΦ_fv[f]
                    hd1_f = (hd1_lo + hd1_hi) / 2
                    qt1_hi = HasQ ? ᶜqt1_fv[f] : zero(FT)
                    dq1_f = HasQ ? (qt1_hi - qt1_lo) : zero(FT)
                    hd1_lo = hd1_hi
                    qt1_lo = qt1_hi
                    if has_qp
                        qr1_hi = ᶜqr1_fv[f]
                        qs1_hi = ᶜqs1_fv[f]
                        qp_corr1_f, hld1_lo, hid1_lo = _precip_enthalpy_diff(
                            tps,
                            T1_hi,
                            hd1_hi_raw,
                            hld1_lo,
                            hid1_lo,
                            qr1_lo,
                            qr1_hi,
                            qs1_lo,
                            qs1_hi,
                        )
                        jf_p1_f = G1_fv[f] * qp_corr1_f
                        qr1_lo = qr1_hi
                        qs1_lo = qs1_hi
                    end
                    jf_c1_dq_f = -G1_fv[f] * hd1_f * dq1_f
                end
                jf_p1_fv[f] = jf_p1_f
                jf_extra_fv[f] = jf_c0_f + jf_p1_f + jf_c1_dq_f
            end
        end
    end

    @inbounds for k in 1:nz
        mse1_old_k = ᶜmse1_fv[k]
        ρh_tot_k = ᶜρe_fv[k] + ᶜp_fv[k]
        d00[k] = AdvanceGM ? (ᶜρe_fv[k] - ᶜρ_fv[k] * ᶜΦ_fv[k]) : ρh_tot_k
        χ1_in[k] = mse1_old_k
        χ0_in[k] =
            ((ρh_tot_k - ᶜρ_fv[k] * ᶜK_fv[k]) - ρa1_in[k] * mse1_old_k) /
            max(ρa0_in[k], ε)
        extra_src1_col[k] = if has_qp && sw.has_updraft_diff && ᶜρa1_fv[k] > ε_num
            b_work_col[k] -
            (jf_p1_fv[k + 1] - jf_p1_fv[k]) / (ᶜJ_fv[k] * ᶜρa1_fv[k])
        else
            b_work_col[k]
        end
    end

    _solve_edmf_updraft_var_factored!(
        ᶜmse1_fv,
        extra_src1_col,
        ctx,
        (; apply_sfc = sw.has_sfc, has_extra_src1 = true, limit_pos = false),
        (; JF_sfc = JF_sfc_h, r_sfc_1, ρ1_1, χ_buoyant = mse_buoy),
    )

    # The environment total enthalpy is `η⁰ = mse⁰ + K⁰` with `K⁰` from `u⁰`.
    # Under `!AdvanceGM`, the conserved variable is `ρ h_tot` with storage
    # offset `ρ K - ρa¹ K¹ - ρa⁰ K⁰`. Under `AdvanceGM`, the conserved variable
    # is `ρ (e_tot - Φ) = ρa¹ η¹ + ρa⁰ η⁰ + δ_K - ρ_adv Φ - p`, and
    # `-F̃ ψ_don(F̃)` with `ψ = Φ + p / ρ_adv` is added to `jf_extra_fv` so that
    # `F¹ = 0` reduces identically to resolved transport of `s⁰ = e_tot - Φ`
    # while `F̃ = 0` preserves uniform `η`. `χ1_in` (free after the `mse¹`
    # solve) holds `s⁰_in` (`η⁰_in` under `!AdvanceGM`), `wk.x1` (free until
    # Step 3) holds `η⁰_in`, and `extra_src1_col` holds `ψ` when `AdvanceGM`.
    psi_fv = extra_src1_col
    @inbounds for k in 1:nz
        η1_L_fv[k] = ᶜmse1_fv[k] + ᶜK1_fv[k]
        η0_in_k = χ0_in[k] + ᶜK0_fv[k]
        if AdvanceGM
            ρ_adv_k = ᶜρa1_fv[k] + ρa0_new[k]
            ψ_k = ᶜΦ_fv[k] + ᶜp_fv[k] / max(ρ_adv_k, ε)
            ψ_in_k = ᶜΦ_fv[k] + ᶜp_fv[k] / max(ᶜρ_fv[k], ε)
            psi_fv[k] = ψ_k
            wk.x1[k] = η0_in_k
            χ1_in[k] = η0_in_k - ψ_in_k
            χ0_in[k] =
                (
                    ρ_adv_k * ᶜK_fv[k] - ᶜρa1_fv[k] * ᶜK1_fv[k] -
                    ρa0_new[k] * ᶜK0_fv[k]
                ) - ρ_adv_k * ᶜΦ_fv[k] - ᶜp_fv[k]
        else
            χ1_in[k] = η0_in_k
            χ0_in[k] =
                ᶜρ_fv[k] * ᶜK_fv[k] - ᶜρa1_fv[k] * ᶜK1_fv[k] -
                ρa0_new[k] * ᶜK0_fv[k]
        end
    end
    @inbounds if AdvanceGM && nz >= 2
        for f in 2:nz
            JF_gm_f = JF1_gm_fv[f] + JF0_gm_fv[f]
            ψ_don = ifelse(JF_gm_f >= zero(FT), psi_fv[f - 1], psi_fv[f])
            jf_extra_fv[f] -= JF_gm_f * ψ_don
        end
    end

    A0_η_fv = A0_ql_fv
    _solve_and_commit_edmf_gm_var!(
        ᶜρe_fv,
        χ1_in,
        A0_η_fv,
        d00,
        η1_L_fv,
        ᶜmse1_fv,
        χ1_in,
        G0_fv,
        jf_extra_fv,
        ctx,
        (;
            limit_pos = false,
            apply_diff = true,
            apply_sfc = sw.has_sfc,
            has_jf_extra = true,
            save_x0 = false,
        ),
        JF_sfc_h,
        true,
        χ0_in,
        AdvanceGM,
        psi_fv,
        wk.x1,
    )
    @inbounds for k in 1:nz
        dt_J = Δt / ᶜJ_fv[k]
        ᶜρe_fv[k] = if AdvanceGM
            ᶜρe_fv[k] + (ᶜρa1_fv[k] + ρa0_new[k]) * ᶜΦ_fv[k] -
            dt_J * (A0_η_fv[k + 1] - A0_η_fv[k])
        else
            ᶜρe_fv[k] - ᶜp_fv[k] - dt_J * (A0_η_fv[k + 1] - A0_η_fv[k])
        end
    end

    @inbounds if HasBlend
        A1_qv_fv[1] = zero(FT)
        A1_qv_fv[nz + 1] = zero(FT)
        if nz >= 2
            T0_1 = ᶜT0_fv[1]
            hvd0_lo = TD.enthalpy_vapor(tps, T0_1) - TD.enthalpy_dry(tps, T0_1)
            x0_lo = wk.x0[1]
            K0_lo = ᶜK0_fv[1]
            qv0_lo = u1_blk[1]
            for f in 2:nz
                T0_hi = ᶜT0_fv[f]
                hvd0_hi =
                    TD.enthalpy_vapor(tps, T0_hi) - TD.enthalpy_dry(tps, T0_hi)
                x0_hi = wk.x0[f]
                K0_hi = ᶜK0_fv[f]
                qv0_hi = u1_blk[f]
                # Reuse the rain/snow enthalpy-gradient term cached during the
                # energy flux loop above when `sw.has_env_diff && has_qp`.
                qp_corr0_f = (sw.has_env_diff && has_qp) ? A1_qv_fv[f] : zero(FT)
                A1_qv_fv[f] =
                    -G0_fv[f] * (
                        (x0_hi - x0_lo) -
                        (K0_hi - K0_lo) -
                        ((hvd0_lo + hvd0_hi) / 2) * (qv0_hi - qv0_lo) -
                        qp_corr0_f
                    )
                x0_lo = x0_hi
                K0_lo = K0_hi
                qv0_lo = qv0_hi
                hvd0_lo = hvd0_hi
            end
        end
    end

    if HasQ && HasNonEquil
        # 3) q_lcl, q_icl (with optional donor-limited blended flux when
        # 1M + ρtke). `d00`, `extra_src1_col`, `η1_L_fv`, `u1_blk` are free
        # after the energy solve and blended-flux setup above.
        sp = (;
            Yc_col,
            edmf_col,
            pre_col,
            ᶜΦ_fv,
            ᶜqt1_fv,
            ᶜρqt_fv,
            ᶜql1_fv,
            ᶜqi1_fv,
            ᶜρql_fv,
            ᶜρqi_fv,
            G0_b_fv,
            A0_qv_fv,
            A1_qv_fv,
            jf_extra_fv,
            λ_buf_fv = d00,
            cqt_buf_fv = extra_src1_col,
            csl_buf_fv = η1_L_fv,
            env_buf_fv = u1_blk,
        )
        u2_factored = _solve_edmf_cloud_species!(
            Val(true), Val(HasBlend), sw, ᶜql1_fv, ᶜρql_fv, A0_ql_fv, sp, ctx,
            u2_factored,
        )
        u2_factored = _solve_edmf_cloud_species!(
            Val(false), Val(HasBlend), sw, ᶜqi1_fv, ᶜρqi_fv, A0_qi_fv, sp, ctx,
            u2_factored,
        )
        if sw.couple_updraft_cond
            @inbounds for k in 1:nz
                q1_sum = max(zero(FT), ᶜql1_fv[k]) + max(zero(FT), ᶜqi1_fv[k])
                qte1_pos = max(zero(FT), ᶜqt1_fv[k])
                if q1_sum > qte1_pos
                    sc1 = qte1_pos / max(q1_sum, floatmin(FT))
                    ᶜql1_fv[k] = max(zero(FT), ᶜql1_fv[k]) * sc1
                    ᶜqi1_fv[k] = max(zero(FT), ᶜqi1_fv[k]) * sc1
                end
                ρq_sum = max(zero(FT), ᶜρql_fv[k]) + max(zero(FT), ᶜρqi_fv[k])
                ρqte_pos = max(zero(FT), ᶜρqt_fv[k])
                if ρq_sum > ρqte_pos
                    scg = ρqte_pos / max(ρq_sum, floatmin(FT))
                    ᶜρql_fv[k] = max(zero(FT), ᶜρql_fv[k]) * scg
                    ᶜρqi_fv[k] = max(zero(FT), ᶜρqi_fv[k]) * scg
                end
            end
        end

        # 4) Vapor nonnegativity guard on `A_qv = A0_qt_eff - A0_ql - A0_qi`
        @inbounds if nz >= 2
            for f in 1:(nz + 1)
                A0_qv_fv[f] = A0_qt_fv[f] - A0_ql_fv[f] - A0_qi_fv[f]
            end
            for k in 1:nz
                ρqv_L_k = max(zero(FT), ᶜρqt_fv[k] - ᶜρql_fv[k] - ᶜρqi_fv[k])
                P_qv_k =
                    Δt *
                    (max(zero(FT), A0_qv_fv[k + 1]) + max(zero(FT), -A0_qv_fv[k]))
                wk.r0[k] = zalesak_ratio(P_qv_k, ᶜJ_fv[k] * ρqv_L_k)
            end
            for f in 2:nz
                A_qv_f = A0_qv_fv[f]
                if A_qv_f != zero(FT)
                    d_idx = ifelse(A_qv_f >= zero(FT), f - 1, f)
                    r_qv = wk.r0[d_idx]
                    if r_qv < one(FT)
                        A0_qt_fv[f] *= r_qv
                        A0_ql_fv[f] *= r_qv
                        A0_qi_fv[f] *= r_qv
                    end
                end
            end
        end

        # 5) Precipitation species (`q_rai`, `q_sno`), which do not diffuse.
        # `A0_qv_fv` is free after Step 4 and serves as the scratch FCT buffer.
        u3_factored = !sw.has_updraft_diff && u2_factored
        e2_factored = !sw.has_env_diff
        u3_factored, e2_factored = _step_edmf_precip_species!(
            ᶜqr1_fv, ᶜρqr_fv, A0_qv_fv, ᶜqt1_fv, ᶜρqt_fv, A0_qt_fv, ctx,
            u3_factored, e2_factored,
        )
        _step_edmf_precip_species!(
            ᶜqs1_fv, ᶜρqs_fv, A0_qv_fv, ᶜqt1_fv, ᶜρqt_fv, A0_qt_fv, ctx,
            u3_factored, e2_factored,
        )
    end

    # Commit environment FCT flux corrections with conservative nonnegativity
    # repair and update ρ.
    z0 = zero(FT)
    if HasQ
        if AdvanceGM
            @inbounds for k in 1:nz
                ρ_adv_k = ᶜρa1_fv[k] + ρa0_new[k]
                χ1_in[k] = ᶜρqt_fv[k] / max(ρ_adv_k, ε)
            end
        end
        if HasNonEquil
            _commit_fct_and_repair_nonneg!(
                ᶜρql_fv, ᶜql1_fv, A0_ql_fv, ᶜρa1_fv, ᶜJ_fv, Δt, nz,
            )
            _commit_fct_and_repair_nonneg!(
                ᶜρqi_fv, ᶜqi1_fv, A0_qi_fv, ᶜρa1_fv, ᶜJ_fv, Δt, nz,
            )
        end
        _commit_fct_and_repair_nonneg!(
            ᶜρqt_fv, ᶜqt1_fv, A0_qt_fv, ᶜρa1_fv, ᶜJ_fv, Δt, nz,
        )

        # Update total density: under `!AdvanceGM`, add the realized SGS,
        # diffusive, and surface Δ(ρq_tot) so dry-air density `ρ - ρq_tot` is
        # conserved cell-wise. Under `AdvanceGM`, advance `ρ` to `ρ_adv` plus
        # the SGS, diffusive, and surface water flux (subtracting the resolved
        # water flux `F̃ q̂_t` already carried by `ρ_adv`), conserving column
        # dry-air mass and vanishing for uniform `q_tot` or draft-free flow.
        if AdvanceGM
            # `χ1_in` holds the low-order grid-mean `qt_gm_L` saved before the
            # environment FCT correction so `Φ_res` matches `Φ⁰_gm + A0_qt`
            # identically in draft-free columns (`ρ == ρ_adv`).
            qt_gm_fv = χ1_in
            qt_gm_in_fv = χ0_in
            ρ_adv_fv = d00
            JF_gm_l = A0_qv_fv
            A_res_fv = A1_qv_fv
            @inbounds begin
                for k in 1:nz
                    ρ_adv_fv[k] = ᶜρa1_fv[k] + ρa0_new[k]
                    qt_gm_in_fv[k] = Δρ_col_fv[k] / max(ᶜρ_fv[k], ε)
                end
                JF_gm_l[1] = z0
                JF_gm_l[nz + 1] = z0
                for f in 2:nz
                    JF_gm_l[f] = JF1_gm_fv[f] + JF0_gm_fv[f]
                end
            end
            _compute_env_fct_corr!(
                A_res_fv,
                qt_gm_fv,
                qt_gm_in_fv,
                JF_gm_l,
                ρ_adv_fv,
                ᶜJ_fv,
                wk.Φ1,
                wk.r0,
                wk.r1,
                Δt,
                nz,
                true,
                Val(GMOrder),
            )
            @inbounds begin
                Φ_res_bot = z0
                for k in 1:nz
                    Φ_res_top = if k < nz
                        F_f = JF_gm_l[k + 1]
                        max(z0, F_f) * qt_gm_fv[k] +
                        min(z0, F_f) * qt_gm_fv[k + 1] +
                        A_res_fv[k + 1]
                    else
                        z0
                    end
                    ᶜρ_fv[k] =
                        ρ_adv_fv[k] +
                        (ᶜρqt_fv[k] - Δρ_col_fv[k]) +
                        (Δt / ᶜJ_fv[k]) * (Φ_res_top - Φ_res_bot)
                    Φ_res_bot = Φ_res_top
                end
            end
        else
            @inbounds for k in 1:nz
                ᶜρ_fv[k] += ᶜρqt_fv[k] - Δρ_col_fv[k]
            end
        end
    elseif AdvanceGM
        @inbounds for k in 1:nz
            ᶜρ_fv[k] = ᶜρa1_fv[k] + ρa0_new[k]
        end
    end

    return nothing
end

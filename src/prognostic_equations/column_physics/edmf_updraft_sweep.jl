function (sw::EDMFUpdraftPicardSweep{
    HasQ,
    HasNonEquil,
    FtildeMode,
    HasTailEntr,
    UpdUpwMode,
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
    UpdUpwMode,
}
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    ε = eps(FT)
    tps = _unwrapped(sw.thermo_params)
    tcp = sw.turbconv_params

    ᶜρ_fv = Fields.field_values(Yc_col.ρ)
    ᶜρe_fv = Fields.field_values(Yc_col.ρe_tot)
    ᶜρtke_fv = Fields.field_values(Yc_col.ρtke)
    sgs1 = Yc_col.sgsʲs.:(1)
    ᶜρa1_fv = Fields.field_values(sgs1.ρa)
    ᶜmse1_fv = Fields.field_values(sgs1.mse)
    ᶠu31_fv = Fields.field_values(Yf_col.sgsʲs.:(1).u₃)

    ᶜlg_col = Fields.local_geometry_field(Yc_col)
    ᶠlg_col = Fields.local_geometry_field(Yf_col)
    ᶜlg_fv = Fields.field_values(ᶜlg_col)
    g_ᶜJ = Fields.field_values(ᶜlg_col.J)
    ᶜz_fv = Fields.field_values(ᶜlg_col.coordinates.z)
    ᶠlg_fv = Fields.field_values(ᶠlg_col)
    ᶠz_fv = Fields.field_values(ᶠlg_col.coordinates.z)
    z_sfc_val = @inbounds ᶠz_fv[1]
    g_ᶠdz = Fields.field_values(geom_col.ᶠdz)
    ᶜΦ_fv = Fields.field_values(geom_col.ᶜΦ)
    ᶠgradΦ_fv = Fields.field_values(geom_col.ᶠgradᵥ_ᶜΦ)
    ᶜgradΦ_fv = Fields.field_values(geom_col.ᶜgradᵥ_ᶠΦ)
    ᶠuh3_fv = Fields.field_values(geom_col.ᶠuₕ³)
    ᶜK_fv = Fields.field_values(pre_col.ᶜK)
    sfc_col = pre_col.sfc
    ᶜT0_fv = Fields.field_values(edmf_col.ᶜT0)
    g_ᶜρ1 = Fields.field_values(edmf_col.ᶜρ1)
    g_ᶜρ_diff1 = Fields.field_values(edmf_col.ᶜρ_diff1)
    ᶜρ_ref_excess_fv = Fields.field_values(edmf_col.ᶜρ_ref_excess)
    g_ᶜevs = Fields.field_values(edmf_col.ᶜevs1)
    g_ᶜenr = Fields.field_values(edmf_col.ᶜenr1)
    ᶠK_h_fv = Fields.field_values(pre_col.ᶠK_h)
    tail_fvs = if HasTailEntr
        (
            Fields.field_values(edmf_col.ᶜqt0),
            Fields.field_values(edmf_col.ᶜql0),
            Fields.field_values(edmf_col.ᶜqi0),
            Fields.field_values(edmf_col.ᶜTT),
            Fields.field_values(edmf_col.ᶜqq),
            Fields.field_values(edmf_col.ᶜcorr),
        )
    else
        ()
    end

    nz = Spaces.nlevels(axes(Yc_col.ρ))

    # Inter-sweep outputs for `EDMFTwoStreamScalarSweep` and the extra-scalar
    # sweeps: the entry area densities are written with the entry state, the
    # others once at exit. All intra-sweep buffers live in thread-local
    # `MVector`s (warp-coalesced local memory on GPUs).
    g_ρa1_in = Fields.field_values(scratch_col.ρa1_in)
    g_ρa0_in = Fields.field_values(scratch_col.ρa0_in)
    g_ε_tot = Fields.field_values(scratch_col.ρa1_prev)
    g_ρa0_new = Fields.field_values(scratch_col.ρa0_new)
    g_b_work = Fields.field_values(scratch_col.E_col)
    g_tail_qt = Fields.field_values(scratch_col.empty_reg)
    g_V1 = Fields.field_values(scratch_col.JF1)
    JF1_rel_fv = Fields.field_values(scratch_col.JF1_rel)
    JF0_rel_fv = Fields.field_values(scratch_col.JF0_rel)
    α_face_fv = Fields.field_values(scratch_col.α_face)

    ρa1_in = _col_local_buf(FT, ᶜρ_fv)
    ρa0_in = _col_local_buf(FT, ᶜρ_fv)
    ρa1_cur = _col_local_buf(FT, ᶜρ_fv)
    ᶜρ_l = _col_local_buf(FT, ᶜρ_fv)
    ᶜJ_fv = _col_local_buf(FT, ᶜρ_fv)
    ᶜρ1_fv = _col_local_buf(FT, ᶜρ_fv)
    ᶜρ_diff1_fv = _col_local_buf(FT, ᶜρ_fv)
    ᶜevs_fv = _col_local_buf(FT, ᶜρ_fv)
    ᶜenr_fv = _col_local_buf(FT, ᶜρ_fv)
    ᶠdz_fv = _face_local_buf(FT, ᶜρ_fv)
    ε_tot_fv = _col_local_buf(FT, ᶜρ_fv)
    b_work_col = _col_local_buf(FT, ᶜρ_fv)
    tail_qt_fv = _col_local_buf(FT, ᶜρ_fv)
    JF1_fv = _face_local_buf(FT, ᶜρ_fv)
    u3_in = _face_local_buf(FT, ᶜρ_fv)
    u3_new = _face_local_buf(FT, ᶜρ_fv)
    G1_fv = _face_local_buf(FT, ᶜρ_fv)
    diag1_fv = _col_local_buf(FT, ᶜρ_fv)
    upper1_fv = _col_local_buf(FT, ᶜρ_fv)
    diag0_fv = _col_local_buf(FT, ᶜρ_fv)
    upper0_fv = _col_local_buf(FT, ᶜρ_fv)
    lower0_fv = _col_local_buf(FT, ᶜρ_fv)
    d00 = _col_local_buf(FT, ᶜρ_fv)
    u1_blk = _col_local_buf(FT, ᶜρ_fv)
    r1_blk = _col_local_buf(FT, ᶜρ_fv)
    r0_blk = _col_local_buf(FT, ᶜρ_fv)
    x0_blk = _col_local_buf(FT, ᶜρ_fv)
    η1_L_fv = _col_local_buf(FT, ᶜρ_fv)
    ρη_L_fv = _col_local_buf(FT, ᶜρ_fv)

    # Surface scalar BC values (single-level horizontal data layouts)
    @inbounds begin
        E_sfc = max(zero(FT), edmf_col.sfc_mf_src[])
        mse_buoy = edmf_col.sfc_mse_buoy[]
        qt_buoy = HasQ ? edmf_col.sfc_qt_buoy[] : zero(FT)
        JF_sfc_q = if sw.has_sfc && HasQ
            if sw.is_standalone
                ρqt_eff_1 = if HasNonEquil
                    Fields.field_values(Yc_col.ρq_tot)[1] - (
                        Fields.field_values(Yc_col.ρq_rai)[1] +
                        Fields.field_values(Yc_col.ρq_sno)[1]
                    )
                else
                    Fields.field_values(Yc_col.ρq_tot)[1]
                end
                _cap_standalone_sfc_moisture_flux!(
                    sfc_col.ρ_flux_q_tot,
                    sfc_col.ρ_flux_h_tot,
                    sfc_col.T_sfc,
                    ᶠlg_fv[1],
                    g_ᶜJ[1] * ρqt_eff_1,
                    Δt,
                    tps,
                    sw.is_prescribed_sfc,
                )
            else
                surface_c3_flux_factor(ᶠlg_fv[1]) *
                _c3_scalar(sfc_col.ρ_flux_q_tot[])
            end
        else
            zero(FT)
        end
        JF_sfc_h =
            sw.has_sfc ?
            surface_c3_flux_factor(ᶠlg_fv[1]) *
            _c3_scalar(sfc_col.ρ_flux_h_tot[]) : zero(FT)
    end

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

    # Step 1: Picard predictor rounds (`u₃¹ → ρa¹ → updraft scalars and 1M
    # phase relaxation → ρ_diff¹`), then final `u₃¹` and 2-pass `ρa¹` solves.
    V1_fv = JF1_fv
    ᶜp_fv = Fields.field_values(pre_col.ᶜp)
    ᶜT1_fv = Fields.field_values(pre_col.ᶜT1)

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
    for _picard in 0:n_picard
        _step_edmf_u3_and_rhoa!(sw, u3_out, u3_state, u3_geom, u3_wk)
        _picard == n_picard && break

        @inbounds begin
            V1_fv[1] = zero(FT)
            V1_fv[nz + 1] = zero(FT)
            G1_fv[1] = zero(FT)
            G1_fv[nz + 1] = zero(FT)
            for f in 2:nz
                V1_fv[f] =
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

        ᶜqt1_p_fv = HasQ ? Fields.field_values(sgs1.q_tot) : ᶜmse1_fv
        ᶜρqt_p_fv = HasQ ? Fields.field_values(Yc_col.ρq_tot) : ᶜρe_fv
        _picard_edmf_thermo_step!(
            Val(HasQ),
            Val(HasTailEntr),
            mse1_p,
            qt1_p,
            ᶜmse1_fv,
            ᶜqt1_p_fv,
            ᶜρqt_p_fv,
            ᶜρe_fv,
            ᶜp_fv,
            ᶜρ_fv,
            ᶜK_fv,
            b_work_col,
            tail_qt_fv,
            ρa1_in,
            ρa0_in,
            ρa1_cur,
            V1_fv,
            ε_tot_fv,
            G1_fv,
            ᶜJ_fv,
            upper1_fv,
            r1_blk,
            diag1_fv,
            sw.has_updraft_diff,
            sw.has_sfc,
            Δt,
            nz,
            (;
                JF_sfc_h,
                JF_sfc_q,
                r_sfc_1 = r_sfc_p,
                ρ1_1 = ρ1_1_p,
                mse_buoy,
                qt_buoy,
            ),
            Val(UpdUpwMode),
        )

        if HasQ && HasNonEquil
            ᶜql1_sgs = Fields.field_values(sgs1.q_lcl)
            ᶜρql_gs = Fields.field_values(Yc_col.ρq_lcl)
            ᶜqi1_sgs = Fields.field_values(sgs1.q_icl)
            ᶜρqi_gs = Fields.field_values(Yc_col.ρq_icl)
            ᶜqr1_sgs = Fields.field_values(sgs1.q_rai)
            ᶜρqr_gs = Fields.field_values(Yc_col.ρq_rai)
            ᶜqs1_sgs = Fields.field_values(sgs1.q_sno)
            ᶜρqs_gs = Fields.field_values(Yc_col.ρq_sno)
            _picard_edmf_species_pair_step!(
                ql1_p,
                qi1_p,
                ᶜql1_sgs,
                ᶜρql_gs,
                ᶜqi1_sgs,
                ᶜρqi_gs,
                sw.has_updraft_diff,
                ρa1_in,
                ρa0_in,
                ρa1_cur,
                V1_fv,
                ε_tot_fv,
                G1_fv,
                ᶜJ_fv,
                upper1_fv,
                r1_blk,
                diag1_fv,
                Δt,
                nz,
                Val(UpdUpwMode),
            )
            _picard_edmf_species_pair_step!(
                qr1_p,
                qs1_p,
                ᶜqr1_sgs,
                ᶜρqr_gs,
                ᶜqs1_sgs,
                ᶜρqs_gs,
                false,
                ρa1_in,
                ρa0_in,
                ρa1_cur,
                V1_fv,
                ε_tot_fv,
                G1_fv,
                ᶜJ_fv,
                upper1_fv,
                r1_blk,
                diag1_fv,
                Δt,
                nz,
                Val(UpdUpwMode),
            )
            if !(sw.cmp === nothing)
                mp_1m_p = _unwrapped(sw.cmp)
                if _compute_updraft_1m_relax!(
                    Val(true),
                    η1_L_fv,
                    ρη_L_fv,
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
                    _picard_edmf_species_relax_step!(
                        ql1_p,
                        ᶜql1_sgs,
                        ᶜρql_gs,
                        η1_L_fv,
                        ρη_L_fv,
                        sw.has_updraft_diff,
                        ρa1_in,
                        ρa0_in,
                        ρa1_cur,
                        V1_fv,
                        ε_tot_fv,
                        G1_fv,
                        ᶜJ_fv,
                        upper1_fv,
                        r1_blk,
                        Δt,
                        nz,
                        Val(UpdUpwMode),
                    )
                end
                if _compute_updraft_1m_relax!(
                    Val(false),
                    η1_L_fv,
                    ρη_L_fv,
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
                    _picard_edmf_species_relax_step!(
                        qi1_p,
                        ᶜqi1_sgs,
                        ᶜρqi_gs,
                        η1_L_fv,
                        ρη_L_fv,
                        sw.has_updraft_diff,
                        ρa1_in,
                        ρa0_in,
                        ρa1_cur,
                        V1_fv,
                        ε_tot_fv,
                        G1_fv,
                        ᶜJ_fv,
                        upper1_fv,
                        r1_blk,
                        Δt,
                        nz,
                        Val(UpdUpwMode),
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
                sa1 = TD.saturation_adjustment(tps, TD.ph(), p_k, h1_k, qt_nn)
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
            ᶜρ_diff1_fv[k] = (ρ1_k - ᶜρ_fv[k] - ᶜρ_ref_excess_fv[k]) / ρ1_k
        end
    end

    # Write final u₃¹, relative SGS mass fluxes `JF1_rel = -JF0_rel`,
    # contravariant updraft volume flux `V1_fv`, and SGS flux weight
    # `α_face_fv` (`_draft_relative_face_fluxes`).
    ᶠF̃_fv = FtildeMode === :gm_flux ? Fields.field_values(pre_col.ᶠF̃) : ᶠK_h_fv
    ᶠu3_gm_fv =
        FtildeMode === :gm_flux ? ᶠK_h_fv : Fields.field_values(pre_col.ᶠu3_gm)
    @inbounds begin
        JF1_rel_fv[1] = zero(FT)
        JF0_rel_fv[1] = zero(FT)
        g_V1[1] = zero(FT)
        α_face_fv[1] = zero(FT)
        for f in 2:nz
            u3_f = u3_new[f]
            if !sw.advection_test
                ᶠu31_fv[f] = C3(u3_f)
            end
            u3_cont_gm = if FtildeMode === :gm_flux
                Jρ_gm_f =
                    (ᶜρ_fv[f - 1] * ᶜJ_fv[f - 1] + ᶜρ_fv[f] * ᶜJ_fv[f]) / 2
                _extensive_face_flux(ᶠF̃_fv[f], ᶠlg_fv[f]) / max(Jρ_gm_f, ε)
            else
                ᶠu3_gm_fv[f].u³
            end
            u3_cont_1 =
                _draft_face_u3_contravariant(ᶠuh3_fv[f], ᶠlg_fv[f], u3_f)
            F_rel_f, V1_f, W1_f = _draft_relative_face_fluxes(
                JF1_fv[f],
                u3_cont_1,
                u3_cont_gm,
                ρa1_cur[f - 1],
                ρa1_cur[f],
                ᶜρ_fv[f - 1],
                ᶜρ_fv[f],
                ᶜJ_fv[f - 1],
                ᶜJ_fv[f],
                ᶠlg_fv[f].J,
            )
            JF1_rel_fv[f] = sw.has_sgs_mass_flux ? F_rel_f : zero(FT)
            JF0_rel_fv[f] = -JF1_rel_fv[f]
            g_V1[f] = V1_f
            α_face_fv[f] = sw.has_sgs_mass_flux ? W1_f : zero(FT)
        end
        JF1_rel_fv[nz + 1] = zero(FT)
        JF0_rel_fv[nz + 1] = zero(FT)
        g_V1[nz + 1] = zero(FT)
        α_face_fv[nz + 1] = zero(FT)

        for k in 1:nz
            ρa1_k = ρa1_cur[k]
            ᶜρa1_fv[k] = ρa1_k
            g_ρa0_new[k] = ᶜρ_l[k] - ρa1_k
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
    SgsUpwMode,
    UpdUpwMode,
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
    SgsUpwMode,
    UpdUpwMode,
}
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    ε = eps(FT)
    ε_num = ϵ_numerics(FT)
    tps = _unwrapped(sw.thermo_params)

    ᶜρ_fv = Fields.field_values(Yc_col.ρ)
    ᶜρe_fv = Fields.field_values(Yc_col.ρe_tot)
    sgs1 = Yc_col.sgsʲs.:(1)
    g_ᶜρa1 = Fields.field_values(sgs1.ρa)
    ᶜmse1_fv = Fields.field_values(sgs1.mse)
    has_qp = HasQ && HasNonEquil
    ᶜρqt_fv = HasQ ? Fields.field_values(Yc_col.ρq_tot) : ᶜρ_fv
    ᶜqt1_fv = HasQ ? Fields.field_values(sgs1.q_tot) : ᶜmse1_fv
    ᶜρql_fv = has_qp ? Fields.field_values(Yc_col.ρq_lcl) : ᶜρ_fv
    ᶜρqi_fv = has_qp ? Fields.field_values(Yc_col.ρq_icl) : ᶜρ_fv
    ᶜρqr_fv = has_qp ? Fields.field_values(Yc_col.ρq_rai) : ᶜρ_fv
    ᶜρqs_fv = has_qp ? Fields.field_values(Yc_col.ρq_sno) : ᶜρ_fv
    ᶜql1_fv = has_qp ? Fields.field_values(sgs1.q_lcl) : ᶜmse1_fv
    ᶜqi1_fv = has_qp ? Fields.field_values(sgs1.q_icl) : ᶜmse1_fv
    ᶜqr1_fv = has_qp ? Fields.field_values(sgs1.q_rai) : ᶜmse1_fv
    ᶜqs1_fv = has_qp ? Fields.field_values(sgs1.q_sno) : ᶜmse1_fv

    g_ᶜJ = Fields.field_values(Fields.local_geometry_field(Yc_col).J)
    ᶠlg_fv = Fields.field_values(geom_col.ᶠlg)
    ᶠz_fv = Fields.field_values(geom_col.ᶠlg.coordinates.z)
    ᶜΦ_fv = Fields.field_values(geom_col.ᶜΦ)
    ᶜK_fv = Fields.field_values(pre_col.ᶜK)
    sfc_col = pre_col.sfc
    ᶜK1_fv = Fields.field_values(edmf_col.ᶜK1)
    ᶜK0_fv = Fields.field_values(edmf_col.ᶜK0)
    ᶜT0_fv = Fields.field_values(edmf_col.ᶜT0)
    ᶜρ1_fv = Fields.field_values(edmf_col.ᶜρ1)
    ᶠK_h_fv = Fields.field_values(pre_col.ᶠK_h)

    nz = Spaces.nlevels(axes(Yc_col.ρ))

    g_ρa1_in = Fields.field_values(scratch_col.ρa1_in)
    g_ρa0_in = Fields.field_values(scratch_col.ρa0_in)
    g_ε_tot = Fields.field_values(scratch_col.ρa1_prev)
    g_ρa0_new = Fields.field_values(scratch_col.ρa0_new)
    b_work_col = Fields.field_values(scratch_col.E_col)
    tail_qt_fv = Fields.field_values(scratch_col.empty_reg)

    g_V1 = Fields.field_values(scratch_col.JF1)
    g_JF1_rel = Fields.field_values(scratch_col.JF1_rel)
    g_JF0_rel = Fields.field_values(scratch_col.JF0_rel)
    g_α_face = Fields.field_values(scratch_col.α_face)

    # Cache repeatedly-read inter-sweep column inputs once into warp-coalesced
    # thread-local `MVector`s; all intra-sweep scratch lives there too.
    ᶜJ_fv = _col_local_buf(FT, ᶜρ_fv)
    ᶜρa1_fv = _col_local_buf(FT, ᶜρ_fv)
    ρa1_in = _col_local_buf(FT, ᶜρ_fv)
    ρa0_in = _col_local_buf(FT, ᶜρ_fv)
    ε_tot_fv = _col_local_buf(FT, ᶜρ_fv)
    ρa0_new = _col_local_buf(FT, ᶜρ_fv)
    V1_fv = _face_local_buf(FT, ᶜρ_fv)
    JF1_rel_fv = _face_local_buf(FT, ᶜρ_fv)
    JF0_rel_fv = _face_local_buf(FT, ᶜρ_fv)
    α_face_fv = _face_local_buf(FT, ᶜρ_fv)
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
        JF1_rel_fv[f] = g_JF1_rel[f]
        JF0_rel_fv[f] = g_JF0_rel[f]
        α_face_fv[f] = g_α_face[f]
    end

    # All intra-sweep scratch lives in warp-coalesced thread-local `MVector`s.
    G0_fv = _face_local_buf(FT, ᶜρ_fv)
    G1_fv = _face_local_buf(FT, ᶜρ_fv)
    Φ1_fv = _face_local_buf(FT, ᶜρ_fv)
    G0_b_fv = _face_local_buf(FT, ᶜρ_fv)
    jf_extra_fv = _face_local_buf(FT, ᶜρ_fv)

    u1_inv_piv = _col_local_buf(FT, ᶜρ_fv)
    upper1_fv = _col_local_buf(FT, ᶜρ_fv)
    u1_lower = _col_local_buf(FT, ᶜρ_fv)
    e0_inv_piv = _col_local_buf(FT, ᶜρ_fv)
    diag0_fv = _col_local_buf(FT, ᶜρ_fv)
    upper0_fv = _col_local_buf(FT, ᶜρ_fv)
    e0_norm_upper = _col_local_buf(FT, ᶜρ_fv)
    e0_lower = _col_local_buf(FT, ᶜρ_fv)
    u1_norm_upper = _col_local_buf(FT, ᶜρ_fv)
    factored_u = (u1_inv_piv, u1_norm_upper, u1_lower)
    factored_e = (e0_inv_piv, e0_norm_upper, e0_lower)
    d00 = _col_local_buf(FT, ᶜρ_fv)
    extra_src1_col = _col_local_buf(FT, ᶜρ_fv)
    u1_blk = _col_local_buf(FT, ᶜρ_fv)
    r1_blk = _col_local_buf(FT, ᶜρ_fv)
    r0_blk = _col_local_buf(FT, ᶜρ_fv)
    x1_blk = _col_local_buf(FT, ᶜρ_fv)
    x0_blk = _col_local_buf(FT, ᶜρ_fv)
    χ1_in = _col_local_buf(FT, ᶜρ_fv)
    χ0_in = _col_local_buf(FT, ᶜρ_fv)
    η1_L_fv = _col_local_buf(FT, ᶜρ_fv)
    ρη_L_fv = _col_local_buf(FT, ᶜρ_fv)
    Δρ_col_fv = _col_local_buf(FT, ᶜρ_fv)

    A1_qv_fv = _face_local_buf(FT, ᶜρ_fv)
    A0_qv_fv = _face_local_buf(FT, ᶜρ_fv)
    A0_ql_fv = _face_local_buf(FT, ᶜρ_fv)
    A0_qi_fv = _face_local_buf(FT, ᶜρ_fv)
    A0_qr_fv = _face_local_buf(FT, ᶜρ_fv)
    A0_qs_fv = _face_local_buf(FT, ᶜρ_fv)
    A0_qt_fv = _face_local_buf(FT, ᶜρ_fv)
    A0_η_fv = _face_local_buf(FT, ᶜρ_fv)

    @inbounds begin
        E_sfc = max(zero(FT), edmf_col.sfc_mf_src[])
        mse_buoy = edmf_col.sfc_mse_buoy[]
        qt_buoy = HasQ ? edmf_col.sfc_qt_buoy[] : zero(FT)
        JF_sfc_q = if sw.has_sfc && HasQ
            if sw.is_standalone
                ρqt_eff_1 =
                    has_qp ? (ᶜρqt_fv[1] - (ᶜρqr_fv[1] + ᶜρqs_fv[1])) :
                    ᶜρqt_fv[1]
                _cap_standalone_sfc_moisture_flux!(
                    sfc_col.ρ_flux_q_tot,
                    sfc_col.ρ_flux_h_tot,
                    sfc_col.T_sfc,
                    ᶠlg_fv[1],
                    ᶜJ_fv[1] * ρqt_eff_1,
                    Δt,
                    tps,
                    sw.is_prescribed_sfc,
                )
            else
                surface_c3_flux_factor(ᶠlg_fv[1]) *
                _c3_scalar(sfc_col.ρ_flux_q_tot[])
            end
        else
            zero(FT)
        end
        JF_sfc_h =
            sw.has_sfc ?
            surface_c3_flux_factor(ᶠlg_fv[1]) *
            _c3_scalar(sfc_col.ρ_flux_h_tot[]) : zero(FT)

        ρ1_1 = max(ᶜρ1_fv[1], ε)
        r_sfc_1 =
            sw.has_sfc ?
            edmfx_sfc_relaxation_rate(E_sfc, ρa1_in[1], ρ1_1, sw.a_min) : zero(FT)
    end

    # ── Step 2: Face diffusive conductances + decoupled scalar solves ──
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
    _factor_edmf_updraft_matrix!(
        u1_inv_piv,
        u1_norm_upper,
        u1_lower,
        V1_fv,
        G1_fv,
        ε_tot_fv,
        ᶜρa1_fv,
        ᶜJ_fv,
        Δt,
        nz,
        true,
        sw.has_sfc,
        r_sfc_1,
        Val(UpdUpwMode),
    )
    _factor_edmf_env_matrix!(
        e0_inv_piv,
        e0_norm_upper,
        e0_lower,
        ρa0_new,
        JF0_rel_fv,
        G0_fv,
        ᶜJ_fv,
        Δt,
        nz,
        true,
    )
    u2_factored = !(sw.has_sfc && r_sfc_1 != zero(FT))

    wk = (;
        upper1 = upper1_fv,
        diag0 = diag0_fv,
        upper0 = upper0_fv,
        Φ1 = Φ1_fv,
        r1 = r1_blk,
        r0 = r0_blk,
        x1 = x1_blk,
        x0 = x0_blk,
    )

    ᶜp_fv = Fields.field_values(pre_col.ᶜp)
    ᶜT1_fv = Fields.field_values(pre_col.ᶜT1)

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
                qv1_p = ρa1_k > ε_num ? min(qv1_raw, ρqv_gs / ρa1_k) : qv1_raw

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

            # Surface relaxation acts on the full `q_tot¹`, so the cell-1 rain
            # and snow shift the target of `q_tot¹ - q_rai¹ - q_sno¹`.
            @inbounds begin
                qr1_1_p =
                    _entry_updraft_clamp(ᶜqr1_fv[1], ᶜρqr_fv[1], ρa1_in[1])
                qs1_1_p =
                    _entry_updraft_clamp(ᶜqs1_fv[1], ᶜρqs_fv[1], ρa1_in[1])
                qt_buoy_eff = qt_buoy - (qr1_1_p + qs1_1_p)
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
            α_face_fv,
            ᶜρqt_fv,
            χ1_in,
            χ0_in,
            ᶜρa1_fv,
            ρa0_new,
            V1_fv,
            ε_tot_fv,
            JF1_rel_fv,
            JF0_rel_fv,
            G1_fv,
            G0_fv,
            jf_extra_fv,
            ᶜJ_fv,
            ᶠz_fv,
            wk,
            Δt,
            nz,
            (;
                apply_diff = true,
                apply_sfc = sw.has_sfc,
                has_jf_extra = false,
                save_x0 = true,
                limit_pos = true,
            ),
            (; JF_sfc = JF_sfc_q, r_sfc_1, ρ1_1, χ_buoyant = qt_buoy_eff),
            Val(SgsUpwMode),
            Val(UpdUpwMode),
            HasTailEntr,
            tail_qt_fv,
            factored_u,
            factored_e,
        )

        if HasBlend
            @inbounds for f in 2:nz
                A0_qv_fv[f] = -G0_fv[f] * (u1_blk[f] - u1_blk[f - 1])
            end
        end
    end

    # 2) Energy: solve intensive updraft `mse¹` directly with buoyancy work and
    # `mse_eff¹` diffusion, then solve conservative grid-mean `ρh_tot` with
    # `η¹ = mse¹ + K¹` and full subdomain enthalpy diffusion.
    @inbounds begin
        A0_qr_fv[1] = zero(FT)
        A0_qr_fv[nz + 1] = zero(FT)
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
                    inv_ρa0_1 = inv(max(ρa0_in[1], ε))
                    qr0_lo =
                        (ᶜρqr_fv[1] - ρa1_in[1] * max(zero(FT), ᶜqr1_fv[1])) *
                        inv_ρa0_1
                    qs0_lo =
                        (ᶜρqs_fv[1] - ρa1_in[1] * max(zero(FT), ᶜqs1_fv[1])) *
                        inv_ρa0_1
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
                        inv_ρa0_hi = inv(max(ρa0_in[f], ε))
                        ρa1_f = ρa1_in[f]
                        qr0_hi =
                            (ᶜρqr_fv[f] - ρa1_f * max(zero(FT), ᶜqr1_fv[f])) *
                            inv_ρa0_hi
                        qs0_hi =
                            (ᶜρqs_fv[f] - ρa1_f * max(zero(FT), ᶜqs1_fv[f])) *
                            inv_ρa0_hi
                        hld0_hi = TD.enthalpy_liquid(tps, T0_hi) - hd0_hi_raw
                        hid0_hi = TD.enthalpy_ice(tps, T0_hi) - hd0_hi_raw
                        hl_d0_f = (hld0_lo + hld0_hi) / 2
                        hi_d0_f = (hid0_lo + hid0_hi) / 2
                        qp_corr0_f =
                            hl_d0_f * (qr0_hi - qr0_lo) +
                            hi_d0_f * (qs0_hi - qs0_lo)
                        corr0 -= qp_corr0_f
                        if HasBlend
                            A1_qv_fv[f] = qp_corr0_f
                        end
                        qr0_lo = qr0_hi
                        qs0_lo = qs0_hi
                        hld0_lo = hld0_hi
                        hid0_lo = hid0_hi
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
                        hld1_hi = TD.enthalpy_liquid(tps, T1_hi) - hd1_hi_raw
                        hid1_hi = TD.enthalpy_ice(tps, T1_hi) - hd1_hi_raw
                        hl_d1_f = (hld1_lo + hld1_hi) / 2
                        hi_d1_f = (hid1_lo + hid1_hi) / 2
                        jf_p1_f =
                            G1_fv[f] * (
                                hl_d1_f * (qr1_hi - qr1_lo) +
                                hi_d1_f * (qs1_hi - qs1_lo)
                            )
                        qr1_lo = qr1_hi
                        qs1_lo = qs1_hi
                        hld1_lo = hld1_hi
                        hid1_lo = hid1_hi
                    end
                    jf_c1_dq_f = -G1_fv[f] * hd1_f * dq1_f
                end
                A0_qr_fv[f] = jf_p1_f
                jf_extra_fv[f] = jf_c0_f + jf_p1_f + jf_c1_dq_f
            end
        end
    end

    @inbounds for k in 1:nz
        mse1_old_k = ᶜmse1_fv[k]
        ρh_tot_k = ᶜρe_fv[k] + ᶜp_fv[k]
        d00[k] = ρh_tot_k
        χ1_in[k] = mse1_old_k
        χ0_in[k] =
            ((ρh_tot_k - ᶜρ_fv[k] * ᶜK_fv[k]) - ρa1_in[k] * mse1_old_k) /
            max(ρa0_in[k], ε)
        extra_src1_col[k] = if has_qp && sw.has_updraft_diff && ᶜρa1_fv[k] > ε_num
            b_work_col[k] -
            (A0_qr_fv[k + 1] - A0_qr_fv[k]) / (ᶜJ_fv[k] * ᶜρa1_fv[k])
        else
            b_work_col[k]
        end
    end

    _solve_edmf_updraft_var_factored!(
        ᶜmse1_fv,
        χ1_in,
        χ0_in,
        extra_src1_col,
        ε_tot_fv,
        ᶜJ_fv,
        wk.r1,
        u1_inv_piv,
        u1_norm_upper,
        u1_lower,
        Δt,
        nz,
        (; apply_sfc = sw.has_sfc, has_extra_src1 = true, limit_pos = false),
        (; JF_sfc = JF_sfc_h, r_sfc_1, ρ1_1, χ_buoyant = mse_buoy),
    )

    # The environment carries `mse⁰ + K⁰` with `K⁰` from `u⁰`. It differs from
    # the residual `(ρ h_tot - ρa¹ (mse¹ + K¹)) / ρa⁰` by the storage offset
    # `(ρ K - ρa¹ K¹ - ρa⁰ K⁰) / ρa⁰`.
    @inbounds for k in 1:nz
        η1_L_fv[k] = ᶜmse1_fv[k] + ᶜK1_fv[k]
        χ0_in[k] =
            ᶜρ_fv[k] * ᶜK_fv[k] - ᶜρa1_fv[k] * ᶜK1_fv[k] -
            ρa0_new[k] * ᶜK0_fv[k]
    end

    _solve_and_commit_edmf_gm_var!(
        ρη_L_fv,
        χ1_in,
        A0_η_fv,
        d00,
        η1_L_fv,
        ᶜmse1_fv,
        α_face_fv,
        ᶜρa1_fv,
        ρa0_new,
        JF1_rel_fv,
        JF0_rel_fv,
        G1_fv,
        G0_fv,
        jf_extra_fv,
        ᶜJ_fv,
        ᶠz_fv,
        wk.Φ1,
        wk.diag0,
        wk.upper0,
        wk.r0,
        wk.x0,
        Δt,
        nz,
        (;
            limit_pos = false,
            apply_diff = true,
            apply_sfc = sw.has_sfc,
            has_jf_extra = true,
            save_x0 = false,
        ),
        JF_sfc_h,
        Val(SgsUpwMode),
        true,
        χ0_in,
        factored_e,
    )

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
        u2_factored = _solve_edmf_cloud_species!(
            Val(true), Val(HasBlend), sw, ᶜql1_fv, ᶜρql_fv, A0_ql_fv,
            Yc_col, edmf_col, pre_col, ᶜΦ_fv,
            ᶜqt1_fv, ᶜρqt_fv, ᶜql1_fv, ᶜqi1_fv, ᶜρql_fv, ᶜρqi_fv,
            χ1_in, χ0_in, ρa1_in, ρa0_in, ᶜρa1_fv, ρa0_new, ᶜρ_fv,
            V1_fv, ε_tot_fv, JF1_rel_fv, JF0_rel_fv, G1_fv, G0_fv, G0_b_fv,
            ᶜJ_fv, ᶠz_fv, α_face_fv, A0_qv_fv, A1_qv_fv, jf_extra_fv,
            d00, extra_src1_col, η1_L_fv, u1_blk, wk, Δt, nz,
            factored_u, factored_e, u2_factored,
        )
        u2_factored = _solve_edmf_cloud_species!(
            Val(false), Val(HasBlend), sw, ᶜqi1_fv, ᶜρqi_fv, A0_qi_fv,
            Yc_col, edmf_col, pre_col, ᶜΦ_fv,
            ᶜqt1_fv, ᶜρqt_fv, ᶜql1_fv, ᶜqi1_fv, ᶜρql_fv, ᶜρqi_fv,
            χ1_in, χ0_in, ρa1_in, ρa0_in, ᶜρa1_fv, ρa0_new, ᶜρ_fv,
            V1_fv, ε_tot_fv, JF1_rel_fv, JF0_rel_fv, G1_fv, G0_fv, G0_b_fv,
            ᶜJ_fv, ᶠz_fv, α_face_fv, A0_qv_fv, A1_qv_fv, jf_extra_fv,
            d00, extra_src1_col, η1_L_fv, u1_blk, wk, Δt, nz,
            factored_u, factored_e, u2_factored,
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
                wk.upper0[k] = zalesak_ratio(P_qv_k, ᶜJ_fv[k] * ρqv_L_k)
            end
            for f in 2:nz
                A_qv_f = A0_qv_fv[f]
                if A_qv_f != zero(FT)
                    d_idx = A_qv_f >= zero(FT) ? (f - 1) : f
                    r_qv = wk.upper0[d_idx]
                    if r_qv < one(FT)
                        A0_qt_fv[f] *= r_qv
                        A0_ql_fv[f] *= r_qv
                        A0_qi_fv[f] *= r_qv
                    end
                end
            end
        end

        # 5) Precipitation species (`q_rai`, `q_sno`), which do not diffuse
        u3_factored = !sw.has_updraft_diff && u2_factored
        e2_factored = !sw.has_env_diff
        precip_sp_tail = (
            ᶜqt1_fv,
            ᶜρqt_fv,
            A0_qt_fv,
            α_face_fv,
            χ1_in,
            χ0_in,
            ρa1_in,
            ρa0_in,
            ᶜρa1_fv,
            ρa0_new,
            V1_fv,
            ε_tot_fv,
            JF1_rel_fv,
            JF0_rel_fv,
            G1_fv,
            G0_fv,
            jf_extra_fv,
            ᶜJ_fv,
            ᶠz_fv,
            wk,
            Δt,
            nz,
            Val(SgsUpwMode),
            Val(UpdUpwMode),
            factored_u,
            factored_e,
        )
        u3_factored, e2_factored = _step_edmf_precip_species!(
            ᶜqr1_fv, ᶜρqr_fv, A0_qr_fv, precip_sp_tail..., u3_factored, e2_factored,
        )
        _step_edmf_precip_species!(
            ᶜqs1_fv, ᶜρqs_fv, A0_qs_fv, precip_sp_tail..., u3_factored, e2_factored,
        )
    end

    # ── Step 3: Commit SGS flux corrections, track nonnegativity deficits,
    # and update ρe_tot & ρ ──
    z0 = zero(FT)
    def_qt = z0;
    pos_qt = z0
    def_ql = z0;
    pos_ql = z0
    def_qi = z0;
    pos_qi = z0
    def_qr = z0;
    pos_qr = z0
    def_qs = z0;
    pos_qs = z0
    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        dt_J = Δt / J_k
        ᶜρe_fv[k] =
            ρη_L_fv[k] - ᶜp_fv[k] - dt_J * (A0_η_fv[k + 1] - A0_η_fv[k])

        if HasQ
            ρqt_k = ᶜρqt_fv[k] - dt_J * (A0_qt_fv[k + 1] - A0_qt_fv[k])
            ᶜρqt_fv[k] = ρqt_k
            m_qt = J_k * ρqt_k
            def_qt += ifelse(m_qt < z0, -m_qt, z0)
            pos_qt += ifelse(m_qt < z0, z0, m_qt)

            if HasNonEquil
                ρql_k = ᶜρql_fv[k] - dt_J * (A0_ql_fv[k + 1] - A0_ql_fv[k])
                ρqi_k = ᶜρqi_fv[k] - dt_J * (A0_qi_fv[k + 1] - A0_qi_fv[k])
                ρqr_k = ᶜρqr_fv[k] - dt_J * (A0_qr_fv[k + 1] - A0_qr_fv[k])
                ρqs_k = ᶜρqs_fv[k] - dt_J * (A0_qs_fv[k + 1] - A0_qs_fv[k])
                ᶜρql_fv[k] = ρql_k
                ᶜρqi_fv[k] = ρqi_k
                ᶜρqr_fv[k] = ρqr_k
                ᶜρqs_fv[k] = ρqs_k
                m_ql = J_k * ρql_k
                m_qi = J_k * ρqi_k
                m_qr = J_k * ρqr_k
                m_qs = J_k * ρqs_k
                def_ql += ifelse(m_ql < z0, -m_ql, z0)
                pos_ql += ifelse(m_ql < z0, z0, m_ql)
                def_qi += ifelse(m_qi < z0, -m_qi, z0)
                pos_qi += ifelse(m_qi < z0, z0, m_qi)
                def_qr += ifelse(m_qr < z0, -m_qr, z0)
                pos_qr += ifelse(m_qr < z0, z0, m_qr)
                def_qs += ifelse(m_qs < z0, -m_qs, z0)
                pos_qs += ifelse(m_qs < z0, z0, m_qs)
            end
        end
    end

    if HasQ
        if HasNonEquil
            _apply_nonneg_repair_col!(
                ᶜρql_fv, ᶜql1_fv, ᶜρa1_fv, def_ql, pos_ql, nz,
            )
            _apply_nonneg_repair_col!(
                ᶜρqi_fv, ᶜqi1_fv, ᶜρa1_fv, def_qi, pos_qi, nz,
            )
            _apply_nonneg_repair_col!(
                ᶜρqr_fv, ᶜqr1_fv, ᶜρa1_fv, def_qr, pos_qr, nz,
            )
            _apply_nonneg_repair_col!(
                ᶜρqs_fv, ᶜqs1_fv, ᶜρa1_fv, def_qs, pos_qs, nz,
            )
        end
        _apply_nonneg_repair_col!(
            ᶜρqt_fv, ᶜqt1_fv, ᶜρa1_fv, def_qt, pos_qt, nz,
        )

        # Update total density by realized Δ(ρq_tot) so dry-air density
        # ρ_d = ρ - ρq_tot is conserved cell-wise.
        @inbounds for k in 1:nz
            ᶜρ_fv[k] += ᶜρqt_fv[k] - Δρ_col_fv[k]
        end
    end

    return nothing
end

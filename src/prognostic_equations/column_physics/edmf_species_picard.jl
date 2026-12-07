"""
    _solve_edmf_cloud_species!(...)

Advance an updraft and grid-mean cloud condensate species (`q_lcl` for
`IsLiq = true`, `q_icl` for `IsLiq = false`) through the two-stream EDMF
scalar sweep, optionally including 1M updraft phase relaxation and blended
environment cloud-species diffusion (`HasBlend = true`). Updates `ᶜχ1_f`,
`ᶜρχ_f`, and the environment flux accumulator `A0_f`, and returns whether the
second updraft tridiagonal factorization (`u2_factored`) is populated.
"""
@inline function _solve_edmf_cloud_species!(
    ::Val{IsLiq},
    ::Val{HasBlend},
    sw::EDMFTwoStreamScalarSweep{
        <:Any,
        <:Any,
        <:Any,
        <:Any,
        SgsUpwMode,
        UpdUpwMode,
    },
    ᶜχ1_f,
    ᶜρχ_f,
    A0_f,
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
    χ1_in,
    χ0_in,
    ρa1_in,
    ρa0_in,
    ᶜρa1_fv,
    ρa0_new,
    ᶜρ_fv,
    V1_fv,
    ε_tot_fv,
    JF1_rel_fv,
    JF0_rel_fv,
    G1_fv,
    G0_fv,
    G0_b_fv,
    ᶜJ_fv,
    ᶠz_fv,
    α_face_fv,
    A0_qv_fv,
    A1_qv_fv,
    jf_extra_fv,
    λ_buf_fv,
    cqt_buf_fv,
    csl_buf_fv,
    env_buf_fv,
    wk,
    Δt::FT,
    nz::Int,
    factored_u,
    factored_e,
    u2_factored::Bool,
) where {IsLiq, HasBlend, SgsUpwMode, UpdUpwMode, FT}
    ε = eps(FT)
    ε_num = ϵ_numerics(FT)
    tps = _unwrapped(sw.thermo_params)
    ᶜp_fv = Fields.field_values(pre_col.ᶜp)

    has_in = false
    @inbounds for k in 1:nz
        ρχ_k = ᶜρχ_f[k]
        χ1_k = ᶜχ1_f[k]
        χ1_p, χ0_p = _entry_updraft_env(χ1_k, ρχ_k, ρa1_in[k], ρa0_in[k])
        χ1_in[k] = χ1_p
        χ0_in[k] = χ0_p
        has_in |= (ρχ_k != zero(FT)) | (χ1_k > zero(FT))
    end

    couple_cond = sw.couple_updraft_cond && !(sw.cmp === nothing)
    precomputed_relax = false
    if !has_in
        if !couple_cond
            @inbounds for k in 1:nz
                ᶜχ1_f[k] = zero(FT)
            end
            @inbounds for f in 1:(nz + 1)
                A0_f[f] = zero(FT)
            end
            return u2_factored
        end
        @inbounds for k in 1:nz
            wk.x1[k] = zero(FT)
        end
        sgs1_chk = Yc_col.sgsʲs.:(1)
        _compute_updraft_1m_relax!(
            Val(IsLiq),
            wk.r0,
            wk.x0,
            _unwrapped(sw.cmp),
            tps,
            sw.T_min_sgs,
            ᶜρa1_fv,
            Fields.field_values(sgs1_chk.mse),
            ᶜqt1_fv,
            IsLiq ? wk.x1 : ᶜql1_fv,
            IsLiq ? ᶜqi1_fv : wk.x1,
            Fields.field_values(sgs1_chk.q_rai),
            Fields.field_values(sgs1_chk.q_sno),
            ᶜΦ_fv,
            ᶜp_fv,
            true,
            nz,
        )
        has_cond_src = false
        @inbounds for k in 1:nz
            has_cond_src |= (wk.r0[k] > zero(FT)) & (wk.x0[k] > zero(FT))
        end
        if !has_cond_src
            @inbounds for k in 1:nz
                ᶜχ1_f[k] = zero(FT)
            end
            @inbounds for f in 1:(nz + 1)
                A0_f[f] = zero(FT)
            end
            return u2_factored
        end
        precomputed_relax = true
    end

    if HasBlend
        ᶜT0_fv = Fields.field_values(edmf_col.ᶜT0)
        ᶜl_mix_fv = Fields.field_values(edmf_col.ᶜl_mix)
        ᶜmom_fv = Fields.field_values(edmf_col.ᶜsgs_moments)
        ᶜρtke_fv = Fields.field_values(Yc_col.ρtke)
        phase = IsLiq ? TD.Liquid() : TD.Ice()
        τ_const = IsLiq ? sw.τ_lcl_const : sw.τ_icl_const
        const_liq_tau =
            IsLiq &&
            !(sw.cmp === nothing) &&
            (
                _unwrapped(sw.cmp).processes.cloud_liquid_formation isa
                Union{Nothing, CMP.CloudLiquidFormation}
            )

        @inbounds for k in 1:nz
            inv_ρ = inv(max(ᶜρ_fv[k], ε))
            T0_k = ᶜT0_fv[k]
            tke_k = max(zero(FT), ᶜρtke_fv[k] * inv_ρ)
            mom_k = ᶜmom_fv[k]
            σ_S_k = max(FT(mom_k.sigma_S), ε_num)
            C_k = ifelse(
                σ_S_k > ε_num,
                normal_cdf(FT(mom_k.λ_eq) / σ_S_k),
                FT(mom_k.λ_eq > zero(mom_k.λ_eq)),
            )
            need_thermo = (C_k > zero(FT)) | (!sw.use_const_τ & !const_liq_tau)
            qt0_k = zero(FT)
            ql0_k = zero(FT)
            qi0_k = zero(FT)
            ρ_air0 = one(FT)
            if need_thermo
                qt0_k = max(
                    zero(FT),
                    (ᶜρqt_fv[k] - ᶜρa1_fv[k] * ᶜqt1_fv[k]) / max(ρa0_new[k], ε),
                )
                ρa1_ql_k = IsLiq ? ρa1_in[k] : ᶜρa1_fv[k]
                ρa0_ql_k = IsLiq ? ρa0_in[k] : ρa0_new[k]
                ql0_k = max(
                    zero(FT),
                    (ᶜρql_fv[k] - ρa1_ql_k * max(zero(FT), ᶜql1_fv[k])) /
                    max(ρa0_ql_k, ε),
                )
                qi0_k = max(
                    zero(FT),
                    (ᶜρqi_fv[k] - ρa1_in[k] * max(zero(FT), ᶜqi1_fv[k])) /
                    max(ρa0_in[k], ε),
                )
                ρ_air0 = TD.air_density(tps, T0_k, ᶜp_fv[k], qt0_k, ql0_k, qi0_k)
            end
            τ_μ = if sw.use_const_τ
                τ_const
            else
                cloud_species_relaxation_time(
                    _unwrapped(sw.cmp), tps, T0_k, ρ_air0, qt0_k, ql0_k, qi0_k, phase,
                )
            end
            λ_k = cloud_species_flux_blend(ᶜl_mix_fv[k], tke_k, sw.c_d, τ_μ)
            c_qt_k, c_sl_k = if C_k <= zero(FT)
                (zero(FT), zero(FT))
            else
                equilibrium_condensate_sensitivities(
                    tps,
                    T0_k,
                    ρ_air0,
                    qt0_k,
                    ql0_k,
                    qi0_k,
                    mom_k.sigma_S,
                    mom_k.λ_eq,
                    phase,
                )
            end
            λ_buf_fv[k] = λ_k
            cqt_buf_fv[k] = c_qt_k
            csl_buf_fv[k] = c_sl_k
            env_buf_fv[k] = ρa0_in[k] * χ0_in[k]
        end

        @inbounds begin
            jf_extra_fv[1] = zero(FT)
            G0_b_fv[1] = zero(FT)
            for f in 2:nz
                λ_f = (λ_buf_fv[f - 1] + λ_buf_fv[f]) / 2
                c_qt_f = (cqt_buf_fv[f - 1] + cqt_buf_fv[f]) / 2
                c_sl_f = (csl_buf_fv[f - 1] + csl_buf_fv[f]) / 2
                jf_extra_fv[f] = λ_f * (c_qt_f * A0_qv_fv[f] + c_sl_f * A1_qv_fv[f])
                G0_b_fv[f] = (one(FT) - λ_f) * G0_fv[f]
            end
            jf_extra_fv[nz + 1] = zero(FT)
            G0_b_fv[nz + 1] = zero(FT)
        end
        donor_limit_face_flux!(jf_extra_fv, env_buf_fv, ᶜJ_fv, Δt, nz)
    end

    G0_eff_fv = HasBlend ? G0_b_fv : G0_fv
    gm_factored = HasBlend ? nothing : factored_e
    if (!couple_cond || !precomputed_relax) && !u2_factored
        u_inv_piv, u_norm_upper, u_lower = factored_u
        _factor_edmf_updraft_matrix!(
            u_inv_piv,
            u_norm_upper,
            u_lower,
            V1_fv,
            G1_fv,
            ε_tot_fv,
            ᶜρa1_fv,
            ᶜJ_fv,
            Δt,
            nz,
            true,
            false,
            zero(FT),
            Val(UpdUpwMode),
        )
        u2_factored = true
    end
    if couple_cond
        has_relax = true
        if !precomputed_relax
            u_inv_piv, u_norm_upper, u_lower = factored_u
            _solve_edmf_updraft_var_factored!(
                wk.x1,
                χ1_in,
                χ0_in,
                χ1_in,
                ε_tot_fv,
                ᶜJ_fv,
                wk.r1,
                u_inv_piv,
                u_norm_upper,
                u_lower,
                Δt,
                nz,
                (; apply_sfc = false, has_extra_src1 = false, limit_pos = true),
                _no_surface_source(FT),
            )
            sgs1 = Yc_col.sgsʲs.:(1)
            has_relax = _compute_updraft_1m_relax!(
                Val(IsLiq),
                wk.r0,
                wk.x0,
                _unwrapped(sw.cmp),
                tps,
                sw.T_min_sgs,
                ᶜρa1_fv,
                Fields.field_values(sgs1.mse),
                ᶜqt1_fv,
                IsLiq ? wk.x1 : ᶜql1_fv,
                IsLiq ? ᶜqi1_fv : wk.x1,
                Fields.field_values(sgs1.q_rai),
                Fields.field_values(sgs1.q_sno),
                ᶜΦ_fv,
                ᶜp_fv,
                true,
                nz,
            )
        end
        if has_relax
            _solve_edmf_updraft_var!(
                wk.x1,
                χ1_in,
                χ0_in,
                χ1_in,
                ᶜρa1_fv,
                V1_fv,
                ε_tot_fv,
                G1_fv,
                ᶜJ_fv,
                wk.upper1,
                wk.r1,
                Δt,
                nz,
                (;
                    apply_diff = true,
                    apply_sfc = false,
                    has_extra_src1 = false,
                    limit_pos = true,
                ),
                _no_surface_source(FT),
                Val(UpdUpwMode),
                true,
                wk.r0,
                wk.x0,
            )
            @inbounds for k in 1:nz
                q_sol_k = wk.x1[k]
                ᶜχ1_f[k] = q_sol_k
                Δρχ_src_k = Δt * ᶜρa1_fv[k] * wk.r0[k] * (wk.x0[k] - q_sol_k)
                ρq_other_k =
                    IsLiq ? max(zero(FT), ᶜρqi_fv[k]) : max(zero(FT), ᶜρql_fv[k])
                ρqv_avail_k = max(
                    zero(FT),
                    ᶜρqt_fv[k] - max(zero(FT), ᶜρχ_f[k]) - ρq_other_k,
                )
                ᶜρχ_f[k] +=
                    clamp(Δρχ_src_k, -max(zero(FT), ᶜρχ_f[k]), ρqv_avail_k)
            end
        else
            @inbounds for k in 1:nz
                ᶜχ1_f[k] = wk.x1[k]
            end
        end
        _solve_and_commit_edmf_gm_var!(
            ᶜρχ_f,
            χ1_in,
            A0_f,
            ᶜρχ_f,
            ᶜχ1_f,
            ᶜχ1_f,
            α_face_fv,
            ᶜρa1_fv,
            ρa0_new,
            JF1_rel_fv,
            JF0_rel_fv,
            G1_fv,
            G0_eff_fv,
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
                limit_pos = true,
                apply_diff = true,
                apply_sfc = false,
                has_jf_extra = HasBlend,
                save_x0 = false,
            ),
            zero(FT),
            Val(SgsUpwMode),
            false,
            ᶜρχ_f,
            gm_factored,
        )
    else
        _solve_and_commit_edmf_var!(
            ᶜχ1_f,
            ᶜρχ_f,
            χ1_in,
            A0_f,
            α_face_fv,
            ᶜρχ_f,
            χ1_in,
            χ0_in,
            ᶜρa1_fv,
            ρa0_new,
            V1_fv,
            ε_tot_fv,
            JF1_rel_fv,
            JF0_rel_fv,
            G1_fv,
            G0_eff_fv,
            jf_extra_fv,
            ᶜJ_fv,
            ᶠz_fv,
            wk,
            Δt,
            nz,
            (;
                apply_diff = true,
                apply_sfc = false,
                has_jf_extra = HasBlend,
                save_x0 = false,
                limit_pos = true,
            ),
            _no_surface_source(FT),
            Val(SgsUpwMode),
            Val(UpdUpwMode),
            false,
            χ1_in,
            factored_u,
            gm_factored,
        )
    end
    return u2_factored
end

"""
    _picard_edmf_thermo_step!(...)

Solve the implicit updraft tridiagonal system for predictor moist static
energy `mse1_p` (and total specific humidity `qt1_p` when `HasQ = true`)
during a Picard round of `EDMFUpdraftPicardSweep`, using entry environment
values, entrainment, buoyancy work, optional tail entrainment, and surface
exchange.
"""
@inline function _picard_edmf_thermo_step!(
    ::Val{HasQ},
    ::Val{HasTailEntr},
    mse1_p,
    qt1_p,
    ᶜmse1_fv,
    ᶜqt1_fv,
    ᶜρqt_fv,
    ᶜρe_fv,
    ᶜp_fv,
    ᶜρ_fv,
    ᶜK_fv,
    b_work_col,
    tail_qt_fv,
    ρa1_in,
    ρa0_in,
    ᶜρa1_fv,
    V1_fv,
    ε_tot_fv,
    G1_fv,
    ᶜJ_fv,
    upper1_fv,
    rhs1_fv,
    rhs2_fv,
    apply_diff::Bool,
    apply_sfc::Bool,
    Δt,
    nz::Int,
    sfc,
    updraft_upw_mode,
) where {HasQ, HasTailEntr}
    FT = typeof(Δt)
    ε = eps(FT)
    (; JF_sfc_h, JF_sfc_q, r_sfc_1, ρ1_1, mse_buoy, qt_buoy) = sfc
    ρ1_1_safe = max(ρ1_1, ε)
    @inbounds for k in 1:nz
        ε_k = ε_tot_fv[k]
        ρa1_k = ρa1_in[k]
        ρa0_k = ρa0_in[k]
        inv_ρa0_k = inv(max(ρa0_k, ε))
        mse1_old_k = ᶜmse1_fv[k]
        ρh_tot_k = ᶜρe_fv[k] + ᶜp_fv[k]
        mse0_o =
            ((ρh_tot_k - ᶜρ_fv[k] * ᶜK_fv[k]) - ρa1_k * mse1_old_k) * inv_ρa0_k
        rhs_h = mse1_old_k + Δt * (ε_k * mse0_o + b_work_col[k])
        if k == 1 && apply_sfc
            inv_J_1 = inv(ᶜJ_fv[1])
            rhs_h += Δt * (r_sfc_1 * mse_buoy + JF_sfc_h * inv_J_1 / ρ1_1_safe)
        end
        rhs1_fv[k] = rhs_h

        if HasQ
            qt1_in_k, qt0_raw =
                _entry_updraft_env(ᶜqt1_fv[k], ᶜρqt_fv[k], ρa1_k, ρa0_k)
            qt0_o = max(zero(FT), qt0_raw)
            extra_q = HasTailEntr ? tail_qt_fv[k] : zero(FT)
            rhs_q = qt1_in_k + Δt * (ε_k * qt0_o + extra_q)
            if k == 1 && apply_sfc
                inv_J_1 = inv(ᶜJ_fv[1])
                rhs_q += Δt * (r_sfc_1 * qt_buoy + JF_sfc_q * inv_J_1 / ρ1_1_safe)
            end
            rhs2_fv[k] = max(zero(FT), rhs_q)
        end
    end
    _solve_edmf_updraft_thomas_from_rhs!(
        Val(HasQ),
        mse1_p,
        qt1_p,
        rhs1_fv,
        rhs2_fv,
        V1_fv,
        G1_fv,
        ε_tot_fv,
        ᶜρa1_fv,
        ᶜJ_fv,
        upper1_fv,
        Δt,
        nz,
        apply_diff,
        apply_sfc,
        r_sfc_1,
        updraft_upw_mode,
    )
    return nothing
end

"""
    _picard_edmf_species_pair_step!(...)

Solve the implicit updraft tridiagonal system simultaneously for a pair of
non-negative updraft microphysics species (`out_a`, `out_b`) during a Picard
round of `EDMFUpdraftPicardSweep`, short-circuiting to zero when both
species vanish across the column.
"""
@inline function _picard_edmf_species_pair_step!(
    out_a,
    out_b,
    ᶜχ1_a,
    ᶜρχ_a,
    ᶜχ1_b,
    ᶜρχ_b,
    do_diff::Bool,
    ρa1_in,
    ρa0_in,
    ᶜρa1_fv,
    V1_fv,
    ε_tot_fv,
    G1_fv,
    ᶜJ_fv,
    upper1_fv,
    rhs1_fv,
    rhs2_fv,
    Δt,
    nz::Int,
    updraft_upw_mode,
)
    FT = typeof(Δt)
    has_a = false
    has_b = false
    @inbounds for k in 1:nz
        ρa1_k = ρa1_in[k]
        ρa0_k = ρa0_in[k]
        Δt_ε = Δt * ε_tot_fv[k]

        ρχ_ak = ᶜρχ_a[k]
        χ1a_k = ᶜχ1_a[k]
        χ1a_in, χ0a_raw = _entry_updraft_env(χ1a_k, ρχ_ak, ρa1_k, ρa0_k)
        rhs1_fv[k] = max(zero(FT), χ1a_in + Δt_ε * max(zero(FT), χ0a_raw))
        has_a |= (ρχ_ak != zero(FT)) | (χ1a_k > zero(FT))

        ρχ_bk = ᶜρχ_b[k]
        χ1b_k = ᶜχ1_b[k]
        χ1b_in, χ0b_raw = _entry_updraft_env(χ1b_k, ρχ_bk, ρa1_k, ρa0_k)
        rhs2_fv[k] = max(zero(FT), χ1b_in + Δt_ε * max(zero(FT), χ0b_raw))
        has_b |= (ρχ_bk != zero(FT)) | (χ1b_k > zero(FT))
    end
    if !(has_a || has_b)
        @inbounds for k in 1:nz
            out_a[k] = zero(FT)
            out_b[k] = zero(FT)
        end
        return nothing
    end
    _solve_edmf_updraft_thomas_from_rhs!(
        Val(true),
        out_a,
        out_b,
        rhs1_fv,
        rhs2_fv,
        V1_fv,
        G1_fv,
        ε_tot_fv,
        ᶜρa1_fv,
        ᶜJ_fv,
        upper1_fv,
        Δt,
        nz,
        do_diff,
        false,
        zero(FT),
        updraft_upw_mode,
    )
    @inbounds if !has_a
        for k in 1:nz
            out_a[k] = zero(FT)
        end
    elseif !has_b
        for k in 1:nz
            out_b[k] = zero(FT)
        end
    end
    return nothing
end

"""
    _picard_edmf_species_relax_step!(...)

Solve the implicit updraft tridiagonal system with local phase relaxation
(`r_relax_fv`, `q_eq_fv`) for a single non-negative cloud species (`out_p`)
during a Picard round of `EDMFUpdraftPicardSweep`.
"""
@inline function _picard_edmf_species_relax_step!(
    out_p,
    ᶜχ1_sgs,
    ᶜρχ_gs,
    r_relax_fv,
    q_eq_fv,
    do_diff::Bool,
    ρa1_in,
    ρa0_in,
    ᶜρa1_fv,
    V1_fv,
    ε_tot_fv,
    G1_fv,
    ᶜJ_fv,
    upper1_fv,
    rhs1_fv,
    Δt,
    nz::Int,
    updraft_upw_mode,
)
    FT = typeof(Δt)
    has_sp = false
    @inbounds for k in 1:nz
        ρχ_k = ᶜρχ_gs[k]
        χ1_k = ᶜχ1_sgs[k]
        χ1_in_k, χ0_raw = _entry_updraft_env(χ1_k, ρχ_k, ρa1_in[k], ρa0_in[k])
        χ0_in_k = max(zero(FT), χ0_raw)
        r_rel_k = r_relax_fv[k]
        q_eq_k = q_eq_fv[k]
        rhs1_fv[k] = max(
            zero(FT),
            χ1_in_k + Δt * (ε_tot_fv[k] * χ0_in_k + r_rel_k * q_eq_k),
        )
        has_sp |=
            (ρχ_k != zero(FT)) |
            (χ1_k > zero(FT)) |
            ((r_rel_k > zero(FT)) & (q_eq_k > zero(FT)))
    end
    if has_sp
        _solve_edmf_updraft_thomas_from_rhs!(
            Val(false),
            out_p,
            out_p,
            rhs1_fv,
            rhs1_fv,
            V1_fv,
            G1_fv,
            ε_tot_fv,
            ᶜρa1_fv,
            ᶜJ_fv,
            upper1_fv,
            Δt,
            nz,
            do_diff,
            false,
            zero(FT),
            updraft_upw_mode,
            true,
            r_relax_fv,
        )
    end
    return nothing
end

"""
    _step_edmf_precip_species!(...)

Advance a single updraft and grid-mean precipitation species (`q_rai` or
`q_sno`) through the two-stream EDMF scalar solve, reusing the cached updraft
and environment tridiagonal factorizations (`factored_u`, `factored_e`), and
return the updated `(u3_factored, e2_factored)` flags.
"""
@inline function _step_edmf_precip_species!(
    ᶜχ1_f,
    ᶜρχ_f,
    A0_f,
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
    nz::Int,
    sgsflux_upw_mode,
    updraft_upw_mode,
    factored_u,
    factored_e,
    u3_factored::Bool,
    e2_factored::Bool,
)
    FT = typeof(Δt)
    has_nz_p = false
    @inbounds for k in 1:nz
        ρχ_k = ᶜρχ_f[k]
        χ1_k = ᶜχ1_f[k]
        χ1_p, χ0_p = _entry_updraft_env(χ1_k, ρχ_k, ρa1_in[k], ρa0_in[k])
        χ1_in[k] = χ1_p
        χ0_in[k] = χ0_p
        has_nz_p |= (ρχ_k != zero(FT)) | (χ1_k > zero(FT))
    end
    if has_nz_p
        if !u3_factored
            u_inv_piv, u_norm_upper, u_lower = factored_u
            _factor_edmf_updraft_matrix!(
                u_inv_piv,
                u_norm_upper,
                u_lower,
                V1_fv,
                G1_fv,
                ε_tot_fv,
                ᶜρa1_fv,
                ᶜJ_fv,
                Δt,
                nz,
                false,
                false,
                zero(FT),
                updraft_upw_mode,
            )
            u3_factored = true
        end
        if !e2_factored
            e_inv_piv, e_norm_upper, e_lower = factored_e
            _factor_edmf_env_matrix!(
                e_inv_piv,
                e_norm_upper,
                e_lower,
                ρa0_new,
                JF0_rel_fv,
                G0_fv,
                ᶜJ_fv,
                Δt,
                nz,
                false,
            )
            e2_factored = true
        end
        _solve_and_commit_edmf_var!(
            ᶜχ1_f,
            ᶜρχ_f,
            χ1_in,
            A0_f,
            α_face_fv,
            ᶜρχ_f,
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
                apply_diff = false,
                apply_sfc = false,
                has_jf_extra = false,
                save_x0 = false,
                limit_pos = true,
            ),
            _no_surface_source(FT),
            sgsflux_upw_mode,
            updraft_upw_mode,
            false,
            χ1_in,
            factored_u,
            factored_e,
        )
        @inbounds for k in 1:nz
            ᶜqt1_fv[k] += ᶜχ1_f[k]
            ᶜρqt_fv[k] += ᶜρχ_f[k]
        end
        @inbounds for f in 1:(nz + 1)
            A0_qt_fv[f] += A0_f[f]
        end
    else
        @inbounds for k in 1:nz
            ᶜχ1_f[k] = zero(FT)
        end
        @inbounds for f in 1:(nz + 1)
            A0_f[f] = zero(FT)
        end
    end
    return (u3_factored, e2_factored)
end

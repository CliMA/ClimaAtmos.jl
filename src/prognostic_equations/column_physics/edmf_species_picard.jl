"""
    _solve_edmf_cloud_species!(
        Val(IsLiq), Val(HasBlend), sw, ᶜχ1_f, ᶜρχ_f, A0_f, sp, ctx, u2_factored,
    )

Advance an updraft and grid-mean cloud condensate species (`q_lcl` for
`IsLiq = true`, `q_icl` for `IsLiq = false`) through the two-stream EDMF
scalar sweep, optionally including 1M updraft phase relaxation and blended
environment cloud-species diffusion (`HasBlend = true`). Updates `ᶜχ1_f`,
`ᶜρχ_f`, and the environment flux accumulator `A0_f`, and returns whether the
second updraft tridiagonal factorization (`u2_factored`) is populated. `ctx` is
the context of the scalar solves; `sp` holds the columns and the buffers that
only the cloud species read: the column arguments of the sweep, the water
species, and the conductance, flux, and coefficient buffers of the blend.
"""
@inline function _solve_edmf_cloud_species!(
    ::Val{IsLiq},
    ::Val{HasBlend},
    sw::EDMFTwoStreamScalarSweep,
    ᶜχ1_f,
    ᶜρχ_f,
    A0_f,
    sp,
    ctx,
    u2_factored::Bool,
) where {IsLiq, HasBlend}
    (;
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
        λ_buf_fv,
        cqt_buf_fv,
        csl_buf_fv,
        env_buf_fv,
    ) = sp
    (;
        χ1_in,
        χ0_in,
        ρa1_in,
        ρa0_in,
        ᶜρa1_fv,
        ρa0_new,
        ᶜρ_fv,
        G0_fv,
        ᶜJ_fv,
        wk,
        Δt,
        nz,
    ) = ctx
    FT = typeof(Δt)
    ε = eps(FT)
    ε_num = ϵ_numerics(FT)
    tps = sw.thermo_params
    ᶜp_fv = pre_col.ᶜp

    has_in = _edmf_species_entry!(ᶜχ1_f, ᶜρχ_f, ctx)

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
            sw.cmp,
            tps,
            sw.T_min_sgs,
            ᶜρa1_fv,
            sgs1_chk.mse,
            ᶜqt1_fv,
            IsLiq ? wk.x1 : ᶜql1_fv,
            IsLiq ? ᶜqi1_fv : wk.x1,
            sgs1_chk.q_rai,
            sgs1_chk.q_sno,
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
        ᶜT0_fv = edmf_col.ᶜT0
        ᶜl_mix_fv = edmf_col.ᶜl_mix
        ᶜmom_fv = edmf_col.ᶜsgs_moments
        ᶜρtke_fv = Yc_col.ρtke
        phase = IsLiq ? TD.Liquid() : TD.Ice()
        τ_const = IsLiq ? sw.τ_lcl_const : sw.τ_icl_const
        const_liq_tau =
            IsLiq &&
            !(sw.cmp === nothing) &&
            (
                sw.cmp.processes.cloud_liquid_formation isa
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
            λ_k, c_qt_k, c_sl_k = _cloud_species_blend_coefficients(
                tps,
                sw.cmp,
                T0_k,
                ρ_air0,
                qt0_k,
                ql0_k,
                qi0_k,
                ᶜl_mix_fv[k],
                tke_k,
                mom_k,
                sw.c_d,
                τ_const,
                sw.use_const_τ,
                phase,
            )
            λ_buf_fv[k] = λ_k
            cqt_buf_fv[k] = c_qt_k
            csl_buf_fv[k] = c_sl_k
            env_buf_fv[k] = ρa0_in[k] * χ0_in[k]
        end

        _blended_cloud_species_face_flux!(
            jf_extra_fv,
            λ_buf_fv,
            cqt_buf_fv,
            csl_buf_fv,
            A0_qv_fv,
            A1_qv_fv,
            env_buf_fv,
            ᶜJ_fv,
            Δt,
            nz,
        )
        @inbounds begin
            G0_b_fv[1] = zero(FT)
            for f in 2:nz
                λ_f = (λ_buf_fv[f - 1] + λ_buf_fv[f]) / 2
                G0_b_fv[f] = (one(FT) - λ_f) * G0_fv[f]
            end
            G0_b_fv[nz + 1] = zero(FT)
        end
        # The blend changes the environment conductances, so the species
        # factors its own environment matrix into `factored_e`, overwriting
        # the shared one. The precipitation species refactor `factored_e`,
        # since `HasBlend` implies `has_env_diff`.
        _factor_edmf_env_matrix!(ctx, G0_b_fv, true)
    end

    G0_eff_fv = HasBlend ? G0_b_fv : G0_fv
    if (!couple_cond || !precomputed_relax) && !u2_factored
        _factor_edmf_updraft_matrix!(ctx, true, false, zero(FT))
        u2_factored = true
    end
    if couple_cond
        has_relax = true
        if !precomputed_relax
            _solve_edmf_updraft_var_factored!(
                wk.x1,
                χ1_in,
                ctx,
                (; apply_sfc = false, has_extra_src1 = false, limit_pos = true),
                _no_surface_source(FT),
            )
            sgs1 = Yc_col.sgsʲs.:(1)
            has_relax = _compute_updraft_1m_relax!(
                Val(IsLiq),
                wk.r0,
                wk.x0,
                sw.cmp,
                tps,
                sw.T_min_sgs,
                ᶜρa1_fv,
                sgs1.mse,
                ᶜqt1_fv,
                IsLiq ? wk.x1 : ᶜql1_fv,
                IsLiq ? ᶜqi1_fv : wk.x1,
                sgs1.q_rai,
                sgs1.q_sno,
                ᶜΦ_fv,
                ᶜp_fv,
                true,
                nz,
            )
        end
        if has_relax
            _solve_edmf_updraft_var_relax!(wk.x1, ctx, true, wk.r0, wk.x0)
            @inbounds for k in 1:nz
                q_sol_k = wk.x1[k]
                ᶜχ1_f[k] = q_sol_k
                ᶜρχ_f[k] += Δt * ᶜρa1_fv[k] * wk.r0[k] * (wk.x0[k] - q_sol_k)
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
            χ0_in,
            G0_eff_fv,
            jf_extra_fv,
            ctx,
            (;
                limit_pos = true,
                apply_diff = true,
                apply_sfc = false,
                has_jf_extra = HasBlend,
                save_x0 = false,
            ),
            zero(FT),
        )
    else
        _solve_edmf_passive_species!(
            ᶜχ1_f, ᶜρχ_f, A0_f, ctx, true, HasBlend, G0_eff_fv, jf_extra_fv,
        )
    end
    return u2_factored
end

# Solve the implicit mass-flux updraft tridiagonal system for one non-negative
# predictor species `out_p` during a Picard round of `EDMFUpdraftPicardSweep`,
# reusing the factored updraft matrix in `pc.factored_u` when `factored` is
# `true` and short-circuiting to zero when the species vanishes across the
# column. Returns whether `pc.factored_u` is populated for `do_diff`.
@inline function _picard_edmf_species_step!(
    out_p,
    ᶜχ1_sgs,
    ᶜρχ_gs,
    do_diff::Bool,
    pc,
    factored::Bool,
)
    FT = typeof(pc.Δt)
    if _edmf_species_entry!(ᶜχ1_sgs, ᶜρχ_gs, pc)
        if !factored
            _factor_edmf_updraft_matrix!(pc, do_diff, false, zero(FT))
            factored = true
        end
        _solve_edmf_updraft_var_factored!(
            out_p,
            pc.χ1_in,
            pc,
            (; apply_sfc = false, has_extra_src1 = false, limit_pos = true),
            _no_surface_source(FT),
        )
    else
        @inbounds for k in 1:pc.nz
            out_p[k] = zero(FT)
        end
    end
    return factored
end

"""
    _step_edmf_precip_species!(
        ᶜχ1_f, ᶜρχ_f, A0_tmp_f, ᶜqt1_fv, ᶜρqt_fv, A0_qt_fv, ctx,
        u3_factored, e2_factored,
    )

Advance a single updraft and grid-mean precipitation species (`q_rai` or
`q_sno`) through the two-stream EDMF scalar solve, add its low-order state and
environment FCT correction to `ᶜqt1_fv`, `ᶜρqt_fv`, and `A0_qt_fv`, and commit
the FCT correction with conservative nonnegativity repair onto `ᶜρχ_f` using
the scratch face buffer `A0_tmp_f`. The solve reuses the updraft and
environment tridiagonal factorizations without diffusion in `ctx.factored_u`
and `ctx.factored_e`, which the first species that is nonzero in the column
computes. Returns the updated `(u3_factored, e2_factored)` flags.
"""
@inline function _step_edmf_precip_species!(
    ᶜχ1_f,
    ᶜρχ_f,
    A0_tmp_f,
    ᶜqt1_fv,
    ᶜρqt_fv,
    A0_qt_fv,
    ctx,
    u3_factored::Bool,
    e2_factored::Bool,
)
    (; ᶜρa1_fv, ᶜJ_fv, Δt, nz) = ctx
    FT = typeof(Δt)
    if _edmf_species_entry!(ᶜχ1_f, ᶜρχ_f, ctx)
        if !u3_factored
            _factor_edmf_updraft_matrix!(ctx, false, false, zero(FT))
            u3_factored = true
        end
        if !e2_factored
            _factor_edmf_env_matrix!(ctx, ctx.G0_fv, false)
            e2_factored = true
        end
        _solve_edmf_passive_species!(ᶜχ1_f, ᶜρχ_f, A0_tmp_f, ctx, false)
        @inbounds for k in 1:nz
            ᶜqt1_fv[k] += ᶜχ1_f[k]
            ᶜρqt_fv[k] += ᶜρχ_f[k]
        end
        @inbounds for f in 1:(nz + 1)
            A0_qt_fv[f] += A0_tmp_f[f]
        end
        _commit_fct_and_repair_nonneg!(
            ᶜρχ_f, ᶜχ1_f, A0_tmp_f, ᶜρa1_fv, ᶜJ_fv, Δt, nz,
        )
    else
        @inbounds for k in 1:nz
            ᶜχ1_f[k] = zero(FT)
        end
    end
    return (u3_factored, e2_factored)
end

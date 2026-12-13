# ----------------------------------------------------------------------------
# Level-parallel cloud-species blended-diffusion and 1-moment updraft phase-
# relaxation operators and column kernel (`_EDMFCloudSpeciesKernel`)
# ----------------------------------------------------------------------------

# Pointwise 1-moment updraft cloud phase-relaxation functor returning
# `SA.SVector{2, FT}(r_relax, q_eq)` for level-parallel `@.` broadcasts,
# specialized on `IsLiq` (`true` for `q_lcl`, `false` for `q_icl`).
struct _EDMFUpdraft1MCloudRelaxationOp{IsLiq, TPS, MPParams, FT}
    cmp::MPParams
    tps::TPS
    T_min_sgs::FT
    is_qte::Bool
end

@inline function (op::_EDMFUpdraft1MCloudRelaxationOp{IsLiq, <:Any, <:Any, FT})(
    ρa1_k::FT,
    mse1_k::FT,
    q_tot_arg_k::FT,
    ql_ref_k::FT,
    qi_ref_k::FT,
    qr1_k::FT,
    qs1_k::FT,
    Φ_k::FT,
    p_k::FT,
) where {IsLiq, FT}
    r_k, q_eq_k = _updraft_1m_cloud_relaxation_cell(
        Val(IsLiq),
        op.cmp,
        op.tps,
        op.T_min_sgs,
        ρa1_k,
        mse1_k,
        q_tot_arg_k,
        ql_ref_k,
        qi_ref_k,
        qr1_k,
        qs1_k,
        Φ_k,
        p_k,
        op.is_qte,
    )
    return SA.SVector(r_k, q_eq_k)
end

# Evaluate 1-moment updraft cloud phase-relaxation `(ᶜr_rel, ᶜq_eq)` across the
# column in one level-parallel broadcast.
@inline function _evaluate_updraft_1m_cloud_relaxation!(
    ::Val{IsLiq},
    ᶜr_rel,
    ᶜq_eq,
    cmp::MPParams,
    tps::TPS,
    T_min_sgs::FT,
    is_qte::Bool,
    ᶜρa1,
    ᶜmse1,
    ᶜqt1,
    ᶜql1,
    ᶜqi1,
    ᶜqr1,
    ᶜqs1,
    ᶜΦ,
    ᶜp,
) where {IsLiq, TPS, MPParams, FT}
    rel_op = _EDMFUpdraft1MCloudRelaxationOp{IsLiq, TPS, MPParams, FT}(
        cmp, tps, T_min_sgs, is_qte,
    )
    ᶜrq = @. rel_op(ᶜρa1, ᶜmse1, ᶜqt1, ᶜql1, ᶜqi1, ᶜqr1, ᶜqs1, ᶜΦ, ᶜp)
    comp1 = _GetComponent{1}()
    comp2 = _GetComponent{2}()
    @. ᶜr_rel = comp1(ᶜrq)
    @. ᶜq_eq = comp2(ᶜrq)
    return nothing
end

# Pointwise cloud-species blend weight and condensate sensitivities
# `(λ, c_qt, c_sl)` for level-parallel `@.` broadcasts inside
# `_EDMFCloudSpeciesKernel`, specialized on `IsLiq`.
struct _EDMFCloudBlendOp{IsLiq, TPS, MPParams, FT}
    tps::TPS
    cmp::MPParams
    c_d::FT
    τ_const::FT
    use_const_τ::Bool
    const_liq_tau::Bool
end

@inline function (op::_EDMFCloudBlendOp{IsLiq, <:Any, <:Any, FT})(
    ρ_k::FT,
    ρtke_k::FT,
    T0_k::FT,
    p_k::FT,
    l_mix_k::FT,
    mom_k,
    ρqt_k::FT,
    qt1_k::FT,
    ρa1_k::FT,
    ρa0_new_k::FT,
    ρa1_in_k::FT,
    ρa0_in_k::FT,
    ρql_k::FT,
    ql1_k::FT,
    ρqi_k::FT,
    qi1_k::FT,
) where {IsLiq, FT}
    z = zero(FT)
    ε = eps(FT)
    ε_num = ϵ_numerics(FT)
    inv_ρ = inv(max(ρ_k, ε))
    tke_k = max(z, ρtke_k * inv_ρ)
    σ_S_k = max(FT(mom_k.sigma_S), ε_num)
    C_k = ifelse(
        σ_S_k > ε_num,
        normal_cdf(FT(mom_k.λ_eq) / σ_S_k),
        FT(mom_k.λ_eq > zero(mom_k.λ_eq)),
    )
    need_thermo = (C_k > z) | (!op.use_const_τ & !op.const_liq_tau)
    ρa1_ql_k = IsLiq ? ρa1_in_k : ρa1_k
    ρa0_ql_k = IsLiq ? ρa0_in_k : ρa0_new_k
    qt0_raw = max(z, (ρqt_k - ρa1_k * qt1_k) / max(ρa0_new_k, ε))
    ql0_raw = max(z, (ρql_k - ρa1_ql_k * max(z, ql1_k)) / max(ρa0_ql_k, ε))
    qi0_raw = max(z, (ρqi_k - ρa1_in_k * max(z, qi1_k)) / max(ρa0_in_k, ε))
    qt0_k = ifelse(need_thermo, qt0_raw, z)
    ql0_k = ifelse(need_thermo, ql0_raw, z)
    qi0_k = ifelse(need_thermo, qi0_raw, z)
    ρ_air0 = ifelse(
        need_thermo,
        TD.air_density(op.tps, T0_k, p_k, qt0_k, ql0_k, qi0_k),
        one(FT),
    )
    phase = IsLiq ? TD.Liquid() : TD.Ice()
    λ_k, c_qt_k, c_sl_k = _cloud_species_blend_coefficients(
        op.tps,
        op.cmp,
        T0_k,
        ρ_air0,
        qt0_k,
        ql0_k,
        qi0_k,
        l_mix_k,
        tke_k,
        mom_k,
        op.c_d,
        op.τ_const,
        op.use_const_τ,
        phase,
    )
    return SA.SVector(λ_k, c_qt_k, c_sl_k)
end

# Level-parallel column kernel advancing one cloud condensate species (`q_lcl`
# for `IsLiq = true`, `q_icl` for `IsLiq = false`) through the two-stream EDMF
# scalar solve with optional 1M updraft phase relaxation (`couple_cond`) and
# blended environment cloud-species diffusion (`has_blend`). Keeps at most two
# lexical `single_field_solve!` calls per specialization.
#
# Caller contract: `ᶜχ1` must alias `state.ᶜql1` (`IsLiq = true`) or
# `state.ᶜqi1` (`IsLiq = false`), because 1M phase relaxation reads
# `state.ᶜql1` and `state.ᶜqi1` directly after `ᶜχ1` is zeroed or solved in
# pass 1; `ᶜρχ` must alias `state.ᶜρql` / `state.ᶜρqi`; and `state.ᶜρqt` /
# `state.ᶜqt1` must hold low-order `q_tot_eff = q_tot - q_rai - q_sno` from
# `_EDMFEffectiveTotalWaterKernel`.
struct _EDMFCloudSpeciesKernel{
    IsLiq,
    UpwMode <: _UpwindMode,
    GMOrder <: _EnvOrder,
    TPS,
    MPParams,
    FT,
}
    tps::TPS
    cmp::MPParams
    updraft_kh_factor::FT
    c_d::FT
    τ_const::FT
    T_min_sgs::FT
    Δt::FT
    has_env_diff::Bool
    has_updraft_diff::Bool
    has_blend::Bool
    couple_cond::Bool
    use_const_τ::Bool
end

@inline function (op::_EDMFCloudSpeciesKernel{
    IsLiq, UpwMode, GMOrder, TPS, MPParams, FT,
})(
    ᶜχ1,
    ᶜρχ,
    ᶠA0_out,
    state,
    geom,
    pre,
    edmf,
    scratch,
    blend_args,
    relax_bufs,
    lvl1,
) where {IsLiq, UpwMode, GMOrder, TPS, MPParams, FT}
    Δt = op.Δt
    z = zero(FT)
    ε = eps(FT)
    ᶜρ = state.ᶜρ
    ᶜρa1 = state.ᶜρa1
    ᶜmse1 = state.ᶜmse1
    ᶜρqt = state.ᶜρqt
    ᶜqt1 = state.ᶜqt1
    ᶜρql = state.ᶜρql
    ᶜql1 = state.ᶜql1
    ᶜρqi = state.ᶜρqi
    ᶜqi1 = state.ᶜqi1
    ᶜqr1 = state.ᶜqr1
    ᶜqs1 = state.ᶜqs1
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶜΦ = geom.ᶜΦ
    ᶜp = pre.ᶜp
    ᶠK_h = pre.ᶠK_h
    ᶜT0 = edmf.ᶜT0
    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜε_tot = scratch.ε_tot
    ᶜρa0_new = scratch.ρa0_new
    ᶠV1 = scratch.V1
    ᶠJF1_gm = scratch.JF1_rel
    ᶠJF0_gm = scratch.JF0_rel
    ᶠF1 = scratch.F1_full

    E_sfc = max(z, @inbounds Fields.field_values(lvl1.sfc_mf_src)[])

    # Fast column-uniform early exit on cloud-free columns with no 1M source.
    s_in = Operators.register_similar(lvl1.ᶜJ_1, Int32)
    Operators.column_reduce!(
        |, s_in, (@. lazy(ifelse((ᶜρχ != z) | (ᶜχ1 > z), Int32(1), Int32(0)))),
    )
    has_in = @inbounds(Fields.field_values(s_in)[]) != Int32(0)

    const_liq_tau =
        IsLiq &&
        !(op.cmp === nothing) &&
        (
            op.cmp.processes.cloud_liquid_formation isa
            Union{Nothing, CMP.CloudLiquidFormation}
        )

    do_couple_cond = !(op.cmp === nothing) && op.couple_cond
    if !has_in
        if !do_couple_cond
            @. ᶜχ1 = z
            @. ᶠA0_out = z
            return nothing
        end
        @. ᶜχ1 = z
        (ᶜr_rel_s, ᶜq_eq_s) = relax_bufs
        _evaluate_updraft_1m_cloud_relaxation!(
            Val(IsLiq), ᶜr_rel_s, ᶜq_eq_s, op.cmp, op.tps, op.T_min_sgs, true,
            ᶜρa1, ᶜmse1, ᶜqt1, ᶜql1, ᶜqi1, ᶜqr1, ᶜqs1, ᶜΦ, ᶜp,
        )
        s_src = Operators.register_similar(lvl1.ᶜJ_1, Int32)
        Operators.column_reduce!(
            |,
            s_src,
            (@. lazy(ifelse((ᶜr_rel_s > z) & (ᶜq_eq_s > z), Int32(1), Int32(0)))),
        )
        has_cond_src = @inbounds(Fields.field_values(s_src)[]) != Int32(0)
        if !has_cond_src
            @. ᶠA0_out = z
            return nothing
        end
    end

    ᶜχ1_in = @. _entry_updraft_clamp(ᶜχ1, ᶜρχ, ᶜρa1_in)
    ᶜχ0_in = @. (ᶜρχ - ᶜρa1_in * ᶜχ1_in) / max(ᶜρa0_in, ε)

    ᶠG0 = _edmf_env_conductance(ᶠlg, ᶠK_h, ᶜρa0_new, op.has_env_diff)
    g1_op = _EDMFUpdraftConductanceC2F(op.updraft_kh_factor, op.has_updraft_diff)
    ᶠG1 = @. g1_op(ᶠlg, ᶠK_h, ᶜρa1)

    # When `blend_args` is populated (`!(blend_args isa Tuple{})`, static from
    # cache type), materialize `(ᶠG0_eff, ᶠA0_out)` once so `op.has_blend` is a
    # runtime switch with concrete field types (reusing `ᶠA0_out` as temporary
    # storage for the blended face flux before FCT overwrites it below).
    ᶠG0_eff, ᶠjf_extra = if !(blend_args isa Tuple{})
        ᶠG0_buf = Operators.register_similar(ᶠG0, FT)
        if op.has_blend
            (ᶜρtke, ᶜl_mix, ᶜsgs_moments, ᶠA0_qv_s, ᶠA1_qv_s) = blend_args
            blend_op = _EDMFCloudBlendOp{IsLiq, TPS, MPParams, FT}(
                op.tps, op.cmp, op.c_d, op.τ_const, op.use_const_τ, const_liq_tau,
            )
            ᶜblend = @. blend_op(
                ᶜρ, ᶜρtke, ᶜT0, ᶜp, ᶜl_mix, ᶜsgs_moments,
                ᶜρqt, ᶜqt1, ᶜρa1, ᶜρa0_new, ᶜρa1_in, ᶜρa0_in,
                ᶜρql, ᶜql1, ᶜρqi, ᶜqi1,
            )
            ᶠset_zero_sv2 = _zero_boundary_op(SA.SVector(z, z))
            ᶠbf = @. lazy(
                ᶠset_zero_sv2(
                    _blend_face_flux_and_conductance(
                        ᶠinterp(ᶜblend),
                        ᶠA0_qv_s,
                        ᶠA1_qv_s,
                        ᶠG0,
                    ),
                ),
            )
            comp1 = _GetComponent{1}()
            comp2 = _GetComponent{2}()
            @. ᶠA0_out = comp1(ᶠbf)
            @. ᶠG0_buf = comp2(ᶠbf)
            ᶜenv_m = @. ᶜρa0_in * ᶜχ0_in
            ᶠdon_s = _donor_scale(ᶠA0_out, ᶜenv_m, ᶜJ, Δt)
            @. ᶠA0_out *= ᶠdon_s
        else
            @. ᶠG0_buf = ᶠG0
            @. ᶠA0_out = z
        end
        (ᶠG0_buf, ᶠA0_out)
    else
        (ᶠG0, nothing)
    end

    if op.cmp === nothing
        mat_u = _EDMFUpdraftMatrixF2C{false, UpwMode, FT}(Δt, E_sfc, z, true, false)
        rhs_u = _EDMFUpdraftRHSF2C{false, false, false, FT}(
            Δt, E_sfc, z, z, one(FT), z, true,
        )
        ᶜAs_u = @. mat_u(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ)
        ᶜA_u = ᶜAs_u.A
        ᶜs_u = ᶜAs_u.s
        ᶜrhs1 = @. rhs_u(ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in, ᶜχ0_in)
        ᶜχ1 .= _solve_edmf_updraft_column(ᶜA_u, ᶜs_u, ᶜrhs1)
    else
        (ᶜr_rel_s, ᶜq_eq_s) = relax_bufs
        if has_in || !op.couple_cond
            @. ᶜr_rel_s = z
            @. ᶜq_eq_s = z
        end
        mat_ur = _EDMFUpdraftMatrixF2C{true, UpwMode, FT}(Δt, E_sfc, z, true, false)
        rhs_ur = _EDMFUpdraftRHSF2C{false, false, true, FT}(
            Δt, E_sfc, z, z, one(FT), z, true,
        )
        start_pass = (has_in || !op.couple_cond) ? 1 : 2
        for pass in start_pass:2
            ᶜAs_ur = @. mat_ur(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜr_rel_s)
            ᶜA_ur = ᶜAs_ur.A
            ᶜs_ur = ᶜAs_ur.s
            ᶜrhs_r = @. rhs_ur(
                ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in, ᶜχ0_in, ᶜr_rel_s, ᶜq_eq_s,
            )
            ᶜχ1 .= _solve_edmf_updraft_column(ᶜA_ur, ᶜs_ur, ᶜrhs_r)
            if pass == 1
                !op.couple_cond && break
                _evaluate_updraft_1m_cloud_relaxation!(
                    Val(IsLiq), ᶜr_rel_s, ᶜq_eq_s, op.cmp, op.tps, op.T_min_sgs, true,
                    ᶜρa1, ᶜmse1, ᶜqt1, ᶜql1, ᶜqi1, ᶜqr1, ᶜqs1, ᶜΦ, ᶜp,
                )
                s_rel = Operators.register_similar(lvl1.ᶜJ_1, Int32)
                Operators.column_reduce!(
                    |, s_rel, (@. lazy(ifelse(ᶜr_rel_s > z, Int32(1), Int32(0)))),
                )
                @inbounds(Fields.field_values(s_rel)[]) == Int32(0) && break
            else
                @. ᶜρχ += Δt * ᶜρa1 * ᶜr_rel_s * (ᶜq_eq_s - ᶜχ1)
            end
        end
    end

    mat_e = _EDMFEnvMatrixF2C(Δt, true)
    ᶜA_e0 = @. mat_e(ᶠJF0_gm, ᶠG0_eff, ᶜρa0_new, ᶜJ)
    ᶜx0, ᶜρχ_low = _solve_edmf_environment_and_grid_mean(
        UpwMode(),
        ᶜA_e0,
        ᶜρχ,
        ᶜχ1,
        nothing,
        ᶠJF1_gm,
        ᶠJF0_gm,
        ᶠG1,
        ᶠG0_eff,
        ᶠjf_extra,
        ᶜρa1,
        ᶜρa0_new,
        ᶜJ,
        Δt,
        true,
        z,
    )
    ᶜρχ .= ᶜρχ_low
    _compute_edmf_environment_fct_flux!(
        ᶠA0_out,
        GMOrder(),
        Val(true),
        Val(false),
        ᶜx0,
        ᶜχ0_in,
        ᶠJF0_gm,
        ᶜρa0_new,
        ᶜJ,
        Δt,
    )
    return nothing
end

# Pointwise backward-Euler lateral shedding of excess updraft hydrometeors
# (`q_lcl`, `q_icl`, `q_rai`, `q_sno`) into the environment at fixed updraft mass,
# temperature `T¹`, and grid-mean conserved totals (`ρ`, `ρq_tot`, `ρe_tot`, `ρχ`).
struct _EDMFHydrometeorSheddingOp{TPS, FT}
    tps::TPS
    c_cond::FT
    c_prec::FT
    T_min_sgs::FT
    Δt::FT
end

@inline function (op::_EDMFHydrometeorSheddingOp{<:Any, FT})(
    ρ::FT,
    ρa1::FT,
    mse1::FT,
    qt1::FT,
    ρql::FT,
    ql1::FT,
    ρqi::FT,
    qi1::FT,
    ρqr::FT,
    qr1::FT,
    ρqs::FT,
    qs1::FT,
    detr::FT,
    Φ::FT,
) where {FT}
    z = zero(FT)
    o = one(FT)
    ε = eps(FT)
    ρa0 = max(ρ - ρa1, ε)
    inv_ρa0 = inv(ρa0)
    dt_detr = op.Δt * max(z, detr)

    ql_tot = max(z, ql1) + max(z, qr1)
    qi_tot = max(z, qi1) + max(z, qs1)
    qt_nn = max(ql_tot + qi_tot, max(z, qt1))
    T1 = max(
        op.T_min_sgs,
        TD.air_temperature(op.tps, TD.ph(), mse1 - Φ, qt_nn, ql_tot, qi_tot),
    )

    α_cond = dt_detr * op.c_cond
    f_cond = α_cond / (o + α_cond)
    α_prec = dt_detr * op.c_prec
    f_prec = α_prec / (o + α_prec)

    ql0_pos = max(z, (ρql - ρa1 * ql1) * inv_ρa0)
    qi0_pos = max(z, (ρqi - ρa1 * qi1) * inv_ρa0)
    qr0_pos = max(z, (ρqr - ρa1 * qr1) * inv_ρa0)
    qs0_pos = max(z, (ρqs - ρa1 * qs1) * inv_ρa0)

    Δql = f_cond * max(z, ql1 - ql0_pos)
    Δqi = f_cond * max(z, qi1 - qi0_pos)
    Δqr = f_prec * max(z, qr1 - qr0_pos)
    Δqs = f_prec * max(z, qs1 - qs0_pos)

    ql1_new = ql1 - Δql
    qi1_new = qi1 - Δqi
    qr1_new = qr1 - Δqr
    qs1_new = qs1 - Δqs
    qt1_new = max(
        ql1_new + qi1_new + qr1_new + qs1_new,
        qt1 - (Δql + Δqi + Δqr + Δqs),
    )
    mse1_new =
        mse1 -
        _hydrometeor_enthalpy_diff(op.tps, T1, Val(false)) * (Δql + Δqr) -
        _hydrometeor_enthalpy_diff(op.tps, T1, Val(true)) * (Δqi + Δqs)
    return SA.SVector(ql1_new, qi1_new, qr1_new, qs1_new, qt1_new, mse1_new)
end

# Level-parallel column kernel applying lateral hydrometeor detrainment shedding
# after the two-stream cloud and precipitation solves.
struct _EDMFHydrometeorSheddingKernel{TPS, TurbParams, DetrModel, FT}
    tps::TPS
    turbconv_params::TurbParams
    detr_model::DetrModel
    c_cond::FT
    c_prec::FT
    inv_tau_max::FT
    T_min_sgs::FT
    Δt::FT
end

@inline function (op::_EDMFHydrometeorSheddingKernel{
    TPS, TurbParams, DetrModel, FT,
})(
    state,
    geom,
    edmf,
) where {TPS, TurbParams, DetrModel, FT}
    z = zero(FT)
    ᶜρ = state.ᶜρ
    ᶜρa1 = state.ᶜρa1
    ᶜmse1 = state.ᶜmse1
    ᶜqt1 = state.ᶜqt1
    ᶜρql = state.ᶜρql
    ᶜql1 = state.ᶜql1
    ᶜρqi = state.ᶜρqi
    ᶜqi1 = state.ᶜqi1
    ᶜρqr = state.ᶜρqr
    ᶜqr1 = state.ᶜqr1
    ᶜρqs = state.ᶜρqs
    ᶜqs1 = state.ᶜqs1
    ᶠu₃1 = state.ᶠu₃1

    ᶜJ = geom.ᶜJ
    ᶜΦ = geom.ᶜΦ
    ᶠlg = geom.ᶠlg
    ᶠuₕ³ = geom.ᶠuₕ³
    ᶠgradᵥ_ᶜΦ = geom.ᶠgradᵥ_ᶜΦ

    ᶜρ1 = edmf.ᶜρ1
    ᶜρ_diff1 = edmf.ᶜρ_diff1
    ᶜdetr_buoy_scale1 = edmf.ᶜdetr_buoy_scale1
    ᶜdetr_nonbuoy_rate1 = edmf.ᶜdetr_nonbuoy_rate1

    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(z),
        top = Operators.SetValue(z),
    )
    ᶠw1 = @. get_physical_w(ᶠu₃1, ᶠlg)
    ᶠvb = @. vertical_buoyancy_acceleration(ᶠinterp(ᶜρ_diff1), ᶠgradᵥ_ᶜΦ, ᶠlg)
    ᶠbit = @. ᶠset_zero(detr_buoy_inv_time_scale(ᶠw1, ᶠvb, op.inv_tau_max))
    ᶜbit = @. ᶜinterp(ᶠbit)

    mf_op = _DraftMassFluxC2F()
    ᶠmf1 = @. mf_op(ᶠuₕ³, ᶠlg, ᶠu₃1, ᶜρ1, ᶜJ, ᶜρa1)
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶜdiv_mf = @. ᶜdiff(ᶠmf1) / ᶜJ

    ᶜdetr = @. compute_detrainment(
        op.turbconv_params,
        draft_area(ᶜρa1, ᶜρ1),
        ᶜρa1,
        ᶜbit,
        ᶜdiv_mf,
        op.detr_model,
        ᶜdetr_buoy_scale1,
        ᶜdetr_nonbuoy_rate1,
    )

    shed_op = _EDMFHydrometeorSheddingOp{TPS, FT}(
        op.tps, op.c_cond, op.c_prec, op.T_min_sgs, op.Δt,
    )
    ᶜres = @. shed_op(
        ᶜρ, ᶜρa1, ᶜmse1, ᶜqt1, ᶜρql, ᶜql1, ᶜρqi, ᶜqi1, ᶜρqr, ᶜqr1, ᶜρqs, ᶜqs1,
        ᶜdetr, ᶜΦ,
    )
    @. ᶜql1 = _GetComponent{1}()(ᶜres)
    @. ᶜqi1 = _GetComponent{2}()(ᶜres)
    @. ᶜqr1 = _GetComponent{3}()(ᶜres)
    @. ᶜqs1 = _GetComponent{4}()(ᶜres)
    @. ᶜqt1 = _GetComponent{5}()(ᶜres)
    @. ᶜmse1 = _GetComponent{6}()(ᶜres)
    return nothing
end

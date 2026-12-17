# ----------------------------------------------------------------------------
# Cloud phase relaxation for the Picard predictor, passive cloud transport,
# and coupled 1-moment updraft conversion with shared environment diffusion.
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

# Effective environment conductance and additional face flux
# `(ᶠG0_eff, ᶠjf_extra)` of the environment diffusion of a cloud species, for
# the entry cloud condensate `ᶜql1` and `ᶜqi1` of the updraft. Without blend
# fields (`blend_args isa Tuple{}`, static from the cache type), these are
# `(ᶠG0, nothing)`. Otherwise, both are materialized once, so that
# `op.has_blend` is a run-time switch with concrete field types; the blended
# face flux is stored in `ᶠA0_out`, which the environment FCT flux overwrites
# after the solve.
@inline function cloud_species_environment_diffusion!(
    ᶠA0_out,
    ::Val{IsLiq},
    op,
    blend_args,
    ᶠG0,
    state,
    ᶜql1,
    ᶜqi1,
    ᶜχ0_in,
    ᶜp,
    ᶜT0,
    scratch,
    ᶜJ,
) where {IsLiq}
    blend_args isa Tuple{} && return (ᶠG0, nothing)
    FT = typeof(op.Δt)
    z = zero(FT)
    ᶜρ = state.ᶜρ
    ᶜρa1 = state.ᶜρa1
    ᶜρqt = state.ᶜρqt
    ᶜqt1 = state.ᶜqt1
    ᶜρql = state.ᶜρql
    ᶜρqi = state.ᶜρqi
    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜρa0_new = scratch.ρa0_new
    ᶠG0_buf = Operators.register_similar(ᶠG0, FT)
    if op.has_blend
        (ᶜρtke, ᶜl_mix, ᶜsgs_moments, ᶠA0_qv_s, ᶠA1_qv_s) = blend_args
        const_liq_tau =
            IsLiq &&
            !(op.cmp === nothing) &&
            (
                op.cmp.processes.cloud_liquid_formation isa
                Union{Nothing, CMP.CloudLiquidFormation}
            )
        blend_op = _EDMFCloudBlendOp{IsLiq, typeof(op.tps), typeof(op.cmp), FT}(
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
        ᶠdon_s = _donor_scale(ᶠA0_out, ᶜenv_m, ᶜJ, op.Δt)
        @. ᶠA0_out *= ᶠdon_s
    else
        @. ᶠG0_buf = ᶠG0
        @. ᶠA0_out = z
    end
    return (ᶠG0_buf, ᶠA0_out)
end

# Solve the environment and the grid mean of a cloud species for the solved
# updraft `ᶜχ1`: stores the low-order grid mean in `ᶜρχ` and the environment
# FCT flux in `ᶠA0_out`.
@inline function solve_cloud_species_environment!(
    ᶠA0_out,
    ᶜρχ,
    ᶜχ1,
    ::UpwMode,
    ::GMOrder,
    ᶠG0_eff,
    ᶠjf_extra,
    ᶠG1,
    ᶜχ0_in,
    ᶜρa1,
    scratch,
    ᶜJ,
    Δt::FT,
) where {UpwMode <: _UpwindMode, GMOrder <: _EnvOrder, FT}
    z = zero(FT)
    ᶜρa0_new = scratch.ρa0_new
    ᶠJF1_gm = scratch.JF1_rel
    ᶠJF0_gm = scratch.JF0_rel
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

# ----------------------------------------------------------------------------
# Coupled 1-moment updraft conversion
#
# `launch_cloud_species!` advances liquid first, then ice. With conversion
# it launches five kernels per species; passive transport uses only kernel 4.
#   1. `_EDMFCloudPass1Kernel`: updraft transport without sources.
#   2. `_EDMFUpdraftConversionEvalKernel`: coefficients of
#      `updraft_1m_cloud_conversion_cell` at the transported state.
#   3. `_EDMFCloudPass2UpdraftKernel`: updraft solve with the implicit source,
#      repeated without autoconversion in the cells that end below its
#      threshold (active set).
#   4. `_EDMFCloudSpeciesKernel`: environment and grid-mean solve.
#   5. `_EDMFRealizeConversionKernel`: increments of rain, snow, and the other
#      cloud phase that the solved condensate implies.
# `_EDMFPostCloudPrecipitationDensityKernel` then adds the rain and snow
# increments to the transported precipitation.
#
# The kernels share the scratch fields `ᶜuvw = ᶜtemp_UVW` (`:1` `r_tot`, `:2`
# `q_eq_eff`, `:3` the entry `χ1`), `ᶜuvwx = ᶜtemp_UVWxUVW` (`:1` `dq_r1`, `:2`
# `dq_s1`, `:3` `dq_li`, `:5` `ex_src`, `:6` `Δρχ`), `ᶜconv`
# (the `UpdraftConversionCoefficients`), and `ᶜflip` (the cells of the active
# set).
# ----------------------------------------------------------------------------

# Pointwise functor of `updraft_1m_cloud_conversion_cell` for level-parallel
# `@.` broadcasts, specialized on `IsLiq`.
struct _EDMFUpdraft1MCloudConversionOp{IsLiq, TPS, MPParams, FT}
    cmp::MPParams
    tps::TPS
    T_min_sgs::FT
    Δt::FT
end

@inline (op::_EDMFUpdraft1MCloudConversionOp{IsLiq})(
    args::Vararg{Any, N},
) where {IsLiq, N} = updraft_1m_cloud_conversion_cell(
    Val(IsLiq), op.cmp, op.tps, op.T_min_sgs, args..., op.Δt,
)

# Whether a column holds the cloud species on entry.
@inline function has_cloud_species_input(ᶜJ_1, ᶜρχ, ᶜχ1_entry, z)
    s_in = Operators.register_similar(ᶜJ_1, Int32)
    Operators.column_reduce!(
        |, s_in, (@. lazy(ifelse((ᶜρχ != z) | (ᶜχ1_entry > z), Int32(1), Int32(0)))),
    )
    return @inbounds(Fields.field_values(s_in)[]) != Int32(0)
end

# Whether any cell of a column has a coupled conversion source: an implicit
# rate, a precipitation-vapor coefficient, or an explicit source.
@inline function has_updraft_conversion_source(ᶜJ_1, ᶜr_rel, ᶜconv, ᶜex_src, z)
    ᶜc_p = ᶜconv.c_p
    s_src = Operators.register_similar(ᶜJ_1, Int32)
    Operators.column_reduce!(
        |,
        s_src,
        (@. lazy(
            ifelse(
                (ᶜr_rel > z) | (ᶜc_p > z) | (ᶜex_src > z),
                Int32(1), Int32(0),
            ),
        )),
    )
    return @inbounds(Fields.field_values(s_src)[]) != Int32(0)
end

# Coefficients `(r_tot, q_eq_eff, ex_src)` of the cloud condensate source after
# the active-set pass, from the coefficients `v` of
# `updraft_1m_cloud_conversion_cell`. Where `flip` is `true`, the solved
# condensate ended below the autoconversion threshold, and the coefficients
# are the Schur coefficients with `r_acnv = 0`; elsewhere,
# they are unchanged. `ex_src` is the frozen cloud liquid `dq_li_k` that enters
# an ice cell without an implicit rate.
# `v` is left untyped so `ClimaCore` broadcasts can pass
# `AutoBroadcaster{UpdraftConversionCoefficients{FT}}` directly (forwarding
# `getproperty`) instead of wrapping in `drop_auto_broadcasters`.
@inline function recompute_active_set(
    v,
    flip::Bool,
    dq_li_k::FT,
    Δt::FT,
    is_liq::Bool,
) where {FT}
    z = zero(FT)
    o = one(FT)
    (; r_tot, r_acnv, k_c) = v
    r_other = v.r_precip_same + v.r_cloud_other
    # Match the Schur sum order so rounding cannot leave a spurious sink.
    r_s = r_acnv + r_other
    r_wbf = ifelse(
        v.wbf_rate > z,
        max(z, r_tot - (k_c * (o + Δt * r_s) + r_s)),
        z,
    )
    r_tot_flip = k_c * (o + Δt * r_other) + r_other + r_wbf
    Δq_in = ifelse(is_liq, z, max(z, dq_li_k))
    q_eq_flip = ifelse(
        r_tot_flip > z,
        (k_c * v.q_eq_c + Δq_in / Δt) / max(r_tot_flip, floatmin(FT)),
        v.q_0,
    )
    r_tot_new = ifelse(flip, r_tot_flip, r_tot)
    return SA.SVector{3, FT}(
        r_tot_new,
        ifelse(flip, q_eq_flip, v.q_eq_eff),
        ifelse(r_tot_new <= z, Δq_in / Δt, z),
    )
end

# Pass only the rain and freezing increments to the ice pass. Rain is
# sink-only for vapor exchange, so no available-vapor bound is needed.
@inline function realize_liquid_conversion_cell(v, flip::Bool, χ1, Δt)
    result = MS.realize_cloud_conversion(v, !flip, χ1, zero(χ1), Δt)
    return SA.SVector(result.Δq_precip, result.Δq_freeze)
end

# The second pass can deposit at most the vapor left after rain and cloud
# formation. Its only precipitation increment is snow.
@inline function realize_ice_conversion_cell(v, flip::Bool, χ1, ql1, qt1, dq_r1, Δt)
    q_available = max(zero(χ1), qt1 - dq_r1 - max(zero(χ1), ql1))
    return MS.realize_cloud_conversion(v, !flip, χ1, q_available, Δt).Δq_precip
end

# Kernel 1: stores the entry `ᶜχ1` in `ᶜuvw.:3` and advances the updraft
# transport without sources.
struct _EDMFCloudPass1Kernel{UpwMode <: _UpwindMode, FT}
    updraft_kh_factor::FT
    Δt::FT
    has_updraft_diff::Bool
end

@inline function (op::_EDMFCloudPass1Kernel{UpwMode, FT})(
    ᶜχ1,
    ᶜρχ,
    ᶜρ,
    ᶜρa1,
    ᶜuvw,
    geom,
    ᶠK_h,
    scratch,
    lvl1,
) where {UpwMode, FT}
    z = zero(FT)
    ε = eps(FT)
    ᶜχ1_entry = ᶜuvw.components.data.:3
    @. ᶜχ1_entry = ᶜχ1
    if !has_cloud_species_input(lvl1.ᶜJ_1, ᶜρχ, ᶜχ1_entry, z)
        @. ᶜχ1 = z
        return nothing
    end
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜχ1_in = @. _entry_updraft_clamp(ᶜχ1_entry, ᶜρχ, ᶜρa1_in)
    ᶜχ0_in = @. (ᶜρχ - ᶜρa1_in * ᶜχ1_in) / max(ᶜρa0_in, ε)
    g1_op = _EDMFUpdraftConductanceC2F(op.updraft_kh_factor, op.has_updraft_diff)
    ᶠG1 = @. g1_op(ᶠlg, ᶠK_h, ᶜρa1)
    transport_cloud_species!(
        UpwMode(), op.Δt, ᶜχ1, ᶜχ1_in, ᶜχ0_in, ᶜρ, ᶜρa1, ᶠG1, scratch, ᶜJ, lvl1,
    )
    return nothing
end

# Source-free updraft solve shared by the predictor and passive transport.
@inline function transport_cloud_species!(
    ::UpwMode, Δt::FT, ᶜχ1, ᶜχ1_in, ᶜχ0_in, ᶜρ, ᶜρa1, ᶠG1, scratch, ᶜJ, lvl1,
) where {UpwMode, FT}
    z = zero(FT)
    ᶜρa1_in = scratch.ρa1_in
    ᶜε_tot = scratch.ε_tot
    ᶠV1 = scratch.V1
    ᶠF1 = scratch.F1_full
    E_sfc = max(z, @inbounds Fields.field_values(lvl1.sfc_mf_src)[])
    mat_u = _EDMFUpdraftMatrixF2C{false, UpwMode, FT}(Δt, E_sfc, z, true, false)
    rhs_u = _EDMFUpdraftRHSF2C{false, false, false, FT}(
        Δt, E_sfc, z, z, one(FT), z, true,
    )
    ᶜAs_u = @. mat_u(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ)
    ᶜrhs1 = @. rhs_u(ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in, ᶜχ0_in)
    ᶜχ1 .= _solve_edmf_updraft_column(ᶜAs_u.A, ᶜAs_u.s, ᶜrhs1)
    return nothing
end

# Kernel 2: evaluates the coefficients of `updraft_1m_cloud_conversion_cell`
# at the transported state into `ᶜconv`, with the implicit rate and equilibrium
# in `ᶜuvw.:1` and `.:2` and the explicit source in `ᶜuvwx.:5`.
struct _EDMFUpdraftConversionEvalKernel{IsLiq, TPS, MPParams, FT}
    cmp::MPParams
    tps::TPS
    T_min_sgs::FT
    Δt::FT
end

@inline function (op::_EDMFUpdraftConversionEvalKernel{
    IsLiq, TPS, MPParams, FT,
})(
    state,
    geom,
    ᶜp,
    ᶜuvw,
    ᶜuvwx,
    ᶜconv,
) where {IsLiq, TPS, MPParams, FT}
    z = zero(FT)
    Δt = op.Δt
    (; ᶜρa1, ᶜmse1, ᶜqt1, ᶜql1, ᶜqi1, ᶜqr1, ᶜqs1, ᶠu31) = state
    (; ᶜlg, ᶜΦ) = geom
    uvw_d = ᶜuvw.components.data
    uvwx_d = ᶜuvwx.components.data
    ᶜr_rel = uvw_d.:1
    ᶜq_eq = uvw_d.:2
    ᶜdq_r1 = uvwx_d.:1
    ᶜdq_li = uvwx_d.:3
    ᶜex_src = uvwx_d.:5
    ᶜw1 = @. lazy(get_physical_w(ᶜinterp(ᶠu31), ᶜlg))
    conv_op = _EDMFUpdraft1MCloudConversionOp{IsLiq, TPS, MPParams, FT}(
        op.cmp, op.tps, op.T_min_sgs, Δt,
    )
    @. ᶜconv = conv_op(
        ᶜρa1, ᶜmse1, ᶜqt1, ᶜql1, ᶜqi1, ᶜqr1, ᶜqs1, ᶜw1,
        ᶜdq_r1, ᶜdq_li, ᶜΦ, ᶜp,
    )
    ᶜr_rel .= ᶜconv.r_tot
    ᶜq_eq .= ᶜconv.q_eq_eff
    if IsLiq
        @. ᶜex_src = z
    else
        ε_num = ϵ_numerics(FT)
        @. ᶜdq_li = ifelse(
            ᶜρa1 > ε_num,
            clamped_freezing_inflow(ᶜqt1, ᶜql1, ᶜqi1, ᶜdq_r1, ᶜdq_li),
            z,
        )
        @. ᶜex_src = ifelse(ᶜr_rel <= z, ᶜdq_li / Δt, z)
    end
    return nothing
end

# Kernel 3: solves the updraft with the implicit source and repeats the solve
# without autoconversion in the cells that end below its threshold. Stores the
# grid-mean source `Δρχ` in `ᶜuvwx.:6`.
struct _EDMFCloudPass2UpdraftKernel{IsLiq, UpwMode <: _UpwindMode, FT}
    updraft_kh_factor::FT
    Δt::FT
    has_updraft_diff::Bool
end

@inline function (op::_EDMFCloudPass2UpdraftKernel{IsLiq, UpwMode, FT})(
    ᶜχ1,
    ᶜρχ,
    ᶜρ,
    ᶜρa1,
    geom,
    ᶠK_h,
    scratch,
    ᶜuvw,
    ᶜuvwx,
    ctrl,
) where {IsLiq, UpwMode, FT}
    Δt = op.Δt
    z = zero(FT)
    ε = eps(FT)
    uvw_d = ᶜuvw.components.data
    uvwx_d = ᶜuvwx.components.data
    ᶜr_rel_s = uvw_d.:1
    ᶜq_eq_s = uvw_d.:2
    ᶜχ1_entry = uvw_d.:3
    ᶜdq_li = uvwx_d.:3
    ᶜex_src = uvwx_d.:5
    ᶜΔρχ = uvwx_d.:6
    ᶜconv = ctrl.ᶜconv
    ᶜflip = ctrl.ᶜflip
    @. ᶜΔρχ = z

    has_updraft_conversion_source(ctrl.ᶜJ_1, ᶜr_rel_s, ᶜconv, ᶜex_src, z) ||
        return nothing

    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜε_tot = scratch.ε_tot
    ᶠV1 = scratch.V1
    ᶠF1 = scratch.F1_full
    E_sfc = max(z, @inbounds Fields.field_values(ctrl.sfc_mf_src)[])
    ᶜχ1_in = @. _entry_updraft_clamp(ᶜχ1_entry, ᶜρχ, ᶜρa1_in)
    ᶜχ0_in = @. (ᶜρχ - ᶜρa1_in * ᶜχ1_in) / max(ᶜρa0_in, ε)
    g1_op = _EDMFUpdraftConductanceC2F(op.updraft_kh_factor, op.has_updraft_diff)
    ᶠG1 = @. g1_op(ᶠlg, ᶠK_h, ᶜρa1)

    mat_ur = _EDMFUpdraftMatrixF2C{true, UpwMode, FT}(Δt, E_sfc, z, true, false)
    rhs_ur = _EDMFUpdraftRHSF2C{false, true, true, FT}(
        Δt, E_sfc, z, z, one(FT), z, true,
    )
    # Start with every candidate active: condensation can carry a cell up
    # through its threshold. Below threshold the active branch adds water.
    # Removing it lowers the solution of the upwind M-matrix and can push
    # other cells below threshold. Each correction removes at least one row.
    ᶜr_acnv = ᶜconv.r_acnv
    ᶜq_thr = ᶜconv.q_thr
    @. ᶜflip = false
    s_flip = Operators.register_similar(ctrl.ᶜJ_1, Int32)
    n = Operators.right_center_boundary_idx(ᶜJ)
    for pass in 0:n
        ᶜAs = @. mat_ur(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜr_rel_s)
        ᶜrhs = @. rhs_ur(
            ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in, ᶜχ0_in,
            ᶜex_src, ᶜr_rel_s, ᶜq_eq_s,
        )
        ᶜχ1 .= _solve_edmf_updraft_column(ᶜAs.A, ᶜAs.s, ᶜrhs)
        pass == n && break
        ᶜdrop = @. lazy((ᶜr_acnv > z) & (ᶜχ1 < ᶜq_thr))
        Operators.column_reduce!(
            |, s_flip, (@. lazy(ifelse(ᶜdrop & !ᶜflip, Int32(1), Int32(0)))),
        )
        @inbounds(Fields.field_values(s_flip)[]) == Int32(0) && break
        @. ᶜflip = ᶜflip | ᶜdrop
        ᶜup = @. lazy(recompute_active_set(ᶜconv, ᶜflip, ᶜdq_li, Δt, IsLiq))
        c1, c2, c3 = _GetComponent{1}(), _GetComponent{2}(), _GetComponent{3}()
        @. ᶜr_rel_s = c1(ᶜup)
        @. ᶜq_eq_s = c2(ᶜup)
        @. ᶜex_src = c3(ᶜup)
    end
    @. ᶜΔρχ = Δt * ᶜρa1 * (ᶜr_rel_s * (ᶜq_eq_s - ᶜχ1) + ᶜex_src)
    return nothing
end

# Kernel 4 computes environment diffusion from the entry cloud state. The
# coupled path adds the grid-mean source from pass 2. Without conversion this
# kernel also solves passive updraft transport, avoiding a separate launch.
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
    Δt::FT
    has_env_diff::Bool
    has_updraft_diff::Bool
    has_blend::Bool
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
    conv_env,
    lvl1,
) where {IsLiq, UpwMode, GMOrder, TPS, MPParams, FT}
    z = zero(FT)
    ᶜρa1 = state.ᶜρa1
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶠK_h = pre.ᶠK_h
    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    coupled = !(conv_env isa Tuple{})
    ᶜχ1_entry = coupled ? conv_env.ᶜuvw.components.data.:3 : ᶜχ1
    if !has_cloud_species_input(lvl1.ᶜJ_1, ᶜρχ, ᶜχ1_entry, z)
        if coupled
            has_source = has_updraft_conversion_source(
                lvl1.ᶜJ_1, conv_env.ᶜuvw.components.data.:1, conv_env.ᶜconv,
                conv_env.ᶜuvwx.components.data.:5, z,
            )
        else
            @. ᶜχ1 = z
            has_source = false
        end
        if !has_source
            @. ᶠA0_out = z
            return nothing
        end
    end

    ᶜχ1_in = @. _entry_updraft_clamp(ᶜχ1_entry, ᶜρχ, ᶜρa1_in)
    ᶜχ0_in = @. (ᶜρχ - ᶜρa1_in * ᶜχ1_in) / max(ᶜρa0_in, eps(FT))
    ᶠG0 = _edmf_env_conductance(ᶠlg, ᶠK_h, scratch.ρa0_new, op.has_env_diff)
    g1_op = _EDMFUpdraftConductanceC2F(op.updraft_kh_factor, op.has_updraft_diff)
    ᶠG1 = @. g1_op(ᶠlg, ᶠK_h, ᶜρa1)
    ᶠG0_eff, ᶠjf_extra = cloud_species_environment_diffusion!(
        ᶠA0_out, Val(IsLiq), op, blend_args, ᶠG0, state,
        IsLiq ? ᶜχ1_entry : state.ᶜql1, IsLiq ? state.ᶜqi1 : ᶜχ1_entry, ᶜχ0_in,
        pre.ᶜp, edmf.ᶜT0, scratch, ᶜJ,
    )
    if coupled
        ᶜΔρχ = conv_env.ᶜuvwx.components.data.:6
        @. ᶜρχ += ᶜΔρχ
    else
        transport_cloud_species!(
            UpwMode(), op.Δt, ᶜχ1, ᶜχ1_in, ᶜχ0_in, state.ᶜρ, ᶜρa1, ᶠG1, scratch, ᶜJ, lvl1,
        )
    end
    solve_cloud_species_environment!(
        ᶠA0_out, ᶜρχ, ᶜχ1, UpwMode(), GMOrder(), ᶠG0_eff, ᶠjf_extra, ᶠG1,
        ᶜχ0_in, ᶜρa1, scratch, ᶜJ, op.Δt,
    )
    return nothing
end

# Kernel 5: the liquid pass supplies rain and frozen cloud liquid to the
# ice pass. The ice pass supplies snow to the precipitation handoff.
struct _EDMFRealizeConversionKernel{IsLiq, FT}
    Δt::FT
end

@inline function (op::_EDMFRealizeConversionKernel{IsLiq, FT})(
    ᶜχ1,
    state,
    ᶜuvw,
    ᶜuvwx,
    ᶜconv,
    ᶜflip,
    ᶜJ_1,
) where {IsLiq, FT}
    Δt = op.Δt
    uvwx_d = ᶜuvwx.components.data
    ᶜdq_r1 = uvwx_d.:1
    has_updraft_conversion_source(
        ᶜJ_1, ᶜuvw.components.data.:1, ᶜconv, uvwx_d.:5, zero(FT),
    ) || return nothing
    if IsLiq
        ᶜdq_li = uvwx_d.:3
        comp1 = _GetComponent{1}()
        comp2 = _GetComponent{2}()
        ᶜout = @. realize_liquid_conversion_cell(ᶜconv, ᶜflip, ᶜχ1, Δt)
        @. ᶜdq_r1 = comp1(ᶜout)
        @. ᶜdq_li = comp2(ᶜout)
    else
        (; ᶜqt1, ᶜql1) = state
        ᶜdq_s1 = uvwx_d.:2
        @. ᶜdq_s1 = realize_ice_conversion_cell(ᶜconv, ᶜflip, ᶜχ1, ᶜql1, ᶜqt1, ᶜdq_r1, Δt)
    end
    return nothing
end

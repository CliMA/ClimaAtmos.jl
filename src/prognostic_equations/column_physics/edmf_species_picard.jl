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
# `launch_cloud_species!` advances liquid first, then ice. With the coupled
# sources it launches four kernels per species; passive transport uses only
# the last.
#   1. `_EDMFCloudPass1Kernel`: updraft transport without sources.
#   2. `_EDMFUpdraftConversionEvalKernel`: coefficients of
#      `updraft_1m_cloud_conversion_cell` at the transported state.
#   3. `_EDMFCloudPass2UpdraftKernel`: updraft solve with the implicit source,
#      repeated with the inactive source in the cells that end below the
#      autoconversion threshold (active set), then the increments of rain,
#      snow, and frozen cloud liquid that the solved condensate implies.
#   4. `_EDMFCloudSpeciesKernel`: environment and grid-mean solve.
# `_EDMFPostCloudPrecipitationDensityKernel` then adds the rain and snow
# increments to the transported precipitation.
#
# The kernels share `ᶜcoefficients` (the `UpdraftConversionCoefficients`),
# `ᶜinactive` (the cells outside the active set), and the components of
# `ᶜtemp_UVW` and `ᶜtemp_UVWxUVW` that `conversion_scratch` and
# `conversion_increments` name.
# Each kernel writes its outputs on every path, including the early exits.
# ----------------------------------------------------------------------------

# Components of `ᶜuvw = ᶜtemp_UVW` in the cloud phase: the grid-mean source
# `Δρχ` of the solved species and its updraft value on entry.
@inline conversion_scratch(ᶜuvw) = (;
    ᶜΔρχ = ᶜuvw.components.data.:1,
    ᶜχ1_entry = ᶜuvw.components.data.:3,
)

# Components of `ᶜuvwx = ᶜtemp_UVWxUVW` in the cloud phase: the updraft
# increments of rain and snow and the cloud liquid that freezes [kg/kg].
@inline conversion_increments(ᶜuvwx) = (;
    ᶜΔq_rai = ᶜuvwx.components.data.:1,
    ᶜΔq_sno = ᶜuvwx.components.data.:2,
    ᶜΔq_freeze = ᶜuvwx.components.data.:3,
)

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

# Whether any cell of a column has a coupled conversion source. In a column
# without one, the cloud source and the precipitation increments vanish.
@inline function has_updraft_conversion_source(ᶜJ_1, ᶜcoefficients)
    s_src = Operators.register_similar(ᶜJ_1, Int32)
    Operators.column_reduce!(
        |,
        s_src,
        (@. lazy(ifelse(MS.has_cloud_conversion(ᶜcoefficients), Int32(1), Int32(0)))),
    )
    return @inbounds(Fields.field_values(s_src)[]) != Int32(0)
end

# Rain increment and frozen cloud liquid `SVector(Δq_rai, Δq_freeze)` [kg/kg]
# of the liquid pass, which the ice pass reads, from the `coefficients` of the
# cell, its active-set flag `inactive`, and the solved cloud liquid `χ1`. Rain
# exchanges vapor as a sink only, so the available water does not enter.
# `coefficients` is untyped so that `ClimaCore` broadcasts pass the
# `UpdraftConversionCoefficients` of a cell through unchanged.
@inline function realize_liquid_conversion_cell(coefficients, inactive::Bool, χ1, Δt)
    result = MS.realize_cloud_conversion(coefficients, !inactive, χ1, zero(χ1), Δt)
    return SA.SVector(result.Δq_precip, result.Δq_freeze)
end

# Snow increment [kg/kg] of the ice pass from the solved cloud ice `χ1`. The
# deposition is bounded by the vapor left after the rain increment `Δq_rai`
# and the cloud liquid `ql1`.
@inline function realize_ice_conversion_cell(
    coefficients, inactive::Bool, χ1, ql1, qt1, Δq_rai, Δt,
)
    q_available = max(zero(χ1), qt1 - Δq_rai - max(zero(χ1), ql1))
    result = MS.realize_cloud_conversion(coefficients, !inactive, χ1, q_available, Δt)
    return result.Δq_precip
end

# Kernel 1: stores the entry `ᶜχ1` in the scratch and advances the updraft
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
    (; ᶜχ1_entry) = conversion_scratch(ᶜuvw)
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
# at the transported state into `ᶜcoefficients`. The ice pass first limits the
# frozen cloud liquid of the liquid pass to the space left for cloud ice.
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
    ᶜuvwx,
    ᶜcoefficients,
) where {IsLiq, TPS, MPParams, FT}
    z = zero(FT)
    (; ᶜρa1, ᶜmse1, ᶜqt1, ᶜql1, ᶜqi1, ᶜqr1, ᶜqs1, ᶠu31) = state
    (; ᶜlg, ᶜΦ) = geom
    ᶜw1 = @. lazy(get_physical_w(ᶜinterp(ᶠu31), ᶜlg))
    coefficients_op = _EDMFUpdraft1MCloudConversionOp{IsLiq, TPS, MPParams, FT}(
        op.cmp, op.tps, op.T_min_sgs, op.Δt,
    )
    if IsLiq
        @. ᶜcoefficients = coefficients_op(
            ᶜρa1, ᶜmse1, ᶜqt1, ᶜql1, ᶜqi1, ᶜqr1, ᶜqs1, ᶜw1, z, z, ᶜΦ, ᶜp,
        )
    else
        (; ᶜΔq_rai, ᶜΔq_freeze) = conversion_increments(ᶜuvwx)
        ε_num = ϵ_numerics(FT)
        @. ᶜΔq_freeze = ifelse(
            ᶜρa1 > ε_num,
            clamped_freezing_inflow(ᶜqt1, ᶜql1, ᶜqi1, ᶜΔq_rai, ᶜΔq_freeze),
            z,
        )
        @. ᶜcoefficients = coefficients_op(
            ᶜρa1, ᶜmse1, ᶜqt1, ᶜql1, ᶜqi1, ᶜqr1, ᶜqs1, ᶜw1,
            ᶜΔq_rai, ᶜΔq_freeze, ᶜΦ, ᶜp,
        )
    end
    return nothing
end

# Kernel 3: solves the updraft with the implicit source `source - rate * χ1`,
# repeating the solve with the inactive source in the cells that end below the
# autoconversion threshold. Stores the grid-mean source `Δρχ` and the
# increments that the solved condensate implies: rain and frozen cloud liquid
# in the liquid pass (which the ice pass reads), snow in the ice pass (from
# `state = (; ᶜqt1, ᶜql1)`; the liquid pass takes `()`).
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
    state,
) where {IsLiq, UpwMode, FT}
    Δt = op.Δt
    z = zero(FT)
    ε = eps(FT)
    (; ᶜΔρχ, ᶜχ1_entry) = conversion_scratch(ᶜuvw)
    (; ᶜΔq_rai, ᶜΔq_sno, ᶜΔq_freeze) = conversion_increments(ᶜuvwx)
    (; ᶜcoefficients, ᶜinactive) = ctrl

    if !has_updraft_conversion_source(ctrl.ᶜJ_1, ᶜcoefficients)
        @. ᶜΔρχ = z
        if IsLiq
            @. ᶜΔq_rai = z
            @. ᶜΔq_freeze = z
        else
            @. ᶜΔq_sno = z
        end
        return nothing
    end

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
    rhs_ur = _EDMFUpdraftRHSF2C{false, true, false, FT}(
        Δt, E_sfc, z, z, one(FT), z, true,
    )
    # Start with every candidate active: condensation can carry a cell up
    # through its threshold. Below the threshold, the active source exceeds
    # the inactive one. Switching a cell lowers the solution of the upwind
    # M-matrix everywhere, so a switched cell stays below its threshold and
    # other cells can follow. Each correction switches at least one cell.
    ᶜrate_active = ᶜcoefficients.rate
    ᶜsource_active = ᶜcoefficients.source
    ᶜrate_inactive = ᶜcoefficients.rate_inactive
    ᶜsource_inactive = ᶜcoefficients.source_inactive
    ᶜr_acnv = ᶜcoefficients.r_acnv
    ᶜq_threshold = ᶜcoefficients.q_threshold
    ᶜrate = @. lazy(ifelse(ᶜinactive, ᶜrate_inactive, ᶜrate_active))
    ᶜsource = @. lazy(ifelse(ᶜinactive, ᶜsource_inactive, ᶜsource_active))
    @. ᶜinactive = false
    s_drop = Operators.register_similar(ctrl.ᶜJ_1, Int32)
    n = Operators.right_center_boundary_idx(ᶜJ)
    for pass in 0:n
        ᶜAs = @. mat_ur(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜrate)
        ᶜrhs = @. rhs_ur(
            ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in, ᶜχ0_in, ᶜsource,
        )
        ᶜχ1 .= _solve_edmf_updraft_column(ᶜAs.A, ᶜAs.s, ᶜrhs)
        pass == n && break
        ᶜdrop = @. lazy((ᶜr_acnv > z) & (ᶜχ1 < ᶜq_threshold))
        Operators.column_reduce!(
            |, s_drop, (@. lazy(ifelse(ᶜdrop & !ᶜinactive, Int32(1), Int32(0)))),
        )
        @inbounds(Fields.field_values(s_drop)[]) == Int32(0) && break
        @. ᶜinactive = ᶜinactive | ᶜdrop
    end
    @. ᶜΔρχ = Δt * ᶜρa1 * (ᶜsource - ᶜrate * ᶜχ1)

    if IsLiq
        comp1 = _GetComponent{1}()
        comp2 = _GetComponent{2}()
        ᶜout = @. lazy(realize_liquid_conversion_cell(ᶜcoefficients, ᶜinactive, ᶜχ1, Δt))
        @. ᶜΔq_rai = comp1(ᶜout)
        @. ᶜΔq_freeze = comp2(ᶜout)
    else
        (; ᶜqt1, ᶜql1) = state
        @. ᶜΔq_sno =
            realize_ice_conversion_cell(
                ᶜcoefficients,
                ᶜinactive,
                ᶜχ1,
                ᶜql1,
                ᶜqt1,
                ᶜΔq_rai,
                Δt,
            )
    end
    return nothing
end

# Kernel 4 computes environment diffusion from the entry cloud state. The
# coupled path (`coupled_source = (; ᶜuvw, ᶜcoefficients)`) adds the grid-mean
# source of kernel 3. With `coupled_source = ()`, this kernel also solves the
# passive updraft transport.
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
    coupled_source,
    lvl1,
) where {IsLiq, UpwMode, GMOrder, TPS, MPParams, FT}
    z = zero(FT)
    ᶜρa1 = state.ᶜρa1
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶠK_h = pre.ᶠK_h
    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    coupled = !(coupled_source isa Tuple{})
    ᶜχ1_entry = coupled ? conversion_scratch(coupled_source.ᶜuvw).ᶜχ1_entry : ᶜχ1
    if !has_cloud_species_input(lvl1.ᶜJ_1, ᶜρχ, ᶜχ1_entry, z)
        if coupled
            has_source =
                has_updraft_conversion_source(lvl1.ᶜJ_1, coupled_source.ᶜcoefficients)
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
        (; ᶜΔρχ) = conversion_scratch(coupled_source.ᶜuvw)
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

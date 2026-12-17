# Upwinding mode of the EDMFX updraft scalar solves and draft mass flux onto
# the grid mean (mapped from `AtmosNumerics.edmfx_upwinding`):
#   - `_CenteredAdvection`: centered advection (`:none`)
#   - `_FirstOrderUpwind`: first-order donor-cell upwind (`:first_order`)
abstract type _UpwindMode end
struct _CenteredAdvection <: _UpwindMode end
struct _FirstOrderUpwind <: _UpwindMode end

@inline _edmfx_upwind_mode(::Val{:none}) = _CenteredAdvection()
@inline _edmfx_upwind_mode(::Val{:first_order}) = _FirstOrderUpwind()
_edmfx_upwind_mode(::Val{S}) where {S} =
    error("Unsupported edmfx_upwinding mode: $(repr(S))")

# Environment scalar reconstruction order of the two-stream EDMF solver
# (mapped from `AtmosNumerics.grid_mean_upwinding`):
#   - `_EnvFirstOrder`: first-order upwind (`:first_order`)
#   - `_EnvThirdOrderFCT`: third-order upwind with Zalesak FCT (`:vanleer_limiter`)
#   - `_EnvThirdOrder`: unlimited third-order upwind (`:third_order`)
abstract type _EnvOrder end
struct _EnvFirstOrder <: _EnvOrder end
struct _EnvThirdOrderFCT <: _EnvOrder end
struct _EnvThirdOrder <: _EnvOrder end

@inline _grid_mean_environment_order(::Val{:first_order}) = _EnvFirstOrder()
@inline _grid_mean_environment_order(::Val{:vanleer_limiter}) = _EnvThirdOrderFCT()
@inline _grid_mean_environment_order(::Val{:third_order}) = _EnvThirdOrder()
_grid_mean_environment_order(::Val{S}) where {S} =
    error("Unsupported grid_mean_upwinding mode: $(repr(S))")

# Source of the grid-mean vertical mass flux in `_EDMFUpdraftInitKernel`:
#   - `_GridMeanFluxFromMassFlux`: reconstructed step-integrated mass flux `ᶠF̃`
#   - `_GridMeanFluxFromVelocity`: face contravariant velocity `ᶠu³`
abstract type _GridMeanFluxSource end
struct _GridMeanFluxFromMassFlux <: _GridMeanFluxSource end
struct _GridMeanFluxFromVelocity <: _GridMeanFluxSource end

# Stretched-grid third-order upwind face increment over the donor value `y_c`,
# falling back to thickness-weighted linear interpolation adjacent to a
# boundary (`!has_far`).
@inline function _third_order_upwind_face_increment(
    y_c,
    y_d,
    y_u,
    h_c,
    h_d,
    h_uc,
    has_far::Bool,
)
    two_cell = h_c * (y_d - y_c) / (h_c + h_d)
    three_cell =
        (h_c / (h_uc + h_d)) *
        ((h_uc / (h_c + h_d)) * (y_d - y_c) + (h_d / h_uc) * (y_c - y_u))
    return ifelse(has_far, three_cell, two_cell)
end

# Clamp a nonnegative updraft scalar `χ1` so `ρa1 χ1 ≤ ρχ` when `ρχ ≥ 0` and
# `ρa1 > negligible_updraft_ρa(FT)`.
@inline function _entry_updraft_clamp(χ1::FT, ρχ::FT, ρa1::FT) where {FT}
    χ1_raw = max(zero(FT), χ1)
    return ifelse(
        (ρχ >= zero(FT)) & (ρa1 > negligible_updraft_ρa(FT)),
        min(χ1_raw, ρχ / ρa1),
        χ1_raw,
    )
end

# Clamped entry updraft scalar `χ1_p` and diagnostic environment residual
# `χ0 = (ρχ - ρa1 χ1_p) / max(ρa0, eps(FT))`.
@inline function _entry_updraft_env(
    χ1::FT,
    ρχ::FT,
    ρa1::FT,
    ρa0::FT,
) where {FT}
    χ1_p = _entry_updraft_clamp(χ1, ρχ, ρa1)
    χ0 = (ρχ - ρa1 * χ1_p) / max(ρa0, eps(FT))
    return (χ1_p, χ0)
end

# Updraft diffusive conductance at an interior face, using the harmonic mean of
# adjacent updraft mass fractions so diffusion shuts off across draft edges.
@inline function _updraft_face_conductance(
    ᶠlg_f,
    ρa1_lo::FT,
    ρa1_hi::FT,
    K_h_f::FT,
    updraft_kh_factor::FT,
) where {FT}
    ρa_min = negligible_updraft_ρa(FT)
    ρa1_harm = ifelse(
        (ρa1_lo > ρa_min) & (ρa1_hi > ρa_min),
        FT(2) * ρa1_lo * (ρa1_hi / (ρa1_lo + ρa1_hi)),
        zero(FT),
    )
    return vertical_face_conductance(ᶠlg_f, updraft_kh_factor * ρa1_harm * K_h_f)
end

# Predicate identifying a draft-free cell (`m1_in + Δt (F1_in + J E_sfc) ≤ ε² J ρ`)
# where the mass-flux draft scalar row falls back to velocity form to stay
# well-conditioned. Shared by `_edmf_updraft_row_scalars` and `_EDMFUpdraftRHSF2C`.
@inline function _updraft_cell_is_empty(
    m1_in_k::FT,
    F_in_bot::FT,
    F_in_top::FT,
    m_sfc_k::FT,
    J_k::FT,
    ρ_k::FT,
    Δt::FT,
) where {FT}
    m_act = m1_in_k + Δt * (F_in_bot + F_in_top + m_sfc_k)
    return m_act <= (eps(FT) * eps(FT)) * J_k * max(ρ_k, eps(FT))
end

# Scalar row `(sub, diag, sup, row_sum)` of the mass-flux updraft scalar
# tridiagonal matrix, obtained by subtracting `χ¹_new * (discrete ρa¹
# continuity)` from the conservative draft scalar equation, with exact
# non-cancelling row sum `row_sum = sub + diag + sup` for cancellation-free
# residual evaluation. Falls back to velocity form on empty cells where
# `_updraft_cell_is_empty` holds.
@inline function _edmf_updraft_row_scalars(
    F_bot::FT,
    F_top::FT,
    V_bot::FT,
    V_top::FT,
    g1_bot::FT,
    g1_top::FT,
    ε_k::FT,
    J_k::FT,
    inv_J_k::FT,
    ρ_k::FT,
    ρa1_in_k::FT,
    ρa1_new_k::FT,
    E_sfc_k::FT,
    r_sfc_vel_k::FT,
    r_rel_k::FT,
    Δt::FT,
    upw_mode::_UpwindMode,
) where {FT}
    z = zero(FT)
    F_in_bot = max(z, F_bot)
    F_in_top = max(z, -F_top)
    m1_in_k = J_k * ρa1_in_k
    m1_new_k = J_k * ρa1_new_k
    m_sfc_k = J_k * E_sfc_k
    is_empty = _updraft_cell_is_empty(
        m1_in_k, F_in_bot, F_in_top, m_sfc_k, J_k, ρ_k, Δt,
    )

    # Empty-cell velocity-form fallback.
    adv_top = -min(z, V_top) * inv_J_k
    adv_bot = max(z, V_bot) * inv_J_k
    row_sum_e = one(FT) + Δt * (ε_k + r_sfc_vel_k + r_rel_k)
    d_u_e = row_sum_e + Δt * (adv_top + adv_bot)
    u_u_e = -Δt * adv_top
    l_u_e = -Δt * adv_bot

    # Active-cell mass-flux form.
    m_local = m1_new_k * (ε_k + r_rel_k) + m_sfc_k
    row_sum_m = m1_in_k + Δt * m_local
    d_u_m = row_sum_m + Δt * (F_in_bot + F_in_top + g1_top + g1_bot)
    u_u_m = -Δt * (F_in_top + g1_top)
    l_u_m = -Δt * (F_in_bot + g1_bot)

    if upw_mode isa _CenteredAdvection
        # Tuned conditioning floor (`0.1` in velocity form, `0.1 * d_u` in mass
        # form, matching the `0.1 / Δt` growth bound in `_EDMFRhoaMatrixF2C`):
        # when centered advection reduces the diagonal below this floor, fall
        # back to first-order upwind in that cell to keep pivots positive.
        v_top = FT(0.5) * V_top * inv_J_k
        v_bot = FT(0.5) * V_bot * inv_J_k
        d_c_e = row_sum_e + Δt * (v_bot - v_top)
        use_c_e = d_c_e >= FT(0.1)
        l_e = ifelse(use_c_e, -Δt * v_bot, l_u_e)
        d_e = ifelse(use_c_e, d_c_e, d_u_e)
        u_e = ifelse(use_c_e, Δt * v_top, u_u_e)

        d_c_m = row_sum_m + Δt * (FT(0.5) * (F_bot - F_top) + g1_top + g1_bot)
        use_c_m = d_c_m >= FT(0.1) * d_u_m
        l_m = ifelse(use_c_m, -Δt * (FT(0.5) * F_bot + g1_bot), l_u_m)
        d_m = ifelse(use_c_m, d_c_m, d_u_m)
        u_m = ifelse(use_c_m, Δt * (FT(0.5) * F_top - g1_top), u_u_m)

        return (
            ifelse(is_empty, l_e, l_m),
            ifelse(is_empty, d_e, d_m),
            ifelse(is_empty, u_e, u_m),
            ifelse(is_empty, row_sum_e, row_sum_m),
        )
    end
    return (
        ifelse(is_empty, l_u_e, l_u_m),
        ifelse(is_empty, d_u_e, d_u_m),
        ifelse(is_empty, u_u_e, u_u_m),
        ifelse(is_empty, row_sum_e, row_sum_m),
    )
end

# Temperatures `(T_dep_max, T_vap_nuc)` of `CMNe.INP_limiter`: above
# `T_dep_max`, cloud ice does not form by deposition, and above `T_vap_nuc`, it
# forms only in the presence of cloud liquid. Both are the freezing temperature
# for formation options without these limits, as in the defaults of
# `CMNe.INP_limiter`.
@inline function _ice_deposition_limits(
    opt::CMP.TemperatureDependentIceNumber,
    mp::CMP.Microphysics1MParams,
    tps,
)
    fit = CMP.process_params(mp, opt)
    return (fit.T_dep_max, fit.T_vap_nuc)
end
@inline function _ice_deposition_limits(_, _, tps)
    T_freeze = TD.Parameters.T_freeze(tps)
    return (T_freeze, T_freeze)
end

# Temperature of homogeneous freezing, below which cloud liquid does not form;
# `-Inf` for formation options without it.
@inline _liquid_homogeneous_freezing_temperature(
    opt::CMP.CloudLiquidFormation,
    mp::CMP.Microphysics1MParams,
    ::Type{FT},
) where {FT} = CMP.process_params(mp, opt).T_hom
@inline _liquid_homogeneous_freezing_temperature(_, _, ::Type{FT}) where {FT} = FT(-Inf)

# Rate per unit vapor excess [1/s] of a cloud condensate that relaxes toward
# saturation with the timescale `τ` and the latent-heat factor `Γ_cm`. It is
# zero for an infinite timescale and where the scheme gives no source `S` for
# an excess `δ` beyond the round-off tolerance `tol`.
@inline function _cloud_relaxation_coefficient(S, τ, Γ_cm, δ, tol)
    FT = typeof(S)
    τ_c = clamp(τ, eps(FT), floatmax(FT))
    c = ifelse(τ < floatmax(FT), one(FT) / (τ_c * Γ_cm), zero(FT))
    off = (S == zero(FT)) & (abs(δ) > tol)
    return ifelse(off, zero(FT), c)
end

# State of the transported updraft at one cell for the `CloudMicrophysics`
# rates: the tuples `micro` and `thermo` (with the vertical velocity `w_k`),
# the vapor `qv_tr`, and the liquid and ice totals, from the effective total
# water `qte_k = q_tot - q_rai - q_sno`, the cloud condensate, and the
# precipitation at fixed moist static energy `mse1_k` and pressure `p_k`.
@inline function updraft_1m_cell_state(
    tps, T_min_sgs::FT, mse1_k, Φ_k, p_k, qte_k, ql_tr, qi_tr, qr_k, qs_k, w_k,
) where {FT}
    q_tot = qte_k + qr_k + qs_k
    q_liq_tot = ql_tr + qr_k
    q_ice_tot = qi_tr + qs_k
    T = max(
        T_min_sgs,
        TD.air_temperature(
            tps, TD.ph(), mse1_k - Φ_k, q_tot, q_liq_tot, q_ice_tot,
        ),
    )
    ρ = max(eps(FT), TD.air_density(tps, T, p_k, q_tot, q_liq_tot, q_ice_tot))
    micro = (; q_tot, q_lcl = ql_tr, q_icl = qi_tr, q_rai = qr_k, q_sno = qs_k)
    thermo = (; ρ, T, w = w_k)
    qv_tr = max(zero(FT), qte_k - ql_tr - qi_tr)
    return (; micro, thermo, qv_tr, q_liq_tot, q_ice_tot)
end

# 1-moment updraft cloud phase-relaxation coefficients `(r_relax, q_eq)`
# (`[1/s]`, `[kg/kg]`) at a single cell of the transported updraft state,
# following `CloudMicrophysics.MicrophysicsNonEq`: the condensate relaxes at
# rate `r_relax = 1 / τ` toward `q_eq = q + S τ = q + δ / Γ`, where `S` is the
# condensation/evaporation (`IsLiq = true`) or deposition/sublimation
# (`IsLiq = false`) tendency, `δ = q_v - q_sat` is the vapor excess, and `Γ` is
# `CMNe.gamma_helper`. At the transported state, `r_relax * (q_eq - q)` equals
# `S`, including the evaporation bound `S ≥ -q / τ` enforced by `q_eq ≥ 0`;
# `q_eq` is clamped to `[0, q_avail_max]` in this function before returning.
# When `is_qte = true`, `q_tot_arg_k` holds `q_tot_eff = q_tot - q_rai - q_sno`;
# otherwise it holds full `q_tot`.
@inline function _updraft_1m_cloud_relaxation_cell(
    ::Val{IsLiq},
    mp,
    tps,
    T_min_sgs::FT,
    ρa1_k::FT,
    mse1_k::FT,
    q_tot_arg_k::FT,
    ql_ref_k::FT,
    qi_ref_k::FT,
    qr1_k::FT,
    qs1_k::FT,
    Φ_k::FT,
    p_k::FT,
    is_qte::Bool,
) where {IsLiq, FT}
    z = zero(FT)
    ε = eps(FT)
    ρa1_k <= negligible_updraft_ρa(FT) && return (z, z)

    R_v = FT(TD.Parameters.R_v(tps))
    procs = mp.processes
    T_hom =
        IsLiq ?
        _liquid_homogeneous_freezing_temperature(procs.cloud_liquid_formation, mp, FT) :
        FT(-Inf)
    T_dep_max, T_vap_nuc = _ice_deposition_limits(procs.cloud_ice_formation, mp, tps)
    q_min = TD.Parameters.q_min(tps)

    qr_k = max(z, qr1_k)
    qs_k = max(z, qs1_k)
    qte_k = is_qte ? max(z, q_tot_arg_k) : max(z, q_tot_arg_k - qr_k - qs_k)
    ql_tr = clamp(ql_ref_k, z, qte_k)
    qi_tr = clamp(qi_ref_k, z, max(z, qte_k - ql_tr))
    (; micro, thermo, qv_tr, q_liq_tot, q_ice_tot) = updraft_1m_cell_state(
        tps, T_min_sgs, mse1_k, Φ_k, p_k, qte_k, ql_tr, qi_tr, qr_k, qs_k, z,
    )
    T1_tr = thermo.T
    ρ1_tr = thermo.ρ

    if IsLiq
        q_sat = TD.q_vap_saturation(tps, T1_tr, ρ1_tr, TD.Liquid())
        (ql_tr <= z) & (qv_tr <= q_sat) && return (z, z)
        S_cm = CMNe.conv_q_vap_to_q_lcl(
            procs.cloud_liquid_formation, mp, tps, micro, thermo,
        )
        τ_cm = CMNe.τ_vap_to_q_lcl(
            procs.cloud_liquid_formation, mp, tps, micro, thermo,
        )
        L_lat = TD.latent_heat_vapor(tps, T1_tr)
        block_src = T1_tr < T_hom
        q_self = ql_tr
        q_avail_max = max(z, qte_k - qi_tr)
    else
        # `CMNe.INP_limiter` for a positive tendency.
        block_src =
            (T1_tr > T_dep_max) | ((T1_tr > T_vap_nuc) & (ql_tr <= q_min))
        (qi_tr <= z) & block_src && return (z, z)
        q_sat = TD.q_vap_saturation(tps, T1_tr, ρ1_tr, TD.Ice())
        (qi_tr <= z) & (qv_tr <= q_sat) && return (z, z)
        S_cm = CMNe.conv_q_vap_to_q_icl(
            procs.cloud_ice_formation, mp, tps, micro, thermo,
        )
        τ_cm = CMNe.τ_vap_to_q_icl(
            procs.cloud_ice_formation, mp, tps, micro, thermo,
        )
        L_lat = TD.latent_heat_sublim(tps, T1_tr)
        q_self = qi_tr
        q_avail_max = max(z, qte_k - ql_tr)
    end

    cp_m = TD.cp_m(tps, micro.q_tot, q_liq_tot, q_ice_tot)
    dqsat_dT_cm = CMNe.dqcld_dT(q_sat, L_lat, R_v, T1_tr)
    Γ_cm = CMNe.gamma_helper(L_lat, cp_m, dqsat_dT_cm)
    δ_tr = qv_tr - q_sat
    q_tol = ε * max(q_sat, floatmin(FT))
    c_raw = ifelse(
        block_src & (δ_tr > z),
        z,
        _cloud_relaxation_coefficient(S_cm, τ_cm, Γ_cm, δ_tr, q_tol),
    )

    if c_raw <= z
        return (z, q_self)
    else
        return (c_raw * Γ_cm, clamp(q_self + δ_tr / Γ_cm, z, q_avail_max))
    end
end

const UpdraftConversionCoefficients = MS.CloudConversionCoefficients

# Limit freezing to the space left for cloud ice after the rain transfer.
@inline function clamped_freezing_inflow(
    q_tot_arg_k::FT,
    ql_ref_k::FT,
    qi_ref_k::FT,
    dq_r1_k::FT,
    dq_li_k::FT,
) where {FT}
    z = zero(FT)
    qte_k = max(z, q_tot_arg_k - dq_r1_k)
    ql_tr = clamp(ql_ref_k, z, qte_k)
    q_ice_cap = max(z, qte_k - ql_tr)
    qi_pre = clamp(qi_ref_k, z, q_ice_cap)
    qi_tr = clamp(qi_pre + max(z, dq_li_k), z, q_ice_cap)
    return max(z, qi_tr - qi_pre)
end

# Reconstruct the transported parcel at fixed pressure and moist static
# energy. The ice pass uses the rain and freezing increments of the liquid
# pass. Cells with negligible draft mass have zero source coefficients.
@inline function updraft_1m_cloud_conversion_cell(
    ::Val{IsLiq},
    mp,
    tps,
    T_min_sgs::FT,
    ρa1_k::FT,
    mse1_k::FT,
    q_tot_arg_k::FT,
    ql_ref_k::FT,
    qi_ref_k::FT,
    qr1_k::FT,
    qs1_k::FT,
    w1_k::FT,
    dq_r1_k::FT,
    dq_li_k::FT,
    Φ_k::FT,
    p_k::FT,
    Δt::FT,
)::UpdraftConversionCoefficients{FT} where {IsLiq, FT}
    z = zero(FT)
    dq_r = IsLiq ? z : dq_r1_k
    Δq_in =
        IsLiq ? z : clamped_freezing_inflow(
            q_tot_arg_k, ql_ref_k, qi_ref_k, dq_r, dq_li_k,
        )
    qte_k = max(z, q_tot_arg_k - dq_r)
    ql_tr = clamp(ql_ref_k, z, qte_k)
    qi_tr = clamp(qi_ref_k, z, max(z, qte_k - ql_tr)) + Δq_in
    qr_k = max(z, max(z, qr1_k) + dq_r)
    qs_k = max(z, qs1_k)
    (; micro, thermo) = updraft_1m_cell_state(
        tps, T_min_sgs, mse1_k, Φ_k, p_k, qte_k, ql_tr, qi_tr, qr_k, qs_k, w1_k,
    )
    q = MS.Condensates1M(ql_tr, qi_tr, qr_k, qs_k)
    coefficients = MS.prepare_cloud_conversion(
        Val(IsLiq), MS.FixedPressureEnthalpy(), mp, tps,
        thermo.ρ, thermo.T, thermo.w, micro.q_tot, q, Δq_in, Δt,
    )
    has_updraft = ρa1_k > ϵ_numerics(FT)
    return map(x -> ifelse(has_updraft, x, z), coefficients)
end

# ----------------------------------------------------------------------------
# Level-parallel ClimaCore operators for two-stream EDMF scalar sweeps
# ----------------------------------------------------------------------------

@inline _positive_clamp(x::FT) where {FT <: AbstractFloat} = max(zero(FT), x)
@inline _positive_clamp(x::SA.SVector{N, FT}) where {N, FT} = max.(zero(FT), x)

# Environment face diffusive conductance `G0` (`0` on boundary faces or when
# `!has_env_diff`).
@inline function _edmf_env_conductance(ᶠlg, ᶠK_h, ᶜρa0, has_env_diff::Bool)
    z = zero(eltype(ᶜρa0))
    ᶠset_zero = _zero_boundary_op(z)
    return @. ᶠset_zero(
        ifelse(
            has_env_diff,
            vertical_face_conductance(ᶠlg, ᶠinterp(ᶜρa0) * ᶠK_h),
            z,
        ),
    )
end

# Updraft face diffusive conductance `G1` using the harmonic mean of adjacent
# `ᶜρa1` (`0` on boundary faces or when `!has_updraft_diff`).
struct _EDMFUpdraftConductanceC2F{FT} <: Operators.FiniteDifferenceOperator
    updraft_kh_factor::FT
    has_updraft_diff::Bool
end
Operators.return_space(::_EDMFUpdraftConductanceC2F, ᶠlg, ᶠK_h, ᶜρa1) =
    Operators.check_faces(ᶠlg, ᶠK_h) && Operators.check_centers(ᶜρa1) &&
    Fields.shared_space(ᶠlg)
Operators.return_eltype(::_EDMFUpdraftConductanceC2F{FT}, ᶠlg, ᶠK_h, ᶜρa1) where {FT} = FT
Operators.stencil_interior_width(::_EDMFUpdraftConductanceC2F, ᶠlg, ᶠK_h, ᶜρa1) =
    ((0, 0), (0, 0), (-Operators.half, Operators.half))
Operators.reads_without_branching(::_EDMFUpdraftConductanceC2F) = true
Operators.reads_neighbors(::_EDMFUpdraftConductanceC2F, ᶠlg, ᶠK_h, ᶜρa1) =
    (Val(false), Val(false), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFUpdraftConductanceC2F, space, idx, ᶠlg, ᶠK_h, ᶜρa1,
) = Operators.stencil_interior(op, space, idx, ᶠlg, ᶠK_h, ᶜρa1)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFUpdraftConductanceC2F{FT}, space, idx, ᶠlg, ᶠK_h, ᶜρa1,
) where {FT}
    z = zero(FT)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    ρa1_lo = Operators.column_value(ᶜρa1, space, clamp(idx - Operators.half, c_lo, c_hi))
    ρa1_hi = Operators.column_value(ᶜρa1, space, clamp(idx + Operators.half, c_lo, c_hi))
    lg_f = Operators.column_value(ᶠlg, space, idx)
    K_h_f = Operators.column_value(ᶠK_h, space, idx)
    g_f = _updraft_face_conductance(lg_f, ρa1_lo, ρa1_hi, K_h_f, op.updraft_kh_factor)
    return ifelse(is_boundary | !op.has_updraft_diff, z, g_f)
end

# Updraft mass-flux scalar tridiagonal matrix row and exact non-cancelling row
# sum `(; A::TridiagonalMatrixRow{FT}, s::FT)` on cell centers (with
# velocity-form fallback on empty cells). `UpwMode <: _UpwindMode`
# selects centered or first-order upwind advection. When `HasRelax` is `true`,
# takes a 9th argument `ᶜr_relax`.
struct _EDMFUpdraftMatrixF2C{HasRelax, UpwMode <: _UpwindMode, FT} <:
       Operators.FiniteDifferenceOperator
    Δt::FT
    E_sfc::FT
    r_sfc_1::FT
    apply_diff::Bool
    apply_sfc::Bool
end

Operators.return_space(
    ::_EDMFUpdraftMatrixF2C{false}, ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
) =
    Operators.check_faces(ᶠF1, ᶠV1, ᶠG1) &&
    Operators.check_centers(ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ) &&
    Fields.shared_space(ᶜJ)
Operators.return_space(
    ::_EDMFUpdraftMatrixF2C{true}, ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ, ᶜr_rel,
) =
    Operators.check_faces(ᶠF1, ᶠV1, ᶠG1) &&
    Operators.check_centers(ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ, ᶜr_rel) &&
    Fields.shared_space(ᶜJ)
Operators.return_eltype(
    ::_EDMFUpdraftMatrixF2C{<:Any, <:Any, FT}, args...,
) where {FT} = @NamedTuple{A::MatrixFields.TridiagonalMatrixRow{FT}, s::FT}
Operators.stencil_interior_width(
    ::_EDMFUpdraftMatrixF2C{false}, ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
) = (
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
)
Operators.stencil_interior_width(
    ::_EDMFUpdraftMatrixF2C{true}, ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ, ᶜr_rel,
) = (
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
)
Operators.reads_without_branching(::_EDMFUpdraftMatrixF2C) = true
Operators.reads_neighbors(
    ::_EDMFUpdraftMatrixF2C{false}, ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
) = (
    Val(true),
    Val(true),
    Val(true),
    Val(false),
    Val(false),
    Val(false),
    Val(false),
    Val(false),
)
Operators.reads_neighbors(
    ::_EDMFUpdraftMatrixF2C{true}, ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ, ᶜr_rel,
) = (
    Val(true), Val(true), Val(true),
    Val(false), Val(false), Val(false), Val(false), Val(false), Val(false),
)
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFUpdraftMatrixF2C, space, idx, args...,
) = Operators.stencil_interior(op, space, idx, args...)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFUpdraftMatrixF2C{HasRelax, UpwMode, FT},
    space,
    idx,
    ᶠF1,
    ᶠV1,
    ᶠG1,
    ᶜε_tot,
    ᶜρ,
    ᶜρa1_in,
    ᶜρa1_new,
    ᶜJ,
    extra...,
) where {HasRelax, UpwMode, FT}
    z = zero(FT)
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    not_bot = idx > c_lo
    not_top = idx < c_hi
    F_bot = ifelse(not_bot, Operators.column_value(ᶠF1, space, idx - Operators.half), z)
    F_top = ifelse(not_top, Operators.column_value(ᶠF1, space, idx + Operators.half), z)
    V_bot = ifelse(not_bot, Operators.column_value(ᶠV1, space, idx - Operators.half), z)
    V_top = ifelse(not_top, Operators.column_value(ᶠV1, space, idx + Operators.half), z)
    g1_bot = ifelse(
        op.apply_diff & not_bot,
        Operators.column_value(ᶠG1, space, idx - Operators.half),
        z,
    )
    g1_top = ifelse(
        op.apply_diff & not_top,
        Operators.column_value(ᶠG1, space, idx + Operators.half),
        z,
    )
    J_k = Operators.column_value(ᶜJ, space, idx)
    E_sfc_k = ifelse(idx == c_lo, op.E_sfc, z)
    r_sfc_k = ifelse((idx == c_lo) & op.apply_sfc, op.r_sfc_1, z)
    r_rel_k = HasRelax ? Operators.column_value(extra[1], space, idx) : z
    l_k, d_k, u_k, row_sum = _edmf_updraft_row_scalars(
        F_bot, F_top, V_bot, V_top, g1_bot, g1_top,
        Operators.column_value(ᶜε_tot, space, idx),
        J_k, inv(J_k),
        Operators.column_value(ᶜρ, space, idx),
        Operators.column_value(ᶜρa1_in, space, idx),
        Operators.column_value(ᶜρa1_new, space, idx),
        E_sfc_k, r_sfc_k, r_rel_k, op.Δt, UpwMode(),
    )
    return (; A = MatrixFields.TridiagonalMatrixRow(l_k, d_k, u_k), s = row_sum)
end

# Right-hand side of the mass-flux updraft scalar solve (with empty-cell
# velocity fallback matching `_EDMFUpdraftMatrixF2C`). `ApplySfc` enables
# scalar surface buoyancy and flux forcing (gated at run time by `use_sfc`, as
# `HasExtra` is gated by `use_extra`), keeping `ApplySfc = false` type-stable
# for `SA.SVector{N, FT}` batched tracers.
struct _EDMFUpdraftRHSF2C{ApplySfc, HasExtra, HasRelax, FT} <:
       Operators.FiniteDifferenceOperator
    Δt::FT
    E_sfc::FT
    JF_sfc::FT
    r_sfc_1::FT
    ρ1_1_safe::FT
    χ_buoyant::FT
    limit_pos::Bool
    use_sfc::Bool
    use_extra::Bool
end
@inline _EDMFUpdraftRHSF2C{ApplySfc, HasExtra, HasRelax, FT}(
    Δt, E_sfc, JF_sfc, r_sfc_1, ρ1_1_safe, χ_buoyant, limit_pos,
) where {ApplySfc, HasExtra, HasRelax, FT} =
    _EDMFUpdraftRHSF2C{ApplySfc, HasExtra, HasRelax, FT}(
        Δt, E_sfc, JF_sfc, r_sfc_1, ρ1_1_safe, χ_buoyant, limit_pos, ApplySfc, HasExtra,
    )

Operators.return_space(
    ::_EDMFUpdraftRHSF2C{<:Any, false, false}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in,
) =
    Operators.check_faces(ᶠF1) &&
    Operators.check_centers(ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ, ᶜχ1_in, ᶜχ0_in) &&
    Fields.shared_space(ᶜJ)
Operators.return_space(
    ::_EDMFUpdraftRHSF2C{<:Any, true, false}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in, ᶜex,
) =
    Operators.check_faces(ᶠF1) &&
    Operators.check_centers(ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ, ᶜχ1_in, ᶜχ0_in, ᶜex) &&
    Fields.shared_space(ᶜJ)
Operators.return_space(
    ::_EDMFUpdraftRHSF2C{<:Any, false, true}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in, ᶜr, ᶜq,
) =
    Operators.check_faces(ᶠF1) &&
    Operators.check_centers(ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ, ᶜχ1_in, ᶜχ0_in, ᶜr, ᶜq) &&
    Fields.shared_space(ᶜJ)
Operators.return_space(
    ::_EDMFUpdraftRHSF2C{<:Any, true, true}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in, ᶜex, ᶜr, ᶜq,
) =
    Operators.check_faces(ᶠF1) &&
    Operators.check_centers(
        ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ, ᶜχ1_in, ᶜχ0_in, ᶜex, ᶜr, ᶜq,
    ) &&
    Fields.shared_space(ᶜJ)
Operators.return_eltype(
    ::_EDMFUpdraftRHSF2C, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ, ᶜχ1_in, ᶜχ0_in, extra...,
) = eltype(ᶜχ1_in)
Operators.stencil_interior_width(
    ::_EDMFUpdraftRHSF2C{<:Any, false, false}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in,
) = (
    (-Operators.half, Operators.half),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
    (0, 0),
)
Operators.stencil_interior_width(
    ::_EDMFUpdraftRHSF2C{<:Any, true, false}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in, ᶜex,
) = (
    (-Operators.half, Operators.half),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
)
Operators.stencil_interior_width(
    ::_EDMFUpdraftRHSF2C{<:Any, false, true}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in, ᶜr, ᶜq,
) = (
    (-Operators.half, Operators.half),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
)
Operators.stencil_interior_width(
    ::_EDMFUpdraftRHSF2C{<:Any, true, true}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in, ᶜex, ᶜr, ᶜq,
) = (
    (-Operators.half, Operators.half),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
)
Operators.reads_without_branching(::_EDMFUpdraftRHSF2C) = true
Operators.reads_neighbors(
    ::_EDMFUpdraftRHSF2C{<:Any, false, false}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in,
) = (
    Val(true),
    Val(false),
    Val(false),
    Val(false),
    Val(false),
    Val(false),
    Val(false),
    Val(false),
)
Operators.reads_neighbors(
    ::_EDMFUpdraftRHSF2C{<:Any, true, false}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in, ᶜex,
) = (
    Val(true),
    Val(false), Val(false), Val(false), Val(false), Val(false), Val(false), Val(false),
    Val(false),
)
Operators.reads_neighbors(
    ::_EDMFUpdraftRHSF2C{<:Any, false, true}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in, ᶜr, ᶜq,
) = (
    Val(true),
    Val(false), Val(false), Val(false), Val(false), Val(false), Val(false), Val(false),
    Val(false), Val(false),
)
Operators.reads_neighbors(
    ::_EDMFUpdraftRHSF2C{<:Any, true, true}, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1_new, ᶜJ,
    ᶜχ1_in, ᶜχ0_in, ᶜex, ᶜr, ᶜq,
) = (
    Val(true),
    Val(false), Val(false), Val(false), Val(false), Val(false), Val(false), Val(false),
    Val(false), Val(false), Val(false),
)
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFUpdraftRHSF2C, space, idx, args...,
) = Operators.stencil_interior(op, space, idx, args...)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFUpdraftRHSF2C{ApplySfc, HasExtra, HasRelax, FT},
    space,
    idx,
    ᶠF1,
    ᶜε_tot,
    ᶜρ,
    ᶜρa1_in,
    ᶜρa1_new,
    ᶜJ,
    ᶜχ1_in,
    ᶜχ0_in,
    extra...,
) where {ApplySfc, HasExtra, HasRelax, FT}
    z = zero(FT)
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    is_bot = idx == c_lo
    F_in_bot = ifelse(
        idx > c_lo,
        max(z, Operators.column_value(ᶠF1, space, idx - Operators.half)),
        z,
    )
    F_in_top = ifelse(
        idx < c_hi,
        max(z, -Operators.column_value(ᶠF1, space, idx + Operators.half)),
        z,
    )
    J_k = Operators.column_value(ᶜJ, space, idx)
    ρ_k = Operators.column_value(ᶜρ, space, idx)
    ρa1_in_k = Operators.column_value(ᶜρa1_in, space, idx)
    ρa1_new_k = Operators.column_value(ᶜρa1_new, space, idx)
    m1_in_k = J_k * ρa1_in_k
    m1_new_k = J_k * ρa1_new_k
    m_sfc_k = ifelse(is_bot, J_k * op.E_sfc, z)
    is_empty = _updraft_cell_is_empty(
        m1_in_k, F_in_bot, F_in_top, m_sfc_k, J_k, ρ_k, op.Δt,
    )

    χ1_raw = Operators.column_value(ᶜχ1_in, space, idx)
    χ0_raw = Operators.column_value(ᶜχ0_in, space, idx)
    χ1_o = op.limit_pos ? _positive_clamp(χ1_raw) : χ1_raw
    χ0_o = op.limit_pos ? _positive_clamp(χ0_raw) : χ0_raw
    ε_k = Operators.column_value(ᶜε_tot, space, idx)
    src_k = ε_k * χ0_o
    if HasExtra && op.use_extra
        src_k = src_k + Operators.column_value(extra[1], space, idx)
    end
    if HasRelax
        r_idx = HasExtra ? 2 : 1
        r_rel_k = Operators.column_value(extra[r_idx], space, idx)
        q_eq_k = Operators.column_value(extra[r_idx + 1], space, idx)
        src_k = src_k + r_rel_k * q_eq_k
    end

    z_χ = zero(χ1_o)
    sfc_vel, sfc_mass = if ApplySfc
        sv = ifelse(
            is_bot & op.use_sfc,
            op.Δt * (op.r_sfc_1 * op.χ_buoyant + op.JF_sfc * inv(J_k) / op.ρ1_1_safe),
            z_χ,
        )
        a1_sfc = ρa1_new_k / op.ρ1_1_safe
        sm = ifelse(
            is_bot,
            ifelse(
                op.use_sfc,
                op.Δt * (m_sfc_k * op.χ_buoyant + a1_sfc * op.JF_sfc),
                op.Δt * (m_sfc_k * χ0_o),
            ),
            z_χ,
        )
        (sv, sm)
    else
        (z_χ, ifelse(is_bot, op.Δt * (m_sfc_k * χ0_o), z_χ))
    end
    rhs_empty = χ1_o + op.Δt * src_k + sfc_vel
    rhs_mass = m1_in_k * χ1_o + (op.Δt * m1_new_k) * src_k + sfc_mass
    rhs_k = ifelse(is_empty, rhs_empty, rhs_mass)
    return op.limit_pos ? _positive_clamp(rhs_k) : rhs_k
end

# Cancellation-free tridiagonal residual
# `rhs_k - (s_k * x_k + l_k * (x_{k-1} - x_k) + u_k * (x_{k+1} - x_k))`
# where `s_k = l_k + d_k + u_k` is the exact analytic row sum. Works for scalar
# `FT` and `SA.SVector{N, FT}` fields.
struct _TridiagonalDiffusionResidualC2C <: Operators.FiniteDifferenceOperator end
Operators.return_space(::_TridiagonalDiffusionResidualC2C, ᶜrhs, ᶜA, ᶜs, ᶜx) =
    Operators.check_centers(ᶜrhs, ᶜA, ᶜs, ᶜx) && Fields.shared_space(ᶜrhs)
Operators.return_eltype(::_TridiagonalDiffusionResidualC2C, ᶜrhs, ᶜA, ᶜs, ᶜx) = eltype(ᶜrhs)
Operators.stencil_interior_width(::_TridiagonalDiffusionResidualC2C, ᶜrhs, ᶜA, ᶜs, ᶜx) =
    ((0, 0), (0, 0), (0, 0), (-1, 1))
Operators.reads_without_branching(::_TridiagonalDiffusionResidualC2C) = true
Operators.reads_neighbors(::_TridiagonalDiffusionResidualC2C, ᶜrhs, ᶜA, ᶜs, ᶜx) =
    (Val(false), Val(false), Val(false), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_TridiagonalDiffusionResidualC2C, space, idx, ᶜrhs, ᶜA, ᶜs, ᶜx,
) = Operators.stencil_interior(op, space, idx, ᶜrhs, ᶜA, ᶜs, ᶜx)
Base.@propagate_inbounds function Operators.stencil_interior(
    ::_TridiagonalDiffusionResidualC2C, space, idx, ᶜrhs, ᶜA, ᶜs, ᶜx,
)
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    row = Operators.column_value(ᶜA, space, idx)
    s_k = Operators.column_value(ᶜs, space, idx)
    rhs_k = Operators.column_value(ᶜrhs, space, idx)
    x_k = Operators.column_value(ᶜx, space, idx)
    x_m = Operators.column_value(ᶜx, space, clamp(idx - 1, c_lo, c_hi))
    x_p = Operators.column_value(ᶜx, space, clamp(idx + 1, c_lo, c_hi))
    return rhs_k - (s_k * x_k + row[-1] * (x_m - x_k) + row[1] * (x_p - x_k))
end

# Conservative environment tridiagonal matrix row `TridiagonalMatrixRow{FT}` on
# cell centers from face flux `ᶠJF0` and face conductance `ᶠG0`.
struct _EDMFEnvMatrixF2C{FT} <: Operators.FiniteDifferenceOperator
    Δt::FT
    apply_diff::Bool
end
Operators.return_space(::_EDMFEnvMatrixF2C, ᶠJF0, ᶠG0, ᶜρa0, ᶜJ) =
    Operators.check_faces(ᶠJF0, ᶠG0) && Operators.check_centers(ᶜρa0, ᶜJ) &&
    Fields.shared_space(ᶜJ)
Operators.return_eltype(::_EDMFEnvMatrixF2C{FT}, ᶠJF0, ᶠG0, ᶜρa0, ᶜJ) where {FT} =
    MatrixFields.TridiagonalMatrixRow{FT}
Operators.stencil_interior_width(::_EDMFEnvMatrixF2C, ᶠJF0, ᶠG0, ᶜρa0, ᶜJ) =
    ((-Operators.half, Operators.half), (-Operators.half, Operators.half), (0, 0), (0, 0))
Operators.reads_without_branching(::_EDMFEnvMatrixF2C) = true
Operators.reads_neighbors(::_EDMFEnvMatrixF2C, ᶠJF0, ᶠG0, ᶜρa0, ᶜJ) =
    (Val(true), Val(true), Val(false), Val(false))
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFEnvMatrixF2C, space, idx, ᶠJF0, ᶠG0, ᶜρa0, ᶜJ,
) = Operators.stencil_interior(op, space, idx, ᶠJF0, ᶠG0, ᶜρa0, ᶜJ)
# Row `(d_k, u_k, l_k)` of the conservative environment tridiagonal matrix.
@inline function _edmf_env_matrix_row(
    J_k::FT,
    ρa0_k::FT,
    F0_bot::FT,
    F0_top::FT,
    G0_bot::FT,
    G0_top::FT,
    Δt::FT,
) where {FT}
    d_k =
        J_k * ρa0_k +
        Δt * (max(zero(FT), F0_top) - min(zero(FT), F0_bot) + G0_top + G0_bot)
    u_k = Δt * min(zero(FT), F0_top) - Δt * G0_top
    l_k = -Δt * max(zero(FT), F0_bot) - Δt * G0_bot
    return (d_k, u_k, l_k)
end

Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFEnvMatrixF2C{FT}, space, idx, ᶠJF0, ᶠG0, ᶜρa0, ᶜJ,
) where {FT}
    z = zero(FT)
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    F0_bot = Operators.column_value(ᶠJF0, space, idx - Operators.half)
    F0_top = Operators.column_value(ᶠJF0, space, idx + Operators.half)
    G0_bot = ifelse(
        op.apply_diff & (idx > c_lo),
        Operators.column_value(ᶠG0, space, idx - Operators.half),
        z,
    )
    G0_top = ifelse(
        op.apply_diff & (idx < c_hi),
        Operators.column_value(ᶠG0, space, idx + Operators.half),
        z,
    )
    d_k, u_k, l_k = _edmf_env_matrix_row(
        Operators.column_value(ᶜJ, space, idx),
        Operators.column_value(ᶜρa0, space, idx),
        F0_bot,
        F0_top,
        G0_bot,
        G0_top,
        op.Δt,
    )
    return MatrixFields.TridiagonalMatrixRow(l_k, d_k, u_k)
end

# Extensive stream face flux `Φ = F * x_adv - G * Δx_diff` on interior faces
# (`0` on boundary faces), specialized on `UpwMode <: _UpwindMode`
# (`_CenteredAdvection` or `_FirstOrderUpwind`). `apply_diff` gates the diffusive
# term `-G * (x_hi - x_lo)` (ignored by the 2-argument advection-only method;
# the zero-argument constructor sets `apply_diff = false`). Works for scalar
# `FT` and `SA.SVector` fields, with 2-argument `(ᶠF, ᶜx)`, 3-argument
# `(ᶠF, ᶠG, ᶜx)` (shared advected/diffused scalar, 1 shared-memory slice), and
# 4-argument `(ᶠF, ᶠG, ᶜx_gm, ᶜx_diff)` (distinct advected/diffused scalars,
# e.g. `η¹` and `mse¹`).
struct _EDMFStreamFluxC2F{UpwMode <: _UpwindMode} <:
       Operators.FiniteDifferenceOperator
    apply_diff::Bool
end
@inline _EDMFStreamFluxC2F{UpwMode}() where {UpwMode <: _UpwindMode} =
    _EDMFStreamFluxC2F{UpwMode}(false)

Operators.return_space(::_EDMFStreamFluxC2F, ᶠF, ᶜx) =
    Operators.check_faces(ᶠF) && Operators.check_centers(ᶜx) && Fields.shared_space(ᶠF)
Operators.return_space(::_EDMFStreamFluxC2F, ᶠF, ᶠG, ᶜx) =
    Operators.check_faces(ᶠF, ᶠG) && Operators.check_centers(ᶜx) && Fields.shared_space(ᶠF)
Operators.return_space(::_EDMFStreamFluxC2F, ᶠF, ᶠG, ᶜx_gm, ᶜx_diff) =
    Operators.check_faces(ᶠF, ᶠG) &&
    Operators.check_centers(ᶜx_gm, ᶜx_diff) &&
    Fields.shared_space(ᶠF)
Operators.return_eltype(::_EDMFStreamFluxC2F, ᶠF, ᶜx) = eltype(ᶜx)
Operators.return_eltype(::_EDMFStreamFluxC2F, ᶠF, ᶠG, ᶜx) = eltype(ᶜx)
Operators.return_eltype(::_EDMFStreamFluxC2F, ᶠF, ᶠG, ᶜx_gm, ᶜx_diff) = eltype(ᶜx_gm)
Operators.stencil_interior_width(::_EDMFStreamFluxC2F, ᶠF, ᶜx) =
    ((0, 0), (-Operators.half, Operators.half))
Operators.stencil_interior_width(::_EDMFStreamFluxC2F, ᶠF, ᶠG, ᶜx) =
    ((0, 0), (0, 0), (-Operators.half, Operators.half))
Operators.stencil_interior_width(::_EDMFStreamFluxC2F, ᶠF, ᶠG, ᶜx_gm, ᶜx_diff) =
    ((0, 0), (0, 0), (-Operators.half, Operators.half), (-Operators.half, Operators.half))
Operators.reads_without_branching(::_EDMFStreamFluxC2F) = true
Operators.reads_neighbors(::_EDMFStreamFluxC2F, ᶠF, ᶜx) = (Val(false), Val(true))
Operators.reads_neighbors(::_EDMFStreamFluxC2F, ᶠF, ᶠG, ᶜx) =
    (Val(false), Val(false), Val(true))
Operators.reads_neighbors(::_EDMFStreamFluxC2F, ᶠF, ᶠG, ᶜx_gm, ᶜx_diff) =
    (Val(false), Val(false), Val(true), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFStreamFluxC2F, space, idx, args...,
) = Operators.stencil_interior(op, space, idx, args...)

# Advective face flux `F * x_adv` between adjacent cell values `(x_lo, x_hi)`
# for `_CenteredAdvection` or `_FirstOrderUpwind`.
@inline _stream_advective_face_flux(::_CenteredAdvection, F_f::FT, x_lo, x_hi) where {FT} =
    (FT(0.5) * F_f) * (x_lo + x_hi)
@inline _stream_advective_face_flux(::_FirstOrderUpwind, F_f::FT, x_lo, x_hi) where {FT} =
    F_f * ifelse(F_f >= zero(FT), x_lo, x_hi)

# Shared interior/boundary face flux `F * x_adv - G * (xd_hi - xd_lo)` for the
# 3- and 4-argument `_EDMFStreamFluxC2F` stencils.
@inline function _stream_advective_diffusive_face_flux(
    upw_mode::_UpwindMode,
    apply_diff::Bool,
    is_boundary::Bool,
    F_f,
    G_f,
    x_lo,
    x_hi,
    xd_lo,
    xd_hi,
)
    f_adv = _stream_advective_face_flux(upw_mode, F_f, x_lo, x_hi)
    f_diff = apply_diff ? -G_f * (xd_hi - xd_lo) : zero(f_adv)
    return ifelse(is_boundary, zero(f_adv), f_adv + f_diff)
end

Base.@propagate_inbounds function Operators.stencil_interior(
    ::_EDMFStreamFluxC2F{UpwMode}, space, idx, ᶠF, ᶜx,
) where {UpwMode}
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    F_f = Operators.column_value(ᶠF, space, idx)
    x_lo = Operators.column_value(ᶜx, space, clamp(idx - Operators.half, c_lo, c_hi))
    x_hi = Operators.column_value(ᶜx, space, clamp(idx + Operators.half, c_lo, c_hi))
    f_adv = _stream_advective_face_flux(UpwMode(), F_f, x_lo, x_hi)
    return ifelse(is_boundary, zero(f_adv), f_adv)
end

Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFStreamFluxC2F{UpwMode}, space, idx, ᶠF, ᶠG, ᶜx,
) where {UpwMode}
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    F_f = Operators.column_value(ᶠF, space, idx)
    G_f = Operators.column_value(ᶠG, space, idx)
    x_lo = Operators.column_value(ᶜx, space, clamp(idx - Operators.half, c_lo, c_hi))
    x_hi = Operators.column_value(ᶜx, space, clamp(idx + Operators.half, c_lo, c_hi))
    return _stream_advective_diffusive_face_flux(
        UpwMode(), op.apply_diff, is_boundary, F_f, G_f, x_lo, x_hi, x_lo, x_hi,
    )
end

Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFStreamFluxC2F{UpwMode}, space, idx, ᶠF, ᶠG, ᶜx_gm, ᶜx_diff,
) where {UpwMode}
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    i_lo = clamp(idx - Operators.half, c_lo, c_hi)
    i_hi = clamp(idx + Operators.half, c_lo, c_hi)
    F_f = Operators.column_value(ᶠF, space, idx)
    G_f = Operators.column_value(ᶠG, space, idx)
    x_lo = Operators.column_value(ᶜx_gm, space, i_lo)
    x_hi = Operators.column_value(ᶜx_gm, space, i_hi)
    xd_lo = Operators.column_value(ᶜx_diff, space, i_lo)
    xd_hi = Operators.column_value(ᶜx_diff, space, i_hi)
    return _stream_advective_diffusive_face_flux(
        UpwMode(), op.apply_diff, is_boundary, F_f, G_f, x_lo, x_hi, xd_lo, xd_hi,
    )
end

# Donor-cell face Courant number `Δt * |JF_f| / max(M_don, floatmin(FT))` on
# interior faces (`0` on boundary faces) for `Operators.FCTCellRatios`.
struct _DonorCourantC2F{FT} <: Operators.FiniteDifferenceOperator
    Δt::FT
end
Operators.return_space(::_DonorCourantC2F, ᶠJF, ᶜmass) =
    Operators.check_faces(ᶠJF) && Operators.check_centers(ᶜmass) && Fields.shared_space(ᶠJF)
Operators.return_eltype(::_DonorCourantC2F{FT}, ᶠJF, ᶜmass) where {FT} = FT
Operators.stencil_interior_width(::_DonorCourantC2F, ᶠJF, ᶜmass) =
    ((0, 0), (-Operators.half, Operators.half))
Operators.reads_without_branching(::_DonorCourantC2F) = true
Operators.reads_neighbors(::_DonorCourantC2F, ᶠJF, ᶜmass) = (Val(false), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_DonorCourantC2F, space, idx, ᶠJF, ᶜmass,
) = Operators.stencil_interior(op, space, idx, ᶠJF, ᶜmass)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_DonorCourantC2F{FT}, space, idx, ᶠJF, ᶜmass,
) where {FT}
    z = zero(FT)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    F_f = Operators.column_value(ᶠJF, space, idx)
    M_lo = Operators.column_value(ᶜmass, space, clamp(idx - Operators.half, c_lo, c_hi))
    M_hi = Operators.column_value(ᶜmass, space, clamp(idx + Operators.half, c_lo, c_hi))
    M_don = max(ifelse(F_f >= z, M_lo, M_hi), floatmin(FT))
    return ifelse(is_boundary | (F_f == z), z, op.Δt * abs(F_f) / M_don)
end

# Zalesak-limited antidiffusive face flux `α_f * A_raw_f` on interior faces
# (`0` on boundary faces) from raw flux `ᶠA_raw` and `Operators.FCTCellRatios`
# ratios `ᶜR`.
struct _FCTLimitedFaceFluxC2F <: Operators.FiniteDifferenceOperator end
Operators.return_space(::_FCTLimitedFaceFluxC2F, ᶠA_raw, ᶜR) =
    Operators.check_faces(ᶠA_raw) && Operators.check_centers(ᶜR) &&
    Fields.shared_space(ᶠA_raw)
Operators.return_eltype(::_FCTLimitedFaceFluxC2F, ᶠA_raw, ᶜR) = eltype(ᶠA_raw)
Operators.stencil_interior_width(::_FCTLimitedFaceFluxC2F, ᶠA_raw, ᶜR) =
    ((0, 0), (-Operators.half, Operators.half))
Operators.reads_without_branching(::_FCTLimitedFaceFluxC2F) = true
Operators.reads_neighbors(::_FCTLimitedFaceFluxC2F, ᶠA_raw, ᶜR) = (Val(false), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_FCTLimitedFaceFluxC2F, space, idx, ᶠA_raw, ᶜR,
) = Operators.stencil_interior(op, space, idx, ᶠA_raw, ᶜR)
Base.@propagate_inbounds function Operators.stencil_interior(
    ::_FCTLimitedFaceFluxC2F, space, idx, ᶠA_raw, ᶜR,
)
    FT = eltype(ᶠA_raw)
    z = zero(FT)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    A_f = Operators.column_value(ᶠA_raw, space, idx)
    R_lo = Operators.column_value(ᶜR, space, clamp(idx - Operators.half, c_lo, c_hi))
    R_hi = Operators.column_value(ᶜR, space, clamp(idx + Operators.half, c_lo, c_hi))
    α_f = ifelse(A_f >= z, min(R_lo.minus, R_hi.plus), min(R_lo.plus, R_hi.minus))
    return ifelse(is_boundary | (A_f == z), z, α_f * A_f)
end

# Raw shifted third-order upwind anti-diffusive flux for energy under
# `AdvanceGM`: `F⁰ Δ_{3rd,F⁰}(η⁰) - F̃ Δ_{3rd,F̃}(ψ)` (written
# `F̃ Δ(η⁰ - ψ) - F¹ Δ(η⁰)` when `F⁰` and `F̃` share a sign).
struct _EDMFShiftedRawAntidiffusiveFluxC2F <: Operators.FiniteDifferenceOperator end
Operators.return_space(::_EDMFShiftedRawAntidiffusiveFluxC2F, ᶠJF0, ᶠJF1, ᶜx0, ᶜpsi, ᶜJ) =
    Operators.check_faces(ᶠJF0, ᶠJF1) &&
    Operators.check_centers(ᶜx0, ᶜpsi, ᶜJ) &&
    Fields.shared_space(ᶠJF0)
Operators.return_eltype(::_EDMFShiftedRawAntidiffusiveFluxC2F, ᶠJF0, ᶠJF1, ᶜx0, ᶜpsi, ᶜJ) =
    eltype(ᶜx0)
Operators.stencil_interior_width(
    ::_EDMFShiftedRawAntidiffusiveFluxC2F,
    ᶠJF0,
    ᶠJF1,
    ᶜx0,
    ᶜpsi,
    ᶜJ,
) = (
    (0, 0),
    (0, 0),
    (-Operators.half - 1, Operators.half + 1),
    (-Operators.half - 1, Operators.half + 1),
    (-Operators.half - 1, Operators.half + 1),
)
Operators.reads_without_branching(::_EDMFShiftedRawAntidiffusiveFluxC2F) = true
Operators.reads_neighbors(
    ::_EDMFShiftedRawAntidiffusiveFluxC2F,
    ᶠJF0,
    ᶠJF1,
    ᶜx0,
    ᶜpsi,
    ᶜJ,
) =
    (Val(false), Val(false), Val(true), Val(true), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFShiftedRawAntidiffusiveFluxC2F, space, idx, ᶠJF0, ᶠJF1, ᶜx0, ᶜpsi, ᶜJ,
) = Operators.stencil_interior(op, space, idx, ᶠJF0, ᶠJF1, ᶜx0, ᶜpsi, ᶜJ)
Base.@propagate_inbounds function Operators.stencil_interior(
    ::_EDMFShiftedRawAntidiffusiveFluxC2F, space, idx, ᶠJF0, ᶠJF1, ᶜx0, ᶜpsi, ᶜJ,
)
    FT = eltype(ᶜx0)
    z = zero(FT)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    F_f = Operators.column_value(ᶠJF0, space, idx)
    F1_f = Operators.column_value(ᶠJF1, space, idx)
    F_gm_f = F1_f + F_f

    up_f = F_f >= z
    i_c_f = clamp(ifelse(up_f, idx - Operators.half, idx + Operators.half), c_lo, c_hi)
    i_d_f = clamp(ifelse(up_f, idx + Operators.half, idx - Operators.half), c_lo, c_hi)
    i_u_f_raw = ifelse(up_f, idx - Operators.half - 1, idx + Operators.half + 1)
    has_far_f = (c_lo <= i_u_f_raw) & (i_u_f_raw <= c_hi)
    i_u_f = ifelse(has_far_f, i_u_f_raw, i_c_f)

    h_c_f = Operators.column_value(ᶜJ, space, i_c_f)
    h_d_f = Operators.column_value(ᶜJ, space, i_d_f)
    h_uc_f = Operators.column_value(ᶜJ, space, i_u_f) + h_c_f
    x_c = Operators.column_value(ᶜx0, space, i_c_f)
    x_d = Operators.column_value(ᶜx0, space, i_d_f)
    x_u = Operators.column_value(ᶜx0, space, i_u_f)
    η_inc =
        _third_order_upwind_face_increment(x_c, x_d, x_u, h_c_f, h_d_f, h_uc_f, has_far_f)

    up_g = F_gm_f >= z
    i_c_g = clamp(ifelse(up_g, idx - Operators.half, idx + Operators.half), c_lo, c_hi)
    i_d_g = clamp(ifelse(up_g, idx + Operators.half, idx - Operators.half), c_lo, c_hi)
    i_u_g_raw = ifelse(up_g, idx - Operators.half - 1, idx + Operators.half + 1)
    has_far_g = (c_lo <= i_u_g_raw) & (i_u_g_raw <= c_hi)
    i_u_g = ifelse(has_far_g, i_u_g_raw, i_c_g)

    h_c_g = Operators.column_value(ᶜJ, space, i_c_g)
    h_d_g = Operators.column_value(ᶜJ, space, i_d_g)
    h_uc_g = Operators.column_value(ᶜJ, space, i_u_g) + h_c_g
    p_c = Operators.column_value(ᶜpsi, space, i_c_g)
    p_d = Operators.column_value(ᶜpsi, space, i_d_g)
    p_u = Operators.column_value(ᶜpsi, space, i_u_g)
    ψ_inc =
        _third_order_upwind_face_increment(p_c, p_d, p_u, h_c_g, h_d_g, h_uc_g, has_far_g)

    # When `F_f` and `F_gm_f` share a sign, their stencils coincide so `x - p`
    # cancels the large geopotential background before taking the 3rd-order increment.
    s_inc = _third_order_upwind_face_increment(
        x_c - p_c, x_d - p_d, x_u - p_u, h_c_g, h_d_g, h_uc_g, has_far_g,
    )
    use_same = (F_gm_f != z) & (F_f != z) & (up_f == up_g)
    val_same = F_gm_f * s_inc - F1_f * η_inc
    val_diff = ifelse(F_f == z, z, F_f * η_inc) - ifelse(F_gm_f == z, z, F_gm_f * ψ_inc)
    return ifelse(is_boundary, z, ifelse(use_same, val_same, val_diff))
end

# Zalesak FCT cell ratios for energy under `AdvanceGM`, blending stencil bounds
# smoothly from `η⁰` at `F̃ = 0` to `s⁰ = η⁰ - ψ` at `F¹ = 0`.
struct _EDMFShiftedFCTRatios{FT} <: Operators.FiniteDifferenceOperator
    Δt::FT
end
Operators.return_space(
    ::_EDMFShiftedFCTRatios, ᶜx0, ᶜpsi, ᶜs0_in, ᶜη0_in, ᶜmass0, ᶠA_raw, ᶠc_face, ᶠJF0, ᶠJF1,
) =
    Operators.check_centers(ᶜx0, ᶜpsi, ᶜs0_in, ᶜη0_in, ᶜmass0) &&
    Operators.check_faces(ᶠA_raw, ᶠc_face, ᶠJF0, ᶠJF1) &&
    Fields.shared_space(ᶜx0)
Operators.return_eltype(
    ::_EDMFShiftedFCTRatios{FT}, ᶜx0, ᶜpsi, ᶜs0_in, ᶜη0_in, ᶜmass0, ᶠA_raw, ᶠc_face, ᶠJF0,
    ᶠJF1,
) where {FT} = @NamedTuple{plus::FT, minus::FT}
Operators.stencil_interior_width(
    ::_EDMFShiftedFCTRatios, ᶜx0, ᶜpsi, ᶜs0_in, ᶜη0_in, ᶜmass0, ᶠA_raw, ᶠc_face, ᶠJF0, ᶠJF1,
) = (
    (-1, 1), (-1, 1), (-1, 1), (-1, 1), (0, 0),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
)
Operators.reads_without_branching(::_EDMFShiftedFCTRatios) = true
Operators.reads_neighbors(
    ::_EDMFShiftedFCTRatios, ᶜx0, ᶜpsi, ᶜs0_in, ᶜη0_in, ᶜmass0, ᶠA_raw, ᶠc_face, ᶠJF0, ᶠJF1,
) = (
    Val(true), Val(true), Val(true), Val(true), Val(false),
    Val(true), Val(true), Val(true), Val(true),
)
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFShiftedFCTRatios, space, idx, args...,
) = Operators.stencil_interior(op, space, idx, args...)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFShiftedFCTRatios{FT},
    space,
    idx,
    ᶜx0,
    ᶜpsi,
    ᶜs0_in,
    ᶜη0_in,
    ᶜmass0,
    ᶠA_raw,
    ᶠc_face,
    ᶠJF0,
    ᶠJF1,
) where {FT}
    z = zero(FT)
    o = one(FT)
    ε = floatmin(FT)
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    km = clamp(idx - 1, c_lo, c_hi)
    kp = clamp(idx + 1, c_lo, c_hi)

    F0_bot =
        ifelse(idx > c_lo, Operators.column_value(ᶠJF0, space, idx - Operators.half), z)
    F0_top =
        ifelse(idx < c_hi, Operators.column_value(ᶠJF0, space, idx + Operators.half), z)
    F1_bot =
        ifelse(idx > c_lo, Operators.column_value(ᶠJF1, space, idx - Operators.half), z)
    F1_top =
        ifelse(idx < c_hi, Operators.column_value(ᶠJF1, space, idx + Operators.half), z)
    F1_mag = abs(F1_bot) + abs(F1_top)
    Fgm_mag = abs(F1_bot + F0_bot) + abs(F1_top + F0_top)
    w_psi = ifelse(Fgm_mag > z, Fgm_mag / max(Fgm_mag + F1_mag, ε), z)

    xL_km =
        Operators.column_value(ᶜx0, space, km) -
        w_psi * Operators.column_value(ᶜpsi, space, km)
    xL_k =
        Operators.column_value(ᶜx0, space, idx) -
        w_psi * Operators.column_value(ᶜpsi, space, idx)
    xL_kp =
        Operators.column_value(ᶜx0, space, kp) -
        w_psi * Operators.column_value(ᶜpsi, space, kp)
    x_max = max(xL_km, xL_k, xL_kp)
    x_min = min(xL_km, xL_k, xL_kp)

    c_bot = Operators.column_value(ᶠc_face, space, idx - Operators.half)
    c_top = Operators.column_value(ᶠc_face, space, idx + Operators.half)
    omw = o - w_psi
    x0_km =
        omw * Operators.column_value(ᶜη0_in, space, km) +
        w_psi * Operators.column_value(ᶜs0_in, space, km)
    x0_k =
        omw * Operators.column_value(ᶜη0_in, space, idx) +
        w_psi * Operators.column_value(ᶜs0_in, space, idx)
    x0_kp =
        omw * Operators.column_value(ᶜη0_in, space, kp) +
        w_psi * Operators.column_value(ᶜs0_in, space, kp)
    is_sub1 = max(c_bot, c_top) <= o
    x_max = ifelse(is_sub1, max(x_max, x0_km, x0_k, x0_kp), x_max)
    x_min = ifelse(is_sub1, min(x_min, x0_km, x0_k, x0_kp), x_min)

    M_k = Operators.column_value(ᶜmass0, space, idx)
    Q_plus = M_k * max(z, x_max - xL_k)
    Q_minus = M_k * max(z, xL_k - x_min)
    A_bot =
        ifelse(idx > c_lo, Operators.column_value(ᶠA_raw, space, idx - Operators.half), z)
    A_top =
        ifelse(idx < c_hi, Operators.column_value(ᶠA_raw, space, idx + Operators.half), z)
    P_plus = op.Δt * (max(z, A_bot) - min(z, A_top))
    P_minus = op.Δt * (max(z, A_top) - min(z, A_bot))
    return (; plus = zalesak_ratio(P_plus, Q_plus), minus = zalesak_ratio(P_minus, Q_minus))
end

# Per-cell enthalpy cross-term cache `(hd0, hld0, hid0, qr0, qs0, hd1, hld1, hid1)`
# for `_EDMFEnthalpyCrossFluxC2F`, evaluated once per cell in registers.
struct _EDMFEnthalpyCellOp{HasQP, TPS}
    tps::TPS
    has_env_diff::Bool
    has_updraft_diff::Bool
end

@inline function (op::_EDMFEnthalpyCellOp{HasQP})(
    T0::FT,
    T1::FT,
    Φ::FT,
    qr1::FT,
    ρqr::FT,
    qs1::FT,
    ρqs::FT,
    ρa1_in::FT,
    ρa0_in::FT,
) where {HasQP, FT}
    z = zero(FT)
    hd0 = z
    hld0 = z
    hid0 = z
    qr0 = z
    qs0 = z
    if op.has_env_diff
        hd0_raw = TD.enthalpy_dry(op.tps, T0)
        hd0 = hd0_raw + Φ
        if HasQP
            _, qr0 = _entry_updraft_env(qr1, ρqr, ρa1_in, ρa0_in)
            _, qs0 = _entry_updraft_env(qs1, ρqs, ρa1_in, ρa0_in)
            hld0 = TD.enthalpy_liquid(op.tps, T0) - hd0_raw
            hid0 = TD.enthalpy_ice(op.tps, T0) - hd0_raw
        end
    end
    hd1 = z
    hld1 = z
    hid1 = z
    if op.has_updraft_diff
        hd1_raw = TD.enthalpy_dry(op.tps, T1)
        hd1 = hd1_raw + Φ
        if HasQP
            hld1 = TD.enthalpy_liquid(op.tps, T1) - hd1_raw
            hid1 = TD.enthalpy_ice(op.tps, T1) - hd1_raw
        end
    end
    return (; hd0, hld0, hid0, qr0, qs0, hd1, hld1, hid1)
end

# Level-parallel energy cross-term face fluxes `SA.SVector(jf_p1, jf_extra, qp_corr0)`
# on interior faces (`0` on boundary faces).
struct _EDMFEnthalpyCrossFluxC2F{HasQ, HasQP} <: Operators.FiniteDifferenceOperator
    has_env_diff::Bool
    has_updraft_diff::Bool
end
Operators.return_space(
    ::_EDMFEnthalpyCrossFluxC2F, ᶠG0, ᶠG1, ᶜeh, ᶜK0, ᶜqte0, ᶜqt1, ᶜqr1, ᶜqs1,
) =
    Operators.check_faces(ᶠG0, ᶠG1) &&
    Operators.check_centers(ᶜeh, ᶜK0, ᶜqte0, ᶜqt1, ᶜqr1, ᶜqs1) &&
    Fields.shared_space(ᶠG0)
Operators.return_eltype(
    ::_EDMFEnthalpyCrossFluxC2F, ᶠG0, ᶠG1, ᶜeh, ᶜK0, ᶜqte0, ᶜqt1, ᶜqr1, ᶜqs1,
) = SA.SVector{3, eltype(ᶠG0)}
Operators.stencil_interior_width(
    ::_EDMFEnthalpyCrossFluxC2F, ᶠG0, ᶠG1, ᶜeh, ᶜK0, ᶜqte0, ᶜqt1, ᶜqr1, ᶜqs1,
) = (
    (0, 0),
    (0, 0),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
)
Operators.reads_without_branching(::_EDMFEnthalpyCrossFluxC2F) = true
Operators.reads_neighbors(
    ::_EDMFEnthalpyCrossFluxC2F, ᶠG0, ᶠG1, ᶜeh, ᶜK0, ᶜqte0, ᶜqt1, ᶜqr1, ᶜqs1,
) = (
    Val(false), Val(false),
    Val(true), Val(true), Val(true), Val(true), Val(true), Val(true),
)
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFEnthalpyCrossFluxC2F, space, idx, args...,
) = Operators.stencil_interior(op, space, idx, args...)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFEnthalpyCrossFluxC2F{HasQ, HasQP},
    space,
    idx,
    ᶠG0,
    ᶠG1,
    ᶜeh,
    ᶜK0,
    ᶜqte0,
    ᶜqt1,
    ᶜqr1,
    ᶜqs1,
) where {HasQ, HasQP}
    FT = eltype(ᶠG0)
    z = zero(FT)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    i_lo = clamp(idx - Operators.half, c_lo, c_hi)
    i_hi = clamp(idx + Operators.half, c_lo, c_hi)
    eh_lo = Operators.column_value(ᶜeh, space, i_lo)
    eh_hi = Operators.column_value(ᶜeh, space, i_hi)

    hd0_f = (eh_lo.hd0 + eh_hi.hd0) / 2
    dq0_f = if HasQ
        Operators.column_value(ᶜqte0, space, i_hi) -
        Operators.column_value(ᶜqte0, space, i_lo)
    else
        z
    end
    dK0_f =
        Operators.column_value(ᶜK0, space, i_hi) -
        Operators.column_value(ᶜK0, space, i_lo)
    qp_corr0_raw = if HasQP
        ((eh_lo.hld0 + eh_hi.hld0) / 2) * (eh_hi.qr0 - eh_lo.qr0) +
        ((eh_lo.hid0 + eh_hi.hid0) / 2) * (eh_hi.qs0 - eh_lo.qs0)
    else
        z
    end
    corr0 = -dK0_f + hd0_f * dq0_f - qp_corr0_raw
    G0_f = Operators.column_value(ᶠG0, space, idx)
    jf_c0_f = ifelse(op.has_env_diff, -G0_f * corr0, z)
    qp_corr0_f = ifelse(op.has_env_diff, qp_corr0_raw, z)

    G1_f = Operators.column_value(ᶠG1, space, idx)
    hd1_f = (eh_lo.hd1 + eh_hi.hd1) / 2
    dq1_f = if HasQ
        Operators.column_value(ᶜqt1, space, i_hi) -
        Operators.column_value(ᶜqt1, space, i_lo)
    else
        z
    end
    jf_p1_raw = if HasQP
        dqr1 =
            Operators.column_value(ᶜqr1, space, i_hi) -
            Operators.column_value(ᶜqr1, space, i_lo)
        dqs1 =
            Operators.column_value(ᶜqs1, space, i_hi) -
            Operators.column_value(ᶜqs1, space, i_lo)
        qp_corr1_f =
            ((eh_lo.hld1 + eh_hi.hld1) / 2) * dqr1 +
            ((eh_lo.hid1 + eh_hi.hid1) / 2) * dqs1
        G1_f * qp_corr1_f
    else
        z
    end
    jf_p1_f = ifelse(op.has_updraft_diff, jf_p1_raw, z)
    jf_c1_dq_f = ifelse(op.has_updraft_diff, -G1_f * hd1_f * dq1_f, z)
    return ifelse(
        is_boundary,
        SA.SVector(z, z, z),
        SA.SVector(jf_p1_f, jf_c0_f + jf_p1_f + jf_c1_dq_f, qp_corr0_f),
    )
end

# ----------------------------------------------------------------------------
# Reusable level-parallel column-solve building blocks
# ----------------------------------------------------------------------------

# Solve `ᶜA_u * ᶜx = ᶜrhs` with `single_field_solve!` (PCR across level threads
# on GPUs, Thomas on one thread) and 1 step of cancellation-free
# iterative refinement using a single lexical `single_field_solve!` call.
# When `ᶜx_ref` is provided (`!(ᶜx_ref === nothing)`), solves for the increment
# `ᶜδx = ᶜx - ᶜx_ref` to eliminate Float32 cancellation around large uniform
# backgrounds (e.g., `mse ≈ 3.1e5 J/kg`).
@inline function _solve_edmf_updraft_column(ᶜA_u, ᶜs_u, ᶜrhs, ᶜx_ref = nothing)
    res_op = _TridiagonalDiffusionResidualC2C()
    T_rhs = eltype(ᶜrhs)
    ᶜrhs_eff = ᶜx_ref === nothing ? ᶜrhs : @.(res_op(ᶜrhs, ᶜA_u, ᶜs_u, ᶜx_ref))
    ᶜδx = Operators.register_similar(ᶜrhs_eff, T_rhs)
    ᶜstep = Operators.register_similar(ᶜrhs_eff, T_rhs)
    @. ᶜδx = zero(ᶜrhs_eff)
    for _ in 1:2
        ᶜres = @. res_op(ᶜrhs_eff, ᶜA_u, ᶜs_u, ᶜδx)
        MatrixFields.single_field_solve!(ᶜstep, ᶜA_u, ᶜres)
        @. ᶜδx += ᶜstep
    end
    return ᶜx_ref === nothing ? ᶜδx : @.(ᶜx_ref + ᶜδx)
end

# High-order environment anti-diffusive flux correction written into global
# face `Field` `ᶠA_out` for `gm_order::_EnvOrder` (`_EnvFirstOrder`
# zero correction, `_EnvThirdOrderFCT` stretched-grid third-order upwind with
# Zalesak FCT, `_EnvThirdOrder` unlimited stretched-grid third-order upwind),
# reusing ClimaCore's `Operators.Upwind3rdOrderFaceIncrementC2F` and
# `Operators.FCTCellRatios`.
#
# For the shifted-energy overload (`::Val{false}, ::Val{true}`, used for energy
# under `AdvanceGM = true`), `ᶜx0` holds `η⁰`, `ᶜpsi` holds `Φ + p / ρ_adv`,
# `ᶠJF1` holds `F¹` (so `F̃ = F¹ + F⁰`), `ᶜx0_in` holds `s⁰_in = η⁰_in - ψ_in`,
# and `ᶜx0_unshifted_in` holds `η⁰_in`. The raw anti-diffusive flux is
# `F⁰ Δ_{3rd,F⁰}(η⁰) - F̃ Δ_{3rd,F̃}(ψ)` (evaluated as
# `F̃ Δ(η⁰ - ψ) - F¹ Δ(η⁰)` when `F⁰` and `F̃` share a sign), which vanishes
# identically for uniform `η⁰` at `F̃ = 0` and for uniform `s⁰ = η⁰ - ψ` at
# `F¹ = 0`. Zalesak bounds blend smoothly from `η⁰` at `F̃ = 0` to `s⁰` at
# `F¹ = 0` with per-cell weight `w_psi` held constant across each 3-cell
# stencil. Because `ᶠA_out` depends only on the environment field, a draft-only
# scalar (`ᶜx0 ≡ 0`) gives `ᶠA_out ≡ 0`.
@inline function _compute_edmf_environment_fct_flux!(
    ᶠA_out,
    gm_order::_EnvOrder,
    ::Val{LimitPos},
    ::Val{false},
    ᶜx0,
    ᶜx0_in,
    ᶠJF0,
    ᶜρa0_new,
    ᶜJ,
    Δt::FT,
) where {LimitPos, FT}
    z = zero(FT)
    if gm_order isa _EnvFirstOrder
        @. ᶠA_out = z
        return nothing
    end
    upw3 = Operators.Upwind3rdOrderFaceIncrementC2F()
    ᶠA_raw = @. ifelse(ᶠJF0 == z, z, ᶠJF0 * upw3(ᶠJF0, ᶜx0, ᶜJ))
    if gm_order isa _EnvThirdOrder
        ᶠA_out .= ᶠA_raw
        return nothing
    end
    ᶜmass0 = @. ᶜJ * max(z, ᶜρa0_new)
    cour_op = _DonorCourantC2F(Δt)
    ᶠc_face = @. cour_op(ᶠJF0, ᶜmass0)
    fct_ratios = Operators.FCTCellRatios{LimitPos}()
    ᶜR = @. fct_ratios(ᶜx0, ᶜx0_in, ᶜmass0, Δt * ᶠA_raw, ᶠc_face)
    lim_op = _FCTLimitedFaceFluxC2F()
    @. ᶠA_out = lim_op(ᶠA_raw, ᶜR)
    return nothing
end

@inline function _compute_edmf_environment_fct_flux!(
    ᶠA_out,
    gm_order::_EnvOrder,
    ::Val{false},
    ::Val{true},
    ᶜx0,
    ᶜx0_in,
    ᶠJF0,
    ᶜρa0_new,
    ᶜJ,
    Δt::FT,
    ᶜpsi,
    ᶠJF1,
    ᶜx0_unshifted_in,
) where {FT}
    z = zero(FT)
    if gm_order isa _EnvFirstOrder
        @. ᶠA_out = z
        return nothing
    end
    shifted_a = _EDMFShiftedRawAntidiffusiveFluxC2F()
    ᶠA_raw = @. shifted_a(ᶠJF0, ᶠJF1, ᶜx0, ᶜpsi, ᶜJ)
    if gm_order isa _EnvThirdOrder
        ᶠA_out .= ᶠA_raw
        return nothing
    end
    ᶜmass0 = @. ᶜJ * max(z, ᶜρa0_new)
    cour_op = _DonorCourantC2F(Δt)
    ᶠc_face = @. cour_op(ᶠJF0, ᶜmass0)
    sh_ratios = _EDMFShiftedFCTRatios(Δt)
    ᶜR = @. sh_ratios(
        ᶜx0,
        ᶜpsi,
        ᶜx0_in,
        ᶜx0_unshifted_in,
        ᶜmass0,
        ᶠA_raw,
        ᶠc_face,
        ᶠJF0,
        ᶠJF1,
    )
    lim_op = _FCTLimitedFaceFluxC2F()
    @. ᶠA_out = lim_op(ᶠA_raw, ᶜR)
    return nothing
end

# Solve the conservative grid-mean scalar equation for diagnostic environment
# `ᶜx0`:
#   `J_k (ρa¹_new x1_gm + ρa⁰_new x0 + s_k) + Δt Δᶠ(Φ¹ + Φ⁰ + jf_extra) =`
#   `J_k ρχ_in + δ_{k,1} Δt jf_sfc`
# where `s_k = ᶜstorage_offset` separates transported `x0` from
# `(ρχ - ρa¹ x1_gm) / ρa⁰`. Uses `single_field_solve!` (PCR across level
# threads on GPUs, Thomas on one thread, with optional shift around
# `ᶜx0_ref`) and 1 step of flux-form iterative refinement via a single lexical
# `single_field_solve!`, returning `(ᶜx0, ᶜρχ_low)` where `ᶜρχ_low` is the
# flux-form low-order update. Precondition: when `ᶠjf_extra !== nothing`, its
# bottom and top boundary faces must be zero (`ᶠset_bot` sets the bottom
# boundary flux to `jf_sfc` and the top to `0`). Works for both scalar `FT` and
# `SA.SVector{N, FT}` fields.
@inline function _solve_edmf_environment_and_grid_mean(
    ::UpwMode,
    ᶜA_e0,
    ᶜρχ_in,
    ᶜx1_gm,
    ᶜx1_diff,
    ᶠJF1_gm,
    ᶠJF0_gm,
    ᶠG1,
    ᶠG0_eff,
    ᶠjf_extra,
    ᶜρa1,
    ᶜρa0_new,
    ᶜJ,
    Δt::FT,
    apply_diff::Bool,
    jf_sfc,
    ᶜstorage_offset = nothing,
    ᶜx0_ref = nothing,
) where {UpwMode <: _UpwindMode, FT}
    ᶜdiff = Operators.FaceDifferenceF2C()
    up_flux = _EDMFStreamFluxC2F{UpwMode}(apply_diff)
    ᶠΦ1 =
        ᶜx1_diff === nothing ? @.(lazy(up_flux(ᶠJF1_gm, ᶠG1, ᶜx1_gm))) :
        @.(lazy(up_flux(ᶠJF1_gm, ᶠG1, ᶜx1_gm, ᶜx1_diff)))
    ᶠΦ_known = if ᶠjf_extra === nothing
        ᶠΦ1
    else
        @. lazy(ᶠΦ1 + ᶠjf_extra)
    end
    add1 = _AddLevel1(Δt * jf_sfc)
    ᶜrhs0 = if ᶜstorage_offset === nothing
        @. add1(ᶜJ * (ᶜρχ_in - ᶜρa1 * ᶜx1_gm) - Δt * ᶜdiff(ᶠΦ_known))
    else
        @. add1(
            ᶜJ * (ᶜρχ_in - ᶜρa1 * ᶜx1_gm - ᶜstorage_offset) -
            Δt * ᶜdiff(ᶠΦ_known),
        )
    end

    env_flux_hom = _EDMFStreamFluxC2F{_FirstOrderUpwind}(apply_diff)
    T_rhs = eltype(ᶜrhs0)
    ᶜδx = Operators.register_similar(ᶜrhs0, T_rhs)
    ᶜstep = Operators.register_similar(ᶜrhs0, T_rhs)
    ᶠΦ0_ref =
        ᶜx0_ref === nothing ? nothing :
        @.(lazy(env_flux_hom(ᶠJF0_gm, ᶠG0_eff, ᶜx0_ref)))
    ᶜrhs_eff =
        ᶜx0_ref === nothing ? ᶜrhs0 :
        @.(ᶜrhs0 - (ᶜJ * ᶜρa0_new) * ᶜx0_ref - Δt * ᶜdiff(ᶠΦ0_ref))
    @. ᶜδx = zero(ᶜrhs0)
    for _ in 1:2
        ᶠΦ0_δ = @. lazy(env_flux_hom(ᶠJF0_gm, ᶠG0_eff, ᶜδx))
        ᶜres = @. ᶜrhs_eff - (ᶜJ * ᶜρa0_new) * ᶜδx - Δt * ᶜdiff(ᶠΦ0_δ)
        MatrixFields.single_field_solve!(ᶜstep, ᶜA_e0, ᶜres)
        @. ᶜδx += ᶜstep
    end
    ᶜx0 = ᶜx0_ref === nothing ? ᶜδx : @.(ᶜx0_ref + ᶜδx)
    ᶠΦ0_δ = @. lazy(env_flux_hom(ᶠJF0_gm, ᶠG0_eff, ᶜδx))
    ᶠset_bot = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(jf_sfc),
        top = Operators.SetValue(zero(jf_sfc)),
    )
    ᶠΦ_tot =
        ᶠΦ0_ref === nothing ? @.(lazy(ᶠset_bot(ᶠΦ_known + ᶠΦ0_δ))) :
        @.(lazy(ᶠset_bot(ᶠΦ_known + ᶠΦ0_ref + ᶠΦ0_δ)))
    ᶜρχ_low = @. ᶜρχ_in - (Δt / ᶜJ) * ᶜdiff(ᶠΦ_tot)
    return (ᶜx0, ᶜρχ_low)
end

# Commit the Zalesak FCT correction `ᶠA0` onto global `Field` `ᶜρχ` and, under
# `Val(true)`, repair negative cells by borrowing downward from
# the nearest positive donor cells below (`donor < receiver`), conserving the
# column integral while keeping levels above the highest deficit untouched and
# bounding `ρa¹ χ¹ <= max(0, ρχ)`. When `ᶜqt_borrow` is provided (for the water
# species `q_lcl`, `q_icl`, `q_rai`, `q_sno`), the exact realized borrow delta
# `ᶜρχ_new - ᶜρχ` is accumulated into `ᶜqt_borrow` so `_commit_total_water_and_update_density!`
# shifts `ᶜρqt` and `ᶜρ` consistently without perturbing `q_vap` or dry-air
# density. Under `Val(false)`, only the FCT flux is committed. Scan outputs write
# into global `Field` buffers `ᶜtake` and `ᶜfill` (disjoint from `ᶜρχ`) for CPU
# (0 B) and GPU `column_accumulate!` compatibility. Returns whether any borrow
# delta has been accumulated into `ᶜqt_borrow`.
@inline function _commit_fct_and_repair_nonnegativity!(
    ::Val{false},
    ᶜρχ,
    ᶜχ1,
    ᶠA0,
    ᶜρa1,
    ᶜJ,
    ᶜlvl1,
    ᶜtake,
    ᶜfill,
    Δt::FT,
    ᶜqt_borrow = nothing,
    has_borrow::Bool = false,
) where {FT}
    ᶜdiff = Operators.FaceDifferenceF2C()
    @. ᶜρχ -= (Δt / ᶜJ) * ᶜdiff(ᶠA0)
    return has_borrow
end

@inline function _commit_fct_and_repair_nonnegativity!(
    ::Val{true},
    ᶜρχ,
    ᶜχ1,
    ᶠA0,
    ᶜρa1,
    ᶜJ,
    ᶜlvl1,
    ᶜtake,
    ᶜfill,
    Δt::FT,
    ᶜqt_borrow = nothing,
    has_borrow::Bool = false,
) where {FT}
    z = zero(FT)
    ᶜdiff = Operators.FaceDifferenceF2C()
    @. ᶜρχ -= (Δt / ᶜJ) * ᶜdiff(ᶠA0)

    s_min = Operators.register_similar(ᶜlvl1, FT)
    Operators.column_reduce!(min, s_min, @. lazy(ᶜρχ))
    min_ρχ = @inbounds Fields.field_values(s_min)[]
    if min_ρχ < z
        comp2 = _GetComponent{2}()
        Operators.column_accumulate!(
            _borrow_downward_scan_step,
            ᶜtake,
            @. lazy(ᶜJ * ᶜρχ);
            init = SA.SVector(z, z),
            transform = comp2,
            reverse = true,
        )
        Operators.column_accumulate!(
            _borrow_upward_mass_scan_step,
            ᶜfill,
            @. lazy(_borrow_mass_take(ᶜρχ, ᶜJ, ᶜtake));
            init = SA.SVector(z, z),
            transform = comp2,
            reverse = false,
        )
        ρa_min = negligible_updraft_ρa(FT)
        if !(ᶜqt_borrow === nothing)
            if has_borrow
                @. ᶜqt_borrow +=
                    _apply_downward_borrow_scalar(ᶜρχ, ᶜJ, ᶜtake, ᶜfill) - ᶜρχ
            else
                @. ᶜqt_borrow =
                    _apply_downward_borrow_scalar(ᶜρχ, ᶜJ, ᶜtake, ᶜfill) - ᶜρχ
            end
            has_borrow = true
        end
        @. ᶜρχ = _apply_downward_borrow_scalar(ᶜρχ, ᶜJ, ᶜtake, ᶜfill)
        @. ᶜχ1 = ifelse(
            (ᶜtake > z) | (ᶜfill > z) | (ᶜρχ < z),
            ifelse(
                ᶜρa1 > ρa_min,
                min(max(z, ᶜχ1), max(z, ᶜρχ) / max(ᶜρa1, ρa_min)),
                max(z, ᶜχ1),
            ),
            ᶜχ1,
        )
    end
    return has_borrow
end

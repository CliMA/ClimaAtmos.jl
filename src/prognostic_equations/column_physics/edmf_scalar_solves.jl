@inline _sgsflux_upw_mode(::Val{:first_order}) = Int8(0)
@inline _sgsflux_upw_mode(::Val{:none}) = Int8(1)
@inline _sgsflux_upw_mode(::Val{:third_order}) = Int8(2)
@inline _sgsflux_upw_mode(mode) = error(
    "Unsupported `edmfx_sgsflux_upwinding` mode `$mode`; expected `:none`, " *
    "`:first_order`, or `:third_order`.",
)

@inline _updraft_upw_mode(::Val{:none}) = Int8(0)
@inline _updraft_upw_mode(::Val{:first_order}) = Int8(1)
@inline _updraft_upw_mode(mode) = error(
    "Unsupported updraft upwinding mode `$mode`; expected `:none` or `:first_order`.",
)

@inline _upw_val(::Val{M}) where {M} = M
@inline _upw_val(x::Int8) = x

"""
    EDMFUpdraftPicardSweep{HasQ, HasNonEquil, FtildeMode, HasTailEntr,
        UpdUpwMode, ...}

Column sweep that advances the updraft vertical velocity `u₃¹` and area
`ρa¹` of `PrognosticEDMFX`, with `n_picard` predictor rounds in which the
updraft scalars and density respond to the new velocity and area, and that
leaves the relative SGS mass fluxes for `EDMFTwoStreamScalarSweep` in the
scratch fields.

The type parameters select the specialization of the kernel: `HasQ` (the state
has `ρq_tot`), `HasNonEquil` (the updraft has cloud and precipitation
species), `FtildeMode` (`:gm_flux` when the grid-mean mass flux `ᶠF̃` of the
vertical transport defines the relative flux, `:none` when the grid-mean
velocity of the cache does), `HasTailEntr` (entrainment from the tail of the
environment distribution), and the upwinding of the updraft scalars
(`UpdUpwMode`), as the `Int8` code of `_updraft_upw_mode`.

# Fields

  - `turbconv_params`, `thermo_params`: parameter sets
  - `cmp`: 1-moment cloud formation parameters, or `nothing` without
    `NonEquilibriumMicrophysics1M`
  - `rayleigh_sponge`: sponge acting on `u₃¹`, or `nothing`
  - `a_max`, `a_min`: bounds of the updraft area fraction
  - `α_b`, `α_d`: buoyancy and drag coefficients of the nonhydrostatic
    pressure closure
  - `c_R`, `R_max`: slope and maximum of the plume radius of the pressure drag
  - `f_tail`: fraction of the environment distribution that entrains
  - `scale_height`: reference pressure scale height [m]
  - `detr_buoy_coeff`, `entr_detr_buoy_inv_tau_max`,
    `detr_massflux_vertdiv_coeff`: detrainment closure parameters
  - `updraft_kh_factor`: updraft diffusivity as a fraction of `ᶠK_h`
  - `T_min_sgs`: lower bound of the updraft temperature [K]
  - `Δt`: (sub)step [s]
  - `z_max`: domain top [m], read by the sponge
  - `has_sfc`: surface fluxes enter the updraft
  - `is_standalone`: cap downward standalone surface moisture flux against
    cell-1 effective water and write the adjusted fluxes back to `sfc_col`
  - `is_prescribed_sfc`: prescribed surface fluxes use `LH_v0` for the
    enthalpy adjustment; computed bulk fluxes use `enthalpy_vapor(T_sfc) + Φ_sfc`
  - `advection_test`: keep `u₃¹` at its prescribed value
  - `has_nh_drag`: nonhydrostatic pressure drag acts on `u₃¹`
  - `has_sgs_mass_flux`: the SGS mass flux transports grid-mean scalars
  - `has_updraft_diff`: the updraft scalars diffuse vertically
  - `n_picard`: number of predictor rounds
"""
struct EDMFUpdraftPicardSweep{
    HasQ,
    HasNonEquil,
    FtildeMode,
    HasTailEntr,
    UpdUpwMode,
    TurbParams,
    ThermoParams,
    CMP,
    Sponge,
    FT,
} <: ColumnSweep
    turbconv_params::TurbParams
    thermo_params::ThermoParams
    cmp::CMP
    rayleigh_sponge::Sponge
    a_max::FT
    a_min::FT
    α_b::FT
    α_d::FT
    c_R::FT
    R_max::FT
    f_tail::FT
    scale_height::FT
    detr_buoy_coeff::FT
    entr_detr_buoy_inv_tau_max::FT
    detr_massflux_vertdiv_coeff::FT
    updraft_kh_factor::FT
    T_min_sgs::FT
    Δt::FT
    z_max::FT
    has_sfc::Bool
    is_standalone::Bool
    is_prescribed_sfc::Bool
    advection_test::Bool
    has_nh_drag::Bool
    has_sgs_mass_flux::Bool
    has_updraft_diff::Bool
    n_picard::Int8
end

"""
    EDMFTwoStreamScalarSweep{HasQ, HasNonEquil, HasBlend, HasTailEntr,
        SgsUpwMode, UpdUpwMode, ...}

Column sweep that advances the updraft scalars (`mse¹`, `q_tot¹`, cloud and
precipitation species) and the grid-mean scalars of `PrognosticEDMFX` by the
two-stream (updraft and environment) transport, diffusion, entrainment, and
surface fluxes, from the updraft velocity, area, and relative mass fluxes that
`EDMFUpdraftPicardSweep` left in the scratch fields. In addition to the shared
type parameters documented there, `HasBlend` selects the blended cloud-species
flux and `SgsUpwMode` is the `Int8` upwinding code of `_sgsflux_upw_mode`.

# Fields

  - `thermo_params`: thermodynamics parameter set
  - `cmp`: 1-moment cloud formation parameters, or `nothing` without
    `NonEquilibriumMicrophysics1M`
  - `a_min`: lower bound of the updraft area fraction
  - `updraft_kh_factor`: updraft diffusivity as a fraction of `ᶠK_h`
  - `c_d`: TKE dissipation coefficient, for the eddy turnover time of the
    blended cloud-species flux
  - `τ_lcl_const`, `τ_icl_const`: constant condensation and deposition
    timescales [s] of the blended flux, used when `use_const_τ`
  - `T_min_sgs`: lower bound of the updraft temperature [K]
  - `Δt`: (sub)step [s]
  - `has_sfc`: surface fluxes enter the updraft and the grid mean
  - `is_standalone`: cap downward standalone surface moisture flux against
    cell-1 effective water and write the adjusted fluxes back to `sfc_col`
  - `is_prescribed_sfc`: prescribed surface fluxes use `LH_v0` for the
    enthalpy adjustment; computed bulk fluxes use `enthalpy_vapor(T_sfc) + Φ_sfc`
  - `has_env_diff`, `has_updraft_diff`: the environment and the updraft
    scalars diffuse vertically
  - `use_const_τ`: the blended flux uses the constant timescales
  - `couple_updraft_cond`: the updraft cloud liquid and ice solves include the
    1-moment phase relaxation
"""
struct EDMFTwoStreamScalarSweep{
    HasQ,
    HasNonEquil,
    HasBlend,
    HasTailEntr,
    SgsUpwMode,
    UpdUpwMode,
    ThermoParams,
    CMP,
    FT,
} <: ColumnSweep
    thermo_params::ThermoParams
    cmp::CMP
    a_min::FT
    updraft_kh_factor::FT
    c_d::FT
    τ_lcl_const::FT
    τ_icl_const::FT
    T_min_sgs::FT
    Δt::FT
    has_sfc::Bool
    is_standalone::Bool
    is_prescribed_sfc::Bool
    has_env_diff::Bool
    has_updraft_diff::Bool
    use_const_τ::Bool
    couple_updraft_cond::Bool
end

# Difference-form SGS mass-flux correction `A_out[1:(nz + 1)]` matching
# `edmfx_sgsflux_upwinding` (`0`: first-order upwind, `1`: centered, `2`:
# third-order upwind). The net SGS advective flux vanishes when `x¹ = x⁰ = x̄`,
# with per-scalar positivity limiting on `ρχ_L` when `limit_pos` is `true`.
@inline function _compute_edmf_sgs_flux_corr!(
    A_out_fv,
    ρχ_L_fv,
    x1_fv,
    x0_fv,
    JF1_rel_fv,
    W1_rel_fv,
    ρa1_new_fv,
    ρa0_new_fv,
    ᶜJ_fv,
    ᶠz_fv,
    A_raw_fv,
    Δx_buf_fv,
    R_pos_fv,
    Δt,
    nz::Int,
    limit_pos::Bool,
    sgsflux_upw_mode,
)
    FT = typeof(Δt)
    upw_mode = _upw_val(sgsflux_upw_mode)
    if nz < 2
        @inbounds for f in 1:(nz + 1)
            A_out_fv[f] = zero(FT)
        end
        return nothing
    end
    ε = floatmin(FT)
    @inbounds begin
        if upw_mode == Int8(2)
            for k in 1:nz
                ρ_new_k = max(ρa1_new_fv[k] + ρa0_new_fv[k], ε)
                a1_k = clamp(ρa1_new_fv[k] / ρ_new_k, zero(FT), one(FT))
                a0_k = one(FT) - a1_k
                Δx_buf_fv[k] = a1_k * a0_k * (x1_fv[k] - x0_fv[k])
            end
        end

        dst_fv = limit_pos ? A_raw_fv : A_out_fv
        dst_fv[1] = zero(FT)
        dst_fv[nz + 1] = zero(FT)

        ρa1_lo = ρa1_new_fv[1]
        ρa0_lo = ρa0_new_fv[1]
        x1_lo = x1_fv[1]
        x0_lo = x0_fv[1]
        q1_lo = if upw_mode == Int8(2)
            Δx_buf_fv[1]
        else
            a1_lo = clamp(ρa1_lo / max(ρa1_lo + ρa0_lo, ε), zero(FT), one(FT))
            a1_lo * (one(FT) - a1_lo) * (x1_lo - x0_lo)
        end

        for f in 2:nz
            ρa1_hi = ρa1_new_fv[f]
            ρa0_hi = ρa0_new_fv[f]
            x1_hi = x1_fv[f]
            x0_hi = x0_fv[f]
            q1_hi = if upw_mode == Int8(2)
                Δx_buf_fv[f]
            else
                a1_hi = clamp(ρa1_hi / max(ρa1_hi + ρa0_hi, ε), zero(FT), one(FT))
                a1_hi * (one(FT) - a1_hi) * (x1_hi - x0_hi)
            end

            F1_f = JF1_rel_fv[f]
            W1_f = W1_rel_fv[f]
            if F1_f == zero(FT) && W1_f == zero(FT)
                dst_fv[f] = zero(FT)
            else
                f_adv_low =
                    max(zero(FT), F1_f) * x1_lo +
                    min(zero(FT), F1_f) * x1_hi +
                    max(zero(FT), -F1_f) * x0_lo +
                    min(zero(FT), -F1_f) * x0_hi
                ρa1_f = FT(0.5) * (ρa1_lo + ρa1_hi)
                ρa0_f = max(FT(0.5) * (ρa0_lo + ρa0_hi), ε)
                W0_f = -W1_f * (ρa1_f / ρa0_f)
                Φ_sgs_target = if upw_mode == Int8(0)
                    (
                        max(zero(FT), W1_f) * q1_lo +
                        min(zero(FT), W1_f) * q1_hi
                    ) + (
                        max(zero(FT), W0_f) * (-q1_lo) +
                        min(zero(FT), W0_f) * (-q1_hi)
                    )
                elseif upw_mode == Int8(1)
                    (W1_f - W0_f) * FT(0.5) * (q1_lo + q1_hi)
                else
                    Δz = FaceDifferences(ᶠz_fv)
                    W1_f * upwind3_face_value(W1_f, f, nz, Δx_buf_fv, Δz) -
                    W0_f * upwind3_face_value(W0_f, f, nz, Δx_buf_fv, Δz)
                end
                d0_lo = (-F1_f) >= zero(FT)
                d0_idx = d0_lo ? (f - 1) : f
                ρa0_don = d0_lo ? ρa0_lo : ρa0_hi
                denom_C = abs(F1_f) * Δt
                cap_C = max(ᶜJ_fv[d0_idx] * ρa0_don, ε)
                w_C = denom_C <= cap_C ? one(FT) : cap_C / denom_C
                dst_fv[f] = w_C * (Φ_sgs_target - f_adv_low)
            end

            ρa1_lo = ρa1_hi
            ρa0_lo = ρa0_hi
            x1_lo = x1_hi
            x0_lo = x0_hi
            q1_lo = q1_hi
        end

        if limit_pos
            A_out_fv[1] = zero(FT)
            A_out_fv[nz + 1] = zero(FT)
            A_bot = zero(FT)
            for k in 1:nz
                A_top = k < nz ? A_raw_fv[k + 1] : zero(FT)
                P_out_k = Δt * (max(zero(FT), A_top) + max(zero(FT), -A_bot))
                Q_avail_k = max(zero(FT), ᶜJ_fv[k] * ρχ_L_fv[k])
                R_pos_fv[k] = zalesak_ratio(P_out_k, Q_avail_k)
                A_bot = A_top
            end
            for f in 2:nz
                A_f = A_raw_fv[f]
                if A_f == zero(FT)
                    A_out_fv[f] = zero(FT)
                else
                    d_idx = A_f >= zero(FT) ? (f - 1) : f
                    A_out_fv[f] = R_pos_fv[d_idx] * A_f
                end
            end
        end
    end
    return nothing
end

# Apply conservative nonnegativity repair once `(deficit, pos_mass)` are known.
@inline function _apply_nonneg_repair_col!(
    ρχ_fv,
    χ1_fv,
    ρa1_fv,
    deficit,
    pos_mass,
    nz::Int,
)
    FT = eltype(ρχ_fv)
    if deficit > zero(FT) && pos_mass > deficit
        ε = floatmin(FT)
        ε_num = ϵ_numerics(FT)
        scale = (pos_mass - deficit) / max(pos_mass, ε)
        @inbounds for k in 1:nz
            ρχ_k = ρχ_fv[k]
            ρχ_new_k = ρχ_k < zero(FT) ? zero(FT) : ρχ_k * scale
            ρχ_fv[k] = ρχ_new_k
            if ρa1_fv[k] > ε_num
                χ1_fv[k] = min(max(zero(FT), χ1_fv[k]), ρχ_new_k / ρa1_fv[k])
            end
        end
    end
    return nothing
end

# Redistribute trace negative density `ρχ < 0` conservatively across positive
# cells while bounding `ρa¹ χ¹ ≤ ρχ`; no-op when `ρχ ≥ 0` everywhere.
@inline function _repair_nonneg_col!(ρχ_fv, χ1_fv, ρa1_fv, ᶜJ_fv, nz::Int)
    FT = eltype(ρχ_fv)
    deficit = zero(FT)
    pos_mass = zero(FT)
    @inbounds for k in 1:nz
        m_k = ᶜJ_fv[k] * ρχ_fv[k]
        if m_k < zero(FT)
            deficit -= m_k
        else
            pos_mass += m_k
        end
    end
    _apply_nonneg_repair_col!(ρχ_fv, χ1_fv, ρa1_fv, deficit, pos_mass, nz)
    return nothing
end

# Clamp a nonnegative updraft scalar `χ1` so `ρa1 χ1 ≤ ρχ` when `ρχ ≥ 0` and
# `ρa1 > ϵ_numerics(FT)`.
@inline function _entry_updraft_clamp(χ1::FT, ρχ::FT, ρa1::FT) where {FT}
    χ1_raw = max(zero(FT), χ1)
    return (ρχ >= zero(FT) && ρa1 > ϵ_numerics(FT)) ? min(χ1_raw, ρχ / ρa1) :
           χ1_raw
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

# Surface terms of an updraft scalar solve without a surface source: zero flux
# `JF_sfc`, zero relaxation rate `r_sfc_1` toward `χ_buoyant`, and a unit
# cell-1 updraft density `ρ1_1`.
@inline _no_surface_source(::Type{FT}) where {FT} = (;
    JF_sfc = zero(FT),
    r_sfc_1 = zero(FT),
    ρ1_1 = one(FT),
    χ_buoyant = zero(FT),
)

# Updraft diffusive conductance at an interior face, using the harmonic mean of
# adjacent updraft mass fractions so diffusion shuts off across draft edges.
@inline function _updraft_face_conductance(
    ᶠlg_f,
    ρa1_lo::FT,
    ρa1_hi::FT,
    K_h_f::FT,
    updraft_kh_factor::FT,
) where {FT}
    ε_num = ϵ_numerics(FT)
    ρa1_harm =
        (ρa1_lo > ε_num && ρa1_hi > ε_num) ?
        FT(2) * ρa1_lo * (ρa1_hi / (ρa1_lo + ρa1_hi)) : zero(FT)
    return face_conductance(ᶠlg_f, updraft_kh_factor * ρa1_harm * K_h_f)
end

# Face diffusive conductances `G0_fv` (environment) and `G1_fv` (updraft) for
# the two-stream EDMF scalar sweeps.
@inline function _compute_edmf_face_conductances!(
    G0_fv,
    G1_fv,
    ρa0_new,
    ᶜρa1_fv,
    ᶠlg_fv,
    ᶠK_h_fv,
    updraft_kh_factor::FT,
    nz::Int,
    apply_diff::Bool,
    has_env_diff::Bool,
    has_updraft_diff::Bool,
) where {FT}
    @inbounds for f in 1:(nz + 1)
        if apply_diff && 1 < f <= nz
            G0_fv[f] = if has_env_diff
                ρa0_f = (ρa0_new[f - 1] + ρa0_new[f]) / 2
                face_conductance(ᶠlg_fv[f], ρa0_f * ᶠK_h_fv[f])
            else
                zero(FT)
            end
            G1_fv[f] = if has_updraft_diff
                _updraft_face_conductance(
                    ᶠlg_fv[f],
                    ᶜρa1_fv[f - 1],
                    ᶜρa1_fv[f],
                    ᶠK_h_fv[f],
                    updraft_kh_factor,
                )
            else
                zero(FT)
            end
        else
            G0_fv[f] = zero(FT)
            G1_fv[f] = zero(FT)
        end
    end
    return nothing
end

Base.@propagate_inbounds @inline function _edmf_updraft_matrix_row(
    V1_fv,
    G1_fv,
    ε_k,
    J_k,
    inv_J_k,
    ρa1_k,
    r_sfc_k,
    r_rel_k,
    Δt,
    k::Int,
    nz::Int,
    apply_diff::Bool,
    updraft_upw_mode,
)
    FT = typeof(Δt)
    ε_num = ϵ_numerics(FT)
    inv_m1_k = (apply_diff && ρa1_k > ε_num) ? inv(J_k * ρa1_k) : zero(FT)
    g1_top = (apply_diff && k < nz) ? G1_fv[k + 1] * inv_m1_k : zero(FT)
    g1_bot = (apply_diff && k > 1) ? G1_fv[k] * inv_m1_k : zero(FT)
    adv_top = k < nz ? -min(zero(FT), V1_fv[k + 1]) * inv_J_k : zero(FT)
    adv_bot = k > 1 ? max(zero(FT), V1_fv[k]) * inv_J_k : zero(FT)
    d_u =
        one(FT) +
        Δt * (adv_top + adv_bot + ε_k + r_sfc_k + r_rel_k + g1_top + g1_bot)
    u_u = -Δt * (adv_top + g1_top)
    l_u = -Δt * (adv_bot + g1_bot)
    if _upw_val(updraft_upw_mode) == Int8(0)
        v_top = k < nz ? FT(0.5) * V1_fv[k + 1] * inv_J_k : zero(FT)
        v_bot = k > 1 ? FT(0.5) * V1_fv[k] * inv_J_k : zero(FT)
        d_c =
            one(FT) +
            Δt * ((v_bot - v_top) + ε_k + r_sfc_k + r_rel_k + g1_top + g1_bot)
        # Fall back to the first-order upwind row when strong acceleration
        # drives the centered diagonal below 0.1, keeping the row sum equal to
        # `1 + Δt * (ε_k + r_sfc_k + r_rel_k)` so uniform scalars are preserved.
        use_centered = d_c >= FT(0.1)
        return (
            ifelse(use_centered, d_c, d_u),
            ifelse(use_centered, Δt * (v_top - g1_top), u_u),
            ifelse(use_centered, -Δt * (v_bot + g1_bot), l_u),
        )
    end
    return (d_u, u_u, l_u)
end

@inline function _solve_edmf_updraft_thomas_from_rhs!(
    ::Val{TwoRHS},
    x1_out_fv,
    x2_out_fv,
    rhs1_fv,
    rhs2_fv,
    V1_fv,
    G1_fv,
    ε_tot_fv,
    ρa1_new_fv,
    ᶜJ_fv,
    upper1_fv,
    Δt,
    nz::Int,
    apply_diff::Bool,
    apply_sfc::Bool,
    r_sfc_1,
    updraft_upw_mode,
    has_relax::Bool = false,
    r_relax_fv = rhs1_fv,
) where {TwoRHS}
    FT = typeof(Δt)
    @inbounds begin
        u_prev = zero(FT)
        r1_prev = zero(FT)
        r2_prev = zero(FT)
        for k in 1:nz
            J_k = ᶜJ_fv[k]
            inv_J_k = inv(J_k)
            r_sfc_k = (k == 1 && apply_sfc) ? r_sfc_1 : zero(FT)
            r_rel_k = has_relax ? r_relax_fv[k] : zero(FT)
            d_k, u_k, l_k = _edmf_updraft_matrix_row(
                V1_fv,
                G1_fv,
                ε_tot_fv[k],
                J_k,
                inv_J_k,
                ρa1_new_fv[k],
                r_sfc_k,
                r_rel_k,
                Δt,
                k,
                nz,
                apply_diff,
                updraft_upw_mode,
            )

            w, u_prev = thomas_pivot(d_k, u_k, l_k, u_prev)
            r1_prev = (rhs1_fv[k] - l_k * r1_prev) * w
            if TwoRHS
                r2_prev = (rhs2_fv[k] - l_k * r2_prev) * w
            end
            if k < nz
                upper1_fv[k] = u_prev
                rhs1_fv[k] = r1_prev
                if TwoRHS
                    rhs2_fv[k] = r2_prev
                end
            end
        end

        # Back substitution from the top row, whose solution is `r_prev`.
        x1_next = r1_prev
        x1_out_fv[nz] = x1_next
        x2_next = r2_prev
        if TwoRHS
            x2_out_fv[nz] = x2_next
        end
        for k in (nz - 1):-1:1
            u_k = upper1_fv[k]
            x1_k = rhs1_fv[k] - u_k * x1_next
            x1_out_fv[k] = x1_k
            x1_next = x1_k
            if TwoRHS
                x2_k = rhs2_fv[k] - u_k * x2_next
                x2_out_fv[k] = x2_k
                x2_next = x2_k
            end
        end
    end
    return nothing
end

# Factor the advective-diffusive updraft tridiagonal matrix (without phase
# relaxation) into `(inv_piv, norm_upper, lower)` so scalars sharing the same
# `(apply_diff, apply_sfc, r_sfc_1)` solve with `_solve_edmf_updraft_var_factored!`.
@inline function _factor_edmf_updraft_matrix!(
    inv_piv_fv,
    norm_upper_fv,
    lower_fv,
    V1_fv,
    G1_fv,
    ε_tot_fv,
    ρa1_new_fv,
    ᶜJ_fv,
    Δt,
    nz::Int,
    apply_diff::Bool,
    apply_sfc::Bool,
    r_sfc_1,
    updraft_upw_mode,
)
    FT = typeof(Δt)
    @inbounds begin
        u_prev = zero(FT)
        for k in 1:nz
            J_k = ᶜJ_fv[k]
            inv_J_k = inv(J_k)
            r_sfc_k = (k == 1 && apply_sfc) ? r_sfc_1 : zero(FT)
            d_k, u_k, l_k = _edmf_updraft_matrix_row(
                V1_fv,
                G1_fv,
                ε_tot_fv[k],
                J_k,
                inv_J_k,
                ρa1_new_fv[k],
                r_sfc_k,
                zero(FT),
                Δt,
                k,
                nz,
                apply_diff,
                updraft_upw_mode,
            )
            w, u_prev = thomas_pivot(d_k, u_k, l_k, u_prev)
            inv_piv_fv[k] = w
            lower_fv[k] = l_k
            if k < nz
                norm_upper_fv[k] = u_prev
            end
        end
    end
    return nothing
end

# Right-hand side entry of row `k` in the intensive updraft scalar solve.
@inline function _edmf_updraft_rhs_entry(
    χ1_in_k::FT,
    χ0_in_k::FT,
    ε_k::FT,
    extra_src_k::FT,
    sfc_rhs_k::FT,
    Δt::FT,
    limit_pos::Bool,
) where {FT}
    χ1_o = limit_pos ? max(zero(FT), χ1_in_k) : χ1_in_k
    χ0_o = limit_pos ? max(zero(FT), χ0_in_k) : χ0_in_k
    rhs_k = χ1_o + Δt * (ε_k * χ0_o + extra_src_k) + sfc_rhs_k
    return limit_pos ? max(zero(FT), rhs_k) : rhs_k
end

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

# Solve the updraft scalar equation using a pre-factored tridiagonal matrix
# `(inv_piv_fv, norm_upper_fv, lower_fv)` from `_factor_edmf_updraft_matrix!`.
@inline function _solve_edmf_updraft_var_factored!(
    x1_out_fv,
    χ1_in_fv,
    χ0_in_fv,
    extra_src1_fv,
    ε_tot_fv,
    ᶜJ_fv,
    rhs1_fv,
    inv_piv_fv,
    norm_upper_fv,
    lower_fv,
    Δt,
    nz::Int,
    opts,
    sfc,
)
    FT = typeof(Δt)
    (; apply_sfc, has_extra_src1, limit_pos) = opts
    (; JF_sfc, r_sfc_1, ρ1_1, χ_buoyant) = sfc
    ε = eps(FT)
    @inbounds begin
        sfc_rhs_1 =
            apply_sfc ?
            Δt * (r_sfc_1 * χ_buoyant + JF_sfc * inv(ᶜJ_fv[1]) / max(ρ1_1, ε)) :
            zero(FT)
        r_prev = zero(FT)
        for k in 1:nz
            extra_k = has_extra_src1 ? extra_src1_fv[k] : zero(FT)
            sfc_k = (k == 1 && apply_sfc) ? sfc_rhs_1 : zero(FT)
            rhs_k = _edmf_updraft_rhs_entry(
                χ1_in_fv[k],
                χ0_in_fv[k],
                ε_tot_fv[k],
                extra_k,
                sfc_k,
                Δt,
                limit_pos,
            )
            r_prev = (rhs_k - lower_fv[k] * r_prev) * inv_piv_fv[k]
            if k < nz
                rhs1_fv[k] = r_prev
            end
        end

        x_next = r_prev
        x1_out_fv[nz] = x_next
        for k in (nz - 1):-1:1
            x_next = rhs1_fv[k] - norm_upper_fv[k] * x_next
            x1_out_fv[k] = x_next
        end
    end
    return nothing
end

# Factor the conservative environment tridiagonal matrix into
# `(inv_piv, norm_upper, lower)` for reuse across scalars sharing `(G0_eff_fv,
# apply_diff)`.
@inline function _factor_edmf_env_matrix!(
    inv_piv_fv,
    norm_upper_fv,
    lower_fv,
    ρa0_new_fv,
    JF0_rel_fv,
    G0_eff_fv,
    ᶜJ_fv,
    Δt,
    nz::Int,
    apply_diff::Bool,
)
    FT = typeof(Δt)
    @inbounds begin
        F0_bot = JF0_rel_fv[1]
        G0_bot = zero(FT)
        u_prev = zero(FT)
        for k in 1:nz
            J_k = ᶜJ_fv[k]
            F0_top = JF0_rel_fv[k + 1]
            G0_top = (apply_diff && k < nz) ? G0_eff_fv[k + 1] : zero(FT)
            d_k, u_k, l_k = _edmf_env_matrix_row(
                J_k, ρa0_new_fv[k], F0_bot, F0_top, G0_bot, G0_top, Δt,
            )
            w, u_prev = thomas_pivot(d_k, u_k, l_k, u_prev)
            inv_piv_fv[k] = w
            lower_fv[k] = l_k
            if k < nz
                norm_upper_fv[k] = u_prev
            end
            F0_bot = F0_top
            G0_bot = G0_top
        end
    end
    return nothing
end

# Intensive advective-diffusive updraft solve for `χ¹_new`:
# `(χ¹_new - χ¹_old)/Δt + u³¹ ∂ᵥχ¹_new = ε_tot (χ⁰_old - χ¹_new)`
# `+ δ_{k,1} [r_sfc (χ_b - χ¹_new) + (JF_sfc / J_1) / ρ¹]`
# `+ (1/ρa¹) ᶜdiffdivᵥ(G¹ ∇χ¹_new) + extra_src1`.
@inline function _solve_edmf_updraft_var!(
    x1_out_fv,
    χ1_in_fv,
    χ0_in_fv,
    extra_src1_fv,
    ρa1_new_fv,
    V1_fv,
    ε_tot_fv,
    G1_fv,
    ᶜJ_fv,
    upper1_fv,
    rhs1_fv,
    Δt,
    nz::Int,
    opts,
    sfc,
    updraft_upw_mode,
    has_relax::Bool = false,
    r_relax_fv = extra_src1_fv,
    q_eq_fv = extra_src1_fv,
)
    FT = typeof(Δt)
    (; apply_diff, apply_sfc, has_extra_src1, limit_pos) = opts
    (; JF_sfc, r_sfc_1, ρ1_1, χ_buoyant) = sfc
    ε = eps(FT)
    @inbounds begin
        sfc_rhs_1 =
            apply_sfc ?
            Δt * (r_sfc_1 * χ_buoyant + JF_sfc * inv(ᶜJ_fv[1]) / max(ρ1_1, ε)) :
            zero(FT)
        for k in 1:nz
            extra_k =
                (has_extra_src1 ? extra_src1_fv[k] : zero(FT)) +
                (has_relax ? r_relax_fv[k] * q_eq_fv[k] : zero(FT))
            sfc_k = (k == 1 && apply_sfc) ? sfc_rhs_1 : zero(FT)
            rhs1_fv[k] = _edmf_updraft_rhs_entry(
                χ1_in_fv[k],
                χ0_in_fv[k],
                ε_tot_fv[k],
                extra_k,
                sfc_k,
                Δt,
                limit_pos,
            )
        end
    end
    _solve_edmf_updraft_thomas_from_rhs!(
        Val(false),
        x1_out_fv,
        x1_out_fv,
        rhs1_fv,
        rhs1_fv,
        V1_fv,
        G1_fv,
        ε_tot_fv,
        ρa1_new_fv,
        ᶜJ_fv,
        upper1_fv,
        Δt,
        nz,
        apply_diff,
        apply_sfc,
        r_sfc_1,
        updraft_upw_mode,
        has_relax,
        r_relax_fv,
    )
    return nothing
end

# 1-moment updraft cloud phase-relaxation coefficients `(r_relax, q_eq)` at
# the transported updraft state, following the relaxation model of
# `CloudMicrophysics.MicrophysicsNonEq`: the condensate relaxes at rate `1/τ`
# toward `q* = q + S τ = q + δ / Γ`, with `S` the condensation/evaporation
# (deposition/sublimation) tendency, `δ` the vapor excess, and `Γ` the factor
# of `CMNe.gamma_helper`. At the transported state, `r_relax * (q_eq - q)`
# equals `S`, including its evaporation bound `S ≥ -q/τ`, which `q_eq ≥ 0`
# reproduces. Clamping `q_eq` to `[0, q_avail]` keeps `0 ≤ q_new ≤ q_avail` by
# M-matrix diagonal dominance.
@inline function _compute_updraft_1m_relax!(
    ::Val{IsLiq},
    r_relax_fv,
    q_eq_fv,
    mp,
    tps,
    T_min_sgs::FT,
    ᶜρa1_fv,
    mse1_fv,
    q_tot_arg_fv,
    ql_ref_fv,
    qi_ref_fv,
    qr1_fv,
    qs1_fv,
    ᶜΦ_fv,
    ᶜp_fv,
    is_qte::Bool,
    nz::Int,
) where {IsLiq, FT}
    ε = eps(FT)
    ε_num = ϵ_numerics(FT)
    R_v = FT(TD.Parameters.R_v(tps))
    procs = mp.processes
    T_hom = IsLiq ? _liq_hom_temp(procs.cloud_liquid_formation, mp, FT) : FT(-Inf)
    has_relax = false

    @inbounds for k in 1:nz
        if ᶜρa1_fv[k] <= ε_num
            r_relax_fv[k] = zero(FT)
            q_eq_fv[k] = zero(FT)
        else
            qr_k = max(zero(FT), qr1_fv[k])
            qs_k = max(zero(FT), qs1_fv[k])
            qte_k =
                is_qte ? max(zero(FT), q_tot_arg_fv[k]) :
                max(zero(FT), q_tot_arg_fv[k] - qr_k - qs_k)
            ql_tr = clamp(ql_ref_fv[k], zero(FT), qte_k)
            qi_tr = clamp(qi_ref_fv[k], zero(FT), max(zero(FT), qte_k - ql_tr))
            qv_tr = max(zero(FT), qte_k - ql_tr - qi_tr)
            qt_tot_k = qte_k + qr_k + qs_k
            h1_k = mse1_fv[k] - ᶜΦ_fv[k]
            p_k = ᶜp_fv[k]
            q_liq_tot = ql_tr + qr_k
            q_ice_tot = qi_tr + qs_k
            T1_tr = max(
                T_min_sgs,
                TD.air_temperature(
                    tps, TD.ph(), h1_k, qt_tot_k, q_liq_tot, q_ice_tot,
                ),
            )
            ρ1_tr = max(
                ε,
                TD.air_density(
                    tps, T1_tr, p_k, qt_tot_k, q_liq_tot, q_ice_tot,
                ),
            )
            micro = (;
                q_tot = qt_tot_k,
                q_lcl = ql_tr,
                q_icl = qi_tr,
                q_rai = qr_k,
                q_sno = qs_k,
            )
            thermo = (; ρ = ρ1_tr, T = T1_tr, w = zero(FT))

            if IsLiq
                q_sat = TD.q_vap_saturation(tps, T1_tr, ρ1_tr, TD.Liquid())
                if (ql_tr <= zero(FT)) & (qv_tr <= q_sat)
                    r_relax_fv[k] = zero(FT)
                    q_eq_fv[k] = zero(FT)
                    continue
                end
                S_cm = CMNe.conv_q_vap_to_q_lcl(
                    procs.cloud_liquid_formation, mp, tps, micro, thermo,
                )
                τ_cm = CMNe.τ_vap_to_q_lcl(
                    procs.cloud_liquid_formation, mp, tps, micro, thermo,
                )
                L_lat = TD.latent_heat_vapor(tps, T1_tr)
                block_src = T1_tr < T_hom
                q_self = ql_tr
                q_avail_max = max(zero(FT), qte_k - qi_tr)
            else
                block_src = CMNe.INP_limiter(
                    one(FT),
                    tps,
                    T1_tr;
                    q_lcl = ql_tr,
                    _ice_dep_limits(procs.cloud_ice_formation, mp)...,
                )
                if (qi_tr <= zero(FT)) & block_src
                    r_relax_fv[k] = zero(FT)
                    q_eq_fv[k] = zero(FT)
                    continue
                end
                q_sat = TD.q_vap_saturation(tps, T1_tr, ρ1_tr, TD.Ice())
                if (qi_tr <= zero(FT)) & (qv_tr <= q_sat)
                    r_relax_fv[k] = zero(FT)
                    q_eq_fv[k] = zero(FT)
                    continue
                end
                S_cm = CMNe.conv_q_vap_to_q_icl(
                    procs.cloud_ice_formation, mp, tps, micro, thermo,
                )
                τ_cm = CMNe.τ_vap_to_q_icl(
                    procs.cloud_ice_formation, mp, tps, micro, thermo,
                )
                L_lat = TD.latent_heat_sublim(tps, T1_tr)
                q_self = qi_tr
                q_avail_max = max(zero(FT), qte_k - ql_tr)
            end

            cp_m = TD.cp_m(tps, qt_tot_k, q_liq_tot, q_ice_tot)
            dqsat_dT_cm = CMNe.dqcld_dT(q_sat, L_lat, R_v, T1_tr)
            Γ_cm = CMNe.gamma_helper(L_lat, cp_m, dqsat_dT_cm)
            δ_tr = qv_tr - q_sat
            q_tol = ε * max(q_sat, floatmin(FT))
            c_raw = _cloud_relax_coeff(S_cm, τ_cm, Γ_cm, δ_tr, q_tol)
            if block_src && δ_tr > zero(FT)
                c_raw = zero(FT)
            end

            if c_raw <= zero(FT)
                r_relax_fv[k] = zero(FT)
                q_eq_fv[k] = q_self
            else
                q_eq_fv[k] = clamp(q_self + δ_tr / Γ_cm, zero(FT), q_avail_max)
                r_relax_fv[k] = c_raw * Γ_cm
                has_relax = true
            end
        end
    end
    return has_relax
end

# Conservative grid-mean scalar solve for diagnostic environment `χ⁰_new`:
# `J_k (ρa¹_new χ¹_gm + ρa⁰_new χ⁰_new + s_k) + Δt ΔΦ = J_k ρχ_in +
# δ_{k,1} Δt JF_sfc`, accumulating environment FCT `A0` and committing `ρχ_out`
# in flux form. The storage offset `s_k` (zero unless `has_storage_offset`)
# separates the transported `χ⁰` from the residual `(ρχ - ρa¹ χ¹) / ρa⁰`.
@inline function _solve_and_commit_edmf_gm_var!(
    ρχ_out_fv,
    x0_save_fv,
    A0_out_fv,
    ρχ_in_fv,
    x1_gm_fv,
    x1_diff_fv,
    W1_rel_fv,
    ρa1_new_fv,
    ρa0_new_fv,
    JF1_rel_fv,
    JF0_rel_fv,
    G1_fv,
    G0_eff_fv,
    jf_extra_fv,
    ᶜJ_fv,
    ᶠz_fv,
    Φ1_fv,
    diag0_fv,
    upper0_fv,
    rhs0_fv,
    x0_fv,
    Δt,
    nz::Int,
    opts,
    JF_sfc,
    sgsflux_upw_mode,
    has_storage_offset::Bool = false,
    storage_offset_fv = ρχ_in_fv,
    factored_env = nothing,
)
    FT = typeof(Δt)
    (; limit_pos, apply_diff, apply_sfc, has_jf_extra, save_x0) = opts
    @inbounds begin
        Φ1_fv[1] = zero(FT)
        Φ1_fv[nz + 1] = zero(FT)
        F0_bot = factored_env === nothing ? JF0_rel_fv[1] : zero(FT)
        G0_bot = zero(FT)
        Φ1_bot = zero(FT)
        jf_ex_bot = has_jf_extra ? jf_extra_fv[1] : zero(FT)
        x1_gm_lo = x1_gm_fv[1]
        x1_diff_lo = apply_diff ? x1_diff_fv[1] : zero(FT)

        u_prev = zero(FT)
        r_prev = zero(FT)

        for k in 1:nz
            J_k = ᶜJ_fv[k]
            jf_ex_top = has_jf_extra ? jf_extra_fv[k + 1] : zero(FT)

            x1_gm_hi = k < nz ? x1_gm_fv[k + 1] : zero(FT)
            x1_diff_hi = (apply_diff && k < nz) ? x1_diff_fv[k + 1] : zero(FT)
            Φ1_top = if k < nz
                F1_top = JF1_rel_fv[k + 1]
                f_adv1 =
                    max(zero(FT), F1_top) * x1_gm_lo +
                    min(zero(FT), F1_top) * x1_gm_hi
                f_diff1 =
                    apply_diff ? -G1_fv[k + 1] * (x1_diff_hi - x1_diff_lo) :
                    zero(FT)
                Φ_f = f_adv1 + f_diff1
                Φ1_fv[k + 1] = Φ_f
                Φ_f
            else
                zero(FT)
            end

            rhs0_k =
                J_k * (ρχ_in_fv[k] - ρa1_new_fv[k] * x1_gm_lo) -
                Δt * (Φ1_top - Φ1_bot)
            if has_storage_offset
                rhs0_k -= J_k * storage_offset_fv[k]
            end
            if has_jf_extra
                rhs0_k -= Δt * (jf_ex_top - jf_ex_bot)
            end
            if k == 1 && apply_sfc
                rhs0_k += Δt * JF_sfc
            end

            if factored_env === nothing
                F0_top = JF0_rel_fv[k + 1]
                G0_top = (apply_diff && k < nz) ? G0_eff_fv[k + 1] : zero(FT)
                d_k, u_k, l_k = _edmf_env_matrix_row(
                    J_k, ρa0_new_fv[k], F0_bot, F0_top, G0_bot, G0_top, Δt,
                )
                w, u_prev = thomas_pivot(d_k, u_k, l_k, u_prev)
                r_prev = (rhs0_k - l_k * r_prev) * w
                if k < nz
                    upper0_fv[k] = u_prev
                    rhs0_fv[k] = r_prev
                end
                F0_bot = F0_top
                G0_bot = G0_top
            else
                e_inv_piv, _, e_lower = factored_env
                r_prev = (rhs0_k - e_lower[k] * r_prev) * e_inv_piv[k]
                if k < nz
                    rhs0_fv[k] = r_prev
                end
            end

            Φ1_bot = Φ1_top
            jf_ex_bot = jf_ex_top
            x1_gm_lo = x1_gm_hi
            x1_diff_lo = x1_diff_hi
        end

        # Back substitution from the top row, whose solution is `r_prev`.
        x_next = r_prev
        u_back = factored_env === nothing ? upper0_fv : factored_env[2]
        for k in nz:-1:1
            if k < nz
                x_next = rhs0_fv[k] - u_back[k] * x_next
            end
            x0_fv[k] = x_next
            if save_x0
                x0_save_fv[k] = x_next
            end
        end

        Φ_bot = apply_sfc ? JF_sfc : zero(FT)
        x0_lo = x0_fv[1]
        for k in 1:nz
            Φ_top = if k < nz
                F0_f = JF0_rel_fv[k + 1]
                x0_hi = x0_fv[k + 1]
                f_adv0 =
                    max(zero(FT), F0_f) * x0_lo + min(zero(FT), F0_f) * x0_hi
                f_diff0 =
                    apply_diff ? -G0_eff_fv[k + 1] * (x0_hi - x0_lo) : zero(FT)
                x0_lo = x0_hi
                Φ1_fv[k + 1] +
                f_adv0 +
                f_diff0 +
                (has_jf_extra ? jf_extra_fv[k + 1] : zero(FT))
            else
                zero(FT)
            end
            ρχ_out_fv[k] = ρχ_in_fv[k] - (Δt / ᶜJ_fv[k]) * (Φ_top - Φ_bot)
            Φ_bot = Φ_top
        end
    end

    _compute_edmf_sgs_flux_corr!(
        A0_out_fv,
        ρχ_out_fv,
        x1_gm_fv,
        x0_fv,
        JF1_rel_fv,
        W1_rel_fv,
        ρa1_new_fv,
        ρa0_new_fv,
        ᶜJ_fv,
        ᶠz_fv,
        Φ1_fv,
        diag0_fv,
        upper0_fv,
        Δt,
        nz,
        limit_pos,
        sgsflux_upw_mode,
    )
    return nothing
end

# Solve updraft `χ¹` and conservative grid-mean `ρχ` for one scalar variable.
@inline function _solve_and_commit_edmf_var!(
    χ1_out_fv,
    ρχ_out_fv,
    x0_save_fv,
    A0_out_fv,
    W1_rel_fv,
    ρχ_in_fv,
    χ1_in_fv,
    χ0_in_fv,
    ρa1_new_fv,
    ρa0_new_fv,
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
    nz::Int,
    opts,
    sfc,
    sgsflux_upw_mode,
    updraft_upw_mode,
    has_extra_src1::Bool = false,
    extra_src1_fv = χ1_in_fv,
    factored_up = nothing,
    factored_env = nothing,
)
    (; apply_diff, apply_sfc, has_jf_extra, save_x0, limit_pos) = opts
    (; JF_sfc) = sfc
    if factored_up === nothing
        _solve_edmf_updraft_var!(
            χ1_out_fv,
            χ1_in_fv,
            χ0_in_fv,
            extra_src1_fv,
            ρa1_new_fv,
            V1_fv,
            ε_tot_fv,
            G1_fv,
            ᶜJ_fv,
            wk.upper1,
            wk.r1,
            Δt,
            nz,
            (; apply_diff, apply_sfc, has_extra_src1, limit_pos),
            sfc,
            updraft_upw_mode,
        )
    else
        u_inv_piv, u_norm_upper, u_lower = factored_up
        _solve_edmf_updraft_var_factored!(
            χ1_out_fv,
            χ1_in_fv,
            χ0_in_fv,
            extra_src1_fv,
            ε_tot_fv,
            ᶜJ_fv,
            wk.r1,
            u_inv_piv,
            u_norm_upper,
            u_lower,
            Δt,
            nz,
            (; apply_sfc, has_extra_src1, limit_pos),
            sfc,
        )
    end
    _solve_and_commit_edmf_gm_var!(
        ρχ_out_fv,
        x0_save_fv,
        A0_out_fv,
        ρχ_in_fv,
        χ1_out_fv,
        χ1_out_fv,
        W1_rel_fv,
        ρa1_new_fv,
        ρa0_new_fv,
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
        (; limit_pos, apply_diff, apply_sfc, has_jf_extra, save_x0),
        JF_sfc,
        sgsflux_upw_mode,
        false,
        ρχ_in_fv,
        factored_env,
    )
    return nothing
end

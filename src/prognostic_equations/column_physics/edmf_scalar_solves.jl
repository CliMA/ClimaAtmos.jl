# `Int8` code of the `edmfx_upwinding` option (validated by `AtmosNumerics`):
# `0` for centered (`:none`), `1` for first-order upwind (`:first_order`). The
# updraft scalar solves and the draft flux onto the grid mean share it and
# receive it as a `Val`.
@inline _edmfx_upw_mode(::Val{:none}) = Int8(0)
@inline _edmfx_upw_mode(::Val{:first_order}) = Int8(1)

# `Int8` code of the `grid_mean_upwinding` option for the environment stream of
# the two-stream EDMF solver: `0` for first-order upwind (`:first_order`,
# `:none`), `1` for third-order upwind with Zalesak FCT (`:vanleer_limiter`),
# `2` for unlimited third-order upwind (`:third_order`). `_compute_env_fct_corr!`
# takes it as a `Val` or as the code itself (`_order_val`).
@inline _gm_env_order(::Val{:none}) = Int8(0)
@inline _gm_env_order(::Val{:first_order}) = Int8(0)
@inline _gm_env_order(::Val{:vanleer_limiter}) = Int8(1)
@inline _gm_env_order(::Val{:third_order}) = Int8(2)

@inline _order_val(::Val{M}) where {M} = M
@inline _order_val(x::Int8) = x

"""
    EDMFUpdraftPicardSweep{HasQ, HasNonEquil, FtildeMode, HasTailEntr,
        UpwMode, AdvanceGM, ...}

Column sweep that advances the updraft vertical velocity `u₃¹` and area
`ρa¹` of `PrognosticEDMFX`, with `n_picard` predictor rounds in which the
updraft scalars and density respond to the new velocity and area, and that
leaves the two-stream mass fluxes for `EDMFTwoStreamScalarSweep` in the
scratch fields.

The type parameters select the specialization of the kernel: `HasQ` (the state
has `ρq_tot`), `HasNonEquil` (the updraft has cloud and precipitation
species), `FtildeMode` (`:gm_flux` when the grid-mean mass flux `ᶠF̃` of the
vertical transport defines the grid-mean flux, `:none` when the grid-mean
velocity of the cache does), `HasTailEntr` (entrainment from the tail of the
environment distribution), the upwinding of the EDMF draft scalars (`UpwMode`),
as the `Int8` code of `_edmfx_upw_mode`, and `AdvanceGM` (`true` when the
two-stream sweep carries the full resolved mass flux `ᶠF̃` together with the
draft mass flux `F¹`, `false` when resolved transport already ran externally
and only the relative SGS mass flux acts).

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
  - `couple_updraft_cond`: the updraft cloud liquid and ice predictor solves
    include the 1-moment phase relaxation
  - `n_picard`: number of predictor rounds
"""
struct EDMFUpdraftPicardSweep{
    HasQ,
    HasNonEquil,
    FtildeMode,
    HasTailEntr,
    UpwMode,
    AdvanceGM,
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
    couple_updraft_cond::Bool
    n_picard::Int8
end

"""
    EDMFTwoStreamScalarSweep{HasQ, HasNonEquil, HasBlend, HasTailEntr,
        UpwMode, GMOrder, AdvanceGM, ...}

Column sweep that advances the updraft scalars (`mse¹`, `q_tot¹`, cloud and
precipitation species) in mass-flux form consistent with `ρa¹` continuity and
the grid-mean scalars of `PrognosticEDMFX` by the two-stream (updraft and
environment) transport, diffusion, entrainment, and surface fluxes, from the
updraft velocity, area, and mass fluxes that `EDMFUpdraftPicardSweep` left in
the scratch fields. In addition to the shared type parameters documented there,
`HasBlend` selects the blended cloud-species flux, `GMOrder` selects the
environment reconstruction order (`_gm_env_order`), and `AdvanceGM` selects
whether the grid-mean sweep carries the full resolved mass flux `ᶠF̃` together
with the draft mass flux.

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
    UpwMode,
    GMOrder,
    AdvanceGM,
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

# Stretched-grid third-order upwind face increment over the donor value `y_c`,
# falling back to thickness-weighted linear interpolation adjacent to a
# boundary (`!has_far`).
@inline function _upwind3_face_inc(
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

# Anti-diffusive third-order upwind flux `F_f * Δ_3rd(y)` across face `f`.
Base.@propagate_inbounds @inline function _upwind3_face_flux(
    F_f,
    y_fv,
    ᶜJ_fv,
    f::Int,
    nz::Int,
)
    FT = typeof(F_f)
    z = zero(FT)
    F_f == z && return z
    upward = F_f >= z
    i_c = ifelse(upward, f - 1, f)
    i_d = ifelse(upward, f, f - 1)
    i_u_raw = ifelse(upward, f - 2, f + 1)
    has_far = (1 <= i_u_raw) & (i_u_raw <= nz)
    i_u = ifelse(has_far, i_u_raw, i_c)
    h_c = ᶜJ_fv[i_c]
    h_d = ᶜJ_fv[i_d]
    h_uc = ᶜJ_fv[i_u] + h_c
    return F_f * _upwind3_face_inc(
        y_fv[i_c], y_fv[i_d], y_fv[i_u], h_c, h_d, h_uc, has_far,
    )
end

# High-order environment anti-diffusive flux correction `A_out[1:(nz + 1)]`
# for the environment stream `JF0_fv`, matching `grid_mean_upwinding`
# (`_gm_env_order`: `0` zero correction, `1` stretched-grid third-order upwind
# with Zalesak FCT, `2` unlimited stretched-grid third-order upwind). When
# `has_psi_shift` is `true` (energy under `AdvanceGM`), `x0_fv` holds `η⁰`,
# `psi_fv` holds `Φ + p / ρ_adv`, `JF1_fv` holds `F¹` (so `F̃ = F¹ + F⁰`),
# `x0_in_fv` holds `s⁰_in = η⁰_in - ψ_in`, and `x0_unshifted_in_fv` holds
# `η⁰_in`. The raw anti-diffusive flux is
# `F⁰ Δ_{3rd,F⁰}(η⁰) - F̃ Δ_{3rd,F̃}(ψ)` (written `F̃ Δ(η⁰ - ψ) - F¹ Δ(η⁰)` when
# `F⁰` and `F̃` share a sign), which vanishes identically both for uniform `η⁰`
# at `F̃ = 0` and for uniform `s⁰ = η⁰ - ψ` at `F¹ = 0`. Zalesak bounds blend
# smoothly from `η⁰` at `F̃ = 0` to `s⁰` at `F¹ = 0` with a per-cell weight
# `w_psi` held constant across each 3-cell stencil. Because `A_out` depends only
# on the environment field, a draft-only scalar (`x0 ≡ 0`) yields `A_out ≡ 0`.
@inline function _compute_env_fct_corr!(
    A_out_fv,
    x0_fv,
    x0_in_fv,
    JF0_fv,
    ρa0_new_fv,
    ᶜJ_fv,
    A_raw_fv,
    R_plus_fv,
    R_minus_fv,
    Δt,
    nz::Int,
    limit_pos::Bool,
    gm_order_arg,
    has_psi_shift::Bool = false,
    psi_fv = x0_fv,
    JF1_fv = JF0_fv,
    x0_unshifted_in_fv = x0_in_fv,
)
    FT = typeof(Δt)
    gm_order = _order_val(gm_order_arg)
    if nz < 2 || gm_order == Int8(0)
        @inbounds for f in 1:(nz + 1)
            A_out_fv[f] = zero(FT)
        end
        return nothing
    end
    ε = floatmin(FT)
    z = zero(FT)
    o = one(FT)
    use_fct = gm_order == Int8(1)
    @inbounds begin
        if use_fct
            A_raw_fv[1] = z
            A_raw_fv[nz + 1] = z
        else
            A_out_fv[1] = z
            A_out_fv[nz + 1] = z
        end
        for f in 2:nz
            F_f = JF0_fv[f]
            a_f = if has_psi_shift
                F1_f = JF1_fv[f]
                F_gm_f = F1_f + F_f
                if F_gm_f == z
                    _upwind3_face_flux(F_f, x0_fv, ᶜJ_fv, f, nz)
                elseif F_f == z
                    -_upwind3_face_flux(F_gm_f, psi_fv, ᶜJ_fv, f, nz)
                elseif (F_f >= z) == (F_gm_f >= z)
                    upward = F_gm_f >= z
                    i_c = ifelse(upward, f - 1, f)
                    i_d = ifelse(upward, f, f - 1)
                    i_u_raw = ifelse(upward, f - 2, f + 1)
                    has_far = (1 <= i_u_raw) & (i_u_raw <= nz)
                    i_u = ifelse(has_far, i_u_raw, i_c)
                    h_c = ᶜJ_fv[i_c]
                    h_d = ᶜJ_fv[i_d]
                    h_uc = ᶜJ_fv[i_u] + h_c
                    s_inc = _upwind3_face_inc(
                        x0_fv[i_c] - psi_fv[i_c],
                        x0_fv[i_d] - psi_fv[i_d],
                        x0_fv[i_u] - psi_fv[i_u],
                        h_c,
                        h_d,
                        h_uc,
                        has_far,
                    )
                    η_inc = _upwind3_face_inc(
                        x0_fv[i_c],
                        x0_fv[i_d],
                        x0_fv[i_u],
                        h_c,
                        h_d,
                        h_uc,
                        has_far,
                    )
                    F_gm_f * s_inc - F1_f * η_inc
                else
                    _upwind3_face_flux(F_f, x0_fv, ᶜJ_fv, f, nz) -
                    _upwind3_face_flux(F_gm_f, psi_fv, ᶜJ_fv, f, nz)
                end
            else
                _upwind3_face_flux(F_f, x0_fv, ᶜJ_fv, f, nz)
            end
            if use_fct
                A_raw_fv[f] = a_f
            else
                A_out_fv[f] = a_f
            end
        end

        if use_fct
            A_out_fv[1] = z
            A_out_fv[nz + 1] = z
            for k in 1:nz
                km = k > 1 ? k - 1 : 1
                kp = k < nz ? k + 1 : nz
                F_bot = k > 1 ? JF0_fv[k] : z
                F_top = k < nz ? JF0_fv[k + 1] : z
                w_psi = if has_psi_shift
                    F1_bot = k > 1 ? JF1_fv[k] : z
                    F1_top = k < nz ? JF1_fv[k + 1] : z
                    F1_mag = abs(F1_bot) + abs(F1_top)
                    Fgm_mag = abs(F1_bot + F_bot) + abs(F1_top + F_top)
                    ifelse(Fgm_mag > z, Fgm_mag / max(Fgm_mag + F1_mag, ε), z)
                else
                    z
                end
                xL_km =
                    has_psi_shift ? (x0_fv[km] - w_psi * psi_fv[km]) : x0_fv[km]
                xL_k =
                    has_psi_shift ? (x0_fv[k] - w_psi * psi_fv[k]) : x0_fv[k]
                xL_kp =
                    has_psi_shift ? (x0_fv[kp] - w_psi * psi_fv[kp]) : x0_fv[kp]

                x_max = max(xL_km, xL_k, xL_kp)
                x_min = min(xL_km, xL_k, xL_kp)

                c_bot = if k > 1 && F_bot != z
                    d_b = ifelse(F_bot >= z, k - 1, k)
                    Δt * abs(F_bot) / max(ᶜJ_fv[d_b] * ρa0_new_fv[d_b], ε)
                else
                    z
                end
                c_top = if k < nz && F_top != z
                    d_t = ifelse(F_top >= z, k, k + 1)
                    Δt * abs(F_top) / max(ᶜJ_fv[d_t] * ρa0_new_fv[d_t], ε)
                else
                    z
                end
                if max(c_bot, c_top) <= o
                    if has_psi_shift
                        omw = o - w_psi
                        x0_km =
                            omw * x0_unshifted_in_fv[km] + w_psi * x0_in_fv[km]
                        x0_k =
                            omw * x0_unshifted_in_fv[k] + w_psi * x0_in_fv[k]
                        x0_kp =
                            omw * x0_unshifted_in_fv[kp] + w_psi * x0_in_fv[kp]
                    else
                        x0_km = x0_in_fv[km]
                        x0_k = x0_in_fv[k]
                        x0_kp = x0_in_fv[kp]
                    end
                    x_max = max(x_max, x0_km, x0_k, x0_kp)
                    x_min = min(x_min, x0_km, x0_k, x0_kp)
                end
                if limit_pos
                    x_min = max(x_min, z)
                end

                M_k = ᶜJ_fv[k] * max(z, ρa0_new_fv[k])
                Q_plus = M_k * max(z, x_max - xL_k)
                Q_minus = M_k * max(z, xL_k - x_min)

                A_bot = k > 1 ? A_raw_fv[k] : z
                A_top = k < nz ? A_raw_fv[k + 1] : z
                P_plus = Δt * (max(z, A_bot) - min(z, A_top))
                P_minus = Δt * (max(z, A_top) - min(z, A_bot))

                R_plus_fv[k] = zalesak_ratio(P_plus, Q_plus)
                R_minus_fv[k] = zalesak_ratio(P_minus, Q_minus)
            end
            for f in 2:nz
                A_f = A_raw_fv[f]
                if A_f == z
                    A_out_fv[f] = z
                else
                    α_f = ifelse(
                        A_f >= z,
                        min(R_minus_fv[f - 1], R_plus_fv[f]),
                        min(R_plus_fv[f - 1], R_minus_fv[f]),
                    )
                    A_out_fv[f] = α_f * A_f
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
            ρχ_new_k = ifelse(ρχ_k < zero(FT), zero(FT), ρχ_k * scale)
            ρχ_fv[k] = ρχ_new_k
            if ρa1_fv[k] > ε_num
                χ1_fv[k] = min(max(zero(FT), χ1_fv[k]), ρχ_new_k / ρa1_fv[k])
            end
        end
    end
    return nothing
end

# Commit the environment FCT flux correction `A0_fv` onto `ρχ_fv` and
# conservatively redistribute any trace negative mass across positive cells
# while bounding `ρa¹ χ¹ ≤ ρχ`; no repair when `ρχ ≥ 0` everywhere.
@inline function _commit_fct_and_repair_nonneg!(
    ρχ_fv,
    χ1_fv,
    A0_fv,
    ρa1_fv,
    ᶜJ_fv,
    Δt,
    nz::Int,
)
    FT = eltype(ρχ_fv)
    z = zero(FT)
    deficit = z
    pos_mass = z
    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        ρχ_k = ρχ_fv[k] - (Δt / J_k) * (A0_fv[k + 1] - A0_fv[k])
        ρχ_fv[k] = ρχ_k
        m_k = J_k * ρχ_k
        deficit += ifelse(m_k < z, -m_k, z)
        pos_mass += ifelse(m_k < z, z, m_k)
    end
    _apply_nonneg_repair_col!(ρχ_fv, χ1_fv, ρa1_fv, deficit, pos_mass, nz)
    return nothing
end

# Clamp a nonnegative updraft scalar `χ1` so `ρa1 χ1 ≤ ρχ` when `ρχ ≥ 0` and
# `ρa1 > ϵ_numerics(FT)`.
@inline function _entry_updraft_clamp(χ1::FT, ρχ::FT, ρa1::FT) where {FT}
    χ1_raw = max(zero(FT), χ1)
    return ifelse(
        (ρχ >= zero(FT)) & (ρa1 > ϵ_numerics(FT)),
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
    ρa1_harm = ifelse(
        (ρa1_lo > ε_num) & (ρa1_hi > ε_num),
        FT(2) * ρa1_lo * (ρa1_hi / (ρa1_lo + ρa1_hi)),
        zero(FT),
    )
    return vertical_face_conductance(ᶠlg_f, updraft_kh_factor * ρa1_harm * K_h_f)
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
                vertical_face_conductance(ᶠlg_fv[f], ρa0_f * ᶠK_h_fv[f])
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

# Predicate identifying a draft-free cell (`m1_in + Δt (F1_in + J E_sfc) ≤ ε² J ρ`)
# where the mass-flux draft scalar row falls back to velocity form to stay
# well-conditioned. Shared by `_edmf_updraft_matrix_row` and `_edmf_updraft_rhs!`.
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

# Masses of cell `k` in the mass-flux updraft scalar row: the entry and the
# updated updraft mass `m1_in_k = J ρa¹_in` and `m1_new_k = J ρa¹_new`, the
# surface mass source `m_sfc_k = J E_sfc` (cell 1 only), and whether the cell
# is draft-free (`_updraft_cell_is_empty`).
Base.@propagate_inbounds @inline function _updraft_row_masses(
    F1_fv,
    J_k,
    ρ_k,
    ρa1_in_k,
    ρa1_new_k,
    E_sfc,
    Δt,
    k::Int,
    nz::Int,
)
    z = zero(Δt)
    F_in_bot = k > 1 ? max(z, F1_fv[k]) : z
    F_in_top = k < nz ? max(z, -F1_fv[k + 1]) : z
    m1_in_k = J_k * ρa1_in_k
    m1_new_k = J_k * ρa1_new_k
    m_sfc_k = J_k * (k == 1 ? E_sfc : z)
    is_empty = _updraft_cell_is_empty(
        m1_in_k, F_in_bot, F_in_top, m_sfc_k, J_k, ρ_k, Δt,
    )
    return (m1_in_k, m1_new_k, m_sfc_k, is_empty)
end

# Surface term of the mass form of the updraft scalar right-hand side in cell
# `k`: the surface mass source carries `χ_buoyant` when `apply_sfc` and the
# environment value `χ0_k` otherwise, and the surface flux `JF_sfc` enters with
# the updraft area fraction `a1_sfc` of cell 1.
@inline _updraft_rhs_sfc_mass(
    k::Int,
    apply_sfc::Bool,
    m_sfc_k,
    χ_buoyant,
    χ0_k,
    a1_sfc,
    JF_sfc,
    Δt,
) =
    k == 1 ?
    Δt * (
        m_sfc_k * (apply_sfc ? χ_buoyant : χ0_k) +
        (apply_sfc ? a1_sfc * JF_sfc : zero(Δt))
    ) : zero(Δt)

# Row `(d_k, u_k, l_k)` of the mass-flux updraft scalar tridiagonal matrix,
# obtained by subtracting `χ¹_new * (discrete ρa¹ continuity)` from the
# conservative draft scalar equation. Falls back to velocity form on empty
# cells where `_updraft_cell_is_empty` holds.
Base.@propagate_inbounds @inline function _edmf_updraft_matrix_row(
    F1_fv,
    V1_fv,
    G1_fv,
    ε_k,
    J_k,
    inv_J_k,
    ρ_k,
    ρa1_in_k,
    ρa1_new_k,
    E_sfc_k,
    r_sfc_vel_k,
    r_rel_k,
    Δt,
    k::Int,
    nz::Int,
    apply_diff::Bool,
    upw_mode::Val,
)
    FT = typeof(Δt)
    z = zero(FT)
    F_bot = k > 1 ? F1_fv[k] : z
    F_top = k < nz ? F1_fv[k + 1] : z
    F_in_bot = max(z, F_bot)
    F_in_top = max(z, -F_top)
    m1_in_k = J_k * ρa1_in_k
    m1_new_k = J_k * ρa1_new_k
    m_sfc_k = J_k * E_sfc_k

    if _updraft_cell_is_empty(
        m1_in_k, F_in_bot, F_in_top, m_sfc_k, J_k, ρ_k, Δt,
    )
        adv_top = k < nz ? -min(z, V1_fv[k + 1]) * inv_J_k : z
        adv_bot = k > 1 ? max(z, V1_fv[k]) * inv_J_k : z
        d_u = one(FT) + Δt * (adv_top + adv_bot + ε_k + r_sfc_vel_k + r_rel_k)
        u_u = -Δt * adv_top
        l_u = -Δt * adv_bot
        if upw_mode === Val(Int8(0))
            v_top = k < nz ? FT(0.5) * V1_fv[k + 1] * inv_J_k : z
            v_bot = k > 1 ? FT(0.5) * V1_fv[k] * inv_J_k : z
            d_c =
                one(FT) +
                Δt * ((v_bot - v_top) + ε_k + r_sfc_vel_k + r_rel_k)
            use_centered = d_c >= FT(0.1)
            return (
                ifelse(use_centered, d_c, d_u),
                ifelse(use_centered, Δt * v_top, u_u),
                ifelse(use_centered, -Δt * v_bot, l_u),
            )
        end
        return (d_u, u_u, l_u)
    end

    g1_top = (apply_diff && k < nz) ? G1_fv[k + 1] : z
    g1_bot = (apply_diff && k > 1) ? G1_fv[k] : z
    m_local = m1_new_k * (ε_k + r_rel_k) + m_sfc_k
    d_u = m1_in_k + Δt * (F_in_bot + F_in_top + m_local + g1_top + g1_bot)
    u_u = -Δt * (F_in_top + g1_top)
    l_u = -Δt * (F_in_bot + g1_bot)
    if upw_mode === Val(Int8(0))
        d_c =
            m1_in_k +
            Δt * (FT(0.5) * (F_bot - F_top) + m_local + g1_top + g1_bot)
        use_centered = d_c >= FT(0.1) * d_u
        return (
            ifelse(use_centered, d_c, d_u),
            ifelse(use_centered, Δt * (FT(0.5) * F_top - g1_top), u_u),
            ifelse(use_centered, -Δt * (FT(0.5) * F_bot + g1_bot), l_u),
        )
    end
    return (d_u, u_u, l_u)
end

# The scalar solves of one column share a context `ctx`, a `NamedTuple` of the
# quantities that do not depend on the scalar:
#
#   - `ᶜρ_fv`, `ρa1_in`, `ρa0_in`, `ᶜρa1_fv`, `ρa0_new`: density and the entry
#     and updated area densities of the updraft and the environment
#   - `F1_fv`, `V1_fv`: draft mass flux and contravariant draft volume flux
#   - `ε_tot_fv`: total entrainment rate
#   - `JF1_gm_fv`, `JF0_gm_fv`: two-stream grid-mean mass fluxes
#   - `G1_fv`, `G0_fv`: updraft and environment face conductances
#   - `ᶜJ_fv`, `E_sfc`, `Δt`, `nz`: cell volumes, surface mass-flux source,
#     (sub)step, and number of levels
#   - `χ1_in`, `χ0_in`: entry updraft and environment values of the scalar
#     being solved
#   - `wk`: work buffers (`Φ1`, `r1`, `r0`, `x0`)
#   - `factored_u`, `factored_e`: factored updraft and environment matrices,
#     each as `(inv_piv, lower, upper)`
#   - `upw_mode`, `gm_order`: `Val`s of the upwinding codes
#
# It holds thread-local buffers, so every function that receives it is
# `@inline`: the context then never materializes, which keeps the buffers off
# the heap on CPUs and the kernels compilable on GPUs.

# Assemble the mass-flux advective-diffusive updraft tridiagonal matrix
# (without phase relaxation) into `ctx.factored_u` and factor it in place with
# `band_matrix_factor!`, which overwrites the diagonal in `inv_piv` with the
# inverse pivots. Scalars that share `(apply_diff, apply_sfc, r_sfc_vel_1)`
# solve with `_solve_edmf_updraft_var_factored!`.
@inline function _factor_edmf_updraft_matrix!(
    ctx,
    apply_diff::Bool,
    apply_sfc::Bool,
    r_sfc_vel_1,
)
    (;
        F1_fv,
        V1_fv,
        G1_fv,
        ε_tot_fv,
        ᶜρ_fv,
        ρa1_in,
        ᶜρa1_fv,
        ᶜJ_fv,
        E_sfc,
        Δt,
        nz,
        upw_mode,
    ) = ctx
    FT = typeof(Δt)
    z = zero(FT)
    inv_piv_fv, lower_fv, upper_fv = ctx.factored_u
    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        E_sfc_k = k == 1 ? E_sfc : z
        r_sfc_k = (k == 1 && apply_sfc) ? r_sfc_vel_1 : z
        d_k, u_k, l_k = _edmf_updraft_matrix_row(
            F1_fv,
            V1_fv,
            G1_fv,
            ε_tot_fv[k],
            J_k,
            inv(J_k),
            ᶜρ_fv[k],
            ρa1_in[k],
            ᶜρa1_fv[k],
            E_sfc_k,
            r_sfc_k,
            z,
            Δt,
            k,
            nz,
            apply_diff,
            upw_mode,
        )
        inv_piv_fv[k] = d_k
        lower_fv[k] = l_k
        upper_fv[k] = u_k
    end
    band_matrix_factor!(
        MatrixFields.TridiagonalMatrixRow,
        inv_piv_fv,
        lower_fv,
        inv_piv_fv,
        upper_fv,
        nz,
    )
    return nothing
end

# Right-hand side `rhs1_fv` of the mass-flux updraft scalar solve (with
# velocity-form fallback on empty cells matching `_edmf_updraft_matrix_row`)
# and optional relaxation source `r_relax q_eq` when `has_relax`.
@inline function _edmf_updraft_rhs!(
    rhs1_fv,
    χ1_in_fv,
    χ0_in_fv,
    extra_src1_fv,
    F1_fv,
    ε_tot_fv,
    ᶜρ_fv,
    ρa1_in_fv,
    ρa1_new_fv,
    ᶜJ_fv,
    Δt,
    nz::Int,
    opts,
    sfc,
    E_sfc,
    has_relax::Bool = false,
    r_relax_fv = extra_src1_fv,
    q_eq_fv = extra_src1_fv,
)
    FT = typeof(Δt)
    z = zero(FT)
    (; apply_sfc, has_extra_src1, limit_pos) = opts
    (; JF_sfc, r_sfc_1, ρ1_1, χ_buoyant) = sfc
    ε = eps(FT)
    ρ1_1_safe = max(ρ1_1, ε)
    @inbounds begin
        sfc_vel_1 =
            apply_sfc ?
            Δt * (r_sfc_1 * χ_buoyant + JF_sfc * inv(ᶜJ_fv[1]) / ρ1_1_safe) : z
        a1_sfc = ρa1_new_fv[1] / ρ1_1_safe
        for k in 1:nz
            m1_in_k, m1_new_k, m_sfc_k, is_empty = _updraft_row_masses(
                F1_fv,
                ᶜJ_fv[k],
                ᶜρ_fv[k],
                ρa1_in_fv[k],
                ρa1_new_fv[k],
                E_sfc,
                Δt,
                k,
                nz,
            )
            extra_k =
                (has_extra_src1 ? extra_src1_fv[k] : z) +
                (has_relax ? r_relax_fv[k] * q_eq_fv[k] : z)
            χ1_o = limit_pos ? max(z, χ1_in_fv[k]) : χ1_in_fv[k]
            χ0_o = limit_pos ? max(z, χ0_in_fv[k]) : χ0_in_fv[k]
            rhs_k = if is_empty
                sfc_k = (k == 1 && apply_sfc) ? sfc_vel_1 : z
                χ1_o + Δt * (ε_tot_fv[k] * χ0_o + extra_k) + sfc_k
            else
                m1_in_k * χ1_o +
                Δt * m1_new_k * (ε_tot_fv[k] * χ0_o + extra_k) +
                _updraft_rhs_sfc_mass(
                    k, apply_sfc, m_sfc_k, χ_buoyant, χ0_o, a1_sfc, JF_sfc, Δt,
                )
            end
            rhs1_fv[k] = limit_pos ? max(z, rhs_k) : rhs_k
        end
    end
    return nothing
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

# Solve the updraft scalar equation for the entry values `ctx.χ1_in` and
# `ctx.χ0_in` with the matrix `ctx.factored_u` of
# `_factor_edmf_updraft_matrix!`, assembling the right-hand side in `ctx.wk.r1`.
@inline function _solve_edmf_updraft_var_factored!(
    x1_out_fv,
    extra_src1_fv,
    ctx,
    opts,
    sfc,
)
    (; ε_tot_fv, ᶜρ_fv, ρa1_in, ᶜρa1_fv, ᶜJ_fv, E_sfc, Δt, nz) = ctx
    rhs1_fv = ctx.wk.r1
    _edmf_updraft_rhs!(
        rhs1_fv,
        ctx.χ1_in,
        ctx.χ0_in,
        extra_src1_fv,
        ctx.F1_fv,
        ε_tot_fv,
        ᶜρ_fv,
        ρa1_in,
        ᶜρa1_fv,
        ᶜJ_fv,
        Δt,
        nz,
        opts,
        sfc,
        E_sfc,
    )
    inv_piv_fv, lower_fv, upper_fv = ctx.factored_u
    band_matrix_solve_factored!(
        MatrixFields.TridiagonalMatrixRow,
        x1_out_fv,
        rhs1_fv,
        inv_piv_fv,
        lower_fv,
        upper_fv,
        nz,
    )
    return nothing
end

# Assemble the conservative environment tridiagonal matrix into
# `ctx.factored_e` and factor it in place with `band_matrix_factor!`, for the
# scalars that share `(G0_eff_fv, apply_diff)` in
# `_solve_and_commit_edmf_gm_var!`.
@inline function _factor_edmf_env_matrix!(ctx, G0_eff_fv, apply_diff::Bool)
    (; ρa0_new, JF0_gm_fv, ᶜJ_fv, Δt, nz) = ctx
    FT = typeof(Δt)
    inv_piv_fv, lower_fv, upper_fv = ctx.factored_e
    @inbounds begin
        F0_bot = JF0_gm_fv[1]
        G0_bot = zero(FT)
        for k in 1:nz
            F0_top = JF0_gm_fv[k + 1]
            G0_top = (apply_diff && k < nz) ? G0_eff_fv[k + 1] : zero(FT)
            d_k, u_k, l_k = _edmf_env_matrix_row(
                ᶜJ_fv[k], ρa0_new[k], F0_bot, F0_top, G0_bot, G0_top, Δt,
            )
            inv_piv_fv[k] = d_k
            lower_fv[k] = l_k
            upper_fv[k] = u_k
            F0_bot = F0_top
            G0_bot = G0_top
        end
    end
    band_matrix_factor!(
        MatrixFields.TridiagonalMatrixRow,
        inv_piv_fv,
        lower_fv,
        inv_piv_fv,
        upper_fv,
        nz,
    )
    return nothing
end

# Mass-flux advective-diffusive updraft solve for `χ¹_new` with local phase
# relaxation `(r_relax_fv, q_eq_fv)` on the tridiagonal diagonal, leaving
# `ctx.factored_u` intact. Reads entry values from `ctx.χ1_in` and `ctx.χ0_in`.
@inline function _solve_edmf_updraft_var_relax!(
    x1_out_fv,
    ctx,
    apply_diff::Bool,
    r_relax_fv,
    q_eq_fv,
)
    (;
        F1_fv,
        V1_fv,
        G1_fv,
        ε_tot_fv,
        ᶜρ_fv,
        ρa1_in,
        ᶜρa1_fv,
        ᶜJ_fv,
        χ1_in,
        χ0_in,
        E_sfc,
        Δt,
        nz,
        upw_mode,
    ) = ctx
    upper1_fv = ctx.wk.upper1
    rhs1_fv = ctx.wk.r1
    FT = typeof(Δt)
    z = zero(FT)
    _edmf_updraft_rhs!(
        rhs1_fv,
        χ1_in,
        χ0_in,
        χ1_in,
        F1_fv,
        ε_tot_fv,
        ᶜρ_fv,
        ρa1_in,
        ᶜρa1_fv,
        ᶜJ_fv,
        Δt,
        nz,
        (; apply_sfc = false, has_extra_src1 = false, limit_pos = true),
        _no_surface_source(FT),
        E_sfc,
        true,
        r_relax_fv,
        q_eq_fv,
    )
    @inbounds begin
        u_prev = z
        r_prev = z
        for k in 1:nz
            J_k = ᶜJ_fv[k]
            d_k, u_k, l_k = _edmf_updraft_matrix_row(
                F1_fv,
                V1_fv,
                G1_fv,
                ε_tot_fv[k],
                J_k,
                inv(J_k),
                ᶜρ_fv[k],
                ρa1_in[k],
                ᶜρa1_fv[k],
                k == 1 ? E_sfc : z,
                z,
                r_relax_fv[k],
                Δt,
                k,
                nz,
                apply_diff,
                upw_mode,
            )
            w, u_prev = thomas_pivot(d_k, u_k, l_k, u_prev)
            r_prev = (rhs1_fv[k] - l_k * r_prev) * w
            if k < nz
                upper1_fv[k] = u_prev
                rhs1_fv[k] = r_prev
            end
        end
        x_next = r_prev
        x1_out_fv[nz] = x_next
        for k′ in 1:(nz - 1)
            k = nz - k′
            x_next = rhs1_fv[k] - upper1_fv[k] * x_next
            x1_out_fv[k] = x_next
        end
    end
    return nothing
end

# Temperatures `(T_dep_max, T_vap_nuc)` of `CMNe.INP_limiter`: above
# `T_dep_max`, cloud ice does not form by deposition, and above `T_vap_nuc`, it
# forms only in the presence of cloud liquid. Both are the freezing temperature
# for formation options without these limits, as in the defaults of
# `CMNe.INP_limiter`.
@inline function _ice_dep_limits(
    opt::CMP.TemperatureDependentIceNumber,
    mp::CMP.Microphysics1MParams,
    tps,
)
    fit = CMP.process_params(mp, opt)
    return (fit.T_dep_max, fit.T_vap_nuc)
end
@inline function _ice_dep_limits(_, _, tps)
    T_freeze = TD.Parameters.T_freeze(tps)
    return (T_freeze, T_freeze)
end

# Temperature of homogeneous freezing, below which cloud liquid does not form;
# `-Inf` for formation options without it.
@inline _liq_hom_temp(
    opt::CMP.CloudLiquidFormation,
    mp::CMP.Microphysics1MParams,
    ::Type{FT},
) where {FT} = CMP.process_params(mp, opt).T_hom
@inline _liq_hom_temp(_, _, ::Type{FT}) where {FT} = FT(-Inf)

# Rate per unit vapor excess [1/s] of a cloud condensate that relaxes toward
# saturation with the timescale `τ` and the latent-heat factor `Γ_cm`. It is
# zero for an infinite timescale and where the scheme gives no source `S` for
# an excess `δ` beyond the round-off tolerance `tol`.
@inline function _cloud_relax_coeff(S, τ, Γ_cm, δ, tol)
    FT = typeof(S)
    τ_c = clamp(τ, eps(FT), floatmax(FT))
    c = ifelse(τ < floatmax(FT), one(FT) / (τ_c * Γ_cm), zero(FT))
    off = (S == zero(FT)) & (abs(δ) > tol)
    return ifelse(off, zero(FT), c)
end

# 1-moment updraft cloud phase-relaxation coefficients `(r_relax, q_eq)` at
# the transported updraft state, following the relaxation model of
# `CloudMicrophysics.MicrophysicsNonEq`: the condensate relaxes at rate `1/τ`
# toward `q* = q + S τ = q + δ / Γ`, with `S` the condensation/evaporation
# (deposition/sublimation) tendency, `δ` the vapor excess, and `Γ` the factor
# of `CMNe.gamma_helper`. At the transported state, `r_relax * (q_eq - q)`
# equals `S`, including its evaporation bound `S ≥ -q/τ`, which `q_eq ≥ 0`
# reproduces. `q_eq` is clamped to `[0, q_avail]` before scaling in the
# updraft step (`edmf_updraft_sweep.jl`).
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
    T_dep_max, T_vap_nuc = _ice_dep_limits(procs.cloud_ice_formation, mp, tps)
    q_min = TD.Parameters.q_min(tps)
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
                # `CMNe.INP_limiter` for a positive tendency.
                block_src =
                    (T1_tr > T_dep_max) | ((T1_tr > T_vap_nuc) & (ql_tr <= q_min))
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
            c_raw = ifelse(
                block_src & (δ_tr > zero(FT)),
                zero(FT),
                _cloud_relax_coeff(S_cm, τ_cm, Γ_cm, δ_tr, q_tol),
            )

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
# `ctx.factored_e` is the environment matrix of `_factor_edmf_env_matrix!` for
# `(G0_eff_fv, apply_diff)`.
@inline function _solve_and_commit_edmf_gm_var!(
    ρχ_out_fv,
    x0_save_fv,
    A0_out_fv,
    ρχ_in_fv,
    x1_gm_fv,
    x1_diff_fv,
    x0_in_fv,
    G0_eff_fv,
    jf_extra_fv,
    ctx,
    opts,
    JF_sfc,
    has_storage_offset::Bool = false,
    storage_offset_fv = ρχ_in_fv,
    has_psi_shift::Bool = false,
    psi_fv = ρχ_in_fv,
    x0_unshifted_in_fv = x0_in_fv,
)
    (;
        ᶜρa1_fv,
        ρa0_new,
        JF1_gm_fv,
        JF0_gm_fv,
        G1_fv,
        ᶜJ_fv,
        Δt,
        nz,
        upw_mode,
        gm_order,
    ) = ctx
    Φ1_fv = ctx.wk.Φ1
    rhs0_fv = ctx.wk.r0
    r1_free_fv = ctx.wk.r1
    x0_fv = ctx.wk.x0
    FT = typeof(Δt)
    z = zero(FT)
    (; limit_pos, apply_diff, apply_sfc, has_jf_extra, save_x0) = opts
    @inbounds begin
        Φ1_fv[1] = z
        Φ1_fv[nz + 1] = z
        Φ1_bot = z
        jf_ex_bot = has_jf_extra ? jf_extra_fv[1] : z
        x1_gm_lo = x1_gm_fv[1]
        x1_diff_lo = apply_diff ? x1_diff_fv[1] : z

        for k in 1:nz
            J_k = ᶜJ_fv[k]
            jf_ex_top = has_jf_extra ? jf_extra_fv[k + 1] : z

            x1_gm_hi = k < nz ? x1_gm_fv[k + 1] : z
            x1_diff_hi = (apply_diff && k < nz) ? x1_diff_fv[k + 1] : z
            Φ1_top = if k < nz
                F1_top = JF1_gm_fv[k + 1]
                f_adv1 = if upw_mode === Val(Int8(0))
                    F1_top * FT(0.5) * (x1_gm_lo + x1_gm_hi)
                else
                    max(z, F1_top) * x1_gm_lo + min(z, F1_top) * x1_gm_hi
                end
                f_diff1 =
                    apply_diff ? -G1_fv[k + 1] * (x1_diff_hi - x1_diff_lo) : z
                Φ_f = f_adv1 + f_diff1
                Φ1_fv[k + 1] = Φ_f
                Φ_f
            else
                z
            end

            rhs0_k =
                J_k * (ρχ_in_fv[k] - ᶜρa1_fv[k] * x1_gm_lo) -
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
            rhs0_fv[k] = rhs0_k

            Φ1_bot = Φ1_top
            jf_ex_bot = jf_ex_top
            x1_gm_lo = x1_gm_hi
            x1_diff_lo = x1_diff_hi
        end
    end

    e_inv_piv, e_lower, e_upper = ctx.factored_e
    band_matrix_solve_factored!(
        MatrixFields.TridiagonalMatrixRow,
        x0_fv,
        rhs0_fv,
        e_inv_piv,
        e_lower,
        e_upper,
        nz,
    )

    @inbounds begin
        if save_x0
            for k in 1:nz
                x0_save_fv[k] = x0_fv[k]
            end
        end

        Φ_bot = apply_sfc ? JF_sfc : z
        x0_lo = x0_fv[1]
        for k in 1:nz
            Φ_top = if k < nz
                F0_f = JF0_gm_fv[k + 1]
                x0_hi = x0_fv[k + 1]
                f_adv0 = max(z, F0_f) * x0_lo + min(z, F0_f) * x0_hi
                f_diff0 =
                    apply_diff ? -G0_eff_fv[k + 1] * (x0_hi - x0_lo) : z
                x0_lo = x0_hi
                Φ1_fv[k + 1] +
                f_adv0 +
                f_diff0 +
                (has_jf_extra ? jf_extra_fv[k + 1] : z)
            else
                z
            end
            ρχ_out_fv[k] = ρχ_in_fv[k] - (Δt / ᶜJ_fv[k]) * (Φ_top - Φ_bot)
            Φ_bot = Φ_top
        end
    end

    # `Φ1_fv`, `rhs0_fv`, and `r1_free_fv` are free after the solve and hold
    # `A_raw`, `R_plus`, and `R_minus` for the environment FCT correction.
    _compute_env_fct_corr!(
        A0_out_fv,
        x0_fv,
        x0_in_fv,
        JF0_gm_fv,
        ρa0_new,
        ᶜJ_fv,
        Φ1_fv,
        rhs0_fv,
        r1_free_fv,
        Δt,
        nz,
        limit_pos,
        gm_order,
        has_psi_shift,
        psi_fv,
        JF1_gm_fv,
        x0_unshifted_in_fv,
    )
    return nothing
end

# Solve updraft `χ¹` and conservative grid-mean `ρχ` for one scalar variable
# from the entry values `ctx.χ1_in` and `ctx.χ0_in`, with the updraft and
# environment matrices `ctx.factored_u` and `ctx.factored_e` of
# `_factor_edmf_updraft_matrix!` and `_factor_edmf_env_matrix!`.
@inline function _solve_and_commit_edmf_var!(
    χ1_out_fv,
    ρχ_out_fv,
    x0_save_fv,
    A0_out_fv,
    ρχ_in_fv,
    G0_eff_fv,
    jf_extra_fv,
    ctx,
    opts,
    sfc,
    has_extra_src1::Bool = false,
    extra_src1_fv = ctx.χ1_in,
)
    (; apply_diff, apply_sfc, has_jf_extra, save_x0, limit_pos) = opts
    _solve_edmf_updraft_var_factored!(
        χ1_out_fv,
        extra_src1_fv,
        ctx,
        (; apply_sfc, has_extra_src1, limit_pos),
        sfc,
    )
    _solve_and_commit_edmf_gm_var!(
        ρχ_out_fv,
        x0_save_fv,
        A0_out_fv,
        ρχ_in_fv,
        χ1_out_fv,
        χ1_out_fv,
        ctx.χ0_in,
        G0_eff_fv,
        jf_extra_fv,
        ctx,
        (; limit_pos, apply_diff, apply_sfc, has_jf_extra, save_x0),
        sfc.JF_sfc,
    )
    return nothing
end

# Write the clamped entry updraft value and the diagnostic environment value
# of a species (`_entry_updraft_env`) into `ctx.χ1_in` and `ctx.χ0_in`, and
# return whether the species is nonzero anywhere in the column.
@inline function _edmf_species_entry!(ᶜχ1_fv, ᶜρχ_fv, ctx)
    (; χ1_in, χ0_in, ρa1_in, ρa0_in, nz) = ctx
    FT = eltype(χ1_in)
    has_in = false
    @inbounds for k in 1:nz
        ρχ_k = ᶜρχ_fv[k]
        χ1_k = ᶜχ1_fv[k]
        χ1_p, χ0_p = _entry_updraft_env(χ1_k, ρχ_k, ρa1_in[k], ρa0_in[k])
        χ1_in[k] = χ1_p
        χ0_in[k] = χ0_p
        has_in |= (ρχ_k != zero(FT)) | (χ1_k > zero(FT))
    end
    return has_in
end

# Two-stream solve (`_solve_and_commit_edmf_var!`) of a nonnegative species
# without surface fluxes, from the entry values that `_edmf_species_entry!`
# left in `ctx` and the matrices in `ctx.factored_u` and `ctx.factored_e`.
# Updates `ᶜχ1_fv` and `ᶜρχ_fv` and writes the environment flux correction into
# `A0_fv`. The extra face flux `jf_extra_fv` enters when `has_jf_extra`; its
# default stands in for it and stays unread.
@inline function _solve_edmf_passive_species!(
    ᶜχ1_fv,
    ᶜρχ_fv,
    A0_fv,
    ctx,
    apply_diff::Bool,
    has_jf_extra::Bool = false,
    G0_eff_fv = ctx.G0_fv,
    jf_extra_fv = ctx.G0_fv,
)
    _solve_and_commit_edmf_var!(
        ᶜχ1_fv,
        ᶜρχ_fv,
        ctx.χ1_in,
        A0_fv,
        ᶜρχ_fv,
        G0_eff_fv,
        jf_extra_fv,
        ctx,
        (;
            apply_diff,
            apply_sfc = false,
            has_jf_extra,
            save_x0 = false,
            limit_pos = true,
        ),
        _no_surface_source(typeof(ctx.Δt)),
    )
    return nothing
end

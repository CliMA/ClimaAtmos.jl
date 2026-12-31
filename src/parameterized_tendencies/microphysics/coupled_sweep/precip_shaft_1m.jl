# ============================================================================
# Protected convective precipitation shafts of the 1M EDMFX sweep
# ============================================================================
#
# Rain and snow of a cloudy updraft cell fall out laterally into a rain and a
# snow shaft that descend through the convective cloud next to the updraft,
# shielded from the environment microphysics. The shaft masses
# `Y.c.shaft_ρq_rai` and `Y.c.shaft_ρq_sno` [kg/m³] are parts of the grid-mean
# rain and snow `Y.c.ρq_rai` and `Y.c.ρq_sno`; as support vanishes, shaft mass
# and inflow return continuously to the environment.
#
# The shaft quantities are vectors in the species order `(lcl, icl, rai, sno)`
# of the sweep, with zero cloud liquid and cloud ice.

# Vector in the species order of the sweep with rain `q_rai` and snow `q_sno`.
@inline precip_vector(q_rai::FT, q_sno::FT) where {FT} =
    SA.SVector{4, FT}(zero(FT), zero(FT), q_rai, q_sno)

# Cubic Hermite step `3 t² − 2 t³` with `t = clamp((x − x_0) / Δx, 0, 1)`: `0`
# for `x ≤ x_0`, `1` for `x ≥ x_0 + Δx`.
@inline function smooth_onset(x)
    t = clamp(x, zero(x), one(x))
    return t * t * (3 - 2 * t)
end
@inline smooth_onset(x, x_0, Δx) = smooth_onset((x - x_0) / Δx)

# Unresolved fraction `1 / (1 + (D / Δ_eff)²)` of a plume of diameter `D` [m]
# at filter scale `Δ_eff` [m] (`1` for `Δ_eff = Inf` or `Δ_eff ≫ D`, `1/2` at
# `Δ_eff = D`).
@inline shaft_unresolved_fraction(D, Δ_eff) = one(D) / (one(D) + (D / Δ_eff)^2)

@inline condensate_internal_energy(::TD.Liquid, tps, T) =
    TD.internal_energy_liquid(tps, T)
@inline condensate_internal_energy(::TD.Ice, tps, T) =
    TD.internal_energy_ice(tps, T)

# Isochoric saturation vapor demand over `phase` (`TD.Liquid()` or `TD.Ice()`)
# of air at `(T, ρ, q_v, c_v)`: the mass per unit air mass that saturates the
# air as phase change cools it at constant density. Air at or above saturation
# has no demand and skips `∂q_vap_sat_∂T`, which overflows in tenuous air.
@inline function isochoric_vapor_demand(tps, phase, T, ρ, q_v, c_v)
    q_sat = TD.q_vap_saturation(tps, T, ρ, phase)
    deficit = max(zero(q_v), q_sat - q_v)
    Δe =
        TD.internal_energy_vapor(tps, T) -
        condensate_internal_energy(phase, tps, T)
    # `iszero` lets a `NaN` deficit through to `Δq_max`.
    iszero(deficit) && return (; q_sat, deficit, Δe, Δq_max = deficit)
    ∂q_sat_∂T = TD.∂q_vap_sat_∂T(tps, T, ρ, phase)
    Δq_max = deficit / (1 + Δe * ∂q_sat_∂T / c_v)
    return (; q_sat, deficit, Δe, Δq_max)
end

# Lower-envelope saturation reference `q_σ = min(q_sat,liq, q_sat,ice)` [kg/kg]
# at `(T, ρ)`. Throws on nonfinite or nonpositive `T`, `ρ`, or `q_σ`.
@inline function shaft_saturation_reference(tps, T, ρ)
    (isfinite(T) & isfinite(ρ) & (T > zero(T)) & (ρ > zero(ρ))) || error(
        "Invalid active updraft thermodynamic state in shaft cloud support",
    )
    q_sat_liq = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
    q_sat_ice = TD.q_vap_saturation(tps, T, ρ, TD.Ice())
    q_σ = min(q_sat_liq, q_sat_ice)
    (isfinite(q_σ) & (q_σ > zero(q_σ))) ||
        error("Invalid saturation reference in shaft cloud support")
    return q_σ
end

# Smooth moisture evidence in `[0, 1]` for condensate `q_x` and vapor `q_v`
# relative to `q_σ` [kg/kg] with dimensionless widths `η_q` and `η_h`.
@inline function shaft_moisture_evidence(q_x, q_v, q_σ, η_q, η_h)
    z = zero(q_σ)
    fmin = floatmin(typeof(q_σ))
    c_x = smooth_onset(max(z, q_x), z, max(η_q * q_σ, fmin))
    c_h = smooth_onset(q_v, (one(q_σ) - η_h) * q_σ, max(η_h * q_σ, fmin))
    return c_x * c_h
end

# Return `true` when finite `v == 0` hits the degenerate zero-speed regime:
# `FixedTerminalVelocity` throws, `Chen2022TerminalVelocity` clamps sums to
# zero at any loading, and other laws allow `ρq ≤ ρ * cbrt(fmin)`.
@inline function shaft_trace_zero_speed_triggered(mode, ρ, ρq, v, fmin)
    (isfinite(v) && iszero(v)) || return false
    mode isa FixedTerminalVelocity && return false
    mode isa Chen2022TerminalVelocity && return true
    return ρq <= ρ * cbrt(fmin)
end

# Dimensionless convective cloud support `b ∈ [0, 1]` combining cloud
# condensate `q_c = q_lcl + q_icl` and nonnegative snow `q_s`.
@inline function shaft_cloud_support(tps, T1, ρ1, q_c, q_s, q_v, η_q, η_h)
    (isfinite(q_c) & isfinite(q_s) & isfinite(q_v)) ||
        error("Nonfinite updraft water in shaft cloud support")
    q_σ = shaft_saturation_reference(tps, T1, ρ1)
    return shaft_moisture_evidence(q_c + max(zero(q_s), q_s), q_v, q_σ, η_q, η_h)
end

# Diluted liquid-cloud rain-shaft support `b_r = C(q_lcl¹) S(a / (a + d))` with
# `a = R q_lcl¹`, `d = τ_r σ D_env`, `σ = √(2 max(ρtke / ρ_grid, 0) / 3)`, and
# `D_env` from `isochoric_vapor_demand`. Shares `τ_r = τ_sh`.
@inline function shaft_rain_diluted_support(
    tps, T1, ρ1, q_lcl, q_v1, T0, ρ0, q_v0, c_v0, ρtke, ρ_grid, R, τ_r, η_q,
    η_h,
)
    (
        isfinite(T1) & isfinite(ρ1) & (T1 > zero(T1)) & (ρ1 > zero(ρ1)) &
        isfinite(q_lcl) & isfinite(q_v1) &
        isfinite(T0) & isfinite(ρ0) & (T0 > zero(T0)) & (ρ0 > zero(ρ0)) &
        isfinite(q_v0) & isfinite(c_v0) & (c_v0 > zero(c_v0)) &
        isfinite(ρtke) & isfinite(ρ_grid) & (ρ_grid > zero(ρ_grid)) &
        isfinite(R) & isfinite(τ_r) & (τ_r >= zero(τ_r))
    ) || error("Invalid state in shaft rain diluted support")
    FT = typeof(q_lcl)
    z = zero(FT)
    (q_lcl > z && R > z) || return z
    q_σ = shaft_saturation_reference(tps, T1, ρ1)
    c_lcl = shaft_moisture_evidence(q_lcl, q_v1, q_σ, η_q, η_h)
    (c_lcl > z && τ_r > z) || return c_lcl
    e = ρtke / ρ_grid
    e > z || return c_lcl
    D_env = isochoric_vapor_demand(tps, TD.Liquid(), T0, ρ0, q_v0, c_v0).Δq_max
    D_env > z || return c_lcl
    σ = sqrt((2 * e) / 3)
    a = R * q_lcl
    d = τ_r * σ * D_env
    den = a + d
    return den > z ? c_lcl * smooth_onset(a / den) : c_lcl
end

"""
    connected_snow_supply_coherence!(χ, J, G, b, n)

Set `χ[k] = S(J[k] / max(J[k], J⁻[k], G[k]))` in `[0, 1]` for `k ≤ n`, where
`J[k] = m_k max(w¹_k − w⁰_k, 0) q_{s,k}` is the upward snow flux,
`G[k] = m_k q_{s,k} v_{s,k}` is the gravitational snow-fall reference, and
`J⁻[k] = max_{j < k} J[j] min_{j ≤ m < k} b[m]` is the strict connected
predecessor peak excluding recipient `k` (so `b[k] χ[k]` is nondecreasing in
`b[k]` at fixed supply). `χ` may alias `G`.
"""
@inline function connected_snow_supply_coherence!(χ, J, G, b, n)
    FT = eltype(χ)
    z = zero(FT)
    o = one(FT)
    @inbounds for k in 1:n
        J_k = J[k]
        G_k = G[k]
        if !(J_k > z)
            χ[k] = z
            continue
        end
        b_min = o
        J_prev = z
        j = k - 1
        while (j >= 1) && (b_min > z)
            b_min = min(b_min, b[j])
            J_prev = max(J_prev, J[j] * b_min)
            j -= 1
        end
        denom = max(J_k, max(J_prev, G_k))
        χ[k] = denom > z ? smooth_onset(J_k / denom) : z
    end
    return χ
end

"""
    connected_cloud_depth!(H, b, Δz, n)

Set `H[k] = Σ_j Δz[j] min_{m between k and j} b[m]` for `k ≤ n`: the depth of
the layers `j` of thickness `Δz[j]` that connect to layer `k`, each weighted by
the smallest support `b ∈ [0, 1]` between the two. A layer without support
(`b[k] = 0`) has `H[k] = 0` and disconnects the layers on its two sides.

The sums of layer `k` run downward and upward from it to the nearest layer
without support, so the work of a column is the sum of the squared layer
counts of its clouds.
"""
@inline function connected_cloud_depth!(H, b, Δz, n)
    z = zero(eltype(H))
    @inbounds for k in 1:n
        H_k = b[k] * Δz[k]
        b_min = b[k]
        j = k - 1
        while (j >= 1) && (b_min > z)
            b_min = min(b_min, b[j])
            H_k += b_min * Δz[j]
            j -= 1
        end
        b_min = b[k]
        j = k + 1
        while (j <= n) && (b_min > z)
            b_min = min(b_min, b[j])
            H_k += b_min * Δz[j]
            j += 1
        end
        H[k] = H_k
    end
    return H
end

# Populate `b_col` (cloud support), `χ_col` (clipped snow-supply coherence),
# `b_rai_col` (diluted liquid-cloud rain-shaft support), and `H_col` (connected
# cloud depth) from the projected updraft entry state. `J_col` is scratch.
# `PrognosticEDMFX` always stores `Y.c.ρtke` (held fixed for `{N, false}`).
struct ConnectedCloudDepthKernel{TPS, VC, TC, CC, FT}
    tps::TPS
    vc::VC
    turbconv_model::TC
    closure_consts::CC
    τ_rai_sh::FT
    η_q::FT
    η_h::FT
end
Adapt.@adapt_structure ConnectedCloudDepthKernel

@inline function (kernel::ConnectedCloudDepthKernel{TPS, VC, TC, CC, FT})(
    H_col, b_col, χ_col, b_rai_col, J_col, Yc_col, ρ1_col, T1_col, T0_col,
    p_col, u31_col, u0_col, lg_col, flg_col, Δz_col, ρtke_col,
) where {TPS, VC, TC, CC, FT}
    (; tps, vc, turbconv_model, closure_consts, τ_rai_sh, η_q, η_h) = kernel
    sgs1 = Yc_col.sgsʲs.:(1)
    nz = column_length(Yc_col.ρ)
    z = zero(η_q)
    fmin = floatmin(FT)
    z_sfc = @inbounds flg_col[1].coordinates.z
    @inbounds for k in 1:nz
        ρ_k = Yc_col.ρ[k]
        ρa1_k_raw = sgs1.ρa[k]
        sub_m = _sweep_subdomain_masses(ρ_k, ρa1_k_raw, ρ1_col[k])
        if !sub_m.has_updraft
            b_col[k] = J_col[k] = χ_col[k] = b_rai_col[k] = z
            continue
        end
        ρqt_k = Yc_col.ρq_tot[k]
        qt_gs_pos = max(z, ρqt_k)
        ρq_k = SA.SVector(
            Yc_col.ρq_lcl[k],
            Yc_col.ρq_icl[k],
            Yc_col.ρq_rai[k],
            Yc_col.ρq_sno[k],
        )
        ρq_gs_pos = max.(z, ρq_k)
        q1_raw = SA.SVector(
            sgs1.q_lcl[k], sgs1.q_icl[k], sgs1.q_rai[k], sgs1.q_sno[k],
        )
        qt1_0, q1_0 = _sweep_updraft_entry_pools(
            sub_m.ρa1_old, qt_gs_pos, sgs1.q_tot[k], q1_raw, ρq_gs_pos,
        )
        q_c = q1_0[1] + q1_0[2]
        q_s = q1_0[4]
        q_v = max(z, qt1_0 - sum(q1_0))
        lg_k = lg_col[k]
        w1 = _draft_uvw_at_cell(Yc_col.uₕ[k], u31_col, k, lg_k).w
        w0 = Geometry.UVWVector(u0_col[k], lg_k).w
        b_col[k] = shaft_cloud_support(
            tps, T1_col[k], sub_m.ρ1_k, q_c, q_s, q_v, η_q, η_h,
        )
        if q_s > z
            (isfinite(w1) & isfinite(w0)) ||
                error("Nonfinite vertical velocity in shaft coherence gate")
            u_k = max(z, w1 - w0)
            if !(u_k > z) || (
                !(vc.mode_sno isa FixedTerminalVelocity) &&
                (q_s <= cbrt(fmin))
            )
                J_col[k] = χ_col[k] = z
            else
                v_s = _terminal_velocity_1m_snow(vc, sub_m.ρ1_k, q_s)
                if !(isfinite(v_s) & (v_s > z))
                    if shaft_trace_zero_speed_triggered(
                        vc.mode_sno, sub_m.ρ1_k, sub_m.ρ1_k * q_s, v_s, fmin,
                    )
                        J_col[k] = χ_col[k] = z
                    else
                        error(
                            "Invalid snow terminal velocity in shaft coherence gate",
                        )
                    end
                else
                    mq_s = sub_m.ρa1_old * q_s
                    J_col[k] = mq_s * u_k
                    χ_col[k] = mq_s * v_s
                end
            end
        else
            J_col[k] = χ_col[k] = z
        end
        q_lcl = q1_0[1]
        if q_lcl > z
            sgsʲs_k = ((;
                ρa = ρa1_k_raw,
                q_tot = sgs1.q_tot[k],
                q_lcl = q1_raw[1],
                q_icl = q1_raw[2],
                q_rai = q1_raw[3],
                q_sno = q1_raw[4],
            ),)
            ρa⁰_k = ρa⁰(ρ_k, sgsʲs_k, turbconv_model)
            q0_env, qt0_env = _sweep_environment_water_pools(
                sgsʲs_k, turbconv_model, ρ_k, ρa⁰_k, sub_m.ρa1_old,
                sub_m.ρa0_old, ρq_k, ρq_gs_pos, q1_0, ρqt_k, qt_gs_pos, qt1_0,
            )
            T0_k = T0_col[k]
            q0_liq = q0_env[1] + q0_env[3]
            q0_ice = q0_env[2] + q0_env[4]
            ρ0_k = max(
                eps(FT),
                TD.air_density(tps, T0_k, p_col[k], qt0_env, q0_liq, q0_ice),
            )
            q_v0 = max(z, qt0_env - sum(q0_env))
            c_v0 = TD.cv_m(tps, qt0_env, q0_liq, q0_ice)
            (; scale_height, a_min, a_max, c_R, R_max) = closure_consts
            R_k = plume_radius(
                scale_height, sub_m.a1_eff, a_min, a_max, lg_k.coordinates.z,
                z_sfc, c_R, R_max,
            )
            b_rai_col[k] = shaft_rain_diluted_support(
                tps, T1_col[k], sub_m.ρ1_k, q_lcl, q_v, T0_k, ρ0_k, q_v0, c_v0,
                ρtke_col[k], ρ_k, R_k, τ_rai_sh, η_q, η_h,
            )
        else
            b_rai_col[k] = z
        end
    end
    connected_snow_supply_coherence!(χ_col, J_col, χ_col, b_col, nz)
    connected_cloud_depth!(H_col, b_col, Δz_col, nz)
end

"""
    set_connected_cloud_depth!(
        ᶜH_cld, ᶜb_cld, ᶜχ_sno, ᶜb_rai, ᶜJ_sno, Y, p, tps, vc, up,
    )

Populate the connected cloud depth `ᶜH_cld` [m], cloud support `ᶜb_cld`,
snow-supply coherence `ᶜχ_sno`, and diluted liquid-cloud rain-shaft support
`ᶜb_rai` from the projected updraft state at the start of the sweep. `ᶜJ_sno`
is column scratch.
"""
function set_connected_cloud_depth!(
    ᶜH_cld, ᶜb_cld, ᶜχ_sno, ᶜb_rai, ᶜJ_sno, Y, p, tps, vc, up,
)
    kernel = ConnectedCloudDepthKernel(
        tps,
        vc,
        up.turbconv_model,
        up.closure_consts,
        up.τ_rai_sh,
        up.η_q,
        up.η_h,
    )
    DataLayouts.foreach_column(
        kernel,
        Fields.field_values(ᶜH_cld),
        Fields.field_values(ᶜb_cld),
        Fields.field_values(ᶜχ_sno),
        Fields.field_values(ᶜb_rai),
        Fields.field_values(ᶜJ_sno),
        Fields.field_values(Y.c),
        Fields.field_values(p.precomputed.ᶜρʲs.:(1)),
        Fields.field_values(p.precomputed.ᶜTʲs.:(1)),
        Fields.field_values(p.precomputed.ᶜT⁰),
        Fields.field_values(p.precomputed.ᶜp),
        Fields.field_values(Y.f.sgsʲs.:(1).u₃),
        Fields.field_values(p.precomputed.ᶜu⁰),
        Fields.field_values(Fields.local_geometry_field(Y.c)),
        Fields.field_values(Fields.local_geometry_field(Y.f)),
        Fields.field_values(Fields.Δz_field(Y.c)),
        Fields.field_values(Y.c.ρtke);
        serial = Val(true),
    )
    return nothing
end

# Empty shaft-cell state for `_sweep_grid_mean_update`.
@inline function no_precip_shaft(::Type{FT}) where {FT}
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    return (;
        F_in = z4, F_e_in = z, ρq_0 = z4, ρq_new = z4, F_out = z4, w = z4,
        q̄ = z4, ρq_rel_loc = z4,
    )
end

# Shaft fluxes `F` [kg/s], `F_e` [W], and fall speeds `w` [m/s] carried down.
@inline no_shaft_carry(::Type{FT}) where {FT} =
    (; F = zero(SA.SVector{4, FT}), F_e = zero(FT), w = zero(SA.SVector{4, FT}))
@inline shaft_carry_below(shaft, update) =
    (; F = shaft.F_out, F_e = update.F_e_out_sh, shaft.w)

# Flux-share blended inflow speed `w0 + r (max(w0, w_sh) - w0)` for `F_in > 0`.
@inline function shaft_blend_inflow_speed(w0, w_sh, F_rel, F_in)
    z = zero(w0)
    F_in > z || return w0
    r = clamp(F_rel / F_in, z, one(z))
    return w0 + r * (max(w0, w_sh) - w0)
end

@inline function _blend_shaft_release_w(w0, w_sh, F_rel, F_in_tot)
    FT = typeof(w0[1])
    return SA.SVector{4, FT}(
        w0[1],
        w0[2],
        shaft_blend_inflow_speed(w0[3], w_sh[3], F_rel[3], F_in_tot[3]),
        shaft_blend_inflow_speed(w0[4], w_sh[4], F_rel[4], F_in_tot[4]),
    )
end

"""
    shaft_unprotect_step(ρ, inv_a0, V_k, q_start, S_in, D_sed, D_loss, w, b_p, R, dt)

Exact, overflow-free exponential step of
`dX/dt = S_in − (D_sed + D_loss + k_u) X` with `k_u = (1 − b_p) w / (b_p R)`,
splitting the unprotected release into `R_loc` (from `q_start`) and `R_in`
(from `S_in * dt`), both in kg/m³.
"""
@inline function shaft_unprotect_step(
    ρ, inv_a0, V_k, q_start, S_in, D_sed, D_loss, w, b_p, R, dt::FT,
) where {FT}
    z = zero(FT)
    o = one(FT)
    Δx_in = S_in * dt
    D_base = D_sed + D_loss
    num_u = b_p >= o ? z : (o - b_p) * w
    den_u = b_p >= o ? o : b_p * R
    S_tot = num_u + den_u * D_base
    if !(S_tot > z)
        return (;
            ρq_new = ρ * (q_start + Δx_in),
            F_out = z,
            Δq_loss = z,
            R_loc = z,
            R_in = z,
            x_mean = q_start + Δx_in / 2,
        )
    end
    f_u = num_u / S_tot
    f_sed = (den_u * D_sed) / S_tot
    f_phase = (den_u * D_loss) / S_tot
    D_u = b_p >= o ? z : (den_u > z ? num_u / den_u : oftype(z, typemax(FT)))
    z_tot = (D_base + D_u) * dt
    if !isfinite(z_tot) || z_tot > o / eps(FT)
        x_new = z
        loss_loc = q_start
        loss_in = Δx_in
        x_mean = z
    else
        (e, φ₁, φ₂) = EI.exp_phi1_phi2_neg(z_tot)
        x_new = muladd(e, q_start, φ₁ * Δx_in)
        # `φ₁(z) = (1 - exp(-z)) / z`, so `z_tot * φ₁ == -expm1(-z_tot)`.
        loss_loc = (z_tot * φ₁) * q_start
        loss_in = (z_tot <= o ? z_tot * φ₂ : o - φ₁) * Δx_in
        x_mean = muladd(q_start, φ₁, Δx_in * φ₂)
    end
    loss_tot = loss_loc + loss_in
    return (;
        ρq_new = ρ * x_new,
        F_out = (ρ * V_k / dt) * (f_sed * loss_tot),
        Δq_loss = inv_a0 * (f_phase * loss_tot),
        R_loc = ρ * (f_u * loss_loc),
        R_in = ρ * (f_u * loss_in),
        x_mean,
    )
end

"""
    shaft_export_fraction(v, w_up, c_w, gate, τ, dt)

Fraction `1 − exp(−gate (Δt / τ) v / (v + c_w w_up))` of updraft precipitation
with fall speed `v` exported laterally over `dt` (`c_w = 0` disables lofting
suppression; `τ = 0` turns export off). For snow, `gate` includes `χ`
(`connected_snow_supply_coherence!`).
"""
@inline function shaft_export_fraction(v, w_up, c_w, gate, τ, dt)
    τ > zero(τ) || return zero(dt)
    fall_weight = v / max(v + c_w * w_up, floatmin(v))
    return -expm1(-(gate * fall_weight / τ) * dt)
end

# Export updraft rain and snow into the shafts at `T1`, conserving dry air,
# cloud condensate, and passive tracers while keeping `T1` unchanged.
Base.@propagate_inbounds @inline function export_updraft_precip_to_shaft!(
    tps, up, up_fvs, edmf_fvs, k::Int, ρa1_old, up_res, uvw1, Φ_k, g_sno,
    dt::FT, g_rai::FT,
) where {FT}
    z = zero(FT)
    w1_up = max(z, uvw1.w)
    ρa1 = up_fvs.ρa1_fv[k]
    qt1 = up_fvs.qt1_fv[k]
    q1 = SA.SVector{4, FT}(
        up_fvs.ql1_fv[k], up_fvs.qi1_fv[k], up_fvs.qr1_fv[k], up_fvs.qs1_fv[k],
    )
    (; w1_k) = up_res
    (; c_w_sh, τ_rai_sh, τ_sno_sh) = up
    f_r = shaft_export_fraction(w1_k[3], w1_up, c_w_sh, g_rai, τ_rai_sh, dt)
    f_s = shaft_export_fraction(w1_k[4], w1_up, c_w_sh, g_sno, τ_sno_sh, dt)
    Δm = precip_vector(f_r * (ρa1 * q1[3]), f_s * (ρa1 * q1[4]))
    # Updrafts without precipitation keep their state.
    sum(Δm) > z || return (up_res, zero(Δm))
    # The export leaves dry air in the updraft and takes at most its water.
    Δm_max = max(z, min(ρa1 - floatmin(FT), ρa1 * qt1))
    Δm *= min(one(FT), Δm_max / sum(Δm))

    T1 = edmf_fvs.T1_fv[k]
    ρa1_new = max(floatmin(FT), ρa1 - sum(Δm))
    inv_ρa1_new = one(FT) / ρa1_new
    qt1_new = max(z, (ρa1 * qt1 - sum(Δm)) * inv_ρa1_new)
    q1_new = max.(z, (ρa1 .* q1 .- Δm) .* inv_ρa1_new)
    ΔE =
        Δm[3] * (TD.internal_energy_liquid(tps, T1) + Φ_k) +
        Δm[4] * (TD.internal_energy_ice(tps, T1) + Φ_k)
    up_fvs.ρa1_fv[k] = ρa1_new
    up_fvs.mse1_fv[k] = (ρa1 * up_fvs.mse1_fv[k] - ΔE) * inv_ρa1_new
    up_fvs.qt1_fv[k] = qt1_new
    _set4!(up_fvs.q1_fvs, k, q1_new)
    _rescale_passive_sgs!(up_fvs.passive1_fvs, k, ρa1 * inv_ρa1_new)
    q1_liq = q1_new[1] + q1_new[3]
    q1_ice = q1_new[2] + q1_new[4]
    edmf_fvs.ρ1_fv[k] = max(
        eps(FT),
        TD.air_density(tps, T1, edmf_fvs.p_fv[k], qt1_new, q1_liq, q1_ice),
    )
    e_int1 = TD.internal_energy(tps, T1, qt1_new, q1_liq, q1_ice)
    up_res = (;
        up_res...,
        q1_ode = max.(z, up_res.q1_ode .- Δm ./ ρa1_old),
        ρa1_new_eff = ρa1_new,
        qt1_new_eff = qt1_new,
        ρe1_post = ρa1_new * (e_int1 + norm_sqr(uvw1) / 2 + Φ_k),
    )
    return (up_res, Δm)
end

@inline shaft_terminal_velocity(::TD.Liquid) = _terminal_velocity_1m_rain
@inline shaft_terminal_velocity(::TD.Ice) = _terminal_velocity_1m_snow

# Evaporation of the rain `q_sh` or sublimation of the snow `q_sh` [kg/kg/s] in
# air of vapor content `q_vap`.
@inline function shaft_vapor_loss_rate(::TD.Liquid, mp, tps, ρ, T, q_vap, q_sh)
    z = zero(q_sh)
    micro = (; q_tot = q_vap + q_sh, q_lcl = z, q_icl = z, q_rai = q_sh, q_sno = z)
    process = mp.processes.rain_condensation_evaporation
    return -CM1.conv_q_rai_to_q_vap(process, mp, tps, micro, (; ρ, T))
end
@inline function shaft_vapor_loss_rate(::TD.Ice, mp, tps, ρ, T, q_vap, q_sh)
    z = zero(q_sh)
    micro = (; q_tot = q_vap + q_sh, q_lcl = z, q_icl = z, q_rai = z, q_sno = q_sh)
    process = mp.processes.snow_deposition_sublimation
    return -CM1.conv_q_sno_to_q_vap(process, mp, tps, micro, (; ρ, T))
end

"""
    shaft_vapor_loss(phase, mp, tps, air, q_sh, ε)
    shaft_melt(mp, tps, air, q_sno)

Phase change of shaft precipitation in the environment `air`: evaporation of
rain (`phase = TD.Liquid()`) or sublimation of snow (`phase = TD.Ice()`) of
in-shaft content `q_sh`, and melting of snow of in-shaft content `q_sno`.
Returns the 1-moment `rate` [kg/kg/s], the specific latent internal energy `Δe`
[J/kg], and the largest loss `Δq_max` over a step [kg per kg of environment
air].

The air in a shaft has the vapor content `q_sat − ε (q_sat − q_vap)`: saturated
over `phase` for the exposure `ε = 0`, that of the environment for `ε = 1`. The
loss to the vapor is at most the mass
`(q_sat − q_vap) / (1 + Δe ∂q_sat/∂T / c_v)` that saturates the environment as
it cools it. The melt does not depend on `ε` and is at most the mass that cools
the environment to freezing.
"""
@inline function shaft_vapor_loss(phase, mp, tps, air, q_sh, ε)
    (; ρ, T, q_vap, c_v) = air
    z = zero(q_sh)
    # Shafts of saturated air skip the rate evaluation.
    ε > z || return (; rate = z, Δe = z, Δq_max = z)
    (; q_sat, deficit, Δe, Δq_max) =
        isochoric_vapor_demand(tps, phase, T, ρ, q_vap, c_v)
    rate = shaft_vapor_loss_rate(phase, mp, tps, ρ, T, q_sat - ε * deficit, q_sh)
    return (; rate = max(z, rate), Δe, Δq_max)
end
@inline function shaft_melt(mp, tps, air, q_sno)
    (; ρ, T, q_vap, c_v) = air
    z = zero(q_sno)
    rate = CM1.conv_q_sno_to_q_rai(
        mp.processes.snow_melt, mp, tps,
        (; q_tot = q_vap + q_sno, q_lcl = z, q_icl = z, q_rai = z, q_sno),
        (; ρ, T),
    )
    Δe = TD.internal_energy_liquid(tps, T) - TD.internal_energy_ice(tps, T)
    return (; rate, Δe, Δq_max = c_v * max(z, T - TD.Parameters.T_freeze(tps)) / Δe)
end

@inline _empty_shaft_step(z, R_loc = z, R_in = z) = (;
    ρq_new = z, F_out = z, w = z, q̄ = z, Δq_vap = z, Δq_melt = z, ΔT = z,
    R_loc, R_in,
)

# Step one shaft (`TD.Liquid()` or `TD.Ice()`) over area `a_sh` with support
# `b_p`. Kept `@noinline` so rate-evaluation registers stay outside the sweep.
@noinline function step_precip_shaft_1m(
    phase, mp, tps, vc::VelocityConfig1M, air, ρq_start, F_in, w_above, a_sh, ε,
    b_p, R, dz_eff, V_k, dt::FT,
) where {FT}
    z = zero(FT)
    ((ρq_start > z) | (F_in > z)) || return _empty_shaft_step(z)
    q_start = ρq_start / air.ρ
    S_in = F_in / (air.ρ * V_k)
    w, q̄ = _two_step_sedimentation_velocity(
        shaft_terminal_velocity(phase), vc, air.ρ, q_start, S_in, w_above,
        dz_eff, dt, Concentrated(inv(a_sh)),
    )
    (isfinite(w) & (w >= z)) ||
        error("Nonfinite or negative fall speed in a precipitation shaft")
    if (b_p < one(FT)) && !(w > z)
        phase_mode = phase isa TD.Ice ? vc.mode_sno : vc.mode_rai
        ρq_in = F_in * (dt / V_k)
        if shaft_trace_zero_speed_triggered(
            phase_mode, air.ρ, ρq_start + ρq_in, w, floatmin(FT),
        )
            return _empty_shaft_step(z, ρq_start, ρq_in)
        end
        error(
            "Zero fall speed in a precipitation shaft under partial support",
        )
    end
    q_sh = q̄ / a_sh
    is_melting = (phase isa TD.Ice) && (air.T > TD.Parameters.T_freeze(tps))
    (; rate, Δe, Δq_max) =
        is_melting ? shaft_melt(mp, tps, air, q_sh) :
        shaft_vapor_loss(phase, mp, tps, air, q_sh, ε)
    D_loss = min(
        rate / max(q_sh, floatmin(FT)),
        Δq_max / max(air.inv_a0 * q̄ * dt, floatmin(FT)),
    )
    D_sed = w / dz_eff
    res = shaft_unprotect_step(
        air.ρ, air.inv_a0, V_k, q_start, S_in, D_sed, D_loss, w, b_p, R, dt,
    )
    return (;
        ρq_new = res.ρq_new,
        F_out = res.F_out,
        w,
        # Return post-unprotect step-mean shaft content so released `R_loc` and
        # `R_in` are not double-counted in `q̄_precip`; predictor `q̄` above
        # stays for `q_sh` and the `D_loss` cap.
        q̄ = res.x_mean,
        Δq_vap = ifelse(is_melting, z, res.Δq_loss),
        Δq_melt = ifelse(is_melting, res.Δq_loss, z),
        ΔT = -res.Δq_loss * Δe / air.c_v,
        R_loc = res.R_loc,
        R_in = res.R_in,
    )
end

"""
    step_edmfx_precip_shaft!(
        sw, up_fvs, edmf_fvs, geom_k, z_sfc, k, sub_m, entry, up_res, uₕ_k,
        w_above_0, sh_above,
    )

Step of the protected precipitation shafts in cell `k`, between the updraft
step `up_res` and the environment step of the cell, with fluxes and fall speeds
`sh_above` from the cell above (`shaft_carry_below`), entry state `entry`
(`edmfx_cell_entry_state`), geometry `geom_k` (`sweep_cell_geometry`), and
surface height `z_sfc`. Both the column sweep and the worklist kernels call it.

In a cell with positive convective support (`b_k > 0` or `b_r > 0`), updraft
rain and snow enter the shafts (`export_updraft_precip_to_shaft!`) with gates
`g_rai = b_r f_Δ` and `g_sno = b_k A f_Δ χ`, where
`f_Δ = 1 / (1 + (2R / Δ_eff)²)` is the unresolved plume fraction, `A` is the
aspect-ratio ramp on `H_cld / 2R`, and `χ` is the snow-supply coherence.
Supports `b_p,s = b_k` and `b_p,r = b_r` advance the
snow shaft and then the rain shaft (including melt) via `step_precip_shaft_1m`,
returning unprotected mass `R_loc` to `q0_env` and `R_in` to `F_in_0` with
flux-share blended inflow speed. Outside positive support, shaft inflow enters
`F_in_0` and resident shaft mass returns to the environment.
"""
Base.@propagate_inbounds @inline function step_edmfx_precip_shaft!(
    sw::Coupled1MColumnSweep{true}, up_fvs, edmf_fvs, geom_k, z_sfc, k::Int,
    sub_m, entry, up_res, uₕ_k, w_above_0, sh_above,
)
    FT = typeof(sw.dt)
    z = zero(FT)
    o = one(FT)
    (; tps, dt) = sw
    up = sw.updraft
    (; lg_k, Φ_k, V_k, A_bot, dz_eff) = geom_k

    b_k = sub_m.has_updraft ? edmf_fvs.b_cld_fv[k] : z
    b_r_loc = sub_m.has_updraft ? edmf_fvs.b_rai_fv[k] : z
    if !(sub_m.has_updraft && (b_k > z || b_r_loc > z))
        F_in_0_out = entry.F_in_0 .+ sh_above.F
        return (;
            entry = (; entry..., F_in_0 = F_in_0_out),
            w_above_0 = _blend_shaft_release_w(
                w_above_0, sh_above.w, sh_above.F, F_in_0_out,
            ),
            up_res,
            shaft = (;
                no_precip_shaft(FT)..., F_in = sh_above.F, F_e_in = sh_above.F_e,
            ),
        )
    end

    (; scale_height, a_min, a_max, c_R, R_max) = up.closure_consts
    R = plume_radius(
        scale_height, sub_m.a1_eff, a_min, a_max, lg_k.coordinates.z, z_sfc,
        c_R, R_max,
    )
    D = 2 * R
    f_Δ = shaft_unresolved_fraction(D, up.Δ_eff)
    A = smooth_onset(edmf_fvs.H_cld_fv[k] / D, up.asp_lo, up.asp_width)
    χ = edmf_fvs.χ_sno_fv[k]
    g_rai = b_r_loc * f_Δ
    g_sno = b_k * A * f_Δ * χ

    up_res, Δm = export_updraft_precip_to_shaft!(
        tps, up, up_fvs, edmf_fvs, k, sub_m.ρa1_old, up_res,
        _draft_uvw_at_cell(uₕ_k, edmf_fvs.u31_fv, k, lg_k), Φ_k, g_sno, dt,
        g_rai,
    )

    (; q0_env, qt0_env, T0_env, ρ0_env) = entry
    (; ρa0_old) = sub_m
    (ρq_rai_sh_fv, ρq_sno_sh_fv) = edmf_fvs.ρq_sh_fvs
    ρq_0 = precip_vector(
        clamp(ρq_rai_sh_fv[k], z, ρa0_old * q0_env[3]),
        clamp(ρq_sno_sh_fv[k], z, ρa0_old * q0_env[4]),
    )

    has_s = b_k > z
    has_r = b_r_loc > z

    air = (;
        ρ = ρ0_env,
        T = T0_env,
        q_vap = max(z, qt0_env - sum(q0_env)),
        c_v = TD.cv_m(
            tps, qt0_env, q0_env[1] + q0_env[3], q0_env[2] + q0_env[4],
        ),
        # Environment density per environment mass in the cell volume.
        inv_a0 = ρ0_env / ρa0_old,
    )
    ρq_0_sub = precip_vector(has_r ? ρq_0[3] : z, has_s ? ρq_0[4] : z)
    q_0_sub = ρq_0_sub ./ ρa0_old
    q0_env = max.(z, q0_env .- q_0_sub)
    qt0_env = max(sum(q0_env), qt0_env - sum(q_0_sub))
    ρq_start = ρq_0_sub .+ Δm
    a_sh = min(max(sub_m.a1_eff, up.a_sh_min), o)
    sno =
        has_s ?
        step_precip_shaft_1m(
            TD.Ice(), sw.mp, tps, sw.vc, air, ρq_start[4], sh_above.F[4],
            sh_above.w[4], a_sh, up.ε_sno_sh, b_k, R, dz_eff, V_k, dt,
        ) : _empty_shaft_step(z, Δm[4])
    air = (; air..., T = air.T + sno.ΔT, q_vap = air.q_vap + sno.Δq_vap)
    ρq_start_r = ρq_start[3] + ρa0_old * sno.Δq_melt
    rai =
        has_r ?
        step_precip_shaft_1m(
            TD.Liquid(), sw.mp, tps, sw.vc, air, ρq_start_r, sh_above.F[3],
            sh_above.w[3], a_sh, up.ε_rai_sh, b_r_loc, R, dz_eff, V_k, dt,
        ) : _empty_shaft_step(z, ρq_start_r)
    edmf_fvs.P_sno_sh_fv[k] = sno.F_out / A_bot
    R_loc = precip_vector(rai.R_loc, sno.R_loc)
    V_over_dt = V_k / dt
    F_rel_in = precip_vector(
        has_r ? rai.R_in * V_over_dt : sh_above.F[3],
        has_s ? sno.R_in * V_over_dt : sh_above.F[4],
    )
    q_rel_loc = R_loc ./ ρa0_old
    q0_env = q0_env .+ q_rel_loc
    qt0_env = qt0_env + sno.Δq_vap + rai.Δq_vap + sum(q_rel_loc)
    F_in_0_out = entry.F_in_0 .+ F_rel_in
    w_above_0_out = _blend_shaft_release_w(
        w_above_0, sh_above.w, F_rel_in, F_in_0_out,
    )
    return (;
        entry = (;
            entry...,
            q0_env,
            qt0_env,
            T0_env = air.T + rai.ΔT,
            F_in_0 = F_in_0_out,
        ),
        w_above_0 = w_above_0_out,
        up_res,
        shaft = (;
            F_in = sh_above.F,
            F_e_in = sh_above.F_e,
            ρq_0 = ρq_0_sub,
            ρq_new = precip_vector(rai.ρq_new, sno.ρq_new),
            F_out = precip_vector(rai.F_out, sno.F_out),
            w = precip_vector(rai.w, sno.w),
            q̄ = precip_vector(rai.q̄, sno.q̄),
            ρq_rel_loc = R_loc,
        ),
    )
end

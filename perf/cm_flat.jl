# Temporary check (not for merging): the 1M microphysics of the point-loop kernel that build 1015
# reduced (cloud ice melt and Kessler rain autoconversion, constant size distributions, a linear ice
# melt, no early exits, no limiters), written out without CloudMicrophysics. `flat_source(p)` fills
# the parameter placeholders of TEMPLATE with the values of `p`, giving the Julia source of
# `flat_tendencies(ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, Δt, nsub)`. It repeats the operations of
# CloudMicrophysics in their order, including the zero transfers of the processes that are off, whose
# donor coefficients still divide zero by `max(q_min, q)`.

lit(x) = repr(Float32(x))

function flat_source(p, template = TEMPLATE)
    replacements = Dict(
        "{w_0}" => lit(p.w_0), "{q_thr_slow}" => lit(p.q_threshold_slow), "{q_thr_fast}" => lit(p.q_threshold_fast),
        "{τ_slow}" => lit(p.τ_slow), "{τ_fast}" => lit(p.τ_fast), "{k}" => lit(p.k), "{trnslt}" => lit(p.trnslt),
        "{ϵ}" => lit(p.ϵ), "{q_min}" => lit(p.q_min), "{T_freeze}" => lit(p.T_freeze), "{T_snow}" => lit(p.T_snow),
        "{Lv}" => lit(p.LH_v0), "{Ls}" => lit(p.LH_s0), "{cp_d}" => lit(p.cp_d), "{rate}" => lit(p.max_latent_heating_rate),
    )
    return replace(template, replacements...)
end

const TEMPLATE = raw"""
@inline clamp0(x) = max(zero(x), x)

@inline function log1pexp(x::Float32)
    if x < -103.97208f0
        return 0.0f0
    elseif x < -16.635532f0
        return exp(x)
    end
    if x < 7.9711924f0
        return log1p(exp(x))
    elseif x < 13.993f0
        return x + exp(-x)
    else
        return x
    end
end

@inline function autoconversion(q_lcl, w)
    w₊ = max(w, zero(w))
    blend = w₊^2 / (w₊^2 + {w_0}^2)
    q_thr = {q_thr_slow} + ({q_thr_fast} - {q_thr_slow}) * blend
    τ = {τ_slow} + ({τ_fast} - {τ_slow}) * blend
    x = max(0.0f0, q_lcl)
    x_safe = max(x, {ϵ})
    x_0_safe = max(q_thr, {ϵ})
    kt = {k} * (x_safe / x_0_safe - 1 + {trnslt})
    result = (log1pexp(kt) / {k} - {trnslt}) * x_0_safe
    return ifelse(x < {ϵ}, 0.0f0, ifelse(q_thr < {ϵ}, x, result)) / τ
end

@inline latent_heating(Δ) = ({Lv} * (Δ[1] + Δ[3]) + {Ls} * (Δ[2] + Δ[4])) / {cp_d}

# One linearized backward Euler step of the species q over Δt: the tendencies dq/dt.
@inline function step(ρ, T, w, q_tot, q_in, Δt)
    q = map(x -> max(x, 0.0f0), q_in)
    (q_lcl, q_icl, q_rai, q_sno) = map(clamp0, q)
    ρ₊ = clamp0(ρ)
    S_acnv = autoconversion(q_lcl, w)
    f_liq = ifelse(T >= {T_freeze}, 1.0f0, ifelse(T <= {T_snow}, 0.0f0, (T - {T_snow}) / ({T_freeze} - {T_snow})))
    S_cold = (1 - f_liq) * 0.0f0
    S_melt = ifelse((q_icl > 1.0f-13) & (T > 273.15f0), (T - 273.15f0) * 1.0f-6 / ρ₊, 0.0f0)
    s_vap = 0.0f0 / Δt
    D_a = S_acnv / max({q_min}, q[1])
    z_l = 0.0f0 / max({q_min}, q[1])
    z_i = 0.0f0 / max({q_min}, q[2])
    z_r = S_cold / max({q_min}, q[3])
    z_s = 0.0f0 / max({q_min}, q[4])
    D_m = S_melt / max({q_min}, q[2])
    M11 = ((((0.0f0 - D_a) - z_l) - z_l) - z_l) - z_l
    M21 = 0.0f0 + z_l
    M31 = ((0.0f0 + D_a) + z_l) + z_l
    M41 = 0.0f0 + z_l
    M12 = 0.0f0 + D_m
    M22 = ((((0.0f0 - z_i) - z_i) - z_i) - z_i) - D_m
    M32 = 0.0f0 + z_i
    M42 = ((0.0f0 + z_i) + z_i) + z_i
    M33 = (0.0f0 - z_r) - z_r
    M43 = (0.0f0 + z_r) + z_r
    M34 = ((0.0f0 + z_s) + z_s) + z_s
    M44 = ((0.0f0 - z_s) - z_s) - z_s
    e = (0.0f0 + s_vap, 0.0f0 + s_vap, 0.0f0 + s_vap, 0.0f0 + s_vap)
    invΔt = 1.0f0 / Δt
    b = ntuple(k -> e[k] + invΔt * q[k], Val(4))
    (A11, A12, A21, A22) = (invΔt - M11, -M12, -M21, invΔt - M22)
    det_c = muladd(-A12, A21, A11 * A22)
    x1 = (b[1] * A22 - A12 * b[2]) / det_c
    x2 = (A11 * b[2] - A21 * b[1]) / det_c
    r1 = muladd(M31, x1, muladd(M32, x2, b[3]))
    r2 = muladd(M41, x1, muladd(M42, x2, b[4]))
    (A33, A34, A43, A44) = (invΔt - M33, -M34, -M43, invΔt - M44)
    det_p = muladd(-A34, A43, A33 * A44)
    y1 = (r1 * A44 - A34 * r2) / det_p
    y2 = (A33 * r2 - A43 * r1) / det_p
    Δ = (x1 - q[1], x2 - q[2], y1 - q[3], y2 - q[4])
    ΔT = latent_heating(Δ)
    ΔT_max = {rate} * Δt
    g_heat = ifelse(abs(ΔT) > ΔT_max, ΔT_max / max(abs(ΔT), eps(Float32)), 1.0f0)
    Δq_cond = ((Δ[1] + Δ[2]) + Δ[3]) + Δ[4]
    q_v0 = max(q_tot - (((q[1] + q[2]) + q[3]) + q[4]), 0.0f0)
    g_vap = ifelse(Δq_cond > q_v0, q_v0 / max(Δq_cond, eps(Float32)), 1.0f0)
    g = min(g_heat, g_vap) / Δt
    return map(d -> d * g, Δ)
end

@inline function flat_tendencies(ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, Δt, nsub)
    q₀ = map(x -> max(x, 0.0f0), (q_lcl, q_icl, q_rai, q_sno))
    Δt_sub = Δt / Float32(nsub)
    q = q₀
    for _ in 1:nsub
        q = map(x -> max(x, 0.0f0), q)
        dq_dt = step(ρ, T, w, q_tot, q, Δt_sub)
        q = map((x, d) -> x + d * Δt_sub, q, dq_dt)
        T += latent_heating(dq_dt) * Δt_sub
    end
    return map((x, x₀) -> (x - x₀) / Δt, q, q₀)
end
"""

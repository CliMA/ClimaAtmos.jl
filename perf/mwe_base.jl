@inline clamp0(x) = max(zero(x), x)

@inline log1pexp(x::Float32) = log1p(exp(x))
@inline function autoconversion(q_lcl, w)
    w₊ = max(w, zero(w))
    blend = 0.0f0 * w₊
    q_thr = 0.000375f0 + (0.000125f0 - 0.000375f0) * blend
    τ = 3000.0f0 + (1200.0f0 - 3000.0f0) * blend
    x = max(0.0f0, q_lcl)
    x_safe = max(x, 2.2737368f-13)
    x_0_safe = max(q_thr, 2.2737368f-13)
    kt = 10.0f0 * (x_safe / x_0_safe - 1 + 4.540096f-6)
    result = (log1pexp(kt) / 10.0f0 - 4.540096f-6) * x_0_safe
    return ifelse(x < 2.2737368f-13, 0.0f0, ifelse(q_thr < 2.2737368f-13, x, result)) / τ
end

@inline latent_heating(Δ) = (2.5008f6 * (Δ[1] + Δ[3]) + 2.8344f6 * (Δ[2] + Δ[4])) / 1004.5f0

# One linearized backward Euler step of the species q over Δt: the tendencies dq/dt.
@inline function step(ρ, T, w, q_tot, q_in, Δt)
    q = map(x -> max(x, 0.0f0), q_in)
    (q_lcl, q_icl, q_rai, q_sno) = map(clamp0, q)
    ρ₊ = clamp0(ρ)
    S_acnv = autoconversion(q_lcl, w)
    f_liq = ifelse(T >= 273.15f0, 1.0f0, ifelse(T <= 272.15f0, 0.0f0, (T - 272.15f0) / (273.15f0 - 272.15f0)))
    S_cold = (1 - f_liq) * 0.0f0
    S_melt = ifelse((q_icl > 1.0f-13) & (T > 273.15f0), (T - 273.15f0) * 1.0f-6 / ρ₊, 0.0f0)
    s_vap = 0.0f0 / Δt
    D_a = S_acnv / max(1.0f-10, q[1])
    z_l = 0.0f0
    z_i = 0.0f0
    z_r = 0.0f0
    z_s = 0.0f0
    D_m = S_melt / max(1.0f-10, q[2])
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
    ΔT_max = 0.033333335f0 * Δt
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
@inline load(x::AbstractMatrix, i) = ntuple(k -> @inbounds(x[k, i]), Val(8))

function mwe_flat!(out, x, dt, nsubs)
    stride = gridDim().x * blockDim().x
    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    while i <= size(out, 2)
        (ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno) = load(x, i)
        q_lcl = max(0.0f0, q_lcl)
        q_icl = max(0.0f0, q_icl)
        q_rai = max(0.0f0, q_rai)
        q_sno = max(0.0f0, q_sno)
        q_tot = max(0.0f0, q_tot, q_lcl + q_icl + q_rai + q_sno)
        r = flat_tendencies(ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs)
        @inbounds out[1, i] = r[1]
        @inbounds out[2, i] = r[2]
        @inbounds out[3, i] = r[3]
        @inbounds out[4, i] = r[4]
        i += stride
    end
    return
end

# ============================================================================
# Conditional-moment node rule for the 1M SGS microphysics
# ============================================================================
#
# With the Gaussian closure every quantity the 1M cell step reads at a node is
# a function of one random variable, the centred saturation excess
# S′ ~ N(0, σ_S²), and of the temperature regressed on it. Three thresholds
# partition S′:
#
#     t_a = −λ / α        actual cloud edge:       q_c(S′)    = max(0, λ + α S′)
#     t_e = −λ_eq         equilibrium cloud edge:  q_c_eq(S′) = max(0, λ_eq + S′)
#     t_p = S_star        precipitation shaft edge (the moistest a_p of the PDF)
#
# Sorting them gives at most four intervals, on each of which both condensates
# are linear in S′ and the shaft flag is constant. The Gaussian interval
# moments give each interval its probability weight and the conditional mean
# and variance of S′, so one node at the conditional mean integrates linear
# functions to CDF-approximation accuracy (mass conservation and the mean
# relaxation toward q_c_eq hold for any cloud fraction), and a two-point Gauss
# rule of the truncated distribution, matched to the conditional mean, variance,
# and third moment, represents the in-cloud spread the power-law collision
# rates see. The pair collapses to the conditional mean where the conditional
# variance is near zero or rounding in `I₀` puts a node outside `[a, b]`.
#
# The temperature also spreads at fixed S′. That spread, σ⊥, is the part of the
# temperature variance the regression on S′ does not carry (q′ moves with
# ∂q_sat/∂T T′ so that S′ stays fixed). The rates respond to it mainly through
# the kink at the freezing point (melting of snow, rain–snow collisions), so a
# node whose spread straddles T_freeze is split there; the temperature points
# are generated in the sum over the nodes, so the rule itself keeps its eight
# slots.

"""
    _mills_continued_fraction(x)

Inner convergents `(d, e)` of Laplace's continued fraction
`r(−x) = φ(x) / Q(x) = x + 1 / (x + d)`, `d = 2 / (x + e)`,
`e = 3 / (x + 4 / (x + ⋯))` for the inverse Mills ratio of the standard
normal tail at `x > 0`, evaluated to 20 levels in `Float32` and 32 levels in `Float64`.
"""
@approx_ops @inline function _mills_continued_fraction(x)
    FT = typeof(x)
    e = zero(FT)
    n_levels = FT === Float32 ? 20 : 32
    for k′ in 3:n_levels
        k = n_levels + 3 - k′
        e = FT(k) / (x + e)
    end
    d = FT(2) / (x + e)
    return d, e
end

# Standard-normal tail cutoff `z_max` beyond which `(Q(|z|), φ(z))` underflows
# to `(0, 0)` (`15` in `Float32`, `40` in `Float64`). Shared by
# `_normal_abs_tail_and_pdf`, `_sgs_equilibrium_cloud_absent`, and `_sgs_prepare_cell_rule`
# so the clear-air fast path stays bitwise identical to `_compact_conditional_rule`.
@inline _normal_tail_cutoff(::Type{FT}) where {FT} =
    FT === Float32 ? FT(15) : FT(40)

# `(Q(|z|), φ(z))`: the upper tail probability of `|z|` and the density of the
# standard normal; `(0, 0)` for `|z| ≥ _normal_tail_cutoff(FT)` and for
# non-finite `z`.
@approx_ops @inline function _normal_abs_tail_and_pdf(z)
    FT = typeof(z)
    z_abs = abs(z)
    z_max = _normal_tail_cutoff(FT)
    if !(z_abs < z_max)
        return (zero(FT), zero(FT))
    end
    inv_sqrt2π = one(FT) / sqrt(FT(2) * FT(π))
    φ = exp(-FT(0.5) * z_abs * z_abs) * inv_sqrt2π
    if z_abs >= FT(2)
        d, _ = _mills_continued_fraction(z_abs)
        t = z_abs + inv(z_abs + d)
        return (φ / t, φ)
    end
    return (normal_cdf(-z_abs, φ), φ)
end

"""
    normal_tail_prob(z)

Upper tail probability `Q(z) = 1 − Φ(z)` of the standard normal with
relative accuracy in the tail: for `z ≥ 2` the Laplace continued fraction
`Q(z) = φ(z) / (z + 1/(z + 2/(z + 3/(z + ⋯))))` evaluated to 20 levels in
`Float32` (relative error below `4 × 10⁻⁶`) and 32 levels in `Float64`
(`_mills_continued_fraction`, relative error below `4 × 10⁻⁹`), otherwise
`normal_cdf(−z)`, whose absolute error of `7.5 × 10⁻⁸` is a relative error
below `4 × 10⁻⁶` there. The conditional moments of a tail interval are
differences of such probabilities, which the absolute accuracy of `normal_cdf`
alone does not resolve beyond `z ≈ 2`.
"""
@inline function normal_tail_prob(z)
    FT = typeof(z)
    if z >= zero(FT)
        Q, _ = _normal_abs_tail_and_pdf(z)
        return Q
    end
    return normal_cdf(-z)
end

"""
    sgs_temperature_regression(thp, T, ρ, σ_S, T′T′, q′q′, corr_Tq)

Regression slope `β_T = Cov(T′, S′) / σ_S² = r_TS σ_T / σ_S` [K / (kg/kg)] of
the temperature on the centred saturation excess `S′ = q′ − γ T′` of the linear
closure, with `γ = ∂q_sat/∂T`, `σ_S` the linearized width
(`_sgs_linear_sigma_S`), and `r_TS = (corr_Tq σ_q − γ σ_T) / σ_S` the
correlation of `T′` and `S′`. The correlation is clamped to `[−1, 1]`, so the
regressed temperature spread `|β_T| σ_S` stays within `σ_T` (Cauchy–Schwarz)
where rounding or the floor on `σ_S` puts the quotient outside that range.
"""
@approx_ops @inline function sgs_temperature_regression(thp, T, ρ, σ_S, T′T′, q′q′, corr_Tq)
    FT = typeof(σ_S)
    T′T′ <= zero(FT) && return zero(FT)
    (σ_q, σ_T, corr) = sgs_stddevs_and_correlation(q′q′, T′T′, corr_Tq)
    γ = FT(TD.∂q_vap_sat_∂T(thp, T, ρ))
    σ_S_safe = max(σ_S, ϵ_numerics(FT))
    r_TS = clamp((corr * σ_q - γ * σ_T) / σ_S_safe, -one(FT), one(FT))
    return r_TS * (σ_T / σ_S_safe)
end

"""
    _sort3(a, b, c)

The three values in nondecreasing order.
"""
@inline function _sort3(a, b, c)
    lo = min(a, b)
    hi = max(a, b)
    return (min(lo, c), clamp(c, lo, hi), max(hi, c))
end

# Register-compact 8-node rule storing only `(S′, w)` and a 1-byte shaft
# bitmask. Temperature is reconstructed on demand from `T + β_T * S′`, and
# saturation specific humidity is deferred to positive-weight wet points.
struct _CompactConditionalRule{FT}
    S′::NTuple{8, FT}
    w::NTuple{8, FT}
    shaft_mask::UInt8
end

"""
    _compact_conditional_interval_nodes(σ_S, a, b, Qa, φa, Qb, φb, cloudy)

Compute at most two quadrature pairs `(S′₁, w₁, S′₂, w₂)` for a standard
normal `S′/σ_S` restricted to `[a, b]` (`Qa`, `Qb`, `φa`, `φb` from
`_normal_abs_tail_and_pdf`). Clear intervals (`!cloudy`) collapse onto a single
node at the conditional mean; cloudy intervals use the two-point Gauss rule
matched to the conditional mean, variance, and third moment, collapsing to the
conditional mean when `v` is tiny or either Gauss node falls outside `[a, b]`.
"""
@approx_ops @inline function _compact_conditional_interval_nodes(
    σ_S::FT,
    a::FT,
    b::FT,
    Qa::FT,
    φa::FT,
    Qb::FT,
    φb::FT,
    cloudy::Bool,
) where {FT}
    z = zero(FT)
    if !(a < b)
        return (z, z, z, z)
    end
    I₀ = max(
        z,
        ifelse(a >= z, Qa - Qb, ifelse(b < z, Qb - Qa, one(FT) - Qb - Qa)),
    )
    if I₀ <= z
        return (z, z, z, z)
    end
    inv_I₀ = one(FT) / max(I₀, floatmin(FT))
    I₁ = φa - φb
    m = I₁ * inv_I₀
    if !cloudy
        S′_m = σ_S * m
        return (S′_m, I₀, S′_m, z)
    end
    aφa = ifelse(isfinite(a), a * φa, z)
    bφb = ifelse(isfinite(b), b * φb, z)
    a²φa = ifelse(isfinite(a), a * aφa, z)
    b²φb = ifelse(isfinite(b), b * bφb, z)
    I₂ = I₀ + aφa - bφb
    I₃ = FT(2) * I₁ + a²φa - b²φb
    m2 = I₂ * inv_I₀
    m3 = I₃ * inv_I₀
    v = m2 - m^2
    c₃ = m3 - FT(3) * m * m2 + FT(2) * m^3
    degenerate = v <= 64 * eps(FT) * max(m^2, one(FT))
    v_safe = ifelse(degenerate, one(FT), v)
    s = ifelse(degenerate, z, c₃ / v_safe)
    r = sqrt(s^2 + FT(4) * v_safe)
    d₁ = (s - r) * FT(0.5)
    d₂ = (s + r) * FT(0.5)
    # Where the interval variance is tiny or rounding in a small `I₀` places a
    # node outside `[a, b]`, collapse to a single node of weight `I₀` at the
    # conditional mean `m` (`p₁ = 1, p₂ = 0`).
    out_of_bounds = (m + d₁ < a) | (m + d₂ > b)
    collapse = degenerate | out_of_bounds
    p₂ = ifelse(collapse, z, -d₁ / r)
    p₁ = one(FT) - p₂
    x₁ = ifelse(collapse, m, m + d₁)
    x₂ = ifelse(collapse, m, m + d₂)
    return (σ_S * x₁, I₀ * p₁, σ_S * x₂, I₀ * p₂)
end

"""
    _compact_conditional_rule(σ_S, t_a, t_e, t_p)

Build the 8-slot `_CompactConditionalRule` partitioning `S′ ~ N(0, σ_S²)` at
the sorted thresholds of `(t_a, t_e, t_p)`. Nearly coincident cloud edges
(`|t_e − t_a| < 10⁻³ σ_S`) collapse to `t_a` to avoid amplifying tail sliver
noise into spurious quadrature weights.
"""
@approx_ops @inline function _compact_conditional_rule(
    σ_S::FT,
    t_a::FT,
    t_e::FT,
    t_p::FT,
) where {FT}
    t_e_guarded = ifelse(
        isfinite(t_e) & isfinite(t_a) & (abs(t_e - t_a) < FT(1e-3) * σ_S),
        t_a,
        t_e,
    )
    (b₁, b₂, b₃) = _sort3(t_a, t_e_guarded, t_p)
    z = zero(FT)
    inv_σ = one(FT) / σ_S
    z₁ = b₁ * inv_σ
    z₂ = b₂ * inv_σ
    z₃ = b₃ * inv_σ
    (Q₁, φ₁) = _normal_abs_tail_and_pdf(z₁)
    (Q₂, φ₂) = b₂ == b₁ ? (Q₁, φ₁) : _normal_abs_tail_and_pdf(z₂)
    (Q₃, φ₃) = b₃ == b₂ ? (Q₂, φ₂) : _normal_abs_tail_and_pdf(z₃)
    (S1, w1, S2, w2) = _compact_conditional_interval_nodes(
        σ_S,
        FT(-Inf),
        z₁,
        z,
        z,
        Q₁,
        φ₁,
        FT(-Inf) >= t_a,
    )
    (S3, w3, S4, w4) = _compact_conditional_interval_nodes(
        σ_S,
        z₁,
        z₂,
        Q₁,
        φ₁,
        Q₂,
        φ₂,
        b₁ >= t_a,
    )
    (S5, w5, S6, w6) = _compact_conditional_interval_nodes(
        σ_S,
        z₂,
        z₃,
        Q₂,
        φ₂,
        Q₃,
        φ₃,
        b₂ >= t_a,
    )
    (S7, w7, S8, w8) = _compact_conditional_interval_nodes(
        σ_S,
        z₃,
        FT(Inf),
        Q₃,
        φ₃,
        z,
        z,
        b₃ >= t_a,
    )
    sh1 = ifelse(FT(-Inf) >= t_p, UInt8(0x03), UInt8(0x00))
    sh2 = ifelse(b₁ >= t_p, UInt8(0x0c), UInt8(0x00))
    sh3 = ifelse(b₂ >= t_p, UInt8(0x30), UInt8(0x00))
    sh4 = ifelse(b₃ >= t_p, UInt8(0xc0), UInt8(0x00))
    return _CompactConditionalRule{FT}(
        (S1, S2, S3, S4, S5, S6, S7, S8),
        (w1, w2, w3, w4, w5, w6, w7, w8),
        sh1 | sh2 | sh3 | sh4,
    )
end

@inline function _compact_single_node_rule(::Type{FT}) where {FT}
    z = zero(FT)
    return _CompactConditionalRule{FT}(
        (z, z, z, z, z, z, z, z),
        (one(FT), z, z, z, z, z, z, z),
        UInt8(0x01),
    )
end

# Register-only binary selection over an 8-tuple avoids NVPTX `.local` spills.
@inline function _select_tuple8(k::Int32, t::NTuple{8, FT}) where {FT}
    v12 = ifelse(k == Int32(1), t[1], t[2])
    v34 = ifelse(k == Int32(3), t[3], t[4])
    v56 = ifelse(k == Int32(5), t[5], t[6])
    v78 = ifelse(k == Int32(7), t[7], t[8])
    v14 = ifelse(k <= Int32(2), v12, v34)
    v58 = ifelse(k <= Int32(6), v56, v78)
    return ifelse(k <= Int32(4), v14, v58)
end

@inline function _compact_rule_mean(
    g,
    rule::_CompactConditionalRule{FT},
) where {FT}
    S = rule.S′
    w = rule.w
    return muladd(
        w[1],
        g(S[1]),
        muladd(
            w[2],
            g(S[2]),
            muladd(
                w[3],
                g(S[3]),
                muladd(
                    w[4],
                    g(S[4]),
                    muladd(
                        w[5],
                        g(S[5]),
                        muladd(
                            w[6],
                            g(S[6]),
                            muladd(w[7], g(S[7]), w[8] * g(S[8])),
                        ),
                    ),
                ),
            ),
        ),
    )
end

@inline function _compact_rule_shaft_fraction(
    rule::_CompactConditionalRule{FT},
) where {FT}
    w = rule.w
    m = rule.shaft_mask
    z = zero(FT)
    return ifelse((m & UInt8(0x01)) != UInt8(0), w[1], z) +
           ifelse((m & UInt8(0x02)) != UInt8(0), w[2], z) +
           ifelse((m & UInt8(0x04)) != UInt8(0), w[3], z) +
           ifelse((m & UInt8(0x08)) != UInt8(0), w[4], z) +
           ifelse((m & UInt8(0x10)) != UInt8(0), w[5], z) +
           ifelse((m & UInt8(0x20)) != UInt8(0), w[6], z) +
           ifelse((m & UInt8(0x40)) != UInt8(0), w[7], z) +
           ifelse((m & UInt8(0x80)) != UInt8(0), w[8], z)
end

"""
    sgs_temperature_spread_at_fixed_excess(T′T′, β_T, σ_S)

Standard deviation `σ⊥ = √(Var(T′) − β_T² σ_S²)` [K] of the temperature at
fixed centred saturation excess: the part of the temperature spread the
regression on `S′` (`sgs_temperature_regression`) does not carry.
"""
@approx_ops @inline function sgs_temperature_spread_at_fixed_excess(T′T′, β_T, σ_S)
    FT = typeof(σ_S)
    return sqrt(max(FT(T′T′) - (β_T * σ_S)^2, zero(FT)))
end

"""
    _freezing_split(T_node, σ⊥, T_freeze)

Split `(p₁, t₁, p₂, t₂)` of the temperature spread at fixed saturation excess,
`T′ ~ N(0, σ⊥²)` about `T_node`, at the freezing point: where both sides of
`T_freeze` hold more than 2 % of the spread, the probabilities `p₁ = Φ(t★)`,
`p₂ = 1 − p₁` of the two sides, `t★ = (T_freeze − T_node)/σ⊥`, and the
conditional means `t₁ = −φ(t★)/p₁`, `t₂ = φ(t★)/p₂` of the half-normals, in
units of `σ⊥`; otherwise a single point, `(1, 0, 0, 0)`. Both forms keep the
mean temperature.
"""
@approx_ops @inline function _freezing_split(T_node, σ⊥, T_freeze)
    FT = typeof(T_node)
    z = zero(FT)
    if !(σ⊥ > ϵ_numerics(FT)) || !(abs(T_freeze - T_node) < FT(2.06) * σ⊥)
        return (one(FT), z, z, z)
    end
    t★ = (T_freeze - T_node) / σ⊥
    t_abs = abs(t★)
    q, φ★ = _normal_abs_tail_and_pdf(t_abs)
    p₁ = ifelse(t★ >= z, one(FT) - q, q)
    p₂ = one(FT) - p₁
    split = (p₁ > FT(0.02)) & (p₂ > FT(0.02))
    return (
        ifelse(split, p₁, one(FT)),
        ifelse(split, -φ★ / max(p₁, eps(FT)), z),
        ifelse(split, p₂, z),
        ifelse(split, φ★ / max(p₂, eps(FT)), z),
    )
end

"""
    NodeCondensate(λ, α)

Functor `S′ ↦ max(0, λ + α S′)`, the reconstructed condensate of a node, for
`_compact_rule_mean`.
"""
struct NodeCondensate{FT}
    λ::FT
    α::FT
end
@inline (f::NodeCondensate)(S′) = max(zero(f.λ), f.λ + f.α * S′)

"""
    _continuous_lagrange(q_c, σ)

Lagrange multiplier `λ` of the continuous truncated-Gaussian constraint
`E[max(0, λ + S′)] = q_c`, `S′ ~ N(0, σ²)`: the seed of `_compute_z` refined
by two further Newton steps (which bring residuals to `≲ 3 × 10⁻⁷ σ`).
"""
@approx_ops @inline function _continuous_lagrange(q_c, σ)
    FT = typeof(q_c)
    C = q_c / σ
    z = _compute_z(C)
    for _ in 1:2
        φz = normal_pdf(z)
        Φz = normal_cdf(z, φz)
        z_new = (C - φz) / max(Φz, ϵ_numerics(FT))
        z = ifelse(Φz > ϵ_numerics(FT), z_new, z)
    end
    return z * σ
end

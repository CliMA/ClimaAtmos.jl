@inline _svector4(q::BMT.Condensates1M{FT}) where {FT} =
    SA.SVector{4, FT}(q.q_lcl, q.q_icl, q.q_rai, q.q_sno)

# `BMT.coupled_step_1m` for species, inflows, and decay rates held as
# `SVector{4}`s ordered `(lcl, icl, rai, sno)`. The function is compiled once
# per constraint and parameter set and called from each cell and quadrature
# node, which keeps the step out of the body of every caller.
@noinline function _coupled_step_1m(
    constraint,
    vmp,
    vtps,
    ρ::FT,
    T::FT,
    w_air::FT,
    q_tot::FT,
    q::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    D_sed::SA.SVector{4, FT},
    dt::FT,
) where {FT <: AbstractFloat}
    step = BMT.coupled_step_1m(
        constraint,
        _unwrapped(vmp),
        _unwrapped(vtps),
        ρ,
        T,
        w_air,
        q_tot,
        BMT.Condensates1M(q[1], q[2], q[3], q[4]),
        S_in,
        D_sed,
        dt,
    )
    return (; q_new = _svector4(step.q_new), q_out = _svector4(step.q_out))
end

"""
    _cell_step_1m(constraint, mp, tps, ρ, T, w_air, q_tot, q, S_in, D_sed, dt)

Advance the four 1-moment species `q = SVector(q_lcl, q_icl, q_rai, q_sno)` of
one cell over `dt` with `BMT.coupled_step_1m`: the microphysics and the
sedimentation through the cell act together, with the inflow rates `S_in`
[kg/kg/s] from the cell above and the decay rates `D_sed = w / dz` [1/s] of the
fall-out through the bottom face.

`constraint` is `BMT.FixedDensityEnergy()` for a grid-mean cell and
`BMT.FixedPressureEnthalpy()` for an EDMF subdomain. Returns `(; q_new, q_out)`:
the species at the end of the step and the mass of each that leaves through the
bottom face [kg/kg], both per unit mass of air at the start of the step.

A cell without condensate, inflow, or supersaturation is returned unchanged:
no process of the step acts on it.
"""
@inline function _cell_step_1m(
    constraint,
    vmp,
    vtps,
    ρ::FT,
    T::FT,
    w_air::FT,
    q_tot::FT,
    q::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    D_sed::SA.SVector{4, FT},
    dt::FT,
) where {FT <: AbstractFloat}
    mp = _unwrapped(vmp)
    tps = _unwrapped(vtps)
    if _is_inert_cell_1m(mp, tps, ρ, T, q_tot, q, S_in, D_sed)
        return (; q_new = q, q_out = zero(SA.SVector{4, FT}))
    end
    return _coupled_step_1m(
        constraint, vmp, vtps, ρ, T, w_air, q_tot, q, S_in, D_sed, dt,
    )
end

# Whether no process of the 1-moment step acts on a cell: it holds no cloud
# condensate, its precipitation is below the threshold of the process rates and
# does not fall, nothing enters from above, and its vapor is at or below
# saturation over the phase that forms at `T` (or cloud formation is disabled).
@inline function _is_inert_cell_1m(
    mp,
    tps,
    ρ::FT,
    T,
    q_tot,
    q,
    S_in,
    D_sed,
) where {FT}
    ϵ = FT(CMU.ϵ_numerics(FT))
    is_empty =
        (q[1] <= zero(FT)) &
        (q[2] <= zero(FT)) &
        (q[3] <= ϵ) &
        (q[4] <= ϵ) &
        (sum(S_in) <= zero(FT)) &
        (D_sed[3] <= zero(FT)) &
        (D_sed[4] <= zero(FT))
    is_empty || return false
    procs = mp.processes
    isnothing(procs.cloud_liquid_formation) &
    isnothing(procs.cloud_ice_formation) && return true
    q_sat = if T >= FT(TD.Parameters.T_freeze(tps))
        TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
    else
        TD.q_vap_saturation(tps, T, ρ, TD.Ice())
    end
    return q_tot - sum(q) <= q_sat
end

"""
    _clear_sgs_mixed_phase_dry(thp, ρ, T, q_vap, T′T′)

Whether every node of the SGS quadrature of a cloud-free cell without an
equilibrium condensate (`λ_eq = -Inf`) is subsaturated, as `(is_dry, q_sat)`.
`q_sat` is the saturation specific humidity at `T` where it was evaluated and
`-1` otherwise.
"""
@inline function _clear_sgs_mixed_phase_dry(thp_u, ρ, T0, q_v0, T′T′)
    FT = typeof(ρ)
    T_freeze = FT(TD.Parameters.T_freeze(thp_u))
    T_icenuc = FT(TD.Parameters.T_icenuc(thp_u))
    σ_T = sqrt(max(T′T′, zero(FT)))
    # With zero cloud, `λ_eq == -Inf`, and no active precipitation shaft, all
    # three `S′` edges lie at `+Inf` (`S′ = 0`); a `2.5 σ_T` margin covers
    # `_freezing_split` (`p₁, p₂ > 0.02 ⇒ |t| < 2.42`).
    ΔT_bound = FT(2.5) * σ_T
    if (T0 - ΔT_bound >= T_freeze) | (T0 + ΔT_bound <= T_icenuc)
        return (true, FT(-1))
    end
    q_sat0 = TD.q_vap_saturation(thp_u, T0, ρ)
    mu_S = q_v0 - q_sat0
    Δq_ls_max = if σ_T <= ϵ_numerics(FT)
        max(zero(FT), q_sat0 - TD.q_vap_saturation(thp_u, T0, ρ, TD.Ice()))
    else
        T_lo = max(T_icenuc, T0 - ΔT_bound)
        T_hi = min(T_freeze, T0 + ΔT_bound)
        q_sl_hi = TD.q_vap_saturation(thp_u, T_hi, ρ, TD.Liquid())
        q_sl_lo = TD.q_vap_saturation(thp_u, T_lo, ρ, TD.Liquid())
        q_si_lo = TD.q_vap_saturation(thp_u, T_lo, ρ, TD.Ice())
        q_sl_hi * max(zero(FT), one(FT) - q_si_lo / max(q_sl_lo, floatmin(FT)))
    end
    return (mu_S + Δq_ls_max <= zero(FT), q_sat0)
end

"""
    _sgs_cell_step_1m(
        constraint, sgs_quad, sgs_opts, mp, tps, ρ, T, w_air, q_tot, q, S_in,
        D_sed, T′T′, q′q′, corr_Tq, sgs_moments, α_sgs, precip_frac, dt,
    )

`_cell_step_1m` averaged over the subgrid distribution of temperature and total
water of the cell: one `BMT.coupled_step_1m` step at each node of the
conditional quadrature rule (`_compact_conditional_rule`), with the weighted
mean of the results as `(; q_new, q_out)`.

Each node has its own temperature, total water, and cloud condensate
(`sgs_local_condensate`). The precipitation and its inflow are placed inside
the precipitation shaft of area fraction `precip_frac`
(`sgs_placement_factor`), and the cloud inflow and the decay rates `D_sed` are
those of the cell. A node without condensate, inflow, or supersaturation takes
no step.

`T′T′`, `q′q′`, `corr_Tq`, `sgs_moments`, and `α_sgs` are the subgrid moments
of the cell (`set_covariance_cache!`).
"""
@inline function _sgs_cell_step_1m(
    constraint,
    sgs_quad,
    sgs_opts::SGSMicrophysicsOptions{FT},
    vmp,
    vtps,
    ρ::FT,
    T0::FT,
    w_air::FT,
    q_tot0::FT,
    q0::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    D_sed::SA.SVector{4, FT},
    T′T′::FT,
    q′q′::FT,
    corr_Tq::FT,
    sgs_moments,
    α_sgs::FT,
    precip_frac::FT,
    dt::FT,
) where {FT <: AbstractFloat}
    thp_u = _unwrapped(vtps)
    q0_p = max.(q0, zero(FT))
    S_in_p = max.(S_in, zero(FT))
    D_sed_p = max.(D_sed, zero(FT))
    q_v0 = max(zero(FT), q_tot0 - sum(q0_p))
    a_p = max(precip_frac, sgs_opts.precip_frac_floor)
    ϵ_cm = FT(CMU.ϵ_numerics(FT))
    λ_eq = FT(sgs_moments.λ_eq)
    q_c = q0_p[1] + q0_p[2]
    q_precip0 = q0_p[3] + q0_p[4]

    q_sat0 = FT(-1)
    if (q_c <= zero(FT)) &
       (q_precip0 <= ϵ_cm * a_p) &
       (sum(S_in_p) <= zero(FT)) &
       (D_sed_p[3] <= zero(FT)) &
       (D_sed_p[4] <= zero(FT)) &
       (λ_eq == FT(-Inf))
        is_dry, q_sat0 = _clear_sgs_mixed_phase_dry(thp_u, ρ, T0, q_v0, T′T′)
        is_dry && return (; q_new = q0_p, q_out = zero(SA.SVector{4, FT}))
    end
    return _sgs_cell_step_1m_active(
        constraint,
        sgs_quad,
        sgs_opts,
        vmp,
        vtps,
        ρ,
        T0,
        w_air,
        q_tot0,
        q0_p,
        S_in_p,
        D_sed_p,
        T′T′,
        q′q′,
        corr_Tq,
        sgs_moments,
        α_sgs,
        a_p,
        q_sat0,
        dt,
    )
end

@noinline function _sgs_cell_step_1m_active(
    constraint,
    sgs_quad,
    sgs_opts::SGSMicrophysicsOptions{FT},
    vmp,
    vtps,
    ρ::FT,
    T0::FT,
    w_air::FT,
    q_tot0::FT,
    q0_p::SA.SVector{4, FT},
    S_in_p::SA.SVector{4, FT},
    D_sed_p::SA.SVector{4, FT},
    T′T′::FT,
    q′q′::FT,
    corr_Tq::FT,
    sgs_moments,
    α_sgs::FT,
    a_p::FT,
    q_sat0_in::FT,
    dt::FT,
) where {FT <: AbstractFloat}
    thp_u = _unwrapped(vtps)
    q_v0 = max(zero(FT), q_tot0 - sum(q0_p))
    ϵ_cm = FT(CMU.ϵ_numerics(FT))
    σ_S = FT(sgs_moments.sigma_S)
    λ_lagrange = FT(sgs_moments.λ_lagrange)
    λ_eq = FT(sgs_moments.λ_eq)
    q_c = q0_p[1] + q0_p[2]
    q_rai0 = q0_p[3]
    q_sno0 = q0_p[4]
    q_precip0 = q_rai0 + q_sno0
    q_sat0 = q_sat0_in >= zero(FT) ? q_sat0_in : TD.q_vap_saturation(thp_u, T0, ρ)

    λ = TD.liquid_fraction(thp_u, T0, q0_p[1], q0_p[2])
    mu_S = max(zero(FT), q_tot0) - q_sat0
    α_safe = max(α_sgs, ϵ_numerics(FT))
    t_a = ifelse(q_c > zero(FT), -λ_lagrange / α_safe, FT(Inf))
    t_e = -λ_eq
    β_precip = sgs_opts.precip_incloud_fraction
    z_tail = FT === Float32 ? FT(15) : FT(40)
    has_precip_shaft_split =
        (β_precip > zero(FT)) &
        (a_p < one(FT)) &
        ((q_precip0 > ϵ_cm * a_p) | ((S_in_p[3] + S_in_p[4]) > zero(FT)))
    single_node =
        (σ_S <= ϵ_numerics(FT)) &
        (T′T′ <= ϵ_numerics(FT)) &
        !has_precip_shaft_split &
        (!isfinite(t_a) | (abs(t_a) >= z_tail * σ_S)) &
        (!isfinite(t_e) | (abs(t_e) >= z_tail * σ_S))

    β_T = zero(FT)
    σ⊥ = zero(FT)
    rule = if single_node
        _compact_single_node_rule(FT)
    else
        t_p = if has_precip_shaft_split
            sgs_precip_shaft_threshold(a_p, σ_S)
        else
            FT(Inf)
        end
        β_T = sgs_temperature_regression(thp_u, T0, ρ, σ_S, T′T′, q′q′, corr_Tq)
        σ⊥ = sgs_temperature_spread_at_fixed_excess(T′T′, β_T, σ_S)
        _compact_conditional_rule(σ_S, t_a, t_e, t_p)
    end

    g = _compact_rule_mean(NodeCondensate(λ_lagrange, α_safe), rule)
    s = ifelse(
        q_c > zero(FT),
        ifelse(g > zero(FT), q_c / max(g, floatmin(FT)), one(FT)),
        zero(FT),
    )
    λ_scaled = s * λ_lagrange
    α_scaled = s * α_safe
    shaft_frac = ifelse(
        β_precip > zero(FT),
        _compact_rule_shaft_fraction(rule),
        one(FT),
    )

    T_freeze = FT(TD.Parameters.T_freeze(thp_u))
    T_icenuc = FT(TD.Parameters.T_icenuc(thp_u))
    T_min = sgs_quad.T_min
    q_max = sgs_quad.q_max

    # The nodes with a positive weight and an active step share one call site
    # of `_coupled_step_1m`: the inner loop advances each lane of a warp to
    # its next such node (past dry nodes, and through the two temperatures of a
    # freezing split), so the lanes take the step together.
    q_new_acc = zero(SA.SVector{4, FT})
    q_out_acc = zero(SA.SVector{4, FT})
    k = Int32(1)
    has_p2 = false
    w2_pend = zero(FT)
    T2_pend = zero(FT)
    Sp2_pend = zero(FT)
    sh2_pend = zero(FT)

    while true
        found = false
        w_pt = zero(FT)
        T_hat = zero(FT)
        q_tot_hat = zero(FT)
        q_hat = zero(SA.SVector{4, FT})
        S_in_hat = zero(SA.SVector{4, FT})

        while has_p2 | (k <= Int32(8))
            if has_p2
                has_p2 = false
                w_cand = w2_pend
                T_cand = T2_pend
                Sp_cand = Sp2_pend
                sh_cand = sh2_pend
            else
                idx = k
                k += Int32(1)
                w_nd = _select_tuple8(idx, rule.w)
                w_nd > zero(FT) || continue
                Sp_nd = _select_tuple8(idx, rule.S′)
                sh_bit =
                    ((rule.shaft_mask >> UInt32(idx - Int32(1))) & UInt8(1)) !=
                    UInt8(0)
                sh_nd = ifelse(sh_bit, one(FT), zero(FT))
                T_nd = max(T_min, muladd(β_T, Sp_nd, T0))
                (p₁, t₁, p₂, t₂) = _freezing_split(T_nd, σ⊥, T_freeze)
                w₁ = w_nd * p₁
                w₂ = w_nd * p₂
                if w₂ > zero(FT)
                    has_p2 = true
                    w2_pend = w₂
                    T2_pend = max(T_min, muladd(t₂, σ⊥, T_nd))
                    Sp2_pend = Sp_nd
                    sh2_pend = sh_nd
                end
                w₁ > zero(FT) || continue
                w_cand = w₁
                T_cand = max(T_min, muladd(t₁, σ⊥, T_nd))
                Sp_cand = Sp_nd
                sh_cand = sh_nd
            end

            q_sat_hat =
                T_cand == T0 ? q_sat0 :
                TD.q_vap_saturation(thp_u, T_cand, ρ)
            q_tot_h = clamp(q_sat_hat + mu_S + Sp_cand, zero(FT), q_max)
            S_prime = q_tot_h - q_sat_hat - mu_S
            shifted_excess = max(zero(FT), muladd(α_scaled, S_prime, λ_scaled))
            q_lcl_hat, q_icl_hat = sgs_local_condensate(
                λ,
                shifted_excess,
                sgs_opts.ξ_liq,
                sgs_opts.ξ_ice,
                q0_p[1],
                q0_p[2],
            )
            q_c_eq_hat = max(zero(FT), λ_eq + S_prime)
            S_raw_cloud = q_tot_h - q_precip0 - q_sat_hat
            S_eff_cloud = ifelse(
                q_c_eq_hat > zero(FT),
                q_c_eq_hat,
                min(zero(FT), S_raw_cloud),
            )
            q_tot_eff = max(zero(FT), q_sat_hat + S_eff_cloud + q_precip0)

            φ_p = ifelse(
                β_precip > zero(FT),
                sgs_placement_factor(β_precip, sh_cand, shaft_frac),
                one(FT),
            )
            shift = (φ_p - one(FT)) * q_precip0
            q_rai_hat = q_rai0 * φ_p
            q_sno_hat = q_sno0 * φ_p
            q_cond_hat = q_lcl_hat + q_icl_hat + q_rai_hat + q_sno_hat
            q_tot_cand = max(q_cond_hat, q_tot_eff + shift)
            S_in_cand = SA.SVector{4, FT}(
                S_in_p[1],
                S_in_p[2],
                S_in_p[3] * φ_p,
                S_in_p[4] * φ_p,
            )

            if (q_lcl_hat <= zero(FT)) &
               (q_icl_hat <= zero(FT)) &
               (q_rai_hat <= ϵ_cm) &
               (q_sno_hat <= ϵ_cm) &
               (sum(S_in_cand) <= zero(FT))
                # `q_sat_hat` is the saturation over liquid at and above
                # freezing and that over ice at and below `T_icenuc`.
                q_sat_min = if (T_cand >= T_freeze) | (T_cand <= T_icenuc)
                    q_sat_hat
                else
                    TD.q_vap_saturation(thp_u, T_cand, ρ, TD.Ice())
                end
                if q_tot_cand - q_cond_hat <= q_sat_min
                    # A dry node takes no step; precipitation below the
                    # threshold of the process rates falls out of it.
                    q_stay = SA.SVector{4, FT}(
                        zero(FT),
                        zero(FT),
                        q_rai_hat * exp(-D_sed_p[3] * dt),
                        q_sno_hat * exp(-D_sed_p[4] * dt),
                    )
                    q_fall = SA.SVector{4, FT}(
                        zero(FT),
                        zero(FT),
                        q_rai_hat - q_stay[3],
                        q_sno_hat - q_stay[4],
                    )
                    q_new_acc = q_new_acc + q_stay .* w_cand
                    q_out_acc = q_out_acc + q_fall .* w_cand
                    continue
                end
            end

            w_pt = w_cand
            T_hat = T_cand
            q_tot_hat = q_tot_cand
            q_hat =
                SA.SVector{4, FT}(q_lcl_hat, q_icl_hat, q_rai_hat, q_sno_hat)
            S_in_hat = S_in_cand
            found = true
            break
        end
        found || break

        step = _coupled_step_1m(
            constraint, vmp, vtps, ρ, T_hat, w_air, q_tot_hat, q_hat, S_in_hat,
            D_sed_p, dt,
        )
        q_new_acc = q_new_acc + step.q_new .* w_pt
        q_out_acc = q_out_acc + step.q_out .* w_pt
    end

    q_new = max.(q_new_acc, zero(FT))
    q_out = max.(q_out_acc, zero(FT))

    # The nodes condense against their own vapor, so their mean can draw more
    # than the cell vapor `q_v0`. Cap total final condensate plus outflow at
    # the cell water budget `q_budget`, keeping species in reverse priority
    # (sedimentation outflow, rain, snow, then cloud liquid and ice
    # proportionally) — equivalent to returning excess from cloud, snow, rain,
    # and outflow without floating-point cancellation against large node sums.
    z = zero(FT)
    q_budget = q_v0 + sum(q0_p) + sum(S_in_p .* dt)
    if sum(q_new) + sum(q_out) > q_budget
        rem = q_budget

        q_out_sum = sum(q_out)
        keep_out = min(q_out_sum, rem)
        scale_out = ifelse(
            q_out_sum > floatmin(FT),
            keep_out / max(q_out_sum, floatmin(FT)),
            z,
        )
        q_out = ifelse(keep_out < q_out_sum, q_out .* scale_out, q_out)
        rem = max(z, rem - keep_out)

        q_rai_adj = min(q_new[3], rem)
        rem = max(z, rem - q_rai_adj)

        q_sno_adj = min(q_new[4], rem)
        rem = max(z, rem - q_sno_adj)

        q_cld_sum = q_new[1] + q_new[2]
        keep_cld = min(q_cld_sum, rem)
        scale_cld = ifelse(
            q_cld_sum > floatmin(FT),
            keep_cld / max(q_cld_sum, floatmin(FT)),
            z,
        )
        q_new = SA.SVector{4, FT}(
            ifelse(keep_cld < q_cld_sum, q_new[1] * scale_cld, q_new[1]),
            ifelse(keep_cld < q_cld_sum, q_new[2] * scale_cld, q_new[2]),
            q_rai_adj,
            q_sno_adj,
        )
    end
    return (; q_new, q_out)
end

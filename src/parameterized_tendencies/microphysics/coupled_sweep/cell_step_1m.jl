@inline _svector4(q::MS.Condensates1M{FT}) where {FT} =
    SA.SVector{4, FT}(q.q_lcl, q.q_icl, q.q_rai, q.q_sno)

# 1-moment `MS.coupled_step` for species, inflows, and decay rates held as
# `SVector{4}`s ordered `(lcl, icl, rai, sno)`. The function is compiled once
# per constraint and parameter set and called from each cell and quadrature
# node, which keeps the step out of the body of every caller.
@noinline function _coupled_step_1m(
    constraint,
    mp,
    tps,
    ρ::FT,
    T::FT,
    w_air::FT,
    q_tot::FT,
    q::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    D_sed::SA.SVector{4, FT},
    dt::FT,
) where {FT <: AbstractFloat}
    step = MS.coupled_step(
        MS.Microphysics1Moment(),
        constraint,
        mp,
        tps,
        ρ,
        T,
        w_air,
        q_tot,
        MS.Condensates1M(q[1], q[2], q[3], q[4]),
        S_in,
        D_sed,
        dt,
    )
    return (; q_new = _svector4(step.q_new), q_out = _svector4(step.q_out))
end

"""
    _cell_step_1m(constraint, mp, tps, ρ, T, w_air, q_tot, q, S_in, D_sed, dt)

Advance the four 1-moment species `q = SVector(q_lcl, q_icl, q_rai, q_sno)` of
one cell over `dt` with `MS.coupled_step`: the microphysics and the
sedimentation through the cell act together, with the inflow rates `S_in`
[kg/kg/s] from the cell above and the decay rates `D_sed = w / dz` [1/s] of the
fall-out through the bottom face.

`constraint` is `MS.FixedDensityEnergy()` for a grid-mean or EDMF environment
cell and `MS.FixedPressureEnthalpy()` for an EDMF updraft. Returns `(; q_new, q_out)`:
the species at the end of the step and the mass of each that leaves through the
bottom face [kg/kg], both per unit mass of air at the start of the step.

A cell without condensate, inflow, or supersaturation is returned unchanged:
no process of the step acts on it.
"""
@inline function _cell_step_1m(
    constraint,
    mp,
    tps,
    ρ::FT,
    T::FT,
    w_air::FT,
    q_tot::FT,
    q::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    D_sed::SA.SVector{4, FT},
    dt::FT,
) where {FT <: AbstractFloat}
    if _is_inert_cell_1m(mp, tps, ρ, T, q_tot, q, S_in, D_sed)
        return (; q_new = q, q_out = zero(SA.SVector{4, FT}))
    end
    return _coupled_step_1m(
        constraint, mp, tps, ρ, T, w_air, q_tot, q, S_in, D_sed, dt,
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
    _is_empty_condensate_and_inflow(q, S_in, ϵ_numerics(FT)) &
    (D_sed[3] <= zero(FT)) &
    (D_sed[4] <= zero(FT)) || return false
    procs = mp.processes
    isnothing(procs.cloud_liquid_formation) &
    isnothing(procs.cloud_ice_formation) && return true
    return _is_subsaturated_clear_air(
        tps, ρ, T, q_tot - sum(q), Val(true), false,
    )
end

# Whether the equilibrium condensate `max(0, λ_eq + S′)` vanishes to IEEE
# precision at every node of `_compact_conditional_rule`: true when `λ_eq = -Inf`
# or when `(-λ_eq) * (one(FT) / σ_S)` meets or exceeds `_normal_tail_cutoff(FT)`
# where `_normal_abs_tail_and_pdf` returns `(0, 0)`. The product `(-λ_eq) *
# (one(FT) / σ_S)` must remain bitwise identical to `b₁ * inv_σ` in
# `_compact_conditional_rule`.
@inline function _sgs_equilibrium_cloud_absent(sgs_moments, ::Type{FT}) where {FT}
    λ_eq = FT(sgs_moments.λ_eq)
    λ_eq == FT(-Inf) && return true
    λ_eq < zero(FT) || return false
    σ_S = FT(sgs_moments.sigma_S)
    return (-λ_eq) * (one(FT) / σ_S) >= _normal_tail_cutoff(FT)
end

"""
    _clear_sgs_mixed_phase_dry(thp, ρ, T, q_vap, T′T′, λ_eq)

Whether every node of the SGS quadrature of a cloud-free cell whose equilibrium
condensate tail vanishes (`_sgs_equilibrium_cloud_absent`) is subsaturated, as
`(is_dry, q_sat)`. `q_sat` is the saturation specific humidity at `T` where it
was evaluated and `-1` otherwise.
"""
@inline function _clear_sgs_mixed_phase_dry(thp_u, ρ, T0, q_v0, T′T′, λ_eq)
    FT = typeof(ρ)
    T_freeze = FT(TD.Parameters.T_freeze(thp_u))
    T_icenuc = FT(TD.Parameters.T_icenuc(thp_u))
    σ_T = sqrt(max(T′T′, zero(FT)))
    # With zero cloud, negligible equilibrium tail (`_sgs_equilibrium_cloud_absent`),
    # and no active precipitation shaft, the quadrature collapses to a single
    # `S′ = 0` point; a `2.5 σ_T` margin covers `_freezing_split`
    # (`p₁, p₂ > 0.02 ⇒ |t| < 2.42`).
    ΔT_bound = FT(2.5) * σ_T
    if (T0 - ΔT_bound >= T_freeze) | (T0 + ΔT_bound <= T_icenuc)
        return (true, FT(-1))
    end
    q_sat0 = TD.q_vap_saturation(thp_u, T0, ρ)
    mu_S = q_v0 - q_sat0
    # The `σ_T <= ϵ` branch evaluates every node at `T0` (`S′ = 0`), so no
    # finite-`λ_eq` clamp guard is needed there.
    Δq_ls_max = if σ_T <= ϵ_numerics(FT)
        max(zero(FT), q_sat0 - TD.q_vap_saturation(thp_u, T0, ρ, TD.Ice()))
    else
        T_lo = max(T_icenuc, T0 - ΔT_bound)
        T_hi = min(T_freeze, T0 + ΔT_bound)
        q_sl_hi = TD.q_vap_saturation(thp_u, T_hi, ρ, TD.Liquid())
        q_sl_lo = TD.q_vap_saturation(thp_u, T_lo, ρ, TD.Liquid())
        q_si_lo = TD.q_vap_saturation(thp_u, T_lo, ρ, TD.Ice())
        # Guard against a finite `λ_eq` when a cold freezing-split node clamps
        # `q_tot_h = clamp(q_sat(T_cand) + mu_S, 0, q_max)` to `0`, shifting
        # `S′ = q_tot_h - q_sat(T_cand) - mu_S > 0` so `λ_eq + S′ > 0`.
        q_sat_lo_min = ifelse(T0 - ΔT_bound >= T_icenuc, q_si_lo, zero(FT))
        if λ_eq + max(zero(FT), q_sat0 - q_v0 - q_sat_lo_min) > zero(FT)
            return (false, q_sat0)
        end
        q_sl_hi * max(zero(FT), one(FT) - q_si_lo / max(q_sl_lo, floatmin(FT)))
    end
    return (mu_S + Δq_ls_max <= zero(FT), q_sat0)
end

# Exact 1-node (no shaft) or 2-node (shaft/non-shaft) rule for a cloud-free
# cell whose equilibrium cloud tail vanishes (`q_c <= 0` and
# `_sgs_equilibrium_cloud_absent`). Places the clear node in slot 1 and the shaft node
# in slot 3 (`shaft_mask = 0x04`), matching `_compact_conditional_rule`.
@inline function _clear_precip_conditional_rule(
    σ_S::FT,
    a_p::FT,
    has_shaft::Bool,
) where {FT}
    z = zero(FT)
    has_shaft || return _compact_single_node_rule(FT)
    zp = sgs_precip_shaft_threshold(a_p, one(FT))
    (Qp, φp) = _normal_abs_tail_and_pdf(zp)
    (S1, w1, _, _) = _compact_conditional_interval_nodes(
        σ_S, FT(-Inf), zp, z, z, Qp, φp, false,
    )
    (S3, w3, _, _) = _compact_conditional_interval_nodes(
        σ_S, zp, FT(Inf), Qp, φp, z, z, false,
    )
    return _CompactConditionalRule{FT}(
        (S1, z, S3, z, z, z, z, z),
        (w1, z, w3, z, z, z, z, z),
        UInt8(0x04),
    )
end

# Prepare the conditional quadrature rule and cell-level scaling factors for an
# SGS 1M cell step.
@inline function _sgs_prepare_cell_rule(
    sgs_opts::SGSMicrophysicsOptions{FT},
    tps,
    ρ::FT,
    T0::FT,
    q_tot0::FT,
    q0_p::SA.SVector{4, FT},
    S_in_p::SA.SVector{4, FT},
    T′T′::FT,
    q′q′::FT,
    corr_Tq::FT,
    sgs_moments,
    α_sgs::FT,
    a_p::FT,
    q_sat0_in::FT,
    eq_cloud_absent::Bool,
) where {FT <: AbstractFloat}
    z = zero(FT)
    ϵ_cm = ϵ_numerics(FT)
    λ_eq = FT(sgs_moments.λ_eq)
    q_c = q0_p[1] + q0_p[2]
    q_rai0 = q0_p[3]
    q_sno0 = q0_p[4]
    q_precip0 = q_rai0 + q_sno0

    σ_S = FT(sgs_moments.sigma_S)
    λ_lagrange = FT(sgs_moments.λ_lagrange)
    q_sat0 = q_sat0_in >= z ? q_sat0_in : TD.q_vap_saturation(tps, T0, ρ)

    λ = TD.liquid_fraction(tps, T0, q0_p[1], q0_p[2])
    mu_S = max(z, q_tot0) - q_sat0
    α_safe = max(α_sgs, ϵ_cm)
    t_a = ifelse(q_c > z, -λ_lagrange / α_safe, FT(Inf))
    t_e = -λ_eq
    β_precip = sgs_opts.precip_incloud_fraction
    z_tail = _normal_tail_cutoff(FT)
    has_precip_shaft_split =
        (β_precip > z) &
        (a_p < one(FT)) &
        ((q_precip0 > ϵ_cm * a_p) | ((S_in_p[3] + S_in_p[4]) > z))
    single_node =
        (σ_S <= ϵ_cm) &
        (T′T′ <= ϵ_cm) &
        !has_precip_shaft_split &
        (!isfinite(t_a) | (abs(t_a) >= z_tail * σ_S)) &
        (!isfinite(t_e) | (abs(t_e) >= z_tail * σ_S))

    if single_node
        β_T = z
        σ⊥ = z
        rule = _compact_single_node_rule(FT)
    else
        β_T = sgs_temperature_regression(tps, T0, ρ, σ_S, T′T′, q′q′, corr_Tq)
        σ⊥ = sgs_temperature_spread_at_fixed_excess(T′T′, β_T, σ_S)
        rule = if (q_c <= z) & eq_cloud_absent
            _clear_precip_conditional_rule(σ_S, a_p, has_precip_shaft_split)
        else
            t_p = has_precip_shaft_split ?
                sgs_precip_shaft_threshold(a_p, σ_S) : FT(Inf)
            _compact_conditional_rule(σ_S, t_a, t_e, t_p)
        end
    end

    g =
        q_c > z ?
        _compact_rule_mean(NodeCondensate(λ_lagrange, α_safe), rule) : z
    s = ifelse(
        q_c > z,
        ifelse(g > z, q_c / max(g, floatmin(FT)), one(FT)),
        z,
    )
    λ_scaled = s * λ_lagrange
    α_scaled = s * α_safe
    shaft_frac =
        ifelse(β_precip > z, _compact_rule_shaft_fraction(rule), one(FT))
    return (;
        rule,
        β_T,
        σ⊥,
        q_sat0,
        mu_S,
        λ,
        λ_scaled,
        α_scaled,
        β_precip,
        shaft_frac,
        λ_eq,
        q_precip0,
        q_rai0,
        q_sno0,
    )
end

# Construct the local state of one post-freezing-split SGS quadrature node and
# test the exact dry-node shortcut.
@inline function _sgs_prepare_node_candidate(
    sgs_opts::SGSMicrophysicsOptions{FT},
    sgs_quad,
    tps,
    ρ::FT,
    T0::FT,
    q0_p::SA.SVector{4, FT},
    S_in_p::SA.SVector{4, FT},
    D_sed_p::SA.SVector{4, FT},
    dt::FT,
    prep,
    T_cand::FT,
    Sp_cand::FT,
    sh_cand::FT,
    T_freeze::FT,
    T_icenuc::FT,
) where {FT <: AbstractFloat}
    z = zero(FT)
    ϵ_cm = ϵ_numerics(FT)
    q_sat_hat = T_cand == T0 ? prep.q_sat0 : TD.q_vap_saturation(tps, T_cand, ρ)
    q_tot_h = clamp(q_sat_hat + prep.mu_S + Sp_cand, z, sgs_quad.q_max)
    S_prime = q_tot_h - q_sat_hat - prep.mu_S
    shifted_excess = max(z, muladd(prep.α_scaled, S_prime, prep.λ_scaled))
    q_lcl_hat, q_icl_hat = sgs_local_condensate(
        prep.λ,
        shifted_excess,
        sgs_opts.ξ_liq,
        sgs_opts.ξ_ice,
        q0_p[1],
        q0_p[2],
    )
    q_c_eq_hat = max(z, prep.λ_eq + S_prime)
    S_raw_cloud = q_tot_h - prep.q_precip0 - q_sat_hat
    S_eff_cloud = ifelse(q_c_eq_hat > z, q_c_eq_hat, min(z, S_raw_cloud))
    q_tot_eff = max(z, q_sat_hat + S_eff_cloud + prep.q_precip0)

    φ_p = ifelse(
        prep.β_precip > z,
        sgs_placement_factor(prep.β_precip, sh_cand, prep.shaft_frac),
        one(FT),
    )
    shift = (φ_p - one(FT)) * prep.q_precip0
    q_rai_hat = prep.q_rai0 * φ_p
    q_sno_hat = prep.q_sno0 * φ_p
    q_cond_hat = q_lcl_hat + q_icl_hat + q_rai_hat + q_sno_hat
    q_tot_cand = max(q_cond_hat, q_tot_eff + shift)
    S_in_cand = SA.SVector{4, FT}(
        S_in_p[1],
        S_in_p[2],
        S_in_p[3] * φ_p,
        S_in_p[4] * φ_p,
    )

    if (q_lcl_hat <= z) &
       (q_icl_hat <= z) &
       (q_rai_hat <= ϵ_cm) &
       (q_sno_hat <= ϵ_cm) &
       (sum(S_in_cand) <= z)
        # `q_sat_hat` is the saturation over liquid at and above freezing and
        # that over ice at and below `T_icenuc`.
        q_sat_min = if (T_cand >= T_freeze) | (T_cand <= T_icenuc)
            q_sat_hat
        else
            TD.q_vap_saturation(tps, T_cand, ρ, TD.Ice())
        end
        if q_tot_cand - q_cond_hat <= q_sat_min
            # A dry node takes no step; precipitation below the threshold of
            # the process rates falls out of it.
            q_stay = SA.SVector{4, FT}(
                z,
                z,
                q_rai_hat * exp(-D_sed_p[3] * dt),
                q_sno_hat * exp(-D_sed_p[4] * dt),
            )
            q_fall = SA.SVector{4, FT}(
                z,
                z,
                q_rai_hat - q_stay[3],
                q_sno_hat - q_stay[4],
            )
            z4 = zero(SA.SVector{4, FT})
            return (;
                is_dry = true,
                q_tot_cand = z,
                q_hat = z4,
                S_in_cand = z4,
                q_stay,
                q_fall,
            )
        end
    end
    z4 = zero(SA.SVector{4, FT})
    return (;
        is_dry = false,
        q_tot_cand,
        q_hat = SA.SVector{4, FT}(q_lcl_hat, q_icl_hat, q_rai_hat, q_sno_hat),
        S_in_cand,
        q_stay = z4,
        q_fall = z4,
    )
end

# Clamp the accumulated quadrature-mean `(q_new, q_out)` to be non-negative and
# bounded by the cell water budget `q_budget`, giving priority to the
# sedimentation outflow and then to the species in the order of
# `_cap_condensate_to_budget`.
@inline function _sgs_cap_accumulated_budget(
    q_new_acc::SA.SVector{4, FT},
    q_out_acc::SA.SVector{4, FT},
    q_budget::FT,
) where {FT <: AbstractFloat}
    z = zero(FT)
    q_new = max.(q_new_acc, z)
    q_out = max.(q_out_acc, z)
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
        if sum(q_new) > rem
            q_new, _ = _cap_condensate_to_budget(q_new, rem)
        end
    end
    return (; q_new, q_out)
end

# Entry of an SGS cell step: the inputs floored at zero, the precipitation
# fraction `a_p` floored at `precip_frac_floor`, the water budget `q_budget` of
# the cell, and the exact cell-level clear-air test. Where `is_dry`, no process
# acts at any quadrature node and the step returns `q0_p` with no outflow.
# `q_sat0_in` is the saturation specific humidity at `T0` where the test
# computed it, and negative elsewhere. `UseFastExit = false` skips the test.
@inline function sgs_cell_step_setup(
    sgs_opts::SGSMicrophysicsOptions{FT},
    tps,
    ρ::FT,
    T0::FT,
    q_tot0::FT,
    q0::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    D_sed::SA.SVector{4, FT},
    T′T′::FT,
    sgs_moments,
    precip_frac::FT,
    dt::FT,
    ::Val{UseFastExit} = Val(true),
) where {FT <: AbstractFloat, UseFastExit}
    z = zero(FT)
    ϵ_cm = ϵ_numerics(FT)
    q0_p = max.(q0, z)
    S_in_p = max.(S_in, z)
    D_sed_p = max.(D_sed, z)
    a_p = max(precip_frac, sgs_opts.precip_frac_floor)
    q_v0 = max(z, q_tot0 - sum(q0_p))
    q_budget = q_v0 + sum(q0_p) + sum(S_in_p .* dt)
    eq_cloud_absent = _sgs_equilibrium_cloud_absent(sgs_moments, FT)

    is_dry = false
    q_sat0_in = FT(-1)
    if UseFastExit &&
       ((q0_p[1] + q0_p[2]) <= z) &
       ((q0_p[3] + q0_p[4]) <= ϵ_cm * a_p) &
       (sum(S_in_p) <= z) &
       (D_sed_p[3] <= z) &
       (D_sed_p[4] <= z) &
       eq_cloud_absent
        is_dry, q_sat0_in = _clear_sgs_mixed_phase_dry(
            tps, ρ, T0, q_v0, T′T′, FT(sgs_moments.λ_eq),
        )
    end
    return (;
        is_dry, q0_p, S_in_p, D_sed_p, a_p, q_budget, q_sat0_in, eq_cloud_absent,
    )
end

# Weight, saturation-excess perturbation, and precipitation-shaft indicator
# (one inside the shaft, zero outside) of node `idx` of a conditional rule.
@inline function sgs_rule_node(rule, idx::Int32)
    w_nd = _select_tuple8(idx, rule.w)
    Sp_nd = _select_tuple8(idx, rule.S′)
    sh_bit =
        ((rule.shaft_mask >> UInt32(idx - Int32(1))) & UInt8(1)) != UInt8(0)
    sh_nd = ifelse(sh_bit, one(w_nd), zero(w_nd))
    return (w_nd, Sp_nd, sh_nd)
end

"""
    _sgs_cell_step_1m(
        constraint, sgs_quad, sgs_opts, mp, tps, ρ, T, w_air, q_tot, q, S_in,
        D_sed, T′T′, q′q′, corr_Tq, sgs_moments, α_sgs, precip_frac, dt,
        ::Val{UseFastExit} = Val(true),
    )

`_cell_step_1m` averaged over the subgrid distribution of temperature and total
water of the cell: one `MS.coupled_step` step at each node of the
conditional quadrature rule (`_compact_conditional_rule`), with the weighted
mean of the results as `(; q_new, q_out)`.

Each node has its own temperature, total water, and cloud condensate
(`sgs_local_condensate`). The precipitation and its inflow are placed inside
the precipitation shaft of area fraction `precip_frac`
(`sgs_placement_factor`), and the cloud inflow and the decay rates `D_sed` are
those of the cell. A node without condensate, inflow, or supersaturation takes
no step. Setting `UseFastExit = false` disables the cell-level clear-air
shortcut while keeping the exact same quadrature rule (used by tests to verify
bitwise equivalence).

`T′T′`, `q′q′`, `corr_Tq`, `sgs_moments`, and `α_sgs` are the subgrid moments
of the cell (`set_covariance_cache!`).
"""
@inline function _sgs_cell_step_1m(
    constraint,
    sgs_quad,
    sgs_opts::SGSMicrophysicsOptions{FT},
    mp,
    tps,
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
    ::Val{UseFastExit} = Val(true),
) where {FT <: AbstractFloat, UseFastExit}
    z = zero(FT)
    entry = sgs_cell_step_setup(
        sgs_opts, tps, ρ, T0, q_tot0, q0, S_in, D_sed, T′T′, sgs_moments,
        precip_frac, dt, Val(UseFastExit),
    )
    (; q0_p, S_in_p, D_sed_p, a_p, q_sat0_in, eq_cloud_absent) = entry
    entry.is_dry && return (; q_new = q0_p, q_out = zero(SA.SVector{4, FT}))

    prep = _sgs_prepare_cell_rule(
        sgs_opts, tps, ρ, T0, q_tot0, q0_p, S_in_p, T′T′, q′q′, corr_Tq,
        sgs_moments, α_sgs, a_p, q_sat0_in, eq_cloud_absent,
    )

    (; rule, β_T, σ⊥) = prep
    T_freeze = FT(TD.Parameters.T_freeze(tps))
    T_icenuc = FT(TD.Parameters.T_icenuc(tps))
    T_min = sgs_quad.T_min

    # The nodes with a positive weight and an active step share one call site
    # of `_coupled_step_1m`: the inner loop advances each lane of a warp to
    # its next such node (past dry nodes, and through the two temperatures of a
    # freezing split), so the lanes take the step together.
    q_new_acc = zero(SA.SVector{4, FT})
    q_out_acc = zero(SA.SVector{4, FT})
    k = Int32(1)
    has_p2 = false
    w2_pend = z
    T2_pend = z
    Sp2_pend = z
    sh2_pend = z

    while true
        found = false
        w_pt = z
        T_hat = z
        q_tot_hat = z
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
                (w_nd, Sp_nd, sh_nd) = sgs_rule_node(rule, idx)
                w_nd > z || continue
                T_nd = max(T_min, muladd(β_T, Sp_nd, T0))
                (p₁, t₁, p₂, t₂) = _freezing_split(T_nd, σ⊥, T_freeze)
                w₁ = w_nd * p₁
                w₂ = w_nd * p₂
                if w₂ > z
                    has_p2 = true
                    w2_pend = w₂
                    T2_pend = max(T_min, muladd(t₂, σ⊥, T_nd))
                    Sp2_pend = Sp_nd
                    sh2_pend = sh_nd
                end
                w₁ > z || continue
                w_cand = w₁
                T_cand = max(T_min, muladd(t₁, σ⊥, T_nd))
                Sp_cand = Sp_nd
                sh_cand = sh_nd
            end

            cand = _sgs_prepare_node_candidate(
                sgs_opts, sgs_quad, tps, ρ, T0, q0_p, S_in_p, D_sed_p, dt,
                prep, T_cand, Sp_cand, sh_cand, T_freeze, T_icenuc,
            )
            if cand.is_dry
                q_new_acc = q_new_acc + cand.q_stay .* w_cand
                q_out_acc = q_out_acc + cand.q_fall .* w_cand
                continue
            end

            w_pt = w_cand
            T_hat = T_cand
            q_tot_hat = cand.q_tot_cand
            q_hat = cand.q_hat
            S_in_hat = cand.S_in_cand
            found = true
            break
        end
        found || break

        step = _coupled_step_1m(
            constraint, mp, tps, ρ, T_hat, w_air, q_tot_hat, q_hat, S_in_hat,
            D_sed_p, dt,
        )
        q_new_acc = q_new_acc + step.q_new .* w_pt
        q_out_acc = q_out_acc + step.q_out .* w_pt
    end

    return _sgs_cap_accumulated_budget(q_new_acc, q_out_acc, entry.q_budget)
end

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

# Whether every projected node of a cloud-free cell whose equilibrium condensate
# tail vanishes (`_sgs_equilibrium_cloud_absent`) is subsaturated, given total
# water `q_tot0` and condensate `q_c0`. A freezing split followed by
# `project_sgs_nodes!` moves vapor between two nodes, so the test applies only to
# a single-node cell at the cell state: where the temperature has no spread, or
# freezing is at least `2.5 σ_T` away. The comparison matches `projected_node`. A
# cell that is not a state of moist air is not dry, so it reaches
# `check_projection_parent`.
@inline function _clear_projected_cell_dry(
    tps, ρ::FT, T0::FT, q_tot0::FT, q_c0::FT, T′T′::FT,
) where {FT}
    T_freeze = FT(TD.Parameters.T_freeze(tps))
    σ_T = sqrt(max(T′T′, zero(FT)))
    is_single_node =
        is_projection_parent(ρ, T0, q_tot0, q_c0) &
        ((σ_T <= ϵ_numerics(FT)) | (abs(T_freeze - T0) >= FT(2.5) * σ_T))
    q_v0 = max(zero(FT), q_tot0 - q_c0)
    v_step = max((q_v0 + q_c0) - q_c0, zero(FT))
    return is_single_node &&
           _is_subsaturated_clear_air(tps, ρ, T0, v_step, Val(true), false)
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

# Prepare the conditional quadrature rule of an SGS 1M cell step and the cell
# values from which `write_unprojected_nodes!` constructs the nodes.
@inline function _sgs_prepare_cell_rule(
    sgs_opts::SGSMicrophysicsOptions{FT},
    tps,
    ρ::FT,
    T0::FT,
    q0_p::SA.SVector{4, FT},
    S_in_p::SA.SVector{4, FT},
    T′T′::FT,
    q′q′::FT,
    corr_Tq::FT,
    sgs_moments,
    α_sgs::FT,
    a_p::FT,
    eq_cloud_absent::Bool,
) where {FT <: AbstractFloat}
    z = zero(FT)
    ϵ_cm = ϵ_numerics(FT)
    λ_eq = FT(sgs_moments.λ_eq)
    q_c = q0_p[1] + q0_p[2]
    q_precip0 = q0_p[3] + q0_p[4]

    σ_S = FT(sgs_moments.sigma_S)
    λ_lagrange = FT(sgs_moments.λ_lagrange)
    q_sat0 = TD.q_vap_saturation(tps, T0, ρ)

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

    return (;
        rule,
        β_T,
        σ⊥,
        q_sat0,
        λ_lagrange,
        α = α_safe,
        β_precip,
        λ_eq,
        q_precip0,
    )
end

# A dry node takes no step; precipitation below the threshold of the process
# rates falls out of it. Returns what stays and what falls.
@inline function _dry_node_step(q::SA.SVector{4, FT}, D_sed, dt) where {FT}
    z = zero(FT)
    q_stay = SA.SVector{4, FT}(
        z, z, q[3] * exp(-D_sed[3] * dt), q[4] * exp(-D_sed[4] * dt),
    )
    q_fall = SA.SVector{4, FT}(z, z, q[3] - q_stay[3], q[4] - q_stay[4])
    return (q_stay, q_fall)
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
# the cell, and the exact cell-level clear-air test. The vapor `q_v0` is zero
# where the total water is below the condensate. Where `is_dry`, no process
# acts at any quadrature node and the step returns `q0_p` with no outflow. The
# inputs must be those of moist air (`check_projection_parent`).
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
) where {FT <: AbstractFloat}
    check_projection_parent(ρ, T0, q_tot0, q0, S_in)
    z = zero(FT)
    ϵ_cm = ϵ_numerics(FT)
    q0_p = max.(q0, z)
    S_in_p = max.(S_in, z)
    D_sed_p = max.(D_sed, z)
    a_p = max(precip_frac, sgs_opts.precip_frac_floor)
    q_v0 = max(z, q_tot0 - sum(q0_p))
    q_budget = q_v0 + sum(q0_p) + sum(S_in_p .* dt)
    eq_cloud_absent = _sgs_equilibrium_cloud_absent(sgs_moments, FT)

    is_clear =
        ((q0_p[1] + q0_p[2]) <= z) &
        ((q0_p[3] + q0_p[4]) <= ϵ_cm * a_p) &
        (sum(S_in_p) <= z) &
        (D_sed_p[3] <= z) &
        (D_sed_p[4] <= z) &
        eq_cloud_absent
    is_dry = is_clear && _clear_projected_cell_dry(tps, ρ, T0, q_tot0, sum(q0_p), T′T′)
    return (;
        is_dry, q_v0, q0_p, S_in_p, D_sed_p, a_p, q_budget, eq_cloud_absent,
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
    )

Average `_cell_step_1m` over the subgrid distribution of temperature and total
water of the cell, taking one `MS.coupled_step` step at each projected node of
the conditional quadrature rule (`_compact_conditional_rule`), and return the
weighted mean as `(; q_new, q_out)` [kg/kg].

Before stepping, `project_sgs_nodes!` projects the post-freezing-split nodes
onto the water, sedimentation inflow, and energy of the cell, falling back to
the single-node cell mean when no admissible multi-node state exists. A cell
colder than `sgs_quad.T_min` [K] takes its single step at that temperature. A
cell that is not a valid state of moist air (finite state, `ρ > 0` [kg/m³],
`T > 0`, dry-air floor retained) raises an error via `check_projection_parent`.
Cloud inflow [kg/(kg·s)] and decay rates `D_sed` [1/s] are those of the cell
over time step `dt` [s]. A node without condensate, inflow, or supersaturation
takes no step, and neither does a cloud-free cell whose nodes are all of this
kind (`sgs_cell_step_setup`).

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
) where {FT <: AbstractFloat}
    entry = sgs_cell_step_setup(
        sgs_opts, tps, ρ, T0, q_tot0, q0, S_in, D_sed, T′T′, sgs_moments,
        precip_frac, dt,
    )
    entry.is_dry && return (; q_new = entry.q0_p, q_out = zero(SA.SVector{4, FT}))

    prep = _sgs_prepare_cell_rule(
        sgs_opts, tps, ρ, T0, entry.q0_p, entry.S_in_p, T′T′, q′q′, corr_Tq,
        sgs_moments, α_sgs, entry.a_p, entry.eq_cloud_absent,
    )
    nodes = local_sgs_nodes(FT)
    projection = project_sgs_nodes!(
        nodes, constraint, sgs_quad, sgs_opts, tps, ρ, T0, entry, prep,
    )
    q_new = zero(SA.SVector{4, FT})
    q_out = zero(SA.SVector{4, FT})
    for n in 1:projection.M
        node = projected_node(nodes, n, projection, entry, tps, ρ, dt)
        if node.is_dry
            q_new = q_new + node.q_stay .* node.w
            q_out = q_out + node.q_fall .* node.w
        else
            step = _coupled_step_1m(
                constraint, mp, tps, ρ, node.T, w_air, node.q_tot, node.q, node.S_in,
                entry.D_sed_p, dt,
            )
            q_new = q_new + step.q_new .* node.w
            q_out = q_out + step.q_out .* node.w
        end
    end
    return _sgs_cap_accumulated_budget(q_new, q_out, entry.q_budget)
end

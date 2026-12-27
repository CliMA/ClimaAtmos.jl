# Project the 1-moment quadrature nodes before the microphysics step.
# Clipping negative vapor at individual nodes increases the mean vapor mass
# fraction. The projection redistributes vapor among nodes to preserve the
# cell mean, then adjusts their temperatures to conserve energy.
#
# The nodes of a cell are a `NamedTuple` of columns with one entry per node:
#   - `weight`: the quadrature weight, normalized by the projection;
#   - `temperature` [K];
#   - `cloud_water`: vapor plus cloud condensate before the projection;
#   - `cloud_excess`: the part of the saturation excess that holds cloud;
#   - `shaft`: one inside the precipitation shaft and zero outside;
#   - `q_lcl`, `q_icl`, `q_rai`, `q_sno`: the condensed species;
#   - `vapor`: the projected vapor.
# Water contents are in kg/kg. The columns are on the stack in the column sweep
# (`local_sgs_nodes`) and in the staging arrays in the worklist sweep
# (`staged_sgs_nodes`).

@inline function local_sgs_nodes(::Type{FT}) where {FT}
    column() = SA.MVector{WL_MAX_NODES, FT}(undef)
    return (;
        weight = column(),
        temperature = column(),
        cloud_water = column(),
        cloud_excess = column(),
        shaft = column(),
        q_lcl = column(),
        q_icl = column(),
        q_rai = column(),
        q_sno = column(),
        vapor = column(),
    )
end

Base.@propagate_inbounds node_species(nodes, n) =
    SA.SVector(nodes.q_lcl[n], nodes.q_icl[n], nodes.q_rai[n], nodes.q_sno[n])
Base.@propagate_inbounds function set_node_species!(nodes, n, q)
    nodes.q_lcl[n] = q[1]
    nodes.q_icl[n] = q[2]
    nodes.q_rai[n] = q[3]
    nodes.q_sno[n] = q[4]
    return nothing
end

"""
    is_projection_parent(ρ, T, q_tot, q)

Return whether a cell with density `ρ` [kg/m³], temperature `T` [K], total water
`q_tot` [kg/kg], and condensate `q` [kg/kg] can be the mean of quadrature nodes:
its state is finite, `ρ > 0`, `T > 0`, and vapor plus condensate leave a dry-air
mass fraction of at least `node_dry_air_floor`. The vapor is `max(0, q_tot − q)`:
total water below the condensate, such as a negative value that the column water
repair leaves, counts as no vapor.
"""
@inline function is_projection_parent(ρ::FT, T::FT, q_tot::FT, q::FT) where {FT}
    q_v = max(zero(FT), q_tot - q)
    return isfinite(ρ) & isfinite(T) & isfinite(q_tot) & isfinite(q) &
           (ρ > zero(FT)) & (T > zero(FT)) &
           (q_v + q <= one(FT) - node_dry_air_floor(FT))
end

# Stop on a cell whose nodes cannot be projected. The message is constant, as
# GPU kernels require.
@inline check_projection_parent(ρ, T, q_tot, q0, S_in) =
    is_projection_parent(ρ, T, q_tot, sum(max.(q0, zero(ρ)))) &
    isfinite(sum(q0)) & isfinite(sum(S_in)) ||
    error("The SGS node projection needs a finite cell state of moist air")

# Minimum dry-air mass fraction of a cell and of its nodes. The total water of a
# node is a rounded sum of vapor and four condensed species, which exceeds the
# exact sum by at most `2 eps(FT)`, so this floor keeps `1 − q_tot` positive.
@inline node_dry_air_floor(::Type{FT}) where {FT} = 4 * eps(FT)

# Smallest weight of a precipitation shaft that the nodes resolve. A cell
# without a precipitation fraction has a shaft of weight `eps(FT)` to within
# 1%, the fraction at which `sgs_precip_shaft_threshold` clamps; the factor 4
# places the bound above that weight.
@inline min_shaft_weight(::Type{FT}) where {FT} = 4 * eps(FT)

# ----------------------------------------------------------------------------
# Vapor
# ----------------------------------------------------------------------------

# Node `n` of the projection as `(w, x, U)`. The complement of a problem has the
# deficits `U − v` as its unknowns.
@inline function projection_node(node::F, n, is_complement) where {F}
    (w, x, U) = node(n)
    return (w, ifelse(is_complement, U - x, x), U)
end

# Mean of `clamp(x − λ, 0, U)` at `u = x_ref − λ`.
@inline function shifted_vapor_mean(node::F, M, is_complement, x_ref, u) where {F}
    s = zero(u)
    for n in 1:M
        (w, x, U) = projection_node(node, n, is_complement)
        d = x_ref - x
        h = d + U
        s += ifelse(u > d, w * ifelse(u >= h, U, u - d), zero(u))
    end
    return s
end

"""
    vapor_projection(node, M, target, capacity)

Find the common shift `λ` for which `vₙ = clamp(xₙ − λ, 0, Uₙ)` has weighted
mean `target`. This minimizes the weighted mean square change in vapor.
Use `projected_vapor` to evaluate the solution at each node.

For `n = 1, …, M`, `node(n)` returns the normalized weight `wₙ`, provisional
vapor mass fraction `xₙ`, and upper bound `Uₙ`. The weights are positive and
sum to one. The target lies between zero and `capacity = Σₙ wₙ Uₙ` [kg/kg].

The weighted mean is piecewise linear in `u = maximum(x) − λ`. Each node
starts to fill at `dₙ = maximum(x) − xₙ` and reaches its upper bound at
`dₙ + Uₙ`. The solver locates the interval containing the solution and
interpolates within it. Solving for `u` avoids cancellation for small vapor
amounts. For targets above half capacity, the solver uses the deficits
`Uₙ − vₙ`.

Return `(; is_complement, x_ref, u, Δu)`, with the shift `λ = x_ref − (u + Δu)`
of the vapor, or of the deficits where `is_complement`. The reference `x_ref` is
`maximum(x)`, zero where the provisional vapor needs no shift, and infinite where
all nodes are empty or, for the deficits, full.
"""
@inline function vapor_projection(node::F, M, target, capacity) where {F}
    z = zero(target)
    x_empty = typemax(target)
    target <= z && return (; is_complement = false, x_ref = x_empty, u = z, Δu = z)
    target >= capacity &&
        return (; is_complement = true, x_ref = x_empty, u = z, Δu = z)

    mean_clipped = z
    for n in 1:M
        (w, x, U) = node(n)
        mean_clipped += w * clamp(x, z, U)
    end
    mean_clipped == target && return (; is_complement = false, x_ref = z, u = z, Δu = z)

    is_complement = target > capacity / 2
    goal = ifelse(is_complement, capacity - target, target)
    x_max = typemin(target)
    u_hi = z
    for n in 1:M
        (_, x, _) = projection_node(node, n, is_complement)
        x_max = max(x_max, x)
    end
    for n in 1:M
        (_, x, U) = projection_node(node, n, is_complement)
        u_hi = max(u_hi, (x_max - x) + U)
    end
    u_lo = z
    # `u = max(x)` is `λ = 0`, at which the mean is known.
    is_bracketed = !is_complement & (z < x_max) & (x_max < u_hi)
    is_below = mean_clipped <= goal
    u_lo = ifelse(is_bracketed & is_below, x_max, u_lo)
    u_hi = ifelse(is_bracketed & !is_below, x_max, u_hi)
    # The points `dₙ` come first: the content of vapor is small compared with
    # the capacity of a node in the atmosphere, and they then exclude all `hₙ`.
    for i in 1:(2 * M)
        (_, x, U) = projection_node(node, i <= M ? i : i - M, is_complement)
        d = x_max - x
        h = d + U
        u = ifelse(i <= M, d, h)
        # The branch skips the sum over the nodes for the breakpoints outside
        # the bracket, which are most of them once the bracket is narrow.
        if (u_lo < u) & (u < u_hi)
            if shifted_vapor_mean(node, M, is_complement, x_max, u) <= goal
                u_lo = u
            else
                u_hi = u
            end
        end
    end
    # No breakpoint lies between `u_lo` and `u_hi`. A node is full, partly
    # filled, or empty by the same comparisons as in `projected_vapor`; `h` is
    # not rearranged, since a difference in rounding would misplace the node.
    W_partial = z
    mean_lo = z
    for n in 1:M
        (w, x, U) = projection_node(node, n, is_complement)
        d = x_max - x
        h = d + U
        is_full = h <= u_lo
        is_partial = !is_full & (d <= u_lo)
        W_partial += ifelse(is_partial, w, z)
        mean_lo += w * ifelse(is_full, U, ifelse(is_partial, min(u_lo - d, U), z))
    end
    Δu = ifelse(
        W_partial > z,
        clamp((goal - mean_lo) / W_partial, z, u_hi - u_lo),
        z,
    )
    return (; is_complement, x_ref = x_max, u = u_lo, Δu)
end

"""
    projected_vapor(solution, x, U)

Return the vapor specific humidity [kg/kg] of a node with unprojected vapor `x`
and capacity `U` from the `solution` of `vapor_projection`.
"""
@inline function projected_vapor(solution, x, U)
    (; is_complement, x_ref, u, Δu) = solution
    z = zero(x)
    d = x_ref - ifelse(is_complement, U - x, x)
    h = d + U
    y = ifelse(h <= u, U, ifelse(d <= u, clamp((u - d) + Δu, z, U), z))
    return ifelse(is_complement, clamp(U - y, z, U), y)
end

# Node `n` of the vapor projection of a cell, as `(w, x, U)`: the normalized
# weight, the cloud water less the cloud condensate, and what dry air and
# condensate leave of the unit mass.
struct CellVaporNode{N} <: Function
    nodes::N
end
@inline function (node::CellVaporNode)(n)
    (; nodes) = node
    @inbounds (w, q_cloud, q) =
        (nodes.weight[n], nodes.cloud_water[n], node_species(nodes, n))
    U = (one(w) - node_dry_air_floor(typeof(w))) - sum(q)
    return (w, q_cloud - (q[1] + q[2]), U)
end

# ----------------------------------------------------------------------------
# Energy
# ----------------------------------------------------------------------------

# Shift the temperatures of the nodes so that the mean of `c (T − T₀)` vanishes,
# with `c` the heat capacity at the constraint of the step (`_heat_capacity`),
# and contract them about `T₀` where the coldest node would fall below `T_min`.
# Internal energy and enthalpy are affine in temperature, so with the node means
# of vapor, liquid, and ice equal to those of the cell, the mean energy is then
# that of the cell.
@inline function recenter_node_temperatures!(nodes, M, constraint, tps, T0, T_min)
    C = zero(T0)
    CΔT = zero(T0)
    ΔT_min = typemax(T0)
    @inbounds for n in 1:M
        q = node_species(nodes, n)
        c = _heat_capacity(
            constraint, tps, nodes.vapor[n] + sum(q), q[1] + q[3], q[2] + q[4],
        )
        wc = nodes.weight[n] * c
        ΔT = nodes.temperature[n] - T0
        C += wc
        CΔT += wc * ΔT
        ΔT_min = min(ΔT_min, ΔT)
    end
    ΔT_mean = CΔT / C
    coldest = ΔT_min - ΔT_mean
    s = ifelse(
        coldest < zero(T0),
        min(one(T0), (T0 - T_min) / -coldest),
        one(T0),
    )
    @inbounds for n in 1:M
        ΔT = nodes.temperature[n] - T0
        nodes.temperature[n] = max(T_min, T0 + s * (ΔT - ΔT_mean))
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Nodes of a cell
# ----------------------------------------------------------------------------

# Construct the nodes after the freezing split. Compute cloud water from
# vapor and cloud condensate directly. Adding precipitation and subtracting
# it again can erase small vapor mass fractions through rounding. Returns the
# number of nodes `M`, the sums of their weights over the cell and the shaft,
# their largest cloud excess, and whether they are finite with weights that are
# not negative (`is_valid`).
@inline function write_unprojected_nodes!(
    nodes, sgs_quad, tps, ρ::FT, T0::FT, q_v0::FT, q0_p, prep,
) where {FT}
    z = zero(FT)
    (; rule, β_T, σ⊥, q_precip0) = prep
    (; T_min, q_max) = sgs_quad
    T_freeze = TD.Parameters.T_freeze(tps)
    q_cloud0 = q_v0 + (q0_p[1] + q0_p[2])
    M = 0
    is_valid = true
    (W, W_shaft) = (z, z)
    max_excess = z
    for idx in Int32(1):Int32(WL_RULE_NODES)
        (w_nd, Sp, shaft) = sgs_rule_node(rule, idx)
        # The checks precede the skip of slots without weight, so that they
        # see a NaN weight.
        is_valid &= isfinite(w_nd) & isfinite(Sp) & !(w_nd < z)
        w_nd > z || continue
        T_nd = max(T_min, muladd(β_T, Sp, T0))
        (p₁, t₁, p₂, t₂) = _freezing_split(T_nd, σ⊥, T_freeze)
        for split in 1:2
            w = split == 1 ? w_nd * p₁ : w_nd * p₂
            t = split == 1 ? t₁ : t₂
            is_valid &= isfinite(w) & isfinite(t) & !(w < z)
            w > z || continue
            T = max(T_min, muladd(t, σ⊥, T_nd))
            q_sat = T == T0 ? prep.q_sat0 : TD.q_vap_saturation(tps, T, ρ)
            q_cloud_raw = q_cloud0 + (q_sat - prep.q_sat0) + Sp
            q_cloud = clamp(q_cloud_raw, -q_precip0, q_max - q_precip0)
            S′ = Sp + (q_cloud - q_cloud_raw)
            excess = max(z, muladd(prep.α, S′, prep.λ_lagrange))
            q_c_eq = max(z, prep.λ_eq + S′)
            S_eff = ifelse(q_c_eq > z, q_c_eq, min(z, q_cloud - q_sat))
            is_valid &= isfinite(T) & isfinite(q_cloud_raw) & isfinite(excess)
            M += 1
            @inbounds begin
                nodes.cloud_water[M] = max(-q_precip0, q_sat + S_eff)
                nodes.temperature[M] = T
                nodes.cloud_excess[M] = excess
                nodes.shaft[M] = shaft
                nodes.weight[M] = w
            end
            W += w
            W_shaft += w * shaft
            max_excess = max(max_excess, excess)
        end
    end
    return (; M, W, W_shaft, max_excess, is_valid)
end

# Cloud condensate of a node: a fraction `ξ` of the content `q0` of the cell is
# uniform, and the rest is proportional to the excess of the node, relative to
# its mean `e`.
@inline node_cloud_condensate(q0, ξ, e) = ifelse(
    q0 > zero(q0),
    ifelse(ξ == one(ξ), q0, q0 * ((one(ξ) - ξ) * e + ξ)),
    zero(q0),
)

"""
    project_sgs_nodes!(
        nodes, constraint, sgs_quad, sgs_opts, tps, ρ, T0, entry, prep,
    )

Populate `nodes` with the [Projected quadrature nodes](@ref) for a cell of
density `ρ` [kg/m³] and temperature `T0` [K]. `sgs_cell_step_setup` validates the
cell and supplies `entry`; `_sgs_prepare_cell_rule` supplies `prep`.

The weighted means of vapor, each condensed species, and each sedimentation
inflow match the cell values to roundoff. The projection keeps vapor nonnegative
and temperatures at or above `sgs_quad.T_min`. The `constraint` selects
conservation of internal energy at fixed density or enthalpy at fixed pressure.

Return `(; M, φ_shaft, φ_clear)`. `M` is the number of nodes. `φ_shaft` and
`φ_clear` scale precipitation inflow inside and outside the shaft.
`projected_node` reads the resulting weights, temperatures, water mass
fractions, and shaft indicators from `nodes`.

If the rule cannot represent the cell, `nodes` holds one node with the water of
the cell at `max(T0, sgs_quad.T_min)`. This occurs where the cell is colder than
`sgs_quad.T_min`, a node is not finite, the weights are negative or do not sum
to one, a cell with cloud condensate has no node with positive cloud excess, or
the nodes have no room for the vapor of the cell.
"""
@inline function project_sgs_nodes!(
    nodes, constraint, sgs_quad, sgs_opts::SGSMicrophysicsOptions{FT}, tps, ρ::FT,
    T0::FT, entry, prep,
) where {FT}
    z = zero(FT)
    (; q0_p, q_v0) = entry
    # Nodes at or above `T_min` cannot average to a colder cell, and the rates
    # of the step are not finite far below it; its node is at `T_min`.
    T0 < sgs_quad.T_min &&
        return write_parent_node!(nodes, sgs_quad.T_min, q_v0, q0_p)

    # Tolerance of the sum of the weights before their normalization.
    weight_tolerance = FT === Float32 ? FT(1e-3) : FT(1e-10)
    (; M, W, W_shaft, max_excess, is_valid) =
        write_unprojected_nodes!(nodes, sgs_quad, tps, ρ, T0, q_v0, q0_p, prep)
    is_valid & (M > 1) & (abs(W - one(FT)) <= weight_tolerance) ||
        return write_parent_node!(nodes, T0, q_v0, q0_p)

    inv_W = one(FT) / W
    needs_excess =
        ((q0_p[1] > z) & (sgs_opts.ξ_liq < one(FT))) |
        ((q0_p[2] > z) & (sgs_opts.ξ_ice < one(FT)))
    # Scale the excess by its maximum before weighting so that the product
    # neither underflows nor drops to subnormal precision. The division keeps
    # the ratio in `[0, 1]` even when `max_excess` is subnormal.
    excess_scale = ifelse(max_excess > z, max_excess, one(FT))
    W_excess = z
    @inbounds for n in 1:M
        W_excess += nodes.weight[n] * (nodes.cloud_excess[n] / excess_scale)
    end
    mean_excess = W_excess * inv_W
    has_excess = mean_excess > z
    needs_excess & !has_excess && return write_parent_node!(nodes, T0, q_v0, q0_p)

    # Precipitation is uniform where the nodes do not resolve the shaft.
    shaft_frac = W_shaft * inv_W
    shaft_frac = ifelse(shaft_frac > min_shaft_weight(FT), shaft_frac, z)
    φ_shaft = sgs_placement_factor(prep.β_precip, one(FT), shaft_frac)
    φ_clear = sgs_placement_factor(prep.β_precip, z, shaft_frac)

    capacity = z
    can_hold_vapor = true
    vapor_node = CellVaporNode(nodes)
    @inbounds for n in 1:M
        e = has_excess ? (nodes.cloud_excess[n] / excess_scale) / mean_excess : z
        φ = ifelse(nodes.shaft[n] > z, φ_shaft, φ_clear)
        q = SA.SVector(
            node_cloud_condensate(q0_p[1], sgs_opts.ξ_liq, e),
            node_cloud_condensate(q0_p[2], sgs_opts.ξ_ice, e),
            q0_p[3] * φ,
            q0_p[4] * φ,
        )
        set_node_species!(nodes, n, q)
        nodes.weight[n] *= inv_W
        (w, x, U) = vapor_node(n)
        capacity += w * U
        can_hold_vapor &= isfinite(x) & isfinite(U) & (U >= z)
    end
    # In exact arithmetic, the capacity of a valid cell is at least its vapor
    # (`is_projection_parent`). The sum has terms of order one, so the test
    # allows for rounding by the dry-air floor that each node reserves.
    can_hold_vapor &= q_v0 <= capacity + node_dry_air_floor(FT)
    can_hold_vapor || return write_parent_node!(nodes, T0, q_v0, q0_p)

    solution = vapor_projection(vapor_node, M, q_v0, capacity)
    @inbounds for n in 1:M
        (_, x, U) = vapor_node(n)
        nodes.vapor[n] = projected_vapor(solution, x, U)
    end
    recenter_node_temperatures!(nodes, M, constraint, tps, T0, sgs_quad.T_min)
    return (; M, φ_shaft, φ_clear)
end

# A single node with the water of the cell at temperature `T`.
@inline function write_parent_node!(nodes, T, q_v0, q0_p)
    @inbounds begin
        nodes.temperature[1] = T
        nodes.shaft[1] = zero(T)
        nodes.weight[1] = one(T)
        nodes.vapor[1] = q_v0
        set_node_species!(nodes, 1, q0_p)
    end
    return (; M = 1, φ_shaft = one(T), φ_clear = one(T))
end

# Whether air of vapor `v` and condensate `q_c` is subsaturated, with the vapor
# as the step recovers it from their sum.
@inline is_step_vapor_subsaturated(tps, ρ, T, v, q_c) = _is_subsaturated_clear_air(
    tps, ρ, T, max((v + q_c) - q_c, zero(T)), Val(true), false,
)

# A dry node takes no step; precipitation below the threshold of the process
# rates falls out of it. Returns what stays and what falls.
@inline function dry_node_step(q, D_sed, dt)
    z = zero(eltype(q))
    q_stay = SA.SVector(z, z, q[3] * exp(-D_sed[3] * dt), q[4] * exp(-D_sed[4] * dt))
    q_fall = SA.SVector(z, z, q[3] - q_stay[3], q[4] - q_stay[4])
    return (q_stay, q_fall)
end

"""
    projected_node(nodes, n, projection, entry, tps, ρ, dt)

Return node `n` of a cell after `project_sgs_nodes!` (given `ρ` [kg/m³] and `dt`
[s]): its weight `w`, step inputs `T` [K], `q_tot` [kg/kg], `q` [kg/kg], and
`S_in` [kg/(kg·s)], whether it takes no step (`is_dry`), and the retained and
sedimenting parts of a dry node (`q_stay`, `q_fall`) [kg/kg]. A node is dry when
it holds no active condensate and no inflow (`_is_empty_condensate_and_inflow`)
and its projected vapor is at or below saturation (`_is_subsaturated_clear_air`).
"""
@inline function projected_node(nodes, n, projection, entry, tps, ρ, dt)
    (; S_in_p, D_sed_p) = entry
    @inbounds begin
        w = nodes.weight[n]
        T = nodes.temperature[n]
        v = nodes.vapor[n]
        q = node_species(nodes, n)
        in_shaft = nodes.shaft[n] > zero(T)
    end
    φ = ifelse(in_shaft, projection.φ_shaft, projection.φ_clear)
    S_in = SA.SVector(S_in_p[1], S_in_p[2], S_in_p[3] * φ, S_in_p[4] * φ)
    q_tot = v + sum(q)
    is_dry =
        _is_empty_condensate_and_inflow(q, S_in, ϵ_numerics(typeof(T))) &&
        is_step_vapor_subsaturated(tps, ρ, T, v, sum(q))
    (q_stay, q_fall) = is_dry ? dry_node_step(q, D_sed_p, dt) : (zero(q), zero(q))
    return (; w, T, q_tot, q, S_in, is_dry, q_stay, q_fall)
end

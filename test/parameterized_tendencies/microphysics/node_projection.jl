#=
Unit tests of the projection of the 1M SGS quadrature nodes onto the content of
their cell (`project_sgs_nodes!`).
=#
using Test
import Random
import StaticArrays as SA
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import Thermodynamics as TD
import CloudMicrophysics.MicrophysicsSolvers as MS

# ---------------------------------------------------------------------------
# Vapor projection
# ---------------------------------------------------------------------------

struct Nodes{T <: Tuple} <: Function
    values::T
end
(nodes::Nodes)(n) = nodes.values[n]
problem(w, x, U) = Nodes(Tuple(zip(w, x, U)))

function solve(w, x, U, target)
    node = problem(w, x, U)
    capacity = sum(w .* U)
    solution = CA.vapor_projection(node, length(w), target, capacity)
    return [CA.projected_vapor(solution, x[n], U[n]) for n in eachindex(w)]
end

# Largest violation of `v = clamp(x − λ, 0, U)` for the best single `λ`,
# relative to the magnitude of `x` and `U`.
function optimality_defect(x, U, v)
    lo = -Inf
    hi = Inf
    for n in eachindex(x)
        U[n] == 0 && continue
        # `λ ≥ x` where the node is empty, `λ ≤ x − U` where it is full.
        v[n] < U[n] && (lo = max(lo, x[n] - v[n]))
        v[n] > 0 && (hi = min(hi, x[n] - v[n]))
    end
    return max(0.0, lo - hi) / max(maximum(abs, x), maximum(U))
end

# Bisection on `λ`, independent of the search over breakpoints.
function bisect(w, x, U, target)
    mean(λ) = sum(w .* clamp.(x .- λ, 0, U))
    (lo, hi) = (minimum(x .- U), maximum(x))
    for _ in 1:200
        mid = (lo + hi) / 2
        mean(mid) > target ? (lo = mid) : (hi = mid)
    end
    return clamp.(x .- hi, 0, U)
end

@testset "Vapor projection: random problems" begin
    rng = Random.Xoshiro(144)
    for k in 1:4096
        M = 1 + mod(k, 16)
        w = rand(rng, M)
        w ./= sum(w)
        U = 1 .- 0.05 .* rand(rng, M)
        x = 0.004 .* rand(rng) .+ 0.04 .* (rand(rng, M) .- 0.5)
        k % 9 == 0 && (x .= x[1])
        k % 13 == 0 && (x .= -abs.(x))
        k % 17 == 0 && (U .= 0.02 .* rand(rng, M))
        target = sum(w .* U) * (k % 3 == 0 ? rand(rng) : 0.01 * rand(rng))
        v = solve(w, x, U, target)
        @test all(0 .<= v .<= U)
        @test abs(sum(w .* v) - target) <= 4eps() * max(target, maximum(U) / 16)
        @test optimality_defect(x, U, v) <= 8eps()
        @test maximum(abs, v - bisect(w, x, U, target)) <= 1e-13
    end
end

@testset "Vapor projection: limits" begin
    w = [0.25, 0.75]
    U = [0.9, 0.8]
    capacity = sum(w .* U)
    x = [1e-2, -3e-3]
    @test solve(w, x, U, 0.0) == [0.0, 0.0]
    @test solve(w, x, U, capacity) == U
    @test solve([1.0], [0.3], [0.9], 0.2) ≈ [0.2] rtol = 2eps()
    # A feasible set of nodes with the right mean is left as it is.
    @test solve(w, [0.1, 0.2], U, sum(w .* [0.1, 0.2])) == [0.1, 0.2]
    # Targets far below the largest node keep their relative precision.
    for target in (1e-30, 1e-120)
        v = solve(w, x, U, target)
        @test v[1] ≈ target / w[1] rtol = 4eps()
        @test v[2] == 0
    end
    # Just below the capacity, where the deficits are solved for.
    for δ in (1e-3, 1e-9, 1e-14)
        v = solve(w, x, U, capacity - δ)
        @test all(0 .<= v .<= U)
        @test sum(w .* v) ≈ capacity - δ atol = 4eps()
    end
    # Nodes without capacity or with little of it.
    v = solve([0.5, 0.25, 0.25], [1.0, 0.0, 0.5], [0.0, 1e-18, 0.9], 0.1)
    @test v[1] == 0 && 0 <= v[2] <= 1e-18
    @test 0.25 * v[3] ≈ 0.1 rtol = 4eps()
    # Two nodes full and the third empty: no partly filled node, `W = 0`.
    v = solve([0.25, 0.25, 0.5], [2.0, 2.0, 0.0], [0.5, 0.5, 0.5], 0.25)
    @test v == [0.5, 0.5, 0.0]
    # All nodes negative, and ties.
    @test solve(w, [-0.2, -0.2], U, 0.04) ≈ [0.04, 0.04] rtol = 4eps()
end

@testset "Vapor projection: nodes at the rounding of a breakpoint" begin
    # `d + U ≤ u` and `u − d ≥ U` differ by rounding for some of these nodes;
    # each must be in the same class in the search and in the evaluation.
    rng = Random.Xoshiro(7)
    n_split = 0
    for _ in 1:20000
        M = rand(rng, 2:6)
        w = rand(rng, M)
        w ./= sum(w)
        U = 0.1 .+ 0.9 .* rand(rng, M)
        x = rand(rng, M)
        d = maximum(x) .- x
        # The mean at which node `j` just fills up.
        j = rand(rng, 1:M)
        u = d[j] + U[j]
        n_split += (u - d[j] < U[j])
        target = sum(w .* clamp.(u .- d, 0, U))
        target < sum(w .* U) || continue
        v = solve(w, x, U, target)
        @test sum(w .* v) ≈ target rtol = 1e-14
        @test optimality_defect(x, U, v) <= 8eps()
    end
    @test n_split > 0
end

# ---------------------------------------------------------------------------
# Projection of a cell
# ---------------------------------------------------------------------------

vec4(FT, q...) = SA.SVector{4, FT}(q...)

function setting(FT)
    params = CA.ClimaAtmosParameters(FT)
    return (;
        tps = CAP.thermodynamics_params(params),
        mp = CAP.microphysics_1m_params(params),
        opts = CA.sgs_microphysics_options(params),
        quad = CA.SGSQuadrature(FT),
    )
end

# A cell with the moments that the covariance cache computes for it.
function sgs_cell(s, FT; T, ρ = 0.9, v, q = (0, 0, 0, 0), S_in = (0, 0, 0, 0),
    D_sed = (0, 0, 0, 0), σ_T = 0.5, σ_q = 1e-4, corr = 0.4, α = 0.9, a_p = 0.4, dt = 120,
)
    q0 = vec4(FT, q...)
    q_tot = FT(v) + sum(q0)
    (T′T′, q′q′) = (FT(σ_T)^2, FT(σ_q)^2)
    moments = CA._compute_sgs_moments(
        s.tps, FT(ρ), FT(T), q_tot, q0[1] + q0[2], s.quad, T′T′, q′q′, FT(corr), FT(α),
        q_tot - q0[3] - q0[4], FT(0), FT(0), FT(3),
    )
    return (;
        ρ = FT(ρ), T = FT(T), q_tot, q = q0, S_in = vec4(FT, S_in...),
        D_sed = vec4(FT, D_sed...), T′T′, q′q′, corr = FT(corr), moments, α = FT(α),
        a_p = FT(a_p), dt = FT(dt),
    )
end

step(s, c) = CA._sgs_cell_step_1m(
    MS.FixedDensityEnergy(), s.quad, s.opts, s.mp, s.tps, c.ρ, c.T, zero(c.T), c.q_tot,
    c.q, c.S_in, c.D_sed, c.T′T′, c.q′q′, c.corr, c.moments, c.α, c.a_p, c.dt,
)

# The projected nodes of a cell, whether or not it takes the clear-air exit.
function project(s, c; constraint = MS.FixedDensityEnergy(), opts = s.opts,
    prep_change = identity,
)
    FT = typeof(c.T)
    entry = CA.sgs_cell_step_setup(
        opts, s.tps, c.ρ, c.T, c.q_tot, c.q, c.S_in, c.D_sed, c.T′T′, c.moments, c.a_p,
        c.dt,
    )
    prep = CA._sgs_prepare_cell_rule(
        opts, s.tps, c.ρ, c.T, entry.q0_p, entry.S_in_p, c.T′T′, c.q′q′,
        c.corr, c.moments, c.α, entry.a_p, entry.eq_cloud_absent,
    )
    prep = prep_change(prep)
    nodes = CA.local_sgs_nodes(FT)
    pr = CA.project_sgs_nodes!(
        nodes, constraint, s.quad, opts, s.tps, c.ρ, c.T, entry, prep,
    )
    list = map(1:pr.M) do n
        nd = CA.projected_node(nodes, n, pr, entry, s.tps, c.ρ, c.dt)
        (; nd..., v = nodes.vapor[n])
    end
    return (; pr.M, nodes = list, entry)
end

# The mean over the nodes of their steps, before the cap of the water budget.
function node_steps(s, c)
    FT = typeof(c.T)
    r = project(s, c)
    q_new = zero(SA.SVector{4, FT})
    q_out = zero(SA.SVector{4, FT})
    for nd in r.nodes
        (new, out) = if nd.is_dry
            (nd.q_stay, nd.q_fall)
        else
            CA._coupled_step_1m(
                MS.FixedDensityEnergy(), s.mp, s.tps, c.ρ, nd.T, zero(FT), nd.q_tot,
                nd.q, nd.S_in, r.entry.D_sed_p, c.dt,
            )
        end
        q_new = q_new + new .* nd.w
        q_out = q_out + out .* nd.w
    end
    return (; q_new, q_out, r.entry.q_budget)
end

mean_of(f, nodes) = sum(nd -> Float64(nd.w) .* Float64.(f(nd)), nodes)

# Cells of the regimes in which the quadrature floors its nodes.
cells(s, FT) = (
    sgs_cell(s, FT; T = 268, v = 3.2e-3, q = (1e-4, 3e-5, 1e-4, 6e-4),
        S_in = (0, 0, 1e-7, 2e-7), D_sed = (0, 1e-4, 5e-3, 2e-3)),
    # Freezing splits of the cloudy nodes.
    sgs_cell(s, FT; T = 273.3, v = 5e-3, q = (2e-4, 1e-4, 3e-4, 3e-4), σ_T = 1),
    sgs_cell(s, FT; T = 295, v = 1.6e-2, q = (3e-4, 0, 1e-3, 0), σ_q = 8e-4,
        S_in = (0, 0, 5e-7, 0), D_sed = (0, 0, 5e-3, 0)),
    # Cold air with much more snow than vapor.
    sgs_cell(s, FT; T = 200, ρ = 0.2, v = 1e-6, q = (0, 1e-6, 0, 3e-4), σ_q = 5e-5,
        S_in = (0, 0, 0, 1e-7), D_sed = (0, 1e-5, 0, 2e-3)),
    sgs_cell(s, FT; T = 195, ρ = 0.15, v = 1e-9, q = (0, 0, 0, 1e-3), σ_q = 1e-4),
    sgs_cell(s, FT; T = 195, ρ = 0.15, v = 0, q = (0, 1e-7, 0, 1e-3), σ_q = 1e-4),
    # Clear air with sublimating snow from above.
    sgs_cell(s, FT; T = 250, ρ = 0.5, v = 2e-4, S_in = (0, 0, 0, 1e-7), σ_q = 1e-4),
)

@testset "Cloud condensate of a node ($FT)" for FT in (Float32, Float64)
    q = FT(4e-5)
    for e in (FT(0), FT(0.3), FT(2))
        # ξ = 0: proportional to the excess
        @test CA.node_cloud_condensate(q, FT(0), e) === q * e
        # ξ = 1: the subdomain mean at the node
        @test CA.node_cloud_condensate(q, FT(1), e) === q
        @test CA.node_cloud_condensate(q, FT(0.25), e) ≈ FT(0.75) * q * e + FT(0.25) * q
        @test CA.node_cloud_condensate(FT(0), FT(0.25), e) === FT(0)
    end
end

@testset "Nodes have the content of their cell ($FT)" for FT in (Float32, Float64)
    s = setting(FT)
    n_floored = 0
    for c in cells(s, FT),
        constraint in (MS.FixedDensityEnergy(), MS.FixedPressureEnthalpy())

        r = project(s, c; constraint)
        @test r.M > 1
        (; q0_p, S_in_p, q_v0) = r.entry
        @test sum(nd -> Float64(nd.w), r.nodes) ≈ 1 atol = 8eps(FT)
        Q = Float64(sum(q0_p))
        for k in 1:4
            @test abs(mean_of(nd -> nd.q[k], r.nodes) - q0_p[k]) <=
                  4eps(FT) * q0_p[k] + 4floatmin(FT)
            @test abs(mean_of(nd -> nd.S_in[k], r.nodes) - S_in_p[k]) <=
                  4eps(FT) * S_in_p[k]
        end
        @test abs(mean_of(nd -> nd.v, r.nodes) - q_v0) <= 4eps(FT) * q_v0
        # The vapor that the step recovers from `q_tot = fl(v + Q_n)`: the
        # round trip shifts each node by at most `2 eps (Q_n + v_n)`.
        @test abs(mean_of(nd -> max(nd.q_tot - sum(nd.q), 0), r.nodes) - q_v0) <=
              4eps(FT) * q_v0 + 2eps(FT) * (Q + q_v0) + 4floatmin(FT)
        @test all(nd -> nd.v >= 0 && nd.q_tot < 1 && nd.T >= s.quad.T_min, r.nodes)
        # Energy at the constraint of the step, relative to the magnitudes of
        # its latent and sensible parts.
        e(T, q_tot, q) =
            constraint isa MS.FixedDensityEnergy ?
            TD.internal_energy(s.tps, T, q_tot, q[1] + q[3], q[2] + q[4]) :
            TD.enthalpy(s.tps, T, q_tot, q[1] + q[3], q[2] + q[4])
        e0 = Float64(e(c.T, q_v0 + sum(q0_p), q0_p))
        c_d =
            constraint isa MS.FixedDensityEnergy ? TD.Parameters.cv_d(s.tps) :
            TD.Parameters.cp_d(s.tps)
        e_scale = abs(e0) + Float64(c_d) * c.T
        @test abs(mean_of(nd -> e(nd.T, nd.q_tot, nd.q), r.nodes) - e0) <=
              4eps(FT) * e_scale
        n_floored += any(nd -> nd.v == 0, r.nodes)
    end
    # Some of the cells have nodes that lack water.
    @test n_floored > 0
end

@testset "Steps need no cap ($FT)" for FT in (Float32, Float64)
    s = setting(FT)
    for c in cells(s, FT)
        (; q_new, q_out, q_budget) = node_steps(s, c)
        @test all(>=(0), q_new) && all(>=(0), q_out)
        @test sum(q_new) + sum(q_out) <= q_budget * (1 + 8eps(FT))
        out = step(s, c)
        @test out.q_new ≈ q_new rtol = 8eps(FT)
        @test out.q_out ≈ q_out rtol = 8eps(FT)
    end
end

@testset "Species in every partition ($FT)" for FT in (Float32, Float64)
    s = setting(FT)
    for (q_l, q_i) in
        ((1e-12, 1e-3), (1e-3, 1e-12), (1e-18, 2e-18), (0, 1e-5), (1e-3, 1e-40)),
        ξ in (0, 0.3, 1), T in (260, 273.3, 290)

        opts = CA.SGSMicrophysicsOptions(;
            ξ_liq = FT(ξ), ξ_ice = FT(ξ), precip_incloud_fraction = FT(0.55),
            precip_frac_floor = FT(0.21),
        )
        c = sgs_cell(s, FT; T, v = 1e-3, q = (q_l, q_i, 1e-5, 1e-5))
        r = project(s, c; opts)
        for k in 1:4
            @test abs(mean_of(nd -> nd.q[k], r.nodes) - c.q[k]) <=
                  4eps(FT) * c.q[k] + 4floatmin(FT)
            c.q[k] == 0 && @test all(nd -> nd.q[k] == 0, r.nodes)
        end
    end
    # A shaft too small to be resolved holds no more than the rest of the cell.
    c = sgs_cell(s, FT; T = 285, v = 8e-3, q = (0, 0, 1e-4, 0), S_in = (0, 0, 1e-7, 0))
    r = project(
        s,
        c;
        prep_change = p -> begin
            w = p.rule.w
            j = findlast(>(0), w)
            small = ntuple(i -> i == j ? eps(FT) / 4 : w[i], 8)
            small = ntuple(i -> i == findfirst(>(0), w) ? one(FT) : small[i], 8)
            rule = CA._CompactConditionalRule{FT}(p.rule.S′, small, UInt8(1) << (j - 1))
            (; p..., rule)
        end,
    )
    @test r.M > 1
    @test all(nd -> nd.q[3] == c.q[3] && nd.S_in[3] == c.S_in[3], r.nodes)
end

@testset "Coldest temperature ($FT)" for FT in (Float32, Float64)
    s = setting(FT)
    T_min = s.quad.T_min
    for ΔT in (0, 2)
        c = sgs_cell(s, FT; T = T_min + ΔT, ρ = 0.05, v = 1e-8, q = (0, 1e-8, 0, 1e-5),
            σ_T = 3, σ_q = 1e-8, S_in = (0, 0, 0, 1e-9))
        r = project(s, c)
        @test r.M > 1
        @test all(nd -> nd.T >= T_min, r.nodes)
        cv(nd) = TD.cv_m(s.tps, nd.q_tot, nd.q[1] + nd.q[3], nd.q[2] + nd.q[4])
        @test abs(mean_of(nd -> cv(nd) * (nd.T - c.T), r.nodes)) <=
              4eps(FT) * cv(first(r.nodes)) * c.T
        ΔT == 0 && @test all(nd -> nd.T == T_min, r.nodes)
    end
end

@testset "Valid cells without admissible nodes ($FT)" for FT in (Float32, Float64)
    s = setting(FT)
    base = sgs_cell(s, FT; T = 268, v = 3.2e-3, q = (1e-4, 3e-5, 1e-4, 6e-4))
    # The step of the cell is that of its mean state.
    function check_parent_node(c; kw...)
        r = project(s, c; kw...)
        nd = only(r.nodes)
        @test nd.w == 1 && nd.v == r.entry.q_v0 && nd.T == max(c.T, s.quad.T_min)
        @test nd.q == r.entry.q0_p && nd.S_in == r.entry.S_in_p
    end
    change_rule(; S = identity, w = identity) =
        p -> (;
            p...,
            rule = CA._CompactConditionalRule{FT}(
                S(p.rule.S′), w(p.rule.w), p.rule.shaft_mask,
            ),
        )
    # Weights that do not sum to one, a negative weight, and a node that is
    # not finite.
    check_parent_node(base; prep_change = change_rule(; w = t -> t .* FT(0.9)))
    check_parent_node(
        base; prep_change = change_rule(; w = t -> (Base.front(t)..., FT(-1e-6))),
    )
    check_parent_node(
        base; prep_change = change_rule(; S = t -> (FT(NaN), Base.tail(t)...)),
    )
    # Cloud condensate without a node of positive cloud excess.
    check_parent_node(base; prep_change = p -> (; p..., λ_lagrange = FT(-1), α = FT(0)))
    # Snow that its shaft cannot hold.
    snowy = (; base..., q = vec4(FT, 0, 0, 0, 0.5), q_tot = FT(0.51), a_p = FT(0.21))
    check_parent_node(snowy)
    # Total water below the condensate counts as no vapor.
    for q_tot in (sum(base.q) / 2, -FT(1e-6))
        @test step(s, (; base..., q_tot)) === step(s, (; base..., q_tot = sum(base.q)))
    end
    # Cells colder than the nodes can be.
    for T in (s.quad.T_min - 1, 20)
        cold = sgs_cell(s, FT; T, ρ = 0.05, v = 1e-8, q = (1e-6, 1e-8, 1e-6, 1e-5),
            σ_T = 3, σ_q = 1e-8, S_in = (0, 0, 0, 1e-9))
        check_parent_node(cold)
        out = step(s, cold)
        @test all(>=(0), out.q_new) && all(>=(0), out.q_out)
        @test sum(out.q_new) + sum(out.q_out) <=
              (cold.q_tot + sum(cold.S_in) * cold.dt) * (1 + 8eps(FT))
    end
end

@testset "Cells that are no state of moist air ($FT)" for FT in (Float32, Float64)
    s = setting(FT)
    base = sgs_cell(s, FT; T = 268, v = 3.2e-3, q = (1e-4, 3e-5, 1e-4, 6e-4))
    # Clear air, which the clear-air exit must not hide.
    clear = sgs_cell(s, FT; T = 300, v = 1e-3, σ_T = 0, σ_q = 0)
    invalid = [
        # Vapor and snow that fill the unit mass.
        sgs_cell(s, FT; T = 260, v = 0.5, q = (0, 0, 0, 0.5), σ_T = 0, σ_q = 0, a_p = 1),
        (; base..., T = FT(0)),
        (; base..., ρ = FT(0)),
        (; base..., S_in = vec4(FT, 0, 0, NaN, 0)),
        (; base..., q = vec4(FT, 1e-4, -Inf, 0, 0)),
        (; clear..., q_tot = FT(1)),
        (; clear..., T = FT(NaN)),
        (; clear..., ρ = FT(Inf)),
    ]
    for c in invalid
        @test_throws ErrorException step(s, c)
        # The test of the prescan leaves a cell without condensate to the sweep.
        sum(c.q) == 0 && @test !CA.clear_projected_cell_dry(
            s.tps, c.ρ, c.T, c.q_tot, zero(FT), c.T′T′,
        )
    end
end

@testset "Clear-air exit ($FT)" for FT in (Float32, Float64)
    s = setting(FT)
    n_dry = 0
    for T in (195, 235, 272.9, 273.15, 273.6, 295), rh in (0.2, 0.99, 1.0, 1.0 + 1e-6),
        σ_T in (0, 0.5, 1.5), q_rai in (0, 1e-12)

        ρ = 0.7
        v = rh * TD.q_vap_saturation(s.tps, FT(T), FT(ρ))
        c = sgs_cell(s, FT; T, ρ, v, q = (0, 0, q_rai, 0), σ_T, σ_q = 1e-7)
        r = project(s, c)
        n_dry += r.entry.is_dry
        # The exit is taken only where no node would take a step: the cell has
        # a single node, which is dry.
        r.entry.is_dry && @test only(r.nodes).is_dry
        # A cell near freezing goes through the projection.
        near_freezing = abs(c.T - FT(273.15)) < FT(2.4) * FT(σ_T)
        near_freezing && σ_T > 0 && @test !r.entry.is_dry
    end
    @test n_dry > 10
end

@testset "Inference and allocations ($FT)" for FT in (Float32, Float64)
    s = setting(FT)
    c = first(cells(s, FT))
    args = (
        MS.FixedDensityEnergy(), s.quad, s.opts, s.mp, s.tps, c.ρ, c.T, zero(FT),
        c.q_tot,
        c.q, c.S_in, c.D_sed, c.T′T′, c.q′q′, c.corr, c.moments, c.α, c.a_p, c.dt,
    )
    @inferred CA._sgs_cell_step_1m(args...)
    allocated(args) = @allocated CA._sgs_cell_step_1m(args...)
    # With `--check-bounds=yes`, the `BoundsError` branches of the node arrays
    # reference them, which puts the arrays on the heap.
    allocated(args)
    @test allocated(args) == 0 skip = Base.JLOptions().check_bounds == 1
    node = problem((0.25, 0.75), (1e-2, -3e-3), (0.9, 0.8))
    @inferred CA.vapor_projection(node, 2, 1e-3, 0.825)
end

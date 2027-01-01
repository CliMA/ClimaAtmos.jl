import ClimaComms
import ClimaCore: Fields, Limiters, MatrixFields, Spaces, Topologies, slab

"""
    moment_ratios(Y)

Return the ratios that `limit_moment_ratios!` bounds: those of the 2-moment numbers and masses in `Y.c`.

Each entry has the names `moment` and `mass` of the ratio `moment / mass`.
"""
function moment_ratios(Y)
    ratios = (
        (; moment = @name(ρn_lcl), mass = @name(ρq_lcl)),
        (; moment = @name(ρn_rai), mass = @name(ρq_rai)),
    )
    return unrolled_filter(ratios) do (; moment, mass)
        MatrixFields.has_field(Y.c, moment) && MatrixFields.has_field(Y.c, mass)
    end
end

"""
    has_condensate(ρq)

Whether a condensate mass `ρq` [kg m⁻³] is larger than a rounding error of the transport.

The ratio of a number to a smaller mass is arbitrary.
"""
has_condensate(ρq) = ρq > eps(typeof(ρq))

"""
    limit_moment_ratios!(Y, ref_Y, limiter)

Bound each ratio of `moment_ratios` in `Y` by its neighborhood extrema in `ref_Y`.

The masses do not change, and each moment keeps its integral over each element and level.
See the section "Moment ratio limiter" of the page "Microphysics".
`limiter` is the result of `get_condensate_mass_limiter`, and holds the bounds of one ratio at a time.
A no-op if `limiter` is `nothing`, and without 2-moment microphysics.
"""
limit_moment_ratios!(Y, ref_Y, ::Nothing) = nothing
function limit_moment_ratios!(Y, ref_Y, limiter)
    MatrixFields.unrolled_foreach(moment_ratios(Y)) do (; moment, mass)
        ᶜρχ⁰ = MatrixFields.get_field(ref_Y.c, moment)
        ᶜρq⁰ = MatrixFields.get_field(ref_Y.c, mass)
        compute_ratio_bounds!(limiter, ᶜρχ⁰, ᶜρq⁰)
        ᶜρχ = MatrixFields.get_field(Y.c, moment)
        ᶜρq = MatrixFields.get_field(Y.c, mass)
        apply_ratio_limiter!(ᶜρχ, ᶜρq, limiter)
    end
    return nothing
end

"""
    compute_ratio_bounds!(limiter, ρχ, ρq)

Set the bounds of `limiter` to the extrema of `ρχ / ρq` over each element and its neighbors.

Only nodes with condensate count (`has_condensate`), and a negative ratio counts as zero.
If the element and its neighbors have no such node, the lower bound exceeds the upper bound.
"""
function compute_ratio_bounds!(limiter, ρχ, ρq)
    compute_ratio_element_bounds!(limiter, ρχ, ρq)
    # The remaining steps are those of `Limiters.compute_bounds!`.
    topology = Spaces.topology(axes(ρq))
    is_distributed = limiter.ghost_buffer isa Topologies.GhostBuffer
    if is_distributed
        Spaces.fill_send_buffer!(topology, limiter.q_bounds, limiter.ghost_buffer)
        ClimaComms.start(limiter.ghost_buffer.graph_context)
    end
    Limiters.compute_neighbor_bounds_local!(limiter, ρq)
    if is_distributed
        ClimaComms.finish(limiter.ghost_buffer.graph_context)
        Limiters.compute_neighbor_bounds_ghost!(limiter, topology)
    end
    return nothing
end

function compute_ratio_element_bounds!(limiter, ρχ, ρq)
    ρχ_data = Fields.field_values(ρχ)
    ρq_data = Fields.field_values(ρq)
    q_bounds = limiter.q_bounds
    (Nv, _, _, Nh) = size(ρq_data)
    ClimaComms.@threaded ClimaComms.device(ρq) for h in 1:Nh, v in 1:Nv
        (r_min, r_max) = ratio_slab_extrema(slab(ρχ_data, v, h), slab(ρq_data, v, h))
        slab_q_bounds = slab(q_bounds, v, h)
        slab_q_bounds[1] = r_min
        slab_q_bounds[2] = r_max
    end
    return nothing
end

# The extrema of the ratios of one element and level, and `(Inf, -Inf)` without a ratio
function ratio_slab_extrema(ρχ, ρq)
    (_, Ni, Nj, _) = size(ρq)
    FT = eltype(ρq)
    (r_min, r_max) = (FT(Inf), -FT(Inf))
    for n in CartesianIndices((1:1, 1:Ni, 1:Nj, 1:1))
        r = ρχ[n] / ρq[n]
        if has_condensate(ρq[n])
            r_min = min(r_min, max(r, 0))
            r_max = max(r_max, r, 0)
        end
    end
    return (r_min, r_max)
end

"""
    apply_ratio_limiter!(ρχ, ρq, limiter)

Bound `ρχ / ρq` by the bounds of `limiter` with `limit_ratio_slab!` in each element and level.
"""
function apply_ratio_limiter!(ρχ, ρq, limiter)
    ρχ_data = Fields.field_values(ρχ)
    ρq_data = Fields.field_values(ρq)
    WJ_data = Spaces.local_geometry_data(axes(ρχ)).WJ
    (; q_bounds_nbr) = limiter
    (Nv, _, _, Nh) = size(ρχ_data)
    ClimaComms.@threaded ClimaComms.device(ρχ) for h in 1:Nh, v in 1:Nv
        limit_ratio_slab!(
            slab(ρχ_data, v, h), slab(ρq_data, v, h), slab(WJ_data, v, h),
            slab(q_bounds_nbr, v, h),
        )
    end
    return nothing
end

"""
    limit_ratio_slab!(ρχ, ρq, WJ, bounds)

Bound `ρχ / ρq` at the nodes of one element and level by `bounds`, and keep the integral of `ρχ`.

  - At nodes without condensate (`has_condensate`), a negative `ρχ` becomes zero, and a positive one stays.
  - If the mean ratio of the other nodes lies outside the bounds, each of them takes this mean.
  - Otherwise, each pass clips the ratios to the bounds.
    It distributes the clipped amount over the nodes that are not at the bound,
    in proportion to `ρq`.
    Each pass brings at least one more node to the bound,
    and the passes end when the clipped amount is a rounding error of the integral.

Without condensate in the element, or without bounds, nothing changes.
"""
function limit_ratio_slab!(ρχ, ρq, WJ, bounds)
    (_, Ni, Nj, _) = size(ρχ)
    FT = eltype(WJ)
    nodes = CartesianIndices((1:1, 1:Ni, 1:Nj, 1:1))
    (r_min, r_max) = (bounds[1], bounds[2])
    r_min <= r_max || return nothing

    mass = zero(FT)
    moment = zero(FT)
    for n in nodes
        if has_condensate(ρq[n])
            mass += ρq[n] * WJ[n]
            moment += ρχ[n] * WJ[n]
        elseif ρχ[n] < 0
            moment += ρχ[n] * WJ[n]
        end
    end
    mass > 0 || return nothing

    Δ = zero(FT)
    for n in nodes
        if !has_condensate(ρq[n]) && ρχ[n] < 0
            Δ += ρχ[n] * WJ[n]
            ρχ[n] = zero(FT)
        end
    end

    if !(r_min <= moment / mass <= r_max)
        for n in nodes
            has_condensate(ρq[n]) && (ρχ[n] = moment * (ρq[n] / mass))
        end
        return nothing
    end

    for _ in 1:(length(nodes) + 1)
        for n in nodes
            has_condensate(ρq[n]) || continue
            r = ρχ[n] / ρq[n]
            r_min <= r <= r_max && continue
            ρχ_bounded = ρq[n] * (r < r_min ? r_min : r_max)
            Δ += (ρχ[n] - ρχ_bounded) * WJ[n]
            ρχ[n] = ρχ_bounded
        end
        abs(Δ) <= eps(FT) * abs(moment) && return nothing

        room = zero(FT)
        for n in nodes
            ratio_has_room(ρχ[n], ρq[n], r_min, r_max, Δ) && (room += ρq[n] * WJ[n])
        end
        room > 0 || return nothing
        for n in nodes
            ratio_has_room(ρχ[n], ρq[n], r_min, r_max, Δ) || continue
            ρχ[n] += Δ * (ρq[n] / room)
        end
        Δ = zero(FT)
    end
    return nothing
end

# Whether a node with condensate can take a share of `Δ` without leaving the bounds.
# The products equal the value to which a node was clipped, whereas a quotient can round.
ratio_has_room(ρχ, ρq, r_min, r_max, Δ) =
    has_condensate(ρq) && (Δ > 0 ? ρχ < ρq * r_max : ρχ > ρq * r_min)

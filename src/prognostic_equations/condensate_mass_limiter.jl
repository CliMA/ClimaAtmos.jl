import ClimaComms
import ClimaCore: Fields, Limiters, MatrixFields, Spaces, slab

"""
    get_condensate_mass_limiter(Y, numerics)

Return the `Limiters.QuasiMonotoneLimiter` that holds the bounds of the condensate masses of `Y`.

Return `nothing` without `limit_condensate_masses`.
In a column, and in dry and 0-moment models, also return `nothing`, with a warning.
Raise an error in a plane, where ClimaCore does not find the neighbors of an element.
"""
function get_condensate_mass_limiter(Y, numerics)
    numerics.limit_condensate_masses isa Val{true} || return nothing
    if isempty(sedimenting_mass_names(Y)) || !do_dss(axes(Y.c))
        @warn "`apply_condensate_mass_limiter` has no effect in this model. It limits the \
               horizontal transport of the condensate of 1-moment and 2-moment microphysics."
        return nothing
    end
    Spaces.horizontal_space(axes(Y.c)) isa Spaces.SpectralElementSpace1D && error(
        "`apply_condensate_mass_limiter` does not support `config: plane`, because ClimaCore \
         does not find the neighbors of an element in a plane.",
    )
    return Limiters.QuasiMonotoneLimiter(similar(Y.c.ρ))
end

"""
    limit_condensate_masses!(Y, p, ref_Y, limiter)

Bound each condensate mass per mass of air in `Y` by its neighborhood extrema in `ref_Y`.
A node with a negative density, which a strong wind leaves before the averaging, holds no condensate.

In each element and level, `limit_mass_slab!` moves the mass that leaves the bounds to other nodes,
and `add_moved_condensate_slab!` moves the total water and the energy with it.
See the section "Condensate mass limiter" of the page "Microphysics".
A no-op if `limiter` is `nothing`.

# Arguments

  - `Y`: Current state, modified in place.
  - `p`: Cache; supplies the temperature `ᶜT`, the thermodynamics parameters and a scratch field.
  - `ref_Y`: State whose element neighborhoods give the bounds.
  - `limiter`: Result of `get_condensate_mass_limiter`.
"""
limit_condensate_masses!(Y, p, ref_Y, ::Nothing) = nothing
function limit_condensate_masses!(Y, p, ref_Y, limiter)
    thp = CAP.thermodynamics_params(p.params)
    ᶜρq⁰ = p.scratch.ᶜtemp_scalar
    ρ = Fields.field_values(@. p.scratch.ᶜtemp_scalar_3 = max(Y.c.ρ, 0))
    ρq_tot = Fields.field_values(Y.c.ρq_tot)
    ρe_tot = Fields.field_values(Y.c.ρe_tot)
    T = Fields.field_values(p.precomputed.ᶜT)
    ρq⁰ = Fields.field_values(ᶜρq⁰)
    WJ = Spaces.local_geometry_data(axes(Y.c)).WJ
    bounds = limiter.q_bounds_nbr
    (Nv, _, _, Nh) = size(ρ)
    MatrixFields.unrolled_foreach(sedimenting_mass_names(Y)) do name
        ᶜρq = MatrixFields.get_field(Y.c, name)
        ᶜρq⁰ .= ᶜρq
        ρq = Fields.field_values(ᶜρq)
        phase = condensate_phase(name)
        Limiters.compute_bounds!(limiter, MatrixFields.get_field(ref_Y.c, name), ref_Y.c.ρ)
        ClimaComms.@threaded ClimaComms.device(Y.c) for h in 1:Nh, v in 1:Nv
            slab_ρq = slab(ρq, v, h)
            slab_WJ = slab(WJ, v, h)
            limit_mass_slab!(slab_ρq, slab(ρ, v, h), slab_WJ, slab(bounds, v, h))
            add_moved_condensate_slab!(
                slab(ρq_tot, v, h), slab(ρe_tot, v, h), slab_ρq, slab(ρq⁰, v, h),
                slab(T, v, h), slab_WJ, phase, thp,
            )
        end
    end
    return nothing
end

"""
    limit_mass_slab!(ρq, ρ, WJ, bounds)

Bound `ρq / ρ` at the nodes of one element and level by `bounds`, and keep the integral of `ρq`.

The bounds are widened to the mean of `ρq / ρ`, so that a solution exists.
Each pass clips `ρq / ρ` to the bounds and distributes the clipped mass over the other nodes:

  - An excess goes to the nodes below the upper bound, in proportion to their mass,
    or to their air mass if none of them has condensate.
  - A deficit comes from the nodes above the lower bound, in proportion to their mass above it.

An excess can lift a node over the upper bound, so the next pass clips again.
Each such pass brings at least one more node to the upper bound,
and the passes end when the distributed mass is a rounding error of the total mass.
This last mass is not clipped again, so a node can exceed a bound by rounding.
"""
function limit_mass_slab!(ρq, ρ, WJ, bounds)
    (_, Ni, Nj, _) = size(ρq)
    FT = eltype(WJ)
    nodes = CartesianIndices((1:1, 1:Ni, 1:Nj, 1:1))
    air = zero(FT)
    mass = zero(FT)
    for n in nodes
        air += ρ[n] * WJ[n]
        mass += ρq[n] * WJ[n]
    end
    q_min = min(bounds[1], mass / air)
    q_max = max(bounds[2], mass / air)

    for _ in 1:length(nodes)
        Δ = zero(FT)
        for n in nodes
            ρq_bounded = clamp(ρq[n], ρ[n] * q_min, ρ[n] * q_max)
            Δ += (ρq[n] - ρq_bounded) * WJ[n]
            ρq[n] = ρq_bounded
        end
        iszero(Δ) && return nothing
        weights = zero(FT)
        room = zero(FT)
        for n in nodes
            if takes_mass(ρq[n], ρ[n], q_min, q_max, Δ)
                weights += mass_weight(ρq[n], ρ[n], q_min, Δ) * WJ[n]
                room += ρ[n] * WJ[n]
            end
        end
        room > 0 || return nothing
        for n in nodes
            takes_mass(ρq[n], ρ[n], q_min, q_max, Δ) || continue
            ρq[n] +=
                weights > 0 ? Δ * (mass_weight(ρq[n], ρ[n], q_min, Δ) / weights) :
                Δ * (ρ[n] / room)
        end
        abs(Δ) <= eps(FT) * abs(mass) && return nothing
    end
    return nothing
end

# Whether a node can take a share of the mass `Δ`, and the weight of its share.
takes_mass(ρq, ρ, q_min, q_max, Δ) = Δ > 0 ? ρq < ρ * q_max : ρq > ρ * q_min
mass_weight(ρq, ρ, q_min, Δ) = Δ > 0 ? max(ρq, zero(ρq)) : ρq - ρ * q_min

"""
    add_moved_condensate_slab!(ρq_tot, ρe_tot, ρq, ρq⁰, T, WJ, phase, thp)

Add the change of a condensate mass, `ρq - ρq⁰`, to the total water and energy of its nodes.

The condensate takes the place of dry air of the same mass,
so its energy is the internal energy of `phase` relative to dry air (`condensate_energy_over_dry`).

  - A node that loses mass loses this energy at its own temperature, which therefore stays.
  - A node that gains mass gains the mean energy of the mass that the other nodes lose.
"""
function add_moved_condensate_slab!(ρq_tot, ρe_tot, ρq, ρq⁰, T, WJ, phase, thp)
    (_, Ni, Nj, _) = size(ρq)
    FT = eltype(WJ)
    nodes = CartesianIndices((1:1, 1:Ni, 1:Nj, 1:1))
    lost_mass = zero(FT)
    lost_energy = zero(FT)
    for n in nodes
        lost = max(ρq⁰[n] - ρq[n], zero(FT)) * WJ[n]
        lost_mass += lost
        lost_energy += lost * condensate_energy_over_dry(thp, T[n], phase)
    end
    lost_mass > 0 || return nothing
    for n in nodes
        Δρq = ρq[n] - ρq⁰[n]
        ρq_tot[n] += Δρq
        ρe_tot[n] +=
            Δρq < 0 ? Δρq * condensate_energy_over_dry(thp, T[n], phase) :
            Δρq * (lost_energy / lost_mass)
    end
    return nothing
end

condensate_energy_over_dry(thp, T, ::TD.Liquid) =
    TD.internal_energy_liquid(thp, T) - TD.internal_energy_dry(thp, T)
condensate_energy_over_dry(thp, T, ::TD.Ice) =
    TD.internal_energy_ice(thp, T) - TD.internal_energy_dry(thp, T)

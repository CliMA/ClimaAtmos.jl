#####
##### Lateral relaxation zone of a limited-area grid
#####

# Nodes closer to the boundary than this fraction of an element width are boundary
# nodes. The first interior node of a 4-point GLL element lies 0.28 widths inside.
const BOUNDARY_NODE_TOLERANCE = 0.05

"""
    lateral_relaxation_weight(width, timescale, distance, dt)

Return the fraction of the departure from the target state that the lateral
relaxation removes in one timestep `dt`, at `distance` (in element widths) from the
boundary, for a zone of the given `width` (in element widths) and `timescale`.

The weight is one on the boundary nodes, which hold the target state. Inside the
zone the relaxation rate is `cos²(π distance / (2 width)) / timescale`, applied
exactly over the timestep, and the weight is zero beyond `width`.
"""
function lateral_relaxation_weight(width, timescale, distance, dt)
    FT = typeof(dt)
    distance < FT(BOUNDARY_NODE_TOLERANCE) && return one(FT)
    distance >= width && return zero(FT)
    rate = cospi(FT(distance) / (2 * width))^2 / timescale
    return -expm1(-rate * dt)
end

"""
    lateral_relaxation_cache(Y, lr, params, dt)

Build the cache of the lateral relaxation `lr`. Returns `nothing` when `lr` is
`nothing`, and otherwise a `NamedTuple` with

  - `Y_target`: the target state, initialized to `Y`;
  - `ᶜweight`, `ᶠweight`: the per-step relaxation weights;
  - `ᶜinterior`, `ᶠinterior`: indicators that are zero on the boundary nodes and
    one elsewhere;
  - `Y_prev`, `Y_next`, `interval_index`: for a [`LateralForcingFiles`](@ref)
    forcing, the states of the two files that bracket the current time and the
    index of the first of them (zero before any file is read).
"""
lateral_relaxation_cache(Y, ::Nothing, params, dt) = nothing
function lateral_relaxation_cache(Y, lr::LateralRelaxation, params, dt)
    mesh = Spaces.topology(Spaces.horizontal_space(axes(Y.c))).mesh
    mesh isa CubedSpherePatch || error(
        "The lateral relaxation requires a regional grid, but the horizontal \
         mesh is a $(nameof(typeof(mesh)))",
    )
    (; width, timescale) = lr
    weight(coord) =
        lateral_relaxation_weight(width, timescale, boundary_distance(mesh, coord), dt)
    ᶜweight = weight.(Fields.coordinate_field(Y.c))
    ᶠweight = weight.(Fields.coordinate_field(Y.f))
    ᶜinterior = @. ifelse(ᶜweight < 1, one(dt), zero(dt))
    ᶠinterior = @. ifelse(ᶠweight < 1, one(dt), zero(dt))
    forcing_states =
        isnothing(lr.forcing) ? (;) :
        (; Y_prev = copy(Y), Y_next = copy(Y), interval_index = Ref(0))
    return (;
        Y_target = copy(Y), ᶜweight, ᶠweight, ᶜinterior, ᶠinterior, forcing_states...,
    )
end

"""
    update_lateral_target!(p, t, forcing)

Set the target state `p.lateral_relaxation.Y_target` of the lateral relaxation to
its value at time `t`. With no `forcing` the target is fixed; with a
[`LateralForcingFiles`](@ref) it is interpolated linearly in time between the two
files that bracket `t`, which are read when `t` enters their interval.
"""
update_lateral_target!(p, t, ::Nothing) = nothing
function update_lateral_target!(p, t, forcing::LateralForcingFiles)
    (; Y_target, Y_prev, Y_next, interval_index) = p.lateral_relaxation
    (; files, interval) = forcing
    FT = eltype(p.params)
    thermo_params = CAP.thermodynamics_params(p.params)
    elapsed_intervals = FT(t) / interval
    # The last interval also covers its end time, so that a simulation can end at
    # the time of the last file.
    index = clamp(floor(Int, elapsed_intervals) + 1, 1, length(files) - 1)
    fraction = elapsed_intervals - (index - 1)
    0 <= fraction <= 1 || error(
        "The lateral forcing files cover the times 0 to \
         $((length(files) - 1) * interval) s after the start date, which do not \
         include t = $(FT(t)) s",
    )
    if index != interval_index[]
        if index == interval_index[] + 1
            Y_prev .= Y_next
        else
            Setups.overwrite_from_file!(files[index], nothing, Y_prev, thermo_params)
        end
        Setups.overwrite_from_file!(files[index + 1], nothing, Y_next, thermo_params)
        interval_index[] = index
    end
    @. Y_target = Y_prev + fraction * (Y_next - Y_prev)
    return nothing
end

# Apply `op!(leaf, target_leaf, weight)` to every scalar- or vector-valued
# component of a field whose values may be nested (named) tuples.
function foreach_component(op!::F, field, target, weight) where {F}
    if eltype(field) <: Union{NamedTuple, Tuple}
        foreach(propertynames(field)) do name
            foreach_component(
                op!, getproperty(field, name), getproperty(target, name), weight,
            )
        end
    else
        op!(field, target, weight)
    end
    return nothing
end

relax!(field, target, weight) = @. field += weight * (target - field)
scale!(field, _, factor) = @. field *= factor

"""
    lateral_relaxation!(Y, p, t, lr)

Relax the state `Y` toward the target state of the lateral relaxation at time `t`
in the relaxation zone, in place, and set it to the target state on the boundary
nodes. A no-op when `lr` is `nothing`. Called from `constrain_state!`, once per step.
"""
lateral_relaxation!(Y, p, t, ::Nothing) = nothing
function lateral_relaxation!(Y, p, t, lr::LateralRelaxation)
    update_lateral_target!(p, t, lr.forcing)
    (; Y_target, ᶜweight, ᶠweight) = p.lateral_relaxation
    foreach_component(relax!, Y.c, Y_target.c, ᶜweight)
    foreach_component(relax!, Y.f, Y_target.f, ᶠweight)
    return nothing
end

"""
    hold_lateral_boundary!(Yₜ, Yₜ_lim, p, lr)

Zero the explicit tendencies `Yₜ` and `Yₜ_lim` on the lateral boundary nodes, in
place. A no-op when `lr` is `nothing`.

The weak-form horizontal operators omit the boundary integral, so they are closed
by holding the boundary nodes at the target state (a Dirichlet condition) rather
than by evolving them: the tendencies of the interior nodes then need no boundary
flux, since their test functions vanish on the boundary.
"""
hold_lateral_boundary!(Yₜ, Yₜ_lim, p, ::Nothing) = nothing
function hold_lateral_boundary!(Yₜ, Yₜ_lim, p, ::LateralRelaxation)
    (; ᶜinterior, ᶠinterior) = p.lateral_relaxation
    foreach_component(scale!, Yₜ.c, Yₜ.c, ᶜinterior)
    foreach_component(scale!, Yₜ.f, Yₜ.f, ᶠinterior)
    foreach_component(scale!, Yₜ_lim.c, Yₜ_lim.c, ᶜinterior)
    foreach_component(scale!, Yₜ_lim.f, Yₜ_lim.f, ᶠinterior)
    return nothing
end

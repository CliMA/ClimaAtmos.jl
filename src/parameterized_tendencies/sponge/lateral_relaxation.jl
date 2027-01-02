#####
##### Lateral relaxation zone of a limited-area grid
#####

# Nodes closer to the boundary than this fraction of an element width are boundary
# nodes. The first interior node of a 4-point GLL element lies 0.28 widths inside.
const BOUNDARY_NODE_TOLERANCE = 0.05

# The cell-center variables that are relaxed throughout the zone. Every other
# variable (vertical velocity, condensate, precipitation, subgrid-scale variables)
# is prescribed on the boundary nodes only and evolves freely inside the zone, since
# the driving data carry no usable information about them.
const ZONE_RELAXED_NAMES = (:ρ, :uₕ, :ρe_tot, :ρq_tot)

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
  - `ᶜboundary`, `ᶠboundary`: their complements, one on the boundary nodes;
  - `Y_prev`, `Y_next`, `interval_index`: with a forcing, the two forcing states
    that bracket the current time and the index of the first of them (zero before
    any state is read).
"""
function lateral_relaxation_cache(Y, ::Nothing, params, dt)
    horizontal_mesh(axes(Y.c)) isa CubedSpherePatch &&
        @warn "The regional grid has no lateral relaxation, so nothing holds the \
               state on its lateral boundary"
    return nothing
end
function lateral_relaxation_cache(Y, lr::LateralRelaxation, params, dt)
    mesh = horizontal_mesh(axes(Y.c))
    mesh isa CubedSpherePatch || error(
        "The lateral relaxation requires a regional grid, but the horizontal \
         mesh is a $(nameof(typeof(mesh)))",
    )
    (width, timescale) = oftype.(dt, (lr.width, lr.timescale))
    2 * width < min(mesh.nx, mesh.ny) ||
        @warn "The lateral relaxation zones, $(width) elements wide, cover the whole \
               regional grid of $(mesh.nx) × $(mesh.ny) elements, so no part of it \
               evolves freely"
    weight(coord) =
        lateral_relaxation_weight(width, timescale, boundary_distance(mesh, coord), dt)
    ᶜweight = weight.(Fields.coordinate_field(Y.c))
    ᶠweight = weight.(Fields.coordinate_field(Y.f))
    ᶜinterior = @. ifelse(ᶜweight < 1, one(dt), zero(dt))
    ᶠinterior = @. ifelse(ᶠweight < 1, one(dt), zero(dt))
    ᶜboundary = @. one(dt) - ᶜinterior
    ᶠboundary = @. one(dt) - ᶠinterior
    forcing_states =
        isnothing(lr.forcing) ? (;) :
        (; Y_prev = copy(Y), Y_next = copy(Y), interval_index = Ref(0))
    return (;
        Y_target = copy(Y), ᶜweight, ᶠweight, ᶜinterior, ᶠinterior, ᶜboundary,
        ᶠboundary, forcing_states...,
    )
end

"""
    load_lateral_state!(Y, forcing, index, thermo_params)

Overwrite `Y` with the `index`-th state of the lateral `forcing`, valid
`(index - 1) * forcing.interval` after the simulation epoch.
"""
load_lateral_state!(Y, forcing::LateralForcingFiles, index, thermo_params) =
    Setups.overwrite_from_file!(forcing.files[index], nothing, Y, thermo_params)
load_lateral_state!(Y, forcing::LateralForcingWeatherModel, index, thermo_params) =
    Setups.overwrite_initial_state!(lateral_setup(forcing, index), Y, thermo_params)

"""
    lateral_setup(forcing::LateralForcingWeatherModel, index)

Return the `Setups.WeatherModel` that reads the `index`-th state of the lateral
`forcing`. It carries no temperature perturbation: `initial_temperature_perturbation`
applies to the initial state only. Called from `load_lateral_state!`.
"""
function lateral_setup(forcing::LateralForcingWeatherModel, index)
    (; start_date, interval, use_full_pressure) = forcing
    date = start_date + Dates.Second(round(Int, (index - 1) * interval))
    return Setups.WeatherModel(
        date, use_full_pressure, Setups.RademacherPerturbation(),
    )
end

"""
    last_lateral_interval(forcing)

Return the index of the last interval between consecutive states of the lateral
`forcing`.
"""
last_lateral_interval(forcing::LateralForcingFiles) = length(forcing.files) - 1
last_lateral_interval(::LateralForcingWeatherModel) = typemax(Int)

"""
    update_lateral_target!(p, t, forcing)

Set the target state `p.lateral_relaxation.Y_target` of the lateral relaxation to
its value at time `t`. With no `forcing` the target is fixed; otherwise it is
interpolated linearly in time between the two forcing states that bracket `t`,
which are read when `t` enters their interval.
"""
update_lateral_target!(p, t, ::Nothing) = nothing
update_lateral_target!(p, t, ::HostLateralForcing) = error(
    "The lateral forcing is not available in an AtmosModel that was adapted to a device",
)
function update_lateral_target!(p, t, forcing)
    (; Y_target, Y_prev, Y_next, interval_index) = p.lateral_relaxation
    FT = eltype(p.params)
    thermo_params = CAP.thermodynamics_params(p.params)
    elapsed_intervals = FT(t) / forcing.interval
    # Each interval includes its end time, so that a simulation can end at the time of
    # the last forcing state without reading the one after it. The tolerance, in
    # intervals, covers a stage time that rounding puts just after that end time.
    tolerance = FT(1e-4)
    last_interval = last_lateral_interval(forcing)
    index = clamp(ceil(Int, elapsed_intervals - tolerance), 1, last_interval)
    fraction = elapsed_intervals - (index - 1)
    -tolerance <= fraction <= 1 + tolerance || error(
        "The lateral forcing covers the times 0 to \
         $(last_interval * forcing.interval) s after the start date, which do not \
         include t = $(FT(t)) s",
    )
    fraction = clamp(fraction, FT(0), FT(1))
    if index != interval_index[]
        # `interval_index` is zero until the first states are read
        if interval_index[] > 0 && index == interval_index[] + 1
            Y_prev .= Y_next
        else
            load_lateral_state!(Y_prev, forcing, index, thermo_params)
        end
        load_lateral_state!(Y_next, forcing, index + 1, thermo_params)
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

Relax the density, horizontal velocity, total energy and total water of the state
`Y` toward the target state of the lateral relaxation at time `t` in the relaxation
zone, in place, and set every variable to the target state on the boundary nodes.
A no-op when `lr` is `nothing`. Called from `constrain_state!`, once per step.
"""
lateral_relaxation!(Y, p, t, ::Nothing) = nothing
function lateral_relaxation!(Y, p, t, lr::LateralRelaxation)
    update_lateral_target!(p, t, lr.forcing)
    (; Y_target, ᶜweight, ᶜboundary, ᶠboundary) = p.lateral_relaxation
    foreach(propertynames(Y.c)) do name
        weight = name in ZONE_RELAXED_NAMES ? ᶜweight : ᶜboundary
        foreach_component(
            relax!, getproperty(Y.c, name), getproperty(Y_target.c, name), weight,
        )
    end
    foreach_component(relax!, Y.f, Y_target.f, ᶠboundary)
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

"""
    hold_hyperdiffusion_boundary!(p, lr)

Zero the Laplacians `p.hyperdiff.ᶜ∇²` on the lateral boundary nodes, in place. A
no-op when `lr` is `nothing`.

The hyperdiffusion applies the weak Laplacian twice. The first one lacks the
boundary integral on the boundary nodes, and the second one reads those values at
the interior nodes of the elements along the boundary, whose tendencies are not
zeroed by [`hold_lateral_boundary!`](@ref). Zero Laplacians on the boundary, with
the state held there, close the fourth-order operator.
"""
hold_hyperdiffusion_boundary!(p, ::Nothing) = nothing
function hold_hyperdiffusion_boundary!(p, ::LateralRelaxation)
    (; ᶜinterior) = p.lateral_relaxation
    MatrixFields.unrolled_foreach(values(p.hyperdiff.ᶜ∇²)) do ᶜ∇²χ
        foreach_component(scale!, ᶜ∇²χ, ᶜ∇²χ, ᶜinterior)
    end
    return nothing
end

import ClimaComms
import ClimaCore: Limiters, Spaces, slab

"""
    selected_tracer_names(Y, species)

Return the names of the grid-mean tracers of `Y` that `species` selects.

`species` is `nothing` for every tracer, or a `Tuple` of `FieldName`s (see `tracer_selection`).
"""
selected_tracer_names(Y, ::Nothing) = gs_tracer_names(Y)
selected_tracer_names(Y, species::Tuple) =
    unrolled_filter(name -> name in species, gs_tracer_names(Y))

"""
    check_tracer_selection(Y, species, option)

Raise an error if `species` contains a name that is not a grid-mean tracer of `Y`.

`option` is the name of the option that gives `species`.
"""
check_tracer_selection(Y, ::Nothing, option) = nothing
function check_tracer_selection(Y, species, option)
    tracers = gs_tracer_names(Y)
    unknown = filter(name -> !(name in tracers), species)
    isempty(unknown) || error(
        "`$option` contains $(join(unknown, ", ")), but the grid-mean tracers of this model \
         are $(join(tracers, ", ")).",
    )
    return nothing
end

"""
    set_nonnegative_bounds!(limiter, device)

Set the bounds of the `Limiters.QuasiMonotoneLimiter` to zero and the largest finite value.
"""
function set_nonnegative_bounds!(limiter, device)
    q_bounds = limiter.q_bounds_nbr
    (Nv, _, _, Nh) = size(q_bounds)
    (q_min, q_max) = (zero(eltype(q_bounds)), floatmax(eltype(q_bounds)))
    ClimaComms.@threaded device for h in 1:Nh, v in 1:Nv
        slab_q_bounds = slab(q_bounds, v, h)
        slab_q_bounds[1] = q_min
        slab_q_bounds[2] = q_max
    end
    return nothing
end

"""
    get_sem_quasimonotone_limiter(Y, numerics)

Return the `Limiters.QuasiMonotoneLimiter` that holds the bounds of the tracers of `Y`.

Return `nothing` if `numerics.limiter` is not a `QuasiMonotoneLimiter`.
In a column, also return `nothing`, with a warning.
Raise an error for a name that is not a tracer of `Y`, and for the bounds `:neighborhood` in a plane,
where ClimaCore does not find the neighbors of an element.
"""
function get_sem_quasimonotone_limiter(Y, numerics)
    numerics.limiter isa QuasiMonotoneLimiter || return nothing
    (; species, bounds) = numerics.limiter
    check_tracer_selection(Y, species, "sem_quasimonotone_limiter_species")
    if !do_dss(axes(Y.c))
        @warn "`apply_sem_quasimonotone_limiter` has no effect in a column."
        return nothing
    end
    is_plane = Spaces.horizontal_space(axes(Y.c)) isa Spaces.SpectralElementSpace1D
    is_plane && bounds isa Val{:neighborhood} &&
        error(
            "`sem_quasimonotone_limiter_bounds: neighborhood` does not support `config: plane`, \
             because ClimaCore does not find the neighbors of an element in a plane.",
        )
    limiter = Limiters.QuasiMonotoneLimiter(similar(Y.c.ρ))
    bounds isa Val{:nonnegative} && set_nonnegative_bounds!(limiter, ClimaComms.device(Y.c))
    return limiter
end

"""
    limiters_func!(Y, p, t, ref_Y)

Apply the configured tracer limiters to the prognostic state `Y` in place.

Three limiters may be active, in this order, each skipped when its entry in
`p.numerics` is `nothing`:

 1. **Condensate mass limiter** (`condensate_mass_limiter`):
    bounds each condensate mass by its extrema over the element and its neighbors in `ref_Y`,
    without a change of phase (`limit_condensate_masses!`).
    With 2-moment microphysics, it then bounds the number per mass of droplets and raindrops
    in the same way (`limit_moment_ratios!`).
 2. **SEM quasimonotone limiter** (`sem_quasimonotone_limiter`):
    applies spectral-element limiting to the tracers of `p.atmos.numerics.limiter.species`.
    With `:neighborhood`, it computes the bounds from the reference state `ref_Y`.
    With `:nonnegative`, `set_nonnegative_bounds!` set the bounds when the cache was built.
    If the condensate mass limiter is active, this limiter does not act on the condensate masses
    and on the numbers of droplets and raindrops.
 3. **Vertical mass borrowing limiter** (`vertical_water_borrowing_limiter`):
    enforces nonnegativity by borrowing mass from vertical neighbours. It is
    constructed in the cache as `Limiters.VerticalMassBorrowingLimiter((FT(0),))`,
    so the threshold is zero for every tracer it touches. Because `apply_limiter!`
    takes no species argument, the selection in
    `p.numerics.vertical_water_borrowing_species` is applied here, by filtering the
    loop over tracers (see `selected_tracer_names`). It operates on `ρχ/ρ` with the density `ρ`
    of `ref_Y`, held in scratch, then writes `ρχ` back. The threshold is zero, so the density has
    no effect on the result.

Before the horizontal averaging, the density of `Y` can be negative at a node in a strong wind.
The first two limiters therefore use its positive part.

Whenever the second or the third limiter changes `ρq_tot`, the induced increment
`Δ(ρq_tot)` is measured from the pre- and post-limited states and passed to
`enforce_mass_energy_consistency!`, which updates density and total energy; see the
"Microphysics" page of the docs (`docs/src/microphysics.md`).

# Arguments

  - `Y`: Current state vector, modified in place.
  - `p`: Cache; the limiter configuration is read from `p.numerics` and working
    fields from `p.scratch`.
  - `t`: Current simulation time; unused.
  - `ref_Y`: Reference state used to compute the bounds of the neighborhood.

Returns `nothing`.
"""
NVTX.@annotate function limiters_func!(Y, p, t, ref_Y)
    (;
        sem_quasimonotone_limiter,
        condensate_mass_limiter,
        vertical_water_borrowing_limiter,
        vertical_water_borrowing_species,
    ) =
        p.numerics

    # Total water contains the overshoot of the condensate. This limiter moves both together,
    # so the quasimonotone limiter, which follows, does not remove the overshoot a second time.
    limit_condensate_masses!(Y, p, ref_Y, condensate_mass_limiter)
    limit_moment_ratios!(Y, ref_Y, condensate_mass_limiter)

    # Apply general (SEM quasimonotone) limiter if configured.
    # When ρq_tot is limited, update ρ and ρe_tot for mass and energy consistency.
    if !isnothing(sem_quasimonotone_limiter)
        (; species, bounds) = p.atmos.numerics.limiter
        condensate_names =
            isnothing(condensate_mass_limiter) ? () :
            (sedimenting_mass_names(Y)..., map(ratio -> ratio.moment, moment_ratios(Y))...)
        ρχ_names = unrolled_filter(
            name -> !(name in condensate_names),
            selected_tracer_names(Y, species),
        )
        if @name(ρq_tot) in ρχ_names
            p.scratch.ᶜtemp_scalar_2 .= Y.c.ρq_tot
        end
        ᶜρ⁺ = @. p.scratch.ᶜtemp_scalar_3 = max(Y.c.ρ, 0)
        MatrixFields.unrolled_foreach(ρχ_names) do ρχ_name
            bounds isa Val{:neighborhood} && Limiters.compute_bounds!(
                sem_quasimonotone_limiter,
                MatrixFields.get_field(ref_Y.c, ρχ_name),
                ref_Y.c.ρ,
            )
            Limiters.apply_limiter!(
                MatrixFields.get_field(Y.c, ρχ_name),
                ᶜρ⁺,
                sem_quasimonotone_limiter,
            )
        end
        if @name(ρq_tot) in ρχ_names
            @. p.scratch.ᶜtemp_scalar_2 = Y.c.ρq_tot - p.scratch.ᶜtemp_scalar_2
            enforce_mass_energy_consistency!(Y, p, p.scratch.ᶜtemp_scalar_2)
        end
    end

    # Apply vertical water borrowing limiter if configured
    # Our state stores ρχ (tracer density). Store ρχ/ρ in scratch, apply limiter, then write ρχ back.
    # When ρq_tot is limited, update ρ and ρe_tot for mass and energy consistency.
    if !isnothing(vertical_water_borrowing_limiter)
        ρχ_names = selected_tracer_names(Y, vertical_water_borrowing_species)
        if @name(ρq_tot) in ρχ_names
            p.scratch.ᶜtemp_scalar_2 .= Y.c.ρq_tot
        end
        ᶜχ = p.scratch.ᶜtemp_scalar
        MatrixFields.unrolled_foreach(ρχ_names) do ρχ_name
            ρχ = MatrixFields.get_field(Y.c, ρχ_name)
            ᶜχ .= specific.(ρχ, ref_Y.c.ρ)
            Limiters.apply_limiter!(ᶜχ, ref_Y.c.ρ, vertical_water_borrowing_limiter)
            ρχ .= ᶜχ .* ref_Y.c.ρ
        end
        if @name(ρq_tot) in ρχ_names
            @. p.scratch.ᶜtemp_scalar_2 = Y.c.ρq_tot - p.scratch.ᶜtemp_scalar_2
            enforce_mass_energy_consistency!(Y, p, p.scratch.ᶜtemp_scalar_2)
        end
    end
    return nothing
end

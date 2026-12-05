"""
    start_hyperdiffusion_tendency!(Y, p)

Begin the hyperdiffusion tendencies: fill the Laplacian fields of
`p.hyperdiff.ᶜ∇²` (`prep_hyperdiffusion_tendency!`) and, when the space requires
DSS, start their halo exchanges, so that independent work can run while the
messages are in flight. `finish_hyperdiffusion_tendency!` completes the DSS and
adds the tendencies. Does nothing when `p.atmos.hyperdiff` is `nothing` or `Y` is
on a column space, which has no horizontal discretization. Returns `nothing`.
"""
NVTX.@annotate function start_hyperdiffusion_tendency!(Y, p)
    (isnothing(p.atmos.hyperdiff) || iscolumn(axes(Y.c))) && return nothing
    prep_hyperdiffusion_tendency!(Y, p)
    do_dss(axes(Y.c)) && start_hyperdiffusion_dss!(p)
    return nothing
end

"""
    finish_hyperdiffusion_tendency!(Yₜ, Yₜ_lim, Y, p, t)

Complete the DSS of the fields of `p.hyperdiff.ᶜ∇²` started by
`start_hyperdiffusion_tendency!` and add the hyperdiffusion tendencies
(`apply_tracer_hyperdiffusion_tendency!` and `apply_hyperdiffusion_tendency!`).
Tracer tendencies accumulate into `Yₜ_lim`, which is subject to the tracer
limiters, while momentum, energy, and TKE tendencies accumulate into `Yₜ`. Does
nothing when `start_hyperdiffusion_tendency!` does nothing. Returns `nothing`.
"""
NVTX.@annotate function finish_hyperdiffusion_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    (isnothing(p.atmos.hyperdiff) || iscolumn(axes(Y.c))) && return nothing
    do_dss(axes(Y.c)) && finish_hyperdiffusion_dss!(p)
    apply_tracer_hyperdiffusion_tendency!(Yₜ_lim, Y, p, t)
    apply_hyperdiffusion_tendency!(Yₜ, Y, p, t)
    return nothing
end

"""
    hyperdiffusion_tendency!(Yₜ, Yₜ_lim, Y, p, t)

Add the hyperdiffusion tendencies, with no other work overlapping the DSS of the
Laplacians: `start_hyperdiffusion_tendency!` followed by
`finish_hyperdiffusion_tendency!`. Returns `nothing`.
"""
NVTX.@annotate function hyperdiffusion_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    start_hyperdiffusion_tendency!(Y, p)
    finish_hyperdiffusion_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    return nothing
end

"""
    remaining_tendency!(Yₜ, Yₜ_lim, Y, p, t)

Compute the explicit ("remaining") tendencies of the IMEX splitting.

Zeroes `Yₜ`, then calls `add_remaining_tendency!`, which zeroes `Yₜ_lim` and
accumulates, in order:

 1. `horizontal_advection_tendency!`: `horizontal_tracer_advection_tendency!` (into
    `Yₜ_lim`) and `horizontal_dynamics_tendency!` in one slab loop.
 2. The hyperdiffusion tendencies (tracer part into `Yₜ_lim`). Their Laplacians
    are computed, and their DSS halo exchange is started, before the horizontal
    advection, which runs while the messages are in flight
    (`start_hyperdiffusion_tendency!` and `finish_hyperdiffusion_tendency!`).
 3. `explicit_vertical_advection_tendency!`.
 4. `additional_tendency!` (sponges, forcings, parameterizations, EDMFX SGS terms).

`Yₜ_lim` collects the tracer tendencies that are subject to the horizontal
limiters (see `limiters_func!`); everything else accumulates into `Yₜ`. The
implicitly treated counterparts (vertical acoustic/advective terms, diffusion when
`p.atmos.diff_mode == Implicit()`) live in `implicit_tendency!`.

# Returns

`Yₜ`, the populated main tendency vector.
"""
NVTX.@annotate function remaining_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    Yₜ .= zero(eltype(Yₜ))
    return add_remaining_tendency!(Yₜ, Yₜ_lim, Y, p, t)
end

"""
    add_remaining_tendency!(Yₜ, Yₜ_lim, Y, p, t)

Add the tendencies of `remaining_tendency!` to `Yₜ`, overwriting `Yₜ_lim`.
Returns `Yₜ`.
"""
function add_remaining_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    # The SGS diffusive flux of the cloud condensate reads `ᶜsgs_moments`.
    ensure_sgs_moments!(Y, p)
    Yₜ_lim .= zero(eltype(Yₜ_lim))
    fill_with_nans!(p)  # TODO: would be better to limit this to debug mode (e.g., if p.debug_mode...)
    # The horizontal advection reads only `Y` and precomputed quantities, so it
    # can run while the halo exchange of the hyperdiffusion Laplacians is in
    # flight; the tendencies still accumulate in the same order.
    start_hyperdiffusion_tendency!(Y, p)
    horizontal_advection_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    finish_hyperdiffusion_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    explicit_vertical_advection_tendency!(Yₜ, Y, p, t)
    additional_tendency!(Yₜ, Y, p, t)
    return Yₜ
end

import ClimaCore.Fields as Fields
import ClimaCore.Geometry as Geometry
import ClimaCore.Spaces as Spaces

"""
    z_coordinate_fields(space::Spaces.AbstractSpace)

Return a `NamedTuple` `(; ᶜz, ᶠz)` with the vertical coordinate fields [m] at the
cell centers and cell faces of `space`.
"""
function z_coordinate_fields(space::Spaces.AbstractSpace)
    ᶜz = Fields.coordinate_field(Spaces.center_space(space)).z
    ᶠz = Fields.coordinate_field(Spaces.face_space(space)).z
    return (; ᶜz, ᶠz)
end

"""
    additional_tendency!(Yₜ, Y, p, t)

Aggregate the explicit physical-parameterization, forcing, and subgrid-scale
tendencies into `Yₜ`.

Accumulates contributions from:

  - Sponge layers (viscous and Rayleigh), including grid-scale tracers, TKE, and
    EDMFX updraft fields.
  - Idealized Held-Suarez forcing (when `radiation_mode isa HeldSuarezForcing`).
  - Single-column Coriolis forcing, prescribed large-scale advection, subsidence,
    and external forcings (see `external_forcing_tendency!`).
  - Vertical diffusion and EDMFX SGS diffusive fluxes, only when
    `p.atmos.diff_mode == Explicit()` (implicit diffusion is applied in
    `implicit_tendency!`).
  - Surface fluxes, radiation, EDMFX TKE, and chemistry.
  - Non-orographic and orographic gravity-wave drag.
  - Surface temperature evolution, pressure work, Smagorinsky-Lilly, AMD LES, and
    constant horizontal diffusion.
  - Tracer nonnegativity restoration at the cost of water vapor, and finally
    `zero_velocity_tendency!` for advection tests (which must remain last so no
    later call reintroduces velocity tendencies).

Microphysics and surface precipitation are applied in `implicit_tendency!`,
not here. Called from `remaining_tendency!`. Returns `nothing`.
"""
NVTX.@annotate function additional_tendency!(Yₜ, Y, p, t)

    ᶜuₕ = Y.c.uₕ
    ᶜρ = Y.c.ρ
    (; radiation_mode, microphysics_model, turbconv_model) = p.atmos
    (; rayleigh_sponge) = p.atmos
    (; ls_adv, scm_coriolis) = p.atmos
    (; params) = p
    thermo_params = CAP.thermodynamics_params(params)
    (; ᶜp, ᶜK, ᶜT, ᶜh_tot, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    (; sfc_conditions) = p.precomputed

    if !isnothing(rayleigh_sponge)
        (; ᶜz, ᶠz) = z_coordinate_fields(axes(Y.c))
        zmax = Spaces.z_max(axes(ᶠz))
        draft_indices = StaticOneTo(n_mass_flux_subdomains(turbconv_model))
        χ_names = sgs_tracer_names(Y)
        ρχ_names = unrolled_map(get_ρχ_name, χ_names)
        DataLayouts.foreach_column(
            Yₜ.c, Y.c, ᶜh_tot, ᶜK, ᶜz,
        ) do Yₜc, Yc, ᶜh_tot, ᶜK, ᶜz
            @. Yₜc.uₕ -= β_rayleigh_uₕ(rayleigh_sponge, ᶜz, zmax) * Yc.uₕ
            ᶜβ_tr = @. β_rayleigh_tracer(rayleigh_sponge, ᶜz, zmax)
            if MatrixFields.has_field(Yc, @name(ρtke))
                @. Yₜc.ρtke -= ᶜβ_tr * Yc.ρtke
            end
            # Updrafts relax toward the grid mean.
            for j in draft_indices
                ᶜsgsʲ = Yc.sgsʲs.:($j)
                ᶜsgsʲₜ = Yₜc.sgsʲs.:($j)
                @. ᶜsgsʲₜ.mse -= ᶜβ_tr * (ᶜsgsʲ.mse - (ᶜh_tot - ᶜK))
                @. ᶜsgsʲₜ.q_tot -= ᶜβ_tr * (ᶜsgsʲ.q_tot - specific(Yc.ρq_tot, Yc.ρ))
                MatrixFields.unrolled_foreach(
                    map(tuple, χ_names, ρχ_names),
                ) do (χ_name, ρχ_name)
                    @inline
                    ᶜρχ = MatrixFields.get_field(Yc, ρχ_name)
                    ᶜsgs_χ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                    ᶜsgs_χₜ = MatrixFields.get_field(ᶜsgsʲₜ, χ_name)
                    @. ᶜsgs_χₜ -= ᶜβ_tr * (ᶜsgs_χ - specific(ᶜρχ, Yc.ρ))
                end
            end
        end
    end
    # For HeldSuarezForcing, the radiation_mode is used as the forcing parameter
    forcing = radiation_mode isa HeldSuarezForcing ? radiation_mode : nothing
    hs_args = (ᶜuₕ, ᶜp, params, sfc_conditions.T_sfc, microphysics_model, forcing)
    hs_tendency_uₕ = held_suarez_forcing_tendency_uₕ(hs_args...)
    hs_tendency_ρe_tot = held_suarez_forcing_tendency_ρe_tot(ᶜρ, hs_args...)
    edmf_cor_tend_uₕ = scm_coriolis_tendency_uₕ(ᶜuₕ, scm_coriolis)
    lsa_args =
        (ᶜρ, thermo_params, ᶜT, ᶜp, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, t, ls_adv)
    bc_lsa_tend_ρe_tot = large_scale_advection_tendency_ρe_tot(lsa_args...)

    viscous_sponge_tendency!(Yₜ, Y, p)

    # Held Suarez tendencies. The tendency of an inactive forcing is a
    # `NullBroadcasted`, which is skipped: adding it would copy the field onto
    # itself.
    hs_tendency_uₕ isa NullBroadcasted || @. Yₜ.c.uₕ += hs_tendency_uₕ
    hs_tendency_ρe_tot isa NullBroadcasted || @. Yₜ.c.ρe_tot += hs_tendency_ρe_tot

    subsidence_tendency!(Yₜ, Y, p, t, p.atmos.subsidence)

    bc_lsa_tend_ρe_tot isa NullBroadcasted || @. Yₜ.c.ρe_tot += bc_lsa_tend_ρe_tot
    if microphysics_model isa MoistMicrophysics
        bc_lsa_tend_ρq_tot = large_scale_advection_tendency_ρq_tot(lsa_args...)
        bc_lsa_tend_ρq_tot isa NullBroadcasted || @. Yₜ.c.ρq_tot += bc_lsa_tend_ρq_tot
    end

    edmf_cor_tend_uₕ isa NullBroadcasted || @. Yₜ.c.uₕ += edmf_cor_tend_uₕ

    external_forcing_tendency!(Yₜ, Y, p, t, p.atmos.external_forcing)

    if p.atmos.diff_mode == Explicit()
        vertical_diffusion_boundary_layer_tendency!(
            Yₜ,
            Y,
            p,
            t,
            p.atmos.vertical_diffusion,
        )
        edmfx_sgs_diffusive_flux_tendency!(Yₜ, Y, p, t, p.atmos.turbconv_model)
    end

    surface_flux_tendency!(Yₜ, Y, p, t)

    radiation_tendency!(Yₜ, Y, p, t, p.atmos.radiation_mode)

    # Chemistry tendencies
    chemistry_tendency!(Yₜ, Y, p, t, p.atmos.chemistry_model)

    # Unified microphysics tendencies: always applied in the implicit stage
    # (`implicit_tendency!`). `implicit_microphysics` only controls whether
    # cond/subl flows through the implicit cache with a Jacobian or stays in
    # the frozen bulk tendency; both paths run in the implicit stage.

    non_orographic_gravity_wave_apply_tendency!(
        Yₜ,
        Y,
        p,
        t,
        p.atmos.non_orographic_gravity_wave,
    )
    orographic_gravity_wave_apply_tendency!(
        Yₜ,
        Y,
        p,
        p.atmos.orographic_gravity_wave,
    )

    # NOTE: Microphysics tendencies should be applied before calling this function,
    # because precipitation cache is used in this function
    surface_temp_tendency!(Yₜ, Y, p, t, p.atmos.surface.temperature)

    # NOTE: All ρa tendencies should be applied before calling this function
    pressure_work_tendency!(Yₜ, Y, p, t, p.atmos.turbconv_model)

    sl = p.atmos.smagorinsky_lilly
    horizontal_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, sl)
    if p.atmos.diff_mode == Explicit()
        vertical_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, sl)
    end

    amd_tendency!(Yₜ, Y, p, t, p.atmos.amd_les)

    chd = p.atmos.constant_horizontal_diffusion
    horizontal_constant_diffusion_tendency!(Yₜ, Y, p, t, chd)

    edmfx_sgs_horizontal_diffusive_flux_tendency!(Yₜ, Y, p, t, p.atmos.turbconv_model)

    # Optional tendency to bring negative small tracers back from negative
    # at the cost of water vapor.
    tracer_nonnegativity_vapor_tendency!(Yₜ, Y, p, t, microphysics_model)

    # NOTE: This will zero out all momentum tendencies in the EDMFX advection test,
    # where velocities do not evolve
    # DO NOT add additional velocity tendencies after this function
    zero_velocity_tendency!(Yₜ, Y, p, t)
end

"""
    fully_explicit_tendency!(Yₜ, Yₜ_lim, Y, p, t)

Compute the full tendency explicitly, by adding the tendencies of
`remaining_tendency!` to those of `implicit_tendency!`. The upwinding
reconstruction for `e_tot - Φ`, `q_tot`, and the sedimenting condensates is
applied directly inside `implicit_tendency!` via `energy_humidity_upwinding`.

Experimental timestepping mode used by `args_integrator` when `prescribed_flow` is
set, where the flow is imposed and implicit treatment of sound waves is
unnecessary. Mutates `Yₜ` and `Yₜ_lim`.
"""
function fully_explicit_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    implicit_tendency!(Yₜ, Y, p, t)
    add_remaining_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    return nothing
end

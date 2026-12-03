#####
##### Implicit tendencies
#####

import ClimaCore
import ClimaCore: DataLayouts, Fields, Geometry

"""
    implicit_tendency!(Yₜ, Y, p, t)

Compute the implicitly treated tendency of the state `Y` at time `t`,
overwriting `Yₜ`.

This is the stiff part of the IMEX splitting, containing the terms that are
fast relative to the timestep: vertical advection and the vertical momentum
equation (`implicit_vertical_advection_tendency!`), EDMFX subdomain vertical
advection, entrainment/detrainment, mass flux, boundary conditions, pressure
work, and the updraft `u₃`/`ρa` right-hand sides (`sgs_u₃_implicit_tendency!`,
`sgs_ρa_implicit_tendency!`) evaluated at the Newton iterate. Microphysics sources
and surface precipitation deposition are always applied here; the
`implicit_microphysics` config only decides whether 1M cond/subl flow through
`ᶜmp_tendency_implicit` (refreshed per Newton iterate with a `−dtγ/τ`
Jacobian) or stay in the frozen bulk `ᶜmp_tendency`. Vertical diffusion is
included only when `p.atmos.diff_mode == Implicit()`. All non-EDMFX
configurations dispatch the SGS tendencies to no-ops. Terms that read the same
inputs share column loops (`implicit_vertical_transport_tendency!` with the
microphysics, `implicit_u₃_and_updraft_tendency!`, and
`edmfx_entr_and_mass_flux_tendency!`), and each component of `Yₜ` receives its
terms in the order of the separate functions.

The linearization of this tendency is the Jacobian ``∂Yₜ/∂Y`` computed by the
[`JacobianAlgorithm`](@ref) subtypes; the residual applies the
`grid_mean_upwinding` reconstruction for the vertical transport of
`e_tot - Φ`, `q_tot`, and the non-equilibrium microphysics tracers (keeping
`Φ` and pressure-work fluxes central), and first-order upwind for `ρtke`
(sharing its tridiagonal `(ρtke, ρtke)` block with eddy diffusion and TKE
dissipation when diffusion is implicit). The Jacobian keeps the scalar
transport central: the `ρe_tot`, `ρq_tot`, and sedimenting-tracer diagonal
blocks carry no grid-mean advection operator (`-I`, plus the sedimentation
operator for the tracers), because an upwinded operator there would make the
effective sound speed of the linear solve inconsistent with the momentum
equation and can make the preconditioner singular. For these transports each
Newton iteration is the fixed-point update `x₀ + dtγ T(xₖ)`, so `n` iterations
give a truncated series of backward-Euler upwind: with first-order upwinding
and the default two iterations, the stage is stable and positive for grid-mean
Courant numbers `dtγ |w| / Δz ≤ 1/2`, positivity degrades roughly as `1/n` with
more iterations, and the series converges to backward Euler only below `1/2`.

Reads the precomputed quantities set by `set_implicit_precomputed_quantities!`
(`ᶠu³`, `ᶜp`, sedimentation and precipitation terminal velocities, and
the EDMFX subdomain states), and first evaluates the 1M tendencies that the
stage hooks deferred (`ensure_1m_tendencies!`). Returns `nothing`.

See [Implicit Solver](@ref) for the IMEX formulation.
"""
NVTX.@annotate function implicit_tendency!(Yₜ, Y, p, t)
    fill_with_nans!(p)
    ensure_1m_tendencies!(Y, p)
    Yₜ .= zero(eltype(Yₜ))
    (; microphysics_model, turbconv_model) = p.atmos

    # The terms of `implicit_vertical_advection_tendency!`, with the loop of its
    # `u₃` tendency fused below with those of the updraft `u₃` and `ρa`.
    # Microphysics tendencies are always applied here, in the column loop of the
    # vertical transport when `microphysics_column_fields` has their fields.
    # `implicit_microphysics` only decides whether cond/subl flows through
    # `ᶜmp_tendency_implicit` (refreshed per Newton iter via
    # `ensure_1m_tendencies!` with a `-dtγ/τ` Jacobian) or stays in the frozen
    # bulk `ᶜmp_tendency`.
    mp_fields = microphysics_column_fields(p, microphysics_model, turbconv_model)
    implicit_vertical_transport_tendency!(Yₜ, Y, p, mp_fields)
    vertical_advection_of_water_tendency!(Yₜ, Y, p, t)
    isempty(mp_fields) &&
        microphysics_tendency!(Yₜ, Y, p, t, microphysics_model, turbconv_model)
    surface_precipitation_tendency!(
        Yₜ,
        Y,
        p,
        t,
        p.atmos.surface.temperature,
        microphysics_model,
    )

    # The grid-mean `u₃` tendency and the updraft `u₃` and `ρa` tendencies in one
    # column loop. The updraft tendencies are assigned, so they follow the
    # microphysics, which also adds to `ρa` with 0-moment microphysics.
    implicit_u₃_and_updraft_tendency!(Yₜ, Y, p, t, turbconv_model)

    edmfx_sgs_vertical_advection_tendency!(Yₜ, Y, p, t, turbconv_model)

    if p.atmos.diff_mode == Implicit()
        vertical_diffusion_boundary_layer_tendency!(
            Yₜ,
            Y,
            p,
            t,
            p.atmos.vertical_diffusion,
        )
        vertical_smagorinsky_lilly_tendency!(
            Yₜ,
            Y,
            p,
            t,
            p.atmos.smagorinsky_lilly,
        )
        edmfx_sgs_diffusive_flux_tendency!(Yₜ, Y, p, t, turbconv_model)
    end

    edmfx_entr_and_mass_flux_tendency!(Yₜ, Y, p, t, turbconv_model)

    edmfx_boundary_condition_tendency!(Yₜ, Y, p, t, turbconv_model)

    # NOTE: All ρa tendencies should be applied before calling this function
    pressure_work_tendency!(Yₜ, Y, p, t, turbconv_model)

    # NOTE: This will zero out all momentum tendencies in the edmfx advection test
    # DO NOT add additional velocity tendencies after this function
    zero_velocity_tendency!(Yₜ, Y, p, t)

    return nothing
end

"""
    vertical_transport(ᶜρ, ᶠu³, ᶜχ, dt, upwinding)

Return a lazy center-space broadcast of the flux-form vertical transport
tendency `-∂ᵥ(ρ u³ χ)`, with zero-flux boundary conditions imposed by
`ᶜadvdivᵥ`.

# Arguments

  - `ᶜρ`: Center-space density [kg/m³].
  - `ᶠu³`: Face-space contravariant vertical velocity [1/s].
  - `ᶜχ`: Center-space specific (per-mass) transported quantity.
  - `dt`: Timestep [s]; `ᶠlin_vanleer` receives `zero(dt)` to evaluate the
    Courant-independent MUSCL reconstruction.
  - `upwinding`: Reconstruction of `χ` on faces; one of `Val(:none)` (central
    interpolation), `Val(:first_order)`, `Val(:third_order)`, or
    `Val(:vanleer_limiter)`.
"""
@inline function vertical_transport(ᶜρ, ᶠu³, ᶜχ, dt, ::Val{:none})
    ᶜJ = Fields.local_geometry_field(axes(ᶜρ)).J
    ᶠJ = Fields.local_geometry_field(axes(ᶠu³)).J
    return @. lazy(-(ᶜadvdivᵥ(ᶠinterp(ᶜρ * ᶜJ) / ᶠJ * ᶠu³ * ᶠinterp(ᶜχ))))
end
@inline function vertical_transport(ᶜρ, ᶠu³, ᶜχ, dt, ::Val{:first_order})
    ᶜJ = Fields.local_geometry_field(axes(ᶜρ)).J
    ᶠJ = Fields.local_geometry_field(axes(ᶠu³)).J
    return @. lazy(-(ᶜadvdivᵥ(ᶠinterp(ᶜρ * ᶜJ) / ᶠJ * ᶠupwind1(ᶠu³, ᶜχ))))
end
@inline function vertical_transport(ᶜρ, ᶠu³, ᶜχ, dt, ::Val{:vanleer_limiter})
    ᶜJ = Fields.local_geometry_field(axes(ᶜρ)).J
    ᶠJ = Fields.local_geometry_field(axes(ᶠu³)).J
    # `ᶠlin_vanleer` receives `zero(dt)`, evaluating the `dt`-independent MUSCL
    # reconstruction with the `MonotoneLocalExtrema` (Lin et al. 1994, eq. 5)
    # slope limiter; without the `(1 - |u³| dt)` Lax–Wendroff factor, an
    # explicit forward-Euler step is monotone up to Courant number `1 / 2`.
    return @. lazy(
        -(ᶜadvdivᵥ(ᶠinterp(ᶜρ * ᶜJ) / ᶠJ * ᶠlin_vanleer(ᶠu³, ᶜχ, zero(dt)))),
    )
end
@inline function vertical_transport(ᶜρ, ᶠu³, ᶜχ, dt, ::Val{:third_order})
    ᶜJ = Fields.local_geometry_field(axes(ᶜρ)).J
    ᶠJ = Fields.local_geometry_field(axes(ᶠu³)).J
    return @. lazy(-(ᶜadvdivᵥ(ᶠinterp(ᶜρ * ᶜJ) / ᶠJ * ᶠupwind3(ᶠu³, ᶜχ))))
end

"""
    add_vertical_transport!(ᶜρχₜ, ᶠρ, ᶠu³, ᶜχ, dt, upwinding)

Add the vertical transport of `vertical_transport` to `ᶜρχₜ`, with the face
density `ᶠρ = ᶠinterp(ᶜρ * ᶜJ) / ᶠJ` already computed, so that a fused column loop can
share it between several tracers. Inlined, since it runs inside loop bodies (a lazy
broadcast returned from a function is not inferred there).
"""
@inline add_vertical_transport!(ᶜρχₜ, ᶠρ, ᶠu³, ᶜχ, dt, ::Val{:none}) =
    (@. ᶜρχₜ += -(ᶜadvdivᵥ(ᶠρ * ᶠu³ * ᶠinterp(ᶜχ))); nothing)
@inline add_vertical_transport!(ᶜρχₜ, ᶠρ, ᶠu³, ᶜχ, dt, ::Val{:first_order}) =
    (@. ᶜρχₜ += -(ᶜadvdivᵥ(ᶠρ * ᶠupwind1(ᶠu³, ᶜχ))); nothing)
@inline add_vertical_transport!(
    ᶜρχₜ, ᶠρ, ᶠu³, ᶜχ, dt::FT, ::Val{:vanleer_limiter},
) where {FT} =
    (@. ᶜρχₜ += -(ᶜadvdivᵥ(ᶠρ * ᶠlin_vanleer(ᶠu³, ᶜχ, $(zero(FT))))); nothing)
@inline add_vertical_transport!(ᶜρχₜ, ᶠρ, ᶠu³, ᶜχ, dt, ::Val{:third_order}) =
    (@. ᶜρχₜ += -(ᶜadvdivᵥ(ᶠρ * ᶠupwind3(ᶠu³, ᶜχ))); nothing)

"""
    vertical_advection(ᶠu³, ᶜχ, upwinding)

Return a lazy center-space broadcast of the advective-form vertical advection
tendency `-u³ ∂ᵥχ`, computed as the difference `-(∂ᵥ(u³ χ) - χ ∂ᵥu³)` so that
the same divergence operator (and reconstruction) is used as in
`vertical_transport`. `upwinding` is `Val(:none)` or `Val(:first_order)`, the
two reconstructions of the updraft advection.
"""
vertical_advection(ᶠu³, ᶜχ, ::Val{:none}) =
    @. lazy(-(ᶜadvdivᵥ(ᶠu³ * ᶠinterp(ᶜχ)) - ᶜχ * ᶜadvdivᵥ(ᶠu³)))
vertical_advection(ᶠu³, ᶜχ, ::Val{:first_order}) =
    @. lazy(-(ᶜadvdivᵥ(ᶠupwind1(ᶠu³, ᶜχ)) - ᶜχ * ᶜadvdivᵥ(ᶠu³)))

"""
    updraft_vertical_advection(ᶠu₃ʲ, ᶠuₕ³, ᶜχ, upwinding)
    updraft_ρa_fluxes(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)
    updraft_ρa_flux(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)

The vertical advection of an updraft scalar `ᶜχ` (advective form, with the
`upwinding` of `vertical_advection`), and the first-order upwind face mass flux
`F = F_draft + F_wind` of the updraft, as the pair `(F_draft, F_wind)` and as
their sum. The two parts of the contravariant updraft velocity are upwinded
separately: the draft's own vertical velocity `CT3(ᶠu₃ʲ)` and the component
`ᶠuₕ³` of the horizontal wind across sloping coordinate surfaces. The draft's
own velocity enters as its upward part `max(0, u₃ʲ)`, so the part that depends
on the Newton unknown `u₃ʲ` is always upwinded from below, and the mass flux
carries the non-negative part `max(ρaʲ, 0)` of the upwinded `ρaʲ`: a Newton
iterate can overshoot to `u₃ʲ < 0` where the draft is stagnant, or to
`ρaʲ < 0` below a nearly empty cell, and a downward or negative flux into a
nearly empty cell is amplified by its inverse draft mass in
`updraft_mass_flux_advection`. The draft continuity, the draft scalar
advection, and the grid-mean SGS mass flux (`edmfx_sgs_mass_flux_tendency!`)
all transport with this flux, so they stay consistent at every Newton iterate;
in flux form, the clipping conserves the draft mass. The side the horizontal
part is upwinded from is fixed within the implicit stage, since `uₕ` is not a
Newton unknown. Where the two parts have the same sign, the sum is the upwind
scheme for the full velocity; where they have opposite signs, each part is
upwinded from its own side.
"""
function updraft_vertical_advection(ᶠu₃ʲ, ᶠuₕ³, ᶜχ, upwinding)
    ᶠu³_draft = @. lazy(upward_u³(CT3(ᶠu₃ʲ)))
    ᶜadvection_draft = vertical_advection(ᶠu³_draft, ᶜχ, upwinding)
    ᶜadvection_wind = vertical_advection(ᶠuₕ³, ᶜχ, upwinding)
    return @. lazy(ᶜadvection_draft + ᶜadvection_wind)
end
@inline function updraft_ρa_fluxes(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)
    ᶜρaʲ⁺ = @. lazy(max(zero(ᶜρaʲ), ᶜρaʲ))
    ᶠflux_draft = @. lazy(ᶠupwind1(upward_u³(CT3(ᶠu₃ʲ)), ᶜρaʲ⁺))
    ᶠflux_wind = @. lazy(ᶠupwind1(ᶠuₕ³, ᶜρaʲ⁺))
    return (ᶠflux_draft, ᶠflux_wind)
end
@inline function updraft_ρa_flux(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)
    (ᶠflux_draft, ᶠflux_wind) = updraft_ρa_fluxes(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)
    return @. lazy(ᶠflux_draft + ᶠflux_wind)
end

"""
    updraft_mass_flux_advection(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ, ᶜρʲ, ᶜχ, upwinding, turbconv_model)

The vertical advection of an updraft scalar `ᶜχ` by the updraft mass flux,
`(-∂ᵥ(F χ̂) + χ ∂ᵥF) / ρaʲ`, where `F` is the updraft mass flux of
`updraft_ρa_fluxes` and `χ̂` the face value of `upwinding` (the draft and
horizontal-wind parts reconstructed separately, as in
`updraft_vertical_advection`). Combined with the continuity tendency `-∂ᵥF`, it
changes the updraft content `ρaʲ χ` by `-∂ᵥ(F χ̂)`, the flux the grid mean
receives from the SGS mass flux, so the updraft content stays consistent with
the grid mean in continuous time.

The division by `ρaʲ` uses the regularization of `specific`, as for the updraft
sedimentation: with `w = sgs_weight_function(ρaʲ / ρʲ, a_half)`, the result is
`w (-∂ᵥ(F χ̂) + χ ∂ᵥF) / ρaʲ + (1 - w) V`, where `V` is the velocity-form
advection of `updraft_vertical_advection`, so the advection goes smoothly to
the velocity form where the updraft is thin.
"""
@inline function updraft_mass_flux_advection(
    ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ, ᶜρʲ, ᶜχ, upwinding, turbconv_model,
)
    (ᶠρa_flux_draft, ᶠρa_flux_wind) = updraft_ρa_fluxes(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)
    ᶜmass_advection_draft = vertical_advection(ᶠρa_flux_draft, ᶜχ, upwinding)
    ᶜmass_advection_wind = vertical_advection(ᶠρa_flux_wind, ᶜχ, upwinding)
    ᶜvelocity_advection = updraft_vertical_advection(ᶠu₃ʲ, ᶠuₕ³, ᶜχ, upwinding)
    return @. lazy(
        specific(
            ᶜmass_advection_draft + ᶜmass_advection_wind,
            ᶜρaʲ,
            ᶜρʲ * ᶜvelocity_advection,
            ᶜρʲ,
            turbconv_model,
        ),
    )
end

# The contravariant component of a `CT3` value, and its upward part
# `max(0, u³)`, pointwise.
@inline u³_component(u³) = u³.components.data.:1
@inline upward_u³(u³) = CT3(max(zero(u³_component(u³)), u³_component(u³)))

"""
    add_energy_transport!(ᶜρe_totₜ, ᶠρ, ᶠu³, ᶜe_tot, ᶜΦ, ᶜp, dt, upwinding)

Add the implicit vertical energy transport to `ᶜρe_totₜ`. For `Val(:none)`,
uses the central flux `-∂ᵥ(ᶠρ u³ ᶠinterp(e_tot) + u³ ᶠinterp(p))`. For all
other schemes, applies the upwinding reconstruction to `e_tot - Φ` while
keeping `Φ` and pressure work central:
`-∂ᵥ(ᶠρ ᶠupwind(u³, e_tot-Φ) + ᶠρ u³ ᶠinterp(Φ) + u³ ᶠinterp(p))`.
The upwind operators (`ᶠupwind1`, `ᶠupwind3`, `ᶠlin_vanleer`) already
multiply by `u³` and return a `Contravariant3Vector` flux, so `Φ` must be
kept as a separate `ᶠρ u³ ᶠinterp(Φ)` term rather than added inside the
operator argument. Keeping `Φ` and `p` central preserves the hydrostatic
pair `(p, Φ)` on the same stencil as continuity and gives `ρ(e_tot-Φ)` unit
Jacobian derivative at fixed `ρ`. `dt` is passed for `ᶠlin_vanleer`, which
receives `zero(dt)`. Inlined for the fused column loop.
"""
@inline function add_energy_transport!(
    ᶜρe_totₜ, ᶠρ, ᶠu³, ᶜe_tot, ᶜΦ, ᶜp, dt, ::Val{:none},
)
    @. ᶜρe_totₜ -= ᶜadvdivᵥ(ᶠρ * ᶠu³ * ᶠinterp(ᶜe_tot) + ᶠu³ * ᶠinterp(ᶜp))
    return nothing
end
@inline function add_energy_transport!(
    ᶜρe_totₜ, ᶠρ, ᶠu³, ᶜe_tot, ᶜΦ, ᶜp, dt, ::Val{:first_order},
)
    ᶜe_sans_Φ = @. lazy(ᶜe_tot - ᶜΦ)
    @. ᶜρe_totₜ -= ᶜadvdivᵥ(
        ᶠρ * ᶠupwind1(ᶠu³, ᶜe_sans_Φ) +
        ᶠρ * ᶠu³ * ᶠinterp(ᶜΦ) +
        ᶠu³ * ᶠinterp(ᶜp),
    )
    return nothing
end
@inline function add_energy_transport!(
    ᶜρe_totₜ, ᶠρ, ᶠu³, ᶜe_tot, ᶜΦ, ᶜp, dt, ::Val{:third_order},
)
    ᶜe_sans_Φ = @. lazy(ᶜe_tot - ᶜΦ)
    @. ᶜρe_totₜ -= ᶜadvdivᵥ(
        ᶠρ * ᶠupwind3(ᶠu³, ᶜe_sans_Φ) +
        ᶠρ * ᶠu³ * ᶠinterp(ᶜΦ) +
        ᶠu³ * ᶠinterp(ᶜp),
    )
    return nothing
end
@inline function add_energy_transport!(
    ᶜρe_totₜ, ᶠρ, ᶠu³, ᶜe_tot, ᶜΦ, ᶜp, dt::FT, ::Val{:vanleer_limiter},
) where {FT}
    ᶜe_sans_Φ = @. lazy(ᶜe_tot - ᶜΦ)
    @. ᶜρe_totₜ -= ᶜadvdivᵥ(
        ᶠρ * ᶠlin_vanleer(ᶠu³, ᶜe_sans_Φ, $(zero(FT))) +
        ᶠρ * ᶠu³ * ᶠinterp(ᶜΦ) +
        ᶠu³ * ᶠinterp(ᶜp),
    )
    return nothing
end

"""
    implicit_vertical_advection_tendency!(Yₜ, Y, p, t)

Add the implicit vertical-advection and vertical-momentum tendencies to `Yₜ`.

Adds, in order:

  - The mass flux divergence `-∂ᵥ(ρ u³)` to `Yₜ.c.ρ`, with zero flux through the
    top and bottom boundaries (consistent with the state filter that zeroes `ᶠu³`
    there and with the `ᶜadvdivᵥ_matrix()` used in the manual Jacobian).
  - Vertical transport of energy (and `q_tot` when present) to
    `Yₜ.c.ρe_tot` (and `Yₜ.c.ρq_tot`), applying `grid_mean_upwinding` to
    `e_tot - Φ` while keeping `Φ` and pressure-work fluxes central
    (`add_energy_transport!`).
  - Vertical transport of the non-equilibrium microphysics tracers with the
    `grid_mean_upwinding` scheme and the grid-mean velocity `ᶠu³`, plus
    vertical transport of the microphysics tracers with their terminal velocities
    using downward (`ᶠtop_bias`) biasing and a free-outflow bottom boundary
    (`ᶜprecipdivᵥ`), and the water sedimentation contributions to `ρ`, `ρe_tot`,
    and `ρq_tot` from `vertical_advection_of_water_tendency!`.
  - First-order upwind vertical transport of `ρtke`.
  - The Exner-form pressure gradient and buoyancy tendency
    `-(∂ᵥΦ - ∂ᵥΦ_r + cp_d (θ_v - θ_vr) ∂ᵥΠ)` and the Rayleigh sponge tendency to
    `Yₜ.f.u₃`.

`ρtke` uses first-order upwind advection directly in the residual so its
tridiagonal `(ρtke, ρtke)` block solves advection together with eddy diffusion
and stiff nonlinear TKE dissipation in one M-matrix when diffusion is implicit
(avoiding inhomogeneous diagonal scaling of central fluxes across inversion
interfaces, and omitting velocity blocks so `u³` sign reversals cannot turn a
frozen-donor upwind flux downwind). Vertical advection of passive non-water
tracers by the mean flow is treated explicitly. Returns `nothing`.

The terms are added by three functions with their own column loops:
`implicit_vertical_transport_tendency!`, `vertical_advection_of_water_tendency!`,
and `implicit_u₃_tendency!`. `implicit_tendency!` calls the first two directly,
and fuses the loop of the third with the updraft `u₃` and `ρa` tendencies.
"""
function implicit_vertical_advection_tendency!(Yₜ, Y, p, t)
    implicit_vertical_transport_tendency!(Yₜ, Y, p, ())
    vertical_advection_of_water_tendency!(Yₜ, Y, p, t)
    implicit_u₃_tendency!(Yₜ, Y, p)
    return nothing
end

"""
    implicit_vertical_transport_tendency!(Yₜ, Y, p, mp_fields)

Add the center tendencies of `implicit_vertical_advection_tendency!` other than
water sedimentation (mass, energy, total water, the sedimenting tracers, and
`ρtke`) in one column loop, followed in the same loop by the microphysics
tendencies of `add_microphysics_column_tendencies!` when `mp_fields` holds the
fields of `microphysics_column_fields` (`implicit_tendency!`), and by nothing
when `mp_fields` is `()`.
"""
function implicit_vertical_transport_tendency!(Yₜ, Y, p, mp_fields)
    ᶜJ = Fields.local_geometry_field(axes(Y.c)).J
    ᶠJ = Fields.local_geometry_field(axes(Y.f)).J
    (; ᶠ∂ξ³∂x³, ᶜΦ) = p.core
    (; ᶠu³, ᶜp) = p.precomputed
    (; grid_mean_upwinding) = p.atmos.numerics
    (; turbconv_model) = p.atmos

    # Non-equilibrium microphysics tracers are advected implicitly both by the
    # grid-mean vertical velocity (zero boundary flux) and by their sedimentation
    # terminal velocity (downward-biased, free outflow bottom boundary); the
    # EDMFX difference-form SGS mass flux
    # `-∂ᵥ(ρᵏ aᵏ (u³ᵏ - u³) (χᵏ - χ))` is added on top of this grid-mean
    # transport in `edmfx_sgs_mass_flux_tendency!`. Passive non-water tracers
    # are advected in the explicit tendency.
    sedimenting_names = sedimenting_tracer_names(Y)
    ᶜws = unrolled_map(sedimenting_names) do ρχ_name
        MatrixFields.get_field(p.precomputed, sedimentation_velocity_name(ρχ_name))
    end

    # One fused column loop for the center tendencies: the face density
    # `ᶠinterp(ρ J) / J` is a loop temporary shared by every transport term.
    # `dt_zero` is computed here (outside the closure) so the closure captures a
    # concrete Float64 value rather than Type{Float64}, which is not isbits and
    # would prevent GPU kernel compilation.  It also ensures `add_energy_transport!`
    # and `add_vertical_transport!` receive a fully-typed `dt::FT` argument so
    # `ᶠlin_vanleer`'s `$(zero(FT))` escape resolves to a concrete literal.
    dt_zero = zero(eltype(Y))
    DataLayouts.foreach_column(
        Yₜ.c, Y.c, ᶜJ, ᶠJ, ᶠu³, ᶜp, ᶜΦ, ᶠ∂ξ³∂x³, ᶜws, mp_fields,
        ; maxregs = Val(40),
    ) do Yₜc, Yc, ᶜJ, ᶠJ, ᶠu³, ᶜp, ᶜΦ, ᶠ∂ξ³∂x³, ᶜws, mp_fields
        ᶠρ = @. ᶠinterp(Yc.ρ * ᶜJ) / ᶠJ

        # Mass advection with zero flux through the top and bottom
        # boundaries (ᶜadvdivᵥ). The state filter in
        # set_implicit_precomputed_quantities! also sets ᶠu³ to 0 at both
        # boundaries, and the ρ row of the manual Jacobian is built from
        # ᶜadvdivᵥ_matrix(), so using ᶜadvdivᵥ here keeps the residual, the
        # boundary conditions, and the Jacobian consistent.
        @. Yₜc.ρ -= ᶜadvdivᵥ(ᶠρ * ᶠu³)

        ᶜe_tot = @. lazy(specific(Yc.ρe_tot, Yc.ρ))
        add_energy_transport!(
            Yₜc.ρe_tot,
            ᶠρ,
            ᶠu³,
            ᶜe_tot,
            ᶜΦ,
            ᶜp,
            dt_zero,
            grid_mean_upwinding,
        )
        if MatrixFields.has_field(Yc, @name(ρq_tot))
            ᶜq_tot = @. lazy(specific(Yc.ρq_tot, Yc.ρ))
            add_vertical_transport!(
                Yₜc.ρq_tot, ᶠρ, ᶠu³, ᶜq_tot, dt_zero, grid_mean_upwinding,
            )
        end

        MatrixFields.unrolled_foreach(
            map(tuple, sedimenting_names, ᶜws),
        ) do (ρχ_name, ᶜw)
            @inline
            ᶜρχ = MatrixFields.get_field(Yc, ρχ_name)
            ᶜρχₜ = MatrixFields.get_field(Yₜc, ρχ_name)
            ᶜχ = @. lazy(specific(ᶜρχ, Yc.ρ))
            add_vertical_transport!(ᶜρχₜ, ᶠρ, ᶠu³, ᶜχ, dt_zero, grid_mean_upwinding)
            @. ᶜρχₜ -= ᶜprecipdivᵥ(
                CT3(ᶠ∂ξ³∂x³ * (ᶠρ * ᶠtop_bias(-(ᶜw) * specific_nonneg(ᶜρχ, Yc.ρ)))),
            )
        end

        if MatrixFields.has_field(Yc, @name(ρtke))
            ᶜtke = @. lazy(specific(Yc.ρtke, Yc.ρ))
            add_vertical_transport!(
                Yₜc.ρtke, ᶠρ, ᶠu³, ᶜtke, dt_zero, Val(:first_order),
            )
        end

        isempty(mp_fields) ||
            add_microphysics_column_tendencies!(Yₜc, Yc, mp_fields, turbconv_model)
        return nothing
    end
    return nothing
end

"""
    implicit_u₃_inputs(Yₜ, Y, p)

The fields that `add_implicit_u₃_tendency!` reads and writes in a column loop,
as a named tuple, and its constants `(thermo_params, cp_d, sponge)`. With the
Rayleigh sponge, `sponge` holds the sponge model and the model top, and the
fields include the height of the cell faces; otherwise both are empty tuples.
"""
function implicit_u₃_inputs(Yₜ, Y, p)
    (; ᶜp, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    (; rayleigh_sponge) = p.atmos
    (sponge, ᶠz) =
        isnothing(rayleigh_sponge) ? ((), ()) :
        (
            (rayleigh_sponge, Spaces.z_max(axes(Y.f))),
            Fields.coordinate_field(Y.f).z,
        )
    fields = (;
        Yₜf = Yₜ.f, Yf = Y.f, p.core.ᶠgradᵥ_ᶜΦ, ᶜp, ᶜT, ᶜq_tot_nonneg, ᶜq_liq,
        ᶜq_ice, ᶠz,
    )
    consts = (CAP.thermodynamics_params(p.params), CAP.cp_d(p.params), sponge)
    return (fields, consts)
end

"""
    implicit_u₃_tendency!(Yₜ, Y, p)

Add the pressure gradient, buoyancy, and Rayleigh sponge tendencies of `u₃`
(`add_implicit_u₃_tendency!`) in one column loop.
"""
function implicit_u₃_tendency!(Yₜ, Y, p)
    (fields, consts) = implicit_u₃_inputs(Yₜ, Y, p)
    DataLayouts.foreach_column(fields) do fields
        add_implicit_u₃_tendency!(fields, consts)
    end
    return nothing
end

"""
    add_implicit_u₃_tendency!(fields, consts)

Add the Exner-form pressure gradient and buoyancy tendency
`-(∂ᵥΦ - ∂ᵥΦ_r + cp_d (θ_v - θ_vr) ∂ᵥΠ)` to `Yₜf.u₃` for one column, which is
equivalent to `grad_v(Φ) + grad_v(p) / ρ`, followed by the Rayleigh sponge
tendency, with the fields and constants of `implicit_u₃_inputs`; the virtual
potential temperature is a loop temporary.
"""
@inline function add_implicit_u₃_tendency!(fields, (thermo_params, cp_d, sponge))
    (; Yₜf, Yf, ᶠgradᵥ_ᶜΦ, ᶜp, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶠz) = fields
    ᶜΦ_r = @. lazy(phi_r(thermo_params, ᶜp))
    ᶜθ_v = @. theta_v(thermo_params, ᶜT, ᶜp, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice)
    ᶜθ_vr = @. lazy(theta_vr(thermo_params, ᶜp))
    ᶜΠ = @. lazy(TD.exner_given_pressure(thermo_params, ᶜp))
    @. Yₜf.u₃ -= ᶠgradᵥ_ᶜΦ - ᶠgradᵥ(ᶜΦ_r) +
                 cp_d * (ᶠinterp(ᶜθ_v - ᶜθ_vr)) * ᶠgradᵥ(ᶜΠ)
    if !isempty(sponge)
        (sponge_model, zmax) = sponge
        @. Yₜf.u₃ += -β_rayleigh_u₃(sponge_model, ᶠz, zmax) * Yf.u₃
    end
    return nothing
end

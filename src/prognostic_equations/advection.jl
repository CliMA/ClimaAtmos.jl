#####
##### Advection and dynamics tendencies
#####

using LinearAlgebra: ×, dot
import ClimaCore.Fields as Fields
import ClimaCore.Geometry as Geometry

"""
    horizontal_dynamics_tendency!(Yₜ, Y, p, t)

Add the explicit horizontal dynamics tendencies: horizontal advection of grid-mean
and EDMFX-subdomain prognostic variables, plus the horizontal pressure-gradient,
kinetic-energy-gradient, and geopotential-gradient forces on `uₕ`.

Increments (all with a minus sign, i.e., flux divergences and gradients are sinks):

  - `Yₜ.c.ρ`: horizontal mass-flux divergence `∇ₕ⋅(ρu)`.
  - `Yₜ.c.ρe_tot`: horizontal total-enthalpy-flux divergence `∇ₕ⋅(ρu h_tot)`.
  - `Yₜ.c.ρtke`: horizontal TKE-flux divergence, when the turbulence-convection model
    carries prognostic TKE.
  - `Yₜ.c.uₕ`: gradients of kinetic energy and geopotential (relative to a reference
    state) plus the pressure gradient in a split form,
    `cp_d/2 [θᵥ′ ∇Π + ∇(θᵥ′ Π) - Π ∇θᵥ′]`, where `θᵥ′` is the virtual potential
    temperature minus its reference profile and `Π` is the Exner function, plus
    the vector-invariant term `(f³ + ω³) × u` with the vertical Coriolis
    parameter `ᶜf³` and the vertical vorticity `ω³ = wcurlₕ(uₕ)` (0 on 2D
    spaces).
  - `Yₜ.c.sgsʲs.:(j).ρa` and `Yₜ.c.sgsʲs.:(j).mse` for each updraft `j`, when
    `p.atmos.turbconv_model isa PrognosticEDMFX` (advective form for `mse`). On
    DG spaces the element-local terms are completed with interface fluxes by
    `dg_sgs_dynamics_completion!`.
  - `Yₜ.f.sgsʲs.:(j).u₃` for each updraft `j` on DG spaces: a face jump penalty.

Reads `Y.c` and, from the cache `p`, the precomputed fields `ᶜu`, `ᶜK`, `ᶜp`, `ᶜT`,
`ᶜq_liq`, `ᶜq_ice`, `ᶜq_tot_nonneg`, `ᶜh_tot` (and, for `PrognosticEDMFX`, the draft
velocities, evaluated into `p.scratch.ᶜtemp_C123s` by `set_draft_velocities!`) and
the geopotential `ᶜΦ` and Coriolis parameter `ᶜf³` from `p.core`, in the slab loop of
`horizontal_advection_tendency!`. Called from `remaining_tendency!` (through
`horizontal_advection_tendency!`), i.e., placed in the explicit part of the IMEX
splitting. Returns `nothing`. The continuous-form equations are documented on the
"Equations" page of the docs (`docs/src/equations.md`).
"""
NVTX.@annotate function horizontal_dynamics_tendency!(Yₜ, Y, p, t)
    horizontal_advection_tendency!(Yₜ, nothing, Y, p, t)
    return nothing
end

"""
    horizontal_tracer_advection_tendency!(Yₜ, Y, p, t)

Add the explicit horizontal advection tendencies for grid-mean tracers and for
EDMFX-subdomain tracers.

Increments (with a minus sign on each flux divergence):

  - Every grid-mean tracer `Yₜ.c.ρχ`: flux-form advection `∇ₕ⋅(ρu χ)` for all
    prognostic tracer variables in `Y.c` (identified by `gs_tracer_names`).
  - `Yₜ.c.sgsʲs.:(j).q_tot`, when `p.atmos.turbconv_model isa PrognosticEDMFX`:
    advective-form advection with the updraft velocity `ᶜuʲs`.
  - Every auto-discovered SGS tracer in `Yₜ.c.sgsʲs.:(j)` (microphysics species and
    user-defined passive tracers, from `sgs_tracer_names`), also in advective form.
    On DG spaces the updraft terms are completed with interface fluxes by
    `dg_sgs_tracer_completion!`.

Reads `Y.c`, the precomputed velocity `ᶜu` (and the draft velocities for `PrognosticEDMFX`) from
`p`, in the slab loop of `horizontal_advection_tendency!`. `t` is unused. Called
from `remaining_tendency!` (through `horizontal_advection_tendency!`) with the
limited tendency vector `Yₜ_lim`, so these tendencies pass through the tracer
limiters. Returns `nothing`.
"""
NVTX.@annotate function horizontal_tracer_advection_tendency!(Yₜ, Y, p, t)
    horizontal_advection_tendency!(nothing, Yₜ, Y, p, t)
    return nothing
end

"""
    horizontal_advection_tendency!(Yₜ, Yₜ_lim, Y, p, t)

Add the tendencies of `horizontal_dynamics_tendency!` to `Yₜ` and those of
`horizontal_tracer_advection_tendency!` to `Yₜ_lim` in one fused slab loop, which
reads `Y.c` and the precomputed fields once. Either tendency vector can be
`nothing`, which skips its tendencies. `t` is unused. Returns `nothing`.

On DG spaces the slab loop adds the element-local terms, which
`dg_horizontal_advection_completion!` completes with the interface terms; the
flux-form DG dynamics (`dg_equation_form = fddg`) replace the slab loop with
`dg_fddg_horizontal_advection_tendency!`.
"""
NVTX.@annotate function horizontal_advection_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    is_dg = is_dg_horizontal(axes(Y.c))
    is_dg && p.atmos.numerics.dg_equation_form === Val(:fddg) &&
        return dg_fddg_horizontal_advection_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    (; turbconv_model) = p.atmos
    (; ᶜu) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    cp_d = thermo_params.cp_d
    # The vertical vorticity vanishes on 2D spaces. On DG spaces it carries
    # face liftings, which a slab loop cannot compute, so it is added after the
    # loop.
    is_3d = Val(
        eltype(Fields.coordinate_field(Y.c)) <: Geometry.Abstract3DPoint && !is_dg,
    )
    # (materialized: the slab loop below applies horizontal operators to them)
    ᶜuʲs =
        turbconv_model isa PrognosticEDMFX ?
        set_draft_velocities!(p.scratch.ᶜtemp_C123s, Y, p) : ()
    # An absent tendency vector, and the inputs that only its tendencies read,
    # are empty tuples.
    Yₜc = isnothing(Yₜ) ? () : Yₜ.c
    Yₜ_limc = isnothing(Yₜ_lim) ? () : Yₜ_lim.c
    ᶜdynamics_inputs =
        isnothing(Yₜ) ? () :
        (
            p.precomputed.ᶜK, p.precomputed.ᶜp, p.precomputed.ᶜT,
            p.precomputed.ᶜq_tot_nonneg, p.precomputed.ᶜq_liq,
            p.precomputed.ᶜq_ice, p.precomputed.ᶜh_tot, p.core.ᶜΦ, p.core.ᶜf³,
        )
    ρχ_names = isnothing(Yₜ_lim) ? () : gs_tracer_names(Y)
    χ_names =
        isnothing(Yₜ_lim) || !(turbconv_model isa PrognosticEDMFX) ? () :
        (@name(q_tot), sgs_tracer_names(Y)...)

    DataLayouts.foreach_slab(
        Yₜc, Yₜ_limc, Y.c, ᶜu, ᶜuʲs, ᶜdynamics_inputs,
    ) do Yₜc, Yₜ_limc, Yc, ᶜu, ᶜuʲs, ᶜdynamics_inputs
        (ᶜu, ᶜuʲs, ᶜdynamics_inputs) = register_copy((ᶜu, ᶜuʲs, ᶜdynamics_inputs))
        ᶜρu = @. Yc.ρ * ᶜu
        MatrixFields.unrolled_foreach(ρχ_names) do ρχ_name
            @inline
            ᶜρχ = MatrixFields.get_field(Yc, ρχ_name)
            ᶜρχₜ = MatrixFields.get_field(Yₜ_limc, ρχ_name)
            ᶜχ = @. specific(ᶜρχ, Yc.ρ)
            ᶜdivₕρuχ = @. split_divₕ(ᶜρu, ᶜχ)
            @. ᶜρχₜ -= ᶜdivₕρuχ
        end
        if ᶜdynamics_inputs !== ()
            (ᶜK, ᶜp, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜh_tot, ᶜΦ, ᶜf³) =
                ᶜdynamics_inputs
            @. Yₜc.ρ -= split_divₕ(ᶜρu, 1)
            ᶜh = register_copy(ᶜh_tot)
            ᶜdivₕρuh = @. split_divₕ(ᶜρu, ᶜh)
            @. Yₜc.ρe_tot -= ᶜdivₕρuh
            if use_prognostic_tke(turbconv_model)
                ᶜtke = @. specific(Yc.ρtke, Yc.ρ)
                ᶜdivₕρutke = @. split_divₕ(ᶜρu, ᶜtke)
                @. Yₜc.ρtke -= ᶜdivₕρutke
            end
            # split form pressure gradient: 0.5 * cp_d * [θv ∇Π + ∇(θv Π) - Π∇θv]
            ᶜΦ_r = @inline @. lazy(phi_r(thermo_params, ᶜp))
            ᶜθ_v = @. theta_v(thermo_params, ᶜT, ᶜp, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice)
            ᶜθ_v_diff = @. ᶜθ_v - theta_vr(thermo_params, ᶜp)
            ᶜΠ = @. TD.exner_given_pressure(thermo_params, ᶜp)
            # The vertical Coriolis parameter and vorticity
            ᶜfω³ = is_3d isa Val{true} ? (@. ᶜf³ + wcurlₕ(Yc.uₕ)) : ᶜf³
            @. Yₜc.uₕ -=
                C12(
                    gradₕ(ᶜK + ᶜΦ - ᶜΦ_r) +
                    cp_d *
                    (
                        ᶜθ_v_diff * gradₕ(ᶜΠ) + gradₕ(ᶜθ_v_diff * ᶜΠ) -
                        ᶜΠ * gradₕ(ᶜθ_v_diff)
                    ) / 2,
                ) + ᶜfω³ × CT12(ᶜu)
            # Without the C12(), the right-hand side would be a C1 or C2 in 2D space.
        end
        turbconv_model isa PrognosticEDMFX || return nothing
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            ᶜsgsʲ = Yc.sgsʲs.:($j)
            ᶜuʲ = ᶜuʲs.:($j)
            ᶜdivₕuʲ = @. split_divₕ(ᶜuʲ, 1)
            if ᶜdynamics_inputs !== ()
                ᶜsgsʲₜ = Yₜc.sgsʲs.:($j)
                @. ᶜsgsʲₜ.ρa -= split_divₕ(ᶜsgsʲ.ρa * ᶜuʲ, 1)
                # Advective form, sharing the divergence of the updraft velocity
                ᶜmseʲ = register_copy(ᶜsgsʲ.mse)
                ᶜmse_advʲ = @. split_divₕ(ᶜuʲ, ᶜmseʲ) - ᶜmseʲ * ᶜdivₕuʲ
                @. ᶜsgsʲₜ.mse -= ᶜmse_advʲ
            end
            # Total water, then the auto-discovered SGS tracers (microphysics
            # species and any user-defined passive tracers)
            MatrixFields.unrolled_foreach(χ_names) do χ_name
                @inline
                ᶜχʲ = register_copy(MatrixFields.get_field(ᶜsgsʲ, χ_name))
                ᶜχʲₜ = MatrixFields.get_field(Yₜ_limc.sgsʲs.:($j), χ_name)
                ᶜadvʲ = @. split_divₕ(ᶜuʲ, ᶜχʲ) - ᶜχʲ * ᶜdivₕuʲ
                @. ᶜχʲₜ -= ᶜadvʲ
            end
        end
    end
    is_dg && dg_horizontal_advection_completion!(Yₜ, Yₜ_lim, Y, p, t)
    return nothing
end

"""
    dg_horizontal_advection_completion!(Yₜ, Yₜ_lim, Y, p, t)

Add to the element-local tendencies of `horizontal_advection_tendency!` on DG
spaces the vector-invariant term `ω³ × u` of the lifted vertical vorticity and
the interface terms of the dynamics (to `Yₜ`) and of the tracers (to `Yₜ_lim`).
Either tendency vector can be `nothing`, which skips its terms.
"""
function dg_horizontal_advection_completion!(Yₜ, Yₜ_lim, Y, p, t)
    (; turbconv_model) = p.atmos
    if !isnothing(Yₜ)
        if eltype(Fields.coordinate_field(Y.c)) <: Geometry.Abstract3DPoint
            (; ᶜu) = p.precomputed
            ᶜω³ = p.scratch.ᶜdg_ω³
            dg_ω³!(ᶜω³, Y)
            @. Yₜ.c.uₕ -= ᶜω³ × CT12(ᶜu)
        end
        use_prognostic_tke(turbconv_model) &&
            dg_ρtke_interface_completion!(Yₜ, Y, p)
        dg_horizontal_dynamics_completion!(Yₜ, Y, p, t)
        turbconv_model isa PrognosticEDMFX &&
            dg_sgs_dynamics_completion!(Yₜ, Y, p)
    end
    if !isnothing(Yₜ_lim)
        dg_horizontal_tracer_completion!(Yₜ_lim, Y, p, t)
        turbconv_model isa PrognosticEDMFX &&
            dg_sgs_tracer_completion!(Yₜ_lim, Y, p)
    end
    return nothing
end

"""
    dg_fddg_horizontal_advection_tendency!(Yₜ, Yₜ_lim, Y, p, t)

Add the tendencies of `horizontal_advection_tendency!` with the flux-form DG
dynamics (`dg_equation_form = fddg`): the flux-form dynamics, which contain the
horizontal momentum advection, and the Coriolis term `f³ × u` to `Yₜ`, and the
tracer transport, which rides the density flux of the dynamics, to `Yₜ_lim`.
Either tendency vector can be `nothing`, which skips its terms.
"""
function dg_fddg_horizontal_advection_tendency!(Yₜ, Yₜ_lim, Y, p, t)
    (; turbconv_model) = p.atmos
    if !isnothing(Yₜ)
        (; ᶜu) = p.precomputed
        dg_fddg_horizontal_dynamics!(Yₜ, Y, p, t)
        @. Yₜ.c.uₕ -= p.core.ᶜf³ × CT12(ᶜu)
        # ρtke rides the density flux of the dynamics like the grid-mean tracers
        use_prognostic_tke(turbconv_model) && dg_fddg_tke_advection!(Yₜ, Y, p)
        # the updraft ρaʲ and mseʲ ride the same density flux
        turbconv_model isa PrognosticEDMFX && dg_fddg_sgs_dynamics!(Yₜ, Y, p)
        # with the vector-invariant vertical exchange, w and every wʲ get the
        # same face jump penalty
        p.atmos.numerics.dg_fddg_vertical === Val(:vi) &&
            dg_w_penalty!(Yₜ, Y, p; grid_mean = true)
    end
    if !isnothing(Yₜ_lim)
        dg_fddg_tracer_transport!(Yₜ_lim, Y, p)
        turbconv_model isa PrognosticEDMFX &&
            dg_fddg_sgs_tracer_transport!(Yₜ_lim, Y, p)
    end
    return nothing
end

"""
    ᶜρq_tot_vertical_transport_bc(flow, thermo_params, t, ᶠu³)

Return the `ρq_tot` tendency from the prescribed surface moisture flux of a
`PrescribedFlow` configuration.

Builds a face divergence whose only nonzero contribution is the bottom-boundary
flux `ρu₃qₜ` prescribed by `get_ρu₃qₜ_surface`, so only the cell adjacent to the
surface is affected.

# Arguments

  - `flow`: The prescribed flow model (`PrescribedFlow`), or `nothing` for no effect.
  - `thermo_params`: Thermodynamic parameters, needed to compute surface air density.
  - `t`: Current simulation time.
  - `ᶠu³`: Face contravariant vertical velocity field (used only for its space and
    element type).

# Returns

A lazy broadcast with the surface vertical-transport tendency of `ρq_tot`, or a
`NullBroadcasted()` when `flow` is `nothing`.
"""
ᶜρq_tot_vertical_transport_bc(::Nothing, _, _, _) = NullBroadcasted()
@inline function ᶜρq_tot_vertical_transport_bc(flow::PrescribedFlow, thermo_params, t, ᶠu³)
    ρu₃qₜ_sfc_bc = get_ρu₃qₜ_surface(flow, thermo_params, t)
    ᶜadvdivᵥ = Operators.DivergenceF2C(; bottom = Operators.SetValue(ρu₃qₜ_sfc_bc))
    return @. lazy(-(ᶜadvdivᵥ(zero(ᶠu³))))
end

"""
    explicit_vertical_advection_tendency!(Yₜ, Y, p, t)

Add the explicitly treated vertical advection tendencies: vector-invariant momentum
advection (with Coriolis and vorticity terms) and vertical transport of passive
non-water tracers.

Increments:

  - Every passive grid-mean tracer `Yₜ.c.ρχ` in `passive_gs_tracer_names(Y)` (`ρe_tot`,
    `ρq_tot`, sedimenting microphysics tracers, and `ρtke` are advected implicitly):
    flux-form `vertical_transport` with the grid-mean flow `ᶠu³` and the
    `p.atmos.numerics.tracer_upwinding` scheme.
  - `Yₜ.c.ρq_tot`: the prescribed-flow surface flux from
    `ᶜρq_tot_vertical_transport_bc`, when moisture is present.
  - `Yₜ.c.uₕ` and `Yₜ.f.u₃`: vector-invariant vertical advection built from the
    vorticity `ᶠω¹²`, the Coriolis field `ᶠf¹²`, and the kinetic-energy gradient
    `∇ᵥK`; the shallow-atmosphere branch (`ᶠf¹² === nothing`) omits the horizontal
    Coriolis components. The vertical vorticity and Coriolis terms of `Yₜ.c.uₕ`
    are added by `horizontal_dynamics_tendency!`.
  - `Yₜ.f.sgsʲs.:(j).u₃` for each prognostic updraft: the analogous vector-invariant
    terms with updraft vorticities and kinetic energies.

Reads `Y`, the core field `ᶠf¹²`, the precomputed `ᶜu`, `ᶠu³`, and `ᶜK`, the
draft velocities evaluated from `Y` (`ᶜdraft_velocity`, for prognostic
updrafts), and scratch space. Called from
`remaining_tendency!`. Returns `nothing`.
"""
NVTX.@annotate function explicit_vertical_advection_tendency!(Yₜ, Y, p, t)
    (; turbconv_model, prescribed_flow) = p.atmos
    n = n_prognostic_mass_flux_subdomains(turbconv_model)
    n_val = Val(n)
    (; dt) = p
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    (; ᶠf¹²) = p.core
    (; ᶜu, ᶠu³, ᶜK) = p.precomputed
    (; tracer_upwinding) = p.atmos.numerics
    thermo_params = CAP.thermodynamics_params(p.params)

    ᶠω¹² = p.scratch.ᶠtemp_CT12
    ᶠω¹²ʲs = p.scratch.ᶠtemp_CT12ʲs

    # With `dg_fddg_vertical = full_flux` the vertical transport of uₕ is the
    # staggered flux form of dg_fddg_vertical_flux! and the horizontal
    # advection of u₃ and of every u₃ʲ is the dual-grid flux form of
    # dg_fddg_w_flux!, so the horizontal curls of u₃ and u₃ʲ are not added
    # below, the ω¹² terms of u₃ are dropped and only the Coriolis terms stay.
    fddg_vflux =
        is_dg_horizontal(axes(Y.c)) &&
        p.atmos.numerics.dg_equation_form === Val(:fddg) &&
        p.atmos.numerics.dg_fddg_vertical === Val(:full_flux)

    # The vertical curl and its copies for the drafts in one column loop.
    if n > 0
        DataLayouts.foreach_column(ᶠω¹², ᶠω¹²ʲs, Y.c.uₕ) do ᶠω¹², ᶠω¹²ʲs, ᶜuₕ
            @. ᶠω¹² = ᶠcurlᵥ(ᶜuₕ)
            ntuple(n_val) do j
                @inline
                ᶠω¹²ʲ = getproperty(ᶠω¹²ʲs, j)
                @. ᶠω¹²ʲ = ᶠω¹²
            end
        end
    else
        @. ᶠω¹² = ᶠcurlᵥ(Y.c.uₕ)
    end
    if is_dg_horizontal(axes(Y.f))
        if !fddg_vflux
            dg_ω¹²_horizontal!(ᶠω¹², Y.f.u₃)
            for j in 1:n
                dg_ω¹²_horizontal!(ᶠω¹²ʲs.:($j), Y.f.sgsʲs.:($j).u₃)
            end
        end
    else
        @. ᶠω¹² += CT12(wcurlₕ(Y.f.u₃))
        for j in 1:n
            @. ᶠω¹²ʲs.:($$j) += CT12(wcurlₕ(Y.f.sgsʲs.:($$j).u₃))
        end
    end
    # Without the CT12(), the right-hand side would be a CT1 or CT2 in 2D space.

    if !(p.atmos.microphysics_model isa DryModel)
        vtt_bc =
            ᶜρq_tot_vertical_transport_bc(prescribed_flow, thermo_params, t, ᶠu³)
        @. Yₜ.c.ρq_tot += vtt_bc
    end

    # Vertical advection of passive non-water tracers with the grid-mean flow.
    # Water tracers (ρq_tot and sedimenting condensate/precipitation species)
    # and ρtke are advected in `implicit_vertical_advection_tendency!`.
    tracer_names = passive_gs_tracer_names(Y)
    drafts = ntuple(
        j -> (ᶠω¹²ʲs.:($j), Y.f.sgsʲs.:($j).u₃, Yₜ.f.sgsʲs.:($j).u₃),
        n_val,
    )

    # The passive-tracer transports and vector-invariant momentum advection in
    # one fused column loop: the face density is a loop temporary shared by
    # every transport, and the vorticity is read from scratch once.
    DataLayouts.foreach_column(
        Yₜ.c, Yₜ.f, Y.c, ᶜJ, ᶠJ, ᶠu³, ᶜu, ᶜK, ᶠω¹², drafts,
        something(ᶠf¹², ()),
    ) do Yₜc, Yₜf, Yc, ᶜJ, ᶠJ, ᶠu³, ᶜu, ᶜK, ᶠω¹², drafts, ᶠf¹²
        ᶜρ = Yc.ρ
        ᶠρ = @. ᶠinterp(ᶜρ * ᶜJ) / ᶠJ

        MatrixFields.unrolled_foreach(tracer_names) do ρχ_name
            @inline
            ᶜρχ = MatrixFields.get_field(Yc, ρχ_name)
            ᶜρχₜ = MatrixFields.get_field(Yₜc, ρχ_name)
            ᶜχ = @. lazy(specific(ᶜρχ, ᶜρ))
            add_vertical_transport!(ᶜρχₜ, ᶠρ, ᶠu³, ᶜχ, dt, tracer_upwinding)
        end

        # In a deep atmosphere, the vorticity carries the horizontal Coriolis term.
        ᶠω¹²_tot = ᶠf¹² === () ? ᶠω¹² : (@. lazy(ᶠf¹² + ᶠω¹²))
        ᶜu¹² = @. CT12(ᶜu)
        if fddg_vflux
            if ᶠf¹² !== ()
                @. Yₜc.uₕ -=
                    ᶜinterp(ᶠf¹² × (ᶠinterp(ᶜρ * ᶜJ) * ᶠu³)) / (ᶜρ * ᶜJ)
                @. Yₜf.u₃ -= ᶠf¹² × ᶠinterp(ᶜu¹²)
            end
        else
            @. Yₜc.uₕ -= ᶜinterp(ᶠω¹²_tot × (ᶠinterp(ᶜρ * ᶜJ) * ᶠu³)) / (ᶜρ * ᶜJ)
            @. Yₜf.u₃ -= ᶠω¹²_tot × ᶠinterp(ᶜu¹²) + ᶠgradᵥ(ᶜK)
        end
        MatrixFields.unrolled_foreach(drafts) do (ᶠω¹²ʲ, ᶠu₃ʲ, ᶠu₃ʲₜ)
            @inline
            # The draft velocity and kinetic energy, and the vertical part of
            # the kinetic energy at faces.
            ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, ᶠu₃ʲ)
            ᶜKʲ = compute_kinetic(Yc.uₕ, ᶠu₃ʲ)
            ᶠKᵥʲ = @inline @. lazy((adjoint(CT3(ᶠu₃ʲ)) * ᶠu₃ʲ) / 2)
            ᶠω¹²ʲ_tot = ᶠf¹² === () ? ᶠω¹²ʲ : (@. lazy(ᶠf¹² + ᶠω¹²ʲ))
            @. ᶠu₃ʲₜ -=
                ᶠω¹²ʲ_tot × ᶠinterp(CT12(ᶜuʲ)) + ᶠgradᵥ(ᶜKʲ - ᶜinterp(ᶠKᵥʲ))
        end
        return nothing
    end
end

"""
    edmfx_sgs_vertical_advection_tendency!(Yₜ, Y, p, t, turbconv_model)
    edmfx_sgs_vertical_advection_tendency!(Yₜ, Y, p, t, turbconv_model::PrognosticEDMFX)

Add the implicit vertical advection, buoyancy, and sedimentation tendencies for
the EDMFX updraft prognostic variables.

The fallback method is a no-op for turbulence-convection models other than
`PrognosticEDMFX`. For `PrognosticEDMFX`, this increments, for each updraft `j`:

  - `Yₜ.c.sgsʲs.:(j).mse`: the pressure work of the hydrostatic grid mean
    (geopotential gradient times the updraft density excess `(ρʲ − ρ) / ρʲ`
    over the grid-mean density `ρ`, `ᶜρ_diffʲs + ᶜρ_ref_excess / ρʲ`),
    advective-form vertical advection with
    the updraft velocity using the `p.atmos.numerics.edmfx_mse_humidity_upwinding`
    scheme, and the static energy `h_μ(Tʲ) + Φ` carried by condensate and
    precipitation sedimentation (with laterally entrained environment condensate
    at `h_μ(T⁰) + Φ`).
  - `Yₜ.c.sgsʲs.:(j).q_tot`: advective-form vertical advection (same scheme), plus
    the total-water contribution of condensate and precipitation sedimentation.
  - Every auto-discovered SGS tracer (from `sgs_tracer_names`): advective-form
    vertical advection, with the same `edmfx_mse_humidity_upwinding` scheme as
    `mse` and `q_tot` for the sedimenting microphysics species (so the updraft
    condensates, total water, and energy cross each face with one
    reconstruction) and `p.atmos.numerics.edmfx_tracer_upwinding` for the
    passive tracers.
  - For `NonEquilibriumMicrophysics1M`/`NonEquilibriumMicrophysics2M`, the updraft
    microphysics species (`q_lcl`, `q_icl`, `q_rai`, `q_sno`, and for 2M also `n_lcl`
    and `n_rai`): within-updraft sedimentation with lateral entrainment corrections
    via `updraft_sedimentation`. The condensate mass tendencies are a source
    of `ρaʲ` (via `sgs_ρa_implicit_tendency!` in Newton), so `mse`, `q_tot`, and
    every SGS tracer also receive the dilution `-χ Σ_μ vtt_μ / ρaʲ` by the
    sedimented mass. This path supports a single updraft.

Reads `Y`, the precomputed `ᶜρʲs`, `ᶜρ_diffʲs`, `ᶜρ_ref_excess`, `ᶜTʲs`, `ᶜT⁰`,
and sedimentation velocities, and the core fields `ᶜgradᵥ_ᶠΦ` and `ᶜΦ`, in one
column loop for each updraft. `t` is unused. Called from `implicit_tendency!`.
See the "PROPHET: Overview and Equations" page (`docs/src/prophet.md`) for the
continuous equations. Returns `nothing`.
"""
edmfx_sgs_vertical_advection_tendency!(Yₜ, Y, p, t, turbconv_model) = nothing

function edmfx_sgs_vertical_advection_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model::PrognosticEDMFX,
)
    n = n_prognostic_mass_flux_subdomains(turbconv_model)
    (; edmfx_mse_humidity_upwinding, edmfx_tracer_upwinding) = p.atmos.numerics
    (; ᶜρʲs, ᶜρ_diffʲs, ᶜρ_ref_excess, ᶜTʲs) = p.precomputed
    (; ᶜT⁰) = ᶜenv_thermo_fields(Y, p)
    (; ᶜgradᵥ_ᶠΦ, ᶜΦ, ᶠ∂ξ³∂x³) = p.core
    (; microphysics_model) = p.atmos

    FT = eltype(p.params)
    (one_FT, zero_FT, ε_area) = (one(FT), zero(FT), eps(FT))
    thp = CAP.thermodynamics_params(p.params)
    χ_names = sgs_tracer_names(Y)
    water_names = sedimenting_sgs_tracer_names(Y)
    passive_names = unrolled_filter(name -> !(name in water_names), χ_names)

    # Sedimenting updraft species with their updraft and grid-mean terminal
    # velocities: (species name, updraft velocity name, grid-mean velocity name).
    # The condensate masses are a source of ρaʲ and dilute the updraft scalars;
    # the number concentrations of 2M microphysics are not.
    # TODO - add precipitation and cloud sedimentation in implicit solver/tendency with if/else
    # TODO - lazify ᶜwₗʲs computation. No need to cache it.
    sediments =
        microphysics_model isa
        Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
    mass_sedimentation =
        sediments ?
        unrolled_filter(
            ((name, _, _),) -> MatrixFields.has_field(Y.c.sgsʲs.:(1), name),
            (
                (@name(q_lcl), @name(ᶜwₗʲs.:(1)), @name(ᶜwₗ)),
                (@name(q_icl), @name(ᶜwᵢʲs.:(1)), @name(ᶜwᵢ)),
                (@name(q_rai), @name(ᶜwᵣʲs.:(1)), @name(ᶜwᵣ)),
                (@name(q_sno), @name(ᶜwₛʲs.:(1)), @name(ᶜwₛ)),
            ),
        ) : ()
    number_sedimentation =
        microphysics_model isa NonEquilibriumMicrophysics2M ?
        unrolled_filter(
            ((name, _, _),) -> MatrixFields.has_field(Y.c.sgsʲs.:(1), name),
            (
                (@name(n_lcl), @name(ᶜwₙₗʲs.:(1)), @name(ᶜwₙₗ)),
                (@name(n_rai), @name(ᶜwₙᵣʲs.:(1)), @name(ᶜwₙᵣ)),
            ),
        ) : ()
    mass_names = unrolled_map(first, mass_sedimentation)
    number_names = unrolled_map(first, number_sedimentation)
    # The updraft and grid-mean velocities of each species.
    ᶜw_pairs(sedimentation) = unrolled_map(
        ((_, wʲ_name, w_gs_name),) -> (
            MatrixFields.get_field(p.precomputed, wʲ_name),
            MatrixFields.get_field(p.precomputed, w_gs_name),
        ),
        sedimentation,
    )

    # TODO - make it work for multiple updrafts
    sediments && n > 1 && error("Below code doesn't work for multiple updrafts")
    drafts = unrolled_map(StaticOneTo(n)) do j
        @inline
        (
            Yₜ.c.sgsʲs.:($j), Y.c.sgsʲs.:($j), Y.f.sgsʲs.:($j).u₃, ᶜρ_diffʲs.:($j),
            ᶜρʲs.:($j), ᶜTʲs.:($j),
        )
    end
    # One fused column loop for every updraft: buoyancy, vertical advection of
    # mse, q_tot, and the tracers, and the sedimentation of the microphysics
    # species.
    DataLayouts.foreach_column(
        drafts, ᶜgradᵥ_ᶠΦ, ᶜT⁰, ᶜΦ, ᶠ∂ξ³∂x³, Y.c, ᶜρ_ref_excess,
        ᶜw_pairs(mass_sedimentation), ᶜw_pairs(number_sedimentation),
    ) do drafts, ᶜgradᵥ_ᶠΦ, ᶜT⁰, ᶜΦ, ᶠ∂ξ³∂x³, Yc, ᶜρ_ref_excess, ᶜw_mass, ᶜw_number
        # The horizontal wind's component across sloping levels, upwinded
        # apart from the draft's own vertical velocity
        # (`updraft_vertical_advection`).
        ᶠuₕ³ = compute_ᶠuₕ³(Yc.uₕ, Yc.ρ)
        for (ᶜsgsʲₜ, ᶜsgsʲ, ᶠu₃ʲ, ᶜρ_diffʲ, ᶜρʲ, ᶜTʲ) in drafts
            # The pressure work `(w / ρʲ) ∂p/∂z + w ∂Φ/∂z` with the hydrostatic
            # grid-mean pressure gradient `∂p/∂z = −ρ ∂Φ/∂z`, so the density
            # excess is `(ρʲ − ρ) / ρʲ` over the grid-mean density: `ᶜρ_diffʲs`
            # plus the excess of the buoyancy reference density over the grid
            # mean (`set_updraft_reference_density_excess!`) divided by `ρʲ`,
            # up to the change of `ρʲ` since `ᶜρ_diffʲs` was set.
            @. ᶜsgsʲₜ.mse +=
                adjoint(CT3(ᶜinterp(ᶠu₃ʲ))) * (ᶜρ_diffʲ + ᶜρ_ref_excess / ᶜρʲ) *
                ᶜgradᵥ_ᶠΦ

            va = updraft_vertical_advection(
                ᶠu₃ʲ, ᶠuₕ³, ᶜsgsʲ.mse, edmfx_mse_humidity_upwinding,
            )
            @. ᶜsgsʲₜ.mse += va

            va = updraft_vertical_advection(
                ᶠu₃ʲ, ᶠuₕ³, ᶜsgsʲ.q_tot, edmfx_mse_humidity_upwinding,
            )
            @. ᶜsgsʲₜ.q_tot += va

            MatrixFields.unrolled_foreach(water_names) do χ_name
                @inline
                ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                ᶜχʲₜ = MatrixFields.get_field(ᶜsgsʲₜ, χ_name)
                va_χ = updraft_vertical_advection(
                    ᶠu₃ʲ, ᶠuₕ³, ᶜχʲ, edmfx_mse_humidity_upwinding,
                )
                @. ᶜχʲₜ += va_χ
            end
            MatrixFields.unrolled_foreach(passive_names) do χ_name
                @inline
                ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                ᶜχʲₜ = MatrixFields.get_field(ᶜsgsʲₜ, χ_name)
                va_χ = updraft_vertical_advection(
                    ᶠu₃ʲ, ᶠuₕ³, ᶜχʲ, edmfx_tracer_upwinding,
                )
                @. ᶜχʲₜ += va_χ
            end

            isempty(ᶜw_mass) && continue

            ᶜJ = Fields.local_geometry_field(axes(ᶜρʲ)).J
            ᶠJ = Fields.local_geometry_field(axes(ᶠu₃ʲ)).J
            ᶜa = @. draft_area(max(zero_FT, ᶜsgsʲ.ρa), ᶜρʲ)
            ᶜinv_ρ̂ = @. specific(one_FT, ᶜsgsʲ.ρa, zero_FT, ᶜρʲ, turbconv_model)
            ∂a∂z = @. ᶜprecipdivᵥ(CT3(ᶠ∂ξ³∂x³ * (ᶠinterp(ᶜJ) / ᶠJ * ᶠtop_bias(ᶜa))))
            ᶠρ = @. ᶠinterp(ᶜρʲ * ᶜJ) / ᶠJ

            # Sedimentation of the condensate masses. Each species' flux
            # convergence `vtt` is a source of ρaʲ (in `sgs_ρa_implicit_tendency!`), so an
            # intensive updraft scalar χ receives its own source minus the dilution
            # χ Σ_μ vtt_μ / ρaʲ by the sedimented mass. The mse source is the flux
            # convergence of q_μ (h_μ(Tʲ) + Φ), with laterally entrained environment
            # condensate carrying h_μ(T⁰) + Φ.
            ᶜsed_mass_source = @. zero(ᶜρʲ)
            MatrixFields.unrolled_foreach(
                map(tuple, mass_names, ᶜw_mass),
            ) do (name, (ᶜwʲ, ᶜw_gs))
                @inline
                ᶜqʲ = MatrixFields.get_field(ᶜsgsʲ, name)
                ᶜqʲ_pos = @inline @. lazy(max(zero_FT, ᶜqʲ))
                ᶜqʲₜ = MatrixFields.get_field(ᶜsgsʲₜ, name)
                ᶜρq_gs = MatrixFields.get_field(Yc, get_ρχ_name(name))
                # Environment sedimentation flux density, the clamped residual
                # of the grid-mean flux:
                # ρ⁰w⁰q⁰ = max((w ρq⁺ - ρa⁺ wʲ qʲ⁺) / (1 - a), 0)
                ᶜρ⁰w⁰q⁰ = @. max(
                    (
                        ᶜw_gs * max(zero_FT, ᶜρq_gs) -
                        max(zero_FT, ᶜsgsʲ.ρa) * ᶜwʲ * ᶜqʲ_pos
                    ) / max(1 - ᶜa, ε_area),
                    zero_FT,
                )
                vtt_q =
                    updraft_sedimentation(ᶠ∂ξ³∂x³, ᶠρ, ∂a∂z, ᶜwʲ, ᶜa, ᶜqʲ_pos, ᶜρ⁰w⁰q⁰)
                @. ᶜqʲₜ += ᶜinv_ρ̂ * vtt_q
                @. ᶜsgsʲₜ.q_tot += ᶜinv_ρ̂ * vtt_q
                @. ᶜsed_mass_source += vtt_q
                h_cond_func = enthalpy_function(condensate_phase(name))
                ᶜqhʲ = @. ᶜqʲ_pos * (h_cond_func(thp, ᶜTʲ) + ᶜΦ)
                ᶜρ⁰w⁰qh⁰ = @. ᶜρ⁰w⁰q⁰ * (h_cond_func(thp, ᶜT⁰) + ᶜΦ)
                vtt_h = updraft_sedimentation(ᶠ∂ξ³∂x³, ᶠρ, ∂a∂z, ᶜwʲ, ᶜa, ᶜqhʲ, ᶜρ⁰w⁰qh⁰)
                @. ᶜsgsʲₜ.mse += ᶜinv_ρ̂ * vtt_h
                return nothing
            end
            @. ᶜsgsʲₜ.mse -= ᶜinv_ρ̂ * ᶜsed_mass_source * ᶜsgsʲ.mse
            @. ᶜsgsʲₜ.q_tot -= ᶜinv_ρ̂ * ᶜsed_mass_source * ᶜsgsʲ.q_tot
            MatrixFields.unrolled_foreach(χ_names) do χ_name
                @inline
                ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                ᶜχʲₜ = MatrixFields.get_field(ᶜsgsʲₜ, χ_name)
                @. ᶜχʲₜ -= ᶜinv_ρ̂ * ᶜsed_mass_source * ᶜχʲ
            end

            # Sedimentation of the 2M number concentrations, which do not change
            # the updraft mass.
            MatrixFields.unrolled_foreach(
                map(tuple, number_names, ᶜw_number),
            ) do (name, (ᶜwʲ, ᶜw_gs))
                @inline
                ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, name)
                ᶜχʲ_pos = @inline @. lazy(max(zero_FT, ᶜχʲ))
                ᶜχʲₜ = MatrixFields.get_field(ᶜsgsʲₜ, name)
                ᶜρχ_gs = MatrixFields.get_field(Yc, get_ρχ_name(name))
                ᶜρ⁰w⁰χ⁰ = @. max(
                    (
                        ᶜw_gs * max(zero_FT, ᶜρχ_gs) -
                        max(zero_FT, ᶜsgsʲ.ρa) * ᶜwʲ * ᶜχʲ_pos
                    ) / max(1 - ᶜa, ε_area),
                    zero_FT,
                )
                vtt_n =
                    updraft_sedimentation(ᶠ∂ξ³∂x³, ᶠρ, ∂a∂z, ᶜwʲ, ᶜa, ᶜχʲ_pos, ᶜρ⁰w⁰χ⁰)
                @. ᶜχʲₜ += ᶜinv_ρ̂ * vtt_n
                return nothing
            end
        end
    end
end

"""
    updraft_sedimentation!(vtt, ᶜρ, ᶜw, ᶜa, ᶜχ, ᶠJ, ᶜρ⁰w⁰χ⁰)

Compute the sedimentation tendency of tracer `χ` within an updraft, including
lateral transfer (detrainment and entrainment) across tilted updraft boundaries,
and store it in `vtt`.

Sedimenting particles fall with velocity `w` through an updraft of fractional area
`a(z)`. The base within-updraft tendency is `a · ∂_z(ρ w χ)`, the vertical flux
convergence through the updraft cross-section with no lateral effects. When
`∂a/∂z > 0` (updraft narrows downward), sedimenting mass exits laterally through
the tilted boundary (detrainment); this is already excluded from `a · ∂_z(ρ w χ)`
and is captured by the grid-scale residual. When `∂a/∂z < 0` (updraft widens
downward), environment condensate enters through the tilted boundary (entrainment);
following the upwind (donor-cell) principle, the entrained sedimentation flux has
environment properties, not updraft properties. The combined tendency is

```math
\\text{tend} = a \\, \\partial_z(\\rho^{(1)} w^{(1)} \\chi^{(1)})
            + \\min(\\partial_z a,\\, 0) \\,
              (\\rho^{(1)} w^{(1)} \\chi^{(1)} - \\rho^{(0)} w^{(0)} \\chi^{(0)})
```

where the second term vanishes when `∂a/∂z ≥ 0` or when updraft and environment
carry the same sedimentation flux.

# Arguments

  - `vtt`: Output field, overwritten with the tendency (also used as scratch).
  - `ᶜρ`: Updraft air density [kg/m³].
  - `ᶜw`: Updraft sedimentation velocity, positive downward [m/s].
  - `ᶜa`: Updraft area fraction [-].
  - `ᶜχ`: Updraft tracer specific quantity.
  - `ᶠJ`: Face Jacobian (grid geometry).
  - `ᶜρ⁰w⁰χ⁰`: Environment sedimentation flux density `ρ⁰ w⁰ χ⁰`.

Called from `foreach_updraft_sedimentation`; the column loop of
`edmfx_sgs_vertical_advection_tendency!` uses its column form,
`updraft_sedimentation`. Returns `nothing`.
"""
function updraft_sedimentation!(
    vtt,
    ᶜρ,
    ᶜw,
    ᶜa,
    ᶜχ,
    ᶠJ,
    ᶜρ⁰w⁰χ⁰,
)
    ᶜJ = Fields.local_geometry_field(axes(ᶜρ)).J
    # use output as a scratch field
    ∂a∂z = vtt
    @. ∂a∂z = ᶜprecipdivᵥ(ᶠinterp(ᶜJ) / ᶠJ * ᶠtop_bias(Geometry.WVector(ᶜa)))
    ᶠρ = @. lazy(ᶠinterp(ᶜρ * ᶜJ) / ᶠJ)
    ᶠwχ = @. lazy(ᶠtop_bias(-(ᶜw) * ᶜχ))
    ᶠwaχ = @. lazy(ᶠtop_bias(-(ᶜw) * ᶜa * ᶜχ))
    # ∂a/∂z ≥ 0 (updraft narrows downward): a · ∂_z(ρ w χ).
    # ∂a/∂z < 0 (updraft widens downward): a · ∂_z(ρwχ) + ∂a/∂z · (ρ¹w¹χ¹ − ρ⁰w⁰χ⁰)
    #   = ∂_z(a ρ w χ) − ∂a/∂z · ρ⁰w⁰χ⁰: the environment flux entering through the
    #   tilted boundary is a gain for the updraft (ρ⁰w⁰χ⁰ ≥ 0).
    @. vtt = ifelse(
        ∂a∂z < 0,
        -(ᶜprecipdivᵥ(ᶠρ * Geometry.WVector(ᶠwaχ)) + ∂a∂z * ᶜρ⁰w⁰χ⁰),
        -(ᶜa * ᶜprecipdivᵥ(ᶠρ * Geometry.WVector(ᶠwχ))),
    )
    return
end

"""
    updraft_sedimentation(ᶠ∂ξ³∂x³, ᶠρ, ∂a∂z, ᶜw, ᶜa, ᶜχ, ᶜρ⁰w⁰χ⁰)

Column-loop form of `updraft_sedimentation!`: return the flux-form
sedimentation tendency of the updraft tracer `ᶜχ` as a loop temporary, given
the face updraft density `ᶠρ = ᶠinterp(ρʲ J) / ᶠJ` and the area gradient
`∂a∂z = ᶜprecipdivᵥ(ᶠinterp(J) / ᶠJ ᶠtop_bias(a))`, which do not depend on the
tracer and are computed once per column, and `p.core.ᶠ∂ξ³∂x³`. Called from the
fused column loops of `edmfx_sgs_vertical_advection_tendency!` and
`updraft_sedimentation_rate!`.
"""
@inline function updraft_sedimentation(ᶠ∂ξ³∂x³, ᶠρ, ∂a∂z, ᶜw, ᶜa, ᶜχ, ᶜρ⁰w⁰χ⁰)
    ᶠwχ = @. ᶠtop_bias(-(ᶜw) * ᶜχ)
    ᶠwaχ = @. ᶠtop_bias(-(ᶜw) * ᶜa * ᶜχ)
    return @. ifelse(
        ∂a∂z < 0,
        -(ᶜprecipdivᵥ(CT3(ᶠ∂ξ³∂x³ * (ᶠρ * ᶠwaχ))) + ∂a∂z * ᶜρ⁰w⁰χ⁰),
        -(ᶜa * ᶜprecipdivᵥ(CT3(ᶠ∂ξ³∂x³ * (ᶠρ * ᶠwχ)))),
    )
end

"""
    foreach_updraft_sedimentation(f, Y, p, j)

Call `f(vtt, name, ᶜqʲ, ᶜwʲ, ᶜa, ᶠJ, ᶜρ⁰w⁰χ⁰)` for each sedimenting condensate
mass species present in updraft `j` (`q_lcl`, `q_icl`, `q_rai`, `q_sno`), with
`vtt` the within-updraft sedimentation tendency of the species from
`updraft_sedimentation!` [kg m⁻³ s⁻¹], `name` the species `@name` relative to
`Y.c.sgsʲs.:(j)`, `ᶜqʲ` its updraft specific humidity, `ᶜwʲ` its updraft
terminal velocity, `ᶜa` the updraft area fraction, `ᶠJ` the face Jacobian, and
`ᶜρ⁰w⁰χ⁰` the environment sedimentation flux density.

The environment flux density `ρ⁰w⁰q⁰` of the lateral correction is
reconstructed from the clamped grid-mean and updraft fluxes,
`ρ̂⁰w⁰q⁰ = w max(0, ρq) - max(0, ρaʲ) wʲ max(0, qʲ)` and
`ρ⁰w⁰q⁰ = max(ρ̂⁰w⁰q⁰ / (1 - a), 0)`. `vtt` is `p.scratch.ᶜtemp_scalar_4`,
overwritten for each species. Supports a single updraft. Returns `nothing`. The
field-wise form of the sedimentation in the column loops of
`edmfx_sgs_vertical_advection_tendency!` and `updraft_sedimentation_rate!`.
"""
function foreach_updraft_sedimentation(f, Y, p, j)
    j == 1 || error("Updraft sedimentation supports a single updraft")
    FT = eltype(p.params)
    # A closure stores a captured type as a `DataType`, so `eps(FT)` inside it
    # dispatches at run time and allocates.
    ε_area = eps(FT)
    zero_FT = zero(FT)
    (; ᶜρʲs) = p.precomputed
    ᶠJ = Fields.local_geometry_field(axes(Y.f)).J
    ᶜa = (@. lazy(draft_area(max(zero_FT, Y.c.sgsʲs.:(1).ρa), ᶜρʲs.:(1))))
    # Tuples: (species name, updraft vel, GS vel)
    sgs_microphysics_tracers = (
        (@name(q_lcl), @name(ᶜwₗʲs.:(1)), @name(ᶜwₗ)),
        (@name(q_icl), @name(ᶜwᵢʲs.:(1)), @name(ᶜwᵢ)),
        (@name(q_rai), @name(ᶜwᵣʲs.:(1)), @name(ᶜwᵣ)),
        (@name(q_sno), @name(ᶜwₛʲs.:(1)), @name(ᶜwₛ)),
    )
    MatrixFields.unrolled_foreach(
        sgs_microphysics_tracers,
    ) do (name, wʲ_name, w_gs_name)
        MatrixFields.has_field(Y.c.sgsʲs.:(1), name) || return

        ᶜqʲ = MatrixFields.get_field(Y.c.sgsʲs.:(1), name)
        ᶜqʲ_pos = @. lazy(max(zero_FT, ᶜqʲ))
        ᶜwʲ = MatrixFields.get_field(p.precomputed, wʲ_name)
        ᶜw_gs = MatrixFields.get_field(p.precomputed, w_gs_name)
        ᶜρq_gs = MatrixFields.get_field(Y.c, get_ρχ_name(name))
        ᶜρ⁰w⁰χ⁰ = @. lazy(
            max(
                (
                    ᶜw_gs * max(zero_FT, ᶜρq_gs) -
                    max(zero_FT, Y.c.sgsʲs.:(1).ρa) * ᶜwʲ * ᶜqʲ_pos
                ) / max(1 - ᶜa, ε_area),
                zero_FT,
            ),
        )
        vtt = p.scratch.ᶜtemp_scalar_4
        updraft_sedimentation!(
            vtt,
            ᶜρʲs.:(1),
            ᶜwʲ,
            ᶜa,
            ᶜqʲ_pos,
            ᶠJ,
            ᶜρ⁰w⁰χ⁰,
        )
        f(vtt, name, ᶜqʲ, ᶜwʲ, ᶜa, ᶠJ, ᶜρ⁰w⁰χ⁰)
    end
    return nothing
end

"""
    updraft_sedimentation_rate!(ᶜr, Y, p, j, dtγ)

Overwrite `ᶜr` with the sedimentation mass source rate [s⁻¹] of updraft `j`
over an implicit stage of length `dtγ`, `r = Σ_μ Δq_μ / dtγ`. Here `Δq_μ` is
the change of the updraft condensate mass fraction `q_μ` by sedimentation in
one linearized backward-Euler step from the current state,

    (I - ρ̂⁻¹ M_μ) Δq_μ = dtγ ρ̂⁻¹ vtt_μ,

with `vtt_μ` the within-updraft sedimentation tendency of
`updraft_sedimentation`, `M_μ = dtγ ∂vtt_μ/∂q_μ` (an operator that the column
loop of `update_sgs_advection_jacobian!` also builds), and `ρ̂⁻¹` the
regularized inverse `specific(1, ρa, 0, ρʲ, turbconv_model)`. `M_μ` is upper bidiagonal, so each
column is solved in one top-to-bottom sweep. The Newton solve takes the same
linear step for the sedimentation of the condensate, so `r ρaʲ` is the
sedimented mass that dilutes the updraft scalars there, at any Courant number.
`sgs_ρa_implicit_tendency!` applies it in the `ρa` Newton residual.

The step is linear, so it is solved for the rate `r_μ = Δq_μ / dtγ` directly,
`(I - ρ̂⁻¹ M_μ) r_μ = ρ̂⁻¹ vtt_μ`, which also holds at `dtγ = 0` (explicit
schemes), where `M_μ` vanishes and `r_μ = ρ̂⁻¹ vtt_μ`. Row `i` is solved as
`r_μ[i] = b_μ[i] + c_μ[i] r_μ[i+1]`. The species are taken in pairs: a column
loop writes the offset `b` and the factor `c` of both species of a pair, and
one sweep solves both and adds their `r_μ` to `ᶜr`, in the order of
`sedimenting_sgs_mass_names`. Writes
`ᶜtemp_scalar`, `ᶜtemp_scalar_2`, `ᶜtemp_scalar_3`, and `ᶜtemp_scalar_4` in
`p.scratch`, and the running column max of the terminal velocity of cloud ice,
rain, and snow (the face flux velocity of `M_μ`) of the first and second species
of a pair in `ᶜtemp_scalar_6` and `temp_data`, so `ᶜr` must be a different
field. Supports a single updraft. Returns `nothing`.
"""
function updraft_sedimentation_rate!(ᶜr, Y, p, j, dtγ)
    j == 1 || error("Updraft sedimentation supports a single updraft")
    (; ᶜρʲs) = p.precomputed
    (; ᶜtemp_scalar, ᶜtemp_scalar_2, ᶜtemp_scalar_3, ᶜtemp_scalar_4) = p.scratch
    FT = eltype(p.params)
    consts = (one(FT), zero(FT), eps(FT), FT(dtγ), p.atmos.turbconv_model)
    coefficients = ((ᶜtemp_scalar, ᶜtemp_scalar_2), (ᶜtemp_scalar_3, ᶜtemp_scalar_4))
    ᶜw_maxes = (p.scratch.ᶜtemp_scalar_6, Fields.Field(p.scratch.temp_data, axes(Y.c)))
    # (ᶜqʲ, ᶜwʲ, ᶜwʲ_jac, ᶜw_gs, ᶜρq_gs) of a species, where `ᶜwʲ_jac` is the
    # face flux velocity of `M_μ`, which for cloud ice, rain, and snow is the
    # running column max of `ᶜwʲ`, written to `ᶜwʲ_max`
    function species(name, ᶜwʲ_max)
        ρχ_name = get_ρχ_name(name)
        ᶜwʲ =
            MatrixFields.get_field(p.precomputed, sgs_sedimentation_velocity_name(name))
        column_max =
            name == @name(q_icl) || name == @name(q_rai) || name == @name(q_sno)
        column_max && fill_column_max!(ᶜwʲ_max, ᶜwʲ)
        return (
            MatrixFields.get_field(Y.c.sgsʲs.:(1), name),
            ᶜwʲ,
            column_max ? ᶜwʲ_max : ᶜwʲ,
            MatrixFields.get_field(p.precomputed, sedimentation_velocity_name(ρχ_name)),
            MatrixFields.get_field(Y.c, ρχ_name),
        )
    end
    # The species of a pair, whose column maxes are written right before its
    # column loop, so that every pair stores them in `ᶜw_maxes`
    pair_species(names) =
        unrolled_map(species, names, ntuple(i -> ᶜw_maxes[i], Val(length(names))))
    pairs = species_pairs(sedimenting_sgs_mass_names(Y))
    isempty(pairs) && (fill!(ᶜr, 0); return nothing)
    args = (Y.c.sgsʲs.:(1).ρa, ᶜρʲs.:(1), p.core.ᶠ∂ξ³∂x³, coefficients, consts)
    sedimentation_rate_pair!(ᶜr, nothing, pair_species(first(pairs)), args...)
    MatrixFields.unrolled_foreach(Base.tail(pairs)) do names
        sedimentation_rate_pair!(ᶜr, ᶜr, pair_species(names), args...)
    end
    return nothing
end

species_pairs(::Tuple{}) = ()
species_pairs(species::Tuple{Any}) = (species,)
species_pairs(species::Tuple) =
    ((species[1], species[2]), species_pairs(Base.tail(Base.tail(species)))...)

# One pair of species of `updraft_sedimentation_rate!`, whose rate is added to
# `ᶜr_prev`, or to zero for the first pair (`nothing`).
function sedimentation_rate_pair!(
    ᶜr,
    ᶜr_prev,
    pair,
    ᶜρaʲ,
    ᶜρʲ,
    ᶠ∂ξ³∂x³,
    coefficients,
    consts,
)
    (one_FT, zero_FT, ε_area, dtγ, turbconv_model) = consts
    pair_coefficients = ntuple(i -> coefficients[i], Val(length(pair)))
    DataLayouts.foreach_column(
        ᶜρaʲ, ᶜρʲ, ᶠ∂ξ³∂x³, pair, pair_coefficients,
    ) do ᶜρaʲ, ᶜρʲ, ᶠ∂ξ³∂x³, pair, pair_coefficients
        # The offset `rhs / diagonal` and the factor `-superdiagonal / diagonal` of row i
        # of the backward-Euler sedimentation step of each species, solved for the rate
        # Δq / dtγ, with right-hand side `ρ̂⁻¹ vtt`, diagonal `1 - ρ̂⁻¹ M[i, i]`, and
        # superdiagonal `-ρ̂⁻¹ M[i, i+1]`, written to its coefficients
        ᶜJ = Fields.local_geometry_field(axes(ᶜρʲ)).J
        ᶠJ = Fields.local_geometry_field(axes(ᶠ∂ξ³∂x³)).J
        ᶜρaʲ = register_copy(ᶜρaʲ)
        ᶜρʲ = register_copy(ᶜρʲ)
        ᶜa = @. draft_area(max(zero_FT, ᶜρaʲ), ᶜρʲ)
        ᶜ∂a∂z = @. ᶜprecipdivᵥ(CT3(ᶠ∂ξ³∂x³ * (ᶠinterp(ᶜJ) / ᶠJ * ᶠtop_bias(ᶜa))))
        ᶜinv_ρ̂ = @. specific(one_FT, ᶜρaʲ, zero_FT, ᶜρʲ, turbconv_model)
        ᶠρ = @. ᶠinterp(ᶜρʲ * ᶜJ) / ᶠJ
        MatrixFields.unrolled_foreach(
            pair,
            pair_coefficients,
        ) do (ᶜqʲ, ᶜwʲ, ᶜwʲ_jac, ᶜw_gs, ᶜρq_gs), (ᶜoffset, ᶜfactor)
            @inline
            ᶜqʲ_pos = @. max(zero_FT, ᶜqʲ)
            ᶜwʲ = register_copy(ᶜwʲ)
            # Residual of the clamped grid-mean and updraft fluxes, the
            # environment flux ρ̂⁰w⁰q⁰
            ᶜresidual =
                @. ᶜw_gs * max(zero_FT, ᶜρq_gs) - max(zero_FT, ᶜρaʲ) * ᶜwʲ * ᶜqʲ_pos
            ᶜρ⁰w⁰q⁰ = @. max(ᶜresidual / max(1 - ᶜa, ε_area), zero_FT)
            ᶜvtt =
                updraft_sedimentation(ᶠ∂ξ³∂x³, ᶠρ, ᶜ∂a∂z, ᶜwʲ, ᶜa, ᶜqʲ_pos, ᶜρ⁰w⁰q⁰)
            ᶜlateral_coeff = @. dtγ * ifelse(
                (ᶜ∂a∂z < 0) & (ᶜρaʲ > 0) & (ᶜqʲ_pos > 0) & (ᶜresidual > 0),
                ᶜ∂a∂z * ᶜa * ᶜρʲ * ᶜwʲ / max(1 - ᶜa, ε_area),
                zero_FT,
            )
            # M = dtγ ∂vtt/∂χʲ. Where ρa > 0, χʲ > 0, and the residual is
            # positive, ∂(ρ⁰w⁰χ⁰)/∂χʲ = -ρa wʲ / (1 - a), so the lateral term
            # contributes `ᶜlateral_coeff` to the diagonal; where any clamp is
            # active, its derivative is zero. The flux through each face comes
            # from the cell above, so M is upper bidiagonal. For q_icl, q_rai, and
            # q_sno, the face fluxes use the running column max of wʲ instead of
            # its pointwise value, so that the super-diagonal does not collapse at
            # the leading edge where the species is empty and one Newton step
            # carries the sedimenting mass across multiple cells at CFL > 1. The
            # face flux matrix stays lazy, since it is read at neighboring faces.
            ᶠsed = @inline @. lazy(
                DiagonalMatrixRow(CT3(ᶠ∂ξ³∂x³)) *
                (
                    DiagonalMatrixRow(ᶠρ) * ᶠtop_bias_matrix() *
                    DiagonalMatrixRow(-(ᶜwʲ_jac))
                ),
            )
            ᶜM = @. dtγ * ifelse(ᶜ∂a∂z < 0,
                -(ᶜprecipdivᵥ_matrix()) * ᶠsed * DiagonalMatrixRow(ᶜa),
                -DiagonalMatrixRow(ᶜa) * ᶜprecipdivᵥ_matrix() * ᶠsed,
            ) + DiagonalMatrixRow(ᶜlateral_coeff)
            ᶜdiagonal = @. 1 - ᶜinv_ρ̂ * getindex(ᶜM, 0)
            @. ᶜoffset = ᶜinv_ρ̂ * ᶜvtt / ᶜdiagonal
            @. ᶜfactor = ᶜinv_ρ̂ * getindex(ᶜM, 1) / ᶜdiagonal
        end
    end
    # One top-to-bottom sweep for the species of the pair, starting with a zero rate
    # above the top cell, that writes `ᶜr_prev + Σ_μ r_μ` to `ᶜr`
    rows = unrolled_map(c -> (@. lazy(tuple(c...))), pair_coefficients)
    input = @. lazy(tuple(tuple(rows...), $(something(ᶜr_prev, zero_FT))))
    Operators.column_accumulate!(
        ᶜr,
        input;
        init = (unrolled_map(Returns(zero_FT), pair_coefficients), zero_FT),
        reverse = true,
        transform = last,
    ) do (r_above, _), (rows, r_prev)
        rμ = unrolled_map(r_above, rows) do rμ_above, (offset, factor)
            offset + factor * rμ_above
        end
        return (rμ, unrolled_reduce(+, rμ, r_prev))
    end
    return nothing
end

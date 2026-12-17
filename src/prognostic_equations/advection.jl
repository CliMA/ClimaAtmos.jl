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
            ᶜΦ_r = @. lazy(phi_r(thermo_params, ᶜp))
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

  - `flow`: The prescribed flow model (`PrescribedFlow`).
  - `thermo_params`: Thermodynamic parameters, needed to compute surface air density.
  - `t`: Current simulation time.
  - `ᶠu³`: Face contravariant vertical velocity field (used only for its space and
    element type).

# Returns

A lazy broadcast with the surface vertical-transport tendency of `ρq_tot`.
"""
@inline function ᶜρq_tot_vertical_transport_bc(flow::PrescribedFlow, thermo_params, t, ᶠu³)
    ρu₃qₜ_sfc_bc = get_ρu₃qₜ_surface(flow, thermo_params, t)
    ᶜadvdivᵥ = Operators.DivergenceF2C(; bottom = Operators.SetValue(ρu₃qₜ_sfc_bc))
    return @. lazy(-(ᶜadvdivᵥ(zero(ᶠu³))))
end

"""
    explicit_vertical_advection_tendency!(Yₜ, Y, p, t)

Add the explicitly treated vertical advection tendencies: vector-invariant momentum
advection (with Coriolis and vorticity terms) and the prescribed-flow moisture
boundary condition.

Increments:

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
    ᶜJ = Fields.local_geometry_field(Y.c).J
    (; ᶠf¹²) = p.core
    (; ᶜu, ᶠu³, ᶜK) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)

    ᶠω¹²ₕ = p.scratch.ᶠtemp_CT12

    # With `dg_fddg_vertical = full_flux` the vertical transport of uₕ is the
    # staggered flux form of dg_fddg_vertical_flux! and the horizontal
    # advection of u₃ and of every u₃ʲ is the dual-grid flux form of
    # dg_fddg_w_flux!, so the horizontal curls of u₃ and u₃ʲ stay zero, the ω¹²
    # and ∇ᵥK terms of u₃ and every u₃ʲ are dropped below, and only the
    # Coriolis terms stay.
    fddg_vflux =
        is_dg_horizontal(axes(Y.c)) &&
        p.atmos.numerics.dg_equation_form === Val(:fddg) &&
        p.atmos.numerics.dg_fddg_vertical === Val(:full_flux)

    # The horizontal curls of the grid-mean and draft u₃. The column loop below adds the
    # vertical curl of uₕ, which every vorticity shares. Without the CT12(), the right-hand
    # sides would be CT1 or CT2 vectors in 2D space.
    if is_dg_horizontal(axes(Y.f))
        # On DG spaces the curls carry face liftings, which a slab loop cannot
        # compute.
        fill!(parent(ᶠω¹²ₕ), 0)
        n > 0 && fill!(parent(p.scratch.ᶠtemp_CT12ʲs), 0)
        if !fddg_vflux
            dg_ω¹²_horizontal!(ᶠω¹²ₕ, Y.f.u₃)
            for j in 1:n
                dg_ω¹²_horizontal!(
                    p.scratch.ᶠtemp_CT12ʲs.:($j),
                    Y.f.sgsʲs.:($j).u₃,
                )
            end
        end
    else
        DataLayouts.foreach_slab(
            ᶠω¹²ₕ, n > 0 ? p.scratch.ᶠtemp_CT12ʲs : (), Y.f,
        ) do ᶠω¹²ₕ, ᶠω¹²ₕʲs, Yf
            @. ᶠω¹²ₕ = CT12(wcurlₕ(Yf.u₃))
            for j in 1:n_prognostic_mass_flux_subdomains(turbconv_model)
                ᶠω¹²ₕʲ = getproperty(ᶠω¹²ₕʲs, j)
                ᶠu₃ʲ = getproperty(Yf.sgsʲs, j).u₃
                @. ᶠω¹²ₕʲ = CT12(wcurlₕ(ᶠu₃ʲ))
            end
        end
    end

    if !(p.atmos.microphysics_model isa DryModel) && !isnothing(prescribed_flow)
        vtt_bc =
            ᶜρq_tot_vertical_transport_bc(prescribed_flow, thermo_params, t, ᶠu³)
        @. Yₜ.c.ρq_tot += vtt_bc
    end

    drafts = n > 0 ? (p.scratch.ᶠtemp_CT12ʲs, Y.f.sgsʲs) : ()

    DataLayouts.foreach_column(
        Yₜ.c, Yₜ.f, Y.c, ᶜJ, ᶠu³, ᶜu, ᶜK, ᶠω¹²ₕ, drafts,
        something(ᶠf¹², ()),
    ) do Yₜc, Yₜf, Yc, ᶜJ, ᶠu³, ᶜu, ᶜK, ᶠω¹²ₕ, drafts, ᶠf¹²
        (ᶜJ, ᶠu³, ᶜu, ᶜK, ᶠω¹²ₕ, ᶠf¹²) =
            register_copy((ᶜJ, ᶠu³, ᶜu, ᶜK, ᶠω¹²ₕ, ᶠf¹²))
        ᶜρ = Yc.ρ

        ᶠcurlᵥuₕ = @. ᶠcurlᵥ(Yc.uₕ)
        ᶠω¹² = @. ᶠcurlᵥuₕ + ᶠω¹²ₕ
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
        isempty(drafts) && return
        (ᶠω¹²ₕʲs, ᶠsgsʲs) = register_copy(drafts)
        for j in 1:n_prognostic_mass_flux_subdomains(turbconv_model)
            ᶠω¹²ₕʲ = getproperty(ᶠω¹²ₕʲs, j)
            ᶠu₃ʲ = getproperty(ᶠsgsʲs, j).u₃
            ᶠu₃ʲₜ = getproperty(Yₜf.sgsʲs, j).u₃
            # The draft velocity and kinetic energy, and the vertical part of
            # the kinetic energy at faces.
            ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, ᶠu₃ʲ)
            if fddg_vflux
                # As for the grid-mean u₃ above, drop the vertical-shear pair
                # ᶠcurlᵥuₕ × uʲ + ∇ᵥ(Kʲ − Kᵥʲ) and keep only the Coriolis term.
                # The pair cancels exactly on flat grids but not over
                # terrain, where keeping it for u₃ʲ alone would force wʲ − w.
                ᶠf¹² !== () && (@. ᶠu₃ʲₜ -= ᶠf¹² × ᶠinterp(CT12(ᶜuʲ)))
            else
                ᶜKʲ = compute_kinetic(Yc.uₕ, ᶠu₃ʲ)
                ᶠKᵥʲ = @. lazy((adjoint(CT3(ᶠu₃ʲ)) * ᶠu₃ʲ) / 2)
                ᶠω¹²ʲ = @. lazy(ᶠcurlᵥuₕ + ᶠω¹²ₕʲ)
                ᶠω¹²ʲ_tot = ᶠf¹² === () ? ᶠω¹²ʲ : (@. lazy(ᶠf¹² + ᶠω¹²ʲ))
                @. ᶠu₃ʲₜ -=
                    ᶠω¹²ʲ_tot × ᶠinterp(CT12(ᶜuʲ)) +
                    ᶠgradᵥ(ᶜKʲ - ᶜinterp(ᶠKᵥʲ))
            end
        end
    end
end

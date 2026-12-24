#=
Flux-form DG horizontal dynamics and the DG interface terms of the horizontal
diffusion, stress, and vorticity.

Face states use the local orthonormal frame (`UVVector`), which, unlike
covariant components, is single-valued at shared nodes and cubed-sphere panel
edges.
=#

import ClimaCore: Grids, Quadratures

"""
    horizontal_scalar_laplacian!(out, χ; weight)

Write the horizontal Laplacian `∇ₕ⋅(weight ∇ₕχ)` into `out`. On DG spaces, the
SIPG Laplacian with penalty `τ = weight Nq² / h_elem`, `h_elem` the smaller
element width; `Operators.scalar_laplacian!` otherwise.
"""
function horizontal_scalar_laplacian!(out, χ; weight)
    is_dg_horizontal(axes(χ)) ||
        return Operators.scalar_laplacian!(out, χ; weight)
    space = axes(χ)
    FT = Spaces.undertype(space)
    q = Operators._dg_scalar_argument(space, χ)
    q === out && (q = Operators._aliased_argument_copy(out))
    T = eltype(q)
    G_uv = Operators._laplacian_scratch_field(
        space,
        Geometry.UVVector{T},
        :scalar_laplacian_gradient,
    )
    R_uv = Operators._laplacian_scratch_field(
        space,
        Geometry.UVVector{T},
        :scalar_laplacian_lifting,
    )
    τ = Operators._laplacian_scratch_field(space, FT, :scalar_laplacian_penalty)
    hspace = Spaces.horizontal_space(space)
    Nq = Quadratures.degrees_of_freedom(Spaces.quadrature_style(hspace))
    C = FT(Nq^2)
    lg = Fields.local_geometry_field(space)
    @. τ = weight * C / element_width(lg)
    return Operators.sipg_laplacian_tendency!(
        out,
        G_uv,
        R_uv,
        q,
        weight,
        one(FT),
        τ,
    )
end

"""
    element_width(lg)

Return the smaller horizontal width [m] of the element containing the node
with local geometry `lg`.
"""
@inline function element_width(lg)
    ∂x∂ξ = lg.∂x∂ξ
    h₁ = hypot(∂x∂ξ[1, 1], ∂x∂ξ[2, 1])
    h₂ = hypot(∂x∂ξ[1, 2], ∂x∂ξ[2, 2])
    return 2 * min(h₁, h₂)
end

"""
    is_dg_horizontal(space)

Whether the horizontal part of `space` is a DG spectral-element space.
"""
is_dg_horizontal(space::Spaces.AbstractSpace) =
    Spaces.discretization(space) isa Grids.DG

# Shear speed |{{u_n}}| of the jump penalties, floored at ε c so jumps at
# stagnant faces still decay; both sides of a face see the same speed.
@inline dg_shear_speed(un⁻, un⁺, c⁻, c⁺, ε) =
    max(abs(un⁻ + un⁺) / 2, ε * max(c⁻, c⁺))

"""
    shear_jump_penalty_lift(normal, (w⁻, ρ⁻, uv⁻, c⁻, ε), (w⁺, ρ⁺, uv⁺, c⁺, _))

ρ-weighted face jump penalty on the vertical velocity `w` at the shear speed
`max(|{{u_n}}|, ε c)`.
"""
function shear_jump_penalty_lift(
    normal,
    (w⁻, ρ⁻, uv⁻, c⁻, ε),
    (w⁺, ρ⁺, uv⁺, c⁺, _),
)
    λt = dg_shear_speed(uv⁻' * normal, uv⁺' * normal, c⁻, c⁺, oftype(ρ⁻, ε))
    return λt / 2 * ((ρ⁻ + ρ⁺) / 2 / ρ⁻) * (w⁺ - w⁻)
end

face_max_lift(normal, (s⁻,), (s⁺,)) = max(s⁻, s⁺)
face_unit_lift(normal, (s⁻,), _) = one(s⁻)

"""
    dg_face_neighbor_max(ᶜs)

Return `ᶜs` with each face node raised to the larger of its value and the
value across the face (averaged over faces at element corners).
"""
function dg_face_neighbor_max(ᶜs)
    FT = Spaces.undertype(axes(ᶜs))
    ᶜs_max = Operators.lifting_correction(face_max_lift, FT, ᶜs)
    ᶜface_weight = Operators.lifting_correction(face_unit_lift, FT, ᶜs)
    return @. ifelse(ᶜface_weight > 0, ᶜs_max / ᶜface_weight, ᶜs)
end

# Moist-air sound speed [m/s] at the diagnosed temperature and composition.
function dg_sound_speed(Y, p)
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    return @. TD.soundspeed_air(thermo_params, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice)
end

# Horizontal projection `uv` of the full `ᶜu` (u₃ contributes over terrain),
# Rusanov speed λ = |uv| + c, and tracer penalty rate (λ, or max(|uv|, ε c)
# with `dg_tracer_penalty = advective`).
function dg_face_velocity_and_λ(Y, p)
    ᶜuv = Geometry.project.(Ref(Geometry.UVAxis()), p.precomputed.ᶜu)
    ᶜc = dg_sound_speed(Y, p)
    ᶜλ = @. sqrt(LinearAlgebra.norm_sqr(ᶜuv)) + ᶜc
    (; dg_tracer_penalty, dg_shear_floor) = p.atmos.numerics
    ᶜλ_tracer = if dg_tracer_penalty === Val(:advective)
        ε = Spaces.undertype(axes(Y.c))(dg_shear_floor)
        @. max(sqrt(LinearAlgebra.norm_sqr(ᶜuv)), ε * ᶜc)
    else
        ᶜλ
    end
    return (ᶜuv, ᶜλ, ᶜλ_tracer)
end

"""
    dg_w_jump_penalty(ᶠw, ᶠρ, ᶠuv, ᶠc, ε)

Return the ρ-weighted face jump penalty on the vertical velocity `ᶠw` at the
shear speed `max(|{{u_n}}|, ε c)`, zero on the bottom and top faces.
"""
function dg_w_jump_penalty(ᶠw, ᶠρ, ᶠuv, ᶠc, ε)
    FT = eltype(ᶠw)
    pen_w = Operators.lifting_correction(
        shear_jump_penalty_lift,
        FT,
        ᶠw,
        ᶠρ,
        ᶠuv,
        ᶠc,
        ε,
    )
    return dg_zero_boundary_faces!(pen_w)
end

"""
    central_velocity_gradient_lift(normal, (u⁻, lg⁻), (u⁺, lg⁺))

Central face lifting `n̂ ⊗ (u⁺ − u⁻)/2` of the DG gradient of the velocity `u`,
in `UVW` components.
"""
function central_velocity_gradient_lift(normal, (u⁻, lg⁻), (u⁺, lg⁺))
    n₁ = normal.components.data.:1
    n̂ = Geometry.UVWVector(n₁, normal.components.data.:2, zero(n₁))
    return Geometry.outer(n̂, (UVW(u⁺, lg⁺) - UVW(u⁻, lg⁻)) / 2)
end

# The velocity `u` in global Cartesian components, held in a `UVWVector`.
cartesian_uvw(global_geometry, u, lg) =
    Geometry.local_to_cartesian(global_geometry, lg.coordinates) * UVW(u, lg)

# The gradient `∇u_c` of the Cartesian components, with its component axis
# rotated back to the local frame: `∇u = ∇u_c G`, `G` the local-to-Cartesian
# rotation.
local_frame_gradient(global_geometry, ∇u_c, lg) =
    ∇u_c * Geometry.local_to_cartesian(global_geometry, lg.coordinates)

# On the sphere the local frame turns with position. Add the connection terms,
# O(|u|/R), that the fixed-frame gradient misses, so that solid-body rotation
# has no strain.
add_dg_frame_turning_strain!(S, u, ::Geometry.CartesianGlobalGeometry) = S
function add_dg_frame_turning_strain!(S, u, global_geometry)
    lg = Fields.local_geometry_field(axes(S))
    axis_uvw = (Geometry.UVWAxis(),)
    @. S += symmetric_part(
        local_frame_gradient(
            global_geometry,
            Geometry.project(
                axis_uvw,
                gradₕ(cartesian_uvw(global_geometry, u, lg)),
            ),
            lg,
        ) - Geometry.project(axis_uvw, gradₕ(UVW(u))),
    )
    return S
end

"""
    complete_dg_strain_rate!(S, u)

Add the face-jump liftings of `u` (and, on the sphere, the frame turning) to
the strain rate `S`, and return `S`. No-op on CG spaces.
"""
function complete_dg_strain_rate!(S, u)
    space = axes(S)
    is_dg_horizontal(space) || return S
    lg = Fields.local_geometry_field(space)
    add_dg_frame_turning_strain!(S, u, Spaces.global_geometry(space))
    # the face kernels add the lifting to a WJ-weighted residual
    @. S *= lg.WJ
    Operators.add_lifting_flux_interior!(
        central_velocity_gradient_lift,
        S,
        u,
        lg,
    )
    @. S = symmetric_part(S / lg.WJ)
    return S
end

"""
    dg_horizontal_stress_divergence!(Yₜ, Y, p, ᶜτ, ᶠτ, ᶠρ)

Subtract the horizontal divergence `∇ₕ⋅(ρτ)/ρ` of the center stress `ᶜτ` and
face stress `ᶠτ` from `uₕ` and `u₃` on a DG space; `ᶜτ` and `ᶠτ` are
overwritten with `ρτ`.
"""
function dg_horizontal_stress_divergence!(Yₜ, Y, p, ᶜτ, ᶠτ, ᶠρ)
    (; ᶜdg_tensor, ᶠdg_tensor, ᶜtemp_UVW, ᶠtemp_UVW) = p.scratch
    ᶜρ = Y.c.ρ
    numflux = Operators.CentralNumericalFlux(identity)
    @. ᶜτ = ᶜρ * ᶜτ
    ᶜdivρτ = Operators.cartesian_tensor_divergence!(
        ᶜtemp_UVW,
        ᶜdg_tensor,
        ᶜτ,
        Operators.tendency_completion(ᶜtemp_UVW; numflux),
    )
    @. Yₜ.c.uₕ -= C12(ᶜdivρτ / ᶜρ)
    @. ᶠτ = ᶠρ * ᶠτ
    ᶠdivρτ = Operators.cartesian_tensor_divergence!(
        ᶠtemp_UVW,
        ᶠdg_tensor,
        ᶠτ,
        Operators.tendency_completion(ᶠtemp_UVW; numflux),
    )
    # the surface and top-face w are set by the boundary conditions
    dg_zero_boundary_faces!(ᶠdivρτ)
    @. Yₜ.f.u₃ -= C3(ᶠdivρτ / ᶠρ)
    return nothing
end

"""
    dg_ω³!(ᶜω³, Y)

Set `ᶜω³` to the DG horizontal curl of `uₕ`.
"""
function dg_ω³!(ᶜω³, Y)
    FT = Spaces.undertype(axes(Y.c))
    @. ᶜω³ = curlₕ(Y.c.uₕ)
    ᶜuv = @. Geometry.UVVector(Y.c.uₕ)
    ω³_lift = Operators.lifting_correction(
        Operators.central_curl3_lift,
        FT,
        ᶜuv.components.data.:1,
        ᶜuv.components.data.:2,
    )
    @. ᶜω³ += CT3(Geometry.WVector(ω³_lift))
    return nothing
end

# ---------------------------------------------------------------------------
# Flux-form DG (FDDG) dynamics of (ρ, ρe, ρu⃗), with momentum in global
# Cartesian components, converted to the velocity tendency
# duₕ = (d(ρu) − uₕ dρ)/ρ in the (E, N) frame.
# ---------------------------------------------------------------------------

"""
    dg_fddg_flux_setup(Y, p)

Return the state tuple and the volume and interface flux functions of the
flux-form DG dynamics.
"""
function dg_fddg_flux_setup(Y, p)
    FT = Spaces.undertype(axes(Y.c))
    (; ᶜΦ) = p.core
    (; ᶜp, ᶜK) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    coords = Fields.coordinate_field(axes(Y.c))
    global_geometry = Spaces.global_geometry(axes(Y.c))

    # (E, N) components of the Cartesian unit vectors
    unit = one(FT)
    (E1, E2, E3) = ntuple(3) do i
        @. horizontal_velocity_of_cartesian(unit, global_geometry, coords, i)
    end
    (eE1, eE2, eE3) = map(E -> E.components.data.:1, (E1, E2, E3))
    (eN1, eN2, eN3) = map(E -> E.components.data.:2, (E1, E2, E3))

    (ᶜuv, ᶜλ, ᶜλ_tracer) = dg_face_velocity_and_λ(Y, p)
    uE = ᶜuv.components.data.:1
    uN = ᶜuv.components.data.:2
    u1 = @. uE * eE1 + uN * eN1
    u2 = @. uE * eE2 + uN * eN2
    u3 = @. uE * eE3 + uN * eN3
    e = @. Y.c.ρe_tot / Y.c.ρ
    # Roe inputs: e_int, the water species, and the rates at which the tracer
    # penalties move them (q_tot when moist, condensates when prognostic)
    (; ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    (; microphysics_model) = p.atmos
    ᶜe_int = @. e - ᶜK - ᶜΦ
    ᶜλq = microphysics_model isa DryModel ? (@. zero(ᶜλ)) : ᶜλ_tracer
    ᶜλqc =
        microphysics_model isa NonEquilibriumMicrophysics1M ? ᶜλ_tracer :
        (@. zero(ᶜλ))

    # two-point gravity potential ψ = Φ − Φ_r(p), zero at the reference state
    (; dg_interface_flux) = p.atmos.numerics
    cp_d = thermo_params.cp_d
    ᶜθ_v_diff = @. theta_v(
        thermo_params,
        p.precomputed.ᶜT,
        ᶜp,
        ᶜq_tot_nonneg,
        ᶜq_liq,
        ᶜq_ice,
    ) - theta_vr(thermo_params, ᶜp)
    ᶜΠ = @. TD.exner_given_pressure(thermo_params, ᶜp)
    ᶜψ_two_point = @. ᶜΦ - phi_r(thermo_params, ᶜp)
    ᶜc = dg_sound_speed(Y, p)
    y = map(
        (
            ρ, ρe, e, p_, uv, u1_, u2_, u3_, E1_, E2_, E3_, λ, c, φ,
            e_int, q_tot, q_liq, q_ice, λq, λqc, ψ, θ, Π,
        ) -> (;
            ρ, ρe, e, p = p_, uv,
            u1 = u1_, u2 = u2_, u3 = u3_,
            E1 = E1_, E2 = E2_, E3 = E3_, λ, c, φ,
            e_int, q_tot, q_liq, q_ice, λq, λqc, ψ, θ, Π,
        ),
        Y.c.ρ, Y.c.ρe_tot, e, ᶜp, ᶜuv, u1, u2, u3, E1, E2, E3, ᶜλ, ᶜc,
        ᶜΦ, ᶜe_int, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜλq, ᶜλqc, ᶜψ_two_point,
        ᶜθ_v_diff, ᶜΠ,
    )
    # The two-point force is not an antisymmetric face flux, so its face part
    # is a lifting; the interface central flux carries only its work.
    iface_central = KPEPAdvectiveFlux(cp_d)
    volume_flux = KennedyGruberKPEPFlux(cp_d)
    dissipation =
        dg_interface_flux === Val(:rusanov) ? rusanov_dissipation_cartesian :
        dg_interface_flux === Val(:lmars) ?
        LMARSDissipation(FT(p.atmos.numerics.dg_lmars_floor)) :
        RoeDissipation(thermo_params)
    interface = CentralMinusDissipation(iface_central, dissipation)
    # LMARS upwinds carried quantities itself; no separate tracer penalty
    ᶜλ_tracer =
        dg_interface_flux === Val(:lmars) ? (@. zero(ᶜλ_tracer)) : ᶜλ_tracer
    return (;
        eE1,
        eE2,
        eE3,
        eN1,
        eN2,
        eN3,
        ᶜuv,
        ᶜλ_tracer,
        uE,
        uN,
        u1,
        u2,
        u3,
        y,
        cp_d,
        ᶜθ_v_diff,
        ᶜΠ,
        ᶜψ_two_point,
        volume_flux,
        interface,
    )
end

"""
    dg_carried_residuals(volume_flux, interface, y, ᶜχs, ᶜλχ)

Return the mass-weighted residuals of the scalars in the `NamedTuple` field
`ᶜχs`, carried by the flux-form DG mass flux with a jump penalty at the rate
`ᶜλχ`, as a field with the keys of `ᶜχs`.
"""
function dg_carried_residuals(volume_flux, interface, y, ᶜχs, ᶜλχ)
    yχ = map((yy, χs, λχ) -> merge(yy, (; χs, λχ)), y, ᶜχs, ᶜλχ)
    fn2pt(nvec_a, nvec_b, y_a, y_b) =
        let F = volume_flux(nvec_a, nvec_b, y_a, y_b).ρ
            map((χ_a, χ_b) -> F * (χ_a + χ_b) / 2, y_a.χs, y_b.χs)
        end
    numflux(normal, (y⁻,), (y⁺,)) =
        let F = interface(normal, (y⁻,), (y⁺,)).ρ
            r =
                carried_upwind_rate(interface, F, y⁻, y⁺) +
                max(y⁻.λχ, y⁺.λχ) * (y⁻.ρ + y⁺.ρ) / 2
            map((χ⁻, χ⁺) -> F * (χ⁻ + χ⁺) / 2 - r / 2 * (χ⁺ - χ⁻), y⁻.χs, y⁺.χs)
        end
    dydt = similar(ᶜχs)
    fill!(parent(dydt), 0)
    Operators.add_flux_differencing_divergence!(fn2pt, dydt, yχ)
    Operators.add_numerical_flux_interior!(numflux, dydt, yχ)
    return dydt
end

# Center field of `NamedTuple{keys}`s holding the values of the center fields
# or lazy broadcasts `χ_fields`.
dg_named_field(::Val{keys}, χ_fields) where {keys} =
    Base.materialize(@. lazy(NamedTuple{keys}(tuple(χ_fields...))))

# Advective transport `-uₕ⋅∇ₕχ` of the updraft quantity `ᶜχ` into `ᶜχₜ`:
# `(R(χ) − χ R(1)) / ρ`, from the grid-mean carried residuals `ᶜR = R(χ)` and
# `ᶜR₁ = R(1)`. Weighting by the grid-mean ρ, not the updraft ρa, keeps it
# bounded where ρa → 0.
function add_dg_fddg_advective_tendency!(ᶜχₜ, ᶜχ, ᶜR, ᶜR₁, Y)
    ᶜWJ = Fields.local_geometry_field(Y.c).WJ
    @. ᶜχₜ += (ᶜR - ᶜχ * ᶜR₁) / (Y.c.ρ * ᶜWJ)
    return nothing
end

"""
    dg_fddg_tracer_transport!(Yₜ_lim, Y, p, setup = dg_fddg_flux_setup(Y, p))

Add the horizontal transport of the grid-mean tracers, and the horizontal
advection of the updraft `q_tot` and SGS tracers, by the flux-form DG density
flux to `Yₜ_lim`.
"""
function dg_fddg_tracer_transport!(Yₜ_lim, Y, p, setup = dg_fddg_flux_setup(Y, p))
    n = n_prognostic_mass_flux_subdomains(p.atmos.turbconv_model)
    isempty(gs_tracer_names(Y)) && n == 0 && return nothing
    ᶜWJ = Fields.local_geometry_field(Y.c).WJ
    (; y, volume_flux, interface, ᶜλ_tracer) = setup
    sgs_names = (@name(q_tot), sgs_tracer_names(Y)...)
    sgs_key(name, j) = Symbol(MatrixFields.extract_first(name), :_updraft_, j)
    keys = (
        :unit,
        unrolled_map(MatrixFields.extract_first, specific_gs_tracer_names(Y))...,
    )
    χ_fields = (
        (@. lazy(one(Y.c.ρ))),
        unrolled_map(gs_tracer_names(Y)) do ρχ_name
            ᶜρχ = MatrixFields.get_field(Y.c, ρχ_name)
            @. lazy(specific(ᶜρχ, Y.c.ρ))
        end...,
    )
    for j in 1:n, name in sgs_names
        keys = (keys..., sgs_key(name, j))
        χ_fields = (χ_fields..., MatrixFields.get_field(Y.c.sgsʲs.:($j), name))
    end
    ᶜχs = dg_named_field(Val(keys), χ_fields)
    R = dg_carried_residuals(volume_flux, interface, y, ᶜχs, ᶜλ_tracer)
    foreach_gs_tracer(Yₜ_lim, R) do ᶜρχₜ, ᶜr, _
        @. ᶜρχₜ += ᶜr / ᶜWJ
    end
    for j in 1:n, name in sgs_names
        add_dg_fddg_advective_tendency!(
            MatrixFields.get_field(Yₜ_lim.c.sgsʲs.:($j), name),
            MatrixFields.get_field(Y.c.sgsʲs.:($j), name),
            getproperty(R, sgs_key(name, j)),
            R.unit,
            Y,
        )
    end
    return nothing
end

"""
    dg_fddg_tke_and_sgs_transport!(Yₜ, Y, p, setup = dg_fddg_flux_setup(Y, p))

Add the horizontal transport of `ρtke` and of the updraft `ρa` and `mse` by
the flux-form DG density flux to `Yₜ`.
"""
function dg_fddg_tke_and_sgs_transport!(
    Yₜ,
    Y,
    p,
    setup = dg_fddg_flux_setup(Y, p),
)
    (; turbconv_model) = p.atmos
    tke = use_prognostic_tke(turbconv_model)
    n = n_prognostic_mass_flux_subdomains(turbconv_model)
    tke || n > 0 || return nothing
    ᶜWJ = Fields.local_geometry_field(Y.c).WJ
    (; y, volume_flux, interface, ᶜλ_tracer) = setup
    keys = (:unit,)
    χ_fields = ((@. lazy(one(Y.c.ρ))),)
    if tke
        keys = (keys..., :tke)
        χ_fields = (χ_fields..., (@. lazy(Y.c.ρtke / Y.c.ρ)))
    end
    for j in 1:n
        keys = (keys..., Symbol(:mass_fraction_, j), Symbol(:mse_, j))
        ᶜρaʲ = Y.c.sgsʲs.:($j).ρa
        χ_fields = (χ_fields..., (@. lazy(ᶜρaʲ / Y.c.ρ)), Y.c.sgsʲs.:($j).mse)
    end
    ᶜχs = dg_named_field(Val(keys), χ_fields)
    R = dg_carried_residuals(volume_flux, interface, y, ᶜχs, ᶜλ_tracer)
    tke && (@. Yₜ.c.ρtke += R.tke / ᶜWJ)
    for j in 1:n
        ᶜR_ρaʲ = getproperty(R, Symbol(:mass_fraction_, j))
        @. Yₜ.c.sgsʲs.:($$j).ρa += ᶜR_ρaʲ / ᶜWJ
        add_dg_fddg_advective_tendency!(
            Yₜ.c.sgsʲs.:($j).mse,
            Y.c.sgsʲs.:($j).mse,
            getproperty(R, Symbol(:mse_, j)),
            R.unit,
            Y,
        )
    end
    return nothing
end

"""
    dg_fddg_horizontal_dynamics!(Yₜ, Y, p, t, setup = dg_fddg_flux_setup(Y, p))

Add the flux-form DG horizontal dynamics tendencies of (ρ, ρe_tot, uₕ, u₃),
and the flux-form vertical transport of uₕ, to `Yₜ`.
"""
NVTX.@annotate function dg_fddg_horizontal_dynamics!(
    Yₜ,
    Y,
    p,
    t,
    setup = dg_fddg_flux_setup(Y, p),
)
    FT = Spaces.undertype(axes(Y.c))
    ᶜWJ = Fields.local_geometry_field(Y.c).WJ
    (;
        eE1,
        eE2,
        eE3,
        eN1,
        eN2,
        eN3,
        ᶜuv,
        uE,
        uN,
        u1,
        u2,
        u3,
        y,
        cp_d,
        ᶜθ_v_diff,
        ᶜΠ,
        ᶜψ_two_point,
        volume_flux,
        interface,
    ) = setup
    dydt = Fields.Field(
        NamedTuple{(:ρ, :ρe, :ρu1, :ρu2, :ρu3), NTuple{5, FT}},
        axes(Y.c),
    )
    fill!(parent(dydt), 0)
    Operators.add_flux_differencing_divergence!(volume_flux, dydt, y)
    Operators.add_numerical_flux_interior!(interface, dydt, y)
    L_gravity = Operators.lifting_correction(
        KPEPFaceLift(cp_d),
        Geometry.UVVector{FT},
        ᶜψ_two_point,
        ᶜθ_v_diff,
        ᶜΠ,
        Y.c.ρ,
    )
    @. Yₜ.c.uₕ -= C12(
        Geometry.transform(Geometry.Covariant12Axis(), L_gravity / Y.c.ρ),
    )

    @. Yₜ.c.ρ += dydt.ρ / ᶜWJ
    @. Yₜ.c.ρe_tot += dydt.ρe / ᶜWJ
    # (E, N) projection of the Cartesian momentum tendency, in velocity form
    dρuE = @. (dydt.ρu1 * eE1 + dydt.ρu2 * eE2 + dydt.ρu3 * eE3) / ᶜWJ
    dρuN = @. (dydt.ρu1 * eN1 + dydt.ρu2 * eN2 + dydt.ρu3 * eN3) / ᶜWJ
    duE = @. (dρuE - uE * dydt.ρ / ᶜWJ) / Y.c.ρ
    duN = @. (dρuN - uN * dydt.ρ / ᶜWJ) / Y.c.ρ
    @. Yₜ.c.uₕ += C12(
        Geometry.transform(
            Geometry.Covariant12Axis(),
            Geometry.UVVector(duE, duN),
        ),
    )
    dg_fddg_w_flux!(Yₜ, Y, p, y, volume_flux, interface, dydt.ρ, ᶜuv)
    dg_fddg_vertical_flux!(
        Yₜ,
        Y,
        p,
        (u1, u2, u3),
        (eE1, eE2, eE3),
        (eN1, eN2, eN3),
    )
    dg_kpep_vertical_energy_correction!(
        Yₜ, Y, p, ᶜuv, cp_d, ᶜψ_two_point, ᶜθ_v_diff, ᶜΠ,
    )
    return nothing
end

# Zero a face field on the bottom and top faces.
function dg_zero_boundary_faces!(ᶠx)
    nf = Spaces.nlevels(axes(ᶠx))
    fill!(parent(Fields.level(ᶠx, half)), 0)
    fill!(parent(Fields.level(ᶠx, nf - half)), 0)
    return ᶠx
end

"""
    dg_w_horizontal_tendencies(volume_flux, interface, y, ᶜdydt_ρ, ᶠws, ᶜρWJ)

Return the horizontal flux-form advection tendencies `ẇ` [m/s²] of the face
vertical velocities in the tuple `ᶠws`, zero on the bottom and top faces.
"""
function dg_w_horizontal_tendencies(volume_flux, interface, y, ᶜdydt_ρ, ᶠws, ᶜρWJ)
    FT = eltype(ᶜρWJ)
    ᶠfrom_below =
        Operators.BottomBiasedC2F(; bottom = Operators.SetValue(zero(FT)))
    ᶠfrom_above = Operators.TopBiasedC2F(; top = Operators.SetValue(zero(FT)))
    n = length(ᶠws)
    top_keys = ntuple(i -> Symbol(:top_, i), n)
    bottom_keys = ntuple(i -> Symbol(:bottom_, i), n)
    χ_fields = (
        map(ᶠw -> (@. lazy(ᶜtop_bias(ᶠw))), ᶠws)...,
        map(ᶠw -> (@. lazy(ᶜbottom_bias(ᶠw))), ᶠws)...,
    )
    ᶜχs = dg_named_field(Val((top_keys..., bottom_keys...)), χ_fields)
    R = dg_carried_residuals(volume_flux, interface, y, ᶜχs, (@. zero(ᶜdydt_ρ)))
    ᶠRρ = @. ᶠinterp(ᶜdydt_ρ)
    ᶠρWJ = @. ᶠinterp(ᶜρWJ)
    return ntuple(n) do i
        ᶠw = ᶠws[i]
        # the cell below a face contributes its top-biased residual, the cell
        # above its bottom-biased one
        ᶜR_top = getproperty(R, top_keys[i])
        ᶜR_bottom = getproperty(R, bottom_keys[i])
        ᶠRρw = @. (ᶠfrom_below(ᶜR_top) + ᶠfrom_above(ᶜR_bottom)) / 2
        ẇ = @. (ᶠRρw - ᶠw * ᶠRρ) / ᶠρWJ
        dg_zero_boundary_faces!(ẇ)
    end
end

"""
    dg_w_vertical_tendency(ᶠw, ᶠG, ᶠρJ)

Return the vertical flux-form advection tendency `ẇ` [m/s²] of the face
vertical velocity, zero on the bottom and top faces.
"""
function dg_w_vertical_tendency(ᶠw, ᶠG, ᶠρJ)
    δ = Operators.GradientC2F(;
        bottom = Operators.SetGradient(Geometry.Covariant3Vector(0)),
        top = Operators.SetGradient(Geometry.Covariant3Vector(0)),
    )
    ᶜG = @. ᶜinterp(ᶠG)
    ᶜGw = @. ᶜG * ᶜinterp(ᶠw)
    ᶠδGw = (@. δ(ᶜGw)).components.data.:1
    ᶠδG = (@. δ(ᶜG)).components.data.:1
    ẇ = @. (ᶠw * ᶠδG - ᶠδGw) / ᶠρJ
    return dg_zero_boundary_faces!(ẇ)
end

"""
    dg_fddg_w_flux!(Yₜ, Y, p, y, volume_flux, interface, ᶜdydt_ρ, ᶜuv)

Add the flux-form advection, deep-atmosphere metric terms, and face jump
penalty of the grid-mean vertical velocity, and the horizontal flux-form
advection and face jump penalty of each updraft vertical velocity, to `Yₜ`.
"""
function dg_fddg_w_flux!(Yₜ, Y, p, y, volume_flux, interface, ᶜdydt_ρ, ᶜuv)
    FT = Spaces.undertype(axes(Y.c))
    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶜJ = ᶜlg.J
    ᶜWJ = ᶜlg.WJ
    ᶠJ = Fields.local_geometry_field(Y.f).J
    (; ᶠu³) = p.precomputed
    ᶜz = Fields.coordinate_field(axes(Y.c)).z
    ᶠJv = Fields.Δz_field(axes(Y.f))
    ᶜJv = Fields.Δz_field(axes(Y.c))
    ᶠw = @. Y.f.u₃.components.data.:1 / ᶠJv
    ᶠρJ = @. ᶠinterp(Y.c.ρ * ᶜJ)
    ᶠG = dg_zero_boundary_faces!(@. ᶠρJ * ᶠu³.components.data.:1)
    ᶜρWJ = @. Y.c.ρ * ᶜWJ

    # w jump penalty weighted by the dual density of ½ ρ_f w²: an exact
    # kinetic-energy sink that conserves momentum and mass (LMARS upwinds w
    # instead)
    lmars = p.atmos.numerics.dg_interface_flux === Val(:lmars)
    ε = FT(p.atmos.numerics.dg_shear_floor)
    ᶠρ_dual = @. ᶠρJ / ᶠJ
    ᶠuv = @. ᶠinterp(ᶜuv)
    ᶠc = @. ᶠinterp($(dg_sound_speed(Y, p)))
    # horizontal advection of the grid-mean and updraft w by the grid-mean
    # mass flux
    n = n_prognostic_mass_flux_subdomains(p.atmos.turbconv_model)
    ᶠws = (
        ᶠw,
        ntuple(j -> (@. Y.f.sgsʲs.:($$j).u₃.components.data.:1 / ᶠJv), n)...,
    )
    ẇ_hs = dg_w_horizontal_tendencies(volume_flux, interface, y, ᶜdydt_ρ, ᶠws, ᶜρWJ)
    lmars || foreach(ẇ_hs, ᶠws) do ẇ_h, ᶠw_h
        @. ẇ_h += $(dg_w_jump_penalty(ᶠw_h, ᶠρ_dual, ᶠuv, ᶠc, ε))
    end

    ẇ_h = first(ẇ_hs)
    ẇ = @. ẇ_h + $(dg_w_vertical_tendency(ᶠw, ᶠG, ᶠρJ))

    deep = !isnothing(p.core.ᶠf¹²)
    if deep
        # deep-atmosphere metric pair −w uₕ / r ↔ +|uₕ|² / r
        R = FT(CAP.planet_radius(p.params))
        ᶜr = @. R + ᶜz
        ᶠρJw = dg_zero_boundary_faces!(@. ᶠρJ * ᶠw)
        ᶜs = @. ᶜinterp(ᶠρJw) / (ᶜr * Y.c.ρ * ᶜJ)
        @. Yₜ.c.uₕ -= C12(
            Geometry.transform(Geometry.Covariant12Axis(), ᶜs * ᶜuv),
        )
        ᶠcentripetal =
            dg_zero_boundary_faces!(@. ᶠinterp(LinearAlgebra.norm_sqr(ᶜuv) / ᶜr))
        @. ẇ += ᶠcentripetal
    end

    @. Yₜ.f.u₃ += Geometry.Covariant3Vector(ᶠJv * ẇ)
    # cancel the horizontal velocity the u₃ increment induces through the
    # terrain tilt
    ᶜa = @. ᶜinterp(ᶠJv * ẇ) / ᶜJv
    @. Yₜ.c.uₕ += Geometry.project(
        Geometry.Covariant12Axis(),
        Geometry.WVector(ᶜa),
        ᶜlg,
    )

    # the updrafts share the grid-mean uₕ, hence its horizontal transport and
    # centripetal term; their vertical advection is in the EDMF column step
    for j in 1:n
        ẇʲ = ẇ_hs[j + 1]
        deep && (@. ẇʲ += ᶠcentripetal)
        @. Yₜ.f.sgsʲs.:($$j).u₃ += Geometry.Covariant3Vector(ᶠJv * ẇʲ)
    end
    return nothing
end

"""
    dg_kpep_vertical_energy_correction!(Yₜ, Y, p, ᶜuv, cp_d, ᶜψ, ᶜθ, ᶜΠ)

Add to `Yₜ.c.ρe_tot` the flux-form difference between the kinetic- and
potential-energy preserving (KPEP) vertical energy flux and the central flux
`ᶠρ u³ ᶠinterp(e_tot) + u³ ᶠinterp(p)`:

    ΔF = −¼ A ([[ρJ]] g³³u₃ + [[ρJ uₕ³]]) / J_f − ¼ u³ ᶠρ |[[u_h]]|²,
    A  = [[ψ]] + c_pd I(θ) [[Π]],

with `ψ = Φ − Φ_r(p)`, `θ = θ_v − θ_vr(p)`, `Π` the Exner function, `uₕ³` the
contravariant vertical component of the center `uₕ`, and `[[⋅]]` the jump
between adjacent centers. `−A` is the `u₃` tendency of the vertical pressure
gradient and gravity [m²/s²], which vanishes in hydrostatic balance. The first
term makes that force exchange energy only between `K` and the geopotential
and pressure work; the second gives the nodal kinetic-energy flux
`ᶠρ u³ ½ u_k⋅u_{k+1}` of the flux-form momentum transport.
"""
function dg_kpep_vertical_energy_correction!(Yₜ, Y, p, ᶜuv, cp_d, ᶜψ, ᶜθ, ᶜΠ)
    (; ᶠu³) = p.precomputed
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    ᶜρJ = @. Y.c.ρ * ᶜJ
    ᶜρJuₕ³ = @. ᶜρJ * CT3(Y.c.uₕ)
    ᶜuE = ᶜuv.components.data.:1
    ᶜuN = ᶜuv.components.data.:2
    ᶠu₃ = Y.f.u₃
    # −¼ [[a]] [[b]] = I(a) I(b) − I(a b)
    ᶠδA = @. (
        ᶠinterp(ᶜρJ) * ᶠinterp(ᶜψ) - ᶠinterp(ᶜρJ * ᶜψ) +
        cp_d * ᶠinterp(ᶜθ) * (ᶠinterp(ᶜρJ) * ᶠinterp(ᶜΠ) - ᶠinterp(ᶜρJ * ᶜΠ))
    ) / ᶠJ
    ᶠδK = @. ᶠinterp(ᶜρJ) / ᶠJ * (
        ᶠinterp(ᶜuE)^2 + ᶠinterp(ᶜuN)^2 - ᶠinterp(ᶜuE^2 + ᶜuN^2)
    )
    @. Yₜ.c.ρe_tot -= ᶜadvdivᵥ(
        CT3(ᶠu₃) * ᶠδA +
        (
            ᶠinterp(ᶜρJuₕ³) * ᶠinterp(ᶜψ) - ᶠinterp(ᶜρJuₕ³ * ᶜψ) +
            cp_d * ᶠinterp(ᶜθ) *
            (ᶠinterp(ᶜρJuₕ³) * ᶠinterp(ᶜΠ) - ᶠinterp(ᶜρJuₕ³ * ᶜΠ))
        ) / ᶠJ +
        ᶠu³ * ᶠδK,
    )
    return nothing
end

"""
    dg_fddg_vertical_flux!(Yₜ, Y, p, (u1, u2, u3), (eE1, eE2, eE3), (eN1, eN2, eN3))

Add the flux-form vertical transport of the horizontal momentum to `Yₜ.c.uₕ`.
"""
function dg_fddg_vertical_flux!(
    Yₜ,
    Y,
    p,
    (u1, u2, u3),
    (eE1, eE2, eE3),
    (eN1, eN2, eN3),
)
    (; ᶠu³) = p.precomputed
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    # face mass flux of the continuity equation (J-weighted contravariant)
    ᶠm = @. ᶠinterp(Y.c.ρ * ᶜJ) / ᶠJ * ᶠu³
    ᶜdivm = @. ᶜadvdivᵥ(ᶠm)
    # flux-form transport (d(ρu) − u dρ)/ρ of each Cartesian component
    adv(uc) = @. (ᶜadvdivᵥ(ᶠm * ᶠinterp(uc)) - uc * ᶜdivm) / Y.c.ρ
    du1 = adv(u1)
    du2 = adv(u2)
    du3 = adv(u3)
    duE = @. du1 * eE1 + du2 * eE2 + du3 * eE3
    duN = @. du1 * eN1 + du2 * eN2 + du3 * eN3
    @. Yₜ.c.uₕ -= C12(
        Geometry.transform(
            Geometry.Covariant12Axis(),
            Geometry.UVVector(duE, duN),
        ),
    )
    return nothing
end

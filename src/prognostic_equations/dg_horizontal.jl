#=
DG interface completions for the horizontal tendencies.

Face states are carried in the local orthonormal frame (`UVVector`), which is
single-valued at shared nodes including cubed-sphere panel edges, where
covariant components are not. The face velocity is the horizontal projection
of the full `ᶜu` (terrain-consistent: it carries the u₃ tilt contribution
through g¹³/g²³, and reduces bitwise to `UVVector(uₕ)` on unwarped grids).
The vorticity liftings act on the same fields as their volume curls
(`uₕ` for ω³, `u₃` for the ω¹² part), so they are terrain-consistent as
written.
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
function is_dg_horizontal(space::Spaces.AbstractSpace)
    h_space = Spaces.horizontal_space(space)
    h_space isa Spaces.SpectralElementSpace2D || return false
    return Grids.discretization(Spaces.grid(h_space)) isa Grids.DG
end

# Face functions recovered from the pre-merge DG flux library (candidates for
# upstreaming into ClimaCore.Operators alongside `central_gradient_lift`).

"""
    central_curl12_lift(normal, (w⁻,), (w⁺,))

Central face lifting of the horizontal curl of `w r̂`, as a `UVVector`.
"""
central_curl12_lift(normal, (w⁻,), (w⁺,)) =
    ((w⁺ - w⁻) / 2) *
    Geometry.UVVector(normal.components.data.:2, -normal.components.data.:1)

"""
    rho_weighted_jump_penalty_lift(normal, (q⁻, ρ⁻, λ⁻, β⁻), (q⁺, ρ⁺, λ⁺, β⁺))

Face jump penalty ``max(λ)/2 ({ρ}{β}/ρ⁻β⁻) ⟦q⟧`` on the scalar `q`.
"""
rho_weighted_jump_penalty_lift(normal, (q⁻, ρ⁻, λ⁻, β⁻), (q⁺, ρ⁺, λ⁺, β⁺)) =
    max(λ⁻, λ⁺) / 2 * ((ρ⁻ + ρ⁺) / 2 / ρ⁻) * ((β⁻ + β⁺) / 2 / β⁻) * (q⁺ - q⁻)

# Contact/shear speed of the wave-selective penalty: |{u_n}| with a Harten-type
# floor ε c, so jumps at near-stagnant faces still decay. Symmetric under
# (n̂, −, +) → (−n̂, +, −), so both sides of a face see the same speed.
@inline dg_shear_speed(un⁻, un⁺, c⁻, c⁺, ε) =
    max(abs(un⁻ + un⁺) / 2, ε * max(c⁻, c⁺))

"""
    wave_selective_jump_penalty_lift(normal, (uv⁻, ρ⁻, c⁻, β⁻, ε), (uv⁺, ρ⁺, c⁺, β⁺, _))

ρ-weighted face jump penalty on the horizontal velocity, at the acoustic speed
`|u_n| + c` for the normal component and the shear speed `max(|{u_n}|, ε c)` for
the tangential one. Returns a `UVVector`.
"""
function wave_selective_jump_penalty_lift(
    normal,
    (uv⁻, ρ⁻, c⁻, β⁻, ε),
    (uv⁺, ρ⁺, c⁺, β⁺, _),
)
    n1 = normal.components.data.:1
    n2 = normal.components.data.:2
    un⁻ = uv⁻' * normal
    un⁺ = uv⁺' * normal
    λn = max(abs(un⁻) + c⁻, abs(un⁺) + c⁺)
    λt = dg_shear_speed(un⁻, un⁺, c⁻, c⁺, oftype(ρ⁻, ε))
    s = (ρ⁻ + ρ⁺) / 4 / ρ⁻ * ((β⁻ + β⁺) / 2 / β⁻)
    ΔE = uv⁺.components.data.:1 - uv⁻.components.data.:1
    ΔN = uv⁺.components.data.:2 - uv⁻.components.data.:2
    a = (λn - λt) * n1 * n2
    return s * Geometry.UVVector(
        (λn * n1^2 + λt * n2^2) * ΔE + a * ΔN,
        a * ΔE + (λn * n2^2 + λt * n1^2) * ΔN,
    )
end

"""
    shear_jump_penalty_lift(normal, (w⁻, ρ⁻, uv⁻, c⁻, β⁻, ε), (w⁺, ρ⁺, uv⁺, c⁺, β⁺, _))

ρ-weighted face jump penalty on the vertical velocity `w` at the shear speed
`max(|{u_n}|, ε c)`.
"""
function shear_jump_penalty_lift(
    normal,
    (w⁻, ρ⁻, uv⁻, c⁻, β⁻, ε),
    (w⁺, ρ⁺, uv⁺, c⁺, β⁺, _),
)
    λt = dg_shear_speed(uv⁻' * normal, uv⁺' * normal, c⁻, c⁺, oftype(ρ⁻, ε))
    return λt / 2 * ((ρ⁻ + ρ⁺) / 2 / ρ⁻) * ((β⁻ + β⁺) / 2 / β⁻) * (w⁺ - w⁻)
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

"""
    dg_scalars_interface(normal, argvals⁻, argvals⁺)

Interface flux of (ρ, ρe_tot): central mass and enthalpy flux plus a Rusanov
penalty `−(λ/2) {ρ} ⟦e_tot⟧`.
"""
function dg_scalars_interface(normal, (y⁻,), (y⁺,))
    Fρ = (y⁻.ρ * (y⁻.uv' * normal) + y⁺.ρ * (y⁺.uv' * normal)) / 2
    h̄ = (y⁻.h + y⁺.h) / 2
    λ = max(y⁻.λ, y⁺.λ)
    ρ̄ = (y⁻.ρ + y⁺.ρ) / 2
    return (; ρ = Fρ, ρe_tot = Fρ * h̄ - λ / 2 * ρ̄ * (y⁺.e - y⁻.e))
end

"""
    dg_scalars_es_interface(normal, (y⁻,), (y⁺,))

Interface flux of (ρ, ρe_tot) with a penalty on the jump of the entropy
variable `1/T`.
"""
function dg_scalars_es_interface(normal, (y⁻,), (y⁺,))
    Fρ = (y⁻.ρ * (y⁻.uv' * normal) + y⁺.ρ * (y⁺.uv' * normal)) / 2
    h̄ = (y⁻.h + y⁺.h) / 2
    λ = max(y⁻.λ, y⁺.λ)
    T̄ = (y⁻.T + y⁺.T) / 2
    ŵ = (y⁻.ρ + y⁺.ρ) / 2 * ((y⁻.cv + y⁺.cv) / 2) * T̄^2
    Δv = 1 / y⁻.T - 1 / y⁺.T
    return (; ρ = Fρ, ρe_tot = Fρ * h̄ - λ / 2 * ŵ * Δv)
end

"""
    dg_scalars_moist_interface(normal, argvals⁻, argvals⁺)

Interface flux of (ρ, ρe_tot) with a penalty on the energy jump at fixed
composition, `{ρ}({c_v,m}⟦T⟧ + ⟦K⟧)`.
"""
function dg_scalars_moist_interface(normal, (y⁻,), (y⁺,))
    Fρ = (y⁻.ρ * (y⁻.uv' * normal) + y⁺.ρ * (y⁺.uv' * normal)) / 2
    h̄ = (y⁻.h + y⁺.h) / 2
    λ = max(y⁻.λ, y⁺.λ)
    ρ̄ = (y⁻.ρ + y⁺.ρ) / 2
    c̄v = (y⁻.cv + y⁺.cv) / 2
    Δe = c̄v * (y⁺.T - y⁻.T) + (y⁺.K - y⁻.K)
    return (; ρ = Fρ, ρe_tot = Fρ * h̄ - λ / 2 * ρ̄ * Δe)
end

"""
    dg_tracer_interface(normal, argvals⁻, argvals⁺)

Interface flux of a tracer `ρχ`: `{ρ uv⋅n̂}{χ}` plus a Rusanov penalty
`−(λ/2) {ρ} ⟦χ⟧`.
"""
function dg_tracer_interface(normal, (y⁻,), (y⁺,))
    Fρ = (y⁻.ρ * (y⁻.uv' * normal) + y⁺.ρ * (y⁺.uv' * normal)) / 2
    χ̄ = (y⁻.χ + y⁺.χ) / 2
    λ = max(y⁻.λ, y⁺.λ)
    ρ̄ = (y⁻.ρ + y⁺.ρ) / 2
    return (; ρχ = Fρ * χ̄ - λ / 2 * ρ̄ * (y⁺.χ - y⁻.χ))
end

"""
    dg_advective_scalar_lift(normal, (uv⁻, χ⁻, λ⁻), (uv⁺, χ⁺, λ⁺))

Own-side face lifting of the advective-form transport `−(∇ₕ⋅(uχ) − χ ∇ₕ⋅u)`
of a specific scalar `χ`: `(max(λ) − {uv}⋅n̂) / 2 ⟦χ⟧`, the central
interface fluxes `{uv⋅n̂}{χ}` and `χ⁻ {uv⋅n̂}` of the two divergences with a
penalty `−(max(λ)/2) ⟦χ⟧` on the first. No density enters, so a uniform `χ`
gets no lifting, and `λ ≥ |uv|` keeps the coefficient of `⟦χ⟧` nonnegative.
Use with [`Operators.lifting_correction`](@ref).
"""
dg_advective_scalar_lift(normal, (uv⁻, χ⁻, λ⁻), (uv⁺, χ⁺, λ⁺)) =
    (max(λ⁻, λ⁺) - ((uv⁻ + uv⁺) / 2)' * normal) / 2 * (χ⁺ - χ⁻)

"""
    dg_water_es_interface(normal, (y⁻,), (y⁺,))

Interface flux of total water whose penalty also moves the mass of the water
and the energy of its vapor, liquid, and ice phases.
"""
function dg_water_es_interface(normal, (y⁻,), (y⁺,))
    Fρ = (y⁻.ρ * (y⁻.uv' * normal) + y⁺.ρ * (y⁺.uv' * normal)) / 2
    χ̄ = (y⁻.χ + y⁺.χ) / 2
    s = -max(y⁻.λ, y⁺.λ) / 2 * (y⁻.ρ + y⁺.ρ) / 2
    d = s * (y⁺.χ - y⁻.χ)
    d_liq = s * (y⁺.q_liq - y⁻.q_liq)
    d_ice = s * (y⁺.q_ice - y⁻.q_ice)
    ρe_tot =
        d * (y⁻.e_vap + y⁺.e_vap) / 2 +
        d_liq * (y⁻.e_liq + y⁺.e_liq) / 2 +
        d_ice * (y⁻.e_ice + y⁺.e_ice) / 2
    return (; ρχ = Fρ * χ̄ + d, ρ = d, ρe_tot)
end

"""
    moist_sound_speed(thermo_params, ρ, p, q_tot, q_liq, q_ice)

Moist-air sound speed `sqrt(γ_m p / ρ)` [m/s], with `γ_m = c_p,m / c_v,m`.
"""
@inline function moist_sound_speed(thermo_params, ρ, p, q_tot, q_liq, q_ice)
    γ =
        TD.cp_m(thermo_params, q_tot, q_liq, q_ice) /
        TD.cv_m(thermo_params, q_tot, q_liq, q_ice)
    return sqrt(γ * p / ρ)
end

# Sound speed at the diagnosed composition, c_snd = sqrt(γ_m p / ρ).
function dg_sound_speed(Y, p)
    (; ᶜp, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    return @. moist_sound_speed(
        thermo_params,
        Y.c.ρ,
        ᶜp,
        ᶜq_tot_nonneg,
        ᶜq_liq,
        ᶜq_ice,
    )
end

# Orthonormal horizontal face velocity, Rusanov speed λ = |uv| + c_snd, and the
# tracer penalty rate (λ, or max(|uv|, ε c_snd) with `dg_tracer_penalty =
# advective`) of the center velocity `ᶜu`, the grid-mean `ᶜu` by default. The
# face velocity is the horizontal physical projection of the FULL `ᶜu`,
# matching the contravariant contraction of the split_divₕ volume flux: over
# terrain-warped grids u₃ contributes through g¹³/g²³; on unwarped grids those
# metric entries are exact zeros, so this reduces bitwise to UVVector(uₕ).
dg_face_velocity_and_λ(Y, p) = dg_face_velocity_and_λ(Y, p, p.precomputed.ᶜu)
function dg_face_velocity_and_λ(Y, p, ᶜu)
    ᶜuv = Geometry.project.(Ref(Geometry.UVAxis()), ᶜu)
    ᶜc = dg_sound_speed(Y, p)
    ᶜλ = @. sqrt(LinearAlgebra.norm_sqr(ᶜuv)) + ᶜc
    # tracer penalty rate: acoustic |u| + c, or advective max(|u|, ε c)
    (; dg_tracer_penalty, dg_vi_shear_floor) = p.atmos.numerics
    ᶜλ_tracer = if dg_tracer_penalty === Val(:advective)
        ε = Spaces.undertype(axes(Y.c))(dg_vi_shear_floor)
        @. max(sqrt(LinearAlgebra.norm_sqr(ᶜuv)), ε * ᶜc)
    else
        ᶜλ
    end
    return (ᶜuv, ᶜλ, ᶜλ_tracer)
end

"""
    dg_wave_selective_velocity_penalty!(Yₜ, Y, p, ᶜuv, ᶜβ)

Add the wave-selective face jump penalties on `uₕ` and `u₃` to `Yₜ`.
"""
function dg_wave_selective_velocity_penalty!(Yₜ, Y, p, ᶜuv, ᶜβ)
    FT = Spaces.undertype(axes(Y.c))
    ε = FT(p.atmos.numerics.dg_vi_shear_floor)
    ᶜc = dg_sound_speed(Y, p)
    pen_uv = Operators.lifting_correction(
        wave_selective_jump_penalty_lift,
        Geometry.UVVector{FT},
        ᶜuv,
        Y.c.ρ,
        ᶜc,
        ᶜβ,
        ε,
    )
    @. Yₜ.c.uₕ += C12(Geometry.transform(Geometry.Covariant12Axis(), pen_uv))

    ᶠlg = Fields.local_geometry_field(Y.f)
    ᶠw = @. Geometry.WVector(Y.f.u₃).components.data.:1
    ᶠρ = @. ᶠinterp(Y.c.ρ)
    ᶠuv = @. ᶠinterp(ᶜuv)
    ᶠc = @. ᶠinterp(ᶜc)
    ᶠβ = ᶜβ isa Number ? ᶜβ : (@. ᶠinterp(ᶜβ))
    pen_w = Operators.lifting_correction(
        shear_jump_penalty_lift,
        FT,
        ᶠw,
        ᶠρ,
        ᶠuv,
        ᶠc,
        ᶠβ,
        ε,
    )
    # the surface and top-face w are set by the boundary conditions
    Fields.level(pen_w, half) .= 0
    Fields.level(pen_w, Spaces.nlevels(axes(Y.f)) - half) .= 0
    @. Yₜ.f.u₃ += C3(Geometry.WVector(pen_w), ᶠlg)
    return nothing
end

"""
    dg_w_jump_penalty(ᶠw, ᶠρ, ᶠuv, ᶠc, ε)

Return the ρ-weighted face jump penalty on the vertical velocity `ᶠw` at the
shear speed `max(|{u_n}|, ε c)`, zero on the bottom and top faces.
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
        one(FT),
        ε,
    )
    return dg_zero_boundary_faces!(pen_w)
end

"""
    dg_w_penalty!(Yₜ, Y, p; grid_mean)

Add the `dg_w_jump_penalty` of each updraft `w`, and with `grid_mean` of the
grid-mean `w`, to `Yₜ` on interior faces of DG spaces.
"""
function dg_w_penalty!(Yₜ, Y, p; grid_mean)
    n = n_prognostic_mass_flux_subdomains(p.atmos.turbconv_model)
    ((n == 0 && !grid_mean) || !is_dg_horizontal(axes(Y.c))) && return nothing
    FT = Spaces.undertype(axes(Y.c))
    ε = FT(p.atmos.numerics.dg_vi_shear_floor)
    (ᶜuv, _) = dg_face_velocity_and_λ(Y, p)
    ᶠlg = Fields.local_geometry_field(Y.f)
    ᶠρ = @. ᶠinterp(Y.c.ρ)
    ᶠuv = @. ᶠinterp(ᶜuv)
    ᶠc = @. ᶠinterp($(dg_sound_speed(Y, p)))
    penalize!(ᶠu₃ₜ, ᶠu₃) = @. ᶠu₃ₜ += C3(
        Geometry.WVector(
            $(dg_w_jump_penalty(
                (@. Geometry.WVector(ᶠu₃).components.data.:1),
                ᶠρ,
                ᶠuv,
                ᶠc,
                ε,
            )),
        ),
        ᶠlg,
    )
    grid_mean && penalize!(Yₜ.f.u₃, Y.f.u₃)
    for j in 1:n
        penalize!(Yₜ.f.sgsʲs.:($j).u₃, Y.f.sgsʲs.:($j).u₃)
    end
    return nothing
end

"""
    dg_horizontal_dynamics_completion!(Yₜ, Y, p, t)

Add the DG interface terms of `horizontal_dynamics_tendency!`: (ρ, ρe_tot)
interface fluxes, pressure-gradient liftings, and velocity jump penalties.
No-op on CG spaces.
"""
NVTX.@annotate function dg_horizontal_dynamics_completion!(Yₜ, Y, p, t)
    is_dg_horizontal(axes(Y.c)) || return nothing
    FT = Spaces.undertype(axes(Y.c))
    (; ᶜΦ) = p.core
    (; ᶜh_tot, ᶜp, ᶜK, ᶜT, ᶜq_liq, ᶜq_ice, ᶜq_tot_nonneg) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    cp_d = thermo_params.cp_d
    ᶜWJ = Fields.local_geometry_field(Y.c).WJ
    (ᶜuv, ᶜλ) = dg_face_velocity_and_λ(Y, p)
    es = p.atmos.numerics.dg_vi_interface_flux === Val(:es)
    rusanov_moist =
        p.atmos.numerics.dg_vi_interface_flux === Val(:rusanov_moist)
    # own-side velocity penalty weight β for es: 1/T, since the entropy
    # variable of ρu at fixed ρ, ρe and composition is −ρu/T; 1 otherwise
    ᶜβ = es ? (@. 1 / ᶜT) : one(FT)

    # (ρ, ρe_tot) interface fluxes
    dy = Fields.Field(NamedTuple{(:ρ, :ρe_tot), Tuple{FT, FT}}, axes(Y.c))
    fill!(parent(dy), 0)
    if rusanov_moist
        ᶜcv = @. TD.cv_m(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice)
        y = map(
            (ρ, T, cv, K, h, uv, λ) -> (; ρ, T, cv, K, h, uv, λ),
            Y.c.ρ,
            ᶜT,
            ᶜcv,
            ᶜK,
            ᶜh_tot,
            ᶜuv,
            ᶜλ,
        )
        Operators.add_numerical_flux_interior!(
            dg_scalars_moist_interface,
            dy,
            y,
        )
    elseif es
        ᶜcv = @. TD.cv_m(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice)
        y = map(
            (ρ, T, cv, h, uv, λ) -> (; ρ, T, cv, h, uv, λ),
            Y.c.ρ,
            ᶜT,
            ᶜcv,
            ᶜh_tot,
            ᶜuv,
            ᶜλ,
        )
        Operators.add_numerical_flux_interior!(dg_scalars_es_interface, dy, y)
    else
        ᶜe_tot = @. specific(Y.c.ρe_tot, Y.c.ρ)
        y = map(
            (ρ, e, h, uv, λ) -> (; ρ, e, h, uv, λ),
            Y.c.ρ,
            ᶜe_tot,
            ᶜh_tot,
            ᶜuv,
            ᶜλ,
        )
        Operators.add_numerical_flux_interior!(dg_scalars_interface, dy, y)
    end
    @. Yₜ.c.ρ += dy.ρ / ᶜWJ
    @. Yₜ.c.ρe_tot += dy.ρe_tot / ᶜWJ

    # central liftings of the strong PGF/K gradients (the same scalars as the
    # gradₕ volume terms in horizontal_dynamics_tendency!)
    ᶜKΦ = @. ᶜK + ᶜΦ - phi_r(thermo_params, ᶜp)
    dg_exner_split_pgf_lift!(Yₜ, Y, p, ᶜKΦ)
    dg_w_penalty!(Yₜ, Y, p; grid_mean = false)

    if p.atmos.numerics.dg_vi_velocity_penalty === Val(:wave_selective)
        dg_wave_selective_velocity_penalty!(Yₜ, Y, p, ᶜuv, ᶜβ)
        return nothing
    end
    # ρ-weighted λ-jump penalties on the orthonormal velocity components
    pen_u = Operators.lifting_correction(
        rho_weighted_jump_penalty_lift,
        FT,
        ᶜuv.components.data.:1,
        Y.c.ρ,
        ᶜλ,
        ᶜβ,
    )
    pen_v = Operators.lifting_correction(
        rho_weighted_jump_penalty_lift,
        FT,
        ᶜuv.components.data.:2,
        Y.c.ρ,
        ᶜλ,
        ᶜβ,
    )
    @. Yₜ.c.uₕ += C12(
        Geometry.transform(
            Geometry.Covariant12Axis(),
            Geometry.UVVector(pen_u, pen_v),
        ),
    )
    return nothing
end

"""
    dg_exner_split_pgf_lift!(Yₜ, Y, p, ᶜKΦ)

Subtract the central face liftings of the Exner-split horizontal pressure
gradient, with `ᶜKΦ` the scalar of its plain gradient term, from `Yₜ.c.uₕ`.
"""
function dg_exner_split_pgf_lift!(Yₜ, Y, p, ᶜKΦ)
    FT = Spaces.undertype(axes(Y.c))
    (; ᶜp, ᶜT, ᶜq_liq, ᶜq_ice, ᶜq_tot_nonneg) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    cp_d = thermo_params.cp_d
    ᶜΠ = @. TD.exner_given_pressure(thermo_params, ᶜp)
    ᶜθ_v_diff = @. theta_v(thermo_params, ᶜT, ᶜp, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) -
       theta_vr(thermo_params, ᶜp)
    ᶜθΠ = @. ᶜθ_v_diff * ᶜΠ
    lift(q) = Operators.lifting_correction(
        Operators.central_gradient_lift,
        Geometry.UVVector{FT},
        q,
    )
    L_KΦ = lift(ᶜKΦ)
    L_Π = lift(ᶜΠ)
    L_θΠ = lift(ᶜθΠ)
    L_θ = lift(ᶜθ_v_diff)
    @. Yₜ.c.uₕ -= C12(
        Geometry.transform(
            Geometry.Covariant12Axis(),
            L_KΦ + cp_d * (ᶜθ_v_diff * L_Π + L_θΠ - ᶜΠ * L_θ) / 2,
        ),
    )
    return nothing
end

# Add the `dg_tracer_interface` flux of the mass-weighted scalar `ᶜρχ`,
# advected by the grid-mean mass flux, to `ᶜρχₜ`.
function add_dg_tracer_interface_flux!(ᶜρχₜ, ᶜρχ, Y, ᶜuv, ᶜλ)
    FT = Spaces.undertype(axes(Y.c))
    ᶜWJ = Fields.local_geometry_field(Y.c).WJ
    y = map(
        (ρ, uv, λ, ρχ) -> (; ρ, uv, λ, χ = ρχ / ρ),
        Y.c.ρ,
        ᶜuv,
        ᶜλ,
        ᶜρχ,
    )
    dy = Fields.Field(NamedTuple{(:ρχ,), Tuple{FT}}, axes(Y.c))
    fill!(parent(dy), 0)
    Operators.add_numerical_flux_interior!(dg_tracer_interface, dy, y)
    @. ᶜρχₜ += dy.ρχ / ᶜWJ
    return nothing
end

# Specific energies carried by the total-water penalty of
# `dg_water_es_interface`: vapor added with ρ (`vap`), and liquid or ice in
# place of vapor (`liq`, `ice`).
function dg_water_specific_energies(p)
    thermo_params = CAP.thermodynamics_params(p.params)
    (; ᶜT, ᶜK) = p.precomputed
    (; ᶜΦ) = p.core
    ᶜe_vap = @. TD.internal_energy_vapor(thermo_params, ᶜT)
    return (;
        vap = @.(ᶜe_vap + ᶜK + ᶜΦ),
        liq = @.(TD.internal_energy_liquid(thermo_params, ᶜT) - ᶜe_vap),
        ice = @.(TD.internal_energy_ice(thermo_params, ᶜT) - ᶜe_vap),
    )
end

# Add the `dg_water_es_interface` flux of total water `ᶜρq_tot` to `ᶜρq_totₜ`,
# `Yₜ.c.ρ` and `Yₜ.c.ρe_tot`. The diagnostic condensate partition (`ᶜq_liq`,
# `ᶜq_ice`, from saturation adjustment for 0M and the prognostic condensates
# for 1M) sets the phases, and so the energy, of the water moved.
function add_dg_water_es_flux!(Yₜ, ᶜρq_totₜ, ᶜρq_tot, Y, p, ᶜuv, ᶜλ)
    FT = Spaces.undertype(axes(Y.c))
    ᶜWJ = Fields.local_geometry_field(Y.c).WJ
    (; ᶜq_liq, ᶜq_ice) = p.precomputed
    (; vap, liq, ice) = dg_water_specific_energies(p)
    y = map(
        (ρ, uv, λ, ρq_tot, q_liq, q_ice, e_vap, e_liq, e_ice) ->
            (; ρ, uv, λ, χ = ρq_tot / ρ, q_liq, q_ice, e_vap, e_liq, e_ice),
        Y.c.ρ,
        ᶜuv,
        ᶜλ,
        ᶜρq_tot,
        ᶜq_liq,
        ᶜq_ice,
        vap,
        liq,
        ice,
    )
    dy = Fields.Field(NamedTuple{(:ρχ, :ρ, :ρe_tot), NTuple{3, FT}}, axes(Y.c))
    fill!(parent(dy), 0)
    Operators.add_numerical_flux_interior!(dg_water_es_interface, dy, y)
    @. ᶜρq_totₜ += dy.ρχ / ᶜWJ
    @. Yₜ.c.ρ += dy.ρ / ᶜWJ
    @. Yₜ.c.ρe_tot += dy.ρe_tot / ᶜWJ
    return nothing
end

"""
    dg_horizontal_tracer_completion!(Yₜ_lim, Y, p, t)

Add the DG interface fluxes of the grid-mean tracers to `Yₜ_lim`. No-op on CG
spaces.
"""
NVTX.@annotate function dg_horizontal_tracer_completion!(Yₜ_lim, Y, p, t)
    is_dg_horizontal(axes(Y.c)) || return nothing
    (ᶜuv, _, ᶜλ) = dg_face_velocity_and_λ(Y, p)
    # vi es / rusanov_moist: total water moves its mass and phase energies
    es =
        p.atmos.numerics.dg_equation_form === Val(:vi) && (
            p.atmos.numerics.dg_vi_interface_flux === Val(:es) ||
            p.atmos.numerics.dg_vi_interface_flux === Val(:rusanov_moist)
        )
    foreach_gs_tracer(Yₜ_lim, Y) do ᶜρχₜ, ᶜρχ, ρχ_name
        if es && ρχ_name == @name(ρq_tot)
            add_dg_water_es_flux!(Yₜ_lim, ᶜρχₜ, ᶜρχ, Y, p, ᶜuv, ᶜλ)
        else
            add_dg_tracer_interface_flux!(ᶜρχₜ, ᶜρχ, Y, ᶜuv, ᶜλ)
        end
    end
    return nothing
end

"""
    dg_ρtke_interface_completion!(Yₜ, Y, p)

Add the DG interface flux of the horizontal `ρtke` advection to `Yₜ`. No-op on
CG spaces.
"""
function dg_ρtke_interface_completion!(Yₜ, Y, p)
    is_dg_horizontal(axes(Y.c)) || return nothing
    (ᶜuv, _, ᶜλ) = dg_face_velocity_and_λ(Y, p)
    add_dg_tracer_interface_flux!(Yₜ.c.ρtke, Y.c.ρtke, Y, ᶜuv, ᶜλ)
    return nothing
end

# Add the `dg_advective_scalar_lift` of the specific scalar `ᶜχ`, advected
# by the face velocity `ᶜuv` with the penalty rate `ᶜλ`, to `ᶜχₜ`.
function add_dg_advective_interface!(ᶜχₜ, ᶜχ, ᶜuv, ᶜλ)
    FT = Spaces.undertype(axes(ᶜχ))
    ᶜχₜ .+=
        Operators.lifting_correction(dg_advective_scalar_lift, FT, ᶜuv, ᶜχ, ᶜλ)
    return nothing
end

# Face velocity and tracer penalty rate of updraft `j`: the horizontal
# projection of `ᶜuʲ` (the grid-mean `uₕ` with the `u₃ʲ` tilt over terrain, as
# in the `split_divₕ` volume terms of the updraft equations), and the rate of
# `dg_face_velocity_and_λ` evaluated with it.
function dg_updraft_face_velocity_and_λ(Y, p, j)
    ᶜuʲ = ᶜdraft_velocity(Y.c.uₕ, Y.f.sgsʲs.:($j).u₃)
    (ᶜuvʲ, _, ᶜλʲ) = dg_face_velocity_and_λ(Y, p, ᶜuʲ)
    return (ᶜuvʲ, ᶜλʲ)
end

"""
    dg_sgs_dynamics_completion!(Yₜ, Y, p)

Add the DG interface terms of the updraft `ρa` and `mse` horizontal transport
of `horizontal_dynamics_tendency!` to `Yₜ`: `ρaʲ` gets the
`dg_tracer_interface` flux of the mass-weighted scalar `ρaʲ` carried by the
updraft face velocity, and `mseʲ` the advective-form lifting
`dg_advective_scalar_lift`, both at the grid-mean tracer penalty rate. No-op
on CG spaces and without `PrognosticEDMFX`.
"""
function dg_sgs_dynamics_completion!(Yₜ, Y, p)
    n = n_prognostic_mass_flux_subdomains(p.atmos.turbconv_model)
    (n == 0 || !is_dg_horizontal(axes(Y.c))) && return nothing
    for j in 1:n
        (ᶜuvʲ, ᶜλʲ) = dg_updraft_face_velocity_and_λ(Y, p, j)
        add_dg_tracer_interface_flux!(
            Yₜ.c.sgsʲs.:($j).ρa,
            Y.c.sgsʲs.:($j).ρa,
            Y,
            ᶜuvʲ,
            ᶜλʲ,
        )
        add_dg_advective_interface!(
            Yₜ.c.sgsʲs.:($j).mse,
            Y.c.sgsʲs.:($j).mse,
            ᶜuvʲ,
            ᶜλʲ,
        )
    end
    return nothing
end

"""
    dg_sgs_tracer_completion!(Yₜ_lim, Y, p)

Add the DG interface terms of the updraft `q_tot` and SGS tracer advection of
`horizontal_tracer_advection_tendency!` to `Yₜ_lim`: the advective-form
lifting `dg_advective_scalar_lift` with the updraft face velocity at the
grid-mean tracer penalty rate. The updraft water is a specific quantity in
advective form, so unlike the grid-mean `ρq_tot` under
`dg_vi_interface_flux = es` it moves no mass or energy. No-op on CG spaces
and without `PrognosticEDMFX`.
"""
function dg_sgs_tracer_completion!(Yₜ_lim, Y, p)
    n = n_prognostic_mass_flux_subdomains(p.atmos.turbconv_model)
    (n == 0 || !is_dg_horizontal(axes(Y.c))) && return nothing
    for j in 1:n
        (ᶜuvʲ, ᶜλʲ) = dg_updraft_face_velocity_and_λ(Y, p, j)
        add_dg_advective_interface!(
            Yₜ_lim.c.sgsʲs.:($j).q_tot,
            Y.c.sgsʲs.:($j).q_tot,
            ᶜuvʲ,
            ᶜλʲ,
        )
        for χ_name in sgs_tracer_names(Y)
            add_dg_advective_interface!(
                MatrixFields.get_field(Yₜ_lim.c.sgsʲs.:($j), χ_name),
                MatrixFields.get_field(Y.c.sgsʲs.:($j), χ_name),
                ᶜuvʲ,
                ᶜλʲ,
            )
        end
    end
    return nothing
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

# The horizontal gradient of `u` with the frame held fixed, as in
# `compute_strain_rate_center_full!`, is exact where the local frame is the
# global Cartesian one. On the sphere the frame turns with position, and the
# gradient of the Cartesian components carries that turning (the connection
# terms of the local frame, O(|u|/R)), so solid-body rotation has no strain
# and the gradient is the adjoint of `Operators.cartesian_tensor_divergence`.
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
    # the face kernels add the lifting to a WJ-weighted residual; the lifting of
    # the Cartesian jumps, rotated back, is the lifting of the local ones, the
    # rotation being single-valued at shared nodes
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
    fill!(Fields.level(ᶠdivρτ, half), zero(eltype(ᶠdivρτ)))
    fill!(
        Fields.level(ᶠdivρτ, Spaces.nlevels(axes(Y.f)) - half),
        zero(eltype(ᶠdivρτ)),
    )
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

"""
    dg_ω¹²_horizontal!(ᶠω¹², ᶠu₃)

Add the DG horizontal curl of `ᶠu₃` to `ᶠω¹²`.
"""
function dg_ω¹²_horizontal!(ᶠω¹², ᶠu₃)
    FT = Spaces.undertype(axes(ᶠu₃))
    @. ᶠω¹² += CT12(curlₕ(ᶠu₃))
    ᶠw_sc = @. Geometry.WVector(ᶠu₃).components.data.:1
    ω¹²_lift = Operators.lifting_correction(
        central_curl12_lift,
        Geometry.UVVector{FT},
        ᶠw_sc,
    )
    ᶠω¹² .+= Geometry.project.(Ref(Geometry.Contravariant12Axis()), ω¹²_lift)
    return nothing
end

# ---------------------------------------------------------------------------
# FDDG (flux-form) horizontal dynamics — `dg_equation_form = :fddg`:
# two-point fluxes for (ρ, ρe, ρu⃗) with momentum in global Cartesian
# components, either pressure-free with the Exner-split pressure force of the
# vector-invariant form (as a nodal gradient, or in the two-point form of
# `kg_kpep`) or the two-point pressure of `kg_pflux`/`ec_pflux` with a
# two-point gravity, and an equation-of-state or Rusanov interface dissipation. The
# Cartesian-component momentum tendency is built in the tangential (E, N)
# frame and converted to the velocity state: duₕ = (d(ρu) − uₕ dρ)/ρ.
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

    # Geographic components of the Cartesian unit vectors (position-dependent,
    # state-independent) and their tangential projections as UVVectors.
    eE1 = @. -sind(coords.long)
    eE2 = @. cosd(coords.long)
    eE3 = @. zero(eE1)
    eN1 = @. -sind(coords.lat) * cosd(coords.long)
    eN2 = @. -sind(coords.lat) * sind(coords.long)
    eN3 = @. cosd(coords.lat)
    E1 = @. Geometry.UVVector(eE1, eN1)
    E2 = @. Geometry.UVVector(eE2, eN2)
    E3 = @. Geometry.UVVector(eE3, eN3)

    (ᶜuv, ᶜλ, ᶜλ_tracer) = dg_face_velocity_and_λ(Y, p)
    uE = ᶜuv.components.data.:1
    uN = ᶜuv.components.data.:2
    u1 = @. uE * eE1 + uN * eN1
    u2 = @. uE * eE2 + uN * eN2
    u3 = @. uE * eE3 + uN * eN3
    e = @. Y.c.ρe_tot / Y.c.ρ
    (; ᶜp_ref, ᶜρ_ref) = p.core
    pm = @. ᶜp - ᶜp_ref
    # Perturbation density ρm = ρ − ρ_ref, with the reference density
    # ρ_ref = p_ref/(R_d T_r). The interface dissipation's contact/entropy amplitude
    # uses ⟦ρm⟧ (not ⟦ρ⟧) so it vanishes at the hydrostatic reference over
    # terrain — without this, the O(⟦ρ_ref⟧) contact residual injects a
    # spurious mass flux at rest, unbalancing the column (spurious vertical
    # velocity that destabilizes boundary-layer closures).
    ρm = @. Y.c.ρ - ᶜρ_ref
    # equation-of-state inputs of the `roe_eos` dissipation: specific
    # internal energy, the water species at the diagnosed partition, and the
    # rates at which the tracer penalties move the species (q_tot for any
    # moist model, the condensates only when they are prognostic)
    (; ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    (; microphysics_model) = p.atmos
    ᶜe_int = @. e - ᶜK - ᶜΦ
    ᶜλq = microphysics_model isa DryModel ? (@. zero(ᶜλ)) : ᶜλ_tracer
    ᶜλqc =
        microphysics_model isa NonEquilibriumMicrophysics1M ? ᶜλ_tracer :
        (@. zero(ᶜλ))

    # potential of the two-point gravity: for kg_kpep Φ − Φ_r(p), the same
    # combination as the nodal gradient of the Exner split (so ψ ≡ 0 at the
    # reference state and the rest state stays balanced), and Φ for the
    # two-point pressure fluxes; plus the non-horizontal kinetic energy
    # when the vertical exchange is VI (its gradient pairs with the mass flux
    # like Φ). The pairing is linear in ψ, so the work of Φ alone is exchanged
    # with the potential energy exactly.
    (; dg_volume_flux, dg_interface_flux) = p.atmos.numerics
    kpep = dg_volume_flux === Val(:kg_kpep)
    pflux = dg_volume_flux in (Val(:kg_pflux), Val(:ec_pflux))
    cp_d = thermo_params.cp_d
    cv_d = TD.Parameters.cv_d(thermo_params)
    ᶜθ_v_diff = @. theta_v(
        thermo_params,
        p.precomputed.ᶜT,
        ᶜp,
        ᶜq_tot_nonneg,
        ᶜq_liq,
        ᶜq_ice,
    ) - theta_vr(thermo_params, ᶜp)
    ᶜΠ = @. TD.exner_given_pressure(thermo_params, ᶜp)
    vertical_vi = p.atmos.numerics.dg_fddg_vertical === Val(:vi)
    ᶜΦ_two_point = pflux ? ᶜΦ : (@. ᶜΦ - phi_r(thermo_params, ᶜp))
    ᶜψ_two_point =
        vertical_vi ?
        (@. ᶜΦ_two_point + ᶜK - FT(1 // 2) * LinearAlgebra.norm_sqr(ᶜuv)) :
        ᶜΦ_two_point
    ᶜc = dg_sound_speed(Y, p)
    ᶜT = p.precomputed.ᶜT
    ᶜe_rest = @. e - cv_d * ᶜT - FT(1 // 2) * LinearAlgebra.norm_sqr(ᶜuv)
    y = map(
        (
            ρ, ρe, e, p_, pm_, ρm_, uv, u1_, u2_, u3_, E1_, E2_, E3_, λ, c, φ,
            e_int, q_tot, q_liq, q_ice, λq, λqc, ψ, θ, Π, T, e_rest,
        ) -> (;
            ρ, ρe, e, p = p_, pm = pm_, ρm = ρm_, uv,
            u1 = u1_, u2 = u2_, u3 = u3_,
            E1 = E1_, E2 = E2_, E3 = E3_, λ, c, φ,
            e_int, q_tot, q_liq, q_ice, λq, λqc, ψ, θ, Π, T, e_rest,
        ),
        Y.c.ρ, Y.c.ρe_tot, e, ᶜp, pm, ρm, ᶜuv, u1, u2, u3, E1, E2, E3, ᶜλ, ᶜc,
        ᶜΦ, ᶜe_int, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜλq, ᶜλqc, ᶜψ_two_point,
        ᶜθ_v_diff, ᶜΠ, ᶜT, ᶜe_rest,
    )
    # volume flux family and interface dissipation. The gravity fluctuations
    # of kg_kpep and the two-point pressure fluxes are not antisymmetric
    # face fluxes; their face parts are liftings, and the interface uses the
    # central flux without them. For kg_kpep that central flux carries, in its
    # energy slot, the symmetric local work −½{ρ}A⟦u_n⟧ of the lifted force,
    # so the energy pairing holds at the interface nodes as in the volume.
    iface_central =
        kpep ? KPEPConsistentAdvectiveFlux(cp_d) :
        dg_volume_flux === Val(:div_exner) ? divergence_cartesian_flux :
        dg_volume_flux === Val(:kg_pflux) ?
        kennedy_gruber_pressure_cartesian_flux :
        dg_volume_flux === Val(:ec_pflux) ?
        EntropyConservativeFlux(TD.Parameters.R_d(thermo_params), cv_d) :
        kennedy_gruber_advective_cartesian_flux
    volume_flux =
        kpep ? KennedyGruberKPEPFlux(cp_d) :
        dg_volume_flux === Val(:kg_pflux) ?
        TwoPointGravity(iface_central, arithmetic_density_weight) :
        dg_volume_flux === Val(:ec_pflux) ?
        TwoPointGravity(iface_central, entropy_density_weight) : iface_central
    moist_es = dg_interface_flux === Val(:moist_es)
    # moist_es dissipates total water with the system (6 slots) unless dry
    Nslots = moist_es && !(microphysics_model isa DryModel) ? 6 : 5
    interface = if dg_interface_flux === Val(:rusanov)
        CentralMinusDissipation(iface_central, rusanov_dissipation_cartesian)
    elseif moist_es
        MoistESInterface{Nslots}(iface_central, thermo_params)
    elseif dg_interface_flux === Val(:lmars)
        CentralMinusDissipation(
            iface_central,
            LMARSDissipation(FT(p.atmos.numerics.dg_lmars_floor)),
        )
    else
        RoeEOSInterface(iface_central, thermo_params)
    end
    # LMARS upwinds the carried quantities by its own interface mass flux, so
    # they get no separate tracer penalty
    ᶜλ_tracer =
        dg_interface_flux === Val(:lmars) ? (@. zero(ᶜλ_tracer)) : ᶜλ_tracer
    return (;
        eE1,
        eE2,
        eE3,
        eN1,
        eN2,
        eN3,
        E1,
        E2,
        E3,
        ᶜuv,
        ᶜλ,
        ᶜλ_tracer,
        uE,
        uN,
        u1,
        u2,
        u3,
        e,
        pm,
        y,
        kpep,
        pflux,
        cp_d,
        ᶜθ_v_diff,
        ᶜΠ,
        vertical_vi,
        ᶜψ_two_point,
        volume_flux,
        iface_central,
        moist_es,
        Nslots,
        interface,
    )
end

"""
    dg_carried_residuals(volume_flux, interface, y, ᶜχs, ᶜλχ)

Return the mass-weighted residuals of the scalars in the `NamedTuple` field
`ᶜχs` carried by the flux-form DG mass flux, with a tracer penalty at the rate
`ᶜλχ`, as a field with the keys of `ᶜχs`. The mass flux is evaluated once for
all the scalars.
"""
function dg_carried_residuals(volume_flux, interface, y, ᶜχs, ᶜλχ)
    yχ = map((yy, χs, λχ) -> merge(yy, (; χs, λχ)), y, ᶜχs, ᶜλχ)
    vol(na, nb, ya, yb) =
        let F = volume_flux(na, nb, ya, yb).ρ
            map((χa, χb) -> F * (χa + χb) / 2, ya.χs, yb.χs)
        end
    ifc(n, (ym,), (yp,)) =
        let F = interface(n, (ym,), (yp,)).ρ
            r =
                carried_upwind_rate(interface, F, ym, yp) +
                max(ym.λχ, yp.λχ) * (ym.ρ + yp.ρ) / 2
            map((χm, χp) -> F * (χm + χp) / 2 - r / 2 * (χp - χm), ym.χs, yp.χs)
        end
    dy = similar(ᶜχs)
    fill!(parent(dy), 0)
    Operators.add_flux_differencing_divergence!(vol, dy, yχ)
    Operators.add_numerical_flux_interior!(ifc, dy, yχ)
    return dy
end

# Center field of `NamedTuple{keys}`s holding the values of the center fields
# or lazy broadcasts `χ_fields`.
dg_named_field(::Val{keys}, χ_fields) where {keys} =
    Base.materialize(@. lazy(NamedTuple{keys}(tuple(χ_fields...))))

# Advective-form transport `-uₕ⋅∇ₕχ` of the updraft specific quantity `ᶜχ`
# into `ᶜχₜ`: `(R(χ) − χ R(1)) / ρ`, from the carried residuals `ᶜR = R(χ)` and
# `ᶜR₁ = R(1)` of the grid-mean mass flux of the dynamics (the updrafts share
# the grid-mean horizontal velocity). It vanishes for uniform `χ`, and its
# weight is the grid-mean ρ, not the updraft ρa, which may be arbitrarily small.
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
    (; y, volume_flux, interface, iface_central, Nslots, ᶜλ_tracer) = setup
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
    if Nslots == 6
        # total water rides the central mass flux, without a tracer penalty
        central(n, (ym,), (yp,)) = iface_central(n, n, ym, yp)
        ᶜq_tot = map(χs -> (; χs.q_tot), ᶜχs)
        ᶜλ_zero = @. zero(ᶜλ_tracer)
        R.q_tot .= dg_carried_residuals(volume_flux, central, y, ᶜq_tot, ᶜλ_zero).q_tot
    end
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

Add the flux-form DG horizontal dynamics tendencies of (ρ, ρe_tot, uₕ), and of
`u₃` with `dg_fddg_vertical = full_flux`, to `Yₜ`.
"""
NVTX.@annotate function dg_fddg_horizontal_dynamics!(
    Yₜ,
    Y,
    p,
    t,
    setup = dg_fddg_flux_setup(Y, p),
)
    FT = Spaces.undertype(axes(Y.c))
    (; ᶜΦ) = p.core
    (; ᶜp, ᶜK) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    coords = Fields.coordinate_field(axes(Y.c))
    ᶜWJ = Fields.local_geometry_field(Y.c).WJ

    (;
        eE1,
        eE2,
        eE3,
        eN1,
        eN2,
        eN3,
        E1,
        E2,
        E3,
        ᶜuv,
        ᶜλ,
        ᶜλ_tracer,
        uE,
        uN,
        u1,
        u2,
        u3,
        e,
        pm,
        y,
        kpep,
        pflux,
        cp_d,
        ᶜθ_v_diff,
        ᶜΠ,
        vertical_vi,
        ᶜψ_two_point,
        volume_flux,
        iface_central,
        moist_es,
        Nslots,
        interface,
    ) = setup
    dy = if Nslots == 6
        Fields.Field(
            NamedTuple{(:ρ, :ρe, :ρu1, :ρu2, :ρu3, :ρq_tot), NTuple{6, FT}},
            axes(Y.c),
        )
    else
        Fields.Field(
            NamedTuple{(:ρ, :ρe, :ρu1, :ρu2, :ρu3), NTuple{5, FT}},
            axes(Y.c),
        )
    end
    fill!(parent(dy), 0)
    Operators.add_flux_differencing_divergence!(
        Nslots == 6 ? with_water_slot(volume_flux) : volume_flux,
        dy,
        y,
    )
    Operators.add_numerical_flux_interior!(interface, dy, y)
    if kpep || pflux
        L_gravity =
            kpep ?
            Operators.lifting_correction(
                KPEPFaceLift(cp_d),
                Geometry.UVVector{FT},
                ᶜψ_two_point,
                ᶜθ_v_diff,
                ᶜΠ,
                Y.c.ρ,
            ) :
            Operators.lifting_correction(
                GravityFaceLift(volume_flux.weight),
                Geometry.UVVector{FT},
                y,
            )
        @. Yₜ.c.uₕ -= C12(
            Geometry.transform(Geometry.Covariant12Axis(), L_gravity / Y.c.ρ),
        )
    else
        # Exner-split horizontal PGF of the vector-invariant form (as in
        # horizontal_dynamics_tendency!) without the ∇K part, which the
        # flux-form advection above carries.
        ᶜΦ_diff = @. ᶜΦ - phi_r(thermo_params, ᶜp)
        @. Yₜ.c.uₕ -= C12(
            gradₕ(ᶜΦ_diff) +
            cp_d * (
                ᶜθ_v_diff * gradₕ(ᶜΠ) + gradₕ(ᶜθ_v_diff * ᶜΠ) -
                ᶜΠ * gradₕ(ᶜθ_v_diff)
            ) / 2,
        )
        dg_exner_split_pgf_lift!(Yₜ, Y, p, ᶜΦ_diff)
    end
    if Nslots == 6
        # water dissipation of the moist entropy system; its central flux and
        # volume term are in the tracer completion, whose penalty is off
        @. Yₜ.c.ρq_tot += dy.ρq_tot / ᶜWJ
    end

    @. Yₜ.c.ρ += dy.ρ / ᶜWJ
    @. Yₜ.c.ρe_tot += dy.ρe / ᶜWJ
    # Geographic (E, N) projections of the Cartesian momentum tendency are
    # tangential by construction (ê_E, ê_N ⊥ r̂); the velocity-form conversion
    # accounts for the flux-form density scaling.
    dρuE = @. (dy.ρu1 * eE1 + dy.ρu2 * eE2 + dy.ρu3 * eE3) / ᶜWJ
    dρuN = @. (dy.ρu1 * eN1 + dy.ρu2 * eN2 + dy.ρu3 * eN3) / ᶜWJ
    duE = @. (dρuE - uE * dy.ρ / ᶜWJ) / Y.c.ρ
    duN = @. (dρuN - uN * dy.ρ / ᶜWJ) / Y.c.ρ
    @. Yₜ.c.uₕ += C12(
        Geometry.transform(
            Geometry.Covariant12Axis(),
            Geometry.UVVector(duE, duN),
        ),
    )
    if p.atmos.numerics.dg_fddg_vertical === Val(:full_flux)
        dg_fddg_w_flux!(Yₜ, Y, p, y, volume_flux, interface, dy.ρ, ᶜuv)
    end
    if p.atmos.numerics.dg_fddg_vertical !== Val(:vi)
        dg_fddg_vertical_flux!(
            Yₜ,
            Y,
            p,
            (u1, u2, u3),
            (eE1, eE2, eE3),
            (eN1, eN2, eN3),
        )
        kpep && dg_kpep_vertical_energy_correction!(Yₜ, Y, p, ᶜuv)
        return nothing
    end
    # Metric-exact KE-gradient split. The flux-form advects the physical
    # horizontal velocity ᶜuv, so it carries only gradₕ(½|uᵥ|²); the vertical
    # ᶠgradᵥ(ᶜK) uses the full ᶜK. Add the missing horizontal gradient of the
    # vertical kinetic energy, gradₕ(ᶜK − ½|uᵥ|²) = gradₕ(½w²), so uₕ and u₃ see
    # the two components of one ∇ᶜK (as in CG). Zero at rest and negligible where
    # w is small (flat); nonzero only for vertical motion over terrain. (With
    # the vector-invariant vertical term for uₕ this cancels its w ∇ₕw part;
    # the flux-form vertical transport has no such part.)
    # kg_kpep, kg_pflux and ec_pflux carry this gradient in their two-point gravity
    (kpep || pflux) && return nothing
    # The DG strong gradient is completed by its central lift, so that this
    # term pairs with the mass flux like the other gradients (exactly for
    # the divergence-form mass flux of `div_exner`).
    ᶜψ = @. ᶜK - FT(1 // 2) * LinearAlgebra.norm_sqr(ᶜuv)
    L_ψ = Operators.lifting_correction(
        Operators.central_gradient_lift,
        Geometry.UVVector{FT},
        ᶜψ,
    )
    @. Yₜ.c.uₕ -=
        C12(gradₕ(ᶜψ)) +
        C12(Geometry.transform(Geometry.Covariant12Axis(), L_ψ))
    return nothing
end

# Center field holding, at level k, the face value above (k + 1/2) or below
# (k − 1/2).
function dg_face_to_center_shift(ᶠx, ᶜspace, upper::Bool)
    ᶜy = Fields.Field(eltype(ᶠx), ᶜspace)
    for k in 1:Spaces.nlevels(ᶜspace)
        parent(Fields.level(ᶜy, k)) .=
            parent(Fields.level(ᶠx, upper ? k + half : k - half))
    end
    return ᶜy
end

# Face field equal to (ᶜa[k] + ᶜb[k + 1]) / 2 on the interior faces and zero on
# the bottom and top faces.
function dg_centers_to_interior_faces(ᶜa, ᶜb, ᶠspace)
    ᶠy = Fields.Field(eltype(ᶜa), ᶠspace)
    fill!(parent(ᶠy), 0)
    for k in 1:(Spaces.nlevels(axes(ᶜa)) - 1)
        parent(Fields.level(ᶠy, k + half)) .=
            (parent(Fields.level(ᶜa, k)) .+ parent(Fields.level(ᶜb, k + 1))) ./ 2
    end
    return ᶠy
end

# Zero a face field on the bottom and top faces.
function dg_zero_boundary_faces!(ᶠx)
    nf = Spaces.nlevels(axes(ᶠx))
    fill!(parent(Fields.level(ᶠx, half)), 0)
    fill!(parent(Fields.level(ᶠx, nf - half)), 0)
    return ᶠx
end

"""
    dg_w_horizontal_tendencies(volume_flux, interface, y, ᶜdyρ, ᶠws, ᶜρWJ)

Return the horizontal flux-form advection tendencies `ẇ` [m/s²] of the face
vertical velocities in the tuple `ᶠws`, zero on the bottom and top faces.
"""
function dg_w_horizontal_tendencies(volume_flux, interface, y, ᶜdyρ, ᶠws, ᶜρWJ)
    ᶜspace = axes(ᶜdyρ)
    ᶠspace = axes(first(ᶠws))
    n = length(ᶠws)
    above_keys = ntuple(i -> Symbol(:above_, i), n)
    below_keys = ntuple(i -> Symbol(:below_, i), n)
    χ_fields = (
        map(ᶠw -> dg_face_to_center_shift(ᶠw, ᶜspace, true), ᶠws)...,
        map(ᶠw -> dg_face_to_center_shift(ᶠw, ᶜspace, false), ᶠws)...,
    )
    ᶜχs = dg_named_field(Val((above_keys..., below_keys...)), χ_fields)
    R = dg_carried_residuals(volume_flux, interface, y, ᶜχs, (@. zero(ᶜdyρ)))
    ᶠRρ = dg_centers_to_interior_faces(ᶜdyρ, ᶜdyρ, ᶠspace)
    ᶠρWJ = dg_centers_to_interior_faces(ᶜρWJ, ᶜρWJ, ᶠspace)
    return ntuple(n) do i
        ᶠw = ᶠws[i]
        ᶠRρw = dg_centers_to_interior_faces(
            getproperty(R, above_keys[i]),
            getproperty(R, below_keys[i]),
            ᶠspace,
        )
        ẇ = @. (ᶠRρw - ᶠw * ᶠRρ) / ifelse(ᶠρWJ == 0, one(ᶠρWJ), ᶠρWJ)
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
    dg_fddg_w_flux!(Yₜ, Y, p, y, volume_flux, interface, ᶜdyρ, ᶜuv)

Add the flux-form advection, deep-atmosphere metric terms, and face jump
penalty of the grid-mean vertical velocity, and the horizontal flux-form
advection and face jump penalty of each updraft vertical velocity, to `Yₜ`,
for `dg_fddg_vertical = full_flux`.
"""
function dg_fddg_w_flux!(Yₜ, Y, p, y, volume_flux, interface, ᶜdyρ, ᶜuv)
    FT = Spaces.undertype(axes(Y.c))
    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶜJ = ᶜlg.J
    ᶜWJ = ᶜlg.WJ
    ᶠJ = Fields.local_geometry_field(Y.f).J
    (; ᶠu³) = p.precomputed
    ᶜz = Fields.coordinate_field(axes(Y.c)).z
    ᶠz = Fields.coordinate_field(axes(Y.f)).z
    gradᵥ_c2f = Operators.GradientC2F(;
        bottom = Operators.SetGradient(Geometry.WVector(FT(1))),
        top = Operators.SetGradient(Geometry.WVector(FT(1))),
    )
    gradᵥ_f2c = Operators.GradientF2C()
    ᶠJv = (@. gradᵥ_c2f(ᶜz)).components.data.:1
    ᶜJv = (@. gradᵥ_f2c(ᶠz)).components.data.:1
    ᶠw = @. Y.f.u₃.components.data.:1 / ᶠJv
    ᶠρJ = @. ᶠinterp(Y.c.ρ * ᶜJ)
    ᶠG = dg_zero_boundary_faces!(@. ᶠρJ * ᶠu³.components.data.:1)
    ᶜρWJ = @. Y.c.ρ * ᶜWJ

    # face dissipation of w: ρ_f-weighted jump penalty at the shear speed
    # max(|{u_n}|, ε c), with ρ_f the dual density of the kinetic energy
    # ½ ρ_f w², so it is an exact kinetic-energy sink that conserves
    # momentum and moves no mass (the KPEP gravity pairing is unchanged); the
    # removed kinetic energy reappears as internal energy since E is fixed
    # (LMARS upwinds w in its horizontal advection instead)
    lmars = p.atmos.numerics.dg_interface_flux === Val(:lmars)
    ε = FT(p.atmos.numerics.dg_vi_shear_floor)
    ᶠρ_dual = @. ᶠρJ / ᶠJ
    ᶠuv = @. ᶠinterp(ᶜuv)
    ᶠc = @. ᶠinterp($(dg_sound_speed(Y, p)))
    # horizontal flux-form advection of the grid-mean and updraft face
    # vertical velocities by the grid-mean mass flux, with its face dissipation
    n = n_prognostic_mass_flux_subdomains(p.atmos.turbconv_model)
    ᶠws = (
        ᶠw,
        ntuple(j -> (@. Y.f.sgsʲs.:($$j).u₃.components.data.:1 / ᶠJv), n)...,
    )
    ẇ_hs = dg_w_horizontal_tendencies(volume_flux, interface, y, ᶜdyρ, ᶠws, ᶜρWJ)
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

    # the updrafts share the grid-mean horizontal velocity, so their w rides
    # the same horizontal transport and, in a deep atmosphere, the same
    # centripetal term +|uₕ|²/r. explicit_vertical_advection_tendency! drops
    # their vector-invariant ω¹² and ∇ᵥK terms (which carried it), as for the
    # grid mean; their vertical advection is in the EDMF column step.
    for j in 1:n
        ẇʲ = ẇ_hs[j + 1]
        deep && (@. ẇʲ += ᶠcentripetal)
        @. Yₜ.f.sgsʲs.:($$j).u₃ += Geometry.Covariant3Vector(ᶠJv * ẇʲ)
    end
    return nothing
end

"""
    dg_kpep_vertical_energy_correction!(Yₜ, Y, p, ᶜuv)

Add to `Yₜ.c.ρe_tot` the flux-form difference between the KPEP-consistent
vertical energy flux and the central `ᶠρ u³ ᶠinterp(e_tot) + u³ ᶠinterp(p)` of
`add_energy_transport!`, for `dg_volume_flux = kg_kpep`:

    ΔF = u³ [ (I(ρJ e_int) − I(ρJ) I(e_int)) / J_f + ᶠρ (|I(u_h)|² − I(|u_h|²)) ]
       = u³ [ ¼ ⟦ρJ⟧ ⟦e_int⟧ / J_f − ¼ ᶠρ |⟦u_h⟧|² ],

i.e. `I(ρ e_int)` in place of `ᶠρ I(e_int)` (pressure equilibrium) and the
nodal kinetic-energy flux `ᶠρ u³ ½ u_k⋅u_{k+1}` of `dg_fddg_vertical_flux!` in
place of `ᶠρ u³ I(½|u_h|²)`; the column is at fixed (lat, long), so the
horizontal velocity components share one basis along it. Applied explicitly so
the post-ARK rewind of the implicit stage energy transport
(`ᶠF̃ ᶠinterp(e_tot − Φ)`) is unchanged.
"""
function dg_kpep_vertical_energy_correction!(Yₜ, Y, p, ᶜuv)
    (; ᶠu³, ᶜK) = p.precomputed
    (; ᶜΦ) = p.core
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    ᶜρJ = @. Y.c.ρ * ᶜJ
    ᶜe_int = @. Y.c.ρe_tot / Y.c.ρ - ᶜK - ᶜΦ
    ᶜuE = ᶜuv.components.data.:1
    ᶜuN = ᶜuv.components.data.:2
    ᶠδ = @. (ᶠinterp(ᶜρJ * ᶜe_int) - ᶠinterp(ᶜρJ) * ᶠinterp(ᶜe_int)) / ᶠJ +
            ᶠinterp(ᶜρJ) / ᶠJ * (
                ᶠinterp(ᶜuE)^2 + ᶠinterp(ᶜuN)^2 - ᶠinterp(ᶜuE^2 + ᶜuN^2)
            )
    @. Yₜ.c.ρe_tot -= ᶜadvdivᵥ(ᶠu³ * ᶠδ)
    return nothing
end

"""
    dg_fddg_vertical_flux!(Yₜ, Y, p, (u1, u2, u3), (eE1, eE2, eE3), (eN1, eN2, eN3))

Add the flux-form vertical transport of the horizontal momentum to `Yₜ.c.uₕ`,
for `dg_fddg_vertical = full_flux`.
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
    # advection of u_c in velocity form; the own-side mass-flux correction
    # makes this the flux-form transport (d(ρu) − u dρ)/ρ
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

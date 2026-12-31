#####
##### Smagorinsky Lilly Diffusion
#####

import ClimaCore.Fields as Fields
import ClimaCore: Geometry

"""
    lilly_stratification_correction(Y, p, ᶜS_norm)

Return the factor `fb` by which stable stratification reduces the mixing length, as a lazy broadcast.

The factor depends on the gradient Richardson number `Ri = N² / |S|²`:

  - `fb = 1` for `Ri ≤ 0` (unstable or neutral),
  - `fb = (1 - Ri / Pr_t)^(1/4)` for `0 < Ri < Pr_t`,
  - `fb = 0` for `Ri ≥ Pr_t`, which switches the closure off.

The buoyancy frequency `N` is that of the virtual potential temperature.
Its gradient is the mean over the two faces of each cell (`ᶜmean_gradient`).

# Arguments

  - `Y`: The model state.
  - `p`: The simulation cache (`AtmosCache`).
  - `ᶜS_norm`: The strain rate norm `|S|` at cell centers [1/s].

The broadcast reads `p.scratch.ᶠtemp_scalar`.
Use it before another function overwrites this field.
"""
function lilly_stratification_correction(Y, p, ᶜS_norm)
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    (; ᶠtemp_scalar) = p.scratch
    grav = CAP.grav(p.params)
    Pr_t = CAP.Prandtl_number_0(CAP.turbconv_params(p.params))
    thermo_params = CAP.thermodynamics_params(p.params)
    FT = eltype(Pr_t)
    # Stratification correction
    ᶜθ_v = @. lazy(
        TD.virtual_pottemp(
            thermo_params,
            ᶜT,
            Y.c.ρ,
            ᶜq_tot_nonneg,
            ᶜq_liq,
            ᶜq_ice,
        ),
    )
    ᶠ∂θ_v∂z = @. ᶠtemp_scalar = w_component(Geometry.WVector(ᶠgradᵥ(ᶜθ_v)))
    ᶜ∂θ_v∂z = ᶜmean_gradient(ᶠ∂θ_v∂z)
    ᶜN² = @. lazy(grav / ᶜθ_v * ᶜ∂θ_v∂z)

    ᶜRi = @. lazy(ᶜN² / (ᶜS_norm^2 + eps(FT)))  # Ri = N² / |S|²
    ᶜfb = @. lazy(ifelse(ᶜRi ≤ 0, FT(1), sqrt(sqrt(max(0, 1 - ᶜRi / Pr_t)))))
end

"""
    set_smagorinsky_lilly_precomputed_quantities!(Y, p, model)

Compute the eddy viscosities and diffusivities of the Smagorinsky-Lilly closure and store them in `p.precomputed`.

The viscosity is `νₜ = L² |S|` and the diffusivity is `D = νₜ / Pr_t`.
The mixing length `L` and the strain rate norm `|S|` depend on the axes of `model`.

For `:UVW`, the horizontal and the vertical viscosity are the same:

  - `L = c_smag ∛(Δx Δy Δz) fb`,
  - `|S|` contains all components of the strain rate.

For the other axes, they differ:

  - horizontal: `L = c_smag Δx`, and `|S|` contains `S₁₁`, `S₂₂` and `S₁₂` (`strain_rate_norm`),
  - vertical: `L = c_smag Δz fb`, and `|S|` contains `S₃₃`, `S₁₃` and `S₂₃`
    (`vertical_strain_rate_norm_sqr`).

The factor `fb` reduces the length in stable stratification (`lilly_stratification_correction`).
It uses the same `|S|` as the vertical viscosity.

# Fields set in `p.precomputed`

  - `ᶜS`, `ᶠS`: strain rate tensor [1/s] at centers and faces
    (`compute_strain_rate_center_full!`, `compute_strain_rate_face_full!`).
  - `ᶜS_norm_h`, `ᶜS_norm_v`: strain rate norms of the horizontal and the vertical viscosity [1/s].
  - `ᶜνₜ_h`, `ᶜνₜ_v`: horizontal and vertical eddy viscosity [m²/s].
  - `ᶜD_h`, `ᶜD_v`: horizontal and vertical eddy diffusivity [m²/s].

# Arguments

  - `Y`: The model state.
  - `p`: The simulation cache (`AtmosCache`).
  - `model`: The `SmagorinskyLilly` model, or `nothing`, for which the function does nothing.

The tendencies that read these fields are `horizontal_smagorinsky_lilly_tendency!`,
`vertical_smagorinsky_lilly_explicit_tendency!`, and `step_vertical_diffusion_and_surface!`.
"""
function set_smagorinsky_lilly_precomputed_quantities!(Y, p, model)
    (; ᶜu, ᶜS, ᶠS, ᶜL_h, ᶜL_v, ᶜS_norm_h, ᶜS_norm_v, ᶜνₜ_h, ᶜνₜ_v, ᶜD_h, ᶜD_v) =
        p.precomputed
    # (materialized: the horizontal strain rate applies horizontal operators to it)
    ᶠu = p.scratch.ᶠtemp_CT123
    ᶠu .= compute_ᶠu(Y, p)
    c_smag = CAP.c_smag(p.params)

    # Precompute 3D strain rate tensor
    compute_strain_rate_center_full!(ᶜS, ᶜu, ᶠu, p.scratch.ᶠtemp_UVWxUVW)
    compute_strain_rate_face_full!(ᶠS, ᶜu, ᶠu)

    # filter scale
    h_space = Spaces.horizontal_space(axes(Y.c))
    Δx = Δy = Spaces.node_horizontal_length_scale(h_space)
    ᶜΔz = Fields.Δz_field(Y.c)

    # Strain rate norms
    if is_smagorinsky_UVW_coupled(model)
        ᶜS_norm_h .= strain_rate_norm(ᶜS)
        ᶜS_norm_v .= ᶜS_norm_h
    else
        ᶜS_norm_h .= strain_rate_norm(ᶜS, Geometry.UVAxis())
        @. ᶜS_norm_v = sqrt(vertical_strain_rate_norm_sqr(ᶜS))
    end

    # Mixing lengths
    ᶜfb = lilly_stratification_correction(Y, p, ᶜS_norm_v)
    if is_smagorinsky_UVW_coupled(model)
        ᶜL_h = ᶜL_v = @. lazy(c_smag * cbrt(Δx * Δy * ᶜΔz) * ᶜfb)
    else
        ᶜL_h = @. lazy(c_smag * Δx)
        ᶜL_v = @. lazy(c_smag * ᶜΔz * ᶜfb)
    end

    # Smagorinsky eddy viscosity
    @. ᶜνₜ_h = ᶜL_h^2 * ᶜS_norm_h
    @. ᶜνₜ_v = ᶜL_v^2 * ᶜS_norm_v

    # Turbulent diffusivity
    Pr_t = CAP.Prandtl_number_0(CAP.turbconv_params(p.params))
    @. ᶜD_h = ᶜνₜ_h / Pr_t
    @. ᶜD_v = ᶜνₜ_v / Pr_t

    nothing
end
set_smagorinsky_lilly_precomputed_quantities!(Y, p, ::Nothing) = nothing

"""
    smagorinsky_lilly_stress(ν_h, ν_v, S)

Return the SGS momentum flux tensor `τ` [m²/s²] for the strain rate `S` [1/s] and two viscosities [m²/s].

  - `S₁₁`, `S₂₂` and `S₁₂` are multiplied by `-2 ν_h`.
  - `S₁₃`, `S₂₃` and `S₃₃` are multiplied by `-2 ν_v`.

The tensor is symmetric.
The vertical flux of `u` therefore equals the horizontal flux of `w`.
"""
@inline function smagorinsky_lilly_stress(ν_h, ν_v, S)
    S_uv = Geometry.project(Geometry.UVAxis(), S, Geometry.UVAxis())
    S_h = Geometry.project(Geometry.UVWAxis(), S_uv, Geometry.UVWAxis())
    return -2 * (ν_h * S_h + ν_v * (S - S_h))
end

horizontal_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, ::Nothing) = nothing

"""
    horizontal_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, model)

Add the horizontal Smagorinsky-Lilly subgrid-scale flux divergences to `Yₜ`.

Momentum receives `-∇ₕ·(ρ τ)/ρ` with the SGS momentum flux tensor `τ` (`smagorinsky_lilly_stress`).
The horizontal fluxes of `w` in `τ` use the vertical viscosity `νₜ_v`.
With the axes `:UV`, which have no vertical fluxes, they use `νₜ_h`.
Total energy receives the divergence of the enthalpy flux
`-ρ D_h [c_p ∇ₕT + ∇ₕΦ + (h_v + Φ) ∇ₕq_tot + (h_l - h_v) ∇ₕq_liq + (h_i - h_v) ∇ₕq_ice]`,
where `c_p` is the heat capacity of the diffusing mixture
(`add_sensible_heat_diffusionₕ!`) and `q_liq` and `q_ice` include rain and snow; its
water terms are absent in dry configurations. Total water diffuses into `Yₜ.c.ρq_tot` and, for mass conservation,
`Yₜ.c.ρ`; each cloud and precipitation species diffuses down its own gradient
(`add_scalar_diffusionₕ!` with `precipitation = true`); and each passive grid-scale
tracer `χ` receives `+∇ₕ·(ρ D_h ∇ₕχ)`.

Reads `ᶜT` and the fields `ᶜS`, `ᶠS`, `ᶜνₜ_h`, `ᶜνₜ_v` and `ᶜD_h` from `p.precomputed`
(the latter set by `set_smagorinsky_lilly_precomputed_quantities!`).
Overwrites `ᶜtemp_UVWxUVW`, `ᶠtemp_UVWxUVW`, `ᶠtemp_scalar`, `ᶜtemp_scalar`
and `ᶜtemp_scalar_2` in `p.scratch`.

This tendency is always applied explicitly. It is a no-op unless the model's axes include
the horizontal directions (`is_smagorinsky_horizontal`); the `::Nothing` method is a
no-op. See also `vertical_smagorinsky_lilly_explicit_tendency!`.
"""
function horizontal_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, model::SmagorinskyLilly)
    is_smagorinsky_horizontal(model) || return nothing
    (; ᶜS, ᶠS, ᶜνₜ_h, ᶜνₜ_v, ᶜD_h) = p.precomputed
    (; ᶜtemp_UVWxUVW, ᶠtemp_UVWxUVW, ᶜtemp_scalar, ᶠtemp_scalar) = p.scratch
    ᶜρ = Y.c.ρ
    ᶠρ = @. ᶠtemp_scalar = ᶠinterp(ᶜρ)

    # Subgrid-scale momentum flux tensor
    ᶜν_w = is_smagorinsky_vertical(model) ? ᶜνₜ_v : ᶜνₜ_h  # viscosity of the fluxes of `w`
    # TODO: Lazify once we can mix lazy horizontal & vertical operations
    ᶜτ_smag = @. ᶜtemp_UVWxUVW = smagorinsky_lilly_stress(ᶜνₜ_h, ᶜν_w, ᶜS)
    ᶠτ_smag = @. ᶠtemp_UVWxUVW =
        smagorinsky_lilly_stress(ᶠinterp(ᶜνₜ_h), ᶠinterp(ᶜν_w), ᶠS)

    # Apply to tendencies
    ## Horizontal momentum tendency
    @. Yₜ.c.uₕ -= C12(wdivₕ(ᶜρ * ᶜτ_smag) / ᶜρ)
    ## Vertical momentum tendency
    @. Yₜ.f.u₃ -= C3(wdivₕ(ᶠρ * ᶠτ_smag) / ᶠρ)

    ## Energy, water (precipitation included), and passive tracers
    ᶜρD_h = @. lazy(ᶜρ * ᶜD_h)
    add_scalar_diffusionₕ!(
        Yₜ,
        Y,
        p,
        ᶜρD_h,
        ᶜtemp_scalar,
        p.scratch.ᶜtemp_scalar_2;
        precipitation = true,
    )
end

vertical_smagorinsky_lilly_explicit_tendency!(Yₜ, Y, p, t, ::Nothing) = nothing

"""
    vertical_smagorinsky_lilly_explicit_tendency!(Yₜ, Y, p, t, model)

Add the explicit part of the vertical Smagorinsky-Lilly momentum tendency to `Yₜ`.

This part is the remainder of `-∇ᵥ·(ρ τ)/ρ`, with `τ = -2 νₜ_v S`,
that the column physics does not solve implicitly.

Write the velocity gradient as `G = Gₕ + Gᵥ`, with `Gₕ` from horizontal and
`Gᵥ` from vertical derivatives, and let `Gᵥʷ` be the vertical gradient of the
velocity `(0, 0, w)`. The stress `-νₜ(G + Gᵀ)` splits into

  - `-νₜ (Gᵥ - Gᵥʷ)`, the vertical diffusion of the physical horizontal
    velocity, and `-2νₜ Gᵥʷ`, the vertical diffusion of `w`, both solved in
    `step_vertical_diffusion_and_surface!`, and
  - the remainder `X = -νₜ (Gₕ + Gₕᵀ + Gᵥᵀ - Gᵥʷ)`, applied here.

On flat coordinates the remainder is the cross term `∂_z(ρνₜ ∇ₕw)` in `uₕ`
and vanishes in `u₃`; over terrain it also includes the slope terms of
`∇ₕw` and of the contravariant vertical flux. `X` is formed on faces for
`uₕ` and on centers for `u₃`, so the explicit remainder and the implicit
column-physics step sum to the full vertical Smagorinsky-Lilly momentum
tendency. Reads `ᶜu` and `ᶜνₜ_v` from `p.precomputed`, evaluates the face
velocity `compute_ᶠu` into `ᶠtemp_CT123`, and overwrites `ᶜtemp_UVWxUVW`,
`ᶠtemp_UVWxUVW`, and `ᶠtemp_scalar` in `p.scratch`.

It is a no-op unless the model's axes include the vertical direction
(`is_smagorinsky_vertical`); the `::Nothing` method is a no-op.
"""
function vertical_smagorinsky_lilly_explicit_tendency!(
    Yₜ,
    Y,
    p,
    t,
    model::SmagorinskyLilly,
)
    is_smagorinsky_vertical(model) || return nothing
    (; ᶜu, ᶜνₜ_v) = p.precomputed
    (; ᶜtemp_UVWxUVW, ᶠtemp_UVWxUVW, ᶠtemp_scalar) = p.scratch
    ᶠu = p.scratch.ᶠtemp_CT123
    ᶠu .= compute_ᶠu(Y, p)
    ᶜρ = Y.c.ρ
    ᶠρ = @. ᶠtemp_scalar = ᶠinterp(ᶜρ)
    axis_uvw = (Geometry.UVWAxis(),)
    ∇bc = Operators.SetGradient(
        Geometry.outer(Geometry.WVector(0), UVW(0, 0, 0)),
    )
    ᶠgradᵥ_uvw = Operators.GradientC2F(bottom = ∇bc, top = ∇bc)

    # Horizontal momentum, from face stresses
    ᶠX = ᶠtemp_UVWxUVW
    @. ᶠX = Geometry.project(axis_uvw, gradₕ(UVW(ᶠu)))
    @. ᶠX =
        -1 * ᶠinterp(ᶜνₜ_v) *
        (
            ᶠX + adjoint(ᶠX) +
            adjoint(Geometry.project(axis_uvw, ᶠgradᵥ_uvw(UVW(ᶜu)))) -
            Geometry.project(axis_uvw, ᶠgradᵥ_uvw(UVW(Geometry.WVector(ᶜu))))
        )
    @. Yₜ.c.uₕ -= C12(ᶜdivᵥ(ᶠρ * ᶠX) / ᶜρ)

    # Vertical momentum, from center stresses
    ᶜX = ᶜtemp_UVWxUVW
    @. ᶜX = Geometry.project(axis_uvw, gradₕ(UVW(ᶜu)))
    @. ᶜX =
        -1 * ᶜνₜ_v *
        (
            ᶜX + adjoint(ᶜX) +
            adjoint(Geometry.project(axis_uvw, ᶜgradᵥ(UVW(ᶠu)))) -
            Geometry.project(axis_uvw, ᶜgradᵥ(UVW(Geometry.WVector(ᶠu))))
        )
    @. Yₜ.f.u₃ -= C3(ᶠdiffdivᵥ_u₃(ᶜρ * ᶜX) / ᶠρ)
    return nothing
end

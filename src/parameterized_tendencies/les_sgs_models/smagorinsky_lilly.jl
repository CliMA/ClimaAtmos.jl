#####
##### Smagorinsky Lilly Diffusion
#####

import ClimaCore.Fields as Fields
import ClimaCore: Geometry

"""
    lilly_stratification_correction(Y, p, ᶜS)

Return a lazy broadcast of the Lilly stratification correction factor
`fb = (1 - Ri/Pr_t)^(1/4)` for `0 < Ri < Pr_t`, and `fb = 1` for `Ri ≤ 0`, where
`Ri = N²/|S|²` is the Richardson number of the resolved strain [-], following Lilly (1962).

The buoyancy frequency `N²` is computed from the virtual potential temperature, and `|S|`
is the full strain rate norm `√(2 S:S)`. The vertical gradient of `θ_v` is materialized
into `p.scratch.ᶜtemp_scalar`, so the returned broadcast must be consumed before that
scratch field is reused.

# Arguments

  - `Y`: The model state.
  - `p`: The simulation cache (`AtmosCache`); reads `ᶜT`, `ᶜq_tot_nonneg`, `ᶜq_liq`, and
    `ᶜq_ice` from `p.precomputed`.
  - `ᶜS`: The cell-center strain rate tensor [1/s].

Called from `set_smagorinsky_lilly_precomputed_quantities!`.
"""
function lilly_stratification_correction(Y, p, ᶜS)
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    (; ᶜtemp_scalar) = p.scratch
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
    ᶜ∇ᵥθ = @. ᶜtemp_scalar = Geometry.WVector(ᶜgradᵥ(ᶠinterp(ᶜθ_v))).components.data.:1
    ᶜN² = @. lazy(grav / ᶜθ_v * ᶜ∇ᵥθ)
    ᶜS_norm = strain_rate_norm(ᶜS)

    ᶜRi = @. lazy(ᶜN² / (ᶜS_norm^2 + eps(FT)))  # Ri = N² / |S|²
    ᶜfb = @. lazy(ifelse(ᶜRi ≤ 0, FT(1), sqrt(sqrt(max(0, 1 - ᶜRi / Pr_t)))))
end

"""
    set_smagorinsky_lilly_precomputed_quantities!(Y, p, model)

Compute the Smagorinsky-Lilly quantities needed by the subgrid-scale diffusive tendencies
and store them in `p.precomputed`; return `nothing`.

The eddy viscosity is `νₜ = L² |S|` and the turbulent diffusivity is `D = νₜ / Pr_t`,
where `Pr_t` is the turbulent Prandtl number at neutral stratification. For `axes = :UVW`
a single isotropic mixing length `L = c_smag ∛(Δx Δy Δz) fb` is used; otherwise the
horizontal length is `c_smag Δx` and the vertical length is `c_smag Δz fb`, with `fb` the
Lilly stratification correction from `lilly_stratification_correction`.

Mutates the following fields of `p.precomputed`:

  - `ᶜS`, `ᶠS`: strain rate tensor on centers and faces [1/s], with face
    liftings on DG spaces.
  - `ᶜS_norm_h`, `ᶜS_norm_v`: horizontal and vertical strain rate norms on centers [1/s].
  - `ᶜνₜ_h`, `ᶜνₜ_v`: horizontal and vertical eddy viscosities on centers [m²/s].
  - `ᶜD_h`, `ᶜD_v`: horizontal and vertical eddy diffusivities on centers [m²/s].

The `::Nothing` method is a no-op for runs without a Smagorinsky-Lilly model.

# Arguments

  - `Y`: The model state.
  - `p`: The simulation cache (`AtmosCache`).
  - `model`: The `SmagorinskyLilly` model instance (or `nothing`).

See also `horizontal_smagorinsky_lilly_tendency!`,
`vertical_smagorinsky_lilly_explicit_tendency!`, and
`step_vertical_diffusion_and_surface!`, which read these quantities.
"""
function set_smagorinsky_lilly_precomputed_quantities!(Y, p, model)
    (; ᶜu, ᶜS, ᶠS, ᶜL_h, ᶜL_v, ᶜS_norm_h, ᶜS_norm_v, ᶜνₜ_h, ᶜνₜ_v, ᶜD_h, ᶜD_v) =
        p.precomputed
    # (materialized: the horizontal strain rate applies horizontal operators to it)
    ᶠu = p.scratch.ᶠtemp_CT123
    ᶠu .= compute_ᶠu(Y, p)
    c_smag = CAP.c_smag(p.params)

    # Precompute 3D strain rate tensor; on DG spaces its horizontal gradients
    # carry the face jumps of the velocity
    compute_strain_rate_center_full!(ᶜS, ᶜu, ᶠu)
    compute_strain_rate_face_full!(ᶠS, ᶜu, ᶠu)
    complete_dg_strain_rate!(ᶜS, ᶜu)
    complete_dg_strain_rate!(ᶠS, ᶠu)

    # filter scale
    h_space = Spaces.horizontal_space(axes(Y.c))
    Δx = Δy = Spaces.node_horizontal_length_scale(h_space)
    ᶜΔz = Fields.Δz_field(Y.c)
    ax_xy = is_smagorinsky_UVW_coupled(model) ? Geometry.UVWAxis() : Geometry.UVAxis()
    ax_z = is_smagorinsky_UVW_coupled(model) ? Geometry.UVWAxis() : Geometry.WAxis()

    ᶜfb = lilly_stratification_correction(Y, p, ᶜS)
    if is_smagorinsky_UVW_coupled(model)
        ᶜL_h = ᶜL_v = @. lazy(c_smag * cbrt(Δx * Δy * ᶜΔz) * ᶜfb)
    else
        ᶜL_h = @. lazy(c_smag * Δx)
        ᶜL_v = @. lazy(c_smag * ᶜΔz * ᶜfb)
    end

    # Cache strain rate norms for diagnostics
    ᶜS_norm_h .= strain_rate_norm(ᶜS, ax_xy)
    ᶜS_norm_v .= strain_rate_norm(ᶜS, ax_z)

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

horizontal_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, ::Nothing) = nothing

"""
    horizontal_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, model)

Add the horizontal Smagorinsky-Lilly subgrid-scale flux divergences to `Yₜ` in place;
return `nothing`.

Momentum receives `-∇ₕ·(ρ τ)/ρ` with the SGS momentum flux tensor `τ = -2 νₜ_h S`; total
energy receives the divergence of the enthalpy flux
`-ρ D_h [c_p ∇ₕT + ∇ₕΦ + (h_v + Φ) ∇ₕq_tot + (h_l - h_v) ∇ₕq_liq + (h_i - h_v) ∇ₕq_ice]`,
where `c_p` is the heat capacity of the diffusing mixture
(`add_sensible_heat_diffusionₕ!`) and `q_liq` and `q_ice` include rain and snow; its
water terms are absent in dry configurations. Total water diffuses into `Yₜ.c.ρq_tot` and, for mass conservation,
`Yₜ.c.ρ`; each cloud and precipitation species diffuses down its own gradient
(`add_scalar_diffusionₕ!` with `precipitation = true`); and each passive grid-scale
tracer `χ` receives `+∇ₕ·(ρ D_h ∇ₕχ)`. Reads `ᶜS`, `ᶠS`, `ᶜνₜ_h`,
`ᶜD_h`, and `ᶜT` from `p.precomputed` (set by
`set_smagorinsky_lilly_precomputed_quantities!`) and writes `p.scratch` scalar fields.

On DG spaces the fluxes are completed with interface terms.

This tendency is always applied explicitly. It is a no-op unless the model's axes include
the horizontal directions (`is_smagorinsky_horizontal`); the `::Nothing` method is a
no-op. See also `vertical_smagorinsky_lilly_explicit_tendency!`.
"""
function horizontal_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, model::SmagorinskyLilly)
    is_smagorinsky_horizontal(model) || return nothing
    (; ᶜS, ᶠS, ᶜνₜ_h, ᶜD_h) = p.precomputed
    (; ᶜtemp_UVWxUVW, ᶠtemp_UVWxUVW, ᶜtemp_scalar, ᶠtemp_scalar) = p.scratch
    ᶜρ = Y.c.ρ
    ᶠρ = @. ᶠtemp_scalar = ᶠinterp(ᶜρ)

    # Subgrid-scale momentum flux tensor, `τ = -2 νₜ ∘ S`
    ᶠνₜ_h = @. lazy(ᶠinterp(ᶜνₜ_h))
    ᶜτ_smag = @. ᶜtemp_UVWxUVW = -2 * ᶜνₜ_h * ᶜS  # TODO: Lazify once we can mix lazy horizontal & vertical operations
    ᶠτ_smag = @. ᶠtemp_UVWxUVW = -2 * ᶠνₜ_h * ᶠS

    # Apply to tendencies
    if is_dg_horizontal(axes(Y.c))
        dg_horizontal_stress_divergence!(Yₜ, Y, p, ᶜτ_smag, ᶠτ_smag, ᶠρ)
    else
        ## Horizontal momentum tendency
        @. Yₜ.c.uₕ -= C12(wdivₕ(ᶜρ * ᶜτ_smag) / ᶜρ)
        ## Vertical momentum tendency
        @. Yₜ.f.u₃ -= C3(wdivₕ(ᶠρ * ᶠτ_smag) / ᶠρ)
    end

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

Add the explicit remainder of the vertical Smagorinsky-Lilly momentum stress
`-∇ᵥ·(ρ τ)/ρ` (with `τ = -2 νₜ_v S`) that the column physics does not solve
implicitly; return `nothing`.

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
tendency. The `uₕ` stress has zero flux through the top and bottom faces
(surface momentum fluxes are separate). On DG spaces the horizontal velocity
gradients carry the face liftings (`complete_dg_strain_rate!`). Reads `ᶜu` and
`ᶜνₜ_v` from `p.precomputed`, evaluates the face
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
    τ₀ = Operators.SetValue(Geometry.outer(UVW(0, 0, 0), UVW(0, 0, 0)))
    ᶜdivᵥ_τ = Operators.DivergenceF2C(bottom = τ₀, top = τ₀)

    # Horizontal momentum, from face stresses
    ᶠX = ᶠtemp_UVWxUVW
    @. ᶠX = Geometry.project(axis_uvw, gradₕ(UVW(ᶠu)))
    complete_dg_strain_rate!(ᶠX, ᶠu)
    @. ᶠX =
        -1 * ᶠinterp(ᶜνₜ_v) *
        (
            ᶠX + adjoint(ᶠX) +
            adjoint(Geometry.project(axis_uvw, ᶠgradᵥ_uvw(UVW(ᶜu)))) -
            Geometry.project(axis_uvw, ᶠgradᵥ_uvw(UVW(Geometry.WVector(ᶜu))))
        )
    @. Yₜ.c.uₕ -= C12(ᶜdivᵥ_τ(ᶠρ * ᶠX) / ᶜρ)

    # Vertical momentum, from center stresses
    ᶜX = ᶜtemp_UVWxUVW
    @. ᶜX = Geometry.project(axis_uvw, gradₕ(UVW(ᶜu)))
    complete_dg_strain_rate!(ᶜX, ᶜu)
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

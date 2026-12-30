#####
##### Smagorinsky Lilly Diffusion
#####

import ClimaCore.Fields as Fields
import ClimaCore: Geometry

"""
    is_saturated_cloud(thermo_params, T, ρ, q_cloud, q_lcl, q_icl)

Return whether a cell contains cloud condensate and enough cloud water to be saturated, `q_cloud ≥ q_sat`.

# Arguments

  - `thermo_params`: Thermodynamic parameters.
  - `T`: Air temperature [K].
  - `ρ`: Air density [kg/m³].
  - `q_cloud`, `q_lcl`, `q_icl`: Specific humidities [kg/kg] of cloud water (vapor plus cloud condensate),
    of cloud liquid, and of cloud ice.
"""
@inline is_saturated_cloud(thermo_params, T, ρ, q_cloud, q_lcl, q_icl) =
    TD.has_condensate(thermo_params, q_lcl + q_icl) &
    (q_cloud >= TD.q_vap_saturation(thermo_params, T, ρ, q_lcl, q_icl))

"""
    set_lilly_N²!(ᶜN², Y, p, microphysics_model)

Compute the squared buoyancy frequency `N²` [1/s²] of the Lilly correction at cell centers.

It is the mean of the values at the two faces of each cell (`ᶜmean_gradient`):

  - At a face between two saturated cells (`is_saturated_cloud`),
    it includes the latent heat that a displaced parcel exchanges with its condensate.
    It is `blended_N²` for a cloud fraction of one.
  - At all other faces, it is that of unsaturated air, `g / θ_v ∂θ_v/∂z`.
    A `DryModel` has only such faces.

In moist models, the function reads the fields that `set_buoyancy_gradient_inputs!` sets for the same state.

It overwrites `p.scratch.ᶠtemp_scalar` and, in moist models, `p.scratch.ᶠtemp_scalar_2` and `p.scratch.ᶜtemp_scalar_3`.
"""
function set_lilly_N²!(ᶜN², Y, p, ::DryModel)
    (; ᶠtemp_scalar) = p.scratch
    grav = CAP.grav(p.params)
    ᶜθ_v = ᶜvirtual_pottemp(Y, p)
    ᶠ∂θ_v∂z = @. ᶠtemp_scalar = w_component(Geometry.WVector(ᶠgradᵥ(ᶜθ_v)))
    ᶜ∂θ_v∂z = ᶜmean_gradient(ᶠ∂θ_v∂z)
    @. ᶜN² = grav / ᶜθ_v * ᶜ∂θ_v∂z
    return nothing
end
function set_lilly_N²!(ᶜN², Y, p, microphysics_model::MoistMicrophysics)
    (; ᶜT, ᶜq_tot_nonneg, ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂q_cloud∂z) = p.precomputed
    (; ᶠtemp_scalar, ᶠtemp_scalar_2, ᶜtemp_scalar_3) = p.scratch
    grav = CAP.grav(p.params)
    thermo_params = CAP.thermodynamics_params(p.params)
    FT = eltype(p.params)

    ᶜq_lcl, ᶜq_icl = _grid_mean_cloud_condensate(Y, p, microphysics_model)
    ᶜq_precip = _grid_mean_precipitation(Y, p, microphysics_model)
    ᶜq_cloud = @. lazy(max(0, ᶜq_tot_nonneg - ᶜq_precip))
    ᶜsaturated = @. ᶜtemp_scalar_3 = ifelse(
        is_saturated_cloud(thermo_params, ᶜT, Y.c.ρ, ᶜq_cloud, ᶜq_lcl, ᶜq_icl),
        FT(1),
        FT(0),
    )
    # The mean of the two adjacent cells is one only if both are saturated
    ᶠsaturated = @. lazy(ᶠinterp(ᶜsaturated) == 1)

    # Each face contributes to one of the two terms of N², and zero to the other
    ᶜθ_v = ᶜvirtual_pottemp(Y, p)
    ᶠ∂θ_v∂z = @. ᶠtemp_scalar =
        ifelse(ᶠsaturated, FT(0), w_component(Geometry.WVector(ᶠgradᵥ(ᶜθ_v))))
    ᶠN²_saturated = @. ᶠtemp_scalar_2 = ifelse(
        ᶠsaturated,
        blended_N²(ᶠinterp(ᶜbg_coeffs), 1, ᶠ∂θli∂z, ᶠ∂q_cloud∂z),
        FT(0),
    )
    ᶜ∂θ_v∂z = ᶜmean_gradient(ᶠ∂θ_v∂z)
    ᶜN²_saturated = ᶜmean_gradient(ᶠN²_saturated)
    @. ᶜN² = grav / ᶜθ_v * ᶜ∂θ_v∂z + ᶜN²_saturated
    return nothing
end

"""
    ᶜvirtual_pottemp(Y, p)

Return the virtual potential temperature `θ_v` [K] at cell centers, as a lazy broadcast.
"""
function ᶜvirtual_pottemp(Y, p)
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    return @. lazy(
        TD.virtual_pottemp(thermo_params, ᶜT, Y.c.ρ, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice),
    )
end

"""
    lilly_stratification_correction(N², S_norm, Pr_t)

Return the factor `fb` by which stable stratification reduces the mixing length.

The factor depends on the gradient Richardson number `Ri = N² / |S|²`:

  - `fb = 1` for `Ri ≤ 0` (unstable or neutral),
  - `fb = (1 - Ri / Pr_t)^(1/4)` for `0 < Ri < Pr_t`,
  - `fb = 0` for `Ri ≥ Pr_t`, which switches the closure off.

# Arguments

  - `N²`: The squared buoyancy frequency [1/s²], from `set_lilly_N²!`.
  - `S_norm`: The strain rate norm `|S|` [1/s].
  - `Pr_t`: The neutral turbulent Prandtl number.
"""
@inline function lilly_stratification_correction(N², S_norm, Pr_t)
    Ri = N² / (S_norm^2 + eps(typeof(S_norm)))
    return ifelse(Ri ≤ 0, one(Ri), sqrt(sqrt(max(0, 1 - Ri / Pr_t))))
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
It uses the same `|S|` as the vertical viscosity, and `N²` of saturated air in cloud (`set_lilly_N²!`).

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
    Pr_t = CAP.Prandtl_number_0(CAP.turbconv_params(p.params))
    ᶜN² = p.scratch.ᶜtemp_scalar_4
    set_lilly_N²!(ᶜN², Y, p, p.atmos.microphysics_model)
    ᶜfb = @. lazy(lilly_stratification_correction(ᶜN², ᶜS_norm_v, Pr_t))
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

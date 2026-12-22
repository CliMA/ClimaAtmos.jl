#####
##### TKE-based eddy diffusion closures
#####

import StaticArrays as SA
import Thermodynamics.Parameters as TDP
import ClimaCore.Geometry as Geometry
import ClimaCore.Fields as Fields
import SurfaceFluxes.UniversalFunctions as UF

"""
    buoyancy_gradient_coefficients(thermo_params, T, ρ, q_tot, q_liq, q_ice)

Return the pointwise thermodynamic coefficients of the moist buoyancy-gradient
chain rule.

The buoyancy gradient is *linear* in the vertical gradients of the
prognostic state,

    ∂b/∂z = C_θ(state, cf) ∂θli/∂z + C_q(state, cf) ∂qt/∂z,

with the cloud-fraction blend also linear:
`C_θ = Cθ_unsat + cf ΔCθ`, `C_q = Cq_unsat + cf ΔCq`.

The coefficients contain all of the expensive pointwise thermodynamics
(saturation vapor pressure, latent heat, potential temperatures); evaluating
them once per state update and reusing them for the centered, one-sided, and
face-native gradient stencils — via `blended_N²` — avoids recomputing
that thermodynamics for every stencil.

# Arguments

  - `thermo_params`: Thermodynamic parameters.
  - `T`: Air temperature [K].
  - `ρ`: Air density [kg/m³].
  - `q_tot`, `q_liq`, `q_ice`: Total, liquid, and ice specific humidities
    [kg/kg].

# Returns

The `NamedTuple` `(; Cθ_unsat, ΔCθ, Cq_unsat, ΔCq)` of cloud-fraction-
independent coefficients: `∂b/∂θ_li` in unsaturated air [m/s²/K] with its
saturated increment `ΔCθ`, and `∂b/∂q_tot` in unsaturated air [m/s²] with its
saturated increment `ΔCq`.
"""
@inline function buoyancy_gradient_coefficients(
    thermo_params,
    T,
    ρ,
    q_tot,
    q_liq,
    q_ice,
)
    g = TDP.grav(thermo_params)
    Rv_over_Rd = TDP.Rv_over_Rd(thermo_params)
    R_v = TDP.R_v(thermo_params)

    ∂b∂θv = g / TD.virtual_pottemp(thermo_params, T, ρ, q_tot, q_liq, q_ice)

    lh = TD.latent_heat(thermo_params, T, q_liq, q_ice)
    cp_m = TD.cp_m(thermo_params, q_tot, q_liq, q_ice)
    q_sat = TD.q_vap_saturation(thermo_params, T, ρ, q_liq, q_ice)
    θ = TD.potential_temperature(thermo_params, T, ρ, q_tot, q_liq, q_ice)
    ∂b∂θli_unsat = ∂b∂θv * (1 + (Rv_over_Rd - 1) * q_tot)
    ∂b∂qt_unsat = ∂b∂θv * (Rv_over_Rd - 1) * θ
    ∂b∂θli_sat = (
        ∂b∂θv *
        (1 + Rv_over_Rd * (1 + lh / R_v / T) * q_sat - q_tot) /
        (1 + lh^2 / cp_m / R_v / T^2 * q_sat)
    )
    ∂b∂qt_sat = (lh / cp_m / T * ∂b∂θli_sat - ∂b∂θv) * θ

    return (;
        Cθ_unsat = ∂b∂θli_unsat,
        ΔCθ = ∂b∂θli_sat - ∂b∂θli_unsat,
        Cq_unsat = ∂b∂qt_unsat,
        ΔCq = ∂b∂qt_sat - ∂b∂qt_unsat,
    )
end

"""
    blended_N²(coeffs, cf, ∂θli∂z, ∂qt∂z)

Return the moist buoyancy gradient `N² = ∂b/∂z` [1/s²] from precomputed
chain-rule coefficients (`buoyancy_gradient_coefficients`), the local
cloud fraction `cf` [-], and the projected vertical gradients of `θ_li` [K/m]
and `q_tot` [1/m], for physical scalars:

    ∂b/∂z = (Cθ_unsat + cf ΔCθ) ∂θli/∂z + (Cq_unsat + cf ΔCq) ∂qt/∂z.
"""
@inline blended_N²(coeffs, cf, ∂θli∂z, ∂qt∂z) =
    (coeffs.Cθ_unsat + cf * coeffs.ΔCθ) * ∂θli∂z +
    (coeffs.Cq_unsat + cf * coeffs.ΔCq) * ∂qt∂z

"""
    dry_N²(coeffs, ∂θli∂z, ∂qt∂z)

Return the unsaturated (dry) buoyancy gradient `N²_dry = ∂b/∂z|_{cf=0}` [1/s²]
from precomputed chain-rule coefficients (`buoyancy_gradient_coefficients`) and
the projected vertical gradients of `θ_li` [K/m] and `q_tot` [1/m]:

    ∂b/∂z|_{cf=0} = Cθ_unsat ∂θli/∂z + Cq_unsat ∂qt/∂z.
"""
@inline dry_N²(coeffs, ∂θli∂z, ∂qt∂z) =
    coeffs.Cθ_unsat * ∂θli∂z + coeffs.Cq_unsat * ∂qt∂z

"""
    surface_flux_tke(turbconv_params, ρ_sfc, ustar, surface_local_geometry)

Return the surface flux of TKE as a `C3` vector for use in operator boundary
conditions.

The magnitude is `c_k ρ_sfc ustar³`, directed along the surface upward normal,
where `c_k` (`tke_surf_flux_coeff`) is a dimensionless coefficient. The `ustar³`
scaling makes the flux a shear-production input: the TKE generated at the
surface by unresolved roughness elements.

# Arguments

  - `turbconv_params`: Turbulence-convection parameters.
  - `ρ_sfc`: Air density at the surface [kg/m³]; currently the first
    cell-center density.
  - `ustar`: Friction velocity [m/s].
  - `surface_local_geometry`: `ClimaCore.Geometry.LocalGeometry` at the surface.

# Returns

A `ClimaCore.Geometry.C3` vector, the TKE flux normal to the surface
[kg/s³].
"""
function surface_flux_tke(
    turbconv_params,
    ρ_sfc,
    ustar,
    surface_local_geometry,
)

    c_k = CAP.tke_surf_flux_coeff(turbconv_params)
    # Determine the direction of the flux (normal to the surface)
    # c3_unit is a unit vector in the direction of the surface normal (e.g., C3(0,0,1) for a flat surface)
    c3_unit = C3(unit_basis_vector_data(C3, surface_local_geometry))
    return c_k * ρ_sfc * ustar^3 * c3_unit
end

# Local-TKE-independent inputs of `mixing_length_lopez_gomez_2020`: wall scale
# `l_W`, nondimensional TKE reference scale `e_scale = (l_inf / τ_ε)²`, stable
# buoyancy frequency `N_eff`, wall distance `l_z`, and combined wall/grid cap
# `l_cap = min(l_z, Δ_f)`.
@inline function _mixing_length_invariants(
    turbconv_params,
    sf_params,
    vkc,
    ustar,
    z,
    z_sfc,
    Δ_f,
    sfc_tke,
    N²_prod,
    obukhov_length,
    strain_rate_norm,
    Pr,
)
    FT = eltype(z)
    eps_FT = eps(FT)

    c_m = CAP.tke_ed_coeff(turbconv_params)
    c_d = tke_dissipation_coefficient(turbconv_params)
    c_tke = CAP.mixing_length_tke_coeff(turbconv_params)
    l_inf = CAP.mixing_length_tke_l_inf(turbconv_params)
    τ_ε_max = CAP.mixing_length_tke_tau_max(turbconv_params)

    # l_z: Geometric distance from the surface, non-negative even if z < z_sfc.
    l_z = max(z - z_sfc, FT(0))

    # l_W: Wall-constrained length scale matching Monin-Obukhov similarity in
    # the surface layer (`c_m √(e_sfc / u_*²)` denominator, Businger-Dyer φ_m).
    tke_sfc_safe = max(sfc_tke, eps_FT)
    ustar_sq_safe = max(ustar * ustar, eps_FT)
    l_W_denom_factor = sqrt(tke_sfc_safe / ustar_sq_safe)
    l_W_denom = max(c_m * l_W_denom_factor, eps_FT)
    l_W_base = vkc * l_z / l_W_denom

    obukhov_len_safe =
        obukhov_length < FT(0) ? min(obukhov_length, -eps_FT) : max(obukhov_length, eps_FT)
    zeta = l_z / obukhov_len_safe
    phi_m = UF.phi(sf_params.ufp, zeta, UF.MomentumTransport())
    l_W = max(l_W_base / max(phi_m, eps_FT), FT(0))

    # `a_pd = c_m·(2|S̃|² − N²/Pr)` is the shear+buoyancy production
    # coefficient; `τ_ε = min(τ_ε_max, c_tke·√(c_d/a_pd))` is the reference
    # eddy turnover time entering `l_TKE = l_inf · √x · (1+x)·exp(−x)` with
    # `x = TKE / e_scale`, `e_scale = (l_inf/τ_ε)²`.
    a_pd = c_m * (2 * strain_rate_norm - N²_prod / Pr)
    τ_ε = min(τ_ε_max, c_tke * sqrt(c_d / max(a_pd, eps_FT)))
    e_scale = max((l_inf / τ_ε)^2, floatmin(FT))

    N_eff_sq = max(N²_prod, FT(0))
    N_eff = ifelse(N_eff_sq > eps_FT, sqrt(N_eff_sq), FT(0))
    l_cap = min(l_z, Δ_f)
    return (; l_W, e_scale, N_eff, l_z, l_cap)
end

# Pointwise evaluation of `(; l_final, l_TKE, l_N)` at local `tke` from the
# invariants returned by `_mixing_length_invariants`.
@inline function _mixing_length_from_invariants(
    turbconv_params,
    scale_blending_method,
    inv_ml,
    tke,
)
    FT = typeof(inv_ml.l_z)
    eps_FT = eps(FT)
    c_b = CAP.static_stab_coeff(turbconv_params)
    l_inf = CAP.mixing_length_tke_l_inf(turbconv_params)

    # l_TKE: empirical mixing length `l_inf · √x · (1+x)·exp(−x)` (peaks at
    # `x = 1` with `(2/e)·l_inf`, reduces to `τ_ε √TKE` for small `x`).
    tke_pos = max(tke, FT(0))
    tke_nondim = tke_pos / inv_ml.e_scale
    l_TKE = l_inf * sqrt(tke_nondim) * (FT(1) + tke_nondim) * exp(-tke_nondim)

    # l_N: static-stability buoyancy length `√(c_b TKE) / N_eff`, capped by `l_z`.
    N_eff = inv_ml.N_eff
    l_z = inv_ml.l_z
    l_N = ifelse(
        (N_eff > FT(0)) & (tke_pos > eps_FT),
        min(sqrt(c_b * tke_pos) / max(N_eff, eps_FT), l_z),
        l_z,
    )
    l_N = max(l_N, FT(0))

    l_smin = blend_scales(
        scale_blending_method,
        SA.SVector(inv_ml.l_W, l_TKE, l_N),
        turbconv_params,
    )
    # Limit blended scale by wall distance and resolvability filter scale `Δ_f`,
    # leaving `l_final` unfloored above zero (flooring belongs in TKE dissipation).
    l_final = max(min(l_smin, inv_ml.l_cap), FT(0))
    return (; l_final, l_TKE, l_N)
end

"""
    mixing_length_lopez_gomez_2020(
        turbconv_params, sf_params, vkc, ustar, z, z_sfc, Δ_f, sfc_tke,
        N²_prod, tke, obukhov_length, strain_rate_norm, Pr,
        scale_blending_method,
    ) -> MixingLength

Compute the turbulent mixing length pointwise from a modified version of the
[Lopez2020](@cite) closure with an *empirical* TKE-scale form that unifies
the P = ε balance and the bounded amplitude limits.

Three physical scales are formed and blended by `blend_scales`:

  - `l_W`: wall scale `κ (z - z_sfc) ustar / (c_m √e_sfc φ_m(ζ))`, matching
    Monin-Obukhov similarity in the surface layer.
  - `l_TKE`: empirical scale `l_inf · √x · (1 + x) · exp(−x)` with
    `x = TKE / (l_inf / τ_ε)²` and reference eddy turnover time `τ_ε`. In the
    small-`x` limit this reduces to the Lopez-Gomez P = ε balance mixing length.
  - `l_N`: buoyancy-limited scale `√(c_b e) / N`, capped by the wall
    distance and used only where `N²_prod > 0`.

The blend is then limited by the wall distance and by the resolvability filter
scale `Δ_f`, and clamped to non-negative values.

The same closure is evaluated at cell centers (`ᶜmixing_length`) and at faces
(`set_face_diffusivities!`), with the corresponding inputs.

# Arguments

  - `turbconv_params`: Turbulence-convection parameters (`c_m`, `c_b`, `c_d`).
  - `sf_params`: Surface-flux parameters (Businger universal functions).
  - `vkc`: Von Kármán constant [-].
  - `ustar`: Friction velocity [m/s].
  - `z`: Height of the evaluation point [m].
  - `z_sfc`: Surface elevation [m].
  - `Δ_f`: Resolvability filter scale [m] that caps the mixing length (see
    `resolvability_filter_scale`; `Inf` where the grid imposes no scale,
    as in single columns).
  - `sfc_tke`: TKE near the surface (first cell center) [m²/s²].
  - `N²_prod`: Squared buoyancy frequency entering the production-dissipation
    balance for `l_TKE` and the buoyancy-limited length `l_N` [1/s²].
  - `tke`: Turbulent kinetic energy at the evaluation point [m²/s²].
  - `obukhov_length`: Surface Monin-Obukhov length [m].
  - `strain_rate_norm`: Squared norm of the vertical shear of the horizontal
    wind, `|∂uₕ/∂z|² / 2` (`vertical_shear_norm_sqr`) [1/s²].
  - `Pr`: Turbulent Prandtl number [-].
  - `scale_blending_method`: Blending method for the physical scales
    (`blend_scales`).

# Returns

A `MixingLength{FT}` holding the blended mixing length (`master`) and the
constituent scales `wall`, `tke`, `buoy`, and `l_grid`, all [m].
"""
function mixing_length_lopez_gomez_2020(
    turbconv_params,
    sf_params,
    vkc,
    ustar,
    z,
    z_sfc,
    Δ_f,
    sfc_tke,
    N²_prod,
    tke,
    obukhov_length,
    strain_rate_norm,
    Pr,
    scale_blending_method,
)
    inv_ml = _mixing_length_invariants(
        turbconv_params,
        sf_params,
        vkc,
        ustar,
        z,
        z_sfc,
        Δ_f,
        sfc_tke,
        N²_prod,
        obukhov_length,
        strain_rate_norm,
        Pr,
    )
    (; l_final, l_TKE, l_N) = _mixing_length_from_invariants(
        turbconv_params,
        scale_blending_method,
        inv_ml,
        tke,
    )
    return MixingLength(l_final, inv_ml.l_W, l_TKE, l_N, Δ_f)
end

"""
    set_buoyancy_gradient_inputs!(Y, p, thermo_params, store_θ_li)

Materialize, once per state update, everything the buoyancy-gradient stencils
share:

  - `p.precomputed.ᶜbg_coeffs`: the pointwise chain-rule coefficients of
    `buoyancy_gradient_coefficients` (all of the expensive
    saturation thermodynamics lives here);
  - `p.precomputed.ᶠ∂θli∂z`, `p.precomputed.ᶠ∂qt∂z`: exact two-point face
    gradients of `θ_li` and `q_tot`, projected to physical scalars. Readers
    evaluate the centered gradients from them (`ᶜVanLeer_gradient`).

The centered and face-native (`set_face_diffusivities!`) buoyancy gradients
then reduce to
`blended_N²` FMA broadcasts, which may be evaluated repeatedly (e.g.,
per cloud-fraction Picard iteration, where only `cf` changes) at negligible
cost. The coefficients depend on `(T, ρ, q)` but not on `cf`, so they are
fixed during the Picard iteration.

Mutates `p.precomputed`, and also writes `θ_li` to `p.scratch.ᶜtemp_scalar` if
`store_θ_li`; returns `nothing`.
"""
NVTX.@annotate function set_buoyancy_gradient_inputs!(Y, p, thermo_params, store_θ_li)
    (; ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z) = p.precomputed
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    ᶠlg = Fields.local_geometry_field(Y.f)
    DataLayouts.foreach_column(
        ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z, p.scratch.ᶜtemp_scalar,
        Y.c.ρ, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶠlg,
    ) do ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z, ᶜθ_li,
    ᶜρ, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶠlg
        (ᶜρ, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) =
            register_copy((ᶜρ, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice))
        @. ᶜbg_coeffs = buoyancy_gradient_coefficients(
            thermo_params, ᶜT, ᶜρ, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice,
        )
        # Materialize θ_li in a register field for `ᶠgradᵥ` (so the stencil
        # synchronizes across warps via shared memory) and store it to
        # `p.scratch.ᶜtemp_scalar` for horizontal gradient invariants.
        ᶜθ_li_reg = @. TD.liquid_ice_pottemp(
            thermo_params, ᶜT, ᶜρ, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice,
        )
        store_θ_li && @. ᶜθ_li = ᶜθ_li_reg
        @. ᶠ∂θli∂z = projected_c3_data(ᶠgradᵥ(ᶜθ_li_reg), ᶠlg)
        @. ᶠ∂qt∂z = projected_c3_data(ᶠgradᵥ(ᶜq_tot_nonneg), ᶠlg)
    end
    return nothing
end

"""
    ᶜVanLeer_gradient(ᶠ∂ψ∂z)

Return a lazy center field of the Van Leer-limited vertical gradient of a
center scalar field, in physical units, from its physical face gradient
`ᶠ∂ψ∂z`. At each center the two adjacent face gradients are combined using the
harmonic-mean limiter `2ab/(a+b)` (zero when they differ in sign).

For the bottom and top cells, the center gradient is taken from the adjacent
interior face gradient rather than blending the gradients at the two bounding
faces, since the boundary face gradients are imposed by the zero-gradient BC
and do not represent the physical slope.
"""
function ᶜVanLeer_gradient(ᶠ∂ψ∂z)
    nc = Spaces.nlevels(axes(ᶠ∂ψ∂z)) - 1
    # At the domain boundaries, `ᶠ∂ψ∂z` carries `ᶠgradᵥ`'s zero-gradient BC
    # (it is not the physical slope). Override via `SetValue` so the
    # bottom (top) center's bias returns the first (last) *interior* face
    # gradient; the limiter at that cell then reduces to that gradient.
    ᶜbias_below = Operators.BottomBiasedF2C(
        bottom = Operators.SetValue(
            Fields.level(ᶠ∂ψ∂z, 1 + Fields.half),
        ),
    )
    ᶜbias_above = Operators.TopBiasedF2C(
        top = Operators.SetValue(
            Fields.level(ᶠ∂ψ∂z, nc - Fields.half),
        ),
    )
    return @. lazy(harmonic_mean(ᶜbias_below(ᶠ∂ψ∂z), ᶜbias_above(ᶠ∂ψ∂z)))
end

"""
    ᶜbuoyancy_gradient(p)

Return a lazy center field of the moist buoyancy gradient `N²` [1/s²],
`blended_N²` of the precomputed chain-rule coefficients `ᶜbg_coeffs`, the
cloud fraction, and the centered gradients of `θ_li` and `q_tot`
(`ᶜVanLeer_gradient`). It is the centered counterpart of the face `ᶠbuoygrad`.
"""
function ᶜbuoyancy_gradient(p)
    (; ᶜbg_coeffs, ᶜcloud_fraction, ᶠ∂θli∂z, ᶠ∂qt∂z) = p.precomputed
    ᶜ∂θ∂z = ᶜVanLeer_gradient(ᶠ∂θli∂z)
    ᶜ∂q∂z = ᶜVanLeer_gradient(ᶠ∂qt∂z)
    return @. lazy(blended_N²(ᶜbg_coeffs, ᶜcloud_fraction, ᶜ∂θ∂z, ᶜ∂q∂z))
end

"""
    harmonic_mean(a, b)

Van Leer's harmonic-mean slope limiter: `2ab/(a+b)` when `a` and `b` share
a sign, else zero. Written as `2*a*(b/denom)` rather than `2*a*b/denom` so
that small-but-equal arguments at Float32 (e.g. humidity slopes on coarse
grids) do not underflow through the intermediate `a*b`.
"""
@inline function harmonic_mean(a, b)
    same_sign = ((a > zero(a)) & (b > zero(b))) |
                ((a < zero(a)) & (b < zero(b)))
    denom = ifelse(same_sign, a + b, one(a))
    return ifelse(same_sign, 2 * a * (b / denom), zero(a))
end

"""
    set_strain_rate_norm!(Y, p)

Fill `p.precomputed.ᶜstrain_rate_norm` with the squared norm of the vertical
shear of the horizontal wind, `|∂uₕ/∂z|² / 2` (`vertical_shear_norm_sqr`),
from the vertical-gradient strain rate of the face velocity
`ᶠinterp(uₕ) + u³`. This is the shear term of the TKE budget, `Ri`, `Pr_t`,
and the mixing lengths for both the EDMF and the grid-mean closures.

Reads `ᶠu³` from `p.precomputed`; returns `nothing`.
"""
function set_strain_rate_norm!(Y, p)
    (; ᶜstrain_rate_norm) = p.precomputed
    (; ᶠu³) = p.precomputed
    DataLayouts.foreach_column(
        ᶜstrain_rate_norm, Y.c.uₕ, ᶠu³,
    ) do ᶜstrain_rate_norm, ᶜuₕ, ᶠu³
        set_strain_rate_norm_column!(ᶜstrain_rate_norm, ᶜuₕ, ᶠu³)
        return nothing
    end
    return nothing
end

"""
    set_strain_rate_norm_column!(ᶜstrain_rate_norm, ᶜuₕ, ᶠu³)

Column body of `set_strain_rate_norm!`.
"""
@inline function set_strain_rate_norm_column!(ᶜstrain_rate_norm, ᶜuₕ, ᶠu³)
    ᶠu_col = @. lazy(C123(ᶠinterp(ᶜuₕ)) + C123(ᶠu³))
    ᶜstrain_rate_col = compute_strain_rate_center_vertical(ᶠu_col)
    @. ᶜstrain_rate_norm = vertical_shear_norm_sqr(ᶜstrain_rate_col)
    return nothing
end

"""
    set_face_diffusivities!(Y, p)

Fill the face-native turbulence pipeline: at the cell faces where the
diffusive fluxes live, this sets

  - `p.precomputed.ᶠbuoygrad`: the moist buoyancy gradient from the *exact*
    two-point face differences of `(θ_li, q_tot)` with the pointwise
    chain-rule coefficients interpolated to the face (see `blended_N²`);

  - `p.precomputed.ᶠK_h`, `p.precomputed.ᶠK_u`: eddy diffusivity/viscosity
    evaluated natively at the face from `ᶠbuoygrad`, the face turbulent
    Prandtl number, and the face mixing length (the same
    `mixing_length_lopez_gomez_2020` closure evaluated with face inputs).

No-op (fields remain at their previous values) unless
`p.atmos.turbconv_model isa AbstractEDMF`, which is also the condition under
which `Y.c.ρtke` is available. Mutates `p.precomputed.ᶠbuoygrad`, `ᶠK_h`,
and `ᶠK_u`; returns `nothing`. Then adds the interfacial entrainment
(`add_interface_entrainment_diffusivity!`) and the cloud-top-driven mixing
(`add_cloud_top_diffusivity!`) when they are on.

# Extended help

Pointwise face inputs (`κ = ᶠinterp(tke)`, strain, coefficients) use
arithmetic interpolation: it is the second-order-accurate choice in the
resolved limit.
"""
NVTX.@annotate function set_face_diffusivities!(Y, p)
    p.atmos.turbconv_model isa AbstractEDMF || return nothing
    (; ᶠbuoygrad, ᶠK_h, ᶠK_u) = p.precomputed
    (; ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z) = p.precomputed
    (; ᶜcloud_fraction, ᶜstrain_rate_norm) = p.precomputed
    (; ustar, obukhov_length) = p.precomputed.sfc_conditions
    (; params) = p
    turbconv_params = CAP.turbconv_params(params)
    sf_params = CAP.surface_fluxes_params(params)
    vkc = CAP.von_karman_const(params)
    scale_blending_method = p.atmos.edmfx_model.scale_blending_method

    FT = Spaces.undertype(axes(Y.c))
    zero_FT = FT(0)
    ᶠΔ_f = resolvability_filter_scale(axes(Y.f))
    ᶠz = Fields.coordinate_field(Y.f).z
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    ᶜtke = @. lazy(specific(Y.c.ρtke, Y.c.ρ))
    sfc_tke = Fields.level(ᶜtke, 1)
    # A tuple, since broadcasting wraps a bare `Val` in a heap-allocated `Ref` per column.
    val_master = (Val{:master}(),)

    DataLayouts.foreach_column(
        ᶠbuoygrad, ᶠK_h, ᶠK_u, ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z,
        ᶜcloud_fraction, ᶜstrain_rate_norm, ᶜtke, sfc_tke,
        ustar, obukhov_length, ᶠΔ_f, ᶠz, z_sfc,
    ) do ᶠbuoygrad, ᶠK_h, ᶠK_u, ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂qt∂z,
    ᶜcloud_fraction, ᶜstrain_rate_norm, ᶜtke, sfc_tke,
    ustar, obukhov_length, ᶠΔ_f, ᶠz, z_sfc
        @. ᶠbuoygrad = blended_N²(
            ᶠinterp(ᶜbg_coeffs),
            ᶠinterp(ᶜcloud_fraction),
            ᶠ∂θli∂z,
            ᶠ∂qt∂z,
        )
        ᶠκ = @. lazy(ᶠinterp(max(ᶜtke, zero_FT)))
        ᶠstrain = @. lazy(ᶠinterp(ᶜstrain_rate_norm))
        ᶠPr = @. lazy(turbulent_prandtl_number(turbconv_params, ᶠbuoygrad, ᶠstrain))
        ᶠml = @. lazy(
            mixing_length_lopez_gomez_2020(
                turbconv_params,
                sf_params,
                vkc,
                ustar,
                ᶠz,
                z_sfc,
                ᶠΔ_f,
                sfc_tke,
                ᶠbuoygrad,
                ᶠκ,
                obukhov_length,
                ᶠstrain,
                ᶠPr,
                scale_blending_method,
            ),
        )
        @. ᶠK_u = eddy_viscosity(
            turbconv_params,
            ᶠκ,
            get_mixing_length_field(ᶠml, val_master),
        )
        @. ᶠK_h = eddy_diffusivity(ᶠK_u, ᶠPr)
    end
    p.atmos.edmfx_model.interface_entrainment &&
        add_interface_entrainment_diffusivity!(Y, p)
    p.atmos.edmfx_model.cloud_top_mixing && add_cloud_top_diffusivity!(Y, p)
    return nothing
end

"""
    add_interface_entrainment_diffusivity!(Y, p)

Add the interfacial entrainment diffusivity `K_e` (`interface_entrainment_diffusivity`)
to `ᶠK_h` and `ᶠK_u` (`edmfx_interface_entrainment`), keeping it in `ᶠK_entr`.

The local closure collapses `K` on a face where an inversion caps the
turbulence below it and the grid does not resolve the buoyancy length
`√(c_b κ)/N`: the face TKE is large, but `N` is the whole jump divided by
`Δz`. `K_e = w_e Δz` restores a flux `w_e Δψ` across the face, with the
entrainment velocity `w_e = A √κ / max(Ri_b, 1)` of the eddies below it. It is
added before the cloud-top-driven mixing, so the TKE buoyancy terms carry its
sink `−K_e N²`, which bounds it by the TKE that drives it.
"""
function add_interface_entrainment_diffusivity!(Y, p)
    (; ᶠbuoygrad, ᶠK_h, ᶠK_u, ᶠK_entr, ᶜstrain_rate_norm) = p.precomputed
    (; ustar, obukhov_length) = p.precomputed.sfc_conditions
    (; params) = p
    turbconv_params = CAP.turbconv_params(params)
    sf_params = CAP.surface_fluxes_params(params)
    vkc = CAP.von_karman_const(params)
    c_b = CAP.static_stab_coeff(turbconv_params)
    A = CAP.edmfx_interface_entrainment_efficiency(turbconv_params)
    scale_blending_method = p.atmos.edmfx_model.scale_blending_method

    FT = Spaces.undertype(axes(Y.c))
    zero_FT = FT(0)
    ᶠΔz = Fields.Δz_field(axes(Y.f))
    ᶠΔ_f = resolvability_filter_scale(axes(Y.f))
    ᶠz = Fields.coordinate_field(Y.f).z
    z_sfc = Fields.level(ᶠz, Fields.half)
    ᶜtke = @. lazy(max(specific(Y.c.ρtke, Y.c.ρ), zero_FT))
    sfc_tke = Fields.level(ᶜtke, 1)
    ᶜface_below = Operators.BottomBiasedF2C()
    ᶠcenter_below = Operators.BottomBiasedC2F(; bottom = Operators.SetValue(zero_FT))
    ᶠcenter_above = Operators.TopBiasedC2F(; top = Operators.SetValue(zero_FT))
    # A tuple, since broadcasting wraps a bare `Val` in a heap-allocated `Ref` per column.
    val_energy_containing = (Val{:energy_containing}(),)

    ᶠκ = @. lazy(ᶠinterp(ᶜtke))
    ᶠstrain = @. lazy(ᶠinterp(ᶜstrain_rate_norm))
    ᶠPr = @. lazy(turbulent_prandtl_number(turbconv_params, ᶠbuoygrad, ᶠstrain))
    ᶠml = @. lazy(
        mixing_length_lopez_gomez_2020(
            turbconv_params, sf_params, vkc, ustar, ᶠz, z_sfc, ᶠΔ_f, sfc_tke,
            ᶠbuoygrad, ᶠκ, obukhov_length, ᶠstrain, ᶠPr, scale_blending_method,
        ),
    )
    # `N²` on the face below; on the lowest interior face, whose face below is
    # the surface, the face itself, which closes the gate there.
    ᶠN²_below = @. lazy(
        ifelse(
            ᶠcenter_below(ᶜface_below(ᶠz)) > z_sfc,
            ᶠcenter_below(ᶜface_below(ᶠbuoygrad)),
            ᶠbuoygrad,
        ),
    )
    @. ᶠK_entr = interface_entrainment_diffusivity(
        ᶠbuoygrad, ᶠN²_below, ᶠΔz, ᶠκ, ᶠcenter_below(ᶜtke), ᶠcenter_above(ᶜtke),
        get_mixing_length_field(ᶠml, val_energy_containing), c_b, A,
    )
    @. ᶠK_h += ᶠK_entr
    @. ᶠK_u += ᶠK_entr
    return nothing
end

"""
    interface_entrainment_diffusivity(N², N²_below, Δz, κ, κ_below, κ_above, ℓ_e, c_b, A)

Return the interfacial entrainment diffusivity [m²/s] on a face,

    K_e = g w_e Δz,   w_e = A √κ / max(Ri_b, 1),   Ri_b = ℓ_e Δb / κ,

with `Δb = (N² Δz)₊` the buoyancy jump across the face, `κ` the face TKE,
`ℓ_e` the energy-containing eddy scale, `A` the entrainment efficiency, and
the gate `g` of `interface_entrainment_gate`.

# Arguments

  - `N²`, `N²_below`: Buoyancy gradient on the face and on the face below [1/s²].
  - `Δz`: Face-adjacent grid spacing [m].
  - `κ`, `κ_below`, `κ_above`: TKE on the face and in the cells below and above it [m²/s²].
  - `ℓ_e`: Energy-containing eddy scale [m].
  - `c_b`: Static-stability mixing-length coefficient [-].
  - `A`: Entrainment efficiency [-].
"""
@inline function interface_entrainment_diffusivity(
    N², N²_below, Δz, κ, κ_below, κ_above, ℓ_e, c_b, A,
)
    FT = typeof(Δz)
    κ_safe = max(κ, eps(FT))
    Δb = max(N² * Δz, zero(FT))
    w_e = A * sqrt(κ_safe) / max(ℓ_e * Δb / κ_safe, one(FT))
    g = interface_entrainment_gate(N², N²_below, Δz, κ_safe, κ_below, κ_above, c_b)
    return g * w_e * Δz
end

"""
    interface_entrainment_gate(N², N²_below, Δz, κ, κ_below, κ_above, c_b)

Return the gate `g ∈ [0, 1]` of `interface_entrainment_diffusivity`,

    g = γ (d s)²,   γ = j / (N² + j),   j = Δb² / (c_b κ),
    d = (κ_below − κ_above)₊ / (κ_below + κ_above),
    s = (1 − r) / (1 + r),   r = clamp(N²_below / N², 0, 1).

`γ` is the part of the face stability the grid does not resolve: it goes to 1
where `Δz` exceeds the buoyancy length `√(c_b κ)/N` and to 0 as
`(Δz N)² / (c_b κ)` where it does not. `d`, the TKE drop across the face, is
small inside a turbulent layer, where TKE is about the same on both sides. `s`
is small where the stratification does not strengthen upward, as where the
TKE decays smoothly through a stable boundary layer. Both are 1 only where
the turbulence below stops at a stable face over a neutral or unstable one,
so `g ≈ 1` only at an unresolved inversion that caps the turbulence.
"""
@inline function interface_entrainment_gate(N², N²_below, Δz, κ, κ_below, κ_above, c_b)
    FT = typeof(Δz)
    Δb = max(N² * Δz, zero(FT))
    j = Δb^2 / (c_b * κ)
    # `j > 0` implies `N² > 0`, so the divisions below need no other guard.
    γ = ifelse(j > zero(j), j / (N² + j), zero(j))
    d = max(κ_below - κ_above, zero(FT)) / max(κ_below + κ_above, eps(FT))
    r = clamp(N²_below / max(N², eps(FT)), zero(FT), one(FT))
    s = (1 - r) / (1 + r)
    return γ * (d * s)^2
end

"""
    add_cloud_top_diffusivity!(Y, p)

Add the cloud-top-driven diffusivity of Lock et al. (2000) to `ᶠK_h`
(`edmfx_cloud_top_mixing`). The radiative cooling at the top of a liquid cloud
drives eddies that mix the cloud layer with the air below it, which keeps the
cloud coupled to the surface when the surface-driven drafts stall below it.

The mixing acts on scalars only: `ᶠK_u` is left unchanged, and the TKE
buoyancy terms use `ᶠK_h_tke`, a copy of `ᶠK_h` without it, since the TKE
closure does not represent these eddies. It needs `Y.c.ρq_lcl` and the net
upward radiative flux `p.radiation.ᶠradiation_flux`, and does nothing without
them. See `_cloud_top_diffusivity_column!` for the profile.
"""
function add_cloud_top_diffusivity!(Y, p)
    (; ᶠbuoygrad, ᶠK_h, ᶠK_h_tke, ᶜT) = p.precomputed
    @. ᶠK_h_tke = ᶠK_h
    (
        hasproperty(Y.c, :ρq_lcl) && hasproperty(p, :radiation) &&
        hasproperty(p.radiation, :ᶠradiation_flux)
    ) || return nothing
    FT = Spaces.undertype(axes(Y.c))
    params = p.params
    consts = (;
        c_b = FT(CAP.edmfx_cloud_top_parcel_coefficient(CAP.turbconv_params(params))),
        vkc = FT(CAP.von_karman_const(params)),
        grav = FT(CAP.grav(params)),
        cp_d = FT(CAP.cp_d(params)),
    )
    ᶠz = Fields.coordinate_field(Y.f).z
    ᶜz = Fields.coordinate_field(Y.c).z
    ᶠF = @. lazy(w_component(p.radiation.ᶠradiation_flux))
    ᶜq_lcl = @. lazy(specific(Y.c.ρq_lcl, Y.c.ρ))
    ᶜρT = @. lazy(Y.c.ρ * ᶜT)
    DataLayouts.foreach_column(
        ᶠK_h, ᶠbuoygrad, ᶠF, ᶜq_lcl, ᶜρT, ᶠz, ᶜz,
    ) do ᶠK_h, ᶠN², ᶠF, ᶜq_lcl, ᶜρT, ᶠz, ᶜz
        _cloud_top_diffusivity_column!(ᶠK_h, ᶠN², ᶠF, ᶜq_lcl, ᶜρT, ᶠz, ᶜz, consts)
    end
    return nothing
end

# Column passes of `_cloud_top_diffusivity_column!`. They are applied bottom-up
# (or top-down) in order, since they are not associative.

# Cells: (has cloud, bottom face of the lowest cloudy cell, top face of the
# lowest cloudy cell, top face of the highest cloudy cell, ρT in that cell).
struct _CloudLayerStep end
@inline function (::_CloudLayerStep)(acc, input)
    is_cloudy, z_bot, z_top, ρT = input
    is_cloudy > 0 || return acc
    found = acc[1] > 0
    return SA.SVector(
        one(z_bot), found ? acc[2] : z_bot, found ? acc[3] : z_top, z_top, ρT,
    )
end

# Faces: (largest `N²` from the top face of the lowest cloudy cell to cloud top,
# smallest `F` from cloud base to cloud top, `F` at cloud top, `F` on the face
# above it, whether that face was reached).
struct _CloudTopFluxStep{FT}
    z_cb_bot::FT
    z_cb_top::FT
    z_ct::FT
end
@inline function (step::_CloudTopFluxStep)(acc, input)
    z_f, N², F = input
    (; z_cb_bot, z_cb_top, z_ct) = step
    is_next = z_f > z_ct && acc[5] == 0
    return SA.SVector(
        z_cb_top <= z_f <= z_ct ? max(acc[1], N²) : acc[1],
        z_cb_bot <= z_f <= z_ct ? min(acc[2], F) : acc[2],
        z_f == z_ct ? F : acc[3],
        is_next ? F : acc[4],
        is_next ? one(z_f) : acc[5],
    )
end

# Faces: (inversion base, whether it was found, parcel start face, whether it
# was found, surface face, second face, number of faces passed).
struct _CloudTopLevelsStep{FT}
    z_cb_top::FT
    z_ct::FT
    N²_inv::FT
    F_half::FT
end
@inline function (step::_CloudTopLevelsStep)(acc, input)
    z_f, N², F = input
    (; z_cb_top, z_ct, N²_inv, F_half) = step
    o = one(z_f)
    is_inv = acc[2] == 0 && z_cb_top <= z_f <= z_ct && N² >= N²_inv
    is_start = z_f <= z_ct && F <= F_half
    return SA.SVector(
        is_inv ? z_f : acc[1],
        is_inv ? o : acc[2],
        is_start ? z_f : acc[3],
        is_start ? o : acc[4],
        acc[7] == 0 ? z_f : acc[5],
        acc[7] == 1 ? z_f : acc[6],
        acc[7] + o,
    )
end

# Faces, top-down: (`∫ N² dz` below the parcel start, the face where it reaches
# `b₀`, whether it did).
struct _ParcelDescentStep{FT}
    z_hi::FT
    z_inv::FT
    z_sfc::FT
    b₀::FT
end
@inline function (step::_ParcelDescentStep)(acc, input)
    z_f, N², Δz = input
    (; z_hi, z_inv, z_sfc, b₀) = step
    (acc[3] == 0 && z_sfc < z_f <= z_hi && z_f < z_inv) || return acc
    S = acc[1] + N² * Δz
    return S >= b₀ ? SA.SVector(S, z_f, one(z_f)) : SA.SVector(S, acc[2], acc[3])
end

# `(K³ + K_sc³)^{1/3}` with the Lock et al. (2000) profile
# `K_sc = 0.85 κ V z_ml x² √(1 - x)`, `x = (z - z_b) / z_ml`, over `z_b < z < z_inv`.
@inline function _add_cloud_top_K(K, z_f, z_b, z_inv, V, vkc)
    FT = typeof(K)
    z_b < z_f < z_inv || return K
    z_ml = z_inv - z_b
    x = (z_f - z_b) / z_ml
    K_sc = FT(0.85) * vkc * V * z_ml * x^2 * sqrt(1 - x)
    return cbrt(K^3 + K_sc^3)
end

# Adds the cloud-top-driven diffusivity to one column of `ᶠK_h`, in place:
#  - The cloud layer spans the cells with `q_lcl > 1e-5`. Its top `z_inv` is
#    the inversion base: the lowest face, from the top face of the lowest cloudy
#    cell to that of the highest, whose `N²` is at least a quarter of the largest
#    there. The profile vanishes at `z_inv`, so it does not mix into an inversion
#    spread over several faces, such as when the cell above the jump holds some
#    liquid.
#  - `ΔF` is the rise of the net upward radiative flux `F` from its minimum in
#    the cloud to cloud top, giving the buoyancy flux `B = g ΔF / (ρ c_p T)`
#    (at the highest cloudy cell) and the velocity scale `V = (B z_ml)^{1/3}`.
#  - A parcel with buoyancy deficit `b₀ = c_b (B z)^{2/3} / z`, with
#    `z = z_inv - z_sfc`, starts at the base of the radiatively cooled layer, the
#    highest face where `F` is at most `F_top - ΔF / 2`, below the stable
#    cloud-top interface that fine grids resolve. It sinks to the face `z_b`
#    where `∫ N² dz` reaches `b₀`, or to the surface. The blended (saturated or
#    unsaturated) `N²` accounts for evaporation as it descends.
#  - Over `z_b < z < z_inv`, with `z_ml = z_inv - z_b`, it combines `K_sc`
#    (`_add_cloud_top_K`) with `ᶠK_h` as `(K³ + K_sc³)^{1/3}`.
function _cloud_top_diffusivity_column!(ᶠK_h, ᶠN², ᶠF, ᶜq_lcl, ᶜρT, ᶠz, ᶜz, consts)
    (; c_b, vkc, grav, cp_d) = consts
    FT = typeof(c_b)
    z = zero(FT)
    o = one(FT)
    big = floatmax(FT)
    ᶜface_below = Operators.BottomBiasedF2C()
    ᶜface_above = Operators.TopBiasedF2C()
    ᶠcenter_below = Operators.BottomBiasedC2F(; bottom = Operators.SetValue(z))
    ᶠcenter_above = Operators.TopBiasedC2F(; top = Operators.SetValue(z))
    ᶜz_1 = Fields.level(ᶜz, 1)

    s_cloud = Operators.register_similar(ᶜz_1, SA.SVector{5, FT})
    ᶜcloud_input = @. lazy(
        SA.SVector(
            ifelse(ᶜq_lcl > FT(1e-5), o, z), ᶜface_below(ᶠz), ᶜface_above(ᶠz), ᶜρT,
        ),
    )
    Operators.column_reduce!(
        _CloudLayerStep(), s_cloud, ᶜcloud_input; init = SA.SVector(z, z, z, z, z),
    )
    (has_cloud, z_cb_bot, z_cb_top, z_ct, ρT) = @inbounds Fields.field_values(s_cloud)[]
    has_cloud > z || return nothing

    ᶠinput = @. lazy(SA.SVector(ᶠz, ᶠN², ᶠF))
    s_flux = Operators.register_similar(ᶜz_1, SA.SVector{5, FT})
    Operators.column_reduce!(
        _CloudTopFluxStep(z_cb_bot, z_cb_top, z_ct), s_flux, ᶠinput;
        init = SA.SVector(-big, big, -big, -big, z),
    )
    (N²_max, F_min, F_ct, F_above, _) = @inbounds Fields.field_values(s_flux)[]
    F_top = max(F_ct, F_above)
    ΔF = F_top - F_min
    (N²_max > z && ΔF > z && isfinite(ΔF)) || return nothing

    s_levels = Operators.register_similar(ᶜz_1, SA.SVector{7, FT})
    Operators.column_reduce!(
        _CloudTopLevelsStep(z_cb_top, z_ct, N²_max / 4, F_top - ΔF / 2),
        s_levels, ᶠinput; init = SA.SVector(z, z, z, z, z, z, z),
    )
    (z_inv, _, z_start, has_start, z_sfc, z_2, _) =
        @inbounds Fields.field_values(s_levels)[]
    z_hi = has_start > z ? z_start : z_2
    z_full = z_inv - z_sfc
    B = grav * ΔF / (ρT * cp_d)
    b₀ = c_b * cbrt(B * z_full)^2 / z_full

    s_descent = Operators.register_similar(ᶜz_1, SA.SVector{3, FT})
    ᶠdescent_input = @. lazy(
        SA.SVector(ᶠz, ᶠN², ᶠcenter_above(ᶜz) - ᶠcenter_below(ᶜz)),
    )
    Operators.column_reduce!(
        _ParcelDescentStep(z_hi, z_inv, z_sfc, b₀), s_descent, ᶠdescent_input;
        init = SA.SVector(z, z_sfc, z), reverse = true,
    )
    z_b = (@inbounds Fields.field_values(s_descent)[])[2]
    V = cbrt(B * (z_inv - z_b))
    @. ᶠK_h = _add_cloud_top_K(ᶠK_h, ᶠz, z_b, z_inv, V, vkc)
    return nothing
end

"""
    get_mixing_length_field(ml::MixingLength, ::Val{P})

Extract one length scale [m] from a `MixingLength`, selected by the `Val`
property tag `P` (GPU-safe field access without runtime symbol lookup).

Tags: `:master` (the blended scale), `:wall`, `:tke`, `:buoy`, `:l_grid`, and
`:energy_containing` (a derived scale, see the comment below).
"""
@inline get_mixing_length_field(ml::MixingLength, ::Val{:master}) = ml.master
@inline get_mixing_length_field(ml::MixingLength, ::Val{:wall}) = ml.wall
@inline get_mixing_length_field(ml::MixingLength, ::Val{:tke}) = ml.tke
@inline get_mixing_length_field(ml::MixingLength, ::Val{:buoy}) = ml.buoy
@inline get_mixing_length_field(ml::MixingLength, ::Val{:l_grid}) = ml.l_grid
# Energy-containing eddy scale of the interfacial entrainment: the wall and
# TKE-balance scales, which, unlike `l_N`, the interface does not suppress,
# bounded by the filter scale.
@inline function get_mixing_length_field(
    ml::MixingLength,
    ::Val{:energy_containing},
)
    ℓ_phys = ifelse(ml.tke > zero(ml.tke), min(ml.wall, ml.tke), ml.wall)
    return min(ℓ_phys, ml.l_grid)
end

"""
    ᶜmixing_length(Y, p, property::Val{P} = Val{:master}(); grid_scale)

Return a lazy cell-center field of the PROPHET (`EDMFX` in code) mixing length,
selected by `property` (`get_mixing_length_field`).

Evaluates `mixing_length_lopez_gomez_2020` with center inputs.
Only valid for `AbstractEDMF` configurations, which always carry `Y.c.ρtke`.

# Keyword Arguments

  - `grid_scale`: upper bound on the mixing length. By default, the
    resolvability filter scale `max(Δx_h, Δz)` (see
    `resolvability_filter_scale`).
"""
function ᶜmixing_length(
    Y, p, property::Val{P} = Val{:master}();
    grid_scale = resolvability_filter_scale(axes(Y.c)),
) where {P}
    (; params) = p
    (; ustar, obukhov_length) = p.precomputed.sfc_conditions
    # Centered buoyancy gradient feeds both `l_N` and Pr_t(Ri), and the TKE
    # production-dissipation balance for `l_TKE` (consistent with the actual
    # TKE budget).
    (; ᶜbuoygrad, ᶜstrain_rate_norm) = p.precomputed
    ᶜz = Fields.coordinate_field(Y.c).z
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    ᶜΔ_f = grid_scale

    # ᶜmixing_length is only evaluated for AbstractEDMF, which always carries
    # Y.c.ρtke.
    ᶜtke = @. lazy(specific(Y.c.ρtke, Y.c.ρ))
    sfc_tke = Fields.level(ᶜtke, 1)

    # Extract sub-parameters before the lazy broadcast to avoid capturing
    # the full ClimaAtmosParameters struct (~4 KiB) in GPU kernel parameters.
    turbconv_params = CAP.turbconv_params(params)
    sf_params = CAP.surface_fluxes_params(params)
    vkc = CAP.von_karman_const(params)

    ᶜprandtl_nvec =
        @. lazy(turbulent_prandtl_number(turbconv_params, ᶜbuoygrad, ᶜstrain_rate_norm))

    ᶜmixing_length_tuple = @. lazy(
        mixing_length_lopez_gomez_2020(
            turbconv_params,
            sf_params,
            vkc,
            ustar,
            ᶜz,
            z_sfc,
            ᶜΔ_f,
            sfc_tke,
            ᶜbuoygrad,
            ᶜtke,
            obukhov_length,
            ᶜstrain_rate_norm,
            ᶜprandtl_nvec,
            p.atmos.edmfx_model.scale_blending_method,
        ),
    )
    return @. lazy(get_mixing_length_field(ᶜmixing_length_tuple, property))
end

"""
    set_horizontal_diffusivities!(Y, p)

Compute and cache the horizontal eddy viscosity `ᶜK_u_h` and eddy diffusivity
`ᶜK_h_h` of the TKE-based closure, with the mixing length limited by the
horizontal node spacing, `l_h = min(l_phys, Δx_h)`.
"""
function set_horizontal_diffusivities!(Y, p)
    (; params) = p
    (; ᶜK_u_h, ᶜK_h_h, ᶜbuoygrad, ᶜstrain_rate_norm) = p.precomputed
    turbconv_params = CAP.turbconv_params(params)
    Δx_h = horizontal_filter_scale(axes(Y.c))
    ᶜl_h = ᶜmixing_length(Y, p; grid_scale = Δx_h)
    ᶜtke = @. lazy(specific(Y.c.ρtke, Y.c.ρ))
    ᶜprandtl_nvec =
        @. lazy(turbulent_prandtl_number(turbconv_params, ᶜbuoygrad, ᶜstrain_rate_norm))
    DataLayouts.foreach_column(
        ᶜK_u_h, ᶜK_h_h, ᶜtke, ᶜl_h, ᶜprandtl_nvec,
    ) do ᶜK_u_h, ᶜK_h_h, ᶜtke, ᶜl_h, ᶜprandtl_nvec
        @. ᶜK_u_h = eddy_viscosity(turbconv_params, ᶜtke, ᶜl_h)
        @. ᶜK_h_h = eddy_diffusivity(ᶜK_u_h, ᶜprandtl_nvec)
        return nothing
    end
    return nothing
end

"""
    h_eff(thermo_params, T, q_tot, q_liq, q_ice)

Return the mass-weighted specific enthalpy `h_eff` of the diffusing water,

    h_eff = (h_v q_v + h_l q_l + h_i q_i) / max(q_v + q_l + q_i, ε),

with the vapor `q_v = q_t - q_l - q_i` and every specific humidity clipped at
zero. Used by fourth-order enthalpy hyperdiffusion in `hyperdiffusion.jl`.
"""
@inline function h_eff(thermo_params, T, q_tot, q_liq, q_ice)
    FT = typeof(T)
    q_vap = max(FT(0), q_tot - q_liq - q_ice)
    q_liq_nonneg = max(FT(0), q_liq)
    q_ice_nonneg = max(FT(0), q_ice)
    return (
        TD.enthalpy_vapor(thermo_params, T) * q_vap +
        TD.enthalpy_liquid(thermo_params, T) * q_liq_nonneg +
        TD.enthalpy_ice(thermo_params, T) * q_ice_nonneg
    ) / max(q_vap + q_liq_nonneg + q_ice_nonneg, eps(FT))
end

"""
    ᶜh_vap_plus_Φ!(ᶜout, thermo_params, ᶜT, ᶜΦ)
    ᶜh_liq_minus_vap!(ᶜout, thermo_params, ᶜT)
    ᶜh_ice_minus_vap!(ᶜout, thermo_params, ᶜT)

Write a water-enthalpy coefficient of the diffusive enthalpy flux into the center
field `ᶜout` (or allocate a column register field when `ᶜout` is `nothing`) and
return it: the total specific enthalpy of vapor `h_v(T) + Φ`, or the phase
differences `h_l(T) - h_v(T) = -L_v(T)` and `h_i(T) - h_v(T) = -L_s(T)`.

These are the coefficients of `∇q_t`, `∇q_l`, and `∇q_i` in the flux
`F_h = -ρ K [c_p ∇T + ∇Φ + Σ_μ (h_μ + Φ) ∇q_μ]` once the vapor specific humidity is
eliminated with `q_v = q_t - q_l - q_i`. The phase differences carry the latent
enthalpy of condensate diffusing one way and vapor the other; they are invariant
under a Kirchhoff-consistent shift of the reference temperature.
"""
@inline ᶜh_vap_plus_Φ!(ᶜout, thermo_params, ᶜT, ᶜΦ) =
    @. ᶜout = TD.enthalpy_vapor(thermo_params, ᶜT) + ᶜΦ
@inline ᶜh_vap_plus_Φ!(::Nothing, thermo_params, ᶜT, ᶜΦ) =
    @. TD.enthalpy_vapor(thermo_params, ᶜT) + ᶜΦ
@inline ᶜh_liq_minus_vap!(ᶜout, thermo_params, ᶜT) =
    @. ᶜout =
        TD.enthalpy_liquid(thermo_params, ᶜT) -
        TD.enthalpy_vapor(thermo_params, ᶜT)
@inline ᶜh_liq_minus_vap!(::Nothing, thermo_params, ᶜT) =
    @. TD.enthalpy_liquid(thermo_params, ᶜT) -
       TD.enthalpy_vapor(thermo_params, ᶜT)
@inline ᶜh_ice_minus_vap!(ᶜout, thermo_params, ᶜT) =
    @. ᶜout =
        TD.enthalpy_ice(thermo_params, ᶜT) - TD.enthalpy_vapor(thermo_params, ᶜT)
@inline ᶜh_ice_minus_vap!(::Nothing, thermo_params, ᶜT) =
    @. TD.enthalpy_ice(thermo_params, ᶜT) - TD.enthalpy_vapor(thermo_params, ᶜT)

"""
    maybe_materialize!(ᶜscratch, ᶜχ)

Copy `ᶜχ` into `ᶜscratch` and return it, or return `ᶜχ` itself when `ᶜscratch`
is `nothing`. Subdomain values such as `ᶜspecific_env_value` are lazy expressions
too large to nest inside a gradient within GPU kernel parameter limits, so their
callers pass a scratch field.
"""
@inline maybe_materialize!(::Nothing, ᶜχ) = ᶜχ
@inline maybe_materialize!(ᶜscratch, ᶜχ::Fields.Field) = ᶜχ
@inline maybe_materialize!(::Nothing, ᶜχ::Fields.Field) = ᶜχ
@inline maybe_materialize!(ᶜscratch, ᶜχ) = @. ᶜscratch = ᶜχ

"""
    materialize_into!(ᶜout, ᶜχ)

Copy the lazy `ᶜχ` into the field `ᶜout` and return it, or, when `ᶜout` is
`nothing`, return `ᶜχ` materialized in the registers of a fused loop.
"""
@inline materialize_into!(::Nothing, ᶜχ) = Base.materialize(ᶜχ)
@inline materialize_into!(ᶜout, ᶜχ) = @. ᶜout = ᶜχ

"""
    ᶜcp_diffusing!(ᶜout, thermo_params, ᶜq_water)

Write the isobaric specific heat capacity of the diffusing mixture,

    c_p = (1 - q_t) c_pd + (q_t - q_l - q_i) c_pv + q_l c_pl + q_i c_pi,

into the center field `ᶜout` (or a column register field when `ᶜout` is
`nothing`) and return it, with `ᶜq_water = (q_t, q_l, q_i)` the specific
humidities of the diffusing water (`ᶜdiffusing_water_phases`, or their values in
a PROPHET subdomain). Mass that does not diffuse, rain and snow outside the LES
closures, counts at `c_pd`, which makes `c_p` the coefficient of `∇T` in the
gradient of the moist static energy that the PROPHET updrafts diffuse
(`updraft_diffusing_mse!`). In dry configurations (`ᶜq_water === nothing`),
`c_p = c_pd`.

`c_p` is the coefficient of `∇T` in the sensible-heat part of the diffusive
enthalpy flux (`add_sensible_heat_diffusionᵥ!`): turbulent eddies exchange
parcels of the diffusing mixture at fixed composition, and each parcel has the
heat capacity of that mixture.
"""
@inline function ᶜcp_diffusing!(ᶜout, thermo_params, ᶜq_water)
    ᶜq_tot, ᶜq_liq, ᶜq_ice = ᶜq_water
    @. ᶜout = TD.cp_m(thermo_params, ᶜq_tot, ᶜq_liq, ᶜq_ice)
    return ᶜout
end
@inline function ᶜcp_diffusing!(::Nothing, thermo_params, ᶜq_water)
    ᶜq_tot, ᶜq_liq, ᶜq_ice = ᶜq_water
    return @. TD.cp_m(thermo_params, ᶜq_tot, ᶜq_liq, ᶜq_ice)
end
@inline function ᶜcp_diffusing!(ᶜout, thermo_params, ::Nothing)
    cp_d = TD.Parameters.cp_d(thermo_params)
    @. ᶜout = cp_d
    return ᶜout
end
@inline ᶜcp_diffusing!(::Nothing, thermo_params, ::Nothing) =
    TD.Parameters.cp_d(thermo_params)

"""
    add_sensible_heat_diffusionᵥ!(
        ᶜρe_totₜ, ᶠw, ᶜT, ᶜq_water, thermo_params, ᶜΦ, ᶜscratch = nothing,
    )

Add to `ᶜρe_totₜ` the tendency `-∇·F` of the sensible-heat and geopotential
part of the vertical diffusive enthalpy flux,

    F = -ᶠw (c_p ∇T + ∇Φ),

with `c_p` the heat capacity of the diffusing mixture (`ᶜcp_diffusing!`,
evaluated at cell centers and interpolated to faces outside the gradient). `ᶠw`
is the face weight: `ρ K` for a grid-mean closure, or a subdomain weight.

Together with the water part of `add_water_enthalpy_diffusionᵥ!`, the flux is

    F_h = -ᶠw [c_p ∇T + ∇Φ + (h_v + Φ) ∇q_t + (h_l - h_v) ∇q_l + (h_i - h_v) ∇q_i]
        = -ᶠw [∇(h + Φ) + (h_d + Φ) ∇q_t],

the gradient of the moist static energy of the diffusing mixture plus the
enthalpy of the moist mass that the water flux adds. The flux vanishes in a
layer that is well mixed in `(h + Φ, q_t)`, so a moist adiabat, saturated or
unsaturated, is a fixed point of diffusion; and because `c_p` depends on the
reference temperature `T_0` only through `T`, the flux keeps the Kirchhoff
`T_0`-shift invariance of the energy equation. The Yatunin et al. (2026, Eq. 33)
form with `∇s_d = c_pd ∇T + ∇Φ` omits the heat capacity of the water, a flux
`(c_p - c_pd) ∇T` of about 1% of the sensible-heat flux, directed down the
temperature gradient in a moist-adiabatic layer.
"""
@inline function add_sensible_heat_diffusionᵥ!(
    ᶜρe_totₜ,
    ᶠw,
    ᶜT,
    ᶜq_water,
    thermo_params::TD.Parameters.ThermodynamicsParameters,
    ᶜΦ,
    ᶜscratch = nothing,
)
    if ᶜq_water === nothing
        cp_d = TD.Parameters.cp_d(thermo_params)
        @. ᶜρe_totₜ -= ᶜdiffdivᵥ(-(ᶠw * cp_d * ᶠgradᵥ(ᶜT)))
    else
        ᶜcp = ᶜcp_diffusing!(ᶜscratch, thermo_params, ᶜq_water)
        @. ᶜρe_totₜ -= ᶜdiffdivᵥ(-(ᶠw * ᶠinterp(ᶜcp) * ᶠgradᵥ(ᶜT)))
    end
    @. ᶜρe_totₜ -= ᶜdiffdivᵥ(-(ᶠw * ᶠgradᵥ(ᶜΦ)))
    return nothing
end

"""
    add_sensible_heat_diffusionₕ!(ᶜρe_totₜ, ᶜw, ᶜT, ᶜq_water, p, ᶜscratch)
    add_sensible_heat_diffusionₕ!(
        ᶜρe_totₜ, ᶜw, ᶜT, ᶜq_water, thermo_params, ᶜΦ, ᶜscratch = nothing,
    )

Horizontal counterpart of `add_sensible_heat_diffusionᵥ!`: add the weak
divergence `wdivₕ(ᶜw (c_p ∇ₕT + ∇ₕΦ))` to `ᶜρe_totₜ`, with the center weight
`ᶜw`. In a fused slab loop, `ᶜρe_totₜ` can be a register temporary (see the
slab form of `add_scalar_diffusionₕ!`).
"""
@inline function add_sensible_heat_diffusionₕ!(
    ᶜρe_totₜ,
    ᶜw,
    ᶜT,
    ᶜq_water,
    thermo_params::TD.Parameters.ThermodynamicsParameters,
    ᶜΦ,
    ᶜscratch = nothing,
)
    ᶜcp = ᶜcp_diffusing!(ᶜscratch, thermo_params, ᶜq_water)
    @. ᶜρe_totₜ += wdivₕ(ᶜw * ᶜcp * gradₕ(ᶜT))
    @. ᶜρe_totₜ += wdivₕ(ᶜw * gradₕ(ᶜΦ))
    return nothing
end
add_sensible_heat_diffusionₕ!(ᶜρe_totₜ, ᶜw, ᶜT, ᶜq_water, p, ᶜscratch) =
    add_sensible_heat_diffusionₕ!(
        ᶜρe_totₜ,
        ᶜw,
        ᶜT,
        ᶜq_water,
        CAP.thermodynamics_params(p.params),
        p.core.ᶜΦ,
        ᶜscratch,
    )

"""
    add_water_enthalpy_diffusionᵥ!(
        ᶜρe_totₜ, ᶠw, ᶜT, ᶜq_water, p, ᶜscratch; ᶜq_scratch = nothing,
    )
    add_water_enthalpy_diffusionᵥ!(
        ᶜρe_totₜ, ᶠw, ᶜT, ᶜq_water, thermo_params, ᶜΦ, ᶜscratch = nothing;
        ᶜq_scratch = nothing,
    )

Add the tendency `-∇·F` of the water part of the vertical diffusive enthalpy flux
of Yatunin et al. (2026, Eq. 33),

    F = -ᶠw [(h_v + Φ) ∇q_t + (h_l - h_v) ∇q_l + (h_i - h_v) ∇q_i],

to `ᶜρe_totₜ`. `ᶜq_water = (q_t, q_l, q_i)` are the specific humidities of the
diffusing total, liquid, and ice water (`ᶜdiffusing_water_phases`, or their
values in a PROPHET subdomain), and the coefficients are evaluated at the
temperature `ᶜT` at cell centers and interpolated to faces outside the gradient,
so that the flux factors into `Σ_μ (h_μ + Φ) F_qμ`. `ᶠw` is the face weight:
`ρ K` for a grid-mean closure, or a subdomain weight. `ᶜscratch` holds each
coefficient in turn, and `ᶜq_scratch` (see `maybe_materialize!`) each specific
humidity.
"""
@inline function add_water_enthalpy_diffusionᵥ!(
    ᶜρe_totₜ,
    ᶠw,
    ᶜT,
    ᶜq_water,
    thermo_params::TD.Parameters.ThermodynamicsParameters,
    ᶜΦ,
    ᶜscratch = nothing;
    ᶜq_scratch = nothing,
)
    ᶜq_tot, ᶜq_liq, ᶜq_ice = ᶜq_water
    ᶜh = ᶜh_vap_plus_Φ!(ᶜscratch, thermo_params, ᶜT, ᶜΦ)
    ᶜq = maybe_materialize!(ᶜq_scratch, ᶜq_tot)
    @. ᶜρe_totₜ -= ᶜdiffdivᵥ(-(ᶠw * ᶠinterp(ᶜh) * ᶠgradᵥ(ᶜq)))
    ᶜh = ᶜh_liq_minus_vap!(ᶜscratch, thermo_params, ᶜT)
    ᶜq = maybe_materialize!(ᶜq_scratch, ᶜq_liq)
    @. ᶜρe_totₜ -= ᶜdiffdivᵥ(-(ᶠw * ᶠinterp(ᶜh) * ᶠgradᵥ(ᶜq)))
    ᶜh = ᶜh_ice_minus_vap!(ᶜscratch, thermo_params, ᶜT)
    ᶜq = maybe_materialize!(ᶜq_scratch, ᶜq_ice)
    @. ᶜρe_totₜ -= ᶜdiffdivᵥ(-(ᶠw * ᶠinterp(ᶜh) * ᶠgradᵥ(ᶜq)))
    return nothing
end
add_water_enthalpy_diffusionᵥ!(
    ᶜρe_totₜ,
    ᶠw,
    ᶜT,
    ᶜq_water,
    p,
    ᶜscratch;
    ᶜq_scratch = nothing,
) = add_water_enthalpy_diffusionᵥ!(
    ᶜρe_totₜ,
    ᶠw,
    ᶜT,
    ᶜq_water,
    CAP.thermodynamics_params(p.params),
    p.core.ᶜΦ,
    ᶜscratch;
    ᶜq_scratch,
)

"""
    cloud_species_flux_blend(l_mix, tke, c_d, τ_μ)

Weight `λ_μ = τ_e / (τ_e + τ_μ)` of the equilibrium-implied part of the
turbulent flux of a suspended cloud species, with the eddy turnover time
`τ_e = tke / ε = l_mix / (c_d √tke)` of the TKE dissipation
`ε = c_d tke^{3/2} / l_mix` and the relaxation time `τ_μ` of the species
(`cloud_species_relaxation_time`). The Damköhler factor of the SGS variance
fidelity (`sgs_variance_fidelity`) uses the same relaxation times, blended by
the liquid-fraction ramp, and the same turnover rate with the
buoyancy-bounded mixing length and a 1 m floor; here, the master mixing
length enters unfloored.

A parcel that equilibrates fast relative to an eddy (`λ_μ → 1`) carries the
equilibrium condensate of its conserved variables; one that equilibrates slowly
(`λ_μ → 0`) carries its composition frozen, which is the down-gradient
self-diffusion of the species; a disabled process (`τ_μ = Inf`) gives the
latter for every TKE, the product `τ_μ √tke` being replaced by zero there so
that `tke = 0` yields no NaN. The limits `tke → 0` and `l_mix → 0` leave the
flux unaffected, since the eddy diffusivity of the TKE closure vanishes with
them.
"""
@inline function cloud_species_flux_blend(l_mix, tke, c_d, τ_μ)
    FT = typeof(l_mix)
    τ = FT(τ_μ)
    finite_τ = isfinite(τ)
    τ_c_d_sqrt_tke =
        ifelse(finite_τ, τ, zero(FT)) * FT(c_d) * sqrt(max(tke, zero(FT)))
    λ = l_mix / max(l_mix + τ_c_d_sqrt_tke, eps(FT))
    return ifelse(finite_τ, λ, zero(FT))
end

"""
    cloud_species_relaxation_time(
        cmp, thermo_params, T, ρ, q_tot, q_liq, q_ice, phase,
    )

Relaxation time `τ_μ` [s] of the suspended cloud species of `phase` at the
state `(T, ρ, q_tot, q_liq, q_ice)`: the timescale of the 1M
condensation–evaporation or deposition–sublimation process
(`CMNe.τ_vap_to_q_lcl`, `CMNe.τ_vap_to_q_icl`) with the process options and
parameters `cmp` of the microphysics, so that the blend weight of
`cloud_species_flux_blend` follows the configured ice-formation variant, a
constant timescale or one set by the ice number and the mean crystal radius,
and is `Inf` where the process is off. Rain and snow do not enter these
timescales and are passed as zero; the cloud species are clipped at zero as in
the microphysics.
"""
@inline function cloud_species_relaxation_time(
    cmp,
    thermo_params,
    T,
    ρ,
    q_tot,
    q_liq,
    q_ice,
    phase::TD.Phase,
)
    FT = typeof(T)
    micro = (;
        q_tot,
        q_lcl = max(q_liq, zero(FT)),
        q_icl = max(q_ice, zero(FT)),
        q_rai = zero(FT),
        q_sno = zero(FT),
    )
    thermo = (; ρ, T)
    processes = cmp.processes
    return phase isa TD.Liquid ?
           CMNe.τ_vap_to_q_lcl(
        processes.cloud_liquid_formation,
        cmp,
        thermo_params,
        micro,
        thermo,
    ) :
           CMNe.τ_vap_to_q_icl(
        processes.cloud_ice_formation,
        cmp,
        thermo_params,
        micro,
        thermo,
    )
end

"""
    equilibrium_condensate_sensitivities(
        thermo_params, T, ρ, q_tot, q_liq, q_ice, sigma_S, λ_eq, phase,
    )

Return `(c_qt, c_sl)`, the sensitivities of the SGS-mean equilibrium condensate
of `phase` (`TD.Liquid()` or `TD.Ice()`) to the diffusing conserved variables,

    c_qt = ∂q_μ/∂q_t |ₛₗ = C χ_μ / (1 + C γ),
    c_sl = ∂q_μ/∂s_l |_qt = -c_qt (∂q_sat/∂T) / c_p.

`C = Φ(λ_eq / σ_S)` is the cloudy fraction of the equilibrium condensate
`max(0, λ_eq + S′)`, `S′ ~ N(0, σ_S²)`, that the 1M node rule relaxes toward
(`_sgs_cell_step_1m`), with the multiplier `λ_eq` and width `σ_S` of
`ᶜsgs_moments` (`_compute_sgs_moments`). With the untruncated Gaussian target
(`sgs_displacement_truncation = Inf`, no curvature),
`λ_eq = μ_S = q_t - q_sat(T, ρ)` and `C` is the derivative of `E[max(0, S)]`
with respect to `μ_S`. Where the target is reshaped, by the truncated
displacement (`truncated_displacement_condensate`) or the curvature-aware
condensate (`sgs_variance_curvature`), `λ_eq` follows it and `C` stays the
cloudy fraction of the distribution the condensate relaxes toward;
`λ_eq = -Inf`, where the truncated target vanishes, gives `C = 0`. A width of
`ϵ_numerics` marks a closure without SGS spread (`GridMeanSGS`, or vanishing
variances), whose multiplier is clipped at zero; `C` is then the saturation
switch `λ_eq > 0`. `γ = (L / c_p) ∂q_sat/∂T` is the Clausius–Clapeyron coupling,
with the saturation specific humidity, its temperature derivative at the cell
density, and the latent heat `L` of the phase mixture of Thermodynamics, as in
the relaxation target and `σ_S`; at fixed pressure the derivative would be
larger by `1 / (1 - R_v T / L)`, 3–5%. `c_p` is the heat capacity of the
diffusing mixture; `χ_μ` is the phase share of the condensate, with the species
clipped at zero as in the microphysics; and
`s_l = c_p T + Φ - L_v q_l - L_s q_i` is the liquid–ice static energy. The
factor `1 / (1 + C γ)` is the latent-heat feedback: condensing `δq_c` warms
the cell mean by `L δq_c / c_p` and lowers `μ_S` by `γ δq_c`. With an SGS
width, `C → 0` makes the sensitivities vanish smoothly in clear air.
"""
@inline function equilibrium_condensate_sensitivities(
    thermo_params,
    T,
    ρ,
    q_tot,
    q_liq,
    q_ice,
    sigma_S,
    λ_eq,
    phase::TD.Phase,
)
    FT = typeof(T)
    σ_S = max(FT(sigma_S), ϵ_numerics(FT))
    C = ifelse(
        σ_S > ϵ_numerics(FT),
        normal_cdf(FT(λ_eq) / σ_S),
        FT(λ_eq > zero(λ_eq)),
    )
    # Clear-air fast exit (also avoids tenuous-air `∂q_vap_sat_∂T` overflow).
    C <= zero(FT) && return (zero(FT), zero(FT))
    cp = TD.cp_m(thermo_params, q_tot, q_liq, q_ice)
    ∂q_sat_∂T = TD.∂q_vap_sat_∂T(thermo_params, T, ρ)
    L = TD.latent_heat_mixed(
        thermo_params,
        T,
        TD.liquid_fraction_ramp(thermo_params, T),
    )
    γ = L / cp * ∂q_sat_∂T
    χ_liq = TD.liquid_fraction(
        thermo_params,
        T,
        max(q_liq, zero(FT)),
        max(q_ice, zero(FT)),
    )
    χ = ifelse(phase isa TD.Liquid, χ_liq, one(FT) - χ_liq)
    c_qt = C * χ / (one(FT) + C * γ)
    return (c_qt, -c_qt * ∂q_sat_∂T / cp)
end

"""
    ᶠliquid_ice_static_energy_flux!(
        ᶠF_sl, ᶠw, ᶜT, ᶜq_water, thermo_params, ᶜΦ, [ᶜscratch, ᶜq_scratch],
    )

Write the face flux of the liquid–ice static energy of the diffusing mixture,

    F_sl = -ᶠw [c_p ∇T + ∇Φ + (h_l - h_v) ∇q_l + (h_i - h_v) ∇q_i],

into `ᶠF_sl`, with the same terms and face interpolation as
`add_sensible_heat_diffusionᵥ!` and the condensate terms of
`add_water_enthalpy_diffusionᵥ!`, so that the diffusive energy flux is
`F_sl + (h_v + Φ) F_qt` to rounding. With `ᶠF_sl === nothing`, the flux is a
register temporary of a fused loop.
"""
@inline function ᶠliquid_ice_static_energy_flux!(
    ᶠF_sl,
    ᶠw,
    ᶜT,
    ᶜq_water,
    thermo_params::TD.Parameters.ThermodynamicsParameters,
    ᶜΦ,
    ᶜscratch = nothing,
    ᶜq_scratch = nothing,
)
    _, ᶜq_liq, ᶜq_ice = ᶜq_water
    ᶜcp = ᶜcp_diffusing!(ᶜscratch, thermo_params, ᶜq_water)
    ᶠF_sl = materialize_into!(
        ᶠF_sl,
        (@. lazy(-(ᶠw * (ᶠinterp(ᶜcp) * ᶠgradᵥ(ᶜT) + ᶠgradᵥ(ᶜΦ))))),
    )
    ᶜh = ᶜh_liq_minus_vap!(ᶜscratch, thermo_params, ᶜT)
    ᶜq = maybe_materialize!(ᶜq_scratch, ᶜq_liq)
    @. ᶠF_sl -= ᶠw * ᶠinterp(ᶜh) * ᶠgradᵥ(ᶜq)
    ᶜh = ᶜh_ice_minus_vap!(ᶜscratch, thermo_params, ᶜT)
    ᶜq = maybe_materialize!(ᶜq_scratch, ᶜq_ice)
    @. ᶠF_sl -= ᶠw * ᶠinterp(ᶜh) * ᶠgradᵥ(ᶜq)
    return ᶠF_sl
end

# The parameters of `add_cloud_species_diffusionᵥ!`. The Damköhler blend needs
# the condensation / sublimation timescale regardless of which stage integrates
# the process; pick whichever 1M mp carries the active formation. With
# `sgs_cloud_species_constant_timescales > 0`, the constant timescales of the
# phases replace the relaxation times of the processes.
cloud_species_blend_params(p) = (;
    thermo_params = CAP.thermodynamics_params(p.params),
    cmp = CAP.microphysics_1m_params(p.params),
    c_d = tke_dissipation_coefficient(CAP.turbconv_params(p.params)),
    constant_timescales = CAP.sgs_cloud_species_constant_timescales(p.params) > 0,
    τ_liquid = CAP.condensation_evaporation_timescale(p.params),
    τ_ice = CAP.sublimation_deposition_timescale(p.params),
)

"""
    add_cloud_species_diffusionᵥ!(
        ᶜρχₜ, ᶠw, ᶠF_qt, ᶠF_sl, ᶜT, ᶜq_water, ᶜsgs_moments, ᶜq_μ, phase,
        ᶜscratch, blend_params, ᶜl_mix, ᶜp, ᶜtke,
    )

Add the tendency `-∇·F_qμ` of the blended turbulent flux of the suspended
cloud species `q_μ` of `phase`,

    F_qμ = (1 - λ_μ) (-ᶠw ∇q_μ) + λ_μ (c_qt F_qt + c_sl F_sl),

to the extensive tendency `ᶜρχₜ`. `λ_μ` is `cloud_species_flux_blend` with
the mixing length, the TKE, and the relaxation time of the phase: that of the
1M process at the cell state (`cloud_species_relaxation_time`) or, with
`sgs_cloud_species_constant_timescales > 0`, the constant
`condensation_evaporation_timescale` or `sublimation_deposition_timescale`;
`(c_qt, c_sl)` are
`equilibrium_condensate_sensitivities` with the width and equilibrium
multiplier of `ᶜsgs_moments`, and `ᶠF_qt`, `ᶠF_sl` are the face fluxes
of the diffusing total water and liquid–ice static energy with the same weight
`ᶠw`. The coefficients are evaluated at cell centers and interpolated to the
faces outside the gradients. `ᶜscratch` is a tuple of three center scalar
fields, or `nothing` in a fused loop, where the blend weight and the
sensitivities are register temporaries. `blend_params` are the
`cloud_species_blend_params`, `ᶜl_mix` the mixing length, `ᶜp` the pressure,
and `ᶜtke` the specific TKE.

The energy flux is not rebuilt from `F_qμ`: a parcel conserves `(s_l, q_t)` in
transit whether or not its condensate equilibrates, so `F_sl + (h_v + Φ) F_qt`
is the energy flux for every `λ_μ`, and a layer well mixed in `(s_l, q_t)`
remains a fixed point of diffusion; with `λ_μ = 1` the species flux vanishes
there as well. The equilibrium part is not proportional to `∇q_μ`, so it obeys
no maximum principle in `q_μ`; transient negative values are bounded by
`Δt ∇·F_qμ` and handled by the existing limiters.

Only the diffusive flux blends. The flux is the condensate that eddies exchange
between cells over the turnover time `τ_e`, during which a displaced parcel
relaxes toward the equilibrium of its conserved variables, so the composition
it delivers is the blend. The prognostic `q_μ` and its other tendencies
(advection, sedimentation, the microphysics sources) describe condensate at
rest in the cell, which the microphysics already relaxes toward equilibrium at
the rate `1/τ_μ`; a blended value of `q_μ` itself would apply that relaxation
twice.
"""
@inline function add_cloud_species_diffusionᵥ!(
    ᶜρχₜ,
    ᶠw,
    ᶠF_qt,
    ᶠF_sl,
    ᶜT,
    ᶜq_water,
    ᶜsgs_moments,
    ᶜq_μ,
    phase::TD.Phase,
    ᶜscratch,
    blend_params,
    ᶜl_mix,
    ᶜp,
    ᶜtke,
)
    (; thermo_params, cmp, c_d, constant_timescales, τ_liquid, τ_ice) = blend_params
    (ᶜλ_out, ᶜc_qt_out, ᶜc_sl_out) = something(ᶜscratch, (nothing, nothing, nothing))
    # In a fused loop, values that several expressions read are evaluated once.
    fused = isnothing(ᶜscratch)
    ᶜq_tot, ᶜq_liq, ᶜq_ice = ᶜq_water
    ᶜρ_air_lazy =
        @. lazy(TD.air_density(thermo_params, ᶜT, ᶜp, ᶜq_tot, ᶜq_liq, ᶜq_ice))
    ᶜρ_air = fused ? Base.materialize(ᶜρ_air_lazy) : ᶜρ_air_lazy
    # The relaxation time of the species is that of the 1M process at the cell
    # state or, with `sgs_cloud_species_constant_timescales > 0`, the constant
    # timescale of the phase.
    τ_phase = phase isa TD.Liquid ? τ_liquid : τ_ice
    ᶜλ = if constant_timescales || isnothing(cmp)
        materialize_into!(
            ᶜλ_out,
            (@. lazy(cloud_species_flux_blend(ᶜl_mix, ᶜtke, c_d, τ_phase))),
        )
    else
        materialize_into!(
            ᶜλ_out,
            (@. lazy(
                cloud_species_flux_blend(
                    ᶜl_mix,
                    ᶜtke,
                    c_d,
                    cloud_species_relaxation_time(
                        cmp,
                        thermo_params,
                        ᶜT,
                        ᶜρ_air,
                        ᶜq_tot,
                        ᶜq_liq,
                        ᶜq_ice,
                        phase,
                    ),
                ),
            )),
        )
    end
    ᶜsensitivities_lazy = @. lazy(
        equilibrium_condensate_sensitivities(
            thermo_params,
            ᶜT,
            ᶜρ_air,
            ᶜq_tot,
            ᶜq_liq,
            ᶜq_ice,
            ᶜsgs_moments.sigma_S,
            ᶜsgs_moments.λ_eq,
            phase,
        ),
    )
    ᶜsensitivities =
        fused ? Base.materialize(ᶜsensitivities_lazy) : ᶜsensitivities_lazy
    ᶜc_qt = materialize_into!(ᶜc_qt_out, (@. lazy(first(ᶜsensitivities))))
    ᶜc_sl = materialize_into!(ᶜc_sl_out, (@. lazy(last(ᶜsensitivities))))
    @. ᶜρχₜ -= ᶜdiffdivᵥ(
        -((1 - ᶠinterp(ᶜλ)) * ᶠw * ᶠgradᵥ(ᶜq_μ)) +
        ᶠinterp(ᶜλ) * (ᶠinterp(ᶜc_qt) * ᶠF_qt + ᶠinterp(ᶜc_sl) * ᶠF_sl),
    )
    return nothing
end

"""
    blended_cloud_species_flux(Y, p)

Whether cloud liquid and ice take the blended flux of
`add_cloud_species_diffusionᵥ!`: the 1-moment non-equilibrium microphysics
(number concentrations, which diffuse down their own gradients, are not
prognostic), prognostic TKE with the mixing length `ᶜl_mix` for the eddy
turnover time, and the SGS moments of the saturation excess (`ᶜsgs_moments`)
for the cloudy fraction. Otherwise the species diffuse down their own
gradients.
"""
blended_cloud_species_flux(Y, p) =
    p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
    MatrixFields.has_field(Y, @name(c.ρtke)) &&
    hasproperty(p.precomputed, :ᶜl_mix) &&
    hasproperty(p.precomputed, :ᶜsgs_moments)

"""
    cloud_species_phase(χ_name)

Return `TD.Liquid()` for the cloud liquid name, `TD.Ice()` for the cloud ice
name, and `nothing` for every other species.
"""
cloud_species_phase(::typeof(@name(q_lcl))) = TD.Liquid()
cloud_species_phase(::typeof(@name(q_icl))) = TD.Ice()
cloud_species_phase(_) = nothing

"""
    add_water_enthalpy_diffusionₕ!(
        ᶜρe_totₜ, ᶜw, ᶜT, ᶜq_water, p, ᶜscratch; ᶜq_scratch = nothing,
    )
    add_water_enthalpy_diffusionₕ!(
        ᶜρe_totₜ, ᶜw, ᶜT, ᶜq_water, thermo_params, ᶜΦ, ᶜscratch = nothing;
        ᶜq_scratch = nothing,
    )

Horizontal counterpart of `add_water_enthalpy_diffusionᵥ!`: add the weak
divergence `wdivₕ(ᶜw [(h_v + Φ) ∇ₕq_t + (h_l - h_v) ∇ₕq_l + (h_i - h_v) ∇ₕq_i])`
to `ᶜρe_totₜ`, with the center weight `ᶜw`. In a fused slab loop, `ᶜρe_totₜ`
can be a register temporary (see the slab form of `add_scalar_diffusionₕ!`).
"""
add_water_enthalpy_diffusionₕ!(
    ᶜρe_totₜ,
    ᶜw,
    ᶜT,
    ᶜq_water,
    p,
    ᶜscratch;
    ᶜq_scratch = nothing,
) = add_water_enthalpy_diffusionₕ!(
    ᶜρe_totₜ,
    ᶜw,
    ᶜT,
    ᶜq_water,
    CAP.thermodynamics_params(p.params),
    p.core.ᶜΦ,
    ᶜscratch;
    ᶜq_scratch,
)
@inline function add_water_enthalpy_diffusionₕ!(
    ᶜρe_totₜ,
    ᶜw,
    ᶜT,
    ᶜq_water,
    thermo_params::TD.Parameters.ThermodynamicsParameters,
    ᶜΦ,
    ᶜscratch = nothing;
    ᶜq_scratch = nothing,
)
    ᶜq_tot, ᶜq_liq, ᶜq_ice = ᶜq_water
    ᶜh = ᶜh_vap_plus_Φ!(ᶜscratch, thermo_params, ᶜT, ᶜΦ)
    ᶜq = maybe_materialize!(ᶜq_scratch, ᶜq_tot)
    @. ᶜρe_totₜ += wdivₕ(ᶜw * ᶜh * gradₕ(ᶜq))
    ᶜh = ᶜh_liq_minus_vap!(ᶜscratch, thermo_params, ᶜT)
    ᶜq = maybe_materialize!(ᶜq_scratch, ᶜq_liq)
    @. ᶜρe_totₜ += wdivₕ(ᶜw * ᶜh * gradₕ(ᶜq))
    ᶜh = ᶜh_ice_minus_vap!(ᶜscratch, thermo_params, ᶜT)
    ᶜq = maybe_materialize!(ᶜq_scratch, ᶜq_ice)
    @. ᶜρe_totₜ += wdivₕ(ᶜw * ᶜh * gradₕ(ᶜq))
    return nothing
end

"""
    diffused_water_species(precipitation)

Return the `(χ_name, ρχ_name)` pairs of the microphysics species that diffuse
down their own gradients: `suspended_cloud_species`, followed by
`precipitation_species` when `precipitation` is `true`.
"""
diffused_water_species(precipitation) =
    precipitation ? (suspended_cloud_species..., precipitation_species...) :
    suspended_cloud_species

"""
    self_diffused_tracer_names(Y, precipitation)

Return the names (relative to `Y.c`) of the grid-scale tracers that diffuse
down their own gradients: the species of `diffused_water_species(precipitation)`
in `Y`, followed by the passive tracers (`passive_gs_tracer_names`).
"""
self_diffused_tracer_names(Y, precipitation) = (
    unrolled_map(
        last,
        unrolled_filter(diffused_water_species(precipitation)) do (_, ρχ_name)
            MatrixFields.has_field(Y.c, ρχ_name)
        end,
    )...,
    passive_gs_tracer_names(Y)...,
)

"""
    add_blended_cloud_species_diffusionᵥ!(Yₜ, Y, p, ᶠρK; precipitation = false)

Add the blended flux of `add_cloud_species_diffusionᵥ!` with the face coefficient
`ᶠρK` to the tendencies of cloud liquid and ice in one loop over columns. Called
from `amd_tendency!` when `blended_cloud_species_flux` holds.
"""
add_blended_cloud_species_diffusionᵥ!(Yₜ, Y, p, ᶠρK; precipitation = false) =
    add_blended_cloud_species_diffusionᵥ!(Yₜ, Y, p, ᶠρK, Val(precipitation))

# The loop is specialized on whether precipitation diffuses, which fixes the names of the
# diffusing species.
function add_blended_cloud_species_diffusionᵥ!(
    Yₜ,
    Y,
    p,
    ᶠρK,
    precipitation_val::Val{precipitation},
) where {precipitation}
    (; microphysics_model) = p.atmos
    (; ᶜT, ᶜq_liq, ᶜq_ice, ᶜl_mix, ᶜp, ᶜsgs_moments) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    blend_params = cloud_species_blend_params(p)
    cloud_names = unrolled_filter(
        ((χ_name, ρχ_name),) ->
            !isnothing(cloud_species_phase(χ_name)) &&
            MatrixFields.has_field(Y.c, ρχ_name),
        diffused_water_species(precipitation),
    )
    DataLayouts.foreach_column(
        Yₜ.c, Y.c, ᶠρK, ᶜT, ᶜq_liq, ᶜq_ice, p.core.ᶜΦ, ᶜl_mix, ᶜp, ᶜsgs_moments,
    ) do Yₜc, Yc, ᶠρK, ᶜT, ᶜq_liq, ᶜq_ice, ᶜΦ, ᶜl_mix, ᶜp, ᶜsgs_moments
        ᶜT = register_copy(ᶜT)
        ᶜq_water = unrolled_map(
            register_copy,
            diffusing_water_phases(
                Yc, ᶜq_liq, ᶜq_ice, microphysics_model, precipitation_val,
            ),
        )
        ᶜq_tot = ᶜq_water[1]
        ᶠF_qt = @. -(ᶠρK * ᶠgradᵥ(ᶜq_tot))
        ᶠF_sl = ᶠliquid_ice_static_energy_flux!(
            nothing, ᶠρK, ᶜT, ᶜq_water, thermo_params, ᶜΦ,
        )
        ᶜtke = @. lazy(specific(Yc.ρtke, Yc.ρ))
        MatrixFields.unrolled_foreach(cloud_names) do (χ_name, ρχ_name)
            @inline
            ᶜρχ = MatrixFields.get_field(Yc, ρχ_name)
            ᶜρχₜ = MatrixFields.get_field(Yₜc, ρχ_name)
            ᶜq_μ = @. lazy(specific(ᶜρχ, Yc.ρ))
            add_cloud_species_diffusionᵥ!(
                ᶜρχₜ, ᶠρK, ᶠF_qt, ᶠF_sl, ᶜT, ᶜq_water, ᶜsgs_moments, ᶜq_μ,
                cloud_species_phase(χ_name), nothing, blend_params, ᶜl_mix, ᶜp,
                ᶜtke,
            )
        end
    end
    return nothing
end

"""
    add_moisture_diffusionₕ!(
        Yₜ, Y, p, ᶜρD, ᶜscratch, ᶜscratch_2; precipitation = false,
    )

Add the horizontal diffusion of water with the center coefficient `ᶜρD` and the
weak divergence `wdivₕ` to `Yₜ`; return `nothing`.

The diffusing total water `q_t` of `ᶜdiffusing_water_phases` enters
`Yₜ.c.ρq_tot` and, as moist-air mass, `Yₜ.c.ρ`; `Yₜ.c.ρe_tot` receives the
water-enthalpy flux of `add_water_enthalpy_diffusionₕ!`; and each prognostic
microphysics species of `diffused_water_species(precipitation)` diffuses down
its own gradient with the same `ᶜρD`. No-op in dry configurations.
"""
function add_moisture_diffusionₕ!(
    Yₜ,
    Y,
    p,
    ᶜρD,
    ᶜscratch,
    ᶜscratch_2;
    precipitation = false,
)
    p.atmos.microphysics_model isa DryModel && return nothing
    (; ᶜT) = p.precomputed
    ᶜρ = Y.c.ρ
    ᶜq_water = ᶜdiffusing_water_phases(Y, p; precipitation)
    ᶜq_tot = ᶜq_water[1]
    ᶜρq_totₜ = ᶜscratch_2
    @. ᶜρq_totₜ = wdivₕ(ᶜρD * gradₕ(ᶜq_tot))
    @. Yₜ.c.ρq_tot += ᶜρq_totₜ
    @. Yₜ.c.ρ += ᶜρq_totₜ
    add_water_enthalpy_diffusionₕ!(Yₜ.c.ρe_tot, ᶜρD, ᶜT, ᶜq_water, p, ᶜscratch)
    MatrixFields.unrolled_foreach(
        diffused_water_species(precipitation),
    ) do (_, ρχ_name)
        MatrixFields.has_field(Y.c, ρχ_name) || return
        ᶜρχ = MatrixFields.get_field(Y.c, ρχ_name)
        ᶜρχₜ = MatrixFields.get_field(Yₜ.c, ρχ_name)
        @. ᶜρχₜ += wdivₕ(ᶜρD * gradₕ(specific(ᶜρχ, ᶜρ)))
    end
    return nothing
end

"""
    add_scalar_diffusionₕ!(Yₜ, Y, p, ᶜρD, ᶜscratch, ᶜscratch_2; precipitation = false)
    add_scalar_diffusionₕ!(ᶜYₜ, ᶜY, ᶜρD, ᶜT, ᶜΦ, ᶜq_water, thermo_params, ρχ_names)

Add the horizontal diffusion of every grid-mean scalar with the center
coefficient `ᶜρD` and the weak divergence `wdivₕ` to `Yₜ`; return `nothing`.
This covers the sensible-heat and geopotential flux
(`add_sensible_heat_diffusionₕ!`) in every configuration, water and its enthalpy
(`add_moisture_diffusionₕ!`) in moist ones, and each passive grid-scale tracer
down its own gradient. `precipitation` selects whether rain, snow, and rain
number diffuse (`ᶜdiffusing_water_phases`).

The second form adds the same tendencies in a fused slab loop, to the slab `ᶜYₜ`
of `Yₜ.c` from the slab `ᶜY` of `Y.c`, with `ᶜq_water` the slab of
`ᶜdiffusing_water_phases` (`nothing` in dry configurations) and `ρχ_names` the
tracers that diffuse down their own gradients (`self_diffused_tracer_names`).
Every tendency stays a register temporary until all of them are computed, since
a store to global memory between two reads of a metric term makes the GPU
compiler read the term again.
"""
function add_scalar_diffusionₕ!(
    Yₜ,
    Y,
    p,
    ᶜρD,
    ᶜscratch,
    ᶜscratch_2;
    precipitation = false,
)
    (; ᶜT) = p.precomputed
    ᶜρ = Y.c.ρ
    add_sensible_heat_diffusionₕ!(
        Yₜ.c.ρe_tot,
        ᶜρD,
        ᶜT,
        ᶜdiffusing_water_phases(Y, p; precipitation),
        p,
        ᶜscratch,
    )
    add_moisture_diffusionₕ!(Yₜ, Y, p, ᶜρD, ᶜscratch, ᶜscratch_2; precipitation)
    foreach_gs_tracer(Yₜ, Y) do ᶜρχₜ, ᶜρχ, ρχ_name
        ρχ_name in microphysics_tracer_names(Y) && return
        @. ᶜρχₜ += wdivₕ(ᶜρD * gradₕ(specific(ᶜρχ, ᶜρ)))
    end
    return nothing
end
@inline function add_scalar_diffusionₕ!(
    ᶜYₜ,
    ᶜY,
    ᶜρD,
    ᶜT,
    ᶜΦ,
    ᶜq_water,
    thermo_params::TD.Parameters.ThermodynamicsParameters,
    ρχ_names,
)
    ᶜT = register_copy(ᶜT)
    ᶜΦ = register_copy(ᶜΦ)
    ᶜq_water = isnothing(ᶜq_water) ? nothing : unrolled_map(register_copy, ᶜq_water)
    ᶜρe_totₜ = register_copy(ᶜYₜ.ρe_tot)
    add_sensible_heat_diffusionₕ!(ᶜρe_totₜ, ᶜρD, ᶜT, ᶜq_water, thermo_params, ᶜΦ)
    isnothing(ᶜq_water) || add_water_enthalpy_diffusionₕ!(
        ᶜρe_totₜ,
        ᶜρD,
        ᶜT,
        ᶜq_water,
        thermo_params,
        ᶜΦ,
    )
    ᶜρq_totₜ = isnothing(ᶜq_water) ? nothing : diffusion_divₕ(ᶜρD, ᶜq_water[1])
    ᶜρχₜs = unrolled_map(ρχ_names) do ρχ_name
        @inline
        ᶜρχ = MatrixFields.get_field(ᶜY, ρχ_name)
        ᶜχ = @. specific(ᶜρχ, ᶜY.ρ)
        diffusion_divₕ(ᶜρD, ᶜχ)
    end
    @. ᶜYₜ.ρe_tot = ᶜρe_totₜ
    if !isnothing(ᶜρq_totₜ)
        @. ᶜYₜ.ρq_tot += ᶜρq_totₜ
        @. ᶜYₜ.ρ += ᶜρq_totₜ
    end
    unrolled_foreach(ρχ_names, ᶜρχₜs) do ρχ_name, ᶜρχₜ_diffusion
        @inline
        ᶜρχₜ = MatrixFields.get_field(ᶜYₜ, ρχ_name)
        @. ᶜρχₜ += ᶜρχₜ_diffusion
    end
    return nothing
end

# The weak divergence of the horizontal diffusive flux of `ᶜχ` with the weight `ᶜw`.
@inline diffusion_divₕ(ᶜw, ᶜχ) = @. wdivₕ(ᶜw * gradₕ(ᶜχ))

"""
    ᶜdiffusing_water_phases(Y, p; precipitation = false)

Return the lazy specific humidities `(q_t, q_l, q_i)` of the total, liquid, and
ice water that second-order turbulent diffusion transports, the vapor being the
remainder `q_t - q_l - q_i`.

With a non-equilibrium scheme, these are `(q_tot - q_rai - q_sno, q_lcl, q_icl)`,
since rain and snow sediment rather than follow the turbulent flow at the scales
of the boundary-layer and PROPHET closures; the same tuple weights the
fourth-order hyperdiffusive water enthalpy (`h_eff`). With `precipitation = true`, used by
the LES closures, whose subgrid eddies carry falling precipitation as well, they
are `(q_tot, q_lcl + q_rai, q_icl + q_sno)`. With an equilibrium scheme, they
are `q_tot` and the diagnostic `ᶜq_liq` and `ᶜq_ice` in either case. In dry
configurations, returns `nothing`.
"""
function ᶜdiffusing_water_phases(Y, p; precipitation = false)
    p.atmos.microphysics_model isa DryModel && return nothing
    (; ᶜq_liq, ᶜq_ice) = p.precomputed
    return diffusing_water_phases(
        Y.c, ᶜq_liq, ᶜq_ice, p.atmos.microphysics_model, Val(precipitation),
    )
end

# `ᶜdiffusing_water_phases` of the center state `ᶜY`, a whole field or a slice
# of a fused loop, with the cached diagnostic `ᶜq_liq` and `ᶜq_ice`.
@inline diffusing_water_phases(ᶜY, ᶜq_liq, ᶜq_ice, microphysics_model, _) =
    ((@. lazy(specific(ᶜY.ρq_tot, ᶜY.ρ))), ᶜq_liq, ᶜq_ice)
@inline diffusing_water_phases(ᶜY, ᶜq_liq, ᶜq_ice, ::DryModel, _) = nothing
@inline diffusing_water_phases(
    ᶜY, ᶜq_liq, ᶜq_ice, ::NonEquilibriumMicrophysics, ::Val{true},
) = (
    (@. lazy(specific(ᶜY.ρq_tot, ᶜY.ρ))),
    (@. lazy(specific(ᶜY.ρq_lcl + ᶜY.ρq_rai, ᶜY.ρ))),
    (@. lazy(specific(ᶜY.ρq_icl + ᶜY.ρq_sno, ᶜY.ρ))),
)
@inline diffusing_water_phases(
    ᶜY, ᶜq_liq, ᶜq_ice, ::NonEquilibriumMicrophysics, ::Val{false},
) = (
    (@. lazy(specific(ᶜY.ρq_tot - ᶜY.ρq_rai - ᶜY.ρq_sno, ᶜY.ρ))),
    (@. lazy(specific(ᶜY.ρq_lcl, ᶜY.ρ))),
    (@. lazy(specific(ᶜY.ρq_icl, ᶜY.ρ))),
)

"""
    gradient_richardson_number(params, ᶜN², ᶜstrain_rate_norm)

Compute the gradient Richardson number, the ratio of the buoyancy to the shear
term in the TKE budget:

    Ri = ᶜN² / max(2 ᶜstrain_rate_norm, eps) = ᶜN² / |∂uₕ/∂z|².

# Arguments

  - `params`: Parameter set; used only for the floating-point type.
  - `ᶜN²`: Effective squared buoyancy frequency [1/s²].
  - `ᶜstrain_rate_norm`: Squared norm of the vertical shear of the horizontal
    wind, `|∂uₕ/∂z|² / 2` (`vertical_shear_norm_sqr`) [1/s²].

# Returns

The gradient Richardson number [-].
"""
function gradient_richardson_number(params, ᶜN², ᶜstrain_rate_norm)
    FT = eltype(params)

    # Shear term `|∂uₕ/∂z|²`, floored at `eps` so that `Ri` stays finite
    ᶜshear_term_safe = max(2 * ᶜstrain_rate_norm, eps(FT))
    ᶜRi_grad = ᶜN² / ᶜshear_term_safe

    return ᶜRi_grad
end

"""
    turbulent_prandtl_number(params, ᶜN², ᶜstrain_rate_norm)

Compute the turbulent Prandtl number as a function of the gradient Richardson
number (`gradient_richardson_number`).

The formula is from Li et al. (JAS 2015, DOI: 10.1175/JAS-D-14-0335.1, their
Eq. 39), reformulated and with an algebraic error in their expression
corrected:

    Pr_t(Ri) = (X + sqrt(max(X² - 4 Pr_n Ri, 0))) / 2,

with `X = Pr_n + ω_pr Ri`, the neutral Prandtl number `Pr_n`
(`Prandtl_number_0`), and the scale coefficient `ω_pr`
(`Prandtl_number_scale`). It applies in both stable (`Ri > 0`) and unstable
(`Ri < 0`) conditions; the result is limited to `[eps(FT), Pr_max]`.

# Arguments

  - `params`: Parameter set.
  - `ᶜN²`: Effective squared buoyancy frequency [1/s²].
  - `ᶜstrain_rate_norm`: Squared norm of the vertical shear of the horizontal
    wind, `|∂uₕ/∂z|² / 2` (`vertical_shear_norm_sqr`) [1/s²].

# Returns

The turbulent Prandtl number [-].

The strong-stability limit of this closure (`Pr(Ri) → ∞`) is what closes the
TKE dissipation coefficient; see `tke_dissipation_coefficient` for that
derivation.
"""
turbulent_prandtl_number(
    params::CAP.ClimaAtmosParameters,
    ᶜN²,
    ᶜstrain_rate_norm,
) = turbulent_prandtl_number(
    CAP.turbconv_params(params),
    ᶜN²,
    ᶜstrain_rate_norm,
)

function turbulent_prandtl_number(turbconv_params::CAP.ATCP, ᶜN², ᶜstrain_rate_norm)
    FT = eltype(turbconv_params)
    eps_FT = eps(FT)

    # Parameters from CliMAParams
    Pr_n = CAP.Prandtl_number_0(turbconv_params) # Neutral Prandtl number
    ω_pr = CAP.Prandtl_number_scale(turbconv_params) # Prandtl number scale coefficient
    Pr_max = CAP.Pr_max(turbconv_params) # Maximum Prandtl number limit

    # Calculate the raw gradient Richardson number using the new helper function
    ᶜRi_grad = gradient_richardson_number(turbconv_params, ᶜN², ᶜstrain_rate_norm)

    # --- Apply the Pr_t(Ri) formula valid for stable and unstable conditions ---

    # Calculate the intermediate term X = Pr_n + ω_pr * Ri
    X = Pr_n + ω_pr * ᶜRi_grad

    # Calculate the discriminant term: (Pr_n + ω_pr*Ri)^2 - 4*Pr_n*Ri = X^2 - 4*Pr_n*Ri
    discriminant = X * X - 4 * Pr_n * ᶜRi_grad
    # Ensure the discriminant is non-negative before taking the square root
    discriminant_safe = max(discriminant, FT(0))

    # Calculate the Prandtl number using the positive root solution of the quadratic eq.
    # Pr_t = ( X + sqrt(discriminant_safe) ) / 2
    prandtl_nvec = (X + sqrt(discriminant_safe)) / 2

    # Optional safety: ensure Pr_t is not excessively small or negative,
    # though the formula should typically yield positive values if Pr_n > 0.
    # Also ensure that it's not larger than the Pr_max parameter.
    return min(max(prandtl_nvec, eps_FT), Pr_max)
end

"""
    tke_dissipation_coefficient(turbconv_params)

Return the TKE dissipation coefficient `c_d = c_m c_b / Ri_c`.

This derived closure coefficient combines the eddy-viscosity coefficient `c_m`
(`tke_ed_coeff`), the static-stability coefficient `c_b`
(`static_stab_coeff`), and the critical gradient Richardson number `Ri_c`
(`Ri_crit`), all dimensionless. Used by the TKE dissipation in
`step_prognostic_tke!`.

# Extended help

Derivation of `c_d = c_m c_b / Ri_c`. Consider the local TKE balance
(production = buoyancy destruction + dissipation, no transport) in stably
stratified air, where the mixing length is buoyancy-limited,
`l = l_N = √(c_b e)/N`, with `e` the TKE and `N` the buoyancy frequency:

    2 K_u S² - K_h N² = c_d e^{3/2} / l,
    K_u = c_m l √e,   K_h = K_u / Pr,

with `S² = |∂uₕ/∂z|² / 2` the squared norm of the vertical shear of the
horizontal wind (`vertical_shear_norm_sqr`). Substituting `l = l_N` makes
every term linear in `e`,

    c_m √c_b (2S² - N²/Pr) e / N = c_d e N / √c_b,

so the TKE amplitude cancels: there is no local equilibrium level, only a sharp
threshold — TKE grows or decays exponentially according to the sign of the
balance. Dividing by `N²` and using the gradient Richardson number
`Ri = N²/(2S²)` gives the marginal condition

    1/Ri = 1/Pr + c_d/(c_m c_b).

In strong stability `Pr(Ri)` grows without bound (see
`turbulent_prandtl_number`), so `1/Pr → 0` and turbulence is maintained
for `Ri < Ri_c` with

    Ri_c = c_m c_b / c_d.

This combination of the three coefficients controls the stable-regime cutoff, so
`(c_m, c_b, Ri_c)` are calibrated and `c_d` follows. The basis is nearly
orthogonal: `c_m/c_d = Ri_c/c_b`, so the neutral-limit equilibrium TKE
(`e = 2 (c_m/c_d) l² S²`) is independent of `c_m`, which acts as a
flux-magnitude scaling, while `c_b` partitions TKE amplitude against the
buoyancy length and `Ri_c` sets the stability cutoff.
"""
tke_dissipation_coefficient(turbconv_params) =
    CAP.tke_ed_coeff(turbconv_params) * CAP.static_stab_coeff(turbconv_params) /
    CAP.Ri_crit(turbconv_params)

"""
    blend_scales(
        method::AbstractScaleBlendingMethod,
        l::SA.SVector,
        turbconv_params,
    )

Combine the physical mixing-length scales in `l` (wall, TKE balance,
stability) into a single non-negative scale [m].

Dispatches on `method`:

  - `SmoothMinimumBlending`: differentiable smooth minimum
    (`lamb_smooth_minimum`) with the parameters `smin_ub` and `smin_rm`.
  - `HardMinimumBlending`: plain `minimum(l)`.

# Arguments

  - `method`: Blending method.
  - `l`: `SVector` of candidate length scales [m].
  - `turbconv_params`: Turbulence-convection parameters.

# Returns

The blended mixing length [m], floored at zero.
"""
function blend_scales(
    method::SmoothMinimumBlending,
    l::SA.SVector,
    turbconv_params,
)
    FT = eltype(l)
    smin_ub = CAP.smin_ub(turbconv_params)
    smin_rm = CAP.smin_rm(turbconv_params)
    l_final = lamb_smooth_minimum(l, smin_ub, smin_rm)
    return max(l_final, FT(0))
end

function blend_scales(
    method::HardMinimumBlending,
    l::SA.SVector,
    turbconv_params,
)
    FT = eltype(l)
    return max(minimum(l), FT(0))
end

"""
    lamb_smooth_minimum(l, smoothness_param, λ_floor)

Compute a differentiable approximation to `minimum(l)` as an exponentially
weighted average,

    smin = Σᵢ lᵢ exp(-(lᵢ - x_min)/λ₀) / Σᵢ exp(-(lᵢ - x_min)/λ₀),

with `x_min = minimum(l)` and the smoothness scale
`λ₀ = max(x_min * smoothness_param / W(2/e), λ_floor)`, where `W(2/e) ≈ 0.463`
is the Lambert W function (hard-coded for type stability). The result is
slightly larger than the true minimum; larger `λ₀` gives a smoother
approximation.

# Arguments

  - `l`: `SVector` of values to minimize over, here length scales [m].
  - `smoothness_param`: Scaling of the smoothness parameter `λ₀`; larger values
    give a smoother minimum [-].
  - `λ_floor`: Lower bound on `λ₀`, in the units of `l`. Must be positive.

# Returns

The smooth minimum, in the units of `l`.
"""
function lamb_smooth_minimum(l, smoothness_param, λ_floor)
    FT = typeof(smoothness_param)

    # Precomputed constant value of LambertW(2/e) for efficiency.
    # LambertW.lambertw(FT(2) / FT(MathConstants.e)) ≈ 0.46305551336554884
    lambert_2_over_e = FT(0.46305551336554884)

    # Ensure the floor for the smoothness parameter is positive
    @assert λ_floor > 0 "λ_floor must be positive"

    # 1. Find the minimum value in the vector
    x_min = minimum(l)

    # 2. Calculate the smoothing parameter λ_0.
    # It scales with the minimum value and smoothness_param, bounded below by λ_floor.
    # Using a precomputed value for lambertw(2/e) for type stability and efficiency.
    lambda_scaling_term = x_min * smoothness_param / lambert_2_over_e
    λ_0 = max(lambda_scaling_term, λ_floor)

    # 3. Ensure λ_0 is numerically positive (should be guaranteed by λ_floor > 0)
    λ_0_safe = max(λ_0, eps(FT))

    # Calculate the numerator and denominator for the weighted average.
    # The exponent is -(l_i - x_min)/λ_0_safe, which is <= 0.
    numerator = sum(l_i -> l_i * exp(-(l_i - x_min) / λ_0_safe), l)
    denominator = sum(l_i -> exp(-(l_i - x_min) / λ_0_safe), l)

    # 4. Calculate the smooth minimum.
    # The denominator is guaranteed to be >= 1 because the term with l_i = x_min
    # contributes exp(0) = 1. Add a safeguard for (unlikely) underflow issues.
    return numerator / max(eps(FT), denominator)
end

"""
    eddy_viscosity(params, tke, mixing_length)

Compute the eddy viscosity for momentum, `K_u = c_m l √max(tke, 0)`.

# Arguments

  - `params`: Turbulence-convection parameters (`c_m` is `tke_ed_coeff`).
  - `tke`: Turbulent kinetic energy [m²/s²].
  - `mixing_length`: Turbulent mixing length [m].

# Returns

The eddy viscosity `K_u` [m²/s].
"""
function eddy_viscosity(params, tke, mixing_length)
    c_m = CAP.tke_ed_coeff(params)
    return c_m * mixing_length * sqrt(max(tke, 0))
end

"""
    eddy_diffusivity(K_u, prandtl_number)

Compute the eddy diffusivity for scalars, `K_h = K_u / Pr_t` [m²/s], from the
eddy viscosity `K_u` [m²/s] and the turbulent Prandtl number `Pr_t` [-].

`Pr_t` from `turbulent_prandtl_number` is already bounded away from
zero, so no guard is needed here.
"""
function eddy_diffusivity(K_u, prandtl_number)
    return K_u / prandtl_number # prandtl_nvec is already bounded by eps_FT and Pr_max
end

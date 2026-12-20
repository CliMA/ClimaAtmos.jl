#####
##### EDMFX SGS boundary condition
#####

import ClimaCore: DataLayouts
import UnrolledUtilities: StaticOneTo, unrolled_foreach, unrolled_map

"""
    set_edmfx_surface_conditions!(Y, p)

Populate the per-updraft surface boundary-condition fields at model level 1
for the PROPHET scheme (`EDMFX` in code), and the surface TKE flux
`p.precomputed.ρtke_flux` (`surface_flux_tke`).

For each updraft `j`, writes the level-1 caches

  - `p.precomputed.sfc_mse_buoyantʲs`, `sfc_q_tot_buoyantʲs`: the high-tail
    (buoyant-air) surface values of `mse` and `q_tot`
    (`edmfx_sfc_buoyant`) [J/kg] and [kg/kg];
  - `p.precomputed.sfc_mass_flux_sourceʲs`: the capped volumetric mass source
    rate (`edmfx_sfc_mass_flux_source`) [kg/m³/s].

The buoyant values are computed first because the mass-flux cap uses them. The
environment values and the projected surface fluxes are locals of the fused
point loop.

These are three separate scalar fields rather than one `NamedTuple`-valued
field because broadcasting a `NamedTuple` into a `DataLayout` at a single level
hits a GPU-incompatible `convert` path inside `knl_copyto!`.

No-op unless `p.atmos.turbconv_model isa PrognosticEDMFX`. Mutates
`p.precomputed`; returns `nothing`. Called from
`set_prognostic_edmf_precomputed_quantities_explicit_closures!`; the values are
used by the EDMF column step (`step_edmf_and_env_turbulence!`).
"""
function set_edmfx_surface_conditions!(Y, p)
    p.atmos.turbconv_model isa PrognosticEDMFX || return nothing
    (; params) = p
    turbconv_params = CAP.turbconv_params(params)
    (; turbconv_model) = p.atmos
    n = n_mass_flux_subdomains(turbconv_model)
    (;
        sfc_mass_flux_sourceʲs,
        sfc_mse_buoyantʲs,
        sfc_q_tot_buoyantʲs,
        ᶜρʲs,
        ᶜK,
        ᶜh_tot,
        ρtke_flux,
    ) = p.precomputed
    (; ustar, obukhov_length, buoyancy_flux, ρ_flux_h_tot, ρ_flux_q_tot) =
        p.precomputed.sfc_conditions

    lg_val = Fields.field_values(
        Fields.local_geometry_field(Fields.level(Y.f, Fields.half)),
    )
    bf_val = Fields.field_values(buoyancy_flux)
    ustar_val = Fields.field_values(ustar)
    obukhov_val = Fields.field_values(obukhov_length)
    z_int_val =
        Fields.field_values(Fields.level(Fields.coordinate_field(Y.c).z, 1))
    z_sfc_val = Fields.field_values(
        Fields.level(Fields.coordinate_field(Y.f).z, Fields.half),
    )
    ρ_int_val = Fields.field_values(Fields.level(Y.c.ρ, 1))
    h_tot_int_val = Fields.field_values(Fields.level(ᶜh_tot, 1))
    K_int_val = Fields.field_values(Fields.level(ᶜK, 1))
    ρq_tot_int_val = Fields.field_values(Fields.level(Y.c.ρq_tot, 1))
    has_tke = hasproperty(Y.c, :ρtke)
    ρtke_int_val =
        has_tke ? Fields.field_values(Fields.level(Y.c.ρtke, 1)) : ρ_int_val
    ᶜdz = Fields.Δz_field(axes(Y.c))
    dz_int_val = Fields.field_values(Fields.level(ᶜdz, 1))
    FT = eltype(params)
    c_tke_w = FT(CAP.sfc_tke_wstar_coeff(turbconv_params))
    c_tke_b = FT(CAP.sfc_tke_neg_buoy_coeff(turbconv_params))
    z_i_sfc = FT(CAP.convective_zi(turbconv_params))
    vkc = FT(CAP.von_karman_const(params))

    drafts = unrolled_map(StaticOneTo(n)) do j
        @inline
        (
            Fields.field_values(Fields.level(sfc_mse_buoyantʲs.:($j), 1)),
            Fields.field_values(Fields.level(sfc_q_tot_buoyantʲs.:($j), 1)),
            Fields.field_values(
                Fields.level(sfc_mass_flux_sourceʲs.:($j), 1),
            ),
            Fields.field_values(Fields.level(ᶜρʲs.:($j), 1)),
            Fields.field_values(Fields.level(Y.c.sgsʲs.:($j).ρa, 1)),
        )
    end
    int_vals = (
        Fields.field_values(Fields.level(Y.c.sgsʲs, 1)),
        ρ_int_val,
        h_tot_int_val,
        K_int_val,
        ρq_tot_int_val,
        ρtke_int_val,
        z_int_val,
        dz_int_val,
    )
    sfc_vals = (
        bf_val,
        ustar_val,
        obukhov_val,
        lg_val,
        z_sfc_val,
        Fields.field_values(ρ_flux_h_tot),
        Fields.field_values(ρ_flux_q_tot),
        Fields.field_values(ρtke_flux),
    )

    DataLayouts.foreach_point(
        drafts,
        int_vals,
        sfc_vals;
        shmem = Val(:none),
    ) do drafts_pt, int_pt, sfc_pt
        (
            sgsʲs_val,
            ρ_int_pt,
            h_tot_int_pt,
            K_int_pt,
            ρq_tot_int_pt,
            ρtke_int_pt,
            z_int_pt,
            dz_int_pt,
        ) = int_pt
        (
            bf_pt,
            ustar_pt,
            obukhov_pt,
            lg_pt,
            z_sfc_pt,
            ρ_flux_h_tot_face_val,
            ρ_flux_q_tot_face_val,
            ρtke_flux_pt,
        ) = sfc_pt

        ρ_int_s = ρ_int_pt[]
        sgsʲs_s = sgsʲs_val[]
        h_tot_int_s = h_tot_int_pt[]
        K_int_s = K_int_pt[]
        ρq_tot_int_s = ρq_tot_int_pt[]
        tke_int_s = has_tke ? specific(ρtke_int_pt[], ρ_int_s) : zero(ρ_int_s)
        z_diff_s = z_int_pt[] - z_sfc_pt[]
        dz_int_s = dz_int_pt[]

        bf_s = bf_pt[]
        ustar_s = ustar_pt[]
        obukhov_s = obukhov_pt[]
        lg_s = lg_pt[]

        # TODO: replace the density of the first cell by the surface value
        ρtke_flux_pt[] =
            surface_flux_tke(turbconv_params, ρ_int_s, ustar_s, lg_s)

        ρa⁰_s = ρa⁰(ρ_int_s, sgsʲs_s, turbconv_model)
        mse_env_s = specific_env_mse(
            ρ_int_s,
            sgsʲs_s,
            h_tot_int_s,
            K_int_s,
            ρa⁰_s,
            turbconv_model,
        )
        q_tot_env_s = specific_env_value(
            @name(q_tot),
            ρq_tot_int_s,
            ρ_int_s,
            sgsʲs_s,
            ρa⁰_s,
            turbconv_model,
        )
        q_tot_int_s = specific(ρq_tot_int_s, ρ_int_s)
        ρ_flux_h_tot_s = projected_c3_data(ρ_flux_h_tot_face_val[], lg_s)
        ρ_flux_q_tot_s = projected_c3_data(ρ_flux_q_tot_face_val[], lg_s)
        bf_eff_s = effective_sfc_buoyancy_flux(
            bf_s,
            tke_int_s,
            ρ_flux_h_tot_s,
            ρ_flux_q_tot_s,
            c_tke_w,
            z_i_sfc,
            c_tke_b,
        )
        obukhov_eff_s, ustar_eff_s = effective_sfc_obukhov_and_ustar(
            obukhov_s,
            ustar_s,
            bf_s,
            bf_eff_s,
            vkc,
        )

        unrolled_foreach(
            drafts_pt,
        ) do (
            mse_buoyantʲ,
            q_tot_buoyantʲ,
            mass_flux_sourceʲ,
            ρʲ,
            ρaʲ,
        )
            @inline
            mse_b = edmfx_sfc_buoyant(
                bf_eff_s,
                ρ_int_s,
                ustar_eff_s,
                obukhov_eff_s,
                lg_s,
                z_diff_s,
                h_tot_int_s - K_int_s,
                ρ_flux_h_tot_s,
                turbconv_params,
            )
            q_tot_b = edmfx_sfc_buoyant(
                bf_eff_s,
                ρ_int_s,
                ustar_eff_s,
                obukhov_eff_s,
                lg_s,
                z_diff_s,
                q_tot_int_s,
                ρ_flux_q_tot_s,
                turbconv_params,
            )
            mse_buoyantʲ[] = mse_b
            q_tot_buoyantʲ[] = q_tot_b
            mass_flux_sourceʲ[] = edmfx_sfc_mass_flux_source(
                bf_eff_s,
                ρʲ[],
                ρaʲ[],
                ustar_eff_s,
                dz_int_s,
                mse_b,
                q_tot_b,
                mse_env_s,
                q_tot_env_s,
                ρ_flux_h_tot_s,
                ρ_flux_q_tot_s,
                turbconv_params,
            )
        end
    end
    return nothing
end

"""
    effective_sfc_buoyancy_flux(
        sfc_buoyancy_flux, tke_int, sfc_ρ_flux_h_tot, sfc_ρ_flux_q_tot,
        c_tke_w, z_i, c_tke_b,
    )

Effective surface buoyancy flux [m²/s³] driving PROPHET updraft launch
(`set_edmfx_surface_conditions!`).

When `c_tke_w > 0` (`sfc_tke_wstar_coeff`) and both the surface total-enthalpy
flux `sfc_ρ_flux_h_tot` [W/m²] and surface total-water flux `sfc_ρ_flux_q_tot`
[kg/m²/s] are upward (`> 0`), floors `sfc_buoyancy_flux` by

    w_tke³ / z_i + c_tke_b min(0, sfc_buoyancy_flux),

with `w_tke = c_tke_w √max(0, tke_int)` and `c_tke_b ≥ 0`
(`sfc_tke_neg_buoy_coeff`). Over evaporatively cooled wet surfaces (e.g.
rain-wetted land or canopy under cloud shading) where surface evaporation cools
the skin slightly below the air temperature—making the virtual surface buoyancy
flux slightly non-positive despite upward moisture and moist-static-energy
fluxes—boundary-layer turbulence continues to launch moist thermals; stronger
downward surface buoyancy flux (e.g. warm air advecting over cooler water)
tapers the effective buoyancy flux continuously to zero once
`-sfc_buoyancy_flux ≥ w_tke³ / (c_tke_b z_i)`. In genuinely stable or drying
layers (`sfc_ρ_flux_h_tot ≤ 0` or `sfc_ρ_flux_q_tot ≤ 0`), or when
`c_tke_w == 0`, returns `sfc_buoyancy_flux` unchanged.
"""
@inline function effective_sfc_buoyancy_flux(
    sfc_buoyancy_flux::FT,
    tke_int::FT,
    sfc_ρ_flux_h_tot::FT,
    sfc_ρ_flux_q_tot::FT,
    c_tke_w::FT,
    z_i::FT,
    c_tke_b::FT,
) where {FT}
    w_tke = c_tke_w * sqrt(max(zero(FT), tke_int))
    bf_tke =
        (w_tke * w_tke * w_tke) / max(z_i, eps(FT)) +
        c_tke_b * min(zero(FT), sfc_buoyancy_flux)
    return ifelse(
        (c_tke_w > zero(FT)) &
        (sfc_ρ_flux_h_tot > zero(FT)) &
        (sfc_ρ_flux_q_tot > zero(FT)),
        max(sfc_buoyancy_flux, bf_tke),
        sfc_buoyancy_flux,
    )
end

"""
    effective_sfc_obukhov_and_ustar(
        obukhov_length, ustar, sfc_buoyancy_flux, bf_eff, vkc,
    )

Return `(obukhov_eff, ustar_eff)` ([m], [m/s]) for PROPHET surface updraft
seeding (`edmfx_sfc_buoyant` and `edmfx_sfc_mass_flux_source`).

Where the TKE floor of `effective_sfc_buoyancy_flux` binds
(`bf_eff > max(0, sfc_buoyancy_flux)`), the surface scheme's `obukhov_length`
describes the weaker `sfc_buoyancy_flux`, so this returns
`ustar_eff = max(ustar, 5 × 10⁻³ m/s)` and the convective Obukhov length
`L_eff = -ustar_eff³ / (κ bf_eff) < 0` of the buoyancy flux that sets `a_s`.
The negative `L` lets the `1 / ustar` in the flux scale of
`get_first_interior_variance` cancel as `ustar → 0`, and switching on whether
the floor binds keeps `L_eff` continuous as `sfc_buoyancy_flux` crosses zero.
Otherwise returns `(obukhov_length, ustar)` unchanged.
"""
@inline function effective_sfc_obukhov_and_ustar(
    obukhov_length::FT,
    ustar::FT,
    sfc_buoyancy_flux::FT,
    bf_eff::FT,
    vkc::FT,
) where {FT}
    u_eff = max(ustar, FT(5e-3))
    L_conv = -(u_eff * u_eff * u_eff) / (vkc * max(bf_eff, eps(FT)))
    use_conv = bf_eff > max(zero(FT), sfc_buoyancy_flux)
    return (
        ifelse(use_conv, L_conv, obukhov_length),
        ifelse(use_conv, u_eff, ustar),
    )
end

"""
    edmfx_sfc_buoyant(
        sfc_buoyancy_flux, ρ_int, ustar, obukhov_length, sfc_local_geometry,
        z_int, scalar_grid, sfc_ρ_flux_scalar, turbconv_params,
    )

Return the high-tail (buoyant-air) surface value of a scalar (`mse` or
`q_tot`) for a PROPHET updraft.

Evaluates `sgs_scalar_first_interior_bc` at the first interior cell
center with the sampled percentile fraction set to
`a_s = surface_mass_flux_coefficient(...)` — the same `a_s` that sets the
surface mass-flux magnitude in `surface_mass_flux`.

# Arguments

  - `sfc_buoyancy_flux`: Surface buoyancy flux [m²/s³]; the buoyant value equals
    the grid mean when it is non-positive.
  - `ρ_int`: Grid-mean density at the first interior cell center [kg/m³].
  - `ustar`: Friction velocity [m/s].
  - `obukhov_length`: Obukhov length [m].
  - `sfc_local_geometry`: `ClimaCore.Geometry.LocalGeometry` at the surface.
  - `z_int`: Height of the first interior cell center above the surface [m].
  - `scalar_grid`: Grid-mean value of the scalar at that level, `mse` [J/kg] or
    `q_tot` [kg/kg].
  - `sfc_ρ_flux_scalar`: Surface density-weighted flux of the same scalar,
    projected onto the surface normal.
  - `turbconv_params`: Turbulence-convection parameters (supply `convective_zi`,
    `max_surface_area`, and `sfc_mass_flux_ustar_coeff`).

# Returns

The buoyant-air surface value of the scalar, in the units of `scalar_grid`.
"""
@inline function edmfx_sfc_buoyant(
    sfc_buoyancy_flux,
    ρ_int,
    ustar,
    obukhov_length,
    sfc_local_geometry,
    z_int,
    scalar_grid,
    sfc_ρ_flux_scalar,
    turbconv_params,
)
    z_i = CAP.convective_zi(turbconv_params)
    a_s_max = CAP.max_surface_area(turbconv_params)
    c_u = CAP.sfc_mass_flux_ustar_coeff(turbconv_params)
    a_s = surface_mass_flux_coefficient(
        sfc_buoyancy_flux,
        z_i,
        ustar,
        a_s_max,
        c_u,
    )
    return sgs_scalar_first_interior_bc(
        z_int,
        ρ_int,
        a_s,
        scalar_grid,
        sfc_buoyancy_flux,
        sfc_ρ_flux_scalar,
        ustar,
        obukhov_length,
        sfc_local_geometry,
    )
end

"""
    edmfx_sfc_mass_flux_source(
        sfc_buoyancy_flux, ρʲ_int, ρaʲ_int, ustar, dz_int,
        mse_buoyant, q_tot_buoyant, mse_env, q_tot_env,
        sfc_ρ_flux_h_tot, sfc_ρ_flux_q_tot, turbconv_params,
    )

Return the volumetric mass source rate `F_sfc / dz_int` [kg/m³/s] at the first
cell for one PROPHET updraft, equivalent to `div(F·ẑ)` at level 1.

`F_sfc` is the capped surface mass flux (`surface_mass_flux`) with the
`upper_area_limiter_factor` baked in:

    F_pre   = surface_mass_flux(...) · upper_area_limiter_factor(a),
    F_max_χ = α · sfc_ρ_flux_χ / max(ϵ, χ_buoyant − χ_env)
                                              for χ ∈ {mse, q_tot},
    F_sfc   = max(0, min(F_pre, F_max_mse, F_max_q_tot)).

`α = sfc_mass_flux_cap_fraction < 1` guarantees the environment retains at
least `(1−α)` of every surface scalar flux. The denominator floor
`ϵ = ϵ_numerics(FT)` keeps `F_max` finite when the eddy contrast
`χ_buoyant − χ_env` vanishes or goes negative — in that case `F_max` is huge
and effectively non-binding through the subsequent `min`.

The buoyant values are passed in (precomputed by
`edmfx_sfc_buoyant`) so they can be cached separately and consumed
elsewhere by the `mse`/`q_tot` tendency.

# Arguments

  - `sfc_buoyancy_flux`: Surface buoyancy flux [m²/s³].
  - `ρʲ_int`, `ρaʲ_int`: Updraft density [kg/m³] and area-weighted density
    [kg/m³] at the first interior cell center.
  - `ustar`: Friction velocity [m/s].
  - `dz_int`: Depth of the first model cell [m].
  - `mse_buoyant`, `mse_env`: Buoyant-air and environment moist static energy
    [J/kg].
  - `q_tot_buoyant`, `q_tot_env`: Buoyant-air and environment total specific
    humidity [kg/kg].
  - `sfc_ρ_flux_h_tot`, `sfc_ρ_flux_q_tot`: Surface density-weighted total
    enthalpy [W/m²] and total water [kg/m²/s] fluxes, projected onto the
    surface normal.
  - `turbconv_params`: Turbulence-convection parameters.

# Returns

The non-negative volumetric mass source rate [kg/m³/s].
"""
@inline function edmfx_sfc_mass_flux_source(
    sfc_buoyancy_flux,
    ρʲ_int,
    ρaʲ_int,
    ustar,
    dz_int,
    mse_buoyant,
    q_tot_buoyant,
    mse_env,
    q_tot_env,
    sfc_ρ_flux_h_tot,
    sfc_ρ_flux_q_tot,
    turbconv_params,
)
    FT = typeof(ρʲ_int)
    α_sfc_flux_cap = CAP.sfc_mass_flux_cap_fraction(turbconv_params)
    z_i = CAP.convective_zi(turbconv_params)
    a_s_max = CAP.max_surface_area(turbconv_params)
    c_u = CAP.sfc_mass_flux_ustar_coeff(turbconv_params)

    F_pre =
        surface_mass_flux(
            sfc_buoyancy_flux,
            ρʲ_int,
            z_i,
            ustar,
            a_s_max,
            c_u,
        ) * upper_area_limiter_factor(
            draft_area(ρaʲ_int, ρʲ_int),
            turbconv_params,
        )
    F_max_mse =
        α_sfc_flux_cap * sfc_ρ_flux_h_tot /
        max(ϵ_numerics(FT), mse_buoyant - mse_env)
    F_max_q =
        α_sfc_flux_cap * sfc_ρ_flux_q_tot /
        max(ϵ_numerics(FT), q_tot_buoyant - q_tot_env)
    return max(zero(FT), min(F_pre, F_max_mse, F_max_q)) / dz_int
end

"""
    edmfx_sfc_relaxation_rate(mass_flux_source, ρaʲ, ρʲ, a_min)

Return the rate [1/s] at which the surface mass-flux source relaxes the
first-cell updraft `mse` and `q_tot` toward their buoyant surface values,

    mass_flux_source / max(ρaʲ, ρʲ a_min).

The floor `ρʲ a_min` keeps the rate finite for a vanishing updraft area.
Called from the EDMF column step (`step_edmf_and_env_turbulence!`).
"""
@inline edmfx_sfc_relaxation_rate(mass_flux_source, ρaʲ, ρʲ, a_min) =
    mass_flux_source / max(ρaʲ, ρʲ * oftype(ρʲ, a_min))

"""
    sgs_scalar_first_interior_bc(
        ᶜz_int::FT,
        ᶜρ_int,
        ᶜaʲ_int,
        ᶜscalar_int,
        sfc_buoyancy_flux,
        sfc_ρ_flux_scalar,
        ustar,
        obukhov_length,
        sfc_local_geometry,
    ) where {FT}

Return the boundary value of a subgrid-scale (SGS) scalar for an updraft
sampling the top `ᶜaʲ_int` fraction of the distribution at the first interior
cell center.

The value is the grid-mean scalar plus an SGS fluctuation proportional to the
standard deviation of the SGS scalar distribution,

    scalar_sgs = ᶜscalar_int + C √σ²,

with `σ²` from `get_first_interior_variance` (Monin-Obukhov similarity
theory) and `C = percentile_bounds_mean_norm(1 - ᶜaʲ_int, 1)` the mean of a
standard normal truncated to its upper `ᶜaʲ_int` tail.

The adjustment is applied only when the surface buoyancy flux is positive
(unstable, surface-driven updrafts); otherwise the grid-mean value is
returned unchanged.

# Arguments

  - `ᶜz_int`: Height of the first interior cell center above the surface [m].
  - `ᶜρ_int`: Grid-mean air density at `ᶜz_int` [kg/m³].
  - `ᶜaʲ_int`: Fraction of the distribution sampled by the updraft [-]; the
    surface mass-flux area coefficient `a_s` in `edmfx_sfc_buoyant`.
  - `ᶜscalar_int`: Grid-mean value of the scalar at `ᶜz_int`.
  - `sfc_buoyancy_flux`: Surface buoyancy flux `⟨w'b'⟩_s` [m²/s³]. Positive for
    unstable conditions.
  - `sfc_ρ_flux_scalar`: Density-weighted surface flux of the scalar
    `⟨ρ w'c'⟩_s`, in the units of `ᶜscalar_int` times [kg/m²/s].
  - `ustar`: Friction velocity [m/s].
  - `obukhov_length`: Obukhov length [m].
  - `sfc_local_geometry`: `ClimaCore.Geometry.LocalGeometry` at the surface,
    passed to the variance calculation.

# Returns

The SGS updraft value of the scalar at the first interior level, in the units
of `ᶜscalar_int`; `ᶜscalar_int` itself when `sfc_buoyancy_flux ≤ 0`.
"""
function sgs_scalar_first_interior_bc(
    ᶜz_int::FT,
    ᶜρ_int,
    ᶜaʲ_int,
    ᶜscalar_int,
    sfc_buoyancy_flux,
    sfc_ρ_flux_scalar,
    ustar,
    obukhov_length,
    sfc_local_geometry,
) where {FT}
    # Only apply adjustment if surface buoyancy flux is positive (unstable conditions)
    sfc_buoyancy_flux > 0 || return ᶜscalar_int

    kinematic_sfc_flux_scalar = sfc_ρ_flux_scalar / ᶜρ_int # Convert to kinematic flux [K m/s]

    scalar_var = get_first_interior_variance(
        kinematic_sfc_flux_scalar,
        ustar,
        ᶜz_int,
        obukhov_length,
        sfc_local_geometry,
    )
    # surface_scalar_coeff = percentile_bounds_mean_norm(
    #     1 - a_total + (i - 1) * a_,
    #     1 - a_total + i * a_,
    # )
    # TODO: This assumes that there is only one updraft, or that ᶜaʲ_int
    #       is the specific area fraction for the updraft being considered when
    #       sampling from the tail of the combined subgrid + grid-mean distribution.
    #       The percentile range [1 - ᶜaʲ_int, 1] samples the top ᶜaʲ_int fraction.
    surface_scalar_coeff = percentile_bounds_mean_norm(1 - ᶜaʲ_int, FT(1))
    return ᶜscalar_int + surface_scalar_coeff * sqrt(scalar_var)
end

"""
    get_first_interior_variance(
        kinematic_scalar_flux,
        ustar::FT,
        z,
        obukhov_length,
        local_geometry,
    ) where {FT}

Return the surface-layer variance `σ²` of a scalar at height `z` from
Monin-Obukhov similarity theory.

With the scalar flux scale `c∗ = -kinematic_scalar_flux / max(ustar, eps)` and
empirical constants `C₁ = 4`, `C₂ = 8.3`:

  - unstable conditions (Obukhov length `L < 0`):
    `σ² = C₁ c∗² (1 - C₂ z / L)^(-2/3)`;
  - stable or neutral conditions (`L ≥ 0`): `σ² = C₁ c∗²`.

Empirical forms follow, e.g., Wyngaard et al. (1971) and Garratt (1994).

# Arguments

  - `kinematic_scalar_flux`: Kinematic surface flux of the scalar `⟨w'c'⟩_s`,
    in the units of the scalar times [m/s].
  - `ustar`: Friction velocity [m/s].
  - `z`: Height above the surface [m].
  - `obukhov_length`: Obukhov length [m].
  - `local_geometry`: `ClimaCore.Geometry.LocalGeometry`, used by `_norm_sqr`.

# Returns

The scalar variance, in the units of the scalar squared. Called from
`sgs_scalar_first_interior_bc`.
"""
function get_first_interior_variance(
    kinematic_scalar_flux,
    ustar::FT,
    z,
    obukhov_length,
    local_geometry,
) where {FT}
    c_star = -kinematic_scalar_flux / max(ustar, eps(FT))
    # TODO: Do we need geometry here? Or is c_star always scalar? Otherwise, replace c_star_sq by c_star * c_star
    c_star_sq = Geometry._norm_sqr(c_star, local_geometry)
    if obukhov_length < 0 # Unstable conditions
        # Matches empirical forms, e.g., Wyngaard et al. (1971), Garratt (1994)
        return 4 * c_star_sq * (1 - FT(8.3) * z / obukhov_length)^(-FT(2 / 3))
    else  # Stable or neutral conditions
        return 4 * c_star_sq
    end
end

"""
    approximate_inverf(x::FT) where {FT}

Approximate the inverse error function `erf⁻¹(x)` for `x ∈ (-1, 1)`.

Uses Winitzki's closed-form approximation with shape parameter `a = 0.147`.
Called from `gauss_quantile`.

# Arguments

  - `x`: Argument of `erf⁻¹`, strictly between -1 and 1 [-].

# Returns

An approximation of `erf⁻¹(x)` [-].

# Notes

Accuracy degrades and the result may become invalid as `|x| → 1`, because of
`log(1 - x²)`; the terms under the square roots (`term1² - term2 ≥ 0` and
`term3 - term1 ≥ 0`) must remain non-negative.    # From Sergei Winitzki
"""
function approximate_inverf(x::FT) where {FT}
    # From Sergei Winitzki
    a = FT(0.147)
    term1 = (2 / (π * a) + log(1 - x^2) / 2)
    term2 = log(1 - x^2) / a
    term3 = sqrt(term1^2 - term2)

    return sign(x) * sqrt(term3 - term1)
end

"""
    gauss_quantile(p::FT) where {FT}

Compute the standard-normal quantile `Φ⁻¹(p) = √2 erf⁻¹(2p - 1)`, with `erf⁻¹`
approximated by `approximate_inverf`.

# Arguments

  - `p`: Probability, in `(0, 1)` [-].

# Returns

The standard normal quantile corresponding to `p` [-]. Called from
`percentile_bounds_mean_norm`.
"""
function gauss_quantile(p::FT) where {FT}
    return sqrt(FT(2)) * approximate_inverf(2p - 1)
end

"""
    percentile_bounds_mean_norm(low_percentile, high_percentile::FT) where {FT}

Compute the mean of a standard normal variable `X ~ N(0,1)` truncated to the
quantile interval of `[low_percentile, high_percentile]`:

    E[X | x_low ≤ X ≤ x_high] = (ϕ(x_low) - ϕ(x_high)) / (P_high - P_low),

where `ϕ` is the standard normal PDF and `x_low`, `x_high` are the quantiles
(`gauss_quantile`) of the two percentiles. The denominator is floored
at `eps(FT)`.

The result is the coefficient multiplying the SGS standard deviation for a
subdomain that samples that segment of the distribution.

# Arguments

  - `low_percentile`: Lower percentile bound, e.g. `0.8` for the 80th
    percentile [-].
  - `high_percentile`: Upper percentile bound [-].

# Returns

The truncated-normal mean [-]. Called from
`sgs_scalar_first_interior_bc`.
"""
function percentile_bounds_mean_norm(
    low_percentile,
    high_percentile::FT,
) where {FT}
    std_normal_pdf(x) = -exp(-x * x / 2) / sqrt(2 * oftype(x, π))
    xp_high = gauss_quantile(high_percentile)
    xp_low = gauss_quantile(low_percentile)

    return (std_normal_pdf(xp_high) - std_normal_pdf(xp_low)) /
           max(high_percentile - low_percentile, eps(FT))
end

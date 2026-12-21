#####
##### Mass flux closures for EDMFX
#####

import StaticArrays as SA
import Thermodynamics.Parameters as TDP
import ClimaCore.Geometry as Geometry
import ClimaCore.Fields as Fields
import ClimaCore: DataLayouts, MatrixFields
import UnrolledUtilities: StaticOneTo, unrolled_filter, unrolled_foreach, unrolled_map

"""
    buoyancy(ρ_ref, ρ, gradᵥ_Φ)

Compute the buoyancy acceleration vector `(ρ_ref - ρ) / ρ * gradᵥ_Φ`.

# Arguments

  - `ρ_ref`: Reference density [kg/m³].
  - `ρ`: Air density [kg/m³].
  - `gradᵥ_Φ`: Vertical gradient of geopotential (`Covariant3Vector`, i.e.
    gravitational acceleration) [m/s²].

# Returns

The buoyancy acceleration as a `Covariant3Vector` [m/s²]; directed upward
(along `gradᵥ_Φ`) when `ρ < ρ_ref`.
"""
function buoyancy(ρ_ref, ρ, gradᵥ_Φ)
    result = (ρ_ref - ρ) / ρ * gradᵥ_Φ
    return result
end

"""
    vertical_buoyancy_acceleration(ρ_ref, ρ, gradᵥ_Φ, local_geometry)
    vertical_buoyancy_acceleration(ρ_diff, gradᵥ_Φ, local_geometry)

Compute the signed vertical component of the buoyancy acceleration in
physical units.

Form the buoyancy acceleration vector due to a density anomaly (`buoyancy`
in the first method, `-ρ_diff * gradᵥ_Φ` in the second) and project it onto the
local vertical direction.

# Arguments

  - `ρ_ref`: Reference density [kg/m³].
  - `ρ`: Air density [kg/m³].
  - `gradᵥ_Φ`: Vertical gradient of geopotential (`Covariant3Vector`, i.e.
    gravitational acceleration) [m/s²].
  - `local_geometry`: Local geometry used to project onto the vertical direction.
  - `ρ_diff`: Normalized density difference `(ρ - ρ_ref) / ρ` [-].

# Returns

Scalar acceleration in the vertical direction [m/s²], positive when buoyancy
acts upward.
"""
function vertical_buoyancy_acceleration(ρ_ref, ρ, gradᵥ_Φ, local_geometry)
    # Compute the full buoyancy acceleration vector (Covariant3Vector)
    buoy_vector = buoyancy(ρ_ref, ρ, gradᵥ_Φ)
    # Project onto vertical axis and return signed scalar value
    return projected_vector_data(C3, buoy_vector, local_geometry)
end
function vertical_buoyancy_acceleration(ρ_diff, gradᵥ_Φ, local_geometry)
    # Compute the full buoyancy acceleration vector (Covariant3Vector)
    buoy_vector = -1 * ρ_diff * gradᵥ_Φ
    # Project onto vertical axis and return signed scalar value
    return projected_vector_data(C3, buoy_vector, local_geometry)
end


"""
    draft_area(ρa, ρ)

Return the draft area fraction `a = ρa / ρ` [-].

# Arguments

  - `ρa`: Area-weighted density of the subdomain, `ρ a` [kg/m³].
  - `ρ`: Density of the same subdomain [kg/m³].
"""
function draft_area(ρa, ρ)
    return ρa / ρ
end

"""
    pressure_drag_coefficient(
        α_d, scale_height, aʲ, a⁰, a_min, a_max,
        z = 0, z_sfc = 0, c_R = 0, R_max = 0,
    )

Return the coefficient `d_c` [1/m] of the pairwise form drag between an updraft
of area fraction `aʲ` and the environment of area fraction `a⁰`,

    d_c = α_d / 2 * (1 / Rʲ + 1 / R⁰),
    Rʲ = plume_radius(H, aʲ, a_min, a_max, z, z_sfc, c_R, R_max),
    R⁰ = H √clamp(a⁰, 1 - a_max, 1),

so that the drag acceleration on the updraft is `a⁰ d_c (wʲ - w⁰) |wʲ - w⁰|`,
with `a⁰ = ρ̂⁰/ρ` the environment weight of the pairwise form drag. The length scale
of each subdomain is `H √a` with `H = scale_height`, and the harmonic mean of the
two gives the sum of inverse radii. The updraft radius `Rʲ`, with its
height-growing floor, is shared with the TKE-driven turbulent entrainment. The
environment is clamped from
below at `1 - a_max`, which keeps the coefficient finite if the updraft
velocity solve encounters an extrapolated `a⁰` outside `[0, 1]`.

Shared by the split EDMF column step (`column_physics/edmf_updraft_dynamics.jl`)
and the TKE return-to-isotropy source (the pressure-drag term of
`step_prognostic_tke!`),
so the kinetic energy the drag removes from the updraft is the energy the TKE
budget receives.
"""
@inline function pressure_drag_coefficient(
    α_d,
    scale_height,
    aʲ,
    a⁰,
    a_min,
    a_max,
    z = zero(aʲ),
    z_sfc = zero(aʲ),
    c_R = zero(aʲ),
    R_max = zero(aʲ),
)
    Rʲ = plume_radius(scale_height, aʲ, a_min, a_max, z, z_sfc, c_R, R_max)
    R⁰ = scale_height * sqrt(clamp(a⁰, 1 - a_max, one(a⁰)))
    return α_d / 2 * (1 / Rʲ + 1 / R⁰)
end

"""
    updraft_closure_consts(params)

The constants of the updraft pressure closure and area limits,
`(; α_b, α_d, a_min, a_max, c_R, R_max, scale_height)`.
"""
@inline function updraft_closure_consts(params)
    turbconv_params = CAP.turbconv_params(params)
    return (;
        α_b = CAP.pressure_normalmode_buoy_coeff1(turbconv_params),
        α_d = CAP.pressure_normalmode_drag_coeff(turbconv_params),
        a_min = CAP.min_area(turbconv_params),
        a_max = CAP.max_area(turbconv_params),
        c_R = CAP.pressure_drag_plume_radius_slope(turbconv_params),
        R_max = CAP.pressure_drag_plume_radius_max(turbconv_params),
        scale_height = CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params),
    )
end

"""
    plume_radius(scale_height, aʲ, a_min, a_max, z, z_sfc, c_R, R_max)

Radius [m] of an updraft of area fraction `aʲ`, the updraft length scale of the
form drag (`pressure_drag_coefficient`) and of the TKE-driven turbulent
entrainment (`turbulent_entrainment`),

    R = H √clamp(aʲ, a_lb, a_max),   a_lb = min(max(a_min, (R_min / H)²), a_max),
    R_min(z) = min(c_R max(0, z − z_sfc), R_max),

with `H = scale_height`: the radius grows at least linearly with height above
the surface at slope `c_R` up to `R_max` (`pressure_drag_plume_radius_slope`,
`pressure_drag_plume_radius_max`), and `a_lb = a_min` when either is `0`.
"""
@inline function plume_radius(scale_height, aʲ, a_min, a_max, z, z_sfc, c_R, R_max)
    R_min = min(c_R * max(zero(z), z - z_sfc), R_max)
    a_lb = min(max(a_min, (R_min / scale_height)^2), a_max)
    return scale_height * sqrt(clamp(aʲ, a_lb, a_max))
end

"""
    surface_mass_flux_coefficient(buoyancy_flux, z_i, ustar, a_s_max, c_u)

Effective surface area fraction of the convective mass flux entering the
EDMF updraft,

    a_s = a_s_max · w*³ / (w*³ + c_u · u*³),

where `w*³ = max(z_i · ⟨w'b'⟩_s, 0)` (`w*` is the Deardorff convective
velocity scale), `u*` is the friction velocity, and `c_u` is an
O(1) tuning coefficient setting the relative weight of shear vs.
buoyancy production in the blend (TOML key:
`EDMF_sfc_mass_flux_ustar_coeff`). The factor `w*³/(w*³+c_u·u*³)`
interpolates smoothly between free convection (`a_s → a_s_max`) and
shear-only conditions (`a_s → 0`). `a_s_max` is the asymptotic plume
area fraction in the free-convection limit. Used both to set the
surface mass flux magnitude (via `surface_mass_flux`) and to
specify the percentile range from which the high-tail buoyant scalar
values are sampled at the surface.
"""
@inline function surface_mass_flux_coefficient(
    buoyancy_flux,
    z_i,
    ustar,
    a_s_max,
    c_u,
)
    FT = typeof(ustar)
    w3 = max(z_i * buoyancy_flux, FT(0))
    return a_s_max * w3 / max(eps(FT), w3 + c_u * ustar^3)
end

"""
    surface_mass_flux(buoyancy_flux, ρ, z_i, ustar, a_s_max, c_u)

Surface EDMF updraft mass flux [kg/m²/s] entering the first cell:

    F_surf = a_s · ρ · w*,

with `a_s` given by `surface_mass_flux_coefficient` and
`w* = cbrt(max(z_i · ⟨w'b'⟩_s, 0))`. Returns zero in stable boundary
layers (`⟨w'b'⟩_s ≤ 0`).
"""
@inline function surface_mass_flux(buoyancy_flux, ρ, z_i, ustar, a_s_max, c_u)
    FT = typeof(ρ)
    w_star = cbrt(max(z_i * buoyancy_flux, FT(0)))
    a_s = surface_mass_flux_coefficient(buoyancy_flux, z_i, ustar, a_s_max, c_u)
    return a_s * ρ * w_star
end

"""
    condensate_rescale_ratio(q_cond, q_tot, ϵ)

Return the factor `min(1, q_tot / q_cond)` by which condensates that sum to
`q_cond` are multiplied so that they cannot exceed the total water `q_tot`, or
zero where `q_cond` or `q_tot` is not above `ϵ`. Applies alike to specific
humidities and to densities.
"""
@inline condensate_rescale_ratio(q_cond, q_tot, ϵ) =
    ifelse((q_cond > ϵ) & (q_tot > ϵ), min(one(ϵ), q_tot / q_cond), zero(ϵ))

"""
    enforce_grid_mean_microphysics_constraints!(Y, p, t)

Clip the grid-mean condensate tracers to non-negative values and rescale them
so their sum cannot exceed the available total moisture.

`ρq_lcl`, `ρq_icl`, `ρq_rai`, and `ρq_sno` are first floored at zero, then
rescaled by `condensate_rescale_ratio`, which removes condensate in cells with
no (or negative) total water.

Mutates `Y.c`; returns `nothing`. Called from
`enforce_physical_constraints!` for the 1M and 2M non-equilibrium
microphysics models.
"""
function enforce_grid_mean_microphysics_constraints!(Y, p, t)
    FT = eltype(p.params)
    (zero_FT, ϵ) = (zero(FT), ϵ_numerics(FT))
    DataLayouts.foreach_column(Y.c) do Yc
        ρq_lcl = @. max(zero_FT, Yc.ρq_lcl)
        ρq_icl = @. max(zero_FT, Yc.ρq_icl)
        ρq_rai = @. max(zero_FT, Yc.ρq_rai)
        ρq_sno = @. max(zero_FT, Yc.ρq_sno)
        ρq_cond = @. ρq_lcl + ρq_icl + ρq_rai + ρq_sno
        ratio = @. condensate_rescale_ratio(ρq_cond, Yc.ρq_tot, ϵ)
        @. Yc.ρq_lcl = ρq_lcl * ratio
        @. Yc.ρq_icl = ρq_icl * ratio
        @. Yc.ρq_rai = ρq_rai * ratio
        @. Yc.ρq_sno = ρq_sno * ratio
    end
    return nothing
end

"""
    negligible_updraft_ρa(FT)

Updraft mass per volume `ρa` [kg/m³] below which a cell counts as draft-free:
`ϵ_numerics(Float32) ≈ 2.3e-13` in every float type, so that runs in different
precisions classify the same cells as draft-free.
"""
@inline negligible_updraft_ρa(::Type{FT}) where {FT} = FT(ϵ_numerics(Float32))

"""
    enforce_edmf_updraft_constraints!(Y, p, t, turbconv_model)

Clip the prognostic PROPHET (`EDMFX` in code) updraft state to a physically
admissible range and relax degenerate updrafts toward the grid mean.

For each of the `n_prognostic_mass_flux_subdomains(turbconv_model)` updrafts:

  - `Y.c.sgsʲs.:(j).ρa` is clamped to `[0, ρʲ·a_max]`, i.e. the area fraction
    `ρa / ρʲ` to `[0, a_max]`, using the updraft density `ρʲ` and `a_max` from
    turbconv params.
  - The covariant³ component of `Y.f.sgsʲs.:(j).u₃` is clamped to be
    non-negative (updrafts do not descend), and is set to zero where the
    face-interpolated `ρa` is below `negligible_updraft_ρa`.
  - `mse` and `q_tot` are reset to their **grid-mean** values (`ᶜh_tot - ᶜK`
    and `specific(Y.c.ρq_tot, Y.c.ρ)`) where `ρa < negligible_updraft_ρa`;
    otherwise `q_tot` is floored at zero and bounded by `ρq_tot / ρa`, which
    enforces the subdomain mass bound `ρaʲ q_totʲ ≤ ρ q_tot`.
  - Each auto-discovered SGS tracer (microphysics species and passive tracers)
    is treated like `q_tot`: grid-mean value where `ρa` is negligible, else
    floored at zero and bounded by `ρχ / ρa`. This block is a no-op for the 0M
    microphysics model, where the grid-mean `ρχ` fields do not exist.
  - The subdomain condensate species are finally rescaled by a common
    factor so that `q_lclʲ + q_iclʲ + q_raiʲ + q_snoʲ ≤ q_totʲ`, mirroring
    the grid-mean `enforce_grid_mean_microphysics_constraints!`.

No-op when `n_prognostic_mass_flux_subdomains(turbconv_model) == 0` (e.g.
`EDOnlyEDMFX`). Mutates `Y.c.sgsʲs` and `Y.f.sgsʲs`; returns `nothing`. Called
from `enforce_physical_constraints!`.
"""
function enforce_edmf_updraft_constraints!(Y, p, t, turbconv_model)
    n = n_prognostic_mass_flux_subdomains(turbconv_model)
    n == 0 && return nothing
    (; ᶜh_tot, ᶜK, ᶜρʲs) = p.precomputed
    a_max = CAP.max_area(CAP.turbconv_params(p.params))
    χ_names = unrolled_filter(
        χ_name -> MatrixFields.has_field(Y.c, get_ρχ_name(χ_name)),
        sgs_tracer_names(Y),
    )
    (; microphysics_model, advection_test) = p.atmos
    drafts = unrolled_map(StaticOneTo(n)) do j
        @inline
        (Y.c.sgsʲs.:($j), Y.f.sgsʲs.:($j).u₃, ᶜρʲs.:($j))
    end
    DataLayouts.foreach_column(Y.c, drafts, ᶜh_tot, ᶜK) do Yc, drafts, ᶜh_tot, ᶜK
        (zero_FT, ϵ) = (zero(eltype(ᶜK)), ϵ_numerics(eltype(ᶜK)))
        ρa_min = negligible_updraft_ρa(eltype(ᶜK))
        for (ᶜsgsʲ, ᶠu₃ʲ, ᶜρʲ) in drafts
            # Clip the area fraction ρa/ρʲ to [0, a_max] using the updraft
            # density ρʲ, and the vertical velocity to non-negative values, with zero velocity
            # where the face-averaged ρa is below `ρa_min`.
            ᶜρa = @. clamp(ᶜsgsʲ.ρa, zero_FT, ᶜρʲ * a_max)
            @. ᶜsgsʲ.ρa = ᶜρa
            if !advection_test
                @. ᶠu₃ʲ = ifelse(
                    ᶠinterp(ᶜρa) < ρa_min,
                    C3(zero_FT),
                    C3(max(ᶠu₃ʲ.components.data.:1, zero_FT)),
                )
            end
            ᶜnegligible = @. ᶜρa < ρa_min
            @. ᶜsgsʲ.mse = ifelse(ᶜnegligible, ᶜh_tot - ᶜK, ᶜsgsʲ.mse)
            if !(microphysics_model isa DryModel)
                ᶜq_totʲ = @. ifelse(
                    ᶜnegligible,
                    specific(Yc.ρq_tot, Yc.ρ),
                    min(max(zero_FT, ᶜsgsʲ.q_tot), max(zero_FT, Yc.ρq_tot) / ᶜρa),
                )
                @. ᶜsgsʲ.q_tot = ᶜq_totʲ
                unrolled_foreach(χ_names) do χ_name
                    @inline
                    ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                    ᶜρχ = MatrixFields.get_field(Yc, get_ρχ_name(χ_name))
                    @. ᶜχʲ = ifelse(
                        ᶜnegligible,
                        specific(ᶜρχ, Yc.ρ),
                        min(max(zero_FT, ᶜχʲ), max(zero_FT, ᶜρχ) / ᶜρa),
                    )
                end
                if microphysics_model isa
                   Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
                    ᶜq_cond = @. ᶜsgsʲ.q_lcl + ᶜsgsʲ.q_icl + ᶜsgsʲ.q_rai + ᶜsgsʲ.q_sno
                    ᶜratio = @. condensate_rescale_ratio(ᶜq_cond, ᶜq_totʲ, ϵ)
                    @. ᶜsgsʲ.q_lcl *= ᶜratio
                    @. ᶜsgsʲ.q_icl *= ᶜratio
                    @. ᶜsgsʲ.q_rai *= ᶜratio
                    @. ᶜsgsʲ.q_sno *= ᶜratio
                end
            end
        end
    end
    return nothing
end

"""
    enforce_physical_constraints!(Y, p, t, atmos)

Enforce physical consistency of the state `Y` by dispatching to the constraint
helpers selected by the active microphysics and turbulence-convection models.

  - `enforce_grid_mean_microphysics_constraints!` runs for
    `NonEquilibriumMicrophysics1M` and `NonEquilibriumMicrophysics2M`, unless
    the Zhang–Shu limiter is active.
  - `enforce_edmf_updraft_constraints!` runs for `AbstractEDMF` when
    the `edmfx_filter` configuration flag is enabled
    (`atmos.edmfx_model.filter`); it is itself a no-op for models
    without prognostic mass-flux subdomains, such as `EDOnlyEDMFX`.

Mutates `Y`; returns `nothing`. Called from `constrain_state!` after each
timestepper stage.
"""
function enforce_physical_constraints!(Y, p, t, atmos::AtmosModel)
    # Grid-mean microphysics: non-negativity + condensate ≤ total moisture.
    if atmos.microphysics_model isa
       Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M} &&
       isnothing(p.numerics.zhang_shu_limiter)
        enforce_grid_mean_microphysics_constraints!(Y, p, t)
    end

    # EDMF updraft constraints: only active when the filter flag is enabled.
    # Each helper is a no-op for EDOnlyEDMFX (n_prognostic_mass_flux_subdomains == 0).
    if atmos.turbconv_model isa AbstractEDMF &&
       atmos.edmfx_model.filter
        enforce_edmf_updraft_constraints!(Y, p, t, atmos.turbconv_model)
    end

    return nothing
end

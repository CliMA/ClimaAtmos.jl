#####
##### Split column-physics step
#####
##### GPU-compatible (`DataLayouts.foreach_column`), `isbits`, zero-allocation
##### column-local implicit solvers for vertical diffusion, EDMF two-stream
##### transport, prognostic TKE, column water repair, and slab-ocean coupling.
#####

import StaticArrays as SA
import UnrolledUtilities: unrolled_any, unrolled_filter, unrolled_map

include(joinpath("column_physics", "column_solvers.jl"))
include(joinpath("column_physics", "vertical_diffusion.jl"))
include(joinpath("column_physics", "edmf_scalar_solves.jl"))
include(joinpath("column_physics", "edmf_updraft_dynamics.jl"))
include(joinpath("column_physics", "edmf_species_picard.jl"))
include(joinpath("column_physics", "edmf_updraft_sweep.jl"))
include(joinpath("column_physics", "edmf_step.jl"))
include(joinpath("column_physics", "tke.jl"))
include(joinpath("column_physics", "water_repair.jl"))
include(joinpath("column_physics", "slab_ocean.jl"))

function _refresh_1m_gridmean_sgs_moments!(Y, p)
    hasproperty(p.precomputed, :ᶜsgs_moments) || return nothing
    thermo_params = CAP.thermodynamics_params(p.params)
    is_edmf = p.atmos.turbconv_model isa PrognosticEDMFX
    (; ᶜρ_env, ᶜT_mean, ᶜq_mean, ᶜq_lcl, ᶜq_icl, ᶜq_precip) =
        cloud_env_state(Y, p, thermo_params, Val(is_edmf))
    zero_FT = zero(eltype(p.params))
    ᶜq_cloud = @. lazy(max(zero_FT, ᶜq_mean - ᶜq_precip))
    ᶜsgs_moments = p.precomputed.ᶜsgs_moments
    @. ᶜsgs_moments = _gridmean_sgs_moments(
        ᶜq_lcl + ᶜq_icl,
        ᶜq_cloud,
        TD.q_vap_saturation(thermo_params, ᶜT_mean, ᶜρ_env),
    )
    return nothing
end

"""
    refresh_pre_microphysics_thermo!(Y, p, t)

Refresh core velocities and thermodynamics (plus `PrognosticEDMFX` draft and
environment thermodynamics) after column turbulence and
`repair_column_water_conservatively!`, prior to coupled microphysics and
sedimentation:

  - When `!not_quadrature(p.atmos.sgs_quadrature)`, updates SGS quadrature
    variances, moments, and cloud fraction (`set_covariance_cache_and_cloud_fraction!`).
  - When `p.atmos.sgs_quadrature` is grid-mean/absent and
    `p.atmos.cloud_model isa Union{QuadratureCloud, MLCloud}`, refreshes
    `ᶜsgs_moments`, `ᶜcloud_fraction`, and `ᶜprecip_frac`.
  - When `p.atmos.cloud_model isa GridScaleCloud`, updates `0`/`1`
    `ᶜcloud_fraction` and grid-mean `ᶜsgs_moments` (if present).
  - Otherwise, refreshes grid-mean `ᶜsgs_moments` (if present).

Skips surface condition updates and mixing-length updates so realized turbulent
surface fluxes stay intact.
"""
function refresh_pre_microphysics_thermo!(Y, p, t)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    if !not_quadrature(p.atmos.sgs_quadrature)
        set_covariance_cache_and_cloud_fraction!(Y, p)
    elseif hasproperty(p.precomputed, :ᶜsgs_moments) &&
           p.atmos.cloud_model isa Union{QuadratureCloud, MLCloud}
        thermo_params = CAP.thermodynamics_params(p.params)
        is_edmf = p.atmos.turbconv_model isa PrognosticEDMFX
        env_state = cloud_env_state(Y, p, thermo_params, Val(is_edmf))
        set_sgs_moments_and_cloud_fraction!(Y, p, env_state)
        set_precip_fraction!(Y, p, env_state.ᶜq_precip)
    elseif p.atmos.cloud_model isa GridScaleCloud
        set_cloud_fraction!(
            Y,
            p,
            p.atmos.microphysics_model,
            p.atmos.cloud_model,
        )
        _refresh_1m_gridmean_sgs_moments!(Y, p)
    elseif hasproperty(p.precomputed, :ᶜsgs_moments)
        _refresh_1m_gridmean_sgs_moments!(Y, p)
    end
    return nothing
end

"""
    column_physics_substeps(turbconv_model, numerics, Δt)

Number of equal substeps into which `step_column_physics!` divides the step
`Δt` [s]: `ceil(Δt / numerics.dt_physics_substep)` under `PrognosticEDMFX`,
and one otherwise. The substep bounds the splitting error between updraft
ascent and detrainment and the condensation and sedimentation of the
microphysics.
"""
column_physics_substeps(::PrognosticEDMFX, numerics, Δt) =
    max(1, ceil(Int, Δt / oftype(Δt, numerics.dt_physics_substep)))
column_physics_substeps(_, numerics, Δt) = 1

# Apply the updraft filter of `PrognosticEDMFX` (`edmfx_model.filter`) to the
# state the water repair produced.
function _filter_edmf_updrafts!(Y, p, t)
    (; turbconv_model, edmfx_model) = p.atmos
    turbconv_model isa PrognosticEDMFX || return nothing
    edmfx_model.filter &&
        enforce_edmf_updraft_constraints!(Y, p, t, turbconv_model)
    record_realized_increment!(Y, p, :fixer)
    return nothing
end

# Whether the substep mean of the surface stress is accumulated: with
# `PrognosticEDMFX` (which allocates the accumulator) and a surface flux
# scheme that computes the stress.
@inline _accumulates_surface_stress(p) =
    !p.atmos.disable_surface_flux_tendency &&
    p.atmos.surface.flux_scheme !== nothing &&
    !(p.scratch.temp_sfc_uₕ_level isa Tuple{})

# Whether the substep mean of the surface scalar fluxes is accumulated: with
# `PrognosticEDMFX` (which allocates the accumulators) and a standalone surface
# flux scheme.
@inline _accumulates_surface_scalar_fluxes(p) =
    !p.atmos.disable_surface_flux_tendency &&
    p.atmos.surface.flux_scheme !== nothing &&
    !(p.scratch.temp_sfc_q_level isa Tuple{})

"""
    accumulate_substep_mean_surface_fluxes!(p, m, n_sub)

After substep `m` of `n_sub`, add the realized surface stress, standalone
surface moisture and enthalpy fluxes, and bottom precipitation fluxes of the
substep to their step means with weight `1 / n_sub`, and after the last substep
store the means in `p.precomputed` (`sfc_conditions.ρ_flux_uₕ`,
`sfc_conditions.ρ_flux_q_tot`, `sfc_conditions.ρ_flux_h_tot`,
`surface_rain_flux`, `surface_snow_flux`,
`col_integrated_precip_energy_tendency`). With a single substep, the fluxes in
`p.precomputed` already are the step means.
"""
function accumulate_substep_mean_surface_fluxes!(p, m, n_sub)
    n_sub == 1 && return nothing
    FT = eltype(p.params)
    inv_n = inv(FT(n_sub))
    (; surface_rain_flux, surface_snow_flux, sfc_conditions) = p.precomputed
    has_precip_energy =
        hasproperty(p.precomputed, :col_integrated_precip_energy_tendency)
    rain_mean = p.scratch.temp_field_level
    snow_mean = p.scratch.temp_field_level_2
    energy_mean = p.scratch.temp_field_level_3
    stress_mean = p.scratch.temp_sfc_uₕ_level
    q_mean = p.scratch.temp_sfc_q_level
    h_mean = p.scratch.temp_sfc_h_level
    has_stress = _accumulates_surface_stress(p)
    has_scalar = _accumulates_surface_scalar_fluxes(p)
    if m == 1
        fill!(rain_mean, zero(FT))
        fill!(snow_mean, zero(FT))
        has_precip_energy && fill!(energy_mean, zero(FT))
        has_stress && fill!(parent(stress_mean), zero(FT))
        if has_scalar
            fill!(parent(q_mean), zero(FT))
            fill!(parent(h_mean), zero(FT))
        end
    end
    @. rain_mean += inv_n * surface_rain_flux
    @. snow_mean += inv_n * surface_snow_flux
    if has_precip_energy
        @. energy_mean +=
            inv_n * p.precomputed.col_integrated_precip_energy_tendency
    end
    if has_stress
        @. stress_mean += inv_n * sfc_conditions.ρ_flux_uₕ
    end
    if has_scalar
        @. q_mean += inv_n * sfc_conditions.ρ_flux_q_tot
        @. h_mean += inv_n * sfc_conditions.ρ_flux_h_tot
    end
    if m == n_sub
        surface_rain_flux .= rain_mean
        surface_snow_flux .= snow_mean
        if has_precip_energy
            p.precomputed.col_integrated_precip_energy_tendency .= energy_mean
        end
        if has_stress
            sfc_conditions.ρ_flux_uₕ .= stress_mean
        end
        if has_scalar
            sfc_conditions.ρ_flux_q_tot .= q_mean
            sfc_conditions.ρ_flux_h_tot .= h_mean
        end
    end
    return nothing
end

"""
    save_surface_scalar_flux_demand!(p, n_sub)

Before the first of `n_sub > 1` substeps, store the standalone surface moisture
and enthalpy fluxes of `p.precomputed.sfc_conditions` in `p.scratch`. A substep
overwrites them with the fluxes it realizes, which
`_cap_standalone_sfc_moisture_flux!` limits by the water of the bottom cell;
`restore_surface_scalar_flux_demand!` resets them for the next substep.
"""
function save_surface_scalar_flux_demand!(p, n_sub)
    (n_sub > 1 && _accumulates_surface_scalar_fluxes(p)) || return nothing
    (; sfc_conditions) = p.precomputed
    p.scratch.temp_sfc_q_demand_level .= sfc_conditions.ρ_flux_q_tot
    p.scratch.temp_sfc_h_demand_level .= sfc_conditions.ρ_flux_h_tot
    return nothing
end

"""
    restore_surface_scalar_flux_demand!(p)

Between two substeps, reset the standalone surface moisture and enthalpy fluxes
of `p.precomputed.sfc_conditions` to the values that
`save_surface_scalar_flux_demand!` stored, so that every substep limits the
flux of the start of the step by the water its own bottom cell holds.
"""
function restore_surface_scalar_flux_demand!(p)
    _accumulates_surface_scalar_fluxes(p) || return nothing
    (; sfc_conditions) = p.precomputed
    sfc_conditions.ρ_flux_q_tot .= p.scratch.temp_sfc_q_demand_level
    sfc_conditions.ρ_flux_h_tot .= p.scratch.temp_sfc_h_demand_level
    return nothing
end

"""
    refresh_closures_between_substeps!(Y, p, t)

Between two `PrognosticEDMFX` column-physics substeps, apply the physical
constraints to the state and refresh the cache fields the next substep reads:
thermodynamics, the slab ocean surface temperature, the EDMF explicit and draft
closures, the SGS covariances and cloud fraction, the eddy diffusivities, and
the mixing length. The surface conditions keep the values of the start of the
step (`restore_surface_scalar_flux_demand!` for the scalar fluxes).
"""
function refresh_closures_between_substeps!(Y, p, t)
    enforce_physical_constraints!(Y, p, t, p.atmos)
    record_realized_increment!(Y, p, :fixer)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    set_slab_surface_temperature!(Y, p)
    set_column_closures!(Y, p, t)
    return nothing
end

"""
    step_column_physics!(
        Y,
        p,
        t,
        Δt;
        ᶠF̃ = nothing,
        refresh_final_diffusivities::Bool = true,
        advance_gm_flux::Bool = false,
    )

Advance column turbulence, convection, microphysics, sedimentation, and slab
ocean exchange over `Δt` [s] by Lie splitting: each operator acts on the state
the previous one produced. `t` is the time of the state `Y` that the step
produces (`t + dt` in `post_ark_step!`) and labels every cache
refresh of the step, including those between substeps. `ᶠF̃` is the resolved
vertical mass flux of `step_vertical_scalar_transport!` (`nothing` for the
grid-mean velocity in `p.precomputed`). When `advance_gm_flux` is `false`, the
resolved transport of the grid-mean scalars has already run, and the two-stream
EDMF sweep carries the draft mass flux relative to `ᶠF̃`. When it is `true`,
the caller has run `step_vertical_scalar_transport!` with
`skip_edmf_scalars = true`, so that `Y.c.ρ` and the draft-carried scalars hold
their pre-transport values, and the sweep carries the full `ᶠF̃` as the draft
flux `F¹` plus the environment flux `F⁰ = ᶠF̃ - F¹`, advancing `ρ` with it.
When `refresh_final_diffusivities` is `true`, `step_prognostic_tke!`
refreshes face diffusivities (`ᶠK_h`, `ᶠK_u`, `ᶠbuoygrad`) after the last
substep; callers that perform an end-of-step cache refresh immediately
afterward (such as `step_post_ark_physics!`) can pass `false` to skip that
refresh.

`PrognosticEDMFX` takes `column_physics_substeps` equal substeps of at most
`p.atmos.numerics.dt_physics_substep`, refreshing the closures between them
(`refresh_closures_between_substeps!`) and storing the step means of the
realized surface stress, standalone surface moisture and enthalpy fluxes, and
bottom precipitation fluxes in `p.precomputed`
(`accumulate_substep_mean_surface_fluxes!`). All other models take one step.
Under `DryModel`, the microphysics operators are skipped and the surface
precipitation fluxes stay zero.
"""
function step_column_physics!(
    Y,
    p,
    t,
    Δt;
    ᶠF̃ = nothing,
    refresh_final_diffusivities::Bool = true,
    advance_gm_flux::Bool = false,
)
    (; turbconv_model, microphysics_model, numerics) = p.atmos
    FT = Spaces.undertype(axes(Y.c))
    Δt_ft = FT(Δt)
    Δt_ft <= zero(FT) && return nothing
    is_edmf = turbconv_model isa PrognosticEDMFX
    is_moist = !(microphysics_model isa DryModel)
    n_sub = column_physics_substeps(turbconv_model, numerics, Δt_ft)
    Δt_sub = Δt_ft / FT(n_sub)

    save_surface_scalar_flux_demand!(p, n_sub)
    for m in 1:n_sub
        # EDMF two-stream transport (`PrognosticEDMFX`): updraft momentum,
        # area, and scalars, grid-mean scalars and momentum, with surface
        # fluxes. Reads the closures and surface conditions in `p.precomputed`.
        step_edmf_and_env_turbulence!(
            Y,
            p,
            t,
            Δt_sub;
            ᶠF̃,
            couple_updraft_condensation = true,
            advance_gm_flux,
        )
        # Vertical diffusion (all other models): grid-mean momentum and
        # scalars, with surface fluxes. Reads the same cache fields.
        step_vertical_diffusion_and_surface!(Y, p, t, Δt_sub)
        # TKE: diffusion, production, and dissipation of `ρtke` from the
        # diffused state; refreshes the eddy diffusivities after the last
        # substep when requested.
        step_prognostic_tke!(
            Y,
            p,
            Δt_sub;
            refresh_diffusivities = refresh_final_diffusivities && m == n_sub,
        )
        # Slab ocean: `Y.sfc` takes up the realized turbulent surface fluxes.
        _step_slab_ocean_turbulent!(Y, p, Δt_sub)
        record_realized_increment!(Y, p, :turb)

        # Water repair: removes negative condensate and vapor conservatively
        # within each column (`p.precomputed.ᶜK` is already current from the
        # preceding momentum update or cache refresh).
        repair_column_water_conservatively!(Y, p; refresh_kinetic = false)
        record_realized_increment!(Y, p, :wrepair)
        _filter_edmf_updrafts!(Y, p, t)

        # Thermodynamics and cloud fraction of the repaired state, which the
        # microphysics reads.
        refresh_pre_microphysics_thermo!(Y, p, t)
        if is_moist
            # Microphysics and sedimentation: cloud and precipitation sources
            # and fallout; writes the bottom precipitation fluxes.
            step_coupled_microphysics_sedimentation!(
                Y,
                p,
                Δt_sub;
                skip_updraft_cloud_formation = is_edmf,
                diag_weight = inv(FT(n_sub)),
                diag_reset = m == 1,
            )
            # Slab ocean: `Y.sfc` takes up the realized precipitation fluxes.
            _step_slab_ocean_precip!(Y, p, Δt_sub)
            record_realized_increment!(Y, p, :micro)
            # Post-microphysics water repair: guards against any residual
            # negative `ρq_tot` or vapor left by microphysics and sedimentation.
            repair_column_water_conservatively!(Y, p; refresh_kinetic = false)
            record_realized_increment!(Y, p, :wrepair)
        end

        accumulate_substep_mean_surface_fluxes!(p, m, n_sub)
        if m < n_sub
            restore_surface_scalar_flux_demand!(p)
            refresh_closures_between_substeps!(Y, p, t)
        end
    end

    # Thermodynamics of the final state, for the post-step constraints.
    is_moist && set_implicit_precomputed_quantities_core!(Y, p, t)
    return nothing
end

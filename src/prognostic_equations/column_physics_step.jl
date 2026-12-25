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
    refresh_pre_microphysics_thermo!(Y, p, t; refresh_hgrad::Bool = true)

Refresh core velocities and thermodynamics (plus `PrognosticEDMFX` draft and
environment thermodynamics) after column turbulence and
`repair_column_water_conservatively!`, prior to coupled microphysics and
sedimentation:

  - When `!not_quadrature(p.atmos.sgs_quadrature)`, updates SGS quadrature
    variances, moments, and cloud fraction
    (`set_covariance_cache_and_cloud_fraction!`), forwarding `refresh_hgrad`.
  - When `p.atmos.sgs_quadrature` is grid-mean/absent and
    `p.atmos.cloud_model isa Union{QuadratureCloud, MLCloud}`, refreshes
    `ᶜsgs_moments`, `ᶜcloud_fraction`, and `ᶜprecip_frac`.
  - When `p.atmos.cloud_model isa GridScaleCloud`, updates `0`/`1`
    `ᶜcloud_fraction` and grid-mean `ᶜsgs_moments` (if present).
  - Otherwise, refreshes grid-mean `ᶜsgs_moments` (if present).

Skips surface condition updates and mixing-length updates so realized turbulent
surface fluxes stay intact.
"""
function refresh_pre_microphysics_thermo!(Y, p, t; refresh_hgrad::Bool = true)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    if !not_quadrature(p.atmos.sgs_quadrature)
        set_covariance_cache_and_cloud_fraction!(Y, p; refresh_hgrad)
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

"""
    microphysics_substep_stride(numerics, Δt, n_sub)

Number of column-physics substeps in a full microphysics interval across
`n_sub` substeps of `Δt` [s]: `1` when `numerics.dt_microphysics_substep` is
`nothing`, and otherwise the largest integer `stride ∈ 1:n_sub` with
`stride * (Δt / n_sub) <= dt_microphysics_substep`
(clamped to `1` when `dt_microphysics_substep < Δt / n_sub` and to `n_sub` when
`dt_microphysics_substep >= Δt`). Each microphysics interval spans at most
`stride` column-physics substeps and therefore has duration at most
`max(Δt / n_sub, dt_microphysics_substep)`.
"""
function microphysics_substep_stride(numerics, Δt, n_sub::Int)
    dt_m = numerics.dt_microphysics_substep
    isnothing(dt_m) && return 1
    dt_m_ft = oftype(Δt, dt_m)
    dt_m_ft >= Δt && return n_sub
    Δt_sub = Δt / oftype(Δt, n_sub)
    return Int(clamp(floor(dt_m_ft / Δt_sub), one(Δt), oftype(Δt, n_sub)))
end

"""
    microphysics_substeps(numerics, Δt, n_sub)

Number of microphysics intervals inside `step_column_physics!` over `Δt` [s]
across `n_sub` column-physics substeps:
`cld(n_sub, microphysics_substep_stride(numerics, Δt, n_sub))`. This equals the
number of coupled microphysics-sedimentation calls under `LieColumnSplitting`;
under `StrangColumnSplitting`, an opening half-step adds one call (`K + 1`).
"""
microphysics_substeps(numerics, Δt, n_sub::Int) =
    cld(n_sub, microphysics_substep_stride(numerics, Δt, n_sub))

"""
    column_microphysics_call(splitting, m, n_sub, stride, Δt, elapsed)

Return the duration [s] and the step-mean weight of the coupled
microphysics-sedimentation call that `step_column_physics!` takes after `m`
turbulence-convection substeps, or `nothing` where the schedule has no call.

Under `LieColumnSplitting`, a call follows every `stride` substeps and the last
substep, and spans the substeps since the previous call. Under
`StrangColumnSplitting`, an opening call (`m = 0`) takes half of the first
microphysics interval, each interior call the closing half of its interval and
the opening half of the next, and the final call the remainder `Δt - elapsed`,
which absorbs the roundoff of the earlier durations.

# Arguments

  - `splitting`: `LieColumnSplitting()` or `StrangColumnSplitting()`.
  - `m`: Number of completed substeps; `0` before the first substep.
  - `n_sub`: Number of substeps of the step (`column_physics_substeps`).
  - `stride`: Number of substeps in a full microphysics interval
    (`microphysics_substep_stride`).
  - `Δt`: Duration of the step [s].
  - `elapsed`: Sum of the durations of the earlier calls of the step [s].

# Returns

`(duration, weight)` with `weight = duration / Δt`, or `nothing`.
"""
@inline function column_microphysics_call(
    ::LieColumnSplitting, m, n_sub, stride, Δt, elapsed,
)
    FT = typeof(Δt)
    (m == 0 || (m != n_sub && m % stride != 0)) && return nothing
    n_span = m - stride * fld(m - 1, stride)
    duration = n_span == n_sub ? Δt : Δt / FT(n_sub) * FT(n_span)
    return (duration, FT(n_span) / FT(n_sub))
end
@inline function column_microphysics_call(
    ::StrangColumnSplitting, m, n_sub, stride, Δt, elapsed,
)
    FT = typeof(Δt)
    m != n_sub && m % stride != 0 && return nothing
    interval = Δt / FT(n_sub) * FT(stride)
    duration = if m == 0
        (stride == n_sub ? Δt : interval) / 2
    elseif m == n_sub
        Δt - elapsed
    else
        # Merge the closing half of this interval with the opening half of
        # the next, which may be shorter than a full interval.
        next_interval = m + stride < n_sub ? interval : Δt - FT(m ÷ stride) * interval
        (interval + next_interval) / 2
    end
    return (duration, duration / Δt)
end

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

# Whether the substep mean of the surface stress is accumulated: whenever
# surface momentum fluxes are enabled and `PrognosticEDMFX` allocates the
# accumulator (both standalone and coupled runs write back the realized Robin
# stress to `sfc_conditions.ρ_flux_uₕ`).
@inline _accumulates_surface_stress(p) =
    !p.atmos.disable_surface_flux_tendency &&
    !disable_momentum_vertical_diffusion(p.atmos.vertical_diffusion) &&
    !(p.scratch.temp_sfc_uₕ_level isa Tuple{})

# Whether the substep mean of the surface scalar fluxes is accumulated: with
# `PrognosticEDMFX` (which allocates the accumulators) and a standalone surface
# flux scheme.
@inline _accumulates_surface_scalar_fluxes(p) =
    !p.atmos.disable_surface_flux_tendency &&
    p.atmos.surface.flux_scheme !== nothing &&
    !(p.scratch.temp_sfc_q_level isa Tuple{})

# Weighted substep accumulator (`mean = w * flux` on `reset`, `mean += w * flux`
# otherwise, and copy back into `flux` on `finalize`).
@inline function _accumulate_mean!(mean, flux, w, reset::Bool, finalize::Bool)
    if reset
        @. mean = w * flux
    else
        @. mean += w * flux
    end
    if finalize
        flux .= mean
    end
    return nothing
end

"""
    accumulate_substep_mean_precip_fluxes!(p, w, reset, finalize)

Add the bottom precipitation fluxes (`surface_rain_flux`, `surface_snow_flux`,
and `col_integrated_precip_energy_tendency` when present) to their step-mean
accumulators in `p.scratch` with weight `w`. Starts the sum when `reset` is
`true` and copies the means back into `p.precomputed` when `finalize` is `true`.
"""
function accumulate_substep_mean_precip_fluxes!(p, w, reset::Bool, finalize::Bool)
    FT = eltype(p.params)
    w_ft = FT(w)
    (; surface_rain_flux, surface_snow_flux) = p.precomputed
    _accumulate_mean!(
        p.scratch.temp_precip_rain_level, surface_rain_flux, w_ft, reset, finalize,
    )
    _accumulate_mean!(
        p.scratch.temp_precip_snow_level, surface_snow_flux, w_ft, reset, finalize,
    )
    if hasproperty(p.precomputed, :col_integrated_precip_energy_tendency)
        _accumulate_mean!(
            p.scratch.temp_precip_energy_level,
            p.precomputed.col_integrated_precip_energy_tendency,
            w_ft,
            reset,
            finalize,
        )
    end
    if hasproperty(p.precomputed, :surface_updraft_precip_flux)
        _accumulate_mean!(
            p.scratch.temp_precip_up_level,
            p.precomputed.surface_updraft_precip_flux,
            w_ft,
            reset,
            finalize,
        )
        _accumulate_mean!(
            p.scratch.temp_precip_env_level,
            p.precomputed.surface_env_precip_flux,
            w_ft,
            reset,
            finalize,
        )
        _accumulate_mean!(
            p.scratch.temp_precip_sh_level,
            p.precomputed.surface_shaft_precip_flux,
            w_ft,
            reset,
            finalize,
        )
    end
    return nothing
end

"""
    accumulate_substep_mean_surface_fluxes!(p, m, n_sub)

After substep `m` of `n_sub`, add the realized surface stress and standalone
surface moisture and enthalpy fluxes of the substep to their step means with
weight `1 / n_sub`. After the last substep (`m == n_sub`), store the means in
`p.precomputed.sfc_conditions` (`ρ_flux_uₕ`, `ρ_flux_q_tot`, `ρ_flux_h_tot`).
With a single substep, the fluxes in `p.precomputed` already are the step
means. Precipitation fluxes are averaged separately by
`accumulate_substep_mean_precip_fluxes!`.
"""
function accumulate_substep_mean_surface_fluxes!(p, m, n_sub)
    n_sub == 1 && return nothing
    FT = eltype(p.params)
    inv_n = inv(FT(n_sub))
    reset = m == 1
    finalize = m == n_sub
    (; sfc_conditions) = p.precomputed
    if _accumulates_surface_stress(p)
        _accumulate_mean!(
            p.scratch.temp_sfc_uₕ_level,
            sfc_conditions.ρ_flux_uₕ,
            inv_n,
            reset,
            finalize,
        )
    end
    if _accumulates_surface_scalar_fluxes(p)
        _accumulate_mean!(
            p.scratch.temp_sfc_q_level,
            sfc_conditions.ρ_flux_q_tot,
            inv_n,
            reset,
            finalize,
        )
        _accumulate_mean!(
            p.scratch.temp_sfc_h_level,
            sfc_conditions.ρ_flux_h_tot,
            inv_n,
            reset,
            finalize,
        )
    end
    return nothing
end

"""
    save_surface_scalar_flux_demand!(p, n_sub)

Before the first of `n_sub > 1` substeps, store the standalone surface moisture
and enthalpy fluxes of `p.precomputed.sfc_conditions` in `p.scratch`. A substep
overwrites them with the fluxes it realizes, which
`_cap_standalone_surface_moisture_flux!` limits by the water of the bottom cell;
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
constraints to the state and refresh the column-local cache fields the next
substep reads: thermodynamics, the slab ocean surface temperature, the EDMF
explicit and draft closures, the SGS covariances and cloud fraction, the eddy
diffusivities, and the mixing length. The surface conditions keep the values of
the start of the step (`restore_surface_scalar_flux_demand!` for the scalar
fluxes), and the horizontal-gradient invariants of the geometric SGS variance
reuse the DSSed values stored by `set_precomputed_quantities!` in
`step_post_ark_physics!` so the substep loop performs no horizontal gradients
or MPI halo exchanges.
"""
function refresh_closures_between_substeps!(Y, p, t)
    enforce_physical_constraints!(Y, p, t, p.atmos)
    record_realized_increment!(Y, p, :fixer)
    set_implicit_precomputed_quantities_core!(Y, p, t)
    set_slab_surface_temperature!(Y, p)
    set_column_closures!(Y, p, t; refresh_hgrad = false)
    return nothing
end

"""
    step_column_microphysics_and_repair!(
        Y, p, t, Δt_micro, w_micro;
        is_first, is_last, accumulate_precip,
    )

Advance `Y` by one coupled microphysics-sedimentation call of
`step_column_physics!` and the operators that follow it: the precipitation
uptake of the slab ocean and the conservative water repair. Returns `nothing`.

The call refreshes the thermodynamics and the cloud fraction that the
microphysics reads (`refresh_pre_microphysics_thermo!`) and writes the bottom
precipitation fluxes of `p.precomputed`. The updraft sweep omits the sources
that `step_edmf_and_env_turbulence!` couples to the updraft solve
(`skip_coupled_updraft_sources = true`).

# Arguments

  - `Y`, `p`, `t`: State, cache, and time of the state that the step produces.
  - `Δt_micro`: Duration of the call [s].
  - `w_micro`: Weight of the call in the step means, `Δt_micro` over the
    duration of the step [-].

# Keyword Arguments

  - `is_first`: Whether this is the first call of the step, which resets the
    step-mean diagnostics and starts the sums of the precipitation fluxes.
  - `is_last`: Whether this is the last call of the step, which stores the
    step-mean precipitation fluxes.
  - `accumulate_precip`: Whether to accumulate the step means of the bottom
    precipitation fluxes (`accumulate_substep_mean_precip_fluxes!`). `false`
    for a step with a single call, whose fluxes are the step means.
"""
function step_column_microphysics_and_repair!(
    Y,
    p,
    t,
    Δt_micro,
    w_micro;
    is_first::Bool,
    is_last::Bool,
    accumulate_precip::Bool,
)
    # Thermodynamics and cloud fraction of the repaired state, which the
    # microphysics reads, reusing the start-of-step horizontal-gradient
    # invariants so the substep loop stays column-local.
    refresh_pre_microphysics_thermo!(Y, p, t; refresh_hgrad = false)
    # Microphysics and sedimentation: cloud and precipitation sources and
    # fallout; writes the bottom precipitation fluxes.
    step_coupled_microphysics_sedimentation!(
        Y,
        p,
        Δt_micro;
        skip_coupled_updraft_sources = true,
        diag_weight = w_micro,
        diag_reset = is_first,
    )
    # Slab ocean: `Y.sfc` takes up the realized precipitation fluxes.
    _step_slab_ocean_precipitation!(Y, p, Δt_micro)
    record_realized_increment!(Y, p, :micro)
    # Post-microphysics water repair: guards against any residual negative
    # `ρq_tot` or vapor left by microphysics and sedimentation.
    repair_column_water_conservatively!(Y, p; refresh_kinetic = false)
    record_realized_increment!(Y, p, :wrepair)
    accumulate_precip &&
        accumulate_substep_mean_precip_fluxes!(p, w_micro, is_first, is_last)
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
ocean exchange over `Δt` [s] by operator splitting: each operator acts on the
state the previous one produced. `t` is the time of the state `Y` that the step
produces (`t + dt` in `post_ark_step!`) and labels every cache
refresh of the step, including those between substeps. `ᶠF̃` is the resolved
vertical mass flux of `step_vertical_scalar_transport!` (`nothing` for the
grid-mean velocity in `p.precomputed`). When `advance_gm_flux` is `false`, the
resolved transport of the grid-mean scalars has already run, and the two-stream
EDMF sweep carries the draft mass flux relative to `ᶠF̃`. When it is `true`,
the caller has run `step_vertical_scalar_transport!` with
`skip_edmf_scalars = true`, so that `Y.c.ρ` and all grid-mean scalars hold
their pre-transport values, and the sweep carries the full `ᶠF̃` as the draft
flux `F¹` plus the environment flux `F⁰ = ᶠF̃ - F¹`, advancing `ρ` (along with
`ρtke` and any grid-mean-only tracers absent from `sgsʲs.:(1)`) on each substep.
When `refresh_final_diffusivities` is `true`, `step_prognostic_tke!`
refreshes face diffusivities (`ᶠK_h`, `ᶠK_u`, `ᶠbuoygrad`) after the last
substep; callers that perform an end-of-step cache refresh immediately
afterward (such as `step_post_ark_physics!`) can pass `false` to skip that
refresh.

`PrognosticEDMFX` takes `column_physics_substeps` equal substeps of at most
`p.atmos.numerics.dt_physics_substep`, refreshing the column-local closures
between them (`refresh_closures_between_substeps!`). For moist models,
groups of `microphysics_substep_stride` substeps (or fewer in the last group)
form `K = microphysics_substeps` intervals of durations `h_1, …, h_K`. The
schedule of the coupled microphysics-sedimentation calls follows
`p.atmos.numerics.column_physics_splitting`:

  - `LieColumnSplitting`: one call of `h_j` after interval `j` (`K` calls).
  - `StrangColumnSplitting`: a call of `h_1 / 2` before the first substep, a
    call of `(h_j + h_{j+1}) / 2` after interval `j < K`, and a call of `h_K / 2`
    after the last substep (`K + 1` calls).

The step means of the bottom precipitation fluxes, weighted by the call
durations, are stored in `p.precomputed`
(`accumulate_substep_mean_precip_fluxes!`) alongside the equal-weighted step
means of the realized surface stress and standalone surface scalar fluxes
(`accumulate_substep_mean_surface_fluxes!`). Both
`refresh_pre_microphysics_thermo!` and `refresh_closures_between_substeps!`
reuse the start-of-step DSSed horizontal-gradient invariants set by
`set_precomputed_quantities!` in `step_post_ark_physics!`, keeping
`step_column_physics!` column-local for all turbulence configurations. All
other turbulence-convection models take one step with one microphysics call.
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
    stride = microphysics_substep_stride(numerics, Δt_ft, n_sub)
    Δt_sub = Δt_ft / FT(n_sub)
    # Models without microphysics intervals take one call after the step.
    splitting =
        is_edmf && is_moist ? numerics.column_physics_splitting : LieColumnSplitting()
    # A single Lie call writes the bottom precipitation fluxes of the step.
    accumulate_precip = splitting isa StrangColumnSplitting || stride < n_sub

    save_surface_scalar_flux_demand!(p, n_sub)
    Δt_micro_elapsed = zero(FT)
    opening =
        column_microphysics_call(splitting, 0, n_sub, stride, Δt_ft, Δt_micro_elapsed)
    if !isnothing(opening)
        Δt_micro, w_micro = opening
        Δt_micro_elapsed += Δt_micro
        repair_column_water_conservatively!(Y, p; refresh_kinetic = false)
        record_realized_increment!(Y, p, :wrepair)
        _filter_edmf_updrafts!(Y, p, t)
        step_column_microphysics_and_repair!(
            Y, p, t, Δt_micro, w_micro;
            is_first = true, is_last = false, accumulate_precip,
        )
        refresh_closures_between_substeps!(Y, p, t)
    end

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

        call = column_microphysics_call(
            splitting, m, n_sub, stride, Δt_ft, Δt_micro_elapsed,
        )
        if is_moist && !isnothing(call)
            Δt_micro, w_micro = call
            is_first = iszero(Δt_micro_elapsed)
            Δt_micro_elapsed += Δt_micro
            step_column_microphysics_and_repair!(
                Y, p, t, Δt_micro, w_micro;
                is_first, is_last = m == n_sub, accumulate_precip,
            )
        end

        accumulate_substep_mean_surface_fluxes!(p, m, n_sub)
        if m < n_sub
            restore_surface_scalar_flux_demand!(p)
            refresh_closures_between_substeps!(Y, p, t)
        end
    end

    # Thermodynamics of the final state for post-step constraints (and cloud
    # fraction for `DryModel`, which skips the microphysics branch above).
    if is_moist
        set_implicit_precomputed_quantities_core!(Y, p, t)
    else
        refresh_pre_microphysics_thermo!(Y, p, t; refresh_hgrad = false)
    end
    return nothing
end

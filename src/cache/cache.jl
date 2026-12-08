# Mutable (with const fields) so that closures and containers hold a pointer to the cache
# instead of an inline copy, which is much cheaper to compile.

"""
    AtmosCache

Cache of preallocated fields and model settings passed as `p` to every tendency
function, callback, and diagnostic.

The cache is built once by `build_cache` and mutated in place thereafter: no
`Field` may be allocated inside a tendency or cache setter (use `p.scratch` or
lazy broadcasting instead). Entries of `p.precomputed` are refreshed from the
current state `Y` by the `set_*_precomputed_quantities!` family of functions
(see `set_precomputed_quantities!`); entries of `p.scratch` hold no persistent
state and may be overwritten by any function, except the stage-weighted surface
precipitation accumulator (`precip_stage_idx` and the `*_accum` fields), which
carries the fluxes of the last completed step (see
`seed_precip_stage_accumulator!`).

# Fields

  - `dt`: Simulation timestep, also used by callbacks and tendencies [s].
  - `atmos`: The physics of the `AtmosModel`. `build_cache` stores
    `physics_only(atmos)` here, so the cached model carries no grid,
    parameters, or setup.
  - `numerics`: Limiters (quasi-monotone, tracer-nonnegativity, vertical water borrowing).
  - `params`: The `ClimaAtmosParameters` used by the model.
  - `core`: Generally used quantities, such as the geopotential `ᶜΦ`, its gradients,
    the Coriolis fields `ᶜf³`/`ᶠf¹²`, and the surface unit basis vector.
  - `sfc_setup`: Surface boundary overrides, used by `update_surface_conditions!`
    and the coupler.
  - `ghost_buffer`: The DSS buffer for the center and face fields of the state.
  - `precomputed`: Quantities updated by `set_precomputed_quantities!`.
  - `scratch`: Preallocated temporary fields with no persistent state.
  - `hyperdiff`: Hyperdiffusion quantities for grid-scale and subgrid-scale
    variables, potentially with ghost buffers for DSS.
  - `external_forcing`: Parameters used by external-forcing tendencies.
  - `non_orographic_gravity_wave`: Parameters used by the non-orographic gravity
    wave tendency.
  - `orographic_gravity_wave`: Parameters used by the orographic gravity wave tendency.
  - `radiation`: Radiation model cache (e.g. the RRTMGP solver).
  - `tracers`: Prescribed aerosol and trace-gas inputs.
  - `net_energy_flux_toa`: Net radiative energy that has entered through the top of
    the atmosphere, accumulated over the domain area and over time by the
    `flux_accumulation!` callback. A one-element vector, so that it can be mutated
    in place [J].
  - `net_energy_flux_sfc`: The same accumulated energy at the surface; not
    accumulated when the surface temperature is a `SlabOceanTemperature` [J].
  - `steady_state_velocity`: Predicted steady-state velocity, if `check_steady_state`
    is `true`; otherwise `nothing`.
  - `conservation_check`: Column-integrated precipitation energy tendency, used for
    the conservation check with a prognostic surface temperature.
"""
mutable struct AtmosCache{
    FT,
    MAW,
    AM,
    NUM,
    CAP,
    COR,
    SFC,
    GHOST,
    PREC,
    SCRA,
    HYPE,
    EXTFORCING,
    NONGW,
    ORGW,
    RAD,
    TRAC,
    NETFLUXTOA,
    NETFLUXSFC,
    SSV,
    CONSCHECK,
}
    # Timestep of the simulation (in seconds); also used by callbacks and tendencies
    const dt::FT

    # Implicit stage window `γ · dt`, resolved from the ODE scheme at
    # construction (`imex_gamma`); zero for schemes without a single-γ DIRK
    # diagonal (fully explicit, variable-γ ESDIRK). Read by the 1M microphysics
    # cache when `mp_averaging isa StageAveraging`.
    const dtγ::FT

    # Dispatch tag selecting the 1M bulk-tendency averaging window
    # (`StepAveraging` ⇒ `dt`, `StageAveraging` ⇒ `dtγ`). Baked in at
    # construction from `update_cache_every` and the scheme's γ availability.
    const mp_averaging::MAW

    # AtmosModel
    const atmos::AM

    # Limiter
    const numerics::NUM

    # ClimaAtmosParameters that have to be used
    const params::CAP

    # Variables that are used generally, such as ᶜΦ
    const core::COR

    # Used by update_surface_conditions! in set_precomputed_quantities! and coupler
    const sfc_setup::SFC

    # Center and face ghost buffers used by DSS
    const ghost_buffer::GHOST

    # Quantities that are updated with set_precomputed_quantities!
    const precomputed::PREC

    # Pre-allocated areas of memory to store temporary values
    const scratch::SCRA

    # Hyperdiffision quantities for grid and subgrid scale quantities, potentially with
    # ghost buffers for DSS
    const hyperdiff::HYPE

    # Additional parameters used by the various tendencies
    const external_forcing::EXTFORCING
    const non_orographic_gravity_wave::NONGW
    const orographic_gravity_wave::ORGW
    const radiation::RAD
    const tracers::TRAC

    # Net energy flux coming through top of atmosphere and surface
    const net_energy_flux_toa::NETFLUXTOA
    const net_energy_flux_sfc::NETFLUXSFC

    # Predicted steady-state velocity, if `check_steady_state` is `true`
    const steady_state_velocity::SSV

    # Conservation check for prognostic surface temperature
    const conservation_check::CONSCHECK
end

# Allow cache to be moved on the CPU. Used by ClimaCoupler to save checkpoints
Adapt.@adapt_structure AtmosCache

# Functions on which the model depends:
# CAP.R_d(params)         # dry specific gas constant
# CAP.kappa_d(params)     # dry adiabatic exponent
# CAP.T_triple(params)    # triple point temperature of water
# CAP.MSLP(params)        # reference pressure
# CAP.grav(params)        # gravitational acceleration
# CAP.Omega(params)       # rotation rate (only used if space is spherical)
# CAP.cv_d(params)        # dry isochoric specific heat capacity
# The value of cv_d is implied by the values of R_d and kappa_d

# The model also depends on f_plane_coriolis_frequency(params)
# This is a constant Coriolis frequency that is only used if space is flat

"""
    build_cache(Y, atmos, params, dt, start_date, steady_state_velocity)

Allocate and initialize the `AtmosCache` `p` for the initial state `Y` and model
configuration `atmos`.

All fields needed during time stepping are allocated here; subsequent code only
mutates them in place. After allocating the precomputed quantities, this calls
`set_precomputed_quantities!(Y, ..., 0)` once so that the cache is consistent
with the initial state, seeds the stage-weighted surface precipitation
accumulator with the resulting fluxes (`seed_precip_stage_accumulator!`), and
then builds the component caches (hyperdiffusion,
gravity waves, radiation, tracers).

# Arguments

  - `Y`: Initial prognostic state, used for its spaces and element type.
  - `atmos`: The `AtmosModel`. Only its physics is stored in the cache, see
    `physics_only`.
  - `params`: The `ClimaAtmosParameters`.
  - `dt`: Simulation timestep [s].
  - `start_date`: Simulation start date, used for time-varying inputs and radiation.
  - `steady_state_velocity`: Predicted steady-state velocity for the
    `check_steady_state` diagnostic, or `nothing`.

# Keyword Arguments

  - `ode_algo = nothing`: Time-stepping algorithm (`CTS.IMEXAlgorithm` or
    explicit), used to extract `dtγ` and `b_imp` stage weights.
  - `jacobian = ManualSparseJacobian()`: Implicit Jacobian algorithm, gating the
    stage-weighted surface precipitation accumulator.
  - `update_cache_every = "step"`: Precomputed-quantity refresh cadence (`"step"`
    or `"stage"`), selecting `StepAveraging()` or `StageAveraging()`.

# Returns

A fully initialized `AtmosCache`.
"""
function build_cache(
    Y,
    atmos,
    params,
    dt,
    start_date,
    steady_state_velocity;
    ode_algo = nothing,
    jacobian = ManualSparseJacobian(),
    update_cache_every = "step",
)
    FT = eltype(params)
    dt = FT(dt)
    γ = imex_gamma(ode_algo)
    if ode_algo isa CTS.IMEXAlgorithm &&
       any(!iszero, LinearAlgebra.diag(ode_algo.tableau.a_imp))
        !isnothing(γ) || error(
            "IMEX tableau must have a single non-zero diagonal γ for p.dtγ",
        )
    end
    # A stage with a zero implicit diagonal whose implicit tendency enters a
    # later stage or the update has that tendency evaluated explicitly by
    # ClimaTimeSteppers (stage 1 of SSP333, ARK437L2SA1, ARK548L2SA2, and
    # IMKG343a). The 1 s⁻¹ bounds-restoring terms of the updraft `ρa` and `u₃`
    # overshoot there unless they vanish, which the updraft filter ensures.
    if ode_algo isa CTS.IMEXAlgorithm &&
       atmos.turbconv_model isa PrognosticEDMFX &&
       !atmos.edmfx_model.filter &&
       !(atmos.prescribed_flow isa PrescribedFlow)
        (; a_imp, b_imp) = ode_algo.tableau
        n_stages = length(b_imp)
        explicit_stages = filter(
            i ->
                iszero(a_imp[i, i]) && (
                    !iszero(b_imp[i]) ||
                    any(k -> !iszero(a_imp[k, i]), (i + 1):n_stages)
                ),
            1:n_stages,
        )
        isempty(explicit_stages) || error(
            "Prognostic EDMF with this IMEX tableau requires `edmfx_filter: \
            true`. The tableau evaluates the implicit tendency explicitly at \
            stage(s) $explicit_stages, which includes the bounds-restoring \
            terms of the updraft area and velocity (relaxation of `ρa` into \
            `[0, ρʲ a_max]` and of `u₃` to `u₃ ≥ 0` at 1 s⁻¹). Evaluated \
            explicitly with a step longer than 2 s, these terms overshoot, and \
            only the later implicit stages can damp them. The filter clips \
            `ρa` and `u₃` into those bounds at the end of every step, so the \
            terms vanish at the state those stages evaluate. Enable \
            `edmfx_filter`, or use a tableau whose implicit tendency is never \
            evaluated explicitly (e.g. ARS222).",
        )
    end
    dtγ = isnothing(γ) ? zero(dt) : FT(γ) * dt
    mp_averaging =
        (update_cache_every == "stage" && !isnothing(γ)) ?
        StageAveraging() : StepAveraging()

    aerosol_names = atmos.radiation.aerosol_names
    time_varying_trace_gas_names = atmos.radiation.time_varying_trace_gases

    atmos = physics_only(atmos)

    ᶜcoord = Fields.local_geometry_field(Y.c).coordinates
    ᶠcoord = Fields.local_geometry_field(Y.f).coordinates
    grav = FT(CAP.grav(params))
    ᶜΦ = geopotential.(grav, ᶜcoord.z)
    ᶠΦ = geopotential.(grav, ᶠcoord.z)

    (; ᶜf³, ᶠf¹²) = compute_coriolis(ᶜcoord, ᶠcoord, params)

    ghost_buffer = do_dss(axes(Y.c)) ? Spaces.create_dss_buffer(Y.c, Y.f) : (;)

    net_energy_flux_toa = [Geometry.WVector(FT(0))]
    net_energy_flux_sfc = [Geometry.WVector(FT(0))]

    conservation_check =
        !(atmos.microphysics_model isa DryModel) ?
        (;
            col_integrated_precip_energy_tendency = zeros(
                axes(Fields.level(Geometry.WVector.(Y.f.u₃), half)),
            )
        ) : (; col_integrated_precip_energy_tendency = (;))

    sem_quasimonotone_limiter = if isnothing(atmos.numerics.limiter)
        nothing
    elseif atmos.numerics.limiter isa QuasiMonotoneLimiter
        Limiters.QuasiMonotoneLimiter(similar(Y.c, FT))
    end

    nonneg_lim = atmos.water.tracer_nonnegativity_method
    tracer_nonnegativity_limiter = if nonneg_lim isa TracerNonnegativityElementConstraint
        Limiters.QuasiMonotoneLimiter(similar(Y.c.ρq_tot, FT))
    else
        nothing
    end

    vertical_water_borrowing_limiter = nothing
    vertical_water_borrowing_species =
        atmos.numerics.vertical_water_borrowing_species

    if atmos.water.tracer_nonnegativity_method isa TracerNonnegativityVerticalWaterBorrowing
        vertical_water_borrowing_limiter = Limiters.VerticalMassBorrowingLimiter((FT(0.0),))
    end

    numerics = (;
        sem_quasimonotone_limiter,
        tracer_nonnegativity_limiter,
        vertical_water_borrowing_limiter,
        vertical_water_borrowing_species,
    )

    sfc_local_geometry =
        Fields.level(Fields.local_geometry_field(Y.f), Fields.half)

    core = (
        ᶜΦ,
        ᶠgradᵥ_ᶜΦ = ᶠgradᵥ.(ᶜΦ),
        ᶜgradᵥ_ᶠΦ = ᶜgradᵥ.(ᶠΦ),
        ᶜf³,
        ᶠf¹²,
        # ∂ξ³/∂x³ on faces: a vertical flux is CT3(ᶠ∂ξ³∂x³ * w), the value that
        # converting WVector(w) computes from the 3x3 inverse of ∂x∂ξ
        ᶠ∂ξ³∂x³ = (lg -> parent(lg.∂ξ∂x)[3, 3]).(Fields.local_geometry_field(Y.f)),
        # Used by diagnostics such as hfres, evspblw
        surface_ct3_unit = CT3.(
            unit_basis_vector_data.(CT3, sfc_local_geometry),
        ),
    )
    external_forcing = external_forcing_cache(Y, atmos, params, start_date)
    sfc_setup = atmos.surface.boundary_overrides
    has_noneq_precip =
        atmos.microphysics_model isa Union{
            NonEquilibriumMicrophysics1M,
            NonEquilibriumMicrophysics2M,
            NonEquilibriumMicrophysics2MP3,
        }
    # The accumulator samples the post-Newton `cache!` call of each implicit
    # stage, which CTS makes only when the cache is updated every stage.
    b_imp_stages, n_imp_stages =
        (
            jacobian isa ManualSparseJacobian &&
            has_noneq_precip &&
            update_cache_every == "stage"
        ) ?
        imex_b_imp_stages(ode_algo, FT) : (zero(SVector{8, FT}), 0)
    scratch = temporary_quantities(
        Y,
        atmos;
        b_imp_stages,
        n_imp_stages,
    )

    if atmos.turbconv_model isa PrognosticEDMFX
        n_prog = n_prognostic_mass_flux_subdomains(atmos.turbconv_model)
        turbconv_params = CAP.turbconv_params(params)
        for (pname, pval) in (
            (
                :pressure_normalmode_drag_coeff,
                CAP.pressure_normalmode_drag_coeff(turbconv_params),
            ),
            (:entr_inv_length, CAP.entr_inv_length(turbconv_params)),
            (:entr_coeff, CAP.entr_coeff(turbconv_params)),
            (
                :pressure_drag_plume_radius_slope,
                CAP.pressure_drag_plume_radius_slope(turbconv_params),
            ),
            (
                :pressure_drag_plume_radius_max,
                CAP.pressure_drag_plume_radius_max(turbconv_params),
            ),
        )
            if pval isa Union{Tuple, AbstractVector}
                length(pval) == n_prog || throw(
                    ArgumentError(
                        "Per-draft parameter $pname has length $(length(pval)), " *
                        "expected updraft_number = $n_prog",
                    ),
                )
            end
        end
    end

    precomputed = precomputed_quantities(Y, atmos)
    precomputing_arguments = (;
        atmos,
        core,
        params,
        sfc_setup,
        precomputed,
        scratch,
        dt,
        dtγ,
        mp_averaging,
        conservation_check,
        external_forcing,
    )

    # When flux_scheme is nothing, the surface conditions are entirely
    # supplied by an external driver, so we pre-fill safe defaults
    isnothing(atmos.surface.flux_scheme) &&
        SurfaceConditions.init_sfc_conditions_zero!(precomputing_arguments)

    set_precomputed_quantities!(Y, precomputing_arguments, FT(0))
    seed_precip_stage_accumulator!(precomputing_arguments)
    # Match the step-boundary state that `cache!` leaves, so that a fresh cache
    # matches a checkpoint; the tendency is current, so marking it stale costs
    # one extra evaluation at most.
    precomputing_arguments.scratch.implicit_1m_tendency_is_stale[] =
        has_implicit_1m_microphysics(precomputing_arguments)

    radiation_args =
        atmos.radiation_mode isa RRTMGPI.AbstractRRTMGPMode ?
        (
            start_date,
            params,
            aerosol_names,
            time_varying_trace_gas_names,
            atmos.insolation,
        ) : ()
    hyperdiff = hyperdiffusion_cache(Y, atmos)
    non_orographic_gravity_wave = non_orographic_gravity_wave_cache(Y, atmos)
    orographic_gravity_wave = orographic_gravity_wave_cache(Y, atmos)
    radiation = radiation_model_cache(Y, atmos, radiation_args...)
    tracers = tracer_cache(Y, aerosol_names, time_varying_trace_gas_names, start_date)

    # `dt` and `dtγ` share `FT`; `mp_averaging`'s type is its own parameter.
    # The remaining 18 args supply the parametric slots of `AtmosCache`.
    parametric_args = (
        atmos,
        numerics,
        params,
        core,
        sfc_setup,
        ghost_buffer,
        precomputed,
        scratch,
        hyperdiff,
        external_forcing,
        non_orographic_gravity_wave,
        orographic_gravity_wave,
        radiation,
        tracers,
        net_energy_flux_toa,
        net_energy_flux_sfc,
        steady_state_velocity,
        conservation_check,
    )

    return AtmosCache{FT, typeof(mp_averaging), map(typeof, parametric_args)...}(
        dt, dtγ, mp_averaging, parametric_args...,
    )
end


"""
    compute_coriolis(ᶜcoord, ᶠcoord, params) -> (; ᶜf³, ᶠf¹²)

Compute the Coriolis parameter fields for the given coordinate fields.

On a sphere, `ᶜf³` is the vertical Coriolis component `2Ω sin(lat)`; with deep
spherical geometry, the horizontal component `ᶠf¹²` is also nonzero. On a plane,
`ᶜf³` is the constant `f_plane_coriolis_frequency(params)` and `ᶠf¹²` is
`nothing`. Called from `build_cache`.
"""
function compute_coriolis(ᶜcoord, ᶠcoord, params)
    if issphere(axes(ᶜcoord))
        Ω = CAP.Omega(params)
        global_geom = Spaces.global_geometry(axes(ᶜcoord))
        if global_geom isa Geometry.DeepSphericalGlobalGeometry
            coriolis_deep(coord) = Geometry.LocalVector(
                Geometry.Cartesian123Vector(zero(Ω), zero(Ω), 2 * Ω),
                global_geom,
                coord,
            )
            ᶜf³ = @. CT3(CT123(coriolis_deep(ᶜcoord)))
            ᶠf¹² = @. CT12(CT123(coriolis_deep(ᶠcoord)))
        else
            coriolis_shallow(coord) = Geometry.WVector(2 * Ω * sind(coord.lat))
            ᶜf³ = @. CT3(coriolis_shallow(ᶜcoord))
            ᶠf¹² = nothing
        end
    else
        f = CAP.f_plane_coriolis_frequency(params)
        coriolis_f_plane(coord) = Geometry.WVector(f)
        ᶜf³ = @. CT3(coriolis_f_plane(ᶜcoord))
        ᶠf¹² = nothing
    end
    return (; ᶜf³, ᶠf¹²)
end

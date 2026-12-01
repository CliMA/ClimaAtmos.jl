import ClimaParams as CP
import RRTMGP.Parameters.RRTMGPParameters
import SurfaceFluxes.Parameters.SurfaceFluxesParameters
import SurfaceFluxes.UniversalFunctions as UF
import Insolation.Parameters.InsolationParameters
import Thermodynamics.Parameters.ThermodynamicsParameters
import CloudMicrophysics as CM
import StaticArrays as SA

"""
    create_toml_dict(FT; override_file = nothing)

Build a ClimaParams dictionary for `FT` from the ClimaParams defaults, then
`Parameters.DEFAULT_PARAMS_FILEPATH`, then `override_file` (a path or a `Dict`).

Only `override_file` counts as overrides, so `strict_params` does not flag the
ClimaAtmos defaults a run does not use.

# Examples

```julia
import ClimaAtmos as CA
toml_dict = CA.create_toml_dict(Float64; override_file = "my_parameters.toml")
params = CA.ClimaAtmosParameters(toml_dict)
```
"""
function create_toml_dict(::Type{FT}; override_file = nothing) where {FT}
    # Workaround because ClimaParams doesn't allow layering param dicts
    defaults =
        CP.create_toml_dict(FT; override_file = CAP.DEFAULT_PARAMS_FILEPATH).data
    return CP.create_toml_dict(FT; override_file, default_file = defaults)
end

"""
    ClimaAtmosParameters(::Type{FT})
    ClimaAtmosParameters(
        toml_dict;
        microphysics_model = nothing,
        implicit_microphysics = true,
        precipitation_evaporation_0m = false,
        has_non_orographic_gw = false,
        has_orographic_gw = false,
        has_beres_source = false,
    )

Construct the parameter set for a ClimaAtmos configuration.

Every value is read from a ClimaParams TOML dictionary. The `FT` method uses
`create_toml_dict(FT)`; the `toml_dict` method takes a
dictionary that may already carry overrides, e.g. one created with
`create_toml_dict(FT; override_file)` from a run or calibration TOML. An
override therefore reaches every parameter set through the same dictionary, and
the sub-parameter sets of Thermodynamics, CloudMicrophysics, SurfaceFluxes,
RRTMGP, and Insolation are constructed from it here.

Sub-parameter sets that the configuration does not need are stored as `nothing`,
which keeps them out of the GPU kernels that capture the parameter set: the
microphysics sets are filtered by `microphysics_model`, and each gravity-wave
set is loaded only when its flag is `true`. Passing `microphysics_model = nothing` keeps all of them.

# Arguments

  - `FT`: Float type of the parameters, `Float32` or `Float64`.
  - `toml_dict`: `ClimaParams` parameter dictionary, including any overrides.

# Keyword Arguments

  - `microphysics_model = nothing`: Microphysics model; selects which
    microphysics parameter sets to keep. `nothing` keeps all of them.
  - `implicit_microphysics = true`: Whether 1M `cloud_liquid_formation` and
    `cloud_ice_formation` go to the implicit 1M parameter set (cond/subl only)
    instead of the bulk 1M parameter set. Default matches
    `default_config.yml`'s `implicit_microphysics: true`, so direct
    constructor calls (e.g. in `test/parameter_tests.jl`) agree with the
    config-driven path.
  - `precipitation_evaporation_0m = false`: Build the parameters of the
    below-cloud evaporation of the 0-moment precipitation flux (config key
    `precipitation_evaporation_0m`); see `microphysics_0m_parameters`.
  - `has_non_orographic_gw = false`: Load the non-orographic gravity-wave
    parameters.
  - `has_orographic_gw = false`: Load the orographic gravity-wave parameters.
  - `has_beres_source = false`: Load the Beres convective-source parameters.

# Returns

A `CAP.ClimaAtmosParameters`.

# Examples

```julia
import ClimaAtmos as CA
params = CA.ClimaAtmosParameters(Float64)
```
"""
ClimaAtmosParameters(::Type{FT}; kwargs...) where {FT <: AbstractFloat} =
    ClimaAtmosParameters(create_toml_dict(FT); kwargs...)

function ClimaAtmosParameters(
    toml_dict::TD;
    microphysics_model = nothing,
    implicit_microphysics::Bool = true,
    precipitation_evaporation_0m::Bool = false,
    has_non_orographic_gw::Bool = false,
    has_orographic_gw::Bool = false,
    has_beres_source::Bool = false,
) where {TD <: CP.ParamDict}
    FT = CP.float_type(toml_dict)

    turbconv_params = TurbulenceConvectionParameters(toml_dict)
    TCP = typeof(turbconv_params)

    sgs_quadrature_params = SGSQuadratureParameters(toml_dict)
    SQP = typeof(sgs_quadrature_params)

    thermodynamics_params = ThermodynamicsParameters(toml_dict)
    TP = typeof(thermodynamics_params)

    rrtmgp_params = RRTMGPParameters(toml_dict)
    RP = typeof(rrtmgp_params)

    trace_gas_params = trace_gas_parameters(toml_dict)
    TG = typeof(trace_gas_params)

    insolation_params = InsolationParameters(toml_dict)
    IP = typeof(insolation_params)

    surface_fluxes_params =
        SurfaceFluxesParameters(toml_dict, UF.GryanikParams)
    SFP = typeof(surface_fluxes_params)

    surface_temp_params = SurfaceTemperatureParameters(toml_dict)
    STP = typeof(surface_temp_params)

    microphysics_cloud_params = cloud_parameters(toml_dict)
    MPC = typeof(microphysics_cloud_params)

    microphysics_0m_params = microphysics_0m_parameters(
        toml_dict;
        microphysics_model,
        precipitation_evaporation_0m,
    )
    # Two 1M parameter sets: `bulk` carries the user's process choices for CM
    # BMT; `implicit` carries only `cloud_liquid_formation`, `cloud_ice_formation`,
    # `rain_condensation_evaporation`, and `snow_deposition_sublimation` (all
    # other processes nulled) so a second CM BMT call isolates the implicit
    # condensation / sublimation tendency. `implicit_microphysics` moves those
    # four options from `bulk` to `implicit`.
    _mp1m_opts = microphysics_1m_options(microphysics_model)
    _clf =
        microphysics_model isa NonEquilibriumMicrophysics1M ?
        microphysics_model.processes.cloud_liquid_formation :
        CM.Parameters.CloudLiquidFormation()
    _cif =
        microphysics_model isa NonEquilibriumMicrophysics1M ?
        microphysics_model.processes.cloud_ice_formation :
        CM.Parameters.ConstantTimescale()
    _rce =
        microphysics_model isa NonEquilibriumMicrophysics1M ?
        microphysics_model.processes.rain_condensation_evaporation :
        CM.Parameters.RainEvaporation()
    _sds =
        microphysics_model isa NonEquilibriumMicrophysics1M ?
        microphysics_model.processes.snow_deposition_sublimation :
        CM.Parameters.DepositionAndSublimation()
    _vr =
        microphysics_model isa NonEquilibriumMicrophysics1M ?
        microphysics_model.processes.vapor_relaxation :
        CM.Parameters.JointVaporRelaxation()
    _bulk_clf, _implicit_clf = _split_formation(_clf, implicit_microphysics)
    _bulk_cif, _implicit_cif = _split_formation(_cif, implicit_microphysics)
    _bulk_rce, _implicit_rce = _split_formation(_rce, implicit_microphysics)
    _bulk_sds, _implicit_sds = _split_formation(_sds, implicit_microphysics)
    microphysics_1m_params = microphys_1m_parameters(
        toml_dict;
        _mp1m_opts...,
        cloud_liquid_formation = _bulk_clf,
        cloud_ice_formation = _bulk_cif,
        rain_condensation_evaporation = _bulk_rce,
        snow_deposition_sublimation = _bulk_sds,
    )
    # Null out every other process on the implicit set so CM BMT with this
    # set returns only the cond/evap/subl contribution. Explicitly list the
    # other processes rather than merging options to keep the implicit kernel's
    # output narrow regardless of `_mp1m_opts`.
    microphysics_1m_implicit_params = microphys_1m_parameters(
        toml_dict;
        cloud_liquid_formation = _implicit_clf,
        cloud_ice_formation = _implicit_cif,
        cloud_ice_melt = nothing,
        cloud_liquid_freezing = nothing,
        rain_autoconversion = nothing,
        snow_autoconversion = nothing,
        rain_condensation_evaporation = _implicit_rce,
        snow_deposition_sublimation = _implicit_sds,
        snow_melt = nothing,
        cloud_liquid_rain_accretion = nothing,
        cloud_liquid_snow_accretion = nothing,
        cloud_ice_rain_accretion = nothing,
        cloud_ice_snow_accretion = nothing,
        rain_snow_accretion = nothing,
        vapor_relaxation = _vr,
    )
    microphysics_2m_params = microphys_2m_parameters(toml_dict)
    microphysics_2mp3_params = get_microphysics_2m_p3_parameters(toml_dict)

    # When a microphysics model is supplied, only keep the parameter sets it
    # actually uses; nullify the rest to save memory.
    if !isnothing(microphysics_model)
        microphysics_model isa EquilibriumMicrophysics0M ||
            (microphysics_0m_params = nothing)
        if !(
            microphysics_model isa
            Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
        )
            microphysics_1m_params = nothing
            microphysics_1m_implicit_params = nothing
        end
        microphysics_model isa
        Union{NonEquilibriumMicrophysics2M, NonEquilibriumMicrophysics2MP3} ||
            (microphysics_2m_params = nothing)
        microphysics_model isa NonEquilibriumMicrophysics2MP3 ||
            (microphysics_2mp3_params = nothing)
    end
    e_is_slope, e_is_T_ref, e_is_min = _cold_ice_snow_accretion_params(toml_dict)
    s_acnv_slope, s_acnv_T_ref = _cold_snow_autoconversion_params(toml_dict)
    s_n0_slope, s_n0_T_ref, s_n0_ref, s_n0_max =
        _temp_dependent_snow_pdf_params(toml_dict)
    if microphysics_model isa NonEquilibriumMicrophysics2M &&
       (s_acnv_slope > 0 || s_n0_slope > 0)
        throw(
            ArgumentError(
                "snow_autoconversion_temp_slope and snow_n0_temp_slope are " *
                "supported only for NonEquilibriumMicrophysics1M, not " *
                "NonEquilibriumMicrophysics2M",
            ),
        )
    end
    microphysics_1m_params = _override_cold_ice_snow_accretion(
        microphysics_1m_params,
        e_is_slope,
        e_is_T_ref,
        e_is_min,
    )
    microphysics_1m_params = _override_cold_snow_autoconversion(
        microphysics_1m_params,
        s_acnv_slope,
        s_acnv_T_ref,
    )
    microphysics_1m_params = _override_temp_dependent_snow_pdf(
        microphysics_1m_params,
        s_n0_slope,
        s_n0_T_ref,
        s_n0_ref,
        s_n0_max,
    )
    microphysics_1m_implicit_params = _override_temp_dependent_snow_pdf(
        microphysics_1m_implicit_params,
        s_n0_slope,
        s_n0_T_ref,
        s_n0_ref,
        s_n0_max,
    )
    n_max_up = turbconv_params.edmf_updraft_cloud_ice_number_max
    microphysics_1m_updraft_params =
        _override_updraft_ice_number_max(microphysics_1m_params, n_max_up)
    microphysics_1m_implicit_updraft_params = _override_updraft_ice_number_max(
        microphysics_1m_implicit_params,
        n_max_up,
    )
    MP0M = typeof(microphysics_0m_params)
    MP1M = typeof(microphysics_1m_params)
    MP1MI = typeof(microphysics_1m_implicit_params)
    MP1MU = typeof(microphysics_1m_updraft_params)
    MP1MIU = typeof(microphysics_1m_implicit_updraft_params)
    MP2M = typeof(microphysics_2m_params)
    MP2MP3 = typeof(microphysics_2mp3_params)

    vert_diff_params = vert_diff_parameters(toml_dict)
    VDP = typeof(vert_diff_params)

    external_forcing_params = external_forcing_parameters(toml_dict)
    EFP = typeof(external_forcing_params)

    prescribed_aerosol_params = prescribed_aerosol_parameters(toml_dict)
    PAP = typeof(prescribed_aerosol_params)
    # Only load gravity-wave parameters if enabled
    non_orographic_gravity_wave_params =
        has_non_orographic_gw ? NonOrographicGravityWaveParameters(toml_dict) : nothing
    orographic_gravity_wave_params =
        has_orographic_gw ? OrographicGravityWaveParameters(toml_dict) : nothing
    # Beres convective source params load only when the Beres source is enabled
    beres_source_params =
        has_beres_source ? BeresSourceParameters(toml_dict) : nothing
    NOGWP = typeof(non_orographic_gravity_wave_params)
    OGWP = typeof(orographic_gravity_wave_params)
    BSP = typeof(beres_source_params)

    parameters =
        CP.get_parameter_values(toml_dict, atmos_name_map, "ClimaAtmos")
    snow_graupel_velocity_weight,
    snow_graupel_temp_min,
    snow_graupel_temp_max = _snow_graupel_velocity_params(toml_dict)
    return CAP.ClimaAtmosParameters{
        FT,
        TP,
        RP,
        TG,
        IP,
        MPC,
        MP0M,
        MP1M,
        MP1MI,
        MP1MU,
        MP1MIU,
        MP2M,
        MP2MP3,
        SFP,
        TCP,
        SQP,
        STP,
        VDP,
        EFP,
        PAP,
        NOGWP,
        OGWP,
        BSP,
    }(;
        parameters...,
        snow_graupel_velocity_weight,
        snow_graupel_temp_min,
        snow_graupel_temp_max,
        thermodynamics_params,
        rrtmgp_params,
        trace_gas_params,
        insolation_params,
        microphysics_cloud_params,
        microphysics_0m_params,
        microphysics_1m_params,
        microphysics_1m_implicit_params,
        microphysics_1m_updraft_params,
        microphysics_1m_implicit_updraft_params,
        microphysics_2m_params,
        microphysics_2mp3_params,
        surface_fluxes_params,
        turbconv_params,
        sgs_quadrature_params,
        surface_temp_params,
        vert_diff_params,
        external_forcing_params,
        prescribed_aerosol_params,
        non_orographic_gravity_wave_params,
        orographic_gravity_wave_params,
        beres_source_params,
    )
end

"""
    atmos_name_map

Map from ClimaParams parameter names to the field names of
`CAP.ClimaAtmosParameters`.

Only the scalar parameters that ClimaAtmos owns appear here; the sub-parameter
sets are built by their own constructors. A new scalar parameter needs an entry
in this map, a field in the struct, and a definition in ClimaParams.
"""
atmos_name_map = (;
    :f_plane_coriolis_frequency => :f_plane_coriolis_frequency,
    :equator_pole_temperature_gradient_wet => :ΔT_y_wet,
    :angular_velocity_planet_rotation => :Omega,
    :equator_pole_temperature_gradient_dry => :ΔT_y_dry,
    :held_suarez_T_equator_wet => :T_equator_wet,
    :zd_rayleigh => :zd_rayleigh,
    :zd_viscous => :zd_viscous,
    :planet_radius => :planet_radius,
    :potential_temp_vertical_gradient => :Δθ_z,
    :C_H => :C_H,
    :c_smag => :c_smag,
    :alpha_rayleigh_w => :alpha_rayleigh_w,
    :alpha_rayleigh_uh => :alpha_rayleigh_uh,
    :alpha_rayleigh_tracer => :alpha_rayleigh_tracer,
    :astronomical_unit => :astro_unit,
    :held_suarez_T_equator_dry => :T_equator_dry,
    :drag_layer_vertical_extent => :σ_b,
    :kappa_2_sponge => :kappa_2_sponge,
    :held_suarez_minimum_temperature => :T_min_hs,
    :idealized_ocean_albedo => :idealized_ocean_albedo,
    :water_refractive_index => :water_refractive_index,
    :ocean_subsurface_reflectance => :ocean_subsurface_reflectance,
    :D_horizontal_diffusion => :constant_horizontal_diffusion_D,
    :temperature_minimum => :T_min_sgs,
    :specific_humidity_maximum => :q_max_sgs,
    :fixed_cloud_liquid_terminal_velocity => :fixed_cloud_liquid_terminal_velocity,
    :fixed_cloud_ice_terminal_velocity => :fixed_cloud_ice_terminal_velocity,
    :fixed_rain_terminal_velocity => :fixed_rain_terminal_velocity,
    :fixed_snow_terminal_velocity => :fixed_snow_terminal_velocity,
)

"""
    cloud_parameters(FT)
    cloud_parameters(toml_dict)

Assemble the cloud-microphysics parameters shared by all microphysics models.

# Returns

A `NamedTuple` with:

  - `liquid`, `ice`: `CloudMicrophysics` cloud liquid and ice properties.
  - `stokes`, `Ch2022`: Stokes-regime and Chen (2022) terminal-velocity
    parameters.
  - `N_cloud_liquid_droplets`: Prescribed cloud droplet number concentration
    [1/m³].
  - `aerosol_nd_reference_number`: Reference droplet number `N_0` [1/m³]
    for `aerosol_N_cloud_liquid_droplets` (default `9.0e7`).
  - `aerosol_nd_mass_exponent`: Power-law exponent `β_N` [-] on ambient
    submicron CCN mass in `aerosol_N_cloud_liquid_droplets` (default `0.41`).
  - `activation`: `CloudMicrophysics` aerosol-activation parameters.
"""
cloud_parameters(::Type{FT}) where {FT <: AbstractFloat} =
    cloud_parameters(create_toml_dict(FT))

function cloud_parameters(toml_dict::CP.ParamDict)
    FT = CP.float_type(toml_dict)
    nd_defaults = (
        aerosol_nd_reference_number = FT(9.0e7),
        aerosol_nd_mass_exponent = FT(0.41),
    )
    nd_present = filter(collect(keys(nd_defaults))) do name
        haskey(toml_dict.data, string(name))
    end
    nd_overrides =
        isempty(nd_present) ? (;) :
        CP.get_parameter_values(toml_dict, String.(nd_present), "ClimaAtmos")
    nd_params = merge(nd_defaults, nd_overrides)
    return (;
        liquid = CM.Parameters.CloudLiquid(toml_dict),
        ice = CM.Parameters.CloudIce(toml_dict),
        stokes = CM.Parameters.StokesRegimeVelType(toml_dict),
        Ch2022 = CM.Parameters.Chen2022VelType(toml_dict),
        N_cloud_liquid_droplets = CP.get_parameter_values(
            toml_dict,
            "prescribed_cloud_droplet_number_concentration",
            "ClimaAtmos",
        ).prescribed_cloud_droplet_number_concentration,
        nd_params.aerosol_nd_reference_number,
        nd_params.aerosol_nd_mass_exponent,
        activation = CM.Parameters.AerosolActivationParameters(toml_dict),
    )
end

"""
    microphysics_0m_parameters(
        toml_dict;
        microphysics_model = nothing,
        precipitation_evaporation_0m = false,
    )

Build the `CloudMicrophysics` 0-moment parameter set, `CMP.Microphysics0MParams`.

The below-cloud evaporation of the precipitation flux is a model option (config
key `precipitation_evaporation_0m`): with `precipitation_evaporation_0m = false`
the evaporation parameters are `nothing` and no `precipitation_evaporation_*`
parameter is read. With `true` they are read from `toml_dict` (ClimaParams
defaults unless overridden), and `precipitation_evaporation_coefficient` must
be positive; otherwise this errors. The option applies only to
`EquilibriumMicrophysics0M` and errors for any other `microphysics_model`
(`nothing` is allowed).
"""
function microphysics_0m_parameters(
    toml_dict;
    microphysics_model = nothing,
    precipitation_evaporation_0m::Bool = false,
)
    if precipitation_evaporation_0m && !(
        isnothing(microphysics_model) ||
        microphysics_model isa EquilibriumMicrophysics0M
    )
        error(
            "`precipitation_evaporation_0m` applies only to \
             `microphysics_model: \"0M\"` (got $(nameof(typeof(microphysics_model))))",
        )
    end
    mp0 = CM.Parameters.Microphysics0MParams(
        toml_dict;
        with_evaporation = precipitation_evaporation_0m,
    )
    if precipitation_evaporation_0m && !(mp0.evaporation.k_E > 0)
        error(
            "`precipitation_evaporation_0m` is on, but \
             `precipitation_evaporation_coefficient` = \
             $(mp0.evaporation.k_E), which gives no evaporation; set a \
             positive value [1/s] in the parameter TOML, or remove the \
             entry to use the ClimaParams default",
        )
    end
    return mp0
end

"""
    microphysics_1m_options(microphysics_model)

The per-process option selections to build `CMP.Microphysics1MParams` with, as
keyword arguments.
"""
microphysics_1m_options(_) = (;)
function microphysics_1m_options(
    microphysics_model::NonEquilibriumMicrophysics1M,
)
    processes = microphysics_model.processes
    return (;
        (pn => getproperty(processes, pn) for pn in propertynames(processes))...
    )
end

"""
    _split_formation(opt, is_implicit)

Translate a user-selected `cloud_liquid_formation` or `cloud_ice_formation`
option into the pair `(bulk, implicit)` of CM-recognised values threaded into
`microphysics_1m_params` and `microphysics_1m_implicit_params`. `is_implicit`
is the `implicit_microphysics` config toggle.
"""
_split_formation(::Nothing, ::Bool) = (nothing, nothing)
_split_formation(opt, is_implicit::Bool) =
    is_implicit ? (nothing, opt) : (opt, nothing)

"""
    microphys_1m_parameters(FT; options_kwargs...)
    microphys_1m_parameters(toml_dict; options_kwargs...)

Build the `CloudMicrophysics` 1-moment parameter set.

`options_kwargs` selects the per-process schemes (autoconversion, accretion,
and so on) and is forwarded to `Microphysics1MParams`.
"""
microphys_1m_parameters(
    ::Type{FT};
    options_kwargs...,
) where {FT <: AbstractFloat} =
    microphys_1m_parameters(create_toml_dict(FT); options_kwargs...)

microphys_1m_parameters(
    toml_dict::CP.ParamDict;
    options_kwargs...,
) =
    CM.Parameters.Microphysics1MParams(toml_dict; options_kwargs...)

"""
    _snow_graupel_velocity_params(toml_dict)

Read and validate the optional TOML parameters controlling the temperature-
dependent graupel fall-speed blend for 1M snow:
`snow_graupel_velocity_weight` (`0` = default off), `snow_graupel_temp_min`
(`223.16 K`), and `snow_graupel_temp_max` (`283.16 K`). Reads all present keys
unconditionally so `strict_params = true` marks them used even when the weight
is zero.
"""
function _snow_graupel_velocity_params(toml_dict::CP.ParamDict)
    FT = CP.float_type(toml_dict)
    defaults = (
        snow_graupel_velocity_weight = FT(0),
        snow_graupel_temp_min = FT(223.16),
        snow_graupel_temp_max = FT(283.16),
    )
    present = filter(collect(keys(defaults))) do name
        haskey(toml_dict.data, string(name))
    end
    loaded =
        isempty(present) ? (;) :
        CP.get_parameter_values(toml_dict, String.(present), "ClimaAtmos")
    p = merge(defaults, loaded)
    α_g = FT(p.snow_graupel_velocity_weight)
    T_min = FT(p.snow_graupel_temp_min)
    T_max = FT(p.snow_graupel_temp_max)
    (isfinite(α_g) && zero(FT) <= α_g <= one(FT)) || throw(
        ArgumentError(
            "snow_graupel_velocity_weight must be finite and in [0, 1]; " *
            "got $α_g",
        ),
    )
    (isfinite(T_min) && T_min > zero(FT)) || throw(
        ArgumentError(
            "snow_graupel_temp_min must be finite and positive; got $T_min",
        ),
    )
    (isfinite(T_max) && T_max > T_min) || throw(
        ArgumentError(
            "snow_graupel_temp_max must be finite and greater than " *
            "snow_graupel_temp_min ($T_min); got $T_max",
        ),
    )
    return α_g, T_min, T_max
end

"""
    _cold_ice_snow_accretion_params(toml_dict)

Read and validate the provisional TOML parameters controlling temperature-gated
ice-snow collection efficiency (`ColdIceSnowAccretion`):
`cloud_ice_snow_collision_efficiency_temp_slope` (`0` = default OFF),
`cloud_ice_snow_collision_efficiency_temp_ref` (`273.15 K`), and
`cloud_ice_snow_collision_efficiency_min` (`0`). Reads all present keys
unconditionally so `strict_params = true` marks them used even when `slope == 0`.
"""
function _cold_ice_snow_accretion_params(toml_dict::CP.ParamDict)
    FT = CP.float_type(toml_dict)
    defaults = (
        cloud_ice_snow_collision_efficiency_temp_slope = FT(0),
        cloud_ice_snow_collision_efficiency_temp_ref = FT(273.15),
        cloud_ice_snow_collision_efficiency_min = FT(0),
    )
    present = filter(collect(keys(defaults))) do name
        haskey(toml_dict.data, string(name))
    end
    loaded =
        isempty(present) ? (;) :
        CP.get_parameter_values(toml_dict, String.(present), "ClimaAtmos")
    p = merge(defaults, loaded)
    slope = FT(p.cloud_ice_snow_collision_efficiency_temp_slope)
    T_ref = FT(p.cloud_ice_snow_collision_efficiency_temp_ref)
    e_min = FT(p.cloud_ice_snow_collision_efficiency_min)
    (isfinite(slope) && slope >= zero(FT)) || throw(
        ArgumentError(
            "cloud_ice_snow_collision_efficiency_temp_slope must be finite " *
            "and non-negative; got $slope",
        ),
    )
    (isfinite(T_ref) && T_ref > zero(FT)) || throw(
        ArgumentError(
            "cloud_ice_snow_collision_efficiency_temp_ref must be finite " *
            "and positive; got $T_ref",
        ),
    )
    (isfinite(e_min) && e_min >= zero(FT)) || throw(
        ArgumentError(
            "cloud_ice_snow_collision_efficiency_min must be finite and " *
            "non-negative; got $e_min",
        ),
    )
    return slope, T_ref, e_min
end

"""
    _override_cold_ice_snow_accretion(mp, slope, T_ref, e_min)

Swap `mp.processes.cloud_ice_snow_accretion` from `CMP.CloudIceSnowAccretion()`
to `ColdIceSnowAccretion()` with `(; e, T_ref, slope, e_min)` stored in
`mp.process_params.cloud_ice_snow_accretion`. Returns `mp` unchanged (`===`)
when `mp === nothing`, `slope == 0`, or `cloud_ice_snow_accretion` is not
`CMP.CloudIceSnowAccretion`.
"""
function _override_cold_ice_snow_accretion(mp, slope, T_ref, e_min)
    (
        isnothing(mp) ||
        !(
            mp.processes.cloud_ice_snow_accretion isa
            CM.Parameters.CloudIceSnowAccretion
        )
    ) && return mp
    e_0 = mp.process_params.cloud_ice_snow_accretion.e
    FT = typeof(e_0)
    (isfinite(e_0) && e_0 >= zero(FT)) || throw(
        ArgumentError(
            "cloud_ice_snow_collision_efficiency must be finite and " *
            "non-negative; got $e_0",
        ),
    )
    FT(e_min) <= e_0 || throw(
        ArgumentError(
            "cloud_ice_snow_collision_efficiency_min ($e_min) must not " *
            "exceed cloud_ice_snow_collision_efficiency ($e_0)",
        ),
    )
    slope == zero(slope) && return mp
    procs = mp.processes
    procs_T = CM.Parameters.Microphysics1MOptions(;
        procs.cloud_liquid_formation,
        procs.cloud_ice_formation,
        procs.cloud_ice_melt,
        procs.cloud_liquid_freezing,
        procs.rain_autoconversion,
        procs.snow_autoconversion,
        procs.rain_condensation_evaporation,
        procs.snow_deposition_sublimation,
        procs.snow_melt,
        procs.cloud_liquid_rain_accretion,
        procs.cloud_liquid_snow_accretion,
        procs.cloud_ice_rain_accretion,
        cloud_ice_snow_accretion = ColdIceSnowAccretion(),
        procs.rain_snow_accretion,
        procs.vapor_relaxation,
    )
    pp_T = (;
        mp.process_params...,
        cloud_ice_snow_accretion = (;
            e = e_0,
            T_ref = FT(T_ref),
            slope = FT(slope),
            e_min = FT(e_min),
        ),
    )
    return CM.Parameters.Microphysics1MParams(;
        processes = procs_T,
        process_params = pp_T,
        mp.cloud,
        mp.precip,
        mp.air_properties,
        mp.terminal_velocity,
        mp.max_latent_heating_rate,
        mp.temperature_rain_collision_snow,
    )
end

"""
    _cold_snow_autoconversion_params(toml_dict)

Read and validate the optional TOML parameters controlling temperature-gated
ice-to-snow autoconversion (`ColdSnowAutoconversion`):
`snow_autoconversion_temp_slope` (`0` = default off) and
`snow_autoconversion_temp_ref` (`273.15 K`). Reads all present keys
unconditionally so `strict_params = true` marks them used even when `slope == 0`.
"""
function _cold_snow_autoconversion_params(toml_dict::CP.ParamDict)
    FT = CP.float_type(toml_dict)
    defaults = (
        snow_autoconversion_temp_slope = FT(0),
        snow_autoconversion_temp_ref = FT(273.15),
    )
    present = filter(collect(keys(defaults))) do name
        haskey(toml_dict.data, string(name))
    end
    loaded =
        isempty(present) ? (;) :
        CP.get_parameter_values(toml_dict, String.(present), "ClimaAtmos")
    p = merge(defaults, loaded)
    slope = FT(p.snow_autoconversion_temp_slope)
    T_ref = FT(p.snow_autoconversion_temp_ref)
    (isfinite(slope) && slope >= zero(FT)) || throw(
        ArgumentError(
            "snow_autoconversion_temp_slope must be finite and non-negative; " *
            "got $slope",
        ),
    )
    (isfinite(T_ref) && T_ref > zero(FT)) || throw(
        ArgumentError(
            "snow_autoconversion_temp_ref must be finite and positive; " *
            "got $T_ref",
        ),
    )
    return slope, T_ref
end

"""
    _override_cold_snow_autoconversion(mp, slope, T_ref)

Swap `mp.processes.snow_autoconversion` from `CMP.NoSupersaturation()` to
`ColdSnowAutoconversion()` with `(; τ, q_threshold, k, trnslt, T_ref, slope)`
stored in `mp.process_params.snow_autoconversion`. Returns `mp` unchanged
(`===`) when `mp === nothing`, `slope == 0`, or `snow_autoconversion` is not
`CMP.NoSupersaturation`.
"""
function _override_cold_snow_autoconversion(mp, slope, T_ref)
    (
        isnothing(mp) ||
        slope == zero(slope) ||
        !(mp.processes.snow_autoconversion isa CM.Parameters.NoSupersaturation)
    ) && return mp
    pp = mp.process_params.snow_autoconversion
    FT = typeof(pp.τ)
    procs = mp.processes
    procs_T = CM.Parameters.Microphysics1MOptions(;
        procs.cloud_liquid_formation,
        procs.cloud_ice_formation,
        procs.cloud_ice_melt,
        procs.cloud_liquid_freezing,
        procs.rain_autoconversion,
        snow_autoconversion = ColdSnowAutoconversion(),
        procs.rain_condensation_evaporation,
        procs.snow_deposition_sublimation,
        procs.snow_melt,
        procs.cloud_liquid_rain_accretion,
        procs.cloud_liquid_snow_accretion,
        procs.cloud_ice_rain_accretion,
        procs.cloud_ice_snow_accretion,
        procs.rain_snow_accretion,
        procs.vapor_relaxation,
    )
    pp_T = (;
        mp.process_params...,
        snow_autoconversion = (;
            τ = pp.τ,
            q_threshold = pp.q_threshold,
            k = pp.k,
            trnslt = CM.Common.logistic_translation(pp.k),
            T_ref = FT(T_ref),
            slope = FT(slope),
        ),
    )
    return CM.Parameters.Microphysics1MParams(;
        processes = procs_T,
        process_params = pp_T,
        mp.cloud,
        mp.precip,
        mp.air_properties,
        mp.terminal_velocity,
        mp.max_latent_heating_rate,
        mp.temperature_rain_collision_snow,
    )
end

"""
    _temp_dependent_snow_pdf_params(toml_dict)

Read and validate the optional TOML parameters controlling the temperature-
dependent snow PSD intercept (`TempDependentSnowPDF`): `snow_n0_temp_slope`
(`0` = default off), `snow_n0_temp_ref` (`273.15 K`), `snow_n0_ref`
(`1.5255e7 m⁻⁴`), and `snow_n0_max` (`8.0e8 m⁻⁴`). Reads all present keys
unconditionally so `strict_params = true` marks them used even when `slope == 0`.
"""
function _temp_dependent_snow_pdf_params(toml_dict::CP.ParamDict)
    FT = CP.float_type(toml_dict)
    defaults = (
        snow_n0_temp_slope = FT(0),
        snow_n0_temp_ref = FT(273.15),
        snow_n0_ref = FT(1.5255e7),
        snow_n0_max = FT(8.0e8),
    )
    present = filter(collect(keys(defaults))) do name
        haskey(toml_dict.data, string(name))
    end
    loaded =
        isempty(present) ? (;) :
        CP.get_parameter_values(toml_dict, String.(present), "ClimaAtmos")
    p = merge(defaults, loaded)
    slope = FT(p.snow_n0_temp_slope)
    T_ref = FT(p.snow_n0_temp_ref)
    n0_ref = FT(p.snow_n0_ref)
    n0_max = FT(p.snow_n0_max)
    (isfinite(slope) && slope >= zero(FT)) || throw(
        ArgumentError(
            "snow_n0_temp_slope must be finite and non-negative; got $slope",
        ),
    )
    (isfinite(T_ref) && T_ref > zero(FT)) || throw(
        ArgumentError(
            "snow_n0_temp_ref must be finite and positive; got $T_ref",
        ),
    )
    (isfinite(n0_ref) && n0_ref > zero(FT)) || throw(
        ArgumentError("snow_n0_ref must be finite and positive; got $n0_ref"),
    )
    (isfinite(n0_max) && n0_max >= n0_ref) || throw(
        ArgumentError(
            "snow_n0_max ($n0_max) must be finite and at least " *
            "snow_n0_ref ($n0_ref)",
        ),
    )
    return slope, T_ref, n0_ref, n0_max
end

"""
    _override_temp_dependent_snow_pdf(mp, slope, T_ref, n0_ref, n0_max)

Replace `mp.precip.snow.pdf` with `TempDependentSnowPDF{FT}` when `slope > 0`.
Returns `mp` unchanged (`===`) when `mp === nothing` or `slope == 0`.
"""
function _override_temp_dependent_snow_pdf(mp, slope, T_ref, n0_ref, n0_max)
    (isnothing(mp) || slope == zero(slope)) && return mp
    sno = mp.precip.snow
    FT = typeof(sno.ρᵢ)
    pdf_T = TempDependentSnowPDF{FT}(
        FT(n0_ref),
        FT(slope),
        FT(T_ref),
        FT(n0_max),
        log(FT(n0_max) / FT(n0_ref)),
    )
    snow_T = CM.Parameters.Snow(;
        pdf = pdf_T,
        sno.mass,
        sno.area,
        sno.vent,
        sno.aspr,
        sno.ρᵢ,
        sno.ρᵢ_bulk,
        sno.gamma_aspect_oblate,
        sno.gamma_aspect_prolate,
    )
    precip_T = CM.Parameters.PrecipPhaseParams1M(;
        mp.precip.rain,
        snow = snow_T,
    )
    return CM.Parameters.Microphysics1MParams(;
        mp.processes,
        mp.process_params,
        mp.cloud,
        precip = precip_T,
        mp.air_properties,
        mp.terminal_velocity,
        mp.max_latent_heating_rate,
        mp.temperature_rain_collision_snow,
    )
end

"""
    _override_updraft_ice_number_max(mp, N_max_up)

Return `mp` with `TemperatureDependentIceNumber`'s `N_max` set to `N_max_up`.
Returns `mp` unchanged (`===`) when `mp === nothing`, `N_max_up == 0`,
`FT(N_max_up) == fit.N_max`, or `cloud_ice_formation` is not
`TemperatureDependentIceNumber`.
"""
function _override_updraft_ice_number_max(mp, N_max_up)
    (
        isnothing(mp) ||
        N_max_up == zero(N_max_up) ||
        !(
            mp.processes.cloud_ice_formation isa
            CM.Parameters.TemperatureDependentIceNumber
        )
    ) && return mp
    fit = mp.process_params.cloud_ice_formation
    FT = typeof(fit.N_max)
    N_max_ft = FT(N_max_up)
    N_max_ft == fit.N_max && return mp
    fit_up = CM.Parameters.IceNumberTemperatureFit(;
        fit.N_ref,
        fit.a,
        fit.b,
        N_max = N_max_ft,
        fit.T_freeze,
        fit.T_dep_max,
        fit.T_vap_nuc,
    )
    pp_up = (; mp.process_params..., cloud_ice_formation = fit_up)
    return CM.Parameters.Microphysics1MParams(;
        mp.processes,
        process_params = pp_up,
        mp.cloud,
        mp.precip,
        mp.air_properties,
        mp.terminal_velocity,
        mp.max_latent_heating_rate,
        mp.temperature_rain_collision_snow,
    )
end

"""
    microphys_2m_parameters(FT)
    microphys_2m_parameters(toml_dict)

Build the `CloudMicrophysics` 2-moment warm-rain parameter set, without ice.

See `get_microphysics_2m_p3_parameters` for the variant that includes P3 ice.
"""
microphys_2m_parameters(::Type{FT}) where {FT <: AbstractFloat} =
    microphys_2m_parameters(create_toml_dict(FT))

function microphys_2m_parameters(toml_dict::CP.ParamDict)
    CM.Parameters.Microphysics2MParams(toml_dict; with_ice = false)
end

"""
    get_microphysics_2m_p3_parameters(FT)
    get_microphysics_2m_p3_parameters(toml_dict)

Build the parameter set for the 2-moment warm-rain plus P3 ice microphysics
scheme.

# Arguments

  - `FT`: Float type of the parameters, `Float32` or `Float64`.
  - `toml_dict`: `ClimaParams` parameter dictionary, as returned by
    `ClimaParams.create_toml_dict`.
"""
get_microphysics_2m_p3_parameters(::Type{FT}) where {FT <: AbstractFloat} =
    get_microphysics_2m_p3_parameters(create_toml_dict(FT))

function get_microphysics_2m_p3_parameters(toml_dict::CP.ParamDict)
    CM.Parameters.Microphysics2MParams(toml_dict; with_ice = true)
end

"""
    vert_diff_parameters(toml_dict)

Return the parameters of the simple vertical-diffusion schemes as a
`NamedTuple`: `C_E` [-], and the height scale `H` [m] and coefficient `D₀`
[m²/s] of `DecayWithHeightDiffusion`.
"""
function vert_diff_parameters(toml_dict)
    name_map = (; :C_E => :C_E, :H_diffusion => :H, :D_0_diffusion => :D₀)
    return CP.get_parameter_values(toml_dict, name_map, "ClimaAtmos")
end

"""
    external_forcing_parameters(toml_dict)

Return the GCM-driven external-forcing parameters as a `NamedTuple`: the
momentum and scalar relaxation timescales [s], and the minimum and maximum
heights over which the relaxation is applied [m].
"""
function external_forcing_parameters(toml_dict)
    efp_fields = [
        "gcmdriven_momentum_relaxation_timescale",
        "gcmdriven_scalar_relaxation_timescale",
        "gcmdriven_relaxation_minimum_height",
        "gcmdriven_relaxation_maximum_height",
    ]
    return CP.get_parameter_values(toml_dict, efp_fields, "ClimaAtmos")
end

"""
    prescribed_aerosol_parameters(toml_dict)

Return the optical and hygroscopic properties of the prescribed MERRA-2 aerosol
modes as a `NamedTuple`: the radii of the five sea-salt bins and of the sulfate
mode [m], their hygroscopicity parameters [-], their densities [kg/m³], and the
lognormal widths of the MAM3 coarse and accumulation modes [-].
"""
function prescribed_aerosol_parameters(toml_dict)
    name_map = (;
        :MERRA2_seasalt_aerosol_bin01_radius => :SSLT01_radius,
        :MERRA2_seasalt_aerosol_bin02_radius => :SSLT02_radius,
        :MERRA2_seasalt_aerosol_bin03_radius => :SSLT03_radius,
        :MERRA2_seasalt_aerosol_bin04_radius => :SSLT04_radius,
        :MERRA2_seasalt_aerosol_bin05_radius => :SSLT05_radius,
        :seasalt_aerosol_kappa => :seasalt_kappa,
        :seasalt_aerosol_density => :seasalt_density,
        :mam3_stdev_coarse => :seasalt_std,
        :MERRA2_sulfate_aerosol_radius => :sulfate_radius,
        :sulfate_aerosol_kappa => :sulfate_kappa,
        :sulfate_aerosol_density => :sulfate_density,
        :mam3_stdev_accum => :sulfate_std,
    )
    return CP.get_parameter_values(toml_dict, name_map, "ClimaAtmos")
end

"""
    trace_gas_parameters(toml_dict)

Return the fixed volume mixing ratios of the radiatively active trace gases as a
`NamedTuple` [mol/mol].

These are the values used wherever a gas is not read from a dataset; see the
Trace Gases page of the documentation.
"""
function trace_gas_parameters(toml_dict)
    name_map = (;
        :CO2_fixed_value => :CO2_fixed_value,
        :N2O_fixed_value => :N2O_fixed_value,
        :CO_fixed_value => :CO_fixed_value,
        :CH4_fixed_value => :CH4_fixed_value,
        :O2_fixed_value => :O2_fixed_value,
        :N2_fixed_value => :N2_fixed_value,
        :CCL4_fixed_value => :CCL4_fixed_value,
        :CFC11_fixed_value => :CFC11_fixed_value,
        :CFC12_fixed_value => :CFC12_fixed_value,
        :CFC22_fixed_value => :CFC22_fixed_value,
        :HFC143A_fixed_value => :HFC143A_fixed_value,
        :HFC125_fixed_value => :HFC125_fixed_value,
        :HFC23_fixed_value => :HFC23_fixed_value,
        :HFC32_fixed_value => :HFC32_fixed_value,
        :HFC134A_fixed_value => :HFC134A_fixed_value,
        :CF4_fixed_value => :CF4_fixed_value,
        :NO2_fixed_value => :NO2_fixed_value,
    )
    return CP.get_parameter_values(toml_dict, name_map, "ClimaAtmos")
end

"""
    to_svec(x)

Convert arrays to `SVector`s, recursively through `NamedTuple`s, and leave
everything else unchanged.

Parameter vectors arrive from ClimaParams as `Vector`s, which are not `isbits`
and so cannot be captured by GPU kernels.
"""
to_svec(x::AbstractArray) = SA.SVector{length(x)}(x)
to_svec(x) = x
to_svec(x::NamedTuple) = map(x -> to_svec(x), x)

"""
    TurbulenceConvectionParameters(FT, overrides = NamedTuple())
    TurbulenceConvectionParameters(toml_dict, overrides = NamedTuple())

Build the PROPHET (prognostic EDMF) parameter set from ClimaParams through an
explicit name map. `overrides` is merged last, so it wins over the TOML values.
"""
TurbulenceConvectionParameters(
    ::Type{FT},
    overrides = NamedTuple(),
) where {FT <: AbstractFloat} =
    TurbulenceConvectionParameters(create_toml_dict(FT), overrides)

function TurbulenceConvectionParameters(
    toml_dict::CP.ParamDict,
    overrides = NamedTuple(),
)
    name_map = (;
        :mixing_length_tke_surf_scale => :tke_surf_scale,
        :mixing_length_tke_surf_flux_coeff => :tke_surf_flux_coeff,
        :mixing_length_Ri_crit => :Ri_crit,
        :detr_buoy_coeff => :detr_buoy_coeff,
        :EDMF_max_area => :max_area,
        :mixing_length_smin_rm => :smin_rm,
        :entr_coeff => :entr_coeff,
        :entr_inv_length => :entr_inv_length,
        :entr_buoy_coeff => :entr_buoy_coeff,
        :entr_detr_buoy_inv_tau_max => :entr_detr_buoy_inv_tau_max,
        :detr_coeff => :detr_coeff,
        :EDMF_max_surface_area => :max_surface_area,
        :entr_param_vec => :entr_param_vec,
        :turb_entr_param_vec => :turb_entr_param_vec,
        :entr_mult_limiter_coeff => :entr_mult_limiter_coeff,
        :minimum_updraft_top => :min_updraft_top,
        :mixing_length_eddy_viscosity_coefficient => :tke_ed_coeff,
        :mixing_length_smin_ub => :smin_ub,
        :EDMF_min_area => :min_area,
        :detr_vertdiv_coeff => :detr_vertdiv_coeff,
        :detr_massflux_vertdiv_coeff => :detr_massflux_vertdiv_coeff,
        :max_area_limiter_power => :max_area_limiter_power,
        :min_area_limiter_power => :min_area_limiter_power,
        :pressure_normalmode_drag_coeff => :pressure_normalmode_drag_coeff,
        :mixing_length_Prandtl_number_scale => :Prandtl_number_scale,
        :mixing_length_Prandtl_number_0 => :Prandtl_number_0,
        :mixing_length_Prandtl_maximum => :Pr_max,
        :mixing_length_static_stab_coeff => :static_stab_coeff,
        :mixing_length_tke_coeff => :mixing_length_tke_coeff,
        :mixing_length_tke_l_inf => :mixing_length_tke_l_inf,
        :mixing_length_tke_tau_max => :mixing_length_tke_tau_max,
        :pressure_normalmode_buoy_coeff1 =>
            :pressure_normalmode_buoy_coeff1,
        :detr_inv_tau => :detr_inv_tau,
        :entr_inv_tau => :entr_inv_tau,
        :entr_detr_limit_inv_tau => :entr_detr_limit_inv_tau,
        :cloud_fraction_param_vec => :cloud_fraction_param_vec,
        :EDMF_sfc_mass_flux_ustar_coeff => :sfc_mass_flux_ustar_coeff,
        :EDMF_convective_zi => :convective_zi,
        :EDMF_sfc_mass_flux_cap_fraction => :sfc_mass_flux_cap_fraction,
    )
    parameters = CP.get_parameter_values(toml_dict, name_map, "ClimaAtmos")
    FT = CP.float_type(toml_dict)
    provisional_defaults = (;
        edmfx_updraft_kh_diffusion_factor = FT(1),
        # Tail entrainment (`tail_entrainment_increments`): the dynamical
        # entrainment draws the upper half, in moist static energy, of the
        # environment; fraction 1 = environment-mean air.
        edmf_tail_entr_fraction = FT(0.5),
        # Weight of the clear part of the environment in the updraft buoyancy
        # reference density (`set_updraft_reference_density_excess!`): 0 = the
        # grid-mean density, 1 = the clear-fraction blend.
        edmf_buoyancy_clear_env_weight = FT(1),
        # Gaussian height taper of the clear-environment weight; 0 = no taper.
        edmf_shallow_support_height_scale = FT(0),
        # Subsaturation term of the `InvZEntrainment` dynamical entrainment
        # (`subsaturation_entrainment_inv_length`); coefficient 0 = off.
        entr_subsat_coeff = FT(0),
        entr_subsat_power = FT(2),
        # Height gate of the subsaturation term (`subsaturation_height_gate`);
        # width 0 = no gate.
        entr_subsat_height_min = FT(0),
        entr_subsat_height_width = FT(0),
        # Environment relative humidity of the entrainment closures: false =
        # against saturation over the updraft condensate.
        edmf_subsat_uses_grid_mean_rh = false,
        turb_entr_height_scale = FT(0),
        turb_entr_tke_coeff = FT(0),
        pressure_drag_plume_radius_slope = FT(0),
        pressure_drag_plume_radius_max = FT(0),
        edmf_condensate_detr_coeff = FT(0),
        edmf_precip_detr_coeff = FT(0),
        edmf_detr_mix_coeff = FT(0),
        # Upper cap on TemperatureDependentIceNumber's N_ice inside
        # PrognosticEDMFX convective updrafts [1/m³]; 0 inherits
        # cloud_ice_number_max.
        edmf_updraft_cloud_ice_number_max = FT(0),
        edmf_gp_entr_weights = zeros(FT, 10),
        edmf_gp_detr_buoy_weights = zeros(FT, 10),
        edmf_gp_detr_mix_weights = zeros(FT, 10),
        edmf_gp_log_cap = FT(1.3862944),
        edmf_gp_ood_scale = FT(0.35),
    )
    provisional_present = filter(collect(keys(provisional_defaults))) do name
        haskey(toml_dict.data, string(name))
    end
    provisional_params =
        isempty(provisional_present) ? (;) :
        CP.get_parameter_values(
            toml_dict,
            String.(provisional_present),
            "ClimaAtmos",
        )
    parameters =
        merge(parameters, provisional_defaults, provisional_params, overrides)
    f_tail = parameters.edmf_tail_entr_fraction
    # The entrained air is the mean of a nonempty top fraction of the
    # environment, at most all of it.
    0 < f_tail <= 1 || throw(
        ArgumentError("edmf_tail_entr_fraction must lie in (0, 1]; got $f_tail"),
    )
    f_ev = parameters.edmf_buoyancy_clear_env_weight
    0 <= f_ev <= 1 || throw(
        ArgumentError("edmf_buoyancy_clear_env_weight must lie in [0, 1]; got $f_ev"),
    )
    (; entr_subsat_coeff, entr_subsat_power) = parameters
    entr_subsat_coeff >= 0 || throw(
        ArgumentError("entr_subsat_coeff must be nonnegative; got $entr_subsat_coeff"),
    )
    # A power below one gives the humidity factor an infinite derivative where
    # the draft and environment humidities meet.
    entr_subsat_power >= 1 || throw(
        ArgumentError("entr_subsat_power must be at least 1; got $entr_subsat_power"),
    )
    for name in (
        :edmf_shallow_support_height_scale,
        :entr_subsat_height_min,
        :entr_subsat_height_width,
    )
        value = parameters[name]
        value >= 0 ||
            throw(ArgumentError("$name must be nonnegative; got $value"))
    end
    parameters.edmf_subsat_uses_grid_mean_rh isa Bool || throw(
        ArgumentError(
            "edmf_subsat_uses_grid_mean_rh must be a Bool; got " *
            "$(parameters.edmf_subsat_uses_grid_mean_rh)",
        ),
    )
    parameters.edmf_condensate_detr_coeff >= 0 || throw(
        ArgumentError(
            "edmf_condensate_detr_coeff must be non-negative; got $(parameters.edmf_condensate_detr_coeff)",
        ),
    )
    parameters.edmf_precip_detr_coeff >= 0 || throw(
        ArgumentError(
            "edmf_precip_detr_coeff must be non-negative; got $(parameters.edmf_precip_detr_coeff)",
        ),
    )
    parameters.edmf_detr_mix_coeff >= 0 || throw(
        ArgumentError(
            "edmf_detr_mix_coeff must be non-negative; got $(parameters.edmf_detr_mix_coeff)",
        ),
    )
    n_max_up = parameters.edmf_updraft_cloud_ice_number_max
    (isfinite(n_max_up) && n_max_up >= 0) || throw(
        ArgumentError(
            "edmf_updraft_cloud_ice_number_max must be finite and " *
            "non-negative; got $n_max_up",
        ),
    )
    parameters.edmf_gp_log_cap > 0 || throw(
        ArgumentError(
            "edmf_gp_log_cap must be positive; got $(parameters.edmf_gp_log_cap)",
        ),
    )
    parameters.edmf_gp_ood_scale > 0 || throw(
        ArgumentError(
            "edmf_gp_ood_scale must be positive; got $(parameters.edmf_gp_ood_scale)",
        ),
    )
    for (wname, wvec) in (
        (:edmf_gp_entr_weights, parameters.edmf_gp_entr_weights),
        (:edmf_gp_detr_buoy_weights, parameters.edmf_gp_detr_buoy_weights),
        (:edmf_gp_detr_mix_weights, parameters.edmf_gp_detr_mix_weights),
    )
        length(wvec) == 10 || throw(
            ArgumentError("$wname must have length 10; got $(length(wvec))"),
        )
    end
    gp_entr_detr = _build_edmf_gp_entr_detr(
        parameters.edmf_gp_entr_weights,
        parameters.edmf_gp_detr_buoy_weights,
        parameters.edmf_gp_detr_mix_weights,
        parameters.edmf_gp_log_cap,
        parameters.edmf_gp_ood_scale,
    )
    tc_keys = filter(
        k -> !(
            k in (
                :edmf_gp_entr_weights,
                :edmf_gp_detr_buoy_weights,
                :edmf_gp_detr_mix_weights,
                :edmf_gp_log_cap,
                :edmf_gp_ood_scale,
            )
        ),
        keys(parameters),
    )
    parameters =
        merge(NamedTuple{tc_keys}(getproperty.(Ref(parameters), tc_keys)), (; gp_entr_detr))
    parameters = to_svec(parameters)
    # Held in the type, which keeps it out of GPU kernel arguments.
    parameters = merge(
        parameters,
        (; cloud_fraction_param_vec = Val(parameters.cloud_fraction_param_vec)),
    )
    VFT1 = typeof(parameters.entr_param_vec)
    VFT2 = typeof(parameters.turb_entr_param_vec)
    VTF3 = typeof(parameters.cloud_fraction_param_vec)
    GP = typeof(parameters.gp_entr_detr)
    CAP.TurbulenceConvectionParameters{FT, VFT1, VFT2, VTF3, GP}(; parameters...)
end

# Standardized `Π`-space tables (`D = 6`, `M = 10` regime anchors) and
# upper-triangular Cholesky precision factor `R_upper`
# (`R_mat' * R_mat = inv(K_ZZ)`) for `GPInvZEntrainment` and
# `GPBuoyancyDetrainment`.
const _EDMF_GP_MU_PI_F32 = (
    +0.101897f0,
    +0.201252f0,
    +0.170047f0,
    +0.130899f0,
    +0.269898f0,
    +0.022867f0,
)
const _EDMF_GP_INV_STD_PI_F32 = (
    2.378691f0,
    3.727750f0,
    10.484781f0,
    6.045007f0,
    2.484251f0,
    33.054142f0,
)
const _EDMF_GP_INV_ELL_PI_F32 = (
    0.800000f0,
    0.800000f0,
    0.800000f0,
    0.734561f0,
    0.800000f0,
    0.800000f0,
)
const _EDMF_GP_Z_ANCHORS_STD_F32 = (
    -0.474676f0, +2.461864f0, -0.478088f0, -0.208652f0, -0.516710f0, -0.748154f0,
    -0.215807f0, -0.092512f0, +0.809542f0, -0.585782f0, -0.619993f0, -0.755857f0,
    -0.164535f0, -0.420282f0, +0.211260f0, -0.677237f0, -0.473308f0, +0.585866f0,
    -2.621072f0, +0.639661f0, -0.832489f0, +1.556116f0, -0.227621f0, -0.168702f0,
    +0.051789f0, -0.635090f0, -0.759644f0, +0.160999f0, -0.238328f0, +0.274496f0,
    +0.346324f0, +0.194767f0, -1.135969f0, -0.236739f0, +0.164217f0, -0.744438f0,
    -0.204737f0, -0.468544f0, +0.676460f0, -0.506822f0, -0.379579f0, +1.468114f0,
    +0.375703f0, -0.631912f0, -0.602386f0, +0.625127f0, +0.669951f0, +0.594624f0,
    -1.220040f0, -0.512273f0, -1.026138f0, +1.169412f0, +0.669642f0, +0.038460f0,
    -2.621072f0, +0.232220f0, -1.268938f0, +2.219472f0, +4.096638f0, +0.028685f0,
)
const _EDMF_GP_R_UPPER_ARD_F32 = (
    +1.011765f0, -0.064934f0, -0.013090f0, -0.047108f0, +0.011941f0,
    -0.115395f0, -0.003780f0, +0.004209f0, -0.007431f0, -0.000563f0,
    +1.091798f0, -0.429145f0, -0.017694f0, -0.005104f0, -0.127292f0,
    +0.068405f0, +0.015050f0, -0.014490f0, +0.000198f0, +1.348192f0,
    -0.011221f0, -0.447180f0, -0.049177f0, -0.692930f0, +0.041040f0,
    +0.016082f0, -0.000164f0, +1.025311f0, -0.009114f0, -0.012924f0,
    -0.013699f0, +0.032391f0, -0.227599f0, -0.009775f0, +1.276227f0,
    -0.316507f0, -0.167165f0, -0.543944f0, -0.129737f0, +0.004751f0,
    +1.040677f0, -0.028107f0, -0.234866f0, -0.102756f0, +0.000426f0,
    +1.018236f0, -0.184121f0, -0.023476f0, +0.000410f0, +1.042834f0,
    -0.295969f0, -0.000263f0, +1.000360f0, -0.028644f0, +0.999950f0,
)
const _EDMF_GP_PI5_TTL_ONSET_F32 = 1.90f0
const _EDMF_GP_PI5_TTL_OFF_F32 = 2.40f0

function _gp_whiten_to_alpha(R_upper::NTuple{55, Float32}, ξ)
    α = zeros(Float64, 10)
    idx = 0
    for i in 1:10
        ξ_i = Float64(ξ[i])
        for j in i:10
            idx += 1
            α[j] += Float64(R_upper[idx]) * ξ_i
        end
    end
    return ntuple(j -> Float32(α[j]), Val(10))
end

function _build_edmf_gp_entr_detr(
    ξ_entr,
    ξ_detr_buoy,
    ξ_detr_mix,
    log_cap,
    ood_scale,
)
    return SparseMultiHeadMaternGP32{6, 10, 60, 55}(
        _EDMF_GP_MU_PI_F32,
        _EDMF_GP_INV_STD_PI_F32,
        _EDMF_GP_INV_ELL_PI_F32,
        _EDMF_GP_Z_ANCHORS_STD_F32,
        _gp_whiten_to_alpha(_EDMF_GP_R_UPPER_ARD_F32, ξ_entr),
        _gp_whiten_to_alpha(_EDMF_GP_R_UPPER_ARD_F32, ξ_detr_buoy),
        _gp_whiten_to_alpha(_EDMF_GP_R_UPPER_ARD_F32, ξ_detr_mix),
        _EDMF_GP_R_UPPER_ARD_F32,
        1.0f0,
        Float32(1 / Float64(ood_scale)),
        Float32(log_cap),
        _EDMF_GP_PI5_TTL_ONSET_F32,
        _EDMF_GP_PI5_TTL_OFF_F32,
    )
end

"""
    SGSQuadratureParameters(FT, overrides = NamedTuple())
    SGSQuadratureParameters(toml_dict, overrides = NamedTuple())

Build the SGS covariance, quadrature and cloud-fraction parameter set.

Most values come from ClimaParams through an explicit name map. The
provisional parameters (the cloud-species timescale switch, the
displacement-closure scales, the precipitation placement and the radiative
condensate inhomogeneity) take the defaults set here and are read from
`toml_dict` only when a run or calibration TOML defines them; the provisional
defaults of `sgs_variance_horizontal_scale_factor` and `cloud_fraction_eps_rel`
supersede their ClimaParams values the same way.

`overrides` is merged last, so it wins over both the TOML values and the
defaults above.
"""
SGSQuadratureParameters(
    ::Type{FT},
    overrides = NamedTuple(),
) where {FT <: AbstractFloat} =
    SGSQuadratureParameters(create_toml_dict(FT), overrides)

function SGSQuadratureParameters(
    toml_dict::CP.ParamDict,
    overrides = NamedTuple(),
)
    name_map = (;
        :diagnostic_covariance_coeff => :diagnostic_covariance_coeff,
        :Tq_correlation_coefficient => :Tq_correlation_coefficient,
        :sgs_variance_geometric_coeff => :sgs_variance_geometric_coeff,
        :sgs_variance_max_rel_std => :sgs_variance_max_rel_std,
        :sgs_liquid_uniform_fraction => :sgs_liquid_uniform_fraction,
        :sgs_ice_uniform_fraction => :sgs_ice_uniform_fraction,
        :cloud_fraction_steepness_scale => :cloud_fraction_steepness_scale,
        :cloud_fraction_sigma_abs => :cloud_fraction_sigma_abs,
        # Shared with CloudMicrophysics' 1M relaxation timescales.
        :condensation_evaporation_timescale =>
            :condensation_evaporation_timescale,
        :sublimation_deposition_timescale =>
            :sublimation_deposition_timescale,
    )
    parameters = CP.get_parameter_values(toml_dict, name_map, "ClimaAtmos")
    FT = CP.float_type(toml_dict)
    # Provisional parameters: defaults set here ahead of ClimaParams. Each is
    # read from the run/calibration toml when defined there and otherwise
    # falls back to the default below, which for a parameter that ClimaParams
    # already defines (`sgs_variance_horizontal_scale_factor`,
    # `cloud_fraction_eps_rel`) supersedes the ClimaParams default. Such a
    # parameter is kept out of `name_map`, so the parameter log does not
    # record the superseded ClimaParams value.
    # TODO: promote each default to ClimaParams (and the name_map above) once
    # it has been calibrated, and remove it from this block.
    provisional_defaults = (;
        # A positive value makes the Damköhler factor of the variance fidelity
        # and the cloud-species flux blend use the constant
        # `condensation_evaporation_timescale` and
        # `sublimation_deposition_timescale`; zero uses the per-cell 1M
        # relaxation times (`cloud_species_relaxation_time`).
        sgs_cloud_species_constant_timescales = FT(1),
        # Weight [-] of the mean updraft velocity and velocity [m/s] of
        # detrained condensate in the `Kessler1M` autoconversion velocity of
        # the environment (`env_autoconversion_velocity`): with both zero, the
        # autoconversion is evaluated at the environment vertical velocity.
        sgs_env_autoconversion_updraft_velocity_weight = FT(0),
        sgs_env_autoconversion_detrained_velocity = FT(0),
        # Unresolved vertical motions and horizontal scale factor in the
        # variance closure (`floor_displacement_length`,
        # `set_covariance_cache!`): horizontal grid scale multiplier [-],
        # velocity scale [m/s] at the reference horizontal grid scale [m], the
        # exponent of its growth with the grid scale, and the persistence time
        # [s] in quiescent neutral air. Calibrated against the within-cell
        # moments of 3.75 km global MPAS (DYAMOND) aggregated onto the model's
        # own cubed-sphere nodes (ne16/30/60), with the closure inputs computed
        # by the model's operators (`hgrad_invariant!`, Van Leer `∂z`, `N²_disp`)
        # on the MPAS native levels; `c_Δx` is specific to that horizontal
        # gradient operator. One set fits ne16–ne60 and both the 130- and
        # 63-level vertical grids; `τ_0` is bounded only from below (≳ 100 s).
        # TODO: ClimaParams defines `sgs_variance_horizontal_scale_factor`
        # with default 1, which this entry supersedes; move this default, and
        # the other provisional defaults of this block, to ClimaParams in one
        # go (see https://github.com/CliMA/ClimaAtmos.jl/pull/4913).
        sgs_variance_horizontal_scale_factor = FT(1.24),
        sgs_variance_vertical_velocity_floor = FT(1.08),
        sgs_variance_floor_reference_resolution = FT(1.2e5),
        sgs_variance_floor_resolution_exponent = FT(2 // 3),
        sgs_variance_floor_time_scale = FT(300),
        # Per-variable displacement scale ratios (θ_li relative to q_tot) and
        # horizontal displacement cross-correlation (`set_covariance_cache!`).
        sgs_variance_theta_horizontal_scale_ratio = FT(0.88),
        sgs_variance_theta_vertical_scale_ratio = FT(0.38),
        sgs_variance_horizontal_cross_correlation = FT(0.74),
        # Truncation, in standard deviations, of the Gaussian displacement in
        # the equilibrium condensate (`truncated_displacement_condensate`).
        sgs_displacement_truncation = FT(3),
        # Equilibrium-ratio modulator weight (see `sgs_variance_fidelity`).
        sgs_fidelity_equilibrium_weight = FT(0.5),
        # Updraft rule for the variance fidelity (`sgs_variance_fidelity_model:
        # updraft`): α σ_S = c_u q_c,up, bounded below by α_min and above by the
        # equilibrium bound 1/(1 − w_eq). c_u is fitted to FastEddy BOMEX and
        # SGP environment liquid, against the model's own BOMEX updraft (0.75
        # against the LES updraft). α_min is provisional.
        sgs_fidelity_updraft_coeff = FT(0.6),
        # Stratiform-regime updraft fidelity coefficient (-1 equals
        # `sgs_fidelity_updraft_coeff`), updraft condensate-share reference
        # `φ_ref`, warm-ramp temperature bounds [K], and blend mode
        # (0 = linear in `c_u`, 1 = linear in `1 / c_u`).
        sgs_fidelity_updraft_coeff_stratiform = FT(-1),
        sgs_fidelity_updraft_share_ref = FT(0.35),
        sgs_fidelity_updraft_warm_ramp_start = FT(263.15),
        sgs_fidelity_updraft_warm_ramp_end = FT(273.15),
        sgs_fidelity_updraft_inv_blend = FT(0),
        sgs_fidelity_updraft_min = FT(0.05),
        # Precipitation-fraction placement of rain and snow over the quadrature:
        # the fraction of the rain and snow on the precipitation shaft
        # (0 = uniform, 1 = all on the shaft). A uniform placement evaporates
        # 2.5-4.5x the rain of 3.75 km MPAS truth within ne30 cells; the shaft
        # with a floor of 0.1 matches it to ~0.9-1.4.
        sgs_precip_incloud_fraction = FT(0.55),
        # Species-specific snow shaft fraction (-1 inherits
        # `sgs_precip_incloud_fraction` for 0-ULP parity).
        sgs_snow_incloud_fraction = FT(-1),
        # Overlap precipitation fraction (`set_precip_fraction!`): per-level
        # decay of the max-random overlap recursion; 1 = maximum overlap.
        sgs_precip_overlap_decay = FT(0.9),
        # Vertical decorrelation length [m] for `sgs_precip_overlap_mode:
        # "height_decay"` (`exp(-Δz / L)`); Inf = no height decay.
        sgs_precip_overlap_length = FT(Inf),
        # Floor on the overlap precipitation fraction seen by the placement:
        # the shaft is never narrower than about a fifth of the cell.
        sgs_precip_fraction_floor = FT(0.21),
        # Cloud-fraction floor of the in-cloud specific humidity at which the
        # 1M cloud liquid and cloud ice terminal velocities are evaluated
        # (`set_precipitation_velocities!`): 1 = the mean specific humidity.
        sgs_cloud_sedimentation_cf_floor = FT(1),
        # Unresolved in-cloud condensate inhomogeneity seen by radiation
        # (`cloud_condensate_relative_variance`): relative variance 0.25, a
        # relative standard deviation of 0.5, within the 0.4–0.8 observed for
        # the liquid water path of overcast marine stratocumulus. Applied to all
        # cloud types; ice and convective clouds are likely more inhomogeneous.
        cloud_condensate_relative_variance_floor = FT(0.25),
        # Shortwave subgrid cloud inhomogeneity closure: "truncated_gaussian"
        # (default, bit-identical to baseline), "boutle2014", or
        # "boutle2014_phase".
        cloud_inhomogeneity_model = "truncated_gaussian",
        # Floor on the cloud-fraction width as a fraction of the subsaturation
        # deficit (`_sgs_augmented_sigma`): 0 = the absolute floor alone.
        # TODO: ClimaParams defines `cloud_fraction_eps_rel` with default 0.02
        # and describes it as the scale of a `q_sat` term; update the default
        # and the description there when this default moves to ClimaParams.
        cloud_fraction_eps_rel = FT(0.05),
    )
    # A run toml defines a parameter that ClimaParams also defines when it
    # appears in the override dictionary or, for a `toml_dict` assembled
    # without one, when its value differs from the ClimaParams default:
    # `toml_dict.data` holds the merged values and alone cannot tell the two
    # sources apart.
    default_toml_dict = CP.create_toml_dict(FT)
    provisional_present = filter(collect(keys(provisional_defaults))) do name
        key = string(name)
        haskey(default_toml_dict.data, key) ?
        (
            (!isnothing(toml_dict.override_dict) &&
                haskey(toml_dict.override_dict, key)) ||
            toml_dict.data[key]["value"] !=
            default_toml_dict.data[key]["value"]
        ) :
        haskey(toml_dict.data, key)
    end
    provisional_params =
        isempty(provisional_present) ? (;) :
        CP.get_parameter_values(
            toml_dict,
            String.(provisional_present),
            "ClimaAtmos",
        )
    parameters =
        merge(parameters, provisional_defaults, provisional_params, overrides)
    r_h_θq = parameters.sgs_variance_horizontal_cross_correlation
    -1 <= r_h_θq <= 1 || throw(
        ArgumentError(
            "sgs_variance_horizontal_cross_correlation must lie in [-1, 1] " *
            "for the SGS covariance to be positive semi-definite; got $r_h_θq",
        ),
    )
    c = parameters.sgs_displacement_truncation
    # The variance-preserving stretch divides by the truncated variance
    # `1 − 2c φ(c) / Z = O(c²)`, which `normal_cdf` resolves for `c ≥ 1`.
    c >= 1 || throw(
        ArgumentError(
            "sgs_displacement_truncation must be at least 1; got $c",
        ),
    )
    for (name, value) in (
        (:sgs_fidelity_updraft_coeff, parameters.sgs_fidelity_updraft_coeff),
        (:sgs_fidelity_updraft_min, parameters.sgs_fidelity_updraft_min),
        (:cloud_fraction_eps_rel, parameters.cloud_fraction_eps_rel),
        (
            :sgs_env_autoconversion_updraft_velocity_weight,
            parameters.sgs_env_autoconversion_updraft_velocity_weight,
        ),
        (
            :sgs_env_autoconversion_detrained_velocity,
            parameters.sgs_env_autoconversion_detrained_velocity,
        ),
    )
        value >= 0 || throw(ArgumentError("$name must be non-negative; got $value"))
    end
    c_u_strat = parameters.sgs_fidelity_updraft_coeff_stratiform
    c_u_strat == -1 || c_u_strat >= 0 ||
        throw(
            ArgumentError(
                "sgs_fidelity_updraft_coeff_stratiform must be -1 or " *
                "non-negative; got $c_u_strat",
            ),
        )
    φ_ref = parameters.sgs_fidelity_updraft_share_ref
    φ_ref > 0 || throw(
        ArgumentError(
            "sgs_fidelity_updraft_share_ref must be positive; got $φ_ref",
        ),
    )
    T_warm_start = parameters.sgs_fidelity_updraft_warm_ramp_start
    T_warm_end = parameters.sgs_fidelity_updraft_warm_ramp_end
    (T_warm_start > 0 && T_warm_end > T_warm_start) || throw(
        ArgumentError(
            "sgs_fidelity_updraft_warm_ramp_start and _end must satisfy " *
            "0 < start < end; got ($T_warm_start, $T_warm_end)",
        ),
    )
    inv_blend = parameters.sgs_fidelity_updraft_inv_blend
    (inv_blend == 0 || inv_blend == 1) || throw(
        ArgumentError(
            "sgs_fidelity_updraft_inv_blend must be 0 or 1; got $inv_blend",
        ),
    )
    if inv_blend == 1
        c_u_conv = parameters.sgs_fidelity_updraft_coeff
        (c_u_conv > 0 && (c_u_strat == -1 || c_u_strat > 0)) || throw(
            ArgumentError(
                "sgs_fidelity_updraft_inv_blend == 1 requires positive " *
                "updraft fidelity coefficients; got ($c_u_conv, $c_u_strat)",
            ),
        )
    end
    w_eq = parameters.sgs_fidelity_equilibrium_weight
    0 <= w_eq <= 1 || throw(
        ArgumentError("sgs_fidelity_equilibrium_weight must lie in [0, 1]; got $w_eq"),
    )
    rv_floor = parameters.cloud_condensate_relative_variance_floor
    rv_floor >= 0 || throw(
        ArgumentError(
            "cloud_condensate_relative_variance_floor must be non-negative; " *
            "got $rv_floor",
        ),
    )
    cf_floor = parameters.sgs_cloud_sedimentation_cf_floor
    0 < cf_floor <= 1 || throw(
        ArgumentError(
            "sgs_cloud_sedimentation_cf_floor must lie in (0, 1]; " *
            "got $cf_floor",
        ),
    )
    inhom_raw = parameters.cloud_inhomogeneity_model
    inhom_model = if inhom_raw isa CAP.CloudInhomogeneityModel
        inhom_raw
    elseif inhom_raw == "truncated_gaussian"
        CAP.TruncatedGaussianInhomogeneity
    elseif inhom_raw == "boutle2014"
        CAP.Boutle2014Inhomogeneity
    elseif inhom_raw == "boutle2014_phase"
        CAP.Boutle2014PhaseInhomogeneity
    else
        throw(
            ArgumentError(
                "cloud_inhomogeneity_model must be \"truncated_gaussian\", " *
                "\"boutle2014\", or \"boutle2014_phase\"; got $(repr(inhom_raw))",
            ),
        )
    end
    parameters = merge(parameters, (; cloud_inhomogeneity_model = inhom_model))
    β_sno = parameters.sgs_snow_incloud_fraction
    (β_sno == -1 || (0 <= β_sno <= 1)) || throw(
        ArgumentError(
            "sgs_snow_incloud_fraction must be -1 or in [0, 1]; got $β_sno",
        ),
    )
    L_ov = parameters.sgs_precip_overlap_length
    L_ov > 0 || throw(
        ArgumentError(
            "sgs_precip_overlap_length must be positive (or Inf); got $L_ov",
        ),
    )
    CAP.SGSQuadratureParameters{FT}(; parameters...)
end

"""
    SurfaceTemperatureParameters(FT, overrides = NamedTuple())
    SurfaceTemperatureParameters(toml_dict, overrides = NamedTuple())

Build the prescribed analytic sea-surface-temperature parameter set, with
`overrides` merged over the ClimaParams values.
"""
SurfaceTemperatureParameters(
    ::Type{FT},
    overrides = NamedTuple(),
) where {FT <: AbstractFloat} =
    SurfaceTemperatureParameters(create_toml_dict(FT), overrides)

function SurfaceTemperatureParameters(
    toml_dict::CP.ParamDict,
    overrides = NamedTuple(),
)
    name_map = (;
        :SST_mean => :SST_mean,
        :SST_delta => :SST_delta,
        :SST_wavelength => :SST_wavelength,
        :SST_wavelength_latitude => :SST_wavelength_latitude,
    )
    parameters = CP.get_parameter_values(toml_dict, name_map, "ClimaAtmos")
    parameters = merge(parameters, overrides)
    FT = CP.float_type(toml_dict)
    CAP.SurfaceTemperatureParameters{FT}(; parameters...)
end

"""
    NonOrographicGravityWaveParameters(FT, overrides = NamedTuple())
    NonOrographicGravityWaveParameters(toml_dict, overrides = NamedTuple())

Build the Alexander-Dunkerton non-orographic gravity-wave parameter set, with
`overrides` merged over the ClimaParams values.
"""
NonOrographicGravityWaveParameters(
    ::Type{FT},
    overrides = NamedTuple(),
) where {FT <: AbstractFloat} =
    NonOrographicGravityWaveParameters(create_toml_dict(FT), overrides)

function NonOrographicGravityWaveParameters(
    toml_dict::CP.ParamDict,
    overrides = NamedTuple(),
)
    name_map = (;
        :nogw_source_pressure => :source_pressure,
        :nogw_damp_pressure => :damp_pressure,
        :nogw_source_height => :source_height,
        :nogw_Bw => :Bw,
        :nogw_Bn => :Bn,
        :nogw_dc => :dc,
        :nogw_cmax => :cmax,
        :nogw_c0 => :c0,
        :nogw_nk => :nk,
        :nogw_cw => :cw,
        :nogw_cw_tropics => :cw_tropics,
        :nogw_cn => :cn,
        :nogw_Bt_0 => :Bt_0,
        :nogw_Bt_n => :Bt_n,
        :nogw_Bt_s => :Bt_s,
        :nogw_Bt_eq => :Bt_eq,
        :nogw_phi0_n => :ϕ0_n,
        :nogw_phi0_s => :ϕ0_s,
        :nogw_dphi_n => :dϕ_n,
        :nogw_dphi_s => :dϕ_s,
    )
    parameters = CP.get_parameter_values(toml_dict, name_map, "ClimaAtmos")
    parameters = merge(parameters, overrides)
    FT = CP.float_type(toml_dict)
    CAP.NonOrographicGravityWaveParameters{FT}(; parameters...)
end


"""
    OrographicGravityWaveParameters(FT, overrides = NamedTuple())
    OrographicGravityWaveParameters(toml_dict, overrides = NamedTuple())

Build the Garner orographic gravity-wave parameter set, with `overrides` merged
over the ClimaParams values.
"""
OrographicGravityWaveParameters(
    ::Type{FT},
    overrides = NamedTuple(),
) where {FT <: AbstractFloat} =
    OrographicGravityWaveParameters(create_toml_dict(FT), overrides)

function OrographicGravityWaveParameters(
    toml_dict::CP.ParamDict,
    overrides = NamedTuple(),
)
    name_map = (;
        :ogw_mountain_height_width_exponent => :γ, # L ∝ h^γ (equation 14, paper suggests γ ≈ 0.4)
        :ogw_number_density_exponent => :ϵ, # number density of orography in a grid cell, n(h) ∝ h^(-ε)
        :ogw_mountain_shape_parameter => :β, # L(z) = L_b(1 - z/h)^β (equation 12), β=1 for triangular mountains and β<1 for blunt mounrains, β>1 for pointy mountains
        :ogw_critical_height_threshold => :h_frac, # h_crit = h_frac * (V / N)
        :ogw_density_scale_factor => :ρscale,
        :ogw_reference_mountain_width => :L0, # L_0 = 80 km
        :ogw_linear_drag_coefficient => :a0, # a_0 = 0.9
        :ogw_nonlinear_drag_coefficient => :a1, # a_1 = 3.0
        :ogw_critical_froude_number => :Fr_crit, # Fr_crit = 0.7
        :ogw_smoothing_scale_fraction => :α_smoothing, # L = α·Δx
        :ogw_tofd_coefficient => :a_tofd, # TOFD amplitude relative to the IFS
    )
    parameters = CP.get_parameter_values(toml_dict, name_map, "ClimaAtmos")
    parameters = merge(parameters, overrides)
    FT = CP.float_type(toml_dict)
    CAP.OrographicGravityWaveParameters{FT}(; parameters...)
end


"""
    BeresSourceParameters(FT, overrides = NamedTuple())
    BeresSourceParameters(toml_dict, overrides = NamedTuple())

Build the Beres convective-source parameter set, with `overrides` merged over
the ClimaParams values.
"""
BeresSourceParameters(
    ::Type{FT},
    overrides = NamedTuple(),
) where {FT <: AbstractFloat} =
    BeresSourceParameters(create_toml_dict(FT), overrides)

function BeresSourceParameters(toml_dict::CP.ParamDict, overrides = NamedTuple())
    name_map = (;
        :nogw_beres_Q0_threshold => :Q0_threshold,
        :nogw_beres_scale_factor => :scale_factor,
        :nogw_beres_sigma_x => :σ_x,
        :nogw_beres_nu_min => :ν_min,
        :nogw_beres_nu_max => :ν_max,
        :nogw_beres_n_nu => :n_ν,
        :nogw_beres_h_heat_min => :h_heat_min,
        :nogw_beres_n_h_avg => :n_h_avg,
        :nogw_beres_delta_h_frac => :Δh_frac,
        :nogw_beres_z_bot_floor => :z_bot_floor,
        :nogw_beres_steady_dc_frac => :steady_dc_frac,
        :nogw_beres_L_system => :L_system,
    )
    parameters = CP.get_parameter_values(toml_dict, name_map, "ClimaAtmos")
    parameters = merge(parameters, overrides)
    FT = CP.float_type(toml_dict)
    CAP.BeresSourceParameters{FT}(; parameters...)
end

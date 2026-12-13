import CloudMicrophysics as CM

"""
    get_microphysics_model(parsed_args, params = nothing)

Build the microphysics model selected by the `microphysics_model` config key.

Accepted values:

  - `"dry"`: `DryModel`, no water in the model.
  - `"0M"`: `EquilibriumMicrophysics0M`, instantaneous removal of supersaturation.
  - `"1M"`: `NonEquilibriumMicrophysics1M`, built from the config keys parsed by
    `get_microphysics_1m_options`.
  - `"2M"`: `NonEquilibriumMicrophysics2M`.

`"2MP3"` raises an `ArgumentError`, because the coupled microphysics sweep of
the post-ARK column step does not support P3 ice. Any other value raises an
error. `params` is accepted for interface uniformity with the
other model getters and is unused.
"""
function get_microphysics_model(parsed_args, params = nothing)
    model_name = parsed_args["microphysics_model"]
    if model_name == "dry"
        DryModel()
    elseif model_name == "0M"
        EquilibriumMicrophysics0M()
    elseif model_name == "1M"
        NonEquilibriumMicrophysics1M(; get_microphysics_1m_options(parsed_args)...)
    elseif model_name == "2M"
        NonEquilibriumMicrophysics2M()
    elseif model_name == "2MP3"
        throw(
            ArgumentError(
                "`microphysics_model: \"2MP3\"` is not supported: the coupled \
                 microphysics sweep of the post-ARK column step does not \
                 support P3 ice. Use \"2M\" for two-moment microphysics.",
            ),
        )
    else
        error(
            "Unknown microphysics_model `$model_name`. Expected: " *
            "\"dry\", \"0M\", \"1M\", or \"2M\".",
        )
    end
end

"""
    get_precipitation_evaporation_0m(parsed_args)

Return whether the below-cloud evaporation of the 0-moment precipitation flux is
on, from the `precipitation_evaporation_0m` config key: `"Kessler"` (the
Kessler-type evaporation of CloudMicrophysics `Evaporation0M`) → `true`, `~`
(null, the default) → `false`. Parsed with `parse_option`, so an unknown string
raises an error. The option is only valid with `microphysics_model: "0M"`, and
needs a positive `precipitation_evaporation_coefficient` (the ClimaParams
default is positive); both are checked in `microphysics_0m_parameters`.
"""
get_precipitation_evaporation_0m(parsed_args) =
    !isnothing(
        parse_option(
            get(parsed_args, "precipitation_evaporation_0m", nothing),
            Dict("Kessler" => :Kessler),
            "precipitation_evaporation_0m",
        ),
    )

"""
    get_microphysics_1m_options(parsed_args)

Parse the config keys for 1-moment microphysics into a `NamedTuple` of keyword
arguments for [`NonEquilibriumMicrophysics1M`](@ref).

The keys select the process-option type that controls dispatch inside
`coupled_step_1m` (time stepping) and `bulk_microphysics_tendencies`
(diagnostics and Beres GWD); a value of `~` (null) disables the process
(`nothing`).
Values are looked up with `parse_option`, so an unknown string raises an error listing
the valid choices. Each option string names the `CM.Parameters` type it maps to:

  - `cloud_liquid_formation`: `"CloudLiquidFormation"`.
  - `cloud_ice_formation`: `"PrescribedIceNumber"`, `"TemperatureDependentIceNumber"`,
    `"ConstantTimescale"`, `"TemperatureDependent"`.
  - `cloud_ice_melt`: `"CloudIceMelt"`.
  - `cloud_liquid_freezing`: `"HomogeneousAndHeterogeneous"`, `"Homogeneous"`, `"Heterogeneous"`.
  - `rain_autoconversion`: `"Kessler1M"`, `"PrescribedNd"`, `"KK2000"`. `Kessler1M` is the Kessler
    scheme whose timescale and threshold blend between convective and stratiform values with the
    vertical velocity of the subdomain being evaluated (grid mean, updraft, or environment). The
    stratiform values are the convective ones times the dimensionless scales (both
    default 1.0, giving the classic velocity-independent scheme). `KK2000` is the Khairoutdinov and
    Kogan (2000) autoconversion (`KK2000Autoconversion`) with the cloud droplet number prescribed by
    the ClimaParams `prescribed_cloud_droplet_number_concentration`, the value also used by the
    radiation effective radius.
  - `snow_autoconversion`: `"NoSupersaturation"`, `"WithSupersaturation"`.
  - `rain_condensation_evaporation`: `"RainEvaporation"`.
  - `snow_deposition_sublimation`: `"SublimationOnly"`, `"DepositionAndSublimation"`,
    `"DepositionWithoutCloudCondensate"` (no snow deposition where cloud liquid or cloud ice is
    present).
  - `snow_melt`: `"SnowMelt"`.
  - `cloud_liquid_rain_accretion`: `"CloudLiquidRainAccretion"` (Marshall-Palmer kernel) or
    `"KK2000"` (Khairoutdinov and Kogan 2000 rate, `KK2000Accretion`).
  - `cloud_liquid_snow_accretion`: `"CloudLiquidSnowAccretion"`.
  - `cloud_ice_rain_accretion`: `"CloudIceRainAccretion"`.
  - `cloud_ice_snow_accretion`: `"CloudIceSnowAccretion"`.
  - `rain_snow_accretion`: `"RainSnowAccretion"`.
  - `vapor_relaxation`: `"Joint"` (default) or `"PerProcess"`, the coupling of the
    vapor-driven phase changes in the `LinearizedAverage` substep solver (not a process; cannot be `~`).
"""
function get_microphysics_1m_options(parsed_args)
    CMP = CM.Parameters

    cloud_liquid_formation = parse_option(
        parsed_args["cloud_liquid_formation"],
        Dict("CloudLiquidFormation" => CMP.CloudLiquidFormation()),
        "cloud_liquid_formation",
    )
    cloud_ice_formation = parse_option(
        parsed_args["cloud_ice_formation"],
        Dict(
            "PrescribedIceNumber" =>
                CMP.PrescribedIceNumber(),
            "TemperatureDependentIceNumber" =>
                CMP.TemperatureDependentIceNumber(),
            "ConstantTimescale" =>
                CMP.ConstantTimescale(),
            "TemperatureDependent" =>
                CMP.TemperatureDependent(),
        ),
        "cloud_ice_formation",
    )
    cloud_ice_melt = parse_option(
        parsed_args["cloud_ice_melt"],
        Dict("CloudIceMelt" => CMP.CloudIceMelt()),
        "cloud_ice_melt",
    )
    rain_autoconversion = parse_option(
        parsed_args["rain_autoconversion"],
        Dict(
            "Kessler1M" => CMP.Kessler1M(),
            "PrescribedNd" => CMP.PrescribedNd(),
            "KK2000" => CMP.KK2000Autoconversion(),
        ),
        "rain_autoconversion",
    )
    snow_autoconversion = parse_option(
        parsed_args["snow_autoconversion"],
        Dict(
            "NoSupersaturation" =>
                CMP.NoSupersaturation(),
            "WithSupersaturation" =>
                CMP.WithSupersaturation(),
        ),
        "snow_autoconversion",
    )
    rain_condensation_evaporation = parse_option(
        parsed_args["rain_condensation_evaporation"],
        Dict("RainEvaporation" => CMP.RainEvaporation()),
        "rain_condensation_evaporation",
    )
    cloud_liquid_freezing = parse_option(
        parsed_args["cloud_liquid_freezing"],
        Dict(
            "HomogeneousAndHeterogeneous" =>
                CMP.HomogeneousAndHeterogeneous(),
            "Homogeneous" =>
                CMP.Homogeneous(),
            "Heterogeneous" =>
                CMP.Heterogeneous(),
        ),
        "cloud_liquid_freezing",
    )
    snow_deposition_sublimation = parse_option(
        parsed_args["snow_deposition_sublimation"],
        Dict(
            "SublimationOnly" => CMP.SublimationOnly(),
            "DepositionAndSublimation" =>
                CMP.DepositionAndSublimation(),
            "DepositionWithoutCloudCondensate" =>
                CMP.DepositionWithoutCloudCondensate(),
        ),
        "snow_deposition_sublimation",
    )
    snow_melt = parse_option(
        parsed_args["snow_melt"],
        Dict("SnowMelt" => CMP.SnowMelt()),
        "snow_melt",
    )
    cloud_liquid_rain_accretion = parse_option(
        parsed_args["cloud_liquid_rain_accretion"],
        Dict(
            "CloudLiquidRainAccretion" =>
                CMP.CloudLiquidRainAccretion(),
            "KK2000" => CMP.KK2000Accretion(),
        ),
        "cloud_liquid_rain_accretion",
    )
    cloud_liquid_snow_accretion = parse_option(
        parsed_args["cloud_liquid_snow_accretion"],
        Dict(
            "CloudLiquidSnowAccretion" =>
                CMP.CloudLiquidSnowAccretion(),
        ),
        "cloud_liquid_snow_accretion",
    )
    cloud_ice_rain_accretion = parse_option(
        parsed_args["cloud_ice_rain_accretion"],
        Dict(
            "CloudIceRainAccretion" =>
                CMP.CloudIceRainAccretion(),
        ),
        "cloud_ice_rain_accretion",
    )
    cloud_ice_snow_accretion = parse_option(
        parsed_args["cloud_ice_snow_accretion"],
        Dict(
            "CloudIceSnowAccretion" =>
                CMP.CloudIceSnowAccretion(),
        ),
        "cloud_ice_snow_accretion",
    )
    rain_snow_accretion = parse_option(
        parsed_args["rain_snow_accretion"],
        Dict(
            "RainSnowAccretion" =>
                CMP.RainSnowAccretion(),
        ),
        "rain_snow_accretion",
    )

    vapor_relaxation = parse_option(
        parsed_args["vapor_relaxation"],
        Dict(
            "Joint" => CMP.JointVaporRelaxation(),
            "PerProcess" => CMP.PerProcessVaporRelaxation(),
        ),
        "vapor_relaxation",
    )
    return (;
        cloud_liquid_formation,
        cloud_ice_formation,
        cloud_ice_melt,
        cloud_liquid_freezing,
        rain_autoconversion,
        snow_autoconversion,
        rain_condensation_evaporation,
        snow_deposition_sublimation,
        snow_melt,
        cloud_liquid_rain_accretion,
        cloud_liquid_snow_accretion,
        cloud_ice_rain_accretion,
        cloud_ice_snow_accretion,
        rain_snow_accretion,
        vapor_relaxation,
    )
end

"""
    parse_option(value, options_map, key_name)

Look up `value` in `options_map` (a `Dict{String, T}`) and return the corresponding
option object.

Return `nothing` when `value` is `nothing` (YAML `~` / null). Raise an error listing the
valid keys, labelled with `key_name`, when `value` is not a key of `options_map`.
"""
function parse_option(value, options_map, key_name)
    isnothing(value) && return nothing
    haskey(options_map, value) && return options_map[value]
    valid = join(sort(collect(keys(options_map))), ", ")
    error("Invalid `$key_name`: \"$value\". Valid options: $valid")
end

"""
    get_sgs_quadrature(parsed_args, params = nothing)

Build the `SGSQuadrature` used to integrate microphysics over the subgrid-scale PDF, or
`nothing` when `use_sgs_quadrature` is `false` (also the fallback when the key is
absent).

The distribution comes from `get_sgs_distribution`, the number of quadrature points per
dimension from `quadrature_order` (2 if the key is absent), and the float type from
`FLOAT_TYPE`. The clipping bounds `T_min` [K] and `q_max` [kg/kg] are taken from
`params` when it is given, and otherwise default to 150 K and 0.1 kg/kg.
"""
function get_sgs_quadrature(parsed_args, params = nothing)
    use_sgs_quadrature = get(parsed_args, "use_sgs_quadrature", false)
    use_sgs_quadrature || return nothing
    FT = parsed_args["FLOAT_TYPE"] == "Float64" ? Float64 : Float32
    distribution = get_sgs_distribution(parsed_args)
    quadrature_order = get(parsed_args, "quadrature_order", 2)
    T_min = isnothing(params) ? FT(150) : FT(CAP.T_min_sgs(params))
    q_max = isnothing(params) ? FT(0.1) : FT(CAP.q_max_sgs(params))
    return SGSQuadrature(FT; quadrature_order, distribution, T_min, q_max)
end

"""
    get_insolation_form(parsed_args; setup_components)

Build the insolation model selected by the `insolation` config key.

When `setup_components` supplies an insolation model, that model wins and the config key is
ignored. Otherwise:

  - `"idealized"`: `IdealizedInsolation`.
  - `"timevarying"`: `TimeVaryingInsolation`.
  - `"rcemipii"`: `RCEMIPIIInsolation`.
  - `"externaldriventv"`: `ExternalTVInsolation`.
  - `"larcform1"`: `Larcform1Insolation`.

Any other value raises an error.
"""
function get_insolation_form(parsed_args; setup_components)
    isnothing(setup_components.insolation) || return setup_components.insolation
    insolation = parsed_args["insolation"]
    return if insolation == "idealized"
        IdealizedInsolation()
    elseif insolation == "timevarying"
        TimeVaryingInsolation()
    elseif insolation == "rcemipii"
        RCEMIPIIInsolation()
    elseif insolation == "externaldriventv"
        ExternalTVInsolation()
    elseif insolation == "larcform1"
        Larcform1Insolation()
    else
        error(
            """Unknown insolation `$insolation`. Expected: "idealized", "timevarying", "rcemipii", "externaldriventv", or "larcform1".""",
        )
    end
end

"""
    get_hyperdiffusion_model(parsed_args, ::Type{FT}) where {FT}

Build the hyperdiffusion model selected by the `hyperdiff` config key.

  - `"Hyperdiffusion"`: `Hyperdiffusion{FT}` built from
    `vorticity_hyperdiffusion_coefficient`, `divergence_damping_factor`, and
    `hyperdiffusion_prandtl_number`.
  - `"CAM_SE"`: the fixed CAM-SE coefficient set from `cam_se_hyperdiffusion`. The three
    coefficient keys above must still match the CAM-SE values, otherwise an assertion
    fails; set `hyperdiff: Hyperdiffusion` to choose them freely.
  - `~` (null): `nothing`, no hyperdiffusion.

Any other value raises an error.
"""
function get_hyperdiffusion_model(parsed_args, ::Type{FT}) where {FT}
    hyperdiff_name = parsed_args["hyperdiff"]
    if hyperdiff_name == "Hyperdiffusion"
        return Hyperdiffusion{FT}(;
            ν₄_vorticity_coeff = parsed_args["vorticity_hyperdiffusion_coefficient"],
            divergence_damping_factor = parsed_args["divergence_damping_factor"],
            prandtl_number = parsed_args["hyperdiffusion_prandtl_number"],
        )
    elseif hyperdiff_name == "CAM_SE"
        # Ensure the user isn't trying to set the values manually from the config as CAM_SE defines a set of hyperdiffusion coefficients
        cam_se_hyperdiff = cam_se_hyperdiffusion(FT)
        coeff_pairs = [
            (cam_se_hyperdiff.ν₄_vorticity_coeff, "vorticity_hyperdiffusion_coefficient"),
            (cam_se_hyperdiff.divergence_damping_factor, "divergence_damping_factor"),
            (cam_se_hyperdiff.prandtl_number, "hyperdiffusion_prandtl_number"),
        ]

        for (cam_coef, config_coef) in coeff_pairs
            # check to machine precision
            config_val = FT(parsed_args[config_coef])
            @assert isapprox(cam_coef, config_val, atol = 1e-8) "CAM_SE hyperdiffusion overwrites $config_coef, use `hyperdiff: Hyperdiffusion` to set this value manually in the config instead."
        end
        return cam_se_hyperdiff
    elseif isnothing(hyperdiff_name)
        return nothing
    else
        error(
            """Uncaught hyperdiff `$hyperdiff_name`. Expected: ~ | "Hyperdiffusion" | "CAM_SE".""",
        )
    end
end

"""
    get_vertical_diffusion_model(disable_momentum_vertical_diffusion, parsed_args, params, ::Type{FT}) where {FT}

Build the vertical diffusion model selected by the `vert_diff` config key.

  - `~` (null): `nothing`, no vertical diffusion.
  - `"VerticalDiffusion"`: `VerticalDiffusion` with `C_E` from the vertical diffusion
    parameters.
  - `"DecayWithHeightDiffusion"`: `DecayWithHeightDiffusion` with scale height `H` and
    surface diffusivity `D₀` from the vertical diffusion parameters.

Any other value raises an error. `disable_momentum_vertical_diffusion` is a `Bool` type
parameter of the returned model that turns off momentum diffusion while keeping scalar
diffusion (set for Held-Suarez runs by `get_atmos`).
"""
function get_vertical_diffusion_model(
    disable_momentum_vertical_diffusion,
    parsed_args,
    params,
    ::Type{FT},
) where {FT}
    vert_diff_name = parsed_args["vert_diff"]
    vdp = CAP.vert_diff_params(params)
    return if isnothing(vert_diff_name)
        nothing
    elseif vert_diff_name == "VerticalDiffusion"
        VerticalDiffusion{disable_momentum_vertical_diffusion, FT}(;
            C_E = vdp.C_E,
        )
    elseif vert_diff_name == "DecayWithHeightDiffusion"
        DecayWithHeightDiffusion{disable_momentum_vertical_diffusion, FT}(;
            H = vdp.H,
            D₀ = vdp.D₀,
        )
    else
        error(
            """Uncaught vert_diff `$vert_diff_name`. Expected: ~ | "VerticalDiffusion" | "DecayWithHeightDiffusion".""",
        )
    end
end

"""
    get_non_orographic_gravity_wave_model(parsed_args, params, ::Type{FT}) where {FT}

Build the `NonOrographicGravityWave` model when `non_orographic_gravity_wave` is `true`,
and return `nothing` when it is `false` (no other value is allowed).

Spectrum and source parameters are taken from `params.non_orographic_gravity_wave_params`.
When `nogw_beres_source` is `true`, a `BeresSourceParams` convective source built from
`params.beres_source_params` is attached; this requires `turbconv = "prognostic_edmfx"`,
and, if `nogw_beres_heating_latent` is also `true`, `microphysics_model = "1M"`. A
warning is emitted when the phase-speed grid has no exact `c = 0` bin (`cmax / dc` not an
integer), because the steady Beres component is then skipped.
"""
function get_non_orographic_gravity_wave_model(
    parsed_args,
    params,
    ::Type{FT},
) where {FT}
    nogw_name = parsed_args["non_orographic_gravity_wave"]
    @assert nogw_name in (true, false)
    if nogw_name == false && get(parsed_args, "nogw_beres_source", false)
        @warn "nogw_beres_source is true but non_orographic_gravity_wave is false; ignoring Beres source"
    end
    if get(parsed_args, "nogw_beres_source", false) && nogw_name == true
        turbconv = get(parsed_args, "turbconv", nothing)
        if turbconv === nothing || turbconv == "edonly_edmfx"
            error(
                "nogw_beres_source requires turbconv to be " *
                "'prognostic_edmfx' " *
                "(got: $turbconv)",
            )
        end
        # Canonical latent heating (Q_lat = Σ_p L_p R_p) needs explicit per-phase
        # conversion rates (1-moment microphysics) AND per-draft in-cloud state
        # (PrognosticEDMFX).
        if get(parsed_args, "nogw_beres_heating_latent", false)
            mp_model = get(parsed_args, "microphysics_model", "dry")
            if mp_model != "1M" || turbconv != "prognostic_edmfx"
                error(
                    "nogw_beres_heating_latent requires microphysics_model=\"1M\" " *
                    "and turbconv=\"prognostic_edmfx\" (got microphysics_model=" *
                    "\"$mp_model\", turbconv=\"$turbconv\")",
                )
            end
        end
    end
    return if nogw_name == true
        (;
            source_pressure,
            damp_pressure,
            source_height,
            Bw,
            Bn,
            dc,
            cmax,
            c0,
            nk,
            cw,
            cw_tropics,
            cn,
            Bt_0,
            Bt_n,
            Bt_s,
            Bt_eq,
            ϕ0_n,
            ϕ0_s,
            dϕ_n,
            dϕ_s,
        ) = params.non_orographic_gravity_wave_params

        # Construct Beres (2004) convective source parameters.
        beres_source = if get(parsed_args, "nogw_beres_source", false)
            bsp = params.beres_source_params
            BeresSourceParams{FT}(;
                Q0_threshold = FT(bsp.Q0_threshold),
                beres_scale_factor = FT(bsp.scale_factor),
                σ_x = FT(bsp.σ_x),
                ν_min = FT(bsp.ν_min),
                ν_max = FT(bsp.ν_max),
                n_ν = Int(bsp.n_ν),
                h_heat_min = FT(bsp.h_heat_min),
                n_h_avg = Int(bsp.n_h_avg),
                Δh_frac = FT(bsp.Δh_frac),
                z_bot_floor = FT(bsp.z_bot_floor),
                beres_steady_dc_frac = FT(bsp.steady_dc_frac),
                beres_L_system = FT(bsp.L_system),
                # beres_steady_source defaults true on the struct (no YAML switch); it
                # is toggled implicitly by the phase-speed grid (deposits only with a c=0
                # bin, see the warning below).
                heating_latent = get(
                    parsed_args,
                    "nogw_beres_heating_latent",
                    false,
                ),
                detailed_diagnostics = get(
                    parsed_args,
                    "nogw_beres_detailed_diagnostics",
                    false,
                ),
            )
        else
            nothing
        end

        # The steady (ν=0) Beres component is always computed; it deposits into the
        # c=0 phase-speed bin only when one exists (cmax/dc integer, so it lands in a
        # bin the transient spectrum leaves at zero, no double-counting). Without a
        # c=0 bin it gracefully no-ops in the kernel — warn once here so the silent
        # skip is not a surprise. The default grid (cmax=100, dc=0.8 → 125) has one.
        if !isnothing(beres_source)
            ratio = cmax / dc
            if abs(ratio - round(ratio)) > sqrt(eps(FT))
                @warn(
                    "Beres steady (ν=0) source has no exact c=0 phase-speed bin " *
                    "(cmax/dc = $ratio is not an integer for cmax=$cmax, dc=$dc); " *
                    "the steady component will be skipped. Set cmax/dc to an integer " *
                    "(e.g. nogw_cmax/nogw_dc) to enable it."
                )
            end
        end

        NonOrographicGravityWave(;
            source_pressure,
            damp_pressure,
            source_height,
            Bw,
            Bn,
            dc,
            cmax,
            c0,
            nk,
            cw,
            cw_tropics,
            cn,
            Bt_0,
            Bt_n,
            Bt_s,
            Bt_eq,
            ϕ0_n,
            ϕ0_s,
            dϕ_n,
            dϕ_s,
            beres_source,
        )
    else
        nothing
    end
end

"""
    get_orographic_gravity_wave_model(parsed_args, params, ::Type{FT}) where {FT}

Build the orographic gravity wave model selected by the `orographic_gravity_wave` config
key.

  - `~` (null): `nothing`, no orographic gravity wave drag.
  - `"raw_topo"`, `"raw_topo_online"`, or `"gfdl_restart"`:
    `FullOrographicGravityWave`, parameterized by the source of the subgrid
    topography statistics and by the `topography` key, with coefficients from
    `params.orographic_gravity_wave_params`. `"raw_topo"` loads a preprocessed
    HDF5 artifact, `"raw_topo_online"` runs the preprocessing pipeline at
    initialization, and `"gfdl_restart"` regrids the GFDL restart file.

Any other value raises an error, and so does any orographic gravity wave with
`topography: "NoWarp"`, and `"gfdl_restart"` with any topography but `"Earth"` (its drag
file is Earth's).
"""
function get_orographic_gravity_wave_model(parsed_args, params, ::Type{FT}) where {FT}
    ogw_name = parsed_args["orographic_gravity_wave"]
    isnothing(ogw_name) && return nothing
    parsed_args["topography"] == "NoWarp" && error(
        """orographic_gravity_wave = "$ogw_name" needs a surface with topography, but \
        topography is "NoWarp" (flat). Set topography (e.g. "Earth") or \
        orographic_gravity_wave: ~.""",
    )
    ogw_name == "gfdl_restart" && parsed_args["topography"] != "Earth" &&
        error(
            """orographic_gravity_wave = "gfdl_restart" reads Earth's drag file, so it \
            needs topography: "Earth", but topography is "$(parsed_args["topography"])". \
            Use "raw_topo" or "raw_topo_online", which compute the drag for this \
            topography.""",
        )
    return if ogw_name == "raw_topo" ||
              ogw_name == "raw_topo_online" ||
              ogw_name == "gfdl_restart"
        (; γ, ϵ, β, h_frac, ρscale, L0, a0, a1, Fr_crit, α_smoothing, a_tofd) =
            params.orographic_gravity_wave_params
        topo_info = Val(Symbol(parsed_args["orographic_gravity_wave"]))
        topography = Val(Symbol(parsed_args["topography"]))
        FullOrographicGravityWave{FT, typeof(topo_info), typeof(topography)}(;
            γ,
            ϵ,
            β,
            h_frac,
            ρscale,
            L0,
            a0,
            a1,
            Fr_crit,
            α_smoothing,
            a_tofd,
            topo_info,
            topography,
        )
    else
        error(
            """Unknown orographic_gravity_wave `$ogw_name`. Expected: ~, "gfdl_restart", "raw_topo", or "raw_topo_online".""",
        )
    end
end

"""
    get_radiation_mode(parsed_args, ::Type{FT}; setup_components) where {FT}

Build the radiation model selected by the `rad` config key.

When `rad` is unset and `setup_components` supplies a radiation model, that model is used.
Otherwise:

  - `~` (null): `nothing`, no radiation.
  - `"gray"`: `RRTMGPI.GrayRadiation`.
  - `"clearsky"`: `RRTMGPI.ClearSkyRadiation`.
  - `"allsky"`: `RRTMGPI.AllSkyRadiation`.
  - `"allskywithclear"`: `RRTMGPI.AllSkyRadiationWithClearSkyDiagnostics`.
  - `"held_suarez"`: `HeldSuarezForcing`.
  - `"DYCOMS"`: `RadiationDYCOMS{FT}`.
  - `"TRMM_LBA"`: `RadiationTRMM_LBA`.
  - `"ISDAC"`: `RadiationISDAC{FT}`.

Any other value raises an error. The RRTMGP modes also read `idealized_h2o`,
`idealized_clouds`, `prescribe_clouds_in_radiation` (through
`get_cloud_in_radiation`), `cloud_inhomogeneity_in_sw_radiation`,
`add_isothermal_boundary_layer`, `aerosol_radiation`, `radiation_reset_rng_seed`,
`radiation_include_snow`, and `deep_atmosphere`; `idealized_clouds` and
prescribed clouds are mutually exclusive, and the cloud-related keys warn when
used with a non-all-sky mode. `radiation_include_snow` additionally requires
an all-sky mode and a snow-carrying microphysics model (enforced in
`check_case_consistency`).
"""
function get_radiation_mode(parsed_args, ::Type{FT}; setup_components) where {FT}
    radiation_name = parsed_args["rad"]
    # Use setup default only when config doesn't explicitly set rad
    if isnothing(radiation_name) && !isnothing(setup_components.radiation_mode)
        return setup_components.radiation_mode
    end
    idealized_h2o = parsed_args["idealized_h2o"]
    idealized_clouds = parsed_args["idealized_clouds"]
    cloud = get_cloud_in_radiation(parsed_args)
    sw_cloud_inhomogeneity = parsed_args["cloud_inhomogeneity_in_sw_radiation"]
    if idealized_clouds && (cloud isa PrescribedCloudInRadiation)
        error(
            "idealized_clouds and prescribe_clouds_in_radiation cannot be true at the same time",
        )
    end
    add_isothermal_boundary_layer = parsed_args["add_isothermal_boundary_layer"]
    aerosol_radiation = parsed_args["aerosol_radiation"]
    aerosol_radiation_nd = get(parsed_args, "aerosol_radiation_nd", false)
    reset_rng_seed = parsed_args["radiation_reset_rng_seed"]
    deep_atmosphere = parsed_args["deep_atmosphere"]
    include_snow = parsed_args["radiation_include_snow"]
    dust_ssa_550_min = Float64(get(parsed_args, "rrtmgp_dust_ssa_550_min", 0.0))
    (
        isfinite(dust_ssa_550_min) &&
        (dust_ssa_550_min == 0 || 0 < dust_ssa_550_min <= 1)
    ) || throw(
        ArgumentError(
            "rrtmgp_dust_ssa_550_min must be 0 or in (0, 1]; got $dust_ssa_550_min",
        ),
    )
    if !(radiation_name in ("allsky", "allskywithclear")) && reset_rng_seed
        @warn "reset_rng_seed does not have any effect with $radiation_name radiation option"
    end
    if !(radiation_name in ("allsky", "allskywithclear")) && aerosol_radiation_nd
        @warn "aerosol_radiation_nd does not have any effect with $radiation_name radiation option"
    end
    if !(radiation_name in ("allsky", "allskywithclear")) && include_snow
        @warn "radiation_include_snow does not have any effect with $radiation_name radiation option"
    end
    if !(radiation_name in ("allsky", "allskywithclear")) &&
       (cloud isa PrescribedCloudInRadiation)
        @warn "prescribe_clouds_in_radiation does not have any effect with $radiation_name radiation option"
    end
    return if radiation_name == "gray"
        RRTMGPI.GrayRadiation(;
            add_isothermal_boundary_layer,
            deep_atmosphere,
        )
    elseif radiation_name == "clearsky"
        RRTMGPI.ClearSkyRadiation(;
            idealized_h2o,
            add_isothermal_boundary_layer,
            aerosol_radiation,
            deep_atmosphere,
            dust_ssa_550_min,
        )
    elseif radiation_name in ("allsky", "allskywithclear")
        Mode =
            radiation_name == "allsky" ? RRTMGPI.AllSkyRadiation :
            RRTMGPI.AllSkyRadiationWithClearSkyDiagnostics
        Mode(;
            idealized_h2o,
            idealized_clouds,
            cloud,
            sw_cloud_inhomogeneity,
            add_isothermal_boundary_layer,
            aerosol_radiation,
            aerosol_radiation_nd,
            include_snow,
            reset_rng_seed,
            deep_atmosphere,
            dust_ssa_550_min,
        )
    elseif radiation_name == "held_suarez"
        HeldSuarezForcing()
    elseif radiation_name == "DYCOMS"
        RadiationDYCOMS{FT}()
    elseif radiation_name == "TRMM_LBA"
        RadiationTRMM_LBA()
    elseif radiation_name == "ISDAC"
        RadiationISDAC{FT}()
    elseif isnothing(radiation_name)
        nothing
    else
        error(
            """Unknown rad `$radiation_name`. Expected: ~, "clearsky", "gray", "allsky", "allskywithclear", "held_suarez", "DYCOMS", "TRMM_LBA", or "ISDAC".""",
        )
    end
end


"""
    get_sgs_distribution(parsed_args)

Build the subgrid-scale distribution selected by the `sgs_distribution` config key.

  - `"gaussian"`: `GaussianSGS`, the bivariate Gaussian, with the
    conditional-moment node rule for the 1M microphysics.
  - `"mean"`: `GridMeanSGS`, grid-mean values only, no SGS sampling.

Any other value raises an error. Called from `get_sgs_quadrature`.
"""
function get_sgs_distribution(parsed_args)
    dist_name = parsed_args["sgs_distribution"]
    return if dist_name == "gaussian"
        GaussianSGS()
    elseif dist_name == "mean"
        GridMeanSGS()
    else
        error("Invalid sgs_distribution $(dist_name). Use: gaussian, mean")
    end
end

"""
    get_tracer_nonnegativity_method(parsed_args)

Build the tracer nonnegativity constraint selected by the
`tracer_nonnegativity_method` config key, or `nothing` when the key is `~` (null).

A `_qtot` suffix on the value extends the constraint to `q_tot`; it is encoded as the
`Bool` type parameter of the returned object.

  - `"elementwise_constraint"`: `TracerNonnegativityElementConstraint`.
  - `"vapor_constraint"`: `TracerNonnegativityVaporConstraint`.
  - `"vapor_tendency"`: `TracerNonnegativityVaporTendency` (ignores `_qtot`).
  - `"vertical_water_borrowing"`: `TracerNonnegativityVerticalWaterBorrowing` (ignores
    `_qtot`).

Any other value raises an error.
"""
function get_tracer_nonnegativity_method(parsed_args)
    method = parsed_args["tracer_nonnegativity_method"]
    isnothing(method) && return nothing
    qtot = endswith(method, "_qtot")  # whether to apply tracer nonnegativity to qtot as well
    method = qtot ? chop(method; tail = 5) : method
    return if method == "elementwise_constraint"
        TracerNonnegativityElementConstraint{qtot}()
    elseif method == "vapor_constraint"
        TracerNonnegativityVaporConstraint{qtot}()
    elseif method == "vapor_tendency"
        qtot && @warn("`tracer_nonnegativity_method` $(method) does not support \
                       `_qtot` suffix. qtot will be ignored.")
        TracerNonnegativityVaporTendency()
    elseif method == "vertical_water_borrowing"
        qtot && @warn("`tracer_nonnegativity_method` $(method) does not support \
                       `_qtot` suffix. qtot will be ignored.")
        TracerNonnegativityVerticalWaterBorrowing()
    else
        error("Invalid `tracer_nonnegativity_method` $(method)")
    end
end

"""
    get_cloud_model(parsed_args, params)

Build the cloud fraction model selected by the `cloud_model` config key.

  - `"grid_scale"`: `GridScaleCloud`, cloud fraction from grid-mean conditions.
  - `"quadrature"`: `QuadratureCloud`, cloud fraction from an SGS-quadrature integral.
  - `"MLCloud"`: neural-network cloud fraction; the architecture named by
    `cloud_nn_architecture` is loaded from the `cloud_fraction_nn` artifact and combined
    with the parameter vector held in `params`.

Any other value raises an error.
"""
function get_cloud_model(parsed_args, params)
    cloud_model = parsed_args["cloud_model"]
    FT = parsed_args["FLOAT_TYPE"] == "Float64" ? Float64 : Float32

    return if cloud_model == "grid_scale"
        GridScaleCloud()
    elseif cloud_model == "quadrature"
        QuadratureCloud()
    elseif cloud_model == "MLCloud"
        nn_filepath = joinpath(
            @clima_artifact("cloud_fraction_nn"),
            parsed_args["cloud_nn_architecture"],
        )
        nn_param_vec = FT.(CAP.cloud_fraction_param_vec(params))
        # build the model
        build_mlcloud(nn_filepath, nn_param_vec)
    else
        error("Invalid cloud_model $(cloud_model)")
    end
end

"""
    get_cloud_in_radiation(parsed_args)

Choose how clouds enter the radiation calculation, from the
`prescribe_clouds_in_radiation` config key: `nothing` when the key is `~` (null),
`PrescribedCloudInRadiation` when `true`, and `InteractiveCloudInRadiation` when
`false`. Called from `get_radiation_mode`.
"""
function get_cloud_in_radiation(parsed_args)
    isnothing(parsed_args["prescribe_clouds_in_radiation"]) && return nothing
    return parsed_args["prescribe_clouds_in_radiation"] ?
           PrescribedCloudInRadiation() : InteractiveCloudInRadiation()
end


"""
    get_subsidence_model(setup_components)

Return the `LargeScaleSubsidence` forcing supplied by `setup_components`, or `nothing` when
the setup prescribes no subsidence profile. There is no config key for this: subsidence
is owned by the setup chosen through `initial_condition`.
"""
function get_subsidence_model(setup_components)
    profile = setup_components.subsidence
    return isnothing(profile) ? nothing : LargeScaleSubsidence(profile)
end

"""
    get_large_scale_advection_model(setup_components)

Return the `LargeScaleAdvection` forcing supplied by `setup_components`, or `nothing` when
the setup prescribes no large-scale advective tendencies.

The setup's temperature-tendency profile is evaluated in terms of the Exner function, so
the returned closure supplies `dTdt` as a potential-temperature tendency converted with
`TD.exner_given_pressure`.
"""
function get_large_scale_advection_model(setup_components)
    data = setup_components.ls_adv
    isnothing(data) && return nothing
    prof_dqtdt = (_, _, _, z) -> data.prof_dqtdt(z)
    prof_dTdt =
        (thermo_params, p, _, z) ->
            data.prof_dTdt(TD.exner_given_pressure(thermo_params, p), z)
    return LargeScaleAdvection(prof_dTdt, prof_dqtdt)
end

"""
    get_external_forcing_model(parsed_args, ::Type{FT}; setup_components) where {FT}

Build the external (single-column) forcing selected by the `external_forcing` config
key.

Only two values are accepted:

  - `~` (null): the forcing supplied by `setup_components`, if any. This is the preferred
    route, and the only one for the `ISDAC`, `ForcingFromFile`, and
    `ReanalysisTimeVarying` cases, whose `initial_condition` setup supplies the matching
    forcing automatically.
  - `"ReanalysisMonthlyAveragedDiurnal"`: `ExternalDrivenTVForcing` reading the
    monthly-averaged diurnal ERA5 file for the site, generating it first when it is
    missing or written in a stale layout, and wrapping it with a periodic calendar so the
    single stored day repeats.

Any other value raises an error. `"ReanalysisMonthlyAveragedDiurnal"` requires
`config = "column"`, and `era5_diurnal_warming` may only be set (to a number) with it.
Before returning, `warn_if_run_exceeds_forcing` compares `t_end` with the time span of
the forcing file.
"""
function get_external_forcing_model(parsed_args, ::Type{FT}; setup_components) where {FT}
    external_forcing = parsed_args["external_forcing"]

    if external_forcing == "ReanalysisMonthlyAveragedDiurnal"
        @assert parsed_args["config"] == "column" "ReanalysisMonthlyAveragedDiurnal is only supported in column mode."
    end
    if !isnothing(parsed_args["era5_diurnal_warming"])
        @assert external_forcing == "ReanalysisMonthlyAveragedDiurnal" "era5_diurnal_warming is only supported for ReanalysisMonthlyAveragedDiurnal."
        @assert parsed_args["era5_diurnal_warming"] isa Number "era5_diurnal_warming is expected to be a number, but was supplied as a $(typeof(parsed_args["era5_diurnal_warming"]))"
    end

    model = if isnothing(external_forcing)
        # Preferred (and only) route for setup-driven forcing: with no
        # `external_forcing` key, the forcing comes from the setup chosen by
        # `initial_condition` (GCM, ARMVARANAL, ReanalysisTimeVarying, ISDAC, and
        # ForcingFromFile all supply their own).
        setup_components.external_forcing
    elseif external_forcing == "ReanalysisMonthlyAveragedDiurnal"
        # The one forcing that differs from the initial condition: monthly-
        # averaged diurnal ERA5, paired with `initial_condition: ReanalysisTimeVarying`.
        # The file stores one repeating day, so repeat it in time.
        ExternalDrivenTVForcing(
            era5_datasets(parsed_args, FT; monthly = true);
            time_interpolation_method = ColumnDatasets.periodic_calendar_method(),
        )
    else
        error(
            """`external_forcing` accepts only `~` (default; the forcing then comes from the `initial_condition` setup) or "ReanalysisMonthlyAveragedDiurnal", but got `$external_forcing`. The `GCM`/`ISDAC`/`ForcingFromFile`/`ReanalysisTimeVarying` values are supplied automatically by their `initial_condition` setup and are no longer accepted here.""",
        )
    end

    warn_if_run_exceeds_forcing(model, parsed_args)
    return model
end

"""
    warn_if_run_exceeds_forcing(forcing, parsed_args)

Warn when the run length `t_end` exceeds the time span covered by an
`ExternalDrivenTVForcing` file.

Periodically wrapping forcing gets an informational message instead, since it simply
repeats; non-wrapping forcing gets a warning, because the run errors once it passes the
file's last time. A no-op for every other forcing type. Called from
`get_external_forcing_model`.
"""
warn_if_run_exceeds_forcing(_, _) = nothing
function warn_if_run_exceeds_forcing(
    forcing::ExternalDrivenTVForcing,
    parsed_args,
)
    haskey(parsed_args, "t_end") && !isnothing(parsed_args["t_end"]) ||
        return nothing
    start_date = parse_date(parsed_args["start_date"])
    run_seconds = time_to_seconds(parsed_args["t_end"])
    file_seconds =
        ColumnDatasets.file_time_span(forcing.dataset, start_date)
    run_seconds <= file_seconds && return nothing

    days(x) = round(x / 86400; digits = 2)
    if ColumnDatasets.wraps_periodically(forcing.time_interpolation_method)
        @info "External forcing file covers $(days(file_seconds)) days, the \
               run is $(days(run_seconds)) days. The forcing repeats \
               periodically past the file."
    else
        @warn "External forcing file covers $(days(file_seconds)) days but the \
               run is $(days(run_seconds)) days. This forcing does not wrap, so \
               the run will error when it passes the file's last time. Extend \
               the file or shorten `t_end`."
    end
    return nothing
end

"""
    get_turbconv_model(FT, parsed_args, turbconv_params)

Build the turbulence-convection model selected by the `turbconv` config key.

  - `"prognostic_edmfx"`: `PrognosticEDMFX` with `n_updrafts` from `updraft_number`,
    `prognostic_tke`, and minimum updraft area from `turbconv_params`.
  - `"edonly_edmfx"`: `EDOnlyEDMFX`, eddy diffusivity without mass flux.
  - `~` (null) or `"edmfx"`: `nothing`.

Any other value raises an error.
"""
function get_turbconv_model(FT, parsed_args, turbconv_params)
    turbconv = parsed_args["turbconv"]
    n_updrafts = parsed_args["updraft_number"]
    prognostic_tke = parsed_args["prognostic_tke"]
    area_fraction = turbconv_params.min_area
    return if turbconv == "prognostic_edmfx"
        PrognosticEDMFX{n_updrafts, prognostic_tke}(area_fraction)
    elseif turbconv == "edonly_edmfx"
        EDOnlyEDMFX()
    elseif isnothing(turbconv) || turbconv == "edmfx"
        nothing
    else
        error(
            """Unknown turbconv `$turbconv`. Expected: ~, "edmfx", "prognostic_edmfx", or "edonly_edmfx".""",
        )
    end
end

"""
    get_entrainment_model(parsed_args)

Build the EDMFX entrainment closure selected by the `edmfx_entr_model` config key.

  - `"PiGroups"`: `PiGroupsEntrainment`.
  - `"Generalized"`: `InvZEntrainment`.
  - `"GPInvZ"`: `GPInvZEntrainment`.

Any other value raises an error.
"""
function get_entrainment_model(parsed_args)
    entr_model = parsed_args["edmfx_entr_model"]
    return if entr_model == "PiGroups"
        PiGroupsEntrainment()
    elseif entr_model == "Generalized"
        InvZEntrainment()
    elseif entr_model == "GPInvZ"
        GPInvZEntrainment()
    else
        error(
            "Invalid entr_model $(entr_model): expected \"Generalized\", \"PiGroups\", or \"GPInvZ\"",
        )
    end
end

"""
    get_detrainment_model(parsed_args)

Build the EDMFX detrainment closure selected by the `edmfx_detr_model` config key.

  - `"Generalized"`: `BuoyancyVelocityDetrainment`.
  - `"GPBuoyancy"`: `GPBuoyancyDetrainment`.

Any other value raises an error.
"""
function get_detrainment_model(parsed_args)
    detr_model = parsed_args["edmfx_detr_model"]
    return if detr_model == "Generalized"
        BuoyancyVelocityDetrainment()
    elseif detr_model == "GPBuoyancy"
        GPBuoyancyDetrainment()
    else
        error(
            "Invalid detr_model $(detr_model): expected \"Generalized\" or \"GPBuoyancy\"",
        )
    end
end

"""
    check_case_consistency(parsed_args)

Assert that the configuration describes a self-consistent case, erroring otherwise.

Checks that `config` is one of `"sphere"`, `"column"`, `"box"`, `"plane"`; that an ISDAC
run (`initial_condition: ISDAC`) uses a moist microphysics model; and that
prescribed flow is used only with flat topography. Each check is independent.
Called at the top of `get_atmos`.
"""
function check_case_consistency(parsed_args)
    ic = parsed_args["initial_condition"]
    microphysics = parsed_args["microphysics_model"]
    vert_diff = parsed_args["vert_diff"]
    turbconv = parsed_args["turbconv"]
    topography = parsed_args["topography"]
    prescribed_flow = parsed_args["prescribed_flow"]
    smagorinsky_lilly = parsed_args["smagorinsky_lilly"]
    config = parsed_args["config"]

    if get(parsed_args, "sgs_variance_fidelity_model", "equilibrium") == "updraft" &&
       !(turbconv == "prognostic_edmfx" && microphysics in ("1M", "2M"))
        @warn "sgs_variance_fidelity_model: updraft acts only with \
               turbconv: prognostic_edmfx and non-equilibrium (1M or 2M) \
               microphysics; it is ignored here."
    end

    # Geometry consistency (always checked, independent of the case-specific
    # checks below)
    valid_configs = ("sphere", "column", "box", "plane")
    @assert(
        config in valid_configs,
        "Unknown `config = $(repr(config))`. Valid options are: $(join(valid_configs, ", "))."
    )

    if parsed_args["edmfx_sgs_horizontal_diffusive_flux"] && (
        !isnothing(parsed_args["smagorinsky_lilly"]) || parsed_args["amd_les"]
    )
        error(
            "`edmfx_sgs_horizontal_diffusive_flux` cannot be combined with \
             `smagorinsky_lilly` or `amd_les`, which already apply horizontal \
             SGS diffusion to the same fields",
        )
    end

    if parsed_args["edmfx_horizontal_diffusion"] &&
       !parsed_args["edmfx_sgs_horizontal_diffusive_flux"]
        error(
            "`edmfx_horizontal_diffusion` requires \
             `edmfx_sgs_horizontal_diffusive_flux`: updraft horizontal \
             diffusion uses the horizontal eddy diffusivity and feeds into \
             the grid-mean horizontal diffusive flux",
        )
    end

    # The prescribed vertical diffusion, PROPHET, a vertically acting
    # Smagorinsky-Lilly closure, and AMD diffuse the same grid-mean fields in
    # the vertical, so at most one of them may be active. AMD always acts on
    # both axes, so `amd_les` conflicts whatever its configuration.
    smagorinsky_vertical = is_smagorinsky_vertical(
        isnothing(smagorinsky_lilly) ? nothing :
        SmagorinskyLilly(; axes = Symbol(smagorinsky_lilly)),
    )
    if !isnothing(vert_diff) && (
        !isnothing(turbconv) || smagorinsky_vertical || parsed_args["amd_les"]
    )
        error(
            "`vert_diff` cannot be combined with `turbconv`, `amd_les`, or a \
             vertically acting `smagorinsky_lilly`, which already apply \
             vertical diffusion to the same fields",
        )
    end
    if turbconv == "prognostic_edmfx" && smagorinsky_vertical
        error(
            "`turbconv = \"prognostic_edmfx\"` cannot be combined with a \
             vertically acting `smagorinsky_lilly` (`\"W\"`, `\"UV_W\"`, or \
             `\"UVW\"`); use `smagorinsky_lilly = \"UV\"` for horizontal \
             Smagorinsky-Lilly alongside PROPHET",
        )
    end
    has_prescribed_flow = !isnothing(prescribed_flow) || ic == "ShipwayHill2012"
    ode_sym = Symbol(parsed_args["ode_algo"])
    if !has_prescribed_flow &&
       isdefined(CTS, ode_sym) &&
       getproperty(CTS, ode_sym) isa Type &&
       getproperty(CTS, ode_sym) <: CTS.ERKAlgorithmName
        error(
            "`ode_algo = $(repr(parsed_args["ode_algo"]))` is an explicit " *
            "Runge-Kutta algorithm, which is only supported with " *
            "`prescribed_flow` (post-ARK vertical scalar transport requires " *
            "an IMEX-ARK or Rosenbrock integrator).",
        )
    end
    if !has_prescribed_flow && parsed_args["update_constrain_state_every"] != "step"
        tnm = parsed_args["tracer_nonnegativity_method"]
        has_constrain_tracer = tnm in (
            "elementwise_constraint",
            "elementwise_constraint_qtot",
            "vapor_constraint",
            "vapor_constraint_qtot",
        )
        has_stage_water_clip =
            tnm == "elementwise_constraint_qtot" || (
                parsed_args["grid_mean_upwinding"] != "none" &&
                (microphysics in ("1M", "2M") || has_constrain_tracer)
            )
        has_stage_edmf_filter =
            turbconv == "prognostic_edmfx" && parsed_args["edmfx_filter"]
        if has_stage_water_clip || has_stage_edmf_filter
            error(
                "`update_constrain_state_every = " *
                "$(repr(parsed_args["update_constrain_state_every"]))` is " *
                "incompatible with post-ARK non-equilibrium/constrained water " *
                "transport or `edmfx_filter`: stage-cadence `constrain_state!` " *
                "clips un-rewound central-advection water overshoots before " *
                "`T_imp` is finalized and clamps updrafts against stale cache " *
                "quantities. Use `update_constrain_state_every = \"step\"`.",
            )
        end
    end

    # ISDAC consistency: the case is selected by `initial_condition: ISDAC`
    # alone; the setup owns the surface, radiation, forcing, subsidence,
    # scm_coriolis, and ls_adv. It only requires a moist microphysics model.
    if ic == "ISDAC"
        @assert(
            microphysics != "dry",
            "ISDAC requires a moist microphysics model (got `microphysics_model = \"dry\"`)",
        )
    end

    # Snow-in-radiation (radiation_include_snow) reuses the ice optics as a placeholder.
    # It needs a microphysics scheme that carries prognostic snow (q_sno) and the all-sky
    # radiation that computes cloud optics, and cannot draw snow from ERA5-prescribed
    # clouds (which carry none).
    if parsed_args["radiation_include_snow"]
        @assert(
            parsed_args["rad"] in ("allsky", "allskywithclear"),
            "radiation_include_snow requires rad = \"allsky\" or \"allskywithclear\" \
            (got $(repr(parsed_args["rad"])))"
        )
        @assert(
            microphysics == "1M",
            "radiation_include_snow needs a microphysics_model with prognostic snow; \
            must be \"1M\""
        )
        @assert(
            parsed_args["prescribe_clouds_in_radiation"] != true,
            "radiation_include_snow is not supported with prescribe_clouds_in_radiation \
            (ERA5-prescribed clouds carry no snow)"
        )
        @assert(
            !parsed_args["idealized_clouds"],
            "radiation_include_snow is not supported with idealized_clouds",
        )
    end

    if !isnothing(prescribed_flow)
        @assert(topography == "NoWarp",
            "Prescribed flow elides the impenetrability filter of \
             `set_implicit_precomputed_quantities_core!`, which is needed for topography. Thus, prescribed flow must have flat surface."
        )
    end
end
# AtmosConfig-aware constructors for the AtmosModel group structs.
# Each consolidates the YAML→typed-object translation for one group.

"""
    get_tq_correlation_model(parsed_args)

Return the `AbstractTqCorrelationModel` selected by the `tq_correlation_model` config
key: `"diagnosed"` → `DiagnosedTqCorrelation()` (default), `"constant"` →
`ConstantTqCorrelation()`.
"""
function get_tq_correlation_model(parsed_args)
    return parse_option(
        get(parsed_args, "tq_correlation_model", "diagnosed"),
        Dict(
            "constant" => ConstantTqCorrelation(),
            "diagnosed" => DiagnosedTqCorrelation(),
        ),
        "tq_correlation_model",
    )
end

"""
    get_sgs_variance_fidelity_model(parsed_args)

Return the `AbstractVarianceFidelityModel` selected by the
`sgs_variance_fidelity_model` config key: `"equilibrium"` →
`EquilibriumVarianceFidelity()` (default), `"updraft"` →
`UpdraftVarianceFidelity()`.
"""
function get_sgs_variance_fidelity_model(parsed_args)
    return parse_option(
        get(parsed_args, "sgs_variance_fidelity_model", "equilibrium"),
        Dict(
            "equilibrium" => EquilibriumVarianceFidelity(),
            "updraft" => UpdraftVarianceFidelity(),
        ),
        "sgs_variance_fidelity_model",
    )
end

"""
    AtmosWater(config::AtmosConfig, params, ::Type{FT}) where {FT}

Assemble the `AtmosWater` group from a configuration.

Combines `get_microphysics_model`, `get_cloud_model`, `get_sgs_quadrature`,
`get_tracer_nonnegativity_method` and `get_sgs_variance_fidelity_model`, and reads
`sgs_variance_curvature` (the curvature-aware equilibrium condensate) and the four
terminal velocity keys, each mapped to its `AbstractTerminalVelocityMode` with
`parse_option`: `cloud_liquid_terminal_velocity` (`Fixed`, `Stokes`),
`cloud_ice_terminal_velocity` (`Fixed`, `Chen2022`), `rain_terminal_velocity` and
`snow_terminal_velocity` (`Fixed`, `Blk1M`, `Chen2022`); `Fixed` uses the fixed fall
speed of the species from `params`.
Errors when 0-moment microphysics is requested without `use_sgs_quadrature`, and
warns when the run is dry.
"""
function AtmosWater(config::AtmosConfig, params, ::Type{FT}) where {FT}
    pa = config.parsed_args
    microphysics_model = get_microphysics_model(pa)
    sgs_quadrature = get_sgs_quadrature(pa, params)
    tq_correlation_model = get_tq_correlation_model(pa)
    sgs_variance_curvature = pa["sgs_variance_curvature"]
    sgs_variance_fidelity_model = get_sgs_variance_fidelity_model(pa)

    if microphysics_model isa DryModel
        @warn "Running simulations without any moisture present."
    end
    if microphysics_model isa EquilibriumMicrophysics0M && isnothing(sgs_quadrature)
        error(
            "EquilibriumMicrophysics0M requires use_sgs_quadrature: true. " *
            "GridMeanSGS fallback is not supported for 0-moment microphysics.",
        )
    end
    if microphysics_model isa NonEquilibriumMicrophysics2M && !isnothing(sgs_quadrature)
        throw(
            ArgumentError(
                "SGS quadrature (`use_sgs_quadrature: true`) is not supported " *
                "with 2-moment microphysics (`microphysics_model: \"2M\"`).",
            ),
        )
    end

    cloud_model = get_cloud_model(pa, params)

    terminal_velocity_liquid = parse_option(
        pa["cloud_liquid_terminal_velocity"],
        Dict("Fixed" => FixedTerminalVelocity(), "Stokes" => StokesTerminalVelocity()),
        "cloud_liquid_terminal_velocity",
    )
    terminal_velocity_ice = parse_option(
        pa["cloud_ice_terminal_velocity"],
        Dict("Fixed" => FixedTerminalVelocity(), "Chen2022" => Chen2022TerminalVelocity()),
        "cloud_ice_terminal_velocity",
    )
    precip_modes = Dict(
        "Fixed" => FixedTerminalVelocity(),
        "Blk1M" => Blk1MTerminalVelocity(),
        "Chen2022" => Chen2022TerminalVelocity(),
    )
    terminal_velocity_rain =
        parse_option(pa["rain_terminal_velocity"], precip_modes, "rain_terminal_velocity")
    terminal_velocity_snow =
        parse_option(pa["snow_terminal_velocity"], precip_modes, "snow_terminal_velocity")

    return AtmosWater(;
        microphysics_model,
        cloud_model,
        tracer_nonnegativity_method = get_tracer_nonnegativity_method(pa),
        sgs_quadrature,
        tq_correlation_model,
        sgs_variance_curvature,
        sgs_variance_fidelity_model,
        terminal_velocity_liquid,
        terminal_velocity_ice,
        terminal_velocity_rain,
        terminal_velocity_snow,
    )
end

"""
    AtmosRadiation(config::AtmosConfig, ::Type{FT}; setup_components) where {FT}

Assemble the `AtmosRadiation` group from a configuration, combining
`get_radiation_mode` and `get_insolation_form`.
"""
function AtmosRadiation(config::AtmosConfig, ::Type{FT}; setup_components) where {FT}
    pa = config.parsed_args
    return AtmosRadiation(;
        radiation_mode = get_radiation_mode(pa, FT; setup_components),
        insolation = get_insolation_form(pa; setup_components),
        aerosol_names = Tuple(pa["prescribed_aerosols"]),
        time_varying_trace_gases = Tuple(pa["time_varying_trace_gases"]),
    )
end

"""
    AtmosGravityWave(config::AtmosConfig, params, ::Type{FT}) where {FT}

Assemble the `AtmosGravityWave` group from a configuration, combining
`get_non_orographic_gravity_wave_model` and `get_orographic_gravity_wave_model`.
"""
function AtmosGravityWave(config::AtmosConfig, params, ::Type{FT}) where {FT}
    pa = config.parsed_args
    return AtmosGravityWave(;
        non_orographic_gravity_wave = get_non_orographic_gravity_wave_model(pa, params, FT),
        orographic_gravity_wave = get_orographic_gravity_wave_model(pa, params, FT),
    )
end

"""
    AtmosTurbconv(config::AtmosConfig, params, ::Type{FT}) where {FT}

Assemble the `AtmosTurbconv` group from a configuration.

Builds the `EDMFXModel` from the `edmfx_*` config keys (entrainment and detrainment
closures, mass-flux, diffusive-flux, non-hydrostatic pressure, vertical diffusion, and
filter switches, plus `edmfx_scale_blending`, which accepts `"SmoothMinimum"` or
`"HardMinimum"`), the turbulence-convection model from `get_turbconv_model`, and the
LES closures: `smagorinsky_lilly` (a `SmagorinskyLilly` with the given axes symbol, or
`nothing`), `amd_les` (an `AnisotropicMinimumDissipation` with coefficient `c_amd`), and
`constant_horizontal_diffusion` (a `ConstantHorizontalDiffusion` with diffusivity from
`params`).
"""
function AtmosTurbconv(config::AtmosConfig, params, ::Type{FT}) where {FT}
    pa = config.parsed_args
    turbconv_params = CAP.turbconv_params(params)

    scale_blending_method =
        if pa["edmfx_scale_blending"] == "SmoothMinimum"
            SmoothMinimumBlending()
        elseif pa["edmfx_scale_blending"] == "HardMinimum"
            HardMinimumBlending()
        else
            error("Unknown edmfx_scale_blending method: $(pa["edmfx_scale_blending"])")
        end

    edmfx_model = EDMFXModel(;
        entr_model = get_entrainment_model(pa),
        detr_model = get_detrainment_model(pa),
        sgs_mass_flux = pa["edmfx_sgs_mass_flux"],
        sgs_diffusive_flux = pa["edmfx_sgs_diffusive_flux"],
        sgs_diffusive_flux_horizontal = pa["edmfx_sgs_horizontal_diffusive_flux"],
        nh_pressure = pa["edmfx_nh_pressure"],
        vertical_diffusion = pa["edmfx_vertical_diffusion"],
        horizontal_diffusion = pa["edmfx_horizontal_diffusion"],
        filter = pa["edmfx_filter"],
        scale_blending_method,
        updraft_picard_rounds = pa["edmfx_updraft_picard_rounds"],
    )

    n = pa["smagorinsky_lilly"]
    smagorinsky_lilly =
        isnothing(n) ? nothing : SmagorinskyLilly(; axes = Symbol(n))

    amd_les_active = pa["amd_les"]
    amd_les = amd_les_active ? AnisotropicMinimumDissipation{FT}(pa["c_amd"]) : nothing

    chd_active = pa["constant_horizontal_diffusion"]
    constant_horizontal_diffusion =
        chd_active ?
        ConstantHorizontalDiffusion{FT}(CAP.constant_horizontal_diffusion_D(params)) :
        nothing

    return AtmosTurbconv(;
        edmfx_model,
        turbconv_model = get_turbconv_model(FT, pa, turbconv_params),
        smagorinsky_lilly,
        amd_les,
        constant_horizontal_diffusion,
    )
end

"""
    AtmosNumerics(config::AtmosConfig, ::Type{FT}) where {FT}

Assemble the `AtmosNumerics` group from a configuration; see `get_numerics`. The
vertical water borrowing species are parsed by
`vertical_water_borrowing_species_from_config`.
"""
AtmosNumerics(config::AtmosConfig, ::Type{FT}) where {FT} = get_numerics(
    config.parsed_args,
    FT;
    vertical_water_borrowing_species = vertical_water_borrowing_species_from_config(
        config,
    ),
)

"""
    SCMSetup(config::AtmosConfig, ::Type{FT}; setup_components) where {FT}

Assemble the single-column forcing group `SCMSetup` from a configuration, combining
`get_subsidence_model`, `get_external_forcing_model`, `get_large_scale_advection_model`,
the setup's `scm_coriolis`, and the `advection_test` config key. Most of these are
supplied by `setup_components` rather than by config keys.
"""
function SCMSetup(config::AtmosConfig, ::Type{FT}; setup_components) where {FT}
    return SCMSetup(;
        subsidence = get_subsidence_model(setup_components),
        external_forcing = get_external_forcing_model(
            config.parsed_args, FT; setup_components,
        ),
        ls_adv = get_large_scale_advection_model(setup_components),
        advection_test = config.parsed_args["advection_test"],
        scm_coriolis = setup_components.scm_coriolis,
    )
end

"""
    AtmosSponge(config::AtmosConfig, params)

Assemble the `AtmosSponge` group from a configuration. The `viscous_sponge` and
`rayleigh_sponge` config keys are `Bool`s; when `true`, the corresponding sponge is
built from `params`, otherwise it is `nothing`.
"""
function AtmosSponge(config::AtmosConfig, params)
    pa = config.parsed_args

    viscous_sponge = pa["viscous_sponge"] ? ViscousSponge(params) : nothing
    rayleigh_sponge = pa["rayleigh_sponge"] ? RayleighSponge(params) : nothing

    return AtmosSponge(; viscous_sponge, rayleigh_sponge)
end

"""
    AtmosSurface(config::AtmosConfig, params, ::Type{FT}; setup_components) where {FT}

Assemble the `AtmosSurface` group from a configuration.

Surface pieces supplied by `setup_components` (flux scheme, temperature, boundary overrides)
take precedence over the config keys. Otherwise:

  - `prognostic_surface`: `"PrescribedSST"` uses the setup's temperature model,
    `"SlabOceanSST"` gives `SurfaceConditions.SlabOceanTemperature`; anything else errors.
  - `surface_setup`: `"PrescribedSurface"` leaves the flux scheme `nothing`; any other
    value names a type in `SurfaceConditions` that is constructed and then called with
    `params` to produce the flux scheme.
  - `albedo_model`: `"ConstantAlbedo"`, `"RegressionFunctionAlbedo"` (requires `rad` to be
    set), or `"CouplerAlbedo"`; anything else errors.
"""
function AtmosSurface(
    config::AtmosConfig, params, ::Type{FT}; setup_components,
) where {FT}
    pa = config.parsed_args

    # Setup-provided surface pieces (flux_scheme, temperature, overrides)
    setup_pieces = setup_components.surface

    temperature = if pa["prognostic_surface"] == "SlabOceanSST"
        # `surface_temperature_model` falls back to a generic profile for every
        # setup, so only a value that differs from it counts as setup-provided.
        generic_temperature = Setups.surface_temperature_model(nothing)
        if !isnothing(setup_pieces.temperature) ||
           setup_components.surface_temperature != generic_temperature
            @warn "`SlabOceanSST` is active; the surface temperature specified via `surface_condition` in the case setup will be overwritten by the slab ocean's prognostic initialization (see `prognostic_variables.jl`)."
        end
        SurfaceConditions.SlabOceanTemperature{FT}()
    elseif pa["prognostic_surface"] == "PrescribedSST"
        @something(setup_pieces.temperature, setup_components.surface_temperature)
    else
        error(
            """Uncaught prognostic_surface `$(pa["prognostic_surface"])`. Expected: "PrescribedSST" | "SlabOceanSST".""",
        )
    end

    flux_scheme = if !isnothing(setup_pieces.flux_scheme)
        setup_pieces.flux_scheme
    elseif pa["surface_setup"] == "PrescribedSurface"
        nothing
    else
        getproperty(SurfaceConditions, Symbol(pa["surface_setup"]))()(params)
    end

    boundary_overrides = @something(
        setup_pieces.overrides, SurfaceConditions.SurfaceBoundaryOverrides()
    )

    surface_albedo =
        if pa["albedo_model"] == "ConstantAlbedo"
            ConstantAlbedo{FT}(; α = params.idealized_ocean_albedo)
        elseif pa["albedo_model"] == "RegressionFunctionAlbedo"
            isnothing(pa["rad"]) && error(
                "Radiation model not specified, so cannot use RegressionFunctionAlbedo",
            )
            RegressionFunctionAlbedo{FT}(;
                n = params.water_refractive_index,
                R_sub = params.ocean_subsurface_reflectance,
            )
        elseif pa["albedo_model"] == "CouplerAlbedo"
            CouplerAlbedo()
        else
            error("Uncaught surface albedo model `$(pa["albedo_model"])`.")
        end

    return AtmosSurface(;
        flux_scheme, temperature, boundary_overrides, surface_albedo,
    )
end

"""
    AtmosChem(config::AtmosConfig)

Assemble the `AtmosChem` group from a configuration. The `chemistry_model` config key
accepts `~` (null) for no chemistry or `"passive"` for `GasPhaseChem`; anything else
errors.
"""
function AtmosChem(config::AtmosConfig)
    chem = config.parsed_args["chemistry_model"]
    chemistry_model = if isnothing(chem)
        nothing
    elseif chem == "passive"
        GasPhaseChem()
    else
        error(
            """Unknown chemistry_model `$chem`. Expected: ~ | "passive".""",
        )
    end
    return AtmosChem(; chemistry_model)
end

"""
    COSPModel(config::AtmosConfig)

Build the COSP satellite simulator configuration, or `nothing` when `dt_subcol` is
infinite (the default, which disables COSP).

`cosp_n_subcolumns` must be a positive integer and is passed as a `Val`, and
`cosp_overlap` must be one of `"maximum"`, `"random"`, or `"maximum_random"`.
"""
function COSPModel(config::AtmosConfig)
    time_to_seconds(config.parsed_args["dt_subcol"]) == Inf && return nothing
    n_subcolumns = config.parsed_args["cosp_n_subcolumns"]
    n_subcolumns isa Integer || error("cosp_n_subcolumns must be an integer")
    n_subcolumns > 0 || error("cosp_n_subcolumns must be positive")

    overlap = Symbol(config.parsed_args["cosp_overlap"])
    overlap in (:maximum, :random, :maximum_random) || error(
        "Unknown cosp_overlap `$(config.parsed_args["cosp_overlap"])`. " *
        "Expected: maximum, random, or maximum_random.",
    )

    return COSPModel(;
        n_subcolumns = Val(n_subcolumns),
        overlap = Val(overlap),
    )
end

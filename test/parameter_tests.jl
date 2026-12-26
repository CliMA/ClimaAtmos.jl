using Test
import ClimaAtmos as CA
import ClimaParams as CP
import ClimaAtmos.Parameters as CAP
import Thermodynamics as TD

@testset "ClimaAtmosParameters Construction" begin
    for FT in (Float32, Float64)
        params = CA.ClimaAtmosParameters(FT)
        @test params isa CAP.ClimaAtmosParameters
        @test CAP.eltype(params) == FT

        # Verify sub-components types
        @test params.thermodynamics_params isa CAP.TD.Parameters.ThermodynamicsParameters
        @test params.turbconv_params isa CAP.TurbulenceConvectionParameters
        @test params.sgs_quadrature_params isa CAP.SGSQuadratureParameters
        @test params.microphysics_cloud_params isa CAP.CloudParameters
        @test params.microphysics_cloud_params.liquid isa CAP.CM.Parameters.CloudLiquid

        # Verify physical constants (sanity check for Earth, would need to be changed for other planets)
        # R_d for dry air ~ 287 J/kg/K
        @test CAP.R_d(params) ≈ FT(287.0) rtol = 0.01
        # Planet radius ~ 6371 km
        @test CAP.planet_radius(params) ≈ FT(6.371e6) rtol = 0.01
        # Gravity ~ 9.81 m/s^2
        @test CAP.grav(params) ≈ FT(9.81) rtol = 0.01
    end
end

@testset "Parameter structs defined with ClimaParams.@params" begin
    # The printed form of a struct, evaluated where ClimaAtmos is loaded
    reconstructed(x) = Base.eval(
        Module(),
        Expr(:toplevel, :(import ClimaAtmos), Meta.parse(sprint(CA.show_value, x))),
    )
    for FT in (Float32, Float64)
        params = CA.ClimaAtmosParameters(FT)
        turbconv_model = CA.PrognosticEDMFX{1, false}(FT(1e-5))
        vertical_diffusion = CA.DecayWithHeightDiffusion{FT}(;
            disable_momentum_vertical_diffusion = false,
            H = FT(8000),
            D₀ = FT(5),
        )
        structs = (
            params,
            CAP.microphysics_cloud_params(params),
            CA.sgs_microphysics_options(params),
            CA.cloud_fraction_floor(params),
            turbconv_model,
            vertical_diffusion,
        )
        @test all(x -> Base.issingletontype(typeof(x)), structs) ==
              (CP.CLIMA_PARAMS_MODE == "type")
        @test turbconv_model.a_half == FT(1e-5)
        @test reconstructed(turbconv_model) == turbconv_model
        @test reconstructed(vertical_diffusion) == vertical_diffusion
    end
end

@testset "1-moment microphysics process options" begin
    CMP = CAP.CM.Parameters

    # Defaults come from CloudMicrophysics, except where `default_config.yml`
    # picks another variant
    defaults = CA.NonEquilibriumMicrophysics1M()
    @test defaults.processes.rain_autoconversion isa CMP.Kessler1M
    @test defaults.processes.cloud_ice_formation isa
          CMP.TemperatureDependentIceNumber
    @test defaults.processes.snow_deposition_sublimation isa
          CMP.DepositionAndSublimation
    # Unknown process names are rejected where they are written
    @test_throws Exception CA.NonEquilibriumMicrophysics1M(; not_a_process = 1)

    # Building the model directly and from an unmodified config agree
    default_config = CA.AtmosConfig(
        Dict("microphysics_model" => "1M"),
        job_id = "parameter_test_1m_defaults",
    )
    @test CA.get_microphysics_model(default_config.parsed_args) == defaults

    # Options set on the model select the parameters loaded for it
    model = CA.NonEquilibriumMicrophysics1M(;
        rain_autoconversion = CMP.PrescribedNd(),
        cloud_ice_formation = CMP.TemperatureDependent(),
        rain_snow_accretion = nothing,
    )
    params = CA.ClimaAtmosParameters(Float64; microphysics_model = model)
    processes = params.microphysics_1m_params.processes
    @test processes.rain_autoconversion isa CMP.PrescribedNd
    @test processes.cloud_ice_formation isa CMP.TemperatureDependent
    @test isnothing(processes.rain_snow_accretion)
    @test isnothing(
        params.microphysics_1m_params.process_params.rain_snow_accretion,
    )

    # DepositionWithLiquidAttenuation canonicalizes to DepositionAndSublimation
    # when α_sup == 0 (the ClimaParams default) and loads SnowDepositionAttenuation
    # when α_sup > 0, while DepositionAndSublimation leaves
    # process_params.snow_deposition_sublimation === nothing
    @test isnothing(
        params.microphysics_1m_params.process_params.snow_deposition_sublimation,
    )
    cfg_att = CA.AtmosConfig(
        Dict(
            "microphysics_model" => "1M",
            "snow_deposition_sublimation" => "DepositionWithLiquidAttenuation",
        ),
        job_id = "parameter_test_1m_dep_liq_att",
    )
    model_att = CA.get_microphysics_model(cfg_att.parsed_args)
    @test model_att.processes.snow_deposition_sublimation isa
          CMP.DepositionWithLiquidAttenuation
    params_att = CA.ClimaAtmosParameters(Float64; microphysics_model = model_att)
    @test params_att.microphysics_1m_params.processes.snow_deposition_sublimation isa
          CMP.DepositionAndSublimation
    @test isnothing(
        params_att.microphysics_1m_params.process_params.snow_deposition_sublimation,
    )

    mktemp() do path, io
        write(
            io,
            """
            [snow_deposition_liquid_attenuation_strength]
            value = 0.5
            type = "float"
            """,
        )
        flush(io)
        cfg_att_active = CA.AtmosConfig(
            Dict(
                "microphysics_model" => "1M",
                "snow_deposition_sublimation" => "DepositionWithLiquidAttenuation",
                "toml" => [path],
            ),
            job_id = "parameter_test_1m_dep_liq_att_active",
        )
        params_att_active = CA.ClimaAtmosParameters(cfg_att_active)
        @test params_att_active.microphysics_1m_params.processes.snow_deposition_sublimation isa
              CMP.DepositionWithLiquidAttenuation
        att_p =
            params_att_active.microphysics_1m_params.process_params.snow_deposition_sublimation
        @test att_p isa CMP.SnowDepositionAttenuation
        FT_att = typeof(att_p.α_sup)
        @test att_p.α_sup == FT_att(0.5)
        @test att_p.T_cut == FT_att(260.0)
        @test att_p.ΔT == FT_att(2.0)
        @test att_p.q_ref == FT_att(1e-6)
    end

    # The YAML keys reach the same place
    config = CA.AtmosConfig(
        Dict(
            "microphysics_model" => "1M",
            "rain_autoconversion" => "PrescribedNd",
            "rain_snow_accretion" => nothing,
        ),
        job_id = "parameter_test_1m_options",
    )
    yaml_processes =
        CA.ClimaAtmosParameters(config).microphysics_1m_params.processes
    @test yaml_processes.rain_autoconversion isa CMP.PrescribedNd

    # Khairoutdinov and Kogan (2000) warm-rain options
    kk_config = CA.AtmosConfig(
        Dict(
            "microphysics_model" => "1M",
            "rain_autoconversion" => "KK2000",
            "cloud_liquid_rain_accretion" => "KK2000",
        );
        job_id = "kk2000_options",
    )
    kk_processes = CA.get_microphysics_model(kk_config.parsed_args).processes
    @test kk_processes.rain_autoconversion isa CMP.KK2000Autoconversion
    @test kk_processes.cloud_liquid_rain_accretion isa CMP.KK2000Accretion
    kk_mp = CA.Parameters.microphysics_1m_params(CA.ClimaAtmosParameters(kk_config))
    # the prescribed droplet number is the one the radiation effective radius uses
    @test kk_mp.process_params.rain_autoconversion.Nc ==
          CA.Parameters.microphysics_cloud_params(
        CA.ClimaAtmosParameters(kk_config),
    ).N_cloud_liquid_droplets
    @test isnothing(yaml_processes.rain_snow_accretion)
end

@testset "TKE dissipation coefficient derived from Ri_crit" begin
    for FT in (Float32, Float64)
        params = CA.ClimaAtmosParameters(FT)
        tc = params.turbconv_params
        # ClimaParams default: Ri_c = 0.25 (mixing_length_Ri_crit)
        @test CAP.Ri_crit(tc) == FT(0.25)
        # c_d is derived, not independent: c_d = c_m c_b / Ri_c
        @test CA.tke_dissipation_coefficient(tc) ==
              CAP.tke_ed_coeff(tc) * CAP.static_stab_coeff(tc) /
              CAP.Ri_crit(tc)
    end

    # A TOML override of mixing_length_Ri_crit propagates into the derived c_d
    mktemp() do path, io
        write(
            io,
            """
  [mixing_length_Ri_crit]
  value = 0.5
  type = "float"
  """,
        )
        flush(io)
        config_dict = Dict("toml" => [path])
        config = CA.AtmosConfig(config_dict, job_id = "parameter_test_ri_crit")
        params = CA.ClimaAtmosParameters(config)
        tc = params.turbconv_params
        @test CAP.Ri_crit(tc) == 0.5
        @test CA.tke_dissipation_coefficient(tc) ==
              CAP.tke_ed_coeff(tc) * CAP.static_stab_coeff(tc) / 0.5
    end
end

@testset "Geometric SGS variance parameters" begin
    # Defaults from ClimaParams (name_map) or the provisional block of
    # `SGSQuadratureParameters`.
    for FT in (Float32, Float64)
        sq = CA.SGSQuadratureParameters(CP.create_toml_dict(FT))
        @test CAP.sgs_variance_horizontal_scale_factor(sq) == FT(1.24)
        @test CAP.sgs_variance_geometric_coeff(sq) == FT(1 // 12)
        @test CAP.sgs_variance_max_rel_std(sq) == FT(0.5)
        @test CAP.sgs_variance_vertical_velocity_floor(sq) == FT(1.08)
        @test CAP.sgs_variance_floor_reference_resolution(sq) == FT(1.2e5)
        @test CAP.sgs_variance_floor_resolution_exponent(sq) == FT(2 // 3)
        @test CAP.sgs_variance_floor_time_scale(sq) == FT(300)
        @test CAP.sgs_variance_theta_horizontal_scale_ratio(sq) == FT(0.88)
        @test CAP.sgs_variance_theta_vertical_scale_ratio(sq) == FT(0.38)
        @test CAP.sgs_variance_horizontal_cross_correlation(sq) == FT(0.74)
        @test CAP.sgs_liquid_uniform_fraction(sq) == FT(1)
        @test CAP.sgs_ice_uniform_fraction(sq) == FT(1)
        @test CAP.sgs_precip_incloud_fraction(sq) == FT(0.55)
        @test CAP.sgs_precip_overlap_decay(sq) == FT(0.9)
        @test CAP.sgs_precip_fraction_floor(sq) == FT(0.21)
        @test CAP.sgs_cloud_sedimentation_cf_floor(sq) == FT(1)
        @test CAP.sgs_displacement_truncation(sq) == FT(3)
        @test CAP.cloud_fraction_eps_rel(sq) == FT(0.05)
        @test CAP.sgs_env_autoconversion_updraft_velocity_weight(sq) == FT(0)
        @test CAP.sgs_env_autoconversion_detrained_velocity(sq) == FT(0)
        @test CAP.cloud_liquid_relative_variance_floor(sq) == FT(0.20)
        @test CAP.cloud_ice_relative_variance_floor(sq) == FT(0.54)
    end
    @test_throws ArgumentError CA.SGSQuadratureParameters(
        Float64,
        (; sgs_displacement_truncation = 0.5),
    )
    @test_throws ArgumentError CA.SGSQuadratureParameters(
        Float64,
        (; cloud_fraction_eps_rel = -0.05),
    )
    @test_throws ArgumentError CA.SGSQuadratureParameters(
        Float64,
        (; sgs_env_autoconversion_updraft_velocity_weight = -0.5),
    )
    @test_throws ArgumentError CA.SGSQuadratureParameters(
        Float64,
        (; sgs_env_autoconversion_detrained_velocity = -1.0),
    )
    @test_throws ArgumentError CA.SGSQuadratureParameters(
        Float64,
        (; cloud_liquid_relative_variance_floor = -0.1),
    )
    @test_throws ArgumentError CA.SGSQuadratureParameters(
        Float64,
        (; cloud_ice_relative_variance_floor = -0.1),
    )
    @test CAP.edmf_tail_entr_fraction(CA.TurbulenceConvectionParameters(Float64)) ==
          0.5
    for f in (0.0, -0.1, 1.5)
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            Float64,
            (; edmf_tail_entr_fraction = f),
        )
    end
    @test CAP.edmf_buoyancy_clear_env_weight(
        CA.TurbulenceConvectionParameters(CP.create_toml_dict(Float64)),
    ) == 1
    for f_ev in (-0.1, 1.1)
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            Float64,
            (; edmf_buoyancy_clear_env_weight = f_ev),
        )
    end
    # A run toml overrides the defaults.
    mktemp() do path, io
        write(
            io,
            """
  [sgs_variance_horizontal_scale_factor]
  value = 2.0
  type = "float"
  [sgs_ice_uniform_fraction]
  value = 0.5
  type = "float"
  [cloud_fraction_eps_rel]
  value = 0.25
  type = "float"
  """,
        )
        flush(io)
        config = CA.AtmosConfig(
            Dict("toml" => [path]),
            job_id = "parameter_test_sgs_variance_scale_factor",
        )
        sq = CA.ClimaAtmosParameters(config).sgs_quadrature_params
        @test CAP.sgs_variance_horizontal_scale_factor(sq) == 2.0
        @test CAP.sgs_ice_uniform_fraction(sq) == 0.5
        @test CAP.cloud_fraction_eps_rel(sq) == 0.25
        @test CAP.sgs_liquid_uniform_fraction(sq) ==
              CAP.sgs_liquid_uniform_fraction(CA.SGSQuadratureParameters(Float32))
    end
    # The parameter log leaves out the superseded ClimaParams value of `c_Δx`,
    # so a rerun from the log keeps the code default, while an override equal
    # to the ClimaParams value still wins.
    c_Δx(toml_dict) = CAP.sgs_variance_horizontal_scale_factor(
        CA.SGSQuadratureParameters(toml_dict),
    )
    toml_dict = CP.create_toml_dict(Float64)
    @test c_Δx(toml_dict) == 1.24
    log_file = tempname() * ".toml"
    CP.log_parameter_information(toml_dict, log_file)
    @test c_Δx(CP.create_toml_dict(Float64; override_file = log_file)) == 1.24
    climaparams_c_Δx =
        toml_dict.data["sgs_variance_horizontal_scale_factor"]["value"]
    override = Dict(
        "sgs_variance_horizontal_scale_factor" =>
            Dict("value" => climaparams_c_Δx, "type" => "float"),
    )
    @test c_Δx(CP.create_toml_dict(Float64; override_file = override)) ==
          climaparams_c_Δx
end

@testset "0M updraft precipitation parameters" begin
    m0 = CA.EquilibriumMicrophysics0M()
    for FT in (Float32, Float64)
        # The ClimaParams defaults give the updrafts the grid-mean parameters.
        params = CA.ClimaAtmosParameters(
            CP.create_toml_dict(FT);
            microphysics_model = m0,
        )
        (; precip, precip_updraft) = CAP.microphysics_0m_params(params)
        @test precip_updraft == precip
        @test precip_updraft.τ_precip isa FT

        # The updraft timescale is the ratio times the grid-mean timescale;
        # the thresholds are shared.
        toml_dict = CP.create_toml_dict(
            FT;
            override_file = Dict(
                "precipitation_timescale_updraft_ratio" =>
                    Dict("value" => 0.25, "type" => "float"),
            ),
        )
        params = CA.ClimaAtmosParameters(toml_dict; microphysics_model = m0)
        mp0 = CAP.microphysics_0m_params(params)
        @test mp0.precip_updraft.τ_precip ≈ FT(0.25) * precip.τ_precip
        @test mp0.precip_updraft.S_0 === mp0.precip.S_0
        @test mp0.precip_updraft.qc_0 === mp0.precip.qc_0
        @test mp0.precip == precip
        @test "CloudMicrophysics" in
              toml_dict.data["precipitation_timescale_updraft_ratio"]["used_in"]
    end

    # The key also reaches the parameters through a run toml.
    mktemp() do path, io
        write(
            io,
            """
  [precipitation_timescale]
  value = 1000.0

  [precipitation_timescale_updraft_ratio]
  value = 0.3
  """,
        )
        flush(io)
        config = CA.AtmosConfig(
            Dict("toml" => [path], "microphysics_model" => "0M"),
            job_id = "parameter_test_0m_updraft",
        )
        mp0 = CAP.microphysics_0m_params(CA.ClimaAtmosParameters(config))
        @test mp0.precip.τ_precip == 1000
        @test mp0.precip_updraft.τ_precip ≈ 300
    end
end

@testset "AtmosConfig Parameter Overrides" begin
    # Test overriding a parameter via configuration logic
    # CA.AtmosConfig merges dicts into the parameters

    # Create a temporary TOML file for overrides
    mktemp() do path, io
        write(
            io,
            """
  [planet_radius]
  value = 1000.0
  type = "float"
  """,
        )
        flush(io)

        # Pass the TOML file to AtmosConfig
        # Note: We need to pass the path as a list in the "toml" key
        config_dict = Dict("toml" => [path])
        config = CA.AtmosConfig(config_dict, job_id = "parameter_test_override")

        params = CA.ClimaAtmosParameters(config)

        # Check if override worked
        @test CAP.planet_radius(params) == 1000.0

        # Check that other parameters remained default-like (sanity check)
        @test CAP.R_d(params) ≈ 287.0 rtol = 0.01
    end
end

@testset "TOML Integration" begin
    # Iterate over all TOML files in the package to ensure they load without error
    # This preserves the original test intent but cleanly
    toml_path = joinpath(pkgdir(CA), "toml")
    for (index, toml_file) in enumerate(readdir(toml_path))
        # Skip if not a .toml file
        endswith(toml_file, ".toml") || continue

        config_dict = Dict("toml" => [joinpath(toml_path, toml_file)])
        config = CA.AtmosConfig(config_dict, job_id = "parameter_test_toml_$(index)")

        @test CA.ClimaAtmosParameters(config) isa CAP.ClimaAtmosParameters
    end
end

@testset "0M precipitation evaporation parameters" begin
    m0 = CA.EquilibriumMicrophysics0M()
    override = Dict(
        "precipitation_evaporation_coefficient" => 2e-4,
        "precipitation_evaporation_rh_crit" => 0.85,
        "precipitation_evaporation_area_fraction" => 0.5,
        "precipitation_evaporation_flux_scale" => 4e-3,
        "precipitation_evaporation_exponent" => 0.6,
    )
    override_toml(FT) = CP.create_toml_dict(
        FT;
        override_file = Dict(
            k => Dict("value" => v, "type" => "float") for (k, v) in override
        ),
    )
    for FT in (Float32, Float64)
        # Option off (the default): no evaporation parameters are built and
        # none is read, even with a positive coefficient in the TOML.
        for toml_dict in (CP.create_toml_dict(FT), override_toml(FT))
            params =
                CA.ClimaAtmosParameters(toml_dict; microphysics_model = m0)
            @test isnothing(CAP.microphysics_0m_params(params).evaporation)
            @test isbits(CAP.microphysics_0m_params(params))
        end

        # Option on: the evaporation parameters come from the TOML.
        toml_dict = override_toml(FT)
        params = CA.ClimaAtmosParameters(
            toml_dict;
            microphysics_model = m0,
            precipitation_evaporation_0m = true,
        )
        evaporation = CAP.microphysics_0m_params(params).evaporation
        @test evaporation isa CAP.CM.Parameters.Evaporation0M{FT}
        @test isbits(CAP.microphysics_0m_params(params))
        @test evaporation.k_E === FT(2e-4)
        @test evaporation.RH_c === FT(0.85)
        @test evaporation.a_p === FT(0.5)
        @test evaporation.α₂ === FT(4e-3)
        @test evaporation.α₃ === FT(0.6)
        for name in keys(override)
            @test "CloudMicrophysics" in toml_dict.data[name]["used_in"]
        end

        # Option on with the ClimaParams defaults: the default coefficient is
        # positive, so no TOML entry is needed.
        params = CA.ClimaAtmosParameters(
            CP.create_toml_dict(FT);
            microphysics_model = m0,
            precipitation_evaporation_0m = true,
        )
        @test CAP.microphysics_0m_params(params).evaporation.k_E === FT(1.36e-4)

        # Option on with a coefficient that is not positive is an error.
        @test_throws ErrorException CA.ClimaAtmosParameters(
            CP.create_toml_dict(
                FT;
                override_file = Dict(
                    "precipitation_evaporation_coefficient" =>
                        Dict("value" => 0.0, "type" => "float"),
                ),
            );
            microphysics_model = m0,
            precipitation_evaporation_0m = true,
        )
        # The option is only valid with 0M microphysics.
        @test_throws ErrorException CA.ClimaAtmosParameters(
            override_toml(FT);
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            precipitation_evaporation_0m = true,
        )
    end

    # The option is read from the YAML config.
    function config_0m(option)
        mktemp() do path, io
            write(
                io,
                """
      [precipitation_evaporation_coefficient]
      value = 2e-4
      """,
            )
            flush(io)
            config = CA.AtmosConfig(
                Dict(
                    "toml" => [path],
                    "microphysics_model" => "0M",
                    "precipitation_evaporation_0m" => option,
                ),
                job_id = "parameter_test_0m_evaporation",
            )
            CAP.microphysics_0m_params(CA.ClimaAtmosParameters(config))
        end
    end
    @test isnothing(config_0m(nothing).evaporation)
    @test config_0m("Kessler").evaporation.k_E === Float32(2e-4)  # default FLOAT_TYPE
    @test_throws ErrorException config_0m("NotAnOption")
end

# Defined at top level: on Julia 1.10, a closure capturing the loop variable
# `FT` infers `FT(x)` as `Any` and fails `@inferred`.
function invz_vel_scale(thp, tc, z, RHʲ, RH⁰ʲ)
    FT = typeof(z)
    return CA.entrainment_velocity_scale(
        thp, tc, z, zero(FT), FT(70000), FT(0.9), FT(0.02), FT(2), RHʲ,
        FT(0.01), zero(FT), RH⁰ʲ, zero(FT), FT(0.5), CA.InvZEntrainment(),
    )
end

@testset "InvZEntrainment subsaturation term" begin
    for FT in (Float32, Float64)
        params = CA.ClimaAtmosParameters(FT)
        thp = CAP.thermodynamics_params(params)
        tc_off = CAP.turbconv_params(params)
        @test CAP.entr_subsat_coeff(tc_off) == zero(FT)
        @test CAP.entr_subsat_power(tc_off) == FT(2)
        tc_on = CA.TurbulenceConvectionParameters(
            FT,
            (; entr_subsat_coeff = FT(5)),
        )

        p, ρ, aʲ = FT(70000), FT(0.9), FT(0.02)
        ref_H = p / (ρ * FT(CAP.grav(params)))

        @test @inferred(invz_vel_scale(thp, tc_on, zero(FT), one(FT), FT(0.35))) ===
              zero(FT)

        # The term vanishes where the draft is no moister than the environment
        # and otherwise grows with the contrast squared.
        z = FT(3000)
        base = invz_vel_scale(thp, tc_off, z, one(FT), FT(0.35))
        @test invz_vel_scale(thp, tc_on, z, FT(0.8), FT(0.8)) == base
        @test invz_vel_scale(thp, tc_on, z, FT(0.6), FT(0.8)) == base
        U_a = CA.upper_area_limiter_factor(aʲ, tc_on)
        @test @inferred(invz_vel_scale(thp, tc_on, z, one(FT), FT(0.35))) ≈
              base + U_a * (FT(5) / ref_H) * FT(0.65)^2
        @test CA.subsaturation_entrainment_inv_length(
            thp, tc_on, p, ρ, one(FT), zero(FT),
        ) ≈ FT(5) / ref_H
        tc_linear = CA.TurbulenceConvectionParameters(
            FT,
            (; entr_subsat_coeff = FT(5), entr_subsat_power = one(FT)),
        )
        @test CA.subsaturation_entrainment_inv_length(
            thp, tc_linear, p, ρ, one(FT), FT(0.35),
        ) ≈ FT(5) / ref_H * FT(0.65)

        # Below freezing, a condensate-free environment is measured against
        # saturation over the updraft condensate phase.
        T, q_tot, q_c = FT(258), FT(1.2e-3), FT(1e-4)
        e_vap = TD.partial_pressure_vapor(thp, p, q_tot)
        RH⁰_liq = CA.environment_relative_humidity_draft_phase(
            thp, T, p, q_tot, zero(FT), zero(FT), q_c, zero(FT),
        )
        @test RH⁰_liq ≈ e_vap / TD.saturation_vapor_pressure(thp, T, TD.Liquid())
        @test RH⁰_liq < TD.relative_humidity(thp, T, p, q_tot)
        @test CA.environment_relative_humidity_draft_phase(
            thp, T, p, q_tot, zero(FT), zero(FT), zero(FT), q_c,
        ) ≈ TD.relative_humidity(thp, T, p, q_tot)
        @test CA.environment_relative_humidity_draft_phase(
            thp, T, p, q_tot, zero(FT), zero(FT), zero(FT), zero(FT),
        ) ≈ TD.relative_humidity(thp, T, p, q_tot)

        for (name, value) in ((:entr_subsat_coeff, -1), (:entr_subsat_power, 0.5))
            @test_throws ArgumentError CA.TurbulenceConvectionParameters(
                FT,
                NamedTuple{(name,)}((FT(value),)),
            )
        end
    end
end

@testset "Turbulent entrainment: TKE term and height taper" begin
    for FT in (Float32, Float64)
        # Off by default: the height and TKE arguments change nothing.
        tc_def = CA.TurbulenceConvectionParameters(FT)
        @test CA.turbulent_entrainment(
            tc_def, FT(0.002), FT(5000), FT(0), FT(0.5), FT(300),
        ) === CA.turbulent_entrainment(tc_def, FT(0.002))
        # `2 c_e √tke / R` adds to the area term; the sum decays as
        # `exp(-((z - z_sfc) / H_t)^2)`.
        tc = CA.TurbulenceConvectionParameters(
            FT,
            (; turb_entr_tke_coeff = FT(0.5), turb_entr_height_scale = FT(3500)),
        )
        tke, R = FT(0.64), FT(400)
        e0 = CA.turbulent_entrainment(tc, FT(0.002), FT(0), FT(0), tke, R)
        @test e0 ≈ CA.turbulent_entrainment(tc, FT(0.002)) + 2 * FT(0.5) * sqrt(tke) / R
        @test CA.turbulent_entrainment(tc, FT(0.002), FT(5000), FT(0), tke, R) ≈
              e0 * exp(-(FT(5000) / FT(3500))^2)
        # Negative area clamps to zero so large decay coefficients stay finite.
        tc_steep = CA.TurbulenceConvectionParameters(
            FT,
            (; turb_entr_param_vec = FT[0.001, 1e5]),
        )
        e_neg = CA.turbulent_entrainment(tc_steep, FT(-1.213e-3))
        @test isfinite(e_neg)
        @test e_neg === CA.turbulent_entrainment(tc_steep, zero(FT))
        @test CA.turbulent_entrainment(tc_def, FT(-1.213e-3)) ===
              CA.turbulent_entrainment(tc_def, zero(FT))
    end
end

@testset "ClimaAtmos default parameters" begin
    name = "zd_rayleigh"
    defaults = CP.create_toml_dict(Float64; override_file = CAP.DEFAULT_PARAMS_FILEPATH)
    atmos_default = defaults.data[name]["value"]
    @test atmos_default != CP.create_toml_dict(Float64).data[name]["value"]

    # The defaults file reaches `toml_dict` without being listed under `toml`
    config = CA.AtmosConfig(Dict(); job_id = "parameter_test_atmos_defaults")
    @test config.toml_dict.data[name]["value"] == atmos_default

    # Every entry is read once every optional parameter set is built
    CA.ClimaAtmosParameters(
        config.toml_dict;
        microphysics_model = CA.NonEquilibriumMicrophysics1M(),
        has_non_orographic_gw = true,
        has_orographic_gw = true,
        has_beres_source = true,
    )
    unread = filter(collect(keys(defaults.override_dict))) do key
        !haskey(config.toml_dict.data[key], "used_in")
    end
    @test isempty(unread)

    # `ClimaAtmosParameters(FT)`, used without a config, applies it as well
    @test CAP.max_area(CA.ClimaAtmosParameters(Float64)) ==
          defaults.data["EDMF_max_area"]["value"]
    for FT_d in (Float32, Float64)
        @test isinf(
            CAP.microphysics_1m_params(
                CA.ClimaAtmosParameters(FT_d),
            ).max_latent_heating_rate,
        )
    end

    # A `toml` file overrides it, and only `toml` files are overrides
    override_file = joinpath(mktempdir(), "override.toml")
    write(override_file, "[$name]\nvalue = 12345.0\ntype = \"float\"\n")
    config = CA.AtmosConfig(
        Dict("toml" => [override_file]);
        job_id = "parameter_test_atmos_defaults_override",
    )
    @test config.toml_dict.data[name]["value"] == 12345.0
    @test collect(keys(config.toml_dict.override_dict)) == [name]

    # `strict_params` does not flag unused defaults
    CP.get_parameter_values(config.toml_dict, [name], "test")
    @test isnothing(CP.check_override_parameter_usage(config.toml_dict, true))
end

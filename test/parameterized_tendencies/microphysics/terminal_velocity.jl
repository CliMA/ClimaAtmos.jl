#=
Terminal velocity modes: selection from the config keys, and each (mode, species) closure
against its CloudMicrophysics reference. In-cloud sedimentation of cloud liquid and
cloud ice (`sgs_cloud_sedimentation_cf_floor`): the parameter, the in-cloud specific
humidity, and the velocities `set_precipitation_velocities!` and
`set_precomputed_quantities!` set for the grid mean and for the `PrognosticEDMFX`
environment.
=#

using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaParams as CP
import CloudMicrophysics as CM
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.MicrophysicsNonEq as CMNe
import Thermodynamics as TD
import ClimaCore: Fields
import ClimaCore.MatrixFields: @name

include("../../test_helpers.jl")

@testset "Terminal velocity modes" begin
    for FT in (Float32, Float64)
        @testset "FT = $FT" begin
            base = Dict(
                "microphysics_model" => "1M",
                "FLOAT_TYPE" => string(FT),
                "output_default_diagnostics" => false,
            )
            make_water(extra) = begin
                config =
                    CA.AtmosConfig(merge(base, extra); job_id = "terminal_velocity_$FT")
                params = CA.ClimaAtmosParameters(config)
                (; water = CA.AtmosWater(config, params, FT), params)
            end

            @testset "Mode selection" begin
                (; water) = make_water(Dict())
                @test water.terminal_velocity_liquid isa CA.StokesTerminalVelocity
                @test water.terminal_velocity_ice isa CA.Chen2022TerminalVelocity
                @test water.terminal_velocity_rain isa CA.Chen2022TerminalVelocity
                @test water.terminal_velocity_snow isa CA.Chen2022TerminalVelocity

                (; water) = make_water(
                    Dict(
                        "rain_terminal_velocity" => "Blk1M",
                        "snow_terminal_velocity" => "Blk1M",
                    ),
                )
                @test water.terminal_velocity_liquid isa CA.StokesTerminalVelocity
                @test water.terminal_velocity_ice isa CA.Chen2022TerminalVelocity
                @test water.terminal_velocity_rain isa CA.Blk1MTerminalVelocity
                @test water.terminal_velocity_snow isa CA.Blk1MTerminalVelocity

                (; water) = make_water(
                    Dict(
                        "cloud_liquid_terminal_velocity" => "Fixed",
                        "cloud_ice_terminal_velocity" => "Fixed",
                        "rain_terminal_velocity" => "Fixed",
                        "snow_terminal_velocity" => "Fixed",
                    ),
                )
                @test water.terminal_velocity_liquid isa CA.FixedTerminalVelocity
                @test water.terminal_velocity_ice isa CA.FixedTerminalVelocity
                @test water.terminal_velocity_rain isa CA.FixedTerminalVelocity
                @test water.terminal_velocity_snow isa CA.FixedTerminalVelocity

                # closures a species does not support are rejected
                @test_throws ErrorException make_water(
                    Dict("cloud_liquid_terminal_velocity" => "Blk1M"),
                )
                @test_throws ErrorException make_water(
                    Dict("cloud_ice_terminal_velocity" => "Stokes"),
                )
            end

            @testset "Closures" begin
                (; water, params) = make_water(Dict())
                mm = water.microphysics_model
                cmc = CAP.microphysics_cloud_params(params)
                cmp = CAP.microphysics_1m_params(params)
                w(mode, name, ρ, q) =
                    CA.terminal_velocity(mm, mode, name, params, cmc, cmp, FT(ρ), FT(q))
                fixed = CA.FixedTerminalVelocity()
                blk = CA.Blk1MTerminalVelocity()
                chen = CA.Chen2022TerminalVelocity()
                stokes = CA.StokesTerminalVelocity()
                for ρ in (0.4, 1.2), q in (1e-6, 1e-3)
                    @test w(fixed, @name(q_lcl), ρ, q) ==
                          CAP.fixed_cloud_liquid_terminal_velocity(params)
                    @test w(fixed, @name(q_icl), ρ, q) ==
                          CAP.fixed_cloud_ice_terminal_velocity(params)
                    @test w(fixed, @name(q_rai), ρ, q) ==
                          CAP.fixed_rain_terminal_velocity(params)
                    @test w(fixed, @name(q_sno), ρ, q) ==
                          CAP.fixed_snow_terminal_velocity(params)
                    @test w(stokes, @name(q_lcl), ρ, q) ==
                          CMNe.terminal_velocity(cmc.liquid, cmc.stokes, FT(ρ), FT(q))
                    @test w(chen, @name(q_icl), ρ, q) ==
                          CMNe.terminal_velocity(
                        cmc.ice,
                        cmc.Ch2022.small_ice,
                        FT(ρ),
                        FT(q),
                    )
                    @test w(blk, @name(q_rai), ρ, q) == CM1.terminal_velocity(
                        cmp.precip.rain,
                        cmp.terminal_velocity.rain,
                        FT(ρ),
                        FT(q),
                    )
                    @test w(chen, @name(q_rai), ρ, q) ==
                          CM1.terminal_velocity(
                        cmp.precip.rain,
                        cmc.Ch2022.rain,
                        FT(ρ),
                        FT(q),
                    )
                    @test w(blk, @name(q_sno), ρ, q) == CM1.terminal_velocity(
                        cmp.precip.snow,
                        cmp.terminal_velocity.snow,
                        FT(ρ),
                        FT(q),
                    )
                    @test w(chen, @name(q_sno), ρ, q) == CM1.terminal_velocity(
                        cmp.precip.snow,
                        cmc.Ch2022.large_ice,
                        FT(ρ),
                        FT(q),
                    )
                end
            end

            @testset "In-cloud specific humidity" begin
                (; water, params) = make_water(
                    Dict(
                        "cloud_liquid_terminal_velocity" => "Stokes",
                        "cloud_ice_terminal_velocity" => "Chen2022",
                    ),
                )
                @test CAP.sgs_cloud_sedimentation_cf_floor(params) == one(FT)
                @test !CA.sedimentation_reads_cloud_fraction(water, params)
                for bad_floor in (zero(FT), FT(-0.1), FT(1.1))
                    @test_throws ArgumentError CA.SGSQuadratureParameters(
                        FT,
                        (; sgs_cloud_sedimentation_cf_floor = bad_floor),
                    )
                end
                cf_floor = FT(0.02)
                sgs_quad = CA.SGSQuadratureParameters(
                    FT,
                    (; sgs_cloud_sedimentation_cf_floor = cf_floor),
                )
                @test CAP.sgs_cloud_sedimentation_cf_floor(sgs_quad) == cf_floor

                @test CA.is_cloud_condensate(@name(q_lcl))
                @test CA.is_cloud_condensate(@name(q_icl))
                @test !CA.is_cloud_condensate(@name(q_rai))
                @test !CA.is_cloud_condensate(@name(q_sno))

                q = FT(2e-5)
                q_ic(cf) = CA.incloud_specific_humidity(q, FT(cf), cf_floor)
                @test q_ic(1) == q
                @test q_ic(0.5) == q / FT(0.5)
                # The floor bounds the concentration factor by 1 / cf_floor.
                @test q_ic(0.005) == q_ic(0) == q / cf_floor
                @test CA.incloud_specific_humidity(FT(-1e-5), FT(0.15), cf_floor) ==
                      zero(FT)
                # A floor of 1 returns the mean at any cloud fraction.
                @test CA.incloud_specific_humidity(q, FT(0.1), one(FT)) == q

                # The Stokes cloud liquid and Chen et al. (2022) cloud ice fall
                # speeds increase with the in-cloud specific humidity, down to
                # the cloud-fraction floor.
                mm = water.microphysics_model
                cmc = CAP.microphysics_cloud_params(params)
                cmp = CAP.microphysics_1m_params(params)
                for (mode, name) in (
                    (CA.StokesTerminalVelocity(), @name(q_lcl)),
                    (CA.Chen2022TerminalVelocity(), @name(q_icl)),
                )
                    w_ic(cf) = CA.terminal_velocity(
                        mm, mode, name, params, cmc, cmp, FT(0.35), q_ic(cf),
                    )
                    @test zero(FT) < w_ic(1) < w_ic(0.5) < w_ic(0.15) < w_ic(0.02)
                    @test w_ic(0.005) == w_ic(0.02)
                end
            end

            @testset "Shaft-weighted rain and snow velocities" begin
                (; water, params) = make_water(Dict())
                mm = water.microphysics_model
                cmc = CAP.microphysics_cloud_params(params)
                cmp = CAP.microphysics_1m_params(params)
                chen(name, ρ, q) = CA.terminal_velocity(
                    mm, CA.Chen2022TerminalVelocity(), name, params, cmc, cmp, ρ, q,
                )
                fixed(name, ρ, q) = CA.terminal_velocity(
                    mm, CA.FixedTerminalVelocity(), name, params, cmc, cmp, ρ, q,
                )
                w_shaft(tv, name, q, β_p, a_p) = CA.shaft_weighted_terminal_velocity(
                    tv, name, FT(1), FT(q), FT(β_p), FT(a_p), FT(0.1),
                )
                for name in (@name(q_rai), @name(q_sno)), q in (1e-5, 1e-3)
                    w_mean = chen(name, FT(1), FT(q))
                    # No placement, a full-cell shaft, or a constant velocity
                    # leave the velocity of the mean.
                    @test w_shaft(chen, name, q, 0, 0.3) ≈ w_mean
                    @test w_shaft(chen, name, q, 1, 1) ≈ w_mean
                    @test w_shaft(fixed, name, q, 1, 0.3) ≈ fixed(name, FT(1), FT(q))
                    # The concentrated shaft falls faster, more so for a
                    # narrower shaft, and the floor bounds the width.
                    @test w_shaft(chen, name, q, 1, 0.5) > w_mean
                    @test w_shaft(chen, name, q, 1, 0.2) > w_shaft(chen, name, q, 1, 0.5)
                    @test w_shaft(chen, name, q, 1, 0.01) == w_shaft(chen, name, q, 1, 0.1)
                    # Zone fluxes: shaft at `φ_in q`, remainder at `φ_out q`.
                    (β_p, a_s) = (FT(0.6), FT(0.25))
                    (φ_in, φ_out) = (1 - β_p + β_p / a_s, 1 - β_p)
                    flux_zones =
                        a_s * φ_in * FT(q) * chen(name, FT(1), φ_in * FT(q)) +
                        (1 - a_s) * φ_out * FT(q) * chen(name, FT(1), φ_out * FT(q))
                    @test FT(q) * w_shaft(chen, name, q, β_p, a_s) ≈ flux_zones
                    # Negative humidities count as zero.
                    @test w_shaft(chen, name, -q, 1, 0.3) == w_shaft(chen, name, 0, 1, 0.3)
                end
                @test CA.on_precip_shaft(@name(q_rai))
                @test CA.on_precip_shaft(@name(q_sno))
                @test !CA.on_precip_shaft(@name(q_lcl))
                @test !CA.on_precip_shaft(@name(q_icl))
            end
        end
    end
end

# A 1M column with state-dependent cloud liquid and cloud ice velocities, the
# cloud-fraction floor read from a toml file, and cloud condensate set by hand
# to a few percent of the total water, in proportions that vary with height.
function cloud_sedimentation_column(job_id, extra)
    cf_floor = 0.02
    toml = joinpath(mktempdir(), "cloud_sedimentation_cf_floor.toml")
    write(
        toml,
        "[sgs_cloud_sedimentation_cf_floor]\nvalue = $cf_floor\ntype = \"float\"\n",
    )
    config = CA.AtmosConfig(
        merge(
            Dict{String, Any}(
                "FLOAT_TYPE" => "Float64",
                "config" => "column",
                "microphysics_model" => "1M",
                "cloud_liquid_terminal_velocity" => "Stokes",
                "cloud_ice_terminal_velocity" => "Chen2022",
                "z_stretch" => false,
                "toml" => [toml],
                "output_default_diagnostics" => false,
            ),
            extra,
        );
        job_id,
    )
    (; Y, p, simulation) = generate_test_simulation(config)
    FT = eltype(Y)
    @test CAP.sgs_cloud_sedimentation_cf_floor(p.params) == FT(cf_floor)
    @test CA.sedimentation_reads_cloud_fraction(p.atmos, p.params)
    ᶜz = Fields.coordinate_field(Y.c).z
    z_top = maximum(parent(ᶜz))
    @. Y.c.ρq_lcl = FT(0.02) * (2 - ᶜz / z_top) * Y.c.ρq_tot
    @. Y.c.ρq_icl = FT(0.01) * (1 + ᶜz / z_top) * Y.c.ρq_tot
    return (; Y, p, t = simulation.integrator.t)
end

grid_mean_column(job_id) = cloud_sedimentation_column(
    job_id,
    Dict("initial_condition" => "PrecipitatingColumn"),
)
edmfx_column(job_id) = cloud_sedimentation_column(
    job_id,
    Dict(
        "initial_condition" => "Bomex",
        "turbconv" => "prognostic_edmfx",
        "prognostic_tke" => true,
        "z_max" => 3000.0,
        "z_elem" => 30,
        "dt" => "1secs",
        "t_end" => "10secs",
    ),
)

# A cloud fraction without cloud in the lower half of the column, where the
# floor applies, increasing to overcast at the top.
function set_cloud_fraction_profile!(ᶜcf, Y)
    ᶜz = Fields.coordinate_field(Y.c).z
    z_top = maximum(parent(ᶜz))
    @. ᶜcf = max(0, 2 * ᶜz / z_top - 1)
    return nothing
end

# Cloud liquid and cloud ice terminal velocities at the density `ᶜρ`, for the
# in-cloud specific humidity with the cloud fraction `ᶜcf` and its floor.
function expected_cloud_velocities(Y, p, ᶜρ, ᶜcf, cf_floor)
    params = p.params
    mm = p.atmos.microphysics_model
    cmc = CAP.microphysics_cloud_params(params)
    cmp = CAP.microphysics_1m_params(params)
    w(mode, name, ρ, q) =
        CA.terminal_velocity(mm, mode, name, params, cmc, cmp, ρ, q)
    w_liq(ρ, q) = w(CA.StokesTerminalVelocity(), @name(q_lcl), ρ, q)
    w_ice(ρ, q) = w(CA.Chen2022TerminalVelocity(), @name(q_icl), ρ, q)
    ᶜwₗ = @. w_liq(
        ᶜρ,
        CA.incloud_specific_humidity(Y.c.ρq_lcl / Y.c.ρ, ᶜcf, cf_floor),
    )
    ᶜwᵢ = @. w_ice(
        ᶜρ,
        CA.incloud_specific_humidity(Y.c.ρq_icl / Y.c.ρ, ᶜcf, cf_floor),
    )
    return (; ᶜwₗ, ᶜwᵢ)
end

# The cached velocities equal those at the in-cloud specific humidity for the
# cloud fraction `ᶜcf`, and differ from those for the cloud fraction `other_cf`.
function test_cloud_velocities(Y, p, ᶜρ, ᶜcf, other_cf)
    cf_floor = CAP.sgs_cloud_sedimentation_cf_floor(p.params)
    expected = expected_cloud_velocities(Y, p, ᶜρ, ᶜcf, cf_floor)
    other = expected_cloud_velocities(Y, p, ᶜρ, other_cf, cf_floor)
    for name in (:ᶜwₗ, :ᶜwᵢ)
        ᶜw = getproperty(p.precomputed, name)
        @test parent(ᶜw) ≈ parent(getproperty(expected, name))
        @test !(parent(ᶜw) ≈ parent(getproperty(other, name)))
    end
    return nothing
end

# Environment density of the `PrognosticEDMFX` cache.
function environment_density(p)
    (; ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    thp = CAP.thermodynamics_params(p.params)
    return @. TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰)
end

@testset "In-cloud velocities through `set_precipitation_velocities!`" begin
    @testset "Grid mean" begin
        (; Y, p) = grid_mean_column("cloud_sedimentation_grid_mean")
        (; ᶜcloud_fraction) = p.precomputed
        set_cloud_fraction_profile!(ᶜcloud_fraction, Y)
        CA.set_precipitation_velocities!(
            Y, p, p.atmos.microphysics_model, p.atmos.turbconv_model,
        )
        # An overcast cell has the velocities at the mean specific humidity.
        test_cloud_velocities(Y, p, Y.c.ρ, ᶜcloud_fraction, one(eltype(Y)))
    end

    @testset "PrognosticEDMFX environment" begin
        (; Y, p) = edmfx_column("cloud_sedimentation_edmfx")
        # Without updraft area, the environment holds all of the cloud
        # condensate, and the grid-mean velocity is the environment velocity.
        @. Y.c.sgsʲs.:(1).ρa = 0
        # The environment cloud fraction is the one that enters, not the
        # grid-mean cloud fraction, which is set to overcast.
        (; ᶜcloud_fraction, ᶜcloud_fraction⁰) = p.precomputed
        set_cloud_fraction_profile!(ᶜcloud_fraction⁰, Y)
        @. ᶜcloud_fraction = 1
        CA.set_precipitation_velocities!(
            Y, p, p.atmos.microphysics_model, p.atmos.turbconv_model,
        )
        test_cloud_velocities(
            Y, p, environment_density(p), ᶜcloud_fraction⁰, ᶜcloud_fraction,
        )
    end
end

# `set_precomputed_quantities!` sets the velocities from the cloud fraction it
# computes, so that the cache depends on `Y` alone: the cloud fraction that the
# cache held before the call, here one half, leaves no trace in the velocities.
@testset "In-cloud velocities through `set_precomputed_quantities!`" begin
    @testset "Grid mean" begin
        (; Y, p, t) = grid_mean_column("cloud_sedimentation_cache_grid_mean")
        FT = eltype(Y)
        (; ᶜcloud_fraction) = p.precomputed
        @. ᶜcloud_fraction = FT(0.5)
        CA.set_precomputed_quantities!(Y, p, t)
        test_cloud_velocities(Y, p, Y.c.ρ, ᶜcloud_fraction, FT(0.5))
    end

    @testset "PrognosticEDMFX environment" begin
        (; Y, p, t) = edmfx_column("cloud_sedimentation_cache_edmfx")
        FT = eltype(Y)
        @. Y.c.sgsʲs.:(1).ρa = 0
        (; ᶜcloud_fraction, ᶜcloud_fraction⁰) = p.precomputed
        @. ᶜcloud_fraction = FT(0.5)
        @. ᶜcloud_fraction⁰ = FT(0.5)
        CA.set_precomputed_quantities!(Y, p, t)
        test_cloud_velocities(
            Y, p, environment_density(p), ᶜcloud_fraction⁰, FT(0.5),
        )
    end
end

@testset "Cold-TTL environment cloud-ice sedimentation number N_0,sed(T)" begin
    function write_sed_toml(r_cold, T_c = 208.0, ΔT = 4.0; cf_floor = nothing)
        p = joinpath(mktempdir(), "ttlsed.toml")
        txt = """
        [cloud_ice_sed_number_cold_ratio]
        value = $r_cold
        type = "float"

        [cloud_ice_sed_number_temp_mid]
        value = $T_c
        type = "float"

        [cloud_ice_sed_number_temp_width]
        value = $ΔT
        type = "float"
        """
        if cf_floor !== nothing
            txt *= """

            [sgs_cloud_sedimentation_cf_floor]
            value = $cf_floor
            type = "float"
            """
        end
        write(p, txt)
        return p
    end

    @testset "Parameters, validators, strict_params, same_params_type ($FT)" for FT in (
        Float32,
        Float64,
    )
        p_def = CA.ClimaAtmosParameters(FT)
        cmc_def = CAP.microphysics_cloud_params(p_def)
        @test isbits(cmc_def)
        @test cmc_def.cloud_ice_sed_number_cold_ratio === FT(1)
        @test cmc_def.cloud_ice_sed_number_temp_mid === FT(208)
        @test cmc_def.cloud_ice_sed_number_temp_width === FT(4)

        for r in (1.0, 0.30, 0.10, 0.01)
            td = CA.create_toml_dict(FT; override_file = write_sed_toml(r))
            ps = CA.ClimaAtmosParameters(td)
            if CP.CLIMA_PARAMS_MODE != "type"
                @test typeof(ps) === typeof(p_def)
            end
            @test CAP.microphysics_cloud_params(ps).cloud_ice_sed_number_cold_ratio ===
                  FT(r)
            if r == 1.0
                @test ps === p_def
            end
            mktempdir() do d
                CP.log_parameter_information(td, joinpath(d, "log.toml"); strict = true)
            end
        end

        for (r, tc, dt) in (
            (0.0, 208.0, 4.0),
            (0.009, 208.0, 4.0),
            (-0.1, 208.0, 4.0),
            (1.01, 208.0, 4.0),
            (NaN, 208.0, 4.0),
            (0.1, 0.0, 4.0),
            (0.1, -200.0, 4.0),
            (0.1, NaN, 4.0),
            (0.1, 208.0, 0.0),
            (0.1, 208.0, -4.0),
            (0.1, 208.0, Inf),
        )
            td = CA.create_toml_dict(FT)
            td.data["cloud_ice_sed_number_cold_ratio"] =
                Dict("value" => r, "type" => "float")
            td.data["cloud_ice_sed_number_temp_mid"] =
                Dict("value" => tc, "type" => "float")
            td.data["cloud_ice_sed_number_temp_width"] =
                Dict("value" => dt, "type" => "float")
            @test_throws ArgumentError CA.cloud_parameters(td)
        end
    end

    @testset "Scalar formula, @inferred, 0-ULP off, ε -> 0+, and sub-epsilon guard ($FT)" for FT in
                                                                                              (
        Float32,
        Float64,
    )
        cfg = CA.AtmosConfig(
            Dict(
                "microphysics_model" => "1M",
                "FLOAT_TYPE" => string(FT),
                "output_default_diagnostics" => false,
            );
            job_id = "ttlsed_scalar_$FT",
        )
        params = CA.ClimaAtmosParameters(cfg)
        water = CA.AtmosWater(cfg, params, FT)
        mm = water.microphysics_model
        cmc = CAP.microphysics_cloud_params(params)
        cmp = CAP.microphysics_1m_params(params)
        chen = CA.Chen2022TerminalVelocity()
        T_c, ΔT = FT(208), FT(4)
        ρ = FT(0.175)
        q = FT(1.24e-6)
        ϵ = CM.Utilities.ϵ_numerics(FT)

        # Ratio midpoint and monotonicity across r_cold = 1.0 > 0.30 > 0.10
        @test (@inferred CA.cloud_ice_sed_number_ratio(T_c, FT(0.10), T_c, ΔT)) ≈ FT(0.55)
        for T in (FT(190), FT(198.6), FT(202.4), FT(208), FT(220.2), FT(258))
            r30 = CA.cloud_ice_sed_number_ratio(T, FT(0.30), T_c, ΔT)
            r10 = CA.cloud_ice_sed_number_ratio(T, FT(0.10), T_c, ΔT)
            @test FT(0.10) <= r10 < r30 < FT(1)
        end

        # (a) r_cold == 1.0 exact 0-ULP vs baseline
        v_base = CA.terminal_velocity(mm, chen, @name(q_icl), params, cmc, cmp, ρ, q)
        v_off = @inferred CA.env_terminal_velocity(
            mm, chen, @name(q_icl), params, cmc, cmp, ρ, q, FT(198.6), FT(1), T_c, ΔT,
        )
        @test v_off === v_base

        # (b) ε -> 0+ active-path continuity (r_cold = 1 - 1e-5 vs 1.0)
        v_eps = CA.env_terminal_velocity(
            mm, chen, @name(q_icl), params, cmc, cmp, ρ, q, FT(198), FT(1) - FT(1e-5),
            T_c, ΔT,
        )
        @test abs(v_eps - v_base) / v_base <= FT(1e-4)

        # (c) Exact zero at q = 0 and q = 0.5 * ϵ_numerics (unscaled gate!)
        for q_tiny in (zero(FT), FT(0.5) * ϵ, ϵ)
            @test CA.env_terminal_velocity(
                mm, chen, @name(q_icl), params, cmc, cmp, ρ, q_tiny, FT(190), FT(0.10), T_c,
                ΔT,
            ) === zero(FT)
            @test CA.env_terminal_velocity(
                mm, chen, @name(q_icl), params, cmc, cmp, ρ, q_tiny, FT(190),
                FT(1) - FT(1e-5), T_c, ΔT,
            ) === zero(FT)
        end

        # Exact algebraic match with CMNe.terminal_velocity at q_eff = q / ratio
        ratio10 = CA.cloud_ice_sed_number_ratio(FT(198.6), FT(0.10), T_c, ΔT)
        v10 = CA.env_terminal_velocity(
            mm, chen, @name(q_icl), params, cmc, cmp, ρ, q, FT(198.6), FT(0.10), T_c, ΔT,
        )
        @test v10 === CMNe.terminal_velocity(
            cmc.ice,
            cmc.Ch2022.small_ice,
            ρ,
            q * (one(FT) / ratio10),
        )
        @test v10 > FT(2.5) * v_base
        # Liquid, rain, snow untouched (0-ULP)
        v_liq = CA.terminal_velocity(
            mm,
            CA.StokesTerminalVelocity(),
            @name(q_lcl),
            params,
            cmc,
            cmp,
            ρ,
            q,
        )
        @test CA.env_terminal_velocity(
            mm, CA.StokesTerminalVelocity(), @name(q_lcl), params, cmc, cmp, ρ, q, FT(190),
            FT(0.10), T_c, ΔT,
        ) === v_liq
        # 0 B allocation on scalar call
        @test (@allocated CA.env_terminal_velocity(
            mm, chen, @name(q_icl), params, cmc, cmp, ρ, q, FT(198.6), FT(0.10), T_c, ΔT,
        )) == 0
    end

    @testset "End-to-end: env both use_incloud branches active, updraft ᶜwᵢʲ 0-ULP, 0 B allocs" begin
        FT = Float32
        for (mode_tag, use_edmf) in (("grid_mean", false), ("edmfx", true)),
            (ic_tag, cf_floor) in (("no_incloud", 1.0), ("incloud", 0.2))

            function make_col(r_cold)
                td = mktempdir()
                d = Dict{String, Any}(
                    "FLOAT_TYPE" => "Float32",
                    "initial_condition" => "Bomex",
                    "config" => "column",
                    "microphysics_model" => "1M",
                    "cloud_model" => "quadrature",
                    "z_max" => 3000.0,
                    "z_elem" => 12,
                    "z_stretch" => false,
                    "dt" => "60secs",
                    "t_end" => "60secs",
                    "output_default_diagnostics" => false,
                    "output_dir" => td,
                    "toml" => [write_sed_toml(r_cold; cf_floor)],
                )
                if use_edmf
                    d["turbconv"] = "prognostic_edmfx"
                    d["prognostic_tke"] = true
                    d["use_sgs_quadrature"] = true
                end
                cfg = CA.AtmosConfig(d; job_id = "ttlsed_$(mode_tag)_$(ic_tag)_$(r_cold)")
                sim = generate_test_simulation(cfg)
                (; Y, p) = sim
                @. Y.c.ρq_icl = Y.c.ρ * FT(2.0e-6)
                @. Y.c.ρq_lcl = Y.c.ρ * FT(1.0e-4)
                @. p.precomputed.ᶜT = FT(198.6)
                @. p.precomputed.ᶜcloud_fraction = FT(0.4)
                if use_edmf
                    @. Y.c.sgsʲs.:(1).ρa = FT(0.05) * Y.c.ρ
                    @. Y.c.sgsʲs.:(1).q_icl = FT(2.0e-6)
                    @. p.precomputed.ᶜT⁰ = FT(198.6)
                    @. p.precomputed.ᶜTʲs.:(1) = FT(198.6)
                    @. p.precomputed.ᶜcloud_fraction⁰ = FT(0.4)
                end
                CA.set_precipitation_velocities!(
                    Y, p, p.atmos.microphysics_model, p.atmos.turbconv_model,
                )
                return sim
            end

            s_off = make_col(1.0)
            s_on = make_col(0.10)
            if CP.CLIMA_PARAMS_MODE != "type"
                @test typeof(s_off.p.params) === typeof(s_on.p.params)
            end
            # Environment/grid-mean ice velocity increases markedly at 198.6 K
            wi_off = vec(Array(parent(s_off.p.precomputed.ᶜwᵢ)))
            wi_on = vec(Array(parent(s_on.p.precomputed.ᶜwᵢ)))
            @test all(wi_on .> FT(1.8) .* wi_off)
            if !use_edmf
                cmc = CAP.microphysics_cloud_params(s_on.p.params)
                ratio = CA.cloud_ice_sed_number_ratio(FT(198.6), FT(0.10), FT(208), FT(4))
                ρv = vec(Array(parent(s_on.Y.c.ρ)))
                q_base = ic_tag == "incloud" ? FT(2.0e-6) / FT(0.4) : FT(2.0e-6)
                wi_exp = [
                    CMNe.terminal_velocity(
                        cmc.ice,
                        cmc.Ch2022.small_ice,
                        r,
                        q_base * (one(FT) / ratio),
                    )
                    for r in ρv
                ]
                @test isapprox(wi_on, wi_exp; rtol = FT(1e-6))
            end
            # Cloud-liquid velocity strictly 0-ULP untouched
            @test isequal(parent(s_on.p.precomputed.ᶜwₗ), parent(s_off.p.precomputed.ᶜwₗ))
            if use_edmf
                # Updraft cloud-ice velocity strictly 0-ULP untouched!
                @test isequal(
                    parent(s_on.p.precomputed.ᶜwᵢʲs.:(1)),
                    parent(s_off.p.precomputed.ᶜwᵢʲs.:(1)),
                )
            end
            # 0 B allocations on warm call (default bounds)
            @test (@allocated CA.set_precipitation_velocities!(
                s_on.Y, s_on.p, s_on.p.atmos.microphysics_model, s_on.p.atmos.turbconv_model,
            )) == 0

            # Active coupled-sweep path (`step_coupled_microphysics_sedimentation!`):
            # cold-TTL ice falls faster in grid-mean / environment while updraft
            # `ᶜwᵢʲs` remains bit-identical.
            thp = CAP.thermodynamics_params(s_on.p.params)
            for sim in (s_off, s_on)
                (; Y, p) = sim
                ᶜz = Fields.coordinate_field(Y.c).z
                @. Y.c.ρq_tot = Y.c.ρ * FT(2.0e-6)
                @. Y.c.ρq_icl = Y.c.ρ * FT(2.0e-6)
                @. Y.c.ρq_lcl = FT(0)
                @. Y.c.ρq_rai = FT(0)
                @. Y.c.ρq_sno = FT(0)
                e_int_cold =
                    TD.internal_energy(thp, FT(198.6), FT(2.0e-6), FT(0), FT(2.0e-6))
                @. Y.c.ρe_tot = Y.c.ρ * (e_int_cold + p.core.ᶜΦ)
                if use_edmf
                    @. Y.c.sgsʲs.:(1).ρa = FT(0.05) * Y.c.ρ
                    @. Y.c.sgsʲs.:(1).q_tot = FT(2.0e-6)
                    @. Y.c.sgsʲs.:(1).q_icl = FT(2.0e-6)
                    @. Y.c.sgsʲs.:(1).q_lcl = FT(0)
                    @. Y.c.sgsʲs.:(1).q_rai = FT(0)
                    @. Y.c.sgsʲs.:(1).q_sno = FT(0)
                    h_cold = TD.enthalpy(thp, FT(198.6), FT(2.0e-6), FT(0), FT(2.0e-6))
                    @. Y.c.sgsʲs.:(1).mse = h_cold + p.core.ᶜΦ
                    @. p.precomputed.ᶜT⁰ = FT(198.6)
                    @. p.precomputed.ᶜTʲs.:(1) = FT(198.6)
                end
                CA.step_coupled_microphysics_sedimentation!(Y, p, FT(60))
            end
            wi_sw_off = vec(Array(parent(s_off.p.precomputed.ᶜwᵢ)))
            wi_sw_on = vec(Array(parent(s_on.p.precomputed.ᶜwᵢ)))
            @test all(wi_sw_on .> FT(1.8) .* wi_sw_off)
            if use_edmf
                @test isequal(
                    parent(s_on.p.precomputed.ᶜwᵢʲs.:(1)),
                    parent(s_off.p.precomputed.ᶜwᵢʲs.:(1)),
                )
            end

        end
    end
end

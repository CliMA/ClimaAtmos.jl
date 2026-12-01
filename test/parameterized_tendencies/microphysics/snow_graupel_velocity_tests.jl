using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore as CC
import ClimaCore.CommonSpaces as CommonSpaces
import ClimaCore.Fields as Fields
import ClimaCore.MatrixFields as MatrixFields
import ClimaComms
import ClimaParams as CP
import CloudMicrophysics.Microphysics1M as CM1

@testset "KR03 graupel terminal velocity and snow-graupel blend" begin
    for FT in (Float32, Float64)
        # Zero and sub-threshold specific humidity return exact 0
        @test CA.graupel_terminal_velocity(FT(0.65), zero(FT)) === zero(FT)
        @test CA.graupel_terminal_velocity(FT(0.65), -FT(1e-4)) === zero(FT)
        @test CA.graupel_terminal_velocity(FT(0.65), CA.ϵ_numerics(FT)) ===
              zero(FT)

        # Reference KR03 Table 1 values with smooth hypot cap at 10 m/s
        v500 = CA.graupel_terminal_velocity(FT(0.65), FT(3.0e-3))
        v400 = CA.graupel_terminal_velocity(FT(0.54), FT(4.5e-3))
        v300 = CA.graupel_terminal_velocity(FT(0.43), FT(5.3e-3))
        @test v500 isa FT
        @test v500 ≈ FT(5.870) atol = FT(0.01)
        @test v400 ≈ FT(6.330) atol = FT(0.01)
        @test v300 ≈ FT(6.726) atol = FT(0.01)

        # Monotonic in q and strictly below the 10 m/s cap even at extreme q
        @test CA.graupel_terminal_velocity(FT(0.65), FT(1e-3)) <
              CA.graupel_terminal_velocity(FT(0.65), FT(5e-3))
        @test CA.graupel_terminal_velocity(FT(0.1), FT(0.5)) < FT(10.0)
        @test isfinite(CA.graupel_terminal_velocity(FT(0.1), FT(0.5)))

        # Weight bounds and endpoints
        T_min = FT(223.16)
        T_max = FT(283.16)
        @test CA.snow_graupel_weight(FT(220.0), FT(1), T_min, T_max) ===
              zero(FT)
        @test CA.snow_graupel_weight(T_min, FT(1), T_min, T_max) === zero(FT)
        @test CA.snow_graupel_weight(T_max, FT(1), T_min, T_max) === one(FT)
        @test CA.snow_graupel_weight(FT(290.0), FT(0.6), T_min, T_max) ≈
              FT(0.6)
        @test CA.snow_graupel_weight(FT(253.16), FT(1), T_min, T_max) ≈ FT(0.5)

        # Exact mass-share blend and 0-ULP endpoints
        params = CA.ClimaAtmosParameters(FT)
        cmc = CAP.microphysics_cloud_params(params)
        cmp = CAP.microphysics_1m_params(params)
        v_s(ρ, q) = CM1.terminal_velocity(
            cmp.precip.snow,
            cmc.Ch2022.large_ice,
            ρ,
            q,
        )
        ρ = FT(0.65)
        q = FT(3.0e-3)
        @test CA.blend_snow_graupel_velocity(
            v_s, ρ, q, FT(268.0), zero(FT), T_min, T_max,
        ) === v_s(ρ, q)
        @test CA.blend_snow_graupel_velocity(
            v_s, ρ, q, FT(220.0), one(FT), T_min, T_max,
        ) === v_s(ρ, q)
        @test CA.blend_snow_graupel_velocity(
            v_s, ρ, q, FT(285.0), one(FT), T_min, T_max,
        ) === CA.graupel_terminal_velocity(ρ, q)

        T_mid = FT(268.0)
        ω = CA.snow_graupel_weight(T_mid, one(FT), T_min, T_max)
        w_expected =
            (one(FT) - ω) * v_s(ρ, (one(FT) - ω) * q) +
            ω * CA.graupel_terminal_velocity(ρ, ω * q)
        @test CA.blend_snow_graupel_velocity(
            v_s, ρ, q, T_mid, one(FT), T_min, T_max,
        ) == w_expected

        # Warm-mixed bracket [248.15, 273.15] K leaves 242 K at pure snow
        @test CA.blend_snow_graupel_velocity(
            v_s, FT(0.43), FT(5.3e-3), FT(242.0), one(FT),
            FT(248.15), FT(273.15),
        ) === v_s(FT(0.43), FT(5.3e-3))

        # Shaft-weighted helper matches unblended when α_g = 0 and unshafted
        # when β_p = 0
        tv_fn(_, ρ_, q_) = v_s(ρ_, q_)
        @test CA.shaft_weighted_snow_graupel_velocity(
            tv_fn, MatrixFields.@name(q_sno), ρ, q, T_mid,
            FT(0.8), FT(0.2), FT(0.05), zero(FT), T_min, T_max,
        ) === CA.shaft_weighted_terminal_velocity(
            tv_fn, MatrixFields.@name(q_sno), ρ, q, FT(0.8), FT(0.2), FT(0.05),
        )
        @test CA.shaft_weighted_snow_graupel_velocity(
            tv_fn, MatrixFields.@name(q_sno), ρ, q, T_mid,
            zero(FT), FT(0.2), FT(0.05), one(FT), T_min, T_max,
        ) ≈ w_expected
        @test CA.shaft_weighted_snow_graupel_velocity(
            tv_fn, MatrixFields.@name(q_sno), ρ, q, T_mid,
            FT(0.8), FT(0.1), FT(0.05), one(FT), T_min, T_max,
        ) > w_expected
    end
end

@testset "Snow-graupel parameter loading and strict_params validation" begin
    for FT in (Float32, Float64)
        p_def = CA.ClimaAtmosParameters(FT)
        @test CAP.snow_graupel_velocity_weight(p_def) === zero(FT)
        @test CAP.snow_graupel_temp_min(p_def) == FT(223.16)
        @test CAP.snow_graupel_temp_max(p_def) == FT(283.16)

        # strict_params consumes all 3 keys even when weight == 0
        mktemp() do path, io
            write(
                io,
                """
                [snow_graupel_velocity_weight]
                value = 0.0
                type = "float"

                [snow_graupel_temp_min]
                value = 248.15
                type = "float"

                [snow_graupel_temp_max]
                value = 273.15
                type = "float"
                """,
            )
            flush(io)
            cfg = CA.AtmosConfig(
                Dict(
                    "FLOAT_TYPE" => string(FT),
                    "microphysics_model" => "1M",
                    "strict_params" => true,
                    "toml" => [path],
                );
                job_id = "graupel_strict_zero_$FT",
            )
            p_zero = CA.ClimaAtmosParameters(cfg)
            @test CAP.snow_graupel_velocity_weight(p_zero) === zero(FT)
            @test CAP.snow_graupel_temp_min(p_zero) == FT(248.15)
            @test CAP.snow_graupel_temp_max(p_zero) == FT(273.15)
        end

        # Invalid ranges are rejected
        for bad_toml in (
            "[snow_graupel_velocity_weight]\nvalue = -0.1\ntype = \"float\"\n",
            "[snow_graupel_velocity_weight]\nvalue = 1.1\ntype = \"float\"\n",
            "[snow_graupel_temp_min]\nvalue = 0.0\ntype = \"float\"\n",
            "[snow_graupel_temp_min]\nvalue = 273.15\ntype = \"float\"\n" *
            "[snow_graupel_temp_max]\nvalue = 273.15\ntype = \"float\"\n",
        )
            mktemp() do path, io
                write(io, bad_toml)
                flush(io)
                td = CA.create_toml_dict(FT; override_file = path)
                @test_throws ArgumentError CA.ClimaAtmosParameters(td)
            end
        end
    end
end

@testset "set_precipitation_velocities! 0-ULP, blend, and 0 B CPU allocs" begin
    function build_1m_state(FT; turbconv, α_g, T_min = 223.16, T_max = 283.16,
        β_sno = 0.0)
        toml_text = """
        [snow_graupel_velocity_weight]
        value = $α_g
        type = "float"

        [snow_graupel_temp_min]
        value = $T_min
        type = "float"

        [snow_graupel_temp_max]
        value = $T_max
        type = "float"
        """
        if β_sno > 0
            toml_text *= """
            [sgs_snow_incloud_fraction]
            value = $β_sno
            type = "float"
            """
        end
        return mktemp() do path, io
            write(io, toml_text)
            flush(io)
            cfg_dict = Dict{String, Any}(
                "FLOAT_TYPE" => string(FT),
                "config" => "column",
                "z_elem" => 12,
                "z_max" => 18000.0,
                "z_stretch" => false,
                "microphysics_model" => "1M",
                "snow_terminal_velocity" => "Chen2022",
                "rain_terminal_velocity" => "Chen2022",
                "cloud_ice_terminal_velocity" => "Chen2022",
                "cloud_model" => β_sno > 0 ? "quadrature" : "grid_scale",
                "toml" => [path],
            )
            if turbconv
                cfg_dict["turbconv"] = "prognostic_edmfx"
                cfg_dict["prognostic_tke"] = true
            end
            cfg = CA.AtmosConfig(cfg_dict; job_id = "graupel_vel_test")
            sim = CA.get_simulation(cfg)
            Y = sim.integrator.u
            p = sim.integrator.p
            ᶜz = Fields.coordinate_field(Y.c).z
            @. Y.c.ρq_sno = Y.c.ρ * FT(2.0e-3)
            @. Y.c.ρq_tot = max(Y.c.ρq_tot, Y.c.ρq_sno + Y.c.ρ * FT(1e-3))
            # Temperature profile spanning 280 K at bottom to 210 K at top
            @. p.precomputed.ᶜT = FT(280) - FT(70) * (ᶜz / FT(18000))
            if turbconv
                @. Y.c.sgsʲs.:(1).ρa = FT(0.05) * Y.c.ρ
                @. Y.c.sgsʲs.:(1).q_sno = FT(3.0e-3)
                @. Y.c.sgsʲs.:(1).q_tot =
                    max(Y.c.sgsʲs.:(1).q_tot, FT(4.0e-3))
                @. p.precomputed.ᶜT⁰ = p.precomputed.ᶜT
                @. p.precomputed.ᶜTʲs.:(1) = p.precomputed.ᶜT + FT(2)
                @. p.precomputed.ᶜρʲs.:(1) = Y.c.ρ
            end
            if β_sno > 0
                @. p.precomputed.ᶜprecip_frac = FT(0.2)
            end
            return Y, p
        end
    end

    _alloc_set_vel(Y, p) = @allocated CA.set_precipitation_velocities!(
        Y, p, p.atmos.microphysics_model, p.atmos.turbconv_model,
    )

    for FT in (Float32, Float64), turbconv in (false, true), β_sno in (0.0, 0.8)
        Y0, p0 = build_1m_state(FT; turbconv, α_g = 0.0, β_sno)
        Y1, p1 = build_1m_state(FT; turbconv, α_g = 1.0, β_sno)
        # Warm up both paths
        CA.set_precipitation_velocities!(
            Y0, p0, p0.atmos.microphysics_model, p0.atmos.turbconv_model,
        )
        CA.set_precipitation_velocities!(
            Y1, p1, p1.atmos.microphysics_model, p1.atmos.turbconv_model,
        )

        # Save baseline and verify 0-ULP repeatability + 0 B allocations
        w_sno_0 = copy(parent(p0.precomputed.ᶜwₛ))
        alloc0 = _alloc_set_vel(Y0, p0)
        alloc1 = _alloc_set_vel(Y1, p1)
        @test parent(p0.precomputed.ᶜwₛ) == w_sno_0
        @test alloc0 == 0
        @test alloc1 == 0

        # Active blend increases snow speed at warm levels and leaves cold top
        # (T <= 223.16 K) 0-ULP identical
        T_vec = vec(parent(turbconv ? p1.precomputed.ᶜT⁰ : p1.precomputed.ᶜT))
        w0_vec = vec(parent(p0.precomputed.ᶜwₛ))
        w1_vec = vec(parent(p1.precomputed.ᶜwₛ))
        warm_idx = findall(>(FT(250)), T_vec)
        cold_idx = findall(<=(FT(220)), T_vec)
        @test !isempty(warm_idx)
        @test !isempty(cold_idx)
        @test all(w1_vec[i] > w0_vec[i] for i in warm_idx)
        if !turbconv
            @test all(w1_vec[i] === w0_vec[i] for i in cold_idx)
        else
            Tup_vec = vec(parent(p1.precomputed.ᶜTʲs.:(1)))
            w0_up = vec(parent(p0.precomputed.ᶜwₛʲs.:(1)))
            w1_up = vec(parent(p1.precomputed.ᶜwₛʲs.:(1)))
            cold_up = findall(<=(FT(223.16)), Tup_vec)
            @test all(w1_up[i] > w0_up[i] for i in warm_idx)
            @test all(w1_up[i] === w0_up[i] for i in cold_up)
            cold_both = intersect(cold_idx, cold_up)
            @test all(w1_vec[i] === w0_vec[i] for i in cold_both)
        end
    end
end

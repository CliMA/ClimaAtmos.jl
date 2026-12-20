using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaParams as CP
import ClimaTimeSteppers as CTS

@testset "EDMFX hydrometeor detrainment shedding" begin
    @testset "Parameters and validation" begin
        p0 = CA.TurbulenceConvectionParameters(Float32)
        @test CAP.edmf_condensate_detr_coeff(p0) === 0.0f0
        @test CAP.edmf_precip_detr_coeff(p0) === 0.0f0

        p1 = CA.TurbulenceConvectionParameters(
            Float32,
            (; edmf_condensate_detr_coeff = 0.5f0, edmf_precip_detr_coeff = 0.5f0),
        )
        if CP.CLIMA_PARAMS_MODE == "bits"
            @test typeof(p0) === typeof(p1)
        else
            @test Base.issingletontype(typeof(p0))
            @test Base.issingletontype(typeof(p1))
        end
        @test CAP.edmf_condensate_detr_coeff(p1) === 0.5f0
        @test CAP.edmf_precip_detr_coeff(p1) === 0.5f0

        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            Float32,
            (; edmf_condensate_detr_coeff = -0.1f0),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            Float32,
            (; edmf_precip_detr_coeff = -0.1f0),
        )
    end

    function _make_col_sim(toml_path)
        cfg_dict = Dict(
            "config" => "column",
            "initial_condition" => "MPACE",
            "surface_setup" => "MPACE",
            "microphysics_model" => "1M",
            "snow_deposition_sublimation" => "DepositionAndSublimation",
            "cloud_ice_terminal_velocity" => "Chen2022",
            "rain_terminal_velocity" => "Chen2022",
            "snow_terminal_velocity" => "Chen2022",
            "turbconv" => "prognostic_edmfx",
            "edmfx_entr_model" => "Generalized",
            "edmfx_detr_model" => "Generalized",
            "edmfx_sgs_mass_flux" => true,
            "edmfx_sgs_diffusive_flux" => true,
            "edmfx_nh_pressure" => true,
            "edmfx_filter" => true,
            "prognostic_tke" => true,
            "use_sgs_quadrature" => true,
            "sgs_distribution" => "gaussian",
            "quadrature_order" => 3,
            "FLOAT_TYPE" => "Float32",
            "z_elem" => 30,
            "z_max" => 10000.0,
            "z_stretch" => false,
            "dt" => "120secs",
            "t_end" => "240secs",
            "output_dir" => mktempdir(),
            "output_default_diagnostics" => false,
        )
        isnothing(toml_path) || (cfg_dict["toml"] = [toml_path])
        return CA.get_simulation(CA.AtmosConfig(cfg_dict))
    end

    @testset "0-ULP default parity, shedding sweep, and conservation" begin
        sim_def = _make_col_sim(nothing)
        mktemp() do toml_path, io
            write(
                io,
                """
                [edmf_condensate_detr_coeff]
                value = 0.0
                type = "float"
                [edmf_precip_detr_coeff]
                value = 0.0
                type = "float"
                """,
            )
            flush(io)
            sim_zero = _make_col_sim(toml_path)
            CTS.step!(sim_def.integrator)
            CTS.step!(sim_zero.integrator)
            @test Array(parent(sim_def.integrator.u.c)) ==
                  Array(parent(sim_zero.integrator.u.c))
            @test Array(parent(sim_def.integrator.u.f)) ==
                  Array(parent(sim_zero.integrator.u.f))
        end

        mktemp() do toml_path, io
            write(
                io,
                """
                [edmf_condensate_detr_coeff]
                value = 0.5
                type = "float"
                [edmf_precip_detr_coeff]
                value = 0.5
                type = "float"
                """,
            )
            flush(io)
            sim_s = _make_col_sim(toml_path)
            CTS.step!(sim_s.integrator)
            @test all(isfinite, Array(parent(sim_s.integrator.u.c.sgsʲs.:(1).q_tot)))
            @test all(isfinite, Array(parent(sim_s.integrator.u.c.sgsʲs.:(1).mse)))

            # Verify active shedding step reduces excess updraft condensate
            # while conserving grid-mean density, water, and energy identically.
            Y_on = deepcopy(sim_s.integrator.u)
            p_on = sim_s.integrator.p
            t = sim_s.integrator.t
            Δt = 60.0f0
            @. Y_on.c.sgsʲs.:(1).ρa = max(Y_on.c.sgsʲs.:(1).ρa, 0.05f0 * Y_on.c.ρ)
            @. Y_on.c.sgsʲs.:(1).q_lcl += 5.0f-4
            @. Y_on.c.sgsʲs.:(1).q_icl += 3.0f-4
            @. Y_on.c.sgsʲs.:(1).q_rai += 4.0f-4
            @. Y_on.c.sgsʲs.:(1).q_sno += 2.0f-4
            @. Y_on.c.sgsʲs.:(1).q_tot += 1.4f-3
            @. Y_on.c.ρq_lcl += Y_on.c.sgsʲs.:(1).ρa * 5.0f-4
            @. Y_on.c.ρq_icl += Y_on.c.sgsʲs.:(1).ρa * 3.0f-4
            @. Y_on.c.ρq_rai += Y_on.c.sgsʲs.:(1).ρa * 4.0f-4
            @. Y_on.c.ρq_sno += Y_on.c.sgsʲs.:(1).ρa * 2.0f-4
            @. Y_on.c.ρq_tot += Y_on.c.sgsʲs.:(1).ρa * 1.4f-3
            Y_off = deepcopy(Y_on)
            p_off = sim_def.integrator.p
            CA.set_precomputed_quantities!(Y_on, p_on, t)
            CA.set_precomputed_quantities!(Y_off, p_off, t)
            # Make updraft negatively buoyant relative to grid mean so c_detr > 0 everywhere active
            @. p_on.precomputed.ᶜρʲs.:(1) = 1.01f0 * Y_on.c.ρ
            @. p_on.precomputed.ᶜρ_diffʲs.:(1) =
                (p_on.precomputed.ᶜρʲs.:(1) - Y_on.c.ρ) / p_on.precomputed.ᶜρʲs.:(1)
            @. p_off.precomputed.ᶜρʲs.:(1) = 1.01f0 * Y_off.c.ρ
            @. p_off.precomputed.ᶜρ_diffʲs.:(1) =
                (p_off.precomputed.ᶜρʲs.:(1) - Y_off.c.ρ) / p_off.precomputed.ᶜρʲs.:(1)

            CA.step_edmf_and_env_turbulence!(Y_on, p_on, t, Δt)
            CA.step_edmf_and_env_turbulence!(Y_off, p_off, t, Δt)

            @test Array(parent(Y_on.c.ρ)) == Array(parent(Y_off.c.ρ))
            @test Array(parent(Y_on.c.ρq_tot)) == Array(parent(Y_off.c.ρq_tot))
            @test Array(parent(Y_on.c.ρe_tot)) == Array(parent(Y_off.c.ρe_tot))
            @test Array(parent(Y_on.c.ρq_lcl)) == Array(parent(Y_off.c.ρq_lcl))
            @test sum(Array(parent(Y_on.c.sgsʲs.:(1).q_lcl))) <
                  sum(Array(parent(Y_off.c.sgsʲs.:(1).q_lcl)))
            @test sum(Array(parent(Y_on.c.sgsʲs.:(1).q_icl))) <
                  sum(Array(parent(Y_off.c.sgsʲs.:(1).q_icl)))
            @test sum(Array(parent(Y_on.c.sgsʲs.:(1).q_rai))) <
                  sum(Array(parent(Y_off.c.sgsʲs.:(1).q_rai)))
            @test sum(Array(parent(Y_on.c.sgsʲs.:(1).q_sno))) <
                  sum(Array(parent(Y_off.c.sgsʲs.:(1).q_sno)))
        end
    end
end

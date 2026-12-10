using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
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
        @test typeof(p0) === typeof(p1)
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

            Y = deepcopy(sim_s.integrator.u)
            p = sim_s.integrator.p
            t = sim_s.integrator.t
            @. Y.c.sgsʲs.:(1).q_lcl += 5.0f-4
            @. Y.c.sgsʲs.:(1).q_tot += 5.0f-4
            @. Y.c.ρq_lcl += Y.c.sgsʲs.:(1).ρa * 5.0f-4
            @. Y.c.ρq_tot += Y.c.sgsʲs.:(1).ρa * 5.0f-4
            CA.set_precomputed_quantities!(Y, p, t)
            Yₜ = zero(Y)
            CA.edmfx_entr_detr_tendency!(Yₜ, Y, p, t, p.atmos.turbconv_model)
            @test all(iszero, Array(parent(Yₜ.c.ρ)))
            @test all(iszero, Array(parent(Yₜ.c.ρq_tot)))
            @test all(iszero, Array(parent(Yₜ.c.ρe_tot)))
            @test all(iszero, Array(parent(Yₜ.c.ρq_lcl)))
        end
    end
end

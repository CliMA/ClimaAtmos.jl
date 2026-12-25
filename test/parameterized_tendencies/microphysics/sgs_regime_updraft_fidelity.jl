using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore: Fields
import ClimaParams as CP
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP

@testset "Regime-selective updraft variance fidelity (Float32/Float64, Val(InvBlend), allocs)" begin
    for FT in (Float32, Float64)
        sq = CA.SGSQuadratureParameters(CP.create_toml_dict(FT))
        @test CAP.sgs_fidelity_updraft_coeff_stratiform(sq) == FT(-1)
        @test CAP.sgs_fidelity_updraft_share_ref(sq) == FT(0.6)
        @test CAP.sgs_fidelity_updraft_warm_ramp_start(sq) == FT(248.15)
        @test CAP.sgs_fidelity_updraft_warm_ramp_end(sq) == FT(258.15)
        @test CAP.sgs_fidelity_updraft_inv_blend(sq) == one(FT)

        c_u_conv = FT(2.5)
        c_u_strat = FT(0.5)
        φ_ref = FT(0.6)
        a = FT(0.1)
        aq = FT(1e-4)
        q_c_mid = aq * (inv(φ_ref / FT(2)) - one(FT)) / (one(FT) - a)

        # @inferred and exact Val(InvBlend) 0 (linear) vs 1 (harmonic)
        c_lin = @inferred CA._updraft_fidelity_coeff(
            c_u_conv, c_u_strat, φ_ref, aq, a, q_c_mid, FT(290),
            FT(248.15), FT(258.15), Val(false),
        )
        c_inv = @inferred CA._updraft_fidelity_coeff(
            c_u_conv, c_u_strat, φ_ref, aq, a, q_c_mid, FT(290),
            FT(248.15), FT(258.15), Val(true),
        )
        @test c_lin ≈ (c_u_conv + c_u_strat) / FT(2) rtol = 100 * eps(FT)
        @test c_inv ≈ inv((inv(c_u_conv) + inv(c_u_strat)) / FT(2)) rtol =
            100 * eps(FT)
        @test c_inv < c_lin

        # Cold & convective limits return c_u_conv bitwise
        @test CA._updraft_fidelity_coeff(
            c_u_conv, c_u_strat, φ_ref, aq, a, q_c_mid, FT(240),
            FT(248.15), FT(258.15), Val(true),
        ) === c_u_conv
        @test CA._updraft_fidelity_coeff(
            c_u_conv, c_u_strat, φ_ref, aq, a, zero(FT), FT(290),
            FT(248.15), FT(258.15), Val(true),
        ) === c_u_conv

        # Zero-allocation sentinel (warmed up)
        alloc_lin = let f = CA._updraft_fidelity_coeff
            f(
                c_u_conv,
                c_u_strat,
                φ_ref,
                aq,
                a,
                q_c_mid,
                FT(290),
                FT(248.15),
                FT(258.15),
                Val(false),
            )
            @allocated f(
                c_u_conv,
                c_u_strat,
                φ_ref,
                aq,
                a,
                q_c_mid,
                FT(290),
                FT(248.15),
                FT(258.15),
                Val(false),
            )
        end
        alloc_inv = let f = CA._updraft_fidelity_coeff
            f(
                c_u_conv,
                c_u_strat,
                φ_ref,
                aq,
                a,
                q_c_mid,
                FT(290),
                FT(248.15),
                FT(258.15),
                Val(true),
            )
            @allocated f(
                c_u_conv,
                c_u_strat,
                φ_ref,
                aq,
                a,
                q_c_mid,
                FT(290),
                FT(248.15),
                FT(258.15),
                Val(true),
            )
        end
        @test alloc_lin == 0
        @test alloc_inv == 0
    end
end

@testset "Regime-selective updraft variance fidelity (active 3D sphere execution)" begin
    FT = Float32
    function run_sphere(c_u_strat::Real, inv_blend::Real)
        tpath = tempname() * ".toml"
        open(tpath, "w") do io
            println(io, "[sgs_fidelity_updraft_coeff_stratiform]")
            println(io, "type = \"float\"")
            println(io, "value = ", Float64(c_u_strat))
            println(io, "[sgs_fidelity_updraft_inv_blend]")
            println(io, "type = \"float\"")
            println(io, "value = ", Float64(inv_blend))
        end
        cfg = CA.AtmosConfig(
            Dict{String, Any}(
                "job_id" => "regime_updraft_fid_$(c_u_strat)_$(inv_blend)",
                "output_dir" => mktempdir(),
                "output_default_diagnostics" => false,
                "h_elem" => 4,
                "z_elem" => 15,
                "z_max" => 20000.0,
                "z_stretch" => false,
                "dt" => "240secs",
                "t_end" => "240secs",
                "ode_algo" => "ARS343",
                "cloud_model" => "quadrature",
                "microphysics_model" => "1M",
                "turbconv" => "prognostic_edmfx",
                "prognostic_tke" => true,
                "sgs_variance_fidelity_model" => "updraft",
                "rad" => nothing,
                "surface_setup" => "DefaultMoninObukhov",
                "initial_condition" => "MoistBaroclinicWave",
                "detect_restart_file" => false,
                "toml" => [tpath],
                "strict_params" => true,
            ),
        )
        sim = CA.get_simulation(cfg)
        Y = sim.integrator.u
        ᶜz = Fields.coordinate_field(Y.c).z
        @. Y.c.ρq_lcl = Y.c.ρ * ifelse(ᶜz < FT(4500), FT(5e-4), zero(FT))
        @. Y.c.ρq_tot = max(Y.c.ρq_tot, Y.c.ρq_lcl + FT(1e-3) * Y.c.ρ)
        sgs1 = Y.c.sgsʲs.:1
        @. sgs1.ρa = FT(0.06) * Y.c.ρ
        @. sgs1.mse = (Y.c.ρe_tot / Y.c.ρ) + FT(1500)
        @. sgs1.q_tot = Y.c.ρq_tot / Y.c.ρ
        @. sgs1.q_lcl = Y.c.ρq_lcl / Y.c.ρ
        CA.set_precomputed_quantities!(Y, sim.integrator.p, sim.integrator.t)
        return copy(Array(parent(sim.integrator.p.precomputed.ᶜα)))
    end

    α_off = run_sphere(-1.0, 1.0)
    α_inv = run_sphere(0.05, 1.0)
    α_lin = run_sphere(0.05, 0.0)
    @test all(isfinite, α_inv)
    @test all(isfinite, α_lin)
    @test maximum(abs.(α_inv .- α_off)) > FT(1e-3)
    @test maximum(abs.(α_lin .- α_off)) > FT(1e-3)
    @test maximum(abs.(α_inv .- α_lin)) > FT(1e-3)
end

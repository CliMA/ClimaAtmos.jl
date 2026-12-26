using Test
import ClimaAtmos as CA
import ClimaAtmos.Diagnostics as CAD
import ClimaComms

@testset "fneq (env_detrained_condensate_fraction) limits and types" begin
    for FT in (Float32, Float64)
        # Zero condensate -> 0
        f0 = @inferred CA.env_detrained_condensate_fraction(
            zero(FT), zero(FT), FT(1e-3), FT(0),
        )
        @test f0 isa FT
        @test f0 === zero(FT)

        # Equilibrium stratiform at λ_eq = 0: q_c_eq = σ_S / sqrt(2π) -> f_neq ≈ 0
        σ_S = FT(1e-3)
        q_c_eq = σ_S / sqrt(FT(2) * FT(π))
        f_eq = @inferred CA.env_detrained_condensate_fraction(
            q_c_eq, zero(FT), σ_S, zero(FT),
        )
        @test f_eq isa FT
        @test abs(f_eq) <= FT(1e-5)

        # Below equilibrium condensate (q_c < q_c_eq) clamps to 0
        f_sub = @inferred CA.env_detrained_condensate_fraction(
            FT(0.5) * q_c_eq, zero(FT), σ_S, zero(FT),
        )
        @test f_sub === zero(FT)

        # Strongly subsaturated detrainment (λ_eq = -10, q_c > 0) -> f_neq ≈ 1
        f_detr = @inferred CA.env_detrained_condensate_fraction(
            FT(1e-4), FT(2e-4), σ_S, FT(-10),
        )
        @test f_detr isa FT
        @test isapprox(f_detr, one(FT); atol = FT(1e-5))

        # Mixed excess condensate lies strictly in (0, 1)
        f_mid = @inferred CA.env_detrained_condensate_fraction(
            FT(2) * q_c_eq, zero(FT), σ_S, zero(FT),
        )
        @test isapprox(f_mid, FT(0.5); rtol = FT(1e-4))
    end
end

@testset "Diagnostic registry and active 3D values for fneq and detr_q_*" begin
    for short_name in (
        "fneq",
        "detr_q_tot",
        "detr_q_lcl",
        "detr_q_icl",
        "detr_q_rai",
        "detr_q_sno",
    )
        @test haskey(CAD.ALL_DIAGNOSTICS, short_name)
    end
    @test CAD.ALL_DIAGNOSTICS["fneq"].units == "1"
    for short_name in (
        "detr_q_tot", "detr_q_lcl", "detr_q_icl", "detr_q_rai", "detr_q_sno",
    )
        @test CAD.ALL_DIAGNOSTICS[short_name].units == "kg kg^-1 s^-1"
    end

    # Active-path value verification on a 1M + PrognosticEDMFX column
    cfg = CA.AtmosConfig(
        Dict{String, Any}(
            "job_id" => "fneq_detr_val_test",
            "output_dir" => mktempdir(),
            "output_default_diagnostics" => false,
            "config" => "column",
            "z_elem" => 10,
            "z_max" => 10000.0,
            "z_stretch" => false,
            "dt" => "60secs",
            "t_end" => "60secs",
            "cloud_model" => "quadrature",
            "microphysics_model" => "1M",
            "turbconv" => "prognostic_edmfx",
            "edmfx_entr_model" => "Generalized",
            "edmfx_detr_model" => "Generalized",
            "edmfx_nh_pressure" => true,
            "edmfx_sgs_mass_flux" => true,
            "edmfx_sgs_diffusive_flux" => true,
            "prognostic_tke" => true,
            "rad" => nothing,
        );
        comms_ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded()),
    )
    sim = CA.get_simulation(cfg)
    Y, p, t = sim.integrator.u, sim.integrator.p, sim.integrator.t

    # Seed nonzero updraft mass, moisture, condensates, and vertical velocity
    sgs1 = Y.c.sgsʲs.:1
    @. sgs1.ρa = 0.05f0 * Y.c.ρ
    @. sgs1.q_tot = 1.2f-2
    @. sgs1.q_lcl = 1.5f-3
    @. sgs1.q_icl = 4.0f-4
    @. sgs1.q_rai = 2.0f-4
    @. sgs1.q_sno = 1.0f-4
    @. (Y.f.sgsʲs.:1).u₃.components.data.:1 = 2.0f0
    CA.set_precomputed_quantities!(Y, p, t)

    # Verify fneq evaluates finitely in [0, 1]
    fneq_vals = Array(parent(copy(CAD.ALL_DIAGNOSTICS["fneq"].compute(Y, p, t))))
    @test all(isfinite, fneq_vals)
    @test all(x -> 0.0f0 <= x <= 1.0f0, fneq_vals)

    # Verify detr_q_* match (ρa¹ * detr¹ * q¹) / ρ analytically with nonzero values
    ρ_arr = Array(parent(Y.c.ρ))
    ρa_arr = Array(parent(sgs1.ρa))
    detr_arr = Array(parent(copy(CAD.ALL_DIAGNOSTICS["detr"].compute(Y, p, t))))
    @test maximum(abs, detr_arr) > 0.0f0

    for (short_name, q_expected) in (
        ("detr_q_tot", 1.2f-2),
        ("detr_q_lcl", 1.5f-3),
        ("detr_q_icl", 4.0f-4),
        ("detr_q_rai", 2.0f-4),
        ("detr_q_sno", 1.0f-4),
    )
        got = Array(parent(copy(CAD.ALL_DIAGNOSTICS[short_name].compute(Y, p, t))))
        expected = (ρa_arr .* detr_arr .* q_expected) ./ ρ_arr
        @test all(isfinite, got)
        @test maximum(abs, got) > 0.0f0
        @test isapprox(got, expected; rtol = 1.0f-5, atol = 1.0f-12)
    end
end

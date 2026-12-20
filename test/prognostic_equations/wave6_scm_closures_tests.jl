# Unit, 0-ULP default-off, fused-vs-nonfused consistency, parameter-validation,
# and 0-B CPU allocation tests for Phase-13 Wave-6 Tier-S0 closures:
#   - Lead A: deep-convection-confined surface mass-flux cap `α_eff(G_deep)`
#   - Lead B1: `f_h`-free stability-gated `f_neq` relaxation
#     (`_sgs_inv_noneq_relax`)
#   - Lead B2: additive paired shallow cloud-layer entrainment + detrainment
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: Fields, Operators
import ClimaParams as CP
import Thermodynamics as TD

@testset "Wave-6 Tier-S0 closures (Lead A, Lead B1, Lead B2)" begin
    @testset "Parameter defaults & ArgumentError validation ($FT)" for FT in
                                                                       (Float32, Float64)
        td = CA.create_toml_dict(FT)
        tcp0 = CA.TurbulenceConvectionParameters(td)
        sqp0 = CA.SGSQuadratureParameters(td)

        # Lead A defaults
        @test CAP.edmf_sfc_mass_flux_cap_fraction_deep(tcp0) === zero(FT)
        @test CAP.edmf_sfc_cap_deep_cwv_min(tcp0) === FT(48)
        @test CAP.edmf_sfc_cap_deep_cwv_width(tcp0) === FT(8)
        @test CAP.edmf_sfc_cap_deep_lwp_min(tcp0) === FT(0.140)
        @test CAP.edmf_sfc_cap_deep_lwp_width(tcp0) === FT(0.080)

        # Lead B1 defaults
        @test CAP.sgs_fidelity_inv_noneq_relax(sqp0) === zero(FT)
        @test CAP.sgs_fidelity_inv_noneq_lts_min(sqp0) === FT(0.060)
        @test CAP.sgs_fidelity_inv_noneq_lts_width(sqp0) === FT(0.020)

        # Lead B2 defaults
        @test CAP.edmf_shallow_entr_coeff(tcp0) === zero(FT)
        @test CAP.edmf_shallow_detr_ratio(tcp0) === zero(FT)

        # Lead A invalid bounds
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; edmf_sfc_mass_flux_cap_fraction_deep = FT(-0.1)),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; edmf_sfc_mass_flux_cap_fraction_deep = FT(0.9)),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; edmf_sfc_mass_flux_cap_fraction_deep = FT(NaN)),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td,
            (;
                edmf_sfc_mass_flux_cap_fraction_deep = FT(0.30),
                edmf_sfc_cap_deep_cwv_width = zero(FT),
            ),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td,
            (;
                edmf_sfc_mass_flux_cap_fraction_deep = FT(0.30),
                edmf_sfc_cap_deep_lwp_width = zero(FT),
            ),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; edmf_sfc_cap_deep_cwv_min = FT(-1)),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; edmf_sfc_cap_deep_lwp_min = FT(-0.01)),
        )

        # Lead B1 invalid bounds
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_inv_noneq_relax = FT(-0.1)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_inv_noneq_relax = FT(1.1)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td,
            (;
                sgs_fidelity_inv_noneq_relax = FT(0.5),
                sgs_fidelity_inv_noneq_lts_width = zero(FT),
            ),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_inv_noneq_lts_min = FT(-0.01)),
        )

        # Lead B2 invalid bounds
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; edmf_shallow_entr_coeff = FT(-1)),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; edmf_shallow_detr_ratio = FT(-0.5)),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; edmf_shallow_entr_coeff = FT(Inf)),
        )

        # Same concrete parameter type across all overrides
        tcp_a = CA.TurbulenceConvectionParameters(
            td, (; edmf_sfc_mass_flux_cap_fraction_deep = FT(0.30)),
        )
        tcp_b2 = CA.TurbulenceConvectionParameters(
            td,
            (; edmf_shallow_entr_coeff = FT(40), edmf_shallow_detr_ratio = FT(2)),
        )
        sqp_b1 = CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_inv_noneq_relax = FT(1)),
        )
        @test isbits(tcp_a)
        @test isbits(tcp_b2)
        @test isbits(sqp_b1)
        if CP.CLIMA_PARAMS_MODE != "type"
            @test typeof(tcp_a) === typeof(tcp0)
            @test typeof(tcp_b2) === typeof(tcp0)
            @test typeof(sqp_b1) === typeof(sqp0)
        end
    end

    @testset "Lead A: edmfx_sfc_cap_deep_gate & edmfx_sfc_mass_flux_source ($FT)" for FT in
                                                                                      (
        Float32,
        Float64,
    )
        td = CA.create_toml_dict(FT)
        tcp0 = CA.TurbulenceConvectionParameters(td)
        tcp_a = CA.TurbulenceConvectionParameters(
            td,
            (;
                sfc_mass_flux_cap_fraction = FT(0.50),
                edmf_sfc_mass_flux_cap_fraction_deep = FT(0.30),
                edmf_sfc_cap_deep_cwv_min = FT(48),
                edmf_sfc_cap_deep_cwv_width = FT(8),
                edmf_sfc_cap_deep_lwp_min = FT(0.140),
                edmf_sfc_cap_deep_lwp_width = FT(0.080),
            ),
        )
        tcp_ungated30 = CA.TurbulenceConvectionParameters(
            td, (; sfc_mass_flux_cap_fraction = FT(0.30)),
        )

        # Exact smoothstep endpoints and midpoint
        @test (@inferred CA.edmfx_sfc_cap_deep_gate(FT(48), FT(0.30), tcp_a)) ===
              zero(FT)
        @test (@inferred CA.edmfx_sfc_cap_deep_gate(FT(60), FT(0.140), tcp_a)) ===
              zero(FT)
        @test (@inferred CA.edmfx_sfc_cap_deep_gate(FT(52), FT(0.180), tcp_a)) ≈
              FT(0.25)
        @test (@inferred CA.edmfx_sfc_cap_deep_gate(FT(56), FT(0.220), tcp_a)) ===
              one(FT)
        @test (@inferred CA.edmfx_sfc_cap_deep_gate(FT(70), FT(0.500), tcp_a)) ===
              one(FT)

        # Flux-cap-limited state where F_max_mse < F_pre so α sets F_sfc
        args = (
            FT(5e-3),   # bf
            FT(1.15),   # ρʲ
            FT(0.02),   # ρaʲ
            FT(0.35),   # ustar
            FT(20.0),   # dz_int
            FT(3.31e5), # mse_b
            FT(0.017),  # qt_b
            FT(3.30e5), # mse_env
            FT(0.015),  # qt_env
            FT(100.0),  # ρ_flux_h_tot
            FT(1e-4),   # ρ_flux_q_tot
        )
        f_base = CA.edmfx_sfc_mass_flux_source(args..., tcp0)
        f_off_g1 = CA.edmfx_sfc_mass_flux_source(args..., tcp0, one(FT))
        @test f_off_g1 === f_base # 0-ULP when α_deep == 0

        tcp_base50 = CA.TurbulenceConvectionParameters(
            td, (; sfc_mass_flux_cap_fraction = FT(0.50)),
        )
        f_50 = CA.edmfx_sfc_mass_flux_source(args..., tcp_base50)
        f_30 = CA.edmfx_sfc_mass_flux_source(args..., tcp_ungated30)
        @test f_30 < f_50 # Confirm flux-cap branch is binding

        # 0-ULP when G_deep == 0; exact match to α=0.30 when G_deep == 1
        @test CA.edmfx_sfc_mass_flux_source(args..., tcp_a, zero(FT)) ===
              f_50
        @test CA.edmfx_sfc_mass_flux_source(args..., tcp_a, one(FT)) ≈
              f_30 rtol = eps(FT) * 4
        f_mid = CA.edmfx_sfc_mass_flux_source(args..., tcp_a, FT(0.5))
        @test f_30 < f_mid < f_50
    end

    @testset "Lead B1: _sgs_inv_noneq_relax ($FT)" for FT in (Float32, Float64)
        f0 = FT(0.25)
        @test (@inferred CA._sgs_inv_noneq_relax(f0, zero(FT), one(FT), one(FT))) ===
              f0
        @test (@inferred CA._sgs_inv_noneq_relax(f0, one(FT), zero(FT), one(FT))) ===
              f0
        @test (@inferred CA._sgs_inv_noneq_relax(f0, one(FT), one(FT), zero(FT))) ===
              f0
        @test (@inferred CA._sgs_inv_noneq_relax(f0, one(FT), one(FT), one(FT))) ===
              one(FT)
        @test (@inferred CA._sgs_inv_noneq_relax(f0, FT(0.5), FT(0.5), FT(1.0))) ≈
              FT(0.25 + 0.25 * 0.75)
        @test (@inferred CA._sgs_inv_noneq_relax(one(FT), one(FT), one(FT), one(FT))) ===
              one(FT)
    end

    @testset "Lead B2: shallow_paired_entr_detr & gp_entr_detr_closures ($FT)" for FT in
                                                                                   (
        Float32,
        Float64,
    )
        td = CA.create_toml_dict(FT)
        thp = TD.Parameters.ThermodynamicsParameters(td)
        tcp0 = CA.TurbulenceConvectionParameters(td)
        tcp_unpaired = CA.TurbulenceConvectionParameters(
            td, (; edmf_shallow_entr_coeff = FT(40), edmf_shallow_detr_ratio = zero(FT)),
        )
        tcp_paired = CA.TurbulenceConvectionParameters(
            td, (; edmf_shallow_entr_coeff = FT(40), edmf_shallow_detr_ratio = FT(2.0)),
        )

        # Band limits & humidity sign guard
        @test (@inferred CA.shallow_paired_entr_detr(
            FT(0.15), FT(8400), FT(0.05), FT(1.0), FT(0.6), FT(2.0), zero(FT),
            zero(FT), FT(2.0), tcp0,
        )) === (zero(FT), zero(FT))
        # Sub-cloud Π₅ = 0.0559 <= 0.06 -> exact 0
        @test CA.shallow_paired_entr_detr(
            FT(0.0559), FT(8400), FT(0.05), FT(1.0), FT(0.6), FT(2.0), zero(FT),
            FT(40), FT(2.0), tcp_paired,
        ) === (zero(FT), zero(FT))
        # Above shallow band Π₅ = 0.42 -> exact 0
        @test CA.shallow_paired_entr_detr(
            FT(0.42), FT(8400), FT(0.05), FT(1.0), FT(0.6), FT(2.0), zero(FT),
            FT(40), FT(2.0), tcp_paired,
        ) === (zero(FT), zero(FT))
        # Overcast RF02 (RHʲ <= RH⁰) -> exact 0
        @test CA.shallow_paired_entr_detr(
            FT(0.15), FT(8400), FT(0.05), FT(0.999), FT(0.9995), FT(1.5), zero(FT),
            FT(40), FT(2.0), tcp_paired,
        ) === (zero(FT), zero(FT))

        # Interior Π₅ = 0.18 (G_sh == 1): exact ratio δ_sh/(ε_sh*|w|) == γ_sh
        ε_sh, δ_sh = CA.shallow_paired_entr_detr(
            FT(0.18), FT(8400), FT(0.05), FT(1.0), FT(0.7), FT(2.5), FT(0.5),
            FT(40), FT(2.0), tcp_paired,
        )
        @test ε_sh > zero(FT)
        @test δ_sh ≈ FT(2.0) * ε_sh * FT(2.0)

        # Full gp_entr_detr_closures: additive after exp(u_entr), 0-ULP off
        if isdefined(CA, :GPInvZEntrainment)
            em = CA.GPInvZEntrainment()
            dm = CA.GPBuoyancyDetrainment()
            # Test Π₅ ≈ 0.05 (sub-cloud), 0.18 (in band), and 0.50 (above)
            ρ_c = FT(1.05)
            p_c = FT(8.8e4)
            ref_H = p_c / (ρ_c * TD.Parameters.grav(thp))
            for (pi5_t, expect_active) in
                ((FT(0.05), false), (FT(0.18), true), (FT(0.50), false))
                z_c = pi5_t * ref_H
                args = (
                    thp, z_c, zero(FT), p_c, ρ_c, FT(0.05), FT(2.0), FT(1.0),
                    FT(0.01), zero(FT), FT(0.65), zero(FT), FT(0.5), FT(1e-3), FT(0.015),
                    em, dm,
                )
                e0, db0, dn0 = CA.gp_entr_detr_closures(args[1], tcp0, args[2:end]...)
                eu, dbu, dnu = CA.gp_entr_detr_closures(args[1], tcp_unpaired, args[2:end]...)
                ep, dbp, dnp = CA.gp_entr_detr_closures(args[1], tcp_paired, args[2:end]...)
                @test dbu === db0 && dbp === db0
                if !expect_active
                    @test eu === e0 && ep === e0
                    @test dnu === dn0 && dnp === dn0
                else
                    @test eu > e0 && ep === eu
                    @test dnu === dn0
                    @test dnp > dn0
                    @test (dnp - dn0) ≈ FT(2.0) * (ep - e0) * FT(2.0) rtol = FT(1e-5)
                end
            end
        end
    end

    @testset "Active 1D SCM: 0-ULP, wiring, fused/nonfused parity, 0-B allocs" begin
        ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        base_d = CA.strip_help_messages(
            CA.load_yaml_file(
                joinpath(
                    pkgdir(CA),
                    "config/model_configs/prognostic_edmfx_bomex_column.yml",
                ),
            ),
        )
        function make_sim(ov_params::Dict{String, Any}; t_end = "360secs")
            rdir = mktempdir(; prefix = "w6_test_")
            tp = joinpath(rdir, "ov.toml")
            open(tp, "w") do io
                for (k, v) in ov_params
                    tstr = v isa Bool ? "bool" : "float"
                    println(io, "[$k]\nvalue = $(v)\ntype = \"$tstr\"\n")
                end
            end
            over = Dict{String, Any}(
                "FLOAT_TYPE" => "Float32",
                "output_dir" => rdir,
                "output_dir_style" => "RemovePreexisting",
                "log_progress" => false,
                "reproducibility_test" => false,
                "output_default_diagnostics" => false,
                "debug_tendency_diagnostics" => false,
                "dt_save_state_to_disk" => "Inf",
                "dt" => "180secs",
                "dt_physics_substep" => "90secs",
                "dt_microphysics_substep" => "180secs",
                "t_end" => t_end,
                "ode_algo" => "ARS343",
                "column_water_repair" => true,
                "column_physics_splitting" => "strang",
                "edmfx_entr_model" => isdefined(CA, :GPInvZEntrainment) ? "GPInvZ" : "Generalized",
                "edmfx_detr_model" => isdefined(CA, :GPBuoyancyDetrainment) ? "GPBuoyancy" : "Generalized",
                "edmfx_upwinding" => "first_order",
                "grid_mean_upwinding" => "vanleer_limiter",
                "cloud_model" => "quadrature",
                "sgs_distribution" => "gaussian",
                "sgs_variance_curvature" => false,
                "sgs_variance_fidelity_model" => "updraft",
                "tq_correlation_model" => "diagnosed",
                "edmfx_updraft_picard_rounds" => 4,
                "strict_params" => true,
                "toml" => isempty(ov_params) ? String[] : [tp],
            )
            sim = CA.get_simulation(CA.AtmosConfig([base_d, over]; comms_ctx = ctx))
            return sim, rdir
        end

        @noinline function _alloc_sfc!(Y, p)
            CA.set_edmfx_surface_conditions!(Y, p)
            return @allocated CA.set_edmfx_surface_conditions!(Y, p)
        end
        @noinline function _alloc_cov!(Y, p)
            CA.set_covariance_cache_and_cloud_fraction!(Y, p)
            return @allocated CA.set_covariance_cache_and_cloud_fraction!(Y, p)
        end
        @noinline function _alloc_draft!(Y, p)
            CA.set_prognostic_edmf_draft_closures!(Y, p)
            return @allocated CA.set_prognostic_edmf_draft_closures!(Y, p)
        end

        sim0, d0 = make_sim(Dict{String, Any}())
        sim_all, d1 = make_sim(
            Dict{String, Any}(
                "edmf_sfc_mass_flux_cap_fraction_deep" => 0.30,
                "edmf_sfc_cap_deep_cwv_min" => 20.0,
                "edmf_sfc_cap_deep_cwv_width" => 10.0,
                "edmf_sfc_cap_deep_lwp_min" => 0.0,
                "edmf_sfc_cap_deep_lwp_width" => 0.01,
                "sgs_fidelity_inv_noneq_relax" => 1.0,
                "sgs_fidelity_inv_noneq_lts_min" => 0.02,
                "sgs_fidelity_inv_noneq_lts_width" => 0.01,
                "edmf_shallow_entr_coeff" => 40.0,
                "edmf_shallow_detr_ratio" => 2.0,
            ),
        )
        try
            @test typeof(sim_all.integrator.p.params) === typeof(sim0.integrator.p.params)
            @test typeof(sim_all.integrator.p.atmos) === typeof(sim0.integrator.p.atmos)

            # Advance 2 steps so clouds, updrafts, and LWP are active
            CA.solve_atmos!(sim0)
            CA.solve_atmos!(sim_all)
            @test all(isfinite, parent(sim0.integrator.u.c))
            @test all(isfinite, parent(sim_all.integrator.u.c))
            @test all(isfinite, parent(sim_all.integrator.u.f))
            @test parent(sim_all.integrator.u.c) != parent(sim0.integrator.u.c)

            # Verify fused vs non-fused Lead B1 parity on identical state
            Y = deepcopy(sim_all.integrator.u)
            p = sim_all.integrator.p
            thermo_params = CAP.thermodynamics_params(p.params)
            cf_init = copy(Array(parent(p.precomputed.ᶜcloud_fraction)))
            CA.set_covariance_cache_and_cloud_fraction!(Y, p)
            cf_fused = copy(Array(parent(p.precomputed.ᶜcloud_fraction)))
            sig_fused = copy(Array(parent(p.precomputed.ᶜsgs_moments.sigma_S)))

            # Run modular non-fused path from identical initial cloud fraction
            parent(p.precomputed.ᶜcloud_fraction) .= cf_init
            CA.set_buoyancy_gradient_inputs!(Y, p, thermo_params, false)
            env_state = CA.cloud_env_state(Y, p, thermo_params, Val(false))
            c0 = p.scratch.ᶜtemp_scalar_4
            @. c0 = p.precomputed.ᶜcloud_fraction
            CA._picard_step!(Y, p, thermo_params, env_state, c0, Val(true), Val(false))
            CA._picard_step!(Y, p, thermo_params, env_state, c0, Val(true), Val(true))
            CA.set_covariance_cache!(Y, p, thermo_params; env_state)
            CA.set_sgs_moments_and_cloud_fraction!(Y, p, env_state)
            cf_nonfused = copy(Array(parent(p.precomputed.ᶜcloud_fraction)))
            sig_nonfused = copy(Array(parent(p.precomputed.ᶜsgs_moments.sigma_S)))
            @test cf_fused ≈ cf_nonfused rtol = 1.0f-5 atol = 1.0f-5
            @test sig_fused ≈ sig_nonfused rtol = 1.0f-5 atol = 1.0f-6

            # 0-B CPU allocation sentinels (under default --check-bounds=auto)
            if Base.JLOptions().check_bounds != 1
                @test _alloc_sfc!(sim0.integrator.u, sim0.integrator.p) == 0
                @test _alloc_sfc!(Y, p) == 0
                @test _alloc_cov!(Y, p) == 0
                @test _alloc_draft!(Y, p) == 0
            end
        finally
            rm(d0; force = true, recursive = true)
            rm(d1; force = true, recursive = true)
        end
    end
end

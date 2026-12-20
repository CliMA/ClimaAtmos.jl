using Test
import SHA
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: Fields, Geometry, Spaces
import ClimaParams as CP
import Thermodynamics as TD

function _sc_test_sim(
    ::Type{FT};
    config::String = "column",
    h_elem::Int = 2,
    z_elem::Int = 16,
    initial_condition::String = "DYCOMS_RF02",
    z_max::Float64 = initial_condition == "TRMM_LBA" ? 16000.0 : 6000.0,
    cloud_model::String = "quadrature",
    noneq_gate::Bool = true,
    c_h = FT(0),
    lts_min = FT(0.045),
    lts_width = FT(0.025),
    updraft_horiz_gate::Bool = false,
    horiz_stratiform_weight::Bool = true,
    c_neq = FT(0),
    c_inv = FT(0),
    sharp_ref = FT(4),
    fidelity_model::String = "updraft",
) where {FT}
    toml_overrides = Dict{String, Any}(
        "sgs_fidelity_updraft_noneq_gate" => noneq_gate,
        "sgs_fidelity_horiz_atten" => Float64(c_h),
        "sgs_fidelity_horiz_lts_min" => Float64(lts_min),
        "sgs_fidelity_horiz_lts_width" => Float64(lts_width),
        "sgs_fidelity_horiz_updraft_gate" => updraft_horiz_gate,
        "sgs_fidelity_horiz_stratiform_weight" => horiz_stratiform_weight,
        "sgs_fidelity_horiz_noneq_relax" => Float64(c_neq),
        "mixing_length_inversion_pr_boost" => Float64(c_inv),
        "mixing_length_inversion_sharp_ref" => Float64(sharp_ref),
    )
    toml_path = tempname() * ".toml"
    open(toml_path, "w") do io
        for (k, v) in sort!(collect(toml_overrides); by = first)
            println(io, "[$k]")
            println(io, "value = ", v)
            println(io, "type = \"", v isa Bool ? "bool" : "float", "\"")
        end
    end
    cfg = Dict{String, Any}(
        "FLOAT_TYPE" => string(FT),
        "config" => config,
        "initial_condition" => initial_condition,
        "z_elem" => z_elem,
        "z_max" => z_max,
        "z_stretch" => false,
        "netcdf_interpolation_num_points" => [2, 2, z_elem],
        "t_end" => "360secs",
        "dt" => "180secs",
        "dt_physics_substep" => "90secs",
        "dt_microphysics_substep" => "180secs",
        "column_physics_splitting" => "strang",
        "microphysics_model" => "1M",
        "cloud_model" => cloud_model,
        "sgs_distribution" => "gaussian",
        "sgs_variance_fidelity_model" => fidelity_model,
        "tq_correlation_model" => "diagnosed",
        "turbconv" => "prognostic_edmfx",
        "updraft_number" => 1,
        "edmfx_entr_model" => "Generalized",
        "edmfx_detr_model" => "Generalized",
        "edmfx_nh_pressure" => true,
        "edmfx_vertical_diffusion" => true,
        "edmfx_filter" => true,
        "edmfx_sgs_mass_flux" => true,
        "edmfx_sgs_diffusive_flux" => true,
        "edmfx_updraft_picard_rounds" => 2,
        "snow_deposition_sublimation" => "DepositionAndSublimation",
        "cloud_ice_formation" => "TemperatureDependentIceNumber",
        "rain_autoconversion" => "Kessler1M",
        "column_water_repair" => true,
        "output_default_diagnostics" => false,
        "diagnostics" => [],
        "disable_surface_flux_tendency" => config == "sphere",
        "surface_setup" =>
            config == "sphere" ? "DefaultExchangeCoefficients" : "DefaultMoninObukhov",
        "output_dir" => mktempdir(),
        "toml" => [toml_path],
    )
    if config == "sphere"
        cfg["h_elem"] = h_elem
        cfg["prognostic_tke"] = true
    end
    sim = CA.get_simulation(CA.AtmosConfig(cfg; job_id = "sc_struct_test"))
    rm(toml_path; force = true)
    return sim
end

@testset "Spec S (S0, S1, S2) unit invariants & parity" begin
    @testset "Type stability, 0-B allocs, & validation ($FT)" for FT in (Float32, Float64)
        z = zero(FT)
        o = one(FT)
        @test @inferred(CA._sgs_smoothstep5(FT(0.5))) isa FT
        @test @inferred(
            CA._sgs_horiz_variance_share(
                FT(1e9), FT(8e8), FT(5e8), FT(1e-13), FT(1e-8), FT(1e-11),
                FT(5e-4), o, FT(1e-6), FT(2e-6), FT(1e-3), true, FT(-0.5),
            ),
        ) isa FT
        @test @inferred(
            CA._sgs_horiz_fidelity_factor(
                FT(0.8), FT(0.95), o, FT(0.9), FT(0.07), FT(0.045), FT(0.025), FT(0.1),
            ),
        ) isa FT
        @test @inferred(
            CA._sgs_horiz_fidelity_factor(
                FT(0.5), FT(0.95), o, FT(0.9), FT(0.07), FT(0.045), FT(0.025), FT(0.1),
                true, FT(0.6),
            ),
        ) isa FT
        @test @inferred(
            CA._sgs_horiz_fidelity_factor(
                FT(0.5), FT(0.95), o, FT(0.9), FT(0.07), FT(0.045), FT(0.025), FT(0.1),
                true, FT(0.6), false,
            ),
        ) isa FT
        @test @inferred(
            CA._sgs_horiz_noneq_relax(FT(0.2), o, FT(0.95), o, o),
        ) isa FT
        @test @inferred(
            CA._inversion_prandtl_multiplier(
                FT(3), FT(4), FT(1e-3), FT(1e-6), FT(4), FT(150), FT(0.4),
            ),
        ) isa FT

        @test (@allocated CA._sgs_smoothstep5(FT(0.4))) == 0
        @test (
            @allocated CA._sgs_horiz_variance_share(
                FT(1e9), FT(8e8), FT(5e8), FT(1e-13), FT(1e-8), FT(1e-11),
                FT(5e-4), o, FT(1e-6), FT(2e-6), FT(1e-3), true, FT(-0.5),
            )
        ) == 0
        @test (
            @allocated CA._sgs_horiz_fidelity_factor(
                FT(0.8), FT(0.95), o, FT(0.9), FT(0.07), FT(0.045), FT(0.025), FT(0.1),
            )
        ) == 0
        @test (
            @allocated CA._sgs_horiz_fidelity_factor(
                FT(0.5), FT(0.95), o, FT(0.9), FT(0.07), FT(0.045), FT(0.025), FT(0.1),
                true, FT(0.6),
            )
        ) == 0
        @test (
            @allocated CA._sgs_horiz_fidelity_factor(
                FT(0.5), FT(0.95), o, FT(0.9), FT(0.07), FT(0.045), FT(0.025), FT(0.1),
                true, FT(0.6), false,
            )
        ) == 0
        @test (@allocated CA._sgs_horiz_noneq_relax(FT(0.2), o, FT(0.95), o, o)) == 0
        @test (
            @allocated CA._inversion_prandtl_multiplier(
                FT(3), FT(4), FT(1e-3), FT(1e-6), FT(4), FT(150), FT(0.4),
            )
        ) == 0

        # Parameter validation
        td = CP.create_toml_dict(FT)
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_horiz_atten = FT(-0.01)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_horiz_atten = FT(0.96)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_horiz_atten = FT(NaN)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_horiz_lts_min = FT(-0.1)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_horiz_lts_width = FT(-0.01)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_horiz_noneq_relax = FT(-0.01)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_horiz_noneq_relax = FT(1.01)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_horiz_noneq_relax = FT(NaN)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td, (; sgs_fidelity_horiz_stratiform_weight = 1),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; mixing_length_inversion_pr_boost = FT(-0.1)),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; mixing_length_inversion_sharp_ref = z),
        )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            td, (; mixing_length_inversion_sharp_ref = FT(-2)),
        )
    end

    @testset "Asymptotic limits & Float32 safety ($FT)" for FT in (Float32, Float64)
        z = zero(FT)
        o = one(FT)

        # S1 horizontal variance share
        @test CA._sgs_horiz_variance_share(
            z, z, z, FT(1e-12), FT(1e-8), FT(1e-10),
            FT(5e-4), o, FT(1e-6), FT(2e-6), FT(1e-3), true, FT(-0.5),
        ) === z
        @test CA._sgs_horiz_variance_share(
            FT(1e9), FT(8e8), FT(5e8), z, z, z,
            FT(5e-4), o, FT(1e-6), FT(2e-6), FT(1e-3), true, FT(-0.5),
        ) === z
        # q_rel_cap^2 clamp invariance: f_h stays in [0, 1]
        fh_cap = CA._sgs_horiz_variance_share(
            FT(1e9), FT(8e8), FT(5e8), FT(1e-12), FT(1e-8), FT(1e-10),
            FT(5e-4), o, FT(5e-3), FT(1e-6), FT(1e-3), true, FT(-0.5),
        )
        @test z <= fh_cap <= o && isfinite(fh_cap)

        # S1 fidelity factor limits
        @test CA._sgs_horiz_fidelity_factor(
            z, FT(0.9), o, o, FT(0.08), FT(0.045), FT(0.025), FT(0.1),
        ) === o
        @test CA._sgs_horiz_fidelity_factor(
            FT(0.8), z, o, o, FT(0.08), FT(0.045), FT(0.025), FT(0.1),
        ) === o
        @test CA._sgs_horiz_fidelity_factor(
            FT(0.8), FT(0.9), z, o, FT(0.08), FT(0.045), FT(0.025), FT(0.1),
        ) === o
        @test CA._sgs_horiz_fidelity_factor(
            FT(0.8), FT(0.9), o, z, FT(0.08), FT(0.045), FT(0.025), FT(0.1),
        ) === o
        @test CA._sgs_horiz_fidelity_factor(
            FT(0.8), FT(0.9), o, o, FT(0.08), FT(0.045), FT(0.025), FT(0.40),
        ) === o
        @test CA._sgs_horiz_fidelity_factor(
            FT(0.8), FT(0.9), o, o, FT(0.045), FT(0.045), FT(0.025), FT(0.1),
        ) === o
        # ΔΠ_0 = 0 disables LTS gate cleanly
        f_nolts = CA._sgs_horiz_fidelity_factor(
            FT(0.8), FT(0.97), o, FT(0.9), FT(0.0), FT(0.045), z, FT(0.1),
        )
        @test f_nolts < o && isfinite(f_nolts)

        # S1-v2a updraft-gated horizontal fidelity limits & S1-v2c f_neq relax limits
        @test CA._sgs_horiz_fidelity_factor(
            FT(0.5), FT(0.95), o, FT(0.9), FT(0.08), FT(0.045), FT(0.025), FT(0.1),
            true, z,
        ) === o
        f_v2a = CA._sgs_horiz_fidelity_factor(
            FT(0.5), FT(0.95), o, FT(0.9), FT(0.08), FT(0.045), FT(0.025), FT(0.1),
            true, FT(0.5),
        )
        @test f_nolts < o && FT(0.5) <= f_v2a < o && isfinite(f_v2a)
        # S4-4 stratiform-weight toggle: true matches default bit-for-bit;
        # false replaces clamp(w_st_share, 0, 1) with 1 (including w_st = 0/NaN)
        @test CA._sgs_horiz_fidelity_factor(
            FT(0.5), FT(0.95), o, FT(0.9), FT(0.08), FT(0.045), FT(0.025), FT(0.1),
            true, FT(0.5), true,
        ) === f_v2a
        f_wst1 = CA._sgs_horiz_fidelity_factor(
            FT(0.5), FT(0.95), o, o, FT(0.08), FT(0.045), FT(0.025), FT(0.1),
            true, FT(0.5), true,
        )
        for wst_in in (z, FT(0.3), o, FT(NaN))
            @test CA._sgs_horiz_fidelity_factor(
                FT(0.5), FT(0.95), o, wst_in, FT(0.08), FT(0.045), FT(0.025), FT(0.1),
                true, FT(0.5), false,
            ) === f_wst1
        end
        @test f_wst1 < f_v2a
        @test CA._sgs_horiz_noneq_relax(FT(0.25), z, FT(0.95), o, o) === FT(0.25)
        @test CA._sgs_horiz_noneq_relax(FT(0.25), o, z, o, o) === FT(0.25)
        @test CA._sgs_horiz_noneq_relax(FT(0.25), o, o, o, o) ≈ o atol = eps(FT)

        # S2 inversion Prandtl multiplier limits & overflow guards
        @test CA._inversion_prandtl_multiplier(
            z, FT(4), FT(1e-3), FT(1e-6), FT(4), FT(150), FT(0.5),
        ) === o
        @test CA._inversion_prandtl_multiplier(
            FT(3), FT(4), z, FT(1e-6), FT(4), FT(150), FT(0.5),
        ) === o
        @test CA._inversion_prandtl_multiplier(
            FT(3), FT(4), FT(-1e-3), FT(1e-6), FT(4), FT(150), FT(0.5),
        ) === o
        @test CA._inversion_prandtl_multiplier(
            FT(3), FT(4), FT(1e-3), FT(1e-6), FT(4), FT(150), z,
        ) === o
        @test CA._inversion_prandtl_multiplier(
            FT(3), FT(4), FT(1e-3), FT(1e-6), FT(1e4), FT(1e-4), FT(0.5),
        ) ≈ o atol = eps(FT)
        for (N2, lN, srn, dz) in (
            (FT(1e10), z, z, FT(150)),
            (FT(1e30), z, z, FT(150)),
            (FT(1e-3), FT(1e8), FT(1e-4), FT(1e-10)),
        )
            m = CA._inversion_prandtl_multiplier(FT(4), FT(4), N2, srn, lN, dz, FT(0.5))
            @test isfinite(m) && o <= m <= FT(5)
        end
    end

    @testset "typeof(Y/AtmosModel/p) invariance ($FT)" for FT in (Float32, Float64)
        s_def = _sc_test_sim(FT)
        for kw in (
            (; noneq_gate = false),
            (; c_h = FT(0.8), lts_width = zero(FT)),
            (; c_h = FT(0.8), lts_width = FT(0.025)),
            (; c_h = FT(0.5), updraft_horiz_gate = true),
            (; c_h = FT(0.5), updraft_horiz_gate = true, horiz_stratiform_weight = false),
            (; c_neq = FT(1.0)),
            (; c_h = FT(0.5), updraft_horiz_gate = true, c_inv = FT(3.0)),
            (; c_inv = FT(4.0), sharp_ref = FT(3.0)),
        )
            s_alt = _sc_test_sim(FT; kw...)
            @test typeof(s_alt.integrator.u) === typeof(s_def.integrator.u)
            if CP.CLIMA_PARAMS_MODE == "bits"
                @test typeof(s_alt.integrator.p) === typeof(s_def.integrator.p)
            end
            @test typeof(s_alt.integrator.p.atmos) === typeof(s_def.integrator.p.atmos)
        end
    end

    @testset "Fused vs unfused parity & S0 λ_env isolation (Float32 sphere)" begin
        FT = Float32
        function _prep_sphere_state(;
            noneq_gate::Bool,
            c_h::Float32,
            lts_width::Float32 = 0.025f0,
            T_upper::Float32 = 292.0f0,
        )
            sim = _sc_test_sim(
                FT;
                config = "sphere",
                h_elem = 2,
                z_elem = 16,
                initial_condition = "MoistBaroclinicWave",
                noneq_gate,
                c_h,
                lts_width,
            )
            Y = sim.integrator.u
            p = sim.integrator.p
            z = Fields.coordinate_field(Y.c).z
            # Seed warm + cold cloudy environment + updraft condensate and 3D hgrad
            @. Y.c.ρq_lcl = ifelse(z < FT(2500), FT(3e-4) * Y.c.ρ, FT(0))
            @. Y.c.ρq_icl = ifelse(z >= FT(2500), FT(1e-4) * Y.c.ρ, FT(0))
            @. Y.c.sgsʲs.:(1).ρa = FT(0.005) * Y.c.ρ
            @. Y.c.sgsʲs.:(1).q_tot = FT(0.012)
            @. Y.c.sgsʲs.:(1).q_lcl = ifelse(z < FT(2500), FT(2e-4), FT(0))
            @. Y.c.sgsʲs.:(1).q_icl = ifelse(z >= FT(2500), FT(4e-4), FT(0))
            @. Y.c.ρtke = FT(0.01) * Y.c.ρ
            CA.set_implicit_precomputed_quantities_core!(Y, p, FT(0))
            CA.set_explicit_precomputed_quantities!(Y, p, FT(0))
            @. p.precomputed.ᶜT⁰ = ifelse(z < FT(2500), FT(286), T_upper)
            @. p.precomputed.ᶜhgrad_inv_q = FT(1e-12)
            @. p.precomputed.ᶜhgrad_inv_θ = FT(5e-9)
            @. p.precomputed.ᶜhgrad_inv_θq = FT(4e-11)
            return sim
        end

        # Compare fused vs unfused with genuinely active S1 (Π_LTS > 0.07) and ΔΠ_0 = 0
        sim_ctrl_f = _prep_sphere_state(; noneq_gate = true, c_h = 0.0f0)
        thp = CAP.thermodynamics_params(sim_ctrl_f.integrator.p.params)
        CA._set_covariance_cache_and_cloud_fraction_fused_edmf!(
            sim_ctrl_f.integrator.u, sim_ctrl_f.integrator.p, thp, Val(true),
        )
        for (lts_w, expected_min_shift) in ((0.025f0, 0.05f0), (0.0f0, 0.05f0))
            sim_fused = _prep_sphere_state(;
                noneq_gate = true, c_h = 0.75f0, lts_width = lts_w,
            )
            sim_unfused = _prep_sphere_state(;
                noneq_gate = true, c_h = 0.75f0, lts_width = lts_w,
            )
            thp_s1 = CAP.thermodynamics_params(sim_fused.integrator.p.params)

            CA._set_covariance_cache_and_cloud_fraction_fused_edmf!(
                sim_fused.integrator.u, sim_fused.integrator.p, thp_s1, Val(true),
            )
            if lts_w > 0.0f0
                @test minimum(parent(sim_fused.integrator.p.scratch.temp_field_level_4)) >
                      FT(0.07)
            end

            p_u = sim_unfused.integrator.p
            Y_u = sim_unfused.integrator.u
            @. p_u.precomputed.ᶜcloud_fraction =
                sim_fused.integrator.p.precomputed.ᶜcloud_fraction
            CA.set_covariance_cache!(Y_u, p_u, thp_s1)

            @test maximum(
                abs,
                parent(sim_fused.integrator.p.precomputed.ᶜα) .-
                parent(sim_ctrl_f.integrator.p.precomputed.ᶜα),
            ) > expected_min_shift
            @test maximum(
                abs,
                parent(sim_fused.integrator.p.precomputed.ᶜα) .-
                parent(p_u.precomputed.ᶜα),
            ) <= FT(1e-6)
            @test maximum(
                abs,
                parent(sim_fused.integrator.p.precomputed.ᶜq′q′) .-
                parent(p_u.precomputed.ᶜq′q′),
            ) <= FT(1e-9)
            @test isapprox(
                parent(sim_fused.integrator.p.precomputed.ᶜT′T′),
                parent(p_u.precomputed.ᶜT′T′);
                rtol = FT(1e-6),
                atol = FT(1e-6),
            )
        end

        # S0: noneq_gate = false must leave λ_env = 0 (cold ice) untouched (0-ULP)
        # while shifting λ_env = 1 warm clouds where f_neq < 1
        sim_s0_off = _prep_sphere_state(;
            noneq_gate = true, c_h = 0.0f0, T_upper = 245.0f0,
        )
        sim_s0_on = _prep_sphere_state(;
            noneq_gate = false, c_h = 0.0f0, T_upper = 245.0f0,
        )
        CA.set_covariance_cache_and_cloud_fraction!(
            sim_s0_off.integrator.u, sim_s0_off.integrator.p; refresh_hgrad = false,
        )
        CA.set_covariance_cache_and_cloud_fraction!(
            sim_s0_on.integrator.u, sim_s0_on.integrator.p; refresh_hgrad = false,
        )
        z_vals = Array(parent(Fields.coordinate_field(sim_s0_off.integrator.u.c).z))
        α_off = Array(parent(sim_s0_off.integrator.p.precomputed.ᶜα))
        α_on = Array(parent(sim_s0_on.integrator.p.precomputed.ᶜα))
        cold_mask = z_vals .>= FT(2500)
        warm_mask = z_vals .< FT(2500)
        @test all(α_off[cold_mask] .=== α_on[cold_mask])
        @test maximum(abs.(α_off[warm_mask] .- α_on[warm_mask])) > FT(1e-4)

        # Wave-3 S1-v2a, S1-v2c, !use_updraft_α G_up=0, and #490 #2 diagnostics parity
        function _prep_w3_sphere(;
            c_h::Float32 = 0.0f0,
            updraft_horiz_gate::Bool = false,
            horiz_stratiform_weight::Bool = true,
            c_neq::Float32 = 0.0f0,
            fidelity_model::String = "updraft",
            updraft_active::Bool = true,
        )
            sim = _sc_test_sim(
                FT;
                config = "sphere",
                h_elem = 2,
                z_elem = 16,
                initial_condition = "MoistBaroclinicWave",
                c_h,
                updraft_horiz_gate,
                horiz_stratiform_weight,
                c_neq,
                fidelity_model,
            )
            Y = sim.integrator.u
            p = sim.integrator.p
            z = Fields.coordinate_field(Y.c).z
            @. Y.c.ρq_lcl = ifelse(z < FT(2500), FT(3e-4) * Y.c.ρ, FT(0))
            @. Y.c.ρq_icl = ifelse(z >= FT(2500), FT(1e-4) * Y.c.ρ, FT(0))
            if updraft_active
                @. Y.c.sgsʲs.:(1).ρa = FT(0.005) * Y.c.ρ
                @. Y.c.sgsʲs.:(1).q_tot = FT(0.012)
                @. Y.c.sgsʲs.:(1).q_lcl = ifelse(z < FT(2500), FT(2e-4), FT(0))
                @. Y.c.sgsʲs.:(1).q_icl = ifelse(z >= FT(2500), FT(4e-4), FT(0))
            end
            @. Y.c.ρtke = FT(0.01) * Y.c.ρ
            CA.set_implicit_precomputed_quantities_core!(Y, p, FT(0))
            CA.set_explicit_precomputed_quantities!(Y, p, FT(0))
            @. p.precomputed.ᶜT⁰ = ifelse(z < FT(2500), FT(286), FT(292))
            @. p.precomputed.ᶜhgrad_inv_q = FT(1e-12)
            @. p.precomputed.ᶜhgrad_inv_θ = FT(5e-9)
            @. p.precomputed.ᶜhgrad_inv_θq = FT(4e-11)
            return sim
        end

        # 1) Fused vs unfused parity & non-null activation for S1-v2a and S1-v2c
        s_w3_ctrl = _prep_w3_sphere(;
            c_h = 0.0f0, updraft_horiz_gate = false, c_neq = 0.0f0,
        )
        s_w3_ung = _prep_w3_sphere(;
            c_h = 0.5f0, updraft_horiz_gate = false, c_neq = 0.0f0,
        )
        for s in (s_w3_ctrl, s_w3_ung)
            CA._set_covariance_cache_and_cloud_fraction_fused_edmf!(
                s.integrator.u,
                s.integrator.p,
                CAP.thermodynamics_params(s.integrator.p.params),
                Val(true),
            )
        end
        α_w3_ctrl = Array(parent(s_w3_ctrl.integrator.p.precomputed.ᶜα))
        α_w3_ung = Array(parent(s_w3_ung.integrator.p.precomputed.ᶜα))
        α_w3_v2a = nothing
        for (lbl, kw) in (
            (:v2a, (; c_h = 0.5f0, updraft_horiz_gate = true, c_neq = 0.0f0)),
            (
                :v2b_nowst,
                (;
                    c_h = 0.5f0,
                    updraft_horiz_gate = true,
                    horiz_stratiform_weight = false,
                    c_neq = 0.0f0,
                ),
            ),
            (:v2c, (; c_h = 0.0f0, updraft_horiz_gate = false, c_neq = 1.0f0)),
        )
            s_f = _prep_w3_sphere(; kw...)
            s_u = _prep_w3_sphere(; kw...)
            thp_w = CAP.thermodynamics_params(s_f.integrator.p.params)
            CA._set_covariance_cache_and_cloud_fraction_fused_edmf!(
                s_f.integrator.u, s_f.integrator.p, thp_w, Val(true),
            )
            @. s_u.integrator.p.precomputed.ᶜcloud_fraction =
                s_f.integrator.p.precomputed.ᶜcloud_fraction
            CA.set_covariance_cache!(s_u.integrator.u, s_u.integrator.p, thp_w)
            α_f = Array(parent(s_f.integrator.p.precomputed.ᶜα))
            @test maximum(abs, α_f .- Array(parent(s_u.integrator.p.precomputed.ᶜα))) <=
                  FT(1e-6)
            if lbl === :v2c
                @test maximum(abs, α_f .- α_w3_ctrl) > FT(1e-3)
            elseif lbl === :v2a
                α_w3_v2a = α_f
                @test maximum(abs, α_f .- α_w3_ctrl) > FT(1e-4)
                @test maximum(abs, α_f .- α_w3_ung) > FT(1e-4)
            else
                @test maximum(abs, α_f .- α_w3_ctrl) > FT(1e-4)
                @test maximum(abs, α_f .- α_w3_v2a) > FT(1e-4)
            end
        end

        # 2) !use_updraft_α (`equilibrium`) + updraft_horiz_gate = true => G_up = 0
        # on both fused and unfused paths (bit-identical to c_h = 0).
        s_eq_ctrl = _prep_w3_sphere(;
            c_h = 0.0f0, updraft_horiz_gate = false, fidelity_model = "equilibrium",
        )
        s_eq_off = _prep_w3_sphere(;
            c_h = 0.5f0, updraft_horiz_gate = false, fidelity_model = "equilibrium",
        )
        s_eq_f = _prep_w3_sphere(;
            c_h = 0.5f0, updraft_horiz_gate = true, fidelity_model = "equilibrium",
        )
        s_eq_u = _prep_w3_sphere(;
            c_h = 0.5f0, updraft_horiz_gate = true, fidelity_model = "equilibrium",
        )
        s_eq_ctrl_u = _prep_w3_sphere(;
            c_h = 0.0f0, updraft_horiz_gate = false, fidelity_model = "equilibrium",
        )
        thp_eq = CAP.thermodynamics_params(s_eq_f.integrator.p.params)
        for s in (s_eq_ctrl, s_eq_off, s_eq_f)
            CA._set_covariance_cache_and_cloud_fraction_fused_edmf!(
                s.integrator.u, s.integrator.p, thp_eq, Val(true),
            )
        end
        for s in (s_eq_u, s_eq_ctrl_u)
            @. s.integrator.p.precomputed.ᶜcloud_fraction =
                s_eq_f.integrator.p.precomputed.ᶜcloud_fraction
            CA.set_covariance_cache!(s.integrator.u, s.integrator.p, thp_eq)
        end
        @test maximum(
            abs,
            parent(s_eq_f.integrator.p.precomputed.ᶜα) .-
            parent(s_eq_u.integrator.p.precomputed.ᶜα),
        ) <= FT(1e-6)
        # With G_up = 0, S1-v2a reproduces c_h = 0 bit-for-bit on both paths.
        @test all(
            parent(s_eq_f.integrator.p.precomputed.ᶜα) .===
            parent(s_eq_ctrl.integrator.p.precomputed.ᶜα),
        )
        @test all(
            parent(s_eq_u.integrator.p.precomputed.ᶜα) .===
            parent(s_eq_ctrl_u.integrator.p.precomputed.ᶜα),
        )
        @test maximum(
            abs,
            parent(s_eq_f.integrator.p.precomputed.ᶜα) .-
            parent(s_eq_off.integrator.p.precomputed.ᶜα),
        ) > FT(1e-3)

        # 3) #490 #2 diagnostics consistency + no temp_field_level_4 aliasing
        s_d0 = _prep_w3_sphere(; c_h = 0.0f0, updraft_active = false)
        s_d1 = _prep_w3_sphere(; c_h = 0.6f0, updraft_active = false)
        s_act = _prep_w3_sphere(;
            c_h = 0.5f0, updraft_horiz_gate = true, updraft_active = true,
        )
        for s in (s_d0, s_d1, s_act)
            thp_d = CAP.thermodynamics_params(s.integrator.p.params)
            CA._set_covariance_cache_and_cloud_fraction_fused_edmf!(
                s.integrator.u, s.integrator.p, thp_d, Val(true),
            )
        end
        # Verify temp_field_level_4 sentinel untouched by pilts, ginv, s1fac
        sentinel_t4 = copy(Array(parent(s_d1.integrator.p.scratch.temp_field_level_4)))
        for sname in ("pilts", "ginv", "wup", "fh", "wst", "s1fac")
            dv = CA.Diagnostics.get_diagnostic_variable(sname)
            v_ctrl = Array(
                parent(dv.compute!(nothing, s_d0.integrator.u, s_d0.integrator.p, 0)),
            )
            v_s1 = Array(
                parent(dv.compute!(nothing, s_d1.integrator.u, s_d1.integrator.p, 0)),
            )
            v_act = Array(
                parent(dv.compute!(nothing, s_act.integrator.u, s_act.integrator.p, 0)),
            )
            @test all(isfinite, v_ctrl) && all(isfinite, v_s1) && all(isfinite, v_act)
            if sname == "pilts"
                @test maximum(abs.(v_s1 .- sentinel_t4)) == 0.0f0
            else
                @test all((0.0f0 .<= v_ctrl) .& (v_ctrl .<= 1.0f0))
                @test all((0.0f0 .<= v_act) .& (v_act .<= 1.0f0))
            end
            if sname == "s1fac"
                @test all(v_ctrl .=== 1.0f0)
            elseif sname == "fh"
                @test maximum(v_ctrl) > 0.05f0 && maximum(v_act) > 0.05f0
            elseif sname == "wup"
                @test maximum(v_act) > 0.05f0
            elseif sname == "wst"
                @test minimum(v_act) < 1.0f0
            end
        end
        @test Array(parent(s_d1.integrator.p.scratch.temp_field_level_4)) == sentinel_t4
        # Exact W_up*f_neq == 0 consistency at the same converged cloud fraction
        # (independent Picard solves shift c_cf and hence l_mix / α_eq by ~2e-3).
        s_d0_cf = _prep_w3_sphere(; c_h = 0.0f0, updraft_active = false)
        @. s_d0_cf.integrator.p.precomputed.ᶜcloud_fraction =
            s_d1.integrator.p.precomputed.ᶜcloud_fraction
        CA.set_covariance_cache!(
            s_d0_cf.integrator.u,
            s_d0_cf.integrator.p,
            CAP.thermodynamics_params(s_d0_cf.integrator.p.params),
        )
        α0 = Array(parent(s_d0_cf.integrator.p.precomputed.ᶜα))
        α1 = Array(parent(s_d1.integrator.p.precomputed.ᶜα))
        s1_diag = Array(parent(
            CA.Diagnostics.get_diagnostic_variable("s1fac").compute!(
                nothing, s_d1.integrator.u, s_d1.integrator.p, 0,
            ),
        ))
        ratio_α = α1 ./ α0
        @test maximum(abs.(ratio_α .- s1_diag)) <= FT(1e-6)
        @test minimum(s1_diag) < FT(0.95)

        # 4) S4-4 diagnostics consistency: raw wst stays 0-ULP unchanged while
        # s1fac drops where wst < 1 and matches unfused/fused (α - α_0) scaling
        # at fixed ᶜcloud_fraction (and !use_updraft_α stays 0-ULP invariant).
        s_nowst = _prep_w3_sphere(;
            c_h = 0.5f0,
            updraft_horiz_gate = true,
            horiz_stratiform_weight = false,
            updraft_active = true,
        )
        @. s_nowst.integrator.p.precomputed.ᶜcloud_fraction =
            s_act.integrator.p.precomputed.ᶜcloud_fraction
        CA.set_covariance_cache!(
            s_nowst.integrator.u,
            s_nowst.integrator.p,
            CAP.thermodynamics_params(s_nowst.integrator.p.params),
        )
        s_act0_cf = _prep_w3_sphere(; c_h = 0.0f0, updraft_active = true)
        @. s_act0_cf.integrator.p.precomputed.ᶜcloud_fraction =
            s_act.integrator.p.precomputed.ᶜcloud_fraction
        CA.set_covariance_cache!(
            s_act0_cf.integrator.u,
            s_act0_cf.integrator.p,
            CAP.thermodynamics_params(s_act0_cf.integrator.p.params),
        )
        s_act_u = _prep_w3_sphere(;
            c_h = 0.5f0, updraft_horiz_gate = true, updraft_active = true,
        )
        @. s_act_u.integrator.p.precomputed.ᶜcloud_fraction =
            s_act.integrator.p.precomputed.ᶜcloud_fraction
        CA.set_covariance_cache!(
            s_act_u.integrator.u,
            s_act_u.integrator.p,
            CAP.thermodynamics_params(s_act_u.integrator.p.params),
        )
        dv_wst = CA.Diagnostics.get_diagnostic_variable("wst")
        dv_s1f = CA.Diagnostics.get_diagnostic_variable("s1fac")
        wst_act = Array(
            parent(dv_wst.compute!(nothing, s_act.integrator.u, s_act.integrator.p, 0)),
        )
        wst_nowst = Array(
            parent(dv_wst.compute!(nothing, s_nowst.integrator.u, s_nowst.integrator.p, 0)),
        )
        @test all(wst_nowst .=== wst_act)
        s1_act = Array(
            parent(dv_s1f.compute!(nothing, s_act.integrator.u, s_act.integrator.p, 0)),
        )
        s1_nowst = Array(
            parent(dv_s1f.compute!(nothing, s_nowst.integrator.u, s_nowst.integrator.p, 0)),
        )
        @test all(s1_nowst .<= s1_act)
        @test minimum(s1_nowst .- s1_act) < -FT(1e-3)
        α_a0 = Array(parent(s_act0_cf.integrator.p.precomputed.ᶜα))
        α_a1 = Array(parent(s_act_u.integrator.p.precomputed.ᶜα))
        α_a2 = Array(parent(s_nowst.integrator.p.precomputed.ᶜα))
        m_act = (abs.(s1_act .- 1.0f0) .> 1.0f-3) .& (abs.(α_a1 .- α_a0) .> 1.0f-3)
        @test any(m_act)
        lhs = (α_a2[m_act] .- α_a0[m_act]) ./ (α_a1[m_act] .- α_a0[m_act])
        rhs = (s1_nowst[m_act] .- 1.0f0) ./ (s1_act[m_act] .- 1.0f0)
        @test maximum(abs.(lhs .- rhs)) <= FT(1e-4)
        # !use_updraft_α passes w_st_share = 1, so toggle is 0-ULP on both paths
        s_eq_nowst_u = _prep_w3_sphere(;
            c_h = 0.5f0,
            updraft_horiz_gate = false,
            horiz_stratiform_weight = false,
            fidelity_model = "equilibrium",
        )
        @. s_eq_nowst_u.integrator.p.precomputed.ᶜcloud_fraction =
            s_eq_off.integrator.p.precomputed.ᶜcloud_fraction
        CA.set_covariance_cache!(
            s_eq_nowst_u.integrator.u, s_eq_nowst_u.integrator.p, thp_eq,
        )
        s_eq_off_u = _prep_w3_sphere(;
            c_h = 0.5f0,
            updraft_horiz_gate = false,
            horiz_stratiform_weight = true,
            fidelity_model = "equilibrium",
        )
        @. s_eq_off_u.integrator.p.precomputed.ᶜcloud_fraction =
            s_eq_off.integrator.p.precomputed.ᶜcloud_fraction
        CA.set_covariance_cache!(s_eq_off_u.integrator.u, s_eq_off_u.integrator.p, thp_eq)
        @test all(
            parent(s_eq_nowst_u.integrator.p.precomputed.ᶜα) .===
            parent(s_eq_off_u.integrator.p.precomputed.ᶜα),
        )
    end

    @testset "S2 end-to-end set_face_diffusivities! ($FT)" for FT in (Float32, Float64)
        function _prep_s2_col(::Type{F}; c_inv::F) where {F}
            sim = _sc_test_sim(F; z_elem = 24, c_inv)
            Y = sim.integrator.u
            p = sim.integrator.p
            @. Y.c.ρtke = F(0.4) * Y.c.ρ
            CA.set_implicit_precomputed_quantities_core!(Y, p, F(0))
            CA.set_explicit_precomputed_quantities!(Y, p, F(0))
            z_c = Fields.coordinate_field(Y.c).z
            z_f = Fields.coordinate_field(Y.f).z
            @. p.precomputed.ᶜcloud_fraction =
                ifelse((z_c >= F(1500)) & (z_c <= F(2600)), F(0.8), F(0))
            @. p.precomputed.ᶠ∂θli∂z = ifelse(z_f <= F(900), F(-2e-3), F(8e-3))
            @. p.precomputed.ᶠ∂qt∂z = F(0)
            @. p.precomputed.ᶜstrain_rate_norm = F(1e-6)
            CA.set_face_diffusivities!(Y, p)
            return sim
        end
        s0 = _prep_s2_col(FT; c_inv = FT(0))
        s3 = _prep_s2_col(FT; c_inv = FT(3))
        z_f = vec(Array(parent(Fields.coordinate_field(s0.integrator.u.f).z)))
        N2 = vec(Array(parent(s0.integrator.p.precomputed.ᶠbuoygrad)))
        Kh0 = vec(Array(parent(s0.integrator.p.precomputed.ᶠK_h)))
        Kh3 = vec(Array(parent(s3.integrator.p.precomputed.ᶠK_h)))
        Ku0 = vec(Array(parent(s0.integrator.p.precomputed.ᶠK_u)))
        Ku3 = vec(Array(parent(s3.integrator.p.precomputed.ᶠK_u)))
        @test all(Ku3 .=== Ku0)
        clear_or_unstab = (z_f .<= FT(900)) .| (z_f .>= FT(3000)) .| (N2 .<= FT(0))
        @test any(clear_or_unstab)
        @test all(Kh3[clear_or_unstab] .=== Kh0[clear_or_unstab])
        cld_inv = (z_f .>= FT(1700)) .& (z_f .<= FT(2400)) .& (N2 .> FT(0))
        @test any(cld_inv)
        @test all(Kh3[cld_inv] .< FT(0.8) .* Kh0[cld_inv])
    end

    @testset "0-ULP S1/S1-v2 1D SCM invariance (Float32 DYCOMS_RF02 & TRMM_LBA)" for ic in (
        "DYCOMS_RF02", "TRMM_LBA",
    )
        sim_ctrl = _sc_test_sim(Float32; initial_condition = ic)
        sim_s1 = _sc_test_sim(Float32; initial_condition = ic, c_h = 0.80f0)
        sim_v2a = _sc_test_sim(
            Float32; initial_condition = ic, c_h = 0.50f0, updraft_horiz_gate = true,
        )
        sim_v2b_nowst = _sc_test_sim(
            Float32;
            initial_condition = ic,
            c_h = 0.50f0,
            updraft_horiz_gate = true,
            horiz_stratiform_weight = false,
        )
        sim_v2c = _sc_test_sim(Float32; initial_condition = ic, c_neq = 1.0f0)
        CA.solve_atmos!(sim_ctrl)
        for s_alt in (sim_s1, sim_v2a, sim_v2b_nowst, sim_v2c)
            CA.solve_atmos!(s_alt)
            @test parent(sim_ctrl.integrator.u) == parent(s_alt.integrator.u)
            @test parent(sim_ctrl.integrator.u.c.ρq_lcl) ==
                parent(s_alt.integrator.u.c.ρq_lcl)
            @test parent(sim_ctrl.integrator.p.precomputed.ᶜα) ==
                parent(s_alt.integrator.p.precomputed.ᶜα)
        end
    end

    @testset "0-ULP default-off parity vs d0afda459 ($FT, $ic)" for (FT, ic, ref) in (
        (Float32, "DYCOMS_RF02", "dceab995ebb189e4"),
        (Float32, "TRMM_LBA", "0f8f49798817bee4"),
        (Float64, "DYCOMS_RF02", "70af968a94fda0a0"),
        (Float64, "TRMM_LBA", "e97289a4afcf1eb8"),
    )
        sim = _sc_test_sim(FT; initial_condition = ic)
        CA.solve_atmos!(sim)
        h = bytes2hex(
            SHA.sha256(reinterpret(UInt8, vec(Array(parent(sim.integrator.u))))),
        )[1:16]
        @test h == ref
    end
end

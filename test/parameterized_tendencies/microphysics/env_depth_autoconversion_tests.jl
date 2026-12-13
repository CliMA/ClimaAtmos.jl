#=
Unit, warm-phase shielding, interior-gap grid-convergence, terrain-following
lower-tropospheric stability, updraft-isolation, continuity, and 0 B allocation
tests (both materialized and lazy inputs) for the smooth gap-tolerant warm-phase
liquid-deck `Kessler1M` autoconversion closure (`env_warm_liquid_weight`,
`env_depth_stability_gate`, `env_depth_autoconversion_velocity`,
`smooth_warm_liquid_deck_sum!`, `set_env_lower_trop_stability!`,
`set_env_autoconversion_velocity!`).
=#
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: CommonSpaces, Fields, Meshes, Spaces
import ClimaParams as CP
import Thermodynamics as TD
import ClimaAtmos: lazy
include("../../test_helpers.jl")

colvec(f) = vec(Array(parent(Base.materialize(f))))

# Function barrier so `@allocated` measures the specialized kernel rather than
# dynamic dispatch over runtime `z_elem` in the `@testset` loop.
function _alloc_deck_sum(ᶜout, ᶜq_l, ᶜT, ᶜΔz, ᶜinc, T_min)
    CA.smooth_warm_liquid_deck_sum!(ᶜout, ᶜq_l, ᶜT, ᶜΔz, ᶜinc; T_min)
    return @allocated CA.smooth_warm_liquid_deck_sum!(
        ᶜout,
        ᶜq_l,
        ᶜT,
        ᶜΔz,
        ᶜinc;
        T_min,
    )
end

toml_kv(k, v) = """
[$k]
value = $v
type = "float"
"""

const KESSLER_SPLIT_TOML =
    toml_kv("rain_autoconversion_timescale", 210.0) *
    toml_kv("rain_autoconversion_timescale_stratiform_scale", 7.072) *
    toml_kv(
        "cloud_liquid_water_specific_humidity_autoconversion_threshold",
        3.2e-4,
    ) *
    toml_kv(
        "cloud_liquid_water_specific_humidity_autoconversion_threshold_stratiform_scale",
        2.5,
    ) *
    toml_kv("rain_autoconversion_velocity_scale", 0.35) *
    toml_kv("sgs_env_autoconversion_updraft_velocity_weight", 1.0) *
    toml_kv("sgs_env_autoconversion_detrained_velocity", 0.04)

function build_warmrain_col(
    FT;
    extra_toml::String = "",
    z_max::Float64 = 4000.0,
    z_elem::Int = 40,
    job_tag::String = "wr",
)
    td = mktempdir()
    tp = joinpath(td, "overrides.toml")
    write(tp, KESSLER_SPLIT_TOML * extra_toml)
    cfg_dict = Dict{String, Any}(
        "FLOAT_TYPE" => string(FT),
        "initial_condition" => "Bomex",
        "config" => "column",
        "turbconv" => "prognostic_edmfx",
        "prognostic_tke" => true,
        "edmfx_entr_model" => "Generalized",
        "edmfx_detr_model" => "Generalized",
        "microphysics_model" => "1M",
        "cloud_model" => "quadrature",
        "use_sgs_quadrature" => true,
        "z_max" => z_max,
        "z_elem" => z_elem,
        "z_stretch" => false,
        "dt" => "60secs",
        "t_end" => "60secs",
        "strict_params" => true,
        "output_default_diagnostics" => false,
        "output_dir" => td,
        "toml" => [tp],
    )
    cfg = CA.AtmosConfig(cfg_dict; job_id = "$(job_tag)_$(FT)")
    sim = generate_test_simulation(cfg)
    return (; Y0 = copy(sim.Y), sim...), cfg
end

@testset "Smooth warm-phase gap-tolerant depth/LWP environment autoconversion" begin
    @testset "Scalar helpers @inferred, exact nulls, and C¹ smoothstep ($FT)" for FT in (
        Float32,
        Float64,
    )
        # env_warm_liquid_weight
        @test (@inferred CA.env_warm_liquid_weight(FT(2e-5), FT(274.15))) isa FT
        @test CA.env_warm_liquid_weight(FT(1e-3), FT(273.15)) === FT(0)
        @test CA.env_warm_liquid_weight(FT(1e-3), FT(265.0)) === FT(0)
        @test CA.env_warm_liquid_weight(FT(1e-5), FT(290.0)) === FT(0)
        @test CA.env_warm_liquid_weight(FT(-1e-6), FT(290.0)) === FT(0)
        @test CA.env_warm_liquid_weight(FT(3e-5), FT(275.15)) === FT(1)
        @test CA.env_warm_liquid_weight(FT(2e-5), FT(274.15)) ≈ FT(0.25)
        # Parameterized T_min (sgs_env_autoconversion_temp_min): 0.0 disables w_T,
        # 273.15 matches default, and T_min -> 0+ is continuous for T >= 2.0 K.
        @test (@inferred CA.env_warm_liquid_weight(
            FT(2e-5),
            FT(250.0),
            FT(0.0),
        )) isa FT
        @test CA.env_warm_liquid_weight(FT(3e-5), FT(250.0), FT(0.0)) === FT(1)
        @test CA.env_warm_liquid_weight(FT(2e-5), FT(250.0), FT(0.0)) ≈ FT(0.5)
        @test CA.env_warm_liquid_weight(FT(1e-5), FT(250.0), FT(0.0)) === FT(0)
        @test CA.env_warm_liquid_weight(FT(3e-5), FT(273.15), FT(273.15)) ===
              FT(0)
        @test CA.env_warm_liquid_weight(FT(3e-5), FT(275.15), FT(273.15)) ===
              FT(1)
        @test CA.env_warm_liquid_weight(FT(3e-5), FT(250.0), FT(1e-6)) === FT(1)
        @test CA.env_warm_liquid_weight(FT(3e-5), FT(2.0), FT(1e-6)) ≈ FT(1) atol =
            FT(1e-6)

        # env_depth_stability_gate (C¹ cubic smoothstep)
        @test (@inferred CA.env_depth_stability_gate(FT(12), FT(10), FT(4))) isa
              FT
        @test CA.env_depth_stability_gate(FT(-5), FT(0), FT(4)) === FT(1)
        @test CA.env_depth_stability_gate(FT(5), FT(10), FT(4)) === FT(0)
        @test CA.env_depth_stability_gate(FT(10), FT(10), FT(4)) === FT(0)
        @test CA.env_depth_stability_gate(FT(12), FT(10), FT(4)) === FT(0.5)
        @test CA.env_depth_stability_gate(FT(14), FT(10), FT(4)) === FT(1)
        @test CA.env_depth_stability_gate(FT(25), FT(10), FT(4)) === FT(1)
        # Δθ_0 -> 0+ continuity wherever Δθ_3km >= Δθ_s
        @test CA.env_depth_stability_gate(FT(4), FT(1e-6), FT(4)) ≈ FT(1) atol =
            FT(1e-9)
        @test CA.env_depth_stability_gate(FT(6), FT(1e-6), FT(4)) === FT(1)
        # C¹ flat slope at endpoints 10 K and 14 K
        h = FT(1e-3)
        @test CA.env_depth_stability_gate(FT(10) + h, FT(10), FT(4)) / h <
              FT(1e-3)
        @test (FT(1) - CA.env_depth_stability_gate(FT(14) - h, FT(10), FT(4))) /
              h < FT(1e-3)

        # env_depth_autoconversion_velocity
        w_H, H_0, ΔH, ΔLWP = FT(0.8), FT(600), FT(500), FT(0.08)
        @test (@inferred CA.env_depth_autoconversion_velocity(
            FT(1100),
            FT(0),
            w_H,
            H_0,
            ΔH,
            FT(0),
            ΔLWP,
        )) isa FT
        @test CA.env_depth_autoconversion_velocity(
            FT(2000),
            FT(0.3),
            FT(0),
            H_0,
            ΔH,
            FT(0),
            ΔLWP,
        ) === FT(0)
        @test CA.env_depth_autoconversion_velocity(
            FT(428),
            FT(0.123),
            w_H,
            H_0,
            ΔH,
            FT(0),
            ΔLWP,
        ) === FT(0)
        @test CA.env_depth_autoconversion_velocity(
            FT(1100),
            FT(0),
            w_H,
            H_0,
            ΔH,
            FT(0),
            ΔLWP,
        ) ≈ FT(0.4)
        @test CA.env_depth_autoconversion_velocity(
            FT(1e5),
            FT(10),
            w_H,
            H_0,
            ΔH,
            FT(0),
            ΔLWP,
        ) < w_H
        LWP_0 = FT(0.10)
        @test CA.env_depth_autoconversion_velocity(
            FT(1100),
            LWP_0,
            w_H,
            H_0,
            ΔH,
            LWP_0,
            ΔLWP,
        ) === FT(0)
        @test CA.env_depth_autoconversion_velocity(
            FT(1100),
            LWP_0 + ΔLWP,
            w_H,
            H_0,
            ΔH,
            LWP_0,
            ΔLWP,
        ) ≈ FT(0.2)

        # env_depth_eq_gate (stratiform equilibrium condensate weight g_eq)
        @test (@inferred CA.env_depth_eq_gate(FT(0.5), FT(2))) isa FT
        for f_val in (FT(-0.1), FT(0), FT(0.5), FT(1), FT(1.5))
            @test CA.env_depth_eq_gate(f_val, FT(0)) === FT(1)
        end
        @test CA.env_depth_eq_gate(FT(0), FT(1)) === FT(1)
        @test CA.env_depth_eq_gate(FT(0.5), FT(1)) === FT(0.5)
        @test CA.env_depth_eq_gate(FT(1), FT(1)) === FT(0)
        @test CA.env_depth_eq_gate(FT(0), FT(2)) === FT(1)
        @test CA.env_depth_eq_gate(FT(0.5), FT(2)) === FT(0.25)
        @test CA.env_depth_eq_gate(FT(1), FT(2)) === FT(0)
        @test CA.env_depth_eq_gate(FT(1.2), FT(2)) === FT(0)
        @test CA.env_depth_eq_gate(FT(1), FT(0.5)) === FT(0)
        @test isfinite(CA.env_depth_eq_gate(FT(1), FT(1e-6)))

        # env_depth_mup_gate (C^∞ mid-tropospheric M_up,mid veto)
        @test (@inferred CA.env_depth_mup_gate(FT(0.02), FT(0.02))) isa FT
        for m_val in (FT(-0.1), FT(0), FT(0.02), FT(1e6))
            @test CA.env_depth_mup_gate(m_val, FT(0)) === FT(1)
        end
        M_0 = FT(0.02)
        @test CA.env_depth_mup_gate(FT(0), M_0) === FT(1)
        @test CA.env_depth_mup_gate(FT(-0.05), M_0) === FT(1)
        @test CA.env_depth_mup_gate(FT(0.25) * M_0, M_0) ≈ FT(16 / 17)
        @test CA.env_depth_mup_gate(M_0, M_0) ≈ FT(0.5)
        @test CA.env_depth_mup_gate(FT(3) * M_0, M_0) ≈ FT(0.1)
        @test CA.env_depth_mup_gate(FT(5) * M_0, M_0) ≈ FT(1 / 26)
        g_extreme = CA.env_depth_mup_gate(FT(1e10), M_0)
        @test isfinite(g_extreme) && g_extreme > FT(0) && g_extreme < FT(1e-7)
    end

    @testset "Δz -> 0 interior-gap invariance, 1 km decoupling, 428 m deck, and 0 B scan ($FT)" for FT in
                                                                                                    (
        Float32,
        Float64,
    )
        rtol = FT === Float64 ? 1e-6 : 1e-5
        H_exact = 700.0 * (1.0 + exp(-50.0 / 150.0)) # 1201.57188... m
        ρ_const = FT(1.0)
        ql_const = FT(4.0e-4)
        LWP_exact = H_exact * 1.0 * 4.0e-4

        # Split deck: [200, 900] (700 m) + [900, 950] (50 m clear gap) + [950, 1650] (700 m)
        # Tested at Δz = 50 m (1-cell gap), 25 m (2-cell gap), 12.5 m (4-cell gap)
        # for BOTH warm-phase T_min = 273.15 K (T = 280 K) and unconstrained T_min = 0.0 (T = 260 K).
        for (T_deck, T_min) in ((FT(280), FT(273.15)), (FT(260), FT(0)))
            for z_elem in (60, 120, 240)
                cspace = CommonSpaces.ColumnSpace(FT;
                    z_elem,
                    z_min = FT(0),
                    z_max = FT(3000),
                    staggering = Spaces.CellCenter(),
                )
                ᶜz = Fields.coordinate_field(cspace).z
                ᶜΔz = Fields.Δz_field(cspace)
                ᶜq_l = @. ifelse(
                    ((ᶜz > FT(200)) & (ᶜz < FT(900))) |
                    ((ᶜz > FT(950)) & (ᶜz < FT(1650))),
                    ql_const,
                    FT(0),
                )
                ᶜT = Fields.zeros(cspace) .+ T_deck
                ᶜH = similar(ᶜq_l)
                ᶜL = similar(ᶜq_l)
                ᶜdlwp = @. lazy(ρ_const * ᶜq_l * ᶜΔz)
                CA.smooth_warm_liquid_deck_sum!(ᶜH, ᶜq_l, ᶜT, ᶜΔz, ᶜΔz; T_min)
                CA.smooth_warm_liquid_deck_sum!(ᶜL, ᶜq_l, ᶜT, ᶜΔz, ᶜdlwp; T_min)
                zv, hv, lv = colvec(ᶜz), colvec(ᶜH), colvec(ᶜL)
                in_cld =
                    ((zv .> 200) .& (zv .< 900)) .| ((zv .> 950) .& (zv .< 1650))
                @test maximum(abs.(Float64.(hv[in_cld]) .- H_exact)) / H_exact <
                      rtol
                @test maximum(abs.(Float64.(lv[in_cld]) .- LWP_exact)) /
                      LWP_exact < rtol
                # Warm call 0 B allocation (both materialized and lazy increment)
                @test _alloc_deck_sum(ᶜH, ᶜq_l, ᶜT, ᶜΔz, ᶜΔz, T_min) == 0
                @test _alloc_deck_sum(ᶜL, ᶜq_l, ᶜT, ᶜΔz, ᶜdlwp, T_min) == 0
            end
        end

        # Two 500 m decks separated by a 1000 m clear gap -> < 0.2% cross-leak (e^{-1000/150} = 0.00127)
        cspace = CommonSpaces.ColumnSpace(FT;
            z_elem = 60,
            z_min = FT(0),
            z_max = FT(3000),
            staggering = Spaces.CellCenter(),
        )
        ᶜz = Fields.coordinate_field(cspace).z
        ᶜΔz = Fields.Δz_field(cspace)
        ᶜq_sep = @. ifelse(
            ((ᶜz > FT(200)) & (ᶜz < FT(700))) |
            ((ᶜz > FT(1700)) & (ᶜz < FT(2200))),
            ql_const,
            FT(0),
        )
        ᶜT_warm = Fields.zeros(cspace) .+ FT(285)
        ᶜH_sep = similar(ᶜq_sep)
        CA.smooth_warm_liquid_deck_sum!(ᶜH_sep, ᶜq_sep, ᶜT_warm, ᶜΔz, ᶜΔz)
        zv, hs = colvec(ᶜz), colvec(ᶜH_sep)
        in_sep = ((zv .> 200) .& (zv .< 700)) .| ((zv .> 1700) .& (zv .< 2200))
        @test maximum(abs.(Float64.(hs[in_sep]) .- 500.0)) / 500.0 < 0.002

        # Single 428 m deck ([200, 628] m at Δz = 4 m) -> exact 428.0 m < 600 m, w_depth === 0
        cs428 = CommonSpaces.ColumnSpace(FT;
            z_elem = 250,
            z_min = FT(0),
            z_max = FT(1000),
            staggering = Spaces.CellCenter(),
        )
        ᶜz4 = Fields.coordinate_field(cs428).z
        ᶜΔz4 = Fields.Δz_field(cs428)
        ᶜq4 = @. ifelse((ᶜz4 > FT(200)) & (ᶜz4 < FT(628)), ql_const, FT(0))
        ᶜT4 = Fields.zeros(cs428) .+ FT(285)
        ᶜH4 = similar(ᶜq4)
        CA.smooth_warm_liquid_deck_sum!(ᶜH4, ᶜq4, ᶜT4, ᶜΔz4, ᶜΔz4)
        zv4, hv4 = colvec(ᶜz4), colvec(ᶜH4)
        @test all(x -> isapprox(x, FT(428); rtol), hv4[(zv4 .> 200) .& (zv4 .< 628)])
        @test all(
            x ->
                CA.env_depth_autoconversion_velocity(
                    x,
                    FT(0.2),
                    FT(1.5),
                    FT(600),
                    FT(500),
                    FT(0),
                    FT(0.08),
                ) === FT(0),
            hv4,
        )

        # Supercooled top (T <= 273.15 K) adjacent to thick warm deck: exact zero weight & zero contribution
        ᶜq_all = @. ifelse((ᶜz > FT(200)) & (ᶜz < FT(2000)), ql_const, FT(0))
        ᶜT_mix = @. ifelse(ᶜz < FT(1000), FT(280), FT(273.15))
        ᶜH_mix = similar(ᶜq_all)
        CA.smooth_warm_liquid_deck_sum!(ᶜH_mix, ᶜq_all, ᶜT_mix, ᶜΔz, ᶜΔz)
        w_mix = @. CA.env_warm_liquid_weight(ᶜq_all, ᶜT_mix)
        @test all(==(FT(0)), colvec(w_mix)[zv .>= 1000])
        @test all(
            x -> isapprox(x, FT(800); rtol),
            colvec(ᶜH_mix)[(zv .> 200) .& (zv .< 1000)],
        )
    end

    @testset "Terrain-following piecewise-linear Δθ_3km across 63L/79L/126L/252L ($FT)" for FT in
                                                                                            (
        Float32,
        Float64,
    )
        thp = TD.Parameters.ThermodynamicsParameters(CP.create_toml_dict(FT))
        @test (@inferred TD.potential_temperature_given_pressure(
            thp,
            FT(285),
            FT(85000),
        )) isa FT
        γ = FT(0.005) # 5 K/km => exact Δθ_3km = 15.0 K over 3000 m span
        atol = FT === Float64 ? 1e-10 : 5e-4

        for z_sfc_val in (FT(0), FT(4500))
            p_sfc = z_sfc_val == 0 ? FT(100000) : FT(57000)
            for z_elem in (63, 79, 126, 252)
                cspace = CommonSpaces.ColumnSpace(FT;
                    z_elem,
                    z_min = z_sfc_val,
                    z_max = z_sfc_val + FT(20000),
                    staggering = Spaces.CellCenter(),
                    stretch = Meshes.ExponentialStretching(FT(25)),
                )
                fspace = Spaces.face_space(cspace)
                ᶜz = Fields.coordinate_field(cspace).z
                z_sfc = Fields.level(Fields.coordinate_field(fspace).z, Fields.half)
                ᶜp = @. p_sfc * exp(-(ᶜz - z_sfc_val) / FT(8000))
                ᶜθ_true = @. FT(295) + γ * (ᶜz - z_sfc_val)
                ᶜT = @. ᶜθ_true * TD.exner_given_pressure(thp, ᶜp)
                dθ_2d = Fields.level(Fields.zeros(cspace), 1)
                CA.set_env_lower_trop_stability!(dθ_2d, ᶜT, ᶜp, ᶜz, z_sfc, thp)
                @test isapprox(parent(dθ_2d)[1], FT(15); atol)
                if z_elem == 79
                    @test (@allocated CA.set_env_lower_trop_stability!(
                        dθ_2d,
                        ᶜT,
                        ᶜp,
                        ᶜz,
                        z_sfc,
                        thp,
                    )) == 0
                end
            end
        end

        # Boundary clamping when z_lo < z_1 (z_1 = 100 m > 50 m) and z_hi > z_N (z_N = 1900 m < 3050 m)
        cs_clamp = CommonSpaces.ColumnSpace(FT;
            z_elem = 10,
            z_min = FT(0),
            z_max = FT(2000),
            staggering = Spaces.CellCenter(),
        )
        fs_clamp = Spaces.face_space(cs_clamp)
        ᶜzc = Fields.coordinate_field(cs_clamp).z
        zsc = Fields.level(Fields.coordinate_field(fs_clamp).z, Fields.half)
        ᶜpc = @. FT(100000) * exp(-(ᶜzc) / FT(8000))
        ᶜθc = @. FT(290) + FT(0.01) * ᶜzc # θ_1 = 291 K (z=100), θ_N = 309 K (z=1900) => Δθ = 18 K
        ᶜTc = @. ᶜθc * TD.exner_given_pressure(thp, ᶜpc)
        dθc = Fields.level(Fields.zeros(cs_clamp), 1)
        CA.set_env_lower_trop_stability!(dθc, ᶜTc, ᶜpc, ᶜzc, zsc, thp)
        @test isapprox(parent(dθc)[1], FT(18); atol)
    end

    @testset "Grid-invariant 3–6 km AGL M_up,mid and fused stab+mup gate ($FT)" for FT in
                                                                                    (
        Float32,
        Float64,
    )
        thp = TD.Parameters.ThermodynamicsParameters(CP.create_toml_dict(FT))
        rtol = FT === Float64 ? 1e-12 : 1e-5
        γ = FT(0.004) # Δθ_3km = 12.0 K => g_stab(12, 10, 4) = 0.5
        Δθ_0, Δθ_s, M_0 = FT(10), FT(4), FT(0.02)

        @noinline function _alloc_mup_tot(mup_2d, ᶜρa, ᶜw, ᶜρ, ᶜw0, ᶜz, z_sfc, ᶜΔz)
            CA.set_env_mid_trop_updraft_mass_flux!(
                mup_2d, ᶜρa, ᶜw, ᶜρ, ᶜw0, ᶜz, z_sfc, ᶜΔz,
            )
            return @allocated CA.set_env_mid_trop_updraft_mass_flux!(
                mup_2d, ᶜρa, ᶜw, ᶜρ, ᶜw0, ᶜz, z_sfc, ᶜΔz,
            )
        end
        @noinline function _alloc_fused_tot(
            g_col, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜρ, ᶜw0, ᶜz, z_sfc, ᶜΔz, thp, Δθ_0, Δθ_s, M_0,
        )
            CA.set_env_stability_and_mup_gate!(
                g_col, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜρ, ᶜw0, ᶜz, z_sfc, ᶜΔz,
                thp, Δθ_0, Δθ_s, M_0,
            )
            return @allocated CA.set_env_stability_and_mup_gate!(
                g_col, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜρ, ᶜw0, ᶜz, z_sfc, ᶜΔz,
                thp, Δθ_0, Δθ_s, M_0,
            )
        end
        @noinline function _alloc_mup(mup_2d, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz)
            CA.set_env_mid_trop_updraft_mass_flux!(
                mup_2d, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz,
            )
            return @allocated CA.set_env_mid_trop_updraft_mass_flux!(
                mup_2d, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz,
            )
        end
        @noinline function _alloc_fused(
            g_col, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz, thp, Δθ_0, Δθ_s, M_0,
        )
            CA.set_env_stability_and_mup_gate!(
                g_col, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz, thp, Δθ_0, Δθ_s, M_0,
            )
            return @allocated CA.set_env_stability_and_mup_gate!(
                g_col, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz, thp, Δθ_0, Δθ_s, M_0,
            )
        end

        for z_sfc_val in (FT(0), FT(4500))
            p_sfc = z_sfc_val == 0 ? FT(100000) : FT(57000)
            for z_elem in (63, 79, 126, 252)
                cspace = CommonSpaces.ColumnSpace(FT;
                    z_elem,
                    z_min = z_sfc_val,
                    z_max = z_sfc_val + FT(20000),
                    staggering = Spaces.CellCenter(),
                    stretch = Meshes.ExponentialStretching(FT(7500)),
                )
                fspace = Spaces.face_space(cspace)
                ᶜz = Fields.coordinate_field(cspace).z
                ᶜΔz = Fields.Δz_field(cspace)
                z_sfc = Fields.level(Fields.coordinate_field(fspace).z, Fields.half)
                ᶜz_agl = @. ᶜz - z_sfc_val
                @test count(
                    x -> (x >= FT(3000)) & (x <= FT(6000)),
                    colvec(ᶜz_agl),
                ) >= 10
                # Constant M_up = 0.04 in [3000, 6000] AGL; strong distractors outside band
                ᶜρa = @. ifelse(
                    (ᶜz_agl >= FT(3000)) & (ᶜz_agl <= FT(6000)),
                    FT(0.04),
                    FT(0.5),
                )
                ᶜw = @. ifelse(
                    (ᶜz_agl >= FT(3000)) & (ᶜz_agl <= FT(6000)),
                    FT(1.0),
                    FT(10.0),
                )
                mup_2d = Fields.level(Fields.zeros(cspace), 1)
                CA.set_env_mid_trop_updraft_mass_flux!(
                    mup_2d, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz,
                )
                @test isapprox(parent(mup_2d)[1], FT(0.04); rtol)

                # Downdraft (w < 0) or ρa < 0 in band contributes exact 0
                ᶜw_neg = @. ifelse(
                    (ᶜz_agl >= FT(3000)) & (ᶜz_agl <= FT(6000)),
                    FT(-2.0),
                    FT(10.0),
                )
                CA.set_env_mid_trop_updraft_mass_flux!(
                    mup_2d, ᶜρa, ᶜw_neg, ᶜz, z_sfc, ᶜΔz,
                )
                @test parent(mup_2d)[1] === FT(0)

                # Scale-aware M_tot,mid: non-double-counted subgrid + resolved ascent
                ᶜρ_col = fill(FT(0.8), cspace)
                ᶜρa_zero = fill(FT(0), cspace)
                ᶜw0_pos = @. ifelse(
                    (ᶜz_agl >= FT(3000)) & (ᶜz_agl <= FT(6000)),
                    FT(0.15),
                    FT(1.0),
                )
                ᶜw0_sub = @. ifelse(
                    (ᶜz_agl >= FT(3000)) & (ᶜz_agl <= FT(6000)),
                    FT(-0.5),
                    FT(1.0),
                )
                # (a) Pure resolved ascent (a¹ = 0, w⁰ > 0): M_tot = ρ * w⁰ = 0.8 * 0.15 = 0.12
                CA.set_env_mid_trop_updraft_mass_flux!(
                    mup_2d, ᶜρa_zero, ᶜw, ᶜρ_col, ᶜw0_pos, ᶜz, z_sfc, ᶜΔz,
                )
                @test isapprox(parent(mup_2d)[1], FT(0.12); rtol)
                # (b) Oceanic core with subsiding environment (w⁰ < 0): zero double-counting (exact M_up = 0.04)
                CA.set_env_mid_trop_updraft_mass_flux!(
                    mup_2d, ᶜρa, ᶜw, ᶜρ_col, ᶜw0_sub, ᶜz, z_sfc, ᶜΔz,
                )
                @test isapprox(parent(mup_2d)[1], FT(0.04); rtol)
                # (c) Joint subgrid + resolved ascent: 0.04*1.0 + (0.8 - 0.04)*0.15 = 0.154
                CA.set_env_mid_trop_updraft_mass_flux!(
                    mup_2d, ᶜρa, ᶜw, ᶜρ_col, ᶜw0_pos, ᶜz, z_sfc, ᶜΔz,
                )
                @test isapprox(parent(mup_2d)[1], FT(0.154); rtol)

                # Fused single-pass stab * mup gate matches separate gates
                ᶜp = @. p_sfc * exp(-(ᶜz_agl) / FT(8000))
                ᶜθ = @. FT(295) + γ * ᶜz_agl
                ᶜT = @. ᶜθ * TD.exner_given_pressure(thp, ᶜp)
                dθ_2d = Fields.level(Fields.zeros(cspace), 1)
                g_fused = Fields.level(Fields.zeros(cspace), 1)
                CA.set_env_lower_trop_stability!(dθ_2d, ᶜT, ᶜp, ᶜz, z_sfc, thp)
                CA.set_env_mid_trop_updraft_mass_flux!(
                    mup_2d, ᶜρa, ᶜw, ᶜρ_col, ᶜw0_pos, ᶜz, z_sfc, ᶜΔz,
                )
                CA.set_env_stability_and_mup_gate!(
                    g_fused, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜρ_col, ᶜw0_pos, ᶜz, z_sfc, ᶜΔz,
                    thp, Δθ_0, Δθ_s, M_0,
                )
                @test isapprox(
                    parent(g_fused)[1],
                    CA.env_depth_stability_gate(parent(dθ_2d)[1], Δθ_0, Δθ_s) *
                    CA.env_depth_mup_gate(parent(mup_2d)[1], M_0);
                    rtol,
                )
                CA.set_env_mid_trop_updraft_mass_flux!(
                    mup_2d, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz,
                )
                CA.set_env_stability_and_mup_gate!(
                    g_fused, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz,
                    thp, Δθ_0, Δθ_s, M_0,
                )
                g_expected =
                    CA.env_depth_stability_gate(parent(dθ_2d)[1], Δθ_0, Δθ_s) *
                    CA.env_depth_mup_gate(parent(mup_2d)[1], M_0)
                @test isapprox(parent(g_fused)[1], g_expected; rtol)
                z_lo_eff = max(FT(50), colvec(ᶜz_agl)[1])
                g_analytic =
                    CA.env_depth_stability_gate(
                        γ * (FT(3050) - z_lo_eff),
                        Δθ_0,
                        Δθ_s,
                    ) * FT(0.2)
                @test isapprox(parent(g_fused)[1], g_analytic; atol = FT(5e-4))
                if z_elem == 79
                    @test _alloc_mup(mup_2d, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz) == 0
                    @test _alloc_mup_tot(
                        mup_2d, ᶜρa, ᶜw, ᶜρ_col, ᶜw0_pos, ᶜz, z_sfc, ᶜΔz,
                    ) == 0
                    @test _alloc_fused(
                        g_fused, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜz, z_sfc, ᶜΔz,
                        thp, Δθ_0, Δθ_s, M_0,
                    ) == 0
                    @test _alloc_fused_tot(
                        g_fused, ᶜT, ᶜp, ᶜρa, ᶜw, ᶜρ_col, ᶜw0_pos, ᶜz, z_sfc, ᶜΔz,
                        thp, Δθ_0, Δθ_s, M_0,
                    ) == 0
                end
            end
        end
    end

    @testset "End-to-end 1M+EDMFX: warm/cold/stability gating, updraft 0-ULP, lazy+materialized 0 B" begin
        FT = Float32
        off_sim, off_cfg = build_warmrain_col(FT; job_tag = "wr_off")
        zero_sim, zero_cfg = build_warmrain_col(
            FT;
            extra_toml =
            toml_kv("sgs_env_autoconversion_depth_velocity", 0.0) *
            toml_kv("sgs_env_autoconversion_depth_min", 600.0) *
            toml_kv("sgs_env_autoconversion_depth_scale", 500.0) *
            toml_kv("sgs_env_autoconversion_lwp_min", 0.08) *
            toml_kv("sgs_env_autoconversion_lwp_scale", 0.08) *
            toml_kv("sgs_env_autoconversion_stab_min", 10.0) *
            toml_kv("sgs_env_autoconversion_stab_scale", 4.0),
            job_tag = "wr_zero",
        )
        w100_sim, w100_cfg = build_warmrain_col(
            FT;
            extra_toml =
            toml_kv("sgs_env_autoconversion_depth_velocity", 1.0) *
            toml_kv("sgs_env_autoconversion_depth_min", 600.0) *
            toml_kv("sgs_env_autoconversion_depth_scale", 500.0) *
            toml_kv("sgs_env_autoconversion_lwp_min", 0.08) *
            toml_kv("sgs_env_autoconversion_lwp_scale", 0.08) *
            toml_kv("sgs_env_autoconversion_stab_min", 0.0) *
            toml_kv("sgs_env_autoconversion_stab_scale", 4.0) *
            toml_kv("sgs_env_autoconversion_temp_min", 273.15),
            job_tag = "wr_w100",
        )
        sw1sm_sim, sw1sm_cfg = build_warmrain_col(
            FT;
            extra_toml =
            toml_kv("sgs_env_autoconversion_depth_velocity", 1.0) *
            toml_kv("sgs_env_autoconversion_depth_min", 600.0) *
            toml_kv("sgs_env_autoconversion_depth_scale", 500.0) *
            toml_kv("sgs_env_autoconversion_lwp_min", 0.08) *
            toml_kv("sgs_env_autoconversion_lwp_scale", 0.08) *
            toml_kv("sgs_env_autoconversion_stab_min", 0.0) *
            toml_kv("sgs_env_autoconversion_stab_scale", 4.0) *
            toml_kv("sgs_env_autoconversion_temp_min", 0.0),
            job_tag = "wr_sw1sm",
        )
        stab_sim, stab_cfg = build_warmrain_col(
            FT;
            extra_toml =
            toml_kv("sgs_env_autoconversion_depth_velocity", 1.5) *
            toml_kv("sgs_env_autoconversion_depth_min", 600.0) *
            toml_kv("sgs_env_autoconversion_depth_scale", 500.0) *
            toml_kv("sgs_env_autoconversion_lwp_min", 0.08) *
            toml_kv("sgs_env_autoconversion_lwp_scale", 0.08) *
            toml_kv("sgs_env_autoconversion_stab_min", 10.0) *
            toml_kv("sgs_env_autoconversion_stab_scale", 4.0),
            job_tag = "wr_stab",
        )
        eps0_sim, _ = build_warmrain_col(
            FT;
            extra_toml =
            toml_kv("sgs_env_autoconversion_depth_velocity", 1.0e-12) *
            toml_kv("sgs_env_autoconversion_stab_min", 0.0),
            job_tag = "wr_eps0",
        )
        eps10_sim, _ = build_warmrain_col(
            FT;
            extra_toml =
            toml_kv("sgs_env_autoconversion_depth_velocity", 1.0e-12) *
            toml_kv("sgs_env_autoconversion_stab_min", 10.0) *
            toml_kv("sgs_env_autoconversion_stab_scale", 4.0),
            job_tag = "wr_eps10",
        )

        # same_params_type (bits mode), same_AtmosModel_type, isbits, and strict_params = true
        if CP.CLIMA_PARAMS_MODE != "type"
            @test typeof(off_sim.p.params) ===
                  typeof(zero_sim.p.params) ===
                  typeof(w100_sim.p.params) ===
                  typeof(sw1sm_sim.p.params) ===
                  typeof(stab_sim.p.params)
        end
        @test typeof(off_sim.p.atmos) ===
              typeof(w100_sim.p.atmos) ===
              typeof(sw1sm_sim.p.atmos) ===
              typeof(stab_sim.p.atmos)
        @test isbits(CAP.sgs_quadrature_params(stab_sim.p.params))
        mktempdir() do td
            for (tag, cfg) in (
                ("off", off_cfg),
                ("zero", zero_cfg),
                ("w100", w100_cfg),
                ("sw1sm", sw1sm_cfg),
                ("stab", stab_cfg),
            )
                CP.log_parameter_information(
                    cfg.toml_dict,
                    joinpath(td, "$tag.toml");
                    strict = true,
                )
            end
        end

        function eval_deck!(sim_nt, z_lo, z_hi, ql_val; T_fn = nothing)
            (; Y, Y0, p, simulation) = sim_nt
            copyto!(Y, Y0)
            ᶜz = Fields.coordinate_field(Y.c).z
            in_deck = @. (ᶜz > FT(z_lo)) & (ᶜz < FT(z_hi))
            @. Y.c.sgsʲs.:(1).q_lcl = ifelse(in_deck, FT(ql_val), FT(0))
            @. Y.c.ρq_lcl = ifelse(in_deck, Y.c.ρ * FT(ql_val), FT(0))
            fill!(parent(Y.c.ρq_rai), FT(0))
            fill!(parent(Y.c.sgsʲs.:(1).q_rai), FT(0))
            CA.set_precomputed_quantities!(Y, p, simulation.integrator.t)
            # Keep `a1 = ρa1 / ρ1` constant with height so `_shaft_transfer_fractions`
            # introduces zero lateral environment-rain transfer into the updraft.
            @. Y.c.sgsʲs.:(1).ρa = FT(0.05) * p.precomputed.ᶜρʲs.:(1)
            CA.set_precomputed_quantities!(Y, p, simulation.integrator.t)
            fill!(parent(p.precomputed.ᶜu⁰), FT(0))
            fill!(parent(Y.f.sgsʲs.:(1).u₃), FT(0))
            fill!(parent(Y.c.uₕ), FT(0))
            if hasproperty(p.precomputed, :ᶜuʲs)
                fill!(parent(p.precomputed.ᶜuʲs), FT(0))
            end
            if T_fn !== nothing
                T_fn(Y, p)
            end
            CA.step_coupled_microphysics_sedimentation!(Y, p, FT(60))
            ᶜρq_rai_env = @. (
                Y.c.ρq_rai - Y.c.sgsʲs.:(1).ρa * Y.c.sgsʲs.:(1).q_rai
            ) / (Y.c.ρ - Y.c.sgsʲs.:(1).ρa)
            return (
                copy(colvec(ᶜρq_rai_env)),
                copy(colvec(Y.c.sgsʲs.:(1).q_rai)),
            )
        end

        set_theta_lapse!(θ0, γ) =
            (Y, p) -> begin
                thp = CAP.thermodynamics_params(p.params)
                ᶜz = Fields.coordinate_field(Y.c).z
                @. p.precomputed.ᶜT⁰ =
                    (FT(θ0) + FT(γ) * ᶜz) *
                    TD.exner_given_pressure(thp, p.precomputed.ᶜp)
            end
        set_const_T!(Tval) = (_, p) -> fill!(parent(p.precomputed.ᶜT⁰), FT(Tval))

        # 1) Thin warm deck [300, 700] m (H = 400 m < 600 m): exact 0-ULP null
        r0_t, u0_t =
            eval_deck!(off_sim, 300, 700, 6.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        rz_t, uz_t =
            eval_deck!(zero_sim, 300, 700, 6.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        rw_t, uw_t =
            eval_deck!(w100_sim, 300, 700, 6.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        rs_t, us_t =
            eval_deck!(stab_sim, 300, 700, 6.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        rsm_t, usm_t =
            eval_deck!(sw1sm_sim, 300, 700, 6.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        @test isequal(rz_t, r0_t) && isequal(uz_t, u0_t)
        @test isequal(rw_t, r0_t) && isequal(uw_t, u0_t)
        @test isequal(rsm_t, r0_t) && isequal(usm_t, u0_t)
        @test isequal(rs_t, r0_t) && isequal(us_t, u0_t)

        # 2) Supercooled deep deck [200, 1700] m at T⁰ = 260 K, 268 K, and exact T⁰ = 273.15 K:
        #    T_min = 273.15 (w100, stab) is exact 0-ULP null; T_min = 0.0 (sw1sm) activates with 0-ULP updrafts.
        for Tcold in (260.0, 268.0, 273.15)
            r0_c, u0_c = eval_deck!(off_sim, 200, 1700, 5.5e-4; T_fn = set_const_T!(Tcold))
            rw_c, uw_c = eval_deck!(w100_sim, 200, 1700, 5.5e-4; T_fn = set_const_T!(Tcold))
            rsm_c, usm_c =
                eval_deck!(sw1sm_sim, 200, 1700, 5.5e-4; T_fn = set_const_T!(Tcold))
            rs_c, us_c = eval_deck!(stab_sim, 200, 1700, 5.5e-4; T_fn = set_const_T!(Tcold))
            @test isequal(rw_c, r0_c) && isequal(uw_c, u0_c)
            @test isequal(rs_c, r0_c) && isequal(us_c, u0_c)
            @test maximum(rsm_c) > FT(2) * maximum(r0_c)
            @test isequal(usm_c, u0_c)
        end

        # 2b) Deep warm deck (T⁰ = 285 K >= 275.15 K): T_min = 273.15 and T_min = 0.0 are 0-ULP identical.
        rw_warm, uw_warm =
            eval_deck!(w100_sim, 200, 1700, 5.5e-4; T_fn = set_const_T!(285.0))
        rsm_warm, usm_warm =
            eval_deck!(sw1sm_sim, 200, 1700, 5.5e-4; T_fn = set_const_T!(285.0))
        @test isequal(rsm_warm, rw_warm) && isequal(usm_warm, uw_warm)

        # 3) Deep warm deck [200, 1700] m under LOW stability (γ = 0.002 K/m => Δθ_3km = 6 K <= 10 K):
        #    w100 activates strongly; stab12_w150 is exact 0-ULP null!
        r0_ls, u0_ls =
            eval_deck!(off_sim, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(300, 0.002))
        rw_ls, uw_ls =
            eval_deck!(w100_sim, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(300, 0.002))
        rs_ls, us_ls =
            eval_deck!(stab_sim, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(300, 0.002))
        @test maximum(rw_ls) > FT(2) * maximum(r0_ls)
        @test isequal(uw_ls, u0_ls)
        @test isequal(rs_ls, r0_ls) && isequal(us_ls, u0_ls)

        # 4) Deep warm deck [200, 1700] m under HIGH stability (γ = 0.006 K/m => Δθ_3km = 18 K >= 14 K):
        #    both arms activate (stab > w100 since w_H = 1.5 > 1.0), updrafts 0-ULP, w_H -> 0+ continuous!
        r0_hs, u0_hs =
            eval_deck!(off_sim, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        rz_hs, uz_hs =
            eval_deck!(zero_sim, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        rw_hs, uw_hs =
            eval_deck!(w100_sim, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        rs_hs, us_hs =
            eval_deck!(stab_sim, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        re0, ue0 =
            eval_deck!(eps0_sim, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        re10, ue10 =
            eval_deck!(eps10_sim, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(295, 0.006))
        @test isequal(rz_hs, r0_hs) && isequal(uz_hs, u0_hs)
        @test maximum(rw_hs) > FT(2) * maximum(r0_hs)
        @test maximum(rs_hs) > maximum(rw_hs)
        @test isequal(uw_hs, u0_hs) && isequal(us_hs, u0_hs)
        @test isapprox(re0, r0_hs; rtol = FT(1e-6), atol = FT(1e-12))
        @test isapprox(re10, r0_hs; rtol = FT(1e-6), atol = FT(1e-12))
        @test isequal(ue0, u0_hs) && isequal(ue10, u0_hs)

        # 5) 0 B allocation & exact parity for BOTH materialized AND lazy inputs (T_min = 273.15 & 0.0)
        @noinline function _check_alloc_and_lazy_parity!(Y, p)
            cmp = CAP.microphysics_1m_params(p.params)
            thp = CAP.thermodynamics_params(p.params)
            (; ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
            eps_FT = eps(FT)
            ᶜρ⁰_lazy = @. lazy(
                max(
                    eps_FT,
                    TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
                ),
            )
            ᶜql⁰_lazy = CA.ᶜspecific_env_value(CA.@name(q_lcl), Y, p)
            ᶜqi⁰_lazy = CA.ᶜspecific_env_value(CA.@name(q_icl), Y, p)
            ᶜρ⁰ = p.scratch.ᶜtemp_scalar
            ᶜql⁰ = p.scratch.ᶜtemp_scalar_2
            ᶜqi⁰ = p.scratch.ᶜtemp_scalar_3
            ᶜρ⁰ .= ᶜρ⁰_lazy
            ᶜql⁰ .= ᶜql⁰_lazy
            ᶜqi⁰ .= ᶜqi⁰_lazy
            CA.set_env_autoconversion_velocity!(
                p.scratch.ᶜtemp_scalar_7,
                p.scratch.ᶜtemp_scalar_8,
                Y,
                p,
                cmp,
                ᶜρ⁰,
                ᶜql⁰,
                ᶜqi⁰,
            )
            w_mat = copy(colvec(p.scratch.ᶜtemp_scalar_7))
            alloc_mat = @allocated CA.set_env_autoconversion_velocity!(
                p.scratch.ᶜtemp_scalar_7,
                p.scratch.ᶜtemp_scalar_8,
                Y,
                p,
                cmp,
                ᶜρ⁰,
                ᶜql⁰,
                ᶜqi⁰,
            )
            CA.set_env_autoconversion_velocity!(
                p.scratch.ᶜtemp_scalar_7,
                p.scratch.ᶜtemp_scalar_8,
                Y,
                p,
                cmp,
                ᶜρ⁰_lazy,
                ᶜql⁰_lazy,
                ᶜqi⁰_lazy,
            )
            w_lazy = copy(colvec(p.scratch.ᶜtemp_scalar_7))
            alloc_lazy = @allocated CA.set_env_autoconversion_velocity!(
                p.scratch.ᶜtemp_scalar_7,
                p.scratch.ᶜtemp_scalar_8,
                Y,
                p,
                cmp,
                ᶜρ⁰_lazy,
                ᶜql⁰_lazy,
                ᶜqi⁰_lazy,
            )
            return (alloc_mat, alloc_lazy, w_mat, w_lazy)
        end
        for s in (w100_sim, sw1sm_sim, stab_sim, eps0_sim)
            alloc_mat, alloc_lazy, w_mat, w_lazy =
                _check_alloc_and_lazy_parity!(s.Y, s.p)
            @test alloc_mat == 0
            @test isequal(w_lazy, w_mat)
            @test alloc_lazy == 0
        end

        # 6) Confirm microphysics_diagnostics.jl compute_mp1m_source_env path executes cleanly
        src_env = Base.materialize(
            CA.Diagnostics.compute_mp1m_source_env(
                stab_sim.Y,
                stab_sim.p,
                Val(:S_acnv_lcl_rai),
            ),
        )
        @test all(isfinite, colvec(src_env)) && maximum(colvec(src_env)) > FT(0)

        # 7) Substep-mean precip scratch non-collision regression (`n_sub = 4`):
        #    `set_env_autoconversion_velocity!` with Δθ_0 > 0 writes `temp_field_level_4`
        #    and must never clobber `temp_field_level` or `temp_precip_{rain,snow,energy}_level`
        #    (which hold substep-mean `surface_rain_flux`, `surface_snow_flux`, and
        #    precip energy across `PrognosticEDMFX` column-physics substeps).
        let (; Y, Y0, p, simulation) = stab_sim
            copyto!(Y, Y0)
            ᶜz = Fields.coordinate_field(Y.c).z
            in_deck = @. (ᶜz > FT(200)) & (ᶜz < FT(1700))
            @. Y.c.sgsʲs.:(1).q_lcl = ifelse(in_deck, FT(5.5e-4), FT(0))
            @. Y.c.ρq_lcl = ifelse(in_deck, Y.c.ρ * FT(5.5e-4), FT(0))
            fill!(parent(Y.c.ρq_rai), FT(0))
            fill!(parent(Y.c.sgsʲs.:(1).q_rai), FT(0))
            CA.set_precomputed_quantities!(Y, p, simulation.integrator.t)
            @. Y.c.sgsʲs.:(1).ρa = FT(0.05) * p.precomputed.ᶜρʲs.:(1)
            CA.set_precomputed_quantities!(Y, p, simulation.integrator.t)
            set_theta_lapse!(295, 0.006)(Y, p)

            # Sentinel values in substep-mean precip scratch buffers must survive
            # `set_env_autoconversion_velocity!` unchanged at 0 ULP.
            sentinel_1 = FT(0.123456)
            sentinel_2 = FT(0.234567)
            sentinel_3 = FT(0.345678)
            sentinel_4 = FT(0.456789)
            fill!(p.scratch.temp_field_level, sentinel_1)
            fill!(p.scratch.temp_precip_rain_level, sentinel_2)
            fill!(p.scratch.temp_precip_snow_level, sentinel_3)
            fill!(p.scratch.temp_precip_energy_level, sentinel_4)
            cmp = CAP.microphysics_1m_params(p.params)
            ᶜρ⁰ = p.scratch.ᶜtemp_scalar
            ᶜρ⁰ .= Y.c.ρ
            CA.set_env_autoconversion_velocity!(
                p.scratch.ᶜtemp_scalar_7,
                p.scratch.ᶜtemp_scalar_8,
                Y,
                p,
                cmp,
                ᶜρ⁰,
                CA.ᶜspecific_env_value(CA.@name(q_lcl), Y, p),
                CA.ᶜspecific_env_value(CA.@name(q_icl), Y, p),
            )
            @test all(==(sentinel_1), Array(parent(p.scratch.temp_field_level)))
            @test all(==(sentinel_2), Array(parent(p.scratch.temp_precip_rain_level)))
            @test all(==(sentinel_3), Array(parent(p.scratch.temp_precip_snow_level)))
            @test all(==(sentinel_4), Array(parent(p.scratch.temp_precip_energy_level)))

            # Multi-substep (`n_sub = 4`) accumulation matches manual average of
            # per-substep `surface_rain_flux` (no O(1 kg/m²/s) `g_stab_2d` corruption).
            n_sub = 4
            dt_sub = FT(90)
            manual_rain = zeros(FT, size(Array(parent(p.precomputed.surface_rain_flux))))
            for m in 1:n_sub
                CA.step_coupled_microphysics_sedimentation!(Y, p, dt_sub)
                manual_rain .+= Array(parent(p.precomputed.surface_rain_flux)) ./ FT(n_sub)
                CA.accumulate_substep_mean_precip_fluxes!(
                    p,
                    inv(FT(n_sub)),
                    m == 1,
                    m == n_sub,
                )
            end
            got_rain = Array(parent(p.precomputed.surface_rain_flux))
            @test isapprox(got_rain, manual_rain; rtol = FT(1e-5), atol = FT(1e-12))
            @test all(x -> x <= FT(0) && x > FT(-0.05), got_rain)
        end

        # 8) Convective-core gating (g_eq + 3–6 km M_up,mid veto + fused stab*mup):
        #    0-ULP when off, preserves stratiform equilibrium & shallow BL decks,
        #    suppresses deep convective cores, 0 B alloc (materialized + lazy),
        #    n_sub = 4 sentinel non-collision, and negative-param validation.
        let
            sw1_d, sw1_d_cfg = build_warmrain_col(
                FT;
                z_max = 8000.0,
                z_elem = 40,
                extra_toml =
                toml_kv("sgs_env_autoconversion_depth_velocity", 1.0) *
                toml_kv("sgs_env_autoconversion_depth_min", 600.0) *
                toml_kv("sgs_env_autoconversion_depth_scale", 500.0) *
                toml_kv("sgs_env_autoconversion_lwp_min", 0.08) *
                toml_kv("sgs_env_autoconversion_lwp_scale", 0.08) *
                toml_kv("sgs_env_autoconversion_temp_min", 0.0),
                job_tag = "wr_sw1_d",
            )
            eq_d, eq_d_cfg = build_warmrain_col(
                FT;
                z_max = 8000.0,
                z_elem = 40,
                extra_toml =
                toml_kv("sgs_env_autoconversion_depth_velocity", 1.0) *
                toml_kv("sgs_env_autoconversion_depth_min", 600.0) *
                toml_kv("sgs_env_autoconversion_depth_scale", 500.0) *
                toml_kv("sgs_env_autoconversion_lwp_min", 0.08) *
                toml_kv("sgs_env_autoconversion_lwp_scale", 0.08) *
                toml_kv("sgs_env_autoconversion_temp_min", 0.0) *
                toml_kv("sgs_env_autoconversion_eq_power", 2.0),
                job_tag = "wr_eq_d",
            )
            mup_d, mup_d_cfg = build_warmrain_col(
                FT;
                z_max = 8000.0,
                z_elem = 40,
                extra_toml =
                toml_kv("sgs_env_autoconversion_depth_velocity", 1.0) *
                toml_kv("sgs_env_autoconversion_depth_min", 600.0) *
                toml_kv("sgs_env_autoconversion_depth_scale", 500.0) *
                toml_kv("sgs_env_autoconversion_lwp_min", 0.08) *
                toml_kv("sgs_env_autoconversion_lwp_scale", 0.08) *
                toml_kv("sgs_env_autoconversion_temp_min", 0.0) *
                toml_kv("sgs_env_autoconversion_mup_veto", 0.02),
                job_tag = "wr_mup_d",
            )
            both_d, both_d_cfg = build_warmrain_col(
                FT;
                z_max = 8000.0,
                z_elem = 40,
                extra_toml =
                toml_kv("sgs_env_autoconversion_depth_velocity", 1.0) *
                toml_kv("sgs_env_autoconversion_depth_min", 600.0) *
                toml_kv("sgs_env_autoconversion_depth_scale", 500.0) *
                toml_kv("sgs_env_autoconversion_lwp_min", 0.08) *
                toml_kv("sgs_env_autoconversion_lwp_scale", 0.08) *
                toml_kv("sgs_env_autoconversion_temp_min", 0.0) *
                toml_kv("sgs_env_autoconversion_stab_min", 10.0) *
                toml_kv("sgs_env_autoconversion_stab_scale", 4.0) *
                toml_kv("sgs_env_autoconversion_eq_power", 2.0) *
                toml_kv("sgs_env_autoconversion_mup_veto", 0.02),
                job_tag = "wr_both_d",
            )
            off_gated_d, _ = build_warmrain_col(
                FT;
                z_max = 8000.0,
                z_elem = 40,
                extra_toml =
                toml_kv("sgs_env_autoconversion_depth_velocity", 0.0) *
                toml_kv("sgs_env_autoconversion_eq_power", 2.0) *
                toml_kv("sgs_env_autoconversion_mup_veto", 0.02),
                job_tag = "wr_offg_d",
            )
            off_d, _ = build_warmrain_col(
                FT;
                z_max = 8000.0,
                z_elem = 40,
                job_tag = "wr_off_d",
            )

            # same_params_type under bits mode, isbits, strict_params
            if CP.CLIMA_PARAMS_MODE != "type"
                @test typeof(sw1_d.p.params) ===
                      typeof(eq_d.p.params) ===
                      typeof(mup_d.p.params) ===
                      typeof(both_d.p.params)
            end
            @test isbits(CAP.sgs_quadrature_params(both_d.p.params))
            mktempdir() do td
                for (tag, cfg) in (
                    ("sw1_d", sw1_d_cfg),
                    ("eq_d", eq_d_cfg),
                    ("mup_d", mup_d_cfg),
                    ("both_d", both_d_cfg),
                )
                    CP.log_parameter_information(
                        cfg.toml_dict,
                        joinpath(td, "$tag.toml");
                        strict = true,
                    )
                end
            end

            # Negative parameter validation throws ArgumentError
            @test_throws ArgumentError build_warmrain_col(
                FT;
                extra_toml = toml_kv("sgs_env_autoconversion_eq_power", -0.1),
                job_tag = "wr_bad_eq",
            )
            @test_throws ArgumentError build_warmrain_col(
                FT;
                extra_toml = toml_kv("sgs_env_autoconversion_mup_veto", -0.01),
                job_tag = "wr_bad_mup",
            )

            function eval_wmp!(
                sim_nt;
                λ_eq_val = FT(10),
                w_lo = 0.0,
                w_hi = 0.0,
                w_up = FT(0),
                a_up = FT(0.05),
                w_env = FT(0),
            )
                (; Y, Y0, p, simulation) = sim_nt
                copyto!(Y, Y0)
                ᶜz = Fields.coordinate_field(Y.c).z
                ᶠz = Fields.coordinate_field(Y.f).z
                in_deck = @. (ᶜz > FT(200)) & (ᶜz < FT(1700))
                @. Y.c.sgsʲs.:(1).q_lcl = ifelse(in_deck, FT(5.5e-4), FT(0))
                @. Y.c.ρq_lcl = ifelse(in_deck, Y.c.ρ * FT(5.5e-4), FT(0))
                fill!(parent(Y.c.ρq_rai), FT(0))
                fill!(parent(Y.c.sgsʲs.:(1).q_rai), FT(0))
                CA.set_precomputed_quantities!(Y, p, simulation.integrator.t)
                @. Y.c.sgsʲs.:(1).ρa = a_up * p.precomputed.ᶜρʲs.:(1)
                CA.set_precomputed_quantities!(Y, p, simulation.integrator.t)
                set_theta_lapse!(295, 0.006)(Y, p)
                @. p.precomputed.ᶜu⁰ = CA.C123(
                    CA.WVec(
                        ifelse((ᶜz >= FT(w_lo)) & (ᶜz <= FT(w_hi)), w_env, FT(0)),
                    ),
                )
                fill!(parent(Y.c.uₕ), FT(0))
                @. Y.f.sgsʲs.:(1).u₃ = CA.C3(
                    CA.WVec(
                        ifelse((ᶠz >= FT(w_lo)) & (ᶠz <= FT(w_hi)), w_up, FT(0)),
                    ),
                )
                # Control f_neq directly via ᶜsgs_moments.sigma_S & λ_eq
                fill!(parent(p.precomputed.ᶜsgs_moments.sigma_S), FT(1e-3))
                fill!(parent(p.precomputed.ᶜsgs_moments.λ_eq), λ_eq_val)
                cmp = CAP.microphysics_1m_params(p.params)
                ᶜρ⁰ = p.scratch.ᶜtemp_scalar
                ᶜρ⁰ .= Y.c.ρ
                CA.set_env_autoconversion_velocity!(
                    p.scratch.ᶜtemp_scalar_7,
                    p.scratch.ᶜtemp_scalar_8,
                    Y,
                    p,
                    cmp,
                    ᶜρ⁰,
                    CA.ᶜspecific_env_value(CA.@name(q_lcl), Y, p),
                    CA.ᶜspecific_env_value(CA.@name(q_icl), Y, p),
                )
                return copy(colvec(p.scratch.ᶜtemp_scalar_7))
            end

            # 8a) w_H = 0 with p_neq > 0, M_0 > 0 is 0-ULP identical to default-off
            r_off0, u_off0 =
                eval_deck!(off_d, 200, 1700, 5.5e-4; T_fn = set_theta_lapse!(295, 0.006))
            r_offg, u_offg = eval_deck!(
                off_gated_d,
                200,
                1700,
                5.5e-4;
                T_fn = set_theta_lapse!(295, 0.006),
            )
            @test isequal(r_offg, r_off0) && isequal(u_offg, u_off0)

            # 8b) Equilibrium stratiform deck (λ_eq = 10 => f_neq ≈ 0, no mid-trop updraft):
            #     eq_d and mup_d preserve sw1_d deck velocity (~100% preserved)
            w_sw1_eq = eval_wmp!(sw1_d; λ_eq_val = FT(10))
            w_eq_eq = eval_wmp!(eq_d; λ_eq_val = FT(10))
            w_mup_eq = eval_wmp!(mup_d; λ_eq_val = FT(10))
            @test isequal(w_mup_eq, w_sw1_eq)
            @test isapprox(w_eq_eq, w_sw1_eq; rtol = FT(1e-4), atol = FT(1e-6))

            # 8c) Subsaturated convective detrainment (λ_eq = -10 => f_neq ≈ 1):
            #     eq_d suppresses w_depth sharply toward w_base (~0.04 m/s vs ~0.58 m/s)
            w_sw1_detr = eval_wmp!(sw1_d; λ_eq_val = FT(-10))
            w_eq_detr = eval_wmp!(eq_d; λ_eq_val = FT(-10))
            @test maximum(w_sw1_detr) > FT(0.4)
            @test maximum(w_eq_detr) < FT(0.1)

            # 8d) Shallow BL updraft ([500, 2000] m AGL) leaves mup_d 0-ULP identical to sw1_d;
            #     deep mid-trop core ([3000, 6000] m AGL, w_up = 4 m/s) vetoes w_depth strongly!
            w_sw1_sh = eval_wmp!(
                sw1_d;
                λ_eq_val = FT(10),
                w_lo = 500.0,
                w_hi = 2000.0,
                w_up = FT(2.0),
            )
            w_mup_sh = eval_wmp!(
                mup_d;
                λ_eq_val = FT(10),
                w_lo = 500.0,
                w_hi = 2000.0,
                w_up = FT(2.0),
            )
            @test isequal(w_mup_sh, w_sw1_sh)

            w_sw1_dp = eval_wmp!(
                sw1_d;
                λ_eq_val = FT(10),
                w_lo = 3000.0,
                w_hi = 6000.0,
                w_up = FT(4.0),
            )
            w_mup_dp = eval_wmp!(
                mup_d;
                λ_eq_val = FT(10),
                w_lo = 3000.0,
                w_hi = 6000.0,
                w_up = FT(4.0),
            )
            w_both_dp = eval_wmp!(
                both_d;
                λ_eq_val = FT(10),
                w_lo = 3000.0,
                w_hi = 6000.0,
                w_up = FT(4.0),
            )
            @test maximum(w_sw1_dp) > FT(0.4)
            @test maximum(w_mup_dp) < FT(0.05) * maximum(w_sw1_dp)
            # High stability (Δθ_3km = 18 K => g_stab = 1), λ_eq = 10 => both_d matches mup_d!
            @test isapprox(w_both_dp, w_mup_dp; rtol = FT(1e-3), atol = FT(1e-5))

            # 8g) Scale-aware resolved-ascent (a_up = 0, w_env = +0.15 m/s in 3–6 km AGL):
            #     vetoes w_depth cleanly on both mup_d and both_d; subsiding environment
            #     (w_env = -0.15 m/s) in deep core leaves w_mup_dp 0-ULP unchanged (no double-count).
            w_sw1_res = eval_wmp!(
                sw1_d;
                λ_eq_val = FT(10),
                w_lo = 3000.0,
                w_hi = 6000.0,
                w_up = FT(0),
                a_up = FT(0),
                w_env = FT(0.15),
            )
            w_mup_res = eval_wmp!(
                mup_d;
                λ_eq_val = FT(10),
                w_lo = 3000.0,
                w_hi = 6000.0,
                w_up = FT(0),
                a_up = FT(0),
                w_env = FT(0.15),
            )
            w_both_res = eval_wmp!(
                both_d;
                λ_eq_val = FT(10),
                w_lo = 3000.0,
                w_hi = 6000.0,
                w_up = FT(0),
                a_up = FT(0),
                w_env = FT(0.15),
            )
            ᶜz_vec = colvec(Fields.coordinate_field(sw1_d.Y.c).z)
            in_deck_vec = (ᶜz_vec .> FT(200)) .& (ᶜz_vec .< FT(1700))
            @test maximum(w_sw1_res[in_deck_vec]) > FT(0.4)
            @test maximum(w_mup_res[in_deck_vec]) <
                  FT(0.1) * maximum(w_sw1_res[in_deck_vec])
            @test isapprox(w_both_res, w_mup_res; rtol = FT(1e-3), atol = FT(1e-5))
            w_mup_dp_sub = eval_wmp!(
                mup_d;
                λ_eq_val = FT(10),
                w_lo = 3000.0,
                w_hi = 6000.0,
                w_up = FT(4.0),
                w_env = FT(-0.15),
            )
            @test isequal(w_mup_dp_sub, w_mup_dp)

            # 8e) 0 B allocation & lazy parity for eq_d, mup_d, and fused both_d
            for s in (eq_d, mup_d, both_d)
                alloc_mat, alloc_lazy, w_mat, w_lazy =
                    _check_alloc_and_lazy_parity!(s.Y, s.p)
                @test alloc_mat == 0
                @test isequal(w_lazy, w_mat)
                @test alloc_lazy == 0
            end

            # 8f) Multi-substep (n_sub = 4) precip/level scratch sentinel non-collision
            #     for both mup_d (M_0 > 0 alone) and both_d (Δθ_0 > 0 && M_0 > 0 fused)
            for s in (mup_d, both_d)
                (; Y, p) = s
                eval_wmp!(
                    s;
                    λ_eq_val = FT(10),
                    w_lo = 3000.0,
                    w_hi = 6000.0,
                    w_up = FT(2.0),
                )
                s1, s2, s3, s4 = FT(0.111111), FT(0.222222), FT(0.333333), FT(0.444444)
                fill!(p.scratch.temp_field_level, s1)
                fill!(p.scratch.temp_precip_rain_level, s2)
                fill!(p.scratch.temp_precip_snow_level, s3)
                fill!(p.scratch.temp_precip_energy_level, s4)
                cmp = CAP.microphysics_1m_params(p.params)
                ᶜρ⁰ = p.scratch.ᶜtemp_scalar
                ᶜρ⁰ .= Y.c.ρ
                CA.set_env_autoconversion_velocity!(
                    p.scratch.ᶜtemp_scalar_7,
                    p.scratch.ᶜtemp_scalar_8,
                    Y,
                    p,
                    cmp,
                    ᶜρ⁰,
                    CA.ᶜspecific_env_value(CA.@name(q_lcl), Y, p),
                    CA.ᶜspecific_env_value(CA.@name(q_icl), Y, p),
                )
                @test all(==(s1), Array(parent(p.scratch.temp_field_level)))
                @test all(==(s2), Array(parent(p.scratch.temp_precip_rain_level)))
                @test all(==(s3), Array(parent(p.scratch.temp_precip_snow_level)))
                @test all(==(s4), Array(parent(p.scratch.temp_precip_energy_level)))
            end
        end
    end
end

#=
Unit tests for cloud_inhomogeneity.jl: the effective-thickness factor
`χ = exp(E[ln q]) / E[q]` of the in-cloud condensate that scales the water
paths passed to radiation.
=#

using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: Fields
import ClimaParams as CP

@testset "Cloud inhomogeneity: $FT" for FT in (Float32, Float64)
    γ_E = FT(Base.MathConstants.eulergamma)
    rtol_L = FT == Float32 ? FT(1e-5) : FT(1e-8)
    rtol = FT(3e-4)

    @testset "ψ(ν) − ln ν" begin
        L = CA.log_gamma_effective_thickness
        @test L(FT(1)) ≈ -γ_E rtol = rtol_L
        @test L(FT(2)) ≈ 1 - γ_E - log(FT(2)) rtol = rtol_L
        @test L(FT(0.5)) ≈ -γ_E - log(FT(2)) rtol = rtol_L
        @test L(FT(Inf)) == 0
        @test L(FT(1e4)) ≈ -1 / FT(2e4) rtol = FT(1e-3)
        @test L(FT(0.1)) < L(FT(1)) < L(FT(10)) < 0
    end

    @testset "Truncated-Gaussian relative variance" begin
        rv = CA.truncated_gaussian_relative_variance
        # Exact values of v / m² for the positive tail of N(Φ⁻¹(cf), 1).
        @test rv(FT(0)) == 1
        @test rv(FT(1e-4)) ≈ FT(1 / 1.100840) rtol = rtol
        @test rv(FT(0.08)) ≈ FT(1 / 1.302724) rtol = rtol
        @test rv(FT(0.5)) ≈ FT((π - 2) / 2) rtol = rtol
        @test rv(FT(0.92)) ≈ FT(1 / 3.286448) rtol = rtol
        # Continuous on both sides of the tail branch and constant above the
        # upper clamp.
        @test rv(FT(0.00819)) ≈ rv(FT(0.00821)) rtol = FT(1e-3)
        @test rv(FT(1)) == rv(one(FT) - FT(1e-4))
    end

    @testset "Single subdomain" begin
        χ(cf, rv_floor) = CA.cloud_optical_depth_factor(
            cf, one(FT), FT(1e-4), zero(FT), zero(FT), zero(FT), zero(FT),
            rv_floor,
        )
        L = CA.log_gamma_effective_thickness
        # With `rv_floor = 0`, χ is the Gamma factor of the truncated Gaussian.
        @test χ(FT(0.5), FT(0)) ≈ FT(0.732150) rtol = rtol
        @test χ(FT(1e-6), FT(0)) ≈ exp(-γ_E) rtol = FT(0.05)
        # The floor composes multiplicatively with the Gaussian variance.
        rv_floor = FT(0.25)
        rv_tot = (1 + CA.truncated_gaussian_relative_variance(FT(0.5))) *
                 (1 + rv_floor) - 1
        @test χ(FT(0.5), rv_floor) ≈ exp(L(1 / rv_tot)) rtol = rtol
        # Overcast layers keep the floor inhomogeneity, with no jump at the
        # upper clamp of the cloud fraction.
        @test χ(FT(1), rv_floor) < FT(0.9)
        @test χ(FT(1), rv_floor) == χ(one(FT) - FT(1e-4), rv_floor)
        # Independent of the condensate amount; 1 with no condensate.
        @test CA.cloud_optical_depth_factor(
            FT(0.5), one(FT), FT(3e-3), zero(FT), zero(FT), zero(FT), zero(FT),
            rv_floor,
        ) ≈ χ(FT(0.5), rv_floor) rtol = FT(1e-5)
        @test CA.cloud_optical_depth_factor(
            FT(0.5), one(FT), zero(FT), zero(FT), zero(FT), zero(FT), zero(FT),
            rv_floor,
        ) == 1
        @test χ(FT(0), rv_floor) == 1

        cfs = FT[1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.9999]
        for rv_f in (FT(0), rv_floor)
            χs = χ.(cfs, rv_f)
            @test eltype(χs) == FT
            @test all(diff(χs) .> 0)
            @test all(0 .< χs .<= 1)
        end
    end

    @testset "Environment and updraft mixture" begin
        L = CA.log_gamma_effective_thickness
        # Updraft moments as `_updraft_cloud_moments_j!` builds them, with
        # the relative variances `rvs` of the updrafts' in-cloud condensate;
        # `rv = 0` is a homogeneous updraft.
        χ_mix(cf, a_env, q_env, as, qs, rv_floor; rvs = zero(as)) =
            CA.cloud_optical_depth_factor(
                cf, a_env, q_env, sum(as), sum(as .* qs),
                sum(as .* qs .^ 2 .* (1 .+ rvs)),
                sum(as .* (log.(qs) .+ L.(1 ./ rvs))), rv_floor,
            )
        χ_single(cf, rv_floor) = CA.cloud_optical_depth_factor(
            cf, one(FT), FT(1e-4), zero(FT), zero(FT), zero(FT), zero(FT),
            rv_floor,
        )
        # Two homogeneous updrafts (`q_env = 0`, `rv_floor = 0`): the
        # larger of the geometric-mean ratio and the moment-matched Gamma.
        as, qs = FT[0.05, 0.15], FT[1e-3, 4e-3]
        A = sum(as)
        mean_q = sum(as .* qs) / A
        χ_geo = exp(sum(as .* log.(qs)) / A) / mean_q
        rv = sum(as .* qs .^ 2) / A / mean_q^2 - 1
        χ_mom = exp(L(1 / rv))
        @test χ_mix(A, FT(0.8), zero(FT), as, qs, zero(FT)) ≈
              max(χ_geo, χ_mom) rtol = FT(1e-4)
        # Identical homogeneous updrafts give χ = 1.
        @test χ_mix(FT(0.2), FT(0.8), zero(FT), FT[0.1, 0.1], FT[1e-3, 1e-3],
            zero(FT)) ≈ 1 rtol = FT(1e-4)

        rv_floor = FT(0.25)
        # An updraft with trace condensate beside an overcast deck is nearly
        # clear; it barely changes the deck's factor, whereas the geometric
        # mean alone would collapse it.
        a_up, q_trace = FT(0.05), FT(1e-10)
        cf_env = FT(0.9)
        a_env = 1 - a_up
        q_env = cf_env * FT(1e-4)
        cf = a_env * cf_env + a_up
        χ_deck = χ_single(cf_env, rv_floor)
        χ_trace = χ_mix(cf, a_env, q_env, [a_up], [q_trace], rv_floor)
        @test χ_trace > FT(0.85) * χ_deck
        # A small dense updraft core beside a thin environment cloud makes the
        # cell more inhomogeneous than the environment cloud alone, by an
        # amount set by its area (the geometric mean).
        a_core, q_core = FT(0.01), FT(1e-2)
        cf_env = FT(0.5)
        a_env = 1 - a_core
        q_env = cf_env * FT(1e-4)
        cf = a_env * cf_env + a_core
        χ_env = χ_single(cf_env, rv_floor)
        χ_core = χ_mix(cf, a_env, q_env, [a_core], [q_core], rv_floor)
        @test FT(0.2) < χ_core < χ_env
        for args in (
            (FT(0.3), FT(0.9), FT(1e-4), [FT(0.1)], [FT(2e-3)]),
            (FT(0.06), FT(0.94), FT(3e-8), [FT(0.058)], [FT(1e-9)]),
        )
            χ = χ_mix(args..., rv_floor)
            @test χ isa FT
            @test 0 <= χ <= 1
        end
        # An updraft with the in-cloud variance of its partial cover is more
        # inhomogeneous than a homogeneous one of the same area and
        # condensate, and a single such updraft without environment cloud
        # has the Gamma factor of its own relative variance.
        cf_up = FT(0.5)
        rv_up = CA.cloud_condensate_relative_variance(cf_up, rv_floor)
        @test CA._updraft_relative_variance(
            cf_up, rv_floor, CA.NonEquilibriumMicrophysics1M(),
        ) == rv_up
        @test CA._updraft_relative_variance(
            cf_up, rv_floor, CA.EquilibriumMicrophysics0M(),
        ) == rv_floor
        a_up, q_up = FT(0.1), FT(2e-3)
        a_env = 1 - a_up
        cf = a_env * FT(0.3) + a_up * cf_up
        χ_hom = χ_mix(cf, a_env, FT(1e-4), [a_up * cf_up], [q_up], rv_floor)
        χ_tg = χ_mix(
            cf, a_env, FT(1e-4), [a_up * cf_up], [q_up], rv_floor;
            rvs = [rv_up],
        )
        @test χ_tg < χ_hom
        @test χ_mix(
            a_up * cf_up, a_env, zero(FT), [a_up * cf_up], [q_up], rv_floor;
            rvs = [rv_up],
        ) ≈ exp(L(1 / rv_up)) rtol = FT(1e-4)
    end

    @testset "Boutle (2014) + Hill (2015) B1_obs_total closure" begin
        L = CA.log_gamma_effective_thickness

        # Parameter defaults, TOML string parsing, validation, and isbits safety
        p_def = CA.ClimaAtmosParameters(CP.create_toml_dict(FT))
        @test CAP.cloud_inhomogeneity_model(p_def) ===
              CAP.TruncatedGaussianInhomogeneity
        @test isbitstype(typeof(CAP.sgs_quadrature_params(p_def)))

        for (mode_str, expected_enum) in (
            ("truncated_gaussian", CAP.TruncatedGaussianInhomogeneity),
            ("boutle2014", CAP.Boutle2014Inhomogeneity),
            ("boutle2014_phase", CAP.Boutle2014PhaseInhomogeneity),
        )
            td = CP.create_toml_dict(FT)
            td.data["cloud_inhomogeneity_model"] =
                Dict{String, Any}("value" => mode_str, "type" => "string")
            p_m = CA.ClimaAtmosParameters(td)
            @test CAP.cloud_inhomogeneity_model(p_m) === expected_enum
        end

        td_bad = CP.create_toml_dict(FT)
        td_bad.data["cloud_inhomogeneity_model"] =
            Dict{String, Any}("value" => "invalid_mode", "type" => "string")
        @test_throws ArgumentError CA.ClimaAtmosParameters(td_bad)

        # Exact Boutle (2014) + Hill (2015) numerical bounds at 192.1 km (h16)
        dx192 = FT(192.1)
        f_ov = CA.boutle2014_fsd(dx192, one(FT))
        @test f_ov ≈ FT(0.3331) rtol = FT(5e-3)
        χ_ov = CA.boutle2014_optical_depth_factor(
            one(FT), FT(1e-4), zero(FT), zero(FT), dx192, Val(false),
        )
        @test χ_ov ≈ FT(0.945) rtol = FT(5e-3)

        # Sweep all (c, f_up) on [1e-4, 1] x [0, 1]: Gate 0 min(χ) >= 0.208 at 192.1 km
        cfs = FT[1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.12, 0.2, 0.5, 0.8, 0.95, 1.0]
        f_env_max = maximum(c -> CA.boutle2014_fsd(dx192, c), cfs)
        @test f_env_max ≈ FT(1.033) rtol = FT(1e-2)
        min_χ_192 = minimum(
            CA.boutle2014_optical_depth_factor(
                c, FT(1e-4), zero(FT), f_up * c, dx192, Val(false),
            ) for c in cfs for f_up in (FT(0), FT(0.5), FT(1))
        )
        @test min_χ_192 >= FT(0.207)
        @test min_χ_192 ≈ FT(0.208) rtol = FT(1e-2)

        # 139.7 km (h22) bound >= 0.242 and small-scale limit Δx -> 0 => χ -> 1
        dx140 = FT(139.7)
        min_χ_140 = minimum(
            CA.boutle2014_optical_depth_factor(
                c, FT(1e-4), zero(FT), c, dx140, Val(false),
            ) for c in cfs
        )
        @test min_χ_140 >= FT(0.241)
        @test CA.boutle2014_optical_depth_factor(
            FT(0.2), FT(1e-4), zero(FT), zero(FT), FT(0.01), Val(false),
        ) > FT(0.99)

        # Clear cell / zero condensate => exact 1
        @test CA.boutle2014_optical_depth_factor(
            zero(FT), FT(1e-4), zero(FT), zero(FT), dx192, Val(false),
        ) === one(FT)
        @test CA.boutle2014_optical_depth_factor(
            FT(0.5), zero(FT), zero(FT), zero(FT), dx192, Val(false),
        ) === one(FT)

        # Phase variant: pure liquid matches full (0 ULP even at tiny q_l = 1e-10),
        # pure ice matches Shonk et al. (2010) FSD = 0.75 (rv = 0.5625)
        χ_liq_full = CA.boutle2014_optical_depth_factor(
            FT(0.3), FT(1e-10), zero(FT), FT(0.1), dx192, Val(false),
        )
        χ_liq_phase = CA.boutle2014_optical_depth_factor(
            FT(0.3), FT(1e-10), zero(FT), FT(0.1), dx192, Val(true),
        )
        @test χ_liq_phase === χ_liq_full
        χ_ice_phase = CA.boutle2014_optical_depth_factor(
            FT(0.3), zero(FT), FT(1e-5), FT(0.1), dx192, Val(true),
        )
        @test χ_ice_phase ≈ exp(L(inv(FT(0.5625)))) rtol = FT(1e-5)

        # Zero-allocation scalar kernel & type stability
        alloc_b1 = let cf = FT(0.25), ql = FT(2e-4), qi = FT(5e-5), aup = FT(0.05)
            f() = CA.boutle2014_optical_depth_factor(cf, ql, qi, aup, dx192, Val(true))
            @test f() isa FT
            @allocated f()
        end
        @test alloc_b1 == 0
    end
end

@testset "B1_obs_total ColumnSpace 0-ULP and 3D sphere 1M/0M dispatch" begin
    function make_b1_sim(config_mode::String, mp_mode::String, inhom_mode::String)
        mktempdir() do tmpdir
            toml_path = joinpath(tmpdir, "b1.toml")
            write(
                toml_path,
                """
                [cloud_inhomogeneity_model]
                value = "$(inhom_mode)"
                type = "string"
                """,
            )
            d = Dict{String, Any}(
                "config" => config_mode,
                "FLOAT_TYPE" => "Float32",
                "z_elem" => 12,
                "z_max" => 15000.0,
                "z_stretch" => false,
                "dt" => "180secs",
                "t_end" => "180secs",
                "ode_algo" => "ARS222",
                "rad" => "allsky",
                "cloud_model" => "quadrature",
                "microphysics_model" => mp_mode,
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
                "implicit_diffusion" => true,
                "toml" => [toml_path],
                "output_default_diagnostics" => false,
                "output_dir" => joinpath(tmpdir, "out"),
            )
            if config_mode == "sphere"
                d["h_elem"] = 16
                d["initial_condition"] = "MoistBaroclinicWave"
                d["surface_setup"] = "DefaultExchangeCoefficients"
            else
                d["initial_condition"] = "TRMM_LBA"
                d["surface_setup"] = "TRMM_LBA"
            end
            return CA.get_simulation(CA.AtmosConfig(d; job_id = "b1_unit"))
        end
    end

    # 1. ColumnSpace (Δx_h = Inf): exact 0-ULP fallback to truncated_gaussian
    sim_col_tg = make_b1_sim("column", "1M", "truncated_gaussian")
    sim_col_b1 = make_b1_sim("column", "1M", "boutle2014")
    sim_col_ph = make_b1_sim("column", "1M", "boutle2014_phase")
    for sim in (sim_col_tg, sim_col_b1, sim_col_ph)
        Y, p, t = sim.integrator.u, sim.integrator.p, sim.integrator.t
        @. Y.c.sgsʲs.:(1).ρa = Float32(0.04) * Y.c.ρ
        @. Y.c.sgsʲs.:(1).q_lcl = Float32(5e-4)
        @. Y.c.ρq_lcl = Float32(2e-4) * Y.c.ρ
        @. Y.c.ρq_icl = Float32(1e-4) * Y.c.ρ
        CA.set_precomputed_quantities!(Y, p, t)
        @. p.precomputed.ᶜcloud_fraction = Float32(0.35)
        CA.set_sw_cloud_optical_depth_factor!(Y, p)
    end
    χ_col_tg =
        Array(parent(sim_col_tg.integrator.p.radiation.ᶜsw_cloud_optical_depth_factor))
    χ_col_b1 =
        Array(parent(sim_col_b1.integrator.p.radiation.ᶜsw_cloud_optical_depth_factor))
    χ_col_ph =
        Array(parent(sim_col_ph.integrator.p.radiation.ᶜsw_cloud_optical_depth_factor))
    @test χ_col_b1 == χ_col_tg
    @test χ_col_ph == χ_col_tg

    # 2. 3D sphere (h_elem=16, Δx_h ≈ 192.1 km): BOTH 1M and 0M (#1783 guard!)
    for mp_mode in ("1M", "0M")
        sim_b1 = make_b1_sim("sphere", mp_mode, "boutle2014")
        sim_ph = make_b1_sim("sphere", mp_mode, "boutle2014_phase")
        for sim in (sim_b1, sim_ph)
            Y, p, t = sim.integrator.u, sim.integrator.p, sim.integrator.t
            @. Y.c.sgsʲs.:(1).ρa = Float32(0.03) * Y.c.ρ
            if mp_mode == "1M"
                @. Y.c.sgsʲs.:(1).q_lcl = Float32(4e-4)
                @. Y.c.ρq_lcl = Float32(1e-4) * Y.c.ρ
                @. Y.c.ρq_icl = Float32(1e-4) * Y.c.ρ
            end
            CA.set_precomputed_quantities!(Y, p, t)
            if mp_mode == "0M"
                @. p.precomputed.ᶜq_liq = Float32(1e-4)
                @. p.precomputed.ᶜq_ice = Float32(1e-4)
            end
            @. p.precomputed.ᶜcloud_fraction = Float32(0.25)
            CA.set_sw_cloud_optical_depth_factor!(Y, p)
        end
        χ_b1 = Array(parent(sim_b1.integrator.p.radiation.ᶜsw_cloud_optical_depth_factor))
        χ_ph = Array(parent(sim_ph.integrator.p.radiation.ᶜsw_cloud_optical_depth_factor))
        @test all(isfinite, χ_b1)
        @test all(isfinite, χ_ph)
        @test minimum(χ_b1) >= Float32(0.207)
        @test minimum(χ_ph) >= Float32(0.207)
        @test maximum(χ_b1) <= Float32(1.0)
        @test maximum(χ_ph) <= Float32(1.0)
        # Mixed liquid+ice phase variant is more homogeneous than full Boutle at c=0.25
        @test (sum(χ_ph .- χ_b1) / length(χ_b1)) > Float32(0.01)
    end
end

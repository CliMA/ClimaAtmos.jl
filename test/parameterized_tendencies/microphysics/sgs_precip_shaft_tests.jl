using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore.CommonSpaces as CommonSpaces
import ClimaCore.Fields as Fields
import ClimaCore.MatrixFields as MatrixFields
import ClimaCore.MatrixFields: @name
import ClimaParams as CP
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.Parameters as CMP
import Thermodynamics as TD

function _params_with_overrides(FT, pairs; microphysics_model = CA.DryModel())
    toml_path = tempname() * ".toml"
    open(toml_path, "w") do io
        for (k, v) in pairs
            println(io, "[$k]\nvalue = $(Float64(v))\ntype = \"float\"\n")
        end
    end
    try
        td = CP.create_toml_dict(FT; override_file = toml_path)
        return CA.ClimaAtmosParameters(td; microphysics_model)
    finally
        rm(toml_path; force = true)
    end
end

@testset "SGS precipitation overlap & species-separated shaft placement (A1+B2b)" begin
    @testset "Parameters and config parsing" begin
        for FT in (Float32, Float64)
            sgs = CA.SGSQuadratureParameters(FT)
            @test CAP.sgs_snow_incloud_fraction(sgs) == FT(-1)
            @test CAP.sgs_precip_overlap_length(sgs) == FT(Inf)

            # Valid overrides
            sgs_ok = CA.SGSQuadratureParameters(
                FT,
                (;
                    sgs_precip_incloud_fraction = FT(0.85),
                    sgs_snow_incloud_fraction = FT(0.55),
                    sgs_precip_overlap_length = FT(5000),
                ),
            )
            @test CAP.sgs_snow_incloud_fraction(sgs_ok) == FT(0.55)
            @test CAP.sgs_precip_overlap_length(sgs_ok) == FT(5000)

            # Invalid overrides
            for bad in (FT(-0.5), FT(-2), FT(1.1), FT(NaN), FT(Inf))
                @test_throws ArgumentError CA.SGSQuadratureParameters(
                    FT, (; sgs_snow_incloud_fraction = bad),
                )
            end
            for bad in (FT(0), FT(-100), FT(-Inf), FT(NaN))
                @test_throws ArgumentError CA.SGSQuadratureParameters(
                    FT, (; sgs_precip_overlap_length = bad),
                )
            end

            # sgs_microphysics_options: β_rai = 0, β_sno > 0 must require floor > 0
            ps_sno_only_bad = _params_with_overrides(
                FT,
                (
                    "sgs_precip_incloud_fraction" => 0.0,
                    "sgs_snow_incloud_fraction" => 0.55,
                    "sgs_precip_fraction_floor" => 0.0,
                ),
            )
            @test_throws ErrorException CA.sgs_microphysics_options(ps_sno_only_bad)

            ps_sno_only_ok = _params_with_overrides(
                FT,
                (
                    "sgs_precip_incloud_fraction" => 0.0,
                    "sgs_snow_incloud_fraction" => 0.55,
                    "sgs_precip_fraction_floor" => 0.05,
                ),
            )
            opts_so = CA.sgs_microphysics_options(ps_sno_only_ok)
            @test opts_so.precip_incloud_fraction == FT(0)
            @test opts_so.snow_incloud_fraction == FT(0.55)
            water_q = CA.AtmosWater(;
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                sgs_quadrature = CA.SGSQuadrature(FT; quadrature_order = 3),
            )
            sh_so = CA.precip_shaft_options(water_q, ps_sno_only_ok)
            @test sh_so.shaft_placement === true
            @test sh_so.β_rai == FT(0)
            @test sh_so.β_sno == FT(0.55)
        end

        @test CA.AtmosWater().sgs_precip_overlap_mode === CA.LevelDecayPrecipOverlap()
        for (str, T) in (
            ("level_decay", CA.LevelDecayPrecipOverlap),
            ("flux_ratio", CA.FluxRatioPrecipOverlap),
            ("height_decay", CA.HeightDecayPrecipOverlap),
        )
            cfg = CA.AtmosConfig(
                Dict{String, Any}(
                    "config" => "column",
                    "sgs_precip_overlap_mode" => str,
                    "output_default_diagnostics" => false,
                );
                job_id = "test_ov_$(str)",
            )
            params = CA.ClimaAtmosParameters(cfg.toml_dict)
            w = CA.AtmosWater(cfg, params, Float64)
            @test w.sgs_precip_overlap_mode isa T
        end
    end

    @testset "Species-separated microphysics_tendencies_1m parity & conservation" begin
        for FT in (Float32, Float64)
            mp_model = CA.NonEquilibriumMicrophysics1M(;
                snow_deposition_sublimation = CMP.DepositionAndSublimation(),
            )
            ps_def = _params_with_overrides(
                FT,
                (
                    "sgs_precip_incloud_fraction" => 0.55,
                    "sgs_snow_incloud_fraction" => -1.0,
                    "sgs_precip_fraction_floor" => 0.21,
                );
                microphysics_model = mp_model,
            )
            ps_eq = _params_with_overrides(
                FT,
                (
                    "sgs_precip_incloud_fraction" => 0.55,
                    "sgs_snow_incloud_fraction" => 0.55,
                    "sgs_precip_fraction_floor" => 0.21,
                );
                microphysics_model = mp_model,
            )
            ps_sep = _params_with_overrides(
                FT,
                (
                    "sgs_precip_incloud_fraction" => 0.95,
                    "sgs_snow_incloud_fraction" => 0.55,
                    "sgs_precip_fraction_floor" => 0.02,
                );
                microphysics_model = mp_model,
            )
            ps_sno_only = _params_with_overrides(
                FT,
                (
                    "sgs_precip_incloud_fraction" => 0.0,
                    "sgs_snow_incloud_fraction" => 0.55,
                    "sgs_precip_fraction_floor" => 0.05,
                );
                microphysics_model = mp_model,
            )
            cmp = CAP.microphysics_1m_implicit_params(ps_def)
            thp = CAP.thermodynamics_params(ps_def)
            sgs_quad = CA.SGSQuadrature(FT; quadrature_order = 3)
            opts_def = CA.sgs_microphysics_options(ps_def)
            opts_eq = CA.sgs_microphysics_options(ps_eq)
            opts_sep = CA.sgs_microphysics_options(ps_sep)
            opts_so = CA.sgs_microphysics_options(ps_sno_only)

            # Warm subsaturated rain-only state (T = 285 K, pure evaporation)
            ρ = FT(1.0)
            T = FT(285)
            w = FT(0.2)
            q_tot = FT(5.0e-3)
            q_lcl = FT(0)
            q_icl = FT(0)
            q_rai = FT(2e-4)
            q_sno = FT(0)
            T′T′ = FT(0.25)
            q′q′ = FT(1e-7)
            corr_Tq = FT(-0.5)
            α = FT(1)
            dt = FT(180)
            nsubs = 3
            λ = TD.liquid_fraction(thp, T, q_lcl, q_icl)
            mu_S = q_tot - TD.q_vap_saturation(thp, T, ρ)
            moments = CA._compute_sgs_moments(
                thp, ρ, T, q_tot, q_lcl + q_icl, sgs_quad, T′T′, q′q′, corr_Tq, α,
                q_tot - q_rai - q_sno,
            )
            a_p = FT(0.08)

            t_def = @inferred CA.microphysics_tendencies_1m(
                BMT.Microphysics1Moment(), sgs_quad, cmp, thp, ρ, T, w, q_tot,
                q_lcl, q_icl, q_rai, q_sno, T′T′, q′q′, corr_Tq,
                moments, α, dt, nsubs, λ, mu_S, a_p, opts_def,
            )
            t_eq = @inferred CA.microphysics_tendencies_1m(
                BMT.Microphysics1Moment(), sgs_quad, cmp, thp, ρ, T, w, q_tot,
                q_lcl, q_icl, q_rai, q_sno, T′T′, q′q′, corr_Tq,
                moments, α, dt, nsubs, λ, mu_S, a_p, opts_eq,
            )
            # 0-ULP parity between -1 inherit sentinel and explicit equal β_sno
            @test t_def === t_eq

            # Species-separated confinement (β_rai=0.95, a_floor=0.02) weakens warm rain evap
            t_sep = @inferred CA.microphysics_tendencies_1m(
                BMT.Microphysics1Moment(), sgs_quad, cmp, thp, ρ, T, w, q_tot,
                q_lcl, q_icl, q_rai, q_sno, T′T′, q′q′, corr_Tq,
                moments, α, dt, nsubs, λ, mu_S, a_p, opts_sep,
            )
            @test t_sep.dq_rai_dt < zero(FT)
            @test t_def.dq_rai_dt < zero(FT)
            @test abs(t_sep.dq_rai_dt) < abs(t_def.dq_rai_dt)

            # Cold subsaturated snow-only state: β_rai = 0, β_sno = 0.55 must
            # activate shaft rule (verifying all 4 β_max > 0 guards)
            ρ_c = FT(0.7)
            T_c = FT(255)
            q_tot_c = FT(4.0e-4)
            q_sno_c = FT(2.0e-4)
            λ_c = TD.liquid_fraction(thp, T_c, zero(FT), zero(FT))
            mu_S_c = q_tot_c - TD.q_vap_saturation(thp, T_c, ρ_c)
            moments_c = CA._compute_sgs_moments(
                thp, ρ_c, T_c, q_tot_c, zero(FT), sgs_quad, T′T′, FT(1e-9), corr_Tq, α,
                q_tot_c - q_sno_c,
            )
            t_so = @inferred CA.microphysics_tendencies_1m(
                BMT.Microphysics1Moment(), sgs_quad, cmp, thp, ρ_c, T_c, w, q_tot_c,
                zero(FT), zero(FT), zero(FT), q_sno_c, T′T′, FT(1e-9), corr_Tq,
                moments_c, α, dt, nsubs, λ_c, mu_S_c, a_p, opts_so,
            )
            t_unif = @inferred CA.microphysics_tendencies_1m(
                BMT.Microphysics1Moment(), sgs_quad, cmp, thp, ρ_c, T_c, w, q_tot_c,
                zero(FT), zero(FT), zero(FT), q_sno_c, T′T′, FT(1e-9), corr_Tq,
                moments_c, α, dt, nsubs, λ_c, mu_S_c, a_p,
                CA.SGSMicrophysicsOptions(;
                    ξ_liq = FT(0),
                    ξ_ice = FT(0),
                    precip_incloud_fraction = FT(0),
                    snow_incloud_fraction = FT(0),
                    precip_frac_floor = FT(0.05),
                ),
            )
            @test t_so.dq_sno_dt < zero(FT)
            @test t_so.dq_sno_dt != t_unif.dq_sno_dt

            # Exact node-mean placement conservation for arbitrary β_rai != β_sno
            for shaft_f in (FT(0.02), FT(0.15), FT(0.5), FT(0.9))
                for β in (FT(0), FT(0.55), FT(0.85), FT(1))
                    φ_in = CA.sgs_placement_factor(β, one(FT), shaft_f)
                    φ_out = CA.sgs_placement_factor(β, zero(FT), shaft_f)
                    @test shaft_f * φ_in + (one(FT) - shaft_f) * φ_out ≈ one(FT) atol =
                        10 * eps(FT)
                end
            end
        end
    end

    @testset "_precip_fraction_flux_ratio_sweep! & _precip_fraction_height_decay_sweep!" begin
        for FT in (Float32, Float64)
            space = CommonSpaces.ColumnSpace(;
                z_elem = 6,
                z_min = FT(0),
                z_max = FT(6000),
                staggering = CommonSpaces.CellCenter(),
            )
            ᶜa_p = zeros(FT, space)
            ᶜcf = zeros(FT, space)
            ᶜqp = zeros(FT, space)
            ᶜF0 = zeros(FT, space)
            q_min = FT(1e-12)

            parent(ᶜcf)[:] .= FT[0.0, 0.2, 0.9, 0.0, 0.0, 0.8]
            parent(ᶜqp)[:] .= FT[1e-6, 1e-6, 0.0, 1e-6, 1e-6, 1e-6]
            parent(ᶜF0)[:] .= FT[4e-8, 2e-8, 0.0, 5e-8, 1e-7, 1e-7]

            CA._precip_fraction_flux_ratio_sweep!(ᶜa_p, ᶜcf, ᶜqp, ᶜF0, q_min)
            vals = vec(Array(parent(ᶜa_p)))
            @test all(isfinite, vals)
            @test vals[6] == FT(0.8)
            @test vals[5] ≈ FT(0.8) rtol = 10 * eps(FT)
            @test vals[4] ≈ FT(0.4) rtol = 10 * eps(FT)
            @test vals[3] == zero(FT)
            @test vals[2] == FT(0.2)
            @test vals[1] ≈ FT(0.2) rtol = 10 * eps(FT)

            # 0 / 0 safety when F0 == 0 everywhere but qp > q_min
            parent(ᶜF0)[:] .= zero(FT)
            CA._precip_fraction_flux_ratio_sweep!(ᶜa_p, ᶜcf, ᶜqp, ᶜF0, q_min)
            vals0 = vec(Array(parent(ᶜa_p)))
            @test all(isfinite, vals0)
            @test vals0[6] == FT(0.8)
            @test vals0[5] == zero(FT)

            # height_decay sweep: exact exp(-dz / L) and L = Inf matches f_decay = 1
            ᶜz = Fields.coordinate_field(space).z
            parent(ᶜcf)[:] .= FT[0.0, 0.0, 0.0, 0.0, 0.0, 0.8]
            parent(ᶜqp)[:] .= FT(1e-5)
            L = FT(5000)
            CA._precip_fraction_height_decay_sweep!(ᶜa_p, ᶜcf, ᶜqp, ᶜz, inv(L), q_min)
            vh = vec(Array(parent(ᶜa_p)))
            zv = vec(Array(parent(ᶜz)))
            for k in 1:6
                @test vh[k] ≈ FT(0.8) * exp(-(zv[6] - zv[k]) / L) rtol = 50 * eps(FT)
            end

            ᶜa_inf = zeros(FT, space)
            ᶜa_lvl = zeros(FT, space)
            CA._precip_fraction_height_decay_sweep!(ᶜa_inf, ᶜcf, ᶜqp, ᶜz, zero(FT), q_min)
            CA._precip_fraction_sweep!(ᶜa_lvl, ᶜcf, ᶜqp, one(FT), q_min)
            @test Array(parent(ᶜa_inf)) == Array(parent(ᶜa_lvl))
        end
    end

    @testset "Coupled 1D EDMFX + P4v2 + A1B2b flux_ratio integration & 0-ULP default-off" begin
        function build_1d_a1b2b(mode::String, β_rai, β_sno, a_floor, c_dd; mp = "1M")
            toml_path = tempname() * ".toml"
            write(
                toml_path,
                """
                [sgs_precip_incloud_fraction]
                value = $(β_rai)
                type = "float"

                [sgs_snow_incloud_fraction]
                value = $(β_sno)
                type = "float"

                [sgs_precip_fraction_floor]
                value = $(a_floor)
                type = "float"

                [sgs_precip_overlap_decay]
                value = 0.9
                type = "float"

                [edmf_physical_downdraft_coeff]
                value = $(c_dd)
                type = "float"
                """,
            )
            cfg = CA.AtmosConfig(
                Dict{String, Any}(
                    "initial_condition" => "TRMM_LBA",
                    "FLOAT_TYPE" => "Float32",
                    "config" => "column",
                    "turbconv" => "prognostic_edmfx",
                    "edmfx_entr_model" => "Generalized",
                    "edmfx_detr_model" => "Generalized",
                    "edmfx_sgs_mass_flux" => true,
                    "edmfx_sgs_diffusive_flux" => true,
                    "edmfx_nh_pressure" => true,
                    "implicit_diffusion" => true,
                    "prognostic_tke" => true,
                    "microphysics_model" => mp,
                    "implicit_microphysics" => true,
                    "sgs_precip_overlap_mode" => mode,
                    "z_max" => 15000.0,
                    "z_elem" => 24,
                    "z_stretch" => false,
                    "dt" => "180secs",
                    "t_end" => "360secs",
                    "ode_algo" => "ARS222",
                    "output_default_diagnostics" => false,
                    "toml" => [toml_path],
                );
                job_id = "a1b2b_$(mode)_$(mp)",
            )
            try
                sim = CA.get_simulation(cfg)
                return sim.integrator.u, sim.integrator.p, sim.integrator.t
            finally
                rm(toml_path; force = true)
            end
        end

        # 0-ULP parity: level_decay + β_sno=-1 vs β_sno=0.55
        Y0, p0, t0 = build_1d_a1b2b("level_decay", 0.55, -1.0, 0.21, 0.0)
        Y1, p1, t1 = build_1d_a1b2b("level_decay", 0.55, 0.55, 0.21, 0.0)
        Y1 .= Y0
        for (Y, p, t) in ((Y0, p0, t0), (Y1, p1, t1))
            @. Y.c.ρq_rai = Y.c.ρ * 1.0f-4
            @. Y.c.ρq_sno = Y.c.ρ * 1.0f-4
            CA.set_precomputed_quantities!(Y, p, t)
        end
        @test Array(parent(p0.precomputed.ᶜprecip_frac)) ==
              Array(parent(p1.precomputed.ᶜprecip_frac))
        @test Array(parent(p0.precomputed.ᶜwᵣ)) == Array(parent(p1.precomputed.ᶜwᵣ))
        @test Array(parent(p0.precomputed.ᶜwₛ)) == Array(parent(p1.precomputed.ᶜwₛ))
        @test Array(parent(p0.precomputed.ᶜmp_tendency⁰.dq_rai_dt)) ==
              Array(parent(p1.precomputed.ᶜmp_tendency⁰.dq_rai_dt))
        @test Array(parent(p0.precomputed.ᶜmp_tendency⁰.dq_sno_dt)) ==
              Array(parent(p1.precomputed.ᶜmp_tendency⁰.dq_sno_dt))

        # FluxRatio + β_rai=0.85, β_sno=0.55, a_floor=0.02 + P4v2 c_dd=0.4 (#1790 Guard 4)
        Yf, pf, tf = build_1d_a1b2b("flux_ratio", 0.85, 0.55, 0.02, 0.4)
        @. Yf.c.ρq_rai = Yf.c.ρ * 2.0f-4
        @. Yf.c.ρq_sno = Yf.c.ρ * 1.5f-4
        CA.set_precomputed_quantities!(Yf, pf, tf)
        ap_f = Array(parent(pf.precomputed.ᶜprecip_frac))
        sc_f = Array(parent(pf.precomputed.ᶜdd_env_evap_scale))
        @test all(x -> isfinite(x) && 0.0f0 <= x <= 1.0f0, ap_f)
        @test all(x -> isfinite(x) && 0.0f0 <= x <= 1.0f0, sc_f)
        @test all(isfinite, Array(parent(pf.precomputed.ᶜwᵣ)))
        @test all(isfinite, Array(parent(pf.precomputed.ᶜwₛ)))
        @test any(>(0.0f0), Array(parent(pf.precomputed.ᶜwᵣ)))

        # FluxRatio safety under non-1M microphysics (0M config + mock 2M dispatch)
        Y0m, p0m, t0m = build_1d_a1b2b("flux_ratio", 0.85, 0.55, 0.02, 0.0; mp = "0M")
        CA.set_precomputed_quantities!(Y0m, p0m, t0m)
        @test !hasproperty(p0m.precomputed, :ᶜprecip_frac) ||
              all(isfinite, Array(parent(p0m.precomputed.ᶜprecip_frac)))
        # Non-1M dispatch fallback on FluxRatioPrecipOverlap with mock 2M atmos
        p_mock_2m = (;
            atmos = (; microphysics_model = CA.NonEquilibriumMicrophysics2M()),
            params = pf.params,
            precomputed = pf.precomputed,
        )
        CA._set_precip_fraction!(
            CA.FluxRatioPrecipOverlap(), Yf, p_mock_2m, zero(Yf.c.ρ), Yf.c.ρ, 1.0f-12,
        )
        @test all(isfinite, Array(parent(pf.precomputed.ᶜprecip_frac)))
    end
end

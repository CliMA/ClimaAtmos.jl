#=
Unit tests for SGS Quadrature utilities (src/cache/sgs_quadrature.jl)
=#

using Test
using ClimaAtmos

@testset "SGS Quadrature" begin

    @testset "Gauss-Hermite Quadrature" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                # Test order 3
                a, w = ClimaAtmos.gauss_hermite(FT, 3)
                @test length(a) == 3
                @test length(w) == 3
                @test a[2] ≈ FT(0) atol = eps(FT)
                @test a[1] ≈ -a[3]  # symmetry
                @test w[1] ≈ w[3]   # symmetry

                # Test order 5
                a5, w5 = ClimaAtmos.gauss_hermite(FT, 5)
                @test length(a5) == 5
                @test a5[3] ≈ FT(0) atol = eps(FT)

                # Verify integration of x² over Gaussian gives 0.5
                # ∫ x² exp(-x²) dx / √π = 0.5
                integral = sum(w .* a .^ 2) / sqrt(FT(π))
                @test integral ≈ FT(0.5) atol = FT(1e-6)
            end
        end
    end

    @testset "SGSQuadrature Struct" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                # Custom order and distribution
                quad5 = ClimaAtmos.SGSQuadrature(
                    FT;
                    quadrature_order = 5,
                    distribution = ClimaAtmos.GaussianSGS(),
                )
                @test ClimaAtmos.quadrature_order(quad5) == 5
                @test quad5.dist isa ClimaAtmos.GaussianSGS

                # GridMeanSGS: 0th-order quadrature (grid-mean only)
                quad_gridmean =
                    ClimaAtmos.SGSQuadrature(FT; distribution = ClimaAtmos.GridMeanSGS())
                @test ClimaAtmos.quadrature_order(quad_gridmean) == 1  # Always N=1
                @test quad_gridmean.a == (FT(0),)  # Single point at origin
                @test only(quad_gridmean.w) ≈ sqrt(FT(π))  # Weight = sqrt(π)
                @test quad_gridmean.dist isa ClimaAtmos.GridMeanSGS

                # GridMeanSGS ignores quadrature_order argument
                quad_gridmean5 = ClimaAtmos.SGSQuadrature(
                    FT;
                    quadrature_order = 5,
                    distribution = ClimaAtmos.GridMeanSGS(),
                )
                @test ClimaAtmos.quadrature_order(quad_gridmean5) == 1  # Still N=1
            end
        end
    end

    @testset "Variance Limiting" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                # Standard case
                corr_Tq = FT(0.6)
                σ_q, σ_T, corr = ClimaAtmos.sgs_stddevs_and_correlation(
                    FT(1e-6), FT(1.0), corr_Tq,
                )
                @test σ_q >= 0
                @test σ_T >= 0
                @test -1 <= corr <= 1

                # Zero variance
                σ_q0, σ_T0, corr0 = ClimaAtmos.sgs_stddevs_and_correlation(
                    FT(0), FT(0), corr_Tq,
                )
                @test σ_q0 == 0
                @test σ_T0 == 0
            end
        end
    end

    @testset "Correlation Clamping" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                # Correlation within [-1, 1] passes through
                _, _, corr1 = ClimaAtmos.sgs_stddevs_and_correlation(
                    FT(1e-6), FT(1.0), FT(0.5),
                )
                @test corr1 == FT(0.5)

                # Correlation > 1 is clamped
                _, _, corr2 = ClimaAtmos.sgs_stddevs_and_correlation(
                    FT(1e-6), FT(1.0), FT(1.5),
                )
                @test corr2 == FT(1.0)

                # Correlation < -1 is clamped
                _, _, corr3 = ClimaAtmos.sgs_stddevs_and_correlation(
                    FT(1e-6), FT(1.0), FT(-1.5),
                )
                @test corr3 == FT(-1.0)

            end
        end
    end

    @testset "Covariance Transformation Jacobian (∂T_∂θ_li)" begin
        import Thermodynamics as TD
        import ClimaParams as CP

        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                # Setup thermodynamics parameters
                toml_dict = CP.create_toml_dict(FT)
                thermo_params = TD.Parameters.ThermodynamicsParameters(toml_dict)

                # Typical atmospheric values
                T_mean = FT(280.0)
                θ_li_mean = FT(290.0)  # θ > T due to pressure
                θ′θ′ = FT(1.0)  # 1 K² variance
                θ′q′ = FT(1e-4)  # K × kg/kg covariance
                ρ = FT(1.0)  # Air density [kg/m³]
                q_tot = FT(0.005)  # Total water (unsaturated for these conditions)

                @testset "Dry case (no condensate)" begin
                    q_liq = FT(0)
                    q_ice = FT(0)
                    ∂T_∂θ = ClimaAtmos.∂T_∂θ_li(
                        thermo_params, T_mean, θ_li_mean, q_liq, q_ice, q_tot, ρ,
                    )

                    # Compute transformed covariances using the Jacobian
                    T′T′ = ∂T_∂θ^2 * θ′θ′
                    T′q′ = ∂T_∂θ * θ′q′

                    # Exner scaling: ∂T/∂θ ≈ T/θ for dry case (no condensate)
                    Π = T_mean / θ_li_mean
                    @test ∂T_∂θ ≈ Π
                    @test T′T′ ≈ Π^2 * θ′θ′
                    @test T′q′ ≈ Π * θ′q′

                    # T variance should be smaller than θ variance (Π < 1)
                    @test T′T′ < θ′θ′
                end

                @testset "Moist correction (unsaturated)" begin
                    # Unsaturated case: q_tot < q_sat, so dqsat_dT = 0
                    # This simplifies the moist correction formula
                    q_liq = FT(0.003)  # 3 g/kg cloud liquid
                    q_ice = FT(0)
                    q_cond = q_liq + q_ice
                    L_v = TD.Parameters.LH_v0(thermo_params)
                    c_p = TD.Parameters.cp_d(thermo_params)

                    ∂T_∂θ_moist = ClimaAtmos.∂T_∂θ_li(
                        thermo_params, T_mean, θ_li_mean, q_liq, q_ice, q_tot, ρ,
                    )
                    ∂T_∂θ_dry = ClimaAtmos.∂T_∂θ_li(
                        thermo_params, T_mean, θ_li_mean, FT(0), FT(0), q_tot, ρ,
                    )

                    # Moist correction should increase the Jacobian
                    @test ∂T_∂θ_moist > ∂T_∂θ_dry

                    # For unsaturated case, dqsat_dT = 0, so denominator = 1
                    # moist_correction = 1 + L_v * q_cond / (c_p * T)
                    correction = 1 + L_v * q_cond / (c_p * T_mean)
                    @test ∂T_∂θ_moist ≈ correction * ∂T_∂θ_dry
                end

                @testset "Edge cases" begin
                    # Zero condensate
                    ∂T_∂θ_zero = ClimaAtmos.∂T_∂θ_li(
                        thermo_params, T_mean, θ_li_mean, FT(0), FT(0), q_tot, ρ,
                    )
                    @test ∂T_∂θ_zero > FT(0)

                    # With zero variance, transformed variance is also zero
                    @test ∂T_∂θ_zero^2 * FT(0) == FT(0)
                end

                @testset "Type stability" begin
                    ∂T_∂θ = ClimaAtmos.∂T_∂θ_li(
                        thermo_params, T_mean, θ_li_mean, FT(0), FT(0), q_tot, ρ,
                    )
                    @test typeof(∂T_∂θ) == FT
                end
            end
        end
    end

    @testset "Physical Point Computation" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                μ_q = FT(0.01)
                μ_T = FT(300.0)
                σ_q = FT(0.001)
                σ_T = FT(1.0)
                corr = FT(0.5)

                T_min = FT(150.0)
                q_max = FT(1.0)

                # GaussianSGS at χ = 0 should return means
                gauss_t = ClimaAtmos.create_physical_transform(
                    ClimaAtmos.GaussianSGS(), μ_q, μ_T, σ_q, σ_T, corr, T_min, q_max,
                )
                T_hat, q_hat = gauss_t(FT(0), FT(0))
                @test T_hat ≈ μ_T atol = FT(0.1)
                @test q_hat ≈ μ_q atol = FT(0.001)

                # GridMeanSGS always returns grid mean regardless of χ values
                gm_t = ClimaAtmos.create_physical_transform(
                    ClimaAtmos.GridMeanSGS(), μ_q, μ_T, σ_q, σ_T, corr, T_min, q_max,
                )
                T_hat_gm, q_hat_gm = gm_t(FT(999), FT(999))
                @test T_hat_gm == μ_T  # Exact equality, not approximate
                @test q_hat_gm == μ_q  # Exact equality, not approximate
            end
        end
    end

    @testset "AutoBroadcaster Operations" begin
        import ClimaCore.Utilities:
            add_auto_broadcasters, drop_auto_broadcasters
        ab, db = add_auto_broadcasters, drop_auto_broadcasters
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                # Scalars are passed through unwrapped
                @test db(zero(ab(typeof(FT(1.5))))) === FT(0)
                @test db(ab(FT(1)) + ab(FT(2))) === FT(3)
                @test db(ab(FT(2)) * FT(3)) === FT(6)

                # NamedTuples are mapped over elementwise
                nt = (; a = FT(1), b = FT(2))
                @test db(zero(ab(typeof(nt)))) === (; a = FT(0), b = FT(0))
                @test db(ab(nt) + ab(nt)) === (; a = FT(2), b = FT(4))
                @test db(ab(nt) * FT(3)) === (; a = FT(3), b = FT(6))
            end
        end
    end

    @testset "Quadrature Integration" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                quad = ClimaAtmos.SGSQuadrature(FT)

                # Integrate constant function → should return constant
                f_const(T, q) = FT(1)
                μ_q, μ_T = FT(0.01), FT(300.0)
                T′T′, q′q′ = FT(1.0), FT(1e-6)
                corr_Tq = FT(0.6)

                result =
                    ClimaAtmos.integrate_over_sgs(
                        f_const,
                        quad,
                        μ_q,
                        μ_T,
                        q′q′,
                        T′T′,
                        corr_Tq,
                    )
                @test result ≈ FT(1) atol = FT(1e-6)

                # Integrate identity for T → should return mean T
                f_T(T, q) = T
                result_T =
                    ClimaAtmos.integrate_over_sgs(f_T, quad, μ_q, μ_T, q′q′, T′T′, corr_Tq)
                @test result_T ≈ μ_T atol = FT(1.0)

                # NamedTuple return
                f_nt(T, q) = (; val1 = T, val2 = q)
                result_nt =
                    ClimaAtmos.integrate_over_sgs(f_nt, quad, μ_q, μ_T, q′q′, T′T′, corr_Tq)
                @test haskey(result_nt, :val1)
                @test haskey(result_nt, :val2)
            end
        end
    end

    @testset "1M SGS Cell Step" begin
        import StaticArrays as SA
        import Thermodynamics as TD
        import ClimaParams as CP
        import CloudMicrophysics.Parameters as CMP
        import CloudMicrophysics.MicrophysicsSolvers as MS
        using Test: @inferred

        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                toml_dict = CP.create_toml_dict(FT)
                tps = TD.Parameters.ThermodynamicsParameters(toml_dict)
                mp = CMP.Microphysics1MParams(toml_dict)
                quad = ClimaAtmos.SGSQuadrature(FT; quadrature_order = 3)
                opts = ClimaAtmos.SGSMicrophysicsOptions(
                    FT(0), FT(0), FT(0), FT(0.5),
                )
                constraint = MS.FixedDensityEnergy()

                ρ = FT(1.2)
                T_mean = FT(280.0)
                q_lcl_mean = FT(0.0001)
                q_icl_mean = FT(0.00005)
                q_rai = FT(0)
                q_sno = FT(0)
                q_sat_mean = TD.q_vap_saturation(tps, T_mean, ρ)
                q_tot_mean = q_sat_mean + q_lcl_mean + q_icl_mean
                q0 = SA.SVector{4, FT}(q_lcl_mean, q_icl_mean, q_rai, q_sno)
                z4 = zero(q0)
                dt = FT(1.0)

                @testset "Zero Variance = _cell_step_1m" begin
                    mom0 = ClimaAtmos._compute_sgs_moments(
                        tps, ρ, T_mean, q_tot_mean, q_lcl_mean + q_icl_mean,
                        quad, FT(0), FT(0), FT(0), FT(1),
                    )
                    result_sgs = ClimaAtmos._sgs_cell_step_1m(
                        constraint, quad, opts, mp, tps, ρ, T_mean, FT(0),
                        q_tot_mean, q0, z4, z4, FT(0), FT(0), FT(0), mom0,
                        FT(1), FT(1), dt,
                    )
                    result_cell = ClimaAtmos._cell_step_1m(
                        constraint, mp, tps, ρ, T_mean, FT(0), q_tot_mean,
                        q0, z4, z4, dt,
                    )
                    @test result_sgs.q_new ≈ result_cell.q_new rtol = FT(1e-5)
                    @test result_sgs.q_out ≈ result_cell.q_out atol = eps(FT)
                end

                @testset "Variance Effect" begin
                    T′T′ = FT(4.0)
                    q′q′ = FT(1e-5)
                    corr_Tq = FT(0.8)
                    mom_var = ClimaAtmos._compute_sgs_moments(
                        tps, ρ, T_mean, q_tot_mean, q_lcl_mean + q_icl_mean,
                        quad, T′T′, q′q′, corr_Tq, FT(1),
                    )
                    result_var = ClimaAtmos._sgs_cell_step_1m(
                        constraint, quad, opts, mp, tps, ρ, T_mean, FT(0),
                        q_tot_mean, q0, z4, z4, T′T′, q′q′, corr_Tq, mom_var,
                        FT(1), FT(1), dt,
                    )
                    mom0 = ClimaAtmos._compute_sgs_moments(
                        tps, ρ, T_mean, q_tot_mean, q_lcl_mean + q_icl_mean,
                        quad, FT(0), FT(0), FT(0), FT(1),
                    )
                    result_no_var = ClimaAtmos._sgs_cell_step_1m(
                        constraint, quad, opts, mp, tps, ρ, T_mean, FT(0),
                        q_tot_mean, q0, z4, z4, FT(0), FT(0), FT(0), mom0,
                        FT(1), FT(1), dt,
                    )
                    @test all(isfinite, result_var.q_new)
                    @test all(isfinite, result_no_var.q_new)
                    @test all(>=(zero(FT)), result_var.q_new)
                    @test result_var.q_new != result_no_var.q_new
                end

                @testset "Subsaturated Tail Condensation (μ_S < -√3 σ_S)" begin
                    σ_q = FT(1e-3)
                    q_tot_sub = q_sat_mean - FT(2) * σ_q
                    m_sub = ClimaAtmos._compute_sgs_moments(
                        tps, ρ, T_mean, q_tot_sub, FT(0),
                        quad, FT(0), σ_q^2, FT(0), FT(1),
                    )
                    @test q_tot_sub - q_sat_mean < -sqrt(FT(3)) * m_sub.sigma_S
                    @test m_sub.λ_eq == q_tot_sub - q_sat_mean
                    res_sub = ClimaAtmos._sgs_cell_step_1m(
                        constraint, quad, opts, mp, tps, ρ, T_mean, FT(0),
                        q_tot_sub, z4, z4, z4, FT(0), σ_q^2, FT(0), m_sub,
                        FT(1), FT(1), dt,
                    )
                    @test res_sub.q_new[1] + res_sub.q_new[2] > FT(0)
                end

                @testset "Type Stability" begin
                    T′T′ = FT(1.0)
                    q′q′ = FT(1e-6)
                    corr_Tq = FT(0.6)
                    mom = ClimaAtmos._compute_sgs_moments(
                        tps, ρ, T_mean, q_tot_mean, q_lcl_mean + q_icl_mean,
                        quad, T′T′, q′q′, corr_Tq, FT(1),
                    )
                    rule = @inferred ClimaAtmos._compact_conditional_rule(
                        mom.sigma_S, -mom.λ_lagrange, -mom.λ_eq, FT(Inf),
                    )
                    @test rule isa ClimaAtmos._CompactConditionalRule{FT}
                    res = @inferred ClimaAtmos._sgs_cell_step_1m(
                        constraint, quad, opts, mp, tps, ρ, T_mean, FT(0),
                        q_tot_mean, q0, z4, z4, T′T′, q′q′, corr_Tq, mom,
                        FT(1), FT(1), dt,
                    )
                    @test res.q_new isa SA.SVector{4, FT}
                    @test res.q_out isa SA.SVector{4, FT}
                end
            end
        end
    end

    @testset "Sign Convention" begin
        # Verify that quadrature-averaged microphysics tendencies have correct signs.
        # This is critical: the 0M dq_tot_dt should always be ≤ 0 (precipitation is a sink).

        import CloudMicrophysics.Parameters as CMP
        import Thermodynamics as TD
        import ClimaParams as CP

        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                toml_dict = CP.create_toml_dict(FT)

                @testset "0M: dq_tot_dt ≤ 0" begin
                    quad = ClimaAtmos.SGSQuadrature(FT)
                    mp_0m = CMP.Microphysics0MParams(toml_dict)
                    thp = TD.Parameters.ThermodynamicsParameters(toml_dict)

                    ρ = FT(1.0)
                    T_mean = FT(280.0)
                    q_tot_mean = FT(0.015)
                    Φ = FT(5000.0)  # geopotential [J/kg]
                    dt = FT(1.0)

                    # Zero variances (grid-mean evaluation via quadrature)
                    result_zero = ClimaAtmos.microphysics_tendencies_0m(
                        quad, mp_0m, thp, ρ, T_mean, q_tot_mean,
                        FT(0), FT(0), FT(0), Φ, dt,
                    )
                    @test result_zero.dq_tot_dt <= FT(0)
                    @test isfinite(result_zero.dq_tot_dt)
                    @test isfinite(result_zero.e_tot_hlpr)

                    # With variances (SGS fluctuations)
                    result_var = ClimaAtmos.microphysics_tendencies_0m(
                        quad, mp_0m, thp, ρ, T_mean, q_tot_mean,
                        FT(4.0), FT(1e-5), FT(0.6), Φ, dt,
                    )
                    @test result_var.dq_tot_dt <= FT(0)
                    @test isfinite(result_var.dq_tot_dt)
                    @test isfinite(result_var.e_tot_hlpr)

                    # Direct (non-quadrature) evaluation with reasonable condensate
                    q_liq = FT(0.001)
                    q_ice = FT(0.0005)
                    result_direct = ClimaAtmos.microphysics_tendencies_0m(
                        mp_0m, thp, ρ, T_mean, q_tot_mean,
                        q_liq, q_ice, Φ, dt,
                    )
                    @test result_direct.dq_tot_dt <= FT(0)
                    @test isfinite(result_direct.e_tot_hlpr)
                end

                @testset "0M: flux-weighted energy helper" begin
                    # The energy sink reconstructed downstream as
                    # dq_tot_dt · e_tot_hlpr must equal the SGS average of
                    # the per-point product E[dq·e].
                    quad = ClimaAtmos.SGSQuadrature(FT; quadrature_order = 3)
                    mp_0m = CMP.Microphysics0MParams(toml_dict)
                    thp = TD.Parameters.ThermodynamicsParameters(toml_dict)

                    ρ = FT(1.1)
                    Φ = FT(5e4)
                    dt = FT(1.0)
                    corr = FT(0.6)

                    # Mixed-phase, saturated mean with substantial variances:
                    # e_hlpr varies strongly across points, so the covariance
                    # term is large.
                    T_mean = FT(263.0)
                    q_tot_mean =
                        TD.q_vap_saturation(thp, T_mean, ρ) + FT(5e-4)
                    T′T′ = FT(2.0)
                    q′q′ = FT(5e-7)

                    result = ClimaAtmos.microphysics_tendencies_0m(
                        quad, mp_0m, thp, ρ, T_mean, q_tot_mean,
                        T′T′, q′q′, corr, Φ, dt,
                    )
                    # Brute-force reference from the raw evaluator averages
                    # (dt = 1 with q_tot ≫ |dq| keeps the limiter inactive,
                    # so the wrapper's dq matches the raw average).
                    ev = ClimaAtmos.Microphysics0MEvaluator(
                        mp_0m, thp, ρ, T_mean, Φ,
                    )
                    raw = ClimaAtmos.integrate_over_sgs(
                        ev, quad, q_tot_mean, T_mean, q′q′, T′T′, corr,
                    )
                    @test raw.dq_tot_dt < FT(0)  # regime has precipitation
                    @test result.dq_tot_dt ≈ raw.dq_tot_dt rtol = sqrt(eps(FT))
                    @test result.dq_tot_dt * result.e_tot_hlpr ≈ raw.dq_e rtol =
                        sqrt(eps(FT))
                    # The flux-weighted helper is a dq-weighted mean of
                    # per-point helper values, so it stays a physical energy.
                    @test isfinite(result.e_tot_hlpr)

                    # Zero variance: single effective point, so the helper
                    # reduces to the mean-state saturation-adjusted helper.
                    result0 = ClimaAtmos.microphysics_tendencies_0m(
                        quad, mp_0m, thp, ρ, T_mean, q_tot_mean,
                        FT(0), FT(0), FT(0), Φ, dt,
                    )
                    λ_mean = TD.liquid_fraction_ramp(thp, T_mean)
                    sa = ClimaAtmos.SaturationAdjustmentEvaluator(
                        thp, ρ, λ_mean,
                    )(
                        T_mean, q_tot_mean,
                    )
                    e_hlpr_mean =
                        ClimaAtmos.e_tot_0M_precipitation_sources_helper(
                            thp, T_mean, sa.q_liq, sa.q_ice, Φ,
                        )
                    @test result0.e_tot_hlpr ≈ e_hlpr_mean rtol = sqrt(eps(FT))

                    # Subsaturated mean: no quadrature point precipitates, so
                    # the helper is zero and carries no energy.
                    q_dry = TD.q_vap_saturation(thp, T_mean, ρ) - FT(5e-3)
                    for (T′T′_dry, q′q′_dry) in
                        ((FT(0), FT(0)), (FT(2), FT(5e-7)))
                        result_dry = ClimaAtmos.microphysics_tendencies_0m(
                            quad, mp_0m, thp, ρ, T_mean, max(q_dry, FT(0)),
                            T′T′_dry, q′q′_dry, corr, Φ, dt,
                        )
                        @test result_dry.dq_tot_dt == FT(0)
                        @test result_dry.e_tot_hlpr == FT(0)
                        @test result_dry.dq_tot_dt * result_dry.e_tot_hlpr ==
                              FT(0)
                    end
                end
            end
        end
    end

    @testset "Performance Scaling" begin
        # Verify that the computational cost scales as expected with quadrature order
        # and that the direct (non-quadrature) path has negligible overhead vs raw CM0.
        import Thermodynamics as TD
        import ClimaParams as CP
        import CloudMicrophysics.Parameters as CMP
        import CloudMicrophysics.Microphysics0M as CM0
        using ClimaAtmos: microphysics_tendencies_0m

        FT = Float64
        toml_dict = CP.create_toml_dict(FT)
        thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
        mp_0m = CMP.Microphysics0MParams(toml_dict)

        # Shared state
        ρ = FT(1.0)
        T = FT(280.0)
        q_tot = FT(0.015)
        q_lcl = FT(0.001)
        q_icl = FT(0.0005)
        q_rai = FT(0.0001)
        q_sno = FT(0.00005)
        q_liq = q_lcl + q_rai
        q_ice = q_icl + q_sno
        Φ = FT(5000.0)
        T′T′ = FT(1.0)
        q′q′ = FT(1e-6)
        corr_Tq = FT(0.6)
        dt = FT(1.0)

        N_warmup = 100
        N_bench = 10_000
        # The timings that are compared are the shortest of `N_rep`
        # repetitions, which the load of the machine affects least.
        N_rep = 7

        # --- 0M Performance ---
        # We would be getting better measurements with BenchmarkTools, but I did not
        # want to add them to the dependencies.
        @testset "0M Performance" begin
            # Direct CM0 and the non-quadrature wrapper 0M. The repetitions
            # alternate between the two, so that both timings sample the
            # same machine load.
            q_vap_sat = TD.q_vap_saturation(thp, T, ρ)
            for _ in 1:N_warmup
                CM0.remove_precipitation(mp_0m.precip, q_liq, q_ice, q_vap_sat)
                microphysics_tendencies_0m(
                    mp_0m, thp, ρ, T, q_tot, q_liq, q_ice, Φ, dt,
                )
            end
            t_direct_0m = Inf
            t_wrapper_0m = Inf
            for _ in 1:N_rep
                t = @elapsed for _ in 1:N_bench
                    CM0.remove_precipitation(mp_0m.precip, q_liq, q_ice, q_vap_sat)
                end
                t_direct_0m = min(t_direct_0m, t)
                t = @elapsed for _ in 1:N_bench
                    microphysics_tendencies_0m(
                        mp_0m, thp, ρ, T, q_tot, q_liq, q_ice, Φ, dt,
                    )
                end
                t_wrapper_0m = min(t_wrapper_0m, t)
            end

            # 1st-order, 3rd-order, 5th-order quadrature 0M
            timings_0m = Dict{Int, Float64}()
            for order in (1, 3, 5)
                quad = ClimaAtmos.SGSQuadrature(FT; quadrature_order = order)
                for _ in 1:N_warmup
                    microphysics_tendencies_0m(
                        quad, mp_0m, thp, ρ, T, q_tot,
                        T′T′, q′q′, corr_Tq, Φ, dt,
                    )
                end
                timings_0m[order] = Inf
                for _ in 1:N_rep
                    t = @elapsed for _ in 1:N_bench
                        microphysics_tendencies_0m(
                            quad, mp_0m, thp, ρ, T, q_tot,
                            T′T′, q′q′, corr_Tq, Φ, dt,
                        )
                    end
                    timings_0m[order] = min(timings_0m[order], t)
                end
            end

            @info "0M Performance ($(N_bench) calls)" t_direct_0m t_wrapper_0m timings_0m

            # Non-quadrature wrapper cost should be within direct CM0 cost
            @test t_wrapper_0m < 1.1 * t_direct_0m

            # 3-point should not be more expensive than 3*3 * 1-point
            @test timings_0m[3] < 9 * timings_0m[1]
            # 5-point should not be more expensive than 5*5 * 1-point
            @test timings_0m[5] < 25 * timings_0m[1]
        end
    end

end

#=
Unit tests for microphysics_wrappers.jl
Tests wrapper functions for physical correctness, sign convention, and type stability.

Sign convention: all microphysics tendencies representing SINKS should be ≤ 0.
=#

using Test
using ClimaAtmos

import StaticArrays as SA
import Thermodynamics as TD
import CloudMicrophysics as CM
import ClimaParams as CP
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.Microphysics0M as CM0
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

# Import limiters and SGS helpers
import ClimaAtmos: limit_sink, sgs_local_condensate

@testset "Microphysics Wrappers" begin

    @testset "BMT 0M sign convention" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                toml_dict = CP.create_toml_dict(FT)
                mp = CMP.Microphysics0MParams(toml_dict)
                thp = TD.Parameters.ThermodynamicsParameters(toml_dict)

                dt = FT(60.0)  # 1 minute timestep

                @testset "dq_tot_dt is always ≤ 0 (sink)" begin
                    # Condensate present → precipitation removes water (sink)
                    T = FT(280.0)
                    ρ = FT(1.0)
                    q_liq = FT(0.001)
                    q_ice = FT(0.0005)

                    # 3-arg form (condensate threshold)
                    result = BMT.bulk_microphysics_tendencies(
                        BMT.Microphysics0Moment(),
                        mp, thp, T, q_liq, q_ice,
                    )
                    @test result <= FT(0)
                    @test isfinite(result)

                    # 4-arg form (supersaturation threshold)
                    q_vap_sat = TD.q_vap_saturation(thp, T, ρ)
                    result_sat = BMT.bulk_microphysics_tendencies(
                        BMT.Microphysics0Moment(),
                        mp, thp, T, q_liq, q_ice, q_vap_sat,
                    )
                    @test result_sat <= FT(0)
                    @test isfinite(result_sat)
                end

                @testset "dq_tot_dt is zero when no condensate" begin
                    result = BMT.bulk_microphysics_tendencies(
                        BMT.Microphysics0Moment(),
                        mp, thp, FT(280.0), FT(0), FT(0),
                    )
                    @test result == FT(0)
                end

                @testset "limit_sink preserves sign from BMT" begin
                    T = FT(280.0)
                    q_tot = FT(0.015)
                    q_liq = FT(0.001)
                    q_ice = FT(0.0005)

                    bmt_result = BMT.bulk_microphysics_tendencies(
                        BMT.Microphysics0Moment(),
                        mp, thp, T, q_liq, q_ice,
                    )
                    limited = limit_sink(bmt_result, q_tot, dt, 1)

                    # limit_sink should keep the tendency negative (sink)
                    @test limited <= FT(0)

                    # Should not remove more water than available
                    @test limited * dt >= -q_tot

                    # Should be finite
                    @test isfinite(limited)
                end

                @testset "limit_sink with tiny q_tot" begin
                    # Edge case: very small q_tot should limit the magnitude
                    T = FT(280.0)
                    q_tot = FT(1e-6)   # Very small amount
                    q_liq = FT(0.01)   # Large condensate (edge case)
                    q_ice = FT(0)

                    bmt_result = BMT.bulk_microphysics_tendencies(
                        BMT.Microphysics0Moment(),
                        mp, thp, T, q_liq, q_ice,
                    )
                    limited = limit_sink(bmt_result, q_tot, dt, 1)

                    # Should still be a sink
                    @test limited <= FT(0)

                    # Should be limited to available water
                    @test limited * dt >= -q_tot
                end

                @testset "type stability" begin
                    result = BMT.bulk_microphysics_tendencies(
                        BMT.Microphysics0Moment(),
                        mp, thp, FT(280.0), FT(0.001), FT(0.0005),
                    )
                    @test typeof(result) == FT

                    # 4-arg form
                    q_vap_sat = TD.q_vap_saturation(thp, FT(280.0), FT(1.0))
                    result_sat = BMT.bulk_microphysics_tendencies(
                        BMT.Microphysics0Moment(),
                        mp, thp, FT(280.0), FT(0.001), FT(0.0005), q_vap_sat,
                    )
                    @test typeof(result_sat) == FT

                    limited = limit_sink(result, FT(0.01), FT(60.0), 1)
                    @test typeof(limited) == FT
                end
            end
        end
    end

    @testset "BMT 1M sign convention" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                toml_dict = CP.create_toml_dict(FT)
                mp = CMP.Microphysics1MParams(toml_dict;
                    rain_autoconversion = CMP.PrescribedNd(toml_dict),
                )
                thp = TD.Parameters.ThermodynamicsParameters(toml_dict)

                ρ = FT(1.0)
                T = FT(280.0)
                q_tot = FT(0.015)
                q_liq = FT(0.001)
                q_ice = FT(0.0005)
                q_rai = FT(0.0001)
                q_sno = FT(0.00005)
                dt = FT(60.0)

                result = BMT.bulk_microphysics_tendencies(
                    BMT.LinearizedAverage(),
                    BMT.Microphysics1Moment(),
                    mp, thp, ρ, T, FT(0),
                    q_tot, q_liq, q_ice, q_rai, q_sno, dt,
                )

                @testset "return type" begin
                    @test haskey(result, :dq_lcl_dt)
                    @test haskey(result, :dq_icl_dt)
                    @test haskey(result, :dq_rai_dt)
                    @test haskey(result, :dq_sno_dt)
                end

                @testset "finite values" begin
                    @test isfinite(result.dq_lcl_dt)
                    @test isfinite(result.dq_icl_dt)
                    @test isfinite(result.dq_rai_dt)
                    @test isfinite(result.dq_sno_dt)
                end

                @testset "type stability" begin
                    @test typeof(result.dq_lcl_dt) == FT
                    @test typeof(result.dq_icl_dt) == FT
                    @test typeof(result.dq_rai_dt) == FT
                    @test typeof(result.dq_sno_dt) == FT
                end
            end
        end
    end

    @testset "BMT 1M vertical-velocity plumbing" begin
        # CloudMicrophysics 0.44: the Kessler1M rain autoconversion blends its timescale
        # between a stratiform and a convective value with the subdomain vertical velocity
        # (f(w) = w₊² / (w₊² + w₀²), w₊ = max(w, 0), w₀ = 1.5 m/s by default). The
        # ClimaParams defaults set the two values equal (classic Kessler), so `w` must be
        # made active here by giving the stratiform regime a longer timescale. The tests
        # then check that `w` reaches CloudMicrophysics through every 1M wrapper: an
        # updraft (w = 10 m/s) must convert cloud liquid to rain faster than quiescent air
        # (w = 0), and each wrapper must agree with the direct BMT call made with the
        # same `w`.
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                # Stratiform timescale = 1000 s · 10.0 = 10000 s (convective 1000 s).
                toml_dict = CP.create_toml_dict(FT;
                    override_file = Dict(
                        "rain_autoconversion_timescale_stratiform_scale" =>
                            Dict("value" => 10.0, "type" => "float"),
                        "rain_autoconversion_timescale" =>
                            Dict("value" => 1000.0, "type" => "float"),
                    ),
                )
                mp = CMP.Microphysics1MParams(toml_dict)  # default Kessler1M
                thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
                @test mp.processes.rain_autoconversion isa CMP.Kessler1M

                ρ = FT(1.0)
                T = FT(280.0)          # warm: cloud water is liquid
                q_lcl = FT(1.5e-3)     # above the autoconversion threshold
                q_icl = FT(0)
                q_rai = FT(1e-4)
                q_sno = FT(0)
                q_tot = TD.q_vap_saturation(thp, T, ρ) + q_lcl + q_rai  # saturated
                dt = FT(60.0)
                nsubs = 1
                w_rest = FT(0)
                w_up = FT(10)

                # Reference: direct coupled step with the two velocities
                q0 = SA.SVector{4, FT}(q_lcl, q_icl, q_rai, q_sno)
                z4 = zero(q0)
                cell(w) = ClimaAtmos._cell_step_1m(
                    BMT.FixedDensityEnergy(), mp, thp, ρ, T, w, q_tot, q0, z4, z4, dt,
                )
                ref_rest = cell(w_rest)
                ref_up = cell(w_up)
                @test ref_up.q_new[3] > ref_rest.q_new[3] > q_rai

                @testset "SGS cell step forwards w" begin
                    quad = ClimaAtmos.SGSQuadrature(
                        FT;
                        quadrature_order = 3,
                        distribution = ClimaAtmos.GaussianSGS(),
                    )
                    opts = ClimaAtmos.SGSMicrophysicsOptions(
                        FT(0), FT(0), FT(0), FT(0.5),
                    )
                    mom = ClimaAtmos._compute_sgs_moments(
                        thp, ρ, T, q_tot, q_lcl + q_icl, quad,
                        FT(0), FT(0), FT(0), FT(1), q_tot - q_rai - q_sno,
                    )
                    sgs_cell(w) = ClimaAtmos._sgs_cell_step_1m(
                        BMT.FixedDensityEnergy(), quad, opts, mp, thp, ρ, T, w,
                        q_tot, q0, z4, z4, FT(0), FT(0), FT(0), mom, FT(1),
                        FT(1), dt,
                    )
                    q_rest = sgs_cell(w_rest)
                    q_up = sgs_cell(w_up)
                    @test q_up.q_new[3] > q_rest.q_new[3]
                    @test q_rest.q_new[3] ≈ ref_rest.q_new[3] rtol = FT(1e-5)
                    @test q_up.q_new[3] ≈ ref_up.q_new[3] rtol = FT(1e-5)
                end

                pkgversion(CM) < v"0.44" && continue
                @testset "descending air is stratiform" begin
                    @test cell(-w_up).q_new[3] == ref_rest.q_new[3]
                end
            end
        end
    end

    @testset "e_tot_0M_precipitation_sources_helper" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                toml_dict = CP.create_toml_dict(FT)
                thp = TD.Parameters.ThermodynamicsParameters(toml_dict)

                @testset "Warm conditions (all liquid)" begin
                    T = FT(290.0)
                    q_liq = FT(0.001)
                    q_ice = FT(0)
                    Φ = FT(1000.0)

                    energy = ClimaAtmos.e_tot_0M_precipitation_sources_helper(
                        thp, T, q_liq, q_ice, Φ,
                    )

                    @test isfinite(energy)
                    I_liq = TD.internal_energy_liquid(thp, T)
                    @test energy ≈ I_liq + Φ rtol = FT(1e-5)
                end

                @testset "Cold conditions (all ice)" begin
                    T = FT(240.0)
                    q_liq = FT(0)
                    q_ice = FT(0.001)
                    Φ = FT(5000.0)

                    energy = ClimaAtmos.e_tot_0M_precipitation_sources_helper(
                        thp, T, q_liq, q_ice, Φ,
                    )

                    @test isfinite(energy)
                    I_ice = TD.internal_energy_ice(thp, T)
                    @test energy ≈ I_ice + Φ rtol = FT(1e-5)
                end

                @testset "Type stability" begin
                    energy = ClimaAtmos.e_tot_0M_precipitation_sources_helper(
                        thp, FT(280.0), FT(0.001), FT(0.0005), FT(1000.0),
                    )
                    @test typeof(energy) == FT
                end
            end
        end
    end

    @testset "uniform fractions and precipitation placement helpers" begin
        for FT in (Float32, Float64)
            @testset "FT = $FT" begin
                toml_dict = CP.create_toml_dict(FT)
                thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
                ρ = FT(0.6)
                T = FT(248)
                q_icl = FT(3e-5)
                q_c = q_icl
                q_sat = TD.q_vap_saturation(thp, T, ρ)
                q_tot = q_sat + q_c
                mu_S = q_tot - q_sat

                @testset "sgs_local_condensate: limits and blend" begin
                    for λ in (FT(0), FT(0.3), FT(1)), se in (FT(0), FT(2e-4))
                        q_l, q_i = FT(4e-5), FT(5e-5)
                        # ξ = 0: the excess split, bitwise
                        ql, qi = sgs_local_condensate(λ, se, FT(0), FT(0), q_l, q_i)
                        @test ql === λ * se && qi === (FT(1) - λ) * se
                        # ξ = 1: the subdomain mean at the node
                        ql, qi = sgs_local_condensate(λ, se, FT(1), FT(1), q_l, q_i)
                        @test ql == q_l && qi == q_i
                        # mixed: liquid excess, ice uniform
                        ql, qi = sgs_local_condensate(λ, se, FT(0), FT(1), q_l, q_i)
                        @test ql === λ * se && qi == q_i
                        # interior blend and type stability
                        ql, qi = sgs_local_condensate(λ, se, FT(0.25), FT(0.5), q_l, q_i)
                        @test ql ≈ FT(0.75) * λ * se + FT(0.25) * q_l
                        @test qi ≈ FT(0.5) * (FT(1) - λ) * se + FT(0.5) * q_i
                        @test ql isa FT && qi isa FT
                    end
                end

                @testset "overlap precipitation fraction: shaft threshold and fraction" begin
                    # threshold: a_p = 1 puts it far below the nodes, a_p = 0.5 at the median,
                    # larger a_p ⇒ lower threshold
                    σ = FT(1e-4)
                    st = ClimaAtmos.sgs_precip_shaft_threshold
                    @test st(FT(1), σ) < -4σ
                    @test st(FT(0.5), σ) ≈ FT(0) atol = FT(1e-6) * σ
                    @test st(FT(0), σ) > 4σ                      # no node in the shaft
                    @test st(FT(0.2), σ) > st(FT(0.4), σ) > st(FT(0.8), σ)
                    @test st(FT(0.16), σ) ≈ σ rtol = FT(0.02)      # Φ⁻¹(0.84) ≈ 1
                    @test st(FT(0.3), σ) isa FT

                    # the shaft edge is an edge of the node rule: the node weight of the
                    # shaft is a_p, and the placement conserves the cell mean, ⟨φ⟩ = 1 with
                    # φ = (1 − β) + β flag / f, f the node weight of the shaft
                    for (a_p, σ_S) in
                        ((FT(0.3), FT(2e-4)), (FT(0.15), FT(5e-5)), (FT(1), FT(1e-4)))
                        rule = ClimaAtmos._compact_conditional_rule(
                            σ_S, -q_c, -mu_S, st(a_p, σ_S),
                        )
                        frac = ClimaAtmos._compact_rule_shaft_fraction(rule)
                        # exact up to the quantile approximation of the threshold:
                        # |δz| < 4.5e-4 in `normal_cdf_inv`, so |frac − a_p| ≤ φ(0)·4.5e-4 < 2e-4
                        @test frac ≈ a_p atol = FT(2e-4)
                        φ_mean = sum(
                            rule.w[k] * ClimaAtmos.sgs_placement_factor(
                                FT(1),
                                ifelse(
                                    ((rule.shaft_mask >> UInt32(k - 1)) & UInt8(1)) !=
                                    UInt8(0),
                                    FT(1),
                                    FT(0),
                                ),
                                frac,
                            ) for k in 1:8
                        )
                        @test φ_mean ≈ FT(1) rtol = FT(1e-4)
                    end
                end
            end
        end
    end
end

#=
Unit tests for the conditional-moment node rule of the 1M SGS microphysics
(`GaussianSGS`, `_compact_conditional_rule`, `_freezing_split`):

  - the two-point Gauss rule of a truncated normal reproduces its first three
    moments and keeps its nodes inside the interval, in Float32 tails too,
  - the rule's weights sum to one, and it integrates the actual and the
    equilibrium condensate and the shaft fraction to the accuracy of the CDF
    approximations,
  - `_compute_sgs_moments` returns the continuous multipliers for the rule,
  - the distribution parses from the config, and `_freezing_split` keeps the
    mean temperature and places the split points on either side of the freezing
    point,
  - the linearized width `σ_S` and the temperature regression `β_T` keep their
    Float32 precision and the Cauchy–Schwarz bound where the fluctuations
    follow the saturation curve.
=#

using Test
using ClimaAtmos
import Thermodynamics as TD
import ClimaParams as CP

const CA = ClimaAtmos

# Weight of the nodes of `rule` in the precipitation shaft.
shaft_fraction(rule) =
    sum(k -> rule.w[k] * ((rule.shaft_mask >> (k - 1)) & 1), 1:8)

@testset "Conditional-moment node rule" begin

    @testset "truncated-normal Gauss pair" begin
        for FT in (Float32, Float64)
            tol = FT == Float32 ? 2e-3 : 1e-9
            for (a, b) in (
                (FT(-Inf), FT(Inf)), (FT(-1), FT(Inf)), (FT(2), FT(Inf)),
                (FT(0.5), FT(1.5)), (FT(-Inf), FT(-2)), (FT(4), FT(Inf)),
                (FT(0), FT(1)), (FT(-1), FT(0)), (FT(12), FT(Inf)),
            )
                (Qa, φa) = CA._normal_abs_tail_and_pdf(a)
                (Qb, φb) = CA._normal_abs_tail_and_pdf(b)
                (x₁, w₁, x₂, w₂) = CA._compact_conditional_interval_nodes(
                    one(FT), a, b, Qa, φa, Qb, φb, true,
                )
                z = zero(FT)
                I₀ = max(
                    z,
                    ifelse(a >= z, Qa - Qb, ifelse(b < z, Qb - Qa, one(FT) - Qb - Qa)),
                )
                I₁ = φa - φb
                aφa = ifelse(isfinite(a), a * φa, z)
                bφb = ifelse(isfinite(b), b * φb, z)
                I₂ = I₀ + aφa - bφb
                I₃ =
                    FT(2) * I₁ + ifelse(isfinite(a), a * aφa, z) -
                    ifelse(isfinite(b), b * bφb, z)
                w = w₁ + w₂
                p₁ = w₁ / w
                p₂ = w₂ / w
                @test w ≈ I₀ atol = 4 * eps(FT)
                @test w > 0
                @test p₁ + p₂ ≈ 1
                @test p₁ > 0 && p₂ >= 0
                @test a <= x₁ <= x₂ <= b
                @test p₁ * x₁ + p₂ * x₂ ≈ I₁ / I₀ atol =
                    (FT == Float32 ? 1e-6 : 1e-13) * max(1, abs(I₁ / I₀))
                if !(a >= 10)
                    @test p₂ > 0
                    @test p₁ * x₁^2 + p₂ * x₂^2 ≈ I₂ / I₀ rtol = tol
                    @test p₁ * x₁^3 + p₂ * x₂^3 ≈ I₃ / I₀ rtol = 10 * tol
                end

                # clear interval: single node at conditional mean, second weight zero
                (xm, wm, _, wm2) = CA._compact_conditional_interval_nodes(
                    one(FT), a, b, Qa, φa, Qb, φb, false,
                )
                @test wm == I₀
                @test wm2 == z
                @test xm ≈ I₁ / I₀ atol = tol * max(1, abs(I₁ / I₀))
            end
            # zero-threshold split preserves Σw ≈ 1
            rule_zero = CA._compact_conditional_rule(FT(1), FT(-0.5), FT(0), FT(0.7))
            @test sum(rule_zero.w) ≈ 1 atol = (FT == Float32 ? 1e-6 : 1e-13)
            # small-I₀ deep-tail rule preserves mean S′ = 0 to high accuracy
            rule_tail = CA._compact_conditional_rule(FT(1), FT(-2), FT(12), FT(0.5))
            @test sum(rule_tail.w .* rule_tail.S′) ≈ 0 atol = (FT == Float32 ? 1e-6 : 1e-13)
            # degenerate interval: zero weight
            (Q1, φ1) = CA._normal_abs_tail_and_pdf(FT(1))
            @test CA._compact_conditional_interval_nodes(
                one(FT), FT(1), FT(1), Q1, φ1, Q1, φ1, true,
            ) == (FT(0), FT(0), FT(0), FT(0))
            # ultra-narrow cloudy interval collapses to a single node of weight I₀
            δ = FT == Float32 ? FT(1e-4) : FT(1e-9)
            (Q1b, φ1b) = CA._normal_abs_tail_and_pdf(FT(1) + δ)
            (xc1, wc1, xc2, wc2) = CA._compact_conditional_interval_nodes(
                one(FT), FT(1), FT(1) + δ, Q1, φ1, Q1b, φ1b, true,
            )
            @test wc1 > 0 && wc2 == zero(FT) && xc1 == xc2
        end
    end

    @testset "rule: weights and exact means" begin
        for FT in (Float32, Float64)
            toml_dict = CP.create_toml_dict(FT)
            thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
            ρ = FT(1.1)
            T = FT(285)
            T′T′ = FT(0.25)
            q′q′ = FT(2.5e-7)
            corr = FT(0.5)
            σ_S = CA._sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr)
            β_T = CA.sgs_temperature_regression(thp, T, ρ, σ_S, T′T′, q′q′, corr)
            # the regressed temperature spread never exceeds σ_T
            @test abs(β_T) * σ_S <= sqrt(T′T′) * (1 + sqrt(eps(FT)))
            for z in FT.((-3, -1.5, -0.5, 0, 1)), α in FT.((0.3, 1))
                mu_S = z * σ_S
                q_c_eq = CA.truncated_gaussian_condensate(mu_S, σ_S)
                q_c = FT(0.6) * q_c_eq
                λ = CA._continuous_lagrange(q_c, α * σ_S)
                a_p = FT(0.3)
                t_p = CA.sgs_precip_shaft_threshold(a_p, σ_S)
                rule = CA._compact_conditional_rule(σ_S, -λ / α, -mu_S, t_p)
                @test rule isa CA._CompactConditionalRule{FT}
                # the weights are differences of tail probabilities from two
                # approximations of Φ, accurate to ~10⁻⁸
                @test sum(rule.w) ≈ 1 atol = (FT == Float32 ? 1e-6 : 1e-8)
                @test all(w >= 0 for w in rule.w)
                @test rule.w[1] > 0
                # the node means of the linear condensates are the continuous
                # ones, to the accuracy of the Φ approximations in the tail
                # (`truncated_gaussian_condensate` uses `normal_cdf`)
                g = sum(@. rule.w * max(0, λ + α * rule.S′))
                @test g ≈ q_c rtol = (FT == Float32 ? 3e-3 : 2e-3)
                g_eq = sum(@. rule.w * max(0, mu_S + rule.S′))
                @test g_eq ≈ q_c_eq rtol = (FT == Float32 ? 3e-3 : 2e-3)
                shaft = shaft_fraction(rule)
                # exact up to the quantile approximation of the threshold:
                # |δz| < 4.5e-4 in `normal_cdf_inv`, so |shaft − a_p| ≤ φ(0)·4.5e-4 < 2e-4
                @test shaft ≈ a_p atol = 2e-4
                # cloudy intervals carry two nodes, clear ones a single node
                cloudy = count(i -> rule.w[i] > 0 && rule.S′[i] >= -λ / α, 1:8)
                @test cloudy >= 2
            end
        end
    end

    @testset "rule: nearly coincident cloud edges collapse" begin
        for FT in (Float32, Float64)
            toml_dict = CP.create_toml_dict(FT)
            thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
            ρ = FT(1.1)
            T = FT(285)
            T′T′ = FT(0.25)
            q′q′ = FT(2.5e-7)
            corr = FT(0.5)
            σ_S = CA._sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr)
            mu_S = -σ_S / 2
            t_a = -mu_S
            t_p = CA.sgs_precip_shaft_threshold(FT(0.3), σ_S)
            rule_ref = CA._compact_conditional_rule(σ_S, t_a, t_a, t_p)
            # an equilibrium edge within 10⁻³ σ_S of the actual edge gives the
            # rule of coincident edges, so no node is built from the rounding
            # noise of a sliver interval's moments
            for δ in FT[1e-4, -1e-4, 1e-7]
                rule = CA._compact_conditional_rule(σ_S, t_a, t_a + δ * σ_S, t_p)
                @test rule.S′ == rule_ref.S′
                @test rule.w == rule_ref.w
                @test rule.shaft_mask == rule_ref.shaft_mask
            end
            # an equilibrium edge well apart from the actual edge keeps its
            # own interval
            rule_apart = CA._compact_conditional_rule(σ_S, t_a, t_a + σ_S / 2, t_p)
            @test rule_apart.w != rule_ref.w
        end
    end

    @testset "_compute_sgs_moments: continuous multipliers" begin
        for FT in (Float32, Float64)
            toml_dict = CP.create_toml_dict(FT)
            thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
            quad = CA.SGSQuadrature(
                FT; quadrature_order = 3, distribution = CA.GaussianSGS(),
            )
            ρ = FT(1.1)
            T = FT(285)
            q_sat = TD.q_vap_saturation(thp, T, ρ)
            T′T′ = FT(0.25)
            q′q′ = FT(2.5e-7)
            corr = FT(0.5)
            for z in FT.((-2, -0.5, 0.5)), α in FT.((0.3, 1))
                mu_S = z * FT(4e-4)
                q_tot = q_sat + mu_S
                q_rai = FT(2e-5)
                q_tot_cloud = q_tot - q_rai
                σ_S = CA._sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr)
                q_c = FT(0.5) * CA.truncated_gaussian_condensate(mu_S - q_rai, σ_S)
                mom = CA._compute_sgs_moments(
                    thp, ρ, T, q_tot, q_c, quad, T′T′, q′q′, corr, α, q_tot_cloud,
                )
                # the linearized σ_S
                @test mom.sigma_S == σ_S
                # λ_eq is the mean cloud excess; λ solves the continuous constraint
                @test mom.λ_eq ≈ mu_S - q_rai atol = 64 * eps(FT) * q_sat
                C = CA.truncated_gaussian_condensate(mom.λ_lagrange, α * σ_S)
                @test C ≈ q_c rtol = (FT == Float32 ? 1e-3 : 1e-6)
                @test mom.sigma_S isa FT && mom.λ_lagrange isa FT && mom.λ_eq isa FT
            end
            # no condensate: the multiplier puts the cloud edge far out
            mom0 = CA._compute_sgs_moments(
                thp, ρ, T, q_sat - FT(1e-3), FT(0), quad, T′T′, q′q′, corr, FT(1),
            )
            @test mom0.λ_lagrange < -3 * mom0.sigma_S
        end
    end

    @testset "config" begin
        @test CA.get_sgs_distribution(Dict("sgs_distribution" => "gaussian")) ==
              CA.GaussianSGS()
        @test_throws ErrorException CA.get_sgs_distribution(
            Dict("sgs_distribution" => "lognormal"),
        )
    end

    @testset "temperature points" begin
        for FT in (Float32, Float64)
            thp = TD.Parameters.ThermodynamicsParameters(CP.create_toml_dict(FT))
            T_frz = FT(TD.Parameters.T_freeze(thp))
            σ⊥ = FT(0.8)
            # away from the freezing point: one point, no partner
            @test CA._freezing_split(T_frz + 5, σ⊥, T_frz) == (1, 0, 0, 0)
            @test CA._freezing_split(T_frz - 5, σ⊥, T_frz) == (1, 0, 0, 0)
            @test CA._freezing_split(T_frz + FT(0.3), FT(0), T_frz) == (1, 0, 0, 0)
            # straddling: probabilities sum to one, the mean temperature is
            # kept, the points lie on the sides of T_freeze they represent
            for dT in FT.((-1, -0.3, 0, 0.5, 1.2))
                (p₁, t₁, p₂, t₂) = CA._freezing_split(T_frz + dT, σ⊥, T_frz)
                @test p₁ + p₂ ≈ 1
                @test p₁ * t₁ + p₂ * t₂ ≈ 0 atol = 10 * eps(FT)
                @test T_frz + dT + t₁ * σ⊥ < T_frz
                @test T_frz + dT + t₂ * σ⊥ > T_frz
            end
            @test CA._freezing_split(T_frz, σ⊥, T_frz)[1] ≈ FT(0.5)
            # orthogonal spread decomposes the temperature variance
            σ_S, β_T = FT(3e-4), FT(-1000)
            σ⊥_var = CA.sgs_temperature_spread_at_fixed_excess(FT(1), β_T, σ_S)
            @test (β_T * σ_S)^2 + σ⊥_var^2 ≈ 1
        end
    end

    @testset "σ_S and β_T where q′ ≈ γ T′ (Float32)" begin
        # A DYCOMS RF01 cloud-layer state with `σ_q = γ σ_T` to four digits
        # and `corr = 1`, at which the two terms of the saturation-excess
        # variance cancel. The density sweep moves `γ σ_T` across `σ_q`, and
        # the last case sets `σ_q = γ σ_T` to rounding. The Cauchy–Schwarz
        # bound `|β_T| σ_S ≤ σ_T` keeps a node at `S′` within `σ_T |S′| / σ_S`
        # of the mean temperature.
        FT = Float32
        thp = TD.Parameters.ThermodynamicsParameters(CP.create_toml_dict(FT))
        T = FT(283.8034)
        T′T′ = FT(6.9575e-3)
        σ_T = sqrt(T′T′)
        q′q′ = FT(2.0623e-9)
        corr = FT(1)
        q_c = FT(3.711e-4)
        λ_eq = FT(1e-4)
        T_min = FT(150)
        ρ_mid = FT(1.13465)
        q′q′_mid = (FT(TD.∂q_vap_sat_∂T(thp, T, ρ_mid)) * σ_T)^2
        for (ρ, qq) in (
            (FT(1.1345), q′q′), (FT(1.1346), q′q′), (FT(1.1347), q′q′),
            (FT(1.1348), q′q′), (FT(1.1349), q′q′), (FT(1.1350), q′q′),
            (ρ_mid, q′q′_mid),
        )
            σ_S = CA._sgs_linear_sigma_S(thp, ρ, T, T′T′, qq, corr)
            β_T = CA.sgs_temperature_regression(thp, T, ρ, σ_S, T′T′, qq, corr)
            @test isfinite(σ_S) && σ_S >= CA.ϵ_numerics(FT)
            @test isfinite(β_T)
            @test abs(β_T) * σ_S <= σ_T * (1 + 2 * eps(FT))
            λ = CA._continuous_lagrange(q_c, σ_S)
            rule = CA._compact_conditional_rule(σ_S, -λ, -λ_eq, FT(Inf))
            @test sum(rule.w) ≈ 1
            for (S′, w) in zip(rule.S′, rule.w)
                T_node = max(T_min, T + β_T * S′)
                @test isfinite(T_node)
                w > 0 || continue
                @test abs(T_node - T) <=
                      σ_T * abs(S′) / σ_S * (1 + 4 * eps(FT)) + eps(T)
            end
        end
    end

    @testset "σ_S and β_T: Float32 against Float64" begin
        thp32 = TD.Parameters.ThermodynamicsParameters(CP.create_toml_dict(Float32))
        thp64 = TD.Parameters.ThermodynamicsParameters(CP.create_toml_dict(Float64))
        ϵ32 = Float64(CA.ϵ_numerics(Float32))
        # `δ = σ_q / (γ σ_T) − 1` and `m = 1 − corr` run from exact
        # cancellation (`δ = m = 0`) to anticorrelated fluctuations (`m = 2`).
        for T in (230.0, 260.0, 290.0, 310.0), ρ in (0.4, 1.2),
            σ_T in (1e-3, 0.1, 3.0),
            δ in (-0.5, -1e-3, -1e-6, 0.0, 1e-6, 1e-3, 1.0),
            m in (0.0, 1e-6, 1e-3, 0.5, 1.0, 2.0)

            σ_q = TD.∂q_vap_sat_∂T(thp64, T, ρ) * σ_T * (1 + δ)
            (ρ32, T32, T′T′32, q′q′32, corr32) =
                Float32.((ρ, T, σ_T^2, σ_q^2, 1 - m))
            (ρ64, T64, T′T′64, q′q′64, corr64) =
                Float64.((ρ32, T32, T′T′32, q′q′32, corr32))
            σ_S32 = CA._sgs_linear_sigma_S(thp32, ρ32, T32, T′T′32, q′q′32, corr32)
            σ_S64 = CA._sgs_linear_sigma_S(thp64, ρ64, T64, T′T′64, q′q′64, corr64)
            β_T32 = CA.sgs_temperature_regression(
                thp32, T32, ρ32, σ_S32, T′T′32, q′q′32, corr32,
            )
            β_T64 = CA.sgs_temperature_regression(
                thp64, T64, ρ64, σ_S64, T′T′64, q′q′64, corr64,
            )
            @test abs(β_T32) * σ_S32 <= sqrt(T′T′32) * (1 + 2 * eps(Float32))
            @test abs(β_T64) * σ_S64 <= sqrt(T′T′64) * (1 + 2 * eps(Float64))

            # `σ_S` is 1-Lipschitz in `γ σ_T`, so the Float32 error of `γ`
            # from Thermodynamics enters once, next to the rounding of the
            # two variance terms (measured below 0.7 `eps` of
            # `σ_q + γ σ_T` on this grid) and the Float32 floor.
            γ32 = TD.∂q_vap_sat_∂T(thp32, T32, ρ32)
            γ64 = TD.∂q_vap_sat_∂T(thp64, T64, ρ64)
            σ_T64 = sqrt(T′T′64)
            scale = sqrt(q′q′64) + γ64 * σ_T64
            tol = abs(γ32 - γ64) * σ_T64 + 4 * eps(Float32) * scale
            @test abs(σ_S32 - σ_S64) <= tol + ϵ32
            # `|∂β_T/∂(γ σ_T)| ≤ σ_T / σ_S²`, and the factor 2 covers the
            # rounding of `β_T` itself. This first-order bound applies where
            # `σ_S` is well above the perturbation.
            if σ_S64 > 1e-3 * scale
                @test abs(β_T32 - β_T64) <= 2 * tol * σ_T64 / σ_S64^2
            end
        end
    end

    @testset "_clear_precip_conditional_rule equivalence" begin
        for FT in (Float32, Float64)
            z_cut = CA._normal_tail_cutoff(FT)
            for σ_S in FT.((0, 1e-5, 3e-4, 2e-3)),
                a_p in FT.((1e-3, 0.05, 0.25, 0.6, 0.99, 1.0)),
                has_shaft in (false, true)

                # Skip invalid `has_shaft = true` with `a_p == 1` or `σ_S == 0`
                # only for the general rule's `t_p`; verify both still agree
                # across all valid call patterns of `_sgs_prepare_cell_rule`.
                r_fast = CA._clear_precip_conditional_rule(σ_S, a_p, has_shaft)
                if !has_shaft
                    @test r_fast === CA._compact_single_node_rule(FT)
                elseif σ_S > zero(FT) && a_p < one(FT)
                    t_p = CA.sgs_precip_shaft_threshold(a_p, σ_S)
                    for t_e in (FT(Inf), (z_cut + one(FT)) * σ_S)
                        r_gen = CA._compact_conditional_rule(
                            σ_S, FT(Inf), t_e, t_p,
                        )
                        @test collect(r_fast.w) ≈ collect(r_gen.w) atol =
                            8 * eps(FT)
                        for i in 1:8
                            r_gen.w[i] > zero(FT) || continue
                            bit = UInt8(1) << (i - 1)
                            @test (r_fast.shaft_mask & bit) ==
                                  (r_gen.shaft_mask & bit)
                            @test r_fast.S′[i] ≈ r_gen.S′[i] atol =
                                16 * eps(FT) * max(σ_S, one(FT))
                        end
                        @test shaft_fraction(r_fast) ≈
                              shaft_fraction(r_gen) atol =
                            8 * eps(FT)
                    end
                else
                    @test sum(r_fast.w) ≈ one(FT) atol = 8 * eps(FT)
                    @test all(isfinite, r_fast.S′) && all(isfinite, r_fast.w)
                end
            end
        end
    end
end

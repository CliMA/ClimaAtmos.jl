#=
Checks `truncated_displacement_condensate`, the equilibrium condensate under
the Gaussian displacement truncated at `c` standard deviations and stretched
to keep its variance: against brute-force integration, its limits (zero below
the support, the mean above it, the Gaussian for `c = Inf`), that the stretch
keeps unit variance, and that the 1M moments and the 0M saturation adjustment
use it. The tolerances follow from `normal_cdf`, the polynomial approximation of
the normal CDF in Abramowitz and Stegun (1964), Handbook of Mathematical
Functions, Eq. 26.2.17, whose absolute error is below 7.5e-8.
=#

using Test
using ClimaAtmos
import StaticArrays as SA
import Thermodynamics as TD
import ClimaParams as CP
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

const CA = ClimaAtmos

# Midpoint rule over the truncated, stretched standard normal on [−c, c].
function reference_condensate(mu_S, sigma_S, c; n = 200001)
    s = CA.truncated_displacement_scale(c)
    xs = range(-c, c; length = n)
    w = [exp(-x^2 / 2) for x in xs]
    return sum(max(0.0, mu_S + s * sigma_S * x) * wi for (x, wi) in zip(xs, w)) /
           sum(w)
end

@testset "Truncated displacement condensate" begin

    @testset "Stretch keeps unit variance" begin
        for c in (1.5, 2.0, 3.0, 4.0)
            s = CA.truncated_displacement_scale(c)
            xs = range(-c, c; length = 200001)
            w = [exp(-x^2 / 2) for x in xs]
            # Limited by the 7.5e-8 absolute error of `normal_cdf`.
            @test sum((s * x)^2 * wi for (x, wi) in zip(xs, w)) / sum(w) ≈ 1 rtol = 1e-5
            @test s > 1
        end
        @test CA.truncated_displacement_scale(Inf) == 1
        @test CA.truncated_displacement_scale(3.0f0) isa Float32
    end

    @testset "Closed form against brute force" begin
        σ = 1e-3
        for c in (2.0, 3.0, 4.0), m in (-4.0, -3.2, -2.5, -1.0, 0.0, 0.7, 2.0, 3.5)
            # Within 2e-3 of the brute-force value: the 7.5e-8 absolute error
            # of `normal_cdf` is 1e-3 of the deepest tail probability here.
            @test CA.truncated_displacement_condensate(m * σ, σ, c) ≈
                  reference_condensate(m * σ, σ, c) rtol = 2e-3 atol = 1e-12
        end
    end

    @testset "Limits" begin
        for FT in (Float32, Float64)
            σ = FT(1e-3)
            c = FT(3)
            s = CA.truncated_displacement_scale(c)
            # Below the support no displaced parcel reaches saturation; the
            # Gaussian tail at μ_S = −3.6 σ_S still condenses.
            for m in (FT(-3.6), -s * c, FT(-10))
                @test CA.truncated_displacement_condensate(m * σ, σ, c) == FT(0)
            end
            @test CA.truncated_gaussian_condensate(FT(-3.6) * σ, σ) > FT(0)
            # Above the support every displaced parcel is saturated.
            @test CA.truncated_displacement_condensate(FT(3.5) * σ, σ, c) ≈
                  FT(3.5) * σ rtol = 10 * eps(FT)
            # `c = Inf` is the Gaussian, bit for bit.
            for m in (FT(-5), FT(-1), FT(0), FT(2))
                @test CA.truncated_displacement_condensate(m * σ, σ, FT(Inf)) ==
                      CA.truncated_gaussian_condensate(m * σ, σ)
            end
            # The parameter keeps its own type; the result has the state's.
            for c_param in (3.0f0, Inf32)
                @test @inferred(
                    CA.truncated_displacement_condensate(FT(-1e-3), σ, c_param),
                ) isa FT
            end
        end
    end

    @testset "Continuous and nondecreasing in the mean" begin
        σ = 1e-3
        ms = range(-4, 4; length = 4001)
        E = [CA.truncated_displacement_condensate(m * σ, σ, 3.0) for m in ms]
        @test all(diff(E) .>= -1e-15)
        @test maximum(abs.(diff(E))) < 3 * step(ms) * σ
    end

    @testset "equilibrium_condensate dispatch" begin
        σ = 1e-3
        for m in (-3.6, -1.0, 0.5)
            @test CA.equilibrium_condensate(m * σ, σ, 0.0, 0.0, 3.0) ==
                  CA.truncated_displacement_condensate(m * σ, σ, 3.0)
            @test CA.equilibrium_condensate(m * σ, σ, 0.8σ, -σ, 3.0) ==
                  CA.displacement_condensate(m * σ, σ, 0.8σ, -σ)
        end
    end

    @testset "1M moments: λ_eq matches the truncated condensate" begin
        for FT in (Float32, Float64)
            toml_dict = CP.create_toml_dict(FT)
            thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
            corr, ρ, T = FT(-0.9), FT(0.9), FT(280)
            T′T′, q′q′ = FT(0.02), FT(1e-6)
            quad = CA.SGSQuadrature(FT; quadrature_order = 3)
            q_sat = TD.q_vap_saturation(thp, T, ρ)
            for dq in (FT(-4e-3), FT(-2e-3), FT(-5e-4), FT(3e-4))
                q_tot = q_sat + dq
                mu_S = q_tot - q_sat
                m_default = CA._compute_sgs_moments(
                    thp, ρ, T, q_tot, FT(0), quad, T′T′, q′q′, corr, FT(1),
                )
                m_inf = CA._compute_sgs_moments(
                    thp, ρ, T, q_tot, FT(0), quad, T′T′, q′q′, corr, FT(1),
                    q_tot, FT(0), FT(0), FT(Inf),
                )
                @test m_inf == m_default
                # The untruncated Gaussian's multiplier is the mean excess.
                @test m_inf.λ_eq == mu_S
                m = CA._compute_sgs_moments(
                    thp, ρ, T, q_tot, FT(0), quad, T′T′, q′q′, corr, FT(1),
                    q_tot, FT(0), FT(0), FT(3),
                )
                @test m.sigma_S == m_default.sigma_S
                @test m.λ_lagrange == m_default.λ_lagrange
                # The equilibrium condensate `max(0, λ_eq + S′)` over the
                # Gaussian `S′` has the truncated expectation.
                q_c_eq = CA.truncated_displacement_condensate(mu_S, m.sigma_S, FT(3))
                if q_c_eq > FT(0)
                    # To the accuracy of the Newton inversion, absolute in σ_S.
                    @test CA.truncated_gaussian_condensate(m.λ_eq, m.sigma_S) ≈
                          q_c_eq atol = (FT == Float32 ? 1e-6 : 1e-7) * m.sigma_S
                else
                    # Deep in the subsaturated tail the equilibrium cloud edge
                    # is at infinity: no node holds equilibrium condensate.
                    @test m.λ_eq == FT(-Inf)
                end
                mu_S < -FT(3.1) * m.sigma_S && @test q_c_eq == FT(0)
            end
        end
    end

    # `λ_eq = −Inf` stands for "no equilibrium condensate". Every reader of
    # `λ_eq` must tolerate it: a product with it, such as the `s λ` scaling of
    # the actual multiplier, would turn `0 · Inf` into NaN.
    @testset "1M cell step with no equilibrium condensate (λ_eq = −Inf)" begin
        for FT in (Float32, Float64)
            toml_dict = CP.create_toml_dict(FT)
            thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
            cmp = CMP.Microphysics1MParams(toml_dict)
            quad = CA.SGSQuadrature(
                FT; quadrature_order = 3, distribution = CA.GaussianSGS(),
            )
            ρ, T, w = FT(1.1), FT(285), FT(0.1)
            T′T′, q′q′, corr, α = FT(0.25), FT(2.5e-7), FT(-0.9), FT(0.7)
            σ_S = CA._sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr)
            # Below the truncated support (`s c ≈ 3.04` for `c = 3`).
            mu_S = -FT(4) * σ_S
            q_tot = TD.q_vap_saturation(thp, T, ρ) + mu_S
            dt = FT(180)
            # Clear sky; rain falling into it; an evaporating cloud with rain
            # placed in a shaft, which sets all three thresholds of the rule.
            for (q_lcl, q_rai, β_p) in (
                (FT(0), FT(0), FT(0)),
                (FT(0), FT(1e-4), FT(0)),
                (FT(2e-5), FT(1e-4), FT(0.5)),
            )
                mom = CA._compute_sgs_moments(
                    thp, ρ, T, q_tot, q_lcl, quad, T′T′, q′q′, corr, α,
                    q_tot - q_rai, FT(0), FT(0), FT(3),
                )
                @test mom.λ_eq == FT(-Inf)
                opts = CA.SGSMicrophysicsOptions(;
                    ξ_liq = FT(0.1), ξ_ice = FT(0.1),
                    precip_incloud_fraction = β_p, precip_frac_floor = FT(0.1),
                )
                q0 = SA.SVector{4, FT}(q_lcl, FT(0), q_rai, FT(0))
                z4 = zero(q0)
                step(λ_eq) = CA._sgs_cell_step_1m(
                    BMT.FixedDensityEnergy(), quad, opts, cmp, thp, ρ, T, w,
                    q_tot, q0, z4, z4, T′T′, q′q′, corr,
                    (; sigma_S = mom.sigma_S, λ_lagrange = mom.λ_lagrange, λ_eq),
                    α, FT(0.4), dt,
                )
                out = step(mom.λ_eq)
                @test all(isfinite, out.q_new) && all(isfinite, out.q_out)
                # The limit of a finite equilibrium cloud edge far in the
                # tail, `S′ = 20 σ_S`, whose tail weight leaves increments of
                # order 1e-96 in Float64; the tolerance is relative to `σ_S`.
                ref = step(-FT(20) * mom.sigma_S)
                @test isapprox(
                    out.q_new, ref.q_new;
                    rtol = sqrt(eps(FT)), atol = eps(FT) * mom.sigma_S,
                )
                @test isapprox(
                    out.q_out, ref.q_out;
                    rtol = sqrt(eps(FT)), atol = eps(FT) * mom.sigma_S,
                )
            end
        end
    end

    @testset "1M finite-λ_eq dry-cell fast path" begin
        for FT in (Float32, Float64)
            toml_dict = CP.create_toml_dict(FT)
            thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
            cmp = CMP.Microphysics1MParams(toml_dict)
            quad = CA.SGSQuadrature(
                FT;
                quadrature_order = 3,
                distribution = CA.GaussianSGS(),
            )
            opts = CA.SGSMicrophysicsOptions(;
                ξ_liq = FT(0.1),
                ξ_ice = FT(0.1),
                precip_incloud_fraction = FT(0.5),
                precip_frac_floor = FT(0.1),
            )
            z_cut = CA._normal_tail_cutoff(FT)
            # Power-of-two width so `(-λ_eq) * (one(FT) / σ_S)` hits
            # `prevfloat(z_cut)` and `z_cut` without rounding.
            σ_S = ldexp(one(FT), -12)
            mom_of(σ, λ_eq) = (; sigma_S = σ, λ_lagrange = zero(FT), λ_eq)
            z4 = zero(SA.SVector{4, FT})
            dt = FT(180)
            precip_frac = FT(0.4)
            a_p = max(precip_frac, opts.precip_frac_floor)
            α = FT(0.7)

            function _run_both(
                constraint,
                ρ,
                T,
                q_tot,
                T′T′,
                q′q′,
                corr,
                mom,
            )
                fast = CA._sgs_cell_step_1m(
                    constraint, quad, opts, cmp, thp, ρ, T, FT(0.1),
                    q_tot, z4, z4, z4, T′T′, q′q′, corr, mom, α,
                    precip_frac, dt,
                )
                active = CA._sgs_cell_step_1m(
                    constraint, quad, opts, cmp, thp, ρ, T, FT(0.1),
                    q_tot, z4, z4, z4, T′T′, q′q′, corr, mom, α,
                    precip_frac, dt, Val(false),
                )
                return fast, active
            end

            # Cutoff boundary and edge cases for `_sgs_equilibrium_cloud_absent`.
            λ_below = -prevfloat(z_cut) * σ_S
            λ_at = -z_cut * σ_S
            λ_above = -(z_cut + FT(5)) * σ_S
            @test (-λ_below) * (one(FT) / σ_S) < z_cut
            @test (-λ_at) * (one(FT) / σ_S) == z_cut
            @test !CA._sgs_equilibrium_cloud_absent(mom_of(σ_S, λ_below), FT)
            @test !CA._sgs_equilibrium_cloud_absent(mom_of(σ_S, -FT(1.5) * σ_S), FT)
            @test CA._sgs_equilibrium_cloud_absent(mom_of(σ_S, λ_at), FT)
            @test CA._sgs_equilibrium_cloud_absent(mom_of(σ_S, λ_above), FT)
            @test CA._sgs_equilibrium_cloud_absent(mom_of(σ_S, FT(-Inf)), FT)

            # `σ_S == 0` with negative finite `λ_eq` takes the safe fast path;
            # non-negative or NaN `λ_eq` and NaN `σ_S` return `false`.
            @test CA._sgs_equilibrium_cloud_absent(mom_of(zero(FT), -FT(1e-6)), FT)
            @test !CA._sgs_equilibrium_cloud_absent(mom_of(zero(FT), zero(FT)), FT)
            @test !CA._sgs_equilibrium_cloud_absent(mom_of(σ_S, zero(FT)), FT)
            @test !CA._sgs_equilibrium_cloud_absent(mom_of(σ_S, FT(1e-4)), FT)
            @test !CA._sgs_equilibrium_cloud_absent(mom_of(σ_S, FT(Inf)), FT)
            @test !CA._sgs_equilibrium_cloud_absent(mom_of(σ_S, FT(NaN)), FT)
            @test !CA._sgs_equilibrium_cloud_absent(mom_of(FT(NaN), λ_above), FT)

            # Fast path vs active path across cutoff, `σ_S == 0`, non-negative
            # `λ_eq`, and `NaN`, in both warm (above `T_freeze`) and cold
            # (below `T_icenuc`) dry states.
            for (ρ, T, T′T′, q′q′, corr) in (
                (FT(1.1), FT(285), FT(0.25), FT(2.5e-7), FT(-0.9)),
                (FT(0.45), FT(220), FT(0.04), FT(1e-9), FT(-0.5)),
            )
                q_sat = TD.q_vap_saturation(thp, T, ρ)
                q_tot = FT(0.2) * q_sat
                for constraint in (
                    BMT.FixedDensityEnergy(),
                    BMT.FixedPressureEnthalpy(),
                )
                    for λ_eq in (
                        -FT(1.5) * σ_S,
                        λ_below,
                        λ_at,
                        λ_above,
                        zero(FT),
                        FT(5e-4),
                    )
                        mom = mom_of(σ_S, λ_eq)
                        fast, active = _run_both(
                            constraint, ρ, T, q_tot, T′T′, q′q′, corr, mom,
                        )
                        @test fast == active
                        if CA._sgs_equilibrium_cloud_absent(mom, FT)
                            is_dry, _ = CA._clear_sgs_mixed_phase_dry(
                                thp, ρ, T, q_tot, T′T′, λ_eq,
                            )
                            @test is_dry
                            @test fast.q_new == z4 && fast.q_out == z4
                        end
                    end

                    fast_cond, _ = _run_both(
                        constraint, ρ, T, q_tot, T′T′, q′q′, corr,
                        mom_of(σ_S, FT(5e-4)),
                    )
                    @test sum(fast_cond.q_new) > zero(FT)

                    fast_nan, active_nan = _run_both(
                        constraint, ρ, T, q_tot, T′T′, q′q′, corr,
                        mom_of(σ_S, FT(NaN)),
                    )
                    @test isequal(fast_nan.q_new, active_nan.q_new)
                    @test isequal(fast_nan.q_out, active_nan.q_out)

                    # `σ_S == 0` with negative finite `λ_eq`, covering both
                    # `single_node == true` (`T′T′ == 0`) and `false` (`T′T′ > 0`).
                    for TT_case in (zero(FT), T′T′)
                        mom_z = mom_of(zero(FT), -FT(1e-4))
                        fast_z, active_z = _run_both(
                            constraint, ρ, T, q_tot, TT_case, zero(FT),
                            zero(FT), mom_z,
                        )
                        @test fast_z == active_z
                        @test fast_z.q_new == z4 && fast_z.q_out == z4
                    end
                end
            end

            # Cold mixed-phase state where `_freezing_split` clamps `q_tot_h`
            # to `0` at the cold node, shifting `S′ = -q_sat(T_cand) - mu_S > 0`
            # so `λ_eq + S′ > 0` despite `_sgs_equilibrium_cloud_absent` being true.
            # This exercises the `q_sat_lo_min` guard in `_clear_sgs_mixed_phase_dry`.
            ρ_mp = FT(1.0)
            T_mp = FT(270)
            T_freeze = FT(TD.Parameters.T_freeze(thp))
            T_icenuc = FT(TD.Parameters.T_icenuc(thp))
            @test T_icenuc < T_mp < T_freeze
            σ_T_mp = FT(6)
            T′T′_mp = σ_T_mp^2
            q_sat_mp = TD.q_vap_saturation(thp, T_mp, ρ_mp)
            q_v_mp = FT(1e-4)
            γ_mp = FT(TD.∂q_vap_sat_∂T(thp, T_mp, ρ_mp))
            # Nearly unit positive correlation with `σ_q = γ σ_T` leaves `σ_S`
            # tiny while keeping `σ⊥ ≈ σ_T` large enough to split across `T_freeze`.
            σ_q_mp = γ_mp * σ_T_mp
            q′q′_mp = σ_q_mp^2
            corr_mp = FT(0.9999)
            σ_S_mp = ldexp(one(FT), -17)
            λ_eq_mp = -(z_cut + FT(10)) * σ_S_mp
            mom_mp = mom_of(σ_S_mp, λ_eq_mp)
            @test CA._sgs_equilibrium_cloud_absent(mom_mp, FT)
            @test T_mp - FT(2.5) * σ_T_mp >= T_icenuc
            # With `λ_eq = -Inf` the same state passes `mu_S + Δq_ls_max <= 0`,
            # isolating the finite-`λ_eq` `q_sat_lo_min` guard.
            @test CA._clear_sgs_mixed_phase_dry(
                thp, ρ_mp, T_mp, q_v_mp, T′T′_mp, FT(-Inf),
            ) == (true, q_sat_mp)
            @test CA._clear_sgs_mixed_phase_dry(
                thp, ρ_mp, T_mp, q_v_mp, T′T′_mp, λ_eq_mp,
            ) == (false, q_sat_mp)
            for constraint in (
                BMT.FixedDensityEnergy(),
                BMT.FixedPressureEnthalpy(),
            )
                fast_mp, active_mp = _run_both(
                    constraint, ρ_mp, T_mp, q_v_mp, T′T′_mp, q′q′_mp, corr_mp,
                    mom_mp,
                )
                @test fast_mp == active_mp
                @test sum(fast_mp.q_new) > zero(FT)
            end

            # Cold mixed-phase state where `T0 - ΔT_bound < T_icenuc`, taking
            # the `q_sat_lo_min = 0` arm of the guard.
            T_cold = T_icenuc + FT(1)
            σ_T_cold = FT(1)
            T′T′_cold = σ_T_cold^2
            q_sat_cold = TD.q_vap_saturation(thp, T_cold, ρ_mp)
            q_v_cold = FT(1e-6)
            σ_S_cold = ldexp(one(FT), -20)
            λ_eq_cold = -(z_cut + FT(5)) * σ_S_cold
            mom_cold = mom_of(σ_S_cold, λ_eq_cold)
            @test T_cold - FT(2.5) * σ_T_cold < T_icenuc
            @test CA._sgs_equilibrium_cloud_absent(mom_cold, FT)
            @test CA._clear_sgs_mixed_phase_dry(
                thp, ρ_mp, T_cold, q_v_cold, T′T′_cold, FT(-Inf),
            ) == (true, q_sat_cold)
            @test CA._clear_sgs_mixed_phase_dry(
                thp, ρ_mp, T_cold, q_v_cold, T′T′_cold, λ_eq_cold,
            ) == (false, q_sat_cold)
            fast_cold, active_cold = _run_both(
                BMT.FixedDensityEnergy(), ρ_mp, T_cold, q_v_cold, T′T′_cold,
                FT(1e-10), FT(0), mom_cold,
            )
            @test fast_cold == active_cold
        end
    end

    @testset "0M saturation adjustment uses the truncation" begin
        for FT in (Float32, Float64)
            toml_dict = CP.create_toml_dict(FT)
            thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
            quad = CA.SGSQuadrature(FT; quadrature_order = 3)
            ρ, T = FT(1), FT(280)
            σ_q = FT(1e-3)
            q_sub = TD.q_vap_saturation(thp, T, ρ) - FT(3.6) * σ_q
            gaussian = CA.compute_sgs_saturation_adjustment(
                thp, quad, ρ, T, q_sub, FT(0), σ_q^2, FT(0),
            )
            truncated = CA.compute_sgs_saturation_adjustment(
                thp, quad, ρ, T, q_sub, FT(0), σ_q^2, FT(0), FT(0), FT(0), FT(3),
            )
            @test gaussian.q_liq + gaussian.q_ice > FT(0)
            @test truncated.q_liq + truncated.q_ice == FT(0)
            @test truncated.T == T
        end
    end
end

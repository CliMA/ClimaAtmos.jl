#=
Allocation regression tests for microphysics code.

Consolidates all allocation tests to guard against
accidental heap allocations that break GPU safety.
=#

using Test
using ClimaAtmos
import ClimaAtmos as CA

import StaticArrays as SA
import Thermodynamics as TD
import ClimaParams as CP
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.Microphysics0M as CM0
import CloudMicrophysics.MicrophysicsSolvers as MS

import ClimaAtmos: limit_sink

import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore as CC
import ClimaAtmos.Parameters as CAP

include("../../test_helpers.jl")

# ============================================================================
# Scalar-level allocation tests
#
# NOTE: Each test uses a "function barrier" pattern: the warmup + @allocated
# call is wrapped in a helper function that is itself called twice. This
# prevents @allocated from reporting false-positive allocations caused by
# boxed temporaries at top-level scope.
# ============================================================================

# --- Function barrier helpers ---

function _allocs_cloud_fraction_simple()
    FT = Float64
    σ_floor = CA.CloudFractionFloor(FT(1e-7), FT(0))
    CA._compute_cloud_fraction(
        FT(5e-5), FT(-1e-4), FT(3.16e-4), FT(1), σ_floor,
    )
    return @allocated CA._compute_cloud_fraction(
        FT(5e-5),
        FT(-1e-4),
        FT(3.16e-4),
        FT(1),
        σ_floor,
    )
end

function _allocs_cloud_fraction_fused(thp, sgs_quad)
    FT = Float64
    T = FT(280.0)
    ρ = FT(1.0)
    q_tot = FT(0.011)
    q_liq = FT(1e-3)
    q_ice = FT(0)
    T′T′ = FT(1.0)
    q′q′ = FT(1e-6)
    corr_Tq = FT(0)
    α = FT(1)
    σ_floor = CA.CloudFractionFloor(FT(1e-7), FT(0))
    c = FT(3)
    CA._compute_cloud_fraction(
        thp,
        T,
        ρ,
        q_tot,
        q_liq,
        q_ice,
        sgs_quad,
        T′T′,
        q′q′,
        corr_Tq,
        α,
        σ_floor,
        c,
    )
    return @allocated CA._compute_cloud_fraction(
        thp,
        T,
        ρ,
        q_tot,
        q_liq,
        q_ice,
        sgs_quad,
        T′T′,
        q′q′,
        corr_Tq,
        α,
        σ_floor,
        c,
    )
end

function _allocs_remove_precipitation(mp, thp)
    FT = Float64
    T = FT(280.0)
    ρ = FT(1.0)
    q_liq = FT(0.001)
    q_ice = FT(0.0005)
    q_vap_sat = TD.q_vap_saturation(thp, T, ρ)
    CM0.remove_precipitation(mp.precip, q_liq, q_ice, q_vap_sat)
    return @allocated CM0.remove_precipitation(mp.precip, q_liq, q_ice, q_vap_sat)
end

function _allocs_energy_helper(thp)
    FT = Float64
    T = FT(280.0)
    q_liq = FT(0.001)
    q_ice = FT(0.0005)
    Φ = FT(1000.0)
    CA.e_tot_0M_precipitation_sources_helper(thp, T, q_liq, q_ice, Φ)
    return @allocated CA.e_tot_0M_precipitation_sources_helper(thp, T, q_liq, q_ice, Φ)
end

function _allocs_limit_sink()
    FT = Float64
    limit_sink(FT(-0.01), FT(0.01), FT(60.0), 1)
    return @allocated limit_sink(FT(-0.01), FT(0.01), FT(60.0), 1)
end

function _allocs_sgs_sat_adj(thp, quad)
    FT = Float64
    ρ = FT(1.0)
    T_mean = FT(280.0)
    q_mean = FT(0.01)
    T′T′ = FT(1.0)
    q′q′ = FT(1e-6)
    corr_Tq = FT(0.6)
    q_min = FT(1e-10)
    ClimaAtmos.compute_sgs_saturation_adjustment(
        thp, quad, ρ, T_mean, q_mean, T′T′, q′q′, corr_Tq,
    )
    return @allocated ClimaAtmos.compute_sgs_saturation_adjustment(
        thp, quad, ρ, T_mean, q_mean, T′T′, q′q′, corr_Tq,
    )
end

function _allocs_displacement_condensate(::Type{FT}) where {FT}
    σ = FT(1e-3)
    args = (FT(-1.4e-3), σ, FT(0.8) * σ, FT(-0.5) * σ)
    ClimaAtmos.displacement_condensate(args...)
    return @allocated ClimaAtmos.displacement_condensate(args...)
end

function _allocs_sgs_moments_curvature(thp, quad, ::Type{FT}) where {FT}
    ρ, T = FT(1.1), FT(288)
    q_tot = TD.q_vap_saturation(thp, T, ρ) - FT(3e-4)
    args = (thp, ρ, T, q_tot, FT(5e-5), quad, FT(0.25), FT(2.5e-7), FT(0.6), FT(1))
    ClimaAtmos._compute_sgs_moments(args..., q_tot, FT(4e-4), FT(-3e-4))
    return @allocated ClimaAtmos._compute_sgs_moments(
        args..., q_tot, FT(4e-4), FT(-3e-4),
    )
end

function _allocs_sigma_S_and_beta_T(thp, ::Type{FT}) where {FT}
    ρ = FT(1.1347)
    T = FT(283.8034)
    T′T′ = FT(6.9575e-3)
    q′q′ = FT(2.0623e-9)
    corr = FT(1.0)
    σ_S = ClimaAtmos._sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr)
    ClimaAtmos.sgs_temperature_regression(thp, T, ρ, σ_S, T′T′, q′q′, corr)
    a_σ = @allocated ClimaAtmos._sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr)
    a_β = @allocated ClimaAtmos.sgs_temperature_regression(
        thp, T, ρ, σ_S, T′T′, q′q′, corr,
    )
    return a_σ + a_β
end

function _allocs_conditional_1m(thp, cmp, quad, ::Type{FT}, T = FT(285)) where {FT}
    ρ = FT(1.1)
    q_sat = TD.q_vap_saturation(thp, T, ρ)
    mu_S = FT(-1.5) * FT(4e-4)
    q_tot = q_sat + mu_S
    q_lcl = FT(3e-5)
    q_rai = FT(1e-5)
    mom = ClimaAtmos._compute_sgs_moments(
        thp, ρ, T, q_tot, q_lcl, quad, FT(0.25), FT(2.5e-7), FT(0.5), FT(0.7),
        q_tot - q_rai,
    )
    opts = ClimaAtmos.SGSMicrophysicsOptions(;
        ξ_liq = FT(0.1), ξ_ice = FT(0.1),
        precip_incloud_fraction = FT(0.5), precip_frac_floor = FT(0.1),
    )
    q0 = SA.SVector{4, FT}(q_lcl, FT(0), q_rai, FT(0))
    z4 = zero(q0)
    t_p = ClimaAtmos.sgs_precip_shaft_threshold(FT(0.4), mom.sigma_S)
    ClimaAtmos._compact_conditional_rule(
        mom.sigma_S, -mom.λ_lagrange / FT(0.7), -mom.λ_eq, t_p,
    )
    ClimaAtmos._sgs_cell_step_1m(
        MS.FixedDensityEnergy(), quad, opts, cmp, thp, ρ, T, FT(0.1), q_tot,
        q0, z4, z4, FT(0.25), FT(2.5e-7), FT(0.5), mom, FT(0.7), FT(0.4),
        FT(180),
    )
    a_mom = @allocated ClimaAtmos._compute_sgs_moments(
        thp, ρ, T, q_tot, q_lcl, quad, FT(0.25), FT(2.5e-7), FT(0.5), FT(0.7),
        q_tot - q_rai,
    )
    a_rule = @allocated ClimaAtmos._compact_conditional_rule(
        mom.sigma_S, -mom.λ_lagrange / FT(0.7), -mom.λ_eq, t_p,
    )
    a_step = @allocated ClimaAtmos._sgs_cell_step_1m(
        MS.FixedDensityEnergy(), quad, opts, cmp, thp, ρ, T, FT(0.1), q_tot,
        q0, z4, z4, FT(0.25), FT(2.5e-7), FT(0.5), mom, FT(0.7), FT(0.4),
        FT(180),
    )
    return a_mom + a_rule + a_step
end

# NOTE: closure-based tests are omitted here because Julia closures inherently
# allocate ~352 bytes from closure capture. In production, integrate_over_sgs
# is always called with functors (e.g. Microphysics0MEvaluator), which are
# zero-allocation.

struct TestEvaluator{FT}
    a::FT
    b::FT
end
(ev::TestEvaluator)(T, q) = ev.a * T + ev.b * q

function _allocs_integrate_sgs_functor(quad, ::Type{FT}) where {FT}
    T_mean = FT(280.0)
    q_mean = FT(0.01)
    T′T′ = FT(1.0)
    q′q′ = FT(1e-6)
    corr_Tq = FT(0.6)
    evaluator = TestEvaluator(FT(2), FT(3))
    ClimaAtmos.integrate_over_sgs(evaluator, quad, q_mean, T_mean, q′q′, T′T′, corr_Tq)
    return @allocated ClimaAtmos.integrate_over_sgs(
        evaluator, quad, q_mean, T_mean, q′q′, T′T′, corr_Tq,
    )
end

# --- Tests ---

@testset "Allocation Tests" begin

    @testset "Scalar functions" begin

        FT = Float64
        toml_dict = CP.create_toml_dict(FT)
        thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
        mp = CMP.Microphysics0MParams(toml_dict)
        quad = ClimaAtmos.SGSQuadrature(FT; quadrature_order = 3)

        # Warm up the barrier functions themselves (JIT)
        _allocs_cloud_fraction_simple()
        _allocs_cloud_fraction_fused(thp, quad)
        _allocs_remove_precipitation(mp, thp)
        _allocs_energy_helper(thp)
        _allocs_limit_sink()
        _allocs_sgs_sat_adj(thp, quad)
        _allocs_integrate_sgs_functor(quad, FT)

        @testset "_compute_cloud_fraction" begin
            @test _allocs_cloud_fraction_simple() == 0
            @test _allocs_cloud_fraction_fused(thp, quad) == 0
        end

        @testset "CM0 + energy helper + limit_sink" begin
            @test _allocs_remove_precipitation(mp, thp) == 0
            @test _allocs_energy_helper(thp) == 0
            @test _allocs_limit_sink() == 0
        end

        @testset "compute_sgs_saturation_adjustment" begin
            @test _allocs_sgs_sat_adj(thp, quad) == 0
        end

        @testset "displacement_condensate and curvature moments" begin
            for FTi in (Float32, Float64)
                @testset "FT = $FTi" begin
                    @test _allocs_displacement_condensate(FTi) == 0
                    qi = ClimaAtmos.SGSQuadrature(FTi; quadrature_order = 3)
                    thpi = TD.Parameters.ThermodynamicsParameters(
                        CP.create_toml_dict(FTi),
                    )
                    @test _allocs_sgs_moments_curvature(thpi, qi, FTi) == 0
                end
            end
        end

        @testset "GaussianSGS moments and 1M tendencies (node rule)" begin
            for FTi in (Float32, Float64)
                @testset "FT = $FTi" begin
                    tomli = CP.create_toml_dict(FTi)
                    thpi = TD.Parameters.ThermodynamicsParameters(tomli)
                    cmpi = CMP.Microphysics1MParams(tomli)
                    _allocs_sigma_S_and_beta_T(thpi, FTi)
                    @test _allocs_sigma_S_and_beta_T(thpi, FTi) == 0
                    qi = ClimaAtmos.SGSQuadrature(
                        FTi;
                        quadrature_order = 3,
                        distribution = ClimaAtmos.GaussianSGS(),
                    )
                    # 285 K: no temperature split; 273.4 K: the spread straddles freezing
                    for Ti in FTi.((285, 273.4))
                        _allocs_conditional_1m(thpi, cmpi, qi, FTi, Ti)
                        # With `--check-bounds=yes`, the `BoundsError` branches of
                        # the SGS node arrays put the arrays on the heap.
                        @test _allocs_conditional_1m(thpi, cmpi, qi, FTi, Ti) == 0 skip =
                            Base.JLOptions().check_bounds == 1
                    end
                end
            end
        end

        @testset "integrate_over_sgs (functor)" begin
            for FTi in (Float32, Float64)
                @testset "FT = $FTi" begin
                    qi = ClimaAtmos.SGSQuadrature(FTi; quadrature_order = 3)
                    _allocs_integrate_sgs_functor(qi, FTi)
                    @test _allocs_integrate_sgs_functor(qi, FTi) == 0
                end
            end
        end
    end

end

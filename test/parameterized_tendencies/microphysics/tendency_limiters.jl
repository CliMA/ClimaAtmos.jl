#=
Unit tests for tendency_limiters.jl

Tests cover:
1. `limit()` - basic rate limiting
2. `limit_sink()` - sink-only tendency limiting
=#

using Test
using ClimaAtmos

# Import functions under test
import ClimaAtmos: limit, limit_sink

@testset "Tendency Limiters" begin

    @testset "limit()" begin
        dt = 1.0
        q = 0.01  # 10 g/kg

        @testset "basic functionality" begin
            # Single sink: can deplete all of q in one timestep
            @test limit(q, dt, 1) ≈ q / dt

            # Multiple sinks: each gets fraction of available
            @test limit(q, dt, 2) ≈ q / (2 * dt)
            @test limit(q, dt, 3) ≈ q / (3 * dt)
        end

        @testset "edge cases" begin
            # Zero quantity
            @test limit(0.0, dt, 2) == 0.0

            # Negative quantity (clamped to zero)
            @test limit(-0.001, dt, 2) == 0.0
        end

        @testset "type stability" begin
            @test eltype(limit(Float32(q), Float32(dt), 2)) == Float32
            @test eltype(limit(Float64(q), Float64(dt), 2)) == Float64
        end
    end



    @testset "limit_sink()" begin
        dt = 1.0

        @testset "sources pass through unchanged" begin
            # Positive tendency (source) should not be limited
            @test limit_sink(0.1, 0.001, dt) == 0.1
            @test limit_sink(0.001, 0.0, dt) == 0.001  # Even with zero q
        end

        @testset "small sinks pass through" begin
            # Sink well within budget → passes through
            q = 0.01
            S = -0.0001  # |S| = 0.0001, budget = 0.01/(1*3) = 0.0033
            @test limit_sink(S, q, dt) ≈ S
        end

        @testset "large sinks are limited" begin
            q = 0.001
            S = -0.01  # |S| = 0.01, budget = 0.001/(1*3) ≈ 0.000333
            L = limit_sink(S, q, dt)
            @test L < 0.0              # Still a sink
            @test abs(L) < abs(S)      # Magnitude reduced
            @test abs(L) ≈ q / (dt * 3)  # Clamped to budget
        end

        @testset "zero quantity prevents depletion" begin
            L = limit_sink(-0.1, 0.0, dt)
            @test L ≈ 0.0 atol = 1e-15
        end

        @testset "custom n parameter" begin
            q = 0.001
            S = -0.01
            L3 = limit_sink(S, q, dt, 3)
            L5 = limit_sink(S, q, dt, 5)
            @test abs(L5) < abs(L3)  # More sinks = tighter limit
        end

        @testset "type stability" begin
            @test eltype(limit_sink(Float32(-0.01), Float32(0.001), Float32(1.0))) ==
                  Float32
            @test eltype(limit_sink(Float64(-0.01), Float64(0.001), Float64(1.0))) ==
                  Float64
        end
    end
end

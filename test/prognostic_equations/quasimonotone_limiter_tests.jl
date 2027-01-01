using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields, Geometry

include("../test_helpers.jl")

limited_box_simulation(job_id, options...) =
    small_box_simulation(job_id, "apply_sem_quasimonotone_limiter" => true, options...)

@testset "SEM quasimonotone limiter" begin
    @testset "a uniform tracer stays uniform in a converging flow" begin
        (; Y, p) = limited_box_simulation("limiter_uniform_tracer")
        FT = eltype(Y)
        q_tot = FT(0.01)
        (; x) = Fields.coordinate_field(Y.c)
        @. Y.c.ρq_tot = Y.c.ρ * q_tot
        @. Y.c.uₕ = CA.C12(Geometry.UVVector(10 * sin(2 * FT(π) * x / 8000), zero(x)))

        U = explicit_stage(Y, p, FT(10))
        ᶜδρ = @. abs(U.c.ρ / Y.c.ρ - 1)
        @test maximum(ᶜδρ) > 0.05
        ᶜδq_tot = @. abs(U.c.ρq_tot / U.c.ρ - q_tot) / q_tot
        @test maximum(ᶜδq_tot) < 100 * eps(FT)
    end

    @testset "negative density before the averaging" begin
        (; Y, p) = limited_box_simulation("limiter_strong_wind")
        (; x) = Fields.coordinate_field(Y.c)
        @. Y.c.ρq_tot = Y.c.ρ * 0.01 * (1 + 0.5 * sin(2 * π * x / 8000))
        @. Y.c.uₕ = CA.C12(Geometry.UVVector(50 + zero(x), zero(x)))
        U = explicit_stage(Y, p, 5.0)
        (Yₜ, Yₜ_lim) = (zero(Y), zero(Y))
        CA.remaining_tendency!(Yₜ, Yₜ_lim, Y, p, 0.0)
        @test minimum(@. Y.c.ρ + 5 * Yₜ_lim.c.ρ) < 0
        @test sum(U.c.ρq_tot) ≈ sum(Y.c.ρq_tot) rtol = 1e-12
        @test 0.004 < minimum(@. U.c.ρq_tot / U.c.ρ)
        @test maximum(@. U.c.ρq_tot / U.c.ρ) < 0.02
    end
end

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

    @testset "only the selected tracers are limited" begin
        species = "sem_quasimonotone_limiter_species"
        (; Y, p) = limited_box_simulation("limiter_species", species => ["ρq_tot"])
        ref_Y = copy(Y)
        @. ref_Y.c.ρq_tot = Y.c.ρ * 0.01
        @. ref_Y.c.ρq_lcl = Y.c.ρ * 1e-4
        (; x) = Fields.coordinate_field(Y.c)
        @. Y.c.ρq_tot = ref_Y.c.ρq_tot * (1 + sin(x / 300))
        @. Y.c.ρq_lcl = ref_Y.c.ρq_lcl * (1 + sin(x / 300))
        before = copy(Y)
        CA.limiters_func!(Y, p, 0.0, ref_Y)
        @test maximum(@. abs(Y.c.ρq_tot - before.c.ρq_tot)) > 1e-3
        @test maximum(@. abs(Y.c.ρq_lcl - before.c.ρq_lcl)) == 0

        # The density and the total energy follow total water, as vapor.
        thp = CA.CAP.thermodynamics_params(p.params)
        ᶜe_vap = @. CA.TD.internal_energy_vapor(thp, p.precomputed.ᶜT) + p.core.ᶜΦ
        ᶜΔρq_tot = @. Y.c.ρq_tot - before.c.ρq_tot
        @test maximum(@. abs(Y.c.ρ - before.c.ρ - ᶜΔρq_tot)) < 1e-14
        @test maximum(@. abs(Y.c.ρe_tot - before.c.ρe_tot - ᶜΔρq_tot * ᶜe_vap)) < 1e-8

        @test_throws "@name(q_tot)" limited_box_simulation(
            "limiter_name",
            species => "q_tot",
        )
    end

    @testset "nonnegative bounds change only elements with negative values" begin
        bounds = "sem_quasimonotone_limiter_bounds" => "nonnegative"
        (; Y, p) = limited_box_simulation("limiter_nonnegative", bounds)
        ref_Y = copy(Y)
        @. ref_Y.c.ρq_tot = Y.c.ρ * 0.01
        (; x) = Fields.coordinate_field(Y.c)
        # Negative at some nodes with x > 4000 m, and positive on average in each element
        @. Y.c.ρq_tot = ref_Y.c.ρq_tot * (1 + 1.2 * sin(2 * π * x / 8000))
        before = copy(Y)
        CA.limiters_func!(Y, p, 0.0, ref_Y)
        @test minimum(before.c.ρq_tot) < 0
        @test minimum(Y.c.ρq_tot) >= 0
        @test sum(Y.c.ρq_tot) ≈ sum(before.c.ρq_tot) rtol = 1e-14
        ᶜδρq_tot = @. ifelse(x < 4000, abs(Y.c.ρq_tot - before.c.ρq_tot), zero(x))
        @test maximum(ᶜδρq_tot) == 0
    end

    @testset "negative density before the averaging, $bounds bounds" for bounds in
                                                                         (
        "neighborhood",
        "nonnegative",
    )
        (; Y, p) = limited_box_simulation(
            "limiter_strong_wind_$bounds",
            "sem_quasimonotone_limiter_bounds" => bounds,
        )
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

    @testset "configurations without effect or support" begin
        bounds = "sem_quasimonotone_limiter_bounds"
        @test_logs (:warn, r"without `apply_sem_quasimonotone_limiter") match_mode = :any small_box_simulation(
            "limiter_off",
            bounds => "nonnegative",
        )
        @test_throws "must be `neighborhood` or `nonnegative`" limited_box_simulation(
            "limiter_bounds",
            bounds => "positive",
        )
        @test_throws "does not support `config: plane`" limited_box_simulation(
            "limiter_plane",
            "config" => "plane",
        )
        @test_logs (:warn, r"has no effect in a column") match_mode = :any limited_box_simulation(
            "limiter_column",
            "config" => "column",
        )
    end
end

using Test
import Random
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields, Geometry

include("../test_helpers.jl")

condensate_box_simulation(job_id, options...) =
    small_box_simulation(job_id, "apply_condensate_mass_limiter" => true, options...)

@testset "limited mass of an element and level ($FT)" for FT in (Float32, Float64)
    rng = Random.Xoshiro(1)
    for case in 1:500
        ρ = FT(1) .+ FT(0.01) .* rand(rng, FT, 1, 4, 4, 1)
        WJ = FT(1e5) .* (FT(0.2) .+ rand(rng, FT, 1, 4, 4, 1))
        q = FT(1e-3) .* rand(rng, FT, 1, 4, 4, 1) .* (rand(rng, 1, 4, 4, 1) .> 0.4)
        bounds = (zero(FT), FT(0.8e-3) * rand(rng, FT))
        is_clear = q .== 0
        undershoots = case % 3 == 0
        undershoots && (q[2] = -FT(1e-5))
        ρq = ρ .* q
        mass = sum(Float64.(ρq) .* WJ)
        CA.limit_mass_slab!(ρq, ρ, WJ, bounds)
        q_mean = mass / sum(Float64.(ρ) .* WJ)
        tolerance = 100 * eps(FT) * 1e-3
        @test sum(Float64.(ρq) .* WJ) ≈ mass atol = tolerance * sum(WJ)
        @test maximum(ρq ./ ρ) <= max(bounds[2], q_mean) + tolerance
        @test minimum(ρq ./ ρ) >= min(bounds[1], q_mean) - tolerance
        # Nodes without condensate receive none while the other nodes have room.
        cloudy_room = sum((ρ .* WJ)[.!is_clear]) * bounds[2] > 1.001 * mass
        cloudy_room && !undershoots && @test all(iszero, ρq[is_clear])
    end
end

@testset "condensate moves with its water and energy" begin
    (; Y, p) = condensate_box_simulation("condensate_limiter_transfer")
    FT = eltype(Y)
    (; x, y) = Fields.coordinate_field(Y.c)
    ref_Y = copy(Y)
    @. ref_Y.c.ρq_lcl = Y.c.ρ * 1e-4 * max(sin(x / 700), 0)
    @. ref_Y.c.ρq_icl = Y.c.ρ * 1e-5 * (1 + cos(y / 900) / 2)
    @. ref_Y.c.ρe_tot += Y.c.ρ * 2000 * sin(y / 1100)
    @. ref_Y.c.ρq_tot = Y.c.ρ * 0.01 + ref_Y.c.ρq_lcl + ref_Y.c.ρq_icl
    # Condensate above and below the bounds, at the same vapor
    @. Y.c.ρq_lcl = ref_Y.c.ρq_lcl * (1 + sin(y / 200) / 2) - Y.c.ρ * 1e-6
    @. Y.c.ρq_icl = ref_Y.c.ρq_icl * (1 + sin(x / 300) / 2)
    @. Y.c.ρe_tot = ref_Y.c.ρe_tot
    @. Y.c.ρq_tot = Y.c.ρ * 0.01 + Y.c.ρq_lcl + Y.c.ρq_icl
    CA.set_precomputed_quantities!(Y, p, FT(0))
    before = copy(Y)
    ᶜT_before = copy(p.precomputed.ᶜT)
    CA.limiters_func!(Y, p, FT(0), ref_Y)

    @test minimum(before.c.ρq_lcl) < 0
    @test minimum(Y.c.ρq_lcl) >= 0
    @test maximum(@. before.c.ρq_lcl / Y.c.ρ) > 1.4e-4
    @test maximum(@. Y.c.ρq_lcl / Y.c.ρ) <= 1e-4 * (1 + 100 * eps(FT))
    for name in (:ρq_tot, :ρq_lcl, :ρq_icl, :ρe_tot)
        @test sum(getproperty(Y.c, name)) ≈ sum(getproperty(before.c, name)) rtol = 1e-13
    end
    ᶜΔq_vap = @. (
        (Y.c.ρq_tot - Y.c.ρq_lcl - Y.c.ρq_icl) -
        (before.c.ρq_tot - before.c.ρq_lcl - before.c.ρq_icl)
    ) / Y.c.ρ
    @test maximum(@. abs(ᶜΔq_vap)) < 100 * eps(FT)
    @test maximum(@. abs(Y.c.ρ - before.c.ρ)) == 0

    # The temperature stays where condensate only leaves.
    CA.set_precomputed_quantities!(Y, p, FT(0))
    ᶜonly_loses = @. Y.c.ρq_lcl <= before.c.ρq_lcl && Y.c.ρq_icl <= before.c.ρq_icl
    ᶜΔT = @. ifelse(ᶜonly_loses, abs(p.precomputed.ᶜT - ᶜT_before), zero(FT))
    @test 0 < count(parent(ᶜonly_loses)) < length(parent(ᶜonly_loses))
    @test maximum(ᶜΔT) < 1e-9
end

@testset "the vapor stays if the quasimonotone limiter is also active" begin
    options = "apply_sem_quasimonotone_limiter" => true
    (; Y, p) = condensate_box_simulation("condensate_limiter_quasimonotone", options)
    (; x) = Fields.coordinate_field(Y.c)
    @. Y.c.uₕ = CA.C12(Geometry.UVVector(10 + zero(x), zero(x)))
    @. Y.c.ρq_lcl = Y.c.ρ * 1e-3 * (abs(x - 4000) < 1100)
    @. Y.c.ρq_tot = Y.c.ρ * 0.01 + Y.c.ρq_lcl
    U = explicit_stage(Y, p, 10.0)
    @test maximum(@. abs(U.c.ρq_lcl - Y.c.ρq_lcl)) > 1e-5
    @test maximum(@. abs((U.c.ρq_tot - U.c.ρq_lcl) / U.c.ρ - 0.01)) < 1e-12
end

@testset "a complete time step" begin
    function largest_condensate(limit)
        (; Y, simulation) = small_box_simulation(
            "condensate_limiter_step_$limit",
            "apply_condensate_mass_limiter" => limit,
            "z_elem" => 40,
        )
        (; x) = Fields.coordinate_field(Y.c)
        @. Y.c.uₕ = CA.C12(Geometry.UVVector(10 + zero(x), zero(x)))
        @. Y.c.ρq_lcl = Y.c.ρ * 1e-3 * (abs(x - 4000) < 1100)
        @. Y.c.ρq_tot += Y.c.ρq_lcl
        mass = sum(Y.c.ρ)
        CA.CTS.step!(simulation.integrator)
        (; u) = simulation.integrator
        @test sum(u.c.ρ) ≈ mass rtol = 1e-4
        @test all(isfinite, parent(u.c))
        return maximum(@. u.c.ρq_lcl / u.c.ρ)
    end
    # The transport creates a new maximum in the cloud only without the limiter.
    @test largest_condensate(true) < 0.95 * largest_condensate(false)
end

@testset "uniform condensate stays uniform in a converging flow" begin
    (; Y, p) = condensate_box_simulation("condensate_limiter_uniform")
    FT = eltype(Y)
    q_lcl = FT(1e-4)
    (; x) = Fields.coordinate_field(Y.c)
    @. Y.c.ρq_tot = Y.c.ρ * 0.01
    @. Y.c.ρq_lcl = Y.c.ρ * q_lcl
    @. Y.c.uₕ = CA.C12(Geometry.UVVector(10 * sin(2 * FT(π) * x / 8000), zero(x)))
    U = explicit_stage(Y, p, FT(10))
    @test maximum(@. abs(U.c.ρ / Y.c.ρ - 1)) > 0.05
    @test maximum(@. abs(U.c.ρq_lcl / U.c.ρ - q_lcl)) < 100 * eps(FT) * q_lcl
end

@testset "negative density before the averaging" begin
    (; Y, p) = condensate_box_simulation("condensate_limiter_strong_wind")
    (; x) = Fields.coordinate_field(Y.c)
    @. Y.c.ρq_tot = Y.c.ρ * 0.01
    @. Y.c.ρq_lcl = Y.c.ρ * 1e-3 * (abs(x - 4000) < 1100)
    @. Y.c.uₕ = CA.C12(Geometry.UVVector(50 + zero(x), zero(x)))
    U = explicit_stage(Y, p, 5.0)
    @test sum(U.c.ρq_lcl) ≈ sum(Y.c.ρq_lcl) rtol = 1e-12
    @test minimum(U.c.ρq_lcl) >= 0
    @test maximum(@. U.c.ρq_lcl / U.c.ρ) < 2e-3
end

# A band of cloud in a wind along the band, and the state after one explicit stage.
# The shear of the wind gives a horizontal diffusivity, and the transport has no effect.
function diffuse_cloud_band(job_id, limit)
    (; Y, p) = small_box_simulation(
        job_id,
        "smagorinsky_lilly" => "UV_W",
        "apply_condensate_mass_limiter" => limit,
        "apply_sem_quasimonotone_limiter" => limit,
    )
    (; x) = Fields.coordinate_field(Y.c)
    @. Y.c.uₕ = CA.C12(Geometry.UVVector(zero(x), 30 * sin(2 * π * x / 8000)))
    @. Y.c.ρq_lcl = Y.c.ρ * 1e-3 * (abs(x - 4000) < 1100)
    @. Y.c.ρq_tot = 10 * Y.c.ρq_lcl
    U = explicit_stage(Y, p, 10.0)
    (Yₜ, Yₜ_lim) = (zero(Y), zero(Y))
    CA.remaining_tendency!(Yₜ, Yₜ_lim, Y, p, 0.0)
    return (; Y, U, Yₜ = Yₜ .+ Yₜ_lim)
end

@testset "the limiters act on the horizontal Smagorinsky-Lilly diffusion" begin
    free = diffuse_cloud_band("cloud_diffusion", false)
    limited = diffuse_cloud_band("limited_cloud_diffusion", true)
    for name in (:ρq_lcl, :ρq_tot)
        ρχ₀ = getproperty(limited.Y.c, name)
        ρχ = getproperty(limited.U.c, name)
        @test minimum(getproperty(free.U.c, name)) < -1e-3 * maximum(ρχ₀)
        @test minimum(ρχ) >= 0
        @test sum(ρχ) ≈ sum(ρχ₀) rtol = 1e-12
        @test maximum(@. abs(ρχ - ρχ₀)) > 1e-2 * maximum(ρχ₀)
    end
    # The sum of the limited and the other tendencies does not change
    for name in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl)
        ᶜx = getproperty(free.Yₜ.c, name)
        ᶜΔx = getproperty(limited.Yₜ.c, name) .- ᶜx
        @test maximum(abs, ᶜΔx) < 1e-12 * maximum(abs, ᶜx)
    end
end

@testset "configurations without effect or support" begin
    @test_throws "does not support `config: plane`" condensate_box_simulation(
        "condensate_limiter_plane",
        "config" => "plane",
    )
    @test_logs (:warn, r"has no effect in this model") match_mode = :any condensate_box_simulation(
        "condensate_limiter_0M",
        "microphysics_model" => "0M",
    )
    @test_logs (:warn, r"does not apply horizontal tracer limiters") match_mode = :any condensate_box_simulation(
        "condensate_limiter_rosenbrock",
        "ode_algo" => "SSPKnoth",
    )
end

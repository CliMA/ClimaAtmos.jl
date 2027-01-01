using Test
import Random
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields, Geometry

include("../test_helpers.jl")

limit_masses = "apply_condensate_mass_limiter" => true
box_2M_simulation(job_id, options...) = small_box_simulation(
    job_id,
    "microphysics_model" => "2M",
    "use_sgs_quadrature" => false,
    options...,
)

@testset "limited number of an element and level ($FT)" for FT in (Float32, Float64)
    rng = Random.Xoshiro(1)
    for case in 1:500
        WJ = FT(1e5) .* (FT(0.2) .+ rand(rng, FT, 1, 4, 4, 1))
        ρq = FT(1e-3) .* rand(rng, FT, 1, 4, 4, 1) .* (rand(rng, 1, 4, 4, 1) .> 0.3)
        ρn = FT(1e11) .* max.(ρq, FT(1e-5)) .* exp.(randn(rng, FT, 1, 4, 4, 1))
        case % 2 == 0 && (ρn[rand(rng, 1:16, 2)] .*= -FT(0.1))
        bounds = FT(1e11) .* (rand(rng, FT), 1 + rand(rng, FT))
        limited = copy(ρn)
        CA.limit_ratio_slab!(limited, ρq, WJ, bounds)

        integral(x) = sum(Float64.(x) .* WJ)
        @test integral(limited) ≈ integral(ρn) atol = 20 * eps(FT) * integral(abs.(ρn))
        # Nodes without condensate keep a positive number, and lose a negative one.
        has_mass = CA.has_condensate.(ρq)
        @test limited[.!has_mass] == max.(ρn[.!has_mass], 0)
        mean_ratio = integral(limited .* has_mass) / integral(ρq)
        ratios = limited[has_mass] ./ ρq[has_mass]
        @test minimum(ratios) >= min(bounds[1], mean_ratio) * (1 - 20 * eps(FT))
        @test maximum(ratios) <= max(bounds[2], mean_ratio) * (1 + 20 * eps(FT))
    end
end

@testset "a rounding error of the mass counts as no mass ($FT)" for FT in (Float32, Float64)
    WJ = ones(FT, 1, 4, 4, 1)
    bounds = (FT(1e11), FT(1e11))
    limited = map((zero(FT), eps(FT) / 100)) do ρq_clear
        ρq = fill(FT(1e-3), 1, 4, 4, 1)
        ρn = fill(FT(1e8), 1, 4, 4, 1)
        (ρq[1], ρn[1]) = (ρq_clear, FT(5e7))
        CA.limit_ratio_slab!(ρn, ρq, WJ, bounds)
        ρn
    end
    @test limited[1] == limited[2]
    @test limited[1][1] == FT(5e7)
end

(; Y, p) = box_2M_simulation("moment_ratio_limiter", limit_masses)
FT = eltype(Y)
(; x) = Fields.coordinate_field(Y.c)
species = ((:ρq_lcl, :ρn_lcl), (:ρq_rai, :ρn_rai))

@testset "bounds of the number per mass" begin
    # The number is negative at some nodes, and positive on average in each element.
    @. Y.c.ρq_lcl = Y.c.ρ * 1e-4
    @. Y.c.ρq_rai = Y.c.ρ * 1e-4
    @. Y.c.ρn_lcl = Y.c.ρ * 1e8 * (1 + 1.2 * sin(2 * π * x / 8000))
    @. Y.c.ρn_rai = Y.c.ρ * 1e4 * (1 + 1.2 * sin(2 * π * x / 8000))
    before = copy(Y)
    CA.limiters_func!(Y, p, FT(0), before)
    for (_, ρn) in species
        (ᶜρn, ᶜρn_before) = (getproperty(Y.c, ρn), getproperty(before.c, ρn))
        @test minimum(ᶜρn_before) < 0
        @test minimum(ᶜρn) == 0
        @test sum(ᶜρn) ≈ sum(ᶜρn_before)
    end

    # Newly activated droplets beside a cloud have almost no mass, and stay.
    @. Y.c.ρq_lcl = Y.c.ρ * ifelse(x < 3000, 1e-4, 1e-12)
    @. Y.c.ρn_lcl = Y.c.ρ * 1e8
    CA.limiters_func!(Y, p, FT(0), copy(Y))
    @test maximum(@. abs(Y.c.ρn_lcl / Y.c.ρ - 1e8)) < 1e-6 * 1e8
end

@testset "a state without transport stays, also with particles above the largest mean mass" begin
    (; pdf_c, pdf_r) = CA.CAP.microphysics_2m_params(p.params).warm_rain.seifert_beheng
    @. Y.c.ρq_lcl = Y.c.ρ * 1e-4
    @. Y.c.ρq_rai = Y.c.ρ * 1e-4
    @. Y.c.ρn_lcl = Y.c.ρq_lcl / $(pdf_c.xc_max) * (1 + 0.8 * sin(2 * π * x / 8000))
    @. Y.c.ρn_rai = Y.c.ρq_rai / $(pdf_r.xr_max) * (1 + 0.8 * sin(2 * π * x / 8000))
    before = copy(Y)
    CA.limiters_func!(Y, p, FT(0), before)
    @test Y.c.ρn_lcl ≈ before.c.ρn_lcl rtol = 100 * eps(FT)
    @test Y.c.ρn_rai ≈ before.c.ρn_rai rtol = 100 * eps(FT)
end

@testset "a uniform number per mass stays uniform in the transport of a cloud" begin
    @. Y.c.uₕ = CA.C12(Geometry.UVVector(FT(10), zero(x)))
    @. Y.c.ρq_lcl = Y.c.ρ * 1e-3 * (abs(x - 4000) < 1100)
    @. Y.c.ρq_rai = Y.c.ρq_lcl / 10
    @. Y.c.ρn_lcl = Y.c.ρq_lcl * 1e11
    @. Y.c.ρn_rai = Y.c.ρq_rai * 1e7
    @. Y.c.ρq_tot = Y.c.ρ * 0.01 + Y.c.ρq_lcl + Y.c.ρq_rai
    U = explicit_stage(Y, p, FT(10))
    for ((ρq, ρn), r) in zip(species, (1e11, 1e7))
        (ᶜρq, ᶜρn) = (getproperty(U.c, ρq), getproperty(U.c, ρn))
        @test maximum(@. abs(ᶜρn - r * ᶜρq)) < 1e-12 * maximum(ᶜρn)
        @test maximum(@. abs(ᶜρn - $(getproperty(Y.c, ρn)))) > 1e-3 * maximum(ᶜρn)
    end
end

@testset "the bounds are the extrema over the element and its neighbors" begin
    @. Y.c.uₕ = CA.C12(Geometry.UVVector(zero(x), zero(x)))
    @. Y.c.ρq_lcl = Y.c.ρ * 1e-4
    ref_Y = copy(Y)
    @. ref_Y.c.ρn_lcl = Y.c.ρ * 1e8 * ifelse(x < 4100, 1, 2)
    # A ratio between those of the element and its neighbor stays.
    @. Y.c.ρn_lcl = Y.c.ρ * 1e8 * clamp(x / 2000, 1, 2)
    before = copy(Y)
    CA.limiters_func!(Y, p, FT(0), ref_Y)
    ᶜΔρn = @. ifelse(2000 < x < 4000, abs(Y.c.ρn_lcl - before.c.ρn_lcl), zero(x))
    @test maximum(ᶜΔρn) < 1e-6 * 1e8
    # A ratio above the largest one does not.
    @. Y.c.ρn_lcl = ref_Y.c.ρn_lcl * (0.7 + 0.5 * sin(x / 200))
    @test maximum(@. Y.c.ρn_lcl / Y.c.ρq_lcl) > 2.2e12
    CA.limiters_func!(Y, p, FT(0), ref_Y)
    @test maximum(@. Y.c.ρn_lcl / Y.c.ρq_lcl) <= 2e12 * (1 + 100 * eps(FT))
end

@testset "clear air receives no droplets if the quasimonotone limiter is also active" begin
    options = (limit_masses, "apply_sem_quasimonotone_limiter" => true)
    (; Y, p) = box_2M_simulation("moment_ratio_limiter_quasimonotone", options...)
    (; x) = Fields.coordinate_field(Y.c)
    @. Y.c.uₕ = CA.C12(Geometry.UVVector(10 + zero(x), zero(x)))
    # The number per mass of air is uniform in the cloud, so the transport overshoots it.
    @. Y.c.ρn_lcl = Y.c.ρ * 1e8 * (abs(x - 4000) < 1100)
    @. Y.c.ρq_lcl = Y.c.ρn_lcl * 1e-11 * (1 + sin(2 * π * x / 2000) / 2)
    @. Y.c.ρq_tot = Y.c.ρ * 0.01 + Y.c.ρq_lcl
    U = explicit_stage(Y, p, 10.0)
    ᶜρn_clear = @. ifelse(CA.has_condensate(U.c.ρq_lcl), zero(x), abs(U.c.ρn_lcl))
    @test maximum(ᶜρn_clear) < 1e-12 * maximum(U.c.ρn_lcl)
end

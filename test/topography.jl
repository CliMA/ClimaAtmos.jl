using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore.Geometry as Geometry
import ClimaCore: Domains, Fields, Meshes, Operators, Quadratures, Spaces, Topologies

include("test_helpers.jl")

@testset "Topography" begin

    @testset "DCMIP200 topography" begin
        (; FT, coords) = get_spherical_spaces()
        topo = CA.topography_dcmip200.(coords)

        # Maximum height is 2000 m, minimum is 0
        @test extrema(topo) == (FT(0), FT(2000))

        # Peak is at equator (lat=0), longitude=-90 (= 3/2 * 180 - 360)
        loc = findmax(parent(topo))
        @test parent(coords.lat)[loc[2]] == FT(0)
        @test parent(coords.long)[loc[2]] == FT(-90)
    end

    @testset "Hughes2023 topography" begin
        (; FT, coords) = get_spherical_spaces()
        topo = CA.topography_hughes2023.(coords)

        # Maximum height is close to 2000 m (h₀), minimum is near 0
        @test maximum(topo) <= FT(2000)
        @test minimum(topo) >= FT(0)

        # No NaNs
        @test !any(isnan, topo)
    end

    @testset "CosineTopography (3D)" begin
        FT = Float64
        topo = CA.CosineTopography{3, FT}(; h_max = 100.0, λ = 1000.0)

        # Test peak at origin
        coord = (; x = FT(0), y = FT(0))
        @test CA.topography_function(topo, coord) == FT(100)

        # Test trough at half wavelength
        coord_half = (; x = FT(500), y = FT(0))
        @test CA.topography_function(topo, coord_half) ≈ FT(-100) atol = eps(FT)
    end

    @testset "CosineTopography (2D)" begin
        FT = Float64
        topo = CA.CosineTopography{2, FT}(; h_max = 50.0, λ = 2000.0)

        # Test peak at origin
        coord = (; x = FT(0))
        @test CA.topography_function(topo, coord) == FT(50)

        # Test trough at half wavelength
        coord_half = (; x = FT(1000))
        @test CA.topography_function(topo, coord_half) ≈ FT(-50) atol = eps(FT)
    end

    @testset "AgnesiTopography" begin
        FT = Float64
        topo = CA.AgnesiTopography{FT}(; h_max = 1000.0, x_center = 500.0, a = 100.0)

        # Peak at x_center
        @test CA.topography_function(topo, (; x = FT(500))) == FT(1000)

        # Half-height at x = x_center ± a
        @test CA.topography_function(topo, (; x = FT(600))) == FT(500)

        # Decays smoothly away from center
        @test CA.topography_function(topo, (; x = FT(0))) < FT(50)
    end

    @testset "ScharTopography" begin
        FT = Float64
        topo =
            CA.ScharTopography{FT}(; h_max = 500.0, x_center = 1000.0, λ = 200.0, a = 100.0)

        # Peak at x_center
        @test CA.topography_function(topo, (; x = FT(1000))) == FT(500)

        # Zero at half-wavelength from center (due to cos² term)
        @test CA.topography_function(topo, (; x = FT(1100))) ≈ FT(0) atol = 1e-6

        # Non-negative everywhere
        for x in FT.(0:100:2000)
            @test CA.topography_function(topo, (; x)) >= FT(0)
        end
    end

    # The operators of the fit must match those of the dynamics, or the noise
    # bound would not measure the noise that the model generates. The fit itself
    # runs on a synthetic ridge and basin, so the test needs no elevation dataset.
    @testset "CrestPreservingFit" begin
        mesh = Meshes.EquiangularCubedSphere(Domains.SphereDomain(6.371e6), 6)
        quad = Quadratures.GLL{4}()
        sem = CA.SerialSphereDiscretization(mesh, quad)
        N = length(sem.M)
        @test N == 6 * (6 * 3)^2 + 2
        @test sum(sem.M) ≈ 4π * 6.371e6^2 rtol = 1e-3

        # The Laplacian agrees with the ClimaCore operator after DSS
        context = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        space = Spaces.SpectralElementSpace2D(Topologies.Topology2D(context, mesh), quad)
        coords = Fields.coordinate_field(space)
        field = @. sind(coords.long) * cosd(coords.lat)^2
        wdiv = Operators.Divergence{Operators.WeakForm}()
        grad = Operators.Gradient()
        laplacian = @. wdiv(grad(field))
        Spaces.weighted_dss!(laplacian)
        nodal = @. sind(sem.lon) * cosd(sem.lat)^2
        expected = (-(sem.K * nodal) ./ sem.M)[sem.node]
        @test vec(parent(laplacian)) ≈ vec(expected) rtol = 1e-8

        # A uniform elevation has no slope jumps and no spurious acceleration,
        # and the block means reproduce it
        @test maximum(abs, sem.J * ones(N)) < 1e-15
        # A smooth field has jumps only from truncation error, here 2% of its
        # slope on elements 15° wide
        @test maximum(abs, sem.J * nodal) < 0.05 / 6.371e6
        @test sem.B * ones(N) ≈ ones(size(sem.B, 1))
        thermo_params = CA.TD.Parameters.ThermodynamicsParameters(Float64)
        flat = CA.rest_state_acceleration(sem, fill(1000.0, N), thermo_params)
        ridge_noise = CA.rest_state_acceleration(sem, 1000 .* abs.(nodal), thermo_params)
        @test maximum(flat) < 1e-6 * maximum(ridge_noise)

        # A 4 km ridge along 60°E on a 500 m continent, with ocean elsewhere
        lon, lat = -179.5:1.0:179.5, -89.5:1.0:89.5
        elevation(λ, φ) =
            abs(φ) < 40 && 20 < λ < 100 ? 500 + 3500 * exp(-((λ - 60) / 4)^2) : -4000.0
        z = [elevation(λ, φ) for λ in lon, φ in lat]
        fit = CA.CrestPreservingFit(; iterations = 10)
        h = CA.fit_elevation(fit, sem, lon, lat, z, 5.0)
        h_mean, land_fraction = CA.cell_means(sem, lon, lat, z)
        @test all(>=(0), h)
        @test all(iszero, h[land_fraction .< fit.ocean_land_fraction])

        diffused = max.(h_mean, 0)
        for _ in 1:CA.topography_diffusion_iterations(5.0)
            diffused .-= 0.05 * sem.Δh^2 .* (sem.K * diffused) ./ sem.M
        end
        @test maximum(diffused) < maximum(h) < 4500
    end

    @testset "MeshWarpType constructors" begin
        # LinearWarp is a singleton
        @test CA.LinearWarp() isa CA.MeshWarpType

        # SLEVEWarp has parameters
        sleve = CA.SLEVEWarp{Float64}(; eta = 0.8, s = 12.0)
        @test sleve.eta == 0.8
        @test sleve.s == 12.0
    end
end

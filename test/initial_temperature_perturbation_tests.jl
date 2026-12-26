using Test
import ClimaAtmos as CA
import ClimaCore: Domains, Fields, Geometry, Meshes, Spaces, Topologies

@testset "Initial temperature perturbation (SplitMix64 Rademacher)" begin
    for FT in (Float32, Float64)
        @testset "Spherical and planar _rademacher_δT ($FT)" begin
            A = FT(1e-4)
            # Spherical (lat, long)
            c1 = Geometry.LatLongZPoint(FT(10.0), FT(20.0), FT(500.0))
            c2 = Geometry.LatLongZPoint(FT(10.0), FT(20.0), FT(500.0))
            v1 = @inferred CA.Setups._rademacher_δT(c1, 3, 1, A)
            @test v1 isa FT
            @test abs(v1) === A
            @test v1 === CA.Setups._rademacher_δT(c2, 3, 1, A)

            # Planar (x, y) varies with both x and y
            vals_y = [
                CA.Setups._rademacher_δT(
                    Geometry.XYZPoint(FT(100), FT(1000 * j), FT(500)), 1, 7, A,
                ) for j in 1:16
            ]
            @test all(v -> abs(v) === A, vals_y)
            @test length(unique(vals_y)) == 2
        end

        @testset "Field apply_initial_temperature_perturbation! ($FT)" begin
            h_domain = Domains.SphereDomain(FT(6.371e6))
            h_mesh = Meshes.EquiangularCubedSphere(h_domain, 2)
            h_topo = Topologies.Topology2D(
                CA.ClimaComms.SingletonCommsContext(CA.ClimaComms.CPUSingleThreaded()),
                h_mesh,
            )
            h_space = Spaces.SpectralElementSpace2D(
                h_topo, Spaces.Quadratures.GLL{4}(),
            )
            z_domain = Domains.IntervalDomain(
                Geometry.ZPoint(FT(0)), Geometry.ZPoint(FT(1e4));
                boundary_names = (:bottom, :top),
            )
            z_mesh = Meshes.IntervalMesh(z_domain; nelems = 4)
            z_space = Spaces.CenterFiniteDifferenceSpace(
                CA.ClimaComms.CPUSingleThreaded(), z_mesh,
            )
            c_space = Spaces.ExtrudedFiniteDifferenceSpace(h_space, z_space)

            ᶜT_base = Fields.ones(FT, c_space) .* FT(280)
            ᶜT_work = copy(ᶜT_base)

            # A = 0 is a bitwise no-op
            @test isnothing(
                CA.Setups.apply_initial_temperature_perturbation!(ᶜT_work, FT(0), 1),
            )
            @test parent(ᶜT_work) == parent(ᶜT_base)

            # A > 0 applies ±A before DSS
            A = FT(1e-3)
            CA.Setups.apply_initial_temperature_perturbation!(
                ᶜT_work, A, 1; apply_dss = false,
            )
            δ = parent(ᶜT_work) .- parent(ᶜT_base)
            @test all(x -> isapprox(abs(x), A; atol = 2 * eps(FT(280))), δ)
            @test any(>(0), δ) && any(<(0), δ)

            # Different seeds produce different patterns
            ᶜT_s2 = copy(ᶜT_base)
            CA.Setups.apply_initial_temperature_perturbation!(
                ᶜT_s2, A, 2; apply_dss = false,
            )
            @test parent(ᶜT_s2) != parent(ᶜT_work)
        end
    end

    @testset "Setup constructor wiring" begin
        amip = CA.Setups.AMIPFromERA5(
            "20100101";
            initial_temperature_perturbation = 1e-4,
            initial_perturbation_seed = 42,
        )
        @test amip.initial_temperature_perturbation == 1e-4
        @test amip.initial_perturbation_seed == 42

        mff = CA.Setups.MoistFromFile(
            "dummy.nc";
            initial_temperature_perturbation = 2e-4,
            initial_perturbation_seed = 7,
        )
        @test mff.initial_temperature_perturbation == 2e-4
        @test mff.initial_perturbation_seed == 7

        wm = CA.Setups.WeatherModel(
            "20100101";
            initial_temperature_perturbation = 3e-4,
            initial_perturbation_seed = 9,
        )
        @test wm.initial_temperature_perturbation == 3e-4
        @test wm.initial_perturbation_seed == 9
    end
end

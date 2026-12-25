using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Setups as Setups
import ClimaCore: CommonSpaces, Fields, Geometry, Grids, Spaces

vertical_args = (; z_elem = 4, z_min = 0, z_max = 1e4, staggering = Grids.CellCenter())
horizontal_box_args = (;
    x_min = 0,
    x_max = 1e5,
    y_min = 0,
    y_max = 1e5,
    x_elem = 3,
    y_elem = 3,
    periodic_x = true,
    periodic_y = true,
    n_quad_points = 4,
)
sphere_args = (; radius = 6.371e6, h_elem = 2, n_quad_points = 4)

@testset "Pointwise perturbation ($FT)" for FT in (Float32, Float64)
    A = FT(1e-4)
    points = (
        Geometry.LatLongZPoint(FT(10), FT(20), FT(500)),
        Geometry.XYZPoint(FT(100), FT(1000), FT(500)),
        Geometry.XZPoint(FT(100), FT(500)),
        Geometry.ZPoint(FT(500)),
    )
    for point in points
        δT = @inferred Setups.rademacher_value(point, 3, -1, A)
        @test δT isa FT
        @test abs(δT) === A
    end
    # The sign depends on each horizontal coordinate.
    signs_x = map(
        i -> Setups.rademacher_value(
            Geometry.XYZPoint(FT(1000 * i), FT(0), FT(500)), 1, 7, A), 1:32)
    signs_y = map(
        i -> Setups.rademacher_value(
            Geometry.XYZPoint(FT(0), FT(1000 * i), FT(500)), 1, 7, A), 1:32)
    @test length(unique(signs_x)) == length(unique(signs_y)) == 2
end

@testset "Field perturbation ($FT)" for FT in (Float32, Float64)
    spaces = (;
        sphere = CommonSpaces.ExtrudedCubedSphereSpace(
            FT;
            vertical_args...,
            sphere_args...,
        ),
        box = CommonSpaces.Box3DSpace(FT; vertical_args..., horizontal_box_args...),
        column = CommonSpaces.ColumnSpace(FT; vertical_args...),
    )
    A = FT(1e-2)
    @testset "$name" for (name, space) in pairs(spaces)
        field(amplitude, seed) = Setups.perturbation_field(
            Setups.RademacherPerturbation(; amplitude, seed),
            space,
        )
        ᶜδT = field(A, 1)
        @test all(==(A), abs.(Array(parent(ᶜδT))))
        @test parent(ᶜδT) == parent(field(A, 1))
        patterns = map(
            seed -> Array(parent(field(A, seed))),
            1:8,
        )
        @test length(unique(patterns)) > 1
        if name != :column
            @test abs(sum(patterns[1]) / length(patterns[1])) < A / 5
        end

        # The base temperature is discontinuous across elements, as regridded
        # file data can be.
        ᶜT_file = FT(280) .+ field(1, 2)
        ᶜT = copy(ᶜT_file)
        Setups.add_perturbation!(ᶜT, Setups.RademacherPerturbation(; seed = 1))
        @test parent(ᶜT) == parent(ᶜT_file)

        Setups.add_perturbation!(
            ᶜT,
            Setups.RademacherPerturbation(; amplitude = A, seed = 1),
        )
        @test parent(ᶜT) != parent(ᶜT_file)
        @test maximum(abs, Array(parent(ᶜT) .- parent(ᶜT_file))) <= A + 4 * eps(FT(280))
        # A continuous field is a fixed point of direct stiffness summation.
        if CA.do_dss(space)
            ᶜδT = ᶜT .- ᶜT_file
            ᶜδT_dss = copy(ᶜδT)
            Spaces.weighted_dss!(ᶜδT_dss)
            @test maximum(abs, Array(parent(ᶜδT_dss .- ᶜδT))) <= 4 * eps(FT(280))
        end
    end
end

@testset "Config options reach the setups" begin
    parsed_args = Dict(
        "start_date" => "20100101",
        "era5_initial_condition_dir" => nothing,
        "era5_ic_full_pressure" => false,
        "initial_temperature_perturbation" => 1e-4,
        "initial_perturbation_seed" => 42,
    )
    for (initial_condition, setup_type) in (
        "AMIPFromERA5" => Setups.AMIPFromERA5,
        "WeatherModel" => Setups.WeatherModel,
        @__FILE__() => Setups.MoistFromFile,
    )
        parsed_args["initial_condition"] = initial_condition
        setup = CA.get_setup_type(parsed_args, nothing)
        @test setup isa setup_type
        @test setup.temperature_perturbation ===
              Setups.RademacherPerturbation(; amplitude = 1e-4, seed = 42)
    end
    @test iszero(Setups.AMIPFromERA5("20100101").temperature_perturbation.amplitude)
    @test iszero(Setups.WeatherModel("20100101").temperature_perturbation.amplitude)
    @test iszero(Setups.MoistFromFile("file.nc").temperature_perturbation.amplitude)
end

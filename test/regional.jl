using Dates: DateTime
using LinearAlgebra: norm
using Test

import Adapt
import NCDatasets

import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore:
    Domains, Fields, Geometry, InputOutput, Meshes, Quadratures, Spaces, Topologies

import ClimaAtmos as CA

const RADIUS = 6.371229e6

make_patch(::Type{FT}, ne, nx, ny; center_lat = 0, center_long = 0) where {FT} =
    CA.CubedSpherePatch(
        Domains.SphereDomain{FT}(RADIUS), ne, nx, ny;
        center_lat, center_long,
    )

function patch_space(mesh; n_quad_points = 4)
    context = ClimaComms.SingletonCommsContext()
    topology =
        Topologies.Topology2D(context, mesh, Topologies.spacefillingcurve(mesh))
    return Spaces.SpectralElementSpace2D(topology, Quadratures.GLL{n_quad_points}())
end

latlong(point) =
    Geometry.LatLongPoint(point, Geometry.SphericalGlobalGeometry(oftype(point.x1, RADIUS)))

# An array with the size of the parent array of `coord_field`, true on the nodes that
# lie on the lateral boundary
is_boundary_node(coord_field, mesh) =
    Array(parent(map(coord -> CA.boundary_distance(mesh, coord), coord_field))) .< 1e-2

@testset "CubedSpherePatch ($FT)" for FT in (Float32, Float64)
    rtol = FT == Float32 ? 1e-5 : 1e-10

    @testset "unrotated patch is a block of panel 1 of the cubed sphere" begin
        ne = 6
        sphere = Meshes.EquiangularCubedSphere(Domains.SphereDomain{FT}(RADIUS), ne)
        for (nx, ny) in ((6, 6), (4, 2))
            patch = make_patch(FT, ne, nx, ny)
            offset = CartesianIndex((ne - nx) ÷ 2, (ne - ny) ÷ 2)
            mismatch(elem, ξ) = norm(
                Geometry.components(Meshes.coordinates(patch, elem, ξ)) -
                Geometry.components(
                    Meshes.coordinates(sphere, CartesianIndex(elem + offset, 1), ξ),
                ),
            )
            points = (1, 2, 3, 4, (FT(0.3), FT(-0.7)), (FT(-1), FT(1)))
            @test maximum(
                mismatch(elem, ξ) for elem in Meshes.elements(patch), ξ in points
            ) < rtol * RADIUS
        end
    end

    @testset "center and extent of a patch at ($lat, $long)" for (lat, long) in (
        (40, -100), (-35, 150), (0, 0),
    )
        (ne, nx, ny) = (30, 10, 8)
        mesh = make_patch(FT, ne, nx, ny; center_lat = lat, center_long = long)
        center = latlong(Meshes.coordinates(mesh, CartesianIndex(nx ÷ 2, ny ÷ 2), 3))
        @test center.lat ≈ lat atol = 1e-3
        @test center.long ≈ long atol = 1e-3
        # The central meridian of the patch is a great circle, along which `ny`
        # elements span 90° ny / ne.
        for (elem, vert, Δlat) in (
            (CartesianIndex(nx ÷ 2, ny), 3, 45 * ny / ne),
            (CartesianIndex(nx ÷ 2, 1), 2, -45 * ny / ne),
        )
            edge = latlong(Meshes.coordinates(mesh, elem, vert))
            @test edge.lat ≈ lat + Δlat atol = 1e-3
            @test edge.long ≈ long atol = 1e-3
        end
        # On the equator, the same holds along the longitudes.
        if lat == 0
            east = latlong(Meshes.coordinates(mesh, CartesianIndex(nx, ny ÷ 2), 3))
            @test east.lat ≈ 0 atol = 1e-3
            @test east.long ≈ long + 45 * nx / ne atol = 1e-3
        end
    end

    @testset "area" begin
        # Solid angle of an equiangular rectangle with angular half-widths a and b
        (ne, nx, ny) = (30, 10, 8)
        (a, b) = (π / 4) .* (nx, ny) ./ ne
        area = 4 * asin(sin(a) * sin(b)) * RADIUS^2
        space = patch_space(make_patch(FT, ne, nx, ny; center_lat = 40, center_long = -100))
        @test sum(ones(space)) ≈ area rtol = FT == Float32 ? 1e-4 : 1e-6
    end

    @testset "point location" begin
        mesh = make_patch(FT, 30, 10, 8; center_lat = 40, center_long = -100)
        for elem in Meshes.elements(mesh), ξ in ((0.2, -0.4), (-0.9, 0.9), (0.0, 0.0))
            point = Meshes.coordinates(mesh, elem, FT.(ξ))
            for coord in (point, latlong(point))
                @test Meshes.containing_element(mesh, coord) == elem
                @test CA.contains_point(mesh, coord)
                @test all(
                    isapprox.(
                        Meshes.reference_coordinates(mesh, elem, coord), ξ;
                        atol = FT == Float32 ? 1e-3 : 1e-9,
                    ),
                )
            end
        end
        # The antipode, and a point just beyond the northern edge
        @test !CA.contains_point(mesh, Geometry.LatLongPoint(FT(-40), FT(80)))
        beyond = Geometry.LatLongPoint(FT(52.5), FT(-100))
        @test !CA.contains_point(mesh, beyond)
        @test Meshes.containing_element(mesh, beyond)[2] == 8
    end

    @testset "faces" begin
        (nx, ny) = (5, 3)
        mesh = make_patch(FT, 6, nx, ny; center_lat = 40, center_long = -100)
        @test Meshes.boundary_names(mesh) == (:west, :east, :south, :north)
        faces = [(elem, face) for elem in Meshes.elements(mesh), face in 1:4]
        face_names = [Meshes.boundary_face_name(mesh, f...) for f in faces]
        @test count(==(:west), face_names) == count(==(:east), face_names) == ny
        @test count(==(:south), face_names) == count(==(:north), face_names) == nx
        @test all(
            Meshes.is_boundary_face(mesh, f...) == !isnothing(name) for
            (f, name) in zip(faces, face_names)
        )
        topology = Spaces.topology(patch_space(mesh))
        @test Topologies.boundary_names(topology) == Meshes.boundary_names(mesh)
        @test sum(
            length(Topologies.boundary_faces(topology, i)) for i in 1:4
        ) == 2 * (nx + ny)
        # The two elements at an interior face share its vertices, in reverse order.
        for (elem, face) in faces
            Meshes.is_boundary_face(mesh, elem, face) && continue
            (other, other_face, reversed) = Meshes.opposing_face(mesh, elem, face)
            @test reversed
            @test Meshes.opposing_face(mesh, other, other_face)[1:2] == (elem, face)
            vertices(e, f) = (f, mod1(f + 1, 4)) .|> v -> Meshes.coordinates(mesh, e, v)
            for (v1, v2) in zip(vertices(elem, face), reverse(vertices(other, other_face)))
                @test norm(Geometry.components(v1) - Geometry.components(v2)) <
                      rtol * RADIUS
            end
        end
    end

    @testset "boundary distance" begin
        (nx, ny) = (6, 4)
        mesh = make_patch(FT, 30, nx, ny; center_lat = 40, center_long = -100)
        for elem in Meshes.elements(mesh)
            (x, y) = elem.I
            # Vertex 3 is the corner of the element toward the east and north.
            corner = latlong(Meshes.coordinates(mesh, elem, 3))
            distance = CA.boundary_distance(mesh, corner)
            @test distance ≈ min(x, nx - x, y, ny - y) atol = 1e-3
        end
        beyond = Geometry.LatLongPoint(FT(50), FT(-100))
        @test CA.boundary_distance(mesh, beyond) < 0
    end

    @testset "latitude-longitude output box" begin
        for (lat, long) in ((40, -100), (-35, 179), (0, 0))
            mesh = make_patch(FT, 30, 10, 8; center_lat = lat, center_long = long)
            ((long_min, long_max), (lat_min, lat_max)) = CA.inscribed_latlong_box(mesh)
            @test long_min < long < long_max
            @test lat_min < lat < lat_max
            # The patch spans 24° of latitude along its central meridian.
            @test lat_max - lat_min > 12

            (longs, lats) = CA.latlong_output_points(mesh, 4)
            @test all(
                CA.contains_point(mesh, Geometry.LatLongPoint(φ, λ)) for φ in lats,
                λ in longs
            )
            # One point per node: 90° / 30 elements / 3 nodes = 1°
            @test maximum(diff(lats)) ≈ 1 atol = 0.1
            @test maximum(diff(longs)) ≈ 1 atol = 0.1
            @test length.(CA.latlong_output_points(mesh, 4, (12, 7, 10))) == (12, 7)
        end
        rejects_pole(mesh) =
            try
                CA.inscribed_latlong_box(mesh)
                false
            catch err
                occursin("contains a pole", sprint(showerror, err))
            end
        @test rejects_pole(make_patch(FT, 30, 10, 8; center_lat = -88))
        @test rejects_pole(make_patch(FT, 30, 10, 8; center_lat = 88))
    end

    @testset "bounding box and input data box" begin
        mesh = make_patch(FT, 30, 10, 8; center_lat = 40, center_long = -100)
        ((long_min, long_max), (lat_min, lat_max)) = CA.bounding_latlong_box(mesh)
        latlong(coord) = Geometry.LatLongPoint(
            coord, Geometry.SphericalGlobalGeometry(mesh.domain.radius),
        )
        vertices = [
            latlong(Meshes.coordinates(mesh, elem, vert)) for
            elem in Meshes.elements(mesh), vert in 1:4
        ]
        @test all(p -> long_min - 0.01 <= p.long <= long_max + 0.01, vertices)
        @test all(p -> lat_min - 0.01 <= p.lat <= lat_max + 0.01, vertices)
        # The box is tight: the patch reaches each of its sides
        @test minimum(p -> p.lat, vertices) ≈ lat_min atol = 0.1
        @test maximum(p -> p.long, vertices) ≈ long_max atol = 0.1

        (longs, lats) = CA.input_data_latlong_box(mesh)
        @test all(isinteger, (longs..., lats...))
        @test longs[1] <= long_min - 1 && longs[2] >= long_max + 1
        @test lats[1] <= lat_min - 1 && lats[2] >= lat_max + 1
        @test longs[2] - longs[1] < long_max - long_min + 4

        # A longitude in [0°, 360°) gives the same box
        @test CA.input_data_latlong_box(
            make_patch(FT, 30, 10, 8; center_lat = 40, center_long = 260),
        ) == (longs, lats)
        # All longitudes across the antimeridian and around a pole
        (longs, lats) = CA.input_data_latlong_box(
            make_patch(FT, 30, 10, 8; center_lat = 40, center_long = 175),
        )
        @test longs == (-180, 180) && lats[2] < 90
        (longs, lats) =
            CA.input_data_latlong_box(make_patch(FT, 30, 10, 8; center_lat = 88))
        @test longs == (-180, 180) && lats[2] == 90 && lats[1] > 60
        # A global mesh needs global data
        global_mesh = Meshes.EquiangularCubedSphere(mesh.domain, 4)
        @test isnothing(CA.input_data_latlong_box(global_mesh))
    end

    @testset "checkpoint" begin
        space = patch_space(make_patch(FT, 6, 3, 2; center_lat = 40, center_long = -100))
        field = Fields.coordinate_field(space).lat
        context = ClimaComms.context(space)
        mktempdir() do dir
            path = joinpath(dir, "field.hdf5")
            InputOutput.HDF5Writer(path, context) do writer
                InputOutput.write!(writer, field, "field")
            end
            InputOutput.HDF5Reader(path, context) do reader
                CA.cache_patch_meshes!(reader)
                restored = InputOutput.read_field(reader, "field")
                @test Spaces.topology(axes(restored)).mesh ==
                      Spaces.topology(space).mesh
                @test parent(restored) == parent(field)
                @test parent(Fields.coordinate_field(axes(restored)).long) ==
                      parent(Fields.coordinate_field(space).long)
            end
        end
    end

    @test_throws ArgumentError make_patch(FT, 6, 7, 4)
end

@testset "Lateral relaxation weight ($FT)" for FT in (Float32, Float64)
    (width, timescale, dt) = (FT(4), FT(600), FT(100))
    # `oftype` rather than `FT`: Julia 1.10 does not infer through a captured type
    weight(distance) =
        CA.lateral_relaxation_weight(width, timescale, oftype(dt, distance), dt)
    @test @inferred(weight(1)) isa FT
    @test weight(0) == 1
    @test weight(width) == 0
    @test weight(2 * width) == 0
    # Inside the zone, the relaxation at rate 1 / timescale is integrated exactly
    # over the timestep, and the rate falls to one half in the middle of the zone.
    @test weight(0.06) ≈ 1 - exp(-dt / timescale) rtol = 1e-2
    @test weight(width / 2) ≈ 1 - exp(-dt / (2 * timescale))
    @test issorted(weight.(range(0, 1.1 * width, 200)); rev = true)
    # A timescale much shorter than the timestep restores the target without
    # overshooting it.
    @test CA.lateral_relaxation_weight(width, FT(1), FT(1), dt) ≈ 1
end

@testset "Regional simulation" begin
    FT = Float32
    output_dir = mktempdir()
    config = CA.AtmosConfig(
        Dict(
            "config" => "regional",
            "FLOAT_TYPE" => string(FT),
            "initial_condition" => "DryBaroclinicWave",
            "microphysics_model" => "dry",
            "disable_surface_flux_tendency" => true,
            "h_elem" => 6,
            "x_elem" => 4,
            "y_elem" => 4,
            "center_lat" => 40.0,
            "center_long" => -100.0,
            "lateral_relaxation_width" => 1.0,
            "z_elem" => 8,
            "z_stretch" => false,
            "dt" => "200secs",
            "t_end" => "800secs",
            "output_default_diagnostics" => false,
            "output_dir" => output_dir,
        );
        job_id = "regional_test",
    )
    simulation = CA.get_simulation(config)
    (; p, u) = simulation.integrator
    Y₀ = copy(u)
    mesh = Spaces.topology(Spaces.horizontal_space(axes(u.c))).mesh
    @test mesh isa CA.CubedSpherePatch
    @test CA.issphere(axes(u.c))

    ᶜboundary = is_boundary_node(Fields.coordinate_field(u.c), mesh)
    ᶠboundary = is_boundary_node(Fields.coordinate_field(u.f), mesh)
    # 4 edges of 4 elements with 4 nodes each, less the 4 corners counted twice
    @test count(ᶜboundary) == 60 * Spaces.nlevels(axes(u.c))
    on_boundary(field, mask) = Array(parent(field))[mask .& trues(size(parent(field)))]
    in_interior(field, mask) = Array(parent(field))[.!mask .& trues(size(parent(field)))]

    @testset "explicit tendencies vanish on the boundary nodes" begin
        Yₜ = similar(u)
        Yₜ_lim = similar(u)
        CA.remaining_tendency!(Yₜ, Yₜ_lim, u, p, simulation.integrator.t)
        for (field, mask) in
            ((Yₜ.c.ρ, ᶜboundary), (Yₜ.c.uₕ, ᶜboundary), (Yₜ.c.ρe_tot, ᶜboundary))
            @test all(iszero, on_boundary(field, mask))
            @test any(!iszero, in_interior(field, mask))
        end
        @test all(iszero, on_boundary(Yₜ.f.u₃, ᶠboundary))
        # So do the Laplacians that the second pass of the hyperdiffusion reads
        CA.start_hyperdiffusion_tendency!(u, p)
        CA.finish_hyperdiffusion_dss!(p)
        CA.hold_hyperdiffusion_boundary!(p, p.atmos.lateral_relaxation)
        for ᶜ∇²χ in values(p.hyperdiff.ᶜ∇²)
            @test all(iszero, on_boundary(ᶜ∇²χ, ᶜboundary))
            @test any(!iszero, in_interior(ᶜ∇²χ, ᶜboundary))
        end
    end

    @testset "relaxation toward the initial state" begin
        Y = copy(Y₀)
        @. Y.c.ρ *= FT(1.1)
        Y.f.u₃ .+= Ref(CA.C3(FT(1)))
        CA.lateral_relaxation!(Y, p, simulation.integrator.t, p.atmos.lateral_relaxation)
        (; ᶜweight) = p.lateral_relaxation
        @test 0 < count(w -> 0 < w < 1, Array(parent(ᶜweight)))
        ᶜρ_relaxed = @. Y₀.c.ρ * (1 + FT(0.1) * (1 - ᶜweight))
        @test parent(Y.c.ρ) ≈ parent(ᶜρ_relaxed)
        # Vertical velocity is prescribed on the boundary only.
        @test on_boundary(Y.f.u₃, ᶠboundary) ≈ on_boundary(Y₀.f.u₃, ᶠboundary) atol =
            1e-5
        @test in_interior(Y.f.u₃, ᶠboundary) ≈ in_interior(Y₀.f.u₃, ᶠboundary) .+ 1
    end

    @testset "time stepping" begin
        @test CA.solve_atmos!(simulation).ret_code == :success
        Y = simulation.integrator.u
        for (field, field₀, mask) in (
            (Y.c.ρ, Y₀.c.ρ, ᶜboundary),
            (Y.c.uₕ, Y₀.c.uₕ, ᶜboundary),
            (Y.c.ρe_tot, Y₀.c.ρe_tot, ᶜboundary),
            (Y.f.u₃, Y₀.f.u₃, ᶠboundary),
        )
            @test all(isfinite, parent(field))
            # The boundary nodes hold the initial state to within roundoff, while
            # the interior evolves.
            atol = 10 * eps(FT) * maximum(abs, parent(field₀))
            @test on_boundary(field, mask) ≈ on_boundary(field₀, mask) atol = atol
            @test in_interior(field, mask) != in_interior(field₀, mask)
        end
    end
end

# Write a horizontally uniform, isothermal state in the layout that
# `Setups.overwrite_from_file!` reads.
function write_forcing_file(path; T, u)
    (longs, lats, zs) = (-180.0:30.0:180.0, -90.0:30.0:90.0, 0.0:5000.0:30000.0)
    NCDatasets.NCDataset(path, "c") do ds
        for (name, values, standard_name, units) in (
            ("lon", longs, "longitude", "degrees_east"),
            ("lat", lats, "latitude", "degrees_north"),
            ("z", zs, "altitude", "m"),
        )
            NCDatasets.defVar(
                ds, name, collect(values), (name,);
                attrib = ["standard_name" => standard_name, "units" => units],
            )
        end
        for (name, value) in
            (("p", 1e5), ("t", T), ("q", 1e-3), ("u", u), ("v", 0.0), ("w", 0.0))
            data = fill(value, length(longs), length(lats), length(zs))
            NCDatasets.defVar(ds, name, data, ("lon", "lat", "z"))
        end
    end
    return path
end

@testset "Lateral forcing from files" begin
    FT = Float32
    dir = mktempdir()
    files = [
        write_forcing_file(joinpath(dir, "1.nc"); T = 280.0, u = 10.0),
        write_forcing_file(joinpath(dir, "2.nc"); T = 290.0, u = 20.0),
        write_forcing_file(joinpath(dir, "3.nc"); T = 270.0, u = 0.0),
        joinpath(dir, "missing.nc"),
    ]
    interval = FT(3600)
    forcing = CA.LateralForcingFiles(files, interval)
    relaxation = CA.LateralRelaxation(; width = FT(1), timescale = FT(600), forcing)
    # The file names compare by value, for the hash of the model that a restart
    # checks, and are dropped on a device, where the model has to be isbits
    @test hash(forcing) == hash(CA.LateralForcingFiles(copy(files), interval))
    sponge = CA.AtmosSponge(; lateral_relaxation = relaxation)
    @test !isbitstype(typeof(sponge))
    @test isbitstype(typeof(Adapt.adapt(Array, sponge)))

    grid = CA.RegionalGrid(FT; h_elem = 6, x_elem = 2, y_elem = 2, z_elem = 8)
    (; center_space, face_space) = CA.get_spaces(grid)
    # The values are built here, not in the closures: Julia 1.10 does not infer
    # through a captured type
    center_state = (; ρ = FT(1), uₕ = CA.C12(FT(0), FT(0)), ρe_tot = FT(0), ρq_tot = FT(0))
    face_state = (; u₃ = CA.C3(FT(0)))
    Y = Fields.FieldVector(;
        c = map(_ -> center_state, Fields.local_geometry_field(center_space)),
        f = map(_ -> face_state, Fields.local_geometry_field(face_space)),
    )
    params = CA.ClimaAtmosParameters(FT)
    thermo_params = CA.Parameters.thermodynamics_params(params)
    # A width and a timescale of another float type are converted to that of dt
    relaxation64 = CA.LateralRelaxation(; width = 1.0, timescale = 600.0)
    cache64 = CA.lateral_relaxation_cache(Y, relaxation64, params, FT(60))
    @test eltype(cache64.ᶜweight) == FT
    states = map(1:3) do index
        state = copy(Y)
        CA.load_lateral_state!(state, forcing, index, thermo_params)
        state
    end
    # Compare each variable by itself, since their magnitudes differ by many orders.
    same_state(Y₁, Y₂) = all(propertynames(Y₁.c)) do name
        parent(getproperty(Y₁.c, name)) ≈ parent(getproperty(Y₂.c, name))
    end
    @test !same_state(states[1], states[2])
    zonal_wind(state) = Geometry.UVVector.(state.c.uₕ).components.data.:1
    @test all(≈(10), parent(zonal_wind(states[1])))
    @test all(≈(20), parent(zonal_wind(states[2])))

    # The state at the start of the simulation is the first file or, below, another.
    cache(Y_start) = (;
        params,
        lateral_relaxation = CA.lateral_relaxation_cache(
            Y_start,
            relaxation,
            params,
            FT(60),
        ),
    )
    p = cache(states[1])
    (; interval_index) = p.lateral_relaxation
    function target_at(p, elapsed_intervals)
        CA.update_lateral_target!(p, elapsed_intervals * interval, forcing)
        return p.lateral_relaxation.Y_target
    end
    @test same_state(target_at(p, FT(0)), states[1])
    (state₁, state₂, state₃) = states
    expected = @. FT(0.75) * state₁ + FT(0.25) * state₂
    @test same_state(target_at(p, FT(0.25)), expected)
    # The end of an interval belongs to it, so that no further file is read.
    @test same_state(target_at(p, FT(1)), state₂)
    @test interval_index[] == 1
    # So does a stage time that rounding puts just after the end.
    @test same_state(target_at(p, nextfloat(FT(1))), state₂)
    @test interval_index[] == 1
    expected = @. (state₂ + state₃) / 2
    @test same_state(target_at(p, FT(1.5)), expected)
    @test interval_index[] == 2
    @test same_state(target_at(p, FT(2)), state₃)
    @test_throws "not a file" target_at(p, FT(2.5))
    @test_throws "do not include" target_at(p, FT(3.5))
    # The target at the start is the first file whatever the initial state is.
    @test same_state(target_at(cache(state₃), FT(0)), state₁)
    # A simulation can start in a later interval.
    @test same_state(target_at(cache(state₁), FT(1.5)), expected)
end

@testset "Lateral forcing configuration" begin
    options(; kwargs...) = merge(
        Dict{String, Any}(
            "lateral_forcing_interval" => "6hours",
            "lateral_forcing_files" => nothing,
            "lateral_forcing_weather_model" => false,
            "initial_condition" => "WeatherModel",
            "start_date" => "20200101-0600",
            "era5_ic_full_pressure" => true,
        ),
        Dict(string(key) => value for (key, value) in kwargs),
    )
    @test isnothing(CA.lateral_forcing(options(), Float32))

    files = ["1.nc", "2.nc"]
    from_files =
        CA.lateral_forcing(options(; lateral_forcing_files = files), Float32)
    @test from_files isa CA.LateralForcingFiles{Float32}
    @test collect(from_files.files) == files
    @test from_files.interval == 6 * 3600

    era5 = (; lateral_forcing_weather_model = true)
    from_era5 = CA.lateral_forcing(options(; era5...), Float32)
    @test from_era5 ==
          CA.LateralForcingWeatherModel(DateTime(2020, 1, 1, 6), 21600.0f0, true)

    # The setup that reads the third boundary state, 12 hours after the start
    setup = CA.lateral_setup(from_era5, 3)
    @test setup.start_date == DateTime(2020, 1, 1, 18)
    @test setup.use_full_pressure
    @test iszero(setup.temperature_perturbation.amplitude)

    @test_throws "Set only one of" CA.lateral_forcing(
        options(; era5..., lateral_forcing_files = files), Float32,
    )
    @test_throws "requires the `WeatherModel`" CA.lateral_forcing(
        options(; era5..., initial_condition = "DryBaroclinicWave"), Float32,
    )
end

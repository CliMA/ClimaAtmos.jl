import ClimaCore: Geometry, Meshes, Domains, Topologies, InputOutput
import StaticArrays: SVector, SMatrix
import LinearAlgebra

"""
    CubedSpherePatch <: Meshes.AbstractMesh2D

A limited-area horizontal mesh on the sphere: a rectangular block of `nx × ny`
elements of an equiangular cubed-sphere panel, centered on the panel and rotated so
that the panel center lies at (`center_lat`, `center_long`).

The elements have the angular width `90° / ne` of the elements of an
`EquiangularCubedSphere` with `ne` elements per panel side, so `ne` sets the
resolution and `nx`, `ny` (each at most `ne`) set the extent of the patch. Elements
are indexed by `CartesianIndex{2}`, with the first index increasing toward local
east and the second toward local north at the patch center.

Since the domain is a `Domains.SphereDomain`, spaces built on this mesh carry
latitude-longitude coordinates and the spherical metric. The four edges of the patch
are boundaries named `:west`, `:east`, `:south`, and `:north`; these are exact
compass directions only at the patch center.

# Constructor

    CubedSpherePatch(domain::Domains.SphereDomain, ne, nx, ny; center_lat, center_long)

`center_lat` and `center_long` are in degrees.
"""
struct CubedSpherePatch{S <: Domains.SphereDomain, FT} <: Meshes.AbstractMesh2D
    domain::S
    ne::Int
    nx::Int
    ny::Int
    center_lat::FT
    center_long::FT
    """
    rotation that takes the center of panel 1 (0°N, 0°E) to the patch center
    """
    rotation::SMatrix{3, 3, FT, 9}
end

function CubedSpherePatch(
    domain::Domains.SphereDomain,
    ne::Integer,
    nx::Integer,
    ny::Integer;
    center_lat,
    center_long,
)
    FT = Domains.float_type(domain)
    1 <= nx <= ne && 1 <= ny <= ne || throw(
        ArgumentError("a patch of $nx × $ny elements does not fit on a panel of \
                       $ne × $ne elements"),
    )
    sinφ, cosφ = sincosd(FT(center_lat))
    sinλ, cosλ = sincosd(FT(center_long))
    # Columns are the images of the panel-1 basis: the outward normal at the panel
    # center, local east, and local north.
    rotation = SMatrix{3, 3, FT, 9}(
        cosφ * cosλ, cosφ * sinλ, sinφ,
        -sinλ, cosλ, 0,
        -sinφ * cosλ, -sinφ * sinλ, cosφ,
    )
    return CubedSpherePatch(
        domain, Int(ne), Int(nx), Int(ny), FT(center_lat), FT(center_long), rotation,
    )
end

function Base.summary(io::IO, mesh::CubedSpherePatch)
    print(io, mesh.nx, "×", mesh.ny, "-element CubedSpherePatch")
end
function Base.show(io::IO, mesh::CubedSpherePatch)
    summary(io, mesh)
    print(
        io, " (", mesh.ne, " elements per panel side) centered at (",
        mesh.center_lat, "°N, ", mesh.center_long, "°E) of ", mesh.domain,
    )
end

Meshes.domain(mesh::CubedSpherePatch) = mesh.domain
Meshes.elements(mesh::CubedSpherePatch) = CartesianIndices((mesh.nx, mesh.ny))
Meshes.boundary_names(::CubedSpherePatch) = (:west, :east, :south, :north)
Meshes.n_elements_per_panel_direction(mesh::CubedSpherePatch) = mesh.ne

function Meshes.element_horizontal_length_scale(mesh::CubedSpherePatch)
    FT = Domains.float_type(mesh.domain)
    return FT(sqrt(4 * pi / 6)) * mesh.domain.radius / mesh.ne
end

function Meshes.is_boundary_face(mesh::CubedSpherePatch, elem::CartesianIndex{2}, face)
    x, y = elem.I
    return face == 1 ? y == 1 :
           face == 2 ? x == mesh.nx : face == 3 ? y == mesh.ny : x == 1
end
function Meshes.boundary_face_name(
    mesh::CubedSpherePatch,
    elem::CartesianIndex{2},
    face,
)
    Meshes.is_boundary_face(mesh, elem, face) || return nothing
    return face == 1 ? :south : face == 2 ? :east : face == 3 ? :north : :west
end
function Meshes.opposing_face(mesh::CubedSpherePatch, elem::CartesianIndex{2}, face::Int)
    x, y = elem.I
    return face == 1 ? (CartesianIndex(x, y - 1), 3, true) :
           face == 2 ? (CartesianIndex(x + 1, y), 4, true) :
           face == 3 ? (CartesianIndex(x, y + 1), 1, true) :
           (CartesianIndex(x - 1, y), 2, true)
end

Topologies.spacefillingcurve(mesh::CubedSpherePatch) =
    Topologies.gilbertindices((mesh.nx, mesh.ny))

# Point of panel 1 with the panel coordinates ϕx, ϕy ∈ [-1, 1], before rotation.
function unrotated_point(mesh::CubedSpherePatch, ϕx, ϕy)
    ux = Meshes.tanpi(ϕx / 4)
    uy = Meshes.tanpi(ϕy / 4)
    ζ0 = mesh.domain.radius / hypot(ux, uy, 1)
    return SVector(ζ0, ux * ζ0, uy * ζ0)
end
function unrotated_vertex(mesh::CubedSpherePatch, elem::CartesianIndex{2}, vert)
    FT = Domains.float_type(mesh.domain)
    x, y = elem.I
    ϕx = FT(2 * (vert == 1 || vert == 4 ? x - 1 : x) - mesh.nx) / mesh.ne
    ϕy = FT(2 * (vert == 1 || vert == 2 ? y - 1 : y) - mesh.ny) / mesh.ne
    return unrotated_point(mesh, ϕx, ϕy)
end
unrotate(mesh::CubedSpherePatch, coord::Geometry.Cartesian123Point) =
    mesh.rotation' * Geometry.components(coord)
unrotate(mesh::CubedSpherePatch, coord::Geometry.LatLongPoint) = unrotate(
    mesh,
    Geometry.Cartesian123Point(
        coord,
        Geometry.SphericalGlobalGeometry(mesh.domain.radius),
    ),
)

function Meshes.coordinates(mesh::CubedSpherePatch, elem::CartesianIndex{2}, vert::Integer)
    Meshes.check_vertex_index(vert, 4)
    return Geometry.Cartesian123Point(
        (mesh.rotation * unrotated_vertex(mesh, elem, vert))...,
    )
end
# As for the cubed-sphere meshes, a point inside an element is the bilinear
# interpolant of the element vertices, projected onto the sphere.
function Meshes.coordinates(
    mesh::CubedSpherePatch,
    elem::CartesianIndex{2},
    (ξ1, ξ2)::Union{SVector{2}, Tuple{<:Real, <:Real}},
)
    vertices = ntuple(vert -> unrotated_vertex(mesh, elem, vert), 4)
    c = Geometry.bilinear_interpolate(vertices, ξ1, ξ2)
    c_on_sphere = c * (mesh.domain.radius / LinearAlgebra.norm(c))
    return Geometry.Cartesian123Point((mesh.rotation * c_on_sphere)...)
end

"""
    contains_point(mesh::CubedSpherePatch, coord)

Return whether the point `coord` (a `LatLongPoint` or a `Cartesian123Point`) lies
within the patch.
"""
function contains_point(mesh::CubedSpherePatch, coord)
    ζ0, ζx, ζy = unrotate(mesh, coord)
    ζ0 > 0 || return false
    ϕx = 4 * Meshes.atanpi(ζx / ζ0)
    ϕy = 4 * Meshes.atanpi(ζy / ζ0)
    return abs(ϕx) * mesh.ne <= mesh.nx && abs(ϕy) * mesh.ne <= mesh.ny
end

function Meshes.containing_element(
    mesh::CubedSpherePatch,
    coord::Union{Geometry.Cartesian123Point, Geometry.LatLongPoint},
)
    ζ0, ζx, ζy = unrotate(mesh, coord)
    ϕx = 4 * Meshes.atanpi(ζx / ζ0)
    ϕy = 4 * Meshes.atanpi(ζy / ζ0)
    # Points outside the patch are assigned to the nearest edge element.
    x = clamp(floor(Int, (ϕx * mesh.ne + mesh.nx) / 2) + 1, 1, mesh.nx)
    y = clamp(floor(Int, (ϕy * mesh.ne + mesh.ny) / 2) + 1, 1, mesh.ny)
    return CartesianIndex(x, y)
end

function Meshes.reference_coordinates(
    mesh::CubedSpherePatch,
    elem::CartesianIndex{2},
    coord::Union{Geometry.Cartesian123Point, Geometry.LatLongPoint},
)
    vertices = ntuple(vert -> unrotated_vertex(mesh, elem, vert), 4)
    ζ0, ζx, ζy = unrotate(mesh, coord)
    # Taking ratios of the components removes the normalization onto the sphere.
    ux = ζx / ζ0
    uy = ζy / ζ0
    return Geometry.bilinear_invert(
        map(c -> SVector(c[2] - ux * c[1], c[3] - uy * c[1]), vertices),
    )
end

"""
    boundary_distance(mesh::CubedSpherePatch, coord)

Return the distance of the point `coord` (any point with `lat` and `long`
properties, in degrees) from the nearest edge of the patch, in units of the element
width. The distance is zero on the boundary and increases toward the interior.
"""
function boundary_distance(mesh::CubedSpherePatch, coord)
    ζ0, ζx, ζy = unrotate(mesh, Geometry.LatLongPoint(coord.lat, coord.long))
    ϕx = 4 * Meshes.atanpi(ζx / ζ0)
    ϕy = 4 * Meshes.atanpi(ζy / ζ0)
    return min(mesh.nx - abs(ϕx) * mesh.ne, mesh.ny - abs(ϕy) * mesh.ne) / 2
end

"""
    perimeter_latlong_points(mesh::CubedSpherePatch, n_samples)

The four corners of the patch and `n_samples` points along each of its edges, as
`Geometry.LatLongPoint`s.
"""
function perimeter_latlong_points(mesh::CubedSpherePatch{<:Any, FT}, n_samples) where {FT}
    global_geometry = Geometry.SphericalGlobalGeometry(mesh.domain.radius)
    perimeter = [
        Geometry.LatLongPoint(Meshes.coordinates(mesh, elem, ξ), global_geometry)
        for elem in (
            CartesianIndex(1, 1), CartesianIndex(mesh.nx, 1),
            CartesianIndex(1, mesh.ny), CartesianIndex(mesh.nx, mesh.ny),
        ) for ξ in ((-1, -1), (1, -1), (1, 1), (-1, 1))
    ]
    for s in range(FT(-1), FT(1), n_samples)
        ϕx = s * mesh.nx / mesh.ne
        ϕy = s * mesh.ny / mesh.ne
        for (ϕ1, ϕ2) in (
            (ϕx, -FT(mesh.ny) / mesh.ne), (ϕx, FT(mesh.ny) / mesh.ne),
            (-FT(mesh.nx) / mesh.ne, ϕy), (FT(mesh.nx) / mesh.ne, ϕy),
        )
            point = Geometry.Cartesian123Point(
                (mesh.rotation * unrotated_point(mesh, ϕ1, ϕ2))...,
            )
            push!(perimeter, Geometry.LatLongPoint(point, global_geometry))
        end
    end
    return perimeter
end

"""
    bounding_latlong_box(mesh::CubedSpherePatch)

Return `((long_min, long_max), (lat_min, lat_max))`, in degrees, of the smallest
latitude-longitude rectangle that contains the patch, up to the sampling of the
patch perimeter. Longitudes are continuous across the rectangle, with the patch
center in [-180°, 180°), so they can leave that range when the patch crosses the
antimeridian. A patch that contains a pole spans all longitudes, (-180°, 180°).
"""
function bounding_latlong_box(mesh::CubedSpherePatch{<:Any, FT}) where {FT}
    perimeter = perimeter_latlong_points(mesh, 64)
    lat_min, lat_max = extrema(point -> point.lat, perimeter)
    contains_pole(lat) = contains_point(mesh, Geometry.LatLongPoint(FT(lat), FT(0)))
    if contains_pole(90) || contains_pole(-90)
        return (
            (FT(-180), FT(180)),
            (contains_pole(-90) ? FT(-90) : lat_min, contains_pole(90) ? FT(90) : lat_max),
        )
    end
    center_long = mod(mesh.center_long + 180, 360) - 180
    Δlong(point) = mod(point.long - center_long + 180, 360) - 180
    west, east = extrema(Δlong, perimeter)
    return ((center_long + west, center_long + east), (lat_min, lat_max))
end

"""
    input_data_latlong_box(mesh::CubedSpherePatch; margin = 1)

The bounding box of the patch, widened by `margin` degrees and then to whole
degrees, so that patches of similar extent share input files. A patch that crosses
the antimeridian is given all longitudes, since a longitude range of input data
cannot wrap around.
"""
function input_data_latlong_box(mesh::CubedSpherePatch; margin = 1)
    (long_min, long_max), (lat_min, lat_max) = bounding_latlong_box(mesh)
    longs = (floor(Float64(long_min) - margin), ceil(Float64(long_max) + margin))
    lats = (
        max(floor(Float64(lat_min) - margin), -90.0),
        min(ceil(Float64(lat_max) + margin), 90.0),
    )
    longs[1] >= -180 && longs[2] <= 180 || (longs = (-180.0, 180.0))
    return (longs, lats)
end

"""
    inscribed_latlong_box(mesh::CubedSpherePatch)

Return `((long_min, long_max), (lat_min, lat_max))`, in degrees, of a
latitude-longitude rectangle that lies within the patch, for use as the target of
latitude-longitude output. Longitudes are continuous across the rectangle, so they
can leave the range [-180°, 180°] when the patch crosses the antimeridian.

The rectangle is found by shrinking the bounding box of the patch toward the patch
center until it fits, so it is not the largest such rectangle. The patch must not
contain a pole.
"""
function inscribed_latlong_box(mesh::CubedSpherePatch{<:Any, FT}) where {FT}
    global_geometry = Geometry.SphericalGlobalGeometry(mesh.domain.radius)
    contains_pole = any(
        lat -> contains_point(mesh, Geometry.LatLongPoint(FT(lat), FT(0))), (90, -90),
    )
    contains_pole && error("Latitude-longitude output is not supported for a regional \
                            grid that contains a pole")
    # Offsets of the patch perimeter from the patch center
    n_samples = 64
    ξs = range(FT(-1), FT(1), n_samples)
    perimeter = perimeter_latlong_points(mesh, n_samples)
    Δlong(point) = mod(point.long - mesh.center_long + 180, 360) - 180
    Δlat(point) = point.lat - mesh.center_lat
    west, east = extrema(Δlong, perimeter)
    south, north = extrema(Δlat, perimeter)
    box_point(a, Δλ, Δφ) = Geometry.LatLongPoint(
        mesh.center_lat + a * Δφ, mesh.center_long + a * Δλ,
    )
    # A scaled rectangle is accepted if its perimeter, sampled, lies in the patch.
    fits(a) = all(ξs) do s
        Δλ = (west + east) / 2 + s * (east - west) / 2
        Δφ = (south + north) / 2 + s * (north - south) / 2
        contains_point(mesh, box_point(a, Δλ, south)) &&
            contains_point(mesh, box_point(a, Δλ, north)) &&
            contains_point(mesh, box_point(a, west, Δφ)) &&
            contains_point(mesh, box_point(a, east, Δφ))
    end
    scale = one(FT)
    while !fits(scale)
        scale -= FT(0.01)
        scale > 0 || error("Could not fit a latitude-longitude box in $mesh")
    end
    return (
        (mesh.center_long + scale * west, mesh.center_long + scale * east),
        (mesh.center_lat + scale * south, mesh.center_lat + scale * north),
    )
end

"""
    latlong_output_points(mesh::CubedSpherePatch, n_quad_points, num_points = nothing)

Return the longitudes and latitudes `(longs, lats)` of the regular
latitude-longitude grid that diagnostics on the patch are interpolated to: the
rectangle of [`inscribed_latlong_box`](@ref), sampled with `num_points[1]`
longitudes and `num_points[2]` latitudes. By default the spacing approximates the
node spacing of the patch, for elements of `n_quad_points` nodes per side.
"""
function latlong_output_points(
    mesh::CubedSpherePatch{<:Any, FT},
    n_quad_points,
    num_points = nothing,
) where {FT}
    (long_min, long_max), (lat_min, lat_max) = inscribed_latlong_box(mesh)
    node_spacing = FT(90) / (mesh.ne * (n_quad_points - 1))
    n_long, n_lat =
        isnothing(num_points) ?
        (
            round(Int, (long_max - long_min) / node_spacing) + 1,
            round(Int, (lat_max - lat_min) / node_spacing) + 1,
        ) : (num_points[1], num_points[2])
    return (
        collect(range(long_min, long_max, n_long)),
        collect(range(lat_min, lat_max, n_lat)),
    )
end

#####
##### Checkpoints
#####

InputOutput.defaultname(::CubedSpherePatch) = "cubedspherepatch"

function InputOutput.write_new!(
    writer::InputOutput.HDF5Writer,
    mesh::CubedSpherePatch,
    name::AbstractString = InputOutput.defaultname(mesh),
)
    attributes = (
        "type" => "CubedSpherePatch",
        "ne" => mesh.ne,
        "nx" => mesh.nx,
        "ny" => mesh.ny,
        "center_lat" => mesh.center_lat,
        "center_long" => mesh.center_long,
        "domain" => InputOutput.write!(writer, mesh.domain),
    )
    return InputOutput.group!(writer, InputOutput.groupkind(mesh), name, attributes)
end

"""
    cache_patch_meshes!(reader::InputOutput.HDF5Reader)

Put every `CubedSpherePatch` stored in the file of `reader` into the mesh cache of
`reader`. ClimaCore reads only its own mesh types from a file and takes any other
from this cache, so call this before reading a field or a space that is defined on
a patch.
"""
function cache_patch_meshes!(reader::InputOutput.HDF5Reader)
    haskey(reader.file, "meshes") || return nothing
    meshes = reader.file["meshes"]
    for name in keys(meshes)
        attributes = InputOutput.HDF5.attrs(meshes[name])
        get(attributes, "type", nothing) == "CubedSpherePatch" || continue
        domain = InputOutput.read_domain(reader, attributes["domain"])
        reader.mesh_cache[name] = CubedSpherePatch(
            domain, attributes["ne"], attributes["nx"], attributes["ny"];
            center_lat = attributes["center_lat"],
            center_long = attributes["center_long"],
        )
    end
    return nothing
end

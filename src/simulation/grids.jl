import ClimaCore:
    Geometry, Hypsography, Fields, Spaces, Meshes, Grids, CommonGrids, Topologies
using ClimaUtilities: SpaceVaryingInputs.SpaceVaryingInput
import .AtmosArtifacts as AA
import ClimaComms

export SphereGrid, RegionalGrid, ColumnGrid, MultiColumnGrid, BoxGrid, PlaneGrid

include("cubed_sphere_patch.jl")

"""
    SphereGrid(::Type{FT}; kwargs...)

Create an ExtrudedCubedSphereGrid with topography support.

# Arguments

  - `FT`: the floating-point type [`Float32`, `Float64`]

# Keyword Arguments

  - `context = ClimaComms.context()`: the ClimaComms communications context
  - `z_elem = 10`: the number of z-points
  - `z_max = 30000.0`: the domain maximum along the z-direction
  - `z_stretch = false`: whether to stretch the vertical mesh with the two-scale
    rule of [`get_z_mesh`](@ref)
  - `dz_bottom = 500.0`: bottom layer thickness of the two-scale stretching
  - `dz_top = 3000.0`: top layer thickness of the two-scale stretching
  - `z_pbl = 2200.0`: scale height of the boundary-layer refinement of the
    two-scale stretching
  - `z_mesh`: a custom z-mesh; by default, [`get_z_mesh`](@ref) builds it from
    `z_elem`, `z_max`, `z_stretch`, `dz_bottom`, `dz_top`, and `z_pbl`
  - `radius = 6.371229e6`: the radius of the cubed sphere
  - `h_elem = 6`: the number of horizontal elements per side of every panel (6
    panels in total)
  - `nh_poly = 3`: the polynomial order. Note: The number of quadrature points in
    1D within each horizontal element is then `n_quad_points = nh_poly + 1`
  - `bubble = false`: enables the "bubble correction" for more accurate element
    areas when computing the spectral element space
  - `deep_atmosphere = true`: use deep atmosphere equations and metric terms,
    otherwise assume columns are cylindrical (shallow atmosphere)
  - `topography = NoTopography()`: topography type
  - `topography_damping_factor = 2.0`: factor by which smallest resolved
    length-scale is to be damped
  - `mesh_warp_type = SLEVEWarp{FT}()`: mesh warping type ([`SLEVEWarp`](@ref) or
    [`LinearWarp`](@ref))
  - `topo_smoothing = false`: apply topography smoothing
"""
function SphereGrid(
    ::Type{FT};
    context = ClimaComms.context(),
    z_elem = 10,
    z_max = 30000.0,
    z_stretch = false,
    dz_bottom = 500.0,
    dz_top = 3000.0,
    z_pbl = 2200.0,
    radius = 6.371229e6,
    h_elem = 6,
    nh_poly = 3,
    bubble = false,
    deep_atmosphere = true,
    topography::AbstractTopography = NoTopography(),
    topography_damping_factor = 2.0,
    mesh_warp_type::MeshWarpType = SLEVEWarp{FT}(),
    topo_smoothing = false,
    z_mesh = get_z_mesh(FT; z_max, z_elem, z_stretch, dz_bottom, dz_top, z_pbl),
) where {FT}
    n_quad_points = nh_poly + 1
    hypsography_fun = hypsography_function_from_topography(
        FT, topography, topography_damping_factor, mesh_warp_type, topo_smoothing,
    )

    global_geometry = if deep_atmosphere
        Geometry.DeepSphericalGlobalGeometry{FT}(radius)
    else
        Geometry.ShallowSphericalGlobalGeometry{FT}(radius)
    end

    h_mesh = Meshes.EquiangularCubedSphere(Domains.SphereDomain{FT}(radius), h_elem)
    h_topology =
        Topologies.Topology2D(context, h_mesh, Topologies.spacefillingcurve(h_mesh))

    grid = CommonGrids.ExtrudedCubedSphereGrid(
        FT;
        z_elem, z_min = 0, z_max, z_mesh, radius, h_elem,
        n_quad_points,
        device = ClimaComms.device(context),
        context,
        hypsography_fun,
        global_geometry,
        enable_bubble = bubble,
        h_topology,
    )

    return grid
end

"""
    RegionalGrid(::Type{FT}; kwargs...)

Create a limited-area grid on the sphere: an extruded [`CubedSpherePatch`](@ref)
with topography support. The grid has latitude-longitude coordinates and the
spherical metric, like [`SphereGrid`](@ref), but covers only a rectangular block of
elements centered at (`center_lat`, `center_long`), with lateral boundaries named
`:west`, `:east`, `:south`, and `:north`.

# Arguments

  - `FT`: the floating-point type [`Float32`, `Float64`]

# Keyword Arguments

  - `h_elem = 30`: the horizontal resolution, as the number of elements per side of
    a full cubed-sphere panel (each element spans `90° / h_elem`)
  - `x_elem = 8`: the number of elements of the patch along its local east direction
  - `y_elem = 8`: the number of elements of the patch along its local north direction
  - `center_lat = 0.0`: the latitude of the patch center, in degrees
  - `center_long = 0.0`: the longitude of the patch center, in degrees

The remaining keyword arguments are those of [`SphereGrid`](@ref).
"""
function RegionalGrid(
    ::Type{FT};
    context = ClimaComms.context(),
    z_elem = 10,
    z_max = 30000.0,
    z_stretch = false,
    dz_bottom = 500.0,
    dz_top = 3000.0,
    z_pbl = 2200.0,
    radius = 6.371229e6,
    h_elem = 30,
    x_elem = 8,
    y_elem = 8,
    center_lat = 0.0,
    center_long = 0.0,
    nh_poly = 3,
    bubble = false,
    deep_atmosphere = true,
    topography::AbstractTopography = NoTopography(),
    topography_damping_factor = 2.0,
    mesh_warp_type::MeshWarpType = SLEVEWarp{FT}(),
    topo_smoothing = false,
    z_mesh = get_z_mesh(FT; z_max, z_elem, z_stretch, dz_bottom, dz_top, z_pbl),
) where {FT}
    n_quad_points = nh_poly + 1
    hypsography_fun = hypsography_function_from_topography(
        FT, topography, topography_damping_factor, mesh_warp_type, topo_smoothing,
    )

    global_geometry = if deep_atmosphere
        Geometry.DeepSphericalGlobalGeometry{FT}(radius)
    else
        Geometry.ShallowSphericalGlobalGeometry{FT}(radius)
    end

    h_mesh = CubedSpherePatch(
        Domains.SphereDomain{FT}(radius), h_elem, x_elem, y_elem;
        center_lat, center_long,
    )
    h_topology =
        Topologies.Topology2D(context, h_mesh, Topologies.spacefillingcurve(h_mesh))

    return CommonGrids.ExtrudedCubedSphereGrid(
        FT;
        z_elem, z_min = 0, z_max, z_mesh, radius, h_elem,
        n_quad_points,
        device = ClimaComms.device(context),
        context,
        hypsography_fun,
        global_geometry,
        enable_bubble = bubble,
        h_mesh,
        h_topology,
    )
end

"""
    ColumnGrid(::Type{FT}; kwargs...)

Create a ColumnGrid.

# Arguments

  - `FT`: the floating-point type [`Float32`, `Float64`]

# Keyword Arguments

  - `context = ClimaComms.context()`: the ClimaComms communications context
  - `z_elem = 10`: the number of z-points
  - `z_max = 30000.0`: the domain maximum along the z-direction
  - `z_stretch = false`: whether to stretch the vertical mesh with the two-scale
    rule of [`get_z_mesh`](@ref)
  - `dz_bottom = 500.0`: bottom layer thickness of the two-scale stretching
  - `dz_top = 3000.0`: top layer thickness of the two-scale stretching
  - `z_pbl = 2200.0`: scale height of the boundary-layer refinement of the
    two-scale stretching
  - `z_mesh`: a custom z-mesh; by default, [`get_z_mesh`](@ref) builds it from
    `z_elem`, `z_max`, `z_stretch`, `dz_bottom`, `dz_top`, and `z_pbl`
"""
function ColumnGrid(
    ::Type{FT};
    context = ClimaComms.context(),
    z_elem = 10,
    z_max = 30000.0,
    z_stretch = false,
    dz_bottom = 500.0,
    dz_top = 3000.0,
    z_pbl = 2200.0,
    z_mesh = get_z_mesh(FT; z_max, z_elem, z_stretch, dz_bottom, dz_top, z_pbl),
) where {FT}
    grid = CommonGrids.ColumnGrid(
        FT;
        z_elem, z_min = 0, z_max, z_mesh,
        device = ClimaComms.device(context),
        context,
    )

    return grid
end

"""
    MultiColumnGrid(::Type{FT}; n_columns, kwargs...)

Create a grid of `n_columns` independent columns, each with the vertical
discretization of a [`ColumnGrid`](@ref).

# Arguments

  - `FT`: the floating-point type [`Float32`, `Float64`]

# Keyword Arguments

  - `n_columns`: the number of columns
  - `context = ClimaComms.context()`: the ClimaComms communications context
  - `z_elem = 10`: the number of z-points
  - `z_max = 30000.0`: the domain maximum along the z-direction
  - `z_stretch = false`: whether to stretch the vertical mesh with the two-scale
    rule of [`get_z_mesh`](@ref)
  - `dz_bottom = 500.0`: bottom layer thickness of the two-scale stretching
  - `dz_top = 3000.0`: top layer thickness of the two-scale stretching
  - `z_pbl = 2200.0`: scale height of the boundary-layer refinement of the
    two-scale stretching
  - `z_mesh`: a custom z-mesh; by default, [`get_z_mesh`](@ref) builds it from
    `z_elem`, `z_max`, `z_stretch`, `dz_bottom`, `dz_top`, and `z_pbl`
"""
function MultiColumnGrid(
    ::Type{FT};
    n_columns,
    context = ClimaComms.context(),
    z_elem = 10,
    z_max = 30000.0,
    z_stretch = false,
    dz_bottom = 500.0,
    dz_top = 3000.0,
    z_pbl = 2200.0,
    z_mesh = get_z_mesh(FT; z_max, z_elem, z_stretch, dz_bottom, dz_top, z_pbl),
) where {FT}
    context isa ClimaComms.SingletonCommsContext ||
        error("Multi-column grids can only be created on Singleton contexts.")
    n_columns ≥ 1 || error("`n_columns` must be at least 1, got $n_columns")
    return CommonGrids.MultiColumnGrid(
        FT;
        # Placeholder coordinates: setups that read latitude or longitude see
        # (0°, 0°)
        points = fill(Geometry.LatLongPoint(FT(0), FT(0)), n_columns),
        z_elem, z_min = 0, z_max, z_mesh,
        device = ClimaComms.device(context),
    )
end

"""
    BoxGrid(::Type{FT}; kwargs...)

Create a Box3DGrid with topography support.

# Arguments

  - `FT`: the floating-point type [`Float32`, `Float64`]

# Keyword Arguments

  - `context = ClimaComms.context()`: the ClimaComms communications context
  - `x_elem = 6`: the number of x-points
  - `x_max = 300000.0`: the domain maximum along the x-direction
  - `y_elem = 6`: the number of y-points
  - `y_max = 300000.0`: the domain maximum along the y-direction
  - `z_elem = 10`: the number of z-points
  - `z_max = 30000.0`: the domain maximum along the z-direction
  - `nh_poly = 3`: the polynomial order. Note: The number of quadrature points in
    1D within each horizontal element is then `n_quad_points = nh_poly + 1`
  - `z_stretch = false`: whether to stretch the vertical mesh with the two-scale
    rule of [`get_z_mesh`](@ref)
  - `dz_bottom = 500.0`: bottom layer thickness for vertical stretching
  - `dz_top = 3000.0`: top layer thickness of the two-scale stretching
  - `z_pbl = 2200.0`: scale height of the boundary-layer refinement of the
    two-scale stretching
  - `z_mesh`: a custom z-mesh; by default, [`get_z_mesh`](@ref) builds it from
    `z_elem`, `z_max`, `z_stretch`, `dz_bottom`, `dz_top`, and `z_pbl`
  - `bubble = false`: enables the "bubble correction" for more accurate element
    areas when computing the spectral element space.
  - `periodic_x = true`: use periodic domain along x-direction
  - `periodic_y = true`: use periodic domain along y-direction
  - `topography = NoTopography()`: topography type
  - `topography_damping_factor = 2.0`: factor by which smallest resolved
    length-scale is to be damped
  - `mesh_warp_type = LinearWarp()`: mesh warping type ([`SLEVEWarp`](@ref) or
    [`LinearWarp`](@ref))
  - `topo_smoothing = false`: apply topography smoothing
"""
function BoxGrid(
    ::Type{FT};
    context = ClimaComms.context(),
    x_elem = 6,
    x_max = 300000.0,
    y_elem = 6,
    y_max = 300000.0,
    z_elem = 10,
    z_max = 30000.0,
    nh_poly = 3,
    z_stretch = false,
    dz_bottom = 500.0,
    dz_top = 3000.0,
    z_pbl = 2200.0,
    bubble = false,
    periodic_x = true,
    periodic_y = true,
    topography::AbstractTopography = NoTopography(),
    topography_damping_factor = 2.0,
    mesh_warp_type::MeshWarpType = LinearWarp(),
    topo_smoothing = false,
    z_mesh = get_z_mesh(FT; z_max, z_elem, z_stretch, dz_bottom, dz_top, z_pbl),
) where {FT}
    n_quad_points = nh_poly + 1
    hypsography_fun = hypsography_function_from_topography(
        FT, topography, topography_damping_factor, mesh_warp_type, topo_smoothing,
    )
    grid = CommonGrids.Box3DGrid(
        FT;
        z_elem, x_min = 0, x_max, y_min = 0, y_max, z_min = 0, z_max,
        periodic_x, periodic_y, n_quad_points, x_elem, y_elem,
        device = ClimaComms.device(context),
        context,
        hypsography_fun,
        global_geometry = Geometry.CartesianGlobalGeometry(),
        z_mesh,
        enable_bubble = bubble,
    )

    return grid
end

"""
    PlaneGrid(::Type{FT}; kwargs...)

Create a SliceXZGrid with topography support.

# Arguments

  - `FT`: the floating-point type [`Float32`, `Float64`]

# Keyword Arguments

  - `context = ClimaComms.context()`: the ClimaComms communications context
  - `x_elem = 6`: the number of x-points
  - `x_max = 300000.0`: the domain maximum along the x-direction
  - `z_elem = 10`: the number of z-points
  - `z_max = 30000.0`: the domain maximum along the z-direction
  - `z_mesh`: a custom z-mesh; by default, [`get_z_mesh`](@ref) builds it from
    `z_elem`, `z_max`, `z_stretch`, `dz_bottom`, `dz_top`, and `z_pbl`
  - `nh_poly = 3`: the polynomial order. Note: The number of quadrature points in
    1D within each horizontal element is then `n_quad_points = nh_poly + 1`
  - `z_stretch = false`: whether to stretch the vertical mesh with the two-scale
    rule of [`get_z_mesh`](@ref)
  - `dz_bottom = 500.0`: bottom layer thickness of the two-scale stretching
  - `dz_top = 3000.0`: top layer thickness of the two-scale stretching
  - `z_pbl = 2200.0`: scale height of the boundary-layer refinement of the
    two-scale stretching
  - `periodic_x = true`: use periodic domain along x-direction
  - `topography = NoTopography()`: topography type
  - `topography_damping_factor = 2.0`: factor by which smallest resolved
    length-scale is to be damped
  - `mesh_warp_type = LinearWarp()`: mesh warping type ([`SLEVEWarp`](@ref) or
    [`LinearWarp`](@ref))
  - `topo_smoothing = false`: apply topography smoothing
"""
function PlaneGrid(
    ::Type{FT};
    context = ClimaComms.context(),
    x_elem = 6,
    x_max = 300000.0,
    z_elem = 10,
    z_max = 30000.0,
    nh_poly = 3,
    z_stretch = false,
    dz_bottom = 500.0,
    dz_top = 3000.0,
    z_pbl = 2200.0,
    periodic_x = true,
    topography::AbstractTopography = NoTopography(),
    topography_damping_factor = 2.0,
    mesh_warp_type::MeshWarpType = LinearWarp(),
    topo_smoothing = false,
    z_mesh = get_z_mesh(FT; z_max, z_elem, z_stretch, dz_bottom, dz_top, z_pbl),
) where {FT}
    n_quad_points = nh_poly + 1
    hypsography_fun = hypsography_function_from_topography(
        FT, topography, topography_damping_factor, mesh_warp_type, topo_smoothing,
    )


    grid = CommonGrids.SliceXZGrid(
        FT;
        z_elem, x_elem, x_min = 0, x_max, z_min = 0, z_max, z_mesh,
        periodic_x,
        n_quad_points,
        device = ClimaComms.device(context),
        context,
        hypsography_fun,
        global_geometry = Geometry.CartesianGlobalGeometry(),
    )

    return grid
end

"""
    hypsography_function_from_topography(
        FT, topography, topography_damping_factor, mesh_warp_type, topo_smoothing)

Create the `(h_grid, z_grid) -> hypsography` function that a ClimaCore extruded grid uses
to warp its levels onto the surface elevation.

The returned closure gives `Grids.Flat()` for `NoTopography`. Otherwise it evaluates the
surface elevation on the horizontal space — read from the orography artifact for
`EarthTopography`, and from the analytic profile of the topography type otherwise — and
smooths it: Earth topography is always diffused over land, with ocean held at sea level
and the diffusive smoothing set by `topography_damping_factor`, and analytic topography
only when `topo_smoothing` is set.
The elevation is then turned into a `SLEVEAdaption` or a `LinearAdaption` according to
`mesh_warp_type`.
"""
function hypsography_function_from_topography(
    ::Type{FT},
    topography::AbstractTopography,
    topography_damping_factor,
    mesh_warp_type::MeshWarpType,
    topo_smoothing,
) where {FT}
    return function hypsography(h_grid, z_grid)
        topography isa NoTopography && return Grids.Flat()

        # Create horizontal space to work with topography
        h_space = if h_grid isa Grids.SpectralElementGrid1D
            Spaces.SpectralElementSpace1D(h_grid)
        elseif h_grid isa Grids.SpectralElementGrid2D
            Spaces.SpectralElementSpace2D(h_grid)
        else
            error("Unsupported horizontal grid type $(typeof(h_grid))")
        end

        # Load topography data
        if topography isa EarthTopography
            context = ClimaComms.context(h_space)
            z_surface = SpaceVaryingInput(
                AA.earth_orography_file_path(; context),
                "z",
                h_space,
            )
        else
            z_surface = SpaceVaryingInput(topography_function(topography), h_space)
            @info "Using $(nameof(typeof(topography))) orography"
        end

        if topography isa EarthTopography
            land = earth_land_mask(h_space)
            @. z_surface = land * max(z_surface, 0)
            # Diffuse Earth topography to remove small-scale features, using a
            # diffusion Courant number (CFL = νΔt/Δx²) to control smoothing
            diff_courant = FT(0.05)
            Δh_scale = Spaces.node_horizontal_length_scale(h_space)
            κ = FT(diff_courant * Δh_scale^2)
            maxiter = Int(round(log(topography_damping_factor) / diff_courant))
            # Coefficient for horizontal diffusion may alternatively be
            # determined from the empirical parameters suggested by E3SM v1/v2
            # Topography documentation found here:
            # https://acme-climate.atlassian.net/wiki/spaces/DOC/pages/1456603764/V1+Topography+GLL+grids
            # Step one iteration at a time to hold ocean at sea level, so that land
            # slopes down to the coast instead of spreading out over the ocean
            for _ in 1:maxiter
                Hypsography.diffuse_surface_elevation!(
                    z_surface;
                    κ,
                    dt = FT(1),
                    maxiter = 1,
                )
                @. z_surface = land * z_surface
            end
            @. z_surface = max(z_surface, 0)  # diffusion can undershoot zero near coasts
        elseif topo_smoothing
            Hypsography.diffuse_surface_elevation!(z_surface)
        end

        # Create hypsography from mesh warp type
        if mesh_warp_type isa SLEVEWarp
            hypsography = Hypsography.SLEVEAdaption(
                Geometry.ZPoint.(z_surface),
                FT(mesh_warp_type.eta),
                FT(mesh_warp_type.s),
            )
        elseif mesh_warp_type isa LinearWarp
            @info "Linear mesh warp"
            hypsography = Hypsography.LinearAdaption(Geometry.ZPoint.(z_surface))
        else
            error("Undefined mesh-warping option $(nameof(typeof(mesh_warp_type)))")
        end
        return hypsography
    end
end

"""
    earth_land_mask(h_space)

Return a field on `h_space` that is 1 at land nodes and 0 at ocean nodes, from the
ETOPO-derived land-sea mask. Nodes are ocean where the regridded land fraction is at
most `eps`, which is how ClimaCoupler classifies pure-ocean nodes, so that the
surface elevation is zero wherever the coupler places an ocean.
"""
function earth_land_mask(h_space)
    FT = Spaces.undertype(h_space)
    context = ClimaComms.context(h_space)
    land_fraction =
        SpaceVaryingInput(AA.landsea_mask_file_path(; context), "landsea", h_space)
    return @. ifelse(isfinite(land_fraction) & (land_fraction > eps(FT)), FT(1), FT(0))
end

"""
    get_z_mesh(::Type{FT}; z_max, z_elem, z_stretch, dz_bottom, dz_top, z_pbl)

Build the vertical mesh of `z_elem` elements between the surface and `z_max` [m]
for [`SphereGrid`](@ref), [`ColumnGrid`](@ref), [`BoxGrid`](@ref), and
[`PlaneGrid`](@ref).

With `z_stretch = false`, the elements are uniform. Otherwise, they follow the
two-scale [`ClimaCore.Meshes.BoundaryLayerHyperbolicTangentStretching`](@extref),
which refines the boundary layer with scale height `z_pbl` [m] while matching
the element spacing `dz_bottom` [m] at the surface and `dz_top` [m] at the top.
The rule admits `z_elem` within a range set by `dz_bottom`, `dz_top`, `z_pbl`,
and `z_max`; the mesh constructor throws an `ArgumentError` that names the
range when `z_elem` lies outside it. The 10-level default grid with
`dz_bottom = 500` m up to 30 km lies below the range, so the grid constructors
default to `z_stretch = false`.
"""
function get_z_mesh(
    ::Type{FT};
    z_max,
    z_elem,
    z_stretch,
    dz_bottom,
    dz_top,
    z_pbl,
) where {FT}
    stretch = if z_stretch
        Meshes.BoundaryLayerHyperbolicTangentStretching{FT}(dz_bottom, dz_top, z_pbl)
    else
        Meshes.Uniform()
    end
    return CommonGrids.DefaultZMesh(FT; z_min = 0, z_max, z_elem, stretch)
end

"""
    get_spaces(grid)

Create the center and face spaces of a ClimaCore grid, returned as
`(; center_space, face_space)`.

Supports every grid with a vertical staggering: extruded grids (sphere, box, plane),
single-column finite difference grids, and multi-column grids.
"""
function get_spaces(grid)
    center_space = Spaces.space(grid, Grids.CellCenter())
    face_space = Spaces.space(grid, Grids.CellFace())
    return (; center_space, face_space)
end

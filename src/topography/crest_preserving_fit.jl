#####
##### Crest-preserving fit of the Earth's surface elevation
#####
##### Fits the surface elevation in the spectral-element basis, subject to a
##### local bound on the numerical noise that the elevation generates. Where the
##### bound is inactive, the terrain is left nearly unsmoothed. See the "Crest-
##### preserving fit" section of `docs/src/topography.md` for the formulation,
##### the evidence behind it, and its known limitations.
#####
##### The fit is a global sparse problem. The root process solves it once, on a
##### serial CPU copy of the horizontal grid in Float64, when the grid is built.
#####

import LinearAlgebra: Diagonal, Symmetric, cholesky
import SparseArrays: SparseMatrixCSC, sparse
import Statistics: mean, quantile
import NCDatasets: NCDataset
import ClimaComms
import ClimaCore: Domains, Meshes, Quadratures, Topologies

export DiffusionSmoother, CrestPreservingFit

"""
    AbstractTopographySmoother

Method that turns the Earth elevation dataset into a surface elevation that the
horizontal discretization can carry.

Subtypes:

  - [`DiffusionSmoother`](@ref): point sampling, then Laplacian diffusion.
  - [`CrestPreservingFit`](@ref): noise-bounded fit that retains crest heights.
"""
abstract type AbstractTopographySmoother end

"""
    DiffusionSmoother()

Sample the elevation at the nodes and diffuse it; the number of diffusion steps
follows from `topography_damping_factor`.
"""
struct DiffusionSmoother <: AbstractTopographySmoother end

"""
    CrestPreservingFit(; kwargs...)

Fit the elevation in the spectral-element basis, with sustained crest heights as
targets on ridges, cell means elsewhere, and a local bound on numerical noise.

`topography_damping_factor` sets the noise bound: it is the `noise_quantile`
quantile of the local noise in the cell-mean elevation after diffusion with that
damping factor. Smaller factors admit more noise and retain more terrain.

The defaults are first choices from offline fits with `h_elem = 30`. None of
them has been calibrated against simulations.

# Keyword Arguments

  - `crest_weight = 10`: misfit weight of ridge nodes relative to other nodes [-].
  - `volume_weight = 10`: weight that ties the mean elevation of blocks of 3×3
    elements to the data [-]; zero releases it.
  - `edge_jump_weight = 10`: weight on jumps of the terrain slope across element
    edges [-].
  - `vapor_scale_height = 2000`: scale height [m] of the vapor flux that averages
    the elevation along a crest.
  - `min_crest_elevation = 300`: minimum cell-mean elevation of a ridge node [m].
  - `min_crest_prominence = 50`: minimum height of a ridge node above both of its
    neighbors along a grid line [m].
  - `ocean_land_fraction = 0.1`: nodes with a smaller land fraction are ocean and
    are held at zero elevation [-].
  - `noise_quantile = 0.999`: quantile that defines the noise bound [-].
  - `iterations = 40`: number of updates of the local smoothing length.
"""
Base.@kwdef struct CrestPreservingFit <: AbstractTopographySmoother
    crest_weight::Float64 = 10.0
    volume_weight::Float64 = 10.0
    edge_jump_weight::Float64 = 10.0
    vapor_scale_height::Float64 = 2000.0
    min_crest_elevation::Float64 = 300.0
    min_crest_prominence::Float64 = 50.0
    ocean_land_fraction::Float64 = 0.1
    noise_quantile::Float64 = 0.999
    iterations::Int = 40
end

# Diffusion Courant number κ Δt / Δh² of one smoothing step [-]
const TOPOGRAPHY_DIFFUSION_COURANT = 0.05

"""
    topography_diffusion_iterations(damping_factor)

Number of diffusion steps that `topography_damping_factor` stands for.
"""
topography_diffusion_iterations(damping_factor) =
    Int(round(log(damping_factor) / TOPOGRAPHY_DIFFUSION_COURANT))

"""
    crest_preserving_elevation(fit, h_space, damping_factor, file_path)

Return the fitted surface elevation [m] as a scalar `Field` on `h_space`, which
must be a cubed-sphere spectral-element space. `file_path` is a NetCDF file with
the elevation `z(lon, lat)` [m] on a uniform grid.

The root process reads the file and solves the fit; the other processes receive
the nodal values and copy the elements they own.
"""
function crest_preserving_elevation(
    fit::CrestPreservingFit, h_space, damping_factor, file_path,
)
    topology = Spaces.topology(h_space)
    context = ClimaComms.context(h_space)
    mesh = topology.mesh
    mesh isa Meshes.EquiangularCubedSphere ||
        error("CrestPreservingFit requires an equiangular cubed sphere")
    quad = Spaces.quadrature_style(h_space)

    z_global = nothing
    if ClimaComms.iamroot(context)
        lon, lat, z = NCDataset(file_path) do ds
            (Float64.(ds["lon"][:]), Float64.(ds["lat"][:]),
                Float32.(coalesce.(ds["z"][:, :], 0.0f0)))
        end
        sem = SerialSphereDiscretization(mesh, quad)
        nodal = fit_elevation(fit, sem, lon, lat, z, damping_factor)
        z_global = nodal[sem.node]
    end
    z_global = ClimaComms.bcast(context, z_global)

    # `z_global` is indexed by the elements of the mesh in their natural order.
    linear = LinearIndices(Meshes.elements(mesh))
    local_elements = [linear[topology.elemorder[g]] for g in topology.local_elem_gidx]
    z_surface = Fields.zeros(h_space)
    data = parent(z_surface)
    copyto!(data, eltype(data).(reshape(z_global[:, :, local_elements], size(data))))
    return z_surface
end

#####
##### Discrete operators
#####

"""
    SerialSphereDiscretization(mesh, quad)

Sparse operators of the spectral-element discretization on `mesh`, in `Float64`,
acting on vectors with one entry per unique node.

# Fields

  - `mesh`, `quad`: Float64 copy of the mesh, and the quadrature rule.
  - `node`: unique node index of node `(i, j)` in element `e`, `Nq × Nq × Nh`.
  - `lat`, `lon`: node coordinates [°].
  - `D`: derivative matrix on the reference interval.
  - `g11`, `g12`, `g22`: contravariant metric at `(i, j, e)` [m⁻²].
  - `M`: assembled diagonal mass matrix, the area of each node [m²].
  - `K`: stiffness matrix; `-K h ./ M` is the weak Laplacian of `h`, equal to
    `wdiv(grad(h))` after direct stiffness summation.
  - `J`: edge-jump operator; `J h` is the jump of the edge-normal slope at each
    node in the interior of an element edge [-].
  - `B`: `B h` is the mean of `h` over each block of 3×3 elements.
  - `Δh`: mean node spacing [m].
"""
struct SerialSphereDiscretization{ME, Q}
    mesh::ME
    quad::Q
    node::Array{Int, 3}
    lat::Vector{Float64}
    lon::Vector{Float64}
    D::Matrix{Float64}
    g11::Array{Float64, 3}
    g12::Array{Float64, 3}
    g22::Array{Float64, 3}
    M::Vector{Float64}
    K::SparseMatrixCSC{Float64, Int}
    J::SparseMatrixCSC{Float64, Int}
    B::SparseMatrixCSC{Float64, Int}
    Δh::Float64
end

function SerialSphereDiscretization(h_mesh, quad)
    FT = Float64
    mesh = Meshes.EquiangularCubedSphere(
        Domains.SphereDomain{FT}(h_mesh.domain.radius), h_mesh.ne,
        h_mesh.localelementmap,
    )
    context = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    topology = Topologies.Topology2D(context, mesh)
    space = Spaces.SpectralElementSpace2D(topology, quad)
    Nq = Quadratures.degrees_of_freedom(quad)
    Nh = Topologies.nlocalelems(topology)

    nodal_array(field) = reshape(Array(parent(field)), Nq, Nq, Nh)
    lg = Fields.local_geometry_field(space)
    WJ = nodal_array(map(l -> l.WJ, lg))
    g11 = nodal_array(map(l -> parent(l.gⁱʲ)[1, 1], lg))
    g12 = nodal_array(map(l -> parent(l.gⁱʲ)[1, 2], lg))
    g22 = nodal_array(map(l -> parent(l.gⁱʲ)[2, 2], lg))
    coords = Fields.coordinate_field(space)
    lat_e, lon_e = nodal_array(coords.lat), nodal_array(coords.long)

    node = unique_nodes(topology, Nq, Nh)
    N = maximum(node)
    M, lat, lon = zeros(N), zeros(N), zeros(N)
    for idx in eachindex(node)
        M[node[idx]] += WJ[idx]
        lat[node[idx]], lon[node[idx]] = lat_e[idx], lon_e[idx]
    end

    D = Matrix(Quadratures.differentiation_matrix(FT, quad))
    K = assemble_stiffness(node, D, WJ, g11, g12, g22, N)
    J = assemble_edge_jumps(topology, node, D, g11, g12, g22, N)
    B = assemble_block_means(mesh, node, WJ, N)
    return SerialSphereDiscretization(
        mesh, quad, node, lat, lon, D, g11, g12, g22, M, K, J, B, sqrt(sum(M) / N),
    )
end

# Numbers the nodes so that nodes shared by neighboring elements have one index.
# Merging along faces is enough: a vertex is reached through the faces that end
# in it.
function unique_nodes(topology, Nq, Nh)
    parents = collect(1:(Nq * Nq * Nh))
    root(a) = (while parents[a] != a
            a = parents[a] = parents[parents[a]]
        end; a)
    index = LinearIndices((Nq, Nq, Nh))
    for (e1, f1, e2, f2, reversed) in Topologies.interior_faces(topology), q in 1:Nq
        a = index[Topologies.face_node_index(f1, Nq, q)..., e1]
        b = index[Topologies.face_node_index(f2, Nq, q, reversed)..., e2]
        parents[root(a)] = root(b)
    end
    number = Dict{Int, Int}()
    return [get!(number, root(index[i]), length(number) + 1) for i in eachindex(index)] |>
           v -> reshape(v, Nq, Nq, Nh)
end

function assemble_stiffness(node, D, WJ, g11, g12, g22, N)
    Nq, _, Nh = size(node)
    I = Diagonal(ones(Nq))
    D1, D2 = kron(I, D), kron(D, I)     # derivatives along the two element axes
    rows, cols, vals = Int[], Int[], Float64[]
    for e in 1:Nh
        w11, w12, w22 = (
            Diagonal(vec(view(WJ, :, :, e) .* view(g, :, :, e))) for
            g in (g11, g12, g22)
        )
        Ke = D1' * w11 * D1 + D1' * w12 * D2 + D2' * w12 * D1 + D2' * w22 * D2
        n = vec(view(node, :, :, e))
        for b in eachindex(n), a in eachindex(n)
            push!(rows, n[a])
            push!(cols, n[b])
            push!(vals, Ke[a, b])
        end
    end
    K = sparse(rows, cols, vals, N, N)
    return (K + K') / 2
end

# The outward normal slopes of the two elements that share an edge sum to the
# jump. On an edge of constant ξ¹, the normal is ∇ξ¹ / |∇ξ¹|, which gives the slope
# (g¹¹ ∂₁h + g¹² ∂₂h) / √g¹¹. The cross term matters at the edges of the cube
# panels, where the grid lines of neighboring elements meet at an angle.
function assemble_edge_jumps(topology, node, D, g11, g12, g22, N)
    Nq = size(node, 1)
    rows, cols, vals = Int[], Int[], Float64[]
    row = 0
    function add_outward_slope!(e, face, q, reversed)
        i, j = Topologies.face_node_index(face, Nq, q, reversed)
        side = face in (2, 3) ? 1 : -1
        constant_1 = face in (2, 4)
        g_normal = constant_1 ? g11[i, j, e] : g22[i, j, e]
        c1 = side * (constant_1 ? g_normal : g12[i, j, e]) / sqrt(g_normal)
        c2 = side * (constant_1 ? g12[i, j, e] : g_normal) / sqrt(g_normal)
        for m in 1:Nq
            append!(rows, (row, row))
            append!(cols, (node[m, j, e], node[i, m, e]))
            append!(vals, (c1 * D[i, m], c2 * D[j, m]))
        end
    end
    for (e1, f1, e2, f2, reversed) in Topologies.interior_faces(topology)
        for q in 2:(Nq - 1)
            row += 1
            add_outward_slope!(e1, f1, q, false)
            add_outward_slope!(e2, f2, q, reversed)
        end
    end
    return sparse(rows, cols, vals, row, N)
end

function assemble_block_means(mesh, node, WJ, N)
    Nq, _, Nh = size(node)
    nblock = cld(mesh.ne, 3)
    blocks = LinearIndices((nblock, nblock, 6))
    rows, cols, vals = Int[], Int[], Float64[]
    area = zeros(length(blocks))
    for (e, elem) in enumerate(Meshes.elements(mesh)), j in 1:Nq, i in 1:Nq
        x, y, panel = elem.I
        block = blocks[cld(x, 3), cld(y, 3), panel]
        area[block] += WJ[i, j, e]
        push!(rows, block)
        push!(cols, node[i, j, e])
        push!(vals, WJ[i, j, e])
    end
    return Diagonal(inv.(area)) * sparse(rows, cols, vals, length(blocks), N)
end

#####
##### Targets
#####

"""
    cell_means(sem, lon, lat, z)

Project the elevation above sea level and the land mask onto the nodal basis.
Returns `(h_mean, land_fraction)` at the unique nodes.

Projection averages the data over each node's cell, whereas sampling the data at
the nodes aliases terrain that the grid cannot resolve. The data are first
averaged over blocks no wider than 1/12 of the node spacing.
"""
function cell_means(sem, lon, lat, z)
    (; mesh, quad, node) = sem
    Nq = size(node, 1)
    ξ, _ = Quadratures.quadrature_points(Float64, quad)
    lagrange(x) = ntuple(
        i -> prod((x - ξ[m]) / (ξ[i] - ξ[m]) for m in 1:Nq if m != i), Nq,
    )
    linear = LinearIndices(Meshes.elements(mesh))
    pixel = deg2rad(lat[2] - lat[1]) * mesh.domain.radius
    width = max(1, floor(Int, sem.Δh / (12 * pixel)))
    height_sum, land_sum, weight_sum = (zeros(length(sem.M)) for _ in 1:3)
    for js in Iterators.partition(eachindex(lat), width)
        for is in Iterators.partition(eachindex(lon), width)
            block = view(z, is, js)
            h = mean(v -> max(Float64(v), 0.0), block)
            land = mean(>(0), block)
            coord = Geometry.LatLongPoint(mean(view(lat, js)), mean(view(lon, is)))
            elem = Meshes.containing_element(mesh, coord)
            ξ1, ξ2 = Meshes.reference_coordinates(mesh, elem, coord)
            φ1, φ2 = lagrange(ξ1), lagrange(ξ2)
            area = length(block) * cosd(coord.lat)
            for j in 1:Nq, i in 1:Nq
                n = node[i, j, linear[elem]]
                w = φ1[i] * φ2[j] * area
                height_sum[n] += w * h
                land_sum[n] += w * land
                weight_sum[n] += w
            end
        end
    end
    # Dividing by the projection of 1 reproduces a constant elevation exactly.
    return height_sum ./ weight_sum, land_sum ./ weight_sum
end

"""
    ridge_nodes(fit, sem, h_mean)

Flag the nodes whose cell-mean elevation is a maximum along at least one of the
two grid lines through them. Nodes poleward of 85° are excluded, because the
longitude-latitude windows of `sustained_crest_height` degenerate there.
"""
function ridge_nodes(fit, sem, h_mean)
    (; node) = sem
    Nq, _, Nh = size(node)
    neighbors = [Int[] for _ in eachindex(h_mean), _ in 1:2]
    for e in 1:Nh, j in 1:Nq, i in 1:Nq
        n = node[i, j, e]
        i > 1 && push!(neighbors[n, 1], node[i - 1, j, e])
        i < Nq && push!(neighbors[n, 1], node[i + 1, j, e])
        j > 1 && push!(neighbors[n, 2], node[i, j - 1, e])
        j < Nq && push!(neighbors[n, 2], node[i, j + 1, e])
    end
    return map(eachindex(h_mean)) do n
        abs(sem.lat[n]) < 85 &&
            h_mean[n] > fit.min_crest_elevation &&
            any(1:2) do d
                all(m -> h_mean[m] < h_mean[n] - fit.min_crest_prominence, neighbors[n, d])
            end
    end
end

"""
    sustained_crest_height(fit, sem, n, lon, lat, z)

Height [m] that the terrain around node `n` presents to flow across it.

For a flow direction, a window of one node spacing along the flow and two across
it is cut into strips parallel to the flow. A parcel in strip `s` has to rise to
the highest elevation `z_s` in the strip. With a vapor flux that decays as
`exp(-z / H)`, the uniform crest that passes the same flux as all strips is

    h = -H log(mean(exp(-z_s / H))),

so passes count as leaks, and a summit that is narrow along the crest adds
little. The result is the maximum over eight flow directions.
"""
function sustained_crest_height(fit, sem, n, lon, lat, z)
    ndir, nstrip = 8, 24
    H = fit.vapor_scale_height
    δ = lat[2] - lat[1]
    half_width = rad2deg(sem.Δh / 2 / sem.mesh.domain.radius) / δ     # in pixels
    coslat = cosd(sem.lat[n])
    i0 = mod(sem.lon[n] - lon[1], 360) / δ + 1
    j0 = (sem.lat[n] - lat[1]) / δ + 1
    reach = sqrt(5) * half_width
    directions = ntuple(d -> sincosd(180 * (d - 1) / ndir), ndir)
    highest = zeros(nstrip, ndir)
    for j in max(1, ceil(Int, j0 - reach)):min(length(lat), floor(Int, j0 + reach))
        for i in ceil(Int, i0 - reach / coslat):floor(Int, i0 + reach / coslat)
            x, y = (i - i0) * coslat / half_width, (j - j0) / half_width
            elevation = Float64(z[mod1(i, length(lon)), j])
            for (d, (s, c)) in enumerate(directions)
                along, across = x * c + y * s, y * c - x * s
                (abs(along) <= 1 && abs(across) < 2) || continue
                strip = clamp(floor(Int, (across + 2) / 4 * nstrip) + 1, 1, nstrip)
                highest[strip, d] = max(highest[strip, d], elevation)
            end
        end
    end
    return maximum(-H * log(mean(z_s -> exp(-z_s / H), col)) for col in eachcol(highest))
end

#####
##### Local noise
#####

"""
    grid_scale_curvature(sem, h)

Magnitude of the weak Laplacian of `h` at each node times `Δh²` [m].
"""
grid_scale_curvature(sem, h) = abs.(sem.K * h) ./ sem.M .* sem.Δh^2

"""
    rest_state_acceleration(sem, h, thermo_params)

Spurious horizontal acceleration [m/s²] of an atmosphere at rest over the terrain
`h`, at each node of a coordinate surface 50 m above the ground.

Evaluates the split-form pressure-gradient force of
`horizontal_dynamics_tendency!`,

    ∇(Φ - Φ_r) + cp_d / 2 [θ' ∇Π + ∇(θ' Π) - Π ∇θ'],    θ' = θ - θ_vr(p),

with the element-wise derivative and the hydrostatic pressure of a dry
atmosphere at 280 K with a lapse rate of 5 K/km. The exact result is zero, so the
value is the discretization error. The profile only has to differ from the
reference state `(θ_vr, Φ_r)`, for which the error vanishes identically.

Nodes on element edges take the largest value among their elements.
"""
function rest_state_acceleration(sem, h, thermo_params)
    (; node, D, g11, g12, g22) = sem
    Nq, _, Nh = size(node)
    grav = TD.Parameters.grav(thermo_params)
    R_d = TD.Parameters.R_d(thermo_params)
    cp_d = TD.Parameters.cp_d(thermo_params)
    T_0, Γ, p_0, z_level = 280.0, 5e-3, 1e5, 50.0
    acceleration = zeros(length(h))
    ΔΦ, Π, Δθ = (zeros(Nq, Nq) for _ in 1:3)
    for e in 1:Nh
        for j in 1:Nq, i in 1:Nq
            z = h[node[i, j, e]] + z_level
            T = T_0 - Γ * z
            p = p_0 * (T / T_0)^(grav / (R_d * Γ))
            Π[i, j] = TD.exner_given_pressure(thermo_params, p)
            Δθ[i, j] = T / Π[i, j] - theta_vr(thermo_params, p)
            ΔΦ[i, j] = grav * z - phi_r(thermo_params, p)
        end
        ΔθΠ = Δθ .* Π
        force(∂) = ∂(ΔΦ) .+ cp_d / 2 .* (Δθ .* ∂(Π) .+ ∂(ΔθΠ) .- Π .* ∂(Δθ))
        a1, a2 = force(f -> D * f), force(f -> f * D')
        for j in 1:Nq, i in 1:Nq
            a² =
                g11[i, j, e] * a1[i, j]^2 + 2 * g12[i, j, e] * a1[i, j] * a2[i, j] +
                g22[i, j, e] * a2[i, j]^2
            n = node[i, j, e]
            acceleration[n] = max(acceleration[n], sqrt(max(a², 0.0)))
        end
    end
    return acceleration
end

#####
##### Fit
#####

"""
    fit_elevation(fit, sem, lon, lat, z, damping_factor)

Return the fitted elevation [m] at the unique nodes of `sem`, given the elevation
data `z[lon, lat]` [m] on a uniform grid of cell centers in degrees, with
increasing `lat`. Negative elevations count as sea level.

The fit minimizes

    ½ (h - t)ᵀ W M (h - t) + ½ (K h)ᵀ M⁻¹ Λ (K h) + edge-jump and volume penalties

subject to `h ≥ 0`, with `h = 0` at ocean nodes. Here `t` and `W` are the targets
and their weights, and `Λ = diag(ℓ⁴)` holds a local smoothing length `ℓ`. For
uniform `ℓ`, the first two terms define a smoothing spline.

Each iteration solves the quadratic problem for the current `Λ` and then raises
`ℓ` where the local noise exceeds its bound and lowers it where there is slack,
down to `0.3 Δh`. `Λ` thereby acts as the multiplier of the noise bound. The
bound holds only approximately after a finite number of iterations; the log
reports the fraction of nodes that exceed it.
"""
function fit_elevation(fit, sem, lon, lat, z, damping_factor)
    issorted(lat) || error("Elevation data must be ordered by increasing latitude")
    (; M, K, J, B, Δh) = sem
    N = length(M)
    thermo_params = TD.Parameters.ThermodynamicsParameters(Float64)
    noise(h) =
        (grid_scale_curvature(sem, h), rest_state_acceleration(sem, h, thermo_params))

    h_mean, land_fraction = cell_means(sem, lon, lat, z)
    ocean = land_fraction .< fit.ocean_land_fraction
    ridge = ridge_nodes(fit, sem, h_mean) .& .!ocean

    target, weight = max.(h_mean, 0), ones(N)
    ridge_indices = findall(ridge)
    Threads.@threads for n in ridge_indices
        crest = sustained_crest_height(fit, sem, n, lon, lat, z)
        target[n] = max(target[n], crest)
        weight[n] = fit.crest_weight
    end

    h_diffused = max.(h_mean, 0)
    for _ in 1:topography_diffusion_iterations(damping_factor)
        h_diffused .-= TOPOGRAPHY_DIFFUSION_COURANT * Δh^2 .* (K * h_diffused) ./ M
    end
    bounds = map(s -> quantile(s, fit.noise_quantile), noise(h_diffused))
    relative_noise(h) = max.((s ./ b for (s, b) in zip(noise(h), bounds))...)

    # The scalings make both penalty weights nondimensional.
    volume = fit.volume_weight * sum(M) / size(B, 1) * (B' * B)
    edges = fit.edge_jump_weight * Δh^2 * sum(M) / size(J, 1) * (J' * J)
    rhs = weight .* M .* target .+ volume * h_mean

    Λ = fill((0.6 * Δh)^4, N)
    active = copy(ocean)
    h = copy(target)
    for iteration in 1:(fit.iterations)
        A = Diagonal(weight .* M) + K * Diagonal(Λ ./ M) * K + volume + edges
        h = solve_nonnegative!(active, (A + A') / 2, rhs, ocean)
        iteration == fit.iterations && break
        excess = spread_to_neighbors(sem, relative_noise(h))
        exponent = iteration < 0.6 * fit.iterations ? 1.5 : 0.7   # then settle
        @. Λ = clamp(Λ * clamp(excess, 0.4, 2.5)^exponent, (0.3 * Δh)^4, (6 * Δh)^4)
    end

    exceeding = mean(relative_noise(h) .> 1.05)
    volume_change = sum(M .* h) / sum(M .* h_mean) - 1
    @info "Crest-preserving topography fit" ridge_nodes = count(ridge) maximum_elevation =
        maximum(h) mean_elevation_change = volume_change nodes_above_noise_bound =
        exceeding
    return h
end

# Solves `min ½ hᵀ A h - rhsᵀ h` subject to `h ≥ 0`, and `h = 0` where `fixed`, by
# a primal-dual active-set iteration. `active` flags the nodes held at zero; it is
# updated in place, so that it warm-starts the next solve.
function solve_nonnegative!(active, A, rhs, fixed; max_iterations = 6)
    h = zeros(length(rhs))
    for _ in 1:max_iterations
        free = findall(!, active)
        fill!(h, 0)
        h[free] = cholesky(Symmetric(A[free, free])) \ rhs[free]
        multiplier = A * h .- rhs
        updated = @. fixed | (active & (multiplier > 0)) | (!active & (h < 0))
        updated == active && break
        active .= updated
    end
    return max.(h, 0)
end

# Raises each node's noise to 80% of the largest value in its elements, twice, so
# that the smoothing length varies smoothly around a noisy node.
function spread_to_neighbors(sem, noise)
    for _ in 1:2
        spread = copy(noise)
        for nodes in eachslice(sem.node; dims = 3)
            largest = maximum(n -> noise[n], nodes)
            for n in nodes
                spread[n] = max(spread[n], 0.8 * largest)
            end
        end
        noise = spread
    end
    return noise
end

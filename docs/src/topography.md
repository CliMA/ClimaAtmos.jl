# Topography in ClimaAtmos

Topography enters ClimaAtmos through the grid. Two ingredients are needed: a
surface elevation field ``z_s`` on the horizontal space, and a warping rule that
carries that elevation into the interior, so that the lowest coordinate surface
follows the terrain and higher ones relax back to flat. The horizontal mesh is
untouched; only the vertical placement of levels changes.

The `topography` configuration key selects the elevation, and `mesh_warp_type`
selects the warping. With the default `topography: "NoWarp"`, the grid is built
flat, and the warping choice has no effect.

## Surface elevation

### Earth orography

Earth topography is regridded from the ETOPO2022 ice-surface elevation dataset
onto the spectral element horizontal grid, by linear interpolation through the
[ClimaUtilities.jl](https://github.com/CliMA/ClimaUtilities.jl) `SpaceVaryingInput` tool.

  - Dataset: [ETOPO Global Relief Model](https://www.ncei.noaa.gov/products/etopo-global-relief-model)
  - ClimaArtifact: [earth_orography](https://github.com/CliMA/ClimaArtifacts/tree/main/earth_orography)

The file `examples/topography_spectra.jl` generates such regridded fields, and
their spectra, on user-defined horizontal spaces. For output from an existing
simulation, the `orog` diagnostic holds the regridded elevation the run actually
used.

### Analytic profiles

The remaining profiles are analytic, and are used for mountain-wave and
baroclinic-wave test cases. Each is a type carrying its own parameters, so the
same parameters are available to the analytic solutions in
`steady_state_solutions.jl`.

| `topography`               | Type                                      | Elevation                                                                                                             | Geometry |
|:-------------------------- |:----------------------------------------- |:--------------------------------------------------------------------------------------------------------------------- |:-------- |
| `"Cosine2D"`, `"Cosine3D"` | [`ClimaAtmos.CosineTopography`](@ref)     | ``h_{max} \cos(2\pi x/\lambda)``, times ``\cos(2\pi y/\lambda)`` in 3D                                                | Box      |
| `"Agnesi"`                 | [`ClimaAtmos.AgnesiTopography`](@ref)     | ``h_{max} / [1 + ((x - x_c)/a)^2]``                                                                                   | 2D box   |
| `"Schar"`                  | [`ClimaAtmos.ScharTopography`](@ref)      | ``h_{max} \exp[-((x - x_c)/a)^2] \cos^2(\pi (x - x_c)/\lambda)``                                                      | 2D box   |
| `"DCMIP200"`               | [`ClimaAtmos.DCMIP200Topography`](@ref)   | 2 km cosine bell modulated by cosine ridges, inside a great-circle radius ``3\pi/4`` of the equator at 270° longitude | Sphere   |
| `"Hughes2023"`             | [`ClimaAtmos.Hughes2023Topography`](@ref) | Two 2 km ridges at 45°N, at 72° and 140° longitude, super-Gaussian in latitude and Gaussian in longitude              | Sphere   |

The Schär profile carries both a resolved-scale and a small-scale response, which
makes it a test of the warping rather than of the elevation alone.

## Smoothing

Unsmoothed elevation puts power at the grid scale, where the discretization
cannot represent it and where the terrain-following coordinate is most strongly
deformed. Both are sources of noise, so the elevation is smoothed by Laplacian
diffusion of the surface field before it is handed to the warp
([`ClimaCore.Hypsography.diffuse_surface_elevation!`](@extref)).

Earth topography is always smoothed. This section describes the default method,
`topography_smoother: "diffusion"`; the
[crest-preserving fit](@ref "Crest-preserving fit") below is an experimental
alternative. The diffusivity follows a fixed diffusion Courant number of 0.05,
``\kappa = 0.05 \, \Delta h^2`` with ``\Delta h`` the horizontal node spacing, and
the iteration count is set by the `topography_damping_factor` configuration key
``f_d``,

```math
n_{iter} = \mathrm{round}\left[ \frac{\log f_d}{0.05} \right] ,
```

which is 32 iterations at the default ``f_d = 5``. Raising the factor damps the
smallest resolved scales more. Negative elevations are clipped to zero both
before and after the diffusion, so the ocean floor neither drags coastal land
down nor warps the grid below sea level.

Analytic profiles are smoothed only when `topo_smoothing` is set, and then with
the ClimaCore defaults rather than the Courant-number rule above. Setting
`topo_smoothing` alongside `topography: "Earth"` changes nothing, because Earth
topography takes the first branch either way.

The plots below show the regridded Earth elevation on a cubed sphere with 16 and
64 elements per panel edge, unsmoothed and smoothed.

  - Elevation data (elems per panel = 16)
    ![](assets/smoothing_16elem.png)

  - Elevation data (elems per panel = 64)
    ![](assets/smoothing_64elem.png)

## Crest-preserving fit

!!! warning "Experimental"

    The fit has been evaluated offline, on the elevation field, and a three-step
    run with `h_elem = 6` completes. No simulation with it has been compared with
    observations or with the diffused topography.

Setting `topography_smoother: "crest_preserving_fit"` replaces the diffusion of
Earth topography on the sphere with a constrained fit
([`ClimaAtmos.CrestPreservingFit`](@ref)). The code is in
`src/topography/crest_preserving_fit.jl`.

### Motivation

Water vapor crosses a mountain range mainly over its lowest crests, and the
vapor flux falls off with height over about 2 km. A barrier that is 1 km too
low therefore lets through much more vapor. Diffusion lowers barriers for two
reasons:

  - It smooths everywhere by the same amount, although only a few steep regions
    generate noise that needs smoothing. With `h_elem = 30` and the default
    damping factor, the Andes between 35°S and 5°S end up about 2600 m too low as
    a barrier, and the Himalaya about 1300 m.
  - It spreads mountains over the adjacent ocean. In the same case, 12% of the
    ocean area lies above 10 m.

Even without smoothing, averages over grid cells underestimate a barrier,
because a crest is narrower than a cell.

### Formulation

The fit rests on two choices. Numerical noise is a constraint, imposed node by
node, so that terrain changes only where the discretization cannot carry it. And
the quantity to preserve on a ridge is the crest height that it sustains along
its length, which determines how much vapor passes over it.

**Data.** The elevation above sea level is projected onto the nodal basis, which
gives the cell mean ``\bar h_n`` and the land fraction at each node ``n``.
Sampling the 2 km data at the nodes, as the diffusion path does, aliases
unresolved terrain. Nodes with a land fraction below 0.1 are ocean.

**Targets.** Ridge nodes are those where ``\bar h`` is a maximum along at least
one of the two grid lines through the node. There, a window of one node spacing
along the flow and two across it is cut into strips parallel to the flow. Air in
strip ``s`` must rise to the highest elevation ``z_s`` in the strip. The target
is the height of the uniform crest that passes the same vapor flux,

```math
t_n = \max_{\text{directions}} \left[ - H \log \left\langle
    e^{-z_s / H} \right\rangle_s \right] ,
\qquad H = 2 \, \mathrm{km},
```

so passes count as leaks, and isolated summits contribute little. At all other
nodes, the target is ``\bar h_n``.

**Noise bound.** Two measures of noise are evaluated at each node with the
operators of the dynamical core:

  - the weak Laplacian of the elevation times ``\Delta h^2``, which measures
    grid-scale curvature;
  - the acceleration that the split-form pressure-gradient force produces at the
    lowest level in an atmosphere at rest, which should vanish.

The bound on each is the 99.9th percentile of that measure in the cell-mean
elevation after diffusion with the same `topography_damping_factor`. The factor
thus keeps its role: smaller values admit more noise and retain more terrain.

**Fit.** With the mass matrix ``M`` and stiffness matrix ``K`` of the
spectral-element discretization, the elevation ``h`` minimizes

```math
\tfrac{1}{2} (h - t)^T W M (h - t)
+ \tfrac{1}{2} (K h)^T M^{-1} \Lambda \, (K h)
+ \tfrac{\mu_J}{2} \| J h \|^2 + \tfrac{\mu_B}{2} \| B (h - \bar h) \|^2 ,
```

subject to ``h \ge 0``, and ``h = 0`` at ocean nodes. The terms are:

  - Misfit: the weights ``W`` are 10 at ridge nodes and 1 elsewhere.
  - Squared Laplacian: for uniform ``\Lambda = \ell^4``, the first two terms
    define a smoothing spline with smoothing length ``\ell``, expressed in the
    model's own basis. Here ``\ell`` varies from node to node.
  - Slope jumps: ``J h`` is the jump of the normal slope across element edges.
    ClimaCore computes the terrain slope element by element, so a jump makes the
    slope double-valued on the edge. A large ``\mu_J`` drives the fit toward
    continuously differentiable terrain.
  - Volume: ``B`` averages over blocks of 3×3 elements. This term keeps raised
    crests from raising the regional mean elevation.

``\Lambda`` acts as a multiplier for the noise bound. Starting from
``\ell = 0.6 \Delta h``, each of 40 iterations solves the quadratic problem with
a primal-dual active-set method, then increases ``\ell`` where the noise exceeds
its bound and decreases it, down to ``0.3 \Delta h``, where there is slack.

The root process solves the problem once, on a serial CPU copy of the horizontal
grid, while the grid is built. With `h_elem = 30`, this takes 1 to 1.5 minutes on
8 threads. The cost of the sparse factorizations grows faster than the number of
nodes, so finer grids will need the result to be cached.

### Offline evaluation

The table compares both methods for `h_elem = 30`. The barrier error is the RMS
error of the flux-equivalent crest height of ten mountain ranges, relative to
the 2 km data along straight lines. The noise is the rest-state acceleration,
as an RMS over the globe and as the largest nodal value.

| `topography_smoother`    | Damping factor | Barrier error | Andes   | Himalaya | Ocean above 10 m | Noise, RMS (m/s per hour) | Noise, maximum | RMS slope jump (m/km) |
|:------------------------ |:-------------- |:------------- |:------- |:-------- |:---------------- |:------------------------- |:-------------- |:--------------------- |
| `"diffusion"`            | 5              | 1580 m        | −2646 m | −1324 m  | 12.1%            | 0.008                     | 0.42           | 0.04                  |
| `"crest_preserving_fit"` | 5              | 1299 m        | −2504 m | −889 m   | 0%               | 0.016                     | 0.19           | 0.31                  |
| `"diffusion"`            | 1.15           | 1020 m        | −1336 m | −801 m   | 1.7%             | 0.156                     | 10.1           | 1.41                  |
| `"crest_preserving_fit"` | 1.15           | 546 m         | −1017 m | −148 m   | 0%               | 0.165                     | 2.8            | 0.39                  |

At the default noise bound, the gain is modest. At the looser bound, the fit
halves the barrier error for similar RMS noise and smaller extremes. How much
noise the model tolerates therefore decides how useful the fit is.

![Barrier profiles and cross-sections of the Andes and the Himalaya](assets/crest_preserving_fit_30elem.png)

### Limitations and open work

  - **Tolerated noise.** Which damping factor the model tolerates with this
    surface has to be established in simulations. Two dry tests isolate it: an
    atmosphere at rest over terrain, and steady flow across it.
  - **Lowlands next to ridges.** Raising crests while holding the regional volume
    lowers the surrounding terrain. With a damping factor of 1.15, the terrain
    north of Tibet at 85°E, 40°N drops from about 1000 m to near sea level, and
    the plateau at 32.5°N lies about 450 m below the diffused surface. Options
    are a smaller `volume_weight`, more weight on lowland nodes, or a one-sided
    volume constraint. With `volume_weight = 0`, mean elevation rises by about
    20%.
  - **Ranges close to the coast.** The noise bound limits how steeply terrain can
    rise from an ocean held at zero. With a damping factor of 5, the crest of
    the Andes at 20°S lies about 2° east of its position in the diffused surface.
  - **Noise bound.** It holds approximately: 0.1% to 0.4% of the nodes exceed it
    by more than 5% after 40 iterations.
  - **Between the nodes.** ``h \ge 0`` holds at the nodes. The interpolating
    polynomial can dip slightly below zero between them.
  - **Orographic drag.** The orographic gravity wave drag is computed from the
    elevation data minus their local mean, independently of the resolved
    surface. Raised crests may count the same blocking twice.
  - **Land-sea mask.** Nodes with a land fraction below 0.1 are at sea level.
    Coupled runs need to check that this agrees with the land-sea mask.
  - **Tuning.** The weights and thresholds in `CrestPreservingFit` are first
    choices for `h_elem = 30`. They have not been calibrated or tested at other
    resolutions, and the configuration file does not expose them.

A single surface cannot match both the mean elevation, which sets surface
temperature, and the crest height, which sets blocking. A porous barrier would
separate the two: the surface stays near the mean elevation, and the flow between
the surface and the crest is reduced by the open fraction at each level.

## The terrain-following vertical coordinate

The warp carries the surface elevation into the interior by mapping the
reference height of each level onto a physical height. ClimaCore provides two
maps, and
[Hybrid grids and generalized coordinates](@extref ClimaCore Hybrid-grids-and-generalized-coordinates)
gives both formulas, the stretching rules, and the metric terms that result:
the Gal-Chen map [GalChen1975](@cite), in which the terrain displacement
decays linearly to zero at the model top, and the SLEVE map
[Schar2002](@cite), in which it decays as a hyperbolic sine and is switched
off above a cutoff height, in the single-scale form ClimaCore implements.

ClimaAtmos selects between them with `mesh_warp_type`:

| `mesh_warp_type`    | ClimaCore adaption                                | Parameters                                                                                 |
|:------------------- |:------------------------------------------------- |:------------------------------------------------------------------------------------------ |
| `"SLEVE"` (default) | [`ClimaCore.Hypsography.SLEVEAdaption`](@extref)  | `sleve_eta` (cutoff ``\eta_h``, default 0.7) and `sleve_s` (decay scale ``s``, default 10) |
| `"Linear"`          | [`ClimaCore.Hypsography.LinearAdaption`](@extref) | none                                                                                       |

Levels above ``\eta_h z_t`` are flat under SLEVE. As ``s`` grows, the decay
approaches a linear one that vanishes at ``\eta_h``; smaller ``s`` confines the
terrain influence closer to the surface. Grid construction fails when
``s z_t`` does not exceed the maximum surface elevation, since the mapping is
then no longer monotonic. Because the implementation applies one decay scale
to the full elevation field rather than splitting it into large- and
small-scale parts as [Schar2002](@cite) do, the smoothing above limits
the small-scale deformation aloft.

The reference levels themselves are stretched when `z_stretch` is `true` (the
default in the YAML configuration) and uniform otherwise. The stretching is the
two-scale [`ClimaCore.Meshes.BoundaryLayerHyperbolicTangentStretching`](@extref),
anchored on the lowest-layer thickness `dz_bottom`, the top-layer thickness
`dz_top` (default 3000 m), and the boundary-layer scale height `z_pbl` (default
2200 m). The rule admits a layer count within a range set by these thicknesses
and `z_max`; [`get_z_mesh`](@ref ClimaAtmos.get_z_mesh) builds the mesh, and
ClimaCore raises an error that names the range when the layer count lies
outside it.

## Consequences for the discretization

Over terrain, the coordinate surfaces are sloped, and the ClimaCore page linked
above derives what that does to the bases and metric terms. Three consequences
show up in ClimaAtmos's tendencies.

**Impenetrability is a condition on the contravariant velocity.** The
prognostic vertical velocity is the covariant component ``u_3`` on faces, but
the flow through a coordinate surface is the contravariant component
``u^3 = u_h^3 + g^{33} u_3``, where ``u_h^3`` is the third contravariant
component of the *horizontal* velocity and is nonzero wherever the surface is
sloped. Setting ``u^3 = 0`` at the surface therefore requires

```math
u_3 = - \frac{u_h^3}{g^{33}} ,
```

which is applied every time the precomputed quantities are set, to the grid
mean and to each PROPHET updraft. The same condition is applied at the model
top. Over flat ground, ``u_h^3`` vanishes and the condition reduces to
``u_3 = 0``.

**Horizontal operators act along coordinate surfaces.** Hyperdiffusion and the
viscous sponge use horizontal derivatives taken along the terrain-following
surfaces, not along surfaces of constant height; see
[Hyperdiffusion](hyperdiffusion.md). They are numerical operators, so this is
acceptable, but their effect acquires a vertical component near steep terrain.

**The pressure gradient is computed as a deviation from a reference state.**
Differencing a large hydrostatic pressure along a sloped coordinate surface is
the classic source of spurious pressure-gradient force over terrain. ClimaAtmos
expresses the force as a departure from a hydrostatically balanced reference
state, which reduces that error [Golaz2022, Herrington2022](@cite); see
[Governing Equations](equations.md).

## Checking a run over terrain

Configurations with `check_steady_state: true` compare the simulated flow
against the analytic steady-state solution for flow over the same mountain,
available for the Agnesi, Schär, and cosine profiles with a
`ConstantBuoyancyFrequencyProfile` initial condition and linear warping. The
`uapredicted`, `uaerror`, and companion diagnostics hold the prediction and the
error. The mountain-wave test configurations
[`plane_schar_mountain_float64_test.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/plane_schar_mountain_float64_test.yml)
and its `Float32` counterpart use this path; the global cases
[`baroclinic_wave_topography_dcmip_rs.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/baroclinic_wave_topography_dcmip_rs.yml),
[`baroclinic_wave_hughes2023.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/baroclinic_wave_hughes2023.yml),
and
[`baroclinic_wave_equil_earth.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/baroclinic_wave_equil_earth.yml)
exercise the spherical profiles.

Topography is also an input to the
[orographic gravity-wave drag](orographic_gravity_wave.md), which derives
subgrid-scale orographic statistics from the same elevation dataset.

## Where this is implemented

| Concept                                      | Source                                                                                                                                |
|:-------------------------------------------- |:------------------------------------------------------------------------------------------------------------------------------------- |
| Elevation profiles and warping types         | [src/topography/topography.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/topography/topography.jl)                         |
| Analytic steady-state solutions              | [src/topography/steady_state_solutions.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/topography/steady_state_solutions.jl) |
| Regridding, smoothing, and warp construction | [src/simulation/grids.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/simulation/grids.jl)                                   |
| Configuration dispatch                       | [src/config/type_getters.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/config/type_getters.jl)                             |
| Impenetrability conditions                   | [src/cache/precomputed_quantities.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/cache/precomputed_quantities.jl)           |
| Warping and surface diffusion                | `ClimaCore.Hypsography`; see [Use terrain-following coordinates](@extref ClimaCore Use-terrain-following-coordinates)                 |
| Model types                                  | [`ClimaAtmos.AbstractTopography`](@ref), [`ClimaAtmos.MeshWarpType`](@ref)                                                            |

See [Configuration Options](configuration_options.md) for the keys named here
and [Grids](grids.md) for the grid constructors that take them.

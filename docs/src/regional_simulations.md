# Running Regional Simulations

A regional (limited-area) run covers a patch of the sphere instead of the whole
globe, at the same equations, physics, and spherical geometry as a
[global run](global_simulations.md). It is selected with `config: "regional"`,
and suits cases in which a fine resolution is needed over one area only.

!!! warning "Prototype"

    The regional configuration is a prototype. Read the
    [limitations](@ref "Limitations of the regional configuration") before
    relying on it.

## The regional grid

The horizontal grid is a rectangular block of `x_elem` by `y_elem` elements cut out
of one panel of the equiangular cubed sphere, centered on the panel, and rotated so
that the panel center lies at (`center_lat`, `center_long`). It is built by
[`RegionalGrid`](@ref ClimaAtmos.RegionalGrid) on a
[`CubedSpherePatch`](@ref ClimaAtmos.CubedSpherePatch).

  - `h_elem` sets the resolution exactly as on the sphere: each element spans
    ``90° / h_{elem}``, and the node spacing is the one given in
    [Choosing a horizontal resolution](@ref).
  - `x_elem` and `y_elem` set the extent, ``90° \, x_{elem} / h_{elem}`` by
    ``90° \, y_{elem} / h_{elem}`` along the two great circles through the patch
    center. Neither can exceed `h_elem`, so a patch covers at most one panel.

The rotation places the patch at any latitude without distorting it. The rows and
columns of elements follow the local east and north directions at the patch center
only, so the edges are not lines of constant latitude or longitude. The keys for
the vertical grid and the topography are those of the sphere.

## Minimal example

This configuration runs a dry baroclinic wave on a 48° by 36° patch at about 110 km
resolution, with the boundaries held at the initial state:

```yaml
config: "regional"
h_elem: 30
x_elem: 16
y_elem: 12
center_lat: 45.0
center_long: 0.0
lateral_relaxation_width: 3.0
lateral_relaxation_timescale: "10mins"
initial_condition: "DryBaroclinicWave"
disable_surface_flux_tendency: true
z_elem: 20
z_max: 30000.0
z_stretch: false
dt: "150secs"
t_end: "2days"
```

These keys are specific to the regional configuration:

| Key                             | Default    | Meaning                                              |
|:------------------------------- |:---------- |:---------------------------------------------------- |
| `x_elem`, `y_elem`              | 6, 6       | Number of elements toward local east and north       |
| `center_lat`, `center_long`     | 0.0, 0.0   | Patch center, in degrees                             |
| `lateral_relaxation_width`      | 4.0        | Width of the relaxation zone, in elements            |
| `lateral_relaxation_timescale`  | `"10mins"` | Relaxation timescale at the outer edge of the zone   |
| `lateral_forcing_files`         | `~`        | NetCDF files with the boundary states, in time order |
| `lateral_forcing_weather_model` | `false`    | Take the boundary states from ERA5                   |
| `lateral_forcing_interval`      | `"1hours"` | Time between consecutive boundary states             |

The relaxation zone occupies `lateral_relaxation_width` elements on *each* side of
the patch, so only `x_elem - 2 * lateral_relaxation_width` elements in ``x``, and
likewise in ``y``, evolve free of it. Choose the patch large enough to
leave a free interior around the area of interest.

In a script, the boundary treatment is a separate keyword argument of `AtmosModel`,
which has to accompany the grid:

```julia
import ClimaAtmos as CA

model = CA.AtmosModel(
    CA.RegionalGrid(
        Float32;
        h_elem = 30, x_elem = 16, y_elem = 12, center_lat = 45, center_long = 0,
    );
    lateral_relaxation = CA.LateralRelaxation(; width = 3.0f0, timescale = 600.0f0),
)
```

## Lateral boundaries

The boundaries are treated with Davies relaxation toward a target state
([`LateralRelaxation`](@ref ClimaAtmos.LateralRelaxation)):

  - **Boundary nodes** hold the target state. Their explicit tendencies are set to
    zero, and every prognostic variable of the atmosphere is reset to the target at
    the end of each step. The horizontal operators are in weak form without a
    boundary integral, and this Dirichlet condition is what closes them.

  - **In the relaxation zone**, the density, horizontal velocity, total energy, and
    total water are relaxed toward the target once per step, by the fraction

    ```math
    w(d) = 1 - \exp\left[-\frac{\Delta t}{\tau}
      \cos^2\left(\frac{\pi d}{2 D}\right)\right],
    ```

    where ``d`` is the distance from the boundary, ``D`` the width of the zone, and
    ``\tau`` the relaxation timescale. All other variables (vertical velocity,
    condensate and precipitation, subgrid-scale variables) evolve freely there.

  - **Inside the zone's inner edge**, nothing is relaxed.

## The target state

The target state comes from one of three sources:

  - **The initial state** (default), held fixed in time.

  - **ERA5**, with `lateral_forcing_weather_model: true`. This requires the ERA5
    initial condition, and reads one state every `lateral_forcing_interval`, a whole
    number of hours, starting from `start_date`:

    ```yaml
    initial_condition: "WeatherModel"
    start_date: "20200101"
    era5_initial_condition_dir: "/path/to/era5"
    lateral_forcing_weather_model: true
    lateral_forcing_interval: "6hours"
    topography: "Earth"
    microphysics_model: "0M"
    ```

    The states are read, or fetched from the Copernicus Climate Data Store if
    missing, as the [`WeatherModel`](@ref ClimaAtmos.Setups.WeatherModel) initial
    condition is. Each is fetched when the run first needs it, so on a machine
    without network access, download the states for the whole run beforehand.

    The download is global, but only the region of the patch is interpolated to
    altitude levels: the latitude-longitude box of
    [`input_data_latlong_box`](@ref ClimaAtmos.input_data_latlong_box), written
    to a file named after the box, such as
    `era5_init_processed_internal_20200101_0000_lon-135to-65_lat15to63_ztop54900.nc`.
    A patch that crosses the antimeridian or contains a pole takes all longitudes.

  - **NetCDF files**, listed in `lateral_forcing_files`, for example from a global run.
    They have the layout of the
    [`MoistFromFile`](@ref ClimaAtmos.Setups.MoistFromFile) initial condition, span the
    model depth from the surface to `z_max`, and are `lateral_forcing_interval` apart,
    with the first one valid at `start_date`. Use the first file as the
    `initial_condition` too. The files carry moisture, so the model must be moist.
    A run cannot continue past the time of the last file.

Between two states, the target is interpolated linearly in time.

## Output

NetCDF diagnostics are interpolated to a regular latitude–longitude grid that covers
a box *inside* the patch, chosen by
[`inscribed_latlong_box`](@ref ClimaAtmos.inscribed_latlong_box). The corners of the
patch, and at high latitudes a large part of it, are not in the output. By
default, the output spacing approximates the node spacing;
`netcdf_interpolation_num_points` overrides the number of points in the box. The box
overlaps the relaxation zone, which should be excluded from the analysis.

## Limitations of the regional configuration

  - A restarted run with the initial state as the target holds the boundary at the
    state of the restart file, not at the initial state of the first run. Runs
    with a forcing are not affected.
  - Only ClimaAtmos can read a checkpoint of a regional grid, through
    [`cache_patch_meshes!`](@ref ClimaAtmos.cache_patch_meshes!), so a coupled
    simulation can write checkpoints but not restart from them.
  - Runs under MPI have not been tested.
  - A patch that contains a pole is not supported, because no latitude–longitude
    output box fits in it.
  - The orography is not blended toward that of the driving data at the edges of the
    patch, so the two surfaces can be inconsistent in the relaxation zone.
  - `orographic_gravity_wave: "raw_topo"` is not supported with Earth topography,
    because its preprocessed drag files are on the global grid. Use
    `"raw_topo_online"`; see
    [Orographic Gravity Waves](orographic_gravity_wave.md).

# Scripting Simulations

YAML configurations (see
[Creating custom configurations](configuration.md)) allow reproducible,
batch-style runs. The scripting interface builds the same simulations from
Julia code, which fits parameter sweeps, interactive exploration in the REPL
or in notebooks, and customization beyond what the YAML schema exposes. For a
side-by-side comparison of the two interfaces, see
[Script vs Config Interface](interfaces.md).

## The `AtmosModel` and `AtmosSimulation` objects

Construction has two steps. An
[`AtmosModel`](@ref ClimaAtmos.AtmosModel) is built on a grid and owns the
physics, the parameters, and the case setup; an
[`AtmosSimulation`](@ref ClimaAtmos.AtmosSimulation) wraps that model and adds
run control:

```julia
import ClimaAtmos as CA

model = CA.AtmosModel(
    CA.SphereGrid(Float64; z_elem = 45, h_elem = 6);
    params = CA.ClimaAtmosParameters(Float64),
    setup = CA.Setups.DecayingProfile(; perturb = true),
)

simulation = CA.AtmosSimulation(model;
    dt = "10mins",
    t_end = "10days",
    job_id = "my_script_run",
)
```

Scalar options such as the timestep `dt` and the run length `t_end` accept a
number in seconds or a string with a unit (`secs`, `mins`, `hours`, `days`,
`weeks`), the same syntax the YAML interface uses. The composite pieces are
objects constructed separately and passed in, as the following sections show.

A setup supplies the initial state, the physics keywords supply the
parameterizations, and a case only makes sense when they match. Running the
BOMEX setup with the default dry model, for instance, leaves no moisture. The
presets below pair them correctly; when assembling the pieces yourself, choose
them together.

## Grid

Construct a [`ColumnGrid`](@ref ClimaAtmos.ColumnGrid),
[`BoxGrid`](@ref ClimaAtmos.BoxGrid),
[`PlaneGrid`](@ref ClimaAtmos.PlaneGrid), or
[`SphereGrid`](@ref ClimaAtmos.SphereGrid) and pass it as the first argument of
`AtmosModel`:

```julia
# A single column with 60 vertical levels up to 40 km
grid = CA.ColumnGrid(Float64; z_elem = 60, z_max = 40000.0)

# The same, with uniform spacing instead of the default stretching
grid = CA.ColumnGrid(Float64; z_elem = 60, z_max = 3000.0, z_stretch = false)

# A global cubed-sphere grid
grid = CA.SphereGrid(Float64; z_elem = 45, h_elem = 6)
```

The [Grids](grids.md) reference page lists the constructors and their
options, including vertical stretching and topography.

## Model

An `AtmosModel` collects the physics and numerics choices: microphysics,
turbulence and convection, radiation, surface fluxes, and so on. Keyword
arguments override the defaults one at a time:

```julia
model = CA.AtmosModel(grid;
    microphysics_model = CA.EquilibriumMicrophysics0M(),
    radiation_mode = CA.RRTMGPI.AllSkyRadiation(),
)
```

Preset constructors in `CA.Presets` assemble common combinations, so most
scripts start from one of them.
The model presets are `dry`, `equil_moist_0m`, `nonequil_moist_1m`,
`prognostic_edmf`, and `prognostic_edmf_1m`; each returns a NamedTuple of
`AtmosModel` keyword arguments for its `defaults` slot, which the setup and
your explicit keywords override. The one simulation preset, `aquaplanet`,
returns a ready-to-run `AtmosSimulation`; for a specific case, pair a
[setup](setups.md) with a model preset instead. `aquaplanet` and the PROPHET
model presets take the float type as their first argument; `dry`,
`equil_moist_0m`, and `nonequil_moist_1m` take keyword arguments only. Each
forwards keyword arguments for further overrides:

```julia
# PROPHET turbulence-convection with 0-moment microphysics, plus radiation
model = CA.AtmosModel(grid;
    defaults = CA.Presets.prognostic_edmf(Float64),
    radiation_mode = CA.RRTMGPI.AllSkyRadiation(),
)
```

## Setup (initial conditions)

The `setup` keyword of `AtmosModel` sets the initial state. The case forcings
and surface conditions that YAML configurations derive from
`initial_condition` (subsidence, large-scale advection, column Coriolis,
surface fluxes) come from the setup too: `AtmosModel(grid; setup)` applies
them, and an explicit keyword of the same name overrides the setup's value
(with a warning):

```julia
# The BOMEX shallow-cumulus case
setup = CA.Setups.Bomex()

# An idealized decaying temperature profile for global runs
setup = CA.Setups.DecayingProfile(;
    perturb = true,
    params = CA.ClimaAtmosParameters(Float64),
)

model = CA.AtmosModel(grid; setup)
```

The [Setups](setups.md) reference page lists the available cases and the
interface for defining new ones.

## Diagnostics

Output is specified by a `DiagnosticsConfig` passed as `diagnostics`; the
output location is the simulation's `output_dir` (derived from `job_id` when
not given):

```julia
diagnostics = CA.DiagnosticsConfig(;
    default = true,   # the built-in diagnostic set for this model
    additional = ["ua" => (; period = "30mins", reduction = "average")],
)

simulation = CA.AtmosSimulation(model;
    diagnostics,
    output_dir = "my_output_directory",
)
```

See [Computing and saving diagnostics](diagnostics.md) for the accepted entry
forms and the output layout.

## Callbacks

A callback calls a function `f!(integrator)` after a time step, for example once per simulated hour.
The integrator contains the prognostic state `integrator.u`, the cache `integrator.p`,
and the time `integrator.t`, which `float` converts to seconds.

By default, ClimaAtmos installs callbacks for tasks such as RRTMGP radiation,
the check of the state, and the checkpoints that `checkpoint_frequency` requests.
The `callbacks` keyword adds your own callbacks to them.
The following example records the lowest air temperature every hour:

```julia
times, T_min = Float64[], Float64[]
record_T_min = CA.call_every_dt(3600) do integrator
    push!(times, float(integrator.t))
    push!(T_min, minimum(integrator.p.precomputed.ᶜT))
end

simulation = CA.AtmosSimulation(model; callbacks = record_T_min)
```

A simulation from a configuration takes the same keyword,
`CA.AtmosSimulation(config; callbacks = record_T_min)`.

### Building a callback

Two functions build a callback:

| Function                       | Calls `f!(integrator)`                   |
|:------------------------------ |:---------------------------------------- |
| `CA.call_every_dt(f!, dt)`     | every `dt` seconds, at the end of a step |
| `CA.call_every_n_steps(f!, n)` | every `n` steps                          |

Both also call `f!` once before the first step, while `AtmosSimulation` builds the simulation,
unless `skip_first = true`.
See [`call_every_dt`](@ref ClimaAtmos.call_every_dt)
and [`call_every_n_steps`](@ref ClimaAtmos.call_every_n_steps) for all keywords.

For any other condition, build a [`ClimaTimeSteppers.DiscreteCallback`](@extref)`(condition, f!)`.
It calls `f!(integrator)` after each step for which `condition(u, t, integrator)` is `true`.

Build a new callback for each simulation, because a callback stores when it runs next.
After a restart, the interval starts again at the restart time.

### Order of the callbacks

After each step, the default callbacks run first, yours follow in the given order,
and the diagnostics are computed last.

If your callback changes the state `integrator.u`, note two consequences:

  - A checkpoint of the same step does not contain the change.
  - The cache `integrator.p` still belongs to the state before the change,
    and the diagnostics and the next step read this cache.
    Update it at the end of your callback,
    with `CA.set_end_of_step_precomputed_quantities!(integrator.u, integrator.p, integrator.t)`.

With `default_callbacks = false`, only your callbacks run.

!!! warning

    Do not use `default_callbacks = false` to switch off RRTMGP radiation or a time-varying forcing.
    The model still applies their tendencies, with values that no callback has computed.
    To run without radiation, build the model with `radiation_mode = nothing`.

## Running the integration

`solve_atmos!` runs the integration loop:

```julia
sol_res = CA.solve_atmos!(simulation)
```

After the run, the final prognostic state is `simulation.integrator.u`.

## Interactivity and debugging

The scripting interface works well for inspecting the model state
interactively. `solve_atmos!` advances the simulation in place, and the
integrator can also be stepped manually:

```julia
import ClimaTimeSteppers: step!

step!(simulation.integrator)    # advance a single timestep
Y = simulation.integrator.u     # prognostic state
p = simulation.integrator.p     # cache: precomputed fields, parameters
```

The same loop works when starting from a YAML configuration: build the
config, adjust its parsed arguments, and rebuild the simulation to pick up
the change:

```julia
config = CA.AtmosConfig("config/model_configs/prognostic_edmfx_bomex_column.yml")
config.parsed_args["t_end"] = "1hours"
simulation = CA.AtmosSimulation(config)
CA.solve_atmos!(simulation)
```

For development,
[Revise.jl](https://timholy.github.io/Revise.jl/stable/) makes source edits
take effect in the running session, and
[Infiltrator.jl](https://github.com/JuliaDebug/Infiltrator.jl) sets
breakpoints inside tendency functions.

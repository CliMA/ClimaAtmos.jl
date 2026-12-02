"""
    ClimaAtmos

The atmosphere model of the CliMA Earth system model.

ClimaAtmos solves the fully compressible equations of motion for a deep
atmosphere in a coordinate-independent formulation, with the same equation set
in Cartesian geometries, for large-eddy and cloud-resolving simulation, and on
the sphere, for global weather and climate simulation. Energy, air mass, and
water are conserved to floating-point precision, and the model runs on CPUs and
GPUs from one code base.

A simulation is described by an `AtmosSimulation`, which wraps an `AtmosModel` (the
physics, together with the grid, the parameters, and the case setup) and adds run
control and an integrator. Constructing one sets everything up; `solve_atmos!`
advances it to `t_end`. A case (its initial state, boundary conditions, and
forcing) comes from the `Setups` submodule; common bundles of physics options
come from the `Presets` submodule. See [Your First Simulation](@ref),
[Governing Equations](@ref), and the [API](@ref) page of the documentation.

# Examples

```julia
import ClimaAtmos as CA
model = CA.AtmosModel(CA.SphereGrid(Float32))
simulation = CA.AtmosSimulation(model; t_end = "1days")
CA.solve_atmos!(simulation)
```
"""
module ClimaAtmos

using NVTX
import Adapt
import LinearAlgebra
import ForwardDiff
import NullBroadcasts: NullBroadcasted
import LazyBroadcast
import LazyBroadcast: lazy
import Thermodynamics as TD
import Thermodynamics
import ClimaCore
import ClimaCore.MatrixFields: @name

import ClimaUtilities
import ClimaCore: Domains, Grids, Spaces, Topologies
import ClimaDiagnostics
import RRTMGP

include(joinpath("parameters", "Parameters.jl"))
import .Parameters as CAP

include(joinpath("utils", "abbreviations.jl"))
include(joinpath("utils", "gpu_compat.jl"))
include(joinpath("atmospheric_profiles_library", "AtmosphericProfilesLibrary.jl"))
import .AtmosphericProfilesLibrary as APL
include(joinpath("column_datasets", "ColumnDatasets.jl"))
import .ColumnDatasets
import .ColumnDatasets: ClimaColumnFiles
include(joinpath("prognostic_equations", "forcing", "forcing_terms.jl"))
include("types.jl")
include(joinpath("config", "atmos_config.jl"))
include(joinpath("config", "cli_options.jl"))
include(joinpath("utils", "utilities.jl"))
include(joinpath("utils", "debug_utils.jl"))
include(joinpath("utils", "variable_manipulations.jl"))
include(joinpath("utils", "tracer_processes.jl"))
include(joinpath("config", "era5_observations_to_forcing_file.jl"))
include(joinpath("utils", "weather_model.jl"))
include(joinpath("utils", "era5_model_levels.jl"))

include(joinpath("utils", "AtmosArtifacts.jl"))
import .AtmosArtifacts as AA

include(joinpath("topography", "topography.jl"))
include(joinpath("topography", "steady_state_solutions.jl"))

include(joinpath("parameterized_tendencies", "radiation", "RRTMGPInterface.jl"))
import .RRTMGPInterface as RRTMGPI
include(joinpath("parameterized_tendencies", "radiation", "radiation.jl"))

include(joinpath("cache", "prognostic_edmf_precomputed_quantities.jl"))
include(joinpath("cache", "edonly_precomputed_quantities.jl"))
include(joinpath("cache", "microphysics_cache.jl"))
include(joinpath("cosp", "cosp_quantities.jl"))
include(joinpath("cache", "precomputed_quantities.jl"))
include(joinpath("cache", "surface_albedo.jl"))

# Microphysics module (SGS quadrature, cloud fraction, tendency limiters, wrappers)
include(joinpath("parameterized_tendencies", "microphysics", "microphysics.jl"))

# Chemistry module (gas-phase chemistry with a MUSICA backend)
include(joinpath("parameterized_tendencies", "chemistry", "chemistry.jl"))

include(joinpath("surface_conditions", "SurfaceConditions.jl"))
include(joinpath("utils", "refstate_thermodynamics.jl"))
include(joinpath("setups", "Setups.jl"))

include(joinpath("prognostic_equations", "pressure_work.jl"))
include(joinpath("prognostic_equations", "zero_velocity.jl"))

include(joinpath("prognostic_equations", "implicit", "implicit_tendency.jl"))
include(joinpath("prognostic_equations", "updraft_tendency.jl"))
include(joinpath("prognostic_equations", "implicit", "jacobian.jl"))
include(
    joinpath("prognostic_equations", "implicit", "manual_sparse_jacobian.jl"),
)
include(joinpath("prognostic_equations", "implicit", "water_coupled_solve.jl"))
include(
    joinpath(
        "prognostic_equations",
        "implicit",
        "implicit_microphysics_jacobian.jl",
    ),
)
include(joinpath("prognostic_equations", "implicit", "initialize_implicit_problem.jl"))
include(joinpath("prognostic_equations", "implicit", "auto_dense_jacobian.jl"))
include(joinpath("prognostic_equations", "implicit", "auto_sparse_jacobian.jl"))
include(joinpath("prognostic_equations", "implicit", "autodiff_utils.jl"))

include(joinpath("prognostic_equations", "water_advection.jl"))
include(joinpath("prognostic_equations", "remaining_tendency.jl"))
include(joinpath("prognostic_equations", "forcing", "large_scale_advection.jl")) # TODO: should this be in tendencies/?
include(joinpath("prognostic_equations", "forcing", "subsidence.jl"))
include(joinpath("prognostic_equations", "forcing", "external_forcing.jl"))

include(joinpath("prognostic_equations", "surface_temp.jl"))

include(joinpath("parameterized_tendencies", "radiation", "held_suarez.jl"))

include(
    joinpath(
        "parameterized_tendencies",
        "gravity_wave_drag",
        "non_orographic_gravity_wave.jl",
    ),
)
include(
    joinpath(
        "parameterized_tendencies",
        "gravity_wave_drag",
        "orographic_gravity_wave_helper.jl",
    ),
)
include(
    joinpath(
        "parameterized_tendencies",
        "gravity_wave_drag",
        "orographic_gravity_wave.jl",
    ),
)
include(joinpath("prognostic_equations", "hyperdiffusion.jl"))
include(joinpath("prognostic_equations", "gm_sgs_closures.jl"))
include(joinpath("prognostic_equations", "scm_coriolis.jl"))
include(joinpath("prognostic_equations", "eddy_diffusion_closures.jl"))
include(joinpath("prognostic_equations", "mass_flux_closures.jl"))
include(joinpath("prognostic_equations", "edmfx_entr_detr.jl"))
include(joinpath("prognostic_equations", "edmfx_tke.jl"))
include(joinpath("prognostic_equations", "edmfx_sgs_flux.jl"))
include(joinpath("prognostic_equations", "edmfx_boundary_condition.jl"))
include(
    joinpath("prognostic_equations", "vertical_diffusion_boundary_layer.jl"),
)
include(joinpath("prognostic_equations", "surface_flux.jl"))
include(joinpath("parameterized_tendencies", "sponge", "rayleigh_sponge.jl"))
include(joinpath("parameterized_tendencies", "sponge", "viscous_sponge.jl"))
include(
    joinpath(
        "parameterized_tendencies",
        "les_sgs_models",
        "smagorinsky_lilly.jl",
    ),
)
include(
    joinpath(
        "parameterized_tendencies",
        "les_sgs_models",
        "anisotropic_minimum_dissipation.jl",
    ),
)
include(
    joinpath(
        "parameterized_tendencies",
        "les_sgs_models",
        "constant_horizontal_diffusion.jl",
    ),
)
include(joinpath("prognostic_equations", "dg_cartesian_fluxes.jl"))
include(joinpath("prognostic_equations", "dg_horizontal.jl"))
include(joinpath("prognostic_equations", "advection.jl"))

include(joinpath("cache", "temporary_quantities.jl"))
include(joinpath("cache", "tracer_cache.jl"))
include(joinpath("cache", "cache.jl"))
include(joinpath("cache", "eddy_diffusivity_coefficient.jl"))
include(joinpath("prognostic_equations", "constrain_state.jl"))
include(joinpath("prognostic_equations", "limited_tendencies.jl"))

include(joinpath("cosp", "callbacks.jl"))
include(joinpath("callbacks", "callbacks.jl"))

include(joinpath("diagnostics", "Diagnostics.jl"))
import .Diagnostics as CAD
import .Diagnostics: DiagnosticsConfig

include(joinpath("callbacks", "get_callbacks.jl"))

include(joinpath("parameters", "create_parameters.jl"))

include(joinpath("simulation", "grids.jl"))
include(joinpath("simulation", "restart.jl"))
include(joinpath("simulation", "integrator.jl"))
include(joinpath("simulation", "AtmosSimulations.jl"))
include(joinpath("simulation", "solve.jl"))

include("presets.jl")

include(joinpath("config", "model_getters.jl"))
include(joinpath("config", "type_getters.jl"))
include(joinpath("config", "yaml_helper.jl"))

include(joinpath("utils", "show.jl"))

include(joinpath("cosp", "cosp.jl"))
import .COSP
include(joinpath("cosp", "cloudsat.jl"))

end # module

import Pkg
import Test

# Adding new dependencies to a Julia project has downsides. First, every
# dependency increases the precompilation and import time of a package. For
# complex packages, such as CUDA, this translates in several minutes of
# precompilation time that every single user of ClimaAtmos (including our CI
# runners) always pays. Second, dependencies can increase the cost of
# maintaining ClimaAtmos and the surface area of things that can go wrong (a
# buggy update in a dependency can break ClimaAtmos). Third, dependencies
# increase the complexity of the project's environment, potentially causing
# compatibility issues and restricting the versions we can use.

# This test follows the spirit of the reproducibility tests and tries to capture the
# cost of adding a new dependency by having developers explicitly come here and
# declare their intents.
#
# DO NOT ADD new dependencies if:

# - the feature you need can be easily implemented (e.g., do you need the might
#   of Distributions.jl to compute a gaussian function?)
# - your dependency is heavy/has lots of dependencies (e.g., DataFrames, CUDA).
#   Instead, ask around, someone will help you accomplish what you need
# - your dependency implements code that logically should be implemented elsewhere
#   (e.g., if your importing CUDA, maybe we should extend ClimaComms instead).
#   Instead, ask around, someone will help you accomplish what you need

atmos_uuid = Pkg.project().dependencies["ClimaAtmos"]
direct_dependencies =
    keys(Pkg.dependencies(identity, atmos_uuid).dependencies) |> Set

# Some CI jobs rewrite Project.toml before testing, which adds direct
# dependencies that ClimaAtmos does not declare: julia-downgrade-compat (v2.7.0+)
# promotes the test-only [extras] into [deps] so that Pkg.test cannot re-resolve
# away the minimized versions, and the downstream jobs of test-groups.yml
# `Pkg.develop` the calling package. This test cannot say anything useful about
# such a rewritten Project.toml, so those jobs set CLIMAATMOS_SKIP_DEPS_TESTS.
# Regular CI still runs it against an unmodified Project.toml.
skip_test = get(ENV, "CLIMAATMOS_SKIP_DEPS_TESTS", "false") == "true"

known_dependencies = Set([
    # Adapt is used to move the AtmosCache to CPU for checkpointing
    "Adapt",
    # ArgParse is used to read --config_file and --job_id from command line
    "ArgParse",
    "Artifacts",
    # Atomix is used for the atomic counters of the level-synchronous 1M
    # microphysics sweep, which GPU kernels and CPU threads append to
    "Atomix",
    "ClimaComms",
    "ClimaCore",
    "ClimaDiagnostics",
    "ClimaInitialConditions",
    "ClimaInterpolations",
    "ClimaParams",
    "ClimaTimeSteppers",
    "ClimaUtilities",
    "CloudMicrophysics",
    "Dates",
    # FileWatching is used to lock the interpolated ERA5 initial condition file,
    # so that only one process writes it
    "FileWatching",
    "Insolation",
    "Interpolations",
    "JLD2", # for loading Flux models in the ClimaAtmosFlux extension
    "LazyBroadcast", # for https://github.com/CliMA/ClimaAtmos.jl/issues/3594
    "LazyArtifacts",
    "LinearAlgebra",
    "Logging",
    # NCDatasets is used to read Earth topography, GCM driven initial conditions, orographic gravity wave data
    "NCDatasets",
    "NVTX",
    "RRTMGP",
    # Random is used to reset seed for random number generator used for cloudy RRTMGP runs to enable bit-wise reproducibility for tests
    "Random",
    # RootSolvers is used by the EDMFX updraft rational-secant Picard solver
    # (already a transitive dependency via ClimaCore, Thermodynamics,
    # SurfaceFluxes, and CloudMicrophysics)
    "RootSolvers",
    "StaticArrays",
    # Statistics is used to call 'mean' on ClimaCore Fields
    "Statistics",
    "SurfaceFluxes",
    "Thermodynamics",
    # UnrolledUtilities is used to make some loops and maps in the gravity-wave code type-stable
    "UnrolledUtilities",
    "YAML",
])

diff = setdiff(direct_dependencies, known_dependencies)

if !skip_test && !isempty(diff)
    println("Detected new dependencies: $diff")
    println("Please, double check if you really need the new dependencies")
    println(
        "If you do, edit the dependencies.jl file adding a note about where the packages are used",
    )
end

otherdiff = setdiff(known_dependencies, direct_dependencies)
if !skip_test && !isempty(otherdiff)
    println("Detected stale dependencies: $otherdiff")
    println("Please, edit the dependencies.jl file")
end

Test.@test direct_dependencies == known_dependencies skip = skip_test

# Unit test runner for both `Pkg.test()` / GitHub Actions and Buildkite.
#
# Usage:
#   Pkg.test()                                # run all tests (or ENV["TEST_GROUP"])
#   TEST_GROUP=infrastructure julia --project test/runtests.jl
#   julia --project=.buildkite test/runtests.jl --jobs=8 --groups=split_dynamics
#   julia --project=.buildkite test/runtests.jl --jobs=8 --exclude-groups=split_dynamics
#   julia --project=.buildkite test/runtests.jl --list

using ClimaAtmos
using ParallelTestRunner

# Download lazy test artifacts once in the parent process so workers do not race.
include("download_artifacts.jl")

# Downstream Buildkite builds strip [compat] for UPSTREAM_PACKAGES in Initialize;
# skip Aqua/dependencies checks that assume an unmodified Project.toml.
if !isempty(get(ENV, "UPSTREAM_PACKAGES", ""))
    ENV["CLIMAATMOS_SKIP_DEPS_TESTS"] = "true"
end

# Standalone Buildkite/GPU/musica/reproducibility scripts are intentionally
# excluded here; they have dedicated CI steps.
#
# TODO: Most fine-grained test groups below can be deleted soon; they are
# currently kept for ClimaCore.jl's downstream workflow calling
# `.github/workflows/test-groups.yml`.
const TEST_GROUPS = [
    "infrastructure" => [
        "aqua.jl",
        "dependencies.jl",
        "callbacks.jl",
        "config.jl",
        "grids.jl",
        "utilities.jl",
        "variable_manipulations_tests.jl",
        "tracer_processes_tests.jl",
        "parameter_tests.jl",
        "test_output_yaml_path.jl",
        "rrtmgp_interface.jl",
        "coupler_compatibility.jl",
        "surface_albedo.jl",
        "atmospheric_profiles_library.jl",
        "larcform1.jl",
        "initial_temperature_perturbation_tests.jl",
        "slab_ocean_warning.jl",
        "config/model_from_config.jl",
        "config/atmos_model.jl",
        "presets.jl",
        "topography.jl",
    ],
    "diagnostics" => [
        "diagnostics/unit_diagnostics.jl",
        "diagnostics/radiation_cloud_optics_diagnostics_tests.jl",
        "diagnostics/realized_tendency_tests.jl",
        "diagnostics/diagnostics_config.jl",
        "cosp/subcol_test.jl",
        "cosp/cloudsat_optics_test.jl",
        "cosp/cloudsat_reflectivity_test.jl",
        "cosp/cloudsat_cloud_fraction_test.jl",
        "cosp/cloudsat_cfad_test.jl",
    ],
    "dynamics" => [
        "prognostic_equations.jl",
        "prognostic_equations/advection_tests.jl",
        "prognostic_equations/moist_jacobian_tests.jl",
        "prognostic_equations/block_tridiagonal_jacobian_tests.jl",
        "prognostic_equations/pure_wave_core_tests.jl",
        "prognostic_equations/hyperdiffusion_tests.jl",
        "prognostic_equations/tendency_tests.jl",
        "prognostic_equations/tracer_mass_consistency_tests.jl",
        "prognostic_equations/post_step_hook_tests.jl",
        "conservation/mass_conservation.jl",
        "conservation/energy_conservation.jl",
    ],
    "dynamics_split_vt" => ["prognostic_equations/vertical_transport_step_tests.jl"],
    "dynamics_split_vt_scalars" =>
        ["prognostic_equations/vertical_transport_scalars_tests.jl"],
    "dynamics_split_col_diffusion" =>
        ["prognostic_equations/column_physics_step_diffusion_tests.jl"],
    "dynamics_split_col_edmf" =>
        ["prognostic_equations/column_physics_step_edmf_terrain_tests.jl"],
    "dynamics_split_col_water" =>
        ["prognostic_equations/column_physics_step_water_repair_tests.jl"],
    "dynamics_split_col_stability" => [
        "prognostic_equations/column_physics_step_stability_tests.jl",
        "prognostic_equations/column_physics_strang_tests.jl",
    ],
    "dynamics_split_e2e" => ["prognostic_equations/split_simulation_e2e_tests.jl"],
    "dynamics_split_e2e_extra" =>
        ["prognostic_equations/split_simulation_e2e_extra_tests.jl"],
    "dynamics_edmfx" => [
        "prognostic_equations/updraft_reference_density_tests.jl",
        "prognostic_equations/updraft_picard_solver_tests.jl",
        "prognostic_equations/edmfx_horizontal_diffusion_tests.jl",
        "prognostic_equations/vertical_water_borrowing_tests.jl",
        "prognostic_equations/enforce_physical_constraints_tests.jl",
        "prognostic_equations/eddy_diffusion_closures_tests.jl",
        "prognostic_equations/edmfx_tail_entrainment_tests.jl",
    ],
    "parameterizations" => [
        "parameterized_tendencies/sponge.jl",
        "parameterized_tendencies/les_energy_split_tests.jl",
        "parameterized_tendencies/microphysics/microphysics_wrappers.jl",
        "parameterized_tendencies/microphysics/averaging_window.jl",
        "parameterized_tendencies/microphysics/terminal_velocity.jl",
        "parameterized_tendencies/microphysics/sgs_quadrature.jl",
        "parameterized_tendencies/microphysics/precipitation_evaporation.jl",
        "parameterized_tendencies/microphysics/sgs_moments.jl",
        "parameterized_tendencies/microphysics/tendency_limiters.jl",
        "parameterized_tendencies/microphysics/moisture_fixers.jl",
        "parameterized_tendencies/microphysics/cloud_fraction.jl",
        "parameterized_tendencies/microphysics/updraft_variance_fidelity.jl",
        "parameterized_tendencies/microphysics/cloud_inhomogeneity.jl",
        "parameterized_tendencies/microphysics/cloud_model_dispatch.jl",
        "parameterized_tendencies/microphysics/displacement_length_wiring.jl",
        "parameterized_tendencies/microphysics/sgs_saturation.jl",
        "parameterized_tendencies/microphysics/displacement_condensate.jl",
        "parameterized_tendencies/microphysics/conditional_nodes.jl",
        "parameterized_tendencies/microphysics/node_projection.jl",
        "parameterized_tendencies/microphysics/cloud_water_variance.jl",
        "parameterized_tendencies/microphysics/truncated_displacement.jl",
        "parameterized_tendencies/microphysics/coupled_microphysics_sweep_tests.jl",
        "parameterized_tendencies/microphysics/allocations.jl",
        "parameterized_tendencies/chemistry/chemistry_tendency.jl",
        "checkbounds_sphere_simulation.jl",
        "parameterized_tendencies/gravity_wave/non_orographic_gravity_wave/test_beres_unit.jl",
        "parameterized_tendencies/gravity_wave/orographic_gravity_wave/test_ogw.jl",
        "parameterized_tendencies/gravity_wave/non_orographic_gravity_wave/test_ad99_momentum_budget.jl",
    ],
    "restarts" => ["test_init_with_file.jl"],
    "era5" => [
        "era5_tests.jl",
        "era5_model_levels_tests.jl",
        "column_datasets_tests.jl",
    ],
]

# Umbrella aliases preserved for backwards compatibility with local TEST_GROUP usage
# and concise Buildkite partitioning.
const TEST_GROUP_ALIASES = Dict(
    "dynamics_split_col" => [
        "dynamics_split_col_diffusion",
        "dynamics_split_col_edmf",
        "dynamics_split_col_water",
        "dynamics_split_col_stability",
    ],
    "split_dynamics" => [
        "dynamics_split_vt",
        "dynamics_split_vt_scalars",
        "dynamics_split_col_diffusion",
        "dynamics_split_col_edmf",
        "dynamics_split_col_water",
        "dynamics_split_col_stability",
        "dynamics_split_e2e",
        "dynamics_split_e2e_extra",
    ],
)

const VALID_TEST_GROUPS = Set(first.(TEST_GROUPS))

function expand_test_groups(selected::AbstractVector{<:AbstractString})
    out = Set{String}()
    unknown = String[]
    for g in selected
        if haskey(TEST_GROUP_ALIASES, g)
            union!(out, TEST_GROUP_ALIASES[g])
        elseif g in VALID_TEST_GROUPS
            push!(out, String(g))
        else
            push!(unknown, String(g))
        end
    end
    if !isempty(unknown)
        valid = sort!(collect(union(VALID_TEST_GROUPS, keys(TEST_GROUP_ALIASES))))
        error(
            "Unknown test group(s): $(join(unknown, ", ")). " *
            "Valid groups/aliases: $(join(valid, ", "))",
        )
    end
    return out
end

function _build_testsuite(argv)
    include_groups = nothing
    exclude_groups = String[]
    exclude_tests = Set{String}()
    ptr_argv = String[]

    for arg in argv
        if startswith(arg, "--groups=")
            val = split(arg, '='; limit = 2)[2]
            include_groups =
                expand_test_groups(split(val, ','; keepempty = false))
        elseif startswith(arg, "--exclude-groups=")
            val = split(arg, '='; limit = 2)[2]
            append!(
                exclude_groups,
                collect(expand_test_groups(split(val, ','; keepempty = false))),
            )
        elseif startswith(arg, "--exclude-tests=")
            val = split(arg, '='; limit = 2)[2]
            union!(exclude_tests, split(val, ','; keepempty = false))
        else
            push!(ptr_argv, arg)
        end
    end

    if isnothing(include_groups)
        env_group = get(ENV, "TEST_GROUP", "all")
        if env_group != "all"
            include_groups =
                expand_test_groups(split(env_group, ','; keepempty = false))
        end
    end

    excluded_group_set = Set(exclude_groups)
    testsuite = Dict{String, Expr}()
    for (group_name, tests) in TEST_GROUPS
        if !isnothing(include_groups) && !(group_name in include_groups)
            continue
        end
        group_name in excluded_group_set && continue
        for relpath in tests
            test_name = splitext(relpath)[1]
            test_name in exclude_tests && continue
            abs_path = joinpath(@__DIR__, relpath)
            testsuite[test_name] = :(include($abs_path))
        end
    end

    return testsuite, ptr_argv
end

testsuite, ptr_argv = _build_testsuite(ARGS)

# Force abbreviated stacktraces even in non-interactive runs since ClimaCore
# types are heavily parameterized.
init_worker_code =
    :(redirect_stderr(IOContext(stderr, :stacktrace_types_limited => Ref(false))))

# ClimaAtmos workers regularly reach 3-7 GB RSS; assume 6 GiB/worker so default
# sizing avoids OOM on 16 GB GitHub runners (explicit `--jobs` still overrides).
runtests(
    ClimaAtmos,
    ptr_argv;
    testsuite,
    init_worker_code,
    memory_per_worker = 6 * 2^30,
)

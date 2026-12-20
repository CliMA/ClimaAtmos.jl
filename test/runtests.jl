# When Julia 1.10+ is used interactively, stacktraces contain reduced type information to make them shorter.
# On the other hand, the full type information is printed when julia is not run interactively.
# Given that ClimaCore objects are heavily parametrized, non-abbreviated stacktraces are hard to read,
# so we force abbreviated stacktraces even in non-interactive runs.
# (See also Base.type_limited_string_from_context())
redirect_stderr(IOContext(stderr, :stacktrace_types_limited => Ref(false)))
using SafeTestsets
using Test

# Download test artifacts
include("download_artifacts.jl")

# Get test group from environment variable (default: run all tests)
TEST_GROUP = get(ENV, "TEST_GROUP", "all")

#! format: off

# ============================================================================
# Infrastructure: Configuration, utilities, interfaces, and integration tests
# ============================================================================
if TEST_GROUP in ("infrastructure", "all")
    @safetestset "Aqua" begin @time include("aqua.jl") end

    @safetestset "Dependencies" begin @time include("dependencies.jl") end
    @safetestset "Callbacks" begin @time include("callbacks.jl") end
    @safetestset "Configuration tests" begin @time include("config.jl") end
    @safetestset "Grids" begin @time include("grids.jl") end
    @safetestset "Utilities" begin @time include("utilities.jl") end
    @safetestset "Variable manipulations" begin @time include("variable_manipulations_tests.jl") end
    @safetestset "Tracer processes" begin @time include("tracer_processes_tests.jl") end
    @safetestset "Parameter tests" begin @time include("parameter_tests.jl") end

    @safetestset "Check TOML path" begin @time include("test_output_yaml_path.jl") end

    # Interface tests
    @safetestset "Radiation interface tests" begin @time include("rrtmgp_interface.jl") end
    @safetestset "Coupler compatibility" begin @time include("coupler_compatibility.jl") end
    @safetestset "Surface albedo tests" begin @time include("surface_albedo.jl") end
    @safetestset "AtmosphericProfilesLibrary" begin @time include("atmospheric_profiles_library.jl") end
    @safetestset "Larcform1 setup" begin @time include("larcform1.jl") end

    # Config tests
    @safetestset "SlabOcean SST warning" begin @time include("slab_ocean_warning.jl") end
    @safetestset "Model getters" begin @time include("config/model_from_config.jl") end
    @safetestset "AtmosModel" begin @time include("config/atmos_model.jl") end
    @safetestset "Presets" begin @time include("presets.jl") end
    @safetestset "Topography tests" begin @time include("topography.jl") end
end

# ============================================================================
# Diagnostics: Unit tests for diagnostic variables
# ============================================================================
if TEST_GROUP in ("diagnostics", "all")
    @safetestset "Diagnostics unit tests" begin @time include("diagnostics/unit_diagnostics.jl") end
    @safetestset "EDMFX plume mass-budget diagnostics" begin @time include("diagnostics/edmfx_plume_budget_diagnostics_tests.jl") end
    @safetestset "Radiative cloud optics diagnostics" begin @time include("diagnostics/radiation_cloud_optics_diagnostics_tests.jl") end
    @safetestset "Realized tendency diagnostics" begin @time include("diagnostics/realized_tendency_tests.jl") end
    @safetestset "DiagnosticsConfig" begin @time include("diagnostics/diagnostics_config.jl") end
    @safetestset "COSP subcolumn tests" begin @time include("cosp/subcol_test.jl") end
    @safetestset "COSP CloudSat optics tests" begin @time include("cosp/cloudsat_optics_test.jl") end
    @safetestset "COSP CloudSat reflectivity tests" begin @time include("cosp/cloudsat_reflectivity_test.jl") end
    @safetestset "COSP CloudSat cloud fraction tests" begin @time include("cosp/cloudsat_cloud_fraction_test.jl") end
    @safetestset "COSP CloudSat CFAD tests" begin @time include("cosp/cloudsat_cfad_test.jl") end
end

# ============================================================================
# Dynamics: Prognostic equations and conservation tests
# ============================================================================
if TEST_GROUP in ("dynamics", "all")
    @safetestset "Prognostic equations" begin @time include("prognostic_equations.jl") end
    @safetestset "Advection operators" begin @time include("prognostic_equations/advection_tests.jl") end
    @safetestset "Moist wave-core Jacobian" begin @time include("prognostic_equations/moist_jacobian_tests.jl") end
    @safetestset "Block-tridiagonal Jacobian" begin @time include("prognostic_equations/block_tridiagonal_jacobian_tests.jl") end
    @safetestset "Pure wave-core implicit solver" begin @time include("prognostic_equations/pure_wave_core_tests.jl") end
    @safetestset "Hyperdiffusion" begin @time include("prognostic_equations/hyperdiffusion_tests.jl") end
    @safetestset "Tendency computations" begin @time include("prognostic_equations/tendency_tests.jl") end
    @safetestset "Tracer/mass transport consistency" begin @time include("prognostic_equations/tracer_mass_consistency_tests.jl") end
    @safetestset "Post-step physics callback plumbing" begin @time include("prognostic_equations/post_step_hook_tests.jl") end

    # Conservation tests
    @safetestset "Mass conservation" begin @time include("conservation/mass_conservation.jl") end
    @safetestset "Energy conservation" begin @time include("conservation/energy_conservation.jl") end
end

# ============================================================================
# Dynamics (Split VT): Post-ARK vertical scalar transport
# ============================================================================
if TEST_GROUP in ("dynamics_split_vt", "all")
    @safetestset "Post-ARK vertical scalar transport" begin @time include("prognostic_equations/vertical_transport_step_tests.jl") end
end

# ============================================================================
# Dynamics (Split VT Scalars): Hydrostatic energy & individual FCT scalars
# ============================================================================
if TEST_GROUP in ("dynamics_split_vt_scalars", "all")
    @safetestset "Post-ARK vertical scalar conservation and FCT scalars" begin @time include("prognostic_equations/vertical_transport_scalars_tests.jl") end
end

# ============================================================================
# Dynamics (Split Column): Coupled column physics step
# ============================================================================
if TEST_GROUP in ("dynamics_split_col", "all")
    @safetestset "Column physics step" begin @time include("prognostic_equations/column_physics_step_tests.jl") end
    @safetestset "Column physics Strang splitting and coupled updraft conversion" begin @time include("prognostic_equations/column_physics_strang_tests.jl") end
end

# ============================================================================
# Dynamics (Split E2E): Coupled split simulation end-to-end tests
# ============================================================================
if TEST_GROUP in ("dynamics_split_e2e", "all")
    @safetestset "Split simulation end-to-end" begin @time include("prognostic_equations/split_simulation_e2e_tests.jl") end
end

# ============================================================================
# Dynamics (Split E2E Extra): 2M, 3D terrain, and ShipwayHill2012 e2e tests
# ============================================================================
if TEST_GROUP in ("dynamics_split_e2e_extra", "all")
    @safetestset "Split simulation end-to-end extra" begin @time include("prognostic_equations/split_simulation_e2e_extra_tests.jl") end
end

# ============================================================================
# Dynamics (EDMFX): SGS diffusion, limiters, and closures (split out for CI time)
# ============================================================================
if TEST_GROUP in ("dynamics_edmfx", "all")
    @safetestset "EDMFX updraft reference density" begin @time include("prognostic_equations/updraft_reference_density_tests.jl") end
    @safetestset "EDMFX updraft Picard solver" begin @time include("prognostic_equations/updraft_picard_solver_tests.jl") end
    @safetestset "EDMFX horizontal diffusive flux" begin @time include("prognostic_equations/edmfx_horizontal_diffusion_tests.jl") end
    @safetestset "Vertical water borrowing limiter" begin @time include("prognostic_equations/vertical_water_borrowing_tests.jl") end
    @safetestset "Enforce physical constraints" begin @time include("prognostic_equations/enforce_physical_constraints_tests.jl") end
    @safetestset "Eddy diffusion closures" begin @time include("prognostic_equations/eddy_diffusion_closures_tests.jl") end
    @safetestset "EDMFX tail entrainment" begin @time include("prognostic_equations/edmfx_tail_entrainment_tests.jl") end
    @safetestset "Spec S BL fidelity & inversion barrier" begin @time include("prognostic_equations/sc_struct_s1_s2_tests.jl") end
    @safetestset "Wave-6 Tier-S0 closures" begin @time include("prognostic_equations/wave6_scm_closures_tests.jl") end
    @safetestset "EDMFX GP entrainment/detrainment and hydrometeor shedding" begin @time include("prognostic_equations/edmfx_gp_entr_detr_tests.jl") end
    @safetestset "EDMFX updraft cloud ice number ceiling" begin @time include("prognostic_equations/edmfx_updraft_ice_number_tests.jl") end
    @safetestset "EDMFX hydrometeor detrainment shedding" begin @time include("prognostic_equations/edmfx_hydrometeor_detr_tests.jl") end
    @safetestset "EDMFX organized lateral inflow entrainment" begin @time include("prognostic_equations/edmfx_organized_entr_tests.jl") end
end

# ============================================================================
# Parameterizations: Parameterized tendency tests (excluding ERA5)
# ============================================================================
if TEST_GROUP in ("parameterizations", "all")
    # Sponge layers (combined for shared space setup)
    @safetestset "Sponge layers" begin @time include("parameterized_tendencies/sponge.jl") end
    @safetestset "LES energy flux split" begin @time include("parameterized_tendencies/les_energy_split_tests.jl") end

    # Microphysics tests
    @safetestset "Microphysics wrappers tests" begin @time include("parameterized_tendencies/microphysics/microphysics_wrappers.jl") end
    @safetestset "Warm snow deposition attenuation" begin @time include("parameterized_tendencies/microphysics/warm_snow_dep_tests.jl") end
    @safetestset "Environment depth/LWP autoconversion tests" begin @time include("parameterized_tendencies/microphysics/env_depth_autoconversion_tests.jl") end
    @safetestset "Cold ice-snow accretion tests" begin @time include("parameterized_tendencies/microphysics/cold_ice_snow_accretion_tests.jl") end
    @safetestset "Microphysics averaging window" begin @time include("parameterized_tendencies/microphysics/averaging_window.jl") end
    @safetestset "Terminal velocity tests" begin @time include("parameterized_tendencies/microphysics/terminal_velocity.jl") end
    @safetestset "SGS quadrature tests" begin @time include("parameterized_tendencies/microphysics/sgs_quadrature.jl") end
    @safetestset "0M precipitation evaporation tests" begin @time include("parameterized_tendencies/microphysics/precipitation_evaporation.jl") end
    @safetestset "SGS moments tests" begin @time include("parameterized_tendencies/microphysics/sgs_moments.jl") end
    @safetestset "Tendency limiters tests" begin @time include("parameterized_tendencies/microphysics/tendency_limiters.jl") end
    @safetestset "Moisture fixers tests" begin @time include("parameterized_tendencies/microphysics/moisture_fixers.jl") end
    @safetestset "Cloud fraction tests" begin @time include("parameterized_tendencies/microphysics/cloud_fraction.jl") end
    @safetestset "Updraft variance fidelity tests" begin @time include("parameterized_tendencies/microphysics/updraft_variance_fidelity.jl") end
    @safetestset "Cloud inhomogeneity tests" begin @time include("parameterized_tendencies/microphysics/cloud_inhomogeneity.jl") end
    @safetestset "Cloud model dispatch" begin @time include("parameterized_tendencies/microphysics/cloud_model_dispatch.jl") end
    @safetestset "Displacement length wiring" begin @time include("parameterized_tendencies/microphysics/displacement_length_wiring.jl") end
    @safetestset "SGS saturation tests" begin @time include("parameterized_tendencies/microphysics/sgs_saturation.jl") end
    @safetestset "Displacement condensate tests" begin @time include("parameterized_tendencies/microphysics/displacement_condensate.jl") end
    @safetestset "Conditional node rule tests" begin @time include("parameterized_tendencies/microphysics/conditional_nodes.jl") end
    @safetestset "Truncated displacement tests" begin @time include("parameterized_tendencies/microphysics/truncated_displacement.jl") end
    @safetestset "Coupled microphysics sweep tests" begin @time include("parameterized_tendencies/microphysics/coupled_microphysics_sweep_tests.jl") end
    @safetestset "Allocation tests" begin @time include("parameterized_tendencies/microphysics/allocations.jl") end

    # Chemistry tests
    @safetestset "Chemistry tendency tests" begin @time include("parameterized_tendencies/chemistry/chemistry_tendency.jl") end

    # Full-physics sphere simulation
    @safetestset "Checkbounds sphere simulation" begin @time include("checkbounds_sphere_simulation.jl") end

    # Gravity wave: Beres convective NOGW and orographic OGW pure-function unit
    # tests (no simulation build). Simulation-based gravity-wave tests run as
    # standalone Buildkite steps.
    @safetestset "Beres NOGW unit tests" begin @time include("parameterized_tendencies/gravity_wave/non_orographic_gravity_wave/test_beres_unit.jl") end
    @safetestset "Orographic gravity wave" begin @time include("parameterized_tendencies/gravity_wave/orographic_gravity_wave/test_ogw.jl") end
    @safetestset "AD99 NOGW momentum budget" begin @time include("parameterized_tendencies/gravity_wave/non_orographic_gravity_wave/test_ad99_momentum_budget.jl") end

    # NOTE: Gravity wave visualization scripts (test_nogw_3d.jl, test_nogw_mima.jl,
    # test_nogw_single_column.jl, and orographic_gravity_wave/scripts/) are not included
    # in the test suite because they have no @test assertions - they only generate
    # comparison plots for visual verification.
end

# ============================================================================
# Restarts: Initialization from file. restart.jl and
# unit_reproducibility_infra.jl run as Buildkite steps.
# ============================================================================
if TEST_GROUP in ("restarts", "all")
    @safetestset "Init with file" begin @time include("test_init_with_file.jl") end
end

# ============================================================================
# ERA5: External forcing data tests (heavy)
# ============================================================================
if TEST_GROUP in ("era5", "all")
    @safetestset "ERA5 forcing" begin @time include("era5_tests.jl") end
    @safetestset "ERA5 model levels" begin @time include("era5_model_levels_tests.jl") end
    @safetestset "Column datasets" begin @time include("column_datasets_tests.jl") end
end
#! format: on

nothing

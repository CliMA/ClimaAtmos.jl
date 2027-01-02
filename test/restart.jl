# PrecompileCI (.buildkite/PrecompileCI) caches native code for the simulation
# setup and first steps so that CI jobs do not recompile it from scratch. It has
# to be loaded before ClimaAtmos and is only available from the .buildkite
# project so we check if it's visible.
!isnothing(Base.find_package("PrecompileCI")) && (using PrecompileCI)

import ClimaAtmos as CA
import ClimaCore
import ClimaCore: DataLayouts, Fields, Geometry
import ClimaCore.Fields: Field, FieldVector, field_values
import ClimaCore.DataLayouts: DataLayout
import ClimaCore.Spaces: AbstractSpace
import ClimaComms
import ClimaUtilities.OutputPathGenerator: maybe_wait_filesystem
pkgversion(ClimaComms) >= v"0.6" && ClimaComms.@import_required_backends
import Logging
import NCDatasets
import YAML
using Test

import Random
Random.seed!(1234)

const device = ClimaComms.device()
const comms_ctx = ClimaComms.context(device)
ClimaComms.init(comms_ctx)

include("restart_utils.jl")

# This test checks that:

# 1. A simulation, saved to a checkpoint, is read back identically (up to some
#   tolerance and excluding those fields that are computed during the
#   calculation of the tendencies)
# 2. A simulation, saved to a previous checkpoint, and read back and evolved to
#   the same time is identical (up to some tolerance)
# 3. ClimaAtmos can automatically detect restarts
#
# This test checks a variety of configurations and spends a long time compiling
# functions. For this reason, the test takes an optional command-line argument
# to only many tests instead of comprehensive test.


"""
    test_restart(test_dict; job_id, comms_ctx, more_ignore = Symbol[])

Test if the restarts are consistent for a simulation defined by the `test_dict` config.

`more_ignore` is a Vector of Symbols that identifies config-specific keys that
have to be ignored when reading a simulation.
"""
function test_restart(test_dict; job_id, comms_ctx, more_ignore = Symbol[])
    ClimaComms.iamroot(comms_ctx) && println("job_id = $(job_id)")

    local_success = true

    simulation = CA.get_simulation(CA.AtmosConfig(test_dict; job_id, comms_ctx))
    CA.solve_atmos!(simulation)

    # Check re-importing the same state. The checkpoints within the first day
    # are named `day0.<seconds>.hdf5`.
    restart_dir = simulation.output_dir
    t_end = Int(CA.time_to_seconds(test_dict["t_end"]))
    dt_save = Int(CA.time_to_seconds(test_dict["dt_save_state_to_disk"]))
    @test isfile(joinpath(restart_dir, "day0.$(t_end).hdf5"))

    # Reset random seed for RRTMGP
    Random.seed!(1234)

    ClimaComms.iamroot(comms_ctx) && println("    just reading data")
    config_should_be_same = CA.AtmosConfig(
        merge(test_dict, Dict("detect_restart_file" => true));
        job_id,
        comms_ctx,
    )

    simulation_restarted = CA.get_simulation(config_should_be_same)

    local_success &= compare(
        simulation.integrator.u,
        simulation_restarted.integrator.u;
        name = "integrator.u",
    )
    local_success &= compare(
        axes(simulation.integrator.u.c),
        axes(simulation_restarted.integrator.u.c);
        name = "space",
    )
    local_success &= compare(
        simulation.integrator.p,
        simulation_restarted.integrator.p;
        name = "integrator.p",
        ignore = Set([
            # p.atmos is rebuilt from the same config, not read from the
            # checkpoint, and it carries grid, params, and setup, so
            # walking it is expensive and does not test restart reproducibility
            :atmos,
            :ghost_buffer,
            :hyperdiffusion_ghost_buffer,
            :scratch,
            :output_dir,
            :ghost_buffer,
            # Computed in tendencies (which are not computed in this case)
            :hyperdiff,
            # rc is some CUDA/CuArray internal object that we don't care about
            :rc,
            # DataHandlers contains caches, so they are stateful
            :data_handler,
            # Covariance fields depend on scratch state
            :ᶜT′T′,
            :ᶜq′q′,
            :ᶜcorr_Tq,
            # The raw RRTMGP solver contains internal workspaces that are
            # uninitialized or only partially written by design; its
            # domain-masked outputs are compared through the public getters
            # below (see compare_rrtmgp_solver)
            :rrtmgp_solver,
            # Realized end-of-step fluxes, velocities, and water-repair deficit
            # preserved across end-of-step cache refresh are recomputed or zeroed
            # on a read-only restart load (`reading and simulating` checks them
            # after stepping). The other surface conditions are those of the
            # checkpointed state in both simulations.
            :ρ_flux_uₕ,
            :ρ_flux_h_tot,
            :ρ_flux_q_tot,
            :sfc_q_tot_buoyantʲs,
            :sfc_mse_buoyantʲs,
            :col_unrepaired_water_deficit,
            :surface_rain_flux,
            :surface_snow_flux,
            :ᶜP_sno_sh,
            :ᶜwₗ,
            :ᶜwᵢ,
            :ᶜwᵣ,
            :ᶜwₛ,
            :ᶜwₗʲs,
            :ᶜwᵢʲs,
            :ᶜwᵣʲs,
            :ᶜwₛʲs,
            # Runtime integrator-cache bindings (`PostStepPhysicsContext`)
            :post_step,
            # Stage-entry buffers and Rosenbrock stage accumulators hold the
            # last step's stage state on the stepped run vs. zeros on a fresh
            # restart load (`reading and simulating` checks them after stepping).
            :ᶠstage_face_quantity,
            :stage_face_quantity_mask,
            :rosenbrock,
            # Config-specific
            more_ignore...,
        ]),
    )
    local_success &= compare_rrtmgp_solver(
        simulation.integrator.p,
        simulation_restarted.integrator.p;
        name = "integrator.p.radiation.rrtmgp_solver",
    )

    # Check re-importing from previous state and advancing one step
    ClimaComms.iamroot(comms_ctx) && println("    reading and simulating")
    # Reset random seed for RRTMGP
    Random.seed!(1234)

    restart_file = joinpath(simulation.output_dir, "day0.$(t_end - dt_save).hdf5")
    @test isfile(restart_file)
    # Restart from specific file
    config2 = CA.AtmosConfig(
        merge(test_dict, Dict("restart_file" => restart_file));
        job_id,
        comms_ctx,
    )

    simulation_restarted2 = CA.get_simulation(config2)
    CA.fill_with_nans!(simulation_restarted2.integrator.p)

    CA.solve_atmos!(simulation_restarted2)
    local_success &= compare(
        simulation.integrator.u,
        simulation_restarted2.integrator.u;
        name = "integrator.u",
    )
    local_success &= compare(
        simulation.integrator.p,
        simulation_restarted2.integrator.p;
        name = "integrator.p",
        ignore = Set([
            # p.atmos is rebuilt from the same config, not read from the
            # checkpoint, and it carries grid, params, and setup, so
            # walking it is expensive and does not test restart reproducibility
            # The checkpoint's atmos_model_hash check covers these.
            :atmos,
            :scratch,
            :output_dir,
            :ghost_buffer,
            :hyperdiffusion_ghost_buffer,
            :data_handler,
            :rc,
            # Runtime integrator-cache bindings (`PostStepPhysicsContext`)
            :post_step,
            # Covariance fields depend on scratch state
            :ᶜT′T′,
            :ᶜq′q′,
            :ᶜcorr_Tq,
            # The raw RRTMGP solver contains internal workspaces that are
            # uninitialized or only partially written by design; its
            # domain-masked outputs are compared through the public getters
            # below (see compare_rrtmgp_solver)
            :rrtmgp_solver,
        ]),
    )
    local_success &= compare_rrtmgp_solver(
        simulation.integrator.p,
        simulation_restarted2.integrator.p;
        name = "integrator.p.radiation.rrtmgp_solver",
    )

    return (
        local_success,
        simulation,
        simulation_restarted,
        simulation_restarted2,
    )
end

# Begin tests

# Let's prepare the test_dicts. TESTING is a Vector of NamedTuples, each element
# has a test_dict, a job_id, and a more_ignore

TESTING = Any[]

# Add a configuration with all the bells and whistles
if MANYTESTS
    # Every grid compiles its own copy of the model, so CI runs one Buildkite
    # step per grid.
    available_grids =
        comms_ctx isa ClimaComms.SingletonCommsContext ?
        ["sphere", "box", "column", "multicolumn"] : ["sphere", "box"]
    grids = if isempty(GRIDS)
        available_grids
    else
        unknown = setdiff(GRIDS, available_grids)
        isempty(unknown) || error(
            "Unknown grid(s) $(join(unknown, ", ")). " *
            "Available here: $(join(available_grids, ", "))",
        )
        filter(in(GRIDS), available_grids)
    end

    for grid in grids
        if grid == "sphere"
            microphysics_models = ["1M"]
            topography = "Earth"
            # NOTE: EDMF only supports equilibrium moisture, so the
            # `prognostic_edmfx` entry is skipped below for every `1M` model and
            # the sphere currently yields no EDMF configuration. Testing EDMF
            # restarts on a sphere requires adding "0M" to `microphysics_models`.
            turbconv_models = [nothing, "prognostic_edmfx"]
            radiations = [nothing, "allsky"]
        else
            microphysics_models = ["0M"]
            topography = "NoWarp"
            turbconv_models = ["prognostic_edmfx"]
            radiations = ["gray", "allskywithclear"]
        end

        for turbconv_mode in turbconv_models
            for radiation in radiations
                for mp_model in microphysics_models
                    if !isnothing(turbconv_mode)
                        # EDMF only supports equilibrium moisture
                        if occursin("edmfx", turbconv_mode)
                            mp_model == "0M" || continue
                        end
                    end

                    bubble = true

                    # Make sure that all MPI processes agree on the output_loc
                    output_loc =
                        ClimaComms.iamroot(comms_ctx) ? mktempdir(pwd()) :
                        ""
                    output_loc = ClimaComms.bcast(comms_ctx, output_loc)
                    # Sometimes the shared filesystem doesn't work properly
                    # and the folder is not synced across MPI processes.
                    # Let's add an additional check here.
                    maybe_wait_filesystem(comms_ctx, output_loc)

                    job_id = "$(grid)_$(mp_model)_$(topography)_$(radiation)_$(turbconv_mode)"
                    test_dict = Dict(
                        "test_dycore_consistency" => true, # We will add NaNs to the cache, just to make sure
                        "reproducible_restart" => true,
                        "check_nan_every" => 3,
                        "log_progress" => false,
                        "microphysics_model" => mp_model,
                        "config" => grid == "multicolumn" ? "column" : grid,
                        "n_columns" => grid == "multicolumn" ? 2 : 1,
                        # The default grid lies outside the range the
                        # two-scale stretching admits.
                        "z_stretch" => false,
                        "topography" => topography,
                        "turbconv" => turbconv_mode,
                        "dt" => "1secs",
                        "bubble" => bubble,
                        "viscous_sponge" => true,
                        "rayleigh_sponge" => true,
                        "insolation" => "timevarying",
                        "rad" => radiation,
                        "dt_rad" => "1secs",
                        "surface_setup" => "DefaultMoninObukhov",
                        "radiation_reset_rng_seed" => true,
                        "t_end" => "3secs",
                        "dt_save_state_to_disk" => "1secs",
                        "enable_diagnostics" => false,
                        "output_dir" => joinpath(output_loc, job_id),
                    )
                    push!(
                        TESTING,
                        (; test_dict, job_id, more_ignore = Symbol[]),
                    )
                end
            end
        end
    end
    # 1M PrognosticEDMFX column with the clear-air updraft buoyancy reference,
    # whose draft closures read the environment cloud fraction of the same
    # cache update, and with the Stokes cloud liquid velocity at the in-cloud
    # specific humidity (`sgs_cloud_sedimentation_cf_floor`), which reads it
    # too. In DYCOMS RF01, a stratocumulus deck condenses within
    # seconds, and the reference density excess becomes nonzero at its
    # partly cloudy edges, which the test checks. The case runs on CPUs only:
    # 1M PrognosticEDMFX exceeds the 4 KiB kernel-parameter limit of the P100
    # GPUs in `set_precipitation_velocities!`.
    if "column" in grids && device isa ClimaComms.AbstractCPUDevice
        edmf_1m_output_loc =
            ClimaComms.iamroot(comms_ctx) ? mktempdir(pwd()) : ""
        edmf_1m_output_loc = ClimaComms.bcast(comms_ctx, edmf_1m_output_loc)
        maybe_wait_filesystem(comms_ctx, edmf_1m_output_loc)
        edmf_1m_job_id = "column_1M_prognostic_edmfx_dycoms_rf01"
        edmf_1m_test_dict = merge(
            YAML.load_file(
                joinpath(
                    @__DIR__,
                    "../config/model_configs/prognostic_edmfx_dycoms_rf01_column.yml",
                ),
            ),
            Dict(
                "test_dycore_consistency" => true,
                "reproducible_restart" => true,
                "check_nan_every" => 3,
                "log_progress" => false,
                # The deck forms within the first steps; after 30 s its edges
                # hold enough liquid for a nonzero excess in Float32.
                "dt" => "10secs",
                "t_end" => "30secs",
                "dt_save_state_to_disk" => "10secs",
                "enable_diagnostics" => false,
                "debug_tendency_diagnostics" => false,
                "cloud_liquid_terminal_velocity" => "Stokes",
                "toml" => [
                    joinpath(
                        @__DIR__,
                        "../toml/cloud_sedimentation_restart_test.toml",
                    ),
                ],
                "output_dir" => joinpath(edmf_1m_output_loc, edmf_1m_job_id),
            ),
        )
        push!(
            TESTING,
            (;
                test_dict = edmf_1m_test_dict,
                job_id = edmf_1m_job_id,
                # The `RadiationDYCOMS` cache is written by its tendency, which
                # does not run when the state is only read.
                more_ignore = [
                    :ᶜκρq,
                    :∫_0_∞_κρq,
                    :ᶠ∫_0_z_κρq,
                    :isoline_z_ρ_ρq,
                    :ᶠradiation_flux,
                ],
                check = simulation ->
                    maximum(
                        abs,
                        parent(simulation.integrator.p.precomputed.ᶜρ_ref_excess),
                    ) > 0,
            ),
        )
    end
else
    amip_output_loc = ClimaComms.iamroot(comms_ctx) ? mktempdir(pwd()) : ""
    amip_output_loc = ClimaComms.bcast(comms_ctx, amip_output_loc)
    # Sometimes the shared filesystem doesn't work properly and the folder is
    # not synced across MPI processes. Let's add an additional check here.
    maybe_wait_filesystem(comms_ctx, amip_output_loc)

    amip_job_id = "amip_target"

    amip_test_dict = merge(
        YAML.load_file(
            joinpath(
                @__DIR__,
                "../config/common_configs/numerics_sphere_he16ze79.yml",
            ),
        ),
        YAML.load_file(
            joinpath(
                @__DIR__,
                "../config/longrun_configs/amip_target.yml",
            ),
        ),
        Dict(
            "h_elem" => 4,
            "z_elem" => 15,
            # 15 levels up to 60 km lie outside the range the two-scale
            # stretching admits.
            "z_stretch" => false,
            "test_dycore_consistency" => true, # We will add NaNs to the cache, just to make sure
            "reproducible_restart" => true,
            "check_nan_every" => 3,
            "log_progress" => false,
            "dt" => "1secs",
            "dt_rad" => "1secs", "t_end" => "3secs",
            "dt_nogw" => "1secs",
            "dt_save_state_to_disk" => "1secs",
            "output_dir" => joinpath(amip_output_loc, amip_job_id),
            "rad" => "allskywithclear",
            "radiation_reset_rng_seed" => true,
            "microphysics_model" => "0M", # Using 0M because 1M doesn't work on P100 GPUs
            "toml" => [
                joinpath(@__DIR__, "../toml/nogw_beres_test.toml"),
            ],
        ),
    )

    push!(
        TESTING,
        (;
            test_dict = amip_test_dict,
            job_id = amip_job_id,
            more_ignore = Symbol[],
        ),
    )
end

@test all(TESTING) do t
    (success, simulation) =
        @time test_restart(t.test_dict; comms_ctx, t.job_id, t.more_ignore)
    success && (!hasproperty(t, :check) || t.check(simulation))
end

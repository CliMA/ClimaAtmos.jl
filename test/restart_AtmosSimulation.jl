# Load the CI precompilation cache before ClimaAtmos; see the note in
# test/restart.jl for why this is guarded on the package being reachable.
!isnothing(Base.find_package("PrecompileCI")) && (using PrecompileCI)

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

include("restart_utils.jl")

function amip_target(context, output_dir)
    FT = Float32

    params = CA.ClimaAtmosParameters(FT)

    deep_atmosphere = true
    cloud = CA.InteractiveCloudInRadiation()
    rayleigh_sponge = CA.RayleighSponge{FT}(;
        zd = params.zd_rayleigh,
        α_uₕ = params.alpha_rayleigh_uh,
        α_w = params.alpha_rayleigh_w,
        α_tracer = params.alpha_rayleigh_tracer,
    )
    viscous_sponge =
        CA.ViscousSponge{FT}(; zd = params.zd_viscous, κ₂ = params.kappa_2_sponge)

    hyperdiff = CA.cam_se_hyperdiffusion(FT)

    aerosol_names = (
        "CB1", "CB2",
        "DST01", "DST02", "DST03", "DST04", "DST05",
        "OC1", "OC2",
        "SO4",
        "SSLT01", "SSLT02", "SSLT03", "SSLT04", "SSLT05",
    )
    microphysics_model = CA.EquilibriumMicrophysics0M()

    # Radiation mode
    idealized_h2o = false
    idealized_clouds = false
    add_isothermal_boundary_layer = true
    aerosol_radiation = true
    reset_rng_seed = false
    sw_cloud_inhomogeneity = true
    radiation_mode = CA.RRTMGPInterface.AllSkyRadiationWithClearSkyDiagnostics(;
        idealized_h2o,
        idealized_clouds,
        cloud,
        sw_cloud_inhomogeneity,
        add_isothermal_boundary_layer,
        aerosol_radiation,
        reset_rng_seed,
        deep_atmosphere,
    )

    insolation = CA.TimeVaryingInsolation()

    n_updrafts = 1
    prognostic_tke = true
    turbconv_model = CA.PrognosticEDMFX{n_updrafts, prognostic_tke}(1e-5)

    edmfx_model = CA.EDMFXModel(;
        entr_model = CA.InvZEntrainment(),
        detr_model = CA.BuoyancyVelocityDetrainment(),
        sgs_mass_flux = true,
        sgs_diffusive_flux = true,
        nh_pressure = true,
        vertical_diffusion = false,
        filter = false,
        scale_blending_method = CA.SmoothMinimumBlending(),
    )
    topography = CA.EarthTopography()
    h_elem = 4
    z_elem = 15
    z_max = 60000.0

    grid = CA.SphereGrid(FT; topography, h_elem, z_elem, z_max, context)

    model = CA.AtmosModel(
        grid;
        params,
        microphysics_model,
        turbconv_model,
        edmfx_model,
        radiation_mode,
        insolation,
        rayleigh_sponge,
        viscous_sponge,
        hyperdiff,
        aerosol_names,
        reproducible_restart = true,
        test_dycore_consistency = true,
    )

    jacobian = CA.ManualSparseJacobian()
    max_newton_iters_ode = 1

    newtons_method = CTS.NewtonsMethod(;
        max_iters = max_newton_iters_ode,
        update_j = CTS.UpdateEvery(CTS.NewNewtonIteration),
    )

    ode_config = CTS.IMEXAlgorithm(
        CTS.ARS343(),
        newtons_method,
    )

    callback_kwargs = (;
        dt_rad = "1secs",
    )

    sim_kwargs = (;
        dt = 1secs,
        t_end = 3secs,
        checkpoint_frequency = 1secs,
        jacobian,
        callback_kwargs,
        ode_config,
        job_id = "amip_target",
        output_dir)
    simulation = CA.AtmosSimulation(model; sim_kwargs...)

    return (; simulation, args = (; model, sim_kwargs))

end

get_edmfx_model(turbconv_model) = nothing
get_edmfx_model(turbconv_model::CA.PrognosticEDMFX) = CA.EDMFXModel(;
    entr_model = CA.InvZEntrainment(),
    detr_model = CA.BuoyancyVelocityDetrainment(),
    sgs_mass_flux = true,
    sgs_diffusive_flux = true,
    nh_pressure = true,
    vertical_diffusion = true,
    filter = true,
    scale_blending_method = CA.SmoothMinimumBlending(),
)

# Begin tests

# Disable all the @info statements that are produced when creating a simulation
Logging.disable_logging(Logging.Info)


"""
    test_restart(simulation, args; comms_ctx, more_ignore = Symbol[])

Test if the restarts are consistent for a simulation. `args` is the
`(; model, sim_kwargs)` NamedTuple used to rebuild the simulation on restart.

`more_ignore` is a Vector of Symbols that identifies config-specific keys that
have to be ignored when reading a simulation.
"""
function test_restart(simulation, args; comms_ctx, more_ignore = Symbol[])
    ClimaComms.iamroot(comms_ctx) && println("job_id = $(simulation.job_id)")

    local_success = true

    CA.solve_atmos!(simulation)

    # Check re-importing the same state
    restart_dir = simulation.output_dir
    @test isfile(joinpath(restart_dir, "day0.3.hdf5"))

    # Reset random seed for RRTMGP
    Random.seed!(1234)

    ClimaComms.iamroot(comms_ctx) && println("    just reading data")
    # Recreate simulation with detect_restart_file=true (the context is
    # carried by the model's grid)
    simulation_restarted = CA.AtmosSimulation(
        args.model;
        args.sim_kwargs...,
        detect_restart_file = true,
    )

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
            # The checkpoint's atmos_model_hash check covers these.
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
            # Covariance fields are recomputed in set_precomputed_quantities!
            :ᶜT′T′, :ᶜq′q′, :ᶜcorr_Tq,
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
            :ᶠstage_entry_χ_e,
            :stage_entry_χ_e_mask,
            :rosenbrock,
            # The raw RRTMGP solver contains internal workspaces that are
            # uninitialized or only partially written by design; its
            # domain-masked outputs are compared through the public getters
            # below (see compare_rrtmgp_solver)
            :rrtmgp_solver,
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

    restart_file = joinpath(simulation.output_dir, "day0.2.hdf5")
    @test isfile(joinpath(restart_dir, "day0.2.hdf5"))
    # Restart from specific file
    simulation_restarted2 = CA.AtmosSimulation(
        args.model;
        args.sim_kwargs...,
        restart_file,
    )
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
            :atmos,
            :scratch,
            :output_dir,
            :ghost_buffer,
            :hyperdiffusion_ghost_buffer,
            :data_handler,
            :ᶜT′T′, :ᶜq′q′, :ᶜcorr_Tq,
            :rc,
            # Runtime integrator-cache bindings (`PostStepPhysicsContext`)
            :post_step,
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

# Let's prepare the test_dicts. TESTING is a Vector of NamedTuples, each element
# has a test_dict, a job_id, and a more_ignore

TESTING = Any[]

# Add a configuration with all the bells and whistles

FT = Float32
if MANYTESTS
    allsky_radiation =
        RRTMGPI.AllSkyRadiation(;
            idealized_h2o = false,
            idealized_clouds = false,
            cloud = CA.InteractiveCloudInRadiation(),
            add_isothermal_boundary_layer = true,
            aerosol_radiation = false,
            reset_rng_seed = false,
            deep_atmosphere = true,
        )
    prognostic_edmfx = CA.PrognosticEDMFX{1, false}(1e-5)
    topography = CA.EarthTopography()
    if comms_ctx isa ClimaComms.SingletonCommsContext
        grids = (
            CA.SphereGrid(FT; topography, context = comms_ctx),
            CA.BoxGrid(FT; context = comms_ctx),
            CA.ColumnGrid(FT; context = comms_ctx),
            CA.MultiColumnGrid(FT; n_columns = 2, context = comms_ctx),
        )
    else
        grids = (
            CA.SphereGrid(FT; topography, context = comms_ctx),
            CA.BoxGrid(FT; context = comms_ctx),
        )
    end

    for grid in grids
        mesh =
            if hasproperty(grid, :horizontal_grid) &&
               !(grid isa ClimaCore.Grids.ExtrudedMultiPointGrid)
                grid.horizontal_grid.topology.mesh
            else
                nothing
            end
        if mesh isa Meshes.EquiangularCubedSphere
            microphys_models = (CA.NonEquilibriumMicrophysics1M(),)
            topography_type = CA.EarthTopography()
            turbconv_models = (nothing, prognostic_edmfx)
            radiation_modes = (nothing, allsky_radiation)
        else
            microphys_models = (CA.EquilibriumMicrophysics0M(),)
            topography_type = CA.NoTopography()
            turbconv_models = (prognostic_edmfx,)
            gray_radiation = RRTMGPI.GrayRadiation(;
                add_isothermal_boundary_layer = true,
                deep_atmosphere = false,
            )
            radiation_modes = (gray_radiation, allsky_radiation)
        end

        for turbconv_model in turbconv_models
            for radiation_mode in radiation_modes
                for microphysics_model in microphys_models

                    edmfx_model = get_edmfx_model(turbconv_model)
                    model = CA.AtmosModel(
                        grid;
                        radiation_mode,
                        microphysics_model,
                        turbconv_model,
                        edmfx_model,
                        insolation = CA.IdealizedInsolation(),
                        reproducible_restart = true,
                        test_dycore_consistency = true)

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

                    # Create job_id string from configuration
                    config_name =
                        mesh isa Meshes.EquiangularCubedSphere ? "sphere" :
                        mesh isa Meshes.RectilinearMesh ? "box" :
                        grid isa ClimaCore.Grids.ExtrudedMultiPointGrid ? "multicolumn" :
                        "column"
                    microphysics_name =
                        microphysics_model isa CA.NonEquilibriumMicrophysics1M ?
                        "nonequil_1M" : "equil_0M"
                    topo_name = string(nameof(typeof(topography_type)))
                    rad_name =
                        isnothing(radiation_mode) ? "none" :
                        radiation_mode isa RRTMGPI.GrayRadiation ? "gray" : "allsky"
                    turbconv_name =
                        isnothing(turbconv_model) ? "none" : "prognostic_edmfx"
                    job_id = "$(config_name)_$(microphysics_name)_$(topo_name)_$(rad_name)_$(turbconv_name)"
                    callback_kwargs = (;
                        dt_rad = "1secs",
                    )
                    sim_kwargs = (;
                        job_id,
                        callback_kwargs,
                        diagnostics = CA.DiagnosticsConfig(; default = false),
                        dt = 1secs,
                        t_end = 3secs,
                        checkpoint_frequency = 1secs,
                    )
                    simulation = CA.AtmosSimulation(model; sim_kwargs...)
                    push!(
                        TESTING,
                        (;
                            simulation,
                            args = (; model, sim_kwargs),
                            more_ignore = Symbol[],
                        ),
                    )
                end
            end
        end
    end
else
    output_dir = ClimaComms.iamroot(comms_ctx) ? mktempdir(pwd()) : ""
    output_dir = ClimaComms.bcast(comms_ctx, output_dir)
    # Sometimes the shared filesystem doesn't work properly and the folder is
    # not synced across MPI processes. Let's add an additional check here.
    maybe_wait_filesystem(comms_ctx, output_dir)

    push!(
        TESTING,
        (;
            amip_target(
                comms_ctx,
                joinpath(output_dir, "amip_target"),
            )...,
            more_ignore = Symbol[],
        ),
    )
end

@test all(
    @time test_restart(
        t.simulation,
        t.args;
        comms_ctx = comms_ctx,
        more_ignore = t.more_ignore,
    )[1] for
    t in TESTING
)

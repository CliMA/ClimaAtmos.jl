using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA

@testset "Check that every available config file has a unique `job_id`" begin
    all_job_ids = String[]
    for (root, _, files) in walkdir(CA.config_path), f in files
        file = joinpath(root, f)
        endswith(file, ".yml") || continue
        job_id = CA.job_id_from_config_file(file)
        @test !(job_id in all_job_ids)
        push!(all_job_ids, job_id)
    end
end

@testset "Base-name uniqueness of configuration files" begin
    configs = String[]
    for (root, _, files) in walkdir(CA.config_path), f in files
        endswith(f, ".yml") && push!(configs, joinpath(root, f))
    end
    stems = map(f -> first(splitext(basename(f))), configs)
    # A shipped configuration whose base name appears once, so the assertions
    # below rest on `is_unique_basename` and not on the contents of `config/`.
    shipped = configs[findfirst(s -> count(==(s), stems) == 1, stems)]
    shipped_id = first(splitext(basename(shipped)))
    # A shipped file is unique with respect to itself.
    @test CA.is_unique_basename(shipped)
    @test CA.job_id_from_config_file(shipped) == shipped_id
    mktempdir() do dir
        # A file elsewhere that shares a shipped base name is not unique, and
        # its job id is disambiguated by the full path.
        clash = joinpath(dir, basename(shipped))
        touch(clash)
        @test !CA.is_unique_basename(clash)
        @test CA.job_id_from_config_file(clash) != shipped_id
        unique_file = joinpath(dir, "a_base_name_no_shipped_config_uses.yml")
        touch(unique_file)
        @test CA.is_unique_basename(unique_file)
    end
end

file, io = mktemp()
config_err = ErrorException("File $(CA.normrelpath(file)) is empty or missing.")
@test_throws config_err CA.AtmosConfig(file)

@testset "Check that entries in `default_config.yml` have `help` and `value` keys" begin
    config = CA.load_yaml_file(CA.default_config_file)
    missing_help = String[]
    missing_value = String[]
    for (key, value) in config
        !haskey(value, "help") && push!(missing_help, key)
        !haskey(value, "value") && push!(missing_value, key)
    end
    # Every key in the default config should have a `help` and `value` key
    # If not, these tests will fail, indicating which keys are missing
    @test isempty(missing_help)
    @test isempty(missing_value)
end

@testset "`AtmosNumerics` upwinding validation" begin
    num = CA.AtmosNumerics(;
        grid_mean_upwinding = :first_order,
        edmfx_upwinding = :none,
    )
    @test num.grid_mean_upwinding === Val(:first_order)
    @test num.edmfx_upwinding === Val(:none)

    # Removed keys are rejected as unrecognized keywords.
    @test_throws MethodError CA.AtmosNumerics(;
        energy_q_tot_upwinding = :first_order,
    )
    @test_throws MethodError CA.AtmosNumerics(;
        edmfx_mse_q_tot_upwinding = :none,
    )

    # Updraft reconstructions accept only `:none` and `:first_order`.
    @test_throws ErrorException CA.AtmosNumerics(;
        edmfx_upwinding = :vanleer_limiter,
    )
    @test_throws ErrorException CA.AtmosNumerics(; edmfx_upwinding = :third_order)
    # The merged keys are rejected as unrecognized keywords.
    @test_throws MethodError CA.AtmosNumerics(;
        energy_humidity_upwinding = :first_order,
    )
    @test_throws MethodError CA.AtmosNumerics(;
        edmfx_sgsflux_upwinding = :first_order,
    )
end

@testset "`dt_physics_substep` and the column-physics substep count" begin
    edmfx = CA.PrognosticEDMFX{1, true}(1.0f-5)
    num = CA.AtmosNumerics()
    @test num.dt_physics_substep == 90
    @test CA.time_to_seconds(CA.default_config_dict()["dt_physics_substep"]) ==
          num.dt_physics_substep
    @test CA.column_physics_substeps(edmfx, num, 90.0f0) == 1
    @test CA.column_physics_substeps(edmfx, num, 150.0f0) == 2
    @test CA.column_physics_substeps(edmfx, num, 360.0) == 4
    # All other turbulence-convection models take one step.
    @test CA.column_physics_substeps(nothing, num, 600.0f0) == 1

    num_30 = CA.AtmosNumerics(; dt_physics_substep = 30.0f0)
    @test CA.column_physics_substeps(edmfx, num_30, 150.0f0) == 5
    num_inf = CA.AtmosNumerics(; dt_physics_substep = Inf)
    @test CA.column_physics_substeps(edmfx, num_inf, 3600.0f0) == 1

    @test_throws ErrorException CA.AtmosNumerics(; dt_physics_substep = 0)
    @test_throws ErrorException CA.AtmosNumerics(; dt_physics_substep = -60)

    # `dt_microphysics_substep` (default `180 s`) decouples microphysics cadence
    # from `dt_physics_substep` via an integer stride (`nothing` gives stride 1).
    @test num.dt_microphysics_substep == 180
    @test CA.time_to_seconds(
        CA.default_config_dict()["dt_microphysics_substep"],
    ) == num.dt_microphysics_substep
    @test CA.microphysics_substep_stride(num, 360.0f0, 4) == 2
    @test CA.microphysics_substeps(num, 360.0f0, 4) == 2
    num_mnothing = CA.AtmosNumerics(; dt_microphysics_substep = nothing)
    @test isnothing(num_mnothing.dt_microphysics_substep)
    @test CA.microphysics_substep_stride(num_mnothing, 360.0f0, 4) == 1
    @test CA.microphysics_substeps(num_mnothing, 360.0f0, 4) == 4
    num_m180 = CA.AtmosNumerics(; dt_microphysics_substep = 180.0f0)
    @test CA.microphysics_substep_stride(num_m180, 360.0f0, 4) == 2
    @test CA.microphysics_substeps(num_m180, 360.0f0, 4) == 2
    @test CA.microphysics_substep_stride(num_m180, 270.0f0, 3) == 2
    @test CA.microphysics_substeps(num_m180, 270.0f0, 3) == 2
    @test CA.microphysics_substep_stride(num_m180, 360.0f0, 1) == 1
    @test CA.microphysics_substeps(num_m180, 360.0f0, 1) == 1
    # Stride bounds every interval by `max(Δt_sub, dt_microphysics_substep)`:
    # Δt = 400 s, n_sub = 5 (Δt_sub = 80 s), dt_micro = 150 s => stride = 1.
    num_m150 = CA.AtmosNumerics(; dt_microphysics_substep = 150.0f0)
    @test CA.microphysics_substep_stride(num_m150, 400.0f0, 5) == 1
    @test CA.microphysics_substeps(num_m150, 400.0f0, 5) == 5
    # Values below `Δt_sub` clamp to stride 1 (one call per column substep).
    num_m30 = CA.AtmosNumerics(; dt_microphysics_substep = 30.0f0)
    @test CA.microphysics_substep_stride(num_m30, 360.0f0, 4) == 1
    @test CA.microphysics_substeps(num_m30, 360.0f0, 4) == 4
    num_minf = CA.AtmosNumerics(; dt_microphysics_substep = Inf)
    @test CA.microphysics_substep_stride(num_minf, 360.0f0, 4) == 4
    @test CA.microphysics_substeps(num_minf, 360.0f0, 4) == 1
    # Pure stride spans always sum to `n_sub` and never exceed `stride`.
    for (Δt_c, n_c, dt_m) in (
        (360.0f0, 4, 180.0f0),
        (270.0f0, 3, 180.0f0),
        (400.0f0, 5, 150.0f0),
        (360.0f0, 4, 270.0f0),
        (360.0f0, 4, 30.0f0),
        (360.0f0, 4, Inf32),
    )
        s = CA.microphysics_substep_stride(
            CA.AtmosNumerics(; dt_microphysics_substep = dt_m), Δt_c, n_c,
        )
        spans = [
            m - s * fld(m - 1, s) for
            m in 1:n_c if (m % s == 0 || m == n_c)
        ]
        @test sum(spans) == n_c
        @test maximum(spans) == s
        @test maximum(spans) * (Δt_c / Float32(n_c)) <=
              max(Δt_c / Float32(n_c), dt_m)
    end
    # Bare numeric YAML values and `nothing` for `dt_microphysics_substep` and
    # bare numeric `dt_physics_substep` pass through `override_default_config`
    # and `get_numerics` alongside unit strings.
    cfg_num = CA.override_default_config(
        Dict("dt_microphysics_substep" => 180, "dt_physics_substep" => 90),
    )
    @test CA.get_numerics(cfg_num, Float32).dt_microphysics_substep == 180.0f0
    @test CA.get_numerics(cfg_num, Float32).dt_physics_substep == 90.0f0
    cfg_null = CA.override_default_config(
        Dict("dt_microphysics_substep" => nothing),
    )
    @test isnothing(CA.get_numerics(cfg_null, Float32).dt_microphysics_substep)
    @test_throws ErrorException CA.AtmosNumerics(; dt_microphysics_substep = 0)
    @test_throws ErrorException CA.AtmosNumerics(; dt_microphysics_substep = -30)

    # Column water repair switch (type-parameterized on `AtmosNumerics`).
    @test CA.AtmosNumerics().column_water_repair === Val(true)
    num_no_repair = CA.AtmosNumerics(; column_water_repair = false)
    @test num_no_repair.column_water_repair === Val(false)
    @test typeof(num_no_repair) != typeof(CA.AtmosNumerics())
    @test CA.AtmosNumerics(; column_water_repair = Val(false)).column_water_repair ===
          Val(false)
    @test_throws TypeError CA.AtmosNumerics(; column_water_repair = :downward)
    @test CA.get_numerics(
        CA.override_default_config(Dict("column_water_repair" => true)),
        Float32,
    ).column_water_repair === Val(true)
    @test CA.get_numerics(
        CA.override_default_config(Dict("column_water_repair" => false)),
        Float32,
    ).column_water_repair === Val(false)
    @test CA.AtmosModel(CA.ColumnGrid(Float32); numerics = num_no_repair).numerics.column_water_repair ===
          Val(false)

    preset_edmf = CA.Presets.prognostic_edmf()
    @test preset_edmf.edmfx_model.updraft_picard_rounds ==
          CA.default_config_dict()["edmfx_updraft_picard_rounds"]

    # Column-physics splitting: default, symbols, strings, and the config key.
    @test CA.AtmosNumerics().column_physics_splitting === CA.StrangColumnSplitting()
    @test CA.get_numerics(
        CA.default_config_dict(),
        Float32,
    ).column_physics_splitting === CA.StrangColumnSplitting()
    @test CA.AtmosNumerics(;
        column_physics_splitting = :lie,
    ).column_physics_splitting === CA.LieColumnSplitting()
    @test CA.AtmosNumerics(;
        column_physics_splitting = "lie",
    ).column_physics_splitting === CA.LieColumnSplitting()
    @test CA.AtmosNumerics(;
        column_physics_splitting = :strang,
    ).column_physics_splitting === CA.StrangColumnSplitting()
    @test CA.AtmosNumerics(;
        column_physics_splitting = "strang",
    ).column_physics_splitting === CA.StrangColumnSplitting()
    @test_throws ErrorException CA.AtmosNumerics(;
        column_physics_splitting = :unknown,
    )
    @test CA.get_numerics(
        CA.override_default_config(Dict("column_physics_splitting" => "lie")),
        Float32,
    ).column_physics_splitting === CA.LieColumnSplitting()
    @test CA.get_numerics(
        CA.override_default_config(Dict("column_physics_splitting" => "strang")),
        Float32,
    ).column_physics_splitting === CA.StrangColumnSplitting()
end

@testset "Removed config keys" begin
    defaults = CA.default_config_dict()
    for key in (
        "implicit_diffusion",
        "approximate_linear_solve_iters",
        "max_newton_iters_ode",
        "update_jacobian_every",
        "update_cache_every",
        "update_constrain_state_every",
        "implicit_microphysics",
        "microphysics_n_substeps",
        "microphysics_n_substeps_quadrature",
    )
        @test !haskey(defaults, key)
    end
    # Configurations that still set a removed key, such as the ClimaCoupler AMIP
    # configurations, load with the unused-key warning.
    @test_logs (:warn, r"unused keys") match_mode = :any CA.override_default_config(
        Dict("implicit_diffusion" => true),
    )
end

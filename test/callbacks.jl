using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaTimeSteppers as CTS

testfun!() = π
cb_default = CA.call_every_n_steps(testfun!;)
test_nsteps = 999
test_dt = 1
test_tend = 999.0

cb_1 = CA.call_every_n_steps(
    testfun!,
    test_nsteps;
    skip_first = false,
    call_at_end = false,
    condition = nothing,
)
cb_2 =
    CA.call_every_dt(testfun!, test_dt; skip_first = false, call_at_end = false)
cb_3 = CA.callback_from_affect(cb_2.affect!)
cb_4 = CA.call_every_n_steps(
    testfun!,
    3;
    skip_first = false,
    call_at_end = false,
    condition = nothing,
)
cb_set = CTS.CallbackSet(cb_1, cb_2, cb_4)

@testset "Simple default callback" begin
    @test cb_default.condition.n == 1
    @test cb_default.affect!.f!() == π
end

# per n steps
@testset "Every n-steps callback" begin
    @test cb_1.initialize.skip_first == false
    @test cb_1.condition.n == test_nsteps
    @test cb_1.affect!.f!() == π
    @test_throws AssertionError CA.call_every_n_steps(
        testfun!,
        Inf;
        skip_first = false,
        call_at_end = false,
    )
end

# per dt interval
@testset "Dt interval callback" begin
    @test cb_2 isa CTS.DiscreteCallback
    @test cb_2.affect!.dt == test_dt
    @test cb_2.affect!.cb!.f!() == π
    @test_throws AssertionError CA.call_every_dt(
        testfun!,
        Inf;
        skip_first = false,
        call_at_end = false,
    )
end

@testset "Atmos callbacks and callback sets" begin
    # atmoscallbacks from discrete callbacks
    @test cb_3.f!() == π
    atmos_cbs = CA.atmos_callbacks(cb_set)
    # test against expected callback outcomes
    tspan = [0, test_tend]
    @test CA.n_expected_calls(cb_set, test_dt, tspan)[2] == test_tend
    @test CA.n_steps_per_cycle_per_cb(cb_set, test_dt) ==
          [test_nsteps; test_dt; 3]
end

@testset "check_nans callback" begin
    ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    domain = CA.Domains.IntervalDomain(
        CA.Geometry.ZPoint(0.0),
        CA.Geometry.ZPoint(1000.0);
        boundary_names = (:bottom, :top),
    )
    mesh = CA.ClimaCore.Meshes.IntervalMesh(domain; nelems = 10)
    topo = CA.Topologies.IntervalTopology(ctx, mesh)
    cs = CA.Spaces.CenterFiniteDifferenceSpace(topo)
    fs = CA.Spaces.FaceFiniteDifferenceSpace(cs)
    c_field = CA.Fields.Field(
        NamedTuple{
            (:ρ, :sgsʲs),
            Tuple{
                Float64,
                Tuple{NamedTuple{(:ρa, :mse), Tuple{Float64, Float64}}},
            },
        },
        cs,
    )
    f_field = CA.Fields.Field(
        NamedTuple{
            (:u₃, :sgsʲs),
            Tuple{Float64, Tuple{NamedTuple{(:u₃,), Tuple{Float64}}}},
        },
        fs,
    )
    Y = CA.Fields.FieldVector(; c = c_field, f = f_field)
    fill!(parent(Y), 1.0)
    integrator = (; u = Y, t = 120.0)
    @test isnothing(CA.check_nans(integrator))
    @test (@allocated CA.check_nans(integrator)) == 0
    parent(Y.c.sgsʲs.:(1).mse)[3] = NaN
    @test_logs (:error, r"Y\.c\.sgsʲs:") (:error, r"Y\.c\.sgsʲs\.:\(1\)\.mse:") @test_throws ErrorException(
        "Found a non-finite value",
    ) CA.check_nans(integrator)
    # `Inf` and `-Inf` without any `NaN` also stop the run.
    fill!(parent(Y), 1.0)
    parent(Y.c.ρ)[2] = Inf
    @test_logs (:error, r"Y\.c\.ρ: 1 / ") @test_throws ErrorException(
        "Found a non-finite value",
    ) CA.check_nans(integrator)
    fill!(parent(Y), 1.0)
    parent(Y.c.sgsʲs.:(1).mse)[3] = -Inf
    @test_logs (:error, r"Y\.c\.sgsʲs: 1 / ") (:error, r"Y\.c\.sgsʲs\.:\(1\)\.mse: 1 / ") @test_throws ErrorException(
        "Found a non-finite value",
    ) CA.check_nans(integrator)
end

@testset "Restart after a crash" begin
    base_output_dir = mktempdir()
    simulation = CA.AtmosSimulation(
        CA.AtmosModel(CA.ColumnGrid(Float64; z_elem = 10));
        dt = 10,
        t_end = 120,
        checkpoint_frequency = 30,
        callback_kwargs = (; check_nan_every = 0),
        output_dir = base_output_dir,
        diagnostics = CA.DiagnosticsConfig(; default = false),
    )
    (; integrator, output_dir) = simulation
    foreach(_ -> CTS.step!(integrator), 1:4)
    parent(integrator.u.c.ρ)[2] = Inf
    results = @test_logs (:error, r"simulation crashed") match_mode = :any CA.solve_atmos!(
        simulation,
    )
    @test results.ret_code == :simulation_crashed
    # The run stops before the checkpoint at 60 s.
    @test filter(endswith(".hdf5"), readdir(output_dir)) ==
          ["crash_day0.60.hdf5", "day0.30.hdf5"]
    @test CA.auto_detect_restart_file(
        CA.OutputPathGenerator.ActiveLinkStyle(),
        base_output_dir,
    ) == joinpath(base_output_dir, "output_0000", "day0.30.hdf5")
end

# query functions

@testset "Warning when a drag interval is not a whole number of steps" begin
    @test_logs (:warn, r"not a whole number") CA.warn_if_not_whole_steps(
        "dt_nogw", "400secs", 120.0,
    )
    @test_logs (:warn, r"shorter than") CA.warn_if_not_whole_steps(
        "dt_nogw", "60secs", 120.0,
    )
    @test_logs CA.warn_if_not_whole_steps("dt_nogw", "360secs", 120.0)
    @test_logs CA.warn_if_not_whole_steps("dt_nogw", "Inf", 120.0)
end

@testset "Graceful exit request file" begin
    output_dir = joinpath(mktempdir(), "graceful_exit_test")
    file = joinpath(output_dir, "graceful_exit.dat")
    # The first read creates the file holding `0`.
    @test CA.read_graceful_exit_request(output_dir) === false
    @test read(file, String) == "0"
    write(file, "1")
    @test CA.read_graceful_exit_request(output_dir) === true
    # Unparsable contents are reset to `0`.
    write(file, "x")
    @test CA.read_graceful_exit_request(output_dir) === false
    @test read(file, String) == "0"
end

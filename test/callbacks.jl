using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaTimeSteppers as CTS
import ClimaUtilities.TimeManager: ITime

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
        "Found NaN",
    ) CA.check_nans(integrator)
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

@testset "User callbacks of an AtmosSimulation" begin
    model = CA.AtmosModel(CA.ColumnGrid(Float64; z_elem = 10))
    build(; kwargs...) = CA.AtmosSimulation(
        model;
        dt = 10,
        t_end = 60,
        output_dir = mktempdir(),
        diagnostics = CA.DiagnosticsConfig(; default = false),
        kwargs...,
    )
    # Without the last callback, which `CTS.init` adds to save the solution
    callbacks_of(simulation) =
        simulation.integrator.callback.discrete_callbacks[1:(end - 1)]
    n_calls = Ref(0)
    user_callback = CA.call_every_n_steps(_ -> n_calls[] += 1; skip_first = true)
    n_default = length(callbacks_of(build(; callbacks = nothing)))
    @test n_default > 0

    # The callback of the user runs after the default ones.
    for callbacks in (user_callback, (user_callback,), CTS.CallbackSet(user_callback))
        simulation = build(; callbacks)
        @test length(callbacks_of(simulation)) == n_default + 1
        @test last(callbacks_of(simulation)) === user_callback
        n_calls[] = 0
        CTS.step!(simulation.integrator)
        @test n_calls[] == 1
    end
    # Several user callbacks keep their order.
    other_callback = CA.call_every_n_steps(Returns(nothing); skip_first = true)
    simulation = build(; callbacks = [user_callback, other_callback])
    @test callbacks_of(simulation)[(end - 1):end] == (user_callback, other_callback)

    @test callbacks_of(build(; default_callbacks = false, callbacks = user_callback)) ==
          (user_callback,)

    config = CA.AtmosConfig(
        Dict(
            "config" => "column", "initial_condition" => "DecayingProfile",
            "z_elem" => 10, "z_stretch" => false, "output_default_diagnostics" => false,
            "output_dir" => mktempdir(),
        );
        job_id = "user_callbacks",
    )
    simulation = CA.AtmosSimulation(config; callbacks = user_callback)
    @test last(callbacks_of(simulation)) === user_callback

    # The times of the calls in six steps of 10 s, and the integrator after them
    function call_times(interval; kwargs...)
        times = Float64[]
        record_time = CA.call_every_dt(
            integrator -> push!(times, float(integrator.t)), interval;
            skip_first = true, kwargs...,
        )
        (; integrator) = build(; default_callbacks = false, callbacks = record_time)
        foreach(_ -> CTS.step!(integrator), 1:6)
        return times, integrator
    end
    # An interval in seconds, or as an `ITime` without an epoch
    for interval in (20, 20.0, ITime(20))
        times, integrator = call_times(interval)
        @test times == [20, 40, 60]
        @test CA.n_expected_calls(integrator) == [3]
        @test CA.n_steps_per_cycle(integrator) == 2
    end
    # An interval of 2.5 steps, with a last call at the end of the simulation
    @test first(call_times(25; call_at_end = true)) == [30, 50, 60]
end

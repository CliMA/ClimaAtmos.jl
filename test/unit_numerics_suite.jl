#=
Unit tests of the numerics suite's pure functions (no simulations).

julia --project=.buildkite test/unit_numerics_suite.jl
=#
using Test
import Random
import YAML

include(joinpath(@__DIR__, "..", "numerics", "metrics.jl"))
import .NumericsMetrics as NM

@testset "Numerics suite" begin
    @testset "Durations and labels" begin
        @test NM.parse_seconds("7.5secs") == 7.5
        @test NM.parse_seconds("1.5hours") == 5400
        @test NM.parse_seconds("2days") == 172800
        @test NM.parse_seconds("Inf") == Inf
        @test NM.parse_seconds(30) == 30.0
        @test_throws ErrorException NM.parse_seconds("3 hours")
        @test NM.seconds_string(120.0) == "120secs"
        @test NM.seconds_string(1.875) == "1.875secs"
        @test NM.parse_seconds(NM.seconds_string(0.625)) == 0.625
        @test NM.dt_tag(120.0) == "120"
        @test NM.dt_tag(7.5) == "7.5"
    end

    @testset "Experiment definitions" begin
        suite = NM.load_suite()
        @test !isempty(NM.experiment_names(suite))
        repo = dirname(@__DIR__)
        # Every config file exists and every override is a key of the default config,
        # so that a renamed key cannot silently drop out of the suite.
        schema = keys(
            YAML.load_file(
                joinpath(repo, "config", "default_configs", "default_config.yml"),
            ),
        )
        for name in NM.experiment_names(suite)
            spec = NM.experiment_spec(suite, name)
            @test spec["name"] == name
            entries = Any[]
            haskey(spec, "config_files") &&
                push!(entries, (spec["config_files"], spec["overrides"]))
            for (kind, a) in spec["analyses"]
                @test kind in ("convergence", "step_map", "rest_state")
                haskey(a, "config_files") &&
                    push!(entries, (a["config_files"], a["overrides"]))
                for v in values(get(a, "variants", Dict()))
                    push!(entries, (v["config_files"], v["overrides"]))
                end
                if kind == "convergence"
                    ladder = a["ladder"]
                    @test issorted(ladder)
                    @test a["reference_dt"] < minimum(ladder)
                    @test "dt" in a["refine_with_dt"]
                    # The window is the largest ladder step and a whole number of
                    # steps at every step size.
                    @test a["window"] == maximum(ladder)
                    for dt in [ladder; a["reference_dt"]; a["production_dt"]]
                        @test isinteger(a["window"] / dt)
                    end
                    t_end = NM.parse_seconds(spec["overrides"]["t_end"])
                    w = NM.parse_seconds.(spec["averaging_window"])
                    @test w[1] < w[2] <= t_end
                    for st in a["statistics"]
                        @test st["kind"] in ("scalar", "profile")
                    end
                    names = [st["name"] for st in a["statistics"]]
                    for feat in [get(a, "features", []); get(a, "extra_features", [])]
                        @test feat["statistic"] in names
                        @test feat["kind"] in (
                            "max", "time_of_max", "height_of_max", "top_max",
                            "time_top_reaches", "time_exceeds",
                        )
                    end
                    for t in NM.parse_seconds.(a["start_times"])
                        @test isinteger(t / a["production_dt"])
                        @test t + a["window"] <= t_end
                    end
                end
            end
            @test !isempty(entries)
            for (files, overrides) in entries
                for f in files
                    @test isfile(joinpath(repo, f))
                end
                for k in keys(overrides)
                    @test k in schema
                end
            end
        end
        # The Buildkite pipeline runs one step per experiment.
        text = read(joinpath(repo, ".buildkite", "full_pipeline.yml"), String)
        in_pipeline = sort(
            unique([
                m.captures[1] for m in eachmatch(
                    r"numerics/run_suite\.jl[^\n\"]*--experiment ([a-z0-9_]+)", text,
                )
            ]),
        )
        @test in_pipeline == NM.experiment_names(suite)
        for gate in suite["gates"]
            @test gate["check"] in ("true", "max", "min", "no_increase", "no_decrease")
            @test gate["mode"] in ("enforce", "warn", "report")
        end
    end

    @testset "Window means" begin
        t = collect(600.0:600.0:3600.0)
        v = collect(1.0:6.0)
        @test NM.window_mean(t, v, (1800.0, 3600.0)) ≈ 5.0
        @test NM.window_mean(t, [v v .+ 1], (1800.0, 3600.0)) ≈ [5.0, 6.0]
        @test isnothing(NM.window_mean(t, v, (4000.0, 5000.0)))
    end

    @testset "Features of a time series or time-height field" begin
        t = [0.0, 600.0, 1200.0, 1800.0]
        z = [100.0, 300.0, 500.0]
        # an updraft area that rises, then shrinks
        a = [
            0.1 0.0 0.0
            0.1 0.05 0.0
            0.1 0.08 0.02
            0.0 0.0 0.0
        ]
        f(kind; kw...) =
            Dict{String, Any}("kind" => kind, (string(k) => v for (k, v) in kw)...)
        @test first(NM.feature_value(f("max"), t, z, a)) == 0.1
        @test first(NM.feature_value(f("height_of_max"), t, z, a)) == 100.0
        @test first(NM.feature_value(f("time_of_max"), t, nothing, [1.0, 3.0, 2.0, 0.0])) ==
              600.0
        value, tops = NM.feature_value(f("top_max"; threshold = 1e-3), t, z, a)
        @test value == 500.0
        @test isequal(tops, [100.0, 300.0, 500.0, NaN])
        @test first(
            NM.feature_value(
                f("time_top_reaches"; threshold = 1e-3, height = 300.0),
                t,
                z,
                a,
            ),
        ) == 600.0
        # an event that never happens
        @test isnan(
            first(
                NM.feature_value(
                    f("time_top_reaches"; threshold = 1e-3, height = 1000.0),
                    t,
                    z,
                    a,
                ),
            ),
        )
        # rain onset from a negative (downward) flux
        @test first(
            NM.feature_value(
                f("time_exceeds"; threshold = 1e-5),
                t,
                nothing,
                [0.0, -1e-6, -2e-5, -3e-5],
            ),
        ) == 1200.0
        @test_throws ErrorException NM.feature_value(
            f("height_of_max"),
            t,
            nothing,
            [1.0, 2.0, 3.0, 4.0],
        )
    end

    @testset "Errors of state variables" begin
        names = ["c.ρ", "c.ρ", "c.ρe_tot", "c.ρe_tot", "c.sgsʲs.1.ρa", "c.sgsʲs.1.ρa"]
        groups = NM.variable_groups(names)
        @test groups["c.ρ"] == [1, 2] && groups["c.sgsʲs.1.ρa"] == [5, 6]
        y0 = [1.0, 1.0, 2.0, 2.0, 0.0, 0.0]
        ref = [1.0, 1.0, 2.0, 2.0, 0.0, 0.0]
        scales = NM.variable_scales(groups, y0, ref)
        @test scales["c.ρ"] == 1.0 && scales["c.ρe_tot"] == 2.0
        y = [1.1, 0.9, 2.0, 2.0, 0.0, 0.0]
        e = NM.variable_errors(y, ref, groups, scales)
        @test e["c.ρ"] ≈ 0.1
        @test e["c.ρe_tot"] == 0.0
        # a variable that is zero everywhere has no scale and no error
        @test !haskey(e, "c.sgsʲs.1.ρa")
        # the scale is the largest RMS over the states
        @test NM.variable_scales(groups, y0, [1.0, 1.0, 2.0, 2.0, 1.0, 1.0])["c.sgsʲs.1.ρa"] ==
              1.0
        # failed or non-finite runs
        @test all(isnan, values(NM.variable_errors(nothing, ref, groups, scales)))
        @test isnan(NM.variable_errors([NaN; y[2:end]], ref, groups, scales)["c.ρ"])
    end

    @testset "Observed order" begin
        dts = [7.5, 15, 30, 60, 120]
        for p in (1.0, 2.0)
            order, n = NM.observed_order(dts, 3e-4 .* dts .^ p)
            @test order ≈ p
            @test n == 5
        end
        # errors below twice the noise are not used
        errs = [1e-6, 2e-6, 0.03, 0.06, 0.12]
        order, n = NM.observed_order(dts, errs; noise = 1e-3)
        @test n == 3 && order ≈ 1
        order, n = NM.observed_order(dts, errs; noise = 0.02)
        @test isnan(order) && n == 2
        order, n = NM.observed_order(dts, [NaN, NaN, 1.0, 2.0, NaN])
        @test isnan(order)
    end

    @testset "Largest stable time step" begin
        ladder = [7.5, 15, 30, 60]
        @test NM.stable_max_dt(
            ladder,
            Dict(7.5 => true, 15 => true, 30 => false, 60 => true),
        ) == 15
        @test NM.stable_max_dt(ladder, Dict(dt => true for dt in ladder)) == 60
        @test NM.stable_max_dt(ladder, Dict(7.5 => false)) == 0
    end

    @testset "Atmosphere at rest: adjustment and drift" begin
        # (time, z): the initial state, the adjusted one, then a slow drift.
        w = [0.0 0.0; 2e-3 -1e-3; 1e-6 -2e-6; 0.0 3e-6]
        ta = [300.0 250.0; 298.3 250.1; 298.3 250.1; 298.32 250.1]
        m = NM.rest_state_metrics(w, ta)
        @test m["adjustment_max_abs_w"] == 2e-3
        @test m["adjustment_max_abs_dta"] ≈ 1.7
        @test m["max_abs_w"] == 3e-6
        @test m["max_abs_dta"] ≈ 0.02
        @test_throws ErrorException NM.rest_state_metrics(w[1:2, :], ta[1:2, :])
    end

    @testset "Water scales" begin
        scales = Dict("c.ρq_tot" => 1e-2, "c.ρq_icl" => 1e-20, "c.ρq_lcl" => 1e-4,
            "c.sgsʲs.1.q_tot" => 1e-2, "c.sgsʲs.1.q_icl" => 0.0, "c.ρ" => 1.0)
        f = NM.floor_water_scales(scales)
        @test f["c.ρq_icl"] ≈ 1e-6
        @test f["c.ρq_lcl"] == 1e-4
        @test f["c.sgsʲs.1.q_icl"] ≈ 1e-6
        @test f["c.ρq_tot"] == 1e-2 && f["c.ρ"] == 1.0
    end

    @testset "Lag-1 autocorrelation" begin
        nsteps = 200
        flip = [(-1.0)^k for k in 1:nsteps]
        smooth = sin.(range(0, 2π; length = nsteps))
        tiny = 1e-12 .* randn(Random.MersenneTwister(1), nsteps)
        r = NM.lag1_autocorrelation([flip smooth tiny])
        @test r[1] ≈ -1 atol = 0.02
        @test r[2] > 0.9
        @test isnan(r[3])
        m = NM.oscillation_metrics(r)
        @test m["fraction_negative"] == 0.5
        @test m["min_autocorr"] ≈ -1 atol = 0.02
        @test m["components"] == 2
    end

    @testset "JSON round trip" begin
        x = Dict(
            "a" => [1.0, NaN],
            "b" => Inf,
            "c" => 1.0 + 2.0im,
            "d" => (1, 2),
            "e" => :s,
        )
        mktempdir() do dir
            f = NM.write_json(joinpath(dir, "sub", "x.json"), x)
            y = NM.read_json(f)
            @test y["a"] == [1.0, nothing]
            @test isnothing(y["b"])
            @test y["c"] == Dict("re" => 1.0, "im" => 2.0)
            @test y["e"] == "s"
        end
    end

    @testset "Merging and flattening results" begin
        mktempdir() do dir
            f1 = NM.write_json(
                joinpath(dir, "a", NM.METRICS_FILENAME),
                Dict(
                    "commit" => "abc",
                    "experiments" => Dict("a" => Dict("metrics" => Dict("x" => 1.0)))),
            )
            f2 = NM.write_json(
                joinpath(dir, "b", NM.METRICS_FILENAME),
                Dict(
                    "commit" => "abc",
                    "experiments" => Dict("b" => Dict("metrics" => Dict("y.z" => 2.0))),
                ),
            )
            merged = NM.merge_results([f1, f2])
            @test merged["commit"] == "abc"
            @test NM.flat_metrics(merged) == Dict("a/x" => 1.0, "b/y.z" => 2.0)
        end
    end

    @testset "Gates" begin
        @test occursin(NM.glob_regex("*/lwp.err_production"), "bomex/lwp.err_production")
        @test !occursin(NM.glob_regex("*/lwp.err_production"), "bomex/lwpX.err_production")
        @test occursin(NM.glob_regex("budget/*_conservation"), "budget/energy_conservation")
        @test NM.noise_name("bomex/lwp.err_production") == "bomex/lwp.noise"

        current = Dict(
            "c/production.completed" => true,
            "c/reference.completed" => false,
            "c/lwp.err_production" => 0.12,
            "c/lwp.noise" => 0.01,
            "c/ta.err_production" => 0.5,
            "c/lwp.order" => 0.4,
            "c/lwp.value_reference" => 1.10,
            "budget/energy_conservation" => 1e-12,
        )
        baseline = Dict(
            "c/lwp.err_production" => 0.08,
            "c/lwp.noise" => 0.005,
            "c/ta.err_production" => 0.1,
            "c/lwp.order" => 0.9,
            "c/lwp.value_reference" => 1.0,
        )
        gates = [
            Dict("metric" => "*/*.completed", "check" => "true", "mode" => "enforce"),
            Dict("metric" => "*/*.err_production", "check" => "no_increase",
                "rel_tol" => 0.25,
                "noise_k" => 2.0, "mode" => "warn"),
            Dict(
                "metric" => "*/*.order",
                "check" => "min",
                "value" => 0.5,
                "mode" => "report",
            ),
            Dict(
                "metric" => "*/*.order",
                "check" => "no_decrease",
                "abs_tol" => 0.3,
                "mode" => "warn",
            ),
            Dict(
                "metric" => "budget/*_conservation",
                "check" => "max",
                "value" => 1e-10,
                "mode" => "enforce",
            ),
            Dict("metric" => "*/*.value_reference", "check" => "no_increase",
                "noise_k" => 3.0,
                "two_sided" => true, "mode" => "report"),
        ]
        results = NM.evaluate_gates(gates, current, baseline)
        get_result(metric, check) =
            only(filter(r -> r.metric == metric && r.check == check, results))
        @test get_result("c/production.completed", "true").status == :pass
        @test get_result("c/reference.completed", "true").status == :fail
        # 0.12 <= 0.08 * 1.25 + 2 * max(0.01, 0.005) = 0.12
        @test get_result("c/lwp.err_production", "no_increase").status == :pass
        # no noise metric for ta: 0.5 > 0.1 * 1.25
        @test get_result("c/ta.err_production", "no_increase").status == :fail
        @test get_result("c/lwp.order", "min").status == :fail
        @test get_result("c/lwp.order", "no_decrease").status == :fail
        @test get_result("budget/energy_conservation", "max").status == :pass
        # |1.10 - 1.0| = 0.1 > 3 * 0.01 * 1.0
        @test get_result("c/lwp.value_reference", "no_increase").status == :fail
        @test NM.exit_code(results) == 1

        # without a baseline, regression gates are not applicable
        results = NM.evaluate_gates(gates, current, nothing)
        @test get_result("c/lwp.err_production", "no_increase").status == :na
        # only warn and report failures: soft failure
        soft = filter(r -> r.mode != :enforce, NM.evaluate_gates(gates, current, baseline))
        @test NM.exit_code(soft) == 2
        @test NM.exit_code(filter(r -> r.mode == :report, soft)) == 0

        # how each gated metric compares with the baseline
        results = NM.evaluate_gates(gates, current, baseline)
        cs = Dict(c.metric => c.verdict for c in NM.changes(results))
        @test cs["c/ta.err_production"] == :worse
        @test cs["c/lwp.err_production"] == :same
        @test cs["c/lwp.order"] == :worse
        @test cs["c/lwp.value_reference"] == :changed
        @test cs["c/reference.completed"] == :worse
        better = NM.evaluate_gates(gates, Dict("c/ta.err_production" => 0.01),
            Dict("c/ta.err_production" => 0.1))
        @test only(NM.changes(better)).verdict == :better
        # an event that happens in only one of the two runs
        once = NM.evaluate_gates(gates, Dict("c/ta.err_production" => nothing),
            Dict("c/ta.err_production" => 0.1))
        @test only(once).status == :fail
        @test only(NM.changes(once)).verdict == :changed
        # a metric new in this build is not compared
        @test only(
            NM.evaluate_gates(gates, Dict("c/ta.err_production" => 0.1),
                Dict{String, Any}()),
        ).status == :na

        nested(flat) = Dict{String, Any}(
            "commit" => "0123456789",
            "experiments" => Dict{String, Any}(
                e => Dict{String, Any}(
                    "metrics" => Dict{String, Any}(
                        last(split(k, "/"; limit = 2)) => v for
                        (k, v) in flat if
                        startswith(k, "$e/")
                    ),
                    "data" => Dict{String, Any}(),
                    "timings" => Dict{String, Any}("convergence" => 600.0),
                ) for e in unique(first.(split.(collect(keys(flat)), "/")))
            ),
        )
        report = NM.report_markdown(results; current = nested(current),
            baseline = nested(baseline), baseline_label = "commit `abc`",
            figures = ["/x/c_convergence.png"], image = f ->
                "artifact://$(basename(f))")
        @test occursin("## Numerics suite: FAIL", report)
        @test occursin("| **c** | FAIL: runs", report)
        @test occursin("### Against the baseline", report)
        @test occursin("| WORSE | `c/ta.err_production` |", report)
        @test occursin("+400.0%", report) # ta.err_production against its baseline
        # failed gates, one line per gate
        @test occursin("- **FAIL** ", report)
        @test occursin("`c/reference.completed`", report)
        @test !occursin("🔴", report)
        summary = NM.report_markdown(results; current = nested(current),
            baseline = nothing, baseline_label = "none", details = false)
        @test !occursin("Against the baseline", summary)
        @test !occursin("Time-step convergence", summary)
    end

    @testset "Baseline discovery" begin
        mktempdir() do store
            rel = joinpath("reproducibility_bundle", "numerics_suite", NM.METRICS_FILENAME)
            @test isempty(NM.baseline_files(joinpath(store, "missing")))
            mkpath(joinpath(store, "no_numerics", "reproducibility_bundle"))
            old = NM.write_json(joinpath(store, "old", rel), Dict("commit" => "old"))
            sleep(1.1)
            new = NM.write_json(joinpath(store, "new", rel), Dict("commit" => "new"))
            @test NM.baseline_files(store) == [new, old]
        end
    end
end

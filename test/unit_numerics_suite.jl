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
        # Substep refinement caps substep keys at their configured/default maximum,
        # while `"dt"` always takes the requested step.
        @test NM.refined_dt_value("dt", 240, "60secs") == "240secs"
        @test NM.refined_dt_value("dt_physics_substep", 30, "90secs") == "30secs"
        @test NM.refined_dt_value("dt_physics_substep", 120, "90secs") == "90secs"
        @test NM.refined_dt_value("dt_microphysics_substep", 120, "180secs") == "120secs"
        @test NM.refined_dt_value("dt_microphysics_substep", 240, "180secs") == "180secs"
        @test NM.refined_dt_value("dt_physics_substep", 240, "Inf") == "240secs"
        @test isnothing(NM.refined_dt_value("dt_microphysics_substep", 60, nothing))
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
                    if haskey(a, "spinup_dt")
                        @test a["spinup_dt"] > 0
                        for t in NM.parse_seconds.(a["start_times"])
                            @test isinteger(t / a["spinup_dt"])
                        end
                    end
                end
                # The steps from the spun-up state end within the case.
                if kind == "step_map" && haskey(spec["analyses"], "convergence")
                    dt = spec["analyses"]["convergence"]["production_dt"]
                    @test NM.parse_seconds(a["spinup"]) + a["oscillation_steps"] * dt <=
                          NM.parse_seconds(spec["overrides"]["t_end"])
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

    @testset "Vertical mean of a profile" begin
        # layers bounded by the surface, the midpoints 12.5 and 40 m, and 80 m:
        # thicknesses 12.5, 27.5 and 40 m
        z = [5.0, 20.0, 60.0]
        @test NM.vertical_mean(z, [1.0, 1.0, 1.0]) ≈ 1
        @test NM.vertical_mean(z, [0.0, 0.0, 1.0]) ≈ 40 / 80
        @test NM.vertical_mean(z, [NaN, 1.0, 1.0]) ≈ 1
        @test NM.vertical_mean([100.0], [2.0]) == 2
    end

    @testset "Weights of the error norm" begin
        @test NM.weighted_rms([3.0, 4.0], [1.0, 0.0]) == 3.0
        @test NM.weighted_rms([3.0, 4.0], [0.0, 0.0]) == 0.0
        # two cell centers (a thin one and a thick one), three faces, and one draft
        names = [
            "c.ρ", "c.ρ", "c.sgsʲs.1.ρa", "c.sgsʲs.1.ρa", "c.sgsʲs.1.q_tot",
            "c.sgsʲs.1.q_tot", "f.sgsʲs.1.u₃.1", "f.sgsʲs.1.u₃.1", "f.sgsʲs.1.u₃.1",
        ]
        levels = [1, 2, 1, 2, 1, 2, 1, 2, 3]
        dz = [10.0, 90.0, 10.0, 90.0, 10.0, 90.0, 5.0, 50.0, 45.0]
        ref = [1.0, 1.0, 0.2, 0.0, 0.01, 0.01, 0.0, 1.0, 1.0]
        w = NM.entry_weights(names, levels, dz, ref)
        # grid-mean variables and the draft area: the layer thickness
        @test w[1:4] == dz[1:4]
        # draft scalars: times the draft's ρa; faces: the mean of the adjacent centers
        @test w[5:6] ≈ [10.0 * 0.2, 0.0]
        @test w[7:9] ≈ [5.0 * 0.2, 50.0 * 0.1, 0.0]
        groups = NM.variable_groups(names)
        scales = NM.variable_scales(groups, ref; weights = [w])
        # an error in the thin layer counts for its thickness, not for half the column
        e = NM.variable_errors([1.1; ref[2:end]], ref, groups, scales; weights = w)
        @test e["c.ρ"] ≈ 0.1 * sqrt(0.1)
        # an error where the draft has no area does not count
        e = NM.variable_errors([ref[1:5]; 1.0; ref[7:end]], ref, groups, scales;
            weights = w)
        @test e["c.sgsʲs.1.q_tot"] == 0.0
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
        # errors against a reference at dt_ref: C (dtᵖ − dt_refᵖ)
        ladder = [1.0, 2, 5, 15, 30, 60]
        for p in (0.5, 1.0, 2.0)
            errs = 3e-4 .* (ladder .^ p .- 0.5^p)
            # a plain slope overestimates the order
            @test first(NM.observed_order(ladder, errs)) > p + 0.05
            order, n = NM.observed_order(ladder, errs; dt_ref = 0.5)
            @test order ≈ p atol = 1e-6
            @test n == 6
        end
        # errors that do not decrease with the step: the plain slope
        @test first(NM.observed_order(ladder, 1 ./ ladder; dt_ref = 0.5)) ≈ -1
        # errors that barely decrease: no best fit inside the range, the plain slope
        flat = 1 .+ 0.01 .* log.(ladder)
        @test first(NM.observed_order(ladder, flat; dt_ref = 0.5)) ≈
              first(NM.observed_order(ladder, flat))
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

    @testset "Water and vertical-velocity scales" begin
        scales = Dict("c.ρq_tot" => 1e-2, "c.ρq_icl" => 1e-20, "c.ρq_lcl" => 1e-4,
            "c.sgsʲs.1.q_tot" => 1e-2, "c.sgsʲs.1.q_icl" => 0.0, "c.ρ" => 1.0,
            "f.u₃.1" => 3e-5, "f.sgsʲs.1.u₃.1" => 0.0)
        f = NM.floor_water_scales(scales)
        @test f["c.ρq_icl"] ≈ 1e-6
        @test f["c.ρq_lcl"] == 1e-4
        @test f["c.sgsʲs.1.q_icl"] ≈ 1e-6
        @test f["c.ρq_tot"] == 1e-2 && f["c.ρ"] == 1.0
        fv = NM.floor_vertical_velocity_scale(f)
        @test fv["f.u₃.1"] == 1e-2
        @test fv["f.sgsʲs.1.u₃.1"] == 0.0
        @test NM.floor_vertical_velocity_scale(Dict("f.u₃.1" => 0.5))["f.u₃.1"] == 0.5
    end

    @testset "Water non-negativity minima" begin
        # Dry column: no water metrics emitted
        dry_groups = NM.variable_groups(["c.ρ", "c.ρ", "c.ρe_tot", "c.ρe_tot"])
        @test isempty(NM.water_minima(dry_groups, [1.0, 1.0, 2.0, 2.0]))

        # 0M column (c.ρq_tot only, no prognostic condensates)
        eq_groups = NM.variable_groups(["c.ρ", "c.ρ", "c.ρq_tot", "c.ρq_tot"])
        m0 = NM.water_minima(eq_groups, [1.0, 0.5, 0.01, -1e-6])
        @test m0["min_q_tot"] ≈ -2e-6
        @test m0["min_q_vap"] ≈ -2e-6
        @test !haskey(m0, "min_condensate")

        # 1M column across multiple states (including `nothing` failed run)
        m1_groups = NM.variable_groups([
            "c.ρ", "c.ρ",
            "c.ρq_tot", "c.ρq_tot",
            "c.ρq_lcl", "c.ρq_lcl",
            "c.ρq_rai", "c.ρq_rai",
        ])
        y1 = [1.0, 0.5, 0.01, 0.002, 0.002, 0.0015, 0.001, 0.001]
        # Level 2 in y1 has q_tot = 0.004, q_lcl = 0.003, q_rai = 0.002 -> q_vap = -0.001
        y2 = [1.0, 0.5, 0.005, 0.003, -1e-5, 0.0, 0.0, 0.0]
        m1 = NM.water_minima(m1_groups, y1, nothing, y2)
        @test m1["min_q_tot"] ≈ 0.004
        @test m1["min_q_vap"] ≈ -0.001
        @test m1["min_condensate"] ≈ -1e-5

        # All failed (`nothing`) or non-finite entries -> NaN
        m_none = NM.water_minima(m1_groups, nothing)
        @test isnan(m_none["min_q_tot"]) &&
              isnan(m_none["min_q_vap"]) &&
              isnan(m_none["min_condensate"])
        y_nan = copy(y2);
        y_nan[5] = NaN
        m_nan = NM.water_minima(m1_groups, y_nan)
        @test isnan(m_nan["min_condensate"]) && isnan(m_nan["min_q_vap"])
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
        # a run that does not complete on the baseline either does not fail the build
        both = NM.evaluate_gates(
            [Dict("metric" => "*/*.completed", "check" => "true", "mode" => "enforce")],
            Dict("c/full.completed" => false), Dict("c/full.completed" => false))
        @test only(both).status == :fail
        @test NM.exit_code(both) == 0
        @test NM.exit_code(
            NM.evaluate_gates(
                [Dict("metric" => "*/*.completed", "check" => "true", "mode" => "enforce")],
                Dict("c/full.completed" => false), Dict("c/full.completed" => true)),
        ) == 1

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
        @test NM.relative_change(1.0, 1e-8) == "+1.0e+10%"
        # Floating-point noise below the suite's abs_tol floors is neither WORSE nor BETTER
        suite_gates = NM.load_suite()["gates"]
        noise_results = NM.evaluate_gates(
            suite_gates,
            Dict(
                "rico/c.ρq_icl.err_production" => 1.7e-26,
                "rico/c.ρq_icl.float32_err" => 1.0e-24,
                "rest_state/dry_3h.adjustment_max_abs_w" => 1.0e-14,
            ),
            Dict(
                "rico/c.ρq_icl.err_production" => 5.4e-110,
                "rico/c.ρq_icl.float32_err" => 1.0e-30,
                "rest_state/dry_3h.adjustment_max_abs_w" => 1.0e-16,
            ),
        )
        @test all(r -> r.status == :pass, noise_results)
        @test all(c -> c.verdict == :same, NM.changes(noise_results))
        # Water non-negativity gates pass at zero/roundoff and warn on real negativity
        water_gates = NM.evaluate_gates(
            suite_gates,
            Dict(
                "bomex/convergence.min_q_tot" => 1e-4,
                "bomex/convergence.min_q_vap" => -1e-16,
                "bomex/convergence.min_condensate" => -1e-6,
                "bomex/robustness.min_q_vap" => -5e-6,
            ),
            nothing,
        )
        wg = Dict(r.metric => r.status for r in water_gates)
        @test wg["bomex/convergence.min_q_tot"] == :pass
        @test wg["bomex/convergence.min_q_vap"] == :pass
        @test wg["bomex/convergence.min_condensate"] == :fail
        @test wg["bomex/robustness.min_q_vap"] == :fail
        # failed gates, one line per gate
        @test occursin("- **FAIL** ", report)
        @test occursin("`c/reference.completed`", report)
        @test !occursin("🔴", report)
        summary = NM.report_markdown(results; current = nested(current),
            baseline = nothing, baseline_label = "none", details = false)
        @test !occursin("Against the baseline", summary)
        @test !occursin("Time-step convergence", summary)

        # the smallest lag-1 autocorrelations: in the summary table and their section
        osc = nested(current)
        exp = osc["experiments"]["c"]
        exp["metrics"]["oscillation.fraction_negative"] = 0.0
        exp["metrics"]["oscillation.min_autocorr"] = -0.499
        exp["metrics"]["oscillation.components"] = 670
        exp["metrics"]["convergence.min_q_tot"] = 1.2e-4
        exp["metrics"]["convergence.min_q_vap"] = 1.0e-4
        exp["metrics"]["convergence.min_condensate"] = 0.0
        exp["metrics"]["robustness.finite_fraction"] = 1.0
        exp["metrics"]["robustness.max_rel_dry_mass_change"] = 1.0e-7
        exp["metrics"]["robustness.min_q_tot"] = 1.1e-4
        exp["metrics"]["robustness.min_q_vap"] = 9.0e-5
        exp["metrics"]["robustness.min_condensate"] = 0.0
        exp["data"]["convergence"] = Dict{String, Any}(
            "ladder" => [1.0, 2.0, 5.0],
            "reference_dt" => 0.5,
            "spinup_dt" => 5.0,
            "production_dt" => 120.0,
            "window" => 240.0,
            "start_times" => [3600.0, 10800.0],
        )
        exp["data"]["step_map"] = Dict{String, Any}(
            "oscillation" => [
                Dict("variable" => "f.u₃.1", "level" => 42, "r" => -0.499),
                Dict("variable" => "c.ρ", "level" => 3, "r" => -0.2),
            ],
        )
        report = NM.report_markdown(results; current = osc, baseline = nothing,
            baseline_label = "none")
        @test occursin("| -0.499 (`f.u₃.1` L42) |", report)
        @test occursin("spun up at dt = 5 s", report)
        @test occursin("**Water non-negativity (kg/kg):**", report)
        @test occursin("water minima [kg/kg]:", report)
        @test occursin("### Steps from the spun-up state", report)
        @test occursin("| `c.ρ` | 3 | -0.2 |", report)
    end

    @testset "Baseline discovery" begin
        mktempdir() do repo
            git(args...) = run(`git -C $repo $args`)
            git("init", "-q", "-b", "main")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.com")
            git("commit", "-q", "--allow-empty", "-m", "init")

            # Missing branch returns empty
            @test isempty(
                NM.baseline_results_from_git(
                    repo;
                    ref_branch = "numerics-baselines",
                ),
            )

            git("checkout", "-q", "--orphan", "numerics-baselines")
            NM.write_json(joinpath(repo, NM.METRICS_FILENAME), Dict("commit" => "old"))
            git("add", NM.METRICS_FILENAME)
            git("commit", "-q", "-m", "publish old")
            NM.write_json(joinpath(repo, NM.METRICS_FILENAME), Dict("commit" => "new"))
            git("add", NM.METRICS_FILENAME)
            git("commit", "-q", "-m", "publish new")
            git("checkout", "-q", "main")

            found = NM.baseline_results_from_git(
                repo;
                ref_branch = "numerics-baselines",
            )
            @test [r["commit"] for r in found] == ["new", "old"]
            filtered = NM.baseline_candidates(
                nothing,
                "new";
                repo_dir = repo,
                ref_branch = "numerics-baselines",
            )
            @test [r["commit"] for r in filtered] == ["old"]
            @test isempty(NM.baseline_candidates(nothing, "new"; repo_dir = nothing))

            # Local --baseline file/dir still works
            local_file = NM.write_json(
                joinpath(repo, "local_metrics.json"),
                Dict("commit" => "local"),
            )
            @test [r["commit"] for r in NM.baseline_candidates(local_file, "other")] ==
                  ["local"]
        end
    end
end

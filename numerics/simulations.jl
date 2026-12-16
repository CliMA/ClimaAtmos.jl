"""
    NumericsSimulations

The analyses of the numerics suite that run ClimaAtmos: time-step convergence ladders,
step-to-step oscillations, robustness to perturbed states, and the atmosphere at rest. Every analysis goes through the public
configuration interface (`AtmosConfig`, `get_simulation`, `solve_atmos!`) and the
ClimaTimeSteppers integrator, so the same suite runs on any branch.
"""
module NumericsSimulations

import YAML
import Random
import NCDatasets
import Statistics: mean
import ClimaAtmos as CA
import ClimaTimeSteppers as CTS
import ClimaCore: Fields
import ClimaUtilities.TimeManager: ITime

include(joinpath(@__DIR__, "metrics.jl"))
import .NumericsMetrics as NM

const REPO_DIR = dirname(@__DIR__)

# ──────────────────────────────────────────────────────────────────────────────
# Configurations and runs
# ──────────────────────────────────────────────────────────────────────────────

"""
    case_config(config_files, overrides)

Configuration dictionary from repository config files (merged in order) and overrides.
"""
function case_config(config_files, overrides)
    cfg = Dict{String, Any}()
    for f in config_files
        merge!(cfg, YAML.load_file(joinpath(REPO_DIR, f); dicttype = Dict{String, Any}))
    end
    return merge!(cfg, Dict{String, Any}(string(k) => v for (k, v) in overrides))
end

const DEFAULT_CONFIG = Dict{String, Any}()
function default_config()
    isempty(DEFAULT_CONFIG) && merge!(DEFAULT_CONFIG, CA.default_config_dict())
    return DEFAULT_CONFIG
end

"""
    with_dt(cfg, dt, keys)

`cfg` with every key of `keys` that exists in this branch's configuration schema
refined to `dt`, capping substep keys (`key != "dt"`) at their configured or
default maximum (and leaving `nothing` unchanged). Returns the configuration and
the keys that were set.
"""
function with_dt(cfg, dt, keys)
    defaults = default_config()
    cfg = copy(cfg)
    set = String[]
    for k in keys
        haskey(defaults, k) || continue
        val = NM.refined_dt_value(k, dt, get(cfg, k, defaults[k]))
        isnothing(val) && continue
        cfg[k] = val
        push!(set, k)
    end
    return cfg, set
end

"""
    with_diagnostics(cfg, short_names, period; reduction = "average", compute_every = nothing)

`cfg` with only the diagnostics `short_names`, written every `period`: time averages
(sampled every step, or every `compute_every`), or instantaneous values with
`reduction = "inst"`.
"""
function with_diagnostics(
    cfg,
    short_names,
    period;
    reduction = "average",
    compute_every = nothing,
)
    spec = Dict{String, Any}("short_name" => collect(short_names), "period" => period)
    if reduction == "average"
        spec["reduction_time"] = "average"
        isnothing(compute_every) || (spec["compute_every"] = compute_every)
    end
    return merge(cfg, Dict{String, Any}("diagnostics" => [spec]))
end

without_diagnostics(cfg) = merge(cfg, Dict{String, Any}("diagnostics" => Any[]))

"""
    refresh_cache!(integrator)

Recompute the cached quantities of `integrator` from its state, as the timestepper does
at the end of every step. Needed after changing the state in place.
"""
refresh_cache!(integrator) =
    integrator.sol.prob.f.cache!(integrator.u, integrator.p, integrator.t)

"""
    peak_memory()

Peak resident memory of this process so far, for the log (a step killed by its memory
limit leaves no error, only the last of these lines).
"""
peak_memory() = "peak memory $(round(Sys.maxrss() / 2^30; digits = 1)) GiB"

"""
    run_simulation(cfg; job_id, output_dir, prepare! = nothing, timed = false)

Build and run a simulation; `prepare!(integrator)` runs before the first step. Returns
`(status, message, wall, step_wall, simulated, simulation, solution)` with `status` one
of `"completed"`, `"crashed"` (the model stopped before `t_end`, e.g. on a NaN check), or
`"error"` (it threw, with the error in `message`). With `timed`, the first step, which
compiles, is taken alone, and `step_wall` is the wall time of the other steps and
`simulated` the time they simulate, in seconds; both are `NaN` otherwise.
"""
function run_simulation(cfg; job_id, output_dir, prepare! = nothing, timed = false)
    cfg = merge(cfg, Dict{String, Any}("output_dir" => output_dir))
    rm(output_dir; recursive = true, force = true)
    mkpath(output_dir)
    start = time()
    simulation = nothing
    solution = nothing
    status = "completed"
    message = ""
    step_wall, simulated = NaN, NaN
    try
        simulation = CA.get_simulation(CA.AtmosConfig(cfg; job_id))
        @info "Numerics suite: $job_id built in $(round(time() - start; digits = 1)) s, $(peak_memory())"
        integ = simulation.integrator
        isnothing(prepare!) || prepare!(integ)
        timed && CTS.step!(integ)
        t1, step_start = float(integ.t), time()
        result = CA.solve_atmos!(simulation)
        timed && ((step_wall, simulated) = (time() - step_start, float(integ.t) - t1))
        solution = result.sol
        reached_end = float(simulation.integrator.t) >= float(simulation.t_end) - 1e-6
        finite = all(isfinite, parent(simulation.integrator.u.c))
        status =
            result.ret_code == :success && reached_end && finite ? "completed" : "crashed"
    catch err
        @error "Numerics suite: simulation $job_id failed" exception =
            (err, catch_backtrace())
        status = "error"
        message = first(sprint(showerror, err), 500)
    end
    wall = time() - start
    @info "Numerics suite: $job_id $status in $(round(wall; digits = 1)) s, $(peak_memory())"
    return (; status, message, wall, step_wall, simulated, simulation, solution)
end

# ──────────────────────────────────────────────────────────────────────────────
# Diagnostics output
# ──────────────────────────────────────────────────────────────────────────────

"""
    time_in_seconds(var)

Raw values of a NetCDF time variable converted to seconds from its `units` attribute
(`"seconds since ..."`, `"hours since ..."`, ...), without decoding them to dates.
"""
function time_in_seconds(var)
    raw = Float64.(Array(var.var))
    units = lowercase(get(var.attrib, "units", "seconds"))
    factor =
        startswith(units, "day") ? 86400.0 :
        startswith(units, "hour") ? 3600.0 :
        startswith(units, "minute") ? 60.0 : 1.0
    return raw .* factor
end

"""
    read_diagnostic(output_dir, short_name)

`(t, z, values)` of the NetCDF diagnostic `short_name` written under `output_dir`:
`values` is a vector over time for a scalar and a (time, z) matrix for a profile
(`z` is `nothing` for a scalar). Horizontal dimensions are averaged. `nothing` if no
file is found.
"""
function read_diagnostic(output_dir, short_name)
    files = String[]
    for (root, _, fs) in walkdir(output_dir), f in fs
        startswith(f, short_name * "_") && endswith(f, ".nc") &&
            push!(files, joinpath(root, f))
    end
    isempty(files) && return nothing
    NCDatasets.NCDataset(first(sort(files))) do nc
        var = nc[short_name]
        dims = collect(NCDatasets.dimnames(var))
        values = Float64.(coalesce.(Array(var), NaN))
        for d in ("x", "y", "lon", "lat")
            i = findfirst(==(d), dims)
            isnothing(i) && continue
            values = dropdims(mean(values; dims = i); dims = i)
            deleteat!(dims, i)
        end
        t = time_in_seconds(nc["time"])
        if "z" in dims
            z = Float64.(Array(nc["z"]))
            values = findfirst(==("time"), dims) == 1 ? values : permutedims(values)
            return (t, z, values)
        end
        return (t, nothing, vec(values))
    end
end

# ──────────────────────────────────────────────────────────────────────────────
# Convergence over a window from spun-up states
# ──────────────────────────────────────────────────────────────────────────────

"""
    spun_up_states(cfg, start_times; job_id, output_dir)

Run `cfg` and take its flattened state at every time of `start_times` (seconds, reached
exactly by whole steps). Returns the states (by start time), and the variable name and
level of every state entry (see [`component_names`](@ref)).
"""
function spun_up_states(cfg, start_times; job_id, output_dir)
    rm(output_dir; recursive = true, force = true)
    mkpath(output_dir)
    cfg = merge(
        without_diagnostics(cfg),
        Dict{String, Any}(
            "t_end" => NM.seconds_string(maximum(start_times)),
            "output_dir" => output_dir,
        ),
    )
    simulation = CA.get_simulation(CA.AtmosConfig(cfg; job_id))
    integ = simulation.integrator
    try
        states = Dict{Float64, Vector{Float64}}()
        for t in sort(start_times)
            while float(integ.t) < t - 1e-6
                try
                    CTS.step!(integ)
                catch err
                    error("Spin-up of $job_id crashed at ",
                        round(float(integ.t) / 3600; digits = 2), " h: ",
                        first(sprint(showerror, err), 300))
                end
            end
            float(integ.t) ≈ t || error("Spin-up of $job_id stepped past $t s.")
            y = get_flat!(zeros(state_length(integ.u)), integ.u)
            if !all(isfinite, y)
                names, levels = component_names(integ.u)
                bad = unique(names[.!isfinite.(y)])
                error("Spin-up of $job_id is not finite at $t s in $(join(bad, ", ")).")
            end
            states[t] = y
        end
        return states, component_names(integ.u)
    finally
        foreach(close, something(simulation.output_writers, ()))
    end
end

"""
    window_run(cfg, y, t_start, window; job_id, output_dir, on_step = nothing, quiet = false)

Build a fresh simulation of `cfg`, start it from the flattened state `y` at time
`t_start` in seconds (with its callbacks initialized there), and integrate it for
`window` seconds; `on_step(integrator, k)` runs after step `k`. A fresh simulation per run keeps
every run independent of the others' caches and callback state, so a run that fails
cannot affect the next one.

Returns `(; status, y, mass, wall, step_wall)`: the final flattened state, or `nothing`
if the run did not complete; the dry-air mass (see [`dry_mass`](@ref)) at the start and
end; the wall time of
the whole run and of its steps alone.
"""
function window_run(
    cfg,
    y,
    t_start,
    window;
    job_id,
    output_dir,
    on_step = nothing,
    quiet = false,
)
    rm(output_dir; recursive = true, force = true)
    mkpath(output_dir)
    cfg = merge(
        without_diagnostics(cfg),
        Dict{String, Any}(
            "t_end" => NM.seconds_string(t_start + window),
            "output_dir" => output_dir,
        ),
    )
    start = time()
    simulation = nothing
    status, y_end, mass, step_wall = "error", nothing, (NaN, NaN), NaN
    try
        simulation = CA.get_simulation(CA.AtmosConfig(cfg; job_id))
        integ = simulation.integrator
        status = "crashed"
        set_flat!(integ.u, y)
        t0 = integrator_time(integ, t_start)
        tf = integrator_time(integ, t_start + window)
        integ.t = t0
        refresh_cache!(integ)
        CTS.reinit!(integ, copy(integ.u); t0, tf)
        refresh_cache!(integ)
        mass0 = dry_mass(integ.u)
        step_start = time()
        k = 0
        while float(integ.t) < t_start + window - 1e-6
            CTS.step!(integ)
            k += 1
            isnothing(on_step) || on_step(integ, k)
        end
        step_wall = time() - step_start
        y_end = get_flat!(zeros(length(y)), integ.u)
        if all(isfinite, y_end)
            status = "completed"
            mass = (mass0, dry_mass(integ.u))
        else
            y_end = nothing
        end
    catch err
        quiet ||
            @error "Numerics suite: window run $job_id failed ($status)" exception =
                (err, catch_backtrace())
    finally
        isnothing(simulation) ||
            foreach(close, something(simulation.output_writers, ()))
    end
    wall = time() - start
    quiet ||
        @info "Numerics suite: $job_id $status in $(round(wall; digits = 1)) s, $(peak_memory())"
    return (; status, y = y_end, mass, wall, step_wall)
end

"""
    reference_run(cfg, start_times, statistics, features, averaging_window; job_id, output_dir)

Run the whole case of `cfg` (at the reference step) with 5-minute-mean diagnostics of
`statistics`, sampled every minute, and take its flattened state at every time of
`start_times`. A failure before the last start time is an error; a failure after it
is recorded as a `"crashed"` status, and the states are still returned.

Returns `(; status, states, names, levels, dz, stats, features, wall)`: the states by start
time; the variable name and level of every state entry; for every statistic, its time
series (scalars) and its mean over `averaging_window` (a profile for profiles); and the
value of every feature (see [`NumericsMetrics.feature_value`](@ref)).
"""
function reference_run(
    cfg,
    start_times,
    statistics,
    features,
    averaging_window;
    job_id,
    output_dir,
)
    rm(output_dir; recursive = true, force = true)
    mkpath(output_dir)
    short_names = unique([st["short_name"] for st in statistics])
    cfg = merge(
        with_diagnostics(cfg, short_names, "5mins"; compute_every = "1mins"),
        Dict{String, Any}("output_dir" => output_dir),
    )
    start = time()
    simulation = CA.get_simulation(CA.AtmosConfig(cfg; job_id))
    integ = simulation.integrator
    t_end = float(simulation.t_end)
    names, levels = component_names(integ.u)
    dz = entry_thickness(integ.u)
    states = Dict{Float64, Vector{Float64}}()
    status = "completed"
    try
        for t in sort(start_times)
            while float(integ.t) < t - 1e-6
                CTS.step!(integ)
            end
            float(integ.t) ≈ t || error("$job_id stepped past $t s.")
            y = get_flat!(zeros(length(names)), integ.u)
            if !all(isfinite, y)
                bad = unique(names[.!isfinite.(y)])
                error("$job_id is not finite at $t s in $(join(bad, ", ")).")
            end
            states[t] = y
        end
        try
            while float(integ.t) < t_end - 1e-6
                CTS.step!(integ)
            end
            all(isfinite, get_flat!(zeros(length(names)), integ.u)) || (status = "crashed")
        catch err
            @error "Numerics suite: $job_id stopped after the start states" exception =
                (err, catch_backtrace())
            status = "crashed"
        end
    finally
        foreach(close, something(simulation.output_writers, ()))
    end
    wall = time() - start
    @info "Numerics suite: $job_id $status in $(round(wall; digits = 1)) s, $(peak_memory())"

    stats = Dict{String, Any}()
    fields = Dict{String, Any}()
    for st in statistics
        d = read_diagnostic(output_dir, st["short_name"])
        isnothing(d) && continue
        t, z, v = d
        fields[st["name"]] = d
        stats[st["name"]] = Dict{String, Any}(
            "kind" => st["kind"], "units" => st["units"], "z" => z, "t" => t,
            "series" => isnothing(z) ? v : nothing,
            "mean" => NM.window_mean(t, v, averaging_window),
        )
    end
    feature_values = Dict{String, Any}()
    for f in features
        haskey(fields, f["statistic"]) || continue
        t, z, v = fields[f["statistic"]]
        value, series = NM.feature_value(f, t, z, v)
        feature_values[f["name"]] = Dict{String, Any}(
            "value" => value, "kind" => f["kind"], "units" => f["units"],
            "statistic" => f["statistic"], "height" => get(f, "height", nothing),
            "threshold" => get(f, "threshold", nothing),
            "t" => t, "series" => series,
        )
    end
    return (;
        status, states, names, levels, dz, stats, features = feature_values, wall,
    )
end

"""
    convergence_analysis(spec, analysis, out_dir)

Time-step convergence over a short window from states of the reference run, and
stability over the whole case.

  - The case runs at `reference_dt` from the start: its means over the last hours
    (`averaging_window`) and its time series are compared with the baseline's, since a
    change to the numerics should leave the nearly converged solution nearly unchanged.
    Start states are taken at every time of `start_times`, spun up at `spinup_dt`
    (defaulting to `reference_dt`, in which case they are taken from the reference run).
  - From each state, fresh simulations integrate exactly `window` seconds at every
    step of `ladder`, at `reference_dt`, and at `production_dt`. The error of every
    prognostic variable is the RMS over its entries of the difference from the
    reference window at the end of the window, divided by the variable's scale. Over a
    short window, perturbations have no time to grow chaotically, so the difference is
    the time-stepping error. The observed order is fitted over the ladder steps up to
    `order_max_dt` (all of them without it); the larger steps are still run and plotted.
  - With `newton_iterations`, the ladder and production windows are repeated with that
    many Newton iterations, to separate the error of the inexact implicit solve.
  - With `float32_check`, the production window is repeated in Float32 (`float32_err`).
  - The case runs to its `t_end` at the production step and at every larger ladder
    step (`stable_max_dt`).

Returns `(metrics, data)`.
"""
function convergence_analysis(spec, analysis, out_dir)
    name = spec["name"]
    base = without_diagnostics(case_config(spec["config_files"], spec["overrides"]))
    ladder = Float64.(analysis["ladder"])
    dt_ref = Float64(analysis["reference_dt"])
    dt_spinup = Float64(get(analysis, "spinup_dt", dt_ref))
    dt_prod = Float64(analysis["production_dt"])
    window = Float64(analysis["window"])
    start_times = NM.parse_seconds.(analysis["start_times"])
    refine_keys = analysis["refine_with_dt"]
    order_max_dt = Float64(get(analysis, "order_max_dt", Inf))
    float32 = get(analysis, "float32_check", false)
    newton = get(analysis, "newton_iterations", nothing)
    haskey(default_config(), "max_newton_iters_ode") || (newton = nothing)
    runs_dir = joinpath(out_dir, "runs")
    tag(dt) = "dt" * NM.dt_tag(dt)
    metrics = Dict{String, Any}()
    runs = Dict{String, Any}()

    # Stability: the whole case at the production step and every larger ladder step.
    stability_dts = sort(unique([dt_prod; filter(>(dt_prod), ladder)]))
    completed_full = Dict{Float64, Bool}()
    for dt in stability_dts
        cfg, _ = with_dt(base, dt, refine_keys)
        r = run_simulation(
            cfg;
            job_id = "$(name)_full_$(tag(dt))",
            output_dir = joinpath(runs_dir, "full_$(tag(dt))"),
            timed = dt == dt_prod,
        )
        completed_full[dt] = r.status == "completed"
        # The cost of the production step: the steps of the whole case, after the
        # first, which compiles.
        dt == dt_prod && completed_full[dt] && r.simulated > 0 &&
            (
                metrics["production.wall_per_simulated_hour"] =
                    r.step_wall / (r.simulated / 3600)
            )
        dt == dt_prod || (metrics["full.$(tag(dt)).completed"] = completed_full[dt])
        runs["full_$(tag(dt))"] = Dict("status" => r.status, "wall" => r.wall)
    end
    metrics["production.completed"] = completed_full[dt_prod]
    metrics["stable_max_dt"] = NM.stable_max_dt(stability_dts, completed_full)

    # The whole case at the reference step: statistics, and (when `spinup_dt == dt_ref`)
    # the start states.
    ref_cfg, refined_keys = with_dt(base, dt_ref, refine_keys)
    reference = reference_run(
        ref_cfg,
        dt_spinup == dt_ref ? start_times : Float64[],
        analysis["statistics"],
        [get(analysis, "features", []); get(analysis, "extra_features", [])],
        NM.parse_seconds.(spec["averaging_window"]);
        job_id = "$(name)_reference_run",
        output_dir = joinpath(runs_dir, "reference_run"),
    )
    runs["reference_run"] = Dict("status" => reference.status, "wall" => reference.wall)
    metrics["reference_run.completed"] = reference.status == "completed"
    for (sname, st) in reference.stats
        isnothing(st["mean"]) && continue
        # profiles are summarized by their thickness-weighted vertical mean
        metrics["reference_run.$sname.mean"] =
            isnothing(st["z"]) ? st["mean"] : NM.vertical_mean(st["z"], st["mean"])
    end
    # Times of events are compared with an absolute tolerance, other features
    # relatively, so they get different metric names.
    for (fname, f) in reference.features
        group = f["kind"] in NM.TIME_FEATURES ? "timing" : "feature"
        metrics["reference_run.$group.$fname"] = f["value"]
    end
    names, levels, dz = reference.names, reference.levels, reference.dz
    if dt_spinup == dt_ref
        states = reference.states
    else
        spinup_start = time()
        spinup_cfg, _ = with_dt(base, dt_spinup, refine_keys)
        states, (sp_names, _) = spun_up_states(
            spinup_cfg,
            start_times;
            job_id = "$(name)_convergence_spinup",
            output_dir = joinpath(runs_dir, "convergence_spinup"),
        )
        sp_names == names || error("Spin-up state layout differs from reference run.")
        spinup_wall = time() - spinup_start
        runs["convergence_spinup"] = Dict("status" => "completed", "wall" => spinup_wall)
        @info "Numerics suite: $(name)_convergence_spinup completed in $(round(spinup_wall; digits = 1)) s, $(peak_memory())"
    end
    groups = NM.variable_groups(names)

    # Windows from every start state.
    dts = sort(unique([dt_ref; ladder; dt_prod]))
    finals = Dict{String, Any}()
    for (i, t0) in enumerate(start_times), dt in dts
        variants = [("", Dict{String, Any}())]
        float32 && dt == dt_prod &&
            push!(variants, ("_float32", Dict{String, Any}("FLOAT_TYPE" => "Float32")))
        !isnothing(newton) && dt != dt_ref &&
            push!(
                variants,
                ("_newton$newton", Dict{String, Any}("max_newton_iters_ode" => newton)),
            )
        for (suffix, changes) in variants
            cfg, _ = with_dt(base, dt, refine_keys)
            merge!(cfg, changes)
            key = "start$(i)_$(tag(dt))$suffix"
            r = window_run(
                cfg,
                states[t0],
                t0,
                window;
                job_id = "$(name)_$key",
                output_dir = joinpath(runs_dir, key),
            )
            finals[key] = r.y
            runs[key] = Dict("status" => r.status, "wall" => r.wall)
        end
    end
    final(i, dt, suffix = "") = get(finals, "start$(i)_$(tag(dt))$suffix", nothing)
    window_completed(dt) = all(!isnothing(final(i, dt)) for i in eachindex(start_times))
    metrics["reference.completed"] = window_completed(dt_ref)
    for dt in ladder
        metrics["window.$(tag(dt)).completed"] = window_completed(dt)
    end
    window_states = [final(i, dt) for i in eachindex(start_times) for dt in dts]
    for (k, v) in NM.water_minima(groups, window_states...)
        metrics["convergence.$k"] = v
    end

    # Errors of every variable for every start state, then the largest over states.
    # The entries are weighted by layer thickness, and those of draft variables by the
    # draft's ρa at the end of the reference window (the start state if the reference
    # window failed), so that every run from a start state uses the same weights. One
    # scale per variable, so that all states and runs use the same norm.
    weights = [
        NM.entry_weights(names, levels, dz, something(final(i, dt_ref), states[t]))
        for (i, t) in enumerate(start_times)
    ]
    scaled = [
        (y, weights[i]) for (i, t) in enumerate(start_times) for
        y in (states[t], final(i, dt_ref)) if !isnothing(y)
    ]
    scales = NM.floor_vertical_velocity_scale(
        NM.floor_water_scales(
            NM.variable_scales(groups, first.(scaled)...; weights = last.(scaled)),
        ),
    )
    nsuffix = isnothing(newton) ? nothing : "_newton$newton"
    by_start = map(eachindex(start_times)) do i
        ref = final(i, dt_ref)
        err(y, r = ref) =
            NM.variable_errors(y, r, groups, scales; weights = weights[i])
        (;
            ladder = [err(final(i, dt)) for dt in ladder],
            production = err(final(i, dt_prod)),
            precision = float32 ?
                        err(final(i, dt_prod, "_float32"), final(i, dt_prod)) :
                        nothing,
            ladder_newton = isnothing(newton) ? nothing :
                            [err(final(i, dt, nsuffix)) for dt in ladder],
            production_newton = isnothing(newton) ? nothing :
                                err(final(i, dt_prod, nsuffix)),
            # the error of the default implicit solve against a nearly exact one
            newton = isnothing(newton) ? nothing :
                     err(final(i, dt_prod), final(i, dt_prod, nsuffix)),
        )
    end
    worst(f) = maximum(f(b) for b in by_start)
    data = Dict{String, Any}(
        "ladder" => ladder, "reference_dt" => dt_ref, "spinup_dt" => dt_spinup,
        "production_dt" => dt_prod,
        "window" => window, "start_times" => start_times,
        "refined_keys" => refined_keys, "runs" => runs, "stats" => Dict{String, Any}(),
        "newton_iterations" => newton, "reference_run" => reference.stats,
        "order_max_dt" => get(analysis, "order_max_dt", nothing),
        "reference_features" => reference.features,
        "averaging_window" => NM.parse_seconds.(spec["averaging_window"]),
    )
    order_noise = 1e-11
    fit = ladder .<= order_max_dt
    for var in sort(collect(keys(first(by_start).production)))
        errors = [worst(b -> b.ladder[k][var]) for k in eachindex(ladder)]
        order, npoints =
            NM.observed_order(ladder[fit], errors[fit]; dt_ref, noise = order_noise)
        metrics["$var.err_production"] = worst(b -> b.production[var])
        metrics["$var.order"] = order
        metrics["$var.order_points"] = npoints
        float32 && (metrics["$var.float32_err"] = worst(b -> b.precision[var]))
        stat = Dict{String, Any}(
            "kind" => "state", "norm" => "relative", "units" => "1",
            "errors" => errors,
            "errors_by_start" =>
                [[b.ladder[k][var] for k in eachindex(ladder)] for b in by_start],
        )
        if !isnothing(newton)
            errors_newton = [worst(b -> b.ladder_newton[k][var]) for k in eachindex(ladder)]
            metrics["$var.err_production_newton$newton"] =
                worst(b -> b.production_newton[var])
            metrics["$var.order_newton$newton"] =
                first(
                    NM.observed_order(
                        ladder[fit],
                        errors_newton[fit];
                        dt_ref,
                        noise = order_noise,
                    ),
                )
            metrics["$var.newton_err"] = worst(b -> b.newton[var])
            stat["errors_newton"] = errors_newton
        end
        data["stats"][var] = stat
    end
    return metrics, data
end

# ──────────────────────────────────────────────────────────────────────────────
# Steps from a spun-up state: oscillations, robustness
# ──────────────────────────────────────────────────────────────────────────────

"""
    integrator_time(integrator, seconds)

`seconds` in the time type of `integrator` (an `ITime` with the integrator's epoch, or
a float).
"""
function integrator_time(integrator, seconds)
    proto = integrator._dt
    proto isa Real && return oftype(proto, seconds)
    return oftype(proto, ITime(seconds; epoch = proto.epoch))
end

"""
    state_blocks(Y)

The arrays that hold the prognostic state `Y` (one per top-level component, e.g. cell
centers and faces), each reshaped to (levels, scalar components).
"""
state_blocks(Y) = [
    let a = parent(getproperty(Y, n))
        reshape(a, size(a, 1), :)
    end for n in propertynames(Y)
]

state_length(Y) = sum(length, state_blocks(Y))

function get_flat!(y, Y)
    i = 0
    for b in state_blocks(Y)
        n = length(b)
        copyto!(view(y, (i + 1):(i + n)), vec(Array(b)))
        i += n
    end
    return y
end

function set_flat!(Y, y)
    i = 0
    for b in state_blocks(Y)
        n = length(b)
        copyto!(b, reshape(y[(i + 1):(i + n)], size(b)))
        i += n
    end
    return Y
end

"""
    dry_mass(Y)

Dry-air mass `∫(ρ − ρq_tot) dV` of the state `Y` (`∫ρ dV` for a dry atmosphere).
Precipitation and surface water fluxes change the total mass but not this one; the
prescribed large-scale moisture forcing of forced cases, a tendency of `ρq_tot` alone,
does.
"""
dry_mass(Y) = Float64(
    hasproperty(Y.c, :ρq_tot) ? sum(Y.c.ρ .- Y.c.ρq_tot) : sum(Y.c.ρ),
)

"""
    entry_thickness(Y)

Layer thickness of every entry of the flattened state of a column (`Fields.Δz_field`
of the cell centers or faces that hold it).
"""
function entry_thickness(Y)
    dz = Float64[]
    for (n, b) in zip(propertynames(Y), state_blocks(Y))
        Δz = vec(Array(parent(Fields.Δz_field(axes(getproperty(Y, n))))))
        length(Δz) == size(b, 1) ||
            error("the numerics suite weights the errors of columns only")
        for _ in axes(b, 2)
            append!(dz, Δz)
        end
    end
    return dz
end

"""
    component_names(Y)

The variable name (e.g. `c.sgsʲs.1.ρa`) and level of every entry of the flattened state,
found by marking each scalar variable of a copy of `Y` and seeing which entries change.
Entries that no variable claims are named by block and component index.
"""
function component_names(Y)
    names = Vector{String}(undef, state_length(Y))
    levels = Vector{Int}(undef, length(names))
    i = 0
    for (n, b) in zip(propertynames(Y), state_blocks(Y))
        for j in axes(b, 2), k in axes(b, 1)
            i += 1
            names[i], levels[i] = "$n[$j]", k
        end
    end
    Z = similar(Y)
    marked = zeros(length(names))
    for chain in Fields.property_chains(Y)
        try
            foreach(b -> fill!(b, 0), state_blocks(Z))
            fill!(parent(foldl(getproperty, chain; init = Z)), 1)
            get_flat!(marked, Z)
            names[marked .!= 0] .=
                replace(join(string.(chain), "."), ".components.data" => "")
        catch
        end
    end
    return names, levels
end

"""
    component_scales(y, names)

Scale of every entry of the flattened state `y`: the RMS of its variable (all entries
with the same name in `names`; water species floored against total water, see
`floor_water_scales`), and at least 1e-8 of the largest for water species and 1e-5 of
it for the other variables, so that the increments of a variable that is nearly zero
everywhere (the grid-mean vertical velocity of a column) are not magnified into noise.
"""
function component_scales(y, names)
    groups = NM.variable_groups(names)
    by_name = NM.floor_water_scales(NM.variable_scales(groups, y))
    largest = maximum(values(by_name))
    s = similar(y)
    for (name, idx) in groups
        s[idx] .= max(by_name[name], (occursin("q_", name) ? 1e-8 : 1e-5) * largest)
    end
    return s
end

"""
    step_map_analysis(spec, analysis, production_dt, out_dir)

From a state `Y₀` spun up at the production time step, in Float64: the lag-1
autocorrelation of the increments over successive production steps, and single
production steps from randomly perturbed states. Every step is taken by a fresh
simulation started from its state (see [`window_run`](@ref)), so no step depends on what
an earlier one left behind. Returns `(metrics, data)`.
"""
function step_map_analysis(spec, analysis, production_dt, out_dir)
    name = spec["name"]
    spinup = NM.parse_seconds(analysis["spinup"])
    nosc = analysis["oscillation_steps"]
    refine = get(get(spec["analyses"], "convergence", Dict()), "refine_with_dt", ["dt"])
    base = without_diagnostics(case_config(spec["config_files"], spec["overrides"]))
    base["FLOAT_TYPE"] = "Float64"
    cfg_at(dt) = first(with_dt(base, dt, refine))
    dir = joinpath(out_dir, "runs", "step_map")

    metrics = Dict{String, Any}()
    data = Dict{String, Any}()
    states, (names, levels) = spun_up_states(
        cfg_at(production_dt),
        [spinup];
        job_id = "$(name)_step_map_spinup",
        output_dir = joinpath(dir, "spinup"),
    )
    y0 = states[spinup]
    n = length(y0)
    scales = component_scales(y0, names)

    # Each section records its own failure, so the others still run and report.
    function section(f, label)
        try
            f()
            metrics["$label.completed"] = true
        catch err
            @warn "Numerics suite: $label of $name failed" exception =
                (err, catch_backtrace())
            metrics["$label.completed"] = false
            data["$label.error"] = sprint(showerror, err)
        end
    end

    # Lag-1 autocorrelation of the increments over successive production steps.
    section("oscillation") do
        D = zeros(nosc, n)
        prev, next = copy(y0), zeros(n)
        r = window_run(cfg_at(production_dt), y0, spinup, nosc * production_dt;
            job_id = "$(name)_oscillation", output_dir = joinpath(dir, "oscillation"),
            on_step = (integ, k) -> begin
                get_flat!(next, integ.u)
                D[k, :] .= (next .- prev) ./ scales
                prev .= next
            end)
        r.status == "completed" ||
            error(
                "the production steps from the spun-up state did not complete ($(r.status))",
            )
        ac = NM.lag1_autocorrelation(D)
        for (k, v) in NM.oscillation_metrics(ac)
            metrics["oscillation.$k"] = v
        end
        worst = sortperm(map(x -> isfinite(x) ? x : Inf, ac))[1:min(10, n)]
        data["oscillation"] = [
            Dict("variable" => names[i], "level" => levels[i], "r" => ac[i])
            for i in worst if isfinite(ac[i])
        ]
        # The autocorrelation of every variable by level, for the profile figure.
        profile = Dict{String, Vector{Float64}}()
        for (i, v) in enumerate(names)
            get!(() -> fill(NaN, maximum(levels)), profile, v)[levels[i]] = ac[i]
        end
        data["oscillation_profile"] = profile
    end

    # Single steps from randomly perturbed states (multiplicative perturbations keep
    # the sign of every component, so nonnegative quantities stay nonnegative).
    section("robustness") do
        rng = Random.MersenneTwister(1)
        amp = analysis["robustness_amplitude"]
        nsamples = analysis["robustness_samples"]
        groups = NM.variable_groups(names)
        finite = 0
        max_dm = 0.0
        robust_states = Vector{Float64}[]
        for k in 1:nsamples
            y = y0 .* (1 .+ amp .* (2 .* rand(rng, n) .- 1))
            r = window_run(cfg_at(production_dt), y, spinup, production_dt;
                job_id = "$(name)_robustness", output_dir = joinpath(dir, "robustness"),
                quiet = true)
            isnothing(r.y) && continue
            m0, m1 = r.mass
            finite += 1
            max_dm = max(max_dm, abs(m1 - m0) / m0)
            push!(robust_states, r.y)
        end
        metrics["robustness.finite_fraction"] = finite / nsamples
        metrics["robustness.max_rel_dry_mass_change"] = finite > 0 ? max_dm : NaN
        for (k, v) in NM.water_minima(groups, robust_states...)
            metrics["robustness.$k"] = v
        end
    end
    return metrics, data
end

# ──────────────────────────────────────────────────────────────────────────────
# Atmosphere at rest
# ──────────────────────────────────────────────────────────────────────────────

"""
    rest_state_analysis(spec, analysis, out_dir)

Run every variant of an atmosphere at rest and measure its adjustment over the first
diagnostics period and its motion and temperature drift after it (see
[`NM.rest_state_metrics`](@ref)). Returns `(metrics, data)`.
"""
function rest_state_analysis(spec, analysis, out_dir)
    metrics = Dict{String, Any}()
    data = Dict{String, Any}()
    for (variant, v) in sort(collect(analysis["variants"]); by = first)
        cfg = case_config(v["config_files"], v["overrides"])
        cfg =
            with_diagnostics(cfg, ["wa", "ta"], v["diagnostics_period"]; reduction = "inst")
        dir = joinpath(out_dir, "runs", variant)
        r = run_simulation(cfg; job_id = "$(spec["name"])_$variant", output_dir = dir)
        metrics["$variant.completed"] = r.status == "completed"
        w = r.status == "completed" ? read_diagnostic(dir, "wa") : nothing
        ta = r.status == "completed" ? read_diagnostic(dir, "ta") : nothing
        if isnothing(w) || isnothing(ta)
            for k in ("max_abs_w", "max_abs_dta")
                metrics["$variant.$k"] = NaN
            end
        else
            for (k, x) in NM.rest_state_metrics(w[3], ta[3])
                metrics["$variant.$k"] = x
            end
        end
        data[variant] =
            isnothing(w) ? Dict{String, Any}("status" => r.status, "error" => r.message) :
            Dict("t" => w[1], "max_abs_w" => vec(maximum(abs, w[3]; dims = 2)))
    end
    return metrics, data
end

# ──────────────────────────────────────────────────────────────────────────────
# Driver
# ──────────────────────────────────────────────────────────────────────────────

"""
    run_experiment(spec, out_dir)

Run every analysis of an experiment and return its results dictionary.
"""
function run_experiment(spec, out_dir)
    analyses = spec["analyses"]
    metrics = Dict{String, Any}()
    data = Dict{String, Any}()
    timings = Dict{String, Any}()
    for kind in ("convergence", "step_map", "rest_state")
        haskey(analyses, kind) || continue
        analysis = analyses[kind]
        start = time()
        # An analysis that throws is recorded as failed (`analysis.<kind>.completed`),
        # and the other analyses still run and report.
        m, d = try
            if kind == "convergence"
                convergence_analysis(spec, analysis, out_dir)
            elseif kind == "step_map"
                convergence = get(analyses, "convergence", Dict())
                dt_prod = if haskey(convergence, "production_dt")
                    Float64(convergence["production_dt"])
                else
                    base = case_config(spec["config_files"], spec["overrides"])
                    NM.parse_seconds(base["dt"])
                end
                step_map_analysis(spec, analysis, dt_prod, out_dir)
            else
                rest_state_analysis(spec, analysis, out_dir)
            end
        catch err
            @error "Numerics suite: $kind analysis of $(spec["name"]) failed" exception =
                (err, catch_backtrace())
            data["$kind.error"] = sprint(showerror, err)
            Dict{String, Any}(), Dict{String, Any}()
        end
        metrics["analysis.$kind.completed"] = !haskey(data, "$kind.error")
        merge!(metrics, m)
        data[kind] = d
        timings[kind] = time() - start
    end
    return Dict{String, Any}(
        "metrics" => metrics, "data" => data, "timings" => timings,
        "definition" => spec,
    )
end

end # module

"""
    NumericsMetrics

Pure functions of the numerics suite: experiment definitions, error norms, observed
convergence orders, oscillation metrics, gates, baseline discovery, and the
Markdown report. Nothing here runs a simulation, so the unit tests in
`test/unit_numerics_suite.jl` load this file alone.
"""
module NumericsMetrics

import YAML
import JSON
import Dates
import Printf: @sprintf
import Statistics: mean, std

const SUITE_DIR = @__DIR__
const EXPERIMENTS_FILE = joinpath(SUITE_DIR, "experiments.yml")
const METRICS_FILENAME = "numerics_metrics.json"
const SCHEMA_VERSION = 1

# ──────────────────────────────────────────────────────────────────────────────
# Experiment definitions
# ──────────────────────────────────────────────────────────────────────────────

"""
    parse_seconds(x)

Seconds in `x`, a number or a duration string such as `"90secs"`, `"1.5hours"`, or
`"Inf"`, with the units accepted by ClimaAtmos configuration files.
"""
parse_seconds(x::Real) = Float64(x)
function parse_seconds(s::AbstractString)
    s == "Inf" && return Inf
    m = match(r"^(\d+(?:\.\d+)?)(s|secs|m|mins|h|hours|d|days|weeks)$", s)
    isnothing(m) && error("Cannot parse the duration `$s`.")
    factor = Dict(
        "s" => 1, "secs" => 1, "m" => 60, "mins" => 60, "h" => 3600, "hours" => 3600,
        "d" => 86400, "days" => 86400, "weeks" => 604800,
    )[m.captures[2]]
    return parse(Float64, m.captures[1]) * factor
end

"""
    seconds_string(t)

The ClimaAtmos duration string for `t` seconds, e.g. `"7.5secs"` or `"120secs"`.
"""
seconds_string(t::Real) = isinteger(t) ? "$(Int(t))secs" : "$(Float64(t))secs"

"""
    dt_tag(dt)

Short label of a time step used in run names and metric names: `"7.5"`, `"120"`.
"""
dt_tag(dt::Real) = isinteger(dt) ? string(Int(dt)) : string(Float64(dt))

"""
    refined_dt_value(key, dt, base_value)

Duration string to assign to configuration key `key` when refining to step `dt`.
`"dt"` always receives `dt`. Substep keys (`key != "dt"`) are refined down with
`dt` but capped at their configured or default maximum `base_value`
(`min(dt, parse_seconds(base_value))`), or left as `nothing` when `base_value`
is `nothing`.
"""
function refined_dt_value(key, dt, base_value)
    key == "dt" && return seconds_string(dt)
    isnothing(base_value) && return nothing
    return seconds_string(min(Float64(dt), parse_seconds(base_value)))
end

"""
    load_suite(file = EXPERIMENTS_FILE)

The parsed experiment definitions.
"""
load_suite(file = EXPERIMENTS_FILE) =
    YAML.load_file(file; dicttype = Dict{String, Any})

"""
    experiment_names(suite)

Names of all experiments, sorted.
"""
experiment_names(suite) = sort(collect(keys(suite["experiments"])))

"""
    experiment_spec(suite, name)

The definition of experiment `name`, with its name added.
"""
function experiment_spec(suite, name)
    spec = deepcopy(suite["experiments"][name])
    spec["name"] = name
    return spec
end

# ──────────────────────────────────────────────────────────────────────────────
# Statistics and error norms
# ──────────────────────────────────────────────────────────────────────────────

"""
    window_mean(t, values, window)

Time mean of `values` over the samples with `window[1] < t <= window[2]`. `values` is a
vector (one value per time) or a matrix with time along the first dimension, in which
case the result is a profile. Returns `nothing` when no sample lies in the window.
"""
function window_mean(t::AbstractVector, values::AbstractArray, window)
    t0, t1 = window
    mask = (t .> t0) .& (t .<= t1 * (1 + 1e-12))
    any(mask) || return nothing
    return values isa AbstractVector ? mean(values[mask]) :
           vec(mean(values[mask, :]; dims = 1))
end

rms(x) = sqrt(mean(abs2, x))

"""
    vertical_mean(z, profile)

Mean of `profile`, given at the cell-center heights `z` (increasing), weighted by layer
thickness, so that the thin layers near the surface of a stretched grid count for their
share of the column. The layers are bounded by the midpoints between centers, by the
surface (`z = 0`) below the lowest center, and above the highest center as far as below
it. Values that are not finite are left out.
"""
function vertical_mean(z, profile)
    length(z) == 1 && return Float64(profile[1])
    mid = (z[1:(end - 1)] .+ z[2:end]) ./ 2
    lower = [max(0.0, 2 * z[1] - mid[1]); mid]
    upper = [mid; 2 * z[end] - mid[end]]
    ok = isfinite.(profile)
    dz = (upper .- lower)[ok]
    return sum(dz .* profile[ok]) / sum(dz)
end

"""
    weighted_rms(x, w)

`sqrt(Σ wᵢ xᵢ² / Σ wᵢ)`, and 0 when every weight is 0.
"""
function weighted_rms(x, w)
    total = sum(w)
    return total > 0 ? sqrt(sum(w .* abs2.(x)) / total) : 0.0
end

"""
    top_height(z, profile, threshold)

The highest height of `z` at which `profile` exceeds `threshold`; `NaN` if none does.
"""
function top_height(z, profile, threshold)
    i = findlast(x -> isfinite(x) && x > threshold, profile)
    return isnothing(i) ? NaN : Float64(z[i])
end

const TIME_FEATURES = ("time_of_max", "time_top_reaches", "time_exceeds")

"""
    feature_value(feature, t, z, values)

A feature of a time series (`z === nothing`, `values` over time) or of a time–height
field (`values[time, level]`) that does not depend on the exact timing of each step,
so that two simulations that agree up to a small time shift agree on it. `feature`
gives `kind`, and `threshold` and `height` where needed:

  - `max`, `time_of_max`, `height_of_max`: the largest value, and its time and height;
  - `top_max`: the highest height at which the field exceeds `threshold`, over all
    times (e.g. the updraft or cloud top);
  - `time_top_reaches`: the first time that height reaches `height`;
  - `time_exceeds`: the first time `|value|` (its largest over levels) exceeds
    `threshold` (e.g. rain onset).

Returns `(value, series)`: `NaN` when the event never happens, and the time series of
the top height for `top_max` and `time_top_reaches` (`nothing` otherwise).
"""
function feature_value(feature, t, z, values)
    kind = feature["kind"]
    threshold = Float64(get(feature, "threshold", 0.0))
    if kind in ("max", "time_of_max", "height_of_max")
        a = map(x -> isfinite(x) ? Float64(x) : -Inf, values)
        all(==(-Inf), a) && return (NaN, nothing)
        i = argmax(a)
        kind == "max" && return (a[i], nothing)
        kind == "time_of_max" && return (Float64(t[first(Tuple(i))]), nothing)
        isnothing(z) && error("`height_of_max` needs a profile")
        return (Float64(z[last(Tuple(i))]), nothing)
    elseif kind in ("top_max", "time_top_reaches")
        isnothing(z) && error("`$kind` needs a profile")
        tops = [top_height(z, view(values, k, :), threshold) for k in axes(values, 1)]
        if kind == "top_max"
            finite = filter(isfinite, tops)
            return (isempty(finite) ? NaN : maximum(finite), tops)
        end
        k = findfirst(h -> isfinite(h) && h >= feature["height"], tops)
        return (isnothing(k) ? NaN : Float64(t[k]), tops)
    elseif kind == "time_exceeds"
        largest = isnothing(z) ? abs.(values) : vec(maximum(abs, values; dims = 2))
        k = findfirst(x -> isfinite(x) && x > threshold, largest)
        return (isnothing(k) ? NaN : Float64(t[k]), nothing)
    end
    error("Unknown feature kind `$kind`.")
end

"""
    variable_groups(names)

The entries of every variable in a flattened state, from the variable name of every
entry: a dictionary from name to indices.
"""
function variable_groups(names)
    groups = Dict{String, Vector{Int}}()
    for (i, n) in enumerate(names)
        push!(get!(groups, n, Int[]), i)
    end
    return groups
end

"""
    entry_weights(names, levels, dz, reference)

Weight of every entry of a flattened state in the error norm (`names` and `levels` of
the entries, `dz` their layer thickness): the thickness, so that the many thin layers
near the surface of a stretched grid count for their share of the column, times, for
the variables of draft `j` other than its `ρa`, the draft's `max(ρa, 0)` at that level in
the state `reference` (the mean of the two adjacent cell centers at a face, the one
center at the bottom and top faces). An error of a draft variable then counts by its
effect on the grid mean, and not where the draft has no area.
"""
function entry_weights(names, levels, dz, reference)
    w = Float64.(dz)
    groups = variable_groups(names)
    for (name, idx) in groups
        m = match(r"^([cf])\.sgsʲs\.(\d+)\.(.+)$", name)
        (isnothing(m) || m[3] == "ρa") && continue
        ρa_idx = get(groups, "c.sgsʲs.$(m[2]).ρa", nothing)
        isnothing(ρa_idx) && continue
        ρa = zeros(maximum(levels[ρa_idx]))
        for j in ρa_idx
            ρa[levels[j]] = max(reference[j], 0)
        end
        for i in idx
            k = levels[i]
            w[i] *= m[1] == "c" ? ρa[k] : mean(ρa[max(k - 1, 1):min(k, length(ρa))])
        end
    end
    return w
end

"""
    variable_scales(groups, states...; weights = nothing)

Scale of every variable: the largest RMS over its entries in any of `states`, weighted by
the entry weights of each state (`weights`, one vector per state; equal weights if
`nothing`).
"""
function variable_scales(groups, states...; weights = nothing)
    ws = isnothing(weights) ? map(y -> ones(length(y)), states) : weights
    return Dict(
        name => maximum(
            weighted_rms(view(y, idx), view(w, idx)) for (y, w) in zip(states, ws)
        ) for (name, idx) in groups
    )
end

"""
    floor_water_scales(scales; fraction = 1e-4)

`scales` with the scale of every water species (a name with `q_` other than `q_tot`) at
least `fraction` of the scale of total water of the same kind (`c.ρq_icl` against
`c.ρq_tot`, `c.sgsʲs.1.q_icl` against `c.sgsʲs.1.q_tot`). A species that is nearly
absent (ice in a warm case) is then measured against total water, not against its own
traces, whose relative error is meaningless.
"""
function floor_water_scales(scales; fraction = 1e-4)
    out = copy(scales)
    for (name, s) in scales
        occursin(r"q_(?!tot)", name) || continue
        total = get(scales, replace(name, r"q_[^.]+" => "q_tot"), 0.0)
        out[name] = max(s, fraction * total)
    end
    return out
end

"""
    floor_vertical_velocity_scale(scales; floor = 1e-2)

`scales` with the scale of grid-mean vertical velocity (`f.u₃` / `f.u₃.1`) at least
`floor` (default `1e-2` m/s). In a 1D column with rigid boundaries, grid-mean vertical
velocity is small thermal or moisture expansion, so without a floor, small absolute
differences produce huge relative errors.
"""
function floor_vertical_velocity_scale(scales; floor = 1e-2)
    out = copy(scales)
    for (name, s) in scales
        occursin(r"^f\.u₃(?:\.\d+)?$", name) || continue
        out[name] = max(s, Float64(floor))
    end
    return out
end

"""
    water_minima(groups, states...)

Minimum grid-mean water specific humidities (`kg/kg`) across the non-`nothing` flattened
states in `states`, given the variable index map `groups`:

  - `min_q_tot`: minimum of `c.ρq_tot / c.ρ`;
  - `min_q_vap`: minimum of `(c.ρq_tot − Σ c.ρq_c) / c.ρ` over prognostic condensate and
    precipitation species `c.ρq_c` (equals `min_q_tot` when none are prognostic);
  - `min_condensate`: minimum over all prognostic condensate and precipitation species
    `c.ρq_c / c.ρ` (omitted when no prognostic condensate species exist).

Returns an empty dictionary for dry states (without `c.ρq_tot`), and `NaN` entries when
`c.ρq_tot` exists but no non-`nothing` state is provided or any entry is non-finite.
"""
function water_minima(groups, states...)
    ρ_idx = get(groups, "c.ρ", nothing)
    qt_idx = get(groups, "c.ρq_tot", nothing)
    (isnothing(ρ_idx) || isnothing(qt_idx)) && return Dict{String, Float64}()
    cond_idxs = [
        idx for (name, idx) in groups if occursin(r"^c\.ρq_(?!tot$)", name)
    ]
    min_qt = Inf
    min_qv = Inf
    min_cond = Inf
    any_valid = false
    min_or_nan(a, b) = (isnan(a) || isnan(b)) ? NaN : min(a, b)
    for y in states
        isnothing(y) && continue
        any_valid = true
        ρ = view(y, ρ_idx)
        ρqt = view(y, qt_idx)
        if isempty(cond_idxs)
            for k in eachindex(ρ, ρqt)
                ρk = ρ[k]
                if !(isfinite(ρk) && ρk > 0 && isfinite(ρqt[k]))
                    min_qt = NaN
                    min_qv = NaN
                    continue
                end
                q = ρqt[k] / ρk
                min_qt = min_or_nan(min_qt, q)
                min_qv = min_or_nan(min_qv, q)
            end
        else
            for k in eachindex(ρ, ρqt)
                ρk = ρ[k]
                if !(isfinite(ρk) && ρk > 0 && isfinite(ρqt[k]))
                    min_qt = NaN
                    min_qv = NaN
                    min_cond = NaN
                    continue
                end
                inv_ρ = 1.0 / ρk
                qt = ρqt[k] * inv_ρ
                min_qt = min_or_nan(min_qt, qt)
                q_cond_sum = 0.0
                all_fin = true
                for cidx in cond_idxs
                    ρqc = y[cidx[k]]
                    if !isfinite(ρqc)
                        min_cond = NaN
                        all_fin = false
                        continue
                    end
                    qc = ρqc * inv_ρ
                    min_cond = min_or_nan(min_cond, qc)
                    q_cond_sum += qc
                end
                min_qv = all_fin ? min_or_nan(min_qv, qt - q_cond_sum) : NaN
            end
        end
    end
    out = Dict{String, Float64}(
        "min_q_tot" => any_valid ? min_qt : NaN,
        "min_q_vap" => any_valid ? min_qv : NaN,
    )
    isempty(cond_idxs) || (out["min_condensate"] = any_valid ? min_cond : NaN)
    return out
end

"""
    variable_errors(y, reference, groups, scales; weights = nothing)

For every variable with a positive scale, the RMS over its entries of `y − reference`,
weighted by `weights` (see [`entry_weights`](@ref); equal weights if `nothing`), divided
by its scale. `NaN` when either state is missing (a failed run) or not finite.
"""
function variable_errors(y, reference, groups, scales; weights = nothing)
    errors = Dict{String, Float64}()
    for (name, idx) in groups
        scale = get(scales, name, 0.0)
        scale > 0 || continue
        w = isnothing(weights) ? ones(length(idx)) : view(weights, idx)
        e =
            isnothing(y) || isnothing(reference) ? NaN :
            weighted_rms(view(y, idx) .- view(reference, idx), w) / scale
        errors[name] = isfinite(e) ? e : NaN
    end
    return errors
end

"""
    observed_order(dts, errors; dt_ref = 0, noise = NaN, min_points = 3)

Order `p` of the errors `errors` at the time steps `dts`, over the steps with a finite
error above twice `noise` (all finite errors if `noise` is `NaN`). Returns
`(order, npoints)`; `order` is `NaN` with fewer than `min_points` usable points, in
which case the errors are below the noise and no order can be measured.

The errors are measured against a run at the step `dt_ref`, not against the exact
solution. With a true error `C dtᵖ` of the same sign at every step, the measured error
is `C (dtᵖ − dt_refᵖ)`, smaller than `C dtᵖ` by the factor `1 − (dt_ref/dt)ᵖ`, which
would steepen a fitted slope at steps near `dt_ref`. `p` and `C` are therefore fitted
together, by least squares of `log(error)` against `log(C) + log(dtᵖ − dt_refᵖ)`. With
`dt_ref = 0`, where the errors do not decrease with the step (a slope of `log(error)`
against `log(dt)` that is not positive), or where the fit has no best `p` between 0 and 6
(errors that barely decrease, outside the asymptotic regime the correction assumes),
the order is that slope.
"""
function observed_order(dts, errors; dt_ref = 0.0, noise = NaN, min_points = 3)
    threshold = isfinite(noise) ? 2 * noise : 0.0
    keep = [
        isfinite(e) && e > threshold && e > 0 && dt > dt_ref for
        (dt, e) in zip(dts, errors)
    ]
    n = count(keep)
    n < min_points && return (NaN, n)
    dt = Float64.(dts[keep])
    y = log.(Float64.(errors[keep]))
    x = log.(dt)
    x̄, ȳ = mean(x), mean(y)
    slope = sum((x .- x̄) .* (y .- ȳ)) / sum(abs2, x .- x̄)
    (dt_ref > 0 && slope > 0) || return (slope, n)
    # For a given p, log(C) is the mean residual; minimize the rest over p.
    function misfit(p)
        r = y .- log.(dt .^ p .- Float64(dt_ref)^p)
        return sum(abs2, r .- mean(r))
    end
    ps = range(0.01, 6; length = 600)
    i = argmin(misfit.(ps))
    # No best fit inside the range: the errors are not in the asymptotic regime the
    # correction assumes.
    1 < i < length(ps) || return (slope, n)
    lo, hi = ps[max(i - 1, 1)], ps[min(i + 1, length(ps))]
    φ = (sqrt(5) - 1) / 2
    for _ in 1:60
        a, b = hi - φ * (hi - lo), lo + φ * (hi - lo)
        misfit(a) < misfit(b) ? (hi = b) : (lo = a)
    end
    return ((lo + hi) / 2, n)
end

"""
    stable_max_dt(ladder, completed)

The largest ladder time step up to which every ladder run completed (0 if the smallest
one did not). `completed` maps time steps to `Bool`.
"""
function stable_max_dt(ladder, completed)
    largest = 0.0
    for dt in sort(collect(ladder))
        get(completed, dt, false) || break
        largest = Float64(dt)
    end
    return largest
end

"""
    rest_state_metrics(w, ta)

Metrics of an atmosphere at rest from instantaneous `(time, z)` samples of vertical
velocity `w` and temperature `ta`, whose first row is the initial state. The first
interval holds the adjustment of the initial profile to the discrete balance;
`adjustment_max_abs_w` and `adjustment_max_abs_dta` measure it, and `max_abs_w` and
`max_abs_dta` measure the motion and the temperature drift after it.
"""
function rest_state_metrics(w, ta)
    size(w, 1) >= 3 && size(ta, 1) >= 3 ||
        error("need the initial state and at least two later samples")
    return Dict{String, Any}(
        "adjustment_max_abs_w" => maximum(abs, view(w, 2, :)),
        "adjustment_max_abs_dta" => maximum(abs, view(ta, 2, :) .- view(ta, 1, :)),
        "max_abs_w" => maximum(abs, view(w, 3:size(w, 1), :)),
        "max_abs_dta" => maximum(abs, view(ta, 3:size(ta, 1), :) .- view(ta, 2:2, :)),
    )
end

# ──────────────────────────────────────────────────────────────────────────────
# Oscillation metrics
# ──────────────────────────────────────────────────────────────────────────────

"""
    lag1_autocorrelation(D; rel_threshold = 1e-6)

Lag-1 autocorrelation in time of every column of `D` (steps × components), the
increments of the state over successive steps. Components whose increments have a
standard deviation below `rel_threshold` times the largest one are ignored (`NaN`).
Values near -1 mean that the increment flips sign every step.
"""
function lag1_autocorrelation(D::AbstractMatrix; rel_threshold = 1e-6)
    nsteps, ncomp = size(D)
    r = fill(NaN, ncomp)
    nsteps < 3 && return r
    s = vec(std(D; dims = 1))
    smax = maximum(x -> isfinite(x) ? x : 0.0, s; init = 0.0)
    smax > 0 || return r
    for j in 1:ncomp
        (isfinite(s[j]) && s[j] > rel_threshold * smax) || continue
        d = view(D, :, j) .- mean(view(D, :, j))
        den = sum(abs2, d)
        den > 0 || continue
        r[j] = sum(view(d, 1:(nsteps - 1)) .* view(d, 2:nsteps)) / den
    end
    return r
end

"""
    oscillation_metrics(r; threshold = -0.5)

`fraction_negative`: fraction of the components with a defined lag-1 autocorrelation
`r` that lie below `threshold`; `min_autocorr`: the smallest one.
"""
function oscillation_metrics(r; threshold = -0.5)
    valid = filter(isfinite, r)
    isempty(valid) && return Dict{String, Any}(
        "fraction_negative" => NaN, "min_autocorr" => NaN, "components" => 0,
    )
    return Dict{String, Any}(
        "fraction_negative" => count(<(threshold), valid) / length(valid),
        "min_autocorr" => minimum(valid),
        "components" => length(valid),
    )
end

# ──────────────────────────────────────────────────────────────────────────────
# Results files
# ──────────────────────────────────────────────────────────────────────────────

"""
    sanitize(x)

`x` with non-finite floats replaced by `nothing`, so that it can be written as JSON.
"""
sanitize(x::AbstractFloat) = isfinite(x) ? x : nothing
sanitize(x::Complex) = Dict("re" => sanitize(real(x)), "im" => sanitize(imag(x)))
sanitize(x::AbstractDict) = Dict{String, Any}(string(k) => sanitize(v) for (k, v) in x)
sanitize(x::AbstractArray) = map(sanitize, vec(collect(x)))
sanitize(x::Tuple) = map(sanitize, collect(x))
sanitize(x::Symbol) = string(x)
sanitize(x) = x

write_json(file, x) = (mkpath(dirname(file)); write(file, JSON.json(sanitize(x))); file)
read_json(file) = JSON.parsefile(file; dicttype = Dict{String, Any})

"""
    flat_metrics(results)

The scalar metrics of a results dictionary (one experiment or a merged suite), keyed
`"<experiment>/<metric>"`.
"""
function flat_metrics(results)
    out = Dict{String, Any}()
    for (name, exp) in results["experiments"]
        for (k, v) in get(exp, "metrics", Dict())
            out["$name/$k"] = v
        end
    end
    return out
end

"""
    merge_results(files)

Combine the results files of single experiments into one suite results dictionary.
"""
function merge_results(files)
    merged =
        Dict{String, Any}("schema" => SCHEMA_VERSION, "experiments" => Dict{String, Any}())
    for file in files
        r = read_json(file)
        for k in ("commit", "branch", "julia", "date")
            haskey(r, k) && (merged[k] = r[k])
        end
        merge!(merged["experiments"], r["experiments"])
    end
    return merged
end

# ──────────────────────────────────────────────────────────────────────────────
# Gates
# ──────────────────────────────────────────────────────────────────────────────

"""
    glob_regex(pattern)

Regex matching a metric name against a glob in which `*` matches any characters.
"""
glob_regex(pattern) =
    Regex(
        "^" *
        join(
            map(s -> replace(s, r"([.+?^${}()|\[\]\\])" => s"\\\1"), split(pattern, "*")),
            ".*",
        ) * "\$",
    )

"""
    noise_name(metric)

Name of the noise metric that belongs to `metric`: its last component replaced by
`noise` (`"bomex/c.ρe_tot.err_production"` → `"bomex/c.ρe_tot.noise"`).
"""
noise_name(metric) = replace(metric, r"\.[^./]+$" => ".noise")

isnumber(x) = x isa Real && !(x isa Bool) && isfinite(x)

"""
    evaluate_gates(gates, current, baseline)

Check every gate against the flat metrics `current` (and `baseline`, which may be
`nothing`). Returns one named tuple per (gate, matching metric) with fields `metric`,
`check`, `mode`, `status` (`:pass`, `:fail`, or `:na`), `value`, `baseline`, `bound`,
and `why`. A comparison with the baseline fails when the metric is defined (finite) in
only one of the two, with bound `nothing`.
"""
function evaluate_gates(gates, current, baseline)
    results = NamedTuple[]
    for gate in gates
        re = glob_regex(gate["metric"])
        check = string(gate["check"])
        mode = Symbol(get(gate, "mode", "report"))
        why = get(gate, "why", "")
        for metric in sort(collect(keys(current)))
            occursin(re, metric) || continue
            value = current[metric]
            base = isnothing(baseline) ? nothing : get(baseline, metric, nothing)
            status, bound = _check(check, gate, value, base, current, baseline, metric)
            push!(
                results,
                (; metric, check, mode, status, value, baseline = base, bound, why),
            )
        end
    end
    return results
end

function _check(check, gate, value, base, current, baseline, metric)
    if check == "true"
        value isa Bool || return (:na, nothing)
        return (value ? :pass : :fail, true)
    elseif check == "max"
        isnumber(value) || return (:na, gate["value"])
        return (value <= gate["value"] ? :pass : :fail, gate["value"])
    elseif check == "min"
        isnumber(value) || return (:na, gate["value"])
        return (value >= gate["value"] ? :pass : :fail, gate["value"])
    elseif check in ("no_increase", "no_decrease")
        # Defined in only one of the two (an event that happens in one run only, a
        # window that fails in one only): a change, with no bound to state.
        if !isnothing(baseline) && haskey(baseline, metric) &&
           isnumber(value) != isnumber(base)
            return (:fail, nothing)
        end
        (isnumber(value) && isnumber(base)) || return (:na, nothing)
        tol = get(gate, "rel_tol", 0.0) * abs(base) + get(gate, "abs_tol", 0.0)
        k = get(gate, "noise_k", 0.0)
        if k > 0
            noises = filter(
                isnumber,
                [
                    get(current, noise_name(metric), nothing),
                    isnothing(baseline) ? nothing :
                    get(baseline, noise_name(metric), nothing),
                ],
            )
            isempty(noises) || (tol += k * maximum(noises))
        end
        if get(gate, "two_sided", false)
            return (abs(value - base) <= tol ? :pass : :fail, (base - tol, base + tol))
        elseif check == "no_increase"
            return (value <= base + tol ? :pass : :fail, base + tol)
        else
            return (value >= base - tol ? :pass : :fail, base - tol)
        end
    end
    error("Unknown gate check `$check`.")
end

"""
    exit_code(gate_results)

1 if an `enforce` gate failed, 2 if only `warn` gates failed, 0 otherwise. A `true` gate
that also fails on the baseline (a run that did not complete there either) does not
count: the change did not cause it, and the report still lists it.
"""
function exit_code(gate_results)
    counts(r) = r.status == :fail && !(r.check == "true" && r.baseline === false)
    any(r -> counts(r) && r.mode == :enforce, gate_results) && return 1
    any(r -> counts(r) && r.mode == :warn, gate_results) && return 2
    return 0
end

# ──────────────────────────────────────────────────────────────────────────────
# Baselines
# ──────────────────────────────────────────────────────────────────────────────

"""
    baseline_results_from_git(
        repo_dir;
        ref_branch = "origin/numerics-baselines",
        filename = METRICS_FILENAME,
        current_commit = "",
        limit = 30,
    )

Read up to `limit` published numerics results (newest first) from the history of
`filename` on `ref_branch`, excluding entries matching `current_commit`. Returns
an empty vector if `ref_branch` does not exist or has no `filename` commits.
"""
function baseline_results_from_git(
    repo_dir::AbstractString;
    ref_branch::AbstractString = "origin/numerics-baselines",
    filename::AbstractString = METRICS_FILENAME,
    current_commit::AbstractString = "",
    limit::Integer = 30,
)
    success(
        pipeline(
            `git -C $repo_dir rev-parse --verify --quiet $ref_branch`;
            stdout = devnull,
            stderr = devnull,
        ),
    ) || return Dict{String, Any}[]
    commits = try
        readlines(
            pipeline(
                `git -C $repo_dir log -n $(limit + 1) --format=%H $ref_branch -- $filename`;
                stderr = devnull,
            ),
        )
    catch
        return Dict{String, Any}[]
    end
    out = Dict{String, Any}[]
    for sha in commits
        length(out) >= limit && break
        isempty(sha) && continue
        r = try
            raw = read(
                pipeline(`git -C $repo_dir show $(sha):$(filename)`; stderr = devnull),
                String,
            )
            JSON.parse(raw; dicttype = Dict{String, Any})
        catch
            continue
        end
        get(r, "commit", "") == current_commit && continue
        push!(out, r)
    end
    return out
end

"""
    baseline_candidates(
        baseline,
        current_commit;
        repo_dir = nothing,
        ref_branch = "origin/numerics-baselines",
        limit = 30,
    )

Parsed baseline results dicts, newest first, excluding results of `current_commit`:
from `baseline` (a file, or a directory searched for `numerics_metrics.json`) if
given, otherwise from `ref_branch` in `repo_dir` (`nothing` off Buildkite).
"""
function baseline_candidates(
    baseline,
    current_commit;
    repo_dir = nothing,
    ref_branch::AbstractString = "origin/numerics-baselines",
    limit::Integer = 30,
)
    if isnothing(baseline)
        isnothing(repo_dir) && return Dict{String, Any}[]
        return baseline_results_from_git(
            repo_dir;
            ref_branch,
            current_commit,
            limit,
        )
    end
    files =
        isfile(baseline) ? [baseline] :
        sort(
            [
                joinpath(r, f) for (r, _, fs) in walkdir(baseline) for
                f in fs if f == METRICS_FILENAME
            ];
            by = mtime,
            rev = true,
        )
    out = Dict{String, Any}[]
    for f in files
        length(out) >= limit && break
        r = try
            read_json(f)
        catch
            continue
        end
        get(r, "commit", "") == current_commit && continue
        push!(out, r)
    end
    return out
end

# ──────────────────────────────────────────────────────────────────────────────
# Report
# ──────────────────────────────────────────────────────────────────────────────

include("report.jl")

end # module

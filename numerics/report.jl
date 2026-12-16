# The report of the numerics suite. It is written as markdown, which
# `NumericsPlots.report_pdf` lays out as the PDF artifact. Included in `NumericsMetrics`.

fmtv(x) =
    x isa Bool ? string(x) :
    x isa Real ? (isfinite(x) ? @sprintf("%.4g", x) : "—") :
    x isa Tuple ? "[" * join(map(fmtv, x), ", ") * "]" :
    isnothing(x) ? "—" : string(x)

const MODE_LABEL = Dict(:enforce => "FAIL", :warn => "WARN", :report => "NOTE")

const LEGEND =
    "FAIL: an enforced gate fails. WARN: a warning gate fails. NOTE: a reported " *
    "metric is outside its bound."

# The areas of the outcome of an experiment, matched in order against a metric name
# without its experiment prefix.
const AREAS = [
    "runs" => r"(^|\.)completed$",
    "stability" => r"^stable_max_dt$",
    "Newton" => r"newton",
    "convergence" => r"\.(err_production|order)$|^convergence\.",
    "Float32" => r"float32_err$",
    "reference run" => r"^reference_run\.",
    "oscillation" => r"^oscillation\.",
    "robustness" => r"^robustness\.",
    "rest state" => r"\.max_abs_(w|dta)$",
]

function area_of(metric)
    for (area, re) in AREAS
        occursin(re, metric) && return area
    end
    return "other"
end

split_metric(metric) = (m = match(r"^([^/]+)/(.*)$", metric); (m[1], m[2]))

"""
    status_label(gate_results)

The worst outcome among `gate_results`: `FAIL` (an enforced gate fails), `WARN` (a
warning gate fails), `NOTE` (a reported metric is outside its bound), `PASS`, or `N/A`
(nothing checked).
"""
function status_label(gate_results)
    failed = filter(r -> r.status == :fail, gate_results)
    any(r -> r.mode == :enforce, failed) && return "FAIL"
    any(r -> r.mode == :warn, failed) && return "WARN"
    isempty(failed) || return "NOTE"
    any(r -> r.status == :pass, gate_results) && return "PASS"
    return "N/A"
end

fmt(x) = x isa Real && !(x isa Bool) ? (isfinite(x) ? @sprintf("%.3g", x) : "—") : fmtv(x)

hours(x) = isnumber(x) ? @sprintf("%.2f h", x / 3600) : "never"

# A metric value as the report shows it (times of events in hours).
show_value(metric, x) = occursin(".timing.", metric) ? hours(x) : fmt(x)

"""
    relative_change(value, base)

`(value - base) / |base|` formatted as a percentage, or `""` when not defined.
"""
function relative_change(value, base)
    (isnumber(value) && isnumber(base) && base != 0) || return ""
    pct = 100 * (value - base) / abs(base)
    return abs(pct) >= 1e5 ? @sprintf("%+.1e%%", pct) : @sprintf("%+.1f%%", pct)
end

"""
    changes(gate_results)

How every gated metric compares with the baseline, one named tuple per metric with
fields `metric`, `value`, `baseline`, `verdict`, and `why`. `verdict` is `:worse` (a
gate fails, or a run no longer completes), `:changed` (a two-sided gate fails, or the
metric is defined in only one of the two),
`:better` (beyond the gate's tolerance in the good direction, or a run completes that
did not on the baseline), `:failing` (a run fails on both), or `:same`.
"""
function changes(gate_results)
    rank = Dict(:worse => 5, :failing => 4, :changed => 3, :better => 2, :same => 1)
    out = Dict{String, NamedTuple}()
    for r in gate_results
        verdict = if r.check == "true"
            r.value isa Bool || continue
            if r.status == :fail
                r.baseline === false ? :failing : :worse
            else
                r.baseline === false ? :better : continue
            end
        elseif r.check in ("no_increase", "no_decrease")
            r.status == :na && continue
            two_sided = r.bound isa Tuple
            if r.status == :fail && isnothing(r.bound)
                :changed # defined in only one of the two
            elseif r.status == :fail
                two_sided ? :changed : :worse
            elseif two_sided
                :same
            else
                tol = abs(r.bound - r.baseline)
                good =
                    r.check == "no_increase" ? r.baseline - r.value : r.value - r.baseline
                good > tol ? :better : :same
            end
        else
            continue
        end
        prev = get(out, r.metric, nothing)
        if isnothing(prev) || rank[verdict] > rank[prev.verdict]
            out[r.metric] =
                (; r.metric, r.value, baseline = r.baseline, verdict, why = r.why)
        end
    end
    return sort(collect(values(out)); by = c -> c.metric)
end

"""
    magnitude(c)

How far a change goes, for ordering: the absolute log ratio of value and baseline
(`Inf` for runs that stop or start completing).
"""
function magnitude(c)
    (c.value isa Bool || c.baseline isa Bool) && return Inf
    (isnumber(c.value) && isnumber(c.baseline)) || return 0.0
    a, b = abs(c.value), abs(c.baseline)
    (a > 0 && b > 0) || return Inf
    return abs(log(a / b))
end

"""
    report_markdown(gate_results; current, baseline, baseline_label, figures = String[],
        image = basename, title = "Numerics suite", details = true)

Markdown report of the suite results `current` (a results dictionary, see
`merge_results`) against `baseline` (the same, or `nothing`): a summary table of the
experiments, what changed against the baseline, and the gates that fail. With
`details`, a section per experiment follows, with tables of every analysis and the
figures among `figures` (the files of the figures; `image(file)` is the address at which
the report shows one).
"""
function report_markdown(
    gate_results;
    current,
    baseline,
    baseline_label,
    figures = String[],
    image = basename,
    title = "Numerics suite",
    details = true,
)
    io = IOBuffer()
    flat = flat_metrics(current)
    flat_base = isnothing(baseline) ? nothing : flat_metrics(baseline)
    println(io, "## ", title, ": ", status_label(gate_results), "\n")
    println(io, "Commit `", first(get(current, "commit", "?"), 8), "` against ",
        baseline_label, ".\n")

    names = sort(collect(keys(current["experiments"])))
    by_experiment = Dict(
        n => filter(r -> first(split_metric(r.metric)) == n, gate_results)
        for n in names
    )
    summary_table(io, names, current, baseline, by_experiment)
    isnothing(baseline) || baseline_section(io, gate_results, flat, flat_base, current)
    gates_section(io, gate_results)

    history = filter(f -> basename(f) == "numerics_history.png", figures)
    if !isempty(history)
        println(io, "### History over merged commits\n")
        println(io, img(image(first(history))), "\n")
    end

    details || return String(take!(io))
    for n in names
        exp = current["experiments"][n]
        bexp = isnothing(baseline) ? nothing : get(baseline["experiments"], n, nothing)
        # A section that cannot be written (e.g. from results of an older layout)
        # leaves the rest of the report.
        section = IOBuffer()
        try
            experiment_section(section, n, exp, bexp, by_experiment[n], figures, image)
        catch err
            section = IOBuffer()
            println(section, "**", n, ":** the section could not be written (",
                sprint(showerror, err), ").\n")
        end
        write(io, take!(section))
    end
    return String(take!(io))
end

img(src; width = "100%") = "<img src=\"$src\" width=\"$width\">"

metric(exp, k) = isnothing(exp) ? nothing : get(get(exp, "metrics", Dict()), k, nothing)

"""
    against(value, base; scale = 1, unit = "")

`value`, and its change against the baseline when there is one.
"""
function against(value, base; scale = 1, unit = "")
    s = isnumber(value) ? fmt(value / scale) * unit : fmtv(value)
    change = relative_change(value, base)
    return isempty(change) || change in ("+0.0%", "-0.0%") ? s : "$s ($change)"
end

area_results(results, area) = filter(r -> area_of(last(split_metric(r.metric))) == area,
    results)

cost_minutes(exp) =
    isnothing(exp) ? nothing :
    sum(Float64(v) for v in values(get(exp, "timings", Dict())); init = 0.0) / 60

function summary_table(io, names, current, baseline, by_experiment)
    println(io,
        "| experiment | outcome | runs | stable dt | ρe_tot error (order) | smallest lag-1 | cost |",
    )
    println(io, "|---|---|---|---|---|---|---|")
    for n in names
        exp = current["experiments"][n]
        bexp = isnothing(baseline) ? nothing : get(baseline["experiments"], n, nothing)
        m(k) = metric(exp, k)
        b(k) = metric(bexp, k)
        rs = by_experiment[n]
        bad = [
            a for (a, _) in AREAS if flag_of(status_label(area_results(rs, a))) != ""
        ]
        outcome = status_label(rs) * (isempty(bad) ? "" : ": " * join(bad, ", "))
        runs = filter(r -> r.value isa Bool, area_results(rs, "runs"))
        e = m("c.ρe_tot.err_production")
        cells = [
            outcome,
            isempty(runs) ? "" :
            "$(count(r -> r.value === true, runs))/$(length(runs))",
            !isnumber(m("stable_max_dt")) ? "" :
            m("stable_max_dt") > 0 ?
            against(m("stable_max_dt"), b("stable_max_dt"); unit = " s") : "none",
            isnumber(e) ?
            against(e, b("c.ρe_tot.err_production")) * " (" * fmt(m("c.ρe_tot.order")) *
            ")" : "",
            smallest_lag1(exp),
            against(cost_minutes(exp), cost_minutes(bexp); unit = " min"),
        ]
        println(io, "| **", n, "** | ", join(cells, " | "), " |")
    end
    println(io, "\n", LEGEND, "\n")
end

"""
    worst_oscillations(exp)

The components of the experiment results `exp` with the smallest lag-1 autocorrelation
of their increments, smallest first (`variable`, `level`, `r`).
"""
worst_oscillations(exp) = filter(
    w -> w isa AbstractDict && haskey(w, "variable") && isnumber(get(w, "r", nothing)),
    get(get(get(exp, "data", Dict()), "step_map", Dict()), "oscillation", []),
)

function smallest_lag1(exp)
    worst = worst_oscillations(exp)
    isempty(worst) && return ""
    w = first(worst)
    return fmt(w["r"]) * " (`" * w["variable"] * "` L" * string(w["level"]) * ")"
end

function baseline_section(io, gate_results, flat, flat_base, current)
    cs = filter(c -> c.verdict != :same, changes(gate_results))
    order = Dict(:worse => 1, :failing => 2, :changed => 3, :better => 4)
    println(io, "### Against the baseline\n")
    counts = [
        "$(count(c -> c.verdict == v, cs)) $(replace(string(v), "failing" => "failing on both"))"
        for v in (:worse, :changed, :better, :failing) if any(c -> c.verdict == v, cs)
    ]
    println(io,
        isempty(cs) ? "Every gated metric is within its tolerance of the baseline." :
        join(counts, ", ") * "; every other gated metric is within its tolerance.",
        "\n")
    if !isempty(cs)
        limit = 20
        println(io, "| | metric | here | baseline | change |\n|---|---|---|---|---|")
        for c in first(sort(cs; by = c -> (order[c.verdict], -magnitude(c))), limit)
            println(io, "| ", uppercase(string(c.verdict)), " | `", c.metric, "` | ",
                show_value(c.metric, c.value), " | ", show_value(c.metric, c.baseline),
                " | ", relative_change(c.value, c.baseline), " |")
        end
        length(cs) > limit && println(io, "\n…and ", length(cs) - limit, " more.")
        println(io)
    end
    missing_metrics = sort(collect(setdiff(keys(flat_base), keys(flat))))
    isempty(missing_metrics) && return nothing
    parts = String[]
    for e in sort(unique(first.(split_metric.(missing_metrics))))
        k = count(m -> startswith(m, "$e/"), missing_metrics)
        push!(parts,
            haskey(current["experiments"], e) ? "$e ($k metrics)" : "$e (the experiment)")
    end
    println(io, "Only in the baseline: ", join(parts, ", "), ".\n")
end

function experiment_section(io, name, exp, bexp, results, figures, image)
    data = get(exp, "data", Dict())
    figure(kind) = (f = filter(f -> basename(f) == "$(name)_$kind.png", figures);
        isempty(f) ? nothing : first(f))
    show_figure(kind) =
        (f = figure(kind); isnothing(f) || println(io, img(image(f)), "\n"))
    m(k) = metric(exp, k)
    b(k) = metric(bexp, k)
    status_of(pred) = status_label(filter(r -> pred(last(split_metric(r.metric))), results))
    keys_matching(re) = sort(filter(k -> occursin(re, k), collect(keys(exp["metrics"]))))

    timings = get(exp, "timings", Dict())
    if !isempty(timings)
        btimings = isnothing(bexp) ? Dict() : get(bexp, "timings", Dict())
        print(io, "**Cost:** ",
            join(
                [
                    "$(replace(k, "_" => " ")) " * against(Float64(v) / 60,
                        haskey(btimings, k) ? Float64(btimings[k]) / 60 : nothing;
                        unit = " min") for (k, v) in sort(collect(timings))
                ], ", "))
        w = m("production.wall_per_simulated_hour")
        isnumber(w) && print(io, "; ",
            against(w, b("production.wall_per_simulated_hour"); unit = " s"),
            " per simulated hour at the production step")
        println(io, ".\n")
    end
    for (k, v) in sort([(k, v) for (k, v) in data if k isa String && endswith(k, ".error")])
        println(io, "**FAIL: the ", replace(k, ".error" => ""), " analysis failed:**\n")
        println(io, "```\n", first(string(v), 1000), "\n```\n")
    end
    # steps from the spun-up state and the atmosphere at rest have their own section,
    # and analyses that failed are shown above
    shown_elsewhere(k) =
        occursin(r"^(oscillation|robustness|analysis)\.", k) ||
        haskey(exp["metrics"], replace(k, r"\.completed$" => ".max_abs_w"))
    incomplete = filter(
        r -> r.value === false && !shown_elsewhere(last(split_metric(r.metric))),
        results,
    )
    if !isempty(incomplete)
        println(io, "**Runs that did not complete:** ",
            join(
                [
                    "`$(replace(last(split_metric(r.metric)), ".completed" => ""))`" *
                    (r.baseline === false ? " (also on the baseline)" : "") for
                    r in incomplete
                ],
                ", "), ".\n")
    end

    c = get(data, "convergence", Dict())
    if haskey(c, "ladder")
        convergence_section(io, c, m, b, status_of, keys_matching)
        show_figure("convergence")
        reference_section(io, c, m, b, status_of, keys_matching)
        show_figure("reference_timeseries")
        show_figure("reference_profiles")
        show_figure("reference_tops")
    end
    if haskey(data, "step_map") && !isempty(keys_matching(r"^(oscillation|robustness)\."))
        step_map_section(io, data["step_map"], m, b, status_of, keys_matching)
        show_figure("oscillation")
    end
    if !isempty(keys_matching(r"\.max_abs_w$"))
        rest_state_section(io, get(data, "rest_state", Dict()), m, b, status_of,
            keys_matching)
        show_figure("rest_state")
    end
    if !isnothing(figure("changes"))
        println(io, "### Changes against the baseline\n")
        show_figure("changes")
    end
end

heading(io, status, text) =
    println(io, "### ", text, status in ("PASS", "N/A") ? "" : ": $status", "\n")

dt_value(tag) = something(tryparse(Float64, tag), Inf)

function convergence_section(io, c, m, b, status_of, keys_matching)
    full = sort(keys_matching(r"^full\.dt[^.]+\.completed$");
        by = k -> dt_value(replace(k, r"^full\.dt|\.completed$" => "")))
    heading(io,
        status_of(k -> occursin(r"^(stable_max_dt|full\.|production\.completed)", k)),
        "Stability")
    if m("stable_max_dt") == 0
        print(io, "The whole case fails at the production step.")
    else
        print(io, "The whole case completes up to dt = ",
            against(m("stable_max_dt"), b("stable_max_dt"); unit = " s"), ".")
    end
    failed = [replace(k, r"^full\.dt|\.completed$" => "") for k in full if m(k) === false]
    isempty(failed) || print(io, " Failed at ", join(failed, ", "), " s.")
    println(io, "\n")

    n = get(c, "newton_iterations", nothing)
    heading(io,
        status_of(
            k ->
                occursin(r"\.(err_production|order|float32_err)$|newton|^convergence\.", k),
        ),
        "Time-step convergence")
    spinup_dt = get(c, "spinup_dt", nothing)
    ref_dt = get(c, "reference_dt", nothing)
    spinup_note =
        isnumber(spinup_dt) && isnumber(ref_dt) && spinup_dt != ref_dt ?
        " (spun up at dt = $(fmt(spinup_dt)) s)" : ""
    println(io, "Relative RMS error after ", fmt(get(c, "window", nothing)), " s at dt = ",
        fmt(get(c, "production_dt", nothing)), " s, against dt = ",
        fmt(ref_dt), " s; worst of ",
        length(get(c, "start_times", [])),
        " start states", spinup_note,
        ". Order: p of a fit of C (dtᵖ − dt_refᵖ) to the errors over dt ",
        isnumber(get(c, "order_max_dt", nothing)) ? "≤ $(fmt(c["order_max_dt"])) s" :
        "of the ladder", ". Levels are weighted by layer thickness, and those of ",
        "draft variables also by the draft's ρa.\n")
    vars =
        [replace(k, ".err_production" => "") for k in keys_matching(r"\.err_production$")]
    isempty(vars) && return nothing
    has_newton = !isnothing(n) && any(v -> isnumber(m("$v.newton_err")), vars)
    has_f32 = any(v -> isnumber(m("$v.float32_err")), vars)
    print(io, "| | variable | error | order |")
    has_newton && print(io, " error, $n Newton | order, $n Newton | default vs $n Newton |")
    has_f32 && print(io, " Float32 |")
    println(io, "\n|---|---|---|---|", has_newton ? "---|---|---|" : "",
        has_f32 ? "---|" : "")
    for v in vars
        print(io, "| ", flag_of(status_of(k -> startswith(k, "$v."))), " | `", v, "` | ",
            against(m("$v.err_production"), b("$v.err_production")), " | ",
            fmt(m("$v.order")), " |")
        has_newton &&
            print(io, " ", fmt(m("$v.err_production_newton$n")), " | ",
                fmt(m("$v.order_newton$n")), " | ", fmt(m("$v.newton_err")), " |")
        has_f32 && print(io, " ", fmt(m("$v.float32_err")), " |")
        println(io)
    end
    println(io)
    if isnumber(m("convergence.min_q_tot"))
        wparts = [
            "min q_tot " * fmt(m("convergence.min_q_tot")),
            "min q_vap " * fmt(m("convergence.min_q_vap")),
        ]
        isnumber(m("convergence.min_condensate")) &&
            push!(wparts, "min condensate " * fmt(m("convergence.min_condensate")))
        println(io, "**Water non-negativity (kg/kg):** ",
            suffix_flag(status_of(k -> startswith(k, "convergence.min_"))),
            join(wparts, "; "), ".\n")
    end
end

# The label of a table cell or line: blank unless something failed.
flag_of(status) = status in ("PASS", "N/A") ? "" : status
suffix_flag(status) = (f = flag_of(status); isempty(f) ? "" : "$f ")

function reference_section(io, c, m, b, status_of, keys_matching)
    stats = get(c, "reference_run", Dict())
    feats = get(c, "reference_features", Dict())
    window = get(c, "averaging_window", nothing)
    means = keys_matching(r"^reference_run\..+\.mean$")
    features = keys_matching(r"^reference_run\.(feature|timing)\.")
    completed = m("reference_run.completed")
    isempty(means) && isempty(features) && isnothing(completed) && return nothing
    heading(io, status_of(k -> startswith(k, "reference_run.")),
        "Reference run (dt = $(fmt(get(c, "reference_dt", nothing))) s)")
    completed === false && println(io, "**FAIL: the reference run did not complete.**\n")
    isempty(means) && isempty(features) && return nothing
    w =
        isnothing(window) ? "" :
        "Means over $(hours(window[1]))–$(hours(window[2])) (profiles: vertical mean, weighted by layer thickness). "
    println(io, w, "Features do not depend on the exact timing of events.\n")
    println(io, "| | quantity | value |\n|---|---|---|")
    for k in means
        s = replace(k, r"^reference_run\.|\.mean$" => "")
        units = get(get(stats, s, Dict()), "units", "")
        println(io, "| ", flag_of(status_of(==(k))), " | mean ", s, " [", units, "] | ",
            against(m(k), b(k)), " |")
    end
    for k in features
        f = replace(k, r"^reference_run\.(feature|timing)\." => "")
        value = if occursin(".timing.", k)
            v, bv = m(k), b(k)
            hours(v) *
            (
                isnumber(v) && isnumber(bv) && v != bv ?
                @sprintf(" (%+.0f min)", (v - bv) / 60) : ""
            )
        else
            against(m(k), b(k))
        end
        units =
            occursin(".timing.", k) ? "" :
            " [" * get(get(feats, f, Dict()), "units", "") * "]"
        println(io, "| ", flag_of(status_of(==(k))), " | ", replace(f, "_" => " "), units,
            " | ", value, " |")
    end
    println(io)
end

function step_map_section(io, s, m, b, status_of, keys_matching)
    heading(io, status_of(k -> occursin(r"^(oscillation|robustness)\.", k)),
        "Steps from the spun-up state")
    if isnumber(m("oscillation.fraction_negative"))
        print(io, "**Oscillation:** ",
            suffix_flag(status_of(k -> startswith(k, "oscillation."))),
            "fraction of the ", fmtv(m("oscillation.components")),
            " components whose increments flip sign every step ",
            against(m("oscillation.fraction_negative"), b("oscillation.fraction_negative")),
            "; smallest lag-1 autocorrelation ", fmt(m("oscillation.min_autocorr")),
            ". A component oscillates when its autocorrelation is below -0.5.\n")
        worst = worst_oscillations(Dict("data" => Dict("step_map" => s)))
        if !isempty(worst)
            println(io, "| variable | level | lag-1 autocorrelation |\n|---|---|---|")
            for w in first(worst, 5)
                println(io, "| `", w["variable"], "` | ", w["level"], " | ", fmt(w["r"]),
                    " |")
            end
            println(io)
        end
    end
    if isnumber(m("robustness.finite_fraction"))
        wparts = String[]
        isnumber(m("robustness.min_q_tot")) &&
            push!(wparts, "min q_tot " * fmt(m("robustness.min_q_tot")))
        isnumber(m("robustness.min_q_vap")) &&
            push!(wparts, "min q_vap " * fmt(m("robustness.min_q_vap")))
        isnumber(m("robustness.min_condensate")) &&
            push!(wparts, "min condensate " * fmt(m("robustness.min_condensate")))
        water_str =
            isempty(wparts) ? "" : "; water minima [kg/kg]: " * join(wparts, ", ")
        println(io, "**Robustness:** ",
            suffix_flag(status_of(k -> startswith(k, "robustness."))),
            "fraction of perturbed steps that stay finite ",
            fmt(m("robustness.finite_fraction")),
            "; largest relative change of dry-air mass ",
            against(m("robustness.max_rel_dry_mass_change"),
                b("robustness.max_rel_dry_mass_change")), water_str, ".\n")
    end
end

function rest_state_section(io, data, m, b, status_of, keys_matching)
    adjustment(k) = isnumber(m(k)) ? " (" * fmt(m(k)) * ")" : ""
    heading(io, status_of(k -> occursin(r"\.(max_abs_w|max_abs_dta|completed)$", k)),
        "Atmosphere at rest")
    println(io, "After the first diagnostics period, which holds the adjustment of the ",
        "initial profile (shown in parentheses).\n")
    println(io, "| | variant | max \\|w\\| [m/s] | max \\|ΔT\\| [K] |\n|---|---|---|---|")
    for k in keys_matching(r"\.max_abs_w$")
        v = replace(k, ".max_abs_w" => "")
        completed = m("$v.completed") !== false
        println(io, "| ", flag_of(status_of(x -> startswith(x, "$v."))), " | ", v, " | ",
            completed ? against(m(k), b(k)) * adjustment("$v.adjustment_max_abs_w") :
            "did not complete", " | ",
            completed ?
            against(m("$v.max_abs_dta"), b("$v.max_abs_dta")) *
            adjustment("$v.adjustment_max_abs_dta") : "", " |")
    end
    println(io)
    for (v, d) in sort(collect(data); by = first)
        d isa AbstractDict && !isempty(get(d, "error", "")) || continue
        println(io, "**", v, " failed:**\n\n```\n", d["error"], "\n```\n")
    end
end

bound_text(r) =
    r.check == "true" ? "" :
    isnothing(r.bound) ? " (defined in one build only)" :
    " (bound $(r.bound isa Tuple ? join(map(x -> show_value(r.metric, x), r.bound), "–") :
        show_value(r.metric, r.bound)))"

"""
    gates_section(io, gate_results; limit = 6)

The gates that fail: a count of the metrics that differ from the baseline per outcome
(they are listed against the baseline), and one line for every other gate, with its
outcome, why it exists, and up to `limit` of the metrics that fail it.
"""
function gates_section(io, gate_results; limit = 6)
    failed = filter(r -> r.status == :fail, gate_results)
    isempty(failed) && return nothing
    println(io, "### Gates that fail\n")
    rank = Dict(:enforce => 1, :warn => 2, :report => 3)
    # regressions against the baseline are listed above, so only counted here
    regression(r) = r.check in ("no_increase", "no_decrease")
    for mode in (:enforce, :warn, :report)
        k = length(unique(r.metric for r in failed if r.mode == mode && regression(r)))
        k > 0 && println(io, "- **", MODE_LABEL[mode], "** ", k,
            k == 1 ? " metric differs" : " metrics differ",
            " from the baseline beyond tolerance (see above).")
    end
    groups = Dict{Tuple{Symbol, String}, Vector{Any}}()
    for r in filter(!regression, failed)
        push!(get!(groups, (r.mode, r.why), []), r)
    end
    for (mode, why) in sort(collect(keys(groups)); by = g -> (rank[g[1]], g[2]))
        rs = groups[(mode, why)]
        items = [
            "`$(r.metric)`" *
            (r.value isa Bool ? "" : " " * show_value(r.metric, r.value) * bound_text(r))
            for r in first(rs, limit)
        ]
        println(io, "- **", MODE_LABEL[mode], "** ", why, " ", join(items, ", "),
            length(rs) > limit ? " and $(length(rs) - limit) more" : "", ".")
    end
    println(io)
end

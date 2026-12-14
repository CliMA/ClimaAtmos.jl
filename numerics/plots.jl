"""
    NumericsPlots

Figures of the numerics suite. Every figure overlays the baseline (dashed) when one is
given.
"""
module NumericsPlots

import CairoMakie as CM

const COLORS = CM.Makie.wong_colors()

asfloat(x) = isnothing(x) ? NaN : Float64(x)
asvector(x) = isnothing(x) ? Float64[] : Float64[asfloat(v) for v in x]

"""
    experiment_figures(current, baseline, out_dir)

Write the figures of every experiment in the results dictionary `current` to `out_dir`,
overlaying `baseline` (a results dictionary or `nothing`). Returns the file names.
"""
function experiment_figures(current, baseline, out_dir)
    files = String[]
    for (name, exp) in current["experiments"]
        base = isnothing(baseline) ? nothing : get(baseline["experiments"], name, nothing)
        # A figure that cannot be drawn (e.g. from results of an older layout) leaves
        # the others and the report.
        try
            data = get(exp, "data", Dict())
            bdata = isnothing(base) ? Dict() : get(base, "data", Dict())
            if haskey(get(data, "convergence", Dict()), "stats")
                c, b = data["convergence"], get(bdata, "convergence", nothing)
                push!(
                    files,
                    convergence_figure(
                        name,
                        c,
                        b,
                        joinpath(out_dir, "$(name)_convergence.png"),
                    ),
                )
            end
            reference = get(get(data, "convergence", Dict()), "reference_run", nothing)
            if !isnothing(reference) && !isempty(reference)
                bref = get(get(bdata, "convergence", Dict()), "reference_run", nothing)
                for f in (
                    reference_timeseries_figure(name, data["convergence"], reference, bref,
                        joinpath(out_dir, "$(name)_reference_timeseries.png")),
                    reference_profiles_figure(name, data["convergence"], reference, bref,
                        joinpath(out_dir, "$(name)_reference_profiles.png")),
                    reference_tops_figure(name, data["convergence"],
                        get(data["convergence"], "reference_features", Dict()),
                        get(
                            get(bdata, "convergence", Dict()),
                            "reference_features",
                            nothing,
                        ),
                        joinpath(out_dir, "$(name)_reference_tops.png")),
                )
                    isnothing(f) || push!(files, f)
                end
            end
            profile = get(get(data, "step_map", Dict()), "oscillation_profile", nothing)
            if !isnothing(profile) && !isempty(profile)
                bprofile = get(get(bdata, "step_map", Dict()), "oscillation_profile",
                    nothing)
                push!(
                    files,
                    oscillation_figure(name, profile, bprofile,
                        joinpath(out_dir, "$(name)_oscillation.png")),
                )
            end
            if haskey(data, "rest_state") && !isempty(data["rest_state"])
                f = rest_state_figure(name, data["rest_state"],
                    get(bdata, "rest_state", nothing),
                    joinpath(out_dir, "$(name)_rest_state.png"))
                isnothing(f) || push!(files, f)
            end
        catch err
            @warn "Numerics suite: could not draw the figures of $name" exception = err
        end
    end
    return files
end

function convergence_figure(name, c, b, file)
    stats = sort(collect(keys(c["stats"])))
    ncol = min(4, length(stats))
    nrow = cld(length(stats), ncol)
    fig = CM.Figure(; size = (330 * ncol, 290 * nrow))
    ladder = asvector(c["ladder"])
    for (i, s) in enumerate(stats)
        st = c["stats"][s]
        ax = CM.Axis(fig[fldmod1(i, ncol)...];
            xscale = log10, yscale = log10, xlabel = "dt [s]",
            ylabel = st["norm"] == "absolute" ? "error [$(st["units"])]" : "relative error",
            title = s)
        err = asvector(st["errors"])
        ok = isfinite.(err) .& (err .> 0)
        any(ok) && CM.scatterlines!(
            ax,
            ladder[ok],
            err[ok];
            color = COLORS[1],
            label = "this build",
        )
        if !isnothing(b) && haskey(b["stats"], s)
            be = asvector(b["stats"][s]["errors"])
            bl = asvector(b["ladder"])
            bok = isfinite.(be) .& (be .> 0)
            any(bok) && CM.scatterlines!(ax, bl[bok], be[bok]; color = COLORS[2],
                linestyle = :dash, label = "baseline")
        end
        if any(ok)
            # first-order guide through the smallest error
            i0 = findfirst(ok)
            CM.lines!(ax, ladder[ok], err[i0] .* ladder[ok] ./ ladder[i0];
                color = :gray, linestyle = :dot, label = "order 1")
        end
        if haskey(st, "errors_newton")
            en = asvector(st["errors_newton"])
            nok = isfinite.(en) .& (en .> 0)
            any(nok) && CM.scatterlines!(ax, ladder[nok], en[nok]; color = COLORS[3],
                marker = :utriangle,
                label = "$(c["newton_iterations"]) Newton iterations")
        end
        CM.vlines!(ax, [asfloat(c["production_dt"])]; color = :gray80)
        i == 1 && CM.axislegend(ax; position = :lt, framevisible = false, labelsize = 9)
    end
    CM.Label(fig[0, :],
        "$name: error after $(asfloat(c["window"])) s from states of the reference run,\nagainst dt = $(c["reference_dt"]) s (gray line: production dt)";
        fontsize = 14)
    CM.save(file, fig)
    return file
end

"""
Time series of the scalar statistics of the reference run (10-minute means), with the
baseline's dashed and the averaging window shaded.
"""
function reference_timeseries_figure(name, c, ref, bref, file)
    stats =
        sort([s for (s, st) in ref if st["kind"] == "scalar" && !isnothing(st["series"])])
    isempty(stats) && return nothing
    fig = CM.Figure(; size = (480 * length(stats), 340))
    window = asvector(get(c, "averaging_window", nothing)) ./ 3600
    for (i, s) in enumerate(stats)
        st = ref[s]
        ax = CM.Axis(
            fig[1, i];
            xlabel = "time [h]",
            ylabel = "$s [$(st["units"])]",
            title = s,
        )
        length(window) == 2 && CM.vspan!(ax, window[1], window[2]; color = (:gray, 0.15))
        CM.lines!(ax, asvector(st["t"]) ./ 3600, asvector(st["series"]);
            color = COLORS[1], label = "this build")
        if !isnothing(bref) && haskey(bref, s) && !isnothing(bref[s]["series"])
            CM.lines!(ax, asvector(bref[s]["t"]) ./ 3600, asvector(bref[s]["series"]);
                color = COLORS[2], linestyle = :dash, label = "baseline")
        end
        i == 1 && CM.axislegend(ax; position = :lt, framevisible = false, labelsize = 9)
    end
    CM.Label(fig[0, :],
        "$name: reference run (dt = $(c["reference_dt"]) s)\nshaded: averaging window";
        fontsize = 14)
    CM.save(file, fig)
    return file
end

"""
Profiles of the reference run averaged over the averaging window, with the baseline's
dashed.
"""
function reference_profiles_figure(name, c, ref, bref, file)
    stats = sort([
        s for (s, st) in ref if st["kind"] == "profile" && !isnothing(st["mean"]) &&
            !isnothing(st["z"])
    ])
    isempty(stats) && return nothing
    ncol = min(4, length(stats))
    nrow = cld(length(stats), ncol)
    fig = CM.Figure(; size = (280 * ncol, 340 * nrow))
    for (i, s) in enumerate(stats)
        st = ref[s]
        ax = CM.Axis(fig[fldmod1(i, ncol)...]; xlabel = "$s [$(st["units"])]",
            ylabel = "z [km]", title = s)
        CM.lines!(ax, asvector(st["mean"]), asvector(st["z"]) ./ 1000;
            color = COLORS[1], label = "this build")
        if !isnothing(bref) && haskey(bref, s) && !isnothing(bref[s]["mean"]) &&
           !isnothing(bref[s]["z"])
            CM.lines!(ax, asvector(bref[s]["mean"]), asvector(bref[s]["z"]) ./ 1000;
                color = COLORS[2], linestyle = :dash, label = "baseline")
        end
        i == 1 && CM.axislegend(ax; position = :rt, framevisible = false, labelsize = 9)
    end
    w = asvector(get(c, "averaging_window", nothing)) ./ 3600
    CM.Label(fig[0, :],
        "$name: reference run (dt = $(c["reference_dt"]) s), mean over " *
        (length(w) == 2 ? "$(w[1])–$(w[2]) h" : "the averaging window"); fontsize = 14)
    CM.save(file, fig)
    return file
end

"""
    oscillation_figure(name, profile, bprofile, file)

Lag-1 autocorrelation of the increments of every variable by level (`profile`: variable
name => values by level), with the baseline's dashed and the -0.5 below which a
component oscillates.
"""
function oscillation_figure(name, profile, bprofile, file)
    vars = sort(collect(keys(profile)))
    ncol = min(5, length(vars))
    nrow = cld(length(vars), ncol)
    fig = CM.Figure(; size = (240 * ncol, 280 * nrow))
    for (i, v) in enumerate(vars)
        ax = CM.Axis(fig[fldmod1(i, ncol)...]; xlabel = "lag-1 autocorrelation",
            ylabel = "level", title = v, limits = ((-1, 1), nothing))
        CM.vlines!(ax, [-0.5]; color = :gray, linestyle = :dot)
        for (x, color, linestyle, label) in (
            (profile[v], COLORS[1], :solid, "this build"),
            (isnothing(bprofile) ? nothing : get(bprofile, v, nothing), COLORS[2], :dash,
                "baseline"),
        )
            isnothing(x) && continue
            r = asvector(x)
            ok = isfinite.(r)
            any(ok) && CM.scatterlines!(ax, r[ok], findall(ok); color, linestyle,
                markersize = 4, label)
        end
        i == 1 && CM.axislegend(ax; position = :lt, framevisible = false, labelsize = 9)
    end
    CM.Label(fig[0, :],
        "$name: lag-1 autocorrelation of the increments over production steps\n(dotted: -0.5, below which a component oscillates; no point: negligible increments)";
        fontsize = 14)
    CM.save(file, fig)
    return file
end

"""
Largest |w| over time in every variant of the atmosphere at rest, with the baseline's
dashed.
"""
function rest_state_figure(name, d, b, file)
    variants = sort([v for (v, x) in d if haskey(x, "t")])
    isempty(variants) && return nothing
    fig = CM.Figure(; size = (420 * length(variants), 320))
    for (i, v) in enumerate(variants)
        ax = CM.Axis(fig[1, i]; xlabel = "time [h]", ylabel = "max |w| [m s-1]",
            yscale = log10, title = v)
        for (x, color, linestyle, label) in (
            (d[v], COLORS[1], :solid, "this build"),
            (isnothing(b) ? nothing : get(b, v, nothing), COLORS[2], :dash, "baseline"),
        )
            (isnothing(x) || !haskey(x, "t")) && continue
            w = asvector(x["max_abs_w"])
            ok = isfinite.(w) .& (w .> 0)
            any(ok) && CM.lines!(ax, (asvector(x["t"]) ./ 3600)[ok], w[ok];
                color, linestyle, label)
        end
        i == 1 && CM.axislegend(ax; position = :rb, framevisible = false, labelsize = 9)
    end
    CM.Label(fig[0, :], "$name: largest vertical velocity"; fontsize = 14)
    CM.save(file, fig)
    return file
end

"""
    changes_figure(name, changes, file; limit = 30)

How the metrics of an experiment compare with the baseline: log₁₀ of their ratio, the
`limit` largest changes, colored by verdict (`changes` as `NumericsMetrics.changes`
returns them: better green, worse red, changed beyond a two-sided tolerance orange,
within tolerance gray). Every metric of `changes` is gated; "better" means lower for
errors and higher for orders and stable steps.
"""
function changes_figure(name, changes, file; limit = 30)
    rows = [
        (c.metric, log10(abs(c.value) / abs(c.baseline)), c.verdict) for
        c in changes if
        c.value isa Real && !(c.value isa Bool) && c.baseline isa Real &&
            !(c.baseline isa Bool) && isfinite(c.value) && isfinite(c.baseline) &&
            c.value != 0 && c.baseline != 0
    ]
    filter!(r -> r[2] != 0 || r[3] != :same, rows)
    isempty(rows) && return nothing
    rows = first(sort(rows; by = r -> abs(r[2]), rev = true), limit)
    reverse!(rows)
    color = Dict(:better => COLORS[3], :worse => COLORS[6], :changed => COLORS[4],
        :same => :gray70, :failing => COLORS[6])
    n = length(rows)
    fig = CM.Figure(; size = (900, 120 + 18 * n))
    ax =
        CM.Axis(fig[1, 1]; yticks = (1:n, [replace(r[1], r"^[^/]+/" => "") for r in rows]),
            yticklabelsize = 9, xlabel = "log₁₀(this build / baseline)",
            title = "$name: largest changes against the baseline")
    CM.barplot!(ax, 1:n, [r[2] for r in rows]; direction = :x,
        color = [color[r[3]] for r in rows])
    CM.vlines!(ax, [0.0]; color = :black)
    CM.Legend(fig[1, 2],
        [CM.PolyElement(; color = color[k]) for k in (:better, :worse, :changed, :same)],
        ["better", "worse", "changed (two-sided)", "within tolerance"];
        framevisible = false, labelsize = 10)
    CM.save(file, fig)
    return file
end

"""
Heights reached over time in the reference run: the highest level at which a field
exceeds a threshold (updraft top, cloud top, ...), behind the `top_max` and
`time_top_reaches` features. One panel per field and threshold, with the baseline's
dashed and the heights of `time_top_reaches` features dotted.
"""
function reference_tops_figure(name, c, features, bfeatures, file)
    panels = Dict{Tuple{String, Float64}, Vector{String}}()
    for (f, d) in features
        isnothing(d["series"]) && continue
        push!(get!(panels, (d["statistic"], asfloat(d["threshold"])), String[]), f)
    end
    isempty(panels) && return nothing
    keys_sorted = sort(collect(keys(panels)))
    fig = CM.Figure(; size = (420 * length(keys_sorted), 340))
    for (i, key) in enumerate(keys_sorted)
        statistic, threshold = key
        fs = sort(panels[key])
        d = features[first(fs)]
        ax = CM.Axis(fig[1, i]; xlabel = "time [h]", ylabel = "height [km]",
            title = "highest level with $statistic > $threshold")
        CM.lines!(ax, asvector(d["t"]) ./ 3600, asvector(d["series"]) ./ 1000;
            color = COLORS[1], label = "this build")
        bf = isnothing(bfeatures) ? nothing : get(bfeatures, first(fs), nothing)
        if !isnothing(bf) && !isnothing(bf["series"])
            CM.lines!(ax, asvector(bf["t"]) ./ 3600, asvector(bf["series"]) ./ 1000;
                color = COLORS[2], linestyle = :dash, label = "baseline")
        end
        heights = [
            asfloat(features[f]["height"]) for f in fs if !isnothing(features[f]["height"])
        ]
        isempty(heights) || CM.hlines!(ax, heights ./ 1000; color = :gray, linestyle = :dot)
        i == 1 && CM.axislegend(ax; position = :lt, framevisible = false, labelsize = 9)
    end
    CM.Label(fig[0, :], "$name: reference run (dt = $(c["reference_dt"]) s)"; fontsize = 14)
    CM.save(file, fig)
    return file
end

"""
    history_figure(history, keys, file)

Trend of selected metrics over the baseline history and the current build. `history` is
a vector of `(label, flat_metrics)`, oldest first.
"""
function history_figure(history, keys, file)
    keys = filter(
        k -> any(h -> h[2] isa AbstractDict && get(h[2], k, nothing) isa Real, history),
        keys,
    )
    isempty(keys) && return nothing
    ncol = min(3, length(keys))
    nrow = cld(length(keys), ncol)
    fig = CM.Figure(; size = (420 * ncol, 260 * nrow))
    x = 1:length(history)
    labels = [first(h) for h in history]
    for (i, k) in enumerate(keys)
        ax = CM.Axis(fig[fldmod1(i, ncol)...]; title = k, titlesize = 10,
            xticks = (x, labels), xticklabelrotation = π / 3, xticklabelsize = 7)
        y = [asfloat(get(h[2], k, nothing) isa Real ? h[2][k] : nothing) for h in history]
        CM.scatterlines!(ax, x, y; color = COLORS[1])
        CM.scatter!(ax, [x[end]], [y[end]]; color = :red, markersize = 10)
    end
    CM.Label(fig[0, :], "Metric history (red: this build)"; fontsize = 14)
    CM.save(file, fig)
    return file
end

include("pdf.jl")

end # module

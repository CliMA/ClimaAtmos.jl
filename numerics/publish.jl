# Figures and PDF report of numerics suite results, shared by
# `run_suite.jl` (one experiment, as soon as it finishes) and `compare.jl` (the whole
# suite). Expects `NM` (NumericsMetrics) and `NumericsPlots` to be loaded.

include(joinpath(dirname(@__DIR__), "reproducibility_tests", "reproducibility_utils.jl"))

on_buildkite() = get(ENV, "BUILDKITE_PIPELINE_SLUG", nothing) == "climaatmos-ci"

short(commit) = isempty(commit) ? "?" : commit[1:min(8, end)]

"""
    baseline_results(baseline, current_commit)

The candidate baseline files (newest first) and the newest one's results (`nothing` if
there is none): `baseline` if given, otherwise, on Buildkite, the suite results
published in the reference store.
"""
function baseline_results(baseline, current_commit)
    store = on_buildkite() ? REFERENCE_STORE : nothing
    candidates = NM.baseline_candidates(baseline, current_commit; store)
    return candidates, isempty(candidates) ? nothing : NM.read_json(first(candidates))
end

baseline_label(baseline) =
    isnothing(baseline) ? "no baseline (none found)" :
    "commit `$(short(get(baseline, "commit", "")))` " *
    "($(get(baseline, "branch", "?")), $(get(baseline, "date", "?")))"

"""
    publish(current, baseline; out_dir, gates, title, details = true, history = nothing,
        history_metrics = String[])

Write the report of the results `current` against `baseline`, `numerics_report.pdf` (a
Buildkite artifact), to `out_dir`, with its figures. With `details`, the report has a
section per experiment with its figures, and the figure of its changes against the
baseline. `history`, if given, is a list of `(label, flat metrics)` for the history
figure of `history_metrics`, drawn when it has at least two entries. Returns the gate
results.
"""
function publish(current, baseline; out_dir, gates, title, details = true,
    history = nothing, history_metrics = String[])
    flat = NM.flat_metrics(current)
    flat_base = isnothing(baseline) ? nothing : NM.flat_metrics(baseline)
    gate_results = NM.evaluate_gates(gates, flat, flat_base)
    figures = String[]
    if details
        append!(figures,
            filter(
                !isnothing,
                NumericsPlots.experiment_figures(current, baseline, out_dir),
            ))
        if !isnothing(baseline)
            for name in keys(current["experiments"])
                cs = NM.changes(filter(r -> startswith(r.metric, "$name/"), gate_results))
                f = NumericsPlots.changes_figure(
                    name,
                    cs,
                    joinpath(out_dir, "$(name)_changes.png"),
                )
                isnothing(f) || push!(figures, f)
            end
        end
    end
    if !isnothing(history) && length(history) >= 2
        keys_ = sort(
            unique([
                k for p in history_metrics for k in keys(flat)
                if occursin(NM.glob_regex(p), k)
            ]),
        )
        h = NumericsPlots.history_figure(history, keys_,
            joinpath(out_dir, "numerics_history.png"))
        isnothing(h) || push!(figures, h)
    end
    report = NM.report_markdown(gate_results; current, baseline,
        baseline_label = baseline_label(baseline), figures, title, details)
    pdf = NumericsPlots.report_pdf(report, joinpath(out_dir, "numerics_report.pdf");
        image_dir = out_dir)
    @info "Numerics suite: wrote $pdf"
    return gate_results
end

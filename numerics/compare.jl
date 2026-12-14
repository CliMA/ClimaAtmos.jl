#=
Merge the results of the numerics suite, compare them with a baseline, check the gates,
and write the report.

    julia --project=.buildkite numerics/compare.jl [--results_dir numerics_suite/output_active]
        [--baseline <metrics file, or a directory of them>]

Baseline: `--baseline` if given; otherwise, on Buildkite, the newest suite results
published in the reproducibility reference store. Writes, under `--results_dir`:

  - `reproducibility_bundle/numerics_metrics.json`: the merged results, which
    `reproducibility_tests/stage_output.jl` stages for publishing when the PR merges;
  - `numerics_report.pdf`: the summary of all experiments (each experiment's report,
    with its figures, is `<experiment>/numerics_report.pdf`), with the history figure.

Exit code: 1 if an `enforce` gate fails, 2 if only `warn` gates fail (the Buildkite step
treats 2 as a soft failure), 0 otherwise. See numerics/README.md.
=#
import ArgParse

include(joinpath(@__DIR__, "metrics.jl"))
import .NumericsMetrics as NM
include(joinpath(@__DIR__, "plots.jl"))
include(joinpath(@__DIR__, "publish.jl"))

# Metrics plotted in the history figure.
const HISTORY_METRICS = [
    "*/c.ρe_tot.err_production", "*/c.ρq_tot.err_production", "*/c.ρtke.err_production",
    "*/c.ρe_tot.order", "*/stable_max_dt",
    "*/oscillation.fraction_negative", "rest_state/*.max_abs_w",
    "*/reference_run.lwp.mean", "*/reference_run.ta.mean", "*/reference_run.tke.mean",
]

function parse_commandline()
    s = ArgParse.ArgParseSettings()
    #! format: off
    ArgParse.@add_arg_table! s begin
        "--results_dir"
        help = "Directory with one subdirectory of results per experiment"
        default = joinpath("numerics_suite", "output_active")
        "--baseline"
        help = "Baseline metrics file, or a directory searched for them (newest first)"
        default = nothing
        "--experiments_file"
        help = "Experiment definitions (for the gates)"
        default = NM.EXPERIMENTS_FILE
    end
    #! format: on
    return ArgParse.parse_args(s)
end

function main()
    args = parse_commandline()
    results_dir = args["results_dir"]
    files = sort([
        joinpath(results_dir, d, NM.METRICS_FILENAME) for d in readdir(results_dir)
        if isfile(joinpath(results_dir, d, NM.METRICS_FILENAME))
    ])
    isempty(files) && error("No numerics results found in $results_dir.")
    current = NM.merge_results(files)
    bundle = joinpath(results_dir, "reproducibility_bundle", NM.METRICS_FILENAME)
    NM.write_json(bundle, current)

    candidates, baseline = baseline_results(args["baseline"], get(current, "commit", ""))
    @info "Numerics suite: baseline" baseline_label(baseline)
    history = [
        (short(get(r, "commit", "")), NM.flat_metrics(r))
        for r in reverse(map(NM.read_json, candidates[1:min(30, end)]))
    ]
    push!(history, ("this", NM.flat_metrics(current)))
    suite = NM.load_suite(args["experiments_file"])
    gate_results = publish(current, baseline; out_dir = results_dir,
        gates = suite["gates"], title = "Numerics suite", details = false,
        history, history_metrics = HISTORY_METRICS)
    failed = filter(r -> r.status == :fail && r.mode != :report, gate_results)
    @info "Numerics suite: $(length(failed)) enforced or warning gates failed; " *
          "see $(joinpath(results_dir, "numerics_report.pdf"))"
    exit(NM.exit_code(gate_results))
end

main()

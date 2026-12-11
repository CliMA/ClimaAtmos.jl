#=
Run one experiment of the numerics suite (or all experiments, in sequence).

    julia --project=.buildkite numerics/run_suite.jl --experiment bomex
        [--out_dir numerics_suite/output_active] [--experiments_file numerics/experiments.yml]

Writes `<out_dir>/<experiment>/numerics_metrics.json`, and the experiment's figures and
report against the baseline (`numerics_report.pdf`, a Buildkite artifact as soon as the
experiment finishes). `numerics/compare.jl` merges the results, checks the gates, and
writes the report of the whole suite. See numerics/README.md.
=#
import ArgParse
import Dates
import ClimaComms
ClimaComms.@import_required_backends

include(joinpath(@__DIR__, "simulations.jl"))
import .NumericsSimulations as NS
const NM = NS.NM
include(joinpath(@__DIR__, "plots.jl"))
include(joinpath(@__DIR__, "publish.jl"))

function parse_commandline()
    s = ArgParse.ArgParseSettings()
    #! format: off
    ArgParse.@add_arg_table! s begin
        "--experiment"
        help = "Experiment name(s), comma-separated, or `all`"
        default = "all"
        "--out_dir"
        help = "Output directory"
        default = joinpath("numerics_suite", "output_active")
        "--experiments_file"
        help = "Experiment definitions"
        default = NM.EXPERIMENTS_FILE
        "--baseline"
        help = "Baseline metrics file, or a directory searched for them (newest first)"
        default = nothing
    end
    #! format: on
    return ArgParse.parse_args(s)
end

git(args...) =
    try
        readchomp(Cmd(`git $args`; dir = dirname(@__DIR__)))
    catch
        ""
    end

function main()
    args = parse_commandline()
    suite = NM.load_suite(args["experiments_file"])
    names =
        args["experiment"] == "all" ? NM.experiment_names(suite) :
        split(args["experiment"], ",")
    for name in names
        spec = NM.experiment_spec(suite, name)
        out_dir = abspath(joinpath(args["out_dir"], name))
        mkpath(out_dir)
        @info "Numerics suite: running $name" out_dir
        result = NS.run_experiment(spec, out_dir)
        results = Dict{String, Any}(
            "schema" => NM.SCHEMA_VERSION,
            "commit" => get(ENV, "BUILDKITE_COMMIT", git("rev-parse", "HEAD")),
            "branch" =>
                get(ENV, "BUILDKITE_BRANCH", git("rev-parse", "--abbrev-ref", "HEAD")),
            "julia" => string(VERSION),
            "date" => string(Dates.now(Dates.UTC)),
            "experiments" => Dict{String, Any}(name => result),
        )
        file = NM.write_json(joinpath(out_dir, NM.METRICS_FILENAME), results)
        @info "Numerics suite: wrote $file"
        # The report of this experiment, an artifact as soon as it finishes; the gates
        # decide in `compare.jl`.
        current = NM.read_json(file)
        _, baseline = baseline_results(args["baseline"], results["commit"])
        if !isnothing(baseline)
            baseline = Dict{String, Any}(baseline...,
                "experiments" => filter(p -> first(p) == name, baseline["experiments"]))
        end
        publish(current, baseline; out_dir, gates = suite["gates"],
            title = "Numerics suite, $name")
        # Drop the per-run simulation output: the metrics file keeps everything the
        # report needs, and the NetCDF files are large.
        rm(joinpath(out_dir, "runs"); recursive = true, force = true)
    end
end

main()

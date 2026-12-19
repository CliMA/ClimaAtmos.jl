# The CI entry point: write the viewer directory of the running Buildkite build.
#
#     julia --project=.buildkite ci/viewer.jl --artifacts artifacts.tsv --tree TREE \
#         [--main reference | N | none] [--reference-store DIR] [--previous auto | N | none] \
#         [--out viewer] [--repo CliMA/ClimaAtmos.jl] [--self-url URL]
#
# `artifacts.tsv` lists the artifacts of the build, one per line as job id, artifact id, size in
# bytes and path, as `buildkite-agent artifact search "**" --format '%j\t%i\t%s\t%p\n'` prints
# them. TREE holds the NetCDF artifacts, the `*/output_active/nc_files.tar` and
# `*/output_active/*.nc` that `buildkite-agent artifact download` writes there. The variables
# BUILDKITE_* of the agent describe the build.
#
# The main baseline is, by default (`reference`), the newest reference in the reproducibility
# store, which `reproducibility_tests/reproducibility_utils.jl` of the ClimaAtmos checkout in the
# working directory finds, in the store that the same file names or in `--reference-store DIR`;
# `--main N` takes build N of the same public pipeline instead. The previous baseline is, by
# default (`auto`), the newest build of an earlier push of the pull request that has output for
# the simulations of this build; `--previous N` takes build N. A baseline that cannot be found or
# read is left out, with a note on the page.

include(joinpath(@__DIR__, "..", "src", "OutputViewer.jl"))
using .OutputViewer: CI, Fetch, Reduce, Viewer

function options(args)
    o = Dict(
        "out" => "viewer",
        "repo" => "CliMA/ClimaAtmos.jl",
        "main" => "reference",
        "previous" => "auto",
    )
    for i in 1:2:length(args)
        startswith(args[i], "--") && i < length(args) ||
            error("expected --name value pairs, got $(args[i])")
        o[args[i][3:end]] = args[i + 1]
    end
    haskey(o, "artifacts") && haskey(o, "tree") ||
        error("--artifacts and --tree are required")
    return o
end

function main(args)
    o = options(args)
    log = println
    p = CI.pipeline_from_env(o["repo"])
    build = CI.build_from_env(p)
    self = get(ENV, "BUILDKITE_JOB_ID", nothing)
    jobs, note = CI.jobs_from_artifacts(p, build["number"], o["artifacts"]; self)
    notes = isempty(note) ? String[] : [note]
    # The simulations are those with downloaded output, whether or not the job list names them.
    tree = o["tree"]
    keys =
        Set(k for k in (isdir(tree) ? readdir(tree) : String[]) if isdir(joinpath(tree, k)))
    cache = mktempdir()
    baselines = []
    # Each baseline is looked up on its own; a failure leaves it out with a note.
    attempt(f, what) =
        try
            b, more = f()
            append!(notes, more)
            b === nothing || push!(baselines, b)
        catch e
            why = "$what could not be found or fetched, so it is not compared: $(Reduce.errortext(e))"
            @warn why
            push!(notes, why)
        end
    if !isempty(keys)
        if o["main"] == "reference"
            attempt("The reference of main") do
                store = get(o, "reference-store", nothing)
                dir, commit, note = CI.main_reference(pwd(); store)
                entry = Dict("number" => nothing, "commit" => commit)
                label = "main (reference of $commit)"
                b = (;
                    key = "main",
                    label,
                    number = nothing,
                    build = entry,
                    jobs = [],
                    tree = dir,
                )
                b, isempty(note) ? String[] : [note]
            end
        elseif o["main"] != "none"
            attempt("The build of main") do
                n = parse(Int, o["main"])
                Fetch.baseline(p, "main", n, "main (build $n)", keys; cache, log)
            end
        end
        if o["previous"] == "auto" && build["pr"] !== nothing
            attempt("The previous push") do
                Fetch.previous(p, build["pr"], build["commit"], keys; cache, log)
            end
        elseif o["previous"] ∉ ("auto", "none")
            attempt("The previous push") do
                n = parse(Int, o["previous"])
                label = "the previous push (build $n)"
                Fetch.baseline(p, "previous", n, label, keys; cache, log)
            end
        end
    end
    m = Viewer.write_viewer(
        o["out"];
        pipeline = p,
        build,
        jobs,
        tree,
        baselines,
        notes,
        self_url = get(o, "self-url", nothing),
        log,
    )
    println(
        "wrote $(joinpath(o["out"], "manifest.json")): $(length(m["runs"])) simulations",
    )
end

main(ARGS)

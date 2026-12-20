# The CI entry point: write the viewer directory of the running Buildkite build.
#
#     julia --project=.buildkite ci/viewer.jl --artifacts artifacts.tsv --tree TREE \
#         [--main reference | N | none] [--reference-store DIR] [--previous auto | N | none] \
#         [--out viewer] [--repo CliMA/ClimaAtmos.jl] [--self-url URL] [--annotation FILE]
#     julia --project=.buildkite ci/viewer.jl --build N [--main reference | M | none] \
#         [--previous auto | P | none] [--cache DIR] [--out viewer] [--self-url URL] \
#         [--annotation FILE]
#
# `artifacts.tsv` lists the artifacts of the build, one per line as job id, artifact id,
# size in bytes and path, as
# `buildkite-agent artifact search "**" --format '%j\t%i\t%s\t%p\n'` prints them.
# TREE holds the NetCDF artifacts, the `*/output_active/nc_files.tar` and
# `*/output_active/*.nc` that `buildkite-agent artifact download` writes there.
# The variables BUILDKITE_* of the agent describe the build.
#
# The main baseline is, by default (`reference`), the newest reference in the
# reproducibility store, which `reproducibility_tests/reproducibility_utils.jl` of the
# ClimaAtmos checkout in the working directory finds, in the store that the same file names
# or in `--reference-store DIR`; `--main N` takes build N of the same public pipeline
# instead.
# The previous baseline is, by default (`auto`), the newest build of an earlier push of the
# pull request that has output for the simulations of this build.
# `--previous N` takes build N instead.
# A baseline that cannot be found or read is left out, with a note on the page.
# With `--annotation FILE`, the annotation of the build that links the page is written to
# FILE.
#
# With `--build N`, the page shows public build N of the same pipeline in place of the running
# build, as `bin/pack.jl` writes it: its output and its baselines are downloaded from
# Buildkite, and the reference of main is the build of main at the merge base of build N.
# The downloads go to `--cache DIR`, by default a new temporary directory.

include(joinpath(@__DIR__, "..", "src", "OutputViewer.jl"))
using .OutputViewer: Buildkite, CI, Fetch, Viewer

"""
    running_build(o, p)

Write the viewer directory of the running build of `p`, with the options `o`, and return its
manifest.
"""
function running_build(o, p)
    (o["artifacts"] === nothing || o["tree"] === nothing) &&
        error("--artifacts and --tree are required, unless --build is given")
    build = CI.build_from_env(p)
    self = get(ENV, "BUILDKITE_JOB_ID", nothing)
    jobs, job_note = CI.jobs_from_artifacts(p, build["number"], o["artifacts"]; self)
    # The simulations are those with downloaded output, whether or not the job list names
    # them.
    tree = o["tree"]
    keys =
        Set(k for k in (isdir(tree) ? readdir(tree) : String[]) if isdir(joinpath(tree, k)))
    function main_reference()
        dir, commit, counter_note = CI.main_reference(pwd(); store = o["reference-store"])
        b = Viewer.Baseline(;
            key = "main",
            label = "main (reference of $commit)",
            number = nothing,
            build = Dict{String, Any}("number" => nothing, "commit" => commit),
            tree = dir,
        )
        return b, isempty(counter_note) ? String[] : [counter_note]
    end
    baselines, notes = Fetch.choose_baselines(
        p,
        keys;
        main = o["main"],
        previous = o["previous"],
        pr = build["pr"],
        sha = build["commit"],
        cache = something(o["cache"], mktempdir()),
        main_reference,
    )
    return Viewer.write_viewer(
        o["out"];
        pipeline = p,
        build,
        jobs,
        tree,
        baselines,
        notes = isempty(job_note) ? notes : [job_note; notes],
        self_url = o["self-url"],
    )
end

function main(args)
    o = OutputViewer.options(
        args,
        Dict(
            "out" => "viewer",
            "repo" => Buildkite.CLIMAATMOS.repo,
            "main" => "reference",
            "previous" => "auto",
            "reference-store" => nothing,
            "self-url" => nothing,
            "annotation" => nothing,
            "artifacts" => nothing,
            "tree" => nothing,
            "build" => nothing,
            "cache" => nothing,
        ),
    )
    p = CI.pipeline_from_env(o["repo"])
    m = if o["build"] === nothing
        running_build(o, p)
    else
        Fetch.public_viewer(
            o["out"],
            p,
            parse(Int, o["build"]);
            cache = something(o["cache"], mktempdir()),
            main = o["main"],
            previous = o["previous"],
            self_url = o["self-url"],
        )
    end
    current = CI.build_from_env(p)["number"]
    o["annotation"] === nothing || write(o["annotation"], Viewer.annotation(m, current))
    @info "wrote $(joinpath(o["out"], "manifest.json")): $(length(m["runs"])) simulations"
end

main(ARGS)

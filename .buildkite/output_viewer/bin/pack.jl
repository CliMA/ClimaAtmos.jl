# Write a viewer directory for one build of a public Buildkite pipeline, on this computer.
#
#     julia --project=<env with JSON and NCDatasets> bin/pack.jl --build 33458 \
#         [--main latest-merged | N | none] [--previous auto | N | none] [--only REGEX] \
#         [--pipeline clima/climaatmos-ci] [--repo CliMA/ClimaAtmos.jl] \
#         [--out DIR] [--cache DIR]
#
# Then serve DIR with `node bin/serve.mjs DIR`, which answers range requests as Buildkite does.

include(joinpath(@__DIR__, "..", "src", "OutputViewer.jl"))
using .OutputViewer: Buildkite, Fetch, Viewer

function options(args)
    o = Dict(
        "pipeline" => "clima/climaatmos-ci",
        "repo" => "CliMA/ClimaAtmos.jl",
        "cache" => joinpath(@__DIR__, "..", "scratch", "cache"),
        "main" => "latest-merged",
        "previous" => "auto",
    )
    i = 1
    while i <= length(args)
        startswith(args[i], "--") || error("unexpected argument $(args[i])")
        i < length(args) || error("$(args[i]) needs a value")
        o[args[i][3:end]] = args[i + 1]
        i += 2
    end
    haskey(o, "build") || error("--build is required")
    return o
end

"""
    choose_baselines(p, doc, o, keys)

Return the baselines of the build with document `doc`, and the notes of their downloads.

Main is the build of the pull request merged last, or build `o["main"]`. The previous push is the
newest build of an earlier push of the pull request with output for the simulations `keys`, or
build `o["previous"]`.
"""
function choose_baselines(p, doc, o, keys)
    cache = o["cache"]
    chosen = []
    notes = String[]
    keep((b, more)) = (b === nothing || push!(chosen, b); append!(notes, more))
    if o["main"] == "latest-merged"
        ref = Buildkite.latest_main_reference(p)
        println(
            "baseline main: build $(ref.build) of pull request $(ref.pr), the code on main at $(first(ref.commit, 9))",
        )
        label = "main (build $(ref.build), pull request $(ref.pr))"
        keep(Fetch.baseline(p, "main", ref.build, label, keys; cache))
    elseif o["main"] != "none"
        n = parse(Int, o["main"])
        keep(Fetch.baseline(p, "main", n, "main (build $n)", keys; cache))
    end
    pr = doc["pull_request"]
    if o["previous"] == "auto" && pr !== nothing
        keep(Fetch.previous(p, pr["id"], doc["commit_id"], keys; cache))
    elseif o["previous"] ∉ ("auto", "none")
        n = parse(Int, o["previous"])
        keep(Fetch.baseline(p, "previous", n, "the previous push (build $n)", keys; cache))
    end
    return chosen, notes
end

function main(args)
    o = options(args)
    org, slug = split(o["pipeline"], '/')
    p = Buildkite.Pipeline(org, slug, o["repo"])
    n = parse(Int, o["build"])
    out = get(o, "out", joinpath(@__DIR__, "..", "scratch", "viewer-$n"))
    only = haskey(o, "only") ? Regex(o["only"]) : nothing
    t = @elapsed begin
        doc = Buildkite.build(p, n)
        this = Fetch.fetch_build(p, n; cache = o["cache"], only, doc)
        baselines, notes = choose_baselines(p, doc, o, this.keys)
        Viewer.write_viewer(
            out;
            pipeline = p,
            this.build,
            this.jobs,
            this.tree,
            keys = this.keys,
            baselines,
            notes = [this.notes; notes],
        )
    end
    println("done in $(round(t; digits = 1)) s: $(abspath(out))")
end

main(ARGS)

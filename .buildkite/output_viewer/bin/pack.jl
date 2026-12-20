# Write a viewer directory for one build of a public Buildkite pipeline, on this computer.
#
#     julia --project=test bin/pack.jl --build 33458 \
#         [--main reference | N | none] [--previous auto | N | none] [--only REGEX] \
#         [--pipeline clima/climaatmos-ci] [--repo CliMA/ClimaAtmos.jl] \
#         [--out DIR] [--cache DIR]
#
# The main baseline is, by default (`reference`), the build of main at the merge base of the
# build, the passed build of the pull request merged last before it, whose output ClimaAtmos
# publishes as the reference of main; `--main N` takes build N.
# The previous baseline is, by default (`auto`), the newest build of an earlier push of the
# pull request that has output for the simulations of the build.
# `--previous N` takes build N instead.
# Then serve DIR with `node bin/serve.mjs DIR`, which answers range requests as Buildkite
# does.

include(joinpath(@__DIR__, "..", "src", "OutputViewer.jl"))
using .OutputViewer: Buildkite, Fetch

function main(args)
    o = OutputViewer.options(
        args,
        Dict(
            "pipeline" => "$(Buildkite.CLIMAATMOS.org)/$(Buildkite.CLIMAATMOS.slug)",
            "repo" => Buildkite.CLIMAATMOS.repo,
            "cache" => joinpath(@__DIR__, "..", "scratch", "cache"),
            "main" => "reference",
            "previous" => "auto",
            "only" => nothing,
            "out" => nothing,
        );
        required = ["build"],
    )
    org, slug = split(o["pipeline"], '/')
    p = Buildkite.Pipeline(org, slug, o["repo"])
    n = parse(Int, o["build"])
    out = something(o["out"], joinpath(@__DIR__, "..", "scratch", "viewer-$n"))
    only = o["only"] === nothing ? Returns(true) : Base.Fix1(occursin, Regex(o["only"]))
    t = @elapsed Fetch.public_viewer(
        out,
        p,
        n;
        cache = o["cache"],
        main = o["main"],
        previous = o["previous"],
        only,
    )
    @info "done in $(round(t; digits = 1)) s: $(abspath(out))"
end

main(ARGS)

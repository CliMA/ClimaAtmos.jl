"""
    OutputViewer

Pack the NetCDF output of the simulations of a Buildkite build into a static page.

People working on a pull request open the page from the build to examine the output and
compare it with `main` and with the previous push.
The README and `docs/` describe the page, its data and the CI step.
The modules, in the order of the data:

  - `Records`: values written into the JSON documents and the notes, such as error messages.
  - `Kernels`: reductions on flat arrays (means, statistics, differences).
  - `Blob`: the binary file of arrays that the page reads with range requests.
  - `Reduce`: one NetCDF variable into the products that the page plots.
  - `Pack`: a directory tree of simulations into `data/`.
  - `Compare`: every variable against a baseline; identical baseline variables stored once.
  - `Buildkite`: the public pages of Buildkite and GitHub, read without a token.
  - `Viewer`: a whole viewer directory, page and manifest included.
  - `Fetch`: a public build into a directory tree.
  - `CI`: the running build, from the agent.
"""
module OutputViewer

include("Records.jl")
include("Kernels.jl")
include("Blob.jl")
include("Reduce.jl")
include("Pack.jl")
include("Compare.jl")
include("Buildkite.jl")
include("Viewer.jl")
include("Fetch.jl")
include("CI.jl")

"""
    options(args, defaults; required = ())

Return the options `--name value` of the command line `args`, over `defaults`.

The names of the options are the keys of `defaults` and the names in `required`.
An unknown name, a name without a value, and a missing required option are errors.
"""
function options(args, defaults; required = ())
    o = Dict{String, Union{String, Nothing}}(defaults)
    known = sort!(union(collect(keys(defaults)), required))
    i = 1
    while i <= length(args)
        startswith(args[i], "--") || error("expected an option --name, not $(args[i])")
        name = args[i][3:end]
        name in known ||
            error("unknown option --$name; the options are $(join("--" .* known, ", "))")
        i < length(args) || error("--$name needs a value")
        o[name] = args[i + 1]
        i += 2
    end
    absent = [r for r in required if !haskey(o, r)]
    isempty(absent) ||
        error(
            "$(join("--" .* absent, " and ")) $(length(absent) == 1 ? "is" : "are") required",
        )
    return o
end

end

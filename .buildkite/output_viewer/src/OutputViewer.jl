"""
    OutputViewer

Pack the NetCDF output of the simulations of a Buildkite build into a static page.

People working on a pull request open the page from the build to examine the output and compare
it with `main` and with the previous push. The README and `docs/` describe the page, its data and
the CI step. The modules, in the order of the data:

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

include("Kernels.jl")
include("Blob.jl")
include("Reduce.jl")
include("Pack.jl")
include("Compare.jl")
include("Buildkite.jl")
include("Viewer.jl")
include("Fetch.jl")
include("CI.jl")

end

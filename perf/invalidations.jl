import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
redirect_stderr(IOContext(stderr, :stacktrace_types_limited => Ref(false)))

# From: https://timholy.github.io/SnoopCompile.jl/dev/tutorials/invalidations/#Tutorial-on-@snoop_invalidations
using SnoopCompileCore
invalidations = @snoop_invalidations begin
    (; config_file, job_id) = CA.commandline_kwargs()
    config = CA.AtmosConfig(config_file; job_id)
    include(joinpath(dirname(@__DIR__), ".buildkite", "ci_driver.jl"))
    nothing
end;

import SnoopCompile
import PrettyTables # load report_invalidations
try
    SnoopCompile.report_invalidations(;
        invalidations,
        process_filename = x -> last(split(x, "packages/")),
    )
catch err
    # SnoopCompile 3.2.10 fails to build invalidation trees when a loaded package
    # cache holds an edge to an opaque closure's method (KernelAbstractions 0.10
    # does, through ThreadTeams), since that edge matches no method. Only that
    # failure is caught; the total does not depend on the trees.
    err isa AssertionError && occursin("etree.backedges", err.msg) || rethrow()
    n = length(SnoopCompile.uinvalidated(invalidations))
    @warn "SnoopCompile could not build invalidation trees; reporting the total only" n
end

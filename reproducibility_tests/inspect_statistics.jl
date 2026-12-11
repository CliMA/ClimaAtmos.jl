#=
Inspect two statistics files, such as a reference from
`reproducibility-references` and a computed CI artifact:

    julia --project=.buildkite reproducibility_tests/inspect_statistics.jl reference.toml computed.toml [--all]
=#
module InspectStatistics

if isdefined(parentmodule(@__MODULE__), :ReferenceStatistics)
    const RS = parentmodule(@__MODULE__).ReferenceStatistics
else
    include(joinpath(@__DIR__, "reference_statistics.jl"))
    const RS = ReferenceStatistics
end

import PrettyTables

function print_changes(
    reference,
    computed;
    eps_factor = RS.DEFAULT_EPS_FACTOR,
    only_changed = true,
)
    changes = RS.statistic_changes(computed, reference; eps_factor)
    total = length(changes)
    if only_changed
        filter!(c -> !(c.diff == 0.0), changes)
        if isempty(changes)
            println("All $total statistics match identically.")
            return
        end
    end
    ratio(c) = c.diff / c.tol
    sort!(changes; by = c -> isnan(ratio(c)) ? -Inf : -ratio(c))
    rows = [
        (;
            variable = c.var,
            statistic = c.stat * c.at,
            ref = c.ref,
            computed = c.computed,
            diff = c.diff,
            tol = c.tol,
            ratio = ratio(c),
        ) for c in changes
    ]
    outside = PrettyTables.TextHighlighter(
        (d, i, j) -> j == 7 && !(d[i].ratio ≤ 1),
        PrettyTables.crayon"red bold",
    )
    PrettyTables.pretty_table(
        rows;
        formatters = [PrettyTables.fmt__printf("%.3e", 3:7)],
        highlighters = [outside],
        fit_table_in_display_horizontally = false,
        fit_table_in_display_vertically = !only_changed,
    )
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    show_all = "--all" in ARGS
    args = filter(!=("--all"), ARGS)
    length(args) == 2 || error(
        "usage: inspect_statistics.jl reference.toml computed.toml [--all]",
    )
    reference = InspectStatistics.RS.read_statistics(args[1])
    computed = InspectStatistics.RS.read_statistics(args[2])
    InspectStatistics.print_changes(
        reference,
        computed;
        only_changed = !show_all,
    )
end

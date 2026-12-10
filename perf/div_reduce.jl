# Temporary check (not for merging): reduces the random kernel of perf/div_fuzz.jl for the seed
# REDUCE_SEED, which has a ptxas hazard under some register cap. Delta debugging replaces chunks of
# statements with copies of their first operands, and keeps each replacement after which some cap
# from 24 below the kernel's register count to one below it still has a hazard. The script prints
# the statements that the reduced kernel still uses, and runs it with and without each cap that
# has a hazard, three times each, on subnormal inputs.
#
# Usage: REDUCE_SEED=17 julia -t 8 --project=perf/mwe_env perf/div_reduce.jl
ENV["SEEDS"] = "1:0"
include("div_fuzz.jl")

replaced(p, chunk) = Program(p.P, p.C, [s in chunk ? :copy : op for (s, op) in enumerate(p.ops)], p.args, p.weights, p.updates)

const TESTS = Ref(0)
function hazard_caps(p)
    TESTS[] += 1
    f = Core.eval(Main, kernel_expr(p, Symbol(:mwe_reduce_, TESTS[], :!)))
    file = joinpath(OUT, "candidate.ptx")
    Base.invokelatest() do
        write(file, ptx(f, (CUDA.zeros(Float32, 1, 1), CUDA.zeros(Float32, 1, 1), 3)))
    end
    report = strip(read(`python3 $TEST --sweep $CONFIG $file $(joinpath(OUT, "last_hit"))`, String))
    caps = [parse(Int, m[1]) for m in eachmatch(r"(?:^|; )(\d+): ", split(report, "hazards at ")[end])]
    return caps, report
end

# The values that the carried values depend on, with copies followed back to their sources.
function used_statements(p)
    first_value = p.P + p.C
    source(id) = id > first_value && p.ops[id - first_value] === :copy ? source(p.args[id - first_value][1]) : id
    used = Set{Int}()
    pending = map(source, p.updates)
    while !isempty(pending)
        id = pop!(pending)
        (id <= first_value || id in used) && continue
        push!(used, id)
        append!(pending, map(source, p.args[id - first_value]))
    end
    return sort!([id - first_value for id in used]), source
end

function listing(p)
    (used, source) = used_statements(p)
    resolved = Program(p.P, p.C, p.ops, [map(source, a) for a in p.args], p.weights, map(source, p.updates))
    lines = [string(statement(resolved, s)) for s in used]
    updates = ["c$j = $(value(resolved, resolved.updates[j]))" for j in 1:p.C]
    return join(vcat(lines, updates), "\n")
end

seed = parse(Int, ENV["REDUCE_SEED"])
p = generate(seed)
(caps, report) = hazard_caps(p)
println("seed $seed: $(count(!=(:copy), p.ops)) statements, $(count(==(:div), p.ops)) divisions; $report")
isempty(caps) && error("seed $seed has no hazard")

# ddmin over the statements that are not copies yet
function ddmin(p, caps, report)
    granularity = 2
    while true
        alive = [s for s in eachindex(p.ops) if p.ops[s] !== :copy]
        length(alive) < 2 && break
        reduced = false
        for chunk in Iterators.partition(alive, cld(length(alive), granularity))
            candidate = replaced(p, Set(chunk))
            (candidate_caps, candidate_report) = hazard_caps(candidate)
            isempty(candidate_caps) && continue
            (p, caps, report) = (candidate, candidate_caps, candidate_report)
            granularity = max(granularity - 1, 2)
            reduced = true
            println("  test $(TESTS[]): $(count(!=(:copy), p.ops)) statements left, ",
                "$(length(first(used_statements(p)))) used; $report")
            flush(stdout)
            break
        end
        reduced && continue
        granularity >= length(alive) && break
        granularity = min(2granularity, length(alive))
    end
    return p, caps, report
end
(p, caps, report) = ddmin(p, caps, report)

(used, _) = used_statements(p)
println("\n--- seed $seed reduced after $(TESTS[]) tests: $(length(used)) statements, ",
    "$(count(s -> p.ops[s] === :div, used)) divisions; P = $(p.P), C = $(p.C); $report")
println(listing(p))
write(joinpath(OUT, "reduced_seed$seed.jl"), string(Base.remove_linenums!(kernel_expr(p, :mwe_reduced!))))
f = Core.eval(Main, kernel_expr(p, :mwe_reduced!))
Base.invokelatest() do
    (x, out) = (inputs(p.P + p.C, 2^20), CUDA.zeros(Float32, p.C, 2^20))
    reference = results(f, nothing, out, x)
    for cap in caps
        counts = map(r -> ndiff(r, reference[1]), results(f, cap, out, x))
        println("cap $cap: results differ from the uncapped ones at $(join(counts, ' ')) of $(length(reference[1])) values")
    end
end

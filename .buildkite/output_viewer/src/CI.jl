"""
    CI

Describe the running Buildkite build, from the environment and the artifacts of the agent.

The module also finds the reference of `main` in the reproducibility store of ClimaAtmos.
`ci/viewer.jl` combines these functions with `Fetch` and `Viewer`.
"""
module CI

import ..Buildkite
import ..Reduce: errortext
import ..Viewer

envget(k, d = nothing) = get(ENV, k, d)

"""
    pipeline_from_env(repo)

Return the pipeline of the running build, whose GitHub repository is `repo`.
"""
pipeline_from_env(repo) = Buildkite.Pipeline(
    envget("BUILDKITE_ORGANIZATION_SLUG", "clima"),
    envget("BUILDKITE_PIPELINE_SLUG", "climaatmos-ci"),
    repo,
)

"""
    build_from_env(p)

Return the `build` entry of the manifest of the running build of `p`.

The entry comes from the `BUILDKITE_*` variables of the agent. Its state is `nothing`, because the
build is still running.
"""
function build_from_env(p::Buildkite.Pipeline)
    n = parse(Int, envget("BUILDKITE_BUILD_NUMBER", "0"))
    pr = envget("BUILDKITE_PULL_REQUEST", "false")
    return Dict(
        "number" => n,
        "url" => envget(
            "BUILDKITE_BUILD_URL",
            "https://buildkite.com/$(p.org)/$(p.slug)/builds/$n",
        ),
        "state" => nothing,
        "branch" => envget("BUILDKITE_BRANCH"),
        "commit" => envget("BUILDKITE_COMMIT"),
        "message" => first(split(envget("BUILDKITE_MESSAGE", ""), '\n')),
        "pr" => pr == "false" ? nothing : pr,
        "pr_url" => pr == "false" ? nothing : "https://github.com/$(p.repo)/pull/$pr",
    )
end

"""
    read_artifacts(path)

Return the artifacts of a build by job id, from the artifact list in the file `path`.

The file holds one artifact per line: job id, artifact id, size in bytes and path, separated by
tabs, as `buildkite-agent artifact search "**" --format '%j\\t%i\\t%s\\t%p\\n'` prints them.
"""
function read_artifacts(path)
    arts = Dict{String, Vector{Dict{String, Any}}}()
    for line in eachline(path)
        f = split(line, '\t')
        length(f) == 4 || continue
        bytes = tryparse(Int, f[3])
        size = bytes === nothing ? "" : "$(round(bytes / 2^20; digits = 2)) MiB"
        push!(
            get!(arts, f[1], Dict{String, Any}[]),
            Dict("id" => f[2], "size" => size, "path" => f[4]),
        )
    end
    return arts
end

"""
    jobs_from_artifacts(p, n, path; self = nothing)

Return the manifest entries of the jobs of build `n` of `p`, and a note.

The artifacts of the jobs come from the artifact list in `path`. Labels, states and run times
come from the public job list, without the job `self` (the job of the viewer step) and the
attempts that a retry replaced. If the job list cannot be read, as for a
private pipeline, the jobs are named by their id, their state is `unknown`, and the note says so;
otherwise the note is empty.
"""
function jobs_from_artifacts(p::Buildkite.Pipeline, n, path; self = nothing)
    arts = read_artifacts(path)
    note = ""
    records = try
        Buildkite.script_jobs(p, n)
    catch e
        note = "The job list of build $n could not be read, so the jobs are named by their id and their states are unknown: $(errortext(e))"
        @warn note
        [
            Dict{String, Any}(
                "id" => id,
                "name" => id,
                "state" => "unknown",
                "passed" => nothing,
                "soft_failed" => nothing,
                "started_at" => nothing,
                "finished_at" => nothing,
            ) for id in keys(arts)
        ]
    end
    jobs = [
        first(Viewer.job_entry(p, n, j, get(arts, j["id"], Dict{String, Any}[]))) for
        j in records if j["id"] != self
    ]
    return jobs, note
end

"""
    commit_of(dir)

Return the commit of reference directory `dir`, `<store>/<commit>/reproducibility_bundle`.
"""
commit_of(dir) =
    basename(dir) == "reproducibility_bundle" ? basename(dirname(dir)) : basename(dir)

"""
    main_reference(atmos; store = nothing)

Return the newest reference of `main` in the reproducibility store, its commit, and a note.

The layout of the store comes from `reproducibility_tests/reproducibility_utils.jl` of the
ClimaAtmos checkout `atmos`, and so does the store itself unless `store` is given. Among the
references with the highest reference counter, the newest is the one published last, by the time
of its commit directory. The note is empty unless the reference counter of the reference differs
from that of the checkout, in which case the output is expected to differ.
"""
function main_reference(atmos; store = nothing)
    utils = Module(:ReproducibilityUtils)
    Base.include(
        utils,
        joinpath(atmos, "reproducibility_tests", "reproducibility_utils.jl"),
    )
    # The functions and constants that the include defines are visible only in the latest world.
    return Base.invokelatest(reference_in, utils, atmos, store)
end

"""
    reference_in(utils, atmos, store)

Return the result of `main_reference`, given the module `utils`.
"""
function reference_in(utils, atmos, store)
    store = something(store, utils.REFERENCE_STORE)
    bins = utils.compute_bins(store)
    isempty(bins) && error("the reference store $store holds no reference")
    published(d) = mtime(basename(d) == "reproducibility_bundle" ? dirname(d) : d)
    dir = argmax(published, first(bins))
    counter = utils.read_ref_counter(joinpath(dir, "ref_counter.jl"))
    mine =
        utils.read_ref_counter(joinpath(atmos, "reproducibility_tests", "ref_counter.jl"))
    note =
        counter == mine ? "" :
        "The reference of main has reference counter $counter and this build $mine, so its output is expected to differ."
    return dir, commit_of(dir), note
end

end

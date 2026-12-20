"""
    Buildkite

Read the builds of a public Buildkite pipeline without a token.

The functions read the JSON documents that the Buildkite web pages load, and the commits and
statuses of the pull requests from the GitHub API without a token, which allows 60 requests
an hour.
Buildkite does not document these JSON documents, and they can change; a private pipeline
answers them with 403.
"""
module Buildkite

import Dates
import Downloads
import JSON

const SITE = "https://buildkite.com"
const AGENT = "User-Agent" => "climaatmos-output-viewer"
const HEADERS = ["Accept" => "application/json", AGENT]
const GITHUB = ["Accept" => "application/vnd.github+json", AGENT]

"""
    Pipeline(org, slug, repo)

Create a pipeline, such as `CLIMAATMOS`.
"""
struct Pipeline
    org::String
    slug::String
    repo::String
end

"""
The pipeline of ClimaAtmos, which runs on its pull requests.
"""
const CLIMAATMOS = Pipeline("clima", "climaatmos-ci", "CliMA/ClimaAtmos.jl")

"""
    build_url(p, n)

Return the Buildkite page of build `n` of `p`.
"""
build_url(p::Pipeline, n) = "$SITE/$(p.org)/$(p.slug)/builds/$n"

"""
    get_json(url; headers = HEADERS)

Return the JSON document at `url`, parsed.
"""
function get_json(url; headers = HEADERS)
    io = IOBuffer()
    Downloads.download(url, io; headers)
    return JSON.parse(String(take!(io)))
end

"""
    build(p, n)

Return the document of build `n` of `p`.

The document has the state, branch, commit, message and pull request of the build.
"""
build(p::Pipeline, n::Integer) = get_json(build_url(p, n) * ".json")

"""
    jobs(p, n)

Return the records of all jobs of build `n` of `p`, in pipeline order.
"""
function jobs(p::Pipeline, n::Integer)
    url = "$SITE/$(p.org)/$(p.slug)/builds/$n/data/jobs"
    d = get_json(url)
    records = collect(d["records"])
    page = 1
    while get(d, "has_next_page", false) == true
        page += 1
        d = get_json("$url?page=$page")
        fresh = [r for r in d["records"] if !any(q -> q["id"] == r["id"], records)]
        if isempty(fresh)
            @warn "job list of build $n is paged and its next page repeats; kept $(length(records)) jobs"
            break
        end
        append!(records, fresh)
    end
    return records
end

"""
    script_jobs(p, n)

Return the records of the command jobs of build `n` of `p`, without replaced attempts.

`buildkite-agent artifact search` and `download` leave out the attempts that a retry
replaced as well.
"""
script_jobs(p::Pipeline, n::Integer) = [
    j for j in jobs(p, n) if
    get(j, "type", "") == "script" && get(j, "retried_in_job_uuid", nothing) === nothing
]

job_path(
    p::Pipeline,
    n,
    job_id,
) = "$SITE/organizations/$(p.org)/pipelines/$(p.slug)/builds/$n/jobs/$job_id"

"""
    artifacts(p, n, job_id)

Return the artifact records of job `job_id` of build `n` of `p`.

Each record has the path, size, state and id of an artifact.
"""
artifacts(p::Pipeline, n::Integer, job_id) = get_json(job_path(p, n, job_id) * "/artifacts")

"""
    artifact_url(p, n, job_id, artifact_id)

Return the Buildkite page of an artifact.

The page redirects to a download link that holds for ten minutes.
"""
artifact_url(p::Pipeline, n::Integer, job_id, artifact_id) =
    job_path(p, n, job_id) * "/artifacts/$artifact_id"

"""
    download(p, n, job_id, artifact_id, dest)

Download an artifact to the file `dest`, through the redirect to the artifact host.
"""
download(p::Pipeline, n::Integer, job_id, artifact_id, dest) =
    Downloads.download(artifact_url(p, n, job_id, artifact_id), dest; headers = [AGENT])

"""
    statuses(p, sha; states = ("success", "failure"))

Return the builds of `p` with a status in `states` on commit `sha`, newest first.
"""
function statuses(p::Pipeline, sha; states = ("success", "failure"))
    api = "https://api.github.com/repos/$(p.repo)"
    builds = Int[]
    for s in get_json("$api/commits/$sha/statuses?per_page=100"; headers = GITHUB)
        s["context"] == "buildkite/$(p.slug)" && s["state"] in states || continue
        m = match(r"/builds/(\d+)", s["target_url"])
        m === nothing || push!(builds, parse(Int, m[1]))
    end
    return sort(unique(builds); rev = true)
end

"""
    merge_base(p, sha)

Return the newest commit of `main` that commit `sha` of the repository of `p` contains.
"""
merge_base(p::Pipeline, sha) =
    get_json(
        "https://api.github.com/repos/$(p.repo)/compare/main...$sha";
        headers = GITHUB,
    )["merge_base_commit"]["sha"]

"""
    latest_main_reference(p; at = "main", count = 10, min_jobs = 10)

Return the build that holds the output of the code on `main` at commit `at`, and its pull request.

On `main`, ClimaAtmos skips its simulation jobs and publishes the output of the build of the
merged pull request as the reference.
The result is therefore the newest passed build of `p`, with at least `min_jobs` command
jobs, of the head commit of a pull request merged into `main` among the `count` commits of
`main` up to `at`.
"""
function latest_main_reference(p::Pipeline; at = "main", count = 10, min_jobs = 10)
    api = "https://api.github.com/repos/$(p.repo)"
    for c in get_json("$api/commits?sha=$at&per_page=$count"; headers = GITHUB)
        for pr in get_json("$api/commits/$(c["sha"])/pulls"; headers = GITHUB)
            pr["merged_at"] === nothing && continue
            for n in statuses(p, pr["head"]["sha"]; states = ("success",))
                length(script_jobs(p, n)) >= min_jobs &&
                    return (; build = n, pr = pr["number"], commit = c["sha"])
            end
        end
    end
    error("no full build of $(p.slug) found for the $count commits of main up to $at")
end

"""
    earlier_heads(p, pr, sha)

Return the commits that were the head of pull request `pr` before commit `sha`, newest first, or `nothing`.

The heads are read from GitHub: the commits of the pull request, in pages of 100 up to the 250
that GitHub lists, and the commits that each force push made the head, from the timeline of the
pull request, which keeps them after a later force push removes them from the commits.
See `heads_before`.
"""
function earlier_heads(p::Pipeline, pr, sha)
    api = "https://api.github.com/repos/$(p.repo)"
    commits = Any[]
    for page in 1:3
        listed =
            get_json("$api/pulls/$pr/commits?per_page=100&page=$page"; headers = GITHUB)
        append!(commits, listed)
        length(listed) < 100 && break
    end
    events = Any[]
    for page in 1:5
        listed =
            get_json("$api/issues/$pr/timeline?per_page=100&page=$page"; headers = GITHUB)
        append!(events, listed)
        length(listed) < 100 && break
    end
    return heads_before(commits, events, sha)
end

"""
    heads_before(commits, events, sha)

Return the commits that were the head of a pull request before commit `sha`, newest first.

`commits` are the commits of the pull request and `events` the events of its timeline, as the
GitHub API gives them.
A commit of the list became the head at its committer date, as a push makes its last commit
the head, and the commit of a `head_ref_force_pushed` event at the time of the event; a commit
that became the head more than once counts at the last time.
The result is `nothing` if `sha` is neither, as for a commit of another pull request.
"""
function heads_before(commits, events, sha)
    at = Dict{String, Dates.DateTime}()
    became(c, t) = (at[c] = max(get(at, c, t), t))
    for c in commits
        became(c["sha"], utc(c["commit"]["committer"]["date"]))
    end
    for e in events
        get(e, "event", "") == "head_ref_force_pushed" || continue
        became(e["commit_id"], utc(e["created_at"]))
    end
    haskey(at, sha) || return nothing
    return [c for (c, t) in sort!(collect(at); by = last, rev = true) if t < at[sha]]
end

"""
    utc(s)

Return the time of a GitHub timestamp such as `2026-12-20T04:54:01Z`.
"""
utc(s) = Dates.DateTime(first(s, 19), Dates.dateformat"yyyy-mm-ddTHH:MM:SS")

end

"""
    Buildkite

Read the builds of a public Buildkite pipeline without a token.

The functions read the JSON documents that the Buildkite web pages load, and the commits and
statuses of the pull requests from the GitHub API without a token, which allows 60 requests an
hour. Buildkite does not document these JSON documents, and they can change; a private pipeline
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

Create a pipeline, such as `Pipeline("clima", "climaatmos-ci", "CliMA/ClimaAtmos.jl")`.
"""
struct Pipeline
    org::String
    slug::String
    repo::String
end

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
build(p::Pipeline, n::Integer) = get_json("$SITE/$(p.org)/$(p.slug)/builds/$n.json")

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

`buildkite-agent artifact search` and `download` leave out the attempts that a retry replaced as
well.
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
    latest_main_reference(p; count = 10, min_jobs = 10)

Return the build that holds the output of the code on `main`, and its pull request.

On `main`, ClimaAtmos skips its simulation jobs and publishes the output of the build of the
merged pull request as the reference. The result is therefore the newest passed build of `p`,
with at least `min_jobs` command jobs, of the head commit of a pull request merged into `main`
among its last `count` commits.
"""
function latest_main_reference(p::Pipeline; count = 10, min_jobs = 10)
    api = "https://api.github.com/repos/$(p.repo)"
    for c in get_json("$api/commits?sha=main&per_page=$count"; headers = GITHUB)
        for pr in get_json("$api/commits/$(c["sha"])/pulls"; headers = GITHUB)
            pr["merged_at"] === nothing && continue
            for n in statuses(p, pr["head"]["sha"]; states = ("success",))
                length(script_jobs(p, n)) >= min_jobs &&
                    return (; build = n, pr = pr["number"], commit = c["sha"])
            end
        end
    end
    error("no full build of $(p.slug) found for the last $count commits of main")
end

"""
    earlier_commits(p, pr, sha)

Return the commits of pull request `pr` before commit `sha`, newest first, or `nothing`.

The commits come from the pull request on GitHub, oldest first, in pages of 100 up to the 250 that
GitHub lists, so a force push removes the earlier commits. The result is `nothing` if `sha` is not
among the commits listed.
"""
function earlier_commits(p::Pipeline, pr, sha)
    api = "https://api.github.com/repos/$(p.repo)"
    commits = String[]
    for page in 1:3
        url = "$api/pulls/$pr/commits?per_page=100&page=$page"
        listed = [c["sha"] for c in get_json(url; headers = GITHUB)]
        append!(commits, listed)
        i = findfirst(==(sha), commits)
        i === nothing || return reverse(commits[1:(i - 1)])
        length(listed) < 100 && break
    end
    return nothing
end

"""
    parse_time(s)

Return the time of a Buildkite timestamp such as `2026-12-18T19:10:34.977Z`, or `nothing`.
"""
parse_time(s) =
    s === nothing ? nothing :
    Dates.DateTime(first(s, 23), Dates.dateformat"yyyy-mm-ddTHH:MM:SS.sss")

seconds(a, b) = (a === nothing || b === nothing) ? nothing : Dates.value(b - a) / 1000

"""
    job_summary(j)

Return the fields of job record `j` that the page shows: id, label, state and run time.

A finished job has the state `passed`, `soft_failed` or `failed`; another state, such as
`running` or `canceled`, is kept as Buildkite gives it. The run time is in seconds.
"""
function job_summary(j)
    state = j["state"]
    if state == "finished"
        state =
            j["passed"] == true ? "passed" :
            (j["soft_failed"] == true ? "soft_failed" : "failed")
    end
    started = parse_time(j["started_at"])
    return Dict{String, Any}(
        "id" => j["id"],
        "label" => clean_label(something(j["name"], "")),
        "state" => state,
        "run_s" => seconds(started, parse_time(j["finished_at"])),
    )
end

"""
    clean_label(s)

Return the step label `s` without its Buildkite emoji codes, such as `:cyclone:`.
"""
clean_label(s) = strip(replace(s, r":[a-z0-9_+\-]+:" => ""))

end

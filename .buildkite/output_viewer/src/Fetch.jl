"""
    Fetch

Download the NetCDF output of a build of a public Buildkite pipeline, without a token.

The output goes into a cache directory, in the layout that `Pack.pack_tree` reads. `baseline` and
`previous` find and download the baselines of a build, for `bin/pack.jl` and `ci/viewer.jl`.
"""
module Fetch

import ..Buildkite
import ..Reduce: errortext
import ..Viewer

"""
    build_info(p, n, doc)

Return the `build` entry of a manifest, from the document `doc` of build `n` of `p`.
"""
function build_info(p::Buildkite.Pipeline, n, doc)
    pr = doc["pull_request"]
    return Dict(
        "number" => n,
        "url" => "https://buildkite.com/$(p.org)/$(p.slug)/builds/$n",
        "state" => doc["state"],
        "branch" => doc["branch_name"],
        "commit" => doc["commit_id"],
        "message" => first(split(something(doc["message"], ""), '\n')),
        "pr" => pr === nothing ? nothing : pr["id"],
        "pr_url" => pr === nothing ? nothing : pr["url"],
    )
end

"""
    fetch_build(p, n; cache, only = nothing, doc = Buildkite.build(p, n), log = println)

Download the NetCDF artifacts of build `n` of `p` into `cache/<org>/<slug>/<n>`.

`only`, a regular expression, selects simulations by key, and `doc` is the document of the build.
A file already in the cache is not downloaded again, and an artifact that fails to download is
left out with a note. Return
`(; build, jobs, tree, keys, notes)`: the manifest entries of the build and of its jobs, the
directory of the downloads, the keys of the simulations with output, and the notes.
"""
function fetch_build(
    p::Buildkite.Pipeline,
    n::Integer;
    cache,
    only = nothing,
    doc = Buildkite.build(p, n),
    log = println,
)
    log("build $n of $(p.org)/$(p.slug)")
    records = Buildkite.script_jobs(p, n)
    log("$(length(records)) jobs; listing artifacts")
    listed = asyncmap(j -> Buildkite.artifacts(p, n, j["id"]), records; ntasks = 4)
    jobs = Dict{String, Any}[]
    todo = Dict{String, Tuple{String, String, String}}()   # destination => key, job, artifact
    for (j, arts) in zip(records, listed)
        artifacts = [
            Dict("id" => a["id"], "path" => a["path"], "size" => a["file_size"]) for
            a in arts if get(a, "state", "finished") == "finished"
        ]
        entry, sources = Viewer.job_entry(p, n, j, artifacts; only)
        push!(jobs, entry)
        for (key, id, file) in sources
            todo[joinpath(key, "output_active", file)] = (key, j["id"], id)
        end
    end
    tree = mkpath(joinpath(cache, p.org, p.slug, string(n)))
    log("downloading $(length(todo)) NetCDF artifacts")
    failed = asyncmap(collect(todo); ntasks = 4) do (path, (key, job, art))
        dest = joinpath(tree, path)
        isfile(dest) && return nothing
        mkpath(dirname(dest))
        try
            Buildkite.download(p, n, job, art, dest * ".part")
            mv(dest * ".part", dest)
            return nothing
        catch e
            rm(dest * ".part"; force = true)
            return "$path of build $n could not be downloaded: $(errortext(e))"
        end
    end
    notes = String[x for x in failed if x !== nothing]
    foreach(x -> log(x), notes)
    keys = Set(key for (path, (key, _, _)) in todo if isfile(joinpath(tree, path)))
    return (; build = build_info(p, n, doc), jobs, tree, keys, notes)
end

"""
    baseline(p, key, n, label, keys; cache, log = println)

Download the output of the simulations `keys` of build `n` of `p`, as baseline `key`.

The baseline has the label `label`.

Return the baseline, a named tuple for `Viewer.write_viewer`, and the notes of the download.
"""
function baseline(p::Buildkite.Pipeline, key, n, label, keys; cache, log = println)
    b = fetch_build(p, n; cache, only = only_keys(keys), log)
    return (; key, label, number = n, b.build, b.jobs, b.tree), b.notes
end

"""
    previous(p, pr, sha, keys; cache, count = 5, log = println)

Return the baseline of the previous push of pull request `pr` before `sha`, and notes.

The baseline is the newest build of an earlier commit that was not canceled and has output for
some of the simulations `keys`, among at most `count` builds downloaded, and `nothing` if there is
none. The commits are read one at a time, newest first, because the GitHub API allows 60 requests
an hour.
"""
function previous(p::Buildkite.Pipeline, pr, sha, keys; cache, count = 5, log = println)
    commits = Buildkite.earlier_commits(p, pr, sha)
    if commits === nothing
        why = "Commit $(first(sha, 7)) is not among the commits that GitHub lists for pull request $pr, so the previous push is not compared."
        return nothing, [why]
    end
    tried = 0
    for c in commits
        tried >= count && break
        for n in Buildkite.statuses(p, c)
            tried >= count && break
            doc = Buildkite.build(p, n)
            if doc["state"] == "canceled"
                log("build $n of commit $(first(c, 7)) was canceled")
                continue
            end
            tried += 1
            b = try
                fetch_build(p, n; cache, only = only_keys(keys), doc, log)
            catch e
                log(
                    "build $n of commit $(first(c, 7)) could not be fetched: $(errortext(e))",
                )
                continue
            end
            if isempty(b.keys)
                log("build $n of commit $(first(c, 7)) has no output for these simulations")
                continue
            end
            label = "the previous push (build $n)"
            return (; key = "previous", label, number = n, b.build, b.jobs, b.tree), b.notes
        end
    end
    isempty(commits) && return nothing, String[]
    why =
        tried >= count ?
        "None of the $count newest builds of earlier pushes of this pull request has output for these simulations, and older builds were not tried." :
        "No build of an earlier push of this pull request has output to compare with."
    return nothing, [why]
end

"""
    only_keys(keys)

Return a regular expression that matches exactly the simulation keys in `keys`.
"""
only_keys(keys) =
    isempty(keys) ? r"^$" : Regex("^(" * join(sort(collect(keys)), "|") * ")\$")

end

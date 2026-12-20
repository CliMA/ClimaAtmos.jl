"""
    Fetch

Download the NetCDF output of a build of a public Buildkite pipeline, without a token.

The output goes into a cache directory, in the layout that `Pack.pack_tree` reads.
`choose_baselines` finds and downloads the baselines of a build, for `bin/pack.jl` and
`ci/viewer.jl`.
"""
module Fetch

import ..Buildkite
import ..Records: errortext
import ..Viewer

"""
    build_info(p, n, doc)

Return the `build` entry of a manifest, from the document `doc` of build `n` of `p`.
"""
function build_info(p::Buildkite.Pipeline, n, doc)
    pr = doc["pull_request"]
    return Viewer.build_entry(
        p,
        n;
        state = doc["state"],
        branch = doc["branch_name"],
        commit = doc["commit_id"],
        message = doc["message"],
        pr = pr === nothing ? nothing : pr["id"],
    )
end

"""
    fetch_build(p, n; cache, only = Returns(true), doc = Buildkite.build(p, n))

Download the NetCDF artifacts of build `n` of `p` into `cache/<org>/<slug>/<n>`.

Only the simulations whose key `k` gives `only(k)` are downloaded, and `doc` is the document
of the build.
A file already in the cache is not downloaded again, and an artifact that fails to download
is left out with a note.
Return `(; build, jobs, tree, keys, notes)`: the manifest entries of the build and of its
jobs, the directory of the downloads, the keys of the simulations with output, and the
notes.
"""
function fetch_build(
    p::Buildkite.Pipeline,
    n::Integer;
    cache,
    only = Returns(true),
    doc = Buildkite.build(p, n),
)
    @info "build $n of $(p.org)/$(p.slug)"
    records = Buildkite.script_jobs(p, n)
    @info "$(length(records)) jobs; listing artifacts"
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
    @info "downloading $(length(todo)) NetCDF artifacts"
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
    foreach(x -> @warn(x), notes)
    # A simulation whose downloads all failed has no directory, so that the page says that
    # its output was not downloaded.
    for key in unique(first.(values(todo)))
        dir = joinpath(tree, key, "output_active")
        isdir(dir) && isempty(readdir(dir)) && rm(joinpath(tree, key); recursive = true)
    end
    keys = Set(key for (path, (key, _, _)) in todo if isfile(joinpath(tree, path)))
    return (; build = build_info(p, n, doc), jobs, tree, keys, notes)
end

"""
    baseline(p, key, n, keys; cache, label = nothing)

Download the output of the simulations `keys` of build `n` of `p`, as baseline `key`.

The label is by default `main (build n, pull request m)` for `main`, without the pull request
for a build of none, and `the previous push (build n)` otherwise.
Return the `Viewer.Baseline` and the notes of the download.
"""
function baseline(p::Buildkite.Pipeline, key, n, keys; cache, label = nothing)
    b = fetch_build(p, n; cache, only = in(keys))
    pr = b.build["pr"]
    label = something(
        label,
        key != "main" ? "the previous push (build $n)" :
        pr === nothing ? "main (build $n)" : "main (build $n, pull request $pr)",
    )
    return Viewer.Baseline(; key, label, number = n, b.build, b.jobs, b.tree), b.notes
end

"""
    previous_push(p, pr, sha, keys; cache, count = 5, max_commits = 20)

Return the baseline of the previous push of pull request `pr` before `sha`, and notes.

The baseline is the newest build of an earlier head of the pull request that was not canceled
and has output for some of the simulations `keys`, among at most `count` builds downloaded, and
`nothing` if there is none.
The earlier heads include those that a force push replaced (see `Buildkite.earlier_heads`).
They are read one at a time, newest first, and at most `max_commits` of them, because the
GitHub API allows 60 requests an hour.
"""
function previous_push(
    p::Buildkite.Pipeline,
    pr,
    sha,
    keys;
    cache,
    count = 5,
    max_commits = 20,
)
    commits = Buildkite.earlier_heads(p, pr, sha)
    if commits === nothing
        why = "Commit $(first(sha, 7)) is not among the commits that GitHub lists for pull request $pr, nor among those its force pushes left, so the previous push is not compared."
        return nothing, [why]
    end
    tried = 0
    unread = String[]
    for c in first(commits, max_commits)
        tried >= count && break
        builds = try
            Buildkite.statuses(p, c)
        catch e
            push!(unread, errortext(e))
            @warn "the builds of commit $(first(c, 7)) could not be read: $(errortext(e))"
            continue
        end
        for n in builds
            tried >= count && break
            b = try
                doc = Buildkite.build(p, n)
                if doc["state"] == "canceled"
                    @info "build $n of commit $(first(c, 7)) was canceled"
                    continue
                end
                tried += 1
                fetch_build(p, n; cache, only = in(keys), doc)
            catch e
                @warn "build $n of commit $(first(c, 7)) could not be fetched: $(errortext(e))"
                continue
            end
            if isempty(b.keys)
                @info "build $n of commit $(first(c, 7)) has no output for these simulations"
                continue
            end
            label = "the previous push (build $n)"
            found = Viewer.Baseline(;
                key = "previous",
                label,
                number = n,
                b.build,
                b.jobs,
                b.tree,
            )
            return found, b.notes
        end
    end
    isempty(commits) && return nothing, String[]
    why = if tried >= count
        "None of the $count newest builds of earlier pushes of this pull request has output for these simulations, and older builds were not tried."
    elseif length(commits) > max_commits
        "No build of the $max_commits newest earlier commits of this pull request has output to compare with, and older commits were not read."
    else
        "No build of an earlier push of this pull request has output to compare with."
    end
    isempty(unread) ||
        (
            why *= " The builds of $(length(unread)) of the commits could not be read: $(last(unread))"
        )
    return nothing, [why]
end

"""
    build_choice(value, word)

Return the build number that the option `value` of a baseline names, or else `value`.

The option is a build number, `word`, or `none`.
"""
function build_choice(value, word)
    value in (word, "none") && return value
    n = tryparse(Int, value)
    n === nothing && error("a baseline is $word, none or a build number, not $value")
    return n
end

"""
    choose_baselines(p, keys; main, previous, pr, sha, cache, main_reference = nothing)

Return the baselines of a build of `p` with output for the simulations `keys`, and notes.

`main` is `reference`, for the baseline and the notes that `main_reference()` returns, a
build number, or `none`.
`previous` is `auto`, for the newest build of an earlier push of the pull request `pr`
before commit `sha` (see `previous_push`), a build number, or `none`.
Each baseline is looked up on its own, a baseline that cannot be found or read is left out
with a note, and there is no baseline without `keys`.
"""
function choose_baselines(p, keys; main, previous, pr, sha, cache, main_reference = nothing)
    main_build = build_choice(main, "reference")
    previous_build = build_choice(previous, "auto")
    main == "reference" && main_reference === nothing &&
        throw(ArgumentError("the reference of main needs main_reference"))
    baselines = Viewer.Baseline[]
    notes = String[]
    isempty(keys) && return baselines, notes
    function attempt(f, what)
        b, more = try
            f()
        catch e
            why = "$what could not be found or fetched, so it is not compared: $(errortext(e))"
            @warn why
            nothing, [why]
        end
        b === nothing || push!(baselines, b)
        append!(notes, more)
    end
    if main_build isa Int
        attempt(() -> baseline(p, "main", main_build, keys; cache), "The build of main")
    elseif main == "reference"
        attempt(main_reference, "The reference of main")
    end
    if previous_build isa Int
        attempt(
            () -> baseline(p, "previous", previous_build, keys; cache),
            "The previous push",
        )
    elseif previous == "auto" && pr !== nothing
        attempt(() -> previous_push(p, pr, sha, keys; cache), "The previous push")
    end
    return baselines, notes
end

"""
    public_viewer(out, p, n; cache, main = "reference", previous = "auto", only = Returns(true),
        self_url = nothing)

Write the viewer directory `out` of public build `n` of `p` with its baselines, and return its manifest.

The downloads go to `cache`, and only the simulations whose key `k` gives `only(k)` are packed.
`main` and `previous` are as in `choose_baselines`, and the reference of main is the build of
main at the merge base of the commit of build `n`, so that the comparison shows what the pull
request of the build changed (see `Buildkite.latest_main_reference`).
"""
function public_viewer(
    out,
    p::Buildkite.Pipeline,
    n::Integer;
    cache,
    main = "reference",
    previous = "auto",
    only = Returns(true),
    self_url = nothing,
)
    doc = Buildkite.build(p, n)
    this = fetch_build(p, n; cache, only, doc)
    pr = doc["pull_request"]
    function main_reference()
        at = Buildkite.merge_base(p, doc["commit_id"])
        ref = Buildkite.latest_main_reference(p; at)
        @info "baseline main: build $(ref.build) of pull request $(ref.pr), the code on main at $(first(ref.commit, 9))"
        label = "main (build $(ref.build), pull request $(ref.pr))"
        return baseline(p, "main", ref.build, this.keys; cache, label)
    end
    baselines, notes = choose_baselines(
        p,
        this.keys;
        main,
        previous,
        pr = pr === nothing ? nothing : pr["id"],
        sha = doc["commit_id"],
        cache,
        main_reference,
    )
    return Viewer.write_viewer(
        out;
        pipeline = p,
        this.build,
        this.jobs,
        this.tree,
        keys = this.keys,
        baselines,
        notes = [this.notes; notes],
        self_url,
    )
end

end

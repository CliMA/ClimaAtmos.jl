"""
    Viewer

Write a viewer directory with the page, the simulations of a build, and its baselines.

Each baseline has its own directory with its own manifest, and every variable is compared
with every baseline.
The local command `bin/pack.jl` and the CI entry point `ci/viewer.jl` both write their
directories with `write_viewer`.
"""
module Viewer

import Dates
import JSON

import ..Buildkite
import ..Compare
import ..Pack
import ..Records: errortext

"""
The page, which is copied into every viewer directory.
"""
const SITE_DIR = normpath(joinpath(@__DIR__, "..", "site"))

"""
    Baseline(; key, label, number, build, jobs = [], tree)

A build that the build of the viewer is compared with.

`key` names its directory (see `baseline_dir`), `label` is the name that the page shows, and
`number` is its build number, or `nothing` for a reference of the reproducibility store.
`build` and `jobs` are the entries of its manifest, and `tree` is the directory of its
output, in the layout that `Pack.pack_tree` reads.
"""
Base.@kwdef struct Baseline
    key::String
    label::String
    number::Union{Int, Nothing}
    build::Dict{String, Any}
    jobs::Vector{Dict{String, Any}} = Dict{String, Any}[]
    tree::String
end

"""
    write_site(out)

Copy every file and directory of `site/` into the viewer directory `out`.
"""
function write_site(out)
    mkpath(out)
    for f in readdir(SITE_DIR)
        cp(joinpath(SITE_DIR, f), joinpath(out, f); force = true)
    end
end

"""
    baseline_dir(key)

Return the directory of baseline `key`: `baseline` for `main`, and the key otherwise.
"""
baseline_dir(key) = key == "main" ? "baseline" : key

"""
    build_entry(p, n; url = Buildkite.build_url(p, n), state, branch, commit, message, pr)

Return the `build` entry of a manifest, for build `n` of `p`.

The entry keeps the first line of the commit message `message`, and links the pull request
`pr` of the repository of `p`, if there is one.
"""
build_entry(
    p::Buildkite.Pipeline,
    n;
    url = Buildkite.build_url(p, n),
    state,
    branch,
    commit,
    message,
    pr,
) = Dict{String, Any}(
    "number" => n,
    "url" => url,
    "state" => state,
    "branch" => branch,
    "commit" => commit,
    "message" => first(split(something(message, ""), '\n')),
    "pr" => pr,
    "pr_url" => pr === nothing ? nothing : "https://github.com/$(p.repo)/pull/$pr",
)

"""
    parse_time(s)

Return the time of a Buildkite timestamp such as `2026-12-18T19:10:34.977Z`, or `nothing`.
"""
parse_time(s) =
    s === nothing ? nothing :
    Dates.DateTime(first(s, 23), Dates.dateformat"yyyy-mm-ddTHH:MM:SS.sss")

"""
    job_state(j)

Return the state of job record `j`: `passed`, `soft_failed` or `failed` for a finished job.

Another state, such as `running`, `canceled` or `unknown`, is kept as the record gives it.
"""
function job_state(j)
    state = get(j, "state", "unknown")
    state == "finished" || return state
    get(j, "passed", nothing) == true && return "passed"
    return get(j, "soft_failed", nothing) == true ? "soft_failed" : "failed"
end

"""
    clean_label(s)

Return the step label `s` without its Buildkite emoji codes, such as `:cyclone:`.
"""
clean_label(s) = strip(replace(s, r":[a-z0-9_+\-]+:" => ""))

"""
    job_entry(p, n, record, artifacts; only = Returns(true))

Return the manifest entry of a job of build `n` of `p`, and its NetCDF artifacts.

`record` is the record of the job in the job list, of which only `id` is required, and
`artifacts` holds dictionaries with `id`, `path`, and `size` as text.
The entry has the id, the label, the state and the run time in seconds of the job, the
addresses of its page and of the artifacts that the page links to, and the keys of the
simulations whose output it uploaded, those for which `only(key)` is true.
The NetCDF artifacts are returned as `(key, artifact id, file name)`.
"""
function job_entry(p::Buildkite.Pipeline, n, record, artifacts; only = Returns(true))
    id = record["id"]
    started = parse_time(get(record, "started_at", nothing))
    finished = parse_time(get(record, "finished_at", nothing))
    entry = Dict{String, Any}(
        "id" => id,
        "label" => clean_label(something(get(record, "name", nothing), id)),
        "state" => job_state(record),
        "run_s" =>
            started === nothing || finished === nothing ? nothing :
            Dates.value(finished - started) / 1000,
        "url" => "$(Buildkite.build_url(p, n))#$id",
    )
    entry["links"] = [
        Dict(
            "path" => a["path"],
            "size" => a["size"],
            "url" => Buildkite.artifact_url(p, n, id, a["id"]),
        ) for a in artifacts if occursin(Pack.LINKED, a["path"])
    ]
    entry["runs"] = String[]
    sources = Tuple{String, String, String}[]
    for a in artifacts
        m = match(Pack.NC_ARTIFACT, a["path"])
        m === nothing && continue
        key = String(m[1])
        only(key) || continue
        push!(sources, (key, a["id"], String(m[2])))
        key in entry["runs"] || push!(entry["runs"], key)
    end
    return entry, sources
end

"""
    manifest(; pipeline, build, jobs, runs, baselines = [], notes = String[],
        self_url = nothing)

Return the manifest of a viewer directory or of one of its baselines.

`notes` are sentences on what is missing, such as a baseline that could not be read, which
the overview of the page shows.
"""
manifest(;
    pipeline::Buildkite.Pipeline,
    build,
    jobs,
    runs,
    baselines = [],
    notes = String[],
    self_url = nothing,
) = Dict(
    "version" => 1,
    "generated" => string(Dates.now(Dates.UTC), "Z"),
    "pipeline" =>
        Dict("org" => pipeline.org, "slug" => pipeline.slug, "repo" => pipeline.repo),
    "build" => build,
    "baselines" => baselines,
    "jobs" => jobs,
    "runs" => runs,
    "notes" => notes,
    "self_url" => self_url,
)

"""
    write_viewer(out; pipeline, build, jobs, tree, keys = nothing, baselines = Baseline[],
        notes = String[], self_url = nothing)

Write the viewer directory `out` of a build, and return its manifest.

The directory holds the page, the simulations under `tree` (those in `keys`, or all), and
each baseline in `baselines`.
Every variable is compared with every baseline, a baseline variable identical to the build's
keeps only its description, and the manifest is written last.

The directory is written whatever output is missing or broken.
A simulation, a file or a variable that cannot be read is listed with the reason, and so is
a simulation that a job lists but whose output was not downloaded.
A baseline that cannot be read is left out with a sentence in the `notes` of the manifest,
which start with `notes`, and no baseline is packed when no simulation has a variable.
"""
function write_viewer(
    out;
    pipeline,
    build,
    jobs,
    tree,
    keys = nothing,
    baselines = Baseline[],
    notes = String[],
    self_url = nothing,
)
    write_site(out)
    # The data of an earlier writing of the directory, which the manifest no longer names.
    for dir in ("data", baseline_dir.(("main", "previous"))...)
        rm(joinpath(out, dir); recursive = true, force = true)
    end
    notes = String[notes;]
    runs = isdir(tree) ? Pack.pack_tree(tree, out; keys) : Dict{String, Any}[]
    append!(runs, missing_runs(out, tree, runs, jobs))
    sort!(runs; by = r -> r["key"])
    entries = Dict{String, Any}[]
    if any(r -> !isempty(r["variables"]), runs)
        for b in baselines
            entry, more = pack_baseline(out, b, runs, pipeline)
            append!(notes, more)
            entry === nothing || push!(entries, entry)
        end
    end
    pairs = [(e["key"], e["path"]) for e in entries]
    Compare.compare_runs!(out, runs, pairs)
    Compare.drop_identical!(out, runs, pairs)
    m = manifest(; pipeline, build, jobs, runs, baselines = entries, notes, self_url)
    write(joinpath(out, "manifest.json"), JSON.json(m))
    @info "wrote $(joinpath(out, "manifest.json"))"
    return m
end

"""
    missing_runs(out, tree, runs, jobs)

Return entries without variables for the simulations that `jobs` list and `runs` lacks.

A job lists a simulation when it uploaded its NetCDF output.
The output is missing from `tree` when its download failed, and its directory in `tree`
holds no NetCDF file when the job uploaded an empty tarball.
Each entry has a note that says which, for the page.
"""
function missing_runs(out, tree, runs, jobs)
    packed = Set(r["key"] for r in runs)
    found = Dict{String, Any}[]
    mkpath(joinpath(out, "data"))
    for j in jobs, key in j["runs"]
        key in packed && continue
        push!(packed, key)
        why =
            isdir(joinpath(tree, key)) ?
            "the output that the job \"$(j["label"])\" uploaded holds no NetCDF file" :
            "the output was uploaded by the job \"$(j["label"])\", but it was not downloaded"
        push!(found, Pack.pack_run(String[], joinpath(out, "data"), key; notes = [why]))
    end
    return found
end

"""
    pack_baseline(out, b, runs, pipeline)

Pack the simulations in `runs` of baseline `b` into `out`, and return its entry and notes.

If the baseline cannot be read, the entry is `nothing`, and the note says so for the
manifest.
"""
function pack_baseline(out, b::Baseline, runs, pipeline)
    dir = baseline_dir(b.key)
    try
        isdir(b.tree) || error("$(b.tree) does not exist")
        keys = Set(r["key"] for r in runs if !isempty(r["variables"]))
        bruns = Pack.pack_tree(b.tree, joinpath(out, dir); keys)
        m = manifest(; pipeline, build = b.build, jobs = b.jobs, runs = bruns)
        write(joinpath(out, dir, "manifest.json"), JSON.json(m))
        entry = Dict(
            "key" => b.key,
            "label" => b.label,
            "number" => b.number,
            "path" => "$dir/",
        )
        return entry, String[]
    catch e
        why = "The output of $(b.label) could not be read, so it is not compared: $(errortext(e))"
        @warn why
        return nothing, [why]
    end
end

"""
    annotation(m, current)

Return the annotation of build `current` that links the page whose manifest is `m`.

The annotation names the build that the page shows, where that is another build, and the
baselines that the page compares with.
"""
function annotation(m, current)
    b = m["build"]
    shown =
        b["number"] == current ? "this build" :
        b["pr"] === nothing ? "build $(b["number"])" :
        "build $(b["number"]) of pull request $(b["pr"])"
    keys = Set(b["key"] for b in m["baselines"])
    compares = if all(r -> isempty(r["variables"]), m["runs"])
        "where it finds output; it found none that could be read"
    elseif keys ⊇ ("main", "previous")
        "and compares it with main and with the previous push, where they have output"
    elseif "main" in keys
        "and compares it with main, where main has output"
    elseif "previous" in keys
        "and compares it with the previous push, where that push has output"
    else
        "without a comparison, because no baseline was found"
    end
    viewer =
        m["self_url"] === nothing ? "output viewer" :
        "<a href=\"$(m["self_url"])\">output viewer</a>"
    return "The $viewer shows the NetCDF output of $shown $compares."
end

end

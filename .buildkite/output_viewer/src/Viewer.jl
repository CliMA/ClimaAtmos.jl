"""
    Viewer

Write a viewer directory with the page, the simulations of a build, and its baselines.

Each baseline has its own directory with its own manifest, and every variable is compared with
every baseline. The local command `bin/pack.jl` and the CI entry point `ci/viewer.jl` both write
their directories with `write_viewer`.
"""
module Viewer

import Dates
import JSON

import ..Buildkite
import ..Compare
import ..Pack
import ..Reduce: errortext

"""
The page, which is copied into every viewer directory.
"""
const SITE_DIR = normpath(joinpath(@__DIR__, "..", "site"))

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
    job_entry(p, n, record, artifacts; only = nothing)

Return the manifest entry of a job of build `n` of `p`, and its NetCDF artifacts.

`record` is the record of the job in the job list, and `artifacts` holds dictionaries with `id`,
`path`, and `size` as text. The NetCDF artifacts are returned as `(key, artifact id, file name)`.
`only`, a regular expression, selects simulations by key.
"""
function job_entry(p::Buildkite.Pipeline, n, record, artifacts; only = nothing)
    entry = Buildkite.job_summary(record)
    entry["url"] = "https://buildkite.com/$(p.org)/$(p.slug)/builds/$n#$(record["id"])"
    entry["links"] = [
        Dict(
            "path" => a["path"],
            "size" => a["size"],
            "url" => Buildkite.artifact_url(p, n, record["id"], a["id"]),
        ) for a in artifacts if occursin(Pack.LINKED, a["path"])
    ]
    entry["runs"] = String[]
    sources = Tuple{String, String, String}[]
    for a in artifacts
        m = match(Pack.NC_ARTIFACT, a["path"])
        m === nothing && continue
        key = String(m[1])
        only === nothing || occursin(only, key) || continue
        push!(sources, (key, a["id"], String(m[2])))
        key in entry["runs"] || push!(entry["runs"], key)
    end
    return entry, sources
end

"""
    manifest(; pipeline, build, jobs, runs, baselines = [], notes = String[],
        self_url = nothing)

Return the manifest of a viewer directory or of one of its baselines.

`notes` are sentences on what is missing, such as a baseline that could not be read, which the
overview of the page shows.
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
    link_jobs!(runs, jobs)

Give each run entry the id of the job that wrote it, from the `runs` of the job entries.
"""
function link_jobs!(runs, jobs)
    job_of = Dict(k => j["id"] for j in jobs for k in j["runs"])
    for r in runs
        r["job_id"] = get(job_of, r["key"], nothing)
    end
    return runs
end

"""
    write_viewer(out; pipeline, build, jobs, tree, keys = nothing, baselines = [],
        notes = String[], self_url = nothing, log = println)

Write the viewer directory `out` of a build, and return its manifest.

The directory holds the page, the simulations under `tree` (those in `keys`, or all), and each
baseline in `baselines`, a named tuple with `key`, `label`, `number`, `build`, `jobs` and `tree`.
Every variable is compared with every baseline, a baseline variable identical to the build's keeps
only its description, and the manifest is written last.

The directory is written whatever output is missing or broken. A simulation, a file or a variable
that cannot be read is listed with the reason, and so is a simulation that a job lists but whose
output was not downloaded. A baseline that cannot be read is left out with a sentence in the
`notes` of the manifest, which start with `notes`, and no baseline is packed when no simulation
has a variable.
"""
function write_viewer(
    out;
    pipeline,
    build,
    jobs,
    tree,
    keys = nothing,
    baselines = [],
    notes = String[],
    self_url = nothing,
    log = println,
)
    write_site(out)
    notes = String[notes;]
    runs = isdir(tree) ? Pack.pack_tree(tree, out; keys, log) : Dict{String, Any}[]
    append!(runs, missing_runs(out, tree, runs, jobs))
    sort!(runs; by = r -> r["key"])
    link_jobs!(runs, jobs)
    entries = Dict{String, Any}[]
    if any(r -> !isempty(r["variables"]), runs)
        for b in baselines
            entry = pack_baseline(out, b, runs, pipeline; log)
            entry isa String ? push!(notes, entry) : push!(entries, entry)
        end
    end
    pairs = [(e["key"], e["path"]) for e in entries]
    Compare.compare_runs!(out, runs, pairs; log)
    Compare.drop_identical!(out, runs, pairs; log)
    m = manifest(; pipeline, build, jobs, runs, baselines = entries, notes, self_url)
    write(joinpath(out, "manifest.json"), JSON.json(m))
    log("wrote $(joinpath(out, "manifest.json"))")
    return m
end

"""
    missing_runs(out, tree, runs, jobs)

Return entries without variables for the simulations that `jobs` list and `runs` lacks.

A job lists a simulation when it uploaded its NetCDF output. The output is missing from `tree` when
its download failed, and its directory in `tree` holds no NetCDF file when the job uploaded an
empty tarball. Each entry has a note that says which, for the page.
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
    pack_baseline(out, b, runs, pipeline; log = println)

Pack the simulations in `runs` of baseline `b` into `out`, and return its entry.

If the baseline cannot be read, return a sentence that says so, for the notes of the manifest.
"""
function pack_baseline(out, b, runs, pipeline; log = println)
    dir = baseline_dir(b.key)
    try
        isdir(b.tree) || error("$(b.tree) does not exist")
        keys = Set(r["key"] for r in runs if !isempty(r["variables"]))
        bruns = link_jobs!(Pack.pack_tree(b.tree, joinpath(out, dir); keys, log), b.jobs)
        m = manifest(; pipeline, build = b.build, jobs = b.jobs, runs = bruns)
        write(joinpath(out, dir, "manifest.json"), JSON.json(m))
        return Dict(
            "key" => b.key,
            "label" => b.label,
            "number" => b.number,
            "path" => "$dir/",
        )
    catch e
        why = "The output of $(b.label) could not be read, so it is not compared: $(errortext(e))"
        log(why)
        return why
    end
end

end

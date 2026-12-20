"""
    Pack

Pack the NetCDF output of simulations into the data files of a viewer directory.

Each simulation gets `data/<key>.json`, the description of its variables, and
`data/<key>.bin`, the blob of their arrays, which `Reduce` and `Blob` write.
The output is read from a directory tree, in the layout that
`buildkite-agent artifact download` and `Fetch` write.
"""
module Pack

import JSON
import Tar

import ..Blob
import ..Records: errortext, size_text
import ..Reduce

"""
The path of an artifact with NetCDF output of a simulation, `<key>/output_active/<file>`.
"""
const NC_ARTIFACT = r"^([^/]+)/output_active/(nc_files\.tar|[^/]+\.nc)$"

"""
The extensions of the artifacts that the page links to.
"""
const LINKED = r"\.(pdf|png|html|json|txt|log)$"

"""
    pack_run(files, datadir, key; notes = String[])

Reduce the NetCDF files `files` of simulation `key` into `datadir`; return its run entry.

The description goes to `datadir/<key>.json` and the arrays to `datadir/<key>.bin`, which
the page reads one variable at a time with range requests.
`notes` starts the list of what was left out, which the page shows with the variables.
The run entry lists the variables with the checks of their values, which the overview shows.
"""
function pack_run(files, datadir, key; notes = String[])
    w = Blob.BlobWriter()
    vars, skipped = Reduce.reduce_run(files, w)
    skipped = [notes; skipped]
    bin = joinpath(datadir, "$key.bin")
    doc = joinpath(datadir, "$key.json")
    write(bin, Blob.bytes(w))
    write(
        doc,
        JSON.json(
            Dict(
                "version" => 1,
                "key" => key,
                "blob" => "$key.bin",
                "blob_bytes" => filesize(bin),
                "variables" => vars,
                "skipped" => skipped,
            ),
        ),
    )
    return Dict{String, Any}(
        "key" => key,
        "data" => "data/$key.json",
        "skipped" => length(skipped),
        "variables" => [
            Dict(
                "id" => v["id"],
                "short_name" => v["short_name"],
                "dims" => v["dims"],
                "crc32c" => v["crc32c"],
                "nonfinite" => v["checks"]["nonfinite"],
                "violations" =>
                    get(get(v["checks"], "bounds", Dict()), "violations", 0),
            ) for v in vars
        ],
    )
end

"""
    nc_files(dir, work)

Return the NetCDF files of the simulation in `dir`, and notes on what could not be unpacked.

An `nc_files.tar` in `dir` is unpacked into the new directory `work`, regular files and
directories only.
`Tar.extract` unpacks a tarball whole or not at all, so a tarball cut short gives no file
and a note.
Nothing is written to `dir`, which can be a shared reference store.
"""
function nc_files(dir, work)
    found = joinpath.(dir, filter(endswith(".nc"), readdir(dir)))
    notes = String[]
    tar = joinpath(dir, "nc_files.tar")
    if isfile(tar)
        try
            Tar.extract(h -> h.type in (:file, :directory), tar, work)
        catch e
            push!(notes, "nc_files.tar: could not be unpacked in full: $(errortext(e))")
        end
        # Some jobs upload their files both loose and in the tarball; one of each name is
        # kept.
        loose = Set(basename.(found))
        for (root, _, names) in walkdir(work), f in names
            endswith(f, ".nc") && !(f in loose) && push!(found, joinpath(root, f))
        end
    end
    return found, notes
end

"""
    pack_tree(root, out; keys = nothing)

Pack every simulation under `root` into `out/data`, and return the run entries.

A simulation is either `root/<key>/output_active/`, the layout in which
`buildkite-agent artifact download` writes the artifacts of a build, or `root/<key>/`, the
layout of the reproducibility reference store.
With `keys`, only those simulations are packed.
A simulation whose output cannot be packed gets an entry without variables, with the reason.
"""
function pack_tree(root, out; keys = nothing)
    datadir = joinpath(out, "data")
    mkpath(datadir)
    runs = Dict{String, Any}[]
    work = mktempdir()
    try
        for key in sort(readdir(root))
            isdir(joinpath(root, key)) || continue
            keys === nothing || key in keys || continue
            dir = joinpath(root, key, "output_active")
            isdir(dir) || (dir = joinpath(root, key))
            files, notes = nc_files(dir, mkdir(joinpath(work, key)))
            isempty(files) && isempty(notes) && continue
            t = @elapsed entry = try
                pack_run(files, datadir, key; notes)
            catch e
                why = "the output could not be packed: $(errortext(e))"
                @warn "$key: $why"
                pack_run(String[], datadir, key; notes = [notes; why])
            end
            blob = size_text(filesize(joinpath(datadir, "$key.bin")))
            @info "packed $key: $(length(entry["variables"])) variables, $(entry["skipped"]) left out, $blob, $(round(t; digits = 1)) s"
            push!(runs, entry)
        end
    finally
        rm(work; recursive = true, force = true)
    end
    return runs
end

end

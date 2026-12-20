"""
    Compare

Compare each variable of a build with the same variable of each baseline.

The result goes where the page reads it: into the description of the variable and into the
manifest entry of its simulation.
"""
module Compare

import JSON

import ..Blob
import ..Kernels
import ..Records: errortext, finite
import ..Reduce: write_arrays!

"""
    main_product(v)

Return the name of the product of `v` that holds the most of its field.

The order is the maps, a section, the columns, the series.
"""
main_product(v) =
    first(k for k in ("maps", "section", "columns", "series") if haskey(v["products"], k))

"""
    read_blob(datadir, doc)

Return the bytes of the blob of the packed simulation that `doc` describes.
"""
read_blob(datadir, doc) = read(joinpath(datadir, doc["blob"]))

"""
    compare_variable(v, blob, bv, bblob)

Return how variable `v` differs from variable `bv` of a baseline.

The arrays of `v` are in `blob`, and those of `bv` in `bblob`.

`identical` compares the checksums of the full fields.
The difference is measured over the main product of `v` (see `main_product`) and the same
product of `bv`; if the baseline lacks it or samples it differently, the result is
`comparable = false` with the reason in `why`.
`rel` is the largest absolute difference divided by the range of the values of both builds
together, so that it lies between 0 and 1 and stays finite where the baseline is zero.
Where neither build varies, as a series of one output time, the largest magnitude of the two
takes the place of the range, and `rel` is at most 1.
For maps with levels, `level_maxabs` holds the largest absolute difference at each level
over the stored times of the maps.
"""
function compare_variable(v, blob, bv, bblob)
    checks = get(bv, "checks", Dict())
    out = Dict{String, Any}(
        "nonfinite_base" => get(checks, "nonfinite", nothing),
        "violations_base" => get(get(checks, "bounds", Dict()), "violations", nothing),
    )
    if v["crc32c"] == bv["crc32c"]
        same = Dict("identical" => true, "comparable" => true, "rel" => 0.0)
        return merge(out, same, Dict("maxabs" => 0.0, "rms" => 0.0))
    end
    out["identical"] = false
    k = main_product(v)
    q = get(bv["products"], k, nothing)
    p = v["products"][k]
    why = if q === nothing
        "the baseline does not have this product"
    elseif q["array"]["shape"] != p["array"]["shape"] ||
           get(q, "time_index", nothing) != get(p, "time_index", nothing)
        "the sizes differ"
    elseif Blob.read_array(blob, v["coords"]["time"]) !=
           Blob.read_array(bblob, bv["coords"]["time"])
        "the output times differ"
    else
        ""
    end
    isempty(why) || return merge(out, Dict("comparable" => false, "why" => why))
    a = convert(Vector{Float32}, Blob.read_array(blob, p["array"]))
    b = convert(Vector{Float32}, Blob.read_array(bblob, q["array"]))
    maxabs, rms, _, count = Kernels.diffstats(a, b)
    alo, ahi, _, _ = Kernels.nanstats(a)
    blo, bhi, _, _ = Kernels.nanstats(b)
    scale =
        alo == ahi && blo == bhi ? max(abs(ahi), abs(bhi)) : max(ahi, bhi) - min(alo, blo)
    rel = count == 0 ? nothing : scale > 0 ? min(maxabs / scale, 1.0) : 0.0
    result = Dict{String, Any}(
        "comparable" => true,
        "product" => k,
        "maxabs" => finite(maxabs),
        "rms" => finite(rms),
        "rel" => finite(rel),
        "count" => count,
    )
    shape = p["array"]["shape"]
    if k == "maps" && length(shape) == 4
        result["level_maxabs"] = level_maxabs(a, b, shape)
    end
    return merge(out, result)
end

"""
    level_maxabs(a, b, shape)

Return the largest absolute difference of maps `a` and `b` at each level, over their times.

`a` and `b` hold arrays of `shape` (x, y, level, time).
A value is rounded up to four significant digits, so that it still bounds the difference,
and a level without a finite pair gives `nothing`.
"""
function level_maxabs(a, b, shape)
    A = reshape(a, shape...)
    B = reshape(b, shape...)
    return map(1:shape[3]) do l
        m = Kernels.diffstats(view(A, :, :, l, :), view(B, :, :, l, :))[1]
        isfinite(m) ? round(m, RoundUp; sigdigits = 4) : nothing
    end
end

"""
    compare_runs!(out, runs, baselines)

Compare every packed simulation in `out/data` with the same simulation in each baseline.

`baselines` holds `(key, path)` pairs, with the packed baseline in `out/<path>/data`.
Each variable of `out/data/<key>.json` gets `diff[<baseline key>]`, and its entry in `runs`
gets the relative difference and the checks of the baseline that the overview of the page
shows.
A simulation whose comparison fails is logged and left without one.
"""
function compare_runs!(out, runs, baselines)
    isempty(baselines) && return runs
    for r in runs
        try
            compare_run!(out, r, baselines)
        catch e
            @warn "$(r["key"]): not compared with the baselines: $(errortext(e))"
        end
    end
    return runs
end

"""
    compare_run!(out, r, baselines)

Compare the packed simulation of run entry `r` with each baseline (see `compare_runs!`).
"""
function compare_run!(out, r, baselines)
    datadir = joinpath(out, "data")
    docpath = joinpath(datadir, "$(r["key"]).json")
    doc = JSON.parsefile(docpath; dicttype = Dict{String, Any})
    blob = read_blob(datadir, doc)
    summaries = Dict(s["id"] => s for s in r["variables"])
    for v in doc["variables"]
        v["diff"] = Dict{String, Any}()
        summaries[v["id"]]["diff"] = Dict{String, Any}()
    end
    for (bkey, path) in baselines
        bdir = joinpath(out, path, "data")
        bpath = joinpath(bdir, "$(r["key"]).json")
        isfile(bpath) || continue
        bdoc = JSON.parsefile(bpath; dicttype = Dict{String, Any})
        bblob = read_blob(bdir, bdoc)
        bvars = Dict(v["id"] => v for v in bdoc["variables"])
        for v in doc["variables"]
            bv = get(bvars, v["id"], nothing)
            bv === nothing && continue
            d = compare_variable(v, blob, bv, bblob)
            v["diff"][bkey] = d
            kept = ("identical", "comparable", "rel", "nonfinite_base", "violations_base")
            summaries[v["id"]]["diff"][bkey] = Dict(k => d[k] for k in kept if haskey(d, k))
        end
    end
    write(docpath, JSON.json(doc))
    return r
end

"""
    reusable(v, blob, bv, bblob)

Return whether variable `bv` of a baseline can be replaced by variable `v` of the build.

The two must have the same checksum, the same coordinates byte for byte, and products of the
same sizes.
"""
function reusable(v, blob, bv, bblob)
    v["crc32c"] == bv["crc32c"] || return false
    keys(v["coords"]) == keys(bv["coords"]) || return false
    for c in keys(v["coords"])
        Blob.bytes_of(blob, v["coords"][c]) == Blob.bytes_of(bblob, bv["coords"][c]) ||
            return false
    end
    keys(v["products"]) == keys(bv["products"]) || return false
    return all(
        v["products"][k]["array"]["shape"] == bv["products"][k]["array"]["shape"] for
        k in keys(v["products"])
    )
end

"""
    drop_identical!(out, runs, baselines)

Remove from each baseline the arrays of the variables that are identical in the build.

Such a variable keeps its description, marked with `same_as_build`, and the page reads the
arrays of the build for it.
The blob of the baseline is written again with the remaining arrays, in the layout that
`Reduce` writes.
A simulation whose baseline cannot be rewritten keeps every array.
"""
function drop_identical!(out, runs, baselines)
    for (bkey, path) in baselines, r in runs
        bout = joinpath(out, path)
        isfile(joinpath(bout, "data", "$(r["key"]).json")) || continue
        try
            drop_identical_run!(out, r, bout)
        catch e
            @warn "$(r["key"]): the baseline $bkey keeps every array: $(errortext(e))"
        end
    end
    return runs
end

"""
    drop_identical_run!(out, r, bout)

Remove from the baseline in `bout` the identical arrays of the simulation of run entry `r`.

The blob and the description of the baseline are written only at the end, so that a failure
leaves them as they were.
"""
function drop_identical_run!(out, r, bout)
    datadir = joinpath(out, "data")
    doc =
        JSON.parsefile(joinpath(datadir, "$(r["key"]).json"); dicttype = Dict{String, Any})
    blob = read_blob(datadir, doc)
    vars = Dict(v["id"] => v for v in doc["variables"])
    bdir = joinpath(bout, "data")
    bdocpath = joinpath(bdir, "$(r["key"]).json")
    bdoc = JSON.parsefile(bdocpath; dicttype = Dict{String, Any})
    bblob = read_blob(bdir, bdoc)
    w = Blob.BlobWriter()
    for bv in bdoc["variables"]
        v = get(vars, bv["id"], nothing)
        if v !== nothing && reusable(v, blob, bv, bblob)
            bv["same_as_build"] = true
            delete!(bv, "coords")
            delete!(bv, "products")
            delete!(bv, "span")
            continue
        end
        put(ref; chunked) = Blob.put_raw!(w, Blob.bytes_of(bblob, ref), ref)
        bv["span"] = write_arrays!(w, put, bv["coords"], bv["products"])
    end
    blobpath = joinpath(bdir, bdoc["blob"])
    write(blobpath, Blob.bytes(w))
    bdoc["blob_bytes"] = filesize(blobpath)
    write(bdocpath, JSON.json(bdoc))
    return r
end

end

"""
    Reduce

Reduce the NetCDF diagnostics of one simulation to the arrays that the page plots.

Each variable gets its horizontal mean against time, its maps at every level, its zonal mean or
its section, and checks of its values. The arrays of a simulation go to one blob, which a JSON
document describes.
"""
module Reduce

import CRC32c
import NCDatasets as NC

import ..Blob
import ..Kernels

"""
The role of each dimension: horizontal `:x` and `:y`, vertical `:z`, time `:t`, column `:c`.
"""
const ROLES = Dict(
    "lon" => :x,
    "x" => :x,
    "lat" => :y,
    "y" => :y,
    "z" => :z,
    "z_reference" => :z,
    "pressure_level" => :z,
    "time" => :t,
    "column" => :c,
)
const ROLE_ORDER = (:c, :x, :y, :z, :t)

"""
The largest number of values in a `columns`, `zonal` or `section` product.

A longer product keeps fewer times.
"""
const MAX_VALUES = 120_000

"""
The largest number of values in the maps of one variable, which keep every level.

A longer product keeps fewer times. The page fetches the maps of one time at a time, so this
limit bounds the size of the artifacts, not what a reader downloads.
"""
const MAX_MAP_VALUES = 2_000_000

"""
    is_auxiliary(name)

Return whether variable `name` holds coordinate bounds, dates or the height of model levels.
"""
is_auxiliary(name) =
    endswith(name, "_bnds") || endswith(name, "_bounds") || name in ("date", "z_physical")

"""
    time_seconds(ds)

Return the time coordinate of `ds` in seconds since its reference date, and that date.
"""
function time_seconds(ds)
    v = ds["time"]
    units = get(v.attrib, "units", "seconds")
    raw = Float64.(v.var[:])
    m = match(r"^\s*(\w+)\s+since\s+(.+?)\s*$", units)
    m === nothing && return raw, ""
    factor = Dict("seconds" => 1.0, "second" => 1.0, "s" => 1.0, "minutes" => 60.0,
        "minute" => 60.0, "hours" => 3600.0, "hour" => 3600.0, "days" => 86400.0,
        "day" => 86400.0)
    return raw .* get(factor, lowercase(m[1]), 1.0), String(m[2])
end

"""
    split_id(stem)

Split a file name such as `ta_1d_average` into short name, output period and reduction.

A stem that does not follow that pattern is returned as the short name.
"""
function split_id(stem)
    m = match(r"^(.+)_([0-9.]+[a-zA-Z]+)_([a-z]+)$", stem)
    m === nothing && return (String(stem), "", "")
    return (String(m[1]), String(m[2]), String(m[3]))
end

"""
    spread(n, k)

Return the indices of at most `k` evenly spaced entries of `1:n`, always including `n`.
"""
function spread(n, k)
    k >= n && return collect(1:n)
    k <= 1 && return [n]
    return unique(round.(Int, range(1, n; length = k)))
end

"""
The physical bounds of quantities, by short name.

Mass fractions, water paths, the turbulent kinetic energy, the mixing length, diffusivities, the
relative humidity, the density, the pressure and the temperatures are not negative, and the cloud
fractions and the area fraction stay within their range. The updraft and environment variants of
a quantity, such as `taup` and `clwen`, take its bounds.
"""
const BOUNDS = (
    (
        [
            "hus", "husv", "hussfc", "cli", "clw", "husra", "hussn", "lwp", "iwp",
            "rwp", "swp",
            "clivi", "clwvi", "prw", "tke", "lmix", "edt", "evu", "Dh_smag", "Dv_smag",
            "hur",
            "rhoa", "pfull", "ta", "thetaa", "tas", "ts",
        ],
        0.0,
        Inf,
    ),
    (["cl", "clt"], 0.0, 100.0),
    (["ar"], 0.0, 1.0),
)

"""
The long names of the updraft and environment variants of a quantity.

ClimaAtmos spells the long name of `clwen` "Envrionment Mass Fraction of Cloud Liquid Water".
"""
const PART = r"^(Updraft|Environment|Envrionment) "

"""
    bounds(short, long_name, units)

Return the lower and upper bound of a quantity, or `nothing` if none is known.

A cloud fraction in units of 1, not percent, has an upper bound of 1.
"""
function bounds(short, long_name, units)
    rep = occursin(PART, long_name) ? replace(short, r"(up|en)$" => "") : short
    for (names, lo, hi) in BOUNDS
        if rep in names
            return (lo, hi == 100.0 && units != "%" ? 1.0 : hi)
        end
    end
    return nothing
end

"""
The fraction of the scale of a field by which a value can lie outside a bound.
"""
const ROUNDOFF = 1.0e-6

"""
    tolerance(scale)

Return how far a value of a field of magnitude up to `scale` can lie outside a bound.

The tolerance is `ROUNDOFF` times the scale, and at least the smallest normal `Float32`.
`docs/format.md` gives the reason.
"""
tolerance(scale) =
    max(ROUNDOFF * (isfinite(scale) ? scale : 0.0), Float64(floatmin(Float32)))

"""
    violations(a, lo, hi; tol = 0.0)

Return the number of values of `a` more than `tol` outside `[lo, hi]`, and the farthest.

Only finite values count.
"""
function violations(a, lo, hi; tol = 0.0)
    n = 0
    worst = NaN32
    far = 0.0
    for x in a
        isfinite(x) || continue
        d = x < lo ? lo - x : x > hi ? x - hi : 0.0
        if d > tol
            n += 1
            d > far && ((far, worst) = (d, x))
        end
    end
    return n, worst
end

"""
    times(nt, per_time, limit = MAX_VALUES)

Return the times to keep of `nt` times with `per_time` values each.

The times kept hold at most `limit` values, but at least one time is kept, the last.
"""
times(nt, per_time, limit = MAX_VALUES) =
    per_time * nt <= limit ? collect(1:nt) : spread(nt, max(1, limit ÷ per_time))

"""
    level_ranges(a)

Return the smallest and largest finite value of `a` at each index of its third dimension.
"""
function level_ranges(a)
    out = Vector{Any}(undef, size(a, 3))
    for k in axes(a, 3)
        lo, hi, _, _ = Kernels.nanstats(vec(a[:, :, k, :]))
        out[k] = [finite(lo), finite(hi)]
    end
    return out
end

"""
    checksum(a)

Return the CRC32C checksum of the bytes of the array `a`, as 8 hexadecimal digits.
"""
checksum(a) =
    string(CRC32c.crc32c(Vector{UInt8}(reinterpret(UInt8, vec(a)))); base = 16, pad = 8)

"""
    stored(v)

Return the values of NetCDF variable `v` in their stored type.

A missing value becomes NaN in a floating-point type, and zero in another type.
"""
function stored(v)
    T = nonmissingtype(eltype(v))
    fill = T <: AbstractFloat ? T(NaN) : zero(T)
    return coalesce.(Array(v), fill)
end

"""
    reduce_variable(ds, name, w)

Reduce variable `name` of the dataset `ds`, and write its arrays to the blob writer `w`.

Return its JSON description with references into the blob and an empty reason, or `nothing` and
the reason if the viewer cannot reduce the variable. The reason is empty for a variable without a
time dimension, which is a coordinate.
"""
function reduce_variable(ds, name, w::Blob.BlobWriter)
    v = ds[name]
    dims = collect(String.(NC.dimnames(v)))
    roles = [get(ROLES, d, :other) for d in dims]
    any(==(:other), roles) &&
        return nothing, "dimension not handled: $(dims[findfirst(==(:other), roles)])"
    :t in roles || return nothing, ""
    :c in roles && (:x in roles || :y in roles) &&
        return nothing, "column and horizontal dimensions together"

    span_start = Blob.offset(w)
    order = sortperm(roles; by = r -> findfirst(==(r), ROLE_ORDER))
    # The checksum covers the field in its stored type, so that a Float64 field that differs only
    # below single precision does not count as identical.
    full = permutedims(stored(v), order)
    crc = checksum(full)
    a = Float32.(full)
    dims = dims[order]
    roles = roles[order]
    sz = size(a)
    n = Dict(r => sz[i] for (i, r) in enumerate(roles))

    coords = Dict{String, Any}()
    for (d, r) in zip(dims, roles)
        if r == :t
            t, since = time_seconds(ds)
            coords[d] =
                merge(Blob.put!(w, t), Dict{String, Any}("units" => "s", "since" => since))
        elseif r == :c
            coords[d] = merge(
                Blob.put!(w, Float32.(0:(sz[findfirst(==(d), dims)] - 1))),
                Dict{String, Any}("units" => ""),
            )
            # The position of each column, where the file gives it as lat(column) and lon(column).
            for q in ("lat", "lon")
                if haskey(ds, q) && collect(NC.dimnames(ds[q])) == [d]
                    coords["column_$q"] = merge(
                        Blob.put!(w, Float32.(ds[q][:])),
                        Dict{String, Any}("units" => "degrees"),
                    )
                end
            end
        else
            c =
                haskey(ds, d) ? Float32.(coalesce.(ds[d][:], NaN32)) :
                Float32.(1:sz[findfirst(==(d), dims)])
            units = haskey(ds, d) ? get(ds[d].attrib, "units", "") : ""
            coords[d] = merge(Blob.put!(w, c), Dict{String, Any}("units" => units))
        end
    end

    flat = vec(a)
    lo, hi, mean, count = Kernels.nanstats(flat)
    products = Dict{String, Any}()
    hroles = filter(in((:x, :y)), roles)
    nx = get(n, :x, 1)
    ny = get(n, :y, 1)
    nz = get(n, :z, 1)
    nt = n[:t]
    rest = filter(r -> r in (:z, :t), roles)
    restdims = [d for (d, r) in zip(dims, roles) if r in (:z, :t)]
    restsize = Tuple(n[r] for r in rest)

    if :c in roles
        # Output at a list of columns: every column, with fewer times if it is long.
        lt = times(nt, prod(sz[1:(end - 1)]))
        products["columns"] = Dict(
            "dims" => dims,
            "time_index" => lt .- 1,
            "array" => Blob.put!(w, selectdim(a, ndims(a), lt)),
        )
    elseif isempty(hroles)
        # A single column: the field itself.
        products["series"] = Dict("dims" => restdims, "array" => Blob.put!(w, a))
    else
        weights = if :y in hroles && dims[findfirst(==(:y), roles)] == "lat"
            lat = Float32.(ds["lat"][:])
            Float32.(cosd.(lat))
        else
            ones(Float32, ny)
        end
        out = Vector{Float32}(undef, prod(restsize))
        Kernels.horizontal_mean!(out, flat, nx, ny, weights)
        products["series"] =
            Dict("dims" => restdims, "array" => Blob.put!(w, reshape(out, restsize)))
    end

    if length(hroles) == 2 && :z in roles
        # The zonal mean, latitude against height.
        zm = Vector{Float32}(undef, ny * nz * nt)
        Kernels.first_dim_mean!(zm, flat, nx)
        zm = reshape(zm, ny, nz, nt)
        lt2 = times(nt, ny * nz)
        products["zonal"] = Dict(
            "dims" => dims[2:end],
            "time_index" => lt2 .- 1,
            "array" => Blob.put!(w, zm[:, :, lt2]),
        )
    elseif length(hroles) == 1
        # A vertical or horizontal section of a two-dimensional simulation.
        per_time = prod(sz[1:(end - 1)])
        lt = times(nt, per_time)
        products["section"] = Dict(
            "dims" => dims,
            "time_index" => lt .- 1,
            "array" => Blob.put!(w, selectdim(a, ndims(a), lt)),
        )
    end
    # The page fetches the bytes up to here when the variable is opened.
    span_end = position(w.io)

    # The maps of all levels at one time are contiguous and come last, so that the page fetches
    # them one time at a time.
    if length(hroles) == 2
        lt = times(nt, nx * ny * nz, MAX_MAP_VALUES)
        sel = :z in roles ? a[:, :, :, lt] : a[:, :, lt]
        products["maps"] = Dict(
            "dims" => dims,
            "z_index" => :z in roles ? collect(0:(nz - 1)) : Int[],
            "time_index" => lt .- 1,
            "level_range" => :z in roles ? level_ranges(a) : [[finite(lo), finite(hi)]],
            "array" => Blob.put!(w, sel),
        )
    end

    short, _, _ = split_id(name)
    short_name = get(v.attrib, "short_name", short)
    long_name = get(v.attrib, "long_name", short)
    units = get(v.attrib, "units", "")
    limits = bounds(short_name, long_name, units)
    checks = Dict{String, Any}("nonfinite" => length(flat) - count)
    if limits !== nothing
        # The scale of the field: its largest magnitude, or a bound where that is larger.
        scale = max(
            abs(limits[1]),
            isfinite(limits[2]) ? abs(limits[2]) : 0.0,
            abs(lo),
            abs(hi),
        )
        nv, worst = violations(flat, limits...; tol = tolerance(scale))
        checks["bounds"] = Dict(
            "lower" => limits[1],
            "upper" => finite(limits[2]),
            "violations" => nv,
            "worst" => finite(worst),
        )
    end
    entry = Dict{String, Any}(
        "name" => name,
        "short_name" => short_name,
        "long_name" => long_name,
        "units" => units,
        "checks" => checks,
        "dims" => dims,
        "size" => collect(sz),
        "stats" => Dict(
            "min" => finite(lo),
            "max" => finite(hi),
            "mean" => finite(mean),
            "count" => count,
        ),
        "crc32c" => crc,
        "coords" => coords,
        "products" => products,
        "span" => [span_start, span_end],
    )
    return entry, ""
end

finite(x) = isfinite(x) ? x : nothing

"""
    reduce_run(files, w)

Reduce every variable of the NetCDF files `files` of one simulation, with arrays in `w`.

Return the variable descriptions, each with an `id` made from its file name, such as
`ta_1d_average`, and the list of the files and variables left out, with the reason. A file that
does not open and a variable that does not read are left out, and the rest is reduced.
"""
function reduce_run(files, w::Blob.BlobWriter)
    vars = Dict{String, Any}[]
    skipped = String[]
    for f in sort(files)
        stem = first(splitext(basename(f)))
        try
            NC.NCDataset(f, "r") do ds
                names = [
                    k for k in keys(ds) if
                    !(k in keys(ds.dim)) && !is_auxiliary(k) && "time" in NC.dimnames(ds[k])
                ]
                for name in names
                    entry, why = try
                        reduce_variable(ds, name, w)
                    catch e
                        nothing, "could not be read: $(errortext(e))"
                    end
                    if entry === nothing
                        isempty(why) || push!(skipped, "$stem/$name: $why")
                        continue
                    end
                    _, period, reduction = split_id(stem)
                    entry["id"] = length(names) == 1 ? stem : "$stem/$name"
                    entry["period"] = period
                    entry["reduction"] = reduction
                    push!(vars, entry)
                end
            end
        catch e
            push!(skipped, "$(basename(f)): the file could not be read: $(errortext(e))")
        end
    end
    return vars, skipped
end

"""
    errortext(e)

Return the first line of the message of exception `e`, at most 200 characters.
"""
function errortext(e)
    line = first(split(sprint(showerror, e), '\n'))
    return length(line) > 200 ? first(line, 200) * "…" : line
end

end

"""
    Reduce

Reduce the NetCDF diagnostics of one simulation to the arrays that the page plots.

Each variable gets its horizontal mean against time, its maps at every level, its zonal mean
or its section, and checks of its values.
The arrays of a simulation go to one blob, which a JSON document describes.
"""
module Reduce

import ClimaAnalysis
import CRC32c
import NCDatasets as NC

import ..Blob
import ..Kernels
import ..Records: errortext, finite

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

A longer product keeps fewer times.
The page fetches the maps of one time at a time, so this limit bounds the size of the
artifacts, not what a reader downloads.
"""
const MAX_MAP_VALUES = 2_000_000

"""
    is_auxiliary(name)

Return whether variable `name` holds coordinate bounds, dates or the height of model levels.
"""
is_auxiliary(name) =
    endswith(name, "_bnds") || endswith(name, "_bounds") || name in ("date", "z_physical")

"""
    time_units(v)

Return the factor from the values of the time variable `v` to seconds, and its reference
date.
"""
function time_units(v)
    units = get(v.attrib, "units", "seconds")
    m = match(r"^\s*(\w+)\s+since\s+(.+?)\s*$", units)
    m === nothing && return 1.0, ""
    factor = Dict("seconds" => 1.0, "second" => 1.0, "s" => 1.0, "minutes" => 60.0,
        "minute" => 60.0, "hours" => 3600.0, "hour" => 3600.0, "days" => 86400.0,
        "day" => 86400.0)
    return get(factor, lowercase(m[1]), 1.0), String(m[2])
end

"""
    time_seconds(ds)

Return the time coordinate of `ds` in seconds since its reference date, and that date.
"""
function time_seconds(ds)
    f, since = time_units(ds["time"])
    return Float64.(ds["time"].var[:]) .* f, since
end

"""
    time_bounds(ds)

Return the start and the end of the window of each output time of `ds`, as a 2 by n matrix.

The times are in seconds since the reference date of the time coordinate, and the result is
`nothing` if the file gives no bounds.
The bounds variable is the one that the `bounds` attribute of the time coordinate names.
"""
function time_bounds(ds)
    name = get(ds["time"].attrib, "bounds", "")
    (isempty(name) || !haskey(ds, name)) && return nothing
    f, _ = time_units(ds["time"])
    b = Float64.(ds[name].var[:, :]) .* f
    return size(b) == (2, length(ds["time"])) ? b : nothing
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

Mass fractions, water paths, the turbulent kinetic energy, the mixing length, diffusivities,
the relative humidity, the density, the pressure and the temperatures are not negative, and
the cloud fractions and the area fraction stay within their range.
The updraft and environment variants of a quantity, such as `taup` and `clwen`, take its
bounds.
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

ClimaAtmos spells the long name of `clwen` "Envrionment Mass Fraction of Cloud Liquid
Water".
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
        lo, hi, _, _ = Kernels.nanstats(view(a, :, :, k, :))
        out[k] = [finite(lo), finite(hi)]
    end
    return out
end

"""
    checksum(a)

Return the CRC32C checksum of the bytes of the array `a`, as 8 hexadecimal digits.
"""
checksum(a) =
    string(CRC32c.crc32c(reinterpret(UInt8, vec(a))); base = 16, pad = 8)

"""
    stored(v)

Return the values of NetCDF variable `v` in their stored type.

A missing value becomes NaN in a floating-point type, and zero in another type.
"""
function stored(v)
    raw = Array(v)
    Missing <: eltype(raw) || return raw
    T = nonmissingtype(eltype(raw))
    return coalesce.(raw, T <: AbstractFloat ? T(NaN) : zero(T))
end

"""
    repeats_meridian(lon)

Return whether `lon`, three or more longitudes in degrees, ends with the meridian of its
first.
"""
repeats_meridian(lon) =
    length(lon) > 2 && isapprox(Float64(lon[end]) - Float64(lon[1]), 360; atol = 1e-3)

"""
    name_parts(stem)

Return the output period, the reduction and the coordinates of the file name `stem`.

The name follows the convention of ClimaDiagnostics, such as `ta_1d_average_pressure`, and a
part that the name does not have is "".
ClimaAnalysis reads a period in units of time, so a period in steps, such as `10it`, is
taken out of the name before it reads the rest.
"""
function name_parts(stem)
    steps = match(r"_(\d+it)(?=_)", stem)
    name = steps === nothing ? stem : replace(stem, steps.match => ""; count = 1)
    m = ClimaAnalysis.Utils.match_nc_filename(name * ".nc")
    m === nothing && return ("", "", "")
    _, period, reduction, coordinates = m
    period = steps === nothing ? something(period, "") : String(steps[1])
    return (period, something(reduction, ""), something(coordinates, ""))
end

"""
    layout(v)

Return the dimensions of NetCDF variable `v` in the order of `ROLE_ORDER`, with their roles.

The result is (; dims, roles, order), `order` being the permutation of the stored
dimensions, or a string with the reason that the viewer cannot reduce `v`.
"""
function layout(v)
    dims = collect(String.(NC.dimnames(v)))
    roles = [get(ROLES, d, :other) for d in dims]
    any(==(:other), roles) &&
        return "dimension not handled: $(dims[findfirst(==(:other), roles)])"
    :t in roles || return "no time dimension"
    i = findfirst(iszero, size(v))
    i === nothing || return "no values along $(NC.dimnames(v)[i])"
    :c in roles && (:x in roles || :y in roles) &&
        return "column and horizontal dimensions together"
    order = sortperm(roles; by = r -> findfirst(==(r), ROLE_ORDER))
    return (; dims = dims[order], roles = roles[order], order)
end

"""
    read_field(v, order)

Return the values of NetCDF variable `v` in the order of dimensions `order`, as stored and
in `Float32`.

The checksum covers the stored type, so that a `Float64` field that differs only below
single precision does not count as identical.
"""
function read_field(v, order)
    full = permutedims(stored(v), order)
    return full, full isa Array{Float32} ? full : Float32.(full)
end

"""
    coordinates(ds, l, sz)

Return the coordinates of a variable of layout `l` (see `layout`) and size `sz` in dataset
`ds`.

Each is a pair of its values and the fields of its description, such as its units.
"""
function coordinates(ds, l, sz)
    coords = Dict{String, Any}()
    for (k, (d, r)) in enumerate(zip(l.dims, l.roles))
        if r == :t
            t, since = time_seconds(ds)
            coords[d] = t => Dict{String, Any}("units" => "s", "since" => since)
            b = time_bounds(ds)
            b === nothing ||
                (coords["time_bounds"] = b => Dict{String, Any}("units" => "s"))
        elseif r == :c
            coords[d] = Float32.(0:(sz[k] - 1)) => Dict{String, Any}("units" => "")
            # The position of each column, where the file gives it as lat(column) and
            # lon(column).
            for q in ("lat", "lon")
                if haskey(ds, q) && collect(NC.dimnames(ds[q])) == [d]
                    coords["column_$q"] =
                        Float32.(ds[q][:]) => Dict{String, Any}("units" => "degrees")
                end
            end
        else
            values =
                haskey(ds, d) ? Float32.(coalesce.(ds[d][:], NaN32)) : Float32.(1:sz[k])
            units = haskey(ds, d) ? get(ds[d].attrib, "units", "") : ""
            coords[d] = values => Dict{String, Any}("units" => units)
        end
    end
    return coords
end

"""
    products(ds, a, l, stats)

Return the products of field `a` of layout `l` in dataset `ds`, whose statistics are
`stats`.

Each product has its dimensions, the stored times and levels where it keeps a subset, and
its values; `docs/format.md` describes them.
Output at columns gives the columns, a single column the field, and a field on one or two
horizontal dimensions its horizontal mean against time, with a section, or a zonal mean and
maps.
"""
function products(ds, a, l, stats)
    dims, roles = l.dims, l.roles
    sz = size(a)
    n = Dict(r => sz[i] for (i, r) in enumerate(roles))
    nx, ny, nz, nt = get(n, :x, 1), get(n, :y, 1), get(n, :z, 1), n[:t]
    nh = count(in((:x, :y)), roles)
    restdims = [d for (d, r) in zip(dims, roles) if r in (:z, :t)]
    restsize = Tuple(n[r] for r in roles if r in (:z, :t))
    keep(lt) = selectdim(a, ndims(a), lt)
    if :c in roles
        lt = times(nt, prod(sz[1:(end - 1)]))
        return Dict{String, Any}(
            "columns" => Dict{String, Any}(
                "dims" => dims,
                "time_index" => lt .- 1,
                "array" => keep(lt),
            ),
        )
    end
    nh == 0 && return Dict{String, Any}(
        "series" => Dict{String, Any}("dims" => restdims, "array" => a),
    )
    # The means leave out a last longitude that repeats the meridian of the first.
    nused =
        dims[1] == "lon" && haskey(ds, "lon") && repeats_meridian(ds["lon"][:]) ? nx - 1 :
        nx
    latitude = :y in roles && dims[findfirst(==(:y), roles)] == "lat"
    weights = latitude ? Float32.(cosd.(Float32.(ds["lat"][:]))) : ones(Float32, ny)
    mean = Vector{Float32}(undef, prod(restsize))
    Kernels.horizontal_mean!(mean, vec(a), nx, ny, weights; nused)
    out = Dict{String, Any}(
        "series" =>
            Dict{String, Any}("dims" => restdims, "array" => reshape(mean, restsize)),
    )
    if nh == 1
        # A vertical or horizontal section of a two-dimensional simulation.
        lt = times(nt, prod(sz[1:(end - 1)]))
        out["section"] =
            Dict{String, Any}("dims" => dims, "time_index" => lt .- 1, "array" => keep(lt))
        return out
    end
    if :z in roles
        # The zonal mean, latitude against height.
        zm = Vector{Float32}(undef, ny * nz * nt)
        Kernels.first_dim_mean!(zm, vec(a), nx; nused)
        zm = reshape(zm, ny, nz, nt)
        lt = times(nt, ny * nz)
        out["zonal"] =
            Dict{String, Any}(
                "dims" => dims[2:end],
                "time_index" => lt .- 1,
                "array" => zm[:, :, lt],
            )
    end
    lt = times(nt, nx * ny * nz, MAX_MAP_VALUES)
    out["maps"] = Dict{String, Any}(
        "dims" => dims,
        "z_index" => :z in roles ? collect(0:(nz - 1)) : Int[],
        "time_index" => lt .- 1,
        "level_range" =>
            :z in roles ? level_ranges(a) : [[finite(stats[1]), finite(stats[2])]],
        "array" => keep(lt),
    )
    return out
end

"""
    field_checks(flat, stats, short_name, long_name, units)

Return the checks of the values `flat` of a field whose statistics are `stats`.

The checks count the non-finite values and, for a quantity with known bounds (see `bounds`),
the values outside them, with the farthest.
"""
function field_checks(flat, stats, short_name, long_name, units)
    lo, hi, _, count = stats
    checks = Dict{String, Any}("nonfinite" => length(flat) - count)
    limits = bounds(short_name, long_name, units)
    limits === nothing && return checks
    # The scale of the field: its largest magnitude, or a bound where that is larger.
    scale =
        max(abs(limits[1]), isfinite(limits[2]) ? abs(limits[2]) : 0.0, abs(lo), abs(hi))
    nv, worst = violations(flat, limits...; tol = tolerance(scale))
    checks["bounds"] = Dict(
        "lower" => limits[1],
        "upper" => finite(limits[2]),
        "violations" => nv,
        "worst" => finite(worst),
    )
    return checks
end

"""
    write_arrays!(w, put, coords, prods)

Write the arrays of a variable to blob `w` in the order that the page reads them.

The coordinates come first, then the products other than the maps; the page fetches these
together when the variable opens, and the result is their span, the bytes `[start, end)`.
The maps come last, in a chunk for each time that holds all levels, so that the page fetches
them one time at a time.
`put(x; chunked)` writes one array, or a pair of an array and the fields of its description,
and returns its reference, which takes its place in `coords` or `prods`.
"""
function write_arrays!(w, put, coords, prods)
    start = Blob.align!(w)
    for c in sort!(collect(keys(coords)))
        coords[c] = put(coords[c]; chunked = false)
    end
    for k in sort!(collect(keys(prods)))
        k == "maps" || (prods[k]["array"] = put(prods[k]["array"]; chunked = false))
    end
    span = [start, Blob.position(w)]
    if haskey(prods, "maps")
        prods["maps"]["array"] = put(prods["maps"]["array"]; chunked = true)
    end
    return span
end

"""
    reduce_variable(ds, name, w)

Reduce variable `name` of the dataset `ds`, and write its arrays to the blob writer `w`.

Return its JSON description with references into the blob and an empty reason, or `nothing`
and the reason where the viewer cannot reduce the variable or read its values.
"""
function reduce_variable(ds, name, w::Blob.BlobWriter)
    v = ds[name]
    l = layout(v)
    l isa String && return nothing, l
    full, a = try
        read_field(v, l.order)
    catch e
        return nothing, "could not be read: $(errortext(e))"
    end
    stats = Kernels.nanstats(vec(a))
    coords = coordinates(ds, l, size(a))
    prods = products(ds, a, l, stats)
    put(x::Pair; chunked) = merge(Blob.put!(w, x.first; chunked), x.second)
    put(x::AbstractArray; chunked) = Blob.put!(w, x; chunked)
    span = write_arrays!(w, put, coords, prods)
    short_name = get(v.attrib, "short_name", name)
    long_name = get(v.attrib, "long_name", short_name)
    units = get(v.attrib, "units", "")
    lo, hi, mean, count = stats
    entry = Dict{String, Any}(
        "name" => name,
        "short_name" => short_name,
        "long_name" => long_name,
        "units" => units,
        "checks" => field_checks(vec(a), stats, short_name, long_name, units),
        "dims" => l.dims,
        "size" => collect(size(a)),
        "stats" => Dict(
            "min" => finite(lo),
            "max" => finite(hi),
            "mean" => finite(mean),
            "count" => count,
        ),
        "crc32c" => checksum(full),
        "coords" => coords,
        "products" => prods,
        "span" => span,
    )
    return entry, ""
end

"""
    reduce_run(files, w)

Reduce every variable of the NetCDF files `files` of one simulation, with arrays in `w`.

Return the variable descriptions, each with an `id` made from its file name, such as
`ta_1d_average`, and the list of the files and variables left out, with the reason.
A file that does not open, a variable that does not read and a variable whose reduction
fails are left out, and the rest is reduced.
"""
function reduce_run(files, w::Blob.BlobWriter)
    vars = Dict{String, Any}[]
    skipped = String[]
    for f in sort(files)
        stem = first(splitext(basename(f)))
        period, reduction, levels = name_parts(stem)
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
                        nothing, "could not be reduced: $(errortext(e))"
                    end
                    if entry === nothing
                        push!(skipped, "$stem/$name: $why")
                        continue
                    end
                    entry["id"] = length(names) == 1 ? stem : "$stem/$name"
                    entry["period"] = period
                    entry["reduction"] = reduction
                    isempty(levels) || (entry["coordinates"] = levels)
                    push!(vars, entry)
                end
            end
        catch e
            push!(skipped, "$(basename(f)): the file could not be read: $(errortext(e, f))")
        end
    end
    return vars, skipped
end

end

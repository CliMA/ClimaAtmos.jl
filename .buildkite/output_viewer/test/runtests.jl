# Run in .buildkite/output_viewer with the test environment, or with `.buildkite`
# (`--project=..`):
#
#     julia --project=test test/runtests.jl [ATMOS]
#
# ATMOS is a ClimaAtmos checkout, by default the one that holds this directory, whose
# reproducibility store layout the test of the reference of main reads.
# Besides testing the Julia code, the tests write `test/fixture/`, a viewer directory of
# synthetic simulations and the values that the page must read from it, which
# `node --test test/site.test.mjs` and `test/page.e2e.mjs` then read.

using Test
import JSON
import Logging
import NCDatasets as NC

include(joinpath(@__DIR__, "..", "src", "OutputViewer.jl"))
using .OutputViewer:
    Kernels, Blob, Reduce, Pack, Compare, Viewer, Buildkite, CI, Fetch, Records
import Tar

"""
    quietly(f)

Call `f` without the log messages that it writes.
"""
quietly(f) = Logging.with_logger(f, Logging.NullLogger())

"""
    simulation!(tree, key, files; from)

Copy the files `files` of directory `from` into `tree` as the output of simulation `key`.
"""
function simulation!(tree, key, files; from)
    dir = mkpath(joinpath(tree, key, "output_active"))
    for f in files
        cp(joinpath(from, f), joinpath(dir, f))
    end
    return dir
end

@testset "kernels" begin
    nx, ny, m = 5, 4, 3
    a = Float32.(reshape(1:(nx * ny * m), nx, ny, m)) .^ 0.5f0
    a[2, 3, 1] = NaN32
    w = Float32[0.2, 1, 0.7, 0.4]
    out = Vector{Float32}(undef, m)
    Kernels.horizontal_mean!(out, vec(a), nx, ny, w)
    for k in 1:m
        num = sum(w[j] * a[i, j, k] for i in 1:nx, j in 1:ny if !isnan(a[i, j, k]))
        den = sum(w[j] for i in 1:nx, j in 1:ny if !isnan(a[i, j, k]))
        @test out[k] ≈ num / den
    end
    zm = Vector{Float32}(undef, ny * m)
    Kernels.first_dim_mean!(zm, vec(a), nx)
    @test reshape(zm, ny, m)[3, 2] ≈ sum(a[:, 3, 2]) / nx
    @test reshape(zm, ny, m)[3, 1] ≈ sum(a[i, 3, 1] for i in 1:nx if i != 2) / (nx - 1)
    lo, hi, mean, c = Kernels.nanstats(vec(a))
    @test (lo, hi, c) == (1.0, Float64(sqrt(Float32(nx * ny * m))), nx * ny * m - 1)
    b = copy(vec(a))
    b[7] += 0.5f0
    maxabs, rms, scale, c2 = Kernels.diffstats(vec(a), b)
    @test maxabs ≈ 0.5 && c2 == nx * ny * m - 1
    @test_throws DimensionMismatch Kernels.horizontal_mean!(out, vec(a), nx, ny + 1, w)
end

@testset "blob" begin
    w = Blob.BlobWriter()
    r1 = Blob.put!(w, Float32[1, 2, 3])
    r2 = Blob.put!(w, [1.5 2.5; 3.5 4.5])
    bytes = Blob.bytes(w)
    @test r1["offset"] == 0 && r2["offset"] == 16 && r2["shape"] == [2, 2]
    @test reinterpret(Float64, bytes[17:48]) == [1.5, 3.5, 2.5, 4.5]
    @test Blob.bytes(w) == bytes
    # A large array is compressed, and a large array of noise is not.
    smooth = Float32.(sin.(range(0, 20; length = 4000)))
    noise = rand(UInt32, 2000)
    r3 = Blob.put!(w, smooth)
    r4 = Blob.put!(w, Float32.(noise .% 1000) ./ 7)
    r5 = Blob.put!(w, Vector{Float32}(reinterpret(Float32, noise)))
    bytes = Blob.bytes(w)
    @test r3["codec"] == "shuffle-deflate" && r3["bytes"] < 4 * length(smooth)
    @test !haskey(r5, "codec") && Blob.stored_bytes(r5) == 4 * 2000
    @test all(r["offset"] % 8 == 0 for r in (r3, r4, r5))
    @test Blob.read_array(bytes, r1) == Float32[1, 2, 3]
    @test Blob.read_array(bytes, r2) == [1.5, 3.5, 2.5, 4.5]
    @test Blob.read_array(bytes, r3) == smooth
    @test Blob.read_array(bytes, r4) == Float32.(noise .% 1000) ./ 7
    @test Blob.unshuffle(Blob.shuffle(collect(0x01:0x0c), 4), 4) == collect(0x01:0x0c)
    # An array in chunks along its last dimension, compressed or not, and moved to another
    # blob.
    slices = reshape(smooth, 100, 40)
    r6 = Blob.put!(w, slices; chunked = true)
    r7 = Blob.put!(w, Float32[1 2; 3 4]; chunked = true)
    bytes = Blob.bytes(w)
    @test r6["codec"] == "shuffle-deflate" && length(r6["chunks"]) == 40
    @test r6["chunks"][1][1] == r6["offset"] && sum(last, r6["chunks"]) == r6["bytes"]
    @test Blob.read_array(bytes, r6) == smooth
    @test !haskey(r7, "codec") && r7["chunks"] == [[r7["offset"], 8], [r7["offset"] + 8, 8]]
    w2 = Blob.BlobWriter()
    Blob.put!(w2, Float32[1])
    moved = Blob.put_raw!(w2, Blob.bytes_of(bytes, r6), r6)
    @test moved["chunks"][2][1] - moved["offset"] == r6["chunks"][2][1] - r6["offset"]
    @test Blob.read_array(Blob.bytes(w2), moved) == smooth
end

@testset "names and sampling" begin
    @test Reduce.name_parts("ta_1d_average") == ("1d", "average", "")
    @test Reduce.name_parts("ta_1m_40s_inst_pressure") == ("1m_40s", "inst", "pressure")
    @test Reduce.name_parts("orog_inst") == ("", "inst", "")
    @test Reduce.name_parts("notes") == ("", "", "")
    @test Reduce.name_parts("ta_10it_inst") == ("10it", "inst", "")
    @test Reduce.name_parts("ta_10it_average_pressure") == ("10it", "average", "pressure")
    @test Reduce.times(10, 10) == collect(1:10)
    t = Reduce.times(100, Reduce.MAX_VALUES ÷ 7)
    @test last(t) == 100 && first(t) == 1 && length(t) <= 7
    # More values at one time than the limit keeps the last time only.
    @test Reduce.times(5, 10, 6) == [5]
    @test Reduce.spread(5, 1) == [5]
    @test Reduce.repeats_meridian(Float32.(range(-180, 180; length = 73)))
    @test !Reduce.repeats_meridian(range(-177.5, 177.5; length = 72))
    @test !Reduce.repeats_meridian([0.0, 360.0])
end

"""
    synthetic(dir; nt = 3)

Write to `dir` five NetCDF files of known fields on the first `nt` of three output times.

The fields are the temperature ta(lon, lat, z, time), the pressure pfull(lon, lat, z, time),
the humidity of one column hus(z, time), the area fraction aren(column, z, time) at four
columns, and the sensible heat flux hfss(time) of one column.
Return the coordinates, the function `f` that gives the value of `ta` at each index, the
function `pf` that gives the pressure, and the function `af` that gives the area fraction.
"""
function synthetic(dir; nt = 3)
    # The last longitude repeats the meridian and the values of the first, as in the output
    # of ClimaAtmos.
    lon = Float32.(range(-180, 180; length = 9))
    lat = Float32.(range(-80, 80; length = 5))
    z = Float32[100, 500, 1500, 4000, 9000, 16000]
    time = [0.0, 3600.0, 7200.0][1:nt]
    f(i, j, k, l) =
        Float32(250 + mod1(i, 8) + 10j + 100k + 1000l + 0.25 * sin(mod1(i, 8) * j))
    pf(j, k, l) = Float32(1.0e5 * exp(-z[k] / 8000) * (1 + 0.01 * (j - 3) + 0.001 * l))
    # A field on longitude, latitude and height, its time first and each output the average
    # over the hour that starts at its time, as ClimaDiagnostics writes them.
    function average(name, short, values, attrib)
        NC.NCDataset(joinpath(dir, name), "c") do ds
            NC.defVar(ds, "lon", lon, ("lon",); attrib = Dict("units" => "degrees_east"))
            NC.defVar(ds, "lat", lat, ("lat",); attrib = Dict("units" => "degrees_north"))
            NC.defVar(ds, "z", z, ("z",); attrib = Dict("units" => "m"))
            units = "seconds since 2010-01-01 00:00:00"
            NC.defVar(
                ds,
                "time",
                time,
                ("time",);
                attrib = Dict("units" => units, "bounds" => "time_bnds"),
            )
            NC.defVar(ds, "time_bnds", [time'; time' .+ 3600], ("nv", "time"))
            NC.defVar(ds, short, values, ("time", "lon", "lat", "z"); attrib)
        end
    end
    ta = [f(i, j, k, l) for l in 1:nt, i in 1:9, j in 1:5, k in 1:6]
    average(
        "ta_1h_average.nc",
        "ta",
        ta,
        Dict("units" => "K", "long_name" => "Air Temperature"),
    )
    pfull = [pf(j, k, l) for l in 1:nt, i in 1:9, j in 1:5, k in 1:6]
    average(
        "pfull_1h_average.nc",
        "pfull",
        pfull,
        Dict("units" => "Pa", "long_name" => "Air Pressure"),
    )
    col = joinpath(dir, "hus_1h_inst.nc")
    NC.NCDataset(col, "c") do ds
        NC.defVar(ds, "z", z, ("z",); attrib = Dict("units" => "m"))
        NC.defVar(
            ds,
            "time",
            time,
            ("time",);
            attrib = Dict("units" => "seconds since 2010-01-01 00:00:00"),
        )
        NC.defVar(
            ds,
            "hus",
            [Float32(k + 0.1l) for l in 1:nt, k in 1:6],
            ("time", "z");
            attrib = Dict("units" => "kg kg^-1"),
        )
    end
    # Output at four columns, with the position of each, as a multicolumn simulation writes
    # it.
    af(c, k, l) = Float32(0.1c + 0.01k + 0.001l)
    NC.NCDataset(joinpath(dir, "aren_1h_average.nc"), "c") do ds
        NC.defVar(ds, "lat", Float32[10, 20, 30, 40], ("column",))
        NC.defVar(ds, "lon", Float32[-100, -50, 0, 50], ("column",))
        NC.defVar(ds, "z", z, ("z",); attrib = Dict("units" => "m"))
        units = "seconds since 2010-01-01 00:00:00"
        NC.defVar(
            ds,
            "time",
            time,
            ("time",);
            attrib = Dict("units" => units, "bounds" => "time_bnds"),
        )
        NC.defVar(ds, "time_bnds", [time'; time' .+ 3600], ("nv", "time"))
        values = [af(c, k, l) for l in 1:nt, c in 1:4, k in 1:6]
        attrib = Dict("units" => "", "long_name" => "Environment Area Fraction")
        NC.defVar(ds, "aren", values, ("time", "column", "z"); attrib)
    end
    NC.NCDataset(joinpath(dir, "hfss_1h_inst.nc"), "c") do ds
        units = "seconds since 2010-01-01 00:00:00"
        NC.defVar(ds, "time", time, ("time",); attrib = Dict("units" => units))
        attrib =
            Dict("units" => "W m^-2", "long_name" => "Surface Upward Sensible Heat Flux")
        NC.defVar(ds, "hfss", Float32[10, 20, 15][1:nt], ("time",); attrib)
    end
    return (; lon, lat, z, time, f, pf, af)
end

"""
    surface(dir)

Write to `dir` the NetCDF file of a known surface field ts(lon, lat, time) on a grid of 2.5
degrees.

Its maps are large enough to be compressed, one time at a time.
Return the coordinates and the function `h` that gives the value at each index.
"""
function surface(dir)
    lon = Float32.(range(-180, 180; length = 145))
    lat = Float32.(range(-90, 90; length = 73))
    time = [0.0, 3600.0, 7200.0]
    h(i, j, l) = Float32(288 + 30 * cosd(lat[j]) + 2 * sind(mod1(i, 144) * 2.5) + l)
    NC.NCDataset(joinpath(dir, "ts_1h_inst.nc"), "c") do ds
        NC.defVar(ds, "lon", lon, ("lon",); attrib = Dict("units" => "degrees_east"))
        NC.defVar(ds, "lat", lat, ("lat",); attrib = Dict("units" => "degrees_north"))
        units = "seconds since 2010-01-01 00:00:00"
        NC.defVar(ds, "time", time, ("time",); attrib = Dict("units" => units))
        values =
            [h(i, j, l) for l in eachindex(time), i in eachindex(lon), j in eachindex(lat)]
        attrib = Dict("units" => "K", "long_name" => "Surface Temperature")
        NC.defVar(ds, "ts", values, ("time", "lon", "lat"); attrib)
    end
    return (; lon, lat, time, h)
end

"""
    plane(dir)

Write to `dir` the NetCDF file of a known field thetaa(x, z, time) of a simulation in a
plane.

The field has more values than a section keeps, so that the section keeps fewer times.
Return the coordinates and the function `g` that gives the value at each index.
"""
function plane(dir)
    x = Float32.(range(0, 63_000; length = 64))
    z = Float32.(range(50, 9950; length = 20))
    time = collect(0.0:60.0:(119 * 60))
    g(i, k, l) = Float32(300 + 0.001 * z[k] + sin(i / 8 + l / 30))
    NC.NCDataset(joinpath(dir, "thetaa_1m_inst.nc"), "c") do ds
        NC.defVar(ds, "x", x, ("x",); attrib = Dict("units" => "m"))
        NC.defVar(ds, "z", z, ("z",); attrib = Dict("units" => "m"))
        units = "seconds since 2010-01-01 00:00:00"
        NC.defVar(ds, "time", time, ("time",); attrib = Dict("units" => units))
        values = [g(i, k, l) for l in eachindex(time), i in eachindex(x), k in eachindex(z)]
        attrib = Dict("units" => "K", "long_name" => "Air Potential Temperature")
        NC.defVar(ds, "thetaa", values, ("time", "x", "z"); attrib)
    end
    return (; x, z, time, g)
end

@testset "reduce and pack" begin
    dir = mktempdir()
    s = synthetic(dir)
    pl = plane(dir)
    sf = surface(dir)
    root = joinpath(dir, "tree")
    base = joinpath(dir, "base")
    files = [
        "ta_1h_average.nc",
        "hus_1h_inst.nc",
        "pfull_1h_average.nc",
        "aren_1h_average.nc",
        "hfss_1h_inst.nc",
    ]
    # A second simulation writes the same temperature at its first output time only.
    short = mktempdir()
    synthetic(short; nt = 1)
    for r in (root, base)
        simulation!(r, "synthetic", files; from = dir)
        simulation!(r, "synthetic_plane", ["thetaa_1m_inst.nc"]; from = dir)
        simulation!(r, "synthetic_short", ["ta_1h_average.nc"]; from = short)
        simulation!(r, "synthetic_surface", ["ts_1h_inst.nc"]; from = dir)
    end
    # A simulation of the build whose only output is a tarball cut short, as a failed upload
    # leaves it.
    let packed = mkpath(joinpath(dir, "packed"))
        cp(joinpath(dir, "ta_1h_average.nc"), joinpath(packed, "ta_1h_average.nc"))
        Tar.create(packed, joinpath(dir, "whole.tar"))
        cut = mkpath(joinpath(root, "synthetic_broken", "output_active"))
        write(joinpath(cut, "nc_files.tar"), read(joinpath(dir, "whole.tar"))[1:2048])
    end
    # The baseline differs from the build in one value of the temperature at the last time.
    NC.NCDataset(
        joinpath(base, "synthetic", "output_active", "ta_1h_average.nc"),
        "a",
    ) do ds
        ds["ta"][3, 2, 2, 6] = ds["ta"][3, 2, 2, 6] - 1   # time, lon, lat, z
    end
    fixture = joinpath(@__DIR__, "fixture")
    isdir(fixture) && rm(fixture; recursive = true)
    build = Dict{String, Any}(
        "number" => 1,
        "url" => "",
        "state" => "passed",
        "message" => "Synthetic build",
    )
    main = Viewer.Baseline(;
        key = "main",
        label = "main",
        number = nothing,
        build,
        tree = base,
    )
    m = quietly() do
        Viewer.write_viewer(
            fixture;
            pipeline = Buildkite.CLIMAATMOS,
            build,
            jobs = [],
            tree = root,
            baselines = [main],
        )
    end
    runs = m["runs"]
    @test sort([r["key"] for r in runs]) ==
          [
        "synthetic",
        "synthetic_broken",
        "synthetic_plane",
        "synthetic_short",
        "synthetic_surface",
    ]
    broken = only(r for r in runs if r["key"] == "synthetic_broken")
    @test isempty(broken["variables"]) && broken["skipped"] == 1
    @test isfile(joinpath(fixture, "manifest.json")) && length(m["baselines"]) == 1
    doc = JSON.parsefile(joinpath(fixture, "data", "synthetic.json"))
    blob = read(joinpath(fixture, "data", "synthetic.bin"))
    @test doc["blob_bytes"] == length(blob)
    vars = Dict(v["id"] => v for v in doc["variables"])
    @test Set(keys(vars)) == Set([
        "ta_1h_average",
        "hus_1h_inst",
        "pfull_1h_average",
        "aren_1h_average",
        "hfss_1h_inst",
    ])
    @test vars["hfss_1h_inst"]["dims"] == ["time"]
    @test Blob.read_array(blob, vars["hfss_1h_inst"]["products"]["series"]["array"]) ==
          [10, 20, 15]
    @test vars["pfull_1h_average"]["products"]["series"]["dims"] == ["z", "time"]

    ta = vars["ta_1h_average"]
    @test ta["dims"] == ["lon", "lat", "z", "time"]
    @test ta["period"] == "1h" && ta["reduction"] == "average" && ta["units"] == "K"
    array(ref) = Blob.read_array(blob, ref)
    # The window of each output time of the average, which starts at its time.
    @test reshape(array(ta["coords"]["time_bounds"]), 2, 3) ==
          [0 3600 7200; 3600 7200 10800]
    @test ta["coords"]["time_bounds"]["dtype"] == "f64" &&
          ta["coords"]["time"]["dtype"] == "f64"
    @test !haskey(vars["hus_1h_inst"]["coords"], "time_bounds")
    maps = ta["products"]["maps"]
    @test maps["z_index"] == collect(0:5)
    @test length(maps["level_range"]) == 6
    level2 = [s.f(i, j, 2, l) for i in 1:9, j in 1:5, l in 1:3]
    @test maps["level_range"][2] ≈ [minimum(level2), maximum(level2)]
    m = reshape(array(maps["array"]), maps["array"]["shape"]...)
    @test m[3, 4, 2, 3] == s.f(3, 4, 2, 3)
    series = reshape(array(ta["products"]["series"]["array"]), 6, 3)
    w = cosd.(s.lat)
    # The means leave out the last longitude, which repeats the first meridian.
    @test series[4, 2] ≈ sum(w[j] * s.f(i, j, 4, 2) for i in 1:8, j in 1:5) / (8 * sum(w)) rtol =
        1e-6
    zonal = reshape(array(ta["products"]["zonal"]["array"]), 5, 6, 3)
    @test zonal[2, 5, 3] ≈ sum(s.f(i, 2, 5, 3) for i in 1:8) / 8 rtol = 1e-6
    span = ta["span"]
    refs = [ta["products"][k]["array"] for k in keys(ta["products"])]
    append!(refs, values(ta["coords"]))
    # The span covers every array but the maps, which follow it.
    @test all(r -> span[1] <= r["offset"] < span[2], filter(r -> r !== maps["array"], refs))
    @test maps["array"]["offset"] >= span[2]

    hus = vars["hus_1h_inst"]
    @test hus["dims"] == ["z", "time"] && collect(keys(hus["products"])) == ["series"]
    # The checks of the values are in the run entry, for the overview.
    summary = Dict(
        v["id"] => v for v in only(r for r in runs if r["key"] == "synthetic")["variables"]
    )
    @test summary["ta_1h_average"]["nonfinite"] == 0 &&
          summary["ta_1h_average"]["violations"] == 0

    # Output at columns keeps every column and time, with the position of each column.
    aren = vars["aren_1h_average"]
    @test aren["dims"] == ["column", "z", "time"] &&
          collect(keys(aren["products"])) == ["columns"]
    @test array(aren["coords"]["column_lat"]) == [10, 20, 30, 40]
    @test array(aren["coords"]["column_lon"]) == [-100, -50, 0, 50]
    cols = aren["products"]["columns"]
    @test cols["time_index"] == [0, 1, 2]
    @test reshape(array(cols["array"]), cols["array"]["shape"]...)[3, 5, 2] ==
          s.af(3, 5, 2)

    # A section that holds more values than a section keeps has fewer times, the last among
    # them.
    pdoc = JSON.parsefile(joinpath(fixture, "data", "synthetic_plane.json"))
    pblob = read(joinpath(fixture, "data", "synthetic_plane.bin"))
    thetaa = only(pdoc["variables"])
    @test thetaa["dims"] == ["x", "z", "time"] && thetaa["period"] == "1m"
    sec = thetaa["products"]["section"]
    ti = sec["time_index"]
    @test 1 < length(ti) < 120 && last(ti) == 119 &&
          64 * 20 * length(ti) <= Reduce.MAX_VALUES
    @test sec["array"]["codec"] == "shuffle-deflate"
    section = reshape(Blob.read_array(pblob, sec["array"]), sec["array"]["shape"]...)
    @test section[5, 7, 2] == pl.g(5, 7, ti[2] + 1)
    @test sort(collect(keys(thetaa["products"]))) == ["section", "series"]

    # Maps without levels, compressed in a chunk for each time.
    sdoc = JSON.parsefile(joinpath(fixture, "data", "synthetic_surface.json"))
    sblob = read(joinpath(fixture, "data", "synthetic_surface.bin"))
    ts = only(sdoc["variables"])
    smaps = ts["products"]["maps"]
    @test smaps["array"]["codec"] == "shuffle-deflate" &&
          length(smaps["array"]["chunks"]) == 3
    @test smaps["z_index"] == [] && smaps["time_index"] == [0, 1, 2]
    surface_maps = reshape(Blob.read_array(sblob, smaps["array"]), 145, 73, 3)
    @test surface_maps[10, 20, 3] == sf.h(10, 20, 3)

    # The values the page must read back, by the indices it uses (zero-based, column-major).
    expected = Dict(
        "map" => Dict(
            "var" => "ta_1h_average",
            "i" => 2,
            "j" => 3,
            "li" => 1,
            "si" => 2,
            "value" => s.f(3, 4, 2, 3),
        ),
        "series" =>
            Dict("var" => "ta_1h_average", "k" => 3, "t" => 1, "value" => series[4, 2]),
        "zonal" => Dict(
            "var" => "ta_1h_average",
            "j" => 1,
            "k" => 4,
            "s" => 2,
            "value" => zonal[2, 5, 3],
        ),
        "column" =>
            Dict("var" => "hus_1h_inst", "k" => 5, "t" => 2, "value" => 6 + 0.3),
        "columns" => Dict(
            "var" => "aren_1h_average",
            "c" => 2,
            "k" => 4,
            "s" => 1,
            "value" => s.af(3, 5, 2),
        ),
        "surface" => Dict(
            "run" => "synthetic_surface",
            "var" => "ts_1h_inst",
            "i" => 9,
            "j" => 19,
            "si" => 2,
            "value" => sf.h(10, 20, 3),
        ),
        "section" => Dict(
            "run" => "synthetic_plane",
            "var" => "thetaa_1m_inst",
            "i" => 4,
            "k" => 6,
            "s" => 1,
            "value" => pl.g(5, 7, ti[2] + 1),
        ),
        "lat" => s.lat,
        "time" => s.time,
    )
    write(joinpath(fixture, "expected.json"), JSON.json(expected))
end

@testset "checks and comparison" begin
    @test Reduce.bounds("ta", "Air Temperature", "K") == (0.0, Inf)
    @test Reduce.bounds(
        "clwen",
        "Envrionment Mass Fraction of Cloud Liquid Water",
        "kg kg^-1",
    ) == (0.0, Inf)
    @test Reduce.bounds("cl", "Cloud fraction", "%") == (0.0, 100.0)
    @test Reduce.bounds("cl", "Cloud fraction", "1") == (0.0, 1.0)
    @test Reduce.bounds("arup", "Updraft Area Fraction", "") == (0.0, 1.0)
    @test Reduce.bounds("pr", "Precipitation", "kg m^-2 s^-1") === nothing
    n, worst = Reduce.violations(Float32[0.5, -1.0f-6, NaN32, -2.0f0, 1.0], 0.0, Inf)
    @test n == 2 && worst == -2.0f0
    # A cloud fraction one rounding error above 100 % is not a violation; one of 0.5 % is.
    n, worst = Reduce.violations(
        Float32[100.000015, 100.5, 40],
        0.0,
        100.0;
        tol = Reduce.ROUNDOFF * 100,
    )
    @test n == 1 && worst == 100.5f0
    n, _ =
        Reduce.violations(Float32[-9.18f-43, 0], 0.0, Inf; tol = Reduce.tolerance(1.0e-40))
    @test n == 0

    # Two packed runs of the synthetic case, the second with a perturbed field, a value that is
    # not finite, and a negative humidity.
    dir = mktempdir()
    s = synthetic(dir)
    for (name, perturb) in (("a", false), ("b", true))
        root = simulation!(
            joinpath(dir, name),
            "synthetic",
            ["ta_1h_average.nc", "hus_1h_inst.nc"];
            from = dir,
        )
        if perturb
            NC.NCDataset(joinpath(root, "ta_1h_average.nc"), "a") do ds
                ds["ta"][2, 3, 4, 5] = ds["ta"][2, 3, 4, 5] + 2   # time, lon, lat, z
                ds["ta"][1, 1, 1, 1] = NaN32
            end
            NC.NCDataset(joinpath(root, "hus_1h_inst.nc"), "a") do ds
                ds["hus"][1, 1] = -1
            end
        end
    end
    out = joinpath(dir, "viewer")
    runs = quietly(() -> Pack.pack_tree(joinpath(dir, "b"), out))
    quietly(() -> Pack.pack_tree(joinpath(dir, "a"), joinpath(out, "baseline")))
    Compare.compare_runs!(out, runs, [("main", "baseline")])
    doc = JSON.parsefile(joinpath(out, "data", "synthetic.json"))
    vars = Dict(v["id"] => v for v in doc["variables"])
    d = vars["ta_1h_average"]["diff"]["main"]
    @test d["identical"] == false && d["comparable"] == true && d["product"] == "maps"
    @test d["maxabs"] ≈ 2
    # The difference of the maps at each level over all times: only level 5 was changed.
    @test d["level_maxabs"] ≈ [0, 0, 0, 0, 2, 0]
    all_values = [s.f(i, j, k, l) for i in 1:9, j in 1:5, k in 1:6, l in 1:3]
    perturbed = s.f(3, 4, 5, 2) + 2   # lon 3, lat 4, z 5, time 2
    @test d["rel"] ≈ 2 / (max(maximum(all_values), perturbed) - minimum(all_values)) rtol =
        1e-5
    @test vars["hus_1h_inst"]["checks"]["bounds"]["violations"] == 1
    @test vars["hus_1h_inst"]["diff"]["main"]["violations_base"] == 0
    @test vars["ta_1h_average"]["checks"]["nonfinite"] == 1
    @test d["nonfinite_base"] == 0
    # The baseline keeps the arrays of the perturbed variable only; the identical one is
    # dropped.
    Compare.drop_identical!(out, runs, [("main", "baseline")])
    bdoc = JSON.parsefile(joinpath(out, "baseline", "data", "synthetic.json"))
    bvars = Dict(v["id"] => v for v in bdoc["variables"])
    @test get(bvars["ta_1h_average"], "same_as_build", false) == false
    @test get(bvars["hus_1h_inst"], "same_as_build", false) == false   # its value was changed
    bblob = read(joinpath(out, "baseline", "data", bdoc["blob"]))
    bta = bvars["ta_1h_average"]
    m = bta["products"]["maps"]["array"]
    maps = reshape(Blob.read_array(bblob, m), m["shape"]...)
    @test maps[3, 4, 2, 3] == s.f(3, 4, 2, 3)
    @test bta["span"][2] <= m["offset"]
    summary = Dict(v["id"] => v for v in runs[1]["variables"])
    @test summary["hus_1h_inst"]["violations"] == 1
    @test summary["ta_1h_average"]["nonfinite"] == 1
    @test summary["ta_1h_average"]["diff"]["main"]["rel"] == d["rel"]
end

@testset "identical baselines are not stored twice" begin
    dir = mktempdir()
    synthetic(dir)
    for name in ("a", "b")
        simulation!(joinpath(dir, name), "synthetic", ["ta_1h_average.nc"]; from = dir)
    end
    out = joinpath(dir, "viewer")
    runs = quietly(() -> Pack.pack_tree(joinpath(dir, "b"), out))
    quietly(() -> Pack.pack_tree(joinpath(dir, "a"), joinpath(out, "previous")))
    before = filesize(joinpath(out, "previous", "data", "synthetic.bin"))
    Compare.compare_runs!(out, runs, [("previous", "previous")])
    # Equal checksums mean equal products, which lets the baseline use the arrays of the build.
    read_doc(dir) = JSON.parsefile(joinpath(dir, "data", "synthetic.json"))
    (v,), (bv,) =
        read_doc(out)["variables"], read_doc(joinpath(out, "previous"))["variables"]
    blob = read(joinpath(out, "data", "synthetic.bin"))
    bblob = read(joinpath(out, "previous", "data", "synthetic.bin"))
    @test v["crc32c"] == bv["crc32c"]
    for k in keys(v["products"])
        @test Blob.read_array(blob, v["products"][k]["array"]) ==
              Blob.read_array(bblob, bv["products"][k]["array"])
    end
    Compare.drop_identical!(out, runs, [("previous", "previous")])
    bdoc = JSON.parsefile(joinpath(out, "previous", "data", "synthetic.json"))
    @test bdoc["variables"][1]["same_as_build"] == true
    @test !haskey(bdoc["variables"][1], "products")
    @test filesize(joinpath(out, "previous", "data", "synthetic.bin")) == 0 < before
end

@testset "a viewer is written from broken and missing output" begin
    dir = mktempdir()
    synthetic(dir)
    tree = joinpath(dir, "tree")
    simulation!(tree, "good", ["ta_1h_average.nc"]; from = dir)
    # A file that is not NetCDF, beside one that is, as a job that failed while writing
    # leaves it.
    broken = simulation!(tree, "broken", ["ta_1h_average.nc"]; from = dir)
    write(
        joinpath(broken, "hus_1h_inst.nc"),
        first(read(joinpath(dir, "hus_1h_inst.nc")), 200),
    )
    # A tarball cut off halfway through its second file, which Tar.extract refuses as a
    # whole.
    packed = mkpath(joinpath(dir, "packed"))
    cp(joinpath(dir, "ta_1h_average.nc"), joinpath(packed, "a_ta_1h_average.nc"))
    cp(joinpath(dir, "hus_1h_inst.nc"), joinpath(packed, "b_hus_1h_inst.nc"))
    Tar.create(packed, joinpath(dir, "whole.tar"))
    cut = mkpath(joinpath(tree, "cut", "output_active"))
    bytes = read(joinpath(dir, "whole.tar"))
    write(
        joinpath(cut, "nc_files.tar"),
        bytes[1:(filesize(joinpath(packed, "a_ta_1h_average.nc")) + 2048)],
    )
    # A job that uploaded no NetCDF file.
    mkpath(joinpath(tree, "empty", "output_active"))

    p = Buildkite.CLIMAATMOS
    build = Dict{String, Any}("number" => 1, "url" => "", "state" => nothing)
    gone = Viewer.Baseline(;
        key = "main",
        label = "main",
        number = nothing,
        build,
        tree = joinpath(dir, "absent"),
    )
    out = joinpath(dir, "viewer")
    # The data of an earlier writing of the directory, which the manifest would not name.
    stale = joinpath(mkpath(joinpath(out, "baseline", "data")), "good.json")
    write(stale, "{}")
    # A job that uploaded the output of a simulation that was not downloaded.
    lost = Dict{String, Any}(
        "id" => "j1",
        "label" => "Lost job",
        "state" => "passed",
        "runs" => ["lost", "empty"],
    )
    # The baseline that cannot be read is logged as a warning.
    m =
        @test_logs (:warn, r"The output of main could not be read") match_mode = :any Viewer.write_viewer(
            out;
            pipeline = p,
            build,
            jobs = [lost],
            tree,
            baselines = [gone],
            notes = ["noted"],
        )
    runs = Dict(r["key"] => r for r in m["runs"])
    @test sort(collect(keys(runs))) == ["broken", "cut", "empty", "good", "lost"]
    @test isempty(runs["lost"]["variables"])
    doc = JSON.parsefile(joinpath(out, "data", "lost.json"))
    @test only(doc["skipped"]) ==
          "the output was uploaded by the job \"Lost job\", but it was not downloaded"
    # A job that uploaded an empty tarball: its directory exists and holds no NetCDF file.
    doc = JSON.parsefile(joinpath(out, "data", "empty.json"))
    @test only(doc["skipped"]) ==
          "the output that the job \"Lost job\" uploaded holds no NetCDF file"
    @test length(runs["good"]["variables"]) == 1 && runs["good"]["skipped"] == 0
    @test length(runs["broken"]["variables"]) == 1 && runs["broken"]["skipped"] == 1
    # The reason names the file, not its path in the directory that the packer works in.
    why = only(JSON.parsefile(joinpath(out, "data", "broken.json"))["skipped"])
    @test startswith(why, "hus_1h_inst.nc: the file could not be read") &&
          !contains(why, "/")
    @test isempty(runs["cut"]["variables"]) && runs["cut"]["skipped"] == 1
    doc = JSON.parsefile(joinpath(out, "data", "cut.json"))
    @test any(startswith("nc_files.tar: could not be unpacked"), doc["skipped"])
    @test isempty(m["baselines"])
    @test m["notes"][1] == "noted"
    @test any(contains("could not be read, so it is not compared"), m["notes"])
    @test isfile(joinpath(out, "index.html")) && isfile(joinpath(out, "js", "app.js"))
    @test !isfile(stale)

    # A build without any output still gets a page that says so.
    m = quietly() do
        Viewer.write_viewer(
            joinpath(dir, "none");
            pipeline = p,
            build,
            jobs = [],
            tree = joinpath(dir, "no-tree"),
        )
    end
    @test isempty(m["runs"]) && isempty(m["notes"])

    # In CI the directory of the downloads exists and is empty; no baseline is packed then.
    absent = Viewer.Baseline(; gone.key, gone.label, gone.number, gone.build, tree)
    m = quietly() do
        Viewer.write_viewer(
            joinpath(dir, "empty");
            pipeline = p,
            build,
            jobs = [],
            tree = mkpath(joinpath(dir, "empty-tree")),
            baselines = [absent],
        )
    end
    @test isempty(m["runs"]) && isempty(m["baselines"]) && isempty(m["notes"])
end

# The reference store of main, in the layout of
# reproducibility_tests/reproducibility_utils.jl of a ClimaAtmos checkout: the one given as
# the argument, or the one that holds this directory.
const ATMOS =
    isempty(ARGS) ? normpath(joinpath(@__DIR__, "..", "..", "..")) : abspath(ARGS[1])
const UTILS = joinpath(ATMOS, "reproducibility_tests", "reproducibility_utils.jl")

@testset "the reference of main is the newest one published" begin
    if !isfile(UTILS)
        @info "no ClimaAtmos checkout at $ATMOS, so the reference store is not tested"
        return
    end
    mine = parse(
        Int,
        first(readlines(joinpath(ATMOS, "reproducibility_tests", "ref_counter.jl"))),
    )
    function reference(store, commit, counter)
        dir = mkpath(joinpath(store, commit, "reproducibility_bundle"))
        write(joinpath(dir, "ref_counter.jl"), "$counter\n")
        return dir
    end
    store = mktempdir()
    reference(store, "1111111", mine - 1)
    # Of two references with the counter of the checkout, the one published last is chosen,
    # not the one whose commit sorts last.
    reference(store, "fff0000", mine)
    sleep(1.1)
    newest = reference(store, "aaa1111", mine)
    dir, commit, note = CI.main_reference(ATMOS; store)
    @test dir == newest && commit == "aaa1111" && isempty(note)
    # A reference with an earlier counter comes with a note.
    old = mktempdir()
    reference(old, "2222222", mine - 1)
    _, commit, note = CI.main_reference(ATMOS; store = old)
    @test commit == "2222222" && contains(note, "expected to differ")
end

@testset "a difference below single precision is not identical" begin
    dir = mktempdir()
    files = map([("a", 0.0), ("b", 1.0e-10)]) do (name, delta)
        path = joinpath(dir, "$name.nc")
        NC.NCDataset(path, "c") do ds
            NC.defVar(ds, "z", [100.0, 200.0], ("z",); attrib = Dict("units" => "m"))
            NC.defVar(
                ds,
                "time",
                [0.0, 60.0],
                ("time",);
                attrib = Dict("units" => "seconds"),
            )
            NC.defVar(ds, "ta", [300.0 + delta 301.0; 302.0 303.0], ("z", "time"))
        end
        path
    end
    entries = map(files) do f
        w = Blob.BlobWriter()
        vars, _ = Reduce.reduce_run([f], w)
        (only(vars), Blob.bytes(w))
    end
    (v, blob), (bv, bblob) = entries
    @test v["crc32c"] != bv["crc32c"]
    d = Compare.compare_variable(v, blob, bv, bblob)
    @test d["identical"] == false && d["rel"] == 0.0
end

@testset "command-line options" begin
    defaults = Dict("main" => "reference", "out" => nothing)
    o = OutputViewer.options(
        ["--main", "none", "--build", "7"],
        defaults;
        required = ["build"],
    )
    @test o["main"] == "none" && o["build"] == "7" && o["out"] === nothing
    @test_throws ErrorException OutputViewer.options(["--mian", "none"], defaults)
    @test_throws ErrorException OutputViewer.options(["--main"], defaults)
    @test_throws ErrorException OutputViewer.options(["main", "none"], defaults)
    @test_throws ErrorException OutputViewer.options(
        String[],
        defaults;
        required = ["build"],
    )
end

@testset "jobs, artifacts and the annotation" begin
    @test Records.size_text(724) == "724 Bytes" && Records.size_text(1) == "1 Byte"
    @test Records.size_text(579_584) == "566 KB" && Records.size_text(1_572_864) == "1.5 MB"
    # Buildkite rounds half up, and a size just above a unit is written in that unit.
    @test Records.size_text(1152) == "1.13 KB" && Records.size_text(102_912) == "101 KB"
    @test Records.size_text(1_048_576) == "1 MB" && Records.size_text(2^30) == "1 GB"
    tsv = tempname()
    write(
        tsv,
        """
        j1\ta1\t579584\tbox/output_active/nc_files.tar
        j1\ta2\t12189\tbox/output_active/summary.pdf
        j2\ta3\t724\tplane/output_active/thetaa_1m_inst.nc
        a line that is not an artifact
        """,
    )
    arts = CI.read_artifacts(tsv)
    @test sort(collect(keys(arts))) == ["j1", "j2"]
    @test arts["j1"][1]["size"] == "566 KB" &&
          arts["j1"][2]["path"] == "box/output_active/summary.pdf"
    p = Buildkite.CLIMAATMOS
    record = Dict{String, Any}(
        "id" => "j1",
        "name" => ":cyclone: Box with rain",
        "state" => "finished",
        "passed" => false,
        "soft_failed" => true,
        "started_at" => "2026-12-18T19:10:34.977Z",
        "finished_at" => "2026-12-18T19:12:04.977Z",
    )
    entry, sources = Viewer.job_entry(p, 5, record, arts["j1"])
    @test entry["label"] == "Box with rain" && entry["state"] == "soft_failed"
    @test entry["run_s"] == 90 &&
          entry["url"] == "https://buildkite.com/clima/climaatmos-ci/builds/5#j1"
    @test only(entry["links"])["path"] == "box/output_active/summary.pdf"
    @test entry["runs"] == ["box"] && only(sources) == ("box", "a1", "nc_files.tar")
    # A job of which only the id is known, and a selection of simulations.
    entry, sources = Viewer.job_entry(
        p,
        5,
        Dict{String, Any}("id" => "j2"),
        arts["j2"];
        only = in(["box"]),
    )
    @test entry["label"] == "j2" && entry["state"] == "unknown" &&
          entry["run_s"] === nothing
    @test isempty(entry["runs"]) && isempty(sources)

    read = Dict("variables" => [Dict("id" => "ta")])
    unread = Dict("variables" => [])
    m(keys, runs = [read]; build = Dict("number" => 7, "pr" => "70")) = Dict(
        "build" => build,
        "baselines" => [Dict("key" => k) for k in keys],
        "runs" => runs,
        "self_url" => "https://example.org/page",
    )
    @test contains(
        Viewer.annotation(m(["main", "previous"]), 7),
        "with main and with the previous push",
    )
    @test contains(
        Viewer.annotation(m(["previous"]), 7),
        "with the previous push, where that push",
    )
    @test contains(Viewer.annotation(m(String[]), 7), "because no baseline was found")
    # A page of another build names it.
    another = m(["main"]; build = Dict("number" => 5, "pr" => "65"))
    @test contains(
        Viewer.annotation(another, 7),
        "the NetCDF output of build 5 of pull request 65 and",
    )
    @test contains(Viewer.annotation(m(["main"]), 7), "the NetCDF output of this build and")
    @test contains(Viewer.annotation(m(String[], []), 7), "found none that could be read")
    @test contains(
        Viewer.annotation(m(String[], [unread]), 7),
        "found none that could be read",
    )
    @test startswith(
        Viewer.annotation(m(["main"]), 7),
        "The <a href=\"https://example.org/page\">",
    )
end

@testset "the choice of baselines" begin
    p = Buildkite.CLIMAATMOS
    choose(keys; kw...) = Fetch.choose_baselines(
        p,
        keys;
        main = "none",
        previous = "none",
        pr = nothing,
        sha = "0000000",
        cache = mktempdir(),
        kw...,
    )
    @test choose(Set(["box"])) == (Viewer.Baseline[], String[])
    @test_throws ErrorException choose(Set(["box"]); main = "latest")
    @test_throws ArgumentError choose(Set(["box"]); main = "reference")
    # A reference of main that cannot be found becomes a note, and none is looked up without output.
    failing() = error("the store is empty")
    bs, notes =
        quietly(() -> choose(Set(["box"]); main = "reference", main_reference = failing))
    @test isempty(bs) && contains(only(notes), "The reference of main could not be found")
    @test choose(Set{String}(); main = "reference", main_reference = failing) ==
          (Viewer.Baseline[], String[])
    b = Viewer.Baseline(;
        key = "main",
        label = "main",
        number = nothing,
        build = Dict{String, Any}(),
        tree = ".",
    )
    bs, notes =
        choose(Set(["box"]); main = "reference", main_reference = () -> (b, ["noted"]))
    @test only(bs) === b && notes == ["noted"]
end

@testset "a variable without values along a dimension is left out" begin
    path = joinpath(mktempdir(), "ta_1h_inst.nc")
    NC.NCDataset(path, "c") do ds
        NC.defDim(ds, "time", Inf)
        NC.defVar(ds, "z", [100.0, 200.0], ("z",); attrib = Dict("units" => "m"))
        NC.defVar(ds, "time", Float64, ("time",); attrib = Dict("units" => "seconds"))
        NC.defVar(ds, "ta", Float32, ("z", "time"))
    end
    vars, skipped = Reduce.reduce_run([path], Blob.BlobWriter())
    @test isempty(vars) && only(skipped) == "ta_1h_inst/ta: no values along time"
end

@testset "a series of one output time is compared by its magnitude" begin
    dir = mktempdir()
    entries = map([("a", 1.0f0), ("b", 1.0003f0)]) do (name, value)
        path = joinpath(dir, "$name.nc")
        NC.NCDataset(path, "c") do ds
            NC.defVar(ds, "time", [0.0], ("time",); attrib = Dict("units" => "seconds"))
            NC.defVar(ds, "pr", [value], ("time",))
        end
        w = Blob.BlobWriter()
        vars, _ = Reduce.reduce_run([path], w)
        (only(vars), Blob.bytes(w))
    end
    (v, blob), (bv, bblob) = entries
    d = Compare.compare_variable(v, blob, bv, bblob)
    # The range of both builds together is the difference itself, which would give 1.
    @test d["rel"] ≈ 3.0e-4 rtol = 1.0e-3
end

@testset "the earlier heads of a pull request include those that force pushes replaced" begin
    commit(sha, date) =
        Dict("sha" => sha, "commit" => Dict("committer" => Dict("date" => date)))
    pushed(sha, date) =
        Dict("event" => "head_ref_force_pushed", "commit_id" => sha, "created_at" => date)
    # The history of #5066: four force pushes, of which the last left one commit.
    commits = [commit("5c38", "2026-12-20T04:53:10Z")]
    events = [
        pushed("082f", "2026-12-19T01:02:08Z"),
        Dict("event" => "labeled", "created_at" => "2026-12-19T01:05:00Z"),
        pushed("b903", "2026-12-19T03:07:37Z"),
        pushed("5371", "2026-12-20T01:38:36Z"),
        pushed("81cb", "2026-12-20T04:33:30Z"),
        pushed("5c38", "2026-12-20T04:54:01Z"),
    ]
    @test Buildkite.heads_before(commits, events, "5c38") ==
          ["81cb", "5371", "b903", "082f"]
    @test Buildkite.heads_before(commits, events, "5371") == ["b903", "082f"]
    @test Buildkite.heads_before(commits, events, "0000") === nothing
    # Pushes without force: each commit was the head once.
    plain = [
        commit("a", "2026-12-01T10:00:00Z"),
        commit("b", "2026-12-02T10:00:00Z"),
        commit("c", "2026-12-03T10:00:00Z"),
    ]
    @test Buildkite.heads_before(plain, [], "c") == ["b", "a"]
end

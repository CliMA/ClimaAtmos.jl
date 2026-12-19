# Run in .buildkite/output_viewer with the test environment, or with `.buildkite` (`--project=..`):
#
#     julia --project=test test/runtests.jl
#
# Besides testing the Julia code, the tests write `test/fixture/`, a viewer directory of a
# synthetic simulation and the values that the page must read from it, which
# `node --test test/site.test.mjs` and `test/page.e2e.mjs` then read.

using Test
import JSON
import NCDatasets as NC

include(joinpath(@__DIR__, "..", "src", "OutputViewer.jl"))
using .OutputViewer: Kernels, Blob, Reduce, Pack, Compare, Viewer, Buildkite, CI
import Tar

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
end

@testset "names and sampling" begin
    @test Reduce.split_id("ta_1d_average") == ("ta", "1d", "average")
    @test Reduce.split_id("orog_inst") == ("orog_inst", "", "")
    @test Reduce.times(10, 10) == collect(1:10)
    t = Reduce.times(100, Reduce.MAX_VALUES ÷ 7)
    @test last(t) == 100 && first(t) == 1 && length(t) <= 7
    # More values at one time than the limit keeps the last time only.
    @test Reduce.times(5, 10, 6) == [5]
    @test Reduce.spread(5, 1) == [5]
end

"""
Write a NetCDF file with a known field ta(lon, lat, z, time) and a column field.
"""
function synthetic(dir)
    lon = Float32.(range(-175, 175; length = 8))
    lat = Float32.(range(-80, 80; length = 5))
    z = Float32[100, 500, 1500, 4000, 9000, 16000]
    time = [0.0, 3600.0, 7200.0]
    f(i, j, k, l) = Float32(250 + i + 10j + 100k + 1000l + 0.25 * sin(i * j))
    path = joinpath(dir, "ta_1h_average.nc")
    NC.NCDataset(path, "c") do ds
        NC.defVar(ds, "lon", lon, ("lon",); attrib = Dict("units" => "degrees_east"))
        NC.defVar(ds, "lat", lat, ("lat",); attrib = Dict("units" => "degrees_north"))
        NC.defVar(ds, "z", z, ("z",); attrib = Dict("units" => "m"))
        NC.defVar(
            ds,
            "time",
            time,
            ("time",);
            attrib = Dict("units" => "seconds since 2010-01-01 00:00:00"),
        )
        ta = [f(i, j, k, l) for l in 1:3, i in 1:8, j in 1:5, k in 1:6]   # time first, as ClimaDiagnostics writes
        NC.defVar(
            ds,
            "ta",
            ta,
            ("time", "lon", "lat", "z");
            attrib = Dict("units" => "K", "long_name" => "Air Temperature"),
        )
    end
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
            [Float32(k + 0.1l) for l in 1:3, k in 1:6],
            ("time", "z");
            attrib = Dict("units" => "kg kg^-1"),
        )
    end
    return (; lon, lat, z, time, f)
end

@testset "reduce and pack" begin
    dir = mktempdir()
    s = synthetic(dir)
    root = joinpath(dir, "tree")
    base = joinpath(dir, "base")
    for (r, f) in Iterators.product((root, base), ("ta_1h_average.nc", "hus_1h_inst.nc"))
        mkpath(joinpath(r, "synthetic", "output_active"))
        cp(joinpath(dir, f), joinpath(r, "synthetic", "output_active", f))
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
    p = Buildkite.Pipeline("clima", "climaatmos-ci", "CliMA/ClimaAtmos.jl")
    build = Dict(
        "number" => 1,
        "url" => "",
        "state" => "passed",
        "message" => "Synthetic build",
    )
    main = (; key = "main", label = "main", number = nothing, build, jobs = [], tree = base)
    m = Viewer.write_viewer(
        fixture;
        pipeline = p,
        build,
        jobs = [],
        tree = root,
        baselines = [main],
        log = _ -> nothing,
    )
    runs = m["runs"]
    @test length(runs) == 1 && runs[1]["key"] == "synthetic"
    @test isfile(joinpath(fixture, "manifest.json")) && length(m["baselines"]) == 1
    doc = JSON.parsefile(joinpath(fixture, "data", "synthetic.json"))
    blob = read(joinpath(fixture, "data", "synthetic.bin"))
    @test doc["blob_bytes"] == length(blob)
    vars = Dict(v["id"] => v for v in doc["variables"])
    @test Set(keys(vars)) == Set(["ta_1h_average", "hus_1h_inst"])

    ta = vars["ta_1h_average"]
    @test ta["dims"] == ["lon", "lat", "z", "time"]
    @test ta["period"] == "1h" && ta["reduction"] == "average" && ta["units"] == "K"
    read_f32(ref) =
        reinterpret(Float32, blob[(ref["offset"] + 1):(ref["offset"] + 4 * ref["length"])])
    maps = ta["products"]["maps"]
    @test maps["z_index"] == collect(0:5)
    @test length(maps["level_range"]) == 6
    level2 = [s.f(i, j, 2, l) for i in 1:8, j in 1:5, l in 1:3]
    @test maps["level_range"][2] ≈ [minimum(level2), maximum(level2)]
    m = reshape(read_f32(maps["array"]), maps["array"]["shape"]...)
    @test m[3, 4, 2, 3] == s.f(3, 4, 2, 3)
    series = reshape(read_f32(ta["products"]["series"]["array"]), 6, 3)
    w = cosd.(s.lat)
    @test series[4, 2] ≈ sum(w[j] * s.f(i, j, 4, 2) for i in 1:8, j in 1:5) / (8 * sum(w))
    zonal = reshape(read_f32(ta["products"]["zonal"]["array"]), 5, 6, 3)
    @test zonal[2, 5, 3] ≈ sum(s.f(i, 2, 5, 3) for i in 1:8) / 8
    span = ta["span"]
    refs = [ta["products"][k]["array"] for k in keys(ta["products"])]
    append!(refs, values(ta["coords"]))
    # The span covers every array but the maps, which follow it.
    @test all(r -> span[1] <= r["offset"] < span[2], filter(r -> r !== maps["array"], refs))
    @test maps["array"]["offset"] >= span[2]

    hus = vars["hus_1h_inst"]
    @test hus["dims"] == ["z", "time"] && collect(keys(hus["products"])) == ["series"]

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

    # Two packed runs of the synthetic case, the second with a perturbed field and a NaN.
    dir = mktempdir()
    s = synthetic(dir)
    for (name, perturb) in (("a", false), ("b", true))
        root = joinpath(dir, name, "synthetic", "output_active")
        mkpath(root)
        for f in ("ta_1h_average.nc", "hus_1h_inst.nc")
            cp(joinpath(dir, f), joinpath(root, f))
        end
        if perturb
            NC.NCDataset(joinpath(root, "ta_1h_average.nc"), "a") do ds
                ds["ta"][2, 3, 4, 5] = ds["ta"][2, 3, 4, 5] + 2   # time, lon, lat, z
            end
            NC.NCDataset(joinpath(root, "hus_1h_inst.nc"), "a") do ds
                ds["hus"][1, 1] = -1
            end
        end
    end
    out = joinpath(dir, "viewer")
    runs = Pack.pack_tree(joinpath(dir, "b"), out; log = _ -> nothing)
    Pack.pack_tree(joinpath(dir, "a"), joinpath(out, "baseline"); log = _ -> nothing)
    Compare.compare_runs!(out, runs, [("main", "baseline")])
    doc = JSON.parsefile(joinpath(out, "data", "synthetic.json"))
    vars = Dict(v["id"] => v for v in doc["variables"])
    d = vars["ta_1h_average"]["diff"]["main"]
    @test d["identical"] == false && d["comparable"] == true && d["product"] == "maps"
    @test d["maxabs"] ≈ 2
    all_values = [s.f(i, j, k, l) for i in 1:8, j in 1:5, k in 1:6, l in 1:3]
    perturbed = s.f(3, 4, 5, 2) + 2   # lon 3, lat 4, z 5, time 2
    @test d["rel"] ≈ 2 / (max(maximum(all_values), perturbed) - minimum(all_values)) rtol =
        1e-5
    @test vars["hus_1h_inst"]["checks"]["bounds"]["violations"] == 1
    @test vars["hus_1h_inst"]["diff"]["main"]["violations_base"] == 0
    # The baseline keeps the arrays of the perturbed variable only; the identical one is dropped.
    Compare.drop_identical!(out, runs, [("main", "baseline")])
    bdoc = JSON.parsefile(joinpath(out, "baseline", "data", "synthetic.json"))
    bvars = Dict(v["id"] => v for v in bdoc["variables"])
    @test get(bvars["ta_1h_average"], "same_as_build", false) == false
    @test get(bvars["hus_1h_inst"], "same_as_build", false) == false   # its value was changed
    bblob = read(joinpath(out, "baseline", "data", bdoc["blob"]))
    bta = bvars["ta_1h_average"]
    m = bta["products"]["maps"]["array"]
    maps = reshape(
        reinterpret(Float32, bblob[(m["offset"] + 1):(m["offset"] + 4 * m["length"])]),
        m["shape"]...,
    )
    @test maps[3, 4, 2, 3] == s.f(3, 4, 2, 3)
    @test bta["span"][2] <= m["offset"]
    summary = Dict(v["id"] => v for v in runs[1]["variables"])
    @test summary["hus_1h_inst"]["violations"] == 1
    @test summary["ta_1h_average"]["diff"]["main"]["rel"] == d["rel"]
end

@testset "identical baselines are not stored twice" begin
    dir = mktempdir()
    synthetic(dir)
    for name in ("a", "b")
        root = joinpath(dir, name, "synthetic", "output_active")
        mkpath(root)
        cp(joinpath(dir, "ta_1h_average.nc"), joinpath(root, "ta_1h_average.nc"))
    end
    out = joinpath(dir, "viewer")
    runs = Pack.pack_tree(joinpath(dir, "b"), out; log = _ -> nothing)
    bruns =
        Pack.pack_tree(joinpath(dir, "a"), joinpath(out, "previous"); log = _ -> nothing)
    write(joinpath(out, "previous", "manifest.json"), JSON.json(Dict("runs" => bruns)))
    before = filesize(joinpath(out, "previous", "data", "synthetic.bin"))
    Compare.compare_runs!(out, runs, [("previous", "previous")])
    Compare.drop_identical!(out, runs, [("previous", "previous")])
    bdoc = JSON.parsefile(joinpath(out, "previous", "data", "synthetic.json"))
    @test bdoc["variables"][1]["same_as_build"] == true
    @test !haskey(bdoc["variables"][1], "products")
    @test filesize(joinpath(out, "previous", "data", "synthetic.bin")) == 0 < before
    @test JSON.parsefile(joinpath(out, "previous", "manifest.json"))["runs"][1]["bytes"] <
          before
end

@testset "a viewer is written from broken and missing output" begin
    dir = mktempdir()
    synthetic(dir)
    tree = joinpath(dir, "tree")
    good = mkpath(joinpath(tree, "good", "output_active"))
    cp(joinpath(dir, "ta_1h_average.nc"), joinpath(good, "ta_1h_average.nc"))
    # A file that is not NetCDF, beside one that is, as a job that failed while writing leaves it.
    broken = mkpath(joinpath(tree, "broken", "output_active"))
    cp(joinpath(dir, "ta_1h_average.nc"), joinpath(broken, "ta_1h_average.nc"))
    write(
        joinpath(broken, "hus_1h_inst.nc"),
        first(read(joinpath(dir, "hus_1h_inst.nc")), 200),
    )
    # A tarball cut off halfway through its second file, which Tar.extract refuses as a whole.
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

    p = Buildkite.Pipeline("clima", "climaatmos-ci", "CliMA/ClimaAtmos.jl")
    build = Dict("number" => 1, "url" => "", "state" => nothing)
    gone = (;
        key = "main",
        label = "main",
        number = nothing,
        build,
        jobs = [],
        tree = joinpath(dir, "absent"),
    )
    out = joinpath(dir, "viewer")
    lines = String[]
    # A job that uploaded the output of a simulation that was not downloaded.
    lost = Dict{String, Any}(
        "id" => "j1",
        "label" => "Lost job",
        "state" => "passed",
        "runs" => ["lost", "empty"],
    )
    m = Viewer.write_viewer(
        out;
        pipeline = p,
        build,
        jobs = [lost],
        tree,
        baselines = [gone],
        notes = ["noted"],
        log = l -> push!(lines, l),
    )
    runs = Dict(r["key"] => r for r in m["runs"])
    @test sort(collect(keys(runs))) == ["broken", "cut", "empty", "good", "lost"]
    @test isempty(runs["lost"]["variables"]) && runs["lost"]["job_id"] == "j1"
    doc = JSON.parsefile(joinpath(out, "data", "lost.json"))
    @test only(doc["skipped"]) ==
          "the output was uploaded by the job \"Lost job\", but it was not downloaded"
    # A job that uploaded an empty tarball: its directory exists and holds no NetCDF file.
    doc = JSON.parsefile(joinpath(out, "data", "empty.json"))
    @test only(doc["skipped"]) ==
          "the output that the job \"Lost job\" uploaded holds no NetCDF file"
    @test length(runs["good"]["variables"]) == 1 && runs["good"]["skipped"] == 0
    @test length(runs["broken"]["variables"]) == 1 && runs["broken"]["skipped"] == 1
    @test isempty(runs["cut"]["variables"]) && runs["cut"]["skipped"] == 1
    doc = JSON.parsefile(joinpath(out, "data", "cut.json"))
    @test any(startswith("nc_files.tar: could not be unpacked"), doc["skipped"])
    @test isempty(m["baselines"])
    @test m["notes"][1] == "noted"
    @test any(contains("could not be read, so it is not compared"), m["notes"])
    @test isfile(joinpath(out, "index.html")) && isfile(joinpath(out, "js", "app.js"))

    # A build without any output still gets a page that says so.
    m = Viewer.write_viewer(
        joinpath(dir, "none");
        pipeline = p,
        build,
        jobs = [],
        tree = joinpath(dir, "no-tree"),
        log = _ -> nothing,
    )
    @test isempty(m["runs"]) && isempty(m["notes"])

    # In CI the directory of the downloads exists and is empty; no baseline is packed then.
    m = Viewer.write_viewer(
        joinpath(dir, "empty");
        pipeline = p,
        build,
        jobs = [],
        tree = mkpath(joinpath(dir, "empty-tree")),
        baselines = [(; gone..., tree)],
        log = _ -> nothing,
    )
    @test isempty(m["runs"]) && isempty(m["baselines"]) && isempty(m["notes"])
end

# The reference store of main, in the layout of reproducibility_tests/reproducibility_utils.jl of
# a ClimaAtmos checkout: this directory's own checkout, or $CLIMAATMOS.
const ATMOS = get(ENV, "CLIMAATMOS", normpath(joinpath(@__DIR__, "..", "..", "..")))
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
    # Of two references with the counter of the checkout, the one published last is chosen, not
    # the one whose commit sorts last.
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

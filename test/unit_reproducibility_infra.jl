#=
julia --project=.buildkite
using Revise; include("test/unit_reproducibility_infra.jl")
=#
using Test
import Dates
import Logging
import ClimaUtilities.OutputPathGenerator

# this also includes reproducibility_utils.jl
include(joinpath("..", "reproducibility_tests/reproducibility_tools.jl"))

quiet_latest_comparable_dirs(args...; kwargs...) =
    Logging.with_logger(Logging.NullLogger()) do
        latest_comparable_dirs(args...; kwargs...)
    end
basenames(x) = map(basename, x) # for debugging
function make_dir(dir, dirname)
    d = mkpath(dirname)
    return joinpath(dir, d)
end

function make_and_cd(f)
    mktempdir() do dir
        cd(dir) do
            f(dir)
        end
    end
end

function make_ref_file_counter(i, dir...)
    d = mkpath(joinpath(dir...))
    open(io -> println(io, i), joinpath(d, "ref_counter.jl"), "w")
    return d
end

function make_rms(
    i,
    dir...;
    subfolder = "output_active",
    rms_file = "computed_rms.dat",
)
    d = mkpath(joinpath(dir..., subfolder))
    open(io -> println(io, i), joinpath(d, rms_file), "w")
    return d
end
rbundle(p) = joinpath(p, "reproducibility_bundle")
function mktempdir2_cd_computed(f) # make two temporary dirs
    mktempdir() do save_dir
        mktempdir() do computed_dir
            cd(computed_dir) do
                f((save_dir, computed_dir))
            end
        end
    end
end

function put_data_file(
    dir,
    fv,
    comms_ctx,
    name = "Y";
    filename = "my_prog_state.hdf5",
)
    mkpath(dir)
    file = joinpath(dir, filename)
    hdfwriter = InputOutput.HDF5Writer(file, comms_ctx)
    InputOutput.write!(hdfwriter, fv, name)
    Base.close(hdfwriter)
end

@testset "Reproducibility infrastructure: latest_comparable_dirs" begin
    # No dirs at all
    make_and_cd() do dir
        dirs = quiet_latest_comparable_dirs(;
            root_dir = dir,
            ref_counter_PR = 2,
            skip = false,
        )
        @test dirs == []
    end

    # No dirs with ref counters
    make_and_cd() do dir
        p1 = mkdir("d1")
        dirs = quiet_latest_comparable_dirs(;
            root_dir = dir,
            ref_counter_PR = 2,
            skip = false,
        )
        @test dirs == []
    end

    # No dirs with matching ref counters
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        dirs = quiet_latest_comparable_dirs(;
            root_dir = dir,
            ref_counter_PR = 2,
            skip = false,
        )
        @test dirs == []
    end

    # 1 matching ref counter
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        d2 = make_ref_file_counter(2, dir, "d2")
        d3 = make_ref_file_counter(3, dir, "d3")
        dirs = quiet_latest_comparable_dirs(;
            root_dir = dir,
            ref_counter_PR = 2,
            skip = false,
        )
        @test dirs == [d2]
    end

    # multiple matching ref counters
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        d2 = make_ref_file_counter(2, dir, "d2")
        d3 = make_ref_file_counter(3, dir, "d3")
        d4 = make_ref_file_counter(3, dir, "d4")
        d5 = make_ref_file_counter(3, dir, "d5")
        d6 = make_ref_file_counter(3, dir, "d6")
        dirs = quiet_latest_comparable_dirs(;
            root_dir = dir,
            ref_counter_PR = 3,
            skip = false,
        )
        @test dirs == [d6, d5, d4, d3] # d6 is most recent
    end

    # matching ref counters that exceed n
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        d2 = make_ref_file_counter(2, dir, "d2")
        d3 = make_ref_file_counter(3, dir, "d3")
        d4 = make_ref_file_counter(3, dir, "d4")
        d5 = make_ref_file_counter(3, dir, "d5")
        d6 = make_ref_file_counter(3, dir, "d6")
        dirs = quiet_latest_comparable_dirs(;
            n = 2,
            root_dir = dir,
            ref_counter_PR = 3,
            skip = false,
        )
        @test dirs == [d6, d5] # d6 is most recent
    end

    # folders modified out of chronological order examples
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        d2 = make_ref_file_counter(2, dir, "d2")
        d3 = make_ref_file_counter(3, dir, "d3")
        d4 = make_ref_file_counter(4, dir, "d4")
        d5 = make_ref_file_counter(5, dir, "d5")
        d6 = make_ref_file_counter(3, dir, "d6")
        dirs = quiet_latest_comparable_dirs(;
            n = 2,
            root_dir = dir,
            ref_counter_PR = 3,
            skip = false,
        )
        @test dirs == [d6, d3]
    end

    # appending to p7 now, confusingly, removes p3:
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        d2 = make_ref_file_counter(2, dir, "d2")
        d3 = make_ref_file_counter(3, dir, "d3")
        d4 = make_ref_file_counter(4, dir, "d4")
        d5 = make_ref_file_counter(5, dir, "d5")
        d6 = make_ref_file_counter(3, dir, "d6")
        d7 = make_ref_file_counter(3, dir, "d7")
        dirs = quiet_latest_comparable_dirs(;
            n = 2,
            root_dir = dir,
            ref_counter_PR = 3,
            skip = false,
        )
        @test dirs == [d7, d6]
    end
end

@testset "Reproducibility infrastructure: validate_reference_folders" begin
    # No dirs at all
    make_and_cd() do dir
        @test invalid_reference_folders(
            sorted_dirs_with_matched_files(; dir),
        ) == []
    end

    # 1 dir without ref counter
    make_and_cd() do dir
        p1 = make_dir(dir, "d1")
        @test invalid_reference_folders(
            sorted_dirs_with_matched_files(; dir),
        ) == []
    end

    # mix
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        r1 = make_dir(dir, "r1")
        d2 = make_ref_file_counter(2, dir, "d2")
        r2 = make_dir(dir, "r2")
        d3 = make_ref_file_counter(3, dir, "d3")
        r3 = make_dir(dir, "r3")
        @test invalid_reference_folders(
            sorted_dirs_with_matched_files(; dir),
        ) == []
    end
end

@testset "Reproducibility infrastructure: compute_bins" begin
    # No dirs at all
    make_and_cd() do dir
        @test compute_bins(dir) == []
    end

    # 1 ref counter
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        @test compute_bins(dir) == [[d1]]
    end

    # 2 ref counter
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        d2 = make_ref_file_counter(2, dir, "d2")
        @test compute_bins(dir) == [[d2], [d1]]
    end

    # 4 ref counter
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        d2 = make_ref_file_counter(2, dir, "d2")
        d3 = make_ref_file_counter(3, dir, "d3")
        d4 = make_ref_file_counter(3, dir, "d4")
        d5 = make_ref_file_counter(5, dir, "d5")
        d6 = make_ref_file_counter(5, dir, "d6")
        d7 = make_ref_file_counter(6, dir, "d7")
        @test compute_bins(dir) == [[d7], [d6, d5], [d4, d3], [d2], [d1]]
        @test occursin(
            "(State 1, ref_counter):",
            string_bins(compute_bins(dir)),
        )
    end

    # simulating folders modified out of chronological order
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        d2 = make_ref_file_counter(2, dir, "d2")
        d3 = make_ref_file_counter(3, dir, "d3")
        d4 = make_ref_file_counter(4, dir, "d4")
        d5 = make_ref_file_counter(3, dir, "d5")
        d6 = make_ref_file_counter(4, dir, "d6")
        d7 = make_ref_file_counter(5, dir, "d7")
        @test compute_bins(dir) == [[d7], [d6, d4], [d5, d3], [d2], [d1]]
    end
end

@testset "Reproducibility infrastructure: get_reference_dirs_to_delete" begin
    # No dirs at all
    make_and_cd() do dir
        dirs = get_reference_dirs_to_delete(; root_dir = dir)
        @test dirs == []
    end

    # dirs without ref counters (assume this isn't reproducibility data)
    make_and_cd() do dir
        d1 = mkdir("d1")
        dirs = get_reference_dirs_to_delete(; root_dir = dir)
        @test dirs == []
    end

    # keep everything case
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        dirs = get_reference_dirs_to_delete(; root_dir = dir)
        @test dirs == []
    end

    #=
    # typical example, consider:

    keep_n_comparable_states
             |    <---- keep_n_bins_back    | oldest
             |                              |
             |  B01 B02 B03 B04 B05 B06 B07 |
             |                              |
             |  p01 p02 p05 p06 p08 p09 p11 |
             |      p03     p07     p10     |
             v      p04                     v newest
    =#
    make_and_cd() do dir
        d01 = make_ref_file_counter(1, dir, "01")
        d02 = make_ref_file_counter(2, dir, "02")
        d03 = make_ref_file_counter(2, dir, "03")
        d04 = make_ref_file_counter(2, dir, "04")
        d05 = make_ref_file_counter(3, dir, "05")
        d06 = make_ref_file_counter(4, dir, "06")
        d07 = make_ref_file_counter(4, dir, "07")
        d08 = make_ref_file_counter(5, dir, "08")
        d09 = make_ref_file_counter(6, dir, "09")
        d10 = make_ref_file_counter(6, dir, "10")
        d11 = make_ref_file_counter(7, dir, "11")
        dirs = get_reference_dirs_to_delete(;
            root_dir = dir,
            keep_n_comparable_states = 1,
            keep_n_bins_back = 5,
        )
        @test dirs == reverse([d01, d02, d03, d04, d06, d09])
        dirs = get_reference_dirs_to_delete(;
            root_dir = dir,
            keep_n_comparable_states = 4,
            keep_n_bins_back = 3,
        )
        @test dirs == reverse([d01, d02, d03, d04, d05, d06, d07])
    end
end

@testset "Reproducibility infrastructure: prune_reference_store" begin
    # Deletes reference folders beyond the retention limits and returns them.
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "01")
        d2 = make_ref_file_counter(2, dir, "02")
        d3 = make_ref_file_counter(3, dir, "03")
        deleted = prune_reference_store(;
            root_dir = dir,
            keep_n_comparable_states = 1,
            keep_n_bins_back = 1,
        )
        @test Set(deleted) == Set([d1, d2])
        @test !ispath(d1)
        @test !ispath(d2)
        @test ispath(d3)  # newest bin kept
    end
    # Nothing to delete: returns empty and leaves the store intact.
    make_and_cd() do dir
        d1 = make_ref_file_counter(1, dir, "d1")
        @test isempty(prune_reference_store(; root_dir = dir))
        @test ispath(d1)
    end
end

function make_file_with_contents(dir, filename, contents)
    mkpath(dir)
    f = joinpath(dir, filename)
    open(io -> println(io, contents), f, "w")
end
# source_checksum and source_has_changed tests removed:
# these functions were dead code and have been deleted.


import OrderedCollections: OrderedDict

@testset "Reproducibility infrastructure: physical_var_label / physical_var_unit" begin
    # Known key returns the metadata label and unit
    @test physical_var_label("c.ρ") == "ρ (density)"
    @test physical_var_unit("c.ρ") == "kg/m³"

    # Unknown key falls back to the key string itself
    @test physical_var_label("c.nonexistent_var") == "c.nonexistent_var"
    @test physical_var_unit("c.nonexistent_var") == ""

    # The warn is actually emitted for unknown keys
    @test_logs (:warn, r"No metadata entry.*c\.mystery_var") physical_var_label(
        "c.mystery_var",
    )
end

@testset "Reproducibility infrastructure: comparison_variable" begin
    @test comparison_variable("c.ρ") == "c.ρ"
    @test comparison_variable("c.sgsʲs.1.ρa") == "c.sgsʲs.1.ρa"
    # Every component of the grid-mean wind is compared as one vector
    @test comparison_variable("c.uₕ.components.data.1") == "u"
    @test comparison_variable("c.uₕ.components.data.2") == "u"
    @test comparison_variable("f.u₃.components.data.3") == "u"
    # Other vector fields are compared per field
    @test comparison_variable("f.sgsʲs.1.u₃.components.data.3") ==
          "f.sgsʲs.1.u₃"

    groups = comparison_groups([
        "f.u₃.components.data.3",
        "c.ρ",
        "c.uₕ.components.data.1",
    ])
    @test collect(keys(groups)) == ["u", "c.ρ"]
    @test groups["u"] == ["c.uₕ.components.data.1", "f.u₃.components.data.3"]
end

quiet_compute_rms(dict_computed, dict_reference) =
    redirect_stdout(devnull) do
        Logging.with_logger(Logging.NullLogger()) do
            compute_rms(;
                job_name = "job",
                reference_keys = collect(keys(dict_reference)),
                dict_computed,
                dict_reference,
            )
        end
    end

@testset "Reproducibility infrastructure: compute_rms" begin
    # The scale is the RMS of the reference, so a uniform relative
    # perturbation has the same relative RMS in a dense and a sparse field.
    δ = 1e-3
    dense = fill(2.0, 100)
    sparse = vcat(fill(2.0, 4), zeros(96))
    reference = Dict("c.ρ" => dense, "c.ρq_rai" => sparse)
    computed = Dict("c.ρ" => dense .* (1 + δ), "c.ρq_rai" => sparse .* (1 + δ))
    results = quiet_compute_rms(computed, reference)
    @test results["c.ρ"].data_scale ≈ 2
    @test results["c.ρq_rai"].data_scale ≈ 2 * sqrt(4 / 100)
    @test results["c.ρ"].relative_rms ≈ δ
    @test results["c.ρq_rai"].relative_rms ≈ δ
    @test results["c.ρq_rai"].n_points == 100

    # Wind components on centers and faces form one variable whose scale is
    # the RMS wind speed, so a small vertical velocity is judged against it.
    reference = Dict(
        "c.uₕ.components.data.1" => fill(3.0, 10),
        "c.uₕ.components.data.2" => fill(4.0, 10),
        "f.u₃.components.data.3" => fill(1e-3, 11),
    )
    computed = copy(reference)
    computed["f.u₃.components.data.3"] = fill(1e-3 + 1e-6, 11)
    results = quiet_compute_rms(computed, reference)
    @test collect(keys(results)) == ["u"]
    @test results["u"].data_scale ≈ sqrt(3^2 + 4^2 + 1e-3^2)
    @test results["u"].rms_diff ≈ 1e-6 rtol = 1e-6
    @test results["u"].n_points == 31
    @test test_reproducibility(; rms_results = results)["u"].reproducible

    # A uniform relative perturbation passes at roundoff level and fails once
    # it is a real change, for a scalar and for the wind.
    reference = Dict(
        "c.ρ" => fill(1.2, 50),
        "c.uₕ.components.data.1" => fill(10.0, 50),
        "f.u₃.components.data.3" => fill(0.01, 51),
    )
    for (δ, reproducible) in ((1e-7, true), (1e-4, false))
        computed = Dict(k => v .* (1 + δ) for (k, v) in reference)
        results = quiet_compute_rms(computed, reference)
        repro = test_reproducibility(; rms_results = results)
        @test repro["c.ρ"].reproducible == reproducible
        @test repro["u"].reproducible == reproducible
    end

    # Squares of small Float32 values do not underflow
    reference = Dict("c.ρq_rai" => fill(1.0f-25, 10))
    computed = Dict("c.ρq_rai" => fill(2.0f-25, 10))
    results = quiet_compute_rms(computed, reference)
    @test results["c.ρq_rai"].rms_diff ≈ 1e-25 rtol = 1e-6
    @test results["c.ρq_rai"].relative_rms ≈ 1 rtol = 1e-6
end

@testset "Reproducibility infrastructure: tolerance" begin
    ϵ = Float64(eps(Float32))
    @test default_tolerance(2.0) ≈ 10 * ϵ * 2
    @test default_tolerance(0.0) ≈ 10 * ϵ
    @test default_tolerance(2.0; scale_floor = 1) ≈ 10 * ϵ * 2
    @test default_tolerance(1e-4; scale_floor = 1) ≈ 10 * ϵ
    @test default_tolerance(1.0; FT = Float64) ≈ 10 * eps(Float64)

    @test physical_scale_floor("u") == 1
    @test physical_scale_floor("c.ρ") == 0

    # A wind at rest is held to the floor rather than to its own noise level,
    # while a scalar of the same magnitude is not.
    noise = (rms_diff = 1e-8, data_scale = 1e-7, relative_rms = 0.1, n_points = 1)
    repro = test_reproducibility(;
        rms_results = OrderedCollections.OrderedDict("u" => noise, "c.ρ" => noise),
    )
    @test repro["u"].reproducible
    @test repro["u"].tolerance ≈ 10 * ϵ
    @test !repro["c.ρ"].reproducible
end

# Helper: create a zero-diff RMS result dict
_rms_pass(keys...) = OrderedDict(
    k => (rms_diff = 0.0, data_scale = 1.0, relative_rms = 0.0, n_points = 1)
    for k in keys
)
# Helper: create a failing RMS result dict (large diff)
_rms_fail(keys...) = OrderedDict(
    k => (rms_diff = 1.0, data_scale = 1.0, relative_rms = 1.0, n_points = 1)
    for k in keys
)

@testset "Reproducibility infrastructure: report_reproducibility_results - filename" begin
    make_and_cd() do dir
        r1 = _rms_pass("a", "b")
        r2 = _rms_fail("a", "b")
        r3 = _rms_pass("a", "b")
        d1 = make_rms(r1, dir, "d1")
        d2 = make_rms(r2, dir, "d2")
        d3 = make_rms(r3, dir, "d3")
        paths = [d1, d2, d3]
        computed_rms_filenames = map(paths) do p
            joinpath(p, "computed_rms.dat")
        end
        io = IOBuffer()
        @test report_reproducibility_results(
            io,
            map(x -> basename(dirname(dirname(x))), computed_rms_filenames),
            map(x -> parse_file(x), computed_rms_filenames);
            n_pass_limit = 2,
            test_broken_report_flakiness = true,
        ) == :now_reproducible
    end
end


@testset "Reproducibility infrastructure: report_reproducibility_results - dict, flaky" begin
    make_and_cd() do dir
        r1 = _rms_pass("a", "b")
        r2 = _rms_fail("a", "b")
        r3 = _rms_pass("a", "b")
        io = IOBuffer()
        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2, r3];
            n_pass_limit = 2,
            test_broken_report_flakiness = true,
        ) == :now_reproducible

        # Only partly failing (one var fails)
        r2_partial = OrderedDict(
            "a" => (rms_diff = 0.0, data_scale = 1.0, relative_rms = 0.0, n_points = 1),
            "b" => (rms_diff = 1.0, data_scale = 1.0, relative_rms = 1.0, n_points = 1),
        )
        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2_partial, r3];
            n_pass_limit = 2,
            test_broken_report_flakiness = true,
        ) == :now_reproducible

        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2, r3];
            n_pass_limit = 5,
            test_broken_report_flakiness = true,
        ) == :not_yet_reproducible

        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2_partial, r3];
            n_pass_limit = 2,
            test_broken_report_flakiness = true,
        ) == :now_reproducible

        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2_partial, r3];
            n_pass_limit = 3,
            test_broken_report_flakiness = true,
        ) == :not_yet_reproducible
    end
end

@testset "Reproducibility infrastructure: report_reproducibility_results - dict, strict" begin
    make_and_cd() do dir
        r1 = _rms_pass("a", "b")
        r2 = _rms_fail("a", "b")
        r3 = _rms_pass("a", "b")
        r2_partial = OrderedDict(
            "a" => (rms_diff = 0.0, data_scale = 1.0, relative_rms = 0.0, n_points = 1),
            "b" => (rms_diff = 1.0, data_scale = 1.0, relative_rms = 1.0, n_points = 1),
        )
        io = IOBuffer()
        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2, r3];
            n_pass_limit = 2,
            test_broken_report_flakiness = false,
        ) == :reproducible

        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2_partial, r3];
            n_pass_limit = 2,
            test_broken_report_flakiness = false,
        ) == :reproducible

        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2, r3];
            n_pass_limit = 5,
            test_broken_report_flakiness = false,
        ) == :not_reproducible

        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2_partial, r3];
            n_pass_limit = 2,
            test_broken_report_flakiness = false,
        ) == :reproducible

        @test report_reproducibility_results(
            io,
            ["S1", "S2", "S3"],
            [r1, r2_partial, r3];
            n_pass_limit = 3,
            test_broken_report_flakiness = false,
        ) == :not_reproducible
    end
end

@testset "Reproducibility infrastructure: rms summary" begin
    make_and_cd() do dir
        rms1 = OrderedDict("a" => 1, "b" => 1)
        rms2 = OrderedDict("a" => 2, "b" => 2)
        rms3 = OrderedDict("a" => 3, "b" => 3)
        d1 = make_rms(rms1, dir, "d1")
        d2 = make_rms(rms2, dir, "d2")
        d3 = make_rms(rms3, dir, "d3")
        d3 = make_rms(rms3, dir, "d3")

        job_ids = ["d1", "d2", "d3"]
        computed_results = get_computed_rms(;
            job_ids,
            subfolder = "output_active",
            is_rms_file = default_is_rms_file,
        )
        io = IOBuffer()
        print_rms_summary(io; results = computed_results)
        s = String(take!(io))
        @test s == "################################# Computed RMS results
RMS[\"d1\"][a] = 1
RMS[\"d1\"][b] = 1
RMS[\"d2\"][a] = 2
RMS[\"d2\"][b] = 2
RMS[\"d3\"][a] = 3
RMS[\"d3\"][b] = 3
#################################
"

        any_skipped = print_skipped_jobs(; results = computed_results)
        @test !any_skipped
    end
end

@testset "Reproducibility infrastructure: rms summary with missing files" begin
    make_and_cd() do dir
        rms1 = OrderedDict("a" => 1, "b" => 1)
        rms2 = OrderedDict("a" => 2, "b" => 2)
        rms3 = OrderedDict("a" => 3, "b" => 3)
        d1 = make_rms(rms1, dir, "d1")
        d2 = make_rms(rms2, dir, "d2"; rms_file = "comuted_rms.dat") # intentional typo
        d3 = make_rms(rms3, dir, "d3")
        Base.touch(joinpath(d3, "prog_state.hdf5")) # not an rms file

        job_ids = ["d1", "d2", "d3"]
        computed_results = get_computed_rms(;
            job_ids,
            subfolder = "output_active",
            is_rms_file = default_is_rms_file,
        )
        io = IOBuffer()
        print_rms_summary(io; results = computed_results)
        s = String(take!(io))
        @test s == "################################# Computed RMS results
RMS[\"d1\"][a] = 1
RMS[\"d1\"][b] = 1
RMS[\"d3\"][a] = 3
RMS[\"d3\"][b] = 3
#################################
"

        io = IOBuffer()
        any_skipped = print_skipped_jobs(io; results = computed_results)
        s = String(take!(io))
        @test any_skipped
        @test s == "Skipped files:
     job_id:`d1`, file:`OrderedDict(\"a\" => 1, \"b\" => 1)`
     job_id:`d3`, file:`OrderedDict(\"a\" => 3, \"b\" => 3)`
" || s == "Skipped files:
     job_id:`d1`, file:`OrderedCollections.OrderedDict(\"a\" => 1, \"b\" => 1)`
     job_id:`d3`, file:`OrderedCollections.OrderedDict(\"a\" => 3, \"b\" => 3)`
"
    end
end

@testset "all_files_in_dir with generate_output_path" begin
    make_and_cd() do dir
        # Tests that symlink directories are not
        # returned in all_files_in_dir
        output_dir = OutputPathGenerator.generate_output_path(dir)
        @test all_files_in_dir(dir) == String[]
    end
end

@testset "Reproducibility infrastructure: save_dir_transform" begin
    make_and_cd() do dir
        job_id = "job_id"
        commit = "commit_sha"
        output = "output_active"
        strip_folder = output
        repro_folder = "rbundle"
        src = joinpath("$job_id", "$output", "$repro_folder", "prog_state.hdf5")
        dst = joinpath("$commit", "$repro_folder", "$job_id", "prog_state.hdf5")
        @test save_dir_transform(
            src;
            dest_root = dir,
            job_id,
            commit,
            repro_folder,
            strip_folder,
        ) == joinpath(dir, dst)

        job_id = "job_id"
        commit = "commit_sha"
        output = "output_active"
        strip_folder = output
        repro_folder = "rbundle"
        src = joinpath("$job_id", "$output", "prog_state.hdf5")
        dst = joinpath("$commit", "$repro_folder", "$job_id", "prog_state.hdf5")
        @test save_dir_transform(
            src;
            dest_root = dir,
            job_id,
            commit,
            repro_folder,
            strip_folder,
        ) == joinpath(dir, dst)
    end
end

@testset "Reproducibility infrastructure: strip_output_active_path" begin
    @test strip_output_active_path(joinpath("a", "b", "c")) ==
          joinpath("a", "b", "c")
    @test strip_output_active_path(joinpath("a", "output_active", "c")) ==
          joinpath("a", "c")
    @test strip_output_active_path(joinpath("a", "output_1234", "c")) ==
          joinpath("a", "c")
    @test strip_output_active_path(joinpath("a", "output_1A34", "c")) ==
          joinpath("a", "output_1A34", "c")
end

@testset "Reproducibility infrastructure: commit_sha_from_rms_file" begin
    @test_throws ErrorException commit_sha_from_rms_file(
        joinpath("a", "b", "c"),
    )
    @test commit_sha_from_rms_file(
        joinpath("a", "b", "computed_rms_H123.dat"),
    ) == "H123"
end

@testset "Reproducibility infrastructure: save_dir_in_out_list" begin
    mktempdir2_cd_computed() do (save_dir, computed_dir)
        hash1 = joinpath(save_dir, "hash1")
        hash2 = joinpath(save_dir, "hash2")
        make_file_with_contents(hash1, "file_x.jl", "abc")
        make_file_with_contents(hash1, "file_y.jl", "abc")
        make_file_with_contents(hash1, "file_z.jl", "abc")
        make_ref_file_counter(3, hash1, "repro_bundle")

        make_file_with_contents(hash2, "file_x.jl", "abc")
        make_file_with_contents(hash2, "file_y.jl", "abc")
        make_file_with_contents(hash2, "file_z.jl", "abc")
        make_ref_file_counter(3, hash2, "repro_bundle")

        make_file_with_contents(computed_dir, "file_x.jl", "abc")
        make_file_with_contents(computed_dir, "file_y.jl", "abc")
        make_file_with_contents(computed_dir, "file_z.jl", "abc")
        ref_counter_file_dir =
            make_ref_file_counter(3, computed_dir, "repro_bundle")
        job_id_1 = joinpath(computed_dir, "repro_bundle", "job_id_1")
        job_id_2 = joinpath(computed_dir, "repro_bundle", "job_id_2")

        mkpath(joinpath(job_id_1, "output_active"))
        file = joinpath(job_id_1, "output_active", "ref_prog_state.dat")
        open(io -> println(io, 1), file, "w")

        mkpath(joinpath(job_id_2, "output_active"))
        file = joinpath(job_id_2, "output_active", "ref_prog_state.dat")
        open(io -> println(io, 1), file, "w")



        repro_folder = "repro_bundle"
        (; files_src, files_dest) = save_dir_in_out_list(;
            dirs_src = [job_id_1, job_id_2],
            dest_root = save_dir,
            commit = "commit_sha",
            repro_folder,
            strip_folder = "output_active",
        )

        @test files_src[1] == joinpath(
            computed_dir,
            "repro_bundle",
            "job_id_1",
            "output_active",
            "ref_prog_state.dat",
        )
        @test files_src[2] == joinpath(
            computed_dir,
            "repro_bundle",
            "job_id_2",
            "output_active",
            "ref_prog_state.dat",
        )
        @test files_dest[1] == joinpath(
            save_dir,
            "commit_sha",
            "repro_bundle",
            "job_id_1",
            "ref_prog_state.dat",
        )
        @test files_dest[1] == joinpath(
            save_dir,
            "commit_sha",
            "repro_bundle",
            "job_id_1",
            "ref_prog_state.dat",
        )

    end
end

@testset "Reproducibility infrastructure: move_data_to_save_dir legacy folder structure" begin
    mktempdir2_cd_computed() do (save_dir, computed_dir)
        hash1 = joinpath(save_dir, "hash1")
        hash2 = joinpath(save_dir, "hash2")
        make_file_with_contents(hash1, "file_x.jl", "abc")
        make_file_with_contents(hash1, "file_y.jl", "abc")
        make_file_with_contents(hash1, "file_z.jl", "abc")
        make_ref_file_counter(3, hash1)

        make_file_with_contents(hash2, "file_x.jl", "abc")
        make_file_with_contents(hash2, "file_y.jl", "abc")
        make_file_with_contents(hash2, "file_z.jl", "abc")
        make_ref_file_counter(3, hash2)

        make_file_with_contents(computed_dir, "file_x.jl", "abc")
        make_file_with_contents(computed_dir, "file_y.jl", "abc")
        make_file_with_contents(computed_dir, "file_z.jl", "abc")
        ref_counter_file_dir = make_ref_file_counter(3, computed_dir)
        job_id_1 = joinpath(computed_dir, "job_id_1")
        job_id_2 = joinpath(computed_dir, "job_id_2")

        mkpath(joinpath(job_id_1, "output_active"))
        file = joinpath(job_id_1, "output_active", "ref_prog_state.dat")
        open(io -> println(io, 1), file, "w")

        mkpath(joinpath(job_id_2, "output_active"))
        file = joinpath(job_id_2, "output_active", "ref_prog_state.dat")
        open(io -> println(io, 1), file, "w")



        repro_folder = "repro_bundle"
        repro_dir = joinpath(save_dir, "hash_new", repro_folder)
        move_data_to_save_dir(;
            dest_root = save_dir,
            buildkite_ci = true,
            commit = "hash_new",
            branch = "unit_test_move_data_to_save_dir",
            in_merge_queue = true,
            dirs_src = [job_id_1, job_id_2],
            ref_counter_file_PR = joinpath(
                ref_counter_file_dir,
                "ref_counter.jl",
            ),
            ref_counter_PR = 3,
            repro_folder,
        )
        @test isfile(joinpath(repro_dir, "job_id_1", "ref_prog_state.dat"))
        @test isfile(joinpath(repro_dir, "job_id_2", "ref_prog_state.dat"))
        @test isfile(joinpath(repro_dir, "ref_counter.jl"))
    end
end

@testset "Reproducibility infrastructure: move_data_to_save_dir" begin
    mktempdir2_cd_computed() do (save_dir, computed_dir)
        hash1 = joinpath(save_dir, "hash1")
        hash2 = joinpath(save_dir, "hash2")
        make_file_with_contents(hash1, "file_x.jl", "abc")
        make_file_with_contents(hash1, "file_y.jl", "abc")
        make_file_with_contents(hash1, "file_z.jl", "abc")
        make_ref_file_counter(3, hash1, "repro_bundle")

        make_file_with_contents(hash2, "file_x.jl", "abc")
        make_file_with_contents(hash2, "file_y.jl", "abc")
        make_file_with_contents(hash2, "file_z.jl", "abc")
        make_ref_file_counter(3, hash2, "repro_bundle")

        make_file_with_contents(computed_dir, "file_x.jl", "abc")
        make_file_with_contents(computed_dir, "file_y.jl", "abc")
        make_file_with_contents(computed_dir, "file_z.jl", "abc")
        ref_counter_file_dir =
            make_ref_file_counter(3, computed_dir, "repro_bundle")
        job_id_1 = joinpath(computed_dir, "repro_bundle", "job_id_1")
        job_id_2 = joinpath(computed_dir, "repro_bundle", "job_id_2")


        mkpath(joinpath(job_id_1, "output_active"))
        file = joinpath(job_id_1, "output_active", "ref_prog_state.dat")
        open(io -> println(io, 1), file, "w")

        mkpath(joinpath(job_id_2, "output_active"))
        file = joinpath(job_id_2, "output_active", "ref_prog_state.dat")
        open(io -> println(io, 1), file, "w")



        repro_folder = "repro_bundle"
        move_data_to_save_dir(;
            strip_folder = "output_active",
            dest_root = save_dir,
            buildkite_ci = true,
            commit = "hash_new",
            branch = "unit_test_move_data_to_save_dir",
            in_merge_queue = true,
            dirs_src = [job_id_1, job_id_2],
            ref_counter_file_PR = joinpath(
                ref_counter_file_dir,
                "ref_counter.jl",
            ),
            repro_folder,
            ref_counter_PR = 3,
        )
        repro_dir = joinpath(save_dir, "hash_new", "repro_bundle")
        @test isfile(joinpath(repro_dir, "job_id_1", "ref_prog_state.dat"))
        @test isfile(joinpath(repro_dir, "job_id_2", "ref_prog_state.dat"))
        @test isfile(joinpath(repro_dir, "ref_counter.jl"))
    end
end

@testset "Reproducibility infrastructure: move_data_to_save_dir with symlinks" begin
    mktempdir2_cd_computed() do (save_dir, computed_dir)
        hash1 = joinpath(save_dir, "hash1")
        hash2 = joinpath(save_dir, "hash2")
        make_file_with_contents(hash1, "file_x.jl", "abc")
        make_file_with_contents(hash1, "file_y.jl", "abc")
        make_file_with_contents(hash1, "file_z.jl", "abc")
        make_ref_file_counter(3, hash1, "repro_bundle")

        make_file_with_contents(hash2, "file_x.jl", "abc")
        make_file_with_contents(hash2, "file_y.jl", "abc")
        make_file_with_contents(hash2, "file_z.jl", "abc")
        make_ref_file_counter(3, hash2, "repro_bundle")

        make_file_with_contents(computed_dir, "file_x.jl", "abc")
        make_file_with_contents(computed_dir, "file_y.jl", "abc")
        make_file_with_contents(computed_dir, "file_z.jl", "abc")
        ref_counter_file_dir =
            make_ref_file_counter(3, computed_dir, "repro_bundle")
        job_id_1 = joinpath(computed_dir, "repro_bundle", "job_id_1")
        job_id_2 = joinpath(computed_dir, "repro_bundle", "job_id_2")


        job_id_1_sym_dir = OutputPathGenerator.generate_output_path(job_id_1)
        file = joinpath(job_id_1_sym_dir, "ref_prog_state.dat")
        open(io -> println(io, 1), file, "w")

        job_id_2_sym_dir = OutputPathGenerator.generate_output_path(job_id_2)
        file = joinpath(job_id_2_sym_dir, "ref_prog_state.dat")
        open(io -> println(io, 1), file, "w")



        repro_folder = "repro_bundle"
        move_data_to_save_dir(;
            strip_folder = "output_active",
            dest_root = save_dir,
            buildkite_ci = true,
            commit = "hash_new",
            branch = "unit_test_move_data_to_save_dir",
            in_merge_queue = true,
            dirs_src = [job_id_1, job_id_2],
            ref_counter_file_PR = joinpath(
                ref_counter_file_dir,
                "ref_counter.jl",
            ),
            repro_folder,
            ref_counter_PR = 3,
        )
        repro_dir = joinpath(save_dir, "hash_new", "repro_bundle")
        @test isfile(joinpath(repro_dir, "job_id_1", "ref_prog_state.dat"))
        @test isfile(joinpath(repro_dir, "job_id_2", "ref_prog_state.dat"))
        @test isfile(joinpath(repro_dir, "ref_counter.jl"))
    end
end

@testset "Reproducibility infrastructure: stage_pr_data" begin
    mktempdir2_cd_computed() do (staging_root, computed_dir)
        repro_folder = "repro_bundle"
        ref_counter_file_PR = joinpath(computed_dir, "ref_counter.jl")
        open(io -> println(io, 7), ref_counter_file_PR, "w")

        # Each job dir holds output_active/<repro_folder>/prog_state.hdf5 and
        # output_active/nc_files.tar, as a PR build's working directory does.
        job_ids = String[]
        for job in ("job_id_1", "job_id_2")
            out_dir = joinpath(computed_dir, job, "output_active")
            bundle = mkpath(joinpath(out_dir, repro_folder))
            open(io -> println(io, 1), joinpath(bundle, "prog_state.hdf5"), "w")
            open(io -> println(io, 2), joinpath(out_dir, "nc_files.tar"), "w")
            push!(job_ids, joinpath(computed_dir, job))
        end

        dest = stage_pr_data(;
            dirs_src = job_ids,
            pr_number = 4242,
            staging_root,
            ref_counter_file_PR,
            repro_folder,
        )

        staged = joinpath(staging_root, "pr-4242", repro_folder)
        @test dest == staged
        @test isfile(joinpath(staged, "job_id_1", "prog_state.hdf5"))
        @test isfile(joinpath(staged, "job_id_2", "prog_state.hdf5"))
        @test isfile(joinpath(staged, "ref_counter.jl"))
        # The diagnostics tarball rides along, for the comparison plots.
        @test isfile(joinpath(staged, "job_id_1", "nc_files.tar"))
        @test isfile(joinpath(staged, "job_id_2", "nc_files.tar"))

        # A later push for the same PR overwrites: only the latest bundle is kept.
        stage_pr_data(;
            dirs_src = [joinpath(computed_dir, "job_id_1")],
            pr_number = 4242,
            staging_root,
            ref_counter_file_PR,
            repro_folder,
        )
        @test isfile(joinpath(staged, "job_id_1", "prog_state.hdf5"))
        @test !ispath(joinpath(staged, "job_id_2"))
    end
end

@testset "Reproducibility infrastructure: stage -> publish flow" begin
    # End-to-end: what stage_output.jl does on a PR build (stage_pr_data), then
    # what publish_reference.jl does on `main` (publish_staged_reference), plus
    # idempotency and the no-staged-bundle path.
    mktempdir() do root
        staging = joinpath(root, "staging")
        dest = joinpath(root, "reference")

        # A PR build's working directory: two jobs, each with a bundle.
        computed = mkpath(joinpath(root, "computed"))
        ref_counter_file_PR = joinpath(computed, "ref_counter.jl")
        open(io -> println(io, 42), ref_counter_file_PR, "w")
        job_ids = String[]
        for job in ("job_a", "job_b")
            bundle = mkpath(
                joinpath(computed, job, "output_active", "reproducibility_bundle"),
            )
            open(io -> println(io, 1), joinpath(bundle, "prog_state.hdf5"), "w")
            push!(job_ids, joinpath(computed, job))
        end

        # STAGE
        stage_pr_data(;
            dirs_src = job_ids,
            pr_number = "123",
            staging_root = staging,
            ref_counter_file_PR,
        )
        @test isdir(joinpath(staging, "pr-123", "reproducibility_bundle"))
        @test !isdir(dest)  # nothing published yet

        commit = get_commit_sha(; commit = "abc1234def")

        # PUBLISH
        @test publish_staged_reference(
            "123",
            commit;
            dest_root = dest,
            staging_root = staging,
        ) == :published
        dest_repro = destination_directory(; dest_root = dest, commit)
        @test isfile(joinpath(dest_repro, "job_a", "prog_state.hdf5"))
        @test isfile(joinpath(dest_repro, "ref_counter.jl"))
        @test read_ref_counter(joinpath(dest_repro, "ref_counter.jl")) == 42
        @test !ispath(joinpath(staging, "pr-123"))  # staging consumed
        # A later PR discovers the published reference (by folder + ref_counter).
        @test dest_repro in sorted_dirs_with_matched_files(; dir = dest)

        # IDEMPOTENT: publishing the same commit again is a no-op.
        @test publish_staged_reference(
            "123",
            commit;
            dest_root = dest,
            staging_root = staging,
        ) == :already_published

        # A PR with nothing staged: nothing to publish.
        @test publish_staged_reference(
            "999",
            get_commit_sha(; commit = "beef5678");
            dest_root = dest,
            staging_root = staging,
        ) == :no_staged_bundle
    end
end

@testset "Reproducibility infrastructure: discover_pr_number" begin
    # `branch` and `commit` are pinned on every call so the CI environment's
    # BUILDKITE_BRANCH (a gh-readonly-queue branch in the merge queue) and
    # BUILDKITE_COMMIT can't leak in: the former would win the branch-parse step
    # ahead of the case under test, and the latter would reach the `gh search
    # prs` fallback and hit the network.
    # 1. BUILDKITE_PULL_REQUEST (a real PR build)
    @test discover_pr_number(;
        pull_request = "123",
        branch = "",
        message = "",
        commit = "",
    ) == 123
    # 2. Parsed from a merge-queue branch (gh-readonly-queue/main/pr-<n>-<sha>)
    @test discover_pr_number(;
        pull_request = "false",
        branch = "gh-readonly-queue/main/pr-42-0a1b2c3",
        message = "",
        commit = "",
    ) == 42
    # A non-merge-queue branch that merely contains "pr-<n>" is NOT matched
    @test isnothing(
        discover_pr_number(;
            pull_request = "false",
            branch = "fix-pr-9-bug",
            message = "",
            commit = "",
        ),
    )
    # A gh-readonly-queue branch without a pr-<n> yields nothing (not `false`)
    @test isnothing(
        discover_pr_number(;
            pull_request = "false",
            branch = "gh-readonly-queue/main/deadbeef",
            message = "",
            commit = "",
        ),
    )
    # 3. Parsed from a squash or merge commit message
    @test discover_pr_number(;
        pull_request = "false",
        branch = "",
        message = "Some squashed change (#456)",
        commit = "",
    ) == 456
    @test discover_pr_number(;
        pull_request = "false",
        branch = "",
        message = "Merge pull request #789 from foo/bar",
        commit = "",
    ) == 789
    # A leading issue reference does NOT win over the trailing squash PR number
    @test discover_pr_number(;
        pull_request = "false",
        branch = "",
        message = "Fix #100 regression (#4652)",
        commit = "",
    ) == 4652
    # An ordinary PR-branch commit (no canonical merge/squash form) is NOT
    # matched, so staging can never be keyed to (and clobber) an unrelated PR
    @test isnothing(
        discover_pr_number(;
            pull_request = "false",
            branch = "",
            message = "address review from #123",
            commit = "",
        ),
    )
    # No usable signal, and no commit, so the `gh` fallback is skipped
    @test isnothing(
        discover_pr_number(;
            pull_request = "false",
            branch = "",
            message = "no pr number here",
            commit = "",
        ),
    )
    # The `gh` fallback is a no-op without a commit (guards before shelling out)
    @test isnothing(github_pr_for_commit(""))
end

@testset "Reproducibility infrastructure: commit_sha_from_dir" begin
    @test commit_sha_from_dir(
        ["CH1", "CH2", "CH3"],
        joinpath("a", "b", "c", "CH1", "e", "f"),
    ) == "CH1"
    @test commit_sha_from_dir(
        ["CH1", "CH2", "CH3"],
        joinpath("a", "b", "c", "CH2", "e", "f"),
    ) == "CH2"
    @test commit_sha_from_dir(
        ["CH1", "CH2", "CH3"],
        joinpath("a", "b", "c", "e", "f", "CH2"),
    ) == "CH2"
    @test commit_sha_from_dir(
        ["CH1", "CH2", "CH3"],
        joinpath("CH2", "a", "b", "c", "e", "f"),
    ) == "CH2"

    @test commit_sha_from_dir(
        ["CH1_xyz", "CH2_xyz", "CH3_xyz"],
        joinpath("a", "b", "c", "CH1", "e", "f"),
    ) == "CH1"
    @test commit_sha_from_dir(
        ["CH1_xyz", "CH2_xyz", "CH3_xyz"],
        joinpath("a", "b", "c", "CH2", "e", "f"),
    ) == "CH2"
    @test commit_sha_from_dir(
        ["CH1_xyz", "CH2_xyz", "CH3_xyz"],
        joinpath("a", "b", "c", "e", "f", "CH2"),
    ) == "CH2"
    @test commit_sha_from_dir(
        ["CH1_xyz", "CH2_xyz", "CH3_xyz"],
        joinpath("CH2", "a", "b", "c", "e", "f"),
    ) == "CH2"
end

using ClimaComms
using ClimaCore: Spaces, Fields, Grids, Geometry, Hypsography, InputOutput
using ClimaCore
using ClimaCore.CommonGrids
import LinearAlgebra
@testset "Reproducibility infrastructure: to_dict" begin
    make_and_cd() do dir
        grid = ExtrudedCubedSphereGrid(;
            z_elem = 10,
            z_min = 0,
            z_max = 1,
            radius = 10,
            h_elem = 10,
            n_quad_points = 4,
        )
        space =
            Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellCenter())
        comms_ctx = ClimaComms.context(space)

        fv = Fields.FieldVector(; x = ones(space), y = ones(space))
        file = joinpath(dir, "fv.hdf5")
        hdfwriter = InputOutput.HDF5Writer(file, comms_ctx)
        InputOutput.write!(hdfwriter, fv, "fv")
        Base.close(hdfwriter)
        dict = to_dict(file, "fv", comms_ctx)
        @test dict["x"] isa Vector{Float64}
        @test dict["y"] isa Vector{Float64}
        zdict = zero_dict(file, "fv", comms_ctx)
        @test zdict["x"] isa Vector{Float64}
        @test zdict["y"] isa Vector{Float64}
        @test all(x -> iszero(x), zdict["x"])
        @test all(x -> iszero(x), zdict["y"])
    end
end

# A state holding a density and a wind with uniform physical components
# `(u, v)` at cell centers and `w` at cell faces, stored in the covariant
# components that the model uses.
function wind_state(grid; u = 3, v = 4, w = 2)
    center_space =
        Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellCenter())
    face_space = Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellFace())
    FT = Spaces.undertype(center_space)
    uₕ_local = fill(Geometry.UVVector(FT(u), FT(v)), center_space)
    u₃_local = fill(Geometry.WVector(FT(w)), face_space)
    return Fields.FieldVector(;
        c = (;
            ρ = ones(FT, center_space),
            uₕ = Geometry.Covariant12Vector.(uₕ_local),
        ),
        f = (; u₃ = Geometry.Covariant3Vector.(u₃_local)),
    )
end

sphere_grid(FT; h_elem, z_elem) = ExtrudedCubedSphereGrid(
    FT;
    z_elem,
    z_min = 0,
    z_max = 1000,
    radius = 6.4e6,
    h_elem,
    n_quad_points = 3,
)

function box_grid(FT; hypsography_fun = (h_grid, z_grid) -> Grids.Flat())
    return Box3DGrid(
        FT;
        z_elem = 4,
        x_min = 0,
        x_max = 1000,
        y_min = 0,
        y_max = 1000,
        z_min = 0,
        z_max = 2000,
        periodic_x = true,
        periodic_y = true,
        n_quad_points = 3,
        x_elem = 2,
        y_elem = 2,
        hypsography_fun,
    )
end

function sinusoidal_hypsography(h_grid, z_grid)
    h_space = Spaces.SpectralElementSpace2D(h_grid)
    surface_elevation(coord) = Geometry.ZPoint(
        200 * (1 + sinpi(2 * coord.x / 1000) * cospi(2 * coord.y / 1000)),
    )
    z_surface = surface_elevation.(Fields.coordinate_field(h_space))
    return Hypsography.LinearAdaption(z_surface)
end

# Write `Y` to a file in `dir` and read it back with `to_dict`.
function write_and_read_dict(dir, Y)
    comms_ctx = ClimaComms.context(Y.c)
    put_data_file(dir, Y, comms_ctx)
    return to_dict(joinpath(dir, "my_prog_state.hdf5"), "Y", comms_ctx)
end

@testset "Reproducibility infrastructure: physical wind on $name" for (
    name,
    grid,
) in (
    ("a sphere", sphere_grid(Float32; h_elem = 2, z_elem = 4)),
    ("a box", box_grid(Float64)),
    (
        "a box with topography",
        box_grid(Float64; hypsography_fun = sinusoidal_hypsography),
    ),
)
    make_and_cd() do dir
        Y = wind_state(grid)
        dict = write_and_read_dict(dir, Y)
        FT = eltype(dict["c.ρ"])

        # At every point the stored components have the magnitude of the
        # vector in the metric of the grid.
        for (key, field) in (("c.uₕ", Y.c.uₕ), ("f.u₃", Y.f.u₃))
            components = filter(startswith(key * ".components"), keys(dict))
            @test length(components) == 3
            speed² = sum(k -> dict[k] .^ 2, components)
            @test speed² ≈ vec(Array(parent(LinearAlgebra.norm_sqr.(field)))) rtol =
                100 * eps(FT)
        end

        results = quiet_compute_rms(dict, dict)
        @test results["u"].rms_diff == 0
        if name == "a box with topography"
            # Terrain-following surfaces tilt the vertical covariant basis
            # vector, so `u₃` has horizontal physical components.
            @test any(!iszero, dict["f.u₃.components.data.1"])
        else
            @test results["u"].data_scale ≈ sqrt(3^2 + 4^2 + 2^2) rtol =
                100 * eps(FT)
        end
    end
end

@testset "Reproducibility infrastructure: wind scale is independent of resolution" begin
    make_and_cd() do dir
        scales = map(((2, 4), (4, 8))) do (h_elem, z_elem)
            Y = wind_state(sphere_grid(Float32; h_elem, z_elem))
            dict = write_and_read_dict(joinpath(dir, "h_elem_$h_elem"), Y)
            covariant_scale = sqrt(
                mean_square(parent(Y.c.uₕ)) + mean_square(parent(Y.f.u₃)),
            )
            (; physical = quiet_compute_rms(dict, dict)["u"].data_scale, covariant_scale)
        end
        @test scales[1].physical ≈ scales[2].physical rtol = 1e-5
        # The covariant components carry the grid spacing, which halves here.
        @test scales[1].covariant_scale > 1.5 * scales[2].covariant_scale
    end
end

@testset "Reproducibility infrastructure: export_reproducibility_results with a wind" begin
    mktempdir2_cd_computed() do (save_dir, computed_dir)
        grid = sphere_grid(Float64; h_elem = 2, z_elem = 4)
        Y_reference = wind_state(grid; w = 1e-3)
        comms_ctx = ClimaComms.context(Y_reference.c)
        job_id = "unit_test_wind"
        rfolder = "rbundle"
        commit_sha = "sha_01"
        d01 = make_ref_file_counter(1, save_dir, commit_sha)
        put_data_file(
            joinpath(d01, job_id),
            Y_reference,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )

        # Export `Y`, compare it against the reference, and report on the
        # comparison that was written to file.
        function exported_report(Y)
            (_, _, dirs, how) = redirect_stdout(devnull) do
                export_reproducibility_results(
                    Y,
                    comms_ctx;
                    job_id,
                    save_dir,
                    computed_dir,
                    name = "Y",
                    reference_filename = "ref_prog_state.hdf5",
                    computed_filename = "computed_prog_state.hdf5",
                    n = 10,
                    ref_counter_PR = 1,
                    skip = false,
                    repro_folder = rfolder,
                )
            end
            @test how == :successful_comparison
            @test dirs == [d01]
            rms_file =
                joinpath(computed_dir, rfolder, "computed_rms_$commit_sha.dat")
            rms_results = parse_file(rms_file)
            io = IOBuffer()
            status = report_reproducibility_results(
                io,
                [commit_sha],
                [rms_results];
                test_broken_report_flakiness = false,
            )
            return (; rms_results, status, table = String(take!(io)))
        end

        # A relative change of 1e-3 in a vertical velocity of 1 mm/s is far
        # below roundoff for a 5 m/s wind.
        Y = wind_state(grid; w = 1e-3 * (1 + 1e-3))
        (; rms_results, status, table) = exported_report(Y)
        @test collect(keys(rms_results)) == ["u", "c.ρ"]
        @test rms_results["u"].data_scale ≈ 5 rtol = 1e-6
        @test rms_results["u"].rms_diff ≈ 1e-6 rtol = 1e-6
        @test rms_results["c.ρ"].rms_diff == 0
        @test status == :reproducible
        @test occursin("u (wind vector)", table)

        # A relative change of 1e-4 in the horizontal wind is a real change.
        Y = wind_state(grid; u = 3 * (1 + 1e-4), v = 4 * (1 + 1e-4), w = 1e-3)
        (; rms_results, status) = exported_report(Y)
        @test rms_results["u"].rms_diff ≈ 5e-4 rtol = 1e-6
        @test rms_results["c.ρ"].rms_diff == 0
        @test status == :not_reproducible
    end
end

@testset "Reproducibility infrastructure: to_dict with vector fields" begin
    make_and_cd() do dir
        FT = Float32
        grid = ExtrudedCubedSphereGrid(
            FT;
            z_elem = 4,
            z_min = 0,
            z_max = 1000,
            radius = 6.4e6,
            h_elem = 2,
            n_quad_points = 3,
        )
        center_space =
            Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellCenter())
        face_space =
            Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellFace())
        comms_ctx = ClimaComms.context(center_space)

        uₕ_local = fill(Geometry.UVVector(FT(3), FT(4)), center_space)
        u₃_local = fill(Geometry.WVector(FT(2)), face_space)
        u₃ = Geometry.Covariant3Vector.(u₃_local)
        Y = Fields.FieldVector(;
            c = (;
                ρ = ones(FT, center_space),
                uₕ = Geometry.Covariant12Vector.(uₕ_local),
                sgsʲs = fill(((; ρa = FT(1)),), center_space),
            ),
            f = (; u₃, sgsʲs = (u₃ʲ -> ((; u₃ = u₃ʲ),)).(u₃)),
        )
        file = joinpath(dir, "Y.hdf5")
        hdfwriter = InputOutput.HDF5Writer(file, comms_ctx)
        InputOutput.write!(hdfwriter, Y, "Y")
        Base.close(hdfwriter)

        # Vector fields are stored as physical components, free of the grid
        # spacing carried by the covariant components.
        dict = to_dict(file, "Y", comms_ctx)
        @test all(≈(3), dict["c.uₕ.components.data.1"])
        @test all(≈(4), dict["c.uₕ.components.data.2"])
        @test all(≈(2), dict["f.u₃.components.data.3"])
        @test all(≈(2), dict["f.sgsʲs.1.u₃.components.data.3"])
        @test all(isone, dict["c.sgsʲs.1.ρa"])

        @test sort!(collect(keys(comparison_groups(keys(dict))))) ==
              ["c.sgsʲs.1.ρa", "c.ρ", "f.sgsʲs.1.u₃", "u"]
        @test all(k -> haskey(PHYSICAL_VAR_METADATA, comparison_variable(k)), keys(dict))

        # The wind is one variable with the RMS wind speed as its scale
        results = redirect_stdout(devnull) do
            compute_rms(;
                job_name = "job",
                reference_keys = collect(keys(dict)),
                dict_computed = dict,
                dict_reference = dict,
            )
        end
        @test results["u"].data_scale ≈ sqrt(3^2 + 4^2 + 2^2)
        @test results["u"].rms_diff == 0

        zero_results = zero_rms_results(file, "Y", comms_ctx)
        @test keys(zero_results) == keys(results)
        @test zero_results["u"].n_points == results["u"].n_points
    end
end

# ## state 1: end of simulation, folder structure
#  - `job_id/output_dir/`
#  - `job_id/output_dir/reproducibility_bundle/`
#  - `job_id/output_dir/reproducibility_bundle/ref_counter.jl`
#  - `job_id/output_dir/reproducibility_bundle/prog_state.hdf5`
# ## state 2: data is saved for future reference
#  - `commit_hash/job_id/reproducibility_bundle/`
#  - `commit_hash/job_id/reproducibility_bundle/ref_counter.jl`
#  - `commit_hash/job_id/reproducibility_bundle/prog_state.hdf5`

@testset "Reproducibility infrastructure: reproducibility_results - legacy folder structure" begin
    mktempdir2_cd_computed() do (save_dir, computed_dir)
        grid = ExtrudedCubedSphereGrid(;
            z_elem = 5,
            z_min = 0,
            z_max = 1,
            radius = 10,
            h_elem = 5,
            n_quad_points = 2,
        )
        space =
            Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellCenter())
        comms_ctx = ClimaComms.context(space)

        # Folder structure:
        job_id = "unit_test"
        rfolder = "rbundle"
        output = "output_active"
        repro_dir = joinpath(computed_dir, job_id, output, rfolder)
        mkpath(repro_dir)

        fv = Fields.FieldVector(; x = ones(space), y = ones(space))
        file = joinpath(repro_dir, "my_prog_state.hdf5")
        hdfwriter = InputOutput.HDF5Writer(file, comms_ctx)
        InputOutput.write!(hdfwriter, fv, "Y")
        Base.close(hdfwriter)

        # Not on buildkite
        (d, v, how) = reproducibility_results(
            comms_ctx;
            job_id,
            name = "Y",
            save_dir = save_dir,
            ref_counter_PR = 1,
            reference_filename = "my_prog_state.hdf5",
            data_file_computed = file,
            skip = true,
        )
        @test length(v) == 1
        @test v[1]["x"] isa NamedTuple
        @test v[1]["y"] isa NamedTuple
        @test iszero(v[1]["x"].rms_diff)
        @test iszero(v[1]["y"].rms_diff)

        @test isempty(d)
        @test how == :skipped

        # Empty comparable dirs
        job_id = "unit_test"
        (d, v, how) = reproducibility_results(
            comms_ctx;
            job_id,
            name = "Y",
            save_dir = save_dir,
            reference_filename = "my_prog_state.hdf5",
            ref_counter_PR = 1,
            data_file_computed = file,
            skip = false,
        )
        @test length(v) == 1
        @test v[1]["x"] isa NamedTuple
        @test v[1]["y"] isa NamedTuple
        @test iszero(v[1]["x"].rms_diff)
        @test iszero(v[1]["y"].rms_diff)

        @test isempty(d)
        @test how == :no_comparable_dirs

        # Successful comparison

        commit_sha_01 = "commit_hash_01"
        commit_sha_02 = "commit_hash_02"
        commit_sha_03 = "commit_hash_03"
        commit_sha_04 = "commit_hash_04"
        commit_sha_05 = "commit_hash_05"
        d01 = make_ref_file_counter(1, save_dir, commit_sha_01, rfolder)
        d02 = make_ref_file_counter(2, save_dir, commit_sha_02, rfolder)
        d03 = make_ref_file_counter(3, save_dir, commit_sha_03, rfolder)
        d04 = make_ref_file_counter(3, save_dir, commit_sha_04, rfolder)
        d05 = make_ref_file_counter(3, save_dir, commit_sha_05, rfolder)

        put_data_file(
            joinpath(d01, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d02, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d03, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d04, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        fv.x .= 200
        fv.y .= 300
        put_data_file(
            joinpath(d05, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )

        # Test folder structure
        @test isfile(
            joinpath(
                computed_dir,
                job_id,
                output,
                rfolder,
                "my_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_01,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_02,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_03,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_04,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_05,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )

        (d, v, how) = reproducibility_results(
            comms_ctx;
            job_id,
            name = "Y",
            save_dir = save_dir,
            ref_counter_PR = 3,
            reference_filename = "ref_prog_state.hdf5",
            data_file_computed = file,
            skip = false,
        )
        # The first we compare against is most recent,
        # And we set `fv.x .= 200` and `fv.y .= 300` for
        # that dataset.
        @test v[1]["x"].rms_diff > 0  # different data
        @test v[1]["y"].rms_diff > 0
        @test iszero(v[2]["x"].rms_diff)
        @test iszero(v[2]["y"].rms_diff)
        @test iszero(v[3]["x"].rms_diff)
        @test iszero(v[3]["y"].rms_diff)

        @test d == [d05, d04, d03]
        @test how == :successful_comparison
    end
end

@testset "Reproducibility infrastructure: reproducibility_results" begin
    mktempdir2_cd_computed() do (save_dir, computed_dir)
        grid = ExtrudedCubedSphereGrid(;
            z_elem = 5,
            z_min = 0,
            z_max = 1,
            radius = 10,
            h_elem = 5,
            n_quad_points = 2,
        )
        space =
            Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellCenter())
        comms_ctx = ClimaComms.context(space)

        fv = Fields.FieldVector(; x = ones(space), y = ones(space))

        # Folder structure:
        job_id = "unit_test"
        rfolder = "rbundle"
        output = "output_active"
        repro_dir = joinpath(computed_dir, job_id, output, rfolder)
        mkpath(repro_dir)

        file = joinpath(repro_dir, "computed_prog_state.hdf5")
        mkpath(repro_dir)
        hdfwriter = InputOutput.HDF5Writer(file, comms_ctx)
        InputOutput.write!(hdfwriter, fv, "Y")
        Base.close(hdfwriter)

        # Not on buildkite
        (d, v, how) = reproducibility_results(
            comms_ctx;
            job_id,
            name = "Y",
            save_dir = save_dir,
            ref_counter_PR = 1,
            reference_filename = "ref_prog_state.hdf5",
            data_file_computed = file,
            skip = true,
        )
        @test length(v) == 1
        @test v[1]["x"] isa NamedTuple
        @test v[1]["y"] isa NamedTuple
        @test iszero(v[1]["x"].rms_diff)
        @test iszero(v[1]["y"].rms_diff)

        @test isempty(d)
        @test how == :skipped

        # Empty comparable dirs
        (d, v, how) = reproducibility_results(
            comms_ctx;
            job_id,
            name = "Y",
            save_dir = save_dir,
            reference_filename = "ref_prog_state.hdf5",
            ref_counter_PR = 1,
            data_file_computed = file,
            skip = false,
        )
        @test length(v) == 1
        @test v[1]["x"] isa NamedTuple
        @test v[1]["y"] isa NamedTuple
        @test iszero(v[1]["x"].rms_diff)
        @test iszero(v[1]["y"].rms_diff)

        @test isempty(d)
        @test how == :no_comparable_dirs

        # Successful comparison

        commit_sha_01 = "commit_hash_01"
        commit_sha_02 = "commit_hash_02"
        commit_sha_03 = "commit_hash_03"
        commit_sha_04 = "commit_hash_04"
        commit_sha_05 = "commit_hash_05"
        d01 = make_ref_file_counter(1, save_dir, commit_sha_01, rfolder)
        d02 = make_ref_file_counter(2, save_dir, commit_sha_02, rfolder)
        d03 = make_ref_file_counter(3, save_dir, commit_sha_03, rfolder)
        d04 = make_ref_file_counter(3, save_dir, commit_sha_04, rfolder)
        d05 = make_ref_file_counter(3, save_dir, commit_sha_05, rfolder)

        put_data_file(
            joinpath(d01, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d02, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d03, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d04, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        fv.x .= 200
        fv.y .= 300
        put_data_file(
            joinpath(d05, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )

        job_id = "unit_test"
        (d, v, how) = reproducibility_results(
            comms_ctx;
            job_id,
            name = "Y",
            save_dir = save_dir,
            ref_counter_PR = 3,
            reference_filename = "ref_prog_state.hdf5",
            data_file_computed = file,
            skip = false,
        )
        # The first we compare against is most recent,
        # And we set `fv.x .= 200` and `fv.y .= 300` for
        # that dataset.
        @test v[1]["x"].rms_diff > 0  # different data
        @test v[1]["y"].rms_diff > 0
        @test iszero(v[2]["x"].rms_diff)
        @test iszero(v[2]["y"].rms_diff)
        @test iszero(v[3]["x"].rms_diff)
        @test iszero(v[3]["y"].rms_diff)

        @test d == [d05, d04, d03]
        @test how == :successful_comparison

        # Test folder structure
        @test isfile(
            joinpath(
                computed_dir,
                job_id,
                output,
                rfolder,
                "computed_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_01,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_02,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_03,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_04,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )
        @test isfile(
            joinpath(
                save_dir,
                commit_sha_05,
                rfolder,
                job_id,
                "ref_prog_state.hdf5",
            ),
        )
    end
end

@testset "Reproducibility infrastructure: export_reproducibility_results, legacy folder structure" begin
    mktempdir2_cd_computed() do (save_dir, computed_dir)
        grid = ExtrudedCubedSphereGrid(;
            z_elem = 5,
            z_min = 0,
            z_max = 1,
            radius = 10,
            h_elem = 5,
            n_quad_points = 2,
        )
        space =
            Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellCenter())
        comms_ctx = ClimaComms.context(space)

        # Folder structure:
        job_id = "unit_test_export_reproducibility_results"
        rfolder = "rbundle"
        output = "output_active"
        repro_dir = joinpath(computed_dir, job_id, output, rfolder)
        mkpath(repro_dir)

        fv = Fields.FieldVector(; x = ones(space), y = ones(space))

        # Test skipped case
        (data_file_computed, computed_mses, dirs, how) =
            export_reproducibility_results(
                fv,
                comms_ctx;
                job_id,
                save_dir = save_dir,
                computed_dir = computed_dir,
                name = "Y",
                n = 10,
                ref_counter_PR = 1,
                skip = true,
            )
        @test how == :skipped
        @test isempty(dirs)

        # Test no comparable dirs
        (data_file_computed, computed_mses, dirs, how) =
            export_reproducibility_results(
                fv,
                comms_ctx;
                job_id,
                save_dir = save_dir,
                computed_dir = computed_dir,
                name = "Y",
                n = 10,
                ref_counter_PR = 1,
                skip = false,
            )
        @test how == :no_comparable_dirs
        @test isempty(dirs)

        # Successful comparisons, legacy path configuration
        commit_sha_01 = "commit_hash_01"
        commit_sha_02 = "commit_hash_02"
        commit_sha_03 = "commit_hash_03"
        commit_sha_04 = "commit_hash_04"
        commit_sha_05 = "commit_hash_05"
        d01 = make_ref_file_counter(1, save_dir, commit_sha_01)
        d02 = make_ref_file_counter(2, save_dir, commit_sha_02)
        d03 = make_ref_file_counter(3, save_dir, commit_sha_03)
        d04 = make_ref_file_counter(3, save_dir, commit_sha_04)
        d05 = make_ref_file_counter(3, save_dir, commit_sha_05)

        put_data_file(
            joinpath(d01, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d02, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d03, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d04, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        fv.x .= 200
        fv.y .= 300
        put_data_file(
            joinpath(d05, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )

        @test isfile(joinpath(d01, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d02, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d03, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d04, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d05, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d01, "ref_counter.jl"))
        @test isfile(joinpath(d02, "ref_counter.jl"))
        @test isfile(joinpath(d03, "ref_counter.jl"))
        @test isfile(joinpath(d04, "ref_counter.jl"))
        @test isfile(joinpath(d05, "ref_counter.jl"))

        (data_file_computed, computed_mses, dirs, how) =
            export_reproducibility_results(
                fv,
                comms_ctx;
                job_id,
                save_dir = save_dir,
                computed_dir = computed_dir,
                name = "Y",
                reference_filename = "ref_prog_state.hdf5",
                computed_filename = "computed_prog_state.hdf5",
                n = 10,
                ref_counter_PR = 3,
                skip = false,
            )
        @test how == :successful_comparison
        @test dirs == [d05, d04, d03]
    end
end

@testset "Reproducibility infrastructure: export_reproducibility_results" begin
    mktempdir2_cd_computed() do (save_dir, computed_dir)
        grid = ExtrudedCubedSphereGrid(;
            z_elem = 5,
            z_min = 0,
            z_max = 1,
            radius = 10,
            h_elem = 5,
            n_quad_points = 2,
        )
        space =
            Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellCenter())
        comms_ctx = ClimaComms.context(space)

        # Folder structure:
        job_id = "unit_test_export_reproducibility_results"
        rfolder = "rbundle"
        output = "output_active"
        repro_dir = joinpath(computed_dir, job_id, output, rfolder)
        mkpath(repro_dir)

        fv = Fields.FieldVector(; x = ones(space), y = ones(space))

        # Test skipped case
        (data_file_computed, computed_mses, dirs, how) =
            export_reproducibility_results(
                fv,
                comms_ctx;
                job_id,
                save_dir = save_dir,
                computed_dir = computed_dir,
                reference_filename = "ref_prog_state.hdf5",
                computed_filename = "computed_prog_state.hdf5",
                name = "Y",
                n = 10,
                ref_counter_PR = 1,
                skip = true,
                repro_folder = rfolder,
            )
        @test how == :skipped
        @test isempty(dirs)

        # Test no comparable dirs
        (data_file_computed, computed_mses, dirs, how) =
            export_reproducibility_results(
                fv,
                comms_ctx;
                job_id,
                save_dir = save_dir,
                computed_dir = computed_dir,
                reference_filename = "ref_prog_state.hdf5",
                computed_filename = "computed_prog_state.hdf5",
                name = "Y",
                n = 10,
                ref_counter_PR = 1,
                skip = false,
                repro_folder = rfolder,
            )
        @test how == :no_comparable_dirs
        @test isempty(dirs)

        # Successful comparisons, legacy path configuration (no repro folder)
        commit_sha_01 = "sha_01"
        commit_sha_02 = "sha_02"
        commit_sha_03 = "sha_03"
        commit_sha_04 = "sha_04"
        commit_sha_05 = "sha_05"
        d01 = make_ref_file_counter(1, save_dir, commit_sha_01)
        d02 = make_ref_file_counter(2, save_dir, commit_sha_02)
        d03 = make_ref_file_counter(3, save_dir, commit_sha_03)
        d04 = make_ref_file_counter(3, save_dir, commit_sha_04)
        d05 = make_ref_file_counter(3, save_dir, commit_sha_05)

        put_data_file(
            joinpath(d01, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d02, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d03, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        put_data_file(
            joinpath(d04, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )
        fv.x .= 200
        fv.y .= 300
        put_data_file(
            joinpath(d05, job_id),
            fv,
            comms_ctx;
            filename = "ref_prog_state.hdf5",
        )

        @test isfile(joinpath(d01, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d02, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d03, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d04, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d05, job_id, "ref_prog_state.hdf5"))
        @test isfile(joinpath(d01, "ref_counter.jl"))
        @test isfile(joinpath(d02, "ref_counter.jl"))
        @test isfile(joinpath(d03, "ref_counter.jl"))
        @test isfile(joinpath(d04, "ref_counter.jl"))
        @test isfile(joinpath(d05, "ref_counter.jl"))

        (data_file_computed, computed_mses, dirs, how) =
            export_reproducibility_results(
                fv,
                comms_ctx;
                job_id,
                save_dir = save_dir,
                computed_dir = computed_dir,
                name = "Y",
                reference_filename = "ref_prog_state.hdf5",
                computed_filename = "computed_prog_state.hdf5",
                n = 10,
                ref_counter_PR = 3,
                skip = false,
                repro_folder = rfolder,
            )
        @test how == :successful_comparison
        @test dirs == [d05, d04, d03]
        repro_dir = joinpath(computed_dir, rfolder)
        @test isfile(joinpath(repro_dir, "computed_prog_state.hdf5"))
        @test isfile(joinpath(repro_dir, "computed_rms_$commit_sha_05.dat"))
        @test isfile(joinpath(repro_dir, "computed_rms_$commit_sha_04.dat"))
        @test isfile(joinpath(repro_dir, "computed_rms_$commit_sha_03.dat"))
    end
end

import ClimaAtmos as CA
@testset "Reproducibility infrastructure: metadata covers a model state" begin
    make_and_cd() do dir
        # The reproducibility job with the most prognostic variables: prognostic
        # EDMF with one-moment microphysics.
        config_file = joinpath(
            pkgdir(CA),
            "config",
            "model_configs",
            "prognostic_edmfx_trmm_column.yml",
        )
        simulation = Logging.with_logger(Logging.NullLogger()) do
            config = CA.AtmosConfig(config_file; job_id = "unit_test_metadata")
            CA.get_simulation(config)
        end
        dict = write_and_read_dict(joinpath(dir, "state"), simulation.integrator.u)
        variables = collect(keys(comparison_groups(keys(dict))))
        @test "u" in variables
        @test "f.sgsʲs.1.u₃" in variables
        @test filter(!in(keys(PHYSICAL_VAR_METADATA)), variables) == String[]
        @test all(k -> haskey(PHYSICAL_VAR_METADATA, k), keys(PHYSICAL_SCALE_FLOORS))
    end
end

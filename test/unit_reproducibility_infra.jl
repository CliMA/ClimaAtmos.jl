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
using ClimaCore: Spaces, Fields, Grids, InputOutput
using ClimaCore
using ClimaCore.CommonGrids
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

isdefined(@__MODULE__, :ReferenceStatistics) ||
    include(joinpath("..", "reproducibility_tests", "reference_statistics.jl"))
import .ReferenceStatistics as RS

@testset "Reference statistics" begin
    z_centers = [0.125, 0.375, 0.625, 0.875]
    state(ᶜspace, ᶠspace) = Fields.FieldVector(;
        c = (z -> (; ρ = 1 + z, e = -z)).(Fields.coordinate_field(ᶜspace).z),
        f = (z -> (; w = z)).(Fields.coordinate_field(ᶠspace).z),
    )

    grid = ExtrudedCubedSphereGrid(;
        z_elem = 4,
        z_min = 0,
        z_max = 1,
        radius = 10,
        h_elem = 4,
        n_quad_points = 3,
    )
    ᶜspace = Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellCenter())
    ᶠspace = Spaces.ExtrudedFiniteDifferenceSpace(grid, Grids.CellFace())
    Y = state(ᶜspace, ᶠspace)
    stats = RS.compute_statistics(Y)
    @test Set(keys(stats)) == Set(["c.ρ", "c.e", "f.w"])
    ρ = stats["c.ρ"]
    @test ρ["min"] ≈ 1.125 && ρ["max"] ≈ 1.875
    @test ρ["profile"] ≈ 1 .+ z_centers
    # The mean is volume weighted
    @test ρ["mean"] * sum(ones(ᶜspace)) ≈ sum(Y.c.ρ)
    @test length(stats["f.w"]["profile"]) == 5
    @test length(ρ["projections"]) == RS.N_PROJECTIONS
    # The projections are deterministic, and a change at one point moves them
    # beyond tolerance where the averages hide it
    @test RS.compute_statistics(Y)["c.ρ"]["projections"] == ρ["projections"]
    Y_one_point = copy(Y)
    parent(Y_one_point.c.ρ)[1] += 1e-3
    one_point_stats = RS.compute_statistics(Y_one_point)
    one_point = RS.compare_statistics(one_point_stats, stats)
    @test ("c.ρ", "projections") in Set((f.var, f.stat) for f in one_point)
    @test ("c.ρ", "mean") ∉ Set((f.var, f.stat) for f in one_point)
    # Projections are unweighted with unit-RMS smooth weights at every node:
    # a single-point change Δ gives RMS(Δp) == Δ/√N regardless of position or WJ.
    expected_proj_diff = 1e-3 / sqrt(length(parent(Y.c.ρ)))
    proj_diffs = one_point_stats["c.ρ"]["projections"] .- ρ["projections"]
    @test isapprox(
        sqrt(sum(abs2, proj_diffs) / RS.N_PROJECTIONS),
        expected_proj_diff;
        rtol = 1e-4,
    )

    # Smooth projection weights have no quantization-boundary jumps under
    # 1-ULP Float32 coordinate shifts (including adjacent midpoint heights).
    scales = (90.0, 180.0, 60000.0)
    c1 = RS.Geometry.LatLongZPoint(12.3456f0, -45.6789f0, 1234.5076904296875f0)
    c2 = RS.Geometry.LatLongZPoint(12.3456f0, -45.6789f0, 1234.5078125f0)
    @test all(
        abs(
            RS.projection_weight(c1, scales, k) -
            RS.projection_weight(c2, scales, k),
        ) < 1e-6 for k in 1:RS.N_PROJECTIONS
    )
    @test isapprox(
        sum(abs2(RS.projection_weight(c1, scales, k)) for k in 1:RS.N_PROJECTIONS) /
        RS.N_PROJECTIONS,
        1.0;
        atol = 1e-12,
    )

    # 2D horizontal surface space (e.g. SlabOceanTemperature Y.sfc on a sphere)
    sfc_2d = Spaces.horizontal_space(ᶜspace)
    Y_sfc_2d = Fields.FieldVector(;
        sfc = (p -> (; T = 300.0 + p.lat / 90)).(Fields.coordinate_field(sfc_2d)),
    )
    sfc_2d_stats = RS.compute_statistics(Y_sfc_2d)
    @test haskey(sfc_2d_stats["sfc.T"], "mean")
    @test !haskey(sfc_2d_stats["sfc.T"], "profile")
    @test length(sfc_2d_stats["sfc.T"]["projections"]) == RS.N_PROJECTIONS

    # 0D PointSpace (e.g. SlabOceanTemperature Y.sfc on a single column)
    sfc_pt = Spaces.PointSpace(
        ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded()),
        RS.Geometry.ZPoint(0.0),
    )
    Y_sfc_pt = Fields.FieldVector(;
        sfc = (p -> (; T = 295.0)).(Fields.coordinate_field(sfc_pt)),
    )
    sfc_pt_stats = RS.compute_statistics(Y_sfc_pt)
    @test sfc_pt_stats["sfc.T"]["mean"] ≈ 295.0
    @test !haskey(sfc_pt_stats["sfc.T"], "profile")
    @test !haskey(sfc_pt_stats["sfc.T"], "projections")

    mktempdir() do dir
        file = joinpath(dir, "stats.toml")
        RS.write_statistics(file, stats)
        reference = RS.read_statistics(file)
        @test isempty(RS.compare_statistics(stats, reference))
        @test isempty(RS.compare_statistics(reference, stats))

        within = deepcopy(reference)
        within["c.ρ"]["mean"] += 1e-8
        @test isempty(RS.compare_statistics(within, reference))

        changed = deepcopy(reference)
        changed["c.ρ"]["mean"] += 1e-3
        changed["c.ρ"]["profile"][2] += 1e-3
        delete!(changed, "f.w")
        failures = RS.compare_statistics(changed, reference)
        @test Set((f.var, f.stat, f.at) for f in failures) ==
              Set([("c.ρ", "mean", ""), ("c.ρ", "profile", "[2]"), ("f.w", "", "")])
        mean_fail = only(filter(f -> f.var == "c.ρ" && f.stat == "mean", failures))
        @test mean_fail.ref == reference["c.ρ"]["mean"]
        @test mean_fail.computed == changed["c.ρ"]["mean"]

        # Added or removed statistic keys fail in both comparison directions
        without_proj = deepcopy(reference)
        delete!(without_proj["c.ρ"], "projections")
        missing_in_comp = RS.compare_statistics(without_proj, reference)
        @test Set((f.var, f.stat, f.at) for f in missing_in_comp) ==
              Set([("c.ρ", "projections", "")])
        added_in_comp = RS.compare_statistics(reference, without_proj)
        @test Set((f.var, f.stat, f.at) for f in added_in_comp) ==
              Set([("c.ρ", "projections", "")])

        with_extra_scalar = deepcopy(reference)
        with_extra_scalar["c.ρ"]["extra"] = 1.5
        extra_fail = only(RS.compare_statistics(with_extra_scalar, reference))
        @test (extra_fail.var, extra_fail.stat) == ("c.ρ", "extra")
        @test isnan(extra_fail.ref) && extra_fail.computed == 1.5
        removed_fail = only(RS.compare_statistics(reference, with_extra_scalar))
        @test (removed_fail.var, removed_fail.stat) == ("c.ρ", "extra")
        @test removed_fail.ref == 1.5 && isnan(removed_fail.computed)

        # NaN and Inf values fail tolerance instead of matching
        nan_stats = Dict("c.ρ" => Dict("mean_abs" => 1.0, "mean" => NaN))
        @test !isempty(RS.compare_statistics(nan_stats, nan_stats))
        inf_ref = Dict("c.ρ" => Dict("mean_abs" => 1.0, "mean" => Inf))
        finite_comp = Dict("c.ρ" => Dict("mean_abs" => 1.0, "mean" => 1.0))
        @test !isempty(RS.compare_statistics(finite_comp, inf_ref))
        @test !isempty(RS.compare_statistics(inf_ref, finite_comp))
        @test !isempty(RS.compare_statistics(inf_ref, inf_ref))

        # Sparse fields where max >> mean_abs tolerate Float32 rounding in max
        sparse_ref = Dict("c.q" => Dict("mean_abs" => 1e-4, "max" => 1.0))
        sparse_ulp =
            Dict("c.q" => Dict("mean_abs" => 1e-4, "max" => 1.0 + Float64(eps(Float32))))
        @test isempty(RS.compare_statistics(sparse_ulp, sparse_ref))
        sparse_big = Dict("c.q" => Dict("mean_abs" => 1e-4, "max" => 1.0 + 1e-3))
        @test length(RS.compare_statistics(sparse_big, sparse_ref)) == 1
    end

    # A column's profile is its full state, so projections are omitted
    col_grid = ColumnGrid(; z_elem = 4, z_min = 0, z_max = 1)
    ᶜcol = Spaces.FiniteDifferenceSpace(col_grid, Grids.CellCenter())
    ᶠcol = Spaces.FiniteDifferenceSpace(col_grid, Grids.CellFace())
    col_stats = RS.compute_statistics(state(ᶜcol, ᶠcol))
    @test col_stats["c.ρ"]["profile"] ≈ 1 .+ z_centers
    @test !haskey(col_stats["c.ρ"], "projections")

    # Multi-column spaces include vertical profiles and omit coordinate projections
    mcol_grid = MultiColumnGrid(;
        points = fill(RS.Geometry.LatLongPoint(0.0, 0.0), 3),
        z_elem = 4,
        z_min = 0,
        z_max = 1,
    )
    ᶜmcol = Spaces.MultiColumnFiniteDifferenceSpace(mcol_grid, Grids.CellCenter())
    ᶠmcol = Spaces.MultiColumnFiniteDifferenceSpace(mcol_grid, Grids.CellFace())
    mcol_stats = RS.compute_statistics(state(ᶜmcol, ᶠmcol))
    @test mcol_stats["c.ρ"]["profile"] ≈ 1 .+ z_centers
    @test length(mcol_stats["f.w"]["profile"]) == 5
    @test !haskey(mcol_stats["c.ρ"], "projections")

    # Baseline commit lookup on reproducibility-references branch
    mktempdir() do repo
        git(args...) = run(Cmd(`git -C $repo $args`))
        git_out(args...) = readchomp(`git -C $repo $args`)
        git("init", "-q", "-b", "main")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.com")
        git("commit", "-q", "--allow-empty", "-m", "main 1")
        m1 = git_out("rev-parse", "HEAD")
        git("commit", "-q", "--allow-empty", "-m", "main 2")
        m2 = git_out("rev-parse", "HEAD")

        git("checkout", "-q", "--orphan", "reproducibility-references")
        git("commit", "-q", "--allow-empty", "-m", "Update refs (#1)\n\nMain-Commit: $m1")
        r1 = git_out("rev-parse", "HEAD")
        RS.write_statistics(joinpath(repo, "test_job.toml"), stats)
        git("add", "test_job.toml")
        git("commit", "-q", "-m", "Update refs (#2)\n\nMain-Commit: $m2")
        r2 = git_out("rev-parse", "HEAD")
        git("checkout", "-q", "main")

        @test RS.find_baseline(
            repo;
            base_ref = m1,
            ref_branch = "reproducibility-references",
        ) == (; commit = r1, main_commit = m1)
        @test RS.find_baseline(
            repo;
            base_ref = m2,
            ref_branch = "reproducibility-references",
        ) == (; commit = r2, main_commit = m2)
        @test isnothing(
            RS.find_baseline(
                repo;
                base_ref = m2,
                ref_branch = "nonexistent-branch",
            ),
        )

        # Drift check reports failures against the merge-base baseline
        drifted = deepcopy(stats)
        drifted["c.ρ"]["profile"][2] += 1e-3
        failures = Logging.with_logger(Logging.NullLogger()) do
            RS.check_job_statistics(
                drifted;
                job_id = "test_job",
                repo_dir = repo,
                ref_branch = "reproducibility-references",
                base_ref = "main",
                annotate = false,
            )
        end
        @test Set((f.var, f.stat, f.at) for f in failures) ==
              Set([("c.ρ", "profile", "[2]")])

        # Missing base_ref or missing baseline warns instead of silently no-oping
        @test isnothing(
            @test_logs (:warn, r"failed to resolve merge-base") RS.check_job_statistics(
                stats;
                job_id = "test_job",
                repo_dir = repo,
                ref_branch = "reproducibility-references",
                base_ref = "nonexistent-base",
                annotate = false,
            )
        )
        @test isnothing(
            @test_logs (:warn, r"no baseline") RS.check_job_statistics(
                stats;
                job_id = "test_job",
                repo_dir = repo,
                ref_branch = "nonexistent-branch",
                base_ref = "main",
                annotate = false,
            )
        )

        # Stale baseline (behind merge-base) warns and notes staleness in markdown
        git("commit", "-q", "--allow-empty", "-m", "main 3")
        m3 = git_out("rev-parse", "HEAD")
        @test isempty(
            @test_logs (:warn, r"is stale") (:info, r"match baseline") RS.check_job_statistics(
                stats;
                job_id = "test_job",
                repo_dir = repo,
                ref_branch = "reproducibility-references",
                base_ref = "main",
                annotate = false,
            )
        )
        stale_md = RS.format_job_markdown(
            "test_job",
            (; commit = r2, main_commit = m2),
            failures;
            merge_base = m3,
        )
        @test occursin("stale:", stale_md)
        @test occursin(m2[1:10], stale_md)
        @test occursin(m3[1:10], stale_md)

        # Row cap limits annotation table size and notes remaining rows
        many = [
            (;
                var = "c.v$i",
                stat = "mean",
                at = "",
                ref = 1.0,
                computed = 1.0 + i * 1e-3,
                diff = i * 1e-3,
                tol = 1e-5,
            ) for i in 1:5
        ]
        capped_md = RS.format_job_markdown(
            "test_job",
            (; commit = r2, main_commit = m2),
            many;
            max_rows = 2,
        )
        @test occursin("c.v5", capped_md) && occursin("c.v4", capped_md)
        @test !occursin("c.v1", capped_md)
        @test occursin("3 more (5 total)", capped_md)
    end
end

isdefined(@__MODULE__, :PublishReferenceStatistics) ||
    include(joinpath("..", "reproducibility_tests", "publish_reference_statistics.jl"))
import .PublishReferenceStatistics as PRef

@testset "Publish references" begin
    # valid_build_jobs filters build state, UPSTREAM_PACKAGES, retried, and non-passed jobs
    good_build = Dict(
        "state" => "passed",
        "env" => Dict("UPSTREAM_PACKAGES" => ""),
        "jobs" => [
            Dict("id" => "j1", "type" => "script", "state" => "passed", "retried" => false),
            Dict("id" => "j2", "type" => "script", "state" => "failed", "retried" => true),
            Dict(
                "id" => "j3",
                "type" => "script",
                "state" => "soft_failed",
                "retried" => false,
            ),
            Dict("id" => "j4", "type" => "waiter", "state" => "passed"),
        ],
    )
    @test PRef.valid_build_jobs(good_build) == Set(["j1"])
    @test isnothing(PRef.valid_build_jobs(merge(good_build, Dict("state" => "failed"))))
    @test isnothing(
        PRef.valid_build_jobs(
            merge(good_build, Dict("env" => Dict("UPSTREAM_PACKAGES" => "ClimaCore"))),
        ),
    )

    # artifact_job_id requires matching `<job>/output_active/<job>.toml`
    @test PRef.artifact_job_id("sphere_job/output_active/sphere_job.toml") == "sphere_job"
    @test isnothing(PRef.artifact_job_id("sphere_job/output_active/other.toml"))
    @test isnothing(PRef.artifact_job_id("a/b/output_active/b.toml"))
    @test isnothing(PRef.artifact_job_id("sphere_job/output_active/sphere_job.hdf5"))

    # select_and_download checks tree match, artifacts, and propagates API errors
    mktempdir() do dl_dir
        builds = Dict(
            1 => Dict(
                "number" => 1,
                "commit" => "wrong_commit",
                "state" => "passed",
                "env" => Dict(),
                "jobs" => [Dict("id" => "j1", "type" => "script", "state" => "passed")],
            ),
            2 => Dict(
                "number" => 2,
                "commit" => "good_commit",
                "state" => "passed",
                "env" => Dict(),
                "jobs" => [Dict("id" => "j2", "type" => "script", "state" => "passed")],
            ),
            3 => Dict(
                "number" => 3,
                "commit" => "good_commit",
                "state" => "passed",
                "env" => Dict(),
                "jobs" => [Dict("id" => "j3", "type" => "script", "state" => "passed")],
            ),
        )
        artifacts = Dict(
            2 => Any[],
            3 => Any[
                Dict(
                "job_id" => "j3",
                "path" => "job_a/output_active/job_a.toml",
                "download_url" => "https://example.test/job_a.toml",
            ),
            ],
        )
        function stub_bk_get(url)
            m = match(r"/builds/(\d+)/artifacts\?.*page=(\d+)", url)
            if !isnothing(m)
                bnum = parse(Int, m.captures[1])
                page = parse(Int, m.captures[2])
                return page == 1 ? artifacts[bnum] : Any[]
            end
            m2 = match(r"/builds/(\d+)$", url)
            return builds[parse(Int, m2.captures[1])]
        end
        trees = Dict("wrong_commit" => "t_wrong", "good_commit" => "t_main")
        stub_dl(url, dest) = write(dest, "val = 1\n")

        picked = PRef.select_and_download(
            [1, 2, 3],
            "t_main",
            dl_dir;
            bk_get = stub_bk_get,
            tree_for_commit = c -> get(trees, c, nothing),
            download = stub_dl,
        )
        @test picked["number"] == 3
        @test isfile(joinpath(dl_dir, "job_a.toml"))

        # Download error propagates instead of silently returning nothing
        @test_throws ErrorException PRef.select_and_download(
            [3],
            "t_main",
            dl_dir;
            bk_get = stub_bk_get,
            tree_for_commit = c -> get(trees, c, nothing),
            download = (url, dest) -> error("API 502"),
        )
    end

    # End-to-end publish_references against a local bare origin repository
    mktempdir() do tmp
        origin = joinpath(tmp, "origin.git")
        repo = joinpath(tmp, "repo")
        run(`git init -q --bare -b main $origin`)
        run(`git clone -q $origin $repo`)
        git(args...) = run(`git -C $repo $args`)
        git_out(args...) = readchomp(`git -C $repo $args`)
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.com")

        write(joinpath(repo, "src.jl"), "x = 1\n")
        git("add", "src.jl")
        git("commit", "-q", "-m", "commit 1")
        git("push", "-q", "origin", "main")
        m1 = git_out("rev-parse", "HEAD")

        build_db = Dict{Int, Dict{String, Any}}()
        art_db = Dict{Int, Vector{Any}}()
        file_db = Dict{String, String}()
        commit_builds = Dict{String, Vector{Any}}()

        function add_build(bnum, commit, files::Dict{String, String})
            build_db[bnum] = Dict(
                "number" => bnum,
                "commit" => commit,
                "state" => "passed",
                "env" => Dict(),
                "jobs" =>
                    [Dict("id" => "j$bnum", "type" => "script", "state" => "passed")],
            )
            art_db[bnum] = [
                Dict(
                    "job_id" => "j$bnum",
                    "path" => "$(job)/output_active/$(job).toml",
                    "download_url" => "mock://$(bnum)/$(job)",
                ) for job in keys(files)
            ]
            for (job, content) in files
                file_db["mock://$(bnum)/$(job)"] = content
            end
            push!(get!(commit_builds, commit, Any[]), Dict("number" => bnum))
        end

        function bk_get(url)
            m_art = match(r"/builds/(\d+)/artifacts\?.*page=(\d+)", url)
            if !isnothing(m_art)
                bnum = parse(Int, m_art.captures[1])
                page = parse(Int, m_art.captures[2])
                return page == 1 ? get(art_db, bnum, Any[]) : Any[]
            end
            m_build = match(r"/builds/(\d+)$", url)
            if !isnothing(m_build)
                return build_db[parse(Int, m_build.captures[1])]
            end
            m_commit = match(r"commit=([0-9a-f]+)", url)
            if !isnothing(m_commit)
                return get(commit_builds, m_commit.captures[1], Any[])
            end
            return Any[]
        end
        gh_get(path) = Any[]
        dl(url, dest) = write(dest, file_db[url])
        base_env(sha; extra...) = merge(
            Dict(
                "GITHUB_REF" => "refs/heads/main",
                "GITHUB_SHA" => sha,
                "GITHUB_REPOSITORY" => "CliMA/ClimaAtmos.jl",
                "GITHUB_EVENT_NAME" => "push",
            ),
            Dict(String(k) => String(v) for (k, v) in extra),
        )

        # 1. Initial orphan publish
        add_build(101, m1, Dict("job_a" => "v = 1\n", "job_b" => "v = 2\n"))
        res1 = PRef.publish_references(;
            env = base_env(m1),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )
        @test res1.status == :published
        git(
            "fetch",
            "-q",
            "origin",
            "reproducibility-references:refs/remotes/origin/reproducibility-references",
        )
        @test git_out("show", "origin/reproducibility-references:job_a.toml") == "v = 1"
        @test occursin(
            "Main-Commit: $m1",
            git_out("log", "-1", "origin/reproducibility-references"),
        )
        @test occursin(
            "Reference-Build: 101",
            git_out("log", "-1", "origin/reproducibility-references"),
        )

        # Re-running on same main_sha with identical TOMLs is a no-op
        res_dup = PRef.publish_references(;
            env = base_env(m1),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )
        @test res_dup.status == :up_to_date

        # 2. Newer commit with identical TOMLs advances Main-Commit watermark via empty commit
        write(joinpath(repo, "src.jl"), "x = 2\n")
        git("add", "src.jl")
        git("commit", "-q", "-m", "commit 2")
        git("push", "-q", "origin", "main")
        m2 = git_out("rev-parse", "HEAD")
        add_build(102, m2, Dict("job_a" => "v = 1\n", "job_b" => "v = 2\n"))
        res2 = PRef.publish_references(;
            env = base_env(m2),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )
        @test res2.status == :unchanged
        git(
            "fetch",
            "-q",
            "origin",
            "reproducibility-references:refs/remotes/origin/reproducibility-references",
        )
        @test occursin(
            "Main-Commit: $m2",
            git_out("log", "-1", "origin/reproducibility-references"),
        )

        # 3. Out-of-order older main_sha skips on push and errors on workflow_dispatch
        res_old = PRef.publish_references(;
            env = base_env(m1),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )
        @test res_old.status == :skipped_older
        @test_throws ErrorException PRef.publish_references(;
            env = base_env(m1; GITHUB_EVENT_NAME = "workflow_dispatch"),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )

        # 4. Docs-only commit with no Buildkite build carries forward watermark
        write(joinpath(repo, "README.md"), "docs\n")
        git("add", "README.md")
        git("commit", "-q", "-m", "docs only")
        git("push", "-q", "origin", "main")
        m3 = git_out("rev-parse", "HEAD")
        res3 = PRef.publish_references(;
            env = base_env(m3),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )
        @test res3.status == :carried_forward
        git(
            "fetch",
            "-q",
            "origin",
            "reproducibility-references:refs/remotes/origin/reproducibility-references",
        )
        @test occursin(
            "Main-Commit: $m3",
            git_out("log", "-1", "origin/reproducibility-references"),
        )
        @test !occursin(
            "Reference-Build:",
            git_out("log", "-1", "origin/reproducibility-references"),
        )

        # 5. Code commit with no build errors; missing baseline errors unless allow_dropped_baselines=true
        write(joinpath(repo, "src.jl"), "x = 3\n")
        git("add", "src.jl")
        git("commit", "-q", "-m", "commit 4")
        git("push", "-q", "origin", "main")
        m4 = git_out("rev-parse", "HEAD")
        @test_throws ErrorException PRef.publish_references(;
            env = base_env(m4),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )

        # Add a newer commit m5 on main so we also test INPUT_MAIN_SHA recovery for m4
        write(joinpath(repo, "src.jl"), "x = 4\n")
        git("add", "src.jl")
        git("commit", "-q", "-m", "commit 5")
        git("push", "-q", "origin", "main")
        m5 = git_out("rev-parse", "HEAD")

        add_build(104, m4, Dict("job_a" => "v = 9\n")) # drops job_b
        @test_throws ErrorException PRef.publish_references(;
            env = base_env(m5; INPUT_MAIN_SHA = m4, INPUT_BUILD_NUMBER = "104"),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )
        res4 = PRef.publish_references(;
            env = base_env(
                m5;
                INPUT_MAIN_SHA = m4,
                INPUT_BUILD_NUMBER = "104",
                INPUT_ALLOW_DROPPED_BASELINES = "true",
            ),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )
        @test res4.status == :published
        git(
            "fetch",
            "-q",
            "origin",
            "reproducibility-references:refs/remotes/origin/reproducibility-references",
        )
        @test git_out("show", "origin/reproducibility-references:job_a.toml") == "v = 9"
        @test !PRef.git_success(
            repo,
            "cat-file",
            "-e",
            "origin/reproducibility-references:job_b.toml",
        )
        @test occursin(
            "Main-Commit: $m4",
            git_out("log", "-1", "origin/reproducibility-references"),
        )
    end
end

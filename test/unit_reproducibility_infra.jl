#=
julia --project=.buildkite
using Revise; include("test/unit_reproducibility_infra.jl")
=#
using Test
import Logging
import ClimaComms
import ClimaCore: Fields, Grids, Spaces
using ClimaCore.CommonGrids

isdefined(@__MODULE__, :ReferenceStatistics) ||
    include(joinpath("..", "reproducibility_tests", "reference_statistics.jl"))
import .ReferenceStatistics as RS

isdefined(@__MODULE__, :CheckReferenceStatistics) ||
    include(joinpath("..", "reproducibility_tests", "check_reference_statistics.jl"))
import .CheckReferenceStatistics as CRS

isdefined(@__MODULE__, :PublishReferenceStatistics) ||
    include(joinpath("..", "reproducibility_tests", "publish_reference_statistics.jl"))
import .PublishReferenceStatistics as PRef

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

    # Update-References trailer parsing
    @test RS.parse_update_references("Summary\n\nUpdate-References: Fix microphysics\n") ==
          "Fix microphysics"
    @test RS.parse_update_references("  update-references:   adjusted limiter  ") ==
          "adjusted limiter"
    @test isnothing(RS.parse_update_references("Update-References:   \n"))
    @test isnothing(
        RS.parse_update_references("Mentions `Update-References: foo` inline"),
    )
    @test isnothing(RS.parse_update_references(nothing))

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
        @test RS.baseline_job_ids(repo, r2) == ["test_job"]

        # Stale baseline markdown notes commit behind merge-base
        git("commit", "-q", "--allow-empty", "-m", "main 3")
        m3 = git_out("rev-parse", "HEAD")
        drifted = deepcopy(stats)
        drifted["c.ρ"]["profile"][2] += 1e-3
        failures = RS.compare_statistics(drifted, stats)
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

@testset "Check reference statistics gate" begin
    mktempdir() do tmp
        repo = joinpath(tmp, "repo")
        mkpath(repo)
        git(args...) = run(`git -C $repo $args`)
        git_out(args...) = readchomp(`git -C $repo $args`)
        git("init", "-q", "-b", "main")
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.com")
        git("commit", "-q", "--allow-empty", "-m", "main 1")
        m1 = git_out("rev-parse", "HEAD")

        base_stats = Dict("c.ρ" => Dict("mean" => 1.0, "mean_abs" => 1.0))
        git("checkout", "-q", "--orphan", "reproducibility-references")
        RS.write_statistics(joinpath(repo, "job_a.toml"), base_stats)
        RS.write_statistics(joinpath(repo, "job_b.toml"), base_stats)
        git("add", ".")
        git("commit", "-q", "-m", "Update refs (#1)\n\nMain-Commit: $m1")
        git("checkout", "-q", "main")

        # collect_computed_tomls only matches `<job>/output_active/<job>.toml`
        dl = joinpath(tmp, "dl")
        RS.write_statistics(
            joinpath(dl, "job_a", "output_active", "job_a.toml"),
            base_stats,
        )
        RS.write_statistics(
            joinpath(dl, "job_b", "output_active", "job_b.toml"),
            base_stats,
        )
        RS.write_statistics(
            joinpath(dl, "job_a", "output_active", "other.toml"),
            base_stats,
        )
        computed = CRS.collect_computed_tomls(dl)
        @test Set(keys(computed)) == Set(["job_a", "job_b"])

        # Matching build passes without fetching PR body or uploading block
        res_ok = Logging.with_logger(Logging.NullLogger()) do
            CRS.check_all_jobs(
                computed;
                repo_dir = repo,
                ref_branch = "reproducibility-references",
                base_ref = "main",
            )
        end
        @test res_ok.status == :passed
        @test CRS.gate!(
            res_ok;
            repo_dir = repo,
            fetch_body = _ -> error("should not fetch on pass"),
            write_annotation = (b; style = "") -> error("should not annotate on pass"),
            upload_block = _ -> error("should not block on pass"),
        ).action == :pass

        # Missing baseline or empty computed artifacts fails loudly (no silent gate bypass)
        @test_throws ErrorException CRS.check_all_jobs(
            computed;
            repo_dir = repo,
            ref_branch = "nonexistent-branch",
            base_ref = "main",
        )
        @test_throws ErrorException CRS.check_all_jobs(
            Dict{String, String}();
            repo_dir = repo,
            ref_branch = "reproducibility-references",
            base_ref = "main",
        )

        # Drifted + missing job + new job detected
        drifted_stats = Dict("c.ρ" => Dict("mean" => 1.1, "mean_abs" => 1.0))
        dl_drift = joinpath(tmp, "dl_drift")
        RS.write_statistics(
            joinpath(dl_drift, "job_a", "output_active", "job_a.toml"),
            drifted_stats,
        )
        RS.write_statistics(
            joinpath(dl_drift, "job_new", "output_active", "job_new.toml"),
            base_stats,
        )
        res_drift = Logging.with_logger(Logging.NullLogger()) do
            CRS.check_all_jobs(
                CRS.collect_computed_tomls(dl_drift);
                repo_dir = repo,
                ref_branch = "reproducibility-references",
                base_ref = "main",
            )
        end
        @test res_drift.status == :drifted
        @test [j for (j, _) in res_drift.drifted] == ["job_a"]
        @test res_drift.missing_jobs == ["job_b"]
        @test res_drift.new_jobs == ["job_new"]

        # Unblessed drift uploads a Buildkite block step and warning annotation
        annotations = Tuple{String, String}[]
        blocks = String[]
        g_blocked = Logging.with_logger(Logging.NullLogger()) do
            CRS.gate!(
                res_drift;
                env = Dict("BUILDKITE_PULL_REQUEST" => "42"),
                repo_dir = repo,
                fetch_body = _ -> "No trailer here",
                fetch_meta_reason = () -> nothing,
                write_annotation = (b; style = "warning") ->
                    push!(annotations, (style, b)),
                upload_block = y -> push!(blocks, y),
            )
        end
        @test g_blocked.action == :blocked
        @test length(blocks) == 1 && occursin("update-references-reason", blocks[1])
        @test length(annotations) == 1 && annotations[1][1] == "warning"
        @test occursin("job_b", annotations[1][2]) && occursin("job_a", annotations[1][2])

        # Retrying after unblock reads Buildkite metadata and does not re-upload a block step
        empty!(annotations)
        empty!(blocks)
        g_meta = Logging.with_logger(Logging.NullLogger()) do
            CRS.gate!(
                res_drift;
                env = Dict("BUILDKITE_PULL_REQUEST" => "42"),
                repo_dir = repo,
                fetch_body = _ -> "No trailer here",
                fetch_meta_reason = () -> "Approved via unblock",
                write_annotation = (b; style = "warning") ->
                    push!(annotations, (style, b)),
                upload_block = y -> push!(blocks, y),
            )
        end
        @test g_meta == (; action = :accepted, reason = "Approved via unblock")
        @test isempty(blocks)

        # Blessed drift (`Update-References: <reason>`) passes with info annotation and no block
        empty!(annotations)
        empty!(blocks)
        g_accepted = Logging.with_logger(Logging.NullLogger()) do
            CRS.gate!(
                res_drift;
                env = Dict("BUILDKITE_PULL_REQUEST" => "42"),
                repo_dir = repo,
                fetch_body = _ -> "Fixes bug.\n\nUpdate-References: Fix flux limiter\n",
                fetch_meta_reason = () -> nothing,
                write_annotation = (b; style = "warning") ->
                    push!(annotations, (style, b)),
                upload_block = y -> push!(blocks, y),
            )
        end
        @test g_accepted == (; action = :accepted, reason = "Fix flux limiter")
        @test isempty(blocks)
        @test length(annotations) == 1 && annotations[1][1] == "info"
        @test occursin("Fix flux limiter", annotations[1][2])
    end
end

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
                "state" => "failed",
                "soft_failed" => true,
                "retried" => false,
            ),
            Dict("id" => "j4", "type" => "waiter", "state" => "passed"),
        ],
    )
    @test PRef.valid_build_jobs(good_build) == Set(["j1"])
    @test PRef.valid_build_jobs(good_build; allow_soft_failed = true) == Set(["j1", "j3"])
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

    # select_and_download checks tree match, artifacts (incl. soft-failed numerics), and propagates errors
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
                "jobs" => [
                    Dict("id" => "j3", "type" => "script", "state" => "passed"),
                    Dict(
                        "id" => "j_num",
                        "type" => "script",
                        "state" => "failed",
                        "soft_failed" => true,
                    ),
                ],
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
                Dict(
                    "job_id" => "j_num",
                    "path" => "numerics_suite/output_active/numerics_metrics.json",
                    "download_url" => "https://example.test/numerics_metrics.json",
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
        stub_dl(url, dest) =
            write(dest, endswith(url, ".json") ? "{\"commit\":\"c\"}" : "val = 1\n")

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
        @test isfile(joinpath(dl_dir, "numerics_metrics.json"))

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
        pr_db = Dict{String, Vector{Any}}()

        function add_build(
            bnum,
            commit,
            files::Dict{String, String};
            numerics = nothing,
            meta_data = Dict{String, Any}(),
        )
            jobs = Any[Dict("id" => "j$bnum", "type" => "script", "state" => "passed")]
            arts = Any[
                Dict(
                    "job_id" => "j$bnum",
                    "path" => "$(job)/output_active/$(job).toml",
                    "download_url" => "mock://$(bnum)/$(job)",
                ) for job in keys(files)
            ]
            for (job, content) in files
                file_db["mock://$(bnum)/$(job)"] = content
            end
            if !isnothing(numerics)
                push!(
                    jobs,
                    Dict(
                        "id" => "jnum$bnum",
                        "type" => "script",
                        "state" => "failed",
                        "soft_failed" => true,
                    ),
                )
                push!(
                    arts,
                    Dict(
                        "job_id" => "jnum$bnum",
                        "path" => PRef.NUMERICS_ARTIFACT_PATH,
                        "download_url" => "mock://$(bnum)/numerics",
                    ),
                )
                file_db["mock://$(bnum)/numerics"] = numerics
            end
            build_db[bnum] = Dict(
                "number" => bnum,
                "commit" => commit,
                "state" => "passed",
                "env" => Dict(),
                "meta_data" => meta_data,
                "jobs" => jobs,
            )
            art_db[bnum] = arts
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
        function gh_get(path)
            m = match(r"/commits/([0-9a-f]+)/pulls$", path)
            return isnothing(m) ? Any[] : get(pr_db, m.captures[1], Any[])
        end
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

        # 1. Initial orphan publish (with numerics_metrics.json and PR Update-References reason)
        add_build(
            101,
            m1,
            Dict("job_a" => "v = 1\n", "job_b" => "v = 2\n");
            numerics = "{\"commit\":\"$m1\"}",
        )
        pr_db[m1] = Any[
            Dict(
            "number" => 10,
            "title" => "Initial physics change",
            "body" => "Details.\n\nUpdate-References: New convection scheme\n",
            "base" => Dict("ref" => "main"),
            "merged_at" => "2026-12-22T00:00:00Z",
        ),
        ]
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
        git(
            "fetch",
            "-q",
            "origin",
            "numerics-baselines:refs/remotes/origin/numerics-baselines",
        )
        @test git_out("show", "origin/reproducibility-references:job_a.toml") == "v = 1"
        @test !PRef.git_success(
            repo,
            "cat-file",
            "-e",
            "origin/reproducibility-references:numerics_metrics.json",
        )
        @test git_out("show", "origin/numerics-baselines:numerics_metrics.json") ==
              "{\"commit\":\"$m1\"}"
        log1 = git_out("log", "-1", "origin/reproducibility-references")
        @test occursin("Main-Commit: $m1", log1)
        @test occursin("Reference-Build: 101", log1)
        @test occursin("Reason: New convection scheme", log1)

        # Re-running on same main_sha with identical TOMLs is a no-op
        res_dup = PRef.publish_references(;
            env = base_env(m1),
            repo_dir = repo,
            bk_get,
            gh_get,
            download = dl,
        )
        @test res_dup.status == :up_to_date

        # 2. Newer commit with identical TOMLs but new numerics_metrics.json:
        #    reproducibility-references records `:unchanged` watermark while
        #    numerics-baselines updates to m2
        write(joinpath(repo, "src.jl"), "x = 2\n")
        git("add", "src.jl")
        git("commit", "-q", "-m", "commit 2")
        git("push", "-q", "origin", "main")
        m2 = git_out("rev-parse", "HEAD")
        add_build(
            102,
            m2,
            Dict("job_a" => "v = 1\n", "job_b" => "v = 2\n");
            numerics = "{\"commit\":\"$m2\"}",
            meta_data = Dict("update-references-reason" => "Reviewed via unblock"),
        )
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
        git(
            "fetch",
            "-q",
            "origin",
            "numerics-baselines:refs/remotes/origin/numerics-baselines",
        )
        log2 = git_out("log", "-1", "origin/reproducibility-references")
        @test occursin("Record unchanged reference statistics", log2)
        @test occursin("Main-Commit: $m2", log2)
        @test occursin("Reason: Reviewed via unblock", log2)
        @test git_out("show", "origin/numerics-baselines:numerics_metrics.json") ==
              "{\"commit\":\"$m2\"}"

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

@testset "Merge-queue skip (.buildkite/should_skip_merge_queue.sh)" begin
    script = abspath(joinpath(@__DIR__, "..", ".buildkite", "should_skip_merge_queue.sh"))
    mktempdir() do tmp
        origin = joinpath(tmp, "origin.git")
        repo = joinpath(tmp, "repo")
        run(`git init -q --bare -b main $origin`)
        run(`git clone -q $origin $repo`)
        git(args...) = run(`git -C $repo $args`)
        git_out(args...) = readchomp(`git -C $repo $args`)
        git("config", "user.name", "Test")
        git("config", "user.email", "test@example.com")

        write(joinpath(repo, "a.jl"), "a = 1\n")
        git("add", "a.jl")
        git("commit", "-q", "-m", "main 1")
        git("push", "-q", "origin", "main")
        m1 = git_out("rev-parse", "HEAD")

        # Create PR #77 head matching the merge-queue tree
        git("checkout", "-q", "-b", "pr-77")
        write(joinpath(repo, "a.jl"), "a = 2\n")
        git("add", "a.jl")
        git("commit", "-q", "-m", "pr 77")
        pr_head = git_out("rev-parse", "HEAD")
        git("push", "-q", "origin", "HEAD:refs/pull/77/head")

        function run_skip(branch, status_json)
            env = copy(ENV)
            env["BUILDKITE_BRANCH"] = branch
            env["BUILDKITE_PIPELINE_SLUG"] = "climaatmos-ci"
            env["SKIP_CI_STATUS_JSON"] = status_json
            return success(setenv(Cmd(`$script`; dir = repo), env))
        end

        ok_status = """{"statuses":[{"context":"buildkite/climaatmos-ci","state":"success"}]}"""
        pending_status = """{"statuses":[{"context":"buildkite/climaatmos-ci","state":"pending"}]}"""
        mq_branch = "gh-readonly-queue/main/pr-77-$m1"

        @test run_skip(mq_branch, ok_status)
        @test !run_skip(mq_branch, pending_status)
        @test !run_skip("pr-77", ok_status)
        # Stacked merge-queue base_sha (not on origin/main) must not skip
        @test !run_skip("gh-readonly-queue/main/pr-77-$pr_head", ok_status)

        # Stale tree (HEAD differs from refs/pull/77/head) must not skip
        write(joinpath(repo, "a.jl"), "a = 3\n")
        git("add", "a.jl")
        git("commit", "-q", "-m", "diverged merge commit")
        @test !run_skip(mq_branch, ok_status)
    end
end

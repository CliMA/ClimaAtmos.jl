# Normalize per-step LCOV `.info` tracefiles in `coverage/` to repo-relative
# `src/` paths, stage a tarball for `main` baseline publishing on merge, and
# upload to Codecov (which merges multiple `.info` files server-side).
#
# Usage:
#   julia --color=yes --project=.buildkite .buildkite/upload_coverage.jl
#   julia --color=yes --project=.buildkite .buildkite/upload_coverage.jl --publish-main

import Dates
import Downloads
import SHA

include(joinpath(@__DIR__, "..", "reproducibility_tests", "reproducibility_utils.jl"))

const CODECOV_CLI_URL = "https://cli.codecov.io/latest/linux/codecov"
const CODECOV_SHA_URL = "https://cli.codecov.io/latest/linux/codecov.SHA256SUM"
const STAGING_TTL_DAYS = 14

staging_root() = joinpath(
    get(ENV, "BUILDKITE_BUILD_PATH", dirname(STAGING_ROOT)),
    "climaatmos-coverage-staging",
)

function find_info_files(root::AbstractString)
    files = String[]
    isdir(root) || return files
    for (dir, _, names) in walkdir(root)
        for name in names
            endswith(name, ".info") || continue
            path = joinpath(dir, name)
            if filesize(path) > 0
                push!(files, path)
            else
                rm(path; force = true)
            end
        end
    end
    return sort!(files)
end

function normalize_sf_path(path::AbstractString)
    idx = findlast("/src/", path)
    return isnothing(idx) ? path : path[(first(idx) + 1):end]
end

function normalize_lcov_paths!(info_files::AbstractVector{<:AbstractString})
    for path in info_files
        lines = readlines(path)
        changed = false
        for i in eachindex(lines)
            line = lines[i]
            if startswith(line, "SF:")
                raw = line[4:end]
                rel = normalize_sf_path(raw)
                if rel != raw
                    lines[i] = "SF:" * rel
                    changed = true
                end
            end
        end
        if changed
            write(path, join(lines, '\n') * '\n')
        end
    end
    return nothing
end

function verify_sha256(file_path::AbstractString, sha_file::AbstractString)
    expected = first(split(strip(read(sha_file, String))))
    actual = open(file_path) do io
        return bytes2hex(SHA.sha256(io))
    end
    if actual != expected
        error("Codecov CLI SHA256 mismatch: expected $expected, got $actual")
    end
    return nothing
end

function with_codecov_cli(f::Function)
    existing = Sys.which("codecov")
    if !isnothing(existing)
        return f(existing)
    end
    return mktempdir() do tmpdir
        bin = joinpath(tmpdir, "codecov")
        sha_file = joinpath(tmpdir, "codecov.SHA256SUM")
        Downloads.download(CODECOV_CLI_URL, bin)
        Downloads.download(CODECOV_SHA_URL, sha_file)
        verify_sha256(bin, sha_file)
        chmod(bin, 0o755)
        return f(bin)
    end
end

function upload_to_codecov(
    coverage_dir::AbstractString;
    extra_args::Vector{String} = String[],
)
    info_files = find_info_files(coverage_dir)
    if isempty(info_files)
        @warn "No non-empty LCOV .info files found in $coverage_dir; skipping upload."
        return false
    end

    if isempty(get(ENV, "CODECOV_TOKEN", ""))
        @warn "CODECOV_TOKEN is not set on this Buildkite agent; skipping Codecov upload."
        return false
    end

    # Codecov CLI reads CODECOV_TOKEN from ENV directly; never pass it via
    # argv so ProcessFailedException cannot print it in public build logs.
    # Pass each `.info` file explicitly with `--disable-search` since Codecov's
    # auto-search ignores `<job_id>-<pid>.info` filenames.
    @info "Uploading $(length(info_files)) LCOV tracefiles from $coverage_dir to Codecov"
    with_codecov_cli() do codecov_bin
        args = String["upload-process", "--disable-search", "--fail-on-error"]
        for f in info_files
            push!(args, "--file", f)
        end
        append!(args, extra_args)
        run(`$codecov_bin $args`)
    end
    return true
end

function prune_old_staging(root::AbstractString)
    isdir(root) || return nothing
    cutoff = Dates.now(Dates.UTC) - Dates.Day(STAGING_TTL_DAYS)
    for entry in readdir(root)
        startswith(entry, "pr-") || continue
        path = joinpath(root, entry)
        isdir(path) || continue
        if Dates.unix2datetime(mtime(path)) < cutoff
            rm(path; recursive = true, force = true)
        end
    end
    return nothing
end

function current_tree_sha(rev::AbstractString = "HEAD")
    spec = "$(rev)^{tree}"
    return strip(readchomp(`git rev-parse $spec`))
end

function publish_main()
    commit = get(ENV, "BUILDKITE_COMMIT", "")
    sha = isempty(commit) ? readchomp(`git rev-parse HEAD`) : commit
    pr_num = discover_pr_number()
    if isnothing(pr_num)
        @info "Could not determine merged PR number for $sha; skipping main upload."
        return nothing
    end

    root = staging_root()
    staged_dir = pr_staging_dir(pr_num; staging_root = root)
    staged_tar = joinpath(staged_dir, "coverage.tar.gz")
    staged_tree_file = joinpath(staged_dir, "tree_sha")
    if !isfile(staged_tar) || !isfile(staged_tree_file)
        @info "No complete staged coverage at $staged_dir; skipping main upload."
        return nothing
    end

    staged_tree = strip(read(staged_tree_file, String))
    expected_tree = current_tree_sha(sha)
    if staged_tree != expected_tree
        @warn "Staged coverage tree ($staged_tree) does not match $sha ($expected_tree); skipping."
        return nothing
    end

    @info "Publishing staged coverage from PR #$pr_num for main commit $sha"
    uploaded = mktempdir() do extract_dir
        run(`tar -xzf $staged_tar -C $extract_dir`)
        return upload_to_codecov(
            extract_dir;
            extra_args = ["--branch", "main", "--sha", sha],
        )
    end
    if uploaded
        rm(staged_dir; recursive = true, force = true)
    end
    prune_old_staging(root)
    return nothing
end

function upload_pr()
    coverage_dir = "coverage"
    info_files = find_info_files(coverage_dir)
    if isempty(info_files)
        @warn "No non-empty LCOV .info files found in $coverage_dir; skipping upload."
        return nothing
    end

    normalize_lcov_paths!(info_files)
    @info "Prepared $(length(info_files)) LCOV tracefiles in $(coverage_dir)/"

    if !isempty(get(ENV, "BUILDKITE_BUILD_PATH", ""))
        pr_num = discover_pr_number()
        if !isnothing(pr_num)
            root = staging_root()
            staged_dir = pr_staging_dir(pr_num; staging_root = root)
            mkpath(staged_dir)
            tmp_tar = joinpath(staged_dir, "coverage.tar.gz.tmp")
            dst_tar = joinpath(staged_dir, "coverage.tar.gz")
            tmp_tree = joinpath(staged_dir, "tree_sha.tmp")
            dst_tree = joinpath(staged_dir, "tree_sha")
            # Clear stale tree_sha before replacing the tarball so a crash
            # never leaves an old tree_sha paired with a new tarball.
            rm(dst_tree; force = true)
            run(`tar -czf $tmp_tar -C $coverage_dir .`)
            mv(tmp_tar, dst_tar; force = true)
            tree_sha = current_tree_sha()
            write(tmp_tree, tree_sha * "\n")
            mv(tmp_tree, dst_tree; force = true)
            @info "Staged coverage tarball for PR #$pr_num (tree $tree_sha) at $dst_tar"
        end
    end

    upload_to_codecov(coverage_dir)
    return nothing
end

function main(args)
    if "--publish-main" in args
        publish_main()
    else
        upload_pr()
    end
end

main(ARGS)

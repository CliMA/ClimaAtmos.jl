#=
Post-wait Buildkite verification step for reference statistics.

Downloads all `<job_id>/output_active/<job_id>.toml` artifacts produced by the
current build, compares them against the `reproducibility-references` branch at
the PR's merge-base with `origin/main`, and gates drift:

  - No drift: exit 0.
  - Drift + `Update-References: <reason>` in PR body: log, annotate, exit 0.
  - Drift without a reason: annotate diffs and upload a Buildkite `block` step
    so a reviewer can unblock with a reason (zero simulation rerun).
=#
module CheckReferenceStatistics

import Downloads
import JSON
import TOML

if isdefined(parentmodule(@__MODULE__), :ReferenceStatistics)
    const RS = parentmodule(@__MODULE__).ReferenceStatistics
else
    include(joinpath(@__DIR__, "reference_statistics.jl"))
    const RS = ReferenceStatistics
end

const BLOCK_STEP_YAML = """
steps:
  - block: ":lock: Accept reference statistics changes"
    key: "accept-reference-statistics"
    prompt: "Reference statistics drifted. Inspect the diff annotation before unblocking."
    fields:
      - text: "Reason for reference change"
        key: "update-references-reason"
        required: true
"""

"""
    collect_computed_tomls(root_dir)

Return a `Dict{String, String}` mapping `job_id => path` for all files under
`root_dir` matching `<job_id>/output_active/<job_id>.toml`.
"""
function collect_computed_tomls(root_dir::AbstractString)
    found = Dict{String, String}()
    isdir(root_dir) || return found
    for entry in sort(readdir(root_dir))
        candidate = joinpath(root_dir, entry, "output_active", "$entry.toml")
        isfile(candidate) && (found[entry] = candidate)
    end
    return found
end

function derive_repo_slug(repo_dir::AbstractString; env = ENV)
    slug = strip(get(env, "GITHUB_REPOSITORY", ""))
    !isempty(slug) && return String(slug)
    url = strip(get(env, "BUILDKITE_REPO", ""))
    if isempty(url)
        url = try
            readchomp(
                pipeline(`git -C $repo_dir remote get-url origin`; stderr = devnull),
            )
        catch
            ""
        end
    end
    m = match(r"github\.com[:/]([^/]+/[^/.]+?)(?:\.git)?$", url)
    return isnothing(m) ? "CliMA/ClimaAtmos.jl" : String(m.captures[1])
end

function fetch_pr_body(pr_number::AbstractString; repo_slug::AbstractString, env = ENV)
    pr = strip(pr_number)
    (isempty(pr) || pr == "false" || isnothing(tryparse(Int, pr))) && return nothing
    token = strip(get(env, "GH_TOKEN", get(env, "GITHUB_TOKEN", "")))
    headers = [
        "Accept" => "application/vnd.github+json",
        "User-Agent" => "ClimaAtmos-CI",
    ]
    isempty(token) || push!(headers, "Authorization" => "Bearer $token")
    try
        io = IOBuffer()
        Downloads.download(
            "https://api.github.com/repos/$(repo_slug)/pulls/$(pr)",
            io;
            headers,
            timeout = 30,
        )
        obj = JSON.parse(String(take!(io)))
        body = obj isa AbstractDict ? get(obj, "body", nothing) : nothing
        return isnothing(body) ? nothing : String(body)
    catch err
        @warn "Failed to fetch PR #$pr description from GitHub; treating drift as unblessed." exception =
            err
        return nothing
    end
end

"""
    check_all_jobs(computed_files; repo_dir, ref_branch, base_ref, eps_factor)

Compare every `job_id => toml_path` in `computed_files` against the
`ref_branch` baseline at `git merge-base base_ref HEAD`.
"""
function check_all_jobs(
    computed_files::AbstractDict{<:AbstractString, <:AbstractString};
    repo_dir::AbstractString = dirname(@__DIR__),
    ref_branch::AbstractString = "origin/reproducibility-references",
    base_ref::AbstractString = "origin/main",
    eps_factor = RS.DEFAULT_EPS_FACTOR,
)
    merge_base = try
        readchomp(`git -C $repo_dir merge-base $base_ref HEAD`)
    catch err
        error(
            "Failed to resolve git merge-base between `$base_ref` and HEAD: $err",
        )
    end
    baseline = RS.find_baseline(repo_dir; base_ref = merge_base, ref_branch)
    if isnothing(baseline)
        error(
            "No reference statistics baseline found on `$ref_branch` for merge-base " *
            "`$(merge_base[1:min(10, end)])`.",
        )
    end
    short_base = baseline.commit[1:min(10, end)]
    if baseline.main_commit != merge_base
        @warn "Reference statistics baseline `$short_base` is stale: from main `$(baseline.main_commit[1:min(10, end)])`, behind merge-base `$(merge_base[1:min(10, end)])`."
    end

    expected_jobs = RS.baseline_job_ids(repo_dir, baseline.commit)
    expected_set = Set(expected_jobs)
    if isempty(computed_files) && !isempty(expected_jobs)
        error(
            "No computed reference statistics (.toml) artifacts were found, " *
            "but baseline `$short_base` has $(length(expected_jobs)) job(s).",
        )
    end

    drifted = Tuple{String, Vector{RS.Change}}[]
    new_jobs = String[]
    for job_id in sort(collect(keys(computed_files)))
        if !(job_id in expected_set)
            push!(new_jobs, String(job_id))
            @info "New reproducibility job `$job_id` (not in baseline `$short_base`)."
            continue
        end
        ref_toml =
            read(`git -C $repo_dir show $(baseline.commit):$(job_id).toml`, String)
        reference = TOML.parse(ref_toml)
        computed = RS.read_statistics(computed_files[job_id])
        failures = RS.compare_statistics(computed, reference; eps_factor)
        if isempty(failures)
            @info "Reference statistics of `$job_id` match baseline `$short_base`."
        else
            push!(drifted, (String(job_id), failures))
        end
    end

    missing_jobs =
        [job_id for job_id in expected_jobs if !haskey(computed_files, job_id)]
    status = (isempty(drifted) && isempty(missing_jobs)) ? :passed : :drifted
    return (; status, baseline, merge_base, drifted, missing_jobs, new_jobs)
end

function format_summary_markdown(result; accepted_reason = nothing)
    io = IOBuffer()
    if !isnothing(accepted_reason)
        println(io, "### Reference statistics drifted (accepted)\n")
        println(io, "> **Update-References:** ", accepted_reason, "\n")
    else
        println(io, "### Reference statistics drifted\n")
        println(
            io,
            "Inspect the changes below. To accept, **Unblock** the step below with a reason " *
            "(or add `Update-References: <reason>` to the PR description on future pushes).\n",
        )
    end
    baseline = result.baseline
    if !isnothing(baseline) && baseline.main_commit != result.merge_base
        println(
            io,
            "> **Note:** Baseline `$(baseline.commit[1:min(10, end)])` is from main " *
            "`$(baseline.main_commit[1:min(10, end)])`, behind merge-base " *
            "`$(result.merge_base[1:min(10, end)])`.\n",
        )
    end
    if !isempty(result.missing_jobs)
        println(io, "#### Missing baseline jobs\n")
        for job_id in result.missing_jobs
            println(io, "- `$job_id` (present in baseline, missing from this build)")
        end
        println(io)
    end
    for (job_id, failures) in result.drifted
        print(
            io,
            RS.format_job_markdown(
                job_id,
                baseline,
                failures;
                merge_base = result.merge_base,
            ),
        )
    end
    return String(take!(io))
end

function buildkite_annotate(body; style = "warning")
    (isempty(body) || !haskey(ENV, "BUILDKITE")) && return
    try
        open(
            `buildkite-agent annotate --style $style --context reference-statistics`,
            "w",
        ) do io
            write(io, body)
        end
    catch err
        @warn "buildkite-agent annotate failed" exception = err
    end
end

function buildkite_upload_block(yaml = BLOCK_STEP_YAML)
    open(`buildkite-agent pipeline upload`, "w") do io
        write(io, yaml)
    end
end

function buildkite_meta_reason()
    haskey(ENV, "BUILDKITE") || return nothing
    success(
        pipeline(
            `buildkite-agent meta-data exists update-references-reason`;
            stdout = devnull,
            stderr = devnull,
        ),
    ) || return nothing
    reason = strip(readchomp(`buildkite-agent meta-data get update-references-reason`))
    return isempty(reason) ? nothing : String(reason)
end

function download_build_tomls(dest_dir::AbstractString)
    mkpath(dest_dir)
    run(`buildkite-agent artifact download "*/output_active/*.toml" $dest_dir`)
    return collect_computed_tomls(dest_dir)
end

function gate!(
    result;
    env = ENV,
    repo_dir::AbstractString = dirname(@__DIR__),
    fetch_body = nothing,
    fetch_meta_reason = buildkite_meta_reason,
    write_annotation = buildkite_annotate,
    upload_block = buildkite_upload_block,
)
    result.status == :drifted || return (; action = :pass, reason = nothing)

    pr_number = get(env, "BUILDKITE_PULL_REQUEST", "false")
    body = if !isnothing(fetch_body)
        fetch_body(pr_number)
    else
        fetch_pr_body(pr_number; repo_slug = derive_repo_slug(repo_dir; env), env)
    end
    reason = RS.parse_update_references(body)
    isnothing(reason) && (reason = fetch_meta_reason())
    md = format_summary_markdown(result; accepted_reason = reason)

    if !isnothing(reason)
        @info "Reference statistics drift accepted.\n$md"
        write_annotation(md; style = "info")
        return (; action = :accepted, reason)
    end

    @error "Reference statistics drifted without an Update-References reason.\n$md"
    write_annotation(md; style = "warning")
    upload_block(BLOCK_STEP_YAML)
    return (; action = :blocked, reason = nothing)
end

function main(;
    repo_dir::AbstractString = dirname(@__DIR__),
    env = ENV,
)
    return mktempdir() do dl_dir
        computed = download_build_tomls(dl_dir)
        result = check_all_jobs(computed; repo_dir)
        return gate!(result; env, repo_dir)
    end
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    CheckReferenceStatistics.main()
end

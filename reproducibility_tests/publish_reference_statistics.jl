#=
Publish `<job_id>.toml` reference statistics onto `reproducibility-references`
and `numerics_metrics.json` onto `numerics-baselines` from the passing
Buildkite build of a commit on `main`. Run from the repo root by
`.github/workflows/publish-references.yml`.
=#
module PublishReferenceStatistics

import Downloads
import JSON

const BUILDKITE_API = "https://api.buildkite.com/v2/organizations/clima/pipelines/climaatmos-ci"
const REF_BRANCH = "reproducibility-references"
const NUMERICS_BRANCH = "numerics-baselines"
const NUMERICS_METRICS_FILE = "numerics_metrics.json"
const NUMERICS_ARTIFACT_PATH = "numerics_suite/output_active/$(NUMERICS_METRICS_FILE)"
const HTTP_TIMEOUT_S = 60
const HTTP_RETRIES = 3

is_transient_http(err::Downloads.RequestError) =
    err.response.status == 0 ||
    err.response.status == 429 ||
    err.response.status >= 500

function with_retries(f; retries = HTTP_RETRIES, delay = 2.0)
    for attempt in 1:retries
        try
            return f()
        catch err
            if attempt == retries ||
               !(err isa Downloads.RequestError && is_transient_http(err))
                rethrow()
            end
            sleep(delay * attempt)
        end
    end
end

function http_get_json(url, headers; timeout = HTTP_TIMEOUT_S, retries = HTTP_RETRIES)
    body = with_retries(; retries) do
        io = IOBuffer()
        Downloads.download(url, io; headers, timeout)
        return String(take!(io))
    end
    return JSON.parse(body)
end

function http_download(url, dest, headers; timeout = HTTP_TIMEOUT_S, retries = HTTP_RETRIES)
    with_retries(; retries) do
        Downloads.download(url, dest; headers, timeout)
    end
    return dest
end

bk_headers(token) = ["Authorization" => "Bearer $token"]
gh_headers(token) = [
    "Authorization" => "Bearer $token",
    "Accept" => "application/vnd.github+json",
    "User-Agent" => "ClimaAtmos-CI",
]

git_cmd(repo_dir, args...) = Cmd(`git -C $repo_dir $(String[string(a) for a in args])`)
git_run(repo_dir, args...) = run(git_cmd(repo_dir, args...))
git_read(repo_dir, args...) = readchomp(git_cmd(repo_dir, args...))
git_success(repo_dir, args...) =
    success(pipeline(git_cmd(repo_dir, args...); stdout = devnull, stderr = devnull))

function git_try_read(repo_dir, args...)
    try
        return readchomp(pipeline(git_cmd(repo_dir, args...); stderr = devnull))
    catch
        return nothing
    end
end

"""
    valid_build_jobs(build; allow_soft_failed = false)

Return the `Set{String}` of passed, non-retried script job IDs if `build` passed
without `UPSTREAM_PACKAGES`, or `nothing` otherwise. Buildkite retains failed
original attempts in `jobs`, so entries with `retried == true` are excluded.
With `allow_soft_failed = true`, soft-failed jobs (e.g. `numerics/compare.jl`
exiting 2 on warning gates) are also included.
"""
function valid_build_jobs(build; allow_soft_failed::Bool = false)
    build isa AbstractDict || return nothing
    get(build, "state", nothing) == "passed" || return nothing
    env = get(build, "env", nothing)
    upstream = env isa AbstractDict ? get(env, "UPSTREAM_PACKAGES", nothing) : nothing
    (isnothing(upstream) || isempty(string(upstream))) || return nothing
    jobs = get(build, "jobs", nothing)
    jobs isa AbstractVector || return nothing
    ids = Set{String}()
    for job in jobs
        job isa AbstractDict || continue
        get(job, "type", nothing) == "script" || continue
        get(job, "retried", false) == true && continue
        state = get(job, "state", nothing)
        soft_failed =
            state == "soft_failed" || get(job, "soft_failed", false) == true
        (state == "passed" || (allow_soft_failed && soft_failed)) || continue
        jid = get(job, "id", nothing)
        isnothing(jid) || push!(ids, string(jid))
    end
    return ids
end

"""
    artifact_job_id(path)

Extract `<job_id>` from `<job_id>/output_active/<job_id>.toml`, or return
`nothing` if `path` does not match.
"""
function artifact_job_id(path::AbstractString)
    m = match(r"^([^/]+)/output_active/([^/]+)\.toml$", path)
    isnothing(m) && return nothing
    m.captures[1] == m.captures[2] || return nothing
    return String(m.captures[1])
end

"""
    download_tomls(bnum, valid_jobs, dl_dir; bk_get, download, numerics_jobs = valid_jobs)

Download all `<job>/output_active/<job>.toml` artifacts belonging to
`valid_jobs` (and `numerics_suite/output_active/numerics_metrics.json` if
present in `numerics_jobs`) into `dl_dir` and return the number of `.toml`
files downloaded. API or download errors propagate as exceptions.
"""
function download_tomls(
    bnum,
    valid_jobs,
    dl_dir;
    bk_get,
    download,
    numerics_jobs = valid_jobs,
)
    rm(dl_dir; force = true, recursive = true)
    mkpath(dl_dir)
    page = 1
    count = 0
    while true
        batch =
            bk_get("$(BUILDKITE_API)/builds/$(bnum)/artifacts?per_page=100&page=$(page)")
        isempty(batch) && break
        for art in batch
            jid = get(art, "job_id", nothing)
            isnothing(jid) && continue
            jid_s = string(jid)
            path = get(art, "path", nothing)
            isnothing(path) && continue
            path_s = string(path)
            url = get(art, "download_url", nothing)
            isnothing(url) && continue
            if path_s == NUMERICS_ARTIFACT_PATH && jid_s in numerics_jobs
                download(string(url), joinpath(dl_dir, NUMERICS_METRICS_FILE))
                continue
            end
            jid_s in valid_jobs || continue
            job_id = artifact_job_id(path_s)
            isnothing(job_id) && continue
            download(string(url), joinpath(dl_dir, "$job_id.toml"))
            count += 1
        end
        page += 1
    end
    return count
end

"""
    select_and_download(build_nums, main_tree, dl_dir; bk_get, tree_for_commit, download)

Return the first build dict in `build_nums` whose commit tree equals
`main_tree`, that passed without `UPSTREAM_PACKAGES`, and that has at least one
`.toml` artifact (downloaded into `dl_dir`). Return `nothing` if none match.
"""
function select_and_download(
    build_nums,
    main_tree,
    dl_dir;
    bk_get,
    tree_for_commit,
    download,
)
    for bnum in build_nums
        bjson = bk_get("$(BUILDKITE_API)/builds/$(bnum)")
        bcommit = get(bjson, "commit", nothing)
        isnothing(bcommit) && continue
        tree_for_commit(string(bcommit)) == main_tree || continue
        valid_jobs = valid_build_jobs(bjson)
        isnothing(valid_jobs) && continue
        numerics_jobs = valid_build_jobs(bjson; allow_soft_failed = true)
        if download_tomls(
            bnum,
            valid_jobs,
            dl_dir;
            bk_get,
            download,
            numerics_jobs,
        ) > 0
            return bjson
        end
    end
    return nothing
end

function select_pr(pulls)
    pulls isa AbstractVector || return nothing
    isempty(pulls) && return nothing
    for pr in pulls
        pr isa AbstractDict || continue
        base = get(pr, "base", nothing)
        if base isa AbstractDict &&
           get(base, "ref", nothing) == "main" &&
           !isnothing(get(pr, "merged_at", nothing))
            return pr
        end
    end
    return first(pulls)
end

function missing_baselines(wt_dir, dl_dir)
    missing = String[]
    for name in sort(readdir(wt_dir))
        endswith(name, ".toml") || continue
        isfile(joinpath(wt_dir, name)) || continue
        isfile(joinpath(dl_dir, name)) || push!(missing, name)
    end
    return missing
end

# True when only docs, `.github/`, or Markdown files changed between `last_main`
# and `main_sha`, allowing baselines to be carried forward without a CI build.
is_non_code_change(repo_dir, last_main, main_sha) = git_success(
    repo_dir,
    "diff",
    "--quiet",
    last_main,
    main_sha,
    "--",
    ".",
    ":!docs/",
    ":!.github/",
    ":!*.md",
)

function parse_update_references(body)
    isnothing(body) && return nothing
    m = match(r"(?im)^[ \t]*Update-References:[ \t]*([^\r\n]*)$", String(body))
    isnothing(m) && return nothing
    reason = strip(m.captures[1])
    return isempty(reason) ? nothing : String(reason)
end

function extract_change_reason(pr_obj, selected_build)
    pr_body = isnothing(pr_obj) ? nothing : get(pr_obj, "body", nothing)
    reason = parse_update_references(pr_body)
    !isnothing(reason) && return reason
    meta =
        selected_build isa AbstractDict ? get(selected_build, "meta_data", nothing) :
        nothing
    if meta isa AbstractDict
        raw = get(meta, "update-references-reason", nothing)
        if !isnothing(raw)
            s = strip(string(raw))
            isempty(s) || return String(s)
        end
    end
    return nothing
end

function format_commit_message(;
    title,
    pr_title,
    reason = nothing,
    main_sha,
    build_number,
)
    io = IOBuffer()
    println(io, title)
    println(io)
    if !isnothing(pr_title) && !isempty(pr_title)
        println(io, pr_title)
        println(io)
    end
    if !isnothing(reason) && !isempty(reason)
        println(io, "Reason: ", reason)
        println(io)
    end
    println(io, "Main-Commit: ", main_sha)
    if !isnothing(build_number)
        println(io, "Reference-Build: ", build_number)
    end
    return String(take!(io))
end

function resolve_tree_for_commit(repo_dir, repo_slug, bcommit; gh_get)
    isempty(bcommit) && return nothing
    local_tree =
        git_try_read(repo_dir, "rev-parse", "--verify", "--quiet", "$(bcommit)^{tree}")
    !isnothing(local_tree) && return local_tree
    try
        obj = gh_get("repos/$(repo_slug)/git/commits/$(bcommit)")
        tree = obj isa AbstractDict ? get(obj, "tree", nothing) : nothing
        sha = tree isa AbstractDict ? get(tree, "sha", nothing) : nothing
        return isnothing(sha) ? nothing : String(sha)
    catch err
        # Force-pushed or deleted-fork PR commits can 404 on GitHub; skip that
        # candidate while letting transient/auth API errors propagate.
        if err isa Downloads.RequestError && err.response.status == 404
            return nothing
        end
        rethrow()
    end
end

function read_last_main(repo_dir, branch = REF_BRANCH)
    raw = git_read(
        repo_dir,
        "log",
        "-1",
        "--format=%(trailers:key=Main-Commit,valueonly,separator=%x20)",
        "origin/$(branch)",
    )
    tokens = split(strip(raw))
    return isempty(tokens) ? nothing : String(tokens[1])
end

function open_branch_worktree!(repo_dir, branch, wt_dir, has_branch)
    if has_branch
        git_run(
            repo_dir,
            "worktree",
            "add",
            "-q",
            "--no-track",
            "-B",
            branch,
            wt_dir,
            "origin/$(branch)",
        )
    else
        # `worktree add --orphan` requires Git >= 2.42; detach + `checkout --orphan` works on older Git too.
        git_success(repo_dir, "branch", "-D", branch)
        git_run(repo_dir, "worktree", "add", "-q", "--detach", wt_dir, "HEAD")
        git_run(wt_dir, "checkout", "-q", "--orphan", branch)
        git_run(wt_dir, "rm", "-rfq", "--ignore-unmatch", ".")
    end
end

function publish_numerics_metrics!(
    repo_dir,
    numerics_src,
    tmp;
    main_sha,
    build_number,
    pr_number,
    pr_title,
)
    isfile(numerics_src) || return :missing
    has_branch = git_success(
        repo_dir,
        "ls-remote",
        "--exit-code",
        "--heads",
        "origin",
        NUMERICS_BRANCH,
    )
    if has_branch
        git_run(
            repo_dir,
            "fetch",
            "-q",
            "--depth=1",
            "origin",
            "$(NUMERICS_BRANCH):refs/remotes/origin/$(NUMERICS_BRANCH)",
        )
        last_num_main = read_last_main(repo_dir, NUMERICS_BRANCH)
        if !isnothing(last_num_main) &&
           !git_success(repo_dir, "merge-base", "--is-ancestor", last_num_main, main_sha)
            println(
                "Newer main commit ($(last_num_main)) is already on $(NUMERICS_BRANCH); skipping numerics publish.",
            )
            return :skipped_older
        end
    end
    wt_num = joinpath(tmp, "wt_numerics")
    open_branch_worktree!(repo_dir, NUMERICS_BRANCH, wt_num, has_branch)
    try
        cp(numerics_src, joinpath(wt_num, NUMERICS_METRICS_FILE); force = true)
        git_run(wt_num, "add", NUMERICS_METRICS_FILE)
        git_success(wt_num, "diff", "--cached", "--quiet") && return :unchanged
        pr_suffix = isnothing(pr_number) ? "" : " (#$(pr_number))"
        msg_file = joinpath(tmp, "numerics_commit_msg.txt")
        write(
            msg_file,
            format_commit_message(;
                title = "Update numerics metrics$(pr_suffix)",
                pr_title,
                main_sha,
                build_number,
            ),
        )
        git_run(
            wt_num,
            "-c",
            "user.name=ClimaAtmos CI",
            "-c",
            "user.email=climaatmos-ci@users.noreply.github.com",
            "commit",
            "-q",
            "-F",
            msg_file,
        )
        git_run(wt_num, "push", "origin", "HEAD:refs/heads/$(NUMERICS_BRANCH)")
        println(
            "Published build #$(build_number) numerics metrics for $(main_sha) to $(NUMERICS_BRANCH).",
        )
        return :published
    finally
        git_success(repo_dir, "worktree", "remove", "--force", wt_num)
    end
end

function publish_references(;
    env = ENV,
    repo_dir = pwd(),
    bk_get = nothing,
    gh_get = nothing,
    download = nothing,
)
    bk_token = get(env, "BUILDKITE_API_TOKEN", "")
    if isnothing(bk_get) || isnothing(download)
        isempty(bk_token) && error("BUILDKITE_API_TOKEN secret is not set")
    end
    gh_token = get(env, "GH_TOKEN", "")
    repo_slug = get(env, "GITHUB_REPOSITORY", "")

    bk_get_fn =
        isnothing(bk_get) ? (url -> http_get_json(url, bk_headers(bk_token))) :
        bk_get
    gh_get_fn =
        isnothing(gh_get) ?
        (path -> http_get_json("https://api.github.com/$path", gh_headers(gh_token))) :
        gh_get
    download_fn =
        isnothing(download) ?
        ((url, dest) -> http_download(url, dest, bk_headers(bk_token))) :
        download

    github_ref = get(env, "GITHUB_REF", "")
    github_ref == "refs/heads/main" ||
        error(
            "Must run on refs/heads/main (got $(isempty(github_ref) ? "unset" : github_ref))",
        )

    git_run(repo_dir, "fetch", "-q", "origin", "main")
    input_main_sha = strip(get(env, "INPUT_MAIN_SHA", ""))
    target_sha = isempty(input_main_sha) ? get(env, "GITHUB_SHA", "") : input_main_sha
    main_sha = git_try_read(repo_dir, "rev-parse", "--verify", "$(target_sha)^{commit}")
    isnothing(main_sha) && error("Invalid main_sha: $(target_sha)")
    git_success(repo_dir, "merge-base", "--is-ancestor", main_sha, "origin/main") ||
        error("$(main_sha) is not an ancestor of origin/main")
    # Match candidate builds by root git tree hash rather than commit SHA so
    # squash- or rebase-merged PRs reuse the passing PR or merge-queue build.
    main_tree = git_read(repo_dir, "rev-parse", "$(main_sha)^{tree}")

    # Check existing `reproducibility-references` branch and out-of-order guard first.
    has_ref_branch =
        git_success(repo_dir, "ls-remote", "--exit-code", "--heads", "origin", REF_BRANCH)
    last_main = nothing
    if has_ref_branch
        git_run(
            repo_dir,
            "fetch",
            "-q",
            "origin",
            "$(REF_BRANCH):refs/remotes/origin/$(REF_BRANCH)",
        )
        last_main = read_last_main(repo_dir)
        if !isnothing(last_main) &&
           !git_success(repo_dir, "merge-base", "--is-ancestor", last_main, main_sha)
            msg = "Newer main commit ($(last_main)) is already published on $(REF_BRANCH); skipping $(main_sha)."
            if get(env, "GITHUB_EVENT_NAME", "") == "workflow_dispatch"
                error(msg)
            end
            println(msg)
            return (; status = :skipped_older, main_sha, last_main)
        end
    end

    pulls = gh_get_fn("repos/$(repo_slug)/commits/$(main_sha)/pulls")
    pr_obj = select_pr(pulls)
    pr_number = isnothing(pr_obj) ? nothing : get(pr_obj, "number", nothing)
    pr_title = isnothing(pr_obj) ? nothing : get(pr_obj, "title", nothing)
    pr_head = isnothing(pr_obj) ? nothing : get(pr_obj, "head", nothing)
    pr_head_sha = pr_head isa AbstractDict ? get(pr_head, "sha", nothing) : nothing

    tree_for_commit =
        c -> resolve_tree_for_commit(repo_dir, repo_slug, c; gh_get = gh_get_fn)

    input_build = strip(get(env, "INPUT_BUILD_NUMBER", ""))
    allow_dropped = strip(get(env, "INPUT_ALLOW_DROPPED_BASELINES", "false")) == "true"

    return mktempdir() do tmp
        dl_dir = joinpath(tmp, "downloaded")
        wt_dir = joinpath(tmp, "wt")

        selected_build = nothing
        if !isempty(input_build)
            selected_build = select_and_download(
                [input_build],
                main_tree,
                dl_dir;
                bk_get = bk_get_fn,
                tree_for_commit,
                download = download_fn,
            )
        else
            # 1. Direct passing full build on main_sha (e.g. FORCE_FULL_CI=1).
            direct = bk_get_fn(
                "$(BUILDKITE_API)/builds?commit=$(main_sha)&state=passed&per_page=10&exclude_jobs=true",
            )
            selected_build = select_and_download(
                [b["number"] for b in direct],
                main_tree,
                dl_dir;
                bk_get = bk_get_fn,
                tree_for_commit,
                download = download_fn,
            )
            # 2. Passing PR head build, if its tree matches main_sha (unstacked merge).
            if isnothing(selected_build) && !isnothing(pr_head_sha) && !isnothing(pr_number)
                git_success(
                    repo_dir,
                    "fetch",
                    "-q",
                    "origin",
                    "refs/pull/$(pr_number)/head",
                )
                if tree_for_commit(string(pr_head_sha)) == main_tree
                    pr_builds = bk_get_fn(
                        "$(BUILDKITE_API)/builds?commit=$(pr_head_sha)&state=passed&per_page=10&exclude_jobs=true",
                    )
                    selected_build = select_and_download(
                        [b["number"] for b in pr_builds],
                        main_tree,
                        dl_dir;
                        bk_get = bk_get_fn,
                        tree_for_commit,
                        download = download_fn,
                    )
                end
            end
            # 3. Passing merge-queue build for this PR (stacked merge-queue group).
            if isnothing(selected_build) && !isnothing(pr_number)
                prefix = "gh-readonly-queue/main/pr-$(pr_number)-"
                mq_builds = bk_get_fn(
                    "$(BUILDKITE_API)/builds?branch=gh-readonly-queue%2Fmain%2Fpr-$(pr_number)-*&state=passed&per_page=30&exclude_jobs=true",
                )
                mq_nums = [
                    b["number"] for b in mq_builds if
                    startswith(string(something(get(b, "branch", ""), "")), prefix)
                ]
                selected_build = select_and_download(
                    mq_nums,
                    main_tree,
                    dl_dir;
                    bk_get = bk_get_fn,
                    tree_for_commit,
                    download = download_fn,
                )
            end
        end

        carry_forward = false
        build_number = nothing
        if !isnothing(selected_build)
            build_number = selected_build["number"]
        elseif isempty(input_build) &&
               !isnothing(last_main) &&
               is_non_code_change(repo_dir, last_main, main_sha)
            carry_forward = true
        else
            error(
                "No passing Buildkite build with reference statistics found for $(main_sha). " *
                "Trigger a manual Buildkite build on main with FORCE_FULL_CI=1, then re-run " *
                "this workflow via workflow_dispatch with that build_number (and main_sha if main has moved on).",
            )
        end

        open_branch_worktree!(repo_dir, REF_BRANCH, wt_dir, has_ref_branch)

        ref_result = try
            if !carry_forward
                dropped = missing_baselines(wt_dir, dl_dir)
                if !isempty(dropped) && !allow_dropped
                    error(
                        "Build #$(build_number) is missing existing baseline(s): " *
                        "$(join(dropped, ", ")). Re-run via workflow_dispatch with " *
                        "allow_dropped_baselines=true to drop them.",
                    )
                end
                for name in readdir(wt_dir)
                    endswith(name, ".toml") && isfile(joinpath(wt_dir, name)) &&
                        rm(joinpath(wt_dir, name))
                end
                for name in readdir(dl_dir)
                    endswith(name, ".toml") &&
                        cp(joinpath(dl_dir, name), joinpath(wt_dir, name); force = true)
                end
                git_run(wt_dir, "add", "-A")
            end

            # Advance the Main-Commit watermark even when TOMLs are identical (via an
            # empty commit) so a delayed/rerun ancestor workflow cannot overwrite a newer commit.
            unchanged = git_success(wt_dir, "diff", "--cached", "--quiet")
            if unchanged && last_main == main_sha
                println(
                    "Reference statistics and Main-Commit ($(main_sha)) already up to date; nothing to publish.",
                )
                (; status = :up_to_date, main_sha, build_number)
            else
                pr_suffix = isnothing(pr_number) ? "" : " (#$(pr_number))"
                title = if !unchanged
                    "Update reference statistics$(pr_suffix)"
                elseif carry_forward
                    "Carry forward reference statistics (non-code change)$(pr_suffix)"
                else
                    "Record unchanged reference statistics$(pr_suffix)"
                end
                reason = extract_change_reason(pr_obj, selected_build)
                msg_file = joinpath(tmp, "commit_msg.txt")
                write(
                    msg_file,
                    format_commit_message(;
                        title,
                        pr_title,
                        reason,
                        main_sha,
                        build_number,
                    ),
                )
                commit_args = [
                    "-c",
                    "user.name=ClimaAtmos CI",
                    "-c",
                    "user.email=climaatmos-ci@users.noreply.github.com",
                    "commit",
                    "-q",
                ]
                unchanged && push!(commit_args, "--allow-empty")
                append!(commit_args, ["-F", msg_file])
                git_run(wt_dir, commit_args...)
                git_run(wt_dir, "push", "origin", "HEAD:refs/heads/$(REF_BRANCH)")
                if carry_forward
                    println(
                        "Carried forward existing references for non-code commit $(main_sha) on $(REF_BRANCH).",
                    )
                    (; status = :carried_forward, main_sha, build_number)
                else
                    println(
                        "Published build #$(build_number) references for $(main_sha) to $(REF_BRANCH).",
                    )
                    (;
                        status = unchanged ? :unchanged : :published,
                        main_sha,
                        build_number,
                    )
                end
            end
        finally
            git_success(repo_dir, "worktree", "remove", "--force", wt_dir)
        end

        if !carry_forward
            publish_numerics_metrics!(
                repo_dir,
                joinpath(dl_dir, NUMERICS_METRICS_FILE),
                tmp;
                main_sha,
                build_number,
                pr_number,
                pr_title,
            )
        end
        return ref_result
    end
end

end # module

if abspath(PROGRAM_FILE) == @__FILE__
    try
        PublishReferenceStatistics.publish_references()
    catch err
        println(stderr, "::error::", sprint(showerror, err))
        exit(1)
    end
end

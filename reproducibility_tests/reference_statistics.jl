"""
    ReferenceStatistics

Summary statistics of the final prognostic state. CI writes them for every
reproducibility job and compares them against the `reproducibility-references`
branch at the PR's merge-base.
See reproducibility_tests/README.md, "Reference statistics".
"""
module ReferenceStatistics

import ClimaComms
import ClimaCore: Fields, Geometry, Spaces
import OrderedCollections: OrderedDict
import Printf: @sprintf
import Statistics
import TOML

# Four incommensurate frequency vectors (per normalized coordinate in [-1, 1])
# paired as √2·cos(θ) and √2·sin(θ) for 8 smooth projections. Because
# cos²(θ) + sin²(θ) ≡ 1, the 8 weights have exact unit RMS at every grid point
# (no dead spots), and smoothness avoids quantization-boundary flips under
# 1-ULP coordinate jitter while remaining GPU-, MPI-, and version-independent.
const PROJECTION_FREQS = (
    (3.1, -5.3, 7.7),
    (-6.7, 3.7, 5.9),
    (5.9, 8.3, -4.1),
    (-4.3, -7.1, 8.9),
)
const N_PROJECTIONS = 2 * length(PROJECTION_FREQS)
const SIG_DIGITS = 10
const DEFAULT_EPS_FACTOR = 10
const MAX_ANNOTATION_ROWS = 20

computed_path(out_dir, job_id) = joinpath(out_dir, "$job_id.toml")
variable_key(prop_chain) = join(string.(prop_chain), ".")

has_levels(::Spaces.AbstractSpace) = false
has_levels(::Spaces.FiniteDifferenceSpace) = true
has_levels(::Spaces.MultiColumnFiniteDifferenceSpace) = true
has_levels(::Spaces.ExtrudedFiniteDifferenceSpace) = true

has_projections(::Spaces.AbstractSpace) = false
has_projections(::Spaces.SpectralElementSpace2D) = true
has_projections(::Spaces.ExtrudedFiniteDifferenceSpace) = true

profile(x) =
    [Statistics.mean(Float64, Fields.level(x, l)) for l in 1:Fields.nlevels(x)]

function coord_scales(coords)
    return map(propertynames(coords)) do p
        c = getproperty(coords, p)
        s = max(abs(Float64(minimum(c))), abs(Float64(maximum(c))))
        return iszero(s) ? 1.0 : s
    end
end

@inline function projection_weight(coord, scales, k::Integer)
    # Projections `k = 1..2M` come in (cos, sin) pairs sharing `PROJECTION_FREQS[m]`:
    # odd `k` uses `cos(phase)` and even `k` uses `sin(phase)`, so `m = cld(k, 2)`
    # maps `k = 1,2 -> 1`, `k = 3,4 -> 2`, etc.
    m = cld(k, 2)
    ω = PROJECTION_FREQS[m]
    comps = Geometry.components(coord)
    phase = 0.0
    @inbounds for d in eachindex(comps)
        phase += ω[d] * (Float64(comps[d]) / scales[d])
    end
    return sqrt(2.0) * (isodd(k) ? cos(phase) : sin(phase))
end

function projection_sum(coords, x, wj, scales, k)
    term(coord, xi, wji) =
        projection_weight(coord, scales, k) * Float64(xi) / Float64(wji)
    return sum(Base.Broadcast.broadcasted(term, coords, x, wj))
end

# Unweighted smooth projections normalized by `sqrt(N)` so that at any single
# point `RMS_k(Δp_k) == |Δx| / sqrt(N)`. ClimaCore's `sum` integrates against
# `WJ` (~160× larger at model top than in the boundary layer on stretched
# grids); dividing by `WJ` cancels it for equal per-node sensitivity, and
# `sum(1 / WJ) == N`.
function projections(x)
    coords = Fields.coordinate_field(axes(x))
    wj = Fields.local_geometry_field(axes(x)).WJ
    scales = coord_scales(coords)
    norm = sqrt(sum(Base.Broadcast.broadcasted(inv ∘ Float64, wj)))
    return [
        projection_sum(coords, x, wj, scales, k) / norm for
        k in 1:N_PROJECTIONS
    ]
end

rounded(x::Real) = round(x; sigdigits = SIG_DIGITS)
rounded(x::AbstractVector) = map(rounded, x)

function variable_statistics(x)
    space = axes(x)
    stats = OrderedDict{String, Any}(
        "mean" => Statistics.mean(Float64, x),
        "mean_abs" => Statistics.mean(abs ∘ Float64, x),
        "rms" => sqrt(Statistics.mean(abs2 ∘ Float64, x)),
        "min" => Float64(minimum(x)),
        "max" => Float64(maximum(x)),
    )
    has_levels(space) && (stats["profile"] = profile(x))
    has_projections(space) && (stats["projections"] = projections(x))
    map!(rounded, values(stats))
    return stats
end

function compute_statistics(Y)
    stats = OrderedDict{String, Any}()
    for prop_chain in Fields.property_chains(Y)
        x = Fields.single_field(Y, prop_chain)
        stats[variable_key(prop_chain)] = variable_statistics(x)
    end
    return stats
end

function write_statistics(path, stats)
    mkpath(dirname(path))
    open(io -> TOML.print(io, stats; sorted = true), path, "w")
end

read_statistics(path) = TOML.parsefile(path)

function write_reference_statistics(Y, comms_ctx; job_id, out_dir)
    stats = compute_statistics(Y)
    ClimaComms.iamroot(comms_ctx) &&
        write_statistics(computed_path(out_dir, job_id), stats)
    return stats
end

const Change = @NamedTuple{
    var::String,
    stat::String,
    at::String,
    ref::Float64,
    computed::Float64,
    diff::Float64,
    tol::Float64,
}

# Per-entry scale `max(mean_abs, abs(ref))`: `mean_abs` floors near-zero
# entries while `abs(ref)` prevents Float32 ULP false-fails on sparse extrema
# (where `max / mean_abs` exceeds 10³ on stretched grids).
tolerance(scale; eps_factor = DEFAULT_EPS_FACTOR) =
    iszero(scale) ? eps_factor * eps(Float32) :
    eps_factor * eps(Float32) * scale

# Return `(diff, tol, at, ref_val, computed_val)` for computed value `a` vs
# reference value `b`, where `at` is the index suffix (e.g. `"[2]"` for vectors,
# `""` for scalars). Missing or mismatched entries return `diff = NaN`.
worst_difference(::Nothing, b::Number, base_scale; eps_factor) =
    (NaN, tolerance(max(base_scale, abs(b)); eps_factor), "", Float64(b), NaN)
worst_difference(a::Number, ::Nothing, base_scale; eps_factor) =
    (NaN, tolerance(max(base_scale, abs(a)); eps_factor), "", NaN, Float64(a))
worst_difference(_, _, base_scale; eps_factor) =
    (NaN, tolerance(base_scale; eps_factor), "", NaN, NaN)
function worst_difference(a::Number, b::Number, base_scale; eps_factor)
    tol = tolerance(max(base_scale, abs(b)); eps_factor)
    return (abs(a - b), tol, "", Float64(b), Float64(a))
end
function worst_difference(
    a::AbstractVector,
    b::AbstractVector,
    base_scale;
    eps_factor,
)
    length(a) == length(b) ||
        return (NaN, tolerance(base_scale; eps_factor), "", NaN, NaN)
    isempty(a) && return (0.0, tolerance(base_scale; eps_factor), "", NaN, NaN)
    diffs = [
        worst_difference(ai, bi, base_scale; eps_factor) for
        (ai, bi) in zip(a, b)
    ]
    # Pick largest `diff / tol` so tight-tolerance entries aren't masked by
    # larger in-tolerance entries (e.g. upper vs surface profile levels).
    i = argmax([d[1] / d[2] for d in diffs])
    d, t, at, ref_v, comp_v = diffs[i]
    return (d, t, "[$i]" * at, ref_v, comp_v)
end

function statistic_changes(computed, reference; eps_factor = DEFAULT_EPS_FACTOR)
    changes = Change[]
    for var in union(keys(reference), keys(computed))
        if !(haskey(reference, var) && haskey(computed, var))
            push!(
                changes,
                (;
                    var,
                    stat = "",
                    at = "",
                    ref = NaN,
                    computed = NaN,
                    diff = NaN,
                    tol = NaN,
                ),
            )
            continue
        end
        ref = reference[var]
        comp = computed[var]
        base_scale = get(ref, "mean_abs", 0.0)
        for stat in union(keys(ref), keys(comp))
            diff, tol, at, ref_v, comp_v = worst_difference(
                get(comp, stat, nothing),
                get(ref, stat, nothing),
                base_scale;
                eps_factor,
            )
            push!(
                changes,
                (; var, stat, at, ref = ref_v, computed = comp_v, diff, tol),
            )
        end
    end
    return changes
end

change_ratio(c) = c.diff / c.tol

# Sort changes with NaN/non-finite ratios (schema mismatches, NaNs, Infs) first,
# then by descending `diff / tol`.
sort_changes(changes) = sort(
    changes;
    by = c -> isnan(change_ratio(c)) ? -Inf : -change_ratio(c),
)

# Require finite `diff` and `tol` so both `NaN` and `Inf` (in either reference
# or computed values) always fail instead of passing via `Inf <= Inf`.
within_tolerance(c) = isfinite(c.diff) && isfinite(c.tol) && c.diff ≤ c.tol

compare_statistics(computed, reference; eps_factor = DEFAULT_EPS_FACTOR) =
    filter(!within_tolerance, statistic_changes(computed, reference; eps_factor))

# Pick the newest baseline commit whose `Main-Commit` is an ancestor of
# `base_ref`, so mid-build merges to `main` do not break in-flight PRs.
function find_baseline(
    repo_dir::AbstractString;
    base_ref::AbstractString,
    ref_branch::AbstractString = "origin/reproducibility-references",
)
    success(
        Cmd(
            `git -C $repo_dir rev-parse --verify --quiet $ref_branch`;
            ignorestatus = false,
        ),
    ) || return nothing
    ancestors = Set(readlines(`git -C $repo_dir rev-list $base_ref`))
    for line in readlines(
        `git -C $repo_dir log --format="%H%x09%(trailers:key=Main-Commit,valueonly,separator=%x20)" $ref_branch`,
    )
        parts = split(line, '\t'; limit = 2)
        length(parts) == 2 || continue
        tokens = split(strip(parts[2]))
        isempty(tokens) && continue
        if tokens[1] in ancestors
            return (;
                commit = String(strip(parts[1])),
                main_commit = String(tokens[1]),
            )
        end
    end
    return nothing
end

function format_job_markdown(
    job_id,
    baseline,
    failures;
    merge_base = nothing,
    max_rows = MAX_ANNOTATION_ROWS,
)
    io = IOBuffer()
    short_sha = baseline.commit[1:min(10, end)]
    stale_note =
        !isnothing(merge_base) && baseline.main_commit != merge_base ?
        ", stale: from main `$(baseline.main_commit[1:min(10, end)])`, behind merge-base `$(merge_base[1:min(10, end)])`" :
        ""
    println(
        io,
        "#### `$job_id` (baseline `$short_sha`$stale_note)\n\n| Variable | Statistic | Ref | Computed | Diff | Tol | Ratio |\n|---|---|---:|---:|---:|---:|---:|",
    )
    sorted = sort_changes(failures)
    shown = min(length(sorted), max_rows)
    for f in @view sorted[1:shown]
        println(
            io,
            @sprintf(
                "| `%s` | `%s` | %.3e | %.3e | %.3e | %.3e | %.2e |",
                f.var,
                f.stat * f.at,
                f.ref,
                f.computed,
                f.diff,
                f.tol,
                change_ratio(f),
            ),
        )
    end
    if length(sorted) > shown
        println(
            io,
            "\n_...and $(length(sorted) - shown) more ($(length(sorted)) total); run `inspect_statistics.jl` to see all._",
        )
    end
    println(io)
    return String(take!(io))
end

function write_annotation(job_id, body)
    (isempty(body) || !haskey(ENV, "BUILDKITE")) && return
    try
        open(
            `buildkite-agent annotate --style warning --context reference-statistics-$job_id`,
            "w",
        ) do io
            write(io, body)
        end
    catch err
        @warn "buildkite-agent annotate failed" exception = err
    end
end

"""
    check_job_statistics(stats; job_id, repo_dir, ref_branch, base_ref, eps_factor, annotate)

Compare `stats` against `<job_id>.toml` on `ref_branch` at the PR's merge-base
with `base_ref`. On drift, log the diff and (when `annotate` is true) write a
Markdown table to a per-job Buildkite annotation (report-only).
"""
function check_job_statistics(
    stats;
    job_id,
    repo_dir = dirname(@__DIR__),
    ref_branch = "origin/reproducibility-references",
    base_ref = "origin/main",
    eps_factor = DEFAULT_EPS_FACTOR,
    annotate = true,
)
    merge_base = try
        readchomp(`git -C $repo_dir merge-base $base_ref HEAD`)
    catch err
        @warn "Skipping reference statistics check for `$job_id`: failed to resolve merge-base with `$base_ref`." exception =
            err
        return nothing
    end
    baseline = find_baseline(repo_dir; base_ref = merge_base, ref_branch)
    if isnothing(baseline)
        @warn "Skipping reference statistics check for `$job_id`: no baseline on `$ref_branch` for merge-base `$(merge_base[1:min(10, end)])`."
        return nothing
    end
    short_base = baseline.commit[1:min(10, end)]
    if baseline.main_commit != merge_base
        @warn "Reference statistics baseline for `$job_id` is stale: `$short_base` is from main `$(baseline.main_commit[1:min(10, end)])`, behind merge-base `$(merge_base[1:min(10, end)])`."
    end

    ref_toml = try
        read(`git -C $repo_dir show $(baseline.commit):$(job_id).toml`, String)
    catch
        @info "No baseline reference statistics for `$job_id` at `$short_base`."
        return nothing
    end
    reference = TOML.parse(ref_toml)
    failures = compare_statistics(stats, reference; eps_factor)
    if isempty(failures)
        @info "Reference statistics of `$job_id` match baseline `$short_base`."
        return failures
    end

    md = format_job_markdown(job_id, baseline, failures; merge_base)
    @error "Reference statistics of `$job_id` drifted.\n$md"
    annotate && write_annotation(job_id, md)
    return failures
end

end # module

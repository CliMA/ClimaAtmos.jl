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

const N_PROJECTIONS = 8
const SIG_DIGITS = 10
const DEFAULT_EPS_FACTOR = 10

computed_path(out_dir, job_id) = joinpath(out_dir, "$job_id.toml")
variable_key(prop_chain) = join(string.(prop_chain), ".")
lazy(f, args...) = Base.Broadcast.broadcasted(f, args...)

has_levels(::Spaces.AbstractSpace) = false
has_levels(::Spaces.FiniteDifferenceSpace) = true
has_levels(::Spaces.ExtrudedFiniteDifferenceSpace) = true

has_projections(::Spaces.AbstractSpace) = false
has_projections(::Spaces.SpectralElementSpace2D) = true
has_projections(::Spaces.ExtrudedFiniteDifferenceSpace) = true

profile(x) =
    [Statistics.mean(Float64, Fields.level(x, l)) for l in 1:Fields.nlevels(x)]

# Quantize to ~16 significant bits (drop low 7 Float32 mantissa bits) via bit
# ops: GPU-safe, scale-invariant, and absorbs 1-ULP libm/arch coord jitter.
@inline function quantize_coord(x::Real)::UInt64
    f = Float32(x)
    iszero(f) && return UInt64(0)
    u = reinterpret(UInt32, f)
    return UInt64((u + UInt32(0x40)) & ~UInt32(0x7f))
end

# SplitMix64 (Steele, Lea, Flood 2014): replaces Base.hash for Julia-version
# and GPU stability.
@inline function splitmix64(x::UInt64)::UInt64
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

@inline function projection_sign(coord, k::Integer)
    h = splitmix64(UInt64(k))
    for c in Geometry.components(coord)
        h = splitmix64(h ⊻ quantize_coord(c))
    end
    return isodd(h) ? 1.0 : -1.0
end

@inline projection_term(coord, x, wj, k) =
    projection_sign(coord, k) * Float64(x) / Float64(wj)

# Unweighted ±1 projections normalized by `sqrt(N)` so `E[(Δp_k)²] = RMS(Δx)²`.
# ClimaCore's `sum` integrates against `WJ` (~160× larger at model top than in
# the boundary layer on stretched grids); dividing by `WJ` cancels it for equal
# per-node sensitivity, and `sum(1 / WJ) == N`.
function projections(x)
    coords = Fields.coordinate_field(axes(x))
    wj = Fields.local_geometry_field(axes(x)).WJ
    scale = sqrt(sum(lazy(inv ∘ Float64, wj)))
    return [
        sum(lazy(projection_term, coords, x, wj, k)) / scale
        for k in 1:N_PROJECTIONS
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

worst_difference(::Nothing, b::Number, base_scale; eps_factor) =
    (NaN, tolerance(max(base_scale, abs(b)); eps_factor), "", Float64(b), NaN)
worst_difference(::Nothing, _, base_scale; eps_factor) =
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
        base_scale = get(ref, "mean_abs", 0.0)
        for (stat, ref_val) in ref
            diff, tol, at, ref_v, comp_v = worst_difference(
                get(computed[var], stat, nothing),
                ref_val,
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

compare_statistics(computed, reference; eps_factor = DEFAULT_EPS_FACTOR) =
    filter(c -> !(c.diff ≤ c.tol), statistic_changes(computed, reference; eps_factor))

# Pick the newest baseline commit whose `Main-Commit` is an ancestor of
# `base_ref`, so mid-build merges to `main` do not break in-flight PRs.
function find_baseline_commit(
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
    for line in readlines(
        `git -C $repo_dir log --format="%H%x09%(trailers:key=Main-Commit,valueonly,separator=%x20)" $ref_branch`,
    )
        parts = split(line, '\t'; limit = 2)
        length(parts) == 2 || continue
        tokens = split(strip(parts[2]))
        isempty(tokens) && continue
        if success(
            `git -C $repo_dir merge-base --is-ancestor $(tokens[1]) $base_ref`,
        )
            return String(strip(parts[1]))
        end
    end
    return nothing
end

function format_job_markdown(job_id, baseline, failures)
    io = IOBuffer()
    short_sha = baseline[1:min(10, end)]
    println(
        io,
        "#### `$job_id` (baseline `$short_sha`)\n\n| Variable | Statistic | Ref | Computed | Diff | Tol | Ratio |\n|---|---|---:|---:|---:|---:|---:|",
    )
    sorted = sort(
        failures;
        by = c -> isnan(c.diff / c.tol) ? -Inf : -(c.diff / c.tol),
    )
    for f in sorted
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
                f.diff / f.tol,
            ),
        )
    end
    println(io)
    return String(take!(io))
end

function append_annotation(body)
    (isempty(body) || !haskey(ENV, "BUILDKITE")) && return
    try
        open(
            `buildkite-agent annotate --append --style warning --context reference-statistics`,
            "w",
        ) do io
            write(io, body)
        end
    catch err
        @warn "buildkite-agent annotate failed" exception = err
    end
end

"""
    check_job_statistics(stats; job_id, repo_dir, ref_branch, base_ref, eps_factor)

Compare `stats` against `<job_id>.toml` on `ref_branch` at the PR's merge-base
with `base_ref`. On drift, log the diff and append a Markdown table to the
Buildkite annotation (report-only).
"""
function check_job_statistics(
    stats;
    job_id,
    repo_dir = dirname(@__DIR__),
    ref_branch = "origin/reproducibility-references",
    base_ref = "origin/main",
    eps_factor = DEFAULT_EPS_FACTOR,
)
    merge_base = try
        readchomp(`git -C $repo_dir merge-base $base_ref HEAD`)
    catch
        return nothing
    end
    baseline = find_baseline_commit(repo_dir; base_ref = merge_base, ref_branch)
    isnothing(baseline) && return nothing

    ref_toml = try
        read(`git -C $repo_dir show $(baseline):$(job_id).toml`, String)
    catch
        @info "No baseline reference statistics for `$job_id` at `$(baseline[1:min(10, end)])`."
        return nothing
    end
    reference = TOML.parse(ref_toml)
    failures = compare_statistics(stats, reference; eps_factor)
    if isempty(failures)
        @info "Reference statistics of `$job_id` match baseline `$(baseline[1:min(10, end)])`."
        return failures
    end

    md = format_job_markdown(job_id, baseline, failures)
    @error "Reference statistics of `$job_id` drifted.\n$md"
    append_annotation(md)
    return failures
end

end # module

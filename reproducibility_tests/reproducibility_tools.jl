import ClimaCore: InputOutput, Fields, Geometry
import ClimaComms
import OrderedCollections
import PrettyTables
import Test: @testset, @test, @test_broken

include("reproducibility_utils.jl")

# ────────────────────────────────────────────────────────────────────
# RMS result type alias (used throughout)
# ────────────────────────────────────────────────────────────────────

"""
Named-tuple type for per-variable RMS comparison results.
"""
const RMSResult = @NamedTuple{
    rms_diff::Float64,
    data_scale::Float64,
    relative_rms::Float64,
    n_points::Int,
}

# ────────────────────────────────────────────────────────────────────
# Physical variable metadata (labels + units in one place)
# ────────────────────────────────────────────────────────────────────

"""
Property-chain keys of the prognostic fields that make up the grid-mean wind:
horizontal components at cell centers and the vertical component at cell faces.
"""
const WIND_VECTOR_FIELDS = ("c.uₕ", "f.u₃")

"""
Key of the comparison variable that combines [`WIND_VECTOR_FIELDS`](@ref).
"""
const WIND_VARIABLE = "u"

"""
    PHYSICAL_VAR_METADATA

Constant mapping comparison-variable names (see [`comparison_variable`](@ref))
to `(label, unit)` tuples for human-readable table output. Add entries here
when new prognostic variables are introduced.
"""
const PHYSICAL_VAR_METADATA =
    Dict{String, NamedTuple{(:label, :unit), Tuple{String, String}}}(
        "c.ρ" => (label = "ρ (density)", unit = "kg/m³"),
        "c.ρe_tot" => (label = "ρe_tot (total energy density)", unit = "J/m³"),
        "c.ρq_tot" => (label = "ρq_tot (total moisture density)", unit = "kg/m³"),
        "c.ρq_lcl" => (label = "ρq_lcl (cloud liquid density)", unit = "kg/m³"),
        "c.ρq_icl" => (label = "ρq_icl (cloud ice density)", unit = "kg/m³"),
        "c.ρq_rai" => (label = "ρq_rai (rain water density)", unit = "kg/m³"),
        "c.ρq_sno" => (label = "ρq_sno (snow water density)", unit = "kg/m³"),
        "c.ρn_lcl" => (label = "ρn_lcl (cloud droplet number)", unit = "1/m³"),
        "c.ρn_rai" => (label = "ρn_rai (rain droplet number)", unit = "1/m³"),
        WIND_VARIABLE => (label = "u (wind vector)", unit = "m/s"),
        "c.ρtke" => (label = "ρtke (subgrid TKE density)", unit = "J/m³"),
        "c.sgsʲs.1.ρa" => (label = "ρaʲ (updraft ρa)", unit = "kg/m³"),
        "c.sgsʲs.1.mse" => (label = "mseʲ (updraft moist static energy)", unit = "J/kg"),
        "c.sgsʲs.1.q_tot" => (label = "q_totʲ (updraft total moisture)", unit = "kg/kg"),
        "c.sgsʲs.1.q_lcl" => (label = "q_lclʲ (updraft cloud liquid)", unit = "kg/kg"),
        "c.sgsʲs.1.q_icl" => (label = "q_iclʲ (updraft cloud ice)", unit = "kg/kg"),
        "c.sgsʲs.1.q_rai" => (label = "q_raiʲ (updraft rain)", unit = "kg/kg"),
        "c.sgsʲs.1.q_sno" => (label = "q_snoʲ (updraft snow)", unit = "kg/kg"),
        "f.sgsʲs.1.u₃" => (label = "u₃ʲ (updraft vert. wind)", unit = "m/s"),
    )

"""
    PHYSICAL_SCALE_FLOORS

Lower bounds on the data scale used in the tolerance, in the units of
[`PHYSICAL_VAR_METADATA`](@ref). A velocity that is small because large terms
cancel (vertical velocity, or any wind in a state at rest) carries roundoff
noise set by those terms rather than by its own magnitude, so its tolerance is
based on a characteristic wind speed whenever the field itself is smaller.
"""
const PHYSICAL_SCALE_FLOORS =
    Dict{String, Float64}(WIND_VARIABLE => 1.0, "f.sgsʲs.1.u₃" => 1.0)

"""
    physical_scale_floor(key) -> Float64

Look up the data-scale floor for a comparison variable, falling back to zero.
"""
physical_scale_floor(key::String) = get(PHYSICAL_SCALE_FLOORS, key, 0.0)

"""
Suffix that `Fields.property_chains` appends to the key of a vector field for
each of its components.
"""
const VECTOR_COMPONENT_SUFFIX = r"\.components\.data\.\d+$"

"""
    prop_chain_key(prop_chain) -> String

Convert a ClimaCore property-chain tuple (e.g. `(:c, :ρq_tot)`) to a
dot-separated string key (e.g. `"c.ρq_tot"`) that matches the format
used in [`PHYSICAL_VAR_METADATA`](@ref).
"""
prop_chain_key(pc) = join(string.(pc), ".")

"""
    comparison_variable(key) -> String

Map the property-chain key of a scalar array (as returned by [`to_dict`](@ref))
to the variable it is compared under. A scalar field is its own variable. The
components of a vector field are compared together under the key of that
field, and the fields in [`WIND_VECTOR_FIELDS`](@ref) are further combined into
the single variable [`WIND_VARIABLE`](@ref), so that each wind component is
judged against the magnitude of the whole wind vector.
"""
function comparison_variable(key::String)
    vector_key = replace(key, VECTOR_COMPONENT_SUFFIX => "")
    return vector_key in WIND_VECTOR_FIELDS ? WIND_VARIABLE : vector_key
end

"""
    comparison_groups(keys) -> OrderedDict{String, Vector{String}}

Group property-chain keys by [`comparison_variable`](@ref), in sorted order.
"""
function comparison_groups(keys)
    groups = OrderedCollections.OrderedDict{String, Vector{String}}()
    for key in sort!(collect(String, keys))
        push!(get!(groups, comparison_variable(key), String[]), key)
    end
    return groups
end

"""
Look up the human-readable label for a comparison-variable key, falling back to the key itself.
"""
function physical_var_label(key::String)
    if haskey(PHYSICAL_VAR_METADATA, key)
        return PHYSICAL_VAR_METADATA[key].label
    else
        @warn "No metadata entry for prognostic variable `$key`. Please add an entry to PHYSICAL_VAR_METADATA in reproducibility_tools.jl." maxlog =
            1
        return key
    end
end

"""
Look up the SI unit string for a property-chain key, falling back to `\"\"`.
"""
function physical_var_unit(key::String)
    if haskey(PHYSICAL_VAR_METADATA, key)
        return PHYSICAL_VAR_METADATA[key].unit
    else
        return ""
    end
end

# ────────────────────────────────────────────────────────────────────
# RMS comparison: computing differences between datasets
# ────────────────────────────────────────────────────────────────────

"""
    mean_square(arr)
    mean_square(computed_arr, reference_arr)

Mean of the squared values of `arr`, or of the squared differences between
`computed_arr` and `reference_arr`. Accumulated in `Float64` so that the
squares of small `Float32` values do not underflow.
"""
mean_square(arr) = sum(x -> abs2(Float64(x)), arr; init = 0.0) / length(arr)
mean_square(computed_arr, reference_arr) =
    mapreduce(
        (c, r) -> abs2(Float64(c) - Float64(r)),
        +,
        computed_arr,
        reference_arr;
        init = 0.0,
    ) / length(reference_arr)

"""
    compute_rms(;
        job_name::String,
        reference_keys::Vector{String},
        dict_computed::AbstractDict,
        dict_reference::AbstractDict,
    )

Compute the root-mean-square (RMS) difference between `dict_computed` and
`dict_reference` for each comparison variable formed from `reference_keys`
(see [`comparison_variable`](@ref)).

Returns an `OrderedDict{String, RMSResult}` mapping each variable to:

  - `rms_diff`     = √(mean((computed - reference)²))  [same units as field]
  - `data_scale`   = √(mean(reference²))                [same units as field]
  - `relative_rms` = rms_diff / data_scale              [dimensionless]
  - `n_points`     = number of values compared

The difference and the scale use the same norm, so a uniform relative
perturbation gives the same `relative_rms` whether a field is nonzero
everywhere or only in a few cells. For a variable with several component
arrays, the mean squares of the components are added, which makes `rms_diff`
and `data_scale` the RMS magnitudes of the vector difference and of the
reference vector.
"""
function compute_rms(;
    job_name::String,
    reference_keys::Vector{String},
    dict_computed::AbstractDict,
    dict_reference::AbstractDict,
    # Deprecated kwargs kept for call-site compat; ignored in favor of PHYSICAL_VAR_METADATA
    labels::AbstractDict = Dict{String, String}(),
    units::AbstractDict = Dict{String, String}(),
)
    results = OrderedCollections.OrderedDict{String, RMSResult}()

    groups = comparison_groups(reference_keys)
    n_keys = length(groups)
    display_names = Vector{String}(undef, n_keys)
    display_units = Vector{String}(undef, n_keys)
    rms_diffs = zeros(n_keys)
    data_scales = zeros(n_keys)
    relative_rmss = zeros(n_keys)

    for (i, (key, member_keys)) in enumerate(groups)
        n = sum(k -> length(dict_reference[k]), member_keys)

        # Data scale: RMS of the reference values
        data_scale = sqrt(sum(k -> mean_square(dict_reference[k]), member_keys))

        # RMS difference
        rms = sqrt(
            sum(member_keys) do k
                mean_square(dict_computed[k], dict_reference[k])
            end,
        )

        # Relative RMS (guard against zero data scale)
        rel = iszero(data_scale) ? rms : rms / data_scale

        rms_diffs[i] = rms
        data_scales[i] = data_scale
        relative_rmss[i] = rel
        display_names[i] = physical_var_label(key)
        display_units[i] = physical_var_unit(key)

        results[key] = (;
            rms_diff = rms,
            data_scale = data_scale,
            relative_rms = rel,
            n_points = n,
        )
    end

    _print_rms_table(
        job_name,
        display_names,
        display_units,
        rms_diffs,
        data_scales,
        relative_rmss,
    )
    return results
end

"""
    _print_rms_table(job_name, names, units, rms_diffs, data_scales, relative_rmss)

Print a formatted comparison table to stdout. Non-zero numeric values are
highlighted in red.
"""
function _print_rms_table(
    job_name,
    names,
    units,
    rms_diffs,
    data_scales,
    relative_rmss,
)
    header = ["Variable", "Unit", "RMS Diff", "Data Scale", "Relative RMS"]
    table_data = hcat(names, units, rms_diffs, data_scales, relative_rmss)

    hl_nonzero = PrettyTables.TextHighlighter(
        (data, i, j) -> j >= 3 && data[i, j] isa Number && data[i, j] > 0,
        PrettyTables.crayon"red bold",
    )
    @info "RMS comparison for `$job_name`"
    PrettyTables.pretty_table(
        table_data;
        column_labels = [header],
        formatters = [PrettyTables.fmt__printf("%.6e", 3:5)],
        highlighters = [hl_nonzero],
    )
end

# ────────────────────────────────────────────────────────────────────
# Tolerance and reproducibility testing
# ────────────────────────────────────────────────────────────────────

"""
    default_tolerance(data_scale; scale_floor = 0, eps_factor = 10, FT = Float32)

Return a physically meaningful tolerance for an RMS difference. Uses a standard
relative tolerance matching the field's data scale, bounded below by
`scale_floor`: `eps_factor * eps(FT) * max(data_scale, scale_floor)`.
(If that scale is strictly zero, falls back to `eps_factor * eps(FT)`).
"""
function default_tolerance(
    data_scale;
    scale_floor = 0,
    eps_factor = 10,
    FT = Float32,
)
    scale = max(data_scale, scale_floor)
    return iszero(scale) ? eps_factor * eps(FT) : eps_factor * eps(FT) * scale
end


"""
    test_reproducibility(;
        rms_results::AbstractDict,
        eps_factor = 10,
        FT = Float32,
    )

Test whether each variable's RMS difference is within tolerance. The data
scale of each variable is bounded below by [`physical_scale_floor`](@ref).

Returns an `OrderedDict{String, NamedTuple}` mapping each key to:
(reproducible::Bool, rms_diff::Float64, tolerance::Float64)
"""
function test_reproducibility(;
    rms_results::AbstractDict,
    eps_factor = 10,
    FT = Float32,
)
    results = OrderedCollections.OrderedDict{
        String,
        @NamedTuple{reproducible::Bool, rms_diff::Float64, tolerance::Float64}
    }()
    for (key, r) in rms_results
        scale_floor = physical_scale_floor(key)
        tol = default_tolerance(r.data_scale; scale_floor, eps_factor, FT)
        pass = r.rms_diff ≤ tol
        results[key] =
            (; reproducible = pass, rms_diff = r.rms_diff, tolerance = tol)
    end
    return results
end

# ────────────────────────────────────────────────────────────────────
# Dict conversion from HDF5 FieldVectors
# ────────────────────────────────────────────────────────────────────

"""
    _read_field_dict(file, name, comms_ctx; zero_fill = false)

Read the HDF5 `file` containing a FieldVector stored under `name` and
return a `Dict{String, AbstractArray}` keyed by property-chain strings.

Vector fields are converted to the local orthonormal basis, so their arrays
hold the physical components (`u`, `v`, `w`) rather than covariant components
that carry a factor of the local grid spacing.

If `zero_fill = true`, all arrays are filled with zeros (used for
placeholder comparisons when no reference exists).
"""
function _read_field_dict(
    file::String,
    name,
    comms_ctx;
    zero_fill::Bool = false,
)
    dict = Dict{String, AbstractArray}()
    reader = InputOutput.HDF5Reader(file, comms_ctx)
    Y = InputOutput.read_field(reader, name)
    Base.close(reader)
    scalar_chains = filter(pc -> !(:components in pc), Fields.property_chains(Y))
    vector_chains = unique(
        map(
            pc -> pc[1:(findfirst(==(:components), pc) - 1)],
            filter(pc -> :components in pc, Fields.property_chains(Y)),
        ),
    )
    for prop_chain in scalar_chains
        field = Fields.single_field(Y, prop_chain)
        dict[prop_chain_key(prop_chain)] = vec(Array(parent(field)))
    end
    for vector_chain in vector_chains
        vector_field = foldl(getproperty, vector_chain; init = Y)
        local_vector = Fields.FieldVector(;
            vector = Geometry.LocalVector.(vector_field),
        )
        for prop_chain in Fields.property_chains(local_vector)
            component_chain = (vector_chain..., prop_chain[2:end]...)
            field = Fields.single_field(local_vector, prop_chain)
            dict[prop_chain_key(component_chain)] = vec(Array(parent(field)))
        end
    end
    zero_fill && foreach(arr -> fill!(arr, 0), values(dict))
    return dict
end

"""
    to_dict(file, name, comms_ctx)

Convert an HDF5 prognostic-state file into a `Dict{String, AbstractArray}`.
"""
to_dict(file::String, name, comms_ctx) =
    _read_field_dict(file, name, comms_ctx)

"""
    zero_dict(file, name, comms_ctx)

Return a zero-filled dict with the same structure as the field in `file`.
"""
zero_dict(file::String, name, comms_ctx) =
    _read_field_dict(file, name, comms_ctx; zero_fill = true)

"""
    similar_dicts(a::Dict, b::Dict)
    similar_dicts(vec::Vector{<:Dict}, b::Dict)

Return `true` if dicts share the same keys and value lengths.
"""
similar_dicts(v::Vector{<:Dict}, dict::Dict) =
    all(d -> similar_dicts(d, dict), v)
function similar_dicts(a::Dict, b::Dict)
    keys(a) == keys(b) || return false
    all(k -> length(a[k]) == length(b[k]), keys(a)) || return false
    return true
end

"""
    error_if_dissimilar_dicts(dicts, dict)

Error with a helpful message if any dict in `dicts` has different keys or
value dimensions than `dict`.
"""
function error_if_dissimilar_dicts(dicts, dict)
    if !similar_dicts(dicts, dict)
        println("Dictionaries assembled in the reproducibility tests are ")
        println("not similar, and cannot be compared.")
        foreach(dicts) do d
            if !similar_dicts(d, dict)
                println("Reference keys: ", keys(d))
                println("Computed keys:  ", keys(dict))
                if keys(d) == keys(dict)
                    println("Mismatched array lengths detected.")
                end
            end
        end
        msg = "\nPlease find\n"
        msg *= "`reproducibility_tests/README.md` and read the section\n\n"
        msg *= "  `How to merge PRs that break reproducibility tests`\n\n"
        msg *= "for how to merge this PR."
        error(msg)
    end
end

"""
    no_comparison_error(dirs, non_existent_files)

Error with a message guiding the PR author to increment the reference
counter when expected reference files are missing.
"""
function no_comparison_error(dirs, non_existent_files)
    msg = """


    Pull request author:
        It seems that a new dataset,

    dataset file(s):`$(non_existent_files)`,

        was created, or the name of the dataset
        has changed. Please increment the reference
        counter in `reproducibility_tests/ref_counter.jl`.

        If this is not the case, then please
        open an issue with a link pointing to this
        PR and build.

    For more information, please find
    `reproducibility_tests/README.md` and read the section

      `How to merge PRs that break reproducibility tests`

    for how to merge this PR.

    """
    for dir in dirs
        msg *= "Files in dir $dir\n"
        for file in all_files_in_dir(dir)
            msg *= "     $file\n"
        end
    end
    error(msg)
end

# ────────────────────────────────────────────────────────────────────
# Core comparison: computing and exporting RMS differences
# ────────────────────────────────────────────────────────────────────

"""
    reproducibility_results(comms_ctx; job_id, data_file_computed, ...)

Compare the prognostic state in `data_file_computed` against reference
datasets stored on the cluster.

Returns `(dirs, rms_results_vec, how)` where `how` is one of
`:skipped`, `:no_comparable_dirs`, `:successful_comparison`.
"""
function reproducibility_results(
    comms_ctx;
    job_id::String,
    data_file_computed::String,
    n::Int = 10,
    name::String,
    save_dir::String = "/resnick/scratch/esm/slurm-buildkite-teja/climaatmos-main",  # TEMPORARY: using slurm-buildkite-teja while there are cluster issues
    ref_counter_PR::Int = read_ref_counter(
        joinpath(@__DIR__, "ref_counter.jl"),
    ),
    reference_filename::String = "prog_state.hdf5",
    skip::Bool = !haskey(ENV, "BUILDKITE_COMMIT"),
)
    dirs = String[]

    skip && return (
        dirs,
        [zero_rms_results(data_file_computed, name, comms_ctx)],
        :skipped,
    )

    dirs =
        latest_comparable_dirs(; n, root_dir = save_dir, ref_counter_PR, skip)
    isempty(dirs) && return (
        dirs,
        [zero_rms_results(data_file_computed, name, comms_ctx)],
        :no_comparable_dirs,
    )

    data_file_references =
        map(p -> joinpath(p, job_id, reference_filename), dirs)

    non_existent_files = filter(x -> !isfile(x), data_file_references)
    isempty(non_existent_files) || no_comparison_error(dirs, non_existent_files)

    dict_computed_solution = to_dict(data_file_computed, name, comms_ctx)
    dict_reference_solutions =
        map(ds -> to_dict(ds, name, comms_ctx), data_file_references)
    reference_keys = keys(first(dict_reference_solutions))

    error_if_dissimilar_dicts(dict_reference_solutions, dict_computed_solution)

    rms_results_vec =
        map(zip(dirs, dict_reference_solutions)) do (p, dict_ref)
            compute_rms(;
                job_name = string(job_id, "_", basename(p)),
                reference_keys = collect(string.(reference_keys)),
                dict_computed = dict_computed_solution,
                dict_reference = dict_ref,
            )
        end
    return (dirs, rms_results_vec, :successful_comparison)
end

"""
    zero_rms_results(file, name, comms_ctx)

Return a zero-valued RMS result dict for all property chains in `file`.
Used as a placeholder when no comparison is possible.
"""
function zero_rms_results(file, name, comms_ctx)
    zd = zero_dict(file, name, comms_ctx)
    results = OrderedCollections.OrderedDict{String, RMSResult}()
    for (key, member_keys) in comparison_groups(keys(zd))
        results[key] = (;
            rms_diff = 0.0,
            data_scale = 0.0,
            relative_rms = 0.0,
            n_points = sum(k -> length(zd[k]), member_keys),
        )
    end
    return results
end

"""
    export_reproducibility_results(field_vec, comms_ctx; job_id, computed_dir, ...)

Export the prognostic state to HDF5, compare against references, and write
RMS comparison results to `computed_rms_<commit>.dat` files.

Returns `(data_file_computed, rms_results_vec, dirs, how)`.
"""
function export_reproducibility_results(
    field_vec::Fields.FieldVector,
    comms_ctx::ClimaComms.AbstractCommsContext;
    job_id::String,
    computed_dir::String,
    save_dir::String = "/resnick/scratch/esm/slurm-buildkite-teja/climaatmos-main",  # TEMPORARY: using slurm-buildkite-teja while there are cluster issues
    name::String = "Y",
    reference_filename = "prog_state.hdf5",
    computed_filename = "prog_state.hdf5",
    n::Int = 10,
    ref_counter_PR::Int = read_ref_counter(
        joinpath(@__DIR__, "ref_counter.jl"),
    ),
    skip::Bool = !haskey(ENV, "BUILDKITE_COMMIT"),
    repro_folder = "reproducibility_bundle",
)
    repro_dir = joinpath(computed_dir, repro_folder)
    data_file_computed = joinpath(repro_dir, computed_filename)

    mkpath(repro_dir)
    hdfwriter = InputOutput.HDF5Writer(data_file_computed, comms_ctx)
    InputOutput.write!(hdfwriter, field_vec, name)
    Base.close(hdfwriter)
    @info "Reproducibility: File $data_file_computed exported"

    (dirs, rms_results_vec, how) = reproducibility_results(
        comms_ctx;
        job_id,
        data_file_computed,
        n,
        name,
        reference_filename,
        save_dir = save_dir,
        ref_counter_PR,
        skip,
    )

    commit_shas = readdir(save_dir)
    for (rms_results, dir) in zip(rms_results_vec, dirs)
        commit_hash = commit_sha_from_dir(commit_shas, dir)
        rms_file = joinpath(repro_dir, "computed_rms_$commit_hash.dat")
        open(rms_file, "w") do io
            print(io, rms_results)
        end
    end
    return (data_file_computed, rms_results_vec, dirs, how)
end

"""
    commit_sha_from_rms_file(file)

Extract the commit SHA from a filename of the form `computed_rms_<sha>.dat`.
"""
function commit_sha_from_rms_file(file)
    filename = basename(file)
    if startswith(filename, "computed_rms_") && endswith(filename, ".dat")
        return replace(filename, "computed_rms_" => "", ".dat" => "")
    else
        error("File $file does not follow correct format (expected computed_rms_*.dat).")
    end
end

# ────────────────────────────────────────────────────────────────────
# Reporting: printing results and determining pass/fail
# ────────────────────────────────────────────────────────────────────

"""
    report_reproducibility_results(
        sources, rms_results_vec;
        n_pass_limit = 5,
        test_broken_report_flakiness,
        FT = Float32,
        eps_factor = 10,
    )

Print a per-reference table of RMS differences and a summary table,
then determine reproducibility status.

Returns one of:

  - `:reproducible`            — passes tolerance for enough references
  - `:not_reproducible`        — fails tolerance
  - `:not_yet_reproducible`    — flaky/broken test that still fails
  - `:now_reproducible`        — flaky test that now passes
"""
function report_reproducibility_results end

# Default to stdout
report_reproducibility_results(
    sources::Vector{String},
    rms_results_vec::Vector;
    n_pass_limit = 5,
    test_broken_report_flakiness,
    FT = Float32,
    eps_factor = 10,
) = report_reproducibility_results(
    stdout,
    sources,
    rms_results_vec;
    n_pass_limit,
    test_broken_report_flakiness,
    FT,
    eps_factor,
)

function report_reproducibility_results(
    io::IO,
    sources::Vector{String},
    rms_results_vec::Vector;
    n_pass_limit = 5,
    test_broken_report_flakiness,
    FT = Float32,
    eps_factor = 10,
)
    status_emoji(pass) =
        if test_broken_report_flakiness
            pass ? "🟢" : "🟡"
        else
            pass ? "🟢" : "🔴"
        end

    n_passes = 0
    per_source_pass = Vector{Bool}(undef, length(sources))

    for (idx, (source, rms_results)) in
        enumerate(zip(sources, rms_results_vec))
        repro = test_reproducibility(; rms_results, eps_factor, FT)

        all_pass = all(r -> r.reproducible, values(repro))
        per_source_pass[idx] = all_pass
        all_pass && (n_passes += 1)

        # Per-variable detail table
        variables = collect(keys(rms_results))
        nv = length(variables)

        header = [
            "Variable",
            "Unit",
            "RMS Diff",
            "Data Scale",
            "Tolerance",
            "Status",
        ]
        table_data = Matrix{Any}(undef, nv, 6)
        for (i, var) in enumerate(variables)
            r = rms_results[var]
            t = repro[var]
            table_data[i, 1] = physical_var_label(var)
            table_data[i, 2] = physical_var_unit(var)
            table_data[i, 3] = r.rms_diff
            table_data[i, 4] = r.data_scale
            table_data[i, 5] = t.tolerance
            table_data[i, 6] = status_emoji(t.reproducible)
        end

        println(io, "\n── Reference: $(basename(source)) ──")
        PrettyTables.pretty_table(
            io,
            table_data;
            column_labels = [header],
            formatters = [PrettyTables.fmt__printf("%.4e", 3:5)],
        )
    end

    # Summary table (reuses cached per_source_pass — no recomputation)
    n_comparisons = length(rms_results_vec)
    n_not = n_comparisons - n_passes

    summary_data = hcat(
        map(basename, sources),
        map(status_emoji, per_source_pass),
    )
    println(io, "\n── Summary ──")
    PrettyTables.pretty_table(
        io,
        summary_data;
        column_labels = [["Source", "Status"]],
    )

    println(io, "   n_comparisons               = $n_comparisons")
    println(io, "   n_times_reproducible        = $n_passes")
    println(io, "   n_times_not_reproducible    = $n_not")
    println(io, "   n_pass_limit                = $n_pass_limit")
    println(io, "   FT                          = $FT")
    println(io, "   eps_factor                  = $eps_factor")
    println(
        io,
        "   test_broken_report_flakiness = $test_broken_report_flakiness",
    )

    # Determine overall result
    if test_broken_report_flakiness && n_passes ≥ n_pass_limit
        return :now_reproducible
    elseif test_broken_report_flakiness
        return :not_yet_reproducible
    else
        if n_passes ≥ n_pass_limit || n_passes == n_comparisons
            return :reproducible
        else
            return :not_reproducible
        end
    end
end

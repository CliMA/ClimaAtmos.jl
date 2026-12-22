"""
    JacobianAlgorithm

Strategy for approximating and solving with the matrix ``∂R/∂Y``, where ``R(Y)``
denotes the residual of an implicit step with the state ``Y``. The
implementations are [`BlockTridiagonalJacobian`](@ref) (default), which couples
tridiagonal upwind vertical-advection scalar diagonals with the acoustic-gravity
blocks inside an interleaved `B×B` block-tridiagonal column solve, and
[`ManualSparseJacobian`](@ref), whose sparse blocks come from analytically derived
tendency derivatives solved via `BlockArrowheadSolve` with `-I` scalar diagonals.

An implementation defines 3 methods:

  - `jacobian_cache(alg::JacobianAlgorithm, Y, atmos)`: allocate the cache used
    to store and invert the Jacobian.
  - `update_jacobian!(alg::JacobianAlgorithm, cache, Y, p, dtγ, t)`: update the
    approximation ``W ≈ ∂R/∂Y = dtγ⋅∂Yₜ/∂Y − I``.
  - `invert_jacobian!(alg::JacobianAlgorithm, cache, ΔY, R)`: solve
    ``W⋅ΔY = R`` for ``ΔY``.

An algorithm whose scalar diagonal blocks are not `-I` may also override the
optional method `restores_pressure_work(alg::JacobianAlgorithm)` (defaults to
`false`).

See [Implicit Solver](@ref) for additional background information.
"""
abstract type JacobianAlgorithm end

# Mutable (with const fields) for the same compile-time reason as `AtmosCache`.

"""
    Jacobian(alg, Y, atmos)

Wrapper for a [`JacobianAlgorithm`](@ref) and its cache, which it uses to update
and invert the Jacobian. ClimaTimeSteppers.jl interacts with it through
`update_jacobian!` (before each linear solve) and `LinearAlgebra.ldiv!` (each
linear solve).
"""
mutable struct Jacobian{A <: JacobianAlgorithm, C}
    const alg::A
    const cache::C
end
Jacobian(alg, Y, atmos) = Jacobian(alg, jacobian_cache(alg, Y, atmos))

# ClimaTimeSteppers.jl calls zero(jac_prototype) to initialize the Jacobian, but
# we don't need to allocate a second Jacobian for this.
Base.zero(jacobian::Jacobian) = jacobian

# ClimaTimeSteppers.jl calls this to set the Jacobian before each linear solve.
NVTX.@annotate function update_jacobian!(jacobian, Y, p, dtγ, t)
    return update_jacobian!(jacobian.alg, jacobian.cache, Y, p, eltype(Y)(dtγ), t)
end

# ClimaTimeSteppers.jl calls this to perform each linear solve.
NVTX.@annotate LinearAlgebra.ldiv!(
    ΔY::Fields.FieldVector,
    jacobian::Jacobian,
    R::Fields.FieldVector,
) = invert_jacobian!(jacobian.alg, jacobian.cache, ΔY, R)

"""
    first_column_block_arrays(alg, Y, p, dtγ, t)

Return a `Dict` that maps pairs of scalar field names `(row_name, col_name)` to
the stored wave-core blocks evaluated in the first column of `Y`. For
`BlockTridiagonalJacobian`, these are the acoustic blocks before transport
assembly and condensate elimination: the scalar diagonals are still `-I`.
Only the blocks stored by the sparsity structure are included; band-matrix
blocks are converted to dense arrays, while constant blocks (such as `-I`) are
returned as-is. Used to compare the Jacobian with finite differences in tests.
"""
function first_column_block_arrays(alg::JacobianAlgorithm, Y, p, dtγ, t)
    scalar_names = scalar_field_names(Y)
    column_Y = first_column_view(Y)
    column_p = first_column_view(p)
    column_cache = jacobian_cache(alg, column_Y, p.atmos)

    update_jacobian!(alg, column_cache, column_Y, column_p, dtγ, t)
    column_∂R_∂Y = column_cache.matrix

    block_arrays = Dict()
    for block_key in Iterators.product(scalar_names, scalar_names)
        block_key in keys(column_∂R_∂Y) || continue
        block_value = Base.materialize(column_∂R_∂Y[block_key])
        block_arrays[block_key] =
            block_value isa Fields.Field ?
            MatrixFields.column_field2array(block_value) : block_value
    end
    return block_arrays
end

# Tuple that contains the components of a generic object.
components(x) = ntuple(i -> getfield(x, i), Val(fieldcount(typeof(x))))

# Analogue of map that applies a function to each component of a generic object.
# Aside from some special cases, this assumes that the object's type has a
# default constructor (one that does not need any type parameters).
map_components(f::F, x::Union{Tuple, NamedTuple}) where {F} = unrolled_map(f, x)
map_components(f::F, x) where {F} =
    typeof(x).name.wrapper(unrolled_map(f, components(x))...)

# Determines whether there is at least one DataLayout within an object.
contains_data_layout(::DataLayouts.DataLayout) = true
contains_data_layout(x) = unrolled_any(contains_data_layout, components(x))

"""
    first_column_view(x)

Return a view of the first column of every `DataLayout` within `x`, leaving
non-field components unchanged.

DSS buffers (`DSSBuffer`s and `MultiDSSBuffer`s) are replaced by `nothing`,
since they are not needed in a single column. Used to build single-column
states and caches for `first_column_block_arrays`.
"""
first_column_view(x::DataLayouts.DataLayout) = Fields.column(x, 1, 1, 1)
first_column_view(x::Fields.Field) = Fields.column(x, 1, 1, 1)
first_column_view(x::Fields.FieldVector) = Fields.column(x, 1, 1, 1)
first_column_view(x::Topologies.DSSBuffer) = nothing
first_column_view(x::Topologies.MultiDSSBuffer) = nothing
first_column_view(x) =
    contains_data_layout(x) ? map_components(first_column_view, x) : x

"""
    scalar_field_names(field_vector)

Return an iterator over the `FieldName`s of all scalar fields in
`field_vector`, i.e. of the fields whose element type is the floating-point
type of the `FieldVector`. Vector-valued fields are split into their scalar
components.
"""
scalar_field_names(field_vector) =
    MatrixFields.filtered_names(field_vector) do x
        x isa Fields.Field && eltype(x) == eltype(field_vector)
    end

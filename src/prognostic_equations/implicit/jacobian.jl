"""
    JacobianAlgorithm

Strategy for computing the matrix ``∂R/∂Y``, where ``R(Y)`` denotes the
residual of an implicit step with the state ``Y``.

Subtypes:

  - [`ManualSparseJacobian`](@ref): sparse blocks from analytically derived
    tendency derivatives.
  - [`AutoDenseJacobian`](@ref): dense column matrices from forward-mode
    automatic differentiation.
  - [`AutoSparseJacobian`](@ref): sparse blocks from forward-mode automatic
    differentiation with matrix coloring.

Concrete implementations of this abstract type should define 3 methods:

  - `jacobian_cache(alg::JacobianAlgorithm, Y, atmos; [verbose])`: allocate the
    cache used to store and invert the Jacobian.
  - `update_jacobian!(alg::JacobianAlgorithm, cache, Y, p, dtγ, t)`: update the
    cached entries of ``∂R/∂Y = dtγ⋅∂Yₜ/∂Y − I``.
  - `invert_jacobian!(alg::JacobianAlgorithm, cache, ΔY, R)`: solve
    ``(∂R/∂Y)⋅ΔY = R`` for ``ΔY``.

To facilitate debugging, concrete implementations should also define
`first_column_block_arrays(alg::JacobianAlgorithm, Y, p, dtγ, t)`.

See [Implicit Solver](@ref) for additional background information.
"""
abstract type JacobianAlgorithm end

"""
    SparseJacobian

Abstract subtype of [`JacobianAlgorithm`](@ref) for algorithms that store
``∂R/∂Y`` as a sparse `MatrixFields.FieldMatrix`.

Subtypes:

  - [`ManualSparseJacobian`](@ref): entries from analytically derived derivatives.
  - [`AutoSparseJacobian`](@ref): entries from automatic differentiation.
"""
abstract type SparseJacobian <: JacobianAlgorithm end

# Mutable (with const fields) for the same compile-time reason as `AtmosCache`.

"""
    Jacobian(alg, Y, atmos; [verbose], [krylov])

Wrapper for a [`JacobianAlgorithm`](@ref) and its cache, which it uses to update
and invert the Jacobian. ClimaTimeSteppers.jl interacts with it through
`update_jacobian!` (before each linear solve) and `LinearAlgebra.ldiv!` (each
linear solve). The optional `verbose` flag specifies whether debugging
information should be printed during initialization. With `krylov = true`, the
cache also holds two state-sized work vectors for the preconditioner solves of a
Krylov method, which pass flat vectors.
"""
mutable struct Jacobian{A <: JacobianAlgorithm, C}
    const alg::A
    const cache::C
end
function Jacobian(alg, Y, atmos; verbose = false, krylov = false)
    krylov_cache = krylov ? (; ΔY_krylov = similar(Y), R_krylov = similar(Y)) : (;)
    cache = (; jacobian_cache(alg, Y, atmos; verbose)..., krylov_cache...)
    return Jacobian(alg, cache)
end

# Ignore the verbose flag in jacobian_cache when it is not needed.
jacobian_cache(alg, Y, atmos; verbose) =
    jacobian_cache(alg, Y, atmos)

# ClimaTimeSteppers.jl calls zero(jac_prototype) to initialize the Jacobian, but
# we don't need to allocate a second Jacobian for this (in particular, the exact
# Jacobian can be very expensive to allocate).
Base.zero(jacobian::Jacobian) = jacobian

# ClimaTimeSteppers.jl calls this to set the Jacobian before each linear solve.
NVTX.@annotate function update_jacobian!(jacobian, Y, p, dtγ, t)
    # The Jacobian reads the 1M tendencies that the stage hooks deferred.
    ensure_1m_tendencies!(Y, p)
    return update_jacobian!(jacobian.alg, jacobian.cache, Y, p, eltype(Y)(dtγ), t)
end

# ClimaTimeSteppers.jl calls this to perform each linear solve.
NVTX.@annotate LinearAlgebra.ldiv!(
    ΔY::Fields.FieldVector,
    jacobian::Jacobian,
    R::Fields.FieldVector,
) = invert_jacobian!(jacobian.alg, jacobian.cache, ΔY, R)

# This is called by Krylov.jl from inside ClimaTimeSteppers.jl. See
# https://github.com/JuliaSmoothOptimizers/Krylov.jl/issues/605 for a related
# issue that requires the same workaround.
function LinearAlgebra.ldiv!(
    ΔY::AbstractVector,
    jacobian::Jacobian,
    R::AbstractVector,
)
    hasproperty(jacobian.cache, :ΔY_krylov) || error(
        "Solving with flat vectors requires a `Jacobian` constructed with \
         `krylov = true`",
    )
    (; ΔY_krylov, R_krylov) = jacobian.cache
    R_krylov .= R
    LinearAlgebra.ldiv!(ΔY_krylov, jacobian, R_krylov)
    ΔY .= ΔY_krylov
end

"""
    first_column_block_arrays(alg, Y, p, dtγ, t)

Return a `Dict` that maps pairs of scalar field names `(row_name, col_name)` to
the corresponding blocks of ``∂R/∂Y``, evaluated in the first column of `Y`.
Only the blocks stored by the sparsity structure are included; band-matrix
blocks are converted to dense arrays, while constant blocks (such as `-I`) are
returned as-is. This defines a standardized format for comparing different
types of Jacobians in tests and debugging plots.
"""
function first_column_block_arrays(alg::SparseJacobian, Y, p, dtγ, t)
    # Evaluate the deferred 1M tendencies and the updraft sedimentation rate on
    # all columns, which the single-column update reads.
    ensure_1m_tendencies!(Y, p)
    set_updraft_sedimentation_rate!(Y, p)
    scalar_names = scalar_field_names(Y)
    column_Y = first_column_view(Y)
    column_p = first_column_view(p)
    column_cache = jacobian_cache(alg, column_Y, p.atmos; verbose = false)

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
"""
    first_column_rescaling_arrays(Y, p, t)

Return a `Dict` that maps pairs of scalar field names `(row_name, col_name)` to
arrays whose `(i, j)` entry is `Yₜ_col[j] / Yₜ_row[i]`, evaluated from the
implicit tendency in the first column of `Y`. Used to rescale the block arrays
from `first_column_block_arrays` into comparable relative units.
"""
function first_column_rescaling_arrays(Y, p, t)
    # Evaluate the deferred 1M tendencies and the updraft sedimentation rate on
    # all columns, which the single-column `implicit_tendency!` reads.
    ensure_1m_tendencies!(Y, p)
    set_updraft_sedimentation_rate!(Y, p)
    scalar_names = scalar_field_names(Y)
    column_Y = first_column_view(Y)
    column_p = first_column_view(p)
    column_Yₜ = similar(column_Y)

    implicit_tendency!(column_Yₜ, column_Y, column_p, t)

    rescaling_arrays = Dict()
    for block_key in Iterators.product(scalar_names, scalar_names)
        (block_row_name, block_column_name) = block_key
        block_row_Yₜ_values =
            vec(parent(MatrixFields.get_field(column_Yₜ, block_row_name)))
        block_column_Yₜ_values =
            vec(parent(MatrixFields.get_field(column_Yₜ, block_column_name)))
        safe_inverse = x -> iszero(x) || issubnormal(x) ? zero(x) : inv(x)
        rescaling_arrays[block_key] =
            Array(safe_inverse.(block_row_Yₜ_values) .* block_column_Yₜ_values')
    end
    return rescaling_arrays
end

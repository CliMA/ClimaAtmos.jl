import UnrolledUtilities: unrolled_flatten, unrolled_foreach, unrolled_map, unrolled_reduce
import ClimaCore: DataLayouts, Operators

@inline _band_diag(row::TridiagonalMatrixRow) = row.entries[2]
@inline _band_diag(row::DiagonalMatrixRow) = row.entries[1]

"""
    _WaterCoupledSolve(species_names, qt_name, n_iters)

`MatrixFields.FieldMatrixSolverAlgorithm` for a coupled water block
`(q_lcl, q_icl, q_rai, q_sno, q_tot)` (updraft specific contents or grid-mean
densities) under 1M implicit microphysics.

Each condensate row `μ` has the form
`B_μ Δq_μ + γ_μ (Δq_tot - Σ_ν Δq_ν) = b_μ`, where `B_μ = A_μ + M_μ - δ_μ` is
tridiagonal (`A_μ` advection/entrainment/diffusion minus `I`, `M_μ`
sedimentation, `δ_μ ≥ 0` pool-depletion rate) and `γ_μ = dtγ c_μ ≥ 0` is the
vapor-saturation coupling. Row `q_tot` has
`A_t Δq_tot + Σ_μ A[q_tot, μ] Δq_μ = b_t`. Rows outside the block that read its
columns, such as the grid-mean `ρ` row with its sedimentation derivatives
`A[ρ, μ]`, are solved after it in the enclosing `BlockLowerTriangularSolve`.

# Matrix convention

The solver applies to condensate rows that are coupled only by vapor exchange.
A process that moves water between species `μ` and vapor depends on the other
water variables through `q_v = q_tot - Σ_ν q_ν`, so `A[μ, ν] = -A[μ, q_tot]`
for every `ν ≠ μ`. The solver reads `γ_μ` from `A[μ, q_tot]` and `B_μ - γ_μ`
from `A[μ, μ]`, and applies the `(μ, ν)` couplings through this identity; the
matrix stores no `(μ, ν)` blocks with `ν ≠ μ`. A process that converts one
condensate species into another (autoconversion, accretion, melting) has
`(μ, ν)` derivatives outside this form, so treating it implicitly requires
those blocks and a solver that reads them.

# Algorithm

Eliminating `Δq_v = Δq_tot - Σ_μ Δq_μ` preserves the sedimentation invariant
`Δq_v = 0` when `b_t = Σ_μ b_μ` (so the vapor-coupling diagonal `-γ_μ` does not
attenuate sedimentation of `q_sno` relative to `q_tot`) while capturing joint
multi-species vapor competition in one pass, followed by `n_iters - 1`
defect-correction passes to handle `δ_μ > 0` and `A_μ ≠ A_t`.

Each pass solves three band systems: the vapor matrix `A_v = A_t - Σ_μ (1 - α_μ) diag(γ_μ)`
for the increment of the vapor `Δq_v`, the matrices `B_μ` for the species, and `A_t` for
`q_tot`. The weights `α_μ ∈ [0, 1)` are the parts of `γ_μ` that `B_μ` already holds. A pass
solves for the species and `q_tot` themselves, which equals adding their increments to them.
The first pass starts from zero, where the residuals equal the right-hand side. After a
pass, the residual of `q_tot` vanishes up to roundoff. The residual of each species is `γ_μ`
times the difference between the vapor that its solve read and the vapor of the solution. So
the vapor solve needs no products with the solution. Every pass runs the same code. The
solves are `MatrixFields.BlockDiagonalSolve`s of lazy blocks. The vapor is the only
temporary. So on GPUs, `MatrixFields.field_matrix_solve!` runs the whole solve in one loop
over columns. In that loop, the passes read the right-hand side from registers. They read
the blocks in the order of `alg`, so their code is compiled once for all call sites of the
solve.
"""
struct _WaterCoupledSolve{
    N <: NTuple{<:Any, MatrixFields.FieldName},
    QT <: MatrixFields.FieldName,
} <: MatrixFields.FieldMatrixSolverAlgorithm
    species_names::N
    qt_name::QT
    n_iters::Int
end
Base.zero(alg::_WaterCoupledSolve) = alg

function MatrixFields.check_field_matrix_solver(alg::_WaterCoupledSolve, A, b)
    qt = alg.qt_name
    MatrixFields.check_single_field_solver(A[qt, qt], b[qt])
    unrolled_foreach(alg.species_names) do μ
        MatrixFields.check_single_field_solver(A[μ, μ], b[μ])
    end
end

# The lazy blocks of the solve, as FieldNameDicts: the block diagonal matrix of
# the species' B_μ = A[μ, μ] + A[μ, q_tot], the vapor matrix A_v, and the block
# of q_tot, with the weights α_μ and the keys of the species and of q_tot.
@inline function water_blocks(alg, A, b)
    (; species_names, qt_name) = alg
    tree = keys(b).name_tree
    diagonal_keys(names) =
        MatrixFields.FieldMatrixKeys(unrolled_map(name -> (name, name), names), tree)
    A_t = A[qt_name, qt_name]
    FT = eltype(eltype(A_t))
    (z, o, ϵ) = (zero(FT), one(FT), eps(FT))
    B_μs = unrolled_map(μ -> @.(lazy(A[μ, μ] + A[μ, qt_name])), species_names)
    α_μs = unrolled_map(species_names, B_μs) do μ, B_μ
        A_tμ = A[qt_name, μ]
        @. lazy(
            clamp(
                max(z, _band_diag(A_t) + _band_diag(A_tμ) - _band_diag(B_μ)) /
                max(ϵ, -_band_diag(B_μ)),
                z,
                o - ϵ,
            ),
        )
    end
    A_v = unrolled_reduce(
        unrolled_map(tuple, species_names, α_μs);
        init = A_t,
    ) do A_v, (μ, α_μ)
        A_μt = A[μ, qt_name]
        @. lazy(A_v - DiagonalMatrixRow((o - α_μ) * _band_diag(A_μt)))
    end
    return (;
        keys_s = MatrixFields.FieldVectorKeys(species_names, tree),
        keys_t = MatrixFields.FieldVectorKeys((qt_name,), tree),
        B = MatrixFields.FieldNameDict(diagonal_keys(species_names), B_μs),
        A_v = MatrixFields.FieldNameDict(diagonal_keys((qt_name,)), (A_v,)),
        A_t = MatrixFields.FieldNameDict(diagonal_keys((qt_name,)), (A_t,)),
        α_μs,
        o,
    )
end

# The vapor q_tot - Σ_μ q_μ of a solution x, lazily.
@inline water_vapor(alg, x) =
    unrolled_reduce(alg.species_names; init = x[alg.qt_name]) do q_v, μ
        @. lazy(q_v - x[μ])
    end

# The right-hand side of the vapor solve, lazily, from the residuals r_t of q_tot
# and r_μ of the species at the solution x. On the first pass, x is zero, so the
# residuals are b_t and b_μ. On a later pass, the q_tot solve of the previous pass
# leaves no residual of q_tot, up to roundoff. Its species solve leaves the
# residual r_μ = A[μ, q_tot] * (q_v - q_v(x)), where q_v is the vapor that the
# solve read and q_v(x) is the vapor of x. So the residuals need no products with x.
@inline function vapor_rhs(alg, blocks, A, b, x, q_v, is_first_pass)
    (; species_names, qt_name) = alg
    (; keys_t, α_μs, o) = blocks
    q_v_t = q_v[qt_name]
    q_v_x = water_vapor(alg, x)
    r_t = @. lazy(ifelse(is_first_pass, b[qt_name], zero(b[qt_name])))
    r_μs = unrolled_map(species_names) do μ
        @. lazy(ifelse(is_first_pass, b[μ], A[μ, qt_name] * (q_v_t - q_v_x)))
    end
    rhs = unrolled_reduce(unrolled_map(tuple, α_μs, r_μs); init = r_t) do rhs, (α_μ, r_μ)
        @. lazy(rhs - (o - α_μ) * r_μ)
    end
    return MatrixFields.FieldNameDict(keys_t, (rhs,))
end

# The right-hand side of the species solve, lazily, from the vapor q_v[q_tot]. It
# does not read x, whose species the solve can update one at a time.
@inline function species_rhs(alg, blocks, A, b, q_v)
    (; species_names, qt_name) = alg
    q_v_t = q_v[qt_name]
    entries = unrolled_map(μ -> @.(lazy(b[μ] - A[μ, qt_name] * q_v_t)), species_names)
    return MatrixFields.FieldNameDict(blocks.keys_s, entries)
end

# The right-hand side of the q_tot solve, lazily, from the species of x.
@inline function total_rhs(alg, blocks, A, b, x)
    (; species_names, qt_name) = alg
    rhs = unrolled_reduce(species_names; init = b[qt_name]) do rhs, μ
        @. lazy(rhs - A[qt_name, μ] * x[μ])
    end
    return MatrixFields.FieldNameDict(blocks.keys_t, (rhs,))
end

@inline water_band_solve!(x, A, b, pool) =
    MatrixFields.run_field_matrix_solver!(
        MatrixFields.BlockDiagonalSolve(),
        x,
        A,
        b,
        nothing,
        pool,
    )

# The vapor. In a loop over columns, it is stored in shared buffers after those of the
# solves of the passes. These solves all run while the vapor is read. Outside of such a
# loop, it is a Field from the pool (see MatrixFields.similar_to_x).
@inline vapor_buffer(alg, x, A, b, pool) =
    MatrixFields.pooled(pool, x, A, b) do x, A, b
        blocks = water_blocks(alg, A, b)
        (; keys_s, keys_t, A_v, B, A_t) = blocks
        x_t = MatrixFields.FieldNameDict(keys_t, (x[alg.qt_name],))
        template = MatrixFields.similar_to_x(A_v, x_t)
        rhs = vapor_rhs(alg, blocks, A, b, x, template, true)
        bytes(x, A, b) =
            MatrixFields.solver_bytes(MatrixFields.BlockDiagonalSolve(), x, A, b)
        offset = max(
            bytes(template, A_v, rhs),
            bytes(x[keys_s], B, species_rhs(alg, blocks, A, b, template)),
            bytes(x_t, A_t, total_rhs(alg, blocks, A, b, x)),
        )
        MatrixFields.similar_to_x(A_v, x_t, Val(offset))
    end

function MatrixFields.run_field_matrix_solver!(alg::_WaterCoupledSolve, x, A, b, _, pool)
    # The passes read the blocks in the order of alg. In a loop over columns, they read
    # the right-hand side from registers, even when it is a lazy residual of the
    # enclosing solves or a slice of a Field. So their code is inferred once for all
    # call sites of the solve.
    (vector_keys, matrix_keys) = water_keys(alg, keys(b).name_tree)
    b′ = reordered(b, vector_keys)
    if MatrixFields.in_slice_loop(x)
        lazy_b′ = MatrixFields.FieldNameDict(
            vector_keys,
            unrolled_map(entry -> Base.broadcasted(identity, entry), values(b′)),
        )
        b′ = MatrixFields.evaluated(lazy_b′)
    end
    water_passes!(alg, reordered(x, vector_keys), reordered(A, matrix_keys), b′, pool)
    return x
end

# The entries of a FieldNameDict at the given keys, in their order.
@inline reordered(dict, keys) =
    MatrixFields.FieldNameDict(keys, unrolled_map(key -> dict[key], keys.values))

# The keys of the water variables and of the blocks that the solve reads.
@inline function water_keys(alg, tree)
    (; species_names, qt_name) = alg
    vector_keys = MatrixFields.FieldVectorKeys((species_names..., qt_name), tree)
    matrix_keys = MatrixFields.FieldMatrixKeys(
        (
            unrolled_map(μ -> (μ, μ), species_names)...,
            unrolled_map(μ -> (μ, qt_name), species_names)...,
            unrolled_map(μ -> (qt_name, μ), species_names)...,
            (qt_name, qt_name),
        ),
        tree,
    )
    return (vector_keys, matrix_keys)
end

@inline function water_passes!(alg, x, A, b, pool)
    q_v = vapor_buffer(alg, x, A, b, pool)
    blocks = water_blocks(alg, A, b)
    (; keys_s, keys_t, B, A_v, A_t) = blocks
    @. x = zero(x)
    @. q_v = zero(q_v)
    # Every pass takes the temporaries of the first one from the pool.
    first_temporary = isnothing(pool) ? nothing : pool.n
    for pass in 1:(alg.n_iters)
        isnothing(pool) || (pool.n = first_temporary)
        water_band_solve!(q_v, A_v, vapor_rhs(alg, blocks, A, b, x, q_v, pass == 1), pool)
        # The increment of the vapor becomes the vapor before any species changes.
        q_v_x = MatrixFields.FieldNameDict(keys_t, (water_vapor(alg, x),))
        @. q_v += q_v_x
        water_band_solve!(x[keys_s], B, species_rhs(alg, blocks, A, b, q_v), pool)
        water_band_solve!(x[keys_t], A_t, total_rhs(alg, blocks, A, b, x), pool)
    end
    return x
end

# The solves of run_field_matrix_solver!, whose passes read the blocks in the
# order of alg and the right-hand side from registers. So the steps are found with
# Fields in registers for b, once for all call sites of the solve.
function MatrixFields.band_solve_steps(alg::_WaterCoupledSolve, x, A, b)
    (vector_keys, matrix_keys) = water_keys(alg, keys(b).name_tree)
    A′ = reordered(A, matrix_keys)
    diagonal_keys = MatrixFields.FieldMatrixKeys(
        unrolled_map(name -> (name, name), vector_keys.values),
        vector_keys.name_tree,
    )
    b′ = MatrixFields.similar_to_x(reordered(A, diagonal_keys), b)
    return water_band_solve_steps(alg, reordered(x, vector_keys), A′, b′)
end

# The solves of the passes, with the bytes of the vapor's shared buffers added,
# since the vapor is read across the passes.
function water_band_solve_steps(alg, x, A, b)
    blocks = water_blocks(alg, A, b)
    (; keys_s, keys_t, B, A_v, A_t) = blocks
    (; qt_name) = alg
    x_t = MatrixFields.FieldNameDict(keys_t, (x[qt_name],))
    q_v = MatrixFields.similar_to_x(A_v, x_t)
    rhs = vapor_rhs(alg, blocks, A, b, x, q_v, true)
    q_v_bytes = DataLayouts.scoped_buffer_bytes(
        DataLayouts.DataScope(x[qt_name]),
        Operators.single_field_buffer_bytes(
            x[qt_name],
            MatrixFields.x_eltype(A_v[qt_name, qt_name], x[qt_name]),
        ),
    )
    with_vapor(steps) = unrolled_map(((args, bytes),) -> (args, bytes + q_v_bytes), steps)
    steps(x, A, b) =
        MatrixFields.band_solve_steps(MatrixFields.BlockDiagonalSolve(), x, A, b)
    return with_vapor(
        unrolled_flatten((
            steps(q_v, A_v, rhs),
            steps(x[keys_s], B, species_rhs(alg, blocks, A, b, q_v)),
            steps(x[keys_t], A_t, total_rhs(alg, blocks, A, b, x)),
        )),
    )
end

import StaticArrays: SMatrix, SVector

"""
    BlockTridiagonalJacobian()

A [`JacobianAlgorithm`](@ref) that couples first-order upwind vertical
advection of the wave-core scalars to the acoustic-gravity blocks of
[`ManualSparseJacobian`](@ref) in one block-tridiagonal column solve.

Each scalar diagonal is `-P_t`, where `P_t` upwinds volume-weighted increments
along `Δtγ u³`. Level `k` pairs the center scalars with the velocity at its
upper face. The unknowns are `(c.ρ, c.ρe_tot, f.u₃)` for dry
models (`B = 3`), with `c.ρq_tot` added for moist models (`B = 4`). Each block
row couples neighboring levels only, so the velocity equation keeps its
tridiagonal sparsity; the bottom face is eliminated on its own.
`ClimaCore.MatrixFields.single_field_solve!` solves the `B×B` block system.

Sedimenting condensate masses are eliminated with one batched solve against
`P_t` before the block solve and one after it. Their contribution to the
velocity Schur complement uses `1 / diag(P_t)` in place of `P_t⁻¹`, which is
exact at zero vertical velocity.

See the implicit Jacobian section of [Implicit Solver](@ref).
"""
struct BlockTridiagonalJacobian <: JacobianAlgorithm end

@inline scalar_component(x::Real) = x
@inline scalar_component(x::Geometry.AbstractTensor) = only(parent(x))

# Stage outflow adds a nonnegative term to the unit diagonal of `P_t`.
@inline inverse_diagonal(row::TridiagonalMatrixRow) = @inbounds inv(row[0])

# Bottom-face increment from its own row of the velocity block, and its
# coupling into the row of the face above.
@inline solve_bottom_face(rhs, row::TridiagonalMatrixRow) =
    @inbounds C3(scalar_component(rhs) / scalar_component(row[0]))
@inline bottom_face_coupling(row::TridiagonalMatrixRow, Δu₃) =
    @inbounds C3(scalar_component(row[-1]) * scalar_component(Δu₃))

# Magnitudes that bring the unknowns of one block to order one: density,
# density times a specific energy of 3e5 J/kg (about `cv_d T` at 300 K), and
# the covariant velocity of a 340 m/s sound wave. They equilibrate the blocks
# for the pivot-free block solve and cancel from the solution, so round
# numbers suffice. The floors keep the scales positive for any state.
@inline function block_scales(::Val{B}, ρ, g³³) where {B}
    FT = typeof(ρ)
    ρ_scale = max(ρ, FT(1e-6))
    e_scale = FT(3e5)
    w_scale = FT(340)
    u₃_scale = w_scale / sqrt(max(g³³, FT(1e-12)))
    return SVector{B, FT}(
        ntuple(i -> i == B ? u₃_scale : i == 2 ? ρ_scale * e_scale : ρ_scale, Val(B)),
    )
end

@inline scaled_block_rhs(s::SVector, r_u, r_scalars...) =
    SVector(r_scalars..., scalar_component(r_u)) ./ s

# The `(f.u₃, f.u₃)` block of the block system: with sedimenting condensate
# masses, the block with their Schur complement.
velocity_block(cache) =
    isnothing(cache.condensate_cache) ? cache.matrix[@name(f.u₃), @name(f.u₃)] :
    cache.condensate_cache.J_uu_eff

# For block offset δ, form Sₖ⁻¹ Jₖ,ₖ₊δ Sₖ₊δ. Scalar rows couple to the
# faces below and above (δ = -1, 0); the upper face couples to this cell
# and the next (δ = 0, 1). `ᶜtop_bias` shifts the band of the matrix field
# J_uu by half a level. The rows inside the tuple J_us retain their original
# face-relative offsets. Leave the main diagonal exactly unscaled.
@inline function scaled_block(
    ::Val{δ}, P_t, J_su, J_us, J_uu, s::SVector{B, FT}, inv_s,
) where {δ, B, FT}
    entries = ntuple(Val(B * B)) do k
        @inline
        i = (k - 1) % B + 1
        j = (k - 1) ÷ B + 1
        @inbounds begin
            a = if i == j
                i == B ? scalar_component(J_uu[δ + Operators.half]) : -P_t[δ]
            elseif j == B && δ != 1
                scalar_component(J_su[i][δ + Operators.half])
            elseif i == B && δ != -1
                scalar_component(J_us[j][δ - Operators.half])
            else
                return zero(FT)
            end
            return δ == 0 && i == j ? a : a * s[j] * inv_s[i]
        end
    end
    return SMatrix{B, B, FT, B * B}(entries)
end

@inline function scaled_block_row(P_t, J_su, J_us, J_uu, s_below, s, s_above)
    inv_s = inv.(s)
    return TridiagonalMatrixRow(
        scaled_block(Val(-1), P_t, J_su, J_us, J_uu, s_below, inv_s),
        scaled_block(Val(0), P_t, J_su, J_us, J_uu, s, inv_s),
        scaled_block(Val(1), P_t, J_su, J_us, J_uu, s_above, inv_s),
    )
end

"""
    jacobian_cache(alg::BlockTridiagonalJacobian, Y, atmos)

Allocate the cache of a [`BlockTridiagonalJacobian`](@ref).

# Returns

`NamedTuple` with fields

  - `matrix`: the sparse wave-core `FieldMatrix` of `wave_core_matrix`;
  - `derivative_flags`: the flags of `_derivative_flags`;
  - `P_t`: the shared upwind transport block;
  - `block_matrix`, `block_rhs`, `block_solution`, `scales`: the `B×B`
    block-tridiagonal column system and the scales of its unknowns (`B = 3`
    dry, `B = 4` moist);
  - `r_u`: right-hand side of `f.u₃` after eliminating `c.uₕ` and condensates;
  - `condensate_cache`: `nothing` without sedimenting condensate masses;
    otherwise the batched `SVector{N_c}` right-hand side and solution, the
    effective `(f.u₃, f.u₃)` block `J_uu_eff`, and `inv_diag_P_t`.
"""
function jacobian_cache(::BlockTridiagonalJacobian, Y, atmos)
    matrix, derivative_flags = wave_core_matrix(Y)
    FT = Spaces.undertype(axes(Y.c))
    scalar_names = wave_core_scalar_names(Y)
    condensate_names = condensate_state_names(Y)

    B = length(scalar_names) + 1
    center_space = axes(Y.c)
    condensate_cache = if isempty(condensate_names)
        nothing
    else
        N_c = length(condensate_names)
        (;
            rhs = Fields.Field(SVector{N_c, FT}, center_space),
            solution = Fields.Field(SVector{N_c, FT}, center_space),
            J_uu_eff = similar(matrix[@name(f.u₃), @name(f.u₃)]),
            inv_diag_P_t = similar(Y.c.ρ),
        )
    end
    return (;
        matrix,
        derivative_flags,
        P_t = similar(Y.c.ρ, TridiagonalMatrixRow{FT}),
        block_matrix = Fields.Field(
            TridiagonalMatrixRow{SMatrix{B, B, FT, B * B}}, center_space,
        ),
        block_rhs = Fields.Field(SVector{B, FT}, center_space),
        block_solution = Fields.Field(SVector{B, FT}, center_space),
        scales = Fields.Field(SVector{B, FT}, center_space),
        r_u = similar(Y.f.u₃),
        condensate_cache,
    )
end

"""
    update_transport_preconditioner!(cache, Y, p, dtγ)

Set `cache.P_t = I + ᶜadvdivᵥ(ᶠupwind1(dtγ ᶠu³, ᶜJ ⋅) / ᶠJ)` from the
contravariant velocity `p.precomputed.ᶠu³`. Upwind in the direction of the
signed stage displacement: a negative diagonal coefficient (e.g. `IMKG343a`)
reverses the donor, keeping the diagonal of `P_t` at least one. Returns
`nothing`.

The block advects volume-weighted increments `ᶜJ δψ`, as the face density
`ᶠinterp(ᶜρ ᶜJ) / ᶠJ` of the residual does. Density, total energy, total
water, and the sedimenting condensate masses share it, so a stage preserves a
constant specific ratio (`δ(ρχ) = χ₀ δρ`) and any linear combination of these
variables, such as energy minus a constant reference energy times water mass.
Pressure derivatives stay in the momentum row of the acoustic matrix.
"""
function update_transport_preconditioner!(cache, Y, p, dtγ)
    (; P_t) = cache
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    FT = Spaces.undertype(axes(Y.c))
    τ = FT(dtγ)
    direction = copysign(one(τ), τ)
    duration = abs(τ)
    unit = one(FT)
    identity_row = DiagonalMatrixRow(unit)
    DataLayouts.foreach_column(
        P_t, ᶜJ, ᶠJ, p.precomputed.ᶠu³,
    ) do P_t, ᶜJ, ᶠJ, ᶠu³
        @inline
        @. P_t =
            (identity_row,) +
            duration * ᶜadvdivᵥ_matrix() * DiagonalMatrixRow(unit / ᶠJ) *
            ᶠupwind1_matrix(direction * ᶠu³) * DiagonalMatrixRow(ᶜJ)
    end
    return nothing
end

# Add the condensate contribution `Σ_c J_uc Diag(1 / diag P_t) J_cu` to the
# `(f.u₃, f.u₃)` block. Called from `assemble_block_tridiagonal!`.
@noinline function add_condensate_schur_complement!(
    condensate_cache, matrix, P_t, condensate_names,
)
    (; J_uu_eff, inv_diag_P_t) = condensate_cache
    copyto!(J_uu_eff, matrix[@name(f.u₃), @name(f.u₃)])
    @. inv_diag_P_t = inverse_diagonal(P_t)
    MatrixFields.unrolled_foreach(condensate_names) do name
        @inline
        J_uc = matrix[@name(f.u₃), name]
        J_cu = matrix[name, @name(f.u₃)]
        @. J_uu_eff += J_uc * DiagonalMatrixRow(inv_diag_P_t) * J_cu
    end
    return nothing
end

# Fill the scaled block rows from the scalar blocks and from the velocity
# blocks of the upper face of each cell. Called from
# `assemble_block_tridiagonal!`.
@noinline function assemble_block_rows!(block_matrix, P_t, J_su, J_us, J_uu, scales)
    unit_scale = ones(eltype(scales))
    ᶠscale_below = Operators.BottomBiasedC2F(; bottom = Operators.SetValue(unit_scale))
    ᶠscale_above = Operators.TopBiasedC2F(; top = Operators.SetValue(unit_scale))
    @. block_matrix = scaled_block_row(
        P_t,
        tuple(J_su...),
        ᶜtop_bias(tuple(J_us...)),
        ᶜtop_bias(J_uu),
        ᶜbottom_bias(ᶠscale_below(scales)),
        scales,
        ᶜtop_bias(ᶠscale_above(scales)),
    )
    return nothing
end

# Assemble `cache.block_matrix` and `cache.scales` from the acoustic blocks of
# `cache.matrix` and from `cache.P_t`. Called from `update_jacobian!`.
function assemble_block_tridiagonal!(cache, Y)
    (; matrix, P_t, block_matrix, scales, condensate_cache) = cache
    u₃_name = @name(f.u₃)
    scalar_names = wave_core_scalar_names(Y)

    # A tuple broadcasts as a scalar without the allocation of a `Ref`.
    block_size = (Val(length(eltype(scales))),)
    ᶠg³³ = g³³_field(axes(Y.f))
    @. scales = block_scales(block_size, Y.c.ρ, ᶜtop_bias(ᶠg³³))

    isnothing(condensate_cache) || add_condensate_schur_complement!(
        condensate_cache, matrix, P_t, condensate_state_names(Y),
    )
    assemble_block_rows!(
        block_matrix,
        P_t,
        unrolled_map(name -> matrix[name, u₃_name], scalar_names),
        unrolled_map(name -> matrix[u₃_name, name], scalar_names),
        velocity_block(cache),
        scales,
    )
    return nothing
end

"""
    update_jacobian!(alg::BlockTridiagonalJacobian, cache, Y, p, dtγ, t)

Update the acoustic-gravity blocks of `cache.matrix`, the shared upwind
transport block `cache.P_t`, and the scaled block-tridiagonal column matrix
`cache.block_matrix` with its `cache.scales`. With sedimenting condensate
masses, `cache.condensate_cache.J_uu_eff` receives the `(f.u₃, f.u₃)` block
with their approximate Schur complement.

Reads the precomputed quantities set by `set_implicit_precomputed_quantities!`,
mutates `cache` and `p.scratch`, and returns `nothing`.

# Notes

`first_column_block_arrays(BlockTridiagonalJacobian(), ...)` returns the blocks
of `cache.matrix`, whose scalar diagonals are `-I`. `P_t` and `block_matrix`
are separate cache fields.
"""
function update_jacobian!(::BlockTridiagonalJacobian, cache, Y, p, dtγ, t)
    update_wave_core_matrix!(cache, Y, p, dtγ, t)
    update_transport_preconditioner!(cache, Y, p, dtγ)
    assemble_block_tridiagonal!(cache, Y)
    return nothing
end

# Eliminate horizontal velocity. On flat grids the scalar rows read directly
# from R. Over terrain, each output field holds its reduced right-hand side
# until the corresponding solve overwrites it with the final increment.
@inline function scalar_right_hand_sides!(ΔY, R, cache, names)
    (; matrix, derivative_flags) = cache
    R_uₕ = R.c.uₕ
    return unrolled_map(names) do name
        @inline
        R_s = MatrixFields.get_field(R, name)
        use_derivative(derivative_flags.topography_flag) || return R_s
        r_s = MatrixFields.get_field(ΔY, name)
        J_suₕ = matrix[name, @name(c.uₕ)]
        @. r_s = R_s + J_suₕ * R_uₕ
    end
end

# Add `Σ_c J_uc P_t⁻¹ r_c` to the velocity right-hand side.
@noinline function eliminate_condensates!(cache, condensate_names, r_c)
    (; matrix, P_t, r_u, condensate_cache) = cache
    (; rhs, solution) = condensate_cache
    rhs .= SVector.(r_c...)
    MatrixFields.single_field_solve!(solution, P_t, rhs)
    unrolled_foreach(StaticOneTo(length(condensate_names)), condensate_names) do i, name
        @inline
        J_uc = matrix[@name(f.u₃), name]
        @. r_u += J_uc * getindex(solution, i)
    end
    return nothing
end

# Solve `P_t Δc = J_cu Δu₃ - r_c` for all condensates. Read each r_c before
# reusing its output field to pack the batched right-hand side.
@noinline function back_substitute_condensates!(ΔY, cache, condensate_names, r_c)
    (; matrix, P_t, condensate_cache) = cache
    (; rhs, solution) = condensate_cache
    Δu₃ = ΔY.f.u₃
    fields = unrolled_map(condensate_names, r_c) do name, r
        @inline
        Δc = MatrixFields.get_field(ΔY, name)
        J_cu = matrix[name, @name(f.u₃)]
        @. Δc = J_cu * Δu₃ - r
    end
    rhs .= SVector.(fields...)
    MatrixFields.single_field_solve!(solution, P_t, rhs)
    unrolled_foreach(StaticOneTo(length(fields)), fields) do i, Δc
        @inline
        @. Δc = getindex(solution, i)
    end
    return nothing
end

"""
    invert_jacobian!(alg::BlockTridiagonalJacobian, cache, ΔY, R)

Solve the linear system `W ΔY = R` of the coupled wave core and upwind vertical
advection, with the matrices that `update_jacobian!` assembled.

The solve eliminates `c.uₕ` and the variables with `-I` diagonals, then the
sedimenting condensate masses (one batched solve against `P_t`), then the
bottom face of `f.u₃`. `MatrixFields.single_field_solve!` solves the remaining
block-tridiagonal column system, and a second batched solve recovers the
condensate increments. Mutates `ΔY` (distinct from `R`) and the scratch
fields of `cache`, and returns `ΔY`.
"""
function invert_jacobian!(::BlockTridiagonalJacobian, cache, ΔY, R)
    (; matrix, block_matrix, block_rhs, block_solution, scales, r_u) = cache
    (; condensate_cache) = cache
    u₃_name = @name(f.u₃)
    uₕ_name = @name(c.uₕ)
    scalar_names = wave_core_scalar_names(R)

    # Variables outside the coupled solve (c.uₕ, ρtke, number concentrations,
    # sgsʲs, sfc) have `-I` diagonals.
    @. ΔY = -(R)
    R_uₕ = R.c.uₕ
    r_scalars = scalar_right_hand_sides!(ΔY, R, cache, scalar_names)
    J_uuₕ = matrix[u₃_name, uₕ_name]
    @. r_u = R.f.u₃ + J_uuₕ * R_uₕ

    condensate_names = condensate_state_names(R)
    r_c = scalar_right_hand_sides!(ΔY, R, cache, condensate_names)
    isnothing(condensate_cache) || eliminate_condensates!(cache, condensate_names, r_c)

    # The bottom face is not among the block unknowns. Its row of the velocity
    # block holds only the diagonal (`ᶠgradᵥ` has zero-gradient boundaries), so
    # solve it directly and move its coupling into the row of the face above.
    J_uu_eff = velocity_block(cache)
    r_u_bottom = Fields.level(r_u, ClimaCore.Utilities.half)
    r_u_above = Fields.level(r_u, ClimaCore.Utilities.PlusHalf(1))
    J_uu_bottom = Fields.level(J_uu_eff, ClimaCore.Utilities.half)
    J_uu_above = Fields.level(J_uu_eff, ClimaCore.Utilities.PlusHalf(1))
    @. r_u_bottom = solve_bottom_face(r_u_bottom, J_uu_bottom)
    @. r_u_above = r_u_above - bottom_face_coupling(J_uu_above, r_u_bottom)

    @. block_rhs = scaled_block_rhs(scales, ᶜtop_bias(r_u), r_scalars...)
    MatrixFields.single_field_solve!(block_solution, block_matrix, block_rhs)

    unrolled_foreach(StaticOneTo(length(scalar_names)), scalar_names) do i, name
        @inline
        Δs = MatrixFields.get_field(ΔY, name)
        @. Δs = getindex(block_solution, i) * getindex(scales, i)
    end
    Δu₃ = ΔY.f.u₃
    ᶠupper_face =
        Operators.BottomBiasedC2F(; bottom = Operators.SetValue(r_u_bottom))
    @. Δu₃ =
        ᶠupper_face(C3(last(block_solution) * last(scales)))

    isnothing(condensate_cache) ||
        back_substitute_condensates!(ΔY, cache, condensate_names, r_c)
    return ΔY
end

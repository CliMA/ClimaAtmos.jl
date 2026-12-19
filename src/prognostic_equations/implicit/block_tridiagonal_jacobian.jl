import StaticArrays: SMatrix, SVector

"""
    BlockTridiagonalJacobian()

A [`JacobianAlgorithm`](@ref) that couples the acoustic-gravity blocks of
[`ManualSparseJacobian`](@ref) with tridiagonal first-order upwind flux-form
vertical-advection M-matrix blocks `P_t = I - Δtγ A_{ss}^{upw}` directly inside
an interleaved block-tridiagonal column solve (`B = 3` for dry models on
`(c.ρ, c.ρe_tot, f.u₃)` and `B = 4` for moist models adding `c.ρq_tot`),
solved natively via `ClimaCore.MatrixFields.single_field_solve!` without
operator-splitting error between advection and acoustics.

The unknowns at level `k` are the center scalars and the upper face velocity.
Eliminate the bottom face separately. Keeping the scalars in the solve avoids
forming a dense Schur complement for velocity. Sedimenting condensates share
one batched transport solve per elimination and back substitution. Only their
contribution to the velocity Schur complement uses `1 / diag(P_χ)` in place
of the full inverse, an approximation that is exact at zero vertical flow.

See the implicit Jacobian section of [Implicit Solver](@ref).
"""
struct BlockTridiagonalJacobian <: JacobianAlgorithm end

@inline _bt_scalar(x::Real) = x
@inline _bt_scalar(x::Geometry.AbstractTensor) = @inbounds getfield(x, :components)[1]

@inline _bt_inv_diag(r::TridiagonalMatrixRow{FT}) where {FT} =
    @inbounds inv(max(r.entries[2], FT(1e-6)))
@inline _bt_solve_face1(r, j::TridiagonalMatrixRow) =
    @inbounds Geometry.Covariant3Vector(_bt_scalar(r) / _bt_scalar(j.entries[2]))
@inline _bt_mul_face21(j::TridiagonalMatrixRow, du) =
    @inbounds Geometry.Covariant3Vector(_bt_scalar(j.entries[1]) * _bt_scalar(du))

@inline function _bt_scale3(ρ::FT, g33::FT) where {FT}
    r = max(ρ, FT(1e-6))
    return SVector{3, FT}(r, r * FT(3e5), FT(340) / sqrt(max(g33, FT(1e-12))))
end
@inline function _bt_scale4(ρ::FT, g33::FT) where {FT}
    r = max(ρ, FT(1e-6))
    return SVector{4, FT}(r, r * FT(3e5), r, FT(340) / sqrt(max(g33, FT(1e-12))))
end

@inline _bt_rhs3(r1::FT, r2::FT, r3, s::SVector{3, FT}) where {FT} =
    @inbounds SVector{3, FT}(r1 / s[1], r2 / s[2], _bt_scalar(r3) / s[3])
@inline _bt_rhs4(r1::FT, r2::FT, r3::FT, r4, s::SVector{4, FT}) where {FT} =
    @inbounds SVector{4, FT}(r1 / s[1], r2 / s[2], r3 / s[3], _bt_scalar(r4) / s[4])

# For block offset δ, form Sₖ⁻¹ Jₖ,ₖ₊δ Sₖ₊δ. Scalar rows couple to the
# faces below and above (δ = -1, 0); the upper face couples to this cell
# and the next (δ = 0, 1). Leave the main diagonal exactly unscaled.
@inline function _bt_arrowhead(
    ::Val{δ}, P, J_su, J_us, J_uu, s::SVector{B, FT}, inv_s,
) where {δ, B, FT}
    entries = ntuple(Val(B * B)) do k
        @inline
        i = (k - 1) % B + 1
        j = (k - 1) ÷ B + 1
        @inbounds begin
            a = if i == j
                i == B ? _bt_scalar(J_uu.entries[δ + 2]) : -P[i].entries[δ + 2]
            elseif j == B && δ != 1
                _bt_scalar(J_su[i].entries[δ + 2])
            elseif i == B && δ != -1
                _bt_scalar(J_us[j].entries[δ + 1])
            else
                return zero(FT)
            end
            return δ == 0 && i == j ? a : a * s[j] * inv_s[i]
        end
    end
    return SMatrix{B, B, FT, B * B}(entries)
end

@inline function _bt_row(P, J_su, J_us, J_uu, s_l, s_d, s_u)
    inv_s = inv.(s_d)
    return TridiagonalMatrixRow(
        _bt_arrowhead(Val(-1), P, J_su, J_us, J_uu, s_l, inv_s),
        _bt_arrowhead(Val(0), P, J_su, J_us, J_uu, s_d, inv_s),
        _bt_arrowhead(Val(1), P, J_su, J_us, J_uu, s_u, inv_s),
    )
end

"""
    jacobian_cache(alg::BlockTridiagonalJacobian, Y, atmos)

Allocate the sparse wave-core `FieldMatrix` (without `BlockArrowheadSolve`),
the density and shared scalar transport blocks `P_ρ` and `P_χ`, the `B×B`
block-tridiagonal column buffers (`B = 3` dry, `B = 4` moist), and (when
sedimenting condensate mass tracers are present) the batched `SVector{N_c}`
condensate scratch and effective `(f.u₃, f.u₃)` Schur-complement buffer.
"""
function jacobian_cache(::BlockTridiagonalJacobian, Y, atmos)
    matrix, derivative_flags = _wave_core_matrix(Y)
    FT = Spaces.undertype(axes(Y.c))
    TridiagRow = TridiagonalMatrixRow{FT}
    P_ρ = similar(Y.c.ρ, TridiagRow)
    P_χ = similar(Y.c.ρe_tot, TridiagRow)
    has_q_tot = MatrixFields.has_field(Y, @name(c.ρq_tot))
    cond_names = sedimenting_mass_names(Y)

    B = has_q_tot ? 4 : 3
    cs = axes(Y.c)
    A_blk = Fields.Field(TridiagonalMatrixRow{SMatrix{B, B, FT, B * B}}, cs)
    b_blk = Fields.Field(SVector{B, FT}, cs)
    x_blk = Fields.Field(SVector{B, FT}, cs)
    s_fld = Fields.Field(SVector{B, FT}, cs)

    r_ρ = similar(Y.c.ρ)
    r_e = similar(Y.c.ρe_tot)
    r_q = has_q_tot ? similar(Y.c.ρq_tot) : nothing
    r_u = similar(Y.f.u₃)

    cond_cache = if isempty(cond_names)
        nothing
    else
        N_c = length(cond_names)
        (;
            b_cond = Fields.Field(SVector{N_c, FT}, cs),
            x_cond = Fields.Field(SVector{N_c, FT}, cs),
            r_c = ntuple(_ -> similar(Y.c.ρ), Val(N_c)),
            J_uu_eff = similar(matrix[@name(f.u₃), @name(f.u₃)]),
            inv_dχ = similar(Y.c.ρ),
        )
    end
    return (;
        matrix,
        derivative_flags,
        P_ρ,
        P_χ,
        A_blk,
        b_blk,
        x_blk,
        s_fld,
        r_ρ,
        r_e,
        r_q,
        r_u,
        cond_cache,
    )
end

"""
    update_transport_preconditioner!(cache, Y, p, dtγ)

Build the density and scalar upwind blocks of the approximate Jacobian.
`P_ρ` advects the volume-weighted density increment. Energy and water share
`P_χ`, which advects their increments divided by the stage-entry density
with the same face mass flux. Using a common operator preserves linear
combinations of those scalars, including the water reference energy.
Pressure derivatives enter the momentum row of the acoustic matrix.
"""
function update_transport_preconditioner!(cache, Y, p, dtγ)
    (; P_ρ, P_χ) = cache
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    FT = Spaces.undertype(axes(Y.c))
    τ = FT(dtγ)
    unit = one(FT)
    identity_row = DiagonalMatrixRow(unit)
    DataLayouts.foreach_column(
        P_ρ, P_χ, Y.c.ρ, ᶜJ, ᶠJ, p.precomputed.ᶠu³,
    ) do Pρ, Pχ, ρ, Jc, Jf, u³
        @inline
        ᶠρ = @. lazy(ᶠinterp(ρ * Jc) / Jf)
        @. Pρ =
            (identity_row,) +
            τ * ᶜadvdivᵥ_matrix() *
            DiagonalMatrixRow(unit / Jf) * ᶠupwind1_matrix(u³) * DiagonalMatrixRow(Jc)
        @. Pχ =
            (identity_row,) +
            τ * ᶜadvdivᵥ_matrix() *
            DiagonalMatrixRow(ᶠρ) * ᶠupwind1_matrix(u³) * DiagonalMatrixRow(unit / ρ)
    end
    return nothing
end

@noinline function _add_condensate_schur!(J_uu_eff, inv_dχ, J_uu, P_χ, matrix, cond_names)
    cu3 = @name(f.u₃)
    copyto!(J_uu_eff, J_uu)
    @. inv_dχ = _bt_inv_diag(P_χ)
    MatrixFields.unrolled_foreach(cond_names) do cname
        @inline
        fn = center_state_name(cname)
        J_uc = matrix[cu3, fn]
        J_cu = matrix[fn, cu3]
        @. J_uu_eff += J_uc * DiagonalMatrixRow(inv_dχ) * J_cu
    end
    return nothing
end

@noinline function _assemble_a_blk!(A_blk, P, J_su, J_us, J_uu_eff, s_fld)
    unit_scale = ones(eltype(s_fld))
    lbc2f = Operators.BottomBiasedC2F(; bottom = Operators.SetValue(unit_scale))
    rbc2f = Operators.TopBiasedC2F(; top = Operators.SetValue(unit_scale))
    @. A_blk = _bt_row(
        tuple(P...),
        tuple(J_su...),
        ᶜtop_bias(tuple(J_us...)),
        ᶜtop_bias(J_uu_eff),
        ᶜbottom_bias(lbc2f(s_fld)),
        s_fld,
        ᶜtop_bias(rbc2f(s_fld)),
    )
    return nothing
end

function _assemble_block_tridiagonal!(cache, Y)
    (; matrix, P_ρ, P_χ, A_blk, s_fld, r_q, cond_cache) = cache
    has_q_tot = !isnothing(r_q)
    cu3 = @name(f.u₃)

    ᶠg33 = g³³_field(axes(Y.f))
    if has_q_tot
        @. s_fld = _bt_scale4(Y.c.ρ, ᶜtop_bias(ᶠg33))
    else
        @. s_fld = _bt_scale3(Y.c.ρ, ᶜtop_bias(ᶠg33))
    end

    J_ρu = matrix[@name(c.ρ), cu3]
    J_eu = matrix[@name(c.ρe_tot), cu3]
    J_uρ = matrix[cu3, @name(c.ρ)]
    J_ue = matrix[cu3, @name(c.ρe_tot)]
    J_uu = matrix[cu3, cu3]
    J_uu_eff = if isnothing(cond_cache)
        J_uu
    else
        _add_condensate_schur!(
            cond_cache.J_uu_eff,
            cond_cache.inv_dχ,
            J_uu,
            P_χ,
            matrix,
            sedimenting_mass_names(Y),
        )
        cond_cache.J_uu_eff
    end

    if has_q_tot
        _assemble_a_blk!(
            A_blk,
            (P_ρ, P_χ, P_χ),
            (J_ρu, J_eu, matrix[@name(c.ρq_tot), cu3]),
            (J_uρ, J_ue, matrix[cu3, @name(c.ρq_tot)]),
            J_uu_eff,
            s_fld,
        )
    else
        _assemble_a_blk!(A_blk, (P_ρ, P_χ), (J_ρu, J_eu), (J_uρ, J_ue), J_uu_eff, s_fld)
    end
    return nothing
end

"""
    update_jacobian!(alg::BlockTridiagonalJacobian, cache, Y, p, dtγ, t)

Populate the analytical acoustic-gravity blocks and upwind M-matrix blocks `P_t`, and
assemble the scaled interleaved `B×B` block-tridiagonal column matrix `A_blk`
(including the diagonal-`P_χ` condensate Schur contribution when sedimenting
condensate masses are present).

Note: `first_column_block_arrays(BlockTridiagonalJacobian(), ...)` returns the
stored sparse blocks of `cache.matrix` (with `-I` scalar diagonals), not `P_t`
or `A_blk`.
"""
function update_jacobian!(::BlockTridiagonalJacobian, cache, Y, p, dtγ, t)
    (; topography_flag) = cache.derivative_flags
    (; matrix) = cache
    update_advection_jacobian!(matrix, Y, p, dtγ, topography_flag)
    zero_velocity_jacobian!(matrix, Y, p, t)
    update_transport_preconditioner!(cache, Y, p, dtγ)
    _assemble_block_tridiagonal!(cache, Y)
    return nothing
end

@noinline function _eliminate_condensates_rhs!(
    r_u,
    matrix,
    P_χ,
    cond_cache,
    Rc,
    R_uₕ,
    topography_flag,
    cond_names,
)
    (; b_cond, x_cond, r_c) = cond_cache
    cu3 = @name(f.u₃)
    cuh = @name(c.uₕ)
    MatrixFields.unrolled_foreach(cond_names, r_c) do cname, rc_out
        @inline
        fn = center_state_name(cname)
        rc_in = MatrixFields.get_field(Rc, cname)
        if use_derivative(topography_flag)
            J_cuh = matrix[fn, cuh]
            @. rc_out = rc_in + J_cuh * R_uₕ
        else
            copyto!(rc_out, rc_in)
        end
    end
    b_cond .= SVector.(r_c...)
    MatrixFields.single_field_solve!(x_cond, P_χ, b_cond)
    unrolled_foreach(StaticOneTo(length(cond_names)), cond_names) do i, cname
        @inline
        J_uc = matrix[cu3, center_state_name(cname)]
        @. r_u += J_uc * getindex(x_cond, i)
    end
    return nothing
end

@noinline function _backsolve_condensates!(
    ΔYc,
    matrix,
    P_χ,
    cond_cache,
    Δu₃,
    cond_names,
)
    (; b_cond, x_cond, r_c) = cond_cache
    cu3 = @name(f.u₃)
    MatrixFields.unrolled_foreach(cond_names, r_c) do cname, rc
        @inline
        J_cu = matrix[center_state_name(cname), cu3]
        @. rc = J_cu * Δu₃ - rc
    end
    b_cond .= SVector.(r_c...)
    MatrixFields.single_field_solve!(x_cond, P_χ, b_cond)
    unrolled_foreach(StaticOneTo(length(cond_names)), cond_names) do i, cname
        @inline
        Δc = MatrixFields.get_field(ΔYc, cname)
        @. Δc = getindex(x_cond, i)
    end
    return nothing
end

"""
    invert_jacobian!(alg::BlockTridiagonalJacobian, cache, ΔY, R)

Solve the coupled wave-core + upwind vertical-advection linear system
`J ΔY = R` for `ΔY` via the interleaved `B×B` block-tridiagonal column solve
(`MatrixFields.single_field_solve!`), eliminating `c.uₕ` first and handling any
sedimenting condensate mass tracers with a batched `SVector{N_c}` solve against
`P_χ`. Mutates `ΔY` and the scratch buffers in `cache`.
"""
function invert_jacobian!(::BlockTridiagonalJacobian, cache, ΔY, R)
    (;
        matrix,
        derivative_flags,
        P_χ,
        A_blk,
        b_blk,
        x_blk,
        s_fld,
        r_ρ,
        r_e,
        r_q,
        r_u,
        cond_cache,
    ) = cache
    (; topography_flag) = derivative_flags
    has_q_tot = !isnothing(r_q)
    cu3 = @name(f.u₃)
    cuh = @name(c.uₕ)

    # Decoupled fields (c.uₕ, ρtke, number concentrations, sgsʲs, sfc) keep `-I`.
    @. ΔY = -(R)
    R_uₕ = R.c.uₕ
    if use_derivative(topography_flag)
        J_ρuh = matrix[@name(c.ρ), cuh]
        J_euh = matrix[@name(c.ρe_tot), cuh]
        @. r_ρ = R.c.ρ + J_ρuh * R_uₕ
        @. r_e = R.c.ρe_tot + J_euh * R_uₕ
        if has_q_tot
            J_quh = matrix[@name(c.ρq_tot), cuh]
            @. r_q = R.c.ρq_tot + J_quh * R_uₕ
        end
    else
        r_ρ = R.c.ρ
        r_e = R.c.ρe_tot
        has_q_tot && (r_q = R.c.ρq_tot)
    end
    J_uuh = matrix[cu3, cuh]
    @. r_u = R.f.u₃ + J_uuh * R_uₕ

    cond_names = sedimenting_mass_names(R)
    if !isnothing(cond_cache)
        _eliminate_condensates_rhs!(
            r_u,
            matrix,
            P_χ,
            cond_cache,
            R.c,
            R_uₕ,
            topography_flag,
            cond_names,
        )
    end

    # Eliminate boundary face 1 (`u_{3,1}`, outside the interleaved `x_k`) using
    # the exact `J_uu_eff[1, 1]` diagonal (handling any sponge at `z_1`) and
    # remove its `J_uu_eff[2, 1]` coupling from face 2 before packing `b_blk`.
    J_uu_eff = isnothing(cond_cache) ? matrix[cu3, cu3] : cond_cache.J_uu_eff
    ru1 = Fields.level(r_u, ClimaCore.Utilities.half)
    ru2 = Fields.level(r_u, ClimaCore.Utilities.PlusHalf(1))
    j_u11 = Fields.level(J_uu_eff, ClimaCore.Utilities.half)
    j_u21 = Fields.level(J_uu_eff, ClimaCore.Utilities.PlusHalf(1))
    @. ru1 = _bt_solve_face1(ru1, j_u11)
    @. ru2 = ru2 - _bt_mul_face21(j_u21, ru1)

    if has_q_tot
        @. b_blk = _bt_rhs4(r_ρ, r_e, r_q, ᶜtop_bias(r_u), s_fld)
    else
        @. b_blk = _bt_rhs3(r_ρ, r_e, ᶜtop_bias(r_u), s_fld)
    end
    MatrixFields.single_field_solve!(x_blk, A_blk, b_blk)

    Δu₃ = ΔY.f.u₃
    @. ΔY.c.ρ = getindex(x_blk, 1) * getindex(s_fld, 1)
    @. ΔY.c.ρe_tot = getindex(x_blk, 2) * getindex(s_fld, 2)
    if has_q_tot
        @. ΔY.c.ρq_tot = getindex(x_blk, 3) * getindex(s_fld, 3)
    end
    lb_u = Operators.BottomBiasedC2F(; bottom = Operators.SetValue(ru1))
    @. Δu₃ = lb_u(Geometry.Covariant3Vector(last(x_blk) * last(s_fld)))

    if !isnothing(cond_cache)
        _backsolve_condensates!(ΔY.c, matrix, P_χ, cond_cache, Δu₃, cond_names)
    end
    return ΔY
end

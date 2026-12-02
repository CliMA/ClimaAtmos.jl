@inline _band_diag(row::TridiagonalMatrixRow) = row.entries[2]
@inline _band_diag(row::DiagonalMatrixRow) = row.entries[1]

"""
    _WaterCoupledSolve(species_names, qt_name, ρ_name, n_iters)

`MatrixFields.FieldMatrixSolverAlgorithm` for a coupled water block
`(q_lcl, q_icl, q_rai, q_sno, [ρ,] q_tot)` (updraft specific contents with
`ρ_name = nothing`, or grid-mean densities with `ρ_name = @name(c.ρ)`) under 1M
implicit microphysics.

Each condensate row `μ` has the form
`B_μ Δq_μ + γ_μ (Δq_tot - Σ_ν Δq_ν) = b_μ`, where `B_μ = A_μ + M_μ - δ_μ` is
tridiagonal (`A_μ` advection/entrainment/diffusion minus `I`, `M_μ`
sedimentation, `δ_μ ≥ 0` pool-depletion rate) and `γ_μ = dtγ c_μ ≥ 0` is the
vapor-saturation coupling. When `ρ_name` is present, row `ρ` has
`A[ρ, ρ] Δρ + Σ_μ A[ρ, μ] Δq_μ = b_ρ` and row `q_tot` optionally couples to `ρ`
via `A[q_tot, ρ]`.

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
defect-correction passes to handle `δ_μ > 0`, `A_μ ≠ A_t`, and `A[q_tot, ρ]`.
"""
struct _WaterCoupledSolve{
    N <: NTuple{<:Any, MatrixFields.FieldName},
    QT <: MatrixFields.FieldName,
    R <: Union{Nothing, MatrixFields.FieldName},
} <: MatrixFields.FieldMatrixSolverAlgorithm
    species_names::N
    qt_name::QT
    ρ_name::R
    n_iters::Int
end
Base.zero(alg::_WaterCoupledSolve) = alg

function _water_coupled_solve!(
    alg::_WaterCoupledSolve,
    x,
    A,
    b,
    ws,
    solve_single!::F,
) where {F}
    snames = alg.species_names
    qt = alg.qt_name
    ρ_n = alg.ρ_name
    has_qt_ρ = !isnothing(ρ_n) && ((qt, ρ_n) in keys(A))
    A_tt = A[qt, qt]
    FT = Spaces.undertype(axes(x[qt]))
    z_FT = zero(FT)
    one_FT = one(FT)
    eps_FT = eps(FT)

    @. ws.A_v = A_tt
    MatrixFields.unrolled_foreach(
        map(tuple, snames, ws.B_mats, ws.α_s),
    ) do (μ, B_μ, α_μ)
        @inline
        A_μμ = A[μ, μ]
        A_μt = A[μ, qt]
        A_tμ = A[qt, μ]
        @. B_μ = A_μμ + A_μt
        @. α_μ = clamp(
            max(z_FT, _band_diag(A_tt) + _band_diag(A_tμ) - _band_diag(B_μ)) /
            max(eps_FT, -_band_diag(B_μ)),
            z_FT,
            one_FT - eps_FT,
        )
        @. ws.A_v -= DiagonalMatrixRow((one_FT - α_μ) * _band_diag(A_μt))
        return nothing
    end

    # Pass 1: vapor-elimination solve
    @. ws.rhs_v = b[qt]
    if has_qt_ρ
        # Approximate x_ρ0 = A[ρ, ρ]⁻¹ b[ρ] contribution to b[qt]
        solve_single!(ws.dx_ρ, A[ρ_n, ρ_n], b[ρ_n], ws.A_ρ_cache)
        @. ws.rhs_v -= A[qt, ρ_n] * ws.dx_ρ
    end
    MatrixFields.unrolled_foreach(map(tuple, snames, ws.α_s)) do (μ, α_μ)
        @inline
        @. ws.rhs_v -= (one_FT - α_μ) * b[μ]
        return nothing
    end
    solve_single!(ws.x_v, ws.A_v, ws.rhs_v, ws.A_v_cache)
    @. ws.rhs_t = b[qt]
    isnothing(ρ_n) || (@. ws.rhs_ρ = b[ρ_n])
    MatrixFields.unrolled_foreach(
        map(tuple, snames, ws.B_mats, ws.B_caches, ws.rhs_μ),
    ) do (μ, B_μ, B_c, rhs_m)
        @inline
        @. rhs_m = b[μ] - A[μ, qt] * ws.x_v
        solve_single!(x[μ], B_μ, rhs_m, B_c)
        @. ws.rhs_t -= A[qt, μ] * x[μ]
        isnothing(ρ_n) || (@. ws.rhs_ρ -= A[ρ_n, μ] * x[μ])
        return nothing
    end
    if !isnothing(ρ_n)
        solve_single!(x[ρ_n], A[ρ_n, ρ_n], ws.rhs_ρ, ws.A_ρ_cache)
        has_qt_ρ && (@. ws.rhs_t -= A[qt, ρ_n] * x[ρ_n])
    end
    solve_single!(x[qt], A_tt, ws.rhs_t, ws.A_t_cache)

    # Defect-correction passes for pool depletion (δ_μ > 0), A_μ ≠ A_t, and
    # A[qt, ρ]
    for _ in 2:alg.n_iters
        @. ws.x_v = x[qt]
        MatrixFields.unrolled_foreach(snames) do μ
            @inline
            @. ws.x_v -= x[μ]
            return nothing
        end
        @. ws.r_t = b[qt] - A_tt * x[qt]
        has_qt_ρ && (@. ws.r_t -= A[qt, ρ_n] * x[ρ_n])
        MatrixFields.unrolled_foreach(
            map(tuple, snames, ws.B_mats, ws.r_μ),
        ) do (μ, B_μ, r_m)
            @inline
            @. r_m = b[μ] - B_μ * x[μ] - A[μ, qt] * ws.x_v
            @. ws.r_t -= A[qt, μ] * x[μ]
            return nothing
        end
        @. ws.rhs_v = ws.r_t
        MatrixFields.unrolled_foreach(
            map(tuple, ws.r_μ, ws.α_s),
        ) do (r_m, α_μ)
            @inline
            @. ws.rhs_v -= (one_FT - α_μ) * r_m
            return nothing
        end
        solve_single!(ws.x_v, ws.A_v, ws.rhs_v, ws.A_v_cache)
        @. ws.rhs_t = ws.r_t
        isnothing(ρ_n) || (@. ws.rhs_ρ = z_FT)
        MatrixFields.unrolled_foreach(
            map(
                tuple,
                snames,
                ws.B_mats,
                ws.B_caches,
                ws.r_μ,
                ws.rhs_μ,
                ws.dx_μ,
            ),
        ) do (μ, B_μ, B_c, r_m, rhs_m, dx_m)
            @inline
            @. rhs_m = r_m - A[μ, qt] * ws.x_v
            solve_single!(dx_m, B_μ, rhs_m, B_c)
            @. x[μ] += dx_m
            @. ws.rhs_t -= A[qt, μ] * dx_m
            isnothing(ρ_n) || (@. ws.rhs_ρ -= A[ρ_n, μ] * dx_m)
            return nothing
        end
        if !isnothing(ρ_n)
            solve_single!(ws.dx_ρ, A[ρ_n, ρ_n], ws.rhs_ρ, ws.A_ρ_cache)
            @. x[ρ_n] += ws.dx_ρ
            has_qt_ρ && (@. ws.rhs_t -= A[qt, ρ_n] * ws.dx_ρ)
        end
        solve_single!(ws.dx_t, A_tt, ws.rhs_t, ws.A_t_cache)
        @. x[qt] += ws.dx_t
    end
    return nothing
end

@static if isdefined(MatrixFields, :field_matrix_solver_cache)
    function MatrixFields.field_matrix_solver_cache(
        alg::_WaterCoupledSolve,
        A,
        b,
    )
        snames = alg.species_names
        qt = alg.qt_name
        ρ_n = alg.ρ_name
        B_mats = map(μ -> similar(A[μ, μ]), snames)
        B_caches = map(
            (B_μ, μ) -> MatrixFields.single_field_solver_cache(B_μ, b[μ]),
            B_mats,
            snames,
        )
        A_v = similar(A[qt, qt])
        A_v_cache = MatrixFields.single_field_solver_cache(A_v, b[qt])
        A_t_cache = MatrixFields.single_field_solver_cache(A[qt, qt], b[qt])
        A_ρ_cache =
            isnothing(ρ_n) ? nothing :
            MatrixFields.single_field_solver_cache(A[ρ_n, ρ_n], b[ρ_n])
        rhs_ρ = isnothing(ρ_n) ? nothing : similar(b[ρ_n])
        dx_ρ = isnothing(ρ_n) ? nothing : similar(b[ρ_n])
        α_s = map(μ -> similar(b[μ]), snames)
        rhs_μ = map(μ -> similar(b[μ]), snames)
        r_μ = map(μ -> similar(b[μ]), snames)
        dx_μ = map(μ -> similar(b[μ]), snames)
        return (;
            B_mats,
            B_caches,
            A_v,
            A_v_cache,
            A_t_cache,
            A_ρ_cache,
            rhs_ρ,
            dx_ρ,
            α_s,
            rhs_μ,
            r_μ,
            dx_μ,
            rhs_v = similar(b[qt]),
            x_v = similar(b[qt]),
            rhs_t = similar(b[qt]),
            r_t = similar(b[qt]),
            dx_t = similar(b[qt]),
        )
    end

    function MatrixFields.check_field_matrix_solver(
        alg::_WaterCoupledSolve,
        cache,
        A,
        b,
    )
        qt = alg.qt_name
        ρ_n = alg.ρ_name
        MatrixFields.check_single_field_solver(A[qt, qt], b[qt])
        MatrixFields.check_single_field_solver(cache.A_v, b[qt])
        isnothing(ρ_n) ||
            MatrixFields.check_single_field_solver(A[ρ_n, ρ_n], b[ρ_n])
        MatrixFields.unrolled_foreach(
            map(tuple, cache.B_mats, alg.species_names),
        ) do (B_μ, μ)
            @inline
            MatrixFields.check_single_field_solver(B_μ, b[μ])
            return nothing
        end
        return nothing
    end

    function MatrixFields.run_field_matrix_solver!(
        alg::_WaterCoupledSolve,
        cache,
        x,
        A,
        b,
    )
        _water_coupled_solve!(
            alg,
            x,
            A,
            b,
            cache,
            (dest, M, rhs, sc) ->
                MatrixFields.single_field_solve!(sc, dest, M, rhs),
        )
        return nothing
    end
else
    # ClimaCore >= 1.0.9 uses pooled temporaries outside fused column kernels.
    MatrixFields.is_debugging(::_WaterCoupledSolve) = true
    MatrixFields.band_solve_steps(::_WaterCoupledSolve, x, A, b) = ()

    function MatrixFields.check_field_matrix_solver(
        alg::_WaterCoupledSolve,
        A,
        b,
    )
        qt = alg.qt_name
        ρ_n = alg.ρ_name
        MatrixFields.check_single_field_solver(A[qt, qt], b[qt])
        isnothing(ρ_n) ||
            MatrixFields.check_single_field_solver(A[ρ_n, ρ_n], b[ρ_n])
        MatrixFields.unrolled_foreach(alg.species_names) do μ
            @inline
            MatrixFields.check_single_field_solver(A[μ, μ], b[μ])
            return nothing
        end
        return nothing
    end

    function MatrixFields.run_field_matrix_solver!(
        alg::_WaterCoupledSolve,
        x,
        A,
        b,
        _,
        pool,
    )
        snames = alg.species_names
        qt = alg.qt_name
        ρ_n = alg.ρ_name
        B_mats = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, A[μ, μ]),
            snames,
        )
        B_caches = MatrixFields.unrolled_map(_ -> nothing, snames)
        A_v = MatrixFields.pooled(similar, pool, A[qt, qt])
        rhs_ρ =
            isnothing(ρ_n) ? nothing :
            MatrixFields.pooled(similar, pool, x[ρ_n])
        dx_ρ =
            isnothing(ρ_n) ? nothing :
            MatrixFields.pooled(similar, pool, x[ρ_n])
        α_s = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, x[μ]),
            snames,
        )
        rhs_μ = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, x[μ]),
            snames,
        )
        r_μ = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, x[μ]),
            snames,
        )
        dx_μ = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, x[μ]),
            snames,
        )
        ws = (;
            B_mats,
            B_caches,
            A_v,
            A_v_cache = nothing,
            A_t_cache = nothing,
            A_ρ_cache = nothing,
            rhs_ρ,
            dx_ρ,
            α_s,
            rhs_μ,
            r_μ,
            dx_μ,
            rhs_v = MatrixFields.pooled(similar, pool, x[qt]),
            x_v = MatrixFields.pooled(similar, pool, x[qt]),
            rhs_t = MatrixFields.pooled(similar, pool, x[qt]),
            r_t = MatrixFields.pooled(similar, pool, x[qt]),
            dx_t = MatrixFields.pooled(similar, pool, x[qt]),
        )
        _water_coupled_solve!(
            alg,
            x,
            A,
            b,
            ws,
            (dest, M, rhs, _) ->
                MatrixFields.single_field_solve!(dest, M, rhs, pool),
        )
        return x
    end
end

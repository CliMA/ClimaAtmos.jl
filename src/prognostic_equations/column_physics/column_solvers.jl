#####
##### Kernels shared by the serial column sweeps of the split step: tridiagonal
##### factor/solve helpers, face conductances, scalar flux limiters, surface
##### flux conversions, the standalone surface moisture flux cap, and the
##### thermodynamic state of a cell. Parallel fused vertical solvers (implicit
##### diffusion, implicit FCT transport, mass-flux projection/integration) come
##### from ClimaCore's `ColumnSolvers` and `Operators`. The kernels allocate
##### nothing and run inside `DataLayouts.foreach_column` kernels on CPUs and
##### GPUs.
#####

"""
    thomas_pivot(d, u, l, c_prev)

Compute one row of Thomas forward elimination for a tridiagonal system assembled
row by row. Given the row's diagonal `d`, superdiagonal `u`, subdiagonal `l`,
and the normalized superdiagonal `c_prev` of the previous row (`zero` for the
first row), return the inverse pivot `w = inv(d - l * c_prev)` and normalized
superdiagonal `c = w * u`.
"""
@inline function thomas_pivot(d, u, l, c_prev)
    w = inv(d - l * c_prev)
    return w, w * u
end

# Row-indexed subdiagonal of a symmetric tridiagonal matrix with superdiagonal
# `offdiag`: row `k` holds `offdiag[k - 1]'`.
struct _SymmetricSubdiagonal{A}
    offdiag::A
end
Base.@propagate_inbounds Base.getindex(l::_SymmetricSubdiagonal, k::Integer) =
    l.offdiag[k - 1]'

# Scalars multiply as `(w * u) * y`; block entries (`SMatrix`, `Tensor{2}`)
# multiply as `w * (u * y)`.
@inline _backsub_term(w::Number, u::Number, y) = (w * u) * y
@inline _backsub_term(w, u, y) = w * (u * y)

"""
    band_matrix_factor!(
        ::Type{<:MatrixFields.TridiagonalMatrixRow},
        inv_pivot, lower, diag, upper, [n = column_length(inv_pivot)],
    )
    band_matrix_factor!(
        ::Type{<:LinearAlgebra.SymTridiagonal},
        inv_pivot, diag, offdiag, [n = column_length(inv_pivot)],
    )

Factor an `n × n` tridiagonal matrix in place by Thomas elimination without
pivoting, writing the inverse pivots `w[k]` into `inv_pivot[1:n]` for reuse
across right-hand sides via `band_matrix_solve_factored!`.
"""
@inline function band_matrix_factor!(
    ::Type{<:MatrixFields.TridiagonalMatrixRow},
    inv_pivot,
    lower,
    diag,
    upper,
    n::Integer = column_length(inv_pivot),
)
    n < 1 && return nothing
    @inbounds begin
        w = inv(diag[1])
        inv_pivot[1] = w
        for k in 2:n
            w = inv(diag[k] - lower[k] * (w * upper[k - 1]))
            inv_pivot[k] = w
        end
    end
    return nothing
end

@inline band_matrix_factor!(
    ::Type{<:LinearAlgebra.SymTridiagonal},
    inv_pivot,
    diag,
    offdiag,
    n::Integer = column_length(inv_pivot),
) = band_matrix_factor!(
    MatrixFields.TridiagonalMatrixRow,
    inv_pivot,
    _SymmetricSubdiagonal(offdiag),
    diag,
    offdiag,
    n,
)

"""
    band_matrix_solve_factored!(
        ::Type{<:MatrixFields.TridiagonalMatrixRow},
        x, rhs, inv_pivot, lower, upper, [n = column_length(x)],
    )
    band_matrix_solve_factored!(
        ::Type{<:LinearAlgebra.SymTridiagonal},
        x, rhs, inv_pivot, offdiag, [n = column_length(x)],
    )

Solve `A * x = rhs` for an `n × n` tridiagonal matrix `A` factored by
`band_matrix_factor!`, writing the solution into `x[1:n]`.
"""
@inline function band_matrix_solve_factored!(
    ::Type{<:MatrixFields.TridiagonalMatrixRow},
    x,
    rhs,
    inv_pivot,
    lower,
    upper,
    n::Integer = column_length(x),
)
    n < 1 && return nothing
    @inbounds begin
        y = inv_pivot[1] * rhs[1]
        x[1] = y
        for k in 2:n
            y = inv_pivot[k] * (rhs[k] - lower[k] * y)
            x[k] = y
        end
        for k′ in 1:(n - 1)
            k = n - k′
            y = x[k] - _backsub_term(inv_pivot[k], upper[k], y)
            x[k] = y
        end
    end
    return nothing
end

@inline band_matrix_solve_factored!(
    ::Type{<:LinearAlgebra.SymTridiagonal},
    x,
    rhs,
    inv_pivot,
    offdiag,
    n::Integer = column_length(x),
) = band_matrix_solve_factored!(
    MatrixFields.TridiagonalMatrixRow,
    x,
    rhs,
    inv_pivot,
    _SymmetricSubdiagonal(offdiag),
    offdiag,
    n,
)

# Zalesak flux-correction ratio `min(1, Q / P)` of the ClimaCore FCT operators,
# shared by the two-stream EDMF limiters.
const zalesak_ratio = Operators.zalesak_ratio

"""
    donor_limit_face_flux!(JF, mass_density, ᶜJ, Δt, [nz = column_length(mass_density)])

Scale interior extensive face fluxes `JF[2:nz]` in place so that the total
interior outflow of each cell `k ∈ 1:nz` over step `Δt` does not exceed its
nonnegative extensive mass `ᶜJ[k] * max(0, mass_density[k])`.
"""
@inline function donor_limit_face_flux!(
    JF,
    mass_density,
    ᶜJ,
    Δt,
    nz::Integer = column_length(mass_density),
)
    FT = float(promote_type(eltype(JF), eltype(mass_density), eltype(ᶜJ)))
    Δt_ft = convert(FT, Δt)
    ε = floatmin(FT)
    @inbounds for k in 1:nz
        JF_top = k < nz ? convert(FT, JF[k + 1]) : zero(FT)
        JF_bot = k > 1 ? convert(FT, JF[k]) : zero(FT)
        leaves_top = JF_top > zero(FT)
        leaves_bot = JF_bot < zero(FT)
        out_k =
            Δt_ft * ifelse(leaves_top, JF_top, zero(FT)) +
            Δt_ft * ifelse(leaves_bot, -JF_bot, zero(FT))
        avail_k = ᶜJ[k] * max(zero(FT), mass_density[k])
        is_limited = (out_k > avail_k) & (out_k > ε)
        ratio = ifelse(
            is_limited,
            avail_k / ifelse(is_limited, out_k, one(FT)),
            one(FT),
        )
        if k < nz
            JF[k + 1] = ifelse(leaves_top, JF_top * ratio, JF_top)
        end
        if k > 1
            JF[k] = ifelse(leaves_bot, JF_bot * ratio, JF_bot)
        end
    end
    return nothing
end

"""
    vertical_face_conductance(lg, w)

Return the symmetric extensive vertical face conductance `G_f = lg.J * g³³ * w`
at a face with `Geometry.LocalGeometry` `lg` and diffusivity weight `w`.
"""
@inline vertical_face_conductance(lg, w) = lg.J * parent(lg.gⁱʲ)[end] * w

"""
    assemble_diffusion_matrix!(diag, offdiag, ᶜJ, ᶜρ, ᶠlg, ᶠw, Δt, [nz = column_length(diag)])

Assemble the symmetric tridiagonal backward-Euler vertical diffusion matrix
`A = J ρ - Δt ∂₃(G ∂₃ ·)` with zero-flux boundaries into `diag[1:nz]` and
`offdiag[1:(nz - 1)]`.
"""
@inline function assemble_diffusion_matrix!(
    diag,
    offdiag,
    ᶜJ,
    ᶜρ,
    ᶠlg,
    ᶠw,
    Δt,
    nz::Integer = column_length(diag),
)
    FT = eltype(diag)
    Δt_ft = convert(FT, Δt)
    @inbounds begin
        G_bot = zero(FT)
        for k in 1:nz
            G_top =
                k < nz ?
                convert(FT, vertical_face_conductance(ᶠlg[k + 1], ᶠw[k + 1])) :
                zero(FT)
            diag[k] = ᶜJ[k] * ᶜρ[k] + Δt_ft * (G_top + G_bot)
            if k < nz
                offdiag[k] = -Δt_ft * G_top
            end
            G_bot = G_top
        end
    end
    return nothing
end

"""
    surface_c3_flux_factor(ᶠlg_bot)

Factor `ᶠJ[1] * ᶠg³³[1]` converting a surface `C3` flux vector component
`ρ_flux.u₃` to cell-1 extensive flux, matching `ᶜdivᵥ` on flat and terrain
grids.
"""
@inline function surface_c3_flux_factor(ᶠlg_bot)
    return ᶠlg_bot.J * parent(ᶠlg_bot.gⁱʲ)[end]
end

# Whether the surface flux scheme prescribes `shf`/`lhf` (so `ρ_flux_h_tot`
# varies with `ρ_flux_q_tot` by `LH_v0` rather than `enthalpy_vapor(T_sfc) + Φ_sfc`).
@inline _is_prescribed_sfc_flux(flux_scheme) =
    flux_scheme isa SurfaceConditions.MoninObukhov &&
    !isnothing(flux_scheme.fluxes)

"""
    _cap_standalone_sfc_moisture_flux!(
        sfc_q_fv, sfc_h_fv, sfc_T_fv, ᶠlg_bot, avail_1, Δt, tps, is_prescribed,
    )

Cap a downward standalone surface moisture flux `JF_sfc_q` so that it cannot
withdraw more than the available cell-1 effective water mass `avail_1` over
`Δt`. When the cap binds, write the capped flux back to `sfc_q_fv[]` and adjust
`sfc_h_fv[]` by the matching vapor enthalpy change so that the enthalpy solve
and slab ocean remain energy-consistent.
"""
@inline function _cap_standalone_sfc_moisture_flux!(
    sfc_q_fv,
    sfc_h_fv,
    sfc_T_fv,
    ᶠlg_bot,
    avail_1::FT,
    Δt::FT,
    tps,
    is_prescribed::Bool,
) where {FT}
    sfc_factor = surface_c3_flux_factor(ᶠlg_bot)
    ρ_flux_q_old = @inbounds _c3_scalar(sfc_q_fv[])
    JF_sfc_q = sfc_factor * ρ_flux_q_old
    Δt > zero(FT) || return JF_sfc_q
    JF_sfc_q_lim = max(JF_sfc_q, -max(zero(FT), avail_1) / Δt)
    if JF_sfc_q_lim != JF_sfc_q
        ρ_flux_q_new = JF_sfc_q_lim / sfc_factor
        Δρ_flux_q = ρ_flux_q_new - ρ_flux_q_old
        h_adj = if is_prescribed
            TD.Parameters.LH_v0(tps)
        else
            T_sfc = @inbounds sfc_T_fv[]
            TD.enthalpy_vapor(tps, T_sfc) +
            geopotential(TD.Parameters.grav(tps), ᶠlg_bot.coordinates.z)
        end
        @inbounds begin
            sfc_q_fv[] = C3(ρ_flux_q_new)
            ρ_flux_h_old = _c3_scalar(sfc_h_fv[])
            sfc_h_fv[] = C3(ρ_flux_h_old + Δρ_flux_q * h_adj)
        end
    end
    return JF_sfc_q_lim
end

# Scalar component of a Covariant3Vector.
@inline _c3_scalar(v::Geometry.Covariant3Vector) = v.u₃

"""
    cell_thermo_state(
        thermo_params, Val(HasNonEquil), Val(HasQ),
        ρ, ρe_tot, Φ, K, q_tot, q_liq, q_ice,
    )

Temperature and condensate partition `(; T, q_liq, q_ice)` of a cell from its
conserved state: density `ρ`, total energy `ρe_tot`, geopotential `Φ`, kinetic
energy `K`, and specific humidities, which the caller clamps at zero where
the state can undershoot. Without `HasQ`, the cell is dry. With `HasNonEquil`,
the partition is the given total liquid `q_liq` and ice `q_ice` (cloud plus
precipitation). Otherwise, the partition follows from a saturation adjustment
of `q_tot`, and `q_liq` and `q_ice` are ignored.
"""
@inline function cell_thermo_state(
    thermo_params,
    ::Val{HasNonEquil},
    ::Val{HasQ},
    ρ::FT,
    ρe_tot::FT,
    Φ::FT,
    K::FT,
    q_tot::FT,
    q_liq::FT,
    q_ice::FT,
) where {HasNonEquil, HasQ, FT}
    e_int = ρe_tot / max(ρ, eps(FT)) - K - Φ
    if !HasQ
        T = TD.air_temperature(
            thermo_params, e_int, zero(FT), zero(FT), zero(FT),
        )
        return (; T, q_liq = zero(FT), q_ice = zero(FT))
    elseif HasNonEquil
        T = TD.air_temperature(thermo_params, e_int, q_tot, q_liq, q_ice)
        return (; T, q_liq, q_ice)
    else
        sa = TD.saturation_adjustment(
            thermo_params, TD.ρe(), ρ, e_int, q_tot; maxiter = 4,
        )
        return (; T = sa.T, q_liq = sa.q_liq, q_ice = sa.q_ice)
    end
end

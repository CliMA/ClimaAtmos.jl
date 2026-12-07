#####
##### Kernels shared by the column sweeps of the split step: tridiagonal
##### solves, face conductances, flux limiters, face reconstruction, and the
##### thermodynamic state of a cell. They act on column views of field values
##### (or on any indexable with the same indices), allocate nothing, and run
##### inside `DataLayouts.foreach_column` kernels on CPUs and GPUs.
#####

# Thread-local column and face scratch arrays sized to the compile-time level
# count of a column `DataLayout`. On GPUs, thread-local `MVector`s live in
# warp-interleaved local memory (L1-cached and coalesced across lanes),
# avoiding stride-`Nz` uncoalesced traffic to global `VIJFH` scratch fields and
# freeing base-pointer registers; on CPUs, LLVM stack-allocates them.
@inline _col_local_buf(::Type{FT}, fv) where {FT} =
    SA.MVector{DataLayouts.nlevels(fv), FT}(undef)
@inline _face_local_buf(::Type{FT}, fv) where {FT} =
    SA.MVector{DataLayouts.nlevels(fv) + 1, FT}(undef)
@inline _col_local_buf(::Type{FT}, ::SA.MVector{N}) where {FT, N} =
    SA.MVector{N, FT}(undef)
@inline _face_local_buf(::Type{FT}, ::SA.MVector{N}) where {FT, N} =
    SA.MVector{N + 1, FT}(undef)

"""
    thomas_pivot(d, u, l, c_prev)

One row of the forward elimination of the Thomas algorithm, for a tridiagonal
system that a sweep assembles row by row. With the diagonal `d`, the
superdiagonal `u`, and the subdiagonal `l` of the row, and the normalized
superdiagonal `c_prev` of the row above (zero for the first row), return the
inverse pivot `w = 1 / (d - l c_prev)` and the normalized superdiagonal
`c = u w`.

The right-hand side of the row follows as `r = (rhs - l * r_prev) * w`, with
`r_prev = 0` for the first row. The solution of the last row is its `r`, and
the back substitution is `x = r - c * x_above` for the rows below it.
"""
@inline function thomas_pivot(d, u, l, c_prev)
    w = inv(d - l * c_prev)
    return w, u * w
end

"""
    tridiag_factor!(inv_pivot, diag, upper, lower, nz)

Factor the `nz × nz` tridiagonal matrix with diagonal `diag[1:nz]`,
superdiagonal `upper[1:(nz - 1)]`, and subdiagonal `lower[1:(nz - 1)]` (row `k`
reads `lower[k - 1]`, `diag[k]`, `upper[k]`) for `tridiag_solve!`:
`inv_pivot[1:nz]` receives the inverse pivots of the Thomas elimination.
`inv_pivot` may alias `diag`; `upper` and `lower` stay as they are and are
passed to `tridiag_solve!` again.

The elimination does not pivot, which is stable for the diagonally dominant
matrices of the implicit column solves. Sweeps that solve with one matrix for
several right-hand sides factor it once.
"""
@inline function tridiag_factor!(inv_pivot, diag, upper, lower, nz)
    @inbounds begin
        w = inv(diag[1])
        inv_pivot[1] = w
        for k in 2:nz
            w = inv(diag[k] - lower[k - 1] * (upper[k - 1] * w))
            inv_pivot[k] = w
        end
    end
    return nothing
end

"""
    tridiag_solve!(x, rhs, inv_pivot, upper, lower, nz)

Solve `A x = rhs` for the tridiagonal matrix `A` with superdiagonal `upper`
and subdiagonal `lower` whose inverse pivots `tridiag_factor!` stored in
`inv_pivot`. `x` may alias `rhs`; otherwise `rhs` stays intact.
"""
@inline function tridiag_solve!(x, rhs, inv_pivot, upper, lower, nz)
    @inbounds begin
        y = rhs[1] * inv_pivot[1]
        x[1] = y
        for k in 2:nz
            y = (rhs[k] - lower[k - 1] * y) * inv_pivot[k]
            x[k] = y
        end
        for k in (nz - 1):-1:1
            y = x[k] - (upper[k] * inv_pivot[k]) * y
            x[k] = y
        end
    end
    return nothing
end

"""
    assemble_diffusion_matrix!(
        diag, offdiag, ᶜJ_fv, ᶜρ_fv, ᶠlg_fv, ᶠw_fv, Δt, nz,
    )

Assemble the backward-Euler matrix `J ρ - Δt ∂(G ∂·)` of vertical diffusion of
a specific quantity with zero-flux boundaries. The diagonal is
`diag[k] = J_k ρ_k + Δt (G_k + G_{k+1})`, and the symmetric off-diagonal
`offdiag[k] = -Δt G_{k+1}` couples cells `k` and `k + 1`, with the conductance
`G_f = face_conductance(ᶠlg_fv[f], ᶠw_fv[f])` of the interior face `f` between
cells `f - 1` and `f`. `offdiag` serves as both `upper` and `lower` of
`tridiag_factor!` and `tridiag_solve!`. Each column of the matrix sums to
`J_k ρ_k`, so it is an M-matrix and the solve conserves the column integral.
"""
@inline function assemble_diffusion_matrix!(
    diag,
    offdiag,
    ᶜJ_fv,
    ᶜρ_fv,
    ᶠlg_fv,
    ᶠw_fv,
    Δt,
    nz,
)
    FT = typeof(Δt)
    @inbounds begin
        G_bot = zero(FT)
        for k in 1:nz
            G_top =
                k < nz ? face_conductance(ᶠlg_fv[k + 1], ᶠw_fv[k + 1]) :
                zero(FT)
            diag[k] = ᶜJ_fv[k] * ᶜρ_fv[k] + Δt * (G_top + G_bot)
            if k < nz
                offdiag[k] = -Δt * G_top
            end
            G_bot = G_top
        end
    end
    return nothing
end

"""
    face_conductance(ᶠlg_f, ᶠw_f)

Symmetric face conductance `G_f = ᶠJ[f] * ᶠg³³[f] * ᶠw_f` for face weight
`ᶠw_f` (such as `ᶠinterp(ρ) * K_h`).
"""
@inline function face_conductance(ᶠlg_f, ᶠw_f)
    return ᶠlg_f.J * parent(ᶠlg_f.gⁱʲ)[end] * ᶠw_f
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

# Extract scalar component of a Covariant3Vector or extensive face mass flux.
@inline _c3_scalar(v::Geometry.Covariant3Vector) = v.u₃
@inline _extensive_face_flux(val::Real, ᶠlg_f) = val
@inline _extensive_face_flux(val::Geometry.Contravariant3Vector, ᶠlg_f) =
    ᶠlg_f.J * val.u³
@inline _extensive_face_flux(val::Geometry.Covariant3Vector, ᶠlg_f) =
    ᶠlg_f.J * parent(ᶠlg_f.gⁱʲ)[end] * val.u₃

"""
    zalesak_ratio(P, Q)

Zalesak flux-correction ratio `min(1, Q / P)` of a cell with the demand
`P ≥ 0` of its antidiffusive (or outgoing) fluxes and the capacity `Q ≥ 0`.
The ratio is `1` for `P ≤ 0`, so that a scalar without fluxes (such as a
condensate in clear air) leaves a limiter it shares with other scalars open.
"""
@inline function zalesak_ratio(P, Q)
    FT = typeof(P)
    return ifelse(P <= zero(FT), one(FT), ifelse(Q >= P, one(FT), Q / P))
end

"""
    upwind3_face_increment(F, f, nz, χ, h)

Increment `χ_f - χ_c` of the third-order upwind finite-volume reconstruction
of the cell averages `χ[1:nz]` at the interior face `f ∈ 2:nz` (between cells
`f - 1` and `f`) over the upwind cell value `χ_c`, the cell below the face for
a flux `F ≥ 0` and the cell above otherwise. `h[1:nz]` are the cell
thicknesses, in any measure that is proportional to the cell volume along the
column (`ᶜJ` or `Δz`).

The reconstruction differentiates the quadratic that interpolates the
primitive of `χ` over the far-upwind, upwind, and downwind cells; on a uniform
grid, it is `(-χ_u + 5 χ_c + 2 χ_d) / 6 - χ_c`. At the faces next to the
boundary, where the far-upwind cell is missing, it is the linear interpolation
between the two cells. The increment is linear in `χ` and vanishes for a
constant.
"""
@inline function upwind3_face_increment(F, f::Int, nz::Int, χ, h)
    FT = typeof(F)
    @inbounds if F >= zero(FT)
        χ_c = χ[f - 1]
        χ_d = χ[f]
        h_c = h[f - 1]
        h_d = h[f]
        if f == 2
            return h_c * (χ_d - χ_c) / (h_c + h_d)
        else
            χ_u = χ[f - 2]
            h_uc = h[f - 2] + h_c
            return (h_c / (h_uc + h_d)) * (
                (h_uc / (h_c + h_d)) * (χ_d - χ_c) +
                (h_d / h_uc) * (χ_c - χ_u)
            )
        end
    else
        χ_c = χ[f]
        χ_d = χ[f - 1]
        h_c = h[f]
        h_d = h[f - 1]
        if f == nz
            return h_c * (χ_d - χ_c) / (h_c + h_d)
        else
            χ_u = χ[f + 1]
            h_uc = h[f + 1] + h_c
            return (h_c / (h_uc + h_d)) * (
                (h_uc / (h_c + h_d)) * (χ_d - χ_c) +
                (h_d / h_uc) * (χ_c - χ_u)
            )
        end
    end
end

"""
    upwind3_face_value(F, f, nz, χ, h)

Third-order upwind finite-volume face value of `χ` at the interior face `f`:
the upwind cell value plus `upwind3_face_increment(F, f, nz, χ, h)`.
"""
@inline function upwind3_face_value(F, f::Int, nz::Int, χ, h)
    χ_c = @inbounds F >= zero(F) ? χ[f - 1] : χ[f]
    return χ_c + upwind3_face_increment(F, f, nz, χ, h)
end

"""
    FaceDifferences(ᶠz)

Lazy vector of the differences `ᶠz[k + 1] - ᶠz[k]` of a face-valued column:
the thicknesses `Δz` of the cells, for `upwind3_face_increment`.
"""
struct FaceDifferences{A}
    ᶠz::A
end
Base.@propagate_inbounds Base.getindex(Δ::FaceDifferences, k::Int) =
    Δ.ᶠz[k + 1] - Δ.ᶠz[k]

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

"""
    donor_limit_face_flux!(JF, mass_density, ᶜJ_fv, Δt, nz)

Scale the conservative face fluxes `JF[1:(nz + 1)]` in place so that the
outflow of each cell over `Δt` stays within its content
`ᶜJ_fv[k] * max(0, mass_density[k])`, and an explicit flux divergence keeps
`mass_density ≥ 0`. The cells are visited from the bottom up, and each one
scales its outgoing fluxes by one ratio.
"""
@inline function donor_limit_face_flux!(JF, mass_density, ᶜJ_fv, Δt, nz)
    FT = typeof(Δt)
    ε = floatmin(FT)
    @inbounds for k in 1:nz
        out_k = zero(FT)
        if k < nz && JF[k + 1] > zero(FT)
            out_k += Δt * JF[k + 1]
        end
        if k > 1 && JF[k] < zero(FT)
            out_k += Δt * (-JF[k])
        end
        avail_k = ᶜJ_fv[k] * max(zero(FT), mass_density[k])
        if out_k > avail_k && out_k > ε
            ratio = avail_k / out_k
            if k < nz && JF[k + 1] > zero(FT)
                JF[k + 1] *= ratio
            end
            if k > 1 && JF[k] < zero(FT)
                JF[k] *= ratio
            end
        end
    end
    return nothing
end

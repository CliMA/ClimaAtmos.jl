#####
##### Helpers shared by the level-parallel column physics solvers of the split
##### step: face conductances, donor-limiting operators (`_donor_scale`),
##### symmetric diffusion tridiagonal assembly (`_SymmetricDiffusionMatrixF2C`)
##### and solve-plus-refinement helpers (`_solve_symmetric_diffusion_flux`,
##### `_solve_symmetric_diffusion_increment`), boundary and pointwise helpers
##### (`_zero_boundary_op`, `_AddLevel1`, `_GetComponent`, `_pack_svector`,
##### `_c3_scalar`, `_ct3_scalar`), strictly downward conservative borrowing
##### scans (`_borrow_downward_scan_step`, `_borrow_upward_mass_scan_step`,
##### `_borrow_upward_energy_scan_step`, `_apply_downward_borrow_scalar`), surface flux
##### conversions, the standalone surface moisture flux cap, and the
##### thermodynamic state of a cell.
##### Parallel fused vertical solvers (implicit diffusion, implicit FCT
##### transport, mass-flux projection/integration) come from ClimaCore's
##### `ColumnSolvers`, `MatrixFields`, and `Operators`. The helpers allocate
##### nothing and run inside `DataLayouts.foreach_column` and
##### `DataLayouts.foreach_point` kernels on CPUs and GPUs.
#####

# Zalesak flux-correction ratio `min(1, Q / P)` of the ClimaCore FCT operators,
# shared by the two-stream EDMF and blended cloud limiters.
const zalesak_ratio = Operators.zalesak_ratio

# Relative density floor for unified vertical-transport density rewind and
# per-substep `ᶜρ_adv` updates (`vertical_transport_step.jl`,
# `edmf_updraft_sweep.jl`). This is a non-conservative crash guard that binds
# only if vertical mass-flux divergence would remove >99.9% of a cell's mass in
# one (sub)step, injecting unrecorded mass and geopotential energy (`δρ Φ`)
# rather than allowing negative density or division by zero.
@inline _density_floor_fraction(::Type{FT}) where {FT} = FT(1e-3)

# Cell-center donor-limiting outflow ratio
# `zalesak_ratio(Δt * (max(0, JF_top) + max(0, -JF_bot)), J * max(0, mass))`.
struct _DonorLimitCellRatioF2C{FT} <: Operators.FiniteDifferenceOperator
    Δt::FT
end
Operators.return_space(::_DonorLimitCellRatioF2C, ᶠJF, ᶜmass, ᶜJ) =
    Operators.check_faces(ᶠJF) && Operators.check_centers(ᶜmass, ᶜJ) &&
    Fields.shared_space(ᶜJ)
Operators.return_eltype(::_DonorLimitCellRatioF2C{FT}, ᶠJF, ᶜmass, ᶜJ) where {FT} = FT
Operators.stencil_interior_width(::_DonorLimitCellRatioF2C, ᶠJF, ᶜmass, ᶜJ) =
    ((-Operators.half, Operators.half), (0, 0), (0, 0))
Operators.reads_without_branching(::_DonorLimitCellRatioF2C) = true
Operators.reads_neighbors(::_DonorLimitCellRatioF2C, ᶠJF, ᶜmass, ᶜJ) =
    (Val(true), Val(false), Val(false))
Base.@propagate_inbounds Operators.stencil_value(
    op::_DonorLimitCellRatioF2C, space, idx, ᶠJF, ᶜmass, ᶜJ,
) = Operators.stencil_interior(op, space, idx, ᶠJF, ᶜmass, ᶜJ)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_DonorLimitCellRatioF2C{FT}, space, idx, ᶠJF, ᶜmass, ᶜJ,
) where {FT}
    z = zero(FT)
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    JF_bot = ifelse(idx > c_lo, Operators.column_value(ᶠJF, space, idx - Operators.half), z)
    JF_top = ifelse(idx < c_hi, Operators.column_value(ᶠJF, space, idx + Operators.half), z)
    out_k = op.Δt * (max(z, JF_top) + max(z, -JF_bot))
    avail_k =
        Operators.column_value(ᶜJ, space, idx) *
        max(z, Operators.column_value(ᶜmass, space, idx))
    return zalesak_ratio(out_k, avail_k)
end

# Upwind donor scale factor `ifelse(F_f == 0, 1, ifelse(F_f >= 0, r_lo, r_hi))`
# on interior faces (`1` on boundary faces).
struct _DonorScaleFaceC2F <: Operators.FiniteDifferenceOperator end
Operators.return_space(::_DonorScaleFaceC2F, ᶠF, ᶜr) =
    Operators.check_faces(ᶠF) && Operators.check_centers(ᶜr) && Fields.shared_space(ᶠF)
Operators.return_eltype(::_DonorScaleFaceC2F, ᶠF, ᶜr) = eltype(ᶜr)
Operators.stencil_interior_width(::_DonorScaleFaceC2F, ᶠF, ᶜr) =
    ((0, 0), (-Operators.half, Operators.half))
Operators.reads_without_branching(::_DonorScaleFaceC2F) = true
Operators.reads_neighbors(::_DonorScaleFaceC2F, ᶠF, ᶜr) = (Val(false), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_DonorScaleFaceC2F, space, idx, ᶠF, ᶜr,
) = Operators.stencil_interior(op, space, idx, ᶠF, ᶜr)
Base.@propagate_inbounds function Operators.stencil_interior(
    ::_DonorScaleFaceC2F, space, idx, ᶠF, ᶜr,
)
    FT = eltype(ᶜr)
    z = zero(FT)
    o = one(FT)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    F_f = Operators.column_value(ᶠF, space, idx)
    r_lo = Operators.column_value(ᶜr, space, clamp(idx - Operators.half, c_lo, c_hi))
    r_hi = Operators.column_value(ᶜr, space, clamp(idx + Operators.half, c_lo, c_hi))
    return ifelse(is_boundary | (F_f == z), o, ifelse(F_f >= z, r_lo, r_hi))
end

# Upwind donor-limiting face scale factor `ᶠr ∈ [0, 1]` bounding outward
# extensive face fluxes `ᶠjf` over `Δt` by each cell's available mass
# `ᶜJ * max(0, ᶜmass)`.
@inline function _donor_scale(ᶠjf, ᶜmass, ᶜJ, Δt)
    don_r = _DonorLimitCellRatioF2C(Δt)
    don_s = _DonorScaleFaceC2F()
    ᶜr = @. don_r(ᶠjf, ᶜmass, ᶜJ)
    return @. don_s(ᶠjf, ᶜr)
end

# Boundary operator setting the bottom and top face values to `z`.
@inline _zero_boundary_op(z) = Operators.SetBoundaryOperator(;
    bottom = Operators.SetValue(z),
    top = Operators.SetValue(z),
)

"""
    vertical_face_conductance(lg, w)

Return the symmetric extensive vertical face conductance `G_f = lg.J * g³³ * w`
at a face with `Geometry.LocalGeometry` `lg` and diffusivity weight `w`.
"""
@inline vertical_face_conductance(lg, w) = lg.J * parent(lg.gⁱʲ)[end] * w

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
@inline _is_prescribed_surface_flux(flux_scheme) =
    flux_scheme isa SurfaceConditions.MoninObukhov &&
    !isnothing(flux_scheme.fluxes)

"""
    _cap_standalone_surface_moisture_flux!(
        sfc_q_fv, sfc_h_fv, sfc_T_fv, ᶠlg_bot, avail_1, Δt, tps, is_prescribed,
    )

Cap a downward standalone surface moisture flux `JF_sfc_q` so that it cannot
withdraw more than the available cell-1 effective water mass `avail_1` over
`Δt`. When the cap binds, write the capped flux back to `sfc_q_fv[]` and adjust
`sfc_h_fv[]` by the matching vapor enthalpy change so that the enthalpy solve
and slab ocean remain energy-consistent.
"""
@inline function _cap_standalone_surface_moisture_flux!(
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

# Symmetric backward-Euler diffusion tridiagonal row from interior face
# conductances `ᶠG` (`0` on boundary faces) and effective cell mass `ᶜmass`
# (such as `J ρ`, `J (ρ + Δt sink)`, or `J ρ + δ_{k,1} Δt γ_sfc`), reading
# `ᶠG` once in shared memory.
struct _SymmetricDiffusionMatrixF2C{FT} <: Operators.FiniteDifferenceOperator
    Δt::FT
end
Operators.return_space(::_SymmetricDiffusionMatrixF2C, ᶠG, ᶜmass) =
    Operators.check_faces(ᶠG) &&
    Operators.check_centers(ᶜmass) &&
    Fields.shared_space(ᶜmass)
Operators.return_eltype(::_SymmetricDiffusionMatrixF2C{FT}, ᶠG, ᶜmass) where {FT} =
    MatrixFields.TridiagonalMatrixRow{promote_type(FT, eltype(ᶠG), eltype(ᶜmass))}
Operators.stencil_interior_width(::_SymmetricDiffusionMatrixF2C, ᶠG, ᶜmass) =
    ((-Operators.half, Operators.half), (0, 0))
Operators.reads_without_branching(::_SymmetricDiffusionMatrixF2C) = true
Operators.reads_neighbors(::_SymmetricDiffusionMatrixF2C, ᶠG, ᶜmass) =
    (Val(true), Val(false))
Base.@propagate_inbounds Operators.stencil_value(
    op::_SymmetricDiffusionMatrixF2C, space, idx, ᶠG, ᶜmass,
) = Operators.stencil_interior(op, space, idx, ᶠG, ᶜmass)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_SymmetricDiffusionMatrixF2C, space, idx, ᶠG, ᶜmass,
)
    G_bot = Operators.column_value(ᶠG, space, idx - Operators.half)
    G_top = Operators.column_value(ᶠG, space, idx + Operators.half)
    mass_k = Operators.column_value(ᶜmass, space, idx)
    Δt, G_bot, G_top, mass_k = promote(op.Δt, G_bot, G_top, mass_k)
    sub = -Δt * G_bot
    diag = muladd(Δt, G_top + G_bot, mass_k)
    sup = -Δt * G_top
    return MatrixFields.TridiagonalMatrixRow(sub, diag, sup)
end

# Solve the backward-Euler diffusion increment system
# `ᶜmass * ᶜδx - Δt * ᶜdiff(ᶠG * ᶠdiff(ᶜδx)) = -Δt * ᶜdiff(ᶠjf_0)` via
# `MatrixFields.single_field_solve!` (PCR across level threads on GPUs, Thomas
# on one thread) plus one step of flux-form iterative refinement, returning the
# realized face flux `ᶠjf = ᶠjf_0 - ᶠG * ᶠdiff(ᶜδx)`. The two solves are
# unrolled and reuse `ᶜδx` so `register_similar` stays stack-allocated on CPUs.
@inline function _solve_symmetric_diffusion_flux(ᶜA, ᶠG, ᶜmass, ᶠjf_0, Δt)
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶠdiff = Operators.CenterDifferenceC2F()
    ᶜrhs = @. -(Δt) * ᶜdiff(ᶠjf_0)
    ᶜδx = Operators.register_similar(ᶜrhs, eltype(ᶜrhs))
    MatrixFields.single_field_solve!(ᶜδx, ᶜA, ᶜrhs)
    ᶠjf = @. ᶠjf_0 - ᶠG * ᶠdiff(ᶜδx)
    ᶜres = @. -(ᶜmass) * ᶜδx - Δt * ᶜdiff(ᶠjf)
    MatrixFields.single_field_solve!(ᶜδx, ᶜA, ᶜres)
    @. ᶠjf -= ᶠG * ᶠdiff(ᶜδx)
    return ᶠjf
end

# Solve the backward-Euler diffusion increment system
# `ᶜmass * ᶜδx - Δt * ᶜdiff(ᶠG * ᶠdiff(ᶜδx)) = -Δt * ᶜdiff(ᶠjf_0)` via
# `MatrixFields.single_field_solve!` (PCR across level threads on GPUs, Thomas
# on one thread) with one optional step of flux-form iterative refinement
# (`Refine = true`), returning the increment `ᶜδx`. Works for scalar `FT` and
# `SA.SVector{N, FT}` fields; the two solves are written out without a loop,
# which keeps `register_similar` stack-allocated on CPUs.
@inline function _solve_symmetric_diffusion_increment(
    ᶜA,
    ᶠG,
    ᶜmass,
    ᶠjf_0,
    Δt,
    ::Val{Refine},
) where {Refine}
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶠdiff = Operators.CenterDifferenceC2F()
    ᶜrhs = @. -(Δt) * ᶜdiff(ᶠjf_0)
    ᶜδx = Operators.register_similar(ᶜrhs, eltype(ᶜrhs))
    MatrixFields.single_field_solve!(ᶜδx, ᶜA, ᶜrhs)
    if Refine
        ᶠjf = @. ᶠjf_0 - ᶠG * ᶠdiff(ᶜδx)
        ᶜres = @. -(ᶜmass) * ᶜδx - Δt * ᶜdiff(ᶠjf)
        ᶜcorr = Operators.register_similar(ᶜrhs, eltype(ᶜrhs))
        MatrixFields.single_field_solve!(ᶜcorr, ᶜA, ᶜres)
        @. ᶜδx += ᶜcorr
    end
    return ᶜδx
end

# Extract component `I` of an `SVector` or tuple inside `@.` broadcasts without
# indexing the outer `Field` or capturing a closure variable.
struct _GetComponent{I} end
@inline (::_GetComponent{I})(v) where {I} = @inbounds v[I]

# Pack scalar arguments into an `SA.SVector` inside `@.` broadcasts.
@inline _pack_svector(args::Vararg{Any, K}) where {K} = SA.SVector{K}(args)

# Downward scan step (`reverse = true`, top to bottom) for nearest-neighbor
# strictly downward conservative borrowing (`donor < receiver`). State holds
# `SVector(D_out, take)`: `D_out` is the unmet mass deficit carried downward
# and `take` is the mass drawn from the current positive donor cell. Levels
# strictly above the highest deficit see `D_in == 0` and give `take == 0`.
# Because the search is strictly downward, a deficit at the bottom level (`k = 1`)
# or with no positive donor below remains unmet.
@inline function _borrow_downward_scan_step(state::SA.SVector{2, FT}, m::FT) where {FT}
    z = zero(FT)
    D_in = state[1]
    take = ifelse(m > z, min(m, D_in), z)
    D_out = ifelse(m > z, max(z, D_in - take), D_in - m)
    return SA.SVector(D_out, take)
end

# Upward scan step (`reverse = false`, bottom to top) distributing mass taken
# from lower donors to the nearest deficit receivers above. State holds
# `SVector(avail_m, fill_m)`; input holds `SVector(m, take)`. Because
# `_borrow_downward_scan_step` keeps `D_out >= 0` everywhere, `avail_m` drains to zero
# at the top of every covered block and `Σ fill_m == Σ take` up to floating-point
# rounding (in `Float32`, a fully covered deficit can retain an `O(eps(FT))`
# residual after `fill_m` subtraction).
@inline function _borrow_upward_mass_scan_step(
    state::SA.SVector{2, FT},
    in_val::SA.SVector{2, FT},
) where {FT}
    z = zero(FT)
    avail_m = state[1]
    m = in_val[1]
    take = in_val[2]
    # Data-dependent branches inside `column_accumulate!` run sequentially per
    # column (one thread per column in the non-associative scan).
    if take > z
        return SA.SVector(avail_m + take, z)
    elseif m < z && avail_m > z
        fill_m = min(-m, avail_m)
        full = fill_m >= avail_m
        avail_m_out = ifelse(full, z, avail_m - fill_m)
        return SA.SVector(avail_m_out, fill_m)
    else
        return SA.SVector(avail_m, z)
    end
end

# Upward scan step (`reverse = false`, bottom to top) distributing donor mass
# and energy to deficit receivers above. State holds
# `SVector(avail_m, avail_e, Δe_mass)` and input holds
# `SVector(m, take, take_e)`, where `take_e` is the total energy (`J`) removed
# from a donor cell (`take > 0`) and zero otherwise. `Δe_mass` is `-take_e` on
# donors, `+fill_e` on receivers, and zero on untouched cells, conserving
# `Σ Δe_mass == 0`.
@inline function _borrow_upward_energy_scan_step(
    state::SA.SVector{3, FT},
    in_val::SA.SVector{3, FT},
) where {FT}
    z = zero(FT)
    tiny = floatmin(FT)
    avail_m = state[1]
    avail_e = state[2]
    m = in_val[1]
    take = in_val[2]
    take_e = in_val[3]
    # Sequential per-column scan step; branches avoid unnecessary division when
    # a level is neither a donor nor a receiver.
    if take > z
        return SA.SVector(avail_m + take, avail_e + take_e, -take_e)
    elseif m < z && avail_m > z
        fill_m = min(-m, avail_m)
        full = fill_m >= avail_m
        frac = fill_m / max(avail_m, tiny)
        fill_e = ifelse(full, avail_e, avail_e * frac)
        avail_m_out = ifelse(full, z, avail_m - fill_m)
        avail_e_out = ifelse(full, z, avail_e - fill_e)
        return SA.SVector(avail_m_out, avail_e_out, fill_e)
    else
        return SA.SVector(avail_m, avail_e, z)
    end
end

@inline _borrow_mass_take(ρχ, J, take) = SA.SVector(J * ρχ, take)

# Rounding-tolerance multiplier (`8 eps(FT)`) snapping a fully covered deficit
# to exact zero in `_apply_downward_borrow_scalar` and `water_repair.jl`.
@inline _borrow_full_receiver_tolerance(::Type{FT}) where {FT} = FT(8) * eps(FT)

@inline function _apply_downward_borrow_scalar(ρχ, J, take, fill_m)
    FT = typeof(ρχ)
    z = zero(FT)
    m = J * ρχ
    # Pointwise donor/receiver update runs only inside columns that triggered
    # borrowing; branching avoids dividing untouched levels by `J`.
    if take > z
        return ifelse(take >= m, z, max(z, ρχ - take / J))
    elseif fill_m > z
        neg_m = -m
        full_recv =
            (fill_m >= neg_m) |
            (neg_m - fill_m <= _borrow_full_receiver_tolerance(FT) * neg_m)
        return ifelse(full_recv, z, ρχ + fill_m / J)
    else
        return ρχ
    end
end

# Face-averaged blended cloud-species equilibrium flux and scaled conductance
# `SA.SVector(λ * (c_qt * F_qt + c_sl * F_sl), (1 - λ) * G)` from a face
# `SA.SVector{3, FT}(λ, c_qt, c_sl)`.
@inline function _blend_face_flux_and_conductance(
    c_f::SA.SVector{3, FT},
    F_qt_f::FT,
    F_sl_f::FT,
    G_f::FT,
) where {FT}
    λ_f, c_qt_f, c_sl_f = c_f[1], c_f[2], c_f[3]
    return SA.SVector(
        λ_f * (c_qt_f * F_qt_f + c_sl_f * F_sl_f),
        (one(FT) - λ_f) * G_f,
    )
end

# Scalar components of `Covariant3Vector` and `Contravariant3Vector`.
@inline _c3_scalar(v::Geometry.Covariant3Vector) = v.u₃
@inline _ct3_scalar(v::Geometry.Contravariant3Vector) = v.u³

# Pointwise center operator that adds `val` to the bottom cell only, avoiding
# shared-memory traffic and `Fields.level` indexing inside `@.` broadcasts.
struct _AddLevel1{T} <: Operators.FiniteDifferenceOperator
    val::T
end

Operators.return_space(::_AddLevel1, ᶜx) =
    Operators.check_centers(ᶜx) && Fields.shared_space(ᶜx)
Operators.return_eltype(::_AddLevel1, ᶜx) = eltype(ᶜx)
Operators.stencil_interior_width(::_AddLevel1, ᶜx) = ((0, 0),)
Operators.reads_without_branching(::_AddLevel1) = true
Operators.reads_neighbors(::_AddLevel1, ᶜx) = (Val(false),)
Base.@propagate_inbounds Operators.stencil_value(op::_AddLevel1, space, idx, ᶜx) =
    Operators.stencil_interior(op, space, idx, ᶜx)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_AddLevel1, space, idx, ᶜx,
)
    x_k = Operators.column_value(ᶜx, space, idx)
    val = convert(typeof(x_k), op.val)
    return ifelse(idx == Operators.left_center_boundary_idx(space), x_k + val, x_k)
end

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

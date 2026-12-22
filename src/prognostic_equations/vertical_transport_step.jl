# ============================================================================
# Post-ARK DSS-Consistent Mass-Flux Reconstruction and Vertical Scalar Transport
# ============================================================================
#
# Reconstructs the continuous step-mean vertical mass-flux divergence `D`,
# pre-transport density `ρ⁰`, face mass flux `ᶠF̃`, and pre-transport extensive
# scalars `(ρχ)⁰` and `(ρχ_e)⁰` from the ARK implicit stage tendencies `T_imp`,
# then advances grid-mean scalars with `ClimaCore.ColumnSolvers`
# (`integrate_column_mass_flux!` and `implicit_vertical_transport!`).
# For `PrognosticEDMFX`, updraft states (`sgsʲs`) stay unchanged here and
# evolve under their full updraft velocity in `column_physics_step.jl`.

import ClimaCore: ColumnSolvers, DataLayouts, Fields, Operators, Spaces
import ClimaCore.MatrixFields
import ClimaCore.MatrixFields: @name
import ClimaTimeSteppers as CTS
import UnrolledUtilities:
    StaticOneTo, unrolled_filter, unrolled_foreach, unrolled_map

@inline _has_recorded_stage_entry(mask::UInt16, n_bufs::Int, i::Int) =
    (1 <= i <= n_bufs) && !iszero(mask & (UInt16(1) << (i - 1)))

@inline function stage_face_quantity(faces, i)
    (; buffers, fallback, mask) = faces
    return _has_recorded_stage_entry(mask, length(buffers), i) ? buffers[i] : fallback
end

@inline function write_face_energy!(ᶠenergy, Y, ᶜΦ)
    @. ᶠenergy = ᶠinterp(specific(Y.c.ρe_tot, Y.c.ρ) - ᶜΦ)
    return nothing
end

"""
    restores_pressure_work(alg::JacobianAlgorithm)

Whether the post-ARK transport step subtracts the stage energy tendency in
full and restores the work and geopotential flux from the stage work
potential (`write_work_potential!`), as [`BlockTridiagonalJacobian`](@ref)
needs: its upwind scalar blocks leave no stage flux of the form `ᶠF̃_i ê_i`.
With [`ManualSparseJacobian`](@ref) and any other algorithm that leaves this
method at its default (`false`), the step removes that flux.
"""
@inline restores_pressure_work(::JacobianAlgorithm) = false
@inline restores_pressure_work(::BlockTridiagonalJacobian) = true

"""
    upstream_specific_work(x, x_below, x_above, ᶠu³, τ)

One Jacobi sweep of backward-Euler first-order upwind advection of the face
ratio `p / ρ` over the stage duration `τ`: with the Courant number
`C = τ u³`, return `(x + |C| x_up) / (1 + |C|)`, where `x` is the entry ratio
at this face and `x_up` the current iterate at the upstream face (`x_below`
for `C ≥ 0`, `x_above` otherwise). The two weights are nonnegative and sum to
one for every Courant number.
"""
@inline function upstream_specific_work(x, x_below, x_above, ᶠu³, τ)
    C = τ * _ct3_scalar(ᶠu³)
    x_up = ifelse(C >= zero(C), x_below, x_above)
    return muladd(abs(C) / (one(C) + abs(C)), x_up - x, x)
end

"""
    write_work_potential!(ᶠh, Y, p, τ)

Write the stage work potential `ᶠh = ᶠinterp(Φ) + X` of
[`BlockTridiagonalJacobian`](@ref) stages, where `X` approximates the specific
pressure work `p / ρ` that the stage mass flux carries.

The entry ratio is `X⁽⁰⁾ = ᶠinterp(p) / ᶠρ` with `ᶠρ = ᶠinterp(ρ ᶜJ) / ᶠJ`.
For `τ = 0` (explicit-diagonal stages and the fallback of standalone calls),
`X = X⁽⁰⁾`. Otherwise, three sweeps of `upstream_specific_work` approximate
`(I + τ u³ ∂_ξ)⁻¹ X⁽⁰⁾`, which pairs `X` with the upwind density increment in
the projected stage mass flux. At constant pressure and uniform velocity,
this cancels the work error linear in the density contrast at small Courant
number. A finite jump leaves a quadratic contrast error. Three sweeps match
the backward-Euler solution through cubic order in the Courant number. Each
iterate is a convex combination of entry ratios. The boundary values of the
one-sided reconstructions carry zero weight, since `u³` vanishes at the
boundary faces.

Reads `p.precomputed.ᶜp` and `p.precomputed.ᶠu³`, which must belong to `Y`,
overwrites `p.scratch.ᶠtemp_scalar_2` (and `p.scratch.ᶠtemp_scalar` for
`τ ≠ 0`, so `ᶠh` must then be a different field), and returns `nothing`.
"""
function write_work_potential!(ᶠh, Y, p, τ)
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    (; ᶜp, ᶠu³) = p.precomputed
    (; ᶜΦ) = p.core
    ᶠx = p.scratch.ᶠtemp_scalar_2
    @. ᶠx = specific(ᶠinterp(ᶜp), ᶠinterp(Y.c.ρ * ᶜJ) / ᶠJ)
    if iszero(τ)
        @. ᶠh = ᶠx + ᶠinterp(ᶜΦ)
    else
        ᶠsweep = p.scratch.ᶠtemp_scalar
        ᶠbelow = Operators.BottomBiasedC2F(; bottom = Operators.SetValue(zero(τ)))
        ᶠabove = Operators.TopBiasedC2F(; top = Operators.SetValue(zero(τ)))
        @. ᶠh = upstream_specific_work(
            ᶠx, ᶠbelow(ᶜbottom_bias(ᶠx)), ᶠabove(ᶜtop_bias(ᶠx)), ᶠu³, τ,
        )
        @. ᶠsweep = upstream_specific_work(
            ᶠx, ᶠbelow(ᶜbottom_bias(ᶠh)), ᶠabove(ᶜtop_bias(ᶠh)), ᶠu³, τ,
        )
        @. ᶠh =
            upstream_specific_work(
                ᶠx, ᶠbelow(ᶜbottom_bias(ᶠsweep)), ᶠabove(ᶜtop_bias(ᶠsweep)), ᶠu³, τ,
            ) + ᶠinterp(ᶜΦ)
    end
    return nothing
end

# Write the face quantity that the post-ARK step pairs with the stage mass
# flux: the work potential for the block solver, and the specific
# internal-plus-kinetic energy `ê` for the manual solver.
@inline function write_stage_face_quantity!(ᶠentry, Y, p, τ)
    if restores_pressure_work(p.atmos.numerics.jacobian_algorithm)
        write_work_potential!(ᶠentry, Y, p, τ)
    else
        write_face_energy!(ᶠentry, Y, p.core.ᶜΦ)
    end
    return nothing
end

"""
    record_stage_face_quantity!(Y, p, i, τ = 0)

Write the face quantity of stage `i` (`write_stage_face_quantity!`, with the
stage duration `τ = Δt a_imp[i, i]`) into `p.precomputed.ᶠstage_face_quantity[i]`
and set bit `i` of `p.precomputed.stage_face_quantity_mask`.
"""
@inline function record_stage_face_quantity!(Y, p, i, τ = zero(eltype(Y)))
    write_stage_face_quantity!(p.precomputed.ᶠstage_face_quantity[i], Y, p, τ)
    p.precomputed.stage_face_quantity_mask[] |= UInt16(1) << (i - 1)
    return nothing
end

"""
    record_current_implicit_stage!(Y, p)

Record the face quantity (`record_stage_face_quantity!`) at stage entry. The
mask protects the entry value from subsequent cache updates on the same stage.
"""
@inline function record_current_implicit_stage!(Y, p)
    post_step = post_step_context(p)
    k = post_step.stage_imp_idx
    1 <= k <= length(post_step.imp_stage_map) || return nothing
    i = post_step.imp_stage_map[k]
    n = length(p.precomputed.ᶠstage_face_quantity)
    mask = p.precomputed.stage_face_quantity_mask[]
    if 1 <= i <= n && !_has_recorded_stage_entry(mask, n, i)
        record_stage_face_quantity!(Y, p, i, eltype(Y)(post_step.stage_dtγ))
    end
    return nothing
end

"""
    record_explicit_stage_if_needed!(Yₜ, Y, p)

Record the stage face quantity (`record_stage_face_quantity!` with `τ = 0`) when
`implicit_tendency!` evaluates an explicit-diagonal IMEX stage
(`a_imp[i, i] == 0`, identified by `Yₜ === integrator_cache.T_imp[i]`).
"""
@inline function record_explicit_stage_if_needed!(Yₜ, Y, p)
    for (i, T_imp_i) in post_step_context(p).explicit_imp_stages.rc
        if Yₜ === T_imp_i && 1 <= i <= length(p.precomputed.ᶠstage_face_quantity)
            record_stage_face_quantity!(Y, p, i)
        end
    end
    return nothing
end

"""
    maybe_record_rosenbrock_stage!(Yₜ, Y, p)

Record the stage density tendency `Yₜ.c.ρ`, weighted water tendencies
`b_i * Yₜ.c.ρχ`, and stage-entry face energy `ê_i = ᶠinterp(e_tot - Φ)` when
`implicit_tendency!` evaluates a `RosenbrockAlgorithm` stage
(`Yₜ === post_step.ros_fU_imp_ref.rc`). Returns immediately for non-Rosenbrock
schemes.
"""
@inline function maybe_record_rosenbrock_stage!(Yₜ, Y, p)
    hasproperty(p.precomputed, :rosenbrock) || return nothing
    ros = p.precomputed.rosenbrock
    isnothing(ros) && return nothing
    post_step = post_step_context(p)
    Yₜ === post_step.ros_fU_imp_ref.rc || return nothing
    stage_i = advance_post_step_stage_index!(p)
    ᶜD_stages = ros.ᶜD_stages
    1 <= stage_i <= length(ᶜD_stages) || return nothing
    ᶜD_i = ᶜD_stages[stage_i]
    @. ᶜD_i = Yₜ.c.ρ
    FT = Spaces.undertype(axes(Y.c))
    b_i = FT(post_step.ros_b[stage_i])
    ᶜwater_accum = ros.ᶜwater_accum
    if !isempty(ᶜwater_accum)
        water_names = wave_core_water_names(Y)
        if stage_i == 1
            unrolled_foreach(StaticOneTo(length(water_names))) do m
                @inline
                ᶜsrc = MatrixFields.get_field(Yₜ.c, water_names[m])
                ᶜdst = ᶜwater_accum[m]
                @. ᶜdst = b_i * ᶜsrc
            end
        elseif !iszero(b_i)
            unrolled_foreach(StaticOneTo(length(water_names))) do m
                @inline
                ᶜsrc = MatrixFields.get_field(Yₜ.c, water_names[m])
                ᶜdst = ᶜwater_accum[m]
                @. ᶜdst += b_i * ᶜsrc
            end
        end
    end
    stage_bufs = p.precomputed.ᶠstage_face_quantity
    if stage_i <= length(stage_bufs)
        write_face_energy!(stage_bufs[stage_i], Y, p.core.ᶜΦ)
        p.precomputed.stage_face_quantity_mask[] |= UInt16(1) << (stage_i - 1)
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Stage tendency accumulation and mass-projected flux helpers
# ----------------------------------------------------------------------------

@inline function _weighted_dss_scalar!(ᶜfield, p)
    if do_dss(axes(ᶜfield))
        Spaces.weighted_dss!(ᶜfield, p.scratch.ᶜscalar_dss_buffer)
    end
    return ᶜfield
end

# Return `true` when any stage with `b_imp[i] != 0` has `a_imp[i, i] == 0`.
# Implicit-diagonal stages compute `T_imp[i] = (U - temp) / dtγ` from DSSed
# states and are continuous across spectral-element boundaries; explicit-
# diagonal stages evaluate `T_imp!` directly without DSS and require
# `weighted_dss!` on C⁰ spectral-element grids.
@inline function _has_explicit_b_imp_stage(integrator_cache)
    has_implicit_stage_tendencies(integrator_cache) || return false
    a_imp = integrator_cache.tableau.a_imp
    b_imp = integrator_cache.tableau.b_imp
    s = CTS.val_to_int(CTS.get_val_S(b_imp))
    @inbounds for i in 1:s
        if iszero(a_imp[i, i]) && !iszero(b_imp[i])
            return true
        end
    end
    return false
end

# Add `scale * w_i * T_imp[i].c.<field_name>` to `ᶜdest` for the stage `i` of
# weight `w_i`.
struct _StageScalarAccumulator{F, N, FT}
    ᶜdest::F
    field_name::N
    scale::FT
end

@inline function (acc::_StageScalarAccumulator)(_i, w_i, T_imp_i)
    c = acc.scale * oftype(acc.scale, w_i)
    ᶜsrc = MatrixFields.get_field(T_imp_i.c, acc.field_name)
    @. acc.ᶜdest += c * ᶜsrc
    return nothing
end

function _accumulate_stage_tendency!(ᶜdest, p, integrator_cache, field_name)
    FT = Spaces.undertype(axes(ᶜdest))
    fill!(ᶜdest, zero(FT))
    acc = _StageScalarAccumulator(ᶜdest, field_name, one(FT))
    foreach_b_imp_stage(acc, integrator_cache)
    if _has_explicit_b_imp_stage(integrator_cache)
        _weighted_dss_scalar!(ᶜdest, p)
    end
    return ᶜdest
end

function _subtract_stage_tendency!(
    ᶜdest,
    p,
    Δt,
    integrator_cache,
    field_name,
    ᶜaccum,
)
    if _has_explicit_b_imp_stage(integrator_cache) && do_dss(axes(ᶜdest))
        _accumulate_stage_tendency!(ᶜaccum, p, integrator_cache, field_name)
        @. ᶜdest -= Δt * ᶜaccum
    else
        acc = _StageScalarAccumulator(ᶜdest, field_name, -Δt)
        foreach_b_imp_stage(acc, integrator_cache)
    end
    return ᶜdest
end

@inline _weighted_stage_sum(::Tuple{}, ::Tuple{}, acc) = acc
@inline function _weighted_stage_sum(cs::Tuple, xs::Tuple, acc)
    c = first(cs)
    next = iszero(c) ? acc : muladd(c, first(xs), acc)
    return _weighted_stage_sum(Base.tail(cs), Base.tail(xs), next)
end

struct _WeightedStageAdd{FT, N}
    coeffs::NTuple{N, FT}
    _WeightedStageAdd{FT, N}(coeffs::NTuple{N, FT}) where {FT, N} =
        new{FT, N}(coeffs)
end
@inline (w::_WeightedStageAdd{FT, N})(xs::Vararg{Any, N}) where {FT, N} =
    _weighted_stage_sum(w.coeffs, xs, zero(FT))
@inline (w::_WeightedStageAdd{FT, N})(x0, xs::Vararg{Any, N}) where {FT, N} =
    _weighted_stage_sum(w.coeffs, xs, x0)

@inline _tuple_sum(::Tuple{}, acc) = acc
@inline _tuple_sum(xs::Tuple, acc) =
    _tuple_sum(Base.tail(xs), acc + first(xs))

struct _ShiftTotalWaterByCondensate{FT, Sign} end
@inline (::_ShiftTotalWaterByCondensate{FT, Sign})(qt, conds...) where {FT, Sign} =
    Sign > 0 ? qt + _tuple_sum(conds, zero(FT)) :
    qt - _tuple_sum(conds, zero(FT))

@generated function _implicit_stage_indices(
    ::CTS.SparseContainer{SIM},
    ::Val{S},
) where {SIM, S}
    inds = Tuple(i for i in 1:S if i <= length(SIM) && SIM[i] > 0)
    return :($inds)
end
@inline _implicit_stage_indices(::Tuple, ::Val{S}) where {S} =
    ntuple(identity, Val(S))
@inline _implicit_stage_indices(_, ::Val) = nothing

"""
    _VerticalTransportEnergyAndDensityKernel{FT, N}

Fused parallel column kernel that accumulates `ᶜD_raw = Σ_i w_i T_imp[i].c.ρ`,
mass-projects each active `b_imp` stage's density tendency against `ρ^{n+1}`
(sharing one top-down `sum_Jρ` column reduction), integrates the stage mass
fluxes top-down via `Operators.column_accumulate!`, and reconstructs
`(ρχ_e)⁰ = ρe - ρ Φ + Δt ᶜadvdivᵥ(Σ_i w_i ᶠF̃_i X_i)` in place. The manual
solver uses the face energy `X_i = ê_i` and positive `Δt` to remove advection.
The block solver uses the work potential `X_i = h_i` and negative `Δt` to
restore work after subtracting the full stage energy increment.
"""
struct _VerticalTransportEnergyAndDensityKernel{FT, N}
    Δt::FT
    weights::NTuple{N, FT}
end

@inline function (op::_VerticalTransportEnergyAndDensityKernel{FT, N})(
    ᶜρe,
    ᶜρ,
    ᶜΦ,
    ᶜD_raw,
    ᶜJ,
    D_stages::Tuple{Vararg{Any, N}},
    stage_faces::Tuple{Vararg{Any, N}},
) where {FT, N}
    ws = op.weights
    Δt = op.Δt
    z = zero(FT)
    ᶜJ1 = Fields.level(ᶜJ, 1)
    s_ρ = @. zero(ᶜJ1)
    Operators.column_reduce!(
        +,
        s_ρ,
        Base.Broadcast.broadcasted(*, ᶜJ, ᶜρ);
        init = z,
        reverse = true,
    )
    Base.Broadcast.materialize!(
        ᶜD_raw,
        Base.Broadcast.broadcasted(_WeightedStageAdd{FT, N}(ws), D_stages...),
    )
    ᶠJ_energy_flux = @. zero(stage_faces[1])
    unrolled_foreach(StaticOneTo(N)) do s
        @inline
        @inbounds begin
            w_s = ws[s]
            if !iszero(w_s)
                D_s = D_stages[s]
                ᶠquantity = stage_faces[s]
                s_D = @. zero(ᶜJ1)
                Operators.column_reduce!(
                    +,
                    s_D,
                    Base.Broadcast.broadcasted(*, ᶜJ, D_s);
                    init = z,
                    reverse = true,
                )
                α_s = @. ifelse(s_ρ <= z, z, s_D / ifelse(s_ρ <= z, one(s_ρ), s_ρ))
                ᶜterm = @. ᶜJ * muladd(-(α_s), ᶜρ, D_s)
                ᶠJF_s = @. zero(ᶠquantity)
                Operators.column_accumulate!(
                    +,
                    ᶠJF_s,
                    ᶜterm;
                    init = z,
                    reverse = true,
                )
                @. ᶠJ_energy_flux = muladd(w_s * ᶠJF_s, ᶠquantity, ᶠJ_energy_flux)
            end
        end
    end
    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(z),
        top = Operators.SetValue(z),
    )
    ᶜdiff = Operators.FaceDifferenceF2C()
    @. ᶜρe = muladd(Δt / ᶜJ, ᶜdiff(ᶠset_zero(ᶠJ_energy_flux)), muladd(-(ᶜρ), ᶜΦ, ᶜρe))
    return nothing
end

"""
    _SubtractStageScalarTendencyKernel{FT, N}

Fused parallel column kernel subtracting `Δt * Σ_i w_i T_imp[i].c.ρχ` from
water fields and, for the block solver, total energy in one launch.
"""
struct _SubtractStageScalarTendencyKernel{FT, N}
    neg_coeffs::NTuple{N, FT}
    _SubtractStageScalarTendencyKernel{FT, N}(neg_coeffs::NTuple{N, FT}) where {FT, N} =
        new{FT, N}(neg_coeffs)
end

@inline function (op::_SubtractStageScalarTendencyKernel{FT, N})(
    dest_cols::Tuple{Vararg{Any, M}},
    stage_cols_per_field::Tuple{Vararg{Any, M}},
) where {FT, N, M}
    wadd = _WeightedStageAdd{FT, N}(op.neg_coeffs)
    unrolled_foreach(StaticOneTo(M)) do j
        @inline
        @inbounds begin
            dest = dest_cols[j]
            srcs = stage_cols_per_field[j]
            Base.Broadcast.materialize!(
                dest,
                Base.Broadcast.broadcasted(wadd, dest, srcs...),
            )
        end
    end
    return nothing
end

struct _StageEnergyFluxAccumulator{FX, FS, YV, PV, SB, AC, AI, FT}
    ᶠenergy_flux::FX
    ᶠF_stage::FS
    Y::YV
    p::PV
    faces::SB
    ᶜD_dss::AC
    a_imp::AI
    z_ft::FT
end

@inline function (acc::_StageEnergyFluxAccumulator)(i, w_i, T_imp_i)
    w_ft = oftype(acc.z_ft, w_i)
    ᶠquantity = stage_face_quantity(acc.faces, i)
    ᶠF_stage = acc.ᶠF_stage
    # Keep the two calls specialized: the DSS buffer is contiguous, whereas
    # the stage density is a strided view. Joining the two types allocates.
    if iszero(acc.a_imp[i, i]) && do_dss(axes(acc.ᶜD_dss))
        @. acc.ᶜD_dss = T_imp_i.c.ρ
        _weighted_dss_scalar!(acc.ᶜD_dss, acc.p)
        ColumnSolvers.integrate_column_mass_flux!(ᶠF_stage, acc.ᶜD_dss, acc.Y.c.ρ)
    else
        ColumnSolvers.integrate_column_mass_flux!(ᶠF_stage, T_imp_i.c.ρ, acc.Y.c.ρ)
    end
    ᶠenergy_flux = acc.ᶠenergy_flux
    @. ᶠenergy_flux += w_ft * ᶠF_stage * ᶠquantity
    return nothing
end

# Standalone calls with synthetic tendencies may lack stage records. Fill
# one fallback field for all missing, nonzero-weight stages. Rosenbrock
# always uses the manual energy reconstruction, regardless of the ARK default.
@inline function prepare_stage_faces!(Y, p, weights, is_rosenbrock = false)
    buffers = p.precomputed.ᶠstage_face_quantity
    mask = p.precomputed.stage_face_quantity_mask[]
    fallback = p.scratch.ᶠtemp_scalar
    @inbounds for i in 1:length(weights)
        if !iszero(weights[i]) && !_has_recorded_stage_entry(mask, length(buffers), i)
            if is_rosenbrock
                write_face_energy!(fallback, Y, p.core.ᶜΦ)
            else
                write_stage_face_quantity!(fallback, Y, p, zero(eltype(Y)))
            end
            break
        end
    end
    return (; buffers, fallback, mask)
end

function _reconstruct_pre_transport_energy!(
    Y,
    p,
    Δt,
    integrator_cache,
    ᶜD_dss,
    ᶠenergy_flux,
)
    FT = typeof(Δt)
    z = zero(FT)
    fill!(ᶠenergy_flux, CT3(z))
    faces = prepare_stage_faces!(Y, p, integrator_cache.tableau.b_imp)
    acc = _StageEnergyFluxAccumulator(
        ᶠenergy_flux,
        p.scratch.ᶠF̃,
        Y,
        p,
        faces,
        ᶜD_dss,
        integrator_cache.tableau.a_imp,
        z,
    )
    foreach_b_imp_stage(acc, integrator_cache)
    @. Y.c.ρe_tot =
        Y.c.ρe_tot - Y.c.ρ * p.core.ᶜΦ + Δt * ᶜadvdivᵥ(ᶠenergy_flux)
    return nothing
end

# ----------------------------------------------------------------------------
# Vertical transport dispatch onto ClimaCore.ColumnSolvers
# ----------------------------------------------------------------------------

@inline _vertical_transport_mode(::Val{:first_order}) = Val(:first_order)
@inline _vertical_transport_mode(::Val{:vanleer_limiter}) = Val(:fct)
@inline _vertical_transport_mode(::Val{:third_order}) = Val(:third_order)
@inline _vertical_transport_mode(::Val{M}) where {M} =
    error("Unknown vertical transport upwinding mode: :$M")

@inline _vertical_transport_tke_mode(::Val{:first_order}) = Val(:first_order)
@inline _vertical_transport_tke_mode(::Val) = Val(:fct)

# Rewind `ᶜρ` from post-ARK `ρ^{post}` to pre-vertical-transport
# `ρ⁰ = ρ^{post} + Δt ᶜadvdivᵥ(ᶠF̃)` and restore `ᶜρe = (ρχ_e)⁰ + ρ⁰ Φ` when
# `step_vertical_scalar_transport!` defers EDMF-carried scalars to the unified
# two-stream column sweep.
struct _RewindDensityAndEnergyKernel{FT}
    Δt::FT
end

@inline function (op::_RewindDensityAndEnergyKernel{FT})(
    ᶜρ,
    ᶜρe,
    ᶜΦ,
    ᶠF̃,
) where {FT}
    Δt = op.Δt
    # Non-conservative crash guard (`_density_floor_fraction`, 1e-3 ρ): binds
    # only if vertical divergence would empty a cell in one step, adding
    # unrecorded mass and `δρ Φ` energy rather than allowing negative density.
    ρ_floor_frac = _density_floor_fraction(FT)
    ᶜρ_new = @. max(ρ_floor_frac * ᶜρ, ᶜρ + Δt * ᶜadvdivᵥ(ᶠF̃))
    @. ᶜρ = ᶜρ_new
    @. ᶜρe = muladd(ᶜρ_new, ᶜΦ, ᶜρe)
    return nothing
end

# Counterpart of `_unpack_vertical_transport_fields` for the scalars without an `sgsʲs` counterpart
# in the first updraft: the energy, total water, and condensate groups are
# empty, and the number, rime, and passive tracers that the drafts carry are
# left out. `ᶜρ` defaults to `Y.c.ρ`; unified EDMF substeps pass `ᶜρ_adv` so
# the inferred pre-advection density matches the substep's entry density.
# `include_tke` omits `ρtke` when `prognostic_tke` is `false`.
@inline function _unpack_non_edmf_vertical_transport_fields(
    Y,
    ᶜρ = Y.c.ρ;
    include_tke::Bool = true,
)
    Yc = Y.c
    sgs1 = Yc.sgsʲs.:(1)
    indiv_names = unrolled_filter(
        n ->
            !(n in gs_sedimenting_mass_candidates) &&
            !MatrixFields.has_field(sgs1, specific_tracer_name(n)),
        sedimenting_tracer_names(Y),
    )
    passive_names = unrolled_filter(
        n -> !MatrixFields.has_field(sgs1, specific_tracer_name(n)),
        passive_gs_tracer_names(Y),
    )
    return (;
        ρ = ᶜρ,
        ρe_tot = (),
        ρq_tot = (),
        cond = (),
        indiv = unrolled_map(n -> MatrixFields.get_field(Yc, n), indiv_names),
        passive = unrolled_map(n -> MatrixFields.get_field(Yc, n), passive_names),
        ρtke = (include_tke && MatrixFields.has_field(Yc, @name(ρtke))) ?
               (Yc.ρtke,) : (),
    )
end

"""
    _unpack_vertical_transport_fields(Y; include_tke = true)

Unpack composite center state `Y.c` into the density `Field` and homogeneous
tuples of leaf `Field`s, one per scalar group (`()` when a moisture, condensate,
or TKE group is absent, as under `DryModel` or when `include_tke = false`).
"""
@inline function _unpack_vertical_transport_fields(Y; include_tke::Bool = true)
    Yc = Y.c
    cond_names = sedimenting_mass_names(Y)
    indiv_names = unrolled_filter(
        n -> !(n in gs_sedimenting_mass_candidates),
        sedimenting_tracer_names(Y),
    )
    passive_names = passive_gs_tracer_names(Y)
    return (;
        ρ = Yc.ρ,
        ρe_tot = (Yc.ρe_tot,),
        ρq_tot = MatrixFields.has_field(Yc, @name(ρq_tot)) ? (Yc.ρq_tot,) : (),
        cond = unrolled_map(n -> MatrixFields.get_field(Yc, n), cond_names),
        indiv = unrolled_map(n -> MatrixFields.get_field(Yc, n), indiv_names),
        passive = unrolled_map(n -> MatrixFields.get_field(Yc, n), passive_names),
        ρtke = (include_tke && MatrixFields.has_field(Yc, @name(ρtke))) ?
               (Yc.ρtke,) : (),
    )
end

@inline function _shift_total_water_by_condensate!(
    ρq_tot,
    cond::Tuple,
    ::Val{Sign},
    ::Type{FT},
) where {Sign, FT}
    Base.Broadcast.materialize!(
        ρq_tot,
        Base.Broadcast.broadcasted(
            _ShiftTotalWaterByCondensate{FT, Sign}(),
            ρq_tot,
            cond...,
        ),
    )
    return nothing
end

# Advance all active grid-mean scalar groups using `ColumnSolvers.implicit_vertical_transport!`.
# Groups sharing the same transport order are combined into a single batched
# call so they share one tridiagonal matrix assembly and `SVector`-batched PCR
# solve with zero cached invariant scratch fields.
function _advance_vertical_transport_scalars!(
    transport_fields,
    ᶜΦ,
    ᶠF̃,
    Δt_ft::FT,
    eh_mode::Val{M},
) where {FT, M}
    tke_mode = _vertical_transport_tke_mode(eh_mode)
    tke_same = (tke_mode === eh_mode)

    # Under `:fct` with prognostic condensates, decompose
    # `(ρq_vap)⁰ = (ρq_tot)⁰ - Σ (ρq_c)⁰` in place, transport `ρq_vap` and
    # each `ρq_c` with independent Zalesak FCT limiters (`nonneg = Val(true)`),
    # and reconstruct `(ρq_tot)^{n+1} = (ρq_vap)^{n+1} + Σ (ρq_c)^{n+1}`
    # so `q_vap ≥ 0`, `q_c ≥ 0`, `Σ q_c ≤ q_tot`, and column water mass is
    # conserved without cross-species limiter coupling.
    decompose_qt =
        M === :fct &&
        !isempty(transport_fields.ρq_tot) &&
        !isempty(transport_fields.cond) &&
        DataLayouts.nlevels(Fields.field_values(transport_fields.ρ)) >= 2
    if decompose_qt
        _shift_total_water_by_condensate!(
            transport_fields.ρq_tot[1],
            transport_fields.cond,
            Val(-1),
            FT,
        )
    end

    tke_in_primary = tke_same ? transport_fields.ρtke : ()
    primary_nonneg_fields = (
        transport_fields.ρq_tot...,
        transport_fields.cond...,
        tke_in_primary...,
        transport_fields.indiv...,
        transport_fields.passive...,
    )
    primary_fields = (transport_fields.ρe_tot..., primary_nonneg_fields...)
    primary_nonneg = (
        unrolled_map(Returns(Val(false)), transport_fields.ρe_tot)...,
        unrolled_map(Returns(Val(true)), primary_nonneg_fields)...,
    )
    ColumnSolvers.implicit_vertical_transport!(
        primary_fields,
        transport_fields.ρ,
        ᶠF̃,
        Δt_ft;
        order = eh_mode,
        nonneg = primary_nonneg,
    )

    # The energy group holds `ρχ_e = ρ (e_tot - Φ)`; restore `ρe_tot`.
    if !isempty(transport_fields.ρe_tot)
        ρe_tot = transport_fields.ρe_tot[1]
        ρ = transport_fields.ρ
        @. ρe_tot = muladd(ρ, ᶜΦ, ρe_tot)
    end
    if decompose_qt
        _shift_total_water_by_condensate!(
            transport_fields.ρq_tot[1],
            transport_fields.cond,
            Val(1),
            FT,
        )
    end

    if !tke_same && !isempty(transport_fields.ρtke)
        ColumnSolvers.implicit_vertical_transport!(
            transport_fields.ρtke,
            transport_fields.ρ,
            ᶠF̃,
            Δt_ft;
            order = tke_mode,
            nonneg = Val(true),
        )
    end
    return nothing
end

# Reconstruct pre-transport water/energy scalars and step-mean vertical mass-flux
# divergence `ᶜaccum` for `RosenbrockAlgorithm` using the exact identity
# `D_imp = Σ_i b_i f_imp(U_i) + J_W k_b`, where `bᵀ = mᵀ Γ`, `k_b = Σ_i b_i k_i`,
# and `(J_W k_b)_ψ = (W_{ψ, f.u₃} (k_b)_{f.u₃} + W_{ψ, c.uₕ} (k_b)_{c.uₕ}) / (γ Δt)`.
function _reconstruct_rosenbrock_transport!(
    Y,
    p,
    Δt_ft::FT,
    integrator_cache::CTS.RosenbrockCache{N},
    ᶜaccum,
    space_mask,
) where {FT, N}
    ros = p.precomputed.rosenbrock
    !isnothing(ros) || error(
        "Rosenbrock vertical transport requires `p.precomputed.rosenbrock` to be allocated",
    )
    post_step = post_step_context(p)
    bs = ntuple(i -> FT(post_step.ros_b[i]), Val(N))
    inv_dtγ = inv(FT(post_step.ros_γ) * Δt_ft)
    W_mat = integrator_cache.W.cache.matrix.matrix
    has_uₕ = (@name(c.ρ), @name(c.uₕ)) in keys(W_mat)
    needs_dss = do_dss(axes(Y.c))

    # Weighted increment `k_b = Σ_i b_i k_i` for the velocity components that
    # enter scalar rows of `W`. Uses `integrator_cache.fU` as temporary storage
    # (`step_u!` zeroes `fU` at the start of every stage).
    ᶠk_b_u₃ = integrator_cache.fU.f.u₃
    b₁ = bs[1]
    ᶠk₁_u₃ = integrator_cache.k[1].f.u₃
    @. ᶠk_b_u₃ = b₁ * ᶠk₁_u₃
    if N > 1
        unrolled_foreach(ntuple(i -> i + 1, Val(N - 1))) do i
            @inline
            b_i = bs[i]
            if !iszero(b_i)
                ᶠk_i_u₃ = integrator_cache.k[i].f.u₃
                @. ᶠk_b_u₃ += b_i * ᶠk_i_u₃
            end
        end
    end
    ᶜk_b_uₕ = integrator_cache.fU.c.uₕ
    if has_uₕ
        ᶜk₁_uₕ = integrator_cache.k[1].c.uₕ
        @. ᶜk_b_uₕ = b₁ * ᶜk₁_uₕ
        if N > 1
            unrolled_foreach(ntuple(i -> i + 1, Val(N - 1))) do i
                @inline
                b_i = bs[i]
                if !iszero(b_i)
                    ᶜk_i_uₕ = integrator_cache.k[i].c.uₕ
                    @. ᶜk_b_uₕ += b_i * ᶜk_i_uₕ
                end
            end
        end
    end

    # Combine stage 1's density tendency with the linear-Jacobian density
    # tendency `(J_W k_b)_ρ`; both are evaluated at `U_1 = uⁿ` and share `ê_1`.
    ᶜD_stages = ros.ᶜD_stages
    ᶜD₁ = ᶜD_stages[1]
    W_ρ_u₃ = W_mat[@name(c.ρ), @name(f.u₃)]
    if has_uₕ
        W_ρ_uₕ = W_mat[@name(c.ρ), @name(c.uₕ)]
        @. ᶜD₁ = b₁ * ᶜD₁ + inv_dtγ * (W_ρ_u₃ * ᶠk_b_u₃ + W_ρ_uₕ * ᶜk_b_uₕ)
    else
        @. ᶜD₁ = b₁ * ᶜD₁ + inv_dtγ * (W_ρ_u₃ * ᶠk_b_u₃)
    end
    ws = (one(FT), Base.tail(bs)...)

    water_names = wave_core_water_names(Y)
    if !isempty(water_names)
        ᶜwater_accum = ros.ᶜwater_accum
        unrolled_foreach(StaticOneTo(length(water_names))) do m
            @inline
            fname = water_names[m]
            state_name = center_state_name(fname)
            ᶜacc_m = ᶜwater_accum[m]
            W_ψ_u₃ = W_mat[state_name, @name(f.u₃)]
            if has_uₕ
                W_ψ_uₕ = W_mat[state_name, @name(c.uₕ)]
                @. ᶜacc_m +=
                    inv_dtγ * (W_ψ_u₃ * ᶠk_b_u₃ + W_ψ_uₕ * ᶜk_b_uₕ)
            else
                @. ᶜacc_m += inv_dtγ * (W_ψ_u₃ * ᶠk_b_u₃)
            end
            needs_dss && _weighted_dss_scalar!(ᶜacc_m, p)
            ᶜdest = MatrixFields.get_field(Y.c, fname)
            @. ᶜdest -= Δt_ft * ᶜacc_m
        end
    end
    if needs_dss
        unrolled_foreach(StaticOneTo(N)) do i
            @inline
            _weighted_dss_scalar!(ᶜD_stages[i], p)
        end
    end
    faces = prepare_stage_faces!(Y, p, ws, true)
    stage_faces = ntuple(i -> stage_face_quantity(faces, i), Val(N))
    ᶜJ = Fields.local_geometry_field(Y.c).J
    DataLayouts.foreach_column(
        _VerticalTransportEnergyAndDensityKernel{FT, N}(Δt_ft, ws),
        Y.c.ρe_tot,
        Y.c.ρ,
        p.core.ᶜΦ,
        ᶜaccum,
        ᶜJ,
        ᶜD_stages,
        stage_faces;
        mask = space_mask,
    )
    return nothing
end

"""
    step_vertical_scalar_transport!(
        Y, p, Δt[, integrator_cache]; skip_edmf_scalars = false,
    )
    step_vertical_scalar_transport!(
        Y, p, t, Δt, integrator_cache; skip_edmf_scalars = false,
    )

Execute post-ARK DSS-consistent mass-flux reconstruction and vertical scalar
transport over the realized step `Δt` [s], mutating `Y.c` in place, writing the
resolved vertical mass flux `ᶠF̃` into `p.scratch.ᶠF̃`, and returning
`p.scratch.ᶠF̃`. When `integrator_cache` carries no implicit stage tendencies,
returns `p.scratch.ᶠF̃` immediately without modifying `Y.c` or `p.scratch.ᶠF̃`.

Steps:

 1. Accumulate `D_raw = Σ_i b_imp[i] T_imp[i].c.ρ` across all non-zero `b_imp`
    stages (including explicit-diagonal `dtγ == 0` stages), applying
    `weighted_dss!` on spectral-element grids only when the tableau has an
    explicit-diagonal stage with `b_imp[i] != 0` (implicit-diagonal `T_imp[i]`
    buffers are already continuous across element boundaries).
 2. Recover pre-transport extensive
    scalars `(ρχ)⁰` by subtracting `Δt * Σ_i b_imp[i] T_imp[i].c.ρχ` for
    scalars advected centrally in `T_imp` (`ρq_tot` and condensate mass
    tracers), and recover
    `(ρχ_e)⁰ = (ρe_tot)^{n+1} - ρ^{n+1} Φ + Δt ᶜadvdivᵥ(Σ_i b_imp[i] ᶠF̃_i ê_i)`
    from the stage-paired face energies `ê_i` and mass-projected stage fluxes
    `ᶠF̃_i` (under `BlockTridiagonalJacobian`, instead subtract
    `Δt * Σ_i b_imp[i] T_imp[i].c.ρe_tot` in full and retain
    `-Δt ᶜadvdivᵥ(Σ_i b_imp[i] ᶠF̃_i h_i)` with the stage work potential
    `h_i = ᶠinterp(Φ) + (ᶠp / ᶠρ)_adv`. Standalone callers without stage
    records must supply current pressure in `p.precomputed.ᶜp`).
 3. Integrate `ᶠF̃` (`ᶜadvdivᵥ(ᶠF̃) = -(D - α ρ^{n+1})` with zero boundary
    fluxes) via `ColumnSolvers.integrate_column_mass_flux!`, then advance
    grid-mean scalars via `ColumnSolvers.implicit_vertical_transport!` with
    batched tridiagonal M-matrix solves: under `:vanleer_limiter`, apply
    monotone Zalesak FCT with an independent face limiter per scalar,
    decomposing `ρq_vap = ρq_tot - Σ ρq_c` in place when prognostic condensates
    are present and reconstructing `ρq_tot = ρq_vap + Σ ρq_c` after transport;
    under `:first_order` or `:third_order`, apply the donor-cell or unlimited
    third-order update. Reconstruct
    `(ρe_tot)^{n+1} = ρ^{n+1} χ_e^{n+1} + ρ^{n+1} Φ`.
 4. For `PrognosticEDMFX`, `sgsʲs` stays unchanged here and advances under
    `u₃ʲ` in `column_physics/edmf_step.jl`.

When `skip_edmf_scalars` is `true`, step 3
defers vertical transport of all grid-mean scalars — both draft-carried
scalars and scalars without an `sgsʲs` counterpart (`ρtke` when
`use_prognostic_tke` is `true`, and non-draft number and passive tracers) —
leaving them at their pre-transport values `(ρχ)⁰` of step 2, with
`ρe_tot = (ρχ_e)⁰ + ρ⁰ Φ` and `Y.c.ρ` reset to
`ρ⁰ = max(1e-3 ρ^{n+1}, ρ^{n+1} + Δt ᶜadvdivᵥ(ᶠF̃))` (with the `1e-3 ρ`
non-conservative crash guard). `step_edmf_and_env_turbulence!` then transports
every scalar together with `ᶠF̃` on each substep (`advance_gm_flux = true` in
`step_column_physics!`), keeping every specific ratio `ρχ / ρ` consistent
across all substeps and closures.
"""
function step_vertical_scalar_transport!(
    Y,
    p,
    Δt,
    integrator_cache = post_step_integrator_cache(p);
    skip_edmf_scalars::Bool = false,
)
    !isnothing(integrator_cache) || error(
        "step_vertical_scalar_transport! requires a bound integrator_cache",
    )
    integrator_cache = dynamics_cache(integrator_cache)
    is_rosenbrock = has_rosenbrock_implicit_stages(integrator_cache)
    if !has_implicit_stage_tendencies(integrator_cache) && !is_rosenbrock
        return p.scratch.ᶠF̃
    end

    FT = Spaces.undertype(axes(Y.c))
    Δt_ft = FT(Δt)
    if Δt_ft <= zero(FT)
        p.precomputed.stage_face_quantity_mask[] = UInt16(0)
        fill!(p.scratch.ᶠF̃, CT3(zero(FT)))
        return p.scratch.ᶠF̃
    end
    eh_mode = _vertical_transport_mode(p.atmos.numerics.grid_mean_upwinding)

    ᶜaccum = p.scratch.ᶜtemp_scalar_2
    ᶜJ = Fields.local_geometry_field(Y.c).J
    space_mask = Spaces.get_mask(axes(Y.c))

    restore_work =
        !is_rosenbrock && restores_pressure_work(p.atmos.numerics.jacobian_algorithm)

    # Remove the stage transports and accumulate the density tendency. The
    # block solver restores work using each projected stage mass flux.
    if is_rosenbrock
        _reconstruct_rosenbrock_transport!(
            Y,
            p,
            Δt_ft,
            integrator_cache,
            ᶜaccum,
            space_mask,
        )
    else
        b_imp = integrator_cache.tableau.b_imp
        T_imp = integrator_cache.T_imp
        stage_inds = _implicit_stage_indices(T_imp, CTS.get_val_S(b_imp))
        can_fuse_stages =
            !isnothing(stage_inds) &&
            !isempty(stage_inds) &&
            !(_has_explicit_b_imp_stage(integrator_cache) && do_dss(axes(Y.c)))

        # Add the divergence to undo manual advection, or subtract it to
        # restore work after removing the full block-solver energy tendency.
        flux_dt = restore_work ? -Δt_ft : Δt_ft
        water_names = wave_core_water_names(Y)
        subtract_names = restore_work ? (@name(ρe_tot), water_names...) : water_names
        if can_fuse_stages
            N_st = length(stage_inds)
            ws = ntuple(s -> FT(b_imp[stage_inds[s]]), Val(N_st))
            D_stages = ntuple(s -> T_imp[stage_inds[s]].c.ρ, Val(N_st))
            if !isempty(subtract_names)
                neg_cs = ntuple(s -> -(Δt_ft * ws[s]), Val(N_st))
                dest_fields = unrolled_map(
                    n -> MatrixFields.get_field(Y.c, n),
                    subtract_names,
                )
                src_fields = unrolled_map(subtract_names) do n
                    ntuple(
                        s -> MatrixFields.get_field(T_imp[stage_inds[s]].c, n),
                        Val(N_st),
                    )
                end
                DataLayouts.foreach_column(
                    _SubtractStageScalarTendencyKernel{FT, N_st}(neg_cs),
                    dest_fields,
                    src_fields;
                    mask = space_mask,
                )
            end
            faces = prepare_stage_faces!(Y, p, b_imp)
            stage_faces = unrolled_map(i -> stage_face_quantity(faces, i), stage_inds)
            DataLayouts.foreach_column(
                _VerticalTransportEnergyAndDensityKernel{FT, N_st}(flux_dt, ws),
                Y.c.ρe_tot,
                Y.c.ρ,
                p.core.ᶜΦ,
                ᶜaccum,
                ᶜJ,
                D_stages,
                stage_faces;
                mask = space_mask,
            )
        else
            unrolled_foreach(subtract_names) do name
                dest = MatrixFields.get_field(Y.c, name)
                _subtract_stage_tendency!(dest, p, Δt_ft, integrator_cache, name, ᶜaccum)
            end
            _reconstruct_pre_transport_energy!(
                Y, p, flux_dt, integrator_cache, ᶜaccum, p.scratch.ᶠtemp_CT3,
            )
            _accumulate_stage_tendency!(ᶜaccum, p, integrator_cache, @name(ρ))
        end
    end

    ᶠF̃ = p.scratch.ᶠF̃
    ColumnSolvers.integrate_column_mass_flux!(ᶠF̃, ᶜaccum, Y.c.ρ)
    if restore_work && do_dss(axes(Y.c)) && has_topography(axes(Y.c))
        # Project once over terrain: p/ρ and u³ can differ at duplicate nodes.
        # On flat grids both are already continuous. CPU DSS allocates on a
        # strided component view; reuse the density accumulator after mass-flux
        # integration and avoid two copies on GPU.
        if ClimaComms.device(Y.c) isa ClimaComms.AbstractCPUDevice
            copyto!(ᶜaccum, Y.c.ρe_tot)
            _weighted_dss_scalar!(ᶜaccum, p)
            copyto!(Y.c.ρe_tot, ᶜaccum)
        else
            _weighted_dss_scalar!(Y.c.ρe_tot, p)
        end
    end
    p.precomputed.stage_face_quantity_mask[] = UInt16(0)

    if skip_edmf_scalars
        DataLayouts.foreach_column(
            _RewindDensityAndEnergyKernel{FT}(Δt_ft),
            Y.c.ρ,
            Y.c.ρe_tot,
            p.core.ᶜΦ,
            ᶠF̃;
            mask = space_mask,
        )
    else
        transport_fields = _unpack_vertical_transport_fields(
            Y;
            include_tke = use_prognostic_tke(p.atmos.turbconv_model),
        )
        _advance_vertical_transport_scalars!(
            transport_fields,
            p.core.ᶜΦ,
            ᶠF̃,
            Δt_ft,
            eh_mode,
        )
    end
    return ᶠF̃
end

@inline function step_vertical_scalar_transport!(
    Y,
    p,
    _t,
    Δt,
    integrator_cache;
    skip_edmf_scalars::Bool = false,
)
    return step_vertical_scalar_transport!(
        Y, p, Δt, integrator_cache; skip_edmf_scalars,
    )
end

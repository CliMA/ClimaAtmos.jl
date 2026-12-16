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

@inline function _vertical_transport_water_names(Y)
    cond_names = sedimenting_mass_names(Y)
    return MatrixFields.has_field(Y.c, @name(ρq_tot)) ?
           (@name(ρq_tot), cond_names...) : cond_names
end

@inline _has_recorded_stage_entry(mask::UInt16, n_bufs::Int, i::Int) =
    (1 <= i <= n_bufs) && !iszero(mask & (UInt16(1) << (i - 1)))

@inline _stage_entry_χ_e(::Tuple{}, ᶠê_fallback, ::UInt16, ::Int) = ᶠê_fallback
@inline _stage_entry_χ_e(stage_bufs, ᶠê_fallback, mask::UInt16, i::Int) =
    _has_recorded_stage_entry(mask, length(stage_bufs), i) ? stage_bufs[i] :
    ᶠê_fallback

@inline function _write_stage_entry_χ_e!(ᶠê, Y, ᶜΦ)
    @. ᶠê = ᶠinterp(specific(Y.c.ρe_tot, Y.c.ρ) - ᶜΦ)
    return nothing
end

"""
    record_implicit_stage_entry_energy!(Y, p)

Record the stage-entry face specific internal-plus-kinetic energy
`ê_i = ᶠinterp(e_{tot,i} - Φ)` on implicit stages with `a_imp[i, i] != 0`.

`_VerticalTransportEnergyAndDensityKernel` (and the DSS fallback
`_reconstruct_pre_transport_energy!`) removes the stage energy transport as
`ᶠF̃_i ê_i`. That is the transport the stage applied when it takes one Newton
iteration with the `ManualSparseJacobian` evaluated at the stage-entry state,
whose `ρe_tot` row is linear in the velocity at fixed `ê_i`. With more Newton
iterations, a Jacobian kept from an earlier state, or an automatic-
differentiation Jacobian, the stage transports energy at a later iterate, and
the `O(Δt²)` difference stays in `ρe_tot` as a conservative central flux
divergence (water tracers cancel their exact stage tendencies directly). These
non-default solver options remain allowed for Jacobian verification,
`:none` central transport, and Newton-convergence studies.
"""
@inline function record_implicit_stage_entry_energy!(Y, p)
    p.atmos.numerics.grid_mean_upwinding isa Val{:none} && return nothing
    isnothing(post_step_integrator_cache(p)) && return nothing
    stage_bufs = p.precomputed.ᶠstage_entry_χ_e
    k_imp = advance_post_step_stage_index!(p)
    imp_map = post_step_context(p).imp_stage_map
    stage_i = (1 <= k_imp <= length(imp_map)) ? imp_map[k_imp] : 0
    if 1 <= stage_i <= length(stage_bufs)
        _write_stage_entry_χ_e!(stage_bufs[stage_i], Y, p.core.ᶜΦ)
        p.precomputed.stage_entry_χ_e_mask[] |= UInt16(1) << (stage_i - 1)
    end
    return nothing
end

"""
    maybe_record_explicit_imp_stage_energy!(Yₜ, Y, p)

Record `ê_i = ᶠinterp(e_{tot,i} - Φ)` when `implicit_tendency!` evaluates an
explicit-diagonal IMEX stage (`a_imp[i, i] == 0`, identified by
`Yₜ === integrator_cache.T_imp[i]`).
"""
@inline function maybe_record_explicit_imp_stage_energy!(Yₜ, Y, p)
    p.atmos.numerics.grid_mean_upwinding isa Val{:none} && return nothing
    explicit_stages = post_step_context(p).explicit_imp_stages.rc
    isempty(explicit_stages) && return nothing
    stage_bufs = p.precomputed.ᶠstage_entry_χ_e
    for (i, T_imp_i) in explicit_stages
        if Yₜ === T_imp_i && 1 <= i <= length(stage_bufs)
            _write_stage_entry_χ_e!(stage_bufs[i], Y, p.core.ᶜΦ)
            p.precomputed.stage_entry_χ_e_mask[] |= UInt16(1) << (i - 1)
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
schemes and autodiff Jacobian evaluations.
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
    if !(p.atmos.numerics.grid_mean_upwinding isa Val{:none})
        FT = Spaces.undertype(axes(Y.c))
        b_i = FT(post_step.ros_b[stage_i])
        ᶜwater_accum = ros.ᶜwater_accum
        if !isempty(ᶜwater_accum)
            water_names = _vertical_transport_water_names(Y)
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
        stage_bufs = p.precomputed.ᶠstage_entry_χ_e
        if stage_i <= length(stage_bufs)
            _write_stage_entry_χ_e!(stage_bufs[stage_i], Y, p.core.ᶜΦ)
            p.precomputed.stage_entry_χ_e_mask[] |= UInt16(1) << (stage_i - 1)
        end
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
`(ρχ_e)⁰ = (ρe_tot)^{n+1} - ρ^{n+1} Φ + Δt ᶜadvdivᵥ(Σ_i w_i ᶠF̃_i ê_i)` in
place without an intermediate global face-flux buffer.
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
    ê_stages::Tuple{Vararg{Any, N}},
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
    ᶠJF_χe = @. zero(ê_stages[1])
    unrolled_foreach(StaticOneTo(N)) do s
        @inline
        @inbounds begin
            w_s = ws[s]
            if !iszero(w_s)
                D_s = D_stages[s]
                ê_s = ê_stages[s]
                s_D = @. zero(ᶜJ1)
                Operators.column_reduce!(
                    +,
                    s_D,
                    Base.Broadcast.broadcasted(*, ᶜJ, D_s);
                    init = z,
                    reverse = true,
                )
                α_s = @. ifelse(s_ρ <= z, z, s_D / s_ρ)
                ᶜterm = @. ᶜJ * muladd(-(α_s), ᶜρ, D_s)
                ᶠJF_s = @. zero(ê_s)
                Operators.column_accumulate!(
                    +,
                    ᶠJF_s,
                    ᶜterm;
                    init = z,
                    reverse = true,
                )
                @. ᶠJF_χe = muladd(w_s * ᶠJF_s, ê_s, ᶠJF_χe)
            end
        end
    end
    ᶠset_zero = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(z),
        top = Operators.SetValue(z),
    )
    ᶜdiff = Operators.FaceDifferenceF2C()
    @. ᶜρe = muladd(Δt / ᶜJ, ᶜdiff(ᶠset_zero(ᶠJF_χe)), muladd(-(ᶜρ), ᶜΦ, ᶜρe))
    return nothing
end

"""
    _SubtractStageWaterTendencyKernel{FT, N}

Fused parallel column kernel subtracting `Δt * Σ_i w_i T_imp[i].c.ρχ` from
every centrally advected water field (`ρq_tot` and condensate masses) in one
launch.
"""
struct _SubtractStageWaterTendencyKernel{FT, N}
    neg_coeffs::NTuple{N, FT}
    _SubtractStageWaterTendencyKernel{FT, N}(neg_coeffs::NTuple{N, FT}) where {FT, N} =
        new{FT, N}(neg_coeffs)
end

@inline function (op::_SubtractStageWaterTendencyKernel{FT, N})(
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

struct _StageEnergyFluxAccumulator{FX, FS, YV, PV, SB, FB, AC, AI, FT}
    ᶠF_χe_accum::FX
    ᶠF_stage::FS
    Y::YV
    p::PV
    stage_bufs::SB
    ᶠê_fallback::FB
    ᶜD_dss::AC
    a_imp::AI
    mask::UInt16
    z_ft::FT
end

@inline function (acc::_StageEnergyFluxAccumulator)(i, w_i, T_imp_i)
    w_ft = oftype(acc.z_ft, w_i)
    ᶠê_i = _stage_entry_χ_e(acc.stage_bufs, acc.ᶠê_fallback, acc.mask, i)
    if iszero(acc.a_imp[i, i]) && do_dss(axes(acc.ᶜD_dss))
        @. acc.ᶜD_dss = T_imp_i.c.ρ
        _weighted_dss_scalar!(acc.ᶜD_dss, acc.p)
        ColumnSolvers.integrate_column_mass_flux!(
            acc.ᶠF_stage,
            acc.ᶜD_dss,
            acc.Y.c.ρ,
        )
    else
        ColumnSolvers.integrate_column_mass_flux!(
            acc.ᶠF_stage,
            T_imp_i.c.ρ,
            acc.Y.c.ρ,
        )
    end
    ᶠF_χe_accum = acc.ᶠF_χe_accum
    ᶠF_stage = acc.ᶠF_stage
    @. ᶠF_χe_accum += w_ft * ᶠF_stage * ᶠê_i
    return nothing
end

# Return `true` when a stage with `b_imp[i] != 0` has no entry energy recorded
# in the bit `i` of `mask` (or no buffer `i` among the `n_bufs` stage buffers).
@inline function _needs_stage_entry_fallback(
    mask::UInt16,
    n_bufs::Int,
    integrator_cache,
)
    b_imp = integrator_cache.tableau.b_imp
    s = CTS.val_to_int(CTS.get_val_S(b_imp))
    @inbounds for i in 1:s
        if !iszero(b_imp[i]) && !_has_recorded_stage_entry(mask, n_bufs, i)
            return true
        end
    end
    return false
end

function _reconstruct_pre_transport_energy!(
    Y,
    p,
    Δt,
    integrator_cache,
    ᶜD_dss,
    ᶠF_χe_accum,
)
    FT = typeof(Δt)
    z = zero(FT)
    fill!(ᶠF_χe_accum, CT3(z))
    mask = p.precomputed.stage_entry_χ_e_mask[]
    stage_bufs = p.precomputed.ᶠstage_entry_χ_e
    ᶠê_fallback = p.scratch.ᶠtemp_scalar
    # Fallback face energy field for the stages without a recorded entry
    # energy, as when `step_vertical_scalar_transport!` is invoked directly on
    # synthetic `T_imp` buffers outside `CTS.step!`.
    if _needs_stage_entry_fallback(mask, length(stage_bufs), integrator_cache)
        _write_stage_entry_χ_e!(ᶠê_fallback, Y, p.core.ᶜΦ)
    end
    acc = _StageEnergyFluxAccumulator(
        ᶠF_χe_accum,
        p.scratch.ᶠF̃,
        Y,
        p,
        stage_bufs,
        ᶠê_fallback,
        ᶜD_dss,
        integrator_cache.tableau.a_imp,
        mask,
        z,
    )
    foreach_b_imp_stage(acc, integrator_cache)
    @. Y.c.ρe_tot =
        Y.c.ρe_tot - Y.c.ρ * p.core.ᶜΦ + Δt * ᶜadvdivᵥ(ᶠF_χe_accum)
    return nothing
end

# ----------------------------------------------------------------------------
# Vertical transport dispatch onto ClimaCore.ColumnSolvers
# ----------------------------------------------------------------------------

@inline _vertical_transport_mode(::Val{:none}) = Val(:none)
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
    if M === :none
        # Wave core kept central transport for energy, total water, and
        # condensates. Number/rime species and TKE are not transported by the
        # wave core and take `:fct`; passive tracers take `:none`.
        fct_fields = (transport_fields.ρtke..., transport_fields.indiv...)
        if !isempty(fct_fields)
            ColumnSolvers.implicit_vertical_transport!(
                fct_fields,
                transport_fields.ρ,
                ᶠF̃,
                Δt_ft;
                order = Val(:fct),
                nonneg = Val(true),
            )
        end
        if !isempty(transport_fields.passive)
            ColumnSolvers.implicit_vertical_transport!(
                transport_fields.passive,
                transport_fields.ρ,
                ᶠF̃,
                Δt_ft;
                order = Val(:none),
                nonneg = Val(true),
            )
        end
        return nothing
    end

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
    eh_mode,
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

    if eh_mode !== Val(:none)
        water_names = _vertical_transport_water_names(Y)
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
        mask = p.precomputed.stage_entry_χ_e_mask[]
        stage_bufs = p.precomputed.ᶠstage_entry_χ_e
        ᶠê_fallback = p.scratch.ᶠtemp_scalar
        needs_fb = false
        @inbounds for i in 1:N
            if !iszero(ws[i]) &&
               !_has_recorded_stage_entry(mask, length(stage_bufs), i)
                needs_fb = true
                break
            end
        end
        needs_fb && _write_stage_entry_χ_e!(ᶠê_fallback, Y, p.core.ᶜΦ)
        ê_stages = ntuple(
            i -> _stage_entry_χ_e(stage_bufs, ᶠê_fallback, mask, i),
            Val(N),
        )
        ᶜJ = Fields.local_geometry_field(Y.c).J
        DataLayouts.foreach_column(
            _VerticalTransportEnergyAndDensityKernel{FT, N}(Δt_ft, ws),
            Y.c.ρe_tot,
            Y.c.ρ,
            p.core.ᶜΦ,
            ᶜaccum,
            ᶜJ,
            ᶜD_stages,
            ê_stages;
            mask = space_mask,
        )
    else
        Base.Broadcast.materialize!(
            ᶜaccum,
            Base.Broadcast.broadcasted(
                _WeightedStageAdd{FT, N}(ws),
                ᶜD_stages...,
            ),
        )
        needs_dss && _weighted_dss_scalar!(ᶜaccum, p)
    end
    p.precomputed.stage_entry_χ_e_mask[] = UInt16(0)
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
 2. When `grid_mean_upwinding != :none`, recover pre-transport extensive
    scalars `(ρχ)⁰` by subtracting `Δt * Σ_i b_imp[i] T_imp[i].c.ρχ` for
    scalars advected centrally in `T_imp` (`ρq_tot` and condensate mass
    tracers), and recover
    `(ρχ_e)⁰ = (ρe_tot)^{n+1} - ρ^{n+1} Φ + Δt ᶜadvdivᵥ(Σ_i b_imp[i] ᶠF̃_i ê_i)`
    from the stage-paired face energies `ê_i` and mass-projected stage fluxes
    `ᶠF̃_i`.
 3. Integrate `ᶠF̃` (`ᶜadvdivᵥ(ᶠF̃) = -(D - α ρ^{n+1})` with zero boundary
    fluxes) via `ColumnSolvers.integrate_column_mass_flux!`, then advance
    grid-mean scalars via `ColumnSolvers.implicit_vertical_transport!` with
    batched tridiagonal M-matrix solves: under `:vanleer_limiter`, apply
    monotone Zalesak FCT with an independent face limiter per scalar,
    decomposing `ρq_vap = ρq_tot - Σ ρq_c` in place when prognostic condensates
    are present and reconstructing `ρq_tot = ρq_vap + Σ ρq_c` after transport;
    under `:first_order` or `:third_order`, apply the donor-cell or unlimited
    third-order update; under `:none`, keep the wave-core transport for
    energy, total water, and condensates while transporting prognostic TKE and
    number species with `:fct` and passive tracers with `:none`. Reconstruct
    `(ρe_tot)^{n+1} = ρ^{n+1} χ_e^{n+1} + ρ^{n+1} Φ`.
 4. For `PrognosticEDMFX`, `sgsʲs` stays unchanged here and advances under
    `u₃ʲ` in `column_physics/edmf_step.jl`.

When `skip_edmf_scalars` is `true` and `grid_mean_upwinding != :none`, step 3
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
        p.precomputed.stage_entry_χ_e_mask[] = UInt16(0)
        fill!(p.scratch.ᶠF̃, CT3(zero(FT)))
        return p.scratch.ᶠF̃
    end
    eh_mode = _vertical_transport_mode(p.atmos.numerics.grid_mean_upwinding)

    ᶜaccum = p.scratch.ᶜtemp_scalar_2
    ᶜJ = Fields.local_geometry_field(Y.c).J
    space_mask = Spaces.get_mask(axes(Y.c))

    # Recover `(ρχ)⁰` and `(ρχ_e)⁰` in `Y.c`, and accumulate `ᶜD_raw` into
    # `p.scratch.ᶜtemp_scalar_2`.
    if is_rosenbrock
        _reconstruct_rosenbrock_transport!(
            Y,
            p,
            Δt_ft,
            integrator_cache,
            ᶜaccum,
            eh_mode,
            space_mask,
        )
    else
        cond_names = sedimenting_mass_names(Y)
        b_imp = integrator_cache.tableau.b_imp
        T_imp = integrator_cache.T_imp
        stage_inds = _implicit_stage_indices(T_imp, CTS.get_val_S(b_imp))
        can_fuse_stages =
            !isnothing(stage_inds) &&
            !isempty(stage_inds) &&
            !(_has_explicit_b_imp_stage(integrator_cache) && do_dss(axes(Y.c)))

        if can_fuse_stages
            N_st = length(stage_inds)
            ws = ntuple(s -> FT(b_imp[stage_inds[s]]), Val(N_st))
            D_stages = ntuple(s -> T_imp[stage_inds[s]].c.ρ, Val(N_st))
            if eh_mode !== Val(:none)
                water_names = _vertical_transport_water_names(Y)
                if !isempty(water_names)
                    neg_cs = ntuple(s -> -(Δt_ft * ws[s]), Val(N_st))
                    dest_water =
                        unrolled_map(n -> MatrixFields.get_field(Y.c, n), water_names)
                    src_water = unrolled_map(water_names) do n
                        ntuple(
                            s -> MatrixFields.get_field(T_imp[stage_inds[s]].c, n),
                            Val(N_st),
                        )
                    end
                    DataLayouts.foreach_column(
                        _SubtractStageWaterTendencyKernel{FT, N_st}(neg_cs),
                        dest_water,
                        src_water;
                        mask = space_mask,
                    )
                end
                mask = p.precomputed.stage_entry_χ_e_mask[]
                stage_bufs = p.precomputed.ᶠstage_entry_χ_e
                ᶠê_fallback = p.scratch.ᶠtemp_scalar
                if _needs_stage_entry_fallback(
                    mask,
                    length(stage_bufs),
                    integrator_cache,
                )
                    _write_stage_entry_χ_e!(ᶠê_fallback, Y, p.core.ᶜΦ)
                end
                ê_stages = ntuple(
                    s -> _stage_entry_χ_e(
                        stage_bufs,
                        ᶠê_fallback,
                        mask,
                        stage_inds[s],
                    ),
                    Val(N_st),
                )
                DataLayouts.foreach_column(
                    _VerticalTransportEnergyAndDensityKernel{FT, N_st}(Δt_ft, ws),
                    Y.c.ρe_tot,
                    Y.c.ρ,
                    p.core.ᶜΦ,
                    ᶜaccum,
                    ᶜJ,
                    D_stages,
                    ê_stages;
                    mask = space_mask,
                )
            else
                Base.Broadcast.materialize!(
                    ᶜaccum,
                    Base.Broadcast.broadcasted(
                        _WeightedStageAdd{FT, N_st}(ws),
                        D_stages...,
                    ),
                )
            end
            p.precomputed.stage_entry_χ_e_mask[] = UInt16(0)
        else
            if eh_mode !== Val(:none)
                if MatrixFields.has_field(Y.c, @name(ρq_tot))
                    _subtract_stage_tendency!(
                        Y.c.ρq_tot,
                        p,
                        Δt_ft,
                        integrator_cache,
                        @name(ρq_tot),
                        ᶜaccum,
                    )
                end
                unrolled_foreach(cond_names) do cname
                    ᶜρqc = MatrixFields.get_field(Y.c, cname)
                    _subtract_stage_tendency!(
                        ᶜρqc,
                        p,
                        Δt_ft,
                        integrator_cache,
                        cname,
                        ᶜaccum,
                    )
                end
                _reconstruct_pre_transport_energy!(
                    Y,
                    p,
                    Δt_ft,
                    integrator_cache,
                    ᶜaccum,
                    p.scratch.ᶠtemp_CT3,
                )
            end
            p.precomputed.stage_entry_χ_e_mask[] = UInt16(0)
            _accumulate_stage_tendency!(ᶜaccum, p, integrator_cache, @name(ρ))
        end
    end

    ᶜD_raw = ᶜaccum
    ᶠF̃ = p.scratch.ᶠF̃
    ColumnSolvers.integrate_column_mass_flux!(ᶠF̃, ᶜD_raw, Y.c.ρ)

    if skip_edmf_scalars && eh_mode !== Val(:none)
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

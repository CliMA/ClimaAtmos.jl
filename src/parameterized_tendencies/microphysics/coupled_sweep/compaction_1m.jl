# ----------------------------------------------------------------------------
# GPU active-column compaction and k_top prescan for coupled 1M column sweeps
# ----------------------------------------------------------------------------
#
# Level-parallel prescans using `Operators.column_reduce!` identify active
# columns (and, for EDMFX, the highest active cell `k_top` per column so the
# top-down sweep skips the dry stratosphere above `k_top`). When no columns
# are active, the sweep is skipped. When fewer than 7/8 of columns are active,
# active columns are compacted in spatial `(i, j, h)` order into a
# `DataLayouts.IJHMask` by a device prefix sum (`cumsum!`). At or above 7/8
# active (e.g., spun-up global AMIP where 99–100% of columns are active), the
# sweep runs directly without `IJHMask` indirection to preserve coalesced
# `VIJFH` access.

struct _Coupled1MColumnCompactWorkspace{M, F, KT}
    mask::M
    flags::F
    offsets::F
    k_top::KT
    n_act_host::Vector{Int32}
    Ni::Int
    Nj::Int
    Ncols::Int
end

function _build_coupled_1m_compact_workspace(ρ_data::DataLayouts.VIJHWithF)
    _, Ni, Nj, Nh = size(ρ_data)
    Ncols = Ni * Nj * Nh
    mask = DataLayouts.IJHMask(ρ_data)
    flags = similar(parent(ρ_data), Int32, Ncols)
    offsets = similar(flags)
    k_top = similar(parent(ρ_data), Int32, Ncols)
    return _Coupled1MColumnCompactWorkspace(
        mask,
        flags,
        offsets,
        k_top,
        zeros(Int32, 1),
        Ni,
        Nj,
        Ncols,
    )
end

# Linear `(i, j, h)` column index matching `VIJFH` layout order.
@inline _column_linear_index(index::CartesianIndex{3}, Ni::Int, Nj::Int) =
    index[1] + Ni * ((index[2] - 1) + Nj * (index[3] - 1))

# Compact active columns into `IJHMask` only below 7/8 active (87.5%):
# compaction accelerates sparse active-column regimes by skipping dry clear
# columns, whereas near-dense regimes run faster uncompacted because `IJHMask`
# indirection and strided warp distribution add memory overhead without
# skipping substantial work.
@inline _should_compact_columns(n_act::Int, Ncols::Int) = 8 * n_act < 7 * Ncols

# Read the total active-column count from the last entry of `ws.offsets` into
# the preallocated host buffer without allocating.
@inline function _active_column_count(ws::_Coupled1MColumnCompactWorkspace)
    copyto!(ws.n_act_host, 1, ws.offsets, ws.Ncols, 1)
    return Int(@inbounds ws.n_act_host[1])
end

struct _Coupled1MColumnScatter{O, F, M} <: Function
    offsets::O
    flags::F
    mask::M
    Ni::Int
    Nj::Int
    Ncols::Int
end
Adapt.@adapt_structure _Coupled1MColumnScatter

@inline function (sc::_Coupled1MColumnScatter)(
    index::CartesianIndex{3},
    _col,
)
    i = index[1]
    j = index[2]
    h = index[3]
    col_idx = _column_linear_index(index, sc.Ni, sc.Nj)
    if @inbounds sc.flags[col_idx] != Int32(0)
        pos = Int(@inbounds sc.offsets[col_idx])
        @inbounds sc.mask.i_map[pos] = i
        @inbounds sc.mask.j_map[pos] = j
        @inbounds sc.mask.h_map[pos] = h
    end
    if col_idx == sc.Ncols
        @inbounds sc.mask.N[1] = Int(sc.offsets[sc.Ncols])
    end
end

# Prefix-sum `ws.flags`, skip the sweep when no column is active, and launch
# `f` either compacted via `ws.mask` (below 7/8 active) or unmasked over the
# full grid.
function _foreach_active_column(
    f::F,
    ws::_Coupled1MColumnCompactWorkspace,
    cols;
    kwargs...,
) where {F}
    cumsum!(ws.offsets, ws.flags)
    n_act = _active_column_count(ws)
    n_act == 0 && return nothing
    if _should_compact_columns(n_act, ws.Ncols)
        scatter = _Coupled1MColumnScatter(
            ws.offsets, ws.flags, ws.mask, ws.Ni, ws.Nj, ws.Ncols,
        )
        DataLayouts.foreach_column(
            scatter,
            cols[1].ρ;
            enumerate = Val(true),
            serial = Val(true),
        )
        DataLayouts.foreach_column(
            f, cols...; mask = ws.mask, serial = Val(true), kwargs...,
        )
    else
        DataLayouts.foreach_column(f, cols...; serial = Val(true), kwargs...)
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Level-parallel grid-mean 1M prescan & adaptive compacted sweep
# ----------------------------------------------------------------------------

# Pointwise grid-mean cell activity check returning `true` if active and
# `false` if inert.
struct _CellActive1MGridMeanOp{HasSGS, SW}
    sw::SW
end

@inline function _cell_active_1m_gridmean_core(
    sw::Coupled1MGridMeanSweep{HasSGS},
    ρ_old,
    ρe,
    ρqt,
    ρql,
    ρqi,
    ρqr,
    ρqs,
    lg_k,
    Φ_k,
    u_k,
    sgs_m,
    TT_k,
) where {HasSGS}
    FT = typeof(sw.dt)
    z = zero(FT)
    if (ρ_old < eps(FT)) |
       (ρql != z) |
       (ρqi != z) |
       (ρqr != z) |
       (ρqs != z)
        return true
    end
    tps = sw.tps
    inv_ρ = one(FT) / ρ_old
    q_v0 = max(z, ρqt * inv_ρ)
    uvw_k = Geometry.UVWVector(u_k, lg_k)
    e_int = _internal_energy_from_total(ρe * inv_ρ, uvw_k, Φ_k)
    T0 = TD.air_temperature(tps, e_int, q_v0, z, z)
    is_inert = if HasSGS
        _sgs_equilibrium_cloud_absent(sgs_m, FT) &&
            first(_clear_sgs_mixed_phase_dry(tps, ρ_old, T0, q_v0, TT_k, FT(sgs_m.λ_eq)))
    else
        z4 = zero(SA.SVector{4, FT})
        _is_inert_cell_1m(sw.mp, tps, ρ_old, T0, q_v0, z4, z4, z4)
    end
    return !is_inert
end

@inline (op::_CellActive1MGridMeanOp{true})(
    ρ_old, ρe, ρqt, ρql, ρqi, ρqr, ρqs, lg_k, Φ_k, u_k, sgs_m, TT_k,
) = _cell_active_1m_gridmean_core(
    op.sw, ρ_old, ρe, ρqt, ρql, ρqi, ρqr, ρqs, lg_k, Φ_k, u_k, sgs_m, TT_k,
)

@inline (op::_CellActive1MGridMeanOp{false})(
    ρ_old, ρe, ρqt, ρql, ρqi, ρqr, ρqs, lg_k, Φ_k, u_k,
) = _cell_active_1m_gridmean_core(
    op.sw, ρ_old, ρe, ρqt, ρql, ρqi, ρqr, ρqs, lg_k, Φ_k, u_k, nothing, nothing,
)

struct _Coupled1MGridMeanPrescan{SW, F} <: Function
    sw::SW
    flags::F
    Ni::Int
    Nj::Int
end
Adapt.@adapt_structure _Coupled1MGridMeanPrescan

@inline function (ps::_Coupled1MGridMeanPrescan{SW})(
    index::CartesianIndex{3},
    ᶜρ,
    ᶜρe,
    ᶜρqt,
    ᶜρql,
    ᶜρqi,
    ᶜρqr,
    ᶜρqs,
    ᶜlg,
    ᶜΦ,
    ᶜu,
    sgs_args,
    ᶜwₗ,
    ᶜwᵢ,
    ᶜwᵣ,
    ᶜwₛ,
    precip_frac_arg,
    sfc_rain,
    sfc_snow,
    sfc_energy,
    ᶜk_1,
) where {
    HasSGS,
    HasPrecipFrac,
    SW <: Coupled1MGridMeanSweep{HasSGS, HasPrecipFrac},
}
    FT = typeof(ps.sw.dt)
    act_op = _CellActive1MGridMeanOp{HasSGS, SW}(ps.sw)
    s_act = Operators.register_similar(ᶜk_1, Bool)
    if HasSGS
        (ᶜsgs_moments, ᶜT′T′) = sgs_args
        Operators.column_reduce!(
            |,
            s_act,
            @. lazy(
                act_op(
                    ᶜρ, ᶜρe, ᶜρqt, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs,
                    ᶜlg, ᶜΦ, ᶜu, ᶜsgs_moments, ᶜT′T′,
                ),
            )
        )
    else
        Operators.column_reduce!(
            |,
            s_act,
            @. lazy(
                act_op(
                    ᶜρ, ᶜρe, ᶜρqt, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs,
                    ᶜlg, ᶜΦ, ᶜu,
                ),
            )
        )
    end
    is_active = @inbounds Fields.field_values(s_act)[]
    if !is_active
        z = zero(FT)
        vc = ps.sw.vc
        if _has_zero_empty_fall_speeds(vc)
            @. ᶜwₗ = z
            @. ᶜwᵢ = z
            @. ᶜwᵣ = z
            @. ᶜwₛ = z
        else
            @. ᶜwₗ = max(z, _terminal_velocity_1m_cloud_liquid(vc, ᶜρ, z))
            @. ᶜwᵢ = max(z, _terminal_velocity_1m_cloud_ice(vc, ᶜρ, z))
            @. ᶜwᵣ = max(z, _terminal_velocity_1m_rain(vc, ᶜρ, z))
            @. ᶜwₛ = max(z, _terminal_velocity_1m_snow(vc, ᶜρ, z))
        end
        if HasPrecipFrac
            @. precip_frac_arg = z
        end
    end
    if DataLayouts.owns_point(DataLayouts.DataScope(Fields.field_values(ᶜk_1)), 1)
        if !is_active
            z = zero(FT)
            @inbounds begin
                Fields.field_values(sfc_rain)[] = z
                Fields.field_values(sfc_snow)[] = z
                Fields.field_values(sfc_energy)[] = z
            end
        end
        col_idx = _column_linear_index(index, ps.Ni, ps.Nj)
        @inbounds ps.flags[col_idx] = Int32(is_active)
    end
end

function _run_coupled_1m_gridmean_compacted!(
    ws::_Coupled1MColumnCompactWorkspace,
    sw::Coupled1MGridMeanSweep{HasSGS, HasPrecipFrac},
    Yc,
    geom,
    pre,
    sfc,
) where {HasSGS, HasPrecipFrac}
    ᶜk_1 = Fields.level(Yc.ρ, 1)
    sgs_args = HasSGS ? (pre.ᶜsgs_moments, pre.ᶜT′T′) : ()
    precip_frac_arg = HasPrecipFrac ? pre.ᶜprecip_frac : ()
    prescan = _Coupled1MGridMeanPrescan(sw, ws.flags, ws.Ni, ws.Nj)
    DataLayouts.foreach_column(
        prescan,
        Yc.ρ,
        Yc.ρe_tot,
        Yc.ρq_tot,
        Yc.ρq_lcl,
        Yc.ρq_icl,
        Yc.ρq_rai,
        Yc.ρq_sno,
        geom.ᶜlg,
        geom.ᶜΦ,
        pre.ᶜu,
        sgs_args,
        pre.ᶜwₗ,
        pre.ᶜwᵢ,
        pre.ᶜwᵣ,
        pre.ᶜwₛ,
        precip_frac_arg,
        sfc.rain,
        sfc.snow,
        sfc.energy,
        ᶜk_1;
        enumerate = Val(true),
    )
    cols = _column_data((Yc, geom, pre, sfc))
    return _foreach_active_column(sw, ws, cols)
end

# ----------------------------------------------------------------------------
# Level-parallel EDMFX 1M prescan & adaptive k_top sweep
# ----------------------------------------------------------------------------

# Zero-shared-memory center operator returning the 1-based cell level index
# `Int32(idx)` inside a level-parallel `DataLayouts.foreach_column` kernel.
struct _CellLevelIndex <: Operators.FiniteDifferenceOperator end

Operators.return_space(::_CellLevelIndex, ᶜx) =
    Operators.check_centers(ᶜx) && Fields.shared_space(ᶜx)
Operators.return_eltype(::_CellLevelIndex, ᶜx) = Int32
Operators.stencil_interior_width(::_CellLevelIndex, ᶜx) = ((0, 0),)
Operators.reads_without_branching(::_CellLevelIndex) = true
Operators.reads_neighbors(::_CellLevelIndex, ᶜx) = (Val(false),)
Base.@propagate_inbounds Operators.stencil_value(::_CellLevelIndex, space, idx, ᶜx) =
    Int32(idx)
Base.@propagate_inbounds Operators.stencil_interior(::_CellLevelIndex, space, idx, ᶜx) =
    Int32(idx)

# Pointwise EDMFX cell inertness check delegating to `_is_inert_cell_1m_edmfx_core`
# under zero empty fall speeds and zero inflow from above. Returns `k` if
# active and `Int32(0)` if inert.
struct _CellActive1MEDMFXOp{HasSGS, SW}
    sw::SW
end

@inline function _cell_active_1m_edmfx_core(
    sw::Coupled1MColumnSweep{true, HasSGS},
    k::Int32,
    ρ_old,
    ρqt_old,
    ρql_k,
    ρqi_k,
    ρqr_k,
    ρqs_k,
    sgs1_k,
    ρ1_k,
    T1_k,
    T0_e,
    p_k,
    ρq_sh_k,
    ρq_sno_sh_k,
    sgs_m_k,
    TT_k,
) where {HasSGS}
    FT = typeof(sw.dt)
    z = zero(FT)
    has_rai_sh = (sw.updraft.τ_sh > z) | (sw.updraft.τ_sno_sh > z)
    has_sno_sh = sw.updraft.τ_sno_sh > z
    if !(
        (ρql_k == z) &
        (ρqi_k == z) &
        (ρqr_k == z) &
        (ρqs_k == z) &
        (ρqt_old >= z) &
        !((has_rai_sh & (ρq_sh_k != z)) | (has_sno_sh & (ρq_sno_sh_k != z)))
    )
        return k
    end
    ρa1_k_raw = sgs1_k.ρa
    sub_m = _sweep_subdomain_masses(ρ_old, ρa1_k_raw, ρ1_k)
    is_inert = _is_inert_cell_1m_edmfx_core(
        sw,
        ρ_old,
        ρqt_old,
        ρa1_k_raw,
        sub_m,
        sgs1_k.q_tot,
        sgs1_k.q_lcl,
        sgs1_k.q_icl,
        sgs1_k.q_rai,
        sgs1_k.q_sno,
        T1_k,
        T0_e,
        p_k,
        sgs_m_k,
        TT_k,
        zero(SA.SVector{4, FT}),
    )
    return is_inert ? Int32(0) : k
end

@inline (op::_CellActive1MEDMFXOp{true})(
    k, ρ_old, ρqt_old, ρql_k, ρqi_k, ρqr_k, ρqs_k, sgs1_k, ρ1_k, T1_k, T0_e, p_k, ρq_sh_k,
    ρq_sno_sh_k, sgs_m_k, TT_k,
) = _cell_active_1m_edmfx_core(
    op.sw, k, ρ_old, ρqt_old, ρql_k, ρqi_k, ρqr_k, ρqs_k, sgs1_k, ρ1_k, T1_k, T0_e, p_k,
    ρq_sh_k, ρq_sno_sh_k, sgs_m_k, TT_k,
)

@inline (op::_CellActive1MEDMFXOp{false})(
    k, ρ_old, ρqt_old, ρql_k, ρqi_k, ρqr_k, ρqs_k, sgs1_k, ρ1_k, T1_k, T0_e, p_k, ρq_sh_k,
    ρq_sno_sh_k,
) = _cell_active_1m_edmfx_core(
    op.sw, k, ρ_old, ρqt_old, ρql_k, ρqi_k, ρqr_k, ρqs_k, sgs1_k, ρ1_k, T1_k, T0_e, p_k,
    ρq_sh_k, ρq_sno_sh_k, nothing, nothing,
)

struct _Coupled1MEDMFXPrescan{SW, F, KT} <: Function
    sw::SW
    flags::F
    k_top::KT
    Ni::Int
    Nj::Int
end
Adapt.@adapt_structure _Coupled1MEDMFXPrescan

@inline function (ps::_Coupled1MEDMFXPrescan{SW})(
    index::CartesianIndex{3},
    ᶜρ,
    ᶜρqt,
    ᶜρql,
    ᶜρqi,
    ᶜρqr,
    ᶜρqs,
    ᶜsgs1,
    ᶜρ1,
    ᶜT1,
    ᶜT0,
    ᶜp,
    ᶜρq_sh,
    ᶜρq_sno_sh,
    sgs_args,
    ᶜk_1,
) where {HasSGS, SW <: Coupled1MColumnSweep{true, HasSGS}}
    k_op = _CellLevelIndex()
    act_op = _CellActive1MEDMFXOp{HasSGS, SW}(ps.sw)
    s_ktop = Operators.register_similar(ᶜk_1, Int32)
    if HasSGS
        (ᶜsgs_moments, ᶜT′T′) = sgs_args
        Operators.column_reduce!(
            max,
            s_ktop,
            @. lazy(
                act_op(
                    k_op(ᶜρ), ᶜρ, ᶜρqt, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs,
                    ᶜsgs1, ᶜρ1, ᶜT1, ᶜT0, ᶜp, ᶜρq_sh, ᶜρq_sno_sh, ᶜsgs_moments, ᶜT′T′,
                ),
            )
        )
    else
        Operators.column_reduce!(
            max,
            s_ktop,
            @. lazy(
                act_op(
                    k_op(ᶜρ), ᶜρ, ᶜρqt, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs,
                    ᶜsgs1, ᶜρ1, ᶜT1, ᶜT0, ᶜp, ᶜρq_sh, ᶜρq_sno_sh,
                ),
            )
        )
    end
    if DataLayouts.owns_point(DataLayouts.DataScope(Fields.field_values(ᶜk_1)), 1)
        k_top = @inbounds Fields.field_values(s_ktop)[]
        col_idx = _column_linear_index(index, ps.Ni, ps.Nj)
        @inbounds begin
            ps.k_top[col_idx] = k_top
            ps.flags[col_idx] = Int32(k_top > Int32(0))
        end
    end
end

struct _Coupled1MEDMFXCompactedSweep{SW, KT} <: Function
    sw::SW
    k_top::KT
    Ni::Int
    Nj::Int
end
Adapt.@adapt_structure _Coupled1MEDMFXCompactedSweep

@inline function (cs::_Coupled1MEDMFXCompactedSweep)(
    index::CartesianIndex{3},
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
)
    col_idx = _column_linear_index(index, cs.Ni, cs.Nj)
    k_start = Int(@inbounds cs.k_top[col_idx])
    k_start > 0 || return nothing
    return _coupled_1m_sweep!(cs.sw, Yc_col, geom_col, pre_col, edmf_col, sfc_col, k_start)
end

function _run_coupled_1m_edmfx_compacted!(
    ws::_Coupled1MColumnCompactWorkspace,
    sw::Coupled1MColumnSweep{true, HasSGS},
    Yc,
    geom,
    pre,
    edmf,
    sfc,
) where {HasSGS}
    ᶜk_1 = Fields.level(Yc.ρ, 1)
    sgs_args = HasSGS ? (pre.ᶜsgs_moments, pre.ᶜT′T′) : ()
    prescan = _Coupled1MEDMFXPrescan(sw, ws.flags, ws.k_top, ws.Ni, ws.Nj)
    DataLayouts.foreach_column(
        prescan,
        Yc.ρ,
        Yc.ρq_tot,
        Yc.ρq_lcl,
        Yc.ρq_icl,
        Yc.ρq_rai,
        Yc.ρq_sno,
        Yc.sgsʲs.:(1),
        edmf.ᶜρ¹,
        edmf.ᶜT¹,
        edmf.ᶜT⁰,
        edmf.ᶜp,
        edmf.ᶜρq_rai_sh,
        edmf.ᶜρq_sno_sh,
        sgs_args,
        ᶜk_1;
        enumerate = Val(true),
    )
    cols = _column_data((Yc, geom, pre, edmf, sfc))
    compacted_sw = _Coupled1MEDMFXCompactedSweep(sw, ws.k_top, ws.Ni, ws.Nj)
    # Cap registers at 128/thread to limit local-memory register spills while
    # maintaining multi-warp occupancy on the 1M sweep.
    return _foreach_active_column(
        compacted_sw, ws, cols; enumerate = Val(true), maxregs = Val(128),
    )
end

# ----------------------------------------------------------------------------
# GPU active-column compaction for coupled 1M grid-mean column sweeps
# ----------------------------------------------------------------------------
#
# Columns are partitioned on the device into four active regimes (warm cloud,
# cold cloud, warm precipitation shaft, cold shaft/supersaturated clear air)
# plus clear columns (bucket 0). Clear columns write their diagnostic defaults
# during the prescan and skip the sweep; active columns are compacted into a
# `DataLayouts.IJHMask` by a device prefix sum (`cumsum!`) with zero host
# synchronization so each warp processes homogeneous regimes.

const _COUPLED_1M_COMPACT_BUCKETS = 4

struct _Coupled1MColumnCompactWorkspace{M, F, C}
    mask::M
    flags::F
    offsets::F
    cls::C
    Ni::Int
    Nj::Int
    Ncols::Int
end

function _build_coupled_1m_compact_workspace(ρ_data::DataLayouts.VIJHWithF)
    _, Ni, Nj, Nh = size(ρ_data)
    Ncols = Ni * Nj * Nh
    mask = DataLayouts.IJHMask(ρ_data)
    flags = similar(parent(ρ_data), Int32, _COUPLED_1M_COMPACT_BUCKETS * Ncols)
    offsets = similar(flags)
    cls = similar(parent(ρ_data), UInt8, Ncols)
    return _Coupled1MColumnCompactWorkspace(
        mask,
        flags,
        offsets,
        cls,
        Ni,
        Nj,
        Ncols,
    )
end

@inline function _write_bucket_flags!(
    flags,
    cls,
    col_idx::Int,
    Ncols::Int,
    bucket::UInt8,
)
    @inbounds begin
        cls[col_idx] = bucket
        flags[col_idx] = Int32(bucket == UInt8(1))
        flags[Ncols + col_idx] = Int32(bucket == UInt8(2))
        flags[2 * Ncols + col_idx] = Int32(bucket == UInt8(3))
        flags[3 * Ncols + col_idx] = Int32(bucket == UInt8(4))
    end
    return nothing
end

struct _Coupled1MColumnScatter{O, C, M} <: Function
    offsets::O
    cls::C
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
    col_idx = i + sc.Ni * ((j - 1) + sc.Nj * (h - 1))
    b = Int(@inbounds sc.cls[col_idx])
    if b > 0
        pos = Int(@inbounds sc.offsets[(b - 1) * sc.Ncols + col_idx])
        @inbounds sc.mask.i_map[pos] = i
        @inbounds sc.mask.j_map[pos] = j
        @inbounds sc.mask.h_map[pos] = h
    end
    if col_idx == sc.Ncols
        @inbounds sc.mask.N[1] =
            Int(sc.offsets[_COUPLED_1M_COMPACT_BUCKETS * sc.Ncols])
    end
    return nothing
end

struct _Coupled1MGridMeanPrescan{SW, F, C} <: Function
    sw::SW
    flags::F
    cls::C
    Ni::Int
    Nj::Int
    Ncols::Int
end
Adapt.@adapt_structure _Coupled1MGridMeanPrescan

@inline function (ps::_Coupled1MGridMeanPrescan{SW})(
    index::CartesianIndex{3},
    Yc_col,
    geom_col,
    pre_col,
    sfc_col,
) where {
    HasSGS,
    HasPrecipFrac,
    SW <: Coupled1MGridMeanSweep{HasSGS, HasPrecipFrac},
}
    sw = ps.sw
    FT = typeof(sw.dt)
    tps = _unwrapped(sw.tps)
    T_freeze = FT(TD.Parameters.T_freeze(tps))
    T_warm = T_freeze - FT(2)
    z = zero(FT)

    ρ_fv = Fields.field_values(Yc_col.ρ)
    ρe_fv = Fields.field_values(Yc_col.ρe_tot)
    ρqt_fv = Fields.field_values(Yc_col.ρq_tot)
    ρql_fv = Fields.field_values(Yc_col.ρq_lcl)
    ρqi_fv = Fields.field_values(Yc_col.ρq_icl)
    ρqr_fv = Fields.field_values(Yc_col.ρq_rai)
    ρqs_fv = Fields.field_values(Yc_col.ρq_sno)
    lg_fv = Fields.field_values(geom_col.ᶜlg)
    Φ_fv = Fields.field_values(geom_col.ᶜΦ)
    u_fv = Fields.field_values(pre_col.ᶜu)

    nz = Spaces.nlevels(axes(Yc_col.ρ))
    has_cld = false
    has_prc = false
    has_clear_act = false
    has_warm_act = false

    @inbounds for k in 1:nz
        ρ_old = ρ_fv[k]
        ρql = ρql_fv[k]
        ρqi = ρqi_fv[k]
        ρqr = ρqr_fv[k]
        ρqs = ρqs_fv[k]
        if (ρ_old < eps(FT)) |
           (ρql < z) |
           (ρqi < z) |
           (ρqr < z) |
           (ρqs < z)
            has_clear_act = true
        elseif (ρql > z) | (ρqi > z)
            has_cld = true
            if !has_warm_act
                inv_ρ = one(FT) / ρ_old
                q_tot0 = max(z, ρqt_fv[k] * inv_ρ)
                q0 = _partition_nonneg_condensates(
                    q_tot0,
                    ρql * inv_ρ,
                    ρqi * inv_ρ,
                    ρqr * inv_ρ,
                    ρqs * inv_ρ,
                )
                uvw_k = Geometry.UVWVector(u_fv[k], lg_fv[k])
                e_int = ρe_fv[k] * inv_ρ - norm_sqr(uvw_k) / 2 - Φ_fv[k]
                T0 = TD.air_temperature(
                    tps,
                    e_int,
                    q_tot0,
                    q0[1] + q0[3],
                    q0[2] + q0[4],
                )
                has_warm_act = T0 >= T_warm
            end
            has_warm_act && break
        elseif (ρqr > z) | (ρqs > z)
            has_prc = true
            if !has_warm_act
                inv_ρ = one(FT) / ρ_old
                q_tot0 = max(z, ρqt_fv[k] * inv_ρ)
                q0 = _partition_nonneg_condensates(
                    q_tot0,
                    z,
                    z,
                    ρqr * inv_ρ,
                    ρqs * inv_ρ,
                )
                uvw_k = Geometry.UVWVector(u_fv[k], lg_fv[k])
                e_int = ρe_fv[k] * inv_ρ - norm_sqr(uvw_k) / 2 - Φ_fv[k]
                T0 = TD.air_temperature(tps, e_int, q_tot0, q0[3], q0[4])
                has_warm_act = T0 >= T_warm
            end
        elseif !(has_cld | has_prc | has_clear_act)
            inv_ρ = one(FT) / ρ_old
            q_v0 = max(z, ρqt_fv[k] * inv_ρ)
            uvw_k = Geometry.UVWVector(u_fv[k], lg_fv[k])
            e_int = ρe_fv[k] * inv_ρ - norm_sqr(uvw_k) / 2 - Φ_fv[k]
            T0 = TD.air_temperature(tps, e_int, q_v0, z, z)
            if HasSGS
                sgs_m = Fields.field_values(pre_col.ᶜsgs_moments)[k]
                if FT(sgs_m.λ_eq) != FT(-Inf)
                    has_clear_act = true
                    has_warm_act |= (T0 >= T_warm)
                else
                    is_dry, _ = _clear_sgs_mixed_phase_dry(
                        tps,
                        ρ_old,
                        T0,
                        q_v0,
                        Fields.field_values(pre_col.ᶜT′T′)[k],
                    )
                    if !is_dry
                        has_clear_act = true
                        has_warm_act |= (T0 >= T_warm)
                    end
                end
            else
                q_smin = if T0 >= T_freeze
                    TD.q_vap_saturation(tps, T0, ρ_old, TD.Liquid())
                else
                    TD.q_vap_saturation(tps, T0, ρ_old, TD.Ice())
                end
                if q_v0 > q_smin
                    has_clear_act = true
                    has_warm_act |= (T0 >= T_warm)
                end
            end
        end
    end

    bucket = if has_cld
        has_warm_act ? UInt8(1) : UInt8(2)
    elseif has_prc
        has_warm_act ? UInt8(3) : UInt8(4)
    elseif has_clear_act
        UInt8(4)
    else
        UInt8(0)
    end

    if bucket == UInt8(0)
        wl_fv = Fields.field_values(pre_col.ᶜwₗ)
        wi_fv = Fields.field_values(pre_col.ᶜwᵢ)
        wr_fv = Fields.field_values(pre_col.ᶜwᵣ)
        ws_fv = Fields.field_values(pre_col.ᶜwₛ)
        @inbounds for k in 1:nz
            ρ_old = ρ_fv[k]
            wl_fv[k] = max(z, _tv_1m_lcl(sw.vc, ρ_old, z))
            wi_fv[k] = max(z, _tv_1m_icl(sw.vc, ρ_old, z))
            wr_fv[k] = max(z, _tv_1m_rai(sw.vc, ρ_old, z))
            ws_fv[k] = max(z, _tv_1m_sno(sw.vc, ρ_old, z))
            if HasPrecipFrac
                Fields.field_values(pre_col.ᶜprecip_frac)[k] = z
            end
        end
        @inbounds begin
            Fields.field_values(sfc_col.rain)[] = z
            Fields.field_values(sfc_col.snow)[] = z
            Fields.field_values(sfc_col.energy)[] = z
        end
    end

    col_idx = index[1] + ps.Ni * ((index[2] - 1) + ps.Nj * (index[3] - 1))
    _write_bucket_flags!(ps.flags, ps.cls, col_idx, ps.Ncols, bucket)
    return nothing
end

function _run_coupled_1m_gridmean_compacted!(
    ws::_Coupled1MColumnCompactWorkspace,
    sw::Coupled1MGridMeanSweep,
    Yc,
    geom,
    pre,
    sfc,
)
    prescan = _Coupled1MGridMeanPrescan(sw, ws.flags, ws.cls, ws.Ni, ws.Nj, ws.Ncols)
    DataLayouts.foreach_column(
        prescan,
        Yc,
        geom,
        pre,
        sfc;
        enumerate = Val(true),
        shmem = Val(:none),
    )
    cumsum!(ws.offsets, ws.flags)
    scatter =
        _Coupled1MColumnScatter(ws.offsets, ws.cls, ws.mask, ws.Ni, ws.Nj, ws.Ncols)
    DataLayouts.foreach_column(
        scatter,
        Fields.field_values(Yc.ρ);
        enumerate = Val(true),
        shmem = Val(:none),
    )
    DataLayouts.foreach_column(
        sw,
        Yc,
        geom,
        pre,
        sfc;
        mask = ws.mask,
        shmem = Val(:none),
    )
    return nothing
end

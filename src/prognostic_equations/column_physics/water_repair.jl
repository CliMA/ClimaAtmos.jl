"""
    WaterRepairSweep{HasNonEquil, HasDeficitDiag, TP, FT}

Column sweep of `repair_column_water_conservatively!`:

 1. Clips negative condensate densities to zero at fixed `ρq_tot` (when
    `HasNonEquil`).
 2. Stage 1 fills cells with negative vapor from cells with positive vapor in the
    same column, in proportion to their vapor mass, updating `ρ` (conserving
    cell-wise dry-air mass `ρ_d`) and `ρe_tot` at the mass-weighted donor vapor
    energy so `∫ ρe_tot dz` is conserved.
 3. Stage 2 (when `HasNonEquil` and deficit remains after Stage 1) first rescales
    condensates in self-donor cells (`ρqv_k < 0` with `ρq_cond_k > 0`) to
    `max(0, ρq_tot)` at fixed `(ρ, ρq_tot, ρe_tot)`, and then borrows remaining
    deficit from positive condensates in other cells, conserving cell-wise `ρ_d`,
    `∫ ρq_tot dz`, and `∫ ρe_tot dz`.
 4. Overwrites `deficit_col` (when `HasDeficitDiag`) with any remaining
    unrepaired column water mass normalized by surface area [kg m⁻²], or zero
    when the column is fully repaired.

# Fields

  - `thermo_params`: thermodynamics parameter set
"""
struct WaterRepairSweep{HasNonEquil, HasDeficitDiag, TP, FT} <: ColumnSweep
    thermo_params::TP
end

@inline function _write_unrepaired_deficit!(
    ::Val{HasDeficitDiag},
    deficit_col,
    unrepaired::FT,
    ᶠlg_fv,
    ᶠdξ_fv,
) where {HasDeficitDiag, FT}
    if HasDeficitDiag
        A_sfc = @inbounds ᶠlg_fv[1].J * ᶠdξ_fv[1]
        @inbounds Fields.field_values(deficit_col)[] =
            unrepaired / max(A_sfc, floatmin(FT))
    end
    return nothing
end

@inline function (sw::WaterRepairSweep{HasNonEquil, HasDeficitDiag, TP, FT})(
    Yc_col,
    geom_col,
    pre_col,
    deficit_col,
) where {HasNonEquil, HasDeficitDiag, TP, FT}
    ᶜρ_fv = Fields.field_values(Yc_col.ρ)
    ᶜρqt_fv = Fields.field_values(Yc_col.ρq_tot)
    ᶜρe_fv = Fields.field_values(Yc_col.ρe_tot)
    ᶜJ_fv = Fields.field_values(geom_col.ᶜJ)
    ᶠlg_fv = Fields.field_values(geom_col.ᶠlg)
    ᶠdξ_fv = Fields.field_values(geom_col.ᶠ∂ξ³∂x³)
    ᶜΦ_fv = Fields.field_values(geom_col.ᶜΦ)
    ᶜK_fv = Fields.field_values(pre_col.ᶜK)
    e_vap_fv = _col_local_buf(FT, ᶜρ_fv)
    nz = Spaces.nlevels(axes(Yc_col.ρ))
    ε = eps(FT)
    tiny = floatmin(FT)

    # Pass 1 clips negative condensates at fixed ρq_tot and totals any column
    # vapor deficit before diagnosing donor temperatures.
    total_deficit = zero(FT)
    if HasNonEquil
        ᶜρql_fv = Fields.field_values(Yc_col.ρq_lcl)
        ᶜρqi_fv = Fields.field_values(Yc_col.ρq_icl)
        ᶜρqr_fv = Fields.field_values(Yc_col.ρq_rai)
        ᶜρqs_fv = Fields.field_values(Yc_col.ρq_sno)
        @inbounds for k in 1:nz
            ql_k = ᶜρql_fv[k]
            qi_k = ᶜρqi_fv[k]
            qr_k = ᶜρqr_fv[k]
            qs_k = ᶜρqs_fv[k]
            ql_k < zero(FT) && (ql_k = zero(FT); ᶜρql_fv[k] = ql_k)
            qi_k < zero(FT) && (qi_k = zero(FT); ᶜρqi_fv[k] = qi_k)
            qr_k < zero(FT) && (qr_k = zero(FT); ᶜρqr_fv[k] = qr_k)
            qs_k < zero(FT) && (qs_k = zero(FT); ᶜρqs_fv[k] = qs_k)
            ρqv_k = ᶜρqt_fv[k] - (ql_k + qi_k + qr_k + qs_k)
            if ρqv_k < zero(FT)
                total_deficit += ᶜJ_fv[k] * (-ρqv_k)
            end
        end
    else
        @inbounds for k in 1:nz
            ρqv_k = ᶜρqt_fv[k]
            if ρqv_k < zero(FT)
                total_deficit += ᶜJ_fv[k] * (-ρqv_k)
            end
        end
    end
    if !(total_deficit > zero(FT))
        if HasDeficitDiag
            @inbounds Fields.field_values(deficit_col)[] = zero(FT)
        end
        return nothing
    end

    # Stage 1 redistributes negative q_vap = (ρq_tot - Σ ρq_cond)/ρ
    # conservatively from positive-vapor donors within the column, updating ρ
    # (to conserve ρ_d) and ρe_tot (at mass-weighted donor vapor energy so
    # ∫ ρe_tot dz is conserved).
    total_excess = zero(FT)
    excess_energy = zero(FT)

    @inbounds for k in 1:nz
        ρ_k = ᶜρ_fv[k]
        inv_ρ = inv(max(ρ_k, ε))
        ρqt_k = ᶜρqt_fv[k]
        ρq_cond = if HasNonEquil
            Fields.field_values(Yc_col.ρq_lcl)[k] +
            Fields.field_values(Yc_col.ρq_icl)[k] +
            Fields.field_values(Yc_col.ρq_rai)[k] +
            Fields.field_values(Yc_col.ρq_sno)[k]
        else
            zero(FT)
        end

        ρqv_k = ρqt_k - ρq_cond
        J_k = ᶜJ_fv[k]

        if ρqv_k > zero(FT)
            ql_k =
                HasNonEquil ?
                (
                    Fields.field_values(Yc_col.ρq_lcl)[k] +
                    Fields.field_values(Yc_col.ρq_rai)[k]
                ) * inv_ρ : zero(FT)
            qi_k =
                HasNonEquil ?
                (
                    Fields.field_values(Yc_col.ρq_icl)[k] +
                    Fields.field_values(Yc_col.ρq_sno)[k]
                ) * inv_ρ : zero(FT)
            T_k = cell_thermo_state(
                sw.thermo_params,
                Val(HasNonEquil),
                Val(true),
                ρ_k,
                ᶜρe_fv[k],
                ᶜΦ_fv[k],
                ᶜK_fv[k],
                ρqt_k * inv_ρ,
                ql_k,
                qi_k,
            ).T
            e_vap_k =
                TD.internal_energy_vapor(sw.thermo_params, T_k) +
                ᶜΦ_fv[k] +
                ᶜK_fv[k]
            e_vap_fv[k] = e_vap_k
            m_exc = J_k * ρqv_k
            total_excess += m_exc
            excess_energy += m_exc * e_vap_k
        end
    end

    if total_excess > tiny
        scale_exc = min(total_deficit / total_excess, one(FT))
        scale_def = min(total_excess / total_deficit, one(FT))
        e_donor = excess_energy / total_excess

        @inbounds for k in 1:nz
            ρ_k = ᶜρ_fv[k]
            ρqt_k = ᶜρqt_fv[k]
            ρq_cond = if HasNonEquil
                Fields.field_values(Yc_col.ρq_lcl)[k] +
                Fields.field_values(Yc_col.ρq_icl)[k] +
                Fields.field_values(Yc_col.ρq_rai)[k] +
                Fields.field_values(Yc_col.ρq_sno)[k]
            else
                zero(FT)
            end

            ρqv_k = ρqt_k - ρq_cond
            if ρqv_k < zero(FT)
                Δρq = -scale_def * ρqv_k
                ᶜρqt_fv[k] = ρqt_k + Δρq
                ᶜρ_fv[k] = ρ_k + Δρq
                ᶜρe_fv[k] += Δρq * e_donor
            elseif ρqv_k > zero(FT)
                Δρq = -scale_exc * ρqv_k
                ᶜρqt_fv[k] = ρqt_k + Δρq
                ᶜρ_fv[k] = ρ_k + Δρq
                ᶜρe_fv[k] += Δρq * e_vap_fv[k]
            end
        end
    end

    # Stage 2 (non-equilibrium microphysics): when vapor donors fall short (or
    # round-off leaves negative vapor), first evaporate local condensate in
    # self-donor cells at fixed (ρ, ρq_tot, ρe_tot), then borrow from positive
    # condensates in other cells.
    unrepaired = zero(FT)
    if HasNonEquil
        ᶜρql_fv = Fields.field_values(Yc_col.ρq_lcl)
        ᶜρqi_fv = Fields.field_values(Yc_col.ρq_icl)
        ᶜρqr_fv = Fields.field_values(Yc_col.ρq_rai)
        ᶜρqs_fv = Fields.field_values(Yc_col.ρq_sno)

        rem_deficit = zero(FT)
        @inbounds for k in 1:nz
            ρqt_k = ᶜρqt_fv[k]
            ql_k = ᶜρql_fv[k]
            qi_k = ᶜρqi_fv[k]
            qr_k = ᶜρqr_fv[k]
            qs_k = ᶜρqs_fv[k]
            ρq_cond_k = ql_k + qi_k + qr_k + qs_k
            ρqv_k = ρqt_k - ρq_cond_k
            if ρqv_k < zero(FT) && ρq_cond_k > zero(FT)
                # Local self-donor cleanup: exact per cell at fixed (ρ, ρq_tot, ρe_tot).
                ratio = min(max(zero(FT), ρqt_k) / ρq_cond_k, one(FT))
                ql_s = ql_k * ratio
                qi_s = qi_k * ratio
                qr_s = qr_k * ratio
                qs_s = qs_k * ratio
                if ρqt_k > zero(FT) && ql_s + qi_s + qr_s + qs_s > ρqt_k
                    ratio2 = ratio * (one(FT) - FT(4) * ε)
                    ql_s = ql_k * ratio2
                    qi_s = qi_k * ratio2
                    qr_s = qr_k * ratio2
                    qs_s = qs_k * ratio2
                end
                ᶜρql_fv[k] = ql_s
                ᶜρqi_fv[k] = qi_s
                ᶜρqr_fv[k] = qr_s
                ᶜρqs_fv[k] = qs_s
                ρqv_k = ρqt_k - (ql_s + qi_s + qr_s + qs_s)
            end
            if ρqv_k < zero(FT)
                rem_deficit += ᶜJ_fv[k] * (-ρqv_k)
            end
        end

        if rem_deficit > zero(FT)
            # After local self-donor cleanup, every cell with ρqv_k < 0 has
            # ρq_cond_k == 0, so donor and receiver sets are disjoint.
            total_cond = zero(FT)
            total_cond_energy = zero(FT)

            @inbounds for k in 1:nz
                ql_k = ᶜρql_fv[k]
                qi_k = ᶜρqi_fv[k]
                qr_k = ᶜρqr_fv[k]
                qs_k = ᶜρqs_fv[k]
                ρq_liq_k = ql_k + qr_k
                ρq_ice_k = qi_k + qs_k
                ρq_cond_k = ρq_liq_k + ρq_ice_k
                if ρq_cond_k > zero(FT)
                    ρ_k = ᶜρ_fv[k]
                    inv_ρ = inv(max(ρ_k, ε))
                    ρqt_k = ᶜρqt_fv[k]
                    T_k = cell_thermo_state(
                        sw.thermo_params,
                        Val(true),
                        Val(true),
                        ρ_k,
                        ᶜρe_fv[k],
                        ᶜΦ_fv[k],
                        ᶜK_fv[k],
                        ρqt_k * inv_ρ,
                        ρq_liq_k * inv_ρ,
                        ρq_ice_k * inv_ρ,
                    ).T
                    ΦK_k = ᶜΦ_fv[k] + ᶜK_fv[k]
                    e_liq_k = TD.internal_energy_liquid(sw.thermo_params, T_k) + ΦK_k
                    e_ice_k = TD.internal_energy_ice(sw.thermo_params, T_k) + ΦK_k
                    ρe_cond_k = ρq_liq_k * e_liq_k + ρq_ice_k * e_ice_k
                    e_vap_fv[k] = ρe_cond_k
                    J_k = ᶜJ_fv[k]
                    total_cond += J_k * ρq_cond_k
                    total_cond_energy += J_k * ρe_cond_k
                end
            end

            if total_cond > tiny
                scale_c = min(rem_deficit / total_cond, one(FT))
                scale_def_c = min(total_cond / rem_deficit, one(FT))
                e_donor_c = total_cond_energy / total_cond

                @inbounds for k in 1:nz
                    ρ_k = ᶜρ_fv[k]
                    ρqt_k = ᶜρqt_fv[k]
                    ql_k = ᶜρql_fv[k]
                    qi_k = ᶜρqi_fv[k]
                    qr_k = ᶜρqr_fv[k]
                    qs_k = ᶜρqs_fv[k]
                    ρq_cond_k = ql_k + qi_k + qr_k + qs_k
                    ρqv_k = ρqt_k - ρq_cond_k
                    if ρqv_k < zero(FT)
                        Δρq = -scale_def_c * ρqv_k
                        ᶜρqt_fv[k] = ρqt_k + Δρq
                        ᶜρ_fv[k] = ρ_k + Δρq
                        ᶜρe_fv[k] += Δρq * e_donor_c
                    elseif ρq_cond_k > zero(FT)
                        Δql = scale_c * ql_k
                        Δqi = scale_c * qi_k
                        Δqr = scale_c * qr_k
                        Δqs = scale_c * qs_k
                        ᶜρql_fv[k] = ql_k - Δql
                        ᶜρqi_fv[k] = qi_k - Δqi
                        ᶜρqr_fv[k] = qr_k - Δqr
                        ᶜρqs_fv[k] = qs_k - Δqs
                        Δm = Δql + Δqi + Δqr + Δqs
                        ᶜρqt_fv[k] = ρqt_k - Δm
                        ᶜρ_fv[k] = ρ_k - Δm
                        ᶜρe_fv[k] -= scale_c * e_vap_fv[k]
                    end
                end
            end
            unrepaired = max(zero(FT), rem_deficit - total_cond)
        end
    else
        unrepaired = max(zero(FT), total_deficit - total_excess)
    end

    _write_unrepaired_deficit!(
        Val(HasDeficitDiag), deficit_col, unrepaired, ᶠlg_fv, ᶠdξ_fv,
    )
    return nothing
end

"""
    repair_column_water_conservatively!(Y, p; refresh_kinetic = true)

Borrow negative condensates from vapor and redistribute any column-local
negative `ρq_tot` / `q_vap` conservatively within the column — first from
positive vapor, then (for non-equilibrium microphysics) from local and
cross-cell positive condensates — updating `ρ` and `ρe_tot` consistently so
`∫ ρ_d dz`, `∫ ρq_tot dz`, and `∫ ρe_tot dz` are conserved to round-off.
Overwrites `p.precomputed.col_unrepaired_water_deficit` [kg m⁻²] when present.
Pass `refresh_kinetic = false` when `p.precomputed.ᶜK` is already current for
`(Y.c.uₕ, Y.f.u₃)`.
"""
function repair_column_water_conservatively!(
    Y,
    p;
    refresh_kinetic::Bool = true,
)
    MatrixFields.has_field(Y.c, @name(ρq_tot)) || return nothing

    FT = Spaces.undertype(axes(Y.c))
    thermo_params = CAP.thermodynamics_params(p.params)
    has_nonequil =
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics &&
        MatrixFields.has_field(Y.c, @name(ρq_lcl))
    has_deficit_diag =
        hasproperty(p.precomputed, :col_unrepaired_water_deficit)

    if refresh_kinetic
        p.precomputed.ᶜK .= compute_kinetic(Y.c.uₕ, Y.f.u₃)
    end

    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠlg = Fields.local_geometry_field(Y.f)
    geom = (; ᶜJ, ᶠlg, p.core.ᶠ∂ξ³∂x³, p.core.ᶜΦ)
    pre = (; p.precomputed.ᶜK)
    deficit =
        has_deficit_diag ? p.precomputed.col_unrepaired_water_deficit : ()

    sw = WaterRepairSweep{
        has_nonequil,
        has_deficit_diag,
        typeof(thermo_params),
        FT,
    }(
        thermo_params,
    )
    DataLayouts.foreach_column(
        sw, Y.c, geom, pre, deficit; shmem = Val(:none),
    )
    return nothing
end

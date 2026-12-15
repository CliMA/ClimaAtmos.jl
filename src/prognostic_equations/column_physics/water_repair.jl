# Pass-1 read-only diagnostics of total-water deficit `ρq_tot < 0` and local
# condensate inconsistency (`ρq_c < 0`, `ρn < 0`, or `Σ ρq_c > max(0, ρq_tot)`),
# avoiding DRAM writes on healthy columns.
@inline function _water_deficit_equilibrium(ρqt, J)
    FT = typeof(ρqt)
    z = zero(FT)
    return ifelse(ρqt < z, J * (-ρqt), z)
end

@inline function _water_deficit_nonequilibrium(ρqt, J, ql, qi, qr, qs)
    FT = typeof(ρqt)
    z = zero(FT)
    ρq_cond = max(z, ql) + max(z, qi) + max(z, qr) + max(z, qs)
    has_cond = ifelse(
        (ql < z) | (qi < z) | (qr < z) | (qs < z) | (ρq_cond > max(z, ρqt)),
        one(FT),
        z,
    )
    def_qt = ifelse(ρqt < z, J * (-ρqt), z)
    return SA.SVector(def_qt, has_cond)
end

@inline function _water_deficit_2m(ρqt, J, ql, qi, qr, qs, nl, nr)
    FT = typeof(ρqt)
    z = zero(FT)
    ρq_cond = max(z, ql) + max(z, qi) + max(z, qr) + max(z, qs)
    has_cond = ifelse(
        (ql < z) |
        (qi < z) |
        (qr < z) |
        (qs < z) |
        (nl < z) |
        (nr < z) |
        (ρq_cond > max(z, ρqt)),
        one(FT),
        z,
    )
    def_qt = ifelse(ρqt < z, J * (-ρqt), z)
    return SA.SVector(def_qt, has_cond)
end

# Upward energy-scan input `SVector(m, take, take_e)` for downward `ρq_tot`
# borrowing: evaluates donor thermodynamics only on active donors (`take > 0`).
# For non-equilibrium microphysics, a donor draws from vapor first and from
# condensate proportionally only if vapor is exhausted, matching the local
# condensate rescaling applied in Step 2.
struct _WaterBorrowEnergyInput{HasNonEquil, TP}
    thermo_params::TP
end

@inline function (op::_WaterBorrowEnergyInput{true})(
    ρ, ρqt, ρe, J, Φ, K, ql, qi, qr, qs, take,
)
    FT = typeof(ρ)
    z = zero(FT)
    tiny = floatmin(FT)
    m = J * ρqt
    take_e = if take > z
        ql_p = max(z, ql)
        qi_p = max(z, qi)
        qr_p = max(z, qr)
        qs_p = max(z, qs)
        ρq_liq = ql_p + qr_p
        ρq_ice = qi_p + qs_p
        ρq_cond = ρq_liq + ρq_ice
        inv_ρ = inv(max(ρ, eps(FT)))
        T = cell_thermo_state(
            op.thermo_params,
            Val(true),
            Val(true),
            ρ,
            ρe,
            Φ,
            K,
            max(ρqt, ρq_cond) * inv_ρ,
            ρq_liq * inv_ρ,
            ρq_ice * inv_ρ,
        ).T
        ΦK = Φ + K
        m_vap = J * max(z, ρqt - ρq_cond)
        m_cond = J * ρq_cond
        take_v = min(take, m_vap)
        take_c = max(z, take - take_v)
        e_out = take_v * (TD.internal_energy_vapor(op.thermo_params, T) + ΦK)
        if take_c > z && m_cond > z
            frac_c = ifelse(
                take_c >= m_cond,
                one(FT),
                min(take_c / max(m_cond, tiny), one(FT)),
            )
            ρe_cond =
                ρq_liq * (TD.internal_energy_liquid(op.thermo_params, T) + ΦK) +
                ρq_ice * (TD.internal_energy_ice(op.thermo_params, T) + ΦK)
            e_out += frac_c * (J * ρe_cond)
        end
        e_out
    else
        z
    end
    return SA.SVector(m, take, take_e)
end

@inline function (op::_WaterBorrowEnergyInput{false})(
    ρ, ρqt, ρe, J, Φ, K, take,
)
    FT = typeof(ρ)
    z = zero(FT)
    m = J * ρqt
    take_e = if take > z
        inv_ρ = inv(max(ρ, eps(FT)))
        T = cell_thermo_state(
            op.thermo_params,
            Val(false),
            Val(true),
            ρ,
            ρe,
            Φ,
            K,
            ρqt * inv_ρ,
            z,
            z,
        ).T
        take * (TD.internal_energy_vapor(op.thermo_params, T) + Φ + K)
    else
        z
    end
    return SA.SVector(m, take, take_e)
end

# Cell-wise `(ρqt_new, Δρ)` for downward `ρq_tot` borrowing, snapping emptied
# donors and fully covered receivers to exact zero while leaving untouched cells
# invariant.
@inline function _apply_water_borrow(ρqt, J, take, fill_m)
    FT = typeof(ρqt)
    z = zero(FT)
    m = J * ρqt
    # Pointwise donor/receiver update runs only inside columns that entered
    # borrowing; branching avoids dividing untouched levels by `J`.
    if take > z
        ρqt_new = ifelse(take >= m, z, max(z, ρqt - take / J))
        return SA.SVector(ρqt_new, ρqt_new - ρqt)
    elseif fill_m > z
        neg_m = -m
        full_recv =
            (fill_m >= neg_m) |
            (neg_m - fill_m <= _borrow_full_receiver_tolerance(FT) * neg_m)
        ρqt_new = ifelse(full_recv, z, ρqt + fill_m / J)
        return SA.SVector(ρqt_new, ρqt_new - ρqt)
    else
        return SA.SVector(ρqt, z)
    end
end

# Local phase-change rescale factor enforcing `Σ max(0, ρq_c) <= max(0, ρq_tot)`
# at fixed `(ρ, ρq_tot, ρe_tot)`, with an FMA guard so the rescaled sum stays
# `<= ρq_tot` after rounding.
@inline function _local_condensate_keep_fraction(ρqt, ql, qi, qr, qs)
    FT = typeof(ρqt)
    z = zero(FT)
    o = one(FT)
    ε = eps(FT)
    ql_p = max(z, ql)
    qi_p = max(z, qi)
    qr_p = max(z, qr)
    qs_p = max(z, qs)
    ρq_cond = ql_p + qi_p + qr_p + qs_p
    qt_pos = max(z, ρqt)
    if ρq_cond > qt_pos
        ratio = qt_pos / ρq_cond
        keep = ratio
        if qt_pos > z &&
           (ql_p * ratio + qi_p * ratio + qr_p * ratio + qs_p * ratio) *
           (o + FT(4) * ε) > qt_pos
            keep = ratio * (o - _borrow_full_receiver_tolerance(FT))
        end
        return keep
    end
    return o
end

"""
    _WaterRepairKernel{HasNonEquil, Has2M, HasDeficitDiag, TP, FT}

Level-parallel column kernel for `repair_column_water_conservatively!`,
repairing negative total water and condensate/vapor inconsistencies in two
steps while conserving cell-wise dry air `ρ_d = ρ − ρq_tot`, column-integrated
water `Σ J ρq_tot`, and column-integrated total energy `Σ J ρe_tot`:

 1. Downward `ρq_tot` borrowing (all moist models, when any cell has
    `ρq_tot < 0`): fill negative-`ρq_tot` cells from the nearest positive-`ρq_tot`
    donor cells below (search downward only, `donor < receiver`) via
    `Operators.column_accumulate!` scans into `ᶜtake`, `ᶜfill`, and `ᶜdelta_e`,
    drawing donor vapor first and donor condensate only if vapor is exhausted.
    Levels strictly above the highest `ρq_tot < 0` cell remain bitwise
    unchanged.
 2. Local phase change (non-equilibrium microphysics): at fixed
    `(ρ, ρq_tot, ρe_tot)`, clamp negative condensates (and 2M number densities)
    to zero and rescale condensates (and 2M numbers) wherever
    `Σ ρq_c > max(0, ρq_tot)` so `ρq_c >= 0` and `ρq_vap >= 0` in every cell
    with `ρq_tot >= 0`.
 3. Residual check: any remaining post-repair column-integrated total-water
    deficit is written to `deficit_col` (`kg m⁻²`, when `HasDeficitDiag`).
"""
struct _WaterRepairKernel{HasNonEquil, Has2M, HasDeficitDiag, TP, FT}
    thermo_params::TP
end

@inline function (op::_WaterRepairKernel{HasNonEquil, Has2M, HasDeficitDiag, TP, FT})(
    ᶜρ,
    ᶜρqt,
    ᶜρe,
    ᶜJ,
    ᶜJ_1,
    ᶠlg_1,
    ᶠdξ_1,
    ᶜΦ,
    ᶜK,
    ᶜtake,
    ᶜfill,
    ᶜdelta_e,
    cond_args,
    n_args,
    deficit_col,
) where {HasNonEquil, Has2M, HasDeficitDiag, TP, FT}
    z = zero(FT)
    o = one(FT)
    tiny = floatmin(FT)

    # Pass 1: read-only check for negative `ρq_tot` and (for non-equilibrium
    # microphysics) negative or over-budget condensates / 2M numbers.
    if HasNonEquil
        (ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs) = cond_args
        s_p1 = Operators.register_similar(ᶜJ_1, SA.SVector{2, FT})
        if Has2M
            (ᶜρnl, ᶜρnr) = n_args
            Operators.column_reduce!(
                +,
                s_p1,
                @. lazy(
                    _water_deficit_2m(
                        ᶜρqt, ᶜJ, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs, ᶜρnl, ᶜρnr,
                    ),
                )
            )
        else
            Operators.column_reduce!(
                +,
                s_p1,
                @. lazy(_water_deficit_nonequilibrium(ᶜρqt, ᶜJ, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs))
            )
        end
        p1_sum = @inbounds Fields.field_values(s_p1)[]
        qt_deficit = p1_sum[1]
        has_cond_issue = p1_sum[2] > z
    else
        s_p1 = Operators.register_similar(ᶜJ_1, FT)
        Operators.column_reduce!(
            +,
            s_p1,
            @. lazy(_water_deficit_equilibrium(ᶜρqt, ᶜJ))
        )
        qt_deficit = @inbounds Fields.field_values(s_p1)[]
        has_cond_issue = false
    end

    if !(qt_deficit > z) && !has_cond_issue
        if HasDeficitDiag
            @. deficit_col = z
        end
        return nothing
    end

    # Step 1: borrow positive `ρq_tot` from the nearest donor cells below
    # (search downward only, `donor < receiver`), conserving cell-wise `ρ_d`,
    # `∫ ρq_tot dz`, and `∫ ρe_tot dz` while leaving all levels above the
    # highest `ρq_tot < 0` cell bitwise unchanged.
    if qt_deficit > z
        comp1 = _GetComponent{1}()
        comp2 = _GetComponent{2}()
        comp3 = _GetComponent{3}()
        e_in_op = _WaterBorrowEnergyInput{HasNonEquil, TP}(op.thermo_params)
        Operators.column_accumulate!(
            _borrow_downward_scan_step,
            ᶜtake,
            @. lazy(ᶜJ * ᶜρqt);
            init = SA.SVector(z, z),
            transform = comp2,
            reverse = true,
        )
        Operators.column_accumulate!(
            _borrow_upward_mass_scan_step,
            ᶜfill,
            @. lazy(_borrow_mass_take(ᶜρqt, ᶜJ, ᶜtake));
            init = SA.SVector(z, z),
            transform = comp2,
            reverse = false,
        )
        if HasNonEquil
            (ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs) = cond_args
            Operators.column_accumulate!(
                _borrow_upward_energy_scan_step,
                ᶜdelta_e,
                @. lazy(
                    e_in_op(
                        ᶜρ, ᶜρqt, ᶜρe, ᶜJ, ᶜΦ, ᶜK, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs, ᶜtake,
                    ),
                );
                init = SA.SVector(z, z, z),
                transform = comp3,
                reverse = false,
            )
        else
            Operators.column_accumulate!(
                _borrow_upward_energy_scan_step,
                ᶜdelta_e,
                @. lazy(e_in_op(ᶜρ, ᶜρqt, ᶜρe, ᶜJ, ᶜΦ, ᶜK, ᶜtake));
                init = SA.SVector(z, z, z),
                transform = comp3,
                reverse = false,
            )
        end
        ᶜupd = @. _apply_water_borrow(ᶜρqt, ᶜJ, ᶜtake, ᶜfill)
        @. ᶜρqt = ifelse((ᶜtake > z) | (ᶜfill > z), comp1(ᶜupd), ᶜρqt)
        @. ᶜρ = ifelse((ᶜtake > z) | (ᶜfill > z), ᶜρ + comp2(ᶜupd), ᶜρ)
        @. ᶜρe = ifelse((ᶜtake > z) | (ᶜfill > z), ᶜρe + ᶜdelta_e / ᶜJ, ᶜρe)
    end

    # Step 2 (non-equilibrium microphysics): local phase change at fixed
    # `(ρ, ρq_tot, ρe_tot)` clamping negative condensates (and 2M numbers) to
    # zero and rescaling wherever `Σ ρq_c > max(0, ρq_tot)`.
    if HasNonEquil
        (ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs) = cond_args
        ᶜkeep = @. _local_condensate_keep_fraction(ᶜρqt, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs)
        @. ᶜρql = ifelse((ᶜρql < z) | (ᶜkeep < o), max(z, ᶜρql) * ᶜkeep, ᶜρql)
        @. ᶜρqi = ifelse((ᶜρqi < z) | (ᶜkeep < o), max(z, ᶜρqi) * ᶜkeep, ᶜρqi)
        @. ᶜρqr = ifelse((ᶜρqr < z) | (ᶜkeep < o), max(z, ᶜρqr) * ᶜkeep, ᶜρqr)
        @. ᶜρqs = ifelse((ᶜρqs < z) | (ᶜkeep < o), max(z, ᶜρqs) * ᶜkeep, ᶜρqs)
        if Has2M
            (ᶜρnl, ᶜρnr) = n_args
            @. ᶜρnl = ifelse((ᶜρnl < z) | (ᶜkeep < o), max(z, ᶜρnl) * ᶜkeep, ᶜρnl)
            @. ᶜρnr = ifelse((ᶜρnr < z) | (ᶜkeep < o), max(z, ᶜρnr) * ᶜkeep, ᶜρnr)
        end
    end

    if HasDeficitDiag
        if qt_deficit > z
            s_rem = Operators.register_similar(ᶜJ_1, FT)
            Operators.column_reduce!(
                +,
                s_rem,
                @. lazy(_water_deficit_equilibrium(ᶜρqt, ᶜJ))
            )
            unrepaired = @inbounds Fields.field_values(s_rem)[]
            A_sfc =
                @inbounds Fields.field_values(ᶠlg_1)[].J *
                          Fields.field_values(ᶠdξ_1)[]
            val = unrepaired / max(A_sfc, tiny)
            @. deficit_col = val
        else
            @. deficit_col = z
        end
    end
    return nothing
end

function _launch_water_repair!(
    ::Val{HasNonEquil},
    ::Val{Has2M},
    ::Val{HasDeficitDiag},
    Y,
    p,
    thermo_params::TP,
    ::Type{FT},
) where {HasNonEquil, Has2M, HasDeficitDiag, TP, FT}
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶜJ_1 = Fields.level(ᶜJ, 1)
    ᶠlg_1 = Fields.level(Fields.local_geometry_field(Y.f), Fields.half)
    ᶠdξ_1 = Fields.level(p.core.ᶠ∂ξ³∂x³, Fields.half)
    cond_args = HasNonEquil ? (Y.c.ρq_lcl, Y.c.ρq_icl, Y.c.ρq_rai, Y.c.ρq_sno) : ()
    n_args = Has2M ? (Y.c.ρn_lcl, Y.c.ρn_rai) : ()
    deficit = HasDeficitDiag ? p.precomputed.col_unrepaired_water_deficit : ()
    op = _WaterRepairKernel{HasNonEquil, Has2M, HasDeficitDiag, TP, FT}(thermo_params)
    DataLayouts.foreach_column(
        op,
        Y.c.ρ,
        Y.c.ρq_tot,
        Y.c.ρe_tot,
        ᶜJ,
        ᶜJ_1,
        ᶠlg_1,
        ᶠdξ_1,
        p.core.ᶜΦ,
        p.precomputed.ᶜK,
        p.scratch.ᶜtemp_scalar,
        p.scratch.ᶜtemp_scalar_2,
        p.scratch.ᶜtemp_scalar_3,
        cond_args,
        n_args,
        deficit;
        mask = Spaces.get_mask(axes(Y.c)),
    )
    return nothing
end

"""
    repair_column_water_conservatively!(Y, p; refresh_kinetic = true)

Dispatch conservative column water repair on
`p.atmos.numerics.column_water_repair`.

Under `Val(true)` (default), repairs negative total water and
condensate/vapor inconsistencies in two steps:

 1. Negative `ρq_tot` is filled conservatively by borrowing from the nearest
    positive-`ρq_tot` donor cells below (search downward only,
    `donor < receiver`, drawing donor vapor first and condensate only when
    vapor is exhausted), updating `ρ` and `ρe_tot` so cell-wise `ρ_d`,
    `∫ ρq_tot dz`, and `∫ ρe_tot dz` are conserved to round-off while levels
    strictly above any `ρq_tot < 0` deficit remain untouched.
 2. For non-equilibrium microphysics, negative condensates (and 2M number
    densities) are clamped to zero and condensates (and 2M numbers) are
    rescaled locally wherever `Σ ρq_c > max(0, ρq_tot)` at fixed
    `(ρ, ρq_tot, ρe_tot)`.

Because borrowing is strictly downward, a `ρq_tot < 0` deficit at the bottom
cell (`k = 1`, e.g., from coupled surface fluxes or horizontal transport) or
any deficit with no positive donor below cannot be filled; covered deficits can
also retain `O(eps(FT))` rounding residuals in `Float32`. Any post-repair
column-integrated deficit is written to
`p.precomputed.col_unrepaired_water_deficit` [kg m⁻²] when present. Pass
`refresh_kinetic = false` when `p.precomputed.ᶜK` is already current for
`(Y.c.uₕ, Y.f.u₃)`.

Under `Val(false)`, this is a compile-time no-op (leaving
`p.precomputed.col_unrepaired_water_deficit` untouched at zero).
"""
@inline repair_column_water_conservatively!(
    Y,
    p;
    refresh_kinetic::Bool = true,
) = _repair_column_water!(
    p.atmos.numerics.column_water_repair, Y, p, refresh_kinetic,
)

@inline _repair_column_water!(::Val{false}, Y, p, refresh_kinetic::Bool) = nothing

function _repair_column_water!(
    ::Val{true},
    Y,
    p,
    refresh_kinetic::Bool,
)
    MatrixFields.has_field(Y.c, @name(ρq_tot)) || return nothing

    FT = Spaces.undertype(axes(Y.c))
    thermo_params = CAP.thermodynamics_params(p.params)
    has_nonequil =
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics &&
        MatrixFields.has_field(Y.c, @name(ρq_lcl))
    has_2m =
        has_nonequil &&
        MatrixFields.has_field(Y.c, @name(ρn_lcl)) &&
        MatrixFields.has_field(Y.c, @name(ρn_rai))
    has_deficit_diag =
        hasproperty(p.precomputed, :col_unrepaired_water_deficit)

    if refresh_kinetic
        p.precomputed.ᶜK .= compute_kinetic(Y.c.uₕ, Y.f.u₃)
    end

    _launch_water_repair!(
        Val(has_nonequil),
        Val(has_2m),
        Val(has_deficit_diag),
        Y,
        p,
        thermo_params,
        FT,
    )
    return nothing
end

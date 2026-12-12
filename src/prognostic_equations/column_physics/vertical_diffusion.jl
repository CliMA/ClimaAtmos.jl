"""
    MomentumVDiffColumnSweep{DiffuseU₃, FT}

Column sweep of the backward-Euler vertical diffusion of the physical
horizontal velocity with the face weights `weights_col.ᶠw_u` (`ρK` at faces)
and the surface stress `sfc_col.ρ_flux_uₕ` as a Neumann flux, or as an
implicit Robin drag when `is_standalone`. The two velocity components share
one factored matrix. The increment of the physical `UV` components converts
back to `Covariant12` with the cell geometry, so `w` stays fixed on sloped
coordinates.

With `DiffuseU₃`, the vertical stress `τ₃₃ = -2νₜ ∂w/∂z` then diffuses `w` on
the interior faces with the center weights `weights_col.ᶜw_w = ρνₜ`, keeping
`w` fixed at the top and bottom faces; the matching `uₕ` increment keeps the
physical horizontal velocity fixed.

# Fields

  - `Δt`: (sub)step [s]
  - `has_sfc`: the surface stress acts on the lowest cell
  - `is_standalone`: the surface stress is an implicit drag, and the sweep
    writes the realized stress back to `sfc_col.ρ_flux_uₕ`
"""
struct MomentumVDiffColumnSweep{DiffuseU₃, FT} <: ColumnSweep
    Δt::FT
    has_sfc::Bool
    is_standalone::Bool
end

# Physical horizontal velocity at cell `k`: the covariant basis tilts with the
# terrain, so the `UV` components combine `uₕ` with the center-interpolated
# `u₃`, as in `ᶜu = C123(ᶜuₕ) + ᶜinterp(C123(ᶠu₃))`.
Base.@propagate_inbounds @inline function _cell_physical_uv(
    ᶜuₕ_fv,
    ᶠu₃_fv,
    ᶜlg_fv,
    k,
)
    lg = ᶜlg_fv[k]
    ᶜu₃ = (ᶠu₃_fv[k] + ᶠu₃_fv[k + 1]) / 2
    return Geometry.UVVector(ᶜuₕ_fv[k], lg) + Geometry.UVVector(ᶜu₃, lg)
end

# Physical vertical velocity `w` from a face `u₃`.
@inline _face_physical_w(u₃, lg) = Geometry.WVector(u₃, lg).components.data[1]

@inline function (sw::MomentumVDiffColumnSweep{DiffuseU₃})(
    Yc_col,
    Yf_col,
    geom_col,
    weights_col,
    sfc_col,
) where {DiffuseU₃}
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    ε = eps(FT)

    ᶜρ_fv = Yc_col.ρ
    ᶜuₕ_fv = Yc_col.uₕ
    ᶠu₃_fv = Yf_col.u₃
    ᶜlg_fv = geom_col.ᶜlg
    ᶜJ_fv = geom_col.ᶜlg.J
    ᶠlg_fv = geom_col.ᶠlg
    ᶠw_u_fv = weights_col.ᶠw_u

    diag_fv = column_buffer(FT, ᶜρ_fv)
    offdiag_fv = column_buffer(FT, ᶜρ_fv)
    rhs1_fv = column_buffer(FT, ᶜρ_fv)
    rhs2_fv = column_buffer(FT, ᶜρ_fv)

    nz = column_length(Yc_col.ρ)

    assemble_diffusion_matrix!(
        diag_fv, offdiag_fv, ᶜJ_fv, ᶜρ_fv, ᶠlg_fv, ᶠw_u_fv, Δt, nz,
    )
    # Solve in increment form `δu = u^{n+1} - u_old` so `δu ≡ 0` (bitwise
    # untouched `ᶜuₕ`) when fluxes and surface stress vanish.
    @inbounds for k in 1:nz
        uv_k = _cell_physical_uv(ᶜuₕ_fv, ᶠu₃_fv, ᶜlg_fv, k)
        rhs1_fv[k] = uv_k.components.data[1]
        rhs2_fv[k] = uv_k.components.data[2]
    end

    γ_drag = zero(FT)
    f_old_1 = zero(FT)
    f_old_2 = zero(FT)
    @inbounds begin
        if sw.has_sfc
            sfc_factor = surface_c3_flux_factor(ᶠlg_fv[1])
            # Physical components of the horizontal stress in cell 1.
            τ_old = sfc_col.ρ_flux_uₕ[]
            f_old = Geometry.UVVector(
                C12(τ_old.components.data[1], τ_old.components.data[2]),
                ᶜlg_fv[1],
            )
            f_old_1 = f_old.components.data[1]
            f_old_2 = f_old.components.data[2]
            if sw.is_standalone
                u1_old = rhs1_fv[1]
                u2_old = rhs2_fv[1]
                u_sq = u1_old * u1_old + u2_old * u2_old
                dot_fu = f_old_1 * u1_old + f_old_2 * u2_old
                if u_sq > ε && dot_fu < zero(FT)
                    # Implicit Robin drag linearization:
                    # `f_new = f_old - γ * δu[1]`.
                    γ_drag = -dot_fu / u_sq
                    diag_fv[1] += Δt * sfc_factor * γ_drag
                end
            end
            jf1_bot = sfc_factor * f_old_1
            jf2_bot = sfc_factor * f_old_2
        else
            jf1_bot = zero(FT)
            jf2_bot = zero(FT)
        end

        u1_lo = rhs1_fv[1]
        u2_lo = rhs2_fv[1]
        for k in 1:nz
            u1_hi = k < nz ? rhs1_fv[k + 1] : u1_lo
            u2_hi = k < nz ? rhs2_fv[k + 1] : u2_lo
            if k < nz
                G_top = vertical_face_conductance(ᶠlg_fv[k + 1], ᶠw_u_fv[k + 1])
                jf1_top = -G_top * (u1_hi - u1_lo)
                jf2_top = -G_top * (u2_hi - u2_lo)
            else
                jf1_top = zero(FT)
                jf2_top = zero(FT)
            end
            rhs1_fv[k] = -Δt * (jf1_top - jf1_bot)
            rhs2_fv[k] = -Δt * (jf2_top - jf2_bot)
            jf1_bot = jf1_top
            jf2_bot = jf2_top
            u1_lo = u1_hi
            u2_lo = u2_hi
        end
    end

    SymTri = LinearAlgebra.SymTridiagonal
    band_matrix_factor!(SymTri, diag_fv, diag_fv, offdiag_fv, nz)
    band_matrix_solve_factored!(
        SymTri, rhs1_fv, rhs1_fv, diag_fv, offdiag_fv, nz,
    )
    band_matrix_solve_factored!(
        SymTri, rhs2_fv, rhs2_fv, diag_fv, offdiag_fv, nz,
    )

    if sw.has_sfc && sw.is_standalone && γ_drag > zero(FT)
        @inbounds begin
            τ_old = sfc_col.ρ_flux_uₕ[]
            f_new = C12(
                Geometry.UVVector(
                    f_old_1 - γ_drag * rhs1_fv[1],
                    f_old_2 - γ_drag * rhs2_fv[1],
                ),
                ᶜlg_fv[1],
            )
            sfc_col.ρ_flux_uₕ[] = typeof(τ_old)(
                SA.SMatrix{1, 2, FT, 2}(
                    f_new.components.data[1],
                    f_new.components.data[2],
                ),
                axes(τ_old),
            )
        end
    end

    @inbounds for k in 1:nz
        δ1 = rhs1_fv[k]
        δ2 = rhs2_fv[k]
        if (δ1 != zero(FT)) | (δ2 != zero(FT))
            ᶜuₕ_fv[k] = ᶜuₕ_fv[k] + C12(Geometry.UVVector(δ1, δ2), ᶜlg_fv[k])
        end
    end

    if DiffuseU₃ && nz > 1
        # Unknowns are `w` on the interior faces `f = j + 1`, `j = 1:(nz - 1)`;
        # the flux `2ρνₜ g³³ ∂w/∂ξ³` lives at centers, as in `ᶠdiffdivᵥ_u₃`.
        ᶜw_w_fv = weights_col.ᶜw_w
        nf = nz - 1
        @inbounds begin
            w_bot = _face_physical_w(ᶠu₃_fv[1], ᶠlg_fv[1])
            w_top = _face_physical_w(ᶠu₃_fv[nz + 1], ᶠlg_fv[nz + 1])
            G_bot_w = vertical_face_conductance(ᶜlg_fv[1], 2 * ᶜw_w_fv[1])
            for j in 1:nf
                f = j + 1
                G_top_w = vertical_face_conductance(ᶜlg_fv[f], 2 * ᶜw_w_fv[f])
                Jρ_f = ᶠlg_fv[f].J * (ᶜρ_fv[f - 1] + ᶜρ_fv[f]) / 2
                diag_fv[j] = Jρ_f + Δt * (G_top_w + G_bot_w)
                rhs_j = Jρ_f * _face_physical_w(ᶠu₃_fv[f], ᶠlg_fv[f])
                if j == 1
                    rhs_j += Δt * G_bot_w * w_bot
                end
                if j == nf
                    rhs_j += Δt * G_top_w * w_top
                else
                    offdiag_fv[j] = -Δt * G_top_w
                end
                rhs1_fv[j] = rhs_j
                G_bot_w = G_top_w
            end
            band_matrix_factor!(
                SymTri, diag_fv, diag_fv, offdiag_fv, nf,
            )
            band_matrix_solve_factored!(
                SymTri, rhs1_fv, rhs1_fv, diag_fv, offdiag_fv, nf,
            )
            # `Δu₃` per interior face, kept in `rhs1` for the `uₕ` update below.
            for j in 1:nf
                f = j + 1
                Δw = rhs1_fv[j] - _face_physical_w(ᶠu₃_fv[f], ᶠlg_fv[f])
                Δu₃ = C3(Geometry.WVector(Δw), ᶠlg_fv[f])
                ᶠu₃_fv[f] = ᶠu₃_fv[f] + Δu₃
                rhs1_fv[j] = Δu₃.components.data[1]
            end
            # `C12` of the `w` increment cancels the `UV` part of `C3(Δu₃)`, so
            # the physical horizontal velocity stays fixed; it is zero on flat
            # coordinates.
            for k in 1:nz
                Δu₃_bot = k > 1 ? rhs1_fv[k - 1] : zero(FT)
                Δu₃_top = k < nz ? rhs1_fv[k] : zero(FT)
                lg = ᶜlg_fv[k]
                Δw_c = Geometry.WVector(C3((Δu₃_bot + Δu₃_top) / 2), lg)
                ᶜuₕ_fv[k] = ᶜuₕ_fv[k] + C12(Δw_c, lg)
            end
        end
    end

    return nothing
end

# Pointwise pre-step thermodynamics for vertical diffusion: populates the heat
# capacity, vapor/condensate enthalpies, and diffusing condensate scratch
# fields before `ρq_tot` and `ρ` advance, and optionally writes the diffusing
# water density `ρq_tot - (ρq_rai + ρq_sno)` for non-equilibrium models without
# precipitation diffusion.
struct _VDiffThermoPrepOp{HasNonEquil, TP} <: ColumnSweep
    thermo_params::TP
    precipitation::Bool
end

@inline _write_opt_pt!(::Tuple{}, _) = nothing
@inline function _write_opt_pt!(pt, val)
    @inbounds pt[] = val
    return nothing
end

@inline function (op::_VDiffThermoPrepOp{HasNonEquil})(
    ρ_pt,
    ρe_pt,
    ρqt_pt,
    nonequil_pt,
    Φ_pt,
    K_pt,
    uv_pt,
    ρq_eff_pt,
) where {HasNonEquil}
    tps = op.thermo_params
    @inbounds begin
        ρ_k = ρ_pt[]
        FT = typeof(ρ_k)
        ε = eps(FT)
        inv_ρ = inv(max(ρ_k, ε))
        ρqt_k = ρqt_pt[]
        qt_nn = max(zero(FT), ρqt_k * inv_ρ)
        ql_nn =
            HasNonEquil ? max(zero(FT), nonequil_pt.ρq_lcl[] * inv_ρ) : zero(FT)
        qi_nn =
            HasNonEquil ? max(zero(FT), nonequil_pt.ρq_icl[] * inv_ρ) : zero(FT)
        ρqr_k = HasNonEquil ? nonequil_pt.ρq_rai[] : zero(FT)
        ρqs_k = HasNonEquil ? nonequil_pt.ρq_sno[] : zero(FT)
        qr_nn = max(zero(FT), ρqr_k * inv_ρ)
        qs_nn = max(zero(FT), ρqs_k * inv_ρ)
        Φ_k = Φ_pt[]
        ts = cell_thermo_state(
            tps,
            Val(HasNonEquil),
            Val(true),
            ρ_k,
            ρe_pt[],
            Φ_k,
            K_pt[],
            qt_nn,
            ql_nn + qr_nn,
            qi_nn + qs_nn,
        )
        T_k = ts.T

        q_t_diff =
            (HasNonEquil && !op.precipitation) ?
            max(zero(FT), qt_nn - qr_nn - qs_nn) : qt_nn
        q_l_diff = if HasNonEquil
            op.precipitation ? (ql_nn + qr_nn) : ql_nn
        else
            ts.q_liq
        end
        q_i_diff = if HasNonEquil
            op.precipitation ? (qi_nn + qs_nn) : qi_nn
        else
            ts.q_ice
        end
        uv_pt.cp[] = TD.cp_m(tps, q_t_diff, q_l_diff, q_i_diff)
        uv_pt.hvp[] = TD.enthalpy_vapor(tps, T_k) + Φ_k
        uv_pt.hlv[] = TD.enthalpy_liquid(tps, T_k) - TD.enthalpy_vapor(tps, T_k)
        uv_pt.hiv[] = TD.enthalpy_ice(tps, T_k) - TD.enthalpy_vapor(tps, T_k)
        uv_pt.ql_diff[] = q_l_diff
        uv_pt.qi_diff[] = q_i_diff
        if HasNonEquil && !op.precipitation
            _write_opt_pt!(ρq_eff_pt, ρqt_k - (ρqr_k + ρqs_k))
        end
    end
    return nothing
end

function _prep_vdiff_thermo!(
    ::Val{HasNonEquil},
    uv_c,
    ᶜρq_eff,
    Y,
    p,
    thermo_params,
    precipitation::Bool,
) where {HasNonEquil}
    uv_data = uv_c.components.data
    uv_out = (;
        cp = Fields.field_values(uv_data.:1),
        hvp = Fields.field_values(uv_data.:2),
        hlv = Fields.field_values(uv_data.:3),
        hiv = Fields.field_values(uv_data.:4),
        ql_diff = Fields.field_values(uv_data.:5),
        qi_diff = Fields.field_values(uv_data.:6),
    )
    nonequil_in = if HasNonEquil
        (;
            ρq_lcl = Fields.field_values(Y.c.ρq_lcl),
            ρq_icl = Fields.field_values(Y.c.ρq_icl),
            ρq_rai = Fields.field_values(Y.c.ρq_rai),
            ρq_sno = Fields.field_values(Y.c.ρq_sno),
        )
    else
        ()
    end
    ρq_eff_out = isnothing(ᶜρq_eff) ? () : Fields.field_values(ᶜρq_eff)
    DataLayouts.foreach_point(
        _VDiffThermoPrepOp{HasNonEquil, typeof(thermo_params)}(
            thermo_params, precipitation,
        ),
        Fields.field_values(Y.c.ρ),
        Fields.field_values(Y.c.ρe_tot),
        Fields.field_values(Y.c.ρq_tot),
        nonequil_in,
        Fields.field_values(p.core.ᶜΦ),
        Fields.field_values(p.precomputed.ᶜK),
        uv_out,
        ρq_eff_out;
        mask = Spaces.get_mask(axes(Y.c)),
    )
    return nothing
end

# 1-level pointwise functor capping downward standalone surface moisture flux
# against cell-1 available effective water mass.
struct _CapSfcMoistureFluxOp{TP, FT} <: ColumnSweep
    thermo_params::TP
    Δt::FT
    is_prescribed_sfc::Bool
end

@inline function (op::_CapSfcMoistureFluxOp)(
    sfc_q_pt,
    sfc_h_pt,
    sfc_T_pt,
    ᶠlg_bot_pt,
    ᶜJ_1_pt,
    ᶜρq_eff_1_pt,
)
    _cap_standalone_sfc_moisture_flux!(
        sfc_q_pt,
        sfc_h_pt,
        sfc_T_pt,
        @inbounds(ᶠlg_bot_pt[]),
        @inbounds(ᶜJ_1_pt[] * ᶜρq_eff_1_pt[]),
        op.Δt,
        op.thermo_params,
        op.is_prescribed_sfc,
    )
    return nothing
end

# Cap downward standalone surface moisture flux, diffuse `ᶜρq_eff`, and update
# `ρ` (and `ρq_tot` when `ᶜρq_eff !== Y.c.ρq_tot`) in flux-divergence form.
# Concrete `ᶜρq_eff` avoids a `Union` between `p.scratch.ᶜtemp_scalar` and
# `Y.c.ρq_tot`.
@inline function _solve_qt_eff_diffusion!(
    ᶜρq_eff,
    update_ρq_tot::Bool,
    Y,
    has_sfc::Bool,
    is_standalone::Bool,
    is_prescribed_sfc::Bool,
    thermo_params,
    Δt_FT,
    ᶜJ,
    ᶠlg,
    ᶠw_h,
    jf_qt,
    sfc_conditions,
)
    FT = typeof(Δt_FT)
    if has_sfc && is_standalone
        ᶠlg_bot = Fields.level(ᶠlg, Operators.left_face_boundary_idx(axes(Y.f)))
        DataLayouts.foreach_point(
            _CapSfcMoistureFluxOp(thermo_params, Δt_FT, is_prescribed_sfc),
            Fields.field_values(sfc_conditions.ρ_flux_q_tot),
            Fields.field_values(sfc_conditions.ρ_flux_h_tot),
            Fields.field_values(sfc_conditions.T_sfc),
            Fields.field_values(ᶠlg_bot),
            Fields.field_values(Fields.level(ᶜJ, 1)),
            Fields.field_values(Fields.level(ᶜρq_eff, 1));
            mask = Spaces.get_mask(axes(Y.c)),
        )
    end

    fill!(jf_qt, zero(FT))
    if has_sfc
        ColumnSolvers.implicit_vertical_diffusion!(
            (ᶜρq_eff,),
            Y.c.ρ,
            ᶠw_h,
            Δt_FT;
            bottom_flux = (sfc_conditions.ρ_flux_q_tot,),
            face_flux = (jf_qt,),
        )
    else
        ColumnSolvers.implicit_vertical_diffusion!(
            (ᶜρq_eff,),
            Y.c.ρ,
            ᶠw_h,
            Δt_FT;
            face_flux = (jf_qt,),
        )
    end

    ᶜdiff = Operators.FaceDifferenceF2C()
    if update_ρq_tot
        @. Y.c.ρq_tot -= (Δt_FT / ᶜJ) * ᶜdiff(jf_qt)
    end
    @. Y.c.ρ -= (Δt_FT / ᶜJ) * ᶜdiff(jf_qt)
    return nothing
end

# Prepare pre-step thermodynamic scratch fields, cap downward standalone
# surface moisture flux, diffuse effective total water via ClimaCore's
# `ColumnSolvers.implicit_vertical_diffusion!`, and update `ρ` (and `ρq_tot`
# when precipitation does not diffuse) in flux-divergence form.
function _diffuse_moisture_and_prep_thermo!(
    Y,
    p,
    has_nonequil::Bool,
    precipitation::Bool,
    has_sfc::Bool,
    is_standalone::Bool,
    is_prescribed_sfc::Bool,
    thermo_params,
    Δt_FT,
    ᶜJ,
    ᶠlg,
    ᶠw_h,
    jf_qt,
    uv_c,
    sfc_conditions,
)
    if has_nonequil && !precipitation
        ᶜρq_eff = p.scratch.ᶜtemp_scalar
        _prep_vdiff_thermo!(
            Val(true), uv_c, ᶜρq_eff, Y, p, thermo_params, false,
        )
        _solve_qt_eff_diffusion!(
            ᶜρq_eff,
            true,
            Y,
            has_sfc,
            is_standalone,
            is_prescribed_sfc,
            thermo_params,
            Δt_FT,
            ᶜJ,
            ᶠlg,
            ᶠw_h,
            jf_qt,
            sfc_conditions,
        )
    else
        if has_nonequil
            _prep_vdiff_thermo!(
                Val(true), uv_c, nothing, Y, p, thermo_params, true,
            )
        else
            _prep_vdiff_thermo!(
                Val(false), uv_c, nothing, Y, p, thermo_params, precipitation,
            )
        end
        _solve_qt_eff_diffusion!(
            Y.c.ρq_tot,
            false,
            Y,
            has_sfc,
            is_standalone,
            is_prescribed_sfc,
            thermo_params,
            Δt_FT,
            ᶜJ,
            ᶠlg,
            ᶠw_h,
            jf_qt,
            sfc_conditions,
        )
    end
    return nothing
end

"""
    EnthalpyTVDiffColumnSweep{HasQ, HasNonEquil, TP, FT}

Column sweep of the vertical diffusion of energy that follows the moisture
diffusion solve: it applies the enthalpy flux that the water fluxes carry,
solves the backward-Euler diffusion of liquid-ice static energy for the
temperature (with the surface heat flux), and updates `ρe_tot` in
flux-divergence form. With equilibrium microphysics, the temperature solve
holds the pre-step condensate partition fixed.

# Fields

  - `thermo_params`: thermodynamics parameter set
  - `Δt`: (sub)step [s]
  - `has_sfc`: the surface heat flux enters the lowest cell
  - `blend`: the cloud species take the blended flux of
    `BlendedCloudDiffColumnSweep`, which reads the liquid-ice static energy
    flux that this sweep leaves in the scratch fields
"""
struct EnthalpyTVDiffColumnSweep{HasQ, HasNonEquil, TP, FT} <: ColumnSweep
    thermo_params::TP
    Δt::FT
    has_sfc::Bool
    blend::Bool
end

@inline function (sw::EnthalpyTVDiffColumnSweep{HasQ, HasNonEquil})(
    Yc_col,
    geom_col,
    weights_col,
    scratch_col,
    sfc_col,
) where {HasQ, HasNonEquil}
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    tps = sw.thermo_params
    cp_d = TD.Parameters.cp_d(tps)
    ε = eps(FT)

    ᶜρ_fv = Yc_col.ρ
    ᶜρe_fv = Yc_col.ρe_tot
    ᶜK_fv = geom_col.ᶜK
    ᶜJ_fv = geom_col.ᶜJ
    ᶠlg_fv = geom_col.ᶠlg
    ᶜΦ_fv = geom_col.ᶜΦ
    ᶠw_h_fv = weights_col.ᶠw_h

    diag_fv = column_buffer(FT, ᶜρ_fv)
    offdiag_fv = column_buffer(FT, ᶜρ_fv)
    rhs_fv = column_buffer(FT, ᶜρ_fv)
    sol_fv = column_buffer(FT, ᶜρ_fv)
    jf_qt_fv = scratch_col.jf_qt
    uv_c = scratch_col.uv_c.components.data
    cp_fv = uv_c.:1
    hvp_fv = uv_c.:2
    hlv_fv = uv_c.:3
    hiv_fv = uv_c.:4
    ql_diff_fv = uv_c.:5
    qi_diff_fv = uv_c.:6
    uv_f = scratch_col.uv_f.components.data
    jf_sl_fv = uv_f.:1
    jf_ql_fv = uv_f.:2
    jf_qi_fv = uv_f.:3
    jf_w_fv = face_buffer(FT, ᶜρ_fv)

    nz = column_length(Yc_col.ρ)

    # Apply the realized vapor-enthalpy flux `hvp_f * jf_qt` (plus realized
    # condensate enthalpy fluxes `hlv_f * jf_ql + hiv_f * jf_qi` for unblended
    # non-equilibrium microphysics) to `ρe_mid`. For equilibrium microphysics
    # and the blended cloud-species flux, the condensate gradient flux enters
    # directly into the initial `δT` face flux below, keeping `Δs_l = 0` exact
    # without Float32 cancellation at large diffusion numbers.
    if HasQ
        @inbounds begin
            jf_w_fv[1] = zero(FT)
            for f in 2:nz
                hvp_f = (hvp_fv[f - 1] + hvp_fv[f]) / 2
                jf_f = hvp_f * jf_qt_fv[f]
                if HasNonEquil && !sw.blend
                    hlv_f = (hlv_fv[f - 1] + hlv_fv[f]) / 2
                    hiv_f = (hiv_fv[f - 1] + hiv_fv[f]) / 2
                    jf_f += hlv_f * jf_ql_fv[f] + hiv_f * jf_qi_fv[f]
                end
                jf_w_fv[f] = jf_f
            end
            jf_w_fv[nz + 1] = zero(FT)
        end
    end

    # The matrix is symmetric: the face product `G cp` of the top face of
    # cell `k` is that of the bottom face of cell `k + 1`.
    Gcp_bot = zero(FT)
    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        ρ_new_k = ᶜρ_fv[k]
        inv_ρ_new = inv(max(ρ_new_k, ε))
        qt_new_nn =
            HasQ ? max(zero(FT), Yc_col.ρq_tot[k] * inv_ρ_new) :
            zero(FT)
        ql_k = HasNonEquil ? Yc_col.ρq_lcl[k] * inv_ρ_new : zero(FT)
        qi_k = HasNonEquil ? Yc_col.ρq_icl[k] * inv_ρ_new : zero(FT)
        qr_k = HasNonEquil ? Yc_col.ρq_rai[k] * inv_ρ_new : zero(FT)
        qs_k = HasNonEquil ? Yc_col.ρq_sno[k] * inv_ρ_new : zero(FT)

        ρe_mid_k = if HasQ
            ᶜρe_fv[k] - (Δt / J_k) * (jf_w_fv[k + 1] - jf_w_fv[k])
        else
            ᶜρe_fv[k]
        end
        if HasQ
            ᶜρe_fv[k] = ρe_mid_k
        end

        # Temperature and heat capacity at the fixed condensate partition of
        # the `δT` solve. With equilibrium microphysics, holding `ql_diff` and
        # `qi_diff` fixed keeps a layer well mixed in `(s_l, q_t)` a fixed
        # point and the step stable for every diffusion number.
        T_star_k, cv_k = if HasQ && !HasNonEquil
            ql_frozen = ql_diff_fv[k]
            qi_frozen = qi_diff_fv[k]
            e_int_mid = ρe_mid_k * inv_ρ_new - ᶜK_fv[k] - ᶜΦ_fv[k]
            (
                TD.air_temperature(
                    tps, e_int_mid, qt_new_nn, ql_frozen, qi_frozen,
                ),
                TD.cv_m(tps, qt_new_nn, ql_frozen, qi_frozen),
            )
        else
            ts_mid = cell_thermo_state(
                tps,
                Val(HasNonEquil),
                Val(HasQ),
                ρ_new_k,
                ρe_mid_k,
                ᶜΦ_fv[k],
                ᶜK_fv[k],
                qt_new_nn,
                max(zero(FT), ql_k) + max(zero(FT), qr_k),
                max(zero(FT), qi_k) + max(zero(FT), qs_k),
            )
            (
                ts_mid.T,
                HasQ ? TD.cv_m(tps, qt_new_nn, ts_mid.q_liq, ts_mid.q_ice) :
                TD.Parameters.cv_d(tps),
            )
        end

        G_top =
            k < nz ?
            vertical_face_conductance(ᶠlg_fv[k + 1], ᶠw_h_fv[k + 1]) :
            zero(FT)
        cp_top = k < nz ? (HasQ ? (cp_fv[k] + cp_fv[k + 1]) / 2 : cp_d) : zero(FT)
        Gcp_top = G_top * cp_top

        diag_fv[k] = J_k * ρ_new_k * cv_k + Δt * (Gcp_top + Gcp_bot)
        if k < nz
            offdiag_fv[k] = -Δt * G_top * cp_top
        end
        Gcp_bot = Gcp_top
        sol_fv[k] = T_star_k
    end

    JF_sfc_h =
        sw.has_sfc ?
        @inbounds(Geometry.Jcontravariant3(sfc_col.ρ_flux_h_tot[], ᶠlg_fv[1])) :
        zero(FT)

    @inbounds begin
        jf_w_fv[1] = JF_sfc_h
        for f in 2:nz
            G_f = vertical_face_conductance(ᶠlg_fv[f], ᶠw_h_fv[f])
            cp_f = HasQ ? (cp_fv[f - 1] + cp_fv[f]) / 2 : cp_d
            Δs_l =
                cp_f * (sol_fv[f] - sol_fv[f - 1]) + (ᶜΦ_fv[f] - ᶜΦ_fv[f - 1])
            if HasQ && (!HasNonEquil || sw.blend)
                hlv_f = (hlv_fv[f - 1] + hlv_fv[f]) / 2
                hiv_f = (hiv_fv[f - 1] + hiv_fv[f]) / 2
                Δs_l +=
                    hlv_f * (ql_diff_fv[f] - ql_diff_fv[f - 1]) +
                    hiv_f * (qi_diff_fv[f] - qi_diff_fv[f - 1])
            end
            jf_w_fv[f] = -G_f * Δs_l
        end
        jf_w_fv[nz + 1] = zero(FT)
        for k in 1:nz
            rhs_fv[k] = -Δt * (jf_w_fv[k + 1] - jf_w_fv[k])
        end
    end

    SymTri = LinearAlgebra.SymTridiagonal
    band_matrix_factor!(SymTri, diag_fv, diag_fv, offdiag_fv, nz)
    band_matrix_solve_factored!(
        SymTri, sol_fv, rhs_fv, diag_fv, offdiag_fv, nz,
    )

    @inbounds begin
        for f in 2:nz
            G_f = vertical_face_conductance(ᶠlg_fv[f], ᶠw_h_fv[f])
            cp_f = HasQ ? (cp_fv[f - 1] + cp_fv[f]) / 2 : cp_d
            jf_w_fv[f] -= G_f * cp_f * (sol_fv[f] - sol_fv[f - 1])
        end

        if HasNonEquil && sw.blend
            jf_sl_fv[1] = zero(FT)
            for f in 2:nz
                jf_sl_fv[f] = jf_w_fv[f]
            end
            jf_sl_fv[nz + 1] = zero(FT)
        end

        for k in 1:nz
            ᶜρe_fv[k] -= (Δt / ᶜJ_fv[k]) * (jf_w_fv[k + 1] - jf_w_fv[k])
        end
    end

    return nothing
end

# Blend weight `λ` (`cloud_species_flux_blend`) and equilibrium condensate
# sensitivities `(c_qt, c_sl)` (`equilibrium_condensate_sensitivities`) of the
# blended cloud-species flux of `phase` in one cell. The relaxation time is
# `τ_const` when `use_const_τ`.
@inline function _cloud_species_blend_coefficients(
    thermo_params,
    cmp,
    T,
    ρ_air,
    q_tot,
    q_liq,
    q_ice,
    l_mix,
    tke,
    sgs_moments,
    c_d,
    τ_const,
    use_const_τ::Bool,
    phase,
)
    τ_μ = if use_const_τ
        τ_const
    else
        cloud_species_relaxation_time(
            cmp, thermo_params, T, ρ_air, q_tot, q_liq, q_ice, phase,
        )
    end
    λ = cloud_species_flux_blend(l_mix, tke, c_d, τ_μ)
    c_qt, c_sl = equilibrium_condensate_sensitivities(
        thermo_params,
        T,
        ρ_air,
        q_tot,
        q_liq,
        q_ice,
        sgs_moments.sigma_S,
        sgs_moments.λ_eq,
        phase,
    )
    return (λ, c_qt, c_sl)
end

# Equilibrium part `λ (c_qt F_qt + c_sl F_sl)` of the blended cloud-species face
# flux `jf_fv`, from the face means of the cell coefficients `λ_fv`, `cqt_fv`,
# `csl_fv` and the face fluxes `F_qt_fv`, `F_sl_fv` of total water and
# liquid-ice static energy. The boundary fluxes are zero, and the interior
# fluxes are donor-limited so that they remove at most the mass `ρχ_fv` of each
# cell in `Δt`.
@inline function _blended_cloud_species_face_flux!(
    jf_fv,
    λ_fv,
    cqt_fv,
    csl_fv,
    F_qt_fv,
    F_sl_fv,
    ρχ_fv,
    ᶜJ_fv,
    Δt,
    nz::Int,
)
    FT = typeof(Δt)
    @inbounds begin
        jf_fv[1] = zero(FT)
        for f in 2:nz
            λ_f = (λ_fv[f - 1] + λ_fv[f]) / 2
            c_qt_f = (cqt_fv[f - 1] + cqt_fv[f]) / 2
            c_sl_f = (csl_fv[f - 1] + csl_fv[f]) / 2
            jf_fv[f] = λ_f * (c_qt_f * F_qt_fv[f] + c_sl_f * F_sl_fv[f])
        end
        jf_fv[nz + 1] = zero(FT)
    end
    donor_limit_face_flux!(jf_fv, ρχ_fv, ᶜJ_fv, Δt, nz)
    return nothing
end

# Advance one cloud phase `ᶜρχ_fv` through the blended diffusion step given its
# pre-computed blend weights `λ_fv` and explicit equilibrium face flux
# `jf_cg_fv` (zero at boundaries, donor-limited in place).
@inline function _solve_blended_cloud_species!(
    ᶜρχ_fv,
    ᶜρ_fv,
    ᶜJ_fv,
    ᶠlg_fv,
    ᶠw_h_fv,
    λ_fv,
    jf_cg_fv,
    diag_fv,
    offdiag_fv,
    rhs_fv,
    sol_fv,
    Δt::FT,
    nz::Int,
) where {FT}
    ε = eps(FT)
    donor_limit_face_flux!(jf_cg_fv, ᶜρχ_fv, ᶜJ_fv, Δt, nz)

    # The matrix is symmetric: the conductance of the top face of cell `k` is
    # that of the bottom face of cell `k + 1`.
    G_bot = zero(FT)
    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        ρ_k = ᶜρ_fv[k]
        G_top = if k < nz
            λ_top = (λ_fv[k] + λ_fv[k + 1]) / 2
            (one(FT) - λ_top) *
            vertical_face_conductance(ᶠlg_fv[k + 1], ᶠw_h_fv[k + 1])
        else
            zero(FT)
        end
        diag_fv[k] = J_k * ρ_k + Δt * (G_top + G_bot)
        if k < nz
            offdiag_fv[k] = -Δt * G_top
        end
        G_bot = G_top
        rhs_fv[k] = ᶜρχ_fv[k] / max(ρ_k, ε)
    end

    @inbounds for f in 2:nz
        λ_f = (λ_fv[f - 1] + λ_fv[f]) / 2
        G_eff_f =
            (one(FT) - λ_f) * vertical_face_conductance(ᶠlg_fv[f], ᶠw_h_fv[f])
        jf_cg_fv[f] -= G_eff_f * (rhs_fv[f] - rhs_fv[f - 1])
    end
    @inbounds for k in 1:nz
        rhs_fv[k] = -Δt * (jf_cg_fv[k + 1] - jf_cg_fv[k])
    end

    SymTri = LinearAlgebra.SymTridiagonal
    band_matrix_factor!(SymTri, diag_fv, diag_fv, offdiag_fv, nz)
    band_matrix_solve_factored!(
        SymTri, sol_fv, rhs_fv, diag_fv, offdiag_fv, nz,
    )

    # Rebuild realized face fluxes `(1 - λ) (-G Δ(χ + δχ)) + jf_cg` and commit
    # the species mass in exact flux-divergence form. The energy flux
    # `F_sl + (h_v + Φ) F_qt` of `EnthalpyTVDiffColumnSweep` is independent of
    # the blend, so `ρe_tot` stays unchanged here.
    @inbounds begin
        for f in 2:nz
            λ_f = (λ_fv[f - 1] + λ_fv[f]) / 2
            G_eff_f =
                (one(FT) - λ_f) * vertical_face_conductance(ᶠlg_fv[f], ᶠw_h_fv[f])
            jf_cg_fv[f] -= G_eff_f * (sol_fv[f] - sol_fv[f - 1])
        end
        for k in 1:nz
            ᶜρχ_fv[k] -= (Δt / ᶜJ_fv[k]) * (jf_cg_fv[k + 1] - jf_cg_fv[k])
        end
    end
    return nothing
end

"""
    BlendedCloudDiffColumnSweep{TP, CMP, FT}

Column sweep of the vertical diffusion of cloud liquid (`ρq_lcl`) and cloud ice
(`ρq_icl`) together with the blended flux of `blended_cloud_species_flux`: both
phases evaluate their blend weights `λ` and equilibrium condensate sensitivities
`(c_qt, c_sl)` from the same pre-diffusion state before either phase mutates,
preserving mixed-phase partition symmetry (`χ_liq + χ_ice == 1`). For each
phase, the weight `1 - λ` diffuses the species down its own gradient by
backward Euler, and the weight `λ` takes the donor-limited flux that the
condensate of a parcel in saturation equilibrium carries, diagnosed from the
total water and liquid-ice static energy fluxes of the preceding moisture and
enthalpy solves.

# Fields

  - `thermo_params`: thermodynamics parameter set
  - `cmp`: 1-moment cloud formation parameters
  - `c_d`: TKE dissipation coefficient, for the eddy turnover time
  - `τ_const_liq`: constant liquid phase relaxation time [s], used when
    `use_const_τ`
  - `τ_const_ice`: constant ice phase relaxation time [s], used when
    `use_const_τ`
  - `Δt`: (sub)step [s]
  - `use_const_τ`: the blend uses `τ_const_liq` and `τ_const_ice`
"""
struct BlendedCloudDiffColumnSweep{TP, CMP, FT} <: ColumnSweep
    thermo_params::TP
    cmp::CMP
    c_d::FT
    τ_const_liq::FT
    τ_const_ice::FT
    Δt::FT
    use_const_τ::Bool
end

@inline function (sw::BlendedCloudDiffColumnSweep)(
    Yc_col,
    geom_col,
    pre_col,
    weights_col,
    scratch_col,
)
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    ε = eps(FT)

    ᶜρ_fv = Yc_col.ρ
    ᶜρtke_fv = Yc_col.ρtke
    ᶜρqt_fv = Yc_col.ρq_tot
    ᶜρql_fv = Yc_col.ρq_lcl
    ᶜρqi_fv = Yc_col.ρq_icl

    ᶜJ_fv = geom_col.ᶜJ
    ᶠlg_fv = geom_col.ᶠlg
    ᶜT_fv = pre_col.ᶜT
    ᶜp_fv = pre_col.ᶜp
    ᶜl_mix_fv = pre_col.ᶜl_mix
    ᶜmom_fv = pre_col.ᶜsgs_moments
    ᶠw_h_fv = weights_col.ᶠw_h

    diag_fv = column_buffer(FT, ᶜρ_fv)
    offdiag_fv = column_buffer(FT, ᶜρ_fv)
    rhs_fv = column_buffer(FT, ᶜρ_fv)
    sol_fv = column_buffer(FT, ᶜρ_fv)
    λ_l_fv = column_buffer(FT, ᶜρ_fv)
    λ_i_fv = column_buffer(FT, ᶜρ_fv)
    jf_qt_fv = scratch_col.jf_qt
    jf_sl_fv = scratch_col.jf_sl
    jf_cg_l_fv = face_buffer(FT, ᶜρ_fv)
    jf_cg_i_fv = face_buffer(FT, ᶜρ_fv)

    nz = column_length(Yc_col.ρ)

    # Evaluate both phases' blend weights and equilibrium face fluxes from the
    # same pre-diffusion state before mutating either `ρq_lcl` or `ρq_icl`.
    λ_l_prev = zero(FT)
    cqt_l_prev = zero(FT)
    csl_l_prev = zero(FT)
    λ_i_prev = zero(FT)
    cqt_i_prev = zero(FT)
    csl_i_prev = zero(FT)
    @inbounds begin
        jf_cg_l_fv[1] = zero(FT)
        jf_cg_i_fv[1] = zero(FT)
        for k in 1:nz
            ρ_k = ᶜρ_fv[k]
            inv_ρ = inv(max(ρ_k, ε))
            qt_k = max(zero(FT), ᶜρqt_fv[k] * inv_ρ)
            ql_k = max(zero(FT), ᶜρql_fv[k] * inv_ρ)
            qi_k = max(zero(FT), ᶜρqi_fv[k] * inv_ρ)
            T_k = ᶜT_fv[k]
            p_k = ᶜp_fv[k]
            ρ_air = TD.air_density(sw.thermo_params, T_k, p_k, qt_k, ql_k, qi_k)
            tke_k = max(zero(FT), ᶜρtke_fv[k] * inv_ρ)
            l_mix_k = ᶜl_mix_fv[k]
            mom_k = ᶜmom_fv[k]
            λ_l_k, cqt_l_k, csl_l_k = _cloud_species_blend_coefficients(
                sw.thermo_params,
                sw.cmp,
                T_k,
                ρ_air,
                qt_k,
                ql_k,
                qi_k,
                l_mix_k,
                tke_k,
                mom_k,
                sw.c_d,
                sw.τ_const_liq,
                sw.use_const_τ,
                TD.Liquid(),
            )
            λ_i_k, cqt_i_k, csl_i_k = _cloud_species_blend_coefficients(
                sw.thermo_params,
                sw.cmp,
                T_k,
                ρ_air,
                qt_k,
                ql_k,
                qi_k,
                l_mix_k,
                tke_k,
                mom_k,
                sw.c_d,
                sw.τ_const_ice,
                sw.use_const_τ,
                TD.Ice(),
            )
            λ_l_fv[k] = λ_l_k
            λ_i_fv[k] = λ_i_k
            if k > 1
                jf_qt_f = jf_qt_fv[k]
                jf_sl_f = jf_sl_fv[k]
                jf_cg_l_fv[k] =
                    ((λ_l_prev + λ_l_k) / 2) * (
                        ((cqt_l_prev + cqt_l_k) / 2) * jf_qt_f +
                        ((csl_l_prev + csl_l_k) / 2) * jf_sl_f
                    )
                jf_cg_i_fv[k] =
                    ((λ_i_prev + λ_i_k) / 2) * (
                        ((cqt_i_prev + cqt_i_k) / 2) * jf_qt_f +
                        ((csl_i_prev + csl_i_k) / 2) * jf_sl_f
                    )
            end
            λ_l_prev = λ_l_k
            cqt_l_prev = cqt_l_k
            csl_l_prev = csl_l_k
            λ_i_prev = λ_i_k
            cqt_i_prev = cqt_i_k
            csl_i_prev = csl_i_k
        end
        jf_cg_l_fv[nz + 1] = zero(FT)
        jf_cg_i_fv[nz + 1] = zero(FT)
    end

    _solve_blended_cloud_species!(
        ᶜρql_fv,
        ᶜρ_fv,
        ᶜJ_fv,
        ᶠlg_fv,
        ᶠw_h_fv,
        λ_l_fv,
        jf_cg_l_fv,
        diag_fv,
        offdiag_fv,
        rhs_fv,
        sol_fv,
        Δt,
        nz,
    )
    _solve_blended_cloud_species!(
        ᶜρqi_fv,
        ᶜρ_fv,
        ᶜJ_fv,
        ᶠlg_fv,
        ᶠw_h_fv,
        λ_i_fv,
        jf_cg_i_fv,
        diag_fv,
        offdiag_fv,
        rhs_fv,
        sol_fv,
        Δt,
        nz,
    )
    return nothing
end

# Apply vertical diffusion to each entry in `diffused_water_species(Precipitation)`
# that `Y` has, batched with the passive grid-scale tracers (`passive_gs_tracer_names`).
function _diffuse_water_species!(
    Y,
    p,
    ::Val{Precipitation},
    blend::Bool,
    thermo_params,
    Δt_FT,
    geom,
    weights,
    jf_ql_tot,
    jf_qi_tot,
) where {Precipitation}
    FT = typeof(Δt_FT)
    species = diffused_water_species(Precipitation)
    present =
        unrolled_filter(((_, ρχ_name),) -> MatrixFields.has_field(Y.c, ρχ_name), species)
    get_ρχ = ((_, ρχ_name),) -> MatrixFields.get_field(Y.c, ρχ_name)
    passive_ρχs = unrolled_map(
        ρχ_name -> MatrixFields.get_field(Y.c, ρχ_name),
        passive_gs_tracer_names(Y),
    )
    if blend
        cmp = CAP.microphysics_1m_params(p.params)
        c_d = tke_dissipation_coefficient(CAP.turbconv_params(p.params))
        use_const_τ = CAP.sgs_cloud_species_constant_timescales(p.params) > 0
        blend_pre = (;
            p.precomputed.ᶜT,
            p.precomputed.ᶜp,
            p.precomputed.ᶜl_mix,
            p.precomputed.ᶜsgs_moments,
        )
        blend_scratch = (;
            jf_qt = p.scratch.ᶠtemp_UVW.components.data.:1,
            jf_sl = p.scratch.ᶠtemp_UVWxUVW.components.data.:1,
        )
        # The cloud species take the blended flux; the other water species and
        # passive tracers diffuse down their own gradients and share one
        # factored matrix.
        is_cloud = ((χ_name, _),) -> !isnothing(cloud_species_phase(χ_name))
        self_ρχs =
            (unrolled_map(get_ρχ, unrolled_filter(!is_cloud, present))..., passive_ρχs...)
        if !isempty(self_ρχs)
            ColumnSolvers.implicit_vertical_diffusion!(
                self_ρχs, Y.c.ρ, weights.ᶠw_h, Δt_FT,
            )
        end
        if MatrixFields.has_field(Y.c, @name(ρq_lcl)) &&
           MatrixFields.has_field(Y.c, @name(ρq_icl))
            sw_blend = BlendedCloudDiffColumnSweep{
                typeof(thermo_params),
                typeof(cmp),
                FT,
            }(
                thermo_params,
                cmp,
                c_d,
                CAP.condensation_evaporation_timescale(p.params),
                CAP.sublimation_deposition_timescale(p.params),
                Δt_FT,
                use_const_τ,
            )
            foreach_column_sweep(
                sw_blend,
                Y.c,
                geom,
                blend_pre,
                weights,
                blend_scratch,
            )
        end
    else
        # The water species and passive tracers diffuse down their own
        # gradients with the same weights and zero-flux boundaries in one
        # batched solve. The realized face fluxes of the liquid species add to
        # `jf_ql_tot` and those of the ice species to `jf_qi_tot`, the total
        # liquid and ice fluxes that the enthalpy solve reads.
        water_fluxes = unrolled_map(present) do (χ_name, _)
            if χ_name == @name(q_lcl) || χ_name == @name(q_rai)
                jf_ql_tot
            elseif χ_name == @name(q_icl) || χ_name == @name(q_sno)
                jf_qi_tot
            else
                nothing
            end
        end
        all_ρχs = (unrolled_map(get_ρχ, present)..., passive_ρχs...)
        face_flux = (water_fluxes..., unrolled_map(Returns(nothing), passive_ρχs)...)
        ColumnSolvers.implicit_vertical_diffusion!(
            all_ρχs,
            Y.c.ρ,
            weights.ᶠw_h,
            Δt_FT;
            face_flux,
        )
    end
    return nothing
end

"""
    step_vertical_diffusion_and_surface!(Y, p, t, Δt)

Implicit column-local vertical diffusion of momentum, moisture, enthalpy,
suspended cloud species, and passive tracers, with surface boundary conditions.
Handles `VerticalDiffusion`, `DecayWithHeightDiffusion`, vertical
`SmagorinskyLilly`, `EDOnlyEDMFX`, and surface-only flux configurations when
no diffusion closure is active. Skips `PrognosticEDMFX`.
"""
function step_vertical_diffusion_and_surface!(Y, p, t, Δt)
    (; turbconv_model, vertical_diffusion, smagorinsky_lilly) = p.atmos
    turbconv_model isa PrognosticEDMFX && return nothing

    has_edonly =
        turbconv_model isa EDOnlyEDMFX && p.atmos.edmfx_model.sgs_diffusive_flux
    has_vdiff =
        vertical_diffusion isa Union{VerticalDiffusion, DecayWithHeightDiffusion}
    has_smag =
        smagorinsky_lilly isa SmagorinskyLilly &&
        is_smagorinsky_vertical(smagorinsky_lilly)
    has_diff = has_edonly || has_vdiff || has_smag
    has_sfc = !p.atmos.disable_surface_flux_tendency
    (has_diff || has_sfc) || return nothing

    FT = Spaces.undertype(axes(Y.c))
    ε_FT = eps(FT)
    Δt_FT = FT(Δt)
    Δt_FT <= zero(FT) && return nothing

    ᶠw_h = p.scratch.ᶠtemp_scalar
    ᶠw_u = p.scratch.ᶠtemp_scalar_2
    fill!(ᶠw_h, zero(FT))
    fill!(ᶠw_u, zero(FT))
    precipitation = false

    if has_edonly
        @. ᶠw_h += ᶠinterp(Y.c.ρ) * p.precomputed.ᶠK_h
        @. ᶠw_u += ᶠinterp(Y.c.ρ) * p.precomputed.ᶠK_u
    elseif has_vdiff
        ᶜK_h = p.scratch.ᶜtemp_scalar
        if vertical_diffusion isa DecayWithHeightDiffusion
            ᶜK_h .= ᶜcompute_eddy_diffusivity_coefficient(
                Y.c.ρ, vertical_diffusion,
            )
        else
            ᶜK_h .= ᶜcompute_eddy_diffusivity_coefficient(
                Y.c.uₕ, p.precomputed.ᶜp, vertical_diffusion,
            )
        end
        @. ᶠw_h += ᶠinterp(Y.c.ρ) / ᶠinterp(1 / max(ᶜK_h, ε_FT))
        if !disable_momentum_vertical_diffusion(vertical_diffusion)
            @. ᶠw_u += ᶠw_h
        end
    end

    if has_smag
        ᶜνₜ_v = p.precomputed.ᶜνₜ_v
        Pr_t = CAP.Prandtl_number_0(CAP.turbconv_params(p.params))
        @. ᶠw_u += ᶠinterp(Y.c.ρ) * ᶠinterp(ᶜνₜ_v)
        @. ᶠw_h += ᶠinterp(Y.c.ρ) * ᶠinterp(ᶜνₜ_v) / Pr_t
        precipitation = true
    end

    is_standalone = p.atmos.surface.flux_scheme !== nothing
    is_prescribed_sfc = _is_prescribed_sfc_flux(p.atmos.surface.flux_scheme)
    sfc_conditions = p.precomputed.sfc_conditions

    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠlg = Fields.local_geometry_field(Y.f)
    weights = (; ᶠw_h, ᶠw_u)

    # Momentum diffusion (column-local tridiagonal + Robin/Neumann BC).
    # The vertical Smagorinsky-Lilly stress also diffuses `w` on faces, and it
    # acts on momentum also when the vertical diffusion model diffuses scalars
    # only.
    if !p.atmos.advection_test &&
       (has_smag || !disable_momentum_vertical_diffusion(vertical_diffusion))
        ᶜlg = Fields.local_geometry_field(Y.c)
        mom_geom = (; ᶜlg, ᶠlg)
        if has_smag
            ᶜw_w = p.scratch.ᶜtemp_scalar_2
            @. ᶜw_w = Y.c.ρ * p.precomputed.ᶜνₜ_v
            mom_weights = (; ᶠw_u, ᶜw_w)
        else
            mom_weights = (; ᶠw_u)
        end
        # The surface stress acts only where momentum vertical diffusion is on;
        # the Smagorinsky-Lilly stress alone has a zero-flux bottom boundary.
        has_sfc_mom =
            has_sfc && !disable_momentum_vertical_diffusion(vertical_diffusion)
        sw_mom = MomentumVDiffColumnSweep{has_smag, FT}(
            Δt_FT, has_sfc_mom, is_standalone,
        )
        foreach_column_sweep(
            sw_mom,
            Y.c,
            Y.f,
            mom_geom,
            mom_weights,
            sfc_conditions,
        )
        p.precomputed.ᶜK .= compute_kinetic(Y.c.uₕ, Y.f.u₃)
    end

    # Moisture and enthalpy sequential solve.
    thermo_params = CAP.thermodynamics_params(p.params)
    has_q_tot = MatrixFields.has_field(Y.c, @name(ρq_tot))
    has_nonequil =
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics &&
        MatrixFields.has_field(Y.c, @name(ρq_lcl))
    blend = has_diff && blended_cloud_species_flux(Y, p)

    scal_geom = (; ᶜJ, ᶠlg, p.core.ᶜΦ, p.precomputed.ᶜK)
    jf_qt = p.scratch.ᶠtemp_UVW.components.data.:1
    uv_c = p.scratch.ᶜtemp_UVWxUVW
    scal_scratch = (;
        jf_qt,
        uv_c,
        uv_f = p.scratch.ᶠtemp_UVWxUVW,
    )
    if has_q_tot
        _diffuse_moisture_and_prep_thermo!(
            Y,
            p,
            has_nonequil,
            precipitation,
            has_sfc,
            is_standalone,
            is_prescribed_sfc,
            thermo_params,
            Δt_FT,
            ᶜJ,
            ᶠlg,
            ᶠw_h,
            jf_qt,
            uv_c,
            sfc_conditions,
        )
    end

    water_geom = (; ᶜJ, ᶠlg)
    jf_ql_tot = p.scratch.ᶠtemp_UVWxUVW.components.data.:2
    jf_qi_tot = p.scratch.ᶠtemp_UVWxUVW.components.data.:3
    if has_nonequil
        fill!(jf_ql_tot, zero(FT))
        fill!(jf_qi_tot, zero(FT))
    end
    # Without the blend, the water species and passive tracers diffuse before
    # the enthalpy solve so that the condensate fluxes enter jf_ql_tot/jf_qi_tot.
    if has_diff && has_q_tot && has_nonequil && !blend
        if precipitation
            _diffuse_water_species!(
                Y,
                p,
                Val(true),
                false,
                thermo_params,
                Δt_FT,
                water_geom,
                weights,
                jf_ql_tot,
                jf_qi_tot,
            )
        else
            _diffuse_water_species!(
                Y,
                p,
                Val(false),
                false,
                thermo_params,
                Δt_FT,
                water_geom,
                weights,
                jf_ql_tot,
                jf_qi_tot,
            )
        end
    end

    sw_h = EnthalpyTVDiffColumnSweep{has_q_tot, has_nonequil, typeof(thermo_params), FT}(
        thermo_params, Δt_FT, has_sfc, blend,
    )
    foreach_column_sweep(
        sw_h,
        Y.c,
        scal_geom,
        weights,
        scal_scratch,
        sfc_conditions,
    )

    # The blended cloud-species flux uses the face fluxes `F_qt` and `F_sl` of
    # the moisture and enthalpy solves.
    if has_diff && has_q_tot && has_nonequil && blend
        if precipitation
            _diffuse_water_species!(
                Y,
                p,
                Val(true),
                true,
                thermo_params,
                Δt_FT,
                water_geom,
                weights,
                jf_ql_tot,
                jf_qi_tot,
            )
        else
            _diffuse_water_species!(
                Y,
                p,
                Val(false),
                true,
                thermo_params,
                Δt_FT,
                water_geom,
                weights,
                jf_ql_tot,
                jf_qi_tot,
            )
        end
    elseif has_diff && !(has_q_tot && has_nonequil)
        passive_names = passive_gs_tracer_names(Y)
        if !isempty(passive_names)
            ρχs = unrolled_map(
                ρχ_name -> MatrixFields.get_field(Y.c, ρχ_name),
                passive_names,
            )
            ColumnSolvers.implicit_vertical_diffusion!(ρχs, Y.c.ρ, ᶠw_h, Δt_FT)
        end
    end

    return nothing
end

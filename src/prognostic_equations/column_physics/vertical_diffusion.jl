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

    ᶜρ_fv = Fields.field_values(Yc_col.ρ)
    ᶜuₕ_fv = Fields.field_values(Yc_col.uₕ)
    ᶠu₃_fv = Fields.field_values(Yf_col.u₃)
    ᶜlg_fv = Fields.field_values(geom_col.ᶜlg)
    ᶜJ_fv = Fields.field_values(geom_col.ᶜlg.J)
    ᶠlg_fv = Fields.field_values(geom_col.ᶠlg)
    ᶠw_u_fv = Fields.field_values(weights_col.ᶠw_u)

    diag_fv = _col_local_buf(FT, ᶜρ_fv)
    offdiag_fv = _col_local_buf(FT, ᶜρ_fv)
    rhs1_fv = _col_local_buf(FT, ᶜρ_fv)
    rhs2_fv = _col_local_buf(FT, ᶜρ_fv)

    nz = Spaces.nlevels(axes(Yc_col.ρ))

    assemble_diffusion_matrix!(
        diag_fv, offdiag_fv, ᶜJ_fv, ᶜρ_fv, ᶠlg_fv, ᶠw_u_fv, Δt, nz,
    )
    @inbounds for k in 1:nz
        Jρ_k = ᶜJ_fv[k] * ᶜρ_fv[k]
        uv_k = _cell_physical_uv(ᶜuₕ_fv, ᶠu₃_fv, ᶜlg_fv, k)
        rhs1_fv[k] = Jρ_k * uv_k.components.data[1]
        rhs2_fv[k] = Jρ_k * uv_k.components.data[2]
    end

    γ_drag = zero(FT)
    f_rem_1 = zero(FT)
    f_rem_2 = zero(FT)
    @inbounds if sw.has_sfc
        sfc_factor = surface_c3_flux_factor(ᶠlg_fv[1])
        # Physical components of the horizontal stress in cell 1.
        τ_old = Fields.field_values(sfc_col.ρ_flux_uₕ)[]
        f_old = Geometry.UVVector(
            C12(τ_old.components.data[1], τ_old.components.data[2]),
            ᶜlg_fv[1],
        )
        f_rem_1 = f_old.components.data[1]
        f_rem_2 = f_old.components.data[2]
        if sw.is_standalone
            uv_1 = _cell_physical_uv(ᶜuₕ_fv, ᶠu₃_fv, ᶜlg_fv, 1)
            u1_old = uv_1.components.data[1]
            u2_old = uv_1.components.data[2]
            u_sq = u1_old * u1_old + u2_old * u2_old
            dot_fu = f_rem_1 * u1_old + f_rem_2 * u2_old
            if u_sq > ε && dot_fu < zero(FT)
                # Implicit Robin drag linearization:
                # `f_new = f_rem - γ * u_new[1]`.
                γ_drag = -dot_fu / u_sq
                f_rem_1 += γ_drag * u1_old
                f_rem_2 += γ_drag * u2_old
                diag_fv[1] += Δt * sfc_factor * γ_drag
            end
        end
        rhs1_fv[1] += Δt * sfc_factor * f_rem_1
        rhs2_fv[1] += Δt * sfc_factor * f_rem_2
    end

    tridiag_factor!(diag_fv, diag_fv, offdiag_fv, offdiag_fv, nz)
    tridiag_solve!(rhs1_fv, rhs1_fv, diag_fv, offdiag_fv, offdiag_fv, nz)
    tridiag_solve!(rhs2_fv, rhs2_fv, diag_fv, offdiag_fv, offdiag_fv, nz)

    if sw.has_sfc && sw.is_standalone && γ_drag > zero(FT)
        @inbounds begin
            τ_old = Fields.field_values(sfc_col.ρ_flux_uₕ)[]
            f_new = C12(
                Geometry.UVVector(
                    f_rem_1 - γ_drag * rhs1_fv[1],
                    f_rem_2 - γ_drag * rhs2_fv[1],
                ),
                ᶜlg_fv[1],
            )
            Fields.field_values(sfc_col.ρ_flux_uₕ)[] = typeof(τ_old)(
                SA.SMatrix{1, 2, FT, 2}(
                    f_new.components.data[1],
                    f_new.components.data[2],
                ),
                axes(τ_old),
            )
        end
    end

    @inbounds for k in 1:nz
        uv_k = _cell_physical_uv(ᶜuₕ_fv, ᶠu₃_fv, ᶜlg_fv, k)
        Δuv = Geometry.UVVector(
            rhs1_fv[k] - uv_k.components.data[1],
            rhs2_fv[k] - uv_k.components.data[2],
        )
        ᶜuₕ_fv[k] = ᶜuₕ_fv[k] + C12(Δuv, ᶜlg_fv[k])
    end

    if DiffuseU₃ && nz > 1
        # Unknowns are `w` on the interior faces `f = j + 1`, `j = 1:(nz - 1)`;
        # the flux `2ρνₜ g³³ ∂w/∂ξ³` lives at centers, as in `ᶠdiffdivᵥ_u₃`.
        ᶜw_w_fv = Fields.field_values(weights_col.ᶜw_w)
        nf = nz - 1
        @inbounds begin
            w_bot = _face_physical_w(ᶠu₃_fv[1], ᶠlg_fv[1])
            w_top = _face_physical_w(ᶠu₃_fv[nz + 1], ᶠlg_fv[nz + 1])
            G_bot_w = face_conductance(ᶜlg_fv[1], 2 * ᶜw_w_fv[1])
            for j in 1:nf
                f = j + 1
                G_top_w = face_conductance(ᶜlg_fv[f], 2 * ᶜw_w_fv[f])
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
            tridiag_factor!(diag_fv, diag_fv, offdiag_fv, offdiag_fv, nf)
            tridiag_solve!(rhs1_fv, rhs1_fv, diag_fv, offdiag_fv, offdiag_fv, nf)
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

"""
    QtEffVDiffColumnSweep{HasQ, HasNonEquil, TP, FT}

Column sweep of the backward-Euler vertical diffusion of total water with the
face weights `weights_col.ᶠw_h` and the surface moisture flux. It diagnoses
the pre-step temperature and condensate partition, whose heat capacity and
latent enthalpies `EnthalpyTVDiffColumnSweep` reads from the scratch fields,
solves for the diffused specific humidity (without rain and snow unless
`precipitation`), and updates `ρq_tot` and `ρ` in flux-divergence form, so
the dry-air mass of each cell stays fixed. The face fluxes stay in
`scratch_col.jf_qt`. `HasQ` and `HasNonEquil` state whether the state has
`ρq_tot` and the cloud and precipitation species.

# Fields

  - `thermo_params`: thermodynamics parameter set
  - `Δt`: (sub)step [s]
  - `has_sfc`: the surface moisture flux enters the lowest cell
  - `precipitation`: rain and snow diffuse with the total water
  - `is_standalone`: cap downward standalone surface moisture flux against
    cell-1 effective water and write the adjusted fluxes back to `sfc_col`
  - `is_prescribed_sfc`: prescribed surface fluxes use `LH_v0` for the
    enthalpy adjustment; computed bulk fluxes use `enthalpy_vapor(T_sfc) + Φ_sfc`
"""
struct QtEffVDiffColumnSweep{HasQ, HasNonEquil, TP, FT} <: ColumnSweep
    thermo_params::TP
    Δt::FT
    has_sfc::Bool
    precipitation::Bool
    is_standalone::Bool
    is_prescribed_sfc::Bool
end

@inline function (sw::QtEffVDiffColumnSweep{HasQ, HasNonEquil})(
    Yc_col,
    geom_col,
    weights_col,
    scratch_col,
    sfc_col,
) where {HasQ, HasNonEquil}
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    tps = sw.thermo_params
    ε = eps(FT)

    ᶜρ_fv = Fields.field_values(Yc_col.ρ)
    ᶜρe_fv = Fields.field_values(Yc_col.ρe_tot)
    ᶜK_fv = Fields.field_values(geom_col.ᶜK)
    ᶜJ_fv = Fields.field_values(geom_col.ᶜJ)
    ᶠlg_fv = Fields.field_values(geom_col.ᶠlg)
    ᶜΦ_fv = Fields.field_values(geom_col.ᶜΦ)
    ᶠw_h_fv = Fields.field_values(weights_col.ᶠw_h)

    diag_fv = _col_local_buf(FT, ᶜρ_fv)
    offdiag_fv = _col_local_buf(FT, ᶜρ_fv)
    rhs_fv = _col_local_buf(FT, ᶜρ_fv)
    qt_new_fv = _col_local_buf(FT, ᶜρ_fv)
    jf_qt_fv = Fields.field_values(scratch_col.jf_qt)
    uv_c = scratch_col.uv_c.components.data
    cp_fv = Fields.field_values(uv_c.:1)
    hvp_fv = Fields.field_values(uv_c.:2)
    hlv_fv = Fields.field_values(uv_c.:3)
    hiv_fv = Fields.field_values(uv_c.:4)
    ql_diff_fv = Fields.field_values(uv_c.:5)
    qi_diff_fv = Fields.field_values(uv_c.:6)

    nz = Spaces.nlevels(axes(Yc_col.ρ))

    # Diagnose pre-step temperature and phase partition before ρq_tot updates.
    @inbounds for k in 1:nz
        ρ_k = ᶜρ_fv[k]
        inv_ρ = inv(max(ρ_k, ε))
        qt_k = HasQ ? Fields.field_values(Yc_col.ρq_tot)[k] * inv_ρ : zero(FT)
        ql_k = HasNonEquil ? Fields.field_values(Yc_col.ρq_lcl)[k] * inv_ρ : zero(FT)
        qi_k = HasNonEquil ? Fields.field_values(Yc_col.ρq_icl)[k] * inv_ρ : zero(FT)
        qr_k = HasNonEquil ? Fields.field_values(Yc_col.ρq_rai)[k] * inv_ρ : zero(FT)
        qs_k = HasNonEquil ? Fields.field_values(Yc_col.ρq_sno)[k] * inv_ρ : zero(FT)
        qt_nn = max(zero(FT), qt_k)
        ql_nn = max(zero(FT), ql_k)
        qi_nn = max(zero(FT), qi_k)
        qr_nn = max(zero(FT), qr_k)
        qs_nn = max(zero(FT), qs_k)
        ts = cell_thermo_state(
            tps,
            Val(HasNonEquil),
            Val(HasQ),
            ρ_k,
            ᶜρe_fv[k],
            ᶜΦ_fv[k],
            ᶜK_fv[k],
            qt_nn,
            ql_nn + qr_nn,
            qi_nn + qs_nn,
        )
        T_k = ts.T

        q_t_diff = if HasQ && HasNonEquil && !sw.precipitation
            max(zero(FT), qt_nn - qr_nn - qs_nn)
        else
            qt_nn
        end
        q_l_diff = if !HasQ
            zero(FT)
        elseif HasNonEquil
            sw.precipitation ? (ql_nn + qr_nn) : ql_nn
        else
            ts.q_liq
        end
        q_i_diff = if !HasQ
            zero(FT)
        elseif HasNonEquil
            sw.precipitation ? (qi_nn + qs_nn) : qi_nn
        else
            ts.q_ice
        end
        ql_diff_fv[k] = q_l_diff
        qi_diff_fv[k] = q_i_diff
        cp_fv[k] =
            HasQ ? TD.cp_m(tps, q_t_diff, q_l_diff, q_i_diff) : TD.Parameters.cp_d(tps)
        hvp_fv[k] = TD.enthalpy_vapor(tps, T_k) + ᶜΦ_fv[k]
        hlv_fv[k] = TD.enthalpy_liquid(tps, T_k) - TD.enthalpy_vapor(tps, T_k)
        hiv_fv[k] = TD.enthalpy_ice(tps, T_k) - TD.enthalpy_vapor(tps, T_k)
    end

    # Solve implicit tridiagonal system for q_tot_eff and update ρq_tot and ρ
    # in flux-divergence form (conserving dry-air mass ρ_d cell-wise).
    if HasQ
        ᶜρqt_fv = Fields.field_values(Yc_col.ρq_tot)
        assemble_diffusion_matrix!(
            diag_fv, offdiag_fv, ᶜJ_fv, ᶜρ_fv, ᶠlg_fv, ᶠw_h_fv, Δt, nz,
        )
        @inbounds for k in 1:nz
            ρq_nd = if HasNonEquil && !sw.precipitation
                Fields.field_values(Yc_col.ρq_rai)[k] +
                Fields.field_values(Yc_col.ρq_sno)[k]
            else
                zero(FT)
            end
            rhs_fv[k] = ᶜJ_fv[k] * (ᶜρqt_fv[k] - ρq_nd)
        end

        JF_sfc_q = zero(FT)
        if sw.has_sfc
            if sw.is_standalone
                JF_sfc_q = _cap_standalone_sfc_moisture_flux!(
                    Fields.field_values(sfc_col.ρ_flux_q_tot),
                    Fields.field_values(sfc_col.ρ_flux_h_tot),
                    Fields.field_values(sfc_col.T_sfc),
                    ᶠlg_fv[1],
                    rhs_fv[1],
                    Δt,
                    tps,
                    sw.is_prescribed_sfc,
                )
            else
                sfc_factor = surface_c3_flux_factor(ᶠlg_fv[1])
                ρ_flux_q = _c3_scalar(Fields.field_values(sfc_col.ρ_flux_q_tot)[])
                JF_sfc_q = sfc_factor * ρ_flux_q
            end
            rhs_fv[1] += Δt * JF_sfc_q
        end

        tridiag_factor!(diag_fv, diag_fv, offdiag_fv, offdiag_fv, nz)
        tridiag_solve!(qt_new_fv, rhs_fv, diag_fv, offdiag_fv, offdiag_fv, nz)

        @inbounds begin
            jf_qt_fv[1] = JF_sfc_q
            for f in 2:nz
                G_f = face_conductance(ᶠlg_fv[f], ᶠw_h_fv[f])
                jf_qt_fv[f] = -G_f * (qt_new_fv[f] - qt_new_fv[f - 1])
            end
            jf_qt_fv[nz + 1] = zero(FT)

            for k in 1:nz
                Δρq_k = -(Δt / ᶜJ_fv[k]) * (jf_qt_fv[k + 1] - jf_qt_fv[k])
                ᶜρqt_fv[k] += Δρq_k
                ᶜρ_fv[k] += Δρq_k
            end
        end
    else
        @inbounds for f in 1:(nz + 1)
            jf_qt_fv[f] = zero(FT)
        end
    end

    return nothing
end

"""
    EnthalpyTVDiffColumnSweep{HasQ, HasNonEquil, TP, FT}

Column sweep of the vertical diffusion of energy that follows
`QtEffVDiffColumnSweep`: it applies the enthalpy flux that the water fluxes
carry, solves the backward-Euler diffusion of dry static energy for the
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
    ε = eps(FT)

    ᶜρ_fv = Fields.field_values(Yc_col.ρ)
    ᶜρe_fv = Fields.field_values(Yc_col.ρe_tot)
    ᶜK_fv = Fields.field_values(geom_col.ᶜK)
    ᶜJ_fv = Fields.field_values(geom_col.ᶜJ)
    ᶠlg_fv = Fields.field_values(geom_col.ᶠlg)
    ᶜΦ_fv = Fields.field_values(geom_col.ᶜΦ)
    ᶠw_h_fv = Fields.field_values(weights_col.ᶠw_h)

    diag_fv = _col_local_buf(FT, ᶜρ_fv)
    upper_fv = _col_local_buf(FT, ᶜρ_fv)
    lower_fv = _col_local_buf(FT, ᶜρ_fv)
    rhs_fv = _col_local_buf(FT, ᶜρ_fv)
    sol_fv = _col_local_buf(FT, ᶜρ_fv)
    jf_qt_fv = Fields.field_values(scratch_col.jf_qt)
    uv_c = scratch_col.uv_c.components.data
    cp_fv = Fields.field_values(uv_c.:1)
    hvp_fv = Fields.field_values(uv_c.:2)
    hlv_fv = Fields.field_values(uv_c.:3)
    hiv_fv = Fields.field_values(uv_c.:4)
    ql_diff_fv = Fields.field_values(uv_c.:5)
    qi_diff_fv = Fields.field_values(uv_c.:6)
    uv_f = scratch_col.uv_f.components.data
    jf_sl_fv = Fields.field_values(uv_f.:1)
    jf_ql_fv = Fields.field_values(uv_f.:2)
    jf_qi_fv = Fields.field_values(uv_f.:3)
    jf_w_fv = _face_local_buf(FT, ᶜρ_fv)

    nz = Spaces.nlevels(axes(Yc_col.ρ))

    # Build unique water-enthalpy face fluxes once per face for bitwise
    # telescoping. Unblended non-equilibrium microphysics uses the realized
    # implicit condensate face fluxes jf_ql/jf_qi. Equilibrium microphysics and
    # the blended cloud-species flux use the gradients of ql_diff/qi_diff, so
    # that the energy flux is `F_sl + (h_v + Φ) F_qt` for every blend weight:
    # a parcel conserves `(s_l, q_t)` in transit whatever its condensate does.
    @inbounds begin
        jf_w_fv[1] = zero(FT)
        for f in 2:nz
            if HasQ
                hvp_f = (hvp_fv[f - 1] + hvp_fv[f]) / 2
                hlv_f = (hlv_fv[f - 1] + hlv_fv[f]) / 2
                hiv_f = (hiv_fv[f - 1] + hiv_fv[f]) / 2
                jf_cond = if HasNonEquil && !sw.blend
                    hlv_f * jf_ql_fv[f] + hiv_f * jf_qi_fv[f]
                else
                    G_f = face_conductance(ᶠlg_fv[f], ᶠw_h_fv[f])
                    -G_f * (
                        hlv_f * (ql_diff_fv[f] - ql_diff_fv[f - 1]) +
                        hiv_f * (qi_diff_fv[f] - qi_diff_fv[f - 1])
                    )
                end
                jf_w_fv[f] = hvp_f * jf_qt_fv[f] + jf_cond
            else
                jf_w_fv[f] = zero(FT)
            end
        end
        jf_w_fv[nz + 1] = zero(FT)
    end

    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        ρ_new_k = ᶜρ_fv[k]
        inv_ρ_new = inv(max(ρ_new_k, ε))
        qt_new_nn =
            HasQ ? max(zero(FT), Fields.field_values(Yc_col.ρq_tot)[k] * inv_ρ_new) :
            zero(FT)
        ql_k = HasNonEquil ? Fields.field_values(Yc_col.ρq_lcl)[k] * inv_ρ_new : zero(FT)
        qi_k = HasNonEquil ? Fields.field_values(Yc_col.ρq_icl)[k] * inv_ρ_new : zero(FT)
        qr_k = HasNonEquil ? Fields.field_values(Yc_col.ρq_rai)[k] * inv_ρ_new : zero(FT)
        qs_k = HasNonEquil ? Fields.field_values(Yc_col.ρq_sno)[k] * inv_ρ_new : zero(FT)

        ρe_mid_k = ᶜρe_fv[k] - (Δt / J_k) * (jf_w_fv[k + 1] - jf_w_fv[k])
        ᶜρe_fv[k] = ρe_mid_k

        # Temperature and heat capacity at the phase partition whose
        # gradients set the condensate enthalpy flux above. With equilibrium
        # microphysics, that is the pre-step saturation-adjusted condensate
        # in `ql_diff`/`qi_diff`: a saturation adjustment of `ρe_mid` would
        # absorb the energy that flux moved into phase change, and the
        # temperature solve could not balance it. Holding the condensate
        # fixed keeps a layer well mixed in `(s_l, q_t)` a fixed point and
        # the step stable for every diffusion number.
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

        G_top = k < nz ? face_conductance(ᶠlg_fv[k + 1], ᶠw_h_fv[k + 1]) : zero(FT)
        G_bot = k > 1 ? face_conductance(ᶠlg_fv[k], ᶠw_h_fv[k]) : zero(FT)
        cp_top = k < nz ? (cp_fv[k] + cp_fv[k + 1]) / 2 : zero(FT)
        cp_bot = k > 1 ? (cp_fv[k - 1] + cp_fv[k]) / 2 : zero(FT)

        diag_fv[k] = J_k * ρ_new_k * cv_k + Δt * (G_top * cp_top + G_bot * cp_bot)
        if k < nz
            upper_fv[k] = -Δt * G_top * cp_top
        end
        if k > 1
            lower_fv[k - 1] = -Δt * G_bot * cp_bot
        end
        ΔΦ_top = k < nz ? (ᶜΦ_fv[k + 1] - ᶜΦ_fv[k]) : zero(FT)
        ΔΦ_bot = k > 1 ? (ᶜΦ_fv[k] - ᶜΦ_fv[k - 1]) : zero(FT)
        rhs_fv[k] =
            J_k * ρ_new_k * cv_k * T_star_k +
            Δt * (G_top * ΔΦ_top - G_bot * ΔΦ_bot)
    end

    JF_sfc_h = zero(FT)
    if sw.has_sfc
        sfc_factor = surface_c3_flux_factor(ᶠlg_fv[1])
        ρ_flux_h = _c3_scalar(Fields.field_values(sfc_col.ρ_flux_h_tot)[])
        JF_sfc_h = sfc_factor * ρ_flux_h
        rhs_fv[1] += Δt * JF_sfc_h
    end

    tridiag_factor!(diag_fv, diag_fv, upper_fv, lower_fv, nz)
    tridiag_solve!(sol_fv, rhs_fv, diag_fv, upper_fv, lower_fv, nz)

    @inbounds begin
        jf_w_fv[1] = JF_sfc_h
        for f in 2:nz
            G_f = face_conductance(ᶠlg_fv[f], ᶠw_h_fv[f])
            cp_f = (cp_fv[f - 1] + cp_fv[f]) / 2
            jf_w_fv[f] =
                -G_f * (cp_f * (sol_fv[f] - sol_fv[f - 1]) + (ᶜΦ_fv[f] - ᶜΦ_fv[f - 1]))
        end
        jf_w_fv[nz + 1] = zero(FT)

        if HasNonEquil && sw.blend
            jf_sl_fv[1] = zero(FT)
            for f in 2:nz
                G_f = face_conductance(ᶠlg_fv[f], ᶠw_h_fv[f])
                jf_sl_fv[f] =
                    jf_w_fv[f] -
                    G_f * (
                        (hlv_fv[f - 1] + hlv_fv[f]) / 2 *
                        (ql_diff_fv[f] - ql_diff_fv[f - 1]) +
                        (hiv_fv[f - 1] + hiv_fv[f]) / 2 *
                        (qi_diff_fv[f] - qi_diff_fv[f - 1])
                    )
            end
            jf_sl_fv[nz + 1] = zero(FT)
        end

        for k in 1:nz
            ᶜρe_fv[k] -= (Δt / ᶜJ_fv[k]) * (jf_w_fv[k + 1] - jf_w_fv[k])
        end
    end

    return nothing
end

"""
    DiffusionFactorColumnSweep{FT}

Column sweep that assembles the backward-Euler matrix of vertical diffusion
with the face weights `weights_col.ᶠw_h` (`assemble_diffusion_matrix!`) and
factors it into `scratch_col.inv_pivot` and `scratch_col.offdiag`, for the
`PassiveScalarVDiffColumnSweep` solves of the scalars that share the matrix.

# Fields

  - `Δt`: (sub)step [s]
"""
struct DiffusionFactorColumnSweep{FT} <: ColumnSweep
    Δt::FT
end

@inline function (sw::DiffusionFactorColumnSweep)(
    Yc_col,
    geom_col,
    weights_col,
    scratch_col,
)
    inv_pivot_fv = Fields.field_values(scratch_col.inv_pivot)
    offdiag_fv = Fields.field_values(scratch_col.offdiag)
    nz = Spaces.nlevels(axes(Yc_col.ρ))
    assemble_diffusion_matrix!(
        inv_pivot_fv,
        offdiag_fv,
        Fields.field_values(geom_col.ᶜJ),
        Fields.field_values(Yc_col.ρ),
        Fields.field_values(geom_col.ᶠlg),
        Fields.field_values(weights_col.ᶠw_h),
        sw.Δt,
        nz,
    )
    tridiag_factor!(inv_pivot_fv, inv_pivot_fv, offdiag_fv, offdiag_fv, nz)
    return nothing
end

"""
    PassiveScalarVDiffColumnSweep{AccumFlux, FT}

Column sweep of the backward-Euler vertical diffusion of one scalar `ρχ` down
its own gradient, with zero-flux boundaries and the matrix that
`DiffusionFactorColumnSweep` factored into `scratch_col`. The update is in
flux-divergence form. With `AccumFlux`, the sweep adds the face fluxes to
`jf_acc_col` (the total liquid or ice flux that the enthalpy solve reads).

# Fields

  - `Δt`: (sub)step [s]
"""
struct PassiveScalarVDiffColumnSweep{AccumFlux, FT} <: ColumnSweep
    Δt::FT
end

@inline (sw::PassiveScalarVDiffColumnSweep{false})(
    ᶜρχ_col,
    geom_col,
    weights_col,
    scratch_col,
) = sw(ᶜρχ_col, geom_col, weights_col, scratch_col, nothing)

@inline function (sw::PassiveScalarVDiffColumnSweep{AccumFlux})(
    ᶜρχ_col,
    geom_col,
    weights_col,
    scratch_col,
    jf_acc_col,
) where {AccumFlux}
    FT = typeof(sw.Δt)
    Δt = sw.Δt

    ᶜρχ_fv = Fields.field_values(ᶜρχ_col)
    ᶜJ_fv = Fields.field_values(geom_col.ᶜJ)
    ᶠlg_fv = Fields.field_values(geom_col.ᶠlg)
    ᶠw_h_fv = Fields.field_values(weights_col.ᶠw_h)

    inv_pivot_fv = Fields.field_values(scratch_col.inv_pivot)
    offdiag_fv = Fields.field_values(scratch_col.offdiag)
    sol_fv = _col_local_buf(FT, ᶜρχ_fv)
    jf_acc_fv = AccumFlux ? Fields.field_values(jf_acc_col) : nothing

    nz = Spaces.nlevels(axes(ᶜρχ_col))

    @inbounds for k in 1:nz
        sol_fv[k] = ᶜJ_fv[k] * ᶜρχ_fv[k]
    end
    tridiag_solve!(sol_fv, sol_fv, inv_pivot_fv, offdiag_fv, offdiag_fv, nz)

    @inbounds for k in 1:nz
        JF_top = if k < nz
            G_top = face_conductance(ᶠlg_fv[k + 1], ᶠw_h_fv[k + 1])
            flux = -G_top * (sol_fv[k + 1] - sol_fv[k])
            if AccumFlux
                jf_acc_fv[k + 1] += flux
            end
            flux
        else
            zero(FT)
        end
        JF_bot = if k > 1
            G_bot = face_conductance(ᶠlg_fv[k], ᶠw_h_fv[k])
            -G_bot * (sol_fv[k] - sol_fv[k - 1])
        else
            zero(FT)
        end
        ᶜρχ_fv[k] -= (Δt / ᶜJ_fv[k]) * (JF_top - JF_bot)
    end
    return nothing
end

"""
    BlendedCloudDiffColumnSweep{IsLiq, TP, CMP, FT}

Column sweep of the vertical diffusion of cloud liquid (`IsLiq`) or cloud ice
with the blended flux of `blended_cloud_species_flux`: the weight `1 - λ`
diffuses the species down its own gradient by backward Euler, and the weight
`λ` (`cloud_species_flux_blend`, from the eddy turnover time and the phase
relaxation time) takes the flux that the condensate of a parcel in saturation
equilibrium carries, diagnosed from the total water and liquid-ice static
energy fluxes of the preceding moisture and enthalpy solves. The explicit
equilibrium part is donor-limited, and the update is in flux-divergence form.

# Fields

  - `thermo_params`: thermodynamics parameter set
  - `cmp`: 1-moment cloud formation parameters
  - `c_d`: TKE dissipation coefficient, for the eddy turnover time
  - `τ_const`: constant phase relaxation time [s], used when `use_const_τ`
  - `Δt`: (sub)step [s]
  - `use_const_τ`: the blend uses `τ_const`
"""
struct BlendedCloudDiffColumnSweep{IsLiq, TP, CMP, FT} <: ColumnSweep
    thermo_params::TP
    cmp::CMP
    c_d::FT
    τ_const::FT
    Δt::FT
    use_const_τ::Bool
end

@inline function (sw::BlendedCloudDiffColumnSweep{IsLiq})(
    ᶜρχ_col,
    Yc_col,
    geom_col,
    pre_col,
    weights_col,
    scratch_col,
) where {IsLiq}
    FT = typeof(sw.Δt)
    Δt = sw.Δt
    ε = eps(FT)
    phase = IsLiq ? TD.Liquid() : TD.Ice()

    ᶜρχ_fv = Fields.field_values(ᶜρχ_col)
    ᶜρ_fv = Fields.field_values(Yc_col.ρ)
    ᶜρtke_fv = Fields.field_values(Yc_col.ρtke)
    ᶜρqt_fv = Fields.field_values(Yc_col.ρq_tot)
    ᶜρql_fv = Fields.field_values(Yc_col.ρq_lcl)
    ᶜρqi_fv = Fields.field_values(Yc_col.ρq_icl)

    ᶜJ_fv = Fields.field_values(geom_col.ᶜJ)
    ᶠlg_fv = Fields.field_values(geom_col.ᶠlg)
    ᶜT_fv = Fields.field_values(pre_col.ᶜT)
    ᶜp_fv = Fields.field_values(pre_col.ᶜp)
    ᶜl_mix_fv = Fields.field_values(pre_col.ᶜl_mix)
    ᶜmom_fv = Fields.field_values(pre_col.ᶜsgs_moments)
    ᶠw_h_fv = Fields.field_values(weights_col.ᶠw_h)

    diag_fv = _col_local_buf(FT, ᶜρ_fv)
    upper_fv = _col_local_buf(FT, ᶜρ_fv)
    lower_fv = _col_local_buf(FT, ᶜρ_fv)
    rhs_fv = _col_local_buf(FT, ᶜρ_fv)
    sol_fv = _col_local_buf(FT, ᶜρ_fv)
    λ_fv = _col_local_buf(FT, ᶜρ_fv)
    cqt_fv = _col_local_buf(FT, ᶜρ_fv)
    csl_fv = _col_local_buf(FT, ᶜρ_fv)
    jf_qt_fv = Fields.field_values(scratch_col.jf_qt)
    jf_sl_fv = Fields.field_values(scratch_col.jf_sl)
    jf_cg_fv = _face_local_buf(FT, ᶜρ_fv)

    nz = Spaces.nlevels(axes(Yc_col.ρ))

    @inbounds for k in 1:nz
        ρ_k = ᶜρ_fv[k]
        inv_ρ = inv(max(ρ_k, ε))
        qt_k = max(zero(FT), ᶜρqt_fv[k] * inv_ρ)
        ql_k = max(zero(FT), ᶜρql_fv[k] * inv_ρ)
        qi_k = max(zero(FT), ᶜρqi_fv[k] * inv_ρ)
        T_k = ᶜT_fv[k]
        p_k = ᶜp_fv[k]
        ρ_air = TD.air_density(sw.thermo_params, T_k, p_k, qt_k, ql_k, qi_k)
        tke_k = max(zero(FT), ᶜρtke_fv[k] * inv_ρ)
        l_k = ᶜl_mix_fv[k]
        τ_μ = if sw.use_const_τ
            sw.τ_const
        else
            cloud_species_relaxation_time(
                sw.cmp, sw.thermo_params, T_k, ρ_air, qt_k, ql_k, qi_k, phase,
            )
        end
        λ_fv[k] = cloud_species_flux_blend(l_k, tke_k, sw.c_d, τ_μ)
        mom_k = ᶜmom_fv[k]
        c_qt_k, c_sl_k = equilibrium_condensate_sensitivities(
            sw.thermo_params,
            T_k,
            ρ_air,
            qt_k,
            ql_k,
            qi_k,
            mom_k.sigma_S,
            mom_k.λ_eq,
            phase,
        )
        cqt_fv[k] = c_qt_k
        csl_fv[k] = c_sl_k
    end

    # Raw counter-gradient face flux JF_cg[f], then donor-limited so RHS ≥ 0.
    @inbounds begin
        jf_cg_fv[1] = zero(FT)
        for f in 2:nz
            λ_f = (λ_fv[f - 1] + λ_fv[f]) / 2
            c_qt_f = (cqt_fv[f - 1] + cqt_fv[f]) / 2
            c_sl_f = (csl_fv[f - 1] + csl_fv[f]) / 2
            jf_cg_fv[f] = λ_f * (c_qt_f * jf_qt_fv[f] + c_sl_f * jf_sl_fv[f])
        end
        jf_cg_fv[nz + 1] = zero(FT)
    end
    donor_limit_face_flux!(jf_cg_fv, ᶜρχ_fv, ᶜJ_fv, Δt, nz)

    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        ρ_k = ᶜρ_fv[k]
        G_top = if k < nz
            λ_top = (λ_fv[k] + λ_fv[k + 1]) / 2
            (one(FT) - λ_top) * face_conductance(ᶠlg_fv[k + 1], ᶠw_h_fv[k + 1])
        else
            zero(FT)
        end
        G_bot = if k > 1
            λ_bot = (λ_fv[k - 1] + λ_fv[k]) / 2
            (one(FT) - λ_bot) * face_conductance(ᶠlg_fv[k], ᶠw_h_fv[k])
        else
            zero(FT)
        end
        diag_fv[k] = J_k * ρ_k + Δt * (G_top + G_bot)
        if k < nz
            upper_fv[k] = -Δt * G_top
        end
        if k > 1
            lower_fv[k - 1] = -Δt * G_bot
        end
        rhs_fv[k] = J_k * ᶜρχ_fv[k] - Δt * (jf_cg_fv[k + 1] - jf_cg_fv[k])
    end

    tridiag_factor!(diag_fv, diag_fv, upper_fv, lower_fv, nz)
    tridiag_solve!(sol_fv, rhs_fv, diag_fv, upper_fv, lower_fv, nz)

    # Rebuild realized face fluxes `(1 - λ) (-G Δsol) + jf_cg` and commit the
    # species mass in exact flux-divergence form. The energy flux
    # `F_sl + (h_v + Φ) F_qt` of `EnthalpyTVDiffColumnSweep` is independent of
    # the blend, so `ρe_tot` stays unchanged here.
    @inbounds begin
        for f in 2:nz
            λ_f = (λ_fv[f - 1] + λ_fv[f]) / 2
            G_eff_f = (one(FT) - λ_f) * face_conductance(ᶠlg_fv[f], ᶠw_h_fv[f])
            jf_cg_fv[f] = -G_eff_f * (sol_fv[f] - sol_fv[f - 1]) + jf_cg_fv[f]
        end
        for k in 1:nz
            ᶜρχ_fv[k] -= (Δt / ᶜJ_fv[k]) * (jf_cg_fv[k + 1] - jf_cg_fv[k])
        end
    end
    return nothing
end

# Apply vertical diffusion to each entry in `species`
# (`diffused_water_species(precipitation)`).
function _diffuse_water_species_impl!(
    Y,
    p,
    species,
    blend::Bool,
    thermo_params,
    Δt_FT,
    passive_geom,
    passive_scratch,
    weights,
    jf_ql_tot,
    jf_qi_tot,
)
    FT = typeof(Δt_FT)
    sw_factor = DiffusionFactorColumnSweep{FT}(Δt_FT)
    sw_passive_accum = PassiveScalarVDiffColumnSweep{true, FT}(Δt_FT)
    sw_passive_noacc = PassiveScalarVDiffColumnSweep{false, FT}(Δt_FT)

    if blend
        cmp = CAP.cloud_formation_1m_params(p.params)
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
        has_passive = unrolled_any(species) do (χ_name, ρχ_name)
            MatrixFields.has_field(Y.c, ρχ_name) && isnothing(cloud_species_phase(χ_name))
        end
        if has_passive
            DataLayouts.foreach_column(
                sw_factor,
                Y.c,
                passive_geom,
                weights,
                passive_scratch;
                shmem = Val(:none),
            )
        end
        MatrixFields.unrolled_foreach(species) do (χ_name, ρχ_name)
            MatrixFields.has_field(Y.c, ρχ_name) || return nothing
            ᶜρχ = MatrixFields.get_field(Y.c, ρχ_name)
            phase = cloud_species_phase(χ_name)
            if !isnothing(phase)
                is_liq = phase isa TD.Liquid
                τ_const =
                    is_liq ?
                    CAP.condensation_evaporation_timescale(p.params) :
                    CAP.sublimation_deposition_timescale(p.params)
                sw_blend = BlendedCloudDiffColumnSweep{
                    is_liq,
                    typeof(thermo_params),
                    typeof(cmp),
                    FT,
                }(
                    thermo_params,
                    cmp,
                    c_d,
                    τ_const,
                    Δt_FT,
                    use_const_τ,
                )
                DataLayouts.foreach_column(
                    sw_blend,
                    ᶜρχ,
                    Y.c,
                    passive_geom,
                    blend_pre,
                    weights,
                    blend_scratch;
                    shmem = Val(:none),
                )
            else
                DataLayouts.foreach_column(
                    sw_passive_noacc,
                    ᶜρχ,
                    passive_geom,
                    weights,
                    passive_scratch;
                    shmem = Val(:none),
                )
            end
        end
    else
        # The species diffuse with the same weights, so they share one
        # factored matrix.
        DataLayouts.foreach_column(
            sw_factor,
            Y.c,
            passive_geom,
            weights,
            passive_scratch;
            shmem = Val(:none),
        )
        MatrixFields.unrolled_foreach(species) do (χ_name, ρχ_name)
            MatrixFields.has_field(Y.c, ρχ_name) || return nothing
            ᶜρχ = MatrixFields.get_field(Y.c, ρχ_name)
            if χ_name == @name(q_lcl) || χ_name == @name(q_rai)
                DataLayouts.foreach_column(
                    sw_passive_accum,
                    ᶜρχ,
                    passive_geom,
                    weights,
                    passive_scratch,
                    jf_ql_tot;
                    shmem = Val(:none),
                )
            elseif χ_name == @name(q_icl) || χ_name == @name(q_sno)
                DataLayouts.foreach_column(
                    sw_passive_accum,
                    ᶜρχ,
                    passive_geom,
                    weights,
                    passive_scratch,
                    jf_qi_tot;
                    shmem = Val(:none),
                )
            else
                DataLayouts.foreach_column(
                    sw_passive_noacc,
                    ᶜρχ,
                    passive_geom,
                    weights,
                    passive_scratch;
                    shmem = Val(:none),
                )
            end
        end
    end
    return nothing
end

function _diffuse_water_species!(
    Y,
    p,
    precipitation::Bool,
    blend::Bool,
    thermo_params,
    Δt_FT,
    passive_geom,
    passive_scratch,
    weights,
    jf_ql_tot,
    jf_qi_tot,
)
    if precipitation
        _diffuse_water_species_impl!(
            Y,
            p,
            diffused_water_species(true),
            blend,
            thermo_params,
            Δt_FT,
            passive_geom,
            passive_scratch,
            weights,
            jf_ql_tot,
            jf_qi_tot,
        )
    else
        _diffuse_water_species_impl!(
            Y,
            p,
            diffused_water_species(false),
            blend,
            thermo_params,
            Δt_FT,
            passive_geom,
            passive_scratch,
            weights,
            jf_ql_tot,
            jf_qi_tot,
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

    # ── Momentum diffusion (column-local tridiagonal + Robin/Neumann BC) ──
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
        DataLayouts.foreach_column(
            sw_mom,
            Y.c,
            Y.f,
            mom_geom,
            mom_weights,
            sfc_conditions;
            shmem = Val(:none),
        )
        p.precomputed.ᶜK .= compute_kinetic(Y.c.uₕ, Y.f.u₃)
    end

    # ── Moisture + enthalpy sequential solve ──
    thermo_params = CAP.thermodynamics_params(p.params)
    has_q_tot = MatrixFields.has_field(Y.c, @name(ρq_tot))
    has_nonequil =
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics &&
        MatrixFields.has_field(Y.c, @name(ρq_lcl))
    blend = has_diff && blended_cloud_species_flux(Y, p)

    scal_geom = (; ᶜJ, ᶠlg, p.core.ᶜΦ, p.precomputed.ᶜK)
    scal_scratch = (;
        jf_qt = p.scratch.ᶠtemp_UVW.components.data.:1,
        uv_c = p.scratch.ᶜtemp_UVWxUVW,
        uv_f = p.scratch.ᶠtemp_UVWxUVW,
    )
    sw_q = QtEffVDiffColumnSweep{has_q_tot, has_nonequil, typeof(thermo_params), FT}(
        thermo_params,
        Δt_FT,
        has_sfc,
        precipitation,
        is_standalone,
        is_prescribed_sfc,
    )
    DataLayouts.foreach_column(
        sw_q,
        Y.c,
        scal_geom,
        weights,
        scal_scratch,
        sfc_conditions;
        shmem = Val(:none),
    )

    passive_geom = (; ᶜJ, ᶠlg)
    passive_scratch = (;
        inv_pivot = p.scratch.ᶜtemp_scalar_3,
        offdiag = p.scratch.ᶜtemp_scalar_4,
    )
    jf_ql_tot = p.scratch.ᶠtemp_UVWxUVW.components.data.:2
    jf_qi_tot = p.scratch.ᶠtemp_UVWxUVW.components.data.:3
    if has_nonequil
        fill!(jf_ql_tot, zero(FT))
        fill!(jf_qi_tot, zero(FT))
    end
    # Without the blend, the water species diffuse before the enthalpy solve
    # so that their realized fluxes enter jf_ql_tot/jf_qi_tot.
    if has_diff && has_q_tot && has_nonequil && !blend
        _diffuse_water_species!(
            Y,
            p,
            precipitation,
            false,
            thermo_params,
            Δt_FT,
            passive_geom,
            passive_scratch,
            weights,
            jf_ql_tot,
            jf_qi_tot,
        )
    end

    sw_h = EnthalpyTVDiffColumnSweep{has_q_tot, has_nonequil, typeof(thermo_params), FT}(
        thermo_params, Δt_FT, has_sfc, blend,
    )
    DataLayouts.foreach_column(
        sw_h,
        Y.c,
        scal_geom,
        weights,
        scal_scratch,
        sfc_conditions;
        shmem = Val(:none),
    )

    # The blended cloud-species flux uses the face fluxes `F_qt` and `F_sl` of
    # the moisture and enthalpy solves.
    if has_diff && has_q_tot && has_nonequil && blend
        _diffuse_water_species!(
            Y,
            p,
            precipitation,
            true,
            thermo_params,
            Δt_FT,
            passive_geom,
            passive_scratch,
            weights,
            jf_ql_tot,
            jf_qi_tot,
        )
    end

    # Passive grid-scale tracers (no surface flux), which share one factored
    # matrix.
    mp_names = microphysics_tracer_names(Y)
    if has_diff && unrolled_any(!in(mp_names), gs_tracer_names(Y))
        DataLayouts.foreach_column(
            DiffusionFactorColumnSweep{FT}(Δt_FT),
            Y.c,
            passive_geom,
            weights,
            passive_scratch;
            shmem = Val(:none),
        )
        sw_passive_noacc = PassiveScalarVDiffColumnSweep{false, FT}(Δt_FT)
        MatrixFields.unrolled_foreach(gs_tracer_names(Y)) do ρχ_name
            ρχ_name in mp_names && return nothing
            ᶜρχ = MatrixFields.get_field(Y.c, ρχ_name)
            DataLayouts.foreach_column(
                sw_passive_noacc,
                ᶜρχ,
                passive_geom,
                weights,
                passive_scratch;
                shmem = Val(:none),
            )
        end
    end

    return nothing
end

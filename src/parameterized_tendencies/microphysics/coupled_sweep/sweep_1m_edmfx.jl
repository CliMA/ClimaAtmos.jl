"""
    Coupled1MEDMFXColumnSweep{HasSGS, HasPrecipFrac, HasEnvAcnvVel}

Top-down column sweep of the coupled 1-moment microphysics and sedimentation of
a `PrognosticEDMFX` column with one updraft. In each cell, the updraft and the
environment take the sedimentation flux of their subdomain from the cell above
(redistributed where the updraft area changes with height), advance their
species with `BMT.coupled_step_1m` at fixed pressure and enthalpy, and pass
their outflow to the cell below. The sweep updates the updraft and grid-mean
states, and writes the fall speeds and the surface fluxes.

The environment step follows the flags of [`Coupled1MSweep`](@ref). With
`HasEnvAcnvVel`, the rain autoconversion of the environment is evaluated at
`env_autoconversion_velocity`.

# Fields

  - `mp_up`: 1-moment microphysics parameters of the updraft step.
  - `mp`: 1-moment microphysics parameters of the environment step.
  - `tps`: thermodynamics parameters.
  - `vc`: [`VelocityConfig1M`](@ref) of the fall speeds.
  - `sgs_quad`: SGS quadrature (read with `HasSGS`).
  - `sgs_opts`: `SGSMicrophysicsOptions` of the node condensate and the
    precipitation shaft.
  - `passive_names`: names of the passive updraft tracers, which are diluted
    with the updraft mass.
  - `turbconv_model`: the `PrognosticEDMFX` model.
  - `dt`: time step [s].
  - `f_decay`: overlap factor of the precipitation fraction with the cell above.
  - `q_precip_min`: precipitation content above which a cell has a precipitation
    fraction [kg/kg].
  - `cf_floor`: lower bound of the cloud fraction in which sedimenting cloud
    condensate of the environment is concentrated; one spreads it over the cell.
  - `c_w`, `w_d`: weight of the updraft velocity and velocity of detrained
    condensate in `env_autoconversion_velocity`.
  - `a_min`: minimum updraft area fraction.
"""
struct Coupled1MEDMFXColumnSweep{
    HasSGS,
    HasPrecipFrac,
    HasEnvAcnvVel,
    MPU,
    MP,
    TPS,
    VC,
    SGQ,
    SGO,
    PN,
    TC,
    FT,
} <: Coupled1MSweep{HasSGS, HasPrecipFrac}
    mp_up::MPU
    mp::MP
    tps::TPS
    vc::VC
    sgs_quad::SGQ
    sgs_opts::SGO
    passive_names::PN
    turbconv_model::TC
    dt::FT
    f_decay::FT
    q_precip_min::FT
    cf_floor::FT
    c_w::FT
    w_d::FT
    a_min::FT
end

@inline function (sw::Coupled1MEDMFXColumnSweep{
    HasSGS,
    HasPrecipFrac,
    HasEnvAcnvVel,
})(
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
) where {HasSGS, HasPrecipFrac, HasEnvAcnvVel}
    FT = typeof(sw.dt)
    tps = _unwrapped(sw.tps)
    constraint = BMT.FixedPressureEnthalpy()

    ρ_fv = Fields.field_values(Yc_col.ρ)
    ρe_fv = Fields.field_values(Yc_col.ρe_tot)
    ρqt_fv = Fields.field_values(Yc_col.ρq_tot)
    ρql_fv = Fields.field_values(Yc_col.ρq_lcl)
    ρqi_fv = Fields.field_values(Yc_col.ρq_icl)
    ρqr_fv = Fields.field_values(Yc_col.ρq_rai)
    ρqs_fv = Fields.field_values(Yc_col.ρq_sno)

    sgs1 = Yc_col.sgsʲs.:(1)
    ρa1_fv = Fields.field_values(sgs1.ρa)
    mse1_fv = Fields.field_values(sgs1.mse)
    qt1_fv = Fields.field_values(sgs1.q_tot)
    ql1_fv = Fields.field_values(sgs1.q_lcl)
    qi1_fv = Fields.field_values(sgs1.q_icl)
    qr1_fv = Fields.field_values(sgs1.q_rai)
    qs1_fv = Fields.field_values(sgs1.q_sno)
    passive1_fvs = _passive_sgs1_fvs(sgs1, sw.passive_names)

    lg_fv = Fields.field_values(geom_col.ᶜlg)
    flg_fv = Fields.field_values(geom_col.ᶠlg)
    dξ_fv = Fields.field_values(geom_col.ᶠ∂ξ³∂x³)
    Φ_fv = Fields.field_values(geom_col.ᶜΦ)

    wl_fv = Fields.field_values(pre_col.ᶜwₗ)
    wi_fv = Fields.field_values(pre_col.ᶜwᵢ)
    wr_fv = Fields.field_values(pre_col.ᶜwᵣ)
    ws_fv = Fields.field_values(pre_col.ᶜwₛ)

    ρ1_fv = Fields.field_values(edmf_col.ᶜρ¹)
    T1_fv = Fields.field_values(edmf_col.ᶜT¹)
    u1_fv = Fields.field_values(edmf_col.ᶜu¹)
    wl1_fv = Fields.field_values(edmf_col.ᶜwₗ¹)
    wi1_fv = Fields.field_values(edmf_col.ᶜwᵢ¹)
    wr1_fv = Fields.field_values(edmf_col.ᶜwᵣ¹)
    ws1_fv = Fields.field_values(edmf_col.ᶜwₛ¹)
    T0_env_fv = Fields.field_values(edmf_col.ᶜT⁰)
    p_fv = Fields.field_values(edmf_col.ᶜp)
    u0_fv = Fields.field_values(edmf_col.ᶜu⁰)

    nz = Spaces.nlevels(axes(Yc_col.ρ))

    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    uniform = Concentrated(one(FT))

    F_mass_in_1 = z4
    F_mass_in_0 = z4
    F_hΦ_in_1 = z
    F_K_in_1 = z
    F_hΦ_in_0 = z
    F_K_in_0 = z
    w_above_1 = z4
    w_above_0 = z4
    a1_above = z
    a_p_above = z

    @inbounds for step_idx in 0:(nz - 1)
        k = nz - step_idx
        ρ_old = ρ_fv[k]
        ρa1_k_raw = ρa1_fv[k]
        (; ρ1_k, has_updraft, ρa1_old, a1_eff, ρa0_old) =
            _sweep_subdomain_masses(ρ_old, ρa1_k_raw, ρ1_fv[k])
        ρql_k = ρql_fv[k]
        ρqi_k = ρqi_fv[k]
        ρqr_k = ρqr_fv[k]
        ρqs_k = ρqs_fv[k]
        ρqt_old = ρqt_fv[k]

        # Fast exit for dry, condensate-free cells with no inflow from above:
        # the prognostic state stays as it is, and the cached subdomain
        # temperatures and densities keep the values of the pre-microphysics
        # refresh, which skips the geometry and velocity transforms and the
        # post-step thermodynamic inversions.
        if (ρql_k == z) &
           (ρqi_k == z) &
           (ρqr_k == z) &
           (ρqs_k == z) &
           (ρqt_old >= z) &
           (sum(F_mass_in_1) <= z) &
           (sum(F_mass_in_0) <= z)
            zero_empty_w = _has_zero_empty_fall_speeds(sw.vc)
            w1_empty =
                (zero_empty_w || !has_updraft) ? z4 :
                _empty_fall_speeds_1m(sw.vc, ρ1_k)
            w0_empty = zero_empty_w ? z4 : _empty_fall_speeds_1m(sw.vc, ρ_old)
            qt1_e = qt1_fv[k]
            updraft_inert = if !has_updraft
                true
            else
                (ql1_fv[k] == z) &
                (qi1_fv[k] == z) &
                (qr1_fv[k] == z) &
                (qs1_fv[k] == z) &
                (qt1_e >= z) &
                (ρa1_old * qt1_e <= ρqt_old) &
                (ρa1_k_raw == ρa1_old) &&
                    _is_inert_cell_1m(
                        _unwrapped(sw.mp_up),
                        tps,
                        ρ1_k,
                        T1_fv[k],
                        qt1_e,
                        z4,
                        z4,
                        w1_empty,
                    )
            end
            if updraft_inert && (zero_empty_w || ((w0_empty[3] <= z) && (w0_empty[4] <= z)))
                sgs_clear_dry =
                    !HasSGS ||
                    (FT(Fields.field_values(pre_col.ᶜsgs_moments)[k].λ_eq) == FT(-Inf))
                env_inert = if !sgs_clear_dry
                    false
                else
                    T0_e = T0_env_fv[k]
                    ρ0_e, qt0_e = _sweep_dry_env_state(
                        tps,
                        sw.turbconv_model,
                        ρ_old,
                        ρqt_old,
                        ρa1_k_raw,
                        ρa1_old,
                        ρa0_old,
                        qt1_e,
                        T0_e,
                        p_fv[k],
                    )
                    if HasSGS
                        is_dry, _ = _clear_sgs_mixed_phase_dry(
                            tps,
                            ρ0_e,
                            T0_e,
                            qt0_e,
                            Fields.field_values(pre_col.ᶜT′T′)[k],
                        )
                        is_dry
                    else
                        _is_inert_cell_1m(
                            _unwrapped(sw.mp), tps, ρ0_e, T0_e, qt0_e, z4, z4, z4,
                        )
                    end
                end
                if env_inert
                    if !zero_empty_w
                        wl1_fv[k] = w1_empty[1]
                        wi1_fv[k] = w1_empty[2]
                        wr1_fv[k] = w1_empty[3]
                        ws1_fv[k] = w1_empty[4]
                        wl_fv[k] = w0_empty[1]
                        wi_fv[k] = w0_empty[2]
                        wr_fv[k] = w0_empty[3]
                        ws_fv[k] = w0_empty[4]
                        if HasPrecipFrac
                            Fields.field_values(pre_col.ᶜprecip_frac)[k] = z
                        end
                    end
                    F_mass_in_1 = z4
                    F_mass_in_0 = z4
                    F_hΦ_in_1 = z
                    F_K_in_1 = z
                    F_hΦ_in_0 = z
                    F_K_in_0 = z
                    w_above_1 = w1_empty
                    w_above_0 = w0_empty
                    a1_above = a1_eff
                    a_p_above = z
                    if k == 1 && !zero_empty_w
                        Fields.field_values(sfc_col.rain)[] = z
                        Fields.field_values(sfc_col.snow)[] = z
                        Fields.field_values(sfc_col.energy)[] = z
                    end
                    continue
                end
            end
        end

        ρe_old = ρe_fv[k]
        Φ_k = Φ_fv[k]

        lg_k = lg_fv[k]
        V_k = lg_k.J
        A_bot = flg_fv[k].J * dξ_fv[k]
        dz_eff = V_k / max(A_bot, floatmin(FT))
        inv_dz = one(FT) / max(dz_eff, floatmin(FT))
        is_top = step_idx == 0

        # Conservative entry projection so environment pools start non-negative
        # whenever grid-mean pools are non-negative.
        qt_gs_pos = max(z, ρqt_old)
        ρq_k = SA.SVector{4, FT}(ρql_k, ρqi_k, ρqr_k, ρqs_k)
        ρq_gs_pos = max.(z, ρq_k)
        if ρa1_k_raw == z
            qt1_0 = z
            q1_0 = z4
            inv_ρ_old = one(FT) / max(ρ_old, eps(FT))
            q0_env = ρq_gs_pos .* inv_ρ_old
            qt0_env = max(sum(q0_env), qt_gs_pos * inv_ρ_old)
        else
            qt1_k = qt1_fv[k]
            ql1_k = ql1_fv[k]
            qi1_k = qi1_fv[k]
            qr1_k = qr1_fv[k]
            qs1_k = qs1_fv[k]
            qt1_0, q1_0 = _sweep_updraft_entry_pools(
                ρa1_old,
                qt_gs_pos,
                qt1_k,
                SA.SVector{4, FT}(ql1_k, qi1_k, qr1_k, qs1_k),
                ρq_gs_pos,
            )
            sgsʲs_k = ((;
                ρa = ρa1_k_raw,
                q_tot = qt1_k,
                q_lcl = ql1_k,
                q_icl = qi1_k,
                q_rai = qr1_k,
                q_sno = qs1_k,
            ),)
            ρa⁰_k = ρa⁰(ρ_old, sgsʲs_k, sw.turbconv_model)
            q0_env, qt0_env = _sweep_env_water_pools(
                sgsʲs_k,
                sw.turbconv_model,
                ρ_old,
                ρa⁰_k,
                ρa1_old,
                ρa0_old,
                ρq_k,
                ρq_gs_pos,
                q1_0,
                ρqt_old,
                qt_gs_pos,
                qt1_0,
            )
        end

        # Lateral redistribution across the tilted updraft boundary at face
        # `k + ½`. The updraft `mse` receives the static energy `h + Φ` of the
        # entering condensate; its kinetic energy stays in the grid-mean
        # `ρe_tot`.
        transfer = _shaft_transfer_fractions(a1_above, a1_eff)
        F_in_1 = _shaft_into_updraft(F_mass_in_1, F_mass_in_0, transfer)
        F_in_0 = _shaft_into_environment(F_mass_in_1, F_mass_in_0, transfer)
        FhΦ_1 = _shaft_into_updraft(F_hΦ_in_1, F_hΦ_in_0, transfer)

        # --- Updraft 1 step ---
        F_mass_out_1 = z4
        F_hΦ_out_1 = z
        F_K_out_1 = z
        w1_k = z4
        q̄1 = z4
        q1_ode = q1_0
        ρa1_new_eff = z
        qt1_new_eff = z
        ρe1_post = z

        if has_updraft
            uvw1 = Geometry.UVWVector(u1_fv[k], lg_k)
            T1_0 = T1_fv[k]
            S_in_1 = F_in_1 .* (one(FT) / (ρa1_old * V_k))
            fall1 = _fall_speeds_1m(
                constraint,
                sw.mp_up,
                sw.tps,
                sw.vc,
                ρ1_k,
                T1_0,
                uvw1.w,
                qt1_0,
                q1_0,
                S_in_1,
                w_above_1,
                dz_eff,
                sw.dt,
                uniform,
                uniform,
            )
            w1_k = fall1.w
            q̄1 = fall1.q̄
            res1 = _cell_step_1m(
                constraint,
                sw.mp_up,
                sw.tps,
                ρ1_k,
                T1_0,
                uvw1.w,
                qt1_0,
                q1_0,
                S_in_1,
                w1_k .* inv_dz,
                sw.dt,
            )
            q1_ode = res1.q_new
            q1_out = res1.q_out

            scale_1 = (ρa1_old * V_k) / max(sw.dt, floatmin(FT))
            F_mass_out_1 = q1_out .* scale_1
            Δρa1_sed = (sw.dt / V_k) * (sum(F_in_1) - sum(F_mass_out_1))
            # `has_updraft` gates on `ϵ_numerics(FT)` (`< eps(Float32)`), so
            # flooring at `floatmin(FT)` preserves positive division without
            # inflating `ρa1_new` or diluting `mse1` in `Float32` trace drafts.
            ρa1_new = max(floatmin(FT), ρa1_old + Δρa1_sed)

            # Update updraft `mse`, `q_tot`, and intensive condensates with
            # `r_mass = Δρa1_sed / (ρa1_old * dt)` dilution.
            inv_ρa1_new = one(FT) / ρa1_new
            qt1_new = max(zero(FT), (ρa1_old * qt1_0 + Δρa1_sed) * inv_ρa1_new)
            q1_int_new = (q1_ode .* ρa1_old) .* inv_ρa1_new

            # Post-microphysics updraft state from the `mse` balance.
            post1 = _sweep_updraft_post_state(
                tps,
                ρa1_old,
                ρa1_new,
                qt1_new,
                q1_int_new,
                mse1_fv[k],
                FhΦ_1,
                q1_out,
                w1_k,
                uvw1,
                Φ_k,
                V_k,
                sw.dt,
            )
            (; T1_post, q1_liq_p, q1_ice_p, mse1_new) = post1
            F_hΦ_out_1 = post1.F_hΦ_out_1
            F_K_out_1 = post1.F_K_out_1
            ρe1_post = post1.ρe1_post
            ρa1_new_eff = ρa1_new
            qt1_new_eff = qt1_new

            ρa1_fv[k] = ρa1_new
            mse1_fv[k] = mse1_new
            qt1_fv[k] = qt1_new
            ql1_fv[k] = q1_int_new[1]
            qi1_fv[k] = q1_int_new[2]
            qr1_fv[k] = q1_int_new[3]
            qs1_fv[k] = q1_int_new[4]
            _rescale_passive_sgs!(passive1_fvs, k, ρa1_old * inv_ρa1_new)
            T1_fv[k] = T1_post
            ρ1_fv[k] = max(
                eps(FT),
                TD.air_density(
                    tps,
                    T1_post,
                    p_fv[k],
                    qt1_new,
                    q1_liq_p,
                    q1_ice_p,
                ),
            )
        end

        wl1_fv[k] = w1_k[1]
        wi1_fv[k] = w1_k[2]
        wr1_fv[k] = w1_k[3]
        ws1_fv[k] = w1_k[4]

        # --- Environment 0 step ---
        uvw0 = Geometry.UVWVector(u0_fv[k], lg_k)
        T0_env = T0_env_fv[k]
        p_k = p_fv[k]
        ρ0_env = max(
            eps(FT),
            TD.air_density(
                tps,
                T0_env,
                p_k,
                qt0_env,
                q0_env[1] + q0_env[3],
                q0_env[2] + q0_env[4],
            ),
        )
        S_in_0 = F_in_0 .* (one(FT) / (ρa0_old * V_k))

        (; a_p_cand, cloud_place, precip_place) =
            _subgrid_placements_1m(sw, pre_col, k, is_top, a_p_above)
        w_mp0 = if HasEnvAcnvVel && ((q0_env[1] > z) | (q0_env[2] > z))
            sgs_m0 = Fields.field_values(pre_col.ᶜsgs_moments)[k]
            f_neq0 = env_detrained_condensate_fraction(
                q0_env[1],
                q0_env[2],
                FT(sgs_m0.sigma_S),
                FT(sgs_m0.λ_eq),
            )
            a1_pos = if has_updraft
                max(z, draft_area(ρa1_k_raw, ρ1_k))
            else
                z
            end
            w1_pos = if has_updraft
                max(z, Geometry.UVWVector(u1_fv[k], lg_k).w)
            else
                z
            end
            w_up0 = (a1_pos * w1_pos) / max(a1_pos, sw.a_min)
            env_autoconversion_velocity(
                uvw0.w,
                w_up0,
                f_neq0,
                sw.c_w,
                sw.w_d,
            )
        else
            uvw0.w
        end

        fall0 = _fall_speeds_1m(
            constraint,
            sw.mp,
            sw.tps,
            sw.vc,
            ρ0_env,
            T0_env,
            w_mp0,
            qt0_env,
            q0_env,
            S_in_0,
            w_above_0,
            dz_eff,
            sw.dt,
            cloud_place,
            precip_place,
        )
        w0_k = fall0.w
        q̄0 = fall0.q̄

        q̄_precip =
            (ρa0_old * (q̄0[3] + q̄0[4]) + ρa1_old * (q̄1[3] + q̄1[4])) /
            max(ρ_old, floatmin(FT))
        a_p_k = _set_precip_fraction!(sw, pre_col, k, q̄_precip, a_p_cand)
        a_p_above = a_p_k

        res0 = _sweep_cell_step_1m(
            sw,
            constraint,
            pre_col,
            k,
            ρ0_env,
            T0_env,
            w_mp0,
            qt0_env,
            q0_env,
            S_in_0,
            w0_k .* inv_dz,
            a_p_k,
        )

        q0_ode = res0.q_new
        q0_out = res0.q_out
        scale_0 = (ρa0_old * V_k) / max(sw.dt, floatmin(FT))
        F_mass_out_0 = q0_out .* scale_0

        # Grid-mean extensive updates and total energy conservation.
        (;
            ρ_new, ρqt_new, ρq_new, ρq_keep, ρe_new, T0_post, F_e_out_0, F_K_out_0,
            F_e_out_1,
        ) =
            _sweep_grid_mean_update(
                tps,
                ρ_old,
                ρqt_old,
                ρe_old,
                ρq_gs_pos,
                ρa0_old,
                ρa1_old,
                q0_env,
                q0_ode,
                q0_out,
                q1_0,
                q1_ode,
                (;
                    mass_1 = F_mass_in_1,
                    mass_0 = F_mass_in_0,
                    hΦ_1 = F_hΦ_in_1,
                    K_1 = F_K_in_1,
                    hΦ_0 = F_hΦ_in_0,
                    K_0 = F_K_in_0,
                ),
                (;
                    mass_1 = F_mass_out_1,
                    mass_0 = F_mass_out_0,
                    hΦ_1 = F_hΦ_out_1,
                    K_1 = F_K_out_1,
                ),
                ρa1_new_eff,
                qt1_new_eff,
                ρe1_post,
                w0_k,
                uvw0,
                Φ_k,
                V_k,
                sw.dt,
            )
        T0_env_fv[k] = T0_post

        ρ_fv[k] = ρ_new
        ρqt_fv[k] = ρqt_new
        ρql_fv[k] = ρq_new[1]
        ρqi_fv[k] = ρq_new[2]
        ρqr_fv[k] = ρq_new[3]
        ρqs_fv[k] = ρq_new[4]
        ρe_fv[k] = ρe_new

        # Mass-weighted grid-mean terminal velocities for diagnostics; `ρq_keep`
        # scales the subdomain contents to the condensate that the vapor cap
        # of the grid-mean update leaves.
        ρw_gs =
            ((q0_ode .* w0_k) .* ρa0_old + (q1_ode .* w1_k) .* ρa1_old) .* ρq_keep
        wl_fv[k] = if ρq_new[1] > ϵ_numerics(FT)
            ρw_gs[1] / ρq_new[1]
        else
            _tv_1m_lcl(sw.vc, ρ_new, zero(FT))
        end
        wi_fv[k] = if ρq_new[2] > ϵ_numerics(FT)
            ρw_gs[2] / ρq_new[2]
        else
            _tv_1m_icl(sw.vc, ρ_new, zero(FT))
        end
        wr_fv[k] = if ρq_new[3] > ϵ_numerics(FT)
            ρw_gs[3] / ρq_new[3]
        else
            _tv_1m_rai(sw.vc, ρ_new, zero(FT))
        end
        ws_fv[k] = if ρq_new[4] > ϵ_numerics(FT)
            ρw_gs[4] / ρq_new[4]
        else
            _tv_1m_sno(sw.vc, ρ_new, zero(FT))
        end

        F_mass_in_1 = F_mass_out_1
        F_mass_in_0 = F_mass_out_0
        F_hΦ_in_1 = F_hΦ_out_1
        F_K_in_1 = F_K_out_1
        F_hΦ_in_0 = F_e_out_0 - F_K_out_0
        F_K_in_0 = F_K_out_0
        w_above_1 = w1_k
        w_above_0 = w0_k
        a1_above = a1_eff

        if k == 1
            inv_A_sfc = one(FT) / max(A_bot, floatmin(FT))
            F_rain_tot =
                F_mass_out_0[3] +
                F_mass_out_0[1] +
                F_mass_out_1[3] +
                F_mass_out_1[1]
            F_snow_tot =
                F_mass_out_0[4] +
                F_mass_out_0[2] +
                F_mass_out_1[4] +
                F_mass_out_1[2]
            Fields.field_values(sfc_col.rain)[] = -F_rain_tot * inv_A_sfc
            Fields.field_values(sfc_col.snow)[] = -F_snow_tot * inv_A_sfc
            Fields.field_values(sfc_col.energy)[] =
                -(F_e_out_0 + F_e_out_1) * inv_A_sfc
        end
    end
end

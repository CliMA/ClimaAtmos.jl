@inline _passive_updraft_field_values(sgs1, passive_names) = unrolled_map(
    name -> MatrixFields.get_field(sgs1, name),
    passive_names,
)

@inline function _rescale_passive_sgs!(passive_fvs, k::Int, scale)
    unrolled_foreach(passive_fvs) do χ1_fv
        @inbounds χ1_fv[k] *= scale
    end
    return nothing
end

"""
    _sweep_environment_value(
        χ_name, ρχ, ρ, sgsʲs, ρa⁰, turbconv_model, ρχ_pos, ρa¹, χ¹, ρa⁰_pool,
    )

Return the non-negative environment specific value `χ⁰` of one cell for the
EDMFX microphysics sweeps. `χ⁰` comes from `specific_env_value` applied to the
unprojected state (`ρχ`, `ρ`, the pointwise single-updraft state `sgsʲs`, and
`ρa⁰ = ρ - ρa¹`), the reconstruction that EDMFX transport, the closures, and
`set_prognostic_edmf_precomputed_quantities_environment!` use. `turbconv_model`
is the `PrognosticEDMFX` model or the weight
`sgs_weight_function(ρa⁰ / ρ, a_half)` that `specific` computes from it, which
a caller with several species evaluates once. `χ⁰` is bounded by
the residual `(ρχ_pos - ρa¹ χ¹) / ρa⁰_pool` of the sweep's non-negative updraft
pool, so the two subdomain pools never hold more than the grid mean. For a
realizable state (`0 ≤ ρa¹ χ¹ ≤ ρχ`, `ρa¹` below its clamp, and environment
area above `42 a_half`), the bound is inactive and `χ⁰` equals
`max(0, specific_env_value(...))` exactly.
"""
@inline function _sweep_environment_value(
    χ_name,
    ρχ,
    ρ,
    sgsʲs,
    ρa⁰,
    turbconv_model,
    ρχ_pos,
    ρa¹,
    χ¹,
    ρa⁰_pool,
)
    χ⁰ = specific_env_value(χ_name, ρχ, ρ, sgsʲs, ρa⁰, turbconv_model)
    χ⁰_max = max(zero(ρ), ρχ_pos - ρa¹ * χ¹) / ρa⁰_pool
    return min(max(zero(ρ), χ⁰), χ⁰_max)
end

# ----------------------------------------------------------------------------
# Subdomain helpers shared by the 1M and 2M EDMFX sweeps
# ----------------------------------------------------------------------------

"""
    _sweep_subdomain_masses(ρ, ρa¹, ρ¹)

Updraft and environment masses of one cell at the start of an EDMFX sweep
step: the floored updraft density `ρ1_k`, the updraft mass `ρa1_old` and area
fraction `a1_eff` (both zero unless `has_updraft`), and the environment mass
`ρa0_old = ρ - ρa1_old`, floored at `eps`. The updraft holds at most
`1 - 10⁻⁴` of the cell mass and area.
"""
@inline function _sweep_subdomain_masses(ρ, ρa1, ρ1)
    FT = typeof(ρ)
    ρ1_k = max(eps(FT), ρ1)
    ρa1_raw = clamp(ρa1, zero(FT), ρ * (one(FT) - FT(1e-4)))
    a1_k = clamp(draft_area(ρa1_raw, ρ1_k), zero(FT), one(FT) - FT(1e-4))
    has_updraft = (ρa1_raw > ϵ_numerics(FT)) & (a1_k > zero(FT))
    ρa1_old = ifelse(has_updraft, ρa1_raw, zero(FT))
    a1_eff = ifelse(has_updraft, a1_k, zero(FT))
    ρa0_old = max(eps(FT), ρ - ρa1_old)
    return (; ρ1_k, has_updraft, ρa1_old, a1_eff, ρa0_old)
end

# Updraft specific value `χ¹`, capped so that the updraft pool `ρa¹ χ¹` holds
# at most the non-negative grid-mean pool `ρχ_pos`.
@inline _cap_updraft_pool(χ1, ρχ_pos, ρa1) =
    ifelse(ρa1 * χ1 > ρχ_pos, ρχ_pos / max(ρa1, floatmin(ρa1)), χ1)

"""
    _sweep_updraft_entry_pools(ρa1_old, qt_gs_pos, qt1, q1, ρq_gs_pos)

Conservative entry projection of the updraft water of one cell: the total
water `qt1_0` and the condensate species `q1_0` (an `SVector` in the order
`lcl`, `icl`, `rai`, `sno`) are non-negative, the species sum to at most
`qt1_0`, and each updraft pool holds at most its non-negative grid-mean pool
(`qt_gs_pos`, `ρq_gs_pos`), so that the environment pools start non-negative.
"""
@inline function _sweep_updraft_entry_pools(ρa1_old, qt_gs_pos, qt1, q1, ρq_gs_pos)
    qt1_0 = _cap_updraft_pool(max(zero(qt1), qt1), qt_gs_pos, ρa1_old)
    q1_raw = _partition_nonnegative_condensates(qt1_0, q1[1], q1[2], q1[3], q1[4])
    q1_0 = _cap_updraft_pool.(q1_raw, ρq_gs_pos, ρa1_old)
    return (qt1_0, q1_0)
end

"""
    _sweep_environment_water_pools(
        sgsʲs_k, turbconv_model, ρ, ρa⁰_k, ρa1_old, ρa0_old,
        ρq, ρq_gs_pos, q1_0, ρqt, qt_gs_pos, qt1_0,
    )

Environment condensate species `q0_env` (an `SVector` in the order `lcl`,
`icl`, `rai`, `sno`) and total water `qt0_env ≥ sum(q0_env)` of one cell from
`_sweep_environment_value`, the environment that transport, the closures, and `ᶜT⁰`
see. `turbconv_model` is the `PrognosticEDMFX` model or the precomputed weight
`sgs_weight_function(ρa⁰_k / ρ, a_half)`. `ρq` and `ρqt` are the unprojected
grid-mean densities, `ρq_gs_pos` and `qt_gs_pos` their non-negative parts, and
`q1_0`, `qt1_0` the projected updraft values.
"""
@inline function _sweep_environment_water_pools(
    sgsʲs_k,
    turbconv_model,
    ρ,
    ρa⁰_k,
    ρa1_old,
    ρa0_old,
    ρq,
    ρq_gs_pos,
    q1_0,
    ρqt,
    qt_gs_pos,
    qt1_0,
)
    FT = typeof(ρ)
    w_env =
        turbconv_model isa Real ? turbconv_model :
        sgs_weight_function(ρa⁰_k / ρ, turbconv_model.a_half)
    q0_env = SA.SVector{4, FT}(
        _sweep_environment_value(
            @name(q_lcl), ρq[1], ρ, sgsʲs_k, ρa⁰_k, w_env,
            ρq_gs_pos[1], ρa1_old, q1_0[1], ρa0_old,
        ),
        _sweep_environment_value(
            @name(q_icl), ρq[2], ρ, sgsʲs_k, ρa⁰_k, w_env,
            ρq_gs_pos[2], ρa1_old, q1_0[2], ρa0_old,
        ),
        _sweep_environment_value(
            @name(q_rai), ρq[3], ρ, sgsʲs_k, ρa⁰_k, w_env,
            ρq_gs_pos[3], ρa1_old, q1_0[3], ρa0_old,
        ),
        _sweep_environment_value(
            @name(q_sno), ρq[4], ρ, sgsʲs_k, ρa⁰_k, w_env,
            ρq_gs_pos[4], ρa1_old, q1_0[4], ρa0_old,
        ),
    )
    qt0_env = max(
        sum(q0_env),
        _sweep_environment_value(
            @name(q_tot), ρqt, ρ, sgsʲs_k, ρa⁰_k, w_env,
            qt_gs_pos, ρa1_old, qt1_0, ρa0_old,
        ),
    )
    return (q0_env, qt0_env)
end

# Environment specific humidity and air density of a condensate-free cell for
# the inert-cell fast exit shared by the 1M and 2M EDMFX sweeps.
@inline function _sweep_dry_environment_state(
    tps,
    turbconv_model,
    ρ_old,
    ρqt_old,
    ρa1_k_raw,
    ρa1_old,
    ρa0_old,
    qt1_e,
    T0_e,
    p_k,
)
    FT = typeof(ρ_old)
    z = zero(FT)
    qt0_e = if ρa1_k_raw == z
        ρqt_old / max(ρ_old, eps(FT))
    else
        sgs_e = ((; ρa = ρa1_k_raw, q_tot = qt1_e),)
        ρa⁰_e = ρa⁰(ρ_old, sgs_e, turbconv_model)
        w_env_e = sgs_weight_function(ρa⁰_e / ρ_old, turbconv_model.a_half)
        _sweep_environment_value(
            @name(q_tot),
            ρqt_old,
            ρ_old,
            sgs_e,
            ρa⁰_e,
            w_env_e,
            ρqt_old,
            ρa1_old,
            qt1_e,
            ρa0_old,
        )
    end
    ρ0_e = max(eps(FT), TD.air_density(tps, T0_e, p_k, qt0_e, z, z))
    return (ρ0_e, qt0_e)
end

"""
    _shaft_transfer_fractions(a1_above, a1_eff)

Lateral redistribution of the sedimentation shafts across the tilted updraft
boundary at the top face of a cell, in donor form, for the updraft area
fractions `a1_above` of the cell above and `a1_eff` of the cell:

  - Narrowing downward (`a1_above > a1_eff`): the updraft keeps the fraction
    `keep = a1_eff / a1_above` of its shaft and detrains `detr = 1 - keep`
    into the environment.
  - Widening downward (`a1_eff > a1_above`): the fraction
    `entr = (a1_eff - a1_above) / (1 - a1_above)` of the environment shaft
    enters the updraft, the transfer `-∂_z a ρ⁰w⁰q⁰` for every updraft area.

Otherwise `keep = 1` and `detr = entr = 0`.
"""
@inline function _shaft_transfer_fractions(a1_above, a1_eff)
    FT = typeof(a1_eff)
    keep = ifelse(
        a1_above > a1_eff,
        a1_eff / max(a1_above, floatmin(FT)),
        one(FT),
    )
    entr = ifelse(
        a1_eff > a1_above,
        clamp(
            (a1_eff - a1_above) / max(one(FT) - a1_above, FT(1e-4)),
            zero(FT),
            one(FT),
        ),
        zero(FT),
    )
    return (; keep, detr = one(FT) - keep, entr)
end

# Shaft fluxes entering the updraft and the environment of a cell from the
# updraft flux `F_1` and environment flux `F_0` leaving the cell above, with
# the fractions `tr` of `_shaft_transfer_fractions`.
@inline _shaft_into_updraft(F_1, F_0, tr) = tr.keep .* F_1 .+ tr.entr .* F_0
@inline _shaft_into_environment(F_1, F_0, tr) =
    (one(tr.entr) - tr.entr) .* F_0 .+ tr.detr .* F_1

"""
    _sweep_updraft_post_state(
        tps, ρa1_old, ρa1_new, qt1_new, q1_int_new, mse1_old, FhΦ_1,
        q1_out, w1_k, uvw1, Φ_k, V_k, dt,
    )

Updraft state of one cell after its microphysics and sedimentation step, from
the `mse` balance: the available `ρa¹ mse¹` is the old value plus the static
energy `h + Φ` flux `FhΦ_1` entering through the top face, and the temperature
`T1_post` closes it for the new air (`ρa1_new`, `qt1_new`, species
`q1_int_new`) and the condensate `ρa1_old q1_out` leaving through the bottom
face at `T1_post`.

Returns `T1_post`, the liquid and ice contents `q1_liq_p`, `q1_ice_p`, the new
`mse1_new`, the outgoing static-energy and kinetic-energy fluxes `F_hΦ_out_1`
and `F_K_out_1` (with the fall speeds `w1_k` and the updraft velocity `uvw1`),
and the updraft total energy `ρe1_post`.
"""
@inline function _sweep_updraft_post_state(
    tps,
    ρa1_old,
    ρa1_new,
    qt1_new,
    q1_int_new,
    mse1_old,
    FhΦ_1,
    q1_out,
    w1_k,
    uvw1,
    Φ_k,
    V_k,
    dt,
)
    FT = typeof(dt)
    mse1_avail = ρa1_old * mse1_old + (dt / V_k) * FhΦ_1
    q1_liq_p = q1_int_new[1] + q1_int_new[3]
    q1_ice_p = q1_int_new[2] + q1_int_new[4]
    (; T_k, F_hΦ_out, F_K_out) = _post_microphysics_temperature_and_fluxes(
        MS.FixedPressureEnthalpy(),
        tps,
        mse1_avail,
        ρa1_old,
        ρa1_new,
        qt1_new,
        q1_liq_p,
        q1_ice_p,
        q1_out,
        w1_k,
        uvw1,
        Φ_k,
        V_k,
        dt,
    )
    e_int1_post = TD.internal_energy(tps, T_k, qt1_new, q1_liq_p, q1_ice_p)
    ρe1_post = ρa1_new * (e_int1_post + norm_sqr(uvw1) / 2 + Φ_k)
    mse1_new = (mse1_avail - (dt / V_k) * F_hΦ_out) * (one(FT) / ρa1_new)
    return (;
        T1_post = T_k,
        q1_liq_p,
        q1_ice_p,
        mse1_new,
        F_hΦ_out_1 = F_hΦ_out,
        F_K_out_1 = F_K_out,
        ρe1_post,
    )
end

"""
    _commit_updraft_step!(
        tps, up_fvs, edmf_fvs, k, ρa1_old, qt1_0, q1_ode, q1_out,
        F_in_1, FhΦ_1, w1_k, uvw1, p_k, Φ_k, V_k, dt,
    )

Commit the updraft mass, `mse`, total water, condensate species, passive
tracers, temperature, and density of cell `k` after an EDMFX microphysics step.
Returns `(; scale_1, mass_ratio_1, F_mass_out_1, F_hΦ_out_1, F_K_out_1, ρa1_new_eff, qt1_new_eff, ρe1_post)`.
"""
Base.@propagate_inbounds @inline function _commit_updraft_step!(
    tps,
    up_fvs,
    edmf_fvs,
    k::Int,
    ρa1_old,
    qt1_0,
    q1_ode,
    q1_out,
    F_in_1,
    FhΦ_1,
    w1_k,
    uvw1,
    p_k,
    Φ_k,
    V_k,
    dt,
)
    FT = typeof(dt)
    scale_1 = (ρa1_old * V_k) / max(dt, floatmin(FT))
    F_mass_out_1 = q1_out .* scale_1
    Δρa1_sed = (dt / V_k) * (sum(F_in_1) - sum(F_mass_out_1))
    # The floor keeps `1 / ρa1_new` finite. `has_updraft` requires
    # `ρa1_old > ϵ_numerics(FT)`, so the floor acts only where sedimentation
    # empties the updraft.
    ρa1_new = max(floatmin(FT), ρa1_old + Δρa1_sed)
    inv_ρa1_new = one(FT) / ρa1_new
    mass_ratio_1 = ρa1_old * inv_ρa1_new
    qt1_new = max(zero(FT), (ρa1_old * qt1_0 + Δρa1_sed) * inv_ρa1_new)
    q1_int_new = q1_ode .* mass_ratio_1

    post1 = _sweep_updraft_post_state(
        tps,
        ρa1_old,
        ρa1_new,
        qt1_new,
        q1_int_new,
        up_fvs.mse1_fv[k],
        FhΦ_1,
        q1_out,
        w1_k,
        uvw1,
        Φ_k,
        V_k,
        dt,
    )
    (; T1_post, q1_liq_p, q1_ice_p, mse1_new) = post1

    up_fvs.ρa1_fv[k] = ρa1_new
    up_fvs.mse1_fv[k] = mse1_new
    up_fvs.qt1_fv[k] = qt1_new
    _set4!(up_fvs.q1_fvs, k, q1_int_new)
    _rescale_passive_sgs!(up_fvs.passive1_fvs, k, mass_ratio_1)
    edmf_fvs.T1_fv[k] = T1_post
    edmf_fvs.ρ1_fv[k] = max(
        eps(FT),
        TD.air_density(tps, T1_post, p_k, qt1_new, q1_liq_p, q1_ice_p),
    )
    return (;
        scale_1,
        mass_ratio_1,
        F_mass_out_1,
        post1.F_hΦ_out_1,
        post1.F_K_out_1,
        ρa1_new_eff = ρa1_new,
        qt1_new_eff = qt1_new,
        post1.ρe1_post,
    )
end

# Laterally export liquid rain from a cloudy updraft cell into the protected
# convective rain shaft at fixed `T1_post`, conserving updraft dry air, snow,
# cloud condensate, and passive tracers while unloading buoyancy. Exported
# rain energy stays in `ρe0_avail` via the reduced `ρe1_post`.
Base.@propagate_inbounds @inline function _export_updraft_rain_to_shaft!(
    tps,
    up_fvs,
    edmf_fvs,
    k::Int,
    ρa1_old,
    up_res,
    uvw1,
    p_k,
    Φ_k,
    dt,
    τ_sh,
    c_w_sh,
)
    FT = typeof(dt)
    z = zero(FT)
    v_r1 = max(z, up_res.w1_k[3])
    w1_up = max(z, uvw1.w)
    frac_vel =
        c_w_sh > z ? v_r1 / max(v_r1 + c_w_sh * w1_up, floatmin(FT)) :
        ifelse(v_r1 > z, one(FT), z)
    f_exp = -expm1(-(frac_vel / τ_sh) * dt)
    ρa1_cur = up_fvs.ρa1_fv[k]
    qt1_cur = up_fvs.qt1_fv[k]
    ρq_rai1 = ρa1_cur * up_fvs.qr1_fv[k]
    Δm_exp = min(
        f_exp * ρq_rai1,
        min(max(z, ρa1_cur - floatmin(FT)), max(z, ρa1_cur * qt1_cur)),
    )
    if Δm_exp <= z
        return (;
            Δm_exp = z,
            up_res.q1_ode,
            up_res.ρa1_new_eff,
            up_res.qt1_new_eff,
            up_res.ρe1_post,
        )
    end
    T1_post = edmf_fvs.T1_fv[k]
    ρa1_exp = max(floatmin(FT), ρa1_cur - Δm_exp)
    inv_ρa1_exp = one(FT) / ρa1_exp
    scale_exp = ρa1_cur * inv_ρa1_exp
    qt1_exp = max(z, (ρa1_cur * qt1_cur - Δm_exp) * inv_ρa1_exp)
    ql1_exp = up_fvs.ql1_fv[k] * scale_exp
    qi1_exp = up_fvs.qi1_fv[k] * scale_exp
    qr1_exp = max(z, (ρq_rai1 - Δm_exp) * inv_ρa1_exp)
    qs1_exp = up_fvs.qs1_fv[k] * scale_exp
    e_liq_1 = TD.internal_energy_liquid(tps, T1_post)
    mse1_exp = (ρa1_cur * up_fvs.mse1_fv[k] - Δm_exp * (e_liq_1 + Φ_k)) * inv_ρa1_exp

    up_fvs.ρa1_fv[k] = ρa1_exp
    up_fvs.mse1_fv[k] = mse1_exp
    up_fvs.qt1_fv[k] = qt1_exp
    _set4!(up_fvs.q1_fvs, k, SA.SVector{4, FT}(ql1_exp, qi1_exp, qr1_exp, qs1_exp))
    _rescale_passive_sgs!(up_fvs.passive1_fvs, k, scale_exp)
    q1_liq_exp = ql1_exp + qr1_exp
    q1_ice_exp = qi1_exp + qs1_exp
    edmf_fvs.ρ1_fv[k] = max(
        eps(FT),
        TD.air_density(tps, T1_post, p_k, qt1_exp, q1_liq_exp, q1_ice_exp),
    )
    e_int1_exp = TD.internal_energy(tps, T1_post, qt1_exp, q1_liq_exp, q1_ice_exp)
    ρe1_post_exp = ρa1_exp * (e_int1_exp + norm_sqr(uvw1) / 2 + Φ_k)
    q1_ode_eff = SA.SVector{4, FT}(
        up_res.q1_ode[1],
        up_res.q1_ode[2],
        max(z, up_res.q1_ode[3] - Δm_exp / ρa1_old),
        up_res.q1_ode[4],
    )
    return (;
        Δm_exp,
        q1_ode = q1_ode_eff,
        ρa1_new_eff = ρa1_exp,
        qt1_new_eff = qt1_exp,
        ρe1_post = ρe1_post_exp,
    )
end

# Simultaneously export rain (if `τ_sh > 0`) and snow (if `τ_sno_sh > 0`) from
# a cloudy updraft cell into the protected rain/snow shafts at fixed `T1_post`,
# conserving updraft dry air, cloud condensate, and passive tracers while
# unloading buoyancy. Exported condensate energy stays in `ρe0_avail` via the
# reduced `ρe1_post`. Kept `@inline` (matching `_export_updraft_rain_to_shaft!`)
# so `up_fvs` and `edmf_fvs` are accessed directly rather than copied onto the
# GPU thread-local ABI stack frame; `_step_snow_shaft_1m` remains `@noinline`.
Base.@propagate_inbounds @inline function _export_updraft_precip_to_shaft!(
    tps,
    up_fvs,
    edmf_fvs,
    k::Int,
    ρa1_old,
    up_res,
    uvw1,
    p_k,
    Φ_k,
    dt,
    τ_sh,
    τ_sno_sh,
    c_w_sh,
)
    FT = typeof(dt)
    z = zero(FT)
    v_r1 = max(z, up_res.w1_k[3])
    v_s1 = max(z, up_res.w1_k[4])
    w1_up = max(z, uvw1.w)
    @inbounds begin
        ρa1_cur = up_fvs.ρa1_fv[k]
        qt1_cur = up_fvs.qt1_fv[k]
        ρq_rai1 = ρa1_cur * up_fvs.qr1_fv[k]
        ρq_sno1 = ρa1_cur * up_fvs.qs1_fv[k]
        Δm_r_raw = if τ_sh > z
            frac_vel_r =
                c_w_sh > z ? v_r1 / max(v_r1 + c_w_sh * w1_up, floatmin(FT)) :
                ifelse(v_r1 > z, one(FT), z)
            -expm1(-(frac_vel_r / τ_sh) * dt) * ρq_rai1
        else
            z
        end
        Δm_s_raw = if τ_sno_sh > z
            frac_vel_s =
                c_w_sh > z ? v_s1 / max(v_s1 + c_w_sh * w1_up, floatmin(FT)) :
                ifelse(v_s1 > z, one(FT), z)
            -expm1(-(frac_vel_s / τ_sno_sh) * dt) * ρq_sno1
        else
            z
        end
        B = min(max(z, ρa1_cur - floatmin(FT)), max(z, ρa1_cur * qt1_cur))
        Δm_raw_tot = Δm_r_raw + Δm_s_raw
        if Δm_raw_tot > B && Δm_raw_tot > z
            r_cap = B / Δm_raw_tot
            Δm_r = Δm_r_raw * r_cap
            Δm_s = Δm_s_raw * r_cap
        else
            Δm_r = Δm_r_raw
            Δm_s = Δm_s_raw
        end
        Δm_tot = Δm_r + Δm_s
        if Δm_tot <= z
            return (;
                Δm_exp_r = z,
                Δm_exp_s = z,
                up_res.q1_ode,
                up_res.ρa1_new_eff,
                up_res.qt1_new_eff,
                up_res.ρe1_post,
            )
        end
        T1_post = edmf_fvs.T1_fv[k]
        ρa1_exp = max(floatmin(FT), ρa1_cur - Δm_tot)
        inv_ρa1_exp = one(FT) / ρa1_exp
        scale_exp = ρa1_cur * inv_ρa1_exp
        qt1_exp = max(z, (ρa1_cur * qt1_cur - Δm_tot) * inv_ρa1_exp)
        ql1_exp = up_fvs.ql1_fv[k] * scale_exp
        qi1_exp = up_fvs.qi1_fv[k] * scale_exp
        qr1_exp =
            Δm_r > z ? max(z, (ρq_rai1 - Δm_r) * inv_ρa1_exp) :
            up_fvs.qr1_fv[k] * scale_exp
        qs1_exp =
            Δm_s > z ? max(z, (ρq_sno1 - Δm_s) * inv_ρa1_exp) :
            up_fvs.qs1_fv[k] * scale_exp
        e_exp =
            Δm_r > z ? Δm_r * (TD.internal_energy_liquid(tps, T1_post) + Φ_k) : z
        if Δm_s > z
            e_exp += Δm_s * (TD.internal_energy_ice(tps, T1_post) + Φ_k)
        end
        mse1_exp = (ρa1_cur * up_fvs.mse1_fv[k] - e_exp) * inv_ρa1_exp

        up_fvs.ρa1_fv[k] = ρa1_exp
        up_fvs.mse1_fv[k] = mse1_exp
        up_fvs.qt1_fv[k] = qt1_exp
        _set4!(up_fvs.q1_fvs, k, SA.SVector{4, FT}(ql1_exp, qi1_exp, qr1_exp, qs1_exp))
        _rescale_passive_sgs!(up_fvs.passive1_fvs, k, scale_exp)
        q1_liq_exp = ql1_exp + qr1_exp
        q1_ice_exp = qi1_exp + qs1_exp
        edmf_fvs.ρ1_fv[k] = max(
            eps(FT),
            TD.air_density(tps, T1_post, p_k, qt1_exp, q1_liq_exp, q1_ice_exp),
        )
        e_int1_exp = TD.internal_energy(tps, T1_post, qt1_exp, q1_liq_exp, q1_ice_exp)
        ρe1_post_exp = ρa1_exp * (e_int1_exp + norm_sqr(uvw1) / 2 + Φ_k)
        q1_ode_eff = SA.SVector{4, FT}(
            up_res.q1_ode[1],
            up_res.q1_ode[2],
            Δm_r > z ? max(z, up_res.q1_ode[3] - Δm_r / ρa1_old) : up_res.q1_ode[3],
            Δm_s > z ? max(z, up_res.q1_ode[4] - Δm_s / ρa1_old) : up_res.q1_ode[4],
        )
        return (;
            Δm_exp_r = Δm_r,
            Δm_exp_s = Δm_s,
            q1_ode = q1_ode_eff,
            ρa1_new_eff = ρa1_exp,
            qt1_new_eff = qt1_exp,
            ρe1_post = ρe1_post_exp,
        )
    end
end

"""
    _sweep_grid_mean_update(
        tps, ρ_old, ρqt_old, ρe_old, ρq_gs_pos, ρa0_old, ρa1_old,
        q0_env, q0_ode, q0_out, q1_0, q1_ode, F_in, F_out,
        ρa1_new_eff, qt1_new_eff, ρe1_post, w0_k, uvw0, Φ_k, V_k, dt,
    )

Grid-mean update of one cell from its subdomain steps, with the environment
energy export that closes the total energy budget.

The mass and total water change by the net sedimentation flux of the two
subdomains. The condensate species change by the subdomain increments
`ρa⁰ (q0_ode - q0_env) + ρa¹ (q1_ode - q1_0)`, so that a grid-mean share that
the environment value leaves out stays in place; when that share or the zero
floor leaves `sum(ρq_new)` above `max(0, ρqt_new)`, the excess is returned to
vapor from cloud condensate (liquid and ice proportionally), then snow, then
rain. `ρq_keep` is the fraction of each species that stays condensate (one
where the cap is inactive); the sweeps scale the updraft species and the
2-moment number concentrations by it, the diagnostic grid-mean fall speeds
weight the subdomain contents by it, and `ρq0_new` is scaled by it before the
post-microphysics environment temperature inversion. The cached updraft
temperature and density are those of the uncapped species. The cell energy left after the
fluxes `F_in` enter and the updraft flux leaves, minus the updraft energy
`ρe1_post`, belongs to the environment;
`_donor_post_microphysics_temperature_and_energy_out` turns it into the environment
temperature `T0_post` and the outgoing environment flux `F_e_out_0` with
kinetic part `F_K_out_0`.

`F_in` and `F_out` hold the fluxes through the top and bottom faces: the
condensate mass fluxes `mass_1`, `mass_0` and the static-energy and
kinetic-energy fluxes `hΦ_1`, `K_1` (and `hΦ_0`, `K_0` in `F_in`).
"""
@inline function _sweep_grid_mean_update(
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
    F_in,
    F_out,
    ρa1_new_eff,
    qt1_new_eff,
    ρe1_post,
    w0_k,
    uvw0,
    Φ_k,
    V_k,
    dt,
    F_sh_in = zero(dt),
    F_sh_out = zero(dt),
    F_e_sh_in = zero(dt),
    ρq_sh_0 = zero(dt),
    ρq_sh_new = zero(dt),
    w_sh_k = zero(dt),
    F_sno_sh_in = zero(dt),
    F_sno_sh_out = zero(dt),
    F_e_sno_sh_in = zero(dt),
    ρq_sno_sh_0 = zero(dt),
    ρq_sno_sh_new = zero(dt),
    w_sno_sh_k = zero(dt),
)
    FT = typeof(dt)
    z = zero(FT)
    F_in_tot =
        F_sh_in > z ? sum(F_in.mass_1) + sum(F_in.mass_0) + F_sh_in :
        sum(F_in.mass_1) + sum(F_in.mass_0)
    if F_sno_sh_in > z
        F_in_tot += F_sno_sh_in
    end
    F_out_tot =
        F_sh_out > z ? sum(F_out.mass_1) + sum(F_out.mass_0) + F_sh_out :
        sum(F_out.mass_1) + sum(F_out.mass_0)
    if F_sno_sh_out > z
        F_out_tot += F_sno_sh_out
    end
    Δρ_sed = (dt / V_k) * (F_in_tot - F_out_tot)

    ρ_new = ρ_old + Δρ_sed
    ρqt_new = ρqt_old + Δρ_sed
    # The floor removes round-off of a fully depleted pool.
    ρq_raw =
        ρq_gs_pos .+ ρa0_old .* (q0_ode .- q0_env) .+
        ρa1_old .* (q1_ode .- q1_0)
    if (ρq_sh_new != z) | (ρq_sh_0 != z)
        ρq_raw = ρq_raw + SA.SVector{4, FT}(z, z, ρq_sh_new - ρq_sh_0, z)
    end
    if (ρq_sno_sh_new != z) | (ρq_sno_sh_0 != z)
        ρq_raw = ρq_raw + SA.SVector{4, FT}(z, z, z, ρq_sno_sh_new - ρq_sno_sh_0)
    end
    ρq_new = max.(z, ρq_raw)
    # `_cap_condensate_to_budget` returns the excess to vapor; `ρ_new`,
    # `ρqt_new`, and the energy are unchanged, while `ρq0_new` is scaled by
    # `ρq_keep` when active so the environment condensate passed to
    # `_donor_post_microphysics_temperature_and_energy_out` stays consistent with the
    # capped budget (`ρq_keep` is ones when inactive).
    ρqt_cap = max(z, ρqt_new)
    ρq_keep = ones(SA.SVector{4, FT})
    if sum(ρq_new) > ρqt_cap
        ρq_new, ρq_keep = _cap_condensate_to_budget(ρq_new, ρqt_cap)
    end

    ρa0_new = max(eps(FT), ρ_new - ρa1_new_eff)
    ρqt0_new = max(zero(FT), ρqt_new - ρa1_new_eff * qt1_new_eff)
    ρq0_base = q0_ode .* ρa0_old
    if ρq_sh_new > z
        ρq0_base = ρq0_base + SA.SVector{4, FT}(z, z, ρq_sh_new, z)
    end
    if ρq_sno_sh_new > z
        ρq0_base = ρq0_base + SA.SVector{4, FT}(z, z, z, ρq_sno_sh_new)
    end
    ρq0_new = ρq0_base .* ρq_keep
    F_e_in_tot = F_in.hΦ_1 + F_in.K_1 + F_in.hΦ_0 + F_in.K_0
    if F_e_sh_in != z
        F_e_in_tot += F_e_sh_in
    end
    if F_e_sno_sh_in != z
        F_e_in_tot += F_e_sno_sh_in
    end
    F_e_out_1 = F_out.hΦ_1 + F_out.K_1
    ρe_rem = ρe_old + (dt / V_k) * (F_e_in_tot - F_e_out_1)
    ρe0_avail = ρe_rem - ρe1_post
    m_out_sh = F_sh_out > z ? (dt / V_k) * F_sh_out : z
    m_out_sno_sh = F_sno_sh_out > z ? (dt / V_k) * F_sno_sh_out : z
    T0_post, F_e_out_0, F_K_out_0 = _donor_post_microphysics_temperature_and_energy_out(
        tps,
        ρa0_old,
        ρe0_avail,
        zero(FT),
        V_k,
        dt,
        ρa0_new,
        ρqt0_new,
        ρq0_new,
        q0_out,
        w0_k,
        uvw0,
        Φ_k,
        m_out_sh,
        w_sh_k,
        m_out_sno_sh,
        w_sno_sh_k,
    )
    F_e_out_sh =
        F_sh_out > z ?
        F_sh_out * (
            TD.internal_energy_liquid(tps, T0_post) +
            Φ_k +
            sedimentation_kinetic_energy(w_sh_k, uvw0)
        ) : z
    F_e_out_sno_sh =
        F_sno_sh_out > z ?
        F_sno_sh_out * (
            TD.internal_energy_ice(tps, T0_post) +
            Φ_k +
            sedimentation_kinetic_energy(w_sno_sh_k, uvw0)
        ) : z
    F_e_out_tot = F_sh_out > z ? F_e_out_0 + F_e_out_sh : F_e_out_0
    if F_sno_sh_out > z
        F_e_out_tot += F_e_out_sno_sh
    end
    ρe_new = ρe_rem - (dt / V_k) * F_e_out_tot
    return (;
        ρ_new, ρqt_new, ρq_new, ρq_keep, ρe_new, T0_post, F_e_out_0, F_K_out_0,
        F_e_out_1, F_e_out_sh, F_e_out_sno_sh,
    )
end

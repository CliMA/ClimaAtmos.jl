@inline _passive_sgs1_fvs(sgs1, passive_names) = unrolled_map(
    name -> Fields.field_values(MatrixFields.get_field(sgs1, name)),
    passive_names,
)

@inline function _rescale_passive_sgs!(passive_fvs, k::Int, scale)
    unrolled_foreach(passive_fvs) do χ1_fv
        @inbounds χ1_fv[k] *= scale
    end
    return nothing
end

"""
    _sweep_env_value(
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
@inline function _sweep_env_value(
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
    q1_raw = _partition_nonneg_condensates(qt1_0, q1[1], q1[2], q1[3], q1[4])
    q1_0 = _cap_updraft_pool.(q1_raw, ρq_gs_pos, ρa1_old)
    return (qt1_0, q1_0)
end

"""
    _sweep_env_water_pools(
        sgsʲs_k, turbconv_model, ρ, ρa⁰_k, ρa1_old, ρa0_old,
        ρq, ρq_gs_pos, q1_0, ρqt, qt_gs_pos, qt1_0,
    )

Environment condensate species `q0_env` (an `SVector` in the order `lcl`,
`icl`, `rai`, `sno`) and total water `qt0_env ≥ sum(q0_env)` of one cell from
`_sweep_env_value`, the environment that transport, the closures, and `ᶜT⁰`
see. `ρq` and `ρqt` are the unprojected grid-mean densities, `ρq_gs_pos` and
`qt_gs_pos` their non-negative parts, and `q1_0`, `qt1_0` the projected updraft
values.
"""
@inline function _sweep_env_water_pools(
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
    w_env = sgs_weight_function(ρa⁰_k / ρ, turbconv_model.a_half)
    q0_env = SA.SVector{4, FT}(
        _sweep_env_value(
            @name(q_lcl), ρq[1], ρ, sgsʲs_k, ρa⁰_k, w_env,
            ρq_gs_pos[1], ρa1_old, q1_0[1], ρa0_old,
        ),
        _sweep_env_value(
            @name(q_icl), ρq[2], ρ, sgsʲs_k, ρa⁰_k, w_env,
            ρq_gs_pos[2], ρa1_old, q1_0[2], ρa0_old,
        ),
        _sweep_env_value(
            @name(q_rai), ρq[3], ρ, sgsʲs_k, ρa⁰_k, w_env,
            ρq_gs_pos[3], ρa1_old, q1_0[3], ρa0_old,
        ),
        _sweep_env_value(
            @name(q_sno), ρq[4], ρ, sgsʲs_k, ρa⁰_k, w_env,
            ρq_gs_pos[4], ρa1_old, q1_0[4], ρa0_old,
        ),
    )
    qt0_env = max(
        sum(q0_env),
        _sweep_env_value(
            @name(q_tot), ρqt, ρ, sgsʲs_k, ρa⁰_k, w_env,
            qt_gs_pos, ρa1_old, qt1_0, ρa0_old,
        ),
    )
    return (q0_env, qt0_env)
end

# Environment specific humidity and air density of a condensate-free cell for
# the inert-cell fast exit shared by the 1M and 2M EDMFX sweeps.
@inline function _sweep_dry_env_state(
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
        _sweep_env_value(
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
    T_0 = FT(TD.Parameters.T_0(tps))
    cv_l = FT(TD.Parameters.cv_l(tps))
    cv_i = FT(TD.Parameters.cv_i(tps))
    e_ice_T0 = TD.internal_energy_ice(tps, T_0)

    mse1_avail = ρa1_old * mse1_old + (dt / V_k) * FhΦ_1
    m1_out = ρa1_old .* q1_out
    m1_out_liq = m1_out[1] + m1_out[3]
    m1_out_ice = m1_out[2] + m1_out[4]
    q1_liq_p = q1_int_new[1] + q1_int_new[3]
    q1_ice_p = q1_int_new[2] + q1_int_new[4]
    h_air_T0 = TD.enthalpy(
        TD.internal_energy(tps, T_0, qt1_new, q1_liq_p, q1_ice_p),
        TD.gas_constant_air(tps, qt1_new, q1_liq_p, q1_ice_p),
        T_0,
    )
    cp_m1_p = TD.cp_m(tps, qt1_new, q1_liq_p, q1_ice_p)
    H_ref =
        ρa1_new * (h_air_T0 + Φ_k) +
        sum(m1_out) * Φ_k +
        m1_out_ice * e_ice_T0
    C_h1 = muladd(
        ρa1_new,
        cp_m1_p,
        muladd(m1_out_liq, cv_l, m1_out_ice * cv_i),
    )
    T1_post = T_0 + (mse1_avail - H_ref) / max(C_h1, floatmin(FT))

    e_liq1 = TD.internal_energy_liquid(tps, T1_post)
    e_ice1 = TD.internal_energy_ice(tps, T1_post)
    v_dt = V_k / max(dt, floatmin(FT))
    F_hΦ_out_1 =
        v_dt * (
            m1_out[1] * (e_liq1 + Φ_k) +
            m1_out[2] * (e_ice1 + Φ_k) +
            m1_out[3] * (e_liq1 + Φ_k) +
            m1_out[4] * (e_ice1 + Φ_k)
        )
    F_K_out_1 =
        v_dt * (
            m1_out[1] * sedimentation_kinetic_energy(w1_k[1], uvw1) +
            m1_out[2] * sedimentation_kinetic_energy(w1_k[2], uvw1) +
            m1_out[3] * sedimentation_kinetic_energy(w1_k[3], uvw1) +
            m1_out[4] * sedimentation_kinetic_energy(w1_k[4], uvw1)
        )

    e_int1_post =
        TD.internal_energy(tps, T1_post, qt1_new, q1_liq_p, q1_ice_p)
    ρe1_post = ρa1_new * (e_int1_post + norm_sqr(uvw1) / 2 + Φ_k)
    mse1_new = (mse1_avail - (dt / V_k) * F_hΦ_out_1) * (one(FT) / ρa1_new)
    return (;
        T1_post, q1_liq_p, q1_ice_p, mse1_new, F_hΦ_out_1, F_K_out_1, ρe1_post,
    )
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
where the cap is inactive); the 2-moment sweep scales the number
concentrations by it, and the diagnostic grid-mean fall speeds weight the
subdomain contents by it. The cell energy left after
the fluxes `F_in` enter and the updraft flux leaves, minus the updraft energy
`ρe1_post`, belongs to the environment; `_donor_post_mp_temperature_and_energy_out`
turns it into the environment temperature `T0_post` and the outgoing
environment flux `F_e_out_0` with kinetic part `F_K_out_0`.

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
)
    FT = typeof(dt)
    F_in_tot = sum(F_in.mass_1) + sum(F_in.mass_0)
    F_out_tot = sum(F_out.mass_1) + sum(F_out.mass_0)
    Δρ_sed = (dt / V_k) * (F_in_tot - F_out_tot)

    z = zero(FT)
    ρ_new = ρ_old + Δρ_sed
    ρqt_new = ρqt_old + Δρ_sed
    # The floor removes round-off of a fully depleted pool.
    ρq_new = max.(
        z,
        ρq_gs_pos .+ ρa0_old .* (q0_ode .- q0_env) .+
        ρa1_old .* (q1_ode .- q1_0),
    )
    # Unprojected grid-mean condensate left out of `q0_env` (or the zero floor
    # above) can leave total condensate above `max(0, ρqt_new)`. Cap total
    # condensate at `ρqt_cap`, keeping species in reverse priority (rain, snow,
    # then cloud liquid and ice proportionally) — equivalent to returning
    # excess from cloud, snow, and rain while leaving `ρ_new`, `ρqt_new`,
    # `ρq0_new`, and energy unchanged.
    ρqt_cap = max(z, ρqt_new)
    ρq_keep = ones(SA.SVector{4, FT})
    if sum(ρq_new) > ρqt_cap
        rem = ρqt_cap

        ρq_rai_adj = min(ρq_new[3], rem)
        rem = max(z, rem - ρq_rai_adj)

        ρq_sno_adj = min(ρq_new[4], rem)
        rem = max(z, rem - ρq_sno_adj)

        ρq_cld_sum = ρq_new[1] + ρq_new[2]
        keep_cld = min(ρq_cld_sum, rem)
        scale_cld = ifelse(
            ρq_cld_sum > floatmin(FT),
            keep_cld / max(ρq_cld_sum, floatmin(FT)),
            z,
        )
        ρq_keep = SA.SVector{4, FT}(
            ifelse(keep_cld < ρq_cld_sum, scale_cld, one(FT)),
            ifelse(keep_cld < ρq_cld_sum, scale_cld, one(FT)),
            ifelse(
                ρq_rai_adj < ρq_new[3],
                ρq_rai_adj / max(ρq_new[3], floatmin(FT)),
                one(FT),
            ),
            ifelse(
                ρq_sno_adj < ρq_new[4],
                ρq_sno_adj / max(ρq_new[4], floatmin(FT)),
                one(FT),
            ),
        )
        ρq_new = SA.SVector{4, FT}(
            ifelse(keep_cld < ρq_cld_sum, ρq_new[1] * scale_cld, ρq_new[1]),
            ifelse(keep_cld < ρq_cld_sum, ρq_new[2] * scale_cld, ρq_new[2]),
            ρq_rai_adj,
            ρq_sno_adj,
        )
    end

    ρa0_new = max(eps(FT), ρ_new - ρa1_new_eff)
    ρqt0_new = max(zero(FT), ρqt_new - ρa1_new_eff * qt1_new_eff)
    ρq0_new = q0_ode .* ρa0_old
    F_e_in_tot = F_in.hΦ_1 + F_in.K_1 + F_in.hΦ_0 + F_in.K_0
    F_e_out_1 = F_out.hΦ_1 + F_out.K_1
    ρe_rem = ρe_old + (dt / V_k) * (F_e_in_tot - F_e_out_1)
    ρe0_avail = ρe_rem - ρe1_post
    T0_post, F_e_out_0, F_K_out_0 = _donor_post_mp_temperature_and_energy_out(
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
    )
    ρe_new = ρe_rem - (dt / V_k) * F_e_out_0
    return (;
        ρ_new, ρqt_new, ρq_new, ρq_keep, ρe_new, T0_post, F_e_out_0, F_K_out_0,
        F_e_out_1,
    )
end

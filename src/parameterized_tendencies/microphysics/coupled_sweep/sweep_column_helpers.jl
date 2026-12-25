"""
    sedimentation_kinetic_energy(w, uvw)

Return the specific kinetic energy `|uvw - w ẑ|² / 2` [J/kg] of a species that
falls at terminal velocity `w` [m/s] through air moving with the `UVWVector`
`uvw` [m/s].
"""
@inline sedimentation_kinetic_energy(w, uvw) =
    norm_sqr(Geometry.UVWVector(0, 0, -w) + uvw) / 2

"""
    _exponential_sedimentation_step(x, Δx_in, z)

Exact exponential integration of `dx/dt = S_in - D x` over `dt` with
`Δx_in = S_in * dt` and `z = D * dt`. Returns `(; x_new, x_mean, x_out)`:

  - `x_new = exp(-z) x + φ₁(-z) Δx_in`: end-of-step value,
  - `x_mean = φ₁(-z) x + φ₂(-z) Δx_in`: step-mean value,
  - `x_out = z * x_mean`: amount leaving through the bottom face (`D ∫ x dt`).
"""
@inline function _exponential_sedimentation_step(x, Δx_in, z)
    (e, φ₁, φ₂) = EI.exp_phi1_phi2_neg(z)
    x_mean = muladd(x, φ₁, Δx_in * φ₂)
    return (; x_new = muladd(e, x, φ₁ * Δx_in), x_mean, x_out = z * x_mean)
end

# Whether a cell holds no active condensate (allowing precipitation below
# `q_precip_tol`) and receives no sedimentation inflow from above.
@inline function _is_empty_condensate_and_inflow(
    q::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    q_precip_tol::FT,
) where {FT}
    z = zero(FT)
    return (q[1] <= z) &
           (q[2] <= z) &
           (q[3] <= q_precip_tol) &
           (q[4] <= q_precip_tol) &
           (S_in[1] <= z) &
           (S_in[2] <= z) &
           (S_in[3] <= z) &
           (S_in[4] <= z)
end

# Whether clear-air vapor `q_vap` is at or below saturation (`strict = false`)
# or strictly below saturation (`strict = true`, guarding `q_vap / q_sat < 1`
# so `TD.supersaturation < 0`). With `IncludeIce`, saturation is over ice below
# freezing and over liquid at or above freezing; otherwise over liquid.
@inline function _is_subsaturated_clear_air(
    tps,
    ρ::FT,
    T,
    q_vap,
    ::Val{IncludeIce},
    strict::Bool,
) where {FT, IncludeIce}
    q_sat = if IncludeIce && (T < FT(TD.Parameters.T_freeze(tps)))
        TD.q_vap_saturation(tps, T, ρ, TD.Ice())
    else
        TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
    end
    return strict ?
           (q_vap < q_sat) & (q_vap / max(q_sat, floatmin(FT)) < one(FT)) :
           (q_vap <= q_sat)
end

"""
    _partition_nonnegative_condensates(q_tot, q_lcl, q_icl, q_rai, q_sno)

Non-negative condensate contents `SVector(q_lcl, q_icl, q_rai, q_sno)` whose
sum is at most the non-negative part of `q_tot`: negative contents are set to
zero, and the four are scaled by a common factor where their sum exceeds the
total water.
"""
@inline function _partition_nonnegative_condensates(
    q_tot_raw,
    q_lcl_raw,
    q_icl_raw,
    q_rai_raw,
    q_sno_raw,
)
    FT = typeof(q_tot_raw)
    q_tot_pos = max(zero(FT), q_tot_raw)
    q_lcl = max(zero(FT), q_lcl_raw)
    q_icl = max(zero(FT), q_icl_raw)
    q_rai = max(zero(FT), q_rai_raw)
    q_sno = max(zero(FT), q_sno_raw)
    q_sum = q_lcl + q_icl + q_rai + q_sno
    scale = ifelse(
        q_sum > q_tot_pos,
        q_tot_pos / max(q_sum, floatmin(FT)),
        one(FT),
    )
    return SA.SVector{4, FT}(
        q_lcl * scale,
        q_icl * scale,
        q_rai * scale,
        q_sno * scale,
    )
end

# Specific internal energy [J/kg] of air with the specific total energy `e_tot`,
# the velocity `uvw`, and the geopotential `Φ`.
@inline _internal_energy_from_total(e_tot, uvw, Φ) = e_tot - norm_sqr(uvw) / 2 - Φ

"""
    _grid_mean_cell_thermo(
        tps, ρe_tot, inv_ρ, uvw, Φ, q_tot, ρq_lcl, ρq_icl, ρq_rai, ρq_sno,
    )

Condensate contents and temperature of a grid-mean cell, as `(; q, T)`, from
its total energy `ρe_tot`, inverse density `inv_ρ`, velocity `uvw`,
geopotential `Φ`, total water `q_tot`, and condensate densities. `q` is the
`_partition_nonnegative_condensates` of `q_tot` and the specific condensates. `T` is
the temperature at the non-negative part of `q_tot`, with cloud liquid and rain
as liquid and cloud ice and snow as ice.
"""
@inline function _grid_mean_cell_thermo(
    tps, ρe_tot, inv_ρ, uvw, Φ, q_tot, ρq_lcl, ρq_icl, ρq_rai, ρq_sno,
)
    q = _partition_nonnegative_condensates(
        q_tot, ρq_lcl * inv_ρ, ρq_icl * inv_ρ, ρq_rai * inv_ρ, ρq_sno * inv_ρ,
    )
    e_int = _internal_energy_from_total(ρe_tot * inv_ρ, uvw, Φ)
    T = TD.air_temperature(
        tps, e_int, max(zero(q_tot), q_tot), q[1] + q[3], q[2] + q[4],
    )
    return (; q, T)
end

# Set level `k` of the four columns `cols`, ordered `(lcl, icl, rai, sno)`, to
# the components of `v`.
Base.@propagate_inbounds @inline function _set4!(cols::NTuple{4, Any}, k, v)
    cols[1][k] = v[1]
    cols[2][k] = v[2]
    cols[3][k] = v[3]
    cols[4][k] = v[4]
    return nothing
end

# Multiply level `k` of the four columns `cols` by the components of `v`.
Base.@propagate_inbounds @inline function _scale4!(cols::NTuple{4, Any}, k, v)
    cols[1][k] *= v[1]
    cols[2][k] *= v[2]
    cols[3][k] *= v[3]
    cols[4][k] *= v[4]
    return nothing
end

# Air heat capacity at constant volume (`FixedDensityEnergy`) or pressure
# (`FixedPressureEnthalpy`).
@inline _heat_capacity(::MS.FixedDensityEnergy, tps, q_tot, q_liq, q_ice) =
    TD.cv_m(tps, q_tot, q_liq, q_ice)
@inline _heat_capacity(::MS.FixedPressureEnthalpy, tps, q_tot, q_liq, q_ice) =
    TD.cp_m(tps, q_tot, q_liq, q_ice)

# Reference-temperature specific air energy for
# `_post_microphysics_temperature_and_fluxes`: internal energy plus air kinetic energy
# under `FixedDensityEnergy`, enthalpy under `FixedPressureEnthalpy`.
@inline _post_microphysics_air_reference_energy(
    ::MS.FixedDensityEnergy,
    tps,
    T_0,
    q_tot,
    q_liq,
    q_ice,
    uvw_air,
) = TD.internal_energy(tps, T_0, q_tot, q_liq, q_ice) + norm_sqr(uvw_air) / 2

@inline _post_microphysics_air_reference_energy(
    ::MS.FixedPressureEnthalpy,
    tps,
    T_0,
    q_tot,
    q_liq,
    q_ice,
    uvw_air,
) = TD.enthalpy(
    TD.internal_energy(tps, T_0, q_tot, q_liq, q_ice),
    TD.gas_constant_air(tps, q_tot, q_liq, q_ice),
    T_0,
)

# Shared algebraic balance closing the post-microphysics temperature `T_k` and
# outgoing static-energy (`F_hΦ_out`) and kinetic-energy (`F_K_out`) fluxes
# under `FixedDensityEnergy` (grid mean / environment `ρe_tot` balance) or
# `FixedPressureEnthalpy` (updraft `ρa mse` balance).
@inline function _post_microphysics_temperature_and_fluxes(
    constraint,
    tps,
    E_avail,
    ρ_old,
    ρ_new,
    q_tot_post,
    q_liq_post,
    q_ice_post,
    q_out::SA.SVector{4},
    w_sed::SA.SVector{4},
    uvw_air,
    Φ_k,
    V_k,
    dt,
    m_out_sh = zero(ρ_old),
    w_sh = zero(ρ_old),
    m_out_sno_sh = zero(ρ_old),
    w_sno_sh = zero(ρ_old),
)
    FT = typeof(ρ_old)
    T_0 = FT(TD.Parameters.T_0(tps))
    cv_l = FT(TD.Parameters.cv_l(tps))
    cv_i = FT(TD.Parameters.cv_i(tps))
    e_liq_T0 = TD.internal_energy_liquid(tps, T_0)
    e_ice_T0 = TD.internal_energy_ice(tps, T_0) # `-e_int_i0`

    e_air_T0 = _post_microphysics_air_reference_energy(
        constraint, tps, T_0, q_tot_post, q_liq_post, q_ice_post, uvw_air,
    )
    c_air = _heat_capacity(constraint, tps, q_tot_post, q_liq_post, q_ice_post)
    m_out = ρ_old .* q_out
    m_out_tot = sum(m_out)
    has_sh = m_out_sh > zero(FT)
    has_sno_sh = m_out_sno_sh > zero(FT)
    if (m_out_tot <= zero(FT)) & !(has_sh | has_sno_sh)
        E_ref_T0 = ρ_new * (e_air_T0 + Φ_k)
        T_k = T_0 + (E_avail - E_ref_T0) / max(ρ_new * c_air, floatmin(FT))
        return (; T_k, F_hΦ_out = zero(FT), F_K_out = zero(FT))
    end
    m_out_liq = m_out[1] + m_out[3]
    m_out_ice = m_out[2] + m_out[4]
    sum_mK =
        m_out[1] * sedimentation_kinetic_energy(w_sed[1], uvw_air) +
        m_out[2] * sedimentation_kinetic_energy(w_sed[2], uvw_air) +
        m_out[3] * sedimentation_kinetic_energy(w_sed[3], uvw_air) +
        m_out[4] * sedimentation_kinetic_energy(w_sed[4], uvw_air)

    m_out_tot_bal = has_sh ? m_out_tot + m_out_sh : m_out_tot
    m_out_tot_bal = has_sno_sh ? m_out_tot_bal + m_out_sno_sh : m_out_tot_bal
    m_out_liq_bal = has_sh ? m_out_liq + m_out_sh : m_out_liq
    m_out_ice_bal = has_sno_sh ? m_out_ice + m_out_sno_sh : m_out_ice
    sum_mK_bal =
        has_sh ? sum_mK + m_out_sh * sedimentation_kinetic_energy(w_sh, uvw_air) :
        sum_mK
    sum_mK_bal =
        has_sno_sh ?
        sum_mK_bal +
        m_out_sno_sh * sedimentation_kinetic_energy(w_sno_sh, uvw_air) :
        sum_mK_bal
    ke_in_balance = constraint isa MS.FixedDensityEnergy ? sum_mK_bal : zero(FT)
    E_ref_T0 =
        ρ_new * (e_air_T0 + Φ_k) +
        m_out_tot_bal * Φ_k +
        ke_in_balance +
        m_out_liq_bal * e_liq_T0 +
        m_out_ice_bal * e_ice_T0
    C_tot = muladd(ρ_new, c_air, muladd(m_out_liq_bal, cv_l, m_out_ice_bal * cv_i))
    T_k = T_0 + (E_avail - E_ref_T0) / max(C_tot, floatmin(FT))

    e_int_liq = TD.internal_energy_liquid(tps, T_k)
    e_int_ice = TD.internal_energy_ice(tps, T_k)
    scale_flux = V_k / max(dt, floatmin(FT))
    F_hΦ_out =
        scale_flux *
        (m_out_liq * (e_int_liq + Φ_k) + m_out_ice * (e_int_ice + Φ_k))
    F_K_out = scale_flux * sum_mK
    return (; T_k, F_hΦ_out, F_K_out)
end

"""
    _donor_post_microphysics_temperature_and_energy_out(
        tps, ρ_old, ρe_tot_old, F_e_in, V_k, dt,
        ρ_new, ρq_tot_new, ρq_new, q_out, w_sed, uvw_air, Φ_k,
    )

Diagnose the post-microphysics donor-cell temperature `T_k` and bottom-face
sedimentation energy export `F_e_out` (`J s⁻¹` integrated over the bottom-face
area element `A_bot`, so `F_e_out / A_bot` has units `W m⁻²`) so that outgoing
condensate mass `m_out,s = ρ_old * q_out,s` leaves cell `k` carrying
`e_int,s(T_k) + Φ_k + K_s` while `ρe_tot_new = ρe_tot_old + (dt / V_k) (F_e_in - F_e_out)`
matches `TD.internal_energy(tps, T_k, ...)` of the remaining moist air.
`K_s = sedimentation_kinetic_energy(w_sed,s, uvw_air)` uses the fall speed of
the cell's own pool. Returns `(T_k, F_e_out, F_K_out)`, where `F_K_out` is the
kinetic-energy part `Σ_s m_out,s K_s` of `F_e_out`.
"""
@inline function _donor_post_microphysics_temperature_and_energy_out(
    tps,
    ρ_old,
    ρe_tot_old,
    F_e_in,
    V_k,
    dt,
    ρ_new,
    ρq_tot_new,
    ρq_new::SA.SVector{4},
    q_out::SA.SVector{4},
    w_sed::SA.SVector{4},
    uvw_air,
    Φ_k,
    m_out_sh = zero(ρ_old),
    w_sh = zero(ρ_old),
    m_out_sno_sh = zero(ρ_old),
    w_sno_sh = zero(ρ_old),
)
    FT = typeof(ρ_old)
    inv_ρ_new = one(FT) / max(ρ_new, floatmin(FT))
    q_tot_post = max(zero(FT), ρq_tot_new * inv_ρ_new)
    q_liq_post = max(zero(FT), (ρq_new[1] + ρq_new[3]) * inv_ρ_new)
    q_ice_post = max(zero(FT), (ρq_new[2] + ρq_new[4]) * inv_ρ_new)
    E_avail = ρe_tot_old + (dt / V_k) * F_e_in
    (; T_k, F_hΦ_out, F_K_out) = _post_microphysics_temperature_and_fluxes(
        MS.FixedDensityEnergy(),
        tps,
        E_avail,
        ρ_old,
        ρ_new,
        q_tot_post,
        q_liq_post,
        q_ice_post,
        q_out,
        w_sed,
        uvw_air,
        Φ_k,
        V_k,
        dt,
        m_out_sh,
        w_sh,
        m_out_sno_sh,
        w_sno_sh,
    )
    return (T_k, F_hΦ_out + F_K_out, F_K_out)
end

"""
    _cap_condensate_to_budget(q, budget)

Cap the condensate vector `(q_lcl, q_icl, q_rai, q_sno)` so that its sum is at
most `max(0, budget)`. The budget goes to rain first, then to snow, then to
cloud liquid and ice in proportion. Returns `(q_capped, keep_fractions)`.
"""
@inline function _cap_condensate_to_budget(
    q::SA.SVector{4, FT},
    budget::FT,
) where {FT}
    z = zero(FT)
    o = one(FT)
    rem = max(z, budget)
    q_rai_adj = min(q[3], rem)
    rem = max(z, rem - q_rai_adj)

    q_sno_adj = min(q[4], rem)
    rem = max(z, rem - q_sno_adj)

    q_cld_sum = q[1] + q[2]
    keep_cld = min(q_cld_sum, rem)
    scale_cld = ifelse(
        q_cld_sum > floatmin(FT),
        keep_cld / max(q_cld_sum, floatmin(FT)),
        z,
    )
    q_capped = SA.SVector{4, FT}(
        ifelse(keep_cld < q_cld_sum, q[1] * scale_cld, q[1]),
        ifelse(keep_cld < q_cld_sum, q[2] * scale_cld, q[2]),
        q_rai_adj,
        q_sno_adj,
    )
    q_keep = SA.SVector{4, FT}(
        ifelse(keep_cld < q_cld_sum, scale_cld, o),
        ifelse(keep_cld < q_cld_sum, scale_cld, o),
        ifelse(q_rai_adj < q[3], q_rai_adj / max(q[3], floatmin(FT)), o),
        ifelse(q_sno_adj < q[4], q_sno_adj / max(q[4], floatmin(FT)), o),
    )
    return (q_capped, q_keep)
end

# Surface fluxes of rain, snow, and energy, as an `SVector`, from the mass
# fluxes `F_mass` of the four species and the energy flux `F_e` that leave the
# bottom face of area element `A_bot`. Cloud liquid falls out as rain and cloud
# ice as snow; fluxes into the surface are negative.
@inline function _surface_fluxes(F_mass, F_e, A_bot)
    FT = typeof(A_bot)
    inv_A_sfc = one(FT) / max(A_bot, floatmin(FT))
    return SA.SVector{3, FT}(
        -(F_mass[1] + F_mass[3]) * inv_A_sfc,
        -(F_mass[2] + F_mass[4]) * inv_A_sfc,
        -F_e * inv_A_sfc,
    )
end

# Set the surface rain, snow, and energy fluxes of a column to `v[1]`, `v[2]`,
# and `v[3]`.
@inline function _write_surface!(sfc_col, v)
    @inbounds begin
        sfc_col.rain[] = v[1]
        sfc_col.snow[] = v[2]
        sfc_col.energy[] = v[3]
    end
    return nothing
end

# Set the surface updraft, environment, and protected-shaft precipitation
# fluxes of a column from bottom-face outflows `F1`, `F0`, and `F_sh` across
# area element `A_bot` (upward-positive, negative on precip).
@inline function _write_surface_partition!(sfc_col, F0, F1, F_sh, A_bot)
    FT = typeof(A_bot)
    inv_A = -one(FT) / max(A_bot, floatmin(FT))
    if !(sfc_col.up_precip isa Tuple)
        @inbounds sfc_col.up_precip[] = sum(F1) * inv_A
    end
    if !(sfc_col.env_precip isa Tuple)
        @inbounds sfc_col.env_precip[] = sum(F0) * inv_A
    end
    if !(sfc_col.shaft_precip isa Tuple)
        @inbounds sfc_col.shaft_precip[] = sum(F_sh) * inv_A
    end
    return nothing
end

# Geometry fields and surface precipitation flux fields of the column sweeps.
@inline _sweep_geometry(Y, p) = (;
    ᶜlg = Fields.local_geometry_field(Y.c),
    ᶠlg = Fields.local_geometry_field(Y.f),
    p.core.ᶠ∂ξ³∂x³,
    p.core.ᶜΦ,
)
@inline _sweep_surface(p) = (;
    rain = p.precomputed.surface_rain_flux,
    snow = p.precomputed.surface_snow_flux,
    energy = p.precomputed.col_integrated_precip_energy_tendency,
)
@inline _sweep_surface_1m(p) = (;
    _sweep_surface(p)...,
    up_precip = hasproperty(p.precomputed, :surface_updraft_precip_flux) ?
                p.precomputed.surface_updraft_precip_flux : (),
    env_precip = hasproperty(p.precomputed, :surface_env_precip_flux) ?
                 p.precomputed.surface_env_precip_flux : (),
    shaft_precip = hasproperty(p.precomputed, :surface_shaft_precip_flux) ?
                   p.precomputed.surface_shaft_precip_flux : (),
)

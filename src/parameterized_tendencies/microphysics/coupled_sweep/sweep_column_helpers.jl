"""
    _partition_nonneg_condensates(q_tot, q_lcl, q_icl, q_rai, q_sno)

Non-negative condensate contents `SVector(q_lcl, q_icl, q_rai, q_sno)` whose
sum is at most the non-negative part of `q_tot`: negative contents are set to
zero, and the four are scaled by a common factor where their sum exceeds the
total water.
"""
@inline function _partition_nonneg_condensates(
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

"""
    _donor_post_mp_temperature_and_energy_out(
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
@inline function _donor_post_mp_temperature_and_energy_out(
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
)
    FT = typeof(ρ_old)
    T_0 = FT(TD.Parameters.T_0(tps))
    cv_l = FT(TD.Parameters.cv_l(tps))
    cv_i = FT(TD.Parameters.cv_i(tps))
    e_ice_T0 = TD.internal_energy_ice(tps, T_0) # `-e_int_i0`

    inv_ρ_new = one(FT) / max(ρ_new, floatmin(FT))
    q_tot_post = max(zero(FT), ρq_tot_new * inv_ρ_new)
    q_liq_post = max(zero(FT), (ρq_new[1] + ρq_new[3]) * inv_ρ_new)
    q_ice_post = max(zero(FT), (ρq_new[2] + ρq_new[4]) * inv_ρ_new)

    e_int_air_T0 =
        TD.internal_energy(tps, T_0, q_tot_post, q_liq_post, q_ice_post)
    cv_m_post = TD.cv_m(tps, q_tot_post, q_liq_post, q_ice_post)
    K_air = norm_sqr(uvw_air) / 2

    m_out = ρ_old .* q_out
    if (m_out[1] + m_out[2] + m_out[3] + m_out[4]) <= zero(FT)
        E_total = ρe_tot_old + (dt / V_k) * F_e_in
        E_ref_T0 = ρ_new * (e_int_air_T0 + K_air + Φ_k)
        C_tot = ρ_new * cv_m_post
        T_k = T_0 + (E_total - E_ref_T0) / max(C_tot, floatmin(FT))
        return (T_k, zero(FT), zero(FT))
    end
    m_out_liq = m_out[1] + m_out[3]
    m_out_ice = m_out[2] + m_out[4]

    K_lcl = sedimentation_kinetic_energy(w_sed[1], uvw_air)
    K_icl = sedimentation_kinetic_energy(w_sed[2], uvw_air)
    K_rai = sedimentation_kinetic_energy(w_sed[3], uvw_air)
    K_sno = sedimentation_kinetic_energy(w_sed[4], uvw_air)

    mech_out =
        m_out[1] * (Φ_k + K_lcl) +
        m_out[2] * (Φ_k + K_icl) +
        m_out[3] * (Φ_k + K_rai) +
        m_out[4] * (Φ_k + K_sno)

    E_total = ρe_tot_old + (dt / V_k) * F_e_in
    E_ref_T0 =
        ρ_new * (e_int_air_T0 + K_air + Φ_k) + mech_out + m_out_ice * e_ice_T0
    C_tot = muladd(ρ_new, cv_m_post, muladd(m_out_liq, cv_l, m_out_ice * cv_i))
    T_k = T_0 + (E_total - E_ref_T0) / max(C_tot, floatmin(FT))

    e_int_liq = TD.internal_energy_liquid(tps, T_k)
    e_int_ice = TD.internal_energy_ice(tps, T_k)
    e_lcl = e_int_liq + Φ_k + K_lcl
    e_icl = e_int_ice + Φ_k + K_icl
    e_rai = e_int_liq + Φ_k + K_rai
    e_sno = e_int_ice + Φ_k + K_sno

    scale_flux = V_k / max(dt, floatmin(FT))
    F_e_out =
        scale_flux * (
            m_out[1] * e_lcl +
            m_out[2] * e_icl +
            m_out[3] * e_rai +
            m_out[4] * e_sno
        )
    F_K_out =
        scale_flux * (
            m_out[1] * K_lcl +
            m_out[2] * K_icl +
            m_out[3] * K_rai +
            m_out[4] * K_sno
        )
    return (T_k, F_e_out, F_K_out)
end

# Temperature limits of the deposition nucleation of cloud ice, as keyword
# arguments of `CMNe.INP_limiter`; empty for formation options without them.
@inline function _ice_dep_limits(
    opt::CMP.TemperatureDependentIceNumber,
    mp::CMP.Microphysics1MParams,
)
    fit = CMP.process_params(mp, opt)
    return (; fit.T_dep_max, fit.T_vap_nuc)
end
@inline _ice_dep_limits(_, _) = (;)

# Temperature of homogeneous freezing, below which cloud liquid does not form;
# `-Inf` for formation options without it.
@inline _liq_hom_temp(
    opt::CMP.CloudLiquidFormation,
    mp::CMP.Microphysics1MParams,
    ::Type{FT},
) where {FT} = CMP.process_params(mp, opt).T_hom
@inline _liq_hom_temp(_, _, ::Type{FT}) where {FT} = FT(-Inf)

# Rate per unit vapor excess [1/s] of a cloud condensate that relaxes toward
# saturation with the timescale `τ` and the latent-heat factor `Γ_cm`. It is
# zero for an infinite timescale and where the scheme gives no source `S` for
# an excess `δ` beyond the round-off tolerance `tol`.
@inline function _cloud_relax_coeff(S, τ, Γ_cm, δ, tol)
    FT = typeof(S)
    τ_c = clamp(τ, eps(FT), floatmax(FT))
    c = ifelse(τ < floatmax(FT), one(FT) / (τ_c * Γ_cm), zero(FT))
    off = (S == zero(FT)) & (abs(δ) > tol)
    return ifelse(off, zero(FT), c)
end

# post_processing/scm_literature_references.jl
#
# Digitized multi-model LES / CRM reference profiles and water-path statistics
# from the intercomparison literature for cases without PyCLES NetCDF datasets:
#
#   - ISDAC: Ovchinnikov et al. (2014), J. Adv. Model. Earth Syst., 6, 223–248,
#     doi:10.1002/2013MS000282. Values represent the 11-model LES ensemble mean
#     and standard deviation for the baseline mixed-phase simulation (`ice1`,
#     target ice concentration Ni0 = 1 L⁻¹), with profiles averaged over hours 6–8
#     (Figures 1, 2, 3b, 3c, 5, 7, 8, 18, Section 3, and Appendix A).
#
#   - MPACE: Klein et al. (2009), Q. J. R. Meteorol. Soc., 135, 979–1002,
#     doi:10.1002/qj.416. Values represent the 9-model cloud-resolving model (CRM)
#     ensemble median and interquartile half-spread (25th–75th percentile) for
#     Case B averaged over hours 4–12 (Figures 4, 8, 9, 11, and Table 4; note
#     Table 3 in Klein et al. reports observations rather than model output).
#
#   - GATE_III: Khairoutdinov et al. (2009), J. Adv. Model. Earth Syst., 1,
#     Art. #15, doi:10.3894/JAMES.2009.1.15. Values represent the 100 m
#     horizontal-spacing Giga-LES benchmark (`BASE`, 2048 × 2048 × 256) averaged
#     over the quasi-equilibrium deep-convection window of hours 12–24, with
#     shading indicating half the spread across the 100–1600 m horizontal
#     grid-spacing sensitivity suite (Figures 1, 3, 11, 12, and 13).
#
#   - RCEMIP: Wing et al. (2018), Geosci. Model Dev., 11, 793–813,
#     doi:10.5194/gmd-11-793-2018, and Wing et al. (2020), J. Adv. Model. Earth
#     Syst., 12, e2020MS002138, doi:10.1029/2020MS002138. Values represent the
#     42-simulation multi-model ensemble mean and interquartile spread
#     (25th–75th percentile) for the unaggregated `RCE_small300` configuration
#     at fixed SST = 300 K (Figures 7a, 8a, 9a, 10a, 11a, 11c, Section 4, and
#     Table A1). Both the RCEMIP CRM ensemble and `prognostic_edmfx_rcemip_column.yml`
#     run for 100 days and average stationary RCE over days 75–100 (hours
#     1800–2400).
#
# Condensate grouping flags:
#   - `combine_ice_snow = true` (ISDAC, MPACE): paper reports total ice
#     (q_i + q_s / IWP + SWP) without separating suspended cloud ice from snow;
#     `edmf_scm_intercomparison.jl` plots ClimaAtmos q_i and q_s (IWP and SWP)
#     on one panel and compares their sum against the paper on the adjacent panel.
#   - `combine_liq_ice = true` (GATE_III, RCEMIP): paper reports horizontal-mean
#     non-precipitating cloud condensate (q_l + q_i) as a single profile while
#     excluding rain and snow; `edmf_scm_intercomparison.jl` plots ClimaAtmos
#     q_l and q_i (and LWP and IWP) on one panel, compares their sum q_l + q_i
#     (and LWP + IWP) against the paper on the adjacent panel, groups ClimaAtmos
#     RWP and SWP together, and compares surface precipitation (PREC) on the
#     fourth bottom-row panel.
#   - `plot_rh_liq = true` (GATE_III): replaces the Row 1 `q_t` panel with
#     relative humidity wrt liquid water (`RH_l (%)`, Fig. 11c).
#   - `plot_precip_flux = true` (GATE_III): groups ClimaAtmos `q_r` and `q_s`
#     profiles on one panel and compares vertical precipitation sedimentation
#     flux (`P (mm/day)`, Fig. 11d) on the adjacent panel.

import ClimaAtmos as CA
import ClimaAtmos: TD
import ClimaAtmos.AtmosphericProfilesLibrary as APL

function _interp1d(xk::AbstractVector, yk::AbstractVector, xq::AbstractVector)
    @assert length(xk) == length(yk)
    @assert issorted(xk)
    yq = similar(xq, Float64)
    for (j, x) in enumerate(xq)
        if x <= xk[1]
            yq[j] = Float64(yk[1])
        elseif x >= xk[end]
            yq[j] = Float64(yk[end])
        else
            i = searchsortedlast(xk, x)
            i = clamp(i, 1, length(xk) - 1)
            w = (x - xk[i]) / (xk[i + 1] - xk[i])
            yq[j] = Float64((1 - w) * yk[i] + w * yk[i + 1])
        end
    end
    return yq
end

# Convert a reference temperature `T_prof` [K] and relative humidity `rh_prof`
# [0–1] profile (with spread `rh_sig` and non-precipitating condensate
# `q_cond_g_kg` [g/kg]) into total water `qt` [g/kg] and potential temperature
# `thetali` [K] via hydrostatic integration and `Thermodynamics.jl`.
function _hydrostatic_qt_and_theta(
    z::AbstractVector,
    T_prof::AbstractVector,
    rh_prof::AbstractVector,
    rh_sig::AbstractVector,
    q_cond_g_kg::AbstractVector;
    p_0::Real,
    T_sig::Union{AbstractVector, Nothing} = nothing,
    ice_below_freezing::Bool = false,
    grav_override::Union{Real, Nothing} = nothing,
)
    tps = CA.Parameters.thermodynamics_params(CA.ClimaAtmosParameters(Float64))
    grav = isnothing(grav_override) ? TD.Parameters.grav(tps) : Float64(grav_override)
    T_freeze = TD.Parameters.T_freeze(tps)

    n = length(z)
    p_prof = zeros(Float64, n)
    ρ_prof = zeros(Float64, n)
    qt_kg = zeros(Float64, n)
    qt_s = zeros(Float64, n)

    p_prof[1] = Float64(p_0)
    phase1 = (ice_below_freezing && T_prof[1] < T_freeze) ? TD.Ice() : TD.Liquid()
    qt1 = q_cond_g_kg[1] * 1e-3
    for _ in 1:3
        ρ1 = TD.air_density(tps, T_prof[1], p_prof[1], qt1, 0.0, 0.0)
        qs1 = TD.q_vap_saturation(tps, T_prof[1], ρ1, phase1)
        qt1 = rh_prof[1] * qs1 + q_cond_g_kg[1] * 1e-3
    end
    ρ_prof[1] = TD.air_density(tps, T_prof[1], p_prof[1], qt1, 0.0, 0.0)
    qt_kg[1] = qt1
    qt_s[1] = rh_sig[1] * TD.q_vap_saturation(tps, T_prof[1], ρ_prof[1], phase1) * 1e3

    for i in 2:n
        dz = z[i] - z[i - 1]
        phase = (ice_below_freezing && T_prof[i] < T_freeze) ? TD.Ice() : TD.Liquid()
        RmT_prev = p_prof[i - 1] / ρ_prof[i - 1]
        pg = p_prof[i - 1] * exp(-grav * dz / RmT_prev)
        qi_tot = qt_kg[i - 1]
        for _ in 1:3
            ρi = TD.air_density(tps, T_prof[i], pg, qi_tot, 0.0, 0.0)
            qsi = TD.q_vap_saturation(tps, T_prof[i], ρi, phase)
            qi_tot = rh_prof[i] * qsi + q_cond_g_kg[i] * 1e-3
            ρi = TD.air_density(tps, T_prof[i], pg, qi_tot, 0.0, 0.0)
            RmT_mid = 0.5 * (RmT_prev + pg / ρi)
            pg = p_prof[i - 1] * exp(-grav * dz / RmT_mid)
        end
        p_prof[i] = pg
        ρ_prof[i] = TD.air_density(tps, T_prof[i], pg, qi_tot, 0.0, 0.0)
        qt_kg[i] = qi_tot
        qt_s[i] = rh_sig[i] * TD.q_vap_saturation(tps, T_prof[i], ρ_prof[i], phase) * 1e3
    end

    thetali = [
        TD.potential_temperature(tps, T_prof[i], ρ_prof[i], qt_kg[i], 0.0, 0.0) for
        i in 1:n
    ]
    thetali_s = if isnothing(T_sig)
        fill(0.5, n)
    else
        [
            begin
                Tp = T_prof[i] + T_sig[i]
                ρp = TD.air_density(tps, Tp, p_prof[i], qt_kg[i], 0.0, 0.0)
                TD.potential_temperature(tps, Tp, ρp, qt_kg[i], 0.0, 0.0) - thetali[i]
            end for i in 1:n
        ]
    end
    return qt_kg .* 1e3, qt_s, thetali, thetali_s
end

function literature_reference(case_name::AbstractString)
    cname = uppercase(strip(case_name))
    if cname == "ISDAC"
        return _isdac_literature_reference()
    elseif cname == "MPACE"
        return _mpace_literature_reference()
    elseif cname == "GATE_III"
        return _gate_iii_literature_reference()
    elseif cname == "RCEMIP"
        return _rcemip_literature_reference()
    else
        return nothing
    end
end

function _isdac_literature_reference()
    # Plotting vertical grid: 0 to 2500 m (matches prognostic_edmfx_isdac_column.yml).
    # Note: the 3D LES domain in Ovchinnikov et al. (2014) extends to 1.5 km
    # (Section 2.1), with Newtonian scalar nudging toward `ISDAC_θ_liq_ice` and
    # `ISDAC_q_tot` starting at 1200 m and ramping to 1/3600 s⁻¹ above 1500 m
    # (Appendix A3). Above the inversion (z ≥ 850 m), θ_l and q_t are evaluated
    # directly from `APL.ISDAC_θ_liq_ice` and `APL.ISDAC_q_tot`.
    z = collect(0.0:25.0:2500.0)

    θ_init = APL.ISDAC_θ_liq_ice(Float64)
    qt_init = APL.ISDAC_q_tot(Float64)
    u_init = APL.ISDAC_u(Float64)
    v_init = APL.ISDAC_v(Float64)

    # 1. Liquid-ice potential temperature θ_l (K) — Ovchinnikov et al. (2014),
    #    Section 3.1, Fig. 1a, and Appendix A1. By hours 6–8, radiative cooling
    #    drives a well-mixed boundary layer from the surface to the inversion base
    #    at z ≈ 825 m (θ_l ≈ 264.5 ± 0.3 K); above 850 m we evaluate the exact
    #    curved initial/nudging sounding `APL.ISDAC_θ_liq_ice`.
    thetali = [
        zi <= 800.0 ? 264.5 :
        zi < 850.0 ? 264.5 + (θ_init(850.0) - 264.5) * (zi - 800.0) / 50.0 :
        θ_init(zi) for zi in z
    ]
    z_th_sig = [0.0, 800.0, 825.0, 850.0, 1200.0, 1500.0, 2500.0]
    th_sig = [0.30, 0.30, 0.45, 0.15, 0.10, 0.0, 0.0]

    # 2. Total water specific humidity q_t (g/kg) — Fig. 1b, Fig. 2, Appendix A1.
    qt = [
        zi <= 800.0 ? 1.49 :
        zi < 850.0 ? 1.49 + (qt_init(850.0) * 1e3 - 1.49) * (zi - 800.0) / 50.0 :
        qt_init(zi) * 1e3 for zi in z
    ]
    z_qt_sig = [0.0, 800.0, 825.0, 850.0, 1200.0, 1500.0, 2500.0]
    qt_sig = [0.04, 0.04, 0.06, 0.02, 0.02, 0.0, 0.0]

    # 3. Liquid cloud water mixing ratio q_l (g/kg) — Fig. 2a & Fig. 5 (`ice1`
    #    hours 6–8). Near-adiabatic linear increase from cloud base (515 ± 35 m)
    #    to cloud top (825 ± 10 m), integrating to LWP ≈ 45.5 g/m².
    z_ql =
        [0.0, 475.0, 515.0, 550.0, 600.0, 650.0, 700.0, 750.0, 795.0, 825.0, 850.0, 2500.0]
    ql_mu = [0.0, 0.0, 0.012, 0.040, 0.082, 0.125, 0.168, 0.210, 0.240, 0.080, 0.0, 0.0]
    ql_sig = [0.0, 0.0, 0.012, 0.018, 0.020, 0.022, 0.024, 0.025, 0.025, 0.030, 0.0, 0.0]

    # 4. Total ice mass mixing ratio q_i + q_s (g/kg) — Digitized from Fig. 18
    #    (`ice1` red curves across the 11 LES models, hours 6–8, z ∈ [0, 1000] m).
    z_qi = [0.0, 100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0, 840.0, 2500.0]
    qi_mu =
        [0.0018, 0.0028, 0.0038, 0.0050, 0.0062, 0.0070, 0.0065, 0.0048, 0.0015, 0.0, 0.0]
    qi_sig =
        [0.0007, 0.0009, 0.0011, 0.0014, 0.0016, 0.0018, 0.0016, 0.0013, 0.0006, 0.0, 0.0]

    # 5. Turbulent kinetic energy TKE (m²/s²) — Derived from Fig. 2c vertical
    #    velocity variance <w'²> and Fig. 8 in-cloud σ_w ≈ 0.44 ± 0.05 m/s.
    z_tke = [0.0, 100.0, 250.0, 400.0, 550.0, 700.0, 800.0, 840.0, 2500.0]
    tke_mu = [0.02, 0.10, 0.18, 0.26, 0.31, 0.25, 0.10, 0.0, 0.0]
    tke_sig = [0.01, 0.03, 0.05, 0.06, 0.07, 0.06, 0.04, 0.0, 0.0]

    # 6. Cloud fraction CF (–) — Overcast stratocumulus layer between 515 ± 35 m
    #    and 825 ± 10 m (Fig. 2a & Section 3.1).
    z_cf = [0.0, 475.0, 515.0, 555.0, 810.0, 830.0, 850.0, 2500.0]
    cf_mu = [0.0, 0.0, 0.50, 1.00, 1.00, 0.50, 0.0, 0.0]
    cf_sig = [0.0, 0.0, 0.25, 0.05, 0.02, 0.20, 0.0, 0.0]

    # 7. Horizontal velocities u, v (m/s) — Ovchinnikov et al. (2014) does not
    #    report 6–8 h LES horizontal wind profiles or ensemble spread; Appendix A1
    #    specifies initial/target profiles U₀(z) = -7 m/s (`APL.ISDAC_u`) and
    #    V₀(z) = -2 + 0.003 z m/s (`APL.ISDAC_v`), toward which winds are nudged
    #    with timescale τ = 2 h above 825 m and a raised-cosine ramp below 825 m
    #    (Appendix A3; surface fluxes are zero, with z₀ = 4e-4 m momentum drag).
    umean = [u_init(zi) for zi in z]
    vmean = [v_init(zi) for zi in z]

    # 8. Time series (t ∈ [0, 8] h) — Digitized from Fig. 3b (LWP) and Fig. 3c
    #    (total IWP) for `ice1` across the 11 LES models. In the LES protocol,
    #    ice nucleation is activated after the 2 h spinup.
    t_h_knots = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    lwp_k_mu = [13.0, 14.0, 17.0, 20.0, 23.0, 26.0, 29.0, 35.0, 41.0, 44.0, 45.0, 45.5]
    lwp_k_sig = [1.0, 1.5, 2.0, 2.8, 3.5, 4.0, 4.5, 5.5, 5.5, 5.0, 4.5, 4.5]
    iwp_k_mu = [0.0, 0.0, 0.0, 0.0, 0.0, 2.2, 3.6, 4.2, 4.5, 4.7, 4.9, 5.0]
    iwp_k_sig = [0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 1.1, 1.2, 1.3, 1.4, 1.5, 1.5]

    t_h = collect(0.0:0.1:8.0)
    t = t_h .* 3600.0

    return (
        label = "Ovchinnikov et al. (2014) LES",
        combine_ice_snow = true,
        combine_liq_ice = false,
        plot_rh_liq = false,
        plot_precip_flux = false,
        nsigma = 1.0,
        t_avg_window = (6.0, 8.0),
        z = z,
        t = t,
        t_h = t_h,
        thetali = thetali,
        thetali_s = _interp1d(z_th_sig, th_sig, z),
        qt = qt,
        qt_s = _interp1d(z_qt_sig, qt_sig, z),
        rh = nothing,
        rh_s = nothing,
        ql = _interp1d(z_ql, ql_mu, z),
        ql_s = _interp1d(z_ql, ql_sig, z),
        q_tot_cond = nothing,
        q_tot_cond_s = nothing,
        q_tot_ice = _interp1d(z_qi, qi_mu, z),
        q_tot_ice_s = _interp1d(z_qi, qi_sig, z),
        aup = nothing,
        aup_s = nothing,
        wup = nothing,
        wup_s = nothing,
        tke = _interp1d(z_tke, tke_mu, z),
        tke_s = _interp1d(z_tke, tke_sig, z),
        cf = _interp1d(z_cf, cf_mu, z),
        cf_s = _interp1d(z_cf, cf_sig, z),
        qr = nothing,
        qr_s = nothing,
        qi = nothing,
        qi_s = nothing,
        qs = nothing,
        qs_s = nothing,
        prflux = nothing,
        prflux_s = nothing,
        umean = umean,
        umean_s = nothing,
        vmean = vmean,
        vmean_s = nothing,
        lwp = _interp1d(t_h_knots, lwp_k_mu, t_h),
        lwp_s = _interp1d(t_h_knots, lwp_k_sig, t_h),
        lwp_lo = nothing,
        lwp_hi = nothing,
        rwp = nothing,
        iwp_ts = nothing,
        iwp_s = nothing,
        iwp_lo = nothing,
        iwp_hi = nothing,
        swp_ts = nothing,
        tot_iwp = _interp1d(t_h_knots, iwp_k_mu, t_h),
        tot_iwp_s = _interp1d(t_h_knots, iwp_k_sig, t_h),
        tot_iwp_lo = nothing,
        tot_iwp_hi = nothing,
        tot_cwp = nothing,
        tot_cwp_s = nothing,
        tot_cwp_lo = nothing,
        tot_cwp_hi = nothing,
        prec = nothing,
        prec_s = nothing,
        prec_lo = nothing,
        prec_hi = nothing,
    )
end

function _mpace_literature_reference()
    # Lower-tropospheric plotting grid: 0 to 4000 m (while prognostic_edmfx_mpace_column.yml
    # extends to 60 km on the AMIP stretched grid for RRTMGP radiation).
    z = collect(0.0:50.0:4000.0)

    # 1. Liquid-ice potential temperature θ_li (K) — Digitized from Klein et al.
    #    (2009) Fig. 11 (bottom-right, CRM median ± interquartile half-spread for
    #    z ∈ [0, 2000] m, hours 4–12) and Section 4.1 sounding above 2000 m.
    z_th = [
        0.0,
        250.0,
        500.0,
        750.0,
        1000.0,
        1250.0,
        1380.0,
        1500.0,
        1750.0,
        2000.0,
        3000.0,
        4000.0,
    ]
    th_mu = [
        269.0,
        269.05,
        269.1,
        269.4,
        269.8,
        270.6,
        271.8,
        274.2,
        276.6,
        278.5,
        285.8,
        292.8,
    ]
    th_sig = [0.50, 0.55, 0.60, 0.65, 0.70, 0.80, 0.90, 0.60, 0.30, 0.25, 0.20, 0.20]

    # 2. Total water specific humidity q_t (g/kg) — Digitized from Fig. 11
    #    (top-right, CRM median ± interquartile half-spread, hours 4–12).
    z_qt = [
        0.0,
        250.0,
        500.0,
        750.0,
        1000.0,
        1250.0,
        1380.0,
        1500.0,
        1750.0,
        2000.0,
        3000.0,
        4000.0,
    ]
    qt_mu = [2.05, 1.96, 1.88, 1.78, 1.68, 1.50, 1.32, 0.85, 0.75, 0.68, 0.45, 0.26]
    qt_sig = [0.12, 0.12, 0.12, 0.15, 0.18, 0.22, 0.25, 0.10, 0.05, 0.04, 0.03, 0.02]

    # Note on condensate height mapping (q_l and q_i + q_s below):
    # Klein et al. (2009) Figures 8 and 9 plot water contents against normalized
    # height z_n (-1 at the surface, 0 at cloud base, +1 at cloud top) rather than
    # physical altitude. Here z_n is mapped to meters using representative CRM
    # median cloud boundaries z_cb ≈ 550 m and z_ct ≈ 1450 m inferred from the
    # CRM median cloud-fraction profile in Figure 4 (with 500 m and 1500 m
    # bracketing the transition edges).

    # 3. Liquid cloud water mixing ratio q_l (g/kg) — Digitized from Fig. 8
    #    (bottom-right, CRM median ± interquartile half-spread LWC in normalized
    #    height mapped via z_cb ≈ 550 m, z_ct ≈ 1450 m and converted via
    #    q_l = LWC / ρ(z), consistent with the Table 4 CRM median LWP = 57.3 g/m²).
    z_ql = [0.0, 500.0, 600.0, 800.0, 1000.0, 1180.0, 1300.0, 1400.0, 1500.0, 4000.0]
    ql_mu = [0.0, 0.0, 0.015, 0.045, 0.090, 0.135, 0.115, 0.030, 0.0, 0.0]
    ql_sig = [0.0, 0.0, 0.015, 0.035, 0.065, 0.095, 0.085, 0.030, 0.0, 0.0]

    # 4. Total ice mass mixing ratio q_i + q_s (g/kg) — Digitized from Fig. 9
    #    (bottom-right, CRM median ± interquartile half-spread IWC in normalized
    #    height mapped via z_cb ≈ 550 m, z_ct ≈ 1450 m and converted via
    #    (q_i + q_s) = IWC / ρ(z), consistent with the Table 4 CRM median total
    #    IWP = 17.1 g/m²).
    z_qi = [0.0, 300.0, 600.0, 850.0, 1100.0, 1300.0, 1420.0, 1500.0, 4000.0]
    qi_mu = [0.008, 0.011, 0.016, 0.019, 0.016, 0.009, 0.002, 0.0, 0.0]
    qi_sig = [0.005, 0.006, 0.008, 0.009, 0.008, 0.005, 0.002, 0.0, 0.0]

    # 5. Cloud fraction CF (–) — Digitized from Fig. 4 (bottom-right, CRM median
    #    ± interquartile half-spread for z ∈ [0, 2000] m, hours 4–12).
    z_cf = [
        0.0,
        400.0,
        500.0,
        600.0,
        700.0,
        850.0,
        1000.0,
        1250.0,
        1350.0,
        1450.0,
        1550.0,
        4000.0,
    ]
    cf_mu = [0.0, 0.0, 0.15, 0.40, 0.68, 0.95, 0.99, 0.99, 0.92, 0.45, 0.0, 0.0]
    cf_sig = [0.0, 0.0, 0.10, 0.15, 0.15, 0.05, 0.02, 0.02, 0.06, 0.20, 0.0, 0.0]

    # 6. Horizontal velocities u, v (m/s) — Klein et al. (2009) does not report
    #    simulated wind profiles or ensemble spread; Section 4 specifies constant
    #    initial/target horizontal wind components (u, v) = (-13.0, -3.0) m/s
    #    maintained by nudging (Coriolis is omitted in the intercomparison).
    umean = fill(-13.0, length(z))
    vmean = fill(-3.0, length(z))

    # 7. Water-path statistics over the 4–12 h averaging window — Klein et al.
    #    (2009) does not publish LWP or IWP time series; Table 4 reports 4–12 h
    #    time-averaged values for the 9 participating CRMs (whereas Table 3
    #    reports observations). For the 9 CRMs in Table 4:
    #      - LWP median = 57.3 g/m²; empirical quartiles (3rd and 7th of 9 CRMs,
    #        COAMPS and DHARMA) = 24.1–135.7 g/m².
    #      - Total IWP median = 17.1 g/m²; empirical quartiles (3rd and 7th of
    #        9 CRMs, UCLA-LARC and COAMPS) = 8.4–25.7 g/m².
    #    Plotted strictly across t ∈ [4, 12] h as horizontal median lines with
    #    asymmetric interquartile bands (no synthetic 0–4 h spinup curve).
    t_h = [4.0, 12.0]
    t = t_h .* 3600.0

    return (
        label = "Klein et al. (2009) CRM",
        combine_ice_snow = true,
        combine_liq_ice = false,
        plot_rh_liq = false,
        plot_precip_flux = false,
        nsigma = 1.0,
        t_avg_window = (4.0, 12.0),
        z = z,
        t = t,
        t_h = t_h,
        thetali = _interp1d(z_th, th_mu, z),
        thetali_s = _interp1d(z_th, th_sig, z),
        qt = _interp1d(z_qt, qt_mu, z),
        qt_s = _interp1d(z_qt, qt_sig, z),
        rh = nothing,
        rh_s = nothing,
        ql = _interp1d(z_ql, ql_mu, z),
        ql_s = _interp1d(z_ql, ql_sig, z),
        q_tot_cond = nothing,
        q_tot_cond_s = nothing,
        q_tot_ice = _interp1d(z_qi, qi_mu, z),
        q_tot_ice_s = _interp1d(z_qi, qi_sig, z),
        aup = nothing,
        aup_s = nothing,
        wup = nothing,
        wup_s = nothing,
        tke = nothing,
        tke_s = nothing,
        cf = _interp1d(z_cf, cf_mu, z),
        cf_s = _interp1d(z_cf, cf_sig, z),
        qr = nothing,
        qr_s = nothing,
        qi = nothing,
        qi_s = nothing,
        qs = nothing,
        qs_s = nothing,
        prflux = nothing,
        prflux_s = nothing,
        umean = umean,
        umean_s = nothing,
        vmean = vmean,
        vmean_s = nothing,
        lwp = fill(57.3, 2),
        lwp_s = nothing,
        lwp_lo = fill(24.1, 2),
        lwp_hi = fill(135.7, 2),
        rwp = nothing,
        iwp_ts = nothing,
        iwp_s = nothing,
        iwp_lo = nothing,
        iwp_hi = nothing,
        swp_ts = nothing,
        tot_iwp = fill(17.1, 2),
        tot_iwp_s = nothing,
        tot_iwp_lo = fill(8.4, 2),
        tot_iwp_hi = fill(25.7, 2),
        tot_cwp = nothing,
        tot_cwp_s = nothing,
        tot_cwp_lo = nothing,
        tot_cwp_hi = nothing,
        prec = nothing,
        prec_s = nothing,
        prec_lo = nothing,
        prec_hi = nothing,
    )
end

function _gate_iii_literature_reference()
    # Tropospheric/lower-stratospheric plotting grid: 0 to 20 km (matches
    # Figures 1, 11, 12, and 13 of Khairoutdinov et al. (2009), where Newtonian
    # damping starts at 19 km; prognostic_edmfx_gate_iii_column.yml extends to
    # 60 km for interactive RRTMGP radiation).
    z = collect(0.0:100.0:20000.0)

    T_init = APL.GATE_III_T(Float64)
    u_init = APL.GATE_III_u(Float64)

    # 1. Non-precipitating cloud condensate q_l + q_i (g/kg) — Digitized from
    #    Khairoutdinov et al. (2009) Fig. 11b and Fig. 13 (right panel), 12–24 h
    #    mean of the 100 m benchmark LES (`BASE`) and half-spread across the
    #    100–1600 m horizontal-spacing sensitivity runs. Exhibits the tropical
    #    tri-modal cloud distribution: shallow cumulus peak near 1 km, cumulus
    #    congestus peak near 4 km, and deep anvil peak near 9 km.
    z_qn = [
        0.0,
        450.0,
        750.0,
        1000.0,
        1500.0,
        2000.0,
        2600.0,
        3500.0,
        4000.0,
        4500.0,
        5000.0,
        5800.0,
        7000.0,
        8000.0,
        9000.0,
        10000.0,
        11000.0,
        12000.0,
        13000.0,
        14000.0,
        15000.0,
        20000.0,
    ]
    qn_mu = [
        0.0,
        0.0,
        0.0145,
        0.0155,
        0.0150,
        0.0145,
        0.0142,
        0.0168,
        0.0185,
        0.0165,
        0.0135,
        0.0105,
        0.0165,
        0.0218,
        0.0245,
        0.0218,
        0.0150,
        0.0068,
        0.0020,
        0.0004,
        0.0,
        0.0,
    ]
    qn_sig = [
        0.0,
        0.0,
        0.0030,
        0.0030,
        0.0025,
        0.0020,
        0.0020,
        0.0018,
        0.0018,
        0.0015,
        0.0012,
        0.0010,
        0.0012,
        0.0015,
        0.0015,
        0.0015,
        0.0012,
        0.0008,
        0.0004,
        0.0002,
        0.0,
        0.0,
    ]
    q_tot_cond = _interp1d(z_qn, qn_mu, z)
    q_tot_cond_s = _interp1d(z_qn, qn_sig, z)

    # 2. Thermodynamic profiles θ (K) and RH_liq (%) — Khairoutdinov et al.
    #    (2009) Section 3 and Fig. 1c show minimal drift of temperature over the
    #    24 h run (< 1 K), while deep convection moistens the upper troposphere
    #    relative to the dry initial sounding above 6 km. Here RH_liq (%) is
    #    digitized directly from Fig. 11c (12–24 h horizontal-mean relative
    #    humidity with respect to liquid water across the 100–1600 m runs), and
    #    T(z) is evaluated from `APL.GATE_III_T` with p_0 = 101300 Pa to compute
    #    hydrostatic pressure p(z), q_t(z), and θ(z).
    z_rh = [
        0.0,
        250.0,
        600.0,
        1000.0,
        1500.0,
        2500.0,
        3500.0,
        4000.0,
        4500.0,
        5000.0,
        5500.0,
        6000.0,
        7000.0,
        8250.0,
        9000.0,
        9750.0,
        10500.0,
        11500.0,
        12500.0,
        13500.0,
        15000.0,
        16500.0,
        18000.0,
        19000.0,
        20000.0,
    ]
    rh_liq_mu = [
        0.895,
        0.920,
        0.922,
        0.923,
        0.896,
        0.877,
        0.872,
        0.868,
        0.852,
        0.821,
        0.760,
        0.733,
        0.674,
        0.614,
        0.632,
        0.649,
        0.636,
        0.588,
        0.553,
        0.527,
        0.463,
        0.406,
        0.404,
        0.373,
        0.325,
    ]
    rh_liq_sig = [
        0.012,
        0.012,
        0.010,
        0.008,
        0.005,
        0.005,
        0.005,
        0.005,
        0.008,
        0.017,
        0.012,
        0.010,
        0.011,
        0.008,
        0.008,
        0.014,
        0.013,
        0.011,
        0.008,
        0.006,
        0.007,
        0.005,
        0.005,
        0.005,
        0.005,
    ]
    rh_liq = _interp1d(z_rh, rh_liq_mu, z)
    rh_sig = _interp1d(z_rh, rh_liq_sig, z)

    T_prof = [T_init(zi) for zi in z]
    qt, qt_s, thetali, thetali_s = _hydrostatic_qt_and_theta(
        z,
        T_prof,
        rh_liq,
        rh_sig,
        q_tot_cond;
        p_0 = 101300.0,
        ice_below_freezing = false,
    )

    # 3. Cloud fraction CF (–) — Digitized from Fig. 11a (12–24 h mean of 100 m
    #    benchmark LES and half-spread across 100–1600 m runs).
    z_cf = [
        0.0,
        450.0,
        650.0,
        1000.0,
        1500.0,
        2000.0,
        3000.0,
        4200.0,
        5500.0,
        7000.0,
        8500.0,
        10000.0,
        11000.0,
        12100.0,
        13000.0,
        14000.0,
        15500.0,
        16500.0,
        17500.0,
        18300.0,
        20000.0,
    ]
    cf_mu = [
        0.0,
        0.0,
        0.048,
        0.032,
        0.034,
        0.028,
        0.028,
        0.038,
        0.025,
        0.038,
        0.068,
        0.125,
        0.220,
        0.380,
        0.270,
        0.235,
        0.225,
        0.155,
        0.070,
        0.0,
        0.0,
    ]
    cf_sig = [
        0.0,
        0.0,
        0.014,
        0.010,
        0.008,
        0.007,
        0.006,
        0.006,
        0.004,
        0.005,
        0.008,
        0.012,
        0.018,
        0.020,
        0.015,
        0.012,
        0.010,
        0.010,
        0.008,
        0.0,
        0.0,
    ]

    # 4. Updraft vertical velocity w_up (m/s) — Digitized from Fig. 12a (12–24 h
    #    cloudy updraft-core mean velocity, defined for cloudy points with
    #    w > 1 m/s; 100 m benchmark LES and half-spread across 100–1600 m runs).
    #    Note: Khairoutdinov et al. (2009, Section 6) note that values above
    #    ~12.5 km reflect gravity waves above the anvil rather than convective
    #    updraft cores.
    z_wup = [
        0.0,
        500.0,
        1000.0,
        2000.0,
        3000.0,
        4000.0,
        4800.0,
        6000.0,
        6700.0,
        8000.0,
        8800.0,
        10000.0,
        11000.0,
        12000.0,
        13000.0,
        15000.0,
        18000.0,
        20000.0,
    ]
    wup_mu = [
        0.0,
        1.55,
        1.88,
        2.65,
        3.22,
        3.62,
        3.92,
        3.42,
        3.32,
        3.58,
        3.65,
        3.25,
        2.80,
        2.05,
        1.55,
        1.25,
        1.15,
        1.15,
    ]
    wup_sig = [
        0.0,
        0.10,
        0.15,
        0.35,
        0.45,
        0.50,
        0.48,
        0.38,
        0.32,
        0.30,
        0.28,
        0.25,
        0.20,
        0.15,
        0.10,
        0.08,
        0.05,
        0.05,
    ]

    # 5. Horizontal velocities u, v (m/s) — Section 3 specifies Newtonian
    #    relaxation of horizontal winds toward `(GATE_III_u(z), 0)` with a 2 h
    #    timescale.
    umean = [u_init(zi) for zi in z]
    vmean = zeros(Float64, length(z))

    # 6. Vertical precipitation sedimentation flux P (mm/day) — Digitized from
    #    Fig. 11d (12–24 h horizontal-mean precipitation flux of the 100 m
    #    benchmark `BASE` run and half-spread across the 100–1600 m runs). Peaks
    #    at 13.1 mm/day near z = 1.75 km before decreasing to 12.3 mm/day at the
    #    surface due to sub-cloud rain evaporation.
    z_pf = [
        0.0,
        250.0,
        500.0,
        1000.0,
        1500.0,
        1750.0,
        2000.0,
        2500.0,
        3000.0,
        3500.0,
        4000.0,
        4500.0,
        5000.0,
        6000.0,
        7000.0,
        8000.0,
        9000.0,
        10000.0,
        11000.0,
        12000.0,
        13000.0,
        13500.0,
        20000.0,
    ]
    pf_mu = [
        12.28,
        11.92,
        12.06,
        12.55,
        13.09,
        13.14,
        13.09,
        12.75,
        12.33,
        11.55,
        10.30,
        9.27,
        8.26,
        6.40,
        4.78,
        2.87,
        1.69,
        0.93,
        0.49,
        0.15,
        0.05,
        0.0,
        0.0,
    ]
    pf_sig = [
        0.40,
        0.40,
        0.40,
        0.45,
        0.33,
        0.29,
        0.29,
        0.37,
        0.42,
        0.48,
        0.47,
        0.36,
        0.31,
        0.20,
        0.29,
        0.22,
        0.26,
        0.22,
        0.11,
        0.09,
        0.03,
        0.0,
        0.0,
    ]

    # 7. Total cloud water path (LWP + IWP, g/m²) and surface precipitation
    #    time series PREC (mm/day):
    #      - `tot_cwp`: integrated directly over z ∈ [0, 20] km from hydrostatic
    #        ρ(z) and the 12–24 h benchmark non-precipitating condensate profile
    #        q_l + q_i (Fig. 11b & Fig. 13, right panel), yielding 123.1 ± 13.1 g/m²
    #        across the 100–1600 m horizontal grid-spacing suite over hours 12–24
    #        (with no synthetic 0–12 h spinup curve).
    #      - `prec`: digitized at 0.25 h intervals across the full 0–24 h run from
    #        Fig. 3 (`PREC`, mm/day, 100 m benchmark `BASE` run): zero during the
    #        0–5 h shallow-cumulus spinup, peaking at 31.6 mm/day during the deep
    #        convective burst near hour 6.75, and oscillating around a 12.3 mm/day
    #        quasi-equilibrium mean over hours 12–24 (matching Fig. 11d at z = 0).
    t_h = collect(0.0:0.25:24.0)
    t = t_h .* 3600.0
    tot_cwp = [th >= 12.0 ? 123.1 : NaN for th in t_h]
    tot_cwp_s = [th >= 12.0 ? 13.1 : NaN for th in t_h]
    prec = [
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
        0.00, 0.00, 0.00, 0.00, 0.00, 0.53, 0.97, 3.16,
        7.88, 15.34, 22.83, 31.61, 30.83, 25.06, 19.40, 14.75,
        12.79, 14.30, 14.85, 14.52, 14.29, 13.75, 13.58, 15.14,
        15.51, 14.02, 12.81, 11.67, 10.81, 10.03, 10.07, 12.05,
        13.24, 14.65, 15.06, 14.77, 15.24, 15.84, 15.81, 15.11,
        13.74, 11.82, 9.70, 8.24, 8.89, 9.04, 9.71, 10.66,
        10.98, 11.37, 10.82, 11.07, 10.90, 11.06, 11.43, 11.95,
        11.62, 11.67, 11.41, 11.23, 12.14, 14.09, 15.03, 16.26,
        16.65, 16.34, 15.64, 13.34, 13.04, 10.99, 9.92, 8.80,
        8.51, 8.42, 9.50, 11.51, 12.48, 12.92, 13.69, 13.44,
        13.55,
    ]

    return (
        label = "Khairoutdinov et al. (2009) LES",
        combine_ice_snow = false,
        combine_liq_ice = true,
        plot_rh_liq = true,
        plot_precip_flux = true,
        nsigma = 1.0,
        t_avg_window = (12.0, 24.0),
        z = z,
        t = t,
        t_h = t_h,
        thetali = thetali,
        thetali_s = thetali_s,
        qt = qt,
        qt_s = qt_s,
        rh = rh_liq .* 100.0,
        rh_s = rh_sig .* 100.0,
        ql = nothing,
        ql_s = nothing,
        q_tot_cond = q_tot_cond,
        q_tot_cond_s = q_tot_cond_s,
        q_tot_ice = nothing,
        q_tot_ice_s = nothing,
        aup = nothing,
        aup_s = nothing,
        wup = _interp1d(z_wup, wup_mu, z),
        wup_s = _interp1d(z_wup, wup_sig, z),
        tke = nothing,
        tke_s = nothing,
        cf = _interp1d(z_cf, cf_mu, z),
        cf_s = _interp1d(z_cf, cf_sig, z),
        qr = nothing,
        qr_s = nothing,
        qi = nothing,
        qi_s = nothing,
        qs = nothing,
        qs_s = nothing,
        prflux = _interp1d(z_pf, pf_mu, z),
        prflux_s = _interp1d(z_pf, pf_sig, z),
        umean = umean,
        umean_s = nothing,
        vmean = vmean,
        vmean_s = nothing,
        lwp = nothing,
        lwp_s = nothing,
        lwp_lo = nothing,
        lwp_hi = nothing,
        rwp = nothing,
        iwp_ts = nothing,
        iwp_s = nothing,
        iwp_lo = nothing,
        iwp_hi = nothing,
        swp_ts = nothing,
        tot_iwp = nothing,
        tot_iwp_s = nothing,
        tot_iwp_lo = nothing,
        tot_iwp_hi = nothing,
        tot_cwp = tot_cwp,
        tot_cwp_s = tot_cwp_s,
        tot_cwp_lo = nothing,
        tot_cwp_hi = nothing,
        prec = prec,
        prec_s = nothing,
        prec_lo = nothing,
        prec_hi = nothing,
    )
end

function _rcemip_literature_reference()
    # Tropospheric/lower-stratospheric plotting grid: 0 to 20 km (matches Figures
    # 7a, 8a, 9a, and 10a of Wing et al. (2020) for `RCE_small300`, SST = 300 K).
    z = collect(0.0:100.0:20000.0)

    # 1. Temperature T(z) and relative humidity RH(z) → θ(z) and q_t(z) —
    #    Digitized from Wing et al. (2020) Fig. 7a (horizontal-mean temperature,
    #    ensemble mean and interquartile half-spread) and Fig. 8a (relative
    #    humidity, defined over liquid for T ≥ 273.15 K and over ice for
    #    T < 273.15 K per Section 4.2), anchored to the exact Section 4.1 and
    #    Table A1 benchmarks:
    #      - Lowest-level T = 297.6 K (SST - 2.4 K, IQR = 1.0 K),
    #      - Tropospheric lapse rate = -7.26 K/km (IQR = 0.48 K/km),
    #      - Radiative tropopause at z = 12.7 km with T = 205.4 K (IQR = 9.5 K),
    #      - Cold-point tropopause at z = 15.7 km with T = 193.0 K
    #        (quartiles 190.4–195.3 K),
    #      - Surface p_0 = 1014.8 hPa (Wing et al. 2018, Table 2), integrating to
    #        PW = 38.5 kg/m² (Table A1 ensemble mean = 38.7 kg/m², IQR = 7.1 kg/m²).
    z_T = [
        0.0,
        600.0,
        1500.0,
        2500.0,
        5000.0,
        7500.0,
        10000.0,
        12700.0,
        14500.0,
        15700.0,
        17500.0,
        20000.0,
    ]
    T_mu = [
        297.6,
        291.8,
        286.2,
        280.8,
        266.8,
        250.2,
        229.8,
        205.4,
        195.4,
        193.0,
        199.5,
        208.0,
    ]
    T_iqr_half = [0.5, 0.6, 0.8, 1.2, 1.8, 2.5, 3.5, 4.75, 3.0, 2.45, 2.8, 3.5]

    z_rh = [
        0.0,
        600.0,
        1200.0,
        2500.0,
        5000.0,
        7500.0,
        10000.0,
        12500.0,
        14000.0,
        15000.0,
        16500.0,
        18000.0,
        20000.0,
    ]
    rh_mu = [
        0.73,
        0.86,
        0.80,
        0.725,
        0.655,
        0.685,
        0.775,
        0.88,
        0.90,
        0.78,
        0.40,
        0.08,
        0.02,
    ]
    rh_iqr_half = [
        0.045,
        0.045,
        0.055,
        0.090,
        0.115,
        0.110,
        0.105,
        0.090,
        0.095,
        0.125,
        0.150,
        0.060,
        0.020,
    ]

    # 2. Total non-precipitating cloud condensate q_l + q_i (g/kg) — Digitized
    #    from Wing et al. (2020) Fig. 10a (`RCE_small300, All`, ensemble mean and
    #    interquartile half-spread), integrating to CWP = 60.0 g/m² (consistent
    #    with Table A1 mean LWP + IWP = 26.1 + 33.0 = 59.1 g/m²).
    z_qc = [
        0.0,
        400.0,
        900.0,
        2000.0,
        3500.0,
        5000.0,
        7500.0,
        10000.0,
        12000.0,
        13500.0,
        15000.0,
        20000.0,
    ]
    qc_mu = [
        0.0,
        0.0,
        0.0130,
        0.0075,
        0.0055,
        0.0050,
        0.0075,
        0.0105,
        0.0065,
        0.0020,
        0.0,
        0.0,
    ]
    qc_iqr_half = [
        0.0,
        0.0,
        0.0060,
        0.0035,
        0.0028,
        0.0025,
        0.0035,
        0.0052,
        0.0040,
        0.0015,
        0.0,
        0.0,
    ]
    q_tot_cond = _interp1d(z_qc, qc_mu, z)
    q_tot_cond_s = _interp1d(z_qc, qc_iqr_half, z)

    T_prof = _interp1d(z_T, T_mu, z)
    T_sig = _interp1d(z_T, T_iqr_half, z)
    rh_prof = _interp1d(z_rh, rh_mu, z)
    rh_sig = _interp1d(z_rh, rh_iqr_half, z)

    qt, qt_s, thetali, thetali_s = _hydrostatic_qt_and_theta(
        z,
        T_prof,
        rh_prof,
        rh_sig,
        q_tot_cond;
        p_0 = 101480.0,
        T_sig,
        ice_below_freezing = true,
        grav_override = 9.79764, # Wing et al. (2018) Table 1
    )

    # 3. Domain-wide cloud fraction CF (–) — Digitized from Wing et al. (2020)
    #    Fig. 9a (`RCE_small300, All`, ensemble mean and interquartile half-spread).
    z_cf = [
        0.0,
        400.0,
        900.0,
        2000.0,
        5000.0,
        8000.0,
        10000.0,
        11800.0,
        13500.0,
        15000.0,
        16500.0,
        17500.0,
        20000.0,
    ]
    cf_mu = [
        0.0,
        0.0,
        0.085,
        0.045,
        0.035,
        0.065,
        0.140,
        0.280,
        0.200,
        0.080,
        0.015,
        0.0,
        0.0,
    ]
    cf_iqr_half = [
        0.0,
        0.0,
        0.035,
        0.020,
        0.015,
        0.030,
        0.060,
        0.115,
        0.100,
        0.055,
        0.015,
        0.0,
        0.0,
    ]

    # 4. Horizontal velocities u, v (m/s) — Non-rotating RCE (`f = 0`) initialized
    #    at rest with zero mean wind forcing (Wing et al. 2018, Section 3.2).
    umean = zeros(Float64, length(z))
    vmean = zeros(Float64, length(z))

    # 5. Equilibrium water paths (g/m²) and surface precipitation (mm/day) —
    #    Computed directly from all 42 `RCE_small300` model entries in
    #    Erratum-corrected Table A1 (and Fig. 11a, 11c) of Wing et al. (2020):
    #      - Total CWP (`LWP + IWP`): ensemble mean = 59.1 g/m² (0.059 mm),
    #        25th–75th percentile interquartile bounds = 26.2–81.5 g/m²
    #        (IQR = 55.2 g/m², STD = 42.3 g/m²; individual LWP mean = 26.1 g/m²,
    #        IWP mean = 33.0 g/m²).
    #      - Surface precipitation (`Precip.`): ensemble mean = 2.94 mm/day
    #        (2.9 mm/day in Table A1), 25th–75th percentile interquartile bounds =
    #        2.32–3.18 mm/day (IQR = 0.85 mm/day, STD = 0.97 mm/day).
    #    Plotted as stationary RCE target lines across t ∈ [0, 2400] h (0–100 days),
    #    with ClimaAtmos profiles averaged over days 75–100 (1800–2400 h) of the
    #    100-day CI run (`prognostic_edmfx_rcemip_column.yml`), matching the
    #    RCEMIP CRM averaging window (Wing et al. 2020, Section 3).
    t_h = collect(0.0:6.0:2400.0)
    t = t_h .* 3600.0
    n_ts = length(t_h)

    return (
        label = "Wing et al. (2020) RCE_small300",
        combine_ice_snow = false,
        combine_liq_ice = true,
        plot_rh_liq = false,
        plot_precip_flux = false,
        nsigma = 1.0,
        t_avg_window = (1800.0, 2400.0),
        z = z,
        t = t,
        t_h = t_h,
        thetali = thetali,
        thetali_s = thetali_s,
        qt = qt,
        qt_s = qt_s,
        rh = nothing,
        rh_s = nothing,
        ql = nothing,
        ql_s = nothing,
        q_tot_cond = q_tot_cond,
        q_tot_cond_s = q_tot_cond_s,
        q_tot_ice = nothing,
        q_tot_ice_s = nothing,
        aup = nothing,
        aup_s = nothing,
        wup = nothing,
        wup_s = nothing,
        tke = nothing,
        tke_s = nothing,
        cf = _interp1d(z_cf, cf_mu, z),
        cf_s = _interp1d(z_cf, cf_iqr_half, z),
        qr = nothing,
        qr_s = nothing,
        qi = nothing,
        qi_s = nothing,
        qs = nothing,
        qs_s = nothing,
        prflux = nothing,
        prflux_s = nothing,
        umean = umean,
        umean_s = nothing,
        vmean = vmean,
        vmean_s = nothing,
        lwp = fill(26.1, n_ts),
        lwp_s = nothing,
        lwp_lo = fill(7.0, n_ts),
        lwp_hi = fill(35.0, n_ts),
        rwp = nothing,
        iwp_ts = fill(33.0, n_ts),
        iwp_s = nothing,
        iwp_lo = fill(12.0, n_ts),
        iwp_hi = fill(43.8, n_ts),
        swp_ts = nothing,
        tot_iwp = nothing,
        tot_iwp_s = nothing,
        tot_iwp_lo = nothing,
        tot_iwp_hi = nothing,
        tot_cwp = fill(59.1, n_ts),
        tot_cwp_s = nothing,
        tot_cwp_lo = fill(26.2, n_ts),
        tot_cwp_hi = fill(81.5, n_ts),
        prec = fill(2.94, n_ts),
        prec_s = nothing,
        prec_lo = fill(2.32, n_ts),
        prec_hi = fill(3.18, n_ts),
    )
end

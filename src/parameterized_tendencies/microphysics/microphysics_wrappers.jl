import Thermodynamics as TD
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.Microphysics0M as CM0
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.AerosolModel as CMAM
import CloudMicrophysics.AerosolActivation as CMAA

"""
    WarmSnowDeposition <: CMP.SnowDepositionSublimation

Warm-subfreezing liquid-weighted snow vapor deposition attenuation applied
uniformly across environment and EDMF updrafts for 1-moment microphysics:

    r(T, q_l, q_i) = 1 - alpha_sup * g_T(T) * g_L(q_l, q_i),

where

    g_T(T) = 1 / (1 + exp(-clamp((T - T_cut) / dT, -20, 20))),
    g_L(q_l, q_i) = q_l / (q_l + q_i + q_ref),

attenuating positive snow vapor deposition (`rate > 0`, `T <= T_freeze`) in
liquid-dominated supercooled boundary-layer clouds and convective updrafts while
keeping cold ice anvils (`T << T_cut`), sublimation (`rate <= 0`), and
above-freezing blocking (`T > T_freeze`) `100%` unchanged. When
`alpha_sup == 0`, returns `rate` with `0-ULP` parity.

Dispatches through `CM1.exchange_q_sno_to_q_vap` and
`CM1.snow_deposition_blocked` (`CloudMicrophysics >= 0.53`), so both
`MS.coupled_step` and `MS.prepare_cloud_conversion` (coupled updraft WBF) honor
the attenuation automatically.
"""
struct WarmSnowDeposition <: CMP.SnowDepositionSublimation end
@inline CMP.process_field(::WarmSnowDeposition) = :snow_deposition_sublimation
@inline CMP.expected_process_params(::Type{WarmSnowDeposition}) =
    (:alpha_sup, :T_cut, :dT, :q_ref)

@inline _snow_dep_scale(
    ::Union{Nothing, CMP.SnowDepositionSublimation},
    mp,
    T,
    q_lcl,
    q_icl,
) = one(typeof(T))

@inline function _snow_dep_scale(
    opt::WarmSnowDeposition,
    mp,
    T,
    q_lcl,
    q_icl,
)
    FT = typeof(T)
    (; alpha_sup, T_cut, dT, q_ref) = CMP.process_params(mp, opt)
    alpha_sup == zero(FT) && return one(FT)
    x = clamp((T - FT(T_cut)) / FT(dT), FT(-20), FT(20))
    g_T = inv(one(FT) + exp(-x))
    q_l = max(zero(FT), FT(q_lcl))
    q_i = max(zero(FT), FT(q_icl))
    denom = q_l + q_i + FT(q_ref)
    g_L = ifelse(q_l > zero(FT), q_l / max(denom, floatmin(FT)), zero(FT))
    return clamp(one(FT) - FT(alpha_sup) * g_T * g_L, zero(FT), one(FT))
end

@inline CM1.snow_deposition_blocked(
    ::WarmSnowDeposition,
    tps,
    micro,
    thermo,
) = thermo.T > TD.Parameters.T_freeze(tps)

@inline function CM1.exchange_q_sno_to_q_vap(
    opt::WarmSnowDeposition,
    mp,
    tps,
    micro,
    thermo,
    sd = CM1.size_distr_parameters(mp, micro, thermo),
)
    rate = CM1._snow_subl_dep_rate(mp, tps, micro, thermo, sd)
    FT = typeof(rate)
    deposition_blocked = CM1.snow_deposition_blocked(opt, tps, micro, thermo)
    if deposition_blocked
        return (; S = min(zero(FT), rate), deposition_blocked)
    end
    (; alpha_sup) = CMP.process_params(mp, opt)
    if alpha_sup == zero(FT) || rate <= zero(FT)
        return (; S = rate, deposition_blocked)
    end
    r = _snow_dep_scale(opt, mp, thermo.T, micro.q_lcl, micro.q_icl)
    return (; S = FT(r) * rate, deposition_blocked)
end

"""
    ColdIceSnowAccretion <: CMP.MicrophysicsOption

Temperature-gated cloud-ice to snow accretion option for 1-moment
microphysics:

    E_is(T) = e_0,                                          T ≥ T_ref
    E_is(T) = max(e_min, e_0 * exp(slope * (T - T_ref))),   T < T_ref

where `(; e, T_ref, slope, e_min)` are stored once at startup in
`mp.process_params.cloud_ice_snow_accretion` (zero per-call allocations).
Exact `0-ULP` parity with `CMP.CloudIceSnowAccretion` for `T ≥ T_ref`.
"""
struct ColdIceSnowAccretion <: CMP.MicrophysicsOption end
@inline CMP.process_field(::ColdIceSnowAccretion) = :cloud_ice_snow_accretion
@inline CMP.expected_process_params(::Type{ColdIceSnowAccretion}) =
    (:e, :T_ref, :slope, :e_min)

@inline function CM1.accretion(
    opt::ColdIceSnowAccretion,
    mp,
    tps,
    micro,
    thermo,
    sd = CM1.size_distr_parameters(mp, micro, thermo),
)
    (; e, T_ref, slope, e_min) = CMP.process_params(mp, opt)
    T = thermo.T
    FT = typeof(T)
    ΔT = min(zero(FT), T - FT(T_ref))
    e_eff = ifelse(
        T >= FT(T_ref),
        FT(e),
        max(FT(e_min), FT(e) * exp(FT(slope) * ΔT)),
    )
    return CM1.accretion(
        mp.cloud.ice,
        mp.precip.snow,
        mp.terminal_velocity.snow,
        e_eff,
        micro.q_icl,
        micro.q_sno,
        thermo.ρ,
        sd.n0_sno,
        sd.v0_sno,
        sd.λ_inv_sno,
    )
end

# Import SGS quadrature utilities
using ..ClimaAtmos: integrate_over_sgs

###
### 0 Moment Microphysics
###

"""
    e_tot_0M_precipitation_sources_helper(thp, T, q_liq, q_ice, Φ)

Compute the specific energy carried away by precipitation in the 0-moment scheme.

The precipitating condensate carries internal energy (weighted by liquid fraction)
plus potential energy. This helper returns the energy per unit mass of precipitate.

# Arguments

  - `thp`: Thermodynamics parameters.
  - `T`: Air temperature [K].
  - `q_liq`: Cloud liquid specific humidity [kg/kg].
  - `q_ice`: Cloud ice specific humidity [kg/kg].
  - `Φ`: Geopotential [J/kg].

# Returns

Specific energy of the precipitating condensate [J/kg]:

```math
\\lambda I_l + (1 - \\lambda) I_i + \\Phi
```

where `λ` is the liquid fraction and `I_l`, `I_i` are liquid/ice internal energies.
"""
@inline function e_tot_0M_precipitation_sources_helper(thp, T, q_liq, q_ice, Φ)
    λ = TD.liquid_fraction(thp, T, q_liq, q_ice)
    Iₗ = TD.internal_energy_liquid(thp, T)
    Iᵢ = TD.internal_energy_ice(thp, T)

    return λ * Iₗ + (1 - λ) * Iᵢ + Φ
end

"""
    Microphysics0MEvaluator{CMP, SAE, FT}

GPU-safe functor evaluating 0-moment microphysics tendencies at SGS quadrature
points, for use with [`integrate_over_sgs`](@ref).

# Fields

  - `cm_params`: 0M microphysics parameters.
  - `sat_eval`: `SaturationAdjustmentEvaluator` used to diagnose the local
    condensate.
  - `Φ`: Geopotential [J/kg], constant within a grid cell.

# Constructor

    Microphysics0MEvaluator(cm_params, thermo_params, ρ, T_mean, Φ)

Build the evaluator from the grid-mean state. The liquid fraction passed to
`sat_eval` is the temperature ramp evaluated once at the grid-mean `T_mean` and
held fixed across quadrature points, since the 0M scheme has no prognostic phase
memory.
"""
struct Microphysics0MEvaluator{CMP, SAE, FT}
    cm_params::CMP
    sat_eval::SAE
    Φ::FT
end
function Microphysics0MEvaluator(cm_params, thermo_params, ρ, T_mean, Φ)
    # Grid-mean liquid fraction, held fixed across quadrature points.
    # The 0M scheme has no prognostic phase memory, so we use a
    # temperature-based ramp at the grid mean.
    λ_mean = TD.liquid_fraction_ramp(thermo_params, T_mean)
    sat_eval = SaturationAdjustmentEvaluator(thermo_params, ρ, λ_mean)
    return Microphysics0MEvaluator(cm_params, sat_eval, Φ)
end

"""
    (eval::Microphysics0MEvaluator)(T_hat, q_hat)

Evaluate the 0-moment tendency at one quadrature point `(T_hat, q_hat)` [K, kg/kg].

Diagnoses the local condensate by saturation adjustment, then calls
`CM0.remove_precipitation` with the condensate floored at zero.

# Returns

NamedTuple with `dq_tot_dt` [kg/kg/s] and the energy-flux product
`dq_e = dq_tot_dt · e_tot_hlpr` [W/kg]. The product is formed per point so
that its SGS average is the true energy sink `E[dq·e]` (averaging `dq` and
`e` separately and multiplying the means would drop their covariance).
"""
@inline function (eval::Microphysics0MEvaluator)(T_hat, q_hat)
    # Diagnose condensate via saturation adjustment
    sa = eval.sat_eval(T_hat, q_hat)

    # Compute saturation specific humidity for supersaturation threshold
    q_vap_sat = TD.q_vap_saturation(
        eval.sat_eval.thermo_params, T_hat, eval.sat_eval.ρ,
    )

    # Compute 0M dq_tot_dt at this quadrature point
    dq_tot_dt = CM0.remove_precipitation(
        eval.cm_params.precip, max(zero(sa.q_liq), sa.q_liq),
        max(zero(sa.q_ice), sa.q_ice), q_vap_sat,
    )
    # Energy helper at this quadrature point using the locally-diagnosed
    # condensate; returned as the product with dq_tot_dt (see docstring).
    e_tot_hlpr = e_tot_0M_precipitation_sources_helper(
        eval.sat_eval.thermo_params, T_hat, sa.q_liq, sa.q_ice, eval.Φ,
    )
    return (; dq_tot_dt, dq_e = dq_tot_dt * e_tot_hlpr)
end

"""
    microphysics_tendencies_0m(SG_quad, cmp, thp, ρ, T, q_tot_nonneg, T′T′, q′q′, corr_Tq, Φ, dt)
    microphysics_tendencies_0m(cmp, thp, ρ, T, q_tot_nonneg, q_liq, q_ice, Φ, dt)

Compute 0-moment microphysics tendencies.

The quadrature form integrates over the joint SGS PDF of `(T, q_tot)`: at each
quadrature point, condensate is diagnosed from saturation excess (see
`Microphysics0MEvaluator`), then the 0M precipitation-removal tendency is
computed and SGS-averaged.

The form without `SG_quad` is used in EDMF updrafts, or to compute the grid-mean
tendency without accounting for fluctuations; it evaluates the 0M tendencies from
the provided point values of temperature and specific humidities.

In both forms, the total water sink is limited by the available `q_tot_nonneg`
via `apply_0m_tendency_limit`.

# Arguments

  - `SG_quad`: `SGSQuadrature` configuration.
  - `cmp`, `thp`: Cloud microphysics and thermodynamics parameters.
  - `ρ`, `T`: Air density [kg/m³] and temperature [K].
  - `q_tot_nonneg`, `q_liq`, `q_ice`: Total water, liquid, and ice specific
    humidities [kg/kg].
  - `T′T′`: Variance of temperature ``\\langle T'^2 \\rangle`` [K²].
  - `q′q′`: Variance of `q_tot` ``\\langle q'^2 \\rangle`` [(kg/kg)²].
  - `corr_Tq`: Correlation coefficient corr(T′, q′) [-].
  - `Φ`: Geopotential energy [J/kg].
  - `dt`: Model timestep [s].

# Returns

NamedTuple with `dq_tot_dt` [kg/kg/s] and `e_tot_hlpr` [J/kg]. In the
quadrature form, `e_tot_hlpr` is the flux-weighted helper
`E[dq·e] / E[dq]`, so downstream products `dq_tot_dt · e_tot_hlpr`
reconstruct the true SGS-averaged energy sink `E[dq·e]` — including after
the limiter, which scales mass and energy by the same factor. The
flux-weighted helper is a `dq`-weighted average of the per-point helper
values (all `dq` share one sign), so it lies within their range. It is
zero where nothing precipitates, which carries no energy because
`dq_tot_dt` is zero there too.
"""
@inline function microphysics_tendencies_0m(
    SG_quad, cmp, thp, ρ, T, q_tot_nonneg, T′T′, q′q′, corr_Tq, Φ, dt,
)
    FT = typeof(ρ)
    # Create GPU-safe functor (Φ is constant within a grid cell)
    # The evaluator does saturation adjustment, computes saturation vapor pressure
    # and computes the total water sink and energy-flux product from 0M microphysics
    evaluator = Microphysics0MEvaluator(cmp, thp, ρ, T, Φ)
    # Integrate over quadrature points; dq_tot_dt and the product dq·e are
    # averaged over the SGS distribution.
    (; dq_tot_dt, dq_e) = integrate_over_sgs(
        evaluator, SG_quad, q_tot_nonneg, T, q′q′, T′T′, corr_Tq,
    )
    # Flux-weighted energy helper: E[dq·e] / E[dq]. The ratio is stable for
    # any strictly negative mean sink because numerator and denominator share
    # the dq scale. The 0M sink is nonpositive at every quadrature point and
    # the weights are positive, so `E[dq] = 0` means no point precipitates and
    # the energy change is zero too.
    e_tot_hlpr = ifelse(dq_tot_dt < zero(FT), dq_e / dq_tot_dt, zero(FT))
    # Apply limiter
    dq_tot_dt = apply_0m_tendency_limit(dq_tot_dt, q_tot_nonneg, dt)

    return (; dq_tot_dt, e_tot_hlpr)
end
@inline function microphysics_tendencies_0m(
    cmp, thp, ρ, T, q_tot_nonneg, q_liq, q_ice, Φ, dt,
)
    # Computes saturation vapor pressure, total water sink and energy helper
    # based on provided mean temperature, total water, liquid and ice specific humidities.
    # Does not take into account SGS fluctuations.
    q_vap_sat = TD.q_vap_saturation(thp, T, ρ)
    dq_tot_dt = CM0.remove_precipitation(
        cmp.precip, max(zero(q_liq), q_liq), max(zero(q_ice), q_ice), q_vap_sat,
    )
    e_tot_hlpr = e_tot_0M_precipitation_sources_helper(thp, T, q_liq, q_ice, Φ)

    # Apply limiter
    dq_tot_dt = apply_0m_tendency_limit(dq_tot_dt, q_tot_nonneg, dt)

    return (; dq_tot_dt, e_tot_hlpr)
end

"""
    wet_bulb_vapor_deficit(thp, RH_c, q_sat, q_vap, L, T)

Vapor [kg/kg] that evaporation into air at temperature `T` can add before the
latent cooling (latent heat `L`) brings the air to `RH_c` times saturation,
where `q_sat` is the saturation specific humidity over the evaporating phase:
`max(RH_c q_sat - q_vap, 0) / (1 + RH_c L² q_sat / (c_p R_v T²))`.
"""
@inline function wet_bulb_vapor_deficit(thp, RH_c, q_sat, q_vap, L, T)
    cp_d = TD.Parameters.cp_d(thp)
    R_v = TD.Parameters.R_v(thp)
    return max(RH_c * q_sat - q_vap, zero(q_sat)) /
           (1 + RH_c * L^2 * q_sat / (cp_d * R_v * T^2))
end

"""
    precipitation_evaporation_step(evaporation, thp, dt, state, input)

One level of the top-down scan of the 0-moment precipitation flux with
below-cloud evaporation of rain and sublimation of snow in
`Coupled0MGridMeanSweep` and `Coupled0MEDMFXSweep`, with the
`CMP.Evaporation0M` parameters `evaporation` (only called when evaporation is
on).

`state = (F_r, F_s, G_r, G_s)` holds the rain and snow fluxes [kg m⁻² s⁻¹]
entering the cell from above and the downward energy fluxes [W m⁻²] they carry
(the energy the precipitation was removed from the air with, minus what
returned with the water that evaporated above). `input` is the tuple
`(S_r, S_s, Se_r, Se_s, Δz, ρ_env, ρa_env, T, p_over_ps, q_vap)`: the rain and
snow produced in the cell [kg m⁻³ s⁻¹] and the energy removed from the air with
them [W m⁻³], the layer depth `J / A_sfc` of the column integral, and the
density, mass per unit volume of the grid box, temperature, pressure divided by
surface pressure and vapor specific humidity of the air into which
precipitation evaporates.

Returns `(F_r, F_s, G_r, G_s, ρE_r, ρE_s, ρe_r, ρe_s)`: the fluxes leaving
the cell at its bottom, and the evaporation rates [kg m⁻³ s⁻¹] and their
energies [W m⁻³] in the cell.

The incoming fluxes evaporate at `ρa_env` times
`CloudMicrophysics.Microphysics0M.evaporate_precipitation`, rain against
saturation over liquid and snow against saturation over ice (over liquid above
freezing). Each rate is limited by the flux falling into the cell and by the
wet-bulb vapor deficit of its phase (`wet_bulb_vapor_deficit`, over liquid with
`L_v` for rain and over ice with `L_s` for snow below freezing); their sum is
limited by the larger of the two wet-bulb deficits.

The evaporated water returns the flux-mean specific energy it was removed from
the air with, `G / F` of its phase, so `ρe = ρE G / F` and the energy flux
leaving the cell is `G + (Se - ρe) Δz`. Precipitation that evaporates entirely
therefore leaves no energy flux behind: `G = 0` wherever `F = 0`.
"""
@inline function precipitation_evaporation_step(
    evaporation, thp, dt, state, input,
)
    (F_r, F_s, G_r, G_s) = state
    (S_r, S_s, Se_r, Se_s, Δz, ρ_env, ρa_env, T, p_over_ps, q_vap) = input
    (; RH_c) = evaporation
    FT = typeof(F_r)
    ρa = max(ρa_env, zero(FT))
    q_sat_liq = TD.q_vap_saturation(thp, T, ρ_env, TD.Liquid())
    # Snow uses ice saturation below freezing and liquid saturation above it
    # (where the extrapolated ice curve exceeds the liquid one).
    q_sat_ice = TD.q_vap_saturation(thp, T, ρ_env, TD.Ice())
    snow_over_ice = q_sat_ice < q_sat_liq
    q_sat_sno = ifelse(snow_over_ice, q_sat_ice, q_sat_liq)
    L_sno = ifelse(
        snow_over_ice, TD.latent_heat_sublim(thp, T), TD.latent_heat_vapor(thp, T),
    )
    E_r = CM0.evaporate_precipitation(evaporation, q_vap, q_sat_liq, p_over_ps, F_r)
    E_s = CM0.evaporate_precipitation(evaporation, q_vap, q_sat_sno, p_over_ps, F_s)
    Δq_wb_liq = wet_bulb_vapor_deficit(
        thp, RH_c, q_sat_liq, q_vap, TD.latent_heat_vapor(thp, T), T,
    )
    Δq_wb_sno = wet_bulb_vapor_deficit(thp, RH_c, q_sat_sno, q_vap, L_sno, T)
    ρE_r = min(ρa * E_r, F_r / Δz, ρa * Δq_wb_liq / dt)
    ρE_s = min(ρa * E_s, F_s / Δz, ρa * Δq_wb_sno / dt)
    ρE_max = ρa * max(Δq_wb_liq, Δq_wb_sno) / dt
    ρE = ρE_r + ρE_s
    scale = ifelse(ρE > ρE_max, ρE_max / ρE, one(FT))
    ρE_r *= scale
    ρE_s *= scale
    # Energy returned with the evaporated water: flux-mean specific energy
    # `G / F` (irrelevant where F = 0, where also ρE = 0). Since ρE ≤ F / Δz,
    # at most the incoming energy flux is returned.
    ρe_r = ρE_r * G_r / max(F_r, floatmin(FT))
    ρe_s = ρE_s * G_s / max(F_s, floatmin(FT))
    # Fluxes leaving the cell at its bottom face, kept non-negative against
    # roundoff in `F - (F / Δz) Δz`; no energy flux without a water flux.
    F_r_out = max(F_r + (S_r - ρE_r) * Δz, zero(FT))
    F_s_out = max(F_s + (S_s - ρE_s) * Δz, zero(FT))
    G_r_out = ifelse(F_r_out > 0, G_r + (Se_r - ρe_r) * Δz, zero(FT))
    G_s_out = ifelse(F_s_out > 0, G_s + (Se_s - ρe_s) * Δz, zero(FT))
    return (F_r_out, F_s_out, G_r_out, G_s_out, ρE_r, ρE_s, ρe_r, ρe_s)
end

###
### 1 Moment Microphysics
###

"""
    sgs_precip_shaft_threshold(a_p, sigma_S)

Threshold `S_star` on the centred saturation excess such that the shaft covers
the moistest fraction `a_p` of the Gaussian PDF of standard deviation `sigma_S`:

    S_star = σ_S · Φ⁻¹(1 − a_p)

`a_p` is clamped to `[eps, 1]`: `a_p = 1` places the threshold below the whole
PDF (uniform precipitation). The threshold is an edge of the conditional-moment
rule, so the node weight of the shaft (`_compact_rule_shaft_fraction`) is
`a_p` for any `a_p`, and it normalizes the placement.
"""
@inline function sgs_precip_shaft_threshold(a_p, sigma_S)
    FT = typeof(sigma_S)
    a = clamp(FT(a_p), eps(FT), one(FT))
    return sigma_S * normal_cdf_inv(one(FT) - a)
end

"""
    sgs_placement_factor(β, flag, shaft_frac)

Factor `φ` on a cell-mean quantity at a node when a fraction `β` of it is
confined to the flagged nodes (`flag = 1`, total node weight `shaft_frac`) and
the rest stays uniform,

    φ = (1 − β) + β · flag / shaft_frac,

so that the node mean of `φ` is 1 and the cell mean is conserved. `β = 0`
returns exactly 1; `shaft_frac = 0` falls back to uniform.
"""
@inline function sgs_placement_factor(β, flag, shaft_frac)
    FT = typeof(β)
    φ_in = ifelse(
        shaft_frac > zero(FT), flag / max(shaft_frac, eps(FT)), one(FT),
    )
    return (one(FT) - β) + β * φ_in
end

"""
    sgs_local_condensate(λ, shifted_excess, ξ_liq, ξ_ice, q_lcl, q_icl)

Local cloud liquid and cloud ice `(q_lcl_hat, q_icl_hat)` [kg/kg] at one
node from the reconstructed `shifted_excess = max(0, λ_lagrange + α S′)`,
the liquid fraction `λ`, the subdomain means `q_lcl`, `q_icl` and the uniform
fractions `ξ_liq`, `ξ_ice`:

    q_lcl_hat = (1 − ξ_liq) · λ · shifted_excess       + ξ_liq · q_lcl
    q_icl_hat = (1 − ξ_ice) · (1 − λ) · shifted_excess + ξ_ice · q_icl

`ξ = 0` is the excess reconstruction (the species sits only where the node is
saturated, in proportion to its excess); `ξ = 1` is the uniform distribution (the
species is the subdomain mean at every node). Either end, and any blend, conserves
the node mean of the species in cells with condensate, since the excess
share has mean `λ q_c = q_lcl` (resp. `(1 − λ) q_c = q_icl`) by construction of
`λ_lagrange`.
"""
@inline function sgs_local_condensate(λ, shifted_excess, ξ_liq, ξ_ice, q_lcl, q_icl)
    q_lcl_hat = (1 - ξ_liq) * (λ * shifted_excess) + ξ_liq * q_lcl
    q_icl_hat = (1 - ξ_ice) * ((1 - λ) * shifted_excess) + ξ_ice * q_icl
    return (q_lcl_hat, q_icl_hat)
end

"""
    SGSMicrophysicsOptions{FT}

Scalar options of the 1M quadrature microphysics, built by
`sgs_microphysics_options` and broadcast as a scalar (see that function).
"""
@params struct SGSMicrophysicsOptions{FT}
    ξ_liq::FT
    ξ_ice::FT
    precip_incloud_fraction::FT
    precip_frac_floor::FT
end
Base.broadcastable(o::SGSMicrophysicsOptions) = tuple(o)

"""
    sgs_microphysics_options(params)

The per-run scalar options of the 1M quadrature microphysics as one
`SGSMicrophysicsOptions` (`ξ_liq`, `ξ_ice`, and the
precipitation-placement keys), so the tendency broadcast passes one argument
instead of four: a broadcast with more than ~30 arguments falls off Julia's
specialized `Broadcast._getindex` path and allocates inside the GPU kernel.
Errors if the placement is on (`sgs_precip_incloud_fraction > 0`) with a
non-positive `sgs_precip_fraction_floor`, which would leave the concentration
of the precipitation on the shaft nodes unbounded.
"""
function sgs_microphysics_options(params)
    β_p = CAP.sgs_precip_incloud_fraction(params)
    floor = CAP.sgs_precip_fraction_floor(params)
    # The floor bounds the factor on the shaft nodes' precipitation,
    # φ_p ≤ (1 − β_p) + β_p / floor (`sgs_placement_factor`).
    β_p > 0 && !(floor > 0) &&
        error(
            "sgs_precip_fraction_floor must be positive when \
            sgs_precip_incloud_fraction > 0 (got $(floor)): it bounds the \
            concentration of the precipitation on the shaft nodes.",
        )
    return SGSMicrophysicsOptions(;
        ξ_liq = CAP.sgs_liquid_uniform_fraction(params),
        ξ_ice = CAP.sgs_ice_uniform_fraction(params),
        precip_incloud_fraction = β_p,
        precip_frac_floor = floor,
    )
end

###
### 2 Moment Microphysics
###

"""
    compute_prescribed_aerosol_properties!(
        seasalt_num, seasalt_mean_radius, sulfate_num,
        prescribed_aerosol_field, aerosol_params,
    )

Compute prescribed sea salt and sulfate aerosol number concentrations and the sea
salt geometric mean radius, overwriting the first three arguments.

Aerosol mass mixing ratios are converted to number concentrations using the
per-mode particle radii and densities in `aerosol_params`. Sea salt aggregates all
available `:SSLT0X` modes; its geometric mean radius is the number-weighted mean of
`log(radius)`, exponentiated.

# Arguments

  - `seasalt_num`: Overwritten with the total sea salt number concentration [kg⁻¹].
  - `seasalt_mean_radius`: Overwritten with the sea salt geometric mean radius [m],
    set to zero where no sea salt is present.
  - `sulfate_num`: Overwritten with the total sulfate number concentration [kg⁻¹].
  - `prescribed_aerosol_field`: Container of aerosol mass mixing ratios (e.g.
    `:SSLT01`, `:SO4`) [kg/kg].
  - `aerosol_params`: Aerosol properties (density, mode radius, geometric standard
    deviation, hygroscopicity).

The return value is unused; the results are the mutated arguments.
"""
function compute_prescribed_aerosol_properties!(
    seasalt_num, seasalt_mean_radius, sulfate_num,
    prescribed_aerosol_field, aerosol_params,
)

    FT = eltype(aerosol_params)
    @. seasalt_num = 0
    @. seasalt_mean_radius = 0
    @. sulfate_num = 0

    # Get aerosol concentrations if available
    seasalt_names = (:SSLT01, :SSLT02, :SSLT03, :SSLT04, :SSLT05)
    seasalt_radius_props =
        (:SSLT01_radius, :SSLT02_radius, :SSLT03_radius, :SSLT04_radius, :SSLT05_radius)
    sulfate_names = (:SO4,)
    for aerosol_name in propertynames(prescribed_aerosol_field)
        if aerosol_name in seasalt_names
            # Find the index of the sea salt mode to get the corresponding radius property
            idx = findfirst(isequal(aerosol_name), seasalt_names)
            seasalt_particle_radius = getproperty(aerosol_params, seasalt_radius_props[idx])
            seasalt_particle_mass =
                FT(4 / 3 * pi) *
                seasalt_particle_radius^3 *
                aerosol_params.seasalt_density
            seasalt_mass = getproperty(prescribed_aerosol_field, aerosol_name)
            @. seasalt_num += seasalt_mass / seasalt_particle_mass
            @. seasalt_mean_radius +=
                seasalt_mass / seasalt_particle_mass *
                log(seasalt_particle_radius)
        elseif aerosol_name in sulfate_names
            sulfate_particle_mass =
                FT(4 / 3 * pi) *
                aerosol_params.sulfate_radius^3 *
                aerosol_params.sulfate_density
            sulfate_mass = getproperty(prescribed_aerosol_field, aerosol_name)
            @. sulfate_num += sulfate_mass / sulfate_particle_mass
        end
    end
    # Compute geometric mean radius of the log-normal distribution:
    # exp(weighted average of log(radius))
    @. seasalt_mean_radius =
        ifelse(seasalt_num == 0, 0, exp(seasalt_mean_radius / seasalt_num))
end

"""
    aerosol_activation_sources(
        act_params, seasalt_num, seasalt_mean_radius, sulfate_num,
        qₜ, qₗ, qᵢ, nₗ, ρ, w, cmp, thermo_params, T, p, dt, aerosol_params,
    )

Compute the cloud droplet number source from aerosol activation, following the
Abdul-Razzak and Ghan (2000) parameterization.

Activation of a bimodal (sea salt plus sulfate) aerosol distribution is evaluated
at the local supersaturation and vertical velocity, and the activated number
`n_act` is relaxed onto the existing droplet number over one timestep:
`(n_act - nₗ) / dt`.

Three guards keep the result physical and keep CloudMicrophysics from throwing:

  - Early return of zero if the environment cannot activate aerosol, namely for
    subsaturated air (`S < 0`), negligible total aerosol number, non-positive
    vertical velocity, non-positive mode radii, or non-finite `S`, `T`, or `p`.
  - Zero if the diagnosed maximum supersaturation `S_max` is below the ambient
    supersaturation `S`, or if `n_act` is not finite.
  - Zero if `n_act < nₗ`, so activation never removes existing droplets; the
    tendency is one-sided by construction.

# Arguments

  - `act_params`: Aerosol activation parameters (`AerosolActivationParameters`).
  - `seasalt_num`: Sea salt number concentration per mass of air [kg⁻¹].
  - `seasalt_mean_radius`: Geometric mean dry radius of the sea salt mode [m].
  - `sulfate_num`: Sulfate number concentration per mass of air [kg⁻¹].
  - `qₜ`: Total water specific humidity [kg/kg].
  - `qₗ`: Liquid water (cloud plus rain) specific humidity [kg/kg].
  - `qᵢ`: Ice water (cloud ice plus snow) specific humidity [kg/kg].
  - `nₗ`: Liquid (cloud droplet plus rain drop) number concentration per mass
    of air [kg⁻¹].
  - `ρ`: Air density [kg/m³].
  - `w`: Vertical velocity [m/s].
  - `cmp`: `CMP.Microphysics2MParams` parameters.
  - `thermo_params`: Thermodynamics parameters.
  - `T`: Air temperature [K].
  - `p`: Air pressure [Pa].
  - `dt`: Model timestep [s].
  - `aerosol_params`: Prescribed aerosol properties (sea salt and sulfate widths,
    radii, hygroscopicities).

# Returns

Tendency of cloud droplet number concentration per mass of air [kg⁻¹/s], zero or
positive.
"""
function aerosol_activation_sources(
    act_params, seasalt_num, seasalt_mean_radius, sulfate_num,
    qₜ, qₗ, qᵢ, nₗ, ρ, w, cmp, thermo_params, T, p, dt, aerosol_params,
)
    FT = eltype(nₗ)
    air_params = cmp.warm_rain.air_properties
    q_vap = qₜ - qₗ - qᵢ
    S = TD.supersaturation(thermo_params, q_vap, ρ, T, TD.Liquid())
    n_aer = seasalt_num + sulfate_num

    # Extract aerosol properties
    seasalt_std = aerosol_params.seasalt_std
    seasalt_kappa = aerosol_params.seasalt_kappa
    sulfate_radius = aerosol_params.sulfate_radius
    sulfate_std = aerosol_params.sulfate_std
    sulfate_kappa = aerosol_params.sulfate_kappa

    # Early exit for invalid inputs (negative supersaturation, no aerosols, or
    # non-physical values that would cause DomainError in CMP)
    invalid_inputs =
        (S < FT(0)) || (n_aer < ϵ_numerics(FT)) || (w <= FT(0)) ||
        (seasalt_mean_radius <= FT(0)) || (sulfate_radius <= FT(0)) ||
        !isfinite(S) || !isfinite(T) || !isfinite(p)

    # Short-circuit to avoid expensive CMAA calls that may throw DomainError
    if invalid_inputs
        return FT(0)
    end

    # Mode_κ constructor: (r_dry, stdev, N, vol_mix_ratio, mass_mix_ratio, molar_mass, kappa)
    # For single-component aerosols, vol_mix_ratio and mass_mix_ratio are (1,).
    # NOTE: molar_mass is set to (0,) because it is NOT USED by the functions we call
    # (max_supersaturation, N_activated_per_mode, total_N_activated). These only use
    # vol_mix_ratio and kappa for Mode_κ hygroscopicity calculations. However, if
    # M_activated_per_mode were ever called, it would incorrectly return 0 due to this.
    # TODO: Add proper molar masses (seasalt ~58.44 g/mol NaCl, sulfate ~132.14 g/mol (NH4)2SO4)
    # to the prescribed_aerosol_params if M_activated is needed in the future.
    seasalt_mode = CMAM.Mode_κ(
        seasalt_mean_radius,                 # r_dry: geometric mean dry radius [m]
        seasalt_std,                         # stdev: geometric standard deviation
        max(FT(0), seasalt_num) * ρ,         # N: number concentration [#/m³]
        (FT(1),),                            # vol_mix_ratio: volume mixing ratio (pure component)
        (FT(1),),                            # mass_mix_ratio: mass mixing ratio (pure component)
        (FT(0),),                            # molar_mass: [kg/mol] (unused, see note above)
        (seasalt_kappa,),                    # kappa: hygroscopicity parameter
    )
    sulfate_mode = CMAM.Mode_κ(
        sulfate_radius,                      # r_dry: geometric mean dry radius [m]
        sulfate_std,                         # stdev: geometric standard deviation
        max(FT(0), sulfate_num) * ρ,         # N: number concentration [#/m³]
        (FT(1),),                            # vol_mix_ratio: volume mixing ratio (pure component)
        (FT(1),),                            # mass_mix_ratio: mass mixing ratio (pure component)
        (FT(0),),                            # molar_mass: [kg/mol] (unused, see note above)
        (sulfate_kappa,),                    # kappa: hygroscopicity parameter
    )
    distribution = CMAM.AerosolDistribution((seasalt_mode, sulfate_mode))
    args = (
        act_params, distribution, air_params, thermo_params,
        T, p, w, qₜ, qₗ, qᵢ, nₗ * ρ, FT(0),
    )

    # Compute maximum supersaturation and activated aerosol number
    S_max = CMAA.max_supersaturation(args...)
    n_act = CMAA.total_N_activated(args...) / ρ

    # Determine tendency: zero if supersaturation too low,
    # NaN result, or activation would decrease droplet count
    return ifelse(
        S_max < S || !isfinite(n_act) || n_act < nₗ,
        FT(0),
        (n_act - nₗ) / dt,
    )
end

import ClimaComms
import Thermodynamics as TD
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.Common as CMCO
import CloudMicrophysics.Utilities as CMU
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.Microphysics0M as CM0
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.AerosolModel as CMAM
import CloudMicrophysics.AerosolActivation as CMAA

"""
    ColdIceSnowAccretion <: CMP.MicrophysicsOption

Temperature-gated cloud-ice to snow accretion option for 1-moment
microphysics:

    E_is(T) = e_0,                                          T ≥ T_ref
    E_is(T) = max(e_min, e_0 * exp(slope * (T - T_ref))),   T < T_ref

where `(; e, T_ref, slope, e_min)` are stored once at startup in
`mp.process_params.cloud_ice_snow_accretion` (`sizeof(mp) == 0 B`, zero
per-call allocations). Exact `0-ULP` parity with `CMP.CloudIceSnowAccretion`
for `T ≥ T_ref`.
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

"""
    ColdSnowAutoconversion <: CMP.MicrophysicsOption

Temperature-gated cloud-ice to snow autoconversion option for 1-moment
microphysics (Lin et al. 1983, Eq. 21):

    S_acnv(q_icl, T) = base_rate,                               T ≥ T_ref
    S_acnv(q_icl, T) = base_rate * exp(slope * (T - T_ref)),    T < T_ref

where `base_rate = logistic_function_integral(q_icl, q_threshold, k, trnslt) / τ`
and `(; τ, q_threshold, k, trnslt, T_ref, slope)` are stored once at startup in
`mp.process_params.snow_autoconversion`. Matches `CMP.NoSupersaturation` to
`0-ULP` for `T ≥ T_ref`.
"""
struct ColdSnowAutoconversion <: CMP.MicrophysicsOption end
@inline CMP.process_field(::ColdSnowAutoconversion) = :snow_autoconversion
@inline CMP.expected_process_params(::Type{ColdSnowAutoconversion}) =
    (:τ, :q_threshold, :k, :trnslt, :T_ref, :slope)

@inline function CM1.conv_q_icl_to_q_sno(
    opt::ColdSnowAutoconversion,
    mp,
    tps,
    micro,
    thermo,
    sd = nothing,
)
    (; τ, q_threshold, k, trnslt, T_ref, slope) = CMP.process_params(mp, opt)
    T = thermo.T
    base_rate =
        CMCO.logistic_function_integral(micro.q_icl, q_threshold, k, trnslt) / τ
    T_ref_T = oftype(T, T_ref)
    ΔT = min(zero(T), T - T_ref_T)
    return ifelse(
        T >= T_ref_T,
        base_rate,
        base_rate * exp(oftype(T, slope) * ΔT),
    )
end

"""
    TempDependentSnowPDF{FT} <: CMP.ParametersType

Temperature-dependent exponential snow PSD intercept in radius coordinates
(Field et al. 2005, Eq. 5; `n0 = 2 N_0D = 27 N_0,23*`):

    n0(q_sno, T) = n0_ref * exp(min(slope * max(0, T_ref - T), log_ratio_max))

for `q_sno > ϵ_numerics(q_sno)`, and `0` otherwise. `log_ratio_max` stores
`log(n0_max / n0_ref)` once at construction.
"""
struct TempDependentSnowPDF{FT} <: CMP.ParametersType
    n0_ref::FT
    slope::FT
    T_ref::FT
    n0_max::FT
    log_ratio_max::FT
end
Base.eltype(::TempDependentSnowPDF{FT}) where {FT} = FT
Base.eltype(::Type{TempDependentSnowPDF{FT}}) where {FT} = FT

@inline _snow_r0_power((; r0, me, Δm)::CMP.ParticleMass) = r0^(me + Δm)

@inline function CM1.get_n0(
    pdf::TempDependentSnowPDF{FT},
    q_sno,
    ρ,
    T,
) where {FT}
    ϵ = CMU.ϵ_numerics(q_sno)
    ΔT = max(zero(T), oftype(T, pdf.T_ref) - T)
    exponent = min(oftype(T, pdf.slope) * ΔT, oftype(T, pdf.log_ratio_max))
    n0 = oftype(T, pdf.n0_ref) * exp(exponent)
    return ifelse(q_sno > ϵ, n0, zero(n0))
end

@inline function CM1.lambda_inverse(
    ::TempDependentSnowPDF,
    mass::CMP.ParticleMass,
    q,
    ρ,
    n0,
)
    FT = CMU.promote_typeof(q, ρ, n0)
    (; r0, m0, me, Δm, χm, gamma_coeff) = mass
    qp = CMU.clamp_to_nonneg(q)
    ρp = CMU.clamp_to_nonneg(ρ)
    denom = χm * m0 * max(n0, CMU.ϵ_numerics(n0)) * gamma_coeff
    λ_inv = (ρp * qp * CMU.precomputed(_snow_r0_power, mass) / denom)^(
        1 / (me + Δm + 1)
    )
    return max(r0 * FT(1e-5), λ_inv)
end

const TempSnowMP1M = CMP.Microphysics1MParams{
    <:Any,
    <:Any,
    <:Any,
    <:CMP.PrecipPhaseParams1M{
        <:Any,
        <:CMP.Snow{<:Any, <:TempDependentSnowPDF, <:Any, <:Any, <:Any, <:Any},
    },
    <:Any,
    <:Any,
    <:Any,
}

@inline function CM1.size_distr_parameters(mp::TempSnowMP1M, micro, thermo)
    (; q_rai, q_sno, q_icl) = micro
    (; ρ, T) = thermo
    snow = mp.precip.snow
    n0_sno = CM1.get_n0(snow.pdf, q_sno, ρ, T)
    return (;
        λ_inv_rai = CM1.lambda_inverse(
            mp.precip.rain.pdf, mp.precip.rain.mass, q_rai, ρ,
        ),
        n0_rai = CM1.get_n0(mp.precip.rain.pdf, q_rai, ρ),
        v0_rai = CM1.get_v0(mp.terminal_velocity.rain, ρ),
        λ_inv_sno = CM1.lambda_inverse(
            snow.pdf, snow.mass, q_sno, ρ, n0_sno,
        ),
        n0_sno,
        v0_sno = CM1.get_v0(mp.terminal_velocity.snow, ρ),
        λ_inv_icl = CM1.lambda_inverse(
            mp.cloud.ice.pdf, mp.cloud.ice.mass, q_icl, ρ,
        ),
        n0_icl = CM1.get_n0(mp.cloud.ice.pdf),
    )
end

@inline function CM1._snow_subl_dep_coeff(
    mp::TempSnowMP1M,
    tps,
    q_sno,
    ρ,
    T,
)
    (; pdf, mass) = mp.precip.snow
    vel = mp.terminal_velocity.snow
    n0 = CM1.get_n0(pdf, q_sno, ρ, T)
    v0 = CM1.get_v0(vel, ρ)
    λ_inv = CM1.lambda_inverse(pdf, mass, q_sno, ρ, n0)
    return CM1._snow_subl_dep_coeff(mp, tps, ρ, T, n0, v0, λ_inv)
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
`BMT.bulk_microphysics_tendencies(BMT.Microphysics0Moment(), ...)`.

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
    dq_tot_dt = BMT.bulk_microphysics_tendencies(
        BMT.Microphysics0Moment(), eval.cm_params, eval.sat_eval.thermo_params,
        T_hat, sa.q_liq, sa.q_ice, q_vap_sat,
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
    dq_tot_dt = BMT.bulk_microphysics_tendencies(
        BMT.Microphysics0Moment(), cmp, thp, T, q_liq, q_ice, q_vap_sat,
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

One level of the top-down scan (`Operators.column_accumulate!` with
`reverse = true`) of the 0-moment precipitation flux with below-cloud
evaporation of rain and sublimation of snow, with the `CMP.Evaporation0M`
parameters `evaporation` (only called when evaporation is on).

`state = (F_r, F_s, G_r, G_s, ρE_r, ρE_s, ρe_r, ρe_s)` holds the rain and
snow fluxes [kg m⁻² s⁻¹] entering the cell from above (on output: leaving it at
the bottom), the downward energy fluxes [W m⁻²] they carry (the energy the
precipitation was removed from the air with, minus what returned with the water
that evaporated above), and the evaporation rates [kg m⁻³ s⁻¹] and their
energies [W m⁻³] of the cell above. `input` is the tuple
`(S_r, S_s, Se_r, Se_s, Δz, ρ_env, ρa_env, T, p_over_ps, q_vap)`: the rain and
snow produced in the cell [kg m⁻³ s⁻¹] and the energy removed from the air with
them [W m⁻³], the column-integration layer depth, and the density, mass per
unit volume of the grid box, temperature, pressure divided by surface pressure
and vapor specific humidity of the air into which precipitation evaporates.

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

# `mp` and `tps` may arrive `Val`-wrapped. A `Val{p}()` is zero-size and carries
# its value in its type, so the field costs nothing and the parameters fold to
# literals instead of being read back from the struct -- worth 162 registers and
# a doubling of occupancy in the SGS quadrature kernel, which is latency-bound
# at the 255-register cap. `_unwrapped` is the identity for bare parameters.
@inline _unwrapped(p) = p
@inline _unwrapped(::Val{P}) where {P} = P

# Only on the device. A struct type parameter is boxed, so on the host each use
# copies it back out and allocates per point; the device compiler has no heap
# and folds it to a literal instead.
@inline _fold(::ClimaComms.AbstractCPUDevice, p) = p
@inline _fold(::ClimaComms.AbstractDevice, p) = Val(p)

"""
    Microphysics1MEvaluator{S, MP, TPS, FT, Args}

GPU-safe functor evaluating 1-moment microphysics tendencies at the nodes of
the conditional-moment rule (`sum_over_conditional_nodes`).

The local condensate at each point follows the truncated-Gaussian
Lagrange-multiplier closure described in `microphysics_tendencies_1m`.
Precipitation (`q_rai`, `q_sno`), the liquid fraction `λ`, and the closure
quantities (`λ_lagrange`, `λ_eq`, `mu_S`, `α`) are grid-cell constants held fixed across
the nodes.

# Fields

  - `scheme`: CloudMicrophysics scheme tag (e.g. `BMT.Microphysics1Moment()`).
  - `mp`, `tps`: Microphysics and thermodynamics parameters.
  - `ρ`: Air density [kg/m³].
  - `w`: Physical vertical velocity [m/s], used for velocity-dependent
    rain autoconversion.
  - `q_rai`, `q_sno`: Rain and snow specific humidity [kg/kg], clamped
    non-negative by the caller.
  - `λ`: Thermodynamic liquid fraction [-].
  - `ξ_liq`, `ξ_ice`: Uniform fractions of cloud liquid and cloud ice over the
    nodes [-].
  - `q_lcl`, `q_icl`: Subdomain-mean cloud liquid and cloud ice [kg/kg].
  - `λ_lagrange`: Lagrange multiplier enforcing
    `E[max(0, λ_lagrange + α·S′)] = q_c` (`_compute_sgs_moments`) [kg/kg].
  - `λ_eq`: Equilibrium Lagrange multiplier enforcing
    `E[max(0, λ_eq + S′)] = q_c_eq` (with `α = 1`), from which the
    node saturation excess of cloudy equilibrium nodes is reconstructed [kg/kg].
  - `mu_S`: Linearized SGS mean saturation excess `q_tot − q_sat(T, ρ)` [kg/kg].
  - `α`: Variance fidelity parameter [-].
  - `β_precip`, `shaft_frac`: Precipitation-fraction placement of the cell-mean
    rain and snow onto the shaft nodes and the node weight of the shaft
    (`conditional_rule_shaft_fraction`); `β_precip = 0` disables it.
  - `dt`: Timestep used for the time-averaged process rates [s].
  - `nsubs`: Number of substeps in the tendency averaging.
  - `args`: Extra trailing arguments forwarded to the CloudMicrophysics call.
"""
struct Microphysics1MEvaluator{
    Mode <: BMT.TendencyMode, S, MP, TPS, FT, Args <: Tuple,
}
    mode::Mode         # BMT.LinearizedAverage() or BMT.Instantaneous()
    scheme::S
    mp::MP
    tps::TPS
    ρ::FT
    w::FT              # physical vertical velocity [m/s]
    # Precipitation
    q_rai::FT
    q_sno::FT
    λ::FT              # liquid fraction (from thermodynamics, held fixed)
    # Uniform fractions of each species over the nodes and the subdomain
    # means they draw on
    ξ_liq::FT
    ξ_ice::FT
    q_lcl::FT
    q_icl::FT
    # Truncated-Gaussian Lagrange multipliers, μ_S, and liquid fraction
    λ_lagrange::FT # Lagrange multiplier for actual condensate q_c
    λ_eq::FT       # equilibrium multiplier for q_c_eq (α = 1)
    mu_S::FT       # linearized SGS mean μ_S = q_tot_mean − q_sat(T_mean, ρ)
    α::FT          # variance fidelity parameter (from sgs_variance_fidelity)
    # Precipitation-fraction placement
    β_precip::FT
    β_sno::FT
    shaft_frac::FT
    # Numerical parameters (used by `BMT.LinearizedAverage()`; ignored for
    # `BMT.Instantaneous()`)
    dt::FT
    nsubs::Int
    args::Args
end

# Backward-compat constructor without species-separate `β_sno`: inherits `β_precip`.
@inline Microphysics1MEvaluator(
    mode::BMT.TendencyMode, scheme, mp, tps, ρ, w,
    q_rai, q_sno, λ,
    ξ_liq, ξ_ice, q_lcl, q_icl,
    λ_lagrange, λ_eq, mu_S, α,
    β_precip, shaft_frac,
    dt, nsubs, args,
) = Microphysics1MEvaluator(
    mode, scheme, mp, tps, ρ, w,
    q_rai, q_sno, λ,
    ξ_liq, ξ_ice, q_lcl, q_icl,
    λ_lagrange, λ_eq, mu_S, α,
    β_precip, β_precip, shaft_frac,
    dt, nsubs, args,
)

# Without `λ_eq`: the grid-mean equilibrium multiplier `max(0, μ_S − q_rai − q_sno)`,
# as in `microphysics_tendencies_1m`.
@inline Microphysics1MEvaluator(
    mode, scheme, mp, tps, ρ, w,
    q_rai, q_sno, λ,
    ξ_liq, ξ_ice, q_lcl, q_icl,
    λ_lagrange, mu_S, α,
    β_precip, shaft_frac,
    dt, nsubs, args,
) = Microphysics1MEvaluator(
    mode, scheme, mp, tps, ρ, w,
    q_rai, q_sno, λ,
    ξ_liq, ξ_ice, q_lcl, q_icl,
    λ_lagrange, max(zero(ρ), mu_S - (q_rai + q_sno)), mu_S, α,
    β_precip, β_precip, shaft_frac,
    dt, nsubs, args,
)

# Backward-compat constructor: assume `BMT.LinearizedAverage()` when no mode
# is given. Keeps the pre-mode call sites (e.g. unit tests) working.
@inline Microphysics1MEvaluator(
    scheme::BMT.MicrophysicsScheme, mp, tps, ρ, w,
    args_rest...,
) = Microphysics1MEvaluator(
    BMT.LinearizedAverage(), scheme, mp, tps, ρ, w, args_rest...,
)

"""
    sgs_precip_shaft_threshold(a_p, sigma_S)

Threshold `S_star` on the centred saturation excess such that the shaft covers
the moistest fraction `a_p` of the Gaussian PDF of standard deviation `sigma_S`:

    S_star = σ_S · Φ⁻¹(1 − a_p)

`a_p` is clamped to `[eps, 1]`: `a_p = 1` places the threshold below the whole
PDF (uniform precipitation). The threshold is an edge of the conditional-moment
rule, so the node weight of the shaft (`conditional_rule_shaft_fraction`) is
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

# `@noinline` here is the SGS node function barrier. The functor body
# below (the shape-function partition, plus the heavy
# `BMT.average_bulk_microphysics_tendencies` call with its `nsubs`
# substep loop and 4×4 linearized operator) gets invoked at every node and
# temperature point of `sum_over_conditional_nodes`. Without the barrier those copies inline
# into one giant GPU broadcast kernel, pushing register pressure past the
# 255-reg hard cap and pinning occupancy at 12.5%. Marking the functor
# itself (vs a trivial forwarding wrapper) is the strongest signal we can
# give LLVM/NVPTX not to re-inline this — the body is multi-statement and
# meaningfully sized, so the late inliner won't undo it.
"""
    (eval::Microphysics1MEvaluator)(T_hat, q_tot_hat, flag_p, q_sat_hat)
    (eval::Microphysics1MEvaluator)(T_hat, q_tot_hat, flag_p)

Evaluate the 1-moment tendencies at one node `(T_hat, q_tot_hat)` [K, kg/kg]
with the node's shaft flag `flag_p` (`1` inside the precipitation shaft, `0`
outside; the intervals of the conditional-moment rule lie entirely on one
side of the shaft edge) and the saturation specific humidity `q_sat_hat` at
`(T_hat, ρ)`, which `_point_value` set the node's total water from and so has
to hand; the three-argument form evaluates it instead, for callers that reach
the evaluator from outside the node traversal.

The local cloud condensate is obtained from the centred saturation excess
`S′_hat = (q_tot_hat − q_sat(T_hat, ρ)) − mu_S`:

    shifted_excess = max(0, λ_lagrange + α · S′_hat)
    q_lcl_hat      = (1 − ξ_liq) · λ · shifted_excess       + ξ_liq · q_lcl
    q_icl_hat      = (1 − ξ_ice) · (1 − λ) · shifted_excess + ξ_ice · q_icl

The Lagrange multiplier `λ_lagrange` is set (in `_compute_sgs_moments`) so
that `E[shifted_excess] = q_c`, where `q_c = q_lcl + q_icl` is the grid-mean
*cloud* condensate, excluding precipitation. The reconstruction therefore
partitions `shifted_excess` into local cloud liquid and ice by the liquid
fraction; the uniform fractions `ξ_liq`, `ξ_ice` replace part of a
species' share by its subdomain mean at every node (see
`sgs_local_condensate`). Precipitation is held constant across
the nodes (up to the placement) and is accounted for downstream, where CloudMicrophysics
subtracts it from `q_tot` to diagnose the local vapor.

`q_tot_hat` is clamped non-negative first. Subsaturated nodes contribute zero
condensate but still drive rain evaporation and snow sublimation against the
local vapor.

# Returns

NamedTuple from `BMT.bulk_microphysics_tendencies(BMT.LinearizedAverage(), ...)`
with `dq_lcl_dt`, `dq_icl_dt`, `dq_rai_dt`, `dq_sno_dt` [kg/kg/s].
"""
@inline (eval::Microphysics1MEvaluator)(T_hat, q_tot_hat, flag_p) = eval(
    T_hat, q_tot_hat, flag_p,
    TD.q_vap_saturation(_unwrapped(eval.tps), T_hat, eval.ρ),
)
@noinline function (eval::Microphysics1MEvaluator)(
    T_hat, q_tot_hat, flag_p, q_sat_hat,
)
    FT = typeof(eval.ρ)
    q_tot_hat = max(FT(0), q_tot_hat)

    # Local cloud condensate from the Lagrange-multiplier closure.
    # The mass conservation equation is E[max(0, λ + α·S′)] = q_c, so the
    # local shifted excess at each node is λ + α·S′_hat where
    # S′_hat = (q_tot_hat − q_sat_hat) − μ_S is the centred saturation excess.
    # Precipitation in q_tot needs no special handling here: its mean level
    # cancels in the centred S′ (the level is re-anchored by λ_lagrange, set
    # by cloud-only q_c), and CloudMicrophysics subtracts q_rai/q_sno from
    # q_tot_hat when it diagnoses the local vapor. Subtracting them from the
    # cloud condensate as well would double-count them and break ⟨q_c^local⟩ = q_c.
    S′_hat = q_tot_hat - q_sat_hat - eval.mu_S
    αS′_hat = eval.α * S′_hat
    shifted_excess = max(FT(0), eval.λ_lagrange + αS′_hat)
    q_lcl_hat, q_icl_hat = sgs_local_condensate(
        eval.λ, shifted_excess, eval.ξ_liq, eval.ξ_ice, eval.q_lcl, eval.q_icl,
    )
    # Reconstruct the node saturation excess on cloudy equilibrium nodes from
    # `λ_eq` so that condensation and evaporation relax toward the continuous
    # truncated-Gaussian equilibrium `q_c_eq`, while preserving raw
    # subsaturation on clear nodes (`q_c_eq_hat == 0`) for below-cloud rain
    # evaporation and snow sublimation. The equilibrium node uses the
    # unattenuated fluctuation `S′_hat`: `α` attenuates only the actual
    # condensate, which lags equilibrium, and `λ_eq` has `α = 1`.
    q_c_eq_hat = max(FT(0), eval.λ_eq + S′_hat)
    q_precip = eval.q_rai + eval.q_sno
    S_raw_cloud = q_tot_hat - q_precip - q_sat_hat
    S_eff_cloud = ifelse(
        q_c_eq_hat > zero(FT),
        q_c_eq_hat,
        min(zero(FT), S_raw_cloud),
    )
    q_tot_eff = max(FT(0), q_sat_hat + S_eff_cloud + q_precip)

    # Precipitation-fraction placement: rain uses `β_precip` and snow uses
    # `β_sno` (identical to `β_precip` when unseparated, hitting the exact
    # single-factor 0-ULP path); the node total water is shifted by the sum of
    # species shifts so the node vapor, and hence condensate reconstruction, is
    # unchanged by the placement.
    q_rai_node, q_sno_node, q_tot_node =
        if eval.β_precip == eval.β_sno
            if eval.β_precip > zero(FT)
                φ_p = sgs_placement_factor(eval.β_precip, flag_p, eval.shaft_frac)
                shift = (φ_p - one(FT)) * q_precip
                (eval.q_rai * φ_p, eval.q_sno * φ_p, max(FT(0), q_tot_eff + shift))
            else
                (eval.q_rai, eval.q_sno, q_tot_eff)
            end
        else
            φ_r = ifelse(
                eval.β_precip > zero(FT),
                sgs_placement_factor(eval.β_precip, flag_p, eval.shaft_frac),
                one(FT),
            )
            φ_s = ifelse(
                eval.β_sno > zero(FT),
                sgs_placement_factor(eval.β_sno, flag_p, eval.shaft_frac),
                one(FT),
            )
            shift = (φ_r - one(FT)) * eval.q_rai + (φ_s - one(FT)) * eval.q_sno
            (eval.q_rai * φ_r, eval.q_sno * φ_s, max(FT(0), q_tot_eff + shift))
        end

    return _call_bmt_1m(
        eval.mode, eval.scheme, _unwrapped(eval.mp), _unwrapped(eval.tps),
        eval.ρ, T_hat, eval.w,
        q_tot_node, q_lcl_hat, q_icl_hat, q_rai_node, q_sno_node,
        eval.dt, eval.nsubs, eval.args,
    )
end

# Zero 1M tendency and clear-air predicate for cell-level SGS quadrature skips
# (pointwise early exits live in `CloudMicrophysics.BulkMicrophysicsTendencies`).
@inline zero_1m_tendency(::Type{FT}) where {FT} =
    (;
        dq_lcl_dt = zero(FT),
        dq_icl_dt = zero(FT),
        dq_rai_dt = zero(FT),
        dq_sno_dt = zero(FT),
    )
@inline no_1m_condensate(q_lcl, q_icl, q_rai, q_sno) =
    (q_lcl <= zero(q_lcl)) & (q_icl <= zero(q_icl)) &
    (q_rai <= zero(q_rai)) & (q_sno <= zero(q_sno))

# Dispatch helper: `LinearizedAverage` takes `dt`, `nsubs`, and `args`;
# `Instantaneous` ignores them.
@inline _call_bmt_1m(
    mode::BMT.LinearizedAverage, scheme, mp, tps, ρ, T, w,
    q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs, args,
) = BMT.bulk_microphysics_tendencies(
    mode, scheme, mp, tps, ρ, T, w,
    q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs, args...,
)
@inline _call_bmt_1m(
    mode::BMT.Instantaneous, scheme, mp, tps, ρ, T, w,
    q_tot, q_lcl, q_icl, q_rai, q_sno, _dt, _nsubs, _args,
) = BMT.bulk_microphysics_tendencies(
    mode, scheme, mp, tps, ρ, T, w,
    q_tot, q_lcl, q_icl, q_rai, q_sno,
)

"""
    microphysics_tendencies_1m(
        ρ, q_tot_nonneg, q_lcl, q_icl, q_rai, q_sno, T, w, cmp, thp, dt, nsubs,
        mode = BMT.LinearizedAverage(),
    )
    microphysics_tendencies_1m(
        scheme, sgs_quad, cmp, thp, ρ, T, w, q_tot_nonneg,
        q_lcl, q_icl, q_rai, q_sno, T′T′, q′q′, corr_Tq,
        λ_lagrange, α, ξ_liq, ξ_ice, dt, nsubs, λ = ..., mu_S = ...,
        precip_incloud_fraction = 0, precip_frac = 1, sigma_S = (linearized),
        precip_frac_floor = 0, λ_eq = max(0, mu_S − q_rai − q_sno),
        mode = BMT.LinearizedAverage(), args...,
    )

Compute time-averaged 1-moment microphysics tendencies.

The no-`sgs_quad` form floors the condensate inputs at zero and `q_tot_nonneg`
at their sum, and is used in EDMF updrafts or wherever a grid-mean state is
evaluated directly: a single CloudMicrophysics call with no SGS averaging.

The quadrature form integrates over the Gaussian SGS PDF with the
conditional-moment node rule and the truncated-Gaussian Lagrange-multiplier
closure; see `_sum_1m_over_sgs` for the rule and `Microphysics1MEvaluator` for
the node-wise condensate diagnosis. Rain and snow are clamped non-negative before
the integration. Subsaturated nodes contribute below-cloud rain evaporation and
snow sublimation; saturated nodes drive autoconversion and accretion. Without SGS
sampling (`GridMeanSGS`) it is the grid-mean form.

# Arguments

  - `scheme`: CloudMicrophysics scheme tag (from `BulkMicrophysicsTendencies`).
  - `sgs_quad`: `SGSQuadrature` configuration (its `T_min`, `q_max` bound the nodes).
  - `cmp`, `thp`: Microphysics and thermodynamics parameters.
  - `ρ`, `T`: Air density [kg/m³] and temperature [K].
  - `w`: Physical vertical velocity [m/s], used for velocity-dependent
    rain autoconversion.
  - `q_tot_nonneg`: Total water specific humidity, clamped non-negative [kg/kg].
  - `q_lcl`, `q_icl`: Cloud liquid and cloud ice specific humidity [kg/kg].
  - `q_rai`, `q_sno`: Rain and snow specific humidity [kg/kg].
  - `T′T′`: Temperature variance ``\\langle T'^2 \\rangle`` [K²].
  - `q′q′`: Total-water variance ``\\langle q'^2 \\rangle`` [(kg/kg)²].
  - `corr_Tq`: Correlation coefficient corr(T′, q′) [-], the per-cell
    `p.precomputed.ᶜcorr_Tq` set by `set_covariance_cache!`.
  - `λ_lagrange`: Lagrange multiplier from `ᶜsgs_moments`, precomputed to
    enforce `E[max(0, λ_lagrange + α·S′)] = q_c` [kg/kg].
  - `α`: Variance fidelity parameter from `sgs_variance_fidelity` [-].
  - `ξ_liq`, `ξ_ice`: Uniform fractions of cloud liquid and cloud ice over the
    nodes (`sgs_liquid_uniform_fraction`, `sgs_ice_uniform_fraction`, in
    `[0, 1]`); `0` is the excess reconstruction, see `sgs_local_condensate`.
  - `dt`: Timestep [s].
  - `nsubs`: Number of substeps for tendency averaging.
  - `λ`: Liquid fraction [-]; defaults to `TD.liquid_fraction` at the mean state.
  - `mu_S`: Linearized SGS mean saturation excess [kg/kg]; defaults to
    `q_tot_nonneg − q_sat(T, ρ)`. Both are cell constants and may be
    precomputed by the caller.
  - `precip_incloud_fraction`: Fraction `β_p` of the cell-mean rain and snow confined
    to the precipitation shaft of the PDF; `0` disables the placement [-].
  - `precip_frac`: Overlap precipitation fraction `a_p` of the cell [-].
  - `sigma_S`: SGS saturation-excess standard deviation (`ᶜsgs_moments.sigma_S`),
    which sets the nodes and the shaft threshold; positive (`_compute_sgs_moments`
    and the default, the linearized width `_sgs_linear_sigma_S` of the given
    (co)variances, are floored at `ϵ_numerics`) [kg/kg].
  - `precip_frac_floor`: The shaft is never taken narrower than this fraction of
    the cell, which bounds the factor on the shaft nodes' rain and snow,
    `φ_p ≤ (1 − β_p) + β_p / precip_frac_floor`; it must be positive when
    `precip_incloud_fraction > 0` (`sgs_microphysics_options` checks the model
    parameters). Defaults to `0`, with the placement off [-].
  - `λ_eq`: Equilibrium Lagrange multiplier from `ᶜsgs_moments`, with `α = 1`,
    so that `E[max(0, λ_eq + S′)] = q_c_eq` [kg/kg].
  - `mode`: CloudMicrophysics tendency-averaging mode; defaults to
    `BMT.LinearizedAverage()`.
  - `args...`: Extra trailing arguments forwarded to CloudMicrophysics.

# Returns

NamedTuple with `dq_lcl_dt`, `dq_icl_dt`, `dq_rai_dt`, `dq_sno_dt` [kg/kg/s],
positive when a source of the corresponding tracer. Both methods floor each
condensate species at zero before evaluating CloudMicrophysics (matching the
per-species condensate floors of the grid-mean, draft, and environment
thermodynamics), and the non-quadrature method also raises `q_tot` to at least
their sum.
"""
@inline function microphysics_tendencies_1m( #compute_1m_precipitation_tendencies!(
    ρ, q_tot_nonneg, q_lcl, q_icl, q_rai, q_sno, T, w, cmp, thp, dt, nsubs,
    mode = BMT.LinearizedAverage(),
)
    FT = typeof(ρ)
    q_lcl_pos = max(zero(FT), q_lcl)
    q_icl_pos = max(zero(FT), q_icl)
    q_rai_pos = max(zero(FT), q_rai)
    q_sno_pos = max(zero(FT), q_sno)
    q_tot_safe = max(
        zero(FT),
        q_tot_nonneg,
        q_lcl_pos + q_icl_pos + q_rai_pos + q_sno_pos,
    )
    return _call_bmt_1m(
        mode, BMT.Microphysics1Moment(), _unwrapped(cmp), _unwrapped(thp),
        ρ, T, w,
        q_tot_safe, q_lcl_pos, q_icl_pos, q_rai_pos, q_sno_pos, dt, nsubs, (),
    )
end
@inline function microphysics_tendencies_1m( #microphysics_tendencies_quadrature_1m
    scheme, sgs_quad, cmp, thp, ρ, T, w, q_tot_nonneg,
    q_lcl, q_icl, q_rai, q_sno, T′T′, q′q′, corr_Tq,
    λ_lagrange, α, ξ_liq, ξ_ice, dt, nsubs,
    # `λ` (liquid fraction) and `mu_S` (linearized SGS saturation-excess mean) are
    # cell constants. They default to being computed here from the mean state; a
    # caller may precompute them once and pass them in.
    λ = TD.liquid_fraction(
        _unwrapped(thp), T, max(zero(ρ), q_lcl), max(zero(ρ), q_icl),
    ),
    mu_S = q_tot_nonneg - TD.q_vap_saturation(_unwrapped(thp), T, ρ),
    precip_incloud_fraction = zero(ρ),
    precip_frac = one(ρ),
    sigma_S = _sgs_linear_sigma_S(thp, ρ, T, T′T′, q′q′, corr_Tq),
    precip_frac_floor = zero(ρ),
    λ_eq = max(zero(ρ), mu_S - (max(zero(ρ), q_rai) + max(zero(ρ), q_sno))),
    mode = BMT.LinearizedAverage(),
    args...,
)
    FT = typeof(ρ)
    not_quadrature(sgs_quad) && return microphysics_tendencies_1m(
        ρ, q_tot_nonneg, q_lcl, q_icl, q_rai, q_sno, T, w, cmp, thp, dt, nsubs,
        mode,
    )
    # Shaft threshold on the centred excess: the moistest `a_p` of the PDF. The
    # shaft is never taken narrower than `precip_frac_floor` of the cell
    # (`sgs_precip_fraction_floor`).
    a_p = max(FT(precip_frac), FT(precip_frac_floor))
    σ_S = FT(sigma_S)
    S_star = sgs_precip_shaft_threshold(a_p, σ_S)
    return _sum_1m_over_sgs(
        mode, scheme, sgs_quad, cmp, thp, ρ, T, w,
        max(zero(ρ), q_lcl), max(zero(ρ), q_icl),
        max(zero(ρ), q_rai), max(zero(ρ), q_sno),
        T′T′, q′q′, corr_Tq, λ_lagrange, α, FT(ξ_liq), FT(ξ_ice), dt, nsubs, λ,
        mu_S, FT(precip_incloud_fraction), FT(precip_incloud_fraction),
        σ_S, S_star, FT(λ_eq), args,
    )
end

"""
    _sum_over_conditional_sgs(make_evaluator, thp, ρ, T, mu_S, σ_S,
                              λ_lagrange, λ_eq, α, q_c,
                              T′T′, q′q′, corr_Tq, β_precip, S_star, sgs_quad)

Shared conditional-moment integration driver. Builds the `conditional_rule`
with cloud edges `−λ_lagrange/α`, `−λ_eq` and the shaft edge
`t_p = β_precip > 0 ? S_star : Inf`; rescales `(λ_lagrange, α)` by the common
factor `s` that makes the node mean of `max(0, λ + α S′)` equal `q_c` to
rounding; computes the shaft fraction (`1` when `β_precip = 0`) and the
`TemperatureSpread` with `β_T`-regressed temperature spread at fixed `S′`;
calls `make_evaluator(s·λ_lagrange, s·α_safe, shaft_frac)` to build the
caller's evaluator with the scaled parameters, and returns the sum via
`sum_over_conditional_nodes`. Used by `_sum_1m_over_sgs` (the CM BMT bulk
tendency SGS integration).
"""
@inline function _sum_over_conditional_sgs(
    make_evaluator,
    thp, ρ, T, mu_S, σ_S,
    λ_lagrange, λ_eq, α, q_c,
    T′T′, q′q′, corr_Tq,
    β_precip, S_star, sgs_quad,
)
    FT = typeof(ρ)
    α_safe = max(FT(α), ϵ_numerics(FT))
    t_a = -FT(λ_lagrange) / α_safe
    t_e = -FT(λ_eq)
    t_p = ifelse(β_precip > zero(FT), S_star, FT(Inf))
    β_T = sgs_temperature_regression(thp, T, ρ, σ_S, T′T′, q′q′, corr_Tq)
    rule = conditional_rule(T, σ_S, β_T, t_a, t_e, t_p, sgs_quad.T_min)
    # Scale (λ, α) together so the node mean of the actual condensate is q_c
    # to rounding; the cloud edge −λ/α is unchanged by a common factor.
    g = conditional_rule_mean(NodeCondensate(FT(λ_lagrange), α_safe), rule)
    s = ifelse(
        q_c > zero(FT),
        ifelse(g > zero(FT), q_c / max(g, floatmin(FT)), one(FT)),
        zero(FT),
    )
    shaft_frac = ifelse(
        β_precip > zero(FT),
        conditional_rule_shaft_fraction(rule),
        one(FT),
    )
    spread = TemperatureSpread(
        thp, ρ, mu_S, sgs_temperature_spread_at_fixed_excess(T′T′, β_T, σ_S),
        FT(TD.Parameters.T_freeze(_unwrapped(thp))), sgs_quad.T_min, sgs_quad.q_max,
    )
    evaluator = make_evaluator(s * FT(λ_lagrange), s * α_safe, shaft_frac)
    return sum_over_conditional_nodes(evaluator, rule, spread)
end

"""
    _sum_1m_over_sgs(mode, scheme, sgs_quad, cmp, thp, ρ, T, w,
                     q_lcl, q_icl, q_rai, q_sno, T′T′, q′q′, corr_Tq,
                     λ_lagrange, α, ξ_liq, ξ_ice, dt, nsubs, λ, mu_S,
                     β_precip, σ_S, S_star, λ_eq, args)

Integrate the `Microphysics1MEvaluator` over the Gaussian SGS PDF using
`_sum_over_conditional_sgs`. The rule integrates the piecewise-linear
condensates exactly; the node weight of the shaft
(`conditional_rule_shaft_fraction`) conserves the cell-mean precipitation
exactly for any `a_p` (bounded below by `precip_frac_floor`). `mode` picks
the BMT variant at each node (`LinearizedAverage` for the explicit
substep-averaged tendency, `Instantaneous` for the implicit path).
"""
@inline function _sum_1m_over_sgs(
    mode, scheme, sgs_quad, cmp, thp, ρ, T, w,
    q_lcl, q_icl, q_rai, q_sno, T′T′, q′q′, corr_Tq,
    λ_lagrange, α, ξ_liq, ξ_ice, dt, nsubs, λ, mu_S,
    β_precip, β_sno, σ_S, S_star, λ_eq, args,
)
    FT = typeof(ρ)
    β_max = max(β_precip, β_sno)
    # In a condensate- and precipitation-free cell with no equilibrium cloud
    # (`λ_eq = -Inf`), every node has `q_c_eq_hat = 0` and `q_tot_node ≤ q_sat_hat`.
    # Outside the mixed-phase temperature band (`T_icenuc < T_hat < T_freeze`),
    # `q_smin = q_sat_hat`, so all 1M microphysics rates vanish at every node;
    # return zero before building the 8-node conditional rule.
    if isempty(args) &&
       no_1m_condensate(q_lcl, q_icl, q_rai, q_sno) &
       !isfinite(FT(λ_eq))
        tps = _unwrapped(thp)
        T_freeze = FT(TD.Parameters.T_freeze(tps))
        T_icenuc = FT(TD.Parameters.T_icenuc(tps))
        ΔT_max = 8 * sqrt(max(FT(T′T′), zero(FT)))
        if (T - ΔT_max >= T_freeze) | (T + ΔT_max <= T_icenuc)
            return zero_1m_tendency(FT)
        end
    end
    # A cell without cloud condensate has none at any node. Where the rates of
    # its rain and snow also vanish up to the warmest node, CloudMicrophysics
    # returns zero at every node (`BMT.no_rates`). The node temperatures lie
    # within `8 √T′T′` of `T`: a node farther out lies more than 7.6 standard
    # deviations into the tail of the saturation excess and has less than
    # `1e-13` of the weight. The precipitation placement gives the nodes
    # multiples of the cell means, so with it rain and snow are absent only at
    # zero.
    if isempty(args)
        T_hi = T + 8 * sqrt(max(FT(T′T′), zero(FT)))
        ϵ_precip = ifelse(β_max > zero(FT), zero(FT), ϵ_numerics(FT))
        BMT.no_rates(
            scheme, _unwrapped(cmp), _unwrapped(thp), T_hi,
            q_lcl, q_icl, q_rai, q_sno, ϵ_precip,
        ) && return zero_1m_tendency(FT)
    end
    return _sum_over_conditional_sgs(
        (λ_scaled, α_scaled, shaft_frac) -> Microphysics1MEvaluator(
            mode, scheme, cmp, thp, ρ, w,
            q_rai, q_sno, λ,
            ξ_liq, ξ_ice, q_lcl, q_icl,
            λ_scaled, λ_eq, mu_S, α_scaled,
            β_precip, β_sno, shaft_frac, dt, nsubs, args,
        ),
        thp, ρ, T, mu_S, σ_S, λ_lagrange, λ_eq, α, q_lcl + q_icl,
        T′T′, q′q′, corr_Tq, β_max, S_star, sgs_quad,
    )
end

"""
    SGSMicrophysicsOptions{FT}

Scalar options of the 1M quadrature microphysics, built by
`sgs_microphysics_options` and broadcast as a scalar (see that function).
"""
Base.@kwdef struct SGSMicrophysicsOptions{FT}
    ξ_liq::FT
    ξ_ice::FT
    precip_incloud_fraction::FT
    snow_incloud_fraction::FT = precip_incloud_fraction
    precip_frac_floor::FT
end
Base.broadcastable(o::SGSMicrophysicsOptions) = tuple(o)

"""
    sgs_microphysics_options(params)

The per-run scalar options of the 1M quadrature microphysics as one
`SGSMicrophysicsOptions` (`ξ_liq`, `ξ_ice`, and the
precipitation-placement keys), so the tendency broadcast passes one argument
instead of five: a broadcast with more than ~30 arguments falls off Julia's
specialized `Broadcast._getindex` path and allocates inside the GPU kernel.
Errors if the placement is on (`max(β_rai, β_sno) > 0`) with a non-positive
`sgs_precip_fraction_floor`, which would leave the concentration of the
precipitation on the shaft nodes unbounded.
"""
function sgs_microphysics_options(params)
    β_rai = CAP.sgs_precip_incloud_fraction(params)
    β_sno_raw = CAP.sgs_snow_incloud_fraction(params)
    β_sno = β_sno_raw < zero(β_sno_raw) ? β_rai : β_sno_raw
    floor = CAP.sgs_precip_fraction_floor(params)
    # The floor bounds the factor on the shaft nodes' precipitation,
    # φ_p ≤ (1 − β_p) + β_p / floor (`sgs_placement_factor`).
    max(β_rai, β_sno) > 0 && !(floor > 0) &&
        error(
            "sgs_precip_fraction_floor must be positive when \
            sgs_precip_incloud_fraction > 0 or sgs_snow_incloud_fraction > 0 \
            (got $(floor)): it bounds the concentration of the precipitation \
            on the shaft nodes.",
        )
    return SGSMicrophysicsOptions(;
        ξ_liq = CAP.sgs_liquid_uniform_fraction(params),
        ξ_ice = CAP.sgs_ice_uniform_fraction(params),
        precip_incloud_fraction = β_rai,
        snow_incloud_fraction = β_sno,
        precip_frac_floor = floor,
    )
end

"""
    microphysics_tendencies_1m(
        scheme, sgs_quad, cmp, thp, ρ, T, w, q_tot_nonneg, q_lcl, q_icl, q_rai, q_sno,
        T′T′, q′q′, corr_Tq, sgs_moments, α, dt, nsubs, λ, mu_S, precip_frac,
        opts::SGSMicrophysicsOptions, mode = BMT.LinearizedAverage(),
    )

Evaluate the quadrature `microphysics_tendencies_1m` driver from packed
`SGSMicrophysicsOptions` (`sgs_microphysics_options`), per-cell fields
(`sgs_moments`, `α`, `precip_frac`), and precomputed `λ` and `mu_S`.
"""
@inline function microphysics_tendencies_1m(
    scheme, sgs_quad, cmp, thp, ρ, T, w, q_tot_nonneg,
    q_lcl, q_icl, q_rai, q_sno, T′T′, q′q′, corr_Tq,
    sgs_moments, α, dt, nsubs, λ, mu_S, precip_frac,
    opts::SGSMicrophysicsOptions,
    mode = BMT.LinearizedAverage(),
)
    FT = typeof(ρ)
    not_quadrature(sgs_quad) && return microphysics_tendencies_1m(
        ρ, q_tot_nonneg, q_lcl, q_icl, q_rai, q_sno, T, w, cmp, thp, dt, nsubs,
        mode,
    )
    a_p = max(FT(precip_frac), FT(opts.precip_frac_floor))
    σ_S = FT(sgs_moments.sigma_S)
    S_star = sgs_precip_shaft_threshold(a_p, σ_S)
    return _sum_1m_over_sgs(
        mode, scheme, sgs_quad, cmp, thp, ρ, T, w,
        max(zero(ρ), q_lcl), max(zero(ρ), q_icl),
        max(zero(ρ), q_rai), max(zero(ρ), q_sno),
        T′T′, q′q′, corr_Tq, sgs_moments.λ_lagrange, α,
        FT(opts.ξ_liq), FT(opts.ξ_ice), dt, nsubs, λ, mu_S,
        FT(opts.precip_incloud_fraction), FT(opts.snow_incloud_fraction),
        σ_S, S_star, FT(sgs_moments.λ_eq), (),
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
  - `nₗ`: Cloud droplet number concentration per mass of air [kg⁻¹].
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

"""
    compute_2m_precipitation_tendencies!(
        mp_tendency, ρ, qₜ, qₗ, nₗ, qᵣ, nᵣ, T, dt, mp, thp, timestepping,
    )

Fill the 2-moment microphysics tendency field and apply the explicit-stepping
limiters.

Evaluates `BMT.bulk_microphysics_tendencies(BMT.Microphysics2Moment(), ...)` over
the field (condensation/evaporation, autoconversion, accretion, rain evaporation,
and self-collection), then calls `apply_2m_tendency_limits!`, which is a no-op for
`Implicit` timestepping and scales coupled mass/number sinks for `Explicit`.

# Arguments

  - `mp_tendency`: Field of tendency NamedTuples, overwritten in place.
  - `ρ`: Air density [kg/m³].
  - `qₜ`: Total water specific humidity [kg/kg].
  - `qₗ`: Cloud liquid specific humidity [kg/kg].
  - `nₗ`: Cloud droplet number concentration per mass [kg⁻¹].
  - `qᵣ`: Rain specific humidity [kg/kg].
  - `nᵣ`: Rain drop number concentration per mass [kg⁻¹].
  - `T`: Air temperature [K].
  - `dt`: Model timestep [s], used by the limiter.
  - `mp`: Microphysics parameters (`CMP.Microphysics2MParams`).
  - `thp`: Thermodynamics parameters.
  - `timestepping`: `Implicit`, `Explicit`, or `nothing`; selects the limiter.

Mutates `mp_tendency`; the return value is unused.
"""
function compute_2m_precipitation_tendencies!(
    mp_tendency, ρ, qₜ, qₗ, nₗ, qᵣ, nᵣ, T, dt, mp, thp, timestepping,
)
    @. mp_tendency = BMT.bulk_microphysics_tendencies(
        BMT.Microphysics2Moment(), mp, thp, ρ, T, qₜ, qₗ, nₗ, qᵣ, nᵣ,
    )
    apply_2m_tendency_limits!(mp_tendency, timestepping, qₗ, nₗ, qᵣ, nᵣ, dt)
end

"""
    microphysics_tendencies_quadrature_2m(
        ::GridMeanSGS, cmp, tps, ρ, T, q_tot, q_liq, n_liq, q_rai, n_rai,
    )
    microphysics_tendencies_quadrature_2m(
        SG_quad::SGSQuadrature, cmp, tps, ρ, T, q_tot, q_liq, n_liq, q_rai, n_rai,
    )

Evaluate 2-moment microphysics tendencies on the SGS-quadrature interface.

!!! warning "Limited SGS support"

    Only `GridMeanSGS` is implemented; it evaluates CloudMicrophysics once at the
    grid mean. The `SGSQuadrature` method throws an error. Full quadrature
    integration for 2M would need an evaluator that also perturbs the number
    concentrations.

# Arguments

  - `SG_quad`: SGS distribution; only `GridMeanSGS` is supported.
  - `cmp`: 2M microphysics parameters.
  - `tps`: Thermodynamics parameters.
  - `ρ`: Air density [kg/m³].
  - `T`: Air temperature [K].
  - `q_tot`: Total water specific humidity [kg/kg].
  - `q_liq`: Cloud liquid specific humidity [kg/kg].
  - `n_liq`: Cloud droplet number concentration per mass [kg⁻¹].
  - `q_rai`: Rain specific humidity [kg/kg].
  - `n_rai`: Rain drop number concentration per mass [kg⁻¹].

# Returns

The CloudMicrophysics 2M tendency NamedTuple: mass and number tendencies
`dq_lcl_dt`, `dn_lcl_dt`, `dq_rai_dt`, `dn_rai_dt` [kg/kg/s and kg⁻¹/s], plus the
ice-phase entries `dq_ice_dt`, `dq_rim_dt`, `db_rim_dt`, which are identically
zero for warm-rain-only parameters.
"""
@inline function microphysics_tendencies_quadrature_2m(
    ::GridMeanSGS, cmp, tps, ρ, T, q_tot, q_liq, n_liq, q_rai, n_rai,
)
    # Direct GridMeanSGS dispatch for 2M: evaluates BMT at grid mean.
    return BMT.bulk_microphysics_tendencies(
        BMT.Microphysics2Moment(), cmp, tps, ρ, T,
        q_tot, q_liq, n_liq, q_rai, n_rai,
    )
end
@inline function microphysics_tendencies_quadrature_2m(
    SG_quad::SGSQuadrature, cmp, tps, ρ, T,
    q_tot, q_liq, n_liq, q_rai, n_rai,
)
    error("Not implemented yet")
    return nothing
end

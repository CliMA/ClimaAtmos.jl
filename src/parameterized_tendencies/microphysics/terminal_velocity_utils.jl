"""
    AbstractTerminalVelocityMode

Strategy for setting the sedimentation velocity of a water species; `AtmosWater` holds
one mode per species.

Subtypes:

  - [`FixedTerminalVelocity`](@ref): prescribed constant velocity (every species).
  - [`StokesTerminalVelocity`](@ref): Stokes-regime fall speed (cloud liquid).
  - [`Blk1MTerminalVelocity`](@ref): 1-moment power law of CloudMicrophysics (rain, snow).
  - [`Chen2022TerminalVelocity`](@ref): Chen et al. (2022) fall-speed relations of
    CloudMicrophysics (cloud ice, rain, snow).
"""
abstract type AbstractTerminalVelocityMode end

"""
    FixedTerminalVelocity <: AbstractTerminalVelocityMode

Prescribed, state-independent terminal velocity for each 1-moment species, used in
idealized tests where the sedimentation rate is to be controlled directly.

Sign convention: the stored values are downward fall speeds and must be
non-negative.
"""
struct FixedTerminalVelocity <: AbstractTerminalVelocityMode end

"""
    StokesTerminalVelocity <: AbstractTerminalVelocityMode

Cloud liquid fall speed in the Stokes regime (CloudMicrophysics `StokesRegimeVelType`),
diagnosed from the local density and specific humidity.
"""
struct StokesTerminalVelocity <: AbstractTerminalVelocityMode end

"""
    Blk1MTerminalVelocity <: AbstractTerminalVelocityMode

Mass-weighted rain or snow terminal velocity of the 1-moment power law of
CloudMicrophysics (`Blk1MVelType`), integrated over the Marshall-Palmer size
distribution and diagnosed from the local density and specific humidity.
"""
struct Blk1MTerminalVelocity <: AbstractTerminalVelocityMode end

"""
    Chen2022TerminalVelocity <: AbstractTerminalVelocityMode

Mass-weighted terminal velocity from the Chen et al. (2022) fall-speed relations of
CloudMicrophysics, diagnosed from the local density and specific humidity: the
small-ice relation for cloud ice, the rain relation for rain, and the large-ice
relation for snow (integrated over the 1-moment snow size distribution). The snow
particle fall speed depends on the snow apparent density (ClimaParams
`snow_apparent_density`).
"""
struct Chen2022TerminalVelocity <: AbstractTerminalVelocityMode end
#TODO fixed-velocity sedimentation of 2M/P3 tracers not implemented
Base.broadcastable(x::AbstractTerminalVelocityMode) = tuple(x)

"""
    velocity_mode(atmos, name)

Select the per-species terminal velocity mode from `atmos` based on the tracer
`name` (a `MatrixFields.FieldName`).

Each hydrometeor species has its own mode in `AtmosWater`, so e.g. snow can use
`Blk1MTerminalVelocity` while cloud liquid uses `FixedTerminalVelocity`.
"""
velocity_mode(atmos, ::MatrixFields.FieldName{(:q_lcl,)}) =
    atmos.terminal_velocity_liquid
velocity_mode(atmos, ::MatrixFields.FieldName{(:q_icl,)}) =
    atmos.terminal_velocity_ice
velocity_mode(atmos, ::MatrixFields.FieldName{(:q_rai,)}) =
    atmos.terminal_velocity_rain
velocity_mode(atmos, ::MatrixFields.FieldName{(:q_sno,)}) =
    atmos.terminal_velocity_snow

# Liquid, 1M
"""
    terminal_velocity(microphysics_model, tv_mode, var_name, cmc, cmp, ρ, q)

Return the terminal velocity of the 1-moment species selected by `var_name`.

Dispatches on the `MatrixFields.FieldName` `var_name`, one of `@name(q_lcl)`,
`@name(q_icl)`, `@name(q_rai)`, `@name(q_sno)`, and on `tv_mode`: a
[`FixedTerminalVelocity`](@ref) returns the corresponding prescribed constant and
ignores the state, while the other modes call the matching CloudMicrophysics closure:
`StokesTerminalVelocity` for cloud liquid, `Chen2022TerminalVelocity` for cloud ice
(small ice), rain and snow (large ice), `Blk1MTerminalVelocity` for rain and snow
(power law). Only these combinations have methods.

# Arguments

  - `microphysics_model`: Microphysics model; only `NonEquilibriumMicrophysics1M`
    is implemented.
  - `tv_mode`: Terminal velocity mode, dispatched on.
  - `var_name`: `MatrixFields.FieldName` naming the species.
  - `cmc`, `cmp`: Cloud condensate and precipitation parameter sets.
  - `ρ`: Air density [kg/m³].
  - `q`: Specific humidity of the species [kg/kg].

# Returns

Terminal velocity [m/s], positive downward.
"""
terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::FixedTerminalVelocity,
    ::MatrixFields.FieldName{(:q_lcl,)},
    params,
    args...,
) = CAP.fixed_cloud_liquid_terminal_velocity(params)

terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::StokesTerminalVelocity,
    ::MatrixFields.FieldName{(:q_lcl,)},
    params,
    cmc,
    cmp,
    ρ,
    q,
) =
    let cmc = _unwrapped(cmc)
        CMNe.terminal_velocity(cmc.liquid, cmc.stokes, ρ, q)
    end

# Ice, 1M
terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::FixedTerminalVelocity,
    ::MatrixFields.FieldName{(:q_icl,)},
    params,
    args...,
) = CAP.fixed_cloud_ice_terminal_velocity(params)

terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Chen2022TerminalVelocity,
    ::MatrixFields.FieldName{(:q_icl,)},
    params,
    cmc,
    cmp,
    ρ,
    q,
) =
    let cmc = _unwrapped(cmc)
        CMNe.terminal_velocity(cmc.ice, cmc.Ch2022.small_ice, ρ, q)
    end

# Rain, 1M
terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::FixedTerminalVelocity,
    ::MatrixFields.FieldName{(:q_rai,)},
    params,
    args...,
) = CAP.fixed_rain_terminal_velocity(params)

# The rain terminal velocity varies as a fractional power of q, so ∂w/∂q diverges as
# q goes to 0. Evaluating w at max(q, 1e-8) makes ∂w/∂q zero below the floor
# (a minimum power-law fall speed of ~0.8 m/s).
terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Blk1MTerminalVelocity,
    ::MatrixFields.FieldName{(:q_rai,)},
    params,
    cmc,
    cmp,
    ρ,
    q::FT,
) where {FT} = CM1.terminal_velocity(
    _unwrapped(cmp).precip.rain,
    _unwrapped(cmp).terminal_velocity.rain,
    ρ,
    max(q, FT(1e-8)),
)

terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Chen2022TerminalVelocity,
    ::MatrixFields.FieldName{(:q_rai,)},
    params,
    cmc,
    cmp,
    ρ,
    q::FT,
) where {FT} =
    CM1.terminal_velocity(
        _unwrapped(cmp).precip.rain,
        _unwrapped(cmc).Ch2022.rain,
        ρ,
        max(q, FT(1e-8)),
    )

# Snow, 1M
terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::FixedTerminalVelocity,
    ::MatrixFields.FieldName{(:q_sno,)},
    params,
    args...,
) = CAP.fixed_snow_terminal_velocity(params)

terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Blk1MTerminalVelocity,
    ::MatrixFields.FieldName{(:q_sno,)},
    params,
    cmc,
    cmp,
    ρ,
    q,
) =
    let cmp = _unwrapped(cmp)
        CM1.terminal_velocity(cmp.precip.snow, cmp.terminal_velocity.snow, ρ, q)
    end

terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Chen2022TerminalVelocity,
    ::MatrixFields.FieldName{(:q_sno,)},
    params,
    cmc,
    cmp,
    ρ,
    q,
) = CM1.terminal_velocity(
    _unwrapped(cmp).precip.snow,
    _unwrapped(cmc).Ch2022.large_ice,
    ρ,
    q,
)

# Non-snow state-dependent modes ignore `T` at compile time.
terminal_velocity(
    mp::NonEquilibriumMicrophysics1M,
    tv_mode::Union{
        StokesTerminalVelocity,
        Blk1MTerminalVelocity,
        Chen2022TerminalVelocity,
    },
    var_name::MatrixFields.FieldName,
    params,
    cmc,
    cmp,
    ρ,
    q,
    T,
) = terminal_velocity(mp, tv_mode, var_name, params, cmc, cmp, ρ, q)

@inline function terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Blk1MTerminalVelocity,
    ::MatrixFields.FieldName{(:q_sno,)},
    params,
    cmc,
    cmp,
    ρ,
    q,
    T,
)
    cmp_u = _unwrapped(cmp)
    snow = cmp_u.precip.snow
    vel = cmp_u.terminal_velocity.snow
    if snow.pdf isa TempDependentSnowPDF
        n0 = CM1.get_n0(snow.pdf, q, ρ, T)
        v0 = CM1.get_v0(vel, ρ)
        λ_inv = CM1.lambda_inverse(snow.pdf, snow.mass, q, ρ, n0)
        return CM1.terminal_velocity(snow, vel, ρ, q, v0, λ_inv)
    end
    return CM1.terminal_velocity(snow, vel, ρ, q)
end

@inline function _chen2022_small_ice_snow_table(
    vel_sm::CMP.Chen2022VelTypeSmallIce,
    (; ρᵢ, aspr)::CMP.Snow,
)
    FT = eltype(vel_sm)
    (; A, B, C, E, F, G) = vel_sm
    log_ρᵢ = log(ρᵢ)
    sqrt_ρᵢ = sqrt(ρᵢ)
    As = A[2] * log_ρᵢ^2 - A[3] * log_ρᵢ + A[1]
    Bs = one(FT) / (B[1] + B[2] * log_ρᵢ + B[3] / sqrt_ρᵢ)
    Cs = C[1] + C[2] * exp(C[3] * ρᵢ) + C[4] * sqrt_ρᵢ
    Es = E[1] - E[2] * log_ρᵢ^2 + E[3] * sqrt_ρᵢ
    Fs = -exp(F[1] - F[2] * log_ρᵢ^2 + F[3] * log_ρᵢ)
    Gs = one(FT) / (G[1] + G[2] / log_ρᵢ - G[3] * log_ρᵢ / ρᵢ)
    return (; As, Bs, Cs, Es, Fs, Gs_si = Gs * FT(1000), ϕ_κ = aspr.ϕ^aspr.κ)
end

"""
    _chen2022_temp_snow_terminal_velocity(snow, vel_sm, vel_lg, ρₐ, q, T)

Return the mass-weighted snow terminal velocity [m/s] for
[`TempDependentSnowPDF`](@ref) under Chen et al. (2022), smoothly blending
Table B3 (`vel_sm`) and Table B5 (`vel_lg`) at the published cutoff
`D_cut = vel_lg.cutoff` (`625 µm`) using the mass-weighted mean diameter
`D_mass = 6 λ_inv_r`.
"""
@inline function _chen2022_temp_snow_terminal_velocity(
    snow::CMP.Snow,
    vel_sm::CMP.Chen2022VelTypeSmallIce,
    vel_lg::CMP.Chen2022VelTypeLargeIce,
    ρₐ,
    q,
    T,
)
    FT = CMU.promote_typeof(ρₐ, q, T)
    (; pdf, mass, ρᵢ) = snow
    n0 = CM1.get_n0(pdf, q, ρₐ, T)
    λ_inv_r = CM1.lambda_inverse(pdf, mass, q, ρₐ, n0)
    λ_inv_d = FT(2) * λ_inv_r
    log_λ_inv = log(λ_inv_d)

    # Table B3 (small ice): bi[1] == bi[2], so one gamma evaluation suffices.
    sm = CMU.precomputed(_chen2022_small_ice_snow_table, vel_sm, snow)
    ρ_safe = max(ρₐ, CMU.ϵ_numerics(ρₐ))
    b_s = sm.Bs + ρ_safe * sm.Cs
    ρ_As = ρ_safe^sm.As
    scale_s = FT(1000)^b_s
    a1u_s = sm.Es * ρ_As * scale_s
    a2u_s = sm.Fs * ρ_As * scale_s
    gamma_s = CM1.SF.gamma(b_s + FT(4))
    log_inv_s1 = CMCO.Chen2022_log_inv(zero(FT), log_λ_inv, λ_inv_d)
    log_inv_s2 = CMCO.Chen2022_log_inv(sm.Gs_si, log_λ_inv, λ_inv_d)
    v_B3 = CMU.clamp_to_nonneg(
        sm.ϕ_κ * CMCO.Chen2022_exponential_pdf_k3(
            a1u_s, b_s, log_λ_inv, log_inv_s1, gamma_s,
        ) +
        sm.ϕ_κ * CMCO.Chen2022_exponential_pdf_k3(
            a2u_s, b_s, log_λ_inv, log_inv_s2, gamma_s,
        ),
    )

    # Table B5 (large ice).
    lg = CMU.precomputed(CM1.chen2022_large_ice_constants, vel_lg, snow)
    aiu_l, bi_l, ciu_l = CMCO.Chen2022_vel_coeffs(vel_lg, ρₐ, ρᵢ, lg.table)
    log_inv_l1 = CMCO.Chen2022_log_inv(ciu_l[1], log_λ_inv, λ_inv_d)
    log_inv_l2 = CMCO.Chen2022_log_inv(ciu_l[2], log_λ_inv, λ_inv_d)
    v_B5 = CMU.clamp_to_nonneg(
        lg.ϕ_κ * CMCO.Chen2022_exponential_pdf_k3(
            aiu_l[1], bi_l[1], log_λ_inv, log_inv_l1, lg.gammas[1],
        ) +
        lg.ϕ_κ * CMCO.Chen2022_exponential_pdf_k3(
            aiu_l[2], bi_l[2], log_λ_inv, log_inv_l2, lg.gammas[2],
        ),
    )

    # Smooth transition on dimensionless D_mass / D_cut prevents the B5
    # negative-velocity clamp at small mean diameters.
    ratio = (FT(6) * λ_inv_r) / vel_lg.cutoff
    r2 = ratio * ratio
    w_lg = r2 / (one(FT) + r2)
    v_blend = (one(FT) - w_lg) * v_B3 + w_lg * v_B5
    v_bnd = v_blend / hypot(one(FT), v_blend / vel_lg.v_max)
    return ifelse(q > CMU.ϵ_numerics(q), v_bnd, zero(v_bnd))
end

@inline function terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Chen2022TerminalVelocity,
    ::MatrixFields.FieldName{(:q_sno,)},
    params,
    cmc,
    cmp,
    ρ,
    q,
    T,
)
    cmp_u = _unwrapped(cmp)
    cmc_u = _unwrapped(cmc)
    snow = cmp_u.precip.snow
    if snow.pdf isa TempDependentSnowPDF
        return _chen2022_temp_snow_terminal_velocity(
            snow,
            cmc_u.Ch2022.small_ice,
            cmc_u.Ch2022.large_ice,
            ρ,
            q,
            T,
        )
    end
    return CM1.terminal_velocity(snow, cmc_u.Ch2022.large_ice, ρ, q)
end

# Khairoutdinov & Randall (2003, JAS 60:607-625) Table 1 graupel fall-speed
# constants: a_g = 94.5 m^(1-b_g)/s, b_g = 0.5, Gamma(4.5)/6 = (35/32)*sqrt(pi),
# rho_0 = 1.29 kg/m^3, rho_g = 400 kg/m^3, N_0g = 4e6 m^-4, v_max = 10 m/s.
const KR03_GRAUPEL_PREFACTOR = 94.5 * 1.9386213994279078
const KR03_GRAUPEL_RHO_REF = 1.29
const KR03_GRAUPEL_INV_MASS_SCALE = 1.0 / (π * 400.0 * 4.0e6)
const KR03_GRAUPEL_V_MAX = 10.0

"""
    graupel_terminal_velocity(ρ, q)

Return the mass-weighted graupel terminal velocity [m/s], positive downward,
from Khairoutdinov & Randall (2003, Table 1) with a smooth `hypot` cap at
`10 m/s`. Uses three hardware `sqrt` calls for the `1/8` mass exponent and
returns zero when `q ≤ ϵ_numerics(FT)`.
"""
@inline function graupel_terminal_velocity(ρ::FT, q::FT) where {FT}
    q_pos = max(zero(FT), q)
    ρ_safe = max(ρ, eps(FT))
    x = ρ_safe * q_pos * FT(KR03_GRAUPEL_INV_MASS_SCALE)
    v_raw =
        FT(KR03_GRAUPEL_PREFACTOR) *
        sqrt(FT(KR03_GRAUPEL_RHO_REF) / ρ_safe) *
        sqrt(sqrt(sqrt(x)))
    v_capped = v_raw / hypot(one(FT), v_raw / FT(KR03_GRAUPEL_V_MAX))
    return ifelse(q > ϵ_numerics(FT), v_capped, zero(FT))
end

"""
    snow_graupel_weight(T, α_g, T_min, T_max)

Return the temperature-dependent graupel mass share
`ω_g(T) = α_g * clamp((T - T_min) / (T_max - T_min), 0, 1)` [-].
"""
@inline function snow_graupel_weight(
    T::FT,
    α_g::FT,
    T_min::FT,
    T_max::FT,
) where {FT}
    return α_g * clamp((T - T_min) / (T_max - T_min), zero(FT), one(FT))
end

"""
    blend_snow_graupel_velocity(v_s_fn, ρ, q, T, α_g, T_min, T_max)

Return the mass-weighted snow-graupel terminal velocity [m/s]:

    w_eff(ρ, q, T) = (1 - ω_g) v_s(ρ, (1 - ω_g) q) + ω_g v_g(ρ, ω_g q),

where `ω_g = snow_graupel_weight(T, α_g, T_min, T_max)`. Evaluates each species
at its own mass share so the total sedimentation flux equals the sum of the
snow and graupel fluxes.
"""
@inline function blend_snow_graupel_velocity(
    v_s_fn::F,
    ρ::FT,
    q::FT,
    T::FT,
    α_g::FT,
    T_min::FT,
    T_max::FT,
) where {F, FT}
    ω_g = snow_graupel_weight(T, α_g, T_min, T_max)
    q_pos = max(zero(FT), q)
    one_m_ω = one(FT) - ω_g
    return one_m_ω * v_s_fn(ρ, one_m_ω * q_pos) +
           ω_g * graupel_terminal_velocity(ρ, ω_g * q_pos)
end

"""
    shaft_weighted_snow_graupel_velocity(
        terminal_velocity_fn, var_name, ρ, q, T, β_p, a_p, a_floor,
        α_g, T_min, T_max,
    )

Evaluate [`shaft_weighted_terminal_velocity`](@ref) using the temperature-
blended snow-graupel fall speed at temperature `T` inside and outside the
precipitation shaft.
"""
@inline function shaft_weighted_snow_graupel_velocity(
    terminal_velocity_fn::F,
    var_name,
    ρ,
    q,
    T,
    β_p,
    a_p,
    a_floor,
    α_g,
    T_min,
    T_max,
) where {F}
    FT = typeof(ρ)
    q_pos = max(zero(q), q)
    a_s = clamp(max(a_p, a_floor), eps(FT), one(FT))
    φ_out = one(FT) - β_p
    φ_in = φ_out + β_p / a_s
    v_s = (ρ_, q_) -> terminal_velocity_fn(var_name, ρ_, q_)
    w_in = blend_snow_graupel_velocity(
        v_s, ρ, φ_in * q_pos, T, α_g, T_min, T_max,
    )
    w_out = blend_snow_graupel_velocity(
        v_s, ρ, φ_out * q_pos, T, α_g, T_min, T_max,
    )
    return a_s * φ_in * w_in + (one(FT) - a_s) * φ_out * w_out
end

"""
    shaft_weighted_terminal_velocity(
        terminal_velocity_fn, var_name, ρ, q, β_p, a_p, a_floor,
    )

Return the terminal velocity that carries the sedimentation flux of a 1-moment
species placed on the subgrid precipitation shaft of the quadrature
microphysics (`sgs_placement_factor`).

A fraction `β_p` of the mean specific humidity `q` of the species is confined
to the shaft, of area fraction `a_s = max(a_p, a_floor)`, the same shaft width
`microphysics_tendencies_1m` uses. The shaft holds `φ_in q` and the rest of the
cell holds `φ_out q`, with

    φ_in = (1 − β_p) + β_p / a_s,    φ_out = 1 − β_p,

so that `a_s φ_in + (1 − a_s) φ_out = 1`. The two zones fall at their own
terminal velocities, and the sum of their fluxes is `ρ q w_eff` with the
mass-weighted mean velocity

    w_eff = a_s φ_in w(ρ, φ_in q) + (1 − a_s) φ_out w(ρ, φ_out q).

`w_eff` equals `w(ρ, q)` when `β_p = 0`, when `a_s = 1`, or when `w` is
constant. For a power law `w ∝ q^b` with `b > 0`, `w_eff` exceeds `w(ρ, q)`.

# Arguments

  - `terminal_velocity_fn`: Callable `(var_name, ρ, q) -> w` [m/s].
  - `var_name`: `MatrixFields.FieldName` naming the species.
  - `ρ`: Air density [kg/m³].
  - `q`: Mean specific humidity of the species [kg/kg]; negative values count
    as zero.
  - `β_p`: Fraction of the species on the shaft (`sgs_precip_incloud_fraction`)
    [-].
  - `a_p`: Overlap precipitation fraction (`ᶜprecip_frac`) [-].
  - `a_floor`: Smallest shaft width (`sgs_precip_fraction_floor`) [-].

# Returns

Terminal velocity [m/s], positive downward.
"""
@inline function shaft_weighted_terminal_velocity(
    terminal_velocity_fn::F,
    var_name,
    ρ,
    q,
    β_p,
    a_p,
    a_floor,
) where {F}
    FT = typeof(ρ)
    q_pos = max(zero(q), q)
    a_s = clamp(max(a_p, a_floor), eps(FT), one(FT))
    φ_out = one(FT) - β_p
    φ_in = φ_out + β_p / a_s
    w_in = terminal_velocity_fn(var_name, ρ, φ_in * q_pos)
    w_out = terminal_velocity_fn(var_name, ρ, φ_out * q_pos)
    return a_s * φ_in * w_in + (one(FT) - a_s) * φ_out * w_out
end

"""
    on_precip_shaft(var_name)

Whether the quadrature microphysics places the 1-moment species `var_name` on
the subgrid precipitation shaft: `true` for rain and snow.
"""
on_precip_shaft(::MatrixFields.FieldName) = false
on_precip_shaft(
    ::Union{MatrixFields.FieldName{(:q_rai,)}, MatrixFields.FieldName{(:q_sno,)}},
) = true

"""
    precip_shaft_options(atmos, params)

Return the precipitation shaft placement for the 1-moment sedimentation
velocities as `(; β_p, β_rai, β_sno, a_floor, shaft_placement)`. `shaft_placement`
is `true` where `microphysics_tendencies_1m` places rain or snow on the shaft,
that is, under SGS quadrature with `max(β_rai, β_sno) > 0`; `β_rai`, `β_sno`,
and `a_floor` are validated by `sgs_microphysics_options` (`β_p` aliases `β_rai`).
"""
function precip_shaft_options(atmos, params)
    FT = eltype(params)
    not_quadrature(atmos.sgs_quadrature) && return (;
        β_p = zero(FT),
        β_rai = zero(FT),
        β_sno = zero(FT),
        a_floor = one(FT),
        shaft_placement = false,
    )
    opts = sgs_microphysics_options(params)
    β_rai = opts.precip_incloud_fraction
    β_sno = opts.snow_incloud_fraction
    return (;
        β_p = β_rai,
        β_rai,
        β_sno,
        a_floor = opts.precip_frac_floor,
        shaft_placement = max(β_rai, β_sno) > 0,
    )
end

@inline _species_shaft_β(::MatrixFields.FieldName{(:q_rai,)}, β_rai, _) = β_rai
@inline _species_shaft_β(::MatrixFields.FieldName{(:q_sno,)}, _, β_sno) = β_sno
@inline _species_shaft_β(::MatrixFields.FieldName, β_rai, _) = zero(β_rai)

"""
    gs_terminal_velocity(
        ::NonEquilibriumMicrophysics1M, tv_mode, var_name, params, ρwχ, ρχ,
    )

Return the grid-scale terminal velocity of a 1-moment species from subdomain fluxes.

With [`FixedTerminalVelocity`](@ref) the prescribed constant is returned and the
flux arguments are ignored. With any state-dependent mode the mass-weighted average
`ρwχ / ρχ` is formed, so that the grid-scale flux equals the sum of the subdomain
fluxes. Two guards protect that division: the result is zero where
`ρχ ≤ ϵ_numerics(FT)`, and negatives from numerical error are clipped to zero,
keeping the grid-scale value bracketed by the subdomain velocities.

# Arguments

  - `tv_mode`: Terminal velocity mode, dispatched on.
  - `var_name`: `MatrixFields.FieldName` naming the species.
  - `params`: Cloud microphysics parameters
  - `ρwχ`: Area-weighted sum of subdomain sedimentation fluxes [kg/m²/s].
  - `ρχ`: Area-weighted sum of subdomain species masses [kg/m³].

# Returns

Terminal velocity [m/s], non-negative and positive downward.

Called from `set_precipitation_velocities!`.
"""
gs_terminal_velocity(
    cm_1m::NonEquilibriumMicrophysics1M,
    tv_mode::FixedTerminalVelocity,
    var_name,
    params,
    args...,
) = terminal_velocity(cm_1m, tv_mode, var_name, params)

gs_terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::AbstractTerminalVelocityMode,
    var_name,
    params,
    ρwχ,
    ρχ::FT,
) where {FT} = ifelse(ρχ > ϵ_numerics(FT), max(ρwχ / ρχ, zero(ρχ)), zero(ρχ))

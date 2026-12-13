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
(power law), and return zero for `q ≤ ϵ_numerics`. Only these combinations have
methods. The column sweeps evaluate the same methods (`_tv_1m_*`).

# Arguments

  - `microphysics_model`: Microphysics model; only `NonEquilibriumMicrophysics1M`
    is implemented.
  - `tv_mode`: Terminal velocity mode, dispatched on.
  - `var_name`: `MatrixFields.FieldName` naming the species.
  - `cmc`, `cmp`: Cloud condensate and precipitation parameter sets; `cmc`
    needs the members `liquid`, `ice`, `stokes`, and `Ch2022`.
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
    q > ϵ_numerics(typeof(q)) ? CMNe.terminal_velocity(cmc.liquid, cmc.stokes, ρ, q) :
    zero(q)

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
    q > ϵ_numerics(typeof(q)) ?
    CMNe.terminal_velocity(cmc.ice, cmc.Ch2022.small_ice, ρ, q) : zero(q)

"""
    cloud_ice_sed_number_ratio(T, r_cold, T_c, ΔT)

Return the dimensionless cold-TTL environment cloud-ice sedimentation number
ratio `N_{0,sed}(T) / N_{0,base}` in `[r_cold, 1]`:

    g_cold(T) = 1 / (1 + exp(clamp((T - T_c) / max(ΔT, eps(FT)), -20, 20))),
    ratio(T)  = 1 - (1 - r_cold) * g_cold(T).

Returns `1` when `r_cold == 1` (default-off).
"""
@inline function cloud_ice_sed_number_ratio(
    T::FT,
    r_cold::FT,
    T_c::FT,
    ΔT::FT,
) where {FT}
    one_FT = one(FT)
    x = clamp((T - T_c) / max(ΔT, eps(FT)), FT(-20), FT(20))
    g_cold = one_FT / (one_FT + exp(x))
    return one_FT - (one_FT - r_cold) * g_cold
end

"""
    env_terminal_velocity(mm, mode, name, params, cmc, cmp, ρ, q, T, r_cold, T_c, ΔT)

Environment/grid-scale sedimentation velocity wrapper. For 1M `Chen2022` cloud
ice (`q_icl`) when `r_cold < 1`, scales `q` by
`1 / cloud_ice_sed_number_ratio(T, r_cold, T_c, ΔT)` (algebraically equivalent
to replacing fixed `N_0` by `N_{0,sed}(T)` in `CMNe.terminal_velocity`), while
retaining the unscaled `q > ϵ_numerics(FT)` gate so sub-epsilon noise never
produces a nonzero fall speed. All other species/modes (and `r_cold == 1`) call
the unmodified 8-argument `terminal_velocity` verbatim (0-ULP).
"""
@inline env_terminal_velocity(
    mm,
    mode,
    name,
    params,
    cmc,
    cmp,
    ρ,
    q,
    T,
    r_cold,
    T_c,
    ΔT,
) = terminal_velocity(mm, mode, name, params, cmc, cmp, ρ, q)

@inline function env_terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Chen2022TerminalVelocity,
    ::MatrixFields.FieldName{(:q_icl,)},
    params,
    cmc,
    cmp,
    ρ::FT,
    q::FT,
    T::FT,
    r_cold::FT,
    T_c::FT,
    ΔT::FT,
) where {FT}
    if r_cold == one(FT)
        return terminal_velocity(
            NonEquilibriumMicrophysics1M(),
            Chen2022TerminalVelocity(),
            @name(q_icl),
            params,
            cmc,
            cmp,
            ρ,
            q,
        )
    end
    scale = one(FT) / cloud_ice_sed_number_ratio(T, r_cold, T_c, ΔT)
    above_eps = q > ϵ_numerics(FT)
    q_eff = ifelse(above_eps, q * scale, zero(FT))
    return ifelse(
        above_eps,
        CMNe.terminal_velocity(cmc.ice, cmc.Ch2022.small_ice, ρ, q_eff),
        zero(FT),
    )
end

# Rain, 1M
terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::FixedTerminalVelocity,
    ::MatrixFields.FieldName{(:q_rai,)},
    params,
    args...,
) = CAP.fixed_rain_terminal_velocity(params)

# The rain terminal velocity varies as a fractional power of `q` whose slope
# steepens as `q -> 0`. Evaluating `w` at `max(q, 1e-8)` floors tiny rain
# amounts to a minimum power-law fall speed (~0.8 m/s).
terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Blk1MTerminalVelocity,
    ::MatrixFields.FieldName{(:q_rai,)},
    params,
    cmc,
    cmp,
    ρ,
    q::FT,
) where {FT} =
    q > ϵ_numerics(FT) ?
    CM1.terminal_velocity(
        cmp.precip.rain,
        cmp.terminal_velocity.rain,
        ρ,
        max(q, FT(1e-8)),
    ) : zero(FT)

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
    q > ϵ_numerics(FT) ?
    CM1.terminal_velocity(cmp.precip.rain, cmc.Ch2022.rain, ρ, max(q, FT(1e-8))) :
    zero(FT)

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
    q > ϵ_numerics(typeof(q)) ?
    CM1.terminal_velocity(cmp.precip.snow, cmp.terminal_velocity.snow, ρ, q) : zero(q)

terminal_velocity(
    ::NonEquilibriumMicrophysics1M,
    ::Chen2022TerminalVelocity,
    ::MatrixFields.FieldName{(:q_sno,)},
    params,
    cmc,
    cmp,
    ρ,
    q,
) =
    q > ϵ_numerics(typeof(q)) ?
    CM1.terminal_velocity(cmp.precip.snow, cmc.Ch2022.large_ice, ρ, q) : zero(q)

"""
    shaft_weighted_terminal_velocity(
        terminal_velocity_fn, var_name, ρ, q, β_p, a_p, a_floor,
    )

Return the terminal velocity that carries the sedimentation flux of a 1-moment
species placed on the subgrid precipitation shaft of the quadrature
microphysics (`sgs_placement_factor`).

A fraction `β_p` of the mean specific humidity `q` of the species is confined
to the shaft, of area fraction `a_s = max(a_p, a_floor)`, the same shaft width
`_sgs_cell_step_1m` uses. The shaft holds `φ_in q` and the rest of the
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
    if (β_p <= zero(FT)) | (a_s >= one(FT))
        return terminal_velocity_fn(var_name, ρ, q_pos)
    end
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
velocities as `(; β_p, a_floor, shaft_placement)`. `shaft_placement` is `true`
where `_sgs_cell_step_1m` places rain and snow on the shaft, that is,
under SGS quadrature with `sgs_precip_incloud_fraction > 0`; `β_p` and
`a_floor` are then `sgs_precip_incloud_fraction` and
`sgs_precip_fraction_floor`, validated by `sgs_microphysics_options`.
"""
function precip_shaft_options(atmos, params)
    FT = eltype(params)
    not_quadrature(atmos.sgs_quadrature) &&
        return (; β_p = zero(FT), a_floor = one(FT), shaft_placement = false)
    opts = sgs_microphysics_options(params)
    β_p = opts.precip_incloud_fraction
    return (; β_p, a_floor = opts.precip_frac_floor, shaft_placement = β_p > 0)
end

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
    ρχ,
) = grid_mean_fall_speed(ρwχ, ρχ, zero(ρχ))

"""
    grid_mean_fall_speed(ρwχ, ρχ, w_empty)

Mass-weighted fall speed `max(ρwχ / ρχ, 0)` [m/s] of a quantity with the
grid-mean content `ρχ` and the summed subdomain flux `ρwχ`, or `w_empty` where
`ρχ ≤ ϵ_numerics`.
"""
@inline grid_mean_fall_speed(ρwχ, ρχ::FT, w_empty) where {FT} = ifelse(
    ρχ > ϵ_numerics(FT),
    max(ρwχ / max(ρχ, ϵ_numerics(FT)), zero(FT)),
    w_empty,
)

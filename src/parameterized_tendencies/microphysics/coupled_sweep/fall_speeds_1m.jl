"""
    VelocityConfig1M

Terminal-velocity modes, fixed fall speeds, and velocity parameters of the four
1-moment species, in the form the column sweeps carry them.

# Fields

  - `mode_lcl`, `mode_icl`, `mode_rai`, `mode_sno`: terminal-velocity mode of
    each species; the `_tv_1m_*` methods dispatch on them.
  - `fixed_w_lcl`, `fixed_w_icl`, `fixed_w_rai`, `fixed_w_sno`: fall speeds of
    `FixedTerminalVelocity` [m/s].
  - `cmc_tv`: velocity members of the cloud parameters (`liquid`, `ice`, `stokes`,
    `Ch2022`), folded into the type on GPUs (`_fold`).
  - `cmp`: 1-moment microphysics parameters, folded likewise.
"""
struct VelocityConfig1M{ML, MI, MR, MS, FT, TVC, CMP1}
    mode_lcl::ML
    mode_icl::MI
    mode_rai::MR
    mode_sno::MS
    fixed_w_lcl::FT
    fixed_w_icl::FT
    fixed_w_rai::FT
    fixed_w_sno::FT
    cmc_tv::TVC
    cmp::CMP1
end

function VelocityConfig1M(water, params, dev, cmp)
    cmc = CAP.microphysics_cloud_params(params)
    tv = (; cmc.liquid, cmc.ice, cmc.stokes, cmc.Ch2022)
    return VelocityConfig1M(
        water.terminal_velocity_liquid,
        water.terminal_velocity_ice,
        water.terminal_velocity_rain,
        water.terminal_velocity_snow,
        CAP.fixed_cloud_liquid_terminal_velocity(params),
        CAP.fixed_cloud_ice_terminal_velocity(params),
        CAP.fixed_rain_terminal_velocity(params),
        CAP.fixed_snow_terminal_velocity(params),
        _fold(dev, tv),
        _fold(dev, cmp),
    )
end

@inline _tv_1m_lcl(vc::VelocityConfig1M{FixedTerminalVelocity}, ρ, q) =
    vc.fixed_w_lcl
@inline function _tv_1m_lcl(
    vc::VelocityConfig1M{StokesTerminalVelocity},
    ρ,
    q,
)
    FT = typeof(ρ)
    q > FT(CMU.ϵ_numerics(FT)) || return zero(FT)
    cmc = _unwrapped(vc.cmc_tv)
    return CMNe.terminal_velocity(cmc.liquid, cmc.stokes, ρ, q)
end

@inline _tv_1m_icl(
    vc::VelocityConfig1M{<:Any, FixedTerminalVelocity},
    ρ,
    q,
) = vc.fixed_w_icl
@inline function _tv_1m_icl(
    vc::VelocityConfig1M{<:Any, Chen2022TerminalVelocity},
    ρ,
    q,
)
    FT = typeof(ρ)
    q > FT(CMU.ϵ_numerics(FT)) || return zero(FT)
    cmc = _unwrapped(vc.cmc_tv)
    return CMNe.terminal_velocity(cmc.ice, cmc.Ch2022.small_ice, ρ, q)
end

@inline _tv_1m_rai(
    vc::VelocityConfig1M{<:Any, <:Any, FixedTerminalVelocity},
    ρ,
    q,
) = vc.fixed_w_rai
# The rain fall speed is evaluated at a content of at least `1e-8`, the floor
# of `terminal_velocity` (`terminal_velocity_utils.jl`): rain below the floor
# falls at the speed of the floor, about 0.8 m/s for the power law of
# `Blk1MTerminalVelocity`.
@inline function _tv_1m_rai(
    vc::VelocityConfig1M{<:Any, <:Any, Blk1MTerminalVelocity},
    ρ,
    q,
)
    FT = typeof(ρ)
    q > FT(CMU.ϵ_numerics(FT)) || return zero(FT)
    cmp = _unwrapped(vc.cmp)
    return CM1.terminal_velocity(
        cmp.precip.rain,
        cmp.terminal_velocity.rain,
        ρ,
        max(q, FT(1e-8)),
    )
end
@inline function _tv_1m_rai(
    vc::VelocityConfig1M{<:Any, <:Any, Chen2022TerminalVelocity},
    ρ,
    q,
)
    FT = typeof(ρ)
    q > FT(CMU.ϵ_numerics(FT)) || return zero(FT)
    cmp = _unwrapped(vc.cmp)
    cmc = _unwrapped(vc.cmc_tv)
    return CM1.terminal_velocity(
        cmp.precip.rain,
        cmc.Ch2022.rain,
        ρ,
        max(q, FT(1e-8)),
    )
end

@inline _tv_1m_sno(
    vc::VelocityConfig1M{<:Any, <:Any, <:Any, FixedTerminalVelocity},
    ρ,
    q,
) = vc.fixed_w_sno
@inline function _tv_1m_sno(
    vc::VelocityConfig1M{<:Any, <:Any, <:Any, Blk1MTerminalVelocity},
    ρ,
    q,
)
    FT = typeof(ρ)
    q > FT(CMU.ϵ_numerics(FT)) || return zero(FT)
    cmp = _unwrapped(vc.cmp)
    return CM1.terminal_velocity(
        cmp.precip.snow,
        cmp.terminal_velocity.snow,
        ρ,
        q,
    )
end
@inline function _tv_1m_sno(
    vc::VelocityConfig1M{<:Any, <:Any, <:Any, Chen2022TerminalVelocity},
    ρ,
    q,
)
    FT = typeof(ρ)
    q > FT(CMU.ϵ_numerics(FT)) || return zero(FT)
    cmp = _unwrapped(vc.cmp)
    cmc = _unwrapped(vc.cmc_tv)
    return CM1.terminal_velocity(cmp.precip.snow, cmc.Ch2022.large_ice, ρ, q)
end

"""
    Concentrated(scale)

Subgrid placement of a species for its fall speed: the species occupies the
fraction `1 / scale` of the cell, where its specific content is `scale` times
the cell mean. `Concentrated(1)` is a species spread over the whole cell.
"""
struct Concentrated{FT}
    scale::FT
end

"""
    PrecipShaft(β_p, a_s)

Subgrid placement of precipitation for its fall speed: the fraction `β_p` of
the cell-mean content falls inside a shaft of area fraction `a_s`, and the rest
is spread over the whole cell. `β_p = 0` is precipitation spread over the whole
cell.
"""
struct PrecipShaft{FT}
    β_p::FT
    a_s::FT
end

"""
    _placed_tv_1m(tv_fn, vc, ρ, q, placement)

Fall speed [m/s] that carries the cell-mean flux `ρ q w` of a species with the
cell-mean specific content `q` and the subgrid `placement`
([`Concentrated`](@ref) or [`PrecipShaft`](@ref)). `tv_fn` is one of the
`_tv_1m_*` functions.
"""
@inline _placed_tv_1m(tv_fn::F, vc, ρ, q, place::Concentrated) where {F} =
    tv_fn(vc, ρ, q * place.scale)
@inline function _placed_tv_1m(
    tv_fn::F,
    vc,
    ρ::FT,
    q::FT,
    (; β_p, a_s)::PrecipShaft{FT},
) where {F, FT}
    β_p > zero(FT) || return tv_fn(vc, ρ, q)
    q_pos = max(zero(FT), q)
    φ_out = one(FT) - β_p
    φ_in = φ_out + β_p / a_s
    w_in = tv_fn(vc, ρ, φ_in * q_pos)
    w_out = tv_fn(vc, ρ, φ_out * q_pos)
    return a_s * φ_in * w_in + (one(FT) - a_s) * φ_out * w_out
end

"""
    _two_step_sed_velocity(tv_fn, vc, ρ, q, S_in, w_above, dz, dt, placement)

Fall speed `w` [m/s] of a species in a cell of depth `dz` and the mean `q̄` of
the species over the step `dt` under sedimentation alone, as `(w, q̄)`. The
species starts at `q` and gains `S_in` [kg/kg/s] from the cell above.

The fall speed depends on the mean, and the mean on the fall speed through the
decay rate `w / dz`:

    q̄ = q φ₁(-w dt / dz) + S_in dt φ₂(-w dt / dz),    w = w(q̄).

The pair comes from 2 fixed-point updates that start from the fall speed
`w_above` of the cell above, so precipitation that enters an empty cell falls
through it within the step.
"""
@inline function _two_step_sed_velocity(
    tv_fn::F,
    vc::VelocityConfig1M,
    ρ::FT,
    q::FT,
    S_in::FT,
    w_above::FT,
    dz::FT,
    dt::FT,
    place,
) where {F, FT <: AbstractFloat}
    S_dt = max(zero(FT), S_in * dt)
    q_pos = max(zero(FT), q)
    q_sup = q_pos + S_dt
    if q_sup <= zero(FT)
        w_empty = max(zero(FT), _placed_tv_1m(tv_fn, vc, ρ, zero(FT), place))
        return (w_empty, zero(FT))
    end
    if q_sup <= FT(CMU.ϵ_numerics(FT))
        w_sup = max(zero(FT), _placed_tv_1m(tv_fn, vc, ρ, q_sup, place))
        w_sup <= zero(FT) && return (zero(FT), muladd(FT(0.5), S_dt, q_pos))
    end
    inv_dz = one(FT) / max(dz, floatmin(FT))
    w = max(zero(FT), w_above)
    for _ in 1:2
        (_, φ₁, φ₂) = EI.exp_phi1_phi2_neg(w * dt * inv_dz)
        q̄ = muladd(q_pos, φ₁, S_dt * φ₂)
        w = max(zero(FT), _placed_tv_1m(tv_fn, vc, ρ, q̄, place))
    end
    (_, φ₁, φ₂) = EI.exp_phi1_phi2_neg(w * dt * inv_dz)
    return (w, muladd(q_pos, φ₁, S_dt * φ₂))
end

"""
    _donor_bounded_production(D, q, S_in, D_sed, dt)

Mean rate [kg/kg/s] over the step `dt` at which a process with the decay rate
`D` [1/s] draws from a species that starts at `q`, gains `S_in` [kg/kg/s], and
falls out of the cell at the rate `D_sed` [1/s]:

    D [q φ₁(-x) + S_in dt φ₂(-x)],    x = (D_sed + D) dt.

The rate is at most `(q + S_in dt) / dt`, the mass available over the step.
"""
@inline function _donor_bounded_production(D, q, S_in, D_sed, dt)
    (_, φ₁, φ₂) = EI.exp_phi1_phi2_neg((D_sed + D) * dt)
    return D * muladd(q, φ₁, S_in * dt * φ₂)
end

@inline _heat_capacity(::BMT.FixedDensityEnergy, tps, q_tot, q_liq, q_ice) =
    TD.cv_m(tps, q_tot, q_liq, q_ice)
@inline _heat_capacity(::BMT.FixedPressureEnthalpy, tps, q_tot, q_liq, q_ice) =
    TD.cp_m(tps, q_tot, q_liq, q_ice)

# Whether every species in `vc` has zero terminal velocity at zero condensate.
@inline _has_zero_empty_fall_speeds(
    ::VelocityConfig1M{ML, MI, MR, MS},
) where {ML, MI, MR, MS} =
    !(ML <: FixedTerminalVelocity) &&
    !(MI <: FixedTerminalVelocity) &&
    !(MR <: FixedTerminalVelocity) &&
    !(MS <: FixedTerminalVelocity)

# Terminal fall speeds of the four 1M species at zero condensate.
@inline function _empty_fall_speeds_1m(
    vc::VelocityConfig1M,
    ρ::FT,
) where {FT <: AbstractFloat}
    z = zero(FT)
    return SA.SVector{4, FT}(
        max(z, _tv_1m_lcl(vc, ρ, z)),
        max(z, _tv_1m_icl(vc, ρ, z)),
        max(z, _tv_1m_rai(vc, ρ, z)),
        max(z, _tv_1m_sno(vc, ρ, z)),
    )
end

# Out-of-line active-cell path of `_fall_speeds_1m`.
@noinline function _fall_speeds_1m_active(
    constraint,
    vmp,
    vtps,
    vc::VelocityConfig1M,
    ρ::FT,
    T::FT,
    w_air::FT,
    q_tot::FT,
    q::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    w_above::SA.SVector{4, FT},
    dz::FT,
    dt::FT,
    cloud_place,
    precip_place,
) where {FT <: AbstractFloat}
    w_lcl, q̄_lcl = _two_step_sed_velocity(
        _tv_1m_lcl, vc, ρ, q[1], S_in[1], w_above[1], dz, dt, cloud_place,
    )
    w_icl, q̄_icl = _two_step_sed_velocity(
        _tv_1m_icl, vc, ρ, q[2], S_in[2], w_above[2], dz, dt, cloud_place,
    )
    inv_dz = one(FT) / max(dz, floatmin(FT))
    D_sed_lcl = w_lcl * inv_dz
    D_sed_icl = w_icl * inv_dz

    q_vap = max(zero(FT), q_tot - sum(q))
    thermo = (; ρ = max(zero(FT), ρ), T, w = w_air)
    acnv = _autoconversion_production_1m(
        vmp, vtps, thermo, q_vap, q, S_in, q̄_lcl, q̄_icl, D_sed_lcl,
        D_sed_icl, dt,
    )

    S_in_sno = S_in[4] + acnv.P_sno
    w_sno, q̄_sno = _two_step_sed_velocity(
        _tv_1m_sno, vc, ρ, q[4], S_in_sno, w_above[4], dz, dt, precip_place,
    )
    P_melt = _melt_production_1m(
        constraint, vmp, vtps, thermo, q_tot, q_vap, q, S_in, q̄_lcl, q̄_icl,
        q̄_sno, S_in_sno, D_sed_lcl + acnv.D_acnv_lcl, w_sno * inv_dz, dt,
    )

    S_in_rai = S_in[3] + acnv.P_rai + P_melt
    w_rai, q̄_rai = _two_step_sed_velocity(
        _tv_1m_rai, vc, ρ, q[3], S_in_rai, w_above[3], dz, dt, precip_place,
    )
    return (;
        w = SA.SVector{4, FT}(w_lcl, w_icl, w_rai, w_sno),
        q̄ = SA.SVector{4, FT}(q̄_lcl, q̄_icl, q̄_rai, q̄_sno),
    )
end

"""
    _fall_speeds_1m(
        constraint, mp, tps, vc, ρ, T, w_air, q_tot, q, S_in, w_above, dz, dt,
        cloud_place, precip_place,
    )

Fall speeds `w` [m/s] of the four 1-moment species in a cell and their means
`q̄` over the step under sedimentation alone, as `(; w, q̄)` of
`SVector{4}`s ordered `(lcl, icl, rai, sno)`.

Each pair comes from `_two_step_sed_velocity`. For snow and rain, the inflow
includes the precipitation that forms in the cell during the step, so rain
that autoconversion forms at a cloud top, or melting in a melting layer, falls
within the step in which it forms:

  - snow gains the autoconversion of cloud ice,
  - rain gains the autoconversion of cloud liquid, the melting of snow, and the
    cloud liquid that melting snow collects.

The production rates are evaluated at the means `q̄` of their donors and are
bounded by the donor mass (`_donor_bounded_production`); the melting is also
bounded by the mass whose melting cools the cell to freezing, with the heat
capacity of `constraint`. They set the fall speeds only: the species change by
`BMT.coupled_step_1m`.
"""
@inline function _fall_speeds_1m(
    constraint,
    vmp,
    vtps,
    vc::VelocityConfig1M,
    ρ::FT,
    T::FT,
    w_air::FT,
    q_tot::FT,
    q::SA.SVector{4, FT},
    S_in::SA.SVector{4, FT},
    w_above::SA.SVector{4, FT},
    dz::FT,
    dt::FT,
    cloud_place,
    precip_place,
) where {FT <: AbstractFloat}
    z = zero(FT)
    if (q[1] <= z) & (q[2] <= z) & (q[3] <= z) & (q[4] <= z) &
       (S_in[1] <= z) & (S_in[2] <= z) & (S_in[3] <= z) & (S_in[4] <= z)
        return (; w = _empty_fall_speeds_1m(vc, ρ), q̄ = zero(SA.SVector{4, FT}))
    end
    return _fall_speeds_1m_active(
        constraint,
        vmp,
        vtps,
        vc,
        ρ,
        T,
        w_air,
        q_tot,
        q,
        S_in,
        w_above,
        dz,
        dt,
        cloud_place,
        precip_place,
    )
end

# Rates [kg/kg/s] at which the autoconversion of cloud liquid forms rain
# (`P_rai`) and that of cloud ice forms snow (`P_sno`) over the step, and the
# decay rate `D_acnv_lcl` [1/s] of the cloud liquid by its autoconversion.
@inline function _autoconversion_production_1m(
    vmp,
    vtps,
    thermo,
    q_vap::FT,
    q,
    S_in,
    q̄_lcl,
    q̄_icl,
    D_sed_lcl,
    D_sed_icl,
    dt,
) where {FT}
    P_rai = zero(FT)
    P_sno = zero(FT)
    D_acnv_lcl = zero(FT)
    (q̄_lcl > zero(FT)) | (q̄_icl > zero(FT)) ||
        return (; P_rai, P_sno, D_acnv_lcl)
    mp = _unwrapped(vmp)
    tps = _unwrapped(vtps)
    procs = mp.processes
    q_min = max(FT(TD.Parameters.q_min(tps)), floatmin(FT))
    micro = (;
        q_tot = q_vap + q̄_lcl + q̄_icl + q[4],
        q_lcl = q̄_lcl,
        q_icl = q̄_icl,
        q_rai = zero(FT),
        q_sno = q[4],
    )
    if q̄_lcl > zero(FT)
        S_acnv = CM1.conv_q_lcl_to_q_rai(
            procs.rain_autoconversion, mp, tps, micro, thermo,
        )
        D_acnv_lcl = S_acnv / max(q̄_lcl, q_min)
        P_rai = _donor_bounded_production(
            D_acnv_lcl, q[1], S_in[1], D_sed_lcl, dt,
        )
    end
    if q̄_icl > zero(FT)
        # `NoSupersaturation` does not read the size distributions.
        sd = if procs.snow_autoconversion isa
                Union{Nothing, CMP.NoSupersaturation}
            nothing
        else
            CM1.size_distr_parameters(mp, micro, thermo)
        end
        S_acnv = CM1.conv_q_icl_to_q_sno(
            procs.snow_autoconversion, mp, tps, micro, thermo, sd,
        )
        P_sno = _donor_bounded_production(
            S_acnv / max(q̄_icl, q_min), q[2], S_in[2], D_sed_icl, dt,
        )
    end
    return (; P_rai, P_sno, D_acnv_lcl)
end

# Rate [kg/kg/s] at which melting snow forms rain over the step: the melting,
# bounded by the snow mass and by the mass whose melting cools the cell to
# freezing, plus the cloud liquid that the melting snow collects. `S_in_sno`
# and `D_sed_sno` are the inflow and the sedimentation decay rate of the snow,
# and `D_lcl` the decay rate of the cloud liquid by sedimentation and
# autoconversion.
@inline function _melt_production_1m(
    constraint,
    vmp,
    vtps,
    thermo,
    q_tot::FT,
    q_vap,
    q,
    S_in,
    q̄_lcl,
    q̄_icl,
    q̄_sno,
    S_in_sno,
    D_lcl,
    D_sed_sno,
    dt,
) where {FT}
    tps = _unwrapped(vtps)
    T_freeze = FT(TD.Parameters.T_freeze(tps))
    (thermo.T > T_freeze) & (q̄_sno > FT(CMU.ϵ_numerics(FT))) ||
        return zero(FT)
    mp = _unwrapped(vmp)
    procs = mp.processes
    q_min = max(FT(TD.Parameters.q_min(tps)), floatmin(FT))
    micro = (;
        q_tot = q_vap + q̄_lcl + q̄_icl + q̄_sno,
        q_lcl = q̄_lcl,
        q_icl = q̄_icl,
        q_rai = zero(FT),
        q_sno = q̄_sno,
    )
    sd = CM1.size_distr_parameters(mp, micro, thermo)
    S_melt = CM1.conv_q_sno_to_q_rai(procs.snow_melt, mp, tps, micro, thermo, sd)
    collected = if (q̄_lcl > zero(FT)) &
       !isnothing(procs.cloud_liquid_snow_accretion)
        CM1.accretion(
            procs.cloud_liquid_snow_accretion, mp, tps, micro, thermo, sd,
        )
    else
        (; S_accr = zero(FT), S_melt = zero(FT))
    end
    D_melt = (S_melt + collected.S_melt) / max(q̄_sno, q_min)
    P_donor =
        _donor_bounded_production(D_melt, q[4], S_in_sno, D_sed_sno, dt)
    c = _heat_capacity(
        constraint, tps, max(zero(FT), q_tot), q[1] + q[3], q[2] + q[4],
    )
    L_f = TD.latent_heat_fusion(tps, thermo.T)
    P_thermal = c * (thermo.T - T_freeze) / max(L_f * dt, floatmin(FT))
    P_collected = _donor_bounded_production(
        collected.S_accr / max(q̄_lcl, q_min), q[1], S_in[1], D_lcl, dt,
    )
    return min(P_donor, P_thermal) + P_collected
end

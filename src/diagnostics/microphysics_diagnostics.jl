#=
This file is included in Diagnostics.jl

Microphysics 1-moment process and species tendency diagnostics.

Exposes three families of zero-allocation 3D diagnostics for
`NonEquilibriumMicrophysics1M`:
  1. Instantaneous potential process rates
     (`mp1m_S_*`, `mp1mup_S_*`, `mp1men_S_*`):
     `t = 0` un-attenuated rates from
     `BMT.bulk_microphysics_tendencies(InstantaneousVerbose(), ...)`.
  2. Substep-averaged process rates
     (`mp1m_la_S_*`, `mp1mup_la_S_*`, `mp1men_la_S_*`):
     time-averaged rates over `dt_physics_substep` (`nsubs = 1`) from
     `BMT.bulk_microphysics_tendencies(LinearizedAverageVerbose(), ...)`.
     The species sum of `mp1mup_la_S_*` equals `mp1mup_dq_*_dt` to machine
     precision.
  3. Substep-averaged net species tendencies
     (`mp1m_dq_*_dt`, `mp1mup_dq_*_dt`, `mp1men_dq_*_dt`):
     per-species tendencies (`dq_lcl_dt`, `dq_icl_dt`, `dq_rai_dt`, `dq_sno_dt`)
     from `BMT.bulk_microphysics_tendencies(LinearizedAverage(), ...)` over
     `dt_physics_substep` (`nsubs = 1`), area-weighted across environment and
     updraft for `mp1m_dq_*_dt` under `PrognosticEDMFX`.
=#

import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

# ---------------------------------------------------------------------------
# Helpers: clamp specific humidities and evaluate InstantaneousVerbose,
# LinearizedAverageVerbose, or LinearizedAverage extracting one field by name.
# Because everything is @inline, the compiler dead-code-eliminates unused
# source terms inside the broadcast.
# ---------------------------------------------------------------------------
@inline function _safe_mp1m_specifics(q_tot, q_lcl, q_icl, q_rai, q_sno)
    zero_FT = zero(typeof(q_tot))
    q_lcl_pos = max(zero_FT, q_lcl)
    q_icl_pos = max(zero_FT, q_icl)
    q_rai_pos = max(zero_FT, q_rai)
    q_sno_pos = max(zero_FT, q_sno)
    q_tot_safe = max(
        zero_FT,
        q_tot,
        q_lcl_pos + q_icl_pos + q_rai_pos + q_sno_pos,
    )
    return (q_tot_safe, q_lcl_pos, q_icl_pos, q_rai_pos, q_sno_pos)
end

"""
    _mp1m_source_term(::Val{F}, mp, tps, ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno)

Evaluate the instantaneous (`t = 0` potential rate) 1-moment verbose
tendencies with the parameters `mp` and return the source term `F`.

Floors each condensate species (`q_lcl`, `q_icl`, `q_rai`, `q_sno`) at zero and
raises `q_tot` to at least their sum before calling `BMT`, matching the
non-negative condensate projection of the coupled 1M sweep.
"""
@inline function _mp1m_source_term(
    ::Val{F}, mp, tps, ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno,
) where {F}
    (q_tot_safe, q_lcl_pos, q_icl_pos, q_rai_pos, q_sno_pos) =
        _safe_mp1m_specifics(q_tot, q_lcl, q_icl, q_rai, q_sno)
    src = BMT.bulk_microphysics_tendencies(
        BMT.InstantaneousVerbose(),
        BMT.Microphysics1Moment(),
        mp,
        tps,
        ρ,
        T,
        w,
        q_tot_safe,
        q_lcl_pos,
        q_icl_pos,
        q_rai_pos,
        q_sno_pos,
    )
    return getfield(src, F)
end

"""
    _mp1m_linearized_source_term(
        ::Val{F}, mp, tps, ρ, T, w, q_tot,
        q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
    )

Evaluate the substep-averaged 1-moment verbose tendency on `mp` with
`BMT.LinearizedAverageVerbose()` over `(dt, nsubs)` (clamping condensate
inputs non-negative as in `_mp1m_source_term`) and return source term `F`.
"""
@inline function _mp1m_linearized_source_term(
    ::Val{F}, mp, tps, ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
) where {F}
    (q_tot_safe, q_lcl_pos, q_icl_pos, q_rai_pos, q_sno_pos) =
        _safe_mp1m_specifics(q_tot, q_lcl, q_icl, q_rai, q_sno)
    src = BMT.bulk_microphysics_tendencies(
        BMT.LinearizedAverageVerbose(),
        BMT.Microphysics1Moment(),
        mp,
        tps,
        ρ,
        T,
        w,
        q_tot_safe,
        q_lcl_pos,
        q_icl_pos,
        q_rai_pos,
        q_sno_pos,
        dt,
        nsubs,
    )
    return getfield(src, F)
end

"""
    _mp1m_species_tendency(
        ::Val{F}, mp, tps, ρ, T, w, q_tot,
        q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
    )

Evaluate the substep-averaged 1-moment net species tendency `F` on `mp` with
`BMT.LinearizedAverage()` over `(dt, nsubs)`.
"""
@inline function _mp1m_species_tendency(
    ::Val{F}, mp, tps, ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
) where {F}
    (q_tot_safe, q_lcl_pos, q_icl_pos, q_rai_pos, q_sno_pos) =
        _safe_mp1m_specifics(q_tot, q_lcl, q_icl, q_rai, q_sno)
    tend = BMT.bulk_microphysics_tendencies(
        BMT.LinearizedAverage(),
        BMT.Microphysics1Moment(),
        mp,
        tps,
        ρ,
        T,
        w,
        q_tot_safe,
        q_lcl_pos,
        q_icl_pos,
        q_rai_pos,
        q_sno_pos,
        dt,
        nsubs,
    )
    return getfield(tend, F)
end

# ---------------------------------------------------------------------------
# The 1-moment source terms and per-species net tendencies
# Each entry: (field_symbol, human-readable description)
# ---------------------------------------------------------------------------
"""
    MP1M_SOURCE_TERMS

The 1-moment source terms exposed as diagnostics, one for each process rate of
the CloudMicrophysics 1-moment scheme, as `(field_symbol, description)` pairs.

Each entry is registered for the grid mean, the first updraft, and the
environment under both the instantaneous potential-rate prefixes (`mp1m_`,
`mp1mup_`, `mp1men_`) and the substep-averaged `LinearizedAverageVerbose`
prefixes (`mp1m_la_`, `mp1mup_la_`, `mp1men_la_`).
"""
const MP1M_SOURCE_TERMS = [
    (:S_phase_change_vap_lcl, "Vapor ↔ cloud liquid phase change"),
    (:S_phase_change_vap_icl, "Vapor ↔ cloud ice phase change"),
    (:S_acnv_lcl_rai, "Cloud liquid → rain autoconversion"),
    (:S_acnv_icl_sno, "Cloud ice → snow autoconversion"),
    (:S_accr_lcl_rai, "Cloud liquid + rain accretion"),
    (:S_accr_lcl_sno_cold, "Cloud liquid + snow accretion (cold)"),
    (:S_accr_lcl_sno_warm, "Cloud liquid + snow accretion (warm)"),
    (:S_accr_melt_lcl_sno, "Thermal melt of snow by warm cloud liquid"),
    (:S_accr_icl_rai, "Cloud ice + rain accretion (cold, ice → snow)"),
    (:S_accr_melt_icl_rai, "Cloud ice + rain accretion (warm, ice → rain)"),
    (:S_accr_freeze_icl_rai, "Rain frozen in ice-rain collision"),
    (:S_accr_icl_sno, "Cloud ice + snow accretion"),
    (:S_accr_rai_sno_cold, "Rain-snow accretion (cold, rain → snow)"),
    (:S_accr_melt_rai_sno, "Thermal melt of snow by warm rain"),
    (:S_phase_change_vap_rai, "Rain condensation/evaporation"),
    (:S_phase_change_vap_sno, "Snow deposition/sublimation"),
    (:S_melt_icl_lcl, "Cloud ice melt → cloud liquid"),
    (:S_melt_sno_rai, "Snow melt → rain"),
    (:S_freeze_lcl_icl, "Cloud liquid freezing → cloud ice"),
]

"""
    MP1M_SPECIES_TENDENCIES

The four substep-averaged per-species 1-moment microphysics net tendencies
(`dq_lcl_dt`, `dq_icl_dt`, `dq_rai_dt`, `dq_sno_dt`), registered under the
`mp1m_`, `mp1mup_`, and `mp1men_` prefixes.
"""
const MP1M_SPECIES_TENDENCIES = [
    (:dq_lcl_dt, "Applied net cloud liquid tendency"),
    (:dq_icl_dt, "Applied net cloud ice tendency"),
    (:dq_rai_dt, "Applied net rain tendency"),
    (:dq_sno_dt, "Applied net snow tendency"),
]

# ---------------------------------------------------------------------------
# Grid-mean compute functions (instantaneous & LinearizedAverageVerbose)
# ---------------------------------------------------------------------------
"""
    compute_mp1m_source(state, cache, ::Val{F})
    compute_mp1m_source(state, cache, time, F)

Evaluate the instantaneous (`t = 0` potential rate) 1-moment source term `F` on
the grid-mean state.
"""
function compute_mp1m_source(state, cache, ::Val{F}) where {F}
    cmp = CAP.microphysics_1m_params(cache.params)
    thp = CAP.thermodynamics_params(cache.params)
    ᶜρ = state.c.ρ
    ᶜT = cache.precomputed.ᶜT
    ᶜw = @. lazy(w_component(Geometry.WVector(cache.precomputed.ᶜu)))
    ᶜq_tot = @. lazy(specific(state.c.ρq_tot, ᶜρ))
    ᶜq_lcl = @. lazy(specific(state.c.ρq_lcl, ᶜρ))
    ᶜq_icl = @. lazy(specific(state.c.ρq_icl, ᶜρ))
    ᶜq_rai = @. lazy(specific(state.c.ρq_rai, ᶜρ))
    ᶜq_sno = @. lazy(specific(state.c.ρq_sno, ᶜρ))
    return @. lazy(
        _mp1m_source_term(
            $Val(F), cmp, thp,
            ᶜρ, ᶜT, ᶜw, ᶜq_tot, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
        ),
    )
end

# Dispatch: only defined for 1M microphysics
compute_mp1m_source(state, cache, time, F) =
    compute_mp1m_source(state, cache, time, F, cache.atmos.microphysics_model)
compute_mp1m_source(_, _, _, F, model) =
    error_diagnostic_variable("mp1m_$(F)", model)
compute_mp1m_source(state, cache, _, F, ::NonEquilibriumMicrophysics1M) =
    compute_mp1m_source(state, cache, F)

"""
    compute_mp1m_linearized_source(state, cache, ::Val{F})
    compute_mp1m_linearized_source(state, cache, time, F)

Evaluate the substep-averaged (`LinearizedAverageVerbose`) 1-moment source term
`F` on the grid-mean state over `dt_physics_substep` (`nsubs = 1`).
"""
function compute_mp1m_linearized_source(state, cache, ::Val{F}) where {F}
    cmp = CAP.microphysics_1m_params(cache.params)
    thp = CAP.thermodynamics_params(cache.params)
    ᶜρ = state.c.ρ
    FT = eltype(ᶜρ)
    dt = FT(cache.atmos.numerics.dt_physics_substep)
    ᶜT = cache.precomputed.ᶜT
    ᶜw = @. lazy(w_component(Geometry.WVector(cache.precomputed.ᶜu)))
    ᶜq_tot = @. lazy(specific(state.c.ρq_tot, ᶜρ))
    ᶜq_lcl = @. lazy(specific(state.c.ρq_lcl, ᶜρ))
    ᶜq_icl = @. lazy(specific(state.c.ρq_icl, ᶜρ))
    ᶜq_rai = @. lazy(specific(state.c.ρq_rai, ᶜρ))
    ᶜq_sno = @. lazy(specific(state.c.ρq_sno, ᶜρ))
    return @. lazy(
        _mp1m_linearized_source_term(
            $Val(F), cmp, thp,
            ᶜρ, ᶜT, ᶜw, ᶜq_tot, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno, dt, 1,
        ),
    )
end

compute_mp1m_linearized_source(state, cache, time, F) =
    compute_mp1m_linearized_source(
        state, cache, time, F, cache.atmos.microphysics_model,
    )
compute_mp1m_linearized_source(_, _, _, F, model) =
    error_diagnostic_variable("mp1m_la_$(F)", model)
compute_mp1m_linearized_source(
    state, cache, _, F, ::NonEquilibriumMicrophysics1M,
) = compute_mp1m_linearized_source(state, cache, F)

# ---------------------------------------------------------------------------
# Updraft compute functions (PrognosticEDMFX, first subdomain)
# ---------------------------------------------------------------------------
"""
    compute_mp1m_source_updraft(state, cache, ::Val{F})
    compute_mp1m_source_updraft(state, cache, time, F)

Evaluate the instantaneous (`t = 0` potential rate) 1-moment source term `F` on
the first updraft subdomain (in-draft specific rate).
"""
function compute_mp1m_source_updraft(state, cache, ::Val{F}) where {F}
    cmp = CAP.microphysics_1m_updraft_params(cache.params)
    thp = CAP.thermodynamics_params(cache.params)
    ᶜρʲ = cache.precomputed.ᶜρʲs.:1
    ᶜTʲ = ᶜdraft_thermo_tuples(state, cache).ᶜTʲs.:1
    ᶜwʲ = @. lazy(w_component(Geometry.WVector($(ᶜdraft_velocities(state, cache)[1]))))
    ᶜq_totʲ = ᶜdraft_thermo_tuples(state, cache).ᶜq_tot_nonnegʲs.:1
    ᶜq_lclʲ = (state.c.sgsʲs.:1).q_lcl
    ᶜq_iclʲ = (state.c.sgsʲs.:1).q_icl
    ᶜq_raiʲ = (state.c.sgsʲs.:1).q_rai
    ᶜq_snoʲ = (state.c.sgsʲs.:1).q_sno
    return @. lazy(
        _mp1m_source_term(
            $Val(F), cmp, thp,
            ᶜρʲ, ᶜTʲ, ᶜwʲ, ᶜq_totʲ, ᶜq_lclʲ, ᶜq_iclʲ, ᶜq_raiʲ, ᶜq_snoʲ,
        ),
    )
end

# Dispatch: only for 1M + PrognosticEDMFX
compute_mp1m_source_updraft(state, cache, time, F) =
    compute_mp1m_source_updraft(
        state, cache, time, F,
        cache.atmos.microphysics_model, cache.atmos.turbconv_model,
    )
compute_mp1m_source_updraft(_, _, _, F, mp_model, tc_model) =
    error_diagnostic_variable("mp1mup_$(F)", (mp_model, tc_model))
compute_mp1m_source_updraft(
    state, cache, _, F,
    ::NonEquilibriumMicrophysics1M, ::PrognosticEDMFX,
) = compute_mp1m_source_updraft(state, cache, F)

"""
    compute_mp1m_linearized_source_updraft(state, cache, ::Val{F})
    compute_mp1m_linearized_source_updraft(state, cache, time, F)

Evaluate the substep-averaged (`LinearizedAverageVerbose`) 1-moment source term
`F` on the first updraft subdomain over `dt_physics_substep` (`nsubs = 1`). The
species sum of these process rates equals `mp1mup_dq_*_dt` to machine precision.
"""
function compute_mp1m_linearized_source_updraft(state, cache, ::Val{F}) where {F}
    cmp = CAP.microphysics_1m_updraft_params(cache.params)
    thp = CAP.thermodynamics_params(cache.params)
    ᶜρʲ = cache.precomputed.ᶜρʲs.:1
    FT = eltype(ᶜρʲ)
    dt = FT(cache.atmos.numerics.dt_physics_substep)
    (; ᶜTʲs, ᶜq_tot_nonnegʲs) = ᶜdraft_thermo_tuples(state, cache)
    ᶜTʲ = ᶜTʲs.:1
    ᶜwʲ = @. lazy(w_component(Geometry.WVector($(ᶜdraft_velocities(state, cache)[1]))))
    ᶜq_totʲ = ᶜq_tot_nonnegʲs.:1
    ᶜq_lclʲ = (state.c.sgsʲs.:1).q_lcl
    ᶜq_iclʲ = (state.c.sgsʲs.:1).q_icl
    ᶜq_raiʲ = (state.c.sgsʲs.:1).q_rai
    ᶜq_snoʲ = (state.c.sgsʲs.:1).q_sno
    return @. lazy(
        _mp1m_linearized_source_term(
            $Val(F), cmp, thp,
            ᶜρʲ, ᶜTʲ, ᶜwʲ, ᶜq_totʲ, ᶜq_lclʲ, ᶜq_iclʲ, ᶜq_raiʲ, ᶜq_snoʲ, dt, 1,
        ),
    )
end

compute_mp1m_linearized_source_updraft(state, cache, time, F) =
    compute_mp1m_linearized_source_updraft(
        state, cache, time, F,
        cache.atmos.microphysics_model, cache.atmos.turbconv_model,
    )
compute_mp1m_linearized_source_updraft(_, _, _, F, mp_model, tc_model) =
    error_diagnostic_variable("mp1mup_la_$(F)", (mp_model, tc_model))
compute_mp1m_linearized_source_updraft(
    state, cache, _, F,
    ::NonEquilibriumMicrophysics1M, ::PrognosticEDMFX,
) = compute_mp1m_linearized_source_updraft(state, cache, F)

# ---------------------------------------------------------------------------
# Environment compute functions (PrognosticEDMFX)
# ---------------------------------------------------------------------------
"""
    compute_mp1m_source_env(state, cache, ::Val{F})
    compute_mp1m_source_env(state, cache, time, F)

Evaluate the instantaneous (`t = 0` potential rate) 1-moment source term `F` on
the environment subdomain.

The four-argument form dispatches jointly on `cache.atmos.microphysics_model` and
`cache.atmos.turbconv_model`, and errors unless both `NonEquilibriumMicrophysics1M` and
`PrognosticEDMFX` are active. The environment density is diagnosed from the environment
temperature and the grid-mean pressure; the condensate and precipitation mixing ratios
come from `ᶜspecific_env_value`. The vertical velocity is that of the environment
tendency (`env_autoconversion_velocity` where it is active).
"""
function compute_mp1m_source_env(state, cache, ::Val{F}) where {F}
    cmp = CAP.microphysics_1m_params(cache.params)
    thp = CAP.thermodynamics_params(cache.params)
    (; ᶜp) = cache.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(state, cache)
    eps_FT = eps(eltype(thp))
    ᶜρ⁰ = @. lazy(
        max(
            eps_FT,
            TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
        ),
    )
    ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), state, cache)
    ᶜq_icl⁰ = ᶜspecific_env_value(@name(q_icl), state, cache)
    # Environment autoconversion velocity (`env_autoconversion_velocity`).
    ᶜw⁰ =
        if uses_env_autoconversion_depth(cmp, cache.params)
            set_env_autoconversion_velocity!(
                cache.scratch.ᶜtemp_scalar_7,
                cache.scratch.ᶜtemp_scalar_8,
                state,
                cache,
                cmp,
                ᶜρ⁰,
                ᶜq_lcl⁰,
                ᶜq_icl⁰,
            )
        elseif hasproperty(cache.precomputed, :ᶜsgs_moments) &&
               uses_env_autoconversion_velocity(cmp, cache.params)
            ᶜenv_autoconversion_velocity(state, cache, ᶜq_lcl⁰, ᶜq_icl⁰)
        else
            @. lazy(w_component(Geometry.WVector($(ᶜenv_velocity(state, cache)))))
        end
    ᶜq_rai⁰ = ᶜspecific_env_value(@name(q_rai), state, cache)
    ᶜq_sno⁰ = ᶜspecific_env_value(@name(q_sno), state, cache)
    return @. lazy(
        _mp1m_source_term(
            $Val(F), cmp, thp,
            ᶜρ⁰, ᶜT⁰, ᶜw⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
        ),
    )
end

# Dispatch: only for 1M + PrognosticEDMFX
compute_mp1m_source_env(state, cache, time, F) =
    compute_mp1m_source_env(
        state, cache, time, F,
        cache.atmos.microphysics_model, cache.atmos.turbconv_model,
    )
compute_mp1m_source_env(_, _, _, F, mp_model, tc_model) =
    error_diagnostic_variable("mp1men_$(F)", (mp_model, tc_model))
compute_mp1m_source_env(
    state, cache, _, F,
    ::NonEquilibriumMicrophysics1M, ::PrognosticEDMFX,
) = compute_mp1m_source_env(state, cache, F)

@inline function _mp1m_env_inputs(state, cache, cmp, thp)
    (; ᶜp) = cache.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(state, cache)
    eps_FT = eps(eltype(thp))
    ᶜρ⁰ = @. lazy(
        max(
            eps_FT,
            TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
        ),
    )
    ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), state, cache)
    ᶜq_icl⁰ = ᶜspecific_env_value(@name(q_icl), state, cache)
    ᶜw⁰ =
        if uses_env_autoconversion_depth(cmp, cache.params)
            set_env_autoconversion_velocity!(
                cache.scratch.ᶜtemp_scalar_7,
                cache.scratch.ᶜtemp_scalar_8,
                state,
                cache,
                cmp,
                ᶜρ⁰,
                ᶜq_lcl⁰,
                ᶜq_icl⁰,
            )
        elseif hasproperty(cache.precomputed, :ᶜsgs_moments) &&
               uses_env_autoconversion_velocity(cmp, cache.params)
            ᶜenv_autoconversion_velocity(state, cache, ᶜq_lcl⁰, ᶜq_icl⁰)
        else
            @. lazy(w_component(Geometry.WVector($(ᶜenv_velocity(state, cache)))))
        end
    ᶜq_rai⁰ = ᶜspecific_env_value(@name(q_rai), state, cache)
    ᶜq_sno⁰ = ᶜspecific_env_value(@name(q_sno), state, cache)
    return (; ᶜρ⁰, ᶜT⁰, ᶜw⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰)
end

"""
    compute_mp1m_linearized_source_env(state, cache, ::Val{F})
    compute_mp1m_linearized_source_env(state, cache, time, F)

Evaluate the substep-averaged (`LinearizedAverageVerbose`) 1-moment source term
`F` on the environment mean state over `dt_physics_substep` (`nsubs = 1`).
"""
function compute_mp1m_linearized_source_env(state, cache, ::Val{F}) where {F}
    cmp = CAP.microphysics_1m_params(cache.params)
    thp = CAP.thermodynamics_params(cache.params)
    FT = eltype(state.c.ρ)
    dt = FT(cache.atmos.numerics.dt_physics_substep)
    (; ᶜρ⁰, ᶜT⁰, ᶜw⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰) =
        _mp1m_env_inputs(state, cache, cmp, thp)
    return @. lazy(
        _mp1m_linearized_source_term(
            $Val(F), cmp, thp,
            ᶜρ⁰, ᶜT⁰, ᶜw⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
            dt, 1,
        ),
    )
end

compute_mp1m_linearized_source_env(state, cache, time, F) =
    compute_mp1m_linearized_source_env(
        state, cache, time, F,
        cache.atmos.microphysics_model, cache.atmos.turbconv_model,
    )
compute_mp1m_linearized_source_env(_, _, _, F, mp_model, tc_model) =
    error_diagnostic_variable("mp1men_la_$(F)", (mp_model, tc_model))
compute_mp1m_linearized_source_env(
    state, cache, _, F,
    ::NonEquilibriumMicrophysics1M, ::PrognosticEDMFX,
) = compute_mp1m_linearized_source_env(state, cache, F)

# ---------------------------------------------------------------------------
# Substep-averaged per-species net tendency compute functions
# ---------------------------------------------------------------------------
"""
    compute_mp1m_species_tendency(state, cache, time, ::Val{F})

Return the grid-mean substep-averaged 1-moment specific tendency `dq_*/dt`
evaluated with `BMT.LinearizedAverage()` over `dt_physics_substep` (`nsubs = 1`)
(area-weighting environment and first updraft under `PrognosticEDMFX`).
"""
compute_mp1m_species_tendency(state, cache, time, F) =
    compute_mp1m_species_tendency(
        state, cache, time, F,
        cache.atmos.microphysics_model, cache.atmos.turbconv_model,
    )
compute_mp1m_species_tendency(_, _, _, ::Val{F}, mp_model, tc_model) where {F} =
    error_diagnostic_variable("mp1m_$(F)", (mp_model, tc_model))
function compute_mp1m_species_tendency(
    state, cache, _, ::Val{F}, ::NonEquilibriumMicrophysics1M, _,
) where {F}
    cmp = CAP.microphysics_1m_params(cache.params)
    thp = CAP.thermodynamics_params(cache.params)
    ᶜρ = state.c.ρ
    FT = eltype(ᶜρ)
    dt = FT(cache.atmos.numerics.dt_physics_substep)
    ᶜT = cache.precomputed.ᶜT
    ᶜw = @. lazy(w_component(Geometry.WVector(cache.precomputed.ᶜu)))
    ᶜq_tot = @. lazy(specific(state.c.ρq_tot, ᶜρ))
    ᶜq_lcl = @. lazy(specific(state.c.ρq_lcl, ᶜρ))
    ᶜq_icl = @. lazy(specific(state.c.ρq_icl, ᶜρ))
    ᶜq_rai = @. lazy(specific(state.c.ρq_rai, ᶜρ))
    ᶜq_sno = @. lazy(specific(state.c.ρq_sno, ᶜρ))
    return @. lazy(
        _mp1m_species_tendency(
            $Val(F), cmp, thp,
            ᶜρ, ᶜT, ᶜw, ᶜq_tot, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno, dt, 1,
        ),
    )
end
function compute_mp1m_species_tendency(
    state,
    cache,
    time,
    F::Val,
    mp::NonEquilibriumMicrophysics1M,
    tm::PrognosticEDMFX,
)
    ᶜρ = state.c.ρ
    ᶜρa¹ = (state.c.sgsʲs.:1).ρa
    ᶜρa⁰ = @. lazy(ρa⁰(ᶜρ, state.c.sgsʲs, tm))
    ᶜtend⁰ = compute_mp1m_species_tendency_env(state, cache, time, F, mp, tm)
    ᶜtend¹ = compute_mp1m_species_tendency_updraft(state, cache, time, F, mp, tm)
    return @. lazy((ᶜρa⁰ * ᶜtend⁰ + ᶜρa¹ * ᶜtend¹) / ᶜρ)
end

"""
    compute_mp1m_species_tendency_updraft(state, cache, time, ::Val{F})

Return the in-draft substep-averaged 1-moment specific tendency `dq_*/dt` on the
first updraft subdomain from `BMT.LinearizedAverage()` over
`dt_physics_substep` (`nsubs = 1`).
"""
compute_mp1m_species_tendency_updraft(state, cache, time, F) =
    compute_mp1m_species_tendency_updraft(
        state, cache, time, F,
        cache.atmos.microphysics_model, cache.atmos.turbconv_model,
    )
compute_mp1m_species_tendency_updraft(
    _, _, _, ::Val{F}, mp_model, tc_model,
) where {F} = error_diagnostic_variable("mp1mup_$(F)", (mp_model, tc_model))
function compute_mp1m_species_tendency_updraft(
    state,
    cache,
    _,
    ::Val{F},
    ::NonEquilibriumMicrophysics1M,
    ::PrognosticEDMFX,
) where {F}
    cmp = CAP.microphysics_1m_updraft_params(cache.params)
    thp = CAP.thermodynamics_params(cache.params)
    ᶜρʲ = cache.precomputed.ᶜρʲs.:1
    FT = eltype(ᶜρʲ)
    dt = FT(cache.atmos.numerics.dt_physics_substep)
    (; ᶜTʲs, ᶜq_tot_nonnegʲs) = ᶜdraft_thermo_tuples(state, cache)
    ᶜTʲ = ᶜTʲs.:1
    ᶜwʲ = @. lazy(w_component(Geometry.WVector($(ᶜdraft_velocities(state, cache)[1]))))
    ᶜq_totʲ = ᶜq_tot_nonnegʲs.:1
    ᶜq_lclʲ = (state.c.sgsʲs.:1).q_lcl
    ᶜq_iclʲ = (state.c.sgsʲs.:1).q_icl
    ᶜq_raiʲ = (state.c.sgsʲs.:1).q_rai
    ᶜq_snoʲ = (state.c.sgsʲs.:1).q_sno
    return @. lazy(
        _mp1m_species_tendency(
            $Val(F), cmp, thp,
            ᶜρʲ, ᶜTʲ, ᶜwʲ, ᶜq_totʲ, ᶜq_lclʲ, ᶜq_iclʲ, ᶜq_raiʲ, ᶜq_snoʲ, dt, 1,
        ),
    )
end

"""
    compute_mp1m_species_tendency_env(state, cache, time, ::Val{F})

Return the environment substep-averaged 1-moment specific tendency `dq_*/dt`
from `BMT.LinearizedAverage()` over `dt_physics_substep` (`nsubs = 1`).
"""
compute_mp1m_species_tendency_env(state, cache, time, F) =
    compute_mp1m_species_tendency_env(
        state, cache, time, F,
        cache.atmos.microphysics_model, cache.atmos.turbconv_model,
    )
compute_mp1m_species_tendency_env(
    _, _, _, ::Val{F}, mp_model, tc_model,
) where {F} = error_diagnostic_variable("mp1men_$(F)", (mp_model, tc_model))
function compute_mp1m_species_tendency_env(
    state,
    cache,
    _,
    ::Val{F},
    ::NonEquilibriumMicrophysics1M,
    ::PrognosticEDMFX,
) where {F}
    cmp = CAP.microphysics_1m_params(cache.params)
    thp = CAP.thermodynamics_params(cache.params)
    FT = eltype(state.c.ρ)
    dt = FT(cache.atmos.numerics.dt_physics_substep)
    (; ᶜρ⁰, ᶜT⁰, ᶜw⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰) =
        _mp1m_env_inputs(state, cache, cmp, thp)
    return @. lazy(
        _mp1m_species_tendency(
            $Val(F), cmp, thp,
            ᶜρ⁰, ᶜT⁰, ᶜw⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
            dt, 1,
        ),
    )
end

# ---------------------------------------------------------------------------
# Register all diagnostics via loops
# ---------------------------------------------------------------------------

for (prefix, label, location, compute_fn) in (
    ("mp1m", "", "grid-mean state", compute_mp1m_source),
    (
        "mp1mup",
        " Updraft",
        "updraft state (first subdomain)",
        compute_mp1m_source_updraft,
    ),
    (
        "mp1men",
        " Environment",
        "environment state",
        compute_mp1m_source_env,
    ),
)
    for (field, description) in MP1M_SOURCE_TERMS
        add_diagnostic_variable!(;
            short_name = "$(prefix)_$(field)",
            long_name = "1M Microphysics$(label) Instantaneous Potential Rate: $(description)",
            units = "kg kg^-1 s^-1",
            comments = "Instantaneous potential rate (t = 0, un-attenuated by substep " *
                       "averaging) of source term $(field) from " *
                       "bulk_microphysics_tendencies(InstantaneousVerbose()). " *
                       "Evaluated at $(location).",
            compute = let F = Val(field), f = compute_fn
                (state, cache, time) -> f(state, cache, time, F)
            end,
        )
    end
end

for (prefix, label, location, compute_fn) in (
    ("mp1m_la", "", "grid-mean state", compute_mp1m_linearized_source),
    (
        "mp1mup_la",
        " Updraft",
        "updraft state (first subdomain)",
        compute_mp1m_linearized_source_updraft,
    ),
    (
        "mp1men_la",
        " Environment",
        "environment state",
        compute_mp1m_linearized_source_env,
    ),
)
    for (field, description) in MP1M_SOURCE_TERMS
        add_diagnostic_variable!(;
            short_name = "$(prefix)_$(field)",
            long_name = "1M Microphysics$(label) Substep-Averaged Rate: $(description)",
            units = "kg kg^-1 s^-1",
            comments = "Substep-averaged rate of source term $(field) from " *
                       "bulk_microphysics_tendencies(LinearizedAverageVerbose()) " *
                       "over dt_physics_substep. Evaluated at $(location).",
            compute = let F = Val(field), f = compute_fn
                (state, cache, time) -> f(state, cache, time, F)
            end,
        )
    end
end

for (prefix, label, location, compute_fn) in (
    (
        "mp1m",
        "",
        "grid-mean state (or area-weighted EDMF sum)",
        compute_mp1m_species_tendency,
    ),
    (
        "mp1mup",
        " Updraft",
        "updraft state (first subdomain)",
        compute_mp1m_species_tendency_updraft,
    ),
    (
        "mp1men",
        " Environment",
        "environment state",
        compute_mp1m_species_tendency_env,
    ),
)
    for (field, description) in MP1M_SPECIES_TENDENCIES
        add_diagnostic_variable!(;
            short_name = "$(prefix)_$(field)",
            long_name = "1M Microphysics$(label): $(description)",
            units = "kg kg^-1 s^-1",
            comments = "Substep-averaged net species tendency $(field) from " *
                       "bulk_microphysics_tendencies(LinearizedAverage()) over " *
                       "dt_physics_substep at $(location).",
            compute = let F = Val(field), f = compute_fn
                (state, cache, time) -> f(state, cache, time, F)
            end,
        )
    end
end

# ---------------------------------------------------------------------------
# Column unrepaired water deficit (2d)
# ---------------------------------------------------------------------------
compute_uwdef(state, cache, time) =
    compute_uwdef(state, cache, time, cache.atmos.microphysics_model)
compute_uwdef(_, _, _, model) = error_diagnostic_variable("uwdef", model)
compute_uwdef(_, cache, _, ::MoistMicrophysics) =
    cache.precomputed.col_unrepaired_water_deficit

add_diagnostic_variable!(;
    short_name = "uwdef",
    long_name = "Column Unrepaired Water Deficit",
    units = "kg m^-2",
    comments = "Column-integrated water deficit left unrepaired after the " *
               "two-stage conservative column water repair (vapor and " *
               "condensate donors). Zero whenever column water is sufficient " *
               "to restore non-negative vapor, or when `column_water_repair` " *
               "is disabled.",
    compute = compute_uwdef,
)

# ---------------------------------------------------------------------------
# Environment detrained-condensate non-equilibrium fraction (3d)
# ---------------------------------------------------------------------------
"""
    compute_fneq(state, cache, time)

Return a lazy 3D field of `f_neq = env_detrained_condensate_fraction(q_lcl⁰, q_icl⁰, σ_S, λ_eq) ∈ [0, 1]`,
measuring the fraction of environment cloud condensate above the SGS-quadrature
equilibrium expectation (`f_neq ≈ 0` in equilibrium stratiform decks; `f_neq ≈ 1`
in subsaturated convective detrainment layers). Default-off (`0-ULP` when
unrequested); requires 1M microphysics with `PrognosticEDMFX` and cached SGS
quadrature moments (`ᶜsgs_moments`).
"""
compute_fneq(state, cache, time) = compute_fneq(
    state,
    cache,
    time,
    cache.atmos.microphysics_model,
    cache.atmos.turbconv_model,
)
compute_fneq(_, _, _, mp_model, tc_model) =
    error_diagnostic_variable("fneq", (mp_model, tc_model))
function compute_fneq(
    state,
    cache,
    _,
    ::NonEquilibriumMicrophysics1M,
    ::PrognosticEDMFX,
)
    hasproperty(cache.precomputed, :ᶜsgs_moments) || error_diagnostic_variable(
        "fneq",
        (cache.atmos.microphysics_model, cache.atmos.turbconv_model),
    )
    ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), state, cache)
    ᶜq_icl⁰ = ᶜspecific_env_value(@name(q_icl), state, cache)
    (; ᶜsgs_moments) = cache.precomputed
    ᶜσ_S = ᶜsgs_moments.sigma_S
    ᶜλ_eq = ᶜsgs_moments.λ_eq
    return @. lazy(
        env_detrained_condensate_fraction(ᶜq_lcl⁰, ᶜq_icl⁰, ᶜσ_S, ᶜλ_eq),
    )
end

add_diagnostic_variable!(;
    short_name = "fneq",
    long_name = "Environment Detrained Condensate Fraction",
    units = "1",
    comments = "Fraction f_neq = clamp((q_c - q_c_eq) / q_c, 0, 1) of " *
               "environment cloud condensate (q_lcl^0 + q_icl^0) in excess of " *
               "the SGS-quadrature equilibrium condensate expectation.",
    compute = compute_fneq,
)

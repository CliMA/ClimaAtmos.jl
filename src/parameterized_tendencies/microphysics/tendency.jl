# ============================================================================
# Unified Microphysics Tendencies
# ============================================================================
#
# Single entry point for all microphysics tendency calculations.  All expensive
# computations (SGS quadrature, BMT calls, limiters) are performed in
# `set_microphysics_tendency_cache!` and stored in `p.precomputed`.  The
# functions here apply those cached tendencies with the appropriate density
# and EDMF area weighting.
#
# Dispatch matrix (microphysics_model × turbconv_model):
#
#   Model        | Nothing | PrognosticEDMFX
#   -------------|---------|----------------
#   DryModel     | no-op   | no-op (fallback)
#   0M           | ✓       | ✓
#   1M           | ✓       | ✓
#   2M           | ✓       | ✓
#   2MP3         | ✓       | —
#
# For 1M/2M in EDMF modes, separate source terms for the environment (⁰ suffix)
# and each updraft (ʲs suffix) are area-weighted and accumulated.

import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

"""
    microphysics_tendency!(Yₜ, Y, p, t, microphysics_model, turbconv_model)

Apply cached microphysics tendencies to the grid-mean (and EDMF subdomain) state.

All expensive work (SGS quadrature, CloudMicrophysics process rates, limiters) is
done in `set_microphysics_tendency_cache!`; this function only applies the cached
specific tendencies with the appropriate density and EDMF area weighting. The cached
tendencies are assumed to be already limited and are positive when representing a
source of the corresponding tracer.

Dispatches on `(microphysics_model, turbconv_model)`:

  - `DryModel`: no-op.
  - `EquilibriumMicrophysics0M`: precipitation removal; sinks of `ρq_tot`, `ρ`,
    and `ρe_tot`, plus (when on) the grid-mean source from below-cloud
    evaporation of the precipitation flux (`precipitation_evaporation_tendency!`).
  - `NonEquilibriumMicrophysics1M`: sources for `ρq_lcl`, `ρq_icl`, `ρq_rai`, `ρq_sno`.
  - `NonEquilibriumMicrophysics2M`: sources for `ρq_lcl`, `ρn_lcl`, `ρq_rai`,
    `ρn_rai`, and `ρq_icl`.
  - `NonEquilibriumMicrophysics2MP3` (non-EDMF only): 2M sources plus P3 collision
    sources.

Without EDMF, the cached grid-mean tendency `p.precomputed.ᶜmp_tendency` (which
may already include SGS fluctuations via quadrature) is weighted by `Y.c.ρ`. With
`PrognosticEDMFX`, the grid-mean tendency is the area-weighted sum of the
environment (`ᶜmp_tendency⁰`, weighted by `ρa⁰`) and updraft (`ᶜmp_tendencyʲs`,
weighted by `ρaʲ`) contributions, and each updraft's own prognostic variables are
also updated with its unweighted specific tendencies.

Cache fields read: `p.precomputed.ᶜmp_tendency` (non-EDMF), `ᶜmp_tendency⁰`,
`ᶜmp_tendencyʲs`, `ᶜTʲs` (PrognosticEDMFX), `ᶜScoll` (2M+P3).

Returns `nothing`; mutates `Yₜ` in place. See `docs/src/microphysics.md` for the
scheme formulations.
"""
microphysics_tendency!(Yₜ, Y, p, t, ::DryModel, _) = nothing

#####
##### 0-Moment Microphysics
#####

"""
    microphysics_tendency!(Yₜ, Y, p, t, ::EquilibriumMicrophysics0M, _)

Apply the 0-moment precipitation-removal tendency to the grid mean.

The cached `dq_tot_dt` (a sink, ≤ 0 after limiting) removes water from `ρq_tot`
together with a matching sink of total air mass `ρ`. The energy sink of `ρe_tot`
is the water mass sink times the cached `e_tot_hlpr`, the specific energy of the
precipitating condensate (see `e_tot_0M_precipitation_sources_helper`).
"""
function microphysics_tendency!(Yₜ, Y, p, t,
    ::EquilibriumMicrophysics0M, _,
)
    (; ᶜmp_tendency) = p.precomputed
    ρ_dq_tot_dt = @. lazy(Y.c.ρ * ᶜmp_tendency.dq_tot_dt)

    @. Yₜ.c.ρq_tot += ρ_dq_tot_dt
    @. Yₜ.c.ρ += ρ_dq_tot_dt
    @. Yₜ.c.ρe_tot += ρ_dq_tot_dt * ᶜmp_tendency.e_tot_hlpr
    precipitation_evaporation_tendency!(Yₜ, p)
    return nothing
end

"""
    microphysics_tendency!(Yₜ, Y, p, t, ::EquilibriumMicrophysics0M, ::PrognosticEDMFX)

Apply 0-moment precipitation removal for PrognosticEDMFX.

The environment tendency `ᶜmp_tendency⁰` (weighted by `ρa⁰`) and each updraft
tendency `ᶜmp_tendencyʲs` (weighted by `ρaʲ`) accumulate into the grid-mean
`ρq_tot`, `ρ`, and `ρe_tot` sinks. Each updraft's prognostic state is also
updated: `ρaʲ` loses the removed mass, `qₜʲ` receives the `(1 - qₜʲ)` conversion
from the mass-removal rate to a specific-humidity tendency, and `mseʲ` receives
`dq_tot_dt (e_tot_hlpr - mseʲ)`. The removed condensate carries `e_tot_hlpr`,
its enthalpy plus `Φ`, so the updraft loses the static energy that the grid mean
loses, and `Tʲ` is unchanged when the condensate leaves at `Tʲ`. Under implicit microphysics tendencies, `sgs_ρa_implicit_tendency!` removes
the mass at the rate `dq_tot_dt` through the `r_mass` term.
"""
function microphysics_tendency!(Yₜ, Y, p, t,
    ::EquilibriumMicrophysics0M, turbconv_model::PrognosticEDMFX,
)
    (; ᶜmp_tendencyʲs, ᶜmp_tendency⁰) = p.precomputed

    DataLayouts.foreach_point(
        Yₜ.c, Y.c, ᶜmp_tendency⁰, ᶜmp_tendencyʲs,
    ) do Yₜc, Yc, ᶜmp_tendency⁰, ᶜmp_tendencyʲs
        # Environment contribution to grid mean tendency
        ρ_dq_tot_dt⁰ = @. ᶜmp_tendency⁰.dq_tot_dt * ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
        @. Yₜc.ρq_tot += ρ_dq_tot_dt⁰
        @. Yₜc.ρ += ρ_dq_tot_dt⁰
        @. Yₜc.ρe_tot += ρ_dq_tot_dt⁰ * ᶜmp_tendency⁰.e_tot_hlpr
        # Updraft contribution to...
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            # ... grid mean tendency ...
            @. Yₜc.ρq_tot += Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_tot_dt
            @. Yₜc.ρ += Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_tot_dt
            @. Yₜc.ρe_tot +=
                Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_tot_dt *
                ᶜmp_tendencyʲs.:($$j).e_tot_hlpr
            # ... and updraft tendency
            @. Yₜc.sgsʲs.:($$j).ρa += Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_tot_dt
            @. Yₜc.sgsʲs.:($$j).q_tot +=
                ᶜmp_tendencyʲs.:($$j).dq_tot_dt *
                (1 - Yc.sgsʲs.:($$j).q_tot)
            @. Yₜc.sgsʲs.:($$j).mse +=
                ᶜmp_tendencyʲs.:($$j).dq_tot_dt * (
                    ᶜmp_tendencyʲs.:($$j).e_tot_hlpr - Yc.sgsʲs.:($$j).mse
                )
        end
    end
    # Below-cloud evaporation: grid mean only, so the environment receives it.
    precipitation_evaporation_tendency!(Yₜ, p)
    return nothing
end

"""
    precipitation_evaporation_tendency!(Yₜ, p)

Add the cached below-cloud evaporation and sublimation of the 0-moment
precipitation flux, `p.precomputed.ᶜprecip_evap` (see
`set_precipitation_evaporation_cache!`), rescaled per column by
`precip_evap_scale_rai` and `precip_evap_scale_sno` (see
`set_precipitation_surface_fluxes!`), to the grid-mean `ρq_tot`, `ρ` and
`ρe_tot`. With `PrognosticEDMFX` the updraft prognostics are not touched, so
the water and the evaporative cooling go to the environment. A no-op when
evaporation is off (`evaporation` parameters are `nothing`).
"""
function precipitation_evaporation_tendency!(Yₜ, p)
    isnothing(CAP.microphysics_0m_params(p.params).evaporation) &&
        return nothing
    (; ᶜprecip_evap, precip_evap_scale_rai, precip_evap_scale_sno) =
        p.precomputed
    ᶜρ_evap = @. lazy(
        precip_evap_scale_rai * ᶜprecip_evap.ρ_evap_rai +
        precip_evap_scale_sno * ᶜprecip_evap.ρ_evap_sno,
    )
    @. Yₜ.c.ρq_tot += ᶜρ_evap
    @. Yₜ.c.ρ += ᶜρ_evap
    @. Yₜ.c.ρe_tot +=
        precip_evap_scale_rai * ᶜprecip_evap.ρe_evap_rai +
        precip_evap_scale_sno * ᶜprecip_evap.ρe_evap_sno
    return nothing
end

#####
##### 1-Moment Microphysics
#####

"""
    microphysics_tendency!(Yₜ, Y, p, t, ::NonEquilibriumMicrophysics1M, _)
    microphysics_tendency!(Yₜ, Y, p, t, ::NonEquilibriumMicrophysics1M, ::PrognosticEDMFX)

Apply 1-moment tendencies to the four condensate/precipitation mass tracers
`ρq_lcl`, `ρq_icl`, `ρq_rai`, `ρq_sno`.

The 1M process rates exchange water between vapor, cloud condensate, and
precipitation within the total; no direct sources are applied to `ρq_tot`, `ρ`,
or `ρe_tot` here. With PrognosticEDMFX, the environment contribution (weighted by
`ρa⁰`) and updraft contributions (weighted by `ρaʲ`) accumulate into the
grid-mean tracers, and each updraft's prognostic `q_lclʲ`, `q_iclʲ`, `q_raiʲ`,
`q_snoʲ` receive the unweighted specific tendencies.
"""
function microphysics_tendency!(Yₜ, Y, p, t,
    ::NonEquilibriumMicrophysics1M, _,
)
    (; ᶜmp_tendency, ᶜmp_tendency_implicit) = p.precomputed
    @. Yₜ.c.ρq_lcl += Y.c.ρ * (ᶜmp_tendency.dq_lcl_dt + ᶜmp_tendency_implicit.dq_lcl_dt)
    @. Yₜ.c.ρq_icl += Y.c.ρ * (ᶜmp_tendency.dq_icl_dt + ᶜmp_tendency_implicit.dq_icl_dt)
    @. Yₜ.c.ρq_rai += Y.c.ρ * (ᶜmp_tendency.dq_rai_dt + ᶜmp_tendency_implicit.dq_rai_dt)
    @. Yₜ.c.ρq_sno += Y.c.ρ * (ᶜmp_tendency.dq_sno_dt + ᶜmp_tendency_implicit.dq_sno_dt)
    return nothing
end

function microphysics_tendency!(
    Yₜ,
    Y,
    p,
    t,
    microphysics_model::NonEquilibriumMicrophysics1M,
    turbconv_model::PrognosticEDMFX,
)
    mp_fields = microphysics_column_fields(p, microphysics_model, turbconv_model)
    DataLayouts.foreach_column(Yₜ.c, Y.c, mp_fields) do Yₜc, Yc, mp_fields
        add_microphysics_column_tendencies!(Yₜc, Yc, mp_fields, turbconv_model)
    end
    return nothing
end

"""
    microphysics_column_fields(p, microphysics_model, turbconv_model)

The cached tendencies that `add_microphysics_column_tendencies!` applies in the column loop
of `implicit_vertical_transport_tendency!`. For `NonEquilibriumMicrophysics1M` with
`PrognosticEDMFX`, `implicit_tendency!` fuses `microphysics_tendency!` into that loop. For
the other models, this is `()`.
"""
microphysics_column_fields(p, _, _) = ()
microphysics_column_fields(p, ::NonEquilibriumMicrophysics1M, ::PrognosticEDMFX) = (
    p.precomputed.ᶜmp_tendency⁰,
    p.precomputed.ᶜmp_tendencyʲs,
    p.precomputed.ᶜmp_tendency_implicit⁰,
    p.precomputed.ᶜmp_tendency_implicitʲs,
)

"""
    add_microphysics_column_tendencies!(Yₜc, Yc, mp_fields, turbconv_model)

Apply the 1M tendencies of `microphysics_tendency!` with `PrognosticEDMFX` to one
column `Yₜc` of a fused loop, with the fields of `microphysics_column_fields`.
"""
@inline function add_microphysics_column_tendencies!(
    Yₜc,
    Yc,
    (ᶜmp_tendency⁰, ᶜmp_tendencyʲs, ᶜmp_tendency_implicit⁰, ᶜmp_tendency_implicitʲs),
    turbconv_model::PrognosticEDMFX,
)
    ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
    sgs_args = (ᶜρa⁰, ᶜmp_tendency⁰, Yc.sgsʲs, ᶜmp_tendencyʲs)
    sgs_args_imp =
        (ᶜρa⁰, ᶜmp_tendency_implicit⁰, Yc.sgsʲs, ᶜmp_tendency_implicitʲs)
    # Bulk CM BMT accumulation (all 1M species).
    @. Yₜc.ρq_lcl = add_sgs_tendencies(Yₜc.ρq_lcl, sgs_args..., @name(dq_lcl_dt))
    @. Yₜc.ρq_icl = add_sgs_tendencies(Yₜc.ρq_icl, sgs_args..., @name(dq_icl_dt))
    @. Yₜc.ρq_rai = add_sgs_tendencies(Yₜc.ρq_rai, sgs_args..., @name(dq_rai_dt))
    @. Yₜc.ρq_sno = add_sgs_tendencies(Yₜc.ρq_sno, sgs_args..., @name(dq_sno_dt))
    # Implicit cond/evap/subl accumulation (q_lcl, q_icl, q_rai, q_sno).
    @. Yₜc.ρq_lcl =
        add_sgs_tendencies(Yₜc.ρq_lcl, sgs_args_imp..., @name(dq_lcl_dt))
    @. Yₜc.ρq_icl =
        add_sgs_tendencies(Yₜc.ρq_icl, sgs_args_imp..., @name(dq_icl_dt))
    @. Yₜc.ρq_rai =
        add_sgs_tendencies(Yₜc.ρq_rai, sgs_args_imp..., @name(dq_rai_dt))
    @. Yₜc.ρq_sno =
        add_sgs_tendencies(Yₜc.ρq_sno, sgs_args_imp..., @name(dq_sno_dt))

    for j in StaticOneTo(n_mass_flux_subdomains(turbconv_model))
        ᶜmpʲ = ᶜmp_tendencyʲs.:($j)
        ᶜmp_impʲ = ᶜmp_tendency_implicitʲs.:($j)
        ᶜsgsʲₜ = Yₜc.sgsʲs.:($j)
        @. ᶜsgsʲₜ.q_lcl += ᶜmpʲ.dq_lcl_dt + ᶜmp_impʲ.dq_lcl_dt
        @. ᶜsgsʲₜ.q_icl += ᶜmpʲ.dq_icl_dt + ᶜmp_impʲ.dq_icl_dt
        @. ᶜsgsʲₜ.q_rai += ᶜmpʲ.dq_rai_dt + ᶜmp_impʲ.dq_rai_dt
        @. ᶜsgsʲₜ.q_sno += ᶜmpʲ.dq_sno_dt + ᶜmp_impʲ.dq_sno_dt
    end
    return nothing
end

# `ρχₜ + ρa⁰ dχ⁰ + Σⱼ ρaʲ dχʲ`, added in this order, where `dχ` is the tendency
# `name` of the environment (`mp⁰`) or of a draft (`mpʲs`).
@inline add_sgs_tendencies(ρχₜ, ρa⁰, mp⁰, sgsʲs, mpʲs, name) = unrolled_reduce(
    StaticOneTo(length(sgsʲs)),
    ρχₜ + ρa⁰ * MatrixFields.get_field(mp⁰, name),
) do total, j
    total + sgsʲs[j].ρa * MatrixFields.get_field(mpʲs[j], name)
end

#####
##### 2-Moment Microphysics
#####

"""
    microphysics_tendency!(Yₜ, Y, p, t, ::NonEquilibriumMicrophysics2M, _)
    microphysics_tendency!(Yₜ, Y, p, t, ::NonEquilibriumMicrophysics2M, ::PrognosticEDMFX)

Apply 2-moment warm-rain tendencies: mass and number sources for cloud liquid
(`ρq_lcl`, `ρn_lcl`) and rain (`ρq_rai`, `ρn_rai`), plus the ice mass source
`ρq_icl` from `dq_ice_dt`.

The number tendencies `dn_*_dt` are specific (per unit air mass), so they are
density-weighted like the mass tendencies. With warm-rain-only 2M parameters
`dq_ice_dt` is identically zero (SB2006 has no ice processes); it is nonzero only
when the 2M parameter set includes an ice (P3) scheme. There are no snow sources.
With PrognosticEDMFX, environment and updraft contributions are area-weighted
into the grid mean as for the 1M scheme, and each updraft's prognostic `q_lclʲ`,
`n_lclʲ`, `q_raiʲ`, `n_raiʲ`, `q_iclʲ` receive the unweighted specific tendencies.
"""
function microphysics_tendency!(Yₜ, Y, p, t,
    ::NonEquilibriumMicrophysics2M, _,
)
    (; ᶜmp_tendency) = p.precomputed
    @. Yₜ.c.ρq_lcl += Y.c.ρ * ᶜmp_tendency.dq_lcl_dt
    @. Yₜ.c.ρn_lcl += Y.c.ρ * ᶜmp_tendency.dn_lcl_dt
    @. Yₜ.c.ρq_rai += Y.c.ρ * ᶜmp_tendency.dq_rai_dt
    @. Yₜ.c.ρn_rai += Y.c.ρ * ᶜmp_tendency.dn_rai_dt
    @. Yₜ.c.ρq_icl += Y.c.ρ * ᶜmp_tendency.dq_ice_dt
    return nothing
end

function microphysics_tendency!(Yₜ, Y, p, t,
    ::NonEquilibriumMicrophysics2M, turbconv_model::PrognosticEDMFX,
)
    (; ᶜmp_tendencyʲs, ᶜmp_tendency⁰) = p.precomputed

    DataLayouts.foreach_point(
        Yₜ.c, Y.c, ᶜmp_tendency⁰, ᶜmp_tendencyʲs,
    ) do Yₜc, Yc, ᶜmp_tendency⁰, ᶜmp_tendencyʲs
        # Contribution to grid mean tendency from environment
        ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
        @. Yₜc.ρq_lcl += ᶜρa⁰ * ᶜmp_tendency⁰.dq_lcl_dt
        @. Yₜc.ρn_lcl += ᶜρa⁰ * ᶜmp_tendency⁰.dn_lcl_dt
        @. Yₜc.ρq_rai += ᶜρa⁰ * ᶜmp_tendency⁰.dq_rai_dt
        @. Yₜc.ρn_rai += ᶜρa⁰ * ᶜmp_tendency⁰.dn_rai_dt
        @. Yₜc.ρq_icl += ᶜρa⁰ * ᶜmp_tendency⁰.dq_ice_dt
        # Contribution from updraft microphysics to grid mean and updraft tendency
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. Yₜc.ρq_lcl += Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_lcl_dt
            @. Yₜc.ρn_lcl += Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dn_lcl_dt
            @. Yₜc.ρq_rai += Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_rai_dt
            @. Yₜc.ρn_rai += Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dn_rai_dt
            @. Yₜc.ρq_icl += Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_ice_dt

            @. Yₜc.sgsʲs.:($$j).q_lcl += ᶜmp_tendencyʲs.:($$j).dq_lcl_dt
            @. Yₜc.sgsʲs.:($$j).n_lcl += ᶜmp_tendencyʲs.:($$j).dn_lcl_dt
            @. Yₜc.sgsʲs.:($$j).q_rai += ᶜmp_tendencyʲs.:($$j).dq_rai_dt
            @. Yₜc.sgsʲs.:($$j).n_rai += ᶜmp_tendencyʲs.:($$j).dn_rai_dt
            @. Yₜc.sgsʲs.:($$j).q_icl += ᶜmp_tendencyʲs.:($$j).dq_ice_dt
        end
    end
end

"""
    microphysics_tendency!(Yₜ, Y, p, t, ::NonEquilibriumMicrophysics2MP3, ::Nothing)

Apply 2M warm-rain tendencies, then add the P3 (cold-phase) collision sources.

First delegates to the `NonEquilibriumMicrophysics2M` method, then adds the
cached P3 collision rates `p.precomputed.ᶜScoll` to `ρq_lcl`, `ρq_rai`, `ρn_lcl`,
`ρn_rai`, `ρq_rim`, `ρq_icl`, and `ρb_rim`. The specific rates `∂ₜq_c` and
`∂ₜq_r` are density-weighted; the remaining `ᶜScoll` rates are volumetric and
added directly. Not available with EDMF.
"""
function microphysics_tendency!(Yₜ, Y, p, t,
    ::NonEquilibriumMicrophysics2MP3, ::Nothing,
)
    (; ᶜScoll) = p.precomputed

    # 2 moment scheme (warm)
    microphysics_tendency!(Yₜ, Y, p, t, NonEquilibriumMicrophysics2M(), nothing)

    # P3 scheme (cold) - collisions
    @. Yₜ.c.ρq_lcl += Y.c.ρ * ᶜScoll.∂ₜq_c
    @. Yₜ.c.ρq_rai += Y.c.ρ * ᶜScoll.∂ₜq_r
    @. Yₜ.c.ρn_lcl += ᶜScoll.∂ₜN_c
    @. Yₜ.c.ρn_rai += ᶜScoll.∂ₜN_r
    @. Yₜ.c.ρq_rim += ᶜScoll.∂ₜL_rim
    @. Yₜ.c.ρq_icl += ᶜScoll.∂ₜL_ice
    @. Yₜ.c.ρb_rim += ᶜScoll.∂ₜB_rim
    return nothing
end

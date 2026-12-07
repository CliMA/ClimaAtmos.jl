# ----------------------------------------------------------------------------
# Per-cell helpers shared by the grid-mean and EDMFX 0-moment sweeps
# ----------------------------------------------------------------------------

# Weighted accumulation of a step-mean diagnostic over the substeps of a step.
@inline _acc_0m_diag(old, new, w, reset) = ifelse(reset, w * new, old + w * new)

# SGS moments `(T′T′, q′q′, corr_Tq)` of level `k` for the quadrature form of
# the removal; empty where the sweep has no SGS quadrature.
@inline _sgs_moments_0m(::Tuple{}, k) = ()
@inline _sgs_moments_0m(sgs_col, k) = @inbounds (
    Fields.field_values(sgs_col.ᶜT′T′)[k],
    Fields.field_values(sgs_col.ᶜq′q′)[k],
    Fields.field_values(sgs_col.ᶜcorr_Tq)[k],
)

"""
    _removal_0m(sgs_quad, cm0, tps, ρ, T, q_tot, q_liq, q_ice, moments, Φ, dt)

Step-mean 0-moment precipitation removal of one cell or one EDMFX subdomain:
the total water tendency `dq_tot_dt ≤ 0` [kg/kg/s] and the specific energy
`e_tot_hlpr` [J/kg] of the removed condensate.

The condensate above the threshold decays at the rate `1 / τ_precip`, so a
step removes the fraction `1 - exp(-dt / τ_precip)` of the excess, which is at
most the excess for every `dt`. That decay is the forward step of the removal
rate over the time `dt φ₁(-dt / τ_precip) = τ_precip (1 - exp(-dt / τ_precip))`,
so `microphysics_tendencies_0m` is evaluated with that time, and its limiter
bounds the removal of the step by a third of `q_tot`.

With the SGS `moments` of `_sgs_moments_0m`, the removal is the quadrature
mean over the SGS distribution `sgs_quad`; with empty `moments`, it is the
removal of the condensate `q_liq + q_ice`.
"""
@inline function _removal_0m(
    sgs_quad,
    cm0,
    tps,
    ρ,
    T,
    q_tot,
    q_liq,
    q_ice,
    moments,
    Φ,
    dt,
)
    φ₁ = EI.phi1_neg(dt / cm0.precip.τ_precip)
    mp = _removal_rate_0m(
        sgs_quad, cm0, tps, ρ, T, q_tot, q_liq, q_ice, moments, Φ, φ₁ * dt,
    )
    return (; dq_tot_dt = φ₁ * mp.dq_tot_dt, mp.e_tot_hlpr)
end

@inline _removal_rate_0m(
    sgs_quad, cm0, tps, ρ, T, q_tot, q_liq, q_ice, ::Tuple{}, Φ, dt,
) = microphysics_tendencies_0m(cm0, tps, ρ, T, q_tot, q_liq, q_ice, Φ, dt)
@inline _removal_rate_0m(
    sgs_quad, cm0, tps, ρ, T, q_tot, q_liq, q_ice, moments::NTuple{3}, Φ, dt,
) = microphysics_tendencies_0m(
    sgs_quad, cm0, tps, ρ, T, q_tot, moments..., Φ, dt,
)

"""
    _precip_production_0m(ρ_dq_tot_dt, e_tot_hlpr, is_warm)

Rain and snow production of a removal `ρ_dq_tot_dt ≤ 0` [kg m⁻³ s⁻¹] with the
specific energy `e_tot_hlpr`: the `SVector` `(S_r, S_s, Se_r, Se_s)` of the
rain and snow produced [kg m⁻³ s⁻¹] and the energy removed from the air with
them [W m⁻³]. The removal falls as rain where `is_warm` and as snow otherwise.
"""
@inline function _precip_production_0m(ρ_dq_tot_dt, e_tot_hlpr, is_warm)
    FT = typeof(ρ_dq_tot_dt)
    S = -ρ_dq_tot_dt
    Se = S * e_tot_hlpr
    o = zero(FT)
    return SA.SVector{4, FT}(
        ifelse(is_warm, S, o),
        ifelse(is_warm, o, S),
        ifelse(is_warm, Se, o),
        ifelse(is_warm, o, Se),
    )
end

"""
    _evaporation_0m!(evaporation, col, k, sw, tps, flux, S, w_vol, air)

Below-cloud evaporation of the precipitation flux in cell `k`. `flux` is the
state `(F_r, F_s, G_r, G_s)` of `precipitation_evaporation_step` entering from
above, `S` the production of `_precip_production_0m`, `w_vol` the layer depth
of the column integral, and `air = (ρ_env, ρa_env, T, p_over_ps, q_vap)` the
air into which the precipitation evaporates.

Returns the flux leaving the cell and the `SVector` `(ρE_r, ρE_s, ρe)` of the
evaporation rates of rain and snow [kg m⁻³ s⁻¹] and their energy [W m⁻³], and
accumulates the two rates into the diagnostics of `col` with the weights of
the sweep `sw`. Without evaporation parameters (`evaporation` is `nothing`),
the flux and the diagnostics are unchanged and the rates are zero.
"""
@inline _evaporation_0m!(::Nothing, col, k, sw, tps, flux, S, w_vol, air) =
    (flux, zero(SA.SVector{3, typeof(w_vol)}))
@inline function _evaporation_0m!(
    evaporation,
    col,
    k,
    sw,
    tps,
    flux,
    S,
    w_vol,
    air,
)
    out = precipitation_evaporation_step(
        evaporation,
        tps,
        sw.dt,
        flux,
        (S[1], S[2], S[3], S[4], w_vol, air...),
    )
    ρE_r = out[5]
    ρE_s = out[6]
    @inbounds begin
        col.er_fv[k] =
            _acc_0m_diag(col.er_fv[k], ρE_r, sw.diag_w, sw.diag_reset)
        col.es_fv[k] =
            _acc_0m_diag(col.es_fv[k], ρE_s, sw.diag_w, sw.diag_reset)
    end
    return (
        (out[1], out[2], out[3], out[4]),
        SA.SVector(ρE_r, ρE_s, out[7] + out[8]),
    )
end

"""
    _update_cell_0m!(col, k, sw, S, E, w_vol)

Apply the production `S` of `_precip_production_0m` and the evaporation `E` of
`_evaporation_0m!` to the grid-mean density, total water, and total energy of
cell `k` over `sw.dt`, and accumulate the net water and energy tendencies into
the diagnostics of `col`. The evaporated water returns to the vapor with the
energy `E[3]`.

Returns the contributions of the cell to the column sums, the `SVector` of the
surface rain, snow, and energy fluxes and of the column-integrated rain and
snow evaporation.
"""
@inline function _update_cell_0m!(col, k, sw, S, E, w_vol)
    ρ_dq_rai = E[1] - S[1]
    ρ_dq_sno = E[2] - S[2]
    ρ_dq_net = ρ_dq_rai + ρ_dq_sno
    ρ_de_net = E[3] - (S[3] + S[4])
    Δρ = ρ_dq_net * sw.dt
    @inbounds begin
        col.dq_fv[k] =
            _acc_0m_diag(col.dq_fv[k], ρ_dq_net, sw.diag_w, sw.diag_reset)
        col.de_fv[k] =
            _acc_0m_diag(col.de_fv[k], ρ_de_net, sw.diag_w, sw.diag_reset)
        col.ρ_fv[k] += Δρ
        col.ρqt_fv[k] += Δρ
        col.ρe_fv[k] += ρ_de_net * sw.dt
    end
    return SA.SVector(ρ_dq_rai, ρ_dq_sno, ρ_de_net, E[1], E[2]) * w_vol
end

# Field values of the grid-mean state and of the step-mean diagnostics that
# `_evaporation_0m!` and `_update_cell_0m!` write.
@inline _column_values_0m(Yc_col, evap_col) = (;
    ρ_fv = Fields.field_values(Yc_col.ρ),
    ρe_fv = Fields.field_values(Yc_col.ρe_tot),
    ρqt_fv = Fields.field_values(Yc_col.ρq_tot),
    er_fv = Fields.field_values(evap_col.ρ_evap_rai),
    es_fv = Fields.field_values(evap_col.ρ_evap_sno),
    dq_fv = Fields.field_values(evap_col.ᶜρ_dq_tot_dt),
    de_fv = Fields.field_values(evap_col.ᶜρ_de_tot_dt),
)

# Surface fluxes and column-integrated evaporation from the column sums `acc`
# of `_update_cell_0m!`. The evaporation integrals are step-mean diagnostics,
# written where the sweep evaporates precipitation.
@inline function _write_surface_0m!(sfc_col, acc, sw, evaporation)
    @inbounds begin
        Fields.field_values(sfc_col.rain)[] = acc[1]
        Fields.field_values(sfc_col.snow)[] = acc[2]
        Fields.field_values(sfc_col.energy)[] = acc[3]
        if !(evaporation isa Nothing)
            evr = Fields.field_values(sfc_col.evap_rai)
            evs = Fields.field_values(sfc_col.evap_sno)
            evr[] = _acc_0m_diag(evr[], acc[4], sw.diag_w, sw.diag_reset)
            evs[] = _acc_0m_diag(evs[], acc[5], sw.diag_w, sw.diag_reset)
        end
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Grid-mean sweep
# ----------------------------------------------------------------------------

"""
    Coupled0MGridMeanSweep{CM0P, TPS, SGQ, FT} <: ColumnSweep

Column functor of the 0-moment precipitation removal of the grid mean.

    sw(Yc_col, geom_col, u_col, sgs_col, sfc_col, evap_col)

removes precipitation over `sw.dt` in one column, scanning it top-down. Each
cell removes its condensate excess (`_removal_0m`, with the temperature and
condensate of the saturation adjustment of the cell), which joins the rain
flux at `T ≥ T_freeze` and the snow flux otherwise. With evaporation
parameters in `cm0`, the cell then takes up the evaporation of the flux
entering from above (`_evaporation_0m!` against the grid-mean state); the
evaporated water returns to the vapor with the flux-mean specific energy of
its phase.

The surface rain, snow, and energy fluxes written to `sfc_col` are the column
integrals of the cell sinks less the evaporation, so total water and total
energy are conserved with the surface fluxes. The evaporation rates, the net
water and energy tendencies (`evap_col`), and the column-integrated
evaporation (`sfc_col`) accumulate with weight `diag_w`.

# Fields

  - `cm0`: 0-moment microphysics parameters (`CMP.Microphysics0MParams`);
    below-cloud evaporation is on when `cm0.evaporation` is set.
  - `tps`: thermodynamics parameters.
  - `sgs_quad`: SGS quadrature of the removal; `sgs_col` holds the SGS moments
    when it samples (`!not_quadrature(sgs_quad)`) and is empty otherwise.
  - `dt`: step [s].
  - `diag_w`: weight of this step in the step-mean diagnostics.
  - `diag_reset`: whether the step-mean diagnostics restart with this step.

`cm0` and `tps` may be `Val`-wrapped (`_fold`).
"""
struct Coupled0MGridMeanSweep{CM0P, TPS, SGQ, FT} <: ColumnSweep
    cm0::CM0P
    tps::TPS
    sgs_quad::SGQ
    dt::FT
    diag_w::FT
    diag_reset::Bool
end

@inline function (sw::Coupled0MGridMeanSweep)(
    Yc_col,
    geom_col,
    u_col,
    sgs_col,
    sfc_col,
    evap_col,
)
    FT = typeof(sw.dt)
    tps = _unwrapped(sw.tps)
    cm0 = _unwrapped(sw.cm0)
    T_freeze = FT(TD.Parameters.T_freeze(tps))

    col = _column_values_0m(Yc_col, evap_col)
    lg_fv = Fields.field_values(geom_col.ᶜlg)
    flg_fv = Fields.field_values(geom_col.ᶠlg)
    dξ_fv = Fields.field_values(geom_col.ᶠ∂ξ³∂x³)
    Φ_fv = Fields.field_values(geom_col.ᶜΦ)
    u_fv = Fields.field_values(u_col)
    p_fv = Fields.field_values(evap_col.ᶜp)

    nz = Spaces.nlevels(axes(Yc_col.ρ))
    A_sfc = @inbounds flg_fv[1].J * dξ_fv[1]
    inv_A_sfc = one(FT) / max(A_sfc, floatmin(FT))
    p_sfc = @inbounds p_fv[1]

    acc = zero(SA.SVector{5, FT})
    flux = (zero(FT), zero(FT), zero(FT), zero(FT))

    @inbounds for k in nz:-1:1
        ρ = col.ρ_fv[k]
        lg_k = lg_fv[k]
        Φ_k = Φ_fv[k]
        K_air = norm_sqr(Geometry.UVWVector(u_fv[k], lg_k)) / 2
        q_tot = max(zero(FT), col.ρqt_fv[k] / ρ)
        e_int = col.ρe_fv[k] / ρ - K_air - Φ_k
        sa = TD.saturation_adjustment(tps, TD.ρe(), ρ, e_int, q_tot)

        mp = _removal_0m(
            sw.sgs_quad, cm0, tps, ρ, sa.T, q_tot, sa.q_liq, sa.q_ice,
            _sgs_moments_0m(sgs_col, k), Φ_k, sw.dt,
        )
        S = _precip_production_0m(
            ρ * mp.dq_tot_dt, mp.e_tot_hlpr, sa.T >= T_freeze,
        )

        w_vol = lg_k.J * inv_A_sfc
        q_vap = max(zero(FT), q_tot - sa.q_liq - sa.q_ice)
        air = (ρ, ρ, sa.T, p_fv[k] / p_sfc, q_vap)
        flux, E =
            _evaporation_0m!(cm0.evaporation, col, k, sw, tps, flux, S, w_vol, air)
        acc += _update_cell_0m!(col, k, sw, S, E, w_vol)
    end

    _write_surface_0m!(sfc_col, acc, sw, cm0.evaporation)
    return nothing
end

# ----------------------------------------------------------------------------
# EDMFX sweep
# ----------------------------------------------------------------------------

"""
    Coupled0MEDMFXSweep{CM0P, CM0U, TPS, SGQ, PN, FT} <: ColumnSweep

Column functor of the 0-moment precipitation removal with one prognostic
updraft.

    sw(Yc_col, geom_col, edmf_col, sgs_col, sfc_col, evap_col)

removes precipitation over `sw.dt` in one column, scanning it top-down. The
environment and the updraft each remove their condensate excess
(`_removal_0m`) from the cached subdomain states of `edmf_col`, the
environment with the `precip` parameters of `cm0` and the updraft with those
of `cm0_up`. Each subdomain's removal falls as rain or snow by its own
temperature. The updraft removal lowers the updraft area, total water, and
`mse` with the specific energy of the removed condensate; it acts where the
updraft mass exceeds `ϵ_numerics`.

With evaporation parameters in `cm0`, the precipitation flux evaporates into
the environment (`_evaporation_0m!` with the environment density, mass per
unit volume `ρa⁰`, temperature, and vapor). The evaporated water and its
energy enter the grid mean, so the updraft prognostics are unchanged and the
environment takes them up.

The surface fluxes and the step-mean diagnostics are those of
[`Coupled0MGridMeanSweep`](@ref); the column integral of the updraft removal
accumulates into `sfc_col.updraft`.

# Fields

  - `cm0`: 0-moment microphysics parameters (`CMP.Microphysics0MParams`) of
    the environment; below-cloud evaporation is on when `cm0.evaporation` is
    set.
  - `cm0_up`: 0-moment parameters of the updraft, with the `precip_updraft`
    timescale (`precipitation_timescale_updraft_ratio` times that of the
    environment).
  - `tps`: thermodynamics parameters.
  - `sgs_quad`: SGS quadrature of the environment removal; `sgs_col` holds the
    SGS moments when it samples and is empty otherwise.
  - `passive_names`: names of the passive updraft tracers, whose specific
    values are rescaled with the updraft mass.
  - `dt`: step [s].
  - `diag_w`: weight of this step in the step-mean diagnostics.
  - `diag_reset`: whether the step-mean diagnostics restart with this step.

`cm0`, `cm0_up`, and `tps` may be `Val`-wrapped (`_fold`).
"""
struct Coupled0MEDMFXSweep{CM0P, CM0U, TPS, SGQ, PN, FT} <: ColumnSweep
    cm0::CM0P
    cm0_up::CM0U
    tps::TPS
    sgs_quad::SGQ
    passive_names::PN
    dt::FT
    diag_w::FT
    diag_reset::Bool
end

@inline function (sw::Coupled0MEDMFXSweep)(
    Yc_col,
    geom_col,
    edmf_col,
    sgs_col,
    sfc_col,
    evap_col,
)
    FT = typeof(sw.dt)
    tps = _unwrapped(sw.tps)
    cm0 = _unwrapped(sw.cm0)
    cm0_up = _unwrapped(sw.cm0_up)
    T_freeze = FT(TD.Parameters.T_freeze(tps))

    col = _column_values_0m(Yc_col, evap_col)
    sgs1 = Yc_col.sgsʲs.:(1)
    ρa1_fv = Fields.field_values(sgs1.ρa)
    mse1_fv = Fields.field_values(sgs1.mse)
    qt1_fv = Fields.field_values(sgs1.q_tot)
    passive1_fvs = _passive_sgs1_fvs(sgs1, sw.passive_names)

    lg_fv = Fields.field_values(geom_col.ᶜlg)
    flg_fv = Fields.field_values(geom_col.ᶠlg)
    dξ_fv = Fields.field_values(geom_col.ᶠ∂ξ³∂x³)
    Φ_fv = Fields.field_values(geom_col.ᶜΦ)

    ρ1_fv = Fields.field_values(edmf_col.ᶜρ¹)
    T1_fv = Fields.field_values(edmf_col.ᶜT¹)
    # The environment state comes from `specific_env_value` in
    # `set_prognostic_edmf_precomputed_quantities_environment!`, which
    # `refresh_pre_microphysics_thermo!` runs before the sweep.
    T0_fv = Fields.field_values(edmf_col.ᶜT⁰)
    p_fv = Fields.field_values(evap_col.ᶜp)
    qt0_fv = Fields.field_values(edmf_col.ᶜq_tot_nonneg⁰)
    ql0_fv = Fields.field_values(edmf_col.ᶜq_liq⁰)
    qi0_fv = Fields.field_values(edmf_col.ᶜq_ice⁰)

    nz = Spaces.nlevels(axes(Yc_col.ρ))
    A_sfc = @inbounds flg_fv[1].J * dξ_fv[1]
    inv_A_sfc = one(FT) / max(A_sfc, floatmin(FT))
    p_sfc = @inbounds p_fv[1]

    acc = zero(SA.SVector{5, FT})
    updraft_acc = zero(FT)
    flux = (zero(FT), zero(FT), zero(FT), zero(FT))

    @inbounds for k in nz:-1:1
        ρ = col.ρ_fv[k]
        Φ_k = Φ_fv[k]
        ρa1 = clamp(ρa1_fv[k], zero(FT), ρ * (one(FT) - FT(1e-4)))
        ρa0 = max(eps(FT), ρ - ρa1)
        has_updraft = ρa1 > ϵ_numerics(FT)

        # Updraft: the cached state of a vanishing updraft is unconstrained,
        # so its removal and the energy of the removal are zero there.
        S1 = if has_updraft
            T1 = T1_fv[k]
            qt1 = max(zero(FT), qt1_fv[k])
            # The condensate of the updraft's equilibrium state
            # (`draft_thermo_state`), whose temperature `ᶜTʲs` caches as `T1`.
            (; q_liq, q_ice) = saturation_adjustment_tuple(
                tps, TD.ph(), p_fv[k], mse1_fv[k] - Φ_k, qt1,
            )
            mp1 = _removal_0m(
                sw.sgs_quad, cm0_up, tps, max(eps(FT), ρ1_fv[k]), T1, qt1,
                q_liq, q_ice, (), Φ_k, sw.dt,
            )
            dq1_dt = mp1.dq_tot_dt
            e1 = mp1.e_tot_hlpr
            # The removal of a step is at most a third of `qt1`
            # (`_removal_0m`), so the mass factor is positive.
            Δq1 = dq1_dt * sw.dt
            fac1 = one(FT) + Δq1
            ρa1_fv[k] = ρa1 * fac1
            qt1_fv[k] = max(zero(FT), (qt1 + Δq1) / fac1)
            mse1_fv[k] = (mse1_fv[k] + Δq1 * e1) / fac1
            _rescale_passive_sgs!(passive1_fvs, k, one(FT) / fac1)
            _precip_production_0m(ρa1 * dq1_dt, e1, T1 >= T_freeze)
        else
            zero(SA.SVector{4, FT})
        end

        # Environment
        T0 = T0_fv[k]
        qt0 = qt0_fv[k]
        ρ0 = max(
            eps(FT),
            TD.air_density(tps, T0, p_fv[k], qt0, ql0_fv[k], qi0_fv[k]),
        )
        mp0 = _removal_0m(
            sw.sgs_quad, cm0, tps, ρ0, T0, qt0, ql0_fv[k], qi0_fv[k],
            _sgs_moments_0m(sgs_col, k), Φ_k, sw.dt,
        )
        S0 = _precip_production_0m(
            ρa0 * mp0.dq_tot_dt, mp0.e_tot_hlpr, T0 >= T_freeze,
        )

        S = S0 + S1
        w_vol = lg_fv[k].J * inv_A_sfc
        q_vap0 = max(zero(FT), qt0 - ql0_fv[k] - qi0_fv[k])
        air = (ρ0, ρa0, T0, p_fv[k] / p_sfc, q_vap0)
        flux, E =
            _evaporation_0m!(cm0.evaporation, col, k, sw, tps, flux, S, w_vol, air)
        acc += _update_cell_0m!(col, k, sw, S, E, w_vol)
        updraft_acc -= (S1[1] + S1[2]) * w_vol
    end

    _write_surface_0m!(sfc_col, acc, sw, cm0.evaporation)
    @inbounds begin
        upd = Fields.field_values(sfc_col.updraft)
        upd[] = _acc_0m_diag(upd[], updraft_acc, sw.diag_w, sw.diag_reset)
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

function _step_coupled_microphysics_sedimentation!(
    Y,
    p,
    dt,
    ::EquilibriumMicrophysics0M,
    turbconv_model,
    options,
)
    (; diag_weight, diag_reset) = options
    dev = ClimaComms.device(Y.c)
    tps = _fold(dev, CAP.thermodynamics_params(p.params))
    cm0_host = CAP.microphysics_0m_params(p.params)
    cm0 = _fold(dev, cm0_host)
    sgs_quad = p.atmos.sgs_quadrature

    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶠlg = Fields.local_geometry_field(Y.f)
    geom = (; ᶜlg, ᶠlg, p.core.ᶠ∂ξ³∂x³, p.core.ᶜΦ)
    sfc = (;
        rain = p.precomputed.surface_rain_flux,
        snow = p.precomputed.surface_snow_flux,
        energy = p.precomputed.col_integrated_precip_energy_tendency,
        evap_rai = p.precomputed.col_integrated_precip_evap_rai,
        evap_sno = p.precomputed.col_integrated_precip_evap_sno,
        updraft = p.precomputed.col_integrated_updraft_precip,
    )
    (; ᶜprecip_evap, ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed
    evap = (;
        p.precomputed.ᶜp,
        ᶜprecip_evap.ρ_evap_rai,
        ᶜprecip_evap.ρ_evap_sno,
        ᶜρ_dq_tot_dt,
        ᶜρ_de_tot_dt,
    )
    sgs_fields =
        not_quadrature(sgs_quad) ? () :
        (;
            p.precomputed.ᶜT′T′,
            p.precomputed.ᶜq′q′,
            p.precomputed.ᶜcorr_Tq,
        )

    if turbconv_model isa PrognosticEDMFX
        n_mass_flux_subdomains(turbconv_model) == 1 ||
            error("Coupled EDMFX microphysics sweep supports a single updraft")
        edmf = (;
            ᶜρ¹ = p.precomputed.ᶜρʲs.:(1),
            ᶜT¹ = p.precomputed.ᶜTʲs.:(1),
            p.precomputed.ᶜT⁰,
            p.precomputed.ᶜq_tot_nonneg⁰,
            p.precomputed.ᶜq_liq⁰,
            p.precomputed.ᶜq_ice⁰,
        )
        # Updraft (convective) condensate precipitates with its own timescale.
        cm0_up = _fold(
            dev,
            CMP.Microphysics0MParams(; precip = cm0_host.precip_updraft),
        )
        sw = Coupled0MEDMFXSweep(
            cm0,
            cm0_up,
            tps,
            sgs_quad,
            passive_sgs_tracer_names(Y),
            dt,
            diag_weight,
            diag_reset,
        )
        DataLayouts.foreach_column(
            sw,
            Y.c,
            geom,
            edmf,
            sgs_fields,
            sfc,
            evap;
            shmem = Val(:none),
        )
    else
        sw = Coupled0MGridMeanSweep(cm0, tps, sgs_quad, dt, diag_weight, diag_reset)
        DataLayouts.foreach_column(
            sw,
            Y.c,
            geom,
            p.precomputed.ᶜu,
            sgs_fields,
            sfc,
            evap;
            shmem = Val(:none),
        )
    end
    return nothing
end

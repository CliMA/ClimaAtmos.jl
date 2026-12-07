# ----------------------------------------------------------------------------
# Per-cell helpers shared by the grid-mean and EDMFX 2-moment sweeps
# ----------------------------------------------------------------------------

"""
    _sedimentation_step(x, S_in, D, dt)

Advance the specific mass `x` of one species in one cell over `dt` with the
sedimentation inflow `S_in ≥ 0` and the sedimentation rate `D ≥ 0` (fall speed
over layer depth). Returns `(x_new, x_out)`, where `x_out = D ∫ x dt` leaves
through the bottom face. With `z = D dt`,

    x_new = exp(-z) x + φ₁(-z) S_in dt,
    x_out = z [φ₁(-z) x + φ₂(-z) S_in dt].
"""
@inline function _sedimentation_step(x, S_in, D, dt)
    z = D * dt
    (e, φ₁, φ₂) = EI.exp_phi1_phi2_neg(z)
    Δx_in = S_in * dt
    return (e * x + φ₁ * Δx_in, z * (φ₁ * x + φ₂ * Δx_in))
end

# `BMT.coupled_step_2m` for the warm-rain masses, numbers, inflows, and decay
# rates as `BMT.WarmRain2M` states. The function is compiled once per
# constraint and parameter set and called from each cell and subdomain, which
# keeps the step out of the body of every caller.
@noinline function _coupled_step_2m(
    constraint,
    vcm2p,
    vtps,
    ρ::FT,
    T::FT,
    q_tot::FT,
    x::BMT.WarmRain2M{FT},
    S_in::BMT.WarmRain2M{FT},
    D_sed::BMT.WarmRain2M{FT},
    dt::FT,
) where {FT <: AbstractFloat}
    step = BMT.coupled_step_2m(
        constraint,
        _unwrapped(vcm2p),
        _unwrapped(vtps),
        ρ,
        T,
        q_tot,
        x,
        S_in,
        D_sed,
        dt,
    )
    return (; step.x_new, step.x_out)
end

# Whether vapor `q_tot` in a condensate-free cell is at or below liquid
# saturation (and strictly below when prescribed aerosol activation is active,
# so `TD.supersaturation < 0` and droplet activation is identically zero).
@inline function _is_subsat_liq_2m(
    tps,
    ρ::FT,
    T,
    q_tot,
    has_pap::Bool,
) where {FT}
    q_sat = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
    return has_pap ?
           (q_tot < q_sat) & (q_tot / max(q_sat, floatmin(FT)) < one(FT)) :
           (q_tot <= q_sat)
end

# Whether no process of the 2-moment step acts on a cell: all condensate masses,
# numbers, inflows, and activation rates vanish, and vapor is at or below
# liquid saturation.
@inline function _is_inert_cell_2m(
    tps,
    ρ::FT,
    T,
    q_tot,
    q,
    n,
    S_in,
    S_n_in,
    dn_act,
) where {FT}
    z = zero(FT)
    (q[1] <= z) &
    (q[2] <= z) &
    (q[3] <= z) &
    (q[4] <= z) &
    (n[1] <= z) &
    (n[2] <= z) &
    (S_in[1] <= z) &
    (S_in[2] <= z) &
    (S_in[3] <= z) &
    (S_in[4] <= z) &
    (S_n_in[1] <= z) &
    (S_n_in[2] <= z) &
    (dn_act <= z) || return false
    return _is_subsat_liq_2m(tps, ρ, T, q_tot, false)
end

"""
    _cell_step_2m(
        constraint, cm2p, cm1p, cmc, tps, ρ, T, q_tot, q, n, S_in, S_n_in,
        dn_act, inv_dz, dt,
    )

Warm-rain 2-moment microphysics and sedimentation over `dt` of one cell, or of
one EDMFX subdomain of a cell, with density `ρ`, temperature `T`, and total
water `q_tot`. `q` holds the specific masses of cloud liquid, cloud ice, rain,
and snow, `n` the specific numbers of cloud droplets and rain drops, `S_in` and
`S_n_in` their sedimentation inflows [per second], `dn_act` the droplet
activation rate [1/kg/s], and `inv_dz` the inverse layer depth. `constraint`
is `BMT.FixedDensityEnergy()` for a grid-mean cell and
`BMT.FixedPressureEnthalpy()` for an EDMF subdomain. `cm2p` and `tps` may be
`Val`-wrapped (`_fold`).

Cloud liquid and rain take a `BMT.coupled_step_2m`: the microphysics and the
sedimentation through the cell act together, with each mass and number falling
at its own speed, evaluated for the cell content with the inflow of the step.
The process rates are those of the means of the masses and numbers over the
step, so rain that enters the cell collects its cloud liquid and evaporates in
the step in which it arrives. The activation rate fills the cell with droplets
as an inflow of number. Cloud ice and snow sediment only
(`_sedimentation_step`). Vapor is the residual of the total water: it takes
the water that the sinks remove and gives that of the sources.

Returns the masses `q_new` and numbers `n_new` at the end of the step, the
amounts `q_out` and `n_out` that left through the bottom face (per unit mass
of the cell), and the fall speeds `w` of the masses and `w_n` of the numbers.
"""
@inline function _cell_step_2m(
    constraint,
    cm2p,
    cm1p,
    cmc,
    tps,
    ρ,
    T,
    q_tot,
    q::SA.SVector{4},
    n::SA.SVector{2},
    S_in::SA.SVector{4},
    S_n_in::SA.SVector{2},
    dn_act,
    inv_dz,
    dt,
)
    FT = typeof(ρ)
    z = zero(FT)
    if _is_inert_cell_2m(
        _unwrapped(tps), ρ, T, q_tot, q, n, S_in, S_n_in, dn_act,
    )
        return (;
            q_new = zero(SA.SVector{4, FT}),
            q_out = zero(SA.SVector{4, FT}),
            n_new = zero(SA.SVector{2, FT}),
            n_out = zero(SA.SVector{2, FT}),
            w = zero(SA.SVector{4, FT}),
            w_n = zero(SA.SVector{2, FT}),
        )
    end
    sb = _unwrapped(cm2p).warm_rain.seifert_beheng
    ϵ = FT(CMU.ϵ_numerics(FT))

    q_fall = q .+ S_in .* dt
    n_fall = n .+ S_n_in .* dt
    N_l_fall = ρ * n_fall[1]
    N_r_fall = ρ * n_fall[2]
    w_nl, w_l = if (q_fall[1] >= ϵ) & (N_l_fall >= ϵ)
        CM2.cloud_terminal_velocity(
            sb.pdf_c, cmc.stokes, q_fall[1], ρ, N_l_fall,
        )
    else
        (z, z)
    end
    w_nr, w_r = if (q_fall[3] >= ϵ) | (N_r_fall >= ϵ)
        CM2.rain_terminal_velocity(
            sb, cmc.Ch2022.rain, q_fall[3], ρ, N_r_fall,
        )
    else
        (z, z)
    end
    w_i = if q_fall[2] > ϵ
        CMNe.terminal_velocity(cmc.ice, cmc.Ch2022.small_ice, ρ, q_fall[2])
    else
        z
    end
    w_s = if q_fall[4] > ϵ
        CM1.terminal_velocity(
            cm1p.precip.snow, cm1p.terminal_velocity.snow, ρ, q_fall[4],
        )
    else
        z
    end

    # The warm-rain step holds vapor, cloud liquid, and rain.
    warm = _coupled_step_2m(
        constraint,
        cm2p,
        tps,
        ρ,
        T,
        q_tot - q[2] - q[4],
        BMT.WarmRain2M{FT}(q[1], n[1], q[3], n[2]),
        BMT.WarmRain2M{FT}(S_in[1], S_n_in[1] + dn_act, S_in[3], S_n_in[2]),
        BMT.WarmRain2M{FT}(w_l, w_nl, w_r, w_nr) * inv_dz,
        dt,
    )
    icl =
        ((q[2] > z) | (S_in[2] > z)) ?
        _sedimentation_step(q[2], S_in[2], w_i * inv_dz, dt) : (z, z)
    sno =
        ((q[4] > z) | (S_in[4] > z)) ?
        _sedimentation_step(q[4], S_in[4], w_s * inv_dz, dt) : (z, z)
    (; x_new, x_out) = warm
    return (;
        q_new = SA.SVector{4, FT}(x_new.q_lcl, icl[1], x_new.q_rai, sno[1]),
        q_out = SA.SVector{4, FT}(x_out.q_lcl, icl[2], x_out.q_rai, sno[2]),
        n_new = SA.SVector{2, FT}(x_new.n_lcl, x_new.n_rai),
        n_out = SA.SVector{2, FT}(x_out.n_lcl, x_out.n_rai),
        w = SA.SVector{4, FT}(w_l, w_i, w_r, w_s),
        w_n = SA.SVector{2, FT}(w_nl, w_nr),
    )
end

"""
    _activation_tendency_2m(
        pap, aero_col, k, cmc, cm2p, tps, ρ, T, p, w_air, q_tot, q, n, dt,
    )

Cloud droplet activation rate (`aerosol_activation_sources`) [1/kg/s] in cell
`k` from the prescribed aerosol fields of `aero_col`, for air with vertical
velocity `w_air` and the state arguments of `_cell_step_2m`. Zero without
prescribed aerosols (`pap` is `nothing`).
"""
@inline _activation_tendency_2m(
    ::Nothing, aero_col, k, cmc, cm2p, tps, ρ, T, p, w_air, q_tot, q, n, dt,
) = zero(ρ)
@inline function _activation_tendency_2m(
    pap,
    aero_col,
    k,
    cmc,
    cm2p,
    tps,
    ρ,
    T,
    p,
    w_air,
    q_tot,
    q,
    n,
    dt,
)
    @inbounds begin
        seasalt_num = Fields.field_values(aero_col.seasalt_num)[k]
        seasalt_mean_radius =
            Fields.field_values(aero_col.seasalt_mean_radius)[k]
        sulfate_num = Fields.field_values(aero_col.sulfate_num)[k]
    end
    return aerosol_activation_sources(
        cmc.activation,
        seasalt_num,
        seasalt_mean_radius,
        sulfate_num,
        q_tot,
        q[1] + q[3],
        q[2] + q[4],
        n[1] + n[2],
        ρ,
        w_air,
        cm2p,
        tps,
        T,
        p,
        dt,
        _unwrapped(pap),
    )
end

# Mass-weighted mean of the subdomain fall speeds `w0` and `w1` of a quantity
# with the subdomain contents `ρχ0`, `ρχ1` and the grid-mean content `ρχ`.
@inline _grid_mean_fall_speed(ρχ0, w0, ρχ1, w1, ρχ) =
    ifelse(ρχ > zero(ρχ), (ρχ0 * w0 + ρχ1 * w1) / ρχ, zero(ρχ))

# Field values of the grid-mean state and diagnostic fall speeds shared by the
# grid-mean and EDMFX 2-moment sweeps.
@inline _column_values_2m(Yc_col, pre_col) = (;
    ρ_fv = Fields.field_values(Yc_col.ρ),
    ρe_fv = Fields.field_values(Yc_col.ρe_tot),
    ρqt_fv = Fields.field_values(Yc_col.ρq_tot),
    ρql_fv = Fields.field_values(Yc_col.ρq_lcl),
    ρqi_fv = Fields.field_values(Yc_col.ρq_icl),
    ρqr_fv = Fields.field_values(Yc_col.ρq_rai),
    ρqs_fv = Fields.field_values(Yc_col.ρq_sno),
    ρnl_fv = Fields.field_values(Yc_col.ρn_lcl),
    ρnr_fv = Fields.field_values(Yc_col.ρn_rai),
    wl_fv = Fields.field_values(pre_col.ᶜwₗ),
    wi_fv = Fields.field_values(pre_col.ᶜwᵢ),
    wr_fv = Fields.field_values(pre_col.ᶜwᵣ),
    ws_fv = Fields.field_values(pre_col.ᶜwₛ),
    wnl_fv = Fields.field_values(pre_col.ᶜwₙₗ),
    wnr_fv = Fields.field_values(pre_col.ᶜwₙᵣ),
)

# Accumulate bottom-cell surface fluxes into the substep sums.
@inline function _accumulate_surface_2m(
    rain_sum,
    snow_sum,
    energy_sum,
    F_mass_sfc,
    F_e_sfc,
    A_bot,
)
    FT = typeof(A_bot)
    inv_A_sfc = one(FT) / max(A_bot, floatmin(FT))
    rain_sum -= (F_mass_sfc[1] + F_mass_sfc[3]) * inv_A_sfc
    snow_sum -= (F_mass_sfc[2] + F_mass_sfc[4]) * inv_A_sfc
    energy_sum -= F_e_sfc * inv_A_sfc
    return (rain_sum, snow_sum, energy_sum)
end

# Step-mean surface fluxes from the sums over the substeps.
@inline function _write_surface_2m!(sfc_col, rain, snow, energy, n_sub)
    inv_nsub = one(rain) / n_sub
    @inbounds begin
        Fields.field_values(sfc_col.rain)[] = rain * inv_nsub
        Fields.field_values(sfc_col.snow)[] = snow * inv_nsub
        Fields.field_values(sfc_col.energy)[] = energy * inv_nsub
    end
    return nothing
end

# Clear stale diagnostic fall speeds when a cell becomes inert on a later
# substep.
Base.@propagate_inbounds @inline function _zero_cell_fall_speeds_2m!(
    col, k::Int, z,
)
    col.wl_fv[k] = z
    col.wi_fv[k] = z
    col.wr_fv[k] = z
    col.ws_fv[k] = z
    col.wnl_fv[k] = z
    col.wnr_fv[k] = z
    return nothing
end

# ----------------------------------------------------------------------------
# Grid-mean sweep
# ----------------------------------------------------------------------------

"""
    Coupled2MGridMeanSweep{CM2P, CM1P, CMC, TPS, PAP, FT} <: ColumnSweep

Column functor of the coupled warm-rain 2-moment microphysics and
sedimentation of the grid mean.

    sw(Yc_col, geom_col, pre_col, sfc_col, aero_col)

advances one column over `n_sub` substeps of `dt_sub`. Each substep scans the
column top-down: a cell takes the mass, number, and energy fluxes leaving the
cell above, steps its condensate masses and numbers (`_cell_step_2m`), and
passes its own fluxes down. Air density and total water change by the
divergence of the mass flux, and total energy by that of the energy flux
(`_donor_post_mp_temperature_and_energy_out`), so the column conserves water
and energy with the surface fluxes written to `sfc_col` (means over the
substeps). The fall speeds of the last substep are written to `pre_col`.

# Fields

  - `cm2p`: 2-moment microphysics parameters (`CMP.Microphysics2MParams` with
    warm rain only).
  - `cm1p`: 1-moment microphysics parameters, for the snow fall speed.
  - `cmc`: cloud parameters: fall speeds of cloud liquid and ice, and aerosol
    activation.
  - `tps`: thermodynamics parameters.
  - `pap`: prescribed aerosol parameters for droplet activation from the
    fields of `aero_col`, or `nothing` (no activation; `aero_col` is empty).
  - `dt_sub`: substep [s].
  - `n_sub`: number of substeps.

The parameters may be `Val`-wrapped (`_fold`).
"""
struct Coupled2MGridMeanSweep{CM2P, CM1P, CMC, TPS, PAP, FT} <: ColumnSweep
    cm2p::CM2P
    cm1p::CM1P
    cmc::CMC
    tps::TPS
    pap::PAP
    dt_sub::FT
    n_sub::Int
end

@inline function (sw::Coupled2MGridMeanSweep)(
    Yc_col,
    geom_col,
    pre_col,
    sfc_col,
    aero_col,
)
    FT = typeof(sw.dt_sub)
    tps = _unwrapped(sw.tps)
    cm2p = _unwrapped(sw.cm2p)
    cm1p = _unwrapped(sw.cm1p)
    cmc = _unwrapped(sw.cmc)
    dt = sw.dt_sub

    col = _column_values_2m(Yc_col, pre_col)

    lg_fv = Fields.field_values(geom_col.ᶜlg)
    flg_fv = Fields.field_values(geom_col.ᶠlg)
    dξ_fv = Fields.field_values(geom_col.ᶠ∂ξ³∂x³)
    Φ_fv = Fields.field_values(geom_col.ᶜΦ)

    u_fv = Fields.field_values(pre_col.ᶜu)
    p_fv = Fields.field_values(pre_col.ᶜp)

    nz = Spaces.nlevels(axes(Yc_col.ρ))
    rain_sfc_sum = zero(FT)
    snow_sfc_sum = zero(FT)
    energy_sfc_sum = zero(FT)

    z = zero(FT)
    has_pap = !isnothing(sw.pap)
    @inbounds for sub in 1:sw.n_sub
        F_mass_in = zero(SA.SVector{4, FT})
        F_n_in = zero(SA.SVector{2, FT})
        F_e_in = z
        any_active = false
        clear_stale_w = sub > 1

        for k in nz:-1:1
            ρ_old = col.ρ_fv[k]
            ρql_k = col.ρql_fv[k]
            ρqi_k = col.ρqi_fv[k]
            ρqr_k = col.ρqr_fv[k]
            ρqs_k = col.ρqs_fv[k]
            ρnl_k = col.ρnl_fv[k]
            ρnr_k = col.ρnr_fv[k]
            ρqt_old = col.ρqt_fv[k]
            inv_ρ_old = one(FT) / ρ_old
            ρe_old = col.ρe_fv[k]
            lg_k = lg_fv[k]
            uvw_k = Geometry.UVWVector(u_fv[k], lg_k)
            Φ_k = Φ_fv[k]
            q_tot = max(z, ρqt_old * inv_ρ_old)

            if (ρql_k == z) &
               (ρqi_k == z) &
               (ρqr_k == z) &
               (ρqs_k == z) &
               (ρnl_k == z) &
               (ρnr_k == z) &
               (ρqt_old >= z) &
               (sum(F_mass_in) <= z) &
               (sum(F_n_in) <= z)
                e_int_e = ρe_old * inv_ρ_old - norm_sqr(uvw_k) / 2 - Φ_k
                T_e = TD.air_temperature(tps, e_int_e, q_tot, z, z)
                if _is_subsat_liq_2m(tps, ρ_old, T_e, q_tot, has_pap)
                    if clear_stale_w
                        _zero_cell_fall_speeds_2m!(col, k, z)
                    end
                    F_mass_in = zero(SA.SVector{4, FT})
                    F_n_in = zero(SA.SVector{2, FT})
                    F_e_in = z
                    continue
                end
            end
            any_active = true

            V_k = lg_k.J
            A_bot = flg_fv[k].J * dξ_fv[k]
            inv_dz = A_bot / max(V_k, floatmin(FT))
            inv_ρV = one(FT) / (ρ_old * V_k)

            q = _partition_nonneg_condensates(
                q_tot,
                ρql_k * inv_ρ_old,
                ρqi_k * inv_ρ_old,
                ρqr_k * inv_ρ_old,
                ρqs_k * inv_ρ_old,
            )
            n = max.(z, SA.SVector{2, FT}(ρnl_k, ρnr_k) .* inv_ρ_old)

            e_int = ρe_old * inv_ρ_old - norm_sqr(uvw_k) / 2 - Φ_k
            T = TD.air_temperature(
                tps, e_int, q_tot, q[1] + q[3], q[2] + q[4],
            )

            dn_act = _activation_tendency_2m(
                sw.pap, aero_col, k, cmc, cm2p, tps,
                ρ_old, T, p_fv[k], uvw_k.w, q_tot, q, n, dt,
            )
            step = _cell_step_2m(
                BMT.FixedDensityEnergy(),
                sw.cm2p, cm1p, cmc, sw.tps, ρ_old, T, q_tot, q, n,
                F_mass_in .* inv_ρV, F_n_in .* inv_ρV, dn_act, inv_dz, dt,
            )

            scale_flux = (ρ_old * V_k) / dt
            F_mass_out = step.q_out .* scale_flux
            Δρ_sed = (dt / V_k) * (sum(F_mass_in) - sum(F_mass_out))
            ρ_new = ρ_old + Δρ_sed
            ρqt_new = ρqt_old + Δρ_sed
            ρq_new = step.q_new .* ρ_old

            _, F_e_out, _ = _donor_post_mp_temperature_and_energy_out(
                tps,
                ρ_old,
                ρe_old,
                F_e_in,
                V_k,
                dt,
                ρ_new,
                ρqt_new,
                ρq_new,
                step.q_out,
                step.w,
                uvw_k,
                Φ_k,
            )

            col.ρ_fv[k] = ρ_new
            col.ρqt_fv[k] = ρqt_new
            col.ρql_fv[k] = ρq_new[1]
            col.ρqi_fv[k] = ρq_new[2]
            col.ρqr_fv[k] = ρq_new[3]
            col.ρqs_fv[k] = ρq_new[4]
            col.ρnl_fv[k] = ρ_old * step.n_new[1]
            col.ρnr_fv[k] = ρ_old * step.n_new[2]
            col.ρe_fv[k] = ρe_old + (dt / V_k) * (F_e_in - F_e_out)

            col.wl_fv[k] = step.w[1]
            col.wi_fv[k] = step.w[2]
            col.wr_fv[k] = step.w[3]
            col.ws_fv[k] = step.w[4]
            col.wnl_fv[k] = step.w_n[1]
            col.wnr_fv[k] = step.w_n[2]

            F_mass_in = F_mass_out
            F_n_in = step.n_out .* scale_flux
            F_e_in = F_e_out

            if k == 1
                rain_sfc_sum, snow_sfc_sum, energy_sfc_sum =
                    _accumulate_surface_2m(
                        rain_sfc_sum,
                        snow_sfc_sum,
                        energy_sfc_sum,
                        F_mass_out,
                        F_e_out,
                        A_bot,
                    )
            end
        end
        any_active || break
    end

    _write_surface_2m!(
        sfc_col, rain_sfc_sum, snow_sfc_sum, energy_sfc_sum, sw.n_sub,
    )
    return nothing
end

# ----------------------------------------------------------------------------
# EDMFX sweep
# ----------------------------------------------------------------------------

"""
    Coupled2MEDMFXSweep{CM2P, CM1P, CMC, TPS, PAP, PN, TC, FT} <: ColumnSweep

Column functor of the coupled warm-rain 2-moment microphysics and
sedimentation with one prognostic updraft.

    sw(Yc_col, geom_col, pre_col, edmf_col, sfc_col, aero_col)

advances one column over `n_sub` substeps of `dt_sub`, scanning it top-down
as [`Coupled2MGridMeanSweep`](@ref) does, with separate sedimentation shafts
of the updraft and the environment. In each cell, the shafts leaving the cell
above are redistributed across the tilted updraft boundary
(`_shaft_transfer_fractions`), the updraft and the environment each take a
`_cell_step_2m` at their own density and temperature, the updraft state
follows from its `mse` balance (`_sweep_updraft_post_state`), and the grid
mean and the environment temperature from the grid-mean energy balance
(`_sweep_grid_mean_update`). The updraft prognostics, the cached subdomain
temperatures and updraft density (`edmf_col`), and the mass-weighted
grid-mean fall speeds (`pre_col`) are updated in place.

# Fields

  - `cm2p`, `cm1p`, `cmc`, `tps`, `pap`, `dt_sub`, `n_sub`: as in
    [`Coupled2MGridMeanSweep`](@ref).
  - `passive_names`: names of the passive updraft tracers, whose specific
    values are rescaled with the updraft mass.
  - `turbconv_model`: the `PrognosticEDMFX` model, for the environment values
    (`_sweep_env_value`).
"""
struct Coupled2MEDMFXSweep{CM2P, CM1P, CMC, TPS, PAP, PN, TC, FT} <:
       ColumnSweep
    cm2p::CM2P
    cm1p::CM1P
    cmc::CMC
    tps::TPS
    pap::PAP
    passive_names::PN
    turbconv_model::TC
    dt_sub::FT
    n_sub::Int
end

@inline function (sw::Coupled2MEDMFXSweep)(
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
    aero_col,
)
    FT = typeof(sw.dt_sub)
    tps = _unwrapped(sw.tps)
    cm2p = _unwrapped(sw.cm2p)
    cm1p = _unwrapped(sw.cm1p)
    cmc = _unwrapped(sw.cmc)
    dt = sw.dt_sub
    constraint = BMT.FixedPressureEnthalpy()

    col = _column_values_2m(Yc_col, pre_col)

    sgs1 = Yc_col.sgsʲs.:(1)
    ρa1_fv = Fields.field_values(sgs1.ρa)
    mse1_fv = Fields.field_values(sgs1.mse)
    qt1_fv = Fields.field_values(sgs1.q_tot)
    ql1_fv = Fields.field_values(sgs1.q_lcl)
    qi1_fv = Fields.field_values(sgs1.q_icl)
    qr1_fv = Fields.field_values(sgs1.q_rai)
    qs1_fv = Fields.field_values(sgs1.q_sno)
    nl1_fv = Fields.field_values(sgs1.n_lcl)
    nr1_fv = Fields.field_values(sgs1.n_rai)
    passive1_fvs = _passive_sgs1_fvs(sgs1, sw.passive_names)

    lg_fv = Fields.field_values(geom_col.ᶜlg)
    flg_fv = Fields.field_values(geom_col.ᶠlg)
    dξ_fv = Fields.field_values(geom_col.ᶠ∂ξ³∂x³)
    Φ_fv = Fields.field_values(geom_col.ᶜΦ)

    ρ1_fv = Fields.field_values(edmf_col.ᶜρ¹)
    T1_fv = Fields.field_values(edmf_col.ᶜT¹)
    u1_fv = Fields.field_values(edmf_col.ᶜu¹)
    T0_fv = Fields.field_values(edmf_col.ᶜT⁰)
    p_fv = Fields.field_values(edmf_col.ᶜp)
    u0_fv = Fields.field_values(edmf_col.ᶜu⁰)

    nz = Spaces.nlevels(axes(Yc_col.ρ))
    rain_sfc_sum = zero(FT)
    snow_sfc_sum = zero(FT)
    energy_sfc_sum = zero(FT)

    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    z2 = zero(SA.SVector{2, FT})
    has_pap = !isnothing(sw.pap)
    @inbounds for sub in 1:sw.n_sub
        F_mass_in_1 = z4
        F_mass_in_0 = z4
        F_n_in_1 = z2
        F_n_in_0 = z2
        F_hΦ_in_1 = z
        F_K_in_1 = z
        F_hΦ_in_0 = z
        F_K_in_0 = z
        a1_above = z
        any_active = false
        clear_stale_w = sub > 1

        for k in nz:-1:1
            ρ_old = col.ρ_fv[k]
            ρa1_k_raw = ρa1_fv[k]
            (; ρ1_k, has_updraft, ρa1_old, a1_eff, ρa0_old) =
                _sweep_subdomain_masses(ρ_old, ρa1_k_raw, ρ1_fv[k])
            ρql_k = col.ρql_fv[k]
            ρqi_k = col.ρqi_fv[k]
            ρqr_k = col.ρqr_fv[k]
            ρqs_k = col.ρqs_fv[k]
            ρnl_k = col.ρnl_fv[k]
            ρnr_k = col.ρnr_fv[k]
            ρqt_old = col.ρqt_fv[k]

            # Fast exit for dry, condensate- and number-free cells with no
            # inflow from above: avoids geometry/velocity transforms,
            # activation, both `_cell_step_2m` calls, and 20+ state writes.
            if (ρql_k == z) &
               (ρqi_k == z) &
               (ρqr_k == z) &
               (ρqs_k == z) &
               (ρnl_k == z) &
               (ρnr_k == z) &
               (ρqt_old >= z) &
               (sum(F_mass_in_1) <= z) &
               (sum(F_mass_in_0) <= z) &
               (sum(F_n_in_1) <= z) &
               (sum(F_n_in_0) <= z)
                qt1_e = qt1_fv[k]
                updraft_inert = if !has_updraft
                    true
                else
                    (ql1_fv[k] == z) &
                    (qi1_fv[k] == z) &
                    (qr1_fv[k] == z) &
                    (qs1_fv[k] == z) &
                    (nl1_fv[k] == z) &
                    (nr1_fv[k] == z) &
                    (qt1_e >= z) &
                    (ρa1_old * qt1_e <= ρqt_old) &
                    (ρa1_k_raw == ρa1_old) &&
                        _is_subsat_liq_2m(tps, ρ1_k, T1_fv[k], qt1_e, has_pap)
                end
                if updraft_inert
                    T0_e = T0_fv[k]
                    ρ0_e, qt0_e = _sweep_dry_env_state(
                        tps,
                        sw.turbconv_model,
                        ρ_old,
                        ρqt_old,
                        ρa1_k_raw,
                        ρa1_old,
                        ρa0_old,
                        qt1_e,
                        T0_e,
                        p_fv[k],
                    )
                    if _is_subsat_liq_2m(tps, ρ0_e, T0_e, qt0_e, has_pap)
                        if clear_stale_w
                            _zero_cell_fall_speeds_2m!(col, k, z)
                        end
                        F_mass_in_1 = z4
                        F_mass_in_0 = z4
                        F_n_in_1 = z2
                        F_n_in_0 = z2
                        F_hΦ_in_1 = z
                        F_K_in_1 = z
                        F_hΦ_in_0 = z
                        F_K_in_0 = z
                        a1_above = a1_eff
                        continue
                    end
                end
            end
            any_active = true

            ρe_old = col.ρe_fv[k]
            Φ_k = Φ_fv[k]
            lg_k = lg_fv[k]
            V_k = lg_k.J
            A_bot = flg_fv[k].J * dξ_fv[k]
            inv_dz = A_bot / max(V_k, floatmin(FT))

            # Conservative entry projection of the updraft water and number.
            qt_gs_pos = max(z, ρqt_old)
            ρq_k = SA.SVector{4, FT}(ρql_k, ρqi_k, ρqr_k, ρqs_k)
            ρq_gs_pos = max.(z, ρq_k)
            ρn_k = SA.SVector{2, FT}(ρnl_k, ρnr_k)
            ρn_gs_pos = max.(z, ρn_k)
            qt1, q1 = _sweep_updraft_entry_pools(
                ρa1_old,
                qt_gs_pos,
                qt1_fv[k],
                SA.SVector{4, FT}(ql1_fv[k], qi1_fv[k], qr1_fv[k], qs1_fv[k]),
                ρq_gs_pos,
            )
            n1 = _cap_updraft_pool.(
                max.(zero(FT), SA.SVector{2, FT}(nl1_fv[k], nr1_fv[k])),
                ρn_gs_pos,
                ρa1_old,
            )

            sgsʲs_k = ((;
                ρa = ρa1_fv[k],
                q_tot = qt1_fv[k],
                q_lcl = ql1_fv[k],
                q_icl = qi1_fv[k],
                q_rai = qr1_fv[k],
                q_sno = qs1_fv[k],
                n_lcl = nl1_fv[k],
                n_rai = nr1_fv[k],
            ),)
            ρa⁰_k = ρa⁰(ρ_old, sgsʲs_k, sw.turbconv_model)
            q0, qt0 = _sweep_env_water_pools(
                sgsʲs_k,
                sw.turbconv_model,
                ρ_old,
                ρa⁰_k,
                ρa1_old,
                ρa0_old,
                ρq_k,
                ρq_gs_pos,
                q1,
                ρqt_old,
                qt_gs_pos,
                qt1,
            )
            n0 = SA.SVector{2, FT}(
                _sweep_env_value(
                    @name(n_lcl), ρn_k[1], ρ_old, sgsʲs_k, ρa⁰_k,
                    sw.turbconv_model, ρn_gs_pos[1], ρa1_old, n1[1], ρa0_old,
                ),
                _sweep_env_value(
                    @name(n_rai), ρn_k[2], ρ_old, sgsʲs_k, ρa⁰_k,
                    sw.turbconv_model, ρn_gs_pos[2], ρa1_old, n1[2], ρa0_old,
                ),
            )

            # Lateral redistribution across the tilted updraft boundary at
            # face `k + ½` of mass, number, and static energy `h + Φ`.
            transfer = _shaft_transfer_fractions(a1_above, a1_eff)
            F_in_1 = _shaft_into_updraft(F_mass_in_1, F_mass_in_0, transfer)
            F_in_0 = _shaft_into_environment(F_mass_in_1, F_mass_in_0, transfer)
            Fn_in_1 = _shaft_into_updraft(F_n_in_1, F_n_in_0, transfer)
            Fn_in_0 = _shaft_into_environment(F_n_in_1, F_n_in_0, transfer)
            FhΦ_1 = _shaft_into_updraft(F_hΦ_in_1, F_hΦ_in_0, transfer)

            # Updraft
            uvw1 = Geometry.UVWVector(u1_fv[k], lg_k)
            F_mass_out_1 = zero(SA.SVector{4, FT})
            F_n_out_1 = zero(SA.SVector{2, FT})
            F_hΦ_out_1 = zero(FT)
            F_K_out_1 = zero(FT)
            w1 = zero(SA.SVector{4, FT})
            wn1 = zero(SA.SVector{2, FT})
            q1_new = q1
            n1_new = n1
            ρa1_new_eff = zero(FT)
            qt1_new_eff = zero(FT)
            ρe1_post = zero(FT)

            if has_updraft
                inv_m1 = one(FT) / (ρa1_old * V_k)
                T1 = T1_fv[k]
                dn_act_1 = _activation_tendency_2m(
                    sw.pap, aero_col, k, cmc, cm2p, tps,
                    ρ1_k, T1, p_fv[k], uvw1.w, qt1, q1, n1, dt,
                )
                step1 = _cell_step_2m(
                    constraint,
                    sw.cm2p, cm1p, cmc, sw.tps, ρ1_k, T1, qt1, q1, n1,
                    F_in_1 .* inv_m1, Fn_in_1 .* inv_m1, dn_act_1, inv_dz, dt,
                )
                q1_new = step1.q_new
                n1_new = step1.n_new
                w1 = step1.w
                wn1 = step1.w_n

                scale_1 = (ρa1_old * V_k) / dt
                F_mass_out_1 = step1.q_out .* scale_1
                F_n_out_1 = step1.n_out .* scale_1

                Δρa1_sed = (dt / V_k) * (sum(F_in_1) - sum(F_mass_out_1))
                ρa1_new = max(floatmin(FT), ρa1_old + Δρa1_sed)
                mass_ratio_1 = ρa1_old / ρa1_new
                qt1_new =
                    max(zero(FT), (ρa1_old * qt1 + Δρa1_sed) / ρa1_new)
                q1_int_new = q1_new .* mass_ratio_1

                post1 = _sweep_updraft_post_state(
                    tps,
                    ρa1_old,
                    ρa1_new,
                    qt1_new,
                    q1_int_new,
                    mse1_fv[k],
                    FhΦ_1,
                    step1.q_out,
                    w1,
                    uvw1,
                    Φ_k,
                    V_k,
                    dt,
                )
                (; T1_post, q1_liq_p, q1_ice_p) = post1
                F_hΦ_out_1 = post1.F_hΦ_out_1
                F_K_out_1 = post1.F_K_out_1
                ρe1_post = post1.ρe1_post
                ρa1_new_eff = ρa1_new
                qt1_new_eff = qt1_new

                ρa1_fv[k] = ρa1_new
                mse1_fv[k] = post1.mse1_new
                qt1_fv[k] = qt1_new
                ql1_fv[k] = q1_int_new[1]
                qi1_fv[k] = q1_int_new[2]
                qr1_fv[k] = q1_int_new[3]
                qs1_fv[k] = q1_int_new[4]
                nl1_fv[k] = n1_new[1] * mass_ratio_1
                nr1_fv[k] = n1_new[2] * mass_ratio_1
                _rescale_passive_sgs!(passive1_fvs, k, mass_ratio_1)
                T1_fv[k] = T1_post
                ρ1_fv[k] = max(
                    eps(FT),
                    TD.air_density(
                        tps, T1_post, p_fv[k], qt1_new, q1_liq_p, q1_ice_p,
                    ),
                )
            end

            # Environment
            uvw0 = Geometry.UVWVector(u0_fv[k], lg_k)
            T0 = T0_fv[k]
            ρ0 = max(
                eps(FT),
                TD.air_density(
                    tps, T0, p_fv[k], qt0, q0[1] + q0[3], q0[2] + q0[4],
                ),
            )
            inv_m0 = one(FT) / (ρa0_old * V_k)
            dn_act_0 = _activation_tendency_2m(
                sw.pap, aero_col, k, cmc, cm2p, tps,
                ρ0, T0, p_fv[k], uvw0.w, qt0, q0, n0, dt,
            )
            step0 = _cell_step_2m(
                constraint,
                sw.cm2p, cm1p, cmc, sw.tps, ρ0, T0, qt0, q0, n0,
                F_in_0 .* inv_m0, Fn_in_0 .* inv_m0, dn_act_0, inv_dz, dt,
            )
            q0_new = step0.q_new
            n0_new = step0.n_new
            w0 = step0.w
            wn0 = step0.w_n

            scale_0 = (ρa0_old * V_k) / dt
            F_mass_out_0 = step0.q_out .* scale_0
            F_n_out_0 = step0.n_out .* scale_0

            (;
                ρ_new, ρqt_new, ρq_new, ρq_keep, ρe_new, T0_post, F_e_out_0,
                F_K_out_0, F_e_out_1,
            ) =
                _sweep_grid_mean_update(
                    tps,
                    ρ_old,
                    ρqt_old,
                    ρe_old,
                    ρq_gs_pos,
                    ρa0_old,
                    ρa1_old,
                    q0,
                    q0_new,
                    step0.q_out,
                    q1,
                    q1_new,
                    (;
                        mass_1 = F_mass_in_1,
                        mass_0 = F_mass_in_0,
                        hΦ_1 = F_hΦ_in_1,
                        K_1 = F_K_in_1,
                        hΦ_0 = F_hΦ_in_0,
                        K_0 = F_K_in_0,
                    ),
                    (;
                        mass_1 = F_mass_out_1,
                        mass_0 = F_mass_out_0,
                        hΦ_1 = F_hΦ_out_1,
                        K_1 = F_K_out_1,
                    ),
                    ρa1_new_eff,
                    qt1_new_eff,
                    ρe1_post,
                    w0,
                    uvw0,
                    Φ_k,
                    V_k,
                    dt,
                )
            T0_fv[k] = T0_post
            # Cloud liquid and rain numbers keep the fraction of their mass
            # that the vapor cap of the grid-mean update leaves, which
            # preserves the mean particle mass. The floor removes round-off
            # of a fully depleted pool.
            ρn_keep = SA.SVector{2, FT}(ρq_keep[1], ρq_keep[3])
            ρn_new =
                max.(
                    zero(FT),
                    ρn_gs_pos .+ ρa0_old .* (n0_new .- n0) .+
                    ρa1_old .* (n1_new .- n1),
                ) .* ρn_keep

            col.ρ_fv[k] = ρ_new
            col.ρqt_fv[k] = ρqt_new
            col.ρql_fv[k] = ρq_new[1]
            col.ρqi_fv[k] = ρq_new[2]
            col.ρqr_fv[k] = ρq_new[3]
            col.ρqs_fv[k] = ρq_new[4]
            col.ρnl_fv[k] = ρn_new[1]
            col.ρnr_fv[k] = ρn_new[2]
            col.ρe_fv[k] = ρe_new

            # The kept fractions scale the subdomain contents to the capped
            # grid-mean contents, so each fall speed stays a weighted mean
            # of the subdomain speeds.
            w_gs = _grid_mean_fall_speed.(
                ρa0_old .* q0_new .* ρq_keep,
                w0,
                ρa1_old .* q1_new .* ρq_keep,
                w1,
                ρq_new,
            )
            wn_gs = _grid_mean_fall_speed.(
                ρa0_old .* n0_new .* ρn_keep,
                wn0,
                ρa1_old .* n1_new .* ρn_keep,
                wn1,
                ρn_new,
            )
            col.wl_fv[k] = w_gs[1]
            col.wi_fv[k] = w_gs[2]
            col.wr_fv[k] = w_gs[3]
            col.ws_fv[k] = w_gs[4]
            col.wnl_fv[k] = wn_gs[1]
            col.wnr_fv[k] = wn_gs[2]

            F_mass_in_1 = F_mass_out_1
            F_mass_in_0 = F_mass_out_0
            F_n_in_1 = F_n_out_1
            F_n_in_0 = F_n_out_0
            F_hΦ_in_1 = F_hΦ_out_1
            F_K_in_1 = F_K_out_1
            F_hΦ_in_0 = F_e_out_0 - F_K_out_0
            F_K_in_0 = F_K_out_0
            a1_above = a1_eff

            if k == 1
                rain_sfc_sum, snow_sfc_sum, energy_sfc_sum =
                    _accumulate_surface_2m(
                        rain_sfc_sum,
                        snow_sfc_sum,
                        energy_sfc_sum,
                        F_mass_out_0 + F_mass_out_1,
                        F_e_out_0 + F_e_out_1,
                        A_bot,
                    )
            end
        end
        any_active || break
    end

    _write_surface_2m!(
        sfc_col, rain_sfc_sum, snow_sfc_sum, energy_sfc_sum, sw.n_sub,
    )
    return nothing
end

# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------

function _step_coupled_microphysics_sedimentation!(
    Y,
    p,
    dt,
    ::NonEquilibriumMicrophysics2M,
    turbconv_model,
    options,
)
    FT = typeof(dt)
    not_quadrature(p.atmos.sgs_quadrature) || error(
        "SGS quadrature is not implemented for 2-moment microphysics",
    )
    dev = ClimaComms.device(Y.c)
    tps = _fold(dev, CAP.thermodynamics_params(p.params))
    cm2p = _fold(dev, CAP.microphysics_2m_params(p.params))
    cm1p = _fold(dev, CAP.microphysics_1m_params(p.params))
    cmc = _fold(dev, CAP.microphysics_cloud_params(p.params))
    has_aerosols =
        hasproperty(p, :tracers) &&
        hasproperty(p.tracers, :prescribed_aerosols_field)
    pap, aero = if has_aerosols
        pap_raw = p.params.prescribed_aerosol_params
        seasalt_num = p.scratch.ᶜtemp_scalar
        seasalt_mean_radius = p.scratch.ᶜtemp_scalar_2
        sulfate_num = p.scratch.ᶜtemp_scalar_3
        compute_prescribed_aerosol_properties!(
            seasalt_num,
            seasalt_mean_radius,
            sulfate_num,
            p.tracers.prescribed_aerosols_field,
            pap_raw,
        )
        _fold(dev, pap_raw), (; seasalt_num, seasalt_mean_radius, sulfate_num)
    else
        nothing, ()
    end

    n_sub = max(1, Int(cld(dt, max(options.dt_sub_2m, eps(FT)))))
    dt_sub = dt / FT(n_sub)

    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶠlg = Fields.local_geometry_field(Y.f)
    geom = (; ᶜlg, ᶠlg, p.core.ᶠ∂ξ³∂x³, p.core.ᶜΦ)
    sfc = (;
        rain = p.precomputed.surface_rain_flux,
        snow = p.precomputed.surface_snow_flux,
        energy = p.precomputed.col_integrated_precip_energy_tendency,
    )
    fall_speeds = (;
        p.precomputed.ᶜwₗ,
        p.precomputed.ᶜwᵢ,
        p.precomputed.ᶜwᵣ,
        p.precomputed.ᶜwₛ,
        p.precomputed.ᶜwₙₗ,
        p.precomputed.ᶜwₙᵣ,
    )
    z = zero(FT)
    fill!(parent(fall_speeds.ᶜwₗ), z)
    fill!(parent(fall_speeds.ᶜwᵢ), z)
    fill!(parent(fall_speeds.ᶜwᵣ), z)
    fill!(parent(fall_speeds.ᶜwₛ), z)
    fill!(parent(fall_speeds.ᶜwₙₗ), z)
    fill!(parent(fall_speeds.ᶜwₙᵣ), z)

    if turbconv_model isa PrognosticEDMFX
        n_mass_flux_subdomains(turbconv_model) == 1 ||
            error("Coupled EDMFX microphysics sweep supports a single updraft")
        edmf = (;
            ᶜρ¹ = p.precomputed.ᶜρʲs.:(1),
            ᶜT¹ = p.precomputed.ᶜTʲs.:(1),
            ᶜu¹ = set_first_draft_velocity!(Y, p),
            p.precomputed.ᶜT⁰,
            p.precomputed.ᶜp,
            p.precomputed.ᶜu⁰,
        )
        sw = Coupled2MEDMFXSweep(
            cm2p,
            cm1p,
            cmc,
            tps,
            pap,
            passive_sgs_tracer_names(Y),
            turbconv_model,
            dt_sub,
            n_sub,
        )
        DataLayouts.foreach_column(
            sw,
            Y.c,
            geom,
            fall_speeds,
            edmf,
            sfc,
            aero;
            shmem = Val(:none),
        )
    else
        pre = (; p.precomputed.ᶜu, p.precomputed.ᶜp, fall_speeds...)
        sw = Coupled2MGridMeanSweep(cm2p, cm1p, cmc, tps, pap, dt_sub, n_sub)
        DataLayouts.foreach_column(
            sw,
            Y.c,
            geom,
            pre,
            sfc,
            aero;
            shmem = Val(:none),
        )
    end
    return nothing
end

function _step_coupled_microphysics_sedimentation!(
    Y,
    p,
    dt,
    ::NonEquilibriumMicrophysics2MP3,
    turbconv_model,
    options,
)
    throw(
        ArgumentError(
            "The coupled microphysics sweep does not support " *
            "NonEquilibriumMicrophysics2MP3 (2-moment microphysics with P3 " *
            "ice); use NonEquilibriumMicrophysics2M",
        ),
    )
end

"""
    Coupled1MColumnSweep{HasUpdraft, HasSGS, HasPrecipFrac, HasEnvAcnvVel}

Top-down column sweep of the coupled 1-moment microphysics and sedimentation
for the grid mean (`HasUpdraft = false`) or a `PrognosticEDMFX` column with one
updraft (`HasUpdraft = true`). Each cell takes the sedimentation flux from the
cell above, advances its species with `MS.coupled_step` (`FixedDensityEnergy`
for the grid mean and EDMFX environment; `FixedPressureEnthalpy` for EDMFX
updrafts), and passes its
outflow to the cell below. The sweep updates the conserved state, fall speeds,
and surface fluxes.

The static flags select the code paths at compile time:

  - `HasUpdraft`: advance both an updraft and an environment shaft with lateral
    redistribution across the tilted updraft boundary.
  - `HasSGS`: average the grid-mean or environment cell step over the subgrid
    distribution (`_sgs_cell_step_1m`) and concentrate precipitation in a shaft
    (`PrecipShaft`).
  - `HasPrecipFrac`: diagnose `ᶜprecip_frac` from the cloud fraction by
    maximum-random overlap.
  - `HasEnvAcnvVel`: evaluate environment rain autoconversion at
    `env_autoconversion_velocity`.

# Fields

  - `mp`: 1-moment microphysics parameters of the grid mean or environment.
  - `tps`: thermodynamics parameters.
  - `vc`: `VelocityConfig1M` of the fall speeds.
  - `sgs_quad`: SGS quadrature (read with `HasSGS`).
  - `sgs_opts`: `SGSMicrophysicsOptions` of the node condensate and the
    precipitation shaft.
  - `updraft`: `nothing` when `!HasUpdraft`; otherwise a `NamedTuple` holding
    `mp_up`, `passive_names`, `turbconv_model`, `c_w`, `w_d`, and `a_min`.
  - `dt`: time step [s].
  - `f_decay`: overlap factor of the precipitation fraction with the cell above.
  - `q_precip_min`: precipitation content above which a cell has a precipitation
    fraction [kg/kg].
  - `cf_floor`: lower bound of the cloud fraction in which sedimenting cloud
    condensate is concentrated; one spreads it over the cell.
  - `diag_w`: substep accumulation weight for realized step-mean diagnostics
    (`ᶜE_rai_sub`, `ᶜS_rai_env`), matching `step_coupled_microphysics_sedimentation!`
    `diag_weight`.
"""
struct Coupled1MColumnSweep{
    HasUpdraft,
    HasSGS,
    HasPrecipFrac,
    EnvAcnvVelMode,
    MP,
    TPS,
    VC,
    SGQ,
    SGO,
    UP,
    FT,
} <: ColumnSweep
    mp::MP
    tps::TPS
    vc::VC
    sgs_quad::SGQ
    sgs_opts::SGO
    updraft::UP
    dt::FT
    f_decay::FT
    q_precip_min::FT
    cf_floor::FT
    diag_w::FT
end

# Sweep with the given static flags; the remaining type parameters are those
# of the arguments.
function Coupled1MColumnSweep{HasUpdraft, HasSGS, HasPrecipFrac, EnvAcnvVelMode}(
    mp::MP, tps::TPS, vc::VC, sgs_quad::SGQ, sgs_opts::SGO, updraft::UP,
    dt::FT, f_decay::FT, q_precip_min::FT, cf_floor::FT,
    diag_w::FT = one(FT),
) where {HasUpdraft, HasSGS, HasPrecipFrac, EnvAcnvVelMode, MP, TPS, VC, SGQ, SGO, UP, FT}
    return Coupled1MColumnSweep{
        HasUpdraft, HasSGS, HasPrecipFrac, EnvAcnvVelMode, MP, TPS, VC, SGQ, SGO, UP, FT,
    }(
        mp, tps, vc, sgs_quad, sgs_opts, updraft, dt, f_decay, q_precip_min,
        cf_floor, diag_w,
    )
end

const Coupled1MGridMeanSweep{HasSGS, HasPrecipFrac} =
    Coupled1MColumnSweep{false, HasSGS, HasPrecipFrac, :none}

"""
    _subgrid_placements_1m(sw, pre_col, k, is_top, a_p_above)

Subgrid placements for the fall speeds of the grid-mean or environment cell at
level `k`, as `(; a_p_cand, cloud_place, precip_place)`.
"""
@inline function _subgrid_placements_1m(
    sw::Coupled1MColumnSweep{<:Any, HasSGS, HasPrecipFrac},
    pre_col,
    k,
    is_top,
    a_p_above,
) where {HasSGS, HasPrecipFrac}
    FT = typeof(sw.dt)
    a_p_cand = if HasPrecipFrac
        cf = max(zero(FT), pre_col.ᶜcf[k])
        is_top ? cf : min(one(FT), max(cf, sw.f_decay * a_p_above))
    else
        one(FT)
    end
    cf_scale = if sw.cf_floor < one(FT)
        cf_sed = pre_col.ᶜcf_sed[k]
        inv(clamp(cf_sed, max(sw.cf_floor, eps(FT)), one(FT)))
    else
        one(FT)
    end
    precip_place = if HasSGS
        a_s = max(a_p_cand, sw.sgs_opts.precip_frac_floor)
        PrecipShaft(
            sw.sgs_opts.precip_incloud_fraction,
            clamp(a_s, eps(FT), one(FT)),
        )
    else
        Concentrated(one(FT))
    end
    return (; a_p_cand, cloud_place = Concentrated(cf_scale), precip_place)
end

"""
    _set_precip_fraction!(sw, pre_col, k, q̄_precip, a_p_cand)

Set the precipitation area fraction of the cell at level `k` and return it:
`a_p_cand` where `q̄_precip > q_precip_min`, and zero elsewhere. Sweeps without
`HasPrecipFrac` return one.
"""
@inline function _set_precip_fraction!(
    sw::Coupled1MColumnSweep{<:Any, <:Any, HasPrecipFrac},
    pre_col,
    k,
    q̄_precip,
    a_p_cand,
) where {HasPrecipFrac}
    FT = typeof(sw.dt)
    HasPrecipFrac || return one(FT)
    a_p = ifelse(q̄_precip > sw.q_precip_min, a_p_cand, zero(FT))
    @inbounds pre_col.ᶜprecip_frac[k] = a_p
    return a_p
end

"""
    _sweep_cell_step_1m(
        sw, constraint, pre_col, k, ρ, T, w_air, q_tot, q, S_in, D_sed, a_p,
    )

Cell step of the grid mean or the EDMF environment at level `k`, as
`(; q_new, q_out)`.
"""
@inline function _sweep_cell_step_1m(
    sw::Coupled1MColumnSweep{<:Any, HasSGS},
    constraint,
    pre_col,
    k,
    ρ,
    T,
    w_air,
    q_tot,
    q,
    S_in,
    D_sed,
    a_p,
) where {HasSGS}
    HasSGS || return _cell_step_1m(
        constraint, sw.mp, sw.tps, ρ, T, w_air, q_tot, q, S_in, D_sed, sw.dt,
    )
    return @inbounds _sgs_cell_step_1m(
        constraint,
        sw.sgs_quad,
        sw.sgs_opts,
        sw.mp,
        sw.tps,
        ρ,
        T,
        w_air,
        q_tot,
        q,
        S_in,
        D_sed,
        pre_col.ᶜT′T′[k],
        pre_col.ᶜq′q′[k],
        pre_col.ᶜcorr_Tq[k],
        pre_col.ᶜsgs_moments[k],
        pre_col.ᶜα[k],
        a_p,
        sw.dt,
    )
end

# Shared zero-inflow EDMFX 1M cell inertness predicate used by both the
# top-down sweep (`_check_inert_cell_1m_edmfx`) and the level-parallel prescan
# (`_cell_active_1m_edmfx_core`) so the two cannot drift. Assumes zero
# grid-mean condensate/precip, non-negative `ρqt_old`, zero inflow from above,
# and `w1_empty`/`w0_empty` already checked for zero precip sedimentation.
@inline function _is_inert_cell_1m_edmfx_core(
    sw::Coupled1MColumnSweep{true, HasSGS},
    ρ_old,
    ρqt_old,
    ρa1_k_raw,
    sub_m,
    qt1_e,
    ql1_e,
    qi1_e,
    qr1_e,
    qs1_e,
    T1_e,
    T0_e,
    p_e,
    sgs_m_k,
    TT_k,
    w1_empty,
) where {HasSGS}
    FT = typeof(sw.dt)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    tps = sw.tps
    up = sw.updraft
    updraft_inert = if !sub_m.has_updraft
        true
    else
        (ql1_e == z) &
        (qi1_e == z) &
        (qr1_e == z) &
        (qs1_e == z) &
        (qt1_e >= z) &
        (sub_m.ρa1_old * qt1_e <= ρqt_old) &
        (ρa1_k_raw == sub_m.ρa1_old) && _is_inert_cell_1m(
            up.mp_up,
            tps,
            sub_m.ρ1_k,
            T1_e,
            qt1_e,
            z4,
            z4,
            w1_empty,
        )
    end
    updraft_inert || return false
    if HasSGS
        _sgs_equilibrium_cloud_absent(sgs_m_k, FT) || return false
    end
    ρ0_e, qt0_e = _sweep_dry_environment_state(
        tps,
        up.turbconv_model,
        ρ_old,
        ρqt_old,
        ρa1_k_raw,
        sub_m.ρa1_old,
        sub_m.ρa0_old,
        qt1_e,
        T0_e,
        p_e,
    )
    if HasSGS
        is_dry, _ = _clear_sgs_mixed_phase_dry(
            tps, ρ0_e, T0_e, qt0_e, TT_k, FT(sgs_m_k.λ_eq),
        )
        return is_dry
    end
    return _is_inert_cell_1m(sw.mp, tps, ρ0_e, T0_e, qt0_e, z4, z4, z4)
end

# Whether cell `k` of a 1M EDMFX sweep is dry, clear, and receives no inflow
# from above. Returns `(is_inert, w1_empty, w0_empty)`.
Base.@propagate_inbounds @inline function _check_inert_cell_1m_edmfx(
    sw::Coupled1MColumnSweep{true, HasSGS},
    pre_col,
    up_fvs,
    edmf_fvs,
    k::Int,
    ρ_old,
    ρqt_old,
    ρql_k,
    ρqi_k,
    ρqr_k,
    ρqs_k,
    ρa1_k_raw,
    sub_m,
    F_mass_in_1,
    F_mass_in_0,
    F_sh_in,
    F_sno_sh_in,
) where {HasSGS}
    FT = typeof(sw.dt)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    has_rai_sh = (sw.updraft.τ_sh > z) | (sw.updraft.τ_sno_sh > z)
    has_sno_sh = sw.updraft.τ_sno_sh > z
    if !(
        (ρql_k == z) &
        (ρqi_k == z) &
        (ρqr_k == z) &
        (ρqs_k == z) &
        (ρqt_old >= z) &
        (sum(F_mass_in_1) <= z) &
        (sum(F_mass_in_0) <= z) &
        !(
            (has_rai_sh & ((edmf_fvs.ρq_sh_fv[k] != z) | (F_sh_in > z))) |
            (has_sno_sh & ((edmf_fvs.ρq_sno_sh_fv[k] != z) | (F_sno_sh_in > z)))
        )
    )
        return (false, z4, z4)
    end
    w1_empty = sub_m.has_updraft ? _empty_fall_speeds_1m(sw.vc, sub_m.ρ1_k) : z4
    w0_empty = _empty_fall_speeds_1m(sw.vc, ρ_old)
    if !((w0_empty[3] <= z) && (w0_empty[4] <= z))
        return (false, w1_empty, w0_empty)
    end
    sgs_m_k = HasSGS ? pre_col.ᶜsgs_moments[k] : nothing
    TT_k = HasSGS ? pre_col.ᶜT′T′[k] : nothing
    is_inert = _is_inert_cell_1m_edmfx_core(
        sw,
        ρ_old,
        ρqt_old,
        ρa1_k_raw,
        sub_m,
        up_fvs.qt1_fv[k],
        up_fvs.ql1_fv[k],
        up_fvs.qi1_fv[k],
        up_fvs.qr1_fv[k],
        up_fvs.qs1_fv[k],
        edmf_fvs.T1_fv[k],
        edmf_fvs.T0_env_fv[k],
        edmf_fvs.p_fv[k],
        sgs_m_k,
        TT_k,
        w1_empty,
    )
    return (is_inert, w1_empty, w0_empty)
end

Base.@propagate_inbounds @inline function _draft_uvw_at_cell(uₕ_k, u31_fv, k::Int, lg_k)
    return Geometry.UVWVector(uₕ_k, lg_k) +
           Geometry.UVWVector((u31_fv[k] + u31_fv[k + 1]) / 2, lg_k)
end

@inline function _idle_updraft_step(
    q1_0::SA.SVector{4, FT},
    ρa1_new_eff::FT,
    qt1_new_eff::FT,
    ρe1_post::FT,
) where {FT}
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    return (;
        F_mass_out_1 = z4,
        F_hΦ_out_1 = z,
        F_K_out_1 = z,
        w1_k = z4,
        q̄1 = SA.SVector{4, FT}(z, z, q1_0[3], q1_0[4]),
        q1_ode = q1_0,
        ρa1_new_eff,
        qt1_new_eff,
        ρe1_post,
    )
end

# Exact fast-path test for an inert updraft whose entry projection did not alter
# its stored state, with zero inflow and zero empty fall speeds.
Base.@propagate_inbounds @inline function _is_updraft_fast_dry(
    sw::Coupled1MColumnSweep{true},
    up_fvs,
    k::Int,
    ρa1_k_raw,
    sub_m,
    T1_0,
    qt1_0,
    q1_0,
    F_in_1,
    FhΦ_1,
)
    FT = typeof(sw.dt)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    return _has_zero_empty_fall_speeds(sw.vc) &&
           (FhΦ_1 == z) &&
           (ρa1_k_raw == sub_m.ρa1_old) &&
           (up_fvs.qt1_fv[k] == qt1_0) &&
           (up_fvs.ql1_fv[k] == q1_0[1]) &&
           (up_fvs.qi1_fv[k] == q1_0[2]) &&
           (up_fvs.qr1_fv[k] == q1_0[3]) &&
           (up_fvs.qs1_fv[k] == q1_0[4]) &&
           _is_inert_cell_1m(
               sw.updraft.mp_up,
               sw.tps,
               sub_m.ρ1_k,
               T1_0,
               qt1_0,
               q1_0,
               F_in_1,
               z4,
           )
end

# Project updraft and environment water pools at cell `k` of a 1M EDMFX sweep.
Base.@propagate_inbounds @inline function _edmfx_entry_pools(
    up,
    ρ_old::FT,
    ρqt_old::FT,
    ρq_k::SA.SVector{4, FT},
    ρq_gs_pos::SA.SVector{4, FT},
    ρa1_k_raw::FT,
    sub_m,
    up_fvs,
    k::Int,
) where {FT}
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    qt_gs_pos = max(z, ρqt_old)
    if ρa1_k_raw == z
        inv_ρ_old = one(FT) / max(ρ_old, eps(FT))
        q0_env = ρq_gs_pos .* inv_ρ_old
        qt0_env = max(sum(q0_env), qt_gs_pos * inv_ρ_old)
        return (z, z4, q0_env, qt0_env)
    end
    qt1_k = up_fvs.qt1_fv[k]
    ql1_k = up_fvs.ql1_fv[k]
    qi1_k = up_fvs.qi1_fv[k]
    qr1_k = up_fvs.qr1_fv[k]
    qs1_k = up_fvs.qs1_fv[k]
    qt1_0, q1_0 = _sweep_updraft_entry_pools(
        sub_m.ρa1_old,
        qt_gs_pos,
        qt1_k,
        SA.SVector{4, FT}(ql1_k, qi1_k, qr1_k, qs1_k),
        ρq_gs_pos,
    )
    sgsʲs_k = ((;
        ρa = ρa1_k_raw,
        q_tot = qt1_k,
        q_lcl = ql1_k,
        q_icl = qi1_k,
        q_rai = qr1_k,
        q_sno = qs1_k,
    ),)
    ρa⁰_k = ρa⁰(ρ_old, sgsʲs_k, up.turbconv_model)
    q0_env, qt0_env = _sweep_environment_water_pools(
        sgsʲs_k,
        up.turbconv_model,
        ρ_old,
        ρa⁰_k,
        sub_m.ρa1_old,
        sub_m.ρa0_old,
        ρq_k,
        ρq_gs_pos,
        q1_0,
        ρqt_old,
        qt_gs_pos,
        qt1_0,
    )
    return (qt1_0, q1_0, q0_env, qt0_env)
end

# Environment vertical velocity passed to microphysics autoconversion.
Base.@propagate_inbounds @inline function _edmfx_env_acnv_velocity(
    sw::Coupled1MColumnSweep{true, HasSGS, HasPrecipFrac, EnvAcnvVelMode},
    pre_col,
    edmf_fvs,
    uₕ_k,
    lg_k,
    k::Int,
    ρa1_k_raw::FT,
    sub_m,
    q0_env::SA.SVector{4, FT},
    uvw0,
) where {HasSGS, HasPrecipFrac, EnvAcnvVelMode, FT}
    z = zero(FT)
    if EnvAcnvVelMode === :depth
        return edmf_fvs.w0_mp_fv[k]
    elseif EnvAcnvVelMode === :updraft && ((q0_env[1] > z) | (q0_env[2] > z))
        up = sw.updraft
        sgs_m0 = pre_col.ᶜsgs_moments[k]
        f_neq0 = env_detrained_condensate_fraction(
            q0_env[1],
            q0_env[2],
            FT(sgs_m0.sigma_S),
            FT(sgs_m0.λ_eq),
        )
        a1_pos = sub_m.has_updraft ? max(z, draft_area(ρa1_k_raw, sub_m.ρ1_k)) : z
        w1_pos =
            sub_m.has_updraft ?
            max(z, _draft_uvw_at_cell(uₕ_k, edmf_fvs.u31_fv, k, lg_k).w) : z
        w_up0 = (a1_pos * w1_pos) / max(a1_pos, up.a_min)
        return env_autoconversion_velocity(uvw0.w, w_up0, f_neq0, up.c_w, up.w_d)
    end
    return uvw0.w
end

# Advance the updraft subdomain in cell `k` of a 1M EDMFX sweep, updating the
# updraft prognostics and caches in place.
Base.@propagate_inbounds @inline function _step_updraft_1m!(
    sw::Coupled1MColumnSweep{true},
    up_fvs,
    edmf_fvs,
    uₕ_k,
    k::Int,
    ρa1_k_raw,
    sub_m,
    qt1_0,
    q1_0,
    F_in_1,
    FhΦ_1,
    w_above_1,
    lg_k,
    Φ_k,
    V_k,
    dz_eff,
    inv_dz,
)
    FT = typeof(sw.dt)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    if !sub_m.has_updraft
        _set4!(edmf_fvs.w1_fvs, k, z4)
        return _idle_updraft_step(q1_0, z, z, z)
    end
    tps = sw.tps
    up = sw.updraft
    uvw1 = _draft_uvw_at_cell(uₕ_k, edmf_fvs.u31_fv, k, lg_k)
    T1_0 = edmf_fvs.T1_fv[k]
    # Exact fast path: an inert updraft whose entry projection leaves the stored
    # state unchanged needs only `ρe1_post` for the grid-mean energy balance.
    if _is_updraft_fast_dry(
        sw, up_fvs, k, ρa1_k_raw, sub_m, T1_0, qt1_0, q1_0, F_in_1, FhΦ_1,
    )
        e_int1_post = TD.internal_energy(tps, T1_0, qt1_0, q1_0[3], q1_0[4])
        ρe1_post = sub_m.ρa1_old * (e_int1_post + norm_sqr(uvw1) / 2 + Φ_k)
        return _idle_updraft_step(q1_0, sub_m.ρa1_old, qt1_0, ρe1_post)
    end
    constraint = MS.FixedPressureEnthalpy()
    uniform = Concentrated(one(FT))
    S_in_1 = F_in_1 .* (one(FT) / (sub_m.ρa1_old * V_k))
    # Fall speeds and the cell solve use the same updraft process mask.
    fall1 = _fall_speeds_1m(
        constraint,
        up.mp_up,
        tps,
        sw.vc,
        sub_m.ρ1_k,
        T1_0,
        uvw1.w,
        qt1_0,
        q1_0,
        S_in_1,
        w_above_1,
        dz_eff,
        sw.dt,
        uniform,
        uniform,
    )
    w1_k = fall1.w
    res1 = _cell_step_1m(
        constraint,
        up.mp_up,
        tps,
        sub_m.ρ1_k,
        T1_0,
        uvw1.w,
        qt1_0,
        q1_0,
        S_in_1,
        w1_k .* inv_dz,
        sw.dt,
    )
    q1_ode = res1.q_new
    c1 = _commit_updraft_step!(
        tps,
        up_fvs,
        edmf_fvs,
        k,
        sub_m.ρa1_old,
        qt1_0,
        q1_ode,
        res1.q_out,
        F_in_1,
        FhΦ_1,
        w1_k,
        uvw1,
        edmf_fvs.p_fv[k],
        Φ_k,
        V_k,
        sw.dt,
    )
    _set4!(edmf_fvs.w1_fvs, k, w1_k)
    return (;
        c1.F_mass_out_1,
        c1.F_hΦ_out_1,
        c1.F_K_out_1,
        w1_k,
        q̄1 = fall1.q̄,
        q1_ode,
        c1.ρa1_new_eff,
        c1.qt1_new_eff,
        c1.ρe1_post,
    )
end

# Finite-speed causal protected rain-shaft step inside a cloudy convective cell.
# Keeps shaft rain at saturation when `ε_sh == 0` (zero extra `CM1` calls) and
# allows bounded partial evaporation at blended humidity when `ε_sh > 0`.
@noinline function _step_rain_shaft_1m(
    mp,
    tps,
    vc::VelocityConfig1M,
    ρ0_env::FT,
    T0_env::FT,
    ρa0_old::FT,
    q_vap0::FT,
    ρq_sh_0::FT,
    Δm_exp::FT,
    F_sh_in::FT,
    w_sh_above::FT,
    a_sh::FT,
    ε_sh::FT,
    dz_eff::FT,
    inv_dz::FT,
    V_k::FT,
    dt::FT,
) where {FT <: AbstractFloat}
    z = zero(FT)
    ρq_sh_start = ρq_sh_0 + Δm_exp
    if (ρq_sh_start <= z) & (F_sh_in <= z)
        return (; ρq_sh_new = z, F_sh_out = z, w_sh_k = z, q̄_sh = z, E_sh = z)
    end
    inv_ρ0 = one(FT) / ρ0_env
    q_sh_start = ρq_sh_start * inv_ρ0
    S_sh_in = F_sh_in * (inv_ρ0 / V_k)
    w_sh_k, q̄_sh = _two_step_sedimentation_velocity(
        _terminal_velocity_1m_rain,
        vc,
        ρ0_env,
        q_sh_start,
        S_sh_in,
        w_sh_above,
        dz_eff,
        dt,
        Concentrated(inv(a_sh)),
    )
    D_evap_sh = z
    evap_opt = mp.processes.rain_condensation_evaporation
    if (ε_sh > z) && (q̄_sh > z) && !isnothing(evap_opt)
        q_sat0 = TD.q_vap_saturation(tps, T0_env, ρ0_env, TD.Liquid())
        if q_vap0 < q_sat0
            q_vap_sh = muladd(-ε_sh, q_sat0 - q_vap0, q_sat0)
            q_rai_sh = q̄_sh / a_sh
            micro_sh = (;
                q_tot = q_vap_sh + q_rai_sh,
                q_lcl = z,
                q_icl = z,
                q_rai = q_rai_sh,
                q_sno = z,
            )
            thermo_sh = (; ρ = ρ0_env, T = T0_env)
            evap_rate = max(
                z,
                -CM1.conv_q_rai_to_q_vap(evap_opt, mp, tps, micro_sh, thermo_sh),
            )
            D_evap_raw = evap_rate / max(q_rai_sh, floatmin(FT))
            D_evap_cap =
                (ρa0_old * (q_sat0 - q_vap0)) / max(ρ0_env * q̄_sh * dt, floatmin(FT))
            D_evap_sh = min(D_evap_raw, D_evap_cap)
        end
    end
    D_sed_sh = w_sh_k * inv_dz
    st = _exponential_sedimentation_step(
        q_sh_start, S_sh_in * dt, (D_sed_sh + D_evap_sh) * dt,
    )
    ρq_sh_new = max(z, ρ0_env * st.x_new)
    F_sh_out = max(z, (ρ0_env * V_k) * (D_sed_sh * st.x_mean))
    E_sh = max(z, ρ0_env * (D_evap_sh * st.x_mean))
    return (; ρq_sh_new, F_sh_out, w_sh_k, q̄_sh, E_sh)
end

# Finite-speed causal protected snow-shaft step inside a cloudy convective cell.
# Advances protected snow against competing sedimentation, bounded sublimation
# (for `T0_env <= T_freeze`, `ε_sno_sh > 0`), and thermally capped causal
# melting into the protected rain shaft (for `T0_env > T_freeze`). Kept
# `@noinline` to keep `_coupled_1m_sweep!` register pressure under `maxregs = 128`.
@noinline function _step_snow_shaft_1m(
    mp,
    tps,
    vc::VelocityConfig1M,
    ρ0_env::FT,
    T0_env::FT,
    ρa0_old::FT,
    q_vap0::FT,
    c_v0::FT,
    ρq_sno_sh_0::FT,
    Δm_exp_s::FT,
    F_sno_sh_in::FT,
    w_sno_sh_above::FT,
    a_sh::FT,
    ε_sno_sh::FT,
    dz_eff::FT,
    inv_dz::FT,
    V_k::FT,
    dt::FT,
) where {FT <: AbstractFloat}
    z = zero(FT)
    ρq_s_start = ρq_sno_sh_0 + Δm_exp_s
    if (ρq_s_start <= z) & (F_sno_sh_in <= z)
        return (;
            ρq_sno_sh_new = z,
            F_sno_sh_out = z,
            w_sno_sh_k = z,
            q̄_sno_sh = z,
            E_sno_sh = z,
            Δm_melt = z,
        )
    end
    inv_ρ0 = one(FT) / ρ0_env
    q_s_start = ρq_s_start * inv_ρ0
    S_s_in = F_sno_sh_in * (inv_ρ0 / V_k)
    w_sno_sh_k, q̄_sno_sh = _two_step_sedimentation_velocity(
        _terminal_velocity_1m_snow,
        vc,
        ρ0_env,
        q_s_start,
        S_s_in,
        w_sno_sh_above,
        dz_eff,
        dt,
        Concentrated(inv(a_sh)),
    )
    T_freeze = FT(TD.Parameters.T_freeze(tps))
    q_floor = max(FT(TD.Parameters.q_min(tps)), floatmin(FT))
    D_subl_sh = z
    subl_opt = mp.processes.snow_deposition_sublimation
    if (ε_sno_sh > z) &&
       (T0_env <= T_freeze) &&
       (q̄_sno_sh > ϵ_numerics(FT)) &&
       !isnothing(subl_opt)
        q_sat_i0 = TD.q_vap_saturation(tps, T0_env, ρ0_env, TD.Ice())
        if q_vap0 < q_sat_i0
            q_vap_sh = muladd(-ε_sno_sh, q_sat_i0 - q_vap0, q_sat_i0)
            q_sno_sh = q̄_sno_sh / a_sh
            micro_sh = (;
                q_tot = q_vap_sh + q_sno_sh,
                q_lcl = z,
                q_icl = z,
                q_rai = z,
                q_sno = q_sno_sh,
            )
            thermo_sh = (; ρ = ρ0_env, T = T0_env)
            subl_rate = max(
                z,
                -FT(CM1.conv_q_sno_to_q_vap(subl_opt, mp, tps, micro_sh, thermo_sh)),
            )
            D_subl_raw = subl_rate / max(q_sno_sh, q_floor)
            D_subl_cap =
                (ρa0_old * (q_sat_i0 - q_vap0)) /
                max(ρ0_env * q̄_sno_sh * dt, floatmin(FT))
            D_subl_sh = min(D_subl_raw, D_subl_cap)
        end
    end
    D_melt_sh = z
    melt_opt = mp.processes.snow_melt
    if (T0_env > T_freeze) && (q̄_sno_sh > ϵ_numerics(FT)) && !isnothing(melt_opt)
        q_sno_sh = q̄_sno_sh / a_sh
        micro_m = (;
            q_tot = q_vap0 + q_sno_sh,
            q_lcl = z,
            q_icl = z,
            q_rai = z,
            q_sno = q_sno_sh,
        )
        thermo_m = (; ρ = ρ0_env, T = T0_env)
        melt_rate = max(
            z,
            FT(CM1.conv_q_sno_to_q_rai(melt_opt, mp, tps, micro_m, thermo_m)),
        )
        D_melt_raw = melt_rate / max(q_sno_sh, q_floor)
        L_f = TD.latent_heat_fusion(tps, T0_env)
        D_melt_cap =
            (ρa0_old * c_v0 * (T0_env - T_freeze)) /
            max(ρ0_env * q̄_sno_sh * L_f * dt, floatmin(FT))
        D_melt_sh = min(D_melt_raw, D_melt_cap)
    end
    D_sed_sh = w_sno_sh_k * inv_dz
    st = _exponential_sedimentation_step(
        q_s_start, S_s_in * dt, (D_sed_sh + D_subl_sh + D_melt_sh) * dt,
    )
    ρq_sno_sh_new = max(z, ρ0_env * st.x_new)
    F_sno_sh_out = max(z, (ρ0_env * V_k) * (D_sed_sh * st.x_mean))
    E_sno_sh = max(z, ρ0_env * (D_subl_sh * st.x_mean))
    Δm_melt = max(z, ρ0_env * (D_melt_sh * st.x_mean * dt))
    return (; ρq_sno_sh_new, F_sno_sh_out, w_sno_sh_k, q̄_sno_sh, E_sno_sh, Δm_melt)
end

@inline (sw::Coupled1MColumnSweep{false})(Yc_col, geom_col, pre_col, sfc_col) =
    _coupled_1m_sweep!(sw, Yc_col, geom_col, pre_col, nothing, sfc_col)

@inline (sw::Coupled1MColumnSweep{true})(
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
) = _coupled_1m_sweep!(sw, Yc_col, geom_col, pre_col, edmf_col, sfc_col)

@inline function _coupled_1m_sweep!(
    sw::Coupled1MColumnSweep{HasUpdraft, HasSGS, HasPrecipFrac, EnvAcnvVelMode},
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
    k_start::Int = column_length(Yc_col.ρ),
) where {HasUpdraft, HasSGS, HasPrecipFrac, EnvAcnvVelMode}
    FT = typeof(sw.dt)
    tps = sw.tps
    constraint = MS.FixedDensityEnergy()

    ρ_fv = Yc_col.ρ
    ρe_fv = Yc_col.ρe_tot
    ρqt_fv = Yc_col.ρq_tot
    ρql_fv = Yc_col.ρq_lcl
    ρqi_fv = Yc_col.ρq_icl
    ρqr_fv = Yc_col.ρq_rai
    ρqs_fv = Yc_col.ρq_sno
    ρq_fvs = (ρql_fv, ρqi_fv, ρqr_fv, ρqs_fv)

    lg_fv = geom_col.ᶜlg
    flg_fv = geom_col.ᶠlg
    dξ_fv = geom_col.ᶠ∂ξ³∂x³
    Φ_fv = geom_col.ᶜΦ

    w_fvs = (pre_col.ᶜwₗ, pre_col.ᶜwᵢ, pre_col.ᶜwᵣ, pre_col.ᶜwₛ)

    u_fv = HasUpdraft ? nothing : pre_col.ᶜu
    up_fvs = if HasUpdraft
        sgs1 = Yc_col.sgsʲs.:(1)
        (;
            ρa1_fv = sgs1.ρa,
            mse1_fv = sgs1.mse,
            qt1_fv = sgs1.q_tot,
            ql1_fv = sgs1.q_lcl,
            qi1_fv = sgs1.q_icl,
            qr1_fv = sgs1.q_rai,
            qs1_fv = sgs1.q_sno,
            q1_fvs = (sgs1.q_lcl, sgs1.q_icl, sgs1.q_rai, sgs1.q_sno),
            passive1_fvs = _passive_updraft_field_values(sgs1, sw.updraft.passive_names),
        )
    else
        nothing
    end
    edmf_fvs = if HasUpdraft
        w0_mp_tuple =
            EnvAcnvVelMode === :depth ? (; w0_mp_fv = edmf_col.ᶜw⁰_mp) : (;)
        (;
            ρ1_fv = edmf_col.ᶜρ¹,
            T1_fv = edmf_col.ᶜT¹,
            u31_fv = edmf_col.ᶠu₃¹,
            w1_fvs = (edmf_col.ᶜwₗ¹, edmf_col.ᶜwᵢ¹, edmf_col.ᶜwᵣ¹, edmf_col.ᶜwₛ¹),
            T0_env_fv = edmf_col.ᶜT⁰,
            p_fv = edmf_col.ᶜp,
            u0_fv = edmf_col.ᶜu⁰,
            ρq_sh_fv = edmf_col.ᶜρq_rai_sh,
            ρq_sno_sh_fv = edmf_col.ᶜρq_sno_sh,
            P_sno_sh_fv = edmf_col.ᶜP_sno_sh,
            E_rai_sub_fv = edmf_col.ᶜE_rai_sub,
            S_rai_env_fv = edmf_col.ᶜS_rai_env,
            w0_mp_tuple...,
        )
    else
        nothing
    end
    uₕ_fv = HasUpdraft ? Yc_col.uₕ : nothing

    nz = column_length(Yc_col.ρ)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})

    F_mass_in_0 = z4
    F_e_in_0 = z
    w_above_0 = z4
    a_p_above = z

    F_mass_in_1 = HasUpdraft ? z4 : nothing
    F_hΦ_in_1 = HasUpdraft ? z : nothing
    F_K_in_1 = HasUpdraft ? z : nothing
    F_K_in_0 = HasUpdraft ? z : nothing
    w_above_1 = HasUpdraft ? z4 : nothing
    a1_above = HasUpdraft ? z : nothing
    has_rain_exp = HasUpdraft && (sw.updraft.τ_sh > z)
    has_snow_shaft = HasUpdraft && (sw.updraft.τ_sno_sh > z)
    has_rain_shaft = has_rain_exp || has_snow_shaft
    F_sh_in = HasUpdraft ? z : nothing
    F_e_sh_in = HasUpdraft ? z : nothing
    w_sh_above = HasUpdraft ? z : nothing
    F_sno_sh_in = HasUpdraft ? z : nothing
    F_e_sno_sh_in = HasUpdraft ? z : nothing
    w_sno_sh_above = HasUpdraft ? z : nothing

    @inbounds for step_idx in 0:(k_start - 1)
        k = k_start - step_idx
        ρ_old = ρ_fv[k]
        ρqt_old = ρqt_fv[k]
        ρql_k = ρql_fv[k]
        ρqi_k = ρqi_fv[k]
        ρqr_k = ρqr_fv[k]
        ρqs_k = ρqs_fv[k]

        if HasUpdraft
            ρa1_k_raw = up_fvs.ρa1_fv[k]
            sub_m = _sweep_subdomain_masses(ρ_old, ρa1_k_raw, edmf_fvs.ρ1_fv[k])
            # Fast exit for dry, condensate-free cells with no inflow from above.
            is_inert, w1_empty, w0_empty = _check_inert_cell_1m_edmfx(
                sw, pre_col, up_fvs, edmf_fvs, k,
                ρ_old, ρqt_old, ρql_k, ρqi_k, ρqr_k, ρqs_k,
                ρa1_k_raw, sub_m, F_mass_in_1, F_mass_in_0, F_sh_in, F_sno_sh_in,
            )
            if is_inert
                zero_empty_w = _has_zero_empty_fall_speeds(sw.vc)
                if !zero_empty_w
                    _set4!(edmf_fvs.w1_fvs, k, w1_empty)
                    _set4!(w_fvs, k, w0_empty)
                    if HasPrecipFrac
                        pre_col.ᶜprecip_frac[k] = z
                    end
                end
                if has_snow_shaft
                    edmf_fvs.P_sno_sh_fv[k] = z
                end
                F_mass_in_1 = z4
                F_mass_in_0 = z4
                F_hΦ_in_1 = z
                F_K_in_1 = z
                F_e_in_0 = z
                F_K_in_0 = z
                w_above_1 = w1_empty
                w_above_0 = w0_empty
                a1_above = sub_m.a1_eff
                a_p_above = z
                F_sh_in = z
                F_e_sh_in = z
                w_sh_above = z
                F_sno_sh_in = z
                F_e_sno_sh_in = z
                w_sno_sh_above = z
                if k == 1 && !zero_empty_w
                    _write_surface!(sfc_col, (z, z, z))
                end
                continue
            end
        end

        ρe_old = ρe_fv[k]
        Φ_k = Φ_fv[k]
        lg_k = lg_fv[k]
        V_k = lg_k.J
        A_bot = flg_fv[k].J * dξ_fv[k]
        dz_eff = V_k / max(A_bot, floatmin(FT))
        inv_dz = one(FT) / max(dz_eff, floatmin(FT))
        is_top = k == nz

        if HasUpdraft
            up = sw.updraft
            ρq_k = SA.SVector{4, FT}(ρql_k, ρqi_k, ρqr_k, ρqs_k)
            ρq_gs_pos = max.(z, ρq_k)
            qt1_0, q1_0, q0_env, qt0_env = _edmfx_entry_pools(
                up, ρ_old, ρqt_old, ρq_k, ρq_gs_pos, ρa1_k_raw, sub_m,
                up_fvs, k,
            )

            # Lateral redistribution across the tilted updraft boundary at face
            # `k + ½`.
            transfer = _shaft_transfer_fractions(a1_above, sub_m.a1_eff)
            F_in_1 = _shaft_into_updraft(F_mass_in_1, F_mass_in_0, transfer)
            F_in_0 = _shaft_into_environment(F_mass_in_1, F_mass_in_0, transfer)
            FhΦ_1 = _shaft_into_updraft(F_hΦ_in_1, F_e_in_0, transfer)

            uₕ_k = uₕ_fv[k]
            up_res = _step_updraft_1m!(
                sw, up_fvs, edmf_fvs, uₕ_k, k, ρa1_k_raw, sub_m, qt1_0, q1_0,
                F_in_1, FhΦ_1, w_above_1, lg_k, Φ_k, V_k, dz_eff, inv_dz,
            )

            uvw0 = Geometry.UVWVector(edmf_fvs.u0_fv[k], lg_k)
            T0_env = edmf_fvs.T0_env_fv[k]
            ρ0_env = max(
                eps(FT),
                TD.air_density(
                    tps,
                    T0_env,
                    edmf_fvs.p_fv[k],
                    qt0_env,
                    q0_env[1] + q0_env[3],
                    q0_env[2] + q0_env[4],
                ),
            )
            ρa0_old = sub_m.ρa0_old
            w_mp0 = _edmfx_env_acnv_velocity(
                sw, pre_col, edmf_fvs, uₕ_k, lg_k, k, ρa1_k_raw, sub_m,
                q0_env, uvw0,
            )
            q1_ode_eff = up_res.q1_ode
            ρa1_new_eff = up_res.ρa1_new_eff
            qt1_new_eff = up_res.qt1_new_eff
            ρe1_post = up_res.ρe1_post
            ρq_sh_0 = z
            ρq_sh_new = z
            F_sh_out = z
            w_sh_k = z
            q̄_sh = z
            E_sh = z
            ρq_sno_sh_0 = z
            ρq_sno_sh_new = z
            F_sno_sh_out = z
            w_sno_sh_k = z
            q̄_sno_sh = z
            Δm_melt_sh = z
            in_conv_cloud = false
            if has_rain_shaft
                in_conv_cloud =
                    sub_m.has_updraft && (up_res.q1_ode[1] + up_res.q1_ode[2] > FT(1e-5))
                if in_conv_cloud
                    uvw1 = _draft_uvw_at_cell(uₕ_k, edmf_fvs.u31_fv, k, lg_k)
                    if has_snow_shaft
                        exp_res = _export_updraft_precip_to_shaft!(
                            tps, up_fvs, edmf_fvs, k, sub_m.ρa1_old, up_res,
                            uvw1, edmf_fvs.p_fv[k], Φ_k, sw.dt,
                            up.τ_sh, up.τ_sno_sh, up.c_w_sh,
                        )
                        Δm_exp_r = exp_res.Δm_exp_r
                        Δm_exp_s = exp_res.Δm_exp_s
                        q1_ode_eff = exp_res.q1_ode
                        ρa1_new_eff = exp_res.ρa1_new_eff
                        qt1_new_eff = exp_res.qt1_new_eff
                        ρe1_post = exp_res.ρe1_post
                    else
                        exp_res = _export_updraft_rain_to_shaft!(
                            tps, up_fvs, edmf_fvs, k, sub_m.ρa1_old, up_res,
                            uvw1, edmf_fvs.p_fv[k], Φ_k, sw.dt,
                            up.τ_sh, up.c_w_sh,
                        )
                        Δm_exp_r = exp_res.Δm_exp
                        Δm_exp_s = z
                        q1_ode_eff = exp_res.q1_ode
                        ρa1_new_eff = exp_res.ρa1_new_eff
                        qt1_new_eff = exp_res.qt1_new_eff
                        ρe1_post = exp_res.ρe1_post
                    end
                    q_vap0 = max(z, qt0_env - sum(q0_env))
                    c_v0 =
                        has_snow_shaft ?
                        _heat_capacity(
                            constraint,
                            tps,
                            max(z, qt0_env),
                            q0_env[1] + q0_env[3],
                            q0_env[2] + q0_env[4],
                        ) : z
                    ρq_sh_0 = clamp(edmf_fvs.ρq_sh_fv[k], z, ρa0_old * q0_env[3])
                    if ρq_sh_0 > z
                        q_sh_0 = ρq_sh_0 / ρa0_old
                        q0_env = SA.SVector{4, FT}(
                            q0_env[1], q0_env[2], max(z, q0_env[3] - q_sh_0), q0_env[4],
                        )
                        qt0_env = max(sum(q0_env), qt0_env - q_sh_0)
                    end
                    if has_snow_shaft
                        ρq_sno_sh_0 =
                            clamp(edmf_fvs.ρq_sno_sh_fv[k], z, ρa0_old * q0_env[4])
                        if ρq_sno_sh_0 > z
                            q_sno_sh_0 = ρq_sno_sh_0 / ρa0_old
                            q0_env = SA.SVector{4, FT}(
                                q0_env[1],
                                q0_env[2],
                                q0_env[3],
                                max(z, q0_env[4] - q_sno_sh_0),
                            )
                            qt0_env = max(sum(q0_env), qt0_env - q_sno_sh_0)
                        end
                    end
                    a_sh = clamp(
                        max(sub_m.a1_eff, sw.sgs_opts.precip_frac_floor),
                        FT(0.05),
                        one(FT),
                    )
                    if has_snow_shaft
                        sno_res = _step_snow_shaft_1m(
                            sw.mp, tps, sw.vc, ρ0_env, T0_env, ρa0_old, q_vap0,
                            c_v0, ρq_sno_sh_0, Δm_exp_s, F_sno_sh_in,
                            w_sno_sh_above, a_sh, up.ε_sno_sh,
                            dz_eff, inv_dz, V_k, sw.dt,
                        )
                        ρq_sno_sh_new = sno_res.ρq_sno_sh_new
                        F_sno_sh_out = sno_res.F_sno_sh_out
                        w_sno_sh_k = sno_res.w_sno_sh_k
                        q̄_sno_sh = sno_res.q̄_sno_sh
                        Δm_melt_sh = sno_res.Δm_melt
                        edmf_fvs.P_sno_sh_fv[k] =
                            F_sno_sh_out / max(A_bot, floatmin(FT))
                    end
                    Δm_rai_in =
                        (has_snow_shaft && Δm_melt_sh > z) ?
                        Δm_exp_r + Δm_melt_sh : Δm_exp_r
                    sh_res = _step_rain_shaft_1m(
                        sw.mp, tps, sw.vc, ρ0_env, T0_env, ρa0_old, q_vap0,
                        ρq_sh_0, Δm_rai_in, F_sh_in, w_sh_above, a_sh,
                        up.ε_sh, dz_eff, inv_dz, V_k, sw.dt,
                    )
                    ρq_sh_new = sh_res.ρq_sh_new
                    F_sh_out = sh_res.F_sh_out
                    w_sh_k = sh_res.w_sh_k
                    q̄_sh = sh_res.q̄_sh
                    E_sh = sh_res.E_sh
                else
                    if F_sh_in > z
                        F_in_0 = SA.SVector{4, FT}(
                            F_in_0[1], F_in_0[2], F_in_0[3] + F_sh_in, F_in_0[4],
                        )
                        w_above_0 = SA.SVector{4, FT}(
                            w_above_0[1],
                            w_above_0[2],
                            max(w_above_0[3], w_sh_above),
                            w_above_0[4],
                        )
                    end
                    edmf_fvs.ρq_sh_fv[k] = z
                    if has_snow_shaft
                        if F_sno_sh_in > z
                            F_in_0 = SA.SVector{4, FT}(
                                F_in_0[1],
                                F_in_0[2],
                                F_in_0[3],
                                F_in_0[4] + F_sno_sh_in,
                            )
                            w_above_0 = SA.SVector{4, FT}(
                                w_above_0[1],
                                w_above_0[2],
                                w_above_0[3],
                                max(w_above_0[4], w_sno_sh_above),
                            )
                        end
                        edmf_fvs.ρq_sno_sh_fv[k] = z
                        edmf_fvs.P_sno_sh_fv[k] = z
                    end
                end
            end
        else
            inv_ρ_old = one(FT) / ρ_old
            qt0_env = ρqt_old * inv_ρ_old
            uvw0 = Geometry.UVWVector(u_fv[k], lg_k)
            thermo0 = _grid_mean_cell_thermo(
                tps, ρe_old, inv_ρ_old, uvw0, Φ_k, qt0_env,
                ρql_k, ρqi_k, ρqr_k, ρqs_k,
            )
            q0_env = thermo0.q
            T0_env = thermo0.T
            ρ0_env = ρ_old
            ρa0_old = ρ_old
            w_mp0 = uvw0.w
            F_in_0 = F_mass_in_0
        end

        S_in_0 = F_in_0 .* (one(FT) / (ρa0_old * V_k))
        (; a_p_cand, cloud_place, precip_place) =
            _subgrid_placements_1m(sw, pre_col, k, is_top, a_p_above)
        fall0 = _fall_speeds_1m(
            constraint,
            sw.mp,
            tps,
            sw.vc,
            ρ0_env,
            T0_env,
            w_mp0,
            qt0_env,
            q0_env,
            S_in_0,
            w_above_0,
            dz_eff,
            sw.dt,
            cloud_place,
            precip_place,
            Val(true),
        )
        w0_k = fall0.w
        q̄0 = fall0.q̄
        q̄_precip = if HasUpdraft
            q_p_num =
                ρa0_old * (q̄0[3] + q̄0[4]) +
                sub_m.ρa1_old * (up_res.q̄1[3] + up_res.q̄1[4]) +
                (q̄_sh > z ? ρ0_env * q̄_sh : z)
            if q̄_sno_sh > z
                q_p_num += ρ0_env * q̄_sno_sh
            end
            q_p_num / max(ρ_old, floatmin(FT))
        else
            q̄0[3] + q̄0[4]
        end
        a_p_k = _set_precip_fraction!(sw, pre_col, k, q̄_precip, a_p_cand)

        res0 = _sweep_cell_step_1m(
            sw,
            constraint,
            pre_col,
            k,
            ρ0_env,
            T0_env,
            w_mp0,
            qt0_env,
            q0_env,
            S_in_0,
            w0_k .* inv_dz,
            a_p_k,
        )
        q0_ode = res0.q_new
        q0_out = res0.q_out

        scale_0 = (ρa0_old * V_k) / max(sw.dt, floatmin(FT))
        F_mass_out_0 = q0_out .* scale_0

        if HasUpdraft
            # Realized non-updraft rain microphysical source [kg m⁻³ s⁻¹]
            # (pre-budget-cap; includes SGS quadrature & shaft-area placement).
            S_rai_env =
                (ρa0_old / max(sw.dt, floatmin(FT))) * (
                    (q0_ode[3] - q0_env[3]) + (q0_out[3] - S_in_0[3] * sw.dt)
                )
            warm_clear_env =
                (T0_env > FT(TD.Parameters.T_freeze(tps))) &
                (q0_env[1] <= z) &
                (q0_env[2] <= z) &
                (q0_env[4] <= z) &
                (q0_ode[1] <= z) &
                (q0_ode[2] <= z) &
                (q0_ode[4] <= z) &
                (q0_out[1] <= z) &
                (q0_out[2] <= z) &
                (q0_out[4] <= z) &
                (F_in_0[1] <= z) &
                (F_in_0[2] <= z) &
                (F_in_0[4] <= z)
            E_rai_sub = ifelse(warm_clear_env, max(z, -S_rai_env) + E_sh, z)
            edmf_fvs.E_rai_sub_fv[k] =
                muladd(sw.diag_w, E_rai_sub, edmf_fvs.E_rai_sub_fv[k])
            s_rai_tot =
                (has_snow_shaft && Δm_melt_sh > z) ?
                S_rai_env - E_sh + Δm_melt_sh / max(sw.dt, floatmin(FT)) :
                S_rai_env - E_sh
            edmf_fvs.S_rai_env_fv[k] =
                muladd(sw.diag_w, s_rai_tot, edmf_fvs.S_rai_env_fv[k])
            (;
                ρ_new, ρqt_new, ρq_new, ρq_keep, ρe_new, T0_post, F_e_out_0,
                F_K_out_0, F_e_out_1, F_e_out_sh, F_e_out_sno_sh,
            ) = _sweep_grid_mean_update(
                tps,
                ρ_old,
                ρqt_old,
                ρe_old,
                ρq_gs_pos,
                ρa0_old,
                sub_m.ρa1_old,
                q0_env,
                q0_ode,
                q0_out,
                q1_0,
                q1_ode_eff,
                (;
                    mass_1 = F_mass_in_1,
                    mass_0 = F_mass_in_0,
                    hΦ_1 = F_hΦ_in_1,
                    K_1 = F_K_in_1,
                    hΦ_0 = F_e_in_0,
                    K_0 = F_K_in_0,
                ),
                (;
                    mass_1 = up_res.F_mass_out_1,
                    mass_0 = F_mass_out_0,
                    hΦ_1 = up_res.F_hΦ_out_1,
                    K_1 = up_res.F_K_out_1,
                ),
                ρa1_new_eff,
                qt1_new_eff,
                ρe1_post,
                w0_k,
                uvw0,
                Φ_k,
                V_k,
                sw.dt,
                F_sh_in,
                F_sh_out,
                F_e_sh_in,
                ρq_sh_0,
                ρq_sh_new,
                w_sh_k,
                F_sno_sh_in,
                F_sno_sh_out,
                F_e_sno_sh_in,
                ρq_sno_sh_0,
                ρq_sno_sh_new,
                w_sno_sh_k,
            )
            edmf_fvs.T0_env_fv[k] = T0_post
            if in_conv_cloud
                edmf_fvs.ρq_sh_fv[k] = ρq_sh_new * ρq_keep[3]
                if has_snow_shaft
                    edmf_fvs.ρq_sno_sh_fv[k] = ρq_sno_sh_new * ρq_keep[4]
                end
            end
            if sub_m.has_updraft && !all(==(one(FT)), ρq_keep)
                _scale4!(up_fvs.q1_fvs, k, ρq_keep)
            end
            ρw_base =
                (q0_ode .* w0_k) .* ρa0_old +
                (q1_ode_eff .* up_res.w1_k) .* sub_m.ρa1_old
            if ρq_sh_new > z
                ρw_base = ρw_base + SA.SVector{4, FT}(z, z, ρq_sh_new * w_sh_k, z)
            end
            if ρq_sno_sh_new > z
                ρw_base =
                    ρw_base + SA.SVector{4, FT}(z, z, z, ρq_sno_sh_new * w_sno_sh_k)
            end
            ρw_gs = ρw_base .* ρq_keep
            w_empty_gs = _empty_fall_speeds_1m(sw.vc, ρ_new)
            w_gs = grid_mean_fall_speed.(ρw_gs, ρq_new, w_empty_gs)
        else
            Δρ_sed = (sw.dt / V_k) * (sum(F_in_0) - sum(F_mass_out_0))
            ρ_new = ρ_old + Δρ_sed
            ρqt_new = ρqt_old + Δρ_sed
            ρq_new = q0_ode .* ρ_old
            ρqt_cap = max(z, ρqt_new)
            if sum(ρq_new) > ρqt_cap
                ρq_new, _ = _cap_condensate_to_budget(ρq_new, ρqt_cap)
            end
            F_e_out_0 = if sum(q0_out) > z
                _, f_out, _ = _donor_post_microphysics_temperature_and_energy_out(
                    tps,
                    ρ_old,
                    ρe_old,
                    F_e_in_0,
                    V_k,
                    sw.dt,
                    ρ_new,
                    ρqt_new,
                    ρq_new,
                    q0_out,
                    w0_k,
                    uvw0,
                    Φ_k,
                )
                f_out
            else
                z
            end
            ρe_new = ρe_old + (sw.dt / V_k) * (F_e_in_0 - F_e_out_0)
            w_gs = w0_k
        end

        ρ_fv[k] = ρ_new
        ρqt_fv[k] = ρqt_new
        _set4!(ρq_fvs, k, ρq_new)
        ρe_fv[k] = ρe_new

        _set4!(w_fvs, k, w_gs)

        F_mass_in_0 = F_mass_out_0
        w_above_0 = w0_k
        a_p_above = a_p_k
        if HasUpdraft
            F_mass_in_1 = up_res.F_mass_out_1
            F_hΦ_in_1 = up_res.F_hΦ_out_1
            F_K_in_1 = up_res.F_K_out_1
            F_e_in_0 = F_e_out_0 - F_K_out_0
            F_K_in_0 = F_K_out_0
            w_above_1 = up_res.w1_k
            a1_above = sub_m.a1_eff
            F_sh_in = F_sh_out
            F_e_sh_in = F_e_out_sh
            w_sh_above = w_sh_k
            F_sno_sh_in = F_sno_sh_out
            F_e_sno_sh_in = F_e_out_sno_sh
            w_sno_sh_above = w_sno_sh_k
        else
            F_e_in_0 = F_e_out_0
        end

        if k == 1
            F_up_sfc = if HasUpdraft
                f_up_1 =
                    F_sh_out > z ?
                    up_res.F_mass_out_1 + SA.SVector{4, FT}(z, z, F_sh_out, z) :
                    up_res.F_mass_out_1
                F_sno_sh_out > z ?
                f_up_1 + SA.SVector{4, FT}(z, z, z, F_sno_sh_out) : f_up_1
            else
                nothing
            end
            F_mass_sfc = HasUpdraft ? (F_mass_out_0 + F_up_sfc) : F_mass_out_0
            F_e_sfc = if HasUpdraft
                f_e_1 =
                    F_sh_out > z ? F_e_out_0 + F_e_out_1 + F_e_out_sh :
                    F_e_out_0 + F_e_out_1
                F_sno_sh_out > z ? f_e_1 + F_e_out_sno_sh : f_e_1
            else
                F_e_out_0
            end
            _write_surface!(sfc_col, _surface_fluxes(F_mass_sfc, F_e_sfc, A_bot))
            HasUpdraft && _write_surface_partition!(
                sfc_col, F_mass_out_0, F_up_sfc, A_bot,
            )
        end
    end
end

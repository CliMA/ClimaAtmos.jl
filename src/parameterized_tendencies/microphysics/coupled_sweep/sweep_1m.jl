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
    `mp_up`, `passive_names`, `turbconv_model`, `c_w`, `w_d`, `a_min`, and the
    parameters of the protected precipitation shafts (`step_edmfx_precip_shaft!`).
  - `dt`: time step [s].
  - `f_decay`: overlap factor of the precipitation fraction with the cell above.
  - `q_precip_min`: precipitation content above which a cell has a precipitation
    fraction [kg/kg].
  - `cf_floor`: lower bound of the cloud fraction in which sedimenting cloud
    condensate is concentrated; one spreads it over the cell.
"""
struct Coupled1MColumnSweep{
    HasUpdraft,
    HasSGS,
    HasPrecipFrac,
    HasEnvAcnvVel,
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
end

# Sweep with the given static flags; the remaining type parameters are those
# of the arguments.
function Coupled1MColumnSweep{HasUpdraft, HasSGS, HasPrecipFrac, HasEnvAcnvVel}(
    mp::MP, tps::TPS, vc::VC, sgs_quad::SGQ, sgs_opts::SGO, updraft::UP,
    dt::FT, f_decay::FT, q_precip_min::FT, cf_floor::FT,
) where {HasUpdraft, HasSGS, HasPrecipFrac, HasEnvAcnvVel, MP, TPS, VC, SGQ, SGO, UP, FT}
    return Coupled1MColumnSweep{
        HasUpdraft, HasSGS, HasPrecipFrac, HasEnvAcnvVel, MP, TPS, VC, SGQ, SGO, UP, FT,
    }(
        mp, tps, vc, sgs_quad, sgs_opts, updraft, dt, f_decay, q_precip_min, cf_floor,
    )
end

const Coupled1MGridMeanSweep{HasSGS, HasPrecipFrac} =
    Coupled1MColumnSweep{false, HasSGS, HasPrecipFrac, false}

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
        return clear_projected_cell_dry(tps, ρ0_e, T0_e, qt0_e, zero(FT), TT_k)
    end
    return _is_inert_cell_1m(sw.mp, tps, ρ0_e, T0_e, qt0_e, z4, z4, z4)
end

# Whether cell `k` of a 1M EDMFX sweep is dry, clear, and receives no inflow
# from above, where `sh_above` holds the fluxes of the precipitation shafts of
# the cell above (`shaft_carry_below`). Returns `(is_inert, w1_empty, w0_empty)`.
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
    sh_above,
) where {HasSGS}
    FT = typeof(sw.dt)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    if !(
        (ρql_k == z) &
        (ρqi_k == z) &
        (ρqr_k == z) &
        (ρqs_k == z) &
        (ρqt_old >= z) &
        (sum(F_mass_in_1) <= z) &
        (sum(F_mass_in_0) <= z) &
        (edmf_fvs.ρq_sh_fvs[1][k] == z) &
        (edmf_fvs.ρq_sh_fvs[2][k] == z) &
        (sum(sh_above.F) <= z)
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
    sw::Coupled1MColumnSweep{true, HasSGS, HasPrecipFrac, HasEnvAcnvVel},
    pre_col,
    edmf_fvs,
    uₕ_k,
    lg_k,
    k::Int,
    ρa1_k_raw::FT,
    sub_m,
    q0_env::SA.SVector{4, FT},
    uvw0,
) where {HasSGS, HasPrecipFrac, HasEnvAcnvVel, FT}
    z = zero(FT)
    if HasEnvAcnvVel && ((q0_env[1] > z) | (q0_env[2] > z))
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

# Columns of the updraft prognostics and of the EDMF caches that a 1M EDMFX
# sweep reads and writes.
@inline function edmfx_sweep_columns(sw::Coupled1MColumnSweep{true}, Yc_col, edmf_col)
    sgs1 = Yc_col.sgsʲs.:(1)
    up_fvs = (;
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
    edmf_fvs = (;
        ρ1_fv = edmf_col.ᶜρ¹,
        T1_fv = edmf_col.ᶜT¹,
        u31_fv = edmf_col.ᶠu₃¹,
        w1_fvs = (edmf_col.ᶜwₗ¹, edmf_col.ᶜwᵢ¹, edmf_col.ᶜwᵣ¹, edmf_col.ᶜwₛ¹),
        T0_env_fv = edmf_col.ᶜT⁰,
        p_fv = edmf_col.ᶜp,
        u0_fv = edmf_col.ᶜu⁰,
        ρq_sh_fvs = (Yc_col.shaft_ρq_rai, Yc_col.shaft_ρq_sno),
        P_sno_sh_fv = edmf_col.ᶜP_sno_sh,
        H_cld_fv = edmf_col.ᶜH_cld,
    )
    return (; up_fvs, edmf_fvs)
end
@inline edmfx_sweep_columns(::Coupled1MColumnSweep{false}, Yc_col, edmf_col) =
    (; up_fvs = nothing, edmf_fvs = nothing)

# Geometry of cell `k`: its metric and geopotential, its volume `V_k` and the
# area `A_bot` of its bottom face per unit horizontal area, and its effective
# depth `dz_eff = V_k / A_bot`.
Base.@propagate_inbounds @inline function sweep_cell_geometry(
    geom_col,
    k::Int,
    ::Type{FT},
) where {FT}
    lg_k = geom_col.ᶜlg[k]
    V_k = lg_k.J
    A_bot = geom_col.ᶠlg[k].J * geom_col.ᶠ∂ξ³∂x³[k]
    dz_eff = V_k / max(A_bot, floatmin(FT))
    inv_dz = one(FT) / max(dz_eff, floatmin(FT))
    return (; lg_k, Φ_k = geom_col.ᶜΦ[k], V_k, A_bot, dz_eff, inv_dz)
end

# Entry state of cell `k` of a 1M EDMFX sweep: the water pools of the updraft
# and the environment, the fluxes from above after their lateral redistribution
# across the tilted updraft boundary at face `k + ½`, and the velocity,
# temperature, and density of the environment. None of it depends on fields
# that the steps of the cell change before its grid-mean update.
Base.@propagate_inbounds @inline function edmfx_cell_entry_state(
    sw::Coupled1MColumnSweep{true},
    up_fvs,
    edmf_fvs,
    k::Int,
    lg_k,
    ρ_old::FT,
    ρqt_old::FT,
    ρq_k::SA.SVector{4, FT},
    ρa1_k_raw::FT,
    sub_m,
    F_mass_in_1,
    F_mass_in_0,
    F_hΦ_in_1,
    F_e_in_0,
    a1_above,
) where {FT}
    ρq_gs_pos = max.(zero(FT), ρq_k)
    qt1_0, q1_0, q0_env, qt0_env = _edmfx_entry_pools(
        sw.updraft, ρ_old, ρqt_old, ρq_k, ρq_gs_pos, ρa1_k_raw, sub_m, up_fvs, k,
    )
    transfer = _shaft_transfer_fractions(a1_above, sub_m.a1_eff)
    F_in_1 = _shaft_into_updraft(F_mass_in_1, F_mass_in_0, transfer)
    F_in_0 = _shaft_into_environment(F_mass_in_1, F_mass_in_0, transfer)
    FhΦ_1 = _shaft_into_updraft(F_hΦ_in_1, F_e_in_0, transfer)
    uvw0 = Geometry.UVWVector(edmf_fvs.u0_fv[k], lg_k)
    T0_env = edmf_fvs.T0_env_fv[k]
    ρ0_env = max(
        eps(FT),
        TD.air_density(
            sw.tps,
            T0_env,
            edmf_fvs.p_fv[k],
            qt0_env,
            q0_env[1] + q0_env[3],
            q0_env[2] + q0_env[4],
        ),
    )
    return (;
        ρq_gs_pos, qt1_0, q1_0, q0_env, qt0_env, F_in_1, F_in_0, FhΦ_1, uvw0,
        T0_env, ρ0_env,
    )
end

# How the updraft subdomain of a cell is advanced (`prepare_updraft_step_1m`):
# the cell has no updraft; the updraft is left as stored (an inert updraft whose
# entry projection leaves the stored state unchanged); no process acts on the
# updraft, which is committed with its entry state; or the updraft takes a
# `_coupled_step_1m`.
const UPDRAFT_ABSENT = Int32(0)
const UPDRAFT_UNCHANGED = Int32(1)
const UPDRAFT_INERT = Int32(2)
const UPDRAFT_STEPPED = Int32(3)

# The part of the updraft step of cell `k` that precedes its `_coupled_step_1m`:
# how the updraft is advanced (`code`), its fall speeds `w1_k`, its mean
# contents `q̄1` over the step, and the inputs of the step (`ρ`, `T`, `uvw.w`,
# `S_in`, `D_sed`, with the pools `qt1_0` and `q1_0`). `uvw` and `T` are set
# wherever the cell has an updraft.
Base.@propagate_inbounds @inline function prepare_updraft_step_1m(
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
    V_k,
    dz_eff,
    inv_dz,
)
    FT = typeof(sw.dt)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    q̄1_idle = SA.SVector{4, FT}(z, z, q1_0[3], q1_0[4])
    ρ = sub_m.ρ1_k
    if !sub_m.has_updraft
        uvw = Geometry.UVWVector(z, z, z)
        return (;
            code = UPDRAFT_ABSENT, w1_k = z4, q̄1 = q̄1_idle, ρ, T = z, uvw,
            S_in = z4, D_sed = z4,
        )
    end
    uvw = _draft_uvw_at_cell(uₕ_k, edmf_fvs.u31_fv, k, lg_k)
    T = edmf_fvs.T1_fv[k]
    # Exact fast path: an inert updraft whose entry projection leaves the stored
    # state unchanged needs only `ρe1_post` for the grid-mean energy balance.
    if _is_updraft_fast_dry(
        sw, up_fvs, k, ρa1_k_raw, sub_m, T, qt1_0, q1_0, F_in_1, FhΦ_1,
    )
        return (;
            code = UPDRAFT_UNCHANGED, w1_k = z4, q̄1 = q̄1_idle, ρ, T, uvw,
            S_in = z4, D_sed = z4,
        )
    end
    uniform = Concentrated(one(FT))
    S_in = F_in_1 .* (one(FT) / (sub_m.ρa1_old * V_k))
    # Fall speeds and the cell solve use the same updraft process mask.
    fall1 = _fall_speeds_1m(
        MS.FixedPressureEnthalpy(),
        sw.updraft.mp_up,
        sw.tps,
        sw.vc,
        ρ,
        T,
        uvw.w,
        qt1_0,
        q1_0,
        S_in,
        w_above_1,
        dz_eff,
        sw.dt,
        uniform,
        uniform,
    )
    w1_k = fall1.w
    D_sed = w1_k .* inv_dz
    code = ifelse(
        _is_inert_cell_1m(sw.updraft.mp_up, sw.tps, ρ, T, qt1_0, q1_0, S_in, D_sed),
        UPDRAFT_INERT,
        UPDRAFT_STEPPED,
    )
    return (; code, w1_k, q̄1 = fall1.q̄, ρ, T, uvw, S_in, D_sed)
end

# The part of the updraft step of cell `k` that follows its `_coupled_step_1m`,
# with the species `q1_ode` at the end of the step and the mass `q1_out` of each
# that leaves through the bottom face (`q1_0` and zero unless the updraft is
# `UPDRAFT_STEPPED`): commits the updraft prognostics and caches in place.
Base.@propagate_inbounds @inline function finish_updraft_step_1m!(
    sw::Coupled1MColumnSweep{true},
    up_fvs,
    edmf_fvs,
    k::Int,
    sub_m,
    code::Int32,
    uvw1,
    T1_0,
    qt1_0,
    q1_0,
    q1_ode,
    q1_out,
    F_in_1,
    FhΦ_1,
    w1_k,
    q̄1,
    Φ_k,
    V_k,
)
    FT = typeof(sw.dt)
    z = zero(FT)
    tps = sw.tps
    if code == UPDRAFT_ABSENT
        _set4!(edmf_fvs.w1_fvs, k, zero(SA.SVector{4, FT}))
        return _idle_updraft_step(q1_0, z, z, z)
    elseif code == UPDRAFT_UNCHANGED
        e_int1_post = TD.internal_energy(tps, T1_0, qt1_0, q1_0[3], q1_0[4])
        ρe1_post = sub_m.ρa1_old * (e_int1_post + norm_sqr(uvw1) / 2 + Φ_k)
        return _idle_updraft_step(q1_0, sub_m.ρa1_old, qt1_0, ρe1_post)
    end
    c1 = _commit_updraft_step!(
        tps,
        up_fvs,
        edmf_fvs,
        k,
        sub_m.ρa1_old,
        qt1_0,
        q1_ode,
        q1_out,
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
        q̄1,
        q1_ode,
        c1.ρa1_new_eff,
        c1.qt1_new_eff,
        c1.ρe1_post,
    )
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
    pr = prepare_updraft_step_1m(
        sw, up_fvs, edmf_fvs, uₕ_k, k, ρa1_k_raw, sub_m, qt1_0, q1_0, F_in_1,
        FhΦ_1, w_above_1, lg_k, V_k, dz_eff, inv_dz,
    )
    res1 = if pr.code == UPDRAFT_STEPPED
        _coupled_step_1m(
            MS.FixedPressureEnthalpy(),
            sw.updraft.mp_up,
            sw.tps,
            pr.ρ,
            pr.T,
            pr.uvw.w,
            qt1_0,
            q1_0,
            pr.S_in,
            pr.D_sed,
            sw.dt,
        )
    else
        (; q_new = q1_0, q_out = zero(SA.SVector{4, FT}))
    end
    return finish_updraft_step_1m!(
        sw, up_fvs, edmf_fvs, k, sub_m, pr.code, pr.uvw, pr.T, qt1_0, q1_0,
        res1.q_new, res1.q_out, F_in_1, FhΦ_1, pr.w1_k, pr.q̄1, Φ_k, V_k,
    )
end

# Grid-mean update of cell `k` of a 1M EDMFX sweep from the steps of its
# subdomains (`_sweep_grid_mean_update`), with the entry state `entry` of the
# cell (`edmfx_cell_entry_state`), the updraft step `up_res`, the environment step
# `(q0_ode, q0_out)`, and the fluxes `F_in` from above. Sets the environment
# temperature, scales the updraft species where the grid-mean condensate is
# capped, and returns the grid-mean state and fall speeds for the caller to
# store, with the energy fluxes that leave through the bottom face. `entry`,
# `up_res`, and the state `shaft` of the protected precipitation shafts are those
# that `step_edmfx_precip_shaft!` returns; the shaft masses after the step are
# stored in `Y.c.shaft_ρq_rai` and `Y.c.shaft_ρq_sno`.
Base.@propagate_inbounds @inline function edmfx_grid_mean_cell_update!(
    sw::Coupled1MColumnSweep{true},
    up_fvs,
    edmf_fvs,
    k::Int,
    sub_m,
    ρ_old::FT,
    ρqt_old::FT,
    ρe_old::FT,
    entry,
    up_res,
    q0_ode,
    q0_out,
    F_mass_out_0,
    w0_k,
    F_in,
    Φ_k,
    V_k,
    shaft,
) where {FT}
    ρa0_old = sub_m.ρa0_old
    (;
        ρ_new, ρqt_new, ρq_new, ρq_keep, ρe_new, T0_post, F_e_out_0,
        F_K_out_0, F_e_out_1, F_e_out_sh,
    ) = _sweep_grid_mean_update(
        sw.tps,
        ρ_old,
        ρqt_old,
        ρe_old,
        entry.ρq_gs_pos,
        ρa0_old,
        sub_m.ρa1_old,
        entry.q0_env,
        q0_ode,
        q0_out,
        entry.q1_0,
        up_res.q1_ode,
        F_in,
        (;
            mass_1 = up_res.F_mass_out_1,
            mass_0 = F_mass_out_0,
            hΦ_1 = up_res.F_hΦ_out_1,
            K_1 = up_res.F_K_out_1,
        ),
        up_res.ρa1_new_eff,
        up_res.qt1_new_eff,
        up_res.ρe1_post,
        w0_k,
        entry.uvw0,
        Φ_k,
        V_k,
        sw.dt,
        shaft,
    )
    edmf_fvs.T0_env_fv[k] = T0_post
    edmf_fvs.ρq_sh_fvs[1][k] = shaft.ρq_new[3] * ρq_keep[3]
    edmf_fvs.ρq_sh_fvs[2][k] = shaft.ρq_new[4] * ρq_keep[4]
    if sub_m.has_updraft && !all(==(one(FT)), ρq_keep)
        _scale4!(up_fvs.q1_fvs, k, ρq_keep)
    end
    ρw_gs =
        (
            (q0_ode .* w0_k) .* ρa0_old +
            (up_res.q1_ode .* up_res.w1_k) .* sub_m.ρa1_old +
            shaft.ρq_new .* shaft.w
        ) .* ρq_keep
    w_empty_gs = _empty_fall_speeds_1m(sw.vc, ρ_new)
    w_gs = grid_mean_fall_speed.(ρw_gs, ρq_new, w_empty_gs)
    return (;
        ρ_new, ρqt_new, ρq_new, ρe_new, w_gs, F_e_out_0, F_K_out_0, F_e_out_1,
        F_e_out_sh,
    )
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
    sw::Coupled1MColumnSweep{HasUpdraft, HasSGS, HasPrecipFrac, HasEnvAcnvVel},
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
    k_start::Int = column_length(Yc_col.ρ),
) where {HasUpdraft, HasSGS, HasPrecipFrac, HasEnvAcnvVel}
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

    w_fvs = (pre_col.ᶜwₗ, pre_col.ᶜwᵢ, pre_col.ᶜwᵣ, pre_col.ᶜwₛ)

    u_fv = HasUpdraft ? nothing : pre_col.ᶜu
    (; up_fvs, edmf_fvs) = edmfx_sweep_columns(sw, Yc_col, edmf_col)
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
    sh_above = HasUpdraft ? no_shaft_carry(FT) : nothing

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
                ρa1_k_raw, sub_m, F_mass_in_1, F_mass_in_0, sh_above,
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
                sh_above = no_shaft_carry(FT)
                if k == 1 && !zero_empty_w
                    _write_surface!(sfc_col, (z, z, z))
                    HasUpdraft &&
                        _write_surface_partition!(sfc_col, z, z, z, one(FT))
                end
                continue
            end
        end

        ρe_old = ρe_fv[k]
        geom_k = sweep_cell_geometry(geom_col, k, FT)
        (; lg_k, Φ_k, V_k, A_bot, dz_eff, inv_dz) = geom_k
        is_top = k == nz

        if HasUpdraft
            entry = edmfx_cell_entry_state(
                sw, up_fvs, edmf_fvs, k, lg_k, ρ_old, ρqt_old,
                SA.SVector{4, FT}(ρql_k, ρqi_k, ρqr_k, ρqs_k), ρa1_k_raw, sub_m,
                F_mass_in_1, F_mass_in_0, F_hΦ_in_1, F_e_in_0, a1_above,
            )
            uₕ_k = uₕ_fv[k]
            up_res = _step_updraft_1m!(
                sw, up_fvs, edmf_fvs, uₕ_k, k, ρa1_k_raw, sub_m, entry.qt1_0,
                entry.q1_0, entry.F_in_1, entry.FhΦ_1, w_above_1, lg_k, Φ_k,
                V_k, dz_eff, inv_dz,
            )

            ρa0_old = sub_m.ρa0_old
            w_mp0 = _edmfx_env_acnv_velocity(
                sw, pre_col, edmf_fvs, uₕ_k, lg_k, k, ρa1_k_raw, sub_m,
                entry.q0_env, entry.uvw0,
            )
            (; entry, w_above_0, up_res, shaft) = step_edmfx_precip_shaft!(
                sw, up_fvs, edmf_fvs, geom_k, geom_col.ᶠlg[1].coordinates.z, k,
                sub_m, entry, up_res, uₕ_k, w_above_0, sh_above,
            )
            (; q0_env, qt0_env, F_in_0, uvw0, T0_env, ρ0_env) = entry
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
        )
        w0_k = fall0.w
        q̄0 = fall0.q̄
        q̄_precip = if HasUpdraft
            (
                ρa0_old * (q̄0[3] + q̄0[4]) +
                sub_m.ρa1_old * (up_res.q̄1[3] + up_res.q̄1[4]) +
                ρ0_env * sum(shaft.q̄)
            ) / max(ρ_old, floatmin(FT))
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
            update = edmfx_grid_mean_cell_update!(
                sw, up_fvs, edmf_fvs, k, sub_m, ρ_old, ρqt_old, ρe_old, entry,
                up_res, q0_ode, q0_out, F_mass_out_0, w0_k,
                (;
                    mass_1 = F_mass_in_1,
                    mass_0 = F_mass_in_0,
                    hΦ_1 = F_hΦ_in_1,
                    K_1 = F_K_in_1,
                    hΦ_0 = F_e_in_0,
                    K_0 = F_K_in_0,
                ),
                Φ_k, V_k, shaft,
            )
            (; ρ_new, ρqt_new, ρq_new, ρe_new, w_gs, F_e_out_0) = update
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
            F_e_in_0 = F_e_out_0 - update.F_K_out_0
            F_K_in_0 = update.F_K_out_0
            w_above_1 = up_res.w1_k
            a1_above = sub_m.a1_eff
            sh_above = shaft_carry_below(shaft, update)
        else
            F_e_in_0 = F_e_out_0
        end

        if k == 1
            F_mass_sfc =
                HasUpdraft ? F_mass_out_0 + up_res.F_mass_out_1 + shaft.F_out :
                F_mass_out_0
            F_e_sfc =
                HasUpdraft ? F_e_out_0 + update.F_e_out_1 + update.F_e_out_sh :
                F_e_out_0
            _write_surface!(sfc_col, _surface_fluxes(F_mass_sfc, F_e_sfc, A_bot))
            if HasUpdraft
                _write_surface_partition!(
                    sfc_col,
                    F_mass_out_0,
                    up_res.F_mass_out_1,
                    shaft.F_out,
                    A_bot,
                )
            end
        end
    end
end

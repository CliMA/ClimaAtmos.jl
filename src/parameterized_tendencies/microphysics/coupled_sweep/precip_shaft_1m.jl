# ============================================================================
# Protected convective precipitation shafts of the 1M EDMFX sweep
# ============================================================================
#
# Rain and snow of a cloudy updraft cell fall out laterally into a rain and a
# snow shaft that descend through the convective cloud next to the updraft,
# shielded from the environment microphysics. The shafts are subsets of the
# environment rain and snow, tagged by the cache fields `ᶜρq_rai_sh` and
# `ᶜρq_sno_sh` [kg/m³]; below the cloud, their fluxes join the environment
# precipitation.

# Updraft cloud condensate `q_*` [kg/kg] above which a cell belongs to the
# convective cloud: the export predicate `in_conv_cloud` and the lower end of
# the cloud support ramp `S(q_c¹ / q_* − 1)` of the connected cloud depth.
const SHAFT_CONV_CLOUD_THRESHOLD = 1e-5

# Lower bound of the area fraction that the shafts cover.
const SHAFT_MIN_AREA = 0.05

"""
    has_protected_precip_shaft(params)

Return whether the protected convective precipitation shafts are enabled
(`edmf_rain_shaft_export_timescale > 0` or
`edmf_snow_shaft_export_timescale > 0`).
"""
@inline function has_protected_precip_shaft(params)
    tcp = CAP.turbconv_params(params)
    return (CAP.edmf_rain_shaft_export_timescale(tcp) > 0) ||
           (CAP.edmf_snow_shaft_export_timescale(tcp) > 0)
end

# Cubic Hermite smoothstep `3 t² − 2 t³` with `t = clamp(x, 0, 1)`.
@inline function smoothstep(x)
    t = clamp(x, zero(x), one(x))
    return t * t * (3 - 2 * t)
end

"""
    snow_shaft_export_gate(up, a¹, z, z_sfc, H_cld)

Factor `g_sno = S((H_cld / 2R − Π_lo) / ΔΠ) / (1 + (2R / Δ_eff)²)` in `[0, 1]`
on the rate at which updraft snow enters the snow shaft, for an updraft of area
fraction `a¹` and radius `R` (`plume_radius`) at height `z` above the surface
height `z_sfc`, in a cloud of connected depth `H_cld`.

The first factor, with the smoothstep `S`, opens the shaft where the aspect
ratio `H_cld / 2R` of the cloud rises from `Π_lo = up.asp_lo` to
`Π_lo + ΔΠ = up.asp_lo + up.asp_width`. The second factor is the unresolved
fraction of a plume of diameter `2R` at the filter scale `up.Δ_eff`: `1` for
`Δ_eff ≫ 2R` and in a single column (`Δ_eff = Inf`), `1/2` at `Δ_eff = 2R`,
and `(Δ_eff / 2R)²` for `Δ_eff ≪ 2R`.
"""
@inline function snow_shaft_export_gate(up, a¹, z, z_sfc, H_cld)
    FT = typeof(a¹)
    R = plume_radius(
        up.rc_scale_height, a¹, up.a_min, up.rc_a_max, z, z_sfc, up.rc_c_R,
        up.rc_R_max,
    )
    aspect = max(zero(FT), H_cld) / max(2 * R, floatmin(FT))
    g_aspect =
        smoothstep((aspect - up.asp_lo) / max(up.asp_width, floatmin(FT)))
    return g_aspect / (1 + (2 * R / up.Δ_eff)^2)
end

# Cloud support `S((q_lcl¹ + q_icl¹) / q_* − 1)` of a cell from the updraft
# pools at the start of the sweep: `0` without an updraft or below
# `q_* = SHAFT_CONV_CLOUD_THRESHOLD`, `1` above `2 q_*`.
@inline function entry_cloud_support(
    ρ, ρa1, ρ1, ρqt, ρql, ρqi, ρqr, ρqs, qt1, ql1, qi1,
)
    FT = typeof(ρ)
    z = zero(FT)
    sub_m = _sweep_subdomain_masses(ρ, ρa1, ρ1)
    sub_m.has_updraft || return z
    _, q1_0 = _sweep_updraft_entry_pools(
        sub_m.ρa1_old,
        max(z, ρqt),
        qt1,
        SA.SVector{4, FT}(ql1, qi1, z, z),
        SA.SVector{4, FT}(max(z, ρql), max(z, ρqi), max(z, ρqr), max(z, ρqs)),
    )
    return smoothstep(
        (q1_0[1] + q1_0[2]) / FT(SHAFT_CONV_CLOUD_THRESHOLD) - one(FT),
    )
end

"""
    connected_depth_two_pass!(H, b, d, st_v, st_w, st_p, n = length(b))

Set `H[k] = Σ_j d[j] min_{m between k and j} b[m]` for `k ≤ n`: the depth of
the layers `j` of thickness `d[j]` that connect to layer `k`, each weighted by
the smallest support `b` between the two. A layer without support
(`b[k] ≤ 0`) has `H[k] = 0` and disconnects the layers on its two sides.

Each of the two passes, upward for the layers at and below `k` and downward
for those above, keeps a stack of increasing support in the scratch vectors
`st_v` (support), `st_w` (accumulated thickness), and `st_p` (accumulated
sum), each of length at least `n`. A layer enters and leaves each stack once,
so the work is `O(n)`, and every term is a sum of nonnegative products.
"""
@inline function connected_depth_two_pass!(
    H, b, d, st_v, st_w, st_p, n::Int = length(b),
)
    FT = eltype(H)
    z = zero(FT)
    sp = 0
    @inbounds for k in 1:n
        bk = FT(b[k])
        if !(bk > z)
            H[k] = z
            sp = 0
            continue
        end
        dk = max(z, FT(d[k]))
        w_acc = dk
        while sp > 0 && st_v[sp] >= bk
            w_acc += st_w[sp]
            sp -= 1
        end
        prev_p = sp > 0 ? st_p[sp] : z
        p_new = prev_p + bk * w_acc
        sp += 1
        st_v[sp] = bk
        st_w[sp] = w_acc
        st_p[sp] = p_new
        H[k] = p_new
    end
    sp = 0
    @inbounds for k in n:-1:1
        bk = FT(b[k])
        if !(bk > z)
            sp = 0
            continue
        end
        dk = max(z, FT(d[k]))
        w_above = z
        while sp > 0 && st_v[sp] >= bk
            w_above += st_w[sp]
            sp -= 1
        end
        prev_p = sp > 0 ? st_p[sp] : z
        H[k] = H[k] + (prev_p + bk * w_above)
        w_new = w_above + dk
        sp += 1
        st_v[sp] = bk
        st_w[sp] = w_new
        st_p[sp] = prev_p + bk * w_new
    end
    return H
end

# Connected cloud depth `H_cld` of a column (`connected_depth_two_pass!`) from
# the cloud support `entry_cloud_support` of its cells and their thicknesses
# `Δz_col`. The support columns `b_col` and the stacks are scratch.
struct ConnectedCloudDepthKernel end

@inline function (::ConnectedCloudDepthKernel)(
    H_col, b_col, st_v, st_w, st_p, Yc_col, ρ1_col, Δz_col,
)
    sgs1 = Yc_col.sgsʲs.:(1)
    nz = column_length(Yc_col.ρ)
    @inbounds for k in 1:nz
        b_col[k] = entry_cloud_support(
            Yc_col.ρ[k],
            sgs1.ρa[k],
            ρ1_col[k],
            Yc_col.ρq_tot[k],
            Yc_col.ρq_lcl[k],
            Yc_col.ρq_icl[k],
            Yc_col.ρq_rai[k],
            Yc_col.ρq_sno[k],
            sgs1.q_tot[k],
            sgs1.q_lcl[k],
            sgs1.q_icl[k],
        )
    end
    connected_depth_two_pass!(H_col, b_col, Δz_col, st_v, st_w, st_p, nz)
    return nothing
end

"""
    set_connected_cloud_depth!(ᶜH_cld, Y, p)

Set `ᶜH_cld` to the connected depth [m] of the convective cloud around each
cell, from the updraft state at the start of the sweep. The snow export of a
cell reads it after the updraft step (`step_edmfx_precip_shaft!`), so a cloud
enters the aspect-ratio gate one microphysics step after it forms.

Uses `p.scratch.ᶜtemp_scalar_2`, `ᶜtemp_scalar_3`, `ᶜtemp_scalar_4`, and
`ᶜtemp_scalar_6`.
"""
function set_connected_cloud_depth!(ᶜH_cld, Y, p)
    (; ᶜtemp_scalar_2, ᶜtemp_scalar_3, ᶜtemp_scalar_4, ᶜtemp_scalar_6) =
        p.scratch
    DataLayouts.foreach_column(
        ConnectedCloudDepthKernel(),
        Fields.field_values(ᶜH_cld),
        Fields.field_values(ᶜtemp_scalar_3),
        Fields.field_values(ᶜtemp_scalar_4),
        Fields.field_values(ᶜtemp_scalar_6),
        Fields.field_values(ᶜtemp_scalar_2),
        Fields.field_values(Y.c),
        Fields.field_values(p.precomputed.ᶜρʲs.:(1)),
        Fields.field_values(Fields.Δz_field(Y.c));
        serial = Val(true),
    )
    return nothing
end

# Shaft state of a cell for `_sweep_grid_mean_update`. Without the shafts, it is
# a constant zero, which removes the shaft terms of the update at compile time.
@inline shaft_cell_state(shaft, z) = shaft
@inline shaft_cell_state(::Nothing, z) = (;
    F_sh_in = z, F_sh_out = z, F_e_sh_in = z, ρq_sh_0 = z, ρq_sh_new = z,
    w_sh_k = z, F_sno_sh_in = z, F_sno_sh_out = z, F_e_sno_sh_in = z,
    ρq_sno_sh_0 = z, ρq_sno_sh_new = z, w_sno_sh_k = z,
)

# Precipitation content `q_p` [kg/m³] of a cell plus that of its shafts, whose
# mean contents over the step `sh.q̄_sh`, `sh.q̄_sno_sh` are per unit
# environment density `ρ0_env`.
@inline add_shaft_precip(q_p, ρ0_env, ::Nothing) = q_p
@inline add_shaft_precip(q_p, ρ0_env, sh) =
    q_p + ρ0_env * sh.q̄_sh + ρ0_env * sh.q̄_sno_sh

# Surface mass and energy fluxes `(F_mass, F_e)` plus those of the shafts.
@inline add_shaft_surface_fluxes(F_mass, F_e, ::Nothing, update) = (F_mass, F_e)
@inline _shaft_surface_mass_flux(::Nothing, ::Type{FT}) where {FT} = zero(FT)
@inline _shaft_surface_mass_flux(sh, ::Type{FT}) where {FT} =
    max(zero(FT), sh.F_sh_out) + max(zero(FT), sh.F_sno_sh_out)
@inline add_shaft_surface_fluxes(F_mass, F_e, sh, update) =
    add_shaft_surface_fluxes(
        F_mass, F_e, sh.F_sh_out, sh.F_sno_sh_out, update.F_e_out_sh,
        update.F_e_out_sno_sh,
    )
@inline function add_shaft_surface_fluxes(
    F_mass::SA.SVector{4, FT},
    F_e,
    F_sh_out,
    F_sno_sh_out,
    F_e_out_sh,
    F_e_out_sno_sh,
) where {FT}
    z = zero(FT)
    return (
        F_mass + SA.SVector{4, FT}(z, z, F_sh_out, F_sno_sh_out),
        F_e + F_e_out_sh + F_e_out_sno_sh,
    )
end

"""
    shaft_export_fraction(v, w_up, c_w, τ, dt, gate = 1)

Fraction `1 − exp(−gate (Δt / τ) v / (v + c_w w_up))` of the updraft
precipitation with fall speed `v` that leaves an updraft of vertical velocity
`w_up ≥ 0` laterally over `dt`: precipitation falls out at the rate `1 / τ`
where it falls faster than the updraft rises, and stays in the updraft where
the updraft lofts it. `τ = 0` turns the export off.
"""
@inline function shaft_export_fraction(v, w_up, c_w, τ, dt, gate = one(dt))
    τ > zero(τ) || return zero(dt)
    fall_weight = v / max(v + c_w * w_up, floatmin(v))
    return -expm1(-(gate * fall_weight / τ) * dt)
end

# Move rain and snow of updraft cell `k` into the shafts
# (`shaft_export_fraction`, with the gate `g_sno` on snow) at the updraft
# temperature. The updraft loses the exported mass with its static energy; its
# dry air, cloud condensate, and passive tracers are conserved, and its
# temperature is unchanged. Returns the exported masses [kg/m³] with the
# updraft species `q1_ode`, mass `ρa1_new_eff`, total water `qt1_new_eff`, and
# total energy `ρe1_post` after the export; the grid-mean energy balance
# assigns the energy of the exported precipitation to the environment.
Base.@propagate_inbounds @inline function export_updraft_precip_to_shaft!(
    tps,
    up_fvs,
    edmf_fvs,
    k::Int,
    ρa1_old,
    up_res,
    uvw1,
    p_k,
    Φ_k,
    dt,
    τ_sh,
    τ_sno_sh,
    c_w_sh,
    g_sno,
)
    FT = typeof(dt)
    z = zero(FT)
    v_r1 = max(z, up_res.w1_k[3])
    v_s1 = max(z, up_res.w1_k[4])
    w1_up = max(z, uvw1.w)
    @inbounds begin
        ρa1_cur = up_fvs.ρa1_fv[k]
        qt1_cur = up_fvs.qt1_fv[k]
        ρq_rai1 = ρa1_cur * up_fvs.qr1_fv[k]
        ρq_sno1 = ρa1_cur * up_fvs.qs1_fv[k]
        Δm_r_raw = shaft_export_fraction(v_r1, w1_up, c_w_sh, τ_sh, dt) * ρq_rai1
        Δm_s_raw =
            shaft_export_fraction(v_s1, w1_up, c_w_sh, τ_sno_sh, dt, g_sno) *
            ρq_sno1
        # The export leaves dry air in the updraft and takes at most its water.
        B = min(max(z, ρa1_cur - floatmin(FT)), max(z, ρa1_cur * qt1_cur))
        Δm_raw_tot = Δm_r_raw + Δm_s_raw
        if Δm_raw_tot > B && Δm_raw_tot > z
            r_cap = B / Δm_raw_tot
            Δm_r = Δm_r_raw * r_cap
            Δm_s = Δm_s_raw * r_cap
        else
            Δm_r = Δm_r_raw
            Δm_s = Δm_s_raw
        end
        Δm_tot = Δm_r + Δm_s
        if Δm_tot <= z
            return (;
                Δm_exp_r = z,
                Δm_exp_s = z,
                up_res.q1_ode,
                up_res.ρa1_new_eff,
                up_res.qt1_new_eff,
                up_res.ρe1_post,
            )
        end
        T1_post = edmf_fvs.T1_fv[k]
        ρa1_exp = max(floatmin(FT), ρa1_cur - Δm_tot)
        inv_ρa1_exp = one(FT) / ρa1_exp
        scale_exp = ρa1_cur * inv_ρa1_exp
        qt1_exp = max(z, (ρa1_cur * qt1_cur - Δm_tot) * inv_ρa1_exp)
        ql1_exp = up_fvs.ql1_fv[k] * scale_exp
        qi1_exp = up_fvs.qi1_fv[k] * scale_exp
        qr1_exp =
            Δm_r > z ? max(z, (ρq_rai1 - Δm_r) * inv_ρa1_exp) :
            up_fvs.qr1_fv[k] * scale_exp
        qs1_exp =
            Δm_s > z ? max(z, (ρq_sno1 - Δm_s) * inv_ρa1_exp) :
            up_fvs.qs1_fv[k] * scale_exp
        e_exp =
            Δm_r > z ? Δm_r * (TD.internal_energy_liquid(tps, T1_post) + Φ_k) :
            z
        if Δm_s > z
            e_exp += Δm_s * (TD.internal_energy_ice(tps, T1_post) + Φ_k)
        end
        mse1_exp = (ρa1_cur * up_fvs.mse1_fv[k] - e_exp) * inv_ρa1_exp

        up_fvs.ρa1_fv[k] = ρa1_exp
        up_fvs.mse1_fv[k] = mse1_exp
        up_fvs.qt1_fv[k] = qt1_exp
        _set4!(
            up_fvs.q1_fvs,
            k,
            SA.SVector{4, FT}(ql1_exp, qi1_exp, qr1_exp, qs1_exp),
        )
        _rescale_passive_sgs!(up_fvs.passive1_fvs, k, scale_exp)
        q1_liq_exp = ql1_exp + qr1_exp
        q1_ice_exp = qi1_exp + qs1_exp
        edmf_fvs.ρ1_fv[k] = max(
            eps(FT),
            TD.air_density(tps, T1_post, p_k, qt1_exp, q1_liq_exp, q1_ice_exp),
        )
        e_int1_exp =
            TD.internal_energy(tps, T1_post, qt1_exp, q1_liq_exp, q1_ice_exp)
        ρe1_post_exp = ρa1_exp * (e_int1_exp + norm_sqr(uvw1) / 2 + Φ_k)
        q1_ode_exp = SA.SVector{4, FT}(
            up_res.q1_ode[1],
            up_res.q1_ode[2],
            Δm_r > z ? max(z, up_res.q1_ode[3] - Δm_r / ρa1_old) :
            up_res.q1_ode[3],
            Δm_s > z ? max(z, up_res.q1_ode[4] - Δm_s / ρa1_old) :
            up_res.q1_ode[4],
        )
        return (;
            Δm_exp_r = Δm_r,
            Δm_exp_s = Δm_s,
            q1_ode = q1_ode_exp,
            ρa1_new_eff = ρa1_exp,
            qt1_new_eff = qt1_exp,
            ρe1_post = ρe1_post_exp,
        )
    end
end

# Content `q_start` and inflow source `S_in` [kg/kg/s] of a shaft with mass
# `ρq_start` and inflow `F_in` [kg/s], and its fall speed and mean content
# over the step, concentrated on the shaft area `a_sh`.
@inline function shaft_fall(
    w_terminal, vc, ρ0_env, ρq_start, F_in, w_above, a_sh, dz_eff, V_k, dt,
)
    inv_ρ0 = one(ρ0_env) / ρ0_env
    q_start = ρq_start * inv_ρ0
    S_in = F_in * (inv_ρ0 / V_k)
    w, q̄ = _two_step_sedimentation_velocity(
        w_terminal, vc, ρ0_env, q_start, S_in, w_above, dz_eff, dt,
        Concentrated(inv(a_sh)),
    )
    return (; q_start, S_in, w, q̄)
end

# Exponential step of a shaft at total loss rate `D_tot` [1/s], of which
# `D_sed` is sedimentation: the new mass and the outgoing flux [kg/s], with
# the mean content `x_mean` over the step.
@inline function shaft_exponential_step(fall, D_sed, D_tot, ρ0_env, V_k, dt)
    z = zero(ρ0_env)
    st = _exponential_sedimentation_step(fall.q_start, fall.S_in * dt, D_tot * dt)
    ρq_new = max(z, ρ0_env * st.x_new)
    F_out = max(z, (ρ0_env * V_k) * (D_sed * st.x_mean))
    return (; ρq_new, F_out, st.x_mean)
end

# Step of the rain shaft in a cell of the convective cloud: the resident mass
# `ρq_sh_0`, the mass `Δm_in` that enters during the step (export and melt),
# and the inflow `F_sh_in` from above sediment over the shaft area `a_sh`. The
# shaft air has the vapor content `q_sat − ε_sh (q_sat − q_vap0)`: saturated
# over liquid for `ε_sh = 0`, that of the environment for `ε_sh = 1`. Rain
# evaporates at the 1M rate in this air, by at most the mass that saturates the
# environment. The function is a call in the kernels that step the shafts,
# which keeps the registers of its rate evaluation out of theirs.
@noinline function step_rain_shaft_1m(
    mp,
    tps,
    vc::VelocityConfig1M,
    ρ0_env,
    T0_env,
    ρa0_old,
    q_vap0,
    ρq_sh_0,
    Δm_in,
    F_sh_in,
    w_sh_above,
    a_sh,
    ε_sh,
    dz_eff,
    inv_dz,
    V_k,
    dt,
)
    FT = typeof(ρ0_env)
    z = zero(FT)
    ρq_sh_start = ρq_sh_0 + Δm_in
    if (ρq_sh_start <= z) & (F_sh_in <= z)
        return (; ρq_sh_new = z, F_sh_out = z, w_sh_k = z, q̄_sh = z)
    end
    fall = shaft_fall(
        _terminal_velocity_1m_rain, vc, ρ0_env, ρq_sh_start, F_sh_in,
        w_sh_above, a_sh, dz_eff, V_k, dt,
    )
    w_sh_k = fall.w
    q̄_sh = fall.q̄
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
                (ρa0_old * (q_sat0 - q_vap0)) /
                max(ρ0_env * q̄_sh * dt, floatmin(FT))
            D_evap_sh = min(D_evap_raw, D_evap_cap)
        end
    end
    D_sed_sh = w_sh_k * inv_dz
    st = shaft_exponential_step(
        fall, D_sed_sh, D_sed_sh + D_evap_sh, ρ0_env, V_k, dt,
    )
    return (; ρq_sh_new = st.ρq_new, F_sh_out = st.F_out, w_sh_k, q̄_sh)
end

# Step of the snow shaft in a cell of the convective cloud, the counterpart of
# `step_rain_shaft_1m`. At or below freezing, snow sublimates at the 1M rate in
# shaft air of vapor content `q_sat,ice − ε_sno_sh (q_sat,ice − q_vap0)`, by at
# most the mass that saturates the environment. Above freezing, it melts at
# the 1M rate, by at most the mass that the heat `ρa⁰ c_v (T⁰ − T_freeze)` of
# the environment melts; the melt `Δm_melt` [kg/m³] enters the rain shaft.
@noinline function step_snow_shaft_1m(
    mp,
    tps,
    vc::VelocityConfig1M,
    ρ0_env,
    T0_env,
    ρa0_old,
    q_vap0,
    c_v0,
    ρq_sno_sh_0,
    Δm_in,
    F_sno_sh_in,
    w_sno_sh_above,
    a_sh,
    ε_sno_sh,
    dz_eff,
    inv_dz,
    V_k,
    dt,
)
    FT = typeof(ρ0_env)
    z = zero(FT)
    ρq_s_start = ρq_sno_sh_0 + Δm_in
    if (ρq_s_start <= z) & (F_sno_sh_in <= z)
        return (;
            ρq_sno_sh_new = z,
            F_sno_sh_out = z,
            w_sno_sh_k = z,
            q̄_sno_sh = z,
            Δm_melt = z,
        )
    end
    fall = shaft_fall(
        _terminal_velocity_1m_snow, vc, ρ0_env, ρq_s_start, F_sno_sh_in,
        w_sno_sh_above, a_sh, dz_eff, V_k, dt,
    )
    w_sno_sh_k = fall.w
    q̄_sno_sh = fall.q̄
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
                -FT(
                    CM1.conv_q_sno_to_q_vap(
                        subl_opt, mp, tps, micro_sh, thermo_sh,
                    ),
                ),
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
    if (T0_env > T_freeze) &&
       (q̄_sno_sh > ϵ_numerics(FT)) &&
       !isnothing(melt_opt)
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
    st = shaft_exponential_step(
        fall, D_sed_sh, D_sed_sh + D_subl_sh + D_melt_sh, ρ0_env, V_k, dt,
    )
    Δm_melt = max(z, ρ0_env * (D_melt_sh * st.x_mean * dt))
    return (;
        ρq_sno_sh_new = st.ρq_new,
        F_sno_sh_out = st.F_out,
        w_sno_sh_k,
        q̄_sno_sh,
        Δm_melt,
    )
end

"""
    step_edmfx_precip_shaft!(
        sw, up_fvs, edmf_fvs, geom_col, k, sub_m, up_res, uₕ_k, lg_k,
        Φ_k, V_k, A_bot, dz_eff, inv_dz, ρ0_env, T0_env, q0_env, qt0_env,
        F_in_0, w_above_0, F_sh_in, w_sh_above, F_sno_sh_in, w_sno_sh_above,
    )

Step of the protected precipitation shafts in cell `k`, between the updraft
step `up_res` and the environment step of the cell. The column sweep and the
worklist kernels both call it, so the two take the same arithmetic.

In a cell of the convective cloud (`in_conv_cloud`: an updraft whose cloud
condensate after its step exceeds `SHAFT_CONV_CLOUD_THRESHOLD`), updraft rain
and snow enter the shafts (`export_updraft_precip_to_shaft!`), and the shafts
take a step (`step_snow_shaft_1m`, then `step_rain_shaft_1m` with the melt).
The resident shaft masses leave the environment pools `q0_env` and `qt0_env`
together, which leaves the cloud-available water `q_tot − q_rai − q_sno` of
the environment unchanged, so the environment step and its SGS nodes act on
the precipitation outside the shafts.

Elsewhere, the shaft fluxes from above enter the environment inflow `F_in_0`,
and the shaft tags of the cell are set to zero, which returns the resident
shaft mass to the environment.

Returns the environment pools and inflow for the environment step, the updraft
state after the export (`q1_ode`, `ρa1_new_eff`, `qt1_new_eff`, `ρe1_post`),
and the shaft masses before and after the step, outgoing fluxes, fall speeds,
and mean contents over the step.
"""
Base.@propagate_inbounds @inline function step_edmfx_precip_shaft!(
    sw::Coupled1MColumnSweep{true, <:Any, <:Any, <:Any, true},
    up_fvs,
    edmf_fvs,
    geom_col,
    k::Int,
    sub_m,
    up_res,
    uₕ_k,
    lg_k,
    Φ_k,
    V_k,
    A_bot,
    dz_eff,
    inv_dz,
    ρ0_env,
    T0_env,
    q0_env::SA.SVector{4, FT},
    qt0_env,
    F_in_0,
    w_above_0,
    F_sh_in,
    w_sh_above,
    F_sno_sh_in,
    w_sno_sh_above,
) where {FT}
    z = zero(FT)
    tps = sw.tps
    up = sw.updraft
    ρa0_old = sub_m.ρa0_old

    (; q1_ode, ρa1_new_eff, qt1_new_eff, ρe1_post) = up_res
    ρq_sh_0 = z
    ρq_sh_new = z
    F_sh_out = z
    w_sh_k = z
    q̄_sh = z
    ρq_sno_sh_0 = z
    ρq_sno_sh_new = z
    F_sno_sh_out = z
    w_sno_sh_k = z
    q̄_sno_sh = z

    in_conv_cloud =
        sub_m.has_updraft &&
        (q1_ode[1] + q1_ode[2] > FT(SHAFT_CONV_CLOUD_THRESHOLD))
    if in_conv_cloud
        uvw1 = _draft_uvw_at_cell(uₕ_k, edmf_fvs.u31_fv, k, lg_k)
        # `H_cld` is set only where snow is exported.
        g_sno =
            up.τ_sno_sh > z ?
            snow_shaft_export_gate(
                up,
                sub_m.a1_eff,
                lg_k.coordinates.z,
                geom_col.ᶠlg[1].coordinates.z,
                edmf_fvs.H_cld_fv[k],
            ) : z
        exp_res = export_updraft_precip_to_shaft!(
            tps, up_fvs, edmf_fvs, k, sub_m.ρa1_old, up_res, uvw1,
            edmf_fvs.p_fv[k], Φ_k, sw.dt, up.τ_sh, up.τ_sno_sh, up.c_w_sh, g_sno,
        )
        (; Δm_exp_r, Δm_exp_s, q1_ode, ρa1_new_eff, qt1_new_eff, ρe1_post) =
            exp_res
        q_vap0 = max(z, qt0_env - sum(q0_env))
        c_v0 = _heat_capacity(
            MS.FixedDensityEnergy(),
            tps,
            max(z, qt0_env),
            q0_env[1] + q0_env[3],
            q0_env[2] + q0_env[4],
        )
        ρq_sh_0 = clamp(edmf_fvs.ρq_sh_fv[k], z, ρa0_old * q0_env[3])
        if ρq_sh_0 > z
            q_sh_0 = ρq_sh_0 / ρa0_old
            q0_env = SA.SVector{4, FT}(
                q0_env[1], q0_env[2], max(z, q0_env[3] - q_sh_0), q0_env[4],
            )
            qt0_env = max(sum(q0_env), qt0_env - q_sh_0)
        end
        ρq_sno_sh_0 = clamp(edmf_fvs.ρq_sno_sh_fv[k], z, ρa0_old * q0_env[4])
        if ρq_sno_sh_0 > z
            q_sno_sh_0 = ρq_sno_sh_0 / ρa0_old
            q0_env = SA.SVector{4, FT}(
                q0_env[1], q0_env[2], q0_env[3], max(z, q0_env[4] - q_sno_sh_0),
            )
            qt0_env = max(sum(q0_env), qt0_env - q_sno_sh_0)
        end
        a_sh = clamp(
            max(sub_m.a1_eff, sw.sgs_opts.precip_frac_floor),
            FT(SHAFT_MIN_AREA),
            one(FT),
        )
        sno_res = step_snow_shaft_1m(
            sw.mp, tps, sw.vc, ρ0_env, T0_env, ρa0_old, q_vap0, c_v0,
            ρq_sno_sh_0, Δm_exp_s, F_sno_sh_in, w_sno_sh_above, a_sh,
            up.ε_sno_sh, dz_eff, inv_dz, V_k, sw.dt,
        )
        ρq_sno_sh_new = sno_res.ρq_sno_sh_new
        F_sno_sh_out = sno_res.F_sno_sh_out
        w_sno_sh_k = sno_res.w_sno_sh_k
        q̄_sno_sh = sno_res.q̄_sno_sh
        edmf_fvs.P_sno_sh_fv[k] = F_sno_sh_out / max(A_bot, floatmin(FT))
        Δm_melt = sno_res.Δm_melt
        sh_res = step_rain_shaft_1m(
            sw.mp, tps, sw.vc, ρ0_env, T0_env, ρa0_old, q_vap0, ρq_sh_0,
            Δm_melt > z ? Δm_exp_r + Δm_melt : Δm_exp_r, F_sh_in, w_sh_above,
            a_sh, up.ε_sh, dz_eff, inv_dz, V_k, sw.dt,
        )
        ρq_sh_new = sh_res.ρq_sh_new
        F_sh_out = sh_res.F_sh_out
        w_sh_k = sh_res.w_sh_k
        q̄_sh = sh_res.q̄_sh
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
        if F_sno_sh_in > z
            F_in_0 = SA.SVector{4, FT}(
                F_in_0[1], F_in_0[2], F_in_0[3], F_in_0[4] + F_sno_sh_in,
            )
            w_above_0 = SA.SVector{4, FT}(
                w_above_0[1],
                w_above_0[2],
                w_above_0[3],
                max(w_above_0[4], w_sno_sh_above),
            )
        end
        edmf_fvs.ρq_sh_fv[k] = z
        edmf_fvs.ρq_sno_sh_fv[k] = z
    end

    return (;
        q0_env,
        qt0_env,
        F_in_0,
        w_above_0,
        q1_ode,
        ρa1_new_eff,
        qt1_new_eff,
        ρe1_post,
        ρq_sh_0,
        ρq_sh_new,
        F_sh_out,
        w_sh_k,
        q̄_sh,
        ρq_sno_sh_0,
        ρq_sno_sh_new,
        F_sno_sh_out,
        w_sno_sh_k,
        q̄_sno_sh,
        in_conv_cloud,
    )
end

# ============================================================================
# Protected convective precipitation shafts of the 1M EDMFX sweep
# ============================================================================
#
# Rain and snow of a cloudy updraft cell fall out laterally into a rain and a
# snow shaft that descend through the convective cloud next to the updraft,
# shielded from the environment microphysics. The shaft masses
# `Y.c.shaft_ρq_rai` and `Y.c.shaft_ρq_sno` [kg/m³] are parts of the grid-mean
# rain and snow `Y.c.ρq_rai` and `Y.c.ρq_sno`; below the cloud, the shaft
# fluxes join the environment precipitation.
#
# The shaft quantities are vectors in the species order `(lcl, icl, rai, sno)`
# of the sweep, with zero cloud liquid and cloud ice.

# Vector in the species order of the sweep with rain `q_rai` and snow `q_sno`.
@inline precip_vector(q_rai::FT, q_sno::FT) where {FT} =
    SA.SVector{4, FT}(zero(FT), zero(FT), q_rai, q_sno)

# Cubic Hermite step `3 t² − 2 t³` with `t = clamp(x / x_0 − 1, 0, 1)`: `0` for
# `x ≤ x_0`, `1` for `x ≥ 2 x_0`.
@inline function smooth_onset(x, x_0)
    t = clamp(x / x_0 - 1, zero(x), one(x))
    return t * t * (3 - 2 * t)
end

"""
    snow_shaft_export_gate(up, a¹, z, z_sfc, H_cld)

Factor `g_sno = S(H_cld / 2R, Π_lo) / (1 + (2R / Δ_h)²)` in `[0, 1]` on the rate
at which updraft snow enters the snow shaft, for an updraft of area fraction
`a¹` and radius `R` (`plume_radius`) at height `z` above the surface height
`z_sfc`, in a cloud of connected depth `H_cld`.

The first factor (`S`, `smooth_onset`) opens the shaft where the aspect ratio
`H_cld / 2R` of the cloud rises from `Π_lo = up.asp_lo` to `2 Π_lo`. The second
factor is the unresolved fraction of a plume of diameter `2R` at the horizontal
grid scale `Δ_h = up.Δ_h`: `1` for `Δ_h ≫ 2R` and in a single column
(`Δ_h = Inf`), `1/2` at `Δ_h = 2R`, and `(Δ_h / 2R)²` for `Δ_h ≪ 2R`.
"""
@inline function snow_shaft_export_gate(up, a¹, z, z_sfc, H_cld)
    (; scale_height, a_min, a_max, c_R, R_max) = up.closure_consts
    D = 2 * plume_radius(scale_height, a¹, a_min, a_max, z, z_sfc, c_R, R_max)
    return smooth_onset(H_cld / D, up.asp_lo) / (1 + (D / up.Δ_h)^2)
end

"""
    connected_cloud_depth!(H, b, Δz, n)

Set `H[k] = Σ_j Δz[j] min_{m between k and j} b[m]` for `k ≤ n`: the depth of
the layers `j` of thickness `Δz[j]` that connect to layer `k`, each weighted by
the smallest support `b ∈ [0, 1]` between the two. A layer without support
(`b[k] = 0`) has `H[k] = 0` and disconnects the layers on its two sides.

The sums of layer `k` run downward and upward from it to the nearest layer
without support, so the work of a column is the sum of the squared layer
counts of its clouds.
"""
@inline function connected_cloud_depth!(H, b, Δz, n)
    z = zero(eltype(H))
    @inbounds for k in 1:n
        H_k = b[k] * Δz[k]
        b_min = b[k]
        j = k - 1
        while (j >= 1) && (b_min > z)
            b_min = min(b_min, b[j])
            H_k += b_min * Δz[j]
            j -= 1
        end
        b_min = b[k]
        j = k + 1
        while (j <= n) && (b_min > z)
            b_min = min(b_min, b[j])
            H_k += b_min * Δz[j]
            j += 1
        end
        H[k] = H_k
    end
    return H
end

# Connected cloud depth `H_cld` of a column (`connected_cloud_depth!`). The
# cloud support of a cell rises from `0` where its updraft has the cloud
# condensate `q_cloud_min` to `1` at `2 q_cloud_min`. The support column `b_col`
# is scratch.
struct ConnectedCloudDepthKernel{FT}
    q_cloud_min::FT
end

@inline function (kernel::ConnectedCloudDepthKernel)(
    H_col, b_col, Yc_col, ρ1_col, Δz_col,
)
    sgs1 = Yc_col.sgsʲs.:(1)
    nz = column_length(Yc_col.ρ)
    @inbounds for k in 1:nz
        sub_m = _sweep_subdomain_masses(Yc_col.ρ[k], sgs1.ρa[k], ρ1_col[k])
        b_k = smooth_onset(sgs1.q_lcl[k] + sgs1.q_icl[k], kernel.q_cloud_min)
        b_col[k] = ifelse(sub_m.has_updraft, b_k, zero(b_k))
    end
    connected_cloud_depth!(H_col, b_col, Δz_col, nz)
    return nothing
end

"""
    set_connected_cloud_depth!(ᶜH_cld, Y, p, q_cloud_min)

Set `ᶜH_cld` to the connected depth [m] of the convective cloud around each
cell, from the updraft cloud condensate at the start of the sweep and the
threshold `q_cloud_min`. The snow export of a cell reads it after the updraft
step (`step_edmfx_precip_shaft!`), so a cloud enters the aspect-ratio gate one
microphysics step after it forms.

Uses `p.scratch.ᶜtemp_scalar_3`.
"""
function set_connected_cloud_depth!(ᶜH_cld, Y, p, q_cloud_min)
    DataLayouts.foreach_column(
        ConnectedCloudDepthKernel(q_cloud_min),
        Fields.field_values(ᶜH_cld),
        Fields.field_values(p.scratch.ᶜtemp_scalar_3),
        Fields.field_values(Y.c),
        Fields.field_values(p.precomputed.ᶜρʲs.:(1)),
        Fields.field_values(Fields.Δz_field(Y.c));
        serial = Val(true),
    )
    return nothing
end

"""
    no_precip_shaft(FT)

State of the shafts of a cell for `_sweep_grid_mean_update`, here of a cell
without shaft precipitation:

  - `F_in`, `F_out`: mass fluxes [kg/s] through the top and bottom faces, and
    `F_e_in`, the energy flux [W] through the top face.
  - `ρq_0`, `ρq_new`: resident masses [kg/m³] before and after the step.
  - `w`: fall speeds [m/s].
  - `q̄`: mean contents over the step per unit environment density.
"""
@inline function no_precip_shaft(::Type{FT}) where {FT}
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    return (;
        F_in = z4, F_e_in = z, ρq_0 = z4, ρq_new = z4, F_out = z4, w = z4,
        q̄ = z4,
    )
end

# What the shafts of a cell hand to the cell below: the mass fluxes `F` [kg/s],
# the energy flux `F_e` [W], and the fall speeds `w` [m/s].
@inline no_shaft_carry(::Type{FT}) where {FT} =
    (; F = zero(SA.SVector{4, FT}), F_e = zero(FT), w = zero(SA.SVector{4, FT}))
@inline shaft_carry_below(shaft, update) =
    (; F = shaft.F_out, F_e = update.F_e_out_sh, shaft.w)

"""
    shaft_export_fraction(v, w_up, gate, τ, dt)

Fraction `1 − exp(−gate (Δt / τ) v / (v + w_up))` of the updraft precipitation
with fall speed `v` that leaves an updraft of vertical velocity `w_up ≥ 0`
laterally over `dt`: precipitation falls out at the rate `1 / τ` where it falls
faster than the updraft rises, and stays in the updraft where the updraft lofts
it. `τ = 0` turns the export off.
"""
@inline function shaft_export_fraction(v, w_up, gate, τ, dt)
    τ > zero(τ) || return zero(dt)
    fall_weight = v / max(v + w_up, floatmin(v))
    return -expm1(-(gate * fall_weight / τ) * dt)
end

# Move rain and snow of updraft cell `k` into the shafts
# (`shaft_export_fraction`, with the gate `g_sno` on snow) at the updraft
# temperature. The updraft loses the exported mass with its static energy; its
# dry air, cloud condensate, and passive tracers are conserved, and its
# temperature is unchanged. Returns the updraft step `up_res` after the export
# and the exported masses `Δm` [kg/m³]; the grid-mean energy balance assigns the
# energy of the exported precipitation to the environment.
Base.@propagate_inbounds @inline function export_updraft_precip_to_shaft!(
    tps, up, up_fvs, edmf_fvs, k::Int, ρa1_old, up_res, uvw1, Φ_k, g_sno,
    dt::FT,
) where {FT}
    z = zero(FT)
    w1_up = max(z, uvw1.w)
    ρa1 = up_fvs.ρa1_fv[k]
    qt1 = up_fvs.qt1_fv[k]
    q1 = SA.SVector{4, FT}(
        up_fvs.ql1_fv[k], up_fvs.qi1_fv[k], up_fvs.qr1_fv[k], up_fvs.qs1_fv[k],
    )
    f_r = shaft_export_fraction(up_res.w1_k[3], w1_up, one(FT), up.τ_rai_sh, dt)
    f_s = shaft_export_fraction(up_res.w1_k[4], w1_up, g_sno, up.τ_sno_sh, dt)
    Δm = precip_vector(f_r * (ρa1 * q1[3]), f_s * (ρa1 * q1[4]))
    # Updrafts without precipitation keep their state.
    sum(Δm) > z || return (up_res, zero(Δm))
    # The export leaves dry air in the updraft and takes at most its water.
    Δm_max = max(z, min(ρa1 - floatmin(FT), ρa1 * qt1))
    Δm *= min(one(FT), Δm_max / sum(Δm))

    T1 = edmf_fvs.T1_fv[k]
    ρa1_new = max(floatmin(FT), ρa1 - sum(Δm))
    inv_ρa1_new = one(FT) / ρa1_new
    qt1_new = max(z, (ρa1 * qt1 - sum(Δm)) * inv_ρa1_new)
    q1_new = max.(z, (ρa1 .* q1 .- Δm) .* inv_ρa1_new)
    ΔE =
        Δm[3] * (TD.internal_energy_liquid(tps, T1) + Φ_k) +
        Δm[4] * (TD.internal_energy_ice(tps, T1) + Φ_k)
    up_fvs.ρa1_fv[k] = ρa1_new
    up_fvs.mse1_fv[k] = (ρa1 * up_fvs.mse1_fv[k] - ΔE) * inv_ρa1_new
    up_fvs.qt1_fv[k] = qt1_new
    _set4!(up_fvs.q1_fvs, k, q1_new)
    _rescale_passive_sgs!(up_fvs.passive1_fvs, k, ρa1 * inv_ρa1_new)
    q1_liq = q1_new[1] + q1_new[3]
    q1_ice = q1_new[2] + q1_new[4]
    edmf_fvs.ρ1_fv[k] = max(
        eps(FT),
        TD.air_density(tps, T1, edmf_fvs.p_fv[k], qt1_new, q1_liq, q1_ice),
    )
    e_int1 = TD.internal_energy(tps, T1, qt1_new, q1_liq, q1_ice)
    up_res = (;
        up_res...,
        q1_ode = max.(z, up_res.q1_ode .- Δm ./ ρa1_old),
        ρa1_new_eff = ρa1_new,
        qt1_new_eff = qt1_new,
        ρe1_post = ρa1_new * (e_int1 + norm_sqr(uvw1) / 2 + Φ_k),
    )
    return (up_res, Δm)
end

@inline shaft_terminal_velocity(::TD.Liquid) = _terminal_velocity_1m_rain
@inline shaft_terminal_velocity(::TD.Ice) = _terminal_velocity_1m_snow

"""
    shaft_loss(::TD.Liquid, mp, tps, air, q_rai, ε)
    shaft_loss(::TD.Ice, mp, tps, air, q_sno, ε)

Phase change of shaft precipitation in the environment `air`: evaporation of
rain of in-shaft content `q_rai`, or melting of snow of in-shaft content
`q_sno`. Returns the 1-moment `rate` [kg/kg/s], the specific latent internal
energy `Δe` [J/kg], and the largest loss `Δq_max` over a step [kg per kg of
environment air].

The air in the rain shaft has the vapor content `q_sat − ε (q_sat − q_vap)`:
saturated for `ε = 0`, that of the environment for `ε = 1`. The evaporation is
at most the mass `(q_sat − q_vap) / (1 + Δe ∂q_sat/∂T / c_v)` that saturates the
environment as it cools it. The melt does not depend on `ε` and is at most the
mass that cools the environment to freezing.
"""
@inline function shaft_loss(::TD.Liquid, mp, tps, air, q_rai, ε)
    (; ρ, T, q_vap, c_v) = air
    z = zero(q_rai)
    q_sat = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
    deficit = max(z, q_sat - q_vap)
    q_tot = q_sat - ε * deficit + q_rai
    rate =
        -CM1.conv_q_rai_to_q_vap(
            mp.processes.rain_condensation_evaporation, mp, tps,
            (; q_tot, q_lcl = z, q_icl = z, q_rai, q_sno = z), (; ρ, T),
        )
    Δe = TD.internal_energy_vapor(tps, T) - TD.internal_energy_liquid(tps, T)
    ∂q_sat_∂T = TD.∂q_vap_sat_∂T(tps, T, ρ, TD.Liquid())
    return (; rate, Δe, Δq_max = deficit / (1 + Δe * ∂q_sat_∂T / c_v))
end
@inline function shaft_loss(::TD.Ice, mp, tps, air, q_sno, _)
    (; ρ, T, q_vap, c_v) = air
    z = zero(q_sno)
    rate = CM1.conv_q_sno_to_q_rai(
        mp.processes.snow_melt, mp, tps,
        (; q_tot = q_vap + q_sno, q_lcl = z, q_icl = z, q_rai = z, q_sno),
        (; ρ, T),
    )
    Δe = TD.internal_energy_liquid(tps, T) - TD.internal_energy_ice(tps, T)
    return (; rate, Δe, Δq_max = c_v * max(z, T - TD.Parameters.T_freeze(tps)) / Δe)
end

# Step of the rain shaft (`phase = TD.Liquid()`) or the snow shaft
# (`phase = TD.Ice()`) in a cell of the convective cloud: the mass `ρq_start`
# [kg/m³] and the inflow `F_in` [kg/s] from above sediment over the shaft area
# `a_sh` with the loss of `shaft_loss`. Returns the mass `ρq_new`, the outflow
# `F_out`, the fall speed `w`, and the mean content `q̄` of the shaft, with the
# loss `Δq_loss` [kg per kg of environment air] and the temperature change `ΔT`
# of the environment that it causes. The function is a call in the kernels that
# step the shafts, which keeps the registers of its rate evaluation out of
# theirs.
@noinline function step_precip_shaft_1m(
    phase, mp, tps, vc::VelocityConfig1M, air, ρq_start, F_in, w_above, a_sh, ε,
    dz_eff, V_k, dt::FT,
) where {FT}
    z = zero(FT)
    # Cells without shaft precipitation skip the rate evaluation.
    ((ρq_start > z) | (F_in > z)) ||
        return (; ρq_new = z, F_out = z, w = z, q̄ = z, Δq_loss = z, ΔT = z)
    q_start = ρq_start / air.ρ
    S_in = F_in / (air.ρ * V_k)
    w, q̄ = _two_step_sedimentation_velocity(
        shaft_terminal_velocity(phase), vc, air.ρ, q_start, S_in, w_above,
        dz_eff, dt, Concentrated(inv(a_sh)),
    )
    q_sh = q̄ / a_sh
    (; rate, Δe, Δq_max) = shaft_loss(phase, mp, tps, air, q_sh, ε)
    # The shaft of mean content `q̄` loses at most `Δq_max` over the step.
    D_loss = min(
        rate / max(q_sh, floatmin(FT)),
        Δq_max / max(air.inv_a0 * q̄ * dt, floatmin(FT)),
    )
    D_sed = w / dz_eff
    st = _exponential_sedimentation_step(q_start, S_in * dt, (D_sed + D_loss) * dt)
    Δq_loss = air.inv_a0 * (D_loss * st.x_mean * dt)
    return (;
        ρq_new = air.ρ * st.x_new,
        F_out = (air.ρ * V_k) * (D_sed * st.x_mean),
        w,
        q̄,
        Δq_loss,
        ΔT = -Δq_loss * Δe / air.c_v,
    )
end

"""
    step_edmfx_precip_shaft!(
        sw, up_fvs, edmf_fvs, geom_k, z_sfc, k, sub_m, entry, up_res, uₕ_k,
        w_above_0, sh_above,
    )

Step of the protected precipitation shafts in cell `k`, between the updraft
step `up_res` and the environment step of the cell, with the fluxes and fall
speeds `sh_above` of the shafts of the cell above (`shaft_carry_below`), the
entry state `entry` of the cell (`edmfx_cell_entry_state`), its geometry
`geom_k` (`sweep_cell_geometry`), and the surface height `z_sfc`. The column
sweep and the worklist kernels both call it, so the two take the same
arithmetic.

In a cell of the convective cloud (an updraft whose cloud condensate after its
step exceeds `sw.updraft.q_cloud_min`), updraft rain and snow enter the shafts
(`export_updraft_precip_to_shaft!`), and the shafts take a step
(`step_precip_shaft_1m`): first the snow shaft, then the rain shaft with the
melt. The resident shaft masses leave the environment pools `q0_env` and
`qt0_env` together, which leaves the cloud water `q_tot − q_rai − q_sno` of the
environment unchanged, so the environment step and its SGS nodes act on the
precipitation outside the shafts. The environment step follows the shaft step:
it starts from the temperature and vapor that the evaporation and melting of
the shafts leave.

Elsewhere, the shaft fluxes from above enter the environment inflow `F_in_0`,
and the cell has no shaft mass after the step, which returns the resident mass
to the environment.

Returns `entry` with the environment pools `q0_env`, `qt0_env`, temperature
`T0_env`, and inflow `F_in_0` for the environment step, the fall speeds
`w_above_0` of that inflow, the updraft step `up_res` after the export, and the
state `shaft` of the shafts (`no_precip_shaft`).
"""
Base.@propagate_inbounds @inline function step_edmfx_precip_shaft!(
    sw::Coupled1MColumnSweep{true}, up_fvs, edmf_fvs, geom_k, z_sfc, k::Int,
    sub_m, entry, up_res, uₕ_k, w_above_0, sh_above,
)
    FT = typeof(sw.dt)
    z = zero(FT)
    (; tps, dt) = sw
    up = sw.updraft
    # The shafts exist only in the convective cloud.
    if !(
        sub_m.has_updraft &&
        up_res.q1_ode[1] + up_res.q1_ode[2] > up.q_cloud_min
    )
        return (;
            entry = (; entry..., F_in_0 = entry.F_in_0 .+ sh_above.F),
            w_above_0 = max.(w_above_0, sh_above.w),
            up_res,
            shaft = (;
                no_precip_shaft(FT)..., F_in = sh_above.F, F_e_in = sh_above.F_e,
            ),
        )
    end

    (; lg_k, Φ_k, V_k, A_bot, dz_eff) = geom_k
    g_sno = snow_shaft_export_gate(
        up, sub_m.a1_eff, lg_k.coordinates.z, z_sfc, edmf_fvs.H_cld_fv[k],
    )
    up_res, Δm = export_updraft_precip_to_shaft!(
        tps, up, up_fvs, edmf_fvs, k, sub_m.ρa1_old, up_res,
        _draft_uvw_at_cell(uₕ_k, edmf_fvs.u31_fv, k, lg_k), Φ_k, g_sno, dt,
    )

    (; q0_env, qt0_env, T0_env, ρ0_env) = entry
    (; ρa0_old) = sub_m
    air = (;
        ρ = ρ0_env,
        T = T0_env,
        q_vap = max(z, qt0_env - sum(q0_env)),
        c_v = TD.cv_m(
            tps, qt0_env, q0_env[1] + q0_env[3], q0_env[2] + q0_env[4],
        ),
        # Environment density per environment mass in the cell volume.
        inv_a0 = ρ0_env / ρa0_old,
    )
    (ρq_rai_sh_fv, ρq_sno_sh_fv) = edmf_fvs.ρq_sh_fvs
    ρq_0 = precip_vector(
        clamp(ρq_rai_sh_fv[k], z, ρa0_old * q0_env[3]),
        clamp(ρq_sno_sh_fv[k], z, ρa0_old * q0_env[4]),
    )
    q_0 = ρq_0 ./ ρa0_old
    q0_env = max.(z, q0_env .- q_0)
    qt0_env = max(sum(q0_env), qt0_env - sum(q_0))

    ρq_start = ρq_0 .+ Δm
    a_sh = min(max(sub_m.a1_eff, up.a_sh_min), one(FT))
    sno = step_precip_shaft_1m(
        TD.Ice(), sw.mp, tps, sw.vc, air, ρq_start[4], sh_above.F[4],
        sh_above.w[4], a_sh, up.ε_rai_sh, dz_eff, V_k, dt,
    )
    air = (; air..., T = air.T + sno.ΔT)
    rai = step_precip_shaft_1m(
        TD.Liquid(), sw.mp, tps, sw.vc, air,
        ρq_start[3] + ρa0_old * sno.Δq_loss, sh_above.F[3], sh_above.w[3], a_sh,
        up.ε_rai_sh, dz_eff, V_k, dt,
    )
    edmf_fvs.P_sno_sh_fv[k] = sno.F_out / A_bot
    return (;
        entry = (;
            entry...,
            q0_env,
            qt0_env = qt0_env + rai.Δq_loss,
            T0_env = air.T + rai.ΔT,
        ),
        w_above_0,
        up_res,
        shaft = (;
            F_in = sh_above.F,
            F_e_in = sh_above.F_e,
            ρq_0,
            ρq_new = precip_vector(rai.ρq_new, sno.ρq_new),
            F_out = precip_vector(rai.F_out, sno.F_out),
            w = precip_vector(rai.w, sno.w),
            q̄ = precip_vector(rai.q̄, sno.q̄),
        ),
    )
end

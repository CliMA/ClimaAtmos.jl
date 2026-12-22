# ----------------------------------------------------------------------------
# Per-cell helpers shared by the grid-mean and EDMFX 2-moment sweeps
# ----------------------------------------------------------------------------

# 2-moment `MS.coupled_step` for the warm-rain masses, numbers, inflows, and
# decay rates as `MS.WarmRain2M` states. The function is compiled once per
# constraint and parameter set and called from each cell and subdomain, which
# keeps the step out of the body of every caller.
@noinline function _coupled_step_2m(
    constraint,
    cm2p,
    tps,
    ρ::FT,
    T::FT,
    q_tot::FT,
    x::MS.WarmRain2M{FT},
    S_in::MS.WarmRain2M{FT},
    D_sed::MS.WarmRain2M{FT},
    dt::FT,
) where {FT <: AbstractFloat}
    step = MS.coupled_step(
        MS.Microphysics2Moment(),
        constraint,
        cm2p,
        tps,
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
    _is_empty_condensate_and_inflow(q, S_in, z) &
    (n[1] <= z) &
    (n[2] <= z) &
    (S_n_in[1] <= z) &
    (S_n_in[2] <= z) &
    (dn_act <= z) || return false
    return _is_subsaturated_clear_air(tps, ρ, T, q_tot, Val(false), false)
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
is `MS.FixedDensityEnergy()` for a grid-mean or EDMF environment cell and
`MS.FixedPressureEnthalpy()` for an EDMF updraft.

Cloud liquid and rain take an `MS.coupled_step`: the microphysics and the
sedimentation through the cell act together, with each mass and number falling
at its own speed, evaluated for the cell content with the inflow of the step.
The process rates are those of the means of the masses and numbers over the
step, so rain that enters the cell collects its cloud liquid and evaporates in
the step in which it arrives. The activation rate fills the cell with droplets
as an inflow of number. Cloud ice and snow sediment only
(`_exponential_sedimentation_step`). Vapor is the residual of the total water: it takes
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
        tps, ρ, T, q_tot, q, n, S_in, S_n_in, dn_act,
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
    sb = cm2p.warm_rain.seifert_beheng
    ϵ = ϵ_numerics(FT)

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
    mm_1m = NonEquilibriumMicrophysics1M()
    w_i = terminal_velocity(
        mm_1m, Chen2022TerminalVelocity(), @name(q_icl), nothing, cmc, cm1p, ρ,
        q_fall[2],
    )
    w_s = terminal_velocity(
        mm_1m, Blk1MTerminalVelocity(), @name(q_sno), nothing, cmc, cm1p, ρ,
        q_fall[4],
    )

    # The warm-rain step holds vapor, cloud liquid, and rain.
    warm = _coupled_step_2m(
        constraint,
        cm2p,
        tps,
        ρ,
        T,
        q_tot - q[2] - q[4],
        MS.WarmRain2M{FT}(q[1], n[1], q[3], n[2]),
        MS.WarmRain2M{FT}(S_in[1], S_n_in[1] + dn_act, S_in[3], S_n_in[2]),
        MS.WarmRain2M{FT}(w_l, w_nl, w_r, w_nr) * inv_dz,
        dt,
    )
    # Cloud ice and snow sediment without sources in this step.
    icl = _exponential_sedimentation_step(q[2], S_in[2] * dt, w_i * inv_dz * dt)
    sno = _exponential_sedimentation_step(q[4], S_in[4] * dt, w_s * inv_dz * dt)
    (; x_new, x_out) = warm
    return (;
        q_new = SA.SVector{4, FT}(x_new.q_lcl, icl.x_new, x_new.q_rai, sno.x_new),
        q_out = SA.SVector{4, FT}(x_out.q_lcl, icl.x_out, x_out.q_rai, sno.x_out),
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
        seasalt_num = aero_col.seasalt_num[k]
        seasalt_mean_radius =
            aero_col.seasalt_mean_radius[k]
        sulfate_num = aero_col.sulfate_num[k]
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
        pap,
    )
end

# Field values of the grid-mean state and diagnostic fall speeds shared by the
# grid-mean and EDMFX 2-moment sweeps.
@inline _column_values_2m(Yc_col, pre_col) = (;
    ρ_fv = Yc_col.ρ,
    ρe_fv = Yc_col.ρe_tot,
    ρqt_fv = Yc_col.ρq_tot,
    ρql_fv = Yc_col.ρq_lcl,
    ρqi_fv = Yc_col.ρq_icl,
    ρqr_fv = Yc_col.ρq_rai,
    ρqs_fv = Yc_col.ρq_sno,
    ρq_fvs = (Yc_col.ρq_lcl, Yc_col.ρq_icl, Yc_col.ρq_rai, Yc_col.ρq_sno),
    ρnl_fv = Yc_col.ρn_lcl,
    ρnr_fv = Yc_col.ρn_rai,
    w_fvs = (pre_col.ᶜwₗ, pre_col.ᶜwᵢ, pre_col.ᶜwᵣ, pre_col.ᶜwₛ),
    wnl_fv = pre_col.ᶜwₙₗ,
    wnr_fv = pre_col.ᶜwₙᵣ,
)

# Clear stale diagnostic fall speeds when a cell becomes inert on a later
# substep.
Base.@propagate_inbounds @inline function _zero_cell_fall_speeds_2m!(
    col, k::Int, z,
)
    _set4!(col.w_fvs, k, (z, z, z, z))
    col.wnl_fv[k] = z
    col.wnr_fv[k] = z
    return nothing
end

# ----------------------------------------------------------------------------
# Unified 2-moment sweep (grid mean and PrognosticEDMFX)
# ----------------------------------------------------------------------------

"""
    Coupled2MColumnSweep{HasUpdraft, CM2P, CM1P, CMC, TPS, PAP, UP, FT} <: ColumnSweep

Column functor of the coupled warm-rain 2-moment microphysics and sedimentation
for the grid mean (`HasUpdraft = false`) or with one prognostic updraft
(`HasUpdraft = true`). Advances one column over `n_sub` substeps of `dt_sub`,
scanning top-down: each cell takes the mass, number, and energy fluxes leaving
the cell above, steps its condensate masses and numbers (`_cell_step_2m`), and
passes its outflow down. With `HasUpdraft`, separate updraft and environment
shafts redistribute across the tilted updraft boundary, the updraft closes its
`mse` balance (`_sweep_updraft_post_state`), and the grid mean and environment
close the total energy balance (`_sweep_grid_mean_update`).

# Fields

  - `cm2p`: 2-moment microphysics parameters (`CMP.Microphysics2MParams` with
    warm rain only).
  - `cm1p`: 1-moment microphysics parameters, for the snow fall speed.
  - `cmc`: cloud parameters: fall speeds of cloud liquid and ice, and aerosol
    activation.
  - `tps`: thermodynamics parameters.
  - `pap`: prescribed aerosol parameters for droplet activation from `aero_col`,
    or `nothing` (no activation; `aero_col` is empty).
  - `updraft`: `nothing` when `!HasUpdraft`; otherwise `(; passive_names, turbconv_model)`.
  - `dt_sub`: substep [s].
  - `n_sub`: number of substeps.
"""
struct Coupled2MColumnSweep{HasUpdraft, CM2P, CM1P, CMC, TPS, PAP, UP, FT} <:
       ColumnSweep
    cm2p::CM2P
    cm1p::CM1P
    cmc::CMC
    tps::TPS
    pap::PAP
    updraft::UP
    dt_sub::FT
    n_sub::Int
end

# Sweep with the given `HasUpdraft`; the remaining type parameters are those of
# the arguments.
function Coupled2MColumnSweep{HasUpdraft}(
    cm2p::CM2P, cm1p::CM1P, cmc::CMC, tps::TPS, pap::PAP, updraft::UP,
    dt_sub::FT, n_sub::Int,
) where {HasUpdraft, CM2P, CM1P, CMC, TPS, PAP, UP, FT}
    return Coupled2MColumnSweep{HasUpdraft, CM2P, CM1P, CMC, TPS, PAP, UP, FT}(
        cm2p, cm1p, cmc, tps, pap, updraft, dt_sub, n_sub,
    )
end

# Advance the updraft subdomain in cell `k` of a 2M EDMFX sweep, updating
# updraft prognostics and caches in place.
Base.@propagate_inbounds @inline function _step_updraft_2m!(
    sw::Coupled2MColumnSweep{true},
    up_fvs,
    edmf_fvs,
    aero_col,
    k::Int,
    sub_m,
    qt1,
    q1,
    n1,
    F_in_1,
    Fn_in_1,
    FhΦ_1,
    lg_k,
    Φ_k,
    V_k,
    inv_dz,
)
    FT = typeof(sw.dt_sub)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    z2 = zero(SA.SVector{2, FT})
    if !sub_m.has_updraft
        return (;
            F_mass_out_1 = z4,
            F_n_out_1 = z2,
            F_hΦ_out_1 = z,
            F_K_out_1 = z,
            w1 = z4,
            wn1 = z2,
            q1_new = q1,
            n1_new = n1,
            ρa1_new_eff = z,
            qt1_new_eff = z,
            ρe1_post = z,
        )
    end
    tps = sw.tps
    dt = sw.dt_sub
    uvw1 = Geometry.UVWVector(edmf_fvs.u1_fv[k], lg_k)
    inv_m1 = one(FT) / (sub_m.ρa1_old * V_k)
    T1 = edmf_fvs.T1_fv[k]
    p_k = edmf_fvs.p_fv[k]
    dn_act_1 = _activation_tendency_2m(
        sw.pap, aero_col, k, sw.cmc, sw.cm2p, tps,
        sub_m.ρ1_k, T1, p_k, uvw1.w, qt1, q1, n1, dt,
    )
    step1 = _cell_step_2m(
        MS.FixedPressureEnthalpy(),
        sw.cm2p, sw.cm1p, sw.cmc, tps, sub_m.ρ1_k, T1, qt1, q1, n1,
        F_in_1 .* inv_m1, Fn_in_1 .* inv_m1, dn_act_1, inv_dz, dt,
    )
    q1_new = step1.q_new
    n1_new = step1.n_new
    w1 = step1.w
    wn1 = step1.w_n

    c1 = _commit_updraft_step!(
        tps,
        up_fvs,
        edmf_fvs,
        k,
        sub_m.ρa1_old,
        qt1,
        q1_new,
        step1.q_out,
        F_in_1,
        FhΦ_1,
        w1,
        uvw1,
        p_k,
        Φ_k,
        V_k,
        dt,
    )
    F_n_out_1 = step1.n_out .* c1.scale_1
    up_fvs.nl1_fv[k] = n1_new[1] * c1.mass_ratio_1
    up_fvs.nr1_fv[k] = n1_new[2] * c1.mass_ratio_1
    return (;
        c1.F_mass_out_1,
        F_n_out_1,
        c1.F_hΦ_out_1,
        c1.F_K_out_1,
        w1,
        wn1,
        q1_new,
        n1_new,
        c1.ρa1_new_eff,
        c1.qt1_new_eff,
        c1.ρe1_post,
    )
end

@inline (sw::Coupled2MColumnSweep{false})(
    Yc_col,
    geom_col,
    pre_col,
    sfc_col,
    aero_col,
) = _coupled_2m_sweep!(sw, Yc_col, geom_col, pre_col, nothing, sfc_col, aero_col)

@inline (sw::Coupled2MColumnSweep{true})(
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
    aero_col,
) = _coupled_2m_sweep!(sw, Yc_col, geom_col, pre_col, edmf_col, sfc_col, aero_col)

@inline function _coupled_2m_sweep!(
    sw::Coupled2MColumnSweep{HasUpdraft},
    Yc_col,
    geom_col,
    pre_col,
    edmf_col,
    sfc_col,
    aero_col,
) where {HasUpdraft}
    FT = typeof(sw.dt_sub)
    tps = sw.tps
    cm2p = sw.cm2p
    cm1p = sw.cm1p
    cmc = sw.cmc
    dt = sw.dt_sub
    constraint = MS.FixedDensityEnergy()

    col = _column_values_2m(Yc_col, pre_col)

    lg_fv = geom_col.ᶜlg
    flg_fv = geom_col.ᶠlg
    dξ_fv = geom_col.ᶠ∂ξ³∂x³
    Φ_fv = geom_col.ᶜΦ

    u_fv = HasUpdraft ? nothing : pre_col.ᶜu
    p_fv = HasUpdraft ? edmf_col.ᶜp : pre_col.ᶜp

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
            nl1_fv = sgs1.n_lcl,
            nr1_fv = sgs1.n_rai,
            passive1_fvs = _passive_updraft_field_values(sgs1, sw.updraft.passive_names),
        )
    else
        nothing
    end
    edmf_fvs = if HasUpdraft
        (;
            ρ1_fv = edmf_col.ᶜρ¹,
            T1_fv = edmf_col.ᶜT¹,
            u1_fv = edmf_col.ᶜu¹,
            T0_fv = edmf_col.ᶜT⁰,
            p_fv = edmf_col.ᶜp,
            u0_fv = edmf_col.ᶜu⁰,
        )
    else
        nothing
    end

    nz = column_length(Yc_col.ρ)
    z = zero(FT)
    z4 = zero(SA.SVector{4, FT})
    z2 = zero(SA.SVector{2, FT})
    sfc_sum = zero(SA.SVector{3, FT})
    has_pap = !isnothing(sw.pap)

    @inbounds for sub in 1:sw.n_sub
        F_mass_in_0 = z4
        F_n_in_0 = z2
        F_e_in_0 = z
        F_mass_in_1 = HasUpdraft ? z4 : nothing
        F_n_in_1 = HasUpdraft ? z2 : nothing
        F_hΦ_in_1 = HasUpdraft ? z : nothing
        F_K_in_1 = HasUpdraft ? z : nothing
        F_K_in_0 = HasUpdraft ? z : nothing
        a1_above = HasUpdraft ? z : nothing
        any_active = false
        clear_stale_w = sub > 1

        for k′ in 1:nz
            k = nz + 1 - k′
            ρ_old = col.ρ_fv[k]
            ρql_k = col.ρql_fv[k]
            ρqi_k = col.ρqi_fv[k]
            ρqr_k = col.ρqr_fv[k]
            ρqs_k = col.ρqs_fv[k]
            ρnl_k = col.ρnl_fv[k]
            ρnr_k = col.ρnr_fv[k]
            ρqt_old = col.ρqt_fv[k]

            if HasUpdraft
                ρa1_k_raw = up_fvs.ρa1_fv[k]
                sub_m = _sweep_subdomain_masses(ρ_old, ρa1_k_raw, edmf_fvs.ρ1_fv[k])
            else
                inv_ρ_old = one(FT) / ρ_old
                ρe_old = col.ρe_fv[k]
                lg_k = lg_fv[k]
                uvw0 = Geometry.UVWVector(u_fv[k], lg_k)
                Φ_k = Φ_fv[k]
                qt0 = max(z, ρqt_old * inv_ρ_old)
            end

            # Fast exit for dry, condensate- and number-free cells with no
            # inflow from above.
            no_gs_inflow =
                (ρql_k == z) &
                (ρqi_k == z) &
                (ρqr_k == z) &
                (ρqs_k == z) &
                (ρnl_k == z) &
                (ρnr_k == z) &
                (ρqt_old >= z) &
                (sum(F_mass_in_0) <= z) &
                (sum(F_n_in_0) <= z)
            if HasUpdraft
                if no_gs_inflow &
                   (sum(F_mass_in_1) <= z) &
                   (sum(F_n_in_1) <= z)
                    qt1_e = up_fvs.qt1_fv[k]
                    updraft_inert = if !sub_m.has_updraft
                        true
                    else
                        (up_fvs.ql1_fv[k] == z) &
                        (up_fvs.qi1_fv[k] == z) &
                        (up_fvs.qr1_fv[k] == z) &
                        (up_fvs.qs1_fv[k] == z) &
                        (up_fvs.nl1_fv[k] == z) &
                        (up_fvs.nr1_fv[k] == z) &
                        (qt1_e >= z) &
                        (sub_m.ρa1_old * qt1_e <= ρqt_old) &
                        (ρa1_k_raw == sub_m.ρa1_old) &&
                            _is_subsaturated_clear_air(
                                tps,
                                sub_m.ρ1_k,
                                edmf_fvs.T1_fv[k],
                                qt1_e,
                                Val(false),
                                has_pap,
                            )
                    end
                    if updraft_inert
                        T0_e = edmf_fvs.T0_fv[k]
                        ρ0_e, qt0_e = _sweep_dry_environment_state(
                            tps,
                            sw.updraft.turbconv_model,
                            ρ_old,
                            ρqt_old,
                            ρa1_k_raw,
                            sub_m.ρa1_old,
                            sub_m.ρa0_old,
                            qt1_e,
                            T0_e,
                            p_fv[k],
                        )
                        if _is_subsaturated_clear_air(
                            tps, ρ0_e, T0_e, qt0_e, Val(false), has_pap,
                        )
                            if clear_stale_w
                                _zero_cell_fall_speeds_2m!(col, k, z)
                            end
                            F_mass_in_1 = z4
                            F_mass_in_0 = z4
                            F_n_in_1 = z2
                            F_n_in_0 = z2
                            F_hΦ_in_1 = z
                            F_K_in_1 = z
                            F_e_in_0 = z
                            F_K_in_0 = z
                            a1_above = sub_m.a1_eff
                            continue
                        end
                    end
                end
            else
                if no_gs_inflow
                    e_int_e =
                        _internal_energy_from_total(ρe_old * inv_ρ_old, uvw0, Φ_k)
                    T_e = TD.air_temperature(tps, e_int_e, qt0, z, z)
                    if _is_subsaturated_clear_air(
                        tps, ρ_old, T_e, qt0, Val(false), has_pap,
                    )
                        if clear_stale_w
                            _zero_cell_fall_speeds_2m!(col, k, z)
                        end
                        F_mass_in_0 = z4
                        F_n_in_0 = z2
                        F_e_in_0 = z
                        continue
                    end
                end
            end
            any_active = true

            if HasUpdraft
                ρe_old = col.ρe_fv[k]
                Φ_k = Φ_fv[k]
                lg_k = lg_fv[k]
            end
            V_k = lg_k.J
            A_bot = flg_fv[k].J * dξ_fv[k]
            inv_dz = A_bot / max(V_k, floatmin(FT))

            if HasUpdraft
                tc = sw.updraft.turbconv_model
                qt_gs_pos = max(z, ρqt_old)
                ρq_k = SA.SVector{4, FT}(ρql_k, ρqi_k, ρqr_k, ρqs_k)
                ρq_gs_pos = max.(z, ρq_k)
                ρn_k = SA.SVector{2, FT}(ρnl_k, ρnr_k)
                ρn_gs_pos = max.(z, ρn_k)
                if ρa1_k_raw == z
                    qt1 = z
                    q1 = z4
                    n1 = z2
                    inv_ρ_old = one(FT) / max(ρ_old, eps(FT))
                    q0 = ρq_gs_pos .* inv_ρ_old
                    qt0 = max(sum(q0), qt_gs_pos * inv_ρ_old)
                    n0 = ρn_gs_pos .* inv_ρ_old
                else
                    qt1_k = up_fvs.qt1_fv[k]
                    ql1_k = up_fvs.ql1_fv[k]
                    qi1_k = up_fvs.qi1_fv[k]
                    qr1_k = up_fvs.qr1_fv[k]
                    qs1_k = up_fvs.qs1_fv[k]
                    nl1_k = up_fvs.nl1_fv[k]
                    nr1_k = up_fvs.nr1_fv[k]
                    qt1, q1 = _sweep_updraft_entry_pools(
                        sub_m.ρa1_old,
                        qt_gs_pos,
                        qt1_k,
                        SA.SVector{4, FT}(ql1_k, qi1_k, qr1_k, qs1_k),
                        ρq_gs_pos,
                    )
                    n1 = _cap_updraft_pool.(
                        max.(z, SA.SVector{2, FT}(nl1_k, nr1_k)),
                        ρn_gs_pos,
                        sub_m.ρa1_old,
                    )
                    sgsʲs_k = ((;
                        ρa = ρa1_k_raw,
                        q_tot = qt1_k,
                        q_lcl = ql1_k,
                        q_icl = qi1_k,
                        q_rai = qr1_k,
                        q_sno = qs1_k,
                        n_lcl = nl1_k,
                        n_rai = nr1_k,
                    ),)
                    ρa⁰_k = ρa⁰(ρ_old, sgsʲs_k, tc)
                    w_env = sgs_weight_function(ρa⁰_k / ρ_old, tc.a_half)
                    q0, qt0 = _sweep_environment_water_pools(
                        sgsʲs_k,
                        w_env,
                        ρ_old,
                        ρa⁰_k,
                        sub_m.ρa1_old,
                        sub_m.ρa0_old,
                        ρq_k,
                        ρq_gs_pos,
                        q1,
                        ρqt_old,
                        qt_gs_pos,
                        qt1,
                    )
                    n0 = SA.SVector{2, FT}(
                        _sweep_environment_value(
                            @name(n_lcl), ρn_k[1], ρ_old, sgsʲs_k, ρa⁰_k,
                            w_env, ρn_gs_pos[1], sub_m.ρa1_old, n1[1], sub_m.ρa0_old,
                        ),
                        _sweep_environment_value(
                            @name(n_rai), ρn_k[2], ρ_old, sgsʲs_k, ρa⁰_k,
                            w_env, ρn_gs_pos[2], sub_m.ρa1_old, n1[2], sub_m.ρa0_old,
                        ),
                    )
                end

                transfer = _shaft_transfer_fractions(a1_above, sub_m.a1_eff)
                F_in_1 = _shaft_into_updraft(F_mass_in_1, F_mass_in_0, transfer)
                F_in_0 = _shaft_into_environment(F_mass_in_1, F_mass_in_0, transfer)
                Fn_in_1 = _shaft_into_updraft(F_n_in_1, F_n_in_0, transfer)
                Fn_in_0 = _shaft_into_environment(F_n_in_1, F_n_in_0, transfer)
                FhΦ_1 = _shaft_into_updraft(F_hΦ_in_1, F_e_in_0, transfer)

                up_res = _step_updraft_2m!(
                    sw, up_fvs, edmf_fvs, aero_col, k, sub_m, qt1, q1, n1,
                    F_in_1, Fn_in_1, FhΦ_1, lg_k, Φ_k, V_k, inv_dz,
                )

                uvw0 = Geometry.UVWVector(edmf_fvs.u0_fv[k], lg_k)
                T0 = edmf_fvs.T0_fv[k]
                ρ0 = max(
                    eps(FT),
                    TD.air_density(
                        tps, T0, p_fv[k], qt0, q0[1] + q0[3], q0[2] + q0[4],
                    ),
                )
                ρa0_old = sub_m.ρa0_old
            else
                thermo0 = _grid_mean_cell_thermo(
                    tps, ρe_old, inv_ρ_old, uvw0, Φ_k, qt0,
                    ρql_k, ρqi_k, ρqr_k, ρqs_k,
                )
                q0 = thermo0.q
                T0 = thermo0.T
                n0 = max.(z, SA.SVector{2, FT}(ρnl_k, ρnr_k) .* inv_ρ_old)
                ρ0 = ρ_old
                ρa0_old = ρ_old
                F_in_0 = F_mass_in_0
                Fn_in_0 = F_n_in_0
            end

            inv_m0 = one(FT) / (ρa0_old * V_k)
            dn_act_0 = _activation_tendency_2m(
                sw.pap, aero_col, k, cmc, cm2p, tps,
                ρ0, T0, p_fv[k], uvw0.w, qt0, q0, n0, dt,
            )
            step0 = _cell_step_2m(
                constraint,
                cm2p, cm1p, cmc, tps, ρ0, T0, qt0, q0, n0,
                F_in_0 .* inv_m0, Fn_in_0 .* inv_m0, dn_act_0, inv_dz, dt,
            )
            scale_0 = (ρa0_old * V_k) / max(dt, floatmin(FT))
            F_mass_out_0 = step0.q_out .* scale_0
            F_n_out_0 = step0.n_out .* scale_0

            if HasUpdraft
                (;
                    ρ_new, ρqt_new, ρq_new, ρq_keep, ρe_new, T0_post, F_e_out_0,
                    F_K_out_0, F_e_out_1,
                ) = _sweep_grid_mean_update(
                    tps,
                    ρ_old,
                    ρqt_old,
                    ρe_old,
                    ρq_gs_pos,
                    ρa0_old,
                    sub_m.ρa1_old,
                    q0,
                    step0.q_new,
                    step0.q_out,
                    q1,
                    up_res.q1_new,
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
                    up_res.ρa1_new_eff,
                    up_res.qt1_new_eff,
                    up_res.ρe1_post,
                    step0.w,
                    uvw0,
                    Φ_k,
                    V_k,
                    dt,
                )
                edmf_fvs.T0_fv[k] = T0_post
                ρn_keep = SA.SVector{2, FT}(ρq_keep[1], ρq_keep[3])
                ρn_new =
                    max.(
                        z,
                        ρn_gs_pos .+ ρa0_old .* (step0.n_new .- n0) .+
                        sub_m.ρa1_old .* (up_res.n1_new .- n1),
                    ) .* ρn_keep
                if sub_m.has_updraft && !all(==(one(FT)), ρq_keep)
                    _scale4!(up_fvs.q1_fvs, k, ρq_keep)
                    up_fvs.nl1_fv[k] *= ρn_keep[1]
                    up_fvs.nr1_fv[k] *= ρn_keep[2]
                end
                w_gs = grid_mean_fall_speed.(
                    (
                        ρa0_old .* step0.q_new .* step0.w .+
                        sub_m.ρa1_old .* up_res.q1_new .* up_res.w1
                    ) .* ρq_keep,
                    ρq_new,
                    z,
                )
                wn_gs = grid_mean_fall_speed.(
                    (
                        ρa0_old .* step0.n_new .* step0.w_n .+
                        sub_m.ρa1_old .* up_res.n1_new .* up_res.wn1
                    ) .* ρn_keep,
                    ρn_new,
                    z,
                )
            else
                Δρ_sed = (dt / V_k) * (sum(F_in_0) - sum(F_mass_out_0))
                ρ_new = ρ_old + Δρ_sed
                ρqt_new = ρqt_old + Δρ_sed
                ρq_new = step0.q_new .* ρ_old
                ρq_keep = ones(SA.SVector{4, FT})
                ρqt_cap = max(z, ρqt_new)
                if sum(ρq_new) > ρqt_cap
                    ρq_new, ρq_keep = _cap_condensate_to_budget(ρq_new, ρqt_cap)
                end
                F_e_out_0 = if sum(step0.q_out) > z
                    _, f_out, _ = _donor_post_microphysics_temperature_and_energy_out(
                        tps,
                        ρ_old,
                        ρe_old,
                        F_e_in_0,
                        V_k,
                        dt,
                        ρ_new,
                        ρqt_new,
                        ρq_new,
                        step0.q_out,
                        step0.w,
                        uvw0,
                        Φ_k,
                    )
                    f_out
                else
                    z
                end
                ρe_new = ρe_old + (dt / V_k) * (F_e_in_0 - F_e_out_0)
                ρn_new = SA.SVector{2, FT}(
                    ρ_old * step0.n_new[1] * ρq_keep[1],
                    ρ_old * step0.n_new[2] * ρq_keep[3],
                )
                w_gs = step0.w
                wn_gs = step0.w_n
            end

            col.ρ_fv[k] = ρ_new
            col.ρqt_fv[k] = ρqt_new
            _set4!(col.ρq_fvs, k, ρq_new)
            col.ρnl_fv[k] = ρn_new[1]
            col.ρnr_fv[k] = ρn_new[2]
            col.ρe_fv[k] = ρe_new

            _set4!(col.w_fvs, k, w_gs)
            col.wnl_fv[k] = wn_gs[1]
            col.wnr_fv[k] = wn_gs[2]

            F_mass_in_0 = F_mass_out_0
            F_n_in_0 = F_n_out_0
            if HasUpdraft
                F_mass_in_1 = up_res.F_mass_out_1
                F_n_in_1 = up_res.F_n_out_1
                F_hΦ_in_1 = up_res.F_hΦ_out_1
                F_K_in_1 = up_res.F_K_out_1
                F_e_in_0 = F_e_out_0 - F_K_out_0
                F_K_in_0 = F_K_out_0
                a1_above = sub_m.a1_eff
            else
                F_e_in_0 = F_e_out_0
            end

            if k == 1
                F_mass_sfc =
                    HasUpdraft ? (F_mass_out_0 + up_res.F_mass_out_1) :
                    F_mass_out_0
                F_e_sfc = HasUpdraft ? (F_e_out_0 + F_e_out_1) : F_e_out_0
                sfc_sum += _surface_fluxes(F_mass_sfc, F_e_sfc, A_bot)
            end
        end
        any_active || break
    end

    _write_surface!(sfc_col, sfc_sum * (one(FT) / sw.n_sub))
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
    options.dt_sub_2m > zero(FT) || throw(
        ArgumentError("dt_sub_2m must be positive, got $(options.dt_sub_2m)"),
    )
    not_quadrature(p.atmos.sgs_quadrature) || error(
        "SGS quadrature is not implemented for 2-moment microphysics",
    )
    tps = CAP.thermodynamics_params(p.params)
    cm2p = CAP.microphysics_2m_params(p.params)
    cm1p = CAP.microphysics_1m_params(p.params)
    cmc = CAP.microphysics_cloud_params(p.params)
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
        pap_raw, (; seasalt_num, seasalt_mean_radius, sulfate_num)
    else
        nothing, ()
    end

    n_sub = max(1, Int(cld(dt, options.dt_sub_2m)))
    dt_sub = dt / FT(n_sub)

    geom = _sweep_geometry(Y, p)
    sfc = _sweep_surface(p)
    fall_speeds = (;
        p.precomputed.ᶜwₗ,
        p.precomputed.ᶜwᵢ,
        p.precomputed.ᶜwᵣ,
        p.precomputed.ᶜwₛ,
        p.precomputed.ᶜwₙₗ,
        p.precomputed.ᶜwₙᵣ,
    )
    z = zero(FT)
    unrolled_foreach(values(fall_speeds)) do field
        fill!(parent(field), z)
    end

    if turbconv_model isa PrognosticEDMFX
        n_mass_flux_subdomains(turbconv_model) == 1 ||
            error("Coupled EDMFX microphysics sweep supports a single updraft")
        edmf = (;
            ᶜρ¹ = p.precomputed.ᶜρʲs.:(1),
            ᶜT¹ = p.precomputed.ᶜTʲs.:(1),
            ᶜu¹ = set_draft_velocities!(p.scratch.ᶜtemp_C123s, Y, p).:(1),
            p.precomputed.ᶜT⁰,
            p.precomputed.ᶜp,
            p.precomputed.ᶜu⁰,
        )
        updraft = (; passive_names = passive_sgs_tracer_names(Y), turbconv_model)
        sw = Coupled2MColumnSweep{true}(
            cm2p,
            cm1p,
            cmc,
            tps,
            pap,
            updraft,
            dt_sub,
            n_sub,
        )
        foreach_column_sweep(
            sw,
            Y.c,
            geom,
            fall_speeds,
            edmf,
            sfc,
            aero,
        )
    else
        pre = (; p.precomputed.ᶜu, p.precomputed.ᶜp, fall_speeds...)
        sw = Coupled2MColumnSweep{false}(
            cm2p,
            cm1p,
            cmc,
            tps,
            pap,
            nothing,
            dt_sub,
            n_sub,
        )
        foreach_column_sweep(
            sw,
            Y.c,
            geom,
            pre,
            sfc,
            aero,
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

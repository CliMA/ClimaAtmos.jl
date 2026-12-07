"""
    Coupled1MSweep{HasSGS, HasPrecipFrac}

Column sweeps of the coupled 1-moment microphysics and sedimentation. The two
static flags select the cell step of the grid mean or the EDMF environment:

  - `HasSGS`: the step is averaged over the subgrid distribution of temperature
    and total water (`_sgs_cell_step_1m`), and the precipitation falls inside a
    shaft ([`PrecipShaft`](@ref)).
  - `HasPrecipFrac`: the sweep diagnoses the precipitation area fraction
    `ᶜprecip_frac` from the cloud fraction by maximum-random overlap.

Subtypes hold the fields `mp`, `tps`, `vc`, `sgs_quad`, `sgs_opts`, `dt`,
`f_decay`, `q_precip_min`, and `cf_floor` that the shared cell helpers read.
"""
abstract type Coupled1MSweep{HasSGS, HasPrecipFrac} <: ColumnSweep end

"""
    _subgrid_placements_1m(sw, pre_col, k, is_top, a_p_above)

Subgrid placements for the fall speeds of the grid-mean or environment cell at
level `k`, as `(; a_p_cand, cloud_place, precip_place)`:

  - `a_p_cand`: precipitation area fraction that the cell takes if it holds
    precipitation, by maximum-random overlap: the larger of its cloud fraction and
    the fraction `a_p_above` of the cell above, the latter reduced by the factor
    `f_decay`. The top cell (`is_top`) takes its cloud fraction.
  - `cloud_place`: cloud condensate concentrated in the cloud fraction, which is
    bounded below by `cf_floor`; `cf_floor = 1` spreads it over the cell.
  - `precip_place`: the precipitation shaft of area fraction `a_p_cand`, bounded
    below by `precip_frac_floor`.
"""
@inline function _subgrid_placements_1m(
    sw::Coupled1MSweep{HasSGS, HasPrecipFrac},
    pre_col,
    k,
    is_top,
    a_p_above,
) where {HasSGS, HasPrecipFrac}
    FT = typeof(sw.dt)
    a_p_cand = if HasPrecipFrac
        cf = max(zero(FT), Fields.field_values(pre_col.ᶜcf)[k])
        is_top ? cf : min(one(FT), max(cf, sw.f_decay * a_p_above))
    else
        one(FT)
    end
    cf_scale = if sw.cf_floor < one(FT)
        cf_sed = Fields.field_values(pre_col.ᶜcf_sed)[k]
        inv(clamp(cf_sed, sw.cf_floor, one(FT)))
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
`a_p_cand` where the mean precipitation content `q̄_precip` of the step exceeds
`q_precip_min`, and zero elsewhere. Sweeps without `HasPrecipFrac` return one.
"""
@inline function _set_precip_fraction!(
    sw::Coupled1MSweep{<:Any, HasPrecipFrac},
    pre_col,
    k,
    q̄_precip,
    a_p_cand,
) where {HasPrecipFrac}
    FT = typeof(sw.dt)
    HasPrecipFrac || return one(FT)
    a_p = ifelse(q̄_precip > sw.q_precip_min, a_p_cand, zero(FT))
    @inbounds Fields.field_values(pre_col.ᶜprecip_frac)[k] = a_p
    return a_p
end

"""
    _sweep_cell_step_1m(
        sw, constraint, pre_col, k, ρ, T, w_air, q_tot, q, S_in, D_sed, a_p,
    )

Cell step of the grid mean or the EDMF environment at level `k`, as
`(; q_new, q_out)`: `_sgs_cell_step_1m` with the subgrid moments of the cell
and the precipitation area fraction `a_p` for sweeps with `HasSGS`, and
`_cell_step_1m` otherwise.
"""
@inline function _sweep_cell_step_1m(
    sw::Coupled1MSweep{HasSGS},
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
        Fields.field_values(pre_col.ᶜT′T′)[k],
        Fields.field_values(pre_col.ᶜq′q′)[k],
        Fields.field_values(pre_col.ᶜcorr_Tq)[k],
        Fields.field_values(pre_col.ᶜsgs_moments)[k],
        Fields.field_values(pre_col.ᶜα)[k],
        a_p,
        sw.dt,
    )
end

"""
    Coupled1MGridMeanSweep{HasSGS, HasPrecipFrac}

Top-down column sweep of the coupled 1-moment microphysics and sedimentation of
the grid mean. Each cell takes the sedimentation flux of the cell above as its
inflow, advances its species with `BMT.coupled_step_1m` at fixed density and
energy, and passes its outflow to the cell below. The sweep updates `ρ`,
`ρe_tot`, `ρq_tot`, and the four species, and writes the fall speeds and the
surface fluxes.

# Fields

  - `mp`: 1-moment microphysics parameters.
  - `tps`: thermodynamics parameters.
  - `vc`: [`VelocityConfig1M`](@ref) of the fall speeds.
  - `sgs_quad`: SGS quadrature (read with `HasSGS`).
  - `sgs_opts`: `SGSMicrophysicsOptions` of the node condensate and the
    precipitation shaft.
  - `dt`: time step [s].
  - `f_decay`: overlap factor of the precipitation fraction with the cell above.
  - `q_precip_min`: precipitation content above which a cell has a precipitation
    fraction [kg/kg].
  - `cf_floor`: lower bound of the cloud fraction in which sedimenting cloud
    condensate is concentrated; one spreads it over the cell.
"""
struct Coupled1MGridMeanSweep{HasSGS, HasPrecipFrac, MP, TPS, VC, SGQ, SGO, FT} <:
       Coupled1MSweep{HasSGS, HasPrecipFrac}
    mp::MP
    tps::TPS
    vc::VC
    sgs_quad::SGQ
    sgs_opts::SGO
    dt::FT
    f_decay::FT
    q_precip_min::FT
    cf_floor::FT
end

@inline function (sw::Coupled1MGridMeanSweep)(
    Yc_col,
    geom_col,
    pre_col,
    sfc_col,
)
    FT = typeof(sw.dt)
    tps = _unwrapped(sw.tps)
    constraint = BMT.FixedDensityEnergy()

    ρ_fv = Fields.field_values(Yc_col.ρ)
    ρe_fv = Fields.field_values(Yc_col.ρe_tot)
    ρqt_fv = Fields.field_values(Yc_col.ρq_tot)
    ρql_fv = Fields.field_values(Yc_col.ρq_lcl)
    ρqi_fv = Fields.field_values(Yc_col.ρq_icl)
    ρqr_fv = Fields.field_values(Yc_col.ρq_rai)
    ρqs_fv = Fields.field_values(Yc_col.ρq_sno)

    lg_fv = Fields.field_values(geom_col.ᶜlg)
    flg_fv = Fields.field_values(geom_col.ᶠlg)
    dξ_fv = Fields.field_values(geom_col.ᶠ∂ξ³∂x³)
    Φ_fv = Fields.field_values(geom_col.ᶜΦ)

    u_fv = Fields.field_values(pre_col.ᶜu)
    wl_fv = Fields.field_values(pre_col.ᶜwₗ)
    wi_fv = Fields.field_values(pre_col.ᶜwᵢ)
    wr_fv = Fields.field_values(pre_col.ᶜwᵣ)
    ws_fv = Fields.field_values(pre_col.ᶜwₛ)

    nz = Spaces.nlevels(axes(Yc_col.ρ))

    F_mass_in = zero(SA.SVector{4, FT})
    F_e_in = zero(FT)
    w_above = zero(SA.SVector{4, FT})
    a_p_above = zero(FT)

    @inbounds for step_idx in 0:(nz - 1)
        k = nz - step_idx
        ρ_old = ρ_fv[k]
        inv_ρ_old = one(FT) / ρ_old
        ρe_old = ρe_fv[k]
        ρqt_old = ρqt_fv[k]

        lg_k = lg_fv[k]
        V_k = lg_k.J
        A_bot = flg_fv[k].J * dξ_fv[k]
        dz_eff = V_k / max(A_bot, floatmin(FT))

        q_tot0 = ρqt_old * inv_ρ_old
        q0 = _partition_nonneg_condensates(
            q_tot0,
            ρql_fv[k] * inv_ρ_old,
            ρqi_fv[k] * inv_ρ_old,
            ρqr_fv[k] * inv_ρ_old,
            ρqs_fv[k] * inv_ρ_old,
        )

        uvw_k = Geometry.UVWVector(u_fv[k], lg_k)
        w_air = uvw_k.w
        Φ_k = Φ_fv[k]
        e_int_old = ρe_old * inv_ρ_old - norm_sqr(uvw_k) / 2 - Φ_k
        T0 = TD.air_temperature(
            tps,
            e_int_old,
            max(zero(FT), q_tot0),
            q0[1] + q0[3],
            q0[2] + q0[4],
        )

        S_in = F_mass_in .* (one(FT) / (ρ_old * V_k))

        (; a_p_cand, cloud_place, precip_place) =
            _subgrid_placements_1m(sw, pre_col, k, step_idx == 0, a_p_above)
        (; w, q̄) = _fall_speeds_1m(
            constraint,
            sw.mp,
            sw.tps,
            sw.vc,
            ρ_old,
            T0,
            w_air,
            q_tot0,
            q0,
            S_in,
            w_above,
            dz_eff,
            sw.dt,
            cloud_place,
            precip_place,
        )
        D_sed = w .* (one(FT) / max(dz_eff, floatmin(FT)))
        a_p_k = _set_precip_fraction!(sw, pre_col, k, q̄[3] + q̄[4], a_p_cand)

        (; q_new, q_out) = _sweep_cell_step_1m(
            sw,
            constraint,
            pre_col,
            k,
            ρ_old,
            T0,
            w_air,
            q_tot0,
            q0,
            S_in,
            D_sed,
            a_p_k,
        )

        scale_flux = (ρ_old * V_k) / max(sw.dt, floatmin(FT))
        F_mass_out = q_out .* scale_flux
        Δρ_sed = (sw.dt / V_k) * (sum(F_mass_in) - sum(F_mass_out))

        ρ_new = ρ_old + Δρ_sed
        ρqt_new = ρqt_old + Δρ_sed
        ρq_new = q_new .* ρ_old

        F_e_out = if sum(q_out) > zero(FT)
            _, f_out, _ = _donor_post_mp_temperature_and_energy_out(
                tps,
                ρ_old,
                ρe_old,
                F_e_in,
                V_k,
                sw.dt,
                ρ_new,
                ρqt_new,
                ρq_new,
                q_out,
                w,
                uvw_k,
                Φ_k,
            )
            f_out
        else
            zero(FT)
        end
        ρe_new = ρe_old + (sw.dt / V_k) * (F_e_in - F_e_out)

        ρ_fv[k] = ρ_new
        ρqt_fv[k] = ρqt_new
        ρql_fv[k] = ρq_new[1]
        ρqi_fv[k] = ρq_new[2]
        ρqr_fv[k] = ρq_new[3]
        ρqs_fv[k] = ρq_new[4]
        ρe_fv[k] = ρe_new

        wl_fv[k] = w[1]
        wi_fv[k] = w[2]
        wr_fv[k] = w[3]
        ws_fv[k] = w[4]

        F_mass_in = F_mass_out
        F_e_in = F_e_out
        w_above = w
        a_p_above = a_p_k

        if k == 1
            inv_A_sfc = one(FT) / max(A_bot, floatmin(FT))
            Fields.field_values(sfc_col.rain)[] =
                -(F_mass_out[3] + F_mass_out[1]) * inv_A_sfc
            Fields.field_values(sfc_col.snow)[] =
                -(F_mass_out[4] + F_mass_out[2]) * inv_A_sfc
            Fields.field_values(sfc_col.energy)[] = -F_e_out * inv_A_sfc
        end
    end
end

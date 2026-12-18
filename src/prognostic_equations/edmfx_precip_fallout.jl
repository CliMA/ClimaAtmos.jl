#####
##### Updraft precipitation fallout (opt-in; `edmf_updraft_precip_fallout_timescale`)
#####

import CloudMicrophysics.Microphysics1M as CM1

# With 1M microphysics the PROPHET updraft keeps the rain and snow it forms
# (`q_raiʲ`, `q_snoʲ`) while its velocity exceeds their fall speed, so the
# loading lowers its buoyancy aloft. This opt-in tendency lets them fall out
# of updraft 1 on the time scale `τ_fo`
# (`edmf_updraft_precip_fallout_timescale`, default 0 = off), only where they
# fall relative to the updraft. With `k = min(1/τ_fo, 1/(2Δt))` (an
# explicit-step limiter), the velocity weight `β`
# (`edmf_updraft_precip_fallout_velocity_weight`, default 1), the updraft
# velocity `wʲ` at cell centers and the updraft terminal velocities `v_r`,
# `v_s` (`ᶜwᵣʲs`, `ᶜwₛʲs`, positive down),
#
#     k_x = k (1 − β + β clamp(1 − max(wʲ, 0)/v_x, 0, 1))   (x = r, s),
#     f_r = k_r max(q_raiʲ, 0),   f_s = k_s max(q_snoʲ, 0),   F = f_r + f_s,
#
# where the updraft holds more than a negligible area (`ρaʲ > ρ a_min`, else
# all rates are 0). With `β = 1` nothing falls out where the updraft carries
# the species up (`wʲ ≥ v_x`): the collector stays in the rising core, where
# accretion works, and only precipitation that already falls through the
# updraft leaves it (the lateral exit of a tilted or finite plume). `β = 0` is
# the unlimited lateral fallout `k_x = k`. The updraft tendencies are
#
#     ∂ρaʲ    += −max(ρaʲ, 0) F
#     ∂χʲ     += F χʲ − f_χ      (f_χ = f_r for q_rai, f_s for q_sno, 0 for
#                                 every other SGS tracer: concentration by the
#                                 mass loss)
#     ∂q_totʲ += −F (1 − q_totʲ)  (q_tot includes rain and snow in 1M)
#     ∂mseʲ   += −[f_r (e_l(Tʲ) + Φ − mseʲ) + f_s (e_i(Tʲ) + Φ − mseʲ)]
#
# with `e_l`, `e_i` the liquid and ice internal energies, so the
# precipitation leaves at the updraft temperature, `Tʲ` is unchanged by the
# removal, and the updraft gets lighter (less loading). For `ρaʲ ≥ 0`,
# `∂(ρaʲ q_raiʲ) = −ρaʲ f_r`, `∂(ρaʲ q_snoʲ) = −ρaʲ f_s`,
# `∂(ρaʲ mseʲ) = −ρaʲ [f_r (e_l + Φ) + f_s (e_i + Φ)]` and every other
# `ρaʲ χʲ` is unchanged.
#
# Where the released water goes is set by `edmf_updraft_precip_shaft`:
#
#   - 0 (default): it joins the environment at the same level. The grid mean
#     gets no tendency, so the environment (grid minus updraft) gains exactly
#     what the updraft loses, and the water then falls, evaporates or
#     sublimates with the environment microphysics.
#   - 1: above the updraft cloud base it falls in a precipitation shaft to the
#     level just below the cloud base (see the shaft section below).
#   - 2: above the updraft cloud base it falls through a precipitating shaft
#     with in-shaft melting and evaporation and a diagnostic downdraft (PDS;
#     see the PDS section at the end of the file).
#
# Explicit, in the remaining tendency of the ARK stages, so it acts on the
# updraft rain and snow left by the post-ARK column physics of the previous
# step (`step_column_physics!`, where the updraft microphysics forms them).
# Off: the tendency returns on the host before any broadcast, and the shaft
# cache is not allocated (`updraft_precip_shaft_quantities`; the PDS cache
# only in mode 2).
#
# Recommended (the settings tested in 1° coupled 1M forecasts; not the
# defaults, which keep everything off): `τ_fo = 300 s`, `β = 0`, shaft `1`
# and `edmf_updraft_precip_shaft_min_depth = 4000 m`; for the PDS the same
# with shaft `2` and the `edmf_pds_*` keys at their defaults.

"""
    updraft_precip_fallout_rate(p)

Fallout rate scale `k = min(1/τ_fo, 1/(2Δt))` [1/s] of the updraft rain and
snow, with `τ_fo = edmf_updraft_precip_fallout_timescale`; `0` when
`τ_fo = 0` (off).
"""
function updraft_precip_fallout_rate(p)
    FT = eltype(p.params)
    τ_fo = FT(CAP.edmf_updraft_precip_fallout_timescale(p.params))
    iszero(τ_fo) && return zero(FT)
    return min(one(FT) / τ_fo, one(FT) / (2 * FT(p.dt)))
end

"""
    fallout_velocity_factor(β, w, v)

Factor `1 − β + β clamp(1 − max(w, 0)/v, 0, 1)` of the fallout rate of a
species with terminal velocity `v` (positive down) in an updraft rising at
`w`; `1 − β` where `v ≤ 0`.
"""
@inline function fallout_velocity_factor(β, w, v)
    FT = typeof(w)
    o = zero(FT)
    falls = clamp(1 - max(w, o) / max(v, floatmin(FT)), o, one(FT))
    return 1 - β + β * ifelse(v > o, falls, o)
end

"""
    ᶜupdraft_center_w(Y)

Lazy vertical velocity [m/s] of updraft 1 at cell centers, the interpolated
physical `w` of its face velocity.
"""
function ᶜupdraft_center_w(Y)
    ᶠlg = Fields.local_geometry_field(Y.f)
    return @. lazy(ᶜinterp(get_physical_w(Y.f.sgsʲs.:(1).u₃, ᶠlg)))
end

"""
    ᶜupdraft_precip_fallout_rates(Y, p, k, ᶜk_mask = 1)

Lazy fallout rates `(f_r, f_s)` [1/s] of the rain and snow of updraft 1 (see
the file header) for the rate scale `k = updraft_precip_fallout_rate(p)`,
multiplied by the optional lazy factor `ᶜk_mask` (the shaft masks the rates
to its release levels and scales them by its depth weight).
"""
function ᶜupdraft_precip_fallout_rates(Y, p, k, ᶜk_mask = 1)
    FT = eltype(p.params)
    pc = p.precomputed
    β = FT(CAP.edmf_updraft_precip_fallout_velocity_weight(p.params))
    a_min = FT(CAP.min_area(CAP.turbconv_params(p.params)))
    sgsʲ = Y.c.sgsʲs.:(1)
    ᶜwʲ = ᶜupdraft_center_w(Y)
    ᶜv_r = pc.ᶜwᵣʲs.:(1)
    ᶜv_s = pc.ᶜwₛʲs.:(1)
    ᶜk = @. lazy(ifelse(sgsʲ.ρa > Y.c.ρ * a_min, k * ᶜk_mask, zero(k)))
    ᶜf_r = @. lazy(
        ᶜk * fallout_velocity_factor(β, ᶜwʲ, ᶜv_r) * max(sgsʲ.q_rai, 0),
    )
    ᶜf_s = @. lazy(
        ᶜk * fallout_velocity_factor(β, ᶜwʲ, ᶜv_s) * max(sgsʲ.q_sno, 0),
    )
    return (ᶜf_r, ᶜf_s)
end

"""
    fallout_tracer_loss(name, f_r, f_s)

Direct loss `f_χ` of the SGS tracer `name` by fallout: `f_r` for `q_rai`,
`f_s` for `q_sno`, `nothing` (none) for every other tracer.
"""
fallout_tracer_loss(::typeof(@name(q_rai)), f_r, f_s) = f_r
fallout_tracer_loss(::typeof(@name(q_sno)), f_r, f_s) = f_s
fallout_tracer_loss(_, f_r, f_s) = nothing

add_fallout_tracer_tendency!(ᶜχₜ, ᶜχ, ᶜF, ::Nothing) =
    (@. ᶜχₜ += ᶜF * ᶜχ; nothing)
add_fallout_tracer_tendency!(ᶜχₜ, ᶜχ, ᶜF, ᶜf) =
    (@. ᶜχₜ += ᶜF * ᶜχ - ᶜf; nothing)

"""
    edmfx_updraft_precip_fallout_tendency!(Yₜ, Y, p, t, turbconv_model, microphysics_model)

Explicit fallout of rain and snow from updraft 1 (see the file header), for
`PrognosticEDMFX` with 1M microphysics when
`edmf_updraft_precip_fallout_timescale > 0`; a no-op when it is 0, and an
error when it is positive with any other model. With
`edmf_updraft_precip_shaft = 0` it mutates `Yₜ.c.sgsʲs.:(1)` only; with `1`
it also moves the released water down the shaft
(`edmfx_updraft_precip_shaft_tendency!`), and with `2` through the
precipitating shaft and its downdraft (`edmfx_updraft_precip_pds_tendency!`).
Returns `nothing`.
"""
function edmfx_updraft_precip_fallout_tendency!(
    Yₜ,
    Y,
    p,
    t,
    turbconv_model,
    microphysics_model,
)
    k = updraft_precip_fallout_rate(p)
    iszero(k) && return nothing
    error(
        "edmf_updraft_precip_fallout_timescale > 0 requires turbconv: \
         prognostic_edmfx and 1M microphysics",
    )
end
function edmfx_updraft_precip_fallout_tendency!(
    Yₜ,
    Y,
    p,
    t,
    ::PrognosticEDMFX,
    ::NonEquilibriumMicrophysics1M,
)
    k = updraft_precip_fallout_rate(p)
    iszero(k) && return nothing
    shaft = CAP.edmf_updraft_precip_shaft(p.params)
    shaft == 2 && return edmfx_updraft_precip_pds_tendency!(Yₜ, Y, p, k)
    iszero(shaft) || return edmfx_updraft_precip_shaft_tendency!(Yₜ, Y, p, k)
    thp = CAP.thermodynamics_params(p.params)
    (ᶜf_r, ᶜf_s) = ᶜupdraft_precip_fallout_rates(Y, p, k)
    updraft_fallout_loss_tendency!(
        Yₜ.c.sgsʲs.:(1),
        Y.c.sgsʲs.:(1),
        Y,
        thp,
        p.precomputed.ᶜTʲs.:(1),
        p.core.ᶜΦ,
        ᶜf_r,
        ᶜf_s,
    )
    return nothing
end

"""
    updraft_fallout_loss_tendency!(sgsʲₜ, sgsʲ, Y, thp, ᶜTʲ, ᶜΦ, ᶜf_r, ᶜf_s)

Updraft side of the fallout (file header): the loss of rain and snow at the
rates `ᶜf_r`, `ᶜf_s` [1/s] from updraft 1, at the updraft temperature. Shared
by the same-level release and the shaft.
"""
function updraft_fallout_loss_tendency!(
    sgsʲₜ,
    sgsʲ,
    Y,
    thp,
    ᶜTʲ,
    ᶜΦ,
    ᶜf_r,
    ᶜf_s,
)
    ᶜF = @. lazy(ᶜf_r + ᶜf_s)
    @. sgsʲₜ.ρa -= max(sgsʲ.ρa, 0) * ᶜF
    @. sgsʲₜ.mse -=
        ᶜf_r * (TD.internal_energy_liquid(thp, ᶜTʲ) + ᶜΦ - sgsʲ.mse) +
        ᶜf_s * (TD.internal_energy_ice(thp, ᶜTʲ) + ᶜΦ - sgsʲ.mse)
    @. sgsʲₜ.q_tot -= ᶜF * (1 - sgsʲ.q_tot)
    MatrixFields.unrolled_foreach(sgs_tracer_names(Y)) do χ_name
        @inline
        ᶜχ = MatrixFields.get_field(sgsʲ, χ_name)
        ᶜχₜ = MatrixFields.get_field(sgsʲₜ, χ_name)
        add_fallout_tracer_tendency!(
            ᶜχₜ,
            ᶜχ,
            ᶜF,
            fallout_tracer_loss(χ_name, ᶜf_r, ᶜf_s),
        )
    end
    return nothing
end

"""
    check_updraft_precip_fallout(atmos, turbconv_params)

Build-time check of the opt-in updraft precipitation keys, which would
otherwise be silent no-ops: `edmf_updraft_precip_fallout_timescale > 0` and
`edmf_updraft_precip_shaft ≥ 1` need `PrognosticEDMFX` with one updraft and
1M microphysics. Errors otherwise; warns when the shaft is on while the
fallout is off. Returns `nothing`.
"""
function check_updraft_precip_fallout(atmos, turbconv_params)
    τ_fo = CAP.edmf_updraft_precip_fallout_timescale(turbconv_params)
    shaft = CAP.edmf_updraft_precip_shaft(turbconv_params)
    (τ_fo > 0 || shaft > 0) || return nothing
    supported =
        atmos.turbconv_model isa PrognosticEDMFX &&
        atmos.microphysics_model isa NonEquilibriumMicrophysics1M
    supported || error(
        "edmf_updraft_precip_fallout_timescale = $τ_fo and \
         edmf_updraft_precip_shaft = $shaft require turbconv: \
         prognostic_edmfx and 1M microphysics",
    )
    n_mass_flux_subdomains(atmos.turbconv_model) == 1 || error(
        "the updraft precipitation fallout supports one updraft only",
    )
    (shaft > 0 && iszero(τ_fo)) &&
        @warn "edmf_updraft_precip_shaft = $shaft does nothing while \
               edmf_updraft_precip_fallout_timescale = 0"
    return nothing
end

#####
##### Updraft precipitation shaft (opt-in; `edmf_updraft_precip_shaft = 1`)
#####

# With `edmf_updraft_precip_shaft = 1` (and `τ_fo > 0`) the rain and snow that
# leave updraft 1 above its cloud base do not join the environment at their own
# level (where, in clear air, they evaporate and sublimate aloft and cool and
# moisten the free troposphere) but fall in a saturated precipitation shaft to
# the grid level just below the updraft cloud base, as convective
# precipitation does in mass-flux schemes (Tiedtke 1989, Zhang and McFarlane
# 1995, Kain and Fritsch 1990). Per column:
#
#   - release levels: at or above the updraft cloud base `z_cb`, where
#     `wʲ > 0` and `ρaʲ > ρ a_min`; the updraft side is that of the same-level
#     release (`updraft_fallout_loss_tendency!`, rates masked to the release
#     levels), with release rates per volume `r = ρaʲ⁺ f_r`, `s = ρaʲ⁺ f_s`,
#     `m = r + s`;
#   - `z_cb`: the lowest center with `ρaʲ > 10 ρ a_min`, `wʲ > 0` and
#     `q_lclʲ + q_iclʲ > 1e-5` (none: no release in the column); `z_d`: the
#     center just below it (the first center if `z_cb` is the first); `z_m`:
#     the top of the contiguous layer, starting at `z_d`, with grid
#     `T ≥ T_freeze` (`z_m = z_d` if `T(z_d) < T_freeze`);
#   - optional depth gate `edmf_updraft_precip_shaft_min_depth` `D_min`
#     (0 = off): the release rate is scaled by a ramp of the updraft depth
#     `z_top − z_cb` from 0 at `D_min` to 1 at `D_min + 1 km`, with `z_top` the
#     top of the contiguous active layer from `z_cb`, so shallow
#     (trade-cumulus) updrafts keep their precipitation;
#   - column integrals (`column_integral_definite!`) `W = ∫m`, `R = ∫r`,
#     `S = ∫s` and `H = ∫[r (e_l(Tʲ) + Φ) + s (e_i(Tʲ) + Φ) + m K]`;
#   - grid tendencies: at the release levels `∂ρ = ∂ρq_tot = −m`,
#     `∂ρq_rai = −r`, `∂ρq_sno = −s`,
#     `∂ρe_tot = −[r (e_l(Tʲ) + Φ) + s (e_i(Tʲ) + Φ) + m K]`, so the
#     environment (grid minus updraft) is unchanged there; at `z_d`, `+W` to
#     `ρ` and `ρq_tot`, and all of it as rain at `T(z_d)` if
#     `T(z_d) ≥ T_freeze` (energy `E_d = W (e_l(T_d) + Φ_d + K_d)`), else `R`
#     as rain and `S` as snow at `T(z_d)` (`E_d` with their own phases); at
#     `z_m`, `ρe_tot += H − E_d`: the melting and warming of the shaft
#     precipitation (plus its potential-energy drop and kinetic-energy
#     difference), taken where it melts, not in the sub-cloud layer.
#
# Layer depths are the ones `column_integral_definite!` uses (`J/ΔA_bot`), so
# the column integrals of `ρ`, `ρq_tot` and `ρe_tot` are unchanged to
# round-off; `uₕ` and `u₃` are untouched. Explicit, in the remaining tendency.
# The shaft is instantaneous (no fall time) and loses nothing to evaporation
# on the way down; below `z_d` the deposited rain falls, evaporates and melts
# with the grid-mean microphysics.

"""
    UpdraftShaftColumnStep(ρa_ratio, q_c_min, T_freeze)

`isbits` reduction operator (bottom to top over cell centers) for the shaft
levels. Input `(z, T, Φ, K, ρ, ρaʲ, wʲ, q_cʲ)` (grid `T`, `Φ`, `K`, updraft
condensate `q_cʲ = q_lclʲ + q_iclʲ`); state `(z_cb, z_d, z_m, T_d, Φ_d, K_d, open, z_prev, T_prev, Φ_prev, K_prev, z_top, open_top)`, all of one float
type, with `z_cb = z_d = z_m = Inf` until the cloud base is found
(`ρaʲ > ρa_ratio ρ`, `wʲ > 0`, `q_cʲ > q_c_min`), `z_prev = −Inf` before the
first level, `open = 1` while the warm layer from `z_d` is unbroken, and
`z_top` the top of the contiguous layer from `z_cb` up with
`ρaʲ > ρa_ratio ρ` and `wʲ > 0` (the updraft top; `−Inf` until the cloud base
is found; `open_top = 1` while that layer is unbroken, so detached updraft
area aloft is ignored).
"""
struct UpdraftShaftColumnStep{FT}
    ρa_ratio::FT
    q_c_min::FT
    T_freeze::FT
end
@inline function (s::UpdraftShaftColumnStep)(state, input)
    (z_cb, z_d, z_m, T_d, Φ_d, K_d, open, z_prev, T_prev, Φ_prev, K_prev,
        z_top, open_top) = state
    (z, T, Φ, K, ρ, ρa, w, q_c) = input
    o = zero(z)
    l = one(z)
    found = isfinite(z_cb)
    active = (ρa > s.ρa_ratio * ρ) & (w > o)
    cloudy = active & (q_c > s.q_c_min)
    new = !found & cloudy
    first = isinf(z_prev)
    # Deposit level and its state, if the cloud base is here.
    zd_n = ifelse(first, z, z_prev)
    Td_n = ifelse(first, T, T_prev)
    Φd_n = ifelse(first, Φ, Φ_prev)
    Kd_n = ifelse(first, K, K_prev)
    z_cb = ifelse(new, z, z_cb)
    z_d = ifelse(new, zd_n, z_d)
    T_d = ifelse(new, Td_n, T_d)
    Φ_d = ifelse(new, Φd_n, Φ_d)
    K_d = ifelse(new, Kd_n, K_d)
    # Warm layer from z_d: starts at z_d, open if T(z_d) ≥ T_freeze; this
    # level extends it if it lies above z_d and is warm.
    z_m = ifelse(new, zd_n, z_m)
    open = ifelse(new, ifelse(Td_n >= s.T_freeze, l, o), open)
    extend = (found | (new & !first)) & (open > o)
    warm = T >= s.T_freeze
    z_m = ifelse(extend & warm, z, z_m)
    open = ifelse(extend & !warm, o, open)
    # Updraft top: contiguous active layer from z_cb (active at z_cb).
    open_top = ifelse(new, l, open_top)
    grow = (new | (found & (open_top > o))) & active
    z_top = ifelse(grow, z, z_top)
    open_top = ifelse(found & !active, o, open_top)
    return (z_cb, z_d, z_m, T_d, Φ_d, K_d, open, z, T, Φ, K, z_top, open_top)
end
@inline updraft_shaft_column_init(::Type{FT}) where {FT} = (
    FT(Inf), FT(Inf), FT(Inf), zero(FT), zero(FT), zero(FT), zero(FT),
    FT(-Inf), zero(FT), zero(FT), zero(FT), FT(-Inf), zero(FT),
)
@inline updraft_shaft_column_outputs(state) =
    (state[1], state[2], state[3], state[4], state[5], state[6], state[12])

"""
    shaft_depth_weight(z_cb, z_top, D_min)

Weight `∈ [0, 1]` of the shaft release in a column with updraft cloud base
`z_cb` and top `z_top`: 1 for `D_min = 0` (no gate), else a 1 km ramp of the
cloud depth `z_top − z_cb` from 0 at `D_min` to 1 at `D_min + 1 km`; 0 where
the column has no cloud base.
"""
@inline function shaft_depth_weight(z_cb, z_top, D_min)
    FT = typeof(z_cb)
    o = zero(FT)
    found = isfinite(z_cb) & isfinite(z_top)
    D = ifelse(found, z_top - z_cb, o)
    ramp = clamp((D - D_min) / FT(1000), o, one(FT))
    return ifelse(found, ifelse(D_min > o, ramp, one(FT)), o)
end

"""
    updraft_precip_shaft_on(atmos, params)

Whether the shaft runs (`edmfx_updraft_precip_shaft_tendency!`):
`PrognosticEDMFX` with 1M microphysics,
`edmf_updraft_precip_fallout_timescale > 0` and
`edmf_updraft_precip_shaft ≥ 1`, the same condition under which
`edmfx_updraft_precip_fallout_tendency!` takes the shaft branch. Decides at
build time whether the shaft cache is allocated.
"""
updraft_precip_shaft_on(atmos, params) =
    atmos.turbconv_model isa PrognosticEDMFX &&
    atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
    CAP.edmf_updraft_precip_fallout_timescale(params) > 0 &&
    CAP.edmf_updraft_precip_shaft(params) > 0

"""
    updraft_precip_pds_on(atmos, params)

Whether the PDS runs (`edmfx_updraft_precip_pds_tendency!`): the shaft is on
(`updraft_precip_shaft_on`) in mode `edmf_updraft_precip_shaft = 2`. Decides
at build time whether the PDS cache (`pds_quantities`) is allocated.
"""
updraft_precip_pds_on(atmos, params) =
    updraft_precip_shaft_on(atmos, params) &&
    CAP.edmf_updraft_precip_shaft(params) == 2

"""
    updraft_precip_shaft_quantities(Y, atmos, params)

2D cache fields of the shaft, allocated only when it is on
(`updraft_precip_shaft_on`; else, and for `params = nothing`, an empty
`NamedTuple`, so a run with the shaft off carries no shaft fields; zero until
the shaft runs): the reduce output `shaft_col::NTuple{7}` and its split
`shaft_zcb`, `shaft_zd`, `shaft_zm` (`Inf` where the column has no cloud base
once written), `shaft_Td`, `shaft_Φd`, `shaft_Kd`, `shaft_ztop`, the depth
weight `shaft_g` (`shaft_depth_weight`), the column integrals `shaft_W`,
`shaft_R`, `shaft_S` [kg m⁻² s⁻¹] and `shaft_H` [W m⁻²], the deposit energy
`shaft_Ed` [W m⁻²] and the bottom area factor `shaft_ΔA` (`J/Δz` on the
bottom face), and, only in mode 2 (`updraft_precip_pds_on`), the PDS fields
(`pds_quantities`).
"""
updraft_precip_shaft_quantities(Y, atmos, ::Nothing) = (;)
function updraft_precip_shaft_quantities(Y, atmos, params)
    updraft_precip_shaft_on(atmos, params) || return (;)
    FT = Spaces.undertype(axes(Y.c))
    level = Fields.level(Y.c.ρ, 1)
    c2() = (f = similar(level); fill!(parent(f), 0); f)
    shaft_col = similar(level, NTuple{7, FT})
    fill!(parent(shaft_col), 0)
    return (;
        shaft_col,
        shaft_zcb = c2(),
        shaft_zd = c2(),
        shaft_zm = c2(),
        shaft_Td = c2(),
        shaft_Φd = c2(),
        shaft_Kd = c2(),
        shaft_ztop = c2(),
        shaft_g = c2(),
        shaft_W = c2(),
        shaft_R = c2(),
        shaft_S = c2(),
        shaft_H = c2(),
        shaft_Ed = c2(),
        shaft_ΔA = c2(),
        # Precipitating shaft + downdraft (PDS; allocated only in mode 2).
        (updraft_precip_pds_on(atmos, params) ? pds_quantities(Y) : (;))...,
    )
end

"""
    shaft_deposit_energy(thp, T_freeze, W, R, S, T_d, Φ_d, K_d)

Energy [W m⁻²] of the shaft water `W = R + S` arriving at the deposit level:
all rain at `T_d` if `T_d ≥ T_freeze`, else rain `R` and snow `S` at `T_d`.
"""
@inline function shaft_deposit_energy(thp, T_freeze, W, R, S, T_d, Φ_d, K_d)
    e_l = TD.internal_energy_liquid(thp, T_d) + Φ_d + K_d
    e_i = TD.internal_energy_ice(thp, T_d) + Φ_d + K_d
    return ifelse(T_d >= T_freeze, W * e_l, R * e_l + S * e_i)
end

"""
    ᶜupdraft_precip_shaft_rates(Y, p, k)

Lazy fallout rates `(f_r, f_s)` [1/s] of updraft 1 for the shaft: those of
`ᶜupdraft_precip_fallout_rates`, masked to the release levels (at or above
`shaft_zcb`, with `wʲ > 0`) and scaled by the column's depth weight
`shaft_g`. Reads `shaft_zcb` and `shaft_g`, so it must follow
`set_updraft_precip_shaft_levels!`.
"""
function ᶜupdraft_precip_shaft_rates(Y, p, k)
    pc = p.precomputed
    o = zero(k)
    ᶜz = Fields.coordinate_field(Y.c).z
    ᶜwʲ = ᶜupdraft_center_w(Y)
    ᶜmask = @. lazy(ifelse((ᶜwʲ > o) & (ᶜz >= pc.shaft_zcb), pc.shaft_g, o))
    return ᶜupdraft_precip_fallout_rates(Y, p, k, ᶜmask)
end

"""
    set_updraft_precip_shaft_levels!(Y, p)

Runs the `UpdraftShaftColumnStep` reduce into `shaft_col`, splits it into
`shaft_zcb`, `shaft_zd`, `shaft_zm`, `shaft_Td`, `shaft_Φd`, `shaft_Kd` and
`shaft_ztop`, and sets the depth weight `shaft_g` (`shaft_depth_weight` with
`edmf_updraft_precip_shaft_min_depth`).
"""
function set_updraft_precip_shaft_levels!(Y, p)
    FT = eltype(p.params)
    pc = p.precomputed
    thp = CAP.thermodynamics_params(p.params)
    a_min = FT(CAP.min_area(CAP.turbconv_params(p.params)))
    step = UpdraftShaftColumnStep(
        10 * a_min,
        FT(1e-5),
        FT(TD.Parameters.T_freeze(thp)),
    )
    sgsʲ = Y.c.sgsʲs.:(1)
    ᶜz = Fields.coordinate_field(Y.c).z
    ᶜwʲ = ᶜupdraft_center_w(Y)
    input = @. lazy(
        tuple(
            ᶜz,
            pc.ᶜT,
            p.core.ᶜΦ,
            pc.ᶜK,
            Y.c.ρ,
            sgsʲ.ρa,
            ᶜwʲ,
            sgsʲ.q_lcl + sgsʲ.q_icl,
        ),
    )
    Operators.column_reduce!(
        step,
        pc.shaft_col,
        input;
        init = updraft_shaft_column_init(FT),
        transform = updraft_shaft_column_outputs,
    )
    @. pc.shaft_zcb = getindex(pc.shaft_col, 1)
    @. pc.shaft_zd = getindex(pc.shaft_col, 2)
    @. pc.shaft_zm = getindex(pc.shaft_col, 3)
    @. pc.shaft_Td = getindex(pc.shaft_col, 4)
    @. pc.shaft_Φd = getindex(pc.shaft_col, 5)
    @. pc.shaft_Kd = getindex(pc.shaft_col, 6)
    @. pc.shaft_ztop = getindex(pc.shaft_col, 7)
    D_min = FT(CAP.edmf_updraft_precip_shaft_min_depth(p.params))
    @. pc.shaft_g = shaft_depth_weight(pc.shaft_zcb, pc.shaft_ztop, D_min)
    return nothing
end

"""
    edmfx_updraft_precip_shaft_tendency!(Yₜ, Y, p, k)

The shaft (section header above) for the fallout rate scale `k > 0`: the
updraft loss on the release levels, the grid-mean removal there, the deposit
at `z_d` and the melting-level enthalpy residual at `z_m`. Mutates
`Yₜ.c.sgsʲs.:(1)`, `Yₜ.c.ρ`, `Yₜ.c.ρq_tot`, `Yₜ.c.ρq_rai`, `Yₜ.c.ρq_sno`,
`Yₜ.c.ρe_tot` and the `shaft_*` cache fields; returns `nothing`.
"""
function edmfx_updraft_precip_shaft_tendency!(Yₜ, Y, p, k)
    FT = eltype(p.params)
    thp = CAP.thermodynamics_params(p.params)
    T_f = FT(TD.Parameters.T_freeze(thp))
    pc = p.precomputed
    ᶜΦ = p.core.ᶜΦ
    ᶜK = pc.ᶜK
    ᶜTʲ = pc.ᶜTʲs.:(1)
    sgsʲ = Y.c.sgsʲs.:(1)
    sgsʲₜ = Yₜ.c.sgsʲs.:(1)
    o = zero(FT)
    hasproperty(pc, :shaft_col) || error(
        "the updraft precipitation shaft cache is not allocated: build the \
         cache with the parameters (`precomputed_quantities(Y, atmos, params)`)",
    )

    set_updraft_precip_shaft_levels!(Y, p)
    (ᶜf_r, ᶜf_s) = ᶜupdraft_precip_shaft_rates(Y, p, k)
    updraft_fallout_loss_tendency!(sgsʲₜ, sgsʲ, Y, thp, ᶜTʲ, ᶜΦ, ᶜf_r, ᶜf_s)

    # Release per volume and its energy.
    ᶜr = @. lazy(max(sgsʲ.ρa, 0) * ᶜf_r)
    ᶜs = @. lazy(max(sgsʲ.ρa, 0) * ᶜf_s)
    ᶜe = @. lazy(
        ᶜr * (TD.internal_energy_liquid(thp, ᶜTʲ) + ᶜΦ + ᶜK) +
        ᶜs * (TD.internal_energy_ice(thp, ᶜTʲ) + ᶜΦ + ᶜK),
    )
    Operators.column_integral_definite!(pc.shaft_R, ᶜr)
    Operators.column_integral_definite!(pc.shaft_S, ᶜs)
    Operators.column_integral_definite!(pc.shaft_W, @. lazy(ᶜr + ᶜs))
    Operators.column_integral_definite!(pc.shaft_H, ᶜe)
    @. pc.shaft_Ed = shaft_deposit_energy(
        thp,
        T_f,
        pc.shaft_W,
        pc.shaft_R,
        pc.shaft_S,
        pc.shaft_Td,
        pc.shaft_Φd,
        pc.shaft_Kd,
    )

    # Inverse layer depths as `column_integral_definite!` weights them,
    # ΔA_bot/J with ΔA_bot = J_bot/Δz_bot on the bottom face (moved onto the
    # center level space of the other 2D fields).
    on_level(x) = Fields.Field(Fields.field_values(x), axes(pc.shaft_W))
    ᶠlg = Fields.local_geometry_field(axes(Y.f))
    J_bot = on_level(Fields.level(ᶠlg.J, half))
    Δz_bot = on_level(Fields.level(Fields.Δz_field(axes(Y.f)), half))
    @. pc.shaft_ΔA = J_bot / Δz_bot
    ᶜJ = Fields.local_geometry_field(axes(Y.c)).J
    ᶜz = Fields.coordinate_field(Y.c).z
    ᶜδ_d = @. lazy(ifelse(ᶜz == pc.shaft_zd, pc.shaft_ΔA / ᶜJ, o))
    ᶜδ_m = @. lazy(ifelse(ᶜz == pc.shaft_zm, pc.shaft_ΔA / ᶜJ, o))
    ᶜwarm_d = @. lazy(pc.shaft_Td >= T_f)

    @. Yₜ.c.ρ += ᶜδ_d * pc.shaft_W - (ᶜr + ᶜs)
    @. Yₜ.c.ρq_tot += ᶜδ_d * pc.shaft_W - (ᶜr + ᶜs)
    @. Yₜ.c.ρq_rai += ᶜδ_d * ifelse(ᶜwarm_d, pc.shaft_W, pc.shaft_R) - ᶜr
    @. Yₜ.c.ρq_sno += ᶜδ_d * ifelse(ᶜwarm_d, o, pc.shaft_S) - ᶜs
    @. Yₜ.c.ρe_tot +=
        ᶜδ_d * pc.shaft_Ed + ᶜδ_m * (pc.shaft_H - pc.shaft_Ed) - ᶜe
    return nothing
end

#####
##### Precipitating shaft + diagnostic downdraft (PDS; opt-in,
##### `edmf_updraft_precip_shaft = 2`)
#####

# The release is the shaft's (same rates, masks, depth gate and updraft-side
# loss), but instead of arriving at `z_d` in the same step the released rain
# and snow fall, in a steady top-down column sweep, through a precipitating
# shaft of grid-mean area
#
#     a_p = clamp(κ_p a_u(z_cb), a_min, a_max)
#
# (`a_u(z_cb) = ρaʲ/ρ` at the updraft cloud base; `edmf_pds_area_factor`,
# `edmf_pds_area_min`, `edmf_pds_area_max`), and drive a saturated downdraft.
# Per cell (top down; precipitation fluxes `P_r`, `P_s` [kg m⁻² s⁻¹] positive
# down, grid-mean):
#
#   1. release: `P_x += x Δz` (`x = r, s` [kg m⁻³ s⁻¹], the shaft rates);
#   2. in-shaft densities `ρq_x = P_x/(a_p v_x(ρq_x))` (3 fixed-point steps
#      on the CloudMicrophysics 1M terminal velocities);
#   3. melting at the 1M snow-melt rate of the in-shaft snow in the shaft air
#      (downdraft air where the downdraft flows, else grid air),
#      `μ Δz = min(ρ a_p m Δz, P_s)`; where a downdraft takes its heat also
#      at most the heat the downdraft air and the shaft precipitation hold
#      above freezing, `(M c_pm + P_r c_l + P_s c_i)(T_d − T_freeze)/L_f`;
#   4. downdraft start (once per column) at the source level `z_s`: the
#      lowest minimum of the grid moist static energy `h` in the low window
#      `[z_cb, z_w]`, `z_w = min(max(z_cb, z_sfc + D_s), z_top)`
#      (`edmf_pds_source_depth` `D_s`; downdraft air comes from the lowest
#      ~1.5 km, Torri and Kuang 2016), where `P > 0`, the updraft mass flux
#      `M_u = ρaʲ max(wʲ, 0) > 0` and the start air is negatively buoyant:
#      grid air brought to its wet-bulb point by evaporating shaft
#      precipitation,
#      `Δq_wb = (q*(T_w) − q_v)/(1 + L² q*/(c_p R_v T_w²))` (2 fixed steps),
#      loaded with the in-shaft precipitation,
#      `T_w (1 + ε_v q_w − l) < T (1 + ε_v q_v − q_c)`. The mass flux
#      (Tiedtke 1989 fraction γ = `edmf_pds_downdraft_fraction`, limited by
#      the precipitation available to keep it saturated, as in Zhang and
#      McFarlane 1995) is
#
#          M_d = γ M_u P/(P + γ M_u Δq_wb),
#
#      which evaporates `M_d Δq_wb < P` at the start; the downdraft air is
#      the cell's (`h`, `q_n = q_tot − q_rai − q_sno`; its cloud evaporates
#      in it);
#   5. descent: above the cloud base it entrains grid air at `ε_d`
#      (`edmf_pds_downdraft_entrainment` [1/m]); in the sub-cloud layer
#      (`z ≤ z_d`) it detrains by mass, `M(z) = M(z_d) I(z)/I_sub` (`I` the
#      air mass below the face), 0 at the surface; above `z_d` it detrains
#      all its mass where it is no longer negatively buoyant;
#   6. evaporation and sublimation at the 1M rates of the in-shaft densities:
#      in the downdraft part of the shaft (fraction `y`: 1 above `z_d`,
#      `M/M(z_d)` below) in downdraft air, limited by the downdraft's
#      wet-bulb deficit `M Δq_wb(T_d, q_d)`; in the exposed fraction `x` in
#      grid air (`x = λ` = `edmf_pds_exposure` above the cloud base where
#      there is no downdraft: `λ = 0` is the saturated shaft of Tiedtke/IFS;
#      0 in a downdraft above `z_d`; `1 − y` below `z_d`); each part
#      evaporates only the precipitation falling through it;
#   7. energy: the precipitation reaches the temperature of the air it falls
#      through, the cell's `T` in the grid-air part of the shaft and the
#      downdraft's exit temperature `T_d` in its downdraft part
#      `D_x = y P_x − E_dx`, so the energy flux leaving the cell is
#      `G = Σ_x [P_x (e_x(T) + Φ + K) + D_x c_x (T_d − T)]` (`e_x` the liquid
#      or ice internal energy, `c_x` its heat capacity). The downdraft (its
#      air and its precipitation) conserves energy,
#      `M h_d + Σ_x D_x ê_x(T_d) = M h_d↑ + y (G_in + (r e_l + s e_i) Δz)`
#      (after entrainment and evaporation), which is linear in `T_d`: its
#      departure from `T` is the heat-capacity-weighted mean, bounded for any
#      precipitation-to-downdraft ratio `P/M`. The grid air gets the rest of
#      `G_in + (r e_l + s e_i) Δz − G` (melting, warming or cooling of the
#      falling precipitation, its potential-energy drop and the evaporated
#      water). (Relaxing all the shaft precipitation to the cell's `T` and
#      giving the downdraft that heat would cool it by ~(P/M)(c_l Γ − g)/c_p
#      per metre of descent, unbounded as `M → 0`.)
#
# Grid tendencies (flux form; the shaft and the downdraft are diagnostic
# parts of the environment): `∂ρ = ∂ρq_tot = −∇·(P ẑ)` with `P = P_r + P_s`
# positive down (no flux through the surface: the residual surface
# precipitation stays in the lowest cell as rain and snow),
# `∂ρq_rai = δ_1 P_r(sfc) − r`, `∂ρq_sno = δ_1 P_s(sfc) − s`, `∂ρe_tot` from
# the convergence of `G`, and the downdraft transport with its compensating
# ascent (upwind) `∂ρχ −= ∇·[M (χ̄↓ − χ_d) ẑ]` for `χ = h` (`ρe_tot`) and
# `q_n` (`ρq_tot`), `∂ρq_c −= ∇·(M q̄_c↓ ẑ) − ε_c q̄_c` for the grid cloud
# `q_c = q_lcl, q_icl` (`ε_c` the downdraft's entrainment per volume; the
# entrained cloud evaporates in the downdraft). Column `ρ`, `ρq_tot` and
# `ρe_tot` are conserved to round-off; `uₕ`, `u₃` and the grid rain and snow
# sedimentation are untouched. Explicit, in the remaining tendency. All
# per-level inputs of the column operators are materialized (no lazy 2D/3D
# mixes reach them, and their kernel argument lists stay short).

"""
    pds_quantities(Y)

Cache fields of the PDS (allocated only in mode 2, `updraft_precip_pds_on`;
zero until it runs): the materialized per-level inputs `ᶜpds_lv::NTuple{6}`
(`r`, `s` [kg m⁻³ s⁻¹], `M_u` [kg m⁻² s⁻¹], level flags, `I_sub` at `z_d`
[kg m⁻²], `a_p`), the face outputs of the sweep
`ᶠpds_out::NTuple{7}` (`P_r`, `P_s` [kg m⁻² s⁻¹], `G` [W m⁻²], downdraft `M`
[kg m⁻² s⁻¹], `h_d` [J kg⁻¹], `q_d` [kg kg⁻¹], cumulative entrainment `C`
[kg m⁻² s⁻¹]), the materialized grid state `ᶜpds_st::NTuple{3}` (`q_v`, `q_n`
[kg/kg], `h` [J/kg]), the levels reduce `pds_col::NTuple{4}` and the 2D fields
`pds_zw` (window top), `pds_zs` (source level), `pds_Isub` (sub-cloud air
mass), `pds_ap` (shaft area), `pds_Psfc`, `pds_Prsfc`, `pds_Pssfc` (shaft
precipitation at the surface), `pds_E` (column evaporation and
sublimation), `pds_Mzd` (maximum downdraft mass flux, at the cloud base) and
`pds_zdd` (highest face with a downdraft).
"""
function pds_quantities(Y)
    FT = Spaces.undertype(axes(Y.c))
    level = Fields.level(Y.c.ρ, 1)
    c2() = (f = similar(level); fill!(parent(f), 0); f)
    ᶜpds_lv = Fields.Field(NTuple{6, FT}, axes(Y.c))
    fill!(parent(ᶜpds_lv), 0)
    ᶠpds_out = Fields.Field(NTuple{7, FT}, axes(Y.f))
    fill!(parent(ᶠpds_out), 0)
    ᶜpds_st = Fields.Field(NTuple{3, FT}, axes(Y.c))
    fill!(parent(ᶜpds_st), 0)
    pds_col = similar(level, NTuple{4, FT})
    fill!(parent(pds_col), 0)
    return (;
        ᶜpds_lv,
        ᶠpds_out,
        ᶜpds_st,
        pds_col,
        pds_zw = c2(),
        pds_zs = c2(),
        pds_Isub = c2(),
        pds_ap = c2(),
        pds_Psfc = c2(),
        pds_Prsfc = c2(),
        pds_Pssfc = c2(),
        pds_E = c2(),
        pds_Mzd = c2(),
        pds_zdd = c2(),
    )
end

# Level flags (sums of distinct powers of 2, exact in Float32).
const PDS_SRC = 1
const PDS_WIN = 2
const PDS_SUB = 4
const PDS_FIRST = 8
const PDS_CB = 16

"""
    pds_flag_bits(flag)

`(src, win, sub, first, cb)` Bools of a PDS level flag (branch-free).
"""
@inline function pds_flag_bits(flag)
    FT = typeof(flag)
    cb = flag >= FT(PDS_CB)
    f = flag - ifelse(cb, FT(PDS_CB), zero(FT))
    first = f >= FT(PDS_FIRST)
    f = f - ifelse(first, FT(PDS_FIRST), zero(FT))
    sub = f >= FT(PDS_SUB)
    f = f - ifelse(sub, FT(PDS_SUB), zero(FT))
    win = f >= FT(PDS_WIN)
    f = f - ifelse(win, FT(PDS_WIN), zero(FT))
    src = f >= FT(PDS_SRC)
    return (src, win, sub, first, cb)
end

"""
    pds_level_flag(z, z_cb, z_d, z_w, z_first)

Level flag (without the source bit) of a center at `z`: window
(`z_cb ≤ z ≤ z_w`), sub-cloud (`z ≤ z_d`), first (lowest) center, cloud base.
"""
@inline function pds_level_flag(z, z_cb, z_d, z_w, z_first)
    FT = typeof(z)
    o = zero(FT)
    return ifelse((z >= z_cb) & (z <= z_w), FT(PDS_WIN), o) +
           ifelse(z <= z_d, FT(PDS_SUB), o) +
           ifelse(z == z_first, FT(PDS_FIRST), o) +
           ifelse(z == z_cb, FT(PDS_CB), o)
end

"""
    PDSLevelsStep()

`isbits` reduction operator (bottom to top) for the PDS column levels. Input
`(z, h, ρΔz, a, flag)` (grid moist static energy `h`, layer mass, updraft area
fraction `ρaʲ/ρ`, level flag); state and output `(h_min, z_s, I_sub, a_cb)`:
the lowest minimum of `h` in the window (`z_s = Inf` without a window), the
sub-cloud air mass and the updraft area fraction at the cloud base.
"""
struct PDSLevelsStep end
@inline function (::PDSLevelsStep)(state, input)
    (h_min, z_s, I_sub, a_cb) = state
    (z, h, ρΔz, a, flag) = input
    (_, win, sub, _, cb) = pds_flag_bits(flag)
    lower = win & (h < h_min)
    return (
        ifelse(lower, h, h_min),
        ifelse(lower, z, z_s),
        I_sub + ifelse(sub, ρΔz, zero(ρΔz)),
        ifelse(cb, a, a_cb),
    )
end
@inline pds_levels_init(::Type{FT}) where {FT} =
    (FT(Inf), FT(Inf), zero(FT), zero(FT))

"""
    pds_level_update(lv, z, z_s, z_d, I_sub, a_p)

Second pass of the per-level inputs: the source bit at `z_s`, `I_sub` at
`z_d` and the shaft area `a_p`.
"""
@inline function pds_level_update(lv, z, z_s, z_d, I_sub, a_p)
    FT = typeof(z)
    o = zero(FT)
    (r, s, m_u, flag, _, _) = lv
    flag = flag + ifelse(z == z_s, FT(PDS_SRC), o)
    return (r, s, m_u, flag, ifelse(z == z_d, I_sub, o), a_p)
end

"""
    pds_q_sat_liquid(thp, T, p)

Saturation specific humidity over liquid `ε e*/(p − (1 − ε) e*)` at `T`, `p`
(`ε = R_d/R_v`), with `e*` capped at `p/2` so it stays finite.
"""
@inline function pds_q_sat_liquid(thp, T, p)
    ε = TD.Parameters.R_d(thp) / TD.Parameters.R_v(thp)
    e = min(TD.saturation_vapor_pressure(thp, T, TD.Liquid()), p / 2)
    return ε * e / (p - (1 - ε) * e)
end

"""
    pds_wet_bulb_deficit(thp, T, q_v, p)

Water `Δq ≥ 0` [kg/kg] that evaporation adds to air at `T`, `q_v`, `p` to
bring it to saturation over liquid at its wet-bulb temperature
`T − L_v Δq/c_p` (2 fixed linearized steps); 0 for saturated air.
"""
@inline function pds_wet_bulb_deficit(thp, T, q_v, p)
    FT = typeof(T)
    cp = FT(TD.Parameters.cp_d(thp))
    L = FT(TD.Parameters.LH_v0(thp))
    R_v = FT(TD.Parameters.R_v(thp))
    Δ = zero(FT)
    for _ in 1:2
        T_w = T - L * Δ / cp
        q_s = pds_q_sat_liquid(thp, T_w, p)
        Δ = Δ + (q_s - (q_v + Δ)) / (1 + L * L * q_s / (cp * R_v * T_w * T_w))
    end
    return max(Δ, zero(FT))
end

"""
    pds_temperature(thp, h, q, Φ, T_ref)

Temperature of cloud-free air with moist static energy `h` (enthalpy plus
`Φ`) and total water `q` (all vapour); exact (the enthalpy is linear in `T`
at fixed `q`), from the reference temperature `T_ref`.
"""
@inline pds_temperature(thp, h, q, Φ, T_ref) =
    T_ref + (h - Φ - TD.enthalpy(thp, T_ref, q)) / TD.cp_m(thp, q)

"""
    pds_shaft_density(vel_args, ρ, P, a_p, v_0)

In-shaft precipitation density `ρq = P/(a_p v_t(ρq))` [kg m⁻³] of a flux
`P` on the shaft area `a_p` (3 fixed-point steps from the fall speed `v_0`;
`vel_args = (precip, velocity)` CloudMicrophysics 1M parameters); 0 for
`P = 0`.
"""
@inline function pds_shaft_density(vel_args, ρ, P, a_p, v_0)
    FT = typeof(ρ)
    (precip, vel) = vel_args
    x = P / (a_p * v_0)
    for _ in 1:3
        v = CM1.terminal_velocity(precip, vel, ρ, max(x / ρ, FT(1e-8)))
        x = P / (a_p * max(v, FT(0.1)))
    end
    return ifelse(P > zero(FT), x, zero(FT))
end

"""
    pds_rates(mp, thp, ρ, T, q_v, ρq_r, ρq_s)

CloudMicrophysics 1M rates [1/s] of the in-shaft rain and snow densities
`ρq_r`, `ρq_s` in air at `ρ`, `T` with vapour `q_v`: rain evaporation
`e_r ≥ 0`, snow sublimation `e_s ≥ 0` (no deposition) and snow melting
`m ≥ 0`, as `d(q_x)/dt` of the in-shaft specific contents.
"""
@inline function pds_rates(mp, thp, ρ, T, q_v, ρq_r, ρq_s)
    FT = typeof(ρ)
    o = zero(FT)
    q_r = ρq_r / ρ
    q_s = ρq_s / ρ
    micro = (; q_tot = q_v + q_r + q_s, q_lcl = o, q_icl = o, q_rai = q_r, q_sno = q_s)
    thermo = (; ρ, T)
    e_r = -min(
        CM1.conv_q_rai_to_q_vap(CMP.RainEvaporation(), mp, thp, micro, thermo),
        o,
    )
    e_s = -min(
        CM1.conv_q_sno_to_q_vap(CMP.SublimationOnly(), mp, thp, micro, thermo),
        o,
    )
    m = max(CM1.conv_q_sno_to_q_rai(CMP.SnowMelt(), mp, thp, micro, thermo), o)
    return (e_r, e_s, m)
end

"""
    PDSColumnStep(thp, mp, γ, ε, λ)

`isbits` accumulation operator of the PDS sweep (top down, center to face;
section header). Input per center
`(z, Δz, ρ, p, T, q_v, q_n, h, Φ, K, r, s, M_u, flag, I_sub, a_p)`; state
`(P_r, P_s, G, M, h_d, q_d, C, M_zd, R, started)`; the output on the face
below the center is the first 7 (`pds_column_outputs`).
"""
struct PDSColumnStep{FT, TP, MP}
    thp::TP
    mp::MP
    γ::FT
    ε::FT
    λ::FT
end
@inline pds_column_init(::Type{FT}) where {FT} = ntuple(_ -> zero(FT), Val(10))
@inline pds_column_outputs(state) =
    (state[1], state[2], state[3], state[4], state[5], state[6], state[7])
@inline function (st::PDSColumnStep)(state, input)
    (P_r, P_s, G_in, M, h_d, q_d, C, M_zd, R, started) = state
    (z, Δz, ρ, p, T, q_v, q_n, h, Φ, K, r, s, m_u, flag, I_sub, a_p) = input
    (; thp, mp) = st
    FT = typeof(z)
    o = zero(FT)
    l = one(FT)
    tiny = floatmin(FT)
    cp = FT(TD.Parameters.cp_d(thp))
    L = FT(TD.Parameters.LH_v0(thp))
    ε_v = FT(TD.Parameters.R_v(thp) / TD.Parameters.R_d(thp)) - l
    c_l = FT(TD.Parameters.cv_l(thp))
    c_i = FT(TD.Parameters.cv_i(thp))
    L_f = FT(TD.Parameters.LH_f0(thp))
    T_f = FT(TD.Parameters.T_freeze(thp))
    (src, _, sub, first, _) = pds_flag_bits(flag)
    e_l = TD.internal_energy_liquid(thp, T) + Φ + K
    e_i = TD.internal_energy_ice(thp, T) + Φ + K
    vr = (mp.precip.rain, mp.terminal_velocity.rain)
    vs = (mp.precip.snow, mp.terminal_velocity.snow)

    # 1-2. Release; in-shaft densities.
    P_r = P_r + r * Δz
    P_s = P_s + s * Δz
    ρq_r = pds_shaft_density(vr, ρ, P_r, a_p, FT(5))
    ρq_s = pds_shaft_density(vs, ρ, P_s, a_p, FT(1))
    load = (ρq_r + ρq_s) / ρ

    # 4. Downdraft start (once): wet-bulb, loaded, negatively buoyant.
    # Evaluated before the melting (which changes neither `P` nor the
    # loading) so that the melting knows whether a downdraft takes its heat.
    in_dd = M > o
    P = P_r + P_s
    Δq_0 = pds_wet_bulb_deficit(thp, T, q_v, p)
    T_w = T - L * Δq_0 / cp
    Tv_e = T * (1 + ε_v * q_v - max(q_n - q_v, o))
    neg_0 = T_w * (1 + ε_v * (q_v + Δq_0) - load) < Tv_e
    start =
        (started < FT(0.5)) & src & neg_0 & (P > o) & (m_u > o) &
        (st.γ > o) & !in_dd
    γM = st.γ * m_u
    M_0 = γM * P / max(P + γM * Δq_0, tiny)
    started = ifelse(start, l, started)

    # 3. Melting in the shaft air (the incoming downdraft if any). Where a
    # downdraft takes its heat (it flows in, or starts here) the melting is
    # limited by the heat that the downdraft air and the shaft precipitation
    # hold above freezing, `H (T_in − T_f)/L_f` with
    # `H = M c_pm + P_r c_l + P_s c_i` (the melting counterpart of the
    # evaporation's wet-bulb limit).
    T_in = ifelse(in_dd, pds_temperature(thp, h_d, q_d, Φ, T), T)
    q_in = ifelse(in_dd, q_d, q_v)
    (_, _, m_rate) = pds_rates(mp, thp, ρ, T_in, q_in, ρq_r, ρq_s)
    μ = min(ρ * a_p * m_rate * Δz, P_s)
    M_in = ifelse(in_dd, M, M_0)
    H_in = M_in * TD.cp_m(thp, q_in) + P_r * c_l + P_s * c_i
    μ = ifelse(in_dd | start, min(μ, H_in * max(T_in - T_f, o) / L_f), μ)
    P_s = P_s - μ
    P_r = P_r + μ
    P_r0 = P_r
    P_s0 = P_s

    # 5. Downdraft through the cell: start, or entrain above the cloud base.
    ent = ifelse(in_dd & !sub, st.ε * Δz, o)
    M_a = ifelse(start, M_0, M)
    h_a = ifelse(start, h, h_d)
    q_a = ifelse(start, q_n, q_d)
    M_b = M_a * (1 + ent)
    h_b = (h_a + ent * h) / (1 + ent)
    q_b = (q_a + ent * q_n) / (1 + ent)
    C = C + ifelse(start, M_0, M_a * ent)
    has = M_b > o
    # Sub-cloud mass bookkeeping (I_sub > 0 only at z_d).
    at_zd = I_sub > o
    R = ifelse(at_zd, I_sub, R)
    M_zd = ifelse(at_zd, M_b, M_zd)
    y = ifelse(has, ifelse(sub, min(M_b / max(M_zd, tiny), l), l), o)
    x = ifelse(sub, l - y, ifelse(has, o, st.λ))

    # 6. Evaporation and sublimation: downdraft part (wet-bulb limited; the
    # start evaporation is the wet-bulb amount), exposed part in grid air.
    T_b = ifelse(has, pds_temperature(thp, h_b, q_b, Φ, T), T)
    q_bs = ifelse(has, q_b, q_v)
    (e_rd, e_sd, _) = pds_rates(mp, thp, ρ, T_b, q_bs, ρq_r, ρq_s)
    cap_r = ρ * a_p * y * e_rd * Δz
    cap_s = ρ * a_p * y * e_sd * Δz
    lim = M_b * pds_wet_bulb_deficit(thp, T_b, q_bs, p)
    # Each part of the shaft evaporates only the precipitation falling
    # through it: at most `y P_x` in the downdraft, `(1 − y) P_x` exposed.
    E_d = ifelse(start, M_0 * Δq_0, min(cap_r + cap_s, lim))
    E_d = ifelse(has, min(E_d, y * P), o)
    w_r = ifelse(start, P_r / max(P, tiny), cap_r / max(cap_r + cap_s, tiny))
    E_dr = min(E_d * w_r, y * P_r)
    E_ds = min(E_d - E_dr, y * P_s)
    P_r = P_r - E_dr
    P_s = P_s - E_ds
    (e_rx, e_sx, _) = pds_rates(mp, thp, ρ, T, q_v, ρq_r, ρq_s)
    E_xr = min(ρ * a_p * x * e_rx * Δz, max(l - y, o) * P_r0, P_r)
    E_xs = min(ρ * a_p * x * e_sx * Δz, max(l - y, o) * P_s0, P_s)
    P_r = P_r - E_xr
    P_s = P_s - E_xs

    # 7. Energy: the precipitation leaving the cell is at the cell's `T` in
    # the grid-air part of the shaft and at the downdraft's exit temperature
    # `T_c` in its downdraft part `D_x = y P_x − E_dx`. The downdraft (air
    # and its precipitation) conserves energy,
    #   M_b h_c + D_r ê_l(T_c) + D_s ê_i(T_c) = M_b h_b + y (G_in + release),
    # linear in `T_c`, so `T_c − T` is the heat-capacity-weighted mean
    # departure: bounded for any `P/M`.
    q_c = q_b + (E_dr + E_ds) / max(M_b, tiny)
    D_r = clamp(y * P_r0 - E_dr, o, P_r)
    D_s = clamp(y * P_s0 - E_ds, o, P_s)
    c_pm = TD.cp_m(thp, q_c)
    h_0 = TD.enthalpy(thp, T, q_c) + Φ
    num =
        M_b * (h_b - h_0) + y * (G_in + (r * e_l + s * e_i) * Δz) -
        D_r * e_l - D_s * e_i
    den = M_b * c_pm + D_r * c_l + D_s * c_i
    ΔT_c = ifelse(has, num / max(den, tiny), o)
    h_c = h_0 + c_pm * ΔT_c
    G = P_r * e_l + P_s * e_i + (D_r * c_l + D_s * c_i) * ΔT_c
    # Above z_d the downdraft ends where it is no longer negatively buoyant;
    # below it detrains by mass (all of it in the lowest cell).
    T_c = T + ΔT_c
    neg = T_c * (1 + ε_v * q_c - load) < Tv_e
    M_c = ifelse(neg | sub, M_b, o)
    f_det = ifelse(first, l, min(ρ * Δz / max(R, tiny), l))
    M_out = ifelse(first, o, ifelse(sub, M_c * (l - f_det), M_c))
    R = ifelse(sub, max(R - ρ * Δz, o), R)
    alive = M_out > o
    h_out = ifelse(alive, h_c, o)
    q_out = ifelse(alive, q_c, o)
    return (P_r, P_s, G, M_out, h_out, q_out, C, M_zd, R, started)
end

"""
    pds_highest_dd(acc, input)

Reduction for the highest face `z` with a downdraft mass flux `M > 0`.
"""
@inline pds_highest_dd(acc, input) =
    (ifelse(input[2] > zero(input[2]), max(acc[1], input[1]), acc[1]), acc[2])

"""
    edmfx_updraft_precip_pds_tendency!(Yₜ, Y, p, k)

The PDS (section header above) for the fallout rate scale `k > 0`: the
updraft loss on the release levels, the levels reduce, the materialized
per-level inputs, the top-down sweep and the grid tendencies. Mutates
`Yₜ.c.sgsʲs.:(1)`, `Yₜ.c.ρ`, `Yₜ.c.ρq_tot`, `Yₜ.c.ρq_rai`, `Yₜ.c.ρq_sno`,
`Yₜ.c.ρq_lcl`, `Yₜ.c.ρq_icl`, `Yₜ.c.ρe_tot` and the `shaft_*`/`pds_*`
cache fields; returns `nothing`.
"""
function edmfx_updraft_precip_pds_tendency!(Yₜ, Y, p, k)
    FT = eltype(p.params)
    thp = CAP.thermodynamics_params(p.params)
    mp = CAP.microphysics_1m_params(p.params)
    pc = p.precomputed
    ᶜΦ = p.core.ᶜΦ
    ᶜK = pc.ᶜK
    ᶜTʲ = pc.ᶜTʲs.:(1)
    sgsʲ = Y.c.sgsʲs.:(1)
    sgsʲₜ = Yₜ.c.sgsʲs.:(1)
    o = zero(FT)
    hasproperty(pc, :pds_E) || error(
        "the PDS cache is not allocated: build the cache with the parameters \
         (`precomputed_quantities(Y, atmos, params)`)",
    )

    # Release (the shaft's) and the updraft loss.
    set_updraft_precip_shaft_levels!(Y, p)
    (ᶜf_r, ᶜf_s) = ᶜupdraft_precip_shaft_rates(Y, p, k)
    updraft_fallout_loss_tendency!(sgsʲₜ, sgsʲ, Y, thp, ᶜTʲ, ᶜΦ, ᶜf_r, ᶜf_s)

    # 2D window top, surface and first center.
    on_level(x) = Fields.Field(Fields.field_values(x), axes(pc.shaft_W))
    ᶜz = Fields.coordinate_field(Y.c).z
    z_sfc = on_level(Fields.level(Fields.coordinate_field(Y.f).z, half))
    z_first = Fields.level(ᶜz, 1)
    D_s = FT(CAP.edmf_pds_source_depth(p.params))
    @. pc.pds_zw = min(max(pc.shaft_zcb, z_sfc + D_s), pc.shaft_ztop)
    # Per-level inputs, first pass (materialized: no lazy 2D/3D mixes reach
    # the column operators).
    ᶜwʲ = ᶜupdraft_center_w(Y)
    @. pc.ᶜpds_lv = tuple(
        max(sgsʲ.ρa, 0) * ᶜf_r,
        max(sgsʲ.ρa, 0) * ᶜf_s,
        max(sgsʲ.ρa, 0) * max(ᶜwʲ, 0),
        pds_level_flag(ᶜz, pc.shaft_zcb, pc.shaft_zd, pc.pds_zw, z_first),
        o,
        o,
    )
    ᶜlv = pc.ᶜpds_lv
    Operators.column_integral_definite!(
        pc.shaft_W,
        (@. lazy(getindex(ᶜlv, 1) + getindex(ᶜlv, 2))),
    )
    # Grid state (3D only), materialized as (q_v, q_n, h): keeps the
    # column-operator kernels' argument lists short.
    ᶜq_n = @. lazy(max(specific(Y.c.ρq_tot - Y.c.ρq_rai - Y.c.ρq_sno, Y.c.ρ), 0))
    ᶜq_l = @. lazy(max(specific(Y.c.ρq_lcl, Y.c.ρ), 0))
    ᶜq_i = @. lazy(max(specific(Y.c.ρq_icl, Y.c.ρ), 0))
    @. pc.ᶜpds_st = tuple(
        max(ᶜq_n - ᶜq_l - ᶜq_i, 0),
        ᶜq_n,
        TD.enthalpy(thp, pc.ᶜT, ᶜq_n, ᶜq_l, ᶜq_i) + ᶜΦ,
    )
    ᶜst = pc.ᶜpds_st
    ᶜΔz = Fields.Δz_field(axes(Y.c))
    Operators.column_reduce!(
        PDSLevelsStep(),
        pc.pds_col,
        (@. lazy(
            tuple(
                ᶜz,
                getindex(ᶜst, 3),
                Y.c.ρ * ᶜΔz,
                max(sgsʲ.ρa, 0) / Y.c.ρ,
                getindex(ᶜlv, 4),
            ),
        ));
        init = pds_levels_init(FT),
    )
    @. pc.pds_zs = getindex(pc.pds_col, 2)
    @. pc.pds_Isub = getindex(pc.pds_col, 3)
    κ = FT(CAP.edmf_pds_area_factor(p.params))
    a_lo = FT(CAP.edmf_pds_area_min(p.params))
    a_hi = FT(CAP.edmf_pds_area_max(p.params))
    @. pc.pds_ap = clamp(κ * getindex(pc.pds_col, 4), a_lo, a_hi)
    @. pc.ᶜpds_lv = pds_level_update(
        pc.ᶜpds_lv,
        ᶜz,
        pc.pds_zs,
        pc.shaft_zd,
        pc.pds_Isub,
        pc.pds_ap,
    )

    # The sweep (top down, center to face).
    step = PDSColumnStep(
        thp,
        mp,
        FT(CAP.edmf_pds_downdraft_fraction(p.params)),
        FT(CAP.edmf_pds_downdraft_entrainment(p.params)),
        FT(CAP.edmf_pds_exposure(p.params)),
    )
    Operators.column_accumulate!(
        step,
        pc.ᶠpds_out,
        (@. lazy(
            tuple(
                ᶜz,
                ᶜΔz,
                Y.c.ρ,
                pc.ᶜp,
                pc.ᶜT,
                getindex(ᶜst, 1),
                getindex(ᶜst, 2),
                getindex(ᶜst, 3),
                ᶜΦ,
                ᶜK,
                getindex(ᶜlv, 1),
                getindex(ᶜlv, 2),
                getindex(ᶜlv, 3),
                getindex(ᶜlv, 4),
                getindex(ᶜlv, 5),
                getindex(ᶜlv, 6),
            ),
        ));
        init = pds_column_init(FT),
        transform = pds_column_outputs,
        reverse = true,
    )
    ᶠout = pc.ᶠpds_out
    out_sfc = on_level(Fields.level(ᶠout, half))
    @. pc.pds_Prsfc = getindex(out_sfc, 1)
    @. pc.pds_Pssfc = getindex(out_sfc, 2)
    @. pc.pds_Psfc = pc.pds_Prsfc + pc.pds_Pssfc
    @. pc.pds_E = pc.shaft_W - pc.pds_Psfc

    # Grid tendencies: precipitation and energy flux convergence (the surface
    # flux stays in the lowest cell), residual surface rain and snow.
    ᶜJ = Fields.local_geometry_field(axes(Y.c)).J
    ᶠlg = Fields.local_geometry_field(axes(Y.f))
    J_bot = on_level(Fields.level(ᶠlg.J, half))
    Δz_bot = on_level(Fields.level(Fields.Δz_field(axes(Y.f)), half))
    @. pc.shaft_ΔA = J_bot / Δz_bot
    ᶜδ_1 = @. lazy(ifelse(ᶜz == z_first, pc.shaft_ΔA / ᶜJ, o))
    @. Yₜ.c.ρ += ᶜadvdivᵥ(WVec(getindex(ᶠout, 1) + getindex(ᶠout, 2)))
    @. Yₜ.c.ρq_tot += ᶜadvdivᵥ(WVec(getindex(ᶠout, 1) + getindex(ᶠout, 2)))
    @. Yₜ.c.ρq_rai += ᶜδ_1 * pc.pds_Prsfc - getindex(ᶜlv, 1)
    @. Yₜ.c.ρq_sno += ᶜδ_1 * pc.pds_Pssfc - getindex(ᶜlv, 2)
    @. Yₜ.c.ρe_tot += ᶜadvdivᵥ(WVec(getindex(ᶠout, 3)))
    # Downdraft transport with the compensating (upwind) ascent, and the
    # entrained grid cloud (it evaporates in the downdraft).
    @. Yₜ.c.ρe_tot -= ᶜadvdivᵥ(
        WVec(
            getindex(ᶠout, 4) *
            (ᶠbottom_bias(getindex(ᶜst, 3)) - getindex(ᶠout, 5)),
        ),
    )
    @. Yₜ.c.ρq_tot -= ᶜadvdivᵥ(
        WVec(
            getindex(ᶠout, 4) *
            (ᶠbottom_bias(getindex(ᶜst, 2)) - getindex(ᶠout, 6)),
        ),
    )
    @. Yₜ.c.ρq_lcl -=
        ᶜadvdivᵥ(WVec(getindex(ᶠout, 4) * ᶠbottom_bias(ᶜq_l))) -
        ᶜdivᵥ(WVec(getindex(ᶠout, 7))) * ᶜq_l
    @. Yₜ.c.ρq_icl -=
        ᶜadvdivᵥ(WVec(getindex(ᶠout, 4) * ᶠbottom_bias(ᶜq_i))) -
        ᶜdivᵥ(WVec(getindex(ᶠout, 7))) * ᶜq_i

    # 2D diagnostics: downdraft mass flux at the cloud base (its maximum) and
    # the highest face with a downdraft.
    ᶠz = Fields.coordinate_field(Y.f).z
    face2d(x) = Fields.Field(Fields.field_values(x), axes(Fields.level(ᶠz, half)))
    Operators.column_reduce!(
        max,
        face2d(pc.pds_Mzd),
        (@. lazy(getindex(ᶠout, 4)));
        init = o,
    )
    Operators.column_reduce!(
        pds_highest_dd,
        face2d(pc.pds_zdd),
        (@. lazy(tuple(ᶠz, getindex(ᶠout, 4))));
        init = (o, o),
        transform = first,
    )
    return nothing
end

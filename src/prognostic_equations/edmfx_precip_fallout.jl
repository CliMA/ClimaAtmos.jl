#####
##### Updraft precipitation fallout (opt-in; `edmf_updraft_precip_fallout_timescale`)
#####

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
#
# Explicit, in the remaining tendency of the ARK stages, so it acts on the
# updraft rain and snow left by the post-ARK column physics of the previous
# step (`step_column_physics!`, where the updraft microphysics forms them).
# Off: the tendency returns on the host before any broadcast, and the shaft
# cache is not allocated (`updraft_precip_shaft_quantities`).
#
# Recommended (the settings tested in 1° coupled 1M forecasts; not the
# defaults, which keep everything off): `τ_fo = 300 s`, `β = 0`, shaft `1`
# and `edmf_updraft_precip_shaft_min_depth = 4000 m`.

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
(`edmfx_updraft_precip_shaft_tendency!`). Returns `nothing`.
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
    iszero(CAP.edmf_updraft_precip_shaft(p.params)) ||
        return edmfx_updraft_precip_shaft_tendency!(Yₜ, Y, p, k)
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
`edmf_updraft_precip_shaft = 1` need `PrognosticEDMFX` with one updraft and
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
        @warn "edmf_updraft_precip_shaft = 1 does nothing while \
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
bottom face).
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

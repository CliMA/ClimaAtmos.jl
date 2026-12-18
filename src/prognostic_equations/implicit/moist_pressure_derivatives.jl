Base.broadcastable(flag::DerivativeFlag) = tuple(flag)

"""
    use_moist_wave_jacobian(p)

Whether the `f.u₃` pressure-gradient Jacobian blocks blend frozen-condensate
derivatives with saturation-equilibrium derivatives: active only for
`EquilibriumMicrophysics0M`. Non-equilibrium microphysics (`1M`, `2M`, `2M+P3`)
uses the residual-consistent frozen-condensate Jacobian.
"""
@inline use_moist_wave_jacobian(p) =
    p.atmos.microphysics_model isa EquilibriumMicrophysics0M

@inline _sgs_cloud_fraction_flag(::MLCloud, _) = UseDerivative()
@inline _sgs_cloud_fraction_flag(::QuadratureCloud, ::Nothing) = IgnoreDerivative()
@inline _sgs_cloud_fraction_flag(::QuadratureCloud, ::GridMeanSGS) = IgnoreDerivative()
@inline _sgs_cloud_fraction_flag(
    ::QuadratureCloud,
    ::SGSQuadrature{<:Any, <:Any, <:Any, <:GridMeanSGS},
) = IgnoreDerivative()
@inline _sgs_cloud_fraction_flag(::QuadratureCloud, ::SGSQuadrature) = UseDerivative()
@inline _sgs_cloud_fraction_flag(_, _) = IgnoreDerivative()

@inline _sgs_cloud_fraction_flag_for_cache(::IgnoreDerivative, _, _) = IgnoreDerivative()
@inline _sgs_cloud_fraction_flag_for_cache(::UseDerivative, atmos, precomputed) =
    hasproperty(precomputed, :ᶜcloud_fraction) ?
    _sgs_cloud_fraction_flag(atmos.cloud_model, atmos.sgs_quadrature) : IgnoreDerivative()

"""
    moist_jacobian_cloud_fraction(thermo_params, T, ρ, q_tot, cf, sgs_cf_flag)

Return the saturated fraction `f ∈ [0, 1]` used to blend frozen and
saturation-equilibrium pressure derivatives. Uses `clamp(cf, 0, 1)` when
`use_derivative(sgs_cf_flag)` holds and `cf > 0`, and falls back to the
grid-mean saturation step `ifelse(q_tot > q_sat, 1, 0)` otherwise.
"""
@inline function moist_jacobian_cloud_fraction(
    thermo_params,
    T,
    ρ,
    q_tot,
    cf,
    sgs_cf_flag::DerivativeFlag,
)
    FT = typeof(T)
    q_sat = TD.q_vap_saturation(thermo_params, T, ρ)
    f_gm = ifelse(q_tot > q_sat, one(FT), zero(FT))
    use_derivative(sgs_cf_flag) || return f_gm
    return ifelse(cf > zero(FT), clamp(FT(cf), zero(FT), one(FT)), f_gm)
end

"""
    in_cloud_q_tot(thermo_params, T, ρ, q_tot)

Compute the in-cloud total water specific humidity `max(max(0, q_tot), q_sat)`
at which `TD.∂p_∂T_sat_ρ` and `TD.∂e_int_∂T_sat_ρ` are evaluated with
`Val(false)` under `EquilibriumMicrophysics0M`. Setting `q_tot_cld ≥ q_sat`
keeps `q_c ≥ 0` in the mixed-phase latent-heat term `L_f q_c dλ/dT` of
`C_v,sat` in subsaturated grid-mean cells with `f > 0`.
"""
@inline function in_cloud_q_tot(thermo_params, T, ρ, q_tot)
    q_sat = TD.q_vap_saturation(thermo_params, T, ρ)
    return max(max(zero(q_sat), oftype(q_sat, q_tot)), q_sat)
end

"""
    saturated_∂p_∂ρq_tot(thermo_params, T, κ_sat)

Closed-form saturated derivative `(∂p / ∂(ρq_tot))|_{ρ, ρe_tot}` along the
`Thermodynamics` phase-equilibrium manifold:

    ∂p_∂ρq_tot_sat = -R_d T - κ_sat (e_c(T, λ) - e_d(T)),

where `λ = TD.liquid_fraction_ramp(thermo_params, T)` and
`e_c(T, λ) = λ e_l(T) + (1 - λ) e_i(T)`. At fixed `(ρ, T)`, vapor density
`ρ_v,sat(T) = p_v,sat(T) / (R_v T)` is independent of `ρq_tot`, so added water
enters condensate while reducing dry-air density `ρ_d = ρ - ρq_tot`.
"""
@inline function saturated_∂p_∂ρq_tot(thermo_params, T, κ_sat)
    R_d = TD.Parameters.R_d(thermo_params)
    λ = TD.liquid_fraction_ramp(thermo_params, T)
    e_c =
        λ * TD.internal_energy_liquid(thermo_params, T) +
        (one(λ) - λ) * TD.internal_energy_ice(thermo_params, T)
    e_d = TD.internal_energy_dry(thermo_params, T)
    return -R_d * T - κ_sat * (e_c - e_d)
end

"""
    saturated_kappa(thermo_params, T, ρ, q_tot, f)

Return the saturated thermodynamical pressure-derivative factor
`κ_sat = (∂p/∂T)_ρ,sat / (ρ C_v,sat)` using the in-cloud water mass fraction, or
zero when `iszero(f)` to avoid tenuous-air Float32 overflow.
"""
@inline function saturated_kappa(thermo_params, T, ρ, q_tot, f)
    FT = typeof(T)
    # Guard dry cells: `in_cloud_q_tot` and `∂p_∂T_sat_ρ` can overflow `Float32`
    # in tenuous upper-atmosphere cells where `f == 0`, producing `Inf/Inf = NaN`.
    iszero(f) && return zero(FT)
    q_tot_cld = in_cloud_q_tot(thermo_params, T, ρ, q_tot)
    ∂p_∂T_sat = TD.∂p_∂T_sat_ρ(thermo_params, T, ρ, q_tot_cld, Val(false))
    C_v_sat = TD.∂e_int_∂T_sat_ρ(thermo_params, T, ρ, q_tot_cld, Val(false))
    return ∂p_∂T_sat / (ρ * C_v_sat)
end

"""
    blend_linear(x_frozen, x_sat, f)

Linearly blend between `x_frozen` (`f = 0`) and `x_sat` (`f = 1`) with exact
endpoint returns.
"""
@inline blend_linear(x_frozen, x_sat, f) = ifelse(
    iszero(f),
    x_frozen,
    ifelse(isone(f), x_sat, (one(f) - f) * x_frozen + f * x_sat),
)

"""
    blended_∂p_∂ρq_tot(thermo_params, T, ∂p_∂ρq_tot_frozen, κ_sat, f)

Blend the frozen and saturated `∂p/∂(ρq_tot)` derivatives by the saturated
fraction `f ∈ [0, 1]`.
"""
@inline function blended_∂p_∂ρq_tot(
    thermo_params,
    T,
    ∂p_∂ρq_tot_frozen,
    κ_sat,
    f,
)
    ∂p_∂ρq_tot_sat = saturated_∂p_∂ρq_tot(thermo_params, T, κ_sat)
    return blend_linear(∂p_∂ρq_tot_frozen, ∂p_∂ρq_tot_sat, f)
end

"""
    MoistJacobianParams{TP, SF <: DerivativeFlag}

Callable-broadcast wrapper bundling `thermo_params` and `sgs_cf_flag` for the
`EquilibriumMicrophysics0M` pressure-derivative broadcasts.
"""
struct MoistJacobianParams{TP, SF <: DerivativeFlag}
    thermo_params::TP
    sgs_cf_flag::SF
end
Base.broadcastable(m::MoistJacobianParams) = tuple(m)

@inline _moist_cloud_fraction(mp::MoistJacobianParams, T, ρ, q_tot, cf) =
    moist_jacobian_cloud_fraction(
        mp.thermo_params,
        T,
        ρ,
        q_tot,
        cf,
        mp.sgs_cf_flag,
    )

@inline _saturated_kappa_0m(mp::MoistJacobianParams, T, ρ, q_tot, f) =
    saturated_kappa(mp.thermo_params, T, ρ, q_tot, f)

@inline _blended_dp_dρq(mp::MoistJacobianParams, T, dp_frozen, κ_sat, f) =
    blended_∂p_∂ρq_tot(mp.thermo_params, T, dp_frozen, κ_sat, f)

"""
    _compute_moist_wave_jacobian_scratch!(p, Y, thermo_params, sgs_cf_flag)

Populate the blended `EquilibriumMicrophysics0M` pressure-derivative scratch
fields read by `_update_u₃_advection_jacobian!`:

  - `p.scratch.ᶜtemp_scalar`: blended `ᶜκ_eff = ∂p/∂(ρe_tot)`.
  - `p.scratch.ᶜtemp_scalar_2`: saturated fraction `ᶜf ∈ [0, 1]` (internal).
  - `p.scratch.ᶜtemp_scalar_3`: blended `ᶜ∂p∂ρq_tot = ∂p/∂(ρq_tot)`.

Returns `nothing`.
"""
function _compute_moist_wave_jacobian_scratch!(
    p,
    Y,
    thermo_params,
    sgs_cf_flag::DerivativeFlag,
)
    (; params) = p
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    FT = Spaces.undertype(axes(Y.c))
    cv_d = FT(CAP.cv_d(params))
    Δcv_v = FT(CAP.cv_v(params)) - cv_d
    T_0 = FT(CAP.T_0(params))
    R_d = FT(CAP.R_d(params))
    R_v = FT(CAP.R_v(params))
    ΔR_v = R_v - R_d
    e_int_v0 = FT(CAP.e_int_v0(params))
    zero_FT = zero(FT)

    moist_params = MoistJacobianParams(thermo_params, sgs_cf_flag)
    ᶜρ = Y.c.ρ
    (ᶜkappa_eff, ᶜf, ᶜdp_dρq_tot) =
        (p.scratch.ᶜtemp_scalar, p.scratch.ᶜtemp_scalar_2, p.scratch.ᶜtemp_scalar_3)

    ᶜcf =
        use_derivative(sgs_cf_flag) && hasproperty(p.precomputed, :ᶜcloud_fraction) ?
        p.precomputed.ᶜcloud_fraction : zero_FT
    @. ᶜf = _moist_cloud_fraction(moist_params, ᶜT, ᶜρ, ᶜq_tot_nonneg, ᶜcf)

    @. ᶜdp_dρq_tot =
        _saturated_kappa_0m(moist_params, ᶜT, ᶜρ, ᶜq_tot_nonneg, ᶜf)

    ᶜkappa_m = @. lazy(
        TD.gas_constant_air(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) /
        TD.cv_m(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice),
    )
    @. ᶜkappa_eff = blend_linear(ᶜkappa_m, ᶜdp_dρq_tot, ᶜf)
    ᶜdp_frozen = @. lazy(
        ᶜkappa_m * (-e_int_v0 - R_d * T_0 - Δcv_v * (ᶜT - T_0)) + ΔR_v * ᶜT,
    )
    @. ᶜdp_dρq_tot = _blended_dp_dρq(
        moist_params,
        ᶜT,
        ᶜdp_frozen,
        ᶜdp_dρq_tot,
        ᶜf,
    )
    return nothing
end

@inline _moist_scratch_fields(::UseDerivative, scratch) =
    (; ᶜκ_eff = scratch.ᶜtemp_scalar, ᶜ∂p∂ρq_tot = scratch.ᶜtemp_scalar_3)
@inline _moist_scratch_fields(::IgnoreDerivative, _) = (;)

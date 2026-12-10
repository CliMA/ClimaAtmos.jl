#####
##### EDMF entrainment and detrainment parameterizations
#####

import Thermodynamics.Parameters as TDP

# Entrainment models

# Helper function for Pi-Group based models
"""
    calculate_pi_groups(
        elev_above_sfc, ref_H, ᶜaʲ, ᶜwʲ, ᶜRHʲ, ᶜbuoyʲ,
        ᶜw⁰, ᶜRH⁰ʲ, ᶜbuoy⁰, ᶜtke
    )

Compute the non-dimensional Π-groups of the PROPHET (`EDMFX` in code)
entrainment closure.

# Arguments

  - `elev_above_sfc`: Cell-center height above the surface, `ᶜz - z_sfc` [m].
  - `ref_H`: Reference pressure scale height [m].
  - `ᶜaʲ`: Updraft area fraction [-].
  - `ᶜwʲ`: Updraft physical vertical velocity [m/s].
  - `ᶜRHʲ`: Updraft relative humidity [-].
  - `ᶜbuoyʲ`: Updraft buoyancy [m/s²].
  - `ᶜw⁰`: Environment physical vertical velocity [m/s].
  - `ᶜRH⁰ʲ`: Environment relative humidity
    (`entrainment_environment_relative_humidity`) [-].
  - `ᶜbuoy⁰`: Environment buoyancy [m/s²].
  - `ᶜtke`: Turbulent kinetic energy [m²/s²].

# Returns

The tuple `(Π₁, Π₂, Π₃, Π₄, Π₅)`, all dimensionless:

  - `Π₁ = z Δbuoy / Δw²`, buoyancy contrast against the velocity contrast.
  - `Π₂ = tke / Δw²`, environment turbulence against the velocity contrast.
  - `Π₃ = √a`, updraft area.
  - `Π₄ = ΔRH`, relative-humidity contrast.
  - `Π₅ = z / ref_H`, elevation normalized by the scale height.

`Π₁` and `Π₂` are divided by the empirical factors 100 and 2 to make them
`O(1)` and are then clipped to `[-1, 1]`; `Δw²` carries an `eps` floor.
"""
function calculate_pi_groups(
    elev_above_sfc,
    ref_H,
    ᶜaʲ,
    ᶜwʲ,
    ᶜRHʲ,
    ᶜbuoyʲ,
    ᶜw⁰,
    ᶜRH⁰ʲ,
    ᶜbuoy⁰,
    ᶜtke,
)
    FT = eltype(elev_above_sfc)
    vel_diff_sq = (ᶜwʲ - ᶜw⁰)^2 + eps(FT)
    Π₁_raw = elev_above_sfc * (ᶜbuoyʲ - ᶜbuoy⁰) / vel_diff_sq
    Π₂_raw = max(ᶜtke, 0) / vel_diff_sq
    Π₃ = sqrt(max(ᶜaʲ, 0))
    Π₄ = ᶜRHʲ - ᶜRH⁰ʲ
    Π₅ = elev_above_sfc / max(ref_H, eps(FT))

    Π₁ = min(max(Π₁_raw / FT(100), FT(-1)), FT(1))
    Π₂ = min(max(Π₂_raw / FT(2), FT(-1)), FT(1))
    return (Π₁, Π₂, Π₃, Π₄, Π₅)
end

"""
    calculate_pi_groups_6(elev_above_sfc, ref_H, ᶜaʲ, ᶜwʲ, ᶜRHʲ, ᶜbuoyʲ,
                          ᶜw⁰, ᶜRH⁰, ᶜbuoy⁰, ᶜtke, ᶜq_condʲ, ᶜq_totʲ)

Six local Galilean- and gauge-invariant nondimensional groups `(Π₁, …, Π₆)`
for `GPInvZEntrainment` and `GPBuoyancyDetrainment`:

  - `Π₁ = clamp(elev_above_sfc * Δb / (100 * Δw²), -1, 1)` (signed),
  - `Π₂ = clamp(max(tke, 0) / (2 * Δw²), 0, 1)`,
  - `Π₃ = sqrt(max(aʲ, 0))`,
  - `Π₄ = clamp(RHʲ - RH⁰, -1, 1)` (signed),
  - `Π₅ = elev_above_sfc / max(ref_H, eps(FT))`,
  - `Π₆ = clamp(max(q_condʲ, 0) / max(q_totʲ, 1e-5), 0, 1)`.
"""
@inline function calculate_pi_groups_6(
    elev_above_sfc,
    ref_H,
    ᶜaʲ,
    ᶜwʲ,
    ᶜRHʲ,
    ᶜbuoyʲ,
    ᶜw⁰,
    ᶜRH⁰,
    ᶜbuoy⁰,
    ᶜtke,
    ᶜq_condʲ,
    ᶜq_totʲ,
)
    FT = eltype(elev_above_sfc)
    vel_diff_sq = (ᶜwʲ - ᶜw⁰)^2 + eps(FT)
    Π₁ = clamp(
        elev_above_sfc * (ᶜbuoyʲ - ᶜbuoy⁰) / (FT(100) * vel_diff_sq),
        FT(-1),
        FT(1),
    )
    Π₂ = clamp(max(ᶜtke, zero(FT)) / (FT(2) * vel_diff_sq), zero(FT), one(FT))
    Π₃ = sqrt(max(ᶜaʲ, zero(FT)))
    Π₄ = clamp(ᶜRHʲ - ᶜRH⁰, FT(-1), FT(1))
    Π₅ = elev_above_sfc / max(ref_H, eps(FT))
    Π₆ = clamp(
        max(ᶜq_condʲ, zero(FT)) / max(ᶜq_totʲ, FT(1e-5)),
        zero(FT),
        one(FT),
    )
    return (Π₁, Π₂, Π₃, Π₄, Π₅, Π₆)
end

"""
    _hydrometeor_enthalpy_diff(thermo_params, T, ::Val{is_ice})

Specific enthalpy difference `h_l(T) - h_d(T)` (`is_ice = false`) or
`h_i(T) - h_d(T)` (`is_ice = true`) [J/kg] carried by lateral hydrometeor
shedding at constant temperature and fixed updraft mass.
"""
@inline _hydrometeor_enthalpy_diff(thermo_params, T, ::Val{false}) =
    TD.enthalpy_liquid(thermo_params, T) - TD.enthalpy_dry(thermo_params, T)
@inline _hydrometeor_enthalpy_diff(thermo_params, T, ::Val{true}) =
    TD.enthalpy_ice(thermo_params, T) - TD.enthalpy_dry(thermo_params, T)

"""
    gp_entr_detr_closures(thermo_params, turbconv_params, ᶜz, z_sfc, ᶜp, ᶜρ,
                          ᶜaʲ, ᶜwʲ, ᶜRHʲ, ᶜbuoyʲ, ᶜw⁰, ᶜRH⁰, ᶜbuoy⁰, ᶜtke,
                          ᶜq_condʲ, ᶜq_totʲ, entr_model, detr_model)

Evaluate the shared-basis `SparseMultiHeadMaternGP32` entrainment and
detrainment closures in one kernel pass and return
`(entr_vel_scale, detr_buoy_scale, detr_nonbuoy_rate)`.
"""
@inline function gp_entr_detr_closures(
    thermo_params,
    turbconv_params,
    ᶜz,
    z_sfc,
    ᶜp,
    ᶜρ,
    ᶜaʲ,
    ᶜwʲ,
    ᶜRHʲ,
    ᶜbuoyʲ,
    ᶜw⁰,
    ᶜRH⁰,
    ᶜbuoy⁰,
    ᶜtke,
    ᶜq_condʲ,
    ᶜq_totʲ,
    entr_model,
    detr_model,
)
    FT = eltype(thermo_params)
    elev_above_sfc = ᶜz - z_sfc
    g = TDP.grav(thermo_params)
    ref_H = max(ᶜp / (ᶜρ * g), eps(FT))
    Π = calculate_pi_groups_6(
        max(elev_above_sfc, zero(FT)),
        ref_H,
        ᶜaʲ,
        ᶜwʲ,
        ᶜRHʲ,
        ᶜbuoyʲ,
        ᶜw⁰,
        ᶜRH⁰,
        ᶜbuoy⁰,
        ᶜtke,
        ᶜq_condʲ,
        ᶜq_totʲ,
    )
    gp = CAP.gp_entr_detr(turbconv_params)
    Π_f32 = (
        Float32(Π[1]),
        Float32(Π[2]),
        Float32(Π[3]),
        Float32(Π[4]),
        Float32(Π[5]),
        Float32(Π[6]),
    )
    (mu_entr, mu_detr_buoy, mu_detr_mix, var) = eval_gp_mu3_var(gp, Π_f32)
    w_ood =
        exp(-var * gp.inv_sigma_02) *
        _gp_ttl_taper(Π_f32[5], gp.pi5_ttl_onset, gp.pi5_ttl_off)

    entr_vel_scale = if entr_model isa GPInvZEntrainment
        base_entr = entrainment_velocity_scale(
            thermo_params,
            turbconv_params,
            ᶜz,
            z_sfc,
            ᶜp,
            ᶜρ,
            ᶜaʲ,
            ᶜwʲ,
            ᶜRHʲ,
            ᶜbuoyʲ,
            ᶜw⁰,
            ᶜRH⁰,
            ᶜbuoy⁰,
            ᶜtke,
            InvZEntrainment(),
        )
        u_entr = clamp(w_ood * mu_entr, -gp.u_max, gp.u_max)
        base_entr * FT(exp(u_entr))
    else
        entrainment_velocity_scale(
            thermo_params,
            turbconv_params,
            ᶜz,
            z_sfc,
            ᶜp,
            ᶜρ,
            ᶜaʲ,
            ᶜwʲ,
            ᶜRHʲ,
            ᶜbuoyʲ,
            ᶜw⁰,
            ᶜRH⁰,
            ᶜbuoy⁰,
            ᶜtke,
            entr_model,
        )
    end

    if detr_model isa GPBuoyancyDetrainment
        u_db = clamp(w_ood * mu_detr_buoy, -gp.u_max, gp.u_max)
        detr_buoy_scale = FT(exp(u_db))
        c_mix_0 = CAP.edmf_detr_mix_coeff(turbconv_params)
        Δb = ᶜbuoyʲ - ᶜbuoy⁰
        g_buoy_pos =
            Δb >= zero(FT) ? one(FT) : exp(max(Δb / FT(5e-3), FT(-20)))
        u_dm = clamp(w_ood * mu_detr_mix, -gp.u_max, gp.u_max)
        sp_gate = c_mix_0 * FT(log1p(exp(u_dm)) / log(2.0f0))
        detr_nonbuoy_rate = (abs(ᶜwʲ - ᶜw⁰) / ref_H) * g_buoy_pos * sp_gate
    else
        detr_buoy_scale = one(FT)
        detr_nonbuoy_rate = zero(FT)
    end

    return (FT(entr_vel_scale), FT(detr_buoy_scale), FT(detr_nonbuoy_rate))
end

"""
    upper_area_limiter_factor(a, turbconv_params)

Return a multiplicative limiter for the entrainment rate based on the
current subdraft area `a`.

The factor smoothly damps entrainment as the area approaches the upper
bound `a_max` (preventing the area from being driven above `a_max`):

    (max(0, 1 - a / a_max))^max_area_limiter_power

The upper bound `a_max` is obtained from `turbconv_params` through
`CAP.max_area`, and `max_area_limiter_power` from `CAP.max_area_limiter_power`.

This is the entrainment counterpart of `lower_area_limiter_factor`,
which damps detrainment near the lower bound `a_min`. Together they keep
`a ∈ [a_min, a_max]` without requiring a comparison between `entr` and `detr`.
"""
@inline function upper_area_limiter_factor(a::FT, turbconv_params) where {FT}
    a_max = CAP.max_area(turbconv_params)
    max_area_limiter_power = CAP.max_area_limiter_power(turbconv_params)
    a_safe = max(eps(FT), a)
    return (max(0, (1 - a_safe / a_max)))^max_area_limiter_power
end

"""
    lower_area_limiter_factor(a, turbconv_params)

Return a multiplicative limiter for the detrainment rate based on the current
subdraft area `a`.

The factor smoothly damps detrainment as the area approaches the lower bound
`a_min` (preventing the area from being driven below `a_min`):

    (max(0, 1 - a_min / a))^min_area_limiter_power

The lower bound `a_min` is obtained from `turbconv_params` through
`CAP.min_area`, and `min_area_limiter_power` from `CAP.min_area_limiter_power`.

This is the detrainment counterpart of `upper_area_limiter_factor`,
which damps entrainment near the upper bound `a_max`. Together they keep
`a ∈ [a_min, a_max]` without requiring a comparison between `entr` and `detr`.
"""
@inline function lower_area_limiter_factor(a::FT, turbconv_params) where {FT}
    a_min = CAP.min_area(turbconv_params)
    min_area_limiter_power = CAP.min_area_limiter_power(turbconv_params)
    a_safe = max(eps(FT), a)
    return (max(0, (1 - a_min / a_safe)))^min_area_limiter_power
end

"""
    entr_buoy_inv_time_scale(Δwʲ, Δbuoyʲ, entr_detr_buoy_inv_tau_max)

Clipped inverse buoyancy time-scale [1/s] used by the buoyancy-driven
entrainment branch:

    τ⁻¹_buoy = min(entr_detr_buoy_inv_tau_max,
                   max(Δbuoyʲ, 0) / max(eps, |Δwʲ|))

Only positive buoyancy contributes (a negatively buoyant plume detrains rather
than entrains), and the rate is capped at `entr_detr_buoy_inv_tau_max` so a
vanishing `Δwʲ` doesn't produce an unbounded rate.
"""
@inline function entr_buoy_inv_time_scale(Δwʲ, Δbuoyʲ, entr_detr_buoy_inv_tau_max)
    FT = typeof(Δwʲ)
    return min(
        entr_detr_buoy_inv_tau_max,
        max(Δbuoyʲ, FT(0)) / max(eps(FT), abs(Δwʲ)),
    )
end

"""
    detr_buoy_inv_time_scale(Δwʲ, Δbuoyʲ, entr_detr_buoy_inv_tau_max)

Clipped inverse buoyancy time-scale [1/s] used by the buoyancy-driven
detrainment branch:

    τ⁻¹_buoy = min(entr_detr_buoy_inv_tau_max,
                   |min(Δbuoyʲ, 0)| / max(eps, |Δwʲ|))

Only negative buoyancy contributes (positive buoyancy doesn't detrain), and
the rate is capped at `entr_detr_buoy_inv_tau_max` so a vanishing `Δwʲ` doesn't
produce an unbounded rate.

Extracted as a helper so it can be reused by `detrainment_rate` (the
explicit detrainment closure) and the `ρa` Newton residual
`sgs_ρa_implicit_tendency!` (where the same buoyancy-detrainment piece appears
in `(ε − δ)`).
"""
@inline function detr_buoy_inv_time_scale(Δwʲ, Δbuoyʲ, entr_detr_buoy_inv_tau_max)
    FT = typeof(Δwʲ)
    return min(
        entr_detr_buoy_inv_tau_max,
        abs(min(Δbuoyʲ, FT(0))) / max(eps(FT), abs(Δwʲ)),
    )
end

"""
    compute_entrainment(ᶜentr_vel_scale, ᶜentr_nonvel_rate, ᶜwʲ)

Total entrainment rate [1/s], assembled from the two precomputed pieces:

    entr = entr_vel_scale * |wʲ|  # velocity-proportional  [1/m] * [m/s]
         + entr_nonvel_rate        # buoyancy-driven + constant [1/s]

`entr_vel_scale` [1/m] is precomputed by `entrainment_velocity_scale` and
`entr_nonvel_rate` [1/s] by `entrainment_nonvel_rate`.
`ᶜwʲ` is the physical updraft vertical velocity [m/s].

TODO: scale the velocity-proportional term with the relative velocity
`|wʲ - w⁰|`, as the formulation has it. Setting `w⁰ = 0` bounds the entrainment
of a draft with `wʲ ≈ 0`, whose area would otherwise grow without limit. The
implicit `u₃` residual already assumes the relative-velocity form, so the `u₃`
and `ρa` residuals use rates that differ by `1/a⁰`.
"""
compute_entrainment(ᶜentr_vel_scale, ᶜentr_nonvel_rate, ᶜwʲ) =
    ᶜentr_vel_scale * abs(ᶜwʲ) + ᶜentr_nonvel_rate

"""
    entrainment_velocity_scale(
        thermo_params, turbconv_params, ᶜz, z_sfc, ᶜp, ᶜρ,
        ᶜaʲ, ᶜwʲ, ᶜRHʲ, ᶜbuoyʲ, ᶜw⁰, ᶜRH⁰ʲ, ᶜbuoy⁰, ᶜtke,
        model_option::AbstractEntrainmentModel,
    )

Velocity-scaling prefactor [1/m] for the model-specific entrainment rate.
The total entrainment rate [1/s] is assembled by `compute_entrainment` as

    entr = entr_vel_scale * abs(wʲ) + entr_nonvel_rate

where the second term comes from `entrainment_nonvel_rate`.
`model_option` selects the entrainment model:

  - `PiGroupsEntrainment`: `Π`-group closure
    (`calculate_pi_groups`), `entr_vel_scale = limiter · max(0, Σᵢ cᵢ|Πᵢ| + c₆) / (ᶜz - z_sfc)` with the coefficients
    `entr_param_vec`.
  - `InvZEntrainment`:
    `entr_vel_scale = limiter · (entr_inv_length + entr_coeff / Δz + S)` with
    `Δz = ᶜz - z_sfc` and the subsaturation term
    `S = (c_subsat / ref_H) G_z max(0, ᶜRHʲ - ᶜRH⁰ʲ)^p`
    (`subsaturation_entrainment_inv_length`) raises entrainment where the draft
    is moister than its environment: mixtures with drier air evaporate draft
    condensate and lose buoyancy. Here, `ref_H = ᶜp / (ᶜρ g)` is the pressure
    scale height.

Both non-trivial models multiply by `upper_area_limiter_factor` and
return zero at or below the surface, where `1/(ᶜz - z_sfc)` is singular.

# Arguments

All state arguments are cell-centered.

  - `thermo_params`: Thermodynamic parameters.
  - `turbconv_params`: Turbulence-convection parameters.
  - `ᶜz`: Height [m].
  - `z_sfc`: Surface elevation [m].
  - `ᶜp`: Pressure [Pa].
  - `ᶜρ`: Air density [kg/m³].
  - `ᶜaʲ`: Updraft area fraction [-].
  - `ᶜwʲ`: Updraft physical vertical velocity [m/s].
  - `ᶜRHʲ`: Updraft relative humidity [-].
  - `ᶜbuoyʲ`: Updraft buoyancy [m/s²].
  - `ᶜw⁰`: Environment physical vertical velocity [m/s].
  - `ᶜRH⁰ʲ`: Environment relative humidity
    (`entrainment_environment_relative_humidity`) [-].
  - `ᶜbuoy⁰`: Environment buoyancy [m/s²].
  - `ᶜtke`: Turbulent kinetic energy [m²/s²].
  - `model_option`: Entrainment model dispatch tag.

# Returns

The non-negative velocity-scaling prefactor [1/m].
"""
function entrainment_velocity_scale(
    thermo_params,
    turbconv_params,
    ᶜz,
    z_sfc,
    ᶜp,
    ᶜρ,
    ᶜaʲ,
    ᶜwʲ,
    ᶜRHʲ,
    ᶜbuoyʲ,
    ᶜw⁰,
    ᶜRH⁰ʲ,
    ᶜbuoy⁰,
    ᶜtke,
    ::PiGroupsEntrainment,
)
    FT = eltype(thermo_params)

    elev_above_sfc = ᶜz - z_sfc
    # If elevation above surface is not positive, terms like 1/elev_above_sfc
    # become singular. Model assumes operation above the surface.
    if elev_above_sfc <= eps(FT)
        return zero(FT)
    end

    g = TDP.grav(thermo_params)
    ref_H = ᶜp / (ᶜρ * g) # Pressure scale height

    Π₁, Π₂, Π₃, Π₄, Π₅ = calculate_pi_groups(
        elev_above_sfc,
        ref_H,
        ᶜaʲ,
        ᶜwʲ,
        ᶜRHʲ,
        ᶜbuoyʲ,
        ᶜw⁰,
        ᶜRH⁰ʲ,
        ᶜbuoy⁰,
        ᶜtke,
    )

    entr_param_vec = CAP.entr_param_vec(turbconv_params)
    pi_sum =
        entr_param_vec[1] * abs(Π₁) +
        entr_param_vec[2] * abs(Π₂) +
        entr_param_vec[3] * abs(Π₃) +
        entr_param_vec[4] * abs(Π₄) +
        entr_param_vec[5] * abs(Π₅) +
        entr_param_vec[6]

    area_limiter_factor = upper_area_limiter_factor(ᶜaʲ, turbconv_params)
    entr_vel_scale = area_limiter_factor * max(0, pi_sum) / elev_above_sfc
    return max(0, entr_vel_scale)
end

function entrainment_velocity_scale(
    thermo_params,
    turbconv_params,
    ᶜz,
    z_sfc,
    ᶜp,
    ᶜρ,
    ᶜaʲ,
    ᶜwʲ,
    ᶜRHʲ,
    ᶜbuoyʲ,
    ᶜw⁰,
    ᶜRH⁰ʲ,
    ᶜbuoy⁰,
    ᶜtke,
    ::InvZEntrainment,
)
    FT = eltype(thermo_params)
    entr_inv_length = CAP.entr_inv_length(turbconv_params)
    entr_coeff = CAP.entr_coeff(turbconv_params)

    elev_above_sfc = ᶜz - z_sfc
    # If elevation above surface is not positive, terms like 1/elev_above_sfc
    # become singular. Model assumes operation above the surface.
    if elev_above_sfc <= eps(FT)
        return zero(FT)
    end

    area_limiter_factor = upper_area_limiter_factor(ᶜaʲ, turbconv_params)
    subsat_inv_length = subsaturation_entrainment_inv_length(
        thermo_params,
        turbconv_params,
        elev_above_sfc,
        ᶜp,
        ᶜρ,
        ᶜRHʲ,
        ᶜRH⁰ʲ,
    )
    entr_vel_scale =
        area_limiter_factor *
        (entr_inv_length + entr_coeff / elev_above_sfc + subsat_inv_length)
    return max(0, entr_vel_scale)
end

"""
    subsaturation_entrainment_inv_length(
        thermo_params, turbconv_params, elev_above_sfc, ᶜp, ᶜρ, ᶜRHʲ, ᶜRH⁰ʲ,
    )

Subsaturation term [1/m] of the `InvZEntrainment` velocity-scaling prefactor,

    (c_subsat / ref_H) G_z max(0, ᶜRHʲ - ᶜRH⁰ʲ)^p,

with `ref_H = ᶜp / (ᶜρ g)` the pressure scale height, `c_subsat` =
`entr_subsat_coeff`, `p` = `entr_subsat_power`, and `G_z` the height gate
(`subsaturation_height_gate`) at the height `elev_above_sfc / ref_H`.

The humidity factor is the updraft–environment relative-humidity contrast, with
both relative humidities taken against saturation over the updraft condensate
(`environment_relative_humidity_draft_phase`). For a saturated updraft, it is
the deficit that evaporates updraft condensate in mixtures with environmental
air, including supercooled liquid mixed with air at ice saturation. The factor
vanishes where the updraft is no moister than its environment and inside
overcast layers, and it is small below cloud base, where the updraft is only
slightly moister than its environment.

With `edmf_subsat_uses_grid_mean_rh`, the humidity factor is the environment
deficit `max(0, 1 - ᶜRH⁰ʲ)`.
"""
function subsaturation_entrainment_inv_length(
    thermo_params,
    turbconv_params,
    elev_above_sfc,
    ᶜp,
    ᶜρ,
    ᶜRHʲ,
    ᶜRH⁰ʲ,
)
    FT = eltype(thermo_params)
    c_subsat = CAP.entr_subsat_coeff(turbconv_params)
    # The coefficient is uniform across the domain, so this branch takes the
    # same path in every thread and skips the power below when the term is off.
    c_subsat == 0 && return zero(FT)
    p_subsat = CAP.entr_subsat_power(turbconv_params)
    ref_H = ᶜp / (ᶜρ * TDP.grav(thermo_params))
    G_z = subsaturation_height_gate(turbconv_params, elev_above_sfc / ref_H)
    ΔRH =
        CAP.edmf_subsat_uses_grid_mean_rh(turbconv_params) ?
        max(0, 1 - ᶜRH⁰ʲ) : max(0, ᶜRHʲ - ᶜRH⁰ʲ)
    return (c_subsat / ref_H) * G_z * ΔRH^p_subsat
end

"""
    subsaturation_height_gate(turbconv_params, Π₅)

Height gate `G_z = δΠ₅² / (δΠ₅² + ΔΠ₅²)` [-] of the subsaturation term, with
`δΠ₅ = max(0, Π₅ - Π₅_min)`, `Π₅` the height above the surface in pressure
scale heights, `Π₅_min` = `entr_subsat_height_min`, and `ΔΠ₅` =
`entr_subsat_height_width`. The gate is `0` up to `Π₅_min`, `1/2` at
`Π₅_min + ΔΠ₅`, and approaches `1` above. For `ΔΠ₅ = 0` the gate is off and
`G_z = 1` at all heights.
"""
@inline function subsaturation_height_gate(turbconv_params, Π₅)
    ΔΠ₅ = CAP.entr_subsat_height_width(turbconv_params)
    ΔΠ₅ > 0 || return one(Π₅)
    δΠ₅ = max(0, Π₅ - CAP.entr_subsat_height_min(turbconv_params))
    return δΠ₅^2 / max(δΠ₅^2 + ΔΠ₅^2, eps(typeof(ΔΠ₅)))
end

"""
    environment_relative_humidity_draft_phase(
        thermo_params, ᶜT⁰, ᶜp, ᶜq_tot⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜq_liqʲ, ᶜq_iceʲ,
    )

Environment relative humidity [-] against saturation over the updraft
condensate: the environment vapor pressure divided by the saturation vapor
pressure at the environment temperature `ᶜT⁰` for the liquid fraction of
`(ᶜq_liqʲ, ᶜq_iceʲ)`, clipped to `[0, 1]`. Without updraft condensate, the
liquid fraction follows the temperature, as in `TD.relative_humidity`.

`TD.relative_humidity` measures each subdomain against its own condensate:
below freezing, a condensate-free environment against ice and a liquid updraft
against liquid. Their difference understates the deficit that evaporates the
updraft liquid, by a factor of about 3 at 258 K and 80% relative humidity over
liquid.
"""
@inline function environment_relative_humidity_draft_phase(
    thermo_params,
    ᶜT⁰,
    ᶜp,
    ᶜq_tot⁰,
    ᶜq_liq⁰,
    ᶜq_ice⁰,
    ᶜq_liqʲ,
    ᶜq_iceʲ,
)
    FT = eltype(thermo_params)
    p_vap = TD.partial_pressure_vapor(thermo_params, ᶜp, ᶜq_tot⁰, ᶜq_liq⁰, ᶜq_ice⁰)
    p_vap_sat = TD.saturation_vapor_pressure(thermo_params, ᶜT⁰, ᶜq_liqʲ, ᶜq_iceʲ)
    return clamp(p_vap / (p_vap_sat + ϵ_numerics(FT)), 0, 1)
end

"""
    entrainment_environment_relative_humidity(
        thermo_params, turbconv_params, ᶜT⁰, ᶜp, ᶜq_tot⁰, ᶜq_liq⁰, ᶜq_ice⁰,
        ᶜq_liqʲ, ᶜq_iceʲ,
    )

Environment relative humidity [-] of the entrainment closures: against
saturation over the updraft condensate
(`environment_relative_humidity_draft_phase`) or, with
`edmf_subsat_uses_grid_mean_rh`, against saturation over the environment
condensate (`TD.relative_humidity`).
"""
@inline function entrainment_environment_relative_humidity(
    thermo_params,
    turbconv_params,
    ᶜT⁰,
    ᶜp,
    ᶜq_tot⁰,
    ᶜq_liq⁰,
    ᶜq_ice⁰,
    ᶜq_liqʲ,
    ᶜq_iceʲ,
)
    CAP.edmf_subsat_uses_grid_mean_rh(turbconv_params) &&
        return TD.relative_humidity(
            thermo_params, ᶜT⁰, ᶜp, ᶜq_tot⁰, ᶜq_liq⁰, ᶜq_ice⁰,
        )
    return environment_relative_humidity_draft_phase(
        thermo_params, ᶜT⁰, ᶜp, ᶜq_tot⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜq_liqʲ, ᶜq_iceʲ,
    )
end

"""
    entrainment_nonvel_rate(turbconv_params, ᶜaʲ, ᶜwʲ, ᶜbuoyʲ, ᶜw⁰, ᶜbuoy⁰,
                            model_option::AbstractEntrainmentModel)

The entrainment rate [1/s] carried by the terms that are not proportional to
`|wʲ|`.
"""
function entrainment_nonvel_rate(
    turbconv_params,
    ᶜaʲ,
    ᶜwʲ,
    ᶜbuoyʲ,
    ᶜw⁰,
    ᶜbuoy⁰,
    ::AbstractEntrainmentModel,
)
    return zero(ᶜaʲ)
end

function entrainment_nonvel_rate(
    turbconv_params,
    ᶜaʲ,
    ᶜwʲ,
    ᶜbuoyʲ,
    ᶜw⁰,
    ᶜbuoy⁰,
    ::Union{InvZEntrainment, GPInvZEntrainment},
)
    entr_buoy_coeff = CAP.entr_buoy_coeff(turbconv_params)
    entr_detr_buoy_inv_tau_max = CAP.entr_detr_buoy_inv_tau_max(turbconv_params)
    entr_inv_tau = CAP.entr_inv_tau(turbconv_params)

    buoy_rate =
        entr_buoy_coeff * entr_buoy_inv_time_scale(
            ᶜwʲ - ᶜw⁰,
            ᶜbuoyʲ - ᶜbuoy⁰,
            entr_detr_buoy_inv_tau_max,
        )

    area_limiter_factor = upper_area_limiter_factor(ᶜaʲ, turbconv_params)
    return area_limiter_factor * (buoy_rate + entr_inv_tau)
end

# Fixed scale constants for `organized_entrainment_rate`.
const EDMF_ORG_ENTR_W_ENV_SCALE = 0.01     # w_s [m/s]: environment ascent ramp scale
const EDMF_ORG_ENTR_W_UP_SCALE = 0.5       # w_r [m/s]: updraft velocity gate scale
const EDMF_ORG_ENTR_QC_SCALE = 2.0e-6      # q_r [kg/kg]: updraft cloud condensate gate scale
const EDMF_ORG_ENTR_B_SCALE = 5.0e-3       # b_r [m/s²]: updraft buoyancy gate scale
const EDMF_ORG_ENTR_A_FLOOR = 0.01         # a_floor [-]: area floor on 1/ρa divergence
const EDMF_ORG_ENTR_RATE_CAP = 2.0e-3      # ε_cap [1/s]: implicit-stability rate cap

@inline function _edmf_org_smooth_gate(x::FT) where {FT}
    # Evaluates S(x) = x₊² / (1 + x₊²) as 1 / (1 + x₊⁻²) for x > 0 to avoid
    # Float32 overflow (`Inf / Inf = NaN`) at large x while remaining C¹ and exact.
    xp = max(x, zero(FT))
    inv_xp = inv(xp)
    return ifelse(xp > zero(FT), one(FT) / (one(FT) + inv_xp * inv_xp), zero(FT))
end

"""
    organized_entrainment_rate(
        turbconv_params, aʲ, ρaʲ, ρ, ρa⁰_val, wʲ, w⁰, q_cʲ, bʲ, R,
    )

Organized lateral inflow rate `ε_org` [1/s] transferring ascending environment
air (`w⁰ > 0`) into a rising, cloudy, positively buoyant convective updraft over
one plume radius `R`:

    r(w⁰)   = w⁰₊² / (w⁰₊ + w_s),
    g_b     = S(wʲ / w_r) · S(q_cʲ / q_r) · S(bʲ / b_r),   S(x) = x₊² / (1 + x₊²),
    ε_org   = ω_org · L_a(aʲ) · min(ε_cap, (1 − aʲ)₊² · g_b · ρa⁰₊ · r(w⁰) / (max(ρaʲ, ρ · a_floor) · R)),

with weight `ω_org = CAP.edmf_organized_entr_weight(turbconv_params) ∈ [0, 1]`
outside `min(ε_cap, …)` so intermediate weights act as proportional doses
everywhere, `L_a = upper_area_limiter_factor`, and `q_cʲ` equal to updraft cloud
liquid plus cloud ice (excluding rain and snow).
"""
@inline function organized_entrainment_rate(
    turbconv_params,
    aʲ,
    ρaʲ,
    ρ,
    ρa⁰_val,
    wʲ,
    w⁰,
    q_cʲ,
    bʲ,
    R,
)
    FT = typeof(aʲ)
    ω_org = CAP.edmf_organized_entr_weight(turbconv_params)
    w_s = FT(EDMF_ORG_ENTR_W_ENV_SCALE)
    w_r = FT(EDMF_ORG_ENTR_W_UP_SCALE)
    q_r = FT(EDMF_ORG_ENTR_QC_SCALE)
    b_r = FT(EDMF_ORG_ENTR_B_SCALE)
    a_floor = FT(EDMF_ORG_ENTR_A_FLOOR)
    ε_cap = FT(EDMF_ORG_ENTR_RATE_CAP)

    w0_pos = max(w⁰, zero(FT))
    r_w0 = (w0_pos * w0_pos) / (w0_pos + w_s)
    g_b =
        _edmf_org_smooth_gate(wʲ / w_r) *
        _edmf_org_smooth_gate(q_cʲ / q_r) *
        _edmf_org_smooth_gate(bʲ / b_r)
    one_minus_a = max(one(FT) - aʲ, zero(FT))
    ρa0_pos = max(ρa⁰_val, zero(FT))
    ρa_denom = max(ρaʲ, ρ * a_floor)
    L_a = upper_area_limiter_factor(aʲ, turbconv_params)
    raw_rate =
        (one_minus_a * one_minus_a) * g_b * ρa0_pos * r_w0 /
        max(ρa_denom * R, floatmin(FT))
    return ω_org * L_a * min(ε_cap, raw_rate)
end

"""
    compute_detrainment(turbconv_params, aʲ, ρaʲ, buoy_inv_time_scale,
                        massflux_vert_div, detr_model)

Total detrainment rate [1/s] from `detrainment_rate`, which internally applies
`lower_area_limiter_factor` so that detrainment is damped as `a → a_min`.

Arguments:

  - `turbconv_params`: Turbulence convection parameters.
  - `aʲ`: Updraft area fraction [-].
  - `ρaʲ`: Updraft density-area product [kg/m³].
  - `buoy_inv_time_scale`: Clipped inverse buoyancy time scale [1/s] from
    `detr_buoy_inv_time_scale`. The caller chooses where to evaluate
    it (centers, or faces with subsequent `ᶜinterp`) to control smoothness.
  - `massflux_vert_div`: Vertical divergence of the updraft mass flux [kg/(m³ s)].
  - `detr_model`: Object specifying the detrainment model.

Returns the total detrainment rate [1/s].
"""
function compute_detrainment(
    turbconv_params,
    aʲ,
    ρaʲ,
    buoy_inv_time_scale,
    massflux_vert_div,
    detr_model,
    detr_buoy_scale = one(eltype(ρaʲ)),
    detr_nonbuoy_rate = zero(eltype(ρaʲ)),
)
    return detrainment_rate(
        turbconv_params,
        aʲ,
        ρaʲ,
        buoy_inv_time_scale,
        massflux_vert_div,
        detr_model,
        detr_buoy_scale,
        detr_nonbuoy_rate,
    )
end

"""
    detrainment_rate(turbconv_params, ᶜaʲ, ᶜρaʲ, ᶜbuoy_inv_time_scale,
                     ᶜmassflux_vert_div, detr_model::AbstractDetrainmentModel,
                     ᶜdetr_buoy_scale = one(eltype(ᶜρaʲ)),
                     ᶜdetr_nonbuoy_rate = zero(eltype(ᶜρaʲ)))

Model-specific detrainment rate [1/s] for a given detrainment model.

The `AbstractDetrainmentModel` fallback returns zero. For
`BuoyancyVelocityDetrainment` and `GPBuoyancyDetrainment` the rate is

    detr = max(0, lower_area_limiter_factor(aʲ) ·
                  (c_buoy s_buoy τ⁻¹_buoy + δ_mix −
                   c_div min(massflux_vert_div, 0) / ρaʲ)),

with `c_buoy = detr_buoy_coeff`, `s_buoy = ᶜdetr_buoy_scale`,
`δ_mix = ᶜdetr_nonbuoy_rate`, and `c_div = detr_massflux_vertdiv_coeff`. Only a
converging (negative) mass-flux divergence detrains, and
`lower_area_limiter_factor` damps the rate as `a → a_min`.
"""
function detrainment_rate(
    turbconv_params,
    ᶜaʲ,
    ᶜρaʲ,
    ᶜbuoy_inv_time_scale,
    ᶜmassflux_vert_div,
    ::AbstractDetrainmentModel,
    ᶜdetr_buoy_scale = one(eltype(ᶜρaʲ)),
    ᶜdetr_nonbuoy_rate = zero(eltype(ᶜρaʲ)),
)
    return zero(eltype(ᶜρaʲ))
end

function detrainment_rate(
    turbconv_params,
    ᶜaʲ,
    ᶜρaʲ,
    ᶜbuoy_inv_time_scale,
    ᶜmassflux_vert_div,
    ::Union{BuoyancyVelocityDetrainment, GPBuoyancyDetrainment},
    ᶜdetr_buoy_scale = one(eltype(ᶜρaʲ)),
    ᶜdetr_nonbuoy_rate = zero(eltype(ᶜρaʲ)),
)
    FT = eltype(ᶜρaʲ)
    detr_buoy_coeff = CAP.detr_buoy_coeff(turbconv_params)
    detr_massflux_vertdiv_coeff =
        CAP.detr_massflux_vertdiv_coeff(turbconv_params)

    area_limiter_factor = lower_area_limiter_factor(ᶜaʲ, turbconv_params)
    detr_buoy_term =
        detr_buoy_coeff * ᶜdetr_buoy_scale * ᶜbuoy_inv_time_scale +
        ᶜdetr_nonbuoy_rate
    detr =
        area_limiter_factor *
        (
            detr_buoy_term -
            detr_massflux_vertdiv_coeff * min(ᶜmassflux_vert_div, 0) / max(eps(FT), ᶜρaʲ)
        )

    return max(zero(detr), detr)
end

"""
    turbulent_entrainment(turbconv_params, ᶜaʲ, ᶜz = 0, z_sfc = 0, tke = 0, R = 1)

Turbulent (diffusive) entrainment rate [1/s] of an updraft of area fraction
`ᶜaʲ` and radius `R` [m] at altitude `ᶜz` above the surface `z_sfc`, with `tke`
the isotropic TKE [m²/s²]:

    turb_entr = (max(0, c₁ exp(-c₂ aʲ)) + 2 c_e √max(0, tke) / R) ·
                exp(-(max(0, z - z_sfc) / H_t)²),

with `(c₁, c₂) = turb_entr_param_vec`, `c_e = turb_entr_tke_coeff` and
`H_t = turb_entr_height_scale` (`gaussian_height_taper`; no taper for
`H_t = 0`). The first term decays as the updraft fills the grid box. The
second is the exchange across the updraft edge by the turbulence the updraft
is embedded in: an edge velocity `c_e √tke` on the perimeter `2πR` of a plume
of cross section `πR²`, with `R` from `plume_radius`, the radius of the form
drag. Unlike the dynamical
entrainment of `compute_entrainment`, neither term scales with the updraft
velocity. Precomputed into `p.precomputed.ᶜturb_entrʲs` and added to the
dynamical rate in `edmfx_entr_detr_tendency!`.
"""
function turbulent_entrainment(
    turbconv_params,
    ᶜaʲ,
    ᶜz = zero(ᶜaʲ),
    z_sfc = zero(ᶜaʲ),
    tke = zero(ᶜaʲ),
    R = one(ᶜaʲ),
)
    (c₁, c₂) = CAP.turb_entr_param_vec(turbconv_params)
    c_e = CAP.turb_entr_tke_coeff(turbconv_params)
    H_t = CAP.turb_entr_height_scale(turbconv_params)
    rate = max(c₁ * exp(-c₂ * ᶜaʲ), 0) + 2 * c_e * sqrt(max(tke, zero(tke))) / R
    return rate * gaussian_height_taper(ᶜz, z_sfc, H_t)
end

"""
    environment_tail_shift(T′T′, q′q′, corr_Tq, α_T, α_q, f)

Shift `(ΔT, Δq)` of the mean of the top fraction `f` of the environment's
Gaussian subgrid `(T′, q′)` distribution, ranked by the linear selector
`s′ = α_T T′ + α_q q′`, relative to its mean:

    Δx = C(f) Cov(x′, s′) / σ_s,
    σ_s² = α_T² σ_T² + 2 α_T α_q r σ_T σ_q + α_q² σ_q²,

with `r` the T–q correlation and `C(f) = percentile_bounds_mean_norm(1 - f, 1)`
the mean of a standard normal over its top fraction `f` (the conditional mean of
a jointly Gaussian variable over a half-space beyond a quantile of `s′`).
`C(1/2) = √(2/π)` and `C(1) = 0`. Returns zeros where the subgrid variance
vanishes, so the environment mean is recovered as the variance goes to zero
(fine grids).
"""
@inline function environment_tail_shift(T′T′, q′q′, corr_Tq, α_T, α_q, f)
    FT = typeof(T′T′)
    σ_T = sqrt(max(T′T′, zero(FT)))
    σ_q = sqrt(max(q′q′, zero(FT)))
    r = clamp(corr_Tq, -one(FT), one(FT))
    cov_Ts = α_T * σ_T^2 + α_q * r * σ_T * σ_q
    cov_qs = α_q * σ_q^2 + α_T * r * σ_T * σ_q
    σ_s² = α_T * cov_Ts + α_q * cov_qs
    has_variance = σ_s² > floatmin(FT)
    k =
        percentile_bounds_mean_norm(one(FT) - FT(f), one(FT)) /
        sqrt(max(σ_s², floatmin(FT)))
    return (
        ifelse(has_variance, k * cov_Ts, zero(FT)),
        ifelse(has_variance, k * cov_qs, zero(FT)),
    )
end

"""
    tail_entrainment_increments(
        thermo_params, f, T⁰, q_tot⁰, q_liq⁰, q_ice⁰,
        T′T′, q′q′, corr_Tq, ρa⁰, ρaʲ, entr, dt,
    )

Increments `(; mse, q_tot)` of the air drawn in by the dynamical entrainment
`entr` [1/s], relative to the environment mean, when that air is the top
fraction `f` of the environment's subgrid distribution in moist static energy,
`s′ = c_p T′ + L_v q′` (`environment_tail_shift`); `f = 1` is the environment
mean.

Both increments come from the same tail state `(T⁰ + ΔT, q_tot⁰ + Δq)`, and
the moist static energy uses the model's enthalpy with the environment's
condensate, so the entrained air is one realizable parcel. Realizability: the
top fraction `f` holds `f ρa⁰`. When the mass entrained in one step,
`M = entr ρaʲ dt`, exceeds it, the step draws the top fraction `M / ρa⁰`
instead, the most moist static energy that mass can carry, and the environment
mean once `M ≥ ρa⁰`. Because the environment is diagnosed as grid mean minus
updrafts, the environment gives up exactly what the updraft entrains, and total
water and energy are unchanged.
"""
@inline function tail_entrainment_increments(
    thermo_params, f, T⁰, q_tot⁰, q_liq⁰, q_ice⁰,
    T′T′, q′q′, corr_Tq, ρa⁰, ρaʲ, entr, dt,
)
    FT = typeof(T⁰)
    α_T = FT(TDP.cp_d(thermo_params))
    α_q = FT(TDP.LH_v0(thermo_params))
    entrained_per_step = max(entr, zero(FT)) * max(ρaʲ, zero(FT)) * FT(dt)
    f_eff = min(
        one(FT),
        max(FT(f), entrained_per_step / max(ρa⁰, floatmin(FT))),
    )
    ΔT, Δq = environment_tail_shift(T′T′, q′q′, corr_Tq, α_T, α_q, f_eff)
    q_tot_e = max(q_tot⁰ + Δq, zero(FT))
    T_e = T⁰ + ΔT
    Δmse =
        TD.enthalpy(thermo_params, T_e, q_tot_e, q_liq⁰, q_ice⁰) -
        TD.enthalpy(thermo_params, T⁰, q_tot⁰, q_liq⁰, q_ice⁰)
    return (; mse = Δmse, q_tot = q_tot_e - q_tot⁰)
end

"""
    tail_entrainment_fields(p, f_tail)

The environment fields that `tail_entrainment_increments` reads,
`(ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq)`, for the
column loops of the entrainment tendency, or
an empty tuple when tail entrainment is off: for `f_tail = 1`, and without the
SGS covariance cache (`uses_covariances`), where the environment has no subgrid
variance and its tail is its mean.
"""
function tail_entrainment_fields(p, f_tail)
    (f_tail < 1 && hasproperty(p.precomputed, :ᶜT′T′)) || return ()
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq) =
        p.precomputed
    return (ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq)
end

"""
    edmfx_entr_detr_tendency!(Yₜ, Y, p, t, turbconv_model)

Add the entrainment contribution to the EDMF scalar tendencies (`mse`,
`q_tot`, and the microphysics tracers carried by the updraft).

Detrainment is **not** applied here; scalars are detrained implicitly through
the area divergence of the mass flux in `sgs_ρa_implicit_tendency!`.

The entrainment rate is assembled lazily from the precomputed
`ᶜentr_vel_scaleʲs`, `ᶜentr_nonvel_rateʲs`, and the updraft physical
velocity via `compute_entrainment`, and the turbulent entrainment
`ᶜturb_entrʲs` (`turbulent_entrainment`) is added to it. Each updraft
scalar `χʲ` is relaxed toward its **environment** value,

    ∂χʲ/∂t += (entr + turb_entr) (χ⁰ - χʲ),

plus `entr Δχ_tail` for `mse` and `q_tot` when `edmf_tail_entr_fraction < 1`
(`tail_entrainment_increments`).

The generic method is a no-op; the `PrognosticEDMFX` method mutates
`Yₜ.c.sgsʲs` and returns `nothing`. See the "PROPHET: Closures" page
(`docs/src/prophet_closures.md`).
"""
edmfx_entr_detr_tendency!(Yₜ, Y, p, t, turbconv_model) = nothing

function edmfx_entr_detr_tendency!(Yₜ, Y, p, t, turbconv_model::PrognosticEDMFX)
    (; ᶜK, ᶜh_tot, ᶜturb_entrʲs, ᶜuʲs) = p.precomputed
    (; ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs) = p.precomputed
    χ_names = sgs_tracer_names(Y)
    FT = eltype(p.params)
    thermo_params = CAP.thermodynamics_params(p.params)
    f_tail = FT(CAP.edmf_tail_entr_fraction(p.params))
    (; dt) = p
    tail_fields = tail_entrainment_fields(p, f_tail)
    # One fused column loop for every draft and scalar.
    DataLayouts.foreach_column(
        Yₜ.c, Y.c, Fields.local_geometry_field(Y.c), ᶜK, ᶜh_tot,
        (ᶜturb_entrʲs, ᶜuʲs, ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs),
        tail_fields,
    ) do Yₜc, Yc, ᶜlg, ᶜK, ᶜh_tot,
    (ᶜturb_entrʲs, ᶜuʲs, ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs),
    tail_fields
        ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
        ᶜmse⁰ = @. specific_env_mse(
            Yc.ρ, Yc.sgsʲs, ᶜh_tot, ᶜK, ᶜρa⁰, turbconv_model,
        )
        ᶜχ⁰s = unrolled_map((@name(q_tot), χ_names...)) do χ_name
            @inline
            Base.materialize(ᶜspecific_env_value(χ_name, Yc, ᶜρa⁰, turbconv_model))
        end
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            ᶜsgsʲ = Yc.sgsʲs.:($j)
            ᶜsgsʲₜ = Yₜc.sgsʲs.:($j)
            ᶜuʲ = ᶜuʲs.:($j)
            ᶜentrʲ = @. compute_entrainment(
                ᶜentr_vel_scaleʲs.:($$j),
                ᶜentr_nonvel_rateʲs.:($$j),
                get_physical_w(ᶜuʲ, ᶜlg),
            )
            ᶜentr_totʲ = @. ᶜentrʲ + ᶜturb_entrʲs.:($$j)
            @. ᶜsgsʲₜ.mse += ᶜentr_totʲ * (ᶜmse⁰ - ᶜsgsʲ.mse)
            unrolled_foreach((@name(q_tot), χ_names...), ᶜχ⁰s) do χ_name, ᶜχ⁰
                @inline
                ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                ᶜχʲₜ = MatrixFields.get_field(ᶜsgsʲₜ, χ_name)
                @. ᶜχʲₜ += ᶜentr_totʲ * (ᶜχ⁰ - ᶜχʲ)
            end
            # Dynamical entrainment draws from the environment's tail
            # (`tail_entrainment_increments`); turbulent entrainment, a two-way
            # exchange outside the ρa equation, mixes the environment and updraft means.
            if !isempty(tail_fields)
                (ᶜT⁰, ᶜq_tot⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq) = tail_fields
                ᶜρaʲ = ᶜsgsʲ.ρa
                ᶜtailʲ = @. tail_entrainment_increments(
                    thermo_params, f_tail, ᶜT⁰, ᶜq_tot⁰, ᶜq_liq⁰, ᶜq_ice⁰,
                    ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜρa⁰, ᶜρaʲ, ᶜentrʲ, dt,
                )
                @. ᶜsgsʲₜ.mse += ᶜentrʲ * ᶜtailʲ.mse
                @. ᶜsgsʲₜ.q_tot += ᶜentrʲ * ᶜtailʲ.q_tot
            end
        end
    end

    turbconv_params = CAP.turbconv_params(p.params)
    c_detr_cond = FT(CAP.edmf_condensate_detr_coeff(turbconv_params))
    c_detr_prec = FT(CAP.edmf_precip_detr_coeff(turbconv_params))
    has_hyd_detr =
        (c_detr_cond > zero(FT) || c_detr_prec > zero(FT)) &&
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics
    if has_hyd_detr
        (;
            ᶜρʲs,
            ᶜρ_diffʲs,
            ᶜdetr_buoy_scaleʲs,
            ᶜdetr_nonbuoy_rateʲs,
            ᶠu³ʲs,
            ᶜTʲs,
        ) = p.precomputed
        (; ᶠgradᵥ_ᶜΦ) = p.core
        detr_model = p.atmos.edmfx_model.detr_model
        entr_detr_buoy_inv_tau_max =
            CAP.entr_detr_buoy_inv_tau_max(turbconv_params)
        ᶠlg = Fields.local_geometry_field(Y.f)
        zero_FT = zero(FT)
        ᶠbottom_bias_zero_bot =
            Operators.BottomBiasedC2F(bottom = Operators.SetValue(zero_FT))
        hyd_specs = (
            (@name(q_lcl), c_detr_cond, Val(false)),
            (@name(q_icl), c_detr_cond, Val(true)),
            (@name(q_rai), c_detr_prec, Val(false)),
            (@name(q_sno), c_detr_prec, Val(true)),
        )
        # Separate column pass so default-off runs (`c_detr_cond == 0` and
        # `c_detr_prec == 0`) stay untouched and AD-safe (`ForwardDiff.Dual`).
        DataLayouts.foreach_column(
            Yₜ.c,
            Y.c,
            ᶜρʲs,
            ᶜρ_diffʲs,
            (ᶜdetr_buoy_scaleʲs, ᶜdetr_nonbuoy_rateʲs),
            ᶠu³ʲs,
            ᶜTʲs,
            ᶠgradᵥ_ᶜΦ,
            ᶠlg,
        ) do Yₜc,
        Yc,
        ᶜρʲs,
        ᶜρ_diffʲs,
        (ᶜdetr_buoy_scaleʲs, ᶜdetr_nonbuoy_rateʲs),
        ᶠu³ʲs,
        ᶜTʲs,
        ᶠgradᵥ_ᶜΦ,
        ᶠlg
            ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
            ᶜhyd⁰s = unrolled_map(hyd_specs) do (χ_name, _, _)
                @inline
                Base.materialize(
                    ᶜspecific_env_value(χ_name, Yc, ᶜρa⁰, turbconv_model),
                )
            end
            for j in 1:n_mass_flux_subdomains(turbconv_model)
                ᶜsgsʲ = Yc.sgsʲs.:($j)
                ᶜsgsʲₜ = Yₜc.sgsʲs.:($j)
                ᶜρaʲ = ᶜsgsʲ.ρa
                ᶜρʲ = ᶜρʲs.:($j)
                ᶜaʲ = @. draft_area(ᶜρaʲ, ᶜρʲ)
                ᶜTʲ = ᶜTʲs.:($j)
                ᶜbuoy_inv_time_scale = @inline @. lazy(
                    ᶜinterp(
                        detr_buoy_inv_time_scale(
                            get_physical_w(ᶠu³ʲs.:($$j), ᶠlg),
                            vertical_buoyancy_acceleration(
                                ᶠinterp(ᶜρ_diffʲs.:($$j)),
                                ᶠgradᵥ_ᶜΦ,
                                ᶠlg,
                            ),
                            entr_detr_buoy_inv_tau_max,
                        ),
                    ),
                )
                ᶜdetrʲ = @inline @. lazy(
                    compute_detrainment(
                        turbconv_params,
                        ᶜaʲ,
                        ᶜρaʲ,
                        ᶜbuoy_inv_time_scale,
                        ᶜdivᵥ(ᶠbottom_bias_zero_bot(ᶜρaʲ) * ᶠu³ʲs.:($$j)),
                        detr_model,
                        ᶜdetr_buoy_scaleʲs.:($$j),
                        ᶜdetr_nonbuoy_rateʲs.:($$j),
                    ),
                )
                unrolled_foreach(hyd_specs, ᶜhyd⁰s) do (χ_name, c_χ, is_ice), ᶜχ⁰
                    @inline
                    ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                    ᶜχʲₜ = MatrixFields.get_field(ᶜsgsʲₜ, χ_name)
                    ᶜD_χ = @inline @. lazy(
                        c_χ * ᶜdetrʲ * max(zero_FT, ᶜχʲ - max(zero_FT, ᶜχ⁰)),
                    )
                    @. ᶜχʲₜ -= ᶜD_χ
                    @. ᶜsgsʲₜ.q_tot -= ᶜD_χ
                    @. ᶜsgsʲₜ.mse -=
                        _hydrometeor_enthalpy_diff(thermo_params, ᶜTʲ, is_ice) *
                        ᶜD_χ
                end
            end
        end
    end
    return nothing
end

# Stability limiters that cap entrainment and detrainment rates below the
# inverse timescales w/dz and 1/dt. Written for the (since removed) diagnostic
# EDMF; currently unused.
limit_entrainment(entr::FT, a, dt) where {FT} = max(
    min(
        entr,
        FT(0.9) * (1 - a) / max(a, eps(FT)) / dt,
        FT(0.9) * 1 / dt,
    ),
    0,
)
limit_entrainment(entr::FT, a, w, dz) where {FT} =
    max(min(entr, FT(0.9) * w / dz), 0)

limit_detrainment(detr::FT, a, dt) where {FT} =
    max(min(detr, FT(0.9) * 1 / dt), 0)
limit_detrainment(detr::FT, a, w, dz, dt) where {FT} =
    limit_detrainment(max(min(detr, FT(0.9) * w / dz), 0), a, dt)

function limit_turb_entrainment(dyn_entr::FT, turb_entr, w, dz) where {FT}
    return max(min((FT(0.9) * w / dz) - dyn_entr, turb_entr), 0)
end

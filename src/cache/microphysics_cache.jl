#####
##### Precomputed quantities for precipitation processes
#####

import CloudMicrophysics.MicrophysicsNonEq as CMNe
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.Microphysics2M as CM2
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.P3Scheme as CMP3

import Thermodynamics as TD
import ClimaCore.Operators as Operators
import ClimaCore.Fields as Fields

const Iₗ = TD.internal_energy_liquid
const Iᵢ = TD.internal_energy_ice

"""
    internal_energy_func(name::MatrixFields.FieldName)

Return the internal-energy function appropriate to the phase of the tracer
`name`: `TD.internal_energy_liquid` for cloud liquid and rain, and
`TD.internal_energy_ice` for cloud ice and snow. Accepts the specific,
density-weighted, and `Y.c`-qualified spellings of each tracer name. Called from
`set_precipitation_velocities!`.
"""
internal_energy_func(
    ::Union{
        MatrixFields.FieldName{(:q_lcl,)},
        MatrixFields.FieldName{(:q_rai,)},
        MatrixFields.FieldName{(:ρq_lcl,)},
        MatrixFields.FieldName{(:ρq_rai,)},
        MatrixFields.FieldName{(:c, :ρq_lcl)},
        MatrixFields.FieldName{(:c, :ρq_rai)},
    },
) = TD.internal_energy_liquid
internal_energy_func(
    ::Union{
        MatrixFields.FieldName{(:q_icl,)},
        MatrixFields.FieldName{(:q_sno,)},
        MatrixFields.FieldName{(:ρq_icl,)},
        MatrixFields.FieldName{(:ρq_sno,)},
        MatrixFields.FieldName{(:c, :ρq_icl)},
        MatrixFields.FieldName{(:c, :ρq_sno)},
    },
) = TD.internal_energy_ice

"""
    Kin(ᶜw_precip, ᶜu_air)

Return a lazy broadcast of the specific kinetic energy of falling cloud
condensate or precipitation, combining the (downward) terminal velocity with
the air velocity.

# Arguments

  - `ᶜw_precip`: Terminal velocity of cloud condensate or precipitation [m/s].
  - `ᶜu_air`: Air velocity [m/s].
"""
@inline function Kin(ᶜw_precip, ᶜu_air)
    return @inline @. lazy(
        norm_sqr(
            Geometry.UVWVector(0, 0, -(ᶜw_precip)) + Geometry.UVWVector(ᶜu_air),
        ) / 2,
    )
end

# TODO - move to Utilities. Make sure it is used consistently
"""
    ϵ_numerics(FT)

Return a generic numerical-zero threshold. Used for variance floors, σ guards,
and density-weighted mass checks, anywhere the exact value does not matter as
long as it is small but safely above underflow.
"""
ϵ_numerics(FT) = cbrt(floatmin(FT))

"""
    fill_column_max!(ᶜw_max, ᶜw)

Fill `ᶜw_max[i]` with the running maximum of `ᶜw` over the levels at and above
cell `i` (`max_{j ≥ i} ᶜw[j]`), using one top-down sweep of
`Operators.column_accumulate!`. At the top this is just `ᶜw[top]`; at the
bottom it is the full column max. Used by the implicit sedimentation
Jacobian (`update_sedimentation_jacobian!`, `update_sgs_advection_jacobian!`)
as a cheap overestimate of the upwind-donor rain velocity that stays nonzero
wherever rain exists anywhere above the current cell — enough to keep the
receiver-cell super-diagonal from collapsing without the cost of a second
sweep to flatten the result to a true scalar column max. Device-portable
(CPU/GPU).
"""
function fill_column_max!(ᶜw_max, ᶜw)
    Operators.column_accumulate!(max, ᶜw_max, ᶜw; reverse = true)
    return nothing
end

"""
    incloud_specific_humidity(q, cf, cf_floor)

In-cloud specific humidity `max(q, 0) / clamp(cf, cf_floor, 1)` [kg/kg] of a
condensate species with mean specific humidity `q` that is confined to the
cloud fraction `cf`. The floor `cf_floor ∈ (0, 1]` bounds the concentration
factor by `1 / cf_floor`; `cf_floor = 1` returns the mean `max(q, 0)`.
"""
@inline incloud_specific_humidity(q, cf, cf_floor) =
    max(zero(q), q) / clamp(cf, cf_floor, one(cf_floor))

"""
    is_cloud_condensate(χ_name)

Whether the tracer `χ_name` is cloud liquid or cloud ice, the species that the
cloud fraction confines.
"""
is_cloud_condensate(::MatrixFields.FieldName) = false
is_cloud_condensate(
    ::Union{MatrixFields.FieldName{(:q_lcl,)}, MatrixFields.FieldName{(:q_icl,)}},
) = true

"""
    sedimentation_reads_cloud_fraction(atmos, params)

Whether `set_precipitation_velocities!` reads the cloud fraction: the 1M scheme
with `sgs_cloud_sedimentation_cf_floor < 1`, which evaluates the cloud liquid
and cloud ice velocities at the in-cloud specific humidity.
`set_explicit_precomputed_quantities!` then sets the velocities after it has
updated the cloud fraction.
"""
sedimentation_reads_cloud_fraction(atmos, params) =
    atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
    CAP.sgs_cloud_sedimentation_cf_floor(params) < 1

"""
    sedimentation_reads_precip_fraction(atmos, params)

Whether `set_precipitation_velocities!` reads the precipitation fraction
`ᶜprecip_frac`: the 1M scheme with rain and snow placed on the precipitation
shaft (`precip_shaft_options`). `set_explicit_precomputed_quantities!` then sets
the velocities after it has updated the precipitation fraction.
"""
sedimentation_reads_precip_fraction(atmos, params) =
    atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
    precip_shaft_options(atmos, params).shaft_placement

"""
    set_precipitation_velocities!(Y, p, microphysics_model, turbconv_model)

Update the grid-mean precipitation terminal velocities and cloud sedimentation
velocities, and the precipitation energy flux they carry.

Dispatches on `microphysics_model` (`NonEquilibriumMicrophysics1M`,
`NonEquilibriumMicrophysics2M`, `NonEquilibriumMicrophysics2MP3`) and, for the
1M and 2M schemes, on `turbconv_model::PrognosticEDMFX`; the default method
zeroes `ᶜwₕhₜ`. Returns `nothing`.

Mutates in `p.precomputed`: the velocity fields available for the scheme (`ᶜwₗ`,
`ᶜwᵢ`, `ᶜwᵣ`, `ᶜwₛ`, plus number-weighted `ᶜwₙₗ`/`ᶜwₙᵣ` for 2M and `ᶜwnᵢ`
for P3 ice) and the precipitation energy flux `ᶜwₕhₜ`, whose surface value
`set_precipitation_surface_fluxes!` uses for the 1M and 2M schemes.

For `PrognosticEDMFX`, the per-subdomain velocities (`ᶜwₗʲs`, `ᶜwᵢʲs`, `ᶜwᵣʲs`,
`ᶜwₛʲs`, ...) are also computed, and the grid-mean velocities are mass-weighted
averages over the subdomains, so that the grid-scale flux equals the sum of the
sub-grid-scale fluxes.

With `sgs_cloud_sedimentation_cf_floor < 1`, the 1M cloud liquid and cloud ice
terminal velocities are evaluated at the in-cloud specific humidity
(`incloud_specific_humidity`): of the grid mean with the cloud fraction
`ᶜcloud_fraction`, or, for `PrognosticEDMFX`, of the environment with its cloud
fraction `ᶜcloud_fraction⁰`. Both are those of the last
`set_covariance_cache_and_cloud_fraction!`. The velocity multiplies the mean
condensate, so the sedimentation flux is the in-cloud flux weighted by the
cloud fraction.

For the 1M scheme under SGS quadrature, the grid-mean and environment rain and
snow velocities are the mass-weighted means over the precipitation shaft of the
microphysics and the rest of the cell (`shaft_weighted_terminal_velocity`,
`precip_shaft_options`), with the precipitation fraction `ᶜprecip_frac` of the
last `set_covariance_cache_and_cloud_fraction!`; the updraft velocities use the
updraft means.
"""
function set_precipitation_velocities!(Y, p, _, _)
    (; ᶜwₕhₜ) = p.precomputed
    @. ᶜwₕhₜ = WVec(0)
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics1M,
    _,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₕhₜ, ᶜT, ᶜu, ᶜcloud_fraction) = p.precomputed
    (; ᶜΦ) = p.core
    ᶜρ = Y.c.ρ
    atmos = p.atmos
    params = p.params
    cf_floor = CAP.sgs_cloud_sedimentation_cf_floor(params)
    use_incloud = sedimentation_reads_cloud_fraction(atmos, params)
    cmc = CAP.microphysics_cloud_params(params)
    cmp = CAP.microphysics_1m_params(params)
    thp = CAP.thermodynamics_params(params)
    eps_FT = eps(eltype(thp))
    # Carried into the terminal-velocity kernels in the type, so the Chen 2022
    # coefficients fold to literals instead of being read from a struct per point.
    # Only the velocity members: `aml` and `activation` are not needed here and
    # a type parameter has to be isbits.
    vcmc, vcmp = let dev = ClimaComms.device(Y.c)
        tv = (; cmc.liquid, cmc.ice, cmc.stokes, cmc.Ch2022)
        _fold(dev, tv), _fold(dev, cmp)
    end

    # scratch for adding energy fluxes over subdomains
    ᶜρwₕhₜ = p.scratch.ᶜtemp_scalar
    @. ᶜρwₕhₜ = 0

    r_cold = cmc.cloud_ice_sed_number_cold_ratio
    T_c = cmc.cloud_ice_sed_number_temp_mid
    ΔT_sed = cmc.cloud_ice_sed_number_temp_width
    terminal_velocity_function(name, ρ, q) = terminal_velocity(
        microphysics_model,
        velocity_mode(atmos, name),
        name,
        params,
        vcmc,
        vcmp,
        ρ,
        q,
    )
    env_tv_function(name, ρ, q, T) = env_terminal_velocity(
        microphysics_model,
        velocity_mode(atmos, name),
        name,
        params,
        vcmc,
        vcmp,
        ρ,
        q,
        T,
        r_cold,
        T_c,
        ΔT_sed,
    )
    (; β_p, a_floor, shaft_placement) = precip_shaft_options(atmos, params)
    shaft_terminal_velocity_function(name, ρ, q, a_p) =
        shaft_weighted_terminal_velocity(
            terminal_velocity_function, name, ρ, q, β_p, a_p, a_floor,
        )

    microphysics_tracers = (
        (@name(q_lcl), @name(ᶜwₗ)),
        (@name(q_icl), @name(ᶜwᵢ)),
        (@name(q_rai), @name(ᶜwᵣ)),
        (@name(q_sno), @name(ᶜwₛ)),
    )
    MatrixFields.unrolled_foreach(microphysics_tracers) do (χ_name, w_name)
        MatrixFields.has_field(Y.c, get_ρχ_name(χ_name)) || return

        e_int_func = internal_energy_func(χ_name)

        ᶜρχ = MatrixFields.get_field(Y.c, get_ρχ_name(χ_name))
        ᶜw = MatrixFields.get_field(p.precomputed, w_name)
        if use_incloud && is_cloud_condensate(χ_name)
            @. ᶜw = env_tv_function(
                χ_name,
                ᶜρ,
                incloud_specific_humidity(ᶜρχ / ᶜρ, ᶜcloud_fraction, cf_floor),
                ᶜT,
            )
        elseif shaft_placement && on_precip_shaft(χ_name)
            (; ᶜprecip_frac) = p.precomputed
            @. ᶜw = shaft_terminal_velocity_function(
                χ_name, ᶜρ, ᶜρχ / ᶜρ, ᶜprecip_frac,
            )
        else
            @. ᶜw = env_tv_function(χ_name, ᶜρ, max(zero(ᶜρ), ᶜρχ / ᶜρ), ᶜT)
        end

        # The energy flux carries the same clamped mass as the sedimentation
        # flux in `implicit_vertical_advection_tendency!`, so a negative cell
        # moves neither water nor energy.
        @. ᶜρwₕhₜ +=
            ᶜw *
            max(zero(ᶜρ), ᶜρχ) *
            (e_int_func(thp, ᶜT) + ᶜΦ + $(Kin(ᶜw, ᶜu)))
    end

    # compute their contribution to the precipitation energy flux
    @. ᶜwₕhₜ = WVec(ᶜρwₕhₜ) / ᶜρ
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics1M,
    turbconv_model::PrognosticEDMFX,
)
    (; ᶜΦ) = p.core
    (; ᶜp) = p.precomputed
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₕhₜ) = p.precomputed
    (; ᶜwₗʲs, ᶜwᵢʲs, ᶜwᵣʲs, ᶜwₛʲs, ᶜTʲs, ᶜρʲs, ᶜuʲs) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶜcloud_fraction⁰) = p.precomputed
    # `velocity_mode` reads the terminal velocity modes from the water model, so
    # the loop does not capture the whole `p.atmos`, which is not a bits type.
    water = p.atmos.water
    params = p.params
    cf_floor = CAP.sgs_cloud_sedimentation_cf_floor(params)
    use_incloud = sedimentation_reads_cloud_fraction(p.atmos, params)

    cmc = CAP.microphysics_cloud_params(params)
    cmp = CAP.microphysics_1m_params(params)
    thp = CAP.thermodynamics_params(params)
    eps_FT = eps(eltype(thp))
    # Carried into the terminal-velocity kernels in the type, so the Chen 2022
    # coefficients fold to literals instead of being read from a struct per point.
    # Only the velocity members: `aml` and `activation` are not needed here and
    # a type parameter has to be isbits.
    vcmc, vcmp = let dev = ClimaComms.device(Y.c)
        tv = (; cmc.liquid, cmc.ice, cmc.stokes, cmc.Ch2022)
        _fold(dev, tv), _fold(dev, cmp)
    end
    draft_indices = StaticOneTo(n_mass_flux_subdomains(turbconv_model))

    r_cold = cmc.cloud_ice_sed_number_cold_ratio
    T_c = cmc.cloud_ice_sed_number_temp_mid
    ΔT_sed = cmc.cloud_ice_sed_number_temp_width
    terminal_velocity_function(name, ρ, q) = terminal_velocity(
        microphysics_model,
        velocity_mode(water, name),
        name,
        params,
        vcmc,
        vcmp,
        ρ,
        q,
    )
    # Environment-only wrapper (convective updraft `ᶜwʲ` stays on the unmodified
    # `terminal_velocity_function` for consistency with updraft `N_i`).
    env_tv_function(name, ρ, q, T) = env_terminal_velocity(
        microphysics_model,
        velocity_mode(water, name),
        name,
        params,
        vcmc,
        vcmp,
        ρ,
        q,
        T,
        r_cold,
        T_c,
        ΔT_sed,
    )
    (; β_p, a_floor, shaft_placement) =
        precip_shaft_options(p.atmos, params)
    shaft_terminal_velocity_function(name, ρ, q, a_p) =
        shaft_weighted_terminal_velocity(
            terminal_velocity_function, name, ρ, q, β_p, a_p, a_floor,
        )
    # The column loop needs a field in the slot of `ᶜprecip_frac` even when
    # the shaft placement is off; `ᶜp` has the same type and is unread then.
    ᶜa_p = shaft_placement ? p.precomputed.ᶜprecip_frac : ᶜp

    # Fuse the column loop across all 4 species and the final WVec outputs so
    # `ᶜρ⁰`, `ᶜρa⁰`, and `ᶜρwₕhₜ` stay in registers across species.
    # TODO: use Y.c.ρq instead of ᶜρχ for computing gs velocities by averaging
    # velocities over subdomains once negative subdomain mass issues are
    # resolved
    species_names = (
        (@name(q_lcl), @name(ρq_lcl)),
        (@name(q_icl), @name(ρq_icl)),
        (@name(q_rai), @name(ρq_rai)),
        (@name(q_sno), @name(ρq_sno)),
    )
    DataLayouts.foreach_column(
        ((ᶜwₗ, ᶜwₗʲs), (ᶜwᵢ, ᶜwᵢʲs), (ᶜwᵣ, ᶜwᵣʲs), (ᶜwₛ, ᶜwₛʲs)), ᶜwₕhₜ,
        Y.c, ᶜΦ, ᶜTʲs, ᶜρʲs, ᶜuʲs, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰,
        ᶜcloud_fraction⁰, ᶜa_p,
    ) do ᶜw_pairs, ᶜwₕhₜ,
    Yc, ᶜΦ, ᶜTʲs, ᶜρʲs, ᶜuʲs, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰,
    ᶜcloud_fraction⁰, ᶜa_p
        ᶜρ⁰ = @. max(
            eps_FT,
            TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
        )
        ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
        ᶜρa⁰_pos = @. max(zero(Yc.ρ), ᶜρa⁰)
        ᶜρwₕhₜ = @. zero(Yc.ρ)
        # Velocities in UVW components, converted once for all species
        ᶜuvw⁰ = @. Geometry.UVWVector(ᶜu⁰)
        ᶜuvwʲs = unrolled_map(
            @inline(j -> (@. Geometry.UVWVector(ᶜuʲs.:($$j)))),
            draft_indices,
        )

        MatrixFields.unrolled_foreach(
            map(tuple, species_names, ᶜw_pairs),
        ) do ((χ_name, ρχ_name), (ᶜw, ᶜwʲs))
            @inline
            e_int_func = internal_energy_func(χ_name)
            ᶜρχ_gs = MatrixFields.get_field(Yc, ρχ_name)
            ᶜχ⁰ = @. specific_env_value(
                χ_name, ᶜρχ_gs, Yc.ρ, Yc.sgsʲs, ᶜρa⁰, turbconv_model,
            )

            ᶜρa⁰χ⁰ = @. ᶜρa⁰_pos * max(zero(Yc.ρ), ᶜχ⁰)
            ᶜρχ = @. ᶜρa⁰χ⁰
            if use_incloud && is_cloud_condensate(χ_name)
                @. ᶜw =
                    ᶜρa⁰χ⁰ * env_tv_function(
                        χ_name,
                        ᶜρ⁰,
                        incloud_specific_humidity(ᶜχ⁰, ᶜcloud_fraction⁰, cf_floor),
                        ᶜT⁰,
                    )
            elseif shaft_placement && on_precip_shaft(χ_name)
                @. ᶜw =
                    ᶜρa⁰χ⁰ *
                    shaft_terminal_velocity_function(χ_name, ᶜρ⁰, ᶜχ⁰, ᶜa_p)
            else
                @. ᶜw =
                    ᶜρa⁰χ⁰ *
                    env_tv_function(χ_name, ᶜρ⁰, max(zero(Yc.ρ), ᶜχ⁰), ᶜT⁰)
            end
            ᶜimplied_env_mass_flux = @. zero(Yc.ρ)

            for j in draft_indices
                ᶜsgsʲ = Yc.sgsʲs.:($j)
                ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                ᶜwʲ = ᶜwʲs.:($j)
                ᶜρʲ = ᶜρʲs.:($j)
                ᶜTʲ = ᶜTʲs.:($j)
                ᶜuʲ = ᶜuvwʲs[j]

                ᶜρaʲχʲ = @. max(zero(Yc.ρ), ᶜsgsʲ.ρa) * max(zero(Yc.ρ), ᶜχʲ)
                @. ᶜρχ += ᶜρaʲχʲ
                @. ᶜwʲ = terminal_velocity_function(χ_name, ᶜρʲ, max(zero(Yc.ρ), ᶜχʲ))
                @. ᶜw += ᶜρaʲχʲ * ᶜwʲ
                @. ᶜimplied_env_mass_flux -= ᶜρaʲχʲ * ᶜwʲ
                @. ᶜρwₕhₜ +=
                    ᶜρaʲχʲ * ᶜwʲ *
                    (e_int_func(thp, ᶜTʲ) + ᶜΦ + $(Kin(ᶜwʲ, ᶜuʲ)))
            end

            @. ᶜw = gs_terminal_velocity(
                microphysics_model,
                velocity_mode(water, χ_name),
                χ_name,
                params,
                ᶜw,
                ᶜρχ,
            )
            # Clamping `ᶜimplied_env_mass_flux ≥ 0` departs from
            # `env + Σ updrafts = total` where the updraft sedimentation flux
            # exceeds the grid-mean flux, keeping the environment sedimentation
            # flux downward.
            @. ᶜimplied_env_mass_flux =
                max(zero(Yc.ρ), ᶜimplied_env_mass_flux + max(zero(Yc.ρ), ᶜρχ_gs) * ᶜw)
            @. ᶜρwₕhₜ +=
                ᶜimplied_env_mass_flux *
                (e_int_func(thp, ᶜT⁰) + ᶜΦ + $(Kin(ᶜw, ᶜuvw⁰)))
            return nothing
        end

        @. ᶜwₕhₜ = WVec(ᶜρwₕhₜ) / Yc.ρ
    end
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics2M,
    _,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₙₗ, ᶜwₙᵣ, ᶜwₕhₜ, ᶜT, ᶜu) = p.precomputed
    (; ᶜΦ) = p.core

    cmc = CAP.microphysics_cloud_params(p.params)
    cm1p = CAP.microphysics_1m_params(p.params)
    cm2p = CAP.microphysics_2m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)

    # compute the precipitation terminal velocity [m/s]
    # TODO sedimentation of snow is based on the 1M scheme
    @. ᶜwₙᵣ = getindex(
        CM2.rain_terminal_velocity(
            cm2p.warm_rain.seifert_beheng,
            cmc.Ch2022.rain,
            max(zero(Y.c.ρ), specific(Y.c.ρq_rai, Y.c.ρ)),
            Y.c.ρ,
            max(zero(Y.c.ρ), Y.c.ρn_rai),
        ),
        1,
    )
    @. ᶜwᵣ = getindex(
        CM2.rain_terminal_velocity(
            cm2p.warm_rain.seifert_beheng,
            cmc.Ch2022.rain,
            max(zero(Y.c.ρ), specific(Y.c.ρq_rai, Y.c.ρ)),
            Y.c.ρ,
            max(zero(Y.c.ρ), Y.c.ρn_rai),
        ),
        2,
    )
    @. ᶜwₛ = CM1.terminal_velocity(
        cm1p.precip.snow,
        cm1p.terminal_velocity.snow,
        Y.c.ρ,
        max(zero(Y.c.ρ), specific(Y.c.ρq_sno, Y.c.ρ)),
    )
    # compute sedimentation velocity for cloud condensate [m/s]
    # TODO sedimentation of ice is based on the 1M scheme
    @. ᶜwₙₗ = getindex(
        CM2.cloud_terminal_velocity(
            cm2p.warm_rain.seifert_beheng.pdf_c,
            cmc.stokes,
            max(zero(Y.c.ρ), specific(Y.c.ρq_lcl, Y.c.ρ)),
            Y.c.ρ,
            max(zero(Y.c.ρ), Y.c.ρn_lcl),
        ),
        1,
    )
    @. ᶜwₗ = getindex(
        CM2.cloud_terminal_velocity(
            cm2p.warm_rain.seifert_beheng.pdf_c,
            cmc.stokes,
            max(zero(Y.c.ρ), specific(Y.c.ρq_lcl, Y.c.ρ)),
            Y.c.ρ,
            max(zero(Y.c.ρ), Y.c.ρn_lcl),
        ),
        2,
    )
    @. ᶜwᵢ = CMNe.terminal_velocity(
        cmc.ice,
        cmc.Ch2022.small_ice,
        Y.c.ρ,
        max(zero(Y.c.ρ), specific(Y.c.ρq_icl, Y.c.ρ)),
    )

    # The energy flux carries the same clamped mass as the sedimentation flux in
    # `implicit_vertical_advection_tendency!`, so a negative cell moves neither
    # water nor energy.
    @. ᶜwₕhₜ =
        WVec(
            ᶜwₗ * max(zero(Y.c.ρ), Y.c.ρq_lcl) * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₗ, ᶜu))) +
            ᶜwᵢ * max(zero(Y.c.ρ), Y.c.ρq_icl) * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ, ᶜu))) +
            ᶜwᵣ * max(zero(Y.c.ρ), Y.c.ρq_rai) * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵣ, ᶜu))) +
            ᶜwₛ * max(zero(Y.c.ρ), Y.c.ρq_sno) * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₛ, ᶜu))),
        ) / Y.c.ρ
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics2M,
    turbconv_model::PrognosticEDMFX,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₙₗ, ᶜwₙᵣ, ᶜwₕhₜ) = p.precomputed
    (; ᶜΦ) = p.core
    (; ᶜwₗʲs, ᶜwᵢʲs, ᶜwᵣʲs, ᶜwₛʲs, ᶜwₙₗʲs, ᶜwₙᵣʲs) = p.precomputed
    (; ᶜp, ᶜTʲs, ᶜρʲs, ᶜuʲs, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰) =
        p.precomputed
    cmc = CAP.microphysics_cloud_params(p.params)
    cm1p = CAP.microphysics_1m_params(p.params)
    cm2p = CAP.microphysics_2m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)
    FT = eltype(p.params)
    zero_FT = FT(0)

    eps_FT = eps(FT)
    ᶜρ⁰ = @. lazy(
        max(
            eps_FT,
            TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
        ),
    )
    ᶜρa⁰ = @. lazy(ρa⁰(Y.c.ρ, Y.c.sgsʲs, turbconv_model))

    # scratch for adding energy fluxes over subdomains
    ᶜρwₕhₜ = p.scratch.ᶜtemp_scalar_3

    # Compute grid-scale sedimentation velocity based on subdomain velocities
    # assuming grid-scale flux is equal to the  sum of sub-grid-scale fluxes,
    # with the positive masses of the subdomains summed in `ᶜρχ`.
    # TODO use Y.c.ρq instead of ᶜρχ for computing gs velocities by averaging velocities
    # over subdomains once negative subdomain mass issues are resolved

    ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), Y, p)
    ᶜn_lcl⁰ = ᶜspecific_env_value(@name(n_lcl), Y, p)
    ###
    ### Cloud liquid (number)
    ###
    DataLayouts.foreach_column(
        Y.c,
        ᶜq_lcl⁰,
        ᶜρ⁰,
        ᶜn_lcl⁰,
        ᶜwₙₗ,
        ᶜρa⁰,
        ᶜwₙₗʲs,
        ᶜρʲs,
    ) do Yc, ᶜq_lcl⁰, ᶜρ⁰, ᶜn_lcl⁰, ᶜwₙₗ, ᶜρa⁰, ᶜwₙₗʲs, ᶜρʲs
        ᶜw⁰ = @. getindex(
            CM2.cloud_terminal_velocity(
                cm2p.warm_rain.seifert_beheng.pdf_c,
                cmc.stokes,
                max(zero(Yc.ρ), ᶜq_lcl⁰),
                ᶜρ⁰,
                max(zero(Yc.ρ), ᶜρ⁰ * ᶜn_lcl⁰),
            ),
            1,
        )
        @. ᶜwₙₗ = ᶜρa⁰ * ᶜn_lcl⁰ * ᶜw⁰
        ᶜρχ = @. max(zero(Yc.ρ), ᶜρa⁰ * ᶜn_lcl⁰)
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. ᶜwₙₗʲs.:($$j) = getindex(
                CM2.cloud_terminal_velocity(
                    cm2p.warm_rain.seifert_beheng.pdf_c,
                    cmc.stokes,
                    max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_lcl),
                    ᶜρʲs.:($$j),
                    max(zero(Yc.ρ), ᶜρʲs.:($$j) * Yc.sgsʲs.:($$j).n_lcl),
                ),
                1,
            )
            @. ᶜwₙₗ += Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).n_lcl * ᶜwₙₗʲs.:($$j)
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).n_lcl)
        end
        @. ᶜwₙₗ = ifelse(ᶜρχ > zero_FT, ᶜwₙₗ / ᶜρχ, zero_FT)
    end

    ###
    ### Cloud liquid (mass)
    ###
    DataLayouts.foreach_column(
        Y.c,
        ᶜq_lcl⁰,
        ᶜρ⁰,
        ᶜn_lcl⁰,
        ᶜwₗ,
        ᶜρa⁰,
        ᶜwₗʲs,
        ᶜρʲs,
        ᶜρwₕhₜ,
        ᶜT⁰,
        ᶜΦ,
        ᶜu⁰,
    ) do Yc, ᶜq_lcl⁰, ᶜρ⁰, ᶜn_lcl⁰, ᶜwₗ, ᶜρa⁰, ᶜwₗʲs, ᶜρʲs, ᶜρwₕhₜ, ᶜT⁰, ᶜΦ, ᶜu⁰
        ᶜw⁰ = @. getindex(
            CM2.cloud_terminal_velocity(
                cm2p.warm_rain.seifert_beheng.pdf_c,
                cmc.stokes,
                max(zero(Yc.ρ), ᶜq_lcl⁰),
                ᶜρ⁰,
                max(zero(Yc.ρ), ᶜρ⁰ * ᶜn_lcl⁰),
            ),
            2,
        )
        @. ᶜwₗ = ᶜρa⁰ * ᶜq_lcl⁰ * ᶜw⁰
        ᶜρχ = @. max(zero(Yc.ρ), ᶜρa⁰ * ᶜq_lcl⁰)
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. ᶜwₗʲs.:($$j) = getindex(
                CM2.cloud_terminal_velocity(
                    cm2p.warm_rain.seifert_beheng.pdf_c,
                    cmc.stokes,
                    max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_lcl),
                    ᶜρʲs.:($$j),
                    max(zero(Yc.ρ), ᶜρʲs.:($$j) * Yc.sgsʲs.:($$j).n_lcl),
                ),
                2,
            )
            @. ᶜwₗ += Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_lcl * ᶜwₗʲs.:($$j)
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_lcl)
        end
        @. ᶜwₗ = ifelse(ᶜρχ > zero_FT, ᶜwₗ / ᶜρχ, zero_FT)
        # contribution of env cloud liquid advection to htot advection
        @. ᶜρwₕhₜ =
            (
                Yc.ρq_lcl * ᶜwₗ -
                Yc.sgsʲs.:(1).ρa * Yc.sgsʲs.:(1).q_lcl * ᶜwₗʲs.:(1)
            ) * (Iₗ(thp, ᶜT⁰) + ᶜΦ + $(Kin(ᶜwₗ, ᶜu⁰)))
    end

    ###
    ### Cloud ice
    ###
    ᶜq_icl⁰ = ᶜspecific_env_value(@name(q_icl), Y, p)
    # TODO sedimentation of ice is based on the 1M scheme
    DataLayouts.foreach_column(
        Y.c,
        ᶜρ⁰,
        ᶜq_icl⁰,
        ᶜwᵢ,
        ᶜρa⁰,
        ᶜwᵢʲs,
        ᶜρʲs,
        ᶜρwₕhₜ,
        ᶜT⁰,
        ᶜΦ,
        ᶜu⁰,
    ) do Yc, ᶜρ⁰, ᶜq_icl⁰, ᶜwᵢ, ᶜρa⁰, ᶜwᵢʲs, ᶜρʲs, ᶜρwₕhₜ, ᶜT⁰, ᶜΦ, ᶜu⁰
        ᶜw⁰ = @. CMNe.terminal_velocity(
            cmc.ice,
            cmc.Ch2022.small_ice,
            ᶜρ⁰,
            max(zero(Yc.ρ), ᶜq_icl⁰),
        )
        @. ᶜwᵢ = ᶜρa⁰ * ᶜq_icl⁰ * ᶜw⁰
        ᶜρχ = @. max(zero(Yc.ρ), ᶜρa⁰ * ᶜq_icl⁰)
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. ᶜwᵢʲs.:($$j) = CMNe.terminal_velocity(
                cmc.ice,
                cmc.Ch2022.small_ice,
                ᶜρʲs.:($$j),
                max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_icl),
            )
            @. ᶜwᵢ += Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_icl * ᶜwᵢʲs.:($$j)
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_icl)
        end
        @. ᶜwᵢ = ifelse(ᶜρχ > zero_FT, ᶜwᵢ / ᶜρχ, zero_FT)
        # contribution of env cloud ice advection to htot advection
        @. ᶜρwₕhₜ +=
            (
                Yc.ρq_icl * ᶜwᵢ -
                Yc.sgsʲs.:(1).ρa * Yc.sgsʲs.:(1).q_icl * ᶜwᵢʲs.:(1)
            ) * (Iᵢ(thp, ᶜT⁰) + ᶜΦ + $(Kin(ᶜwᵢ, ᶜu⁰)))
    end

    ###
    ### Rain (number)
    ###
    ᶜq_rai⁰ = ᶜspecific_env_value(@name(q_rai), Y, p)
    ᶜn_rai⁰ = ᶜspecific_env_value(@name(n_rai), Y, p)
    DataLayouts.foreach_column(
        Y.c,
        ᶜq_rai⁰,
        ᶜρ⁰,
        ᶜn_rai⁰,
        ᶜwₙᵣ,
        ᶜρa⁰,
        ᶜwₙᵣʲs,
        ᶜρʲs,
    ) do Yc, ᶜq_rai⁰, ᶜρ⁰, ᶜn_rai⁰, ᶜwₙᵣ, ᶜρa⁰, ᶜwₙᵣʲs, ᶜρʲs
        ᶜw⁰ = @. getindex(
            CM2.rain_terminal_velocity(
                cm2p.warm_rain.seifert_beheng,
                cmc.Ch2022.rain,
                max(zero(Yc.ρ), ᶜq_rai⁰),
                ᶜρ⁰,
                max(zero(Yc.ρ), ᶜρ⁰ * ᶜn_rai⁰),
            ),
            1,
        )
        @. ᶜwₙᵣ = ᶜρa⁰ * ᶜn_rai⁰ * ᶜw⁰
        ᶜρχ = @. max(zero(Yc.ρ), ᶜρa⁰ * ᶜn_rai⁰)
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. ᶜwₙᵣʲs.:($$j) = getindex(
                CM2.rain_terminal_velocity(
                    cm2p.warm_rain.seifert_beheng,
                    cmc.Ch2022.rain,
                    max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_rai),
                    ᶜρʲs.:($$j),
                    max(zero(Yc.ρ), ᶜρʲs.:($$j) * Yc.sgsʲs.:($$j).n_rai),
                ),
                1,
            )
            @. ᶜwₙᵣ += Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).n_rai * ᶜwₙᵣʲs.:($$j)
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).n_rai)
        end
        @. ᶜwₙᵣ = ifelse(ᶜρχ > zero_FT, ᶜwₙᵣ / ᶜρχ, zero_FT)
    end

    ###
    ### Rain (mass)
    ###
    DataLayouts.foreach_column(
        Y.c,
        ᶜq_rai⁰,
        ᶜρ⁰,
        ᶜn_rai⁰,
        ᶜwᵣ,
        ᶜρa⁰,
        ᶜwᵣʲs,
        ᶜρʲs,
        ᶜρwₕhₜ,
        ᶜT⁰,
        ᶜΦ,
        ᶜu⁰,
    ) do Yc, ᶜq_rai⁰, ᶜρ⁰, ᶜn_rai⁰, ᶜwᵣ, ᶜρa⁰, ᶜwᵣʲs, ᶜρʲs, ᶜρwₕhₜ, ᶜT⁰, ᶜΦ, ᶜu⁰
        ᶜw⁰ = @. getindex(
            CM2.rain_terminal_velocity(
                cm2p.warm_rain.seifert_beheng,
                cmc.Ch2022.rain,
                max(zero(Yc.ρ), ᶜq_rai⁰),
                ᶜρ⁰,
                max(zero(Yc.ρ), ᶜρ⁰ * ᶜn_rai⁰),
            ),
            2,
        )
        @. ᶜwᵣ = ᶜρa⁰ * ᶜq_rai⁰ * ᶜw⁰
        ᶜρχ = @. max(zero(Yc.ρ), ᶜρa⁰ * ᶜq_rai⁰)
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. ᶜwᵣʲs.:($$j) = getindex(
                CM2.rain_terminal_velocity(
                    cm2p.warm_rain.seifert_beheng,
                    cmc.Ch2022.rain,
                    max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_rai),
                    ᶜρʲs.:($$j),
                    max(zero(Yc.ρ), ᶜρʲs.:($$j) * Yc.sgsʲs.:($$j).n_rai),
                ),
                2,
            )
            @. ᶜwᵣ += Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_rai * ᶜwᵣʲs.:($$j)
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_rai)
        end
        @. ᶜwᵣ = ifelse(ᶜρχ > zero_FT, ᶜwᵣ / ᶜρχ, zero_FT)
        # contribution of env rain advection to qtot advection
        @. ᶜρwₕhₜ +=
            (
                Yc.ρq_rai * ᶜwᵣ -
                Yc.sgsʲs.:(1).ρa * Yc.sgsʲs.:(1).q_rai * ᶜwᵣʲs.:(1)
            ) * (Iₗ(thp, ᶜT⁰) + ᶜΦ + $(Kin(ᶜwᵣ, ᶜu⁰)))
    end

    ###
    ### Snow
    ####
    ᶜq_sno⁰ = ᶜspecific_env_value(@name(q_sno), Y, p)
    # TODO sedimentation of snow is based on the 1M scheme
    DataLayouts.foreach_column(
        Y.c,
        ᶜρ⁰,
        ᶜq_sno⁰,
        ᶜwₛ,
        ᶜρa⁰,
        ᶜwₛʲs,
        ᶜρʲs,
        ᶜρwₕhₜ,
        ᶜT⁰,
        ᶜΦ,
        ᶜu⁰,
    ) do Yc, ᶜρ⁰, ᶜq_sno⁰, ᶜwₛ, ᶜρa⁰, ᶜwₛʲs, ᶜρʲs, ᶜρwₕhₜ, ᶜT⁰, ᶜΦ, ᶜu⁰
        ᶜw⁰ = @. CM1.terminal_velocity(
            cm1p.precip.snow,
            cm1p.terminal_velocity.snow,
            ᶜρ⁰,
            max(zero(Yc.ρ), ᶜq_sno⁰),
        )
        @. ᶜwₛ = ᶜρa⁰ * ᶜq_sno⁰ * ᶜw⁰
        ᶜρχ = @. max(zero(Yc.ρ), ᶜρa⁰ * ᶜq_sno⁰)
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. ᶜwₛʲs.:($$j) = CM1.terminal_velocity(
                cm1p.precip.snow,
                cm1p.terminal_velocity.snow,
                ᶜρʲs.:($$j),
                max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_sno),
            )
            @. ᶜwₛ += Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_sno * ᶜwₛʲs.:($$j)
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_sno)
        end
        @. ᶜwₛ = ifelse(ᶜρχ > zero_FT, ᶜwₛ / ᶜρχ, zero_FT)
        # contribution of env snow advection to htot advection
        @. ᶜρwₕhₜ +=
            (
                Yc.ρq_sno * ᶜwₛ -
                Yc.sgsʲs.:(1).ρa * Yc.sgsʲs.:(1).q_sno * ᶜwₛʲs.:(1)
            ) * (Iᵢ(thp, ᶜT⁰) + ᶜΦ + $(Kin(ᶜwₛ, ᶜu⁰)))
    end

    # Add contributions to energy and total water advection
    DataLayouts.foreach_point(
        Y.c,
        ᶜρwₕhₜ,
        ᶜwₗʲs,
        ᶜTʲs,
        ᶜΦ,
        ᶜuʲs,
        ᶜwᵢʲs,
        ᶜwᵣʲs,
        ᶜwₛʲs,
    ) do Yc, ᶜρwₕhₜ, ᶜwₗʲs, ᶜTʲs, ᶜΦ, ᶜuʲs, ᶜwᵢʲs, ᶜwᵣʲs, ᶜwₛʲs
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. ᶜρwₕhₜ +=
                Yc.sgsʲs.:($$j).ρa * (
                    ᶜwₗʲs.:($$j) *
                    Yc.sgsʲs.:($$j).q_lcl *
                    (Iₗ(thp, ᶜTʲs.:($$j)) + ᶜΦ + $(Kin(ᶜwₗʲs.:($j), ᶜuʲs.:($j)))) +
                    ᶜwᵢʲs.:($$j) *
                    Yc.sgsʲs.:($$j).q_icl *
                    (Iᵢ(thp, ᶜTʲs.:($$j)) + ᶜΦ + $(Kin(ᶜwᵢʲs.:($j), ᶜuʲs.:($j)))) +
                    ᶜwᵣʲs.:($$j) *
                    Yc.sgsʲs.:($$j).q_rai *
                    (Iₗ(thp, ᶜTʲs.:($$j)) + ᶜΦ + $(Kin(ᶜwᵣʲs.:($j), ᶜuʲs.:($j)))) +
                    ᶜwₛʲs.:($$j) *
                    Yc.sgsʲs.:($$j).q_sno *
                    (Iᵢ(thp, ᶜTʲs.:($$j)) + ᶜΦ + $(Kin(ᶜwₛʲs.:($j), ᶜuʲs.:($j))))
                )
        end
    end
    @. ᶜwₕhₜ = WVec(ᶜρwₕhₜ) / Y.c.ρ

    return nothing
end
function set_precipitation_velocities!(
    Y, p, ::NonEquilibriumMicrophysics2MP3, _,
)
    ## liquid quantities (2M warm rain)
    (; ᶜwₗ, ᶜwᵣ, ᶜwnₗ, ᶜwnᵣ, ᶜwₕhₜ, ᶜT, ᶜu) = p.precomputed
    (; ᶜΦ) = p.core

    (; ρ, ρq_lcl, ρn_lcl, ρq_rai, ρn_rai) = Y.c
    params_2mp3 = CAP.microphysics_2mp3_params(p.params)
    thp = CAP.thermodynamics_params(p.params)
    cmc = CAP.microphysics_cloud_params(p.params)

    # Access 2M warm rain params from unified container
    sb = params_2mp3.warm_rain.seifert_beheng
    rtv = cmc.Ch2022.rain  # Rain terminal velocity from cloud_params

    # Number- and mass weighted rain terminal velocity [m/s]
    ᶜrai_w_terms = @. lazy(
        CM2.rain_terminal_velocity(
            sb, rtv,
            max(zero(ρ), specific(ρq_rai, ρ)),
            ρ, max(zero(ρ), ρn_rai),
        ),
    )
    @. ᶜwnᵣ = getindex(ᶜrai_w_terms, 1)
    @. ᶜwᵣ = getindex(ᶜrai_w_terms, 2)
    # Number- and mass weighted cloud liquid terminal velocity [m/s]
    ᶜliq_w_terms = @. lazy(
        CM2.cloud_terminal_velocity(
            sb.pdf_c, cmc.stokes,
            max(zero(ρ), specific(ρq_lcl, ρ)),
            ρ, max(zero(ρ), ρn_lcl),
        ),
    )
    @. ᶜwnₗ = getindex(ᶜliq_w_terms, 1)
    @. ᶜwₗ = getindex(ᶜliq_w_terms, 2)

    ## Ice quantities
    (; ρq_icl, ρn_ice, ρq_rim, ρb_rim) = Y.c
    (; ᶜwᵢ) = p.precomputed

    # P3 ice params from unified container
    p3_ice = params_2mp3.ice

    # Number- and mass weighted ice terminal velocity [m/s]
    # Calculate terminal velocities
    (; ᶜwnᵢ) = p.precomputed
    ᶜstate_p3 = @. lazy(
        CMP3.P3State(p3_ice.scheme, p3_ice.integration,
            ρq_icl, ρn_ice, ρq_rim, ρb_rim,
        ),
    )
    ᶜw_ice = @. lazy(
        CMP3.ice_terminal_velocities(p3_ice.terminal_velocity, ᶜstate_p3, ρ),
    )
    @. ᶜwnᵢ = getindex(ᶜw_ice, 1)
    @. ᶜwᵢ = getindex(ᶜw_ice, 2)

    # compute their contribution to the precipitation energy flux
    @. ᶜwₕhₜ =
        WVec(
            ᶜwₗ * ρq_lcl * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₗ, ᶜu))) +
            ᶜwᵢ * ρq_icl * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ, ᶜu))) +
            ᶜwᵣ * ρq_rai * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵣ, ᶜu))),
        ) / ρ
    return nothing
end

"""
    update_implicit_microphysics_cache!(Y, p, microphysics_model, turbconv_model)

Refresh the microphysics precomputed quantities that depend on the current Newton
iterate `Y`. Called from `set_implicit_precomputed_quantities_core!` at every
Newton iteration of the implicit solve. Returns `nothing`.

The bulk microphysics tendency is frozen after `set_microphysics_tendency_cache!`;
only density-weighted source terms, sedimentation velocities, and surface fluxes
are refreshed here. The 1M implicit tendency `ᶜmp_tendency_implicit*` is refreshed
separately by `set_implicit_precomputed_quantities!` (Newton inner loop) and by
`set_precomputed_quantities!` after the covariance pass (step cache), gated on
`has_implicit_1m_microphysics`.

Dispatch on `microphysics_model` and `turbconv_model`:

  - `EquilibriumMicrophysics0M`: rewrites `ᶜρ_dq_tot_dt = ρ * ᶜmp_tendency.dq_tot_dt`
    and `ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency.e_tot_hlpr`, then updates the
    surface fluxes.
    The below-cloud evaporation `ᶜprecip_evap` is not refreshed; the surface
    fluxes include its frozen value, rescaled per column (see
    `set_precipitation_surface_fluxes!`).
  - `EquilibriumMicrophysics0M` with `PrognosticEDMFX`: re-aggregates the frozen
    per-subdomain specific tendencies `ᶜmp_tendency⁰` and `ᶜmp_tendencyʲs` with the
    current `ρa⁰` and `Y.c.sgsʲs.:(j).ρa`, then updates the surface fluxes.
  - `NonEquilibriumMicrophysics` (1M, 2M, 2M+P3): refreshes the sedimentation
    velocities with `set_precipitation_velocities!` (when they depend on the state;
    see `state_dependent_precipitation_velocities`) and calls
    `set_precipitation_surface_fluxes!`. Density
    weighting of the specific tendencies is applied at tendency-evaluation time
    in `tendency.jl`.
  - Default: no-op (microphysics not active).
"""
update_implicit_microphysics_cache!(Y, p, _, _) = nothing

function update_implicit_microphysics_cache!(
    Y, p, mm::EquilibriumMicrophysics0M, _,
)
    (; ᶜmp_tendency, ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed
    @. ᶜρ_dq_tot_dt = Y.c.ρ * ᶜmp_tendency.dq_tot_dt
    @. ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency.e_tot_hlpr

    set_precipitation_surface_fluxes!(Y, p, mm)
    return nothing
end

function update_implicit_microphysics_cache!(
    Y, p, mm::EquilibriumMicrophysics0M, tm::PrognosticEDMFX,
)
    (; ᶜmp_tendencyʲs, ᶜmp_tendency⁰) = p.precomputed
    (; ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed

    DataLayouts.foreach_point(
        Y.c, ᶜmp_tendency⁰, ᶜmp_tendencyʲs, ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt,
    ) do Yc, ᶜmp_tendency⁰, ᶜmp_tendencyʲs, ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt
        @. ᶜρ_dq_tot_dt = ᶜmp_tendency⁰.dq_tot_dt * ρa⁰(Yc.ρ, Yc.sgsʲs, tm)
        @. ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency⁰.e_tot_hlpr
        for j in 1:n_mass_flux_subdomains(tm)
            ρdq_tot_dtʲ =
                @inline @. lazy(Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_tot_dt)
            @. ᶜρ_dq_tot_dt += ρdq_tot_dtʲ
            @. ᶜρ_de_tot_dt += ρdq_tot_dtʲ * ᶜmp_tendencyʲs.:($$j).e_tot_hlpr
        end
    end
    set_precipitation_surface_fluxes!(Y, p, mm)
    return nothing
end

function update_implicit_microphysics_cache!(
    Y,
    p,
    mm::NonEquilibriumMicrophysics,
    tm,
)
    # Recompute the sedimentation velocities from the current implicit-solver state.
    # This is expecially important for PrognosticEDMFX `ᶜwᵣʲs`.
    # Leaving updraft velocities at their explicit-stage values treats the
    # nonlinear part of the sedimentation flux explicitly.
    # No number of Newton iterations can correct a field that nothing updates.
    state_dependent_precipitation_velocities(p.atmos) &&
        set_precipitation_velocities!(Y, p, mm, tm)
    set_precipitation_surface_fluxes!(Y, p, mm)
    return nothing
end

"""
    state_dependent_precipitation_velocities(atmos)

Whether the sedimentation velocities of the microphysics model depend on the state,
so that `update_implicit_microphysics_cache!` refreshes them at every Newton iterate
and `set_explicit_precomputed_quantities!`, which follows it at the same state, does
not set them again unless they read the cloud fraction or the precipitation
fraction it updates (`sedimentation_reads_cloud_fraction`,
`sedimentation_reads_precip_fraction`). This holds for the non-equilibrium schemes,
except for the 1M scheme with a `FixedTerminalVelocity` for every species.
"""
state_dependent_precipitation_velocities(atmos) =
    state_dependent_precipitation_velocities(atmos.microphysics_model, atmos)

state_dependent_precipitation_velocities(_, atmos) = false
state_dependent_precipitation_velocities(::NonEquilibriumMicrophysics, atmos) = true
state_dependent_precipitation_velocities(::NonEquilibriumMicrophysics1M, atmos) =
    !all(
        mode -> mode isa FixedTerminalVelocity,
        (
            atmos.terminal_velocity_liquid,
            atmos.terminal_velocity_ice,
            atmos.terminal_velocity_rain,
            atmos.terminal_velocity_snow,
        ),
    )

"""
    has_implicit_1m_microphysics(p)

Whether the implicit 1M tendency is active: 1M microphysics with at least one
of `cloud_liquid_formation`, `cloud_ice_formation`, `rain_condensation_evaporation`,
or `snow_deposition_sublimation` assigned to `microphysics_1m_implicit_params`
(`implicit_microphysics: true`). When it is not, `ᶜmp_tendency_implicit*` keep
their zero initialization.
"""
function has_implicit_1m_microphysics(p)
    p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M || return false
    procs = CAP.microphysics_1m_implicit_params(p.params).processes
    return !isnothing(procs.cloud_liquid_formation) ||
           !isnothing(procs.cloud_ice_formation) ||
           !isnothing(procs.rain_condensation_evaporation) ||
           !isnothing(procs.snow_deposition_sublimation)
end

"""
    update_implicit_1m_tendency!(Y, p, mp1m, turbconv_model)

Refresh `ᶜmp_tendency_implicit` (and `ᶜmp_tendency_implicit⁰` /
`ᶜmp_tendency_implicitʲs` under `PrognosticEDMFX`) with CM BMT on
`microphysics_1m_implicit_params` at the current Newton iterate.

Runs CM BMT in `BMT.Instantaneous()` mode so the rate matches the Jacobian's
`-dtγ/τ` linearization; the substep window and count passed to
`microphysics_tendencies_1m` are ignored on the `Instantaneous` dispatch and
only kept to share the signature with `set_microphysics_tendency_cache!`.
Mirrors that function, but writes to the implicit siblings.
"""
function update_implicit_1m_tendency!(
    Y, p, mp1m::NonEquilibriumMicrophysics1M, _,
)
    # Instantaneous BMT rates: Newton iterates on the frozen `S(Y)` with the
    # Jacobian `-dtγ/τ`; the stage-averaged `LinearizedAverage` tendency would
    # not match that linearization.
    dt = p.dtγ
    (; ᶜT, ᶜu, ᶜq_tot_nonneg, ᶜmp_tendency_implicit) = p.precomputed

    thp = CAP.thermodynamics_params(p.params)
    cmp_i = CAP.microphysics_1m_implicit_params(p.params)

    ᶜq_lcl = @. lazy(specific(Y.c.ρq_lcl, Y.c.ρ))
    ᶜq_icl = @. lazy(specific(Y.c.ρq_icl, Y.c.ρ))
    ᶜq_rai = @. lazy(specific(Y.c.ρq_rai, Y.c.ρ))
    ᶜq_sno = @. lazy(specific(Y.c.ρq_sno, Y.c.ρ))

    sgs_quad = p.atmos.sgs_quadrature
    nsubs = mp1m.n_substeps
    nsubs_quad = mp1m.n_substeps_quad
    ᶜw_air = @. lazy(w_component(WVec(ᶜu)))
    mode = BMT.Instantaneous()
    if not_quadrature(sgs_quad)
        @. ᶜmp_tendency_implicit = microphysics_tendencies_1m(
            Y.c.ρ, ᶜq_tot_nonneg, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
            ᶜT, ᶜw_air, cmp_i, thp, dt, nsubs, mode,
        )
    else
        (; ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, ᶜsgs_moments, ᶜprecip_frac) =
            p.precomputed
        opts = sgs_microphysics_options(p.params)
        @. ᶜmp_tendency_implicit = microphysics_tendencies_1m(
            BMT.Microphysics1Moment(), sgs_quad, cmp_i, thp, Y.c.ρ, ᶜT, ᶜw_air,
            ᶜq_tot_nonneg, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
            ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜsgs_moments, ᶜα, dt, nsubs_quad,
            TD.liquid_fraction(thp, ᶜT, max(0, ᶜq_lcl), max(0, ᶜq_icl)),
            ᶜq_tot_nonneg - TD.q_vap_saturation(thp, ᶜT, Y.c.ρ),
            ᶜprecip_frac, opts, mode,
        )
    end
    return nothing
end

function update_implicit_1m_tendency!(
    Y, p, mp1m::NonEquilibriumMicrophysics1M, tm::PrognosticEDMFX,
)
    # Instantaneous BMT rates: Newton iterates on the frozen `S(Y)` with the
    # Jacobian `-dtγ/τ`; the stage-averaged `LinearizedAverage` tendency would
    # not match that linearization.
    dt = p.dtγ
    (; ᶜρʲs, ᶜTʲs, ᶜuʲs, ᶜq_tot_nonnegʲs) = p.precomputed
    (; ᶜmp_tendency_implicit⁰, ᶜmp_tendency_implicitʲs) = p.precomputed

    thp = CAP.thermodynamics_params(p.params)
    cmp_i = CAP.microphysics_1m_implicit_params(p.params)
    cmp_i_up = CAP.microphysics_1m_implicit_updraft_params(p.params)
    dev = ClimaComms.device(Y.c)
    vcmp_i_up, vthp = _fold(dev, cmp_i_up), _fold(dev, thp)
    nsubs = mp1m.n_substeps
    nsubs_quad = mp1m.n_substeps_quad
    mode = BMT.Instantaneous()

    DataLayouts.foreach_point(
        Y.c,
        ᶜuʲs,
        ᶜmp_tendency_implicitʲs,
        ᶜρʲs,
        ᶜq_tot_nonnegʲs,
        ᶜTʲs,
    ) do Yc, ᶜuʲs, ᶜmp_tendency_implicitʲs, ᶜρʲs, ᶜq_tot_nonnegʲs, ᶜTʲs
        for j in 1:n_mass_flux_subdomains(tm)
            ᶜwʲ_air = @inline @. lazy(w_component(WVec(ᶜuʲs.:($$j))))
            @. ᶜmp_tendency_implicitʲs.:($$j) = microphysics_tendencies_1m(
                ᶜρʲs.:($$j), ᶜq_tot_nonnegʲs.:($$j),
                Yc.sgsʲs.:($$j).q_lcl, Yc.sgsʲs.:($$j).q_icl,
                Yc.sgsʲs.:($$j).q_rai, Yc.sgsʲs.:($$j).q_sno,
                ᶜTʲs.:($$j), ᶜwʲ_air, vcmp_i_up, vthp, dt, nsubs, mode,
            )
        end
    end

    set_environment_1m_tendency!(
        ᶜmp_tendency_implicit⁰, Y, p, tm, cmp_i, thp, dt, nsubs, nsubs_quad, (mode,),
    )
    return nothing
end

"""
    env_detrained_condensate_fraction(q_lcl, q_icl, sigma_S, λ_eq)

Fraction `f_neq ∈ [0, 1]` of the environment cloud condensate
`q_c = q_lcl + q_icl` in excess of its equilibrium value,

    f_neq = clamp((q_c − q_c_eq) / q_c, 0, 1),

and `0` where `q_c = 0`. The equilibrium condensate
`q_c_eq = E[max(0, λ_eq + S′)]`, `S′ ~ N(0, σ_S²)`, is that of the SGS moments
`sigma_S` and `λ_eq` (`_compute_sgs_moments`); it vanishes for `λ_eq = −Inf`.

The excess `q_c − q_c_eq` is the vapor deficit of the environment: for a narrow
distribution with a saturated mean, it equals `q_sat − q_vap`. Cloud liquid
removes the deficit within its condensation timescale, so an excess persists
where detrainment from updrafts supplies condensate, and `f_neq` marks
environment condensate of convective origin. Cloud ice, which relaxes more
slowly, enters `f_neq` through the total `q_c`: the excess is independent of
the phase partition, and where it is positive, the vapor is subsaturated with
respect to liquid, so that cloud liquid there evaporates within its
condensation timescale unless detrainment supplies it.
"""
@inline function env_detrained_condensate_fraction(q_lcl, q_icl, sigma_S, λ_eq)
    q_c = max(zero(q_lcl), q_lcl) + max(zero(q_icl), q_icl)
    # `ifelse` discards the NaN of `truncated_gaussian_condensate` at
    # `λ_eq = −Inf`.
    q_c_eq = ifelse(
        isfinite(λ_eq),
        truncated_gaussian_condensate(λ_eq, sigma_S),
        zero(λ_eq),
    )
    # The floor on the denominator gives `f_neq = 0` at `q_c = 0` without a
    # comparison of `q_c` to zero, which `ForwardDiff` decides on the partials
    # where the values tie.
    q_c_floor = floatmin(typeof(q_c))
    return clamp((q_c - q_c_eq) / max(q_c, q_c_floor), zero(q_c), one(q_c))
end

"""
    draft_mean_updraft_velocity(sgsʲs, ρʲs, uʲs, lg, a_min)

Area-weighted mean upward velocity of the drafts [m/s],

    w_up = Σⱼ aʲ max(wʲ, 0) / max(Σⱼ aʲ, a_min),

with the draft areas `aʲ = max(0, draft_area(ρaʲ, ρʲ))` and the vertical
velocities `wʲ` of the draft velocities `uʲs` at the local geometry `lg`. The
floor `a_min` on the total draft area takes `w_up` to zero as the drafts
vanish.
"""
@inline function draft_mean_updraft_velocity(sgsʲs, ρʲs, uʲs, lg, a_min)
    aʲs = unrolled_map(sgsʲs, ρʲs) do sgsʲ, ρʲ
        max(zero(ρʲ), draft_area(sgsʲ.ρa, ρʲ))
    end
    w⁺ʲs = unrolled_map(uʲs) do uʲ
        wʲ = get_physical_w(uʲ, lg)
        max(zero(wʲ), wʲ)
    end
    return unrolled_dotproduct(aʲs, w⁺ʲs) / max(unrolled_sum(aʲs), a_min)
end

"""
    env_autoconversion_velocity(w⁰, w_up, f_neq, c_w, w_d)

Vertical velocity [m/s] at which the `Kessler1M` rain autoconversion of the
`PrognosticEDMFX` environment is evaluated,

    w_mp⁰ = max(w⁰, f_neq (c_w w_up + w_d)).

`Kessler1M` blends its threshold and timescale between quiescent (stratiform)
and convective values with `max(w, 0)`. The environment descends where
updrafts rise, so at its own velocity `w⁰`, condensate that updrafts detrained
into it converts at the quiescent values. That condensate, the fraction `f_neq`
of the environment condensate (`env_detrained_condensate_fraction`), takes the
velocity of the drafts that formed it: the mean updraft velocity `w_up` of the
cell (`draft_mean_updraft_velocity`) with the weight `c_w`
(`sgs_env_autoconversion_updraft_velocity_weight`), plus the velocity `w_d`
(`sgs_env_autoconversion_detrained_velocity`) for condensate that has outlived
its drafts. The velocity scales with `f_neq`: a stratocumulus deck in
equilibrium (`f_neq ≈ 0`) converts at the quiescent values, and condensate
detrained into a subsaturated cumulus layer (`f_neq ≈ 1`) at the convective
ones.

With the velocity scale `w_0` of `Kessler1M`
(`rain_autoconversion_velocity_scale`), the blending factor in a descending
environment is `x² / (1 + x²)`, `x = f_neq (c_w w_up + w_d) / w_0`: quadratic
in `f_neq` for `x ≪ 1`, and one half at `f_neq = w_0 / (c_w w_up + w_d)`. The
parameters `c_w` and `w_d` hence act relative to `w_0`; values that take
`c_w w_up + w_d` far above `w_0` turn the blending into a switch at small
`f_neq`.
"""
@inline env_autoconversion_velocity(w⁰, w_up, f_neq, c_w, w_d) =
    max(w⁰, f_neq * (c_w * w_up + w_d))

"""
    uses_env_autoconversion_velocity(cmp, params)

Whether the environment rain autoconversion of the 1M parameters `cmp` is
evaluated at `env_autoconversion_velocity`: the autoconversion variant is
`Kessler1M`, the one that reads the vertical velocity, and one of
`sgs_env_autoconversion_updraft_velocity_weight` and
`sgs_env_autoconversion_detrained_velocity` is positive.
"""
uses_env_autoconversion_velocity(cmp, params) =
    cmp.processes.rain_autoconversion isa CMP.Kessler1M && (
        CAP.sgs_env_autoconversion_updraft_velocity_weight(params) > 0 ||
        CAP.sgs_env_autoconversion_detrained_velocity(params) > 0
    )

"""
    ᶜenv_autoconversion_velocity(Y, p, ᶜq_lcl⁰, ᶜq_icl⁰)

Lazy field of `env_autoconversion_velocity` for the environment cloud liquid
`ᶜq_lcl⁰` and cloud ice `ᶜq_icl⁰`, with the SGS moments `ᶜsgs_moments` and the
draft states of `Y` and `p.precomputed`.
"""
function ᶜenv_autoconversion_velocity(Y, p, ᶜq_lcl⁰, ᶜq_icl⁰)
    (; ᶜu⁰, ᶜρʲs, ᶜuʲs, ᶜsgs_moments) = p.precomputed
    FT = eltype(p.params)
    c_w = FT(CAP.sgs_env_autoconversion_updraft_velocity_weight(p.params))
    w_d = FT(CAP.sgs_env_autoconversion_detrained_velocity(p.params))
    a_min = FT(CAP.min_area(CAP.turbconv_params(p.params)))
    ᶜsgsʲs = Y.c.sgsʲs
    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶜσ_S = ᶜsgs_moments.sigma_S
    ᶜλ_eq = ᶜsgs_moments.λ_eq
    return @. lazy(
        env_autoconversion_velocity(
            w_component(WVec(ᶜu⁰)),
            draft_mean_updraft_velocity(ᶜsgsʲs, ᶜρʲs, ᶜuʲs, ᶜlg, a_min),
            env_detrained_condensate_fraction(ᶜq_lcl⁰, ᶜq_icl⁰, ᶜσ_S, ᶜλ_eq),
            c_w,
            w_d,
        ),
    )
end

# Fixed physical constants for the smooth warm-phase gap-tolerant liquid-deck
# autoconversion closure (`set_env_autoconversion_velocity!`):
#   q_min / q_full   : cloud-liquid occupancy ramp bounds [kg/kg]
#   T_warm_min / dT  : warm-phase temperature ramp bounds [K] (0 for T <= 273.15 K)
#   L_gap            : exponential interior-gap bridging length [m]
#   z_lo / z_hi AGL  : terrain-following heights [m] defining Δθ_3km
const ENV_ACNV_DECK_QL_MIN = 1.0e-5
const ENV_ACNV_DECK_QL_FULL = 3.0e-5
const ENV_ACNV_DECK_T_WARM_MIN = 273.15
const ENV_ACNV_DECK_DT_WARM = 2.0
const ENV_ACNV_DECK_L_GAP = 150.0
const ENV_ACNV_STAB_Z_LO_AGL = 50.0
const ENV_ACNV_STAB_Z_HI_AGL = 3050.0

"""
    uses_env_autoconversion_depth(cmp, params)

Whether the environment rain autoconversion of the 1M parameters `cmp` includes
the stratiform-only warm-phase liquid-deck depth/LWP velocity
(`env_depth_autoconversion_velocity`): requires `Kessler1M` and
`sgs_env_autoconversion_depth_velocity > 0`.
"""
uses_env_autoconversion_depth(cmp, params) =
    cmp.processes.rain_autoconversion isa CMP.Kessler1M &&
    CAP.sgs_env_autoconversion_depth_velocity(params) > 0

"""
    env_warm_liquid_weight(q_l, T, T_min = FT(ENV_ACNV_DECK_T_WARM_MIN))

Return the smooth liquid-deck occupancy weight `w ∈ [0, 1]` from environment
cloud-liquid specific humidity `q_l` [kg/kg], temperature `T` [K], and warm-phase
onset `T_min` [K] (`sgs_env_autoconversion_temp_min`, default `273.15 K`):

    w_q = clamp((q_l - q_min) / (q_full - q_min), 0, 1),
    w_T = T_min > 0 ? clamp((T - T_min) / ΔT_warm, 0, 1) : 1,
    w   = w_q * w_T.

Strictly `0` wherever `q_l <= 1e-5 kg/kg` or (when `T_min > 0`) `T <= T_min`.
`T_min == 0` disables the temperature gate (`w_T = 1`) for unconstrained-`T`
smooth gap-tolerant autoconversion and is continuous as `T_min → 0⁺` for all
`T >= ΔT_warm = 2.0 K`.
"""
@inline function env_warm_liquid_weight(
    q_l::FT,
    T::FT,
    T_min::FT = FT(ENV_ACNV_DECK_T_WARM_MIN),
) where {FT}
    zero_FT = zero(FT)
    one_FT = one(FT)
    q_min = FT(ENV_ACNV_DECK_QL_MIN)
    dq = FT(ENV_ACNV_DECK_QL_FULL - ENV_ACNV_DECK_QL_MIN)
    dT = FT(ENV_ACNV_DECK_DT_WARM)
    wq = clamp((q_l - q_min) / dq, zero_FT, one_FT)
    wT = ifelse(T_min > zero_FT, clamp((T - T_min) / dT, zero_FT, one_FT), one_FT)
    return wq * wT
end

"""
    env_depth_stability_gate(Δθ, Δθ_0, Δθ_s)

Return the `C¹` cubic smoothstep lower-tropospheric stability gate `g_stab ∈ [0, 1]`
for dry potential temperature difference `Δθ = θ(z_sfc + 3050 m) - θ(z_sfc + 50 m)` [K]:

    ξ      = clamp((Δθ - Δθ_0) / Δθ_s, 0, 1),
    g_stab = Δθ_0 > 0 ? ξ² (3 - 2ξ) : 1.

`Δθ_0 == 0` disables the gate (`g_stab == 1`).
"""
@inline function env_depth_stability_gate(
    Δθ::FT,
    Δθ_0::FT,
    Δθ_s::FT,
) where {FT}
    zero_FT = zero(FT)
    one_FT = one(FT)
    ξ = clamp((Δθ - Δθ_0) / Δθ_s, zero_FT, one_FT)
    smooth = ξ * ξ * (FT(3) - FT(2) * ξ)
    return ifelse(Δθ_0 > zero_FT, smooth, one_FT)
end

"""
    env_depth_autoconversion_velocity(H_deck, LWP_deck, w_H, H_0, ΔH, LWP_0, ΔLWP)

Return the stratiform-only effective `Kessler1M` velocity [m/s] induced by a
warm environment liquid-cloud deck of effective geometric thickness `H_deck` [m]
and effective environment liquid water path `LWP_deck` [kg/m²]:

    u_H     = max(0, (H_deck - H_0) / ΔH),        g_H   = u_H / (1 + u_H),
    u_L     = max(0, (LWP_deck - LWP_0) / ΔLWP),  g_LWP = LWP_0 > 0 ? u_L / (1 + u_L) : 1,
    w_depth = w_H * g_H * g_LWP.

Bounded in `[0, w_H)`, identically `0` for thin layers (`H_deck <= H_0`) or,
when `LWP_0 > 0`, low-LWP layers (`LWP_deck <= LWP_0`), and enters `Kessler1M`
through `w_+² / (w_+² + w_0²)` so both `q_threshold` and `τ` are `C¹`-smooth
across `H_deck = H_0` and `LWP_deck = LWP_0`.
"""
@inline function env_depth_autoconversion_velocity(
    H_deck::FT,
    LWP_deck::FT,
    w_H::FT,
    H_0::FT,
    ΔH::FT,
    LWP_0::FT,
    ΔLWP::FT,
) where {FT}
    zero_FT = zero(FT)
    one_FT = one(FT)
    u_H = max(zero_FT, (H_deck - H_0) / ΔH)
    g_H = u_H / (one_FT + u_H)
    u_L = max(zero_FT, (LWP_deck - LWP_0) / ΔLWP)
    g_LWP = ifelse(LWP_0 > zero_FT, u_L / (one_FT + u_L), one_FT)
    return w_H * g_H * g_LWP
end

"""
    smooth_warm_liquid_deck_sum!(
        ᶜout, ᶜq_lcl⁰, ᶜT⁰, ᶜΔz, ᶜinc;
        L_gap = ENV_ACNV_DECK_L_GAP, T_min = ENV_ACNV_DECK_T_WARM_MIN,
    )

Compute in-place in `ᶜout` the symmetric exponential gap-tolerant column
integral of non-negative per-cell increments `ᶜinc` weighted by the smooth
liquid-deck occupancy `w_k = env_warm_liquid_weight(q_{l,k}⁰, T_k⁰, T_min)`:

    α_k     = exp((w_k - 1) * Δz_k / L_gap),
    A_k^↑   = α_k * A_{k-1}^↑ + w_k * ι_k        (A_0^↑ = 0),
    A_k^↓   = α_k * A_{k+1}^↓ + w_k * ι_k        (A_{N+1}^↓ = 0),
    I_eff,k = A_k^↑ + A_k^↓ - w_k * ι_k = A_k^↑ + α_k * A_{k+1}^↓.

The algebraic form `A_k^↑ + α_k * A_{k+1}^↓` eliminates subtractive cancellation
and updates `ᶜout` in-place via two sequential `Operators.column_accumulate!`
passes (carrying `(A_k^↓, I_eff,k)` on the reverse pass with `transform = last`),
accepting both materialized `Field`s and `lazy` broadcasts with zero allocation.
For piecewise-constant `w_k ∈ {0, 1}`, attenuation across a clear gap of total
thickness `δ` is `exp(-δ / L_gap)` independently of vertical grid spacing `Δz`.
"""
function smooth_warm_liquid_deck_sum!(
    ᶜout,
    ᶜq_lcl⁰,
    ᶜT⁰,
    ᶜΔz,
    ᶜinc;
    L_gap::Real = ENV_ACNV_DECK_L_GAP,
    T_min::Real = ENV_ACNV_DECK_T_WARM_MIN,
)
    FT = eltype(ᶜout)
    zero_FT = zero(FT)
    one_FT = one(FT)
    inv_L = one_FT / FT(L_gap)
    T_min_ft = FT(T_min)
    up_in = @. lazy(tuple(ᶜq_lcl⁰, ᶜT⁰, ᶜΔz, ᶜinc))
    Operators.column_accumulate!(
        ᶜout,
        up_in;
        init = zero_FT,
    ) do acc, (q_l, T, dz, inc)
        @inline
        w = env_warm_liquid_weight(q_l, T, T_min_ft)
        α = exp((w - one_FT) * dz * inv_L)
        α * acc + w * inc
    end
    dn_in = @. lazy(tuple(ᶜout, ᶜq_lcl⁰, ᶜT⁰, ᶜΔz, ᶜinc))
    Operators.column_accumulate!(
        ᶜout,
        dn_in;
        init = (zero_FT, zero_FT),
        transform = last,
        reverse = true,
    ) do (acc_dn, _), (a_up, q_l, T, dz, inc)
        @inline
        w = env_warm_liquid_weight(q_l, T, T_min_ft)
        α = exp((w - one_FT) * dz * inv_L)
        dn_prev = α * acc_dn
        (dn_prev + w * inc, a_up + dn_prev)
    end
    return ᶜout
end

@inline function _update_column_lin_interp(
    has_prev::Bool,
    z_prev::FT,
    θ_prev::FT,
    done::Bool,
    θ_val::FT,
    z_cur::FT,
    θ_cur::FT,
    z_tgt::FT,
) where {FT}
    if !has_prev
        return (z_tgt <= z_cur, θ_cur)
    elseif done
        return (true, θ_val)
    elseif z_cur >= z_tgt
        frac = (z_tgt - z_prev) / (z_cur - z_prev)
        return (true, θ_prev + frac * (θ_cur - θ_prev))
    else
        return (false, θ_cur)
    end
end

"""
    set_env_lower_trop_stability!(dθ_2d, ᶜT⁰, ᶜp, ᶜz, z_sfc, thp)

Compute the terrain-following lower-tropospheric dry potential temperature
difference `Δθ_3km = θ(z_sfc + 3050 m) - θ(z_sfc + 50 m)` [K] in `dθ_2d` using
`TD.potential_temperature_given_pressure(thp, T⁰, p)` (dry default) and
piecewise-linear vertical interpolation in `z` (clamped to `θ_1` if
`z_target <= z_1` and to `θ_N` if `z_target >= z_N`).
"""
function set_env_lower_trop_stability!(dθ_2d, ᶜT⁰, ᶜp, ᶜz, z_sfc, thp)
    FT = eltype(dθ_2d)
    zero_FT = zero(FT)
    z_lo_agl = FT(ENV_ACNV_STAB_Z_LO_AGL)
    z_hi_agl = FT(ENV_ACNV_STAB_Z_HI_AGL)
    z_sfc_c = Fields.Field(Fields.field_values(z_sfc), axes(dθ_2d))
    input = @. lazy(tuple(ᶜz - z_sfc_c, ᶜT⁰, ᶜp))
    init_state = (false, zero_FT, zero_FT, false, zero_FT, false, zero_FT)
    Operators.column_reduce!(
        dθ_2d,
        input;
        init = init_state,
        transform = s -> s[7] - s[5],
    ) do (has_prev, z_prev, θ_prev, done_lo, θ_lo, done_hi, θ_hi), (z_agl, T, p_val)
        @inline
        θ_cur = TD.potential_temperature_given_pressure(thp, T, p_val)
        new_done_lo, new_θ_lo = _update_column_lin_interp(
            has_prev, z_prev, θ_prev, done_lo, θ_lo, z_agl, θ_cur, z_lo_agl,
        )
        new_done_hi, new_θ_hi = _update_column_lin_interp(
            has_prev, z_prev, θ_prev, done_hi, θ_hi, z_agl, θ_cur, z_hi_agl,
        )
        (true, z_agl, θ_cur, new_done_lo, new_θ_lo, new_done_hi, new_θ_hi)
    end
    return dθ_2d
end

@inline function _apply_env_depth_velocity!(
    ᶜw⁰_mp,
    ᶜlwp,
    ᶜw_base,
    ᶜq_lcl⁰,
    ᶜT⁰,
    g_stab,
    T_min,
    w_H,
    H_0,
    ΔH,
    LWP_0,
    ΔLWP,
)
    @. ᶜw⁰_mp = max(
        ᶜw_base,
        env_warm_liquid_weight(ᶜq_lcl⁰, ᶜT⁰, T_min) *
        env_depth_autoconversion_velocity(
            ᶜw⁰_mp, ᶜlwp, w_H, H_0, ΔH, LWP_0, ΔLWP,
        ) *
        g_stab,
    )
    return ᶜw⁰_mp
end

@inline function _finalize_env_depth_velocity!(
    ᶜw⁰_mp,
    ᶜlwp,
    g_stab,
    T_min,
    Y,
    p,
    cmp,
    ᶜq_lcl⁰,
    ᶜq_icl⁰,
    ᶜT⁰,
    w_H,
    H_0,
    ΔH,
    LWP_0,
    ΔLWP,
)
    if uses_env_autoconversion_velocity(cmp, p.params)
        ᶜw_base = ᶜenv_autoconversion_velocity(Y, p, ᶜq_lcl⁰, ᶜq_icl⁰)
        return _apply_env_depth_velocity!(
            ᶜw⁰_mp, ᶜlwp, ᶜw_base, ᶜq_lcl⁰, ᶜT⁰, g_stab, T_min,
            w_H, H_0, ΔH, LWP_0, ΔLWP,
        )
    else
        (; ᶜu⁰) = p.precomputed
        ᶜw_base = @. lazy(w_component(WVec(ᶜu⁰)))
        return _apply_env_depth_velocity!(
            ᶜw⁰_mp, ᶜlwp, ᶜw_base, ᶜq_lcl⁰, ᶜT⁰, g_stab, T_min,
            w_H, H_0, ΔH, LWP_0, ΔLWP,
        )
    end
end

"""
    set_env_autoconversion_velocity!(
        ᶜw⁰_mp, ᶜlwp_scratch, Y, p, cmp, ᶜρ⁰, ᶜq_lcl⁰, ᶜq_icl⁰,
    )

Materialize the environment `Kessler1M` autoconversion velocity in `ᶜw⁰_mp` when
`uses_env_autoconversion_depth(cmp, p.params)` is active, combining the
detrained-condensate velocity (`ᶜenv_autoconversion_velocity`, or `w⁰` if both
`c_w` and `w_d` are zero) with the smooth warm-phase gap-tolerant deck velocity
`w_k * w_H * g_H(H_eff,k) * g_LWP(LWP_eff,k) * g_stab(Δθ_3km)` via
`max(w_base, w_depth)`. Accepts both materialized `Field`s and `lazy`
broadcasts for `ᶜρ⁰`, `ᶜq_lcl⁰`, `ᶜq_icl⁰` with zero allocation. Leaves EDMF
updraft autoconversion completely untouched. Uses `ᶜlwp_scratch` when
`sgs_env_autoconversion_lwp_min > 0` and `p.scratch.temp_field_level` when
`sgs_env_autoconversion_stab_min > 0`. Returns `ᶜw⁰_mp`.
"""
function set_env_autoconversion_velocity!(
    ᶜw⁰_mp,
    ᶜlwp_scratch,
    Y,
    p,
    cmp,
    ᶜρ⁰,
    ᶜq_lcl⁰,
    ᶜq_icl⁰,
)
    FT = eltype(p.params)
    zero_FT = zero(FT)
    one_FT = one(FT)
    w_H = FT(CAP.sgs_env_autoconversion_depth_velocity(p.params))
    H_0 = FT(CAP.sgs_env_autoconversion_depth_min(p.params))
    ΔH = FT(CAP.sgs_env_autoconversion_depth_scale(p.params))
    LWP_0 = FT(CAP.sgs_env_autoconversion_lwp_min(p.params))
    ΔLWP = FT(CAP.sgs_env_autoconversion_lwp_scale(p.params))
    Δθ_0 = FT(CAP.sgs_env_autoconversion_stab_min(p.params))
    Δθ_s = FT(CAP.sgs_env_autoconversion_stab_scale(p.params))
    T_min = FT(CAP.sgs_env_autoconversion_temp_min(p.params))
    (; ᶜT⁰, ᶜp) = p.precomputed
    ᶜΔz = Fields.Δz_field(axes(Y.c))

    # Store effective liquid-deck thickness H_eff [m] in ᶜw⁰_mp in-place.
    smooth_warm_liquid_deck_sum!(ᶜw⁰_mp, ᶜq_lcl⁰, ᶜT⁰, ᶜΔz, ᶜΔz; T_min)
    if LWP_0 > zero_FT
        ᶜdlwp = @. lazy(ᶜρ⁰ * max(zero_FT, ᶜq_lcl⁰) * ᶜΔz)
        smooth_warm_liquid_deck_sum!(
            ᶜlwp_scratch, ᶜq_lcl⁰, ᶜT⁰, ᶜΔz, ᶜdlwp; T_min,
        )
        if Δθ_0 > zero_FT
            thp = CAP.thermodynamics_params(p.params)
            ᶜz = Fields.coordinate_field(Y.c).z
            z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, half)
            g_stab_2d = p.scratch.temp_field_level
            set_env_lower_trop_stability!(g_stab_2d, ᶜT⁰, ᶜp, ᶜz, z_sfc, thp)
            @. g_stab_2d = env_depth_stability_gate(g_stab_2d, Δθ_0, Δθ_s)
            return _finalize_env_depth_velocity!(
                ᶜw⁰_mp, ᶜlwp_scratch, g_stab_2d, T_min, Y, p, cmp,
                ᶜq_lcl⁰, ᶜq_icl⁰, ᶜT⁰, w_H, H_0, ΔH, LWP_0, ΔLWP,
            )
        else
            return _finalize_env_depth_velocity!(
                ᶜw⁰_mp, ᶜlwp_scratch, one_FT, T_min, Y, p, cmp,
                ᶜq_lcl⁰, ᶜq_icl⁰, ᶜT⁰, w_H, H_0, ΔH, LWP_0, ΔLWP,
            )
        end
    else
        if Δθ_0 > zero_FT
            thp = CAP.thermodynamics_params(p.params)
            ᶜz = Fields.coordinate_field(Y.c).z
            z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, half)
            g_stab_2d = p.scratch.temp_field_level
            set_env_lower_trop_stability!(g_stab_2d, ᶜT⁰, ᶜp, ᶜz, z_sfc, thp)
            @. g_stab_2d = env_depth_stability_gate(g_stab_2d, Δθ_0, Δθ_s)
            return _finalize_env_depth_velocity!(
                ᶜw⁰_mp, zero_FT, g_stab_2d, T_min, Y, p, cmp,
                ᶜq_lcl⁰, ᶜq_icl⁰, ᶜT⁰, w_H, H_0, ΔH, LWP_0, ΔLWP,
            )
        else
            return _finalize_env_depth_velocity!(
                ᶜw⁰_mp, zero_FT, one_FT, T_min, Y, p, cmp,
                ᶜq_lcl⁰, ᶜq_icl⁰, ᶜT⁰, w_H, H_0, ΔH, LWP_0, ΔLWP,
            )
        end
    end
end

"""
    set_environment_1m_tendency!(
        ᶜmp_tendency⁰, Y, p, tm, cmp, thp, dt, nsubs, nsubs_quad, mode_args,
    )

Write the 1M microphysics tendency of the `PrognosticEDMFX` environment, with the
microphysics parameters `cmp`, the thermodynamics parameters `thp`, and the SGS
quadrature `p.atmos.sgs_quadrature`, into `ᶜmp_tendency⁰`. The environment
density and specific humidities, the liquid fraction `λ`, and the linearized SGS
saturation-excess mean `mu_S` are first materialized in scratch fields by one
column loop. `mode_args` (`()` or a 1-tuple of a `BMT` mode) is appended to the
arguments of `microphysics_tendencies_1m`. The vertical velocity is that of the
environment or, where `uses_env_autoconversion_velocity` holds,
`env_autoconversion_velocity`, materialized in `ᶜtemp_scalar_7`.
"""
function set_environment_1m_tendency!(
    ᶜmp_tendency⁰, Y, p, tm, cmp, thp, dt, nsubs, nsubs_quad, mode_args,
)
    (; ᶜu⁰, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    # The column loop calls Thermodynamics with `thp`; the microphysics
    # broadcasts take the parameters folded for the device (see `_fold`).
    dev = ClimaComms.device(Y.c)
    vcmp, vthp = _fold(dev, cmp), _fold(dev, thp)
    # Materialize the environment inputs, the liquid fraction `λ`, and the
    # linearized SGS saturation-excess mean `mu_S` in one column loop so the
    # SGS-quadrature microphysics kernel reads them without recomputing them at
    # every quadrature node.
    ᶜρ⁰ = p.scratch.ᶜtemp_scalar
    ᶜq_lcl⁰ = p.scratch.ᶜtemp_scalar_2
    ᶜq_icl⁰ = p.scratch.ᶜtemp_scalar_3
    ᶜq_rai⁰ = p.scratch.ᶜtemp_scalar_4
    ᶜq_sno⁰ = p.scratch.ᶜtemp_scalar_5
    ᶜλ⁰ = p.scratch.ᶜtemp_scalar_6
    ᶜmu_S⁰ = Fields.Field(p.scratch.temp_data, axes(Y.c))
    sgs_quad = p.atmos.sgs_quadrature
    eps_FT = eps(eltype(thp))

    DataLayouts.foreach_column(
        ᶜρ⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰, ᶜλ⁰, ᶜmu_S⁰,
        Y.c, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰,
    ) do ᶜρ⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰, ᶜλ⁰, ᶜmu_S⁰,
    Yc, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰
        @. ᶜρ⁰ = max(
            eps_FT,
            TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
        )
        ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, tm)
        # The weight of `specific`, shared by the four species.
        ᶜw⁰ = @. sgs_weight_function(ᶜρa⁰ / Yc.ρ, tm.a_half)
        @. ᶜq_lcl⁰ = specific_env_value(@name(q_lcl), Yc.ρq_lcl, Yc.ρ, Yc.sgsʲs, ᶜρa⁰, ᶜw⁰)
        @. ᶜq_icl⁰ = specific_env_value(@name(q_icl), Yc.ρq_icl, Yc.ρ, Yc.sgsʲs, ᶜρa⁰, ᶜw⁰)
        @. ᶜq_rai⁰ = specific_env_value(@name(q_rai), Yc.ρq_rai, Yc.ρ, Yc.sgsʲs, ᶜρa⁰, ᶜw⁰)
        @. ᶜq_sno⁰ = specific_env_value(@name(q_sno), Yc.ρq_sno, Yc.ρ, Yc.sgsʲs, ᶜρa⁰, ᶜw⁰)
        if !not_quadrature(sgs_quad)
            @. ᶜλ⁰ = TD.liquid_fraction(thp, ᶜT⁰, max(0, ᶜq_lcl⁰), max(0, ᶜq_icl⁰))
            @. ᶜmu_S⁰ = ᶜq_tot_nonneg⁰ - TD.q_vap_saturation(thp, ᶜT⁰, ᶜρ⁰)
        end
    end

    # The velocity of the `Kessler1M` autoconversion (see
    # `env_autoconversion_velocity`) is materialized, so that the microphysics
    # kernel takes one field for it, as for the other environment inputs.
    ᶜw⁰_air = if uses_env_autoconversion_depth(cmp, p.params)
        set_env_autoconversion_velocity!(
            p.scratch.ᶜtemp_scalar_7,
            p.scratch.ᶜtemp_scalar_8,
            Y,
            p,
            cmp,
            ᶜρ⁰,
            ᶜq_lcl⁰,
            ᶜq_icl⁰,
        )
    elseif uses_env_autoconversion_velocity(cmp, p.params)
        ᶜw⁰_mp = p.scratch.ᶜtemp_scalar_7
        ᶜw⁰_mp .= ᶜenv_autoconversion_velocity(Y, p, ᶜq_lcl⁰, ᶜq_icl⁰)
        ᶜw⁰_mp
    else
        @. lazy(w_component(WVec(ᶜu⁰)))
    end
    if not_quadrature(sgs_quad)
        @. ᶜmp_tendency⁰ = microphysics_tendencies_1m(
            ᶜρ⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
            ᶜT⁰, ᶜw⁰_air, vcmp, vthp, dt, nsubs, mode_args...,
        )
    else
        (; ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, ᶜsgs_moments, ᶜprecip_frac) = p.precomputed
        opts = sgs_microphysics_options(p.params)
        @. ᶜmp_tendency⁰ = microphysics_tendencies_1m(
            BMT.Microphysics1Moment(), sgs_quad, vcmp, vthp, ᶜρ⁰, ᶜT⁰, ᶜw⁰_air,
            ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
            ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜsgs_moments, ᶜα, dt, nsubs_quad,
            ᶜλ⁰, ᶜmu_S⁰, ᶜprecip_frac, opts, mode_args...,
        )
    end
    return nothing
end

"""
    set_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)

Compute and cache the specific microphysics tendencies for the current state `Y`.
Returns `nothing`.

Writes `p.precomputed.ᶜmp_tendency` on the non-EDMF path, and
`p.precomputed.ᶜmp_tendency⁰` together with `p.precomputed.ᶜmp_tendencyʲs` on the
`PrognosticEDMFX` path. For `EquilibriumMicrophysics0M`, the density-weighted
sources `ᶜρ_dq_tot_dt` and `ᶜρ_de_tot_dt` are also written here; for the other
schemes the density weighting is applied at tendency-evaluation time in
`tendency.jl`. The 2M+P3 method additionally writes `ᶜScoll`.

For 1M, this is the **stage-initial** cache update (runs once per IMEX stage,
before the Newton solve starts): it writes only the bulk CM BMT tendency
(`microphysics_1m_params`). The implicit tendency (`ᶜmp_tendency_implicit*`,
driven by `microphysics_1m_implicit_params`) is refreshed by
`ensure_1m_tendencies!` at every Newton iterate and by
`set_precomputed_quantities!` once per step (after the covariance pass), and
it stays zero when `implicit_microphysics: false` (`has_implicit_1m_microphysics`
is `false`, so neither of those two refreshes fires).

**Dispatch table** (`microphysics_model` × `turbconv_model`):

| Model    | Nothing / default      | PrognosticEDMFX  |
|:-------- |:---------------------- |:---------------- |
| DryModel | no-op                  | no-op (fallback) |
| 0M       | grid-mean (± SGS quad) | EDMF-weighted    |
| 1M       | grid-mean (± SGS quad) | EDMF-weighted    |
| 2M       | grid-mean              | EDMF-weighted    |
| 2MP3     | grid-mean (no EDMF)    | —                |

**Non-EDMF path** computes microphysics on the grid-mean state, with an optional sum over
SGS quadrature points (controlled by `p.atmos.sgs_quadrature`) to sample subgrid variability.

**EDMF path** computes tendencies separately for updrafts and the environment:

*Updrafts* use direct BMT evaluation (no SGS quadrature) because:

 1. Updrafts are coherent turbulent structures with more homogeneous thermodynamic properties.
 2. Updraft area fraction is usually small (~1-10%), so SGS variance within updrafts has limited
    impact on the grid-mean tendency.

*Environment* uses SGS quadrature integration (when `sgs_quadrature` is configured) because
the environment dominates the grid-mean variance. The quadrature captures subgrid-scale
fluctuations in temperature and moisture, which is important for threshold processes like
condensation/evaporation at cloud edges.

For `EquilibriumMicrophysics0M` under EDMF, the updraft sink uses the
`precip_updraft` parameters of `CAP.microphysics_0m_params` (convective
precipitation timescale) and the environment its `precip` parameters. The
grid-mean source is the
area-weighted sum
`ᶜρ_dq_tot_dt = ᶜmp_tendency⁰.dq_tot_dt * ρa⁰ + Σⱼ ᶜmp_tendencyʲs.:(j).dq_tot_dt * ρaʲ`.

Reads the subdomain thermodynamic state (`ᶜρʲs`, `ᶜTʲs`, `ᶜq_tot_nonnegʲs`,
`ᶜT⁰`, ...) and, when quadrature is active, the SGS (co)variances `ᶜT′T′`,
`ᶜq′q′`, and `ᶜsgs_moments`. Uses `p.scratch` fields for the environment inputs.

See also `set_precipitation_velocities!` and `set_precipitation_surface_fluxes!`.
"""
set_microphysics_tendency_cache!(Y, p, _, _) = nothing

"""
    set_updraft_microphysics_tendency_cache!(Y, p, microphysics_model, turbconv_model)

Write the 1M updraft tendency `ᶜmp_tendencyʲs` of `PrognosticEDMFX` for the
current state `Y`, with the averaging window of
`set_microphysics_tendency_cache!`. A no-op for the other models. Called from
`set_microphysics_tendency_cache!`.
"""
set_updraft_microphysics_tendency_cache!(Y, p, _, _) = nothing

###
### 0 Moment Microphysics
###

"""
    set_precipitation_evaporation_cache!(Y, p, ᶜρ_env, ᶜρa_env, ᶜT_env, ᶜq_vap)

Below-cloud evaporation and sublimation of the 0-moment precipitation flux into
the air with density `ᶜρ_env`, mass per unit volume of the grid box `ᶜρa_env`,
temperature `ᶜT_env` and vapor specific humidity `ᶜq_vap`: the grid mean, or
the environment with `PrognosticEDMFX`. Writes `p.precomputed.ᶜprecip_evap`
(`ρ_evap_rai`, `ρ_evap_sno` [kg m⁻³ s⁻¹] and their energies `ρe_evap_rai`,
`ρe_evap_sno` [W m⁻³]). Returns `nothing` without computing anything when
evaporation is off (the `evaporation` parameters of
`CAP.microphysics_0m_params` are `nothing`), leaving `ᶜprecip_evap` zero.

Must run after `ᶜρ_dq_tot_dt` and `ᶜρ_de_tot_dt` are set. The column is scanned
top-down (`precipitation_evaporation_step`): the rain and snow fluxes gain the
0M sink `-ᶜρ_dq_tot_dt` of each cell, partitioned by the grid-mean `T` at the
freezing temperature as in `set_precipitation_surface_fluxes!`, and lose what
evaporates. Their energy fluxes gain the energy `-ᶜρ_de_tot_dt` removed from
the air with that sink and lose what returns with the evaporated water, which
carries the flux-mean specific energy of its phase. The layer depth is the one
`Operators.column_integral_definite!` uses, so the water and energy fluxes at
the surface are the column integrals of sink minus evaporation, and a phase
that evaporates entirely reaches the surface with neither. Also writes the
column integrals of the rain and snow evaporation,
`p.precomputed.col_integrated_precip_evap_rai` and `_sno` [kg m⁻² s⁻¹].

Overwrites `p.scratch.ᶜtemp_scalar` to `ᶜtemp_scalar_5`.
"""
function set_precipitation_evaporation_cache!(
    Y, p, ᶜρ_env, ᶜρa_env, ᶜT_env, ᶜq_vap,
)
    (; evaporation) = CAP.microphysics_0m_params(p.params)
    isnothing(evaporation) && return nothing

    (; dt) = p
    (; ᶜT, ᶜp, ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt, ᶜprecip_evap) = p.precomputed
    FT = eltype(p.params)
    thp = CAP.thermodynamics_params(p.params)
    T_freeze = TD.Parameters.T_freeze(thp)

    # Layer depth weighted as in `column_integral_definite!` (J / ΔA_bot), so
    # the scanned flux at the surface equals the column integral.
    ᶜΔz = p.scratch.ᶜtemp_scalar
    ᶜJ = Fields.local_geometry_field(axes(Y.c)).J
    ᶠJ_bot = Fields.level(Fields.local_geometry_field(axes(Y.f)).J, half)
    ᶠΔz_bot = Fields.level(Fields.Δz_field(axes(Y.f)), half)
    @. ᶜΔz = ᶜJ * ᶠΔz_bot / ᶠJ_bot
    ᶜp_over_ps = p.scratch.ᶜtemp_scalar_2
    ᶜp_sfc = Fields.level(ᶜp, 1)
    @. ᶜp_over_ps = ᶜp / ᶜp_sfc
    # Materialize the (possibly lazy) air properties with parallel broadcasts,
    # so the serial column scan reads plain fields.
    ᶜq_vap_scan = p.scratch.ᶜtemp_scalar_3
    ᶜρ_scan = p.scratch.ᶜtemp_scalar_4
    ᶜρa_scan = p.scratch.ᶜtemp_scalar_5
    @. ᶜq_vap_scan = ᶜq_vap
    @. ᶜρ_scan = ᶜρ_env
    @. ᶜρa_scan = ᶜρa_env
    # 0M precipitation produced in each cell and the energy removed from the
    # air with it, by phase.
    ᶜS_r = @. lazy(ifelse(ᶜT >= T_freeze, -(ᶜρ_dq_tot_dt), FT(0)))
    ᶜS_s = @. lazy(ifelse(ᶜT < T_freeze, -(ᶜρ_dq_tot_dt), FT(0)))
    ᶜSe_r = @. lazy(ifelse(ᶜT >= T_freeze, -(ᶜρ_de_tot_dt), FT(0)))
    ᶜSe_s = @. lazy(ifelse(ᶜT < T_freeze, -(ᶜρ_de_tot_dt), FT(0)))

    input = @. lazy(
        tuple(
            ᶜS_r, ᶜS_s, ᶜSe_r, ᶜSe_s, ᶜΔz, ᶜρ_scan, ᶜρa_scan, ᶜT_env,
            ᶜp_over_ps, ᶜq_vap_scan,
        ),
    )
    Operators.column_accumulate!(
        ᶜprecip_evap,
        input;
        init = ntuple(_ -> FT(0), Val(8)),
        transform = precipitation_evaporation_output,
        reverse = true,
    ) do state, level_input
        precipitation_evaporation_step(evaporation, thp, dt, state, level_input)
    end
    (; col_integrated_precip_evap_rai, col_integrated_precip_evap_sno) =
        p.precomputed
    Operators.column_integral_definite!(
        col_integrated_precip_evap_rai,
        ᶜprecip_evap.ρ_evap_rai,
    )
    Operators.column_integral_definite!(
        col_integrated_precip_evap_sno,
        ᶜprecip_evap.ρ_evap_sno,
    )
    return nothing
end

precipitation_evaporation_output((_, _, _, _, ρE_r, ρE_s, ρe_r, ρe_s)) = (;
    ρ_evap_rai = ρE_r, ρ_evap_sno = ρE_s, ρe_evap_rai = ρe_r, ρe_evap_sno = ρe_s,
)

function set_microphysics_tendency_cache!(Y, p, ::EquilibriumMicrophysics0M, _)
    (; dt) = p
    (; ᶜΦ) = p.core
    (; ᶜT, ᶜq_tot_nonneg, ᶜmp_tendency) = p.precomputed

    cm0 = CAP.microphysics_0m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)

    ### Grid-mean microphysics tendency with/without quadrature sampling.
    sgs_quad = p.atmos.sgs_quadrature
    if not_quadrature(sgs_quad)
        # Evaluate on the grid-mean.
        (; ᶜq_liq, ᶜq_ice) = p.precomputed
        @. ᶜmp_tendency = microphysics_tendencies_0m(
            cm0, thp, Y.c.ρ, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜΦ, dt,
        )
    else
        # Evaluate over quadrature points. Both dq_tot_dt and e_tot_hlpr
        # are SGS-averaged so that the energy helper is consistent with
        # the nonlinear dependence on condensate at each quadrature point.
        (; ᶜT′T′, ᶜq′q′, ᶜcorr_Tq) = p.precomputed
        @. ᶜmp_tendency = microphysics_tendencies_0m(
            $(sgs_quad), cm0, thp, Y.c.ρ, ᶜT, ᶜq_tot_nonneg,
            ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜΦ, dt,
        )
    end

    # TODO - duplicated with tendency and implicit cache update
    (; ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed

    @. ᶜρ_dq_tot_dt = Y.c.ρ * ᶜmp_tendency.dq_tot_dt
    @. ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency.e_tot_hlpr
    (; ᶜq_liq, ᶜq_ice) = p.precomputed
    ᶜq_vap = @. lazy(max(ᶜq_tot_nonneg - ᶜq_liq - ᶜq_ice, 0))
    set_precipitation_evaporation_cache!(Y, p, Y.c.ρ, Y.c.ρ, ᶜT, ᶜq_vap)
    return nothing
end

function set_microphysics_tendency_cache!(
    Y, p, ::EquilibriumMicrophysics0M, tm::PrognosticEDMFX,
)
    (; ᶜΦ) = p.core
    (; dt) = p
    (; ᶜp) = p.precomputed

    (; ᶜmp_tendencyʲs, ᶜmp_tendency⁰) = p.precomputed
    (; ᶜρʲs, ᶜTʲs, ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed

    thp = CAP.thermodynamics_params(p.params)
    cm0 = CAP.microphysics_0m_params(p.params)
    # Updraft (convective) condensate precipitates with its own timescale.
    cm0_up = CMP.Microphysics0MParams(; precip = cm0.precip_updraft)

    DataLayouts.foreach_point(
        ᶜmp_tendencyʲs,
        ᶜρʲs,
        ᶜTʲs,
        ᶜq_tot_nonnegʲs,
        ᶜq_liqʲs,
        ᶜq_iceʲs,
        ᶜΦ,
    ) do ᶜmp_tendencyʲs, ᶜρʲs, ᶜTʲs, ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs, ᶜΦ
        for j in 1:n_mass_flux_subdomains(tm)
            # Point-wise evaluation of microphysics tendencies in the updraft
            @. ᶜmp_tendencyʲs.:($$j) = microphysics_tendencies_0m(
                cm0_up, thp, ᶜρʲs.:($$j), ᶜTʲs.:($$j), ᶜq_tot_nonnegʲs.:($$j),
                ᶜq_liqʲs.:($$j), ᶜq_iceʲs.:($$j), ᶜΦ, dt,
            )
        end
    end

    ### Environment contribution with/without quadrature sampling.
    eps_FT = eps(eltype(thp))
    ᶜρ⁰ = @. lazy(
        max(
            eps_FT,
            TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
        ),
    )
    sgs_quad = p.atmos.sgs_quadrature
    if not_quadrature(sgs_quad)
        # Evaluate on the grid-mean.
        @. ᶜmp_tendency⁰ = microphysics_tendencies_0m(
            cm0, thp, ᶜρ⁰, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜΦ, dt,
        )
    else
        # Evaluate over quadrature points.
        (; ᶜT′T′, ᶜq′q′, ᶜcorr_Tq) = p.precomputed
        @. ᶜmp_tendency⁰ = microphysics_tendencies_0m(
            $(sgs_quad), cm0, thp, ᶜρ⁰, ᶜT⁰, ᶜq_tot_nonneg⁰,
            ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜΦ, dt,
        )
    end

    # TODO - duplicated with tendency and implicit cache update
    (; ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed

    DataLayouts.foreach_point(
        Y.c, ᶜmp_tendency⁰, ᶜmp_tendencyʲs, ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt,
    ) do Yc, ᶜmp_tendency⁰, ᶜmp_tendencyʲs, ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt
        @. ᶜρ_dq_tot_dt = ᶜmp_tendency⁰.dq_tot_dt * ρa⁰(Yc.ρ, Yc.sgsʲs, tm)
        @. ᶜρ_de_tot_dt = ᶜρ_dq_tot_dt * ᶜmp_tendency⁰.e_tot_hlpr
        for j in 1:n_mass_flux_subdomains(tm)
            @. ᶜρ_dq_tot_dt += ᶜmp_tendencyʲs.:($$j).dq_tot_dt * Yc.sgsʲs.:($$j).ρa
            @. ᶜρ_de_tot_dt +=
                ᶜmp_tendencyʲs.:($$j).dq_tot_dt * Yc.sgsʲs.:($$j).ρa *
                ᶜmp_tendencyʲs.:($$j).e_tot_hlpr
        end
    end
    # Below-cloud evaporation into the environment.
    ᶜρa⁰ = @. lazy(ρa⁰(Y.c.ρ, Y.c.sgsʲs, tm))
    ᶜq_vap⁰ = @. lazy(max(ᶜq_tot_nonneg⁰ - ᶜq_liq⁰ - ᶜq_ice⁰, 0))
    set_precipitation_evaporation_cache!(Y, p, ᶜρ⁰, ᶜρa⁰, ᶜT⁰, ᶜq_vap⁰)

    return nothing
end

###
### 1 Moment Microphysics
###

function set_microphysics_tendency_cache!(
    Y, p, mp1m::NonEquilibriumMicrophysics1M, _,
)
    # Window for the BMT substep averager: `p.dt` under step-fired `cache!`,
    # `p.dtγ` under stage-fired `cache!` (resolved at `AtmosCache` build time).
    # Bulk CM BMT only; the implicit cache is refreshed per Newton iterate
    # by `ensure_1m_tendencies!`.
    dt = mp_averaging_dt(p, p.mp_averaging)
    (; ᶜT, ᶜu, ᶜq_tot_nonneg, ᶜmp_tendency) = p.precomputed

    thp = CAP.thermodynamics_params(p.params)
    cmp = CAP.microphysics_1m_params(p.params)

    ᶜq_lcl = @. lazy(specific(Y.c.ρq_lcl, Y.c.ρ))
    ᶜq_icl = @. lazy(specific(Y.c.ρq_icl, Y.c.ρ))
    ᶜq_rai = @. lazy(specific(Y.c.ρq_rai, Y.c.ρ))
    ᶜq_sno = @. lazy(specific(Y.c.ρq_sno, Y.c.ρ))

    sgs_quad = p.atmos.sgs_quadrature
    nsubs = mp1m.n_substeps
    nsubs_quad = mp1m.n_substeps_quad
    ᶜw_air = @. lazy(w_component(WVec(ᶜu)))
    if not_quadrature(sgs_quad)
        @. ᶜmp_tendency = microphysics_tendencies_1m(
            Y.c.ρ, ᶜq_tot_nonneg, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
            ᶜT, ᶜw_air, cmp, thp, dt, nsubs,
        )
    else
        (; ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, ᶜsgs_moments, ᶜprecip_frac) =
            p.precomputed
        opts = sgs_microphysics_options(p.params)
        @. ᶜmp_tendency = microphysics_tendencies_1m(
            BMT.Microphysics1Moment(), sgs_quad, cmp, thp, Y.c.ρ, ᶜT, ᶜw_air,
            ᶜq_tot_nonneg, ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
            ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜsgs_moments, ᶜα, dt, nsubs_quad,
            TD.liquid_fraction(thp, ᶜT, max(0, ᶜq_lcl), max(0, ᶜq_icl)),
            ᶜq_tot_nonneg - TD.q_vap_saturation(thp, ᶜT, Y.c.ρ),
            ᶜprecip_frac, opts,
        )
    end

    return nothing
end

function set_microphysics_tendency_cache!(
    Y, p, mp1m::NonEquilibriumMicrophysics1M, tm::PrognosticEDMFX,
)
    set_updraft_microphysics_tendency_cache!(Y, p, mp1m, tm)
    set_environment_microphysics_tendency_cache!(Y, p, mp1m, tm)
    return nothing
end

function set_updraft_microphysics_tendency_cache!(
    Y, p, mp1m::NonEquilibriumMicrophysics1M, tm::PrognosticEDMFX,
)
    # Window for the BMT substep averager: `p.dt` under step-fired `cache!`,
    # `p.dtγ` under stage-fired `cache!`. Bulk CM BMT only; the implicit cache
    # is refreshed per Newton iterate by `ensure_1m_tendencies!`.
    dt = mp_averaging_dt(p, p.mp_averaging)
    (; ᶜρʲs, ᶜTʲs, ᶜuʲs, ᶜq_tot_nonnegʲs, ᶜmp_tendencyʲs) = p.precomputed

    thp = CAP.thermodynamics_params(p.params)
    cmp_up = CAP.microphysics_1m_updraft_params(p.params)
    dev = ClimaComms.device(Y.c)
    vcmp, vthp = _fold(dev, cmp_up), _fold(dev, thp)
    nsubs = mp1m.n_substeps

    DataLayouts.foreach_point(
        Y.c,
        ᶜuʲs,
        ᶜmp_tendencyʲs,
        ᶜρʲs,
        ᶜq_tot_nonnegʲs,
        ᶜTʲs,
    ) do Yc, ᶜuʲs, ᶜmp_tendencyʲs, ᶜρʲs, ᶜq_tot_nonnegʲs, ᶜTʲs
        for j in 1:n_mass_flux_subdomains(tm)
            ᶜwʲ_air = @inline @. lazy(w_component(WVec(ᶜuʲs.:($$j))))
            @. ᶜmp_tendencyʲs.:($$j) = microphysics_tendencies_1m(
                ᶜρʲs.:($$j), ᶜq_tot_nonnegʲs.:($$j),
                Yc.sgsʲs.:($$j).q_lcl, Yc.sgsʲs.:($$j).q_icl,
                Yc.sgsʲs.:($$j).q_rai, Yc.sgsʲs.:($$j).q_sno,
                ᶜTʲs.:($$j), ᶜwʲ_air, vcmp, vthp, dt, nsubs,
            )
        end
    end
    return nothing
end

# Write the 1M tendency `ᶜmp_tendency⁰` of the `PrognosticEDMFX` environment,
# with the averaging window of `set_microphysics_tendency_cache!`.
function set_environment_microphysics_tendency_cache!(
    Y, p, mp1m::NonEquilibriumMicrophysics1M, tm::PrognosticEDMFX,
)
    dt = mp_averaging_dt(p, p.mp_averaging)
    thp = CAP.thermodynamics_params(p.params)
    cmp = CAP.microphysics_1m_params(p.params)
    set_environment_1m_tendency!(
        p.precomputed.ᶜmp_tendency⁰, Y, p, tm, cmp, thp, dt,
        mp1m.n_substeps, mp1m.n_substeps_quad, (),
    )
    return nothing
end

###
### 2-moment + P3 microphysics
###

function set_microphysics_tendency_cache!(
    Y, p, ::NonEquilibriumMicrophysics2M, _,
)
    (; dt) = p
    (; ᶜT, ᶜp, ᶜu, ᶜq_tot_nonneg, ᶜmp_tendency) = p.precomputed

    # get thermodynamics and microphysics params
    cmp = CAP.microphysics_2m_params(p.params)
    thp = CAP.thermodynamics_params(p.params)

    # Get specific quantities
    ᶜq_lcl = @. lazy(specific(Y.c.ρq_lcl, Y.c.ρ))
    ᶜq_rai = @. lazy(specific(Y.c.ρq_rai, Y.c.ρ))
    ᶜn_lcl = @. lazy(specific(Y.c.ρn_lcl, Y.c.ρ))
    ᶜn_rai = @. lazy(specific(Y.c.ρn_rai, Y.c.ρ))

    # Grid mean or quadrature sum over the SGS fluctuations
    # (writes into pre-allocated ᶜmp_tendency to avoid NamedTuple allocation)
    # TODO - looks like only grid-mean version is implemented now
    sgs_quad = something(p.atmos.sgs_quadrature, GridMeanSGS())
    @. ᶜmp_tendency = microphysics_tendencies_quadrature_2m(
        sgs_quad, cmp, thp, Y.c.ρ, ᶜT,
        ᶜq_tot_nonneg, ᶜq_lcl, ᶜn_lcl, ᶜq_rai, ᶜn_rai,
    )
    # Apply the limiter
    apply_2m_tendency_limits!(
        ᶜmp_tendency, p.atmos.microphysics_tendency_timestepping,
        ᶜq_lcl, ᶜn_lcl, ᶜq_rai, ᶜn_rai, dt,
    )
    #TODO - implement cold processes via P3
    @. ᶜmp_tendency.dq_ice_dt = 0
    @. ᶜmp_tendency.dq_rim_dt = 0
    @. ᶜmp_tendency.db_rim_dt = 0

    # Aerosol activation based on ARG 2000. Requires prescribed aerosols.
    # TODO - should be part of BMT
    # TODO - also only acting on grid mean
    if hasproperty(p, :tracers) &&
       hasproperty(p.tracers, :prescribed_aerosols_field)

        # Get aerosol parameters and vertical velocity
        pap = p.params.prescribed_aerosol_params
        acp = CAP.microphysics_cloud_params(p.params).activation
        ᶜw = @. lazy(w_component(WVec(ᶜu)))

        # Get prescribed aerosol concentrations
        seasalt_num = p.scratch.ᶜtemp_scalar
        seasalt_mean_radius = p.scratch.ᶜtemp_scalar_2
        sulfate_num = p.scratch.ᶜtemp_scalar_3
        compute_prescribed_aerosol_properties!(
            seasalt_num, seasalt_mean_radius, sulfate_num,
            p.tracers.prescribed_aerosols_field, pap,
        )
        # Compute aerosol activation
        @. ᶜmp_tendency.dn_lcl_dt +=
            aerosol_activation_sources(
                acp, seasalt_num, seasalt_mean_radius, sulfate_num,
                specific(Y.c.ρq_tot, Y.c.ρ),
                specific(Y.c.ρq_lcl + Y.c.ρq_rai, Y.c.ρ),
                specific(Y.c.ρq_icl + Y.c.ρq_sno, Y.c.ρ),
                specific(Y.c.ρn_lcl + Y.c.ρn_rai, Y.c.ρ),
                Y.c.ρ, ᶜw, cmp, thp, ᶜT, ᶜp, dt, (pap,),
            )
    end
    return nothing
end

function set_microphysics_tendency_cache!(
    Y, p, ::NonEquilibriumMicrophysics2M, tm::PrognosticEDMFX,
)
    (; dt) = p
    thp = CAP.thermodynamics_params(p.params)
    cm2p = CAP.microphysics_2m_params(p.params)
    acp = CAP.microphysics_cloud_params(p.params).activation
    pap = p.params.prescribed_aerosol_params


    (; ᶜρʲs, ᶜTʲs, ᶜuʲs, ᶜq_tot_nonnegʲs) = p.precomputed
    (; ᶜu⁰, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    (; ᶜmp_tendency⁰, ᶜmp_tendencyʲs) = p.precomputed

    # Get prescribed aerosol concentrations
    seasalt_num = p.scratch.ᶜtemp_scalar_3
    seasalt_mean_radius = p.scratch.ᶜtemp_scalar_4
    sulfate_num = p.scratch.ᶜtemp_scalar_5
    if hasproperty(p, :tracers) &&
       hasproperty(p.tracers, :prescribed_aerosols_field)
        compute_prescribed_aerosol_properties!(
            seasalt_num, seasalt_mean_radius, sulfate_num,
            p.tracers.prescribed_aerosols_field, pap,
        )
    else
        @. seasalt_num = 0
        @. seasalt_mean_radius = 0
        @. sulfate_num = 0
    end

    ### Updraft contribution
    (; microphysics_tendency_timestepping) = p.atmos
    DataLayouts.foreach_point(
        ᶜmp_tendencyʲs, Y.c, ᶜρʲs, ᶜq_tot_nonnegʲs, ᶜTʲs,
    ) do ᶜmp_tendencyʲs, Yc, ᶜρʲs, ᶜq_tot_nonnegʲs, ᶜTʲs
        for j in 1:n_mass_flux_subdomains(tm)
            # Microphysics
            compute_2m_precipitation_tendencies!(
                ᶜmp_tendencyʲs.:($j), ᶜρʲs.:($j), ᶜq_tot_nonnegʲs.:($j),
                Yc.sgsʲs.:($j).q_lcl, Yc.sgsʲs.:($j).n_lcl,
                Yc.sgsʲs.:($j).q_rai, Yc.sgsʲs.:($j).n_rai,
                ᶜTʲs.:($j), dt, cm2p, thp, microphysics_tendency_timestepping,
            )
            #ᶜmp_tendencyʲs.:($j).dq_ice_dt = 0
            #ᶜmp_tendencyʲs.:($j).dq_rim_dt = 0
            #ᶜmp_tendencyʲs.:($j).db_rim_dt = 0
        end
    end
    # Aerosol activation
    DataLayouts.foreach_point(
        ᶜmp_tendencyʲs, Y.c, ᶜρʲs, ᶜq_tot_nonnegʲs, ᶜTʲs, ᶜuʲs, ᶜp, seasalt_num,
        seasalt_mean_radius, sulfate_num,
    ) do ᶜmp_tendencyʲs, Yc, ᶜρʲs, ᶜq_tot_nonnegʲs, ᶜTʲs, ᶜuʲs, ᶜp, seasalt_num,
    seasalt_mean_radius, sulfate_num
        for j in 1:n_mass_flux_subdomains(tm)
            ᶜwʲ = @inline @. lazy(max(0, w_component(WVec(ᶜuʲs.:($$j)))))
            @. ᶜmp_tendencyʲs.:($$j).dn_lcl_dt += aerosol_activation_sources(
                acp, seasalt_num, seasalt_mean_radius, sulfate_num,
                ᶜq_tot_nonnegʲs.:($$j),
                Yc.sgsʲs.:($$j).q_lcl + Yc.sgsʲs.:($$j).q_rai,
                Yc.sgsʲs.:($$j).q_icl,
                Yc.sgsʲs.:($$j).n_lcl + Yc.sgsʲs.:($$j).n_rai,
                ᶜρʲs.:($$j), ᶜwʲ, cm2p, thp, ᶜTʲs.:($$j), ᶜp, dt, (pap,),
            )
        end
    end

    ### Environment contribution
    ᶜn_lcl⁰ = ᶜspecific_env_value(@name(n_lcl), Y, p)
    ᶜn_rai⁰ = ᶜspecific_env_value(@name(n_rai), Y, p)
    ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), Y, p)
    ᶜq_rai⁰ = ᶜspecific_env_value(@name(q_rai), Y, p)
    ᶜq_icl⁰ = ᶜspecific_env_value(@name(q_icl), Y, p)
    ᶜq_sno⁰ = ᶜspecific_env_value(@name(q_sno), Y, p)
    eps_FT = eps(eltype(thp))
    ᶜρ⁰ = @. lazy(
        max(
            eps_FT,
            TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
        ),
    )

    # Environment mean or quadrature sum over the SGS fluctuations
    # TODO - looks like only mean version is implemented now
    SG_quad = something(p.atmos.sgs_quadrature, GridMeanSGS())
    @. ᶜmp_tendency⁰ = microphysics_tendencies_quadrature_2m(
        SG_quad, cm2p, thp, ᶜρ⁰, ᶜT⁰, ᶜq_tot_nonneg⁰,
        ᶜq_lcl⁰, ᶜn_lcl⁰, ᶜq_rai⁰, ᶜn_rai⁰,
    )
    # Apply the limiter
    apply_2m_tendency_limits!(
        ᶜmp_tendency⁰, p.atmos.microphysics_tendency_timestepping,
        ᶜq_lcl⁰, ᶜn_lcl⁰, ᶜq_rai⁰, ᶜn_rai⁰, dt,
    )
    #@. ᶜmp_tendency⁰.dq_ice_dt = 0
    #@. ᶜmp_tendency⁰.dq_sno_dt = 0
    # Aerosol activation
    # TODO - make it part of BMT
    # TODO - should be included in limiting
    ᶜw⁰ = @. lazy(w_component(WVec(ᶜu⁰)))
    @. ᶜmp_tendency⁰.dn_lcl_dt += aerosol_activation_sources(
        acp, seasalt_num, seasalt_mean_radius, sulfate_num, ᶜq_tot_nonneg⁰,
        ᶜq_lcl⁰ + ᶜq_rai⁰, ᶜq_icl⁰ + ᶜq_sno⁰, ᶜn_lcl⁰ + ᶜn_rai⁰,
        ᶜρ⁰, ᶜw⁰, cm2p, thp, ᶜT⁰, ᶜp, dt, (pap,),
    )
    return nothing
end
function set_microphysics_tendency_cache!(
    Y, p, ::NonEquilibriumMicrophysics2MP3, _,
)
    (; dt) = p
    (; ᶜT, ᶜmp_tendency, ᶜScoll) = p.precomputed

    # get thermodynamics and microphysics params
    params_2mp3 = CAP.microphysics_2mp3_params(p.params)
    thp = CAP.thermodynamics_params(p.params)

    # Get specific quantities (warm rain)
    ᶜq_lcl = @. lazy(specific(Y.c.ρq_lcl, Y.c.ρ))
    ᶜq_rai = @. lazy(specific(Y.c.ρq_rai, Y.c.ρ))
    ᶜn_lcl = @. lazy(specific(Y.c.ρn_lcl, Y.c.ρ))
    ᶜn_rai = @. lazy(specific(Y.c.ρn_rai, Y.c.ρ))
    # Get specific quantities (P3 ice)
    ᶜq_icl = @. lazy(specific(Y.c.ρq_icl, Y.c.ρ))
    ᶜn_ice = @. lazy(specific(Y.c.ρn_ice, Y.c.ρ))
    ᶜq_rim = @. lazy(specific(Y.c.ρq_rim, Y.c.ρ))
    ᶜb_rim = @. lazy(specific(Y.c.ρb_rim, Y.c.ρ))

    # Compute microphysics tendency
    # TODO - looks like aerosol activation is missing
    @. ᶜmp_tendency = BMT.bulk_microphysics_tendencies(
        BMT.Microphysics2Moment(), params_2mp3, thp, Y.c.ρ, ᶜT,
        ᶜq_lcl, ᶜn_lcl, ᶜq_rai, ᶜn_rai, ᶜq_icl, ᶜn_ice, ᶜq_rim, ᶜb_rim,
    )
    # Apply coupled limiting directly
    ᶜf_liq = @. lazy(
        coupled_sink_limit_factor(
            ᶜmp_tendency.dq_lcl_dt, ᶜmp_tendency.dn_lcl_dt, ᶜq_lcl, ᶜn_lcl, dt,
        ),
    )
    ᶜf_rai = @. lazy(
        coupled_sink_limit_factor(
            ᶜmp_tendency.dq_rai_dt, ᶜmp_tendency.dn_rai_dt, ᶜq_rai, ᶜn_rai, dt,
        ),
    )
    @. ᶜmp_tendency.dq_lcl_dt *= ᶜf_liq
    @. ᶜmp_tendency.dn_lcl_dt *= ᶜf_liq
    @. ᶜmp_tendency.dq_rai_dt *= ᶜf_rai
    @. ᶜmp_tendency.dn_rai_dt *= ᶜf_rai
    # TODO - unify the P3 logic with mp_tendency
    @. ᶜScoll.dq_rim_dt = ᶜmp_tendency.dq_rim_dt
    @. ᶜScoll.db_rim_dt = ᶜmp_tendency.db_rim_dt
    # TODO - snow not used in P3 (ice encompasses all frozen hydrometeors)
    # Fix the structure of the named tuple
    @. ᶜmp_tendency.dq_sno_dt = 0
    return nothing
end

"""
    set_precipitation_surface_fluxes!(Y, p, microphysics_model)

Compute the surface fluxes of rain and snow and the column-integrated
precipitation energy tendency. Returns `nothing`.

Mutates `p.precomputed.surface_rain_flux` and `p.precomputed.surface_snow_flux`
[kg/m²/s], and `p.precomputed.col_integrated_precip_energy_tendency` [W/m²]. The
sign convention is upward-positive, so all three are negative when precipitation
reaches the surface.

Dispatch on `microphysics_model`:

  - `EquilibriumMicrophysics0M`: the fluxes are column integrals of the
    density-weighted `q_tot` sink `ᶜρ_dq_tot_dt` plus the below-cloud
    evaporation `ᶜprecip_evap`, partitioned into rain and snow by the freezing
    temperature; the energy tendency is the column integral of
    `ᶜρ_de_tot_dt` plus the evaporation energy `ᶜprecip_evap.ρe_evap_rai` and
    `ᶜprecip_evap.ρe_evap_sno`. The evaporated water returns the energy it was
    removed from the air with, so the energy tendency is that of the water
    reaching the surface and is zero (to roundoff) when all precipitation
    evaporates. Per column, the evaporation of rain (snow), its water and
    energy alike, is rescaled by `precip_evap_scale_rai` (`_sno`), the factor
    that limits it to the rain (snow) produced in the column, so the surface
    fluxes are never upward (non-positive); the microphysics tendency applies
    the same factors (they fall below 1 mainly when the production is
    refreshed in Newton iterations while the evaporation stays frozen).
  - `NonEquilibriumMicrophysics1M` and `NonEquilibriumMicrophysics2M`: when all
    implicit stages of the current step have been accumulated
    (`precip_stage_idx[] == n_imp_stages` and `!reproducible_restart`;
    `reproducible_restart` skips the copy because the scratch accumulators are
    not persisted in restart files), copies the stage-weighted bottom-face
    sedimentation fluxes from `p.scratch`. Otherwise, the fluxes are evaluated
    at the bottom cell face from the level-1 specific humidities and terminal
    velocities (`ᶜwᵣ`, `ᶜwₛ`, `ᶜwₗ`, `ᶜwᵢ`), with a Jacobian-weighted
    extrapolation of density to the surface. Because
    `reset_precip_stage_accumulator!` (called from `initialize_imp!`, which
    runs only for implicit stages) resets `precip_stage_idx` to `0` at the
    first implicit stage's entry and marks the stage pending;
    `accumulate_stage_precipitation_surface_fluxes!` samples the first `cache!`
    call of a pending stage and advances the counter, and skips every other
    `cache!` call (build_cache, init, explicit-diagonal stages, end of step,
    callbacks). Only after all implicit stages have been accumulated does the
    guard check pass and the weighted sum is used; before the first step,
    `seed_precip_stage_accumulator!` sets the counter and the accumulators to
    the pointwise fluxes of the initial state, so the check passes with those.
  - `NonEquilibriumMicrophysics2MP3`: delegates to the 2M method; `ρn_ice`,
    `ρq_rim`, and `ρb_rim` are not yet accounted for.
  - Default: no-op.

Must be called after `set_microphysics_tendency_cache!` (0M needs the column
`q_tot` sink) and after `set_precipitation_velocities!` (1M/2M need the terminal
velocities).
"""
set_precipitation_surface_fluxes!(Y, p, _) = nothing
function set_precipitation_surface_fluxes!(
    Y,
    p,
    microphysics_model::EquilibriumMicrophysics0M,
)
    (; ᶜT) = p.precomputed
    (; ᶜρ_dq_tot_dt, ᶜρ_de_tot_dt) = p.precomputed
    (; surface_rain_flux, surface_snow_flux) = p.precomputed
    (; col_integrated_precip_energy_tendency) = p.precomputed

    (; ᶜprecip_evap, precip_evap_scale_rai, precip_evap_scale_sno) =
        p.precomputed
    (; col_integrated_precip_evap_rai, col_integrated_precip_evap_sno) =
        p.precomputed

    thermo_params = CAP.thermodynamics_params(p.params)
    T_freeze = TD.Parameters.T_freeze(thermo_params)
    FT = eltype(p.params)
    ᶜ3d_rain = @. lazy(ifelse(ᶜT >= T_freeze, ᶜρ_dq_tot_dt, FT(0)))
    ᶜ3d_snow = @. lazy(ifelse(ᶜT < T_freeze, ᶜρ_dq_tot_dt, FT(0)))
    # surface precipitation fluxes in cache for coupler's use
    Operators.column_integral_definite!(surface_rain_flux, ᶜ3d_rain)
    Operators.column_integral_definite!(surface_snow_flux, ᶜ3d_snow)
    @. precip_evap_scale_rai = precipitation_evaporation_scale(
        surface_rain_flux, col_integrated_precip_evap_rai,
    )
    @. precip_evap_scale_sno = precipitation_evaporation_scale(
        surface_snow_flux, col_integrated_precip_evap_sno,
    )
    @. surface_rain_flux += min(
        col_integrated_precip_evap_rai,
        max(-surface_rain_flux, 0),
    )
    @. surface_snow_flux += min(
        col_integrated_precip_evap_sno,
        max(-surface_snow_flux, 0),
    )
    # total column energy source for surface energy balance
    ᶜ3d_energy = @. lazy(
        ᶜρ_de_tot_dt +
        (
            precip_evap_scale_rai * ᶜprecip_evap.ρe_evap_rai +
            precip_evap_scale_sno * ᶜprecip_evap.ρe_evap_sno
        ),
    )
    Operators.column_integral_definite!(
        col_integrated_precip_energy_tendency,
        ᶜ3d_energy,
    )
    return nothing
end

"""
    precipitation_evaporation_scale(sfc_flux, col_evap)

Factor in `[0, 1]` that limits the column-integrated evaporation `col_evap` of
one precipitation phase to the column-integrated production of that phase,
`-sfc_flux` (`sfc_flux` is the upward-positive surface flux without
evaporation).
"""
function precipitation_evaporation_scale(sfc_flux, col_evap)
    production = max(-sfc_flux, zero(sfc_flux))
    return ifelse(col_evap > production, production / col_evap, one(sfc_flux))
end

"""
    seed_precip_stage_accumulator!(p)

Make a freshly built cache look like the cache at a step boundary: copy the
surface precipitation fluxes of the initial state (`p.precomputed`, evaluated
pointwise by the initial `set_precomputed_quantities!` call) into the
stage-weighted accumulators and set `p.scratch.precip_stage_idx[]` to
`n_imp_stages`, the value it holds at the end of every step. The accumulators
then hold the fluxes of the last completed step, which at the initial time are
the fluxes of the initial state, so every `cache!` call before the first
implicit stage gives the same surface fluxes as the pointwise evaluation, and
the first implicit stage resets the counter as usual. A checkpoint, which is
taken at a step boundary, then holds the same counter as a freshly built cache,
so a restart that checks the counter for consistency (as ClimaCoupler does)
accepts it, and the restored accumulators give the surface fluxes of the
checkpointed step. Called once by `build_cache`; a no-op when the accumulator is
not active.
"""
function seed_precip_stage_accumulator!(p)
    has_precip_stage_accumulator(p) || return nothing
    (; surface_rain_flux, surface_snow_flux, col_integrated_precip_energy_tendency) =
        p.precomputed
    (;
        surface_rain_flux_accum,
        surface_snow_flux_accum,
        col_integrated_precip_energy_tendency_accum,
    ) = p.scratch
    @. surface_rain_flux_accum = surface_rain_flux
    @. surface_snow_flux_accum = surface_snow_flux
    @. col_integrated_precip_energy_tendency_accum =
        col_integrated_precip_energy_tendency
    p.scratch.precip_stage_idx[] = p.scratch.n_imp_stages
    return nothing
end

@inline _condensate_nt(ρq_lcl, ρq_icl, ρq_rai, ρq_sno) =
    (; ρq_lcl, ρq_icl, ρq_rai, ρq_sno)

function _copy_level1_condensate!(dest, Y)
    sfc_lev(x) =
        Fields.Field(Fields.field_values(Fields.level(x, 1)), axes(dest))
    @. dest = _condensate_nt(
        $(sfc_lev(Y.c.ρq_lcl)),
        $(sfc_lev(Y.c.ρq_icl)),
        $(sfc_lev(Y.c.ρq_rai)),
        $(sfc_lev(Y.c.ρq_sno)),
    )
    return nothing
end

"""
    record_solved_precipitation_condensate!(Y, p)
    solved_precipitation_condensate(Y, p)

The level-1 condensate masses `ρq_lcl`, `ρq_icl`, `ρq_rai`, and `ρq_sno` of the
Newton-solved stage value `U*`, at which the stage surface precipitation is
evaluated (`accumulate_stage_precipitation_surface_fluxes!` and
`add_stage_slab_precipitation_increment!`).

`ClimaTimeSteppers` calls `constrain_state!` between the Newton solve and the
`cache!` call that samples the stage, and
`enforce_grid_mean_microphysics_constraints!` there clips the condensate to
non-negative values without changing `ρq_tot`. The atmosphere's stage water and
energy loss is that of the unclipped condensate, so the constraint records it
first with `record_solved_precipitation_condensate!`, which acts only while an
implicit stage is open (`precip_stage_pending`). Every residual evaluation
(`record_stage_precipitation_linearization!`) marks the record stale, so a value
recorded by the constraint at the start of the stage is never used.
`solved_precipitation_condensate` returns the record, first filling it from the
current state when no constraint has recorded it since the last residual
evaluation.
"""
function record_solved_precipitation_condensate!(Y, p)
    (
        eltype(Y) === eltype(p.params) &&
        has_precip_stage_accumulator(p) &&
        p.scratch.precip_stage_pending[] &&
        MatrixFields.has_field(Y.c, @name(ρq_lcl)) &&
        MatrixFields.has_field(Y.c, @name(ρq_icl)) &&
        MatrixFields.has_field(Y.c, @name(ρq_rai)) &&
        MatrixFields.has_field(Y.c, @name(ρq_sno))
    ) || return nothing
    _copy_level1_condensate!(p.scratch.sfc_precip_solved_condensate, Y)
    p.scratch.precip_solved_condensate_recorded[] = true
    return nothing
end
function solved_precipitation_condensate(Y, p)
    (; sfc_precip_solved_condensate, precip_solved_condensate_recorded) =
        p.scratch
    if !precip_solved_condensate_recorded[]
        _copy_level1_condensate!(sfc_precip_solved_condensate, Y)
        precip_solved_condensate_recorded[] = true
    end
    return sfc_precip_solved_condensate
end

"""
    accumulate_stage_precipitation_surface_fluxes!(Y, p, microphysics_model)

Accumulate the stage-weighted bottom-face sedimentation fluxes of rain, snow,
and precipitation energy for the current IMEX implicit stage at the
Newton-solved state `Y = U*`. Called from `set_precomputed_quantities!`; only
the first call after `initialize_implicit_stage_problem!` sets
`p.scratch.precip_stage_pending[]` samples the stage, and it clears the flag and
advances `p.scratch.precip_stage_idx[]`. Evaluates the flux the atmosphere's
bottom cell loses in the stage, `F(U^g) + w_jac (ρq* − ρq^g)` linearized at the
last Newton iterate `U^g` (`record_stage_precipitation_linearization!`), rather
than `F(U*)`, so the accumulated surface fluxes close the column water and
energy budgets. For a `SlabOceanTemperature` surface, also adds the slab's share
of the stage that the Newton solve leaves out
(`add_stage_slab_precipitation_increment!`).

The accumulator covers the four mass species `ρq_lcl`, `ρq_icl`, `ρq_rai`, and
`ρq_sno`, which the 1M, 2M, and 2MP3 states all include; a state missing any of
them falls back to the pointwise surface flux of
`set_precipitation_surface_fluxes!`. The P3 rime variables `ρq_rim` and
`ρb_rim` and the number concentrations have no mass or energy flux here.
"""
accumulate_stage_precipitation_surface_fluxes!(Y, p, _) = nothing
function accumulate_stage_precipitation_surface_fluxes!(
    Y,
    p,
    ::Union{
        NonEquilibriumMicrophysics1M,
        NonEquilibriumMicrophysics2M,
        NonEquilibriumMicrophysics2MP3,
    },
)
    (
        eltype(Y) === eltype(p.params) &&
        has_precip_stage_accumulator(p) &&
        MatrixFields.has_field(Y.c, @name(ρq_lcl)) &&
        MatrixFields.has_field(Y.c, @name(ρq_icl)) &&
        MatrixFields.has_field(Y.c, @name(ρq_rai)) &&
        MatrixFields.has_field(Y.c, @name(ρq_sno))
    ) || return nothing
    # Sample only the first cache! call after `initialize_implicit_stage_problem!`
    # opened an implicit stage, which is the call at the Newton-solved stage
    # value (or, at the last stage of an FSAL tableau, the end-of-step call at
    # the same state). Calls from build_cache, CTS.init, explicit-diagonal
    # stages, the end of a non-FSAL step, and callbacks find no open stage.
    (; precip_stage_pending) = p.scratch
    precip_stage_pending[] || return nothing
    precip_stage_pending[] = false

    (;
        b_imp_stages,
        n_imp_stages,
        precip_stage_idx,
        surface_rain_flux_accum,
        surface_snow_flux_accum,
        col_integrated_precip_energy_tendency_accum,
    ) = p.scratch
    idx = precip_stage_idx[]
    idx >= n_imp_stages && return nothing
    k = idx + 1
    precip_stage_idx[] = k
    b_k = b_imp_stages[k]

    lin = p.scratch.sfc_precip_lin_state
    # The condensate of the solved stage, before the post-Newton clip.
    solved = solved_precipitation_condensate(Y, p)
    int_ρq_lcl = solved.ρq_lcl
    int_ρq_icl = solved.ρq_icl
    int_ρq_rai = solved.ρq_rai
    int_ρq_sno = solved.ρq_sno

    f_lcl = @. lazy(lin.f_guess_lcl + lin.w_lcl_jac * (int_ρq_lcl - lin.ρq_lcl_guess))
    f_icl = @. lazy(lin.f_guess_icl + lin.w_icl_jac * (int_ρq_icl - lin.ρq_icl_guess))
    f_rai = @. lazy(lin.f_guess_rai + lin.w_rai_jac * (int_ρq_rai - lin.ρq_rai_guess))
    f_sno = @. lazy(lin.f_guess_sno + lin.w_sno_jac * (int_ρq_sno - lin.ρq_sno_guess))
    f_rain = @. lazy(f_rai + f_lcl)
    f_snow = @. lazy(f_sno + f_icl)
    f_energy = @. lazy(
        lin.f_e_sgs + f_rai * lin.e_rai + f_lcl * lin.e_lcl + f_sno * lin.e_sno +
        f_icl * lin.e_icl,
    )

    if k == 1
        @. surface_rain_flux_accum = b_k * f_rain
        @. surface_snow_flux_accum = b_k * f_snow
        @. col_integrated_precip_energy_tendency_accum = b_k * f_energy
    else
        @. surface_rain_flux_accum += b_k * f_rain
        @. surface_snow_flux_accum += b_k * f_snow
        @. col_integrated_precip_energy_tendency_accum += b_k * f_energy
    end
    add_stage_slab_precipitation_increment!(Y, p, p.atmos.surface.temperature)
    return nothing
end

function set_precipitation_surface_fluxes!(
    Y,
    p,
    microphysics_model::Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M},
)
    (; surface_rain_flux, surface_snow_flux) = p.precomputed
    (; col_integrated_precip_energy_tendency) = p.precomputed
    if eltype(Y) === eltype(p.params) &&
       has_precip_stage_accumulator(p) &&
       !p.atmos.numerics.reproducible_restart &&
       p.scratch.precip_stage_idx[] == p.scratch.n_imp_stages
        @. surface_rain_flux = p.scratch.surface_rain_flux_accum
        @. surface_snow_flux = p.scratch.surface_snow_flux_accum
        @. col_integrated_precip_energy_tendency =
            p.scratch.col_integrated_precip_energy_tendency_accum
        return nothing
    end
    (; ᶜwᵣ, ᶜwₛ, ᶜwₗ, ᶜwᵢ, ᶜwₕhₜ) = p.precomputed
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    sfc_J = Fields.level(ᶠJ, Fields.half)
    sfc_space = axes(sfc_J)

    # Jacobian-weighted extrapolation from interior to surface, consistent with
    # the reconstruction of density on cell faces, ᶠρ = ᶠinterp(Y.c.ρ * ᶜJ) / ᶠJ
    sfc_lev(x) =
        Fields.Field(Fields.field_values(Fields.level(x, 1)), sfc_space)
    int_J = sfc_lev(ᶜJ)
    int_ρ = sfc_lev(Y.c.ρ)
    int_ρq_rai = sfc_lev(Y.c.ρq_rai)
    int_ρq_sno = sfc_lev(Y.c.ρq_sno)
    int_ρq_lcl = sfc_lev(Y.c.ρq_lcl)
    int_ρq_icl = sfc_lev(Y.c.ρq_icl)
    sfc_wᵣ = sfc_lev(ᶜwᵣ)
    sfc_wₛ = sfc_lev(ᶜwₛ)
    sfc_wₗ = sfc_lev(ᶜwₗ)
    sfc_wᵢ = sfc_lev(ᶜwᵢ)
    sfc_wₕhₜ = sfc_lev(ᶜwₕhₜ.components.data.:1)
    sfc_ρ = @. lazy(int_ρ * int_J / sfc_J)

    @. surface_rain_flux =
        sfc_ρ * (
            max(specific(int_ρq_rai, int_ρ), zero(int_ρ)) * (-sfc_wᵣ) +
            max(specific(int_ρq_lcl, int_ρ), zero(int_ρ)) * (-sfc_wₗ)
        )
    @. surface_snow_flux =
        sfc_ρ * (
            max(specific(int_ρq_sno, int_ρ), zero(int_ρ)) * (-sfc_wₛ) +
            max(specific(int_ρq_icl, int_ρ), zero(int_ρ)) * (-sfc_wᵢ)
        )
    @. col_integrated_precip_energy_tendency = sfc_ρ * (-sfc_wₕhₜ)

    return nothing
end

function set_precipitation_surface_fluxes!(
    Y,
    p,
    ::NonEquilibriumMicrophysics2MP3,
)
    set_precipitation_surface_fluxes!(Y, p, NonEquilibriumMicrophysics2M())
    # TODO: Figure out what to do for ρn_ice, ρq_rim, ρb_rim
end

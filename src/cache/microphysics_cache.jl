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
    return @. lazy(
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
Base.@assume_effects :foldable ϵ_numerics(FT) = cbrt(floatmin(FT))

"""
    running_column_max(ᶜw)

A temporary of a column loop that holds the running maximum of the column `ᶜw`
over the levels at and above each cell `i` (`max_{j ≥ i} ᶜw[j]`), from one
top-down sweep of `Operators.column_accumulate!`. At the top this is just
`ᶜw[top]`; at the bottom it is the full column max. Used by the implicit
sedimentation Jacobian (`update_sedimentation_jacobian!`,
`update_sgs_advection_jacobian!`) and `updraft_sedimentation_rate!` as a cheap
overestimate of the upwind-donor rain velocity that stays nonzero wherever rain
exists anywhere above the current cell — enough to keep the receiver-cell
super-diagonal from collapsing without the cost of a second sweep to flatten the
result to a true scalar column max.
"""
@inline function running_column_max(ᶜw)
    ᶜw_max = register_copy(ᶜw)
    Operators.column_accumulate!(max, ᶜw_max, ᶜw; reverse = true)
    return ᶜw_max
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
zeroes `sfc_wₕhₜ`. Returns `nothing`.

Mutates in `p.precomputed`: the velocity fields available for the scheme (`ᶜwₗ`,
`ᶜwᵢ`, `ᶜwᵣ`, `ᶜwₛ`, plus number-weighted `ᶜwₙₗ`/`ᶜwₙᵣ` for 2M and `ᶜwnᵢ`
for P3 ice) and the precipitation energy flux per unit mass in the bottom cell,
`sfc_wₕhₜ` (`set_bottom_precipitation_energy_flux!`), from which
`set_precipitation_surface_fluxes!` computes the surface energy flux for the 1M
and 2M schemes.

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
    (; sfc_wₕhₜ) = p.precomputed
    @. sfc_wₕhₜ = 0
    return nothing
end

"""
    set_bottom_precipitation_energy_flux!(sfc_wₕhₜ, ᶜρwₕhₜ, ᶜρ)

Write the precipitation energy flux per unit mass in the bottom cell,
`ρwₕhₜ / ρ` at level 1, into the level field `sfc_wₕhₜ`.
"""
@inline function set_bottom_precipitation_energy_flux!(sfc_wₕhₜ, ᶜρwₕhₜ, ᶜρ)
    sfc_ρwₕhₜ = Fields.level(ᶜρwₕhₜ, 1)
    sfc_ρ = Fields.level(ᶜρ, 1)
    @. sfc_wₕhₜ = sfc_ρwₕhₜ / sfc_ρ
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics1M,
    _,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, sfc_wₕhₜ, ᶜT, ᶜu, ᶜcloud_fraction) = p.precomputed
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

    # scratch for adding energy fluxes over subdomains
    ᶜρwₕhₜ = p.scratch.ᶜtemp_scalar
    @. ᶜρwₕhₜ = 0

    terminal_velocity_function(name, ρ, q) = terminal_velocity(
        microphysics_model,
        velocity_mode(atmos, name),
        name,
        params,
        cmc,
        cmp,
        ρ,
        q,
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
            @. ᶜw = terminal_velocity_function(
                χ_name,
                ᶜρ,
                incloud_specific_humidity(ᶜρχ / ᶜρ, ᶜcloud_fraction, cf_floor),
            )
        elseif shaft_placement && on_precip_shaft(χ_name)
            (; ᶜprecip_frac) = p.precomputed
            @. ᶜw = shaft_terminal_velocity_function(
                χ_name, ᶜρ, ᶜρχ / ᶜρ, ᶜprecip_frac,
            )
        else
            @. ᶜw = terminal_velocity_function(χ_name, ᶜρ, max(zero(ᶜρ), ᶜρχ / ᶜρ))
        end

        # The energy flux carries the same clamped mass as the sedimentation
        # flux in `implicit_vertical_advection_tendency!`, so a negative cell
        # moves neither water nor energy.
        @. ᶜρwₕhₜ +=
            ᶜw *
            max(zero(ᶜρ), ᶜρχ) *
            (e_int_func(thp, ᶜT) + ᶜΦ + $(Kin(ᶜw, ᶜu)))
    end

    set_bottom_precipitation_energy_flux!(sfc_wₕhₜ, ᶜρwₕhₜ, ᶜρ)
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
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, sfc_wₕhₜ) = p.precomputed
    (; ᶜwₗʲs, ᶜwᵢʲs, ᶜwᵣʲs, ᶜwₛʲs, ᶜTʲs, ᶜρʲs, ᶜcloud_fraction⁰) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
    ᶜu⁰ = ᶜenv_velocity(Y, p)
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
    draft_indices = StaticOneTo(n_mass_flux_subdomains(turbconv_model))

    terminal_velocity_function(name, ρ, q) = terminal_velocity(
        microphysics_model,
        velocity_mode(water, name),
        name,
        params,
        cmc,
        cmp,
        ρ,
        q,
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
    # The sedimentation fluxes `ρχ w` of the environment, whose velocities are
    # evaluated only where the environment holds the species
    env_flux(name, ρχ, ρ, q) =
        ρχ <= 0 ? zero(ρχ) : ρχ * terminal_velocity_function(name, ρ, q)
    env_shaft_flux(name, ρχ, ρ, q, a_p) =
        ρχ <= 0 ? zero(ρχ) : ρχ * shaft_terminal_velocity_function(name, ρ, q, a_p)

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
        ((ᶜwₗ, ᶜwₗʲs), (ᶜwᵢ, ᶜwᵢʲs), (ᶜwᵣ, ᶜwᵣʲs), (ᶜwₛ, ᶜwₛʲs)), sfc_wₕhₜ,
        Y.c, Y.f, ᶜΦ, ᶜTʲs, ᶜρʲs, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰,
        ᶜcloud_fraction⁰, ᶜa_p,
        ; maxregs = Val(48),
    ) do ᶜw_pairs, sfc_wₕhₜ,
    Yc, Yf, ᶜΦ, ᶜTʲs, ᶜρʲs, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰,
    ᶜcloud_fraction⁰, ᶜa_p
        # (a register copy of the draft temperatures, which the species below read)
        ᶜTʲs_register = register_copy(ᶜTʲs)
        ᶜρ⁰ = @. max(
            eps_FT,
            TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
        )
        ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
        # The SGS weight of the environment
        ᶜweight⁰ = @. sgs_weight_function(ᶜρa⁰ / Yc.ρ, turbconv_model.a_half)
        ᶜρa⁰_pos = @. max(zero(Yc.ρ), ᶜρa⁰)
        ᶜρwₕhₜ = @. zero(Yc.ρ)
        # Velocities in UVW components, converted once for all species
        ᶜuvw⁰ = @. Geometry.UVWVector(ᶜu⁰)
        ᶜuvwʲs = unrolled_map(draft_indices) do j
            @inline
            ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, Yf.sgsʲs.:($j).u₃)
            @. Geometry.UVWVector(ᶜuʲ)
        end

        MatrixFields.unrolled_foreach(
            map(tuple, species_names, ᶜw_pairs),
        ) do ((χ_name, ρχ_name), (ᶜw, ᶜwʲs))
            @inline
            e_int_func = internal_energy_func(χ_name)
            ᶜρχ_gs = MatrixFields.get_field(Yc, ρχ_name)
            ᶜχ⁰ = @. specific_env_value(
                χ_name, ᶜρχ_gs, Yc.ρ, Yc.sgsʲs, ᶜρa⁰, ᶜweight⁰,
            )

            ᶜρa⁰χ⁰ = @. ᶜρa⁰_pos * max(zero(Yc.ρ), ᶜχ⁰)
            ᶜρχ = @. ᶜρa⁰χ⁰
            if use_incloud && is_cloud_condensate(χ_name)
                @. ᶜw = env_flux(
                    χ_name,
                    ᶜρa⁰χ⁰,
                    ᶜρ⁰,
                    incloud_specific_humidity(ᶜχ⁰, ᶜcloud_fraction⁰, cf_floor),
                )
            elseif shaft_placement && on_precip_shaft(χ_name)
                @. ᶜw = env_shaft_flux(χ_name, ᶜρa⁰χ⁰, ᶜρ⁰, ᶜχ⁰, ᶜa_p)
            else
                @. ᶜw = env_flux(χ_name, ᶜρa⁰χ⁰, ᶜρ⁰, max(zero(Yc.ρ), ᶜχ⁰))
            end
            ᶜimplied_env_mass_flux = @. zero(Yc.ρ)

            for j in draft_indices
                ᶜsgsʲ = Yc.sgsʲs.:($j)
                ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                ᶜwʲ = ᶜwʲs.:($j)
                ᶜρʲ = ᶜρʲs.:($j)
                ᶜTʲ = ᶜTʲs_register.:($j)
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

        set_bottom_precipitation_energy_flux!(sfc_wₕhₜ, ᶜρwₕhₜ, Yc.ρ)
    end
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics2M,
    _,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₙₗ, ᶜwₙᵣ, sfc_wₕhₜ, ᶜT, ᶜu) = p.precomputed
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
    ᶜρwₕhₜ = p.scratch.ᶜtemp_scalar
    @. ᶜρwₕhₜ =
        ᶜwₗ * max(zero(Y.c.ρ), Y.c.ρq_lcl) * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₗ, ᶜu))) +
        ᶜwᵢ * max(zero(Y.c.ρ), Y.c.ρq_icl) * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ, ᶜu))) +
        ᶜwᵣ * max(zero(Y.c.ρ), Y.c.ρq_rai) * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵣ, ᶜu))) +
        ᶜwₛ * max(zero(Y.c.ρ), Y.c.ρq_sno) * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₛ, ᶜu)))
    set_bottom_precipitation_energy_flux!(sfc_wₕhₜ, ᶜρwₕhₜ, Y.c.ρ)
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics2M,
    turbconv_model::PrognosticEDMFX,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₙₗ, ᶜwₙᵣ, sfc_wₕhₜ) = p.precomputed
    (; ᶜΦ) = p.core
    (; ᶜwₗʲs, ᶜwᵢʲs, ᶜwᵣʲs, ᶜwₛʲs, ᶜwₙₗʲs, ᶜwₙᵣʲs) = p.precomputed
    (; ᶜp, ᶜρʲs, ᶜTʲs) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
    ᶜu⁰ = ᶜenv_velocity(Y, p)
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

    # Add contributions to energy and total water advection (a column loop: the
    # draft velocities interpolate `u₃` to centers)
    DataLayouts.foreach_column(
        Y.c,
        Y.f,
        ᶜρwₕhₜ,
        ᶜwₗʲs,
        ᶜTʲs,
        ᶜΦ,
        ᶜwᵢʲs,
        ᶜwᵣʲs,
        ᶜwₛʲs,
    ) do Yc, Yf, ᶜρwₕhₜ, ᶜwₗʲs, ᶜTʲs, ᶜΦ, ᶜwᵢʲs, ᶜwᵣʲs, ᶜwₛʲs
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, Yf.sgsʲs.:($j).u₃)
            @. ᶜρwₕhₜ +=
                Yc.sgsʲs.:($$j).ρa * (
                    ᶜwₗʲs.:($$j) *
                    Yc.sgsʲs.:($$j).q_lcl *
                    (Iₗ(thp, ᶜTʲs.:($$j)) + ᶜΦ + $(Kin(ᶜwₗʲs.:($j), ᶜuʲ))) +
                    ᶜwᵢʲs.:($$j) *
                    Yc.sgsʲs.:($$j).q_icl *
                    (Iᵢ(thp, ᶜTʲs.:($$j)) + ᶜΦ + $(Kin(ᶜwᵢʲs.:($j), ᶜuʲ))) +
                    ᶜwᵣʲs.:($$j) *
                    Yc.sgsʲs.:($$j).q_rai *
                    (Iₗ(thp, ᶜTʲs.:($$j)) + ᶜΦ + $(Kin(ᶜwᵣʲs.:($j), ᶜuʲ))) +
                    ᶜwₛʲs.:($$j) *
                    Yc.sgsʲs.:($$j).q_sno *
                    (Iᵢ(thp, ᶜTʲs.:($$j)) + ᶜΦ + $(Kin(ᶜwₛʲs.:($j), ᶜuʲ)))
                )
        end
    end
    set_bottom_precipitation_energy_flux!(sfc_wₕhₜ, ᶜρwₕhₜ, Y.c.ρ)

    return nothing
end
function set_precipitation_velocities!(
    Y, p, ::NonEquilibriumMicrophysics2MP3, _,
)
    ## liquid quantities (2M warm rain)
    (; ᶜwₗ, ᶜwᵣ, ᶜwnₗ, ᶜwnᵣ, sfc_wₕhₜ, ᶜT, ᶜu) = p.precomputed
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
    ᶜρwₕhₜ = p.scratch.ᶜtemp_scalar
    @. ᶜρwₕhₜ =
        ᶜwₗ * ρq_lcl * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwₗ, ᶜu))) +
        ᶜwᵢ * ρq_icl * (Iᵢ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵢ, ᶜu))) +
        ᶜwᵣ * ρq_rai * (Iₗ(thp, ᶜT) + ᶜΦ + $(Kin(ᶜwᵣ, ᶜu)))
    set_bottom_precipitation_energy_flux!(sfc_wₕhₜ, ᶜρwₕhₜ, ρ)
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
                @. lazy(Yc.sgsʲs.:($$j).ρa * ᶜmp_tendencyʲs.:($$j).dq_tot_dt)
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
    explicit_cache_sets_precipitation_velocities(atmos, params)

Whether `set_explicit_precomputed_quantities!` sets the sedimentation velocities
and surface precipitation fluxes of a non-equilibrium scheme, overwriting those of
`update_implicit_microphysics_cache!` before anything reads them: when the
velocities are state-independent or read the cloud or precipitation fraction.
"""
explicit_cache_sets_precipitation_velocities(atmos, params) =
    atmos.microphysics_model isa NonEquilibriumMicrophysics && (
        !state_dependent_precipitation_velocities(atmos) ||
        sedimentation_reads_cloud_fraction(atmos, params) ||
        sedimentation_reads_precip_fraction(atmos, params)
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
    (; ᶜρʲs, ᶜTʲs, ᶜp, ᶜmp_tendency_implicit⁰, ᶜmp_tendency_implicitʲs) =
        p.precomputed
    draft_state = draft_thermo_state_function(p)

    thp = CAP.thermodynamics_params(p.params)
    cmp_i = CAP.microphysics_1m_implicit_params(p.params)
    nsubs = mp1m.n_substeps
    nsubs_quad = mp1m.n_substeps_quad
    mode = BMT.Instantaneous()

    # (a column loop: the draft velocities interpolate `u₃` to centers)
    DataLayouts.foreach_column(
        Y.c, Y.f, ᶜmp_tendency_implicitʲs, ᶜρʲs, ᶜTʲs, p.core.ᶜΦ, ᶜp,
    ) do Yc, Yf, ᶜmp_tendency_implicitʲs, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp
        for j in 1:n_mass_flux_subdomains(tm)
            ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, Yf.sgsʲs.:($j).u₃)
            @. ᶜmp_tendency_implicitʲs.:($$j) = microphysics_tendencies_1m(
                ᶜρʲs.:($$j),
                thermo_q_tot_nonneg(draft_state(Yc.sgsʲs.:($$j), ᶜΦ, ᶜp)),
                Yc.sgsʲs.:($$j).q_lcl, Yc.sgsʲs.:($$j).q_icl,
                Yc.sgsʲs.:($$j).q_rai, Yc.sgsʲs.:($$j).q_sno,
                ᶜTʲs.:($$j), w_component(WVec(ᶜuʲ)), cmp_i, thp, dt, nsubs, mode,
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
    return env_detrained_condensate_fraction(q_c, q_c_eq)
end

"""
    env_detrained_condensate_fraction(q_c, q_c_eq)

`f_neq = clamp((q_c − q_c_eq) / q_c, 0, 1)` for the environment condensate
`q_c ≥ 0` [kg/kg] and its equilibrium value `q_c_eq` [kg/kg], and `0` where
`q_c = 0`. The four-argument method evaluates it at the equilibrium condensate
of the SGS moments (`λ_eq`); the updraft variance fidelity
(`set_updraft_variance_fidelity!`), which runs before the SGS moments are
computed, calls it with `equilibrium_condensate`, the equilibrium condensate
from which `λ_eq` is fitted.
"""
@inline function env_detrained_condensate_fraction(q_c, q_c_eq)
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
draft states of `Y` and `p.precomputed`. The draft velocities are evaluated from
`Y` (`ᶜdraft_velocities`), so point loops cannot read the result.
"""
function ᶜenv_autoconversion_velocity(Y, p, ᶜq_lcl⁰, ᶜq_icl⁰)
    (; ᶜρʲs, ᶜsgs_moments) = p.precomputed
    ᶜu⁰ = ᶜenv_velocity(Y, p)
    # (a lazy field of tuples over the drafts, as `draft_mean_updraft_velocity` reads)
    ᶜuʲs = lazy.(tuple.(ᶜdraft_velocities(Y, p)...))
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

# The vertical velocity [m/s] of a Field that holds either its values or the
# velocities whose vertical components they are.
vertical_air_velocity(ᶜw_or_u) =
    eltype(ᶜw_or_u) <: Real ? ᶜw_or_u : @. lazy(w_component(WVec(ᶜw_or_u)))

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
    # Otherwise, the kernel takes the vertical component of `ᶜu⁰`.
    ᶜw⁰_src = if uses_env_autoconversion_velocity(cmp, p.params)
        ᶜw⁰_mp = p.scratch.ᶜtemp_scalar_7
        ᶜw⁰_mp .= ᶜenv_autoconversion_velocity(Y, p, ᶜq_lcl⁰, ᶜq_icl⁰)
        ᶜw⁰_mp
    else
        ᶜu⁰
    end
    if not_quadrature(sgs_quad)
        ᶜw⁰_air = vertical_air_velocity(ᶜw⁰_src)
        @. ᶜmp_tendency⁰ = microphysics_tendencies_1m(
            ᶜρ⁰, ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
            ᶜT⁰, ᶜw⁰_air, cmp, thp, dt, nsubs, mode_args...,
        )
    else
        (; ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜα, ᶜsgs_moments, ᶜprecip_frac) = p.precomputed
        opts = sgs_microphysics_options(p.params)
        # Slabs rather than points, so that each warp runs the points of one
        # element at two levels, which take the same branches of the quadrature
        # more often than the levels of a column.
        DataLayouts.foreach_slab(
            ᶜmp_tendency⁰, ᶜρ⁰, ᶜT⁰, ᶜw⁰_src, ᶜq_tot_nonneg⁰,
            ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq,
            ᶜsgs_moments, ᶜα, ᶜλ⁰, ᶜmu_S⁰, ᶜprecip_frac,
            ; maxregs = Val(72),
        ) do ᶜmp_tendency⁰, ᶜρ⁰, ᶜT⁰, ᶜw⁰_src, ᶜq_tot_nonneg⁰,
        ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰, ᶜT′T′, ᶜq′q′, ᶜcorr_Tq,
        ᶜsgs_moments, ᶜα, ᶜλ⁰, ᶜmu_S⁰, ᶜprecip_frac
            ᶜw⁰ = vertical_air_velocity(ᶜw⁰_src)
            @. ᶜmp_tendency⁰ = microphysics_tendencies_1m(
                BMT.Microphysics1Moment(), sgs_quad, cmp, thp, ᶜρ⁰, ᶜT⁰, ᶜw⁰,
                ᶜq_tot_nonneg⁰, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜq_rai⁰, ᶜq_sno⁰,
                ᶜT′T′, ᶜq′q′, ᶜcorr_Tq, ᶜsgs_moments, ᶜα, dt, nsubs_quad,
                ᶜλ⁰, ᶜmu_S⁰, ᶜprecip_frac, opts, mode_args...,
            )
        end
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

Reads the draft densities and temperatures (`ᶜρʲs`, `ᶜTʲs`), evaluates the draft
specific humidities from `Y` (`draft_thermo_state`), and reads the environment
state (`ᶜenv_thermo_fields`) and, when quadrature is active, the SGS (co)variances
`ᶜT′T′`, `ᶜq′q′`, and `ᶜsgs_moments`. Uses `p.scratch` fields for the environment inputs.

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
    (; ᶜρʲs, ᶜTʲs) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)

    thp = CAP.thermodynamics_params(p.params)
    cm0 = CAP.microphysics_0m_params(p.params)
    # Updraft (convective) condensate precipitates with its own timescale.
    cm0_up = CMP.Microphysics0MParams(; precip = cm0.precip_updraft)
    draft_state = draft_thermo_state_function(p)
    # The updraft tendency at one point, with the humidities of the draft state
    # `stateʲ` (`draft_thermo_state`).
    updraft_tendency(ρʲ, Tʲ, stateʲ, Φ) = microphysics_tendencies_0m(
        cm0_up, thp, ρʲ, Tʲ, stateʲ.q_tot_nonneg, stateʲ.q_liq, stateʲ.q_ice, Φ, dt,
    )

    DataLayouts.foreach_point(
        ᶜmp_tendencyʲs, Y.c, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp,
    ) do ᶜmp_tendencyʲs, Yc, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp
        for j in 1:n_mass_flux_subdomains(tm)
            # Point-wise evaluation of microphysics tendencies in the updraft
            @. ᶜmp_tendencyʲs.:($$j) = updraft_tendency(
                ᶜρʲs.:($$j), ᶜTʲs.:($$j), draft_state(Yc.sgsʲs.:($$j), ᶜΦ, ᶜp), ᶜΦ,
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

# Temporary switch (not for merging) between the loops of the updraft microphysics:
# :column computes the draft velocities in a column loop, and the other modes read them
# from `set_draft_velocities!` in a slab loop (:slab), a column loop (:column_stored), a
# point loop (:point_stored), each also without its register cap (:slab_nocap,
# :column_nocap, :point_nocap), or broadcasts over whole fields (:broadcast_stored).
# :point_capvar is a point loop with the register cap UPDRAFT_MP_CAP.
const UPDRAFT_MP_MODE = Ref(:slab)
const UPDRAFT_MP_CAP = Ref(64)

function set_updraft_microphysics_tendency_cache!(
    Y, p, mp1m::NonEquilibriumMicrophysics1M, tm::PrognosticEDMFX,
)
    # Window for the BMT substep averager: `p.dt` under step-fired `cache!`,
    # `p.dtγ` under stage-fired `cache!`. Bulk CM BMT only; the implicit cache
    # is refreshed per Newton iterate by `ensure_1m_tendencies!`.
    dt = mp_averaging_dt(p, p.mp_averaging)
    (; ᶜρʲs, ᶜTʲs, ᶜp, ᶜmp_tendencyʲs) = p.precomputed
    draft_state = draft_thermo_state_function(p)

    thp = CAP.thermodynamics_params(p.params)
    cmp = CAP.microphysics_1m_params(p.params)
    nsubs = mp1m.n_substeps

    mode = UPDRAFT_MP_MODE[]
    if mode === :column
        DataLayouts.foreach_column(
            Y.c, Y.f, ᶜmp_tendencyʲs, ᶜρʲs, ᶜTʲs, p.core.ᶜΦ, ᶜp,
            ; maxregs = Val(64),
        ) do Yc, Yf, ᶜmp_tendencyʲs, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp
            for j in 1:n_mass_flux_subdomains(tm)
                ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, Yf.sgsʲs.:($j).u₃)
                @. ᶜmp_tendencyʲs.:($$j) = microphysics_tendencies_1m(
                    ᶜρʲs.:($$j),
                    thermo_q_tot_nonneg(draft_state(Yc.sgsʲs.:($$j), ᶜΦ, ᶜp)),
                    Yc.sgsʲs.:($$j).q_lcl, Yc.sgsʲs.:($$j).q_icl,
                    Yc.sgsʲs.:($$j).q_rai, Yc.sgsʲs.:($$j).q_sno,
                    ᶜTʲs.:($$j), w_component(WVec(ᶜuʲ)), cmp, thp, dt, nsubs,
                )
            end
        end
        return nothing
    end
    ᶜuʲs = set_draft_velocities!(p.scratch.ᶜtemp_C123s, Y, p)
    body(Yc, ᶜuʲs, ᶜmp_tendencyʲs, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp) =
        for j in 1:n_mass_flux_subdomains(tm)
            @. ᶜmp_tendencyʲs.:($$j) = microphysics_tendencies_1m(
                ᶜρʲs.:($$j),
                thermo_q_tot_nonneg(draft_state(Yc.sgsʲs.:($$j), ᶜΦ, ᶜp)),
                Yc.sgsʲs.:($$j).q_lcl, Yc.sgsʲs.:($$j).q_icl,
                Yc.sgsʲs.:($$j).q_rai, Yc.sgsʲs.:($$j).q_sno,
                ᶜTʲs.:($$j), w_component(WVec(ᶜuʲs.:($$j))), cmp, thp, dt, nsubs,
            )
        end
    args = (Y.c, ᶜuʲs, ᶜmp_tendencyʲs, ᶜρʲs, ᶜTʲs, p.core.ᶜΦ, ᶜp)
    if mode === :slab
        DataLayouts.foreach_slab(body, args...; maxregs = Val(64))
    elseif mode === :slab_nocap
        DataLayouts.foreach_slab(body, args...)
    elseif mode === :column_stored
        DataLayouts.foreach_column(body, args...; maxregs = Val(64))
    elseif mode === :column_nocap
        DataLayouts.foreach_column(body, args...)
    elseif mode === :point_stored
        DataLayouts.foreach_point(body, args...; maxregs = Val(64))
    elseif mode === :point_nocap
        DataLayouts.foreach_point(body, args...)
    elseif mode === :point_capvar
        DataLayouts.foreach_point(body, args...; maxregs = Val(UPDRAFT_MP_CAP[]))
    else
        body(args...)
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


    (; ᶜp, ᶜρʲs, ᶜTʲs) = p.precomputed
    (; ᶜΦ) = p.core
    draft_state = draft_thermo_state_function(p)
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
    ᶜu⁰ = ᶜenv_velocity(Y, p)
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
        ᶜmp_tendencyʲs, Y.c, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp,
    ) do ᶜmp_tendencyʲs, Yc, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp
        for j in 1:n_mass_flux_subdomains(tm)
            ᶜq_tot_nonnegʲ =
                @. lazy(thermo_q_tot_nonneg(draft_state(Yc.sgsʲs.:($$j), ᶜΦ, ᶜp)))
            # Microphysics
            compute_2m_precipitation_tendencies!(
                ᶜmp_tendencyʲs.:($j), ᶜρʲs.:($j), ᶜq_tot_nonnegʲ,
                Yc.sgsʲs.:($j).q_lcl, Yc.sgsʲs.:($j).n_lcl,
                Yc.sgsʲs.:($j).q_rai, Yc.sgsʲs.:($j).n_rai,
                ᶜTʲs.:($j), dt, cm2p, thp, microphysics_tendency_timestepping,
            )
            #ᶜmp_tendencyʲs.:($j).dq_ice_dt = 0
            #ᶜmp_tendencyʲs.:($j).dq_rim_dt = 0
            #ᶜmp_tendencyʲs.:($j).db_rim_dt = 0
        end
    end
    # Aerosol activation (a column loop: the draft velocities interpolate `u₃` to
    # centers)
    DataLayouts.foreach_column(
        ᶜmp_tendencyʲs, Y.c, Y.f, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp, seasalt_num,
        seasalt_mean_radius, sulfate_num,
    ) do ᶜmp_tendencyʲs, Yc, Yf, ᶜρʲs, ᶜTʲs, ᶜΦ, ᶜp, seasalt_num,
    seasalt_mean_radius, sulfate_num
        for j in 1:n_mass_flux_subdomains(tm)
            ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, Yf.sgsʲs.:($j).u₃)
            ᶜwʲ = @. lazy(max(0, w_component(WVec(ᶜuʲ))))
            @. ᶜmp_tendencyʲs.:($$j).dn_lcl_dt += aerosol_activation_sources(
                acp, seasalt_num, seasalt_mean_radius, sulfate_num,
                thermo_q_tot_nonneg(draft_state(Yc.sgsʲs.:($$j), ᶜΦ, ᶜp)),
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
        sfc_precip_lin_state,
        surface_rain_flux_accum,
        surface_snow_flux_accum,
        col_integrated_precip_energy_tendency_accum,
    ) = p.scratch
    idx = precip_stage_idx[]
    idx >= n_imp_stages && return nothing
    k = idx + 1
    precip_stage_idx[] = k
    b_k = b_imp_stages[k]

    # The condensate of the solved stage, before the post-Newton clip.
    solved = solved_precipitation_condensate(Y, p)
    first_stage = k == 1
    DataLayouts.foreach_point(
        Fields.field_values(surface_rain_flux_accum),
        Fields.field_values(surface_snow_flux_accum),
        Fields.field_values(col_integrated_precip_energy_tendency_accum),
        Fields.field_values(sfc_precip_lin_state),
        Fields.field_values(solved),
    ) do rain_accum, snow_accum, energy_accum, lin, solved
        f_lcl = @. lin.f_guess_lcl + lin.w_lcl_jac * (solved.ρq_lcl - lin.ρq_lcl_guess)
        f_icl = @. lin.f_guess_icl + lin.w_icl_jac * (solved.ρq_icl - lin.ρq_icl_guess)
        f_rai = @. lin.f_guess_rai + lin.w_rai_jac * (solved.ρq_rai - lin.ρq_rai_guess)
        f_sno = @. lin.f_guess_sno + lin.w_sno_jac * (solved.ρq_sno - lin.ρq_sno_guess)
        f_rain = @. b_k * (f_rai + f_lcl)
        f_snow = @. b_k * (f_sno + f_icl)
        f_energy = @. b_k * (
            lin.f_e_sgs + f_rai * lin.e_rai + f_lcl * lin.e_lcl + f_sno * lin.e_sno +
            f_icl * lin.e_icl
        )
        # The first stage of a step starts the sums.
        @. rain_accum = ifelse(first_stage, f_rain, rain_accum + f_rain)
        @. snow_accum = ifelse(first_stage, f_snow, snow_accum + f_snow)
        @. energy_accum = ifelse(first_stage, f_energy, energy_accum + f_energy)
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
    sfc_fluxes =
        (surface_rain_flux, surface_snow_flux, col_integrated_precip_energy_tendency)
    if eltype(Y) === eltype(p.params) &&
       has_precip_stage_accumulator(p) &&
       !p.atmos.numerics.reproducible_restart &&
       p.scratch.precip_stage_idx[] == p.scratch.n_imp_stages
        DataLayouts.foreach_point(
            unrolled_map(Fields.field_values, sfc_fluxes)...,
            Fields.field_values(p.scratch.surface_rain_flux_accum),
            Fields.field_values(p.scratch.surface_snow_flux_accum),
            Fields.field_values(p.scratch.col_integrated_precip_energy_tendency_accum),
        ) do rain_flux, snow_flux, energy_tendency, rain_accum, snow_accum, energy_accum
            @. rain_flux = rain_accum
            @. snow_flux = snow_accum
            @. energy_tendency = energy_accum
        end
        return nothing
    end
    (; ᶜwᵣ, ᶜwₛ, ᶜwₗ, ᶜwᵢ, sfc_wₕhₜ) = p.precomputed
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    sfc_J = Fields.level(ᶠJ, Fields.half)

    # Jacobian-weighted extrapolation from interior to surface, consistent with
    # the reconstruction of density on cell faces, ᶠρ = ᶠinterp(Y.c.ρ * ᶜJ) / ᶠJ
    int_val(x) = Fields.field_values(Fields.level(x, 1))
    DataLayouts.foreach_point(
        unrolled_map(Fields.field_values, sfc_fluxes)..., Fields.field_values(sfc_J),
        int_val(ᶜJ), int_val(Y.c), int_val(ᶜwᵣ), int_val(ᶜwₛ), int_val(ᶜwₗ), int_val(ᶜwᵢ),
        Fields.field_values(sfc_wₕhₜ),
    ) do rain_flux, snow_flux, energy_tendency, sfc_J, int_J, int_Yc, sfc_wᵣ, sfc_wₛ,
    sfc_wₗ, sfc_wᵢ, sfc_wₕhₜ
        int_ρ = int_Yc.ρ
        sfc_ρ = @. int_ρ * int_J / sfc_J
        @. rain_flux =
            sfc_ρ * (
                max(specific(int_Yc.ρq_rai, int_ρ), zero(int_ρ)) * (-sfc_wᵣ) +
                max(specific(int_Yc.ρq_lcl, int_ρ), zero(int_ρ)) * (-sfc_wₗ)
            )
        @. snow_flux =
            sfc_ρ * (
                max(specific(int_Yc.ρq_sno, int_ρ), zero(int_ρ)) * (-sfc_wₛ) +
                max(specific(int_Yc.ρq_icl, int_ρ), zero(int_ρ)) * (-sfc_wᵢ)
            )
        @. energy_tendency = sfc_ρ * (-sfc_wₕhₜ)
    end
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

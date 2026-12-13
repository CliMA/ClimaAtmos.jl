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

# TODO - move to Utilities. Make sure it is used consistently
"""
    ϵ_numerics(FT)

Return a generic numerical-zero threshold. Used for variance floors, σ guards,
and density-weighted mass checks, anywhere the exact value does not matter as
long as it is small but safely above underflow.
"""
Base.@assume_effects :foldable ϵ_numerics(FT) = cbrt(floatmin(FT))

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
`set_precomputed_quantities!` then sets the velocities after
`set_explicit_precomputed_quantities!` has updated the cloud fraction.
"""
sedimentation_reads_cloud_fraction(atmos, params) =
    atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
    CAP.sgs_cloud_sedimentation_cf_floor(params) < 1

"""
    set_precipitation_velocities!(Y, p, microphysics_model, turbconv_model)

Update the grid-mean precipitation terminal velocities and cloud sedimentation
velocities.

Dispatches on `microphysics_model` (`NonEquilibriumMicrophysics1M`,
`NonEquilibriumMicrophysics2M`, `NonEquilibriumMicrophysics2MP3`) and, for the
1M and 2M schemes, on `turbconv_model::PrognosticEDMFX`; the default method
is a no-op. Returns `nothing`.

Mutates in `p.precomputed`: the velocity fields available for the scheme (`ᶜwₗ`,
`ᶜwᵢ`, `ᶜwᵣ`, `ᶜwₛ`, plus number-weighted `ᶜwₙₗ`/`ᶜwₙᵣ` for 2M and `ᶜwnᵢ`
for P3 ice).

For `PrognosticEDMFX`, the grid-mean velocities are mass-weighted averages over
the subdomains, so that the grid-scale flux equals the sum of the sub-grid-scale
fluxes. The 1M scheme also stores the per-updraft velocities (`ᶜwₗʲs`, `ᶜwᵢʲs`,
`ᶜwᵣʲs`, `ᶜwₛʲs`), which the coupled updraft sweep reads.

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
set_precipitation_velocities!(Y, p, _, _) = nothing

function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics1M,
    _,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜcloud_fraction, ᶜT) = p.precomputed
    ᶜρ = Y.c.ρ
    atmos = p.atmos
    params = p.params
    cf_floor = CAP.sgs_cloud_sedimentation_cf_floor(params)
    use_incloud = sedimentation_reads_cloud_fraction(atmos, params)
    cmc = CAP.microphysics_cloud_params(params)
    cmp = CAP.microphysics_1m_params(params)

    r_cold = cmc.cloud_ice_sed_number_cold_ratio
    T_c = cmc.cloud_ice_sed_number_temp_mid
    ΔT_sed = cmc.cloud_ice_sed_number_temp_width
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
    env_tv_function(name, ρ, q, T) = env_terminal_velocity(
        microphysics_model,
        velocity_mode(atmos, name),
        name,
        params,
        cmc,
        cmp,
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
    end

    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics1M,
    turbconv_model::PrognosticEDMFX,
)
    (; ᶜp) = p.precomputed
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ) = p.precomputed
    (; ᶜwₗʲs, ᶜwᵢʲs, ᶜwᵣʲs, ᶜwₛʲs, ᶜρʲs, ᶜcloud_fraction⁰) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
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

    r_cold = cmc.cloud_ice_sed_number_cold_ratio
    T_c = cmc.cloud_ice_sed_number_temp_mid
    ΔT_sed = cmc.cloud_ice_sed_number_temp_width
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
    # Environment-only wrapper (convective updraft `ᶜwʲ` stays on the unmodified
    # `terminal_velocity_function` for consistency with updraft `N_i`).
    env_tv_function(name, ρ, q, T) = env_terminal_velocity(
        microphysics_model,
        velocity_mode(water, name),
        name,
        params,
        cmc,
        cmp,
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
    # The sedimentation fluxes `ρχ w` of the environment. Their velocities are
    # evaluated only where the environment holds the species.
    env_flux(name, ρχ, ρ, q, T) =
        ρχ <= 0 ? zero(ρχ) : ρχ * env_tv_function(name, ρ, q, T)
    env_shaft_flux(name, ρχ, ρ, q, a_p) =
        ρχ <= 0 ? zero(ρχ) : ρχ * shaft_terminal_velocity_function(name, ρ, q, a_p)

    # Fuse the column loop across all 4 species so `ᶜρ⁰`, `ᶜρa⁰`, and
    # `ᶜweight⁰` stay in registers across species.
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
        ((ᶜwₗ, ᶜwₗʲs), (ᶜwᵢ, ᶜwᵢʲs), (ᶜwᵣ, ᶜwᵣʲs), (ᶜwₛ, ᶜwₛʲs)),
        Y.c, ᶜρʲs, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰,
        ᶜcloud_fraction⁰, ᶜa_p,
        ; maxregs = Val(48),
    ) do ᶜw_pairs,
    Yc, ᶜρʲs, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰,
    ᶜcloud_fraction⁰, ᶜa_p
        ᶜρ⁰ = @. max(
            eps_FT,
            TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
        )
        ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
        ᶜweight⁰ = @. sgs_weight_function(ᶜρa⁰ / Yc.ρ, turbconv_model.a_half)
        ᶜρa⁰_pos = @. max(zero(Yc.ρ), ᶜρa⁰)

        MatrixFields.unrolled_foreach(
            map(tuple, species_names, ᶜw_pairs),
        ) do ((χ_name, ρχ_name), (ᶜw, ᶜwʲs))
            @inline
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
                    ᶜT⁰,
                )
            elseif shaft_placement && on_precip_shaft(χ_name)
                @. ᶜw = env_shaft_flux(χ_name, ᶜρa⁰χ⁰, ᶜρ⁰, ᶜχ⁰, ᶜa_p)
            else
                @. ᶜw = env_flux(χ_name, ᶜρa⁰χ⁰, ᶜρ⁰, max(zero(Yc.ρ), ᶜχ⁰), ᶜT⁰)
            end

            for j in draft_indices
                ᶜsgsʲ = Yc.sgsʲs.:($j)
                ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                ᶜwʲ = ᶜwʲs.:($j)
                ᶜρʲ = ᶜρʲs.:($j)

                ᶜρaʲχʲ = @. max(zero(Yc.ρ), ᶜsgsʲ.ρa) * max(zero(Yc.ρ), ᶜχʲ)
                @. ᶜρχ += ᶜρaʲχʲ
                @. ᶜwʲ = terminal_velocity_function(χ_name, ᶜρʲ, max(zero(Yc.ρ), ᶜχʲ))
                @. ᶜw += ᶜρaʲχʲ * ᶜwʲ
            end

            @. ᶜw = gs_terminal_velocity(
                microphysics_model,
                velocity_mode(water, χ_name),
                χ_name,
                params,
                ᶜw,
                ᶜρχ,
            )
        end
    end
    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics2M,
    _,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₙₗ, ᶜwₙᵣ) = p.precomputed

    cmc = CAP.microphysics_cloud_params(p.params)
    cm1p = CAP.microphysics_1m_params(p.params)
    cm2p = CAP.microphysics_2m_params(p.params)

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

    return nothing
end
function set_precipitation_velocities!(
    Y,
    p,
    microphysics_model::NonEquilibriumMicrophysics2M,
    turbconv_model::PrognosticEDMFX,
)
    (; ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ, ᶜwₙₗ, ᶜwₙᵣ) = p.precomputed
    (; ᶜp, ᶜρʲs) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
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
        ᶜρʲs,
    ) do Yc, ᶜq_lcl⁰, ᶜρ⁰, ᶜn_lcl⁰, ᶜwₙₗ, ᶜρa⁰, ᶜρʲs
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
            @. ᶜwₙₗ +=
                Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).n_lcl *
                getindex(
                    CM2.cloud_terminal_velocity(
                        cm2p.warm_rain.seifert_beheng.pdf_c,
                        cmc.stokes,
                        max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_lcl),
                        ᶜρʲs.:($$j),
                        max(zero(Yc.ρ), ᶜρʲs.:($$j) * Yc.sgsʲs.:($$j).n_lcl),
                    ),
                    1,
                )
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
        ᶜρʲs,
    ) do Yc, ᶜq_lcl⁰, ᶜρ⁰, ᶜn_lcl⁰, ᶜwₗ, ᶜρa⁰, ᶜρʲs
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
            @. ᶜwₗ +=
                Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_lcl *
                getindex(
                    CM2.cloud_terminal_velocity(
                        cm2p.warm_rain.seifert_beheng.pdf_c,
                        cmc.stokes,
                        max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_lcl),
                        ᶜρʲs.:($$j),
                        max(zero(Yc.ρ), ᶜρʲs.:($$j) * Yc.sgsʲs.:($$j).n_lcl),
                    ),
                    2,
                )
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_lcl)
        end
        @. ᶜwₗ = ifelse(ᶜρχ > zero_FT, ᶜwₗ / ᶜρχ, zero_FT)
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
        ᶜρʲs,
    ) do Yc, ᶜρ⁰, ᶜq_icl⁰, ᶜwᵢ, ᶜρa⁰, ᶜρʲs
        ᶜw⁰ = @. CMNe.terminal_velocity(
            cmc.ice,
            cmc.Ch2022.small_ice,
            ᶜρ⁰,
            max(zero(Yc.ρ), ᶜq_icl⁰),
        )
        @. ᶜwᵢ = ᶜρa⁰ * ᶜq_icl⁰ * ᶜw⁰
        ᶜρχ = @. max(zero(Yc.ρ), ᶜρa⁰ * ᶜq_icl⁰)
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. ᶜwᵢ +=
                Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_icl *
                CMNe.terminal_velocity(
                    cmc.ice,
                    cmc.Ch2022.small_ice,
                    ᶜρʲs.:($$j),
                    max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_icl),
                )
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_icl)
        end
        @. ᶜwᵢ = ifelse(ᶜρχ > zero_FT, ᶜwᵢ / ᶜρχ, zero_FT)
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
        ᶜρʲs,
    ) do Yc, ᶜq_rai⁰, ᶜρ⁰, ᶜn_rai⁰, ᶜwₙᵣ, ᶜρa⁰, ᶜρʲs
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
            @. ᶜwₙᵣ +=
                Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).n_rai *
                getindex(
                    CM2.rain_terminal_velocity(
                        cm2p.warm_rain.seifert_beheng,
                        cmc.Ch2022.rain,
                        max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_rai),
                        ᶜρʲs.:($$j),
                        max(zero(Yc.ρ), ᶜρʲs.:($$j) * Yc.sgsʲs.:($$j).n_rai),
                    ),
                    1,
                )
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
        ᶜρʲs,
    ) do Yc, ᶜq_rai⁰, ᶜρ⁰, ᶜn_rai⁰, ᶜwᵣ, ᶜρa⁰, ᶜρʲs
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
            @. ᶜwᵣ +=
                Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_rai *
                getindex(
                    CM2.rain_terminal_velocity(
                        cm2p.warm_rain.seifert_beheng,
                        cmc.Ch2022.rain,
                        max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_rai),
                        ᶜρʲs.:($$j),
                        max(zero(Yc.ρ), ᶜρʲs.:($$j) * Yc.sgsʲs.:($$j).n_rai),
                    ),
                    2,
                )
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_rai)
        end
        @. ᶜwᵣ = ifelse(ᶜρχ > zero_FT, ᶜwᵣ / ᶜρχ, zero_FT)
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
        ᶜρʲs,
    ) do Yc, ᶜρ⁰, ᶜq_sno⁰, ᶜwₛ, ᶜρa⁰, ᶜρʲs
        ᶜw⁰ = @. CM1.terminal_velocity(
            cm1p.precip.snow,
            cm1p.terminal_velocity.snow,
            ᶜρ⁰,
            max(zero(Yc.ρ), ᶜq_sno⁰),
        )
        @. ᶜwₛ = ᶜρa⁰ * ᶜq_sno⁰ * ᶜw⁰
        ᶜρχ = @. max(zero(Yc.ρ), ᶜρa⁰ * ᶜq_sno⁰)
        for j in 1:n_mass_flux_subdomains(turbconv_model)
            @. ᶜwₛ +=
                Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_sno *
                CM1.terminal_velocity(
                    cm1p.precip.snow,
                    cm1p.terminal_velocity.snow,
                    ᶜρʲs.:($$j),
                    max(zero(Yc.ρ), Yc.sgsʲs.:($$j).q_sno),
                )
            @. ᶜρχ += max(zero(Yc.ρ), Yc.sgsʲs.:($$j).ρa * Yc.sgsʲs.:($$j).q_sno)
        end
        @. ᶜwₛ = ifelse(ᶜρχ > zero_FT, ᶜwₛ / ᶜρχ, zero_FT)
    end

    return nothing
end
function set_precipitation_velocities!(
    Y, p, ::NonEquilibriumMicrophysics2MP3, _,
)
    ## liquid quantities (2M warm rain)
    (; ᶜwₗ, ᶜwᵣ, ᶜwₙₗ, ᶜwₙᵣ) = p.precomputed

    (; ρ, ρq_lcl, ρn_lcl, ρq_rai, ρn_rai) = Y.c
    params_2mp3 = CAP.microphysics_2mp3_params(p.params)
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
    @. ᶜwₙᵣ = getindex(ᶜrai_w_terms, 1)
    @. ᶜwᵣ = getindex(ᶜrai_w_terms, 2)
    # Number- and mass weighted cloud liquid terminal velocity [m/s]
    ᶜliq_w_terms = @. lazy(
        CM2.cloud_terminal_velocity(
            sb.pdf_c, cmc.stokes,
            max(zero(ρ), specific(ρq_lcl, ρ)),
            ρ, max(zero(ρ), ρn_lcl),
        ),
    )
    @. ᶜwₙₗ = getindex(ᶜliq_w_terms, 1)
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
@inline function ᶜenv_autoconversion_velocity(Y, p, ᶜq_lcl⁰, ᶜq_icl⁰)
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

# Fixed physical constants for the smooth warm-phase gap-tolerant liquid-deck
# autoconversion closure (`set_env_autoconversion_velocity!`):
#   q_min / q_full   : cloud-liquid occupancy ramp bounds [kg/kg]
#   T_warm_min / dT  : warm-phase temperature ramp bounds [K] (0 for T <= 273.15 K)
#   L_gap            : exponential interior-gap bridging length [m]
#   z_lo / z_hi AGL  : terrain-following heights [m] defining Δθ_3km
#   MUP z_lo / z_hi  : mid-tropospheric AGL bounds [m] defining M_up,mid (3-6 km)
const ENV_ACNV_DECK_QL_MIN = 1.0e-5
const ENV_ACNV_DECK_QL_FULL = 3.0e-5
const ENV_ACNV_DECK_T_WARM_MIN = 273.15
const ENV_ACNV_DECK_DT_WARM = 2.0
const ENV_ACNV_DECK_L_GAP = 150.0
const ENV_ACNV_STAB_Z_LO_AGL = 50.0
const ENV_ACNV_STAB_Z_HI_AGL = 3050.0
const ENV_ACNV_MUP_Z_LO_AGL = 3000.0
const ENV_ACNV_MUP_Z_HI_AGL = 6000.0
const ENV_ACNV_MUP_RATIO_CAP = 1.0e4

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

"""
    env_depth_eq_gate(f_neq, p_neq)

Stratiform equilibrium condensate weight `g_eq ∈ [0, 1]` applied to the
environment liquid-deck autoconversion velocity:

    g_eq = p_neq > 0 ? max(0, 1 - f_neq)^p_neq : 1,

with branchless `Float32`-safe zero handling (`0^p_neq = 0` for `p_neq > 0`,
`1` for `p_neq = 0`). Preserves equilibrium stratiform decks (`f_neq ≈ 0` ->
`g_eq ≈ 1`) while suppressing subsaturated convective detrainment layers
(`f_neq → 1` -> `g_eq → 0`).
"""
@inline function env_depth_eq_gate(f_neq::FT, p_neq::FT) where {FT}
    zero_FT = zero(FT)
    one_FT = one(FT)
    one_minus_f = max(zero_FT, one_FT - f_neq)
    return ifelse(
        p_neq > zero_FT,
        ifelse(one_minus_f > zero_FT, one_minus_f^p_neq, zero_FT),
        one_FT,
    )
end

"""
    env_depth_mup_gate(M_up_mid, M_0)

Smooth `C^∞` mid-tropospheric convective-core mass-flux veto `g_mup ∈ (0, 1]`:

    g_mup = M_0 > 0 ? 1 / (1 + min(max(0, M_up_mid) / M_0, 1e4)²) : 1.

Suppresses deck autoconversion inside active deep convective columns
(`M_up_mid >> M_0`) while leaving shallow marine boundary-layer and
extratropical stratiform columns (`M_up_mid = 0`) untouched (`g_mup = 1`).
"""
@inline function env_depth_mup_gate(M_up_mid::FT, M_0::FT) where {FT}
    zero_FT = zero(FT)
    one_FT = one(FT)
    r_cap = FT(ENV_ACNV_MUP_RATIO_CAP)
    r = min(max(zero_FT, M_up_mid) / max(M_0, floatmin(FT)), r_cap)
    return ifelse(M_0 > zero_FT, one_FT / (one_FT + r * r), one_FT)
end

"""
    set_env_mid_trop_updraft_mass_flux!(
        mup_2d, ᶜρa¹, ᶜw¹, ᶜρ, ᶜw⁰, ᶜz, z_sfc, ᶜΔz,
    )
    set_env_mid_trop_updraft_mass_flux!(mup_2d, ᶜρa¹, ᶜw¹, ᶜz, z_sfc, ᶜΔz)

Compute the grid-invariant thickness-weighted mid-tropospheric (`3–6 km` AGL)
scale-aware total upward mass flux `M_tot,mid` [kg m⁻² s⁻¹] in `mup_2d`:

    M_tot,mid = Σ_{3000 ≤ z_agl ≤ 6000} m_pos Δz /
                max(Σ_{3000 ≤ z_agl ≤ 6000} Δz, eps),
    m_pos = max(0, ρa¹) max(0, w¹) + max(0, ρ - max(0, ρa¹)) max(0, w⁰).

Using the disjoint subgrid (`ρa¹ w¹`) and environment (`ρa⁰ w⁰`) upward mass
fluxes avoids double-counting `M_up` when the environment subsides (`w⁰ ≤ 0`)
while reducing seamlessly to resolved ascent `ρ max(0, w)` as `a¹ → 0` inside
resolved gridpoint storms. The 6-argument overload sets `(ᶜρ, ᶜw⁰) = (0, 0)`
for subgrid-only evaluation. Uses a single zero-allocation
`Operators.column_reduce!` pass and accepts both materialized `Field`s and
`lazy` broadcasts. Returns `mup_2d`.
"""
function set_env_mid_trop_updraft_mass_flux!(
    mup_2d,
    ᶜρa¹,
    ᶜw¹,
    ᶜρ,
    ᶜw⁰,
    ᶜz,
    z_sfc,
    ᶜΔz,
)
    FT = eltype(mup_2d)
    zero_FT = zero(FT)
    eps_FT = eps(FT)
    z_lo = FT(ENV_ACNV_MUP_Z_LO_AGL)
    z_hi = FT(ENV_ACNV_MUP_Z_HI_AGL)
    z_sfc_c = Fields.Field(Fields.field_values(z_sfc), axes(mup_2d))
    input = @. lazy(tuple(ᶜz - z_sfc_c, ᶜΔz, ᶜρa¹, ᶜw¹, ᶜρ, ᶜw⁰))
    Operators.column_reduce!(
        mup_2d,
        input;
        init = (zero_FT, zero_FT),
        transform = ((num, den),) -> num / max(den, eps_FT),
    ) do (num, den), (z_agl, dz, ρa, w, ρ, w0)
        @inline
        in_band = (z_agl >= z_lo) & (z_agl <= z_hi)
        ρa1_pos = max(zero_FT, ρa)
        ρa0_pos = max(zero_FT, ρ - ρa1_pos)
        m_pos = ρa1_pos * max(zero_FT, w) + ρa0_pos * max(zero_FT, w0)
        (
            num + ifelse(in_band, m_pos * dz, zero_FT),
            den + ifelse(in_band, dz, zero_FT),
        )
    end
    return mup_2d
end
set_env_mid_trop_updraft_mass_flux!(mup_2d, ᶜρa¹, ᶜw¹, ᶜz, z_sfc, ᶜΔz) =
    set_env_mid_trop_updraft_mass_flux!(
        mup_2d,
        ᶜρa¹,
        ᶜw¹,
        zero(eltype(mup_2d)),
        zero(eltype(mup_2d)),
        ᶜz,
        z_sfc,
        ᶜΔz,
    )

"""
    set_env_stability_and_mup_gate!(
        g_col_2d, ᶜT⁰, ᶜp, ᶜρa¹, ᶜw¹, ᶜρ, ᶜw⁰, ᶜz, z_sfc, ᶜΔz,
        thp, Δθ_0, Δθ_s, M_0,
    )
    set_env_stability_and_mup_gate!(
        g_col_2d, ᶜT⁰, ᶜp, ᶜρa¹, ᶜw¹, ᶜz, z_sfc, ᶜΔz, thp, Δθ_0, Δθ_s, M_0,
    )

Fused single-pass `Operators.column_reduce!` computing
`g_stab(Δθ_3km) * g_mup(M_tot,mid)` directly into `g_col_2d`
(`p.scratch.temp_field_level_4`) when both `sgs_env_autoconversion_stab_min > 0`
and `sgs_env_autoconversion_mup_veto > 0`, using the non-double-counted
scale-aware upward mass flux
`m_pos = max(0, ρa¹) max(0, w¹) + max(0, ρ - max(0, ρa¹)) max(0, w⁰)` with zero
extra scratch fields and zero allocation.
"""
function set_env_stability_and_mup_gate!(
    g_col_2d,
    ᶜT⁰,
    ᶜp,
    ᶜρa¹,
    ᶜw¹,
    ᶜρ,
    ᶜw⁰,
    ᶜz,
    z_sfc,
    ᶜΔz,
    thp,
    Δθ_0::FT,
    Δθ_s::FT,
    M_0::FT,
) where {FT}
    zero_FT = zero(FT)
    eps_FT = eps(FT)
    z_lo_stab = FT(ENV_ACNV_STAB_Z_LO_AGL)
    z_hi_stab = FT(ENV_ACNV_STAB_Z_HI_AGL)
    z_lo_mup = FT(ENV_ACNV_MUP_Z_LO_AGL)
    z_hi_mup = FT(ENV_ACNV_MUP_Z_HI_AGL)
    z_sfc_c = Fields.Field(Fields.field_values(z_sfc), axes(g_col_2d))
    input = @. lazy(tuple(ᶜz - z_sfc_c, ᶜT⁰, ᶜp, ᶜΔz, ᶜρa¹, ᶜw¹, ᶜρ, ᶜw⁰))
    init_state = (
        false, zero_FT, zero_FT, false, zero_FT, false, zero_FT,
        zero_FT, zero_FT,
    )
    Operators.column_reduce!(
        g_col_2d,
        input;
        init = init_state,
        transform = s ->
            env_depth_stability_gate(s[7] - s[5], Δθ_0, Δθ_s) *
            env_depth_mup_gate(s[8] / max(s[9], eps_FT), M_0),
    ) do (has_prev, z_prev, θ_prev, done_lo, θ_lo, done_hi, θ_hi, m_num, m_den),
    (z_agl, T, p_val, dz, ρa, w, ρ, w0)
        @inline
        θ_cur = TD.potential_temperature_given_pressure(thp, T, p_val)
        new_done_lo, new_θ_lo = _update_column_lin_interp(
            has_prev, z_prev, θ_prev, done_lo, θ_lo, z_agl, θ_cur, z_lo_stab,
        )
        new_done_hi, new_θ_hi = _update_column_lin_interp(
            has_prev, z_prev, θ_prev, done_hi, θ_hi, z_agl, θ_cur, z_hi_stab,
        )
        in_band = (z_agl >= z_lo_mup) & (z_agl <= z_hi_mup)
        ρa1_pos = max(zero_FT, ρa)
        ρa0_pos = max(zero_FT, ρ - ρa1_pos)
        m_pos = ρa1_pos * max(zero_FT, w) + ρa0_pos * max(zero_FT, w0)
        (
            true, z_agl, θ_cur, new_done_lo, new_θ_lo, new_done_hi, new_θ_hi,
            m_num + ifelse(in_band, m_pos * dz, zero_FT),
            m_den + ifelse(in_band, dz, zero_FT),
        )
    end
    return g_col_2d
end
set_env_stability_and_mup_gate!(
    g_col_2d,
    ᶜT⁰,
    ᶜp,
    ᶜρa¹,
    ᶜw¹,
    ᶜz,
    z_sfc,
    ᶜΔz,
    thp,
    Δθ_0::FT,
    Δθ_s::FT,
    M_0::FT,
) where {FT} = set_env_stability_and_mup_gate!(
    g_col_2d,
    ᶜT⁰,
    ᶜp,
    ᶜρa¹,
    ᶜw¹,
    zero(FT),
    zero(FT),
    ᶜz,
    z_sfc,
    ᶜΔz,
    thp,
    Δθ_0,
    Δθ_s,
    M_0,
)

@inline function _env_depth_vel_point(
    H_eff,
    lwp_eff,
    w_base,
    q_lcl,
    T,
    g_col,
    g_eq,
    T_min,
    w_H,
    H_0,
    ΔH,
    LWP_0,
    ΔLWP,
)
    w_depth =
        env_warm_liquid_weight(q_lcl, T, T_min) *
        env_depth_autoconversion_velocity(
            H_eff, lwp_eff, w_H, H_0, ΔH, LWP_0, ΔLWP,
        ) *
        g_col *
        g_eq
    return max(w_base, w_depth)
end

@inline function _env_depth_vel_fused_point(
    H_eff,
    lwp_eff,
    w⁰,
    sgsʲs,
    ρʲs,
    uʲs,
    lg,
    q_lcl,
    q_icl,
    T,
    σ_S,
    λ_eq,
    g_col,
    c_w,
    w_d,
    a_min,
    T_min,
    w_H,
    H_0,
    ΔH,
    LWP_0,
    ΔLWP,
    p_neq,
)
    f_neq = env_detrained_condensate_fraction(q_lcl, q_icl, σ_S, λ_eq)
    w_base = env_autoconversion_velocity(
        w⁰,
        draft_mean_updraft_velocity(sgsʲs, ρʲs, uʲs, lg, a_min),
        f_neq,
        c_w,
        w_d,
    )
    g_eq = env_depth_eq_gate(f_neq, p_neq)
    return _env_depth_vel_point(
        H_eff, lwp_eff, w_base, q_lcl, T, g_col, g_eq,
        T_min, w_H, H_0, ΔH, LWP_0, ΔLWP,
    )
end

@inline function _apply_env_depth_velocity!(
    ᶜw⁰_mp,
    ᶜlwp,
    ᶜw_base,
    ᶜq_lcl⁰,
    ᶜT⁰,
    g_col,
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
        g_col,
    )
    return ᶜw⁰_mp
end

@inline function _finalize_env_depth_velocity!(
    ᶜw⁰_mp,
    ᶜlwp,
    g_col,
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
    p_neq,
)
    FT = eltype(p.params)
    zero_FT = zero(FT)
    if hasproperty(p.precomputed, :ᶜsgs_moments) &&
       uses_env_autoconversion_velocity(cmp, p.params)
        # Evaluate `f_neq` once per cell in a single fused broadcast feeding both
        # `w_base` (`env_autoconversion_velocity`) and `g_eq` (`env_depth_eq_gate`).
        (; ᶜρʲs, ᶜsgs_moments) = p.precomputed
        ᶜu⁰ = ᶜenv_velocity(Y, p)
        ᶜw⁰ = @. lazy(w_component(WVec(ᶜu⁰)))
        ᶜuʲs = lazy.(tuple.(ᶜdraft_velocities(Y, p)...))
        c_w = FT(CAP.sgs_env_autoconversion_updraft_velocity_weight(p.params))
        w_d = FT(CAP.sgs_env_autoconversion_detrained_velocity(p.params))
        a_min = FT(CAP.min_area(CAP.turbconv_params(p.params)))
        ᶜsgsʲs = Y.c.sgsʲs
        ᶜlg = Fields.local_geometry_field(Y.c)
        ᶜσ_S = ᶜsgs_moments.sigma_S
        ᶜλ_eq = ᶜsgs_moments.λ_eq
        @. ᶜw⁰_mp = _env_depth_vel_fused_point(
            ᶜw⁰_mp, ᶜlwp, ᶜw⁰, ᶜsgsʲs, ᶜρʲs, ᶜuʲs, ᶜlg,
            ᶜq_lcl⁰, ᶜq_icl⁰, ᶜT⁰, ᶜσ_S, ᶜλ_eq, g_col,
            c_w, w_d, a_min, T_min, w_H, H_0, ΔH, LWP_0, ΔLWP, p_neq,
        )
        return ᶜw⁰_mp
    elseif hasproperty(p.precomputed, :ᶜsgs_moments) && p_neq > zero_FT
        (; ᶜu⁰, ᶜsgs_moments) = p.precomputed
        ᶜw⁰ = @. lazy(w_component(WVec(ᶜu⁰)))
        ᶜσ_S = ᶜsgs_moments.sigma_S
        ᶜλ_eq = ᶜsgs_moments.λ_eq
        @. ᶜw⁰_mp = _env_depth_vel_point(
            ᶜw⁰_mp,
            ᶜlwp,
            ᶜw⁰,
            ᶜq_lcl⁰,
            ᶜT⁰,
            g_col,
            env_depth_eq_gate(
                env_detrained_condensate_fraction(
                    ᶜq_lcl⁰, ᶜq_icl⁰, ᶜσ_S, ᶜλ_eq,
                ),
                p_neq,
            ),
            T_min, w_H, H_0, ΔH, LWP_0, ΔLWP,
        )
        return ᶜw⁰_mp
    else
        (; ᶜu⁰) = p.precomputed
        ᶜw_base = @. lazy(w_component(WVec(ᶜu⁰)))
        return _apply_env_depth_velocity!(
            ᶜw⁰_mp, ᶜlwp, ᶜw_base, ᶜq_lcl⁰, ᶜT⁰, g_col, T_min,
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
`w_k * w_H * g_H(H_eff,k) * g_LWP(LWP_eff,k) * g_eq(f_neq,k) * g_mup(M_tot,mid) * g_stab(Δθ_3km)`
via `max(w_base, w_depth)`. Accepts both materialized `Field`s and `lazy`
broadcasts for `ᶜρ⁰`, `ᶜq_lcl⁰`, `ᶜq_icl⁰` with zero allocation. Leaves EDMF
updraft autoconversion completely untouched. Uses `ᶜlwp_scratch` when
`sgs_env_autoconversion_lwp_min > 0` and `p.scratch.temp_field_level_4` when
`sgs_env_autoconversion_stab_min > 0` or `sgs_env_autoconversion_mup_veto > 0`
(disjoint from `temp_field_level` and `temp_precip_{rain,snow,energy}_level`,
which hold general surface scratch and substep-mean precipitation fluxes across
`PrognosticEDMFX` column-physics substeps).
Returns `ᶜw⁰_mp`.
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
    p_neq = FT(CAP.sgs_env_autoconversion_eq_power(p.params))
    M_0 = FT(CAP.sgs_env_autoconversion_mup_veto(p.params))
    (; ᶜT⁰, ᶜp) = p.precomputed
    ᶜΔz = Fields.Δz_field(axes(Y.c))

    # Store effective liquid-deck thickness H_eff [m] in ᶜw⁰_mp in-place.
    smooth_warm_liquid_deck_sum!(ᶜw⁰_mp, ᶜq_lcl⁰, ᶜT⁰, ᶜΔz, ᶜΔz; T_min)

    use_stab = Δθ_0 > zero_FT
    use_mup =
        M_0 > zero_FT &&
        p.atmos.turbconv_model isa PrognosticEDMFX &&
        n_mass_flux_subdomains(p.atmos.turbconv_model) >= 1
    use_col_gate = use_stab || use_mup
    if use_col_gate
        ᶜz = Fields.coordinate_field(Y.c).z
        z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, half)
        g_col_2d = p.scratch.temp_field_level_4
        if use_stab && use_mup
            thp = CAP.thermodynamics_params(p.params)
            ᶜρa¹ = Y.c.sgsʲs.:(1).ρa
            ᶜu¹ = ᶜdraft_velocities(Y, p)[1]
            ᶜw¹ = @. lazy(w_component(WVec(ᶜu¹)))
            ᶜu⁰ = ᶜenv_velocity(Y, p)
            ᶜw⁰ = @. lazy(w_component(WVec(ᶜu⁰)))
            set_env_stability_and_mup_gate!(
                g_col_2d, ᶜT⁰, ᶜp, ᶜρa¹, ᶜw¹, Y.c.ρ, ᶜw⁰, ᶜz, z_sfc, ᶜΔz,
                thp, Δθ_0, Δθ_s, M_0,
            )
        elseif use_stab
            thp = CAP.thermodynamics_params(p.params)
            set_env_lower_trop_stability!(g_col_2d, ᶜT⁰, ᶜp, ᶜz, z_sfc, thp)
            @. g_col_2d = env_depth_stability_gate(g_col_2d, Δθ_0, Δθ_s)
        else
            ᶜρa¹ = Y.c.sgsʲs.:(1).ρa
            ᶜu¹ = ᶜdraft_velocities(Y, p)[1]
            ᶜw¹ = @. lazy(w_component(WVec(ᶜu¹)))
            ᶜu⁰ = ᶜenv_velocity(Y, p)
            ᶜw⁰ = @. lazy(w_component(WVec(ᶜu⁰)))
            set_env_mid_trop_updraft_mass_flux!(
                g_col_2d, ᶜρa¹, ᶜw¹, Y.c.ρ, ᶜw⁰, ᶜz, z_sfc, ᶜΔz,
            )
            @. g_col_2d = env_depth_mup_gate(g_col_2d, M_0)
        end
    end

    if LWP_0 > zero_FT
        ᶜdlwp = @. lazy(ᶜρ⁰ * max(zero_FT, ᶜq_lcl⁰) * ᶜΔz)
        smooth_warm_liquid_deck_sum!(
            ᶜlwp_scratch, ᶜq_lcl⁰, ᶜT⁰, ᶜΔz, ᶜdlwp; T_min,
        )
        if use_col_gate
            return _finalize_env_depth_velocity!(
                ᶜw⁰_mp, ᶜlwp_scratch, p.scratch.temp_field_level_4, T_min,
                Y, p, cmp, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜT⁰, w_H, H_0, ΔH, LWP_0, ΔLWP,
                p_neq,
            )
        else
            return _finalize_env_depth_velocity!(
                ᶜw⁰_mp, ᶜlwp_scratch, one_FT, T_min,
                Y, p, cmp, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜT⁰, w_H, H_0, ΔH, LWP_0, ΔLWP,
                p_neq,
            )
        end
    else
        if use_col_gate
            return _finalize_env_depth_velocity!(
                ᶜw⁰_mp, zero_FT, p.scratch.temp_field_level_4, T_min,
                Y, p, cmp, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜT⁰, w_H, H_0, ΔH, LWP_0, ΔLWP,
                p_neq,
            )
        else
            return _finalize_env_depth_velocity!(
                ᶜw⁰_mp, zero_FT, one_FT, T_min,
                Y, p, cmp, ᶜq_lcl⁰, ᶜq_icl⁰, ᶜT⁰, w_H, H_0, ΔH, LWP_0, ΔLWP,
                p_neq,
            )
        end
    end
end

import Thermodynamics as TD
import ClimaUtilities
import ClimaCore.Operators
import ClimaUtilities.TimeVaryingInputs: evaluate!
import CloudMicrophysics as CM
import ..Parameters as CAP
import ..PrescribedCloudInRadiation
import ..lazy
import ..specific
import ..NonEquilibriumMicrophysics
import ..NonEquilibriumMicrophysics1M

"""
    update_atmospheric_state!(integrator)
    update_atmospheric_state!(radiation_mode, integrator)

Copy the current model state into the RRTMGP solver's input arrays; return `nothing`.

Called once per radiation callback, i.e. every `dt_rad`, before `RRTMGP.update_fluxes!`.
The one-argument method dispatches on `integrator.p.atmos.radiation_mode`. Which inputs are
refreshed depends on the mode:

  - `GrayRadiation`: temperature and pressure only.
  - All other modes: temperature and pressure, relative humidity and the water vapor volume
    mixing ratio, the prescribed trace gases, and the aerosol column mass densities.
  - `AllSkyRadiation` and `AllSkyRadiationWithClearSkyDiagnostics`: additionally the cloud
    water paths, cloud fraction, and effective radii.

Surface albedo and insolation are *not* set here; the callback sets them separately with
`set_surface_albedo!` and `set_insolation_variables!` after this function returns.

All updates write into arrays owned by `p.radiation.rrtmgp_solver`, accessed through the
`RRTMGP` getters. See the radiation docs page, docs/src/radiation.md.
"""
update_atmospheric_state!(integrator) =
    update_atmospheric_state!(integrator.p.atmos.radiation_mode, integrator)

function update_atmospheric_state!(radiation_mode::GrayRadiation, integrator)
    # update temperature & pressure
    update_temperature_pressure!(integrator)
    return nothing
end

function update_atmospheric_state!(radiation_mode::R, integrator) where {R}
    # update temperature & pressure
    update_temperature_pressure!(integrator)
    # update relative humidity
    update_relative_humidity!(integrator)
    # update gas concentrations (volume mixing ratios)
    update_volume_mixing_ratios!(integrator)
    # update aerosol concentrations
    update_aerosol_concentrations!(integrator)
    # update cloud properties
    if radiation_mode isa AllSkyRadiation ||
       radiation_mode isa AllSkyRadiationWithClearSkyDiagnostics
        update_cloud_properties!(integrator)
    end
    return nothing
end

import RRTMGP

"""
    update_temperature_pressure!(integrator)

Copy the surface temperature, layer temperature, and layer pressure into the RRTMGP solver
inputs; return `nothing`.

Reads `ᶜp`, `ᶜT`, and `sfc_conditions.T_sfc` from `p.precomputed` and writes them through
the `RRTMGP.surface_temperature`, `RRTMGP.layer_pressure`, and `RRTMGP.layer_temperature`
getters. Temperatures outside the lookup-table bounds are clipped by RRTMGP itself, in its
own input preparation, so no clamping is applied here.
"""
function update_temperature_pressure!((; u, p, t)::I) where {I}
    (; ᶜp, ᶜT, sfc_conditions) = p.precomputed
    model = p.radiation.rrtmgp_solver

    # update surface temperature
    RRTMGP.surface_temperature(model) .= Fields.field2array(sfc_conditions.T_sfc)
    # update layer pressure
    RRTMGP.layer_pressure(model) .= Fields.field2array(ᶜp)
    # update layer temperature (RRTMGP clamps it to the lookup-table bounds
    # in its own input preparation, `RRTMGP.clip!`)
    RRTMGP.layer_temperature(model) .= Fields.field2array(ᶜT)
    return nothing
end

"""
    update_relative_humidity!(integrator)

Update the layer relative humidity and the water vapor volume mixing ratio in the RRTMGP
solver inputs; return `nothing`.

By default both are diagnosed from the model state, with relative humidity clipped to
`[0, 1]`. When `radiation_mode.idealized_h2o` is set, the relative humidity is instead
prescribed as a uniform value that ramps linearly from 0 to 0.6 over the first 30 days (to
absorb the shock of an unrealistic initial condition), and the corresponding `q_tot` is
filtered to be monotonically decreasing with height before being converted to a vapor
volume mixing ratio, assuming `q_vap = q_tot`.

Reads `ᶜT`, `ᶜp`, `ᶜq_tot_nonneg`, `ᶜq_liq`, and `ᶜq_ice` from `p.precomputed`.
"""
function update_relative_humidity!((; u, p, t)::I) where {I}
    (; radiation_mode) = p.atmos
    (; rrtmgp_solver) = p.radiation
    thermo_params = CAP.thermodynamics_params(p.params)
    FT = eltype(thermo_params)
    (; ᶜT, ᶜp, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    ᶜrh = Fields.array2field(RRTMGP.layer_relative_humidity(rrtmgp_solver), axes(u.c))
    ᶜvmr_h2o = Fields.array2field(
        RRTMGP.volume_mixing_ratio(rrtmgp_solver, "h2o"),
        axes(u.c),
    )
    if radiation_mode.idealized_h2o
        # slowly increase the relative humidity from 0 to 0.6 to account for
        # the fact that we have a very unrealistic initial condition
        max_relative_humidity = FT(0.6)
        t_increasing_humidity = FT(60 * 60 * 24 * 30)
        if FT(t) < t_increasing_humidity
            max_relative_humidity *= FT(t) / t_increasing_humidity
        end
        @. ᶜrh = max_relative_humidity

        # temporarily store ᶜq_tot in ᶜvmr_h2o
        ᶜq_tot = ᶜvmr_h2o
        @. ᶜq_tot =
            max_relative_humidity *
            TD.q_vap_saturation(thermo_params, ᶜT, u.c.ρ, ᶜq_liq, ᶜq_ice)

        # filter ᶜq_tot so that it is monotonically decreasing with z
        for i in 2:Spaces.nlevels(axes(ᶜq_tot))
            level = Fields.field_values(Spaces.level(ᶜq_tot, i))
            prev_level = Fields.field_values(Spaces.level(ᶜq_tot, i - 1))
            @. level = min(level, prev_level)
        end

        # assume that ᶜq_vap = ᶜq_tot when computing ᶜvmr_h2o
        @. ᶜvmr_h2o = TD.vol_vapor_mixing_ratio(thermo_params, ᶜq_tot)
    else
        @. ᶜvmr_h2o =
            TD.vol_vapor_mixing_ratio(
                thermo_params,
                ᶜq_tot_nonneg,
                ᶜq_liq,
                ᶜq_ice,
            )
        @. ᶜrh = min(
            max(
                TD.relative_humidity(
                    thermo_params,
                    ᶜT,
                    ᶜp,
                    ᶜq_tot_nonneg,
                    ᶜq_liq,
                    ᶜq_ice,
                ),
                0,
            ),
            1,
        )
    end

    return nothing
end

"""
    update_volume_mixing_ratios!(integrator)

Update the prescribed trace-gas volume mixing ratios in the RRTMGP solver inputs; return
`nothing`.

Only gases configured as time-varying are touched: ozone is evaluated from its
`TimeVaryingInput` into `p.tracers.o3` and copied into the solver's `"o3"` profile, and
carbon dioxide is evaluated and set as a single global mean value. Gases held fixed keep
the values seeded at solver construction. Water vapor is handled by
`update_relative_humidity!`.
"""
function update_volume_mixing_ratios!((; u, p, t)::I) where {I}
    (; rrtmgp_solver) = p.radiation

    if :o3 in propertynames(p.tracers)
        evaluate!(p.tracers.o3, p.tracers.prescribed_o3_timevaryinginput, t)

        ᶜvmr_o3 = Fields.array2field(
            RRTMGP.volume_mixing_ratio(rrtmgp_solver, "o3"),
            axes(u.c),
        )
        @. ᶜvmr_o3 = p.tracers.o3
    end
    if :co2 in propertynames(p.tracers)
        evaluate!(p.tracers.co2, p.tracers.prescribed_co2_timevaryinginput, t)

        if pkgversion(ClimaUtilities) < v"0.1.21"
            RRTMGP.set_volume_mixing_ratio!(rrtmgp_solver, "co2", p.tracers.co2)
        else
            RRTMGP.set_volume_mixing_ratio!(rrtmgp_solver, "co2", p.tracers.co2[])
        end
    end

    return nothing
end

"""
    update_aerosol_concentrations!(integrator)

Update the prescribed aerosol fields and the RRTMGP aerosol column mass densities; return
`nothing`.

Each prescribed aerosol field is first evaluated from its `TimeVaryingInput` at the current
time. Then, if `radiation_mode.aerosol_radiation` is enabled, the specific mass of each
supported species is converted to a layer column mass density, `ρ q_aero Δz` [kg/m²], and
written into the solver; species absent from the configuration are set to zero.

The supported species are dust (5 size bins), sea salt (5 size bins), sulfate, hydrophilic
and hydrophobic black carbon, and hydrophilic and hydrophobic organic carbon.
"""
function update_aerosol_concentrations!((; u, p, t)::I) where {I}
    (; radiation_mode) = p.atmos
    (; rrtmgp_solver) = p.radiation
    if :prescribed_aerosols_field in propertynames(p.tracers)
        for (key, tv) in pairs(p.tracers.prescribed_aerosol_timevaryinginputs)
            field = getproperty(p.tracers.prescribed_aerosols_field, key)
            evaluate!(field, tv, t)
        end
    end

    # RRTMGP needs effective radius in microns
    if radiation_mode.aerosol_radiation
        ᶜΔz = Fields.Δz_field(u.c)

        more_dust_aerosols = (
            ("dust1", :DST01),
            ("dust2", :DST02),
            ("dust3", :DST03),
            ("dust4", :DST04),
            ("dust5", :DST05),
        )

        more_ssl_aerosols = (
            ("sea_salt1", :SSLT01),
            ("sea_salt2", :SSLT02),
            ("sea_salt3", :SSLT03),
            ("sea_salt4", :SSLT04),
            ("sea_salt5", :SSLT05),
        )

        aerosol_names_pair = [
            more_dust_aerosols...,
            more_ssl_aerosols...,
            ("sulfate", :SO4),
            ("black_carbon_rh", :CB2),
            ("black_carbon", :CB1),
            ("organic_carbon_rh", :OC2),
            ("organic_carbon", :OC1),
        ]

        for (rrtmgp_aerosol_name, prescribed_aerosol_name) in aerosol_names_pair

            ᶜaero_conc = Fields.array2field(
                RRTMGP.aerosol_column_mass_density(rrtmgp_solver, rrtmgp_aerosol_name),
                axes(u.c),
            )
            if prescribed_aerosol_name in
               propertynames(p.tracers.prescribed_aerosols_field)
                aerosol_field = getproperty(
                    p.tracers.prescribed_aerosols_field,
                    prescribed_aerosol_name,
                )
                @. ᶜaero_conc = aerosol_field * u.c.ρ * ᶜΔz
            else
                @. ᶜaero_conc = 0
            end
        end
    end

    return nothing
end

"""
    ᶜcloud_liquid_water_content(microphysics_model, u, ᶜq_liq)
    ᶜcloud_ice_water_content(microphysics_model, u, ᶜq_ice)

Return the cloud condensate specific contents seen by radiation [kg/kg].

With `NonEquilibriumMicrophysics` the precomputed `ᶜq_liq` and `ᶜq_ice` also include
precipitation (`q_lcl + q_rai` and `q_icl + q_sno`), which must not contribute to cloud
optics, so these methods return a lazy broadcast of the prognostic cloud condensate alone,
floored at zero. For every other microphysics model the precomputed values already exclude
precipitation and are passed through unchanged.

Called from `update_cloud_properties!`.
"""
ᶜcloud_liquid_water_content(::NonEquilibriumMicrophysics, u, ᶜq_liq) =
    @. lazy(max(0, specific(u.c.ρq_lcl, u.c.ρ)))
ᶜcloud_liquid_water_content(microphysics_model, u, ᶜq_liq) = ᶜq_liq
ᶜcloud_ice_water_content(::NonEquilibriumMicrophysics, u, ᶜq_ice) =
    @. lazy(max(0, specific(u.c.ρq_icl, u.c.ρ)))
ᶜcloud_ice_water_content(microphysics_model, u, ᶜq_ice) = ᶜq_ice

"""
    ᶜsnow_water_content(microphysics_model, u)

Return the prognostic snow specific content seen by radiation [kg/kg].

Only microphysics models that carry prognostic snow (`NonEquilibriumMicrophysics1M`) define a
value; calling this on any other model errors, which is how `include_snow` is enforced
against an incompatible scheme. Called from `update_cloud_properties!`.
"""
ᶜsnow_water_content(::NonEquilibriumMicrophysics1M, u) =
    @. lazy(max(0, specific(u.c.ρq_sno, u.c.ρ)))
ᶜsnow_water_content(microphysics_model, u) = error(
    "include_snow is set but microphysics model $(typeof(microphysics_model)) has no \
     prognostic snow (q_sno); use a 1-moment scheme or set include_snow = false",
)

"""
    update_cloud_properties!(integrator)

Update the cloud inputs of the RRTMGP solver; return `nothing`.

Writes the in-cloud liquid and ice water paths, the cloud fraction, and the liquid and ice
effective radii through the `RRTMGP.cloud_liquid_water_path`, `RRTMGP.cloud_ice_water_path`,
`RRTMGP.cloud_fraction`, `RRTMGP.cloud_liquid_effective_radius`, and
`RRTMGP.cloud_ice_effective_radius` getters. Water paths are grid-mean `ρ q Δz` divided by
the cloud fraction (floored at `eps`) to make them in-cloud values, and are converted to
the units RRTMGP expects: g/m² for the paths and microns for the radii. The paths are
the mean in-cloud values; the shortwave solve scales them by the subgrid inhomogeneity
factor afterwards (`solve_fluxes!`). When `radiation_mode.include_snow` is set,
the in-cloud snow water path (from the prognostic `q_sno` of a non-equilibrium
microphysics scheme, via `ᶜsnow_water_content`) and a placeholder constant snow
effective radius are additionally written through `RRTMGP.cloud_snow_water_path` and
`RRTMGP.cloud_snow_effective_radius`. ** Note: the placeholder snow effective radius is
currently too small, and snow is not currently included in cloud_fraction calculations,
meaning that the way it is currently implemented in radiation is not physically correct
and subject to change in the future.

The liquid effective radius follows the Liu and Hallett (1997) parameterization,
evaluated with the prescribed droplet number concentration
`cmc.N_cloud_liquid_droplets` or, when `radiation_mode.aerosol_radiation_nd` is
set, with the droplet number `aerosol_N_cloud_liquid_droplets` diagnosed from the
prescribed submicron CCN mass (`weighted_aerosol_ccn_mass!`). The ice effective
radius is a constant. Both radii are zero where the condensate or
the cloud fraction is zero. Cloud condensate and cloud fraction come from the
model state, or from the ERA5 fields in `p.radiation.prescribed_clouds_field`
when `radiation_mode.cloud isa PrescribedCloudInRadiation`; those prescribed
fields are re-evaluated from their `TimeVaryingInput`s first, regardless of the
branch below.

Nothing is written when `radiation_mode.idealized_clouds` is true, since those
cloud layers are prescribed once at solver construction. Uses
`p.scratch.ᶜtemp_scalar` for the CCN mass.
"""
function update_cloud_properties!((; u, p, t)::I) where {I}
    (; radiation_mode) = p.atmos
    (; rrtmgp_solver) = p.radiation
    (; ᶜcloud_fraction, ᶜq_liq, ᶜq_ice) = p.precomputed
    FT = Spaces.undertype(axes(u.c))
    cmc = CAP.microphysics_cloud_params(p.params)

    if :prescribed_clouds_field in propertynames(p.radiation)
        for (key, tv) in pairs(p.radiation.prescribed_cloud_timevaryinginputs)
            field = getproperty(p.radiation.prescribed_clouds_field, key)
            evaluate!(field, tv, t)
        end
    end

    if !radiation_mode.idealized_clouds
        ᶜΔz = Fields.Δz_field(u.c)
        ᶜlwp = Fields.array2field(
            RRTMGP.cloud_liquid_water_path(rrtmgp_solver),
            axes(u.c),
        )
        ᶜiwp = Fields.array2field(
            RRTMGP.cloud_ice_water_path(rrtmgp_solver),
            axes(u.c),
        )
        ᶜfrac =
            Fields.array2field(RRTMGP.cloud_fraction(rrtmgp_solver), axes(u.c))
        ᶜreliq = Fields.array2field(
            RRTMGP.cloud_liquid_effective_radius(rrtmgp_solver),
            axes(u.c),
        )
        ᶜreice = Fields.array2field(
            RRTMGP.cloud_ice_effective_radius(rrtmgp_solver),
            axes(u.c),
        )
        # RRTMGP needs lwp and iwp in g/m^2
        kg_to_g_factor = 1000
        m_to_um_factor = FT(1e6)
        zero_FT = zero(FT)
        eps_FT = eps(FT)
        cmc_liquid = cmc.liquid
        cloud_liquid_water_content =
            radiation_mode.cloud isa PrescribedCloudInRadiation ?
            p.radiation.prescribed_clouds_field.clwc :
            ᶜcloud_liquid_water_content(p.atmos.microphysics_model, u, ᶜq_liq)
        cloud_ice_water_content =
            radiation_mode.cloud isa PrescribedCloudInRadiation ?
            p.radiation.prescribed_clouds_field.ciwc :
            ᶜcloud_ice_water_content(p.atmos.microphysics_model, u, ᶜq_ice)
        cloud_fraction =
            radiation_mode.cloud isa PrescribedCloudInRadiation ?
            p.radiation.prescribed_clouds_field.cc : ᶜcloud_fraction
        @. ᶜlwp =
            kg_to_g_factor * u.c.ρ * cloud_liquid_water_content * ᶜΔz /
            max(cloud_fraction, eps_FT)
        @. ᶜiwp =
            kg_to_g_factor * u.c.ρ * cloud_ice_water_content * ᶜΔz /
            max(cloud_fraction, eps_FT)
        @. ᶜfrac = cloud_fraction
        # RRTMGP needs effective radius in microns
        aerosol_field =
            :prescribed_aerosols_field in propertynames(p.tracers) ?
            p.tracers.prescribed_aerosols_field : nothing
        ᶜq_liq_in = @. lazy(
            max(zero_FT, cloud_liquid_water_content) /
            max(eps_FT, cloud_fraction),
        )
        if radiation_mode.aerosol_radiation_nd
            # Reference CCN mass of the droplet-number power law, also the CCN mass
            # without prescribed aerosols (droplet number N_0).
            M_0 = FT(4.0e-10)
            ᶜM_ccn = weighted_aerosol_ccn_mass!(
                p.scratch.ᶜtemp_scalar,
                aerosol_field,
                u.c.ρ,
                M_0,
            )
            N_0 = cmc.aerosol_nd_reference_number
            β_N = cmc.aerosol_nd_mass_exponent
            @. ᶜreliq = ifelse(
                (cloud_liquid_water_content > zero_FT) &
                (cloud_fraction > zero_FT),
                CM.CloudDiagnostics.effective_radius_Liu_Hallet_97(
                    cmc_liquid,
                    u.c.ρ,
                    ᶜq_liq_in,
                    aerosol_N_cloud_liquid_droplets(ᶜM_ccn, M_0, N_0, β_N),
                    zero_FT,
                    zero_FT,
                ) * m_to_um_factor,
                zero_FT,
            )
        else
            N_d = cmc.N_cloud_liquid_droplets
            @. ᶜreliq = ifelse(
                (cloud_liquid_water_content > zero_FT) &
                (cloud_fraction > zero_FT),
                CM.CloudDiagnostics.effective_radius_Liu_Hallet_97(
                    cmc_liquid,
                    u.c.ρ,
                    ᶜq_liq_in,
                    N_d,
                    zero_FT,
                    zero_FT,
                ) * m_to_um_factor,
                zero_FT,
            )
        end

        reice_um =
            CM.CloudDiagnostics.effective_radius_const(cmc.ice) * m_to_um_factor
        @. ᶜreice = ifelse(
            (cloud_ice_water_content > zero_FT) & (cloud_fraction > zero_FT),
            reice_um,
            zero_FT,
        )

        # Snow (placeholder): write the in-cloud snow water path and a placeholder
        # snow effective radius through the RRTMGP snow getters, gated on include_snow.
        # RRTMGP reuses the ice optics and clamps the radius to the ice-table maximum
        # (~90 µm), so the constant below only matters up to that ceiling. Snow is
        # normalized to an in-cloud value and (via RRTMGP's cloud mask) radiates only in
        # cloudy layers, matching the liquid/ice treatment.
        # Additionally, snow is not currently included in cloud fraction, and therefore
        # using cloud fraction here is erronous and should be changed in the future.
        if radiation_mode.include_snow
            ᶜswp = Fields.array2field(
                RRTMGP.cloud_snow_water_path(rrtmgp_solver),
                axes(u.c),
            )
            ᶜresno = Fields.array2field(
                RRTMGP.cloud_snow_effective_radius(rrtmgp_solver),
                axes(u.c),
            )
            snow_water_content =
                ᶜsnow_water_content(p.atmos.microphysics_model, u)
            # Placeholder constant snow effective radius [μm]; RRTMGP clamps to ~90 µm
            snow_effective_radius_um = FT(90)
            @. ᶜswp =
                kg_to_g_factor * u.c.ρ * snow_water_content * ᶜΔz /
                max(cloud_fraction, eps_FT)
            @. ᶜresno = ifelse(
                (snow_water_content > zero_FT) & (cloud_fraction > zero_FT),
                snow_effective_radius_um,
                zero_FT,
            )
        end
    end
    return nothing
end

"""
    weighted_aerosol_ccn_mass!(ᶜM_ccn, aerosol_field, ᶜρ, M_0)

Compute ambient submicron soluble CCN mass concentration `ᶜM_ccn` [kg/m³] from
prescribed aerosol mixing ratios [kg/kg] and air density `ᶜρ` [kg/m³]:

    M_ccn = ρ (q_SO4 + 0.5 q_OC2 + 0.1 q_OC1 + q_SSLT01 + 0.25 q_SSLT02),

with negative mixing ratios counted as zero.

Supermicron sea salt (`SSLT03–05`) and dust are excluded. When `aerosol_field`
is `nothing` or holds none of the five CCN species, `ᶜM_ccn` is filled with the
reference concentration `M_0`.
"""
function weighted_aerosol_ccn_mass!(ᶜM_ccn, aerosol_field, ᶜρ, M_0)
    FT = typeof(M_0)
    has(name) = !isnothing(aerosol_field) && hasproperty(aerosol_field, name)
    has(:SO4) || has(:OC2) || has(:OC1) || has(:SSLT01) || has(:SSLT02) ||
        return fill!(ᶜM_ccn, M_0)
    fill!(ᶜM_ccn, zero(FT))
    add_ccn_species!(ᶜM_ccn, aerosol_field, Val(:SO4), FT(1))
    add_ccn_species!(ᶜM_ccn, aerosol_field, Val(:OC2), FT(0.5))
    add_ccn_species!(ᶜM_ccn, aerosol_field, Val(:OC1), FT(0.1))
    add_ccn_species!(ᶜM_ccn, aerosol_field, Val(:SSLT01), FT(1))
    add_ccn_species!(ᶜM_ccn, aerosol_field, Val(:SSLT02), FT(0.25))
    @. ᶜM_ccn *= ᶜρ
    return ᶜM_ccn
end

# Add `w` times the nonnegative mixing ratio of the species `name`, if prescribed.
@inline function add_ccn_species!(ᶜM_ccn, aerosol_field, ::Val{name}, w) where {name}
    hasproperty(aerosol_field, name) || return
    ᶜq = getproperty(aerosol_field, name)
    @. ᶜM_ccn += w * max(zero(w), ᶜq)
end

"""
    aerosol_N_cloud_liquid_droplets(M_ccn, M_0, N_0, β_N)

Return the cloud liquid droplet number concentration [1/m³] diagnosed from
ambient submicron CCN mass concentration `M_ccn` [kg/m³] by the
Boucher–Lohmann power law about the reference mass concentration `M_0`
[kg/m³], at which it gives `N_0`:

    N_raw = N_0 (M_ccn / M_0)^β_N,
    N_d   = max(N_min, N_raw / (1 + (N_raw / N_max)^4)^(1/4)),

with `N_min = 2.5e7` and `N_max = 3.5e8` m⁻³ (25 and 350 cm⁻³). The power law
holds to within 3 % up to `N_max / 2`; above, the droplet number saturates
smoothly toward `N_max`, as activation becomes limited by the updraft
supersaturation at high CCN loading.
"""
@inline function aerosol_N_cloud_liquid_droplets(M_ccn, M_0, N_0, β_N)
    FT = typeof(N_0)
    N_min = FT(2.5e7)
    N_max = FT(3.5e8)
    N_raw = N_0 * (FT(M_ccn) / FT(M_0))^FT(β_N)
    return max(N_min, N_raw / sqrt(sqrt(1 + (N_raw / N_max)^4)))
end

"""
    solve_fluxes!(integrator)

Run the RRTMGP radiative transfer on the solver's current inputs; return `nothing`.
Called from the radiation callback after `update_atmospheric_state!`, the insolation,
and the surface albedo are set; the net flux is read afterwards with
`RRTMGP.net_flux`.

The McICA key is the timestep index, so the cloud sample is reproducible across
restarts. With `p.radiation.ᶜsw_cloud_optical_depth_factor` present, the two bands are
solved separately: the longwave sees the mean in-cloud water paths that
`update_cloud_properties!` wrote, and the shortwave sees them scaled by the
effective-thickness factor `χ` (`set_sw_cloud_optical_depth_factor!`), which is
derived for reflectance and would understate the emissivity of thin clouds. The
shortwave solve reuses the longwave McICA key, as `RRTMGP.update_fluxes!` does, so
both bands sample the same cloud mask. The scaled paths stay in the solver until the
next callback rewrites them, which is why the factor is only allocated for clouds
that are rewritten every call (`get_cloud_cache`). Without the factor, the solve is
the single `RRTMGP.update_fluxes!` call.
"""
function solve_fluxes!((; u, p, t)::I) where {I}
    (; rrtmgp_solver) = p.radiation
    FT = Spaces.undertype(axes(u.c))
    key = UInt32(floor(FT(t) / p.dt))
    if hasproperty(p.radiation, :ᶜsw_cloud_optical_depth_factor)
        RRTMGP.check_values[] && RRTMGP.validate_inputs(rrtmgp_solver)
        RRTMGP.prepare_atmosphere!(rrtmgp_solver)
        RRTMGP.update_lw_fluxes!(rrtmgp_solver, key)
        ᶜχ = p.radiation.ᶜsw_cloud_optical_depth_factor
        ᶜlwp = Fields.array2field(
            RRTMGP.cloud_liquid_water_path(rrtmgp_solver),
            axes(u.c),
        )
        ᶜiwp = Fields.array2field(
            RRTMGP.cloud_ice_water_path(rrtmgp_solver),
            axes(u.c),
        )
        @. ᶜlwp *= ᶜχ
        @. ᶜiwp *= ᶜχ
        RRTMGP.update_sw_fluxes!(rrtmgp_solver)
        RRTMGP.update_net_fluxes!(rrtmgp_solver)
    else
        RRTMGP.update_fluxes!(rrtmgp_solver, key)
    end
    return nothing
end

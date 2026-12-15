# Convert a `C3` surface flux vector to a horizontal-area flux matching `ᶜdivᵥ`
# into cell 1 on both flat and sloped-terrain grids.
@inline _surface_c3_to_horizontal_flux(v, lg) =
    (parent(lg.gⁱʲ)[end] / parent(lg.∂ξ∂x)[end]) * v.u₃

function _step_slab_ocean_turbulent!(Y, p, Δt)
    surface = p.atmos.surface
    !(surface.temperature isa SlabOceanTemperature) && return nothing
    p.atmos.disable_surface_flux_tendency && return nothing

    slab = surface.temperature
    FT = eltype(Y)
    Δt_FT = FT(Δt)
    hcap = slab.ρ_ocean * slab.cp_ocean * slab.depth_ocean
    sfc_cond = p.precomputed.sfc_conditions
    sfc_lg = Fields.local_geometry_field(sfc_cond)

    @. Y.sfc.T -=
        Δt_FT * _surface_c3_to_horizontal_flux(sfc_cond.ρ_flux_h_tot, sfc_lg) / hcap
    if !(p.atmos.microphysics_model isa DryModel)
        @. Y.sfc.water -=
            Δt_FT * _surface_c3_to_horizontal_flux(sfc_cond.ρ_flux_q_tot, sfc_lg)
    end
    return nothing
end

function _step_slab_ocean_precipitation!(Y, p, Δt)
    surface = p.atmos.surface
    !(surface.temperature isa SlabOceanTemperature) && return nothing
    p.atmos.microphysics_model isa DryModel && return nothing

    slab = surface.temperature
    FT = eltype(Y)
    Δt_FT = FT(Δt)
    hcap = slab.ρ_ocean * slab.cp_ocean * slab.depth_ocean
    P_liq = p.precomputed.surface_rain_flux
    P_snow = p.precomputed.surface_snow_flux
    pet = p.precomputed.col_integrated_precip_energy_tendency

    @. Y.sfc.water -= Δt_FT * (P_liq + P_snow)
    @. Y.sfc.T -= Δt_FT * pet / hcap
    return nothing
end

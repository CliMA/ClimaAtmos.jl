#####
##### TKE Dissipation for Eddy Diffusion Closure Used in EDMFX
#####

"""
    tke_dissipation(turbconv_params, ρtke, tke, mixing_length)

Return the TKE dissipation rate per unit volume, `ρ ε_d` [kg m⁻¹ s⁻³]:

    ρ ε_d = c_d * ρtke * sqrt(abs(tke)) / mixing_length,

where `c_d` is the TKE dissipation coefficient
(`tke_dissipation_coefficient`).

# Arguments

  - `turbconv_params`: Turbulence and convection model parameters.
  - `ρtke`: TKE density `ρ * tke` [kg m⁻¹ s⁻²].
  - `tke`: Specific turbulent kinetic energy [m² s⁻²].
  - `mixing_length`: Turbulent mixing length [m].
"""
function tke_dissipation(turbconv_params, ρtke, tke, mixing_length)
    c_d = tke_dissipation_coefficient(turbconv_params)
    FT = eltype(mixing_length)
    # `max(mixing_length, 1)` is a numerical divide-by-zero guard applied at
    # the point of division (dissipation only), not a physical floor on
    # `mixing_length`.
    dissipation_rate_vol =
        c_d * ρtke * sqrt(abs(tke)) / max(mixing_length, FT(1))
    return dissipation_rate_vol
end

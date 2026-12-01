"""
    GATE_III

The GATE Phase III maritime deep-convection setup described in
[Khairoutdinov2009](@cite), with a hydrostatically balanced pressure profile
integrated from surface pressure `p_0 = 101300` Pa up to `65` km using `T` and
`q_tot`. Profiles are sourced from AtmosphericProfilesLibrary:

  - Surface: Monin-Obukhov fluxes (`z0 = 10⁻⁴` m) over a saturated ocean surface
    at fixed `T_sfc = 299.88` K.
  - Large-scale advection: prescribed `GATE_III_dTdt_adv` and `GATE_III_dqtdt`
    tendencies (excluding prescribed radiative cooling so interactive RRTMGP
    radiation supplies radiative heating/cooling).
  - Wind forcing: Newtonian relaxation of horizontal winds toward
    `(GATE_III_u(z), 0)` with a 2-hour timescale via [`GATEForcing`](@ref).
  - Insolation: time-varying insolation at the GATE Phase III array
    (`8.5°N, 23.5°W`, starting `1974-09-01`).

# Examples

```julia
setup = GATE_III(; prognostic_tke = true, thermo_params)
```
"""
struct GATE_III{P}
    prognostic_tke::Bool
    profiles::P
end

GATE_III(; prognostic_tke::Bool, thermo_params) =
    GATE_III(prognostic_tke, gate_iii_profiles(thermo_params))

function gate_iii_profiles(thermo_params)
    FT = eltype(thermo_params)
    T = APL.GATE_III_T(FT)
    q_tot = APL.GATE_III_q_tot(FT)
    p = hydrostatic_pressure_profile(;
        thermo_params,
        p_0 = FT(101300),
        T,
        q_tot,
        z_max = 65000,
    )
    u = APL.GATE_III_u(FT)
    tke = APL.GATE_III_tke(FT)
    dTdt_adv = APL.GATE_III_dTdt_adv(FT)
    prof_dTdt = APL.ΠZProfile((_, z) -> dTdt_adv(z))
    prof_dqtdt = APL.GATE_III_dqtdt(FT)
    return (; T, q_tot, p, u, tke, prof_dTdt, prof_dqtdt)
end

function center_initial_condition(setup::GATE_III, local_geometry, params)
    FT = eltype(params)
    (; z) = local_geometry.coordinates
    (; prognostic_tke, profiles) = setup

    tke = prognostic_tke ? FT(0) : profiles.tke(z)

    return physical_state(;
        T = profiles.T(z),
        p = profiles.p(z),
        q_tot = profiles.q_tot(z),
        u = profiles.u(z),
        tke,
    )
end

function surface_condition(::GATE_III, params)
    FT = eltype(params)
    return (;
        flux_scheme = MoninObukhov(; z0 = FT(1e-4)),
        temperature = AnalyticTemperature(Returns(FT(299.88))),
        overrides = SurfaceBoundaryOverrides(),
    )
end

large_scale_advection_forcing(setup::GATE_III, ::Type{FT}) where {FT} =
    (; prof_dTdt = setup.profiles.prof_dTdt, prof_dqtdt = setup.profiles.prof_dqtdt)

external_forcing(::GATE_III, ::Type{FT}) where {FT} = GATEForcing(FT)

insolation_model(::GATE_III) = TimeVaryingInsolation(;
    start_date = Dates.DateTime(1974, 9, 1),
    latitude = 8.5,
    longitude = -23.5,
)

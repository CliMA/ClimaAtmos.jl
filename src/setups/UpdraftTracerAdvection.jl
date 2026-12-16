"""
    UpdraftTracerAdvection()

A prognostic-EDMF consistency test: total water carried by an updraft of fixed
velocity through a dry, slowly subsiding grid mean.

The temperature is 350 K at every height, in the updraft and in the
environment, the grid-mean density is `ρ = 1 kg/m³`, the grid-mean vertical
velocity is `w = w₀ sin(π z / H)`, with `w₀ = UPDRAFT_TRACER_ADVECTION_W` and
`H = UPDRAFT_TRACER_ADVECTION_Z_TOP` the domain top of the test configuration,
so that it vanishes at both boundaries, and the draft vertical velocity is
`1 m/s`. Run with `advection_test: true`, which keeps both velocities fixed.
The grid-mean velocity makes the grid-mean advection act alongside the draft
advection and the SGS mass flux. The draft occupies
`500 m ≤ z ≤ 1500 m` with the sine-mode profile
`s(z) = sin²(π (z - 500 m) / 1000 m)` of `updraft_tracer_advection_shape`:
area density `ρaʲ = 0.5 s ρ` and total water `q_totʲ = q₀ s`, with
`q₀ = UPDRAFT_TRACER_ADVECTION_Q_TOT`, and no draft elsewhere. The grid-mean
total water is `ρaʲ q_totʲ / ρ`, so the environment starts dry. The high
temperature keeps the air far from saturation, also in the updraft after it
cools adiabatically as it rises, so nothing condenses. The surface exchange
coefficients are
zero, so there are no surface fluxes.

The pointwise construction gives every draft the grid-mean `q_tot` and `mse`,
so the draft values are set in [`overwrite_initial_state!`](@ref). The override
sets the first draft only, so the setup assumes `updraft_number: 1`.

In the exact solution the draft translates upward at `1 m/s`, the grid-mean
total water stays equal to the draft content `ρaʲ q_totʲ`, and the environment
stays dry. The grid-mean density changes with the convergence of the grid-mean
mass flux `ρ w` (about 10% over the 1200 s of the test configuration), and it
also receives the same SGS flux as `ρq_tot`.
"""
struct UpdraftTracerAdvection end

const UPDRAFT_TRACER_ADVECTION_T = 350
const UPDRAFT_TRACER_ADVECTION_Q_TOT = 0.02
const UPDRAFT_TRACER_ADVECTION_AREA = 0.5
const UPDRAFT_TRACER_ADVECTION_W = -0.2
const UPDRAFT_TRACER_ADVECTION_Z_TOP = 4200

# The sine-mode profile `sin²(π (z - 500 m) / 1000 m)` on `500 m ≤ z ≤ 1500 m`,
# zero elsewhere: one smooth bump that goes to zero with zero slope at both ends.
updraft_tracer_advection_shape(z::FT) where {FT} =
    FT(500) <= z <= FT(1500) ? sin(FT(π) * (z - FT(500)) / FT(1000))^2 : FT(0)

function center_initial_condition(::UpdraftTracerAdvection, local_geometry, params)
    FT = eltype(params)
    (; z) = local_geometry.coordinates
    s = updraft_tracer_advection_shape(z)
    draft_area = FT(UPDRAFT_TRACER_ADVECTION_AREA) * s
    q_tot = draft_area * FT(UPDRAFT_TRACER_ADVECTION_Q_TOT) * s
    return physical_state(;
        T = FT(UPDRAFT_TRACER_ADVECTION_T), ρ = FT(1), q_tot, draft_area,
    )
end

function face_initial_condition(::UpdraftTracerAdvection, local_geometry, params)
    FT = eltype(params)
    (; z) = local_geometry.coordinates
    w = FT(UPDRAFT_TRACER_ADVECTION_W) *
        sinpi(z / FT(UPDRAFT_TRACER_ADVECTION_Z_TOP))
    return (; w, w_draft = one(FT))
end

function overwrite_initial_state!(::UpdraftTracerAdvection, Y, thermo_params)
    FT = eltype(thermo_params)
    ᶜz = Fields.coordinate_field(Y.c).z
    ᶜsgs = Y.c.sgsʲs.:1
    grav = TD.Parameters.grav(thermo_params)
    @. ᶜsgs.q_tot =
        FT(UPDRAFT_TRACER_ADVECTION_Q_TOT) * updraft_tracer_advection_shape(ᶜz)
    @. ᶜsgs.mse = TD.moist_static_energy(
        thermo_params, FT(UPDRAFT_TRACER_ADVECTION_T), geopotential(grav, ᶜz),
        ᶜsgs.q_tot, zero(FT), zero(FT),
    )
    return nothing
end

function surface_condition(::UpdraftTracerAdvection, params)
    FT = eltype(params)
    return (;
        flux_scheme = ExchangeCoefficients(; Cd = FT(0), Ch = FT(0)),
        temperature = AnalyticTemperature(Returns(FT(UPDRAFT_TRACER_ADVECTION_T))),
        overrides = nothing,
    )
end

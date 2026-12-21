#=
Two-point and interface fluxes of the flux-form DG dynamics, with Cartesian
momentum. Volume flux: Kennedy-Gruber with the {{ρ}}-weighted two-point
Exner-split pressure and gravity force, kinetic- and potential-energy
preserving (KPEP; Souza et al. 2023). Interface
dissipation: `roe`, `lmars`, or `rusanov`.

State fields: `ρ`, `ρe`, `e`, `p`, `uv` (orthonormal horizontal velocity),
`u1`, `u2`, `u3` (its Cartesian components), `E1`, `E2`, `E3` (horizontal
projections of the Cartesian unit vectors), `λ` (Rusanov speed), `c` (sound
speed), and `ψ` (gravity potential).
=#

"""
    kpep_force_amplitude(cp_d, y_a, y_b)

`{{ρ}} A_ab` with `A_ab = [[ψ]]/2 + c_pd {{θ}} [[Π]]/2`, the two-point Exner-split
pressure-gradient and gravity force of the volume flux (antisymmetric in `a ↔ b`).
"""
@inline kpep_force_amplitude(cp_d, y_a, y_b) =
    (y_a.ρ + y_b.ρ) / 2 * (
        (y_b.ψ - y_a.ψ) / 2 + cp_d * (y_a.θ + y_b.θ) / 2 * (y_b.Π - y_a.Π) / 2
    )

"""
    KPEPAdvectiveFlux(cp_d)

Pressure-free Kennedy-Gruber two-point flux of (ρ, ρe, Cartesian ρu), with mass
flux `m = {{ρ}}{{u_n}}` and energy flux

    F^ρe = m (½ u_a⋅u_b + {{K_v}} + {{Φ}} + {{e_int}}) + {{p}} {{u_n}} − ½ {{ρ}} A_ab [[u_n]],

where `K_v = K − ½|u_h|²` and `{{ρ}} A_ab` is [`kpep_force_amplitude`](@ref).
The `[[u_n]]` term makes the work of that force `m A_ab`, so gravity exchanges
energy only between kinetic and potential energy.
"""
struct KPEPAdvectiveFlux{FT}
    cp_d::FT
end
function (f::KPEPAdvectiveFlux)(nvec_a, nvec_b, y_a, y_b)
    ρ̄ = (y_a.ρ + y_b.ρ) / 2
    p̄ = (y_a.p + y_b.p) / 2
    un_a = y_a.uv' * nvec_a
    un_b = y_b.uv' * nvec_b
    ūn = (un_a + un_b) / 2
    m = ρ̄ * ūn
    ū1 = (y_a.u1 + y_b.u1) / 2
    ū2 = (y_a.u2 + y_b.u2) / 2
    ū3 = (y_a.u3 + y_b.u3) / 2
    uh_a² = y_a.u1^2 + y_a.u2^2 + y_a.u3^2
    uh_b² = y_b.u1^2 + y_b.u2^2 + y_b.u3^2
    uh_ab = y_a.u1 * y_b.u1 + y_a.u2 * y_b.u2 + y_a.u3 * y_b.u3
    # non-horizontal kinetic energy K − ½|u_h|² = e − e_int − Φ − ½|u_h|²
    K̄v =
        (
            (y_a.e - y_a.e_int - y_a.φ - uh_a² / 2) +
            (y_b.e - y_b.e_int - y_b.φ - uh_b² / 2)
        ) / 2
    Φ̄ = (y_a.φ + y_b.φ) / 2
    ē_int = (y_a.e_int + y_b.e_int) / 2
    g = kpep_force_amplitude(f.cp_d, y_a, y_b)
    return (
        ρ = m,
        ρe = m * (uh_ab / 2 + K̄v + Φ̄ + ē_int) + p̄ * ūn -
             g * (un_b - un_a) / 2,
        ρu1 = m * ū1,
        ρu2 = m * ū2,
        ρu3 = m * ū3,
    )
end

"""
    KennedyGruberKPEPFlux(cp_d)

[`KPEPAdvectiveFlux`](@ref) plus the `{{ρ}}`-weighted two-point Exner
and geopotential force in the momentum slots: the volume flux.
"""
struct KennedyGruberKPEPFlux{FT}
    cp_d::FT
end
function (f::KennedyGruberKPEPFlux)(nvec_a, nvec_b, y_a, y_b)
    F = KPEPAdvectiveFlux(f.cp_d)(nvec_a, nvec_b, y_a, y_b)
    g = kpep_force_amplitude(f.cp_d, y_a, y_b)
    return (
        ρ = F.ρ,
        ρe = F.ρe,
        ρu1 = F.ρu1 + g * (y_a.E1' * nvec_a),
        ρu2 = F.ρu2 + g * (y_a.E2' * nvec_a),
        ρu3 = F.ρu3 + g * (y_a.E3' * nvec_a),
    )
end

"""
    KPEPFaceLift(cp_d)

Face lifting of the `KennedyGruberKPEPFlux` force,
`{{ρ}} ([[ψ]]/2 + c_pd {{θ}} [[Π]]/2) n̂`, as a `UVVector`.
"""
struct KPEPFaceLift{FT}
    cp_d::FT
end
(f::KPEPFaceLift)(normal, (ψ⁻, θ⁻, Π⁻, ρ⁻), (ψ⁺, θ⁺, Π⁺, ρ⁺)) =
    (
        (ρ⁻ + ρ⁺) / 2 *
        ((ψ⁺ - ψ⁻) / 2 + f.cp_d * (θ⁻ + θ⁺) / 2 * (Π⁺ - Π⁻) / 2)
    ) * normal

"""
    CentralMinusDissipation(central, dissipation)

Interface flux `central − dissipation/2` over the slots (ρ, ρe, ρu1, ρu2, ρu3).
"""
struct CentralMinusDissipation{C, D}
    central::C
    dissipation::D
end
function (f::CentralMinusDissipation)(normal, (y⁻,), (y⁺,))
    F = f.central(normal, normal, y⁻, y⁺)
    D = f.dissipation(normal, y⁻, y⁺)
    return (
        ρ = F.ρ - D.ρ / 2,
        ρe = F.ρe - D.ρe / 2,
        ρu1 = F.ρu1 - D.ρu1 / 2,
        ρu2 = F.ρu2 - D.ρu2 / 2,
        ρu3 = F.ρu3 - D.ρu3 / 2,
    )
end
rusanov_dissipation_cartesian(normal, y⁻, y⁺) =
    rusanov_dissipation_cartesian(y⁻, y⁺)

# Rusanov dissipation `λ [[y]]` of the conserved variables, λ = max(λ⁻, λ⁺)
# (momentum jumps via `ρ * u_c`). The interface flux subtracts half of it.
function rusanov_dissipation_cartesian(y⁻, y⁺)
    λ = max(y⁻.λ, y⁺.λ)
    return (
        ρ = λ * (y⁺.ρ - y⁻.ρ),
        ρe = λ * (y⁺.ρe - y⁻.ρe),
        ρu1 = λ * (y⁺.ρ * y⁺.u1 - y⁻.ρ * y⁻.u1),
        ρu2 = λ * (y⁺.ρ * y⁺.u2 - y⁻.ρ * y⁻.u2),
        ρu3 = λ * (y⁺.ρ * y⁺.u3 - y⁻.ρ * y⁻.u3),
    )
end

"""
    eos_pressure(thermo_params, ρ, e_int, q_tot, q_liq, q_ice)

Pressure [Pa] of the moist equation of state at a fixed phase partition.
"""
@inline function eos_pressure(thermo_params, ρ, e_int, q_tot, q_liq, q_ice)
    T = TD.air_temperature(thermo_params, e_int, q_tot, q_liq, q_ice)
    return TD.air_pressure(thermo_params, T, ρ, q_tot, q_liq, q_ice)
end

"""
    eos_pressure_derivatives(thermo_params, ρ, e_int, q_tot, q_liq, q_ice)

`(; p, p_ρ, p_e, p_qt, p_ql, p_qi)`: `eos_pressure` and its partial derivatives
in density, specific internal energy, and the water species, by forward-mode AD.
"""
@inline function eos_pressure_derivatives(thermo_params, ρ, e_int, q_tot, q_liq, q_ice)
    p = eos_pressure(thermo_params, ρ, e_int, q_tot, q_liq, q_ice)
    p_ρ = ForwardDiff.derivative(
        x -> eos_pressure(thermo_params, x, e_int, q_tot, q_liq, q_ice),
        ρ,
    )
    p_e = ForwardDiff.derivative(
        x -> eos_pressure(thermo_params, ρ, x, q_tot, q_liq, q_ice),
        e_int,
    )
    p_qt = ForwardDiff.derivative(
        x -> eos_pressure(thermo_params, ρ, e_int, x, q_liq, q_ice),
        q_tot,
    )
    p_ql = ForwardDiff.derivative(
        x -> eos_pressure(thermo_params, ρ, e_int, q_tot, x, q_ice),
        q_liq,
    )
    p_qi = ForwardDiff.derivative(
        x -> eos_pressure(thermo_params, ρ, e_int, q_tot, q_liq, x),
        q_ice,
    )
    return (; p, p_ρ, p_e, p_qt, p_ql, p_qi)
end

"""
    RoeDissipation(thermo_params)

Roe-type wave dissipation `Σ |λ_k| α_k r_k` of (ρ, ρe, Cartesian ρu) at a face,
with the sound speed and species waves from the model's equation of state
(`dg_interface_flux = roe`).
"""
struct RoeDissipation{TP}
    thermo_params::TP
end

function (d::RoeDissipation)(normal, y⁻, y⁺)
    tp = d.thermo_params
    n1 = y⁻.E1' * normal
    n2 = y⁻.E2' * normal
    n3 = y⁻.E3' * normal
    s⁻ = sqrt(y⁻.ρ)
    s⁺ = sqrt(y⁺.ρ)
    ρ̂ = s⁻ * s⁺
    a⁻ = s⁻ / (s⁻ + s⁺)
    a⁺ = 1 - a⁻
    û1 = a⁻ * y⁻.u1 + a⁺ * y⁺.u1
    û2 = a⁻ * y⁻.u2 + a⁺ * y⁺.u2
    û3 = a⁻ * y⁻.u3 + a⁺ * y⁺.u3
    Ĥ = a⁻ * (y⁻.e + y⁻.p / y⁻.ρ) + a⁺ * (y⁺.e + y⁺.p / y⁺.ρ)
    # averaged thermodynamic state and its pressure derivatives
    ê = a⁻ * y⁻.e_int + a⁺ * y⁺.e_int
    q̂t = a⁻ * y⁻.q_tot + a⁺ * y⁺.q_tot
    q̂l = a⁻ * y⁻.q_liq + a⁺ * y⁺.q_liq
    q̂i = a⁻ * y⁻.q_ice + a⁺ * y⁺.q_ice
    (; p, p_ρ, p_e, p_qt, p_ql, p_qi) =
        eos_pressure_derivatives(tp, ρ̂, ê, q̂t, q̂l, q̂i)
    ĉ = sqrt(p_ρ + p * p_e / ρ̂^2)
    κ̂ = p_e / ρ̂
    ûn = û1 * n1 + û2 * n2 + û3 * n3
    Δρ = y⁺.ρ - y⁻.ρ
    Δp = y⁺.p - y⁻.p
    Δu1 = y⁺.u1 - y⁻.u1
    Δu2 = y⁺.u2 - y⁻.u2
    Δu3 = y⁺.u3 - y⁻.u3
    Δun = Δu1 * n1 + Δu2 * n2 + Δu3 * n3
    α₊ = (Δp + ρ̂ * ĉ * Δun) / (2 * ĉ^2)
    α₋ = (Δp - ρ̂ * ĉ * Δun) / (2 * ĉ^2)
    α₀ = Δρ - Δp / ĉ^2
    s₊ = abs(ûn + ĉ)
    s₋ = abs(ûn - ĉ)
    s₀ = max(abs(ûn), ĉ / 20)
    Δut1 = Δu1 - Δun * n1
    Δut2 = Δu2 - Δun * n2
    Δut3 = Δu3 - Δun * n3
    B = Ĥ - ĉ^2 / κ̂
    # species waves: energy carried by the water the tracer penalties move
    λq = max(y⁻.λq, y⁺.λq)
    λqc = max(y⁻.λqc, y⁺.λqc)
    Dρe_q =
        -(ρ̂ / p_e) * (
            λq * p_qt * (y⁺.q_tot - y⁻.q_tot) +
            λqc * (
                p_ql * (y⁺.q_liq - y⁻.q_liq) + p_qi * (y⁺.q_ice - y⁻.q_ice)
            )
        )
    Dρ = s₊ * α₊ + s₋ * α₋ + s₀ * α₀
    Dρu1 =
        s₊ * α₊ * (û1 + ĉ * n1) + s₋ * α₋ * (û1 - ĉ * n1) +
        s₀ * (α₀ * û1 + ρ̂ * Δut1)
    Dρu2 =
        s₊ * α₊ * (û2 + ĉ * n2) + s₋ * α₋ * (û2 - ĉ * n2) +
        s₀ * (α₀ * û2 + ρ̂ * Δut2)
    Dρu3 =
        s₊ * α₊ * (û3 + ĉ * n3) + s₋ * α₋ * (û3 - ĉ * n3) +
        s₀ * (α₀ * û3 + ρ̂ * Δut3)
    Dρe =
        s₊ * α₊ * (Ĥ + ĉ * ûn) + s₋ * α₋ * (Ĥ - ĉ * ûn) +
        s₀ * (α₀ * B + ρ̂ * (û1 * Δut1 + û2 * Δut2 + û3 * Δut3)) + Dρe_q
    return (ρ = Dρ, ρe = Dρe, ρu1 = Dρu1, ρu2 = Dρu2, ρu3 = Dρu3)
end

"""
    LMARSDissipation(ε)

Dissipation of the low-Mach approximate Riemann solver (Chen et al. 2013),
with contact speed floor `ε c` (`dg_interface_flux = lmars`).
"""
struct LMARSDissipation{FT}
    ε::FT
end

"""
    lmars_carried_rate(F, y⁻, y⁺, ε)

Upwind rate `max(|F|, ε {{ρ}}{{c}})` [kg m⁻² s⁻¹] of quantities carried by the
LMARS interface mass flux `F`.
"""
@inline lmars_carried_rate(F, y⁻, y⁺, ε) =
    max(abs(F), ε * (y⁻.ρ + y⁺.ρ) / 2 * (y⁻.c + y⁺.c) / 2)

function (d::LMARSDissipation)(normal, y⁻, y⁺)
    n1 = y⁻.E1' * normal
    n2 = y⁻.E2' * normal
    n3 = y⁻.E3' * normal
    ρ̄ = (y⁻.ρ + y⁺.ρ) / 2
    c̄ = (y⁻.c + y⁺.c) / 2
    un⁻ = y⁻.uv' * normal
    un⁺ = y⁺.uv' * normal
    Δp = y⁺.p - y⁻.p
    u_star = (un⁻ + un⁺) / 2 - Δp / (2 * ρ̄ * c̄)
    s = max(abs(u_star), d.ε * c̄)
    Dρ = Δp / c̄ + s * (y⁺.ρ - y⁻.ρ)
    r = lmars_carried_rate(ρ̄ * (un⁻ + un⁺) / 2 - Dρ / 2, y⁻, y⁺, d.ε)
    h⁻ = y⁻.e + y⁻.p / y⁻.ρ
    h⁺ = y⁺.e + y⁺.p / y⁺.ρ
    # acoustic pressure correction p* − {{p}} = −a/2 and its work on {{u_n}}, so
    # the kinetic energy it removes on each side reappears there as heat
    a = ρ̄ * c̄ * (un⁺ - un⁻)
    return (
        ρ = Dρ,
        ρe = Dρ * (h⁻ + h⁺) / 2 + r * (h⁺ - h⁻) + a * (un⁻ + un⁺) / 2,
        ρu1 = Dρ * (y⁻.u1 + y⁺.u1) / 2 + r * (y⁺.u1 - y⁻.u1) + a * n1,
        ρu2 = Dρ * (y⁻.u2 + y⁺.u2) / 2 + r * (y⁺.u2 - y⁻.u2) + a * n2,
        ρu3 = Dρ * (y⁻.u3 + y⁺.u3) / 2 + r * (y⁺.u3 - y⁻.u3) + a * n3,
    )
end

"""
    carried_upwind_rate(interface, F, y⁻, y⁺)

Upwind rate [kg m⁻² s⁻¹] of quantities carried by the interface mass flux `F`:
the LMARS rate for `lmars`, zero otherwise.
"""
carried_upwind_rate(interface, F, y⁻, y⁺) = zero(F)
carried_upwind_rate(
    f::CentralMinusDissipation{<:Any, <:LMARSDissipation},
    F,
    y⁻,
    y⁺,
) = lmars_carried_rate(F, y⁻, y⁺, f.dissipation.ε)

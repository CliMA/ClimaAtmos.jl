#=
Unit tests for the interface dissipations of the flux-form DG dynamics
(`dg_interface_flux = roe`, `lmars`, `rusanov`): consistency at equal states,
kinetic-energy and entropy production, the LMARS upwind fluxes, and the
low-Mach agreement of LMARS with the Roe acoustic waves; and the kinetic- and
potential-energy preservation of the volume flux.
=#
using Test
using Random
import ClimaAtmos as CA
import ClimaCore.Geometry as Geometry
import ClimaAtmos: TD

const FT = Float64
const thermo_params = CA.Parameters.thermodynamics_params(CA.ClimaAtmosParameters(FT))
const R_d = TD.Parameters.R_d(thermo_params)
const cv_d = TD.Parameters.cv_d(thermo_params)
const cp_d = thermo_params.cp_d
const normal = Geometry.UVVector(FT(1), FT(0))

# Dry face state on a plane (Cartesian = local frame) at geopotential Φ, with
# the equation-of-state pressure and sound speed of `(ρ, e_int)`. The two-point
# gravity inputs are uniform, so the Kennedy-Gruber KPEP central flux carries no force.
function face_state(ρ, e_int, uE, uN; Φ = FT(0))
    z = zero(FT)
    T = TD.air_temperature(thermo_params, e_int, z, z, z)
    p = CA.eos_pressure(thermo_params, ρ, e_int, z, z, z)
    (; p_ρ, p_e) = CA.eos_pressure_derivatives(thermo_params, ρ, e_int, z, z, z)
    c = sqrt(p_ρ + p * p_e / ρ^2)
    e = e_int + (uE^2 + uN^2) / 2 + Φ
    return (;
        ρ, ρe = ρ * e, e, p,
        uv = Geometry.UVVector(uE, uN), u1 = uE, u2 = uN, u3 = z,
        E1 = Geometry.UVVector(FT(1), z), E2 = Geometry.UVVector(z, FT(1)),
        E3 = Geometry.UVVector(z, z),
        λ = hypot(uE, uN) + c, c, φ = Φ, e_int, T,
        q_tot = z, q_liq = z, q_ice = z, λq = z, λqc = z,
        ψ = z, θ = z, Π = one(FT),
    )
end

# e_int = c_v,d (T − T₀) with T between 220 and 300 K
random_state(rng; Φ = FT(0)) = face_state(
    FT(0.3 + 0.9 * rand(rng)),
    FT(cv_d * (220 + 80 * rand(rng) - 273.16)),
    FT(40 * (rand(rng) - 0.5)),
    FT(40 * (rand(rng) - 0.5));
    Φ,
)

kinetic_energy(y) = (y.u1^2 + y.u2^2 + y.u3^2) / 2

# Entropy variables of η = −ρs, s = c_v,d ln T − R_d ln ρ, for the conserved
# vector (ρ, ρe, ρu1, ρu2, ρu3) with e including Φ.
function entropy_variables(y)
    s = cv_d * log(y.T) - R_d * log(y.ρ)
    return (
        ρ = -s + (y.e_int + y.p / y.ρ + y.φ - kinetic_energy(y)) / y.T,
        ρe = -1 / y.T,
        ρu1 = y.u1 / y.T,
        ρu2 = y.u2 / y.T,
        ρu3 = y.u3 / y.T,
    )
end
dot5(a, b) = a.ρ * b.ρ + a.ρe * b.ρe + a.ρu1 * b.ρu1 + a.ρu2 * b.ρu2 + a.ρu3 * b.ρu3
# The entropy production of the interface flux `central − D/2` relative to the
# central flux is −[[v]]⋅D/2, so the dissipation is entropy stable iff [[v]]⋅D ≥ 0.
face_production(D, a, b) =
    dot5(map(-, entropy_variables(b), entropy_variables(a)), D)

const dissipations = (
    rusanov = CA.rusanov_dissipation_cartesian,
    roe = CA.RoeDissipation(thermo_params),
    lmars = CA.LMARSDissipation(FT(0.05)),
)

@testset "DG interface dissipations" begin
    rng = Random.MersenneTwister(1234)

    @testset "vanish for equal states: $name" for (name, d) in pairs(dissipations)
        for _ in 1:20
            y = random_state(rng; Φ = FT(2e4 * rand(rng)))
            @test all(x -> abs(x) <= 1e-12 * abs(y.ρe), values(d(normal, y, y)))
        end
    end

    @testset "rusanov dissipation is an entropy sink" begin
        for _ in 1:2000
            Φ = FT(2e4 * rand(rng))
            a, b = random_state(rng; Φ), random_state(rng; Φ)
            @test face_production(dissipations.rusanov(normal, a, b), a, b) >= 0
        end
    end

    # The Roe flux has no entropy fix, so its sign is measured rather than
    # guaranteed: at atmospheric (subsonic) states its acoustic and contact
    # waves are entropy sinks up to the floor of the contact speed.
    @testset "roe dissipation is an entropy sink at subsonic states" begin
        for _ in 1:2000
            Φ = FT(2e4 * rand(rng))
            a, b = random_state(rng; Φ), random_state(rng; Φ)
            @test face_production(dissipations.roe(normal, a, b), a, b) >= 0
        end
    end

    @testset "roe dissipation is an entropy sink for small jumps" begin
        for _ in 1:2000
            Φ = FT(2e4 * rand(rng))
            a = random_state(rng; Φ)
            δ = FT(1e-3)
            b = face_state(
                a.ρ * (1 + δ * (rand(rng) - 0.5)),
                a.e_int + cv_d * a.T * δ * (rand(rng) - 0.5),
                a.u1 + 40δ * (rand(rng) - 0.5),
                a.u2 + 40δ * (rand(rng) - 0.5);
                Φ,
            )
            @test face_production(dissipations.roe(normal, a, b), a, b) >= 0
        end
    end

    # Face kinetic-energy production of the LMARS dissipation,
    # −([[u]]·D_ρu − [[K]]D_ρ)/2: the D_ρ{{u}} part cancels, the upwind and acoustic
    # parts are sinks.
    @testset "lmars kinetic-energy sink (floor $ε)" for ε in (FT(0), FT(0.05))
        d = CA.LMARSDissipation(ε)
        for _ in 1:500
            y⁻, y⁺ = random_state(rng), random_state(rng)
            D = d(normal, y⁻, y⁺)
            sink =
                (y⁺.u1 - y⁻.u1) * D.ρu1 + (y⁺.u2 - y⁻.u2) * D.ρu2 +
                (y⁺.u3 - y⁻.u3) * D.ρu3 -
                (kinetic_energy(y⁺) - kinetic_energy(y⁻)) * D.ρ
            @test sink >= -1e-9 * abs(D.ρ) * kinetic_energy(y⁻)
        end
    end

    # Across a pure velocity jump (equal ρ and e_int) LMARS moves no mass, and
    # the internal energy ρe − ρK it adds is non-negative on each side: side −
    # receives +D/2 and side + receives −D/2.
    @testset "lmars heats both sides of a velocity jump (floor $ε)" for ε in
                                                                        (FT(0), FT(0.05))
        d = CA.LMARSDissipation(ε)
        for _ in 1:500
            y = random_state(rng)
            side() = face_state(
                y.ρ,
                y.e_int,
                FT(40 * (rand(rng) - 0.5)),
                FT(40 * (rand(rng) - 0.5)),
            )
            y⁻, y⁺ = side(), side()
            D = d(normal, y⁻, y⁺)
            @test D.ρ == 0
            work(y) = y.u1 * D.ρu1 + y.u2 * D.ρu2 + y.u3 * D.ρu3
            scale = y.ρ * y.c * 40^2
            @test D.ρe - work(y⁻) >= -1e-10 * scale
            @test work(y⁺) - D.ρe >= -1e-10 * scale
        end
    end

    # Pure LMARS on the KPEP central flux: the mass flux is ρ^up u*, every
    # carried quantity is upwinded by it, and the interface pressure
    # p* = {{p}} − ρ̄c̄[[u_n]]/2 enters the normal momentum, and its correction
    # does work on {{u_n}} in the energy.
    @testset "pure lmars fluxes" begin
        central = CA.KPEPAdvectiveFlux(cp_d)
        interface = CA.CentralMinusDissipation(central, CA.LMARSDissipation(FT(0)))
        for _ in 1:200
            y⁻, y⁺ = random_state(rng), random_state(rng)
            F = interface(normal, (y⁻,), (y⁺,))
            ρ̄ = (y⁻.ρ + y⁺.ρ) / 2
            c̄ = (y⁻.c + y⁺.c) / 2
            u_star = (y⁻.u1 + y⁺.u1) / 2 - (y⁺.p - y⁻.p) / (2 * ρ̄ * c̄)
            up = u_star >= 0 ? y⁻ : y⁺
            Fρ = up.ρ * u_star
            @test F.ρ ≈ Fρ rtol = 1e-12 atol = 1e-12
            @test CA.carried_upwind_rate(interface, F.ρ, y⁻, y⁺) ≈ abs(Fρ)
            # relative to the central part G, which carries {{χ}} on the
            # central mass flux G.ρ: F − G = F_ρ χ^up − G.ρ{{χ}}
            G = central(normal, normal, y⁻, y⁺)
            carried(χ) = Fρ * χ(up) - G.ρ * (χ(y⁻) + χ(y⁺)) / 2
            a = ρ̄ * c̄ * (y⁺.u1 - y⁻.u1) / 2
            @test F.ρu1 - G.ρu1 ≈ carried(y -> y.u1) - a rtol = 1e-10 atol = 1e-8
            @test F.ρu2 - G.ρu2 ≈ carried(y -> y.u2) rtol = 1e-10 atol = 1e-8
            @test F.ρe - G.ρe ≈
                  carried(y -> y.e + y.p / y.ρ) - a * (y⁻.u1 + y⁺.u1) / 2 rtol =
                1e-10 atol = 1e-4
        end
    end

    # At low Mach number the acoustic part of LMARS equals that of the Roe
    # dissipation: an isentropic jump with a small normal-velocity jump.
    @testset "lmars matches the roe acoustic waves at low Mach" begin
        ρ = FT(1)
        e_int = FT(0)
        p = CA.eos_pressure(thermo_params, ρ, e_int, FT(0), FT(0), FT(0))
        Δρ = FT(1e-4)
        δu = FT(0.05)
        y⁻ = face_state(ρ, e_int, δu, FT(0))
        y⁺ = face_state(ρ + Δρ, e_int + p / ρ^2 * Δρ, -δu, FT(0))
        Dl = CA.LMARSDissipation(FT(0))(normal, y⁻, y⁺)
        Dr = dissipations.roe(normal, y⁻, y⁺)
        @test Dl.ρ ≈ Dr.ρ rtol = 1e-2
        @test Dl.ρu1 ≈ Dr.ρu1 rtol = 1e-2
    end

    # Kinetic- and potential-energy preservation of the volume flux: the
    # internal-energy tendency that the pair (a, b) implies at node a,
    # ∂ₜ(ρe) − u⋅∂ₜ(ρu) + ½|u|² ∂ₜρ − (Φ + e_int) ∂ₜρ, is independent of Φ at
    # fixed reference geopotential Φ_r (ψ = Φ − Φ_r).
    @testset "kpep volume flux keeps Φ out of internal energy" begin
        volume_flux = CA.KennedyGruberKPEPFlux(cp_d)
        with_potential(y, Φ, Φ_r) = merge(
            y,
            (; φ = Φ, ψ = Φ - Φ_r, e = y.e - y.φ + Φ, ρe = y.ρ * (y.e - y.φ + Φ)),
        )
        function internal_energy_rate(a, b)
            F = volume_flux(normal, normal, a, b)
            dρ, dρe, dρu1, dρu2 = -2 * F.ρ, -2 * F.ρe, -2 * F.ρu1, -2 * F.ρu2
            dρK = a.u1 * dρu1 + a.u2 * dρu2 - kinetic_energy(a) * dρ
            return dρe - dρK - (a.φ + a.e_int) * dρ
        end
        for _ in 1:500
            a, b = map(1:2) do _
                merge(
                    random_state(rng),
                    (; θ = FT(10 * (rand(rng) - 0.5)), Π = FT(0.8 + 0.2 * rand(rng))),
                )
            end
            Φ_ra, Φ_rb, Φa, Φb, Φa′, Φb′ = ntuple(_ -> FT(2e4 * rand(rng)), 6)
            r = internal_energy_rate(
                with_potential(a, Φa, Φ_ra),
                with_potential(b, Φb, Φ_rb),
            )
            r′ = internal_energy_rate(
                with_potential(a, Φa′, Φ_ra),
                with_potential(b, Φb′, Φ_rb),
            )
            @test r′ ≈ r rtol = 1e-10 atol = 1e-6
        end
    end
end

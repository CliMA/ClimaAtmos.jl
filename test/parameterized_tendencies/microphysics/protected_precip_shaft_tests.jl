#=
Tests of the parts of the protected convective precipitation shafts of the
coupled 1M EDMFX sweep: the parameter validation, the export fraction and the
gate on the snow export, the connected cloud depth, and the bounds on
evaporation and melting. `coupled_microphysics_sweep_tests.jl` tests the shafts
within the sweep.
=#

using Test
import ClimaAtmos as CA

const TD = CA.TD
const CAP = CA.CAP

function make_params(::Type{FT}, overrides = (;)) where {FT}
    td = CA.create_toml_dict(FT)
    for (k, v) in pairs(overrides)
        td.data[String(k)] = Dict{Any, Any}("value" => FT(v), "type" => "float")
    end
    return CA.ClimaAtmosParameters(td)
end

@testset "Shaft parameter validation" begin
    for invalid in (
        (; edmf_rain_shaft_export_timescale = -1),
        (; edmf_snow_shaft_export_timescale = NaN),
        (; edmf_rain_shaft_exposure = 1.1),
        (; edmf_snow_shaft_asp_lo = 0),
        (; edmf_precip_shaft_cloud_threshold = 0),
    )
        @test_throws ArgumentError make_params(Float32, invalid)
    end
end

@testset "Shaft export fraction and snow export gate" begin
    for FT in (Float32, Float64)
        dt, τ, v = FT(60), FT(300), FT(5)
        export_fraction(w, gate, τ) =
            @inferred CA.shaft_export_fraction(v, w, gate, τ, dt)
        # Without an updraft velocity, precipitation leaves at the rate 1/τ.
        @test export_fraction(FT(0), FT(1), τ) ≈ -expm1(-dt / τ)
        # An updraft velocity equal to the fall speed halves the rate.
        @test export_fraction(v, FT(1), τ) ≈ -expm1(-dt / (2 * τ))
        @test export_fraction(FT(0), FT(0.25), τ) ≈ -expm1(-dt / (4 * τ))
        @test export_fraction(FT(0), FT(1), FT(0)) === zero(FT)
        @test export_fraction(FT(0), FT(0), τ) === zero(FT)

        @test @inferred(CA.smooth_onset(FT(0.5), FT(1))) === zero(FT)
        @test @inferred(CA.smooth_onset(FT(3), FT(2))) === FT(0.5)
        @test @inferred(CA.smooth_onset(FT(5), FT(2))) === one(FT)

        a, z, z_sfc = FT(0.05), FT(5000), FT(0)
        up = (;
            asp_lo = FT(1),
            Δ_h = FT(Inf),
            closure_consts = CA.updraft_closure_consts(make_params(FT)),
        )
        (; scale_height, a_min, a_max, c_R, R_max) = up.closure_consts
        R = CA.plume_radius(scale_height, a, a_min, a_max, z, z_sfc, c_R, R_max)
        gate(up, H_cld) =
            @inferred CA.snow_shaft_export_gate(up, a, z, z_sfc, H_cld)
        # A cloud of aspect ratio 3/4 is below the onset `asp_lo`, one of
        # aspect ratio 5/2 above the ramp.
        @test gate(up, FT(1.5) * R) === zero(FT)
        @test gate(up, FT(5) * R) === one(FT)
        # Aspect ratio 3/2 is the middle of the ramp, and a grid scale of the
        # plume diameter leaves half of the plume unresolved.
        @test gate(up, FT(3) * R) ≈ FT(0.5)
        @test gate((; up..., Δ_h = 2 * R), FT(3) * R) ≈ FT(0.25)
        @test gate((; up..., Δ_h = R / 50), FT(5) * R) ≈ FT(1e-4) rtol = 1e-3
    end
end

@testset "Connected cloud depth" begin
    for FT in (Float32, Float64)
        # Layers 2 to 4 form one cloud whose bottom layer has half support,
        # and layer 6 a second one above the gap at layer 5.
        b = FT[0, 0.5, 1, 1, 0, 1]
        Δz = FT[100, 200, 300, 400, 500, 600]
        H = CA.connected_cloud_depth!(zeros(FT, 6), b, Δz, 6)
        @test H == FT[0, 450, 800, 800, 0, 600]

        # The depth is the same on a grid with every layer split in two.
        b = FT[0, 0.2, 0.8, 1.0, 0.4, 1.0, 0.9, 0.0, 0.5, 1.0, 0.3, 0.0]
        Δz = FT[200, 300, 400, 500, 350, 600, 450, 500, 250, 700, 300, 400]
        n = length(b)
        H = CA.connected_cloud_depth!(zeros(FT, n), b, Δz, n)
        @test all(iszero, H[b .== 0])
        H_split = CA.connected_cloud_depth!(
            zeros(FT, 2 * n), repeat(b; inner = 2), repeat(Δz ./ 2; inner = 2),
            2 * n,
        )
        @test H_split[1:2:end] ≈ H rtol = 30 * eps(FT)
    end
end

@testset "Bounds on shaft evaporation and melting" begin
    for FT in (Float32, Float64)
        params = make_params(FT)
        tps = CAP.thermodynamics_params(params)
        mp = CAP.microphysics_1m_params(params)
        ρ, q_sh = FT(1), FT(8e-3)
        air(T, RH) = (;
            ρ,
            T,
            q_vap = RH * TD.q_vap_saturation(tps, T, ρ, TD.Liquid()),
            c_v = TD.cv_m(tps, FT(0.01), FT(0), FT(0)),
            inv_a0 = FT(1.1),
        )
        shaft_loss(phase, air) =
            @inferred CA.shaft_loss(phase, mp, tps, air, q_sh, FT(1))

        # The largest evaporation saturates the environment that it cools. It
        # is linear in the cooling, so it does so to 2% from a relative
        # humidity of 0.9.
        air_0 = air(FT(290), FT(0.9))
        (; rate, Δe, Δq_max) = shaft_loss(TD.Liquid(), air_0)
        @test rate > 0
        q_sat = TD.q_vap_saturation(
            tps, air_0.T - Δq_max * Δe / air_0.c_v, ρ, TD.Liquid(),
        )
        @test air_0.q_vap < air_0.q_vap + Δq_max <= q_sat
        @test air_0.q_vap + Δq_max ≈ q_sat rtol = 0.02
        @test iszero(shaft_loss(TD.Liquid(), air(FT(290), FT(1.01))).Δq_max)

        # The largest melt cools the environment to freezing.
        T_freeze = FT(TD.Parameters.T_freeze(tps))
        air_0 = air(FT(276), FT(0.4))
        (; rate, Δe, Δq_max) = shaft_loss(TD.Ice(), air_0)
        @test rate > 0
        @test air_0.T - Δq_max * Δe / air_0.c_v ≈ T_freeze rtol = 10 * eps(FT)
        @test iszero(shaft_loss(TD.Ice(), air(FT(270), FT(0.4))).Δq_max)

        # A step long enough that the rates exceed the bounds respects them.
        dt, a_sh, dz, V = FT(1e5), FT(0.25), FT(500), FT(500)
        vc = CA.VelocityConfig1M(
            (;
                terminal_velocity_liquid = CA.StokesTerminalVelocity(),
                terminal_velocity_ice = CA.Chen2022TerminalVelocity(),
                terminal_velocity_rain = CA.Chen2022TerminalVelocity(),
                terminal_velocity_snow = CA.Chen2022TerminalVelocity(),
            ),
            params,
            mp,
        )
        for (phase, air_0) in
            ((TD.Liquid(), air(FT(290), FT(0.9))), (TD.Ice(), air(FT(276), FT(0.4))))
            (; Δq_max) = shaft_loss(phase, air_0)
            sh = @inferred CA.step_precip_shaft_1m(
                phase, mp, tps, vc, air_0, FT(2e-3), FT(5), FT(5), a_sh, FT(1),
                dz, V, dt,
            )
            @test 0 < sh.Δq_loss <= Δq_max * (1 + 10 * eps(FT))
            @test sh.ΔT < 0
        end
    end
end

#=
Tests of the protected convective precipitation shafts of the coupled 1M EDMFX
sweep: parameter validation, saturation-referenced moisture evidence and cloud
support, diluted liquid-cloud rain-shaft support, connected cloud depth and
snow-supply coherence, export fraction, continuous handoff and conservation,
inflow-speed blending, evaporation/sublimation/melting bounds, trace zero-speed
guards, and zero-allocation CPU sentinels. `coupled_microphysics_sweep_tests.jl`
tests the shafts within the full sweep (plain, compacted, and worklist parity).
=#

using Test
import StaticArrays as SA
import ClimaAtmos as CA

const TD = CA.TD
const CAP = CA.CAP

function make_params(::Type{FT}, overrides = (;)) where {FT}
    td = CA.create_toml_dict(FT)
    for (k, v) in pairs(overrides)
        if v isa Bool
            td.data[String(k)] = Dict{Any, Any}("value" => v, "type" => "bool")
        elseif v isa Integer
            td.data[String(k)] =
                Dict{Any, Any}("value" => Int(v), "type" => "integer")
        else
            td.data[String(k)] =
                Dict{Any, Any}("value" => FT(v), "type" => "float")
        end
    end
    return CA.ClimaAtmosParameters(td)
end

function make_vc(::Type{FT}, params) where {FT}
    mp = CAP.microphysics_1m_params(params)
    return CA.VelocityConfig1M(
        (;
            terminal_velocity_liquid = CA.StokesTerminalVelocity(),
            terminal_velocity_ice = CA.Chen2022TerminalVelocity(),
            terminal_velocity_rain = CA.Chen2022TerminalVelocity(),
            terminal_velocity_snow = CA.Chen2022TerminalVelocity(),
        ),
        params,
        mp,
    )
end

make_vc_fixed(vc, w) = CA.VelocityConfig1M(
    vc.mode_lcl, vc.mode_icl, CA.FixedTerminalVelocity(),
    CA.FixedTerminalVelocity(), vc.fixed_w_lcl, vc.fixed_w_icl, w, w, vc.cmc_tv,
    vc.cmp,
)

make_air(tps, ρ, T, RH, q_tot, phase = TD.Liquid()) = (;
    ρ,
    T,
    q_vap = RH * TD.q_vap_saturation(tps, T, ρ, phase),
    c_v = TD.cv_m(tps, q_tot, zero(q_tot), zero(q_tot)),
    inv_a0 = oftype(ρ, 1.1),
)

@testset "Shaft parameter defaults and validation" begin
    for FT in (Float32, Float64)
        tcp = CAP.turbconv_params(make_params(FT))
        @test CAP.edmf_rain_shaft_export_timescale(tcp) === FT(900)
        @test CAP.edmf_rain_shaft_velocity_weight(tcp) === one(FT)
        @test CAP.edmf_rain_shaft_exposure(tcp) === FT(0.1)
        @test CAP.edmf_snow_shaft_export_timescale(tcp) === FT(600)
        @test CAP.edmf_snow_shaft_exposure(tcp) === zero(FT)
        @test CAP.edmf_snow_shaft_asp_lo(tcp) === one(FT)
        @test CAP.edmf_snow_shaft_asp_width(tcp) === one(FT)
        @test CAP.edmf_precip_shaft_eta_q(tcp) === FT(0.01)
        @test CAP.edmf_precip_shaft_eta_h(tcp) === FT(0.05)
        @test CAP.edmf_precip_shaft_scale_c_op(tcp) === one(FT)
    end
    for invalid in (
        (; edmf_rain_shaft_export_timescale = -1),
        (; edmf_rain_shaft_export_timescale = Inf),
        (; edmf_snow_shaft_export_timescale = NaN),
        (; edmf_snow_shaft_export_timescale = Inf),
        (; edmf_rain_shaft_velocity_weight = -0.1),
        (; edmf_rain_shaft_velocity_weight = Inf),
        (; edmf_rain_shaft_exposure = 1.1),
        (; edmf_snow_shaft_exposure = -0.01),
        (; edmf_snow_shaft_asp_lo = -1),
        (; edmf_snow_shaft_asp_lo = Inf),
        (; edmf_snow_shaft_asp_width = 0),
        (; edmf_snow_shaft_asp_width = Inf),
        (; edmf_precip_shaft_scale_c_op = 0),
        (; edmf_precip_shaft_scale_c_op = Inf),
        (; edmf_precip_shaft_eta_q = 0),
        (; edmf_precip_shaft_eta_q = -0.01),
        (; edmf_precip_shaft_eta_q = Inf),
        (; edmf_precip_shaft_eta_h = 0),
        (; edmf_precip_shaft_eta_h = 1),
        (; edmf_precip_shaft_eta_h = NaN),
    )
        @test_throws ArgumentError make_params(Float32, invalid)
    end
end

@testset "Shaft export fraction, smooth onset, and scale factor" begin
    for FT in (Float32, Float64)
        dt, τ, v = FT(60), FT(300), FT(5)
        export_fraction(w, gate, τ; c_w = FT(1)) =
            @inferred CA.shaft_export_fraction(v, w, c_w, gate, τ, dt)
        # Without an updraft velocity, precipitation leaves at rate 1/τ.
        @test export_fraction(FT(0), FT(1), τ) ≈ -expm1(-dt / τ)
        # An updraft velocity equal to the fall speed halves the rate.
        @test export_fraction(v, FT(1), τ) ≈ -expm1(-dt / (2 * τ))
        @test export_fraction(v, FT(1), τ; c_w = FT(0)) ≈ -expm1(-dt / τ)
        @test export_fraction(FT(0), FT(0.25), τ) ≈ -expm1(-dt / (4 * τ))
        @test export_fraction(FT(0), FT(1), FT(0)) === zero(FT)
        @test export_fraction(FT(0), FT(0), τ) === zero(FT)
        @test export_fraction(FT(1), FT(1), FT(1e12)) < FT(1e-9)
        @test CA.shaft_export_fraction(v, FT(1), FT(1), FT(1), FT(1e-4), FT(100)) ==
              one(FT)

        @test @inferred(CA.smooth_onset(FT(0.5), FT(1), FT(1))) === zero(FT)
        @test @inferred(CA.smooth_onset(FT(3), FT(2), FT(2))) === FT(0.5)
        @test @inferred(CA.smooth_onset(FT(5), FT(2), FT(2))) === one(FT)

        D = FT(1000)
        @test @inferred(CA.shaft_unresolved_fraction(D, FT(Inf))) === one(FT)
        @test @inferred(CA.shaft_unresolved_fraction(D, D)) ≈ FT(0.5)
        @test CA.shaft_unresolved_fraction(D, D / 100) ≈ FT(1e-4) rtol = 1e-3
    end
end

@testset "Connected cloud depth" begin
    for FT in (Float32, Float64)
        b = FT[0, 0.5, 1, 1, 0, 1]
        Δz = FT[100, 200, 300, 400, 500, 600]
        H = CA.connected_cloud_depth!(zeros(FT, 6), b, Δz, 6)
        @test H == FT[0, 450, 800, 800, 0, 600]

        # Layer-halving invariance.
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

@testset "Bounds on shaft evaporation, sublimation, and melting" begin
    for FT in (Float32, Float64)
        params = make_params(FT)
        tps = CAP.thermodynamics_params(params)
        mp = CAP.microphysics_1m_params(params)
        vc = make_vc(FT, params)
        ρ, q_sh = FT(1), FT(8e-3)
        air(T, RH, phase = TD.Liquid()) =
            make_air(tps, ρ, T, RH, FT(0.01), phase)
        vapor_loss(phase, air, ε = FT(1)) =
            @inferred CA.shaft_vapor_loss(phase, mp, tps, air, q_sh, ε)

        for (phase, T) in ((TD.Liquid(), FT(290)), (TD.Ice(), FT(263)))
            air_0 = air(T, FT(0.9), phase)
            (; rate, Δe, Δq_max) = vapor_loss(phase, air_0)
            @test 0 < vapor_loss(phase, air_0, FT(0.1)).rate < rate
            @test iszero(vapor_loss(phase, air_0, FT(0)).rate)
            q_sat = TD.q_vap_saturation(
                tps, air_0.T - Δq_max * Δe / air_0.c_v, ρ, phase,
            )
            @test air_0.q_vap < air_0.q_vap + Δq_max <= q_sat
            @test air_0.q_vap + Δq_max ≈ q_sat rtol = 0.02
            @test iszero(vapor_loss(phase, air(T, FT(1.01), phase)).Δq_max)
            demand(q_v) = @inferred CA.isochoric_vapor_demand(
                tps, phase, T, ρ, q_v, air_0.c_v,
            )
            (; q_sat, deficit, Δe) = demand(air_0.q_vap)
            ∂q_sat_∂T = TD.∂q_vap_sat_∂T(tps, T, ρ, phase)
            @test demand(air_0.q_vap).Δq_max ===
                  deficit / (1 + Δe * ∂q_sat_∂T / air_0.c_v)
            @test demand(q_sat).Δq_max === zero(FT)
            @test isnan(demand(FT(NaN)).Δq_max)
        end

        T_freeze = FT(TD.Parameters.T_freeze(tps))
        air_0 = air(FT(276), FT(0.4))
        (; rate, Δe, Δq_max) = @inferred CA.shaft_melt(mp, tps, air_0, q_sh)
        @test rate > 0
        @test air_0.T - Δq_max * Δe / air_0.c_v ≈ T_freeze rtol = 10 * eps(FT)

        dt, a_sh, dz, V, R = FT(1e5), FT(0.25), FT(500), FT(500), FT(1000)
        rain_air = air(FT(290), FT(0.9))
        cold_air = air(FT(263), FT(0.9), TD.Ice())
        for (phase, air_s, Δq_m, loss, other) in (
            (
                TD.Liquid(), rain_air, vapor_loss(TD.Liquid(), rain_air).Δq_max,
                :Δq_vap, :Δq_melt,
            ),
            (
                TD.Ice(), cold_air, vapor_loss(TD.Ice(), cold_air).Δq_max,
                :Δq_vap, :Δq_melt,
            ),
            (TD.Ice(), air_0, Δq_max, :Δq_melt, :Δq_vap),
        )
            sh = @inferred CA.step_precip_shaft_1m(
                phase, mp, tps, vc, air_s, FT(2e-3), FT(5), FT(5), a_sh, FT(1),
                one(FT), R, dz, V, dt,
            )
            @test 0 < sh[loss] <= Δq_m * (1 + 10 * eps(FT))
            @test iszero(sh[other])
            @test sh.ΔT < 0
            @test sh.R_loc === zero(FT) && sh.R_in === zero(FT)
        end
    end
end

@testset "Saturation reference, moisture evidence, and cloud support" begin
    for FT in (Float32, Float64)
        params = make_params(FT)
        tps = CAP.thermodynamics_params(params)
        η_q, η_h = FT(0.01), FT(0.05)

        for (T, ρ) in
            ((FT(200), FT(0.26)), (FT(250), FT(0.55)), (FT(290), FT(1.1)))
            q_σ = @inferred CA.shaft_saturation_reference(tps, T, ρ)
            q_liq = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
            q_ice = TD.q_vap_saturation(tps, T, ρ, TD.Ice())
            @test q_σ === min(q_liq, q_ice)
            @test q_σ > 0 && isfinite(q_σ)
            T < FT(273) && @test q_σ == q_ice
        end
        for (T, ρ) in (
            (FT(0), FT(1)),
            (FT(-10), FT(1)),
            (FT(NaN), FT(1)),
            (FT(280), FT(0)),
            (FT(280), FT(Inf)),
        )
            @test_throws ErrorException CA.shaft_saturation_reference(tps, T, ρ)
        end

        T, ρ = FT(250), FT(0.55)
        q_σ = CA.shaft_saturation_reference(tps, T, ρ)
        q_c = FT(2) * η_q * q_σ
        q_s = FT(2) * η_q * q_σ
        @test @inferred(
            CA.shaft_cloud_support(tps, T, ρ, zero(FT), zero(FT), q_σ, η_q, η_h)
        ) === zero(FT)
        @test CA.shaft_cloud_support(
            tps, T, ρ, q_c, q_s, (one(FT) - η_h) * q_σ, η_q, η_h,
        ) === zero(FT)
        @test @inferred(
            CA.shaft_cloud_support(tps, T, ρ, q_c, zero(FT), q_σ, η_q, η_h)
        ) === one(FT)
        # Snow contributes equally to cloud condensate in saturated air.
        @test @inferred(
            CA.shaft_cloud_support(tps, T, ρ, zero(FT), q_s, q_σ, η_q, η_h)
        ) === one(FT)
        # Negative snow is ignored without lowering cloud-only support.
        @test CA.shaft_cloud_support(
            tps, T, ρ, q_c, -FT(1e-4), q_σ, η_q, η_h,
        ) === one(FT)
        # Nonfinite water raises an error.
        @test_throws ErrorException CA.shaft_cloud_support(
            tps, T, ρ, FT(NaN), zero(FT), q_σ, η_q, η_h,
        )
    end
end

@testset "Inflow blend and continuous handoff step" begin
    for FT in (Float32, Float64)
        params = make_params(FT)
        tps = CAP.thermodynamics_params(params)
        mp = CAP.microphysics_1m_params(params)
        vc = make_vc(FT, params)
        vc_zero_both = make_vc_fixed(vc, zero(FT))
        z = zero(FT)

        @test @inferred(
            CA.shaft_blend_inflow_speed(FT(2), FT(6), FT(0), FT(0))
        ) === FT(2)
        @test CA.shaft_blend_inflow_speed(FT(2), FT(6), FT(0), FT(10)) === FT(2)
        @test CA.shaft_blend_inflow_speed(FT(2), FT(6), FT(5), FT(10)) ≈ FT(4)
        @test CA.shaft_blend_inflow_speed(FT(2), FT(6), FT(10), FT(10)) ===
              FT(6)
        @test CA.shaft_blend_inflow_speed(FT(6), FT(2), FT(10), FT(10)) ===
              FT(6)

        ρ_e, inv_a0, V_k, q_s, S_in =
            FT(1.0), FT(1.1), FT(500.0), FT(1e-3), FT(2e-6)
        D_sed, D_loss, w, R, dt = FT(0.01), FT(0.002), FT(5.0), FT(1000.0), FT(60.0)
        for b_p in (FT(1e-20), FT(1e-4), FT(0.3), FT(0.9), FT(1.0))
            res = @inferred CA.shaft_unprotect_step(
                ρ_e, inv_a0, V_k, q_s, S_in, D_sed, D_loss, w, b_p, R, dt,
            )
            mass_in = ρ_e * (q_s + S_in * dt)
            mass_out =
                res.ρq_new + res.F_out * (dt / V_k) +
                (res.Δq_loss / inv_a0) * ρ_e + res.R_loc + res.R_in
            @test abs(mass_out - mass_in) <= 64 * eps(FT) * mass_in
            @test all(
                isfinite,
                (
                    res.ρq_new, res.F_out, res.Δq_loss, res.R_loc, res.R_in,
                    res.x_mean,
                ),
            )
        end
        r1 = CA.shaft_unprotect_step(
            ρ_e, inv_a0, V_k, q_s, S_in, D_sed, D_loss, w, one(FT), R, dt,
        )
        @test r1.R_loc === zero(FT) && r1.R_in === zero(FT)
        r_r0 = CA.shaft_unprotect_step(
            ρ_e, inv_a0, V_k, q_s, S_in, D_sed, D_loss, w, one(FT), zero(FT),
            dt,
        )
        @test r_r0.F_out > zero(FT) && r_r0.R_loc === zero(FT)
        r0 = CA.shaft_unprotect_step(
            ρ_e, inv_a0, V_k, q_s, S_in, D_sed, D_loss, w, FT(1e-25), R, dt,
        )
        @test r0.R_loc ≈ ρ_e * q_s rtol = 16 * eps(FT)
        @test r0.R_in ≈ ρ_e * S_in * dt rtol = 16 * eps(FT)
        @test r0.ρq_new <= 16 * eps(FT) * ρ_e * q_s
        rn = CA.shaft_unprotect_step(
            ρ_e, inv_a0, V_k, q_s, S_in, zero(FT), zero(FT), zero(FT), one(FT),
            R, dt,
        )
        @test rn.ρq_new ≈ ρ_e * (q_s + S_in * dt) rtol = 8 * eps(FT)

        # Exponential semigroup: two dt/2 steps match one dt step.
        bp = FT(0.6)
        rf = CA.shaft_unprotect_step(
            ρ_e, inv_a0, V_k, q_s, S_in, D_sed, D_loss, w, bp, R, dt,
        )
        ra = CA.shaft_unprotect_step(
            ρ_e, inv_a0, V_k, q_s, S_in, D_sed, D_loss, w, bp, R, dt / 2,
        )
        rb = CA.shaft_unprotect_step(
            ρ_e, inv_a0, V_k, ra.ρq_new / ρ_e, S_in, D_sed, D_loss, w, bp, R,
            dt / 2,
        )
        @test rb.ρq_new ≈ rf.ρq_new rtol = 64 * eps(FT)
        @test (ra.F_out + rb.F_out) * (dt / 2) ≈ rf.F_out * dt rtol = 64 * eps(FT)
        @test ra.Δq_loss + rb.Δq_loss ≈ rf.Δq_loss rtol = 64 * eps(FT)
        @test (ra.R_loc + ra.R_in + rb.R_loc + rb.R_in) ≈
              (rf.R_loc + rf.R_in) rtol = 64 * eps(FT)

        # Degenerate zero-speed guard (no 1e-11 cap for Chen2022; Fixed throws;
        # non-Chen non-fixed laws only allow sub-floor ρ * cbrt(floatmin)).
        air_cold = make_air(tps, FT(0.5), FT(250), FT(0.8), FT(0.002), TD.Ice())
        for phase in (TD.Ice(), TD.Liquid()), ρq_t in (FT(1e-4), FT(1e-12))
            @test_throws ErrorException CA.step_precip_shaft_1m(
                phase, mp, tps, vc_zero_both, air_cold, ρq_t, zero(FT),
                zero(FT), FT(0.25), zero(FT), FT(0.5), R, V_k, V_k, dt,
            )
        end
        # Nonfinite fall speeds throw at partial and full support.
        for w_bad in (FT(NaN), FT(Inf)), b_p in (FT(0.5), one(FT))
            @test_throws ErrorException CA.step_precip_shaft_1m(
                TD.Liquid(), mp, tps, make_vc_fixed(vc, w_bad), air_cold,
                FT(1e-4), zero(FT), zero(FT), FT(0.25), zero(FT), b_p, R, V_k,
                V_k, dt,
            )
        end
        ρq_tr, F_tr = FT(5e-17), FT(1e-18)
        tr_res = CA.step_precip_shaft_1m(
            TD.Ice(), mp, tps, vc, air_cold, ρq_tr, F_tr, zero(FT), FT(0.25),
            zero(FT), FT(0.5), R, V_k, V_k, dt,
        )
        @test tr_res.ρq_new === zero(FT)
        @test tr_res.R_loc === ρq_tr
        @test tr_res.R_in === F_tr * (dt / V_k)
        fmin = floatmin(FT)
        for (mode, ρq_v, v_v, expected) in (
            (vc.mode_sno, ρq_tr, zero(FT), true),
            (vc.mode_sno, FT(1e-6), zero(FT), true),
            (vc.mode_sno, ρq_tr, -FT(1e-6), false),
            (vc.mode_sno, ρq_tr, FT(NaN), false),
            (vc.mode_sno, ρq_tr, FT(Inf), false),
            (
                CA.Blk1MTerminalVelocity(),
                air_cold.ρ * cbrt(fmin) * FT(0.5),
                zero(FT),
                true,
            ),
            (CA.Blk1MTerminalVelocity(), FT(1e-6), zero(FT), false),
            (CA.FixedTerminalVelocity(), ρq_tr, zero(FT), false),
        )
            @test CA.shaft_trace_zero_speed_triggered(
                mode, air_cold.ρ, ρq_v, v_v, fmin,
            ) == expected
        end

        # Post-unprotect step-mean `q̄ === res.x_mean` (not predictor `q̄`).
        sh_full = CA.step_precip_shaft_1m(
            TD.Liquid(), mp, tps, vc, air_cold, FT(1e-3), FT(1e-3), FT(2),
            FT(0.25), zero(FT), one(FT), R, V_k, V_k, dt,
        )
        sh_part = CA.step_precip_shaft_1m(
            TD.Liquid(), mp, tps, vc, air_cold, FT(1e-3), FT(1e-3), FT(2),
            FT(0.25), zero(FT), FT(0.1), R, V_k, V_k, dt,
        )
        sh_tiny = CA.step_precip_shaft_1m(
            TD.Liquid(), mp, tps, vc, air_cold, FT(1e-3), FT(1e-3), FT(2),
            FT(0.25), zero(FT), FT(1e-25), R, V_k, V_k, dt,
        )
        @test sh_tiny.q̄ === z
        @test z < sh_part.q̄ < sh_full.q̄
        # Exact match against `shaft_unprotect_step(...).x_mean` at fixed `w`.
        w_fix = FT(4)
        sh_fix = CA.step_precip_shaft_1m(
            TD.Liquid(), mp, tps, make_vc_fixed(vc, w_fix), air_cold, FT(1e-3),
            FT(1e-3), w_fix, FT(0.25), zero(FT), FT(0.1), R, V_k, V_k, dt,
        )
        ref_fix = CA.shaft_unprotect_step(
            air_cold.ρ, air_cold.inv_a0, V_k, FT(1e-3) / air_cold.ρ,
            FT(1e-3) / (air_cold.ρ * V_k), w_fix / V_k, z, w_fix, FT(0.1), R,
            dt,
        )
        @test sh_fix.q̄ === ref_fix.x_mean

        # Finite incoming + tiny shaft area + partial melt conservation.
        air_warm = make_air(tps, FT(1), FT(278), FT(0.5), FT(0.01))
        for a_sh_test in (FT(0.25), FT(1e-5))
            m_res = CA.step_precip_shaft_1m(
                TD.Ice(), mp, tps, vc, air_warm, FT(2e-3), FT(3), FT(3),
                a_sh_test, zero(FT), FT(0.5), R, V_k, V_k, dt,
            )
            m_in = FT(2e-3) + FT(3) * (dt / V_k)
            m_out =
                m_res.ρq_new + m_res.F_out * (dt / V_k) +
                (m_res.Δq_melt / air_warm.inv_a0) * air_warm.ρ + m_res.R_loc +
                m_res.R_in
            @test all(
                isfinite,
                (
                    m_res.ρq_new, m_res.F_out, m_res.w, m_res.q̄, m_res.Δq_vap,
                    m_res.Δq_melt, m_res.ΔT, m_res.R_loc, m_res.R_in,
                ),
            )
            @test m_res.Δq_melt > zero(FT) &&
                  (m_res.R_loc + m_res.R_in) > zero(FT)
            @test abs(m_out - m_in) <= 64 * eps(FT) * m_in
        end
    end
end

@testset "Snow-supply coherence, diluted rain support, and 0 B allocs" begin
    for FT in (Float32, Float64)
        params = make_params(FT)
        tps = CAP.thermodynamics_params(params)
        η_q, η_h = FT(0.01), FT(0.05)

        J = FT[10, 0.5, 0.5]
        G = FT[0.1, 0.1, 0.1]
        χ1 = zeros(FT, 3)
        χ2 = zeros(FT, 3)
        CA.connected_snow_supply_coherence!(χ1, J, G, FT[1, 0.1, 1], 3)
        CA.connected_snow_supply_coherence!(χ2, J, G, FT[1, 0.9, 1], 3)
        @test χ1[2] === χ2[2]
        @test FT(0.1) * χ1[2] <= FT(0.9) * χ2[2]
        @test χ1[2] ≈ FT(0.05)^2 * (3 - 2 * FT(0.05))
        @test χ2[3] < χ1[3]
        CA.connected_snow_supply_coherence!(χ1, J, G, FT[1, 0, 1], 3)
        @test χ1[3] === one(FT)
        χg = copy(FT[0.1, 4.0, 0.1])
        CA.connected_snow_supply_coherence!(χg, FT[0, 2.0, -1], χg, FT[1, 1, 1], 3)
        @test χg[1] === zero(FT) && χg[2] ≈ FT(0.5) && χg[3] === zero(FT)

        T1, ρ1 = FT(285), FT(0.95)
        T0, ρ0 = FT(284), FT(0.95)
        q_σ = CA.shaft_saturation_reference(tps, T1, ρ1)
        q_sat0 = TD.q_vap_saturation(tps, T0, ρ0, TD.Liquid())
        c_v0 = TD.cv_m(tps, q_sat0, zero(FT), zero(FT))
        R, τ_r, ρtke = FT(500), FT(900), FT(0.5)
        br(;
            ql = FT(5e-4),
            qv1 = q_σ,
            qv0 = FT(0.5) * q_sat0,
            tke = ρtke,
            ρg = ρ0,
            R = R,
            τ = τ_r,
        ) = CA.shaft_rain_diluted_support(
            tps, T1, ρ1, ql, qv1, T0, ρ0, qv0, c_v0, tke, ρg, R, τ, η_q, η_h,
        )
        @test @inferred(br(; ql = zero(FT), qv1 = zero(FT), qv0 = q_sat0)) ===
              zero(FT)
        @test br(; R = zero(FT)) === zero(FT)
        c_ref = CA.shaft_moisture_evidence(FT(5e-4), q_σ, q_σ, η_q, η_h)
        @test br(; qv0 = q_sat0) === c_ref
        @test br(; tke = zero(FT)) === c_ref
        @test br(; τ = zero(FT)) === c_ref
        br_sm = br(; R = FT(50))
        br_md = br(; R = FT(500))
        br_lg = br(; R = FT(5000))
        @test zero(FT) < br_sm < br_md < br_lg <= c_ref
        @test br_md < br(; qv0 = FT(0.9) * q_sat0)
        @test_throws ErrorException br(; qv0 = q_sat0, tke = FT(NaN))
        @test_throws ErrorException br(; qv0 = q_sat0, ρg = zero(FT))

        @inline function _eval_shaft_helpers(χb, Jb, Gb, bb)
            CA.shaft_saturation_reference(tps, T1, ρ1)
            CA.shaft_moisture_evidence(FT(1e-4), q_σ, q_σ, η_q, η_h)
            CA.shaft_cloud_support(
                tps, T1, ρ1, FT(1e-4), FT(1e-5), q_σ, η_q, η_h,
            )
            CA.shaft_rain_diluted_support(
                tps, T1, ρ1, FT(5e-4), q_σ, T0, ρ0, FT(0.6) * q_sat0, c_v0,
                ρtke, ρ0, R, τ_r, η_q, η_h,
            )
            CA.connected_snow_supply_coherence!(χb, Jb, Gb, bb, 3)
            CA.shaft_blend_inflow_speed(FT(2), FT(6), FT(5), FT(10))
            CA.shaft_unprotect_step(
                FT(1), FT(1.1), FT(500), FT(1e-3), FT(2e-6), FT(0.01),
                FT(0.002), FT(5), FT(0.5), FT(1000), FT(60),
            )
            return nothing
        end
        @noinline function _alloc_all(χb, Jb, Gb, bb)
            _eval_shaft_helpers(χb, Jb, Gb, bb)
            return @allocated _eval_shaft_helpers(χb, Jb, Gb, bb)
        end
        if Base.JLOptions().check_bounds != 1
            @test _alloc_all(zeros(FT, 3), J, G, FT[1, 1, 1]) == 0
        end
    end
end

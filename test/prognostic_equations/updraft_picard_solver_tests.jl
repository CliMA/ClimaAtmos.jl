# Unit, multi-decade stress, history/packing, allocation, and active-SCM tests
# for the two-point bracketed rational-secant EDMF updraft Picard solver.
using Test

import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore.Geometry
import StaticArrays as SA

import ClimaAtmos as CA

function _rational_secant_residual(a, b, c1, c2, u1, u2, us1, u)
    s = u - u1
    du = u2 - u1
    c_u = c1 + (c2 - c1) * (s / du) * ((us1 + du) / (us1 + s))
    return (a * u + b) * u + c_u
end

function _bigfloat_rational_secant_ref(a, b, c1, c2, u1, u2, us1)
    return setprecision(BigFloat, 256) do
        ab, bb = BigFloat(a), BigFloat(b)
        c1b, c2b = BigFloat(c1), BigFloat(c2)
        u1b, u2b, us1b = BigFloat(u1), BigFloat(u2), BigFloat(us1)
        lo, hi = u1b, u2b
        for _ in 1:200
            mid = (lo + hi) / 2
            if _rational_secant_residual(ab, bb, c1b, c2b, u1b, u2b, us1b, mid) < 0
                lo = mid
            else
                hi = mid
            end
        end
        return Float64((lo + hi) / 2)
    end
end

@testset "Rational-secant root solver and scalar step" begin
    for FT in (Float32, Float64)
        z = zero(FT)
        o = one(FT)
        tiny = floatmin(FT)

        # Quadratic helper covers `b >= 0`, `b < 0`, `c >= 0`, and all-zero.
        @test @inferred(CA._pos_quad_root(z, z, z)) === z
        @test @inferred(CA._pos_quad_root(FT(1), FT(3), FT(-4))) ≈ FT(1)
        @test @inferred(CA._pos_quad_root(FT(1), FT(-3), FT(-4))) ≈ FT(4)
        @test @inferred(CA._pos_quad_root(FT(1), FT(3), FT(4))) === z

        # Relative step tolerance ignores sub-epsilon nonzero residuals.
        tol = CA._RelStepTolerance(FT(4) * eps(FT))
        @test isbits(tol)
        @test !tol(FT(1), FT(2), eps(FT) * FT(1e-3))
        @test tol(FT(1), FT(2), z)
        @test tol(FT(1), FT(1) + eps(FT), FT(1))

        # Multi-decade `us1` sweep (22 decades).
        a, b = FT(0.2), FT(0.05)
        u1, u2 = FT(1), FT(20)
        c1, c2 = FT(-120), FT(50)
        for p in -12:2:10
            us1 = FT(10.0^p) + u1
            u = @inferred CA._rational_secant_root(a, b, c1, c2, u1, u2, us1)
            @test u isa FT && isfinite(u) && u1 <= u <= u2
            res = _rational_secant_residual(a, b, c1, c2, u1, u2, us1, u)
            scale = max(abs(c1), abs(c2), a * u^2, b * u)
            @test abs(res) <= (FT === Float32 ? FT(5e-5) : FT(1e-12)) * scale
        end

        # Near-empty regime (`us1 ≪ du`, `|c1| ≫ |c2|`) against 256-bit
        # `BigFloat` bisection on flat (`u1 = 0`) and sloped (`u1 = 4`)
        # brackets, including sub-epsilon scaled residuals.
        for uu1 in (z, FT(4))
            uu2 = uu1 + FT(20)
            cc1 = FT(-100) - (a * uu1 + b) * uu1
            cc2 = FT(0.1) - (a * uu1 + b) * uu1
            for p in -12:2:10
                us1 = FT(10.0^p)
                u = @inferred CA._rational_secant_root(a, b, cc1, cc2, uu1, uu2, us1)
                @test u isa FT && isfinite(u) && uu1 <= u <= uu2
                u_ref = _bigfloat_rational_secant_ref(a, b, cc1, cc2, uu1, uu2, us1)
                @test abs(Float64(u) - u_ref) <=
                      (FT === Float32 ? 0.02 : 1e-4) * Float64(uu2 - uu1) +
                      (FT === Float32 ? 1e-5 : 1e-11)
            end
        end

        # Empty-supply (`us1 = 0`), `floatmin`, and `Inf` limits.
        g2 = CA._pos_quad_root(a, b, FT(-5))
        @test CA._rational_secant_root(a, b, FT(-120), FT(-5), z, FT(30), z) ===
              clamp(g2, z, FT(30))
        u_min = CA._rational_secant_root(a, b, c1, c2, u1, u2, tiny)
        @test isfinite(u_min) && u1 <= u_min <= u2
        u_inf = CA._rational_secant_root(a, b, c1, c2, u1, u2, FT(Inf))
        slope = (c2 - c1) / (u2 - u1)
        u_lin = CA._pos_quad_root(a, b + slope, c1 - slope * u1)
        @test isfinite(u_inf) && u1 <= u_inf <= u2
        @test u_inf ≈ u_lin rtol = (FT === Float32 ? FT(1e-3) : FT(1e-6))

        # Degenerate bracket widths (`du = 0`, `floatmin`, `2 * floatmin`) and
        # degenerate `a = 0` or `a = b = 0`.
        for du_test in (z, tiny, FT(2) * tiny)
            ud = CA._rational_secant_root(a, b, FT(-10), FT(1e3), z, du_test, o)
            @test isfinite(ud) && z <= ud <= du_test
        end
        for (aa, bb) in ((z, FT(2)), (z, z))
            u_deg = CA._rational_secant_root(aa, bb, FT(-10), FT(10), z, FT(10), FT(2))
            @test isfinite(u_deg) && z <= u_deg <= FT(10)
            @test abs(
                _rational_secant_residual(aa, bb, FT(-10), FT(10), z, FT(10), FT(2), u_deg),
            ) < (FT === Float32 ? FT(1e-4) : FT(1e-11))
        end

        # Boundary sentinel, fallback to quadratic, speed cap, and floor.
        prev0 = SA.SVector(FT(4), FT(2))
        @test CA._updraft_u3_secant_step(
            prev0,
            SA.SVector(z, o, z, -o, z, z, z, z, -o, z),
        ) === SA.SVector(z, z)

        g33 = FT(0.25)
        qref = CA._updraft_u3_quadratic_step(prev0, SA.SVector(a, b, FT(-15), g33))
        for bad in (
            (FT(1), FT(20), FT(-120), FT(50), -o),       # us1 < 0 sentinel
            (FT(1), FT(20), FT(10), FT(50), FT(2)),      # h1 >= 0
            (FT(1), FT(20), FT(-500), FT(-400), FT(2)),  # h2 <= 0
        )
            out = CA._updraft_u3_secant_step(
                prev0,
                SA.SVector(
                    a,
                    b,
                    FT(-15),
                    g33,
                    bad[1],
                    bad[2],
                    bad[3],
                    bad[4],
                    bad[5],
                    bad[1],
                ),
            )
            @test out === qref
        end

        u_cap = CA._edmf_max_updraft_vertical_velocity(FT) / sqrt(g33)
        out_cap = CA._updraft_u3_secant_step(
            SA.SVector(z, z),
            SA.SVector(
                FT(0.01),
                FT(0.01),
                FT(-1e5),
                g33,
                FT(10),
                FT(1e3),
                FT(-1e6),
                FT(1e5),
                FT(1e3),
                FT(10),
            ),
        )
        @test out_cap[1] <= u_cap && out_cap[1] ≈ u_cap
        @test out_cap[2] ≈ g33 * out_cap[1]^2 / 2
    end
end

@testset "Coefficient packing, sloped floor, and bracket shrink" begin
    for FT in (Float32, Float64)
        z = zero(FT)
        o = one(FT)
        g33 = FT(0.25)
        q = SA.SVector(FT(0.1), FT(0.01), FT(-10), g33)
        hb = FT(4500)
        uh_zero = Geometry.Contravariant3Vector(z)

        # Swap invariance and paired `m_2` tracking.
        p_ab = CA._pack_u3_secant_coeffs(
            q, hb, FT(-0.002), FT(1), FT(25), FT(-0.02), FT(0.02),
            FT(1e-3), FT(10), o, FT(0.05), uh_zero, z,
        )
        p_ba = CA._pack_u3_secant_coeffs(
            q, hb, FT(-0.002), FT(25), FT(1), FT(0.02), FT(-0.02),
            FT(10), FT(1e-3), o, FT(0.05), uh_zero, z,
        )
        p_wrong_m = CA._pack_u3_secant_coeffs(
            q, hb, FT(-0.002), FT(1), FT(25), FT(-0.02), FT(0.02),
            FT(10), FT(1e-3), o, FT(0.05), uh_zero, z,
        )
        @test p_ab === p_ba
        @test abs(p_ab[9] - p_wrong_m[9]) > o

        # Ineligible predicates encode `us1 < 0`.
        @test CA._pack_u3_secant_coeffs(
            q, hb, z, FT(1), FT(25), FT(-0.02), FT(0.02), o, o, o, z, uh_zero, z,
        )[9] < z
        @test CA._pack_u3_secant_coeffs(
            q, hb, z, FT(5), FT(5), FT(-0.02), FT(0.02), o, o, o, FT(0.05), uh_zero, z,
        )[9] < z
        @test CA._pack_u3_secant_coeffs(
            q, hb, z, FT(1), FT(25), FT(0.02), FT(-0.02), o, o, o, FT(0.05), uh_zero, z,
        )[9] < z
        @test CA._pack_u3_secant_coeffs(
            q, hb, z, FT(1), FT(25), FT(-0.02), FT(0.02), o, o, o, FT(0.05),
            Geometry.Contravariant3Vector(FT(-2) * g33), z,
        )[9] < z

        # Empty-cell floor: flat, `u_2`-capped, sloped (`-uh0` not doubled), and
        # rounding edge where `|uh0| ≫ δu`.
        fp = FT(0.5) # Jρ1 * g33 * a1_lo = 4 * 0.25 * 0.5
        δu_flat = FT(1e-6)
        p_flat = CA._pack_u3_secant_coeffs(
            q, o, z, z, FT(20), FT(-20), FT(20), z, FT(1e-12),
            FT(4), FT(0.5), uh_zero, fp * δu_flat,
        )
        @test p_flat[10] === FT(2) * δu_flat
        @test CA._updraft_u3_secant_step(SA.SVector(z, z), p_flat)[1] === FT(2) * δu_flat
        p_cap = CA._pack_u3_secant_coeffs(
            q, o, z, z, FT(1.5e-6), FT(-20), FT(20), z, FT(1e-12),
            FT(4), FT(0.5), uh_zero, fp * δu_flat,
        )
        @test p_cap[10] === FT(1.5e-6)

        uh0_neg = FT(-4)
        uh_neg = Geometry.Contravariant3Vector(uh0_neg * g33)
        δu = FT(1e-4)
        p_slope = CA._pack_u3_secant_coeffs(
            q, o, z, -uh0_neg, FT(20), FT(-20), FT(20), z, FT(1e-12),
            FT(4), FT(0.5), uh_neg, fp * δu,
        )
        @test p_slope[10] ≈ FT(4) + FT(2) * δu rtol = FT(1e-5)
        @test p_slope[10] < FT(4.001) && p_slope[10] > δu - uh0_neg

        δu_tiny = eps(FT) * eps(FT)
        p_round = CA._pack_u3_secant_coeffs(
            q, o, z, -uh0_neg, FT(20), FT(-20), FT(20), z, z,
            FT(4), FT(0.5), uh_neg, fp * δu_tiny,
        )
        @test p_round[10] === nextfloat(δu_tiny - uh0_neg)

        # Sign-preserving shrink (`repl_1`, `repl_2`) and `roll` under both
        # `(A, B)` orderings.
        for swapped in (false, true)
            uA, uB = swapped ? (FT(25), FT(1)) : (FT(1), FT(25))
            rA, rB = swapped ? (FT(0.02), FT(-0.02)) : (FT(-0.02), FT(0.02))
            mA, mB = swapped ? (FT(10), o) : (o, FT(10))
            for (un, rn, mn, mode) in (
                (FT(5), FT(-0.015), FT(3), :lo),
                (FT(15), FT(0.01), FT(7), :hi),
                (FT(30), FT(0.005), FT(9), :roll),
            )
                qn = SA.SVector(FT(0.05), FT(0.01), hb * rn, g33)
                h = CA._update_u3_secant_history(
                    qn, hb, rn, z, uA, uB, rA, rB, mA, mB, un, mn,
                )
                if mode === :lo
                    @test (swapped ? (h[1], h[2], h[6]) : (h[2], h[1], h[5])) ===
                          (FT(25), un, mn)
                elseif mode === :hi
                    @test (swapped ? (h[2], h[1], h[5]) : (h[1], h[2], h[6])) ===
                          (o, un, mn)
                else
                    @test (h[1], h[2], h[3], h[4], h[5], h[6]) === (uB, un, rB, rn, mB, mn)
                end
            end
        end
        # Non-monotone `r_new >= r_2` with `h_new < 0` rolls rather than shrinking.
        q_nm = SA.SVector(o, z, FT(-100), g33)
        h_nm = CA._update_u3_secant_history(
            q_nm, FT(10), FT(0.025), z, FT(1), FT(25), FT(-0.02), FT(0.02), o, FT(10),
            FT(1.5), FT(4),
        )
        @test h_nm === SA.SVector(FT(25), FT(1.5), FT(0.02), FT(0.025), FT(10), FT(4))
    end
end

@noinline function _edmf_step_alloc!(Y, p, t, Δt)
    CA.step_edmf_and_env_turbulence!(Y, p, t, Δt)
    return @allocated CA.step_edmf_and_env_turbulence!(Y, p, t, Δt)
end

@testset "Active 1D SCM (DYCOMS RF01) rounds 1–3 and 0-B allocs" begin
    ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    yml =
        joinpath(pkgdir(CA), "config/model_configs/prognostic_edmfx_dycoms_rf01_column.yml")
    base_d = CA.strip_help_messages(CA.load_yaml_file(yml))
    function _run_rf01(rounds, t_end)
        rdir = mktempdir()
        over = Dict{String, Any}(
            "FLOAT_TYPE" => "Float32",
            "output_dir" => rdir,
            "output_dir_style" => "RemovePreexisting",
            "log_progress" => false,
            "reproducibility_test" => false,
            "output_default_diagnostics" => false,
            "debug_tendency_diagnostics" => false,
            "dt_save_state_to_disk" => "Inf",
            "diagnostics" => Any[],
            "dt" => "180secs",
            "dt_physics_substep" => "90secs",
            "t_end" => t_end,
            "edmfx_updraft_picard_rounds" => rounds,
        )
        cfg = CA.AtmosConfig([base_d, over]; comms_ctx = ctx, job_id = "rf01_r$(rounds)")
        sim = CA.get_simulation(cfg)
        CA.solve_atmos!(sim)
        return sim, rdir
    end

    # Exercise `n_picard = 1` (plain quadratic) and `2` (seed + secant).
    for r in (1, 2)
        sim, rdir = _run_rf01(r, "360secs")
        @test all(isfinite, Array(parent(sim.integrator.u.c)))
        @test all(isfinite, Array(parent(sim.integrator.u.f)))
        rm(rdir; force = true, recursive = true)
    end

    # `n_picard = 3` activates seed, secant, and bracket shrink with 0-B allocs.
    sim3, d3 = _run_rf01(3, "1800secs")
    @test all(isfinite, Array(parent(sim3.integrator.u.c)))
    @test all(isfinite, Array(parent(sim3.integrator.u.f)))
    # Guard matches `hyperdiffusion_tests.jl` / `displacement_length_wiring.jl`
    # (`--check-bounds=yes` disables `@inbounds` elision under `julia-runtest`).
    if Base.JLOptions().check_bounds != 1
        Y = copy(sim3.integrator.u)
        p = sim3.integrator.p
        @test any(>(0.0f0), Array(parent(Y.c.sgsʲs.:(1).ρa)))
        @test _edmf_step_alloc!(Y, p, Float32(1800), Float32(90)) == 0
    end
    rm(d3; force = true, recursive = true)
end

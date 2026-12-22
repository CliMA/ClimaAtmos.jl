# Unit, multi-decade stress, history/packing, single-face iteration, allocation,
# and active-SCM tests for the two-point bracketed rational-secant EDMF updraft
# Picard solver.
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

        # A lower iterate below the inflow onset `-uh0` is raised to the onset,
        # where the shifted inflow fraction vanishes (`us1 = u_s`); a pair at
        # or below the onset is ineligible.
        p_onset = CA._pack_u3_secant_coeffs(
            q, hb, z, FT(1), FT(25), FT(-0.02), FT(0.02), o, o, o, FT(0.05),
            Geometry.Contravariant3Vector(FT(-2) * g33), z,
        )
        @test p_onset[5] === FT(2) && p_onset[6] === FT(25) && p_onset[10] === FT(2)
        @test p_onset[9] ≈ inv(g33 * FT(0.05))
        u_onset = CA._updraft_u3_secant_step(SA.SVector(z, z), p_onset)[1]
        @test FT(2) < u_onset < FT(25)
        @test CA._pack_u3_secant_coeffs(
            q, hb, z, FT(1), FT(25), FT(-0.02), FT(0.02), o, o, o, FT(0.05),
            Geometry.Contravariant3Vector(FT(-25) * g33), z,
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

# Excess inflow speeds [m/s] of the Picard iterates at one face below a
# capping cell, relative to the inflow at `u₃¹ = 0`, from the solver's own
# packing, scan step, and history update. The upper cell's `ρ_diff` rises from
# `r_e` without inflow to `r_f` with the inflow fraction `F / (F + m_0)` of the
# draft mass flux `F = F' max(0, u₃¹ + u_h0)` (a step where the cell is empty at
# entry), so plain quadratic sweeps alternate between the buoyant root and
# `u₃¹ = 0`. `starts_buoyant` selects which of the two round 0 returns.
function _capping_face_inflow_speeds(
    ::Type{FT},
    uh0,
    ρa_in,
    rounds,
    starts_buoyant,
) where {FT}
    z = zero(FT)
    Δt = FT(90)
    Δz = FT(50)
    g33 = inv(Δz * Δz)
    a, b = g33 / 2, inv(Δt)
    hb = FT(216)
    r_lo, r_e, r_f = FT(-1e-3), FT(0.005), FT(0.0256)
    K_prev = FT(1.125)
    Jρ1_f, a1_lo = Δz, FT(0.1)
    flux_per_u3 = Jρ1_f * g33 * a1_lo
    m_0 = Δz * ρa_in / Δt
    m_def = max(z, eps(FT)^2 * Δz / Δt - m_0)
    uh3 = Geometry.Contravariant3Vector(uh0 * g33)
    inflow(u) = flux_per_u3 * max(z, u + uh0)
    r_of(u) =
        inflow(u) <= m_def ? r_e : r_e + (r_f - r_e) * inflow(u) / (inflow(u) + m_0)
    m_of(u) = m_0 + FT(0.2) * inflow(u)
    q_of(r) = SA.SVector(a, b, hb * (r_lo + r), g33)
    prev = SA.SVector(z, K_prev)

    u_A = CA._updraft_u3_quadratic_step(prev, q_of(starts_buoyant ? r_e : r_f))[1]
    r_A, m_A = r_of(u_A), m_of(u_A)
    u_B = CA._updraft_u3_quadratic_step(prev, q_of(r_A))[1]
    r_B, m_B = r_of(u_B), m_of(u_B)
    us = [u_A, u_B]
    u, r, m = u_B, r_B, m_B
    for picard in 2:rounds
        q = q_of(r)
        if picard >= 3
            u_A, u_B, r_A, r_B, m_A, m_B = CA._update_u3_secant_history(
                q, hb, r, K_prev, u_A, u_B, r_A, r_B, m_A, m_B, u, m,
            )
        end
        coeffs = CA._pack_u3_secant_coeffs(
            q, hb, r, u_A, u_B, r_A, r_B, m_A, m_B, Jρ1_f, a1_lo, uh3, m_def,
        )
        u = CA._updraft_u3_secant_step(prev, coeffs)[1]
        r, m = r_of(u), m_of(u)
        push!(us, u)
    end
    return [(max(z, u + uh0) - max(z, uh0)) / Δz for u in us]
end

@testset "Capping-cell iteration on flat and sloped faces" begin
    for FT in (Float32, Float64), starts_buoyant in (true, false)
        z = zero(FT)
        # `uh0 < 0` is a face over sloped terrain where the draft's
        # contravariant velocity points downward at `u₃¹ = 0`. Six rounds
        # bring the bracket to adjacent floats in the steepest case.
        for uh0 in (z, FT(2.5), FT(-0.05), FT(-2.5)), ρa_in in (FT(5e-6), FT(5e-9), z)
            w = _capping_face_inflow_speeds(FT, uh0, ρa_in, 6, starts_buoyant)
            (starts_buoyant || uh0 <= z) && @test maximum(w[1:2]) > FT(0.25)
            @test all(<(FT(0.01)), w[3:end])
        end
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

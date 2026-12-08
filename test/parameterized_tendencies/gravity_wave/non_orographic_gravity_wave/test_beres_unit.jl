# ============================================================================
# Beres (2004) NOGW — pure-function unit tests (no simulation build)
#
# This file groups the Beres source tests that call the source/heating kernels
# directly, with no `get_simulation`. They are cheap, CPU-only, and run as part
# of the package test suite (`parameterizations` TEST_GROUP). Three blocks:
#
#   1. Source spectrum            — CA.wave_source (transient Beres spectrum)
#   2. Steady (ν=0) component     — CA.wave_source c≈0 bin + _beres_steady_*
#   3. Canonical latent heating   — CA._beres_latent_heating dual-formulation oracle
#
# Simulation-based Beres coverage lives in test_beres_single_column.jl
# (single-column build) and test_beres_sphere_integration.jl (sphere build).
# ============================================================================

using Test
import Adapt
import ClimaAtmos as CA
import ClimaComms
import ClimaCore
import ClimaCore.Fields as Fields
import ClimaCore.Spaces as Spaces
import Thermodynamics as TD
import ClimaParams as CP
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

const BeresSourceParams = CA.BeresSourceParams
const wave_source = CA.wave_source
const V_hs_sq = CA.V_hs_sq
const _beres_steady_flux = CA._beres_steady_flux
const _beres_steady_horizontal_const = CA._beres_steady_horizontal_const

# NOTE: The wave_source / Beres spectrum computation is EDMF-mode-agnostic.
# It takes (Q0, h, u_heat, N_source) directly, so these unit tests apply
# identically whether the upstream EDMF is diagnostic or prognostic.
# The prognostic EDMF integration path is covered by the aquaplanet
# longrun (longrun_aquaplanet_allsky_progedmf_0M.yml).

@testset "Beres (2004) source spectrum" begin
    FT = Float64

    # Phase speed bins: -100 to +100 m/s in steps of 2 m/s
    dc = FT(4.0)
    cmax = FT(100.0)
    nc = Int(2 * cmax / dc + 1)  # 101 bins
    c = ntuple(n -> FT((n - 1) * dc - cmax), Val(nc))

    N_source = FT(0.01)

    beres = BeresSourceParams{FT}(;
        Q0_threshold = FT(1.157e-4),
        beres_scale_factor = FT(1.0),
        σ_x = FT(4000.0),
        ν_min = FT(2π / (120 * 60)),
        ν_max = FT(2π / (10 * 60)),
        n_ν = 9,
    )

    @testset "Output structure" begin
        Q0 = FT(10.0 / 86400.0)
        h = FT(10000.0)
        u_heat = FT(0.0)

        B = wave_source(c, u_heat, Q0, h, N_source, beres, Val(nc))

        @test B isa NTuple{nc, FT}
        @test length(B) == nc
        @test all(isfinite, B)
        @test !all(iszero, B)
    end

    @testset "Symmetry with U=0" begin
        Q0 = FT(10.0 / 86400.0)
        h = FT(10000.0)
        u_heat = FT(0.0)

        B = wave_source(c, u_heat, Q0, h, N_source, beres, Val(nc))

        mid = (nc + 1) ÷ 2
        for i in 1:(mid - 1)
            @test B[mid - i] ≈ -B[mid + i] atol = 1e-30 rtol = 1e-10
        end
        @test B[mid] == FT(0)
    end

    @testset "Q0² amplitude scaling" begin
        h = FT(10000.0)
        u_heat = FT(0.0)

        Q0_1 = FT(5.0 / 86400.0)
        Q0_2 = FT(10.0 / 86400.0)

        B1 = wave_source(c, u_heat, Q0_1, h, N_source, beres, Val(nc))
        B2 = wave_source(c, u_heat, Q0_2, h, N_source, beres, Val(nc))

        # Sample indices spread across the spectrum (must be ≤ nc)
        test_indices = filter(i -> i <= nc, [5, 10, 15, 20, div(nc, 2) - 5])
        for i in test_indices
            if abs(B1[i]) > 1e-40
                ratio = B2[i] / B1[i]
                @test ratio ≈ 4.0 rtol = 1e-10
            end
        end
    end

    @testset "Scale factor linearity" begin
        Q0 = FT(10.0 / 86400.0)
        h = FT(10000.0)
        u_heat = FT(0.0)

        beres_1x = BeresSourceParams{FT}(;
            beres.Q0_threshold, beres_scale_factor = FT(1.0),
            beres.σ_x, beres.ν_min, beres.ν_max, beres.n_ν,
        )
        beres_3x = BeresSourceParams{FT}(;
            beres.Q0_threshold, beres_scale_factor = FT(3.0),
            beres.σ_x, beres.ν_min, beres.ν_max, beres.n_ν,
        )

        B1 = wave_source(c, u_heat, Q0, h, N_source, beres_1x, Val(nc))
        B2 = wave_source(c, u_heat, Q0, h, N_source, beres_3x, Val(nc))

        for i in 1:nc
            @test B2[i] ≈ 3.0 * B1[i] atol = 1e-40
        end
    end

    @testset "Doppler shift with nonzero U" begin
        Q0 = FT(10.0 / 86400.0)
        h = FT(10000.0)
        u_heat = FT(10.0)

        B = wave_source(c, u_heat, Q0, h, N_source, beres, Val(nc))

        @test all(isfinite, B)

        positive_max = FT(0)
        negative_min = FT(0)
        for i in 1:nc
            if B[i] > positive_max
                positive_max = B[i]
            end
            if B[i] < negative_min
                negative_min = B[i]
            end
        end
        @test positive_max > 0
        @test negative_min < 0
    end

    @testset "Zero Q0 gives zero spectrum" begin
        Q0 = FT(0.0)
        h = FT(10000.0)
        u_heat = FT(0.0)

        B = wave_source(c, u_heat, Q0, h, N_source, beres, Val(nc))

        @test all(iszero, B)
    end

    @testset "Beres 2004 Figure 1 reference (single frequency)" begin
        # Figure 1b: σ_x = 2.5 km, h = 5 km, single freq ν = 0.02 cyc/min
        # J₀ = 0.004 K/s, N = 0.012 s⁻¹, U = 0, L = 1000 km, τ = 1 s
        ν_single = FT(2π * 0.02 / 60)
        Δν_narrow = FT(ν_single * 0.01)

        beres_fig1 = BeresSourceParams{FT}(;
            Q0_threshold = FT(0),
            beres_scale_factor = FT(1.0),
            σ_x = FT(2500.0),
            ν_min = ν_single - Δν_narrow,
            ν_max = ν_single + Δν_narrow,
            n_ν = 5,
        )

        N_fig1 = FT(0.012)
        Q0_fig1 = FT(0.004)
        h_fig1 = FT(5000.0)
        u_heat_fig1 = FT(0.0)

        dc_fine = FT(2.0)
        cmax_fine = FT(60.0)
        nc_fine = Int(2 * cmax_fine / dc_fine + 1)
        c_fine = ntuple(n -> FT((n - 1) * dc_fine - cmax_fine), Val(nc_fine))

        B_fig1 = wave_source(
            c_fine, u_heat_fig1, Q0_fig1, h_fig1, N_fig1,
            beres_fig1, Val(nc_fine),
        )

        @test all(isfinite, B_fig1)

        # With U=0, spectrum should be antisymmetric
        mid = (nc_fine + 1) ÷ 2
        for i in 1:(mid - 1)
            @test B_fig1[mid - i] ≈ -B_fig1[mid + i] atol = 1e-30 rtol = 1e-8
        end

        # Find peak phase speed and value
        max_val = FT(0)
        peak_c = FT(0)
        for i in (mid + 1):nc_fine
            if B_fig1[i] > max_val
                max_val = B_fig1[i]
                peak_c = c_fine[i]
            end
        end

        println("Fig 1b reference test:")
        println("  Peak phase speed: $(peak_c) m/s (paper: ~15 m/s)")
        println("  Peak value: $(max_val)")

        @test 5.0 < peak_c < 40.0
        @test max_val > 0
    end

    @testset "Magnitude comparison with AD spectrum" begin
        Q0 = FT(10.0 / 86400.0)
        h = FT(12000.0)
        u_heat = FT(0.0)

        B = wave_source(c, u_heat, Q0, h, N_source, beres, Val(nc))

        max_B = maximum(abs, B)
        @test max_B > 0
        @test max_B < 1e10

        println("Beres spectrum max amplitude: ", max_B)
    end

    @testset "Different n_ν values (convergence)" begin
        Q0 = FT(10.0 / 86400.0)
        h = FT(10000.0)
        u_heat = FT(0.0)

        beres_5 = BeresSourceParams{FT}(;
            beres.Q0_threshold, beres.beres_scale_factor,
            beres.σ_x, beres.ν_min, beres.ν_max, n_ν = 5,
        )
        beres_9 = beres
        beres_13 = BeresSourceParams{FT}(;
            beres.Q0_threshold, beres.beres_scale_factor,
            beres.σ_x, beres.ν_min, beres.ν_max, n_ν = 13,
        )

        B5 = wave_source(c, u_heat, Q0, h, N_source, beres_5, Val(nc))
        B9 = wave_source(c, u_heat, Q0, h, N_source, beres_9, Val(nc))
        B13 = wave_source(c, u_heat, Q0, h, N_source, beres_13, Val(nc))

        diff_5_9 = sum(abs, B5 .- B9)
        diff_9_13 = sum(abs, B9 .- B13)

        println("Convergence: |B5-B9| = $diff_5_9, |B9-B13| = $diff_9_13")
        if diff_5_9 > 1e-40
            @test diff_9_13 < diff_5_9
        end
    end

    @testset "Invalid n_ν and frequency bounds rejected" begin
        valid_kw = (;
            Q0_threshold = FT(1e-4),
            beres_scale_factor = FT(1.0),
            σ_x = FT(4000.0),
            ν_min = FT(2π / (120 * 60)),
            ν_max = FT(2π / (10 * 60)),
            n_ν = 9,
        )
        for bad_n in (6, 10, 1, -3)
            @test_throws ErrorException BeresSourceParams{FT}(;
                valid_kw...,
                n_ν = bad_n,
            )
        end
        @test_throws ErrorException BeresSourceParams{FT}(;
            valid_kw...,
            ν_min = FT(-1e-4),
        )
        @test_throws ErrorException BeresSourceParams{FT}(;
            valid_kw...,
            ν_min = valid_kw.ν_max,
        )
        @test_throws ErrorException BeresSourceParams{FT}(;
            valid_kw...,
            ν_min = FT(2) * valid_kw.ν_max,
        )
        @test_throws ErrorException BeresSourceParams{FT}(;
            valid_kw...,
            ν_min = FT(NaN),
        )
        # Boundary case ν_min == 0 < ν_max is valid.
        bsp_zero = BeresSourceParams{FT}(; valid_kw..., ν_min = FT(0))
        @test bsp_zero.ν_min == FT(0)
    end

    @testset "Sign convention: sgn(ĉ) consistent with propagator" begin
        # Test that the Beres source spectrum produces the correct sign
        # pattern for the CAM/WACCM convention: sgn(c_hat) outside the
        # integral, where c_hat = c - u_heat.
        #
        # With u_heat = 5 m/s:
        #   c > u_heat  →  c_hat > 0  →  B(c) > 0  (eastward flux)
        #   c < u_heat  →  c_hat < 0  →  B(c) < 0  (westward flux)
        #   c ≈ u_heat  →  c_hat ≈ 0  →  B(c) = 0  (critical level)
        Q0 = FT(10.0 / 86400.0)
        h = FT(10000.0)
        u_heat = FT(5.0)

        B = wave_source(c, u_heat, Q0, h, N_source, beres, Val(nc))

        mid = (nc + 1) ÷ 2  # c = 0 bin
        # Find the bin closest to c = u_heat
        c_hat_idx = findfirst(i -> c[i] >= u_heat, 1:nc)

        # All bins well above u_heat should have B > 0
        for i in (c_hat_idx + 2):nc
            if abs(B[i]) > 1e-40
                @test B[i] > 0
            end
        end

        # All bins well below u_heat should have B < 0
        for i in 1:(c_hat_idx - 2)
            if abs(B[i]) > 1e-40
                @test B[i] < 0
            end
        end

        # Verify antisymmetry is broken: spectrum should NOT be symmetric
        # about c=0 when u_heat ≠ 0 (Doppler shift breaks symmetry)
        asymmetry = sum(abs, B[i] + B[nc + 1 - i] for i in 1:mid)
        total = sum(abs, B)
        @test asymmetry / total > 1e-4
    end
end

# ============================================================================
# Beres (2004) §4 squall-line spectrum — asymmetric case with u_heat ≠ 0
#
# Uses the Beres (2004) Section 4 squall-line parameters (σ_x = 2500 m,
# h = 5000 m, u_heat = −5 m/s, N = 0.012 s⁻¹, Q₀ = 0.004 K/s) but note
# that our implementation uses a WHITE-NOISE time spectrum, not the CRM-derived
# red-noise spectrum in Beres' Figs. 12–13.  This means:
#   - Peak locations are roughly symmetric in |ĉ| about u_heat, at
#     |ĉ_peak| ≈ 14 m/s (from the U=0 Fig. 1b test above).  Beres' Fig. 13
#     shows asymmetric peaks at ĉ ≈ +25 and −6 because his red-noise spectrum
#     weights lower frequencies more heavily.
#   - The spectrum decays slowly at large |c| instead of cutting off sharply,
#     because white noise excites all frequencies.
#
# Assertions below test the white-noise implementation against physics that
# hold regardless of the time spectrum: sign convention, critical level,
# Doppler-shifted peak symmetry, east > west asymmetry from σ_x.
#
# Does NOT test: vertical propagation/drag (see test_beres_single_column.jl),
# or full-simulation wiring (see test_beres_sphere_integration.jl).
# ============================================================================
@testset "Beres 2004 §4 squall-line spectrum (white-noise)" begin
    FT = Float64

    # --- Beres (2004) Section 4 squall-line parameters ---
    σ_x = FT(2500.0)   # m, narrow convective cell (Fig. 13 / Fig. 1b)
    h = FT(5000.0)   # m, heating depth
    u_heat = FT(-5.0)     # m/s, mean wind in heating region
    N = FT(0.012)    # s⁻¹, buoyancy frequency
    Q0 = FT(0.004)    # K/s, peak heating rate

    # Fine phase-speed grid covering ±60 m/s (dc = 2 m/s, nc = 61)
    # dc=2 keeps nc small enough to avoid ntuple/Val compile-time blowup.
    dc_sq = FT(2.0)
    cmax_sq = FT(60.0)
    nc_sq = Int(2 * cmax_sq / dc_sq + 1)  # 61
    c_sq = ntuple(n -> FT((n - 1) * dc_sq - cmax_sq), Val(nc_sq))

    beres_sq = BeresSourceParams{FT}(;
        Q0_threshold = FT(0),
        beres_scale_factor = FT(1.0),
        σ_x = σ_x,
        ν_min = FT(2π / (120 * 60)),   # period 120 min
        ν_max = FT(2π / (10 * 60)),    # period 10 min
        n_ν = 9,
    )

    B_sq = wave_source(c_sq, u_heat, Q0, h, N, beres_sq, Val(nc_sq))

    # Helper: find index of c closest to a target value
    function closest_idx(target)
        _, idx = findmin(n -> abs(c_sq[n] - target), 1:nc_sq)
        return idx
    end

    # Find eastward peak (max positive B, restricted to c > u_heat)
    i_uheat = closest_idx(u_heat)
    east_max_val = FT(0)
    east_peak_c = FT(0)
    for i in (i_uheat + 1):nc_sq
        if B_sq[i] > east_max_val
            east_max_val = B_sq[i]
            east_peak_c = c_sq[i]
        end
    end

    # Find westward peak (most negative B, restricted to c < u_heat)
    west_min_val = FT(0)
    west_peak_c = FT(0)
    for i in 1:(i_uheat - 1)
        if B_sq[i] < west_min_val
            west_min_val = B_sq[i]
            west_peak_c = c_sq[i]
        end
    end

    # Intrinsic phase speeds at peaks
    east_chat = east_peak_c - u_heat
    west_chat = west_peak_c - u_heat

    println("Squall-line spectrum (white-noise):")
    println(
        "  Eastward peak: c = $(east_peak_c) m/s (ĉ = $(east_chat)), B = $(east_max_val)",
    )
    println(
        "  Westward peak: c = $(west_peak_c) m/s (ĉ = $(west_chat)), B = $(west_min_val)",
    )

    @testset "Peak locations: Doppler-shifted from U=0 reference" begin
        # With U=0, the Fig. 1b test finds peak at c ≈ 14 m/s.  With
        # u_heat = -5, peaks should Doppler-shift to c ≈ u_heat ± 14,
        # i.e. eastward peak near +9, westward near -19.
        # Tolerance: ±5 m/s for quadrature discretisation.
        @test 4.0 < east_peak_c < 16.0
        @test -24.0 < west_peak_c < -14.0
    end

    @testset "Intrinsic peak symmetry (white-noise → |ĉ| symmetric)" begin
        # White-noise time spectrum means the integrand is symmetric in
        # |ν̂|, so the magnitude spectrum |B_0| should be roughly
        # symmetric about u_heat in intrinsic phase speed.
        @test abs(east_chat) ≈ abs(west_chat) atol = 4.0
    end

    @testset "East-west asymmetry (σ_x = 2.5 km)" begin
        # With σ_x = 2.5 km (narrow cell) and u_heat = -5 m/s, the
        # eastward lobe is larger than the westward lobe.  This asymmetry
        # comes from the Gaussian spatial spectrum G_k: eastward waves
        # (c > 0) map to smaller |k| = ν/c than westward waves (c < 0),
        # and the Gaussian G_k ∝ exp(-k²σ_x²/2) favours smaller |k|.
        @test east_max_val > abs(west_min_val)
    end

    @testset "Critical level: B small near c = u_heat" begin
        # At c = u_heat, ĉ = 0 and B_0 = 0 exactly.  With dc = 2 m/s,
        # u_heat = -5 doesn't land on a grid point — the nearest point
        # has |ĉ| = 1 m/s, so B is small but nonzero.  Check that it's
        # negligible relative to the peak (< 1%).
        B_at_uheat = B_sq[closest_idx(u_heat)]
        max_B = maximum(abs, B_sq)
        @test abs(B_at_uheat) < 0.01 * max_B
    end

    @testset "Spectrum decays at large |c|" begin
        # White noise means the spectrum doesn't cut off sharply, but it
        # should still decay substantially at large |c|.  Check that the
        # amplitude at the grid edges (|c| = 60) is < 1% of peak.
        max_B = maximum(abs, B_sq)
        edge_B = max(abs(B_sq[1]), abs(B_sq[nc_sq]))
        println("  Edge/peak ratio: $(edge_B / max_B)")
        @test edge_B < 0.01 * max_B
    end

    @testset "Sign convention: sgn(ĉ) consistency" begin
        # B > 0 for c > u_heat (eastward intrinsic propagation)
        # B < 0 for c < u_heat (westward intrinsic propagation)
        noise_floor = 1e-3 * maximum(abs, B_sq)
        for i in 1:nc_sq
            if abs(B_sq[i]) > noise_floor
                c_hat = c_sq[i] - u_heat
                if c_hat > FT(1e-6)
                    @test B_sq[i] > 0
                elseif c_hat < -FT(1e-6)
                    @test B_sq[i] < 0
                end
            end
        end
    end
end

# ============================================================================
# Steady (ν=0) stationary-mechanical component of the Beres source
# (Beres 2004 Eqs. 31–34), normalization per the (30)→(32) rederivation. The
# reference grid and H value hard-coded below (V_hs_sq, β, even-folded H, F_T
# continuous/discrete, R table, L-invariance) were computed offline from the
# closed-form expressions in the docstrings of `_beres_steady_flux` and
# `_beres_steady_horizontal_const`.
# ============================================================================
@testset "Beres steady (ν=0) source" begin
    FT = Float64

    dc = FT(4.0)
    cmax = FT(100.0)
    nc = Int(2 * cmax / dc + 1)          # 51 bins, exact c=0 bin present
    c = ntuple(n -> FT((n - 1) * dc - cmax), Val(nc))
    n_zero = clamp(round(Int, cmax / dc) + 1, 1, nc)
    @test c[n_zero] == FT(0)             # grid has an exact c=0 bin

    N_source = FT(0.012)

    # Steady-source constants (code defaults).
    σx = FT(4000.0)
    Lsys = FT(1.0e6)
    dcf = FT(1.0)
    νmin = FT(8.727e-4)
    sf = FT(2.0e-6)

    # Identical params except the steady flag.
    kw = (;
        Q0_threshold = FT(1.157e-4),
        beres_scale_factor = sf,
        σ_x = σx,
        ν_min = νmin,
        ν_max = FT(1.047e-2),
        n_ν = 9,
    )
    beres_off = BeresSourceParams{FT}(; kw..., beres_steady_source = false)
    beres_on = BeresSourceParams{FT}(;
        kw...,
        beres_steady_source = true,
        beres_steady_dc_frac = dcf,
        beres_L_system = Lsys,
    )

    # Convenience wrapper matching beres_on's settings.
    sflux(U, h, Q0; nha = 1) =
        _beres_steady_flux(U, N_source, h, Q0, sf, nha, FT(0.1), σx, Lsys, dcf, νmin)

    @testset "V_hs_sq isolated shape factor" begin
        h = FT(6000.0)
        # Finite at the resonance m = π/h, equal to h²/4.
        @test V_hs_sq(FT(π) / h, h) ≈ h^2 / 4 rtol = 1e-12
        # No NaN/Inf across a sweep through resonance.
        for m in range(FT(0.3) * FT(π) / h, FT(3) * FT(π) / h; length = 200)
            @test isfinite(V_hs_sq(m, h))
        end
        # Identity to the transient amplitude R:
        #   R² == V_hs_sq(m,h) · m² / (N² − ν̂²)²
        N2 = N_source^2
        ν_hat = FT(0.5) * N_source
        for m in range(FT(0.3) * FT(π) / h, FT(3) * FT(π) / h; length = 50)
            abs(m - FT(π) / h) < 1e-6 && continue
            m_h = m * h
            δ = m_h - FT(π)
            sinc_δ = abs(δ) < FT(1e-10) ? FT(1) : sin(δ) / δ
            R = FT(π) * m * h * (-sinc_δ / (m_h + FT(π))) / (N2 - ν_hat^2)
            @test R^2 ≈ V_hs_sq(m, h) * m^2 / (N2 - ν_hat^2)^2 rtol = 1e-12
        end
    end

    @testset "Even-folded horizontal constant H" begin
        # Closed-form H matches the offline-computed quadrature reference value.
        H = _beres_steady_horizontal_const(σx, Lsys)
        @test H > 0
        @test H ≈ 2.993366e7 rtol = 1e-5
        # L-invariance bug-detector: H grows only logarithmically with L (×~2.23
        # over ×100 in L), and the steady flux's ENTIRE L-dependence is via H.
        H100 = _beres_steady_horizontal_const(σx, FT(100) * Lsys)
        @test H100 / H < 3.0                       # logarithmic, not power-law
        @test H100 / H ≈ 2.2307 rtol = 1e-3
        f1 = sflux(FT(15.0), FT(5000.0), FT(5e-5))
        f100 = _beres_steady_flux(
            FT(15.0), N_source, FT(5000.0), FT(5e-5), sf, 1, FT(0.1),
            σx, FT(100) * Lsys, dcf, νmin,
        )
        @test f100 / f1 ≈ H100 / H rtol = 1e-12    # no second L beyond H
    end

    @testset "Bit-identical when flag OFF; steady only touches c≈0 bin" begin
        for (Q0, h, u_heat) in [
            (FT(5e-5), FT(6000.0), FT(15.0)),
            (FT(2e-5), FT(8000.0), FT(-12.0)),
            (FT(1e-4), FT(5000.0), FT(0.0)),
            (FT(3e-5), FT(10000.0), FT(25.0)),
        ]
            B_off = wave_source(c, u_heat, Q0, h, N_source, beres_off, Val(nc))
            B_on = wave_source(c, u_heat, Q0, h, N_source, beres_on, Val(nc))
            # Transient bins are bit-identical away from c=0 (exact ==).
            for n in 1:nc
                n == n_zero && continue
                @test B_on[n] == B_off[n]
            end
            # The c=0 bin is transient-zero, and ON adds the steady flux there.
            @test B_off[n_zero] == FT(0)
            @test B_on[n_zero] == sflux(u_heat, h, Q0)
        end
    end

    @testset "c=0 bin found when it is a rounding step away from 0" begin
        # On a GPU, rounding can leave the c = 0 bin slightly off 0 (1.5e-6 in Float32).
        # It must still get no transient part and the steady flux.
        c_off = ntuple(n -> n == n_zero ? FT(1.5e-6) : c[n], Val(nc))
        for (Q0, h, u_heat) in [
            (FT(5e-5), FT(6000.0), FT(15.0)),
            (FT(2e-5), FT(8000.0), FT(-12.0)),
        ]
            B_off = wave_source(c_off, u_heat, Q0, h, N_source, beres_off, Val(nc))
            B_on = wave_source(c_off, u_heat, Q0, h, N_source, beres_on, Val(nc))
            @test B_off[n_zero] == FT(0)
            @test B_on[n_zero] == sflux(u_heat, h, Q0)
        end
    end

    @testset "Graceful no-op when the grid has no exact c=0 bin" begin
        # cmax/dc not an integer ⇒ no c[n] == 0. The steady source has no config
        # switch and defaults ON, so its deposition is gated by the grid alone:
        # on such a grid it must silently produce nothing extra (not corrupt a
        # nonzero edge bin). beres_on here is identical to the c=0-bin case above.
        dc_bad = FT(4.0)
        cmax_bad = FT(98.0)                  # 98/4 = 24.5 ⇒ no c=0 bin
        nc_bad = Int(floor(2 * cmax_bad / dc_bad + 1))
        c_bad = ntuple(n -> FT((n - 1) * dc_bad - cmax_bad), Val(nc_bad))
        @test all(!=(FT(0)), c_bad)          # confirm there is genuinely no c=0 bin
        for (Q0, h, u_heat) in [
            (FT(5e-5), FT(6000.0), FT(15.0)),
            (FT(1e-4), FT(5000.0), FT(-20.0)),
        ]
            B_off = wave_source(c_bad, u_heat, Q0, h, N_source, beres_off, Val(nc_bad))
            B_on = wave_source(c_bad, u_heat, Q0, h, N_source, beres_on, Val(nc_bad))
            # Steady-ON is bit-identical to steady-OFF everywhere: no deposition.
            for n in 1:nc_bad
                @test B_on[n] == B_off[n]
            end
        end
    end

    @testset "Reference grid match (Eqs 31–34, even-folded H + DC weight)" begin
        # N=0.012, Q0=5e-5, σ_x=4000, sf=2e-6, L=1e6, dc_frac=1, ν_min=8.727e-4, n_h_avg=1.
        Q0 = FT(5e-5)
        ref = [          # (U, h, F_steady_bin) computed offline from Eqs 31–34
            (FT(5.0), FT(6000.0), -2.951007969339e-07),
            (FT(10.0), FT(6000.0), -5.517182327405e-07),
            (FT(15.0), FT(6000.0), -2.615270829043e-06),
            (FT(20.0), FT(6000.0), -3.954343639577e-06),
            (FT(30.0), FT(6000.0), -1.543708984643e-06),
            (FT(-15.0), FT(6000.0), 2.615270829043e-06),
            (FT(15.0), FT(5000.0), -4.838131967350e-06),
        ]
        for (U, h, fref) in ref
            @test sflux(U, h, Q0) ≈ FT(fref) rtol = 1e-10
        end
    end

    @testset "U→0 limit: flux→0, finite, no NaN" begin
        h = FT(6000.0)
        Q0 = FT(5e-5)
        # Hard guard at |U|<1e-6.
        @test sflux(FT(1e-7), h, Q0) == FT(0)
        @test sflux(FT(0.0), h, Q0) == FT(0)
        # Decreasing magnitude toward 0 as U shrinks; always finite.
        mags = FT[]
        for U in (FT(10.0), FT(1.0), FT(1e-2), FT(1e-4))
            f = sflux(U, h, Q0)
            @test isfinite(f)
            push!(mags, abs(f))
        end
        @test issorted(mags; rev = true)
    end

    @testset "Near-resonance is finite (n_h_avg = 1 and 5)" begin
        h = FT(6000.0)
        Q0 = FT(5e-5)
        U_res = N_source * h / FT(π)   # m₀ = N/|U| = π/h exactly
        @test isfinite(sflux(U_res, h, Q0; nha = 1))
        @test isfinite(sflux(U_res, h, Q0; nha = 5))
    end

    @testset "Sign: steady flux decelerates U" begin
        h = FT(6000.0)
        Q0 = FT(5e-5)
        # ON at c=0 must be negative for U>0 (opposes eastward flow), positive for U<0.
        for U in (FT(20.0), FT(8.0))
            B_on = wave_source(c, U, Q0, h, N_source, beres_on, Val(nc))
            @test B_on[n_zero] < 0
        end
        for U in (FT(-20.0), FT(-8.0))
            B_on = wave_source(c, U, Q0, h, N_source, beres_on, Val(nc))
            @test B_on[n_zero] > 0
        end
    end
end

# ============================================================================
# Beres canonical latent-heating — pointwise dual-formulation oracle
#
# The shipped in-cloud heating (when `nogw_beres_heating_latent: true`) is
#   Q_lat = (1/cp⁽ʲ⁾) [ L_v·(dq_lcl + dq_rai) + L_s·(dq_icl + dq_sno) ]
# i.e. CA._beres_latent_heating, built from the CloudMicrophysics 1-moment
# *aggregated* phase-change tendencies (the tested `_aggregate_tendencies`).
#
# An integral-only check cannot localize a sign/coefficient bug in a small
# melt/freeze term — such a bug preserves the column integral while corrupting
# the vertical SHAPE, which is the entire reason for the change (Beres-G
# consumes the profile). So this test computes Q_lat a SECOND, independent way —
# the explicit per-process Σ_p L_p R_p sum over the verbose source terms — and
# requires agreement at EVERY state to ~machine precision.
#
# The two forms are algebraically identical (the reservoir grouping is just the
# explicit sum regrouped), so they must match to round-off. A mismatch localizes
# a sign or selection error in the explicit oracle below; a clean match confirms
# the shipped reservoir form picks up every phase change with the right sign —
# including the freezing terms (S_accr_lcl_sno_cold, S_accr_rai_sno_cold) and the
# warm-arm ice-rain melt (S_accr_melt_icl_rai) that a naive hand-selection omits.
# ============================================================================

# Independent oracle: the explicit canonical sum Q_lat = (1/cp) Σ_p L_p R_p,
# assembled from the individual verbose source terms with hand-assigned signs
# and the COMPLETE latent-heat-releasing selection (audited against
# CloudMicrophysics `_aggregate_tendencies`). L_f is derived as L_s − L_v so the
# two forms share identical constants and must agree to round-off.
function Q_lat_explicit(mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno)
    FT = typeof(ρ)
    src = BMT.bulk_microphysics_tendencies(
        BMT.InstantaneousVerbose(),
        BMT.Microphysics1Moment(),
        mp,
        thp,
        ρ,
        T,
        FT(0),
        q_tot,
        q_lcl,
        q_icl,
        q_rai,
        q_sno,
    )
    Lv = TD.Parameters.LH_v0(thp)
    Ls = TD.Parameters.LH_s0(thp)
    Lf = Ls - Lv
    cp = TD.cp_m(thp, q_tot, q_lcl, q_icl)

    # vapor ↔ liquid (condensation/evaporation), +L_v
    q_vap_liq = Lv * (src.S_phase_change_vap_lcl + src.S_phase_change_vap_rai)
    # vapor ↔ ice (deposition/sublimation), +L_s
    q_vap_ice = Ls * (src.S_phase_change_vap_icl + src.S_phase_change_vap_sno)
    # liquid → ice (freezing), +L_f
    freeze =
        src.S_accr_lcl_sno_cold +
        src.S_accr_freeze_icl_rai +
        src.S_accr_rai_sno_cold +
        src.S_freeze_lcl_icl
    # ice → liquid (melting), −L_f
    melt =
        src.S_melt_icl_lcl +
        src.S_melt_sno_rai +
        src.S_accr_melt_lcl_sno +
        src.S_accr_melt_icl_rai +
        src.S_accr_melt_rai_sno
    q_liq_ice = Lf * (freeze - melt)

    return (q_vap_liq + q_vap_ice + q_liq_ice) / cp
end

# Source terms that must be exercised (nonzero in at least one swept state) for
# the oracle to actually cover the freeze/melt sign handling.
const FREEZE_MELT_TERMS = (
    :S_accr_lcl_sno_cold,
    :S_accr_freeze_icl_rai,
    :S_accr_rai_sno_cold,
    :S_melt_icl_lcl,
    :S_melt_sno_rai,
    :S_accr_melt_lcl_sno,
    :S_accr_melt_icl_rai,
    :S_accr_melt_rai_sno,
    :S_freeze_lcl_icl,
)

@testset "Beres canonical latent heating: dual-formulation oracle" begin
    for FT in (Float32, Float64)
        @testset "FT = $FT" begin
            toml_dict = CP.create_toml_dict(FT)
            mp = CMP.Microphysics1MParams(
                toml_dict;
                rain_autoconversion = CMP.PrescribedNd(toml_dict),
            )
            # `_beres_latent_heating` sums CM BMT on both the bulk and
            # implicit 1M parameter sets. Here we exercise the "no implicit
            # split" case: all processes live on `mp`, and `mp_imp` has every
            # process nulled so its BMT contribution is zero.
            mp_imp = CMP.Microphysics1MParams(
                toml_dict;
                cloud_liquid_formation = nothing,
                cloud_ice_formation = nothing,
                cloud_ice_melt = nothing,
                cloud_liquid_freezing = nothing,
                rain_autoconversion = nothing,
                snow_autoconversion = nothing,
                rain_condensation_evaporation = nothing,
                snow_deposition_sublimation = nothing,
                snow_melt = nothing,
                cloud_liquid_rain_accretion = nothing,
                cloud_liquid_snow_accretion = nothing,
                cloud_ice_rain_accretion = nothing,
                cloud_ice_snow_accretion = nothing,
                rain_snow_accretion = nothing,
            )
            thp = TD.Parameters.ThermodynamicsParameters(toml_dict)

            ρ = FT(0.7)  # kg/m³, mid-troposphere
            # Sweep temperature across the melting layer so cold (freezing),
            # warm (melting) and mixed-phase arms all activate, with all four
            # condensate species present so accretion/melt terms are nonzero.
            Ts = FT.((248, 258, 268, 271, 273, 275, 285, 298))
            qs = (
                # (q_tot, q_lcl, q_icl, q_rai, q_sno)
                (FT(1.5e-2), FT(1.0e-3), FT(8.0e-4), FT(6.0e-4), FT(5.0e-4)),
                (FT(2.0e-2), FT(2.0e-3), FT(2.0e-4), FT(1.0e-3), FT(1.0e-3)),
                (FT(8.0e-3), FT(5.0e-4), FT(1.2e-3), FT(2.0e-4), FT(9.0e-4)),
                (FT(2.5e-2), FT(3.0e-3), FT(0.0), FT(1.5e-3), FT(2.0e-4)),
            )

            exercised = Dict(s => false for s in FREEZE_MELT_TERMS)
            maxrelerr = zero(FT)
            rtol = FT === Float32 ? FT(2e-4) : FT(1e-6)
            atol = FT === Float32 ? FT(1e-9) : FT(1e-10)

            for T in Ts, (q_tot, q_lcl, q_icl, q_rai, q_sno) in qs
                shipped = CA._beres_latent_heating(
                    mp,
                    mp_imp,
                    thp,
                    ρ,
                    T,
                    FT(0),
                    q_tot,
                    q_lcl,
                    q_icl,
                    q_rai,
                    q_sno,
                )
                oracle =
                    Q_lat_explicit(mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno)

                # The load-bearing assertion: pointwise agreement to round-off.
                @test isapprox(shipped, oracle; rtol = rtol, atol = atol)
                if abs(oracle) > atol
                    maxrelerr =
                        max(maxrelerr, abs(shipped - oracle) / abs(oracle))
                end

                # Track which freeze/melt terms the sweep actually exercises.
                src = BMT.bulk_microphysics_tendencies(
                    BMT.InstantaneousVerbose(),
                    BMT.Microphysics1Moment(),
                    mp,
                    thp,
                    ρ,
                    T,
                    FT(0),
                    q_tot,
                    q_lcl,
                    q_icl,
                    q_rai,
                    q_sno,
                )
                for s in FREEZE_MELT_TERMS
                    abs(getfield(src, s)) > atol && (exercised[s] = true)
                end
            end

            @info "Q_lat oracle agreement (FT=$FT): max relative error = $maxrelerr"

            # Coverage: the sweep must actually exercise freezing AND melting,
            # otherwise the oracle silently passes without testing those signs.
            n_exercised = count(values(exercised))
            @info "freeze/melt terms exercised (FT=$FT): $n_exercised / $(length(FREEZE_MELT_TERMS))" exercised
            @test exercised[:S_melt_icl_lcl] || exercised[:S_melt_sno_rai]      # some melting
            @test exercised[:S_accr_lcl_sno_cold] ||
                  exercised[:S_accr_rai_sno_cold] ||
                  exercised[:S_accr_freeze_icl_rai]                            # some freezing
        end
    end
end

@testset "Beres canonical latent heating: physical sign sanity" begin
    FT = Float64
    toml_dict = CP.create_toml_dict(FT)
    mp = CMP.Microphysics1MParams(
        toml_dict;
        rain_autoconversion = CMP.PrescribedNd(toml_dict),
    )
    # Null implicit set; the single-mp sum collapses to `mp`'s contribution.
    mp_imp = CMP.Microphysics1MParams(
        toml_dict;
        cloud_liquid_formation = nothing,
        cloud_ice_formation = nothing,
        cloud_ice_melt = nothing,
        cloud_liquid_freezing = nothing,
        rain_autoconversion = nothing,
        snow_autoconversion = nothing,
        rain_condensation_evaporation = nothing,
        snow_deposition_sublimation = nothing,
        snow_melt = nothing,
        cloud_liquid_rain_accretion = nothing,
        cloud_liquid_snow_accretion = nothing,
        cloud_ice_rain_accretion = nothing,
        cloud_ice_snow_accretion = nothing,
        rain_snow_accretion = nothing,
    )
    thp = TD.Parameters.ThermodynamicsParameters(toml_dict)
    ρ = FT(0.7)

    # Warm, strongly supersaturated, no ice → net condensation → warming.
    T_warm = FT(295)
    q_sat_warm = TD.q_vap_saturation(thp, T_warm, ρ)
    Q_cond = CA._beres_latent_heating(
        mp,
        mp_imp,
        thp,
        ρ,
        T_warm,
        FT(0),               # w
        FT(2) * q_sat_warm,  # q_tot well above saturation
        FT(1e-3),
        FT(0),
        FT(5e-4),
        FT(0),
    )
    @test Q_cond > 0  # condensation releases latent heat

    # Warm, strongly subsaturated, rain present → net evaporation → cooling.
    Q_evap = CA._beres_latent_heating(
        mp,
        mp_imp,
        thp,
        ρ,
        T_warm,
        FT(0),                 # w
        FT(0.1) * q_sat_warm,  # very dry
        FT(0),
        FT(0),
        FT(1e-3),
        FT(0),
    )
    @test Q_evap < 0  # evaporation absorbs latent heat
end

@testset "Beres canonical latent heating: construction gate" begin
    # The getter must reject nogw_beres_heating_latent unless the run has BOTH
    # 1-moment microphysics (per-phase rates) AND prognostic_edmfx (per-draft
    # state). The validation reads parsed_args only and throws before `params`
    # is dereferenced, so `nothing` params is safe for the rejection paths.
    base = Dict{String, Any}(
        "non_orographic_gravity_wave" => true,
        "nogw_beres_source" => true,
        "nogw_beres_heating_latent" => true,
        "turbconv" => "prognostic_edmfx",
        "microphysics_model" => "1M",
    )

    # 0M microphysics → reject (no explicit per-phase rates).
    args_0m = merge(base, Dict("microphysics_model" => "0M"))
    @test_throws ErrorException CA.get_non_orographic_gravity_wave_model(
        args_0m,
        nothing,
        Float64,
    )

    # diagnostic_edmfx → reject (no per-draft prognostic condensate state).
    args_diag = merge(base, Dict("turbconv" => "diagnostic_edmfx"))
    @test_throws ErrorException CA.get_non_orographic_gravity_wave_model(
        args_diag,
        nothing,
        Float64,
    )

    # The struct itself defaults heating_latent to false (inert path).
    bsp = CA.BeresSourceParams{Float64}(;
        Q0_threshold = 1.0e-5,
        beres_scale_factor = 2.0e-6,
        σ_x = 4000.0,
        ν_min = 8.727e-4,
        ν_max = 1.047e-2,
        n_ν = 9,
    )
    @test bsp.heating_latent == false
end

struct _TestIsbitsSweep <: CA.ColumnSweep
    a::Float32
end

struct _TestNonIsbitsSweep <: CA.ColumnSweep
    a::Vector{Float32}
end

# Panel-by-panel Boole's rule reference for `_beres_spectrum_single_h`.
function _ref_beres_spectrum_single_h(
    c_n::FT,
    h::FT,
    u_heat::FT,
    N2::FT,
    N_source::FT,
    Q0_half_σx2::FT,
    σ_x_sq::FT,
    inv_sqrt2pi::FT,
    ν_min::FT,
    dν::FT,
    n_ν::Int,
    w_end::FT,
    w_odd::FT,
    w_mid::FT,
) where {FT}
    integral = zero(FT)
    ν_hat_min = FT(1e-4) * N_source
    c_n_sq = c_n^2
    weights = (w_end, w_odd, w_mid, w_odd, w_end)
    n_panels = div(n_ν - 1, 4)
    for p in 0:(n_panels - 1)
        for ip in 0:4
            idx = 4 * p + ip + 1
            ν_j = ν_min + FT(idx - 1) * dν
            k = ν_j / c_n
            ν_hat = ν_j - k * u_heat
            abs_ν_hat = abs(ν_hat)
            if abs_ν_hat < ν_hat_min || abs_ν_hat >= N_source
                continue
            end
            m_sq = k^2 * (N2 / ν_hat^2 - one(FT))
            if m_sq <= zero(FT)
                continue
            end
            m = sqrt(m_sq)
            N2_minus_νhat2 = N2 - ν_hat^2
            R_sq = V_hs_sq(m, h) * m^2 / N2_minus_νhat2^2
            Q0Gk_sq = Q0_half_σx2 * exp(-k^2 * σ_x_sq / FT(2))
            B_sq = Q0Gk_sq * R_sq
            propagation_factor = sqrt(N2_minus_νhat2) / abs_ν_hat
            F_kν = inv_sqrt2pi * propagation_factor * B_sq
            f_val = F_kν * (ν_j / c_n_sq)
            integral = integral + weights[ip + 1] * f_val
        end
    end
    return integral
end

@testset "NOGW GPU kernel helpers and guards" begin
    @testset "UniformPhaseSpeeds and _as_c_grid" begin
        for FT in (Float32, Float64)
            cmax = FT(100.0)
            dc = FT(0.8)
            nc = Int(floor(FT(2 * cmax / dc + 1)))
            c = ntuple(n -> FT((n - 1) * dc - cmax), Val(nc))

            g = CA._as_c_grid(c, (; gw_cmax = cmax, gw_dc = dc), Val(nc), FT)
            @test g isa CA.UniformPhaseSpeeds{nc, FT}
            @test length(g) == nc
            @test all(n -> g[n] === c[n], 1:nc)

            # _resolve_c_grid returns pre-resolved gw_c_grid without rebuild.
            @test CA._resolve_c_grid((; gw_c_grid = g), Val(nc), FT) === g
            g_fb = CA._resolve_c_grid(
                (; gw_c = c, gw_cmax = cmax, gw_dc = dc),
                Val(nc),
                FT,
            )
            @test g_fb === g

            # Non-uniform tuple and Vector fall back to NTuple{nc, FT}.
            c_nonunif = (FT(-10), FT(-4), FT(0), FT(5), FT(10))
            g_nu = CA._as_c_grid(c_nonunif, (;), Val(5), FT)
            @test g_nu isa NTuple{5, FT}
            @test g_nu === c_nonunif

            c_vec_nu = collect(c_nonunif)
            g_vnu = CA._as_c_grid(c_vec_nu, (;), Val(5), FT)
            @test g_vnu isa NTuple{5, FT}
            @test all(n -> g_vnu[n] === c_nonunif[n], 1:5)

            # Uniform Vector without gw_cmax/gw_dc recovers UniformPhaseSpeeds.
            c_vec_u = FT[-4, -2, 0, 2, 4]
            g_vu = CA._as_c_grid(c_vec_u, (;), Val(5), FT)
            @test g_vu isa CA.UniformPhaseSpeeds{5, FT}
            @test all(n -> g_vu[n] === c_vec_u[n], 1:5)
        end
    end

    @testset "ColumnSweep Adapt isbits guard" begin
        sw_ok = _TestIsbitsSweep(1.0f0)
        @test Adapt.adapt(nothing, sw_ok) === sw_ok
        sw_bad = _TestNonIsbitsSweep(Float32[1.0f0])
        @test_throws ArgumentError Adapt.adapt(nothing, sw_bad)
    end

    @testset "_nogw_k_start edge cases" begin
        nz = 10
        for FT in (Float32, Float64)
            @test CA._nogw_k_start(FT(NaN), nz) == nz + 1
            @test CA._nogw_k_start(FT(Inf), nz) == nz + 1
            @test CA._nogw_k_start(FT(-Inf), nz) == 1
            @test CA._nogw_k_start(FT(0), nz) == 1
            @test CA._nogw_k_start(FT(-3.5), nz) == 1
            @test CA._nogw_k_start(FT(1), nz) == 1
            @test CA._nogw_k_start(FT(3.2), nz) == 4
            @test CA._nogw_k_start(FT(10), nz) == 10
            @test CA._nogw_k_start(FT(10.1), nz) == nz + 1
        end
        @test CA._nogw_k_start(0, nz) == 1
        @test CA._nogw_k_start(-5, nz) == 1
        @test CA._nogw_k_start(1, nz) == 1
        @test CA._nogw_k_start(4, nz) == 4
        @test CA._nogw_k_start(11, nz) == 11
    end

    @testset "Beres inactive early exit with stale scratch" begin
        FT = Float32
        nz = 5
        z_faces = FT[0, 1000, 2000, 3000, 4000, 5000]
        domain = ClimaCore.Domains.IntervalDomain(
            ClimaCore.Geometry.ZPoint(z_faces[1]),
            ClimaCore.Geometry.ZPoint(z_faces[end]);
            boundary_names = (:bottom, :top),
        )
        mesh = ClimaCore.Meshes.IntervalMesh(
            domain,
            ClimaCore.Geometry.ZPoint.(z_faces),
        )
        fspace = Spaces.FaceFiniteDifferenceSpace(
            ClimaComms.CPUSingleThreaded(),
            mesh,
        )
        cspace = Spaces.CenterFiniteDifferenceSpace(fspace)

        u_waveforcing = fill!(Fields.Field(FT, cspace), FT(999))
        ᶜu = fill!(Fields.Field(FT, cspace), FT(10))
        ᶜω_r = fill!(Fields.Field(FT, cspace), FT(1e-3))
        # Stale non-zero / NaN scratch must not leak into inactive output.
        ᶜfac_beres = fill!(Fields.Field(FT, cspace), FT(NaN))

        lvl(val) = fill!(Fields.level(Fields.Field(FT, cspace), 1), FT(val))
        src_fields = (;
            u_heat = Fields.field_values(lvl(5)),
            u_source = Fields.field_values(lvl(10)),
            beres_active = Fields.field_values(lvl(0)),
            Q0 = Fields.field_values(lvl(1e-3)),
            h_heat = Fields.field_values(lvl(5000)),
            N_source = Fields.field_values(lvl(0.01)),
            source_level = Fields.field_values(lvl(2)),
            ρ_source = Fields.field_values(lvl(0)),
            a_cover = Fields.field_values(lvl(0.1)),
        )
        beres_p = BeresSourceParams{FT}(;
            Q0_threshold = FT(1e-4),
            beres_scale_factor = FT(1),
            σ_x = FT(4000),
            ν_min = FT(2π / (120 * 60)),
            ν_max = FT(2π / (10 * 60)),
            n_ν = 9,
        )
        c_grid = CA.UniformPhaseSpeeds{11, FT}(FT(50), FT(10))

        CA.waveforcing_column_accumulate!(
            u_waveforcing,
            ᶜu,
            ᶜω_r,
            ᶜfac_beres,
            src_fields,
            c_grid,
            beres_p,
            FT(1e-4),
            1,
            nz,
            Val(11),
        )
        @test all(iszero, parent(u_waveforcing))

        # Guard against single-level columns (`level_end < 2`).
        @test_throws ArgumentError CA.waveforcing_column_accumulate!(
            u_waveforcing,
            ᶜu,
            ᶜω_r,
            ᶜfac_beres,
            src_fields,
            c_grid,
            beres_p,
            FT(1e-4),
            1,
            1,
            Val(11),
        )
    end

    @testset "_beres_spectrum_single_h matches panel-by-panel Boole" begin
        for FT in (Float32, Float64)
            N_source = FT(0.012)
            N2 = N_source^2
            h = FT(6000)
            σ_x = FT(4000)
            σ_x_sq = σ_x^2
            Q0 = FT(1e-3)
            Q0_half_σx2 = Q0^2 * σ_x_sq / FT(2)
            inv_sqrt2pi = FT(1) / sqrt(FT(2) * FT(π))
            ν_min = FT(2π / (120 * 60))
            ν_max = FT(2π / (10 * 60))

            for n_ν in (5, 9, 13)
                dν = (ν_max - ν_min) / FT(n_ν - 1)
                w_end = FT(7) * FT(2) * dν / FT(45)
                w_odd = FT(32) * FT(2) * dν / FT(45)
                w_mid = FT(12) * FT(2) * dν / FT(45)

                # Includes u_heat / c_n > 1 (with mid-loop break) and < 0.
                cases = (
                    (FT(20), FT(0)),
                    (FT(20), FT(10)),
                    (FT(10), FT(20)),
                    (FT(4), FT(25)),
                    (FT(-12), FT(8)),
                    (FT(10), FT(10.0005)),
                )
                for (c_n, u_heat) in cases
                    got = CA._beres_spectrum_single_h(
                        c_n,
                        h,
                        u_heat,
                        N2,
                        N_source,
                        Q0_half_σx2,
                        σ_x_sq,
                        inv_sqrt2pi,
                        ν_min,
                        dν,
                        n_ν,
                        w_end,
                        w_odd,
                        w_mid,
                    )
                    ref = _ref_beres_spectrum_single_h(
                        c_n,
                        h,
                        u_heat,
                        N2,
                        N_source,
                        Q0_half_σx2,
                        σ_x_sq,
                        inv_sqrt2pi,
                        ν_min,
                        dν,
                        n_ν,
                        w_end,
                        w_odd,
                        w_mid,
                    )
                    @test got == ref
                end
            end
        end
    end

    @testset "_ad99_spectrum_bin narrow-Gaussian cn guards" begin
        for FT in (Float32, Float64)
            Bw = FT(0.4)
            Bn = FT(0)
            cw = FT(35)
            c0 = FT(0)
            flag = FT(1)
            u_src = FT(5)

            # Finite cn with Bn == 0 skips narrow Gaussian.
            expected_10 =
                sign(FT(10) - u_src) *
                (Bw * exp(-log(2.0f0) * (FT(10) / cw)^2))
            @test CA._ad99_spectrum_bin(
                FT(10),
                u_src,
                Bw,
                Bn,
                cw,
                FT(5),
                c0,
                flag,
            ) === expected_10

            # cn == 0 with c_rel == 0 evaluates 0/0 = NaN.
            @test isnan(
                CA._ad99_spectrum_bin(
                    FT(0),
                    u_src,
                    Bw,
                    Bn,
                    cw,
                    FT(0),
                    c0,
                    flag,
                ),
            )

            # cn == 0 with c_rel != 0 evaluates exp(-Inf) == 0.
            @test CA._ad99_spectrum_bin(
                FT(10),
                u_src,
                Bw,
                Bn,
                cw,
                FT(0),
                c0,
                flag,
            ) === expected_10

            # cn == Inf with finite c_rel evaluates exp(0) == 1, Bn * 1 == 0.
            @test CA._ad99_spectrum_bin(
                FT(10),
                u_src,
                Bw,
                Bn,
                cw,
                FT(Inf),
                c0,
                flag,
            ) === expected_10
        end
    end
end

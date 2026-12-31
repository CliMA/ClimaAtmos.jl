#=
julia --project=.buildkite
using Revise; include("test/prognostic_equations/column_physics_step_diffusion_tests.jl")
=#
include("column_physics_step_helpers.jl")

@testset "Column Physics Step: Diffusion and Updrafts" begin
    @testset "Centered mass-flux updraft scalar fallback" begin
        # Centered mass-flux updraft scalar solve (`_edmfx_upwind_mode(Val(:none))`)
        # falls back to the first-order upwind row on strongly accelerating cells
        # where the centered diagonal drops below 0.1 * d_u, preserving row sums
        # and uniform scalars `χ¹ = χ⁰ = c`.
        for FT in (Float32, Float64)
            nz = 10
            Δz = FT(20)
            Δt = FT(60)
            c_val = FT(3.5)
            V1 = FT[0, 1.0, 2.0, 2.5, 2.5, 2.0, 1.5, 1.0, 0.5, 0.2, 0]
            ρ_col = fill(FT(1.0), nz)
            ρa1 = fill(FT(0.1), nz)
            F1 = ρa1[1] .* V1
            ε_tot = fill(FT(1e-3), nz)
            upw_none = CA._edmfx_upwind_mode(Val(:none))

            # Verify at least one cell hits the centered diagonal floor.
            n_fallback = count(1:nz) do k
                F_bot = k > 1 ? F1[k] : zero(FT)
                F_top = k < nz ? F1[k + 1] : zero(FT)
                m1 = Δz * ρa1[k]
                d_u =
                    m1 + Δt * (max(zero(FT), F_bot) + max(zero(FT), -F_top) + m1 * ε_tot[k])
                d_c = m1 + Δt * (FT(0.5) * (F_bot - F_top) + m1 * ε_tot[k])
                d_c < FT(0.1) * d_u
            end
            @test n_fallback >= 1

            dev = ClimaComms.device(ClimaComms.SingletonCommsContext())
            dom_u = Domains.IntervalDomain(
                Geometry.ZPoint(zero(FT)),
                Geometry.ZPoint(Δz * nz);
                boundary_names = (:bottom, :top),
            )
            cspace_u = Spaces.CenterFiniteDifferenceSpace(
                Topologies.IntervalTopology(dev, Meshes.IntervalMesh(dom_u; nelems = nz)),
            )
            fspace_u = Spaces.FaceFiniteDifferenceSpace(cspace_u)
            ᶠF1_f = Fields.zeros(FT, fspace_u)
            ᶠV1_f = Fields.zeros(FT, fspace_u)
            ᶠG1_f = Fields.zeros(FT, fspace_u)
            copyto!(parent(ᶠF1_f), F1)
            copyto!(parent(ᶠV1_f), V1)
            ᶜε_f = fill(FT(1e-3), cspace_u)
            ᶜρ_f = fill(FT(1.0), cspace_u)
            ᶜρa1_f = fill(FT(0.1), cspace_u)
            ᶜJ_f = Fields.local_geometry_field(cspace_u).J
            ᶜχ1_in_f = fill(c_val, cspace_u)
            ᶜχ0_in_f = fill(c_val, cspace_u)
            ᶜr_rel_f = Fields.zeros(FT, cspace_u)
            ᶜq_eq_f = Fields.zeros(FT, cspace_u)
            ᶜx1_out_f = Fields.zeros(FT, cspace_u)
            ᶜx1_rel_f = Fields.zeros(FT, cspace_u)

            for apply_diff in (false, true)
                G1 =
                    apply_diff ? vcat(zero(FT), fill(FT(0.01), nz - 1), zero(FT)) :
                    zeros(FT, nz + 1)
                copyto!(parent(ᶠG1_f), G1)
                for k in 1:nz
                    F_bot = k > 1 ? F1[k] : zero(FT)
                    F_top = k < nz ? F1[k + 1] : zero(FT)
                    V_bot = k > 1 ? V1[k] : zero(FT)
                    V_top = k < nz ? V1[k + 1] : zero(FT)
                    g1_bot = apply_diff && k > 1 ? G1[k] : zero(FT)
                    g1_top = apply_diff && k < nz ? G1[k + 1] : zero(FT)
                    l_k, d_k, u_k, row_sum = CA._edmf_updraft_row_scalars(
                        F_bot, F_top, V_bot, V_top, g1_bot, g1_top, ε_tot[k],
                        Δz, inv(Δz), ρ_col[k], ρa1[k], ρa1[k],
                        zero(FT), zero(FT), zero(FT), Δt, upw_none,
                    )
                    m1 = Δz * ρa1[k]
                    @test l_k + d_k + u_k ≈ m1 * (one(FT) + Δt * ε_tot[k]) rtol =
                        16 * eps(FT)
                    @test row_sum ≈ m1 * (one(FT) + Δt * ε_tot[k]) rtol =
                        16 * eps(FT)
                end
                mat_u = CA._EDMFUpdraftMatrixF2C{false, typeof(upw_none), FT}(
                    Δt, zero(FT), zero(FT), apply_diff, false,
                )
                rhs_u = CA._EDMFUpdraftRHSF2C{false, false, false, FT}(
                    Δt, zero(FT), zero(FT), zero(FT), one(FT), zero(FT), false,
                )
                mat_ur = CA._EDMFUpdraftMatrixF2C{true, typeof(upw_none), FT}(
                    Δt, zero(FT), zero(FT), apply_diff, false,
                )
                rhs_ur = CA._EDMFUpdraftRHSF2C{false, false, true, FT}(
                    Δt, zero(FT), zero(FT), zero(FT), one(FT), zero(FT), false,
                )
                DataLayouts.foreach_column(
                    ᶜx1_out_f, ᶜx1_rel_f, ᶠF1_f, ᶠV1_f, ᶠG1_f,
                    ᶜε_f, ᶜρ_f, ᶜρa1_f, ᶜJ_f, ᶜχ1_in_f, ᶜχ0_in_f, ᶜr_rel_f, ᶜq_eq_f,
                ) do x1_c,
                xr_c,
                F1_c,
                V1_c,
                G1_c,
                ε_c,
                ρ_c,
                ρa1_c,
                J_c,
                χ1_c,
                χ0_c,
                rr_c,
                qe_c
                    As_u = @. mat_u(F1_c, V1_c, G1_c, ε_c, ρ_c, ρa1_c, ρa1_c, J_c)
                    A_u = As_u.A
                    s_u = As_u.s
                    r_u = @. rhs_u(F1_c, ε_c, ρ_c, ρa1_c, ρa1_c, J_c, χ1_c, χ0_c)
                    x1_c .= CA._solve_edmf_updraft_column(A_u, s_u, r_u)
                    As_ur = @. mat_ur(F1_c, V1_c, G1_c, ε_c, ρ_c, ρa1_c, ρa1_c, J_c, rr_c)
                    A_ur = As_ur.A
                    s_ur = As_ur.s
                    r_ur =
                        @. rhs_ur(F1_c, ε_c, ρ_c, ρa1_c, ρa1_c, J_c, χ1_c, χ0_c, rr_c, qe_c)
                    xr_c .= CA._solve_edmf_updraft_column(A_ur, s_ur, r_ur)
                end
                @test Array(parent(ᶜx1_out_f)) ≈ fill(c_val, nz) rtol =
                    (FT == Float64 ? 1e-12 : 1.0f-4)
                @test Array(parent(ᶜx1_rel_f)) ≈ fill(c_val, nz) rtol =
                    (FT == Float64 ? 1e-12 : 1.0f-4)
            end
        end
    end

    @testset "Updraft filter draft-free classification across float types" begin
        # A draft mass below `negligible_updraft_ρa` is draft-free in every
        # float type: the filter resets its scalars to the grid mean and zeroes
        # `u₃` on the faces between such cells. A draft mass above it keeps its
        # scalars.
        for FT in (Float32, Float64)
            tc = CA.PrognosticEDMFX{1, true}(FT(0.05))
            edmfx = CA.EDMFXModel(;
                entr_model = CA.InvZEntrainment(),
                detr_model = CA.BuoyancyVelocityDetrainment(),
                scale_blending_method = CA.SmoothMinimumBlending(),
            )
            (; Y, p) = _build_sim(FT; turbconv_model = tc, edmfx_model = edmfx)
            z = Fields.coordinate_field(Y.c).z
            zf = Fields.coordinate_field(Y.f).z
            # Cells of 300 m: a draft below 900 m, a trace draft mass in the
            # four cells up to 2100 m, and a thin draft above.
            @. Y.c.ρq_tot = Y.c.ρ * FT(0.01)
            @. Y.c.sgsʲs.:(1).ρa = ifelse(
                (z > FT(900)) & (z < FT(2100)),
                FT(1e-27),
                Y.c.ρ * ifelse(z < FT(900), FT(0.05), FT(1e-11)),
            )
            @. Y.c.sgsʲs.:(1).q_tot = FT(0.012)
            @. Y.c.sgsʲs.:(1).mse = FT(3.1e5)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(100))
            CA.set_precomputed_quantities!(Y, p, FT(0))
            mse_gm = Array(parent(p.precomputed.ᶜh_tot .- p.precomputed.ᶜK))
            CA.enforce_edmf_updraft_constraints!(Y, p, FT(0), tc)

            trace_c = Array(parent(@. (z > FT(900)) & (z < FT(2100))))
            trace_f = Array(parent(@. (zf > FT(1000)) & (zf < FT(2000))))
            edge_f = Array(parent(@. (zf > FT(800)) & (zf < FT(2200)))) .& .!trace_f
            mse = Array(parent(Y.c.sgsʲs.:(1).mse))
            q_tot = Array(parent(Y.c.sgsʲs.:(1).q_tot))
            u₃ = Array(parent(Y.f.sgsʲs.:(1).u₃.components.data.:1))
            @test mse[trace_c] == mse_gm[trace_c]
            @test all(==(FT(3.1e5)), mse[.!trace_c])
            @test all(≈(FT(0.01)), q_tot[trace_c])
            @test all(==(FT(0.012)), q_tot[.!trace_c])
            @test all(iszero, u₃[trace_f])
            @test all(==(FT(100)), u₃[edge_f])
        end
    end

    @testset "Zalesak ratio" begin
        for FT in (Float32, Float64)
            @test CA.zalesak_ratio(FT(0), FT(3)) === FT(1)
            @test CA.zalesak_ratio(FT(-1), FT(0)) === FT(1)
            @test CA.zalesak_ratio(FT(2), FT(3)) === FT(1)
            @test CA.zalesak_ratio(FT(4), FT(1)) === FT(1) / FT(4)
            @test CA.zalesak_ratio(FT(4), FT(0)) === FT(0)
        end
    end

    @testset "Face conductance, area ratio, metric upwind3 (flat/stretched/terrain)" begin
        FT = Float64
        (; Y) = _build_sim(FT; z_elem = 5, z_max = FT(1000))
        ᶠlg = Fields.local_geometry_field(Y.f)
        G_host = vec(Array(parent(@. CA.vertical_face_conductance(ᶠlg, FT(1.0)))))
        A_host = vec(Array(parent(@. _surface_area(ᶠlg))))
        G = G_host[2]
        @test G > 0
        for f in 2:5
            @test G_host[f] ≈ G rtol = 1e-14
        end
        @test A_host[1] ≈ FT(1.0) rtol = 1e-14

        # Metric-aware 3rd-order finite-volume reconstruction exact on quadratics over
        # non-uniform stretched vertical faces via `Operators.Upwind3rdOrderFaceIncrementC2F`.
        nz_s = 10
        g_str = Grids.FiniteDifferenceGrid(
            Topologies.IntervalTopology(
                ClimaComms.SingletonCommsContext(),
                Meshes.IntervalMesh(
                    Domains.IntervalDomain(
                        Geometry.ZPoint(FT(0)),
                        Geometry.ZPoint(FT(3000));
                        boundary_names = (:bottom, :top),
                    ),
                    Meshes.GeneralizedExponentialStretching(FT(50), FT(500));
                    nelems = nz_s,
                ),
            ),
        )
        cspace_str = Spaces.CenterFiniteDifferenceSpace(g_str)
        fspace_str = Spaces.FaceFiniteDifferenceSpace(g_str)
        ᶜJ_str = Fields.local_geometry_field(cspace_str).J
        ᶠz_str = vec(Array(parent(Fields.coordinate_field(fspace_str).z)))
        p_quad(z) = FT(1.5) + FT(2.0) * (z / FT(1000)) - FT(0.7) * (z / FT(1000))^2
        P_quad(z) =
            FT(1.5) * z + FT(1.0) * z^2 / FT(1000) - FT(0.7) / 3 * z^3 / FT(1000)^2
        χ_cell = [
            (P_quad(ᶠz_str[k + 1]) - P_quad(ᶠz_str[k])) / (ᶠz_str[k + 1] - ᶠz_str[k])
            for k in 1:nz_s
        ]
        ᶜχ_str = similar(ᶜJ_str)
        copyto!(parent(ᶜχ_str), reshape(χ_cell, size(parent(ᶜχ_str))))
        ᶠupw3 = Operators.Upwind3rdOrderFaceIncrementC2F()
        ᶠF_pos = fill(FT(1), fspace_str)
        ᶠF_neg = fill(FT(-1), fspace_str)
        Δ_pos = vec(Array(parent(@. ᶠupw3(ᶠF_pos, ᶜχ_str, ᶜJ_str))))
        Δ_neg = vec(Array(parent(@. ᶠupw3(ᶠF_neg, ᶜχ_str, ᶜJ_str))))
        for f in 3:nz_s
            @test χ_cell[f - 1] + Δ_pos[f] ≈ p_quad(ᶠz_str[f]) rtol = 1e-12
        end
        for f in 2:(nz_s - 1)
            @test χ_cell[f] + Δ_neg[f] ≈ p_quad(ᶠz_str[f]) rtol = 1e-12
        end
        # Next to a boundary, the reconstruction against the missing cell is
        # the thickness-weighted linear interpolation; the increment over the
        # upwind cell vanishes for a constant.
        h_str = diff(ᶠz_str)
        @test χ_cell[1] + Δ_pos[2] ≈
              (h_str[2] * χ_cell[1] + h_str[1] * χ_cell[2]) / (h_str[1] + h_str[2]) rtol =
            1e-12
        @test χ_cell[nz_s] + Δ_neg[nz_s] ≈
              (h_str[nz_s] * χ_cell[nz_s - 1] + h_str[nz_s - 1] * χ_cell[nz_s]) /
              (h_str[nz_s - 1] + h_str[nz_s]) rtol = 1e-12
        ᶜχ_const = fill(FT(3.7), cspace_str)
        @test all(iszero, Array(parent(@. ᶠupw3(ᶠF_pos, ᶜχ_const, ᶜJ_str))))
        @test all(iszero, Array(parent(@. ᶠupw3(ᶠF_neg, ᶜχ_const, ᶜJ_str))))

        # Non-unit horizontal area and terrain-sloped g³³ on 3D CosineTopography BoxGrid
        ctx = ClimaComms.SingletonCommsContext()
        topo = CA.CosineTopography{3, FT}(; h_max = FT(400), λ = FT(50e3))
        g_topo = CA.BoxGrid(
            FT;
            context = ctx,
            x_elem = 2,
            y_elem = 2,
            z_elem = 6,
            z_max = FT(3000),
            x_max = FT(50e3),
            y_max = FT(50e3),
            nh_poly = 2,
            topography = topo,
        )
        fspace_topo = Spaces.FaceExtrudedFiniteDifferenceSpace(g_topo)
        ᶠlg_topo = Fields.local_geometry_field(fspace_topo)
        A_topo = Array(parent(@. _surface_area(ᶠlg_topo)))
        G_topo = Array(parent(@. CA.vertical_face_conductance(ᶠlg_topo, FT(1.0))))
        flat_fac = Array(parent(@. _surface_area(ᶠlg_topo)^2 / ᶠlg_topo.J))
        @test minimum(A_topo) > FT(1e6)  # J_h >> 1 on 50km horizontal elements
        @test maximum(G_topo ./ flat_fac) > FT(1.001)  # |∇h|² increases g³³ on slopes
    end

    @testset "Grid-mean vertical diffusion: conservation, equilibrium, Robin/Neumann" begin
        FT = Float64
        params_ref = CA.ClimaAtmosParameters(FT)
        vdp = CAP.vert_diff_params(params_ref)
        vd = CA.VerticalDiffusion{FT}(;
            disable_momentum_vertical_diffusion = false,
            C_E = vdp.C_E,
        )
        # Standalone surface (MoninObukhov)
        mo = CA.SurfaceConditions.MoninObukhov(; z0m = FT(1e-3), z0b = FT(1e-3))
        sfc_sa = CA.AtmosSurface(;
            flux_scheme = mo,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT(300))),
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 12,
            z_max = FT(3000),
            vertical_diffusion = vd,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_sa,
            disable_surface_flux_tendency = false,
            dt = FT(60),
        )
        Y0 = deepcopy(Y)
        ᶜJ = Fields.local_geometry_field(Y.c).J
        ᶠlg = Fields.local_geometry_field(Y.f)
        sfc_factor = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg))))[1]
        tps = CAP.thermodynamics_params(p.params)

        # 1. Closed column conservation (dry air cell-wise, water & energy column-wise)
        copyto!(Y, Y0)
        z = Fields.coordinate_field(Y.c).z
        @. Y.c.uₕ = CA.C12(FT(10), FT(-5))
        @. Y.c.ρq_tot = Y.c.ρ * (FT(0.005) + FT(0.008) * exp(-z / FT(1000)))
        @. Y.c.ρq_lcl = Y.c.ρ * FT(0.0005) * exp(-((z - FT(1200)) / FT(400))^2)
        @. Y.c.ρq_icl = Y.c.ρ * FT(0.0002) * exp(-((z - FT(2200)) / FT(400))^2)
        @. Y.c.ρq_rai = Y.c.ρ * FT(1e-4)
        @. Y.c.ρq_sno = Y.c.ρ * FT(5e-5)

        CA.set_precomputed_quantities!(Y, p, FT(0))
        # Zero surface fluxes for closed-column budget check
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_uₕ =
            CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))

        ρ_d_before = Array(parent(Y.c.ρ .- Y.c.ρq_tot))
        qt_int_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        ql_int_before = _col_sum(Y.c.ρq_lcl, ᶜJ)
        qi_int_before = _col_sum(Y.c.ρq_icl, ᶜJ)
        qr_before = Array(parent(Y.c.ρq_rai))
        qs_before = Array(parent(Y.c.ρq_sno))
        e_int_before = _col_sum(Y.c.ρe_tot, ᶜJ)

        Δt = FT(300)
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), Δt)

        ρ_d_after = Array(parent(Y.c.ρ .- Y.c.ρq_tot))
        @test maximum(abs.(ρ_d_after .- ρ_d_before)) < 100 * eps(FT)
        @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - qt_int_before) <
              100 * eps(FT) * abs(qt_int_before)
        @test abs(_col_sum(Y.c.ρq_lcl, ᶜJ) - ql_int_before) <
              100 * eps(FT) * abs(ql_int_before)
        @test abs(_col_sum(Y.c.ρq_icl, ᶜJ) - qi_int_before) <
              100 * eps(FT) * abs(qi_int_before)
        @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_int_before) <
              100 * eps(FT) * abs(e_int_before)
        # Precipitation species do not diffuse under VerticalDiffusion
        @test Array(parent(Y.c.ρq_rai)) == qr_before
        @test Array(parent(Y.c.ρq_sno)) == qs_before

        # 2. Adiabatic equilibrium (c_p ∇T + ∇Φ = 0, ∇q = 0) fixed point
        copyto!(Y, Y0)
        q0 = FT(0.008)
        cp0 = TD.cp_m(tps, q0, FT(0), FT(0))
        T_sfc = FT(300)
        @. Y.c.uₕ = CA.C12(FT(8), FT(0))
        @. Y.c.ρq_tot = Y.c.ρ * q0
        @. Y.c.ρq_lcl = FT(0)
        @. Y.c.ρq_icl = FT(0)
        @. Y.c.ρq_rai = FT(0)
        @. Y.c.ρq_sno = FT(0)
        ᶜT_eq = @. T_sfc - p.core.ᶜΦ / cp0
        ᶜK = @. 0.5 * (64)
        @. Y.c.ρe_tot = Y.c.ρ * TD.total_energy(tps, ᶜK, p.core.ᶜΦ, ᶜT_eq, q0)
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_uₕ =
            CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))
        e_eq_before = Array(parent(Y.c.ρe_tot))
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), FT(120))
        @test maximum(abs.(Array(parent(Y.c.ρe_tot)) .- e_eq_before)) <
              1e-8 * maximum(abs, e_eq_before)

        # 2b. Saturated EquilibriumMicrophysics0M() fixed point well-mixed in (mse, q_tot)
        sim_0m = _build_sim(
            FT;
            z_elem = 10,
            z_max = FT(3000),
            vertical_diffusion = CA.DecayWithHeightDiffusion{FT}(;
                disable_momentum_vertical_diffusion = false,
                H = FT(2000),
                D₀ = FT(50),
            ),
            microphysics_model = CA.EquilibriumMicrophysics0M(),
            disable_surface_flux_tendency = true,
        )
        Y_0m, p_0m = sim_0m.Y, sim_0m.p
        tps_0m = CAP.thermodynamics_params(p_0m.params)
        q_sat_mix = FT(0.02)
        mse_mix =
            TD.enthalpy(tps_0m, FT(280), q_sat_mix, FT(0.01), FT(0)) + FT(1.5e4)
        @. Y_0m.c.uₕ = CA.C12(FT(0), FT(0))
        @. Y_0m.f.u₃ = CA.C3(FT(0))
        ᶜp_0m = p_0m.precomputed.ᶜp
        ᶜΦ_0m = p_0m.core.ᶜΦ
        sa_eq_0m = @. TD.saturation_adjustment(
            tps_0m, TD.ph(), ᶜp_0m, mse_mix - ᶜΦ_0m, q_sat_mix,
        )
        @. Y_0m.c.ρ = TD.air_density(
            tps_0m, sa_eq_0m.T, ᶜp_0m, q_sat_mix, sa_eq_0m.q_liq, sa_eq_0m.q_ice,
        )
        @. Y_0m.c.ρq_tot = Y_0m.c.ρ * q_sat_mix
        @. Y_0m.c.ρe_tot =
            Y_0m.c.ρ * (
                TD.internal_energy(
                    tps_0m, sa_eq_0m.T, q_sat_mix, sa_eq_0m.q_liq, sa_eq_0m.q_ice,
                ) + ᶜΦ_0m
            )
        CA.set_precomputed_quantities!(Y_0m, p_0m, FT(0))
        @test minimum(Array(parent(p_0m.precomputed.ᶜq_liq .+ p_0m.precomputed.ᶜq_ice))) >
              FT(1e-4)
        T_0m_before = Array(parent(p_0m.precomputed.ᶜT))
        CA.step_vertical_diffusion_and_surface!(Y_0m, p_0m, FT(0), FT(300))
        CA.set_precomputed_quantities!(Y_0m, p_0m, FT(0))
        @test maximum(abs.(Array(parent(p_0m.precomputed.ᶜT)) .- T_0m_before)) < FT(0.05)

        # 2c. Saturated EquilibriumMicrophysics0M() layer at diffusion numbers
        # `K Δt / Δz²` of about 3 and 100. Repeated steps at the larger one
        # converge to the discrete state well mixed in `(mse, q_tot)`. That
        # state is a fixed point at both diffusion numbers, and a ±0.5 K
        # two-grid-interval temperature perturbation of it decays.
        ᶜJ_0m = Fields.local_geometry_field(Y_0m.c).J
        stiff_cache(D₀) = _with_cache(
            p_0m;
            atmos = CA.AtmosModel(
                p_0m.atmos;
                vertical_diffusion = CA.DecayWithHeightDiffusion{FT}(;
                    disable_momentum_vertical_diffusion = false,
                    H = FT(1e6),
                    D₀,
                ),
            ),
        )
        p_0m_mix = stiff_cache(FT(3e4))
        CA.set_precomputed_quantities!(Y_0m, p_0m_mix, FT(0))
        for _ in 1:60
            CA.step_vertical_diffusion_and_surface!(Y_0m, p_0m_mix, FT(0), FT(300))
            CA.set_precomputed_quantities!(Y_0m, p_0m_mix, FT(0))
        end
        Y_0m_fp = deepcopy(Y_0m)
        T_0m_fp = Array(parent(p_0m_mix.precomputed.ᶜT))
        @test all(isfinite, T_0m_fp)
        @test minimum(
            Array(parent(p_0m_mix.precomputed.ᶜq_liq .+ p_0m_mix.precomputed.ᶜq_ice)),
        ) > FT(1e-4)
        cv_d_0m = TD.Parameters.cv_d(tps_0m)
        T_deviation(p_cache) =
            maximum(abs.(Array(parent(p_cache.precomputed.ᶜT)) .- T_0m_fp))
        for D₀ in (FT(1e3), FT(3e4)), δT in (FT(0), FT(0.5))
            p_0m_stiff = stiff_cache(D₀)
            copyto!(Y_0m, Y_0m_fp)
            ρe_0m = parent(Y_0m.c.ρe_tot)
            ρ_0m = parent(Y_0m.c.ρ)
            for k in axes(ρe_0m, 1)
                ρe_0m[k, :] .+=
                    ρ_0m[k, :] .* cv_d_0m .* δT .* (isodd(k) ? 1 : -1)
            end
            CA.set_precomputed_quantities!(Y_0m, p_0m_stiff, FT(0))
            e_0m_before = _col_sum(Y_0m.c.ρe_tot, ᶜJ_0m)
            ΔT_initial = T_deviation(p_0m_stiff)
            ΔT_max = ΔT_initial
            for _ in 1:20
                CA.step_vertical_diffusion_and_surface!(
                    Y_0m, p_0m_stiff, FT(0), FT(300),
                )
                CA.set_precomputed_quantities!(Y_0m, p_0m_stiff, FT(0))
                ΔT_max = max(ΔT_max, T_deviation(p_0m_stiff))
            end
            if iszero(δT)
                @test ΔT_max < FT(1e-8)
            else
                @test ΔT_max <= ΔT_initial * (1 + FT(1e-8))
                @test T_deviation(p_0m_stiff) < FT(0.02)
            end
            @test abs(_col_sum(Y_0m.c.ρe_tot, ᶜJ_0m) - e_0m_before) <
                  100 * eps(FT) * abs(e_0m_before)
        end

        # 3. Standalone implicit Robin drag over large Δt: uₕ stays bounded,
        # does not reverse sign, realized flux written back, and momentum budget holds.
        copyto!(Y, Y0)
        @. Y.c.uₕ = CA.C12(FT(10), FT(0))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        u_vec_before = Array(parent(Y.c.uₕ.components.data.:1))
        m_robin_before = Array(parent(Y.c.ρ .* ᶜJ))
        u1_before = vec(u_vec_before)[1]
        τ_old = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_uₕ.components.data.:1)),
        )[1]
        @test τ_old < 0  # downward momentum flux (drag)
        Δt_robin = FT(3600)
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), Δt_robin)
        u_vec_after = Array(parent(Y.c.uₕ.components.data.:1))
        u1_after = vec(u_vec_after)[1]
        τ_new = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_uₕ.components.data.:1)),
        )[1]
        @test 0 <= u1_after < u1_before
        @test τ_new < 0 && abs(τ_new) < abs(τ_old)
        Δmom_col = sum((u_vec_after .- u_vec_before) .* m_robin_before)
        @test Δmom_col ≈ Δt_robin * sfc_factor * τ_new rtol = 1e-12

        # 3b. Stiff condensate diffusion (K Δt / Δz² ≈ 1000): bounded physical T
        p_stiff = _with_cache(
            p;
            atmos = CA.AtmosModel(
                p.atmos;
                vertical_diffusion = CA.DecayWithHeightDiffusion{FT}(;
                    disable_momentum_vertical_diffusion = false,
                    H = FT(1e6),
                    D₀ = FT(1e5),
                ),
            ),
        )
        copyto!(Y, Y0)
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.015)
        @. Y.c.ρq_lcl = Y.c.ρ * FT(3e-3) * exp(-((z - FT(1500)) / FT(400))^2)
        @. Y.c.ρq_icl = Y.c.ρ * FT(1e-3) * exp(-((z - FT(2200)) / FT(400))^2)
        CA.set_precomputed_quantities!(Y, p_stiff, FT(0))
        @. p_stiff.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p_stiff.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p_stiff.precomputed.sfc_conditions.ρ_flux_uₕ =
            CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))
        T_stiff_before = Array(parent(p_stiff.precomputed.ᶜT))
        e_stiff_before = _col_sum(Y.c.ρe_tot, ᶜJ)
        ql_stiff_before = _col_sum(Y.c.ρq_lcl, ᶜJ)
        CA.step_vertical_diffusion_and_surface!(Y, p_stiff, FT(0), FT(625))
        CA.set_precomputed_quantities!(Y, p_stiff, FT(0))
        T_stiff_after = Array(parent(p_stiff.precomputed.ᶜT))
        @test minimum(T_stiff_after) > FT(200) && maximum(T_stiff_after) < FT(350)
        @test maximum(abs.(T_stiff_after .- T_stiff_before)) < FT(10)
        @test abs(_col_sum(Y.c.ρq_lcl, ᶜJ) - ql_stiff_before) <
              100 * eps(FT) * ql_stiff_before
        @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_stiff_before) <
              100 * eps(FT) * abs(e_stiff_before)

        # 4. Zero heap allocations (CPU)
        if _is_cpu(Y.c)
            @test _alloc_check(
                CA.step_vertical_diffusion_and_surface!,
                Y,
                p,
                FT(0),
                FT(60),
            ) == 0
        end

        # 5. DecayWithHeightDiffusion & vertical SmagorinskyLilly conservation + zero alloc
        p_dwh = _with_cache(
            p;
            atmos = CA.AtmosModel(
                p.atmos;
                vertical_diffusion = CA.DecayWithHeightDiffusion{FT}(;
                    disable_momentum_vertical_diffusion = false,
                    H = FT(1200),
                    D₀ = FT(5),
                ),
            ),
        )
        copyto!(Y, Y0)
        @. Y.c.ρq_tot = Y.c.ρ * (FT(0.004) + FT(0.006) * exp(-z / FT(1000)))
        CA.set_precomputed_quantities!(Y, p_dwh, FT(0))
        @. p_dwh.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p_dwh.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p_dwh.precomputed.sfc_conditions.ρ_flux_uₕ =
            CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))
        qt_dwh_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        e_dwh_before = _col_sum(Y.c.ρe_tot, ᶜJ)
        CA.step_vertical_diffusion_and_surface!(Y, p_dwh, FT(0), FT(120))
        @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - qt_dwh_before) < 100 * eps(FT) * qt_dwh_before
        @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_dwh_before) <
              100 * eps(FT) * abs(e_dwh_before)

        sim_smag = _build_sim(
            FT;
            z_elem = 8,
            z_max = FT(2400),
            smagorinsky_lilly = CA.SmagorinskyLilly(; axes = :UV_W),
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            disable_surface_flux_tendency = true,
        )
        Y_smag = sim_smag.Y
        p_smag = sim_smag.p
        ᶜJ_smag = Fields.local_geometry_field(Y_smag.c).J
        z_smag = Fields.coordinate_field(Y_smag.c).z
        zf_smag = Fields.coordinate_field(Y_smag.f).z
        @. Y_smag.c.uₕ = CA.C12(FT(100) * (z_smag / FT(2400)), FT(0))
        @. Y_smag.f.u₃ = CA.C3(FT(30) * sin(FT(π) * zf_smag / FT(2400)) * FT(300))
        @. Y_smag.c.ρq_tot = Y_smag.c.ρ * (FT(0.005) + FT(0.005) * exp(-z_smag / FT(1000)))
        @. Y_smag.c.ρq_rai = Y_smag.c.ρ * FT(1e-4) * exp(-((z_smag - FT(1200)) / FT(400))^2)
        CA.set_precomputed_quantities!(Y_smag, p_smag, FT(0))
        qt_smag_before = _col_sum(Y_smag.c.ρq_tot, ᶜJ_smag)
        qr_smag_before = _col_sum(Y_smag.c.ρq_rai, ᶜJ_smag)
        e_smag_before = _col_sum(Y_smag.c.ρe_tot, ᶜJ_smag)
        qr_smag_vec = Array(parent(Y_smag.c.ρq_rai))
        CA.step_vertical_diffusion_and_surface!(Y_smag, p_smag, FT(0), FT(60))
        @test abs(_col_sum(Y_smag.c.ρq_tot, ᶜJ_smag) - qt_smag_before) <
              100 * eps(FT) * qt_smag_before
        @test abs(_col_sum(Y_smag.c.ρq_rai, ᶜJ_smag) - qr_smag_before) <
              100 * eps(FT) * qr_smag_before
        @test abs(_col_sum(Y_smag.c.ρe_tot, ᶜJ_smag) - e_smag_before) <
              100 * eps(FT) * abs(e_smag_before)
        @test maximum(abs.(Array(parent(Y_smag.c.ρq_rai)) .- qr_smag_vec)) > FT(0)
        if _is_cpu(Y_smag.c)
            @test _alloc_check(
                CA.step_vertical_diffusion_and_surface!,
                Y_smag,
                p_smag,
                FT(0),
                FT(60),
            ) == 0
        end

        # 6. Surface-only path (no vertical diffusion / Smagorinsky / turbconv closure)
        p_sfconly = _with_cache(
            p;
            atmos = CA.AtmosModel(p.atmos; vertical_diffusion = nothing),
        )
        copyto!(Y, Y0)
        @. Y.c.uₕ = CA.C12(FT(10), FT(0))
        @. Y.c.ρq_tot = Y.c.ρ * (FT(0.005) + FT(0.005) * exp(-z / FT(1000)))
        CA.set_precomputed_quantities!(Y, p_sfconly, FT(0))
        qt_so_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        e_so_before = _col_sum(Y.c.ρe_tot, ᶜJ)
        u_so_before = Array(parent(Y.c.uₕ.components.data.:1))
        m_so_before = Array(parent(Y.c.ρ .* ᶜJ))
        qt_so_cells_before = Array(parent(Y.c.ρq_tot))
        Δt_so = FT(120)
        CA.step_vertical_diffusion_and_surface!(Y, p_sfconly, FT(0), Δt_so)
        evap_so = vec(
            Array(
                parent(
                    p_sfconly.precomputed.sfc_conditions.ρ_flux_q_tot.components.data.:1,
                ),
            ),
        )[1]
        shf_so = vec(
            Array(
                parent(
                    p_sfconly.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1,
                ),
            ),
        )[1]
        τ_so = vec(
            Array(
                parent(p_sfconly.precomputed.sfc_conditions.ρ_flux_uₕ.components.data.:1),
            ),
        )[1]
        @test _col_sum(Y.c.ρq_tot, ᶜJ) ≈ qt_so_before + Δt_so * sfc_factor * evap_so rtol =
            1e-12
        @test _col_sum(Y.c.ρe_tot, ᶜJ) ≈ e_so_before + Δt_so * sfc_factor * shf_so rtol =
            1e-12
        u_so_after = Array(parent(Y.c.uₕ.components.data.:1))
        @test sum((u_so_after .- u_so_before) .* m_so_before) ≈
              Δt_so * sfc_factor * τ_so rtol = 1e-12
        # Cells above level 1 see zero turbulent transport when all closures are off
        @test vec(Array(parent(Y.c.ρq_tot)))[2:end] == vec(qt_so_cells_before)[2:end]

        # Surface-only path with NonEquilibriumMicrophysics1M and dirty strain scratch:
        # interior ρq_tot and ρe_tot (k >= 2) stay unchanged when G == 0.
        sim_so_ne = _build_sim(
            FT;
            z_elem = 10,
            z_max = FT(3000),
            vertical_diffusion = nothing,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_sa,
            disable_surface_flux_tendency = false,
        )
        Y_sone, p_sone = sim_so_ne.Y, sim_so_ne.p
        CA.set_precomputed_quantities!(Y_sone, p_sone, FT(0))
        @. p_sone.scratch.ᶠtemp_UVWxUVW.components.data.:2 = FT(1e-3)
        @. p_sone.scratch.ᶠtemp_UVWxUVW.components.data.:3 = FT(-1e-3)
        ᶜJ_sone = Fields.local_geometry_field(Y_sone.c).J
        ᶠlg_sone = Fields.local_geometry_field(Y_sone.f)
        sfc_fac_sone = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg_sone))))[1]
        e_sone_total_before = _col_sum(Y_sone.c.ρe_tot, ᶜJ_sone)
        e_sone_cells_before = Array(parent(Y_sone.c.ρe_tot))
        qt_sone_cells_before = Array(parent(Y_sone.c.ρq_tot))
        CA.step_vertical_diffusion_and_surface!(Y_sone, p_sone, FT(0), Δt_so)
        shf_sone = vec(
            Array(
                parent(p_sone.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1),
            ),
        )[1]
        @test _col_sum(Y_sone.c.ρe_tot, ᶜJ_sone) ≈
              e_sone_total_before + Δt_so * sfc_fac_sone * shf_sone rtol = 1e-12
        @test vec(Array(parent(Y_sone.c.ρq_tot)))[2:end] ==
              vec(qt_sone_cells_before)[2:end]
        @test vec(Array(parent(Y_sone.c.ρe_tot)))[2:end] ==
              vec(e_sone_cells_before)[2:end]

        # 7. Float32 vertical diffusion conservation, Robin drag, and zero alloc
        FT32 = Float32
        vdp32 = CAP.vert_diff_params(CA.ClimaAtmosParameters(FT32))
        vd32 = CA.VerticalDiffusion{FT32}(;
            disable_momentum_vertical_diffusion = false,
            C_E = vdp32.C_E,
        )
        mo32 = CA.SurfaceConditions.MoninObukhov(; z0m = FT32(1e-3), z0b = FT32(1e-3))
        sfc32 = CA.AtmosSurface(;
            flux_scheme = mo32,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT32(300))),
        )
        sim32 = _build_sim(
            FT32;
            z_elem = 10,
            z_max = FT32(3000),
            vertical_diffusion = vd32,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc32,
            disable_surface_flux_tendency = false,
            dt = FT32(60),
        )
        Y32, p32 = sim32.Y, sim32.p
        ᶜJ32 = Fields.local_geometry_field(Y32.c).J
        ᶠlg32 = Fields.local_geometry_field(Y32.f)
        sfc_fac32 = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg32))))[1]
        z32 = Fields.coordinate_field(Y32.c).z
        @. Y32.c.uₕ = CA.C12(FT32(10), FT32(-4))
        @. Y32.c.ρq_tot = Y32.c.ρ * (FT32(0.005) + FT32(0.006) * exp(-z32 / FT32(1000)))
        @. Y32.c.ρq_lcl = Y32.c.ρ * FT32(4e-4) * exp(-((z32 - FT32(1200)) / FT32(400))^2)
        @. Y32.c.ρq_icl = Y32.c.ρ * FT32(2e-4) * exp(-((z32 - FT32(2200)) / FT32(400))^2)
        CA.set_precomputed_quantities!(Y32, p32, FT32(0))
        @. p32.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT32(0))
        @. p32.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT32(0))
        u32_before = Array(parent(Y32.c.uₕ.components.data.:1))
        m32_before = Array(parent(Y32.c.ρ .* ᶜJ32))
        ρd32_before = Array(parent(Y32.c.ρ .- Y32.c.ρq_tot))
        qt32_before = _col_sum(Y32.c.ρq_tot, ᶜJ32)
        ql32_before = _col_sum(Y32.c.ρq_lcl, ᶜJ32)
        qi32_before = _col_sum(Y32.c.ρq_icl, ᶜJ32)
        e32_before = _col_sum(Y32.c.ρe_tot, ᶜJ32)
        Δt32 = FT32(120)
        CA.step_vertical_diffusion_and_surface!(Y32, p32, FT32(0), Δt32)
        τ32_new = vec(
            Array(parent(p32.precomputed.sfc_conditions.ρ_flux_uₕ.components.data.:1)),
        )[1]
        u32_after = Array(parent(Y32.c.uₕ.components.data.:1))
        nz32 = Spaces.nlevels(axes(Y32.c))
        tol32 = FT32(50) * nz32 * eps(FT32)
        @test maximum(abs.(Array(parent(Y32.c.ρ .- Y32.c.ρq_tot)) .- ρd32_before)) < tol32
        @test abs(_col_sum(Y32.c.ρq_tot, ᶜJ32) - qt32_before) < tol32 * qt32_before
        @test abs(_col_sum(Y32.c.ρq_lcl, ᶜJ32) - ql32_before) < tol32 * ql32_before
        @test abs(_col_sum(Y32.c.ρq_icl, ᶜJ32) - qi32_before) < tol32 * qi32_before
        @test abs(_col_sum(Y32.c.ρe_tot, ᶜJ32) - e32_before) < tol32 * abs(e32_before)
        @test sum((u32_after .- u32_before) .* m32_before) ≈
              Δt32 * sfc_fac32 * τ32_new rtol = tol32
        if _is_cpu(Y32.c)
            @test _alloc_check(
                CA.step_vertical_diffusion_and_surface!, Y32, p32, FT32(0), Δt32,
            ) == 0
        end
    end

    @testset "ClimaCoupler Neumann BC, blended cloud positivity, and EDOnlyEDMFX TKE" begin
        FT = Float64
        # ClimaCoupler mode: flux_scheme === nothing, EDOnlyEDMFX + 1M + ρtke
        # triggers blended_cloud_species_flux = true.
        coupler_sfc = CA.AtmosSurface(;
            flux_scheme = nothing,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT(300))),
        )
        edmfx = CA.EDMFXModel(;
            sgs_diffusive_flux = true,
            scale_blending_method = CA.SmoothMinimumBlending(),
        )
        tc = CA.EDOnlyEDMFX()
        quad = CA.SGSQuadrature(FT; distribution = CA.GaussianSGS(), quadrature_order = 3)
        (; Y, p) = _build_sim(
            FT;
            z_elem = 10,
            z_max = FT(3000),
            turbconv_model = tc,
            edmfx_model = edmfx,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = coupler_sfc,
            disable_surface_flux_tendency = false,
            sgs_quadrature = quad,
        )
        Y0_ed = deepcopy(Y)
        ᶜJ = Fields.local_geometry_field(Y.c).J
        ᶠlg = Fields.local_geometry_field(Y.f)
        sfc_factor = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg))))[1]
        z_ed = Fields.coordinate_field(Y.c).z

        # Non-uniform cloud fields + strong surface fluxes -> unconditional positivity
        # and tight relative conservation.
        @. Y.c.ρtke = Y.c.ρ * FT(1.5)
        @. Y.c.ρq_tot = Y.c.ρ * (FT(0.012) + FT(0.004) * exp(-z_ed / FT(1200)))
        @. Y.c.ρq_lcl =
            Y.c.ρ * (FT(1e-6) + FT(5e-5) * exp(-((z_ed - FT(1200)) / FT(400))^2))
        @. Y.c.ρq_icl =
            Y.c.ρ * (FT(1e-6) + FT(3e-5) * exp(-((z_ed - FT(2100)) / FT(400))^2))
        CA.set_precomputed_quantities!(Y, p, FT(0))

        # Apply strong surface evaporation + heat flux (ClimaCoupler prescribed)
        evap = FT(1e-4)
        shf = FT(200.0)
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(evap)
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(shf)
        @. p.precomputed.sfc_conditions.ρ_flux_uₕ =
            CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))

        qt_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        e_before = _col_sum(Y.c.ρe_tot, ᶜJ)
        ql_before = _col_sum(Y.c.ρq_lcl, ᶜJ)
        qi_before = _col_sum(Y.c.ρq_icl, ᶜJ)

        Δt = FT(600)
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), Δt)

        @test minimum(Array(parent(Y.c.ρq_lcl))) >= 0
        @test minimum(Array(parent(Y.c.ρq_icl))) >= 0
        @test _col_sum(Y.c.ρq_tot, ᶜJ) ≈ qt_before + Δt * sfc_factor * evap rtol = 1e-13
        @test _col_sum(Y.c.ρe_tot, ᶜJ) ≈ e_before + Δt * sfc_factor * shf rtol = 1e-13
        @test abs(_col_sum(Y.c.ρq_lcl, ᶜJ) - ql_before) < 100 * eps(FT) * ql_before
        @test abs(_col_sum(Y.c.ρq_icl, ᶜJ) - qi_before) < 100 * eps(FT) * qi_before

        # Flux-form conservation even with tiny negative values in blended cloud fields
        copyto!(Y, Y0_ed)
        @. Y.c.ρtke = Y.c.ρ * FT(1.5)
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.015)
        @. Y.c.ρq_lcl = Y.c.ρ * FT(1e-4) * exp(-((z_ed - FT(1500)) / FT(400))^2)
        ql_neg_host = Array(parent(Y.c.ρq_lcl))
        ql_neg_host[3] = FT(-1e-6)
        copyto!(parent(Y.c.ρq_lcl), ql_neg_host)
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_uₕ = CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))
        ql_neg_before = _col_sum(Y.c.ρq_lcl, ᶜJ)
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), FT(120))
        @test abs(_col_sum(Y.c.ρq_lcl, ᶜJ) - ql_neg_before) <
              100 * eps(FT) * abs(ql_neg_before)

        # EDOnlyEDMFX under step_column_physics!: steps ρtke, cell-1 buoyancy active,
        # shear production uses updated uₕ (bounded by KE loss), and refreshes K_h.
        copyto!(Y, Y0_ed)
        @. Y.c.ρtke = Y.c.ρ * FT(0.5)
        @. Y.c.uₕ = CA.C12(ifelse(z_ed < FT(600), FT(20), FT(0)), FT(0))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_uₕ = CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))
        tke_ed_before = Array(parent(Y.c.ρtke))
        Kh_ed_before = Array(parent(p.precomputed.ᶠK_h))
        CA.step_column_physics!(Y, p, FT(0), FT(120))
        @test maximum(abs.(Array(parent(Y.c.ρtke)) .- tke_ed_before)) > FT(1e-4)
        @test minimum(Array(parent(Y.c.ρtke))) >= 0
        @test maximum(abs.(Array(parent(p.precomputed.ᶠK_h)) .- Kh_ed_before)) > FT(1e-5)

        # Cell-1 buoyancy production check: unstable surface layer (N² < 0 at face 2)
        # gives strictly larger ρtke[1] than zero-buoyancy baseline with zero shear.
        p_nodiff_ed = _with_cache(
            p;
            atmos = CA.AtmosModel(p.atmos; disable_surface_flux_tendency = true),
        )
        copyto!(Y, Y0_ed)
        @. Y.c.uₕ = CA.C12(FT(0), FT(0))
        @. Y.f.u₃ = CA.C3(FT(0))
        @. Y.c.ρtke = Y.c.ρ * FT(2.0)
        CA.set_precomputed_quantities!(Y, p_nodiff_ed, FT(0))
        p_nodiff_ed.precomputed.ᶜK .= FT(0)
        Y_nb = deepcopy(Y)
        p_nb = deepcopy(p_nodiff_ed)
        # Inject unstable buoygrad = -1e-2 at face 2 with nonzero K_h vs neutral = 0
        @. p_nodiff_ed.precomputed.ᶠK_h = FT(1.0)
        @. p_nb.precomputed.ᶠK_h = FT(1.0)
        bg_host = Array(parent(p_nodiff_ed.precomputed.ᶠbuoygrad))
        bg_host .= FT(0)
        bg_host[2] = FT(-1e-2)
        copyto!(parent(p_nodiff_ed.precomputed.ᶠbuoygrad), bg_host)
        fill!(p_nb.precomputed.ᶠbuoygrad, FT(0))
        CA.step_prognostic_tke!(Y, p_nodiff_ed, FT(60))
        CA.step_prognostic_tke!(Y_nb, p_nb, FT(60))
        @test vec(Array(parent(Y.c.ρtke)))[1] >
              vec(Array(parent(Y_nb.c.ρtke)))[1] + FT(1e-2)

        # Stiff shear production bounded by mean KE loss (small initial tke and
        # strong shear ensure shear production dominates dissipation so Δtke > 0).
        copyto!(Y, Y0_ed)
        @. Y.c.uₕ = CA.C12(ifelse(z_ed < FT(600), FT(25), FT(0)), FT(0))
        @. Y.c.ρtke = Y.c.ρ * FT(0.01)
        CA.set_precomputed_quantities!(Y, p_nodiff_ed, FT(0))
        fill!(p_nodiff_ed.precomputed.ᶠbuoygrad, FT(0))
        @. p_nodiff_ed.precomputed.ᶠK_u = FT(10.0)
        ke_before = _col_sum(Y.c.ρ .* p_nodiff_ed.precomputed.ᶜK, ᶜJ)
        tke_sum_before = _col_sum(Y.c.ρtke, ᶜJ)
        CA.step_vertical_diffusion_and_surface!(Y, p_nodiff_ed, FT(0), FT(60))
        CA.step_prognostic_tke!(Y, p_nodiff_ed, FT(60))
        ke_after = _col_sum(Y.c.ρ .* CA.compute_kinetic(Y.c.uₕ, Y.f.u₃), ᶜJ)
        tke_sum_after = _col_sum(Y.c.ρtke, ᶜJ)
        @test ke_before > ke_after
        @test tke_sum_after > tke_sum_before
        @test tke_sum_after - tke_sum_before <= (ke_before - ke_after) + FT(1e-10)
        if _is_cpu(Y.c)
            @test _alloc_check(
                CA.step_vertical_diffusion_and_surface!,
                Y,
                p,
                FT(0),
                FT(60),
            ) == 0
            @test _alloc_check(CA.step_prognostic_tke!, Y, p, FT(60)) == 0
            @test _alloc_check(CA.repair_column_water_conservatively!, Y, p) == 0
            @test _alloc_check(CA.step_coupled_microphysics_sedimentation!, Y, p, FT(60)) ==
                  0 skip = SKIPS_SGS_ALLOCS
            @test _alloc_check(CA._step_slab_ocean_turbulent!, Y, p, FT(60)) == 0
            @test _alloc_check(CA._step_slab_ocean_precipitation!, Y, p, FT(60)) == 0
        end
    end

    @testset "PrognosticEDMFX two-stream, extreme updrafts, 3D F̃, moisture step" begin
        FT = Float64
        tc = CA.PrognosticEDMFX{1, true}(FT(0.05))
        edmfx = CA.EDMFXModel(;
            entr_model = CA.InvZEntrainment(),
            detr_model = CA.BuoyancyVelocityDetrainment(),
            sgs_mass_flux = true,
            sgs_diffusive_flux = true,
            nh_pressure = true,
            vertical_diffusion = true,
            scale_blending_method = CA.SmoothMinimumBlending(),
        )
        mo = CA.SurfaceConditions.MoninObukhov(; z0m = FT(1e-3), z0b = FT(1e-3))
        sfc_sa = CA.AtmosSurface(;
            flux_scheme = mo,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT(302))),
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 16,
            z_max = FT(4000),
            turbconv_model = tc,
            edmfx_model = edmfx,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_sa,
            disable_surface_flux_tendency = false,
            dt = FT(60),
        )
        Y0 = deepcopy(Y)
        ᶜJ = Fields.local_geometry_field(Y.c).J
        ᶠlg = Fields.local_geometry_field(Y.f)
        a_max = CAP.max_area(CAP.turbconv_params(p.params))
        tps = CAP.thermodynamics_params(p.params)

        # 1. Extreme updrafts: w¹ = 25 m/s, Δt = 900 s (Δt E > ρa⁰)
        copyto!(Y, Y0)
        z = Fields.coordinate_field(Y.c).z
        zf = Fields.coordinate_field(Y.f).z
        @. Y.c.ρtke = Y.c.ρ * FT(0.8)
        @. Y.c.ρq_tot = Y.c.ρ * (FT(0.002) + FT(0.012) * exp(-z / FT(1500)))
        @. Y.c.ρq_lcl = Y.c.ρ * FT(5e-4) * exp(-((z - FT(1500)) / FT(500))^2)
        @. Y.c.ρq_icl = Y.c.ρ * FT(1e-4) * exp(-((z - FT(3000)) / FT(500))^2)
        @. Y.c.ρq_rai = Y.c.ρ * FT(1e-5)
        @. Y.c.ρq_sno = Y.c.ρ * FT(5e-6)
        @. Y.c.sgsʲs.:(1).ρa = Y.c.ρ * FT(0.05)
        @. Y.c.sgsʲs.:(1).q_tot = FT(0.014)
        @. Y.c.sgsʲs.:(1).q_lcl = FT(1e-3)
        @. Y.c.sgsʲs.:(1).q_icl = FT(2e-4)
        @. Y.c.sgsʲs.:(1).q_rai = FT(2e-5)
        @. Y.c.sgsʲs.:(1).q_sno = FT(1e-5)
        @. Y.c.sgsʲs.:(1).mse = FT(3.1e5)
        @. Y.f.sgsʲs.:(1).u₃ =
            CA.C3(ifelse((zf > 0) & (zf < FT(4000)), FT(25.0) * FT(250), FT(0.0)))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        # Zero surface flux for exact closed-column conservation check
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_uₕ =
            CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))

        ρd_int_before = _col_sum(Y.c.ρ .- Y.c.ρq_tot, ᶜJ)
        qt_int_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        ql_int_before = _col_sum(Y.c.ρq_lcl, ᶜJ)
        qi_int_before = _col_sum(Y.c.ρq_icl, ᶜJ)
        qr_int_before = _col_sum(Y.c.ρq_rai, ᶜJ)
        qs_int_before = _col_sum(Y.c.ρq_sno, ᶜJ)
        e_int_before = _col_sum(Y.c.ρe_tot, ᶜJ)

        Δt_ext = FT(900)
        CA.step_edmf_and_env_turbulence!(Y, p, FT(0), Δt_ext)
        CA.step_prognostic_tke!(Y, p, Δt_ext)

        # Boundedness and positivity of raw step (updraft scalar bound enforced
        # by `enforce_edmf_updraft_constraints!` below, matching
        # `step_column_physics!`).
        @test minimum(Array(parent(Y.c.sgsʲs.:(1).ρa))) >= 0
        @test all(Array(parent(Y.c.sgsʲs.:(1).ρa ./ Y.c.ρ)) .<= a_max + 100 * eps(FT))
        @test minimum(Array(parent(Y.c.ρq_tot))) >= 0
        @test minimum(
            Array(
                parent(
                    Y.c.ρq_tot .- Y.c.ρq_lcl .- Y.c.ρq_icl .- Y.c.ρq_rai .- Y.c.ρq_sno,
                ),
            ),
        ) >= -100 * eps(FT)
        @test minimum(Array(parent(Y.c.ρq_lcl))) >= -100 * eps(FT)
        @test minimum(Array(parent(Y.c.ρq_icl))) >= -100 * eps(FT)
        @test minimum(Array(parent(Y.c.ρq_rai))) >= -100 * eps(FT)
        @test minimum(Array(parent(Y.c.ρq_sno))) >= -100 * eps(FT)
        @test minimum(Array(parent(Y.c.sgsʲs.:(1).q_tot))) >= 0
        @test minimum(Array(parent(Y.c.sgsʲs.:(1).q_lcl))) >= 0
        @test minimum(Array(parent(Y.c.sgsʲs.:(1).q_icl))) >= 0
        @test minimum(Array(parent(Y.c.sgsʲs.:(1).q_rai))) >= 0
        @test minimum(Array(parent(Y.c.sgsʲs.:(1).q_sno))) >= 0
        @test minimum(Array(parent(Y.c.ρtke))) >= 0
        @test all(>=(0), Array(parent(Y.f.sgsʲs.:(1).u₃.components.data.:1)))

        # Updraft filter enforces subdomain mass bound ρa¹ q_tot¹ ≤ ρ q_tot
        # without altering grid-mean conservation.
        CA.enforce_edmf_updraft_constraints!(Y, p, FT(0), tc)
        @test minimum(
            Array(parent(Y.c.ρq_tot .- Y.c.sgsʲs.:(1).ρa .* Y.c.sgsʲs.:(1).q_tot)),
        ) >= -100 * eps(FT)

        # Conservation to round-off (all water species including qi and qs)
        @test abs(_col_sum(Y.c.ρ .- Y.c.ρq_tot, ᶜJ) - ρd_int_before) < 1e-12 * ρd_int_before
        @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - qt_int_before) < 1e-12 * qt_int_before
        @test abs(_col_sum(Y.c.ρq_lcl, ᶜJ) - ql_int_before) < 1e-12 * (ql_int_before + 1)
        @test abs(_col_sum(Y.c.ρq_icl, ᶜJ) - qi_int_before) < 1e-12 * (qi_int_before + 1)
        @test abs(_col_sum(Y.c.ρq_rai, ᶜJ) - qr_int_before) < 1e-12 * (qr_int_before + 1)
        @test abs(_col_sum(Y.c.ρq_sno, ᶜJ) - qs_int_before) < 1e-12 * (qs_int_before + 1)
        @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_int_before) < 1e-12 * abs(e_int_before)

        # 1b. Nonzero Monin-Obukhov surface fluxes under PrognosticEDMFX + cell-wise ρ_d
        sfc_factor = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg))))[1]
        copyto!(Y, Y0)
        @. Y.c.uₕ = CA.C12(FT(8), FT(0))
        @. Y.c.ρtke = Y.c.ρ * FT(0.8)
        @. Y.c.ρq_tot = Y.c.ρ * (FT(0.004) + FT(0.008) * exp(-z / FT(1500)))
        @. Y.c.sgsʲs.:(1).ρa = Y.c.ρ * FT(0.05)
        @. Y.c.sgsʲs.:(1).q_tot = FT(0.012)
        @. Y.c.sgsʲs.:(1).mse = FT(3.05e5)
        @. Y.f.sgsʲs.:(1).u₃ =
            CA.C3(ifelse((zf > 0) & (zf < FT(4000)), FT(10.0) * FT(250), FT(0.0)))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        evap_ed = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_q_tot.components.data.:1)),
        )[1]
        shf_ed = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1)),
        )[1]
        @test abs(evap_ed) > FT(0) && abs(shf_ed) > FT(0)
        ρd_ed_cells = Array(parent(Y.c.ρ .- Y.c.ρq_tot))
        qt_ed_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        e_ed_before = _col_sum(Y.c.ρe_tot, ᶜJ)
        Δt_ed_sfc = FT(180)
        CA.step_edmf_and_env_turbulence!(Y, p, FT(0), Δt_ed_sfc)
        @test maximum(abs.(Array(parent(Y.c.ρ .- Y.c.ρq_tot)) .- ρd_ed_cells)) <
              100 * eps(FT)
        qt_ed_expected = qt_ed_before + Δt_ed_sfc * sfc_factor * evap_ed
        e_ed_expected = e_ed_before + Δt_ed_sfc * sfc_factor * shf_ed
        @test _col_sum(Y.c.ρq_tot, ᶜJ) ≈ qt_ed_expected rtol = 1e-12
        @test _col_sum(Y.c.ρe_tot, ᶜJ) ≈ e_ed_expected rtol = 1e-12

        # 2. Constant scalar χ ≡ const and uniform η preserved with ᶠF̃ ≠ 0 (no sfc flux)
        # Environment-mean entrainment (`edmf_tail_entr_fraction = 1`) preserves
        # uniform `η`; tail entrainment (`f = 0.5`) draws warmer air from the
        # environment's subgrid distribution while conserving column energy.
        tc_notail =
            CA.TurbulenceConvectionParameters(FT, (; edmf_tail_entr_fraction = FT(1)))
        params_notail = CAP.ClimaAtmosParameters(
            map(
                f -> f === :turbconv_params ? tc_notail : getproperty(p.params, f),
                fieldnames(CAP.ClimaAtmosParameters),
            )...,
        )
        p_nosfc = _with_cache(
            p;
            params = params_notail,
            atmos = CA.AtmosModel(
                p.atmos;
                disable_surface_flux_tendency = true,
                turbconv = CA.AtmosTurbconv(;
                    turbconv_model = p.atmos.turbconv_model,
                    edmfx_model = CA.EDMFXModel(;
                        entr_model = CA.InvZEntrainment(),
                        detr_model = CA.BuoyancyVelocityDetrainment(),
                        sgs_mass_flux = true,
                        sgs_diffusive_flux = true,
                        nh_pressure = true,
                        vertical_diffusion = false,
                        scale_blending_method = CA.SmoothMinimumBlending(),
                    ),
                ),
            ),
        )
        copyto!(Y, Y0)
        @. Y.c.uₕ = CA.C12(FT(0), FT(0))
        @. Y.f.u₃ = CA.C3(FT(0))
        @. Y.c.ρq_lcl = FT(0);
        @. Y.c.ρq_icl = FT(0);
        @. Y.c.ρq_rai = FT(0);
        @. Y.c.ρq_sno = FT(0)
        @. Y.c.sgsʲs.:(1).q_lcl = FT(0);
        @. Y.c.sgsʲs.:(1).q_icl = FT(0)
        @. Y.c.sgsʲs.:(1).q_rai = FT(0);
        @. Y.c.sgsʲs.:(1).q_sno = FT(0)
        CA.set_precomputed_quantities!(Y, p_nosfc, FT(0))
        q_const_ed = FT(0.002)
        η_const = TD.enthalpy(tps, FT(310), q_const_ed)
        sa_const = @. TD.saturation_adjustment(
            tps, TD.ph(), p_nosfc.precomputed.ᶜp, η_const - p.core.ᶜΦ, q_const_ed,
        )
        @. Y.c.ρ = TD.air_density(
            tps, sa_const.T, p_nosfc.precomputed.ᶜp, q_const_ed, sa_const.q_liq,
            sa_const.q_ice,
        )
        @. Y.c.ρq_tot = Y.c.ρ * q_const_ed
        @. Y.c.ρe_tot =
            Y.c.ρ * (
                TD.internal_energy(
                    tps, sa_const.T, q_const_ed, sa_const.q_liq, sa_const.q_ice,
                ) + p.core.ᶜΦ
            )
        @. Y.c.sgsʲs.:(1).ρa = Y.c.ρ * FT(0.04)
        @. Y.c.sgsʲs.:(1).q_tot = q_const_ed
        @. Y.f.sgsʲs.:(1).u₃ =
            CA.C3(ifelse((zf > 0) & (zf < FT(4000)), FT(6.0) * FT(250), FT(0.0)))
        ᶠF̃ = similar(Y.f, FT)
        @. ᶠF̃ = ifelse((zf > 0) & (zf < FT(4000)), FT(0.4), FT(0.0))
        CA.set_precomputed_quantities!(Y, p_nosfc, FT(0))
        @. Y.c.sgsʲs.:(1).mse = η_const
        CA.set_precomputed_quantities!(Y, p_nosfc, FT(0))
        draft_kinetic(Y) = Array(
            parent(Base.materialize(CA.compute_kinetic(Y.c.uₕ, Y.f.sgsʲs.:(1).u₃))),
        )
        K1_const_before = draft_kinetic(Y)
        e_col_const_before = _col_sum(Y.c.ρe_tot, ᶜJ)
        Y_const_init = copy(Y)
        CA.step_edmf_and_env_turbulence!(Y, p_nosfc, FT(0), FT(120); ᶠF̃)
        @test maximum(abs.(Array(parent(Y.c.ρq_tot ./ Y.c.ρ)) .- q_const_ed)) < 1e-12
        @test maximum(abs.(Array(parent(Y.c.sgsʲs.:(1).q_tot)) .- q_const_ed)) < 1e-12
        @test maximum(
            abs.(Array(parent(Y.c.sgsʲs.:(1).mse)) .- η_const),
        ) < 1e-11 * abs(η_const)
        @test maximum(
            abs.(draft_kinetic(Y) .- K1_const_before),
        ) > FT(1)
        @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_col_const_before) <
              1e-12 * abs(e_col_const_before)

        # Default tail entrainment (`f_tail = 0.5`) from the same initial state
        copyto!(Y, Y_const_init)
        p_nosfc_tail = _with_cache(p_nosfc; params = p.params)
        CA.set_precomputed_quantities!(Y, p_nosfc_tail, FT(0))
        e_col_tail_before = _col_sum(Y.c.ρe_tot, ᶜJ)
        CA.step_edmf_and_env_turbulence!(Y, p_nosfc_tail, FT(0), FT(120); ᶠF̃)
        @test maximum(Array(parent(Y.c.sgsʲs.:(1).mse))) > η_const + FT(1)
        @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_col_tail_before) <
              1e-12 * abs(e_col_tail_before)

        # 3. 3D EDMF (ᶠF̃ ≠ 0) conservation and updraft area/velocity bounds
        p_nodiff = _with_cache(
            p;
            atmos = CA.AtmosModel(
                p.atmos;
                turbconv = CA.AtmosTurbconv(;
                    turbconv_model = p.atmos.turbconv_model,
                    edmfx_model = CA.EDMFXModel(;
                        entr_model = CA.InvZEntrainment(),
                        detr_model = CA.BuoyancyVelocityDetrainment(),
                        sgs_mass_flux = true,
                        sgs_diffusive_flux = false,
                        nh_pressure = true,
                        vertical_diffusion = false,
                        scale_blending_method = CA.SmoothMinimumBlending(),
                    ),
                ),
            ),
        )
        copyto!(Y, Y0)
        @. Y.c.ρ = FT(1.0)
        @. Y.c.sgsʲs.:(1).ρa = FT(0.1)
        @. Y.c.sgsʲs.:(1).q_tot = ifelse(z < FT(2000), FT(0.02), FT(0.01))
        @. Y.c.ρq_tot =
            FT(0.1) * Y.c.sgsʲs.:(1).q_tot +
            FT(0.9) * ifelse(z < FT(2000), FT(0.008), FT(0.003))
        @. Y.c.ρq_lcl = FT(0);
        @. Y.c.ρq_icl = FT(0);
        @. Y.c.ρq_rai = FT(0);
        @. Y.c.ρq_sno = FT(0)
        @. Y.c.sgsʲs.:(1).q_lcl = FT(0);
        @. Y.c.sgsʲs.:(1).q_icl = FT(0)
        @. Y.c.sgsʲs.:(1).q_rai = FT(0);
        @. Y.c.sgsʲs.:(1).q_sno = FT(0)
        @. Y.f.sgsʲs.:(1).u₃ =
            CA.C3(ifelse((zf > 0) & (zf < FT(4000)), FT(8.0) * FT(250), FT(0.0)))
        CA.set_precomputed_quantities!(Y, p_nodiff, FT(0))
        @. p_nodiff.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p_nodiff.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p_nodiff.precomputed.sfc_conditions.ρ_flux_uₕ =
            CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))
        # Set resolved face mass flux F̃ on interior faces
        ᶠF̃ = similar(Y.f, FT)
        @. ᶠF̃ = ifelse((zf > 0) & (zf < FT(4000)), FT(0.5), FT(0.0))
        qt_before_3d = _col_sum(Y.c.ρq_tot, ᶜJ)
        Δt_3d = FT(60)
        CA.step_edmf_and_env_turbulence!(Y, p_nodiff, FT(0), Δt_3d; ᶠF̃)
        @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - qt_before_3d) < 1e-13 * qt_before_3d
        a_max_3d = FT(CAP.max_area(CAP.turbconv_params(p_nodiff.params)))
        ρa1_new_arr = vec(Array(parent(Y.c.sgsʲs.:(1).ρa)))
        ρ1_new_arr = vec(Array(parent(p_nodiff.precomputed.ᶜρʲs.:(1))))
        u31_new_arr = vec(Array(parent(Y.f.sgsʲs.:(1).u₃)))
        @test all(>=(zero(FT)), ρa1_new_arr)
        @test all(ρa1_new_arr .<= a_max_3d .* ρ1_new_arr .+ FT(1e-12))
        @test all(>=(zero(FT)), u31_new_arr)
        @test minimum(Array(parent(Y.c.ρq_tot))) >= zero(FT)
        @test minimum(Array(parent(Y.c.sgsʲs.:(1).q_tot))) >= zero(FT)

        # 3b. Relative-flux cancellation check:
        # With zero buoyancy, zero entr/detr/nh-drag, and F¹ == s¹ F̃ (F¹_rel == 0),
        # the relative two-stream increment vanishes identically even for
        # non-uniform q¹(z) == q⁰(z) and nonzero resolved flux F̃.
        p_cancel = _with_cache(
            p;
            atmos = CA.AtmosModel(
                p.atmos;
                disable_surface_flux_tendency = true,
                turbconv = CA.AtmosTurbconv(;
                    turbconv_model = p.atmos.turbconv_model,
                    edmfx_model = CA.EDMFXModel(;
                        entr_model = CA.InvZEntrainment(),
                        detr_model = CA.BuoyancyVelocityDetrainment(),
                        sgs_mass_flux = true,
                        sgs_diffusive_flux = false,
                        nh_pressure = false,
                        vertical_diffusion = false,
                        scale_blending_method = CA.SmoothMinimumBlending(),
                        updraft_picard_rounds = 0,
                    ),
                ),
            ),
        )
        copyto!(Y, Y0)
        @. Y.c.uₕ = CA.C12(FT(0), FT(0))
        @. Y.c.ρ = FT(1.0)
        @. Y.c.ρtke = FT(0)
        @. Y.c.sgsʲs.:(1).ρa = FT(0.1)
        q_prof = @. FT(0.005) + FT(0.008) * exp(-z / FT(1500))
        @. Y.c.sgsʲs.:(1).q_tot = q_prof
        @. Y.c.ρq_tot = Y.c.ρ * q_prof
        @. Y.c.ρe_tot = Y.c.ρ * TD.total_energy(tps, FT(0), p.core.ᶜΦ, FT(300), q_prof)
        @. Y.c.ρq_lcl = FT(0);
        @. Y.c.ρq_icl = FT(0)
        @. Y.c.ρq_rai = FT(0);
        @. Y.c.ρq_sno = FT(0)
        @. Y.c.sgsʲs.:(1).q_lcl = FT(0);
        @. Y.c.sgsʲs.:(1).q_icl = FT(0)
        @. Y.c.sgsʲs.:(1).q_rai = FT(0);
        @. Y.c.sgsʲs.:(1).q_sno = FT(0)
        Δt_cancel = FT(60)
        w_cancel = FT(5.0)
        dz_cancel = vec(Array(parent(Fields.Δz_field(axes(Y.f)))))[2]
        @. Y.f.sgsʲs.:(1).u₃ = ifelse(
            abs(zf - dz_cancel) < FT(1),
            CA.C3(w_cancel * dz_cancel + Δt_cancel * w_cancel^2 / 2),
            ifelse(
                (zf > 0) & (zf < FT(4000)),
                Geometry.Covariant3Vector(Geometry.WVector(w_cancel), ᶠlg),
                CA.C3(FT(0.0)),
            ),
        )
        @. ᶠF̃ = ifelse((zf > 0) & (zf < FT(4000)), w_cancel, FT(0.0))
        CA.set_precomputed_quantities!(Y, p_cancel, FT(0))
        @. Y.c.sgsʲs.:(1).mse = p_cancel.precomputed.ᶜh_tot - p_cancel.precomputed.ᶜK
        CA.set_precomputed_quantities!(Y, p_cancel, FT(0))
        fill!(p_cancel.precomputed.ᶜentr_vel_scaleʲs.:(1), FT(0))
        fill!(p_cancel.precomputed.ᶜentr_nonvel_rateʲs.:(1), FT(0))
        fill!(p_cancel.precomputed.ᶜρ_diffʲs.:(1), FT(0))
        fill!(p_cancel.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
        ρqt_cancel_before = Array(parent(Y.c.ρq_tot))
        CA.step_edmf_and_env_turbulence!(Y, p_cancel, FT(0), Δt_cancel; ᶠF̃)
        @test maximum(abs.(Array(parent(Y.c.ρq_tot)) .- ρqt_cancel_before)) < 1e-13
        @test maximum(abs, Array(parent(p_cancel.scratch.ᶠtemp_scalar_2))) < 1e-13

        # 4. EDMF moisture-step test (a¹ > 0): no ΔT spike across sharp q_tot step
        copyto!(Y, Y0)
        T_iso = FT(290)
        @. Y.c.sgsʲs.:(1).ρa = Y.c.ρ * FT(0.05)
        @. Y.c.ρq_lcl = FT(0);
        @. Y.c.ρq_icl = FT(0);
        @. Y.c.ρq_rai = FT(0);
        @. Y.c.ρq_sno = FT(0)
        @. Y.c.sgsʲs.:(1).q_lcl = FT(0);
        @. Y.c.sgsʲs.:(1).q_icl = FT(0)
        @. Y.c.sgsʲs.:(1).q_rai = FT(0);
        @. Y.c.sgsʲs.:(1).q_sno = FT(0)
        qt_step = @. ifelse(z < FT(2000), FT(0.015), FT(0.002))
        @. Y.c.ρq_tot = Y.c.ρ * qt_step
        @. Y.c.sgsʲs.:(1).q_tot = qt_step
        @. Y.c.ρe_tot = Y.c.ρ * TD.total_energy(tps, FT(0), p.core.ᶜΦ, T_iso, qt_step)
        @. Y.c.sgsʲs.:(1).mse =
            TD.enthalpy(tps, T_iso, qt_step) + p.core.ᶜΦ
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_uₕ =
            CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))
        @. ᶠF̃ = ifelse((zf > 0) & (zf < FT(4000)), FT(0.3), FT(0.0))
        CA.step_edmf_and_env_turbulence!(Y, p, FT(0), FT(60); ᶠF̃)
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @test maximum(abs.(Array(parent(p.precomputed.ᶜT)) .- T_iso)) < FT(0.05)

        # 5. step_prognostic_tke! uses realized Δt (never p.dt) & zero allocs (CPU)
        Y_tke1 = deepcopy(Y)
        Y_tke2 = deepcopy(Y)
        Y_tke3 = deepcopy(Y)
        p_bigdt = _with_cache(p; dt = FT(1e9))
        CA.set_precomputed_quantities!(Y_tke1, p, FT(0))
        CA.step_prognostic_tke!(Y_tke1, p, FT(10))
        CA.set_precomputed_quantities!(Y_tke2, p, FT(0))
        CA.step_prognostic_tke!(Y_tke2, p, FT(600))
        CA.set_precomputed_quantities!(Y_tke3, p_bigdt, FT(0))
        CA.step_prognostic_tke!(Y_tke3, p_bigdt, FT(10))
        # With implicit `l_mix(e^{n+1})` dissipation from `ρtke = 0`, `Δt = 600`
        # produces ~15x more TKE than `Δt = 10` (~3.5e-4 vs ~2e-5).
        @test maximum(abs.(Array(parent(Y_tke1.c.ρtke)) .- Array(parent(Y_tke2.c.ρtke)))) >
              FT(1e-4)
        @test maximum(Array(parent(Y_tke2.c.ρtke))) >
              FT(5) * maximum(Array(parent(Y_tke1.c.ρtke)))
        @test Array(parent(Y_tke1.c.ρtke)) == Array(parent(Y_tke3.c.ρtke))
        if _is_cpu(Y.c)
            @test _alloc_check(CA.step_edmf_and_env_turbulence!, Y, p, FT(0), FT(60)) == 0
            @test _alloc_check(CA.step_prognostic_tke!, Y, p, FT(60)) == 0
        end

        # 6. PrognosticEDMFX + 1M + ρtke + GaussianSGS (blended cloud species flux)
        quad_ed =
            CA.SGSQuadrature(FT; distribution = CA.GaussianSGS(), quadrature_order = 3)
        sim_bl = _build_sim(
            FT;
            z_elem = 10,
            z_max = FT(3000),
            turbconv_model = tc,
            edmfx_model = edmfx,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_sa,
            disable_surface_flux_tendency = true,
            sgs_quadrature = quad_ed,
        )
        Y_bl, p_bl = sim_bl.Y, sim_bl.p
        @test CA.blended_cloud_species_flux(Y_bl, p_bl)
        ᶜJ_bl = Fields.local_geometry_field(Y_bl.c).J
        z_bl = Fields.coordinate_field(Y_bl.c).z
        zf_bl = Fields.coordinate_field(Y_bl.f).z
        @. Y_bl.c.ρtke = Y_bl.c.ρ * FT(1.2)
        @. Y_bl.c.ρq_tot = Y_bl.c.ρ * (FT(0.012) + FT(0.004) * exp(-z_bl / FT(1200)))
        @. Y_bl.c.ρq_lcl =
            Y_bl.c.ρ * (FT(1e-6) + FT(4e-5) * exp(-((z_bl - FT(1200)) / FT(400))^2))
        @. Y_bl.c.ρq_icl =
            Y_bl.c.ρ * (FT(1e-6) + FT(2e-5) * exp(-((z_bl - FT(2100)) / FT(400))^2))
        @. Y_bl.c.sgsʲs.:(1).ρa = Y_bl.c.ρ * FT(0.05)
        @. Y_bl.c.sgsʲs.:(1).q_tot = FT(0.015)
        @. Y_bl.c.sgsʲs.:(1).q_lcl = FT(2e-4)
        @. Y_bl.c.sgsʲs.:(1).q_icl = FT(5e-5)
        @. Y_bl.f.sgsʲs.:(1).u₃ =
            CA.C3(ifelse((zf_bl > 0) & (zf_bl < FT(3000)), FT(8.0) * FT(300), FT(0.0)))
        CA.set_precomputed_quantities!(Y_bl, p_bl, FT(0))
        ql_bl_before = _col_sum(Y_bl.c.ρq_lcl, ᶜJ_bl)
        qi_bl_before = _col_sum(Y_bl.c.ρq_icl, ᶜJ_bl)
        e_bl_before = _col_sum(Y_bl.c.ρe_tot, ᶜJ_bl)
        CA.step_edmf_and_env_turbulence!(Y_bl, p_bl, FT(0), FT(120))
        @test minimum(Array(parent(Y_bl.c.ρq_lcl))) >= 0
        @test minimum(Array(parent(Y_bl.c.ρq_icl))) >= 0
        @test minimum(Array(parent(Y_bl.c.sgsʲs.:(1).q_lcl))) >= 0
        @test minimum(Array(parent(Y_bl.c.sgsʲs.:(1).q_icl))) >= 0
        @test abs(_col_sum(Y_bl.c.ρq_lcl, ᶜJ_bl) - ql_bl_before) < 1e-12 * ql_bl_before
        @test abs(_col_sum(Y_bl.c.ρq_icl, ᶜJ_bl) - qi_bl_before) < 1e-12 * qi_bl_before
        @test abs(_col_sum(Y_bl.c.ρe_tot, ᶜJ_bl) - e_bl_before) < 1e-12 * abs(e_bl_before)
        if _is_cpu(Y_bl.c)
            @test _alloc_check(
                CA.step_edmf_and_env_turbulence!,
                Y_bl,
                p_bl,
                FT(0),
                FT(60),
            ) == 0
        end

        # 7. EDMFExtraScalarTwoStreamSweep for 2M/P3 updraft number/rime and passive tracers
        # (re-seed scratch column masses and fluxes explicitly before sweeping).
        ᶜn1_ex = similar(Y_bl.c.sgsʲs.:(1).q_lcl)
        ᶜρn_ex = similar(Y_bl.c.ρq_lcl)
        @. ᶜn1_ex = FT(2e7)
        @. ᶜρn_ex = Y_bl.c.ρ * FT(1e7) * exp(-((z_bl - FT(1200)) / FT(400))^2)
        n1_ex_before = Array(parent(ᶜn1_ex))
        rn_ex_before = _col_sum(ᶜρn_ex, ᶜJ_bl)
        @. p_bl.scratch.ᶜtemp_scalar = Y_bl.c.sgsʲs.:(1).ρa
        @. p_bl.scratch.ᶜtemp_scalar_2 = max(zero(FT), Y_bl.c.ρ - Y_bl.c.sgsʲs.:(1).ρa)
        fill!(p_bl.scratch.ᶜtemp_scalar_3, FT(1e-3))
        @. p_bl.scratch.ᶜtemp_scalar_4 = max(zero(FT), Y_bl.c.ρ - Y_bl.c.sgsʲs.:(1).ρa)
        fill!(p_bl.scratch.ᶜtemp_scalar_5, zero(FT))
        fill!(p_bl.scratch.ᶜtemp_scalar_6, zero(FT))
        fill!(p_bl.scratch.ᶜtemp_scalar_7, zero(FT))
        @. p_bl.scratch.ᶠtemp_scalar =
            ifelse((zf_bl > 0) & (zf_bl < FT(3000)), FT(1.0), FT(0))
        @. p_bl.scratch.ᶠtemp_scalar_2 =
            ifelse((zf_bl > 0) & (zf_bl < FT(3000)), FT(0.05), FT(0))
        @. p_bl.scratch.ᶠtemp_UVW.components.data.:1 = -p_bl.scratch.ᶠtemp_scalar_2
        @. p_bl.scratch.ᶠtemp_UVWxUVW.components.data.:1 =
            ifelse((zf_bl > 0) & (zf_bl < FT(3000)), FT(0.5), FT(0))

        # Uniform updraft mse_eff¹ stays invariant under vertical_diffusion despite a
        # steep updraft q_tot¹ gradient (dry-enthalpy cross-term goes to row 0).
        copyto!(Y, Y0)
        @. Y.c.sgsʲs.:(1).ρa = Y.c.ρ * FT(0.05)
        @. Y.c.sgsʲs.:(1).mse = FT(3.1e5)
        @. Y.c.sgsʲs.:(1).q_tot = FT(0.002) + FT(0.015) * exp(-z / FT(1000))
        @. Y.c.sgsʲs.:(1).q_rai = FT(0);
        @. Y.c.sgsʲs.:(1).q_sno = FT(0)
        @. Y.c.ρq_rai = FT(0);
        @. Y.c.ρq_sno = FT(0)
        @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(0))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. p.precomputed.ᶠK_h = FT(50.0)
        fill!(p.precomputed.ᶜentr_vel_scaleʲs.:(1), FT(0))
        fill!(p.precomputed.ᶜentr_nonvel_rateʲs.:(1), FT(0))
        fill!(p.precomputed.ᶜturb_entrʲs.:(1), FT(0))
        fill!(p.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
        fill!(p.precomputed.ᶜρ_diffʲs.:(1), FT(0))
        p_mse_iso = _with_cache(
            p;
            atmos = CA.AtmosModel(
                p.atmos;
                disable_surface_flux_tendency = true,
                turbconv = CA.AtmosTurbconv(;
                    turbconv_model = p.atmos.turbconv_model,
                    edmfx_model = CA.EDMFXModel(;
                        entr_model = CA.InvZEntrainment(),
                        detr_model = CA.BuoyancyVelocityDetrainment(),
                        sgs_mass_flux = true,
                        sgs_diffusive_flux = true,
                        nh_pressure = true,
                        vertical_diffusion = true,
                        scale_blending_method = CA.SmoothMinimumBlending(),
                        updraft_picard_rounds = 0,
                    ),
                ),
            ),
        )
        CA.step_edmf_and_env_turbulence!(Y, p_mse_iso, FT(0), FT(60))
        mse1_iso = vec(Array(parent(Y.c.sgsʲs.:(1).mse)))
        @test maximum(abs.(mse1_iso .- FT(3.1e5))) < FT(1e-7)
        extra_geom_ex =
            (; ᶜJ = ᶜJ_bl, ᶠlg = Fields.local_geometry_field(Y_bl.f))
        extra_pre_ex = (;
            p_bl.precomputed.ᶠK_h,
            sfc_mf_src = p_bl.precomputed.sfc_mass_flux_sourceʲs.:(1),
        )
        scratch_s_ex = (;
            ρa1_in = p_bl.scratch.ᶜtemp_scalar,
            ρa0_in = p_bl.scratch.ᶜtemp_scalar_2,
            ε_tot = p_bl.scratch.ᶜtemp_scalar_3,
            ρa0_new = p_bl.scratch.ᶜtemp_scalar_4,
            b_work = p_bl.scratch.ᶜtemp_scalar_5,
            tail_qt = p_bl.scratch.ᶜtemp_scalar_7,
            V1 = p_bl.scratch.ᶠtemp_scalar,
            JF1_rel = p_bl.scratch.ᶠtemp_scalar_2,
            JF0_rel = p_bl.scratch.ᶠtemp_UVW.components.data.:1,
            F1_full = p_bl.scratch.ᶠtemp_UVWxUVW.components.data.:1,
        )
        kh_fac_ex =
            FT(CAP.edmfx_updraft_kh_diffusion_factor(CAP.turbconv_params(p_bl.params)))
        sw_ex_diff = CA.EDMFExtraScalarTwoStreamSweep{
            true,
            typeof(CA._edmfx_upwind_mode(Val(:first_order))),
            typeof(CA._grid_mean_environment_order(Val(:vanleer_limiter))),
            Val{true},
            FT,
        }(
            kh_fac_ex,
            FT(60),
            true,
            true,
            Val(true),
        )
        ex_args = (
            (ᶜn1_ex,),
            (ᶜρn_ex,),
            Y_bl.c.ρ,
            Y_bl.c.sgsʲs.:(1).ρa,
            extra_geom_ex.ᶜJ,
            extra_geom_ex.ᶠlg,
            extra_pre_ex.ᶠK_h,
            Fields.level(extra_pre_ex.sfc_mf_src, 1),
            scratch_s_ex,
            p_bl.scratch.ᶠtemp_UVWxUVW.components.data.:5,
            Fields.level(extra_geom_ex.ᶜJ, 1),
        )
        DataLayouts.foreach_column(sw_ex_diff, ex_args...)
        @test maximum(abs.(Array(parent(ᶜn1_ex)) .- n1_ex_before)) > FT(1)
        @test minimum(Array(parent(ᶜn1_ex))) >= 0
        @test minimum(Array(parent(ᶜρn_ex))) >= 0
        @test abs(_col_sum(ᶜρn_ex, ᶜJ_bl) - rn_ex_before) < 1e-12 * rn_ex_before
        if _is_cpu(Y_bl.c)
            _run_ex_alloc(sw::S, args::A) where {S, A} =
                DataLayouts.foreach_column(sw, args...)
            @test _alloc_check(_run_ex_alloc, sw_ex_diff, ex_args) == 0
        end

        # 8. Float32 PrognosticEDMFX on stretched vertical grid
        FT32 = Float32
        tc32 = CA.PrognosticEDMFX{1, true}(FT32(0.05))
        mo32 = CA.SurfaceConditions.MoninObukhov(; z0m = FT32(1e-3), z0b = FT32(1e-3))
        sfc32 = CA.AtmosSurface(;
            flux_scheme = mo32,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT32(302))),
        )
        sim32_ed = _build_sim(
            FT32;
            z_elem = 8,
            z_max = FT32(12000),
            z_stretch = true,
            turbconv_model = tc32,
            edmfx_model = edmfx,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc32,
            disable_surface_flux_tendency = false,
        )
        Y32, p32 = sim32_ed.Y, sim32_ed.p
        tps32 = CAP.thermodynamics_params(p32.params)
        ᶜJ32 = Fields.local_geometry_field(Y32.c).J
        ᶠlg32 = Fields.local_geometry_field(Y32.f)
        sfc_fac32 = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg32))))[1]
        z32 = Fields.coordinate_field(Y32.c).z
        zf32 = Fields.coordinate_field(Y32.f).z
        @. Y32.c.uₕ = CA.C12(FT32(8), FT32(0))
        @. Y32.c.ρtke = Y32.c.ρ * FT32(0.8)
        @. Y32.c.ρq_tot = Y32.c.ρ * (FT32(0.004) + FT32(0.01) * exp(-z32 / FT32(1500)))
        @. Y32.c.ρq_lcl = Y32.c.ρ * FT32(4e-4) * exp(-((z32 - FT32(1500)) / FT32(500))^2)
        @. Y32.c.ρq_icl = Y32.c.ρ * FT32(1e-4) * exp(-((z32 - FT32(3000)) / FT32(500))^2)
        @. Y32.c.ρq_rai = Y32.c.ρ * FT32(2e-5)
        @. Y32.c.ρq_sno = Y32.c.ρ * FT32(1e-5)
        @. Y32.c.sgsʲs.:(1).ρa = Y32.c.ρ * FT32(0.05)
        @. Y32.c.sgsʲs.:(1).q_tot = FT32(0.014)
        @. Y32.c.sgsʲs.:(1).q_lcl = FT32(8e-4)
        @. Y32.c.sgsʲs.:(1).q_icl = FT32(2e-4)
        @. Y32.c.sgsʲs.:(1).q_rai = FT32(3e-5)
        @. Y32.c.sgsʲs.:(1).q_sno = FT32(1.5e-5)
        @. Y32.c.sgsʲs.:(1).mse =
            TD.enthalpy(tps32, FT32(290), FT32(0.014)) + FT32(5000)
        @. Y32.f.sgsʲs.:(1).u₃ = ifelse(
            (zf32 > 0) & (zf32 < FT32(12000)),
            Geometry.Covariant3Vector(Geometry.WVector(FT32(12.0)), ᶠlg32),
            CA.C3(FT32(0)),
        )
        ᶠF̃32 = similar(Y32.f, FT32)
        @. ᶠF̃32 = ifelse((zf32 > 0) & (zf32 < FT32(12000)), FT32(0.3), FT32(0))
        CA.set_precomputed_quantities!(Y32, p32, FT32(0))
        evap32 = vec(
            Array(parent(p32.precomputed.sfc_conditions.ρ_flux_q_tot.components.data.:1)),
        )[1]
        shf32 = vec(
            Array(parent(p32.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1)),
        )[1]
        ρd32_before = Array(parent(Y32.c.ρ .- Y32.c.ρq_tot))
        qt32_before = _col_sum(Y32.c.ρq_tot, ᶜJ32)
        ql32_before = _col_sum(Y32.c.ρq_lcl, ᶜJ32)
        qi32_before = _col_sum(Y32.c.ρq_icl, ᶜJ32)
        qr32_before = _col_sum(Y32.c.ρq_rai, ᶜJ32)
        qs32_before = _col_sum(Y32.c.ρq_sno, ᶜJ32)
        e32_before = _col_sum(Y32.c.ρe_tot, ᶜJ32)
        Δt32_ed = FT32(120)
        CA.step_edmf_and_env_turbulence!(Y32, p32, FT32(0), Δt32_ed; ᶠF̃ = ᶠF̃32)
        nz32_ed = Spaces.nlevels(axes(Y32.c))
        tol32_cell = FT32(10) * eps(FT32)
        tol32_ed = FT32(10) * nz32_ed * eps(FT32)
        @test maximum(abs.(Array(parent(Y32.c.ρ .- Y32.c.ρq_tot)) .- ρd32_before)) <
              tol32_cell
        qt32_expected = qt32_before + Δt32_ed * sfc_fac32 * evap32
        e32_expected = e32_before + Δt32_ed * sfc_fac32 * shf32
        @test _col_sum(Y32.c.ρq_tot, ᶜJ32) ≈ qt32_expected rtol = tol32_ed
        @test _col_sum(Y32.c.ρe_tot, ᶜJ32) ≈ e32_expected rtol = tol32_ed
        @test abs(_col_sum(Y32.c.ρq_lcl, ᶜJ32) - ql32_before) < tol32_ed * ql32_before
        @test abs(_col_sum(Y32.c.ρq_icl, ᶜJ32) - qi32_before) < tol32_ed * qi32_before
        @test abs(_col_sum(Y32.c.ρq_rai, ᶜJ32) - qr32_before) < tol32_ed * qr32_before
        @test abs(_col_sum(Y32.c.ρq_sno, ᶜJ32) - qs32_before) < tol32_ed * qs32_before
        @test minimum(Array(parent(Y32.c.ρq_tot))) >= 0
        @test minimum(Array(parent(Y32.c.sgsʲs.:(1).ρa))) >= 0
        if _is_cpu(Y32.c)
            @test _alloc_check(
                CA.step_edmf_and_env_turbulence!, Y32, p32, FT32(0), Δt32_ed,
            ) == 0
        end
    end
end  # @testset "Column Physics Step: Diffusion and Updrafts"

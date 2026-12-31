#=
julia --project=.buildkite
using Revise; include("test/prognostic_equations/column_physics_step_edmf_terrain_tests.jl")
=#
include("column_physics_step_helpers.jl")

@testset "Column Physics Step: EDMF Terrain, Momentum, and Dry" begin
    @testset "PrognosticEDMFX terrain fluxes, area bounds, and SGS flux target" begin
        FT = Float64
        ctx = ClimaComms.SingletonCommsContext()

        # Draft fluxes on a sloped column: with `u₃¹ = u₃` the full draft
        # velocity equals the grid-mean `u³`, so the relative mass flux and the
        # SGS flux weight vanish although `uₕ³ ≠ 0`.
        topo = CA.CosineTopography{3, FT}(; h_max = FT(400), λ = FT(50e3))
        g_topo = CA.BoxGrid(
            FT;
            context = ctx,
            x_elem = 2,
            y_elem = 2,
            z_elem = 8,
            z_max = FT(3000),
            x_max = FT(50e3),
            y_max = FT(50e3),
            nh_poly = 2,
            topography = topo,
        )
        cspace = Spaces.CenterExtrudedFiniteDifferenceSpace(g_topo)
        fspace = Spaces.FaceExtrudedFiniteDifferenceSpace(g_topo)
        ᶜlg = Fields.local_geometry_field(cspace)
        ᶠlg = Fields.local_geometry_field(fspace)
        ᶜz = Fields.coordinate_field(cspace).z
        ᶠz = Fields.coordinate_field(fspace).z
        ᶜρ = @. FT(1.2) * exp(-1 * ᶜz / FT(8000))
        ᶜuₕ = @. CA.C12(Geometry.UVVector(FT(12), FT(-7)), ᶜlg)
        ᶠuₕ³ = Base.materialize(CA.compute_ᶠuₕ³(ᶜuₕ, ᶜρ))
        ᶠu₃ = @. CA.C3(Geometry.WVector(FT(0.3) * sin(FT(π) * ᶠz / FT(3000))), ᶠlg)
        ᶠu³ = @. ᶠuₕ³ + CA.CT3(ᶠu₃)
        ᶜρa = @. ᶜρ * (FT(0.05) + FT(0.03) * sin(FT(π) * ᶜz / FT(3000)))
        uh3_max = maximum(abs, Array(parent(ᶠuₕ³)))
        @test uh3_max > FT(1e-4) * maximum(abs, Array(parent(ᶠu³)))
        nz = Spaces.nlevels(cspace)
        F_rel_max = zero(FT)
        F_sum_err = zero(FT)
        leak_max = zero(FT)
        for (i, j, h) in ((1, 1, 1), (2, 3, 2), (3, 2, 4))
            col(field) = Fields.field_values(Fields.column(field, i, j, h))
            ᶜlg_c, ᶠlg_c = col(ᶜlg), col(ᶠlg)
            ᶜρ_c, ᶜρa_c = col(ᶜρ), col(ᶜρa)
            ᶠuₕ³_c, ᶠu₃_c, ᶠu³_c = col(ᶠuₕ³), col(ᶠu₃), col(ᶠu³)
            for f in 2:nz
                u3_cont_1 = CA._draft_face_u3_contravariant(
                    ᶠuₕ³_c[f], ᶠlg_c[f], ᶠu₃_c[f].u₃,
                )
                @test u3_cont_1 ≈ ᶠu³_c[f].u³ rtol = 1e-13
                c1 = CA._draft_face_conductance(
                    u3_cont_1, ᶜρ_c[f - 1], ᶜρ_c[f], ᶜlg_c[f - 1].J, ᶜlg_c[f].J,
                )
                Jρ_gm_f =
                    (ᶜρ_c[f - 1] * ᶜlg_c[f - 1].J + ᶜρ_c[f] * ᶜlg_c[f].J) / 2
                JF_gm_f = Jρ_gm_f * ᶠu³_c[f].u³
                _, F_rel, _, V1 = CA._draft_two_stream_face_fluxes(
                    c1, u3_cont_1, JF_gm_f, ᶜρa_c[f - 1], ᶜρa_c[f],
                    ᶜρ_c[f - 1], ᶜρ_c[f], ᶠlg_c[f].J, true, false,
                )
                F1_tot, F1_gm, F0_gm, _ = CA._draft_two_stream_face_fluxes(
                    c1, u3_cont_1, JF_gm_f, ᶜρa_c[f - 1], ᶜρa_c[f],
                    ᶜρ_c[f - 1], ᶜρ_c[f], ᶠlg_c[f].J, true, true,
                )
                JF_scale = abs(V1) * ᶜρa_c[f]
                F_rel_max = max(F_rel_max, abs(F_rel) / JF_scale)
                F_sum_err =
                    max(
                        F_sum_err,
                        abs(F1_gm + F0_gm - JF_gm_f) /
                        max(abs(JF_gm_f), JF_scale),
                    )
                @test F1_gm == F1_tot
                # Flux of `ρa¹` without the `uₕ³` projection.
                c1_vert = CA.vertical_face_conductance(ᶠlg_c[f], ᶠu₃_c[f].u₃)
                leak_max = max(
                    leak_max,
                    abs(c1_vert * ᶜρa_c[f - 1] - c1 * ᶜρa_c[f - 1]) / JF_scale,
                )
            end
            # Draft mass-flux divergence of the TKE detrainment uses
            # `_DraftMassFluxC2F` with the full `u³¹`, matching the `ρa¹`
            # solve in `edmf_updraft_dynamics.jl`.
            ᶜJ_c = col(ᶜlg.J)
            mf_op = CA._DraftMassFluxC2F()
            ᶜdiff = Operators.FaceDifferenceF2C()
            ᶠmf_field = @. mf_op(ᶠuₕ³, ᶠlg, ᶠu₃, ᶜρ, ᶜlg.J, ᶜρa)
            ᶜdiv_mf_field = @. ᶜdiff(ᶠmf_field) / ᶜlg.J
            ᶜdiv_mf_c = col(ᶜdiv_mf_field)
            function draft_mf_ref(f)
                c_f = CA._draft_face_conductance(
                    ᶠu³_c[f].u³, ᶜρ_c[f - 1], ᶜρ_c[f], ᶜJ_c[f - 1], ᶜJ_c[f],
                )
                return c_f * (c_f >= zero(FT) ? ᶜρa_c[f - 1] : ᶜρa_c[f])
            end
            for k in 1:nz
                div_ref =
                    (
                        (k < nz ? draft_mf_ref(k + 1) : zero(FT)) -
                        (k > 1 ? draft_mf_ref(k) : zero(FT))
                    ) / ᶜJ_c[k]
                @test ᶜdiv_mf_c[k] ≈ div_ref rtol = 1e-12 atol = 1e-15
            end
        end
        @test F_rel_max < 1e-12
        @test F_sum_err < 1e-12
        @test leak_max > 1e-3

        # Environment FCT correction vanishes identically for uniform `x0`
        # (including `x0 ≡ 0`, preventing draft-to-environment leakage) and
        # produces a nonzero bounded correction on non-uniform `x0`.
        nz_l = 8
        dev_l = ClimaComms.device(ClimaComms.SingletonCommsContext())
        dom_l = Domains.IntervalDomain(
            Geometry.ZPoint(zero(FT)),
            Geometry.ZPoint(FT(250 * nz_l));
            boundary_names = (:bottom, :top),
        )
        cspace_l = Spaces.CenterFiniteDifferenceSpace(
            Topologies.IntervalTopology(dev_l, Meshes.IntervalMesh(dom_l; nelems = nz_l)),
        )
        fspace_l = Spaces.FaceFiniteDifferenceSpace(cspace_l)
        ᶜJ_l = Fields.local_geometry_field(cspace_l).J
        ᶜρa0_l = fill(FT(0.98), cspace_l)
        ᶠJF0_l = Fields.zeros(FT, fspace_l)
        copyto!(parent(ᶠJF0_l), vcat(zero(FT), fill(FT(-40.0), nz_l - 1), zero(FT)))
        ᶠA_out_l = Fields.zeros(FT, fspace_l)
        ᶜzero_l = Fields.zeros(FT, cspace_l)
        ᶜconst_l = fill(FT(2.5), cspace_l)
        ᶜramp_l = Fields.zeros(FT, cspace_l)
        copyto!(parent(ᶜramp_l), [FT(0.01) * k for k in 1:nz_l])
        for gm_order in (
            CA._EnvFirstOrder(),
            CA._EnvThirdOrderFCT(),
            CA._EnvThirdOrder(),
        )
            DataLayouts.foreach_column(
                ᶠA_out_l, ᶜzero_l, ᶠJF0_l, ᶜρa0_l, ᶜJ_l,
            ) do A_c, x_c, JF0_c, ρa0_c, J_c
                CA._compute_edmf_environment_fct_flux!(
                    A_c, gm_order, Val(true), Val(false),
                    x_c, x_c, JF0_c, ρa0_c, J_c, FT(60),
                )
            end
            @test all(iszero, Array(parent(ᶠA_out_l)))
            DataLayouts.foreach_column(
                ᶠA_out_l, ᶜconst_l, ᶠJF0_l, ᶜρa0_l, ᶜJ_l,
            ) do A_c, x_c, JF0_c, ρa0_c, J_c
                CA._compute_edmf_environment_fct_flux!(
                    A_c, gm_order, Val(true), Val(false),
                    x_c, x_c, JF0_c, ρa0_c, J_c, FT(60),
                )
            end
            @test maximum(abs, Array(parent(ᶠA_out_l))) <= 1e-13
        end
        DataLayouts.foreach_column(
            ᶠA_out_l, ᶜramp_l, ᶠJF0_l, ᶜρa0_l, ᶜJ_l,
        ) do A_c, x_c, JF0_c, ρa0_c, J_c
            CA._compute_edmf_environment_fct_flux!(
                A_c, CA._EnvThirdOrderFCT(), Val(true), Val(false),
                x_c, x_c, JF0_c, ρa0_c, J_c, FT(60),
            )
        end
        A_out_host = Array(parent(ᶠA_out_l))
        @test maximum(abs, A_out_host) > zero(FT)
        @test A_out_host[1] == zero(FT) && A_out_host[end] == zero(FT)

        # Strong surface flux over sloped terrain: the draft stays below the
        # grid-mean density when `ρ¹ > ρ`, and the column stays finite under
        # the centered SGS flux.
        tc = CA.PrognosticEDMFX{1, true}(FT(0.1))
        edmfx = CA.EDMFXModel(;
            entr_model = CA.InvZEntrainment(),
            detr_model = CA.BuoyancyVelocityDetrainment(),
            sgs_mass_flux = true,
            sgs_diffusive_flux = true,
            nh_pressure = true,
            vertical_diffusion = true,
            scale_blending_method = CA.SmoothMinimumBlending(),
            updraft_picard_rounds = 2,
        )
        g_box = CA.BoxGrid(
            FT;
            context = ctx,
            x_elem = 1,
            y_elem = 1,
            z_elem = 12,
            z_max = FT(3000),
            x_max = FT(50e3),
            y_max = FT(50e3),
            nh_poly = 2,
            topography = topo,
        )
        (; Y, p) = _build_sim(
            FT;
            grid = g_box,
            turbconv_model = tc,
            edmfx_model = edmfx,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            disable_surface_flux_tendency = false,
            dt = FT(120),
        )
        tps = CAP.thermodynamics_params(p.params)
        a_max = FT(CAP.max_area(CAP.turbconv_params(p.params)))
        z = Fields.coordinate_field(Y.c).z
        ᶜlg_b = Fields.local_geometry_field(Y.c)
        Y0 = deepcopy(Y)
        @. Y.c.uₕ = CA.C12(Geometry.UVVector(FT(15), FT(5)), ᶜlg_b)
        @. Y.c.ρtke = Y.c.ρ * FT(1)
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.004) * exp(-z / FT(2000))
        @. Y.c.sgsʲs.:(1).ρa = Y.c.ρ * FT(0.69)
        @. Y.c.sgsʲs.:(1).q_tot = Y.c.ρq_tot / Y.c.ρ
        @. Y.c.sgsʲs.:(1).mse =
            TD.enthalpy(tps, FT(185), Y.c.sgsʲs.:(1).q_tot) +
            CAP.grav(p.params) * z
        CA.set_precomputed_quantities!(Y, p, FT(0))
        ρ1_over_ρ = Array(parent(p.precomputed.ᶜρʲs.:(1) ./ Y.c.ρ))
        @test maximum(ρ1_over_ρ) > 1 / a_max
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(1000))
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(2e-4))
        for _ in 1:3
            CA.step_edmf_and_env_turbulence!(Y, p, FT(0), FT(120))
            @test minimum(Array(parent(Y.c.ρ .- Y.c.sgsʲs.:(1).ρa))) > 0
            @test all(isfinite, Array(parent(Y.c.ρe_tot)))
            @test all(isfinite, Array(parent(Y.c.sgsʲs.:(1).mse)))
            @test all(isfinite, Array(parent(Y.f.sgsʲs.:(1).u₃)))
            @test minimum(Array(parent(Y.c.ρq_tot))) >= 0
        end

        # An empty draft without a surface mass-flux source keeps `ρa¹ = 0`,
        # and its scalars do not enter the grid-mean solves.
        copyto!(Y, Y0)
        @. Y.c.uₕ = CA.C12(Geometry.UVVector(FT(15), FT(5)), ᶜlg_b)
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.004) * exp(-z / FT(2000))
        @. Y.c.sgsʲs.:(1).ρa = FT(0)
        @. Y.c.sgsʲs.:(1).q_tot = Y.c.ρq_tot / Y.c.ρ
        CA.set_precomputed_quantities!(Y, p, FT(0))
        fill!(p.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
        Y_a = deepcopy(Y)
        Y_b = deepcopy(Y)
        @. Y_b.c.sgsʲs.:(1).mse += FT(3000)
        @. Y_b.c.sgsʲs.:(1).q_tot *= FT(1.5)
        @. Y_b.f.sgsʲs.:(1).u₃ += CA.C3(FT(50))
        p_a = deepcopy(p)
        p_b = deepcopy(p)
        CA.step_edmf_and_env_turbulence!(Y_a, p_a, FT(0), FT(120))
        CA.step_edmf_and_env_turbulence!(Y_b, p_b, FT(0), FT(120))
        @test all(iszero, Array(parent(Y_a.c.sgsʲs.:(1).ρa)))
        @test all(iszero, Array(parent(Y_b.c.sgsʲs.:(1).ρa)))
        for name in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
            @test Array(parent(getproperty(Y_a.c, name))) ==
                  Array(parent(getproperty(Y_b.c, name)))
        end
        if _is_cpu(Y.c)
            @test _alloc_check(CA.step_edmf_and_env_turbulence!, Y_a, p_a, FT(0), FT(60)) ==
                  0
            @test _alloc_check(CA.step_prognostic_tke!, Y_a, p_a, FT(60)) == 0
        end
    end

    @testset "Blended cloud-species energy flux and 1M updraft relaxation parity" begin
        FT = Float64
        # A layer well mixed in `(s_l, q_t)` keeps its energy for every blend
        # weight: the energy flux is `F_sl + (h_v + Φ) F_qt`, whatever the
        # cloud-species flux.
        coupler_sfc = CA.AtmosSurface(;
            flux_scheme = nothing,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT(300))),
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 10,
            z_max = FT(3000),
            turbconv_model = CA.EDOnlyEDMFX(),
            edmfx_model = CA.EDMFXModel(;
                sgs_diffusive_flux = true,
                scale_blending_method = CA.SmoothMinimumBlending(),
            ),
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = coupler_sfc,
            disable_surface_flux_tendency = false,
            sgs_quadrature = CA.SGSQuadrature(
                FT;
                distribution = CA.GaussianSGS(),
                quadrature_order = 3,
            ),
        )
        @test CA.blended_cloud_species_flux(Y, p)
        tps = CAP.thermodynamics_params(p.params)
        grav = FT(CAP.grav(p.params))
        z_c = vec(Array(parent(Fields.coordinate_field(Y.c).z)))
        nz = length(z_c)
        q_t = FT(0.012)
        q_l = @. FT(2e-4) * exp(-((z_c - FT(1500)) / FT(500))^2)
        cp_c = [TD.cp_m(tps, q_t, q_l[k], FT(0)) for k in 1:nz]
        h_lv(T) = TD.enthalpy_liquid(tps, T) - TD.enthalpy_vapor(tps, T)
        T_c = zeros(FT, nz)
        T_c[1] = FT(292)
        for k in 2:nz
            T_k = T_c[k - 1]
            for _ in 1:20
                hlv_f = (h_lv(T_c[k - 1]) + h_lv(T_k)) / 2
                T_k =
                    T_c[k - 1] -
                    (grav * (z_c[k] - z_c[k - 1]) + hlv_f * (q_l[k] - q_l[k - 1])) /
                    ((cp_c[k - 1] + cp_c[k]) / 2)
            end
            T_c[k] = T_k
        end
        ρ_c = vec(Array(parent(Y.c.ρ)))
        e_c = [
            ρ_c[k] * (TD.internal_energy(tps, T_c[k], q_t, q_l[k], FT(0)) + grav * z_c[k])
            for k in 1:nz
        ]
        @. Y.c.uₕ = CA.C12(FT(0), FT(0))
        @. Y.f.u₃ = CA.C3(FT(0))
        @. Y.c.ρtke = Y.c.ρ * FT(1)
        @. Y.c.ρq_tot = Y.c.ρ * q_t
        copyto!(parent(Y.c.ρq_lcl), ρ_c .* q_l)
        copyto!(parent(Y.c.ρe_tot), e_c)
        @. Y.c.ρq_icl = FT(0)
        @. Y.c.ρq_rai = FT(0)
        @. Y.c.ρq_sno = FT(0)
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_uₕ = CA.C3(FT(0)) ⊗ CA.C12(FT(0), FT(0))
        fill!(p.precomputed.ᶠK_h, FT(30))
        fill!(p.precomputed.ᶠK_u, FT(30))
        Y_mixed = deepcopy(Y)
        ql_after = map((FT(1e-3), FT(1e5))) do l_mix
            copyto!(Y, Y_mixed)
            fill!(p.precomputed.ᶜl_mix, l_mix)
            CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), FT(600))
            Δe = Array(parent(Y.c.ρe_tot)) .- e_c
            @test maximum(abs, Δe) < 1e-11 * maximum(abs, e_c)
            Array(parent(Y.c.ρq_lcl))
        end
        @test maximum(abs, ql_after[1] .- ql_after[2]) > FT(1e-3) * maximum(ρ_c .* q_l)

        # Updraft cloud relaxation reproduces the CloudMicrophysics rate,
        # including the evaporation bound `S ≥ -q/τ`.
        params = CA.ClimaAtmosParameters(
            FT;
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
        )
        tps1 = CAP.thermodynamics_params(params)
        mp = CAP.microphysics_1m_params(params)
        T_min_sgs = FT(CAP.T_min_sgs(params))
        p_air = FT(9e4)
        cases = (
            # (phase is liquid, T, q_vap / q_sat, q_lcl, q_icl)
            (true, FT(285), FT(1.03), FT(5e-4), FT(0)),
            (true, FT(285), FT(0.97), FT(5e-4), FT(0)),
            (true, FT(285), FT(0.6), FT(1e-6), FT(0)),
            (false, FT(245), FT(1.05), FT(0), FT(1e-5)),
            (false, FT(245), FT(0.5), FT(0), FT(1e-7)),
        )
        for (is_liq, T, s, q_lcl, q_icl) in cases
            ρ_dry = p_air / (FT(TD.Parameters.R_d(tps1)) * T)
            phase = is_liq ? TD.Liquid() : TD.Ice()
            q_sat = TD.q_vap_saturation(tps1, T, ρ_dry, phase)
            q_tot = s * q_sat + q_lcl + q_icl
            ρ = TD.air_density(tps1, T, p_air, q_tot, q_lcl, q_icl)
            for _ in 1:5
                q_sat = TD.q_vap_saturation(tps1, T, ρ, phase)
                q_tot = s * q_sat + q_lcl + q_icl
                ρ = TD.air_density(tps1, T, p_air, q_tot, q_lcl, q_icl)
            end
            @test T > T_min_sgs
            mse = TD.enthalpy(tps1, T, q_tot, q_lcl, q_icl)
            r_relax, q_eq = CA._updraft_1m_cloud_relaxation_cell(
                Val(is_liq), mp, tps1, T_min_sgs, FT(0.1), mse,
                q_tot, q_lcl, q_icl, FT(0), FT(0), FT(0), p_air,
                false,
            )
            micro = (; q_tot, q_lcl, q_icl, q_rai = FT(0), q_sno = FT(0))
            thermo = (; ρ, T, w = FT(0))
            procs = mp.processes
            S_cm, τ_cm = if is_liq
                (
                    CA.CMNe.conv_q_vap_to_q_lcl(
                        procs.cloud_liquid_formation, mp, tps1, micro, thermo,
                    ),
                    CA.CMNe.τ_vap_to_q_lcl(
                        procs.cloud_liquid_formation, mp, tps1, micro, thermo,
                    ),
                )
            else
                (
                    CA.CMNe.conv_q_vap_to_q_icl(
                        procs.cloud_ice_formation, mp, tps1, micro, thermo,
                    ),
                    CA.CMNe.τ_vap_to_q_icl(
                        procs.cloud_ice_formation, mp, tps1, micro, thermo,
                    ),
                )
            end
            q_self = is_liq ? q_lcl : q_icl
            @test r_relax * (q_eq - q_self) ≈ S_cm rtol = 1e-8 atol = 1e-18
            if S_cm != 0
                @test r_relax ≈ 1 / τ_cm rtol = 1e-12
                @test S_cm >= -q_self / τ_cm * (1 + 1e-12)
            end
        end
    end

    @testset "Column-conservative water repair & SlabOcean conservation" begin
        FT = Float64
        slab = CA.SurfaceConditions.SlabOceanTemperature{FT}(;
            depth_ocean = FT(50),
            ρ_ocean = FT(1025),
            cp_ocean = FT(3985),
            q_flux = false,
        )
        mo = CA.SurfaceConditions.MoninObukhov(; z0m = FT(1e-3), z0b = FT(1e-3))
        sfc_slab = CA.AtmosSurface(; flux_scheme = mo, temperature = slab)
        (; Y, p) = _build_sim(
            FT;
            z_elem = 8,
            z_max = FT(2000),
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_slab,
            disable_surface_flux_tendency = false,
        )
        ᶜJ = Fields.local_geometry_field(Y.c).J
        ᶠlg = Fields.local_geometry_field(Y.f)
        sfc_factor = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg))))[1]
        A_sfc = vec(Array(parent(@. _surface_area(ᶠlg))))[1]
        hcap = slab.ρ_ocean * slab.cp_ocean * slab.depth_ocean

        # Inject negative condensate and negative vapor in some levels
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.01)
        qt_host = Array(parent(Y.c.ρq_tot))
        qt_host[2] = FT(-1e-4)
        copyto!(parent(Y.c.ρq_tot), qt_host)
        ql_host = Array(parent(Y.c.ρq_lcl))
        ql_host[3] = FT(-5e-5)
        copyto!(parent(Y.c.ρq_lcl), ql_host)
        qi_host = Array(parent(Y.c.ρq_icl))
        qi_host[4] = FT(1e-4)
        copyto!(parent(Y.c.ρq_icl), qi_host)
        CA.set_precomputed_quantities!(Y, p, FT(0))

        ρd_before = Array(parent(Y.c.ρ .- Y.c.ρq_tot))
        qt_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        e_before = _col_sum(Y.c.ρe_tot, ᶜJ)

        CA.repair_column_water_conservatively!(Y, p)

        @test minimum(Array(parent(Y.c.ρq_lcl))) >= 0
        @test minimum(Array(parent(Y.c.ρq_icl))) >= 0
        @test minimum(
            Array(
                parent(
                    Y.c.ρq_tot .- Y.c.ρq_lcl .- Y.c.ρq_icl .- Y.c.ρq_rai .- Y.c.ρq_sno,
                ),
            ),
        ) >= -100 * eps(FT)
        @test maximum(abs.(Array(parent(Y.c.ρ .- Y.c.ρq_tot)) .- ρd_before)) < 100 * eps(FT)
        @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - qt_before) < 100 * eps(FT) * qt_before
        @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_before) < 100 * eps(FT) * abs(e_before)

        # Slab ocean water and energy conservation with vertical diffusion
        p_slab = _with_cache(
            p;
            atmos = CA.AtmosModel(
                p.atmos;
                vertical_diffusion = CA.DecayWithHeightDiffusion{FT}(;
                    disable_momentum_vertical_diffusion = false,
                    H = FT(1000),
                    D₀ = FT(10),
                ),
            ),
        )
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.01)
        @. Y.c.ρq_lcl = FT(0);
        @. Y.c.ρq_icl = FT(0);
        @. Y.c.ρq_rai = FT(0);
        @. Y.c.ρq_sno = FT(0)
        CA.set_precomputed_quantities!(Y, p_slab, FT(0))
        evap = FT(2e-4)
        shf = FT(150.0)
        @. p_slab.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(evap)
        @. p_slab.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(shf)
        @. p_slab.precomputed.surface_rain_flux = FT(-1e-4)
        @. p_slab.precomputed.surface_snow_flux = FT(0)
        @. p_slab.precomputed.col_integrated_precip_energy_tendency = FT(-50.0)

        w_tot_before =
            _col_sum(Y.c.ρq_tot, ᶜJ) + vec(Array(parent(Y.sfc.water)))[1] * A_sfc
        e_tot_before =
            _col_sum(Y.c.ρe_tot, ᶜJ) + hcap * vec(Array(parent(Y.sfc.T)))[1] * A_sfc
        Δt_s = FT(120)
        CA.step_vertical_diffusion_and_surface!(Y, p_slab, FT(0), Δt_s)
        CA._step_slab_ocean_turbulent!(Y, p_slab, Δt_s)
        CA._step_slab_ocean_precipitation!(Y, p_slab, Δt_s)
        # Turbulent water & heat exchange between atmos and slab cancels; slab also
        # receives prescribed P_liq and pet.
        w_tot_after =
            _col_sum(Y.c.ρq_tot, ᶜJ) + vec(Array(parent(Y.sfc.water)))[1] * A_sfc
        @test w_tot_after ≈ w_tot_before - Δt_s * FT(-1e-4) * A_sfc rtol = 1e-13
        e_tot_after =
            _col_sum(Y.c.ρe_tot, ᶜJ) + hcap * vec(Array(parent(Y.sfc.T)))[1] * A_sfc
        @test e_tot_after ≈ e_tot_before - Δt_s * FT(-50.0) * A_sfc rtol = 1e-13

        if _is_cpu(Y.c)
            @test _alloc_check(CA.repair_column_water_conservatively!, Y, p_slab) == 0
            @test _alloc_check(CA._step_slab_ocean_turbulent!, Y, p_slab, Δt_s) == 0
            @test _alloc_check(CA._step_slab_ocean_precipitation!, Y, p_slab, Δt_s) == 0
        end

        # End-to-end step_column_physics! on 1M + SlabOcean over non-unit
        # horizontal area and stretched vertical grid with active precip.
        ctx_e2e = ClimaComms.SingletonCommsContext()
        grid_e2e = CA.BoxGrid(
            FT;
            context = ctx_e2e,
            x_elem = 2,
            y_elem = 2,
            z_elem = 8,
            z_max = FT(12000),
            x_max = FT(100e3),
            y_max = FT(100e3),
            nh_poly = 2,
            z_stretch = true,
        )
        vdp_e2e = CAP.vert_diff_params(CA.ClimaAtmosParameters(FT))
        vd_e2e = CA.VerticalDiffusion{FT}(;
            disable_momentum_vertical_diffusion = false,
            C_E = vdp_e2e.C_E,
        )
        sim_e2e = _build_sim(
            FT;
            grid = grid_e2e,
            vertical_diffusion = vd_e2e,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_slab,
            disable_surface_flux_tendency = false,
        )
        Y_e2e, p_e2e = sim_e2e.Y, sim_e2e.p
        z_e2e = Fields.coordinate_field(Y_e2e.c).z
        @. Y_e2e.c.uₕ = CA.C12(FT(10), FT(0))
        @. Y_e2e.c.ρq_tot = Y_e2e.c.ρ * FT(0.012)
        @. Y_e2e.c.ρq_lcl = Y_e2e.c.ρ * FT(5e-4) * exp(-((z_e2e - FT(1200)) / FT(400))^2)
        @. Y_e2e.c.ρq_rai = Y_e2e.c.ρ * FT(1e-3) * exp(-(z_e2e / FT(1500))^2)
        @. Y_e2e.c.ρq_sno = Y_e2e.c.ρ * FT(5e-4) * exp(-((z_e2e - FT(500)) / FT(800))^2)
        @. Y_e2e.sfc.T = FT(302)
        CA.set_precomputed_quantities!(Y_e2e, p_e2e, FT(0))

        hs_e2e = Spaces.horizontal_space(axes(Y_e2e.c))
        _sfc_sum_e2e(f) = sum(Fields.Field(Fields.field_values(f), hs_e2e))
        w_e2e_before = sum(Y_e2e.c.ρq_tot) + _sfc_sum_e2e(Y_e2e.sfc.water)
        e_e2e_before = sum(Y_e2e.c.ρe_tot) + hcap * _sfc_sum_e2e(Y_e2e.sfc.T)
        ρd_e2e_before = sum(Y_e2e.c.ρ .- Y_e2e.c.ρq_tot)

        CA.step_column_physics!(Y_e2e, p_e2e, FT(0), FT(120))

        @test minimum(Array(parent(p_e2e.precomputed.surface_rain_flux))) < FT(-1e-6)
        @test sum(Y_e2e.c.ρ .- Y_e2e.c.ρq_tot) ≈ ρd_e2e_before rtol = 1e-13
        @test sum(Y_e2e.c.ρq_tot) + _sfc_sum_e2e(Y_e2e.sfc.water) ≈ w_e2e_before rtol =
            1e-13
        @test sum(Y_e2e.c.ρe_tot) + hcap * _sfc_sum_e2e(Y_e2e.sfc.T) ≈ e_e2e_before rtol =
            1e-13
    end

    @testset "3D terrain duplicate-node + dss! check" begin
        FT = Float64
        ctx = ClimaComms.SingletonCommsContext()
        topo = CA.CosineTopography{3, FT}(; h_max = FT(200), λ = FT(100e3))
        grid = CA.BoxGrid(
            FT;
            context = ctx,
            x_elem = 2,
            y_elem = 2,
            z_elem = 8,
            z_max = FT(3000),
            x_max = FT(100e3),
            y_max = FT(100e3),
            nh_poly = 2,
            topography = topo,
        )
        vdp = CAP.vert_diff_params(CA.ClimaAtmosParameters(FT))
        vd = CA.VerticalDiffusion{FT}(;
            disable_momentum_vertical_diffusion = false,
            C_E = vdp.C_E,
        )
        (; Y, p) = _build_sim(
            FT;
            grid,
            vertical_diffusion = vd,
            microphysics_model = CA.EquilibriumMicrophysics0M(),
            disable_surface_flux_tendency = true,
        )
        z = Fields.coordinate_field(Y.c).z
        @. Y.c.ρq_tot = Y.c.ρ * max(FT(0), FT(0.002) * (one(FT) - z / FT(3000)))
        @. Y.c.uₕ = CA.C12(FT(12), FT(4))
        CA.set_precomputed_quantities!(Y, p, FT(0))

        ᶜJ = Fields.local_geometry_field(Y.c).J
        # Global weighted integrals via ClimaCore sum(field)
        qt_before = sum(Y.c.ρq_tot)
        e_before = sum(Y.c.ρe_tot)
        ρd_before = sum(Y.c.ρ .- Y.c.ρq_tot)

        CA.step_column_physics!(Y, p, FT(0), FT(60))
        CA.dss!(Y, p, FT(0))

        @test maximum(abs, Array(parent(p.precomputed.surface_rain_flux))) == FT(0)
        @test sum(Y.c.ρq_tot) ≈ qt_before rtol = 1e-12
        @test sum(Y.c.ρe_tot) ≈ e_before rtol = 1e-12
        @test sum(Y.c.ρ .- Y.c.ρq_tot) ≈ ρd_before rtol = 1e-12
        # Verify element-boundary continuity: DSS after step_column_physics! is idempotent
        Y_copy = copy(Y)
        CA.dss!(Y_copy, p, FT(0))
        @test Array(parent(Y_copy.c.ρq_tot)) == Array(parent(Y.c.ρq_tot))
        @test Array(parent(Y_copy.c.ρe_tot)) == Array(parent(Y.c.ρe_tot))
    end

    @testset "PrognosticEDMFX CT3 flux complement, FCT isolation, and subcycling" begin
        FT = Float64
        tc_sub = CA.PrognosticEDMFX{1, true}(FT(0.05))
        edmf_ho = CA.EDMFXModel(;
            entr_model = CA.InvZEntrainment(),
            detr_model = CA.BuoyancyVelocityDetrainment(),
            sgs_mass_flux = true,
            sgs_diffusive_flux = true,
            nh_pressure = false,
            vertical_diffusion = true,
            scale_blending_method = CA.SmoothMinimumBlending(),
        )
        slab_sub = CA.SurfaceConditions.SlabOceanTemperature{FT}(;
            depth_ocean = FT(1),
            q_flux = false,
        )
        hcap_sub = slab_sub.ρ_ocean * slab_sub.cp_ocean * slab_sub.depth_ocean
        sfc_sub = CA.AtmosSurface(; temperature = slab_sub)
        sim_sub = _build_sim(
            FT;
            z_elem = 16,
            z_max = FT(4000),
            turbconv_model = tc_sub,
            edmfx_model = edmf_ho,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_sub,
            disable_surface_flux_tendency = false,
            dt = FT(150),
        )
        Y_s, p_s = sim_sub.Y, sim_sub.p
        z_c = Fields.coordinate_field(Y_s.c).z
        z_f = Fields.coordinate_field(Y_s.f).z
        ᶠlg_s = Fields.local_geometry_field(Y_s.f)
        tps_s = CAP.thermodynamics_params(p_s.params)

        p_pure = _with_cache(
            p_s;
            atmos = CA.AtmosModel(
                p_s.atmos;
                disable_surface_flux_tendency = true,
                turbconv = CA.AtmosTurbconv(;
                    turbconv_model = p_s.atmos.turbconv_model,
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

        # 1. `CT3` `p.scratch.ᶠF̃` complement (including `u_rel < 0`)
        Y_ct3 = deepcopy(Y_s)
        w_gm = FT(4.0)
        dz_s = vec(Array(parent(Fields.Δz_field(axes(Y_ct3.f)))))[2]
        Δt_ct3 = FT(20.0)
        q_prof_ct3 = @. FT(0.005) + FT(0.008) * exp(-z_c / FT(1500))
        @. Y_ct3.c.uₕ = CA.C12(FT(0), FT(0))
        @. Y_ct3.c.ρ = FT(1.0)
        @. Y_ct3.c.ρtke = FT(0)
        @. Y_ct3.c.sgsʲs.:(1).ρa = FT(0.1)
        @. Y_ct3.c.ρq_tot = Y_ct3.c.ρ * q_prof_ct3
        @. Y_ct3.c.sgsʲs.:(1).q_tot = q_prof_ct3
        @. Y_ct3.c.ρe_tot =
            Y_ct3.c.ρ * TD.total_energy(tps_s, FT(0), p_s.core.ᶜΦ, FT(300), q_prof_ct3)
        @. Y_ct3.c.ρq_lcl = FT(0)
        @. Y_ct3.c.ρq_icl = FT(0)
        @. Y_ct3.c.ρq_rai = FT(0)
        @. Y_ct3.c.ρq_sno = FT(0)
        @. Y_ct3.c.sgsʲs.:(1).q_lcl = FT(0)
        @. Y_ct3.c.sgsʲs.:(1).q_icl = FT(0)
        @. Y_ct3.c.sgsʲs.:(1).q_rai = FT(0)
        @. Y_ct3.c.sgsʲs.:(1).q_sno = FT(0)
        @. Y_ct3.f.sgsʲs.:(1).u₃ = ifelse(
            abs(z_f - dz_s) < FT(1),
            CA.C3(w_gm * dz_s + Δt_ct3 * w_gm^2 / 2),
            ifelse(
                (z_f > FT(0)) & (z_f < FT(4000)),
                Geometry.Covariant3Vector(Geometry.WVector(w_gm), ᶠlg_s),
                CA.C3(FT(0)),
            ),
        )
        @. p_pure.scratch.ᶠF̃ = ifelse(
            (z_f > FT(0)) & (z_f < FT(4000)),
            Geometry.Contravariant3Vector(Geometry.WVector(w_gm), ᶠlg_s),
            Geometry.Contravariant3Vector(Geometry.WVector(FT(0)), ᶠlg_s),
        )
        CA.set_precomputed_quantities!(Y_ct3, p_pure, FT(0))
        @. Y_ct3.c.sgsʲs.:(1).mse = p_pure.precomputed.ᶜh_tot - p_pure.precomputed.ᶜK
        CA.set_precomputed_quantities!(Y_ct3, p_pure, FT(0))
        fill!(p_pure.precomputed.ᶜentr_vel_scaleʲs.:(1), FT(0))
        fill!(p_pure.precomputed.ᶜentr_nonvel_rateʲs.:(1), FT(0))
        fill!(p_pure.precomputed.ᶜρ_diffʲs.:(1), FT(0))
        fill!(p_pure.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
        Y_neg = deepcopy(Y_ct3)

        CA.step_edmf_and_env_turbulence!(
            Y_ct3,
            p_pure,
            FT(0),
            Δt_ct3;
            ᶠF̃ = p_pure.scratch.ᶠF̃,
        )
        # `CT3` `ᶠF̃` cancels `JF1_full` so `JF1_rel` (`ᶠtemp_scalar_2`) is 0.
        @test maximum(abs.(Array(parent(Y_ct3.c.ρq_tot)) .- Array(parent(q_prof_ct3)))) <
              FT(1e-13)
        @test maximum(abs, Array(parent(p_pure.scratch.ᶠtemp_scalar_2))) < FT(1e-13)

        # Supply larger `ᶠF̃` so `JF1_rel < 0` (downward relative updraft flux)
        # and verify conservation.
        @. p_pure.scratch.ᶠF̃ = ifelse(
            (z_f > FT(0)) & (z_f < FT(4000)),
            Geometry.Contravariant3Vector(Geometry.WVector(FT(2.0) * w_gm), ᶠlg_s),
            Geometry.Contravariant3Vector(Geometry.WVector(FT(0)), ᶠlg_s),
        )
        ρqt_neg_pre = sum(Y_neg.c.ρq_tot)
        CA.step_edmf_and_env_turbulence!(
            Y_neg,
            p_pure,
            FT(0),
            Δt_ct3;
            ᶠF̃ = p_pure.scratch.ᶠF̃,
        )
        jf1_rel_arr = vec(Array(parent(p_pure.scratch.ᶠtemp_scalar_2)))
        @test minimum(jf1_rel_arr[3:(end - 2)]) < -FT(0.1)
        @test sum(Y_neg.c.ρq_tot) ≈ ρqt_neg_pre rtol = 1e-13

        # 2. Environment FCT isolation (`α_face_fv[2] == 0` on `q_tot` does not disable
        #    environment FCT on `η` at upper faces) + `:first_order` vs `:none` (centered)
        num_3rd = CA.AtmosNumerics(; edmfx_upwinding = :none)
        num_1st = CA.AtmosNumerics(; edmfx_upwinding = :first_order)
        p_3rd = _with_cache(
            p_pure;
            atmos = CA.AtmosModel(p_pure.atmos; numerics = num_3rd),
        )
        p_1st = _with_cache(
            p_pure;
            atmos = CA.AtmosModel(p_pure.atmos; numerics = num_1st),
        )
        Y_fct3 = deepcopy(Y_s)
        # Put a sharp surface-adjacent extremum in `q_tot` (forcing `α_face[2] = 0`)
        # and an elevated smooth θ perturbation aloft where `:third_order` differs
        # from `:first_order`
        qt_ext =
            @. ifelse(z_c < FT(300), FT(0.002), ifelse(z_c < FT(600), FT(0.012), FT(0.004)))
        T_pert = @. FT(290) + FT(4.0) * exp(-((z_c - FT(2200)) / FT(450))^2)
        @. Y_fct3.c.ρq_tot = Y_fct3.c.ρ * qt_ext
        @. Y_fct3.c.ρq_lcl = FT(0)
        @. Y_fct3.c.ρq_icl = FT(0)
        @. Y_fct3.c.ρq_rai = FT(0)
        @. Y_fct3.c.ρq_sno = FT(0)
        @. Y_fct3.c.ρe_tot =
            Y_fct3.c.ρ * TD.total_energy(tps_s, FT(0), p_s.core.ᶜΦ, T_pert, qt_ext)
        @. Y_fct3.c.sgsʲs.:(1).ρa = FT(0.08) * Y_fct3.c.ρ
        @. Y_fct3.c.sgsʲs.:(1).q_tot = qt_ext
        @. Y_fct3.c.sgsʲs.:(1).q_lcl = FT(0)
        @. Y_fct3.c.sgsʲs.:(1).q_icl = FT(0)
        @. Y_fct3.c.sgsʲs.:(1).q_rai = FT(0)
        @. Y_fct3.c.sgsʲs.:(1).q_sno = FT(0)
        @. Y_fct3.c.sgsʲs.:(1).mse = TD.enthalpy(tps_s, T_pert, qt_ext) + p_s.core.ᶜΦ
        @. Y_fct3.f.sgsʲs.:(1).u₃ = ifelse(
            (z_f > FT(0)) & (z_f < FT(4000)),
            Geometry.Covariant3Vector(Geometry.WVector(FT(6.0)), ᶠlg_s),
            CA.C3(FT(0)),
        )
        fill!(parent(p_3rd.scratch.ᶠF̃), FT(0))
        Y_fct1 = deepcopy(Y_fct3)
        CA.set_precomputed_quantities!(Y_fct3, p_3rd, FT(0))
        fill!(p_3rd.precomputed.ᶜentr_vel_scaleʲs.:(1), FT(0))
        fill!(p_3rd.precomputed.ᶜentr_nonvel_rateʲs.:(1), FT(0))
        fill!(p_3rd.precomputed.ᶜρ_diffʲs.:(1), FT(0))
        fill!(p_3rd.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
        CA.set_precomputed_quantities!(Y_fct1, p_1st, FT(0))
        fill!(p_1st.precomputed.ᶜentr_vel_scaleʲs.:(1), FT(0))
        fill!(p_1st.precomputed.ᶜentr_nonvel_rateʲs.:(1), FT(0))
        fill!(p_1st.precomputed.ᶜρ_diffʲs.:(1), FT(0))
        fill!(p_1st.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
        CA.step_edmf_and_env_turbulence!(Y_fct3, p_3rd, FT(0), FT(25))
        CA.step_edmf_and_env_turbulence!(Y_fct1, p_1st, FT(0), FT(25))
        ρe_diff_upper =
            maximum(
                abs.(
                    vec(Array(parent(Y_fct3.c.ρe_tot)))[6:14] .-
                    vec(Array(parent(Y_fct1.c.ρe_tot)))[6:14],
                ),
            )
        @test ρe_diff_upper > FT(1.0)
        @test minimum(Array(parent(Y_fct3.c.ρq_tot))) >= FT(0)
        @test minimum(Array(parent(Y_fct1.c.ρq_tot))) >= FT(0)

        # 3. Subcycled `step_column_physics!` at `Δt = 150 s` (`n_sub = 2`):
        #    exact dry-air, water, and energy + `SlabOcean` conservation and
        #    0 CPU allocations.
        @. Y_s.c.uₕ = CA.C12(FT(8), FT(2))
        @. Y_s.c.ρq_tot = Y_s.c.ρ * FT(0.013)
        @. Y_s.c.ρq_lcl =
            Y_s.c.ρ * FT(6e-4) * exp(-((z_c - FT(1200)) / FT(400))^2)
        @. Y_s.c.ρq_rai = Y_s.c.ρ * FT(1e-3) * exp(-(z_c / FT(1500))^2)
        @. Y_s.c.sgsʲs.:(1).ρa = FT(0.05) * Y_s.c.ρ
        @. Y_s.c.sgsʲs.:(1).q_tot = FT(0.014)
        @. Y_s.c.sgsʲs.:(1).q_lcl =
            FT(8e-4) * exp(-((z_c - FT(1200)) / FT(400))^2)
        @. Y_s.c.sgsʲs.:(1).q_rai = FT(5e-4) * exp(-(z_c / FT(1500))^2)
        @. Y_s.f.sgsʲs.:(1).u₃ = ifelse(
            (z_f > FT(0)) & (z_f < FT(4000)),
            Geometry.Covariant3Vector(Geometry.WVector(FT(2.5)), ᶠlg_s),
            CA.C3(FT(0)),
        )
        @. Y_s.sfc.T = FT(302)
        CA.set_precomputed_quantities!(Y_s, p_s, FT(0))
        @. Y_s.c.sgsʲs.:(1).mse = p_s.precomputed.ᶜh_tot - p_s.precomputed.ᶜK + FT(500)
        CA.set_precomputed_quantities!(Y_s, p_s, FT(0))
        fill!(parent(p_s.scratch.ᶠF̃), FT(0))

        A_sfc_s = vec(Array(parent(@. _surface_area(ᶠlg_s))))[1]
        _sfc_sum_s(f) = sum(Array(parent(f))) * A_sfc_s
        ρd_s_pre = sum(Y_s.c.ρ .- Y_s.c.ρq_tot)
        w_s_pre = sum(Y_s.c.ρq_tot) + _sfc_sum_s(Y_s.sfc.water)
        e_s_pre = sum(Y_s.c.ρe_tot) + hcap_sub * _sfc_sum_s(Y_s.sfc.T)
        Y_one = deepcopy(Y_s)
        Y_sub0 = deepcopy(Y_s)

        CA.step_column_physics!(Y_s, p_s, FT(0), FT(150); ᶠF̃ = p_s.scratch.ᶠF̃)

        @test minimum(Array(parent(p_s.precomputed.surface_rain_flux))) < FT(-1e-6)
        @test sum(Y_s.c.ρ .- Y_s.c.ρq_tot) ≈ ρd_s_pre rtol = 1e-13
        @test sum(Y_s.c.ρq_tot) + _sfc_sum_s(Y_s.sfc.water) ≈ w_s_pre rtol = 1e-13
        @test sum(Y_s.c.ρe_tot) + hcap_sub * _sfc_sum_s(Y_s.sfc.T) ≈ e_s_pre rtol =
            1e-13
        _step_col_with_F!(Y_, p_, t_, Δt_, ᶠF̃_) =
            CA.step_column_physics!(Y_, p_, t_, Δt_; ᶠF̃ = ᶠF̃_)
        if _is_cpu(Y_s.c.ρ)
            Y_alloc_s = deepcopy(Y_s)
            CA.set_precomputed_quantities!(Y_alloc_s, p_s, FT(0))
            @test _alloc_check(
                _step_col_with_F!, Y_alloc_s, p_s, FT(0), FT(150), p_s.scratch.ᶠF̃,
            ) == 0
        end

        # 4. `dt_physics_substep = 150` takes the same step in one substep: the
        #    state differs from the two-substep one and conserves water.
        num_one = CA.AtmosNumerics(; dt_physics_substep = 150)
        p_one = _with_cache(
            p_s;
            atmos = CA.AtmosModel(p_s.atmos; numerics = num_one),
        )
        CA.set_precomputed_quantities!(Y_one, p_one, FT(0))
        CA.step_column_physics!(
            Y_one,
            p_one,
            FT(0),
            FT(150);
            ᶠF̃ = p_one.scratch.ᶠF̃,
        )
        @test sum(Y_one.c.ρq_tot) + _sfc_sum_s(Y_one.sfc.water) ≈ w_s_pre rtol =
            1e-13
        @test Array(parent(Y_one.c.ρq_tot)) != Array(parent(Y_s.c.ρq_tot))

        # 5. Decoupled `dt_microphysics_substep` on both equal (`360 / 180`,
        #    `360 / 360`) and unequal (`270 / 180` -> `180 + 90 s`) intervals:
        #    conserves total water and energy, stores exact time-weighted
        #    step-mean surface precipitation and turbulent fluxes matching
        #    `ΔY.sfc`, and allocates zero bytes on CPU.
        for (Δt_dm, dt_micro) in
            ((FT(360), FT(180)), (FT(360), FT(360)), (FT(270), FT(180)))
            Y_dm = deepcopy(Y_sub0)
            num_dm = CA.AtmosNumerics(;
                dt_physics_substep = FT(90),
                dt_microphysics_substep = dt_micro,
            )
            p_dm = _with_cache(
                p_s;
                atmos = CA.AtmosModel(p_s.atmos; numerics = num_dm),
            )
            CA.set_precomputed_quantities!(Y_dm, p_dm, FT(0))
            CA.step_column_physics!(
                Y_dm, p_dm, FT(0), Δt_dm; ᶠF̃ = p_dm.scratch.ᶠF̃,
            )
            @test sum(Y_dm.c.ρq_tot) + _sfc_sum_s(Y_dm.sfc.water) ≈ w_s_pre rtol =
                1e-13
            @test sum(Y_dm.c.ρe_tot) + hcap_sub * _sfc_sum_s(Y_dm.sfc.T) ≈
                  e_s_pre rtol = 1e-13
            @test minimum(Array(parent(p_dm.precomputed.surface_rain_flux))) <
                  FT(-1e-6)
            sfc_lg_dm = Fields.local_geometry_field(p_dm.precomputed.sfc_conditions)
            q_flux_h = @. CA._surface_c3_to_horizontal_flux(
                p_dm.precomputed.sfc_conditions.ρ_flux_q_tot, sfc_lg_dm,
            )
            h_flux_h = @. CA._surface_c3_to_horizontal_flux(
                p_dm.precomputed.sfc_conditions.ρ_flux_h_tot, sfc_lg_dm,
            )
            exp_Δw = @. -Δt_dm * (
                q_flux_h +
                p_dm.precomputed.surface_rain_flux +
                p_dm.precomputed.surface_snow_flux
            )
            exp_ΔT = @. -Δt_dm * (
                h_flux_h + p_dm.precomputed.col_integrated_precip_energy_tendency
            ) / hcap_sub
            @test Array(parent(Y_dm.sfc.water)) .-
                  Array(parent(Y_sub0.sfc.water)) ≈ Array(parent(exp_Δw)) rtol =
                1e-12
            @test Array(parent(Y_dm.sfc.T)) .- Array(parent(Y_sub0.sfc.T)) ≈
                  Array(parent(exp_ΔT)) rtol = 1e-12
            if _is_cpu(Y_dm.c.ρ)
                Y_dm_alloc = deepcopy(Y_sub0)
                CA.set_precomputed_quantities!(Y_dm_alloc, p_dm, FT(0))
                @test _alloc_check(
                    _step_col_with_F!,
                    Y_dm_alloc,
                    p_dm,
                    FT(0),
                    Δt_dm,
                    p_dm.scratch.ᶠF̃,
                ) == 0
            end
        end
    end

    @testset "Physical-component momentum diffusion and vertical Smagorinsky stress" begin
        FT = Float64
        ctx = ClimaComms.SingletonCommsContext()
        vdp = CAP.vert_diff_params(CA.ClimaAtmosParameters(FT))
        vd = CA.VerticalDiffusion{FT}(;
            disable_momentum_vertical_diffusion = false,
            C_E = vdp.C_E,
        )
        # Physical horizontal velocity at centers, as in `ᶜu`.
        _physical_uv(Y) = @. Geometry.UVVector(Y.c.uₕ) +
           Geometry.UVVector(CA.ᶜinterp(Y.f.u₃))

        # 1. Flat column: the physical-component solve equals the scalar
        # backward-Euler solve of the covariant components.
        (; Y, p) = _build_sim(
            FT;
            z_elem = 12,
            z_max = FT(3000),
            vertical_diffusion = vd,
            microphysics_model = CA.DryModel(),
        )
        zc = Fields.coordinate_field(Y.c).z
        @. Y.c.uₕ = CA.C12(FT(10) * exp(-zc / FT(800)), FT(-3) + zc / FT(1000))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        Δt = FT(600)
        ρ_col = vec(Array(parent(Y.c.ρ)))
        J_col = vec(Array(parent(Fields.local_geometry_field(Y.c).J)))
        ᶜK = CA.ᶜcompute_eddy_diffusivity_coefficient(
            Y.c.uₕ, p.precomputed.ᶜp, vd,
        )
        ᶠρK = @. CA.ᶠinterp(Y.c.ρ) / CA.ᶠinterp(1 / max(ᶜK, eps(FT)))
        ᶠlg = Fields.local_geometry_field(Y.f)
        G = vec(Array(parent(@. CA.vertical_face_conductance(ᶠlg, ᶠρK))))
        _uc(Y, c) = vec(Array(parent(getproperty(Y.c.uₕ.components.data, c))))
        u_old = (_uc(Y, 1), _uc(Y, 2))
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), Δt)
        nz = length(ρ_col)
        A = zeros(FT, nz, nz)
        for k in 1:nz
            A[k, k] = J_col[k] * ρ_col[k]
            if k < nz
                A[k, k] += Δt * G[k + 1]
                A[k, k + 1] = -Δt * G[k + 1]
            end
            if k > 1
                A[k, k] += Δt * G[k]
                A[k, k - 1] = -Δt * G[k]
            end
        end
        for c in 1:2
            ref = A \ (J_col .* ρ_col .* u_old[c])
            @test _uc(Y, c) ≈ ref rtol = 1e-12
        end
        @test maximum(abs, _uc(Y, 1) .- u_old[1]) > FT(1e-3)

        # 2. Terrain: a height-independent physical wind with a sloped `w`
        # profile is a fixed point of momentum diffusion, although `u₁`
        # varies with height through `w ∂z/∂ξ¹`.
        topo = CA.CosineTopography{3, FT}(; h_max = FT(600), λ = FT(20e3))
        grid_topo = CA.BoxGrid(
            FT;
            context = ctx,
            x_elem = 2,
            y_elem = 2,
            z_elem = 10,
            z_max = FT(3000),
            x_max = FT(20e3),
            y_max = FT(20e3),
            nh_poly = 2,
            topography = topo,
        )
        (; Y, p) = _build_sim(
            FT;
            grid = grid_topo,
            vertical_diffusion = vd,
            microphysics_model = CA.DryModel(),
        )
        # The state is set after the cache update, which would reset the
        # bottom-face `u₃` to the kinematic boundary condition.
        CA.set_precomputed_quantities!(Y, p, FT(0))
        zf = Fields.coordinate_field(Y.f).z
        @. Y.f.u₃ = CA.C3(Geometry.WVector(FT(2) * sin(FT(π) * zf / FT(3000))))
        uv_0 = Geometry.UVVector(FT(10), FT(-4))
        ᶜuv_w = @. Geometry.UVVector(CA.ᶜinterp(Y.f.u₃))
        ᶜuv_h = ᶜuv_w .* (-1) .+ Ref(uv_0)
        @. Y.c.uₕ = CA.C12(ᶜuv_h)
        u₁_0 = Array(parent(Y.c.uₕ.components.data.:1))
        u₃_0 = Array(parent(Y.f.u₃))
        @test maximum(u₁_0) - minimum(u₁_0) > FT(0.1)
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), FT(600))
        uv = _physical_uv(Y)
        @test maximum(abs, Array(parent(uv.components.data.:1)) .- FT(10)) <
              FT(1e-10)
        @test maximum(abs, Array(parent(uv.components.data.:2)) .+ FT(4)) <
              FT(1e-10)
        @test Array(parent(Y.f.u₃)) == u₃_0

        # Column momentum of the physical wind is conserved on slopes.
        zc = Fields.coordinate_field(Y.c).z
        @. Y.c.uₕ = CA.C12(
            Geometry.UVVector(FT(8) * exp(-zc / FT(700)), FT(2)) - ᶜuv_w,
        )
        ᶜJ = Fields.local_geometry_field(Y.c).J
        ρJ = @. Y.c.ρ * ᶜJ
        mom_0 = sum(Array(parent(ρJ .* _physical_uv(Y).components.data.:1)))
        uv_before = Array(parent(_physical_uv(Y).components.data.:1))
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), FT(600))
        uv_after = Array(parent(_physical_uv(Y).components.data.:1))
        @test maximum(abs, uv_after .- uv_before) > FT(1e-2)
        @test sum(Array(parent(ρJ)) .* uv_after) ≈ mom_0 rtol = 1e-12
        if _is_cpu(Y.c)
            @test _alloc_check(
                CA.step_vertical_diffusion_and_surface!, Y, p, FT(0), FT(60),
            ) == 0
        end

        # 3. Vertical Smagorinsky-Lilly on a flat box: the implicit column
        # solve plus the explicit remainder equals the full stress operator.
        L = FT(4e3)
        H = FT(1e3)
        grid_box = CA.BoxGrid(
            FT;
            context = ctx,
            x_elem = 2,
            y_elem = 2,
            z_elem = 16,
            z_max = H,
            x_max = L,
            y_max = L,
            nh_poly = 3,
        )
        smag = CA.SmagorinskyLilly(; axes = :UVW)
        (; Y, p) = _build_sim(
            FT;
            grid = grid_box,
            smagorinsky_lilly = smag,
            microphysics_model = CA.DryModel(),
        )
        cc = Fields.coordinate_field(Y.c)
        cf = Fields.coordinate_field(Y.f)
        kx = 2 * FT(π) / L
        @. Y.c.uₕ = CA.C12(
            Geometry.UVVector(
                FT(5) + FT(20) * sin(FT(π) * cc.z / H) * cos(kx * cc.y),
                FT(-10) * cos(FT(π) * cc.z / H) * sin(kx * cc.x),
            ),
        )
        @. Y.f.u₃ = CA.C3(
            Geometry.WVector(
                FT(3) * sin(FT(π) * cf.z / H) * cos(kx * cf.x) *
                (FT(1) + FT(0.5) * sin(kx * cf.y)),
            ),
        )
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @test maximum(Array(parent(p.precomputed.ᶜνₜ_v))) > 0

        ᶠρ = @. CA.ᶠinterp(Y.c.ρ)
        ᶜτ_smag = @. -2 * p.precomputed.ᶜνₜ_v * p.precomputed.ᶜS
        ᶠτ_smag = @. -2 * CA.ᶠinterp(p.precomputed.ᶜνₜ_v) * p.precomputed.ᶠS
        ᶜuₕₜ_full = @. -CA.C12(CA.ᶜdivᵥ(ᶠρ * ᶠτ_smag) / Y.c.ρ)
        ᶠu₃ₜ_full = @. -CA.C3(CA.ᶠdiffdivᵥ_u₃(Y.c.ρ * ᶜτ_smag) / ᶠρ)
        Yₜ_expl = zero(Y)
        CA.vertical_smagorinsky_lilly_explicit_tendency!(
            Yₜ_expl, Y, p, FT(0), smag,
        )
        # Backward Euler differs from the operator by O(Δt ‖L‖) ≈ 2e-5 here.
        Δt_s = FT(1e-4)
        Y_impl = copy(Y)
        CA.step_vertical_diffusion_and_surface!(Y_impl, p, FT(0), Δt_s)

        for (full, expl, new, old) in (
            (ᶜuₕₜ_full, Yₜ_expl.c.uₕ, Y_impl.c.uₕ, Y.c.uₕ),
            (ᶠu₃ₜ_full, Yₜ_expl.f.u₃, Y_impl.f.u₃, Y.f.u₃),
        )
            ref = Array(parent(full))
            split =
                Array(parent(expl)) .+
                (Array(parent(new)) .- Array(parent(old))) ./ Δt_s
            scale = maximum(abs, ref)
            @test scale > 0
            @test maximum(abs, split .- ref) < FT(1e-4) * scale
        end
        # The explicit cross term `∂_z(ρνₜ∇ₕw)` matters in `uₕ`, and the
        # explicit remainder vanishes in `u₃` on flat coordinates.
        @test maximum(abs, Array(parent(Yₜ_expl.c.uₕ))) >
              FT(1e-2) * maximum(abs, Array(parent(ᶜuₕₜ_full)))
        @test maximum(abs, Array(parent(Yₜ_expl.f.u₃))) <
              FT(1e-12) * maximum(abs, Array(parent(ᶠu₃ₜ_full)))
        if _is_cpu(Y.c)
            @test _alloc_check(
                CA.step_vertical_diffusion_and_surface!, Y, p, FT(0), Δt_s,
            ) == 0
        end
    end

    @testset "DryModel column physics step" begin
        FT = Float64
        mo = CA.SurfaceConditions.MoninObukhov(; z0m = FT(1e-3), z0b = FT(1e-3))
        sfc_dry = CA.AtmosSurface(;
            flux_scheme = mo,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT(300))),
        )
        vd_dry = CA.VerticalDiffusion{FT}(;
            disable_momentum_vertical_diffusion = false,
            C_E = CAP.vert_diff_params(CA.ClimaAtmosParameters(FT)).C_E,
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 12,
            z_max = FT(3000),
            vertical_diffusion = vd_dry,
            microphysics_model = CA.DryModel(),
            surface_setup = sfc_dry,
            disable_surface_flux_tendency = false,
            dt = FT(60),
        )
        ᶜJ = Fields.local_geometry_field(Y.c).J
        @. Y.c.uₕ = CA.C12(FT(10), FT(-5))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        mass_0 = _col_sum(Y.c.ρ, ᶜJ)
        uₕ_0 = Array(parent(Y.c.uₕ))

        CA.step_column_physics!(Y, p, FT(0), FT(60))

        @test all(isfinite, Array(parent(Y.c.ρ)))
        @test all(isfinite, Array(parent(Y.c.ρe_tot)))
        @test all(isfinite, Array(parent(Y.c.uₕ)))
        @test _col_sum(Y.c.ρ, ᶜJ) ≈ mass_0 rtol = 10 * eps(FT)
        # Surface drag changes the horizontal wind.
        @test Array(parent(Y.c.uₕ)) != uₕ_0
        @test all(iszero, Array(parent(p.precomputed.surface_rain_flux)))
        @test all(iszero, Array(parent(p.precomputed.surface_snow_flux)))
    end

    @testset "advection_test freezes all velocities" begin
        FT = Float64
        params_ref = CA.ClimaAtmosParameters(FT)
        mo = CA.SurfaceConditions.MoninObukhov(; z0m = FT(1e-3), z0b = FT(1e-3))
        sfc_adv = CA.AtmosSurface(;
            flux_scheme = mo,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT(300))),
        )
        vd = CA.VerticalDiffusion{FT}(;
            disable_momentum_vertical_diffusion = false,
            C_E = CAP.vert_diff_params(params_ref).C_E,
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 12,
            z_max = FT(3000),
            vertical_diffusion = vd,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_adv,
            disable_surface_flux_tendency = false,
            advection_test = true,
            dt = FT(60),
        )
        zc = Fields.coordinate_field(Y.c).z
        zf = Fields.coordinate_field(Y.f).z
        @. Y.c.uₕ = CA.C12(FT(10), FT(-5))
        @. Y.f.u₃ = CA.C3(FT(0.2) * sin(FT(π) * zf / FT(3000)))
        @. Y.c.ρq_tot = Y.c.ρ * (FT(0.005) + FT(0.006) * exp(-zc / FT(1000)))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        uₕ_0 = copy(Array(parent(Y.c.uₕ)))
        u3_0 = copy(Array(parent(Y.f.u₃)))
        qt_0 = copy(Array(parent(Y.c.ρq_tot)))

        CA.step_column_physics!(Y, p, FT(0), FT(60))

        @test Array(parent(Y.c.uₕ)) == uₕ_0
        @test Array(parent(Y.f.u₃)) == u3_0
        @test Array(parent(Y.c.ρq_tot)) != qt_0

        tc = CA.PrognosticEDMFX{1, true}(FT(0.05))
        edmfx = CA.EDMFXModel(;
            entr_model = CA.InvZEntrainment(),
            detr_model = CA.BuoyancyVelocityDetrainment(),
            sgs_mass_flux = true,
            sgs_diffusive_flux = true,
            nh_pressure = true,
            vertical_diffusion = true,
            filter = true,
            scale_blending_method = CA.SmoothMinimumBlending(),
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 12,
            z_max = FT(3000),
            turbconv_model = tc,
            edmfx_model = edmfx,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_adv,
            disable_surface_flux_tendency = false,
            advection_test = true,
            dt = FT(60),
        )
        zc_ed = Fields.coordinate_field(Y.c).z
        zf_ed = Fields.coordinate_field(Y.f).z
        @. Y.c.uₕ = CA.C12(FT(8), FT(-4))
        @. Y.f.u₃ = CA.C3(FT(0.15) * sin(FT(π) * zf_ed / FT(3000)))
        @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(1.5) * sin(FT(π) * zf_ed / FT(3000)))
        @. Y.c.sgsʲs.:(1).ρa = FT(0.04) * Y.c.ρ
        @. Y.c.sgsʲs.:(1).q_tot = FT(0.012) * exp(-zc_ed / FT(2000))
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.008) * exp(-zc_ed / FT(2000))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. Y.c.sgsʲs.:(1).mse = p.precomputed.ᶜh_tot + FT(400)
        CA.set_precomputed_quantities!(Y, p, FT(0))
        uₕ_ed0 = copy(Array(parent(Y.c.uₕ)))
        u3_ed0 = copy(Array(parent(Y.f.u₃)))
        u3_up0 = copy(Array(parent(Y.f.sgsʲs.:(1).u₃)))
        ρa_ed0 = copy(Array(parent(Y.c.sgsʲs.:(1).ρa)))

        CA.step_column_physics!(Y, p, FT(0), FT(60))

        @test Array(parent(Y.c.uₕ)) == uₕ_ed0
        @test Array(parent(Y.f.u₃)) == u3_ed0
        @test Array(parent(Y.f.sgsʲs.:(1).u₃)) == u3_up0
        @test Array(parent(Y.c.sgsʲs.:(1).ρa)) != ρa_ed0
        @test all(isfinite, Array(parent(Y.c.ρ)))
        @test all(isfinite, Array(parent(Y.c.ρe_tot)))
    end
end  # @testset "Column Physics Step: EDMF Terrain, Momentum, and Dry"

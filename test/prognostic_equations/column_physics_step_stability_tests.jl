#=
julia --project=.buildkite
using Revise; include("test/prognostic_equations/column_physics_step_stability_tests.jl")
=#
include("column_physics_step_helpers.jl")

@testset "Column Physics Step: EDMF Consistency and Stability" begin
    @testset "Unified two-stream EDMF consistency (UpdraftTracerAdvection, draft-free, 0 allocs)" begin
        FT = Float64

        # 1. Full `UpdraftTracerAdvection` column run (`dt = 120 s`,
        #    `dt_physics_substep = 90 s` giving `2 × 60 s` substeps,
        #    `w_gm = -0.2 sin`, `w¹ = 1 m/s`):
        #    mass-flux draft advection + unified two-stream grid-mean transport
        #    keep draft-only total water out of the dry environment while
        #    conserving column water, dry air, and energy.
        adv_cfg = CA.AtmosConfig(
            Dict(
                "FLOAT_TYPE" => "Float64",
                "initial_condition" => "UpdraftTracerAdvection",
                "turbconv" => "prognostic_edmfx",
                "advection_test" => true,
                "edmfx_sgs_mass_flux" => true,
                "microphysics_model" => "0M",
                "config" => "column",
                "z_max" => 4200.0,
                "z_elem" => 70,
                "z_stretch" => false,
                "dt" => "120secs",
                "t_end" => "1200secs",
                "dt_save_state_to_disk" => "Inf",
                "ode_algo" => "ARS222",
                "toml" => [
                    joinpath(
                        pkgdir(CA),
                        "toml",
                        "prognostic_edmfx_advection.toml",
                    ),
                ],
                "output_dir" => mktempdir(),
                "output_default_diagnostics" => false,
                "diagnostics" => Any[],
            );
            job_id = "adv_consistency_test",
        )
        adv_sim = CA.get_simulation(adv_cfg)
        adv_sol = adv_sim.integrator
        Y_adv = adv_sol.u
        @test CA._unifies_edmf_vertical_transport(adv_sol.p, adv_sol.cache)
        qt0_sum = sum(Y_adv.c.ρq_tot)
        ρd0_sum = sum(Y_adv.c.ρ .- Y_adv.c.ρq_tot)
        ρe0_sum = sum(Y_adv.c.ρe_tot)

        CA.CTS.step!(adv_sol)
        env_leak_120 =
            sum(abs.(Y_adv.c.ρq_tot .- Y_adv.c.sgsʲs.:(1).ρa .* Y_adv.c.sgsʲs.:(1).q_tot)) /
            qt0_sum
        @test env_leak_120 < 1e-10
        for _ in 2:10
            CA.CTS.step!(adv_sol)
        end
        env_leak_1200 =
            sum(abs.(Y_adv.c.ρq_tot .- Y_adv.c.sgsʲs.:(1).ρa .* Y_adv.c.sgsʲs.:(1).q_tot)) /
            qt0_sum
        @test env_leak_1200 < 1e-3
        @test sum(Y_adv.c.ρq_tot) ≈ qt0_sum rtol = 1e-12
        @test sum(Y_adv.c.ρ .- Y_adv.c.ρq_tot) ≈ ρd0_sum rtol = 1e-12
        @test sum(Y_adv.c.ρe_tot) ≈ ρe0_sum rtol = 1e-12

        # 2. Draft-free (`a¹ = 0`) isothermal hydrostatic column with non-uniform
        #    `q_tot` and nonzero `ᶠF̃` under `advance_gm_flux = true`: density
        #    matches exact `ρ_adv = ρ - Δt ᶜadvdivᵥ(ᶠF̃)` and temperature stays
        #    isothermal while conserving water, dry air, and energy.
        tc_u = CA.PrognosticEDMFX{1, true}(FT(0.05))
        edmfx_u = CA.EDMFXModel(;
            entr_model = CA.InvZEntrainment(),
            detr_model = CA.BuoyancyVelocityDetrainment(),
            sgs_mass_flux = true,
            sgs_diffusive_flux = false,
            nh_pressure = false,
            vertical_diffusion = false,
            scale_blending_method = CA.SmoothMinimumBlending(),
            updraft_picard_rounds = 0,
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 16,
            z_max = FT(4000),
            turbconv_model = tc_u,
            edmfx_model = edmfx_u,
            microphysics_model = CA.EquilibriumMicrophysics0M(),
            disable_surface_flux_tendency = true,
            dt = FT(60),
        )
        tps_u = CAP.thermodynamics_params(p.params)
        z_c_u = Fields.coordinate_field(Y.c).z
        z_f_u = Fields.coordinate_field(Y.f).z
        ᶠlg_u = Fields.local_geometry_field(Y.f)
        T_iso_u = FT(295)
        qt_prof_u = @. FT(0.004) + FT(0.006) * exp(-z_c_u / FT(1500))
        @. Y.c.uₕ = CA.C12(FT(0), FT(0))
        @. Y.f.u₃ = CA.C3(FT(0))
        @. Y.c.ρq_tot = Y.c.ρ * qt_prof_u
        @. Y.c.ρe_tot =
            Y.c.ρ * TD.total_energy(tps_u, FT(0), p.core.ᶜΦ, T_iso_u, qt_prof_u)
        @. Y.c.sgsʲs.:(1).ρa = FT(0)
        @. Y.c.sgsʲs.:(1).q_tot = FT(0)
        @. Y.c.sgsʲs.:(1).mse =
            TD.enthalpy(tps_u, T_iso_u, qt_prof_u) + p.core.ᶜΦ
        @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(0))
        CA.set_precomputed_quantities!(Y, p, FT(0))
        fill!(p.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
        ᶠF̃_u = similar(p.scratch.ᶠF̃)
        @. ᶠF̃_u = ifelse(
            (z_f_u > FT(0)) & (z_f_u < FT(4000)),
            Geometry.Contravariant3Vector(
                Geometry.WVector(FT(0.25) * sin(FT(π) * z_f_u / FT(4000))),
                ᶠlg_u,
            ),
            Geometry.Contravariant3Vector(Geometry.WVector(FT(0)), ᶠlg_u),
        )
        Δt_u = FT(60)
        ᶜρ_adv_ref = @. Y.c.ρ - Δt_u * CA.ᶜadvdivᵥ(ᶠF̃_u)
        qt_u_pre = sum(Y.c.ρq_tot)
        ρd_u_pre = sum(Y.c.ρ .- Y.c.ρq_tot)
        ρs_u_pre = sum(Y.c.ρe_tot .- Y.c.ρ .* p.core.ᶜΦ)
        CA.step_edmf_and_env_turbulence!(
            Y, p, FT(0), Δt_u; ᶠF̃ = ᶠF̃_u, advance_gm_flux = true,
        )
        @test maximum(abs.(Array(parent(Y.c.ρ)) .- Array(parent(ᶜρ_adv_ref)))) <
              1e-12 * maximum(Array(parent(ᶜρ_adv_ref)))
        @test sum(Y.c.ρq_tot) ≈ qt_u_pre rtol = 1e-12
        @test sum(Y.c.ρ .- Y.c.ρq_tot) ≈ ρd_u_pre rtol = 1e-12
        @test sum(Y.c.ρe_tot .- Y.c.ρ .* p.core.ᶜΦ) ≈ ρs_u_pre rtol = 1e-12
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @test maximum(abs.(Array(parent(p.precomputed.ᶜT)) .- T_iso_u)) < FT(0.05)

        if _is_cpu(Y.c)
            _step_edmf_gm_alloc(Y_, p_, Δt_, ᶠF̃_) =
                CA.step_edmf_and_env_turbulence!(
                    Y_, p_, FT(0), Δt_; ᶠF̃ = ᶠF̃_, advance_gm_flux = true,
                )
            @test _alloc_check(_step_edmf_gm_alloc, Y, p, Δt_u, ᶠF̃_u) == 0
            _step_vt_skip_alloc(Y_, p_, Δt_, cache_) =
                CA.step_vertical_scalar_transport!(
                    Y_, p_, Δt_, cache_; skip_edmf_scalars = true,
                )
            @test _alloc_check(
                _step_vt_skip_alloc,
                adv_sol.u,
                adv_sol.p,
                FT(120),
                adv_sol.cache,
            ) == 0
        end

        # 3. Resting column (F̃ = 0), active updraft (F¹ > 0), uniform total
        #    enthalpy η¹ = η⁰ = H under `advance_gm_flux = true` with both
        #    `:vanleer_limiter` and `:third_order`: zero spurious F¹ Δ(ψ)
        #    energy flux, energy stays invariant, and `advance_gm_flux = true`
        #    with F̃ = 0 matches `advance_gm_flux = false` to machine precision.
        nz_e = 10
        dev_e = ClimaComms.device(ClimaComms.SingletonCommsContext())
        dom_e = Domains.IntervalDomain(
            Geometry.ZPoint(zero(FT)),
            Geometry.ZPoint(FT(250 * nz_e));
            boundary_names = (:bottom, :top),
        )
        cspace_e = Spaces.CenterFiniteDifferenceSpace(
            Topologies.IntervalTopology(dev_e, Meshes.IntervalMesh(dom_e; nelems = nz_e)),
        )
        fspace_e = Spaces.FaceFiniteDifferenceSpace(cspace_e)
        ᶜJ_e = Fields.local_geometry_field(cspace_e).J
        ᶜρa0_e = fill(FT(0.95), cspace_e)
        ᶠJF1_e = Fields.zeros(FT, fspace_e)
        ᶠJF0_e = Fields.zeros(FT, fspace_e)
        ᶠzero_e = Fields.zeros(FT, fspace_e)
        JF1_vec = vcat(zero(FT), fill(FT(0.05), nz_e - 1), zero(FT))
        copyto!(parent(ᶠJF1_e), JF1_vec)
        copyto!(parent(ᶠJF0_e), -JF1_vec)
        H_e = FT(3.0e5)
        psi_vec = [FT(9.81) * FT(250) * (k - FT(0.5)) + FT(8.5e4) for k in 1:nz_e]
        ᶜpsi_e = Fields.zeros(FT, cspace_e)
        copyto!(parent(ᶜpsi_e), psi_vec)
        ᶜη_const_e = fill(H_e, cspace_e)
        ᶜs_from_const_e = @. ᶜη_const_e - ᶜpsi_e
        ᶜs_const_e = fill(FT(2.1e5), cspace_e)
        ᶜη_iso_e = @. ᶜs_const_e + ᶜpsi_e
        ᶠA_out_e = Fields.zeros(FT, fspace_e)
        for gm_order in (CA._EnvThirdOrderFCT(), CA._EnvThirdOrder())
            # F̃ = 0, F¹ > 0, uniform η⁰: anti-diffusive flux vanishes identically.
            DataLayouts.foreach_column(
                ᶠA_out_e, ᶜη_const_e, ᶜs_from_const_e, ᶠJF0_e, ᶜρa0_e, ᶜJ_e, ᶜpsi_e, ᶠJF1_e,
            ) do A_c, η_c, s_c, JF0_c, ρa0_c, J_c, psi_c, JF1_c
                CA._compute_edmf_environment_fct_flux!(
                    A_c, gm_order, Val(false), Val(true),
                    η_c, s_c, JF0_c, ρa0_c, J_c, FT(60), psi_c, JF1_c, η_c,
                )
            end
            @test all(iszero, Array(parent(ᶠA_out_e)))
            # F¹ = 0, F̃ ≠ 0, uniform s⁰ = η⁰ - ψ: anti-diffusive flux vanishes.
            DataLayouts.foreach_column(
                ᶠA_out_e, ᶜη_iso_e, ᶜs_const_e, ᶠJF1_e, ᶜρa0_e, ᶜJ_e, ᶜpsi_e, ᶠzero_e,
            ) do A_c, η_c, s_c, JF0_c, ρa0_c, J_c, psi_c, JF1_c
                CA._compute_edmf_environment_fct_flux!(
                    A_c, gm_order, Val(false), Val(true),
                    η_c, s_c, JF0_c, ρa0_c, J_c, FT(60), psi_c, JF1_c, η_c,
                )
            end
            @test maximum(abs, Array(parent(ᶠA_out_e))) <= 10 * eps(FT) * H_e
        end

        for gm_upw in (:vanleer_limiter, :third_order)
            (; Y, p) = _build_sim(
                FT;
                z_elem = 12,
                z_max = FT(3000),
                turbconv_model = tc_u,
                edmfx_model = edmfx_u,
                microphysics_model = CA.EquilibriumMicrophysics0M(),
                disable_surface_flux_tendency = true,
                advection_test = true,
                dt = FT(60),
            )
            p_gm = _with_cache(
                p;
                atmos = CA.AtmosModel(
                    p.atmos;
                    numerics = CA.AtmosNumerics(; grid_mean_upwinding = gm_upw),
                ),
            )
            tps_e = CAP.thermodynamics_params(p_gm.params)
            cp_d = TD.Parameters.cp_d(tps_e)
            ᶠlg_e = Fields.local_geometry_field(Y.f)
            H_uni = FT(3.0e5)
            w1_val = FT(0.1)
            K1_val = FT(0.5) * w1_val^2
            ᶜT_uni = @. (H_uni - p_gm.core.ᶜΦ) / cp_d
            @. Y.c.uₕ = CA.C12(FT(0), FT(0))
            @. Y.f.u₃ = CA.C3(FT(0))
            @. Y.c.ρq_tot = FT(0)
            @. Y.c.sgsʲs.:(1).q_tot = FT(0)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(Geometry.WVector(w1_val), ᶠlg_e)
            @. Y.c.sgsʲs.:(1).ρa = FT(0.05) * Y.c.ρ
            @. Y.c.sgsʲs.:(1).mse = H_uni - K1_val
            @. Y.c.ρe_tot =
                Y.c.ρ * TD.total_energy(tps_e, FT(0), p_gm.core.ᶜΦ, ᶜT_uni, FT(0))
            ᶠF̃_zero = zero(p_gm.scratch.ᶠF̃)

            function _prep_resting_state!(Y_, p_)
                CA.set_precomputed_quantities!(Y_, p_, FT(0))
                # Match `ρe_tot + p = ρ H_uni` cleanly and zero
                # buoyancy/entrainment so `η¹ = η⁰ = H_uni` is steady.
                @. Y_.c.ρe_tot = Y_.c.ρ * H_uni - p_.precomputed.ᶜp
                fill!(p_.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
                fill!(p_.precomputed.ᶜρ_ref_excess, FT(0))
                fill!(p_.precomputed.ᶜρ_diffʲs.:(1), FT(0))
                fill!(p_.precomputed.ᶜentr_vel_scaleʲs.:(1), FT(0))
                fill!(p_.precomputed.ᶜentr_nonvel_rateʲs.:(1), FT(0))
                fill!(Y_.c.ρtke, FT(0))
            end

            Y_advgm = deepcopy(Y)
            Y_rel = deepcopy(Y)
            _prep_resting_state!(Y_advgm, p_gm)
            ρe_before = copy(Array(parent(Y_advgm.c.ρe_tot)))
            CA.step_edmf_and_env_turbulence!(
                Y_advgm, p_gm, FT(0), FT(60);
                ᶠF̃ = ᶠF̃_zero, advance_gm_flux = true,
            )
            _prep_resting_state!(Y_rel, p_gm)
            CA.step_edmf_and_env_turbulence!(
                Y_rel, p_gm, FT(0), FT(60);
                ᶠF̃ = ᶠF̃_zero, advance_gm_flux = false,
            )
            ρe_advgm = Array(parent(Y_advgm.c.ρe_tot))
            ρe_rel = Array(parent(Y_rel.c.ρe_tot))
            @test maximum(abs, ρe_advgm .- ρe_rel) <
                  1e-11 * maximum(abs, ρe_before)
            @test maximum(abs, ρe_advgm .- ρe_before) <
                  1e-8 * maximum(abs, ρe_before)
        end

        # 4. Evaporating updraft condensate in clear grid-mean cells
        #    (`ρq_lcl == 0`) with `couple_updraft_condensation = true`:
        #    evaporation cancels in the two-stream environment solve without
        #    leaking liquid cloud into the clear environment.
        params_ev = CA.ClimaAtmosParameters(
            CA.CP.create_toml_dict(
                FT;
                override_file = joinpath(
                    pkgdir(CA),
                    "toml",
                    "prognostic_edmfx_advection.toml",
                ),
            );
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 12,
            z_max = FT(3000),
            turbconv_model = tc_u,
            edmfx_model = edmfx_u,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            disable_surface_flux_tendency = true,
            advection_test = true,
            dt = FT(60),
            params = params_ev,
        )
        z_f_c = Fields.coordinate_field(Y.f).z
        ᶠlg_c = Fields.local_geometry_field(Y.f)
        @. Y.c.uₕ = CA.C12(FT(0), FT(0))
        @. Y.f.u₃ = CA.C3(FT(0))
        @. Y.f.sgsʲs.:(1).u₃ = CA.C3(
            Geometry.WVector(FT(1.5) * sin(FT(π) * z_f_c / FT(3000))),
            ᶠlg_c,
        )
        @. Y.c.sgsʲs.:(1).ρa = FT(0.05) * Y.c.ρ
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.003)
        @. Y.c.sgsʲs.:(1).q_tot = FT(0.003)
        @. Y.c.ρq_icl = FT(0)
        @. Y.c.sgsʲs.:(1).q_icl = FT(0)
        @. Y.c.ρq_rai = FT(0)
        @. Y.c.sgsʲs.:(1).q_rai = FT(0)
        @. Y.c.ρq_sno = FT(0)
        @. Y.c.sgsʲs.:(1).q_sno = FT(0)
        ql1_host = zeros(FT, size(parent(Y.c.sgsʲs.:(1).q_lcl)))
        ql1_host[2:4] .= FT(2e-3)
        copyto!(parent(Y.c.sgsʲs.:(1).q_lcl), ql1_host)
        @. Y.c.ρq_lcl = Y.c.sgsʲs.:(1).ρa * Y.c.sgsʲs.:(1).q_lcl
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. Y.c.sgsʲs.:(1).mse = p.precomputed.ᶜh_tot
        CA.set_precomputed_quantities!(Y, p, FT(0))
        fill!(p.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
        fill!(p.precomputed.ᶜentr_vel_scaleʲs.:(1), FT(0))
        fill!(p.precomputed.ᶜentr_nonvel_rateʲs.:(1), FT(0))
        fill!(Y.c.ρtke, FT(0))

        ᶜJ_ev = Fields.local_geometry_field(Y.c).J
        ql_col_before = _col_sum(Y.c.ρq_lcl, ᶜJ_ev)
        ql_scale = maximum(Array(parent(Y.c.ρq_lcl)))
        @test ql_col_before > zero(FT)
        CA.step_edmf_and_env_turbulence!(
            Y, p, FT(0), FT(60); couple_updraft_condensation = true,
        )
        ql_col_after = _col_sum(Y.c.ρq_lcl, ᶜJ_ev)
        # Confirm subsaturated updraft evaporation actively ran and advected
        # cloud entered originally clear cell 5.
        @test ql_col_after < FT(0.95) * ql_col_before
        @test Array(parent(Y.c.sgsʲs.:(1).q_lcl))[5] > zero(FT)
        # Clear environment in the subsaturated lower half (cells 1–6, away
        # from the model-top lid detrainment at `k = nz`) receives zero
        # spurious cloud liquid.
        env_ρql = vec(
            Array(
                parent(
                    Y.c.ρq_lcl .- Y.c.sgsʲs.:(1).ρa .* Y.c.sgsʲs.:(1).q_lcl,
                ),
            ),
        )
        @test maximum(abs, env_ρql[1:6]) < 1e-12 * ql_scale
    end

    @testset "Frozen horizontal-gradient invariants across EDMF substeps" begin
        FT = Float32
        toml = joinpath(mktempdir(), "frozen_hgrad_substep.toml")
        write(
            toml,
            "[sgs_variance_horizontal_scale_factor]\nvalue = 1.0\ntype = \"float\"\n",
        )
        config = CA.AtmosConfig(
            Dict{String, Any}(
                "initial_condition" => "Bomex",
                "FLOAT_TYPE" => string(FT),
                "config" => "box",
                "x_max" => 6400.0,
                "x_elem" => 2,
                "y_max" => 6400.0,
                "y_elem" => 2,
                "z_max" => 3000.0,
                "z_elem" => 8,
                "z_stretch" => false,
                "turbconv" => "prognostic_edmfx",
                "prognostic_tke" => true,
                "edmfx_upwinding" => "first_order",
                "edmfx_entr_model" => "Generalized",
                "edmfx_detr_model" => "Generalized",
                "edmfx_nh_pressure" => true,
                "edmfx_sgs_mass_flux" => true,
                "edmfx_sgs_diffusive_flux" => true,
                "microphysics_model" => "1M",
                "cloud_model" => "quadrature",
                "dt" => "180secs",
                "dt_physics_substep" => "60secs",
                "t_end" => "180secs",
                "toml" => [toml],
                "output_default_diagnostics" => false,
            );
            job_id = "frozen_hgrad_edmf_substep",
        )
        sim = CA.get_simulation(config)
        Y = sim.integrator.u
        p = sim.integrator.p
        t = FT(sim.integrator.t)
        @test CA.do_dss(axes(Y.c))
        @test CA.column_physics_substeps(
            p.atmos.turbconv_model, p.atmos.numerics, FT(180),
        ) == 3

        # Impose horizontal structure so all three invariants are strictly
        # non-zero and sensitive to state evolution.
        ᶜcoord = Fields.coordinate_field(Y.c)
        @. Y.c.ρq_tot *=
            FT(1) +
            FT(0.2) *
            sin(FT(2π) * ᶜcoord.x / FT(6400)) *
            cos(FT(2π) * ᶜcoord.y / FT(6400))
        @. Y.c.ρe_tot *=
            FT(1) +
            FT(0.02) *
            cos(FT(2π) * ᶜcoord.x / FT(6400)) *
            sin(FT(2π) * ᶜcoord.y / FT(6400))
        CA.set_precomputed_quantities!(Y, p, t)

        inv_names = (:ᶜhgrad_inv_q, :ᶜhgrad_inv_θ, :ᶜhgrad_inv_θq)
        inv0 = Dict(
            k => copy(Array(parent(getproperty(p.precomputed, k)))) for
            k in inv_names
        )
        for k in inv_names
            @test maximum(abs, inv0[k]) > zero(FT)
        end

        # Across all 3 substeps (`refresh_pre_microphysics_thermo!` and
        # `refresh_closures_between_substeps!`), the persisted invariants stay
        # bit-identical and are not overwritten by EDMF scratch usage.
        CA.step_column_physics!(Y, p, t, FT(180))
        for k in inv_names
            @test all(Array(parent(getproperty(p.precomputed, k))) .=== inv0[k])
        end

        # End-of-step cache refresh recomputes the horizontal invariants on the
        # updated state.
        CA.set_end_of_step_precomputed_quantities!(Y, p, t)
        for k in inv_names
            @test !all(Array(parent(getproperty(p.precomputed, k))) .=== inv0[k])
        end

        if _is_cpu(Y.c)
            _pre_froz!(Y_, p_, t_) =
                CA.refresh_pre_microphysics_thermo!(Y_, p_, t_; refresh_hgrad = false)
            @test _alloc_check(_pre_froz!, Y, p, t) == 0
            @test _alloc_check(CA.refresh_closures_between_substeps!, Y, p, t) == 0
            @test _alloc_check(CA.step_column_physics!, Y, p, t, FT(180)) == 0 skip =
                SKIPS_SGS_ALLOCS
        end
    end

    @testset "Implicit l_mix(e^{n+1}) TKE dissipation prevents x > 1 oscillation" begin
        for FT in (Float32, Float64),
            sbm in (CA.SmoothMinimumBlending(), CA.HardMinimumBlending())

            tc = CA.PrognosticEDMFX{1, true}(FT(0.05))
            edmfx = CA.EDMFXModel(;
                entr_model = CA.InvZEntrainment(),
                detr_model = CA.BuoyancyVelocityDetrainment(),
                sgs_mass_flux = true,
                sgs_diffusive_flux = true,
                nh_pressure = true,
                vertical_diffusion = false,
                scale_blending_method = sbm,
            )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 24,
                z_max = FT(16000),
                z_stretch = false,
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.EquilibriumMicrophysics0M(),
                disable_surface_flux_tendency = true,
                dt = FT(90),
            )
            # Impose strong convective drag production in the upper troposphere
            # (weak shear, stable stratification so `τ_ε = τ_ε_max` and `x > 1`
            # lies on the decaying tail of `l_TKE`), where frozen `l_mix(e^n)`
            # drives a period-2 limit cycle.
            @. Y.c.uₕ = CA.C12(FT(0), FT(0))
            @. Y.f.u₃ = CA.C3(FT(0))
            @. Y.c.ρtke = Y.c.ρ * FT(0.05)
            @. Y.c.sgsʲs.:(1).ρa = Y.c.ρ * FT(0.08)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(10.0))
            CA.set_precomputed_quantities!(Y, p, FT(0))
            fill!(p.precomputed.ᶠK_u, FT(0.5))
            fill!(p.precomputed.ᶠK_h, FT(0.01))
            fill!(p.precomputed.ᶜstrain_rate_norm, FT(1e-7))
            fill!(p.precomputed.ᶜbuoygrad, FT(1e-4))
            fill!(p.precomputed.ᶠbuoygrad, FT(1e-4))

            # Advance 15 steps at fixed forcing: the implicit `l_mix(e^{n+1})`
            # Newton solve must converge smoothly to equilibrium with no
            # step-to-step sign flips on the upper levels (`k = 14:20`).
            hist = Matrix{FT}(undef, 15, 24)
            for s in 1:15
                CA.step_prognostic_tke!(Y, p, FT(90); refresh_diffusivities = false)
                hist[s, :] .= vec(Array(parent(Y.c.ρtke))) ./ vec(Array(parent(Y.c.ρ)))
                @test all(isfinite, hist[s, :])
                @test minimum(hist[s, :]) >= zero(FT)
            end
            # Check final step changes are tiny and non-alternating on upper levels.
            Δ_last = abs.(hist[15, 14:20] .- hist[14, 14:20])
            Δ_prev = abs.(hist[14, 14:20] .- hist[13, 14:20])
            @test maximum(Δ_last) < FT(1e-3) * max(maximum(hist[15, 14:20]), one(FT))
            @test maximum(Δ_last) <= maximum(Δ_prev) + FT(1e-4)

            if _is_cpu(Y.c)
                _step_tke_no_refresh!(Y_, p_, dt_) =
                    CA.step_prognostic_tke!(Y_, p_, dt_; refresh_diffusivities = false)
                @test _alloc_check(_step_tke_no_refresh!, Y, p, FT(90)) == 0
            end

            # Check exit residual norm on a stiff undershoot step (`Δt = 360 s`,
            # strong shear/drag production starting from small TKE on the rising
            # `l_TKE` branch): the two-sided pre-bracket + 6x8 Newton solve must
            # drive `‖res‖₂ / ‖rhs‖₂ < 1e-4` in both Float32 and Float64.
            @. Y.c.ρtke = Y.c.ρ * FT(1e-3)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(15.0))
            CA.set_precomputed_quantities!(Y, p, FT(0))
            fill!(p.precomputed.ᶠK_u, FT(2.0))
            fill!(p.precomputed.ᶠK_h, FT(0.5))
            fill!(p.precomputed.ᶜstrain_rate_norm, FT(1e-3))
            fill!(p.precomputed.ᶜbuoygrad, FT(1e-5))
            fill!(p.precomputed.ᶠbuoygrad, FT(1e-5))
            CA.step_prognostic_tke!(Y, p, FT(360); refresh_diffusivities = false)
            # `_TKENewtonDissipationKernel` leaves final `ᶜres` in
            # `p.scratch.ᶜtemp_scalar` and `ᶜrhs` in `p.scratch.ᶜtemp_scalar_5`.
            res_norm = sqrt(sum(abs2, Array(parent(p.scratch.ᶜtemp_scalar))))
            rhs_norm = sqrt(sum(abs2, Array(parent(p.scratch.ᶜtemp_scalar_5))))
            @test rhs_norm > zero(FT)
            @test res_norm / rhs_norm < FT(1e-4)
        end
    end

    @testset "Blended cloud diffusion excludes precipitation from blend coefficients" begin
        FT = Float64
        tc = CA.EDOnlyEDMFX()
        edmfx = CA.EDMFXModel(;
            entr_model = CA.InvZEntrainment(),
            detr_model = CA.BuoyancyVelocityDetrainment(),
            sgs_mass_flux = false,
            sgs_diffusive_flux = true,
            nh_pressure = false,
            vertical_diffusion = false,
            scale_blending_method = CA.SmoothMinimumBlending(),
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 16,
            z_max = FT(4000),
            turbconv_model = tc,
            edmfx_model = edmfx,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            sgs_quadrature = CA.SGSQuadrature(
                FT;
                quadrature_order = 3,
                distribution = CA.GaussianSGS(),
            ),
            disable_surface_flux_tendency = true,
            dt = FT(60),
        )
        z_c = Fields.coordinate_field(Y.c).z
        @. Y.c.ρtke = Y.c.ρ * FT(0.5)
        @. Y.c.ρq_lcl = ifelse(z_c < FT(2000), Y.c.ρ * FT(8e-4), FT(0))
        @. Y.c.ρq_icl = ifelse(z_c > FT(1500), Y.c.ρ * FT(3e-4), FT(0))
        @. Y.c.ρq_rai = FT(0)
        @. Y.c.ρq_sno = FT(0)
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.012) * exp(-z_c / FT(3000)) + Y.c.ρq_lcl + Y.c.ρq_icl
        CA.set_precomputed_quantities!(Y, p, FT(0))
        fill!(p.precomputed.ᶠK_h, FT(15))
        fill!(p.precomputed.ᶠK_u, FT(15))

        # Copy state and add rain & snow mass into both `(ρq_rai, ρq_sno)` and
        # `ρq_tot` so non-precipitating `q_tot - q_rai - q_sno` is identical.
        Y_p = deepcopy(Y)
        p_p = deepcopy(p)
        @. Y_p.c.ρq_rai = Y_p.c.ρ * FT(2e-3)
        @. Y_p.c.ρq_sno = Y_p.c.ρ * FT(1e-3)
        @. Y_p.c.ρq_tot += Y_p.c.ρq_rai + Y_p.c.ρq_sno
        # Hold `ᶜT`, `ᶜp`, `ᶜl_mix`, `ᶜsgs_moments`, `ᶠK_h` identical so the
        # test isolates `_BlendedCloudCoefficientsOp`'s precipitation exclusion.
        CA._diffuse_water_species!(
            Y,
            p,
            Val(false),
            true,
            CAP.thermodynamics_params(p.params),
            FT(60),
            Fields.local_geometry_field(Y.c).J,
            Fields.local_geometry_field(Y.f),
            p.scratch.ᶠtemp_scalar .= @.(CA.ᶠinterp(Y.c.ρ) * p.precomputed.ᶠK_h),
            fill!(p.scratch.ᶠtemp_UVW.components.data.:1, FT(1e-4)),
            fill!(p.scratch.ᶠtemp_UVWxUVW.components.data.:1, FT(-50.0)),
            nothing,
            nothing,
        )
        CA._diffuse_water_species!(
            Y_p,
            p_p,
            Val(false),
            true,
            CAP.thermodynamics_params(p_p.params),
            FT(60),
            Fields.local_geometry_field(Y_p.c).J,
            Fields.local_geometry_field(Y_p.f),
            p_p.scratch.ᶠtemp_scalar .= @.(CA.ᶠinterp(Y_p.c.ρ) * p_p.precomputed.ᶠK_h),
            fill!(p_p.scratch.ᶠtemp_UVW.components.data.:1, FT(1e-4)),
            fill!(p_p.scratch.ᶠtemp_UVWxUVW.components.data.:1, FT(-50.0)),
            nothing,
            nothing,
        )
        @test Array(parent(Y_p.c.ρq_lcl)) ≈ Array(parent(Y.c.ρq_lcl)) rtol = 1e-13 atol =
            1e-15
        @test Array(parent(Y_p.c.ρq_icl)) ≈ Array(parent(Y.c.ρq_icl)) rtol = 1e-13 atol =
            1e-15
    end

    @testset "Lie-split stability hardening: coupled Robin drag, updraft bounds, positivity guards" begin
        # 1. Coupled (`flux_scheme = nothing`) implicit Robin drag at large Δt
        #    (drag_cfl > 5): 0 <= u1_after < u1_before, no sign reversal,
        #    realized stress written back to ρ_flux_uₕ (exact discrete column
        #    momentum conservation, including multi-substep PrognosticEDMFX),
        #    0 B CPU alloc sentinel.
        for FT in (Float32, Float64)
            sfc_coupled = CA.AtmosSurface(;
                flux_scheme = nothing,
                temperature = CA.SurfaceConditions.AnalyticTemperature(
                    Returns(FT(300)),
                ),
            )
            vd = CA.VerticalDiffusion{FT}(;
                disable_momentum_vertical_diffusion = false,
                C_E = FT(0.002),
            )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 8,
                z_max = FT(2000),
                vertical_diffusion = vd,
                surface_setup = sfc_coupled,
                disable_surface_flux_tendency = false,
            )
            u1_before = FT(10)
            @. Y.c.uₕ = CA.C12(u1_before, zero(FT))
            @. Y.f.u₃ = CA.C3(zero(FT))
            CA.set_precomputed_quantities!(Y, p, zero(FT))

            ᶜlg = Fields.local_geometry_field(Y.c)
            ᶠlg = Fields.local_geometry_field(Y.f)
            sfc_factor = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg))))[1]
            J_arr = vec(Array(parent(ᶜlg.J)))
            ρ_arr = vec(Array(parent(Y.c.ρ)))
            J1 = J_arr[1]
            ρ1 = ρ_arr[1]
            Δt = FT(600)
            # Choose prescribed opposing stress so drag_cfl = Δt * sfc_factor * τ / (J1 * ρ1 * u1) = 8 > 5
            target_cfl = FT(8)
            τ_mag = target_cfl * J1 * ρ1 * u1_before / (Δt * sfc_factor)
            # In flat ColumnGrid, C12 = UV; opposing bottom flux into cell 1 is negative along u1.
            @. p.precomputed.sfc_conditions.ρ_flux_uₕ =
                CA.C3(one(FT)) ⊗ CA.C12(-τ_mag, zero(FT))
            @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(zero(FT))
            @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(zero(FT))

            # Verify zero-diffusion coupled pure-drag step (exact analytic Robin damping
            # and realized stress write-back) and full diffusion+drag step via
            # step_vertical_diffusion_and_surface!.
            Y_pure = deepcopy(Y)
            CA.step_momentum_vertical_diffusion!(
                Y_pure,
                p,
                (),
                Δt,
                false,
                true,
            )
            u1_pure = vec(Array(parent(Y_pure.c.uₕ.components.data.:1)))[1]
            τ_pure = vec(Array(parent(p.precomputed.sfc_conditions.ρ_flux_uₕ)))[1]
            @test zero(FT) <= u1_pure < u1_before
            @test u1_pure ≈ u1_before / (one(FT) + target_cfl) rtol =
                FT == Float32 ? 1.0f-5 : 1e-12
            @test τ_pure ≈ -τ_mag / (one(FT) + target_cfl) rtol =
                FT == Float32 ? 1.0f-5 : 1e-12
            @test J1 * ρ1 * (u1_pure - u1_before) ≈ Δt * sfc_factor * τ_pure rtol =
                FT == Float32 ? 1.0f-5 : 1e-12

            # Restore prescribed stress before testing full diffusion + drag step
            @. p.precomputed.sfc_conditions.ρ_flux_uₕ =
                CA.C3(one(FT)) ⊗ CA.C12(-τ_mag, zero(FT))
            u_before_arr = copy(vec(Array(parent(Y.c.uₕ.components.data.:1))))
            CA.step_vertical_diffusion_and_surface!(Y, p, zero(FT), Δt)
            u_after_arr = vec(Array(parent(Y.c.uₕ.components.data.:1)))
            u1_after = u_after_arr[1]
            τ_after = vec(Array(parent(p.precomputed.sfc_conditions.ρ_flux_uₕ)))[1]
            @test zero(FT) <= u1_after < u1_before
            @test sum(J_arr .* ρ_arr .* (u_after_arr .- u_before_arr)) ≈
                  Δt * sfc_factor * τ_after rtol = FT == Float32 ? 1.0f-4 : 1e-11
            if _is_cpu(Y.c)
                @test _alloc_check(
                    CA.step_vertical_diffusion_and_surface!,
                    Y,
                    p,
                    zero(FT),
                    Δt,
                ) == 0
                @test _alloc_check(
                    CA.step_momentum_vertical_diffusion!,
                    Y_pure,
                    p,
                    (),
                    Δt,
                    false,
                    true,
                ) == 0
            end

            # Coupled multi-substep PrognosticEDMFX (n_sub = 3): substep-mean realized
            # stress written to ρ_flux_uₕ matches total column momentum removed.
            tc_cpl = CA.PrognosticEDMFX{1, true}(FT(0.05))
            edmfx_cpl = CA.EDMFXModel(;
                entr_model = CA.InvZEntrainment(),
                detr_model = CA.BuoyancyVelocityDetrainment(),
                sgs_mass_flux = true,
                sgs_diffusive_flux = true,
                nh_pressure = true,
                vertical_diffusion = true,
                scale_blending_method = CA.SmoothMinimumBlending(),
            )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 8,
                z_max = FT(2000),
                turbconv_model = tc_cpl,
                edmfx_model = edmfx_cpl,
                surface_setup = sfc_coupled,
                disable_surface_flux_tendency = false,
                numerics = CA.AtmosNumerics(;
                    dt_physics_substep = FT(90),
                    grid_mean_upwinding = :vanleer_limiter,
                ),
            )
            @. Y.c.uₕ = CA.C12(u1_before, zero(FT))
            @. Y.f.u₃ = CA.C3(zero(FT))
            @. Y.c.ρq_tot = zero(FT)
            @. Y.c.sgsʲs.:(1).ρa = zero(FT)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(zero(FT))
            CA.set_precomputed_quantities!(Y, p, zero(FT))
            Δt_multi = FT(270)
            ᶜlg_e = Fields.local_geometry_field(Y.c)
            ᶠlg_e = Fields.local_geometry_field(Y.f)
            sf_e = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg_e))))[1]
            J_e = vec(Array(parent(ᶜlg_e.J)))
            ρ_e = vec(Array(parent(Y.c.ρ)))
            τ_e_mag = FT(2) * J_e[1] * ρ_e[1] * u1_before / (FT(90) * sf_e)
            @. p.precomputed.sfc_conditions.ρ_flux_uₕ =
                CA.C3(one(FT)) ⊗ CA.C12(-τ_e_mag, zero(FT))
            @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(zero(FT))
            @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(zero(FT))
            @. p.precomputed.sfc_conditions.buoyancy_flux = zero(FT)
            u_e_before = copy(vec(Array(parent(Y.c.uₕ.components.data.:1))))
            CA.step_column_physics!(Y, p, zero(FT), Δt_multi)
            u_e_after = vec(Array(parent(Y.c.uₕ.components.data.:1)))
            τ_e_mean = vec(Array(parent(p.precomputed.sfc_conditions.ρ_flux_uₕ)))[1]
            @test zero(FT) <= u_e_after[1] < u1_before
            @test abs(τ_e_mean) < τ_e_mag
            @test sum(J_e .* ρ_e .* (u_e_after .- u_e_before)) ≈
                  Δt_multi * sf_e * τ_e_mean rtol = FT == Float32 ? 1.0f-4 : 1e-11
        end

        # 2. Updraft thermo ρ¹ clamp ([0.5ρ, 2ρ]), coordinate-invariant u₃¹ cap
        #    (sqrt(g33) * u3 <= 50 m/s), and ρa¹ <= min(a_max, 1-1e-4) * ρ cap.
        for FT in (Float32, Float64)
            params = CA.ClimaAtmosParameters(FT)
            tps = CAP.thermodynamics_params(params)
            T_min = FT(150)
            p_k = FT(1.0e5)
            ρ_k = FT(1.0)
            Φ_k = FT(1.0e4)
            ρ_ref_ex = zero(FT)
            mse_cold = Φ_k - FT(2.0e5) # drives T1 -> T_min (150 K), raw ρ1 ~ 2.32 > 2 ρ_k
            mse_hot = Φ_k + FT(2.0e6)  # drives T1 >> 1000 K, raw ρ1 << 0.5 ρ_k
            mse_mid = Φ_k + FT(3.0e4)  # normal atmospheric T1 ~ 303 K, ρ1 ~ 1.15

            # 2a. All three _EDMFUpdraftThermoOp methods
            op_dry = CA._EDMFUpdraftThermoOp{false, false, typeof(tps), FT}(tps, T_min)
            res_dry_cold = op_dry(mse_cold, Φ_k, p_k, ρ_k, ρ_ref_ex)
            res_dry_hot = op_dry(mse_hot, Φ_k, p_k, ρ_k, ρ_ref_ex)
            res_dry_mid = op_dry(mse_mid, Φ_k, p_k, ρ_k, ρ_ref_ex)
            @test res_dry_cold[2] == FT(2) * ρ_k
            @test res_dry_cold[3] ≈ FT(0.5)
            @test res_dry_hot[2] == FT(0.5) * ρ_k
            @test res_dry_hot[3] ≈ FT(-1)
            @test FT(0.5) * ρ_k < res_dry_mid[2] < FT(2) * ρ_k

            op_eq = CA._EDMFUpdraftThermoOp{true, false, typeof(tps), FT}(tps, T_min)
            res_eq_cold = op_eq(mse_cold, FT(0.01), Φ_k, p_k, ρ_k, ρ_ref_ex)
            res_eq_hot = op_eq(mse_hot, FT(0.01), Φ_k, p_k, ρ_k, ρ_ref_ex)
            @test res_eq_cold[2] == FT(2) * ρ_k
            @test res_eq_cold[3] ≈ FT(0.5)
            @test res_eq_hot[2] == FT(0.5) * ρ_k
            @test res_eq_hot[3] ≈ FT(-1)

            op_1m = CA._EDMFUpdraftThermoOp{true, true, typeof(tps), FT}(tps, T_min)
            res_1m_cold = op_1m(
                mse_cold, FT(0.01), FT(0.001), zero(FT), zero(FT), zero(FT),
                Φ_k, p_k, ρ_k, ρ_ref_ex,
            )
            res_1m_hot = op_1m(
                mse_hot, FT(0.01), FT(0.001), zero(FT), zero(FT), zero(FT),
                Φ_k, p_k, ρ_k, ρ_ref_ex,
            )
            @test res_1m_cold[2] == FT(2) * ρ_k
            @test res_1m_cold[3] ≈ FT(0.5)
            @test res_1m_hot[2] == FT(0.5) * ρ_k
            @test res_1m_hot[3] ≈ FT(-1)

            # 2b. Coordinate-invariant _updraft_u3_quadratic_step cap (w = sqrt(g33) * u3 <= 50 m/s)
            prev0 = SA.SVector(zero(FT), zero(FT))
            for g33 in (FT(0.25), FT(1.0), FT(4.0), FT(9.0))
                # Huge buoyancy forcing (c_base << 0) -> triggers 50 m/s physical cap
                res_cap = CA._updraft_u3_quadratic_step(
                    prev0,
                    SA.SVector(FT(0.5) * g33, FT(0.01), FT(-1.0e6), g33),
                )
                w_cap = sqrt(g33) * res_cap[1]
                @test w_cap <= FT(50) + FT(1e-4)
                @test w_cap ≈ FT(50) rtol = FT == Float32 ? 1.0f-5 : 1e-12
                @test res_cap[2] ≈ FT(50)^2 / 2 rtol = FT == Float32 ? 1.0f-5 : 1e-12

                # Moderate forcing (w < 50 m/s) -> exact quadratic root untouched
                a_m = FT(0.5) * g33
                b_m = FT(0.1)
                c_m = FT(-20.0)
                res_mod =
                    CA._updraft_u3_quadratic_step(prev0, SA.SVector(a_m, b_m, c_m, g33))
                u3_exact = -2 * c_m / (b_m + sqrt(b_m^2 - 4 * a_m * c_m))
                @test res_mod[1] ≈ u3_exact rtol = FT == Float32 ? 1.0f-6 : 1e-14
                @test sqrt(g33) * res_mod[1] < FT(50)
            end
            # Boundary sentinel g33 < 0 resets (u3, K_v) = (0, 0)
            res_bdy = CA._updraft_u3_quadratic_step(
                SA.SVector(FT(10), FT(50)),
                SA.SVector(zero(FT), one(FT), zero(FT), -one(FT)),
            )
            @test res_bdy[1] === zero(FT) && res_bdy[2] === zero(FT)

            # 2c. ρa¹ <= a_max * ρ cap (entry + solve) preserving ρa⁰ >= (1 - a_max) * ρ
            #     even when ρ¹ > ρ / a_max.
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
            (; Y, p) = _build_sim(
                FT;
                z_elem = 10,
                z_max = FT(3000),
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                disable_surface_flux_tendency = true,
            )
            a_max = FT(CAP.max_area(CAP.turbconv_params(p.params)))
            rhoa_cap = min(a_max, CA._edmf_max_updraft_mass_fraction(FT))
            @. Y.c.sgsʲs.:(1).ρa = FT(0.95) * Y.c.ρ
            # Set cold updraft mse so ρ¹ hits 2ρ > ρ / a_max while ρa¹ starts at 0.95ρ
            @. Y.c.sgsʲs.:(1).mse = p.core.ᶜΦ - FT(2.0e5)
            @. Y.c.sgsʲs.:(1).q_tot = FT(0.005)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(zero(FT))
            CA.set_precomputed_quantities!(Y, p, zero(FT))
            CA.step_edmf_and_env_turbulence!(Y, p, zero(FT), FT(60))

            ρ_h = Array(parent(Y.c.ρ))
            ρa1_h = Array(parent(Y.c.sgsʲs.:(1).ρa))
            @test all(isfinite, ρa1_h)
            @test all(ρa1_h .>= zero(FT))
            @test all(ρa1_h .<= rhoa_cap .* ρ_h .+ FT(10) * eps(FT))
            @test all((ρ_h .- ρa1_h) .>= (one(FT) - rhoa_cap) .* ρ_h .- FT(10) * eps(FT))
        end

        # 3. Defensive positivity & consistency guards:
        #    ᶜρ_adv floor, _RewindDensityAndEnergyKernel floor, ρq_keep scaling in
        #    _sweep_grid_mean_update, and _commit_fct_and_repair_nonnegativity! χ¹ >= 0.
        for FT in (Float32, Float64)
            # 3a. ᶜρ_adv floor in _EDMFUpdraftInitKernel & _RewindDensityAndEnergyKernel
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
            (; Y, p) = _build_sim(
                FT;
                z_elem = 8,
                z_max = FT(2000),
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                disable_surface_flux_tendency = true,
            )
            ᶜlg = Fields.local_geometry_field(Y.c)
            ᶠlg = Fields.local_geometry_field(Y.f)
            ᶜJ = ᶜlg.J
            mask = Spaces.get_mask(axes(Y.c))
            tps = CAP.thermodynamics_params(p.params)
            a_max = FT(CAP.max_area(CAP.turbconv_params(p.params)))

            # Build extreme upward grid-mean face velocity so divergence drains cell 1 below 0
            ᶠgm_u3 = Fields.zeros(Geometry.Contravariant3Vector{FT}, axes(Y.f))
            gm_h = Array(parent(ᶠgm_u3))
            gm_h .= zero(FT)
            gm_h[2] = FT(100) # huge outflow through face 1+half -> large positive diff(JF_gm) at k=1
            copyto!(parent(ᶠgm_u3), gm_h)

            ρ_in = copy(Array(parent(Y.c.ρ)))
            ᶜρa1_in = similar(Y.c.ρ)
            ᶜρa0_in = similar(Y.c.ρ)
            ᶜρ_adv = similar(Y.c.ρ)
            ᶠJF_gm = similar(Y.f.u₃, FT)
            ᶠuₕ³ = similar(Y.f.u₃, Geometry.Contravariant3Vector{FT})
            ᶜK1 = similar(Y.c.ρ)
            has_draft = Fields.zeros(FT, Spaces.horizontal_space(axes(Y.c)))
            z_sfc = Fields.zeros(FT, Spaces.horizontal_space(axes(Y.c)))
            k_init = CA._EDMFUpdraftInitKernel{
                false, CA._GridMeanFluxFromVelocity, true, typeof(tps), FT,
            }(
                tps,
                FT(600),
                a_max,
                false,
                true,
                false,
            )
            state_init = (;
                ᶜρ = Y.c.ρ,
                ᶜρa1 = Y.c.sgsʲs.:(1).ρa,
                ᶜuₕ = Y.c.uₕ,
                ᶠu₃1 = Y.f.sgsʲs.:(1).u₃,
            )
            geom_init = (; ᶜJ, ᶠlg, ᶠgm_src = ᶠgm_u3)
            out_init = (; ρa1_in = ᶜρa1_in, ρa0_in = ᶜρa0_in, ᶜρ_adv, ᶠJF_gm, ᶠuₕ³, ᶜK1)
            lvl1_init = (;
                ᶜJ_1 = Fields.level(ᶜJ, 1),
                sfc_mf_src = z_sfc,
                has_draft,
            )
            DataLayouts.foreach_column(
                k_init, state_init, geom_init, out_init, lvl1_init; mask,
            )
            ρ_adv_h = Array(parent(ᶜρ_adv))
            @test all(ρ_adv_h .>= FT(1e-3) .* ρ_in)
            @test ρ_adv_h[1] ≈ FT(1e-3) * ρ_in[1] rtol = FT == Float32 ? 1.0f-6 : 1e-14

            # _RewindDensityAndEnergyKernel floor on extreme negative Δt * ᶜadvdivᵥ(ᶠF̃)
            ᶜρ_rw = copy(Y.c.ρ)
            ᶜρe_rw = copy(Y.c.ρe_tot)
            ᶜΦ_rw = p.core.ᶜΦ
            ᶠF̃_rw = zero.(p.scratch.ᶠF̃)
            ft_h = Array(parent(ᶠF̃_rw))
            ft_h .= zero(FT)
            ft_h[2] = FT(-1.0e4) # huge negative ᶜadvdivᵥ(ᶠF̃) at k=1
            copyto!(parent(ᶠF̃_rw), ft_h)
            ρ_rw0 = copy(Array(parent(ᶜρ_rw)))
            ρe_rw0 = copy(Array(parent(ᶜρe_rw)))
            Φ_h = Array(parent(ᶜΦ_rw))
            DataLayouts.foreach_column(
                CA._RewindDensityAndEnergyKernel{FT}(FT(600)),
                ᶜρ_rw,
                ᶜρe_rw,
                ᶜΦ_rw,
                ᶠF̃_rw;
                mask,
            )
            ρ_rw1 = Array(parent(ᶜρ_rw))
            ρe_rw1 = Array(parent(ᶜρe_rw))
            @test all(ρ_rw1 .>= FT(1e-3) .* ρ_rw0)
            @test ρ_rw1[1] ≈ FT(1e-3) * ρ_rw0[1] rtol = FT == Float32 ? 1.0f-6 : 1e-14
            @test ρe_rw1[1] ≈ muladd(ρ_rw1[1], Φ_h[1], ρe_rw0[1]) rtol =
                FT == Float32 ? 1.0f-6 : 1e-14

            # 3b. ρq_keep scaling in _sweep_grid_mean_update
            ρ_old = FT(1.0)
            ρqt_old = FT(0.005)
            ρa1_old = FT(0.1)
            ρa0_old = ρ_old - ρa1_old
            Φ_k = FT(1.0e4)
            V_k = FT(100.0)
            dt_s = FT(60.0)
            T_init = FT(280.0)
            q0_env = SA.SVector{4, FT}(FT(0.002), zero(FT), zero(FT), zero(FT))
            # Make environment condensate after ODE exceed ρqt_cap = 0.005 so ρq_keep < 1
            q0_ode = SA.SVector{4, FT}(FT(0.010), zero(FT), zero(FT), zero(FT))
            q0_out = SA.SVector{4, FT}(zero(FT), zero(FT), zero(FT), zero(FT))
            q1_0 = SA.SVector{4, FT}(zero(FT), zero(FT), zero(FT), zero(FT))
            q1_ode = SA.SVector{4, FT}(zero(FT), zero(FT), zero(FT), zero(FT))
            ρq_gs_pos = SA.SVector{4, FT}(FT(0.0018), zero(FT), zero(FT), zero(FT))
            z4 = SA.SVector{4, FT}(zero(FT), zero(FT), zero(FT), zero(FT))
            F_zero = (;
                mass_1 = z4,
                mass_0 = z4,
                hΦ_1 = zero(FT),
                K_1 = zero(FT),
                hΦ_0 = zero(FT),
                K_0 = zero(FT),
            )
            e_int_init = TD.internal_energy(
                tps, T_init, ρqt_old / ρ_old, q0_env[1] * ρa0_old / ρ_old, zero(FT),
            )
            ρe_old = ρ_old * (e_int_init + Φ_k)
            ρe1_post =
                ρa1_old *
                (TD.internal_energy(tps, T_init, zero(FT), zero(FT), zero(FT)) + Φ_k)
            uvw0 = SA.SVector{3, FT}(zero(FT), zero(FT), zero(FT))

            upd = CA._sweep_grid_mean_update(
                tps, ρ_old, ρqt_old, ρe_old, ρq_gs_pos, ρa0_old, ρa1_old,
                q0_env, q0_ode, q0_out, q1_0, q1_ode, F_zero, F_zero,
                ρa1_old, zero(FT), ρe1_post, z4, uvw0, Φ_k, V_k, dt_s,
            )
            @test upd.ρq_keep[1] < one(FT)
            ρe0_avail = ρe_old - ρe1_post
            T0_scaled, _, _ = CA._donor_post_microphysics_temperature_and_energy_out(
                tps, ρa0_old, ρe0_avail, zero(FT), V_k, dt_s,
                max(eps(FT), ρ_old - ρa1_old), ρqt_old,
                (q0_ode .* ρa0_old) .* upd.ρq_keep,
                q0_out, z4, uvw0, Φ_k,
            )
            T0_unscaled, _, _ = CA._donor_post_microphysics_temperature_and_energy_out(
                tps, ρa0_old, ρe0_avail, zero(FT), V_k, dt_s,
                max(eps(FT), ρ_old - ρa1_old), ρqt_old,
                q0_ode .* ρa0_old,
                q0_out, z4, uvw0, Φ_k,
            )
            @test upd.T0_post === T0_scaled
            @test abs(T0_scaled - T0_unscaled) > FT(1)

            # 3c. _commit_fct_and_repair_nonnegativity! clamps χ¹ >= 0 even when ρa¹ <= ε_num
            ᶜρχ = Fields.zeros(FT, axes(Y.c))
            ᶜχ1 = Fields.zeros(FT, axes(Y.c))
            ᶜρa1 = Fields.zeros(FT, axes(Y.c))
            ᶠA0 = Fields.zeros(FT, axes(Y.f))
            ᶜtake = Fields.zeros(FT, axes(Y.c))
            ᶜfill = Fields.zeros(FT, axes(Y.c))
            ᶜlvl1 = Fields.level(ᶜJ, 1)
            ε_num = CA.ϵ_numerics(FT)

            ρχ_h = zeros(FT, size(parent(ᶜρχ)))
            χ1_h = zeros(FT, size(parent(ᶜχ1)))
            ρa1_h = zeros(FT, size(parent(ᶜρa1)))
            # k=1: unrepairable deficit with ρa1 == 0 and negative χ1 -> must clamp χ1 to 0
            ρχ_h[1] = FT(-1e-4)
            χ1_h[1] = FT(-5e-3)
            ρa1_h[1] = zero(FT)
            # k=2: unrepairable deficit with 0 < ρa1 <= ε_num and negative χ1 -> must clamp χ1 to 0
            ρχ_h[2] = FT(-1e-4)
            χ1_h[2] = FT(-2e-3)
            ρa1_h[2] = FT(0.5) * ε_num
            # k=3: deficit with ρa1 > ε_num -> χ1 clamped to min(max(0, χ1), max(0, ρχ)/ρa1) == 0
            ρχ_h[3] = FT(-1e-4)
            χ1_h[3] = FT(1e-2)
            ρa1_h[3] = FT(0.1)
            # k=4..8: positive untouched cells -> χ1 unchanged
            for k in 4:length(ρχ_h)
                ρχ_h[k] = FT(1e-2)
                χ1_h[k] = FT(3e-3)
                ρa1_h[k] = FT(0.05)
            end
            copyto!(parent(ᶜρχ), ρχ_h)
            copyto!(parent(ᶜχ1), χ1_h)
            copyto!(parent(ᶜρa1), ρa1_h)

            DataLayouts.foreach_column(
                _TestCommitFctRepairKernel{FT}(FT(60)),
                ᶜρχ, ᶜχ1, ᶠA0, ᶜρa1, ᶜJ, ᶜlvl1, ᶜtake, ᶜfill;
                mask,
            )
            χ1_after = Array(parent(ᶜχ1))
            @test all(isfinite, χ1_after)
            @test χ1_after[1] === zero(FT)
            @test χ1_after[2] === zero(FT)
            @test χ1_after[3] === zero(FT)
            for k in 4:length(χ1_after)
                @test χ1_after[k] === FT(3e-3)
            end
        end
    end

    @testset "Fixed TKE (prognostic_tke = false) and Patankar convergence detrainment" begin
        # 1. `PrognosticEDMFX{1, false}` (`prognostic_tke = false`) must keep
        # `Y.c.ρtke` bitwise unchanged through `step_prognostic_tke!`,
        # `step_edmf_and_env_turbulence!` (unified transport), and
        # `step_vertical_scalar_transport!`.
        for FT in (Float32, Float64)
            tc_fix = CA.PrognosticEDMFX{1, false}(FT(0.05))
            edmfx_fix = CA.EDMFXModel(;
                entr_model = CA.InvZEntrainment(),
                detr_model = CA.BuoyancyVelocityDetrainment(),
                sgs_mass_flux = true,
                sgs_diffusive_flux = true,
                nh_pressure = true,
                vertical_diffusion = false,
                scale_blending_method = CA.SmoothMinimumBlending(),
            )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 12,
                z_max = FT(3000),
                z_stretch = false,
                turbconv_model = tc_fix,
                edmfx_model = edmfx_fix,
                microphysics_model = CA.EquilibriumMicrophysics0M(),
                disable_surface_flux_tendency = true,
                dt = FT(90),
            )
            z_c = Fields.coordinate_field(Y.c).z
            @. Y.c.ρtke = Y.c.ρ * (FT(0.2) + FT(0.5) * exp(-z_c / FT(1000)))
            @. Y.c.uₕ = CA.C12(FT(15.0) * (z_c / FT(3000)), FT(0))
            @. Y.c.sgsʲs.:(1).ρa = Y.c.ρ * FT(0.05)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(4.0))
            CA.set_precomputed_quantities!(Y, p, FT(0))
            ρtke_init = copy(Array(parent(Y.c.ρtke)))

            CA.step_prognostic_tke!(Y, p, FT(90); refresh_diffusivities = true)
            @test Array(parent(Y.c.ρtke)) == ρtke_init

            ᶠF̃ = Fields.zeros(CA.CT3{FT}, axes(Y.f))
            zf = Fields.coordinate_field(Y.f).z
            @. ᶠF̃ = ifelse((zf > 0) & (zf < FT(3000)), CA.CT3(FT(0.02)), CA.CT3(FT(0)))
            CA.step_edmf_and_env_turbulence!(
                Y, p, FT(0), FT(90); ᶠF̃, advance_gm_flux = true,
            )
            @test Array(parent(Y.c.ρtke)) == ρtke_init
        end

        # 2. Patankar convergence detrainment + pass-3 diagonal cap in
        # `_EDMFRhoaMatrixF2C` / `_EDMFRhoaFluxKernel`: a decaying plume at
        # Courant > 1 with a draft-only tracer (`χ⁰ = 0`, `χ¹ = 1`) must yield
        # non-negative implied detrainment and `ρχ - ρa¹ χ¹ ≥ -tol` in every
        # cell, both at default `detr_massflux_vertdiv_coeff = 0.3` and at
        # `detr_massflux_vertdiv_coeff = 2.0 > 1` (inside calibration prior),
        # as well as when the upper `ρa_max` cap binds in a lower cell.
        for (label, c_div, cap_case) in (
            ("decaying_plume_default", 0.3, false),
            ("c_div_gt_one", 2.0, false),
            ("cap_binding_propagation", 0.3, true),
        )
            FT = Float64
            tc = CA.PrognosticEDMFX{1, true}(FT(0.05))
            edmfx = CA.EDMFXModel(;
                entr_model = CA.InvZEntrainment(),
                detr_model = CA.BuoyancyVelocityDetrainment(),
                sgs_mass_flux = true,
                sgs_diffusive_flux = false,
                nh_pressure = false,
                vertical_diffusion = false,
                scale_blending_method = CA.SmoothMinimumBlending(),
                updraft_picard_rounds = 0,
            )
            td = CA.CP.create_toml_dict(FT)
            td.data["detr_massflux_vertdiv_coeff"]["value"] = FT(c_div)
            params_custom = CA.ClimaAtmosParameters(
                td;
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 16,
                z_max = FT(1600),
                z_stretch = false,
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                disable_surface_flux_tendency = true,
                advection_test = true,
                numerics = CA.AtmosNumerics(;
                    grid_mean_upwinding = :first_order,
                    edmfx_upwinding = :first_order,
                    column_water_repair = false,
                ),
                params = params_custom,
                dt = FT(90),
            )
            z_c = Fields.coordinate_field(Y.c).z
            z_f = Fields.coordinate_field(Y.f).z
            ᶜJ = Fields.local_geometry_field(Y.c).J
            @. Y.c.uₕ = CA.C12(FT(0), FT(0))
            @. Y.f.u₃ = CA.C3(FT(0))
            # Decaying detached plume (`w = 5 → 3 m/s`, Courant ≈ 3–4.5 on Δz = 100 m)
            # or strong lower-cell inflow forcing `ρa_max` cap binding in cell 3–4.
            if cap_case
                @. Y.c.sgsʲs.:(1).ρa = ifelse(
                    (z_c >= FT(150)) & (z_c <= FT(550)),
                    FT(0.65) * Y.c.ρ,
                    FT(0),
                )
                @. Y.f.sgsʲs.:(1).u₃ = ifelse(
                    (z_f > FT(0)) & (z_f < FT(1600)),
                    CA.C3(ifelse(z_f < FT(400), FT(8.0), FT(1.5))),
                    CA.C3(FT(0)),
                )
            else
                @. Y.c.sgsʲs.:(1).ρa = ifelse(
                    (z_c >= FT(250)) & (z_c <= FT(850)),
                    FT(0.25) * Y.c.ρ,
                    FT(0),
                )
                @. Y.f.sgsʲs.:(1).u₃ = ifelse(
                    (z_f > FT(0)) & (z_f < FT(1600)),
                    CA.C3(ifelse(z_f < FT(600), FT(5.0), FT(3.0))),
                    CA.C3(FT(0)),
                )
            end
            # Draft-only tracer carried in `q_lcl` (`q_lcl⁰ = 0`, `q_lcl¹ = 1e-2`).
            q_tr = FT(1e-2)
            @. Y.c.sgsʲs.:(1).q_lcl = ifelse(Y.c.sgsʲs.:(1).ρa > 0, q_tr, FT(0))
            @. Y.c.ρq_lcl = Y.c.sgsʲs.:(1).ρa * Y.c.sgsʲs.:(1).q_lcl
            @. Y.c.ρq_icl = FT(0)
            @. Y.c.ρq_rai = FT(0)
            @. Y.c.ρq_sno = FT(0)
            @. Y.c.sgsʲs.:(1).q_icl = FT(0)
            @. Y.c.sgsʲs.:(1).q_rai = FT(0)
            @. Y.c.sgsʲs.:(1).q_sno = FT(0)
            @. Y.c.ρq_tot = max(Y.c.ρq_tot, Y.c.ρq_lcl + FT(1e-3) * Y.c.ρ)
            @. Y.c.sgsʲs.:(1).q_tot =
                max(Y.c.sgsʲs.:(1).q_tot, Y.c.sgsʲs.:(1).q_lcl + FT(1e-3))

            CA.set_precomputed_quantities!(Y, p, FT(0))
            fill!(p.precomputed.ᶜentr_vel_scaleʲs.:(1), FT(0))
            fill!(p.precomputed.ᶜentr_nonvel_rateʲs.:(1), FT(0))
            fill!(p.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))
            col_before = _col_sum(Y.c.ρq_lcl, ᶜJ)

            CA.step_edmf_and_env_turbulence!(
                Y, p, FT(0), FT(90);
                couple_updraft_condensation = false,
            )

            ρa1_v = vec(Array(parent(Y.c.sgsʲs.:(1).ρa)))
            ql1_v = vec(Array(parent(Y.c.sgsʲs.:(1).q_lcl)))
            ρql_v = vec(Array(parent(Y.c.ρq_lcl)))
            env_ρql_v = ρql_v .- ρa1_v .* ql1_v
            col_after = _col_sum(Y.c.ρq_lcl, ᶜJ)

            @test minimum(ρa1_v) >= zero(FT)
            @test minimum(ρql_v) >= -FT(1e-12)
            @test minimum(env_ρql_v) >= -FT(1e-12)
            @test abs(col_after - col_before) <= FT(1e-11) * max(col_before, one(FT))
        end

        # 3. Downward condensate borrowing in `_commit_fct_and_repair_nonnegativity!`
        # propagates its exact zero-sum mass shift to `ᶜρqt` and `ᶜρ`, keeping
        # `ρq_vap` non-negative and dry-air density invariant cell-by-cell.
        let FT = Float64
            tc = CA.PrognosticEDMFX{1, true}(FT(0.05))
            edmfx = CA.EDMFXModel(;
                entr_model = CA.InvZEntrainment(),
                detr_model = CA.BuoyancyVelocityDetrainment(),
                sgs_mass_flux = true,
                sgs_diffusive_flux = false,
                nh_pressure = false,
                vertical_diffusion = false,
                scale_blending_method = CA.SmoothMinimumBlending(),
                updraft_picard_rounds = 0,
            )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 12,
                z_max = FT(1200),
                z_stretch = false,
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                disable_surface_flux_tendency = true,
                advection_test = true,
                numerics = CA.AtmosNumerics(;
                    grid_mean_upwinding = :vanleer_limiter,
                    edmfx_upwinding = :first_order,
                    column_water_repair = true,
                ),
                dt = FT(60),
            )
            ᶜJ = Fields.local_geometry_field(axes(Y.c)).J
            @. Y.c.sgsʲs.:(1).ρa = FT(0)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(0))
            @. Y.c.sgsʲs.:(1).q_lcl = FT(0)
            @. Y.c.sgsʲs.:(1).q_icl = FT(0)
            @. Y.c.sgsʲs.:(1).q_rai = FT(0)
            @. Y.c.sgsʲs.:(1).q_sno = FT(0)
            @. Y.c.ρq_lcl = FT(0)
            @. Y.c.ρq_icl = FT(0)
            @. Y.c.ρq_rai = FT(0)
            @. Y.c.ρq_sno = FT(0)
            parent(Y.c.ρq_lcl)[4] = FT(5e-3)
            parent(Y.c.ρq_lcl)[5] = FT(5e-3)
            parent(Y.c.ρq_lcl)[6] = FT(-1e-3)
            parent(Y.c.ρq_rai)[4] = FT(5e-3)
            parent(Y.c.ρq_rai)[5] = FT(5e-3)
            parent(Y.c.ρq_rai)[6] = FT(-5e-4)
            # Tight vapor margin at k = 6 (`1e-5 << 1.5e-3`): unshifted `ᶜρqt`
            # would drive `q_vap < 0` after borrowing.
            @. Y.c.ρq_tot =
                Y.c.ρq_lcl + Y.c.ρq_icl + Y.c.ρq_rai + Y.c.ρq_sno + FT(1e-5) * Y.c.ρ
            @. Y.c.sgsʲs.:(1).q_tot = Y.c.ρq_tot / Y.c.ρ

            CA.set_precomputed_quantities!(Y, p, FT(0))
            fill!(p.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))

            ρ_d_before = vec(Array(parent(Y.c.ρ))) .- vec(Array(parent(Y.c.ρq_tot)))
            ρqv_before =
                vec(Array(parent(Y.c.ρq_tot))) .- (
                    vec(Array(parent(Y.c.ρq_lcl))) .+
                    vec(Array(parent(Y.c.ρq_icl))) .+
                    vec(Array(parent(Y.c.ρq_rai))) .+
                    vec(Array(parent(Y.c.ρq_sno)))
                )
            col_ρ_before = _col_sum(Y.c.ρ, ᶜJ)
            col_qt_before = _col_sum(Y.c.ρq_tot, ᶜJ)
            col_ql_before = _col_sum(Y.c.ρq_lcl, ᶜJ)
            col_qr_before = _col_sum(Y.c.ρq_rai, ᶜJ)

            CA.step_edmf_and_env_turbulence!(
                Y, p, FT(0), FT(60);
                couple_updraft_condensation = false,
            )

            ρ_d_after = vec(Array(parent(Y.c.ρ))) .- vec(Array(parent(Y.c.ρq_tot)))
            ρqv_after =
                vec(Array(parent(Y.c.ρq_tot))) .- (
                    vec(Array(parent(Y.c.ρq_lcl))) .+
                    vec(Array(parent(Y.c.ρq_icl))) .+
                    vec(Array(parent(Y.c.ρq_rai))) .+
                    vec(Array(parent(Y.c.ρq_sno)))
                )
            @test minimum(Array(parent(Y.c.ρq_lcl))) >= -FT(1e-12)
            @test minimum(Array(parent(Y.c.ρq_rai))) >= -FT(1e-12)
            @test minimum(ρqv_after) >= zero(FT)
            @test maximum(abs.(ρqv_after .- ρqv_before)) <= FT(1e-12)
            @test maximum(abs.(ρ_d_after .- ρ_d_before)) <= FT(1e-12)
            @test abs(_col_sum(Y.c.ρ, ᶜJ) - col_ρ_before) <= FT(1e-11) * col_ρ_before
            @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - col_qt_before) <= FT(1e-11)
            @test abs(_col_sum(Y.c.ρq_lcl, ᶜJ) - col_ql_before) <= FT(1e-11)
            @test abs(_col_sum(Y.c.ρq_rai, ᶜJ) - col_qr_before) <= FT(1e-11)
        end

        # 4. Draft-free cloudy/precipitating 1M column with `advance_gm_flux = true`:
        # `ᶜρ` returns to `ᶜρ_adv` to machine precision (no dry-air redistribution
        # from nonlinear species-split FCT or `ᶠr_qv` vapor scaling).
        let FT = Float64
            tc = CA.PrognosticEDMFX{1, true}(FT(0.05))
            edmfx = CA.EDMFXModel(;
                entr_model = CA.InvZEntrainment(),
                detr_model = CA.BuoyancyVelocityDetrainment(),
                sgs_mass_flux = true,
                sgs_diffusive_flux = false,
                nh_pressure = false,
                vertical_diffusion = false,
                scale_blending_method = CA.SmoothMinimumBlending(),
                updraft_picard_rounds = 0,
            )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 16,
                z_max = FT(1600),
                z_stretch = false,
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                disable_surface_flux_tendency = true,
                advection_test = true,
                numerics = CA.AtmosNumerics(;
                    grid_mean_upwinding = :vanleer_limiter,
                    edmfx_upwinding = :first_order,
                    column_water_repair = true,
                ),
                dt = FT(60),
            )
            ᶜJ = Fields.local_geometry_field(axes(Y.c)).J
            z_f = Fields.coordinate_field(axes(Y.f)).z
            z_c = Fields.coordinate_field(axes(Y.c)).z
            @. Y.c.sgsʲs.:(1).ρa = FT(0)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(0))
            @. Y.c.sgsʲs.:(1).q_lcl = FT(0)
            @. Y.c.sgsʲs.:(1).q_icl = FT(0)
            @. Y.c.sgsʲs.:(1).q_rai = FT(0)
            @. Y.c.sgsʲs.:(1).q_sno = FT(0)
            # Sharp opposite-gradient cloud and rain layers with small vapor so
            # species-split FCT and `ᶠr_qv` scaling differ from unsplit `A_FCT(q_tot)`.
            @. Y.c.ρq_lcl = ifelse((z_c >= FT(300)) & (z_c <= FT(700)), FT(4e-3), FT(0))
            @. Y.c.ρq_icl = ifelse((z_c >= FT(500)) & (z_c <= FT(900)), FT(3e-3), FT(0))
            @. Y.c.ρq_rai = ifelse((z_c >= FT(200)) & (z_c <= FT(600)), FT(3e-3), FT(0))
            @. Y.c.ρq_sno = ifelse((z_c >= FT(700)) & (z_c <= FT(1100)), FT(2e-3), FT(0))
            @. Y.c.ρq_tot =
                Y.c.ρq_lcl + Y.c.ρq_icl + Y.c.ρq_rai + Y.c.ρq_sno + FT(5e-4) * Y.c.ρ
            @. Y.c.sgsʲs.:(1).q_tot = Y.c.ρq_tot / Y.c.ρ

            CA.set_precomputed_quantities!(Y, p, FT(0))
            fill!(p.precomputed.sfc_mass_flux_sourceʲs.:(1), FT(0))

            Δt = FT(60)
            ᶠF̃ = @. ifelse(
                (z_f > FT(0)) & (z_f < FT(1600)),
                FT(0.8) * sin(FT(π) * z_f / FT(1600)),
                FT(0),
            )
            ᶜdiff = Operators.FaceDifferenceF2C()
            ᶜρ_adv = copy(Y.c.ρ)
            @. ᶜρ_adv -= (Δt / ᶜJ) * ᶜdiff(ᶠF̃)

            CA.step_edmf_and_env_turbulence!(
                Y, p, FT(0), Δt;
                ᶠF̃,
                couple_updraft_condensation = false,
                advance_gm_flux = true,
            )

            @test maximum(abs.(Array(parent(Y.c.ρ)) .- Array(parent(ᶜρ_adv)))) <=
                  FT(1e-12)
        end
    end
end  # @testset "Column Physics Step: EDMF Consistency and Stability"

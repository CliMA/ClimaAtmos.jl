#=
julia --project
using Revise; include("test/prognostic_equations/post_step_hook_tests.jl")
=#
using Test
using Dates
using LinearAlgebra
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields, Geometry, Spaces
import ClimaDiagnostics as CD
import ClimaTimeSteppers as CTS
import ClimaUtilities.TimeManager: ITime

@testset "StageOnlyUpdateHandler and NeverUpdateHandler signals" begin
    stage_only = CA.StageOnlyUpdateHandler()
    @test CTS.needs_update!(stage_only, CTS.EndOfStageSignal())
    @test !CTS.needs_update!(stage_only, CTS.EndOfStepSignal())
    @test !CTS.needs_update!(stage_only, CTS.WithDSSSignal())
    @test !CTS.needs_update!(stage_only, CTS.NewTimeStep(0.0))
    @test !CTS.needs_update!(stage_only, CTS.NewNewtonSolve())
    @test !CTS.needs_update!(stage_only, CTS.NewNewtonIteration())

    with_dss_only = CA.WithDSSOnlyUpdateHandler()
    @test CTS.needs_update!(with_dss_only, CTS.EndOfStageSignal())
    @test !CTS.needs_update!(with_dss_only, CTS.EndOfStepSignal())
    @test CTS.needs_update!(with_dss_only, CTS.WithDSSSignal())
    @test !CTS.needs_update!(with_dss_only, CTS.NewTimeStep(0.0))
    @test !CTS.needs_update!(with_dss_only, CTS.NewNewtonSolve())
    @test !CTS.needs_update!(with_dss_only, CTS.NewNewtonIteration())

    never = CA.NeverUpdateHandler()
    @test !CTS.needs_update!(never, CTS.EndOfStageSignal())
    @test !CTS.needs_update!(never, CTS.EndOfStepSignal())
    @test !CTS.needs_update!(never, CTS.WithDSSSignal())
    @test !CTS.needs_update!(never, CTS.NewTimeStep(0.0))
    @test !CTS.needs_update!(never, CTS.NewNewtonSolve())
    @test !CTS.needs_update!(never, CTS.NewNewtonIteration())

    @test CA.update_cache_signal_handler("stage") ===
          CA.StageOnlyUpdateHandler()
    @test CA.update_cache_signal_handler("step") === CA.NeverUpdateHandler()

    @test CA.update_constrain_state_signal_handler("stage") ===
          CA.StageOnlyUpdateHandler()
    @test CA.update_constrain_state_signal_handler("step") ===
          CA.NeverUpdateHandler()
    @test CA.update_constrain_state_signal_handler("dss") ===
          CA.WithDSSOnlyUpdateHandler()
end

@testset "End-of-step suppression in CTS on ARS343 and SSP333" begin
    for (alg_name, expected_stage_calls) in (
        (CTS.ARS343(), 3),
        (CTS.SSP333(), 2),
    )
        nm = CTS.NewtonsMethod(;
            max_iters = 1,
            update_j = CTS.UpdateEvery(CTS.NewNewtonIteration),
        )
        alg = CTS.IMEXAlgorithm(alg_name, nm)

        for (handler, expected_step_u_calls) in (
            (CA.StageOnlyUpdateHandler(), expected_stage_calls),
            (CA.NeverUpdateHandler(), 0),
        )
            events = Symbol[]
            W = Matrix{Float64}(-I, 1, 1)
            T_imp = CTS.ODEFunction(
                (du, u, p, t) -> (du .= -0.1 .* u);
                jac_prototype = W,
                Wfact = (J, u, p, dtγ, t) -> (J[1, 1] = -1.0 - 0.1 * dtγ),
            )
            f = CTS.ClimaODEFunction(;
                T_exp! = (du, u, p, t) -> (du .= 0.0),
                T_imp! = T_imp,
                cache! = (u, p, t) -> (push!(events, :cache); nothing),
                cache_imp! = (u, p, t) -> nothing,
                constrain_state! = (u, p, t) ->
                    (push!(events, :constrain); nothing),
                update_cache = handler,
                update_constrain_state = handler,
            )
            post_cb = CTS.DiscreteCallback(
                (u, t, integrator) -> true,
                integrator -> begin
                    push!(events, :post_hook)
                    f.constrain_state!(integrator.u, integrator.p, integrator.t)
                    f.cache!(integrator.u, integrator.p, integrator.t)
                end,
            )
            user_cb = CTS.DiscreteCallback(
                (u, t, integrator) -> true,
                integrator -> (push!(events, :user_cb); nothing),
            )
            prob = CTS.ODEProblem(f, [1.0], (0.0, 10.0), nothing)
            integrator = CTS.init(
                prob,
                alg;
                dt = 10.0,
                callback = CTS.CallbackSet(post_cb, user_cb),
            )
            empty!(events)
            CTS.step!(integrator)

            hook_pos = findfirst(==(:post_hook), events)
            @test !isnothing(hook_pos)
            pre_hook = events[1:(hook_pos - 1)]
            post_hook = events[(hook_pos + 1):end]
            @test count(==(:cache), pre_hook) == expected_step_u_calls
            @test count(==(:constrain), pre_hook) == expected_step_u_calls
            @test post_hook == [:constrain, :cache, :user_cb]
        end
    end
end

@testset "AtmosSimulation post-step plumbing on ARS343 and SSP333" begin
    FT = Float64
    ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    grid = CA.ColumnGrid(
        FT;
        context = ctx,
        z_elem = 16,
        z_max = 6000.0,
        z_stretch = false,
    )
    params = CA.ClimaAtmosParameters(FT)
    model = CA.AtmosModel(
        grid;
        params,
        disable_surface_flux_tendency = true,
    )

    mktempdir() do tmpdir
        # Default simulation wraps dynamics + post-ARK physics in
        # `CTS.LieTrotterGodunov` / `CTS.OperatorSplitFunction` (no privileged
        # post-step callback); Rosenbrock (`SSPKnoth`) is configured via
        # `ode_configuration` and requires a `SparseJacobian`.
        sim_default = CA.AtmosSimulation(
            model;
            dt = 50,
            t_end = 100,
            output_dir = joinpath(tmpdir, "default_on"),
            default_callbacks = false,
        )
        @test hasproperty(sim_default.integrator.p.precomputed, :post_step)
        @test sim_default.integrator.alg isa CTS.LieTrotterGodunov
        @test sim_default.integrator.sol.prob.f isa CTS.OperatorSplitFunction
        @test sim_default.integrator.sol.prob.f.fs[2] isa CTS.StepFunction
        @test sim_default.integrator.sol.prob.f.fs[2].step! === CA.post_ark_step!
        @test CA.post_step_integrator_cache(sim_default.integrator.p) ===
              CA.dynamics_cache(sim_default.integrator)
        let saved_rc = sim_default.integrator.p.precomputed.post_step.cache_box.rc
            sim_default.integrator.p.precomputed.post_step.cache_box.rc = nothing
            try
                @test_throws "bind_post_step_integrator!" CA.post_ark_step!(
                    sim_default.integrator.u,
                    sim_default.integrator.p,
                    FT(0),
                    FT(50),
                )
            finally
                sim_default.integrator.p.precomputed.post_step.cache_box.rc = saved_rc
            end
        end
        ros_alg_cfg = @test_logs (:warn, r"always updates the Jacobian") match_mode =
            :any CA.ode_configuration(
            FT,
            "SSPKnoth",
            "stage",
            1,
            false,
            false,
            1.5,
            0.1,
            false,
            1e-5,
            1.0,
        )
        @test ros_alg_cfg isa CTS.RosenbrockAlgorithm
        @test CA.imex_gamma(ros_alg_cfg) == ros_alg_cfg.tableau.Γ[1, 1]
        @test_throws ArgumentError CA.AtmosSimulation(
            model;
            dt = 50,
            t_end = 100,
            ode_config = ros_alg_cfg,
            jacobian = CA.AutoDenseJacobian(),
            output_dir = joinpath(tmpdir, "rejected_rosenbrock_dense"),
            default_callbacks = false,
        )

        for (alg_name, constraint) in (
            (CTS.ARS343(), CTS.Unconstrained()),
            (CTS.SSP333(), CTS.Unconstrained()),
        )
            ode_config = CTS.IMEXAlgorithm(
                alg_name,
                CTS.NewtonsMethod(;
                    max_iters = 1,
                    update_j = CTS.UpdateEvery(CTS.NewNewtonIteration),
                ),
                constraint,
            )
            alg_tag = string(nameof(typeof(alg_name)))

            # 1. `default_callbacks = false` with user callback, `tstops` step
            # reduction, stage-index reset, and exact `b_imp`/`T_imp` density
            # increment on both `ARS343` (`IMEXARKCache`) and `SSP333`
            # (`IMEXSSPRKCache`, including explicit-diagonal stage 1).
            call_order = Symbol[]
            recorded_dts = FT[]
            stage_indices_at_entry = Int[]
            ρ_prev = Vector{FT}()
            scale_last_step = FT(1 + 1e-4)
            user_saw_scaled_ρ = Ref(false)
            user_saw_refreshed_p = Ref(false)

            hook_fn! = function (Y, p, t, Δt, integrator_cache)
                push!(call_order, :post_step_hook)
                push!(recorded_dts, Δt)
                push!(
                    stage_indices_at_entry,
                    p.precomputed.post_step.stage_imp_idx,
                )
                @test integrator_cache === CA.post_step_integrator_cache(p)
                @test CA.has_implicit_stage_tendencies(integrator_cache)

                # Reconstruct `Δρ = Δt * Σᵢ b_imp[i] * T_imp[i].c.ρ` and check
                # exact agreement with the step density change in 1D.
                Δρ_imp = zeros(FT, length(ρ_prev))
                weight_sum = Ref(zero(FT))
                visited_stages = Int[]
                CA.foreach_b_imp_stage(integrator_cache) do i, w_i, T_imp_i
                    push!(visited_stages, i)
                    weight_sum[] += FT(w_i)
                    Δρ_imp .+= Δt .* FT(w_i) .* vec(Array(parent(T_imp_i.c.ρ)))
                end
                @test weight_sum[] ≈ one(FT) atol = 1e-14
                if alg_name isa CTS.ARS343
                    @test visited_stages == [2, 3, 4]
                else
                    @test visited_stages == [1, 2, 3]
                end
                ρ_now = vec(Array(parent(Y.c.ρ)))
                @test maximum(abs, Δρ_imp) > FT(1e-6)
                @test (ρ_now .- ρ_prev) ≈ Δρ_imp rtol = 1e-12 atol = 1e-14

                # Simulate stage-pairing counter advances during a step so the
                # next step verifies `reset_post_step_stage_index!`.
                CA.advance_post_step_stage_index!(p)
                CA.advance_post_step_stage_index!(p)

                # On the final step (`t == 200 s`), scale density and total
                # energy so downstream user and saving callbacks verify
                # ordering and cache refresh.
                if FT(t) ≈ FT(200)
                    @. Y.c.ρ *= scale_last_step
                    @. Y.c.ρe_tot *= scale_last_step
                end
                ρ_prev .= vec(Array(parent(Y.c.ρ)))
            end

            p_before_scale = Ref(zero(FT))
            user_cb = CTS.DiscreteCallback(
                (u, t, integrator) -> true,
                integrator -> begin
                    push!(call_order, :user_cb)
                    if FT(integrator.t) ≈ FT(135)
                        p_before_scale[] =
                            vec(Array(parent(integrator.p.precomputed.ᶜp)))[1]
                    elseif FT(integrator.t) ≈ FT(200)
                        ρ_cb = vec(Array(parent(integrator.u.c.ρ)))
                        user_saw_scaled_ρ[] = ρ_cb ≈ ρ_prev
                        # `finish_post_ark_step!` refreshes `ᶜp` after `hook_fn!`
                        # scales `(ρ, ρe_tot)` at fixed `(e_tot, u)`, scaling
                        # ideal-gas pressure in level 1 by `scale_last_step`.
                        p_after =
                            vec(Array(parent(integrator.p.precomputed.ᶜp)))[1]
                        thp = CA.CAP.thermodynamics_params(integrator.p.params)
                        T_1 = vec(Array(parent(integrator.p.precomputed.ᶜT)))[1]
                        p_expected =
                            CA.TD.air_pressure(thp, T_1, ρ_cb[1])
                        user_saw_refreshed_p[] =
                            isapprox(p_after, p_expected; rtol = 1e-12)
                    end
                end,
            )

            start_date = DateTime(2010, 1, 1)
            sim = CA.AtmosSimulation(
                model;
                dt = 100,
                t_start = 0,
                t_end = 200,
                start_date,
                ode_config,
                output_dir = joinpath(tmpdir, "custom_cbs_$alg_tag"),
                default_callbacks = false,
                callbacks = (user_cb,),
                post_step_hook! = hook_fn!,
            )

            @test hasproperty(sim.integrator.p.precomputed, :post_step)
            f_dyn = sim.integrator.sol.prob.f.fs[1]
            @test f_dyn.update_cache === CA.StageOnlyUpdateHandler()
            @test f_dyn.update_constrain_state === CA.NeverUpdateHandler()

            # Impose a smooth interior vertical velocity wave so continuity
            # tendencies `T_imp[i].c.ρ` are non-zero on every stage.
            z_f = Fields.coordinate_field(sim.integrator.u.f).z
            z_max = Spaces.z_max(axes(z_f))
            @. sim.integrator.u.f.u₃ = Geometry.Covariant3Vector(
                Geometry.WVector(FT(2.0) * sin(FT(π) * z_f / z_max)),
            )
            CA.set_precomputed_quantities!(
                sim.integrator.u,
                sim.integrator.p,
                sim.integrator.t,
            )
            ρ_prev = copy(vec(Array(parent(sim.integrator.u.c.ρ))))

            tstop_135 =
                first(promote(ITime(135; epoch = start_date), sim.integrator.t))
            CTS.add_tstop!(sim.integrator, tstop_135)

            CA.solve_atmos!(sim)

            @test recorded_dts ≈ FT[100, 35, 65]
            @test stage_indices_at_entry == [0, 0, 0]
            @test call_order == [
                :post_step_hook,
                :user_cb,
                :post_step_hook,
                :user_cb,
                :post_step_hook,
                :user_cb,
            ]
            @test user_saw_scaled_ρ[]
            @test user_saw_refreshed_p[]
            @test vec(Array(parent(sim.integrator.sol.u[end].c.ρ))) ≈ ρ_prev

            # 2. `default_callbacks = true` + `IntegratorWithDiagnostics`:
            # verify `post_ark_step!` runs before scheduled diagnostics.
            diag_events = Symbol[]
            ρ_expected_diag = Vector{FT}()
            diag_hook! = function (Y, p, t, Δt, integrator_cache)
                push!(diag_events, :post_step_hook)
                @. Y.c.ρ *= FT(1.01)
                @. Y.c.ρe_tot *= FT(1.01)
                ρ_expected_diag = copy(vec(Array(parent(Y.c.ρ))))
            end
            diag_spec = Dict{String, Any}(
                "short_name" => "rhoa",
                "period" => "1steps",
                "writer" => "dict",
            )
            sim_diag = CA.AtmosSimulation(
                model;
                dt = 50,
                t_start = 0,
                t_end = 50,
                start_date,
                ode_config,
                output_dir = joinpath(tmpdir, "diag_cbs_$alg_tag"),
                default_callbacks = true,
                callback_kwargs = (; log_progress = false, check_nan_every = 1),
                diagnostics = CA.DiagnosticsConfig(;
                    default = false,
                    additional = [diag_spec],
                ),
                post_step_hook! = diag_hook!,
            )
            @test sim_diag.integrator.alg isa CTS.LieTrotterGodunov
            CA.solve_atmos!(sim_diag)
            @test diag_events == [:post_step_hook]

            dict_writer = sim_diag.output_writers[1]
            rhoa_key = only(collect(keys(dict_writer.dict)))
            diag_series = collect(values(dict_writer.dict[rhoa_key]))
            @test length(diag_series) >= 2
            diag_rhoa_step1 = vec(Array(parent(diag_series[end])))
            @test diag_rhoa_step1 ≈ ρ_expected_diag rtol = 1e-12
        end

        # Direct `IMEXSSPRKCache` (`SSP` constraint) integration check with
        # float time span, verifying `LieTrotterGodunov` and
        # `foreach_b_imp_stage` on `IMEXSSPRKCache` as well.
        ssp_alg = CTS.IMEXAlgorithm(
            CTS.SSP333(),
            CTS.NewtonsMethod(;
                max_iters = 1,
                update_j = CTS.UpdateEvery(CTS.NewNewtonIteration),
            ),
        )
        Y_ssp = CA.initial_state(model)
        z_f_ssp = Fields.coordinate_field(Y_ssp.f).z
        z_max_ssp = Spaces.z_max(axes(z_f_ssp))
        @. Y_ssp.f.u₃ = Geometry.Covariant3Vector(
            Geometry.WVector(FT(2.0) * sin(FT(π) * z_f_ssp / z_max_ssp)),
        )
        ρ_prev_ssp = copy(vec(Array(parent(Y_ssp.c.ρ))))
        ssp_dts = FT[]
        ssp_hook! = function (Y, p, t, Δt, integrator_cache)
            push!(ssp_dts, Δt)
            @test integrator_cache isa CTS.IMEXSSPRKCache
            @test integrator_cache === CA.post_step_integrator_cache(p)
            Δρ_imp = zeros(FT, length(ρ_prev_ssp))
            visited = Int[]
            CA.foreach_b_imp_stage(integrator_cache) do i, w_i, T_imp_i
                push!(visited, i)
                Δρ_imp .+= Δt .* FT(w_i) .* vec(Array(parent(T_imp_i.c.ρ)))
            end
            @test visited == [1, 2, 3]
            @test (vec(Array(parent(Y.c.ρ))) .- ρ_prev_ssp) ≈ Δρ_imp rtol =
                1e-12 atol = 1e-14
            ρ_prev_ssp .= vec(Array(parent(Y.c.ρ)))
        end
        p_ssp = CA.build_cache(
            Y_ssp,
            model,
            params,
            FT(100),
            DateTime(2010, 1, 1),
            nothing;
            ode_algo = ssp_alg,
            post_step_hook! = ssp_hook!,
        )
        int_args, int_kwargs = CA.args_integrator(
            Y_ssp,
            p_ssp,
            (FT(0), FT(200)),
            ssp_alg,
            nothing,
            CA.ManualSparseJacobian(),
            false,
            model.prescribed_flow,
            FT(100),
            "stage",
            "step",
        )
        int_ssp = CA.bind_post_step_integrator!(CTS.init(int_args...; int_kwargs...))
        CTS.add_tstop!(int_ssp, FT(135))
        CTS.solve!(int_ssp)
        @test ssp_dts ≈ FT[100, 35, 65]
        # Step-scoped scalars in `PostStepPhysicsContext` return to their
        # post-init values at step boundaries so coupled checkpoint restore
        # sees identical immutable fields.
        ps_ssp = CA.post_step_context(p_ssp)
        @test ps_ssp.last_dt == 0.0
        @test ps_ssp.stage_imp_idx == 0
        @test ps_ssp.in_stage_loop == true
        @test p_ssp.precomputed.stage_entry_χ_e_mask[] == UInt16(0)
    end
end

@testset "Rosenbrock SSPKnoth post-step vertical transport and 1M EDMFX" begin
    FT = Float64
    ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    grid = CA.ColumnGrid(
        FT;
        context = ctx,
        z_elem = 16,
        z_max = 6000.0,
        z_stretch = false,
    )
    params = CA.ClimaAtmosParameters(FT)
    ros_alg = CTS.RosenbrockAlgorithm(CTS.tableau(CTS.SSPKnoth()))

    mktempdir() do tmpdir
        # 1. 1D dry column: exact `Δρ = Δt * (Σ_i b_i f_imp(U_i)_ρ + (J_W k_b)_ρ)`
        # identity and `tstop` step reduction (`[100, 35, 65]`).
        dry_model = CA.AtmosModel(
            grid;
            params,
            disable_surface_flux_tendency = true,
        )
        ros_dts = FT[]
        ρ_prev_ros = Vector{FT}()
        ros_hook! = function (Y, p, t, Δt, integrator_cache)
            push!(ros_dts, Δt)
            @test integrator_cache isa CTS.RosenbrockCache
            @test CA.has_rosenbrock_implicit_stages(integrator_cache)
            @test CA.transports_scalars_post_ark(p, integrator_cache)

            post_step = CA.post_step_context(p)
            N = length(integrator_cache.k)
            bs = ntuple(i -> FT(post_step.ros_b[i]), N)
            @test sum(bs) ≈ one(FT) atol = 1e-14

            # Snapshot `ᶜD_stages` before `step_vertical_scalar_transport!`
            # overwrites `ᶜD_stages[1]`.
            D_orig =
                map(f -> copy(vec(Array(parent(f)))), p.precomputed.rosenbrock.ᶜD_stages)
            k_b_u₃ = copy(integrator_cache.k[1].f.u₃)
            @. k_b_u₃ = bs[1] * integrator_cache.k[1].f.u₃
            for i in 2:N
                @. k_b_u₃ += bs[i] * integrator_cache.k[i].f.u₃
            end
            W_mat = integrator_cache.W.cache.matrix.matrix
            W_ρ_u₃ = W_mat[CA.MatrixFields.@name(c.ρ), CA.MatrixFields.@name(f.u₃)]
            ᶜJ_k_b_ρ = similar(Y.c.ρ)
            inv_dtγ = inv(FT(post_step.ros_γ) * Δt)
            @. ᶜJ_k_b_ρ = inv_dtγ * (W_ρ_u₃ * k_b_u₃)

            Δρ_imp = Δt .* vec(Array(parent(ᶜJ_k_b_ρ)))
            for i in 1:N
                Δρ_imp .+= Δt .* bs[i] .* D_orig[i]
            end
            ρ_now = vec(Array(parent(Y.c.ρ)))
            @test maximum(abs, Δρ_imp) > FT(1e-6)
            @test (ρ_now .- ρ_prev_ros) ≈ Δρ_imp rtol = 1e-12 atol = 1e-14

            # Exercise the full vertical scalar transport path and verify
            # column mass conservation (`∑ ρ` unchanged by `ᶜadvdivᵥ(ᶠF̃)`).
            mass_before = sum(Y.c.ρ)
            ᶠF̃ = CA.step_vertical_scalar_transport!(Y, p, Δt, integrator_cache)
            @test sum(Y.c.ρ) ≈ mass_before rtol = 1e-13
            @test maximum(abs, parent(ᶠF̃)) > zero(FT)
            ρ_prev_ros .= vec(Array(parent(Y.c.ρ)))
        end

        start_date = DateTime(2010, 1, 1)
        sim_ros = CA.AtmosSimulation(
            dry_model;
            dt = 100,
            t_start = 0,
            t_end = 200,
            start_date,
            ode_config = ros_alg,
            output_dir = joinpath(tmpdir, "ros_1d_dry"),
            default_callbacks = false,
            post_step_hook! = ros_hook!,
        )
        @test !isnothing(sim_ros.integrator.p.precomputed.rosenbrock)
        @test isnothing(sim_ros.integrator.sol.prob.f.fs[1].initialize_imp!)
        z_f = Fields.coordinate_field(sim_ros.integrator.u.f).z
        z_max = Spaces.z_max(axes(z_f))
        @. sim_ros.integrator.u.f.u₃ = Geometry.Covariant3Vector(
            Geometry.WVector(FT(2.0) * sin(FT(π) * z_f / z_max)),
        )
        CA.set_precomputed_quantities!(
            sim_ros.integrator.u,
            sim_ros.integrator.p,
            sim_ros.integrator.t,
        )
        ρ_prev_ros = copy(vec(Array(parent(sim_ros.integrator.u.c.ρ))))
        tstop_135 =
            first(promote(ITime(135; epoch = start_date), sim_ros.integrator.t))
        CTS.add_tstop!(sim_ros.integrator, tstop_135)
        CA.solve_atmos!(sim_ros)
        @test ros_dts ≈ FT[100, 35, 65]

        # 2. End-to-end moist 1M + PrognosticEDMFX column with `SSPKnoth`:
        # verify positivity of all moisture/TKE/area fields and mass/water
        # conservation (accounting for surface precipitation loss).
        turbconv_model = CA.PrognosticEDMFX{1, true}(FT(1e-5))
        edmfx_model = CA.EDMFXModel(;
            entr_model = CA.InvZEntrainment(),
            detr_model = CA.BuoyancyVelocityDetrainment(),
            sgs_mass_flux = true,
            sgs_diffusive_flux = true,
            nh_pressure = true,
            vertical_diffusion = false,
            filter = false,
            scale_blending_method = CA.SmoothMinimumBlending(),
        )
        moist_model = CA.AtmosModel(
            grid;
            params,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            turbconv_model,
            edmfx_model,
            disable_surface_flux_tendency = true,
        )
        sim_moist = CA.AtmosSimulation(
            moist_model;
            dt = 20,
            t_start = 0,
            t_end = 100,
            start_date,
            ode_config = ros_alg,
            output_dir = joinpath(tmpdir, "ros_1m_edmfx"),
            default_callbacks = false,
        )
        # Seed a moist interior cloud layer and vertical updraft pulse so
        # vertical transport, EDMF mass flux, and 1M microphysics are all active.
        Y0 = sim_moist.integrator.u
        z_c = Fields.coordinate_field(Y0.c).z
        z_f_m = Fields.coordinate_field(Y0.f).z
        @. Y0.c.ρq_tot = Y0.c.ρ * FT(0.012) * exp(-z_c / FT(2500))
        @. Y0.c.ρq_lcl =
            Y0.c.ρ * FT(5e-4) * exp(-((z_c - FT(1500)) / FT(600))^2)
        @. Y0.c.sgsʲs.:(1).q_tot = Y0.c.ρq_tot / Y0.c.ρ
        @. Y0.c.sgsʲs.:(1).q_lcl = Y0.c.ρq_lcl / Y0.c.ρ
        @. Y0.f.u₃ = Geometry.Covariant3Vector(
            Geometry.WVector(FT(0.5) * sin(FT(π) * z_f_m / z_max)),
        )
        CA.set_precomputed_quantities!(
            sim_moist.integrator.u,
            sim_moist.integrator.p,
            sim_moist.integrator.t,
        )
        total_dry_before = sum(Y0.c.ρ .- Y0.c.ρq_tot)
        total_water_before = sum(Y0.c.ρq_tot)

        # Integrate step-by-step to accumulate surface precipitation loss.
        precip_loss = zero(FT)
        for _ in 1:5
            CTS.step!(sim_moist.integrator)
            pc = sim_moist.integrator.p.precomputed
            # Surface rain/snow fluxes are positive downward [kg m⁻² s⁻¹].
            rain_sfc = first(parent(pc.surface_rain_flux))
            snow_sfc = first(parent(pc.surface_snow_flux))
            precip_loss += FT(20) * (abs(rain_sfc) + abs(snow_sfc))
        end

        Yf_end = sim_moist.integrator.u
        @test all(isfinite, parent(Yf_end.c.ρ))
        @test all(isfinite, parent(Yf_end.c.ρe_tot))
        @test minimum(parent(Yf_end.c.ρ)) > zero(FT)
        @test minimum(parent(Yf_end.c.ρq_tot)) >= -FT(1e-12)
        @test minimum(parent(Yf_end.c.ρq_lcl)) >= -FT(1e-12)
        @test minimum(parent(Yf_end.c.ρq_icl)) >= -FT(1e-12)
        @test minimum(parent(Yf_end.c.ρq_rai)) >= -FT(1e-12)
        @test minimum(parent(Yf_end.c.ρq_sno)) >= -FT(1e-12)
        @test minimum(parent(Yf_end.c.ρtke)) >= -FT(1e-12)
        @test minimum(parent(Yf_end.c.sgsʲs.:(1).ρa)) >= -FT(1e-12)

        # Dry air mass is strictly conserved; total water decreases only by
        # surface precipitation.
        total_dry_after = sum(Yf_end.c.ρ .- Yf_end.c.ρq_tot)
        total_water_after = sum(Yf_end.c.ρq_tot)
        @test total_dry_after ≈ total_dry_before rtol = 1e-11
        @test total_water_after + precip_loss ≈ total_water_before rtol = 1e-10
    end
end

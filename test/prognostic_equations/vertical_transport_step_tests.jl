#=
julia +1.13 --project=.buildkite
using Revise; include("test/prognostic_equations/vertical_transport_step_tests.jl")
=#
include("vertical_transport_test_helpers.jl")

@testset "Duplicate-node steep C⁰ terrain F̃ closure and continuity" begin
    ctx = ClimaComms.SingletonCommsContext()

    for (grid_label, FT, ode_config, make_grid) in (
        (
            "Box3D steep CosineTopography + LinearWarp + stretched z",
            Float64,
            _imex_alg(CTS.ARS343()),
            FT -> CA.BoxGrid(
                FT;
                context = ctx,
                x_elem = 2,
                y_elem = 2,
                x_max = 40e3,
                y_max = 40e3,
                z_elem = 12,
                z_max = 20e3,
                nh_poly = 3,
                z_mesh = _stretched_z_mesh(FT, 12, 20e3),
                topography = CA.CosineTopography{3, FT}(;
                    h_max = 1800.0,
                    λ = 20e3,
                ),
                mesh_warp_type = CA.LinearWarp(),
            ),
        ),
        (
            "Deep-atmosphere SphereGrid DCMIP200 mountain + SLEVEWarp + stretched z",
            Float32,
            _imex_alg(CTS.SSP333()),
            FT -> CA.SphereGrid(
                FT;
                context = ctx,
                h_elem = 2,
                z_elem = 10,
                z_max = 24e3,
                nh_poly = 3,
                z_mesh = _stretched_z_mesh(FT, 10, 24e3),
                deep_atmosphere = true,
                topography = CA.DCMIP200Topography(),
                mesh_warp_type = CA.SLEVEWarp{FT}(),
            ),
        ),
    )
        @testset "$grid_label ($FT)" begin
            grid = make_grid(FT)
            params = CA.ClimaAtmosParameters(FT)
            model = CA.AtmosModel(
                grid;
                params,
                microphysics_model = CA.EquilibriumMicrophysics0M(),
                chemistry_model = CA.GasPhaseChem(),
                disable_surface_flux_tendency = true,
            )
            mktempdir() do tmpdir
                pre_dss_jump_Y = Ref(FT(NaN))
                pre_dss_jump_F = Ref(FT(NaN))
                raw_col_sum_rel = Ref(FT(NaN))
                proj_div_err_rel = Ref(FT(NaN))
                direct_div_err_rel = Ref(FT(NaN))
                bc_bot_max = Ref(FT(NaN))
                bc_top_max = Ref(FT(NaN))
                f_peak = Ref(FT(0))

                hook! = function (Y, p, t, Δt, integrator_cache)
                    # Column sum `Σ_k ᶜJ_k D_raw_k` pre-projection.
                    ᶜD_raw_chk = similar(Y.c.ρ)
                    CA._accumulate_stage_tendency!(
                        ᶜD_raw_chk,
                        p,
                        integrator_cache,
                        @name(ρ),
                    )
                    ᶜJ = Fields.local_geometry_field(Y.c).J
                    J_arr = _host_arr(ᶜJ)
                    D_raw_arr = _host_arr(ᶜD_raw_chk)
                    col_sums = sum(J_arr .* D_raw_arr; dims = 1)
                    col_norms = sum(J_arr .* abs.(D_raw_arr); dims = 1)
                    raw_col_sum_rel[] =
                        maximum(abs.(col_sums)) /
                        max(maximum(col_norms), eps(FT))

                    # Run post-ARK vertical scalar transport.
                    ᶠF̃ = CA.step_vertical_scalar_transport!(
                        Y,
                        p,
                        Δt,
                        integrator_cache,
                    )
                    @test ᶠF̃ === p.scratch.ᶠF̃

                    F_arr = _host_arr(ᶠF̃)
                    f_peak[] = maximum(abs, F_arr)
                    bc_bot_max[] = maximum(abs, view(F_arr, 1:1, :, :, :, :))
                    bc_top_max[] =
                        maximum(
                            abs,
                            view(F_arr, size(F_arr, 1):size(F_arr, 1), :, :, :, :),
                        )

                    # Check `ρ^{n+1} - ρ⁰ == -Δt ᶜadvdivᵥ(ᶠF̃)`.
                    ᶜdiv_F = similar(Y.c.ρ)
                    @. ᶜdiv_F = -CA.ᶜadvdivᵥ(ᶠF̃)
                    ᶜρ0_chk = similar(Y.c.ρ)
                    Δt_ft = FT(Δt)
                    CA.foreach_column_sweep(
                        ᶜρ0_chk,
                        Y.c.ρ,
                        ᶠF̃,
                        Fields.local_geometry_field(Y.c),
                        Fields.local_geometry_field(Y.f),
                    ) do ρ0_fv, ρ_fv, F_fv, lg_fv, flg_fv
                        for k in 1:CA.column_length(ρ_fv)
                            JF_bot = flg_fv[k].J * F_fv[k].u³
                            JF_top = flg_fv[k + 1].J * F_fv[k + 1].u³
                            ρ0_fv[k] =
                                ρ_fv[k] +
                                (Δt_ft * lg_fv[k].invJ) * (JF_top - JF_bot)
                        end
                    end
                    ρ0_arr = _host_arr(ᶜρ0_chk)
                    ρ_new_arr = _host_arr(Y.c.ρ)
                    div_arr = _host_arr(ᶜdiv_F)
                    proj_div_err_rel[] =
                        maximum(
                            abs,
                            (ρ_new_arr .- ρ0_arr) .- Δt .* div_arr,
                        ) / max(maximum(abs, Δt .* div_arr), eps(FT))
                    α_proj =
                        sum(Float64.(J_arr) .* Float64.(D_raw_arr); dims = 1) ./
                        sum(Float64.(J_arr) .* Float64.(ρ_new_arr); dims = 1)
                    D_proj_arr = D_raw_arr .- FT.(α_proj) .* ρ_new_arr
                    direct_div_err_rel[] =
                        maximum(abs, div_arr .- D_proj_arr) /
                        max(maximum(abs, D_proj_arr), eps(FT))

                    # Element-boundary continuity of `Y` AND `ᶠF̃` BEFORE
                    # `OperatorSplitFunction` calls `dss!(Y, p, t)`.
                    Y_dss = copy(Y)
                    CA.dss!(Y_dss, p, t)
                    pre_dss_jump_Y[] =
                        maximum(
                            abs,
                            _host_arr(Y.c.ρe_tot) .- _host_arr(Y_dss.c.ρe_tot),
                        ) / maximum(abs, _host_arr(Y.c.ρe_tot))

                    ᶠF_scalar = similar(p.scratch.ᶠtemp_scalar)
                    @. ᶠF_scalar = ᶠF̃.components.data.:1
                    ᶠF_dss = copy(ᶠF_scalar)
                    Spaces.weighted_dss!(ᶠF_dss)
                    pre_dss_jump_F[] =
                        maximum(
                            abs,
                            _host_arr(ᶠF_scalar) .- _host_arr(ᶠF_dss),
                        ) / max(f_peak[], eps(FT))
                end

                sim = CA.AtmosSimulation(
                    model;
                    dt = FT(20),
                    t_end = FT(20),
                    ode_config,
                    output_dir = joinpath(tmpdir, "terrain_run"),
                    default_callbacks = false,
                    post_step_hook! = hook!,
                )
                Y = sim.integrator.u
                p = sim.integrator.p
                @test sim.integrator.sol.prob.f.fs[1].T_post_imp! === nothing

                # Horizontal wind, vertical wave, and moisture/tracer
                # gradients over terrain drive non-zero `T_imp` tendencies.
                z_c = Fields.coordinate_field(Y.c).z
                z_f = Fields.coordinate_field(Y.f).z
                z_max = FT(Spaces.z_max(axes(Y.f)))
                ᶜlg = Fields.local_geometry_field(Y.c)
                @. Y.c.uₕ = Geometry.Covariant12Vector(
                    Geometry.UVVector(FT(12), FT(5)),
                    ᶜlg,
                )
                @. Y.f.u₃ = Geometry.Covariant3Vector(
                    Geometry.WVector(
                        FT(1.5) * sin(FT(π) * z_f / z_max),
                    ),
                )
                @. Y.c.ρq_tot =
                    Y.c.ρ * FT(1e-4) * exp(-z_c / FT(3000))
                @. Y.c.ρq_gas_A =
                    Y.c.ρ * (FT(1) + FT(0.5) * cos(FT(2π) * z_c / z_max))
                CA.dss!(Y, p, sim.integrator.t)
                CA.set_precomputed_quantities!(Y, p, sim.integrator.t)

                mass_init = _column_integral(Y.c.ρ)
                qt_init = _column_integral(Y.c.ρq_tot)
                tr_init = _column_integral(Y.c.ρq_gas_A)
                e_init = _column_integral(Y.c.ρe_tot)

                CA.solve_atmos!(sim)

                rtol_ft = FT === Float32 ? FT(2e-5) : FT(1e-12)
                @test f_peak[] > FT(1e-5)
                @test bc_bot_max[] == zero(FT)
                @test bc_top_max[] == zero(FT)
                @test raw_col_sum_rel[] <=
                      (FT === Float32 ? FT(1e-4) : FT(1e-12))
                @test proj_div_err_rel[] <=
                      (FT === Float32 ? FT(5e-5) : FT(1e-13))
                @test direct_div_err_rel[] <=
                      (FT === Float32 ? FT(1e-6) : FT(1e-13))
                @test pre_dss_jump_Y[] <=
                      (FT === Float32 ? FT(5e-6) : FT(1e-13))
                @test pre_dss_jump_F[] <=
                      (FT === Float32 ? FT(5e-6) : FT(1e-13))

                @test isapprox(_column_integral(Y.c.ρ), mass_init; rtol = rtol_ft)
                @test isapprox(_column_integral(Y.c.ρq_tot), qt_init; rtol = rtol_ft)
                @test isapprox(_column_integral(Y.c.ρq_gas_A), tr_init; rtol = rtol_ft)
                @test isapprox(_column_integral(Y.c.ρe_tot), e_init; rtol = rtol_ft)
            end
        end
    end
end

@testset "χ ≡ 1 preservation with top cell on ARS343 & SSP333 (Float32 & Float64)" begin
    ctx = ClimaComms.SingletonCommsContext()

    for (FT, alg_label, use_ssprk) in (
        (Float64, "ARS343", false),
        (Float32, "SSP333", true),
    )
        tol = FT === Float32 ? FT(1e-6) : FT(1e-14)
        grid = CA.ColumnGrid(
            FT;
            context = ctx,
            z_elem = 32,
            z_max = 35000.0,
            z_mesh = _stretched_z_mesh(FT, 32, 35000.0),
        )
        params = CA.ClimaAtmosParameters(FT)
        numerics = CA.AtmosNumerics(;
            grid_mean_upwinding = :vanleer_limiter,
        )
        model = CA.AtmosModel(
            grid;
            params,
            numerics,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            chemistry_model = CA.GasPhaseChem(),
            advection_test = true,
            disable_surface_flux_tendency = true,
        )
        mktempdir() do tmpdir
            recorded_masks = UInt16[]
            Y_pre = Ref{Any}(nothing)
            mask_pre = Ref(UInt16(0))
            hook! = function (Y, p, _t, Δt, integrator_cache)
                push!(recorded_masks, p.precomputed.stage_entry_χ_e_mask[])
                if FT === Float64
                    Y_pre[] = deepcopy(Y)
                    mask_pre[] = p.precomputed.stage_entry_χ_e_mask[]
                end
                CA.step_vertical_scalar_transport!(
                    Y,
                    p,
                    Δt,
                    integrator_cache,
                )
            end

            integrator = if use_ssprk
                _make_ssprk_integrator(
                    model,
                    CTS.SSP333(),
                    FT(40),
                    FT(80);
                    post_step_hook! = hook!,
                )
            else
                sim = CA.AtmosSimulation(
                    model;
                    dt = FT(40),
                    t_end = FT(80),
                    ode_config = _imex_alg(CTS.ARS343()),
                    output_dir = joinpath(tmpdir, "chi1_$(alg_label)_vanleer_limiter"),
                    default_callbacks = false,
                    post_step_hook! = hook!,
                )
                sim.integrator
            end
            Y = integrator.u
            p = integrator.p
            z_f = Fields.coordinate_field(Y.f).z
            z_max = FT(Spaces.z_max(axes(Y.f)))

            # Vertical velocity spanning troposphere and stratosphere.
            @. Y.f.u₃ = Geometry.Covariant3Vector(
                Geometry.WVector(
                    FT(8.0) * sin(FT(π) * z_f / z_max),
                ),
            )
            # Subsaturated uniform `q_tot` with zero condensates keeps
            # 1M source and sedimentation tendencies identically zero.
            q0 = FT(1e-5)
            @. Y.c.ρq_tot = q0 * Y.c.ρ
            for cname in (:ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                fill!(getproperty(Y.c, cname), zero(FT))
            end
            @. Y.c.ρq_gas_A = Y.c.ρ
            CA.set_precomputed_quantities!(Y, p, integrator.t)

            ρ_before = copy(_host_arr(Y.c.ρ))
            CTS.solve!(integrator)
            ρ_after = _host_arr(Y.c.ρ)
            @test maximum(abs, ρ_after .- ρ_before) > FT(1e-4)

            # Stage-entry `ê_i` bitmask covers stages 2..4 (`0x000e`)
            # on `ARS343` and stages 1..3 (`0x0007`) on `SSP333`.
            expected_mask = alg_label == "ARS343" ? UInt16(0x000e) : UInt16(0x0007)
            @test all(==(expected_mask), recorded_masks)

            qt_spec = vec(_host_arr(Y.c.ρq_tot) ./ ρ_after) ./ q0
            tr_spec = vec(_host_arr(Y.c.ρq_gas_A) ./ ρ_after)

            @test maximum(abs, qt_spec .- one(FT)) <= tol
            @test abs(qt_spec[end] - one(FT)) <= tol
            @test maximum(abs, tr_spec .- one(FT)) <= tol
            @test abs(tr_spec[end] - one(FT)) <= tol

            if FT === Float64
                for tr_upw in (:third_order, :first_order)
                    Y_try = deepcopy(Y_pre[])
                    p_upw = _with_cache_atmos(
                        p,
                        CA.AtmosModel(
                            p.atmos;
                            numerics = CA.AtmosNumerics(;
                                grid_mean_upwinding = tr_upw,
                            ),
                        ),
                    )
                    p_upw.precomputed.stage_entry_χ_e_mask[] = mask_pre[]
                    CA.step_vertical_scalar_transport!(
                        Y_try,
                        p_upw,
                        FT(40),
                        integrator.cache,
                    )
                    ρ_try = _host_arr(Y_try.c.ρ)
                    qt_try = vec(_host_arr(Y_try.c.ρq_tot) ./ ρ_try) ./ q0
                    tr_try = vec(_host_arr(Y_try.c.ρq_gas_A) ./ ρ_try)
                    @test maximum(abs, qt_try .- one(FT)) <= tol
                    @test abs(qt_try[end] - one(FT)) <= tol
                    @test maximum(abs, tr_try .- one(FT)) <= tol
                    @test abs(tr_try[end] - one(FT)) <= tol
                end
            end
        end
    end
end

@testset "3D χ ≡ 1 preservation for wave-core water species (ARS343 & SSP333)" begin
    ctx = ClimaComms.SingletonCommsContext()
    FT = Float64
    L = FT(1e4)
    z_max = FT(1.6e4)
    grid = CA.BoxGrid(
        FT;
        context = ctx,
        x_elem = 2,
        y_elem = 2,
        x_max = L,
        y_max = L,
        z_elem = 12,
        z_max,
        nh_poly = 3,
        z_mesh = _stretched_z_mesh(FT, 12, z_max),
        periodic_x = true,
        periodic_y = true,
    )
    params = CA.ClimaAtmosParameters(FT)
    numerics = CA.AtmosNumerics(;
        grid_mean_upwinding = :vanleer_limiter,
        hyperdiff = nothing,
    )
    model = CA.AtmosModel(
        grid;
        params,
        numerics,
        microphysics_model = CA.NonEquilibriumMicrophysics1M(),
        advection_test = true,
        disable_surface_flux_tendency = true,
    )
    q0 = FT(1e-3)
    qc0 = FT(2e-4)
    for (alg_label, use_ssprk) in (("ARS343", false), ("SSP333", true))
        mktempdir() do tmpdir
            stage_err_qt = Ref(FT(0))
            stage_err_ql = Ref(FT(0))
            pre_dss_jump_e = Ref(FT(NaN))
            hook! = function (Y, p, t, Δt, ic)
                dc = CA.dynamics_cache(ic)
                CA.foreach_b_imp_stage(dc) do _i, _w, T_imp_i
                    r = _host_arr(T_imp_i.c.ρ)
                    stage_err_qt[] = max(
                        stage_err_qt[],
                        maximum(abs, _host_arr(T_imp_i.c.ρq_tot) ./ q0 .- r),
                    )
                    stage_err_ql[] = max(
                        stage_err_ql[],
                        maximum(abs, _host_arr(T_imp_i.c.ρq_lcl) ./ qc0 .- r),
                    )
                end
                CA.step_vertical_scalar_transport!(Y, p, Δt, ic)
                # On a flat grid, the extra post-ARK energy DSS is skipped.
                Y_dss = copy(Y)
                CA.dss!(Y_dss, p, t)
                pre_dss_jump_e[] =
                    maximum(abs, _host_arr(Y.c.ρe_tot) .- _host_arr(Y_dss.c.ρe_tot)) /
                    maximum(abs, _host_arr(Y.c.ρe_tot))
            end
            integrator = if use_ssprk
                _make_ssprk_integrator(
                    model,
                    CTS.SSP333(),
                    FT(20),
                    FT(20);
                    post_step_hook! = hook!,
                )
            else
                sim = CA.AtmosSimulation(
                    model;
                    dt = FT(20),
                    t_end = FT(20),
                    ode_config = _imex_alg(CTS.ARS343()),
                    output_dir = joinpath(tmpdir, "chi1_3d_$alg_label"),
                    default_callbacks = false,
                    post_step_hook! = hook!,
                )
                sim.integrator
            end
            Y = integrator.u
            p = integrator.p
            cc = Fields.coordinate_field(Y.c)
            cf = Fields.coordinate_field(Y.f)
            @. Y.c.uₕ = Geometry.Covariant12Vector(
                Geometry.UVVector(
                    FT(2.0) * sin(FT(2π) * cc.x / L),
                    FT(1.5) * cos(FT(2π) * cc.y / L),
                ),
            )
            @. Y.f.u₃ = Geometry.Covariant3Vector(
                Geometry.WVector(
                    FT(4.0) * sin(FT(π) * cf.z / z_max) *
                    cos(FT(2π) * cf.x / L),
                ),
            )
            @. Y.c.ρq_tot = q0 * Y.c.ρ
            @. Y.c.ρq_lcl = qc0 * Y.c.ρ
            for cname in (:ρq_icl, :ρq_rai, :ρq_sno)
                fill!(getproperty(Y.c, cname), zero(FT))
            end
            CA.dss!(Y, p, integrator.t)
            CA.set_precomputed_quantities!(Y, p, integrator.t)
            CTS.step!(integrator)

            ρ_after = _host_arr(Y.c.ρ)
            qt_after = _host_arr(Y.c.ρq_tot)
            ql_after = _host_arr(Y.c.ρq_lcl)
            @test pre_dss_jump_e[] <= FT(1e-13)
            @test stage_err_qt[] <= FT(1e-13)
            @test stage_err_ql[] <= FT(1e-13)
            @test maximum(abs, (qt_after ./ ρ_after) ./ q0 .- one(FT)) <= FT(1e-13)
            @test maximum(abs, (ql_after ./ ρ_after) ./ qc0 .- one(FT)) <= FT(1e-13)
            @test maximum(abs, (ql_after ./ qt_after) ./ (qc0 / q0) .- one(FT)) <=
                  FT(1e-13)
        end
    end
end

@testset "Positivity, monotonicity, C ∈ [0.02, 20], 3D undershoots, q_vap bounds" begin
    FT = Float64
    ctx = ClimaComms.SingletonCommsContext()
    nz = 120
    z_max = 12000.0
    Δz = z_max / nz

    # Per-stage `ARS343` backward-Euler upwind goes `-12.8%` negative on a unit
    # spike for `C >= 5`, whereas the post-ARK M-matrix solve stays positive.
    ars_tab = CTS.tableau(CTS.ARS343())
    for (C_chk, neg_bound) in ((5.0, -0.05), (10.0, -0.075), (20.0, -0.095))
        u_per_stage = _per_stage_ark_upwind_spike(ars_tab, nz, 50, C_chk)
        @test minimum(u_per_stage) < neg_bound
    end

    grid = CA.ColumnGrid(
        FT;
        context = ctx,
        z_elem = nz,
        z_max = z_max,
        z_stretch = false,
    )
    params = CA.ClimaAtmosParameters(FT)
    model = CA.AtmosModel(
        grid;
        params,
        numerics = CA.AtmosNumerics(; jacobian_algorithm = :manual_sparse),
        microphysics_model = CA.NonEquilibriumMicrophysics1M(),
        chemistry_model = CA.GasPhaseChem(),
        advection_test = true,
        disable_surface_flux_tendency = true,
    )

    dt_step = FT(10)
    for (alg_label, ode_config) in (
        ("ARS343", _imex_alg(CTS.ARS343())),
        ("SSP333", _imex_alg(CTS.SSP333())),
    )
        mktempdir() do tmpdir
            sim = CA.AtmosSimulation(
                model;
                dt = dt_step,
                t_end = dt_step,
                ode_config,
                output_dir = joinpath(tmpdir, "pos_$alg_label"),
                default_callbacks = false,
                post_step_hook! = CA.step_vertical_scalar_transport!,
            )
            integrator = sim.integrator
            Y = integrator.u
            p = integrator.p
            z_f_vec = vec(_host_arr(Fields.coordinate_field(Y.f).z))

            # Velocity profile with 40-cell boundary ramps (`|Δt ∂_z w| <= 0.5`)
            # and uniform interior `w = C * Δz / dt` on cells `41..80`, keeping
            # `ρ⁰ > 0` and `ρ^{n+1} > 0` for all `C ∈ [0.02, 20]`.
            function set_courant_velocity!(C_val)
                w_int = C_val * FT(Δz) / dt_step
                w_vals = [
                    zf <= 40 * Δz ? w_int * (zf / FT(40 * Δz)) :
                    (
                        zf <= 80 * Δz ? w_int :
                        w_int * ((FT(z_max) - zf) / FT(40 * Δz))
                    ) for zf in z_f_vec
                ]
                _set_col_w!(Y.f.u₃, w_vals)
                return nothing
            end

            function init_spike_square_state!(C_val)
                CTS.reinit!(integrator, Y)
                fill!(Y.c.ρ, FT(1))
                @. Y.c.ρe_tot = Y.c.ρ * (FT(2.5e5) + p.core.ᶜΦ)
                for cname in (:ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                    fill!(getproperty(Y.c, cname), FT(0))
                end
                # Unit spike on `q_tot` (at k = 48, subsaturated) and square
                # step on `q_gas_A` (on k = 45:55).
                q_scale = FT(1e-4)
                _set_col_scalar!(
                    Y.c.ρq_tot,
                    [k == 48 ? q_scale : zero(FT) for k in 1:nz],
                )
                _set_col_scalar!(
                    Y.c.ρq_gas_A,
                    [(45 <= k <= 55) ? one(FT) : zero(FT) for k in 1:nz],
                )
                set_courant_velocity!(C_val)
                return q_scale
            end

            function check_spike_square_result!(q_scale, qt_col_before, tr_col_before)
                ρ_vec = vec(_host_arr(Y.c.ρ))
                qt_end = vec(_host_arr(Y.c.ρq_tot)) ./ (ρ_vec .* q_scale)
                tr_end = vec(_host_arr(Y.c.ρq_gas_A)) ./ ρ_vec

                @test minimum(ρ_vec) > FT(0.4)
                @test minimum(qt_end) >= -FT(1e-14)
                @test maximum(qt_end) <= one(FT) + FT(1e-13)
                @test minimum(tr_end) >= -FT(1e-14)
                @test maximum(tr_end) <= one(FT) + FT(1e-13)

                # Spike unimodality on both flanks inside the uniform-`w`
                # interior (`42:77`, clear of the `k = 80..81` convergence kink).
                peak_idx = argmax(qt_end)
                diffs_left = diff(qt_end[42:peak_idx])
                diffs_right = diff(qt_end[peak_idx:77])
                @test all(>=(-FT(1e-13)), diffs_left)
                @test all(<=(FT(1e-13)), diffs_right)

                @test isapprox(
                    _column_integral(Y.c.ρq_tot),
                    qt_col_before;
                    rtol = FT(1e-13),
                )
                @test isapprox(
                    _column_integral(Y.c.ρq_gas_A),
                    tr_col_before;
                    rtol = FT(1e-13),
                )
            end

            function run_direct_wave_step!()
                CA.set_implicit_precomputed_quantities_core!(Y, p, integrator.t)
                for w_name in (:ᶜwₗ, :ᶜwᵢ, :ᶜwᵣ, :ᶜwₛ)
                    fill!(getproperty(p.precomputed, w_name), FT(0))
                end
                Yₜ_wave = zero(Y)
                CA.implicit_vertical_advection_tendency!(
                    Yₜ_wave,
                    Y,
                    p,
                    integrator.t,
                )
                p.precomputed.stage_entry_χ_e_mask[] = UInt16(0)
                CA.foreach_b_imp_stage(integrator.cache) do i, _w_i, T_imp_i
                    T_imp_i .= Yₜ_wave
                    CA._write_stage_entry_χ_e!(
                        p.precomputed.ᶠstage_entry_χ_e[i],
                        Y,
                        p.core.ᶜΦ,
                    )
                    p.precomputed.stage_entry_χ_e_mask[] |= UInt16(1) << (i - 1)
                end
                @. Y.c.ρ += dt_step * Yₜ_wave.c.ρ
                @. Y.c.ρe_tot += dt_step * Yₜ_wave.c.ρe_tot
                @. Y.c.ρq_tot += dt_step * Yₜ_wave.c.ρq_tot
                @. Y.c.ρq_gas_A += dt_step * Yₜ_wave.c.ρq_gas_A
                CA.step_vertical_scalar_transport!(
                    Y,
                    p,
                    dt_step,
                    integrator.cache,
                )
            end

            # 1a. Full `CTS.step!` over explicit-continuity-safe `C <= 0.8`.
            for C_val in FT.((0.02, 0.25, 0.8))
                q_scale = init_spike_square_state!(C_val)
                CA.set_precomputed_quantities!(Y, p, integrator.t)
                qt_col_before = _column_integral(Y.c.ρq_tot)
                tr_col_before = _column_integral(Y.c.ρq_gas_A)
                CTS.step!(integrator)
                @test float(integrator.dt) == dt_step
                check_spike_square_result!(q_scale, qt_col_before, tr_col_before)
            end

            # 1b. Direct `step_vertical_scalar_transport!` across `C ∈ [0.02, 20]`.
            for C_val in FT.((0.02, 0.25, 0.9, 1.5, 5.0, 20.0))
                q_scale = init_spike_square_state!(C_val)
                qt_col_before = _column_integral(Y.c.ρq_tot)
                tr_col_before = _column_integral(Y.c.ρq_gas_A)
                run_direct_wave_step!()
                check_spike_square_result!(q_scale, qt_col_before, tr_col_before)
            end

            # 2. Incoming 3D horizontal undershoot (`min χ⁰ < 0`): never clipped
            # non-conservatively, and `min χ^{n+1} >= min(0, min χ⁰)`.
            for (use_cts, C_vals) in (
                (true, FT.((0.3, 0.8))),
                (false, FT.((0.3, 1.0, 8.0, 20.0))),
            )
                for C_val in C_vals
                    CTS.reinit!(integrator, Y)
                    fill!(Y.c.ρ, FT(1))
                    @. Y.c.ρe_tot = Y.c.ρ * (FT(2.5e5) + p.core.ᶜΦ)
                    fill!(Y.c.ρq_tot, FT(0))
                    for cname in (:ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                        fill!(getproperty(Y.c, cname), FT(0))
                    end
                    _set_col_scalar!(
                        Y.c.ρq_gas_A,
                        [
                            k == 50 ? FT(-0.025) :
                            (51 <= k <= 56 ? FT(0.5) : zero(FT)) for k in 1:nz
                        ],
                    )
                    set_courant_velocity!(C_val)
                    tr_col_before = _column_integral(Y.c.ρq_gas_A)
                    if use_cts
                        CA.set_precomputed_quantities!(Y, p, integrator.t)
                        CTS.step!(integrator)
                        @test float(integrator.dt) == dt_step
                    else
                        run_direct_wave_step!()
                    end

                    ρ_vec = vec(_host_arr(Y.c.ρ))
                    tr_end = vec(_host_arr(Y.c.ρq_gas_A)) ./ ρ_vec
                    @test minimum(tr_end) >= FT(-0.025) - FT(1e-14)
                    @test maximum(tr_end) <= FT(0.5) + FT(1e-13)
                    @test isapprox(
                        _column_integral(Y.c.ρq_gas_A),
                        tr_col_before;
                        atol = FT(1e-12),
                    )
                end
            end

            # 3. Counter-monotone `q_tot` and `q_lcl` profiles where `q_vap`
            # drops to `0` while `q_tot` is linear.
            for C_val in FT.((0.25, 0.6, 1.5, 5.0))
                fill!(Y.c.ρ, FT(1))
                @. Y.c.ρe_tot = Y.c.ρ * (FT(2.5e5) + p.core.ᶜΦ)
                for cname in (:ρq_icl, :ρq_rai, :ρq_sno)
                    fill!(getproperty(Y.c, cname), FT(0))
                end
                qt_prof = zeros(FT, nz)
                ql_prof = zeros(FT, nz)
                for k in 1:nz
                    s = clamp(k - 44, 0, 16)
                    qt_k = FT(2e-3) - FT(1e-4) * FT(s)
                    ql_k = k <= 50 ? qt_k : FT(0)
                    qt_prof[k] = qt_k
                    ql_prof[k] = ql_k
                end
                _set_col_scalar!(Y.c.ρq_tot, qt_prof)
                _set_col_scalar!(Y.c.ρq_lcl, ql_prof)
                # Pure continuity stage in `integrator.cache` isolates transport
                # of `q_lcl` and `q_vap` from 1M phase sources.
                set_courant_velocity!(C_val)
                CA.set_implicit_precomputed_quantities_core!(Y, p, integrator.t)
                for w_name in (:ᶜwₗ, :ᶜwᵢ, :ᶜwᵣ, :ᶜwₛ)
                    fill!(getproperty(p.precomputed, w_name), FT(0))
                end
                Yₜ_wave = zero(Y)
                CA.implicit_vertical_advection_tendency!(
                    Yₜ_wave,
                    Y,
                    p,
                    integrator.t,
                )
                # Advance `(ρ, ρe_tot, ρq_tot, ρq_lcl)` by central wave-core
                # tendency and record stage-entry `ê`.
                p.precomputed.stage_entry_χ_e_mask[] = UInt16(0)
                CA.foreach_b_imp_stage(integrator.cache) do i, _w_i, T_imp_i
                    T_imp_i .= Yₜ_wave
                    CA._write_stage_entry_χ_e!(
                        p.precomputed.ᶠstage_entry_χ_e[i],
                        Y,
                        p.core.ᶜΦ,
                    )
                    p.precomputed.stage_entry_χ_e_mask[] |= UInt16(1) << (i - 1)
                end
                qt_init_int = _column_integral(Y.c.ρq_tot)
                ql_init_int = _column_integral(Y.c.ρq_lcl)
                @. Y.c.ρ += dt_step * Yₜ_wave.c.ρ
                @. Y.c.ρe_tot += dt_step * Yₜ_wave.c.ρe_tot
                @. Y.c.ρq_tot += dt_step * Yₜ_wave.c.ρq_tot
                @. Y.c.ρq_lcl += dt_step * Yₜ_wave.c.ρq_lcl

                # Unlimited third-order drives `q_vap < 0` on this profile at
                # `C_val < 1`, showing the independent `q_vap` FCT bound is active.
                if C_val == FT(0.25)
                    Y_unlim = copy(Y)
                    num_3rd = CA.AtmosNumerics(;
                        grid_mean_upwinding = :third_order,
                        jacobian_algorithm = :manual_sparse,
                    )
                    model_3rd = CA.AtmosModel(
                        grid;
                        params,
                        numerics = num_3rd,
                        microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                        advection_test = true,
                        disable_surface_flux_tendency = true,
                    )
                    p_3rd = CA.build_cache(
                        Y_unlim,
                        model_3rd,
                        params,
                        dt_step,
                        DateTime(2010, 1, 1),
                        nothing;
                        ode_algo = ode_config,
                    )
                    p_3rd.precomputed.post_step.cache_box.rc = integrator.cache
                    CA.step_vertical_scalar_transport!(
                        Y_unlim,
                        p_3rd,
                        dt_step,
                        integrator.cache,
                    )
                    q_vap_3rd =
                        vec(
                            _host_arr(Y_unlim.c.ρq_tot) .-
                            _host_arr(Y_unlim.c.ρq_lcl),
                        ) ./ vec(_host_arr(Y_unlim.c.ρ))
                    @test minimum(q_vap_3rd[44:64]) < -FT(1e-5)
                end

                CA.step_vertical_scalar_transport!(
                    Y,
                    p,
                    dt_step,
                    integrator.cache,
                )
                ρ_vec = vec(_host_arr(Y.c.ρ))
                qt_vec = vec(_host_arr(Y.c.ρq_tot)) ./ ρ_vec
                ql_vec = vec(_host_arr(Y.c.ρq_lcl)) ./ ρ_vec
                q_vap_vec = qt_vec .- ql_vec
                @test minimum(ql_vec) >= -FT(1e-16)
                @test minimum(q_vap_vec) >= -FT(1e-15)
                @test isapprox(
                    _column_integral(Y.c.ρq_tot),
                    qt_init_int;
                    rtol = FT(1e-13),
                )
                @test isapprox(
                    _column_integral(Y.c.ρq_lcl),
                    ql_init_int;
                    rtol = FT(1e-13),
                )
            end
        end
    end
end

@testset "zalesak_ratio(P <= 0) = 1 third-order convergence (uniform & stretched)" begin
    FT = Float64
    ctx = ClimaComms.SingletonCommsContext()
    params = CA.ClimaAtmosParameters(FT)
    z_max = 4000.0
    w0 = 2.0

    for stretch in (false, true)
        errs = Float64[]
        nz_list = (32, 64, 128)
        for nz in nz_list
            grid =
                stretch ?
                CA.ColumnGrid(
                    FT;
                    context = ctx,
                    z_elem = nz,
                    z_max = z_max,
                    z_mesh = _stretched_z_mesh(FT, nz, z_max),
                ) :
                CA.ColumnGrid(
                    FT;
                    context = ctx,
                    z_elem = nz,
                    z_max = z_max,
                    z_stretch = false,
                )
            # 1M moist model in clear air (`ρq_lcl = ... = ρq_sno = 0`)
            # exercises `zalesak_ratio(0, Q) == 1` in the per-species limiter.
            model = CA.AtmosModel(
                grid;
                params,
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                advection_test = true,
                disable_surface_flux_tendency = true,
            )
            # Keep `w * dt` tiny (`dt ∝ nz^-3`) so `O(dt)` backward-Euler time
            # error is negligible and spatial `O(Δz³)` truncation is isolated.
            dt_c = FT(1e-3 * (32 / nz)^3)
            ode_config = _imex_alg(CTS.ARS343())
            mktempdir() do tmpdir
                sim = CA.AtmosSimulation(
                    model;
                    dt = dt_c,
                    t_end = dt_c,
                    ode_config,
                    output_dir = joinpath(tmpdir, "conv_$(stretch)_$nz"),
                    default_callbacks = false,
                    post_step_hook! = CA.step_vertical_scalar_transport!,
                )
                integrator = sim.integrator
                Y = integrator.u
                p = integrator.p

                z_f_vec = vec(_host_arr(Fields.coordinate_field(Y.f).z))
                z_c_field = Fields.coordinate_field(Y.c).z
                fill!(Y.c.ρ, FT(1))
                @. Y.c.ρe_tot =
                    Y.c.ρ * (FT(2.5e5) + FT(15.0) * z_c_field + p.core.ᶜΦ)
                for cname in (:ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                    fill!(getproperty(Y.c, cname), FT(0))
                end

                # Cell-averaged compactly-supported pulse in `[800, 3200]` m
                # compared against the analytic flux difference.
                q_exact_fn(z) =
                    (800.0 <= z <= 3200.0) ?
                    1e-4 * (1.0 + sin(π * (z - 800.0) / 2400.0)^4) : 1e-4
                q0_vec = zeros(FT, nz)
                dqdt_exact = zeros(FT, nz)
                for k in 1:nz
                    za = z_f_vec[k]
                    zb = z_f_vec[k + 1]
                    hk = zb - za
                    # 4-point Gauss-Legendre quadrature for cell average.
                    nodes = (
                        -0.8611363115940526,
                        -0.33998104358485626,
                        0.33998104358485626,
                        0.8611363115940526,
                    )
                    weights = (
                        0.34785484513745385,
                        0.6521451548625461,
                        0.6521451548625461,
                        0.34785484513745385,
                    )
                    zm = 0.5 * (za + zb)
                    avg = 0.0
                    for (ξ, wt) in zip(nodes, weights)
                        avg += 0.5 * wt * q_exact_fn(zm + 0.5 * hk * ξ)
                    end
                    q0_vec[k] = avg
                    dqdt_exact[k] = -w0 * (q_exact_fn(zb) - q_exact_fn(za)) / hk
                end
                _set_col_scalar!(Y.c.ρq_tot, q0_vec)

                w_f_vals = [
                    zf <= 400.0 ? w0 * (zf / 400.0) :
                    (zf <= 3600.0 ? w0 : w0 * ((z_max - zf) / 400.0)) for
                    zf in z_f_vec
                ]
                _set_col_w!(Y.f.u₃, w_f_vals)
                CA.set_precomputed_quantities!(Y, p, integrator.t)
                CTS.step!(integrator)

                ρ_after = vec(_host_arr(Y.c.ρ))
                q_after = vec(_host_arr(Y.c.ρq_tot)) ./ ρ_after
                dqdt_num = (q_after .- q0_vec) ./ dt_c

                # Evaluate L∞ error over the monotone rising flank `[1000, 1750]` m
                # where `w == w0` and neither `q_tot` nor `χ_e` has an extremum.
                mask = [
                    (z_f_vec[k] >= 1000.0) && (z_f_vec[k + 1] <= 1750.0) for
                    k in 1:nz
                ]
                push!(errs, maximum(abs, dqdt_num[mask] .- dqdt_exact[mask]))
            end
        end
        rate_1 = log2(errs[1] / errs[2])
        rate_2 = log2(errs[2] / errs[3])
        @test rate_1 >= 2.85
        @test rate_2 >= 2.92
    end
end

@testset "Zalesak non-negative lower bound excludes negative χ⁰ and χL neighbors" begin
    # 1. Direct operator checks for `Operators.FCTCellRatios` + `Operators.FCTAntidiffusiveUpdate`:
    #    both `Courant <= 1` (negative `χ⁰` neighbor, nonnegative `χL`) and
    #    `Courant > 1` (negative `χL` neighbor, nonnegative `χL_k`) must clamp
    #    `χ_min >= 0` when `nonneg = Val(true)` and leave energy bounds
    #    (`nonneg = Val(false)`) unchanged.
    for FT in (Float64, Float32)
        nz = 6
        grid_op = CA.ColumnGrid(
            FT;
            context = ClimaComms.SingletonCommsContext(),
            z_elem = nz,
            z_max = FT(nz),
            z_stretch = false,
        )
        cspace_op = Spaces.CenterFiniteDifferenceSpace(grid_op)
        fspace_op = Spaces.FaceFiniteDifferenceSpace(grid_op)
        ᶜρ_new = fill(one(FT), cspace_op)
        ᶜJ = Fields.local_geometry_field(cspace_op).J
        ᶜmass = @. ᶜJ * ᶜρ_new
        ᶠA = similar(Fields.coordinate_field(fspace_op).z)
        copyto!(parent(ᶠA), reshape(FT[0, 0, 0, 0.05, 0, 0, 0], size(parent(ᶠA))))

        # 1a. `Courant <= 1`: `χL >= 0` everywhere, `χ⁰[2] < 0` neighbors cell 3.
        #     `χL[5] = 0.2` gives cell 4 headroom (`R⁺[4] = 1`) so `α[4]` is
        #     determined solely by cell 3's outflow bound `R⁻[3]`.
        ᶠc_sub = similar(ᶠA)
        copyto!(
            parent(ᶠc_sub),
            reshape(FT[0, 0.5, 0.5, 0.5, 0.5, 0.5, 0], size(parent(ᶠc_sub))),
        )
        ᶜχL_pos = similar(ᶜρ_new)
        copyto!(
            parent(ᶜχL_pos),
            reshape(FT[0, 0, 0.005, 0.01, 0.2, 0], size(parent(ᶜχL_pos))),
        )
        ᶜχ0_neg = similar(ᶜρ_new)
        copyto!(
            parent(ᶜχ0_neg),
            reshape(FT[0, -0.2, 0.005, 0.01, 0.2, 0], size(parent(ᶜχ0_neg))),
        )

        ᶜfct_e = Operators.FCTCellRatios(Val(false))
        ᶜfct_nn = Operators.FCTCellRatios(Val(true))
        ᶜfct_upd = Operators.FCTAntidiffusiveUpdate()

        ᶜR_e = @. ᶜfct_e(ᶜχL_pos, ᶜχ0_neg, ᶜmass, ᶠA, ᶠc_sub)
        ᶜρχ_e = @. ᶜfct_upd(ᶜρ_new, ᶜχL_pos, ᶜJ, ᶠA, ᶜR_e)
        R_e_minus = vec(Array(parent(ᶜR_e.minus)))
        R_e_plus = vec(Array(parent(ᶜR_e.plus)))
        ρχ_e_h = vec(Array(parent(ᶜρχ_e)))
        @test min(R_e_minus[3], R_e_plus[4]) == one(FT)
        @test ρχ_e_h[3] < -FT(0.04)

        ᶜR_nn = @. ᶜfct_nn(ᶜχL_pos, ᶜχ0_neg, ᶜmass, ᶠA, ᶠc_sub)
        ᶜρχ_nn = @. ᶜfct_upd(ᶜρ_new, ᶜχL_pos, ᶜJ, ᶠA, ᶜR_nn)
        R_nn_minus = vec(Array(parent(ᶜR_nn.minus)))
        R_nn_plus = vec(Array(parent(ᶜR_nn.plus)))
        ρχ_nn_h = vec(Array(parent(ᶜρχ_nn)))
        @test isapprox(min(R_nn_minus[3], R_nn_plus[4]), FT(0.1); rtol = FT(1e-5))
        @test all(>=(-eps(FT)), ρχ_nn_h)

        # 1b. `Courant > 1`: Courant branch is skipped, but negative `χL[2]`
        #     still neighbors cell 3 (`χL[3] = 0.005 > 0`).
        ᶠc_sup = similar(ᶠA)
        copyto!(
            parent(ᶠc_sup),
            reshape(FT[0, 2.5, 2.5, 2.5, 2.5, 2.5, 0], size(parent(ᶠc_sup))),
        )
        ᶜχL_neg_nbr = similar(ᶜρ_new)
        copyto!(
            parent(ᶜχL_neg_nbr),
            reshape(FT[0, -0.1, 0.005, 0.01, 0.2, 0], size(parent(ᶜχL_neg_nbr))),
        )
        ᶜχ0_zero = fill(zero(FT), cspace_op)

        ᶜR_e_sup = @. ᶜfct_e(ᶜχL_neg_nbr, ᶜχ0_zero, ᶜmass, ᶠA, ᶠc_sup)
        ᶜρχ_e_sup = @. ᶜfct_upd(ᶜρ_new, ᶜχL_neg_nbr, ᶜJ, ᶠA, ᶜR_e_sup)
        R_e_sup_minus = vec(Array(parent(ᶜR_e_sup.minus)))
        R_e_sup_plus = vec(Array(parent(ᶜR_e_sup.plus)))
        ρχ_e_sup_h = vec(Array(parent(ᶜρχ_e_sup)))
        @test min(R_e_sup_minus[3], R_e_sup_plus[4]) == one(FT)
        @test ρχ_e_sup_h[3] < -FT(0.04)

        ᶜR_nn_sup = @. ᶜfct_nn(ᶜχL_neg_nbr, ᶜχ0_zero, ᶜmass, ᶠA, ᶠc_sup)
        ᶜρχ_nn_sup = @. ᶜfct_upd(ᶜρ_new, ᶜχL_neg_nbr, ᶜJ, ᶠA, ᶜR_nn_sup)
        R_nn_sup_minus = vec(Array(parent(ᶜR_nn_sup.minus)))
        R_nn_sup_plus = vec(Array(parent(ᶜR_nn_sup.plus)))
        ρχ_nn_sup_h = vec(Array(parent(ᶜρχ_nn_sup)))
        @test isapprox(
            min(R_nn_sup_minus[3], R_nn_sup_plus[4]),
            FT(0.1);
            rtol = FT(1e-5),
        )
        @test ρχ_nn_sup_h[3] >= -eps(FT)
    end

    # 2. End-to-end `step_vertical_scalar_transport!` across `ρq_tot`,
    #    condensates, `q_vap`, `ρtke`, `ρn_lcl` (`indiv`), `ρq_gas_A`
    #    (`passive`), and negative-`χ_e` energy `ρe_tot`.
    FT = Float64
    ctx = ClimaComms.SingletonCommsContext()
    nz = 24
    z_max = 2400.0
    Δz = z_max / nz
    dt_step = FT(10)
    grid = CA.ColumnGrid(
        FT;
        context = ctx,
        z_elem = nz,
        z_max = z_max,
        z_stretch = false,
    )
    params = CA.ClimaAtmosParameters(
        FT;
        microphysics_model = CA.NonEquilibriumMicrophysics2M(),
    )
    model = CA.AtmosModel(
        grid;
        params,
        numerics = CA.AtmosNumerics(; jacobian_algorithm = :manual_sparse),
        microphysics_model = CA.NonEquilibriumMicrophysics2M(),
        turbconv_model = CA.EDOnlyEDMFX(),
        edmfx_model = CA.EDMFXModel(;
            sgs_diffusive_flux = false,
            scale_blending_method = CA.SmoothMinimumBlending(),
        ),
        chemistry_model = CA.GasPhaseChem(),
        advection_test = true,
        disable_surface_flux_tendency = true,
    )

    mktempdir() do tmpdir
        sim = CA.AtmosSimulation(
            model;
            dt = dt_step,
            t_end = dt_step,
            ode_config = _imex_alg(CTS.ARS343()),
            output_dir = joinpath(tmpdir, "nonneg_bounds"),
            default_callbacks = false,
            post_step_hook! = CA.step_vertical_scalar_transport!,
        )
        integrator = sim.integrator
        Y = integrator.u
        p = integrator.p
        z_f_vec = vec(_host_arr(Fields.coordinate_field(Y.f).z))

        # Uniform upward `C = 0.5 <= 1` in interior (`5:20`), 4-cell boundary ramps.
        w_int = FT(0.5) * FT(Δz) / dt_step
        w_vals = [
            zf <= 4 * Δz ? w_int * (zf / FT(4 * Δz)) :
            (
                zf <= 20 * Δz ? w_int :
                w_int * ((FT(z_max) - zf) / FT(4 * Δz))
            ) for zf in z_f_vec
        ]
        _set_col_w!(Y.f.u₃, w_vals)
        fill!(Y.c.ρ, FT(1))

        # Negative `χ_e = e_tot - Φ` everywhere so `Val(false)` leaves energy
        # bounds unconstrained.
        χ_e_prof = [k == 12 ? FT(-9e4) : FT(-8e4) for k in 1:nz]
        Φ_vec = vec(_host_arr(p.core.ᶜΦ))
        _set_col_scalar!(Y.c.ρe_tot, χ_e_prof .+ Φ_vec)

        # Positive pulse at `k = 8:11` followed by a small negative undershoot
        # at `k = 12` so `χ⁰[12] < 0` while implicit donor-cell `χL >= 0`
        # everywhere (`(χ⁰[12] + C * χL[11]) / (1 + C) > 0`).
        pulse_neg(amp) =
            [8 <= k <= 11 ? amp : (k == 12 ? -FT(0.1) * amp : zero(FT)) for k in 1:nz]
        _set_col_scalar!(Y.c.ρq_tot, pulse_neg(FT(2e-3)))
        _set_col_scalar!(Y.c.ρq_lcl, pulse_neg(FT(5e-4)))
        for cname in (:ρq_icl, :ρq_rai, :ρq_sno, :ρn_rai)
            fill!(getproperty(Y.c, cname), zero(FT))
        end
        _set_col_scalar!(Y.c.ρtke, pulse_neg(FT(1.0)))
        _set_col_scalar!(Y.c.ρn_lcl, pulse_neg(FT(1e8)))
        _set_col_scalar!(Y.c.ρq_gas_A, pulse_neg(FT(1.0)))

        CA.set_implicit_precomputed_quantities_core!(Y, p, integrator.t)
        for w_name in (:ᶜwₗ, :ᶜwᵢ, :ᶜwᵣ, :ᶜwₛ, :ᶜwₙₗ, :ᶜwₙᵣ)
            hasproperty(p.precomputed, w_name) &&
                fill!(getproperty(p.precomputed, w_name), zero(FT))
        end
        Yₜ_wave = zero(Y)
        CA.implicit_vertical_advection_tendency!(Yₜ_wave, Y, p, integrator.t)
        p.precomputed.stage_entry_χ_e_mask[] = UInt16(0)
        CA.foreach_b_imp_stage(integrator.cache) do i, _w_i, T_imp_i
            T_imp_i .= Yₜ_wave
            CA._write_stage_entry_χ_e!(
                p.precomputed.ᶠstage_entry_χ_e[i],
                Y,
                p.core.ᶜΦ,
            )
            p.precomputed.stage_entry_χ_e_mask[] |= UInt16(1) << (i - 1)
        end

        qt_before = _column_integral(Y.c.ρq_tot)
        ql_before = _column_integral(Y.c.ρq_lcl)
        tke_before = _column_integral(Y.c.ρtke)
        nl_before = _column_integral(Y.c.ρn_lcl)
        tr_before = _column_integral(Y.c.ρq_gas_A)
        e_before = _column_integral(Y.c.ρe_tot)

        @. Y.c.ρ += dt_step * Yₜ_wave.c.ρ
        @. Y.c.ρe_tot += dt_step * Yₜ_wave.c.ρe_tot
        @. Y.c.ρq_tot += dt_step * Yₜ_wave.c.ρq_tot
        @. Y.c.ρq_lcl += dt_step * Yₜ_wave.c.ρq_lcl

        CA.step_vertical_scalar_transport!(Y, p, dt_step, integrator.cache)

        ρ_after = vec(_host_arr(Y.c.ρ))
        qt_after = vec(_host_arr(Y.c.ρq_tot)) ./ ρ_after
        ql_after = vec(_host_arr(Y.c.ρq_lcl)) ./ ρ_after
        qv_after = qt_after .- ql_after
        tke_after = vec(_host_arr(Y.c.ρtke)) ./ ρ_after
        nl_after = vec(_host_arr(Y.c.ρn_lcl)) ./ ρ_after
        tr_after = vec(_host_arr(Y.c.ρq_gas_A)) ./ ρ_after
        χ_e_after = vec(_host_arr(Y.c.ρe_tot)) ./ ρ_after .- Φ_vec

        @test minimum(qt_after) >= -FT(1e-16)
        @test minimum(ql_after) >= -FT(1e-16)
        @test minimum(qv_after) >= -FT(1e-15)
        @test minimum(tke_after) >= -FT(1e-15)
        @test minimum(nl_after) >= -FT(1e-7)
        @test minimum(tr_after) >= -FT(1e-15)
        @test maximum(χ_e_after) < zero(FT)

        @test isapprox(_column_integral(Y.c.ρq_tot), qt_before; rtol = FT(1e-12))
        @test isapprox(_column_integral(Y.c.ρq_lcl), ql_before; rtol = FT(1e-12))
        @test isapprox(_column_integral(Y.c.ρtke), tke_before; rtol = FT(1e-12))
        @test isapprox(_column_integral(Y.c.ρn_lcl), nl_before; rtol = FT(1e-12))
        @test isapprox(_column_integral(Y.c.ρq_gas_A), tr_before; rtol = FT(1e-12))
        @test isapprox(_column_integral(Y.c.ρe_tot), e_before; rtol = FT(1e-12))
    end
end

@testset "Non-positivity warning for unlimited grid_mean_upwinding" begin
    FT = Float64
    ctx = ClimaComms.SingletonCommsContext()
    grid = CA.ColumnGrid(
        FT;
        context = ctx,
        z_elem = 4,
        z_max = 1000.0,
        z_stretch = false,
    )

    for mp in (
        CA.EquilibriumMicrophysics0M(),
        CA.NonEquilibriumMicrophysics1M(),
        CA.NonEquilibriumMicrophysics2M(),
    )
        params = CA.ClimaAtmosParameters(FT; microphysics_model = mp)
        for upw in (:third_order,)
            model = CA.AtmosModel(
                grid;
                params,
                microphysics_model = mp,
                numerics = CA.AtmosNumerics(; grid_mean_upwinding = upw),
            )
            warn_pat = r"grid_mean_upwinding.*positivity"
            @test_logs (:warn, warn_pat) CA._warn_nonpositive_humidity_upwinding(
                model,
            )
        end
        for upw in (:vanleer_limiter, :first_order)
            model = CA.AtmosModel(
                grid;
                params,
                microphysics_model = mp,
                numerics = CA.AtmosNumerics(; grid_mean_upwinding = upw),
            )
            @test_logs CA._warn_nonpositive_humidity_upwinding(model)
        end
    end

    dry_params = CA.ClimaAtmosParameters(FT)
    for upw in (:third_order, :vanleer_limiter, :first_order)
        dry_model = CA.AtmosModel(
            grid;
            params = dry_params,
            microphysics_model = CA.DryModel(),
            numerics = CA.AtmosNumerics(; grid_mean_upwinding = upw),
        )
        @test_logs CA._warn_nonpositive_humidity_upwinding(dry_model)
    end
end

@testset "Independent per-species FCT: clear-air condensate tails do not throttle χ_e or q_vap" begin
    ctx = ClimaComms.SingletonCommsContext()
    nz = 60
    z_max = 24000.0
    Δz = z_max / nz

    for FT in (Float64, Float32)
        dt_step = FT(20)
        grid = CA.ColumnGrid(
            FT;
            context = ctx,
            z_elem = nz,
            z_max = z_max,
            z_stretch = false,
        )
        params = CA.ClimaAtmosParameters(FT)
        model = CA.AtmosModel(
            grid;
            params,
            numerics = CA.AtmosNumerics(; jacobian_algorithm = :manual_sparse),
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            advection_test = true,
            disable_surface_flux_tendency = true,
        )
        mktempdir() do tmpdir
            sim = CA.AtmosSimulation(
                model;
                dt = dt_step,
                t_end = dt_step,
                ode_config = _imex_alg(CTS.ARS343()),
                output_dir = joinpath(tmpdir, "indep_fct_$FT"),
                default_callbacks = false,
                post_step_hook! = CA.step_vertical_scalar_transport!,
            )
            integrator = sim.integrator
            Y = integrator.u
            p = integrator.p
            z_c_vec = vec(_host_arr(Fields.coordinate_field(Y.c).z))
            z_f_vec = vec(_host_arr(Fields.coordinate_field(Y.f).z))
            Φ_vec = vec(_host_arr(p.core.ᶜΦ))

            # Uniform interior upward velocity `C = 0.25` with 8-cell boundary
            # ramps so an M-matrix donor-cell solve leaks an exponentially
            # decaying `~ (C / (1 + C))^m` tail (`10⁻⁴` down to `< 10⁻²⁰`)
            # from a compact cloud layer into clear air above.
            w_int = FT(0.25) * FT(Δz) / dt_step
            w_vals = [
                zf <= 8 * Δz ? w_int * (zf / FT(8 * Δz)) :
                (
                    zf <= (nz - 8) * Δz ? w_int :
                    w_int * ((FT(z_max) - zf) / FT(8 * Δz))
                ) for zf in z_f_vec
            ]
            _set_col_w!(Y.f.u₃, w_vals)

            # Tropopause-like `χ_e` minimum at `k = 40` (`z ≈ 16 km`) and
            # exponentially decaying clear-air vapor profile.
            χ_e_prof = [
                FT(2.5e5) - FT(3e4) * exp(-((z - FT(16000)) / FT(2400))^2) for
                z in z_c_vec
            ]
            qv_prof = [FT(1e-2) * exp(-z / FT(2500)) for z in z_c_vec]
            # Compact cloud layer (`k = 10:15`) plus explicit `10⁻²⁰` clear-air
            # condensate tail on `q_icl`.
            ql_prof = [10 <= k <= 15 ? FT(5e-4) : zero(FT) for k in 1:nz]
            qi_prof = [
                k < 18 ? zero(FT) :
                (k <= 22 ? FT(1e-4) : FT(1e-20) * FT(0.1)^min(k - 22, 10)) for
                k in 1:nz
            ]

            function run_vt_case!(qt_init, ql_init, qi_init; upw = :vanleer_limiter)
                fill!(Y.c.ρ, one(FT))
                _set_col_scalar!(Y.c.ρe_tot, χ_e_prof .+ Φ_vec)
                _set_col_scalar!(Y.c.ρq_tot, qt_init)
                _set_col_scalar!(Y.c.ρq_lcl, ql_init)
                _set_col_scalar!(Y.c.ρq_icl, qi_init)
                fill!(Y.c.ρq_rai, zero(FT))
                fill!(Y.c.ρq_sno, zero(FT))

                CA.set_implicit_precomputed_quantities_core!(Y, p, integrator.t)
                for w_name in (:ᶜwₗ, :ᶜwᵢ, :ᶜwᵣ, :ᶜwₛ)
                    fill!(getproperty(p.precomputed, w_name), zero(FT))
                end
                ᶜJ = Fields.local_geometry_field(Y.c).J
                ᶠJ = Fields.local_geometry_field(Y.f).J
                ᶠρ = @. CA.ᶠinterp(Y.c.ρ * ᶜJ) / ᶠJ
                ᶠF = @. ᶠρ * p.precomputed.ᶠu³

                # Pure continuity stage tendencies isolate vertical transport
                # with identical `ᶠF̃` and `ρ^{n+1}` across clear and cloudy cases.
                Yₜ = zero(Y)
                @. Yₜ.c.ρ = -CA.ᶜadvdivᵥ(ᶠF)
                @. Yₜ.c.ρe_tot =
                    -CA.ᶜadvdivᵥ(
                        ᶠF * CA.ᶠinterp(CA.specific(Y.c.ρe_tot, Y.c.ρ) - p.core.ᶜΦ),
                    )
                @. Yₜ.c.ρq_tot =
                    -CA.ᶜadvdivᵥ(ᶠF * CA.ᶠinterp(CA.specific(Y.c.ρq_tot, Y.c.ρ)))
                @. Yₜ.c.ρq_lcl =
                    -CA.ᶜadvdivᵥ(ᶠF * CA.ᶠinterp(CA.specific(Y.c.ρq_lcl, Y.c.ρ)))
                @. Yₜ.c.ρq_icl =
                    -CA.ᶜadvdivᵥ(ᶠF * CA.ᶠinterp(CA.specific(Y.c.ρq_icl, Y.c.ρ)))

                p_case =
                    upw === :vanleer_limiter ? p :
                    _with_cache_atmos(
                        p,
                        CA.AtmosModel(
                            p.atmos;
                            numerics = CA.AtmosNumerics(;
                                grid_mean_upwinding = upw,
                                jacobian_algorithm = :manual_sparse,
                            ),
                        ),
                    )
                p_case.precomputed.stage_entry_χ_e_mask[] = UInt16(0)
                CA.foreach_b_imp_stage(integrator.cache) do i, _w_i, T_imp_i
                    T_imp_i .= Yₜ
                    CA._write_stage_entry_χ_e!(
                        p_case.precomputed.ᶠstage_entry_χ_e[i],
                        Y,
                        p_case.core.ᶜΦ,
                    )
                    p_case.precomputed.stage_entry_χ_e_mask[] |=
                        UInt16(1) << (i - 1)
                end

                integrals_before = (
                    e = _column_integral(Y.c.ρe_tot),
                    qt = _column_integral(Y.c.ρq_tot),
                    ql = _column_integral(Y.c.ρq_lcl),
                    qi = _column_integral(Y.c.ρq_icl),
                )
                @. Y.c.ρ += dt_step * Yₜ.c.ρ
                @. Y.c.ρe_tot += dt_step * Yₜ.c.ρe_tot
                @. Y.c.ρq_tot += dt_step * Yₜ.c.ρq_tot
                @. Y.c.ρq_lcl += dt_step * Yₜ.c.ρq_lcl
                @. Y.c.ρq_icl += dt_step * Yₜ.c.ρq_icl

                CA.step_vertical_scalar_transport!(
                    Y,
                    p_case,
                    dt_step,
                    integrator.cache,
                )

                ρ_out = vec(_host_arr(Y.c.ρ))
                χe_out = vec(_host_arr(Y.c.ρe_tot)) ./ ρ_out .- Φ_vec
                qt_out = vec(_host_arr(Y.c.ρq_tot)) ./ ρ_out
                ql_out = vec(_host_arr(Y.c.ρq_lcl)) ./ ρ_out
                qi_out = vec(_host_arr(Y.c.ρq_icl)) ./ ρ_out
                qv_out = qt_out .- ql_out .- qi_out
                integrals_after = (
                    e = _column_integral(Y.c.ρe_tot),
                    qt = _column_integral(Y.c.ρq_tot),
                    ql = _column_integral(Y.c.ρq_lcl),
                    qi = _column_integral(Y.c.ρq_icl),
                )
                return (;
                    χe_out,
                    qt_out,
                    ql_out,
                    qi_out,
                    qv_out,
                    integrals_before,
                    integrals_after,
                )
            end

            # Case A: clear air (`q_lcl = q_icl = 0`).
            res_clear = run_vt_case!(qv_prof, zeros(FT, nz), zeros(FT, nz))
            # Case B: compact cloud layer + `10⁻²⁰` clear-air condensate tail.
            res_cloud =
                run_vt_case!(qv_prof .+ ql_prof .+ qi_prof, ql_prof, qi_prof)
            # Case C: first-order donor-cell baseline for diffusive contrast.
            res_1st = run_vt_case!(
                qv_prof .+ ql_prof .+ qi_prof,
                ql_prof,
                qi_prof;
                upw = :first_order,
            )

            # 1. Zero cross-species throttling: `χ_e` is identical between clear
            #    and cloudy columns, and `q_vap` matches to machine roundoff.
            @test res_cloud.χe_out == res_clear.χe_out
            @test isapprox(
                res_cloud.qv_out[25:55],
                res_clear.qv_out[25:55];
                rtol = 16 * eps(FT),
                atol = 16 * eps(FT) * maximum(qv_prof),
            )
            @test isapprox(
                res_cloud.qv_out,
                res_clear.qv_out;
                rtol = 64 * eps(FT),
                atol = 64 * eps(FT) * maximum(qv_prof),
            )

            # 2. High-order accuracy stays active at the tropopause minimum
            #    (`k = 35:45`) and upper-troposphere clear-air flank (`k = 28:48`):
            #    far less numerical diffusion than first-order donor-cell.
            e_diff_fct_vs_1st =
                maximum(abs, res_cloud.χe_out[35:45] .- res_1st.χe_out[35:45])
            qv_rel_diff_fct_vs_1st = maximum(
                abs,
                (res_cloud.qv_out[28:48] .- res_1st.qv_out[28:48]) ./
                qv_prof[28:48],
            )
            @test e_diff_fct_vs_1st > FT(50)
            @test qv_rel_diff_fct_vs_1st > FT(2e-3)

            # 3. Exact conservation and realizability (`q_vap >= 0`, `q_c >= 0`,
            #    `Σ q_c <= q_tot`).
            rtol_c = FT === Float32 ? FT(1e-5) : FT(1e-12)
            @test isapprox(
                res_cloud.integrals_after.e,
                res_cloud.integrals_before.e;
                rtol = rtol_c,
            )
            @test isapprox(
                res_cloud.integrals_after.qt,
                res_cloud.integrals_before.qt;
                rtol = rtol_c,
            )
            @test isapprox(
                res_cloud.integrals_after.ql,
                res_cloud.integrals_before.ql;
                rtol = rtol_c,
            )
            @test isapprox(
                res_cloud.integrals_after.qi,
                res_cloud.integrals_before.qi;
                rtol = rtol_c,
            )
            @test minimum(res_cloud.ql_out) >= -eps(FT)
            @test minimum(res_cloud.qi_out) >= -eps(FT)
            @test minimum(res_cloud.qv_out) >= -eps(FT)
            @test all(
                res_cloud.ql_out .+ res_cloud.qi_out .<=
                res_cloud.qt_out .+ 16 * eps(FT) .* maximum(qv_prof),
            )

            # 4. Uniform profile preservation with nonzero condensates.
            qv_u = fill(FT(4e-3), nz)
            ql_u = fill(FT(6e-4), nz)
            qi_u = fill(FT(2e-4), nz)
            res_unif = run_vt_case!(qv_u .+ ql_u .+ qi_u, ql_u, qi_u)
            tol_u = FT === Float32 ? FT(1e-5) : FT(1e-13)
            @test maximum(abs, res_unif.qt_out ./ FT(4.8e-3) .- one(FT)) <= tol_u
            @test maximum(abs, res_unif.ql_out ./ FT(6e-4) .- one(FT)) <= tol_u
            @test maximum(abs, res_unif.qi_out ./ FT(2e-4) .- one(FT)) <= tol_u
            @test maximum(abs, res_unif.qv_out ./ FT(4e-3) .- one(FT)) <= tol_u

            # 5. Negative pre-transport vapor input is transported conservatively
            #    without silent mass creation or destruction.
            ql_over = copy(ql_prof)
            ql_over[12] = qv_prof[12] + FT(8e-4)
            res_neg = run_vt_case!(qv_prof .+ ql_prof, ql_over, zeros(FT, nz))
            @test isapprox(
                res_neg.integrals_after.qt,
                res_neg.integrals_before.qt;
                rtol = rtol_c,
            )
            @test isapprox(
                res_neg.integrals_after.ql,
                res_neg.integrals_before.ql;
                rtol = rtol_c,
            )

            # 6. Zero CPU allocations on the active non-equilibrium FCT path.
            if ClimaComms.device(Y.c) isa ClimaComms.AbstractCPUDevice
                CA.step_vertical_scalar_transport!(
                    Y,
                    p,
                    dt_step,
                    integrator.cache,
                )
                @test _alloc_vt(Y, p, dt_step, integrator.cache) == 0
            end
        end
    end
end

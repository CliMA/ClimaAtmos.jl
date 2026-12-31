#=
julia --project=.buildkite
using Revise; include("test/prognostic_equations/column_physics_step_water_repair_tests.jl")
=#
include("column_physics_step_helpers.jl")

@testset "Column Physics Step: Water Repair and Surface Caps" begin
    @testset "Water repair Stage 2 (self-donor, cross-cell, unrepaired deficit)" begin
        FT = Float64
        (; Y, p) = _build_sim(
            FT;
            z_elem = 8,
            z_max = FT(2000),
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            disable_surface_flux_tendency = true,
        )
        ᶜJ = Fields.local_geometry_field(Y.c).J
        ᶠlg = Fields.local_geometry_field(Y.f)
        A_sfc = vec(Array(parent(@. _surface_area(ᶠlg))))[1]

        # Stage 2: condensate-only donors in cells 1:3, tiny positive vapor in
        # cell 4 (Stage 1 falls short), self-donor with ρq_tot > 0 in cell 5,
        # self-donor with ρq_tot < 0 in cell 6, pure negative vapor in cell 7,
        # and untouched positive vapor above the deficits in cell 8.
        qt_host = zeros(FT, size(parent(Y.c.ρq_tot)))
        ql_host = zeros(FT, size(parent(Y.c.ρq_lcl)))
        qi_host = zeros(FT, size(parent(Y.c.ρq_icl)))
        qr_host = zeros(FT, size(parent(Y.c.ρq_rai)))
        qs_host = zeros(FT, size(parent(Y.c.ρq_sno)))

        for k in 1:3
            ql_host[k] = FT(1e-3)
            qi_host[k] = FT(5e-4)
            qr_host[k] = FT(4e-4)
            qs_host[k] = FT(3e-4)
            qt_host[k] = ql_host[k] + qi_host[k] + qr_host[k] + qs_host[k]
        end
        qt_host[4] = FT(1e-5)
        qt_host[5] = FT(2e-4)
        ql_host[5] = FT(5e-4)
        qi_host[5] = FT(3e-4)
        qt_host[6] = FT(-3e-4)
        ql_host[6] = FT(2e-4)
        qt_host[7] = FT(-4e-4)
        qt_host[8] = FT(5e-5)
        copyto!(parent(Y.c.ρq_tot), qt_host)
        copyto!(parent(Y.c.ρq_lcl), ql_host)
        copyto!(parent(Y.c.ρq_icl), qi_host)
        copyto!(parent(Y.c.ρq_rai), qr_host)
        copyto!(parent(Y.c.ρq_sno), qs_host)
        CA.set_precomputed_quantities!(Y, p, FT(0))

        ρ_before = copy(Array(parent(Y.c.ρ)))
        qt_before_arr = copy(Array(parent(Y.c.ρq_tot)))
        e_before_arr = copy(Array(parent(Y.c.ρe_tot)))
        ρd_before = Array(parent(Y.c.ρ .- Y.c.ρq_tot))
        qt_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        e_before = _col_sum(Y.c.ρe_tot, ᶜJ)

        CA.repair_column_water_conservatively!(Y, p)

        @test minimum(Array(parent(Y.c.ρq_lcl))) >= 0
        @test minimum(Array(parent(Y.c.ρq_icl))) >= 0
        @test minimum(Array(parent(Y.c.ρq_rai))) >= 0
        @test minimum(Array(parent(Y.c.ρq_sno))) >= 0
        # Level 8 lies strictly above all deficits and remains bitwise unchanged.
        @test Array(parent(Y.c.ρ))[8] === ρ_before[8]
        @test Array(parent(Y.c.ρq_tot))[8] === qt_before_arr[8]
        @test Array(parent(Y.c.ρe_tot))[8] === e_before_arr[8]
        ρqv_after = Array(
            parent(
                Y.c.ρq_tot .- Y.c.ρq_lcl .- Y.c.ρq_icl .- Y.c.ρq_rai .- Y.c.ρq_sno,
            ),
        )
        @test minimum(ρqv_after) >= -100 * eps(FT)
        @test maximum(abs.(Array(parent(Y.c.ρ .- Y.c.ρq_tot)) .- ρd_before)) <
              100 * eps(FT)
        @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - qt_before) <
              100 * eps(FT) * abs(qt_before)
        @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_before) <
              100 * eps(FT) * abs(e_before)
        if hasproperty(p.precomputed, :col_unrepaired_water_deficit)
            @test vec(Array(parent(p.precomputed.col_unrepaired_water_deficit)))[1] ==
                  zero(FT)
        end

        # All-negative column: repair cannot borrow, preserves column integrals,
        # and records the exact unrepaired deficit [kg m^-2]; a subsequent clean
        # column call overwrites the diagnostic back to zero on early return.
        @. Y.c.ρq_tot = FT(-2e-4)
        @. Y.c.ρq_lcl = FT(0)
        @. Y.c.ρq_icl = FT(0)
        @. Y.c.ρq_rai = FT(0)
        @. Y.c.ρq_sno = FT(0)
        CA.set_precomputed_quantities!(Y, p, FT(0))
        qt_neg_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        e_neg_before = _col_sum(Y.c.ρe_tot, ᶜJ)
        expected_deficit = -qt_neg_before / A_sfc

        CA.repair_column_water_conservatively!(Y, p)

        @test _col_sum(Y.c.ρq_tot, ᶜJ) ≈ qt_neg_before rtol = 1e-13
        @test _col_sum(Y.c.ρe_tot, ᶜJ) ≈ e_neg_before rtol = 1e-13
        if hasproperty(p.precomputed, :col_unrepaired_water_deficit)
            @test vec(Array(parent(p.precomputed.col_unrepaired_water_deficit)))[1] ≈
                  expected_deficit rtol = 1e-12
        end

        @. Y.c.ρq_tot = Y.c.ρ * FT(0.01)
        CA.repair_column_water_conservatively!(Y, p)
        if hasproperty(p.precomputed, :col_unrepaired_water_deficit)
            @test vec(Array(parent(p.precomputed.col_unrepaired_water_deficit)))[1] ==
                  zero(FT)
        end
        if _is_cpu(Y.c)
            @test _alloc_check(CA.repair_column_water_conservatively!, Y, p) == 0
        end
    end

    @testset "Downward-only water repair and EDMF stratosphere isolation" begin
        for FT in (Float32, Float64)
            # 1. Nearest-neighbor locality: a deficit at k = 5 borrows solely
            #    from k = 4, leaving k = 1:3 and k = 6:10 bitwise unchanged.
            for mp in (CA.EquilibriumMicrophysics0M(), CA.NonEquilibriumMicrophysics1M())
                (; Y, p) = _build_sim(
                    FT;
                    z_elem = 10,
                    z_max = FT(10000),
                    microphysics_model = mp,
                    disable_surface_flux_tendency = true,
                )
                ᶜJ = Fields.local_geometry_field(Y.c).J
                @. Y.c.ρq_tot = Y.c.ρ * FT(0.01)
                if mp isa CA.NonEquilibriumMicrophysics
                    @. Y.c.ρq_lcl = FT(0)
                    @. Y.c.ρq_icl = FT(0)
                    @. Y.c.ρq_rai = FT(0)
                    @. Y.c.ρq_sno = FT(0)
                end
                qt_host = Array(parent(Y.c.ρq_tot))
                qt_host[5] = FT(-1e-4)
                copyto!(parent(Y.c.ρq_tot), qt_host)
                CA.set_precomputed_quantities!(Y, p, FT(0))

                ρ_0 = copy(Array(parent(Y.c.ρ)))
                qt_0 = copy(Array(parent(Y.c.ρq_tot)))
                e_0 = copy(Array(parent(Y.c.ρe_tot)))
                ρd_0 = Array(parent(Y.c.ρ .- Y.c.ρq_tot))
                qt_sum_0 = _col_sum(Y.c.ρq_tot, ᶜJ)
                e_sum_0 = _col_sum(Y.c.ρe_tot, ᶜJ)

                CA.repair_column_water_conservatively!(Y, p)

                ρ_1 = Array(parent(Y.c.ρ))
                qt_1 = Array(parent(Y.c.ρq_tot))
                e_1 = Array(parent(Y.c.ρe_tot))
                @test qt_1[5] === zero(FT)
                @test qt_1[4] < qt_0[4]
                for k in (1, 2, 3, 6, 7, 8, 9, 10)
                    @test ρ_1[k] === ρ_0[k]
                    @test qt_1[k] === qt_0[k]
                    @test e_1[k] === e_0[k]
                end
                @test maximum(abs.(Array(parent(Y.c.ρ .- Y.c.ρq_tot)) .- ρd_0)) <
                      100 * eps(FT)
                @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - qt_sum_0) <
                      100 * eps(FT) * abs(qt_sum_0)
                @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_sum_0) <
                      100 * eps(FT) * abs(e_sum_0)
                if hasproperty(p.precomputed, :col_unrepaired_water_deficit)
                    @test vec(Array(parent(p.precomputed.col_unrepaired_water_deficit)))[1] ==
                          zero(FT)
                end
                if _is_cpu(Y.c)
                    @test _alloc_check(CA.repair_column_water_conservatively!, Y, p) == 0
                end
            end

            # 2. Stratosphere isolation in Stage 1 and Stage 2 (including
            #    uwdef > 0): an excess tropospheric deficit at k = 4 drains
            #    k = 1:3 and leaves k = 5:10 bitwise unchanged while conserving
            #    ρ_d, ∫ J ρq_tot, and ∫ J ρe_tot.
            for mp in (CA.EquilibriumMicrophysics0M(), CA.NonEquilibriumMicrophysics1M())
                (; Y, p) = _build_sim(
                    FT;
                    z_elem = 10,
                    z_max = FT(20000),
                    microphysics_model = mp,
                    disable_surface_flux_tendency = true,
                )
                ᶜJ = Fields.local_geometry_field(Y.c).J
                ᶠlg = Fields.local_geometry_field(Y.f)
                A_sfc = vec(Array(parent(@. _surface_area(ᶠlg))))[1]
                is_1m = mp isa CA.NonEquilibriumMicrophysics

                qt_host = zeros(FT, size(parent(Y.c.ρq_tot)))
                for k in 1:3
                    qt_host[k] = FT(2e-4)
                end
                qt_host[4] = FT(-2e-3)
                for k in 5:10
                    qt_host[k] = FT(5e-3)
                end
                if is_1m
                    ql_host = zeros(FT, size(parent(Y.c.ρq_lcl)))
                    qi_host = zeros(FT, size(parent(Y.c.ρq_icl)))
                    qr_host = zeros(FT, size(parent(Y.c.ρq_rai)))
                    qs_host = zeros(FT, size(parent(Y.c.ρq_sno)))
                    for k in 1:3
                        ql_host[k] = FT(1e-4)
                        qt_host[k] += ql_host[k]
                    end
                    for k in 5:10
                        ql_host[k] = FT(6e-4)
                        qi_host[k] = FT(4e-4)
                        qr_host[k] = FT(2e-4)
                        qs_host[k] = FT(1e-4)
                        qt_host[k] +=
                            ql_host[k] + qi_host[k] + qr_host[k] + qs_host[k]
                    end
                    copyto!(parent(Y.c.ρq_lcl), ql_host)
                    copyto!(parent(Y.c.ρq_icl), qi_host)
                    copyto!(parent(Y.c.ρq_rai), qr_host)
                    copyto!(parent(Y.c.ρq_sno), qs_host)
                end
                copyto!(parent(Y.c.ρq_tot), qt_host)
                CA.set_precomputed_quantities!(Y, p, FT(0))

                ρ_0 = copy(Array(parent(Y.c.ρ)))
                qt_0 = copy(Array(parent(Y.c.ρq_tot)))
                e_0 = copy(Array(parent(Y.c.ρe_tot)))
                ql_0 = is_1m ? copy(Array(parent(Y.c.ρq_lcl))) : nothing
                qi_0 = is_1m ? copy(Array(parent(Y.c.ρq_icl))) : nothing
                qr_0 = is_1m ? copy(Array(parent(Y.c.ρq_rai))) : nothing
                qs_0 = is_1m ? copy(Array(parent(Y.c.ρq_sno))) : nothing
                ρd_0 = Array(parent(Y.c.ρ .- Y.c.ρq_tot))
                qt_sum_0 = _col_sum(Y.c.ρq_tot, ᶜJ)
                e_sum_0 = _col_sum(Y.c.ρe_tot, ᶜJ)

                CA.repair_column_water_conservatively!(Y, p)

                ρ_1 = Array(parent(Y.c.ρ))
                qt_1 = Array(parent(Y.c.ρq_tot))
                e_1 = Array(parent(Y.c.ρe_tot))
                for k in 5:10
                    @test ρ_1[k] === ρ_0[k]
                    @test qt_1[k] === qt_0[k]
                    @test e_1[k] === e_0[k]
                    if is_1m
                        @test Array(parent(Y.c.ρq_lcl))[k] === ql_0[k]
                        @test Array(parent(Y.c.ρq_icl))[k] === qi_0[k]
                        @test Array(parent(Y.c.ρq_rai))[k] === qr_0[k]
                        @test Array(parent(Y.c.ρq_sno))[k] === qs_0[k]
                    end
                end
                @test maximum(abs.(Array(parent(Y.c.ρ .- Y.c.ρq_tot)) .- ρd_0)) <
                      100 * eps(FT)
                @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - qt_sum_0) <
                      100 * eps(FT) * abs(qt_sum_0)
                @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_sum_0) <
                      100 * eps(FT) * abs(e_sum_0)
                ρqv_1 = if is_1m
                    Array(
                        parent(
                            Y.c.ρq_tot .- Y.c.ρq_lcl .- Y.c.ρq_icl .- Y.c.ρq_rai .-
                            Y.c.ρq_sno,
                        ),
                    )
                else
                    qt_1
                end
                J_arr = Array(parent(ᶜJ))
                expected_uwdef = sum(max.(zero(FT), -J_arr .* ρqv_1)) / A_sfc
                @test expected_uwdef > zero(FT)
                if hasproperty(p.precomputed, :col_unrepaired_water_deficit)
                    uwdef = vec(
                        Array(parent(p.precomputed.col_unrepaired_water_deficit)),
                    )[1]
                    @test uwdef ≈ expected_uwdef rtol = 100 * eps(FT)
                end
            end

            # 3. Bottom-level (k = 1) deficit: no donor below exists, so
            #    k = 2:10 stay bitwise unchanged and col_unrepaired_water_deficit
            #    records the exact bottom-level deficit.
            for mp in (CA.EquilibriumMicrophysics0M(), CA.NonEquilibriumMicrophysics1M())
                (; Y, p) = _build_sim(
                    FT;
                    z_elem = 10,
                    z_max = FT(10000),
                    microphysics_model = mp,
                    disable_surface_flux_tendency = true,
                )
                ᶜJ = Fields.local_geometry_field(Y.c).J
                ᶠlg = Fields.local_geometry_field(Y.f)
                A_sfc = vec(Array(parent(@. _surface_area(ᶠlg))))[1]
                is_1m = mp isa CA.NonEquilibriumMicrophysics

                @. Y.c.ρq_tot = Y.c.ρ * FT(0.01)
                if is_1m
                    @. Y.c.ρq_lcl = Y.c.ρ * FT(5e-4)
                    @. Y.c.ρq_icl = FT(0)
                    @. Y.c.ρq_rai = FT(0)
                    @. Y.c.ρq_sno = FT(0)
                    ql_host = Array(parent(Y.c.ρq_lcl))
                    ql_host[1] = zero(FT)
                    copyto!(parent(Y.c.ρq_lcl), ql_host)
                end
                qt_host = Array(parent(Y.c.ρq_tot))
                qt_host[1] = FT(-3e-4)
                copyto!(parent(Y.c.ρq_tot), qt_host)
                CA.set_precomputed_quantities!(Y, p, FT(0))

                ρ_0 = copy(Array(parent(Y.c.ρ)))
                qt_0 = copy(Array(parent(Y.c.ρq_tot)))
                e_0 = copy(Array(parent(Y.c.ρe_tot)))
                ql_0 = is_1m ? copy(Array(parent(Y.c.ρq_lcl))) : nothing
                J_1 = Array(parent(ᶜJ))[1]
                expected_uwdef = -J_1 * qt_0[1] / A_sfc

                CA.repair_column_water_conservatively!(Y, p)

                ρ_1 = Array(parent(Y.c.ρ))
                qt_1 = Array(parent(Y.c.ρq_tot))
                e_1 = Array(parent(Y.c.ρe_tot))
                for k in 1:10
                    @test ρ_1[k] === ρ_0[k]
                    @test qt_1[k] === qt_0[k]
                    @test e_1[k] === e_0[k]
                    if is_1m
                        @test Array(parent(Y.c.ρq_lcl))[k] === ql_0[k]
                    end
                end
                if hasproperty(p.precomputed, :col_unrepaired_water_deficit)
                    uwdef = vec(
                        Array(parent(p.precomputed.col_unrepaired_water_deficit)),
                    )[1]
                    @test uwdef ≈ expected_uwdef rtol = 100 * eps(FT)
                end
                if _is_cpu(Y.c)
                    @test _alloc_check(CA.repair_column_water_conservatively!, Y, p) == 0
                end
            end

            # 4. Full step_column_physics! subcycle (n_sub = 2, PrognosticEDMFX
            #    + 1M) with tropospheric ρq_tot < 0 and ρq_lcl < 0 deficits:
            #    verifies dry-air, water, and total-energy closure and bitwise
            #    invariance of upper levels strictly above the active updraft
            #    and deficits across both step_edmf_and_env_turbulence! and
            #    repair_column_water_conservatively!.
            tc = CA.PrognosticEDMFX{1, true}(FT(0.05))
            edmfx = CA.EDMFXModel(;
                entr_model = CA.InvZEntrainment(),
                detr_model = CA.BuoyancyVelocityDetrainment(),
                sgs_mass_flux = true,
                sgs_diffusive_flux = false,
                nh_pressure = true,
                vertical_diffusion = false,
                scale_blending_method = CA.SmoothMinimumBlending(),
                updraft_picard_rounds = 0,
            )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 12,
                z_max = FT(12000),
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                disable_surface_flux_tendency = true,
                dt = FT(120),
            )
            num_sub2 = CA.AtmosNumerics(; dt_physics_substep = FT(60))
            p_sub = _with_cache(
                p;
                atmos = CA.AtmosModel(p.atmos; numerics = num_sub2),
            )
            ᶜJ = Fields.local_geometry_field(Y.c).J
            ᶠlg = Fields.local_geometry_field(Y.f)
            A_sfc = vec(Array(parent(@. _surface_area(ᶠlg))))[1]
            zc = Fields.coordinate_field(Y.c).z
            zf = Fields.coordinate_field(Y.f).z

            @. Y.c.uₕ = CA.C12(FT(0), FT(0))
            @. Y.c.ρtke = FT(0)
            @. Y.c.ρq_tot = ifelse(zc < FT(4500), Y.c.ρ * FT(0.008), Y.c.ρ * FT(3e-6))
            @. Y.c.ρq_lcl = ifelse(zc < FT(4500), Y.c.ρ * FT(2e-4), FT(0))
            @. Y.c.ρq_icl = FT(0)
            @. Y.c.ρq_rai = FT(0)
            @. Y.c.ρq_sno = FT(0)
            @. Y.c.sgsʲs.:(1).ρa = ifelse(zc < FT(3500), Y.c.ρ * FT(0.04), FT(0))
            @. Y.c.sgsʲs.:(1).q_tot = ifelse(zc < FT(3500), FT(0.008), FT(0))
            @. Y.c.sgsʲs.:(1).q_lcl = ifelse(zc < FT(3500), FT(1e-4), FT(0))
            @. Y.c.sgsʲs.:(1).q_icl = FT(0)
            @. Y.c.sgsʲs.:(1).q_rai = FT(0)
            @. Y.c.sgsʲs.:(1).q_sno = FT(0)
            @. Y.f.sgsʲs.:(1).u₃ = ifelse(
                (zf > FT(0)) & (zf < FT(3500)),
                Geometry.Covariant3Vector(Geometry.WVector(FT(1.5)), ᶠlg),
                CA.C3(FT(0)),
            )
            CA.set_precomputed_quantities!(Y, p_sub, FT(0))
            @. Y.c.sgsʲs.:(1).mse =
                ifelse(zc < FT(3500), p_sub.precomputed.ᶜh_tot, FT(0))

            # Clean twin (identical except positive tropospheric k = 5 water) to
            # verify bitwise invariance of upper-level ρe_tot across the
            # `(ρe + p) - p` enthalpy round-trip in `_EDMFEnergyKernel`.
            Y_clean = deepcopy(Y)

            # Inject tropospheric negative ρq_tot and ρq_lcl at k = 5 (z = 4.5 km),
            # strictly below the quiescent stratosphere (k = 7:12, z >= 6.5 km).
            qt_host = Array(parent(Y.c.ρq_tot))
            qt_host[5] = FT(-5e-5)
            copyto!(parent(Y.c.ρq_tot), qt_host)
            ql_host = Array(parent(Y.c.ρq_lcl))
            ql_host[5] = FT(-1e-5)
            ql_host[8] = FT(1e-6)
            copyto!(parent(Y.c.ρq_lcl), ql_host)
            ql_clean_host = Array(parent(Y_clean.c.ρq_lcl))
            ql_clean_host[8] = FT(1e-6)
            copyto!(parent(Y_clean.c.ρq_lcl), ql_clean_host)

            # Direct check on step_edmf_and_env_turbulence! before water repair.
            Y_ed_clean = deepcopy(Y_clean)
            CA.set_precomputed_quantities!(Y_ed_clean, p_sub, FT(0))
            CA.step_edmf_and_env_turbulence!(Y_ed_clean, p_sub, FT(0), FT(60))
            e_ed_clean = copy(Array(parent(Y_ed_clean.c.ρe_tot)))

            Y_ed = deepcopy(Y)
            CA.set_precomputed_quantities!(Y_ed, p_sub, FT(0))
            ρ_ed0 = copy(Array(parent(Y_ed.c.ρ)))
            qt_ed0 = copy(Array(parent(Y_ed.c.ρq_tot)))
            e_ed0 = copy(Array(parent(Y_ed.c.ρe_tot)))
            p_ed0 = copy(Array(parent(p_sub.precomputed.ᶜp)))
            ql_ed0 = copy(Array(parent(Y_ed.c.ρq_lcl)))
            CA.step_edmf_and_env_turbulence!(Y_ed, p_sub, FT(0), FT(60))
            for k in 7:12
                @test Array(parent(Y_ed.c.ρ))[k] === ρ_ed0[k]
                @test Array(parent(Y_ed.c.ρq_tot))[k] === qt_ed0[k]
                @test Array(parent(Y_ed.c.ρe_tot))[k] === e_ed_clean[k]
                @test abs(Array(parent(Y_ed.c.ρe_tot))[k] - e_ed0[k]) <=
                      10 * eps(FT) * (abs(e_ed0[k]) + abs(p_ed0[k]))
                @test Array(parent(Y_ed.c.ρq_lcl))[k] === ql_ed0[k]
            end

            # Full 2-substep step_column_physics! (keep k = 7:12 condensate-free
            # so microphysics leaves the unsaturated stratosphere strictly idle).
            Δt_step = FT(120)
            ql_clean_host[8] = zero(FT)
            copyto!(parent(Y_clean.c.ρq_lcl), ql_clean_host)
            CA.set_precomputed_quantities!(Y_clean, p_sub, FT(0))
            CA.step_column_physics!(Y_clean, p_sub, FT(0), Δt_step)
            e_clean = copy(Array(parent(Y_clean.c.ρe_tot)))

            ql_host[8] = zero(FT)
            copyto!(parent(Y.c.ρq_lcl), ql_host)
            CA.set_precomputed_quantities!(Y, p_sub, FT(0))
            ρ_0 = copy(Array(parent(Y.c.ρ)))
            qt_0 = copy(Array(parent(Y.c.ρq_tot)))
            e_0 = copy(Array(parent(Y.c.ρe_tot)))
            p_0 = copy(Array(parent(p_sub.precomputed.ᶜp)))
            ql_0 = copy(Array(parent(Y.c.ρq_lcl)))
            qi_0 = copy(Array(parent(Y.c.ρq_icl)))
            qr_0 = copy(Array(parent(Y.c.ρq_rai)))
            qs_0 = copy(Array(parent(Y.c.ρq_sno)))
            ρd_sum_0 = _col_sum(Y.c.ρ .- Y.c.ρq_tot, ᶜJ)
            qt_sum_0 = _col_sum(Y.c.ρq_tot, ᶜJ)
            e_sum_0 = _col_sum(Y.c.ρe_tot, ᶜJ)

            CA.step_column_physics!(Y, p_sub, FT(0), Δt_step)

            for k in 7:12
                @test Array(parent(Y.c.ρ))[k] === ρ_0[k]
                @test Array(parent(Y.c.ρq_tot))[k] === qt_0[k]
                @test Array(parent(Y.c.ρe_tot))[k] === e_clean[k]
                @test abs(Array(parent(Y.c.ρe_tot))[k] - e_0[k]) <=
                      10 * eps(FT) * (abs(e_0[k]) + abs(p_0[k]))
                @test Array(parent(Y.c.ρq_lcl))[k] === ql_0[k]
                @test Array(parent(Y.c.ρq_icl))[k] === qi_0[k]
                @test Array(parent(Y.c.ρq_rai))[k] === qr_0[k]
                @test Array(parent(Y.c.ρq_sno))[k] === qs_0[k]
            end
            P_sfc =
                (
                    vec(Array(parent(p_sub.precomputed.surface_rain_flux)))[1] +
                    vec(Array(parent(p_sub.precomputed.surface_snow_flux)))[1]
                ) * A_sfc
            pet_sfc =
                vec(
                    Array(
                        parent(
                            p_sub.precomputed.col_integrated_precip_energy_tendency,
                        ),
                    ),
                )[1] * A_sfc
            @test abs(_col_sum(Y.c.ρ .- Y.c.ρq_tot, ᶜJ) - ρd_sum_0) <
                  100 * eps(FT) * abs(ρd_sum_0)
            @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - Δt_step * P_sfc - qt_sum_0) <
                  100 * eps(FT) * abs(qt_sum_0)
            @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - Δt_step * pet_sfc - e_sum_0) <
                  100 * eps(FT) * abs(e_sum_0)
            ρqv_post = Array(
                parent(
                    Y.c.ρq_tot .- Y.c.ρq_lcl .- Y.c.ρq_icl .- Y.c.ρq_rai .-
                    Y.c.ρq_sno,
                ),
            )
            @test minimum(ρqv_post) >= -100 * eps(FT)
            if hasproperty(p_sub.precomputed, :col_unrepaired_water_deficit)
                @test vec(
                    Array(parent(p_sub.precomputed.col_unrepaired_water_deficit)),
                )[1] == zero(FT)
            end
            if _is_cpu(Y.c)
                @test _alloc_check(CA.step_column_physics!, Y, p_sub, FT(0), Δt_step) ==
                      0
            end

            # 5. `column_water_repair = false` disables borrowing in both
            #    `repair_column_water_conservatively!` and EDMF post-FCT
            #    non-negativity repair with 0 B CPU allocations.
            for mp in (CA.EquilibriumMicrophysics0M(), CA.NonEquilibriumMicrophysics1M())
                (; Y, p) = _build_sim(
                    FT;
                    z_elem = 8,
                    z_max = FT(8000),
                    microphysics_model = mp,
                    disable_surface_flux_tendency = true,
                )
                p_off = _with_cache(
                    p;
                    atmos = CA.AtmosModel(
                        p.atmos;
                        numerics = CA.AtmosNumerics(; column_water_repair = false),
                    ),
                )
                @. Y.c.ρq_tot = Y.c.ρ * FT(0.01)
                qt_h = Array(parent(Y.c.ρq_tot))
                qt_h[4] = FT(-2e-4)
                copyto!(parent(Y.c.ρq_tot), qt_h)
                if mp isa CA.NonEquilibriumMicrophysics
                    @. Y.c.ρq_lcl = Y.c.ρ * FT(5e-4)
                    @. Y.c.ρq_icl = FT(0)
                    @. Y.c.ρq_rai = FT(0)
                    @. Y.c.ρq_sno = FT(0)
                    ql_h = Array(parent(Y.c.ρq_lcl))
                    ql_h[5] = FT(-1e-5)
                    copyto!(parent(Y.c.ρq_lcl), ql_h)
                end
                CA.set_precomputed_quantities!(Y, p_off, FT(0))
                ρ_0 = copy(Array(parent(Y.c.ρ)))
                qt_0 = copy(Array(parent(Y.c.ρq_tot)))
                e_0 = copy(Array(parent(Y.c.ρe_tot)))
                ql_0 =
                    mp isa CA.NonEquilibriumMicrophysics ?
                    copy(Array(parent(Y.c.ρq_lcl))) : nothing

                CA.repair_column_water_conservatively!(Y, p_off)
                @test Array(parent(Y.c.ρ)) == ρ_0
                @test Array(parent(Y.c.ρq_tot)) == qt_0
                @test Array(parent(Y.c.ρe_tot)) == e_0
                if mp isa CA.NonEquilibriumMicrophysics
                    @test Array(parent(Y.c.ρq_lcl)) == ql_0
                end
                if _is_cpu(Y.c)
                    @test _alloc_check(CA.repair_column_water_conservatively!, Y, p_off) ==
                          0
                end
            end

            # 6. Multi-donor nearest-neighbor cascade stopping: a deficit at
            #    k = 7 drains k = 6 completely and partially borrows from k = 5,
            #    leaving k = 1:4 and k = 8:10 bitwise untouched.
            (; Y, p) = _build_sim(
                FT;
                z_elem = 10,
                z_max = FT(10000),
                microphysics_model = CA.EquilibriumMicrophysics0M(),
                disable_surface_flux_tendency = true,
            )
            ᶜJ_c = Fields.local_geometry_field(Y.c).J
            qt_c = fill(FT(2e-3), size(parent(Y.c.ρq_tot)))
            qt_c[6] = FT(1e-4)
            qt_c[7] = FT(-3e-4)
            copyto!(parent(Y.c.ρq_tot), qt_c)
            CA.set_precomputed_quantities!(Y, p, FT(0))
            ρ_c0 = copy(Array(parent(Y.c.ρ)))
            qt_c0 = copy(Array(parent(Y.c.ρq_tot)))
            e_c0 = copy(Array(parent(Y.c.ρe_tot)))
            ρd_c0 = Array(parent(Y.c.ρ .- Y.c.ρq_tot))
            qt_csum0 = _col_sum(Y.c.ρq_tot, ᶜJ_c)
            e_csum0 = _col_sum(Y.c.ρe_tot, ᶜJ_c)

            CA.repair_column_water_conservatively!(Y, p)
            qt_c1 = Array(parent(Y.c.ρq_tot))
            @test qt_c1[7] === zero(FT)
            @test qt_c1[6] === zero(FT)
            @test zero(FT) < qt_c1[5] < qt_c0[5]
            for k in (1, 2, 3, 4, 8, 9, 10)
                @test Array(parent(Y.c.ρ))[k] === ρ_c0[k]
                @test qt_c1[k] === qt_c0[k]
                @test Array(parent(Y.c.ρe_tot))[k] === e_c0[k]
            end
            @test maximum(abs.(Array(parent(Y.c.ρ .- Y.c.ρq_tot)) .- ρd_c0)) <
                  100 * eps(FT)
            @test abs(_col_sum(Y.c.ρq_tot, ᶜJ_c) - qt_csum0) <
                  100 * eps(FT) * abs(qt_csum0)
            @test abs(_col_sum(Y.c.ρe_tot, ᶜJ_c) - e_csum0) <
                  100 * eps(FT) * abs(e_csum0)

            # 7. `AdvanceGM = true` defers negative `ρq_tot` repair to
            #    `repair_column_water_conservatively!` without touching levels
            #    above the deficit, and `column_water_repair = false` leaves
            #    negative cloud liquid unborrowed in EDMF FCT commit.
            (; Y, p) = _build_sim(
                FT;
                z_elem = 10,
                z_max = FT(10000),
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                disable_surface_flux_tendency = true,
                dt = FT(60),
            )
            p_gm_on = _with_cache(
                p;
                atmos = CA.AtmosModel(
                    p.atmos;
                    numerics = CA.AtmosNumerics(; column_water_repair = true),
                ),
            )
            p_gm_off = _with_cache(
                p;
                atmos = CA.AtmosModel(
                    p.atmos;
                    numerics = CA.AtmosNumerics(; column_water_repair = false),
                ),
            )
            zc_g = Fields.coordinate_field(Y.c).z
            @. Y.c.ρq_tot = Y.c.ρ * FT(0.008)
            @. Y.c.ρq_lcl = ifelse(zc_g < FT(5000), Y.c.ρ * FT(3e-4), FT(0))
            @. Y.c.ρq_icl = FT(0)
            @. Y.c.ρq_rai = FT(0)
            @. Y.c.ρq_sno = FT(0)
            @. Y.c.sgsʲs.:(1).ρa = FT(0)
            @. Y.c.sgsʲs.:(1).q_tot = FT(0.008)
            @. Y.c.sgsʲs.:(1).q_lcl = FT(0)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(0))
            qt_g = Array(parent(Y.c.ρq_tot))
            qt_g[5] = FT(-4e-5)
            copyto!(parent(Y.c.ρq_tot), qt_g)
            ql_g = Array(parent(Y.c.ρq_lcl))
            ql_g[5] = FT(-2e-5)
            copyto!(parent(Y.c.ρq_lcl), ql_g)
            ᶠF̃_z = zero(p.scratch.ᶠF̃)
            Y_on = deepcopy(Y)
            Y_off = deepcopy(Y)
            CA.set_precomputed_quantities!(Y_on, p_gm_on, FT(0))
            CA.set_precomputed_quantities!(Y_off, p_gm_off, FT(0))
            qt_top0 = copy(Array(parent(Y_on.c.ρq_tot)))
            CA.step_edmf_and_env_turbulence!(
                Y_on, p_gm_on, FT(0), FT(60); ᶠF̃ = ᶠF̃_z, advance_gm_flux = true,
            )
            CA.step_edmf_and_env_turbulence!(
                Y_off, p_gm_off, FT(0), FT(60); ᶠF̃ = ᶠF̃_z, advance_gm_flux = true,
            )
            # Negative ρq_tot stays deferred until repair_column_water_conservatively!,
            # while ρq_lcl is repaired downward under `column_water_repair = true`
            # and left negative under `false`.
            @test Array(parent(Y_on.c.ρq_tot))[5] < zero(FT)
            @test Array(parent(Y_on.c.ρq_lcl))[5] >= zero(FT)
            @test Array(parent(Y_off.c.ρq_lcl))[5] < zero(FT)
            for k in 6:10
                @test Array(parent(Y_on.c.ρq_tot))[k] === qt_top0[k]
            end
            CA.repair_column_water_conservatively!(Y_on, p_gm_on)
            @test minimum(Array(parent(Y_on.c.ρq_tot))) >= -100 * eps(FT)
            for k in 6:10
                @test Array(parent(Y_on.c.ρq_tot))[k] === qt_top0[k]
            end

            # 8. `NonEquilibriumMicrophysics2M`: Stage-2 condensate rescaling
            #    scales `ρn_lcl`/`ρn_rai` proportionally and EDMF extra-scalar
            #    borrowing repairs negative `ρn_lcl`/`ρn_rai` downward only.
            (; Y, p) = _build_sim(
                FT;
                z_elem = 8,
                z_max = FT(8000),
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.NonEquilibriumMicrophysics2M(),
                disable_surface_flux_tendency = true,
                dt = FT(60),
            )
            @. Y.c.ρq_tot = Y.c.ρ * FT(0.004)
            @. Y.c.ρq_lcl = Y.c.ρ * FT(3e-3)
            @. Y.c.ρq_rai = Y.c.ρ * FT(3e-3)
            @. Y.c.ρq_icl = FT(0)
            @. Y.c.ρq_sno = FT(0)
            @. Y.c.ρn_lcl = Y.c.ρ * FT(1e8)
            @. Y.c.ρn_rai = Y.c.ρ * FT(1e4)
            @. Y.c.sgsʲs.:(1).ρa = FT(0)
            @. Y.c.sgsʲs.:(1).q_tot = FT(0.004)
            @. Y.c.sgsʲs.:(1).q_lcl = FT(0)
            @. Y.c.sgsʲs.:(1).q_rai = FT(0)
            @. Y.c.sgsʲs.:(1).n_lcl = FT(0)
            @. Y.c.sgsʲs.:(1).n_rai = FT(0)
            @. Y.f.sgsʲs.:(1).u₃ = CA.C3(FT(0))
            # Make level 4 exceed q_tot (sum = 6e-3 > 4e-3 => scale = 2/3) while
            # level 6 stays under budget (bitwise invariant).
            ql2_h = Array(parent(Y.c.ρq_lcl))
            qr2_h = Array(parent(Y.c.ρq_rai))
            ql2_h[5:8] .= zero(FT)
            qr2_h[5:8] .= zero(FT)
            copyto!(parent(Y.c.ρq_lcl), ql2_h)
            copyto!(parent(Y.c.ρq_rai), qr2_h)
            CA.set_precomputed_quantities!(Y, p, FT(0))
            nl_before = copy(Array(parent(Y.c.ρn_lcl)))
            nr_before = copy(Array(parent(Y.c.ρn_rai)))
            CA.repair_column_water_conservatively!(Y, p)
            @test Array(parent(Y.c.ρn_lcl))[4] ≈ FT(2 / 3) * nl_before[4] rtol =
                100 * eps(FT)
            @test Array(parent(Y.c.ρn_rai))[4] ≈ FT(2 / 3) * nr_before[4] rtol =
                100 * eps(FT)
            for k in 5:8
                @test Array(parent(Y.c.ρn_lcl))[k] === nl_before[k]
                @test Array(parent(Y.c.ρn_rai))[k] === nr_before[k]
            end
            # Negative ρn_lcl / ρn_rai at k = 4 in EDMFExtraScalarTwoStreamSweep
            # borrows strictly from below (k = 3), leaving k = 5:8 bitwise unchanged.
            nl_h = Array(parent(Y.c.ρn_lcl))
            nr_h = Array(parent(Y.c.ρn_rai))
            nl_h[4] = FT(-1e6)
            nr_h[4] = FT(-1e2)
            copyto!(parent(Y.c.ρn_lcl), nl_h)
            copyto!(parent(Y.c.ρn_rai), nr_h)
            nl_top0 = copy(Array(parent(Y.c.ρn_lcl)))
            nr_top0 = copy(Array(parent(Y.c.ρn_rai)))
            CA.set_precomputed_quantities!(Y, p, FT(0))
            CA.step_edmf_and_env_turbulence!(Y, p, FT(0), FT(60))
            @test Array(parent(Y.c.ρn_lcl))[4] >= zero(FT)
            @test Array(parent(Y.c.ρn_rai))[4] >= zero(FT)
            @test Array(parent(Y.c.ρn_lcl))[3] < nl_top0[3]
            @test Array(parent(Y.c.ρn_rai))[3] < nr_top0[3]
            for k in 5:8
                @test Array(parent(Y.c.ρn_lcl))[k] === nl_top0[k]
                @test Array(parent(Y.c.ρn_rai))[k] === nr_top0[k]
            end
        end
    end

    @testset "Unified EDMF non-draft tracer and TKE density consistency" begin
        for FT in (Float32, Float64)
            tc = CA.PrognosticEDMFX{1, true}(FT(0.05))
            edmfx = CA.EDMFXModel(;
                entr_model = CA.InvZEntrainment(),
                detr_model = CA.BuoyancyVelocityDetrainment(),
                sgs_mass_flux = true,
                sgs_diffusive_flux = true,
                nh_pressure = false,
                vertical_diffusion = false,
                scale_blending_method = CA.SmoothMinimumBlending(),
                updraft_picard_rounds = 0,
            )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 10,
                z_max = FT(4000),
                turbconv_model = tc,
                edmfx_model = edmfx,
                microphysics_model = CA.EquilibriumMicrophysics0M(),
                disable_surface_flux_tendency = true,
                advection_test = true,
                dt = FT(120),
            )
            # Attach a grid-mean-only passive tracer absent from `sgsʲs.:(1)`
            # so both `ρtke` and `gm_only_names` diffusion are exercised.
            tke_const = FT(0.5)
            tr_const = FT(2e-3)
            Yc_ext = broadcast(
                (c, ρ) -> merge(c, (; ρq_gm_only = ρ * tr_const)),
                Y.c,
                Y.c.ρ,
            )
            Y_ext = Fields.FieldVector(; c = Yc_ext, f = deepcopy(Y.f))
            @. Y_ext.c.uₕ = CA.C12(FT(0), FT(0))
            @. Y_ext.f.u₃ = CA.C3(FT(0))
            @. Y_ext.c.ρq_tot = Y_ext.c.ρ * FT(0.005)
            @. Y_ext.c.ρtke = Y_ext.c.ρ * tke_const
            @. Y_ext.c.sgsʲs.:(1).ρa = FT(0)
            @. Y_ext.c.sgsʲs.:(1).q_tot = FT(0.005)
            @. Y_ext.f.sgsʲs.:(1).u₃ = CA.C3(FT(0))

            p_sub = _with_cache(
                p;
                atmos = CA.AtmosModel(
                    p.atmos;
                    numerics = CA.AtmosNumerics(; dt_physics_substep = FT(60)),
                ),
            )
            CA.set_precomputed_quantities!(Y_ext, p_sub, FT(0))
            @. Y_ext.c.sgsʲs.:(1).mse = p_sub.precomputed.ᶜh_tot
            # Strong nonzero face mass flux `ᶠF̃` driving large `∂(ρw)/∂z`
            # changes in `ᶜρ` across the two 60 s substeps, plus nonzero `ᶠK_h`
            # so `implicit_vertical_diffusion!(ρχs, ᶜρ, ...)` actively runs.
            ᶠlg = Fields.local_geometry_field(Y_ext.f)
            z_f = Fields.coordinate_field(Y_ext.f).z
            ᶠF̃ = p_sub.scratch.ᶠF̃
            @. ᶠF̃ = Geometry.Contravariant3Vector(
                Geometry.WVector(FT(0.4) * sin(FT(2π) * z_f / FT(4000))),
                ᶠlg,
            )
            @. p_sub.precomputed.ᶠK_h = FT(25)

            # Simulate a 1-stage post-ARK state `ρ^{n+1} = ρ⁰ + Δt D_ρ` with
            # `D_ρ = -(1 / J) ᶜdiff(J F̃)` and rewind through
            # `step_vertical_scalar_transport!(...; skip_edmf_scalars = true)`.
            ᶜJ = Fields.local_geometry_field(Y_ext.c).J
            ᶜdiff = Operators.FaceDifferenceF2C()
            ext_f = CA.ColumnSolvers.extensive_face_flux
            ρ0_arr = copy(Array(parent(Y_ext.c.ρ)))
            ᶜD_ρ = @. -(ᶜdiff(ext_f(ᶠF̃, ᶠlg)) / ᶜJ)
            @. Y_ext.c.ρ += FT(120) * ᶜD_ρ
            @test maximum(abs, Array(parent(Y_ext.c.ρ)) .- ρ0_arr) > FT(1e-2)
            mock_T_imp = ((;
                c = (;
                    ρ = ᶜD_ρ,
                    ρe_tot = zero(Y_ext.c.ρe_tot),
                    ρq_tot = zero(Y_ext.c.ρq_tot),
                ),
            ),)
            mock_cache = (;
                tableau = (;
                    a_imp = CTS.SparseCoeffs(FT[1;;]),
                    b_imp = CTS.SparseCoeffs(FT[1]),
                ),
                T_imp = mock_T_imp,
            )
            p_sub.precomputed.stage_face_quantity_mask[] = UInt16(0)

            ᶠF̃_rec = CA.step_vertical_scalar_transport!(
                Y_ext, p_sub, FT(120), mock_cache; skip_edmf_scalars = true,
            )
            # Rewound `ρ` equals `ρ⁰`, and `ρtke / ρ` and `ρq_gm_only / ρ` stay
            # uniform (not prematurely advanced to `n+1`).
            @test Array(parent(Y_ext.c.ρ)) ≈ ρ0_arr rtol = 50 * eps(FT)
            @test maximum(
                abs, Array(parent(Y_ext.c.ρtke ./ Y_ext.c.ρ)) .- tke_const,
            ) <= 50 * eps(FT) * tke_const
            @test maximum(
                abs, Array(parent(Y_ext.c.ρq_gm_only ./ Y_ext.c.ρ)) .- tr_const,
            ) <= 50 * eps(FT) * tr_const

            # Advance across both 60 s substeps with `advance_gm_flux = true`:
            # after substep 1 (intermediate `ρ`) and substep 2 (end-of-step `ρ`),
            # both `ρtke / ρ` and `ρq_gm_only / ρ` remain exact uniform fixed
            # points despite strong density convergence and active diffusion.
            for _m in 1:2
                @. p_sub.precomputed.ᶠK_h = FT(25)
                CA.step_edmf_and_env_turbulence!(
                    Y_ext, p_sub, FT(0), FT(60);
                    ᶠF̃ = ᶠF̃_rec, advance_gm_flux = true,
                )
                @test maximum(
                    abs, Array(parent(Y_ext.c.ρtke ./ Y_ext.c.ρ)) .- tke_const,
                ) <= 200 * eps(FT) * tke_const
                @test maximum(
                    abs,
                    Array(parent(Y_ext.c.ρq_gm_only ./ Y_ext.c.ρ)) .- tr_const,
                ) <= 200 * eps(FT) * tr_const
            end
            if _is_cpu(Y_ext.c)
                _step_uni!(Y_, p_, F_) = CA.step_edmf_and_env_turbulence!(
                    Y_, p_, FT(0), FT(60); ᶠF̃ = F_, advance_gm_flux = true,
                )
                @test _alloc_check(_step_uni!, Y_ext, p_sub, ᶠF̃_rec) == 0
            end
        end
    end

    @testset "Post-microphysics water repair in step_column_physics!" begin
        FT = Float64
        (; Y, p) = _build_sim(
            FT;
            z_elem = 8,
            z_max = FT(4000),
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            disable_surface_flux_tendency = true,
        )
        ᶜJ = Fields.local_geometry_field(Y.c).J
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.006)
        @. Y.c.ρq_lcl = Y.c.ρ * FT(1e-3)
        @. Y.c.ρq_rai = Y.c.ρ * FT(2e-4)
        CA.set_precomputed_quantities!(Y, p, FT(0))

        # Step microphysics, then inject a negative ρq_tot and verify
        # `repair_column_water_conservatively!(Y, p; refresh_kinetic = false)`
        # repairs it conservatively without touching kinetic energy.
        CA.step_coupled_microphysics_sedimentation!(Y, p, FT(60))
        qt_host = Array(parent(Y.c.ρq_tot))
        qt_host[2] = FT(-5e-5)
        copyto!(parent(Y.c.ρq_tot), qt_host)
        qt_before = _col_sum(Y.c.ρq_tot, ᶜJ)
        e_before = _col_sum(Y.c.ρe_tot, ᶜJ)
        CA.repair_column_water_conservatively!(Y, p; refresh_kinetic = false)
        @test minimum(Array(parent(Y.c.ρq_tot))) >= -100 * eps(FT)
        @test abs(_col_sum(Y.c.ρq_tot, ᶜJ) - qt_before) <
              100 * eps(FT) * abs(qt_before)
        @test abs(_col_sum(Y.c.ρe_tot, ᶜJ) - e_before) <
              100 * eps(FT) * abs(e_before)

        # Full step_column_physics! runs pre- and post-microphysics water repair
        # with zero CPU allocations and keeps all water species nonnegative.
        CA.step_column_physics!(Y, p, FT(0), FT(60))
        @test minimum(Array(parent(Y.c.ρq_tot))) >= -100 * eps(FT)
        @test minimum(
            Array(
                parent(
                    Y.c.ρq_tot .- Y.c.ρq_lcl .- Y.c.ρq_icl .- Y.c.ρq_rai .- Y.c.ρq_sno,
                ),
            ),
        ) >= -100 * eps(FT)
        if hasproperty(p.precomputed, :col_unrepaired_water_deficit)
            @test vec(Array(parent(p.precomputed.col_unrepaired_water_deficit)))[1] ==
                  zero(FT)
        end
        if _is_cpu(Y.c)
            @test _alloc_check(CA.step_column_physics!, Y, p, FT(0), FT(60)) == 0
        end
    end

    @testset "Standalone surface moisture sink cap (VertDiff, EDMFX, coupled)" begin
        FT = Float64
        slab = CA.SurfaceConditions.SlabOceanTemperature{FT}(;
            depth_ocean = FT(50),
            ρ_ocean = FT(1025),
            cp_ocean = FT(3985),
            q_flux = false,
        )
        mo_bulk = CA.SurfaceConditions.MoninObukhov(; z0m = FT(1e-3), z0b = FT(1e-3))
        sfc_bulk = CA.AtmosSurface(; flux_scheme = mo_bulk, temperature = slab)
        vd = CA.DecayWithHeightDiffusion{FT}(;
            disable_momentum_vertical_diffusion = false,
            H = FT(1000),
            D₀ = FT(5),
        )

        # 1) VerticalDiffusion + standalone bulk MoninObukhov + SlabOcean
        (; Y, p) = _build_sim(
            FT;
            z_elem = 8,
            z_max = FT(2000),
            vertical_diffusion = vd,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_bulk,
            disable_surface_flux_tendency = false,
        )
        tps = CAP.thermodynamics_params(p.params)
        ᶜJ = Fields.local_geometry_field(Y.c).J
        ᶠlg = Fields.local_geometry_field(Y.f)
        J_1 = Array(parent(ᶜJ))[1]
        sfc_factor = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg))))[1]
        A_sfc = vec(Array(parent(@. _surface_area(ᶠlg))))[1]
        Φ_sfc = CA.geopotential(
            TD.Parameters.grav(tps),
            vec(Array(parent(Fields.coordinate_field(Y.f).z)))[1],
        )
        hcap = slab.ρ_ocean * slab.cp_ocean * slab.depth_ocean

        @. Y.c.ρq_tot = Y.c.ρ * FT(0.005)
        qt_host = Array(parent(Y.c.ρq_tot))
        qt_host[1] = Array(parent(Y.c.ρ))[1] * FT(1e-5)
        copyto!(parent(Y.c.ρq_tot), qt_host)
        @. Y.c.ρq_lcl = FT(0)
        @. Y.c.ρq_icl = FT(0)
        @. Y.c.ρq_rai = FT(0)
        @. Y.c.ρq_sno = FT(0)
        CA.set_precomputed_quantities!(Y, p, FT(0))

        fq_old = FT(-0.1)
        fh_old = FT(-2.5e5)
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(fq_old)
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(fh_old)
        T_sfc = vec(Array(parent(p.precomputed.sfc_conditions.T_sfc)))[1]
        ρqt_1_old = Array(parent(Y.c.ρq_tot))[1]

        w_tot_before =
            _col_sum(Y.c.ρq_tot, ᶜJ) + vec(Array(parent(Y.sfc.water)))[1] * A_sfc
        e_tot_before =
            _col_sum(Y.c.ρe_tot, ᶜJ) + hcap * vec(Array(parent(Y.sfc.T)))[1] * A_sfc

        Δt_s = FT(60)
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), Δt_s)
        CA._step_slab_ocean_turbulent!(Y, p, Δt_s)

        fq_new = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_q_tot.components.data.:1)),
        )[1]
        fh_new = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1)),
        )[1]
        @test fq_new > fq_old
        @test fq_new ≈ -(J_1 * ρqt_1_old) / (Δt_s * sfc_factor) rtol = 1e-12
        fh_expected =
            fh_old + (fq_new - fq_old) * (TD.enthalpy_vapor(tps, T_sfc) + Φ_sfc)
        @test fh_new ≈ fh_expected rtol = 1e-12
        @test Array(parent(Y.c.ρq_tot))[1] >= -100 * eps(FT)
        w_tot_after =
            _col_sum(Y.c.ρq_tot, ᶜJ) + vec(Array(parent(Y.sfc.water)))[1] * A_sfc
        e_tot_after =
            _col_sum(Y.c.ρe_tot, ᶜJ) + hcap * vec(Array(parent(Y.sfc.T)))[1] * A_sfc
        @test w_tot_after ≈ w_tot_before rtol = 1e-13
        @test e_tot_after ≈ e_tot_before rtol = 1e-13

        # 2) VerticalDiffusion + standalone prescribed HeatFluxes uses LH_v0
        mo_presc = CA.SurfaceConditions.MoninObukhov(;
            z0m = FT(1e-3),
            z0b = FT(1e-3),
            fluxes = CA.SurfaceConditions.HeatFluxes(; shf = FT(10), lhf = FT(-5e5)),
            ustar = FT(0.3),
        )
        sfc_presc = CA.AtmosSurface(;
            flux_scheme = mo_presc,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT(295))),
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 8,
            z_max = FT(2000),
            vertical_diffusion = vd,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_presc,
            disable_surface_flux_tendency = false,
        )
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.005)
        qt_host = Array(parent(Y.c.ρq_tot))
        qt_host[1] = Array(parent(Y.c.ρ))[1] * FT(1e-5)
        copyto!(parent(Y.c.ρq_tot), qt_host)
        @. Y.c.ρq_lcl = FT(0)
        @. Y.c.ρq_icl = FT(0)
        @. Y.c.ρq_rai = FT(0)
        @. Y.c.ρq_sno = FT(0)
        CA.set_precomputed_quantities!(Y, p, FT(0))
        fq_p_old = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_q_tot.components.data.:1)),
        )[1]
        fh_p_old = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1)),
        )[1]
        CA.step_vertical_diffusion_and_surface!(Y, p, FT(0), Δt_s)
        fq_p_new = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_q_tot.components.data.:1)),
        )[1]
        fh_p_new = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1)),
        )[1]
        @test fq_p_new > fq_p_old
        @test fh_p_new ≈ fh_p_old + (fq_p_new - fq_p_old) * TD.Parameters.LH_v0(tps) rtol =
            1e-12
        @test Array(parent(Y.c.ρq_tot))[1] >= -100 * eps(FT)

        # 3) PrognosticEDMFX + standalone bulk MoninObukhov + SlabOcean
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
            z_elem = 8,
            z_max = FT(2000),
            turbconv_model = tc,
            edmfx_model = edmfx,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            surface_setup = sfc_bulk,
            disable_surface_flux_tendency = false,
            dt = FT(60),
        )
        ᶜJ_ed = Fields.local_geometry_field(Y.c).J
        ᶠlg_ed = Fields.local_geometry_field(Y.f)
        J_1_ed = Array(parent(ᶜJ_ed))[1]
        sfc_factor_ed = vec(Array(parent(@. CA.surface_c3_flux_factor(ᶠlg_ed))))[1]
        A_sfc_ed = vec(Array(parent(@. _surface_area(ᶠlg_ed))))[1]
        Φ_sfc_ed = CA.geopotential(
            TD.Parameters.grav(tps),
            vec(Array(parent(Fields.coordinate_field(Y.f).z)))[1],
        )

        @. Y.c.ρq_tot = Y.c.ρ * FT(0.008)
        qt_ed = Array(parent(Y.c.ρq_tot))
        qt_ed[1] = Array(parent(Y.c.ρ))[1] * FT(1e-5)
        copyto!(parent(Y.c.ρq_tot), qt_ed)
        @. Y.c.ρq_lcl = FT(0)
        @. Y.c.ρq_icl = FT(0)
        @. Y.c.ρq_rai = FT(0)
        @. Y.c.ρq_sno = FT(0)
        @. Y.c.sgsʲs.:(1).ρa = FT(0.02) * Y.c.ρ
        @. Y.c.sgsʲs.:(1).q_tot = Y.c.ρq_tot / Y.c.ρ
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(fq_old)
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(fh_old)
        T_sfc_ed = vec(Array(parent(p.precomputed.sfc_conditions.T_sfc)))[1]
        ρqt_1_ed = Array(parent(Y.c.ρq_tot))[1]

        w_ed_before =
            _col_sum(Y.c.ρq_tot, ᶜJ_ed) + vec(Array(parent(Y.sfc.water)))[1] * A_sfc_ed
        e_ed_before =
            _col_sum(Y.c.ρe_tot, ᶜJ_ed) +
            hcap * vec(Array(parent(Y.sfc.T)))[1] * A_sfc_ed

        CA.step_edmf_and_env_turbulence!(Y, p, FT(0), Δt_s)
        CA._step_slab_ocean_turbulent!(Y, p, Δt_s)

        fq_ed_new = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_q_tot.components.data.:1)),
        )[1]
        fh_ed_new = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1)),
        )[1]
        @test fq_ed_new > fq_old
        @test fq_ed_new ≈ -(J_1_ed * ρqt_1_ed) / (Δt_s * sfc_factor_ed) rtol = 1e-12
        fh_ed_expected =
            fh_old +
            (fq_ed_new - fq_old) * (TD.enthalpy_vapor(tps, T_sfc_ed) + Φ_sfc_ed)
        @test fh_ed_new ≈ fh_ed_expected rtol = 1e-12
        @test Array(parent(Y.c.ρq_tot))[1] >= -100 * eps(FT)
        w_ed_after =
            _col_sum(Y.c.ρq_tot, ᶜJ_ed) + vec(Array(parent(Y.sfc.water)))[1] * A_sfc_ed
        e_ed_after =
            _col_sum(Y.c.ρe_tot, ᶜJ_ed) +
            hcap * vec(Array(parent(Y.sfc.T)))[1] * A_sfc_ed
        @test w_ed_after ≈ w_ed_before rtol = 1e-12
        @test e_ed_after ≈ e_ed_before rtol = 1e-12

        # Multi-substep EDMFX: every substep caps the flux of the start of the
        # step by the water of its own bottom cell. Mixing from above refills
        # the bottom cell between the substeps, so the second substep passes
        # more water to the surface than the cap of the first, and the step
        # mean of the flux lies between the start-of-step flux and that cap.
        _sfc_flux_q(p) = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_q_tot.components.data.:1)),
        )[1]
        _sfc_flux_h(p) = vec(
            Array(parent(p.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1)),
        )[1]
        qt_ed = Array(parent(Y.c.ρq_tot))
        qt_ed[1] = Array(parent(Y.c.ρ))[1] * FT(1e-5)
        copyto!(parent(Y.c.ρq_tot), qt_ed)
        @. Y.c.sgsʲs.:(1).q_tot = Y.c.ρq_tot / Y.c.ρ
        @. Y.c.ρtke = FT(0.5) * Y.c.ρ
        CA.set_precomputed_quantities!(Y, p, FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(fq_old)
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(fh_old)
        fq_cap_first =
            -(J_1_ed * Array(parent(Y.c.ρq_tot))[1]) / (Δt_s * sfc_factor_ed)
        @test fq_old < fq_cap_first
        w_sub_before =
            _col_sum(Y.c.ρq_tot, ᶜJ_ed) + vec(Array(parent(Y.sfc.water)))[1] * A_sfc_ed
        CA.step_column_physics!(Y, p, FT(0), FT(2) * Δt_s)
        @test all(isfinite, Array(parent(Y.c.ρq_tot)))
        @test fq_old <= _sfc_flux_q(p) < fq_cap_first
        w_sub_after =
            _col_sum(Y.c.ρq_tot, ᶜJ_ed) + vec(Array(parent(Y.sfc.water)))[1] * A_sfc_ed
        @test w_sub_after ≈ w_sub_before rtol = 1e-12

        # The start-of-step fluxes survive a substep that overwrites them.
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(fq_old)
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(fh_old)
        CA.save_surface_scalar_flux_demand!(p, 2)
        @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(FT(0))
        @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(FT(0))
        CA.restore_surface_scalar_flux_demand!(p)
        @test _sfc_flux_q(p) == fq_old
        @test _sfc_flux_h(p) == fh_old
        if _is_cpu(Y.c)
            @test _alloc_check(CA.accumulate_substep_mean_surface_fluxes!, p, 1, 2) == 0
            @test _alloc_check(CA.accumulate_substep_mean_surface_fluxes!, p, 2, 2) == 0
            @test _alloc_check(
                CA.accumulate_substep_mean_precip_fluxes!, p, FT(0.5), true, false,
            ) == 0
            @test _alloc_check(
                CA.accumulate_substep_mean_precip_fluxes!, p, FT(0.5), false, true,
            ) == 0
            @test _alloc_check(CA.save_surface_scalar_flux_demand!, p, 2) == 0
            @test _alloc_check(CA.restore_surface_scalar_flux_demand!, p) == 0
        end

        # 4) Coupled (`flux_scheme = nothing`): surface fluxes stay strictly unmodified
        sfc_coupled = CA.AtmosSurface(;
            flux_scheme = nothing,
            temperature = CA.SurfaceConditions.AnalyticTemperature(Returns(FT(300))),
        )
        for (kw, step_fn) in (
            ((; vertical_diffusion = vd), CA.step_vertical_diffusion_and_surface!),
            (
                (; turbconv_model = tc, edmfx_model = edmfx),
                CA.step_edmf_and_env_turbulence!,
            ),
        )
            (; Y, p) = _build_sim(
                FT;
                z_elem = 8,
                z_max = FT(2000),
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                surface_setup = sfc_coupled,
                disable_surface_flux_tendency = false,
                kw...,
            )
            @. Y.c.ρq_tot = Y.c.ρ * FT(1e-5)
            @. Y.c.ρq_lcl = FT(0)
            @. Y.c.ρq_icl = FT(0)
            @. Y.c.ρq_rai = FT(0)
            @. Y.c.ρq_sno = FT(0)
            CA.set_precomputed_quantities!(Y, p, FT(0))
            @. p.precomputed.sfc_conditions.ρ_flux_q_tot = CA.C3(fq_old)
            @. p.precomputed.sfc_conditions.ρ_flux_h_tot = CA.C3(fh_old)
            step_fn(Y, p, FT(0), Δt_s)
            @test vec(
                Array(
                    parent(
                        p.precomputed.sfc_conditions.ρ_flux_q_tot.components.data.:1,
                    ),
                ),
            )[1] == fq_old
            @test vec(
                Array(
                    parent(
                        p.precomputed.sfc_conditions.ρ_flux_h_tot.components.data.:1,
                    ),
                ),
            )[1] == fh_old
        end
    end

    @testset "DryModel column physics and multi-substep flux averaging (P0-2)" begin
        FT = Float64
        edmfx = CA.EDMFXModel(;
            sgs_diffusive_flux = true,
            scale_blending_method = CA.SmoothMinimumBlending(),
        )
        (; Y, p) = _build_sim(
            FT;
            z_elem = 10,
            z_max = FT(3000),
            microphysics_model = CA.DryModel(),
            turbconv_model = CA.EDOnlyEDMFX(),
            edmfx_model = edmfx,
            dt = FT(150),
        )
        CA.set_precomputed_quantities!(Y, p, FT(0))
        CA.step_column_physics!(Y, p, FT(0), FT(150))
        CA.accumulate_substep_mean_surface_fluxes!(p, 1, 2)
        CA.accumulate_substep_mean_surface_fluxes!(p, 2, 2)
        CA.accumulate_substep_mean_precip_fluxes!(p, FT(0.5), true, false)
        CA.accumulate_substep_mean_precip_fluxes!(p, FT(0.5), false, true)
        @test all(isfinite, Array(parent(Y.c.ρ)))
        @test all(isfinite, Array(parent(Y.c.ρe_tot)))
        @test !hasproperty(p.precomputed, :col_integrated_precip_energy_tendency)
    end

    @testset "Float32 increment-form diffusion accuracy and bitwise zero-flux momentum" begin
        FT32 = Float32
        edmfx_diff = CA.EDMFXModel(;
            sgs_diffusive_flux = true,
            scale_blending_method = CA.SmoothMinimumBlending(),
        )
        (; Y, p) = _build_sim(
            FT32;
            z_elem = 20,
            z_max = FT32(600),
            microphysics_model = CA.EquilibriumMicrophysics0M(),
            turbconv_model = CA.EDOnlyEDMFX(),
            edmfx_model = edmfx_diff,
            disable_surface_flux_tendency = true,
        )
        @. Y.c.uₕ = CA.C12(FT32(5), FT32(-3))
        CA.set_precomputed_quantities!(Y, p, FT32(0))
        fill!(parent(p.precomputed.ᶠK_h), FT32(300))
        fill!(parent(p.precomputed.ᶠK_u), FT32(0))
        uₕ_0 = copy(Array(parent(Y.c.uₕ)))
        Y64_sim = _build_sim(
            Float64;
            z_elem = 20,
            z_max = 600.0,
            microphysics_model = CA.EquilibriumMicrophysics0M(),
            turbconv_model = CA.EDOnlyEDMFX(),
            edmfx_model = edmfx_diff,
            disable_surface_flux_tendency = true,
        )
        @. Y64_sim.Y.c.uₕ = CA.C12(5.0, -3.0)
        CA.set_precomputed_quantities!(Y64_sim.Y, Y64_sim.p, 0.0)
        fill!(parent(Y64_sim.p.precomputed.ᶠK_h), 300.0)
        fill!(parent(Y64_sim.p.precomputed.ᶠK_u), 0.0)

        Δt_stiff = 180.0
        CA.step_vertical_diffusion_and_surface!(Y, p, FT32(0), FT32(Δt_stiff))
        CA.step_vertical_diffusion_and_surface!(
            Y64_sim.Y,
            Y64_sim.p,
            0.0,
            Δt_stiff,
        )
        # Zero diffusivity and zero surface stress leaves uₕ bitwise unchanged.
        @test Array(parent(Y.c.uₕ)) == uₕ_0

        CA.set_precomputed_quantities!(Y, p, FT32(0))
        CA.set_precomputed_quantities!(Y64_sim.Y, Y64_sim.p, 0.0)
        T32 = Array(parent(p.precomputed.ᶜT))
        T64 = Array(parent(Y64_sim.p.precomputed.ᶜT))
        @test maximum(abs, Float64.(T32) .- T64) < 5e-3
    end
end  # @testset "Column Physics Step: Water Repair and Surface Caps"

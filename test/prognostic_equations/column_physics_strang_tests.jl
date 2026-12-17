using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: Fields, Geometry, Spaces
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.MicrophysicsNonEq as CMNe
import CloudMicrophysics.Parameters as CMP
import StaticArrays as SA
import Thermodynamics as TD

function strang_test_sim(
    ::Type{FT};
    splitting::String = "strang",
    dt_phys = "90secs",
    dt_micro = "180secs",
) where {FT}
    cfg = Dict(
        "FLOAT_TYPE" => string(FT),
        "config" => "column",
        "initial_condition" => "TRMM_LBA",
        "z_elem" => 16,
        "z_max" => 16000.0,
        "z_stretch" => false,
        "netcdf_interpolation_num_points" => [2, 2, 16],
        "t_end" => "360secs",
        "dt" => "360secs",
        "dt_physics_substep" => dt_phys,
        "dt_microphysics_substep" => dt_micro,
        "column_physics_splitting" => splitting,
        "microphysics_model" => "1M",
        "cloud_model" => "quadrature",
        "sgs_distribution" => "gaussian",
        "turbconv" => "prognostic_edmfx",
        "updraft_number" => 1,
        "edmfx_entr_model" => "Generalized",
        "edmfx_detr_model" => "Generalized",
        "edmfx_nh_pressure" => true,
        "edmfx_vertical_diffusion" => true,
        "edmfx_filter" => true,
        "edmfx_sgs_mass_flux" => true,
        "edmfx_sgs_diffusive_flux" => true,
        "edmfx_updraft_picard_rounds" => 2,
        "snow_deposition_sublimation" => "DepositionAndSublimation",
        "cloud_ice_formation" => "TemperatureDependentIceNumber",
        "rain_autoconversion" => "Kessler1M",
        "rain_terminal_velocity" => "Chen2022",
        "snow_terminal_velocity" => "Chen2022",
        "cloud_ice_terminal_velocity" => "Chen2022",
        "column_water_repair" => true,
        "output_default_diagnostics" => false,
        "output_dir" => mktempdir(),
        "diagnostics" => [],
        "disable_surface_flux_tendency" => true,
        "surface_setup" => "DefaultExchangeCoefficients",
    )
    sim = CA.get_simulation(CA.AtmosConfig(cfg; job_id = "strang_conv_test"))
    return sim
end

# Exercise the coupled column solver with unit cell masses and time step.
# With unit inflow from below, q[k] + (q[k] - q[k-1]) + max(q[k] - 1, 0)
# equals the entry value in threshold units. Rows 1–3 drop out on successive
# solves. Row 4 is isolated and crosses upward through condensation.
function test_cloud_active_set!(Y, p)
    FT = eltype(Y.c.ρ)
    z, o = zero(FT), one(FT)
    q_thr = FT(1 / 1024)
    ᶜJ = one.(Y.c.ρ)
    ᶜzero = zero.(ᶜJ)
    ᶠzero = zero.(p.precomputed.ᶠK_h)
    ᶠF1 = copy(ᶠzero)
    parent(ᶠF1)[2:3] .= o
    ᶜρχ = copy(ᶜzero)
    parent(ᶜρχ)[1:4] .= q_thr .* FT[0, 1.75, 1.109375, 0.5]
    ᶜχ1 = copy(ᶜzero)
    ᶜconv = p.scratch.ᶜedmf_conv_buf
    ᶜflip = p.scratch.ᶜedmf_conv_flip
    ᶜuvw = p.scratch.ᶜtemp_UVW
    ᶜuvwx = p.scratch.ᶜtemp_UVWxUVW
    parent(ᶜconv) .= z
    parent(ᶜuvwx) .= z
    ᶜflip .= true
    ᶜconv.r_acnv .= o
    ᶜconv.q_thr .= q_thr
    ᶜconv.r_tot .= o
    ᶜconv.q_eq_eff .= q_thr
    parent(ᶜconv.k_c)[4] = o
    parent(ᶜconv.q_eq_c)[4] = 2 * q_thr
    parent(ᶜconv.r_tot)[4] = FT(3)
    parent(ᶜconv.q_eq_eff)[4] = 4 * q_thr / 3
    ᶜuvw.components.data.:1 .= ᶜconv.r_tot
    ᶜuvw.components.data.:2 .= ᶜconv.q_eq_eff
    ᶜuvw.components.data.:3 .= ᶜρχ
    geom = (; ᶜJ, ᶠlg = Fields.local_geometry_field(Y.f))
    scratch = (; ρa1_in = ᶜJ, ρa0_in = ᶜJ, ε_tot = ᶜzero, V1 = ᶠzero, F1_full = ᶠF1)
    ctrl = (;
        ᶜconv, ᶜflip, ᶜJ_1 = Fields.level(ᶜJ, 1), sfc_mf_src = Fields.level(ᶜzero, 1),
    )
    kernel = CA._EDMFCloudPass2UpdraftKernel{true, CA._FirstOrderUpwind, FT}(z, o, false)
    CA._launch_column_kernel!(
        kernel, Spaces.get_mask(axes(Y.c)), ᶜχ1, ᶜρχ, ᶜJ, ᶜJ, geom, ᶠzero,
        scratch, ᶜuvw, ᶜuvwx, ctrl,
    )
    @test parent(ᶜχ1)[1:4] ≈ q_thr .* FT[0, 0.875, 0.9921875, 1.125]
    @test all(iszero, parent(ᶜχ1)[5:end])
    @test parent(ᶜflip) == (parent(ᶜχ1) .< q_thr)
    Δρχ = parent(ᶜuvwx.components.data.:6)
    @test Δρχ[4] ≈ FT(0.625) * q_thr
    @test all(iszero, Δρχ[1:3]) && all(iszero, Δρχ[5:end])
end

@testset "Strang column splitting and coupled 1M updraft conversion" begin
    @testset "Sweep parameters without cloud formation and conversion" begin
        for FT in (Float32, Float64)
            params = CA.ClimaAtmosParameters(FT)
            cmp = CAP.microphysics_1m_params(params)
            stripped = CA.without_cloud_formation_and_conversion(cmp)
            for name in (
                :cloud_liquid_formation,
                :cloud_ice_formation,
                :rain_autoconversion,
                :snow_autoconversion,
                :cloud_liquid_rain_accretion,
                :cloud_ice_snow_accretion,
                :cloud_liquid_freezing,
                :snow_deposition_sublimation,
                :rain_condensation_evaporation,
            )
                @test isnothing(getfield(stripped.processes, name))
                @test isnothing(getfield(stripped.process_params, name))
            end
            for name in (
                :cloud_liquid_snow_accretion,
                :cloud_ice_rain_accretion,
                :cloud_ice_melt,
                :rain_snow_accretion,
                :snow_melt,
            )
                @test !isnothing(getfield(stripped.processes, name))
                @test getfield(stripped.process_params, name) ===
                      getfield(cmp.process_params, name)
            end
            atmos = (;
                turbconv_model = CA.PrognosticEDMFX{1, true}(FT(0.05)),
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                numerics = CA.AtmosNumerics(),
            )
            @test CA.couples_updraft_conversion(atmos, params)
            centered =
                merge(atmos, (; numerics = CA.AtmosNumerics(; edmfx_upwinding = :none)))
            @test !CA.couples_updraft_conversion(centered, params)
            overrides = Dict(
                "microphysics_max_latent_heating_rate" =>
                    Dict("value" => 0.01, "type" => "float"),
            )
            capped = CA.ClimaAtmosParameters(
                CA.CP.create_toml_dict(FT; override_file = overrides);
                microphysics_model = atmos.microphysics_model,
            )
            @test !CA.couples_updraft_conversion(atmos, capped)
            @test stripped.terminal_velocity == cmp.terminal_velocity
        end
    end

    @testset "Cloud active set and precipitation handoff ($FT)" for FT in (Float32, Float64)
        z = zero(FT)
        tol = FT == Float64 ? FT(1e-12) : FT(1e-5)
        Δt = FT(90)
        Γ = FT(2.4)
        # Active set: when accretion brings `q` below `q_thr`,
        # `recompute_active_set` removes the autoconversion, and `q` stays
        # below `q_thr`.
        q0_act = FT(3.6e-4)
        q_thr_act = FT(3.2e-4)
        r_acnv_act = FT(1 / 210)
        r_accr_act = FT(0.02)
        r_tot = r_acnv_act + r_accr_act
        q_eq_eff = r_acnv_act * q_thr_act / r_tot
        q_pre =
            (q0_act + Δt * r_tot * q_eq_eff) /
            (one(FT) + Δt * r_tot)
        @test q_pre < q_thr_act
        v_act = merge(
            CA.UpdraftConversionCoefficients{FT}(
                ntuple(_ -> z, fieldcount(CA.UpdraftConversionCoefficients{FT})),
            ),
            (;
                r_tot,
                q_eq_eff,
                r_acnv = r_acnv_act,
                q_thr = q_thr_act,
                r_precip_same = r_accr_act,
                q_0 = q0_act,
                Γ_cm = Γ,
            ),
        )
        @test v_act isa CA.UpdraftConversionCoefficients{FT}
        upd_act = CA.recompute_active_set(v_act, true, z, Δt, true)
        q_post_act = (q0_act + Δt * upd_act[1] * upd_act[2]) /
                     (one(FT) + Δt * upd_act[1])
        @test q_post_act <= q_pre + tol
        @test q_post_act < q_thr_act

        # Precipitation handoff conserves grid-mean water when `ρq < ρa * q`
        # or `ρq < 0`. Preserve deficits for conservative downward repair.
        ρa = FT(0.1)
        ho_def = @inferred CA.updraft_precipitation_handoff_cell(
            SA.SVector(FT(1e-3), FT(5e-4)),
            SA.SVector(FT(2e-5), FT(1e-5)),
            FT(0.01),
            FT(2e-4),
            FT(1e-4),
            ρa,
            -FT(8e-4),
            -FT(4e-4),
        )
        @test all(isfinite, ho_def)
        @test ho_def[3] >= z && ho_def[4] >= z
        @test (ho_def[3] + ho_def[4]) - ρa * ho_def[5] ≈ FT(3e-5) rtol = tol

        ho_neg = CA.updraft_precipitation_handoff_cell(
            SA.SVector(FT(1e-4), FT(1e-4)),
            SA.SVector(-FT(1e-7), FT(5e-5)),
            FT(0.01),
            z,
            z,
            ρa,
            z,
            z,
        )
        @test all(isfinite, ho_neg)
        @test (ho_neg[3] + ho_neg[4]) ≈ FT(5e-5) - FT(1e-7) rtol = tol

        ho_nodraft = CA.updraft_precipitation_handoff_cell(
            SA.SVector(FT(1e-4), FT(1e-4)),
            SA.SVector(FT(1e-5), FT(1e-5)),
            FT(0.01),
            z,
            z,
            z,
            -FT(1e-4),
            FT(1e-4),
        )
        @test ho_nodraft == SA.SVector(FT(1e-4), FT(1e-4), FT(1e-5), FT(1e-5), z)

        # Clamped freezing inflow keeps `qi_pre + Δq_in <= qte - ql`.
        @test CA.clamped_freezing_inflow(
            FT(1e-3), FT(4e-4), FT(4e-4), FT(1e-4), FT(5e-4),
        ) ≈ FT(1e-4) rtol = tol
        @test CA.clamped_freezing_inflow(
            FT(1e-3), FT(4e-4), FT(4e-4), FT(1e-4), FT(5e-5),
        ) ≈ FT(5e-5) rtol = tol
    end

    @testset "Conversion cell: vanishing snow, updraft velocity, enthalpy" begin
        FT = Float64
        params = CA.ClimaAtmosParameters(FT)
        cmp = CAP.microphysics_1m_params(params)
        tps = CAP.thermodynamics_params(params)
        z = zero(FT)
        Δt = FT(90)
        T_min = FT(150)
        p_k = FT(35000)
        Φ_k = FT(8000 * 9.81)

        # (1) Subsaturated ice cell as `q_sno → 0`, with and without frozen
        # cloud liquid.
        q_tot_ice = FT(1.5e-3)
        ql_k = FT(2e-4)
        qi_k = FT(3e-4)
        T_cold = FT(250)
        e_int_cold = TD.internal_energy(tps, T_cold, q_tot_ice, ql_k, qi_k)
        mse_cold =
            e_int_cold +
            TD.gas_constant_air(tps, q_tot_ice, ql_k, qi_k) * T_cold +
            Φ_k
        for qs_k in (0.0, 1e-12, 1e-6, 1e-3), dq_li_in in (0.0, 1e-4)
            v = @inferred CA.updraft_1m_cloud_conversion_cell(
                Val(false), cmp, tps, T_min, FT(0.1), mse_cold, q_tot_ice,
                ql_k, qi_k, z, qs_k, FT(2.0), z, dq_li_in, Φ_k, p_k, Δt,
            )
            qi_pre = clamp(qi_k, z, max(z, q_tot_ice - ql_k))
            q_sol = (qi_pre + Δt * v.r_tot * v.q_eq_eff) / (1.0 + Δt * v.r_tot)
            real = CA.realize_ice_conversion_cell(
                v, false, q_sol, ql_k, q_tot_ice, z, Δt,
            )
            @test qs_k + real >= -1e-16
            qs_k == 0.0 && @test v.c_p == 0.0
        end

        # (2) Warm rain cell: the updraft velocity changes the `Kessler1M`
        # autoconversion rate or threshold.
        p_warm = FT(85000)
        Φ_warm = FT(1500 * 9.81)
        qt_w = FT(0.018)
        ql_w = FT(6e-4)
        T_w = FT(290)
        mse_w =
            TD.internal_energy(tps, T_w, qt_w, ql_w, z) +
            TD.gas_constant_air(tps, qt_w, ql_w, z) * T_w + Φ_warm
        v_w0 = CA.updraft_1m_cloud_conversion_cell(
            Val(true), cmp, tps, T_min, FT(0.1), mse_w, qt_w,
            ql_w, z, FT(1e-4), z, FT(0.0), z, z, Φ_warm, p_warm, Δt,
        )
        v_w2 = CA.updraft_1m_cloud_conversion_cell(
            Val(true), cmp, tps, T_min, FT(0.1), mse_w, qt_w,
            ql_w, z, FT(1e-4), z, FT(2.0), z, z, Φ_warm, p_warm, Δt,
        )
        @test v_w2.r_acnv != v_w0.r_acnv || v_w2.q_thr != v_w0.q_thr
        q_w = (v_w2.q_0 + Δt * v_w2.r_tot * v_w2.q_eq_eff) / (1.0 + Δt * v_w2.r_tot)
        real_w = CA.realize_liquid_conversion_cell(
            v_w2, false, q_w, Δt,
        )
        # Under supersaturation, rain does not evaporate, so `Δq_r1 >= 0`.
        @test real_w[1] >= 0.0
        # Above freezing, the snow deposition coefficient is zero.
        v_sub = CA.updraft_1m_cloud_conversion_cell(
            Val(false), cmp, tps, T_min, FT(0.1), mse_w, FT(0.005),
            z, FT(1e-4), z, FT(1e-3), FT(1.0), z, z, Φ_warm, p_warm, Δt,
        )
        @test v_sub.c_p_dep == 0.0

        # At fixed moist static energy, freezing and deposition raise the
        # temperature, and melting lowers it.
        h_ref = mse_cold - Φ_k
        T_base = TD.air_temperature(tps, TD.ph(), h_ref, q_tot_ice, ql_k, qi_k)
        dq = 1e-4
        cp_m = TD.cp_m(tps, q_tot_ice, ql_k, qi_k)
        T_frz = TD.air_temperature(tps, TD.ph(), h_ref, q_tot_ice, ql_k - dq, qi_k + dq)
        T_dep = TD.air_temperature(tps, TD.ph(), h_ref, q_tot_ice, ql_k, qi_k + dq)
        T_mlt = TD.air_temperature(tps, TD.ph(), h_ref, q_tot_ice, ql_k + dq, qi_k - dq)
        Lf0 = TD.latent_heat_fusion(tps, T_base)
        Ls0 = TD.latent_heat_sublim(tps, T_base)
        @test (T_frz - T_base) ≈ (Lf0 * dq / cp_m) rtol = 0.02
        @test (T_dep - T_base) ≈ (Ls0 * dq / cp_m) rtol = 0.05
        @test (T_mlt - T_base) ≈ (-Lf0 * dq / cp_m) rtol = 0.02

        # (3) For small `Δt`, the rain increment matches the `CM1`
        # autoconversion and accretion rates above the threshold.
        Δt_sm = 1e-3
        ql_p = 8e-4
        qr_p = 2e-4
        T_p = 285.0
        p_p = 85000.0
        Φ_p = 1500 * 9.81
        w_p = 2.0
        # Supersaturated by 2%, so that rain does not evaporate (`Δq_vr == 0`).
        qv_p =
            1.02 * TD.q_vap_saturation(
                tps,
                T_p,
                TD.air_density(tps, T_p, p_p, 0.012, ql_p, z),
                TD.Liquid(),
            )
        qt_p = qv_p + ql_p
        mse_p =
            TD.internal_energy(tps, T_p, qt_p + qr_p, ql_p + qr_p, z) +
            TD.gas_constant_air(tps, qt_p + qr_p, ql_p + qr_p, z) * T_p + Φ_p
        ρ_p = TD.air_density(tps, T_p, p_p, qt_p + qr_p, ql_p + qr_p, z)
        micro_p = (; q_tot = qt_p + qr_p, q_lcl = ql_p, q_icl = z, q_rai = qr_p, q_sno = z)
        thermo_p = (; ρ = ρ_p, T = T_p, w = w_p)
        sd_p = CM1.size_distr_parameters(cmp, micro_p, thermo_p)
        rate_acnv_cm = CM1.conv_q_lcl_to_q_rai(
            cmp.processes.rain_autoconversion,
            cmp,
            tps,
            micro_p,
            thermo_p,
        )
        rate_lr_cm = CM1.accretion(
            cmp.processes.cloud_liquid_rain_accretion,
            cmp,
            tps,
            micro_p,
            thermo_p,
            sd_p,
        )
        v_sm = CA.updraft_1m_cloud_conversion_cell(
            Val(true), cmp, tps, T_min, 0.05 * ρ_p, mse_p, qt_p,
            ql_p, z, qr_p, z, w_p, z, z, Φ_p, p_p, Δt_sm,
        )
        q_sm = (v_sm.q_0 + Δt_sm * v_sm.r_tot * v_sm.q_eq_eff) / (1.0 + Δt_sm * v_sm.r_tot)
        real_sm = CA.realize_liquid_conversion_cell(
            v_sm, false, q_sm, Δt_sm,
        )
        @test real_sm[1] / Δt_sm ≈ rate_acnv_cm + rate_lr_cm rtol = 0.02
    end

    @testset "Microphysics call positions, durations, and weights" begin
        # Each pair gives the number of completed turbulence substeps and
        # the duration of the microphysics call at that boundary [s].
        for FT in (Float32, Float64),
            (strang, stride, expected) in (
                (true, 2, [(0, 90), (2, 135), (3, 45)]),
                (false, 2, [(2, 180), (3, 90)]),
                (true, 3, [(0, 135), (3, 135)]),
                (false, 3, [(3, 270)]),
            )

            Δt = FT(270)
            elapsed = zero(FT)
            calls = Tuple{Int, FT}[]
            for m in 0:3
                call = CA.column_microphysics_call(strang, m, 3, stride, Δt, elapsed)
                isnothing(call) && continue
                duration, weight = call
                @test duration isa FT
                @test weight === duration / Δt
                push!(calls, (m, duration))
                elapsed += duration
            end
            @test calls == expected
            @test elapsed == Δt
        end
    end

    @testset "Column conservation and allocations (Strang, coupled conversion)" begin
        # Column water and energy conservation for several `(n_sub, stride)`.
        for (dt_p, dt_m) in (
            ("90secs", "180secs"),  # (4, 2)
            ("90secs", "90secs"),   # (4, 1)
            ("90secs", "360secs"),  # (4, 4)
            ("360secs", "360secs"), # (1, 1)
            ("72secs", "144secs"),  # (5, 2)
            ("120secs", "240secs"), # (3, 2)
        )
            sim = strang_test_sim(
                Float64;
                splitting = "strang",
                dt_phys = dt_p,
                dt_micro = dt_m,
            )
            Y = sim.integrator.u
            p = sim.integrator.p
            # A cloudy updraft with liquid, ice, rain, and snow, so that warm
            # and cold processes are active.
            parent(Y.c.sgsʲs.:(1).ρa) .= parent(Y.c.ρ) .* 0.08
            parent(Y.c.sgsʲs.:(1).q_tot) .= parent(Y.c.ρq_tot ./ Y.c.ρ) .+ 1e-3
            parent(Y.c.sgsʲs.:(1).q_lcl)[3:7] .= 8e-4
            parent(Y.c.sgsʲs.:(1).q_icl)[8:13] .= 4e-4
            parent(Y.c.sgsʲs.:(1).q_rai)[2:6] .= 2e-4
            parent(Y.c.sgsʲs.:(1).q_sno)[6:12] .= 5e-4
            parent(Y.c.ρq_lcl)[3:7] .= parent(Y.c.ρ)[3:7] .* 1e-4
            parent(Y.c.ρq_icl)[8:13] .= parent(Y.c.ρ)[8:13] .* 1e-4
            parent(Y.c.ρq_rai)[2:6] .= parent(Y.c.ρ)[2:6] .* 5e-5
            parent(Y.c.ρq_sno)[6:12] .= parent(Y.c.ρ)[6:12] .* 5e-5
            parent(Y.f.sgsʲs.:(1).u₃)[2:14] .= 2.0
            CA.set_precomputed_quantities!(Y, p, 0.0)

            Δt = 360.0
            ρd0 = sum(Y.c.ρ .- Y.c.ρq_tot)
            qt0 = sum(Y.c.ρq_tot)
            etot0 = sum(Y.c.ρe_tot)
            CA.step_column_physics!(Y, p, Δt, Δt)

            # Dry air is conserved, and the changes of water and total energy
            # balance the surface precipitation. `surface_*_flux` lives on
            # `Fields.level(Y.f, half)`, whose metric weight `WJ` is `Δz_1 / 2`,
            # so the sums are divided by `sum(one.(...))`.
            sfc_w = sum(one.(p.precomputed.surface_rain_flux))
            rain_out = Δt * sum(p.precomputed.surface_rain_flux) / sfc_w
            snow_out = Δt * sum(p.precomputed.surface_snow_flux) / sfc_w
            energy_out =
                Δt * sum(p.precomputed.col_integrated_precip_energy_tendency) / sfc_w
            @test all(isfinite, parent(Y.c.ρ))
            @test all(isfinite, parent(Y.c.sgsʲs.:(1).q_lcl))
            @test all(isfinite, parent(Y.c.sgsʲs.:(1).q_icl))
            @test all(>=(0.0), parent(Y.c.sgsʲs.:(1).q_lcl))
            @test all(>=(0.0), parent(Y.c.sgsʲs.:(1).q_icl))
            @test all(>=(0.0), parent(Y.c.sgsʲs.:(1).q_rai))
            @test all(>=(0.0), parent(Y.c.sgsʲs.:(1).q_sno))
            @test abs(sum(Y.c.ρ .- Y.c.ρq_tot) - ρd0) / ρd0 < 1e-13
            @test abs((sum(Y.c.ρq_tot) - qt0) - (rain_out + snow_out)) /
                  max(qt0, 1.0) < 1e-13
            @test abs((sum(Y.c.ρe_tot) - etot0) - energy_out) /
                  max(abs(etot0), 1.0) < 1e-13
        end

        # Start with warm cloud above the autoconversion threshold and no
        # rain. A short step keeps the product in the updraft. Poison the
        # dedicated coefficients to distinguish EDMF from sweep-only rain.
        for FT in (Float32, Float64), spl in ("strang", "lie")
            sim_m = strang_test_sim(FT; splitting = spl)
            Y_m = sim_m.integrator.u
            p_m = sim_m.integrator.p
            up = Y_m.c.sgsʲs.:(1)
            parent(up.ρa) .= parent(Y_m.c.ρ) .* FT(0.08)
            parent(up.q_tot) .= parent(Y_m.c.ρq_tot ./ Y_m.c.ρ)
            parent(up.q_tot)[2:4] .+= FT(4e-3)
            parent(up.q_lcl)[2:4] .= FT(4e-3)
            parent(Y_m.c.ρq_lcl)[2:4] .= parent(Y_m.c.ρ)[2:4] .* FT(3.2e-4)
            parent(Y_m.f.sgsʲs.:(1).u₃)[2:5] .= FT(2)
            CA.set_precomputed_quantities!(Y_m, p_m, zero(FT))
            @test all(iszero, parent(up.q_rai))
            @test all(iszero, parent(Y_m.c.ρq_rai))
            rates = parent(p_m.scratch.ᶜedmf_conv_buf.r_tot)
            fill!(rates, FT(NaN))
            CA.step_column_physics!(Y_m, p_m, one(FT), one(FT))
            @test any(isfinite, rates)
            @test maximum(parent(up.q_rai)) > zero(FT)
            @test all(isfinite, parent(Y_m.c.ρ))
        end

        # `step_column_physics!` with Strang splitting and the coupled
        # conversion allocates nothing on the CPU in `Float32` or `Float64`,
        # and broadcasting over `ᶜedmf_conv_buf` skips `AutoBroadcaster`
        # unwrapping.
        @noinline strang_allocs!(Y_, p_, dt_) =
            @allocated CA.step_column_physics!(Y_, p_, dt_, dt_)
        for FT in (Float32, Float64)
            sim_a = strang_test_sim(FT; splitting = "strang")
            Y_a = sim_a.integrator.u
            p_a = sim_a.integrator.p
            ᶜconv = p_a.scratch.ᶜedmf_conv_buf
            ᶜflip = p_a.scratch.ᶜedmf_conv_flip
            ᶜx = Y_a.c.sgsʲs.:(1).q_lcl
            @test Base.broadcasted(
                CA.realize_liquid_conversion_cell, ᶜconv, ᶜflip, ᶜx, FT(20),
            ).f === CA.realize_liquid_conversion_cell
            @test Base.broadcasted(
                CA.realize_ice_conversion_cell, ᶜconv, ᶜflip, ᶜx, ᶜx, ᶜx, ᶜx, FT(20),
            ).f === CA.realize_ice_conversion_cell
            @test Base.broadcasted(
                CA.recompute_active_set, ᶜconv, ᶜflip, ᶜx, FT(20), false,
            ).f === CA.recompute_active_set
            parent(Y_a.c.sgsʲs.:(1).ρa) .= parent(Y_a.c.ρ) .* FT(0.08)
            parent(Y_a.c.sgsʲs.:(1).q_lcl)[3:7] .= FT(8e-4)
            parent(Y_a.c.sgsʲs.:(1).q_icl)[8:13] .= FT(4e-4)
            parent(Y_a.c.sgsʲs.:(1).q_sno)[6:12] .= FT(5e-4)
            parent(Y_a.f.sgsʲs.:(1).u₃)[2:14] .= FT(2)
            CA.set_precomputed_quantities!(Y_a, p_a, zero(FT))
            strang_allocs!(Y_a, p_a, FT(360))
            if ClimaComms.device(Y_a.c) isa ClimaComms.AbstractCPUDevice &&
               Base.JLOptions().check_bounds != 1
                allocs = strang_allocs!(Y_a, p_a, FT(360))
                @info "step_column_physics! ($FT, Strang, coupled): $allocs bytes"
                @test allocs == 0
            end
            @testset "Cloud autoconversion active set ($FT)" begin
                test_cloud_active_set!(Y_a, p_a)
            end
        end
    end

    @testset "Mixed-phase WBF coupling and warm-cell invariance" begin
        FT = Float64
        params = CA.ClimaAtmosParameters(FT)
        cmp = CAP.microphysics_1m_params(params)
        tps = CAP.thermodynamics_params(params)
        z = zero(FT)
        Δt = FT(90)
        T_min = FT(150)
        p_k = FT(35000)
        Φ_k = FT(8000 * 9.81)

        # Cold mixed-phase cell (`T < T_freeze`, `q_sno > 0`, supersaturated
        # over ice): the deposition on snow has a positive rate (`wbf_rate > 0`)
        # and lowers `δ_eff`.
        T_cold = FT(253.15)
        ρ_cold = TD.air_density(tps, T_cold, p_k, FT(2.5e-3), z, z)
        qs_l = TD.q_vap_saturation(tps, T_cold, ρ_cold, TD.Liquid())
        qs_i = TD.q_vap_saturation(tps, T_cold, ρ_cold, TD.Ice())
        qv_mid = qs_l + FT(2e-5)
        ql_k = FT(1.5e-4)
        qi_k = FT(1e-5)
        qs_k = FT(5e-4)
        qt_cold = qv_mid + ql_k + qi_k
        mse_cold =
            TD.internal_energy(tps, T_cold, qt_cold + qs_k, ql_k, qi_k + qs_k) +
            TD.gas_constant_air(tps, qt_cold + qs_k, ql_k, qi_k + qs_k) * T_cold +
            Φ_k
        v_wbf = @inferred CA.updraft_1m_cloud_conversion_cell(
            Val(true), cmp, tps, T_min,
            FT(0.02 * ρ_cold), mse_cold, qt_cold, ql_k, qi_k,
            z, qs_k, FT(4.0), z, z, Φ_k, p_k, Δt,
        )
        v_nosno = CA.updraft_1m_cloud_conversion_cell(
            Val(true), cmp, tps, T_min,
            FT(0.02 * ρ_cold), mse_cold, qt_cold, ql_k, qi_k,
            z, z, FT(4.0), z, z, Φ_k, p_k, Δt,
        )
        @test v_wbf.wbf_rate > z
        @test v_nosno.wbf_rate == z
        @test v_wbf.δ_eff < v_nosno.δ_eff
        # Compare the liquid response at fixed pressure with the cloud rate
        # evaluated using the fixed-density saturation derivative.
        χ_wbf = (ql_k + Δt * v_wbf.r_tot * v_wbf.q_eq_eff) / (one(FT) + Δt * v_wbf.r_tot)
        χ_nosno =
            (ql_k + Δt * v_nosno.r_tot * v_nosno.q_eq_eff) / (one(FT) + Δt * v_nosno.r_tot)
        @test 0 <= χ_wbf < χ_nosno
        τ_l = FT(
            CMNe.τ_vap_to_q_lcl(
                cmp.processes.cloud_liquid_formation, cmp, tps,
                (; q_tot = qt_cold + qs_k, q_lcl = ql_k, q_icl = qi_k,
                    q_rai = z, q_sno = qs_k),
                (; ρ = ρ_cold, T = T_cold, w = FT(4.0)),
            ),
        )
        r_other = v_wbf.r_precip_same + v_wbf.r_cloud_other
        r_s = v_wbf.r_acnv + r_other
        ρ_actual = TD.air_density(tps, T_cold, p_k, qt_cold + qs_k, ql_k, qi_k + qs_k)
        q_sl = TD.q_vap_saturation(tps, T_cold, ρ_actual, TD.Liquid())
        L = TD.latent_heat_vapor(tps, T_cold)
        cp = TD.cp_m(tps, qt_cold + qs_k, ql_k, qi_k + qs_k)
        R_v = TD.Parameters.R_v(tps)
        Γ_rate = CMNe.gamma_helper(L, cp, CMNe.dqcld_dT(q_sl, L, R_v, T_cold))
        Γ = one(FT) + L / cp * q_sl * L / (R_v * T_cold^2)
        @test v_wbf.Γ_cm ≈ Γ
        @test v_wbf.r_tot - v_wbf.k_c * (Δt * r_s) - r_s <= Γ / (Γ_rate * τ_l) + 1e-12
        # The active set keeps the sink of the deposition on snow.
        upd_wbf = CA.recompute_active_set(v_wbf, true, z, Δt, true)
        @test upd_wbf[1] >= v_wbf.k_c * (one(FT) + Δt * r_other)
        # Above freezing, the rate of the deposition on snow is zero.
        T_warm = FT(280.0)
        ρ_warm = TD.air_density(tps, T_warm, FT(85000), FT(1.2e-2), z, z)
        qt_warm = FT(1.25e-2)
        mse_warm =
            TD.internal_energy(tps, T_warm, qt_warm + qs_k, ql_k, qs_k) +
            TD.gas_constant_air(tps, qt_warm + qs_k, ql_k, qs_k) * T_warm +
            FT(1500 * 9.81)
        v_warm_sno = CA.updraft_1m_cloud_conversion_cell(
            Val(true), cmp, tps, T_min,
            FT(0.05 * ρ_warm), mse_warm, qt_warm, ql_k, z,
            z, qs_k, FT(2.0), z, z, FT(1500 * 9.81), FT(85000), Δt,
        )
        @test v_warm_sno.wbf_rate == z
        # The ice pass has no deposition on snow at the expense of cloud liquid.
        v_ice_wbf = @inferred CA.updraft_1m_cloud_conversion_cell(
            Val(false), cmp, tps, T_min,
            FT(0.02 * ρ_cold), mse_cold, qt_cold, ql_k, qi_k,
            z, qs_k, FT(4.0), z, z, Φ_k, p_k, Δt,
        )
        @test v_ice_wbf.c_p_dep >= z
        @test v_ice_wbf.wbf_rate == z
        # Float32 inference with supersaturated snow (no `c_p_bound` overflow).
        params32 = CA.ClimaAtmosParameters(Float32)
        cmp32 = CAP.microphysics_1m_params(params32)
        tps32 = CAP.thermodynamics_params(params32)
        v_ice32 = @inferred CA.updraft_1m_cloud_conversion_cell(
            Val(false), cmp32, tps32, Float32(T_min),
            Float32(0.02 * ρ_cold), Float32(mse_cold), Float32(qt_cold),
            Float32(ql_k), Float32(qi_k), 0.0f0, Float32(qs_k), 4.0f0,
            0.0f0, 0.0f0, Float32(Φ_k), Float32(p_k), Float32(Δt),
        )
        @test all(isfinite, values(v_ice32))
        @test v_ice32 isa CA.UpdraftConversionCoefficients{Float32}
        # `SublimationOnly` suppresses snow deposition and WBF coupling.
        mp_sub = CMP.Microphysics1MParams(
            CA.CP.create_toml_dict(Float64);
            snow_deposition_sublimation = CMP.SublimationOnly(),
        )
        v_liq_sub = CA.updraft_1m_cloud_conversion_cell(
            Val(true), mp_sub, tps, T_min,
            FT(0.02 * ρ_cold), mse_cold, qt_cold, ql_k, qi_k,
            z, qs_k, FT(4.0), z, z, Φ_k, p_k, Δt,
        )
        v_ice_sub = CA.updraft_1m_cloud_conversion_cell(
            Val(false), mp_sub, tps, T_min,
            FT(0.02 * ρ_cold), mse_cold, qt_cold, ql_k, qi_k,
            z, qs_k, FT(4.0), z, z, Φ_k, p_k, Δt,
        )
        @test v_liq_sub.wbf_rate == z
        @test v_ice_sub.c_p_dep == z
    end

    @testset "Post-cloud handoff runs before vapor FCT guard and rescale" begin
        FT = Float64
        ctx = ClimaComms.SingletonCommsContext()
        grid = CA.ColumnGrid(
            FT; context = ctx, z_elem = 3, z_max = FT(300), z_stretch = false,
        )
        cspace = Spaces.CenterFiniteDifferenceSpace(grid)
        fspace = Spaces.FaceFiniteDifferenceSpace(grid)
        ᶜJ = Fields.local_geometry_field(cspace).J
        mask = Spaces.get_mask(cspace)
        Δt = FT(10)
        uvw = Geometry.UVWVector(zero(FT), zero(FT), zero(FT))
        kernel = CA._EDMFPostCloudPrecipitationDensityKernel{
            false, CA._FirstOrderUpwind, CA._EnvThirdOrderFCT, Val{true}, FT,
        }(
            Δt, Val(true),
        )

        function run_post_cloud(;
            qt1_2,
            ql1_2,
            qi1_2,
            qr1_2,
            ρqt_2,
            ρql_2,
            ρqi_2,
            ρqr_2,
            dq_r1_2,
            A0_qt_top,
        )
            ᶜρ = fill(FT(1), cspace)
            ᶜρa1 = fill(FT(0.1), cspace)
            ᶜρqt = fill(FT(1.2e-3), cspace)
            ᶜqt1 = fill(FT(1.2e-2), cspace)
            ᶜρql = zeros(cspace)
            ᶜql1 = zeros(cspace)
            ᶜρqi = zeros(cspace)
            ᶜqi1 = zeros(cspace)
            ᶜρqr = zeros(cspace)
            ᶜqr1 = zeros(cspace)
            ᶜρqs = zeros(cspace)
            ᶜqs1 = zeros(cspace)
            parent(ᶜqt1)[2] = qt1_2
            parent(ᶜql1)[2] = ql1_2
            parent(ᶜqi1)[2] = qi1_2
            parent(ᶜqr1)[2] = qr1_2
            parent(ᶜρqt)[2] = ρqt_2
            parent(ᶜρql)[2] = ρql_2
            parent(ᶜρqi)[2] = ρqi_2
            parent(ᶜρqr)[2] = ρqr_2
            state = (;
                ᶜρ, ᶜρa1, ᶜρqt, ᶜqt1, ᶜρql, ᶜql1, ᶜρqi, ᶜqi1, ᶜρqr, ᶜqr1, ᶜρqs,
                ᶜqs1,
            )
            scratch = (;
                ρa1_in = copy(ᶜρa1),
                ρa0_in = fill(FT(0.9), cspace),
                ε_tot = zeros(cspace),
                ρa0_new = fill(FT(0.9), cspace),
                b_work = zeros(cspace),
                tail_qt = zeros(cspace),
                V1 = zeros(fspace),
                JF1_rel = zeros(fspace),
                JF0_rel = zeros(fspace),
                F1_full = zeros(fspace),
            )
            ᶠA0_qt = zeros(fspace)
            parent(ᶠA0_qt)[3] = A0_qt_top
            inter = (;
                ᶜΔρ_save = zeros(cspace),
                ᶜqte0 = zeros(cspace),
                ᶠA0_qt,
                ᶠA0_ql = zeros(fspace),
                ᶠA0_qi = zeros(fspace),
                ᶠA0_tmp = zeros(fspace),
            )
            ᶜuvwx = Fields.Field(typeof(uvw * uvw'), cspace)
            fill!(parent(ᶜuvwx), zero(FT))
            parent(ᶜuvwx.components.data.:1)[2] = dq_r1_2
            lvl1 = (;
                ᶜJ_1 = Fields.level(ᶜJ, 1),
                sfc_mf_src = Fields.level(zeros(cspace), 1),
            )
            w_before = sum(ᶜρqt .+ ᶜρqr .+ ᶜρqs)
            CA._launch_column_kernel!(
                kernel, mask, state, ᶜJ, scratch, inter, ᶜuvwx, lvl1,
            )
            return (; state, w_before)
        end

        # 1. Net precipitation production (`dq_r1 > 0`): `ᶠr_qv` must limit the
        #    outflowing vapor flux using the post-conversion `ᶜρqt` so grid-mean
        #    vapor stays non-negative and total water is conserved.
        (; state, w_before) = run_post_cloud(;
            qt1_2 = FT(1.2e-2),
            ql1_2 = FT(5e-3),
            qi1_2 = FT(0),
            qr1_2 = FT(0),
            ρqt_2 = FT(1.2e-3),
            ρql_2 = FT(5e-4),
            ρqi_2 = FT(0),
            ρqr_2 = FT(0),
            dq_r1_2 = FT(5e-3),
            A0_qt_top = FT(6e-3),
        )
        ρqv_2 =
            parent(state.ᶜρqt)[2] - parent(state.ᶜρql)[2] -
            parent(state.ᶜρqi)[2] - parent(state.ᶜρqr)[2] -
            parent(state.ᶜρqs)[2]
        @test ρqv_2 >= -1e-15
        @test abs(sum(state.ᶜρqt) - w_before) < 1e-14 * w_before

        # 2. Net precipitation evaporation (`dq_r1 < 0`): evaporated rain
        #    expands `ᶜqt1`/`ᶜρqt` before condensate budget rescaling so cloud
        #    ice grown from that vapor is not clipped to the pre-evaporation
        #    budget.
        (; state, w_before) = run_post_cloud(;
            qt1_2 = FT(1.0e-3),
            ql1_2 = FT(0),
            qi1_2 = FT(1.2e-3),
            qr1_2 = FT(5e-4),
            ρqt_2 = FT(1.0e-4),
            ρql_2 = FT(0),
            ρqi_2 = FT(1.2e-4),
            ρqr_2 = FT(5e-5),
            dq_r1_2 = FT(-4e-4),
            A0_qt_top = FT(0),
        )
        @test parent(state.ᶜqi1)[2] ≈ FT(1.2e-3) rtol = 1e-12
        @test parent(state.ᶜρqi)[2] ≈ FT(1.2e-4) rtol = 1e-12
        @test abs(sum(state.ᶜρqt) - w_before) < 1e-14 * w_before
    end
end

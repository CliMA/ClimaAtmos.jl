#=
Unit tests for `WarmSnowDeposition`: warm-subfreezing liquid-weighted snow
vapor deposition attenuation under `CloudMicrophysics >= 0.53`
(`MS.coupled_step` and `MS.prepare_cloud_conversion`).
=#

using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaParams as CP
import StaticArrays as SA
import Thermodynamics as TD
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.MicrophysicsSolvers as MS
import CloudMicrophysics.Microphysics1M as CM1

function _warm_sds_params(
    ::Type{FT};
    alpha_sup = nothing,
    T_cut = nothing,
    dT = nothing,
    q_ref = nothing,
) where {FT}
    td = CP.create_toml_dict(FT)
    if !isnothing(alpha_sup)
        td.data["sgs_warm_snow_dep_sup_alpha"] =
            Dict{String, Any}("value" => Float64(alpha_sup), "type" => "float")
    end
    if !isnothing(T_cut)
        td.data["sgs_warm_snow_dep_sup_T_cut"] =
            Dict{String, Any}("value" => Float64(T_cut), "type" => "float")
    end
    if !isnothing(dT)
        td.data["sgs_warm_snow_dep_sup_dT"] =
            Dict{String, Any}("value" => Float64(dT), "type" => "float")
    end
    if !isnothing(q_ref)
        td.data["sgs_warm_snow_dep_sup_q_ref"] =
            Dict{String, Any}("value" => Float64(q_ref), "type" => "float")
    end
    mp_model = CA.NonEquilibriumMicrophysics1M(;
        cloud_ice_formation = CMP.TemperatureDependentIceNumber(),
        snow_deposition_sublimation = CMP.DepositionAndSublimation(),
    )
    return CA.ClimaAtmosParameters(td; microphysics_model = mp_model)
end

function _direct_warm_sds_zero_mp(mp)
    FT = typeof(mp.max_latent_heating_rate)
    pp_T = (;
        mp.process_params...,
        snow_deposition_sublimation = (;
            alpha_sup = zero(FT),
            T_cut = FT(260),
            dT = FT(2),
            q_ref = FT(1e-6),
        ),
    )
    return CA._replace_mp1m_process(
        mp;
        snow_deposition_sublimation = CA.WarmSnowDeposition(),
        process_params = pp_T,
    )
end

function _expected_r_warm_sds(
    ::Type{FT},
    T,
    q_lcl,
    q_icl,
    alpha_sup,
    T_cut,
    dT,
    q_ref,
) where {FT}
    x = clamp((FT(T) - FT(T_cut)) / FT(dT), FT(-20), FT(20))
    g_T = inv(one(FT) + exp(-x))
    q_l = max(zero(FT), FT(q_lcl))
    q_i = max(zero(FT), FT(q_icl))
    g_L = q_l > zero(FT) ? q_l / (q_l + q_i + FT(q_ref)) : zero(FT)
    return clamp(one(FT) - FT(alpha_sup) * g_T * g_L, zero(FT), one(FT))
end

@testset "WarmSnowDeposition: $FT" for FT in (Float32, Float64)
    p_def = _warm_sds_params(FT)
    p_off = _warm_sds_params(
        FT;
        alpha_sup = 0.0,
        T_cut = 260.0,
        dT = 2.0,
        q_ref = 1e-6,
    )
    p_on = _warm_sds_params(
        FT;
        alpha_sup = 0.95,
        T_cut = 260.0,
        dT = 2.0,
        q_ref = 1e-6,
    )

    tps = CAP.thermodynamics_params(p_def)
    scheme = MS.Microphysics1Moment()
    ρ = FT(1.0)
    w = FT(0.5)
    q_lcl = FT(1.2e-4)
    q_icl = FT(2.0e-5)
    q_rai = FT(0)
    q_sno = FT(8.0e-5)
    dt = FT(120)
    q0 = MS.Condensates1M(q_lcl, q_icl, q_rai, q_sno)
    z4 = SA.SVector{4, FT}(0, 0, 0, 0)

    @testset "1. Schema, type invariance, and 0-ULP default-OFF parity" begin
        @test CMP.process_field(CA.WarmSnowDeposition()) ===
              :snow_deposition_sublimation
        @test CMP.expected_process_params(CA.WarmSnowDeposition) ===
              (:alpha_sup, :T_cut, :dT, :q_ref)
        @test p_off.microphysics_1m_params === p_def.microphysics_1m_params
        @test p_on.microphysics_1m_params.processes.snow_deposition_sublimation ===
              CA.WarmSnowDeposition()
        @test isbits(p_on.microphysics_1m_params)
        if CP.CLIMA_PARAMS_MODE != "bits"
            @test sizeof(p_on.microphysics_1m_params) == 0
        end

        # Direct zero-alpha_sup WarmSnowDeposition matches default DepositionAndSublimation at 0-ULP
        mp_dir = _direct_warm_sds_zero_mp(p_def.microphysics_1m_params)
        mp_ref = p_def.microphysics_1m_params
        for T in (FT(240), FT(260), FT(268), FT(278))
            q_tot = TD.q_vap_saturation(tps, T, ρ, TD.Liquid()) + q_lcl + q_sno + FT(3e-4)
            for constraint in (MS.FixedDensityEnergy(), MS.FixedPressureEnthalpy())
                s_dir = MS.coupled_step(
                    scheme, constraint, mp_dir, tps, ρ, T, w, q_tot, q0, z4, z4, dt,
                )
                s_ref = MS.coupled_step(
                    scheme, constraint, mp_ref, tps, ρ, T, w, q_tot, q0, z4, z4, dt,
                )
                @test s_dir === s_ref
            end
            for is_liq in (Val(true), Val(false))
                c_dir = MS.prepare_cloud_conversion(
                    is_liq, MS.FixedPressureEnthalpy(), mp_dir, tps,
                    ρ, T, w, q_tot, q0, zero(FT), dt,
                )
                c_ref = MS.prepare_cloud_conversion(
                    is_liq, MS.FixedPressureEnthalpy(), mp_ref, tps,
                    ρ, T, w, q_tot, q0, zero(FT), dt,
                )
                @test c_dir === c_ref
            end
        end
    end

    @testset "2. Analytic scaling, sublimation preservation, T > T_freeze, and q_ref=0 edge" begin
        rtol = FT == Float32 ? FT(1e-5) : FT(1e-12)
        mp_ref = p_def.microphysics_1m_params
        mp_act = p_on.microphysics_1m_params
        for T in (FT(240), FT(260), FT(268))
            q_sat_l = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
            q_tot_sup = q_sat_l + q_lcl + q_icl + q_sno + FT(3e-4)
            micro_sup = (; q_tot = q_tot_sup, q_lcl, q_icl, q_rai, q_sno)
            thermo = (; ρ, T)
            ex_def = CM1.exchange_q_sno_to_q_vap(
                mp_ref.processes.snow_deposition_sublimation,
                mp_ref, tps, micro_sup, thermo,
            )
            ex_on = CM1.exchange_q_sno_to_q_vap(
                mp_act.processes.snow_deposition_sublimation,
                mp_act, tps, micro_sup, thermo,
            )
            @test !ex_def.deposition_blocked && !ex_on.deposition_blocked
            @test ex_def.S > zero(FT)
            r_exp = _expected_r_warm_sds(FT, T, q_lcl, q_icl, 0.95, 260.0, 2.0, 1e-6)
            @test ex_on.S / ex_def.S ≈ r_exp rtol = rtol
            @test CM1.conv_q_sno_to_q_vap(
                mp_act.processes.snow_deposition_sublimation,
                mp_act, tps, micro_sup, thermo,
            ) === ex_on.S

            # Sublimation (subsaturated over ice) must remain 0-ULP unscaled
            q_tot_sub = q_lcl + q_icl + q_sno + FT(1e-5)
            micro_sub = (; q_tot = q_tot_sub, q_lcl, q_icl, q_rai, q_sno)
            sub_def = CM1.exchange_q_sno_to_q_vap(
                mp_ref.processes.snow_deposition_sublimation,
                mp_ref, tps, micro_sub, thermo,
            )
            sub_on = CM1.exchange_q_sno_to_q_vap(
                mp_act.processes.snow_deposition_sublimation,
                mp_act, tps, micro_sub, thermo,
            )
            @test sub_def.S < zero(FT)
            @test sub_on === sub_def
        end

        T_warm = FT(278)
        micro_warm = (; q_tot = FT(0.02), q_lcl, q_icl = FT(0), q_rai, q_sno)
        @test CM1.snow_deposition_blocked(
            mp_act.processes.snow_deposition_sublimation,
            tps, micro_warm, (; ρ, T = T_warm),
        )
        ex_warm = CM1.exchange_q_sno_to_q_vap(
            mp_act.processes.snow_deposition_sublimation,
            mp_act, tps, micro_warm, (; ρ, T = T_warm),
        )
        @test ex_warm.deposition_blocked
        @test ex_warm.S <= zero(FT)

        p_qref0 = _warm_sds_params(
            FT; alpha_sup = 1.0, T_cut = 260.0, dT = 2.0, q_ref = 0.0,
        )
        r_edge = @inferred CA._snow_dep_scale(
            p_qref0.microphysics_1m_params.processes.snow_deposition_sublimation,
            p_qref0.microphysics_1m_params,
            FT(265), zero(FT), zero(FT),
        )
        @test isfinite(r_edge) && r_edge === one(FT)
    end

    @testset "3. Inference and zero CPU allocations" begin
        mp_chk = p_on.microphysics_1m_params
        for T in (FT(245), FT(260), FT(265), FT(275))
            q_tot = TD.q_vap_saturation(tps, T, ρ, TD.Liquid()) + q_lcl + q_sno + FT(3e-4)
            alloc_step = let mp = mp_chk, Tv = T, qt = q_tot
                f() = MS.coupled_step(
                    scheme, MS.FixedDensityEnergy(), mp, tps,
                    ρ, Tv, w, qt, q0, z4, z4, dt,
                )
                res = @inferred f()
                @test isfinite(res.q_new.q_sno)
                @allocated f()
            end
            @test alloc_step == 0

            alloc_conv = let mp = mp_chk, Tv = T, qt = q_tot
                f() = MS.prepare_cloud_conversion(
                    Val(true), MS.FixedPressureEnthalpy(), mp, tps,
                    ρ, Tv, w, qt, q0, zero(FT), dt,
                )
                res = @inferred f()
                @test isfinite(res.source)
                @allocated f()
            end
            @test alloc_conv == 0
        end
    end

    @testset "4. Validation bounds and strict_params = true" begin
        @test_throws ArgumentError _warm_sds_params(FT; alpha_sup = -0.01)
        @test_throws ArgumentError _warm_sds_params(FT; alpha_sup = 1.01)
        @test_throws ArgumentError _warm_sds_params(FT; alpha_sup = NaN)
        @test_throws ArgumentError _warm_sds_params(FT; T_cut = 0.0)
        @test_throws ArgumentError _warm_sds_params(FT; dT = 0.0)
        @test_throws ArgumentError _warm_sds_params(FT; dT = -1.0)
        @test_throws ArgumentError _warm_sds_params(FT; q_ref = -1e-7)
        @test_throws ArgumentError CA._override_warm_snow_dep(
            p_def.microphysics_1m_params, -0.1, 260.0, 2.0, 1e-6,
        )

        mktempdir() do tmpdir
            toml_path = joinpath(tmpdir, "warm_sds.toml")
            write(
                toml_path,
                """
                [sgs_warm_snow_dep_sup_alpha]
                value = 0.95
                type = "float"
                [sgs_warm_snow_dep_sup_T_cut]
                value = 260.0
                type = "float"
                [sgs_warm_snow_dep_sup_dT]
                value = 2.0
                type = "float"
                [sgs_warm_snow_dep_sup_q_ref]
                value = 1.0e-6
                type = "float"
                """,
            )
            td = CP.create_toml_dict(FT; override_file = toml_path)
            ps = CA.ClimaAtmosParameters(
                td;
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
            )
            log_path = joinpath(tmpdir, "param_log.toml")
            @test isnothing(CP.log_parameter_information(td, log_path; strict = true))
            log_txt = read(log_path, String)
            for k in (
                "sgs_warm_snow_dep_sup_alpha",
                "sgs_warm_snow_dep_sup_T_cut",
                "sgs_warm_snow_dep_sup_dT",
                "sgs_warm_snow_dep_sup_q_ref",
            )
                @test occursin(k, log_txt)
            end
            @test ps.microphysics_1m_params.processes.snow_deposition_sublimation ===
                  CA.WarmSnowDeposition()
        end
    end

    @testset "5. coupled_step and prepare_cloud_conversion active liquid retention" begin
        T = FT(264)
        q_sat_l = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
        q_tot = q_sat_l + q_lcl + q_icl + q_sno + FT(3e-4)
        s_def = MS.coupled_step(
            scheme, MS.FixedDensityEnergy(),
            p_def.microphysics_1m_params, tps, ρ, T, w, q_tot, q0, z4, z4, dt,
        )
        s_on = MS.coupled_step(
            scheme, MS.FixedDensityEnergy(),
            p_on.microphysics_1m_params, tps, ρ, T, w, q_tot, q0, z4, z4, dt,
        )
        @test s_on.q_new.q_sno < s_def.q_new.q_sno
        @test s_on.q_new.q_lcl >= s_def.q_new.q_lcl

        # Coupled updraft conversion WBF coupling (`prepare_cloud_conversion`) must
        # also retain more liquid (higher affine source) under WarmSnowDeposition
        # when snow competes for vapor at liquid saturation.
        q_tot_wbf = q_sat_l + q_lcl + q_icl + q_sno
        c_def = MS.prepare_cloud_conversion(
            Val(true), MS.FixedPressureEnthalpy(),
            p_def.microphysics_1m_params, tps, ρ, T, w, q_tot_wbf, q0, zero(FT), dt,
        )
        c_on = MS.prepare_cloud_conversion(
            Val(true), MS.FixedPressureEnthalpy(),
            p_on.microphysics_1m_params, tps, ρ, T, w, q_tot_wbf, q0, zero(FT), dt,
        )
        @test c_on.source > c_def.source
    end
end

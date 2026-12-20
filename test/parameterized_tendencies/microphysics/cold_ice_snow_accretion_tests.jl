#=
Unit tests for `ColdIceSnowAccretion`: temperature-gated cloud-ice to snow
collection efficiency `E_is(T)`.
=#

using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaParams as CP
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.MicrophysicsSolvers as MS
import CloudMicrophysics.Microphysics1M as CM1

function _eist_params(
    ::Type{FT};
    e_0 = nothing,
    slope = nothing,
    T_ref = nothing,
    e_min = nothing,
    n_max_up = nothing,
) where {FT}
    td = CP.create_toml_dict(FT)
    if !isnothing(e_0)
        td.data["cloud_ice_snow_collision_efficiency"] =
            Dict{String, Any}("value" => Float64(e_0), "type" => "float")
    end
    if !isnothing(slope)
        td.data["cloud_ice_snow_collision_efficiency_temp_slope"] =
            Dict{String, Any}("value" => Float64(slope), "type" => "float")
    end
    if !isnothing(T_ref)
        td.data["cloud_ice_snow_collision_efficiency_temp_ref"] =
            Dict{String, Any}("value" => Float64(T_ref), "type" => "float")
    end
    if !isnothing(e_min)
        td.data["cloud_ice_snow_collision_efficiency_min"] =
            Dict{String, Any}("value" => Float64(e_min), "type" => "float")
    end
    if !isnothing(n_max_up)
        td.data["edmf_updraft_cloud_ice_number_max"] =
            Dict{String, Any}("value" => Float64(n_max_up), "type" => "float")
    end
    mp_model = CA.NonEquilibriumMicrophysics1M(;
        cloud_ice_formation = CMP.TemperatureDependentIceNumber(),
        snow_deposition_sublimation = CMP.DepositionAndSublimation(),
    )
    return CA.ClimaAtmosParameters(td; microphysics_model = mp_model)
end

@testset "ColdIceSnowAccretion E_is(T): $FT" for FT in (Float32, Float64)
    p_def = _eist_params(FT)
    p_off = _eist_params(FT; slope = 0.0, T_ref = 273.15, e_min = 0.0)
    p_cot = _eist_params(FT; e_0 = 0.2, slope = 0.080590478, T_ref = 273.15, e_min = 0.0)
    p_cot_up = _eist_params(
        FT;
        e_0 = 0.2,
        slope = 0.080590478,
        T_ref = 273.15,
        e_min = 0.0,
        n_max_up = 3.0e6,
    )
    p_c3 = _eist_params(FT; e_0 = 0.1, slope = 0.10, T_ref = 253.15, e_min = 0.001)
    p_const02 = _eist_params(FT; e_0 = 0.2, slope = 0.0)

    tps = CAP.thermodynamics_params(p_def)
    scheme = MS.Microphysics1Moment()
    ρ = FT(0.45)
    w = FT(1.5)
    q_lcl = FT(0)
    q_icl = FT(2e-4)
    q_rai = FT(0)
    q_sno = FT(8e-4)
    q_tot = FT(2e-3)
    dt = FT(180)
    q0 = MS.Condensates1M(q_lcl, q_icl, q_rai, q_sno)
    z4 = zero(q0)
    micro = (; q_tot, q_lcl, q_icl, q_rai, q_sno)

    _accr_rate(mp, T) = CM1.accretion(
        mp.processes.cloud_ice_snow_accretion,
        mp,
        tps,
        micro,
        (; ρ, T),
    )

    @testset "1. Default-OFF 0-ULP and schema metadata" begin
        @test CMP.process_field(CA.ColdIceSnowAccretion()) ===
              :cloud_ice_snow_accretion
        @test CMP.expected_process_params(CA.ColdIceSnowAccretion) ===
              (:e, :T_ref, :slope, :e_min)
        @test p_off.microphysics_1m_params === p_def.microphysics_1m_params
        @test p_off.microphysics_1m_updraft_params ===
              p_def.microphysics_1m_updraft_params
        @test p_off.microphysics_1m_params.processes.cloud_ice_snow_accretion ===
              CMP.CloudIceSnowAccretion()
        @test isbits(p_cot.microphysics_1m_params)
        if CP.CLIMA_PARAMS_MODE != "bits"
            @test sizeof(p_cot.microphysics_1m_params) == 0
        end

        for T in (FT(210), FT(240), FT(275))
            @test _accr_rate(p_off.microphysics_1m_params, T) ===
                  _accr_rate(p_def.microphysics_1m_params, T)
            @test MS.coupled_step(
                scheme,
                MS.FixedDensityEnergy(),
                p_off.microphysics_1m_params,
                tps,
                ρ, T, w, q_tot, q0, z4, z4, dt,
            ) === MS.coupled_step(
                scheme,
                MS.FixedDensityEnergy(),
                p_def.microphysics_1m_params,
                tps,
                ρ, T, w, q_tot, q0, z4, z4, dt,
            )
            @test MS.prepare_cloud_conversion(
                Val(false), MS.FixedPressureEnthalpy(),
                p_off.microphysics_1m_params, tps, ρ, T, w, q_tot, q0, zero(FT), dt,
            ) === MS.prepare_cloud_conversion(
                Val(false), MS.FixedPressureEnthalpy(),
                p_def.microphysics_1m_params, tps, ρ, T, w, q_tot, q0, zero(FT), dt,
            )
        end
    end

    @testset "2. Warm-branch 0-ULP (T >= T_ref) and overflow guard" begin
        for T in (FT(273.15), FT(280), FT(320))
            r_cot = _accr_rate(p_cot.microphysics_1m_params, T)
            r_ref = _accr_rate(p_const02.microphysics_1m_params, T)
            @test r_cot === r_ref
            @test isfinite(r_cot)
            @test MS.coupled_step(
                scheme,
                MS.FixedDensityEnergy(),
                p_cot.microphysics_1m_params,
                tps,
                ρ, T, w, q_tot, q0, z4, z4, dt,
            ) === MS.coupled_step(
                scheme,
                MS.FixedDensityEnergy(),
                p_const02.microphysics_1m_params,
                tps,
                ρ, T, w, q_tot, q0, z4, z4, dt,
            )
        end
        for T in (FT(253.15), FT(260), FT(320))
            r_c3 = _accr_rate(p_c3.microphysics_1m_params, T)
            r_ref = _accr_rate(p_def.microphysics_1m_params, T)
            @test r_c3 === r_ref
            @test isfinite(r_c3)
        end
    end

    @testset "3. Cold scaling accuracy and e_min floor" begin
        rtol = FT == Float32 ? FT(1e-5) : FT(1e-10)
        for T in (FT(245), FT(232), FT(220), FT(205))
            r_cot = _accr_rate(p_cot.microphysics_1m_params, T)
            r_b02 = _accr_rate(p_const02.microphysics_1m_params, T)
            expected_cot = exp(FT(0.080590478) * (T - FT(273.15)))
            @test r_cot / r_b02 ≈ expected_cot rtol = rtol

            r_c3 = _accr_rate(p_c3.microphysics_1m_params, T)
            r_b01 = _accr_rate(p_def.microphysics_1m_params, T)
            expected_c3 =
                max(FT(0.001), FT(0.1) * exp(FT(0.10) * (T - FT(253.15)))) / FT(0.1)
            @test r_c3 / r_b01 ≈ expected_c3 rtol = rtol
        end
        # C3_k10 e_min = 0.001 floor binds cleanly at T = 190 K (ratio = 0.001 / 0.1 = 0.01)
        r_c3_190 = _accr_rate(p_c3.microphysics_1m_params, FT(190))
        r_b01_190 = _accr_rate(p_def.microphysics_1m_params, FT(190))
        @test r_c3_190 / r_b01_190 ≈ FT(0.01) rtol = rtol
    end

    @testset "4. Updraft, process preservation, and MS.coupled_step active path" begin
        for ps in (p_cot, p_cot_up)
            @test ps.microphysics_1m_params.processes.cloud_ice_snow_accretion ===
                  CA.ColdIceSnowAccretion()
            @test ps.microphysics_1m_updraft_params.processes.cloud_ice_snow_accretion ===
                  CA.ColdIceSnowAccretion()
            @test ps.microphysics_1m_params.processes.snow_deposition_sublimation ===
                  CMP.DepositionAndSublimation()
            @test ps.microphysics_1m_updraft_params.processes.snow_deposition_sublimation ===
                  CMP.DepositionAndSublimation()
        end
        @test p_cot_up.microphysics_1m_updraft_params.process_params.cloud_ice_formation.N_max ===
              FT(3.0e6)
        s_cot = MS.coupled_step(
            scheme,
            MS.FixedDensityEnergy(),
            p_cot.microphysics_1m_params,
            tps,
            ρ,
            FT(240),
            w,
            q_tot,
            q0,
            z4,
            z4,
            dt,
        )
        s_const02 = MS.coupled_step(
            scheme,
            MS.FixedDensityEnergy(),
            p_const02.microphysics_1m_params,
            tps,
            ρ,
            FT(240),
            w,
            q_tot,
            q0,
            z4,
            z4,
            dt,
        )
        @test s_cot.q_new.q_icl > s_const02.q_new.q_icl
    end

    @testset "5. Validation bounds and strict_params=true" begin
        @test_throws ArgumentError _eist_params(FT; slope = -0.01)
        @test_throws ArgumentError _eist_params(FT; slope = NaN)
        @test_throws ArgumentError _eist_params(FT; T_ref = 0.0)
        @test_throws ArgumentError _eist_params(FT; T_ref = -10.0)
        @test_throws ArgumentError _eist_params(FT; e_min = -1e-4)
        @test_throws ArgumentError _eist_params(FT; e_0 = 0.1, slope = 0.1, e_min = 0.2)
        @test_throws ArgumentError _eist_params(FT; e_0 = 0.1, slope = 0.0, e_min = 0.2)

        for (lbl, txt) in (
            (
                "off_with_keys",
                """
                [cloud_ice_snow_collision_efficiency_temp_slope]
                value = 0.0
                type = "float"
                [cloud_ice_snow_collision_efficiency_temp_ref]
                value = 273.15
                type = "float"
                [cloud_ice_snow_collision_efficiency_min]
                value = 0.0
                type = "float"
                """,
            ),
            (
                "cotton1986",
                """
                [cloud_ice_snow_collision_efficiency]
                value = 0.2
                type = "float"
                [cloud_ice_snow_collision_efficiency_temp_slope]
                value = 0.080590478
                type = "float"
                [cloud_ice_snow_collision_efficiency_temp_ref]
                value = 273.15
                type = "float"
                [cloud_ice_snow_collision_efficiency_min]
                value = 0.0
                type = "float"
                """,
            ),
            (
                "c3_k10",
                """
                [cloud_ice_snow_collision_efficiency]
                value = 0.1
                type = "float"
                [cloud_ice_snow_collision_efficiency_temp_slope]
                value = 0.10
                type = "float"
                [cloud_ice_snow_collision_efficiency_temp_ref]
                value = 253.15
                type = "float"
                [cloud_ice_snow_collision_efficiency_min]
                value = 0.001
                type = "float"
                """,
            ),
        )
            mktempdir() do tmpdir
                toml_path = joinpath(tmpdir, "$(lbl).toml")
                write(toml_path, txt)
                td = CP.create_toml_dict(FT; override_file = toml_path)
                ps = CA.ClimaAtmosParameters(
                    td;
                    microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                )
                # Real ClimaParams `strict = true` audit (throws on any unused override key!)
                log_path = joinpath(tmpdir, "param_log.toml")
                @test isnothing(CP.log_parameter_information(td, log_path; strict = true))
                log_txt = read(log_path, String)
                for k in (
                    "cloud_ice_snow_collision_efficiency_temp_slope",
                    "cloud_ice_snow_collision_efficiency_temp_ref",
                    "cloud_ice_snow_collision_efficiency_min",
                )
                    @test occursin(k, log_txt)
                end
                @test !isnothing(ps.microphysics_1m_params)
            end
        end
    end

    @testset "6. Zero CPU allocation across temperatures" begin
        mp_cot = p_cot.microphysics_1m_params
        for T in (FT(220), FT(248), FT(280))
            alloc_step = let mp = mp_cot, T_val = T
                f() = MS.coupled_step(
                    scheme,
                    MS.FixedDensityEnergy(),
                    mp,
                    tps,
                    ρ,
                    T_val,
                    w,
                    q_tot,
                    q0,
                    z4,
                    z4,
                    dt,
                )
                @test isfinite(f().q_new.q_icl)
                @allocated f()
            end
            @test alloc_step == 0
        end
    end
end

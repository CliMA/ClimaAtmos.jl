#=
Unit tests for temperature-dependent 1M snow microphysics switches:
- `ColdSnowAutoconversion` (Lin et al. 1983, Eq. 21)
- `TempDependentSnowPDF` (Field et al. 2005, Eq. 5; Chen et al. 2022 B3/B5)
=#

using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaComms
import ClimaCore: Domains, Fields, Geometry, MatrixFields, Meshes, Spaces
import ClimaParams as CP
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.ThermodynamicsInterface as TDI
import ForwardDiff

function _trackB_params(
    ::Type{FT};
    s10_slope = nothing,
    s10_T_ref = nothing,
    s11_slope = nothing,
    s11_T_ref = nothing,
    s11_n0_ref = nothing,
    s11_n0_max = nothing,
    n_max_up = nothing,
    α_g = nothing,
    microphysics_model = CA.NonEquilibriumMicrophysics1M(;
        cloud_ice_formation = CMP.TemperatureDependentIceNumber(),
        snow_deposition_sublimation = CMP.DepositionAndSublimation(),
    ),
    implicit_microphysics = true,
) where {FT}
    td = CP.create_toml_dict(FT)
    for (k, v) in (
        ("snow_autoconversion_temp_slope", s10_slope),
        ("snow_autoconversion_temp_ref", s10_T_ref),
        ("snow_n0_temp_slope", s11_slope),
        ("snow_n0_temp_ref", s11_T_ref),
        ("snow_n0_ref", s11_n0_ref),
        ("snow_n0_max", s11_n0_max),
        ("edmf_updraft_cloud_ice_number_max", n_max_up),
        ("snow_graupel_velocity_weight", α_g),
    )
        if !isnothing(v)
            td.data[k] = Dict{String, Any}("value" => Float64(v), "type" => "float")
        end
    end
    return CA.ClimaAtmosParameters(
        td;
        microphysics_model,
        implicit_microphysics,
    )
end

@noinline _alloc_bmt(mode, scheme, mp, tps, ρ, T, w, q_tot, q_lcl, q_icl,
    q_rai, q_sno, dt, nsubs) =
    @allocated BMT.bulk_microphysics_tendencies(
        mode, scheme, mp, tps, ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt,
        nsubs,
    )

@noinline _alloc_set_vel(Y, p) = @allocated CA.set_precipitation_velocities!(
    Y, p, p.atmos.microphysics_model, p.atmos.turbconv_model,
)

@testset "ColdSnowAutoconversion: $FT" for FT in (Float32, Float64)
    p_def = _trackB_params(FT)
    p_off = _trackB_params(FT; s10_slope = 0.0, s10_T_ref = 273.15)
    p_s10 = _trackB_params(FT; s10_slope = 0.025, s10_T_ref = 273.15)
    p_s10_up = _trackB_params(
        FT; s10_slope = 0.025, s10_T_ref = 273.15, n_max_up = 3.0e6,
    )

    tps = CAP.thermodynamics_params(p_def)
    scheme = BMT.Microphysics1Moment()
    ρ = FT(0.32)
    w = FT(1.0)
    q_lcl = FT(0)
    q_icl = FT(8e-5)
    q_rai = FT(0)
    q_sno = FT(5e-5)
    q_tot = FT(5e-4)
    dt = FT(180)
    nsubs = 3

    @testset "Default-off 0-ULP and schema metadata" begin
        @test CMP.process_field(CA.ColdSnowAutoconversion()) ===
              :snow_autoconversion
        @test CMP.expected_process_params(CA.ColdSnowAutoconversion) ===
              (:τ, :q_threshold, :k, :trnslt, :T_ref, :slope)
        @test p_off.microphysics_1m_params === p_def.microphysics_1m_params
        @test p_off.microphysics_1m_updraft_params ===
              p_def.microphysics_1m_updraft_params
        @test p_off.microphysics_1m_params.processes.snow_autoconversion ===
              CMP.NoSupersaturation()
        @test p_s10.microphysics_1m_params.processes.snow_autoconversion ===
              CA.ColdSnowAutoconversion()
        @test p_s10_up.microphysics_1m_updraft_params.processes.snow_autoconversion ===
              CA.ColdSnowAutoconversion()
        @test p_s10.microphysics_1m_implicit_params.processes.snow_autoconversion ===
              nothing
        @test isbits(p_s10.microphysics_1m_params)
        @test sizeof(p_s10.microphysics_1m_params) == 0

        for T in (FT(215), FT(250), FT(275))
            @test BMT.bulk_microphysics_tendencies(
                BMT.LinearizedAverage(), scheme, p_off.microphysics_1m_params,
                tps, ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
            ) === BMT.bulk_microphysics_tendencies(
                BMT.LinearizedAverage(), scheme, p_def.microphysics_1m_params,
                tps, ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
            )
        end
    end

    @testset "Warm-branch 0-ULP, cold scaling, conservation, Float32 safety" begin
        mp_s10 = p_s10.microphysics_1m_params
        mp_def = p_def.microphysics_1m_params
        micro = (; q_tot, q_lcl, q_icl, q_rai, q_sno)

        for T in (FT(273.15), FT(290))
            thermo = (; ρ, T, w)
            r_s10 = @inferred CM1.conv_q_icl_to_q_sno(
                CA.ColdSnowAutoconversion(), mp_s10, tps, micro, thermo,
            )
            r_def = CM1.conv_q_icl_to_q_sno(
                CMP.NoSupersaturation(), mp_def, tps, micro, thermo,
            )
            @test r_s10 === r_def
        end

        rtol = FT == Float32 ? FT(1e-5) : FT(1e-12)
        for T in (FT(265), FT(245), FT(225), FT(205), FT(180))
            thermo = (; ρ, T, w)
            r_s10 = CM1.conv_q_icl_to_q_sno(
                CA.ColdSnowAutoconversion(), mp_s10, tps, micro, thermo,
            )
            r_def = CM1.conv_q_icl_to_q_sno(
                CMP.NoSupersaturation(), mp_def, tps, micro, thermo,
            )
            @test r_s10 / r_def ≈ exp(FT(0.025) * (T - FT(273.15))) rtol = rtol
        end

        # Extreme cold temperature stays finite and positive in Float32
        r_50 = CM1.conv_q_icl_to_q_sno(
            CA.ColdSnowAutoconversion(), mp_s10, tps, micro, (; ρ, T = FT(50), w),
        )
        @test isfinite(r_50) && r_50 > zero(FT)

        # ForwardDiff.Dual stability
        d_val = ForwardDiff.derivative(FT(225)) do T_d
            CM1.conv_q_icl_to_q_sno(
                CA.ColdSnowAutoconversion(), mp_s10, tps, micro,
                (; ρ, T = T_d, w),
            )
        end
        @test isfinite(d_val) && d_val > zero(FT)

        # Mass conservation across all 4 BMT.TendencyModes (autoconversion)
        mp_acnv_only = CMP.Microphysics1MParams(;
            processes = CMP.Microphysics1MOptions(;
                cloud_liquid_formation = nothing,
                cloud_ice_formation = nothing,
                cloud_ice_melt = nothing,
                cloud_liquid_freezing = nothing,
                rain_autoconversion = nothing,
                snow_autoconversion = CA.ColdSnowAutoconversion(),
                rain_condensation_evaporation = nothing,
                snow_deposition_sublimation = nothing,
                snow_melt = nothing,
                cloud_liquid_rain_accretion = nothing,
                cloud_liquid_snow_accretion = nothing,
                cloud_ice_rain_accretion = nothing,
                cloud_ice_snow_accretion = nothing,
                rain_snow_accretion = nothing,
                vapor_relaxation = mp_s10.processes.vapor_relaxation,
            ),
            process_params = (;
                cloud_liquid_formation = nothing,
                cloud_ice_formation = nothing,
                cloud_ice_melt = nothing,
                cloud_liquid_freezing = nothing,
                rain_autoconversion = nothing,
                snow_autoconversion = mp_s10.process_params.snow_autoconversion,
                rain_condensation_evaporation = nothing,
                snow_deposition_sublimation = nothing,
                snow_melt = nothing,
                cloud_liquid_rain_accretion = nothing,
                cloud_liquid_snow_accretion = nothing,
                cloud_ice_rain_accretion = nothing,
                cloud_ice_snow_accretion = nothing,
                rain_snow_accretion = nothing,
                vapor_relaxation = nothing,
            ),
            mp_s10.cloud,
            mp_s10.precip,
            mp_s10.air_properties,
            mp_s10.terminal_velocity,
            mp_s10.max_latent_heating_rate,
            mp_s10.temperature_rain_collision_snow,
        )
        for mode in (BMT.Instantaneous(), BMT.InstantaneousVerbose())
            t = BMT.bulk_microphysics_tendencies(
                mode, scheme, mp_acnv_only, tps,
                ρ, FT(215), w, q_tot, q_lcl, q_icl, q_rai, q_sno,
            )
            @test t.dq_lcl_dt === zero(FT)
            @test t.dq_rai_dt === zero(FT)
            @test abs(t.dq_icl_dt + t.dq_sno_dt) <= eps(FT) * abs(t.dq_sno_dt)
            @test t.dq_sno_dt > zero(FT)
        end
        for mode in (BMT.LinearizedAverage(), BMT.LinearizedAverageVerbose())
            t = BMT.bulk_microphysics_tendencies(
                mode, scheme, mp_acnv_only, tps,
                ρ, FT(215), w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
            )
            @test t.dq_lcl_dt === zero(FT)
            @test t.dq_rai_dt === zero(FT)
            @test abs(t.dq_icl_dt + t.dq_sno_dt) <=
                  4 * eps(FT) * abs(t.dq_sno_dt)
            @test t.dq_sno_dt > zero(FT)
        end

        # Zero CPU allocations
        _alloc_bmt(
            BMT.LinearizedAverage(), scheme, mp_s10, tps,
            ρ, FT(215), w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
        )
        @test _alloc_bmt(
            BMT.LinearizedAverage(), scheme, mp_s10, tps,
            ρ, FT(215), w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
        ) == 0
    end

    @testset "Validation bounds and 2M rejection" begin
        @test_throws ArgumentError _trackB_params(FT; s10_slope = -0.01)
        @test_throws ArgumentError _trackB_params(FT; s10_slope = NaN)
        @test_throws ArgumentError _trackB_params(FT; s10_T_ref = 0.0)
        @test_throws ArgumentError _trackB_params(FT; s10_T_ref = -5.0)
        @test_throws ArgumentError _trackB_params(
            FT;
            s10_slope = 0.025,
            microphysics_model = CA.NonEquilibriumMicrophysics2M(),
        )
    end
end

@testset "TempDependentSnowPDF: $FT" for FT in (Float32, Float64)
    p_def = _trackB_params(FT)
    p_off = _trackB_params(
        FT;
        s11_slope = 0.0,
        s11_T_ref = 273.15,
        s11_n0_ref = 1.5255e7,
        s11_n0_max = 8.0e8,
    )
    p_8e8 = _trackB_params(
        FT;
        s11_slope = 0.107,
        s11_T_ref = 273.15,
        s11_n0_ref = 1.5255e7,
        s11_n0_max = 8.0e8,
        n_max_up = 3.0e6,
    )
    p_2e8 = _trackB_params(
        FT;
        s11_slope = 0.107,
        s11_T_ref = 273.15,
        s11_n0_ref = 1.5255e7,
        s11_n0_max = 2.0e8,
    )

    tps = CAP.thermodynamics_params(p_def)
    cmc = CAP.microphysics_cloud_params(p_8e8)
    mp_def = p_def.microphysics_1m_params
    mp_8e8 = p_8e8.microphysics_1m_params
    mp_2e8 = p_2e8.microphysics_1m_params
    mp_i_def = p_def.microphysics_1m_implicit_params
    mp_i_8e8 = p_8e8.microphysics_1m_implicit_params
    mp_iu_8e8 = p_8e8.microphysics_1m_implicit_updraft_params

    @testset "Default-off 0-ULP and all 4 1M parameter structs" begin
        @test p_off.microphysics_1m_params === mp_def
        @test p_off.microphysics_1m_implicit_params === mp_i_def
        @test p_off.microphysics_1m_updraft_params ===
              p_def.microphysics_1m_updraft_params
        @test p_off.microphysics_1m_implicit_updraft_params ===
              p_def.microphysics_1m_implicit_updraft_params

        @test mp_8e8.precip.snow.pdf isa CA.TempDependentSnowPDF{FT}
        @test mp_i_8e8.precip.snow.pdf isa CA.TempDependentSnowPDF{FT}
        @test p_8e8.microphysics_1m_updraft_params.precip.snow.pdf isa
              CA.TempDependentSnowPDF{FT}
        @test mp_iu_8e8.precip.snow.pdf isa CA.TempDependentSnowPDF{FT}
        @test isbits(mp_8e8) && isbits(mp_i_8e8)
    end

    @testset "n0(T) accuracy, zero-q guard, and type stability" begin
        rtol = FT == Float32 ? FT(1e-5) : FT(1e-12)
        for (mp, n0_cap) in ((mp_8e8, FT(8.0e8)), (mp_2e8, FT(2.0e8)))
            pdf = mp.precip.snow.pdf
            for T in (FT(275), FT(273.15), FT(262), FT(244), FT(221.5), FT(192))
                expected = min(
                    n0_cap,
                    FT(1.5255e7) * exp(FT(0.107) * max(zero(FT), FT(273.15) - T)),
                )
                got = @inferred CM1.get_n0(pdf, FT(1e-4), FT(0.4), T)
                @test got isa FT
                @test got ≈ expected rtol = rtol
                @test CM1.get_n0(pdf, zero(FT), FT(0.4), T) === zero(FT)
            end
            # ForwardDiff.Dual check
            d_n0 = ForwardDiff.derivative(FT(255)) do T_d
                CM1.get_n0(pdf, FT(1e-4), FT(0.4), T_d)
            end
            @test isfinite(d_n0) && d_n0 < zero(FT)
        end
    end

    @testset "Chen2022 B3/B5 smooth blend, Blk1M, and ambiguity freedom" begin
        @test isempty(Test.detect_ambiguities(CA)) ||
              !any(
            a -> a[1].name === :terminal_velocity,
            Test.detect_ambiguities(CA),
        )

        mp_model = CA.NonEquilibriumMicrophysics1M()
        # TTL 100 hPa (0.18, 192 K, 5 mg/kg): <D> = 35.6 um must stay > 0.04 m/s
        v_ttl_8e8 = @inferred CA.terminal_velocity(
            mp_model, CA.Chen2022TerminalVelocity(), MatrixFields.@name(q_sno),
            p_8e8, cmc, mp_8e8, FT(0.18), FT(5e-6), FT(192),
        )
        v_ttl_2e8 = @inferred CA.terminal_velocity(
            mp_model, CA.Chen2022TerminalVelocity(), MatrixFields.@name(q_sno),
            p_2e8, cmc, mp_2e8, FT(0.18), FT(5e-6), FT(192),
        )
        @test v_ttl_8e8 isa FT && v_ttl_8e8 > FT(0.04)
        @test v_ttl_8e8 ≈ FT(0.057) atol = FT(0.005)
        @test v_ttl_2e8 ≈ FT(0.117) atol = FT(0.005)

        # C 200 hPa anvil (0.32, 221.5 K, 130 mg/kg)
        v_200_8e8 = CA.terminal_velocity(
            mp_model, CA.Chen2022TerminalVelocity(), MatrixFields.@name(q_sno),
            p_8e8, cmc, mp_8e8, FT(0.32), FT(130e-6), FT(221.5),
        )
        v_200_2e8 = CA.terminal_velocity(
            mp_model, CA.Chen2022TerminalVelocity(), MatrixFields.@name(q_sno),
            p_2e8, cmc, mp_2e8, FT(0.32), FT(130e-6), FT(221.5),
        )
        @test v_200_8e8 ≈ FT(0.286) atol = FT(0.01)
        @test v_200_2e8 ≈ FT(0.460) atol = FT(0.01)

        # Zero-q guard
        @test CA.terminal_velocity(
            mp_model, CA.Chen2022TerminalVelocity(), MatrixFields.@name(q_sno),
            p_8e8, cmc, mp_8e8, FT(0.32), zero(FT), FT(221.5),
        ) === zero(FT)

        # Monotone, positive, and <= 3.0 m/s across <D> in [15, 3000] um
        ρ_sweep = FT(0.35)
        T_sweep = FT(220)
        q_grid = FT[
            5e-7, 2e-6, 5e-6, 2e-5, 1e-4, 5e-4, 2e-3, 1e-2, 5e-2, 2e-1,
        ]
        vs = [
            CA.terminal_velocity(
                mp_model, CA.Chen2022TerminalVelocity(),
                MatrixFields.@name(q_sno), p_8e8, cmc, mp_8e8, ρ_sweep, q,
                T_sweep,
            ) for q in q_grid
        ]
        @test all(isfinite, vs)
        @test all(>(zero(FT)), vs)
        @test all(<=(FT(3.0)), vs)
        @test all(vs[i + 1] >= vs[i] for i in 1:(length(vs) - 1))

        # Blk1M snow fall speed uses TempDependentSnowPDF at local T
        v_blk_cold = @inferred CA.terminal_velocity(
            mp_model, CA.Blk1MTerminalVelocity(), MatrixFields.@name(q_sno),
            p_8e8, cmc, mp_8e8, FT(0.32), FT(130e-6), FT(221.5),
        )
        v_blk_warm = CA.terminal_velocity(
            mp_model, CA.Blk1MTerminalVelocity(), MatrixFields.@name(q_sno),
            p_8e8, cmc, mp_8e8, FT(0.32), FT(130e-6), FT(273.15),
        )
        @test v_blk_cold isa FT && zero(FT) < v_blk_cold < v_blk_warm

        # FixedTerminalVelocity with T argument has no ambiguity
        @test CA.terminal_velocity(
            mp_model, CA.FixedTerminalVelocity(), MatrixFields.@name(q_sno),
            p_8e8, cmc, mp_8e8, FT(0.32), FT(130e-6), FT(221.5),
        ) === CAP.fixed_snow_terminal_velocity(p_8e8)

        # Default-off 9-arg terminal_velocity is 0-ULP identical to 8-arg
        @test CA.terminal_velocity(
            mp_model, CA.Chen2022TerminalVelocity(), MatrixFields.@name(q_sno),
            p_def, cmc, mp_def, FT(0.32), FT(130e-6), FT(221.5),
        ) === CA.terminal_velocity(
            mp_model, CA.Chen2022TerminalVelocity(), MatrixFields.@name(q_sno),
            p_def, cmc, mp_def, FT(0.32), FT(130e-6),
        )
    end

    @testset "Implicit Jacobian _snow_subl_dep_coeff consistency" begin
        tol = FT == Float32 ? FT(1e-4) : FT(1e-10)
        for (ρ, T, q_sno, rh_fac) in (
            (FT(0.32), FT(221.5), FT(1.3e-4), FT(0.5)),
            (FT(0.32), FT(221.5), FT(1.3e-4), FT(1.2)),
            (FT(0.92), FT(262.0), FT(5.0e-5), FT(0.7)),
            (FT(0.92), FT(262.0), FT(5.0e-5), FT(1.15)),
        )
            thermo = (; ρ, T, w = zero(FT))
            q_sat_i = TDI.saturation_vapor_specific_content_over_ice(tps, thermo)
            q_vap = rh_fac * q_sat_i
            q_tot = q_vap + q_sno
            micro = (;
                q_tot, q_lcl = zero(FT), q_icl = zero(FT),
                q_rai = zero(FT), q_sno,
            )
            p_sat = TDI.saturation_vapor_pressure_over_ice(tps, thermo)
            S_rel = TDI.supersaturation_over_ice(
                tps, q_tot, zero(FT), q_sno, ρ, T, p_sat,
            )
            rate = CM1.conv_q_sno_to_q_vap(
                CMP.DepositionAndSublimation(), mp_i_8e8, tps, micro, thermo,
            )
            C_jac = @inferred CM1._snow_subl_dep_coeff(mp_i_8e8, tps, q_sno, ρ, T)
            @test C_jac isa FT
            # conv_q_sno_to_q_vap returns +C * S_rel (positive for deposition)
            @test abs(rate - C_jac * S_rel) <= tol * abs(C_jac * S_rel)
            if FT == Float64
                # Finite-difference check on ∂(rate)/∂q_tot = C / q_sat_i
                δq = FT(1e-9)
                m_p = (; micro..., q_tot = q_tot + δq)
                m_m = (; micro..., q_tot = q_tot - δq)
                r_p = CM1.conv_q_sno_to_q_vap(
                    CMP.DepositionAndSublimation(), mp_i_8e8, tps, m_p, thermo,
                )
                r_m = CM1.conv_q_sno_to_q_vap(
                    CMP.DepositionAndSublimation(), mp_i_8e8, tps, m_m, thermo,
                )
                fd_dq_tot = (r_p - r_m) / (2 * δq)
                @test fd_dq_tot ≈ C_jac / q_sat_i rtol = 1e-5
            end
        end

        # Default-off _snow_subl_dep_coeff is 0-ULP identical
        @test CM1._snow_subl_dep_coeff(
            p_off.microphysics_1m_implicit_params, tps, FT(1e-4), FT(0.32),
            FT(221.5),
        ) === CM1._snow_subl_dep_coeff(
            mp_i_def, tps, FT(1e-4), FT(0.32), FT(221.5),
        )
    end

    @testset "COSP cloudsat_grid_mean_sizes! temperature-dependent snow PSD" begin
        CCO = CA.COSP.COSPCloudSatOptics
        z_domain = Domains.IntervalDomain(
            Geometry.ZPoint{FT}(0),
            Geometry.ZPoint{FT}(15000);
            boundary_names = (:bottom, :top),
        )
        z_mesh = Meshes.IntervalMesh(z_domain; nelems = 4)
        face_space = Spaces.FaceFiniteDifferenceSpace(
            ClimaComms.CPUSingleThreaded(), z_mesh,
        )
        space = Spaces.CenterFiniteDifferenceSpace(face_space)
        z = Fields.coordinate_field(space).z
        rho_air = @. FT(0.9) - FT(0.5) * (z / FT(15000))
        temperature = @. FT(270) - FT(60) * (z / FT(15000))
        q_val = @. FT(1e-4) + zero(z)
        hydrometeors = (; q_lcl = q_val, q_icl = q_val, q_rai = q_val, q_sno = q_val)
        sizes_def = (;
            r_lcl = zero(z), lambda_inv_icl = zero(z),
            lambda_inv_rai = zero(z), lambda_inv_sno = zero(z),
        )
        sizes_def_T = (;
            r_lcl = zero(z), lambda_inv_icl = zero(z),
            lambda_inv_rai = zero(z), lambda_inv_sno = zero(z),
        )
        sizes_s11 = (;
            r_lcl = zero(z), lambda_inv_icl = zero(z),
            lambda_inv_rai = zero(z), lambda_inv_sno = zero(z),
        )

        # Default-off: 4-arg and 5-arg are 0-ULP identical
        CCO.cloudsat_grid_mean_sizes!(sizes_def, hydrometeors, rho_air, mp_def)
        CCO.cloudsat_grid_mean_sizes!(
            sizes_def_T, hydrometeors, rho_air, mp_def, temperature,
        )
        @test parent(sizes_def.lambda_inv_sno) ==
              parent(sizes_def_T.lambda_inv_sno)

        # TempDependentSnowPDF without temperature raises ArgumentError
        @test_throws ArgumentError CCO.cloudsat_grid_mean_sizes!(
            sizes_s11, hydrometeors, rho_air, mp_8e8,
        )

        # With temperature, matches CM1.lambda_inverse(..., CM1.get_n0(..., T))
        CCO.cloudsat_grid_mean_sizes!(
            sizes_s11, hydrometeors, rho_air, mp_8e8, temperature,
        )
        snow = mp_8e8.precip.snow
        for ilev in 1:4
            ρ_i = Fields.level(rho_air, ilev)[]
            T_i = Fields.level(temperature, ilev)[]
            q_i = Fields.level(hydrometeors.q_sno, ilev)[]
            n0_i = CM1.get_n0(snow.pdf, q_i, ρ_i, T_i)
            expected = CM1.lambda_inverse(snow.pdf, snow.mass, q_i, ρ_i, n0_i)
            @test Fields.level(sizes_s11.lambda_inv_sno, ilev)[] === expected
        end
    end

    @testset "Validation bounds, 2M rejection, and strict_params=true" begin
        @test_throws ArgumentError _trackB_params(FT; s11_slope = -0.01)
        @test_throws ArgumentError _trackB_params(FT; s11_slope = NaN)
        @test_throws ArgumentError _trackB_params(FT; s11_T_ref = 0.0)
        @test_throws ArgumentError _trackB_params(FT; s11_n0_ref = 0.0)
        @test_throws ArgumentError _trackB_params(
            FT; s11_n0_ref = 1.5255e7, s11_n0_max = 1.0e7,
        )
        @test_throws ArgumentError _trackB_params(
            FT;
            s11_slope = 0.107,
            microphysics_model = CA.NonEquilibriumMicrophysics2M(),
        )

        for (lbl, s10_s, s11_s) in (("all_off", 0.0, 0.0), ("both_on", 0.025, 0.107))
            mktempdir() do tmpdir
                path = joinpath(tmpdir, "$(lbl).toml")
                write(
                    path,
                    """
                    [snow_autoconversion_temp_slope]
                    value = $s10_s
                    type = "float"

                    [snow_autoconversion_temp_ref]
                    value = 273.15
                    type = "float"

                    [snow_n0_temp_slope]
                    value = $s11_s
                    type = "float"

                    [snow_n0_temp_ref]
                    value = 273.15
                    type = "float"

                    [snow_n0_ref]
                    value = 1.5255e7
                    type = "float"

                    [snow_n0_max]
                    value = 8.0e8
                    type = "float"
                    """,
                )
                td = CP.create_toml_dict(FT; override_file = path)
                ps = CA.ClimaAtmosParameters(
                    td;
                    microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                    implicit_microphysics = true,
                )
                log_path = joinpath(tmpdir, "param_log.toml")
                @test isnothing(
                    CP.log_parameter_information(td, log_path; strict = true),
                )
                log_txt = read(log_path, String)
                for k in (
                    "snow_autoconversion_temp_slope",
                    "snow_autoconversion_temp_ref",
                    "snow_n0_temp_slope",
                    "snow_n0_temp_ref",
                    "snow_n0_ref",
                    "snow_n0_max",
                )
                    @test occursin(k, log_txt)
                end
                @test !isnothing(ps.microphysics_1m_params)
            end
        end
    end
end

@testset "Column snow velocities, graupel blend, flux overlap, 0 B allocs" begin
    function build_col(FT; turbconv, s11_slope, α_g = 0.0, β_sno = 0.0,
        flux_overlap = false)
        toml_text = """
        [snow_n0_temp_slope]
        value = $s11_slope
        type = "float"

        [snow_n0_max]
        value = 8.0e8
        type = "float"

        [snow_graupel_velocity_weight]
        value = $α_g
        type = "float"
        """
        if β_sno > 0
            toml_text *= """
            [sgs_snow_incloud_fraction]
            value = $β_sno
            type = "float"
            """
        end
        return mktempdir() do tmpdir
            path = joinpath(tmpdir, "trackB_col.toml")
            write(path, toml_text)
            cfg_dict = Dict{String, Any}(
                "FLOAT_TYPE" => string(FT),
                "config" => "column",
                "z_elem" => 12,
                "z_max" => 18000.0,
                "z_stretch" => false,
                "microphysics_model" => "1M",
                "snow_terminal_velocity" => "Chen2022",
                "rain_terminal_velocity" => "Chen2022",
                "cloud_ice_terminal_velocity" => "Chen2022",
                "cloud_model" =>
                    (β_sno > 0 || flux_overlap) ? "quadrature" : "grid_scale",
                "output_default_diagnostics" => false,
                "output_dir" => joinpath(tmpdir, "out"),
                "toml" => [path],
            )
            if flux_overlap
                cfg_dict["precip_overlap"] = "flux_ratio"
            end
            if turbconv
                cfg_dict["turbconv"] = "prognostic_edmfx"
                cfg_dict["prognostic_tke"] = true
            end
            cfg = CA.AtmosConfig(cfg_dict; job_id = "trackB_col_test")
            sim = CA.get_simulation(cfg)
            Y = sim.integrator.u
            p = sim.integrator.p
            ᶜz = Fields.coordinate_field(Y.c).z
            @. Y.c.ρq_sno = Y.c.ρ * FT(1.5e-4)
            @. Y.c.ρq_tot = max(Y.c.ρq_tot, Y.c.ρq_sno + Y.c.ρ * FT(1e-3))
            @. p.precomputed.ᶜT = FT(278) - FT(68) * (ᶜz / FT(18000))
            if turbconv
                @. Y.c.sgsʲs.:(1).ρa = FT(0.05) * Y.c.ρ
                @. Y.c.sgsʲs.:(1).q_sno = FT(2.0e-4)
                @. Y.c.sgsʲs.:(1).q_tot =
                    max(Y.c.sgsʲs.:(1).q_tot, FT(2e-3))
                @. p.precomputed.ᶜT⁰ = p.precomputed.ᶜT
                @. p.precomputed.ᶜTʲs.:(1) = p.precomputed.ᶜT + FT(2)
                @. p.precomputed.ᶜρʲs.:(1) = Y.c.ρ
            end
            if β_sno > 0 || flux_overlap
                @. p.precomputed.ᶜprecip_frac = FT(0.2)
                @. p.precomputed.ᶜcloud_fraction = FT(0.3)
            end
            return Y, p
        end
    end

    for FT in (Float32, Float64), turbconv in (false, true)
        # TempDependentSnowPDF alone and combined with graupel + shaft placement
        for (α_g, β_sno) in ((0.0, 0.0), (1.0, 0.8))
            Y0, p0 = build_col(FT; turbconv, s11_slope = 0.0, α_g, β_sno)
            Y1, p1 = build_col(FT; turbconv, s11_slope = 0.107, α_g, β_sno)
            _alloc_set_vel(Y0, p0)
            _alloc_set_vel(Y1, p1)
            @test _alloc_set_vel(Y0, p0) == 0
            @test _alloc_set_vel(Y1, p1) == 0

            # Cold anvil levels (T < 235 K) slow markedly under Field05 N0(T)
            T_vec = vec(parent(turbconv ? p1.precomputed.ᶜT⁰ : p1.precomputed.ᶜT))
            w0 = vec(parent(p0.precomputed.ᶜwₛ))
            w1 = vec(parent(p1.precomputed.ᶜwₛ))
            cold = findall(<(FT(235)), T_vec)
            @test !isempty(cold)
            @test all(zero(FT) < w1[i] < w0[i] for i in cold)
        end

        # FluxRatioPrecipOverlap flux scales with v_sno(T)
        Y0, p0 = build_col(
            FT; turbconv, s11_slope = 0.0, flux_overlap = true,
        )
        Y1, p1 = build_col(
            FT; turbconv, s11_slope = 0.107, flux_overlap = true,
        )
        ᶜF0_0 = copy(p0.scratch.ᶜtemp_scalar_4)
        ᶜF0_1 = copy(p1.scratch.ᶜtemp_scalar_4)
        CA._unweighted_env_precip_flux!(
            ᶜF0_0, Y0, p0, p0.atmos.microphysics_model,
            p0.atmos.turbconv_model, Y0.c.ρ,
        )
        CA._unweighted_env_precip_flux!(
            ᶜF0_1, Y1, p1, p1.atmos.microphysics_model,
            p1.atmos.turbconv_model, Y1.c.ρ,
        )
        T_vec = vec(parent(turbconv ? p1.precomputed.ᶜT⁰ : p1.precomputed.ᶜT))
        f0 = vec(parent(ᶜF0_0))
        f1 = vec(parent(ᶜF0_1))
        cold = findall(<(FT(235)), T_vec)
        @test all(isfinite, f1)
        @test all(zero(FT) < f1[i] < f0[i] for i in cold)
    end
end

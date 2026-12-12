#=
Unit tests for `WarmSnowDeposition`: uniform env+updraft warm-subfreezing
liquid-weighted snow vapor deposition attenuation and implicit Jacobian coupling.
=#

using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaParams as CP
import Thermodynamics as TD
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT
import CloudMicrophysics.Microphysics1M as CM1
import ClimaCore: Domains, Fields, Geometry, MatrixFields, Meshes, Spaces, Topologies
import ClimaCore.MatrixFields: @name

function _warm_sds_params(
    ::Type{FT};
    alpha_sup = nothing,
    T_cut = nothing,
    dT = nothing,
    q_ref = nothing,
    n_max_up = nothing,
    implicit_microphysics = true,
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
    if !isnothing(n_max_up)
        td.data["edmf_updraft_cloud_ice_number_max"] =
            Dict{String, Any}("value" => Float64(n_max_up), "type" => "float")
    end
    mp_model = CA.NonEquilibriumMicrophysics1M(;
        cloud_ice_formation = CMP.TemperatureDependentIceNumber(),
        snow_deposition_sublimation = CMP.DepositionAndSublimation(),
    )
    return CA.ClimaAtmosParameters(
        td;
        microphysics_model = mp_model,
        implicit_microphysics,
    )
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
    p_def = _warm_sds_params(FT; implicit_microphysics = false)
    p_off = _warm_sds_params(
        FT;
        alpha_sup = 0.0,
        T_cut = 260.0,
        dT = 2.0,
        q_ref = 1e-6,
        implicit_microphysics = false,
    )
    p_on = _warm_sds_params(
        FT;
        alpha_sup = 0.95,
        T_cut = 260.0,
        dT = 2.0,
        q_ref = 1e-6,
        implicit_microphysics = false,
    )
    p_up_def = _warm_sds_params(
        FT;
        n_max_up = 3.0e6,
        implicit_microphysics = false,
    )
    p_up_on = _warm_sds_params(
        FT;
        alpha_sup = 0.95,
        T_cut = 260.0,
        dT = 2.0,
        q_ref = 1e-6,
        n_max_up = 3.0e6,
        implicit_microphysics = false,
    )
    p_imp_def = _warm_sds_params(FT; implicit_microphysics = true)
    p_imp_up_def = _warm_sds_params(
        FT;
        n_max_up = 3.0e6,
        implicit_microphysics = true,
    )
    p_imp_up_off = _warm_sds_params(
        FT;
        alpha_sup = 0.0,
        T_cut = 260.0,
        dT = 2.0,
        q_ref = 1e-6,
        n_max_up = 3.0e6,
        implicit_microphysics = true,
    )
    p_imp_on = _warm_sds_params(
        FT;
        alpha_sup = 0.95,
        T_cut = 260.0,
        dT = 2.0,
        q_ref = 1e-6,
        implicit_microphysics = true,
    )
    p_imp_up = _warm_sds_params(
        FT;
        alpha_sup = 0.95,
        T_cut = 260.0,
        dT = 2.0,
        q_ref = 1e-6,
        n_max_up = 3.0e6,
        implicit_microphysics = true,
    )

    tps = CAP.thermodynamics_params(p_def)
    scheme = BMT.Microphysics1Moment()
    ρ = FT(1.0)
    w = FT(0.5)
    q_lcl = FT(1.2e-4)
    q_icl = FT(2.0e-5)
    q_rai = FT(0)
    q_sno = FT(8.0e-5)
    dt = FT(120)
    nsubs = 2

    @testset "1. Schema, type invariance, and 0-ULP default-OFF parity" begin
        @test CMP.process_field(CA.WarmSnowDeposition()) ===
              :snow_deposition_sublimation
        @test CMP.expected_process_params(CA.WarmSnowDeposition) ===
              (:alpha_sup, :T_cut, :dT, :q_ref)
        @test p_off.microphysics_1m_params === p_def.microphysics_1m_params
        @test p_off.microphysics_1m_implicit_params ===
              p_def.microphysics_1m_implicit_params
        @test p_off.microphysics_1m_updraft_params ===
              p_def.microphysics_1m_updraft_params
        @test p_off.microphysics_1m_implicit_updraft_params ===
              p_def.microphysics_1m_implicit_updraft_params
        @test p_imp_up_off.microphysics_1m_params ===
              p_imp_up_def.microphysics_1m_params
        @test p_imp_up_off.microphysics_1m_implicit_params ===
              p_imp_up_def.microphysics_1m_implicit_params
        @test p_imp_up_off.microphysics_1m_updraft_params ===
              p_imp_up_def.microphysics_1m_updraft_params
        @test p_imp_up_off.microphysics_1m_implicit_updraft_params ===
              p_imp_up_def.microphysics_1m_implicit_updraft_params

        # Uniform env + updraft activation while preserving updraft N_max_up
        @test p_on.microphysics_1m_params.processes.snow_deposition_sublimation ===
              CA.WarmSnowDeposition()
        @test p_on.microphysics_1m_updraft_params === p_on.microphysics_1m_params
        @test p_imp_on.microphysics_1m_implicit_params.processes.snow_deposition_sublimation ===
              CA.WarmSnowDeposition()
        @test p_imp_on.microphysics_1m_implicit_updraft_params ===
              p_imp_on.microphysics_1m_implicit_params
        @test p_up_on.microphysics_1m_updraft_params.processes.snow_deposition_sublimation ===
              CA.WarmSnowDeposition()
        @test p_up_on.microphysics_1m_updraft_params.process_params.cloud_ice_formation.N_max ===
              FT(3.0e6)
        @test p_imp_up.microphysics_1m_implicit_params.processes.snow_deposition_sublimation ===
              CA.WarmSnowDeposition()
        @test p_imp_up.microphysics_1m_implicit_updraft_params.processes.snow_deposition_sublimation ===
              CA.WarmSnowDeposition()
        @test isnothing(
            p_imp_up.microphysics_1m_updraft_params.processes.snow_deposition_sublimation,
        )
        @test p_imp_up.microphysics_1m_implicit_updraft_params.process_params.cloud_ice_formation.N_max ===
              FT(3.0e6)
        @test p_imp_up.microphysics_1m_implicit_params.process_params.cloud_ice_formation.N_max ===
              p_imp_def.microphysics_1m_implicit_params.process_params.cloud_ice_formation.N_max
        @test isbits(p_on.microphysics_1m_params)
        @test sizeof(p_on.microphysics_1m_params) == 0
        @test isbits(p_imp_up.microphysics_1m_implicit_updraft_params)
        @test sizeof(p_imp_up.microphysics_1m_implicit_updraft_params) == 0

        # AtmosModel type invariance: model struct type stays identical with C1 on/off
        grid = CA.ColumnGrid(FT; z_elem = 10, z_max = 4000.0)
        m_def = CA.AtmosModel(
            grid;
            params = p_def,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
        )
        m_on = CA.AtmosModel(
            grid;
            params = p_on,
            microphysics_model = CA.NonEquilibriumMicrophysics1M(),
        )
        @test Base.typename(typeof(m_on)) === Base.typename(typeof(m_def))
        @test typeof(m_on.water) === typeof(m_def.water)
        @test typeof(m_on.microphysics_model) === typeof(m_def.microphysics_model)
        @test all(
            f ->
                f === :params ||
                typeof(getfield(m_on, f)) === typeof(getfield(m_def, f)),
            fieldnames(CA.AtmosModel),
        )
        @test typeof(m_on.params) !== typeof(m_def.params)
        @test typeof(m_def.microphysics_model) ===
              typeof(CA.NonEquilibriumMicrophysics1M())
        @test typeof(m_on.microphysics_model) === typeof(m_def.microphysics_model)

        # Direct WarmSnowDeposition with alpha_sup == 0 must match
        # DepositionAndSublimation at 0-ULP across T = 262 K and T = 275 K in
        # both Instantaneous and LinearizedAverage modes (for BOTH env and updraft bundles).
        for mp_ref in (
            p_def.microphysics_1m_params,
            p_up_def.microphysics_1m_updraft_params,
            p_imp_up_def.microphysics_1m_implicit_updraft_params,
        )
            mp_direct_zero = _direct_warm_sds_zero_mp(mp_ref)
            for T in (FT(262), FT(275))
                q_sat_l = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
                for q_tot in (q_sat_l + q_lcl + q_icl + q_sno + FT(5e-4), FT(1e-4))
                    micro = (; q_tot, q_lcl, q_icl, q_rai, q_sno)
                    thermo = (; ρ, T)
                    r_dir = CM1.conv_q_sno_to_q_vap(
                        mp_direct_zero.processes.snow_deposition_sublimation,
                        mp_direct_zero,
                        tps,
                        micro,
                        thermo,
                    )
                    r_ref = CM1.conv_q_sno_to_q_vap(
                        mp_ref.processes.snow_deposition_sublimation,
                        mp_ref,
                        tps,
                        micro,
                        thermo,
                    )
                    @test r_dir === r_ref

                    for mode in (BMT.Instantaneous(), BMT.LinearizedAverage())
                        t_dir =
                            mode isa BMT.Instantaneous ?
                            BMT.bulk_microphysics_tendencies(
                                mode, scheme, mp_direct_zero, tps,
                                ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno,
                            ) :
                            BMT.bulk_microphysics_tendencies(
                                mode, scheme, mp_direct_zero, tps,
                                ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
                            )
                        t_ref =
                            mode isa BMT.Instantaneous ?
                            BMT.bulk_microphysics_tendencies(
                                mode, scheme, mp_ref, tps,
                                ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno,
                            ) :
                            BMT.bulk_microphysics_tendencies(
                                mode, scheme, mp_ref, tps,
                                ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
                            )
                        @test t_dir === t_ref
                    end
                end
            end
        end
    end

    @testset "2. Analytic scaling, sublimation preservation, T > T_freeze, and q_ref=0 edge" begin
        rtol = FT == Float32 ? FT(1e-5) : FT(1e-12)
        for (mp_ref, mp_act) in (
            (p_def.microphysics_1m_params, p_on.microphysics_1m_params),
            (
                p_up_def.microphysics_1m_updraft_params,
                p_up_on.microphysics_1m_updraft_params,
            ),
            (
                p_imp_up_def.microphysics_1m_implicit_updraft_params,
                p_imp_up.microphysics_1m_implicit_updraft_params,
            ),
        )
            for T in (FT(240), FT(260), FT(268))
                q_sat_l = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
                q_tot_sup = q_sat_l + q_lcl + q_icl + q_sno + FT(3e-4)
                micro_sup = (; q_tot = q_tot_sup, q_lcl, q_icl, q_rai, q_sno)
                thermo = (; ρ, T)
                rate_def = CM1.conv_q_sno_to_q_vap(
                    mp_ref.processes.snow_deposition_sublimation,
                    mp_ref,
                    tps,
                    micro_sup,
                    thermo,
                )
                rate_on = CM1.conv_q_sno_to_q_vap(
                    mp_act.processes.snow_deposition_sublimation,
                    mp_act,
                    tps,
                    micro_sup,
                    thermo,
                )
                @test rate_def > zero(FT)
                r_exp = _expected_r_warm_sds(FT, T, q_lcl, q_icl, 0.95, 260.0, 2.0, 1e-6)
                @test rate_on / rate_def ≈ r_exp rtol = rtol

                # Sublimation (subsaturated over ice) must remain 0-ULP unscaled
                q_tot_sub = q_lcl + q_icl + q_sno + FT(1e-5)
                micro_sub = (; q_tot = q_tot_sub, q_lcl, q_icl, q_rai, q_sno)
                sub_def = CM1.conv_q_sno_to_q_vap(
                    mp_ref.processes.snow_deposition_sublimation,
                    mp_ref,
                    tps,
                    micro_sub,
                    thermo,
                )
                sub_on = CM1.conv_q_sno_to_q_vap(
                    mp_act.processes.snow_deposition_sublimation,
                    mp_act,
                    tps,
                    micro_sub,
                    thermo,
                )
                @test sub_def < zero(FT)
                @test sub_on === sub_def
            end
        end

        # Warm T > T_freeze blocks deposition cleanly
        T_warm = FT(278)
        micro_warm = (; q_tot = FT(0.02), q_lcl, q_icl = FT(0), q_rai, q_sno)
        @test CM1._snow_deposition_blocked(
            p_on.microphysics_1m_params.processes.snow_deposition_sublimation,
            tps,
            micro_warm,
            (; ρ, T = T_warm),
        )
        @test CM1.conv_q_sno_to_q_vap(
            p_on.microphysics_1m_params.processes.snow_deposition_sublimation,
            p_on.microphysics_1m_params,
            tps,
            micro_warm,
            (; ρ, T = T_warm),
        ) <= zero(FT)

        # Edge guard: q_ref = 0 with q_lcl = q_icl = 0 must be finite and == 1
        p_qref0 = _warm_sds_params(
            FT;
            alpha_sup = 1.0,
            T_cut = 260.0,
            dT = 2.0,
            q_ref = 0.0,
            implicit_microphysics = false,
        )
        r_edge = @inferred CA._snow_dep_scale(
            p_qref0.microphysics_1m_params.processes.snow_deposition_sublimation,
            p_qref0.microphysics_1m_params,
            FT(265),
            zero(FT),
            zero(FT),
        )
        @test isfinite(r_edge) && r_edge === one(FT)
    end

    @testset "3. Inference and zero CPU allocations" begin
        for mp_chk in (
            p_on.microphysics_1m_params,
            p_up_on.microphysics_1m_updraft_params,
        )
            for T in (FT(245), FT(260), FT(265), FT(275))
                q_tot =
                    TD.q_vap_saturation(tps, T, ρ, TD.Liquid()) + q_lcl + q_sno + FT(3e-4)
                alloc_bmt = let mp = mp_chk, Tv = T, qt = q_tot
                    f() = BMT.bulk_microphysics_tendencies(
                        BMT.LinearizedAverage(), scheme, mp, tps,
                        ρ, Tv, w, qt, q_lcl, q_icl, q_rai, q_sno, dt, nsubs,
                    )
                    res = @inferred f()
                    @test isfinite(res.dq_sno_dt)
                    @allocated f()
                end
                @test alloc_bmt == 0
            end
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
                implicit_microphysics = true,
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
            @test ps.microphysics_1m_implicit_params.processes.snow_deposition_sublimation ===
                  CA.WarmSnowDeposition()
            @test ps.microphysics_1m_implicit_updraft_params.processes.snow_deposition_sublimation ===
                  CA.WarmSnowDeposition()
        end
    end

    @testset "5. Implicit Jacobian scaling and Newton nit=2 vs nit=30 convergence (env & updraft)" begin
        for (mp_i_def, mp_i) in (
            (
                p_imp_def.microphysics_1m_implicit_params,
                p_imp_on.microphysics_1m_implicit_params,
            ),
            (
                p_imp_up_def.microphysics_1m_implicit_updraft_params,
                p_imp_up.microphysics_1m_implicit_updraft_params,
            ),
        )
            T = FT(264)
            q_sat_l = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
            q_tot = q_sat_l + q_lcl + q_icl + q_sno + FT(3e-4)
            tend_pos = BMT.bulk_microphysics_tendencies(
                BMT.Instantaneous(), scheme, mp_i, tps,
                ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno,
            ).dq_sno_dt
            @test tend_pos > zero(FT)
            r_exp = _expected_r_warm_sds(FT, T, q_lcl, q_icl, 0.95, 260.0, 2.0, 1e-6)

            c_on = @inferred CA._implicit_mp_sno_vapor_coupling(
                mp_i, tend_pos, q_sno, tps, ρ, T, q_lcl, q_icl,
            )
            c_def = @inferred CA._implicit_mp_sno_vapor_coupling(
                mp_i_def, tend_pos, q_sno, tps, ρ, T, q_lcl, q_icl,
            )
            j_on = @inferred CA._implicit_mp_subl_dep_sno(
                mp_i, tend_pos, q_sno, tps, ρ, T, q_lcl, q_icl,
            )
            j_def = @inferred CA._implicit_mp_subl_dep_sno(
                mp_i_def, tend_pos, q_sno, tps, ρ, T, q_lcl, q_icl,
            )
            rtol = FT == Float32 ? FT(1e-5) : FT(1e-12)
            @test c_on / c_def ≈ r_exp rtol = rtol
            @test j_on === c_on
            @test j_def === c_def

            # Sublimation (tend < 0) Jacobian remains unscaled
            tend_neg = FT(-1e-6)
            @test CA._implicit_mp_sno_vapor_coupling(
                mp_i, tend_neg, q_sno, tps, ρ, T, q_lcl, q_icl,
            ) === CA._implicit_mp_sno_vapor_coupling(
                mp_i_def, tend_neg, q_sno, tps, ρ, T, q_lcl, q_icl,
            )
            @test CA._implicit_mp_subl_dep_sno(
                mp_i, tend_neg, q_sno, tps, ρ, T, q_lcl, q_icl,
            ) === CA._implicit_mp_subl_dep_sno(
                mp_i_def, tend_neg, q_sno, tps, ρ, T, q_lcl, q_icl,
            )

            # Single-column Newton fixed-point convergence (nit=2 vs nit=30) under
            # SO55_Open 850 hPa (267.65 K) and 700 hPa (261.65 K) mixed-phase states
            for (T_case, ρ_case, ql0, qi0, qs0) in (
                (FT(267.65), FT(1.05), FT(1.5e-4), FT(1.0e-5), FT(8.0e-5)),
                (FT(261.65), FT(0.90), FT(1.0e-4), FT(1.5e-5), FT(5.0e-5)),
            )
                qsl = TD.q_vap_saturation(tps, T_case, ρ_case, TD.Liquid())
                qt0 = qsl + ql0 + qi0 + qs0
                dtγ = FT(90)
                solve_sno(nit) = begin
                    qs = qs0;
                    qt = qt0
                    for _ in 1:nit
                        tend = BMT.bulk_microphysics_tendencies(
                            BMT.Instantaneous(), scheme, mp_i, tps,
                            ρ_case, T_case, zero(FT), qt, ql0, qi0, zero(FT), qs,
                        ).dq_sno_dt
                        R = qs - qs0 - dtγ * tend
                        dR =
                            one(FT) -
                            dtγ * CA._implicit_mp_subl_dep_sno(
                                mp_i, tend, max(qs, FT(1e-12)), tps, ρ_case, T_case,
                                ql0, qi0,
                            )
                        qs = max(zero(FT), qs - R / dR)
                    end
                    return qs
                end
                qs_2 = solve_sno(2)
                qs_6 = solve_sno(6)
                qs_30 = solve_sno(30)
                @test abs(qs_2 - qs_30) / max(qs_30, FT(1e-8)) <= FT(0.02)
                @test abs(qs_6 - qs_30) / max(qs_30, FT(1e-8)) <= FT(1e-4)
            end
        end
    end

    @testset "Composition with UpdraftColdSnowAutoconversion and type isolation ($FT)" for FT in
                                                                                           (
        Float32,
        Float64,
    )
        mp_model = CA.NonEquilibriumMicrophysics1M(;
            cloud_ice_formation = CMP.TemperatureDependentIceNumber(),
            snow_autoconversion = CMP.NoSupersaturation(),
            snow_deposition_sublimation = CMP.DepositionAndSublimation(),
        )
        build_ps = function (kv::NamedTuple; implicit_microphysics = true)
            td = CP.create_toml_dict(FT)
            for (k, v) in pairs(kv)
                td.data[string(k)] =
                    Dict{String, Any}("value" => Float64(v), "type" => "float")
            end
            return CA.ClimaAtmosParameters(
                td;
                microphysics_model = mp_model,
                implicit_microphysics,
            ),
            td
        end

        # Simultaneous composition (implicit=true and implicit=false, where the
        # explicit updraft bundle has both UpdraftColdSnowAutoconversion and
        # WarmSnowDeposition on the same Microphysics1MParams instance).
        for impl in (true, false)
            ps_both, td_both = build_ps(
                (;
                    edmf_updraft_cold_snow_acnv_sup = 0.85,
                    edmf_updraft_cold_snow_acnv_T_anv = 240.0,
                    edmf_updraft_cold_snow_acnv_dT = 3.0,
                    edmf_updraft_cloud_ice_number_max = 1.0e6,
                    sgs_warm_snow_dep_sup_alpha = 1.0,
                    sgs_warm_snow_dep_sup_T_cut = 260.0,
                    sgs_warm_snow_dep_sup_dT = 2.0,
                    sgs_warm_snow_dep_sup_q_ref = 1.0e-6,
                );
                implicit_microphysics = impl,
            )
            mp_env = ps_both.microphysics_1m_params
            mp_up = ps_both.microphysics_1m_updraft_params
            @test mp_up.processes.snow_autoconversion isa
                  CA.UpdraftColdSnowAutoconversion
            @test mp_up.process_params.snow_autoconversion.beta_anv === FT(0.85)
            @test mp_up.process_params.snow_autoconversion.T_anv === FT(240.0)
            @test mp_env.processes.snow_autoconversion isa CMP.NoSupersaturation
            if impl
                mp_i = ps_both.microphysics_1m_implicit_params
                mp_iu = ps_both.microphysics_1m_implicit_updraft_params
                @test isnothing(mp_up.processes.snow_deposition_sublimation)
                @test mp_i.processes.snow_deposition_sublimation isa
                      CA.WarmSnowDeposition
                @test mp_iu.processes.snow_deposition_sublimation isa
                      CA.WarmSnowDeposition
                @test mp_iu.process_params.cloud_ice_formation.N_max === FT(1.0e6)
                @test mp_iu.process_params.snow_deposition_sublimation.alpha_sup ===
                      FT(1.0)
            else
                @test mp_up.process_params.cloud_ice_formation.N_max === FT(1.0e6)
                @test mp_env.processes.snow_deposition_sublimation isa
                      CA.WarmSnowDeposition
                @test mp_up.processes.snow_deposition_sublimation isa
                      CA.WarmSnowDeposition
                @test mp_up.process_params.snow_deposition_sublimation.alpha_sup ===
                      FT(1.0)
            end
            mktempdir() do d
                CP.log_parameter_information(
                    td_both,
                    joinpath(d, "both_$(impl).toml");
                    strict = true,
                )
            end
        end

        # alpha_sup = 0 vs alpha_sup = 1 type-isolation check across the six
        # factorial autoconversion and snow-deposition parameter combinations.
        ps_def, _ = build_ps((;))
        ps_ctrl, _ = build_ps((;
            sgs_warm_snow_dep_sup_alpha = 0.0,
            sgs_env_autoconversion_depth_velocity = 0.0,
            sgs_env_autoconversion_temp_min = 273.15,
        ))
        ps_sw1b, _ = build_ps((;
            sgs_warm_snow_dep_sup_alpha = 0.0,
            sgs_env_autoconversion_depth_velocity = 1.5,
            sgs_env_autoconversion_lwp_min = 0.08,
            sgs_env_autoconversion_temp_min = 273.15,
        ))
        ps_sw1sm, _ = build_ps((;
            sgs_warm_snow_dep_sup_alpha = 0.0,
            sgs_env_autoconversion_depth_velocity = 1.5,
            sgs_env_autoconversion_lwp_min = 0.08,
            sgs_env_autoconversion_temp_min = 0.0,
        ))
        ps_5d2, _ = build_ps((;
            sgs_warm_snow_dep_sup_alpha = 1.0,
            sgs_warm_snow_dep_sup_T_cut = 260.0,
            sgs_warm_snow_dep_sup_dT = 2.0,
            sgs_warm_snow_dep_sup_q_ref = 1.0e-6,
            sgs_env_autoconversion_depth_velocity = 0.0,
        ))
        ps_5d2_sw1b, _ = build_ps((;
            sgs_warm_snow_dep_sup_alpha = 1.0,
            sgs_warm_snow_dep_sup_T_cut = 260.0,
            sgs_warm_snow_dep_sup_dT = 2.0,
            sgs_warm_snow_dep_sup_q_ref = 1.0e-6,
            sgs_env_autoconversion_depth_velocity = 1.5,
            sgs_env_autoconversion_lwp_min = 0.08,
            sgs_env_autoconversion_temp_min = 273.15,
        ))
        ps_5d2_sw1sm, _ = build_ps((;
            sgs_warm_snow_dep_sup_alpha = 1.0,
            sgs_warm_snow_dep_sup_T_cut = 260.0,
            sgs_warm_snow_dep_sup_dT = 2.0,
            sgs_warm_snow_dep_sup_q_ref = 1.0e-6,
            sgs_env_autoconversion_depth_velocity = 1.5,
            sgs_env_autoconversion_lwp_min = 0.08,
            sgs_env_autoconversion_temp_min = 0.0,
        ))
        @test ps_ctrl === ps_def
        @test typeof(ps_ctrl) === typeof(ps_sw1b) === typeof(ps_sw1sm)
        @test typeof(ps_5d2) === typeof(ps_5d2_sw1b) === typeof(ps_5d2_sw1sm)
        @test typeof(ps_ctrl) !== typeof(ps_5d2)
    end
end

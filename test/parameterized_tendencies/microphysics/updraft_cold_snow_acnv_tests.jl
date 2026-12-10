#=
Unit tests for `UpdraftColdSnowAutoconversion`: updraft-only monotonic
cold-anvil cloud-ice to snow autoconversion suppression.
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

const ACNV_KEYS = (
    sup = "edmf_updraft_cold_snow_acnv_sup",
    T_anv = "edmf_updraft_cold_snow_acnv_T_anv",
    dT = "edmf_updraft_cold_snow_acnv_dT",
)

function _acnv_params(
    ::Type{FT};
    implicit_microphysics = false,
    n_max_up = 3.0e6,
    ice_snow_slope = 0.0806,
    kw...,
) where {FT}
    td = CP.create_toml_dict(FT)
    setv!(k, v) = (td.data[k] = Dict{String, Any}("value" => Float64(v), "type" => "float"))
    setv!("edmf_updraft_cloud_ice_number_max", n_max_up)
    setv!("cloud_ice_snow_collision_efficiency_temp_slope", ice_snow_slope)
    for (name, v) in pairs(kw)
        setv!(ACNV_KEYS[name], v)
    end
    mp_model = CA.NonEquilibriumMicrophysics1M(;
        cloud_ice_formation = CMP.TemperatureDependentIceNumber(),
    )
    return CA.ClimaAtmosParameters(td; microphysics_model = mp_model, implicit_microphysics)
end

function _r_ref(::Type{FT}, T, β, T_anv, dT) where {FT}
    g_cold = 1 / (1 + exp(clamp((Float64(T) - T_anv) / dT, -20, 20)))
    return FT(clamp(1 - β * g_cold, 0, 1))
end

@testset "UpdraftColdSnowAutoconversion: $FT" for FT in (Float32, Float64)
    p_def = _acnv_params(FT)
    p_zero = _acnv_params(FT; sup = 0.0, T_anv = 242.0, dT = 3.0)
    p_on = _acnv_params(FT; sup = 0.75, T_anv = 242.0, dT = 3.0)
    tps = CAP.thermodynamics_params(p_def)
    rtol = FT == Float32 ? 1e-5 : 1e-12

    @testset "1. Default-off 0-ULP custody and bundle isolation" begin
        @test p_zero === p_def || typeof(p_zero) === typeof(p_def)
        for f in (
            :microphysics_1m_params,
            :microphysics_1m_implicit_params,
            :microphysics_1m_updraft_params,
            :microphysics_1m_implicit_updraft_params,
        )
            @test getfield(p_zero, f) == getfield(p_def, f)
            @test typeof(getfield(p_zero, f)) === typeof(getfield(p_def, f))
        end
        @test p_def.microphysics_1m_updraft_params.processes.snow_autoconversion ===
              CMP.NoSupersaturation()
        # Active: only the explicit updraft bundle changes.
        @test p_on.microphysics_1m_params == p_def.microphysics_1m_params
        @test p_on.microphysics_1m_params.processes.snow_autoconversion ===
              CMP.NoSupersaturation()
        @test p_on.microphysics_1m_updraft_params.processes.snow_autoconversion ===
              CA.UpdraftColdSnowAutoconversion()
        @test typeof(p_on) !== typeof(p_def)
        mp_up = p_on.microphysics_1m_updraft_params
        mp_up_def = p_def.microphysics_1m_updraft_params
        # ColdIceSnowAccretion and the updraft N_max are preserved.
        @test mp_up.processes.cloud_ice_snow_accretion === CA.ColdIceSnowAccretion()
        @test mp_up.process_params.cloud_ice_formation.N_max == FT(3.0e6)
        @test mp_up.process_params.cloud_ice_formation ==
              mp_up_def.process_params.cloud_ice_formation
        @test mp_up.process_params.cloud_ice_snow_accretion ==
              mp_up_def.process_params.cloud_ice_snow_accretion
        for name in propertynames(mp_up.process_params)
            name === :snow_autoconversion && continue
            @test getproperty(mp_up.process_params, name) ==
                  getproperty(mp_up_def.process_params, name)
        end
        pp = mp_up.process_params.snow_autoconversion
        pp0 = mp_up_def.process_params.snow_autoconversion
        @test (pp.τ, pp.q_threshold, pp.k) == (pp0.τ, pp0.q_threshold, pp0.k)
        @test (pp.beta_anv, pp.T_anv, pp.dT_anv) == (FT(0.75), FT(242), FT(3))
        # Implicit bundles carry no snow autoconversion and stay untouched.
        p_imp_def = _acnv_params(FT; implicit_microphysics = true)
        p_imp_on = _acnv_params(FT; implicit_microphysics = true, sup = 0.75)
        @test p_imp_on.microphysics_1m_implicit_updraft_params ==
              p_imp_def.microphysics_1m_implicit_updraft_params
        @test p_imp_on.microphysics_1m_updraft_params.processes.snow_autoconversion ===
              CA.UpdraftColdSnowAutoconversion()
    end

    @testset "2. Analytic r_anv(T) and monotonic rate scaling" begin
        mp0 = p_def.microphysics_1m_updraft_params
        q_icl = FT(5e-5)
        ρ = FT(0.4)
        for T in (195, 204, 227, 242, 260, 273)
            mp = p_on.microphysics_1m_updraft_params
            micro = (;
                q_tot = FT(1e-4),
                q_lcl = zero(FT),
                q_icl,
                q_rai = zero(FT),
                q_sno = FT(1e-5),
            )
            thermo = (; ρ, T = FT(T))
            r_exp = _r_ref(FT, T, 0.75, 242.0, 3.0)
            r = CA.updraft_cold_snow_acnv_scale(
                FT(T),
                FT(0.75),
                FT(242),
                FT(3),
            )
            @test r ≈ r_exp rtol = rtol
            @test zero(FT) <= r <= one(FT)
            rate = CM1.conv_q_icl_to_q_sno(
                mp.processes.snow_autoconversion,
                mp,
                tps,
                micro,
                thermo,
            )
            rate0 = CM1.conv_q_icl_to_q_sno(
                mp0.processes.snow_autoconversion,
                mp0,
                tps,
                micro,
                thermo,
            )
            @test rate0 > 0
            @test rate ≈ r_exp * rate0 rtol = 10 * rtol
        end
        # Monotonic law: r_anv non-increasing as T falls; warm updrafts untouched.
        Ts = FT.(190:1:280)
        rs = [CA.updraft_cold_snow_acnv_scale(T, FT(0.75), FT(242), FT(3)) for T in Ts]
        @test all(diff(rs) .>= 0)
        @test CA.updraft_cold_snow_acnv_scale(FT(273.15), FT(0.75), FT(242), FT(3)) >
              one(FT) - FT(1e-4)
        @test CA.updraft_cold_snow_acnv_scale(FT(200), FT(0.75), FT(242), FT(3)) ≈
              FT(0.25) rtol = 1e-4
        # Mass conservation of the bulk tendency: snow gains what cloud ice loses
        # through autoconversion (all other processes identical between bundles).
        scheme = BMT.Microphysics1Moment()
        for T in (FT(220), FT(235), FT(250))
            mp = p_on.microphysics_1m_updraft_params
            q_tot = FT(2e-4)
            t_on = BMT.bulk_microphysics_tendencies(
                BMT.Instantaneous(), scheme, mp, tps, ρ, T, FT(0.5),
                q_tot, zero(FT), q_icl, zero(FT), FT(1e-5),
            )
            t_def = BMT.bulk_microphysics_tendencies(
                BMT.Instantaneous(), scheme, mp0, tps, ρ, T, FT(0.5),
                q_tot, zero(FT), q_icl, zero(FT), FT(1e-5),
            )
            micro = (; q_tot, q_lcl = zero(FT), q_icl, q_rai = zero(FT), q_sno = FT(1e-5))
            thermo = (; ρ, T)
            Δacnv =
                CM1.conv_q_icl_to_q_sno(
                    mp.processes.snow_autoconversion,
                    mp,
                    tps,
                    micro,
                    thermo,
                ) -
                CM1.conv_q_icl_to_q_sno(
                    mp0.processes.snow_autoconversion,
                    mp0,
                    tps,
                    micro,
                    thermo,
                )
            @test Δacnv < 0
            @test t_on.dq_icl_dt - t_def.dq_icl_dt ≈ -Δacnv rtol = 1e-3
            @test t_on.dq_sno_dt - t_def.dq_sno_dt ≈ Δacnv rtol = 1e-3
            @test (t_on.dq_icl_dt + t_on.dq_sno_dt) - (t_def.dq_icl_dt + t_def.dq_sno_dt) ≈
                  0 atol =
                10 * eps(FT) * abs(Δacnv) + floatmin(FT)
        end
    end

    @testset "3. Inference and zero allocations" begin
        mp = p_on.microphysics_1m_updraft_params
        micro = (;
            q_tot = FT(1e-4),
            q_lcl = zero(FT),
            q_icl = FT(5e-5),
            q_rai = zero(FT),
            q_sno = FT(1e-5),
        )
        thermo = (; ρ = FT(0.4), T = FT(227))
        opt = mp.processes.snow_autoconversion
        @inferred CM1.conv_q_icl_to_q_sno(opt, mp, tps, micro, thermo)
        @inferred CA.updraft_cold_snow_acnv_scale(
            FT(227),
            FT(0.75),
            FT(242),
            FT(3),
        )
        f() = CM1.conv_q_icl_to_q_sno(opt, mp, tps, micro, thermo)
        f()
        @test (@allocated f()) == 0
        g() = BMT.bulk_microphysics_tendencies(
            BMT.LinearizedAverage(), BMT.Microphysics1Moment(), mp, tps,
            FT(0.4), FT(227), FT(0.5), FT(1e-4), zero(FT), FT(5e-5), zero(FT), FT(1e-5),
            FT(120), 2,
        )
        res = @inferred g()
        @test isfinite(res.dq_sno_dt)
        @test (@allocated g()) == 0
    end

    @testset "4. Validation bounds and strict_params" begin
        @test_throws ArgumentError _acnv_params(FT; sup = -0.01)
        @test_throws ArgumentError _acnv_params(FT; sup = 0.96)
        @test_throws ArgumentError _acnv_params(FT; sup = 1.0)
        @test_throws ArgumentError _acnv_params(FT; sup = NaN)
        @test_throws ArgumentError _acnv_params(FT; T_anv = 0.0)
        @test_throws ArgumentError _acnv_params(FT; dT = 0.0)
        for (tag, vals) in (
            ("zero", (0.0, 242.0, 3.0)),
            ("active", (0.75, 242.0, 3.0)),
        )
            mktempdir() do dir
                path = joinpath(dir, "acnv.toml")
                open(path, "w") do io
                    for (k, v) in zip(values(ACNV_KEYS), vals)
                        println(io, "[$k]\nvalue = $v\ntype = \"float\"\n")
                    end
                end
                td = CP.create_toml_dict(FT; override_file = path)
                ps = CA.ClimaAtmosParameters(
                    td;
                    microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                    implicit_microphysics = true,
                )
                log_path = joinpath(dir, "log_$tag.toml")
                CP.log_parameter_information(td, log_path; strict = true)
                log_txt = read(log_path, String)
                @test all(k -> occursin(k, log_txt), values(ACNV_KEYS))
                @test (
                    ps.microphysics_1m_updraft_params.processes.snow_autoconversion ===
                    CA.UpdraftColdSnowAutoconversion()
                ) == (tag == "active")
            end
        end
    end
end

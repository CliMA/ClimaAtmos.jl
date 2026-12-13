#=
Unit tests for updraft-only `edmf_updraft_cloud_ice_number_max`.
=#

using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaParams as CP
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

include("../test_helpers.jl")

column(f) = vec(Array(parent(f)))

@testset "EDMFX updraft-only edmf_updraft_cloud_ice_number_max" begin
    @testset "Parameters and validation" begin
        for FT in (Float32, Float64)
            tc0 = CA.TurbulenceConvectionParameters(FT)
            @test CAP.edmf_updraft_cloud_ice_number_max(tc0) === FT(0)

            tc_up = CA.TurbulenceConvectionParameters(
                FT,
                (; edmf_updraft_cloud_ice_number_max = FT(1.0e7)),
            )
            @test CAP.edmf_updraft_cloud_ice_number_max(tc_up) === FT(1.0e7)
            if CP.CLIMA_PARAMS_MODE == "bits"
                @test typeof(tc0) === typeof(tc_up)
            else
                @test Base.issingletontype(typeof(tc0))
                @test Base.issingletontype(typeof(tc_up))
            end

            @test_throws ArgumentError CA.TurbulenceConvectionParameters(
                FT,
                (; edmf_updraft_cloud_ice_number_max = FT(-1)),
            )
            @test_throws ArgumentError CA.TurbulenceConvectionParameters(
                FT,
                (; edmf_updraft_cloud_ice_number_max = FT(NaN)),
            )
        end
    end

    function build_cold_updraft_edmf(
        n_max_up::Float64;
        ft_str::String = "Float64",
    )
        toml_path = tempname() * ".toml"
        write(
            toml_path,
            """
            [cloud_ice_number_temperature_fit_prefactor]
            value = 3000.0
            type = "float"

            [cloud_ice_number_max]
            value = 2.4e5
            type = "float"

            [edmf_updraft_cloud_ice_number_max]
            value = $(n_max_up)
            type = "float"
            """,
        )
        cfg = CA.AtmosConfig(
            Dict{String, Any}(
                "initial_condition" => "TRMM_LBA",
                "FLOAT_TYPE" => ft_str,
                "config" => "column",
                "turbconv" => "prognostic_edmfx",
                "edmfx_entr_model" => "Generalized",
                "edmfx_detr_model" => "Generalized",
                "edmfx_sgs_mass_flux" => true,
                "edmfx_sgs_diffusive_flux" => true,
                "edmfx_nh_pressure" => true,
                "prognostic_tke" => true,
                "microphysics_model" => "1M",
                "cloud_ice_formation" => "TemperatureDependentIceNumber",
                "z_max" => 15000.0,
                "z_elem" => 30,
                "z_stretch" => false,
                "dt" => "180secs",
                "t_end" => "360secs",
                "output_default_diagnostics" => false,
                "output_dir" => mktempdir(),
                "toml" => [toml_path],
            );
            job_id = "w4j_updraft_nmax_$(ft_str)_$(round(Int, n_max_up))",
        )
        try
            return generate_test_simulation(cfg)
        finally
            rm(toml_path; force = true)
        end
    end

    @noinline function _alloc_coupled_mp!(Y, p, dt; skip_updraft_cloud_formation = false)
        @allocated CA.step_coupled_microphysics_sedimentation!(
            Y,
            p,
            dt;
            skip_updraft_cloud_formation,
        )
    end
    @noinline function _alloc_edmf_step!(Y, p, t, dt)
        @allocated CA.step_edmf_and_env_turbulence!(
            Y,
            p,
            t,
            dt;
            couple_updraft_condensation = true,
        )
    end

    function populate_cold_anvil!(sim)
        Y, p = sim.Y, sim.p
        FT = eltype(Y)
        sgsʲ = Y.c.sgsʲs.:(1)
        @. Y.c.ρtke = FT(0.5) * Y.c.ρ
        @. Y.c.ρq_lcl = FT(0)
        @. Y.c.ρq_icl = Y.c.ρ * FT(5e-5)
        @. Y.c.ρq_rai = FT(0)
        @. Y.c.ρq_sno = FT(0)
        @. Y.c.ρq_tot = Y.c.ρ * FT(8e-4)
        @. sgsʲ.ρa = Y.c.ρ * FT(0.08)
        @. sgsʲ.q_lcl = FT(0)
        @. sgsʲ.q_icl = FT(5e-5)
        @. sgsʲ.q_rai = FT(0)
        @. sgsʲ.q_sno = FT(0)
        @. sgsʲ.q_tot = FT(8e-4)
        CA.set_precomputed_quantities!(Y, p, sim.simulation.integrator.t)
        @. sgsʲ.mse = p.precomputed.ᶜh_tot - p.precomputed.ᶜK
        CA.set_precomputed_quantities!(Y, p, sim.simulation.integrator.t)
        return nothing
    end

    sim_off = build_cold_updraft_edmf(0.0; ft_str = "Float64")
    sim_eq = build_cold_updraft_edmf(2.4e5; ft_str = "Float64")
    sim_on = build_cold_updraft_edmf(1.0e7; ft_str = "Float64")
    sim_eq.Y .= sim_off.Y
    sim_on.Y .= sim_off.Y
    for s in (sim_off, sim_eq, sim_on)
        populate_cold_anvil!(s)
    end

    @test CAP.microphysics_1m_updraft_params(sim_off.p.params) ===
          CAP.microphysics_1m_params(sim_off.p.params)
    @test CAP.microphysics_1m_updraft_params(sim_eq.p.params) ===
          CAP.microphysics_1m_params(sim_eq.p.params)
    @test CAP.microphysics_1m_params(sim_on.p.params) ===
          CAP.microphysics_1m_params(sim_off.p.params)

    T_col = column(sim_off.p.precomputed.ᶜTʲs.:(1))
    # N_ice(T) hits 1e7 m^-3 below ~231.5 K (and 2.4e5 below 245.7 K).
    cold_idx = findall(T -> T < 230.0, T_col)
    @test !isempty(cold_idx)

    # Online mp1mup_* diagnostics parity (updraft uses N_max_up; env 0-ULP).
    diag_up_off = column(
        copy(
            CA.Diagnostics.compute_mp1m_source_updraft(
                sim_off.Y,
                sim_off.p,
                Val(:dq_icl_dt),
            ),
        ),
    )
    diag_up_eq = column(
        copy(
            CA.Diagnostics.compute_mp1m_source_updraft(
                sim_eq.Y,
                sim_eq.p,
                Val(:dq_icl_dt),
            ),
        ),
    )
    diag_up_on = column(
        copy(
            CA.Diagnostics.compute_mp1m_source_updraft(
                sim_on.Y,
                sim_on.p,
                Val(:dq_icl_dt),
            ),
        ),
    )
    diag_en_off = column(
        copy(
            CA.Diagnostics.compute_mp1m_source_env(
                sim_off.Y,
                sim_off.p,
                Val(:dq_icl_dt),
            ),
        ),
    )
    diag_en_on = column(
        copy(
            CA.Diagnostics.compute_mp1m_source_env(
                sim_on.Y,
                sim_on.p,
                Val(:dq_icl_dt),
            ),
        ),
    )
    @test diag_up_eq == diag_up_off
    @test diag_en_on == diag_en_off

    active_cold = filter(i -> abs(diag_up_off[i]) > 1e-12, cold_idx)
    @test !isempty(active_cold)
    expected_speedup = (1.0e7 / 2.4e5)^(2 / 3)
    @test all(
        i -> abs(diag_up_on[i]) > abs(diag_up_off[i]),
        active_cold,
    )

    # Beres latent-heating updraft parity (non_orographic_gravity_wave.jl).
    k0 = active_cold[1]
    thp = CAP.thermodynamics_params(sim_on.p.params)
    ρ_k = column(sim_on.p.precomputed.ᶜρʲs.:(1))[k0]
    T_k = T_col[k0]
    qtot_k =
        column(copy(CA.ᶜdraft_thermo_tuples(sim_on.Y, sim_on.p).ᶜq_tot_nonnegʲs.:(1)))[k0]
    qicl_k = column(sim_on.Y.c.sgsʲs.:(1).q_icl)[k0]
    q_lat_off = CA._beres_latent_heating(
        CAP.microphysics_1m_updraft_params(sim_off.p.params),
        thp,
        ρ_k,
        T_k,
        0.0,
        qtot_k,
        0.0,
        qicl_k,
        0.0,
        0.0,
    )
    q_lat_on = CA._beres_latent_heating(
        CAP.microphysics_1m_updraft_params(sim_on.p.params),
        thp,
        ρ_k,
        T_k,
        0.0,
        qtot_k,
        0.0,
        qicl_k,
        0.0,
        0.0,
    )
    @test isapprox(q_lat_on / q_lat_off, expected_speedup; rtol = 1e-6)

    # Active coupled-sweep wiring (step_coupled_microphysics_sedimentation!)
    # and coupled updraft condensation (step_edmf_and_env_turbulence!).
    Y_sw_off = deepcopy(sim_off.Y)
    Y_sw_eq = deepcopy(sim_eq.Y)
    Y_sw_on = deepcopy(sim_on.Y)
    p_sw_off = deepcopy(sim_off.p)
    p_sw_eq = deepcopy(sim_eq.p)
    p_sw_on = deepcopy(sim_on.p)
    CA.step_coupled_microphysics_sedimentation!(
        Y_sw_off, p_sw_off, 60.0; skip_updraft_cloud_formation = false,
    )
    CA.step_coupled_microphysics_sedimentation!(
        Y_sw_eq, p_sw_eq, 60.0; skip_updraft_cloud_formation = false,
    )
    CA.step_coupled_microphysics_sedimentation!(
        Y_sw_on, p_sw_on, 60.0; skip_updraft_cloud_formation = false,
    )
    @test Array(parent(Y_sw_eq.c)) == Array(parent(Y_sw_off.c))
    @test any(
        i ->
            column(Y_sw_on.c.sgsʲs.:(1).q_icl)[i] !=
            column(Y_sw_off.c.sgsʲs.:(1).q_icl)[i], active_cold)

    Y_ed_off = deepcopy(sim_off.Y)
    Y_ed_eq = deepcopy(sim_eq.Y)
    Y_ed_on = deepcopy(sim_on.Y)
    p_ed_off = deepcopy(sim_off.p)
    p_ed_eq = deepcopy(sim_eq.p)
    p_ed_on = deepcopy(sim_on.p)
    t0 = sim_off.simulation.integrator.t
    CA.step_edmf_and_env_turbulence!(
        Y_ed_off, p_ed_off, t0, 60.0; couple_updraft_condensation = true,
    )
    CA.step_edmf_and_env_turbulence!(
        Y_ed_eq, p_ed_eq, t0, 60.0; couple_updraft_condensation = true,
    )
    CA.step_edmf_and_env_turbulence!(
        Y_ed_on, p_ed_on, t0, 60.0; couple_updraft_condensation = true,
    )
    @test Array(parent(Y_ed_eq.c)) == Array(parent(Y_ed_off.c))
    @test any(
        i ->
            column(Y_ed_on.c.sgsʲs.:(1).q_icl)[i] !=
            column(Y_ed_off.c.sgsʲs.:(1).q_icl)[i], active_cold)

    # Zero-allocation sentinels in Float64 and Float32.
    if Base.JLOptions().check_bounds != 1
        _alloc_coupled_mp!(Y_sw_on, p_sw_on, 60.0; skip_updraft_cloud_formation = true)
        @test _alloc_coupled_mp!(
            Y_sw_on, p_sw_on, 60.0; skip_updraft_cloud_formation = true,
        ) == 0
        _alloc_edmf_step!(Y_ed_on, p_ed_on, t0, 60.0)
        @test _alloc_edmf_step!(Y_ed_on, p_ed_on, t0, 60.0) == 0

        sim_f32 = build_cold_updraft_edmf(1.0e7; ft_str = "Float32")
        populate_cold_anvil!(sim_f32)
        _alloc_coupled_mp!(
            sim_f32.Y, sim_f32.p, 60.0f0; skip_updraft_cloud_formation = true,
        )
        @test _alloc_coupled_mp!(
            sim_f32.Y, sim_f32.p, 60.0f0; skip_updraft_cloud_formation = true,
        ) == 0
        _alloc_edmf_step!(sim_f32.Y, sim_f32.p, sim_f32.simulation.integrator.t, 60.0f0)
        @test _alloc_edmf_step!(
            sim_f32.Y, sim_f32.p, sim_f32.simulation.integrator.t, 60.0f0,
        ) == 0
    end
end

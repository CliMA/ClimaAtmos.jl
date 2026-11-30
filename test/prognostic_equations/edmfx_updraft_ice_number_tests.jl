#=
Unit tests for updraft-only `edmf_updraft_cloud_ice_number_max` (Track 4J2).

Relocated from `edmfx_implicit_stage_tracer_predictor_tests.jl` (removed in
#4983) and updated for the #4983/#5024 implicit-stage and coupled-water
Jacobian layout.
=#

using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore.MatrixFields: @name

include("../test_helpers.jl")

column(f) = vec(Array(parent(f)))

@testset "EDMFX updraft-only edmf_updraft_cloud_ice_number_max (Track 4J)" begin
    function build_cold_updraft_edmf(
        n_max_up::Float64;
        ft_str::String = "Float64",
        is_implicit::Bool = true,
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
                "implicit_diffusion" => true,
                "prognostic_tke" => true,
                "microphysics_model" => "1M",
                "cloud_ice_formation" => "TemperatureDependentIceNumber",
                "implicit_microphysics" => is_implicit,
                "z_max" => 15000.0,
                "z_elem" => 30,
                "z_stretch" => false,
                "dt" => "180secs",
                "t_end" => "360secs",
                "ode_algo" => "ARS222",
                "output_default_diagnostics" => false,
                "toml" => [toml_path],
            );
            job_id = "w4j_updraft_nmax_$(ft_str)_$(is_implicit)_$(round(Int, n_max_up))",
        )
        try
            return generate_test_simulation(cfg)
        finally
            rm(toml_path; force = true)
        end
    end

    @noinline function _alloc_update_implicit_1m!(Y, p)
        @allocated CA.update_implicit_1m_tendency!(
            Y,
            p,
            p.atmos.microphysics_model,
            p.atmos.turbconv_model,
        )
    end
    @noinline function _alloc_set_updraft_1m!(Y, p)
        @allocated CA.set_updraft_microphysics_tendency_cache!(
            Y,
            p,
            p.atmos.microphysics_model,
            p.atmos.turbconv_model,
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

    # Implicit path (Float64): tendencies, Jacobian, FD, diagnostics, Beres.
    sim_off = build_cold_updraft_edmf(0.0; ft_str = "Float64", is_implicit = true)
    sim_eq = build_cold_updraft_edmf(2.4e5; ft_str = "Float64", is_implicit = true)
    sim_on = build_cold_updraft_edmf(1.0e7; ft_str = "Float64", is_implicit = true)
    sim_eq.Y .= sim_off.Y
    sim_on.Y .= sim_off.Y
    FT = Float64
    dtγ = FT(60)
    for s in (sim_off, sim_eq, sim_on)
        populate_cold_anvil!(s)
        CA.set_updraft_microphysics_tendency_cache!(
            s.Y,
            s.p,
            s.p.atmos.microphysics_model,
            s.p.atmos.turbconv_model,
        )
        CA.update_implicit_1m_tendency!(
            s.Y,
            s.p,
            s.p.atmos.microphysics_model,
            s.p.atmos.turbconv_model,
        )
    end

    T_col = column(sim_off.p.precomputed.ᶜTʲs.:(1))
    # N_ice(T) hits 1e7 m^-3 below ~231.5 K (and 2.4e5 below 245.7 K).
    cold_idx = findall(T -> T < 230.0, T_col)
    @test !isempty(cold_idx)

    # Default (0) and equal-to-base (2.4e5) match bit-for-bit.
    t_up_off = column(sim_off.p.precomputed.ᶜmp_tendency_implicitʲs.:(1).dq_icl_dt)
    t_up_eq = column(sim_eq.p.precomputed.ᶜmp_tendency_implicitʲs.:(1).dq_icl_dt)
    t_up_on = column(sim_on.p.precomputed.ᶜmp_tendency_implicitʲs.:(1).dq_icl_dt)
    t_en_off = column(sim_off.p.precomputed.ᶜmp_tendency_implicit⁰.dq_icl_dt)
    t_en_on = column(sim_on.p.precomputed.ᶜmp_tendency_implicit⁰.dq_icl_dt)
    @test t_up_eq == t_up_off
    # Environment is 0-ULP unchanged even at T < 240 K.
    @test t_en_on == t_en_off

    active_cold = filter(i -> abs(t_up_off[i]) > 1e-12, cold_idx)
    @test !isempty(active_cold)
    expected_speedup = (1.0e7 / 2.4e5)^(2 / 3)
    @test all(
        i -> isapprox(
            t_up_on[i] / t_up_off[i],
            expected_speedup;
            rtol = 1e-10,
        ),
        active_cold,
    )

    # Exact Jacobian parity (grid-mean 0-ULP, updraft scaled, off-diag exact,
    # and finite-difference consistency at a cold active level).
    alg = CA.ManualSparseJacobian(; approximate_solve_iters = 1)
    jac_off = CA.jacobian_cache(alg, sim_off.Y, sim_off.p.atmos).matrix.matrix
    jac_on = CA.jacobian_cache(alg, sim_on.Y, sim_on.p.atmos).matrix.matrix
    for m in (jac_off, jac_on)
        for k in (
            (@name(c.ρq_icl), @name(c.ρq_icl)),
            (@name(c.ρq_icl), @name(c.ρq_tot)),
            (@name(c.sgsʲs.:(1).q_icl), @name(c.sgsʲs.:(1).q_icl)),
            (@name(c.sgsʲs.:(1).q_icl), @name(c.sgsʲs.:(1).q_tot)),
            (@name(c.ρq_icl), @name(c.sgsʲs.:(1).q_icl)),
            (@name(c.ρq_icl), @name(c.sgsʲs.:(1).q_tot)),
        )
            parent(m[k...]) .= 0
        end
    end
    CA.update_implicit_microphysics_jacobian!(jac_off, sim_off.Y, sim_off.p, dtγ)
    CA.update_implicit_microphysics_jacobian!(jac_on, sim_on.Y, sim_on.p, dtγ)

    d_gm_off =
        vec(sum(parent(jac_off[@name(c.ρq_icl), @name(c.ρq_icl)]); dims = 4))
    d_gm_on =
        vec(sum(parent(jac_on[@name(c.ρq_icl), @name(c.ρq_icl)]); dims = 4))
    d_up_off = vec(
        sum(
            parent(jac_off[@name(c.sgsʲs.:(1).q_icl), @name(c.sgsʲs.:(1).q_icl)]);
            dims = 4,
        ),
    )
    d_up_on = vec(
        sum(
            parent(jac_on[@name(c.sgsʲs.:(1).q_icl), @name(c.sgsʲs.:(1).q_icl)]);
            dims = 4,
        ),
    )
    off_on = vec(
        sum(
            parent(jac_on[@name(c.ρq_icl), @name(c.sgsʲs.:(1).q_icl)]);
            dims = 4,
        ),
    )
    v_gm_off =
        vec(sum(parent(jac_off[@name(c.ρq_icl), @name(c.ρq_tot)]); dims = 4))
    v_gm_on =
        vec(sum(parent(jac_on[@name(c.ρq_icl), @name(c.ρq_tot)]); dims = 4))
    v_up_off = vec(
        sum(
            parent(jac_off[@name(c.sgsʲs.:(1).q_icl), @name(c.sgsʲs.:(1).q_tot)]);
            dims = 4,
        ),
    )
    v_up_on = vec(
        sum(
            parent(jac_on[@name(c.sgsʲs.:(1).q_icl), @name(c.sgsʲs.:(1).q_tot)]);
            dims = 4,
        ),
    )
    v_off_on = vec(
        sum(
            parent(jac_on[@name(c.ρq_icl), @name(c.sgsʲs.:(1).q_tot)]);
            dims = 4,
        ),
    )
    ρa_col = column(sim_on.Y.c.sgsʲs.:(1).ρa)

    @test d_gm_on == d_gm_off
    @test v_gm_on == v_gm_off
    @test all(
        i -> isapprox(d_up_on[i] / d_up_off[i], expected_speedup; rtol = 1e-10),
        active_cold,
    )
    @test all(
        i -> isapprox(v_up_on[i] / v_up_off[i], expected_speedup; rtol = 1e-10),
        active_cold,
    )
    @test off_on ≈ ρa_col .* (d_up_on .- d_gm_on) rtol = 1e-12
    @test v_off_on ≈ ρa_col .* (v_up_on .- v_gm_on) rtol = 1e-12
    @test all(i -> off_on[i] != 0, active_cold)
    @test all(i -> v_off_on[i] != 0, active_cold)

    # Verify -dtγ/τ_icl matches finite-difference -∂(dtγ * dq_iclʲ_dt)/∂q_totʲ
    # at fixed (T, q_icl), where τ_icl is constant and S_icl = (q_v - q_sat)/τ.
    dq_eps = 1e-8
    q_tot_save = copy(sim_on.p.precomputed.ᶜq_tot_nonnegʲs.:(1))
    @. sim_on.p.precomputed.ᶜq_tot_nonnegʲs.:(1) += dq_eps
    CA.update_implicit_1m_tendency!(
        sim_on.Y,
        sim_on.p,
        sim_on.p.atmos.microphysics_model,
        sim_on.p.atmos.turbconv_model,
    )
    t_up_pert =
        column(sim_on.p.precomputed.ᶜmp_tendency_implicitʲs.:(1).dq_icl_dt)
    # Restore unperturbed q_tot and tendency cache before diagnostics check.
    sim_on.p.precomputed.ᶜq_tot_nonnegʲs.:(1) .= q_tot_save
    CA.update_implicit_1m_tendency!(
        sim_on.Y,
        sim_on.p,
        sim_on.p.atmos.microphysics_model,
        sim_on.p.atmos.turbconv_model,
    )
    fd_rate = -dtγ .* (t_up_pert .- t_up_on) ./ dq_eps
    @test all(
        i -> isapprox(fd_rate[i], d_up_on[i]; rtol = 0.05),
        active_cold,
    )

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
    diag_up_on = column(
        copy(
            CA.Diagnostics.compute_mp1m_source_updraft(
                sim_on.Y,
                sim_on.p,
                Val(:dq_icl_dt),
            ),
        ),
    )
    diag_lin_off = column(
        copy(
            CA.Diagnostics.compute_mp1m_linearized_source_updraft(
                sim_off.Y,
                sim_off.p,
                Val(:dq_icl_dt),
            ),
        ),
    )
    diag_lin_on = column(
        copy(
            CA.Diagnostics.compute_mp1m_linearized_source_updraft(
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
    q_icl_col = column(sim_on.Y.c.sgsʲs.:(1).q_icl)
    @test diag_en_on == diag_en_off
    # Total dq_icl_dt diagnostic includes bulk snow autoconversion, so the
    # active-minus-off difference matches the implicit tendency delta exactly.
    @test all(
        i -> isapprox(
            diag_up_on[i] - diag_up_off[i],
            t_up_on[i] - t_up_off[i];
            rtol = 1e-12,
        ),
        active_cold,
    )
    @test all(i -> abs(diag_lin_on[i]) > abs(diag_lin_off[i]), active_cold)

    # Beres latent-heating updraft parity (non_orographic_gravity_wave.jl).
    k0 = active_cold[1]
    thp = CAP.thermodynamics_params(sim_on.p.params)
    ρ_k = column(sim_on.p.precomputed.ᶜρʲs.:(1))[k0]
    T_k = T_col[k0]
    qtot_k = column(sim_on.p.precomputed.ᶜq_tot_nonnegʲs.:(1))[k0]
    qicl_k = q_icl_col[k0]
    q_lat_off = CA._beres_latent_heating(
        CAP.microphysics_1m_updraft_params(sim_off.p.params),
        CAP.microphysics_1m_implicit_updraft_params(sim_off.p.params),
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
        CAP.microphysics_1m_implicit_updraft_params(sim_on.p.params),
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
    @test isapprox(q_lat_on / q_lat_off, expected_speedup; rtol = 1e-10)

    # Explicit microphysics path (implicit_microphysics = false).
    sim_exp_off =
        build_cold_updraft_edmf(0.0; ft_str = "Float64", is_implicit = false)
    sim_exp_on =
        build_cold_updraft_edmf(1.0e7; ft_str = "Float64", is_implicit = false)
    sim_exp_on.Y .= sim_exp_off.Y
    for s in (sim_exp_off, sim_exp_on)
        populate_cold_anvil!(s)
        CA.set_updraft_microphysics_tendency_cache!(
            s.Y,
            s.p,
            s.p.atmos.microphysics_model,
            s.p.atmos.turbconv_model,
        )
        CA.set_environment_microphysics_tendency_cache!(
            s.Y,
            s.p,
            s.p.atmos.microphysics_model,
            s.p.atmos.turbconv_model,
        )
    end
    texp_up_off = column(sim_exp_off.p.precomputed.ᶜmp_tendencyʲs.:(1).dq_icl_dt)
    texp_up_on = column(sim_exp_on.p.precomputed.ᶜmp_tendencyʲs.:(1).dq_icl_dt)
    texp_en_off = column(sim_exp_off.p.precomputed.ᶜmp_tendency⁰.dq_icl_dt)
    texp_en_on = column(sim_exp_on.p.precomputed.ᶜmp_tendency⁰.dq_icl_dt)
    @test texp_en_on == texp_en_off
    @test all(i -> abs(texp_up_on[i]) > abs(texp_up_off[i]), active_cold)

    # 0 B CPU allocation sentinels in Float64 and Float32.
    _alloc_update_implicit_1m!(sim_on.Y, sim_on.p)
    @test _alloc_update_implicit_1m!(sim_on.Y, sim_on.p) == 0
    _alloc_set_updraft_1m!(sim_on.Y, sim_on.p)
    @test _alloc_set_updraft_1m!(sim_on.Y, sim_on.p) == 0

    sim_f32 = build_cold_updraft_edmf(1.0e7; ft_str = "Float32", is_implicit = true)
    populate_cold_anvil!(sim_f32)
    _alloc_update_implicit_1m!(sim_f32.Y, sim_f32.p)
    @test _alloc_update_implicit_1m!(sim_f32.Y, sim_f32.p) == 0
    _alloc_set_updraft_1m!(sim_f32.Y, sim_f32.p)
    @test _alloc_set_updraft_1m!(sim_f32.Y, sim_f32.p) == 0
end

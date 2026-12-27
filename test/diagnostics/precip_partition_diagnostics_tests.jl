using Test
import ClimaAtmos as CA
import ClimaAtmos.Diagnostics as CAD
import ClimaComms
import ClimaCore: Fields

@testset "1M surface precipitation partition closure (sweep_1m & worklist_1m)" begin
    cfg = CA.AtmosConfig(
        Dict{String, Any}(
            "job_id" => "precip_partition_closure",
            "output_dir" => mktempdir(),
            "output_default_diagnostics" => false,
            "h_elem" => 2,
            "z_elem" => 12,
            "z_max" => 20000.0,
            "z_stretch" => false,
            "dt" => "120secs",
            "t_end" => "120secs",
            "cloud_model" => "quadrature",
            "microphysics_model" => "1M",
            "turbconv" => "prognostic_edmfx",
            "edmfx_entr_model" => "Generalized",
            "edmfx_detr_model" => "Generalized",
            "edmfx_nh_pressure" => true,
            "edmfx_sgs_mass_flux" => true,
            "edmfx_sgs_diffusive_flux" => true,
            "prognostic_tke" => true,
            "rad" => nothing,
        );
        comms_ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded()),
    )
    sim = CA.get_simulation(cfg)
    Y_col = deepcopy(sim.integrator.u)
    p_col = deepcopy(sim.integrator.p)
    t = sim.integrator.t

    # Seed active precipitating environment, updraft, and protected shaft state
    sgs1 = Y_col.c.sgsʲs.:1
    @. sgs1.ρa = 0.08f0 * Y_col.c.ρ
    @. sgs1.q_tot = 1.4f-2
    @. sgs1.q_lcl = 1.5f-3
    @. sgs1.q_icl = 3.0f-4
    @. sgs1.q_rai = 8.0f-4
    @. sgs1.q_sno = 4.0f-4
    @. Y_col.c.ρq_lcl = 8.0f-4 * Y_col.c.ρ
    @. Y_col.c.ρq_icl = 2.0f-4 * Y_col.c.ρ
    @. Y_col.c.ρq_rai = 6.0f-4 * Y_col.c.ρ
    @. Y_col.c.ρq_sno = 3.0f-4 * Y_col.c.ρ
    @. Y_col.c.ρq_tot =
        max(
            Y_col.c.ρq_tot,
            Y_col.c.ρq_lcl + Y_col.c.ρq_icl + Y_col.c.ρq_rai + Y_col.c.ρq_sno +
            5.0f-3 * Y_col.c.ρ,
        )
    @. (Y_col.f.sgsʲs.:1).u₃.components.data.:1 = 2.0f0
    CA.set_precomputed_quantities!(Y_col, p_col, t)

    # Mirror state onto CPU worklist_1m workspace
    Y_wl = deepcopy(Y_col)
    ρ_data = Fields.field_values(Y_wl.c.ρ)
    compact = CA._build_coupled_1m_compact_workspace(ρ_data)
    worklist = CA.build_coupled_1m_worklist_workspace(ρ_data)
    p_wl_base = deepcopy(p_col)
    p_wl = (;
        (
            k => getfield(p_wl_base, k) for
            k in fieldnames(typeof(p_wl_base)) if k !== :scratch
        )...,
        scratch = merge(
            p_wl_base.scratch,
            (; coupled_1m_compact = compact, coupled_1m_worklist = worklist),
        ),
    )

    dt = 60.0f0
    for (Y_run, p_run) in ((Y_col, p_col), (Y_wl, p_wl))
        CA.step_coupled_microphysics_sedimentation!(Y_run, p_run, dt)
        CA.accumulate_substep_mean_precip_fluxes!(p_run, 1.0f0, true, true)
    end

    for (label, Y_run, p_run) in (("sweep_1m", Y_col, p_col), ("worklist_1m", Y_wl, p_wl))
        pr_up = Array(parent(CAD.ALL_DIAGNOSTICS["pr1mup"].compute(Y_run, p_run, t)))
        pr_en = Array(parent(CAD.ALL_DIAGNOSTICS["pr1men"].compute(Y_run, p_run, t)))
        pr_sh = Array(parent(CAD.ALL_DIAGNOSTICS["pr1msh"].compute(Y_run, p_run, t)))
        pr_tot =
            Array(parent(p_run.precomputed.surface_rain_flux)) .+
            Array(parent(p_run.precomputed.surface_snow_flux))

        @test all(isfinite, pr_up) && all(isfinite, pr_en) && all(isfinite, pr_sh)
        @test maximum(abs, pr_up) > 0.0f0
        @test maximum(abs, pr_en) > 0.0f0
        @test maximum(abs, pr_sh) > 0.0f0
        @test maximum(abs, pr_tot) > 0.0f0
        @test maximum(abs, pr_up .+ pr_en .+ pr_sh .- pr_tot) <=
              1.0f-5 * maximum(abs, pr_tot)
    end

    # Pointwise cross-check worklist_1m vs sweep_1m on all 3 partition diagnostics
    for name in ("pr1mup", "pr1men", "pr1msh")
        a = Array(parent(CAD.ALL_DIAGNOSTICS[name].compute(Y_col, p_col, t)))
        b = Array(parent(CAD.ALL_DIAGNOSTICS[name].compute(Y_wl, p_wl, t)))
        @test maximum(abs, a .- b) <= max(1.0f-4 * maximum(abs, a), 1.0f-10)
    end
end

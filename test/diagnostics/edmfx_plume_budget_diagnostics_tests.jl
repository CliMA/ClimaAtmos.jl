using Test
import ClimaAtmos as CA
import ClimaCore.Fields as Fields
import ClimaCore.Geometry as Geometry
import ClimaTimeSteppers as CTS

@testset "EDMFX plume mass-budget diagnostics (default-off)" begin
    expected_units = Dict(
        "mfadetrbuoy" => "kg m^-3 s^-1",
        "mfadetrbuoy0" => "kg m^-3 s^-1",
        "mfadetrmix" => "kg m^-3 s^-1",
        "mfadetrdiv" => "kg m^-3 s^-1",
        "mfaturbentr" => "kg m^-3 s^-1",
        "mfanegb" => "kg m^-3",
        "mfabuoyup" => "kg m^-2 s^-2",
    )

    @testset "Registry metadata and default-off status" begin
        for (name, unit) in expected_units
            dv = CA.Diagnostics.get_diagnostic_variable(name)
            @test dv.short_name == name
            @test dv.units == unit
        end
    end

    function _build_column_sim(
        FT::Type;
        gp_on::Bool = true,
        max_area_power::Real = 1.0,
        extra_diags = nothing,
    )
        toml_path = tempname() * ".toml"
        gp_block =
            gp_on ? """
            [edmf_detr_mix_coeff]
            value = 0.15
            type = "float"

            [edmf_gp_detr_buoy_weights]
            value = [0.3, -0.15, -0.3, -0.25, 0.3, -0.3, -0.35, 0.06, -0.28, 0.45]
            type = "float"

            [edmf_gp_detr_mix_weights]
            value = [0.45, -0.35, -0.1, -1.0, -0.16, 0.4, -0.4, 0.24, -0.2, 0.4]
            type = "float"
            """ : """
            [edmf_detr_mix_coeff]
            value = 0.15
            type = "float"

            [edmf_gp_detr_buoy_weights]
            value = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            type = "float"

            [edmf_gp_detr_mix_weights]
            value = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            type = "float"
            """
        write(
            toml_path,
            """
            [entr_coeff]
            value = 0.1
            type = "float"

            [detr_buoy_coeff]
            value = 1.0
            type = "float"

            [detr_massflux_vertdiv_coeff]
            value = 0.1
            type = "float"

            [max_area_limiter_power]
            value = $(max_area_power)
            type = "float"

            [turb_entr_param_vec]
            value = [0.003, 10.0]
            type = "float"

            $(gp_block)
            """,
        )
        cfg_dict = Dict{String, Any}(
            "FLOAT_TYPE" => string(FT),
            "config" => "column",
            "initial_condition" => "TRMM_LBA",
            "surface_setup" => "TRMM_LBA",
            "turbconv" => "prognostic_edmfx",
            "prognostic_tke" => true,
            "edmfx_entr_model" => "GPInvZ",
            "edmfx_detr_model" => "GPBuoyancy",
            "edmfx_nh_pressure" => true,
            "edmfx_vertical_diffusion" => true,
            "edmfx_filter" => true,
            "edmfx_sgs_mass_flux" => true,
            "edmfx_sgs_diffusive_flux" => true,
            "microphysics_model" => "0M",
            "implicit_diffusion" => true,
            "z_max" => 15000.0,
            "z_elem" => 24,
            "z_stretch" => false,
            "dt" => "180secs",
            "t_end" => "900secs",
            "ode_algo" => "ARS222",
            "output_default_diagnostics" => false,
            "toml" => [toml_path],
        )
        if !isnothing(extra_diags)
            cfg_dict["diagnostics"] = extra_diags
        end
        try
            cfg = CA.AtmosConfig(cfg_dict; job_id = "plume_budget_$(FT)_$(gp_on)")
            return CA.get_simulation(cfg)
        finally
            rm(toml_path; force = true)
        end
    end

    @testset "Sum identity, GP-off identity, buoyancy sign, and budget vs solver ($FT)" for FT in
                                                                                            (
        Float32,
        Float64,
    )
        # 1. Sum identity with U = 1 (max_area_limiter_power = 0) and GP on:
        #    mfadetrbuoy + mfadetrmix + mfadetrdiv == ρa * detr to round-off
        #    in the interior (k >= 2) where u_3 >= 0 and u_h = 0.
        sim = _build_column_sim(FT; gp_on = true, max_area_power = 0.0)
        Y = sim.integrator.u
        p = sim.integrator.p
        t = sim.integrator.t
        nz = length(vec(Array(parent(Y.c.ρ))))

        # Construct a smooth active updraft profile with both positive and
        # negative buoyancy and both diverging (lower) and converging (upper)
        # mass flux so every budget term is strictly active.
        ᶜρ = Array(parent(Y.c.ρ))
        a_prof = [FT(0.02 + 0.03 * sin(pi * k / (nz + 1))) for k in 1:nz]
        parent((Y.c.sgsʲs.:1).ρa) .= ᶜρ .* reshape(a_prof, size(ᶜρ))
        ᶠu3 = parent((Y.f.sgsʲs.:1).u₃.components.data.:1)
        nf = length(ᶠu3)
        w_prof = [
            k == 1 || k == nf ? FT(0) :
            FT(4.0 * sin(pi * (k - 1) / (nf - 1))) for k in 1:nf
        ]
        ᶠu3 .= reshape(w_prof, size(ᶠu3))
        CA.set_precomputed_quantities!(Y, p, t)

        # Impose mixed-sign ρ_diff (buoyant lower half, negatively buoyant upper
        # half) and nonzero GP scales/rates to exercise every term.
        ρ_diff_prof = [
            k <= nz ÷ 2 ? FT(-0.006) : FT(0.008) for k in 1:nz
        ]
        parent(p.precomputed.ᶜρ_diffʲs.:1) .=
            reshape(ρ_diff_prof, size(parent(p.precomputed.ᶜρ_diffʲs.:1)))
        parent(p.precomputed.ᶜdetr_buoy_scaleʲs.:1) .= FT(1.35)
        parent(p.precomputed.ᶜdetr_nonbuoy_rateʲs.:1) .= FT(2.0e-4)

        eval_diag(name) =
            vec(
                Array(
                    parent(
                        copy(
                            CA.Diagnostics.get_diagnostic_variable(name).compute(
                                Y,
                                p,
                                t,
                            ),
                        ),
                    ),
                ),
            )
        d_buoy = eval_diag("mfadetrbuoy")
        d_buoy0 = eval_diag("mfadetrbuoy0")
        d_mix = eval_diag("mfadetrmix")
        d_div = eval_diag("mfadetrdiv")
        d_turb = eval_diag("mfaturbentr")
        d_negb = eval_diag("mfanegb")
        d_bup = eval_diag("mfabuoyup")
        d_mfadetr = eval_diag("mfadetr")
        d_mfaentr = eval_diag("mfaentr")
        ρa_vec = vec(Array(parent((Y.c.sgsʲs.:1).ρa)))

        @test eltype(d_buoy) == FT
        @test eltype(d_div) == FT
        @test eltype(d_bup) == FT
        @test any(>(zero(FT)), d_buoy)
        @test any(>(zero(FT)), d_mix)
        @test any(>(zero(FT)), d_div)
        @test any(>(zero(FT)), d_turb)
        @test any(>(zero(FT)), d_negb)
        @test any(>(zero(FT)), d_bup)
        @test any(<(zero(FT)), d_bup)

        # Sum to mfadetr (ρa * detr) for U = 1 on interior cells (k = 2..nz-1)
        for k in 2:(nz - 1)
            @test d_buoy[k] + d_mix[k] + d_div[k] ≈ d_mfadetr[k] rtol = 20 * eps(FT) atol =
                10 * eps(FT)
        end
        # Turbulent entrainment exact definition
        turb_ref = ρa_vec .* vec(Array(parent(p.precomputed.ᶜturb_entrʲs.:1)))
        @test d_turb ≈ turb_ref rtol = 10 * eps(FT)

        # 2. Budget against sgs_ρa_implicit_tendency! (0M with zero dq_tot_dt):
        #    mfaentr - mfadetrbuoy - mfadetrmix - mfadetrdiv - D == Yₜ.ρa
        #    for interior cells k = 2..nz inside area bounds (no restoring).
        #    Also test with U < 1 (max_area_power = 1) so (1 - P) != L c_div!
        sim_b = _build_column_sim(FT; gp_on = true, max_area_power = 1.0)
        Yb = sim_b.integrator.u
        pb = sim_b.integrator.p
        tb = sim_b.integrator.t
        parent((Yb.c.sgsʲs.:1).ρa) .= Array(parent((Y.c.sgsʲs.:1).ρa))
        parent((Yb.f.sgsʲs.:1).u₃.components.data.:1) .=
            Array(parent((Y.f.sgsʲs.:1).u₃.components.data.:1))
        CA.set_precomputed_quantities!(Yb, pb, tb)
        parent(pb.precomputed.ᶜρ_diffʲs.:1) .=
            reshape(ρ_diff_prof, size(parent(pb.precomputed.ᶜρ_diffʲs.:1)))
        parent(pb.precomputed.ᶜdetr_buoy_scaleʲs.:1) .= FT(1.35)
        parent(pb.precomputed.ᶜdetr_nonbuoy_rateʲs.:1) .= FT(2.0e-4)
        # Zero 0M precipitation mass source so r_mass == 0
        (pb.precomputed.ᶜmp_tendencyʲs.:1).dq_tot_dt .= zero(FT)
        # Ensure ᶜuʲ matches ᶜinterp(ᶠu³ʲ) as set by set_precomputed_quantities!
        Yₜ = zero(Yb)
        CA.sgs_ρa_implicit_tendency!(Yₜ, Yb, pb, tb, pb.atmos.turbconv_model)
        rhs_solver = vec(Array(parent((Yₜ.c.sgsʲs.:1).ρa)))

        eval_b(name) =
            vec(
                Array(
                    parent(
                        copy(
                            CA.Diagnostics.get_diagnostic_variable(name).compute(
                                Yb,
                                pb,
                                tb,
                            ),
                        ),
                    ),
                ),
            )
        D_vec = vec(
            Array(parent(copy(CA.Diagnostics._updraft_ρa_flux_div(Yb, pb)))),
        )
        rhs_diag =
            eval_b("mfaentr") .- eval_b("mfadetrbuoy") .- eval_b("mfadetrmix") .-
            eval_b("mfadetrdiv") .- D_vec
        for k in 2:nz
            @test rhs_diag[k] ≈ rhs_solver[k] rtol = 50 * eps(FT) atol = 50 * eps(FT)
        end

        # 3. GP-off identity (zero GP weights -> s_b = 1) & all-buoyant column:
        #    mfadetrbuoy == mfadetrbuoy0; when ρ_diff < 0 everywhere:
        #    mfadetrbuoy == 0, mfanegb == 0, mfabuoyup > 0.
        sim0 = _build_column_sim(FT; gp_on = false, max_area_power = 1.0)
        Y0 = sim0.integrator.u
        p0 = sim0.integrator.p
        t0 = sim0.integrator.t
        parent((Y0.c.sgsʲs.:1).ρa) .= Array(parent((Y.c.sgsʲs.:1).ρa))
        parent((Y0.f.sgsʲs.:1).u₃.components.data.:1) .=
            Array(parent((Y.f.sgsʲs.:1).u₃.components.data.:1))
        CA.set_precomputed_quantities!(Y0, p0, t0)
        parent(p0.precomputed.ᶜρ_diffʲs.:1) .=
            reshape(ρ_diff_prof, size(parent(p0.precomputed.ᶜρ_diffʲs.:1)))
        eval0(name) =
            vec(
                Array(
                    parent(
                        copy(
                            CA.Diagnostics.get_diagnostic_variable(name).compute(
                                Y0,
                                p0,
                                t0,
                            ),
                        ),
                    ),
                ),
            )
        @test eval0("mfadetrbuoy") == eval0("mfadetrbuoy0")

        # Purely buoyant column (ρ_diff < 0 everywhere)
        p0.precomputed.ᶜρ_diffʲs.:1 .= FT(-0.005)
        @test all(==(zero(FT)), eval0("mfadetrbuoy"))
        @test all(==(zero(FT)), eval0("mfanegb"))
        @test all(>(zero(FT)), eval0("mfabuoyup"))
    end

    @testset "Default-off bitwise invariance (5-step run) & zero-alloc evaluation" begin
        # Two identical 5-step Float32 runs: one with none of the new
        # diagnostics requested, one with all 7 requested (proving requesting
        # them is read-only on state and default-off is bitwise identical).
        diag_block = [
            Dict{String, Any}(
                "short_name" => [
                    "mfadetrbuoy",
                    "mfadetrbuoy0",
                    "mfadetrmix",
                    "mfadetrdiv",
                    "mfaturbentr",
                    "mfanegb",
                    "mfabuoyup",
                ],
                "period" => "180secs",
                "reduction_time" => "inst",
            ),
        ]
        sim_off = _build_column_sim(Float32; gp_on = true, extra_diags = nothing)
        sim_on = _build_column_sim(Float32; gp_on = true, extra_diags = diag_block)
        for _ in 1:5
            CTS.step!(sim_off.integrator)
            CTS.step!(sim_on.integrator)
        end
        @test Array(parent(sim_off.integrator.u.c)) ==
              Array(parent(sim_on.integrator.u.c))
        @test Array(parent(sim_off.integrator.u.f)) ==
              Array(parent(sim_on.integrator.u.f))

        # Zero-allocation copyto! into preallocated target for all 7 diagnostics
        Y = sim_off.integrator.u
        p = sim_off.integrator.p
        t = sim_off.integrator.t
        dst = similar(Y.c.ρ)
        for name in keys(expected_units)
            dv = CA.Diagnostics.get_diagnostic_variable(name)
            copyto!(dst, dv.compute(Y, p, t))
            allocs = @allocated copyto!(dst, dv.compute(Y, p, t))
            @test allocs == 0
        end
    end
end

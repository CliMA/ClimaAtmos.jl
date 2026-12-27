using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore: Fields, Spaces
import ClimaParams as CP
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP

@testset "SGS horizontal non-equilibrium relaxation (parameters & helpers)" begin
    for FT in (Float32, Float64)
        sq = CA.SGSQuadratureParameters(CP.create_toml_dict(FT))
        @test CAP.sgs_fidelity_updraft_noneq_gate(sq) === true
        @test CAP.sgs_fidelity_horiz_lts_min(sq) == FT(0.055)
        @test CAP.sgs_fidelity_horiz_lts_width(sq) == FT(0.025)
        @test CAP.sgs_fidelity_horiz_noneq_relax(sq) == zero(FT)
        @test !hasproperty(sq, :sgs_fidelity_horiz_atten)
        @test !hasproperty(sq, :sgs_fidelity_horiz_updraft_gate)
        @test !hasproperty(sq, :sgs_fidelity_horiz_stratiform_weight)

        # Validation guards
        td = CP.create_toml_dict(FT)
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td,
            (; sgs_fidelity_horiz_lts_min = FT(-0.01)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td,
            (; sgs_fidelity_horiz_lts_width = FT(-0.01)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td,
            (; sgs_fidelity_horiz_noneq_relax = FT(-0.1)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td,
            (; sgs_fidelity_horiz_noneq_relax = FT(1.1)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td,
            (; sgs_fidelity_horiz_noneq_relax = FT(NaN)),
        )
        @test_throws ArgumentError CA.SGSQuadratureParameters(
            td,
            (; sgs_fidelity_updraft_noneq_gate = 1),
        )

        # TOML `type = "bool"` parsing for `sgs_fidelity_updraft_noneq_gate`
        for bval in (true, false)
            mktemp() do path, io
                write(
                    io,
                    """
                    [sgs_fidelity_updraft_noneq_gate]
                    value = $(bval ? "true" : "false")
                    type = "bool"
                    """,
                )
                flush(io)
                cfg_b = CA.AtmosConfig(
                    Dict(
                        "FLOAT_TYPE" => string(FT),
                        "toml" => [path],
                        "strict_params" => true,
                    );
                    job_id = "sgs_noneq_gate_bool_$bval",
                )
                @test CAP.sgs_fidelity_updraft_noneq_gate(
                    CA.ClimaAtmosParameters(cfg_b),
                ) === bval
            end
        end

        # Quintic smoothstep (including Float32 rounding neighborhood near 1)
        @test @inferred(CA._sgs_smoothstep5(FT(-0.5))) === zero(FT)
        @test @inferred(CA._sgs_smoothstep5(zero(FT))) === zero(FT)
        @test @inferred(CA._sgs_smoothstep5(FT(0.5))) === FT(0.5)
        @test @inferred(CA._sgs_smoothstep5(one(FT))) === one(FT)
        @test @inferred(CA._sgs_smoothstep5(FT(1.5))) === one(FT)
        @test zero(FT) <= CA._sgs_smoothstep5(prevfloat(one(FT), 5032)) <= one(FT)
        @test all(
            k -> zero(FT) <= CA._sgs_smoothstep5(prevfloat(one(FT), k)) <= one(FT),
            1:10_000,
        )

        # BL and inversion gates
        G_bl_lo, G_inv_lo = CA._sgs_horiz_bl_inv_gates(
            FT(0.04), FT(0.055), FT(0.025), FT(0.20),
        )
        @test G_bl_lo == one(FT)
        @test G_inv_lo == zero(FT)
        G_bl_hi, G_inv_hi = CA._sgs_horiz_bl_inv_gates(
            FT(0.09), FT(0.055), FT(0.025), FT(0.45),
        )
        @test G_bl_hi == zero(FT)
        @test G_inv_hi == one(FT)
        _, G_inv_off = CA._sgs_horiz_bl_inv_gates(
            FT(0.0), FT(0.055), zero(FT), FT(0.20),
        )
        @test G_inv_off == one(FT)

        # Horizontal variance share
        @test CA._sgs_horiz_variance_share(
            zero(FT), FT(1e8), FT(0), FT(1e-12), FT(1e-10), FT(0),
            FT(5e-4), one(FT), FT(1e-8), FT(1e-6), FT(1e-3), true, FT(0),
        ) == zero(FT)
        fh_val = CA._sgs_horiz_variance_share(
            FT(1e8), FT(1e8), FT(0), FT(1e-14), FT(1e-12), FT(0),
            FT(5e-4), one(FT), FT(2e-6), FT(1e-6), FT(2e-3), true, FT(0),
        )
        @test zero(FT) < fh_val <= one(FT)

        # Non-equilibrium relaxation helper
        @test CA._sgs_horiz_noneq_relax(
            FT(0.2), zero(FT), FT(0.8), one(FT), one(FT),
        ) === FT(0.2)
        @test CA._sgs_horiz_noneq_relax(
            FT(0.2), one(FT), zero(FT), one(FT), one(FT),
        ) === FT(0.2)
        @test CA._sgs_horiz_noneq_relax(
            zero(FT), FT(1.0), FT(0.5), FT(0.8), FT(0.5),
        ) ≈ FT(0.2)
        @test @inferred(
            CA._sgs_horiz_noneq_relax(
                one(FT), FT(1.0), FT(0.5), FT(0.8), FT(0.5),
            )
        ) === one(FT)
        @test @inferred(
            CA._sgs_horiz_bl_inv_gates(
                FT(0.07), FT(0.055), FT(0.025), FT(0.30),
            )
        ) isa Tuple{FT, FT}
        @test @inferred(
            CA._sgs_horiz_variance_share(
                FT(1e8), FT(1e8), FT(0), FT(1e-14), FT(1e-12), FT(0),
                FT(5e-4), one(FT), FT(2e-6), FT(1e-6), FT(2e-3), true, FT(0),
            )
        ) isa FT

        # Zero CPU allocation sentinel (@noinline wrapper)
        if ClimaComms.device() isa ClimaComms.CPUSingleThreaded &&
           Base.JLOptions().check_bounds != 1
            @noinline _alloc_smooth(u) = @allocated CA._sgs_smoothstep5(u)
            @noinline _alloc_gates(a, b, c, d) =
                @allocated CA._sgs_horiz_bl_inv_gates(a, b, c, d)
            @noinline _alloc_relax(f, c, fh, gb, gi) =
                @allocated CA._sgs_horiz_noneq_relax(f, c, fh, gb, gi)
            @noinline _alloc_vshare(
                lq, lt, lqt, iq, it, iqt, g, dt, qq, qc, ss, dc, cf,
            ) = @allocated CA._sgs_horiz_variance_share(
                lq, lt, lqt, iq, it, iqt, g, dt, qq, qc, ss, dc, cf,
            )
            _alloc_smooth(FT(0.5))
            _alloc_gates(FT(0.07), FT(0.055), FT(0.025), FT(0.30))
            _alloc_relax(FT(0.2), FT(1.0), FT(0.5), FT(0.8), FT(0.5))
            _alloc_vshare(
                FT(1e8), FT(1e8), FT(0), FT(1e-14), FT(1e-12), FT(0),
                FT(5e-4), one(FT), FT(2e-6), FT(1e-6), FT(2e-3), true, FT(0),
            )
            @test _alloc_smooth(FT(0.5)) == 0
            @test _alloc_gates(FT(0.07), FT(0.055), FT(0.025), FT(0.30)) == 0
            @test _alloc_relax(FT(0.2), FT(1.0), FT(0.5), FT(0.8), FT(0.5)) == 0
            @test _alloc_vshare(
                FT(1e8), FT(1e8), FT(0), FT(1e-14), FT(1e-12), FT(0),
                FT(5e-4), one(FT), FT(2e-6), FT(1e-6), FT(2e-3), true, FT(0),
            ) == 0
        end
    end
end

@testset "SGS horizontal non-equilibrium relaxation (3D sphere, diagnostics & kernel parity)" begin
    FT = Float32
    function make_sim(c_neq::Real)
        tpath = tempname() * ".toml"
        open(tpath, "w") do io
            println(io, "[sgs_fidelity_horiz_noneq_relax]")
            println(io, "type = \"float\"")
            println(io, "value = ", Float64(c_neq))
            println(io, "[sgs_fidelity_updraft_coeff_stratiform]")
            println(io, "type = \"float\"")
            println(io, "value = 0.05")
        end
        cfg = CA.AtmosConfig(
            Dict{String, Any}(
                "job_id" => "sgs_horiz_noneq_test_$(c_neq)",
                "output_dir" => mktempdir(),
                "output_default_diagnostics" => false,
                "h_elem" => 4,
                "z_elem" => 15,
                "z_max" => 20000.0,
                "z_stretch" => false,
                "dt" => "240secs",
                "t_end" => "240secs",
                "ode_algo" => "ARS343",
                "cloud_model" => "quadrature",
                "microphysics_model" => "1M",
                "turbconv" => "prognostic_edmfx",
                "prognostic_tke" => true,
                "sgs_variance_fidelity_model" => "updraft",
                "rad" => nothing,
                "surface_setup" => "DefaultMoninObukhov",
                "initial_condition" => "MoistBaroclinicWave",
                "detect_restart_file" => false,
                "toml" => [tpath],
                "strict_params" => true,
            ),
        )
        sim = CA.get_simulation(cfg)
        Y = sim.integrator.u
        ᶜz = Fields.coordinate_field(Y.c).z
        ᶜlat = Fields.coordinate_field(Y.c).lat
        # Seed BL inversion (Π_LTS > 0.08), cloud liquid, ice, AND strong
        # rain/snow precipitation + updrafts so the available-water moisture cap,
        # vertical moisture gradient in dry_N², and precipitation-inclusive ρ_env
        # are all exercised simultaneously inside the active G_bl * G_inv > 0 envelope.
        @. Y.c.ρe_tot =
            Y.c.ρe_tot + Y.c.ρ * ifelse(ᶜz > FT(1500), FT(12000), zero(FT))
        @. Y.c.ρq_lcl =
            Y.c.ρ * ifelse(
                ᶜz < FT(4000),
                FT(5e-4) * (one(FT) + FT(0.5) * sin(ᶜlat * FT(π / 180))),
                zero(FT),
            )
        @. Y.c.ρq_icl =
            Y.c.ρ * ifelse((ᶜz > FT(4000)) & (ᶜz < FT(12000)), FT(2e-4), zero(FT))
        @. Y.c.ρq_rai =
            Y.c.ρ * ifelse(
                ᶜz < FT(5000),
                FT(1.5e-3) * (one(FT) + FT(0.4) * cos(ᶜlat * FT(π / 180))),
                zero(FT),
            )
        @. Y.c.ρq_sno =
            Y.c.ρ * ifelse((ᶜz > FT(2500)) & (ᶜz < FT(10000)), FT(1.0e-3), zero(FT))
        @. Y.c.ρq_tot = max(
            Y.c.ρq_tot,
            Y.c.ρq_lcl + Y.c.ρq_icl + Y.c.ρq_rai + Y.c.ρq_sno + FT(5e-4) * Y.c.ρ,
        )
        sgs1 = Y.c.sgsʲs.:1
        @. sgs1.ρa = FT(0.08) * Y.c.ρ
        @. sgs1.mse = (Y.c.ρe_tot / Y.c.ρ) + FT(1500)
        @. sgs1.q_tot = Y.c.ρq_tot / Y.c.ρ
        @. sgs1.q_lcl = Y.c.ρq_lcl / Y.c.ρ
        @. sgs1.q_icl = Y.c.ρq_icl / Y.c.ρ
        @. sgs1.q_rai = Y.c.ρq_rai / Y.c.ρ
        @. sgs1.q_sno = Y.c.ρq_sno / Y.c.ρ
        CA.set_precomputed_quantities!(Y, sim.integrator.p, sim.integrator.t)
        return sim
    end

    sim0 = make_sim(0.0)
    sim1 = make_sim(1.0)
    Y0, p0 = sim0.integrator.u, sim0.integrator.p
    Y1, p1 = sim1.integrator.u, sim1.integrator.p

    # Diagnostics populate cleanly at c_neq == 0
    for sname in ("pilts", "ginv", "fh", "wup", "wst")
        diag = CA.Diagnostics.get_diagnostic_variable(sname)
        val = diag.compute!(nothing, Y0, p0, sim0.integrator.t)
        arr = Array(parent(val))
        @test all(isfinite, arr)
        if sname != "pilts"
            @test all(x -> zero(FT) <= x <= one(FT), arr)
        end
    end

    # Exact diagnostic-vs-kernel and fused-vs-unfused verification:
    # 1. `pilts` diagnostic matches kernel `p1.scratch.temp_field_level_4` to 0 ULP
    #    directly after fused `set_precomputed_quantities!` at c_neq = 1.
    pilts_kernel = copy(Array(parent(p1.scratch.temp_field_level_4)))
    pilts_diag = Array(
        parent(
            CA.Diagnostics.get_diagnostic_variable("pilts").compute!(
                nothing,
                Y1,
                p1,
                sim1.integrator.t,
            ),
        ),
    )
    @test any(>(FT(0.055)), pilts_kernel)
    @test maximum(abs.(pilts_diag .- pilts_kernel)) == zero(FT)

    # 2. Capture fused-kernel outputs (`ᶜα`, `ᶜq′q′`, `ᶜcloud_fraction`) at both
    #    c_neq = 0 and c_neq = 1, then run unfused `set_covariance_cache!` on the
    #    identical post-cache state to verify fused-vs-unfused consistency AND
    #    0-ULP `fh` diagnostic vs `ᶜf_h` equivalence with rain/snow present.
    α0_fused = copy(Array(parent(p0.precomputed.ᶜα)))
    qq0_fused = copy(Array(parent(p0.precomputed.ᶜq′q′)))
    α1_fused = copy(Array(parent(p1.precomputed.ᶜα)))
    qq1_fused = copy(Array(parent(p1.precomputed.ᶜq′q′)))
    @test maximum(abs.(α1_fused .- α0_fused)) > FT(1e-3)

    thermo_params = CAP.thermodynamics_params(p1.params)
    CA.set_covariance_cache!(Y0, p0, thermo_params)
    α0_unfused = copy(Array(parent(p0.precomputed.ᶜα)))
    qq0_unfused = copy(Array(parent(p0.precomputed.ᶜq′q′)))
    @test maximum(abs.(qq0_unfused .- qq0_fused)) == zero(FT)
    @test maximum(abs.(α0_unfused .- α0_fused)) == zero(FT)

    CA.set_covariance_cache!(Y1, p1, thermo_params)
    α1_unfused = copy(Array(parent(p1.precomputed.ᶜα)))
    qq1_unfused = copy(Array(parent(p1.precomputed.ᶜq′q′)))
    fh_kernel = copy(Array(parent(p1.scratch.ᶜtemp_scalar_8)))
    fh_diag1 = Array(
        parent(CA._compute_sgs_diag_3d!(Val(:fh), similar(Y1.c.ρ), Y1, p1)),
    )
    @test any(>(zero(FT)), fh_kernel)
    @test maximum(abs.(fh_diag1 .- fh_kernel)) == zero(FT)
    @test maximum(abs.(qq1_unfused .- qq1_fused)) == zero(FT)
    @test maximum(abs.(α1_unfused .- α1_fused)) == zero(FT)
    @info "Fused vs unfused parity" max_abs_pilts=maximum(abs.(pilts_diag .- pilts_kernel)) max_abs_fh=maximum(
        abs.(fh_diag1 .- fh_kernel),
    ) max_abs_α0=maximum(abs.(α0_unfused .- α0_fused)) max_abs_α1=maximum(
        abs.(α1_unfused .- α1_fused),
    ) max_rel_qq0=maximum(abs.(qq0_unfused .- qq0_fused)) /
                  max(maximum(abs.(qq0_fused)), FT(1e-12)) max_rel_qq1=maximum(
        abs.(qq1_unfused .- qq1_fused),
    ) / max(
        maximum(abs.(qq1_fused)),
        FT(1e-12),
    )
end

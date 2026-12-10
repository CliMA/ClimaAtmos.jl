using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore.Fields as Fields
import ClimaCore.Geometry as Geometry

_org_toml(path, ω_org) = write(
    path,
    "[edmf_organized_entr_weight]\nvalue = $ω_org\ntype = \"float\"\n",
)

function _org_turbconv_params(FT, ω_org)
    path = tempname() * ".toml"
    _org_toml(path, ω_org)
    td = CA.create_toml_dict(FT; override_file = path)
    return CAP.turbconv_params(CA.ClimaAtmosParameters(td))
end

@testset "edmf_organized_entr_weight loading and validation" begin
    for FT in (Float32, Float64)
        p_def = CA.ClimaAtmosParameters(FT)
        @test CAP.edmf_organized_entr_weight(CAP.turbconv_params(p_def)) === zero(FT)
        @test CAP.edmf_organized_entr_weight(_org_turbconv_params(FT, 0.4)) ≈ FT(0.4)

        # `strict_params = true` consumes the key even when it is zero
        path = tempname() * ".toml"
        _org_toml(path, 0.0)
        cfg = CA.AtmosConfig(
            Dict(
                "FLOAT_TYPE" => string(FT),
                "microphysics_model" => "1M",
                "turbconv" => "prognostic_edmfx",
                "prognostic_tke" => true,
                "strict_params" => true,
                "toml" => [path],
            );
            job_id = "organized_entr_strict_zero_$FT",
        )
        p_zero = CA.ClimaAtmosParameters(cfg)
        @test CAP.edmf_organized_entr_weight(CAP.turbconv_params(p_zero)) === zero(FT)

        # Out-of-range and non-finite weights are rejected
        for bad_val in ("-0.1", "1.1", "nan", "inf")
            path = tempname() * ".toml"
            write(
                path,
                "[edmf_organized_entr_weight]\nvalue = $bad_val\ntype = \"float\"\n",
            )
            td = CA.create_toml_dict(FT; override_file = path)
            @test_throws ArgumentError CA.ClimaAtmosParameters(td)
        end
    end
end

@testset "organized_entrainment_rate limits and dosing" begin
    for FT in (Float32, Float64)
        tc0 = _org_turbconv_params(FT, 0.0)
        tc_half = _org_turbconv_params(FT, 0.5)
        tc1 = _org_turbconv_params(FT, 1.0)
        a_max = CAP.max_area(tc1)
        rate = CA.organized_entrainment_rate

        a = FT(0.02)
        ρ = FT(0.7)
        ρa = a * ρ
        ρa0 = ρ - ρa
        w_up = FT(3.0)
        w0 = FT(0.05)
        q_c = FT(5e-4)
        b = FT(0.04)
        R = FT(1000.0)

        @test @inferred(rate(tc1, a, ρa, ρ, ρa0, w_up, w0, q_c, b, R)) isa FT
        # Zero weight
        @test rate(tc0, a, ρa, ρ, ρa0, w_up, w0, q_c, b, R) === zero(FT)
        # Environment at rest or subsiding
        @test rate(tc1, a, ρa, ρ, ρa0, w_up, FT(0), q_c, b, R) === zero(FT)
        @test rate(tc1, a, ρa, ρ, ρa0, w_up, FT(-0.2), q_c, b, R) === zero(FT)
        # Updraft at rest or descending
        @test rate(tc1, a, ρa, ρ, ρa0, FT(0), w0, q_c, b, R) === zero(FT)
        @test rate(tc1, a, ρa, ρ, ρa0, FT(-1.0), w0, q_c, b, R) === zero(FT)
        # Updraft without cloud condensate
        @test rate(tc1, a, ρa, ρ, ρa0, w_up, w0, FT(0), b, R) === zero(FT)
        # Updraft without positive buoyancy
        @test rate(tc1, a, ρa, ρ, ρa0, w_up, w0, q_c, FT(0), R) === zero(FT)
        @test rate(tc1, a, ρa, ρ, ρa0, w_up, w0, q_c, FT(-0.02), R) === zero(FT)
        # No environment mass
        @test rate(tc1, a, ρa, ρ, FT(-0.1), w_up, w0, q_c, b, R) === zero(FT)
        # Updraft at the area limit
        @test rate(tc1, a_max, a_max * ρ, ρ, ρa0, w_up, w0, q_c, b, R) === zero(FT)

        # The area floor keeps the rate finite and capped as a → 0
        r_tiny_a = rate(tc1, FT(0), FT(0), ρ, ρ, w_up, w0, q_c, b, R)
        @test isfinite(r_tiny_a)
        @test zero(FT) < r_tiny_a <= FT(CA.EDMF_ORG_ENTR_RATE_CAP)

        # Extreme gate inputs do not overflow to NaN
        r_extreme = rate(tc1, a, ρa, ρ, ρa0, FT(1e12), w0, FT(1e10), FT(1e10), R)
        @test isfinite(r_extreme) && r_extreme > zero(FT)

        # The weight multiplies the capped rate, so half the weight gives half
        # the rate in both the capped and the uncapped regime
        L_a = CA.upper_area_limiter_factor(a, tc1)
        r_sat_1 = rate(tc1, a, ρa, ρ, ρa0, w_up, FT(1.0), q_c, b, R)
        r_sat_half = rate(tc_half, a, ρa, ρ, ρa0, w_up, FT(1.0), q_c, b, R)
        @test r_sat_1 ≈ L_a * FT(CA.EDMF_ORG_ENTR_RATE_CAP)
        @test r_sat_half ≈ FT(0.5) * r_sat_1
        a_u = FT(0.05)
        r_uncap_1 =
            rate(tc1, a_u, a_u * ρ, ρ, (1 - a_u) * ρ, w_up, FT(0.01), q_c, b, FT(2000))
        r_uncap_half =
            rate(tc_half, a_u, a_u * ρ, ρ, (1 - a_u) * ρ, w_up, FT(0.01), q_c, b, FT(2000))
        @test zero(FT) < r_uncap_1 <
              CA.upper_area_limiter_factor(a_u, tc1) *
              FT(CA.EDMF_ORG_ENTR_RATE_CAP)
        @test r_uncap_half ≈ FT(0.5) * r_uncap_1
    end
end

@testset "Organized inflow in set_prognostic_edmf_draft_closures!" begin
    function build_col_sim(FT; gp::Bool, ω_org::Float64)
        path = tempname() * ".toml"
        _org_toml(path, ω_org)
        cfg = CA.AtmosConfig(
            Dict{String, Any}(
                "FLOAT_TYPE" => string(FT),
                "config" => "column",
                "z_elem" => 16,
                "z_max" => 16000.0,
                "z_stretch" => false,
                "microphysics_model" => "1M",
                "turbconv" => "prognostic_edmfx",
                "prognostic_tke" => true,
                "edmfx_entr_model" => gp ? "GPInvZ" : "Generalized",
                "edmfx_detr_model" => gp ? "GPBuoyancy" : "Generalized",
                "output_default_diagnostics" => false,
                "output_dir" => mktempdir(),
                "toml" => [path],
            );
            job_id = "organized_entr_col_$(FT)_$(gp)_$(ω_org)",
        )
        return CA.get_simulation(cfg)
    end

    # A column state whose updraft is buoyant below 8 km and negatively buoyant
    # above, with prescribed updraft and environment velocities and updraft
    # cloud liquid and precipitation.
    function seed!(sim; w_up_val, w0_val, q_lcl_val, q_rai_val = 0.0f0)
        Y = sim.integrator.u
        p = sim.integrator.p
        ᶜz = Fields.coordinate_field(Y.c).z
        ᶜlg = Fields.local_geometry_field(Y.c)
        @. (Y.c.sgsʲs.:1).ρa = 0.02f0 * Y.c.ρ
        @. (Y.c.sgsʲs.:1).q_lcl = q_lcl_val
        @. (Y.c.sgsʲs.:1).q_icl = 0.0f0
        @. (Y.c.sgsʲs.:1).q_rai = q_rai_val
        @. (Y.c.sgsʲs.:1).q_sno = q_rai_val
        @. p.precomputed.ᶜρʲs.:1 =
            ifelse(ᶜz < 8000.0f0, 0.998f0 * Y.c.ρ, 1.020f0 * Y.c.ρ)
        @. p.precomputed.ᶜuʲs.:1 = CA.C123(Geometry.WVector(w_up_val), ᶜlg)
        @. p.precomputed.ᶜu⁰ = CA.C123(Geometry.WVector(w0_val), ᶜlg)
        @. (Y.f.sgsʲs.:1).u₃ = CA.C3(w_up_val)
        CA.set_prognostic_edmf_draft_closures!(Y, p)
        return Y, p
    end
    entr_nonvel(p) = Array(parent(p.precomputed.ᶜentr_nonvel_rateʲs.:1))

    for gp in (true, false)
        sim0 = build_col_sim(Float32; gp, ω_org = 0.0)
        simO = build_col_sim(Float32; gp, ω_org = 1.0)

        # Ascending environment and cloudy updraft: the inflow raises the
        # non-velocity entrainment rate where the updraft is buoyant and leaves
        # it unchanged where it is negatively buoyant
        _, p0 = seed!(sim0; w_up_val = 2.0f0, w0_val = 0.05f0, q_lcl_val = 1.0f-4)
        YO, pO = seed!(simO; w_up_val = 2.0f0, w0_val = 0.05f0, q_lcl_val = 1.0f-4)
        e0 = entr_nonvel(p0)
        eO = entr_nonvel(pO)
        ᶜz = Array(parent(Fields.coordinate_field(YO.c).z))
        @test all(isfinite, eO)
        @test all(eO[ᶜz .< 7500.0f0] .> e0[ᶜz .< 7500.0f0])
        @test eO[ᶜz .> 8500.0f0] == e0[ᶜz .> 8500.0f0]

        # Environment at rest: no inflow
        _, p0_rest = seed!(sim0; w_up_val = 2.0f0, w0_val = 0.0f0, q_lcl_val = 1.0f-4)
        _, pO_rest = seed!(simO; w_up_val = 2.0f0, w0_val = 0.0f0, q_lcl_val = 1.0f-4)
        @test entr_nonvel(pO_rest) == entr_nonvel(p0_rest)

        # Precipitation without cloud condensate: no inflow
        _, p0_pr = seed!(
            sim0; w_up_val = 2.0f0, w0_val = 0.05f0, q_lcl_val = 0.0f0,
            q_rai_val = 2.0f-3,
        )
        _, pO_pr = seed!(
            simO; w_up_val = 2.0f0, w0_val = 0.05f0, q_lcl_val = 0.0f0,
            q_rai_val = 2.0f-3,
        )
        @test entr_nonvel(pO_pr) == entr_nonvel(p0_pr)

        # Zero CPU allocations with the inflow active
        if Base.JLOptions().check_bounds != 1
            Y, p = simO.integrator.u, simO.integrator.p
            @noinline _alloc_closures!(Y_, p_) =
                @allocated CA.set_prognostic_edmf_draft_closures!(Y_, p_)
            _alloc_closures!(Y, p)
            @test _alloc_closures!(Y, p) == 0
        end
    end
end

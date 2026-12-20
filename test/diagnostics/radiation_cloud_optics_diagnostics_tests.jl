using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaAtmos.Diagnostics as CAD

function _optics_column_sim(; cloud_model, sw_inhomogeneity, aerosol_nd = false)
    cfg = CA.AtmosConfig(
        Dict{String, Any}(
            "FLOAT_TYPE" => "Float32",
            "config" => "column",
            "z_elem" => 10,
            "z_max" => 15000.0,
            "z_stretch" => false,
            "rad" => "allskywithclear",
            "aerosol_radiation_nd" => aerosol_nd,
            "microphysics_model" => "1M",
            "cloud_model" => cloud_model,
            "cloud_inhomogeneity_in_sw_radiation" => sw_inhomogeneity,
            "output_default_diagnostics" => false,
            "output_dir" => mktempdir(),
        );
        job_id = "cloud_optics_$(cloud_model)_$(sw_inhomogeneity)_$(aerosol_nd)",
    )
    return CA.get_simulation(cfg)
end

@noinline function _diag_copy_allocs(out, diag, Y, p, t)
    copyto!(out, Base.Broadcast.materialize(diag.compute(Y, p, t)))
    return @allocated copyto!(out, Base.Broadcast.materialize(diag.compute(Y, p, t)))
end

@testset "swcldchi diagnostic" begin
    diag = CAD.ALL_DIAGNOSTICS["swcldchi"]
    @test diag.units == ""

    # The factor applied in the shortwave when the cloud inhomogeneity scaling
    # is on
    sim_on = _optics_column_sim(; cloud_model = "quadrature", sw_inhomogeneity = true)
    Y_on, p_on, t_on = sim_on.integrator.u, sim_on.integrator.p, sim_on.integrator.t
    @test hasproperty(p_on.radiation, :ᶜsw_cloud_optical_depth_factor)
    @. p_on.radiation.ᶜsw_cloud_optical_depth_factor = 0.72f0
    out_on = Base.Broadcast.materialize(diag.compute(Y_on, p_on, t_on))
    @test all(==(0.72f0), Array(parent(out_on)))
    if Base.JLOptions().check_bounds != 1
        @test _diag_copy_allocs(similar(Y_on.c.ρ), diag, Y_on, p_on, t_on) == 0
    end

    # 1 when the scaling is off
    sim_off = _optics_column_sim(; cloud_model = "grid_scale", sw_inhomogeneity = false)
    Y_off, p_off, t_off = sim_off.integrator.u, sim_off.integrator.p, sim_off.integrator.t
    @test !hasproperty(p_off.radiation, :ᶜsw_cloud_optical_depth_factor)
    out_off = Base.Broadcast.materialize(diag.compute(Y_off, p_off, t_off))
    @test all(==(1.0f0), Array(parent(out_off)))
end

@testset "nd_liq diagnostic and ᶜN_d" begin
    diag = CAD.ALL_DIAGNOSTICS["nd_liq"]
    @test diag.units == "m^-3"

    # The prescribed constant droplet number
    sim_const = _optics_column_sim(; cloud_model = "quadrature", sw_inhomogeneity = true)
    Y, p, t = sim_const.integrator.u, sim_const.integrator.p, sim_const.integrator.t
    @test hasproperty(p.precomputed, :ᶜN_d)
    N_d_const = Float32(CAP.microphysics_cloud_params(p.params).N_cloud_liquid_droplets)
    nd_const = diag.compute(Y, p, t)
    @test nd_const === p.precomputed.ᶜN_d
    @test all(==(N_d_const), Array(parent(nd_const)))
    CA.RRTMGPInterface.update_cloud_properties!(sim_const.integrator)
    @test all(==(N_d_const), Array(parent(p.precomputed.ᶜN_d)))
    if Base.JLOptions().check_bounds != 1
        @test _diag_copy_allocs(similar(Y.c.ρ), diag, Y, p, t) == 0
    end

    # The droplet number diagnosed from the CCN mass, which without prescribed
    # aerosol is the reference mass M_0 = 4e-10 of `update_cloud_properties!`
    sim_aer = _optics_column_sim(;
        cloud_model = "quadrature",
        sw_inhomogeneity = true,
        aerosol_nd = true,
    )
    Y_aer, p_aer, t_aer = sim_aer.integrator.u, sim_aer.integrator.p, sim_aer.integrator.t
    cmc = CAP.microphysics_cloud_params(p_aer.params)
    M_0 = 4.0f-10
    expected = CA.RRTMGPInterface.aerosol_N_cloud_liquid_droplets(
        M_0,
        M_0,
        Float32(cmc.aerosol_nd_reference_number),
        Float32(cmc.aerosol_nd_mass_exponent),
    )
    nd_aer = Array(parent(diag.compute(Y_aer, p_aer, t_aer)))
    @test all(isfinite, nd_aer)
    @test all(x -> isapprox(x, expected; rtol = 1.0f-5), nd_aer)
end

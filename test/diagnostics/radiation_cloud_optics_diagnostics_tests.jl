using Test
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaAtmos.Diagnostics as CAD
import CloudMicrophysics as CM

function cloud_optics_column_integrator(; kwargs...)
    config = CA.AtmosConfig(
        Dict{String, Any}(
            "FLOAT_TYPE" => "Float32",
            "config" => "column",
            "z_elem" => 10,
            "z_max" => 15000.0,
            "z_stretch" => false,
            "rad" => "allskywithclear",
            "microphysics_model" => "1M",
            "cloud_model" => "quadrature",
            "output_default_diagnostics" => false,
            "output_dir" => mktempdir(),
            (string(key) => value for (key, value) in kwargs)...,
        );
        job_id = "cloud_optics_diagnostics",
    )
    return CA.get_simulation(config).integrator
end

diagnostic_values(name, (; u, p, t)) = Array(
    parent(Base.materialize(CAD.ALL_DIAGNOSTICS[name].compute(u, p, t))),
)

# (inhomogeneity scaling, droplet number from aerosols): the two cases cover both
# branches of each diagnostic
cases = ((true, false), (false, true))

@testset "scaling = $scaling, aerosol N_d = $aerosol_nd" for (scaling, aerosol_nd) in cases
    integrator = cloud_optics_column_integrator(;
        cloud_inhomogeneity_in_sw_radiation = scaling,
        aerosol_radiation_nd = aerosol_nd,
    )
    (; u, p) = integrator

    scaling && (p.radiation.ᶜsw_cloud_optical_depth_factor .= 0.72f0)
    @test all(==(scaling ? 0.72f0 : 1), diagnostic_values("swcldchi", integrator))

    cmc = CAP.microphysics_cloud_params(p.params)
    # Without prescribed aerosols, the CCN mass is the reference mass, for which the
    # droplet number does not depend on the value of the mass
    N_d =
        aerosol_nd ?
        CA.RRTMGPInterface.aerosol_N_cloud_liquid_droplets(
            1.0f0,
            1.0f0,
            cmc.aerosol_nd_reference_number,
            cmc.aerosol_nd_mass_exponent,
        ) : cmc.N_cloud_liquid_droplets
    cloud_fraction = 0.5f0
    q_lcl = 1.0f-4
    @. u.c.ρq_lcl = u.c.ρ * q_lcl
    p.precomputed.ᶜcloud_fraction .= cloud_fraction
    p.radiation.ᶜN_d .= NaN32
    CA.RRTMGPInterface.update_cloud_properties!(integrator)
    @test all(≈(N_d), diagnostic_values("cdncrad", integrator))

    # The liquid effective radius in radiation follows from the diagnosed number
    r_eff = @. CM.CloudDiagnostics.effective_radius_Liu_Hallet_97(
        cmc.liquid, u.c.ρ, q_lcl / cloud_fraction, N_d, 0.0f0, 0.0f0,
    )
    @test diagnostic_values("reffclw", integrator) ≈ Array(parent(r_eff))
end

@testset "cdncrad is undefined with idealized clouds" begin
    integrator = cloud_optics_column_integrator(; idealized_clouds = true)
    @test_throws "idealized_clouds" diagnostic_values("cdncrad", integrator)
end

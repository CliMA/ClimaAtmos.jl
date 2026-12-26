#=
Dispatch of `set_covariance_cache_and_cloud_fraction!` on the cloud model with
1M microphysics under `PrognosticEDMFX`. One Bomex column with a band of cloud
liquid is evaluated with each cloud model: the final cloud fraction is the one of
that model, not the quadrature closure. `MLCloud` uses a network stub that
predicts a constant, so the test needs neither Flux nor trained weights.
=#
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: Fields

include("../../test_helpers.jl")

# `apply_cf_nn` reads the prediction as `model(π_groups)[]`.
struct ConstantCloudFraction{FT}
    cf::FT
end
(model::ConstantCloudFraction)(_) = Ref(model.cf)

# A network that responds to the saturation deficit `π₁` and the moisture
# gradient group `π₃`.
struct GradientCloudFraction{FT}
    scale::FT
end
(model::GradientCloudFraction)(π) = Ref(π[1] / 2 + model.scale * π[3])

# A copy of `p` whose atmospheric model has the cloud model `cloud_model`.
function with_cloud_model(p, cloud_model)
    (; water) = p.atmos
    water_names = fieldnames(typeof(water))
    water = CA.AtmosWater(;
        (n => n == :cloud_model ? cloud_model : getfield(water, n) for n in water_names)...,
    )
    atmos = CA.AtmosModel(p.atmos; water)
    return CA.AtmosCache(
        (n == :atmos ? atmos : getfield(p, n) for n in fieldnames(typeof(p)))...,
    )
end

@testset "Cloud fraction dispatch on the cloud model (1M, Bomex column)" begin
    config = CA.AtmosConfig(
        Dict{String, Any}(
            "initial_condition" => "Bomex",
            "config" => "column",
            "turbconv" => "prognostic_edmfx",
            "microphysics_model" => "1M",
            "z_max" => 3000.0,
            "z_elem" => 30,
            "z_stretch" => false,
            "dt" => "1secs",
            "t_end" => "10secs",
            "output_default_diagnostics" => false,
        );
        job_id = "cloud_model_dispatch_test",
    )
    (; Y, p, simulation) = generate_test_simulation(config)
    FT = eltype(Y)

    # Cloud liquid between 500 m and 1500 m, none elsewhere.
    ᶜz = Fields.coordinate_field(Y.c).z
    @. Y.c.ρq_lcl = ifelse(500 < ᶜz < 1500, Y.c.ρ * FT(1e-4), 0)
    @. Y.c.ρq_icl = 0
    CA.set_precomputed_quantities!(Y, p, simulation.integrator.t)
    is_cloudy = parent(Y.c.ρq_lcl) .> 0

    # Every cloud model must set the environment cloud fraction, so it starts
    # as NaN rather than as the value of the previous model.
    function cloud_fractions(cloud_model)
        p_model = with_cloud_model(p, cloud_model)
        (; ᶜcloud_fraction, ᶜcloud_fraction⁰) = p_model.precomputed
        fill!(parent(ᶜcloud_fraction⁰), NaN)
        CA.set_covariance_cache_and_cloud_fraction!(Y, p_model)
        @test !any(isnan, parent(ᶜcloud_fraction⁰))
        return parent(ᶜcloud_fraction), parent(ᶜcloud_fraction⁰)
    end

    @testset "QuadratureCloud: fractional cover where there is condensate" begin
        cf, _ = cloud_fractions(CA.QuadratureCloud())
        @test all(0 .<= cf .<= 1)
        @test any(0 .< cf .< 1)
        # The closure leaves a cover of order 1e-13 in clear air.
        @test (cf .> sqrt(eps(FT))) == is_cloudy
    end

    @testset "GridScaleCloud: binary cover of the grid-mean condensate" begin
        # The initial updraft area is zero, so the environment condensate is the
        # grid-mean condensate.
        cf, cf⁰ = cloud_fractions(CA.GridScaleCloud())
        @test cf == FT.(is_cloudy)
        @test cf⁰ == FT.(is_cloudy)
    end

    @testset "MLCloud: network prediction in the environment, weighted by EDMF" begin
        cf, cf⁰ = cloud_fractions(CA.MLCloud(ConstantCloudFraction(FT(0.3))))
        @test all(==(FT(0.3)), cf⁰)
        @test all(0 .<= cf .<= 1)
    end

    @testset "MLCloud: mean and gradient of cloud-available water" begin
        # Rain whose gradient is not in the water that clouds can take up.
        @. Y.c.ρq_rai = Y.c.ρ * FT(2e-3) * exp(-(ᶜz / 800))
        @. Y.c.ρq_tot += Y.c.ρq_rai
        CA.set_precomputed_quantities!(Y, p, simulation.integrator.t)
        model = GradientCloudFraction(FT(5))
        _, cf⁰ = cloud_fractions(CA.MLCloud(model))
        thermo_params = CAP.thermodynamics_params(p.params)
        (; turbconv_model, microphysics_model) = p.atmos
        (ᶜρ, ᶜT, ᶜq_tot, ᶜθ) = CA._compute_cloud_state(
            Y, p, thermo_params, turbconv_model, microphysics_model,
        )
        ᶜq_precip = CA._get_precip_mean(Y, p, turbconv_model, microphysics_model)
        ᶜq_cloud = @. max(0, ᶜq_tot - ᶜq_precip)
        (; ᶜl_mix, ᶠ∂q_cloud∂z, ᶠ∂θli∂z, ᶜq_tot_nonneg) = p.precomputed
        ᶠlg = Fields.local_geometry_field(Y.f)
        ᶠ∂qt∂z = @. CA.projected_c3_data(CA.ᶠgradᵥ(ᶜq_tot_nonneg), ᶠlg)
        ᶜ∇θ = copy(Base.materialize(CA.ᶜVanLeer_gradient(ᶠ∂θli∂z)))
        predict(l, ∇q, ∇θ, ρ, T, q, θ) = CA.compute_ml_cloud_fraction(
            model, l, ∇q, ∇θ, ρ, T, q, θ, thermo_params,
        )
        function prediction(ᶠ∂q∂z, ᶜq)
            ᶜ∇q = copy(Base.materialize(CA.ᶜVanLeer_gradient(ᶠ∂q∂z)))
            return parent(@. predict(ᶜl_mix, ᶜ∇q, ᶜ∇θ, ᶜρ, ᶜT, ᶜq, ᶜθ))
        end
        @test any(0 .< cf⁰ .< 1)
        @test cf⁰ ≈ prediction(ᶠ∂q_cloud∂z, ᶜq_cloud)
        @test maximum(abs, cf⁰ - prediction(ᶠ∂qt∂z, ᶜq_cloud)) > FT(1e-3)
        @test maximum(abs, cf⁰ - prediction(ᶠ∂q_cloud∂z, ᶜq_tot)) > FT(1e-3)
    end
end

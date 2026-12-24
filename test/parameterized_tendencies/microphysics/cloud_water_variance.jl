#=
SGS variances of the cloud water `q_cloud = q_tot − q_rai − q_sno` and
of the liquid-ice potential temperature of the cloud condensate, through
`set_covariance_cache_and_cloud_fraction!` on a doubly periodic box: in the
fused EDMF sweep and in the column loop of `set_covariance_cache!` that other
configurations take.
=#
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: Fields
import Thermodynamics as TD
import ClimaAtmos: lazy

include("../../test_helpers.jl")

box_config(job_id, FT; kwargs...) = CA.AtmosConfig(
    merge(
        Dict{String, Any}(
            "initial_condition" => "Bomex",
            "FLOAT_TYPE" => string(FT),
            "config" => "box",
            "turbconv" => "prognostic_edmfx",
            "microphysics_model" => "1M",
            "x_max" => 6400.0,
            "x_elem" => 2,
            "y_max" => 6400.0,
            "y_elem" => 2,
            "z_max" => 3000.0,
            "z_elem" => 8,
            "z_stretch" => false,
            "dt" => "10secs",
            "t_end" => "100secs",
            "output_default_diagnostics" => false,
        ),
        Dict{String, Any}(string(k) => v for (k, v) in kwargs),
    );
    job_id,
)

host(x) = Array(parent(copy(Base.materialize(x))))
arrays(p, names) = map(n -> host(getproperty(p.precomputed, n)), names)

const MOMENTS = (:ᶜq′q′, :ᶜT′T′, :ᶜcorr_Tq)

# The moments by the path that `p` takes.
function moments(Y, p)
    CA.set_covariance_cache_and_cloud_fraction!(Y, p)
    return NamedTuple{MOMENTS}(arrays(p, MOMENTS))
end
# The face gradient of a center field, as `set_buoyancy_gradient_inputs!` takes
# it.
function face_gradient(Y, ᶜψ)
    ᶠlg = Fields.local_geometry_field(Y.f)
    return host(@. lazy(CA.projected_c3_data(CA.ᶠgradᵥ(ᶜψ), ᶠlg)))
end
# The moments by the column loop, at the gradients that `moments` has set and at
# a fixed cloud fraction. The mixing length depends on the cloud fraction, and
# so on the variance, unless it vanishes with the TKE.
function moments_of_column_loop(Y, p)
    fill!(parent(p.precomputed.ᶜcloud_fraction), 0.3)
    CA.set_covariance_cache!(Y, p, CAP.thermodynamics_params(p.params))
    return NamedTuple{MOMENTS}(arrays(p, MOMENTS))
end

# Vapor, cloud water, and temperature that vary in all directions, with
# precipitation `q_p(x, y, z)`, and `q_cloud` constant where `varies` is false.
function set_state!(Y, p, t, q_p; varies = true)
    FT = eltype(p.params)
    (; x, y, z) = Fields.coordinate_field(Y.c)
    s = @. sin(FT(2π) * x / 6400) * cos(FT(2π) * y / 6400) * (1 + z / 3000)
    q_cloud =
        varies ? (@. FT(0.012) * exp(-z / 2500) * (1 + FT(0.1) * s)) :
        (@. FT(0.0078125) + 0 * s)
    p_c = @. q_p(s, z)
    @. Y.c.ρq_rai = Y.c.ρ * p_c / 2
    @. Y.c.ρq_sno = Y.c.ρ * p_c / 2
    @. Y.c.ρq_lcl = Y.c.ρ * FT(1e-4) * max(0, s)
    @. Y.c.ρq_icl = 0
    @. Y.c.ρq_tot = Y.c.ρ * (q_cloud + p_c)
    # Without TKE, the displacement length is the floor scale at any cloud
    # fraction.
    :ρtke in propertynames(Y.c) && @. Y.c.ρtke = 0
    CA.set_precomputed_quantities!(Y, p, t)
    return nothing
end

@testset "Variance water with 0M microphysics ($name)" for (name, options) in (
    ("fused_0M", (;)), ("grid_mean_0M", (; turbconv = nothing)),
)
    job_id = "cloud_water_variance_$name"
    config = box_config(job_id, Float32; microphysics_model = "0M", options...)
    (; Y, p) = generate_test_simulation(config)
    m = moments(Y, p)
    # Without prognostic rain and snow, cloud water is total water.
    dq = face_gradient(Y, p.precomputed.ᶜq_tot_nonneg)
    @test maximum(abs, dq) > 0
    @test host(p.precomputed.ᶠ∂q_cloud∂z) == dq
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶠ∂θli∂z, ᶜbg_coeffs) = p.precomputed
    thermo_params = CAP.thermodynamics_params(p.params)
    @test host(ᶜbg_coeffs) == host(
        CA.buoyancy_gradient_coefficients.(
            thermo_params, ᶜT, Y.c.ρ, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice,
        ),
    )
    ᶜθ_li =
        TD.liquid_ice_pottemp.(thermo_params, ᶜT, Y.c.ρ, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice)
    @test host(ᶠ∂θli∂z) == face_gradient(Y, ᶜθ_li)
    @test maximum(m.ᶜq′q′) > 0
end

@testset "Variance water ($name, $FT)" for (name, FT, options) in (
    ("fused", Float32, (;)),
    ("fused_curvature", Float64, (; sgs_variance_curvature = true)),
    ("grid_mean", Float64, (; turbconv = nothing)),
    ("fused_2M", Float32, (; microphysics_model = "2M", use_sgs_quadrature = false)),
)
    config = box_config("cloud_water_variance_$(name)_$FT", FT; options...)
    (; Y, p, simulation) = generate_test_simulation(config)
    t = simulation.integrator.t
    is_edmf = p.atmos.turbconv_model isa CA.PrognosticEDMFX
    cov = CA._sgs_covariance_params(Y, p, CAP.thermodynamics_params(p.params)).cov
    close(a, b) = maximum(abs, a - b) <= 200eps(FT) * maximum(abs, b)

    @testset "No precipitation: gradients equal those of total water" begin
        set_state!(Y, p, t, (s, z) -> zero(s))
        m = moments(Y, p)
        @test host(p.precomputed.ᶠ∂q_cloud∂z) ==
              face_gradient(Y, p.precomputed.ᶜq_tot_nonneg)
        @test maximum(m.ᶜq′q′) > 0
        is_edmf && @test all(n -> close(moments_of_column_loop(Y, p)[n], m[n]), MOMENTS)
    end

    @testset "Precipitation that varies in the horizontal and the vertical" begin
        set_state!(Y, p, t, (s, z) -> oftype(s, 2e-3) * (1 + s / 3) * exp(-z / 2000))
        m = moments(Y, p)
        loop = moments_of_column_loop(Y, p)
        is_edmf && @test all(n -> close(loop[n], m[n]), MOMENTS)
        # `θ_li` is that of the cloud water at the air pressure, and the
        # buoyancy gradient and the variances share its face gradient.
        thermo_params = CAP.thermodynamics_params(p.params)
        CA.set_buoyancy_gradient_inputs!(Y, p, thermo_params)
        ᶜθ_li = copy(p.scratch.ᶜtemp_scalar)
        (; ᶜT, ᶜp, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶠ∂θli∂z) = p.precomputed
        θ_li(q, q_liq, q_ice) = host(
            TD.liquid_ice_pottemp_given_pressure.(
                thermo_params, ᶜT, ᶜp, q, q_liq, q_ice,
            ),
        )
        ᶜq_lcl = @. max(0, Y.c.ρq_lcl / Y.c.ρ)
        ᶜq_icl = @. max(0, Y.c.ρq_icl / Y.c.ρ)
        ᶜq_cloud = @. ᶜq_tot_nonneg - (Y.c.ρq_rai + Y.c.ρq_sno) / Y.c.ρ
        @test host(ᶜθ_li) ≈ θ_li(ᶜq_cloud, ᶜq_lcl, ᶜq_icl)
        @test maximum(abs, host(ᶜθ_li) - θ_li(ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice)) > 1
        @test host(ᶠ∂θli∂z) == face_gradient(Y, ᶜθ_li)
        # The buoyancy coefficients are those of the cloud water.
        bg_coeffs(q, q_liq, q_ice) = host(
            CA.buoyancy_gradient_coefficients.(
                thermo_params, ᶜT, Y.c.ρ, q, q_liq, q_ice,
            ),
        )
        coeffs = host(p.precomputed.ᶜbg_coeffs)
        @test coeffs ≈ bg_coeffs(ᶜq_cloud, ᶜq_lcl, ᶜq_icl)
        @test !(coeffs ≈ bg_coeffs(ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice))
        # The bound of the variance is that of cloud water.
        q_cloud = host(ᶜq_cloud)
        @test all(@. loop.ᶜq′q′ <= (cov.r_max * q_cloud)^2 * (1 + 100eps(FT)))
        @test all(abs.(m.ᶜcorr_Tq) .<= 1)
    end

    @testset "Precipitation gradients at uniform cloud water" begin
        set_state!(Y, p, t, (s, z) -> oftype(s, 1.5e-3) * (1 + s / 3); varies = false)
        m = moments(Y, p)
        loop = moments_of_column_loop(Y, p)
        # Dividing `ρq_tot`, `ρq_rai`, and `ρq_sno` by `ρ` and subtracting
        # leaves rounding error `≤ 4 eps q_tot` in `q_cloud`, so the two-point
        # face difference is bounded by `8 eps q_tot / Δz`.
        dq = face_gradient(Y, p.precomputed.ᶜq_tot_nonneg)
        dq_cloud = host(p.precomputed.ᶠ∂q_cloud∂z)
        q_scale = maximum(Array(parent(p.precomputed.ᶜq_tot_nonneg)))
        Δz_min = minimum(Array(parent(Fields.Δz_field(axes(Y.c)))))
        @test maximum(abs, dq) > 0
        @test maximum(abs, dq_cloud) <= 8eps(FT) * q_scale / Δz_min
        noise = (100eps(FT) * q_scale)^2
        @test maximum(m.ᶜq′q′) <= noise
        @test maximum(loop.ᶜq′q′) <= noise
        @test maximum(m.ᶜT′T′) > 0
    end

    @testset "No cloud water" begin
        set_state!(Y, p, t, (s, z) -> oftype(s, 2e-3) * (1 + s / 3))
        # Rounding and transport can leave less total water than precipitation.
        @. Y.c.ρq_rai *= 12
        for m in (moments(Y, p), moments_of_column_loop(Y, p))
            ρq_cloud = @. Y.c.ρq_tot - Y.c.ρq_rai - Y.c.ρq_sno
            is_empty = Array(parent(ρq_cloud)) .<= 0
            @test any(is_empty)
            @test all(iszero, m.ᶜq′q′[is_empty])
            @test all(n -> all(isfinite, m[n]), MOMENTS)
        end
    end

    # Rain in an updraft that covers a third of the box makes the precipitation
    # of the grid mean differ from that of the environment, whose cloud
    # water bounds the variance.
    is_edmf && @testset "Bound by the cloud water of the environment" begin
        set_state!(Y, p, t, (s, z) -> oftype(s, 8e-3) * (1 + s / 3) * exp(-z / 2500))
        # Air that is nearly dry next to moist air, where the bound acts.
        (; x) = Fields.coordinate_field(Y.c)
        @. Y.c.ρq_tot -=
            (Y.c.ρq_tot - Y.c.ρq_rai - Y.c.ρq_sno) *
            FT(0.49) * (1 + cos(FT(2π) * x / 6400))
        @. Y.c.ρq_lcl = 0
        updraft = Y.c.sgsʲs.:(1)
        @. updraft.ρa = Y.c.ρ * FT(0.3)
        @. updraft.q_tot = Y.c.ρq_tot / Y.c.ρ
        @. updraft.q_rai = Y.c.ρq_rai / Y.c.ρ * FT(0.2)
        @. updraft.q_sno = 0
        @. updraft.mse = p.precomputed.ᶜh_tot - p.precomputed.ᶜK
        CA.set_precomputed_quantities!(Y, p, t)
        m = moments(Y, p)
        env = CA.cloud_env_state(Y, p, CAP.thermodynamics_params(p.params), Val(true))
        q_cloud_env = max.(host(env.ᶜq_mean) .- host(env.ᶜq_precip), 0)
        q_cloud_grid = max.(
            host(@. lazy((Y.c.ρq_tot - Y.c.ρq_rai - Y.c.ρq_sno) / Y.c.ρ)), 0,
        )
        @test maximum(abs, q_cloud_env - q_cloud_grid) > FT(1e-4)
        bound = @. (cov.r_max * q_cloud_env)^2
        @test all(m.ᶜq′q′ .<= bound .* (1 + 100eps(FT)))
        is_bound = isapprox.(m.ᶜq′q′, bound; rtol = 100eps(FT)) .& (bound .> 0)
        @test any(is_bound)
        loop = moments_of_column_loop(Y, p)
        @test all(n -> close(loop[n], m[n]), MOMENTS)
    end

    @testset "Diagnostics carry the name of their water" begin
        for (cache, right, wrong) in (
            (p, "q_cloud", "q_tot"),
            (
                with_water_models(p; microphysics_model = CA.EquilibriumMicrophysics0M()),
                "q_tot",
                "q_cloud",
            ),
        )
            for quantity in
                ("variance", "temperature_covariance", "temperature_correlation")
                diagnostic(water) = CA.Diagnostics.get_diagnostic_variable(
                    "env_$(water)_$quantity",
                ).compute(
                    Y,
                    cache,
                    t,
                )
                @test Base.materialize(diagnostic(right)) isa Fields.Field
                @test_throws ErrorException diagnostic(wrong)
            end
        end
    end
end

#=
The vertical eddy viscosity of the Smagorinsky-Lilly closure against its formulas:

    νₜ = L² |S|
    L = c_smag Δ (1 - Ri / Pr_t)^(1/4)
    Ri = N² / |S|²

|S| contains the strain rate components in the vertical momentum fluxes (S₃₃, S₁₃, S₂₃).
For the coupled `:UVW` closure, it contains all components.

At faces between saturated cells, N² is that of saturated air. It is compared with Durran and Klemp (1982), Eq. 36.
=#
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields, Geometry, Spaces
import LinearAlgebra: norm_sqr

include("../test_helpers.jl")

const z_max = 3000.0

config = CA.AtmosConfig(
    Dict{String, Any}(
        "config" => "box",
        "initial_condition" => "Bomex",
        "FLOAT_TYPE" => "Float64",
        "microphysics_model" => "1M",
        "smagorinsky_lilly" => "UV_W",
        "hyperdiff" => nothing,
        "x_max" => 6400.0,
        "x_elem" => 2,
        "y_max" => 6400.0,
        "y_elem" => 2,
        "z_max" => z_max,
        "z_elem" => 20,
        "z_stretch" => true,
        "dz_bottom" => 50.0,
        "dz_top" => 400.0,
        "z_pbl" => 1000.0,
        "dt" => "1secs",
        "t_end" => "10secs",
        "output_default_diagnostics" => false,
    );
    job_id = "smagorinsky_lilly_tests",
)
(; Y, p, simulation) = generate_test_simulation(config)
t = simulation.integrator.t
const Y₀ = copy(Y)

u_component(u) = u.u
v_component(u) = u.v
w_component(u) = u.w

# Mean of the finite differences at the interior faces of each cell
function reference_gradient(ᶜx)
    ᶜz = Fields.coordinate_field(ᶜx).z
    level(ᶜf, i) = Fields.field_values(Fields.level(ᶜf, i))
    slope(i) = (level(ᶜx, i + 1) .- level(ᶜx, i)) ./ (level(ᶜz, i + 1) .- level(ᶜz, i))
    n = Spaces.nlevels(Base.axes(ᶜx))
    ᶜgradient = similar(ᶜx)
    for i in 1:n
        level(ᶜgradient, i) .= (slope(max(i - 1, 1)) .+ slope(min(i, n - 1))) ./ 2
    end
    return ᶜgradient
end

# The vector S ẑ = (S₁₃, S₂₃, S₃₃)
function vertical_components(ᶜS)
    ẑ = Geometry.UVWVector(0.0, 0.0, 1.0)
    return @. ᶜS * (ẑ,)
end

# S ẑ from the velocity
function reference_vertical_components(Y, p)
    ᶜu = @. Geometry.UVWVector(p.precomputed.ᶜu)
    ᶜw = @. w_component(ᶜu)
    ᶜ∇w = @. Geometry.UVVector(CA.gradₕ(ᶜw))
    ᶜ∂u∂z = reference_gradient(@. u_component(ᶜu))
    ᶜ∂v∂z = reference_gradient(@. v_component(ᶜu))
    ᶠw = @. w_component(Geometry.WVector(Y.f.u₃))
    ᶜ∂w∂z = @. w_component(Geometry.WVector(CA.ᶜgradᵥ(ᶠw)))
    return @. Geometry.UVWVector(
        (ᶜ∂u∂z + u_component(ᶜ∇w)) / 2,
        (ᶜ∂v∂z + v_component(ᶜ∇w)) / 2,
        ᶜ∂w∂z,
    )
end

# |S|² from the vector S ẑ, or from the full tensor
function reference_norm_sqr(ᶜS, axes)
    axes == :UVW && return @. 2 * norm_sqr(ᶜS)
    ᶜSẑ = vertical_components(ᶜS)
    return @. 4 * norm_sqr(ᶜSẑ) - 2 * w_component(ᶜSẑ)^2
end

function reference_viscosity(Y, p, axes)
    (; ᶜS, ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    thermo_params = CA.CAP.thermodynamics_params(p.params)
    grav = CA.CAP.grav(p.params)
    c_smag = CA.CAP.c_smag(p.params)
    Pr_t = CA.CAP.Prandtl_number_0(CA.CAP.turbconv_params(p.params))

    ᶜθ_v = @. CA.TD.virtual_pottemp(
        thermo_params, ᶜT, Y.c.ρ, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice,
    )
    ᶜN² = grav ./ ᶜθ_v .* reference_gradient(ᶜθ_v)
    ᶜS² = reference_norm_sqr(ᶜS, axes)

    Δx = Spaces.node_horizontal_length_scale(Spaces.horizontal_space(Base.axes(Y.c)))
    ᶜΔz = Fields.Δz_field(Y.c)
    ᶜΔ = axes == :UVW ? (@. cbrt(Δx^2 * ᶜΔz)) : ᶜΔz
    return @. (c_smag * ᶜΔ)^2 * sqrt(ᶜS²) * sqrt(clamp(1 - ᶜN² / ᶜS² / Pr_t, 0, 1))
end

function test_viscosity(Y, p, axes)
    CA.set_smagorinsky_lilly_precomputed_quantities!(Y, p, CA.SmagorinskyLilly(; axes))
    (; ᶜS, ᶜνₜ_v) = p.precomputed
    ᶜSẑ = vertical_components(ᶜS)
    ᶜΔSẑ = ᶜSẑ .- reference_vertical_components(Y, p)
    @test sqrt(maximum(norm_sqr.(ᶜΔSẑ))) < 1e-10 * sqrt(maximum(norm_sqr.(ᶜSẑ)))
    ᶜνₜ_reference = reference_viscosity(Y, p, axes)
    @test maximum(ᶜνₜ_v) > 0
    @test maximum(abs, ᶜνₜ_v .- ᶜνₜ_reference) < 1e-10 * maximum(ᶜνₜ_v)
end

@testset "Vertical viscosity in a sheared wind ($axes)" for axes in (:W, :UV_W, :UVW)
    # A linear wind with the shear s, without vertical motion.
    # Ri lies on both sides of Pr_t, and is positive in the bottom and top cells.
    s = 0.012
    ᶜz = Fields.coordinate_field(Y.c).z
    @. Y.c.uₕ = CA.C12(Geometry.UVVector(0.8 * s * (z_max - ᶜz), 0.6 * s * (z_max - ᶜz)))
    @. Y.f.u₃ = zero(Y.f.u₃)
    CA.set_precomputed_quantities!(Y, p, t)

    test_viscosity(Y, p, axes)
    @test minimum(p.precomputed.ᶜνₜ_v) == 0
    # The norm equals the shear at all levels of the stretched grid
    @test maximum(abs, p.precomputed.ᶜS_norm_v .- s) < 1e-10 * s
end

@testset "Vertical viscosity with all gradients ($axes)" for axes in (:W, :UV_W, :UVW)
    ᶜ = Fields.coordinate_field(Y.c)
    ᶠ = Fields.coordinate_field(Y.f)
    k = 2π / 6400
    @. Y.c.uₕ = CA.C12(
        Geometry.UVVector(
            0.012 * ᶜ.z + 8 * sin(k * ᶜ.y),
            6 * cos(π * ᶜ.z / z_max) * sin(k * ᶜ.x),
        ),
    )
    @. Y.f.u₃ = CA.C3(Geometry.WVector(4 * sin(k * ᶠ.x) * sin(π * ᶠ.z / z_max)))
    CA.set_precomputed_quantities!(Y, p, t)

    test_viscosity(Y, p, axes)
end

@testset "Saturation of a cell" begin
    thermo_params = CA.CAP.thermodynamics_params(p.params)
    ρ = 0.6
    for (T, q_lcl, q_icl) in ((285.0, 1e-3, 0.0), (250.0, 5e-4, 5e-4), (220.0, 0.0, 1e-4))
        q_sat = CA.TD.q_vap_saturation(thermo_params, T, ρ, q_lcl, q_icl)
        saturated(q_cloud, q_lcl, q_icl) =
            CA.is_saturated_cloud(thermo_params, T, ρ, q_cloud, q_lcl, q_icl)
        @test saturated(1.01 * q_sat, q_lcl, q_icl)
        @test !saturated(0.99 * q_sat, q_lcl, q_icl)
        @test !saturated(1.01 * q_sat, 0.0, 0.0)
    end
end

column(field) = Array(Fields.field2array(field))[:, 1]

# Set a wind u = 0.005 s⁻¹ z and the temperature profile of BOMEX, warmer by `ΔT` above 1500 m, with
#   - cloud liquid of 1 g/kg in saturated air from 600 to 1500 m,
#   - cloud liquid of 0.1 g/kg in air with the relative humidity `RH` from 1500 to 2100 m.
function set_cloud!(Y, p; ΔT = 0.0, RH = 0.9)
    thermo_params = CA.CAP.thermodynamics_params(p.params)
    copyto!(Y, Y₀)
    ᶜz = Fields.coordinate_field(Y.c).z
    @. Y.c.uₕ = CA.C12(Geometry.UVVector(0.005 * ᶜz, zero(ᶜz)))
    @. Y.f.u₃ = zero(Y.f.u₃)
    CA.set_precomputed_quantities!(Y, p, t)
    ᶜT = @. p.precomputed.ᶜT + ifelse(ᶜz > 1500, ΔT, 0.0)
    ᶜq_lcl = @. ifelse(600 < ᶜz < 1500, 1e-3, ifelse(1500 < ᶜz < 2100, 1e-4, 0.0))
    ᶜq_sat = @. CA.TD.q_vap_saturation(thermo_params, ᶜT, Y.c.ρ)
    ᶜq_tot = @. ifelse(
        600 < ᶜz < 1500,
        ᶜq_sat + ᶜq_lcl,
        ifelse(1500 < ᶜz < 2100, RH * ᶜq_sat, Y.c.ρq_tot / Y.c.ρ),
    )
    ᶜe_int = @. CA.TD.internal_energy(thermo_params, ᶜT, ᶜq_tot, ᶜq_lcl, 0.0)
    @. Y.c.ρq_tot = Y.c.ρ * ᶜq_tot
    @. Y.c.ρq_lcl = Y.c.ρ * ᶜq_lcl
    @. Y.c.ρe_tot = Y.c.ρ * (ᶜe_int + p.precomputed.ᶜK + $(CA.CAP.grav(p.params)) * ᶜz)
    CA.set_precomputed_quantities!(Y, p, t)
    @test column(p.precomputed.ᶜT) ≈ column(ᶜT)
    return nothing
end

function buoyancy_frequency_sqr(Y, p, microphysics_model)
    ᶜN² = similar(p.precomputed.ᶜT)
    CA.set_lilly_N²!(ᶜN², Y, p, microphysics_model)
    return column(ᶜN²)
end

@testset "Stratification in saturated cloud" begin
    set_cloud!(Y, p)
    z = column(Fields.coordinate_field(Y.c).z)
    in_cloud = findall(600 .< z .< 1500)
    interior = in_cloud[2:(end - 1)]
    N² = buoyancy_frequency_sqr(Y, p, p.atmos.microphysics_model)
    N²_unsat = buoyancy_frequency_sqr(Y, p, CA.DryModel())
    @test all(N²[in_cloud] .!= N²_unsat[in_cloud])
    outside = setdiff(eachindex(z), in_cloud)
    @test N²[outside] == N²_unsat[outside]

    # Durran and Klemp (1982), Eq. 36, at the faces inside the cloud
    thermo_params = CA.CAP.thermodynamics_params(p.params)
    TDP = CA.TD.Parameters
    g, R_d, R_v, cp_d =
        TDP.grav(thermo_params), TDP.R_d(thermo_params), TDP.R_v(thermo_params),
        TDP.cp_d(thermo_params)
    T, pres = column(p.precomputed.ᶜT), column(p.precomputed.ᶜp)
    L = CA.TD.latent_heat_vapor.(thermo_params, T)
    q_w = column(p.precomputed.ᶜq_tot_nonneg)
    q_s = q_w .- 1e-3
    r_s = @. q_s / (1 - q_s)
    lnθ = @. log(T) - R_d / cp_d * log(pres)
    mean(a, k) = (a[k] + a[k + 1]) / 2
    ddz(a, k) = (a[k + 1] - a[k]) / (z[k + 1] - z[k])
    function N²_m(k)
        L_f, r_f, T_f = mean(L, k), mean(r_s, k), mean(T, k)
        return g * (
            (1 + L_f * r_f / (R_d * T_f)) /
            (1 + R_d / R_v * L_f^2 * r_f / (cp_d * R_d * T_f^2)) *
            (ddz(lnθ, k) + L_f / (cp_d * T_f) * ddz(r_s, k)) - ddz(q_w, k)
        )
    end
    for k in interior
        N²_ref = (N²_m(k - 1) + N²_m(k)) / 2
        @test N²[k] ≈ N²_ref atol = 0.05 * (N²_unsat[k] - N²_ref)
        @test N²[k] < 0 < N²_unsat[k]
    end

    # The closure acts in this cloud, and not in the stable layer above it
    ν = column(p.precomputed.ᶜνₜ_v)
    @test all(ν[interior] .> 0)
    @test all(ν[findall(1700 .< z .< 2100)] .== 0)
end

@testset "Cloud top below a warm and dry layer" begin
    set_cloud!(Y, p; ΔT = 8.0, RH = 0.2)
    z = column(Fields.coordinate_field(Y.c).z)
    in_cloud = findall(600 .< z .< 1500)
    N² = buoyancy_frequency_sqr(Y, p, p.atmos.microphysics_model)
    ν = column(p.precomputed.ᶜνₜ_v)
    # The face between cloud and clear air has the stability of unsaturated air
    @test N²[last(in_cloud)] > 0
    @test ν[last(in_cloud)] == 0
    @test ν[last(in_cloud) - 1] > 0
end

@testset "Viscosity at the intermediate stages" begin
    set_cloud!(Y, p)
    ν = copy(p.precomputed.ᶜνₜ_v)
    (; ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂q_cloud∂z, ᶜνₜ_v) = p.precomputed
    foreach(f -> fill!(parent(f), NaN), (ᶜbg_coeffs, ᶠ∂θli∂z, ᶠ∂q_cloud∂z, ᶜνₜ_v))
    # The stage buffer `U` selects the reduced update of the intermediate ARK stages
    (; U) = CA.dynamics_cache(simulation.integrator)
    copyto!(U, Y)
    @test CA.is_stage_cache_update(U, p)
    CA.set_precomputed_quantities!(U, p, t)
    @test ᶜνₜ_v == ν
end

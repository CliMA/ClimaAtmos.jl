#=
Tests of the Smagorinsky-Lilly closure.

The vertical eddy viscosity is

    νₜ = L² |S|
    L = c_smag Δ (1 - Ri / Pr_t)^(1/4)
    Ri = N² / |S|²

|S| contains the strain rate components in the vertical momentum fluxes (S₃₃, S₁₃, S₂₃).
For the coupled `:UVW` closure, it contains all components.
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

# The horizontal viscosity (c_smag Δx)² |S_h|, where |S_h| contains S₁₁, S₂₂ and S₁₂
function reference_horizontal_viscosity(Y, p)
    (; ᶜS) = p.precomputed
    ᶜS₁ = @. ᶜS * (Geometry.UVWVector(1.0, 0.0, 0.0),)
    ᶜS₂ = @. ᶜS * (Geometry.UVWVector(0.0, 1.0, 0.0),)
    ᶜS_h² = @. 2 * (u_component(ᶜS₁)^2 + v_component(ᶜS₂)^2 + 2 * v_component(ᶜS₁)^2)
    Δx = Spaces.node_horizontal_length_scale(Spaces.horizontal_space(Base.axes(Y.c)))
    return @. (CA.CAP.c_smag(p.params) * Δx)^2 * sqrt(ᶜS_h²)
end

function test_viscosity(Y, p, axes)
    CA.set_smagorinsky_lilly_precomputed_quantities!(Y, p, CA.SmagorinskyLilly(; axes))
    (; ᶜS, ᶜνₜ_h, ᶜνₜ_v) = p.precomputed
    ᶜSẑ = vertical_components(ᶜS)
    ᶜΔSẑ = ᶜSẑ .- reference_vertical_components(Y, p)
    @test sqrt(maximum(norm_sqr.(ᶜΔSẑ))) < 1e-10 * sqrt(maximum(norm_sqr.(ᶜSẑ)))
    ᶜνₜ_reference = reference_viscosity(Y, p, axes)
    @test maximum(ᶜνₜ_v) > 0
    @test maximum(abs, ᶜνₜ_v .- ᶜνₜ_reference) < 1e-10 * maximum(ᶜνₜ_v)
    ᶜνₜ_h_reference = axes == :UVW ? ᶜνₜ_v : reference_horizontal_viscosity(Y, p)
    @test maximum(abs, ᶜνₜ_h .- ᶜνₜ_h_reference) <= 1e-10 * maximum(ᶜνₜ_h)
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
            0.012 * ᶜ.z + 8 * sin(k * ᶜ.y) + 3 * sin(k * ᶜ.x),
            6 * cos(π * ᶜ.z / z_max) * sin(k * ᶜ.x) + 5 * cos(k * ᶜ.y),
        ),
    )
    @. Y.f.u₃ = CA.C3(
        Geometry.WVector(4 * (sin(k * ᶠ.x) + cos(k * ᶠ.y)) * sin(π * ᶠ.z / z_max)),
    )
    CA.set_precomputed_quantities!(Y, p, t)

    test_viscosity(Y, p, axes)
end

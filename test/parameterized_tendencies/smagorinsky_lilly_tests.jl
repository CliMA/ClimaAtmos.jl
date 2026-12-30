#=
Tests of the Smagorinsky-Lilly closure.

The vertical eddy viscosity is

    νₜ = L² |S|
    L = c_smag Δ (1 - Ri / Pr_t)^(1/4)
    Ri = N² / |S|²

|S| contains the strain rate components in the vertical momentum fluxes (S₃₃, S₁₃, S₂₃).
For the coupled `:UVW` closure, it contains all components.

The momentum fluxes are -2 ν_h S for S₁₁, S₂₂ and S₁₂, and -2 ν_v S for S₁₃, S₂₃ and S₃₃.
With `:UV`, all of them use ν_h.
=#
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields, Geometry, Spaces
import LinearAlgebra: norm_sqr

include("../test_helpers.jl")

const z_max = 3000.0

box_config(; x_max, topography) = CA.AtmosConfig(
    Dict{String, Any}(
        "config" => "box",
        "initial_condition" => "Bomex",
        "FLOAT_TYPE" => "Float64",
        "microphysics_model" => "1M",
        "smagorinsky_lilly" => "UV_W",
        "hyperdiff" => nothing,
        "topography" => topography,
        "x_max" => x_max,
        "x_elem" => 2,
        "y_max" => x_max,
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
    job_id = "smagorinsky_lilly_tests_$topography",
)
(; Y, p, simulation) =
    generate_test_simulation(box_config(; x_max = 6400.0, topography = "NoWarp"))
# A box as wide as the wavelength of the hills
hills = generate_test_simulation(box_config(; x_max = 25e3, topography = "Cosine3D"))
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

function set_velocity_with_all_gradients!(Y, p; x_max = 6400)
    ᶜ = Fields.coordinate_field(Y.c)
    ᶠ = Fields.coordinate_field(Y.f)
    k = 2π / x_max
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
    return nothing
end

@testset "Vertical viscosity with all gradients ($axes)" for axes in (:W, :UV_W, :UVW)
    set_velocity_with_all_gradients!(Y, p)
    test_viscosity(Y, p, axes)
end

@testset "Momentum flux tensor ($FT)" for FT in (Float32, Float64)
    UVW(x, y, z) = Geometry.UVWVector(FT(x), FT(y), FT(z))
    ν_h, ν_v = FT(150), FT(2)
    ∇u =
        Geometry.outer(UVW(1, 0, 0), UVW(0.1, -0.4, 0.7)) +
        Geometry.outer(UVW(0, 1, 0), UVW(0.25, 0.05, -0.6)) +
        Geometry.outer(UVW(0, 0, 1), UVW(0.3, -0.2, 0.5))
    S = CA.symmetric_part(∇u)
    τ = @inferred CA.smagorinsky_lilly_stress(ν_h, ν_v, S)
    @test eltype(parent(τ)) == FT
    @test parent(τ) ≈ parent(τ)'
    # The fluxes remove the energy from which the two viscosities follow
    S_uv = Geometry.project(Geometry.UVAxis(), S, Geometry.UVAxis())
    production = ν_h * 2 * norm_sqr(S_uv) + ν_v * CA.vertical_strain_rate_norm_sqr(S)
    @test -sum(parent(τ) .* parent(∇u)) ≈ production
    @test CA.smagorinsky_lilly_stress(ν_h, ν_h, S) ≈ -2 * ν_h * S
end

function test_horizontal_momentum_fluxes(Y, p, axes)
    model = CA.SmagorinskyLilly(; axes)
    CA.set_smagorinsky_lilly_precomputed_quantities!(Y, p, model)
    Yₜ = similar(Y)
    Yₜ .= 0
    CA.horizontal_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, model)

    # The fluxes of w use the vertical viscosity, if there is one
    (; ᶜS, ᶠS, ᶜνₜ_h, ᶜνₜ_v) = p.precomputed
    ᶜν_w = axes == :UV ? ᶜνₜ_h : ᶜνₜ_v
    axes == :UV_W && @test maximum(ᶜνₜ_h) > 10 * maximum(ᶜνₜ_v)
    ᶜτ = @. CA.smagorinsky_lilly_stress(ᶜνₜ_h, ᶜν_w, ᶜS)
    ᶠτ = @. CA.smagorinsky_lilly_stress(CA.ᶠinterp(ᶜνₜ_h), CA.ᶠinterp(ᶜν_w), ᶠS)
    ᶠρ = @. CA.ᶠinterp(Y.c.ρ)
    ᶜuₕₜ = @. -CA.C12(CA.wdivₕ(Y.c.ρ * ᶜτ) / Y.c.ρ)
    ᶠu₃ₜ = @. -CA.C3(CA.wdivₕ(ᶠρ * ᶠτ) / ᶠρ)
    @test parent(Yₜ.c.uₕ) ≈ parent(ᶜuₕₜ) rtol = 1e-10
    @test parent(Yₜ.f.u₃) ≈ parent(ᶠu₃ₜ) rtol = 1e-10

    axes == :UVW ||
        @test parent(ᶜνₜ_h) ≈ parent(reference_horizontal_viscosity(Y, p)) rtol = 1e-10
end

@testset "Horizontal fluxes of momentum ($axes)" for axes in (:UV, :UV_W, :UVW)
    set_velocity_with_all_gradients!(Y, p)
    test_horizontal_momentum_fluxes(Y, p, axes)
    # Over sloped layers, the tendency of uₕ also contains S₁₃ and S₂₃
    set_velocity_with_all_gradients!(hills.Y, hills.p; x_max = 25e3)
    test_horizontal_momentum_fluxes(hills.Y, hills.p, axes)
end

#=
The LES closures diffuse energy through the enthalpy flux
`-ρ D [c_p ∇T + ∇Φ + (h_l - h_v) ∇q_liq + (h_i - h_v) ∇q_ice + (h_v + Φ) ∇q_tot]`,
where `c_p` is the heat capacity of the moist mixture and the liquid and ice
water `q_liq = q_lcl + q_rai` and `q_ice = q_icl + q_sno` include precipitation: for the horizontal and vertical Smagorinsky-Lilly
tendencies and the constant horizontal diffusion, the ρe_tot tendency equals the
three parts assembled independently and differs from diffusing h_tot. Total
water diffuses on `q_tot`, and every microphysics species, rain included,
diffuses down its own gradient. The AMD tendencies are finite and nonzero on a
moist state whose wind varies in all three directions.
=#
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields, Operators

include("../test_helpers.jl")

function les_box_config(job_id; extra...)
    dict = Dict{String, Any}(
        "config" => "box",
        "initial_condition" => "Bomex",
        "FLOAT_TYPE" => "Float64",
        "microphysics_model" => "1M",
        "hyperdiff" => nothing,
        "x_max" => 6400.0,
        "x_elem" => 2,
        "y_max" => 6400.0,
        "y_elem" => 2,
        "z_max" => 3000.0,
        "z_elem" => 10,
        "z_stretch" => false,
        "dt" => "1secs",
        "t_end" => "10secs",
        "output_default_diagnostics" => false,
    )
    for (key, value) in extra
        dict[String(key)] = value
    end
    return CA.AtmosConfig(dict; job_id)
end

# Perturb the state horizontally and vertically so the fluxes are nonzero, then
# refresh the cache. `velocity` also tilts the horizontal wind and adds a
# vertical velocity, which AMD needs: its diffusivity is a product of velocity
# gradients, and the vertical part scales with ∂w/∂z.
function perturb!(Y, p, t; velocity = false)
    FT = eltype(Y)
    ᶜx = Fields.coordinate_field(Y.c).x
    ᶜz = Fields.coordinate_field(Y.c).z
    ᶜpert = @. 1 + FT(0.1) * sin(FT(2π) * ᶜx / FT(6400)) * cos(FT(π) * ᶜz / FT(3000))
    @. Y.c.ρq_tot *= ᶜpert
    @. Y.c.ρq_rai = FT(1e-5) * Y.c.ρ * ᶜpert
    @. Y.c.ρq_lcl = FT(2e-5) * Y.c.ρ * ᶜpert
    @. Y.c.ρe_tot *= 1 + FT(1e-3) * (ᶜpert - 1)
    if velocity
        ᶠx = Fields.coordinate_field(Y.f).x
        ᶠz = Fields.coordinate_field(Y.f).z
        @. Y.c.uₕ *= ᶜpert
        # Vanishes at both ends, so the no-flux boundaries are untouched.
        @. Y.f.u₃ += CA.C3(
            FT(0.1) * sin(FT(2π) * ᶠx / FT(6400)) * sin(FT(π) * ᶠz / FT(3000)),
        )
    end
    CA.set_precomputed_quantities!(Y, p, t)
    return nothing
end

# The three parts of the enthalpy flux (sensible heat with the heat capacity
# of the diffusing mixture, condensate, and water) and the diffusing water,
# assembled directly from the thermodynamic state.
function reference_fluxes(Y, p)
    thermo_params = CA.CAP.thermodynamics_params(p.params)
    (; ᶜΦ) = p.core
    (; ᶜT) = p.precomputed
    ᶜq_lcl = @. Y.c.ρq_lcl / Y.c.ρ
    ᶜq_rai = @. Y.c.ρq_rai / Y.c.ρ
    ᶜq_liq = @. (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ
    ᶜq_ice = @. (Y.c.ρq_icl + Y.c.ρq_sno) / Y.c.ρ
    ᶜq_tot = @. Y.c.ρq_tot / Y.c.ρ
    # The LES closures diffuse all water, so the sensible heat carries the
    # heat capacity of the full moist mixture.
    (; ᶜcp, ᶜh_vap_plus_Φ, ᶜh_lv, ᶜh_iv) =
        enthalpy_flux_coefficients(thermo_params, ᶜT, ᶜΦ, (ᶜq_tot, ᶜq_liq, ᶜq_ice))
    return (;
        ᶜcp,
        ᶜT,
        ᶜΦ,
        ᶜh_lv,
        ᶜh_iv,
        ᶜq_lcl,
        ᶜq_rai,
        ᶜq_liq,
        ᶜq_ice,
        ᶜh_vap_plus_Φ,
        ᶜq_tot,
    )
end

function check_split(
    ᶜρe_totₜ,
    ᶜflux_dse,
    ᶜflux_cond,
    ᶜflux_water,
    ᶜflux_h_tot;
    rtol = eltype(ᶜρe_totₜ)(1e-10),
)
    FT = eltype(ᶜρe_totₜ)
    @test maximum(abs, parent(ᶜflux_dse)) > 0
    @test maximum(abs, parent(ᶜflux_cond)) > 0
    @test maximum(abs, parent(ᶜflux_water)) > 0
    ᶜflux_total = @. ᶜflux_dse + ᶜflux_cond + ᶜflux_water
    @test parent(ᶜρe_totₜ) ≈ parent(ᶜflux_total) rtol = rtol
    ᶜdiff = @. ᶜflux_h_tot - ᶜflux_total
    @test maximum(abs, parent(ᶜdiff)) > FT(1e-6) * maximum(abs, parent(ᶜflux_total))
end

function check_water_distribution(
    Yₜ, Y, ᶜρq_lcl_ref = nothing, ᶜρq_rai_ref = nothing;
    rtol = eltype(Y)(1e-10),
    exact_mass = true,
)
    @test maximum(abs, parent(Yₜ.c.ρq_tot)) > 0
    if exact_mass
        @test parent(Yₜ.c.ρ) == parent(Yₜ.c.ρq_tot)
    else
        @test parent(Yₜ.c.ρ) ≈ parent(Yₜ.c.ρq_tot) rtol = rtol
    end
    # Rain diffuses down its own gradient; snow, identically zero, stays so.
    @test maximum(abs, parent(Yₜ.c.ρq_rai)) > 0
    @test all(iszero, parent(Yₜ.c.ρq_sno))
    @test maximum(abs, parent(Yₜ.c.ρq_lcl)) > 0
    if !isnothing(ᶜρq_lcl_ref)
        @test parent(Yₜ.c.ρq_lcl) ≈ parent(ᶜρq_lcl_ref) rtol = rtol
        @test parent(Yₜ.c.ρq_rai) ≈ parent(ᶜρq_rai_ref) rtol = rtol
    end
end

@testset "Smagorinsky-Lilly energy flux is split" begin
    config = les_box_config(
        "les_energy_split_smag";
        smagorinsky_lilly = "UV_W",
        disable_surface_flux_tendency = true,
    )
    (; Y, p, simulation) = generate_test_simulation(config)
    t = simulation.integrator.t
    perturb!(Y, p, t; velocity = true)
    ref = reference_fluxes(Y, p)
    (; ᶜcp, ᶜT, ᶜΦ, ᶜh_lv, ᶜh_iv, ᶜq_lcl, ᶜq_rai, ᶜq_liq, ᶜq_ice) = ref
    (; ᶜh_vap_plus_Φ, ᶜq_tot) = ref
    ᶜh_tot = p.precomputed.ᶜh_tot
    model = p.atmos.smagorinsky_lilly

    Yₜ = similar(Y)
    Yₜ .= zero(eltype(Yₜ))
    CA.horizontal_smagorinsky_lilly_tendency!(Yₜ, Y, p, t, model)
    (; ᶜD_h) = p.precomputed
    ᶜflux_dse = @. CA.wdivₕ(Y.c.ρ * ᶜD_h * ᶜcp * CA.gradₕ(ᶜT)) +
       CA.wdivₕ(Y.c.ρ * ᶜD_h * CA.gradₕ(ᶜΦ))
    ᶜflux_cond = @. CA.wdivₕ(Y.c.ρ * ᶜD_h * ᶜh_lv * CA.gradₕ(ᶜq_liq)) +
       CA.wdivₕ(Y.c.ρ * ᶜD_h * ᶜh_iv * CA.gradₕ(ᶜq_ice))
    ᶜflux_water = @. CA.wdivₕ(Y.c.ρ * ᶜD_h * ᶜh_vap_plus_Φ * CA.gradₕ(ᶜq_tot))
    ᶜflux_h_tot = @. CA.wdivₕ(Y.c.ρ * ᶜD_h * CA.gradₕ(ᶜh_tot))
    ᶜρq_lcl_ref = @. CA.wdivₕ(Y.c.ρ * ᶜD_h * CA.gradₕ(ᶜq_lcl))
    ᶜρq_rai_ref = @. CA.wdivₕ(Y.c.ρ * ᶜD_h * CA.gradₕ(ᶜq_rai))
    check_split(Yₜ.c.ρe_tot, ᶜflux_dse, ᶜflux_cond, ᶜflux_water, ᶜflux_h_tot)
    check_water_distribution(Yₜ, Y, ᶜρq_lcl_ref, ᶜρq_rai_ref)

    FT = eltype(Y)
    Δt_s = FT(1e-5)
    Y_impl = copy(Y)
    CA.step_vertical_diffusion_and_surface!(Y_impl, p, t, Δt_s)
    @. Yₜ = (Y_impl - Y) / Δt_s
    Pr_t = CA.CAP.Prandtl_number_0(CA.CAP.turbconv_params(p.params))
    ᶠρD = @. CA.ᶠinterp(Y.c.ρ) * CA.ᶠinterp(p.precomputed.ᶜνₜ_v) / Pr_t
    ᶜflux_dse = @. -CA.ᶜdiffdivᵥ(-(ᶠρD * CA.ᶠinterp(ᶜcp) * CA.ᶠgradᵥ(ᶜT))) -
       CA.ᶜdiffdivᵥ(-(ᶠρD * CA.ᶠgradᵥ(ᶜΦ)))
    ᶜflux_cond = @. -CA.ᶜdiffdivᵥ(-(ᶠρD * CA.ᶠinterp(ᶜh_lv) * CA.ᶠgradᵥ(ᶜq_liq))) -
       CA.ᶜdiffdivᵥ(-(ᶠρD * CA.ᶠinterp(ᶜh_iv) * CA.ᶠgradᵥ(ᶜq_ice)))
    ᶜflux_water =
        @. -CA.ᶜdiffdivᵥ(-(ᶠρD * CA.ᶠinterp(ᶜh_vap_plus_Φ) * CA.ᶠgradᵥ(ᶜq_tot)))
    ᶜflux_h_tot = @. -CA.ᶜdiffdivᵥ(-(ᶠρD * CA.ᶠgradᵥ(ᶜh_tot)))
    ᶜρq_lcl_ref = @. -CA.ᶜdiffdivᵥ(-(ᶠρD * CA.ᶠgradᵥ(ᶜq_lcl)))
    ᶜρq_rai_ref = @. -CA.ᶜdiffdivᵥ(-(ᶠρD * CA.ᶠgradᵥ(ᶜq_rai)))
    check_split(
        Yₜ.c.ρe_tot,
        ᶜflux_dse,
        ᶜflux_cond,
        ᶜflux_water,
        ᶜflux_h_tot;
        rtol = FT(1e-3),
    )
    check_water_distribution(
        Yₜ, Y, ᶜρq_lcl_ref, ᶜρq_rai_ref; rtol = FT(1e-3), exact_mass = false,
    )
end

@testset "Constant horizontal diffusion energy flux is split" begin
    config = les_box_config("les_energy_split_chd"; constant_horizontal_diffusion = true)
    (; Y, p, simulation) = generate_test_simulation(config)
    t = simulation.integrator.t
    perturb!(Y, p, t)
    ref = reference_fluxes(Y, p)
    (; ᶜcp, ᶜT, ᶜΦ, ᶜh_lv, ᶜh_iv, ᶜq_lcl, ᶜq_rai, ᶜq_liq, ᶜq_ice) = ref
    (; ᶜh_vap_plus_Φ, ᶜq_tot) = ref
    ᶜh_tot = p.precomputed.ᶜh_tot
    D = p.atmos.constant_horizontal_diffusion.D

    Yₜ = similar(Y)
    Yₜ .= zero(eltype(Yₜ))
    CA.horizontal_constant_diffusion_tendency!(
        Yₜ, Y, p, t, p.atmos.constant_horizontal_diffusion,
    )
    ᶜflux_dse = @. CA.wdivₕ(Y.c.ρ * D * ᶜcp * CA.gradₕ(ᶜT)) +
       CA.wdivₕ(Y.c.ρ * D * CA.gradₕ(ᶜΦ))
    ᶜflux_cond = @. CA.wdivₕ(Y.c.ρ * D * ᶜh_lv * CA.gradₕ(ᶜq_liq)) +
       CA.wdivₕ(Y.c.ρ * D * ᶜh_iv * CA.gradₕ(ᶜq_ice))
    ᶜflux_water = @. CA.wdivₕ(Y.c.ρ * D * ᶜh_vap_plus_Φ * CA.gradₕ(ᶜq_tot))
    ᶜflux_h_tot = @. CA.wdivₕ(Y.c.ρ * D * CA.gradₕ(ᶜh_tot))
    ᶜρq_lcl_ref = @. CA.wdivₕ(Y.c.ρ * D * CA.gradₕ(ᶜq_lcl))
    ᶜρq_rai_ref = @. CA.wdivₕ(Y.c.ρ * D * CA.gradₕ(ᶜq_rai))
    check_split(Yₜ.c.ρe_tot, ᶜflux_dse, ᶜflux_cond, ᶜflux_water, ᶜflux_h_tot)
    check_water_distribution(Yₜ, Y, ᶜρq_lcl_ref, ᶜρq_rai_ref)
end

@testset "AMD energy tendency is finite and nonzero" begin
    config = les_box_config("les_energy_split_amd"; amd_les = true)
    (; Y, p, simulation) = generate_test_simulation(config)
    t = simulation.integrator.t
    perturb!(Y, p, t; velocity = true)
    Yₜ = similar(Y)
    Yₜ .= zero(eltype(Yₜ))
    CA.amd_tendency!(Yₜ, Y, p, t, p.atmos.amd_les)
    @test all(isfinite, parent(Yₜ.c.ρe_tot))
    @test all(isfinite, parent(Yₜ.c.ρq_tot))
    @test maximum(abs, parent(Yₜ.c.ρe_tot)) > 0
    @test maximum(abs, parent(Yₜ.c.ρq_tot)) > 0
    check_water_distribution(Yₜ, Y)
end

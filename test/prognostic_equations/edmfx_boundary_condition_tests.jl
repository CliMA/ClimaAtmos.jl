#=
Unit tests for the PROPHET surface boundary condition
(`edmfx_boundary_condition.jl`):
- `effective_sfc_buoyancy_flux`: TKE-assisted convective velocity floor gated
  strictly on upward surface total-enthalpy and total-water fluxes.
- `effective_sfc_obukhov_and_ustar`: consistent convective Obukhov length and
  calm-wind friction-velocity floor when TKE launch overrides a non-convective
  surface buoyancy flux.
- `sgs_scalar_first_interior_bc`: positive tail increment gated on upward
  scalar flux as well as positive effective buoyancy flux.
- `set_edmfx_surface_conditions!`: 3D extruded-space execution, default `0`-ULP
  inactivity, rain-cooled moist launch activation, stable-layer suppression,
  and zero allocations.
=#

using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaParams as CP

include(joinpath(@__DIR__, "..", "test_helpers.jl"))

function _measure_edmf_bc_allocs(f!, args...)
    f!(args...)
    return @allocated f!(args...)
end

@testset "EDMFX surface TKE launch and guards: $FT" for FT in (Float32, Float64)
    z_i = FT(1000)
    tke = FT(0.64)
    c_tke = FT(0.38)
    w_tke = c_tke * sqrt(tke)
    bf_tke = w_tke^3 / z_i
    vkc = FT(0.4)

    # Inactive when c_tke_w == 0.
    @test @inferred(
        CA.effective_sfc_buoyancy_flux(
            FT(-2e-4), tke, FT(135), FT(6e-5), zero(FT), z_i,
        )
    ) === FT(-2e-4)

    # Rain-cooled wet surface: negative virtual buoyancy flux, upward h_tot and q_tot.
    bf_eff = @inferred(
        CA.effective_sfc_buoyancy_flux(
            FT(-2e-4), tke, FT(135), FT(6e-5), c_tke, z_i,
        )
    )
    @test bf_eff ≈ bf_tke rtol = 10 * eps(FT)

    # Strongly convective surface exceeding bf_tke keeps sfc_buoyancy_flux.
    @test CA.effective_sfc_buoyancy_flux(
        FT(5e-3), tke, FT(200), FT(8e-5), c_tke, z_i,
    ) === FT(5e-3)

    # Genuinely stable or drying surfaces (h_tot flux ≤ 0 or q_tot flux ≤ 0): off.
    @test CA.effective_sfc_buoyancy_flux(
        FT(-2e-4), tke, FT(-10), FT(6e-5), c_tke, z_i,
    ) === FT(-2e-4)
    @test CA.effective_sfc_buoyancy_flux(
        FT(-2e-4), tke, zero(FT), FT(6e-5), c_tke, z_i,
    ) === FT(-2e-4)
    @test CA.effective_sfc_buoyancy_flux(
        FT(-2e-4), tke, FT(135), FT(-1e-5), c_tke, z_i,
    ) === FT(-2e-4)
    @test CA.effective_sfc_buoyancy_flux(
        FT(-2e-4), FT(-0.1), FT(135), FT(6e-5), c_tke, z_i,
    ) === zero(FT)

    # Obukhov length and ustar guard.
    @test @inferred(
        CA.effective_sfc_obukhov_and_ustar(
            FT(50), FT(0.2), FT(-2e-4), bf_eff, zero(FT), vkc,
        )
    ) === (FT(50), FT(0.2))
    @test CA.effective_sfc_obukhov_and_ustar(
        FT(-40), FT(0.2), FT(1e-3), FT(1e-3), c_tke, vkc,
    ) === (FT(-40), FT(0.2))

    L_eff, u_eff = CA.effective_sfc_obukhov_and_ustar(
        FT(50), FT(0.2), FT(-2e-4), bf_eff, c_tke, vkc,
    )
    @test u_eff === FT(0.2)
    @test L_eff ≈ -(FT(0.2)^3) / (vkc * bf_eff) rtol = 10 * eps(FT)
    @test L_eff < zero(FT)

    # Calm-wind floor (ustar < 5e-3 m/s) keeps L_eff < 0 and variance finite.
    L_calm, u_calm = CA.effective_sfc_obukhov_and_ustar(
        FT(1e4), zero(FT), FT(-1e-4), bf_eff, c_tke, vkc,
    )
    @test u_calm === FT(5e-3)
    @test L_calm ≈ -(FT(5e-3)^3) / (vkc * bf_eff) rtol = 10 * eps(FT)
    @test isfinite(L_calm) && L_calm < zero(FT)

    # 3D space test of sgs_scalar_first_interior_bc and set_edmfx_surface_conditions!.
    (; cent_space, face_space) = get_cartesian_spaces(; FT)
    sfc_face = Fields.level(Fields.coordinate_field(face_space), Fields.half)
    sfc_space = axes(sfc_face)
    sfc_lg_field = Fields.local_geometry_field(sfc_face)
    lg_pt = Fields.field_values(sfc_lg_field)[CartesianIndex(1, 1, 1, 1, 1)]

    # Calm-wind variance remains finite, and downward scalar flux gets no +√σ² tail.
    q_calm = CA.sgs_scalar_first_interior_bc(
        FT(14), FT(1.15), FT(0.05), FT(0.015), bf_eff, FT(6e-5),
        u_calm, L_calm, lg_pt,
    )
    @test isfinite(q_calm) && q_calm > FT(0.015)
    @test CA.sgs_scalar_first_interior_bc(
        FT(14), FT(1.15), FT(0.05), FT(0.015), FT(1e-3), FT(-2e-5),
        FT(0.2), FT(-30), lg_pt,
    ) === FT(0.015)
    @test CA.sgs_scalar_first_interior_bc(
        FT(14), FT(1.15), FT(0.05), FT(0.015), FT(1e-3), zero(FT),
        FT(0.2), FT(-30), lg_pt,
    ) === FT(0.015)

    # Build a 3D FieldVector state for set_edmfx_surface_conditions!.
    ρ0 = FT(1.15)
    q0 = FT(0.015)
    h0 = FT(3.35e5)
    Y_c = broadcast(
        _ -> (;
            ρ = ρ0,
            ρq_tot = ρ0 * q0,
            ρtke = ρ0 * tke,
            sgsʲs = ((; ρa = ρ0 * FT(0.01), mse = h0, q_tot = q0),),
        ),
        zeros(cent_space),
    )
    Y_f = broadcast(
        u3 -> (; u₃ = Geometry.Covariant3Vector(u3)),
        zeros(face_space),
    )
    Y = Fields.FieldVector(; c = Y_c, f = Y_f)

    lvl1 = Fields.level(Y.c, 1)
    ρ_flux_h_up = similar(sfc_face, CA.C3{FT})
    ρ_flux_q_up = similar(sfc_face, CA.C3{FT})
    ρ_flux_h_down = similar(sfc_face, CA.C3{FT})
    @. ρ_flux_h_up = FT(135) * CA.C3(CA.unit_c3_data(sfc_lg_field))
    @. ρ_flux_q_up = FT(6e-5) * CA.C3(CA.unit_c3_data(sfc_lg_field))
    @. ρ_flux_h_down = FT(-20) * CA.C3(CA.unit_c3_data(sfc_lg_field))

    function make_bc_cache(c_tke_val, ρ_flux_h)
        td = CP.create_toml_dict(FT)
        td.data["sfc_tke_wstar_coeff"] =
            Dict{String, Any}("value" => c_tke_val, "type" => "float")
        params = CA.ClimaAtmosParameters(td)
        obukhov_field = fill(FT(50), sfc_space)
        return (;
            params,
            atmos = (; turbconv_model = CA.PrognosticEDMFX{1, true}(FT(0.5))),
            precomputed = (;
                sfc_mass_flux_sourceʲs = similar(lvl1, Tuple{FT}),
                sfc_mse_buoyantʲs = similar(lvl1, Tuple{FT}),
                sfc_q_tot_buoyantʲs = similar(lvl1, Tuple{FT}),
                ᶜρʲs = broadcast(_ -> (ρ0,), zeros(cent_space)),
                ᶜK = fill(FT(2.0), cent_space),
                ᶜh_tot = fill(h0 + FT(2.0), cent_space),
                ρtke_flux = similar(sfc_face, CA.C3{FT}),
                sfc_conditions = (;
                    ustar = fill(FT(0.25), sfc_space),
                    obukhov_length = obukhov_field,
                    buoyancy_flux = fill(FT(-2e-4), sfc_space),
                    ρ_flux_h_tot = ρ_flux_h,
                    ρ_flux_q_tot = ρ_flux_q_up,
                ),
            ),
        )
    end

    # 1. Default c_tke_w = 0: zero surface launch under negative buoyancy_flux, 0 allocs.
    p_def = make_bc_cache(zero(FT), ρ_flux_h_up)
    CA.set_edmfx_surface_conditions!(Y, p_def)
    @test _measure_edmf_bc_allocs(CA.set_edmfx_surface_conditions!, Y, p_def) == 0
    @test all(
        ==(zero(FT)),
        Array(parent(p_def.precomputed.sfc_mass_flux_sourceʲs.:(1))),
    )
    @test all(==(h0), Array(parent(p_def.precomputed.sfc_mse_buoyantʲs.:(1))))
    @test all(==(q0), Array(parent(p_def.precomputed.sfc_q_tot_buoyantʲs.:(1))))

    # 2. Active c_tke_w = 0.38 under rain-cooled wet surface: launches moist thermals,
    #    leaves sfc_conditions.obukhov_length unmutated, and allocates 0 bytes.
    p_on = make_bc_cache(c_tke, ρ_flux_h_up)
    CA.set_edmfx_surface_conditions!(Y, p_on)
    @test _measure_edmf_bc_allocs(CA.set_edmfx_surface_conditions!, Y, p_on) == 0
    mf_arr = Array(parent(p_on.precomputed.sfc_mass_flux_sourceʲs.:(1)))
    mse_arr = Array(parent(p_on.precomputed.sfc_mse_buoyantʲs.:(1)))
    qt_arr = Array(parent(p_on.precomputed.sfc_q_tot_buoyantʲs.:(1)))
    @test all(>(zero(FT)), mf_arr)
    @test all(>(h0), mse_arr)
    @test all(>(q0), qt_arr)
    @test all(
        ==(FT(50)),
        Array(parent(p_on.precomputed.sfc_conditions.obukhov_length)),
    )

    # 3. Genuinely stable surface (downward h_tot flux): TKE floor stays off even with c_tke_w > 0.
    p_stable = make_bc_cache(c_tke, ρ_flux_h_down)
    CA.set_edmfx_surface_conditions!(Y, p_stable)
    @test all(
        ==(zero(FT)),
        Array(parent(p_stable.precomputed.sfc_mass_flux_sourceʲs.:(1))),
    )
end

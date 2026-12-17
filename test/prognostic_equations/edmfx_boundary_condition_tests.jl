#=
Unit tests for the PROPHET surface TKE launch (`edmfx_boundary_condition.jl`):
`effective_sfc_buoyancy_flux`, `effective_sfc_obukhov_and_ustar`, and their
wiring into `set_edmfx_surface_conditions!`.
=#

using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaParams as CP

include(joinpath(@__DIR__, "..", "test_helpers.jl"))

function _measure_edmf_bc_allocs(f!, args...)
    f!(args...)
    return @allocated f!(args...)
end

@testset "EDMFX surface TKE launch: $FT" for FT in (Float32, Float64)
    z_i = FT(1000)
    tke = FT(0.64)
    c_tke = FT(0.38)
    c_tke_b = FT(0.1)
    bf_tke = (c_tke * sqrt(tke))^3 / z_i
    vkc = FT(0.4)
    bf_eff(bf; c = c_tke, h = FT(135), q = FT(6e-5)) =
        CA.effective_sfc_buoyancy_flux(bf, tke, h, q, c, z_i, c_tke_b)

    # Buoyancy-flux floor: off by default and under a downward enthalpy or water
    # flux, tapered to zero by negative buoyancy flux, and not binding above it.
    @test @inferred(bf_eff(FT(-2e-4); c = zero(FT))) === FT(-2e-4)
    @test bf_eff(FT(-2e-4); h = FT(-10)) === FT(-2e-4)
    @test bf_eff(FT(-2e-4); q = FT(-1e-5)) === FT(-2e-4)
    @test bf_eff(FT(-2e-4)) ≈ bf_tke - c_tke_b * FT(2e-4) rtol = 10 * eps(FT)
    @test abs(bf_eff(-bf_tke / c_tke_b)) <= 10 * eps(FT) * bf_tke
    @test bf_eff(FT(5e-3)) === FT(5e-3)

    # Obukhov length and ustar: unchanged where the floor does not bind; the
    # convective L of bf_eff where it binds, with the calm-wind ustar floor and
    # no jump as the surface buoyancy flux crosses zero.
    @test @inferred(
        CA.effective_sfc_obukhov_and_ustar(
            FT(-40), FT(0.2), FT(1e-3), FT(1e-3), vkc,
        )
    ) === (FT(-40), FT(0.2))
    B = bf_eff(FT(-2e-4))
    L, u = CA.effective_sfc_obukhov_and_ustar(FT(50), FT(0.2), FT(-2e-4), B, vkc)
    @test u === FT(0.2)
    @test L ≈ -FT(0.2)^3 / (vkc * B) rtol = 10 * eps(FT)
    _, u_calm =
        CA.effective_sfc_obukhov_and_ustar(FT(50), zero(FT), FT(-2e-4), B, vkc)
    @test u_calm === FT(5e-3)
    δ = bf_tke / 10^4
    L_below, _ = CA.effective_sfc_obukhov_and_ustar(
        FT(1e4), FT(0.2), -δ, bf_eff(-δ), vkc,
    )
    L_above, _ = CA.effective_sfc_obukhov_and_ustar(
        -FT(0.2)^3 / (vkc * δ), FT(0.2), δ, bf_eff(δ), vkc,
    )
    @test L_below ≈ L_above rtol = FT(1e-3)

    # set_edmfx_surface_conditions! under negative surface buoyancy flux with
    # upward enthalpy and water fluxes: no launch by default, a moist launch with
    # c_tke_w > 0, and no allocations either way.
    (; cent_space, face_space) = get_cartesian_spaces(; FT)
    sfc_face = Fields.level(Fields.coordinate_field(face_space), Fields.half)
    sfc_space = axes(sfc_face)
    sfc_lg_field = Fields.local_geometry_field(sfc_face)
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
    ρ_flux_h = similar(sfc_face, CA.C3{FT})
    ρ_flux_q = similar(sfc_face, CA.C3{FT})
    @. ρ_flux_h = FT(135) * CA.C3(CA.unit_c3_data(sfc_lg_field))
    @. ρ_flux_q = FT(6e-5) * CA.C3(CA.unit_c3_data(sfc_lg_field))

    for (c_tke_val, launches) in ((zero(FT), false), (c_tke, true))
        td = CP.create_toml_dict(FT)
        td.data["sfc_tke_wstar_coeff"] =
            Dict{String, Any}("value" => c_tke_val, "type" => "float")
        p = (;
            params = CA.ClimaAtmosParameters(td),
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
                    obukhov_length = fill(FT(50), sfc_space),
                    buoyancy_flux = fill(FT(-2e-4), sfc_space),
                    ρ_flux_h_tot = ρ_flux_h,
                    ρ_flux_q_tot = ρ_flux_q,
                ),
            ),
        )
        @test _measure_edmf_bc_allocs(CA.set_edmfx_surface_conditions!, Y, p) == 0
        mf = Array(parent(p.precomputed.sfc_mass_flux_sourceʲs.:(1)))
        mse = Array(parent(p.precomputed.sfc_mse_buoyantʲs.:(1)))
        q_tot = Array(parent(p.precomputed.sfc_q_tot_buoyantʲs.:(1)))
        if launches
            @test all(>(zero(FT)), mf)
            @test all(>(h0), mse)
            @test all(>(q0), q_tot)
        else
            @test all(iszero, mf)
            @test all(==(h0), mse)
            @test all(==(q0), q_tot)
        end
    end
end

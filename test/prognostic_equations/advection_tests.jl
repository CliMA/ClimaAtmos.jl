#=
Advection operator tests for ClimaAtmos.jl

Impenetrable boundary condition: the state filter must ensure ᶠu³ = 0 at
both the surface and model top. Over sloped terrain-following coordinates
this is non-trivial because the horizontal wind projects onto the vertical
contravariant component (ᶠuₕ³ ≠ 0).

See src/cache/precomputed_quantities.jl for set_impenetrable_column_velocities!.
=#

using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaCore: Fields, Spaces, Geometry

include("../test_helpers.jl")

@testset "Impenetrable boundary condition over topography" begin
    # Uniform 10 m/s wind over a Schar mountain with linear mesh warping, so
    # coordinate surfaces are sloped up to the model top and ᶠuₕ³ ≠ 0 there.
    config = CA.AtmosConfig(
        Dict(
            "config" => "plane",
            "z_stretch" => false,
            "initial_condition" => "ConstantBuoyancyFrequencyProfile",
            "topography" => "Schar",
            "mesh_warp_type" => "Linear",
            "FLOAT_TYPE" => "Float64",
            "x_max" => 100e3,
            "x_elem" => 8,
            "z_max" => 21e3,
            "z_elem" => 20,
            "dt" => "1secs",
            "t_end" => "10secs",
            "output_default_diagnostics" => false,
        );
        job_id = "advection_boundary_test",
    )
    (; Y, p, simulation) = generate_test_simulation(config)
    FT = eltype(Y)

    # The state filter must cancel the vertical contravariant projection of
    # the horizontal wind at both boundaries, so that the total contravariant
    # velocity ᶠu³ vanishes there even over sloped coordinate surfaces.
    (; ᶠu³) = p.precomputed
    ᶠuₕ³ = Base.materialize(CA.compute_ᶠuₕ³(Y.c.uₕ, Y.c.ρ))
    top_level = Spaces.nlevels(axes(Y.c)) + CA.half
    for level in (CA.half, top_level)
        u³_boundary = Fields.level(ᶠu³.components.data.:1, level)
        uₕ³_boundary = Fields.level(ᶠuₕ³.components.data.:1, level)
        max_uₕ³ = maximum(abs, parent(uₕ³_boundary))
        # Nonzero uₕ³ at the boundary is what makes this test non-vacuous.
        @test max_uₕ³ > 0
        @test maximum(abs, parent(u³_boundary)) <= 100 * eps(FT) * max_uₕ³
    end
end

@testset "Impenetrable boundary condition for PrognosticEDMFX over topography" begin
    config = CA.AtmosConfig(
        Dict(
            "config" => "plane",
            "z_stretch" => false,
            "initial_condition" => "ConstantBuoyancyFrequencyProfile",
            "topography" => "Schar",
            "mesh_warp_type" => "Linear",
            "FLOAT_TYPE" => "Float64",
            "x_max" => 100e3,
            "x_elem" => 8,
            "z_max" => 21e3,
            "z_elem" => 12,
            "microphysics_model" => "1M",
            "turbconv" => "prognostic_edmfx",
            "prognostic_tke" => true,
            "dt" => "1secs",
            "t_end" => "10secs",
            "output_default_diagnostics" => false,
        );
        job_id = "advection_boundary_edmfx_test",
    )
    (; Y, p) = generate_test_simulation(config)
    FT = eltype(Y)

    # Exercise both the fused PrognosticEDMFX+1M loop and the grid-mean loop
    # with drafts (`set_implicit_precomputed_quantities!`).
    for refresh! in (
        CA.set_implicit_precomputed_quantities_core!,
        CA.set_implicit_precomputed_quantities!,
    )
        # Seed distinct interior and boundary vertical velocities so boundary
        # enforcement and interior preservation are both tested non-trivially.
        ᶠz = Fields.coordinate_field(Y.f).z
        zmax = Spaces.z_max(axes(ᶠz))
        @. Y.f.u₃ = Geometry.Covariant3Vector(FT(0.25) + FT(0.5) * ᶠz / zmax)
        @. Y.f.sgsʲs.:(1).u₃ =
            Geometry.Covariant3Vector(FT(1.5) + FT(0.75) * ᶠz / zmax)
        u₃_before = copy(Y.f.u₃)
        u₃1_before = copy(Y.f.sgsʲs.:(1).u₃)

        refresh!(Y, p, FT(0))

        n_levels = Spaces.nlevels(axes(Y.c))
        top_level = n_levels + CA.half
        ᶠuₕ³ = Base.materialize(CA.compute_ᶠuₕ³(Y.c.uₕ, Y.c.ρ))
        for level in (CA.half, top_level)
            u³_boundary = Fields.level(p.precomputed.ᶠu³.components.data.:1, level)
            uₕ³_boundary = Fields.level(ᶠuₕ³.components.data.:1, level)
            max_uₕ³ = maximum(abs, parent(uₕ³_boundary))
            @test max_uₕ³ > 0
            @test maximum(abs, parent(u³_boundary)) <= 100 * eps(FT) * max_uₕ³
            @test Array(parent(Fields.level(Y.f.sgsʲs.:(1).u₃, level))) ==
                  Array(parent(Fields.level(Y.f.u₃, level)))
        end
        for k in 1:(n_levels - 1)
            lvl = k + CA.half
            @test Array(parent(Fields.level(Y.f.u₃, lvl))) ==
                  Array(parent(Fields.level(u₃_before, lvl)))
            @test Array(parent(Fields.level(Y.f.sgsʲs.:(1).u₃, lvl))) ==
                  Array(parent(Fields.level(u₃1_before, lvl)))
        end
    end
end

# Unit tests of the updraft overshoot cut (`edmfx_overshoot_cut`,
# `_cut_overshoot_u3!`) on single columns with unit grid spacing, where the face
# value of `ρ_diff` is the mean of the two adjacent cells.
using Test

import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore: Domains, Fields, Geometry, Meshes, Spaces

import ClimaAtmos as CA

# Returns the face velocity after the cut, for cell `ρ_diff` and face `u₃` values.
function cut_column(::Type{FT}, ρ_diff, u, ε) where {FT}
    nc = length(ρ_diff)
    domain = Domains.IntervalDomain(
        Geometry.ZPoint{FT}(0),
        Geometry.ZPoint{FT}(nc);
        boundary_names = (:bottom, :top),
    )
    mesh = Meshes.IntervalMesh(domain; nelems = nc)
    ᶜspace = Spaces.CenterFiniteDifferenceSpace(ClimaComms.device(), mesh)
    ᶠspace = Spaces.FaceFiniteDifferenceSpace(ᶜspace)
    ᶜρ_diff = Fields.Field(FT, ᶜspace)
    ᶠu3 = Fields.Field(FT, ᶠspace)
    parent(ᶜρ_diff) .= reshape(FT.(ρ_diff), :, 1)
    parent(ᶠu3) .= reshape(FT.(u), :, 1)
    CA._cut_overshoot_u3!(ᶠu3, ᶜρ_diff, FT(ε))
    return vec(Array(parent(ᶠu3)))
end

@testset "Updraft overshoot cut" begin
    for FT in (Float32, Float64)
        ε = FT(0.1)
        # Buoyant cells 1–3, a negatively buoyant layer (cells 4–5) that the
        # draft crosses, buoyant cell 6, and an overshoot into cells 7–9 where
        # the draft stops at the top face. Face buoyancy `ρ_diff`:
        # (0, -2, -2, -½, 1, -½, -½, 1, 1, 0).
        ρ_diff = [-2, -2, -2, 1, 1, -2, 1, 1, 1]
        u = FT[0.5, 1, 1.5, 1.5, 1.2, 1.2, 1.1, 0.8, 0.4, 0]
        expected = copy(u)
        expected[8] = ε * u[8]  # lowest overshoot face keeps the fraction ε
        expected[9] = 0         # faces above it are closed
        @test cut_column(FT, ρ_diff, u, ε) == expected

        # Without an overshoot (the draft stops at a buoyant face), nothing changes.
        ρ_diff_buoyant = [-2, -2, -2, 1, 1, -2, -2, -2, -2]
        @test cut_column(FT, ρ_diff_buoyant, u, ε) == u

        # An overshoot that reaches down to the surface face, which never counts
        # as negatively buoyant: face 3 is closed, and face 2 is the lowest
        # overshoot face.
        ρ_diff_stable = [1, 1, 1, 1]
        u_stable = FT[0.5, 0.3, 0.2, 0, 0]
        expected_stable = FT[0.5, ε * FT(0.3), 0, 0, 0]
        @test cut_column(FT, ρ_diff_stable, u_stable, ε) == expected_stable

        # ε = 0 closes the whole overshoot.
        expected0 = copy(u)
        expected0[8] = 0
        expected0[9] = 0
        @test cut_column(FT, ρ_diff, u, zero(FT)) == expected0
    end
end

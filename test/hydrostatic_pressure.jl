using Test
import ClimaAtmos as CA
import ClimaCore: Fields

# In a dry isothermal atmosphere, p = p_sfc * exp(-g z / (R_d T)) exactly, on deep
# and shallow grids alike, because gravity does not depend on height
@testset "Hydrostatic pressure, deep_atmosphere = $deep_atmosphere" for deep_atmosphere in
                                                                        (true, false)
    FT = Float64
    grid = CA.SphereGrid(
        FT;
        h_elem = 2,
        z_elem = 20,
        z_max = 60000.0,
        z_stretch = false,
        deep_atmosphere,
    )
    (; center_space, face_space) = CA.get_spaces(grid)
    thermo_params = CA.Parameters.thermodynamics_params(CA.ClimaAtmosParameters(FT))

    T, p_sfc = FT(250), FT(1e5)
    ᶜT = fill(T, center_space)
    ᶜq = zeros(center_space)
    p_sfc_field = Fields.level(fill(p_sfc, face_space), Fields.half)
    ᶠp = CA.Setups.hydrostatic_pressure(
        p_sfc_field, ᶜT, ᶜq, ᶜq, ᶜq, face_space, thermo_params,
    )

    R_d = CA.TD.Parameters.R_d(thermo_params)
    ᶠz = Fields.coordinate_field(face_space).z
    expected = @. p_sfc * exp(-thermo_params.grav * ᶠz / (R_d * T))
    @test maximum(abs.(ᶠp ./ expected .- 1)) < 1e-10
end

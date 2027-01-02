using Test
import ClimaAtmos as CA
import ClimaCore: Fields
import ClimaUtilities.SpaceVaryingInputs
import Interpolations as Intp
import NCDatasets as NC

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

# The file's surface is 1 km above the model's. In an atmosphere with a constant
# lapse rate, p = p₀ (T / T₀)^(g / (R_d Γ)), so the pressure at the model surface and
# aloft is known
@testset "Surface pressure where the model and file surfaces differ" begin
    FT = Float64
    grid = CA.SphereGrid(FT; h_elem = 2, z_elem = 100, z_max = 20000.0, z_stretch = false)
    (; center_space, face_space) = CA.get_spaces(grid)
    thermo_params = CA.Parameters.thermodynamics_params(CA.ClimaAtmosParameters(FT))
    R_d = CA.TD.Parameters.R_d(thermo_params)
    grav = thermo_params.grav

    p₀, T₀, Γ, z_sfc = 1e5, 290.0, 0.0065, 1000.0
    temperature(z) = T₀ - Γ * z
    pressure(z) = p₀ * (temperature(z) / T₀)^(grav / (R_d * Γ))

    (lon, lat, z) = (collect(0.0:30:330), collect(-90.0:30:90), collect(0.0:50:20000))
    function write_file(path; with_p_3d)
        NC.NCDataset(path, "c") do ds
            for (name, values) in (("lon", lon), ("lat", lat), ("z", z))
                NC.defDim(ds, name, length(values))
                NC.defVar(ds, name, values, (name,))
            end
            profiles = Dict("p" => _ -> pressure(z_sfc), "z_sfc" => _ -> z_sfc)
            with_p_3d && (profiles["p_3d"] = pressure)
            for (name, profile) in profiles
                data = [profile(zₖ) for _ in lon, _ in lat, zₖ in z]
                NC.defVar(ds, name, data, ("lon", "lat", "z"))
            end
        end
        return path
    end

    ᶜT = temperature.(Fields.coordinate_field(center_space).z)
    ᶜq = zeros(center_space)
    Y = (; c = ᶜT, f = zeros(face_space))
    regridder_kwargs = (;
        extrapolation_bc = (Intp.Periodic(), Intp.Flat(), Intp.Flat()),
        interpolation_method = Intp.Linear(),
    )
    svi_kwargs = (; regridder_type = :InterpolationsRegridder, regridder_kwargs)
    surface_pressure(path) = CA.Setups.surface_pressure_from_file(
        path, face_space, Y, ᶜT, ᶜq, ᶜq, ᶜq, thermo_params, regridder_kwargs, svi_kwargs,
    )

    mktempdir() do dir
        # With `p_3d`, the integrated pressure matches the file in the whole column
        p_sfc = surface_pressure(write_file(joinpath(dir, "p_3d.nc"); with_p_3d = true))
        @test all(isapprox.(parent(p_sfc), p₀; rtol = 1e-10))
        ᶠp = CA.Setups.hydrostatic_pressure(
            p_sfc, ᶜT, ᶜq, ᶜq, ᶜq, face_space, thermo_params,
        )
        expected = pressure.(Fields.coordinate_field(face_space).z)
        @test maximum(abs.(ᶠp ./ expected .- 1)) < 1e-4

        # Without it, one isothermal step from the file's surface to the model's
        p_sfc = surface_pressure(write_file(joinpath(dir, "p.nc"); with_p_3d = false))
        one_step = pressure(z_sfc) * exp(grav * z_sfc / (R_d * temperature(100.0)))
        @test all(isapprox.(parent(p_sfc), one_step; rtol = 1e-6))
    end
end

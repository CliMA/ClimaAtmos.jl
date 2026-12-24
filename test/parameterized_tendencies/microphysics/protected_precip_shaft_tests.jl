#=
Tests of the protected convective precipitation shafts of the coupled 1M EDMFX
sweep: the export fraction and the gate on the snow export, the connected
cloud depth, conservation and realizability of a step, and the agreement of
the worklist kernels with the column sweep.
=#

using Test
import ClimaAtmos as CA
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore: Fields, Geometry, Operators, Spaces

const TD = CA.TD
const CAP = CA.CAP

function make_params(::Type{FT}, overrides = (;)) where {FT}
    td = CA.create_toml_dict(FT)
    for (k, v) in pairs(overrides)
        td.data[String(k)] = Dict{Any, Any}("value" => FT(v), "type" => "float")
    end
    return CA.ClimaAtmosParameters(td)
end

# Connected depth `H[k] = Σ_j d[j] min_{m between k and j} b[m]` by direct
# summation, the reference for `CA.connected_depth_two_pass!`.
function reference_connected_depth!(H, b, d)
    n = length(b)
    for k in 1:n
        H[k] = zero(eltype(H))
        b[k] > 0 || continue
        H[k] = b[k] * d[k]
        for js in ((k - 1):-1:1, (k + 1):n)
            b_min = b[k]
            for j in js
                b_min = min(b_min, b[j])
                b_min > 0 || break
                H[k] += b_min * d[j]
            end
        end
    end
    return H
end

# Column integrals of dry air, total water, and total energy, with the
# integral of `|ρe_tot|` as the scale of the energy tolerance.
function column_budgets(Y, p)
    FT = eltype(Y)
    sfc_space = axes(p.precomputed.surface_rain_flux)
    function integral(ᶜx)
        ∫x = Fields.Field(FT, sfc_space)
        Operators.column_integral_definite!(∫x, ᶜx)
        return Array(parent(∫x))
    end
    water = integral(Y.c.ρq_tot)
    return (;
        dry_air = integral(Y.c.ρ) .- water,
        water,
        energy = integral(Y.c.ρe_tot),
        abs_energy = integral(abs.(Y.c.ρe_tot)),
    )
end

# Water and energy [per m²] that a step of length `dt` adds to a column
# through the surface. The surface fluxes are negative downward.
function surface_gain(p, dt)
    (; surface_rain_flux, surface_snow_flux) = p.precomputed
    (; col_integrated_precip_energy_tendency) = p.precomputed
    return (;
        water = dt .* Array(parent(surface_rain_flux .+ surface_snow_flux)),
        energy = dt .* Array(parent(col_integrated_precip_energy_tendency)),
    )
end

# State and cache of a 2 × 2-element box of 20 levels for
# `step_coupled_microphysics_sedimentation!`. The columns with
# `x ≥ x_max / 2` hold a deep convective cloud between 1.5 and 10.8 km, those
# with `x < x_max / 2` and `y ≥ x_max / 2` a shallow one between 1.5 and
# 3.3 km, and the rest are clear. The lower troposphere is above freezing,
# so the shafts melt snow and release precipitation below the clouds.
function build_3d_edmfx_1m_state(::Type{FT}; params_overrides = (;)) where {FT}
    nz = 20
    z_max = FT(12000)
    x_max = FT(20000)
    ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    box_grid = CA.BoxGrid(
        FT;
        context = ctx,
        x_elem = 2,
        x_max,
        y_elem = 2,
        y_max = x_max,
        z_elem = nz,
        z_max,
        nh_poly = 2,
        z_stretch = false,
    )
    spaces = CA.get_spaces(box_grid)
    cspace, fspace = spaces.center_space, spaces.face_space
    params = make_params(FT, params_overrides)
    tps = CAP.thermodynamics_params(params)

    turbconv_model = CA.PrognosticEDMFX{1, false}(FT(0.1))
    water = (;
        terminal_velocity_liquid = CA.StokesTerminalVelocity(),
        terminal_velocity_ice = CA.Chen2022TerminalVelocity(),
        terminal_velocity_rain = CA.Chen2022TerminalVelocity(),
        terminal_velocity_snow = CA.Chen2022TerminalVelocity(),
    )
    sgs_quad = CA.SGSQuadrature(
        FT;
        quadrature_order = 2,
        distribution = CA.GaussianSGS(),
    )
    atmos = (;
        numerics = CA.AtmosNumerics(),
        microphysics_model = CA.NonEquilibriumMicrophysics1M(),
        turbconv_model,
        sgs_quadrature = sgs_quad,
        water,
        cosp = nothing,
    )

    zc = Fields.coordinate_field(cspace).z
    xc = Fields.coordinate_field(cspace).x
    yc = Fields.coordinate_field(cspace).y
    zf = Fields.coordinate_field(fspace).z

    ᶜρ = @. FT(1.15) * exp(-zc / FT(8500))
    ᶜT = @. max(FT(215), FT(296) - FT(6.8e-3) * zc + FT(1.5) * sin(FT(2π) * xc / x_max))
    ᶜp = @. TD.air_pressure(tps, ᶜT, ᶜρ, zero(FT), zero(FT), zero(FT))

    ᶜis_deep = @. (xc >= x_max / FT(2)) & (zc >= FT(1500)) & (zc <= FT(10800))
    ᶜis_shallow =
        @. (xc < x_max / FT(2)) & (yc >= x_max / FT(2)) & (zc >= FT(1500)) &
           (zc <= FT(3300))
    ᶜin_cloud = @. ᶜis_deep | ᶜis_shallow

    ᶜq_lcl_up = @. ifelse(ᶜin_cloud & (ᶜT >= FT(265)), FT(1.2e-3), zero(FT))
    ᶜq_icl_up = @. ifelse(ᶜin_cloud & (ᶜT < FT(273)), FT(8.0e-4), zero(FT))
    ᶜq_rai_up = @. ifelse(ᶜin_cloud & (ᶜT >= FT(268)), FT(1.5e-3), zero(FT))
    ᶜq_sno_up = @. ifelse(ᶜin_cloud & (ᶜT < FT(276)), FT(1.2e-3), zero(FT))
    ᶜq_vap_up = @. ifelse(
        ᶜin_cloud,
        TD.q_vap_saturation(tps, ᶜT, ᶜρ),
        FT(0.4) * TD.q_vap_saturation(tps, ᶜT, ᶜρ),
    )
    ᶜq_tot_up = @. ᶜq_vap_up + ᶜq_lcl_up + ᶜq_icl_up + ᶜq_rai_up + ᶜq_sno_up
    ᶜa1 = @. ifelse(
        ᶜin_cloud,
        FT(0.06) + FT(0.02) * cos(FT(2π) * yc / x_max),
        zero(FT),
    )
    ᶜρ1 = @. TD.air_density(
        tps, ᶜT, ᶜp, ᶜq_tot_up, ᶜq_lcl_up + ᶜq_rai_up, ᶜq_icl_up + ᶜq_sno_up,
    )
    ᶜρa1 = @. ᶜa1 * ᶜρ1
    ᶜΦ = @. FT(CAP.grav(params)) * zc
    ᶜmse1 = @. TD.moist_static_energy(
        tps, ᶜT, ᶜΦ, ᶜq_tot_up, ᶜq_lcl_up + ᶜq_rai_up, ᶜq_icl_up + ᶜq_sno_up,
    )

    ᶜq_vap_env = @. ifelse(
        ᶜin_cloud,
        FT(0.75) * TD.q_vap_saturation(tps, ᶜT, ᶜρ),
        FT(0.55) * TD.q_vap_saturation(tps, ᶜT, ᶜρ),
    )
    ᶜq_lcl_env = @. ifelse(ᶜin_cloud & (ᶜT >= FT(268)), FT(2.0e-4), zero(FT))
    ᶜq_icl_env = @. ifelse(ᶜin_cloud & (ᶜT < FT(270)), FT(1.5e-4), zero(FT))
    ᶜq_rai_env = @. ifelse(ᶜin_cloud & (ᶜT >= FT(270)), FT(3.0e-4), zero(FT))
    ᶜq_sno_env = @. ifelse(ᶜin_cloud & (ᶜT < FT(275)), FT(2.5e-4), zero(FT))
    ᶜq_tot_env =
        @. ᶜq_vap_env + ᶜq_lcl_env + ᶜq_icl_env + ᶜq_rai_env + ᶜq_sno_env

    ᶜρa0 = @. ᶜρ - ᶜρa1
    ᶜρq_tot = @. ᶜρa0 * ᶜq_tot_env + ᶜρa1 * ᶜq_tot_up
    ᶜρq_lcl = @. ᶜρa0 * ᶜq_lcl_env + ᶜρa1 * ᶜq_lcl_up
    ᶜρq_icl = @. ᶜρa0 * ᶜq_icl_env + ᶜρa1 * ᶜq_icl_up
    ᶜρq_rai = @. ᶜρa0 * ᶜq_rai_env + ᶜρa1 * ᶜq_rai_up
    ᶜρq_sno = @. ᶜρa0 * ᶜq_sno_env + ᶜρa1 * ᶜq_sno_up

    ᶜuₕ = fill(Geometry.Covariant12Vector(zero(FT), zero(FT)), cspace)
    ᶠu₃ = fill(Geometry.Covariant3Vector(zero(FT)), fspace)
    ᶠu₃_up = @. Geometry.Covariant3Vector(
        ifelse((zf >= FT(1500)) & (zf <= FT(10800)), FT(2.5), zero(FT)),
    )
    ᶜe_int_env = @. TD.internal_energy(
        tps, ᶜT, ᶜq_tot_env, ᶜq_lcl_env + ᶜq_rai_env, ᶜq_icl_env + ᶜq_sno_env,
    )
    ᶜe_int_up = @. TD.internal_energy(
        tps, ᶜT, ᶜq_tot_up, ᶜq_lcl_up + ᶜq_rai_up, ᶜq_icl_up + ᶜq_sno_up,
    )
    ᶜlg = Fields.local_geometry_field(cspace)
    ᶠlg = Fields.local_geometry_field(fspace)
    ᶠ∂ξ³∂x³ = (lg -> parent(lg.∂ξ∂x)[3, 3]).(ᶠlg)
    ᶜu3_c = Operators.InterpolateF2C().(ᶠu₃_up)
    ᶜw1_c = broadcast((v, lg) -> Geometry.UVWVector(v, lg).w, ᶜu3_c, ᶜlg)
    ᶜρe_tot = @. ᶜρa0 * (ᶜe_int_env + ᶜΦ) +
       ᶜρa1 * (ᶜe_int_up + FT(0.5) * ᶜw1_c * ᶜw1_c + ᶜΦ)

    Yc = broadcast(
        (
            ρ,
            uₕ,
            ρe_tot,
            ρq_tot,
            ρq_lcl,
            ρq_icl,
            ρq_rai,
            ρq_sno,
            ρa1,
            mse1,
            qt1,
            ql1,
            qi1,
            qr1,
            qs1,
        ) -> (;
            ρ,
            uₕ,
            ρe_tot,
            ρq_tot,
            ρq_lcl,
            ρq_icl,
            ρq_rai,
            ρq_sno,
            sgsʲs = ((;
                ρa = ρa1,
                mse = mse1,
                q_tot = qt1,
                q_lcl = ql1,
                q_icl = qi1,
                q_rai = qr1,
                q_sno = qs1,
            ),),
        ),
        ᶜρ,
        ᶜuₕ,
        ᶜρe_tot,
        ᶜρq_tot,
        ᶜρq_lcl,
        ᶜρq_icl,
        ᶜρq_rai,
        ᶜρq_sno,
        ᶜρa1,
        ᶜmse1,
        ᶜq_tot_up,
        ᶜq_lcl_up,
        ᶜq_icl_up,
        ᶜq_rai_up,
        ᶜq_sno_up,
    )
    Yf = broadcast(
        (u₃, u₃_up) -> (; u₃, sgsʲs = ((; u₃ = u₃_up),)),
        ᶠu₃,
        ᶠu₃_up,
    )
    Y = Fields.FieldVector(; c = Yc, f = Yf)

    ᶜsgs_moments = broadcast(ᶜin_cloud) do ic
        (;
            sigma_S = ic ? FT(5e-4) : zero(FT),
            λ_lagrange = zero(FT),
            λ_eq = ic ? FT(1e-4) : FT(-1e-2),
        )
    end
    ᶜu⁰ = broadcast(
        lg -> Geometry.Covariant123Vector(
            Geometry.UVWVector(zero(lg.J), zero(lg.J), zero(lg.J)),
            lg,
        ),
        ᶜlg,
    )
    sfc_space = Spaces.level(fspace, Operators.half)
    ᶜcf = @. ifelse(ᶜin_cloud, FT(0.4), zero(FT))
    ᶜcf0 = @. ifelse(ᶜin_cloud, FT(0.35), zero(FT))
    ᶜTT = @. ifelse(ᶜin_cloud, FT(0.25), zero(FT))
    ᶜqq = @. ifelse(ᶜin_cloud, FT(1e-7), zero(FT))
    ᶜcorr = @. ifelse(ᶜin_cloud, FT(-0.5), zero(FT))
    ᶜalpha = @. ifelse(ᶜin_cloud, FT(0.8), zero(FT))
    precomputed = (;
        ᶜu = copy(ᶜu⁰),
        ᶜwₗ = zeros(cspace),
        ᶜwᵢ = zeros(cspace),
        ᶜwᵣ = zeros(cspace),
        ᶜwₛ = zeros(cspace),
        ᶜwₗʲs = (zeros(cspace),),
        ᶜwᵢʲs = (zeros(cspace),),
        ᶜwᵣʲs = (zeros(cspace),),
        ᶜwₛʲs = (zeros(cspace),),
        ᶜρʲs = (ᶜρ1,),
        ᶜTʲs = (copy(ᶜT),),
        ᶜT⁰ = copy(ᶜT),
        ᶜp = ᶜp,
        ᶜu⁰ = ᶜu⁰,
        ᶜcloud_fraction = ᶜcf,
        ᶜcloud_fraction⁰ = ᶜcf0,
        ᶜprecip_frac = zeros(cspace),
        ᶜT′T′ = ᶜTT,
        ᶜq′q′ = ᶜqq,
        ᶜcorr_Tq = ᶜcorr,
        ᶜsgs_moments = ᶜsgs_moments,
        ᶜα = ᶜalpha,
        ᶜρq_rai_sh = zeros(cspace),
        ᶜρq_sno_sh = zeros(cspace),
        ᶜP_sno_sh = zeros(cspace),
        surface_rain_flux = zeros(sfc_space),
        surface_snow_flux = zeros(sfc_space),
        col_integrated_precip_energy_tendency = zeros(sfc_space),
    )
    scratch = CA.temporary_quantities(Y, atmos)
    core = (; ᶜΦ = ᶜΦ, ᶠ∂ξ³∂x³ = ᶠ∂ξ³∂x³)
    p = (; atmos, params, core, precomputed, scratch)
    return Y, p
end

@testset "Shaft parameter validation" begin
    FT = Float32
    @test CA.has_protected_precip_shaft(CA.ClimaAtmosParameters(FT))
    @test !CA.has_protected_precip_shaft(
        make_params(
            FT,
            (;
                edmf_rain_shaft_export_timescale = 0,
                edmf_snow_shaft_export_timescale = 0,
            ),
        ),
    )
    @test CA.has_protected_precip_shaft(
        make_params(FT, (; edmf_rain_shaft_export_timescale = 0)),
    )
    for invalid in (
        (; edmf_rain_shaft_export_timescale = -1),
        (; edmf_snow_shaft_export_timescale = NaN),
        (; edmf_rain_shaft_velocity_weight = -0.1),
        (; edmf_rain_shaft_exposure = 1.1),
        (; edmf_snow_shaft_exposure = -0.01),
        (; edmf_snow_shaft_asp_lo = -0.5),
        (; edmf_snow_shaft_asp_width = 0),
        (; edmf_snow_shaft_scale_c_op = 0),
    )
        @test_throws ArgumentError make_params(FT, invalid)
    end
end

@testset "Shaft export fraction and snow export gate" begin
    for FT in (Float32, Float64)
        dt, τ = FT(60), FT(300)
        v, c_w = FT(5), FT(1)
        export_fraction(w, τ, gate...) =
            @inferred CA.shaft_export_fraction(v, w, c_w, τ, dt, gate...)
        # Without an updraft velocity, precipitation leaves at the rate 1/τ.
        @test export_fraction(FT(0), τ) ≈ -expm1(-dt / τ)
        # An updraft velocity equal to the fall speed halves the rate.
        @test export_fraction(v, τ) ≈ -expm1(-dt / (2 * τ))
        @test export_fraction(FT(0), τ, FT(0.25)) ≈ -expm1(-dt / (4 * τ))
        @test export_fraction(FT(0), FT(0)) === zero(FT)
        @test export_fraction(FT(0), τ, FT(0)) === zero(FT)

        @test @inferred(CA.smoothstep(FT(-1))) === zero(FT)
        @test @inferred(CA.smoothstep(FT(0.5))) === FT(0.5)
        @test @inferred(CA.smoothstep(FT(2))) === one(FT)

        a, z, z_sfc = FT(0.05), FT(5000), FT(0)
        up = (;
            asp_lo = FT(1),
            asp_width = FT(1),
            Δ_eff = FT(Inf),
            a_min = FT(1e-5),
            rc_scale_height = FT(8000),
            rc_a_max = FT(0.9),
            rc_c_R = FT(0),
            rc_R_max = FT(0),
        )
        R = CA.plume_radius(
            up.rc_scale_height, a, up.a_min, up.rc_a_max, z, z_sfc, up.rc_c_R,
            up.rc_R_max,
        )
        gate(up, H_cld) =
            @inferred CA.snow_shaft_export_gate(up, a, z, z_sfc, H_cld)
        # A cloud of aspect ratio 3/4 is below the onset `asp_lo`, one of
        # aspect ratio 5/2 above the ramp.
        @test gate(up, FT(1.5) * R) === zero(FT)
        @test gate(up, FT(5) * R) === one(FT)
        # Aspect ratio 3/2 is the middle of the ramp, and a filter scale of
        # the plume diameter leaves half of the plume unresolved.
        @test gate(up, FT(3) * R) ≈ FT(0.5)
        @test gate((; up..., Δ_eff = 2 * R), FT(3) * R) ≈ FT(0.25)
        @test gate((; up..., Δ_eff = R / 50), FT(5) * R) ≈ FT(1e-4) rtol = 1e-3
    end
end

@testset "Connected cloud depth" begin
    for FT in (Float32, Float64)
        b = FT[0, 0.2, 0.8, 1.0, 0.4, 1.0, 0.9, 0.0, 0.5, 1.0, 0.3, 0.0]
        d = FT[200, 300, 400, 500, 350, 600, 450, 500, 250, 700, 300, 400]
        n = length(b)
        H_ref = reference_connected_depth!(zeros(FT, n), b, d)
        H = zeros(FT, n)
        CA.connected_depth_two_pass!(
            H, b, d, zeros(FT, n), zeros(FT, n), zeros(FT, n),
        )
        @test H ≈ H_ref rtol = 20 * eps(FT)
        @test all(iszero, H[b .== 0])

        # The depth is the same on a grid with every layer split in two.
        b2 = repeat(b; inner = 2)
        d2 = repeat(d ./ 2; inner = 2)
        H2 = zeros(FT, 2 * n)
        CA.connected_depth_two_pass!(
            H2, b2, d2, zeros(FT, 2 * n), zeros(FT, 2 * n), zeros(FT, 2 * n),
        )
        @test H2[1:2:end] ≈ H rtol = 30 * eps(FT)
    end
end

@testset "Shaft step conservation and realizability" begin
    for FT in (Float32, Float64)
        # The default parameters with snow sublimation in the shaft.
        Y, p = build_3d_edmfx_1m_state(
            FT;
            params_overrides = (; edmf_snow_shaft_exposure = 0.2),
        )
        (; ᶜρq_rai_sh, ᶜρq_sno_sh, ᶜP_sno_sh) = p.precomputed
        dt = FT(60)
        tol = FT === Float32 ? FT(1e-4) : FT(1e-11)

        function test_step_conserves()
            before = column_budgets(Y, p)
            CA.step_coupled_microphysics_sedimentation!(Y, p, dt)
            after = column_budgets(Y, p)
            gain = surface_gain(p, dt)
            @test all(
                abs.(after.dry_air .- before.dry_air) .<=
                tol .* before.dry_air,
            )
            @test all(
                abs.(after.water .- before.water .- gain.water) .<=
                tol .* max.(before.water, one(FT)),
            )
            @test all(
                abs.(after.energy .- before.energy .- gain.energy) .<=
                tol .* before.abs_energy,
            )
        end

        test_step_conserves()

        # The shafts hold part of the grid-mean rain and snow.
        ρq_rai_sh = Array(parent(ᶜρq_rai_sh))
        ρq_sno_sh = Array(parent(ᶜρq_sno_sh))
        ρq_rai = Array(parent(Y.c.ρq_rai))
        ρq_sno = Array(parent(Y.c.ρq_sno))
        @test all(>=(0), ρq_rai_sh) && maximum(ρq_rai_sh) > 0
        @test all(>=(0), ρq_sno_sh) && maximum(ρq_sno_sh) > 0
        @test all(ρq_rai_sh .<= ρq_rai .+ 10 * eps(FT))
        @test all(ρq_sno_sh .<= ρq_sno .+ 10 * eps(FT))
        @test maximum(Array(parent(ᶜP_sno_sh))) > 0

        # A step with resident shaft mass conserves, and so does a step from
        # zero shaft tags, which is the state after a restart.
        test_step_conserves()
        fill!(parent(ᶜρq_rai_sh), 0)
        fill!(parent(ᶜρq_sno_sh), 0)
        test_step_conserves()
    end
end

@testset "Shaft worklist kernels agree with the column sweep" begin
    for FT in (Float32, Float64)
        overrides = (;
            edmf_snow_shaft_exposure = 0.2,
            edmf_snow_shaft_asp_lo = 0.75,
            edmf_snow_shaft_asp_width = 0.75,
        )
        Y_col, p_col = build_3d_edmfx_1m_state(FT; params_overrides = overrides)
        Y_wl = deepcopy(Y_col)
        ρ_data = Fields.field_values(Y_wl.c.ρ)
        p_wl = (;
            deepcopy(p_col)...,
            scratch = (;
                deepcopy(p_col.scratch)...,
                coupled_1m_compact = CA._build_coupled_1m_compact_workspace(
                    ρ_data,
                ),
                coupled_1m_worklist = CA.build_coupled_1m_worklist_workspace(
                    ρ_data,
                ),
            ),
        )
        dt = FT(60)
        # The second step starts from the shaft masses of the first.
        for _ in 1:2
            CA.step_coupled_microphysics_sedimentation!(Y_col, p_col, dt)
            CA.step_coupled_microphysics_sedimentation!(Y_wl, p_wl, dt)
        end

        tol = FT === Float32 ? FT(5e-5) : FT(1e-11)
        for name in
            (:ρ, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno, :ρe_tot)
            x_wl = Array(parent(getproperty(Y_wl.c, name)))
            x_col = Array(parent(getproperty(Y_col.c, name)))
            @test x_wl ≈ x_col atol = tol * maximum(abs, x_col) rtol = 0
        end
        shaft_names = (:ᶜρq_rai_sh, :ᶜρq_sno_sh, :ᶜP_sno_sh)
        for name in (shaft_names..., :surface_rain_flux, :surface_snow_flux)
            x_wl = Array(parent(getproperty(p_wl.precomputed, name)))
            x_col = Array(parent(getproperty(p_col.precomputed, name)))
            name in shaft_names && @test maximum(x_col) > 0
            @test x_wl ≈ x_col atol = tol * maximum(abs, x_col) rtol = 0
        end
    end
end

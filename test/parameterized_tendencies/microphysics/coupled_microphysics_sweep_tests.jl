#=
Unit and column-shaft tests for the coupled microphysics and sedimentation
top-down sweep (`src/parameterized_tendencies/microphysics/coupled_microphysics_sweep.jl`).
=#

using Test
import Dates
import Random
import ClimaAtmos as CA
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore:
    Domains,
    Fields,
    Geometry,
    Grids,
    Hypsography,
    Meshes,
    Operators,
    Quadratures,
    Spaces,
    Topologies
import ClimaCore.MatrixFields: @name
import ClimaParams as CP
import CloudMicrophysics as CM
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.MicrophysicsSolvers as MS

const SA = CA.SA
const TD = CA.TD
const CAP = CA.CAP

include("../../test_helpers.jl")

# ============================================================================
# High-precision Taylor reference for 2 × 2 matrix functions
# ============================================================================

function _bigfloat_exp_phi1_phi2(
    D1::Real,
    D2::Real,
    D12::Real,
    D21::Real,
    dt::Real,
)
    M = BigFloat[
        -BigFloat(D1)*BigFloat(dt) BigFloat(D21)*BigFloat(dt)
        BigFloat(D12)*BigFloat(dt) -BigFloat(D2)*BigFloat(dt)
    ]
    I2 = BigFloat[1 0; 0 1]
    # Direct quadrature of `exp(s M)` on `1024`-point Gauss-Legendre-like
    # midpoint rule is slow for stiff `||M|| = 1e5`, so evaluate via Higham
    # scaling for `E` and exact nonsingular linear solves (or Taylor for small
    # norm) in 256-bit `BigFloat`.
    opnorm_M = maximum(sum(abs.(M); dims = 2))
    if opnorm_M <= BigFloat(0.25)
        E = zeros(BigFloat, 2, 2)
        Phi1 = zeros(BigFloat, 2, 2)
        Phi2 = zeros(BigFloat, 2, 2)
        Mk = copy(I2)
        fact = BigFloat(1)
        for k in 0:60
            E .+= Mk ./ fact
            Phi1 .+= Mk ./ (fact * BigFloat(k + 1))
            Phi2 .+= Mk ./ (fact * BigFloat((k + 1) * (k + 2)))
            Mk = Mk * M
            fact *= BigFloat(k + 1)
        end
        return E, Phi1, Phi2
    else
        # Scale down by `2^s` so `||M / 2^s|| <= 0.125`, compute `(E_0, Phi1_0, Phi2_0)`
        # by 50-term Taylor, then double `s` times using exact φ doubling identities:
        #   E(2A)    = E(A) * E(A)
        #   Phi1(2A) = 0.5 * (I + E(A)) * Phi1(A)
        #   Phi2(2A) = 0.25 * (2 * Phi2(A) + Phi1(A) * Phi1(A))
        s = ceil(Int, log2(Float64(opnorm_M) / 0.125))
        Ms = M ./ (BigFloat(2)^s)
        Es = zeros(BigFloat, 2, 2)
        P1s = zeros(BigFloat, 2, 2)
        P2s = zeros(BigFloat, 2, 2)
        Mk = copy(I2)
        fact = BigFloat(1)
        for k in 0:50
            Es .+= Mk ./ fact
            P1s .+= Mk ./ (fact * BigFloat(k + 1))
            P2s .+= Mk ./ (fact * BigFloat((k + 1) * (k + 2)))
            Mk = Mk * Ms
            fact *= BigFloat(k + 1)
        end
        for _ in 1:s
            Es_next = Es * Es
            P1_next = BigFloat(0.5) .* (I2 .+ Es) * P1s
            P2_next = BigFloat(0.25) .* (BigFloat(2) .* P2s .+ P1s * P1s)
            Es = Es_next
            P1s = P1_next
            P2s = P2_next
        end
        return Es, P1s, P2s
    end
end

# ============================================================================
# Lightweight column & extruded state builders for fast multi-Δt testing
# ============================================================================

function _make_column_spaces(
    ::Type{FT};
    z_max = FT(6000),
    nz::Int = 40,
    stretched::Bool = false,
    device = ClimaComms.device(),
) where {FT}
    ctx = ClimaComms.SingletonCommsContext(device)
    vdom = Domains.IntervalDomain(
        Geometry.ZPoint{FT}(0),
        Geometry.ZPoint{FT}(z_max);
        boundary_names = (:bottom, :top),
    )
    vmesh = if stretched
        Meshes.IntervalMesh(
            vdom,
            Meshes.ExponentialStretching(FT(500));
            nelems = nz,
        )
    else
        Meshes.IntervalMesh(vdom; nelems = nz)
    end
    vtopo = Topologies.IntervalTopology(ctx, vmesh)
    vgrid = Grids.FiniteDifferenceGrid(vtopo)
    cspace = Spaces.CenterFiniteDifferenceSpace(vgrid)
    fspace = Spaces.FaceFiniteDifferenceSpace(vgrid)
    return cspace, fspace
end

function _arr(f)
    f_contig = similar(f, eltype(f))
    f_contig .= f
    return vec(Array(parent(f_contig)))
end

# The face velocity of the single EDMFX draft, `sgsʲs = ((; u₃),)` with
# `Covariant3Vector(u3)`, for the faces of the synthetic EDMFX states.
_edmfx_face_state(u3) = (;
    u₃ = Geometry.Covariant3Vector(u3),
    sgsʲs = ((; u₃ = Geometry.Covariant3Vector(u3)),),
)

# The draft-velocity scratch of `set_draft_velocities!`, which the EDMFX sweeps
# read the draft velocity from.
_edmfx_scratch(Y) = (;
    ᶜtemp_C123s = similar(
        Y.c,
        Tuple{Geometry.Covariant123Vector{Spaces.undertype(axes(Y.c))}},
    ),
)

# Set the draft vertical velocity to the uniform `w`.
function _set_draft_w!(Y, w)
    ᶠlg = Fields.local_geometry_field(axes(Y.f))
    @. Y.f.sgsʲs.:(1).u₃ = Geometry.Covariant3Vector(Geometry.WVector(w), ᶠlg)
    return Y
end

# Set the total water and moist static energy of the single 0M EDMFX updraft so
# that its equilibrium state (`draft_thermo_state`) at the cached updraft
# temperature holds about the liquid condensate `q_c`.
function _set_0m_updraft_condensate!(Y, p, q_c)
    tps = CAP.thermodynamics_params(p.params)
    ᶜT = p.precomputed.ᶜTʲs.:(1)
    ᶜp = p.precomputed.ᶜp
    ᶜq_tot = Y.c.sgsʲs.:(1).q_tot
    @. ᶜq_tot = q_c
    for _ in 1:5
        @. ᶜq_tot =
            TD.q_vap_saturation(
                tps,
                ᶜT,
                TD.air_density(tps, ᶜT, ᶜp, ᶜq_tot, q_c, zero(q_c)),
            ) + q_c
    end
    @. Y.c.sgsʲs.:(1).mse =
        TD.moist_static_energy(tps, ᶜT, p.core.ᶜΦ, ᶜq_tot, q_c, zero(q_c))
    return Y
end

function _column_integrals(Y, p)
    FT = eltype(Y.c.ρ)
    sfc_space = axes(p.precomputed.surface_rain_flux)
    int_ρ = Fields.Field(FT, sfc_space)
    int_ρqt = Fields.Field(FT, sfc_space)
    int_ρe = Fields.Field(FT, sfc_space)
    int_abs_ρe = Fields.Field(FT, sfc_space)
    Operators.column_integral_definite!(int_ρ, Y.c.ρ)
    Operators.column_integral_definite!(int_ρqt, Y.c.ρq_tot)
    Operators.column_integral_definite!(int_ρe, Y.c.ρe_tot)
    Operators.column_integral_definite!(int_abs_ρe, abs.(Y.c.ρe_tot))
    return (;
        dry_air = _arr(int_ρ) .- _arr(int_ρqt),
        water = _arr(int_ρqt),
        energy = _arr(int_ρe),
        abs_energy = _arr(int_abs_ρe),
    )
end

function _assert_column_conservation(
    b0,
    b1,
    dt,
    P_rain,
    P_snow,
    P_ener,
    nz::Int;
    Y0 = nothing,
    Y1 = nothing,
    p = nothing,
)
    FT = eltype(b0.energy)
    atol_dry = FT(4 * nz) * eps(FT) .* max.(abs.(b0.dry_air), one(FT))
    atol_wat = FT(4 * nz) * eps(FT) .* max.(abs.(b0.water), FT(1e-6))
    atol_eng = FT(4 * nz) * eps(FT) .* max.(b0.abs_energy, one(FT))
    @test all(abs.(b1.dry_air .- b0.dry_air) .<= atol_dry)
    @test all(
        abs.((b1.water .- b0.water) .- dt .* (P_rain .+ P_snow)) .<= atol_wat,
    )
    @test all(abs.((b1.energy .- b0.energy) .- dt .* P_ener) .<= atol_eng)
    if !isnothing(Y0) && !isnothing(Y1) && !isnothing(p)
        sfc_space = axes(p.precomputed.surface_rain_flux)
        int_dρe = Fields.Field(FT, sfc_space)
        int_dρqt = Fields.Field(FT, sfc_space)
        Operators.column_integral_definite!(int_dρe, Y1.c.ρe_tot .- Y0.c.ρe_tot)
        Operators.column_integral_definite!(
            int_dρqt,
            Y1.c.ρq_tot .- Y0.c.ρq_tot,
        )
        atol_deng = FT(4) * eps(FT) .* max.(b0.abs_energy, one(FT))
        atol_dwat = FT(4) * eps(FT) .* max.(abs.(b0.water), FT(1e-6))
        @test all(abs.(_arr(int_dρe) .- dt .* P_ener) .<= atol_deng)
        @test all(
            abs.(_arr(int_dρqt) .- dt .* (P_rain .+ P_snow)) .<= atol_dwat,
        )
    end
    return nothing
end

function _build_synthetic_1m_state(
    cspace,
    fspace;
    w_mode_lcl = CA.FixedTerminalVelocity(),
    w_mode_icl = CA.FixedTerminalVelocity(),
    w_mode_rai = CA.Chen2022TerminalVelocity(),
    w_mode_sno = CA.Chen2022TerminalVelocity(),
    fixed_w_rai = nothing,
    fixed_w_sno = nothing,
    with_edmfx::Bool = false,
    with_sgs::Bool = false,
    with_sgs_moments::Bool = with_sgs,
    with_cf::Bool = with_sgs,
    extra_toml::AbstractString = "",
)
    FT = Spaces.undertype(cspace)
    params = if !isnothing(fixed_w_rai) || !isnothing(fixed_w_sno) || !isempty(extra_toml)
        mktemp() do path, io
            if !isnothing(fixed_w_rai)
                println(io, "[fixed_rain_terminal_velocity]")
                println(io, "value = ", Float64(fixed_w_rai))
                println(io, "type = \"float\"")
            end
            if !isnothing(fixed_w_sno)
                println(io, "[fixed_snow_terminal_velocity]")
                println(io, "value = ", Float64(fixed_w_sno))
                println(io, "type = \"float\"")
            end
            if !isempty(extra_toml)
                print(io, extra_toml)
            end
            close(io)
            CA.ClimaAtmosParameters(CA.create_toml_dict(FT; override_file = path))
        end
    else
        CA.ClimaAtmosParameters(FT)
    end

    tps = CAP.thermodynamics_params(params)
    mp_model = CA.NonEquilibriumMicrophysics1M()
    turbconv_model =
        with_edmfx ?
        CA.PrognosticEDMFX{1, false}(FT(0.1)) : nothing

    z_c = Fields.coordinate_field(cspace).z
    g = FT(CAP.grav(params))
    ᶜΦ = @. g * z_c
    ᶠlg = Fields.local_geometry_field(fspace)
    ᶠ∂ξ³∂x³ = (lg -> parent(lg.∂ξ∂x)[3, 3]).(ᶠlg)

    Yc = if with_edmfx
        broadcast(
            (args...) -> (;
                ρ = args[1],
                ρe_tot = args[2],
                ρq_tot = args[3],
                ρq_lcl = args[4],
                ρq_icl = args[5],
                ρq_rai = args[6],
                ρq_sno = args[7],
                uₕ = Geometry.Covariant12Vector(zero(args[1]), zero(args[1])),
                sgsʲs = ((;
                    ρa = args[8],
                    mse = args[9],
                    q_tot = args[10],
                    q_lcl = args[11],
                    q_icl = args[12],
                    q_rai = args[13],
                    q_sno = args[14],
                ),),
            ),
            ntuple(_ -> zeros(cspace), 14)...,
        )
    else
        broadcast(
            (ρ, ρe_tot, ρq_tot, ρq_lcl, ρq_icl, ρq_rai, ρq_sno) ->
                (; ρ, ρe_tot, ρq_tot, ρq_lcl, ρq_icl, ρq_rai, ρq_sno),
            zeros(cspace),
            zeros(cspace),
            zeros(cspace),
            zeros(cspace),
            zeros(cspace),
            zeros(cspace),
            zeros(cspace),
        )
    end
    Yf =
        with_edmfx ? broadcast(_edmfx_face_state, zeros(fspace)) :
        broadcast(u3 -> (; u₃ = Geometry.Covariant3Vector(u3)), zeros(fspace))
    Y = Fields.FieldVector(; c = Yc, f = Yf)

    # Populate moist hydrostatic-like state.
    ᶜlg = Fields.local_geometry_field(cspace)
    @. Y.c.ρ = FT(1.15) * exp(-z_c / FT(8000))
    @. Y.c.ρq_lcl = FT(0)
    @. Y.c.ρq_icl = FT(0)
    @. Y.c.ρq_rai = FT(0)
    @. Y.c.ρq_sno = FT(0)
    @. Y.c.ρq_tot = Y.c.ρ * FT(0.004) * exp(-z_c / FT(3000))
    @. Y.c.ρe_tot =
        Y.c.ρ * (
            TD.internal_energy(
                tps,
                FT(290) - FT(0.0065) * z_c,
                Y.c.ρq_tot / Y.c.ρ,
                FT(0),
                FT(0),
            ) + ᶜΦ
        )

    sfc_space = Spaces.level(fspace, Operators.half)
    ᶜu = broadcast(
        lg -> Geometry.Covariant123Vector(
            Geometry.UVWVector(zero(lg.J), zero(lg.J), zero(lg.J)),
            lg,
        ),
        ᶜlg,
    )
    pre_base = (;
        ᶜu,
        ᶜwₗ = zeros(cspace),
        ᶜwᵢ = zeros(cspace),
        ᶜwᵣ = zeros(cspace),
        ᶜwₛ = zeros(cspace),
        surface_rain_flux = zeros(sfc_space),
        surface_snow_flux = zeros(sfc_space),
        col_integrated_precip_energy_tendency = zeros(sfc_space),
    )
    sgs_extra = if with_sgs
        m0 = (;
            sigma_S = FT(3e-4),
            λ_lagrange = zero(FT),
            λ_eq = zero(FT),
        )
        (;
            ᶜcloud_fraction = fill(FT(0.35), cspace),
            ᶜprecip_frac = zeros(cspace),
            ᶜT′T′ = fill(FT(0.04), cspace),
            ᶜq′q′ = fill(FT(1e-7), cspace),
            ᶜcorr_Tq = fill(FT(-0.2), cspace),
            ᶜsgs_moments = fill(m0, cspace),
            ᶜα = ones(cspace),
        )
    else
        m0 = (;
            sigma_S = FT(1e-4),
            λ_lagrange = zero(FT),
            λ_eq = zero(FT),
        )
        (;
            (with_cf ? (; ᶜcloud_fraction = fill(FT(0.35), cspace)) : (;))...,
            (with_sgs_moments ? (; ᶜsgs_moments = fill(m0, cspace)) : (;))...,
        )
    end

    precomputed = if with_edmfx
        ᶜT⁰ = @. FT(290) - FT(0.0065) * z_c
        ᶜp = @. TD.air_pressure(tps, ᶜT⁰, Y.c.ρ, Y.c.ρq_tot / Y.c.ρ, FT(0), FT(0))
        (;
            pre_base...,
            sgs_extra...,
            ᶜρʲs = (copy(Y.c.ρ),),
            ᶜTʲs = (copy(ᶜT⁰),),
            ᶜwₗʲs = (zeros(cspace),),
            ᶜwᵢʲs = (zeros(cspace),),
            ᶜwᵣʲs = (zeros(cspace),),
            ᶜwₛʲs = (zeros(cspace),),
            ᶜρq_rai_sh = zeros(cspace),
            ᶜρq_sno_sh = zeros(cspace),
            ᶜP_sno_sh = zeros(cspace),
            ᶜE_rai_sub = zeros(cspace),
            ᶜS_rai_env = zeros(cspace),
            ᶜT⁰,
            ᶜp,
            ᶜu⁰ = copy(ᶜu),
        )
    else
        (; pre_base..., sgs_extra...)
    end

    water = (;
        terminal_velocity_liquid = w_mode_lcl,
        terminal_velocity_ice = w_mode_icl,
        terminal_velocity_rain = w_mode_rai,
        terminal_velocity_snow = w_mode_sno,
    )
    sgs_quadrature =
        with_sgs ?
        CA.SGSQuadrature(
            FT;
            quadrature_order = 2,
            distribution = CA.GaussianSGS(),
        ) : CA.GridMeanSGS()
    atmos = (;
        numerics = CA.AtmosNumerics(),
        microphysics_model = mp_model,
        turbconv_model,
        sgs_quadrature,
        water,
    )
    core = (; ᶜΦ, ᶠ∂ξ³∂x³)
    p = (; params, atmos, core, precomputed, scratch = _edmfx_scratch(Y))
    return Y, p
end

function _build_synthetic_0m_edmfx_state(
    cspace,
    fspace;
    params = CA.ClimaAtmosParameters(Spaces.undertype(cspace)),
)
    FT = Spaces.undertype(cspace)
    tps = CAP.thermodynamics_params(params)
    z_c = Fields.coordinate_field(cspace).z
    g = FT(CAP.grav(params))
    ᶜΦ = @. g * z_c
    ᶠlg = Fields.local_geometry_field(fspace)
    ᶠ∂ξ³∂x³ = (lg -> parent(lg.∂ξ∂x)[3, 3]).(ᶠlg)

    Yc = broadcast(
        (ρ, ρe_tot, ρq_tot, ρa, mse, q_tot) -> (;
            ρ,
            ρe_tot,
            ρq_tot,
            sgsʲs = ((; ρa, mse, q_tot),),
        ),
        ntuple(_ -> zeros(cspace), 6)...,
    )
    Yf = broadcast(u3 -> (; u₃ = Geometry.Covariant3Vector(u3)), zeros(fspace))
    Y = Fields.FieldVector(; c = Yc, f = Yf)

    @. Y.c.ρ = FT(1.15) * exp(-z_c / FT(8000))
    ᶜT = @. FT(288) - FT(0.0065) * z_c
    @. Y.c.sgsʲs.:(1).ρa = ifelse(z_c < FT(3000), FT(0.15) * Y.c.ρ, FT(0))
    @. Y.c.sgsʲs.:(1).q_tot = FT(0.018) * exp(-z_c / FT(3000))
    @. Y.c.ρq_tot =
        Y.c.sgsʲs.:(1).ρa * Y.c.sgsʲs.:(1).q_tot +
        (Y.c.ρ - Y.c.sgsʲs.:(1).ρa) * FT(0.012) * exp(-z_c / FT(3000))
    @. Y.c.sgsʲs.:(1).mse =
        TD.moist_static_energy(tps, ᶜT, ᶜΦ, Y.c.sgsʲs.:(1).q_tot, FT(0.003), FT(0))
    @. Y.c.ρe_tot =
        Y.c.ρ *
        (TD.internal_energy(tps, ᶜT, Y.c.ρq_tot / Y.c.ρ, FT(0.002), FT(0)) + ᶜΦ)

    ᶜp = @. TD.air_pressure(tps, ᶜT, Y.c.ρ, Y.c.ρq_tot / Y.c.ρ, FT(0.002), FT(0))
    ᶜq_tot⁰ = @. max(
        FT(0),
        (Y.c.ρq_tot - Y.c.sgsʲs.:(1).ρa * Y.c.sgsʲs.:(1).q_tot) /
        max(eps(FT), Y.c.ρ - Y.c.sgsʲs.:(1).ρa),
    )
    sfc_space = Spaces.level(fspace, Operators.half)
    precomputed = (;
        ᶜρʲs = (copy(Y.c.ρ),),
        ᶜTʲs = (copy(ᶜT),),
        ᶜT⁰ = copy(ᶜT),
        ᶜp,
        ᶜq_tot_nonneg⁰ = ᶜq_tot⁰,
        ᶜq_liq⁰ = fill(FT(0.001), cspace),
        ᶜq_ice⁰ = zeros(cspace),
        surface_rain_flux = zeros(sfc_space),
        surface_snow_flux = zeros(sfc_space),
        col_integrated_precip_energy_tendency = zeros(sfc_space),
        ᶜρ_dq_tot_dt = zeros(cspace),
        ᶜρ_de_tot_dt = zeros(cspace),
        ᶜprecip_evap = broadcast(
            _ -> (; ρ_evap_rai = zero(FT), ρ_evap_sno = zero(FT)),
            zeros(cspace),
        ),
        col_integrated_precip_evap_rai = zeros(sfc_space),
        col_integrated_precip_evap_sno = zeros(sfc_space),
        col_integrated_updraft_precip = zeros(sfc_space),
    )
    atmos = (;
        microphysics_model = CA.EquilibriumMicrophysics0M(),
        turbconv_model = CA.PrognosticEDMFX{1, false}(FT(0.1)),
        sgs_quadrature = CA.GridMeanSGS(),
    )
    p = (; params, atmos, core = (; ᶜΦ, ᶠ∂ξ³∂x³), precomputed)
    return Y, p
end

function _build_synthetic_2m_state(
    cspace,
    fspace;
    with_p3::Bool = false,
    with_edmfx::Bool = false,
)
    FT = Spaces.undertype(cspace)
    params = CA.ClimaAtmosParameters(FT)

    tps = CAP.thermodynamics_params(params)
    z_c = Fields.coordinate_field(cspace).z
    g = FT(CAP.grav(params))
    ᶜΦ = @. g * z_c
    ᶠlg = Fields.local_geometry_field(fspace)
    ᶠ∂ξ³∂x³ = (lg -> parent(lg.∂ξ∂x)[3, 3]).(ᶠlg)
    ᶜlg = Fields.local_geometry_field(cspace)

    Yc = if with_p3
        broadcast(
            (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12) -> (;
                ρ = a1,
                ρe_tot = a2,
                ρq_tot = a3,
                ρq_lcl = a4,
                ρq_icl = a5,
                ρq_rai = a6,
                ρq_sno = a7,
                ρn_lcl = a8,
                ρn_rai = a9,
                ρn_ice = a10,
                ρq_rim = a11,
                ρb_rim = a12,
            ),
            ntuple(_ -> zeros(cspace), 12)...,
        )
    elseif with_edmfx
        broadcast(
            (a1, a2, a3, a4, a5, a6, a7, a8, a9, b1, b2, b3, b4, b5, b6, b7, b8, b9) ->
                (;
                    ρ = a1,
                    ρe_tot = a2,
                    ρq_tot = a3,
                    ρq_lcl = a4,
                    ρq_icl = a5,
                    ρq_rai = a6,
                    ρq_sno = a7,
                    ρn_lcl = a8,
                    ρn_rai = a9,
                    uₕ = Geometry.Covariant12Vector(zero(a1), zero(a1)),
                    sgsʲs = ((;
                        ρa = b1,
                        mse = b2,
                        q_tot = b3,
                        q_lcl = b4,
                        q_icl = b5,
                        q_rai = b6,
                        q_sno = b7,
                        n_lcl = b8,
                        n_rai = b9,
                    ),),
                ),
            ntuple(_ -> zeros(cspace), 18)...,
        )
    else
        broadcast(
            (a1, a2, a3, a4, a5, a6, a7, a8, a9) -> (;
                ρ = a1,
                ρe_tot = a2,
                ρq_tot = a3,
                ρq_lcl = a4,
                ρq_icl = a5,
                ρq_rai = a6,
                ρq_sno = a7,
                ρn_lcl = a8,
                ρn_rai = a9,
            ),
            ntuple(_ -> zeros(cspace), 9)...,
        )
    end
    Yf =
        with_edmfx ? broadcast(_edmfx_face_state, zeros(fspace)) :
        broadcast(u3 -> (; u₃ = Geometry.Covariant3Vector(u3)), zeros(fspace))
    Y = Fields.FieldVector(; c = Yc, f = Yf)

    @. Y.c.ρ = FT(1.1) * exp(-z_c / FT(8000))
    @. Y.c.ρq_lcl = ifelse(z_c > FT(1500) && z_c < FT(3500), Y.c.ρ * FT(8e-4), FT(0))
    @. Y.c.ρq_rai = ifelse(z_c > FT(1000) && z_c < FT(3000), Y.c.ρ * FT(5e-4), FT(0))
    @. Y.c.ρq_icl = ifelse(z_c > FT(3500), Y.c.ρ * FT(4e-4), FT(0))
    @. Y.c.ρq_sno = FT(0)
    @. Y.c.ρn_lcl = ifelse(Y.c.ρq_lcl > FT(0), Y.c.ρ * FT(1e8), FT(0))
    @. Y.c.ρn_rai = ifelse(Y.c.ρq_rai > FT(0), Y.c.ρ * FT(1e5), FT(0))
    if with_p3
        @. Y.c.ρn_ice = ifelse(Y.c.ρq_icl > FT(0), Y.c.ρ * FT(5e5), FT(0))
        @. Y.c.ρq_rim = FT(0.4) * Y.c.ρq_icl
        @. Y.c.ρb_rim = Y.c.ρq_rim / FT(400)
    end
    @. Y.c.ρq_tot =
        Y.c.ρ * FT(0.008) * exp(-z_c / FT(3000)) +
        Y.c.ρq_lcl +
        Y.c.ρq_icl +
        Y.c.ρq_rai +
        Y.c.ρq_sno

    ᶜT = @. FT(288) - FT(0.0065) * z_c
    @. Y.c.ρe_tot =
        Y.c.ρ * (
            TD.internal_energy(
                tps,
                ᶜT,
                Y.c.ρq_tot / Y.c.ρ,
                (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ,
                (Y.c.ρq_icl + Y.c.ρq_sno) / Y.c.ρ,
            ) + ᶜΦ
        )
    ᶜp = @. TD.air_pressure(
        tps,
        ᶜT,
        Y.c.ρ,
        Y.c.ρq_tot / Y.c.ρ,
        (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ,
        (Y.c.ρq_icl + Y.c.ρq_sno) / Y.c.ρ,
    )
    ᶜu = broadcast(
        lg -> Geometry.Covariant123Vector(
            Geometry.UVWVector(zero(lg.J), zero(lg.J), zero(lg.J)),
            lg,
        ),
        ᶜlg,
    )
    sfc_space = Spaces.level(fspace, Operators.half)

    if with_edmfx
        @. Y.c.sgsʲs.:(1).ρa = ifelse(z_c < FT(3500), FT(0.1) * Y.c.ρ, FT(0))
        @. Y.c.sgsʲs.:(1).q_lcl = Y.c.ρq_lcl / Y.c.ρ
        @. Y.c.sgsʲs.:(1).q_icl = Y.c.ρq_icl / Y.c.ρ
        @. Y.c.sgsʲs.:(1).q_rai = Y.c.ρq_rai / Y.c.ρ
        @. Y.c.sgsʲs.:(1).q_sno = FT(0)
        @. Y.c.sgsʲs.:(1).q_tot = Y.c.ρq_tot / Y.c.ρ
        @. Y.c.sgsʲs.:(1).n_lcl = Y.c.ρn_lcl / Y.c.ρ
        @. Y.c.sgsʲs.:(1).n_rai = Y.c.ρn_rai / Y.c.ρ
        @. Y.c.sgsʲs.:(1).mse =
            TD.moist_static_energy(
                tps,
                ᶜT,
                ᶜΦ,
                Y.c.sgsʲs.:(1).q_tot,
                Y.c.sgsʲs.:(1).q_lcl + Y.c.sgsʲs.:(1).q_rai,
                Y.c.sgsʲs.:(1).q_icl,
            )
    end

    precomputed = if with_p3
        (;
            ᶜu,
            ᶜp,
            ᶜwₗ = zeros(cspace),
            ᶜwᵢ = zeros(cspace),
            ᶜwᵣ = zeros(cspace),
            ᶜwₛ = zeros(cspace),
            ᶜwₙₗ = zeros(cspace),
            ᶜwₙᵣ = zeros(cspace),
            ᶜwnᵢ = zeros(cspace),
            surface_rain_flux = zeros(sfc_space),
            surface_snow_flux = zeros(sfc_space),
            col_integrated_precip_energy_tendency = zeros(sfc_space),
        )
    elseif with_edmfx
        (;
            ᶜwₗ = zeros(cspace),
            ᶜwᵢ = zeros(cspace),
            ᶜwᵣ = zeros(cspace),
            ᶜwₛ = zeros(cspace),
            ᶜwₙₗ = zeros(cspace),
            ᶜwₙᵣ = zeros(cspace),
            ᶜρʲs = (copy(Y.c.ρ),),
            ᶜTʲs = (copy(ᶜT),),
            ᶜT⁰ = copy(ᶜT),
            ᶜp,
            ᶜu⁰ = copy(ᶜu),
            surface_rain_flux = zeros(sfc_space),
            surface_snow_flux = zeros(sfc_space),
            col_integrated_precip_energy_tendency = zeros(sfc_space),
        )
    else
        (;
            ᶜu,
            ᶜp,
            ᶜwₗ = zeros(cspace),
            ᶜwᵢ = zeros(cspace),
            ᶜwᵣ = zeros(cspace),
            ᶜwₛ = zeros(cspace),
            ᶜwₙₗ = zeros(cspace),
            ᶜwₙᵣ = zeros(cspace),
            surface_rain_flux = zeros(sfc_space),
            surface_snow_flux = zeros(sfc_space),
            col_integrated_precip_energy_tendency = zeros(sfc_space),
        )
    end

    mp_model =
        with_p3 ? CA.NonEquilibriumMicrophysics2MP3() :
        CA.NonEquilibriumMicrophysics2M()
    turbconv_model =
        with_edmfx ?
        CA.PrognosticEDMFX{1, false}(FT(0.1)) : nothing
    atmos = (;
        microphysics_model = mp_model,
        turbconv_model,
        sgs_quadrature = CA.GridMeanSGS(),
    )
    core = (; ᶜΦ, ᶠ∂ξ³∂x³)
    p = (; params, atmos, core, precomputed, scratch = _edmfx_scratch(Y))
    return Y, p
end

function _measure_sweep_allocs(Y, p, dt; skip_coupled_updraft_sources = false)
    Y_work = deepcopy(Y)
    p_work = deepcopy(p)
    CA.step_coupled_microphysics_sedimentation!(
        Y_work,
        p_work,
        dt;
        skip_coupled_updraft_sources,
    )
    return @allocated CA.step_coupled_microphysics_sedimentation!(
        Y_work,
        p_work,
        dt;
        skip_coupled_updraft_sources,
    )
end

_is_cpu_state(Y) = ClimaComms.device(Y.c) isa ClimaComms.AbstractCPUDevice

# `MS.coupled_step` of one 1M cell without sedimentation, for species held as
# `SVector(q_lcl, q_icl, q_rai, q_sno)`.
function _cell_step_no_sed(constraint, mp, tps, ρ, T, q_tot, q0, dt)
    FT = eltype(q0)
    z4 = zero(SA.SVector{4, FT})
    return MS.coupled_step(
        MS.Microphysics1Moment(), constraint, mp, tps, ρ, T, zero(FT), q_tot,
        MS.Condensates1M(q0...), z4, z4, dt,
    )
end

# ============================================================================
# Test Suite
# ============================================================================

@testset "Coupled Microphysics and Sedimentation Sweep" begin

    @testset "Warm-air rain-ice gate" begin
        for FT in (Float32, Float64)
            params = CA.ClimaAtmosParameters(FT)
            tps = CAP.thermodynamics_params(params)
            mp = CAP.microphysics_1m_params(params)
            T_frz = FT(TD.Parameters.T_freeze(tps))
            ρ = FT(1.0)
            q_v0 = FT(0.003)
            q_icl = FT(5e-4)
            q_rai = FT(1e-3)
            # Realized process rates of a 1 s cell step.
            rates(T) = _cell_step_no_sed(
                MS.FixedDensityEnergy(), mp, tps, ρ, T, q_v0 + q_icl + q_rai,
                SA.SVector{4, FT}(zero(FT), q_icl, q_rai, zero(FT)), FT(1),
            ).rates

            # Below freezing, cloud ice and rain collide into snow.
            r_cold = rates(T_frz - FT(2))
            @test r_cold.S_accr_icl_rai > zero(FT)
            @test r_cold.S_accr_freeze_icl_rai > zero(FT)
            @test r_cold.S_accr_melt_icl_rai == zero(FT)

            # At and above freezing, no cloud ice and rain collide into snow.
            for ΔT_warm in (zero(FT), FT(2))
                r_warm = rates(T_frz + ΔT_warm)
                @test r_warm.S_accr_icl_rai == zero(FT)
                @test r_warm.S_accr_freeze_icl_rai == zero(FT)
            end
            # Above freezing, the collected cloud ice melts into the rain.
            @test rates(T_frz + FT(2)).S_accr_melt_icl_rai > zero(FT)

            # Full cell step at T > T_freeze with snow autoconversion off and
            # q_icl + q_rai > 0, q_sno = 0 routes warm collisions exclusively to rain.
            mp_no_acnv = CMP.Microphysics1MParams(
                CP.create_toml_dict(FT);
                snow_autoconversion = nothing,
            )
            T_w = T_frz + FT(1.5)
            q_sl = TD.q_vap_saturation(tps, T_w, ρ, TD.Liquid())
            q0 = SA.SVector{4, FT}(zero(FT), q_icl, q_rai, zero(FT))
            res = _cell_step_no_sed(
                MS.FixedDensityEnergy(), mp_no_acnv, tps, ρ, T_w, q_sl + sum(q0), q0,
                FT(120),
            )
            @test res.q_new[4] == zero(FT)
            @test res.q_new[3] > q_rai
        end
    end

    @testset "WBF sign-flip and snow-deposition safety (Δt = 1..1200 s)" begin
        for FT in (Float32, Float64)
            params = CA.ClimaAtmosParameters(FT)
            tps = CAP.thermodynamics_params(params)
            mp = CAP.microphysics_1m_params(params)
            ρ = FT(0.85)
            T0 = FT(261.0)
            q_sl = TD.q_vap_saturation(tps, T0, ρ, TD.Liquid())
            q_si = TD.q_vap_saturation(tps, T0, ρ, TD.Ice())

            @testset "FT = $FT: |δ̄_l / δ_l⁰| ≫ 1 with snow deposition" begin
                # Near liquid saturation (tiny δ_l⁰ < 0, positive δ_i⁰ > 0):
                # snow deposition pulls vapor down, amplifying rain evaporation
                # |δ̄_l / δ_l⁰| ≫ 1.
                q_v0 = q_sl - FT(1e-7)
                q0 = SA.SVector{4, FT}(FT(1e-4), zero(FT), FT(1.5e-3), FT(2.5e-3))
                q_tot0 = q_v0 + sum(q0)

                for dt in FT.((1, 10, 60, 300, 600, 1200))
                    res = _cell_step_no_sed(
                        MS.FixedDensityEnergy(), mp, tps, ρ, T0, q_tot0, q0, dt,
                    )
                    @test all(isfinite, res.q_new) && all(>=(zero(FT)), res.q_new)
                    @test isfinite(res.limiters.α_cap) &&
                          zero(FT) <= res.limiters.α_cap <= one(FT)
                    q_v_new = q_tot0 - sum(res.q_new)
                    @test q_v_new >= -FT(10) * eps(FT) * q_tot0
                    # Snow grows via WBF vapor deposition while supercooled
                    # rain and cloud evaporate
                    @test res.q_new[4] > q0[4]
                    @test res.q_new[3] < q0[3]

                    # Post-step vapor stays above ice saturation (up to
                    # Clausius-Clapeyron nonlinearity)
                    e_int0 = TD.internal_energy(
                        tps, T0, q_tot0, q0[1] + q0[3], q0[2] + q0[4],
                    )
                    T_new = TD.air_temperature(
                        tps,
                        e_int0,
                        q_tot0,
                        res.q_new[1] + res.q_new[3],
                        res.q_new[2] + res.q_new[4],
                    )
                    q_si_new = TD.q_vap_saturation(tps, T_new, ρ, TD.Ice())
                    @test q_v_new >= q_si_new - FT(8e-5)
                end
            end

            @testset "FT = $FT: δ_i⁰ < 0 < δ̄_i sign flip" begin
                # Initially slightly subsaturated wrt ice (`δ_i⁰ < 0`), with supercooled
                # liquid + rain whose rapid evaporation raises `q_v` above `q_si` mid-step.
                q_v0 = q_si - FT(3e-5)
                @test q_v0 - q_si < zero(FT)
                q0 = SA.SVector{4, FT}(FT(1.5e-3), zero(FT), FT(2.0e-3), FT(8e-4))
                q_tot0 = q_v0 + sum(q0)

                flipped_any = false
                for dt in FT.((1, 10, 60, 300, 600, 1200))
                    res = _cell_step_no_sed(
                        MS.FixedDensityEnergy(), mp, tps, ρ, T0, q_tot0, q0, dt,
                    )
                    @test all(isfinite, res.q_new) && all(>=(zero(FT)), res.q_new)
                    q_v_new = q_tot0 - sum(res.q_new)
                    @test q_v_new >= zero(FT)
                    if dt >= FT(60)
                        flipped_any |= (res.q_new[4] > q0[4])
                        @test res.q_new[4] >= q0[4]
                    end
                end
                @test flipped_any
            end
        end
    end

    @testset "Melting ends at freezing" begin
        for FT in (Float32, Float64)
            params = CA.ClimaAtmosParameters(FT)
            tps = CAP.thermodynamics_params(params)
            mp = CAP.microphysics_1m_params(params)
            T_frz = FT(TD.Parameters.T_freeze(tps))
            L_f = TD.latent_heat_fusion(tps, T_frz + FT(2))
            ρ = FT(1.05)
            T0 = T_frz + FT(2)
            q_sl = TD.q_vap_saturation(tps, T0, ρ, TD.Liquid())
            cv = MS.FixedDensityEnergy()
            cp = MS.FixedPressureEnthalpy()
            # Melting without cooling by the exchanges with the vapor.
            mp_pure_melt = CMP.Microphysics1MParams(
                CP.create_toml_dict(FT);
                cloud_liquid_formation = nothing,
                cloud_ice_formation = nothing,
                snow_deposition_sublimation = nothing,
            )

            @testset "FT = $FT: simultaneous snow melt + rain evap at Δt = 300 s" begin
                # Subsaturated +2 K layer: the rain evaporation and the snow
                # melt cool the cell through freezing within the step.
                q_v0 = FT(0.45) * q_sl
                q0 = SA.SVector{4, FT}(zero(FT), zero(FT), FT(4e-3), FT(6e-3))
                q_tot0 = q_v0 + sum(q0)
                dt = FT(300)

                res_cv = _cell_step_no_sed(cv, mp, tps, ρ, T0, q_tot0, q0, dt)
                res_cp = _cell_step_no_sed(cp, mp, tps, ρ, T0, q_tot0, q0, dt)

                for (res, c_eff) in (
                    (res_cv, TD.cv_m(tps, q_tot0, q0[3], q0[4])),
                    (res_cp, TD.cp_m(tps, q_tot0, q0[3], q0[4])),
                )
                    @test all(isfinite, res.q_new) && all(>=(zero(FT)), res.q_new)
                    @test zero(FT) < res.limiters.f_melt < one(FT)
                    # Snow melts partially and never un-melts (`q_sno_new < q_sno0`).
                    Δq_melt = q0[4] - res.q_new[4]
                    @test zero(FT) < Δq_melt < q0[4]
                    # The melting cools the cell by less than its 2 K excess
                    # over freezing: the evaporation takes part of it.
                    @test (L_f * Δq_melt) / c_eff < FT(2.0)
                end
                # Isobaric c_pm > isochoric c_vm holds more sensible heat above T_freeze,
                # permitting strictly more snow to melt before the cell reaches T_freeze.
                @test (q0[4] - res_cp.q_new[4]) > (q0[4] - res_cv.q_new[4])
            end

            @testset "FT = $FT: abundant snow melts until the cell is at freezing" begin
                q0 = SA.SVector{4, FT}(zero(FT), zero(FT), zero(FT), FT(2e-2))
                q_tot0 = q_sl + sum(q0)
                e_int0 = TD.internal_energy(tps, T0, q_tot0, zero(FT), q0[4])

                for dt in FT.((60, 300, 600, 1200))
                    res = _cell_step_no_sed(cv, mp_pure_melt, tps, ρ, T0, q_tot0, q0, dt)
                    T_post = TD.air_temperature(
                        tps,
                        e_int0,
                        q_tot0,
                        res.q_new[1] + res.q_new[3],
                        res.q_new[2] + res.q_new[4],
                    )
                    # The melting does not take the cell below freezing, and with
                    # snow in excess it uses the heat above freezing.
                    @test T_post >= T_frz - FT(1e-3)
                    @test T_post - T_frz < FT(0.05)
                    @test isapprox(res.ΔT, T_post - T0; atol = FT(1e-3))
                    @test res.q_new[4] < q0[4]
                    @test res.q_new[3] > zero(FT)
                end
            end

            @testset "FT = $FT: melting alone leaves a cell at or above freezing" begin
                # Without cooling by evaporation or sublimation, the melting
                # leaves a cell that starts `θ` above freezing at or above
                # freezing, and a cell at freezing does not melt.
                q0 = SA.SVector{4, FT}(zero(FT), zero(FT), zero(FT), FT(2e-3))
                for θ in FT.((0, 0.1, 0.5, 1, 3)), dt in FT.((60, 300, 600))
                    T_θ = T_frz + θ
                    q_tot0 = TD.q_vap_saturation(tps, T_θ, ρ, TD.Liquid()) + sum(q0)
                    e_int0 = TD.internal_energy(tps, T_θ, q_tot0, zero(FT), q0[4])
                    res = _cell_step_no_sed(cv, mp_pure_melt, tps, ρ, T_θ, q_tot0, q0, dt)
                    T_post = TD.air_temperature(
                        tps,
                        e_int0,
                        q_tot0,
                        res.q_new[1] + res.q_new[3],
                        res.q_new[2] + res.q_new[4],
                    )
                    @test T_post >= T_frz - FT(1e-3)
                    θ == 0 && @test res.q_new[3] <= FT(1e-6)
                end
            end

            @testset "FT = $FT: smooth transition across θ = 0 crossing" begin
                q0 = SA.SVector{4, FT}(zero(FT), zero(FT), FT(3e-3), FT(1.5e-3))
                rh_grid = range(FT(0.35), FT(1.0); length = 25)
                sno_vals = map(rh_grid) do rh
                    qv = rh * q_sl
                    res = _cell_step_no_sed(
                        cv,
                        mp,
                        tps,
                        ρ,
                        T0,
                        qv + sum(q0),
                        q0,
                        FT(300),
                    )
                    res.q_new[4]
                end
                @test all(isfinite, sno_vals)
                # Monotone more melting as air becomes moister (less evaporative cooling)
                @test all(diff(sno_vals) .<= FT(1e-6))
                @test maximum(abs.(diff(sno_vals))) < FT(3e-4)
            end
        end
    end

    @testset "Empty-cell steady & transient virga shafts (Δt = 1..600 s, C_sed <= 40)" begin
        @testset "Full 1M virga shaft for Δt ∈ [1..600] s (C_sed = 40)" begin
            for FT in (Float32, Float64)
                # 20 levels with Δz = 150 m (`z_max = 3000 m`), fixed `w_rai = 10 m/s`
                # so `C_sed = 10 * 600 / 150 = 40` at `Δt = 600 s`.
                cspace, fspace = _make_column_spaces(FT; z_max = FT(3000), nz = 20)
                Y0, p = _build_synthetic_1m_state(
                    cspace,
                    fspace;
                    w_mode_rai = CA.FixedTerminalVelocity(),
                    fixed_w_rai = FT(10),
                )
                tps = CAP.thermodynamics_params(p.params)
                z_c = Fields.coordinate_field(cspace).z
                ᶜΦ = p.core.ᶜΦ
                # Put a rain reservoir in top 4 levels (`z > 2400 m`) above an
                # initially empty (`q_rai = 0`) subsaturated virga shaft below.
                @. Y0.c.ρq_rai = ifelse(z_c > FT(2400), Y0.c.ρ * FT(2e-3), FT(0))
                @. Y0.c.ρq_tot = Y0.c.ρ * FT(0.003) + Y0.c.ρq_rai
                @. Y0.c.ρe_tot =
                    Y0.c.ρ * (
                        TD.internal_energy(
                            tps,
                            FT(285) - FT(0.005) * z_c,
                            Y0.c.ρq_tot / Y0.c.ρ,
                            Y0.c.ρq_rai / Y0.c.ρ,
                            FT(0),
                        ) + ᶜΦ
                    )

                for dt in FT.((1, 10, 60, 300, 600))
                    Y = deepcopy(Y0)
                    b0 = _column_integrals(Y, p)
                    CA.step_coupled_microphysics_sedimentation!(Y, p, dt)
                    b1 = _column_integrals(Y, p)

                    P_rain = _arr(p.precomputed.surface_rain_flux)
                    P_snow = _arr(p.precomputed.surface_snow_flux)
                    P_ener = _arr(p.precomputed.col_integrated_precip_energy_tendency)

                    @test all(P_rain .<= zero(FT))
                    @test all(P_snow .<= zero(FT))
                    if dt >= FT(300)
                        # At dt = 300..600 s (`C_sed = 20..40`), the shaft traverses all 16
                        # empty levels (`2400 m`) in a single step and reaches the ground.
                        @test all(P_rain .< zero(FT))
                        atol_deng = FT(4) * eps(FT) .* max.(b0.abs_energy, one(FT))
                        @test all(abs.(dt .* P_ener) .> FT(5) .* atol_deng)
                    end
                    @test all(>=(zero(FT)), _arr(Y.c.ρq_rai))
                    @test all(>=(zero(FT)), _arr(Y.c.ρq_tot))

                    # Round-off conservation of dry air, total water, and total energy
                    _assert_column_conservation(
                        b0,
                        b1,
                        dt,
                        P_rain,
                        P_snow,
                        P_ener,
                        20;
                        Y0 = Y0,
                        Y1 = Y,
                        p = p,
                    )
                end

                if _is_cpu_state(Y0)
                    @test _measure_sweep_allocs(Y0, p, FT(60)) == 0
                end
            end
        end

        @testset "Steady rain shaft evaporates at the rate of the scheme for all Δt" begin
            # A cell of a steady rain shaft in subsaturated air: the inflow
            # from above balances the sedimentation through the bottom face
            # and the evaporation, so the rain stays at `q_ss`. The rain is
            # light enough that its evaporation leaves the vapor deficit of
            # the cell nearly unchanged, so the cell evaporates `rate * Δt`
            # at every Courant number `w Δt / Δz`.
            for FT in (Float32, Float64)
                toml = CP.create_toml_dict(FT)
                tps = CAP.thermodynamics_params(CA.ClimaAtmosParameters(FT))
                ρ = FT(1)
                T = FT(283)
                D = FT(10) / FT(150)
                q_ss = FT(1e-5)
                q_vap = FT(0.5) * TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
                q = SA.SVector{4, FT}(0, 0, q_ss, 0)
                D_sed = SA.SVector{4, FT}(0, 0, D, 0)
                mp = CMP.Microphysics1MParams(toml)
                micro = (;
                    q_tot = q_vap + q_ss,
                    q_lcl = zero(FT),
                    q_icl = zero(FT),
                    q_rai = q_ss,
                    q_sno = zero(FT),
                )
                rate =
                    -CM.Microphysics1M.conv_q_rai_to_q_vap(
                        mp.processes.rain_condensation_evaporation,
                        mp,
                        tps,
                        micro,
                        (; ρ, T),
                    )
                @test rate > zero(FT)
                S_in = SA.SVector{4, FT}(0, 0, q_ss * D + rate, 0)
                for dt in FT.((1, 10, 60, 300, 600))
                    step = CA._cell_step_1m(
                        MS.FixedDensityEnergy(),
                        mp,
                        tps,
                        ρ,
                        T,
                        zero(FT),
                        q_vap + q_ss,
                        q,
                        S_in,
                        D_sed,
                        dt,
                    )
                    evaporated = -sum(step.q_new - q - S_in * dt + step.q_out)
                    @test isapprox(evaporated, rate * dt; rtol = FT(0.1))
                end
            end
        end

        @testset "Donor-cell post-microphysics temperature energy export" begin
            FT = Float64
            cspace, fspace = _make_column_spaces(FT; z_max = FT(2000), nz = 10)
            # 1. Grid-mean rain + snow at k = 1 with horizontal wind u = 6 m/s
            Y, p = _build_synthetic_1m_state(
                cspace,
                fspace;
                w_mode_rai = CA.FixedTerminalVelocity(),
                w_mode_sno = CA.FixedTerminalVelocity(),
                fixed_w_rai = FT(8),
                fixed_w_sno = FT(2),
            )
            tps = CAP.thermodynamics_params(p.params)
            z_c = Fields.coordinate_field(cspace).z
            ᶜΦ = p.core.ᶜΦ
            ᶜlg = Fields.local_geometry_field(cspace)
            u_horiz = Geometry.UVWVector(FT(6), zero(FT), zero(FT))
            p.precomputed.ᶜu .=
                broadcast(lg -> Geometry.Covariant123Vector(u_horiz, lg), ᶜlg)
            @. Y.c.ρq_rai = ifelse(z_c < FT(200), Y.c.ρ * FT(2.5e-3), FT(0))
            @. Y.c.ρq_sno = ifelse(z_c < FT(200), Y.c.ρ * FT(1.5e-3), FT(0))
            @. Y.c.ρq_tot = Y.c.ρ * FT(0.001) + Y.c.ρq_rai + Y.c.ρq_sno
            K_horiz = FT(18) # 0.5 * 6^2
            @. Y.c.ρe_tot =
                Y.c.ρ * (
                    TD.internal_energy(
                        tps,
                        FT(270),
                        Y.c.ρq_tot / Y.c.ρ,
                        Y.c.ρq_rai / Y.c.ρ,
                        Y.c.ρq_sno / Y.c.ρ,
                    ) +
                    K_horiz +
                    ᶜΦ
                )

            dt = FT(15)
            CA.step_coupled_microphysics_sedimentation!(Y, p, dt)

            ρ_1 = _arr(Y.c.ρ)[1]
            ρqt_1 = _arr(Y.c.ρq_tot)[1]
            ρql_1 = _arr(Y.c.ρq_lcl)[1]
            ρqi_1 = _arr(Y.c.ρq_icl)[1]
            ρqr_1 = _arr(Y.c.ρq_rai)[1]
            ρqs_1 = _arr(Y.c.ρq_sno)[1]
            ρe_1 = _arr(Y.c.ρe_tot)[1]
            Φ_1 = _arr(ᶜΦ)[1]
            wr_1 = _arr(p.precomputed.ᶜwᵣ)[1]
            ws_1 = _arr(p.precomputed.ᶜwₛ)[1]

            e_int_1 = ρe_1 / ρ_1 - K_horiz - Φ_1
            T1_post = TD.air_temperature(
                tps,
                e_int_1,
                ρqt_1 / ρ_1,
                (ρql_1 + ρqr_1) / ρ_1,
                (ρqi_1 + ρqs_1) / ρ_1,
            )
            P_rain_1 = _arr(p.precomputed.surface_rain_flux)[1]
            P_snow_1 = _arr(p.precomputed.surface_snow_flux)[1]
            P_ener_1 = _arr(p.precomputed.col_integrated_precip_energy_tendency)[1]
            # Subsaturated over liquid and ice (`q_v = 1e-3 < q_si(270 K)`), so
            # cloud pools stay zero and surface fluxes come purely from rain and snow.
            @test ρql_1 == zero(FT) && ρqi_1 == zero(FT)
            K_rai = FT(0.5) * (FT(6)^2 + (-wr_1)^2)
            K_sno = FT(0.5) * (FT(6)^2 + (-ws_1)^2)
            P_ener_expected =
                P_rain_1 * (TD.internal_energy_liquid(tps, T1_post) + Φ_1 + K_rai) +
                P_snow_1 * (TD.internal_energy_ice(tps, T1_post) + Φ_1 + K_sno)
            @test isapprox(P_ener_1, P_ener_expected; rtol = 1e-12)

            # 2. EDMFX warm updraft (`T¹ = T⁰ + 12 K`) with rain only in the
            #    environment: the export uses `T⁰_post`, uncontaminated by the
            #    warm updraft, and the kinetic energy of the environment fall
            #    speed relative to the environment air (`w⁰ = 0.7 m/s`; the
            #    updraft rises at 3 m/s).
            Y_ed, p_ed = _build_synthetic_1m_state(
                cspace,
                fspace;
                w_mode_rai = CA.FixedTerminalVelocity(),
                fixed_w_rai = FT(8),
                with_edmfx = true,
            )
            @. Y_ed.c.sgsʲs.:(1).ρa = FT(0.3) * Y_ed.c.ρ
            @. Y_ed.c.sgsʲs.:(1).q_tot = FT(0.004)
            @. Y_ed.c.sgsʲs.:(1).q_lcl = FT(0)
            @. Y_ed.c.sgsʲs.:(1).q_icl = FT(0)
            @. Y_ed.c.sgsʲs.:(1).q_rai = FT(0)
            @. Y_ed.c.sgsʲs.:(1).q_sno = FT(0)
            @. Y_ed.c.ρq_rai =
                ifelse(z_c < FT(200), (Y_ed.c.ρ - Y_ed.c.sgsʲs.:(1).ρa) * FT(3e-3), FT(0))
            @. Y_ed.c.ρq_tot =
                Y_ed.c.sgsʲs.:(1).ρa * FT(0.004) +
                (Y_ed.c.ρ - Y_ed.c.sgsʲs.:(1).ρa) * FT(0.004) +
                Y_ed.c.ρq_rai
            @. p_ed.precomputed.ᶜT⁰ = FT(280)
            @. p_ed.precomputed.ᶜTʲs.:(1) = FT(292)
            # Environment area far above `42 a_half`, so the environment pool
            # holds all environment rain.
            p_ed = (;
                p_ed...,
                atmos = (;
                    p_ed.atmos...,
                    turbconv_model = CA.PrognosticEDMFX{1, false}(FT(1e-5)),
                ),
            )
            uvw_env = Geometry.UVWVector(zero(FT), zero(FT), FT(0.7))
            uvw_up = Geometry.UVWVector(zero(FT), zero(FT), FT(3))
            p_ed.precomputed.ᶜu⁰ .=
                broadcast(lg -> Geometry.Covariant123Vector(uvw_env, lg), ᶜlg)
            _set_draft_w!(Y_ed, FT(3))
            @. Y_ed.c.sgsʲs.:(1).mse =
                TD.moist_static_energy(tps, FT(292), ᶜΦ, FT(0.004), FT(0), FT(0))
            @. Y_ed.c.ρe_tot =
                Y_ed.c.sgsʲs.:(1).ρa *
                (TD.internal_energy(tps, FT(292), FT(0.004), FT(0), FT(0)) + ᶜΦ) +
                (Y_ed.c.ρ - Y_ed.c.sgsʲs.:(1).ρa) * (
                    TD.internal_energy(
                        tps,
                        FT(280),
                        (Y_ed.c.ρq_tot - Y_ed.c.sgsʲs.:(1).ρa * FT(0.004)) /
                        (Y_ed.c.ρ - Y_ed.c.sgsʲs.:(1).ρa),
                        Y_ed.c.ρq_rai / (Y_ed.c.ρ - Y_ed.c.sgsʲs.:(1).ρa),
                        FT(0),
                    ) + ᶜΦ
                )
            CA.step_coupled_microphysics_sedimentation!(Y_ed, p_ed, dt)
            Pr_ed = _arr(p_ed.precomputed.surface_rain_flux)[1]
            Pe_ed = _arr(p_ed.precomputed.col_integrated_precip_energy_tendency)[1]
            T0_post_ed = _arr(p_ed.precomputed.ᶜT⁰)[1]
            wr_ed = _arr(p_ed.precomputed.ᶜwᵣ)[1]
            @test T0_post_ed < FT(281)
            Pe_env_expected =
                Pr_ed * (
                    TD.internal_energy_liquid(tps, T0_post_ed) +
                    Φ_1 +
                    CA.sedimentation_kinetic_energy(wr_ed, uvw_env)
                )
            @test isapprox(Pe_ed, Pe_env_expected; rtol = 1e-11)
            Pe_up_air =
                Pr_ed * (
                    TD.internal_energy_liquid(tps, T0_post_ed) +
                    Φ_1 +
                    CA.sedimentation_kinetic_energy(wr_ed, uvw_up)
                )
            @test !isapprox(Pe_ed, Pe_up_air; rtol = 1e-6)

            # 3. The export splits into static energy and the kinetic energy of
            #    each species' own fall speed relative to the cell's air.
            q_out = SA.SVector{4, FT}(1e-4, 2e-5, 3e-4, 1e-4)
            w_sed = SA.SVector{4, FT}(0.01, 0.4, 6.0, 1.2)
            uvw = Geometry.UVWVector(FT(4), FT(-2), FT(0.5))
            ρ_old, V, dt_h, Φ_h = FT(1.0), FT(200), FT(60), FT(9800)
            ρ_new = ρ_old - sum(q_out) * ρ_old
            ρq_new = SA.SVector{4, FT}(2e-4, 1e-4, 5e-4, 2e-4) .* ρ_old
            ρqt_new = sum(ρq_new) + FT(8e-3) * ρ_new
            ρe_old =
                ρ_old * (
                    TD.internal_energy(tps, FT(275), FT(0.01), FT(1e-3), FT(4e-4)) +
                    Φ_h +
                    (uvw.u^2 + uvw.v^2 + uvw.w^2) / 2
                )
            T_h, F_e_h, F_K_h = CA._donor_post_microphysics_temperature_and_energy_out(
                tps, ρ_old, ρe_old, zero(FT), V, dt_h, ρ_new, ρqt_new, ρq_new,
                q_out, w_sed, uvw, Φ_h,
            )
            m_out = ρ_old .* q_out .* (V / dt_h)
            K_s = CA.sedimentation_kinetic_energy.(w_sed, Ref(uvw))
            e_l = TD.internal_energy_liquid(tps, T_h)
            e_i = TD.internal_energy_ice(tps, T_h)
            @test isapprox(F_K_h, sum(m_out .* K_s); rtol = 1e-14)
            @test isapprox(
                F_e_h - F_K_h,
                (m_out[1] + m_out[3]) * (e_l + Φ_h) +
                (m_out[2] + m_out[4]) * (e_i + Φ_h);
                rtol = 1e-14,
            )
        end

        @testset "Transient autoconversion & melt-layer rain fall immediately" begin
            FT = Float64
            cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 20)

            # 1. Cloud-top autoconversion with q_rai = 0 everywhere initially
            Y_cld, p_cld = _build_synthetic_1m_state(cspace, fspace)
            tps = CAP.thermodynamics_params(p_cld.params)
            z_c = Fields.coordinate_field(cspace).z
            ᶜΦ = p_cld.core.ᶜΦ
            @. Y_cld.c.ρq_lcl = ifelse(z_c > FT(3400), Y_cld.c.ρ * FT(3.5e-3), FT(0))
            @. Y_cld.c.ρq_rai = FT(0)
            @. Y_cld.c.ρq_tot = Y_cld.c.ρ * FT(0.008) + Y_cld.c.ρq_lcl
            @. Y_cld.c.ρe_tot =
                Y_cld.c.ρ * (
                    TD.internal_energy(
                        tps,
                        FT(288) - FT(0.004) * z_c,
                        Y_cld.c.ρq_tot / Y_cld.c.ρ,
                        Y_cld.c.ρq_lcl / Y_cld.c.ρ,
                        FT(0),
                    ) + ᶜΦ
                )
            CA.step_coupled_microphysics_sedimentation!(Y_cld, p_cld, FT(300))
            qr_after = _arr(Y_cld.c.ρq_rai)
            wr_after = _arr(p_cld.precomputed.ᶜwᵣ)
            # Newly autoconverted rain activated `w_rai > 0` in the cloud layer and
            # fell immediately into empty levels well below `z = 3400 m`.
            @test wr_after[end] > FT(1.0)
            @test any(qr_after[1:15] .> FT(1e-8))

            # 2. Cold snow falling into an initially empty warm layer (`T > T_freeze`)
            #    melts into rain and falls immediately within a single step.
            Y_mlt, p_mlt = _build_synthetic_1m_state(cspace, fspace)
            @. Y_mlt.c.ρq_sno = ifelse(z_c > FT(2600), Y_mlt.c.ρ * FT(2e-3), FT(0))
            @. Y_mlt.c.ρq_rai = FT(0)
            @. Y_mlt.c.ρq_tot = Y_mlt.c.ρ * FT(0.006) + Y_mlt.c.ρq_sno
            # Lapse rate puts T_freeze (~273.16 K) near z = 2300 m (`T_sfc = 287 K`).
            @. Y_mlt.c.ρe_tot =
                Y_mlt.c.ρ * (
                    TD.internal_energy(
                        tps,
                        FT(287) - FT(0.006) * z_c,
                        Y_mlt.c.ρq_tot / Y_mlt.c.ρ,
                        FT(0),
                        Y_mlt.c.ρq_sno / Y_mlt.c.ρ,
                    ) + ᶜΦ
                )
            b0 = _column_integrals(Y_mlt, p_mlt)
            CA.step_coupled_microphysics_sedimentation!(Y_mlt, p_mlt, FT(300))
            b1 = _column_integrals(Y_mlt, p_mlt)
            qr_mlt = _arr(Y_mlt.c.ρq_rai)
            P_rain = _arr(p_mlt.precomputed.surface_rain_flux)
            P_snow = _arr(p_mlt.precomputed.surface_snow_flux)
            P_ener = _arr(p_mlt.precomputed.col_integrated_precip_energy_tendency)
            @test any(qr_mlt[1:10] .> FT(1e-7))
            @test all(P_rain .< zero(FT))
            _assert_column_conservation(b0, b1, FT(300), P_rain, P_snow, P_ener, 20)
        end
    end

    @testset "Stretched & 3D warped-terrain spherical conservation + zero allocations" begin
        # 1. Stretched 1D column
        c_str, f_str =
            _make_column_spaces(Float64; z_max = 12000.0, nz = 30, stretched = true)
        Y_str, p_str = _build_synthetic_1m_state(c_str, f_str)
        z_str = Fields.coordinate_field(c_str).z
        @. Y_str.c.ρq_rai =
            ifelse(z_str > 2000.0 && z_str < 5000.0, Y_str.c.ρ * 1.5e-3, 0.0)
        @. Y_str.c.ρq_sno =
            ifelse(z_str >= 5000.0 && z_str < 9000.0, Y_str.c.ρ * 1.0e-3, 0.0)
        @. Y_str.c.ρq_tot += Y_str.c.ρq_rai + Y_str.c.ρq_sno
        b0_s = _column_integrals(Y_str, p_str)
        CA.step_coupled_microphysics_sedimentation!(Y_str, p_str, 180.0)
        b1_s = _column_integrals(Y_str, p_str)
        Pr_s = _arr(p_str.precomputed.surface_rain_flux)
        Ps_s = _arr(p_str.precomputed.surface_snow_flux)
        Pe_s = _arr(p_str.precomputed.col_integrated_precip_energy_tendency)
        _assert_column_conservation(b0_s, b1_s, 180.0, Pr_s, Ps_s, Pe_s, 30)
        if _is_cpu_state(Y_str)
            @test _measure_sweep_allocs(Y_str, p_str, 180.0) == 0
        end

        # 2. 3D cubed-sphere extruded space with 2 km Gaussian mountain topography
        topo = get_spherical_extruded_spaces_with_topography(; FT = Float64)
        Y_3d, p_3d = _build_synthetic_1m_state(topo.cent_space, topo.face_space)
        z_3d = Fields.coordinate_field(topo.cent_space).z
        @. Y_3d.c.ρq_rai = ifelse(z_3d < 8000.0, Y_3d.c.ρ * 1.2e-3, 0.0)
        @. Y_3d.c.ρq_sno = ifelse(z_3d >= 8000.0 && z_3d < 15000.0, Y_3d.c.ρ * 8e-4, 0.0)
        @. Y_3d.c.ρq_tot += Y_3d.c.ρq_rai + Y_3d.c.ρq_sno
        b0_3d = _column_integrals(Y_3d, p_3d)
        CA.step_coupled_microphysics_sedimentation!(Y_3d, p_3d, 300.0)
        b1_3d = _column_integrals(Y_3d, p_3d)
        Pr_3d = _arr(p_3d.precomputed.surface_rain_flux)
        Ps_3d = _arr(p_3d.precomputed.surface_snow_flux)
        Pe_3d = _arr(p_3d.precomputed.col_integrated_precip_energy_tendency)
        nz_3d = Spaces.nlevels(topo.cent_space)
        _assert_column_conservation(b0_3d, b1_3d, 300.0, Pr_3d, Ps_3d, Pe_3d, nz_3d)
        if _is_cpu_state(Y_3d)
            @test _measure_sweep_allocs(Y_3d, p_3d, 300.0) == 0
        end
    end

    @testset "PrognosticEDMFX detrainment, entrainment, SGS, 0M, and Δt sweep" begin
        for FT in (Float32, Float64), with_sgs in (false, true)
            cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 20)
            Y0, p0 = _build_synthetic_1m_state(
                cspace,
                fspace;
                with_edmfx = true,
                with_sgs,
            )
            tps = CAP.thermodynamics_params(p0.params)
            z_c = Fields.coordinate_field(cspace).z
            ᶜΦ = p0.core.ᶜΦ

            # 1. Narrowing updraft (`a¹ = 0.25` above 2000 m, `0.05` in 1000..2000 m,
            #    `0` below 1000 m so ∂_z a¹ > 0) with rain initially only inside updraft.
            a1_prof = @. ifelse(
                z_c > FT(2000),
                FT(0.25),
                ifelse(z_c > FT(1000), FT(0.05), FT(0)),
            )
            @. Y0.c.sgsʲs.:(1).ρa = a1_prof * Y0.c.ρ
            @. Y0.c.sgsʲs.:(1).q_rai = ifelse(z_c > FT(2000), FT(3e-3), FT(0))
            @. Y0.c.sgsʲs.:(1).q_lcl = FT(0)
            @. Y0.c.sgsʲs.:(1).q_icl = FT(0)
            @. Y0.c.sgsʲs.:(1).q_sno = FT(0)
            @. Y0.c.sgsʲs.:(1).q_tot = FT(0.005) + Y0.c.sgsʲs.:(1).q_rai
            @. Y0.c.ρq_rai = Y0.c.sgsʲs.:(1).ρa * Y0.c.sgsʲs.:(1).q_rai
            @. Y0.c.ρq_tot = Y0.c.ρ * FT(0.005) + Y0.c.ρq_rai
            ᶜT = p0.precomputed.ᶜT⁰
            @. Y0.c.sgsʲs.:(1).mse = TD.moist_static_energy(
                tps,
                ᶜT,
                ᶜΦ,
                Y0.c.sgsʲs.:(1).q_tot,
                Y0.c.sgsʲs.:(1).q_rai,
                FT(0),
            )
            @. Y0.c.ρe_tot =
                Y0.c.ρ * (
                    TD.internal_energy(
                        tps,
                        ᶜT,
                        Y0.c.ρq_tot / Y0.c.ρ,
                        Y0.c.ρq_rai / Y0.c.ρ,
                        FT(0),
                    ) + ᶜΦ
                )

            for dt in FT.((1, 60, 180, 600))
                Y = deepcopy(Y0)
                p = deepcopy(p0)
                b0 = _column_integrals(Y, p)
                CA.step_coupled_microphysics_sedimentation!(Y, p, dt)
                b1 = _column_integrals(Y, p)

                P_rain = _arr(p.precomputed.surface_rain_flux)
                P_snow = _arr(p.precomputed.surface_snow_flux)
                P_ener = _arr(p.precomputed.col_integrated_precip_energy_tendency)
                _assert_column_conservation(b0, b1, dt, P_rain, P_snow, P_ener, 20)

                # Updraft state invariants
                ρ_arr = _arr(Y.c.ρ)
                ρa1_arr = _arr(Y.c.sgsʲs.:(1).ρa)
                qt1_arr = _arr(Y.c.sgsʲs.:(1).q_tot)
                ql1_arr = _arr(Y.c.sgsʲs.:(1).q_lcl)
                qi1_arr = _arr(Y.c.sgsʲs.:(1).q_icl)
                qr1_arr = _arr(Y.c.sgsʲs.:(1).q_rai)
                qs1_arr = _arr(Y.c.sgsʲs.:(1).q_sno)
                mse1_arr = _arr(Y.c.sgsʲs.:(1).mse)
                @test all(zero(FT) .<= ρa1_arr .<= ρ_arr)
                @test all(>=(zero(FT)), qt1_arr)
                @test all(>=(zero(FT)), ql1_arr)
                @test all(>=(zero(FT)), qi1_arr)
                @test all(>=(zero(FT)), qr1_arr)
                @test all(>=(zero(FT)), qs1_arr)
                @test all(
                    qt1_arr .+ FT(16) * eps(FT) .>=
                    ql1_arr .+ qi1_arr .+ qr1_arr .+ qs1_arr,
                )
                @test all(isfinite, mse1_arr)

                if dt == FT(180)
                    # Below z = 1000 m (`k = 1..5`), `a¹ == 0`, so detrained
                    # updraft rain appears in the grid-mean/environment
                    # (`ρq_rai > 0`) and reaches the surface.
                    qr_gs = _arr(Y.c.ρq_rai)
                    @test any(qr_gs[1:5] .> FT(1e-7))
                    @test all(P_rain .< zero(FT))
                    if with_sgs
                        pf_ed = _arr(p.precomputed.ᶜprecip_frac)
                        @test any(pf_ed .> zero(FT))
                        @test all(zero(FT) .<= pf_ed .<= one(FT))
                    end
                end
            end

            if _is_cpu_state(Y0)
                @test _measure_sweep_allocs(Y0, p0, FT(180)) == 0
                # The updraft equations handle cloud formation and conversion.
                @test _measure_sweep_allocs(
                    Y0,
                    p0,
                    FT(180);
                    skip_coupled_updraft_sources = true,
                ) == 0
            end
        end

        # 2. Widening updraft (`∂_z a¹ < 0`: `0` above 2500 m, `0.08` in 1200..2500 m,
        #    `0.25` below 1200 m) with rain falling from the environment aloft:
        #    lateral entrainment transfers environment precipitation into the updraft.
        cspace, fspace = _make_column_spaces(Float64; z_max = 4000.0, nz = 20)
        Yw, pw = _build_synthetic_1m_state(cspace, fspace; with_edmfx = true)
        tps = CAP.thermodynamics_params(pw.params)
        z_c = Fields.coordinate_field(cspace).z
        ᶜΦ = pw.core.ᶜΦ
        a1_wide = @. ifelse(
            z_c > 2500.0,
            0.0,
            ifelse(z_c > 1200.0, 0.08, 0.25),
        )
        @. Yw.c.sgsʲs.:(1).ρa = a1_wide * Yw.c.ρ
        @. Yw.c.sgsʲs.:(1).q_rai = 0.0
        @. Yw.c.sgsʲs.:(1).q_tot = 0.005
        @. Yw.c.ρq_rai = ifelse(z_c > 2500.0, Yw.c.ρ * 2.5e-3, 0.0)
        @. Yw.c.ρq_tot = Yw.c.ρ * 0.005 + Yw.c.ρq_rai
        ᶜT_w = pw.precomputed.ᶜT⁰
        @. Yw.c.sgsʲs.:(1).mse =
            TD.moist_static_energy(tps, ᶜT_w, ᶜΦ, 0.005, 0.0, 0.0)
        @. Yw.c.ρe_tot =
            Yw.c.ρ * (
                TD.internal_energy(
                    tps,
                    ᶜT_w,
                    Yw.c.ρq_tot / Yw.c.ρ,
                    Yw.c.ρq_rai / Yw.c.ρ,
                    0.0,
                ) + ᶜΦ
            )
        b0_w = _column_integrals(Yw, pw)
        CA.step_coupled_microphysics_sedimentation!(Yw, pw, 180.0)
        b1_w = _column_integrals(Yw, pw)
        @test any(_arr(Yw.c.sgsʲs.:(1).q_rai)[1:12] .> 1e-6)
        _assert_column_conservation(
            b0_w,
            b1_w,
            180.0,
            _arr(pw.precomputed.surface_rain_flux),
            _arr(pw.precomputed.surface_snow_flux),
            _arr(pw.precomputed.col_integrated_precip_energy_tendency),
            20,
        )

        # 3. Equilibrium 0M + PrognosticEDMFX
        Y0m, p0m = _build_synthetic_0m_edmfx_state(cspace, fspace)
        ρqt0_0m = copy(_arr(Y0m.c.ρq_tot))
        ρe0_0m = copy(_arr(Y0m.c.ρe_tot))
        b0_0m_ed = _column_integrals(Y0m, p0m)
        CA.step_coupled_microphysics_sedimentation!(Y0m, p0m, 120.0)
        b1_0m_ed = _column_integrals(Y0m, p0m)
        Pr_0m_ed = _arr(p0m.precomputed.surface_rain_flux)
        Ps_0m_ed = _arr(p0m.precomputed.surface_snow_flux)
        Pe_0m_ed = _arr(p0m.precomputed.col_integrated_precip_energy_tendency)
        @test all(Pr_0m_ed .< 0.0)
        @test _arr(p0m.precomputed.ᶜρ_dq_tot_dt) .* 120.0 ≈
              _arr(Y0m.c.ρq_tot) .- ρqt0_0m rtol = 1e-12 atol = 1e-14
        @test _arr(p0m.precomputed.ᶜρ_de_tot_dt) .* 120.0 ≈
              _arr(Y0m.c.ρe_tot) .- ρe0_0m rtol = 1e-12 atol = 1e-10
        @test all(0.0 .<= _arr(Y0m.c.sgsʲs.:(1).ρa) .<= _arr(Y0m.c.ρ))
        @test all(>=(0.0), _arr(Y0m.c.sgsʲs.:(1).q_tot))
        @test all(isfinite, _arr(Y0m.c.sgsʲs.:(1).mse))
        _assert_column_conservation(
            b0_0m_ed,
            b1_0m_ed,
            120.0,
            Pr_0m_ed,
            Ps_0m_ed,
            Pe_0m_ed,
            20,
        )
        if _is_cpu_state(Y0m)
            @test _measure_sweep_allocs(Y0m, p0m, 120.0) == 0
        end

        # 4. Float32 trace updraft (`ρa¹ = 1f-9 < eps(Float32)`): subsaturated
        #    dry trace draft preserves `mse¹` and `q_tot¹` without dilution.
        c32, f32 = _make_column_spaces(Float32; z_max = 4000.0f0, nz = 12)
        Yt1, pt1 = _build_synthetic_1m_state(c32, f32; with_edmfx = true)
        tps32 = CAP.thermodynamics_params(pt1.params)
        @. Yt1.c.ρq_lcl = 0.0f0
        @. Yt1.c.ρq_icl = 0.0f0
        @. Yt1.c.ρq_rai = 0.0f0
        @. Yt1.c.ρq_sno = 0.0f0
        @. Yt1.c.ρq_tot = Yt1.c.ρ * 0.002f0
        @. Yt1.c.sgsʲs.:(1).ρa = 1.0f-9
        @. Yt1.c.sgsʲs.:(1).q_tot = 0.002f0
        @. Yt1.c.sgsʲs.:(1).q_lcl = 0.0f0
        @. Yt1.c.sgsʲs.:(1).q_icl = 0.0f0
        @. Yt1.c.sgsʲs.:(1).q_rai = 0.0f0
        @. Yt1.c.sgsʲs.:(1).q_sno = 0.0f0
        @. Yt1.c.sgsʲs.:(1).mse = TD.moist_static_energy(
            tps32,
            pt1.precomputed.ᶜT⁰,
            pt1.core.ᶜΦ,
            0.002f0,
            0.0f0,
            0.0f0,
        )
        @. pt1.precomputed.ᶜTʲs.:(1) = pt1.precomputed.ᶜT⁰
        mse1_before = copy(_arr(Yt1.c.sgsʲs.:(1).mse))
        CA.step_coupled_microphysics_sedimentation!(Yt1, pt1, 120.0f0)
        @test isapprox(
            _arr(Yt1.c.sgsʲs.:(1).mse),
            mse1_before;
            rtol = 1.0f-5,
        )
        @test isapprox(
            _arr(Yt1.c.sgsʲs.:(1).q_tot),
            fill(0.002f0, size(mse1_before));
            rtol = 1.0f-5,
        )

        Yt2, pt2 = _build_synthetic_2m_state(c32, f32; with_edmfx = true)
        @. Yt2.c.ρq_lcl = 0.0f0
        @. Yt2.c.ρq_icl = 0.0f0
        @. Yt2.c.ρq_rai = 0.0f0
        @. Yt2.c.ρq_sno = 0.0f0
        @. Yt2.c.ρn_lcl = 0.0f0
        @. Yt2.c.ρn_rai = 0.0f0
        @. Yt2.c.ρq_tot = Yt2.c.ρ * 0.002f0
        @. Yt2.c.sgsʲs.:(1).ρa = 1.0f-9
        @. Yt2.c.sgsʲs.:(1).q_tot = 0.002f0
        @. Yt2.c.sgsʲs.:(1).q_lcl = 0.0f0
        @. Yt2.c.sgsʲs.:(1).q_icl = 0.0f0
        @. Yt2.c.sgsʲs.:(1).q_rai = 0.0f0
        @. Yt2.c.sgsʲs.:(1).q_sno = 0.0f0
        @. Yt2.c.sgsʲs.:(1).n_lcl = 0.0f0
        @. Yt2.c.sgsʲs.:(1).n_rai = 0.0f0
        @. Yt2.c.sgsʲs.:(1).mse = TD.moist_static_energy(
            tps32,
            pt2.precomputed.ᶜT⁰,
            pt2.core.ᶜΦ,
            0.002f0,
            0.0f0,
            0.0f0,
        )
        @. pt2.precomputed.ᶜTʲs.:(1) = pt2.precomputed.ᶜT⁰
        mse2_before = copy(_arr(Yt2.c.sgsʲs.:(1).mse))
        CA.step_coupled_microphysics_sedimentation!(
            Yt2,
            pt2,
            120.0f0;
            dt_sub_2m = 30.0f0,
        )
        @test isapprox(
            _arr(Yt2.c.sgsʲs.:(1).mse),
            mse2_before;
            rtol = 1.0f-5,
        )
    end

    @testset "Unified dispatch: 2M, 2MP3, 0M, AtmosSimulation + SGS quadrature" begin
        # 1. Subcycled 2M with step-mean tendencies (grid-mean & PrognosticEDMFX)
        for with_edmfx in (false, true)
            cspace, fspace = _make_column_spaces(Float64; z_max = 6000.0, nz = 20)
            Y2_base, p2_base = _build_synthetic_2m_state(cspace, fspace; with_edmfx)
            for dt in (1.0, 60.0, 300.0, 600.0)
                Y2 = deepcopy(Y2_base)
                p2 = deepcopy(p2_base)
                b0 = _column_integrals(Y2, p2)
                CA.step_coupled_microphysics_sedimentation!(Y2, p2, dt; dt_sub_2m = 30.0)
                b1 = _column_integrals(Y2, p2)

                Pr = _arr(p2.precomputed.surface_rain_flux)
                Ps = _arr(p2.precomputed.surface_snow_flux)
                Pe = _arr(p2.precomputed.col_integrated_precip_energy_tendency)

                _assert_column_conservation(b0, b1, dt, Pr, Ps, Pe, 20)
                @test all(>=(0.0), _arr(Y2.c.ρn_lcl))
                @test all(>=(0.0), _arr(Y2.c.ρn_rai))
                @test any(>(0.0), _arr(p2.precomputed.ᶜwₙₗ))
                @test any(>(0.0), _arr(p2.precomputed.ᶜwₙᵣ))
                if with_edmfx
                    @test all(0.0 .<= _arr(Y2.c.sgsʲs.:(1).ρa) .<= _arr(Y2.c.ρ))
                    @test all(>=(0.0), _arr(Y2.c.sgsʲs.:(1).q_tot))
                    @test all(isfinite, _arr(Y2.c.sgsʲs.:(1).mse))
                end
            end
            if _is_cpu_state(Y2_base)
                @test _measure_sweep_allocs(Y2_base, p2_base, 120.0) == 0
            end
        end

        # 2MP3 is unsupported, with or without PrognosticEDMFX or SGS quadrature
        cspace_p3, fspace_p3 = _make_column_spaces(Float64; z_max = 6000.0, nz = 10)
        Yp3, pp3 = _build_synthetic_2m_state(cspace_p3, fspace_p3; with_p3 = true)
        edmfx_p3 = CA.PrognosticEDMFX{1, false}(0.1)
        for atmos_p3 in (
            pp3.atmos,
            (; pp3.atmos..., turbconv_model = edmfx_p3),
            (; pp3.atmos..., sgs_quadrature = CA.SGSQuadrature(Float64)),
        )
            Yp3_case = deepcopy(Yp3)
            ρq_icl_before = copy(_arr(Yp3_case.c.ρq_icl))
            @test_throws ArgumentError CA.step_coupled_microphysics_sedimentation!(
                Yp3_case,
                (; pp3..., atmos = atmos_p3),
                60.0,
            )
            @test _arr(Yp3_case.c.ρq_icl) == ρq_icl_before
        end

        # 2M rejects SGSQuadrature
        Y2_q, p2_q = _build_synthetic_2m_state(cspace_p3, fspace_p3)
        p2_q_sgs = (;
            p2_q...,
            atmos = (; p2_q.atmos..., sgs_quadrature = CA.SGSQuadrature(Float64)),
        )
        @test_throws ErrorException CA.step_coupled_microphysics_sedimentation!(
            Y2_q,
            p2_q_sgs,
            60.0,
        )

        # Verify 2M aerosol activation produces droplet number sources when `w > 0`
        for with_edmfx in (false, true)
            cspace_a, fspace_a = _make_column_spaces(Float64; z_max = 6000.0, nz = 20)
            Y_base_a, p_base_a = _build_synthetic_2m_state(
                cspace_a,
                fspace_a;
                with_p3 = false,
                with_edmfx,
            )
            fill!(Y_base_a.c.ρn_lcl, 0.0)
            z_a = Fields.coordinate_field(cspace_a).z
            ᶜT_a = @. 288.0 - 0.0065 * z_a
            tps_a = CAP.thermodynamics_params(p_base_a.params)
            ᶜq_sat_a = @. TD.q_vap_saturation(
                tps_a,
                ᶜT_a,
                Y_base_a.c.ρ,
                TD.Liquid(),
            )
            @. Y_base_a.c.ρq_tot =
                Y_base_a.c.ρ * (ᶜq_sat_a * 1.0005) +
                Y_base_a.c.ρq_lcl +
                Y_base_a.c.ρq_icl +
                Y_base_a.c.ρq_rai +
                Y_base_a.c.ρq_sno
            @. Y_base_a.c.ρe_tot =
                Y_base_a.c.ρ * (
                    TD.internal_energy(
                        tps_a,
                        ᶜT_a,
                        Y_base_a.c.ρq_tot / Y_base_a.c.ρ,
                        (Y_base_a.c.ρq_lcl + Y_base_a.c.ρq_rai) / Y_base_a.c.ρ,
                        (Y_base_a.c.ρq_icl + Y_base_a.c.ρq_sno) / Y_base_a.c.ρ,
                    ) + p_base_a.core.ᶜΦ
                )
            ᶜlg_a = Fields.local_geometry_field(cspace_a)
            ᶜu_up = broadcast(
                lg -> Geometry.Covariant123Vector(
                    Geometry.UVWVector(0.0, 0.0, 2.0),
                    lg,
                ),
                ᶜlg_a,
            )
            prescribed_aerosols_field = broadcast(
                _ -> (; SSLT01 = 1e-8, SO4 = 1e-8),
                zeros(cspace_a),
            )
            scratch_a = (;
                ᶜtemp_scalar = zeros(cspace_a),
                ᶜtemp_scalar_2 = zeros(cspace_a),
                ᶜtemp_scalar_3 = zeros(cspace_a),
            )
            if with_edmfx
                fill!(Y_base_a.c.sgsʲs.:(1).n_lcl, 0.0)
                @. Y_base_a.c.sgsʲs.:(1).q_tot = Y_base_a.c.ρq_tot / Y_base_a.c.ρ
                _set_draft_w!(Y_base_a, 2.0)
                @. p_base_a.precomputed.ᶜu⁰ = ᶜu_up
            else
                @. p_base_a.precomputed.ᶜu = ᶜu_up
            end
            Y_no_aero = deepcopy(Y_base_a)
            p_no_aero = deepcopy(p_base_a)
            CA.step_coupled_microphysics_sedimentation!(
                Y_no_aero,
                p_no_aero,
                10.0;
                dt_sub_2m = 10.0,
            )
            Y_aero = deepcopy(Y_base_a)
            p_aero = (;
                deepcopy(p_base_a)...,
                tracers = (; prescribed_aerosols_field),
                scratch = merge(p_base_a.scratch, scratch_a),
            )
            CA.step_coupled_microphysics_sedimentation!(
                Y_aero,
                p_aero,
                10.0;
                dt_sub_2m = 10.0,
            )
            @test any(_arr(Y_aero.c.ρn_lcl) .> _arr(Y_no_aero.c.ρn_lcl)) ||
                  maximum(_arr(Y_aero.c.ρn_lcl) .- _arr(Y_no_aero.c.ρn_lcl)) > 0.0
            if with_edmfx
                @test maximum(
                    _arr(Y_aero.c.sgsʲs.:(1).n_lcl) .-
                    _arr(Y_no_aero.c.sgsʲs.:(1).n_lcl),
                ) > 0.0
            end
        end

        # 2. Full `AtmosSimulation` integration: 0M and 1M + SGS quadrature + `ᶜprecip_frac`
        mktempdir() do tmp_out
            cfg_0m = CA.AtmosConfig(
                Dict(
                    "initial_condition" => "DYCOMS_RF02",
                    "microphysics_model" => "0M",
                    "config" => "column",
                    "z_stretch" => false,
                    "output_default_diagnostics" => false,
                    "output_dir" => joinpath(tmp_out, "sim_0m"),
                );
                job_id = "sweep_test_0m",
            )
            sim_0m = generate_test_simulation(cfg_0m)
            nz_0m = Spaces.nlevels(axes(sim_0m.Y.c.ρ))
            b0_0m = _column_integrals(sim_0m.Y, sim_0m.p)
            CA.step_coupled_microphysics_sedimentation!(sim_0m.Y, sim_0m.p, Float32(120))
            b1_0m = _column_integrals(sim_0m.Y, sim_0m.p)
            Pr_0m = _arr(sim_0m.p.precomputed.surface_rain_flux)
            Ps_0m = _arr(sim_0m.p.precomputed.surface_snow_flux)
            Pe_0m = _arr(sim_0m.p.precomputed.col_integrated_precip_energy_tendency)
            _assert_column_conservation(b0_0m, b1_0m, 120.0f0, Pr_0m, Ps_0m, Pe_0m, nz_0m)
            if _is_cpu_state(sim_0m.Y)
                @test _measure_sweep_allocs(sim_0m.Y, sim_0m.p, Float32(120)) == 0
            end

            cfg_1m_sgs = CA.AtmosConfig(
                Dict(
                    "initial_condition" => "PrecipitatingColumn",
                    "microphysics_model" => "1M",
                    "config" => "column",
                    "z_stretch" => false,
                    "use_sgs_quadrature" => true,
                    "sgs_distribution" => "gaussian",
                    "quadrature_order" => 2,
                    "output_default_diagnostics" => false,
                    "output_dir" => joinpath(tmp_out, "sim_1m_sgs"),
                );
                job_id = "sweep_test_1m_sgs",
            )
            sim_1m = generate_test_simulation(cfg_1m_sgs)
            nz_1m = Spaces.nlevels(axes(sim_1m.Y.c.ρ))
            # Seed top-half cloud fraction and precipitation so in-sweep `ᶜprecip_frac`
            # exercises maximum-random overlap decay on `q̄_sed`.
            @. sim_1m.p.precomputed.ᶜcloud_fraction = Float32(0.4)
            @. sim_1m.p.precomputed.ᶜprecip_frac = Float32(0)
            b0_1m = _column_integrals(sim_1m.Y, sim_1m.p)
            CA.step_coupled_microphysics_sedimentation!(sim_1m.Y, sim_1m.p, Float32(120))
            b1_1m = _column_integrals(sim_1m.Y, sim_1m.p)
            Pr_1m = _arr(sim_1m.p.precomputed.surface_rain_flux)
            Ps_1m = _arr(sim_1m.p.precomputed.surface_snow_flux)
            Pe_1m = _arr(sim_1m.p.precomputed.col_integrated_precip_energy_tendency)
            pf_after = _arr(sim_1m.p.precomputed.ᶜprecip_frac)
            @test any(pf_after .> 0.0f0)
            @test all(0.0f0 .<= pf_after .<= 1.0f0)
            _assert_column_conservation(b0_1m, b1_1m, 120.0f0, Pr_1m, Ps_1m, Pe_1m, nz_1m)
            if _is_cpu_state(sim_1m.Y)
                @test _measure_sweep_allocs(sim_1m.Y, sim_1m.p, Float32(120)) == 0
            end
        end
    end

    @testset "Equation parity with the tendency formulation" begin
        @testset "2M number adjustment enters once, through MS" begin
            for FT in (Float32, Float64)
                params = CA.ClimaAtmosParameters(FT)
                tps = CAP.thermodynamics_params(params)
                cm2p = CAP.microphysics_2m_params(params)
                sb = cm2p.warm_rain.seifert_beheng
                numadj_lcl = (;
                    τ = sb.numadj.τ,
                    x_min = sb.pdf_c.xc_min,
                    x_max = sb.pdf_c.xc_max,
                )
                ρ = FT(1)
                T = FT(285)
                q_lcl = FT(1e-6)
                # Mean droplet mass 100 times below `x_min`, so the relaxation
                # toward the mass limits dominates the number tendency.
                n_lcl = FT(100) * q_lcl / FT(sb.pdf_c.xc_min)
                q_tot = TD.q_vap_saturation(tps, T, ρ, TD.Liquid()) + q_lcl
                dn_adj = CM.Microphysics2M.number_tendency_from_mass_limits(
                    numadj_lcl,
                    q_lcl,
                    n_lcl,
                )
                @test dn_adj < zero(FT)
                cm1p = CAP.microphysics_1m_params(params)
                cmc = CAP.microphysics_cloud_params(params)
                for dt in FT.((1, 30, 300))
                    # Cell step without sedimentation and inflow.
                    step = CA._cell_step_2m(
                        MS.FixedDensityEnergy(),
                        cm2p, cm1p, cmc, tps, ρ, T, q_tot,
                        SA.SVector{4, FT}(q_lcl, 0, 0, 0),
                        SA.SVector{2, FT}(n_lcl, 0),
                        zero(SA.SVector{4, FT}),
                        zero(SA.SVector{2, FT}),
                        zero(FT), zero(FT), dt,
                    )
                    # One relaxation toward the number at the lower mass
                    # limit over `dt`; a second one would square the decay
                    # factor.
                    n_target = step.q_new[1] / FT(sb.pdf_c.xc_min)
                    decay = exp(-dt / FT(sb.numadj.τ))
                    n_once = n_target + (n_lcl - n_target) * decay
                    @test isapprox(step.n_new[1], n_once; rtol = FT(1e-3))
                    @test step.n_out[1] == zero(FT)
                    @test isapprox(step.q_new[1], q_lcl; rtol = FT(1e-3))
                end
            end
        end

        @testset "Phase-change ΔT of the cell step matches Thermodynamics" begin
            FT = Float64
            params = CA.ClimaAtmosParameters(FT)
            tps = CAP.thermodynamics_params(params)
            T0 = FT(268)
            q_tot = FT(0.012)
            q_liq = FT(2e-3)
            q_ice = FT(1e-3)
            heating(constraint) =
                MS.PhaseChangeHeating(constraint, tps, T0, q_tot, q_liq, q_ice)
            # Condensation, deposition, freezing/riming, melting, and mixtures.
            for (Δl, Δi) in (
                (1e-3, 0.0),
                (0.0, 8e-4),
                (-6e-4, 6e-4),
                (5e-4, -5e-4),
                (-1e-3, 0.0),
                (7e-4, 4e-4),
            )
                # Fixed e_int and ρ (grid-mean cell step).
                e_int = TD.internal_energy(tps, T0, q_tot, q_liq, q_ice)
                T_v = TD.air_temperature(tps, e_int, q_tot, q_liq + Δl, q_ice + Δi)
                ΔT_v = MS.phase_change_ΔT(heating(MS.FixedDensityEnergy()), Δl, Δi)
                @test isapprox(ΔT_v, T_v - T0; rtol = 1e-10, atol = 1e-12)
                # Fixed h and p (EDMF subdomain steps).
                h = TD.enthalpy(e_int, TD.gas_constant_air(tps, q_tot, q_liq, q_ice), T0)
                T_p = TD.air_temperature(
                    tps,
                    TD.ph(),
                    h,
                    q_tot,
                    q_liq + Δl,
                    q_ice + Δi,
                )
                ΔT_p = MS.phase_change_ΔT(heating(MS.FixedPressureEnthalpy()), Δl, Δi)
                @test isapprox(ΔT_p, T_p - T0; rtol = 1e-10, atol = 1e-12)
                # Freezing and riming warm, melting cools.
                if Δl == -Δi
                    @test sign(ΔT_v) == sign(Δi)
                    @test sign(ΔT_p) == sign(Δi)
                end
            end
        end

        @testset "Sweep environment from specific_env_value" begin
            FT = Float64
            ρ = FT(1.1)
            ρq = FT(1.1e-3)
            for a_half in FT.((1e-5, 0.1)), a1 in FT.((0.1, 0.8))
                tc = CA.PrognosticEDMFX{1, false}(a_half)
                ρa1 = a1 * ρ
                ρa0 = ρ - ρa1
                for q1 in FT.((0, 5e-4, 1e-3))
                    sgs = ((; ρa = ρa1, q_rai = q1),)
                    χ⁰ = CA.specific_env_value(@name(q_rai), ρq, ρ, sgs, ρa0, tc)
                    χ⁰_sweep = CA._sweep_environment_value(
                        @name(q_rai), ρq, ρ, sgs, ρa0, tc, ρq, ρa1, q1, ρa0,
                    )
                    # Realizable state outside the `specific` blend: the sweep
                    # sees the transport environment.
                    if a_half < 1e-3
                        @test χ⁰_sweep == max(zero(FT), χ⁰)
                    else
                        @test χ⁰_sweep <= max(zero(FT), χ⁰)
                    end
                end
                # Updraft pool larger than the grid mean, or negative updraft
                # tracer: the environment is bounded by the residual of the
                # non-negative updraft pool.
                for (q1_raw, q1_pool) in ((FT(2e-3), ρq / ρa1), (FT(-1e-3), FT(0)))
                    sgs = ((; ρa = ρa1, q_rai = q1_raw),)
                    χ⁰_sweep = CA._sweep_environment_value(
                        @name(q_rai), ρq, ρ, sgs, ρa0, tc, ρq, ρa1, q1_pool, ρa0,
                    )
                    @test χ⁰_sweep >= zero(FT)
                    @test ρa0 * χ⁰_sweep + ρa1 * q1_pool <= ρq * (1 + 4 * eps(FT))
                end
            end
            # The `specific` blend applies at small environment area.
            tc_blend = CA.PrognosticEDMFX{1, false}(FT(0.1))
            ρa1 = FT(0.85) * ρ
            q1 = FT(2e-4)
            sgs = ((; ρa = ρa1, q_rai = q1),)
            χ⁰_blend = CA._sweep_environment_value(
                @name(q_rai), ρq, ρ, sgs, ρ - ρa1, tc_blend, ρq, ρa1, q1, ρ - ρa1,
            )
            @test χ⁰_blend < (ρq - ρa1 * q1) / (ρ - ρa1)

            # A column sweep in the blend regime conserves mass, water, and
            # energy.
            cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 16)
            Yb, pb = _build_synthetic_1m_state(cspace, fspace; with_edmfx = true)
            tps = CAP.thermodynamics_params(pb.params)
            z_c = Fields.coordinate_field(cspace).z
            @. Yb.c.sgsʲs.:(1).ρa = FT(0.85) * Yb.c.ρ
            @. Yb.c.sgsʲs.:(1).q_rai = ifelse(z_c > FT(2000), FT(2e-3), FT(0))
            @. Yb.c.sgsʲs.:(1).q_tot = FT(0.004) + Yb.c.sgsʲs.:(1).q_rai
            @. Yb.c.ρq_rai = Yb.c.ρ * ifelse(z_c > FT(1000), FT(1.5e-3), FT(0))
            @. Yb.c.ρq_tot = Yb.c.ρ * FT(0.004) + Yb.c.ρq_rai
            @. Yb.c.sgsʲs.:(1).mse = TD.moist_static_energy(
                tps,
                pb.precomputed.ᶜT⁰,
                pb.core.ᶜΦ,
                Yb.c.sgsʲs.:(1).q_tot,
                Yb.c.sgsʲs.:(1).q_rai,
                FT(0),
            )
            b0 = _column_integrals(Yb, pb)
            CA.step_coupled_microphysics_sedimentation!(Yb, pb, FT(120))
            b1 = _column_integrals(Yb, pb)
            _assert_column_conservation(
                b0,
                b1,
                FT(120),
                _arr(pb.precomputed.surface_rain_flux),
                _arr(pb.precomputed.surface_snow_flux),
                _arr(pb.precomputed.col_integrated_precip_energy_tendency),
                16,
            )
            @test all(>=(zero(FT)), _arr(Yb.c.ρq_rai))
        end

        # Updraft column that widens downward at 2500 m below environment rain
        # (1M) or cloud ice (2M); the environment carries horizontal wind `U`
        # and the matching kinetic energy.
        function _widening_updraft_state(nm, U; a1_low = 0.08)
            FT = Float64
            cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 20)
            Y, p =
                nm == :one_moment ?
                _build_synthetic_1m_state(cspace, fspace; with_edmfx = true) :
                _build_synthetic_2m_state(cspace, fspace; with_edmfx = true)
            tps = CAP.thermodynamics_params(p.params)
            z_c = Fields.coordinate_field(cspace).z
            ᶜΦ = p.core.ᶜΦ
            ᶜT = copy(p.precomputed.ᶜT⁰)
            sgs = Y.c.sgsʲs.:(1)
            @. sgs.ρa = ifelse(z_c > FT(2500), FT(0), FT(a1_low) * Y.c.ρ)
            @. sgs.q_lcl = FT(0)
            @. sgs.q_icl = FT(0)
            @. sgs.q_rai = FT(0)
            @. sgs.q_sno = FT(0)
            @. sgs.q_tot = FT(0.004)
            @. Y.c.ρq_lcl = FT(0)
            @. Y.c.ρq_sno = FT(0)
            if nm == :one_moment
                @. Y.c.ρq_icl = FT(0)
                @. Y.c.ρq_rai = ifelse(z_c > FT(2500), Y.c.ρ * FT(2.5e-3), FT(0))
            else
                @. Y.c.ρq_rai = FT(0)
                @. Y.c.ρn_lcl = FT(0)
                @. Y.c.ρn_rai = FT(0)
                @. sgs.n_lcl = FT(0)
                @. sgs.n_rai = FT(0)
                @. Y.c.ρq_icl = ifelse(z_c > FT(2500), Y.c.ρ * FT(1e-3), FT(0))
            end
            @. Y.c.ρq_tot = Y.c.ρ * FT(0.004) + Y.c.ρq_rai + Y.c.ρq_icl
            @. sgs.mse = TD.moist_static_energy(tps, ᶜT, ᶜΦ, FT(0.004), FT(0), FT(0))
            @. p.precomputed.ᶜTʲs.:(1) = ᶜT
            ᶜlg = Fields.local_geometry_field(cspace)
            u_env = Geometry.UVWVector(FT(U), zero(FT), zero(FT))
            p.precomputed.ᶜu⁰ .=
                broadcast(lg -> Geometry.Covariant123Vector(u_env, lg), ᶜlg)
            @. Y.c.ρe_tot =
                Y.c.ρ * (
                    TD.internal_energy(
                        tps,
                        ᶜT,
                        Y.c.ρq_tot / Y.c.ρ,
                        Y.c.ρq_rai / Y.c.ρ,
                        Y.c.ρq_icl / Y.c.ρ,
                    ) + ᶜΦ
                ) + (Y.c.ρ - sgs.ρa) * FT(U)^2 / 2
            k_entr = findlast(z -> z <= 2500, _arr(z_c))
            return Y, p, k_entr
        end

        @testset "Updraft sedimentation exchange ($nm)" for nm in
                                                            (:one_moment, :two_moment)
            run!(Y, p) =
                nm == :one_moment ?
                CA.step_coupled_microphysics_sedimentation!(Y, p, 120.0) :
                CA.step_coupled_microphysics_sedimentation!(
                    Y,
                    p,
                    120.0;
                    dt_sub_2m = 120.0,
                )
            sed_name = nm == :one_moment ? :q_rai : :q_icl
            # Entrainment of environment condensate for any updraft area,
            # including areas below `min_area`.
            a_min = CAP.min_area(CAP.turbconv_params(CA.ClimaAtmosParameters(Float64)))
            for a1_low in (0.08, 0.2 * a_min)
                Y, p, k_entr = _widening_updraft_state(nm, 0.0; a1_low)
                b0 = _column_integrals(Y, p)
                run!(Y, p)
                b1 = _column_integrals(Y, p)
                q_sed1 = _arr(getproperty(Y.c.sgsʲs.:(1), sed_name))
                @test q_sed1[k_entr] > 0
                _assert_column_conservation(
                    b0,
                    b1,
                    120.0,
                    _arr(p.precomputed.surface_rain_flux),
                    _arr(p.precomputed.surface_snow_flux),
                    _arr(p.precomputed.col_integrated_precip_energy_tendency),
                    20,
                )
            end
            # The entrained condensate brings `h + Φ` into the updraft `mse`;
            # its kinetic energy, here raised by environment wind, stays in the
            # grid-mean energy.
            Y_calm, p_calm, k_entr = _widening_updraft_state(nm, 0.0)
            Y_wind, p_wind, _ = _widening_updraft_state(nm, 30.0)
            run!(Y_calm, p_calm)
            b0_wind = _column_integrals(Y_wind, p_wind)
            run!(Y_wind, p_wind)
            b1_wind = _column_integrals(Y_wind, p_wind)
            mse_calm = _arr(Y_calm.c.sgsʲs.:(1).mse)[k_entr]
            mse_wind = _arr(Y_wind.c.sgsʲs.:(1).mse)[k_entr]
            @test _arr(getproperty(Y_wind.c.sgsʲs.:(1), sed_name))[k_entr] > 0
            @test isapprox(mse_wind, mse_calm; rtol = 1e-13)
            _assert_column_conservation(
                b0_wind,
                b1_wind,
                120.0,
                _arr(p_wind.precomputed.surface_rain_flux),
                _arr(p_wind.precomputed.surface_snow_flux),
                _arr(p_wind.precomputed.col_integrated_precip_energy_tendency),
                20,
            )
        end

        @testset "0M EDMFX rain/snow split by subdomain temperature" begin
            cspace, fspace = _make_column_spaces(Float64; z_max = 4000.0, nz = 16)
            for (T_env, T_up) in ((290.0, 255.0), (255.0, 290.0))
                Y, p = _build_synthetic_0m_edmfx_state(cspace, fspace)
                tps = CAP.thermodynamics_params(p.params)
                # Only the updraft holds condensate above the removal threshold.
                @. p.precomputed.ᶜT⁰ = T_env
                @. p.precomputed.ᶜTʲs.:(1) = T_up
                @. p.precomputed.ᶜq_liq⁰ = 0.0
                @. p.precomputed.ᶜq_ice⁰ = 0.0
                _set_0m_updraft_condensate!(Y, p, 0.006)
                b0 = _column_integrals(Y, p)
                CA.step_coupled_microphysics_sedimentation!(Y, p, 120.0)
                b1 = _column_integrals(Y, p)
                P_rain = _arr(p.precomputed.surface_rain_flux)
                P_snow = _arr(p.precomputed.surface_snow_flux)
                P_ener = _arr(p.precomputed.col_integrated_precip_energy_tendency)
                if T_up > 273.15
                    @test all(P_rain .< 0.0) && all(P_snow .== 0.0)
                else
                    # The updraft snow melts as it falls through the warm
                    # environment; only the snow of the lowest cell reaches
                    # the surface as snow.
                    @test all(P_snow .< 0.0) && all(P_rain .< P_snow)
                end
                _assert_column_conservation(b0, b1, 120.0, P_rain, P_snow, P_ener, 16)
            end
        end

        @testset "0M EDMFX updraft precipitation timescale ratio" begin
            cspace, fspace = _make_column_spaces(Float64; z_max = 4000.0, nz = 16)
            ratio_params(r) = CA.ClimaAtmosParameters(
                CP.create_toml_dict(
                    Float64;
                    override_file = Dict(
                        "precipitation_timescale_updraft_ratio" =>
                            Dict("value" => r, "type" => "float"),
                    ),
                ),
            )
            # Condensate in one subdomain at a time, above the threshold.
            function run_ratio(r, updraft::Bool)
                Y, p = _build_synthetic_0m_edmfx_state(
                    cspace, fspace; params = ratio_params(r),
                )
                q_up, q_env = updraft ? (0.006, 0.0) : (0.0, 0.006)
                _set_0m_updraft_condensate!(Y, p, q_up)
                @. p.precomputed.ᶜq_liq⁰ = q_env
                b0 = _column_integrals(Y, p)
                CA.step_coupled_microphysics_sedimentation!(Y, p, 120.0)
                b1 = _column_integrals(Y, p)
                P_rain = _arr(p.precomputed.surface_rain_flux)
                P_snow = _arr(p.precomputed.surface_snow_flux)
                P_ener = _arr(p.precomputed.col_integrated_precip_energy_tendency)
                _assert_column_conservation(b0, b1, 120.0, P_rain, P_snow, P_ener, 16)
                P_up = _arr(p.precomputed.col_integrated_updraft_precip)
                return (; P = P_rain .+ P_snow, P_up)
            end
            up1, up_half = run_ratio(1.0, true), run_ratio(0.5, true)
            env1, env_half = run_ratio(1.0, false), run_ratio(0.5, false)
            # The updraft condensate excess decays over the step with the
            # updraft timescale, `τ` or `τ / 2`; all of the removal is updraft
            # precipitation.
            τ = CAP.microphysics_0m_params(ratio_params(1.0)).precip.τ_precip
            decay_ratio = (1 - exp(-2 * 120.0 / τ)) / (1 - exp(-120.0 / τ))
            @test all(up1.P .< 0)
            @test up_half.P ≈ decay_ratio .* up1.P rtol = 1e-12
            @test up1.P_up ≈ up1.P rtol = 1e-12
            @test up_half.P_up ≈ up_half.P rtol = 1e-12
            # The environment keeps the grid-mean timescale.
            @test all(env1.P .< 0)
            @test env_half.P == env1.P
            @test all(iszero, env1.P_up)
        end
    end

    @testset "Time integration of the 0M and 2M sweeps" begin
        @testset "0M removal is a decay of the condensate excess" begin
            cspace, fspace = _make_column_spaces(Float64; z_max = 4000.0, nz = 16)
            cm0 = CAP.microphysics_0m_params(CA.ClimaAtmosParameters(Float64))
            # Mass [kg/m²] that one step removes from a column with 1 g/kg of
            # condensate in one subdomain, which keeps the per-step bound of
            # the removal (a third of the total water) inactive for every `dt`.
            function removed_mass(dt, updraft::Bool)
                Y, p = _build_synthetic_0m_edmfx_state(cspace, fspace)
                q_up, q_env = updraft ? (1e-3, 0.0) : (0.0, 1e-3)
                _set_0m_updraft_condensate!(Y, p, q_up)
                @. p.precomputed.ᶜq_liq⁰ = q_env
                CA.step_coupled_microphysics_sedimentation!(Y, p, dt)
                P =
                    _arr(p.precomputed.surface_rain_flux) .+
                    _arr(p.precomputed.surface_snow_flux)
                return -P[1] * dt
            end
            for (updraft, τ) in (
                (false, cm0.precip.τ_precip),
                (true, cm0.precip_updraft.τ_precip),
            )
                # The excess of the fixed state decays as `exp(-t / τ)`, so
                # the removed mass over `1 - exp(-dt / τ)` is the column
                # excess for every `dt`, and the removal approaches the
                # excess for `dt ≫ τ`.
                excess = map((1.0, 60.0, 600.0, 3600.0, 1e5)) do dt
                    removed_mass(dt, updraft) / -expm1(-dt / τ)
                end
                @test excess[1] > 0
                @test all(isapprox.(excess, excess[1]; rtol = 1e-10))
            end
        end

        @testset "2M cell step: species, bounds, and budgets" begin
            for FT in (Float32, Float64)
                params = CA.ClimaAtmosParameters(FT)
                tps = CAP.thermodynamics_params(params)
                cm2p = CAP.microphysics_2m_params(params)
                cm1p = CAP.microphysics_1m_params(params)
                cmc = CAP.microphysics_cloud_params(params)
                ρ = FT(1)
                T = FT(285)
                q_sat = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
                # Cloud liquid, cloud ice, rain, and snow, with mean drop
                # masses within the limits, and an inflow of rain and snow.
                q = SA.SVector{4, FT}(5e-4, 1e-5, 2e-4, 1e-5)
                n = SA.SVector{2, FT}(1e8, 2e4)
                S_in = SA.SVector{4, FT}(0, 0, 1e-6, 1e-8)
                S_n_in = SA.SVector{2, FT}(0, 1e2)
                dn_act = FT(1e5)
                for constraint in
                    (MS.FixedDensityEnergy(), MS.FixedPressureEnthalpy()),
                    rh in FT.((0.6, 1, 1.001)),
                    inv_dz in FT.((0, 1 / 300)),
                    dt in FT.((1, 30, 360))

                    q_tot = rh * q_sat + sum(q)
                    step = CA._cell_step_2m(
                        constraint, cm2p, cm1p, cmc, tps, ρ, T, q_tot, q, n,
                        S_in, S_n_in, dn_act, inv_dz, dt,
                    )
                    @test all(>=(zero(FT)), step.q_new)
                    @test all(>=(zero(FT)), step.q_out)
                    @test all(>=(zero(FT)), step.n_new)
                    @test all(>=(zero(FT)), step.n_out)
                    # Vapor, the residual of the total water after the
                    # sedimentation, stays non-negative.
                    q_tot_new = q_tot + sum(S_in) * dt - sum(step.q_out)
                    @test q_tot_new - sum(step.q_new) >= zero(FT)

                    # Cloud liquid and rain are those of the CloudMicrophysics
                    # cell step for the vapor and liquid of the cell, with
                    # the activation as an inflow of droplet number.
                    warm = MS.coupled_step(
                        MS.Microphysics2Moment(),
                        constraint, cm2p, tps, ρ, T, q_tot - q[2] - q[4],
                        MS.WarmRain2M(q[1], n[1], q[3], n[2]),
                        MS.WarmRain2M(
                            S_in[1], S_n_in[1] + dn_act, S_in[3], S_n_in[2],
                        ),
                        MS.WarmRain2M(
                            step.w[1], step.w_n[1], step.w[3], step.w_n[2],
                        ) * inv_dz,
                        dt,
                    )
                    @test step.q_new[1] == warm.x_new.q_lcl
                    @test step.q_new[3] == warm.x_new.q_rai
                    @test step.n_new == SA.SVector(warm.x_new.n_lcl, warm.x_new.n_rai)
                    @test step.q_out[1] == warm.x_out.q_lcl
                    @test step.q_out[3] == warm.x_out.q_rai
                    @test step.n_out == SA.SVector(warm.x_out.n_lcl, warm.x_out.n_rai)

                    # Cloud ice and snow sediment only: what a species holds
                    # and passed down is what it held and received.
                    for s in (2, 4)
                        held = q[s] + S_in[s] * dt
                        @test isapprox(
                            step.q_new[s] + step.q_out[s], held;
                            rtol = 8 * eps(FT),
                        )
                        @test iszero(inv_dz) == iszero(step.q_out[s])
                    end
                end
            end
        end

        @testset "2M cloud liquid relaxes to saturation (substeps of 1 to 360 s)" begin
            cspace, fspace = _make_column_spaces(Float64; z_max = 2000.0, nz = 10)
            T_init = 285.0
            q_lcl_init = 5e-4
            # Saturation excess, temperature, and cloud liquid in a middle
            # level of a uniform cloud column with the initial excess `δq`,
            # before and after each of `n_steps` sweeps of one substep `dt`.
            function relaxation(δq, dt, n_steps)
                Y, p = _build_synthetic_2m_state(cspace, fspace)
                tps = CAP.thermodynamics_params(p.params)
                q_sat = TD.q_vap_saturation(tps, T_init, 1.0, TD.Liquid())
                q_tot = q_sat + q_lcl_init + δq
                e_int = TD.internal_energy(tps, T_init, q_tot, q_lcl_init, 0.0)
                fill!(Y.c.ρ, 1.0)
                fill!(Y.c.ρq_tot, q_tot)
                fill!(Y.c.ρq_lcl, q_lcl_init)
                fill!(Y.c.ρn_lcl, 1e8)
                fill!(Y.c.ρq_icl, 0.0)
                fill!(Y.c.ρq_rai, 0.0)
                fill!(Y.c.ρq_sno, 0.0)
                fill!(Y.c.ρn_rai, 0.0)
                @. Y.c.ρe_tot = e_int + p.core.ᶜΦ
                k = 5
                function state()
                    ρ = _arr(Y.c.ρ)[k]
                    q_tot_k = _arr(Y.c.ρq_tot)[k] / ρ
                    q_lcl = _arr(Y.c.ρq_lcl)[k] / ρ
                    q_liq = q_lcl + _arr(Y.c.ρq_rai)[k] / ρ
                    e_int_k = _arr(Y.c.ρe_tot)[k] / ρ - _arr(p.core.ᶜΦ)[k]
                    T = TD.air_temperature(tps, e_int_k, q_tot_k, q_liq, 0.0)
                    q_sat_k = TD.q_vap_saturation(tps, T, ρ, TD.Liquid())
                    return (; excess = q_tot_k - q_liq - q_sat_k, T, q_lcl)
                end
                states = [state()]
                for _ in 1:n_steps
                    CA.step_coupled_microphysics_sedimentation!(
                        Y, p, dt; dt_sub_2m = dt,
                    )
                    push!(states, state())
                end
                return states
            end
            for δq in (1e-6, -1e-6),
                dt in (1.0, 5.0, 10.0, 30.0, 60.0, 120.0, 360.0)

                states = relaxation(δq, dt, max(12, Int(cld(120, dt))))
                excess = getproperty.(states, :excess)
                T = getproperty.(states, :T)
                q_lcl = getproperty.(states, :q_lcl)
                # The excess ends at a quasi-steady value of a few percent of
                # `δq`, which the heat that sedimenting cloud liquid carries
                # maintains; `departure` is the normalized distance from it.
                @test abs(excess[end]) <= 0.05 * abs(δq)
                departure = (excess .- excess[end]) ./ (excess[1] - excess[end])
                # Every substep contracts the departure (no limit cycle), and
                # the temperature and the cloud liquid stay within the change
                # that condensing the initial excess gives.
                @test all(
                    abs(departure[i + 1]) <= 0.9 * abs(departure[i]) + 0.01
                    for i in 1:(length(departure) - 1)
                )
                @test maximum(T) - minimum(T) < 0.01
                @test maximum(q_lcl) - minimum(q_lcl) < 1e-5
                # The approach is monotone for every substep: the cell step
                # relaxes the excess with the latent-heat feedback of a cell
                # at fixed density and energy.
                @test minimum(departure) >= -0.01
            end
        end
    end

    @testset "Passive draft tracer mass conservation across EDMFX sweeps" begin
        function _with_passive_draft_tracer(Y)
            FT = Spaces.undertype(axes(Y.c))
            cspace = axes(Y.c)
            z_c = Fields.coordinate_field(cspace).z
            q_init = @. FT(1e-3) * (FT(1) + FT(0.5) * sin(z_c / FT(1500)))
            ρq_init = @. Y.c.ρ * q_init
            sgs1_new = broadcast(
                (s, q) -> merge(s, (; q_gas_A = q)),
                Y.c.sgsʲs.:(1),
                q_init,
            )
            Yc_new = broadcast(
                (c, s1, ρq) -> merge(c, (; sgsʲs = (s1,), ρq_gas_A = ρq)),
                Y.c,
                sgs1_new,
                ρq_init,
            )
            return Fields.FieldVector(; c = Yc_new, f = deepcopy(Y.f))
        end

        cspace, fspace = _make_column_spaces(Float64; z_max = 6000.0, nz = 20)

        # 0M EDMFX
        Y0_base, p0 = _build_synthetic_0m_edmfx_state(cspace, fspace)
        _set_0m_updraft_condensate!(Y0_base, p0, 0.006)
        Y0 = _with_passive_draft_tracer(Y0_base)

        # 1M EDMFX (seed nonzero rain/cloud in updraft so ρa1 changes)
        Y1_base, p1 = _build_synthetic_1m_state(
            cspace,
            fspace;
            with_edmfx = true,
            fixed_w_rai = -5.0,
            fixed_w_sno = -2.0,
        )
        z1 = Fields.coordinate_field(cspace).z
        @. Y1_base.c.sgsʲs.:(1).ρa = 0.15 * Y1_base.c.ρ
        @. Y1_base.c.sgsʲs.:(1).q_rai = ifelse(z1 > 1500.0, 2e-3, 0.0)
        @. Y1_base.c.sgsʲs.:(1).q_tot = 0.006 + Y1_base.c.sgsʲs.:(1).q_rai
        @. Y1_base.c.sgsʲs.:(1).mse = TD.moist_static_energy(
            CAP.thermodynamics_params(p1.params),
            p1.precomputed.ᶜT⁰,
            p1.core.ᶜΦ,
            Y1_base.c.sgsʲs.:(1).q_tot,
            Y1_base.c.sgsʲs.:(1).q_rai,
            0.0,
        )
        @. Y1_base.c.ρq_rai = Y1_base.c.ρ * 1e-3
        @. Y1_base.c.ρq_tot += Y1_base.c.ρq_rai
        Y1 = _with_passive_draft_tracer(Y1_base)

        # 2M EDMFX
        Y2_base, p2 = _build_synthetic_2m_state(cspace, fspace; with_edmfx = true)
        Y2 = _with_passive_draft_tracer(Y2_base)

        for (label, Y_init, p_case, dt, dt_sub_2m) in (
            ("0M", Y0, p0, 120.0, nothing),
            ("1M", Y1, p1, 120.0, nothing),
            ("2M", Y2, p2, 120.0, 30.0),
        )
            @testset "$label" begin
                Y_step = deepcopy(Y_init)
                p_step = deepcopy(p_case)
                ρa_before = _arr(Y_step.c.sgsʲs.:(1).ρa)
                q_before = _arr(Y_step.c.sgsʲs.:(1).q_gas_A)
                ρq_gs_before = _arr(Y_step.c.ρq_gas_A)

                if isnothing(dt_sub_2m)
                    CA.step_coupled_microphysics_sedimentation!(
                        Y_step,
                        p_step,
                        dt,
                    )
                else
                    CA.step_coupled_microphysics_sedimentation!(
                        Y_step,
                        p_step,
                        dt;
                        dt_sub_2m,
                    )
                end

                ρa_after = _arr(Y_step.c.sgsʲs.:(1).ρa)
                q_after = _arr(Y_step.c.sgsʲs.:(1).q_gas_A)
                ρq_gs_after = _arr(Y_step.c.ρq_gas_A)

                @test any(abs.(ρa_after .- ρa_before) .> 1e-12)
                @test ρa_after .* q_after ≈ ρa_before .* q_before rtol = 1e-12
                @test ρq_gs_after == ρq_gs_before
                if isnothing(dt_sub_2m) && _is_cpu_state(Y_init)
                    @test _measure_sweep_allocs(Y_init, p_case, dt) == 0
                end
            end
        end
    end

    @testset "1M env autoconversion velocity (HasEnvAcnvVel) ± GaussianSGS" begin
        FT = Float64
        cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 16)
        z_c = Fields.coordinate_field(cspace).z
        ᶜlg = Fields.local_geometry_field(cspace)
        toml_ea = """
[sgs_env_autoconversion_updraft_velocity_weight]
value = 1.0
type = "float"

[sgs_env_autoconversion_detrained_velocity]
value = 8.0
type = "float"
"""
        for with_sgs in (false, true)
            Y0, p0 = _build_synthetic_1m_state(
                cspace,
                fspace;
                with_edmfx = true,
                with_sgs,
                with_sgs_moments = true,
            )
            Yea, pea = _build_synthetic_1m_state(
                cspace,
                fspace;
                with_edmfx = true,
                with_sgs,
                with_sgs_moments = true,
                extra_toml = toml_ea,
            )
            for (Y, p) in ((Y0, p0), (Yea, pea))
                tps = CAP.thermodynamics_params(p.params)
                @. p.precomputed.ᶜT⁰ = FT(288) - FT(0.005) * z_c
                @. Y.c.ρq_lcl =
                    ifelse(z_c < FT(2800), Y.c.ρ * FT(6e-4), FT(0))
                @. Y.c.ρq_tot = Y.c.ρ * FT(0.008) + Y.c.ρq_lcl
                @. Y.c.sgsʲs.:(1).ρa = FT(0.1) * Y.c.ρ
                @. Y.c.sgsʲs.:(1).q_tot = FT(0.01)
                @. Y.c.sgsʲs.:(1).q_lcl = FT(5e-4)
                @. Y.c.sgsʲs.:(1).mse = TD.moist_static_energy(
                    tps,
                    p.precomputed.ᶜT⁰,
                    p.core.ᶜΦ,
                    FT(0.01),
                    FT(5e-4),
                    FT(0),
                )
                @. p.precomputed.ᶜu⁰ = Geometry.Covariant123Vector(
                    Geometry.UVWVector(FT(0), FT(0), FT(-0.5)),
                    ᶜlg,
                )
                _set_draft_w!(Y, FT(6))
                m_detr = (;
                    sigma_S = FT(1e-4),
                    λ_lagrange = FT(6e-4),
                    λ_eq = FT(-5e-4),
                )
                @. p.precomputed.ᶜsgs_moments = (m_detr,)
                @. Y.c.ρe_tot =
                    Y.c.ρ * (
                        TD.internal_energy(
                            tps,
                            p.precomputed.ᶜT⁰,
                            Y.c.ρq_tot / Y.c.ρ,
                            Y.c.ρq_lcl / Y.c.ρ,
                            FT(0),
                        ) + p.core.ᶜΦ
                    )
            end
            b0 = _column_integrals(Yea, pea)
            CA.step_coupled_microphysics_sedimentation!(Y0, p0, FT(60))
            CA.step_coupled_microphysics_sedimentation!(Yea, pea, FT(60))
            b1 = _column_integrals(Yea, pea)
            _assert_column_conservation(
                b0,
                b1,
                FT(60),
                _arr(pea.precomputed.surface_rain_flux),
                _arr(pea.precomputed.surface_snow_flux),
                _arr(pea.precomputed.col_integrated_precip_energy_tendency),
                16,
            )
            int_rai_0 = Fields.Field(FT, axes(p0.precomputed.surface_rain_flux))
            int_rai_ea = Fields.Field(FT, axes(pea.precomputed.surface_rain_flux))
            Operators.column_integral_definite!(int_rai_0, Y0.c.ρq_rai)
            Operators.column_integral_definite!(int_rai_ea, Yea.c.ρq_rai)
            rain_0 =
                only(_arr(int_rai_0)) -
                FT(60) * only(_arr(p0.precomputed.surface_rain_flux))
            rain_ea =
                only(_arr(int_rai_ea)) -
                FT(60) * only(_arr(pea.precomputed.surface_rain_flux))
            @test rain_ea > rain_0
            if _is_cpu_state(Yea)
                @test _measure_sweep_allocs(Yea, pea, FT(60)) == 0
            end
        end

        # Full Model + QuadratureCloud + GridMeanSGS (`use_sgs_quadrature: false`)
        # integration: `refresh_pre_microphysics_thermo!` refreshes `ᶜsgs_moments`.
        grid_full = CA.ColumnGrid(
            FT;
            context = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded()),
            z_elem = 16,
            z_max = FT(4000),
            z_stretch = false,
        )
        tc_full = CA.PrognosticEDMFX{1, true}(FT(0.05))
        edmfx_full = CA.EDMFXModel(;
            entr_model = CA.InvZEntrainment(),
            detr_model = CA.BuoyancyVelocityDetrainment(),
            scale_blending_method = CA.SmoothMinimumBlending(),
        )
        mktemp() do path, io
            print(io, toml_ea)
            close(io)
            params_ea = CA.ClimaAtmosParameters(
                CA.create_toml_dict(FT; override_file = path),
            )
            model_ea = CA.AtmosModel(
                grid_full;
                params = params_ea,
                turbconv_model = tc_full,
                edmfx_model = edmfx_full,
                microphysics_model = CA.NonEquilibriumMicrophysics1M(),
                cloud_model = CA.QuadratureCloud(),
                sgs_quadrature = CA.SGSQuadrature(
                    FT;
                    distribution = CA.GridMeanSGS(),
                ),
            )
            Y_ea = CA.initial_state(model_ea)
            p_ea = CA.build_cache(
                Y_ea,
                model_ea,
                model_ea.params,
                FT(60),
                Dates.DateTime(2010, 1, 1),
                nothing,
            )
            tps = CAP.thermodynamics_params(p_ea.params)
            zc_f = Fields.coordinate_field(axes(Y_ea.c)).z
            let Y = Y_ea, p = p_ea
                @. Y.c.ρ = FT(1.15) * exp(-zc_f / FT(8000))
                @. Y.c.sgsʲs.:(1).ρa = FT(0.1) * Y.c.ρ
                @. Y.c.sgsʲs.:(1).q_tot = FT(0.012)
                @. Y.c.sgsʲs.:(1).q_lcl = FT(4e-4)
                @. Y.c.ρq_lcl =
                    ifelse(zc_f < FT(2800), Y.c.ρ * FT(6e-4), FT(0))
                @. Y.c.ρq_tot = Y.c.ρ * FT(0.008) + Y.c.ρq_lcl
                T_prof = @. FT(288) - FT(0.005) * zc_f
                @. Y.c.ρe_tot =
                    Y.c.ρ * (
                        TD.internal_energy(
                            tps,
                            T_prof,
                            Y.c.ρq_tot / Y.c.ρ,
                            Y.c.ρq_lcl / Y.c.ρ,
                            FT(0),
                        ) + p.core.ᶜΦ
                    )
                @. Y.c.sgsʲs.:(1).mse =
                    TD.moist_static_energy(
                        tps,
                        T_prof,
                        p.core.ᶜΦ,
                        FT(0.012),
                        FT(4e-4),
                        FT(0),
                    )
                ᶠlg_f = Fields.local_geometry_field(axes(Y.f))
                @. Y.f.u₃ = Geometry.Covariant3Vector(
                    Geometry.WVector(FT(-0.4)),
                    ᶠlg_f,
                )
                @. Y.f.sgsʲs.:(1).u₃ = Geometry.Covariant3Vector(
                    Geometry.WVector(FT(6.0)),
                    ᶠlg_f,
                )
                CA.set_precomputed_quantities!(Y, p, FT(0))
            end
            @. Y_ea.c.ρq_lcl *= FT(1.2)
            @. Y_ea.c.ρq_tot += FT(0.2) * Y_ea.c.ρq_lcl
            λ_before = copy(_arr(p_ea.precomputed.ᶜsgs_moments.λ_lagrange))
            CA.refresh_pre_microphysics_thermo!(Y_ea, p_ea, FT(0))
            @test any(
                _arr(p_ea.precomputed.ᶜsgs_moments.λ_lagrange) .> λ_before,
            )
            CA.step_coupled_microphysics_sedimentation!(Y_ea, p_ea, FT(60))
            @test all(>=(zero(FT)), _arr(Y_ea.c.ρq_rai))
        end
    end

    @testset "1M in-cloud sedimentation cloud-fraction floor" begin
        FT = Float64
        cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 16)
        z_c = Fields.coordinate_field(cspace).z
        toml_ics = """
[sgs_cloud_sedimentation_cf_floor]
value = 0.25
type = "float"
"""
        Y_1, p_1 = _build_synthetic_1m_state(
            cspace,
            fspace;
            w_mode_lcl = CA.StokesTerminalVelocity(),
            w_mode_icl = CA.Chen2022TerminalVelocity(),
            with_cf = true,
        )
        Y_ics, p_ics = _build_synthetic_1m_state(
            cspace,
            fspace;
            w_mode_lcl = CA.StokesTerminalVelocity(),
            w_mode_icl = CA.Chen2022TerminalVelocity(),
            with_cf = true,
            extra_toml = toml_ics,
        )
        for (Y, p) in ((Y_1, p_1), (Y_ics, p_ics))
            tps = CAP.thermodynamics_params(p.params)
            @. p.precomputed.ᶜcloud_fraction = FT(0.25)
            @. Y.c.ρq_lcl =
                ifelse(z_c > FT(1500), Y.c.ρ * FT(8e-4), FT(0))
            @. Y.c.ρq_icl =
                ifelse(z_c > FT(2500), Y.c.ρ * FT(4e-4), FT(0))
            @. Y.c.ρq_tot = Y.c.ρ * FT(0.004) + Y.c.ρq_lcl + Y.c.ρq_icl
            T_prof = @. FT(265) - FT(0.005) * (z_c - FT(2000))
            @. Y.c.ρe_tot =
                Y.c.ρ * (
                    TD.internal_energy(
                        tps,
                        T_prof,
                        Y.c.ρq_tot / Y.c.ρ,
                        Y.c.ρq_lcl / Y.c.ρ,
                        Y.c.ρq_icl / Y.c.ρ,
                    ) + p.core.ᶜΦ
                )
        end
        b0 = _column_integrals(Y_ics, p_ics)
        CA.step_coupled_microphysics_sedimentation!(Y_1, p_1, FT(60))
        CA.step_coupled_microphysics_sedimentation!(Y_ics, p_ics, FT(60))
        b1 = _column_integrals(Y_ics, p_ics)
        _assert_column_conservation(
            b0,
            b1,
            FT(60),
            _arr(p_ics.precomputed.surface_rain_flux),
            _arr(p_ics.precomputed.surface_snow_flux),
            _arr(p_ics.precomputed.col_integrated_precip_energy_tendency),
            16,
        )
        @test maximum(abs, _arr(p_ics.precomputed.ᶜwᵢ)) >
              maximum(abs, _arr(p_1.precomputed.ᶜwᵢ))
        if _is_cpu_state(Y_ics)
            @test _measure_sweep_allocs(Y_ics, p_ics, FT(60)) == 0
        end
    end

    @testset "Grid-mean 1M CPU mixed-column compaction equivalence (VIJHWithF)" begin
        FT = Float64
        ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        box_grid = CA.BoxGrid(
            FT;
            context = ctx,
            x_elem = 2,
            x_max = FT(6000),
            y_elem = 2,
            y_max = FT(6000),
            z_elem = 16,
            z_max = FT(6000),
            nh_poly = 2,
            z_stretch = false,
        )
        spaces = CA.get_spaces(box_grid)
        cspace, fspace = spaces.center_space, spaces.face_space
        @test Fields.field_values(Fields.Field(FT, cspace)) isa
              CA.DataLayouts.VIJHWithF

        zc = Fields.coordinate_field(cspace).z
        xc = Fields.coordinate_field(cspace).x
        yc = Fields.coordinate_field(cspace).y
        regime = @. mod(
            floor(Int, FT(6) * xc / FT(6000)) +
            floor(Int, FT(3) * yc / FT(6000)),
            6,
        )

        for with_sgs in (false, true)
            Y_plain, p_plain_base =
                _build_synthetic_1m_state(cspace, fspace; with_sgs)
            tps = CAP.thermodynamics_params(p_plain_base.params)
            # Regimes across the 36 columns:
            # 0: clear subsaturated (inert)
            # 1: warm cloud
            # 2: cold cloud
            # 3: warm precip only
            # 4: cold precip only
            # 5: negative cloud condensate + rain
            @. Y_plain.c.ρq_lcl = ifelse(
                regime == 1,
                Y_plain.c.ρ * FT(6e-4) * exp(-((zc - FT(1500)) / FT(500))^2),
                ifelse(regime == 5, -Y_plain.c.ρ * FT(1e-6), FT(0)),
            )
            @. Y_plain.c.ρq_icl = ifelse(
                regime == 2,
                Y_plain.c.ρ * FT(3e-4) * exp(-((zc - FT(3500)) / FT(600))^2),
                FT(0),
            )
            @. Y_plain.c.ρq_rai = ifelse(
                (regime == 3) | (regime == 5),
                Y_plain.c.ρ * FT(1.2e-3) * exp(-((zc - FT(2000)) / FT(700))^2),
                FT(0),
            )
            @. Y_plain.c.ρq_sno = ifelse(
                regime == 4,
                Y_plain.c.ρ * FT(5e-4) * exp(-((zc - FT(3500)) / FT(700))^2),
                FT(0),
            )
            T_prof = @. ifelse(
                (regime == 2) | (regime == 4),
                FT(260) - FT(0.005) * zc,
                FT(290) - FT(0.002) * zc,
            )
            qv_prof = @. ifelse(
                regime == 0,
                FT(1e-5),
                ifelse((regime == 2) | (regime == 4), FT(5e-5), FT(8e-3)),
            )
            @. Y_plain.c.ρq_tot =
                Y_plain.c.ρ * qv_prof +
                max(zero(FT), Y_plain.c.ρq_lcl) +
                max(zero(FT), Y_plain.c.ρq_icl) +
                max(zero(FT), Y_plain.c.ρq_rai) +
                max(zero(FT), Y_plain.c.ρq_sno)
            @. Y_plain.c.ρe_tot =
                Y_plain.c.ρ * (
                    TD.internal_energy(
                        tps,
                        T_prof,
                        Y_plain.c.ρq_tot / Y_plain.c.ρ,
                        max(zero(FT), Y_plain.c.ρq_lcl + Y_plain.c.ρq_rai) /
                        Y_plain.c.ρ,
                        max(zero(FT), Y_plain.c.ρq_icl + Y_plain.c.ρq_sno) /
                        Y_plain.c.ρ,
                    ) + p_plain_base.core.ᶜΦ
                )
            if with_sgs
                m_clear = (;
                    sigma_S = FT(1e-4),
                    λ_lagrange = zero(FT),
                    λ_eq = FT(-Inf),
                )
                m_active = (;
                    sigma_S = FT(3e-4),
                    λ_lagrange = zero(FT),
                    λ_eq = FT(-5e-4),
                )
                @. p_plain_base.precomputed.ᶜT′T′ =
                    ifelse(regime == 0, FT(1e-6), FT(0.04))
                @. p_plain_base.precomputed.ᶜq′q′ =
                    ifelse(regime == 0, FT(1e-12), FT(1e-7))
                @. p_plain_base.precomputed.ᶜsgs_moments =
                    ifelse(regime == 0, (m_clear,), (m_active,))
            end

            _with_compact(p_base, ws_) = (;
                deepcopy(p_base)...,
                scratch = (; p_base.scratch..., coupled_1m_compact = ws_),
            )
            Y_comp = deepcopy(Y_plain)
            p_plain = _with_compact(p_plain_base, nothing)
            ws = CA._build_coupled_1m_compact_workspace(
                Fields.field_values(Y_comp.c.ρ),
            )
            p_comp = _with_compact(p_plain_base, ws)

            CA.step_coupled_microphysics_sedimentation!(Y_plain, p_plain, FT(120))
            CA.step_coupled_microphysics_sedimentation!(Y_comp, p_comp, FT(120))

            flags_arr = Array(ws.flags)
            @test any(==(Int32(0)), flags_arr)
            @test any(==(Int32(1)), flags_arr)
            @test ws.mask.N[1] == count(==(Int32(1)), flags_arr)

            for fname in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                @test _arr(getproperty(Y_comp.c, fname)) ≈
                      _arr(getproperty(Y_plain.c, fname)) rtol = 1e-14 atol = 1e-15
            end
            for vname in (:ᶜwₗ, :ᶜwᵢ, :ᶜwᵣ, :ᶜwₛ)
                @test _arr(getproperty(p_comp.precomputed, vname)) ≈
                      _arr(getproperty(p_plain.precomputed, vname)) rtol = 1e-14 atol =
                    1e-15
            end
            @test _arr(p_comp.precomputed.surface_rain_flux) ≈
                  _arr(p_plain.precomputed.surface_rain_flux) rtol = 1e-14 atol = 1e-15
            @test _arr(p_comp.precomputed.surface_snow_flux) ≈
                  _arr(p_plain.precomputed.surface_snow_flux) rtol = 1e-14 atol = 1e-15
            @test _arr(p_comp.precomputed.col_integrated_precip_energy_tendency) ≈
                  _arr(p_plain.precomputed.col_integrated_precip_energy_tendency) rtol =
                1e-14 atol = 1e-15
            if with_sgs
                @test _arr(p_comp.precomputed.ᶜprecip_frac) ≈
                      _arr(p_plain.precomputed.ᶜprecip_frac) rtol = 1e-14 atol = 1e-15
            end

            Y_comp_alloc = deepcopy(Y_comp)
            @test _measure_sweep_allocs(Y_comp_alloc, p_comp, FT(120)) == 0

            # Dense grid-mean regime (100% active >= 7/8 Ncols): adaptive bypass
            # skips scatter/mask while matching the uncompacted sweep.
            Y_gm_dp = deepcopy(Y_comp)
            @. Y_gm_dp.c.ρq_rai = max(Y_gm_dp.c.ρq_rai, FT(2e-4) * Y_gm_dp.c.ρ)
            @. Y_gm_dp.c.ρq_tot = max(
                Y_gm_dp.c.ρq_tot,
                Y_gm_dp.c.ρq_lcl + Y_gm_dp.c.ρq_icl +
                Y_gm_dp.c.ρq_rai + Y_gm_dp.c.ρq_sno,
            )
            Y_gm_dc = deepcopy(Y_gm_dp)
            p_gm_dp = _with_compact(p_plain_base, nothing)
            p_gm_dc = _with_compact(p_plain_base, ws)
            ws.mask.N[1] = -99
            CA.step_coupled_microphysics_sedimentation!(Y_gm_dp, p_gm_dp, FT(120))
            CA.step_coupled_microphysics_sedimentation!(Y_gm_dc, p_gm_dc, FT(120))
            @test Int(ws.n_act_host[1]) == ws.Ncols
            @test ws.mask.N[1] == -99
            @test _arr(Y_gm_dc.c.ρq_tot) ≈ _arr(Y_gm_dp.c.ρq_tot) rtol = 1e-14 atol = 1e-15
            @test _arr(p_gm_dc.precomputed.surface_rain_flux) ≈
                  _arr(p_gm_dp.precomputed.surface_rain_flux) rtol = 1e-14 atol = 1e-15
            Y_gm_da = deepcopy(Y_gm_dc)
            @test _measure_sweep_allocs(Y_gm_da, p_gm_dc, FT(120)) == 0
        end
    end

    @testset "EDMFX 1M CPU mixed-column compaction equivalence (VIJHWithF)" begin
        ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        for FT in (Float32, Float64)
            nz = 36
            box_grid = CA.BoxGrid(
                FT;
                context = ctx,
                x_elem = 2,
                x_max = FT(6000),
                y_elem = 2,
                y_max = FT(6000),
                z_elem = nz,
                z_max = FT(12000),
                nh_poly = 2,
                z_stretch = false,
            )
            spaces = CA.get_spaces(box_grid)
            cspace, fspace = spaces.center_space, spaces.face_space
            @test Fields.field_values(Fields.Field(FT, cspace)) isa
                  CA.DataLayouts.VIJHWithF
            zc = Fields.coordinate_field(cspace).z

            for with_sgs in (false, true)
                Y_plain, p_plain_base = _build_synthetic_1m_state(
                    cspace,
                    fspace;
                    w_mode_lcl = CA.StokesTerminalVelocity(),
                    w_mode_icl = CA.Chen2022TerminalVelocity(),
                    w_mode_rai = CA.Chen2022TerminalVelocity(),
                    w_mode_sno = CA.Chen2022TerminalVelocity(),
                    with_edmfx = true,
                    with_sgs,
                )
                tps = CAP.thermodynamics_params(p_plain_base.params)
                mp = CAP.microphysics_1m_params(p_plain_base.params)
                vc = CA.VelocityConfig1M(
                    p_plain_base.atmos.water,
                    p_plain_base.params,
                    mp,
                )
                @test CA._has_zero_empty_fall_speeds(vc)

                # Assign seven deterministic regimes across the 36 columns in
                # the same `col_idx` ordering as `_Coupled1MEDMFXPrescan`:
                # 0: clear column (`λ_eq = -Inf`, `k_top == 0`, inert)
                # 1: shallow/warm cloud + updraft (`k <= 11`)
                # 2: deep/cold cloud + updraft (`k <= 27`)
                # 3: shallow cloud (`k <= 11`) with dry subsaturated updraft
                #    extending above `k_top` (`12 <= k <= 30`, `a1_above != 0`
                #    in the uncompacted sweep)
                # 4: rain-only lower (`k <= 11`), sub-cutoff finite `λ_eq` at
                #    `k == 12` (when `with_sgs`), and finite-`λ_eq` tail-cutoff
                #    cells above (`k >= 13`)
                # 5: snow-only mid/upper (`k <= 25`) with finite-`λ_eq`
                #    tail-cutoff cells above (`k >= 26`)
                # 6: all-levels finite-`λ_eq` tail-cutoff clear column
                #    (`k_top == 0`, inert)
                col_regime = similar(Y_plain.c.ρ)
                col_level = similar(Y_plain.c.ρ)
                regime_arr = parent(col_regime)
                level_arr = parent(col_level)
                Nv, Ni, Nj, _, Nh = size(regime_arr)
                @test Nv == nz
                Ncols = Ni * Nj * Nh
                col_regimes = Vector{Int}(undef, Ncols)
                for h in 1:Nh, j in 1:Nj, i in 1:Ni
                    col_idx = i + Ni * ((j - 1) + Nj * (h - 1))
                    r = mod(col_idx - 1, 7)
                    col_regimes[col_idx] = r
                    regime_arr[:, i, j, 1, h] .= FT(r)
                    for k in 1:Nv
                        level_arr[k, i, j, 1, h] = FT(k)
                    end
                end

                ρ = Y_plain.c.ρ
                sgs1 = Y_plain.c.sgsʲs.:(1)
                T_prof = @. ifelse(
                    col_regime == 2,
                    FT(266) - FT(0.0025) * zc,
                    ifelse(
                        col_regime == 5,
                        FT(268) - FT(0.0025) * zc,
                        ifelse(
                            (col_regime == 1) | (col_regime == 3),
                            FT(292) - FT(0.004) * zc,
                            FT(290) - FT(0.003) * zc,
                        ),
                    ),
                )

                # Updraft mass fraction `ρa` (varying with height inside active
                # layers to exercise lateral shaft transfer, and nonzero above
                # `k_top` in regime 3).
                @. sgs1.ρa = ifelse(
                    (col_regime == 1) & (col_level <= 11),
                    ρ * (FT(0.08) + FT(0.06) * (FT(12) - col_level) / FT(11)),
                    ifelse(
                        (col_regime == 2) & (col_level <= 27),
                        ρ * (FT(0.07) + FT(0.05) * (FT(28) - col_level) / FT(27)),
                        ifelse(
                            (col_regime == 3) & (col_level <= 11),
                            ρ * (FT(0.10) + FT(0.04) * (FT(12) - col_level) / FT(11)),
                            ifelse(
                                (col_regime == 3) & (col_level <= 30),
                                ρ * FT(0.08),
                                zero(FT),
                            ),
                        ),
                    ),
                )
                @. sgs1.q_lcl = ifelse(
                    ((col_regime == 1) | (col_regime == 3)) & (col_level <= 11),
                    FT(8e-4),
                    ifelse(
                        (col_regime == 2) & (col_level <= 6),
                        FT(2e-4),
                        zero(FT),
                    ),
                )
                @. sgs1.q_icl = ifelse(
                    (col_regime == 2) & (col_level <= 27),
                    FT(4e-4),
                    zero(FT),
                )
                @. sgs1.q_rai = ifelse(
                    ((col_regime == 1) | (col_regime == 3)) & (col_level <= 11),
                    FT(4e-4),
                    zero(FT),
                )
                @. sgs1.q_sno = ifelse(
                    (col_regime == 2) & (col_level <= 27),
                    FT(3e-4),
                    zero(FT),
                )
                qv1 = @. ifelse(
                    ((col_regime == 1) | (col_regime == 3)) & (col_level <= 11),
                    FT(1.0e-2),
                    ifelse(
                        (col_regime == 2) & (col_level <= 27),
                        FT(1.2e-3),
                        ifelse(
                            (col_regime == 3) & (col_level <= 30),
                            FT(1e-6),
                            zero(FT),
                        ),
                    ),
                )
                @. sgs1.q_tot =
                    qv1 + sgs1.q_lcl + sgs1.q_icl + sgs1.q_rai + sgs1.q_sno

                # Environment condensate and vapor pools, combined with the
                # updraft into realizable grid-mean densities.
                ql0 = @. ifelse(
                    ((col_regime == 1) | (col_regime == 3)) & (col_level <= 11),
                    FT(5e-4),
                    ifelse(
                        (col_regime == 2) & (col_level <= 6),
                        FT(1e-4),
                        zero(FT),
                    ),
                )
                qi0 = @. ifelse(
                    (col_regime == 2) & (col_level <= 27),
                    FT(3e-4),
                    zero(FT),
                )
                qr0 = @. ifelse(
                    ((col_regime == 1) | (col_regime == 3) | (col_regime == 4)) &
                    (col_level <= 11),
                    FT(6e-4),
                    zero(FT),
                )
                qs0 = @. ifelse(
                    ((col_regime == 2) & (col_level <= 27)) |
                    ((col_regime == 5) & (col_level <= 25)),
                    FT(3.5e-4),
                    zero(FT),
                )
                qv0 = @. ifelse(
                    ((col_regime == 1) | (col_regime == 3)) & (col_level <= 11),
                    FT(8e-3),
                    ifelse(
                        (col_regime == 4) & (col_level <= 11),
                        FT(6e-3),
                        ifelse(
                            ((col_regime == 2) & (col_level <= 27)) |
                            ((col_regime == 5) & (col_level <= 25)),
                            FT(8e-4),
                            FT(1e-6),
                        ),
                    ),
                )
                qt0 = @. qv0 + ql0 + qi0 + qr0 + qs0
                ρa0 = @. ρ - sgs1.ρa
                @. Y_plain.c.ρq_lcl = sgs1.ρa * sgs1.q_lcl + ρa0 * ql0
                @. Y_plain.c.ρq_icl = sgs1.ρa * sgs1.q_icl + ρa0 * qi0
                @. Y_plain.c.ρq_rai = sgs1.ρa * sgs1.q_rai + ρa0 * qr0
                @. Y_plain.c.ρq_sno = sgs1.ρa * sgs1.q_sno + ρa0 * qs0
                @. Y_plain.c.ρq_tot = sgs1.ρa * sgs1.q_tot + ρa0 * qt0

                w_up = FT(1.5)
                _set_draft_w!(Y_plain, w_up)
                @. p_plain_base.precomputed.ᶜT⁰ = T_prof
                @. p_plain_base.precomputed.ᶜTʲs.:(1) = T_prof
                @. p_plain_base.precomputed.ᶜp = TD.air_pressure(
                    tps,
                    T_prof,
                    ρ,
                    Y_plain.c.ρq_tot / ρ,
                    (Y_plain.c.ρq_lcl + Y_plain.c.ρq_rai) / ρ,
                    (Y_plain.c.ρq_icl + Y_plain.c.ρq_sno) / ρ,
                )
                @. p_plain_base.precomputed.ᶜρʲs.:(1) = TD.air_density(
                    tps,
                    T_prof,
                    p_plain_base.precomputed.ᶜp,
                    sgs1.q_tot,
                    sgs1.q_lcl + sgs1.q_rai,
                    sgs1.q_icl + sgs1.q_sno,
                )
                @. sgs1.mse = TD.moist_static_energy(
                    tps,
                    T_prof,
                    p_plain_base.core.ᶜΦ,
                    sgs1.q_tot,
                    sgs1.q_lcl + sgs1.q_rai,
                    sgs1.q_icl + sgs1.q_sno,
                )
                @. Y_plain.c.ρe_tot =
                    sgs1.ρa * (
                        TD.internal_energy(
                            tps,
                            T_prof,
                            sgs1.q_tot,
                            sgs1.q_lcl + sgs1.q_rai,
                            sgs1.q_icl + sgs1.q_sno,
                        ) +
                        w_up^2 / FT(2) +
                        p_plain_base.core.ᶜΦ
                    ) +
                    ρa0 * (
                        TD.internal_energy(
                            tps,
                            T_prof,
                            qt0,
                            ql0 + qr0,
                            qi0 + qs0,
                        ) + p_plain_base.core.ᶜΦ
                    )

                if with_sgs
                    z_cut = CA._normal_tail_cutoff(FT)
                    σ_tail = ldexp(one(FT), -12)
                    m_clear = (;
                        sigma_S = σ_tail,
                        λ_lagrange = zero(FT),
                        λ_eq = FT(-Inf),
                    )
                    m_active = (;
                        sigma_S = FT(3e-4),
                        λ_lagrange = zero(FT),
                        λ_eq = FT(-5e-4),
                    )
                    m_subcut = (;
                        sigma_S = σ_tail,
                        λ_lagrange = zero(FT),
                        λ_eq = -FT(1.5) * σ_tail,
                    )
                    m_tail_at = (;
                        sigma_S = σ_tail,
                        λ_lagrange = zero(FT),
                        λ_eq = -z_cut * σ_tail,
                    )
                    m_tail_above = (;
                        sigma_S = σ_tail,
                        λ_lagrange = zero(FT),
                        λ_eq = -(z_cut + FT(2)) * σ_tail,
                    )
                    is_active_cell = @. ((col_regime == 1) & (col_level <= 11)) |
                       ((col_regime == 2) & (col_level <= 27)) |
                       ((col_regime == 3) & (col_level <= 11)) |
                       ((col_regime == 4) & (col_level <= 11)) |
                       ((col_regime == 5) & (col_level <= 25))
                    @. p_plain_base.precomputed.ᶜT′T′ =
                        ifelse(is_active_cell, FT(0.04), FT(1e-6))
                    @. p_plain_base.precomputed.ᶜq′q′ =
                        ifelse(is_active_cell, FT(1e-7), FT(1e-12))
                    @. p_plain_base.precomputed.ᶜsgs_moments = ifelse(
                        is_active_cell,
                        (m_active,),
                        ifelse(
                            (col_regime == 4) & (col_level == 12),
                            (m_subcut,),
                            ifelse(
                                (col_regime == 4) | (col_regime == 6),
                                (m_tail_at,),
                                ifelse(
                                    col_regime == 5,
                                    (m_tail_above,),
                                    (m_clear,),
                                ),
                            ),
                        ),
                    )
                end

                # Pre-fill fall speeds, `ᶜprecip_frac`, and surface fluxes with
                # nonzero sentinels so skipped columns and levels above `k_top`
                # also verify `_launch_coupled_1m_edmfx_sweep!` pre-zeroing.
                sentinel = FT(9.5)
                for f in (
                    p_plain_base.precomputed.ᶜwₗ,
                    p_plain_base.precomputed.ᶜwᵢ,
                    p_plain_base.precomputed.ᶜwᵣ,
                    p_plain_base.precomputed.ᶜwₛ,
                    p_plain_base.precomputed.ᶜwₗʲs.:(1),
                    p_plain_base.precomputed.ᶜwᵢʲs.:(1),
                    p_plain_base.precomputed.ᶜwᵣʲs.:(1),
                    p_plain_base.precomputed.ᶜwₛʲs.:(1),
                    p_plain_base.precomputed.surface_rain_flux,
                    p_plain_base.precomputed.surface_snow_flux,
                    p_plain_base.precomputed.col_integrated_precip_energy_tendency,
                )
                    fill!(parent(f), sentinel)
                end
                if with_sgs
                    fill!(parent(p_plain_base.precomputed.ᶜprecip_frac), sentinel)
                end

                _with_compact(p_base, ws_) = (;
                    deepcopy(p_base)...,
                    scratch = (; p_base.scratch..., coupled_1m_compact = ws_),
                )
                ρa_init_arr = copy(Array(parent(Y_plain.c.sgsʲs.:(1).ρa)))
                Y_comp = deepcopy(Y_plain)
                p_plain = _with_compact(p_plain_base, nothing)
                ws = CA._build_coupled_1m_compact_workspace(
                    Fields.field_values(Y_comp.c.ρ),
                )
                fill!(ws.k_top, Int32(-1))
                fill!(ws.flags, Int32(-1))
                ws.mask.N[1] = -1
                p_comp = _with_compact(p_plain_base, ws)

                dt = FT(120)
                CA.step_coupled_microphysics_sedimentation!(Y_plain, p_plain, dt)
                CA.step_coupled_microphysics_sedimentation!(Y_comp, p_comp, dt)

                # Verify prescan `k_top`, active `flags`, and compacted mask count.
                k_top_arr = Array(ws.k_top)
                flags_arr = Array(ws.flags)
                @test ws.mask.N[1] == count(==(Int32(1)), flags_arr)
                @test 0 < ws.mask.N[1] < (7 * Ncols) ÷ 8
                for h in 1:Nh, j in 1:Nj, i in 1:Ni
                    col_idx = i + Ni * ((j - 1) + Nj * (h - 1))
                    r = col_regimes[col_idx]
                    kt = k_top_arr[col_idx]
                    fl = flags_arr[col_idx]
                    if r == 0 || r == 6
                        @test kt == Int32(0)
                        @test fl == Int32(0)
                    elseif r == 1
                        @test kt == Int32(11)
                        @test fl == Int32(1)
                    elseif r == 2
                        @test kt == Int32(27)
                        @test fl == Int32(1)
                    elseif r == 3
                        @test kt == Int32(11)
                        @test fl == Int32(1)
                        # Confirm the dry updraft sits strictly above `k_top`.
                        @test ρa_init_arr[kt + 1, i, j, 1, h] > zero(FT)
                    elseif r == 4
                        @test kt == Int32(with_sgs ? 12 : 11)
                        @test fl == Int32(1)
                    elseif r == 5
                        @test kt == Int32(25)
                        @test fl == Int32(1)
                    end
                end

                # Bitwise equality across all prognostic fields, updraft fields,
                # fall speeds, subdomain thermodynamic caches, `ᶜprecip_frac`,
                # and surface fluxes.
                for fname in
                    (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                    @test _arr(getproperty(Y_comp.c, fname)) ==
                          _arr(getproperty(Y_plain.c, fname))
                end
                for sname in (:ρa, :mse, :q_tot, :q_lcl, :q_icl, :q_rai, :q_sno)
                    @test _arr(getproperty(Y_comp.c.sgsʲs.:(1), sname)) ==
                          _arr(getproperty(Y_plain.c.sgsʲs.:(1), sname))
                end
                for vname in (:ᶜwₗ, :ᶜwᵢ, :ᶜwᵣ, :ᶜwₛ)
                    @test _arr(getproperty(p_comp.precomputed, vname)) ==
                          _arr(getproperty(p_plain.precomputed, vname))
                end
                for vname in (:ᶜwₗʲs, :ᶜwᵢʲs, :ᶜwᵣʲs, :ᶜwₛʲs)
                    @test _arr(getproperty(p_comp.precomputed, vname).:(1)) ==
                          _arr(getproperty(p_plain.precomputed, vname).:(1))
                end
                @test _arr(p_comp.precomputed.ᶜT⁰) ==
                      _arr(p_plain.precomputed.ᶜT⁰)
                @test _arr(p_comp.precomputed.ᶜTʲs.:(1)) ==
                      _arr(p_plain.precomputed.ᶜTʲs.:(1))
                @test _arr(p_comp.precomputed.ᶜρʲs.:(1)) ==
                      _arr(p_plain.precomputed.ᶜρʲs.:(1))
                if with_sgs
                    @test _arr(p_comp.precomputed.ᶜprecip_frac) ==
                          _arr(p_plain.precomputed.ᶜprecip_frac)
                end
                @test _arr(p_comp.precomputed.surface_rain_flux) ==
                      _arr(p_plain.precomputed.surface_rain_flux)
                @test _arr(p_comp.precomputed.surface_snow_flux) ==
                      _arr(p_plain.precomputed.surface_snow_flux)
                @test _arr(
                    p_comp.precomputed.col_integrated_precip_energy_tendency,
                ) == _arr(
                    p_plain.precomputed.col_integrated_precip_energy_tendency,
                )

                # Confirm nontrivial precipitation reached the surface and clear
                # columns retained pre-zeroed outputs (not the sentinel).
                @test any(<(zero(FT)), _arr(p_comp.precomputed.surface_rain_flux))
                @test any(<(zero(FT)), _arr(p_comp.precomputed.surface_snow_flux))
                @test all(
                    !=(sentinel),
                    _arr(p_comp.precomputed.surface_rain_flux),
                )

                # Zero CPU allocations on the sparse compacted path.
                Y_alloc_sp = deepcopy(Y_comp)
                @test _measure_sweep_allocs(Y_alloc_sp, p_comp, dt) == 0

                # Dense regime (100% active >= 7/8 Ncols): adaptive bypass skips
                # scatter/mask and still matches the uncompacted sweep bitwise
                # with zero CPU allocations.
                Y_dense_p = deepcopy(Y_comp)
                @. Y_dense_p.c.ρq_rai = ifelse(
                    col_level <= 5,
                    max(Y_dense_p.c.ρq_rai, FT(2e-4) * Y_dense_p.c.ρ),
                    Y_dense_p.c.ρq_rai,
                )
                @. Y_dense_p.c.ρq_tot = max(
                    Y_dense_p.c.ρq_tot,
                    Y_dense_p.c.ρq_lcl + Y_dense_p.c.ρq_icl +
                    Y_dense_p.c.ρq_rai + Y_dense_p.c.ρq_sno,
                )
                Y_dense_c = deepcopy(Y_dense_p)
                p_dense_p = _with_compact(p_plain_base, nothing)
                p_dense_c = _with_compact(p_plain_base, ws)
                ws.mask.N[1] = -99
                CA.step_coupled_microphysics_sedimentation!(
                    Y_dense_p, p_dense_p, dt,
                )
                CA.step_coupled_microphysics_sedimentation!(
                    Y_dense_c, p_dense_c, dt,
                )
                @test Int(ws.n_act_host[1]) == Ncols
                @test ws.mask.N[1] == -99 # scatter skipped on dense bypass
                @test _arr(Y_dense_c.c.ρq_tot) == _arr(Y_dense_p.c.ρq_tot)
                @test _arr(Y_dense_c.c.ρq_rai) == _arr(Y_dense_p.c.ρq_rai)
                @test _arr(p_dense_c.precomputed.surface_rain_flux) ==
                      _arr(p_dense_p.precomputed.surface_rain_flux)
                Y_alloc_dn = deepcopy(Y_dense_c)
                @test _measure_sweep_allocs(Y_alloc_dn, p_dense_c, dt) == 0

                # Negative stored updraft condensate must be projected to 0 and
                # committed even when `skip_coupled_updraft_sources = true`
                # (must not trip the updraft dry fast path).
                Y_neg = deepcopy(Y_dense_p)
                @. Y_neg.c.sgsʲs.:(1).q_lcl = ifelse(
                    Y_neg.c.sgsʲs.:(1).ρa > zero(FT),
                    FT(-1e-6),
                    zero(FT),
                )
                p_neg = _with_compact(p_plain_base, nothing)
                CA.step_coupled_microphysics_sedimentation!(
                    Y_neg, p_neg, dt; skip_coupled_updraft_sources = true,
                )
                @test minimum(_arr(Y_neg.c.sgsʲs.:(1).q_lcl)) >= zero(FT)
            end
        end
    end

    @testset "1M SGS cell step vapor positivity and water conservation" begin
        for FT in (Float32, Float64)
            params = CA.ClimaAtmosParameters(FT)
            tps = CAP.thermodynamics_params(params)
            mp = CAP.microphysics_1m_params(params)
            sgs_quad = CA.SGSQuadrature(
                FT;
                quadrature_order = 2,
                distribution = CA.GaussianSGS(),
            )
            sgs_opts = CA.sgs_microphysics_options(params)
            rng = Random.MersenneTwister(42)
            n_trimmed = 0

            # Targeted stress cases: tiny cell vapor with wide subgrid excess,
            # strong autoconversion, and fast sedimentation outflow.
            stress_cases = (
                (;
                    constraint = MS.FixedDensityEnergy(),
                    ρ = FT(1.0),
                    T0 = FT(288),
                    q_v0 = FT(1e-6),
                    q0 = SA.SVector{4, FT}(0, 0, 0, 0),
                    S_in = SA.SVector{4, FT}(0, 0, 0, 0),
                    D_sed = SA.SVector{4, FT}(0.05, 0.05, 0.2, 0.2),
                    T′T′ = FT(2.0),
                    q′q′ = FT(2.5e-5),
                    corr_Tq = FT(-0.5),
                    sgs_moments = (;
                        sigma_S = FT(5e-3),
                        λ_lagrange = zero(FT),
                        λ_eq = FT(3e-3),
                    ),
                    α_sgs = one(FT),
                    precip_frac = FT(0.25),
                    dt = FT(600),
                ),
                (;
                    constraint = MS.FixedPressureEnthalpy(),
                    ρ = FT(0.7),
                    T0 = FT(260),
                    q_v0 = FT(1e-5),
                    q0 = SA.SVector{4, FT}(1e-4, 5e-5, 0, 0),
                    S_in = SA.SVector{4, FT}(0, 0, 1e-6, 1e-6),
                    D_sed = SA.SVector{4, FT}(0.02, 0.02, 0.15, 0.1),
                    T′T′ = FT(4.0),
                    q′q′ = FT(1e-5),
                    corr_Tq = FT(-0.6),
                    sgs_moments = (;
                        sigma_S = FT(4e-3),
                        λ_lagrange = FT(1e-4),
                        λ_eq = FT(2e-3),
                    ),
                    α_sgs = FT(0.8),
                    precip_frac = FT(0.3),
                    dt = FT(300),
                ),
            )

            for c in stress_cases
                q_tot0 = c.q_v0 + sum(c.q0)
                res = CA._sgs_cell_step_1m(
                    c.constraint,
                    sgs_quad,
                    sgs_opts,
                    mp,
                    tps,
                    c.ρ,
                    c.T0,
                    zero(FT),
                    q_tot0,
                    c.q0,
                    c.S_in,
                    c.D_sed,
                    c.T′T′,
                    c.q′q′,
                    c.corr_Tq,
                    c.sgs_moments,
                    c.α_sgs,
                    c.precip_frac,
                    c.dt,
                )
                @test all(isfinite, res.q_new) && all(isfinite, res.q_out)
                @test all(>=(zero(FT)), res.q_new) &&
                      all(>=(zero(FT)), res.q_out)
                inflow = c.S_in .* c.dt
                scale = max(q_tot0 + sum(inflow), floatmin(FT))
                tol = 32 * eps(FT) * scale
                Δq_mp = res.q_new - c.q0 - inflow + res.q_out
                q_vap_new = c.q_v0 - sum(Δq_mp)
                @test q_vap_new >= -tol
                @test isapprox(
                    q_vap_new + sum(res.q_new) + sum(res.q_out),
                    q_tot0 + sum(inflow);
                    atol = tol,
                )
                n_trimmed += q_vap_new <= tol
            end

            # Random nonnegative property loop driving SGS condensation,
            # autoconversion, and sedimentation across both constraints.
            for constraint in (MS.FixedDensityEnergy(), MS.FixedPressureEnthalpy()),
                i in 1:120

                ρ = FT(0.3 + rand(rng))
                T0 = FT(230 + 70 * rand(rng))
                q0 = SA.SVector{4, FT}(
                    ntuple(
                        _ ->
                            rand(rng) < 0.35 ? zero(FT) :
                            FT(10.0^(-6 + 3.5 * rand(rng))),
                        4,
                    ),
                )
                q_sat = TD.q_vap_saturation(tps, T0, ρ)
                q_v0 =
                    mod(i, 3) == 0 ? FT(10.0^(-7 + 3 * rand(rng))) :
                    FT(0.2 + 1.3 * rand(rng)) * q_sat
                q_tot0 = q_v0 + sum(q0)
                S_in = SA.SVector{4, FT}(
                    ntuple(
                        _ ->
                            rand(rng) < 0.5 ? zero(FT) :
                            FT(10.0^(-8 + 3.5 * rand(rng))),
                        4,
                    ),
                )
                D_sed = SA.SVector{4, FT}(
                    ntuple(
                        _ ->
                            rand(rng) < 0.3 ? zero(FT) :
                            FT(10.0^(-4 + 3.3 * rand(rng))),
                        4,
                    ),
                )
                σ_S = FT(10.0^(-5 + 2.7 * rand(rng)))
                T′T′ = FT(4 * rand(rng))
                q′q′ = FT(10.0^(-9 + 4 * rand(rng)))
                corr_Tq = FT(-0.8 + 1.6 * rand(rng))
                sgs_moments = (;
                    sigma_S = σ_S,
                    λ_lagrange = FT(rand(rng) < 0.5 ? 0 : 2e-3 * rand(rng)),
                    λ_eq = FT(rand(rng) < 0.3 ? -1e-3 * rand(rng) : 3e-3 * rand(rng)),
                )
                α_sgs = FT(0.2 + 0.8 * rand(rng))
                precip_frac = FT(0.1 + 0.9 * rand(rng))
                dt = FT(10.0^(1 + 1.8 * rand(rng)))

                res = CA._sgs_cell_step_1m(
                    constraint,
                    sgs_quad,
                    sgs_opts,
                    mp,
                    tps,
                    ρ,
                    T0,
                    zero(FT),
                    q_tot0,
                    q0,
                    S_in,
                    D_sed,
                    T′T′,
                    q′q′,
                    corr_Tq,
                    sgs_moments,
                    α_sgs,
                    precip_frac,
                    dt,
                )
                @test all(isfinite, res.q_new) && all(isfinite, res.q_out)
                @test all(>=(zero(FT)), res.q_new) &&
                      all(>=(zero(FT)), res.q_out)
                inflow = S_in .* dt
                scale = max(q_tot0 + sum(inflow), floatmin(FT))
                tol = 32 * eps(FT) * scale
                Δq_mp = res.q_new - q0 - inflow + res.q_out
                q_vap_new = q_v0 - sum(Δq_mp)
                @test q_vap_new >= -tol
                @test isapprox(
                    q_vap_new + sum(res.q_new) + sum(res.q_out),
                    q_tot0 + sum(inflow);
                    atol = tol,
                )
                n_trimmed += q_vap_new <= tol
            end
            @test n_trimmed > 0
        end
    end

    @testset "EDMFX _sweep_grid_mean_update vapor nonnegativity and conservation" begin
        for FT in (Float32, Float64)
            params = CA.ClimaAtmosParameters(FT)
            tps = CAP.thermodynamics_params(params)
            ρ_old = FT(1.0)
            ρa1_old = FT(0.2)
            ρa0_old = ρ_old - ρa1_old
            V_k = FT(200)
            dt = FT(60)
            Φ_k = FT(5000)
            uvw0 = Geometry.UVWVector(FT(3), FT(-1), FT(0.2))
            w0_k = SA.SVector{4, FT}(0.01, 0.2, 5.0, 1.0)
            q1_0 = SA.SVector{4, FT}(1e-3, 0, 0, 0)
            q1_ode = SA.SVector{4, FT}(1e-3, 0, 0, 0)
            q0_out = SA.SVector{4, FT}(0, 0, 2e-4, 1e-4)
            F_mass_out_0 = q0_out .* (ρa0_old * V_k / dt)
            F_in = (;
                mass_1 = zero(SA.SVector{4, FT}),
                mass_0 = SA.SVector{4, FT}(0, 0, 1e-4, 5e-5) .* (ρa0_old * V_k / dt),
                hΦ_1 = zero(FT),
                K_1 = zero(FT),
                hΦ_0 = FT(100),
                K_0 = FT(5),
            )
            F_out = (;
                mass_1 = zero(SA.SVector{4, FT}),
                mass_0 = F_mass_out_0,
                hΦ_1 = zero(FT),
                K_1 = zero(FT),
            )
            ρa1_new_eff = ρa1_old
            qt1_new_eff = FT(0.004)
            ρe1_post =
                ρa1_new_eff * (
                    TD.internal_energy(tps, FT(285), qt1_new_eff, FT(1e-3), zero(FT)) +
                    Φ_k
                )

            # Case 1: unprojected grid-mean condensate share + environment
            # condensation drives excess within cloud condensate (`ρq_new[1:2]`).
            # Case 2: larger excess exhausts cloud condensate and snow, then
            # trims rain (`ρq_new[3]`).
            # Case 3: negative `ρqt_new` zeroes all four condensate species.
            # Case 4: total water above the condensate leaves every species
            # as the subdomain increments set it.
            cases = (
                (;
                    ρqt_old = FT(6.0e-3),
                    ρq_gs_pos = SA.SVector{4, FT}(2.0e-3, 1.0e-3, 1.5e-3, 0.5e-3),
                    q0_env = SA.SVector{4, FT}(5e-4, 2.5e-4, 5e-4, 1e-4),
                    q0_ode = SA.SVector{4, FT}(3.0e-3, 1.5e-3, 5e-4, 1e-4),
                    expect_cloud_ratio = true,
                    capped = true,
                ),
                (;
                    ρqt_old = FT(2.5e-3),
                    ρq_gs_pos = SA.SVector{4, FT}(1.0e-3, 5e-4, 3.0e-3, 1.0e-3),
                    q0_env = SA.SVector{4, FT}(1e-4, 1e-4, 2e-4, 1e-4),
                    q0_ode = SA.SVector{4, FT}(6e-4, 3e-4, 5e-4, 2e-4),
                    expect_cloud_ratio = false,
                    capped = true,
                ),
                (;
                    ρqt_old = FT(-1e-4),
                    ρq_gs_pos = SA.SVector{4, FT}(5e-4, 5e-4, 5e-4, 5e-4),
                    q0_env = SA.SVector{4, FT}(1e-4, 1e-4, 1e-4, 1e-4),
                    q0_ode = SA.SVector{4, FT}(2e-4, 2e-4, 1e-4, 1e-4),
                    expect_cloud_ratio = false,
                    capped = true,
                ),
                (;
                    ρqt_old = FT(2.0e-2),
                    ρq_gs_pos = SA.SVector{4, FT}(2.0e-3, 1.0e-3, 1.5e-3, 0.5e-3),
                    q0_env = SA.SVector{4, FT}(5e-4, 2.5e-4, 5e-4, 1e-4),
                    q0_ode = SA.SVector{4, FT}(3.0e-3, 1.5e-3, 5e-4, 1e-4),
                    expect_cloud_ratio = false,
                    capped = false,
                ),
            )

            for c in cases
                ρe_old =
                    ρe1_post +
                    ρa0_old * (
                        TD.internal_energy(
                            tps,
                            FT(280),
                            max(zero(FT), (c.ρqt_old - ρa1_old * qt1_new_eff) / ρa0_old),
                            c.q0_env[1] + c.q0_env[3],
                            c.q0_env[2] + c.q0_env[4],
                        ) +
                        (uvw0.u^2 + uvw0.v^2 + uvw0.w^2) / 2 +
                        Φ_k
                    )
                out = CA._sweep_grid_mean_update(
                    tps,
                    ρ_old,
                    c.ρqt_old,
                    ρe_old,
                    c.ρq_gs_pos,
                    ρa0_old,
                    ρa1_old,
                    c.q0_env,
                    c.q0_ode,
                    q0_out,
                    q1_0,
                    q1_ode,
                    F_in,
                    F_out,
                    ρa1_new_eff,
                    qt1_new_eff,
                    ρe1_post,
                    w0_k,
                    uvw0,
                    Φ_k,
                    V_k,
                    dt,
                )
                ρq_raw = max.(
                    zero(FT),
                    c.ρq_gs_pos .+ ρa0_old .* (c.q0_ode .- c.q0_env) .+
                    ρa1_old .* (q1_ode .- q1_0),
                )
                if !c.capped
                    @test sum(ρq_raw) <= out.ρqt_new
                    @test out.ρq_new == ρq_raw
                    @test all(isone, out.ρq_keep)
                    continue
                end
                @test sum(ρq_raw) > max(zero(FT), out.ρqt_new)

                scale = max(abs(c.ρqt_old), sum(ρq_raw), floatmin(FT))
                tol = 16 * eps(FT) * scale
                @test all(>=(zero(FT)), out.ρq_new)
                # `ρq_keep` is the fraction of each species that stays condensate.
                @test all(k -> zero(FT) <= k <= one(FT), out.ρq_keep)
                @test all(isapprox.(out.ρq_new, ρq_raw .* out.ρq_keep; atol = tol))
                @test sum(out.ρq_new) <= max(zero(FT), out.ρqt_new) + tol
                if out.ρqt_new <= zero(FT)
                    @test all(iszero, out.ρq_new)
                elseif c.expect_cloud_ratio
                    @test isapprox(
                        out.ρq_new[1] / out.ρq_new[2],
                        ρq_raw[1] / ρq_raw[2];
                        rtol = 16 * eps(FT),
                    )
                    @test out.ρq_new[3] == ρq_raw[3]
                    @test out.ρq_new[4] == ρq_raw[4]
                    @test out.ρq_keep[1] == out.ρq_keep[2] < one(FT)
                    @test isone(out.ρq_keep[3]) && isone(out.ρq_keep[4])
                else
                    @test out.ρq_new[1] == zero(FT) &&
                          out.ρq_new[2] == zero(FT) &&
                          out.ρq_new[4] == zero(FT)
                    @test out.ρq_new[3] <= out.ρqt_new + tol
                end

                # Exact dry-air, water, and total-energy conservation
                Δρ_sed =
                    (dt / V_k) * (
                        sum(F_in.mass_1) +
                        sum(F_in.mass_0) -
                        sum(F_out.mass_1) -
                        sum(F_out.mass_0)
                    )
                @test isapprox(
                    out.ρ_new - out.ρqt_new,
                    ρ_old - c.ρqt_old;
                    atol = 16 * eps(FT),
                )
                @test isapprox(out.ρqt_new, c.ρqt_old + Δρ_sed; atol = tol)
                F_e_in_tot = F_in.hΦ_1 + F_in.K_1 + F_in.hΦ_0 + F_in.K_0
                @test isapprox(
                    out.ρe_new,
                    ρe_old + (dt / V_k) * (F_e_in_tot - out.F_e_out_1 - out.F_e_out_0);
                    rtol = 16 * eps(FT),
                )

                # Environment `ρq0_new` is scaled by `ρq_keep` before the
                # post-microphysics temperature inversion and energy export.
                ρa0_new = max(eps(FT), out.ρ_new - ρa1_new_eff)
                ρqt0_new = max(zero(FT), out.ρqt_new - ρa1_new_eff * qt1_new_eff)
                ρe0_avail =
                    ρe_old + (dt / V_k) * (F_e_in_tot - out.F_e_out_1) - ρe1_post
                T0_ref, Fe0_ref, FK0_ref =
                    CA._donor_post_microphysics_temperature_and_energy_out(
                        tps,
                        ρa0_old,
                        ρe0_avail,
                        zero(FT),
                        V_k,
                        dt,
                        ρa0_new,
                        ρqt0_new,
                        (c.q0_ode .* ρa0_old) .* out.ρq_keep,
                        q0_out,
                        w0_k,
                        uvw0,
                        Φ_k,
                    )
                @test out.T0_post == T0_ref
                @test out.F_e_out_0 == Fe0_ref
                @test out.F_K_out_0 == FK0_ref
            end
        end
    end

    @testset "2M EDMFX: numbers follow the masses under the grid-mean vapor cap" begin
        FT = Float64
        cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 16)
        Y, p = _build_synthetic_2m_state(cspace, fspace; with_edmfx = true)
        # Without grid-mean total water, the cap returns all condensate of a
        # cell to vapor unless sedimentation from above supplies water.
        @. Y.c.ρq_tot = FT(0)
        ρn_lcl_before = _arr(Y.c.ρn_lcl)
        ρn_rai_before = _arr(Y.c.ρn_rai)
        CA.step_coupled_microphysics_sedimentation!(Y, p, FT(120); dt_sub_2m = FT(30))
        ρq_lcl, ρq_rai = _arr(Y.c.ρq_lcl), _arr(Y.c.ρq_rai)
        ρn_lcl, ρn_rai = _arr(Y.c.ρn_lcl), _arr(Y.c.ρn_rai)
        @test all(isfinite, ρn_lcl) && all(isfinite, ρn_rai)
        @test all(>=(0), ρn_lcl) && all(>=(0), ρn_rai)
        @test any(@. ρq_lcl == 0 && ρn_lcl_before > 0)
        @test any(@. ρq_rai == 0 && ρn_rai_before > 0)
        @test all(@. ρq_lcl > 0 || ρn_lcl == 0)
        @test all(@. ρq_rai > 0 || ρn_rai == 0)
        @test all(isfinite, _arr(p.precomputed.ᶜwₙₗ))
        @test all(isfinite, _arr(p.precomputed.ᶜwₙᵣ))
    end

    @testset "EDMFX environment matches FixedDensityEnergy grid-mean sweep at a¹ = 0" begin
        cspace, fspace = _make_column_spaces(Float64; z_max = 4000.0, nz = 12)
        for with_sgs in (false, true)
            Y_gm, p_gm = _build_synthetic_1m_state(
                cspace, fspace; with_edmfx = false, with_sgs,
            )
            Y_ed, p_ed = _build_synthetic_1m_state(
                cspace, fspace; with_edmfx = true, with_sgs,
            )
            tps = CAP.thermodynamics_params(p_gm.params)
            ᶜT_ref = p_ed.precomputed.ᶜT⁰
            # Impose strong supersaturation so FixedDensityEnergy vs
            # FixedPressureEnthalpy produces a large (>5%) condensation difference.
            @. Y_gm.c.ρq_tot =
                Y_gm.c.ρ * (
                    TD.q_vap_saturation(tps, ᶜT_ref, Y_gm.c.ρ) + 2e-3
                )
            @. Y_gm.c.ρq_lcl = Y_gm.c.ρ * 5e-4
            @. Y_gm.c.ρq_rai = Y_gm.c.ρ * 2e-4
            @. Y_gm.c.ρe_tot =
                Y_gm.c.ρ * (
                    TD.internal_energy(
                        tps,
                        ᶜT_ref,
                        Y_gm.c.ρq_tot / Y_gm.c.ρ,
                        (Y_gm.c.ρq_lcl + Y_gm.c.ρq_rai) / Y_gm.c.ρ,
                        0.0,
                    ) + p_gm.core.ᶜΦ
                )
            for fname in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                copyto!(getproperty(Y_ed.c, fname), getproperty(Y_gm.c, fname))
            end
            @. p_ed.precomputed.ᶜp = TD.air_pressure(
                tps,
                ᶜT_ref,
                Y_ed.c.ρ,
                Y_ed.c.ρq_tot / Y_ed.c.ρ,
                (Y_ed.c.ρq_lcl + Y_ed.c.ρq_rai) / Y_ed.c.ρ,
                0.0,
            )
            @. Y_ed.c.sgsʲs.:(1).ρa = 0.0
            @. p_ed.precomputed.ᶜu⁰ = p_gm.precomputed.ᶜu
            if with_sgs
                @. p_ed.precomputed.ᶜsgs_moments = p_gm.precomputed.ᶜsgs_moments
            end
            CA.step_coupled_microphysics_sedimentation!(Y_gm, p_gm, 60.0)
            CA.step_coupled_microphysics_sedimentation!(Y_ed, p_ed, 60.0)
            for fname in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                @test _arr(getproperty(Y_ed.c, fname)) ≈
                      _arr(getproperty(Y_gm.c, fname)) rtol = 1e-12 atol = 1e-14
            end
        end

        Y2_gm, p2_gm = _build_synthetic_2m_state(cspace, fspace; with_edmfx = false)
        Y2_ed, p2_ed = _build_synthetic_2m_state(cspace, fspace; with_edmfx = true)
        tps2 = CAP.thermodynamics_params(p2_gm.params)
        ᶜT2_ref = p2_ed.precomputed.ᶜT⁰
        @. Y2_gm.c.ρq_tot =
            Y2_gm.c.ρ * (
                TD.q_vap_saturation(tps2, ᶜT2_ref, Y2_gm.c.ρ, TD.Liquid()) + 2e-3
            )
        @. Y2_gm.c.ρq_lcl = Y2_gm.c.ρ * 5e-4
        @. Y2_gm.c.ρn_lcl = Y2_gm.c.ρ * 1e8
        @. Y2_gm.c.ρq_icl = 0.0
        @. Y2_gm.c.ρq_rai = Y2_gm.c.ρ * 2e-4
        @. Y2_gm.c.ρn_rai = Y2_gm.c.ρ * 1e4
        @. Y2_gm.c.ρq_sno = 0.0
        @. Y2_gm.c.ρe_tot =
            Y2_gm.c.ρ * (
                TD.internal_energy(
                    tps2,
                    ᶜT2_ref,
                    Y2_gm.c.ρq_tot / Y2_gm.c.ρ,
                    (Y2_gm.c.ρq_lcl + Y2_gm.c.ρq_rai) / Y2_gm.c.ρ,
                    0.0,
                ) + p2_gm.core.ᶜΦ
            )
        @. p2_gm.precomputed.ᶜp = TD.air_pressure(
            tps2,
            ᶜT2_ref,
            Y2_gm.c.ρ,
            Y2_gm.c.ρq_tot / Y2_gm.c.ρ,
            (Y2_gm.c.ρq_lcl + Y2_gm.c.ρq_rai) / Y2_gm.c.ρ,
            0.0,
        )
        for fname in (
            :ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρn_lcl, :ρq_icl, :ρq_rai, :ρn_rai, :ρq_sno,
        )
            copyto!(getproperty(Y2_ed.c, fname), getproperty(Y2_gm.c, fname))
        end
        copyto!(p2_ed.precomputed.ᶜp, p2_gm.precomputed.ᶜp)
        @. Y2_ed.c.sgsʲs.:(1).ρa = 0.0
        @. p2_ed.precomputed.ᶜu⁰ = p2_gm.precomputed.ᶜu
        CA.step_coupled_microphysics_sedimentation!(Y2_gm, p2_gm, 60.0; dt_sub_2m = 60.0)
        CA.step_coupled_microphysics_sedimentation!(Y2_ed, p2_ed, 60.0; dt_sub_2m = 60.0)
        for fname in (
            :ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρn_lcl, :ρq_icl, :ρq_rai, :ρn_rai, :ρq_sno,
        )
            @test _arr(getproperty(Y2_ed.c, fname)) ≈
                  _arr(getproperty(Y2_gm.c, fname)) rtol = 1e-12 atol = 1e-14
        end
    end

    @testset "Causal protected convective rain shaft (Option A)" begin
        rain_shaft_toml(τ, cw, ε) = """
        [edmf_rain_shaft_export_timescale]
        value = $(Float64(τ))
        type = "float"

        [edmf_rain_shaft_velocity_weight]
        value = $(Float64(cw))
        type = "float"

        [edmf_rain_shaft_exposure]
        value = $(Float64(ε))
        type = "float"
        """

        # Parameter validation and type identity across active/inactive values
        for FT in (Float32, Float64)
            p_off = CA.ClimaAtmosParameters(FT)
            p_on = mktemp() do path, io
                print(io, rain_shaft_toml(300.0, 1.0, 0.2))
                close(io)
                CA.ClimaAtmosParameters(CA.create_toml_dict(FT; override_file = path))
            end
            @test typeof(p_off) === typeof(p_on)
            @test CAP.edmf_rain_shaft_export_timescale(p_off) == zero(FT)
            @test CAP.edmf_rain_shaft_velocity_weight(p_off) == one(FT)
            @test CAP.edmf_rain_shaft_exposure(p_off) == zero(FT)
            @test CAP.edmf_rain_shaft_export_timescale(p_on) == FT(300)
            @test CAP.edmf_rain_shaft_exposure(p_on) == FT(0.2)
            for bad in (
                rain_shaft_toml(-1.0, 1.0, 0.0),
                rain_shaft_toml(300.0, -0.1, 0.0),
                rain_shaft_toml(300.0, 1.0, -0.01),
                rain_shaft_toml(300.0, 1.0, 1.01),
            )
                @test_throws ArgumentError mktemp() do path, io
                    print(io, bad)
                    close(io)
                    CA.ClimaAtmosParameters(
                        CA.create_toml_dict(FT; override_file = path),
                    )
                end
            end
        end

        function _setup_rainshaft_column(
            cspace,
            fspace;
            extra_toml = "",
            with_sgs = true,
            cloud_base = 1500.0,
            cloud_top = 4500.0,
            rain_base = 1500.0,
            q_sno_up = 0.0,
            w_up = 3.0,
            env_rh = 0.5,
        )
            FT = Spaces.undertype(cspace)
            Y, p0 = _build_synthetic_1m_state(
                cspace,
                fspace;
                with_edmfx = true,
                with_sgs,
                extra_toml,
            )
            tps = CAP.thermodynamics_params(p0.params)
            z_c = Fields.coordinate_field(cspace).z
            sfc_space = Spaces.level(fspace, Operators.half)
            pre = (;
                p0.precomputed...,
                surface_updraft_precip_flux = zeros(sfc_space),
                surface_env_precip_flux = zeros(sfc_space),
            )
            p = (; p0..., precomputed = pre)

            ᶜT = @. FT(295) - FT(0.0065) * z_c
            ᶜq_sat = @. TD.q_vap_saturation(tps, ᶜT, Y.c.ρ, TD.Liquid())
            in_cld = @. (z_c >= FT(cloud_base)) & (z_c <= FT(cloud_top))
            in_rai = @. (z_c >= FT(rain_base)) & (z_c <= FT(cloud_top))

            sgs1 = Y.c.sgsʲs.:(1)
            @. sgs1.ρa = ifelse(z_c <= FT(cloud_top), FT(0.12) * Y.c.ρ, zero(FT))
            @. sgs1.q_lcl = ifelse(in_cld, FT(1.0e-3), zero(FT))
            @. sgs1.q_icl = zero(FT)
            @. sgs1.q_rai = ifelse(in_rai, FT(2.0e-3), zero(FT))
            @. sgs1.q_sno = ifelse(in_rai, FT(q_sno_up), zero(FT))
            @. sgs1.q_tot = ifelse(
                z_c <= FT(cloud_top),
                ᶜq_sat + sgs1.q_lcl + sgs1.q_rai + sgs1.q_sno,
                zero(FT),
            )
            @. sgs1.mse = ifelse(
                z_c <= FT(cloud_top),
                TD.moist_static_energy(
                    tps,
                    ᶜT,
                    p.core.ᶜΦ,
                    sgs1.q_tot,
                    sgs1.q_lcl + sgs1.q_rai,
                    sgs1.q_icl + sgs1.q_sno,
                ),
                zero(FT),
            )
            _set_draft_w!(Y, FT(w_up))

            # Grid-mean state consistent with updraft + subsaturated environment
            ᶜρa0 = @. Y.c.ρ - sgs1.ρa
            ᶜqt0 = @. FT(env_rh) * ᶜq_sat
            @. Y.c.ρq_lcl = sgs1.ρa * sgs1.q_lcl
            @. Y.c.ρq_icl = sgs1.ρa * sgs1.q_icl
            @. Y.c.ρq_rai = sgs1.ρa * sgs1.q_rai
            @. Y.c.ρq_sno = sgs1.ρa * sgs1.q_sno
            @. Y.c.ρq_tot = sgs1.ρa * sgs1.q_tot + ᶜρa0 * ᶜqt0
            @. Y.c.ρe_tot =
                Y.c.ρ * (
                    TD.internal_energy(
                        tps,
                        ᶜT,
                        Y.c.ρq_tot / Y.c.ρ,
                        (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ,
                        (Y.c.ρq_icl + Y.c.ρq_sno) / Y.c.ρ,
                    ) + p.core.ᶜΦ
                )
            @. p.precomputed.ᶜT⁰ = ᶜT
            @. p.precomputed.ᶜTʲs.:(1) = ᶜT
            @. p.precomputed.ᶜρʲs.:(1) = Y.c.ρ
            @. p.precomputed.ᶜp = TD.air_pressure(
                tps,
                ᶜT,
                Y.c.ρ,
                Y.c.ρq_tot / Y.c.ρ,
                (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ,
                (Y.c.ρq_icl + Y.c.ρq_sno) / Y.c.ρ,
            )
            return Y, p
        end

        # (i) 0-ULP bitwise parity when τ_sh = 0 (Float32/Float64, uncompacted & compacted)
        ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        for FT in (Float32, Float64)
            box_grid = CA.BoxGrid(
                FT;
                context = ctx,
                x_elem = 2,
                x_max = FT(4000),
                y_elem = 2,
                y_max = FT(4000),
                z_elem = 24,
                z_max = FT(6000),
                nh_poly = 2,
                z_stretch = false,
            )
            sp = CA.get_spaces(box_grid)
            Y_def, p_def = _setup_rainshaft_column(
                sp.center_space, sp.face_space; with_sgs = true,
            )
            Y_off, p_off = _setup_rainshaft_column(
                sp.center_space,
                sp.face_space;
                with_sgs = true,
                extra_toml = rain_shaft_toml(0.0, 0.0, 0.5),
            )
            Y_cmp = deepcopy(Y_off)
            ws = CA._build_coupled_1m_compact_workspace(
                Fields.field_values(Y_cmp.c.ρ),
            )
            p_cmp = (;
                deepcopy(p_off)...,
                scratch = (; p_off.scratch..., coupled_1m_compact = ws),
            )
            CA.step_coupled_microphysics_sedimentation!(Y_def, p_def, FT(90))
            CA.step_coupled_microphysics_sedimentation!(Y_off, p_off, FT(90))
            CA.step_coupled_microphysics_sedimentation!(Y_cmp, p_cmp, FT(90))
            for fname in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                @test all(
                    isequal.(
                        Array(parent(getproperty(Y_def.c, fname))),
                        Array(parent(getproperty(Y_off.c, fname))),
                    ),
                )
                @test all(
                    isequal.(
                        Array(parent(getproperty(Y_def.c, fname))),
                        Array(parent(getproperty(Y_cmp.c, fname))),
                    ),
                )
            end
            for fname in (:ρa, :mse, :q_tot, :q_lcl, :q_icl, :q_rai, :q_sno)
                @test all(
                    isequal.(
                        Array(parent(getproperty(Y_def.c.sgsʲs.:(1), fname))),
                        Array(parent(getproperty(Y_off.c.sgsʲs.:(1), fname))),
                    ),
                )
                @test all(
                    isequal.(
                        Array(parent(getproperty(Y_def.c.sgsʲs.:(1), fname))),
                        Array(parent(getproperty(Y_cmp.c.sgsʲs.:(1), fname))),
                    ),
                )
            end
            @test all(==(zero(FT)), Array(parent(p_def.precomputed.ᶜρq_rai_sh)))
            @test all(==(zero(FT)), Array(parent(p_off.precomputed.ᶜρq_rai_sh)))
            @test all(
                isequal.(
                    Array(parent(p_def.precomputed.surface_rain_flux)),
                    Array(parent(p_off.precomputed.surface_rain_flux)),
                ),
            )
        end

        # (ii) Exact dry-air / water / energy conservation across F64/F32,
        # ε_sh ∈ {0, 0.2}, cloud base aloft & cloud reaching k = 1, c_w_sh ∈ {0, 1}
        for FT in (Float64, Float32)
            cspace, fspace = _make_column_spaces(FT; z_max = FT(6000), nz = 30)
            rel_tol = FT === Float64 ? 1e-12 : 1e-5
            for (ε_sh, cloud_base, cw) in (
                (0.0, 1500.0, 1.0),
                (0.2, 1500.0, 1.0),
                (0.0, 0.0, 1.0),
                (0.2, 0.0, 0.0),
            )
                Y, p = _setup_rainshaft_column(
                    cspace,
                    fspace;
                    with_sgs = true,
                    cloud_base,
                    rain_base = cloud_base,
                    extra_toml = rain_shaft_toml(300.0, cw, ε_sh),
                )
                for _ in 1:3
                    b0 = _column_integrals(Y, p)
                    CA.step_coupled_microphysics_sedimentation!(Y, p, FT(60))
                    b1 = _column_integrals(Y, p)
                    Pr = _arr(p.precomputed.surface_rain_flux)
                    Ps = _arr(p.precomputed.surface_snow_flux)
                    Pe = _arr(p.precomputed.col_integrated_precip_energy_tendency)
                    P_up = _arr(p.precomputed.surface_updraft_precip_flux)
                    P_en = _arr(p.precomputed.surface_env_precip_flux)
                    @test abs(b1.dry_air[1] - b0.dry_air[1]) <=
                          rel_tol * max(abs(b0.dry_air[1]), one(FT))
                    @test abs((b1.water[1] - b0.water[1]) - FT(60) * (Pr[1] + Ps[1])) <=
                          rel_tol * max(abs(b0.water[1]), one(FT))
                    @test abs((b1.energy[1] - b0.energy[1]) - FT(60) * Pe[1]) <=
                          rel_tol * max(b0.abs_energy[1], one(FT))
                    if isdefined(CA, :_write_surface_partition!)
                        @test abs((P_up[1] + P_en[1]) - (Pr[1] + Ps[1])) <=
                              rel_tol * max(abs(Pr[1] + Ps[1]), FT(1e-12))
                    end
                    sh_arr = _arr(p.precomputed.ᶜρq_rai_sh)
                    qr_arr = _arr(Y.c.ρq_rai)
                    up_qr = _arr(Y.c.sgsʲs.:(1).ρa) .* _arr(Y.c.sgsʲs.:(1).q_rai)
                    @test all(isfinite, sh_arr)
                    @test all(>=(zero(FT)), sh_arr)
                    @test all(sh_arr .<= max.(zero(FT), qr_arr .- up_qr) .+ FT(1e-6))
                end
                @test maximum(_arr(p.precomputed.ᶜρq_rai_sh)) > zero(FT)
                if cloud_base == 0.0 && isdefined(CA, :_write_surface_partition!)
                    @test _arr(p.precomputed.surface_updraft_precip_flux)[1] < zero(FT)
                end
            end
        end

        # (iii) Finite-speed multi-step causality (zero teleportation),
        # below-cloud evaporation release, c_w_sh ordering, and ε_sh ordering
        let FT = Float64
            cspace, fspace = _make_column_spaces(FT; z_max = FT(6000), nz = 30)
            z_arr = _arr(Fields.coordinate_field(cspace).z)

            # Upper-cloud rain only (3300..4500 m); dry subcloud below 1500 m
            Y_c, p_c = _setup_rainshaft_column(
                cspace,
                fspace;
                with_sgs = false,
                cloud_base = 1500.0,
                cloud_top = 4500.0,
                rain_base = 3300.0,
                env_rh = 0.4,
                extra_toml = rain_shaft_toml(150.0, 1.0, 0.0),
            )
            T0_sub_init = copy(_arr(p_c.precomputed.ᶜT⁰)[z_arr .< 1500.0])
            qv_sub_init = copy(
                (_arr(Y_c.c.ρq_tot) .- _arr(Y_c.c.ρq_lcl) .- _arr(Y_c.c.ρq_rai))[z_arr .< 1500.0],
            )
            # Single short step (dt = 20 s): shaft populates aloft, finite-speed
            # causality keeps >99.9% of shaft rain above cloud base (negligible
            # exponential tail at surface vs full arrival over multi-step run)
            CA.step_coupled_microphysics_sedimentation!(Y_c, p_c, 20.0)
            sh_1 = _arr(p_c.precomputed.ᶜρq_rai_sh)
            @test maximum(sh_1[z_arr .>= 3000.0]) > 0.0
            @test maximum(sh_1[z_arr .< 1500.0]) == 0.0
            @test abs(_arr(p_c.precomputed.surface_rain_flux)[1]) < 1e-12

            # Multi-step propagation down through cloud base into dry subcloud air
            for _ in 1:15
                b0 = _column_integrals(Y_c, p_c)
                CA.step_coupled_microphysics_sedimentation!(Y_c, p_c, 60.0)
                b1 = _column_integrals(Y_c, p_c)
                Pr = _arr(p_c.precomputed.surface_rain_flux)[1]
                Ps = _arr(p_c.precomputed.surface_snow_flux)[1]
                Pe = _arr(p_c.precomputed.col_integrated_precip_energy_tendency)[1]
                @test abs((b1.water[1] - b0.water[1]) - 60.0 * (Pr + Ps)) <= 1e-12
                @test abs((b1.energy[1] - b0.energy[1]) - 60.0 * Pe) <=
                      1e-12 * b0.abs_energy[1]
            end
            # Below cloud base: shaft released (ᶜρq_rai_sh == 0) & subcloud air cooled/moistened
            @test all(==(0.0), _arr(p_c.precomputed.ᶜρq_rai_sh)[z_arr .< 1500.0])
            T0_sub_end = _arr(p_c.precomputed.ᶜT⁰)[z_arr .< 1500.0]
            qv_sub_end =
                (_arr(Y_c.c.ρq_tot) .- _arr(Y_c.c.ρq_lcl) .- _arr(Y_c.c.ρq_rai))[z_arr .< 1500.0]
            @test any(T0_sub_end .< T0_sub_init .- 1e-3)
            @test any(qv_sub_end .> qv_sub_init .+ 1e-7)

            # c_w_sh = 0 exports more rain than c_w_sh = 1 when w¹ > 0
            Y_cw0, p_cw0 = _setup_rainshaft_column(
                cspace,
                fspace;
                with_sgs = false,
                w_up = 5.0,
                extra_toml = rain_shaft_toml(300.0, 0.0, 0.0),
            )
            Y_cw1, p_cw1 = _setup_rainshaft_column(
                cspace,
                fspace;
                with_sgs = false,
                w_up = 5.0,
                extra_toml = rain_shaft_toml(300.0, 1.0, 0.0),
            )
            CA.step_coupled_microphysics_sedimentation!(Y_cw0, p_cw0, 60.0)
            CA.step_coupled_microphysics_sedimentation!(Y_cw1, p_cw1, 60.0)
            @test sum(_arr(p_cw0.precomputed.ᶜρq_rai_sh)) >
                  sum(_arr(p_cw1.precomputed.ᶜρq_rai_sh))

            # ε_sh = 0.2 evaporates more shaft rain (less rain mass remaining) than ε_sh = 0
            Y_e0, p_e0 = _setup_rainshaft_column(
                cspace,
                fspace;
                with_sgs = false,
                env_rh = 0.3,
                extra_toml = rain_shaft_toml(150.0, 0.0, 0.0),
            )
            Y_e2, p_e2 = _setup_rainshaft_column(
                cspace,
                fspace;
                with_sgs = false,
                env_rh = 0.3,
                extra_toml = rain_shaft_toml(150.0, 0.0, 0.2),
            )
            CA.step_coupled_microphysics_sedimentation!(Y_e0, p_e0, 120.0)
            CA.step_coupled_microphysics_sedimentation!(Y_e2, p_e2, 120.0)
            @test sum(_arr(p_e2.precomputed.ᶜρq_rai_sh)) <
                  sum(_arr(p_e0.precomputed.ᶜρq_rai_sh))
        end

        # (iv) & (v) Direct _export_updraft_rain_to_shaft! invariants:
        # exact T1 invariance, buoyancy unloading (ρ1 drops), dry-air / snow / passive conservation
        let FT = Float64
            params = CA.ClimaAtmosParameters(FT)
            tps = CAP.thermodynamics_params(params)
            ρa1_0 = 0.12
            T1_0 = 270.0
            p_k = 70000.0
            Φ_k = 3000.0 * 9.81
            ql1, qi1, qr1, qs1 = 1.0e-3, 2.0e-4, 2.5e-3, 1.5e-3
            qv1 = 3.0e-3
            qt1_0 = qv1 + ql1 + qi1 + qr1 + qs1
            q1_liq = ql1 + qr1
            q1_ice = qi1 + qs1
            ρ1_0 = TD.air_density(tps, T1_0, p_k, qt1_0, q1_liq, q1_ice)
            mse1_0 = TD.moist_static_energy(tps, T1_0, Φ_k, qt1_0, q1_liq, q1_ice)
            χ_pass_0 = 4.2e-6
            up_fvs = (;
                ρa1_fv = [ρa1_0],
                mse1_fv = [mse1_0],
                qt1_fv = [qt1_0],
                ql1_fv = [ql1],
                qi1_fv = [qi1],
                qr1_fv = [qr1],
                qs1_fv = [qs1],
                q1_fvs = ([ql1], [qi1], [qr1], [qs1]),
                passive1_fvs = ([χ_pass_0],),
            )
            # Rebind q1_fvs to the same vectors as ql1_fv..qs1_fv
            up_fvs = (;
                up_fvs...,
                q1_fvs = (up_fvs.ql1_fv, up_fvs.qi1_fv, up_fvs.qr1_fv, up_fvs.qs1_fv),
            )
            edmf_fvs = (; T1_fv = [T1_0], ρ1_fv = [ρ1_0])
            uvw1 = Geometry.UVWVector(0.0, 0.0, 2.5)
            e_int1_0 = TD.internal_energy(tps, T1_0, qt1_0, q1_liq, q1_ice)
            up_res = (;
                w1_k = SA.SVector{4, FT}(0.0, 0.0, 5.0, 1.0),
                q1_ode = SA.SVector{4, FT}(ql1, qi1, qr1, qs1),
                ρa1_new_eff = ρa1_0,
                qt1_new_eff = qt1_0,
                ρe1_post = ρa1_0 * (e_int1_0 + CA.norm_sqr(uvw1) / 2 + Φ_k),
            )
            res = @inferred CA._export_updraft_rain_to_shaft!(
                tps, up_fvs, edmf_fvs, 1, ρa1_0, up_res, uvw1, p_k, Φ_k, 60.0,
                300.0, 1.0,
            )
            @test res.Δm_exp > 0.0
            ρa1_1 = up_fvs.ρa1_fv[1]
            qt1_1 = up_fvs.qt1_fv[1]
            ql1_1, qi1_1, qr1_1, qs1_1 =
                up_fvs.ql1_fv[1], up_fvs.qi1_fv[1], up_fvs.qr1_fv[1], up_fvs.qs1_fv[1]
            # Dry-air, snow, cloud liquid/ice, and passive tracer mass conservation
            @test abs(ρa1_1 * (1 - qt1_1) - ρa1_0 * (1 - qt1_0)) <= 1e-15
            @test abs(ρa1_1 * qs1_1 - ρa1_0 * qs1) <= 1e-15
            @test abs(ρa1_1 * ql1_1 - ρa1_0 * ql1) <= 1e-15
            @test abs(ρa1_1 * qi1_1 - ρa1_0 * qi1) <= 1e-15
            @test abs(ρa1_1 * up_fvs.passive1_fvs[1][1] - ρa1_0 * χ_pass_0) <= 1e-15
            @test abs((ρa1_0 * qr1 - ρa1_1 * qr1_1) - res.Δm_exp) <= 1e-15
            # Exact T1 invariance from mse1_exp and buoyancy unloading (ρ1 drops)
            mse1_at_T1 = TD.moist_static_energy(
                tps, T1_0, Φ_k, qt1_1, ql1_1 + qr1_1, qi1_1 + qs1_1,
            )
            cp1 = TD.cp_m(tps, qt1_1, ql1_1 + qr1_1, qi1_1 + qs1_1)
            @test abs(up_fvs.mse1_fv[1] - mse1_at_T1) / cp1 <= 1e-12
            @test edmf_fvs.ρ1_fv[1] < ρ1_0
            # Energy split exact
            e_exp =
                res.Δm_exp *
                (TD.internal_energy_liquid(tps, T1_0) + CA.norm_sqr(uvw1) / 2 + Φ_k)
            @test abs((up_res.ρe1_post - res.ρe1_post) - e_exp) <=
                  1e-12 * abs(up_res.ρe1_post)
        end

        # (vi) Stale ᶜρq_rai_sh compaction cleanup (clear & active columns, F32/F64)
        for FT in (Float32, Float64)
            box_grid = CA.BoxGrid(
                FT;
                context = ctx,
                x_elem = 2,
                x_max = FT(4000),
                y_elem = 2,
                y_max = FT(4000),
                z_elem = 20,
                z_max = FT(6000),
                nh_poly = 2,
                z_stretch = false,
            )
            sp = CA.get_spaces(box_grid)
            Y_pl, p_pl = _build_synthetic_1m_state(
                sp.center_space,
                sp.face_space;
                with_edmfx = true,
                with_sgs = true,
                extra_toml = rain_shaft_toml(300.0, 1.0, 0.0),
            )
            # Clear column everywhere (Y.c.ρq_rai == 0), but seed stale ᶜρq_rai_sh > 0
            # in select columns and upper levels so prescan must mark them active & clean them
            sh_raw = parent(p_pl.precomputed.ᶜρq_rai_sh)
            sh_raw[15, 1, 1, 1, 1] = FT(1e-4)
            sh_raw[18, 2, 1, 1, 2] = FT(2e-4)
            Y_cp = deepcopy(Y_pl)
            ws = CA._build_coupled_1m_compact_workspace(
                Fields.field_values(Y_cp.c.ρ),
            )
            p_cp = (;
                deepcopy(p_pl)...,
                scratch = (; p_pl.scratch..., coupled_1m_compact = ws),
            )
            CA.step_coupled_microphysics_sedimentation!(Y_pl, p_pl, FT(60))
            CA.step_coupled_microphysics_sedimentation!(Y_cp, p_cp, FT(60))
            @test all(==(zero(FT)), Array(parent(p_pl.precomputed.ᶜρq_rai_sh)))
            @test all(==(zero(FT)), Array(parent(p_cp.precomputed.ᶜρq_rai_sh)))
            @test all(
                isequal.(
                    Array(parent(Y_pl.c.ρq_rai)),
                    Array(parent(Y_cp.c.ρq_rai)),
                ),
            )
        end

        # (vii) 0-B CPU allocation sentinel and @inferred on _step_rain_shaft_1m
        let FT = Float32
            cspace, fspace = _make_column_spaces(FT; z_max = FT(6000), nz = 24)
            for ε_sh in (0.0, 0.2)
                Y, p = _setup_rainshaft_column(
                    cspace,
                    fspace;
                    with_sgs = true,
                    extra_toml = rain_shaft_toml(300.0, 1.0, ε_sh),
                )
                if _is_cpu_state(Y)
                    @test _measure_sweep_allocs(Y, p, FT(60)) == 0
                end
                mp = CAP.microphysics_1m_params(p.params)
                tps = CAP.thermodynamics_params(p.params)
                vc = CA.VelocityConfig1M(p.atmos.water, p.params, mp)
                sh_r = @inferred CA._step_rain_shaft_1m(
                    mp, tps, vc, FT(1.0), FT(285.0), FT(0.88), FT(5e-3),
                    FT(1e-4), FT(5e-5), FT(1e-3), FT(4.0), FT(0.12), FT(ε_sh),
                    FT(250.0), inv(FT(250.0)), FT(250.0), FT(60.0),
                )
                @test sh_r.ρq_sh_new >= zero(FT)
                @test sh_r.F_sh_out >= zero(FT)
                @test sh_r.w_sh_k > zero(FT)
            end
        end
    end

    @testset "Mixed-phase protected convective shaft (Option A-MP)" begin
        mp_shaft_toml(; τ_r = 0.0, cw = 1.0, ε_r = 0.0, τ_s = 0.0, ε_s = 0.0) = """
        [edmf_rain_shaft_export_timescale]
        value = $(Float64(τ_r))
        type = "float"

        [edmf_rain_shaft_velocity_weight]
        value = $(Float64(cw))
        type = "float"

        [edmf_rain_shaft_exposure]
        value = $(Float64(ε_r))
        type = "float"

        [edmf_snow_shaft_export_timescale]
        value = $(Float64(τ_s))
        type = "float"

        [edmf_snow_shaft_exposure]
        value = $(Float64(ε_s))
        type = "float"
        """

        function _setup_mpshaft_column(
            cspace,
            fspace;
            extra_toml = "",
            with_sgs = true,
            T_sfc = 295.0,
            lapse = 0.0065,
            cloud_base = 1500.0,
            cloud_top = 8000.0,
            rain_base = 1500.0,
            rain_top = 4500.0,
            snow_base = 3500.0,
            snow_top = 8000.0,
            q_lcl_up = 1.0e-3,
            q_icl_up = 3.0e-4,
            q_rai_up = 1.5e-3,
            q_sno_up = 1.5e-3,
            q_lcl_env = 0.0,
            w_up = 3.0,
            env_rh = 0.5,
        )
            FT = Spaces.undertype(cspace)
            Y, p0 = _build_synthetic_1m_state(
                cspace,
                fspace;
                with_edmfx = true,
                with_sgs,
                extra_toml,
            )
            tps = CAP.thermodynamics_params(p0.params)
            z_c = Fields.coordinate_field(cspace).z
            sfc_space = Spaces.level(fspace, Operators.half)
            pre = (;
                p0.precomputed...,
                surface_updraft_precip_flux = zeros(sfc_space),
                surface_env_precip_flux = zeros(sfc_space),
            )
            p = (; p0..., precomputed = pre)

            ᶜT = @. FT(T_sfc) - FT(lapse) * z_c
            ᶜq_sat = @. TD.q_vap_saturation(tps, ᶜT, Y.c.ρ, TD.Liquid())
            in_cld = @. (z_c >= FT(cloud_base)) & (z_c <= FT(cloud_top))
            in_rai = @. (z_c >= FT(rain_base)) & (z_c <= FT(rain_top))
            in_sno = @. (z_c >= FT(snow_base)) & (z_c <= FT(snow_top))

            sgs1 = Y.c.sgsʲs.:(1)
            @. sgs1.ρa = ifelse(z_c <= FT(cloud_top), FT(0.12) * Y.c.ρ, zero(FT))
            @. sgs1.q_lcl = ifelse(in_cld & (ᶜT >= FT(260)), FT(q_lcl_up), zero(FT))
            @. sgs1.q_icl = ifelse(in_cld & (ᶜT < FT(273.15)), FT(q_icl_up), zero(FT))
            @. sgs1.q_rai = ifelse(in_rai, FT(q_rai_up), zero(FT))
            @. sgs1.q_sno = ifelse(in_sno, FT(q_sno_up), zero(FT))
            @. sgs1.q_tot = ifelse(
                z_c <= FT(cloud_top),
                ᶜq_sat + sgs1.q_lcl + sgs1.q_icl + sgs1.q_rai + sgs1.q_sno,
                zero(FT),
            )
            @. sgs1.mse = ifelse(
                z_c <= FT(cloud_top),
                TD.moist_static_energy(
                    tps,
                    ᶜT,
                    p.core.ᶜΦ,
                    sgs1.q_tot,
                    sgs1.q_lcl + sgs1.q_rai,
                    sgs1.q_icl + sgs1.q_sno,
                ),
                zero(FT),
            )
            _set_draft_w!(Y, FT(w_up))

            ᶜρa0 = @. Y.c.ρ - sgs1.ρa
            ᶜql0 = @. ifelse(in_cld, FT(q_lcl_env), zero(FT))
            ᶜqt0 = @. FT(env_rh) * ᶜq_sat + ᶜql0
            @. Y.c.ρq_lcl = sgs1.ρa * sgs1.q_lcl + ᶜρa0 * ᶜql0
            @. Y.c.ρq_icl = sgs1.ρa * sgs1.q_icl
            @. Y.c.ρq_rai = sgs1.ρa * sgs1.q_rai
            @. Y.c.ρq_sno = sgs1.ρa * sgs1.q_sno
            @. Y.c.ρq_tot = sgs1.ρa * sgs1.q_tot + ᶜρa0 * ᶜqt0
            @. Y.c.ρe_tot =
                Y.c.ρ * (
                    TD.internal_energy(
                        tps,
                        ᶜT,
                        Y.c.ρq_tot / Y.c.ρ,
                        (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ,
                        (Y.c.ρq_icl + Y.c.ρq_sno) / Y.c.ρ,
                    ) + p.core.ᶜΦ
                )
            @. p.precomputed.ᶜT⁰ = ᶜT
            @. p.precomputed.ᶜTʲs.:(1) = ᶜT
            @. p.precomputed.ᶜρʲs.:(1) = Y.c.ρ
            @. p.precomputed.ᶜp = TD.air_pressure(
                tps,
                ᶜT,
                Y.c.ρ,
                Y.c.ρq_tot / Y.c.ρ,
                (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ,
                (Y.c.ρq_icl + Y.c.ρq_sno) / Y.c.ρ,
            )
            return Y, p
        end

        # (j) Parameter validation, defaults, type identity, and snow-only SD coupling
        for FT in (Float32, Float64)
            p_off = CA.ClimaAtmosParameters(FT)
            p_mp = mktemp() do path, io
                print(io, mp_shaft_toml(; τ_r = 900.0, cw = 1.0, ε_r = 0.1, τ_s = 900.0, ε_s = 0.25))
                close(io)
                CA.ClimaAtmosParameters(CA.create_toml_dict(FT; override_file = path))
            end
            @test typeof(p_off) === typeof(p_mp)
            @test CAP.edmf_snow_shaft_export_timescale(p_off) == zero(FT)
            @test CAP.edmf_snow_shaft_exposure(p_off) == zero(FT)
            @test CAP.edmf_snow_shaft_export_timescale(p_mp) == FT(900)
            @test CAP.edmf_snow_shaft_exposure(p_mp) == FT(0.25)
            for bad in (
                mp_shaft_toml(; τ_s = -1.0),
                mp_shaft_toml(; τ_s = 300.0, ε_s = -0.01),
                mp_shaft_toml(; τ_s = 300.0, ε_s = 1.01),
            )
                @test_throws ArgumentError mktemp() do path, io
                    print(io, bad)
                    close(io)
                    CA.ClimaAtmosParameters(CA.create_toml_dict(FT; override_file = path))
                end
            end
            @test_throws ArgumentError CA.TurbulenceConvectionParameters(
                FT,
                (; edmf_snow_shaft_export_timescale = FT(NaN)),
            )
            @test_throws ArgumentError CA.TurbulenceConvectionParameters(
                FT,
                (; edmf_snow_shaft_exposure = FT(NaN)),
            )
        end

        # (a) & (b) 0-ULP parity vs baseline (τ_r=τ_s=0), rain-only Option A (τ_r=900, τ_s=0),
        # and warm-only column (q_sno¹=0) parity when τ_s=900
        ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        for FT in (Float32, Float64)
            box_grid = CA.BoxGrid(
                FT;
                context = ctx,
                x_elem = 2,
                x_max = FT(4000),
                y_elem = 2,
                y_max = FT(4000),
                z_elem = 24,
                z_max = FT(9000),
                nh_poly = 2,
                z_stretch = false,
            )
            sp = CA.get_spaces(box_grid)
            # (a1) Default-off vs explicit τ_s=0, ε_s=0.5
            Y_def, p_def = _setup_mpshaft_column(sp.center_space, sp.face_space)
            Y_off, p_off = _setup_mpshaft_column(
                sp.center_space,
                sp.face_space;
                extra_toml = mp_shaft_toml(; τ_r = 0.0, τ_s = 0.0, ε_s = 0.5),
            )
            CA.step_coupled_microphysics_sedimentation!(Y_def, p_def, FT(90))
            CA.step_coupled_microphysics_sedimentation!(Y_off, p_off, FT(90))
            for fn in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                @test all(isequal.(Array(parent(getproperty(Y_def.c, fn))), Array(parent(getproperty(Y_off.c, fn)))))
            end
            @test all(==(zero(FT)), Array(parent(p_def.precomputed.ᶜρq_sno_sh)))
            @test all(==(zero(FT)), Array(parent(p_def.precomputed.ᶜP_sno_sh)))
            @test all(==(zero(FT)), Array(parent(CA.Diagnostics.compute_psnsh(Y_def, p_def, zero(FT)))))

            # (a2) Rain-only Option A: uncompacted == compacted and ᶜρq_sno_sh == 0
            Y_r900, p_r900 = _setup_mpshaft_column(
                sp.center_space,
                sp.face_space;
                extra_toml = mp_shaft_toml(; τ_r = 900.0, ε_r = 0.1, τ_s = 0.0, ε_s = 0.5),
            )
            Y_r900_c = deepcopy(Y_r900)
            ws_r = CA._build_coupled_1m_compact_workspace(Fields.field_values(Y_r900_c.c.ρ))
            p_r900_c = (; deepcopy(p_r900)..., scratch = (; p_r900.scratch..., coupled_1m_compact = ws_r))
            CA.step_coupled_microphysics_sedimentation!(Y_r900, p_r900, FT(90))
            CA.step_coupled_microphysics_sedimentation!(Y_r900_c, p_r900_c, FT(90))
            for fn in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                @test all(isequal.(Array(parent(getproperty(Y_r900.c, fn))), Array(parent(getproperty(Y_r900_c.c, fn)))))
            end
            @test all(==(zero(FT)), Array(parent(p_r900.precomputed.ᶜρq_sno_sh)))
            @test all(==(zero(FT)), Array(parent(p_r900.precomputed.ᶜP_sno_sh)))

            # (b) Warm-only column (T >= 275 K, q_sno¹ = 0): τ_s = 900 matches τ_s = 0 to 0-ULP!
            cspace_w, fspace_w = _make_column_spaces(FT; z_max = FT(3000), nz = 15)
            Y_w_r, p_w_r = _setup_mpshaft_column(
                cspace_w, fspace_w;
                T_sfc = 298.0, lapse = 0.005, cloud_base = 800.0, cloud_top = 2600.0,
                rain_base = 800.0, rain_top = 2600.0, snow_base = 5000.0, snow_top = 6000.0,
                q_icl_up = 0.0, q_sno_up = 0.0,
                extra_toml = mp_shaft_toml(; τ_r = 900.0, ε_r = 0.1, τ_s = 0.0, ε_s = 0.0),
            )
            Y_w_mp, p_w_mp = _setup_mpshaft_column(
                cspace_w, fspace_w;
                T_sfc = 298.0, lapse = 0.005, cloud_base = 800.0, cloud_top = 2600.0,
                rain_base = 800.0, rain_top = 2600.0, snow_base = 5000.0, snow_top = 6000.0,
                q_icl_up = 0.0, q_sno_up = 0.0,
                extra_toml = mp_shaft_toml(; τ_r = 900.0, ε_r = 0.1, τ_s = 900.0, ε_s = 0.25),
            )
            CA.step_coupled_microphysics_sedimentation!(Y_w_r, p_w_r, FT(90))
            CA.step_coupled_microphysics_sedimentation!(Y_w_mp, p_w_mp, FT(90))
            for fn in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
                @test all(isequal.(Array(parent(getproperty(Y_w_r.c, fn))), Array(parent(getproperty(Y_w_mp.c, fn)))))
            end
            for fn in (:ρa, :mse, :q_tot, :q_lcl, :q_icl, :q_rai, :q_sno)
                @test all(isequal.(Array(parent(getproperty(Y_w_r.c.sgsʲs.:(1), fn))), Array(parent(getproperty(Y_w_mp.c.sgsʲs.:(1), fn)))))
            end
            @test all(==(zero(FT)), Array(parent(p_w_mp.precomputed.ᶜρq_sno_sh)))
            @test all(==(zero(FT)), Array(parent(p_w_mp.precomputed.ᶜP_sno_sh)))
        end

        # (c) Direct _export_updraft_precip_to_shaft! invariants:
        # cold simultaneous rain+snow export, ρ1 unloading, exact T1/dry-air/cloud/passive/energy conservation
        let FT = Float64
            params = CA.ClimaAtmosParameters(FT)
            tps = CAP.thermodynamics_params(params)
            ρa1_0 = 0.12
            T1_0 = 248.0
            p_k = 45000.0
            Φ_k = 6500.0 * 9.81
            ql1, qi1, qr1, qs1 = 4.0e-4, 6.0e-4, 8.0e-4, 2.5e-3
            qv1 = 1.2e-3
            qt1_0 = qv1 + ql1 + qi1 + qr1 + qs1
            q1_liq = ql1 + qr1
            q1_ice = qi1 + qs1
            ρ1_0 = TD.air_density(tps, T1_0, p_k, qt1_0, q1_liq, q1_ice)
            mse1_0 = TD.moist_static_energy(tps, T1_0, Φ_k, qt1_0, q1_liq, q1_ice)
            χ_pass_0 = 3.7e-6
            up_fvs = (;
                ρa1_fv = [ρa1_0],
                mse1_fv = [mse1_0],
                qt1_fv = [qt1_0],
                ql1_fv = [ql1],
                qi1_fv = [qi1],
                qr1_fv = [qr1],
                qs1_fv = [qs1],
                passive1_fvs = ([χ_pass_0],),
            )
            up_fvs = (;
                up_fvs...,
                q1_fvs = (up_fvs.ql1_fv, up_fvs.qi1_fv, up_fvs.qr1_fv, up_fvs.qs1_fv),
            )
            edmf_fvs = (; T1_fv = [T1_0], ρ1_fv = [ρ1_0])
            uvw1 = Geometry.UVWVector(0.0, 0.0, 2.0)
            e_int1_0 = TD.internal_energy(tps, T1_0, qt1_0, q1_liq, q1_ice)
            up_res = (;
                w1_k = SA.SVector{4, FT}(0.0, 0.0, 4.0, 1.2),
                q1_ode = SA.SVector{4, FT}(ql1, qi1, qr1, qs1),
                ρa1_new_eff = ρa1_0,
                qt1_new_eff = qt1_0,
                ρe1_post = ρa1_0 * (e_int1_0 + CA.norm_sqr(uvw1) / 2 + Φ_k),
            )
            res = @inferred CA._export_updraft_precip_to_shaft!(
                tps, up_fvs, edmf_fvs, 1, ρa1_0, up_res, uvw1, p_k, Φ_k, 90.0,
                900.0, 600.0, 1.0,
            )
            @test res.Δm_exp_r > 0.0 && res.Δm_exp_s > 0.0
            ρa1_1 = up_fvs.ρa1_fv[1]
            qt1_1 = up_fvs.qt1_fv[1]
            ql1_1, qi1_1, qr1_1, qs1_1 =
                up_fvs.ql1_fv[1], up_fvs.qi1_fv[1], up_fvs.qr1_fv[1], up_fvs.qs1_fv[1]
            @test abs(ρa1_1 * (1 - qt1_1) - ρa1_0 * (1 - qt1_0)) <= 1e-15
            @test abs(ρa1_1 * ql1_1 - ρa1_0 * ql1) <= 1e-15
            @test abs(ρa1_1 * qi1_1 - ρa1_0 * qi1) <= 1e-15
            @test abs(ρa1_1 * up_fvs.passive1_fvs[1][1] - ρa1_0 * χ_pass_0) <= 1e-15
            @test abs((ρa1_0 * qr1 - ρa1_1 * qr1_1) - res.Δm_exp_r) <= 1e-15
            @test abs((ρa1_0 * qs1 - ρa1_1 * qs1_1) - res.Δm_exp_s) <= 1e-15
            mse1_at_T1 = TD.moist_static_energy(
                tps, T1_0, Φ_k, qt1_1, ql1_1 + qr1_1, qi1_1 + qs1_1,
            )
            cp1 = TD.cp_m(tps, qt1_1, ql1_1 + qr1_1, qi1_1 + qs1_1)
            @test abs(up_fvs.mse1_fv[1] - mse1_at_T1) / cp1 <= 1e-12
            @test edmf_fvs.ρ1_fv[1] < ρ1_0
            e_exp =
                res.Δm_exp_r *
                (TD.internal_energy_liquid(tps, T1_0) + CA.norm_sqr(uvw1) / 2 + Φ_k) +
                res.Δm_exp_s *
                (TD.internal_energy_ice(tps, T1_0) + CA.norm_sqr(uvw1) / 2 + Φ_k)
            @test abs((up_res.ρe1_post - res.ρe1_post) - e_exp) <=
                  1e-12 * abs(up_res.ρe1_post)
        end

        # (c2) Cold column: psnsh > 0, ᶜρq_sno_sh > 0, and shaft snow does NOT rime env q_lcl⁰
        let FT = Float64
            cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 16)
            Y_cold, p_cold = _setup_mpshaft_column(
                cspace, fspace;
                T_sfc = 262.0, lapse = 0.005, cloud_base = 500.0, cloud_top = 3500.0,
                rain_base = 5000.0, rain_top = 6000.0, snow_base = 500.0, snow_top = 3500.0,
                q_lcl_up = 5.0e-4, q_icl_up = 5.0e-4, q_rai_up = 0.0, q_sno_up = 2.0e-3,
                q_lcl_env = 4.0e-4, env_rh = 1.0,
                extra_toml = mp_shaft_toml(; τ_r = 0.0, τ_s = 300.0, ε_s = 0.0),
            )
            # Compare against a column where the same shaft snow is kept off (τ_s = 0)
            # while environment has supercooled q_lcl⁰ = 4e-4: shaft snow must NOT deplete q_lcl⁰!
            Y_cold0, p_cold0 = _setup_mpshaft_column(
                cspace, fspace;
                T_sfc = 262.0, lapse = 0.005, cloud_base = 500.0, cloud_top = 3500.0,
                rain_base = 5000.0, rain_top = 6000.0, snow_base = 500.0, snow_top = 3500.0,
                q_lcl_up = 5.0e-4, q_icl_up = 5.0e-4, q_rai_up = 0.0, q_sno_up = 2.0e-3,
                q_lcl_env = 4.0e-4, env_rh = 1.0,
                extra_toml = mp_shaft_toml(; τ_r = 0.0, τ_s = 0.0, ε_s = 0.0),
            )
            b0 = _column_integrals(Y_cold, p_cold)
            CA.step_coupled_microphysics_sedimentation!(Y_cold, p_cold, FT(60))
            CA.step_coupled_microphysics_sedimentation!(Y_cold0, p_cold0, FT(60))
            b1 = _column_integrals(Y_cold, p_cold)
            @test maximum(_arr(p_cold.precomputed.ᶜρq_sno_sh)) > 0.0
            @test maximum(_arr(CA.Diagnostics.compute_psnsh(Y_cold, p_cold, 0.0))) > 0.0
            # Exact conservation on cold snow-shaft column
            Pr = _arr(p_cold.precomputed.surface_rain_flux)
            Ps = _arr(p_cold.precomputed.surface_snow_flux)
            Pe = _arr(p_cold.precomputed.col_integrated_precip_energy_tendency)
            @test abs(b1.dry_air[1] - b0.dry_air[1]) <=
                  1e-12 * max(abs(b0.dry_air[1]), 1.0)
            @test abs((b1.water[1] - b0.water[1]) - 60.0 * (Pr[1] + Ps[1])) <=
                  1e-12 * max(abs(b0.water[1]), 1.0)
            @test abs((b1.energy[1] - b0.energy[1]) - 60.0 * Pe[1]) <=
                  1e-12 * max(b0.abs_energy[1], 1.0)
            # Shaft snow does not rime environment supercooled liquid (in-cloud ρq_lcl >= τ_s=0)
            z_a = _arr(Fields.coordinate_field(cspace).z)
            mid = (z_a .>= 1000.0) .& (z_a .<= 3000.0)
            @test all(_arr(Y_cold.c.ρq_lcl)[mid] .>= _arr(Y_cold0.c.ρq_lcl)[mid] .- 1e-12)
        end

        # (d), (g), (i) Melting-layer column (T crossing 273.15 K), cloud-base release,
        # cold k = 1 surface snow routing & exact pr_gap == 0 across F64 & F32
        for FT in (Float64, Float32)
            cspace, fspace = _make_column_spaces(FT; z_max = FT(8000), nz = 32)
            rel_tol = FT === Float64 ? 1e-12 : 1e-5
            for (τ_r, τ_s, ε_s, T_sfc, cloud_base) in (
                # Melting layer with both rain+snow shafts and cloud base aloft
                (900.0, 900.0, 0.0, 292.0, 1500.0),
                # Melting layer with snow-only shaft (τ_r == 0, τ_s > 0): Δm_melt -> ᶜρq_rai_sh!
                (0.0, 600.0, 0.25, 292.0, 1500.0),
                # Melting layer with cloud reaching surface k = 1
                (0.0, 600.0, 0.0, 288.0, 0.0),
                # Cold column down to k = 1 (T_sfc = 260 K): snow shaft hits sfc.snow & sfc.up_precip!
                (0.0, 300.0, 0.25, 260.0, 0.0),
            )
                Y, p = _setup_mpshaft_column(
                    cspace, fspace;
                    T_sfc, lapse = 0.0065, cloud_base, cloud_top = 7000.0,
                    rain_base = 1500.0, rain_top = 3500.0,
                    snow_base = max(cloud_base, 2000.0), snow_top = 7000.0,
                    q_rai_up = τ_r > 0 ? 1.5e-3 : 0.0,
                    q_sno_up = 2.0e-3,
                    extra_toml = mp_shaft_toml(; τ_r, cw = 1.0, ε_r = 0.1, τ_s, ε_s),
                )
                # For cold k = 1 test, extend snow down to surface so F_sno_sh_out(k=1) > 0
                if T_sfc <= 265.0
                    Y, p = _setup_mpshaft_column(
                        cspace, fspace;
                        T_sfc, lapse = 0.005, cloud_base = 0.0, cloud_top = 6000.0,
                        rain_base = 9000.0, rain_top = 9500.0,
                        snow_base = 0.0, snow_top = 6000.0,
                        q_rai_up = 0.0, q_sno_up = 2.5e-3,
                        extra_toml = mp_shaft_toml(; τ_r, cw = 1.0, ε_r = 0.0, τ_s, ε_s),
                    )
                end
                dt = FT(90)
                max_psnsh = zero(FT)
                max_rhoq_rai_sh = zero(FT)
                for _ in 1:4
                    b0 = _column_integrals(Y, p)
                    CA.step_coupled_microphysics_sedimentation!(Y, p, dt)
                    b1 = _column_integrals(Y, p)
                    Pr = _arr(p.precomputed.surface_rain_flux)
                    Ps = _arr(p.precomputed.surface_snow_flux)
                    Pe = _arr(p.precomputed.col_integrated_precip_energy_tendency)
                    P_up = _arr(p.precomputed.surface_updraft_precip_flux)
                    P_env = _arr(p.precomputed.surface_env_precip_flux)
                    @test abs(b1.dry_air[1] - b0.dry_air[1]) <=
                          rel_tol * max(abs(b0.dry_air[1]), one(FT))
                    @test abs((b1.water[1] - b0.water[1]) - Float64(dt) * (Pr[1] + Ps[1])) <=
                          rel_tol * max(abs(b0.water[1]), one(FT))
                    @test abs((b1.energy[1] - b0.energy[1]) - Float64(dt) * Pe[1]) <=
                          rel_tol * max(b0.abs_energy[1], one(FT))
                    # Exact surface precipitation partition closure: pr_gap == 0
                    if isdefined(CA, :_write_surface_partition!)
                        @test abs((P_up[1] + P_env[1]) - (Pr[1] + Ps[1])) <=
                              rel_tol * max(abs(Pr[1] + Ps[1]), FT(1e-12))
                    end
                    max_psnsh = max(max_psnsh, maximum(_arr(p.precomputed.ᶜP_sno_sh)))
                    max_rhoq_rai_sh = max(max_rhoq_rai_sh, maximum(_arr(p.precomputed.ᶜρq_rai_sh)))
                    # Below cloud base: shaft stores and fluxes must be identically 0
                    if cloud_base > 0.0
                        z_a = _arr(Fields.coordinate_field(cspace).z)
                        below = z_a .< cloud_base
                        @test all(==(zero(FT)), _arr(p.precomputed.ᶜρq_sno_sh)[below])
                        @test all(==(zero(FT)), _arr(p.precomputed.ᶜP_sno_sh)[below])
                        @test all(==(zero(FT)), _arr(p.precomputed.ᶜρq_rai_sh)[below])
                    end
                end
                @test max_psnsh > zero(FT)
                if T_sfc >= 285.0
                    # Causal melting inside snow shaft produces positive rain shaft even when τ_r == 0!
                    @test max_rhoq_rai_sh > zero(FT)
                else
                    # Cold k = 1 snow shaft hits surface snow & updraft precip flux!
                    @test minimum(_arr(p.precomputed.surface_snow_flux)) < zero(FT)
                    if isdefined(CA, :_write_surface_partition!)
                        @test minimum(_arr(p.precomputed.surface_updraft_precip_flux)) < zero(FT)
                    end
                end
            end
        end

        # (d2) Direct melting L_f cooling & thermal cap (T0_post >= T_freeze when env melt is 0)
        let FT = Float64
            cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 16)
            # Warm barely-above-freezing cloud (274.5 K -> 273.7 K), zero env snow,
            # subsaturated clear env (with_sgs=false -> no condensation warming):
            # snow exported into shaft melts into rain shaft, cooling T0_post via L_f
            # while D_melt_cap keeps T0_post >= T_freeze!
            Y_m, p_m = _setup_mpshaft_column(
                cspace, fspace;
                with_sgs = false,
                T_sfc = 274.5, lapse = 0.0002, cloud_base = 0.0, cloud_top = 4000.0,
                rain_base = 5000.0, rain_top = 6000.0, snow_base = 0.0, snow_top = 4000.0,
                q_lcl_up = 1.0e-3, q_icl_up = 0.0, q_rai_up = 0.0, q_sno_up = 3.0e-3,
                env_rh = 0.8,
                extra_toml = mp_shaft_toml(; τ_r = 0.0, τ_s = 120.0, ε_s = 0.0),
            )
            T0_pre = copy(_arr(p_m.precomputed.ᶜT⁰))
            b0 = _column_integrals(Y_m, p_m)
            CA.step_coupled_microphysics_sedimentation!(Y_m, p_m, FT(60))
            b1 = _column_integrals(Y_m, p_m)
            T0_post = _arr(p_m.precomputed.ᶜT⁰)
            @test maximum(_arr(p_m.precomputed.ᶜρq_rai_sh)) > 0.0
            @test any(T0_post .< T0_pre .- 1e-4)
            @test minimum(T0_post) >= 273.15 - 1e-3
            Pe = _arr(p_m.precomputed.col_integrated_precip_energy_tendency)
            @test abs((b1.energy[1] - b0.energy[1]) - 60.0 * Pe[1]) <=
                  1e-12 * max(b0.abs_energy[1], 1.0)
        end

        # (e) & (f) Direct _step_snow_shaft_1m tests: stiff melting mass balance + cap,
        # monotonic sublimation with ε_sno_sh, zero deposition when supersaturated, @inferred
        for FT in (Float64, Float32)
            params = CA.ClimaAtmosParameters(FT)
            mp = CAP.microphysics_1m_params(params)
            tps = CAP.thermodynamics_params(params)
            vc = CA.VelocityConfig1M(
                (;
                    terminal_velocity_liquid = CA.FixedTerminalVelocity(),
                    terminal_velocity_ice = CA.FixedTerminalVelocity(),
                    terminal_velocity_rain = CA.Chen2022TerminalVelocity(),
                    terminal_velocity_snow = CA.Chen2022TerminalVelocity(),
                ),
                params,
                mp,
            )
            rel_tol = FT === Float64 ? 1e-12 : 1e-5
            # (e) Stiff melting: T = 290 K, dt = 3600 s
            ρ0, T0, ρa0 = FT(1.1), FT(290.0), FT(0.95)
            q_vap0 = FT(0.01)
            c_v0 = FT(TD.cv_m(tps, q_vap0, zero(FT), zero(FT)))
            ρq0, Δm_exp, F_in, dz, V_k, dt_stiff =
                FT(2e-4), FT(1e-4), FT(5e-3), FT(250.0), FT(250.0), FT(3600.0)
            stiff_res = @inferred CA._step_snow_shaft_1m(
                mp, tps, vc, ρ0, T0, ρa0, q_vap0, c_v0,
                ρq0, Δm_exp, F_in, FT(1.5), FT(0.12), FT(0.5),
                dz, inv(dz), V_k, dt_stiff,
            )
            @test stiff_res.ρq_sno_sh_new >= zero(FT)
            @test stiff_res.F_sno_sh_out >= zero(FT)
            @test stiff_res.E_sno_sh == zero(FT) # T > T_freeze -> zero ice sublimation
            @test stiff_res.Δm_melt > zero(FT)
            lhs =
                stiff_res.ρq_sno_sh_new +
                (dt_stiff / V_k) * stiff_res.F_sno_sh_out +
                stiff_res.E_sno_sh * dt_stiff +
                stiff_res.Δm_melt
            rhs = ρq0 + Δm_exp + (dt_stiff / V_k) * F_in
            @test isapprox(lhs, rhs; rtol = rel_tol)
            T_frz = FT(TD.Parameters.T_freeze(tps))
            L_f = TD.latent_heat_fusion(tps, T0)
            @test stiff_res.Δm_melt <=
                  ρa0 * c_v0 * (T0 - T_frz) / L_f * (one(FT) + FT(1e-4))

            # (f) Sublimation monotonicity with ε_sno_sh (T = 250 K) + zero deposition when supersaturated
            T_c = FT(250.0)
            ρ_c = FT(0.6)
            ρa0_c = FT(0.52)
            q_sat_i = TD.q_vap_saturation(tps, T_c, ρ_c, TD.Ice())
            q_v_sub = FT(0.5) * q_sat_i
            q_v_sup = FT(1.2) * q_sat_i
            c_v_c = FT(TD.cv_m(tps, q_v_sub, zero(FT), zero(FT)))
            dt_c = FT(60.0)
            r_e0 = CA._step_snow_shaft_1m(
                mp, tps, vc, ρ_c, T_c, ρa0_c, q_v_sub, c_v_c,
                FT(2e-4), FT(5e-5), FT(1e-3), FT(1.0), FT(0.12), FT(0.0),
                dz, inv(dz), V_k, dt_c,
            )
            r_e5 = CA._step_snow_shaft_1m(
                mp, tps, vc, ρ_c, T_c, ρa0_c, q_v_sub, c_v_c,
                FT(2e-4), FT(5e-5), FT(1e-3), FT(1.0), FT(0.12), FT(0.5),
                dz, inv(dz), V_k, dt_c,
            )
            r_e1 = CA._step_snow_shaft_1m(
                mp, tps, vc, ρ_c, T_c, ρa0_c, q_v_sub, c_v_c,
                FT(2e-4), FT(5e-5), FT(1e-3), FT(1.0), FT(0.12), FT(1.0),
                dz, inv(dz), V_k, dt_c,
            )
            r_sup = CA._step_snow_shaft_1m(
                mp, tps, vc, ρ_c, T_c, ρa0_c, q_v_sup, c_v_c,
                FT(2e-4), FT(5e-5), FT(1e-3), FT(1.0), FT(0.12), FT(1.0),
                dz, inv(dz), V_k, dt_c,
            )
            @test r_e0.E_sno_sh == zero(FT)
            @test r_e0.Δm_melt == zero(FT)
            @test zero(FT) < r_e5.E_sno_sh < r_e1.E_sno_sh
            @test r_e1.E_sno_sh * dt_c <= ρa0_c * (q_sat_i - q_v_sub) * (one(FT) + FT(1e-4))
            @test r_sup.E_sno_sh == zero(FT)
        end

        # (h) Stale ᶜρq_sno_sh and ᶜρq_rai_sh compaction cleanup (both τ_r=900,τ_s=900 and τ_r=0,τ_s=900)
        for FT in (Float32, Float64), (τ_r, τ_s) in ((900.0, 900.0), (0.0, 900.0))
            box_grid = CA.BoxGrid(
                FT;
                context = ctx,
                x_elem = 2,
                x_max = FT(4000),
                y_elem = 2,
                y_max = FT(4000),
                z_elem = 20,
                z_max = FT(6000),
                nh_poly = 2,
                z_stretch = false,
            )
            sp = CA.get_spaces(box_grid)
            Y_pl, p_pl = _build_synthetic_1m_state(
                sp.center_space,
                sp.face_space;
                with_edmfx = true,
                with_sgs = true,
                extra_toml = mp_shaft_toml(; τ_r, τ_s),
            )
            parent(p_pl.precomputed.ᶜρq_sno_sh)[15, 1, 1, 1, 1] = FT(1e-4)
            parent(p_pl.precomputed.ᶜρq_rai_sh)[18, 2, 1, 1, 2] = FT(2e-4)
            Y_cp = deepcopy(Y_pl)
            ws = CA._build_coupled_1m_compact_workspace(Fields.field_values(Y_cp.c.ρ))
            p_cp = (; deepcopy(p_pl)..., scratch = (; p_pl.scratch..., coupled_1m_compact = ws))
            CA.step_coupled_microphysics_sedimentation!(Y_pl, p_pl, FT(60))
            CA.step_coupled_microphysics_sedimentation!(Y_cp, p_cp, FT(60))
            @test all(==(zero(FT)), Array(parent(p_pl.precomputed.ᶜρq_sno_sh)))
            @test all(==(zero(FT)), Array(parent(p_cp.precomputed.ᶜρq_sno_sh)))
            @test all(==(zero(FT)), Array(parent(p_pl.precomputed.ᶜρq_rai_sh)))
            @test all(==(zero(FT)), Array(parent(p_cp.precomputed.ᶜρq_rai_sh)))
        end

        # (k) Float32 0-B CPU allocation sentinel for mixed-phase shaft (ε_s ∈ {0, 0.25})
        let FT = Float32
            cspace, fspace = _make_column_spaces(FT; z_max = FT(8000), nz = 24)
            for ε_s in (0.0, 0.25)
                Y, p = _setup_mpshaft_column(
                    cspace, fspace;
                    with_sgs = true,
                    extra_toml = mp_shaft_toml(; τ_r = 900.0, cw = 1.0, ε_r = 0.1, τ_s = 900.0, ε_s),
                )
                if _is_cpu_state(Y)
                    @test _measure_sweep_allocs(Y, p, FT(60)) == 0
                end
            end
        end
    end

    @testset "Realized Rain Evaporation Diagnostics (ᶜE_rai_sub, ᶜS_rai_env)" begin
        function _diag_params_toml(entries::Dict{String, Any})
            isempty(entries) && return ""
            buf = IOBuffer()
            for (k, v) in sort(collect(entries); by = first)
                println(buf, "[", k, "]")
                println(buf, "type = \"float\"")
                println(buf, "value = ", v)
            end
            return String(take!(buf))
        end

        function _make_subcloud_rain_col(
            FT;
            T0 = FT(290),
            rh = FT(0.5),
            q_rai0 = FT(5e-4),
            q_lcl0 = zero(FT),
            q_sno0 = zero(FT),
            with_sgs = false,
            w_mode_rai = CA.Chen2022TerminalVelocity(),
            toml_entries = Dict{String, Any}(),
            nz = 10,
            z_max = FT(3000),
        )
            cspace, fspace = _make_column_spaces(FT; z_max, nz)
            Y, p = _build_synthetic_1m_state(
                cspace,
                fspace;
                with_edmfx = true,
                with_sgs,
                w_mode_rai,
                extra_toml = _diag_params_toml(toml_entries),
            )
            tps = CAP.thermodynamics_params(p.params)
            ᶜT = fill(T0, cspace)
            ᶜq_sat = @. TD.q_vap_saturation(tps, ᶜT, Y.c.ρ, TD.Liquid())
            sgs1 = Y.c.sgsʲs.:(1)
            @. sgs1.ρa = zero(FT)
            @. sgs1.q_lcl = zero(FT)
            @. sgs1.q_icl = zero(FT)
            @. sgs1.q_rai = zero(FT)
            @. sgs1.q_sno = zero(FT)
            @. sgs1.q_tot = zero(FT)
            @. sgs1.mse = zero(FT)
            @. Y.c.ρq_lcl = Y.c.ρ * q_lcl0
            @. Y.c.ρq_icl = zero(FT)
            @. Y.c.ρq_rai = Y.c.ρ * q_rai0
            @. Y.c.ρq_sno = Y.c.ρ * q_sno0
            @. Y.c.ρq_tot = Y.c.ρ * (rh * ᶜq_sat + q_lcl0 + q_rai0 + q_sno0)
            @. Y.c.ρe_tot =
                Y.c.ρ * (
                    TD.internal_energy(
                        tps,
                        ᶜT,
                        Y.c.ρq_tot / Y.c.ρ,
                        (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ,
                        (Y.c.ρq_icl + Y.c.ρq_sno) / Y.c.ρ,
                    ) + p.core.ᶜΦ
                )
            @. p.precomputed.ᶜT⁰ = ᶜT
            @. p.precomputed.ᶜTʲs.:(1) = ᶜT
            @. p.precomputed.ᶜρʲs.:(1) = Y.c.ρ
            @. p.precomputed.ᶜp = TD.air_pressure(
                tps,
                ᶜT,
                Y.c.ρ,
                Y.c.ρq_tot / Y.c.ρ,
                (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ,
                (Y.c.ρq_icl + Y.c.ρq_sno) / Y.c.ρ,
            )
            if with_sgs
                m_clear = (;
                    sigma_S = FT(8e-4),
                    λ_lagrange = zero(FT),
                    λ_eq = FT(-Inf),
                )
                fill!(p.precomputed.ᶜsgs_moments, m_clear)
                fill!(p.precomputed.ᶜcloud_fraction, zero(FT))
                fill!(p.precomputed.ᶜT′T′, FT(0.25))
                fill!(p.precomputed.ᶜq′q′, FT(4e-7))
                fill!(p.precomputed.ᶜcorr_Tq, FT(-0.2))
            end
            return Y, p
        end

        # 1. Exact finite-volume identity on warm clear sub-cloud column:
        #    ∫ ᶜE_rai_sub dz == -∫ ᶜS_rai_env dz == -(Δ∫ρq_rai dz / dt - P_rai_sfc)
        #    and exact cellwise identity on the top cell (F_in = 0).
        let FT = Float64
            dt = 60.0
            Y, p = _make_subcloud_rain_col(FT; T0 = 290.0, rh = 0.5, q_rai0 = 5e-4)
            ρqr_before = copy(_arr(Y.c.ρq_rai))
            r_col_0 = _column_integrals(Y, p)
            int_rai(fld) = begin
                dst = Fields.Field(FT, axes(p.precomputed.surface_rain_flux))
                CA.Operators.column_integral_definite!(dst, fld)
                _arr(dst)[1]
            end
            M_rai_0 = int_rai(Y.c.ρq_rai)
            CA.step_coupled_microphysics_sedimentation!(Y, p, dt)
            M_rai_1 = int_rai(Y.c.ρq_rai)
            E_sub_arr = _arr(p.precomputed.ᶜE_rai_sub)
            S_env_arr = _arr(p.precomputed.ᶜS_rai_env)
            @test all(>(0.0), E_sub_arr)
            @test isapprox(E_sub_arr, -S_env_arr; rtol = 1e-13, atol = 1e-16)
            # Column-integrated rain budget: Δ(∫ ρq_rai dz)/dt == ∫ ᶜS_rai_env dz + P_rai_sfc
            # (surface_rain_flux <= 0 is downward out of column)
            Pr_sfc = _arr(p.precomputed.surface_rain_flux)[1]
            int_E_sub = int_rai(p.precomputed.ᶜE_rai_sub)
            int_S_env = int_rai(p.precomputed.ᶜS_rai_env)
            rhs_fv = (M_rai_1 - M_rai_0) / dt - Pr_sfc
            @test isapprox(int_S_env, rhs_fv; rtol = 1e-12, atol = 1e-15)
            @test isapprox(int_E_sub, -rhs_fv; rtol = 1e-12, atol = 1e-15)
            # Zero on saturated, cold (<= T_freeze), or cloudy warm columns
            Y_sat, p_sat = _make_subcloud_rain_col(FT; T0 = 290.0, rh = 1.0, q_rai0 = 5e-4)
            CA.step_coupled_microphysics_sedimentation!(Y_sat, p_sat, dt)
            @test maximum(_arr(p_sat.precomputed.ᶜE_rai_sub)) <= 1e-12
            Y_cold, p_cold = _make_subcloud_rain_col(FT; T0 = 265.0, rh = 0.5, q_rai0 = 5e-4)
            CA.step_coupled_microphysics_sedimentation!(Y_cold, p_cold, dt)
            @test all(==(0.0), _arr(p_cold.precomputed.ᶜE_rai_sub))
            @test all(<(0.0), _arr(p_cold.precomputed.ᶜS_rai_env))
            Y_cld, p_cld = _make_subcloud_rain_col(
                FT; T0 = 290.0, rh = 0.5, q_rai0 = 5e-4, q_lcl0 = 5e-4,
            )
            CA.step_coupled_microphysics_sedimentation!(Y_cld, p_cld, dt)
            @test all(==(0.0), _arr(p_cld.precomputed.ᶜE_rai_sub))
        end

        # 2. SGS quadrature + shaft-area sensitivity (#1265 #1 / #1267):
        #    ᶜE_rai_sub MUST strictly decrease from uniform placement (0.0)
        #    to partial shaft placement (0.55, floor = 0.21).
        let FT = Float64
            dt = 60.0
            Y_u, p_u = _make_subcloud_rain_col(
                FT;
                T0 = 292.0,
                rh = 0.55,
                q_rai0 = 6e-4,
                with_sgs = true,
                toml_entries = Dict{String, Any}(
                    "sgs_precip_incloud_fraction" => 0.0,
                    "sgs_precip_fraction_floor" => 1.0,
                ),
            )
            Y_s, p_s = _make_subcloud_rain_col(
                FT;
                T0 = 292.0,
                rh = 0.55,
                q_rai0 = 6e-4,
                with_sgs = true,
                toml_entries = Dict{String, Any}(
                    "sgs_precip_incloud_fraction" => 0.55,
                    "sgs_precip_fraction_floor" => 0.21,
                ),
            )
            CA.step_coupled_microphysics_sedimentation!(Y_u, p_u, dt)
            CA.step_coupled_microphysics_sedimentation!(Y_s, p_s, dt)
            E_u = _arr(p_u.precomputed.ᶜE_rai_sub)
            E_s = _arr(p_s.precomputed.ᶜE_rai_sub)
            @test all(>(0.0), E_u)
            @test all(>(0.0), E_s)
            @test sum(E_s) < 0.90 * sum(E_u)
            # And each still closes exact column rain budget
            @test isapprox(E_s, -_arr(p_s.precomputed.ᶜS_rai_env); rtol = 1e-12, atol = 1e-15)
        end

        # 3. Protected shaft evaporation E_sh included in ᶜS_rai_env (and ᶜE_rai_sub in warm clear env)
        let FT = Float64
            cspace, fspace = _make_column_spaces(FT; z_max = FT(4000), nz = 20)
            tf0 = _diag_params_toml(Dict{String, Any}(
                "edmf_rain_shaft_export_timescale" => 150.0,
                "edmf_rain_shaft_velocity_weight" => 0.0,
                "edmf_rain_shaft_exposure" => 0.0,
            ))
            tf1 = _diag_params_toml(Dict{String, Any}(
                "edmf_rain_shaft_export_timescale" => 150.0,
                "edmf_rain_shaft_velocity_weight" => 0.0,
                "edmf_rain_shaft_exposure" => 0.2,
            ))
            function _build_sh_evap(tf)
                Y, p = _build_synthetic_1m_state(
                    cspace, fspace; with_edmfx = true, with_sgs = false, extra_toml = tf,
                )
                tps = CAP.thermodynamics_params(p.params)
                z_c = Fields.coordinate_field(cspace).z
                ᶜT = @. FT(295) - FT(0.005) * z_c
                ᶜq_sat = @. TD.q_vap_saturation(tps, ᶜT, Y.c.ρ, TD.Liquid())
                sgs1 = Y.c.sgsʲs.:(1)
                in_c = @. (z_c >= FT(1000)) & (z_c <= FT(3000))
                @. sgs1.ρa = ifelse(z_c <= FT(3000), FT(0.12) * Y.c.ρ, zero(FT))
                @. sgs1.q_lcl = ifelse(in_c, FT(1.0e-3), zero(FT))
                @. sgs1.q_icl = zero(FT)
                @. sgs1.q_rai = ifelse(in_c, FT(2.0e-3), zero(FT))
                @. sgs1.q_sno = zero(FT)
                @. sgs1.q_tot = ifelse(
                    z_c <= FT(3000), ᶜq_sat + sgs1.q_lcl + sgs1.q_rai, zero(FT),
                )
                @. sgs1.mse = ifelse(
                    z_c <= FT(3000),
                    TD.moist_static_energy(
                        tps, ᶜT, p.core.ᶜΦ, sgs1.q_tot, sgs1.q_lcl + sgs1.q_rai, zero(FT),
                    ),
                    zero(FT),
                )
                ᶜρa0 = @. Y.c.ρ - sgs1.ρa
                @. Y.c.ρq_lcl = sgs1.ρa * sgs1.q_lcl
                @. Y.c.ρq_icl = zero(FT)
                @. Y.c.ρq_rai = sgs1.ρa * sgs1.q_rai
                @. Y.c.ρq_sno = zero(FT)
                @. Y.c.ρq_tot = sgs1.ρa * sgs1.q_tot + ᶜρa0 * (FT(0.3) * ᶜq_sat)
                @. Y.c.ρe_tot =
                    Y.c.ρ * (
                        TD.internal_energy(
                            tps, ᶜT, Y.c.ρq_tot / Y.c.ρ,
                            (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ, zero(FT),
                        ) + p.core.ᶜΦ
                    )
                @. p.precomputed.ᶜT⁰ = ᶜT
                @. p.precomputed.ᶜTʲs.:(1) = ᶜT
                @. p.precomputed.ᶜρʲs.:(1) = Y.c.ρ
                @. p.precomputed.ᶜp = TD.air_pressure(
                    tps, ᶜT, Y.c.ρ, Y.c.ρq_tot / Y.c.ρ,
                    (Y.c.ρq_lcl + Y.c.ρq_rai) / Y.c.ρ, zero(FT),
                )
                return Y, p
            end
            Y0, p0 = _build_sh_evap(tf0)
            Y1, p1 = _build_sh_evap(tf1)
            CA.step_coupled_microphysics_sedimentation!(Y0, p0, 120.0)
            CA.step_coupled_microphysics_sedimentation!(Y1, p1, 120.0)
            # Inside warm clear env alongside cloudy updraft (z in [1000, 3000]):
            # ε_sh = 0.2 has strictly larger shaft evaporation E_sh > 0
            z_arr = _arr(Fields.coordinate_field(cspace).z)
            in_idx = findall(z -> 1000.0 <= z <= 3000.0, z_arr)
            @test sum(_arr(p1.precomputed.ᶜS_rai_env)[in_idx]) <
                  sum(_arr(p0.precomputed.ᶜS_rai_env)[in_idx]) - 1e-7
            @test sum(_arr(p1.precomputed.ᶜE_rai_sub)[in_idx]) >
                  sum(_arr(p0.precomputed.ᶜE_rai_sub)[in_idx]) + 1e-7
        end

        # 4. Multi-substep diag_weight / diag_reset weighted mean matches manual sum
        let FT = Float64
            Y_w, p_w = _make_subcloud_rain_col(FT; T0 = 290.0, rh = 0.5, q_rai0 = 5e-4)
            Y_m, p_m = deepcopy(Y_w), deepcopy(p_w)
            weights = ((30.0, 0.25, true), (60.0, 0.50, false), (30.0, 0.25, false))
            E_manual = zeros(FT, size(_arr(p_m.precomputed.ᶜE_rai_sub)))
            S_manual = zeros(FT, size(_arr(p_m.precomputed.ᶜS_rai_env)))
            for (dts, w, rst) in weights
                CA.step_coupled_microphysics_sedimentation!(
                    Y_w, p_w, dts; diag_weight = w, diag_reset = rst,
                )
                CA.step_coupled_microphysics_sedimentation!(
                    Y_m, p_m, dts; diag_weight = 1.0, diag_reset = true,
                )
                E_manual .+= w .* _arr(p_m.precomputed.ᶜE_rai_sub)
                S_manual .+= w .* _arr(p_m.precomputed.ᶜS_rai_env)
            end
            @test isapprox(_arr(p_w.precomputed.ᶜE_rai_sub), E_manual; rtol = 1e-14, atol = 1e-16)
            @test isapprox(_arr(p_w.precomputed.ᶜS_rai_env), S_manual; rtol = 1e-14, atol = 1e-16)
        end

        # 5. Non-stale zeroing on clear/inert columns under Chen2022 (compacted VIJFH) &
        #    FixedTerminalVelocity (!zero_empty_w), plus diagnostic registry check.
        ctx_cl = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        box_cl = CA.BoxGrid(
            Float32;
            context = ctx_cl,
            x_elem = 2,
            x_max = 4000.0f0,
            y_elem = 2,
            y_max = 4000.0f0,
            z_elem = 10,
            z_max = 3000.0f0,
            nh_poly = 2,
            z_stretch = false,
        )
        sp_cl = CA.get_spaces(box_cl)
        for w_mode in (CA.Chen2022TerminalVelocity(), CA.FixedTerminalVelocity())
            Y_cl, p_cl = _build_synthetic_1m_state(
                sp_cl.center_space,
                sp_cl.face_space;
                with_edmfx = true,
                with_sgs = false,
                w_mode_rai = w_mode,
            )
            fill!(parent(Y_cl.c.ρq_lcl), 0.0f0)
            fill!(parent(Y_cl.c.ρq_icl), 0.0f0)
            fill!(parent(Y_cl.c.ρq_rai), 0.0f0)
            fill!(parent(Y_cl.c.ρq_sno), 0.0f0)
            fill!(parent(Y_cl.c.sgsʲs.:(1).ρa), 0.0f0)
            ws = CA._build_coupled_1m_compact_workspace(Fields.field_values(Y_cl.c.ρ))
            p_cl = (; p_cl..., scratch = (; p_cl.scratch..., coupled_1m_compact = ws))
            fill!(parent(p_cl.precomputed.ᶜE_rai_sub), 999.0f0)
            fill!(parent(p_cl.precomputed.ᶜS_rai_env), -999.0f0)
            CA.step_coupled_microphysics_sedimentation!(Y_cl, p_cl, 60.0f0)
            @test all(==(0.0f0), Array(parent(p_cl.precomputed.ᶜE_rai_sub)))
            @test all(==(0.0f0), Array(parent(p_cl.precomputed.ᶜS_rai_env)))
        end
        @test !haskey(CA.Diagnostics.ALL_DIAGNOSTICS, "prsh")
        @test haskey(CA.Diagnostics.ALL_DIAGNOSTICS, "psnsh")
        @test haskey(CA.Diagnostics.ALL_DIAGNOSTICS, "evapraisub")
        @test haskey(CA.Diagnostics.ALL_DIAGNOSTICS, "sraienv")
    end

    if ClimaComms.device() isa ClimaComms.CUDADevice
        @testset "CUDA device kernel compilation & conservation smoke test" begin
            gpu_dev = ClimaComms.CUDADevice()
            for FT in (Float32, Float64), with_edmfx in (false, true)
                c_gpu, f_gpu = _make_column_spaces(
                    FT;
                    z_max = FT(4000),
                    nz = 16,
                    device = gpu_dev,
                )
                Yg, pg = _build_synthetic_1m_state(
                    c_gpu,
                    f_gpu;
                    with_edmfx,
                    with_sgs = true,
                )
                zg = Fields.coordinate_field(c_gpu).z
                @. Yg.c.ρq_rai =
                    ifelse(zg > FT(1500), Yg.c.ρ * FT(2e-3), FT(0))
                @. Yg.c.ρq_sno =
                    ifelse(zg > FT(2500), Yg.c.ρ * FT(1e-3), FT(0))
                @. Yg.c.ρq_tot += Yg.c.ρq_rai + Yg.c.ρq_sno
                if with_edmfx
                    @. Yg.c.sgsʲs.:(1).ρa = FT(0.15) * Yg.c.ρ
                    @. Yg.c.sgsʲs.:(1).q_rai = FT(1.5e-3)
                    @. Yg.c.sgsʲs.:(1).q_tot = FT(0.006)
                    @. Yg.c.sgsʲs.:(1).mse = TD.moist_static_energy(
                        CAP.thermodynamics_params(pg.params),
                        pg.precomputed.ᶜT⁰,
                        pg.core.ᶜΦ,
                        FT(0.006),
                        FT(1.5e-3),
                        FT(0),
                    )
                end
                b0_g = _column_integrals(Yg, pg)
                CA.step_coupled_microphysics_sedimentation!(Yg, pg, FT(180))
                b1_g = _column_integrals(Yg, pg)
                Pr_g = _arr(pg.precomputed.surface_rain_flux)
                Ps_g = _arr(pg.precomputed.surface_snow_flux)
                Pe_g =
                    _arr(pg.precomputed.col_integrated_precip_energy_tendency)
                _assert_column_conservation(
                    b0_g,
                    b1_g,
                    FT(180),
                    Pr_g,
                    Ps_g,
                    Pe_g,
                    16,
                )
            end

            for with_edmfx in (false, true)
                c_gpu, f_gpu = _make_column_spaces(
                    Float32;
                    z_max = 6000.0f0,
                    nz = 12,
                    device = gpu_dev,
                )
                Y2g, p2g = _build_synthetic_2m_state(c_gpu, f_gpu; with_edmfx)
                b0_2g = _column_integrals(Y2g, p2g)
                CA.step_coupled_microphysics_sedimentation!(
                    Y2g,
                    p2g,
                    120.0f0;
                    dt_sub_2m = 30.0f0,
                )
                b1_2g = _column_integrals(Y2g, p2g)
                _assert_column_conservation(
                    b0_2g,
                    b1_2g,
                    120.0f0,
                    _arr(p2g.precomputed.surface_rain_flux),
                    _arr(p2g.precomputed.surface_snow_flux),
                    _arr(p2g.precomputed.col_integrated_precip_energy_tendency),
                    12,
                )
            end
        end
    end
end

#=
Tests of the updraft precipitation fallout and shaft (`edmfx_precip_fallout.jl`;
`edmf_updraft_precip_fallout_timescale`, `edmf_updraft_precip_fallout_velocity_weight`,
`edmf_updraft_precip_shaft`, `edmf_updraft_precip_shaft_min_depth`) on a 1M
TRMM_LBA column (dt 20 s).

Fallout (shaft 0, the same-level release):
- off (default 0): no-op, nothing written;
- on: every grid-mean tendency is exactly zero; the updraft loses exactly
  `ρaʲ k q_raiʲ` of rain, `ρaʲ k q_snoʲ` of snow, their sum of total water
  and mass, and `ρaʲ k [q_rai (e_l + Φ) + q_sno (e_i + Φ)]` of moist static
  energy, and no cloud condensate, so the environment gains exactly that; the
  updraft temperature is unchanged to first order and the updraft gets
  lighter;
- the rate limiter `k = min(1/τ, 1/(2Δt))`; the velocity factor
  `1 − β + β clamp(1 − w/v_t, 0, 1)` (scalar, Float64 and Float32); on the
  column, a fast updraft keeps its rain and snow and a negligible updraft
  area is masked; a Float32 column.

Shaft (shaft 1):
- the column reduce `UpdraftShaftColumnStep` on synthetic columns (cloud
  base, deposit level, melting level, updraft top, the depth weight, cold
  column, no cloud, cloud base at the first level, interrupted warm layer,
  the three cloud-base conditions);
- parameter validation and the build-time check;
- off paths: `τ = 0` (any shaft) and `τ > 0, shaft = 0`, neither of which
  allocates the shaft cache;
- on a 1M TRMM_LBA column (Float64 and Float32): release only at or above the
  cloud base; environment unchanged at the release levels; deposit of `W` at
  `z_d` (as rain where warm); the melting-level residual at `z_m`; column
  integrals of `ρ`, `ρq_tot` and `ρe_tot` unchanged to round-off; `uₕ`, `u₃`
  untouched; a cold deposit level keeps the snow as snow; the depth gate;
  the diagnostics `prshaft`, `zshaftd`, `edmfprecipfo`;
- allocations after warm-up.
=#
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaParams as CP
import Thermodynamics as TD
import ClimaCore: Fields, Operators, Spaces
import ClimaCore.Utilities: half

include("../test_helpers.jl")

function precip_config(τ, shaft; FT = "Float64", β = 0.0, D_min = 0.0)
    toml = joinpath(mktempdir(), "precip_shaft.toml")
    write(
        toml,
        """
        [edmf_updraft_precip_fallout_timescale]
        value = $τ
        type = "float"

        [edmf_updraft_precip_fallout_velocity_weight]
        value = $β
        type = "float"

        [edmf_updraft_precip_shaft]
        value = $shaft
        type = "float"

        [edmf_updraft_precip_shaft_min_depth]
        value = $D_min
        type = "float"
        """,
    )
    return CA.AtmosConfig(
        Dict{String, Any}(
            "initial_condition" => "TRMM_LBA",
            "FLOAT_TYPE" => FT,
            "config" => "column",
            "turbconv" => "prognostic_edmfx",
            "edmfx_entr_model" => "Generalized",
            "edmfx_detr_model" => "Generalized",
            "edmfx_sgs_mass_flux" => true,
            "edmfx_sgs_diffusive_flux" => true,
            "edmfx_nh_pressure" => true,
            "implicit_diffusion" => true,
            "prognostic_tke" => true,
            "microphysics_model" => "1M",
            "z_max" => 16400.0,
            "z_elem" => 64,
            "dz_bottom" => 28.0,
            "dz_top" => 1220.0,
            "dt" => "20secs",
            "t_end" => "20secs",
            "toml" => [toml],
            "output_default_diagnostics" => false,
        );
        job_id = "edmfx_precip_shaft_test_$(τ)_$(shaft)_$(FT)_$(β)_$D_min",
    )
end

column(f) = vec(Array(parent(Base.materialize(f))))

# A loaded updraft at rest (w = 0, so the velocity factor is 1): 5% area,
# rain 1 g/kg below 5 km, snow 3 g/kg above.
function loaded_updraft!(Y, p; w = 0)
    FT = eltype(parent(Y.c))
    ᶜz = Fields.coordinate_field(Y.c).z
    sgsʲ = Y.c.sgsʲs.:(1)
    @. sgsʲ.ρa = FT(0.05) * Y.c.ρ
    @. sgsʲ.q_rai = ifelse(ᶜz < 5000, FT(1e-3), FT(0))
    @. sgsʲ.q_sno = ifelse(ᶜz >= 5000, FT(3e-3), FT(0))
    @. sgsʲ.q_lcl = FT(5e-4)
    @. sgsʲ.q_tot = max(sgsʲ.q_tot, 0) + sgsʲ.q_rai + sgsʲ.q_sno + sgsʲ.q_lcl
    ᶠlg = Fields.local_geometry_field(Y.f)
    @. Y.f.sgsʲs.:(1).u₃ = CA.C3(CA.WVec(FT(w)), ᶠlg)
    CA.set_precomputed_quantities!(Y, p, FT(0))
    return Y
end

@testset "fallout off: no-op" begin
    (; Y, p) = generate_test_simulation(precip_config(0.0, 0.0))
    @test CA.updraft_precip_fallout_rate(p) == 0
    Y = loaded_updraft!(copy(Y), p)
    Yₜ = zero(Y)
    @test isnothing(
        CA.edmfx_updraft_precip_fallout_tendency!(
            Yₜ, Y, p, 0.0, p.atmos.turbconv_model, p.atmos.microphysics_model,
        ),
    )
    @test all(iszero, parent(Yₜ))
    # The generic method is a no-op when off and an error when on.
    @test isnothing(
        CA.edmfx_updraft_precip_fallout_tendency!(
            Yₜ, Y, p, 0.0, nothing, nothing,
        ),
    )
end

@testset "fallout on: exact exchange, temperature kept, lighter updraft" begin
    τ = 120.0
    (; Y, p) = generate_test_simulation(precip_config(τ, 0.0; β = 1.0))
    k = CA.updraft_precip_fallout_rate(p)
    @test k == min(1 / τ, 1 / (2 * p.dt))
    @test k == 1 / τ
    @test_throws ErrorException CA.edmfx_updraft_precip_fallout_tendency!(
        zero(Y), Y, p, 0.0, nothing, nothing,
    )
    Y = loaded_updraft!(copy(Y), p)
    pc = p.precomputed
    thp = CAP.thermodynamics_params(p.params)
    Yₜ = zero(Y)
    CA.edmfx_updraft_precip_fallout_tendency!(
        Yₜ, Y, p, 0.0, p.atmos.turbconv_model, p.atmos.microphysics_model,
    )
    for name in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
        @test all(iszero, parent(getproperty(Yₜ.c, name)))
    end
    @test all(iszero, parent(Yₜ.c.uₕ))
    @test all(iszero, parent(Yₜ.f))

    sgsʲ = Y.c.sgsʲs.:(1)
    sgsʲₜ = Yₜ.c.sgsʲs.:(1)
    ρa, ∂ρa = column(sgsʲ.ρa), column(sgsʲₜ.ρa)
    χ(n) = column(getproperty(sgsʲ, n))
    ∂χ(n) = column(getproperty(sgsʲₜ, n))
    ∂ρaχ(n) = ρa .* ∂χ(n) .+ χ(n) .* ∂ρa
    q_r, q_s = χ(:q_rai), χ(:q_sno)
    Φ = column(p.core.ᶜΦ)
    Tʲ = column(pc.ᶜTʲs.:(1))
    e_l = TD.internal_energy_liquid.(thp, Tʲ)
    e_i = TD.internal_energy_ice.(thp, Tʲ)
    close(a, b) = maximum(abs, a .- b) <= 1e-12 * (maximum(abs, b) + eps())
    @test close(∂ρa, -ρa .* k .* (q_r .+ q_s))
    @test close(∂ρaχ(:q_rai), -ρa .* k .* q_r)
    @test close(∂ρaχ(:q_sno), -ρa .* k .* q_s)
    @test close(∂ρaχ(:q_tot), -ρa .* k .* (q_r .+ q_s))
    @test maximum(abs, ∂ρaχ(:q_lcl)) <= 1e-12 * maximum(abs, ρa .* k .* χ(:q_lcl))
    @test maximum(abs, ∂ρaχ(:q_icl)) <= 1e-12 * maximum(abs, ρa .* k .* q_s) + 1e-30
    @test close(∂ρaχ(:mse), -ρa .* k .* (q_r .* (e_l .+ Φ) .+ q_s .* (e_i .+ Φ)))

    # Temperature: the removal leaves T unchanged (to first order in the
    # step), the updraft gets lighter where it was loaded.
    ε = 1e-2
    function updraft_T_ρ(mse, q_tot, q_lcl, q_icl, q_rai, q_sno)
        h = mse .- Φ
        q_liq = max.(q_lcl, 0) .+ max.(q_rai, 0)
        q_ice = max.(q_icl, 0) .+ max.(q_sno, 0)
        q_t = max.(q_liq .+ q_ice, q_tot)
        T = TD.air_temperature.(thp, TD.ph(), h, q_t, q_liq, q_ice)
        ρ = TD.air_density.(thp, T, column(pc.ᶜp), q_t, q_liq, q_ice)
        return T, ρ
    end
    names = (:mse, :q_tot, :q_lcl, :q_icl, :q_rai, :q_sno)
    T0, ρ0 = updraft_T_ρ(map(χ, names)...)
    T1, ρ1 = updraft_T_ρ(map(n -> χ(n) .+ ε .* ∂χ(n), names)...)
    loaded = findall((q_r .+ q_s) .> 0)
    @test maximum(abs, (T1 .- T0)[loaded]) < 1e-6
    @test all(ρ1[loaded] .< ρ0[loaded])
    @info "fallout: updraft density change over ε = $ε s" extrema((ρ1 .- ρ0)[loaded]) maximum(
        abs,
        T1 .- T0,
    )
end

@testset "fallout and shaft: build-time check" begin
    (; p) = generate_test_simulation(precip_config(120.0, 1.0))
    tc_on = CAP.turbconv_params(p.params)
    tc_0 = CA.TurbulenceConvectionParameters(Float64)
    tc_shaft_only = CA.TurbulenceConvectionParameters(
        Float64,
        (; edmf_updraft_precip_shaft = 1.0),
    )
    atmos = p.atmos
    @test isnothing(CA.check_updraft_precip_fallout(atmos, tc_on))
    @test isnothing(CA.check_updraft_precip_fallout(atmos, tc_0))
    @test_logs (:warn,) CA.check_updraft_precip_fallout(atmos, tc_shaft_only)
    no_1m = (;
        turbconv_model = atmos.turbconv_model,
        microphysics_model = CA.EquilibriumMicrophysics0M(),
    )
    @test_throws ErrorException CA.check_updraft_precip_fallout(no_1m, tc_on)
    @test_throws ErrorException CA.check_updraft_precip_fallout(
        no_1m,
        tc_shaft_only,
    )
    @test isnothing(CA.check_updraft_precip_fallout(no_1m, tc_0))
    not_edmf = (;
        turbconv_model = nothing,
        microphysics_model = atmos.microphysics_model,
    )
    @test_throws ErrorException CA.check_updraft_precip_fallout(not_edmf, tc_on)
end

@testset "fallout velocity factor" begin
    for FT in (Float64, Float32)
        f(β, w, v) = CA.fallout_velocity_factor(FT(β), FT(w), FT(v))
        @test f(1, 0, 5) == 1
        @test f(1, -2, 5) == 1
        @test f(1, 5, 5) == 0
        @test f(1, 20, 5) == 0
        @test f(1, 2.5, 5) ≈ FT(0.5)
        @test f(0, 20, 5) == 1
        @test f(0.5, 20, 5) ≈ FT(0.5)
        @test f(1, 1, 0) == 0
        @test f(0, 1, 0) == 1
        @test f(1, 1, floatmin(FT)) == 0
        @test all(isfinite, (f(1, 3, 0), f(1, 0, 0), f(0.3, 1e-30, 1e-30)))
    end
end

@testset "fallout on the column: fast updraft, masking, β = 0" begin
    (; Y, p) = generate_test_simulation(precip_config(120.0, 0.0; β = 1.0))
    pc = p.precomputed
    # A fast updraft (20 m/s) carries all of its rain and snow up: nothing
    # falls out.
    Y1 = loaded_updraft!(copy(Y), p; w = 20.0)
    @test maximum(column(pc.ᶜwᵣʲs.:(1))) < 20
    Yₜ = zero(Y1)
    CA.edmfx_updraft_precip_fallout_tendency!(
        Yₜ, Y1, p, 0.0, p.atmos.turbconv_model, p.atmos.microphysics_model,
    )
    @test all(iszero, parent(Yₜ))
    # A slow updraft (1 m/s): rain (v_t of several m/s) falls out at a
    # reduced rate, snow (v_t ≲ 1 m/s) at most at its own reduced rate.
    Y2 = loaded_updraft!(copy(Y), p; w = 1.0)
    Yₜ = zero(Y2)
    CA.edmfx_updraft_precip_fallout_tendency!(
        Yₜ, Y2, p, 0.0, p.atmos.turbconv_model, p.atmos.microphysics_model,
    )
    k = CA.updraft_precip_fallout_rate(p)
    sgsʲ = Y2.c.sgsʲs.:(1)
    ρa = column(sgsʲ.ρa)
    ∂ρaq_r =
        ρa .* column(Yₜ.c.sgsʲs.:(1).q_rai) .+
        column(sgsʲ.q_rai) .* column(Yₜ.c.sgsʲs.:(1).ρa)
    v_r = column(pc.ᶜwᵣʲs.:(1))
    ᶠlg = Fields.local_geometry_field(Y2.f)
    ᶠu₃ʲ = Y2.f.sgsʲs.:(1).u₃
    w_c = column(@. CA.ᶜinterp(CA.get_physical_w(ᶠu₃ʲ, ᶠlg)))
    expect =
        -ρa .* k .* clamp.(1 .- w_c ./ max.(v_r, floatmin()), 0, 1) .* column(sgsʲ.q_rai)
    expect[v_r .<= 0] .= 0
    rain = findall(column(sgsʲ.q_rai) .> 0)
    @test !isempty(rain)
    @test maximum(abs, ∂ρaq_r .- expect) <= 1e-12 * maximum(abs, expect)
    @test all(expect[rain] .< 0)
    # A negligible updraft area is masked.
    Y3 = loaded_updraft!(copy(Y), p)
    @. Y3.c.sgsʲs.:(1).ρa = 0
    CA.set_precomputed_quantities!(Y3, p, 0.0)
    Yₜ = zero(Y3)
    CA.edmfx_updraft_precip_fallout_tendency!(
        Yₜ, Y3, p, 0.0, p.atmos.turbconv_model, p.atmos.microphysics_model,
    )
    @test all(iszero, parent(Yₜ))
    # β = 0: the unlimited rate k, even in the fast updraft.
    (; p) = generate_test_simulation(precip_config(120.0, 0.0; β = 0.0))
    Y4 = loaded_updraft!(copy(Y), p; w = 20.0)
    Yₜ = zero(Y4)
    CA.edmfx_updraft_precip_fallout_tendency!(
        Yₜ, Y4, p, 0.0, p.atmos.turbconv_model, p.atmos.microphysics_model,
    )
    sgsʲ = Y4.c.sgsʲs.:(1)
    ρa = column(sgsʲ.ρa)
    @test maximum(
        abs,
        column(Yₜ.c.sgsʲs.:(1).ρa) .+
        ρa .* k .* (column(sgsʲ.q_rai) .+ column(sgsʲ.q_sno)),
    ) <=
          1e-12 * maximum(ρa .* k .* (column(sgsʲ.q_rai) .+ column(sgsʲ.q_sno)))
end

@testset "fallout on a Float32 column: exact exchange" begin
    (; Y, p) = generate_test_simulation(precip_config(120.0, 0.0; FT = "Float32", β = 1.0))
    @test eltype(parent(Y.c)) == Float32
    k = CA.updraft_precip_fallout_rate(p)
    @test k isa Float32 && k == 1.0f0 / 120
    Y = loaded_updraft!(copy(Y), p)
    Yₜ = zero(Y)
    CA.edmfx_updraft_precip_fallout_tendency!(
        Yₜ, Y, p, 0.0f0, p.atmos.turbconv_model, p.atmos.microphysics_model,
    )
    for name in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
        @test all(iszero, parent(getproperty(Yₜ.c, name)))
    end
    @test all(isfinite, parent(Yₜ))
    sgsʲ = Y.c.sgsʲs.:(1)
    sgsʲₜ = Yₜ.c.sgsʲs.:(1)
    ρa, ∂ρa = column(sgsʲ.ρa), column(sgsʲₜ.ρa)
    q_r, q_s = column(sgsʲ.q_rai), column(sgsʲ.q_sno)
    ∂ρaq_r = ρa .* column(sgsʲₜ.q_rai) .+ q_r .* ∂ρa
    ∂ρaq_s = ρa .* column(sgsʲₜ.q_sno) .+ q_s .* ∂ρa
    tol(x) = 1.0f-5 * maximum(abs, x)
    @test maximum(abs, ∂ρa .+ ρa .* k .* (q_r .+ q_s)) <= tol(ρa .* k .* (q_r .+ q_s))
    @test maximum(abs, ∂ρaq_r .+ ρa .* k .* q_r) <= tol(ρa .* k .* q_r)
    @test maximum(abs, ∂ρaq_s .+ ρa .* k .* q_s) <= tol(ρa .* k .* q_s)
end

scalar(f) = Array(parent(f))[1]

# A loaded, rising updraft: 5% area, w = 2 m/s, cloud liquid above z_c, rain
# 1 g/kg below 5 km and snow 3 g/kg above (also below z_c, where it must not
# be released).
function shaft_updraft!(Y, p; w = 2, z_c = 1500)
    FT = eltype(parent(Y.c))
    ᶜz = Fields.coordinate_field(Y.c).z
    sgsʲ = Y.c.sgsʲs.:(1)
    @. sgsʲ.ρa = FT(0.05) * Y.c.ρ
    @. sgsʲ.q_rai = ifelse(ᶜz < 5000, FT(1e-3), FT(0))
    @. sgsʲ.q_sno = ifelse(ᶜz >= 5000, FT(3e-3), FT(0))
    @. sgsʲ.q_lcl = ifelse(ᶜz >= z_c, FT(5e-4), FT(0))
    @. sgsʲ.q_icl = FT(0)
    @. sgsʲ.q_tot = max(sgsʲ.q_tot, 0) + sgsʲ.q_rai + sgsʲ.q_sno + sgsʲ.q_lcl
    ᶠlg = Fields.local_geometry_field(Y.f)
    @. Y.f.sgsʲs.:(1).u₃ = CA.C3(CA.WVec(FT(w)), ᶠlg)
    CA.set_precomputed_quantities!(Y, p, FT(0))
    return Y
end

shaft_tendency!(Yₜ, Y, p) = CA.edmfx_updraft_precip_fallout_tendency!(
    Yₜ, Y, p, zero(eltype(parent(Y.c))), p.atmos.turbconv_model,
    p.atmos.microphysics_model,
)

# Column integral as `column_integral_definite!` computes it.
function colint(ᶜf)
    out = similar(Fields.level(ᶜf, 1))
    Operators.column_integral_definite!(out, ᶜf)
    return Float64(scalar(out))
end

# Layer depth J/ΔA_bot of the center at altitude z_k.
function layer_weight(Y, z_k)
    ᶜz = Fields.coordinate_field(Y.c).z
    FT = eltype(parent(Y.c))
    return colint(@. ifelse(ᶜz == z_k, one(FT), zero(FT)))
end

# Fold the scalar reduce over a column given bottom to top.
function fold_shaft(FT, z, T; ρa = fill(0.05, length(z)), w = fill(1.0, length(z)),
    q_c, Φ = 9.81 .* z, K = fill(1.0, length(z)), ρ = ones(length(z)),
    a_min = 1e-5, T_f = 273.15)
    step = CA.UpdraftShaftColumnStep(FT(10 * a_min), FT(1e-5), FT(T_f))
    state = CA.updraft_shaft_column_init(FT)
    for k in eachindex(z)
        state = step(state, FT.((z[k], T[k], Φ[k], K[k], ρ[k], ρa[k], w[k], q_c[k])))
    end
    return CA.updraft_shaft_column_outputs(state)
end

@testset "shaft column reduce: synthetic columns" begin
    for FT in (Float64, Float32)
        z = collect(100.0:200.0:9900.0)            # 50 levels
        T = 300 .- 6.5e-3 .* z                     # freezes near 4.0 km
        q_c = ifelse.(z .>= 1100, 1e-3, 0.0)
        (z_cb, z_d, z_m, T_d, Φ_d, K_d) = fold_shaft(FT, z, T; q_c)
        k_cb = findfirst(>=(1100), z)
        @test z_cb == FT(z[k_cb])
        @test z_d == FT(z[k_cb - 1])
        @test T_d == FT(T[k_cb - 1]) && Φ_d == FT(9.81 * z[k_cb - 1]) && K_d == 1
        k_m = findlast(t -> t >= 273.15, FT.(T))
        @test z_m == FT(z[k_m])
        @test FT(T[k_m]) >= FT(273.15) && FT(T[k_m + 1]) < FT(273.15)
        # Updraft top: the highest active level (all levels active here).
        @test fold_shaft(FT, z, T; q_c)[7] == FT(z[end])
        w_top = ifelse.(z .> 6000, -1.0, 1.0)
        @test fold_shaft(FT, z, T; q_c, w = w_top)[7] == FT(z[findlast(<=(6000), z)])
        @test fold_shaft(FT, z, T; q_c = zeros(length(z)))[7] == FT(-Inf)
        # Detached updraft area aloft does not extend the top.
        w_gap = ifelse.((z .> 6000) .& (z .< 8000), -1.0, 1.0)
        @test fold_shaft(FT, z, T; q_c, w = w_gap)[7] == FT(z[findlast(<=(6000), z)])
        # Depth weight: off (D_min = 0) is 1 with a cloud base, 0 without;
        # a 1 km ramp above D_min.
        g(z_cb, z_top, D) = CA.shaft_depth_weight(FT(z_cb), FT(z_top), FT(D))
        @test g(500, 900, 0) == 1
        @test g(Inf, -Inf, 0) == 0 && g(Inf, -Inf, 3000) == 0
        @test g(500, 3000, 3000) == 0
        @test g(500, 4000, 3000) ≈ FT(0.5)
        @test g(500, 9000, 3000) == 1
        # Cold column: z_m = z_d.
        Tc = 260 .- 6.5e-3 .* z
        out = fold_shaft(FT, z, Tc; q_c)
        @test out[2] == FT(z[k_cb - 1]) && out[3] == out[2]
        # No cloud: no cloud base (Inf), and nothing else is set.
        out = fold_shaft(FT, z, T; q_c = zeros(length(z)))
        @test all(isinf, out[1:3]) && out[4] == 0
        # Cloud base at the first level: z_d = z_cb = first level.
        out = fold_shaft(FT, z, T; q_c = fill(1e-3, length(z)))
        @test out[1] == FT(z[1]) && out[2] == FT(z[1]) && out[4] == FT(T[1])
        @test out[3] == FT(z[k_m])
        # Interrupted warm layer (a cold layer at 2-3 km, warm again above):
        # z_m is the top of the warm layer touching z_d.
        Ti = copy(T)
        Ti[(z .>= 2000) .& (z .< 3000)] .= 270
        out = fold_shaft(FT, z, Ti; q_c)
        @test out[3] == FT(z[findlast(<(2000), z)])
        # The cloud base needs ρa > 10 ρ a_min, w > 0 and q_c > 1e-5 at once.
        ρa = ifelse.(z .< 2100, 1e-5, 0.05)
        @test fold_shaft(FT, z, T; q_c, ρa)[1] == FT(z[findfirst(>=(2100), z)])
        w = ifelse.(z .< 3100, -1.0, 1.0)
        @test fold_shaft(FT, z, T; q_c, w)[1] == FT(z[findfirst(>=(3100), z)])
        q_c2 = ifelse.(z .>= 1100, 5e-6, 0.0)
        @test isinf(fold_shaft(FT, z, T; q_c = q_c2)[1])
        # isbits operator, allocation-free scalar step.
        step = CA.UpdraftShaftColumnStep(FT(1e-4), FT(1e-5), FT(273.15))
        @test isbits(step)
        s0 = CA.updraft_shaft_column_init(FT)
        inp = FT.((100, 290, 981, 1, 1, 0.05, 1, 1e-3))
        allocs(step, state, input) = @allocated step(state, input)
        allocs(step, s0, inp)
        @test allocs(step, s0, inp) == 0
    end
end

@testset "fallout and shaft parameters" begin
    for FT in (Float32, Float64)
        tc = CA.TurbulenceConvectionParameters(FT)
        @test CAP.edmf_updraft_precip_fallout_timescale(tc) == 0
        @test CAP.edmf_updraft_precip_fallout_velocity_weight(tc) == 1
        @test CAP.edmf_updraft_precip_shaft(tc) == 0
        @test CAP.edmf_updraft_precip_shaft_min_depth(tc) == 0
        tc_on = CA.TurbulenceConvectionParameters(
            FT,
            (; edmf_updraft_precip_shaft = FT(1)),
        )
        @test CAP.edmf_updraft_precip_shaft(tc_on) == 1
        for (name, value) in (
            (:edmf_updraft_precip_fallout_timescale, -1),
            (:edmf_updraft_precip_fallout_velocity_weight, -0.1),
            (:edmf_updraft_precip_fallout_velocity_weight, 1.5),
            (:edmf_updraft_precip_shaft, 0.5),
            (:edmf_updraft_precip_shaft, 2),
            (:edmf_updraft_precip_shaft, -1),
            (:edmf_updraft_precip_shaft_min_depth, -1),
        )
            @test_throws ArgumentError CA.TurbulenceConvectionParameters(
                FT,
                NamedTuple{(name,)}((FT(value),)),
            )
        end
    end
    # The TOML path reads the provisional keys.
    toml = CP.create_toml_dict(
        Float64;
        override_file = Dict(
            "edmf_updraft_precip_shaft" =>
                Dict("value" => 1.0, "type" => "float"),
            "edmf_updraft_precip_shaft_min_depth" =>
                Dict("value" => 4000.0, "type" => "float"),
        ),
    )
    tc = CA.TurbulenceConvectionParameters(toml)
    @test CAP.edmf_updraft_precip_shaft(tc) == 1
    @test CAP.edmf_updraft_precip_shaft_min_depth(tc) == 4000
end

@testset "shaft off paths" begin
    # τ = 0: no-op whatever the shaft flag.
    (; Y, p) = generate_test_simulation(precip_config(0.0, 1.0))
    Y = shaft_updraft!(copy(Y), p)
    Yₜ = zero(Y)
    @test isnothing(shaft_tendency!(Yₜ, Y, p))
    @test all(iszero, parent(Yₜ))
    # The shaft cache is allocated only when the shaft is on.
    @test !CA.updraft_precip_shaft_on(p.atmos, p.params)
    @test !any(n -> startswith(string(n), "shaft_"), propertynames(p.precomputed))
    # τ > 0, shaft = 0: the same-level release (grid tendencies exactly 0).
    (; Y, p) = generate_test_simulation(precip_config(300.0, 0.0))
    Y = shaft_updraft!(copy(Y), p)
    Yₜ = zero(Y)
    shaft_tendency!(Yₜ, Y, p)
    for name in (:ρ, :ρe_tot, :ρq_tot, :ρq_rai, :ρq_sno)
        @test all(iszero, parent(getproperty(Yₜ.c, name)))
    end
    @test any(!iszero, parent(Yₜ.c.sgsʲs.:(1).ρa))
    @test !CA.updraft_precip_shaft_on(p.atmos, p.params)
    @test !any(n -> startswith(string(n), "shaft_"), propertynames(p.precomputed))
    # On: allocated by the cache build; never without the parameters.
    (; Y, p) = generate_test_simulation(precip_config(300.0, 1.0))
    @test CA.updraft_precip_shaft_on(p.atmos, p.params)
    @test hasproperty(p.precomputed, :shaft_col)
    @test hasproperty(p.precomputed, :shaft_W)
    @test !hasproperty(CA.precomputed_quantities(Y, p.atmos), :shaft_W)
    @test hasproperty(CA.precomputed_quantities(Y, p.atmos, p.params), :shaft_W)
end

function check_shaft_column(FT_name, rtol)
    τ = 300.0
    (; Y, p) = generate_test_simulation(precip_config(τ, 1.0; FT = FT_name))
    FT = eltype(parent(Y.c))
    pc = p.precomputed
    thp = CAP.thermodynamics_params(p.params)
    T_f = TD.Parameters.T_freeze(thp)
    Y = shaft_updraft!(copy(Y), p)
    Yₜ = zero(Y)
    shaft_tendency!(Yₜ, Y, p)
    @test all(isfinite, parent(Yₜ))
    k = CA.updraft_precip_fallout_rate(p)
    @test k ≈ FT(1 / τ)

    z = column(Fields.coordinate_field(Y.c).z)
    T = column(pc.ᶜT)
    z_cb, z_d, z_m = scalar(pc.shaft_zcb), scalar(pc.shaft_zd), scalar(pc.shaft_zm)
    k_cb = findfirst(>=(1500), z)
    @test z_cb == z[k_cb]
    @test z_d == z[k_cb - 1]
    @test T[k_cb - 1] >= T_f                       # TRMM: warm deposit level
    k_m = findfirst(==(z_m), z)
    @test !isnothing(k_m) && all(T[(k_cb - 1):k_m] .>= T_f) && T[k_m + 1] < T_f

    sgsʲ = Y.c.sgsʲs.:(1)
    sgsʲₜ = Yₜ.c.sgsʲs.:(1)
    ρa, ∂ρa = column(sgsʲ.ρa), column(sgsʲₜ.ρa)
    ∂ρaχ(n) = ρa .* column(getproperty(sgsʲₜ, n)) .+
              column(getproperty(sgsʲ, n)) .* ∂ρa
    q_r, q_s = column(sgsʲ.q_rai), column(sgsʲ.q_sno)
    r = ρa .* k .* q_r                       # β = 0: the full rate
    s = ρa .* k .* q_s
    r[1:(k_cb - 1)] .= 0
    s[1:(k_cb - 1)] .= 0
    m = r .+ s
    scale = maximum(m)
    close(a, b) = maximum(abs, a .- b) <= rtol * scale
    # Updraft: released only at and above the cloud base.
    @test all(iszero, ∂ρa[1:(k_cb - 1)])
    @test close(∂ρa, -m)
    @test close(∂ρaχ(:q_rai), -r)
    @test close(∂ρaχ(:q_sno), -s)
    @test any(>(0), (q_r .+ q_s)[1:(k_cb - 1)])   # loaded below z_cb but kept

    # Grid: environment unchanged at the release levels (away from z_d).
    ∂ρ, ∂ρq_t = column(Yₜ.c.ρ), column(Yₜ.c.ρq_tot)
    ∂ρq_r, ∂ρq_s = column(Yₜ.c.ρq_rai), column(Yₜ.c.ρq_sno)
    away = setdiff(1:length(z), k_cb - 1)
    @test close(∂ρ[away], ∂ρa[away])
    @test close(∂ρq_t[away], ∂ρaχ(:q_tot)[away])
    @test close(∂ρq_r[away], ∂ρaχ(:q_rai)[away])
    @test close(∂ρq_s[away], ∂ρaχ(:q_sno)[away])
    # Deposit: W as rain at z_d (warm), no snow.
    W, R, S, H, E_d =
        map(scalar, (pc.shaft_W, pc.shaft_R, pc.shaft_S, pc.shaft_H, pc.shaft_Ed))
    @test W > 0 && R > 0 && S > 0
    @test abs(W - (R + S)) <= rtol * W
    Δz_w = layer_weight(Y, z_d)
    @test isapprox(∂ρq_s[k_cb - 1] * Δz_w, -s[k_cb - 1] * Δz_w; atol = rtol * W)
    @test isapprox(∂ρq_r[k_cb - 1] * Δz_w, W - r[k_cb - 1] * Δz_w; rtol = 10rtol)
    # Melting-level residual: mostly cooling (melting + warming).
    @test H - E_d < 0
    ∂ρe = column(Yₜ.c.ρe_tot)
    @test any(!iszero, ∂ρe[k_m])
    # Exact column conservation of mass, water and energy.
    @test abs(colint(Yₜ.c.ρ)) <= rtol * W
    @test abs(colint(Yₜ.c.ρq_tot)) <= rtol * W
    E_scale = colint(@. abs(Yₜ.c.ρe_tot))
    @test abs(colint(Yₜ.c.ρe_tot)) <= rtol * E_scale
    @info "shaft column ($FT_name)" W R S H E_d z_cb z_d z_m colint(Yₜ.c.ρ) colint(
        Yₜ.c.ρq_tot,
    ) colint(Yₜ.c.ρe_tot) E_scale
    # Momentum untouched; cloud condensate untouched.
    @test all(iszero, parent(Yₜ.c.uₕ))
    @test all(iszero, parent(Yₜ.f))
    @test all(iszero, parent(Yₜ.c.ρq_lcl)) && all(iszero, parent(Yₜ.c.ρq_icl))
    return (; Y, p)
end

@testset "shaft on a Float64 TRMM column" begin
    (; Y, p) = check_shaft_column("Float64", 1e-12)
    pc = p.precomputed
    # Cold deposit level: the snow stays snow, and the melting residual sits
    # at the deposit level itself (z_m = z_d).
    Yc = copy(Y)
    Yₜ = zero(Yc)
    @. pc.ᶜT = pc.ᶜT - 40           # the reduce reads the grid temperature
    CA.set_updraft_precip_shaft_levels!(Yc, p)
    @test scalar(pc.shaft_zm) == scalar(pc.shaft_zd)
    @test scalar(pc.shaft_Td) < TD.Parameters.T_freeze(CAP.thermodynamics_params(p.params))
    CA.edmfx_updraft_precip_shaft_tendency!(Yₜ, Yc, p, CA.updraft_precip_fallout_rate(p))
    z = column(Fields.coordinate_field(Yc.c).z)
    k_d = findfirst(==(scalar(pc.shaft_zd)), z)
    S = scalar(pc.shaft_S)
    @test S > 0
    Δz_w = layer_weight(Yc, z[k_d])
    # Snow deposited at z_d (no snow is released at z_d itself, below z_cb).
    @test isapprox(column(Yₜ.c.ρq_sno)[k_d] * Δz_w, S; rtol = 1e-10)
    @test abs(colint(Yₜ.c.ρe_tot)) <= 1e-12 * colint(@. abs(Yₜ.c.ρe_tot))
    @test abs(colint(Yₜ.c.ρq_sno) + colint(Yₜ.c.ρq_rai) - colint(Yₜ.c.ρq_tot)) <=
          1e-12 * S
    CA.set_precomputed_quantities!(Yc, p, 0.0)

    # Allocations after warm-up (CPU; a few bytes of @allocated overhead).
    Yₜ = zero(Y)
    shaft_tendency!(Yₜ, Y, p)
    a = @allocated shaft_tendency!(Yₜ, Y, p)
    @info "shaft tendency allocations (bytes)" a
    @test a <= 256

    # Diagnostics: the shaft flux and deposit altitude of the last tendency
    # evaluation, and the unmasked fallout.
    CAD = CA.Diagnostics
    @test CAD.compute_prshaft(Y, p, 0.0) === pc.shaft_W
    @test scalar(Base.materialize(CAD.compute_zshaftd(Y, p, 0.0))) ==
          scalar(pc.shaft_zd)
    k = CA.updraft_precip_fallout_rate(p)
    sgsʲ = Y.c.sgsʲs.:(1)
    fo = column(CAD.compute_edmfprecipfo(Y, p, 0.0))
    @test fo ≈ column(sgsʲ.ρa) .* k .* (column(sgsʲ.q_rai) .+ column(sgsʲ.q_sno))
end

@testset "shaft diagnostics need the shaft" begin
    (; Y, p) = generate_test_simulation(precip_config(300.0, 0.0))
    CAD = CA.Diagnostics
    @test_throws ErrorException CAD.compute_prshaft(Y, p, 0.0)
    @test_throws ErrorException CAD.compute_zshaftd(Y, p, 0.0)
    @test all(isfinite, column(CAD.compute_edmfprecipfo(Y, p, 0.0)))
    (; Y, p) = generate_test_simulation(precip_config(0.0, 0.0))
    @test_throws ErrorException CAD.compute_edmfprecipfo(Y, p, 0.0)
end

@testset "shaft depth gate on the TRMM column" begin
    # The loaded updraft spans 1.5 km to the domain top (> 14 km deep): a
    # 20 km gate removes every release, a 3 km gate none.
    (; Y, p) = generate_test_simulation(precip_config(300.0, 1.0; D_min = 20000.0))
    Y = shaft_updraft!(copy(Y), p)
    Yₜ = zero(Y)
    shaft_tendency!(Yₜ, Y, p)
    @test scalar(p.precomputed.shaft_g) == 0
    @test scalar(p.precomputed.shaft_W) == 0
    @test all(iszero, parent(Yₜ))
    (; Y, p) = generate_test_simulation(precip_config(300.0, 1.0; D_min = 3000.0))
    Y = shaft_updraft!(copy(Y), p)
    Yₜ = zero(Y)
    shaft_tendency!(Yₜ, Y, p)
    @test scalar(p.precomputed.shaft_g) == 1
    @test scalar(p.precomputed.shaft_W) > 0
    @test scalar(p.precomputed.shaft_ztop) > 14000
end

@testset "shaft on a Float32 TRMM column" begin
    check_shaft_column("Float32", 2e-5)
end

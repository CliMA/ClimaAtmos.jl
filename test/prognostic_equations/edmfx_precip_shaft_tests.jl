#=
Tests of the updraft precipitation fallout and shaft (`edmfx_precip_fallout.jl`)
on a 1M TRMM_LBA column (dt 20 s):
- off (`τ = 0`, whatever the shaft flag): no-op, no shaft cache;
- fallout (shaft 0): exact updraft-to-environment exchange with zero grid
  tendency, updraft temperature kept, updraft lighter; a fast updraft keeps its
  precipitation when `β = 1`;
- the build-time check and the parameters;
- the column reduce on synthetic columns;
- shaft (shaft 1) on the column, Float64 and Float32: release only at or above
  the cloud base, deposit at `z_d`, melting residual at `z_m`, exact column
  conservation; the depth gate; the diagnostics.
=#
using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import Thermodynamics as TD
import ClimaCore: Fields, Operators

include("../test_helpers.jl")

function precip_config(τ, shaft; FT = "Float64", β = 0.0, D_min = 0.0)
    toml = joinpath(mktempdir(), "precip_shaft.toml")
    params = (
        fallout_timescale = τ,
        fallout_velocity_weight = β,
        shaft = shaft,
        shaft_min_depth = D_min,
    )
    write(
        toml,
        join(
            "[edmf_updraft_precip_$k]\nvalue = $v\ntype = \"float\"\n" for
            (k, v) in pairs(params)
        ),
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
scalar(f) = Array(parent(f))[1]
has_shaft_cache(p) = any(n -> startswith(string(n), "shaft_"), propertynames(p.precomputed))

# A loaded updraft: 5% area, vertical velocity w, cloud liquid above z_c, rain
# 1 g/kg below 5 km and snow 3 g/kg above.
function load_updraft!(Y, p; w = 0, z_c = 0)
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

tendency!(Yₜ, Y, p) = CA.edmfx_updraft_precip_fallout_tendency!(
    Yₜ, Y, p, zero(eltype(parent(Y.c))), p.atmos.turbconv_model,
    p.atmos.microphysics_model,
)
tendency(Y, p) = (Yₜ = zero(Y); tendency!(Yₜ, Y, p); Yₜ)

# Column integral as `column_integral_definite!` computes it.
function colint(ᶜf)
    out = similar(Fields.level(ᶜf, 1))
    Operators.column_integral_definite!(out, ᶜf)
    return Float64(scalar(out))
end

@testset "off is a no-op" begin
    # τ = 0: nothing, whatever the shaft flag; no shaft cache.
    (; Y, p) = generate_test_simulation(precip_config(0.0, 1.0))
    @test CA.updraft_precip_fallout_rate(p) == 0
    Y = load_updraft!(copy(Y), p)
    Yₜ = zero(Y)
    tc, mp = p.atmos.turbconv_model, p.atmos.microphysics_model
    @test isnothing(CA.edmfx_updraft_precip_fallout_tendency!(Yₜ, Y, p, 0.0, tc, mp))
    @test isnothing(
        CA.edmfx_updraft_precip_fallout_tendency!(Yₜ, Y, p, 0.0, nothing, nothing),
    )
    @test all(iszero, parent(Yₜ))
    @test !CA.updraft_precip_shaft_on(p.atmos, p.params) && !has_shaft_cache(p)
    @test_throws ErrorException CA.Diagnostics.compute_edmfprecipfo(Y, p, 0.0)
end

# Fallout only (τ > 0, shaft 0, β = 1); reused for the build-time check and the
# shaft-off diagnostics.
const τ_fo = 120.0
const sim_fo = generate_test_simulation(precip_config(τ_fo, 0.0; β = 1.0))

@testset "fallout: exact exchange, temperature kept, lighter updraft" begin
    (; p) = sim_fo
    k = CA.updraft_precip_fallout_rate(p)
    @test k == min(1 / τ_fo, 1 / (2 * p.dt)) == 1 / τ_fo
    @test !CA.updraft_precip_shaft_on(p.atmos, p.params) && !has_shaft_cache(p)
    @test_throws ErrorException CA.edmfx_updraft_precip_fallout_tendency!(
        zero(sim_fo.Y), sim_fo.Y, p, 0.0, nothing, nothing,
    )
    Y = load_updraft!(copy(sim_fo.Y), p)   # at rest: velocity factor 1
    Yₜ = tendency(Y, p)
    for name in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno, :uₕ)
        @test all(iszero, parent(getproperty(Yₜ.c, name)))
    end
    @test all(iszero, parent(Yₜ.f))

    sgsʲ, sgsʲₜ = Y.c.sgsʲs.:(1), Yₜ.c.sgsʲs.:(1)
    ρa, ∂ρa = column(sgsʲ.ρa), column(sgsʲₜ.ρa)
    χ(n) = column(getproperty(sgsʲ, n))
    ∂χ(n) = column(getproperty(sgsʲₜ, n))
    ∂ρaχ(n) = ρa .* ∂χ(n) .+ χ(n) .* ∂ρa
    q_r, q_s = χ(:q_rai), χ(:q_sno)
    thp = CAP.thermodynamics_params(p.params)
    Φ, Tʲ = column(p.core.ᶜΦ), column(p.precomputed.ᶜTʲs.:(1))
    e_l, e_i = TD.internal_energy_liquid.(thp, Tʲ), TD.internal_energy_ice.(thp, Tʲ)
    close(a, b) = maximum(abs, a .- b) <= 1e-12 * (maximum(abs, b) + eps())
    @test close(∂ρa, -ρa .* k .* (q_r .+ q_s))
    @test close(∂ρaχ(:q_rai), -ρa .* k .* q_r)
    @test close(∂ρaχ(:q_sno), -ρa .* k .* q_s)
    @test close(∂ρaχ(:q_tot), -ρa .* k .* (q_r .+ q_s))
    @test maximum(abs, ∂ρaχ(:q_lcl)) <= 1e-12 * maximum(abs, ρa .* k .* χ(:q_lcl))
    @test close(∂ρaχ(:mse), -ρa .* k .* (q_r .* (e_l .+ Φ) .+ q_s .* (e_i .+ Φ)))

    # Over a short step the updraft temperature is unchanged to first order
    # and the updraft gets lighter where it was loaded.
    function T_ρ(mse, q_tot, q_lcl, q_icl, q_rai, q_sno)
        q_liq, q_ice = max.(q_lcl, 0) .+ max.(q_rai, 0), max.(q_icl, 0) .+ max.(q_sno, 0)
        q_t = max.(q_liq .+ q_ice, q_tot)
        T = TD.air_temperature.(thp, TD.ph(), mse .- Φ, q_t, q_liq, q_ice)
        return T, TD.air_density.(thp, T, column(p.precomputed.ᶜp), q_t, q_liq, q_ice)
    end
    names = (:mse, :q_tot, :q_lcl, :q_icl, :q_rai, :q_sno)
    T0, ρ0 = T_ρ(map(χ, names)...)
    T1, ρ1 = T_ρ(map(n -> χ(n) .+ 1e-2 .* ∂χ(n), names)...)
    loaded = findall((q_r .+ q_s) .> 0)
    @test maximum(abs, (T1 .- T0)[loaded]) < 1e-6
    @test all(ρ1[loaded] .< ρ0[loaded])

    # β = 1: a fast (20 m/s) updraft carries all of its rain and snow up.
    Y = load_updraft!(copy(sim_fo.Y), p; w = 20.0)
    @test maximum(column(p.precomputed.ᶜwᵣʲs.:(1))) < 20
    @test all(iszero, parent(tendency(Y, p)))
    # The velocity factor 1 − β + β clamp(1 − w/v_t, 0, 1).
    f(β, w, v) = CA.fallout_velocity_factor(β, w, v)
    @test f(1.0, 0.0, 5.0) == 1 && f(1.0, 5.0, 5.0) == 0 && f(1.0, 2.5, 5.0) ≈ 0.5
    @test f(0.0, 20.0, 5.0) == 1 && f(1.0, 1.0, 0.0) == 0
end

@testset "build-time check" begin
    atmos = sim_fo.p.atmos
    tc_on = CAP.turbconv_params(sim_fo.p.params)
    tc_off = CA.TurbulenceConvectionParameters(Float64)
    tc_shaft_only =
        CA.TurbulenceConvectionParameters(Float64, (; edmf_updraft_precip_shaft = 1.0))
    @test isnothing(CA.check_updraft_precip_fallout(atmos, tc_on))
    @test isnothing(CA.check_updraft_precip_fallout(atmos, tc_off))
    @test_logs (:warn,) CA.check_updraft_precip_fallout(atmos, tc_shaft_only)
    no_1m = (;
        turbconv_model = atmos.turbconv_model,
        microphysics_model = CA.EquilibriumMicrophysics0M(),
    )
    not_edmf = (; turbconv_model = nothing, microphysics_model = atmos.microphysics_model)
    @test_throws ErrorException CA.check_updraft_precip_fallout(no_1m, tc_on)
    @test_throws ErrorException CA.check_updraft_precip_fallout(not_edmf, tc_on)
    @test isnothing(CA.check_updraft_precip_fallout(no_1m, tc_off))
end

@testset "parameters" begin
    tc = CA.TurbulenceConvectionParameters(Float64)
    @test CAP.edmf_updraft_precip_fallout_timescale(tc) == 0
    @test CAP.edmf_updraft_precip_fallout_velocity_weight(tc) == 1
    @test CAP.edmf_updraft_precip_shaft(tc) == 0
    @test CAP.edmf_updraft_precip_shaft_min_depth(tc) == 0
    for (name, value) in (
        (:edmf_updraft_precip_fallout_timescale, -1),
        (:edmf_updraft_precip_fallout_velocity_weight, 1.5),
        (:edmf_updraft_precip_shaft, 0.5),
        (:edmf_updraft_precip_shaft, 2),
        (:edmf_updraft_precip_shaft_min_depth, -1),
    )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            Float64,
            NamedTuple{(name,)}((Float64(value),)),
        )
    end
end

@testset "shaft column reduce: synthetic columns" begin
    # Fold the reduce over a column given bottom to top; returns
    # (z_cb, z_d, z_m, T_d, Φ_d, K_d, z_top, ...).
    function fold(z, T, q_c)
        step = CA.UpdraftShaftColumnStep(1e-4, 1e-5, 273.15)
        state = CA.updraft_shaft_column_init(Float64)
        for k in eachindex(z)
            state = step(state, (z[k], T[k], 9.81 * z[k], 1.0, 1.0, 0.05, 1.0, q_c[k]))
        end
        return CA.updraft_shaft_column_outputs(state)
    end
    z = collect(100.0:200.0:9900.0)
    T = 300 .- 6.5e-3 .* z                         # freezes near 4 km
    q_c = ifelse.(z .>= 1100, 1e-3, 0.0)
    k_cb, k_m = findfirst(>=(1100), z), findlast(>=(273.15), T)
    out = fold(z, T, q_c)
    @test out[1] == z[k_cb] && out[2] == z[k_cb - 1] && out[3] == z[k_m]
    @test out[4] == T[k_cb - 1] && out[7] == z[end]
    # Cold column: the melting level is the deposit level.
    out = fold(z, T .- 40, q_c)
    @test out[2] == z[k_cb - 1] && out[3] == out[2]
    # No cloud: no cloud base and no updraft top.
    out = fold(z, T, zero(q_c))
    @test all(isinf, out[1:3]) && out[7] == -Inf
    # Depth weight: a 1 km ramp above D_min.
    @test CA.shaft_depth_weight(500.0, 4000.0, 3000.0) ≈ 0.5
end

function check_shaft_column(FT_name, rtol)
    (; Y, p) = generate_test_simulation(precip_config(300.0, 1.0; FT = FT_name))
    pc = p.precomputed
    T_f = TD.Parameters.T_freeze(CAP.thermodynamics_params(p.params))
    # β = 0: the full rate k, even in a fast updraft.
    Y = load_updraft!(copy(Y), p; w = 20, z_c = 1500)
    Yₜ = tendency(Y, p)
    @test all(isfinite, parent(Yₜ))
    k = CA.updraft_precip_fallout_rate(p)

    z, T = column(Fields.coordinate_field(Y.c).z), column(pc.ᶜT)
    k_cb = findfirst(>=(1500), z)
    k_m = findfirst(==(scalar(pc.shaft_zm)), z)
    @test scalar(pc.shaft_zcb) == z[k_cb] && scalar(pc.shaft_zd) == z[k_cb - 1]
    @test !isnothing(k_m) && all(T[(k_cb - 1):k_m] .>= T_f) && T[k_m + 1] < T_f

    sgsʲ, sgsʲₜ = Y.c.sgsʲs.:(1), Yₜ.c.sgsʲs.:(1)
    ρa, ∂ρa = column(sgsʲ.ρa), column(sgsʲₜ.ρa)
    ∂ρaχ(n) = ρa .* column(getproperty(sgsʲₜ, n)) .+ column(getproperty(sgsʲ, n)) .* ∂ρa
    r = ρa .* k .* column(sgsʲ.q_rai)
    s = ρa .* k .* column(sgsʲ.q_sno)
    r[1:(k_cb - 1)] .= 0
    s[1:(k_cb - 1)] .= 0
    close(a, b) = maximum(abs, a .- b) <= rtol * maximum(r .+ s)
    # Updraft: released only at and above the cloud base (loaded below too).
    @test all(iszero, ∂ρa[1:(k_cb - 1)])
    @test close(∂ρa, -(r .+ s))
    @test close(∂ρaχ(:q_rai), -r) && close(∂ρaχ(:q_sno), -s)

    # Grid: environment unchanged at the release levels (away from z_d).
    away = setdiff(eachindex(z), k_cb - 1)
    for (gname, uname) in
        ((:ρ, nothing), (:ρq_tot, :q_tot), (:ρq_rai, :q_rai), (:ρq_sno, :q_sno))
        ∂u = isnothing(uname) ? ∂ρa : ∂ρaχ(uname)
        @test close(column(getproperty(Yₜ.c, gname))[away], ∂u[away])
    end
    # Deposit: W as rain at the warm z_d; melting residual at z_m.
    W, R, S, H, E_d =
        map(scalar, (pc.shaft_W, pc.shaft_R, pc.shaft_S, pc.shaft_H, pc.shaft_Ed))
    @test W > 0 && R > 0 && S > 0 && abs(W - (R + S)) <= rtol * W
    FT, z_d, ᶜz = eltype(parent(Y.c)), z[k_cb - 1], Fields.coordinate_field(Y.c).z
    Δz_d = colint(@. ifelse(ᶜz == z_d, one(FT), zero(FT)))   # layer depth at z_d
    ∂ρq_r_d = column(Yₜ.c.ρq_rai)[k_cb - 1]
    @test isapprox(∂ρq_r_d * Δz_d, W - r[k_cb - 1] * Δz_d; rtol = 10rtol)
    @test H - E_d < 0 && !iszero(column(Yₜ.c.ρe_tot)[k_m])
    # Exact column conservation of mass, water and energy.
    @test abs(colint(Yₜ.c.ρ)) <= rtol * W
    @test abs(colint(Yₜ.c.ρq_tot)) <= rtol * W
    @test abs(colint(Yₜ.c.ρe_tot)) <= rtol * colint(@. abs(Yₜ.c.ρe_tot))
    # Momentum and cloud condensate untouched.
    @test all(iszero, parent(Yₜ.c.uₕ)) && all(iszero, parent(Yₜ.f))
    @test all(iszero, parent(Yₜ.c.ρq_lcl)) && all(iszero, parent(Yₜ.c.ρq_icl))
    return (; Y, p)
end

@testset "shaft on a Float64 TRMM column, diagnostics" begin
    (; Y, p) = check_shaft_column("Float64", 1e-12)
    pc = p.precomputed
    CAD = CA.Diagnostics
    @test CAD.compute_prshaft(Y, p, 0.0) === pc.shaft_W
    @test scalar(Base.materialize(CAD.compute_zshaftd(Y, p, 0.0))) == scalar(pc.shaft_zd)
    sgsʲ = Y.c.sgsʲs.:(1)
    @test column(CAD.compute_edmfprecipfo(Y, p, 0.0)) ≈
          column(sgsʲ.ρa) .* CA.updraft_precip_fallout_rate(p) .*
          (column(sgsʲ.q_rai) .+ column(sgsʲ.q_sno))
    # Allocations after warm-up (CPU; a few bytes of @allocated overhead).
    Yₜ = tendency(Y, p)
    @test (@allocated tendency!(Yₜ, Y, p)) <= 256
    # Shaft off: the shaft diagnostics error.
    @test_throws ErrorException CAD.compute_prshaft(sim_fo.Y, sim_fo.p, 0.0)
    @test_throws ErrorException CAD.compute_zshaftd(sim_fo.Y, sim_fo.p, 0.0)

    # Cold deposit level (the reduce reads the grid temperature): the snow is
    # deposited as snow at z_d, and the melting residual sits at z_m = z_d.
    @. pc.ᶜT = pc.ᶜT - 40
    Yₜ = tendency(Y, p)
    ᶜz, z_d, S = Fields.coordinate_field(Y.c).z, scalar(pc.shaft_zd), scalar(pc.shaft_S)
    T_f = TD.Parameters.T_freeze(CAP.thermodynamics_params(p.params))
    @test scalar(pc.shaft_zm) == z_d && scalar(pc.shaft_Td) < T_f && S > 0
    Δz_d = colint(@. ifelse(ᶜz == z_d, 1.0, 0.0))
    ∂ρq_s_d = column(Yₜ.c.ρq_sno)[findfirst(==(z_d), column(ᶜz))]
    @test isapprox(∂ρq_s_d * Δz_d, S; rtol = 1e-10)
    @test abs(colint(Yₜ.c.ρe_tot)) <= 1e-12 * colint(@. abs(Yₜ.c.ρe_tot))
    ∂W = colint(Yₜ.c.ρq_sno) + colint(Yₜ.c.ρq_rai) - colint(Yₜ.c.ρq_tot)
    @test abs(∂W) <= 1e-12 * S
end

@testset "shaft on a Float32 TRMM column" begin
    check_shaft_column("Float32", 2e-5)
end

@testset "shaft depth gate" begin
    # The loaded updraft spans 1.5 km to above 14 km: a 20 km gate removes
    # every release, a 3 km gate none.
    for (D_min, g) in ((20000.0, 0), (3000.0, 1))
        (; Y, p) = generate_test_simulation(precip_config(300.0, 1.0; D_min))
        Yₜ = tendency(load_updraft!(copy(Y), p; w = 2, z_c = 1500), p)
        @test scalar(p.precomputed.shaft_g) == g
        if g == 0
            @test scalar(p.precomputed.shaft_W) == 0 && all(iszero, parent(Yₜ))
        else
            @test scalar(p.precomputed.shaft_W) > 0
            @test scalar(p.precomputed.shaft_ztop) > 14000
        end
    end
end

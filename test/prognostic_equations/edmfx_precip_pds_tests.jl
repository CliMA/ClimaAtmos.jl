#=
Tests of the precipitating shaft + diagnostic downdraft (PDS,
`edmf_updraft_precip_shaft = 2`, `edmfx_precip_fallout.jl`):

- parameters: defaults, ranges (validated only in mode 2);
- scalar pieces: level flags, the levels reduce, the wet-bulb deficit, the
  downdraft temperature, the in-shaft density fixed point, the 1M rates
  (signs, melting only above freezing), `isbits` and zero allocations of the
  column operators;
- the downdraft energy for any precipitation-to-downdraft ratio `P/M`: a
  synthetic column with the updraft mass flux at the source from 1e-1 to
  1e-30 (rain, and snow melting in the downdraft), and a TRMM column with a
  near-zero updraft velocity (`P/M ~ 1e5`): finite outputs and a downdraft
  within a few K of the grid (relaxing all the shaft precipitation to the
  cell temperature and giving the downdraft that heat drove it through 0 K);
- on a 1M TRMM_LBA column (Float64 and Float32): exact column conservation
  of `ρ`, `ρq_tot`, `ρe_tot`; `0 ≤ E ≤ W`, `prpdssfc + pdsevap = prshaft`;
  `M ≥ 0`, 0 at the surface and above the source; no evaporation above the
  source with `λ = 0`; the source at the minimum `h` of the surface-anchored
  window; the updraft side identical to the shaft; momentum untouched;
  limits `γ = 0` (no downdraft: sub-cloud evaporation only) and `λ = 1`
  (more evaporation); the PDS keys are inert (bit-identical) in modes 0 and
  1, where the PDS cache is not allocated;
- the diagnostics, and their errors when the PDS is off.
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

function pds_config(;
    FT = "Float64", mode = 2.0, γ = 0.3, λ = 0.0, D_s = 1500.0, pds_keys = true,
)
    toml = joinpath(mktempdir(), "pds.toml")
    kv(n, v) = "\n[$n]\nvalue = $v\ntype = \"float\"\n"
    extra =
        pds_keys ?
        join((
            kv("edmf_pds_downdraft_fraction", γ),
            kv("edmf_pds_exposure", λ),
            kv("edmf_pds_source_depth", D_s),
        )) : ""
    write(
        toml,
        kv("edmf_updraft_precip_fallout_timescale", 300.0) *
        kv("edmf_updraft_precip_fallout_velocity_weight", 0.0) *
        kv("edmf_updraft_precip_shaft", mode) * extra,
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
        job_id = "edmfx_pds_$(FT)_$(mode)_$(γ)_$(λ)_$(pds_keys)",
    )
end

column(f) = vec(Array(parent(Base.materialize(f))))
scalar(f) = Array(parent(f))[1]

# Loaded rising updraft: 5% area,
# w = 2 m/s, cloud liquid above z_c, rain below 5 km, snow above.
function pds_updraft!(Y, p; w = 2, z_c = 800)
    FT = eltype(parent(Y.c))
    ᶜz = Fields.coordinate_field(Y.c).z
    sgsʲ = Y.c.sgsʲs.:(1)
    @. sgsʲ.ρa = FT(0.05) * Y.c.ρ
    @. sgsʲ.q_rai = ifelse(ᶜz < 5000, FT(1e-3), FT(0))
    @. sgsʲ.q_sno = ifelse(ᶜz >= 5000, FT(3e-3), FT(0))
    @. sgsʲ.q_lcl = ifelse(ᶜz >= z_c, FT(5e-4), FT(0))
    @. sgsʲ.q_icl = FT(0)
    @. sgsʲ.q_tot = max(sgsʲ.q_tot, 0) + sgsʲ.q_rai + sgsʲ.q_sno + sgsʲ.q_lcl
    @. Y.c.ρq_rai = Y.c.ρ * ifelse(ᶜz < 4000, FT(2e-4), FT(0))
    @. Y.c.ρq_lcl = Y.c.ρ * ifelse((ᶜz > 2000) & (ᶜz < 5000), FT(1e-4), FT(0))
    ᶠlg = Fields.local_geometry_field(Y.f)
    @. Y.f.sgsʲs.:(1).u₃ = CA.C3(CA.WVec(FT(w)), ᶠlg)
    CA.set_precomputed_quantities!(Y, p, FT(0))
    return Y
end

tend!(Yₜ, Y, p) = CA.edmfx_updraft_precip_fallout_tendency!(
    Yₜ, Y, p, zero(eltype(parent(Y.c))), p.atmos.turbconv_model,
    p.atmos.microphysics_model,
)

function colint(ᶜf)
    out = similar(Fields.level(ᶜf, 1))
    Operators.column_integral_definite!(out, ᶜf)
    return Float64(scalar(out))
end

function run_case(; w = 2, kw...)
    (; Y, p) = generate_test_simulation(pds_config(; kw...))
    Y = pds_updraft!(copy(Y), p; w)
    Yₜ = zero(Y)
    tend!(Yₜ, Y, p)
    return (; Y, p, Yₜ)
end

toml_with(pairs...) = CP.create_toml_dict(
    Float64;
    override_file = Dict(
        n => Dict("value" => v, "type" => "float") for (n, v) in pairs
    ),
)

@testset "PDS parameters" begin
    tc = CA.TurbulenceConvectionParameters(CP.create_toml_dict(Float64))
    @test CAP.edmf_pds_downdraft_fraction(tc) ≈ 0.3
    @test CAP.edmf_pds_source_depth(tc) == 1500
    @test CAP.edmf_pds_downdraft_entrainment(tc) ≈ 2e-4
    @test CAP.edmf_pds_exposure(tc) == 0
    @test CAP.edmf_pds_area_factor(tc) == 1
    @test CAP.edmf_pds_area_min(tc) ≈ 0.01
    @test CAP.edmf_pds_area_max(tc) ≈ 0.3
    on = "edmf_updraft_precip_shaft" => 2.0
    tc2 = CA.TurbulenceConvectionParameters(toml_with(on))
    @test CAP.edmf_updraft_precip_shaft(tc2) == 2
    for bad in (
        "edmf_pds_downdraft_fraction" => 1.5,
        "edmf_pds_source_depth" => 0.0,
        "edmf_pds_downdraft_entrainment" => -1e-4,
        "edmf_pds_exposure" => 1.5,
        "edmf_pds_area_factor" => 0.0,
        "edmf_pds_area_min" => 0.5,          # > area_max 0.3
    )
        @test_throws ArgumentError CA.TurbulenceConvectionParameters(
            toml_with(on, bad),
        )
        # Not validated (inert) unless the PDS is on.
        CA.TurbulenceConvectionParameters(toml_with(bad))
    end
end

@testset "PDS scalar pieces" begin
    for FT in (Float64, Float32)
        (; p) = generate_test_simulation(pds_config(; FT = string(FT)))
        thp = CAP.thermodynamics_params(p.params)
        mp = CAP.microphysics_1m_params(p.params)
        T_f = FT(TD.Parameters.T_freeze(thp))
        # Flags round-trip.
        for bits in Iterators.product(ntuple(_ -> (false, true), 5)...)
            f = FT(sum(b * c for (b, c) in zip(bits, (1, 2, 4, 8, 16))))
            @test CA.pds_flag_bits(f) == bits
        end
        @test CA.pds_level_flag(FT(500), FT(400), FT(300), FT(1500), FT(14)) ==
              FT(CA.PDS_WIN)
        @test CA.pds_level_flag(FT(14), FT(400), FT(300), FT(1500), FT(14)) ==
              FT(CA.PDS_SUB + CA.PDS_FIRST)
        @test CA.pds_level_flag(FT(400), FT(400), FT(300), FT(1500), FT(14)) ==
              FT(CA.PDS_WIN + CA.PDS_CB)
        # Levels reduce: lowest minimum of h in the window, sub-cloud mass,
        # cloud-base area and mass flux.
        z = FT.(100:200:9900)
        h = FT.(3.4e5 .- 4 .* z .+ 1e-3 .* (z .- 4000) .^ 2)   # min near 6 km
        k_cb, k_w, k_d = 8, 12, 7
        st = CA.PDSLevelsStep()
        @test isbits(st)
        s = CA.pds_levels_init(FT)
        for k in eachindex(z)
            fl = CA.pds_level_flag(z[k], z[k_cb], z[k_d], z[k_w], z[1])
            a_k = FT(k == k_cb ? 0.05 : 0.01)
            s = st(s, (z[k], h[k], FT(10), a_k, fl))
        end
        @test s[2] == z[k_cb - 1 + argmin(h[k_cb:k_w])] && s[1] == minimum(h[k_cb:k_w])
        @test s[3] == FT(10 * k_d) && s[4] == FT(0.05)
        s0 = CA.pds_levels_init(FT)
        inp = (z[1], h[1], FT(10), FT(0.05), FT(0))
        alloc_lv(st, s, i) = @allocated st(s, i)
        alloc_lv(st, s0, inp)
        @test alloc_lv(st, s0, inp) == 0
        @test isinf(st(s0, inp)[2])
        # Wet-bulb deficit: 0 when saturated; else the air ends near saturation.
        p0 = FT(9e4)
        q_s = CA.pds_q_sat_liquid(thp, FT(290), p0)
        @test CA.pds_wet_bulb_deficit(thp, FT(290), q_s * FT(1.01), p0) == 0
        Δ = CA.pds_wet_bulb_deficit(thp, FT(290), FT(0.6) * q_s, p0)
        cp = FT(TD.Parameters.cp_d(thp))
        L = FT(TD.Parameters.LH_v0(thp))
        T_w = FT(290) - L * Δ / cp
        @test 0 < Δ < FT(0.4) * q_s
        @test isapprox(FT(0.6) * q_s + Δ, CA.pds_q_sat_liquid(thp, T_w, p0); rtol = 2e-2)
        # Downdraft temperature inverts the enthalpy exactly.
        q = FT(0.012)
        Φ = FT(9.81 * 1200)
        hh = TD.enthalpy(thp, FT(285.3), q) + Φ
        @test isapprox(
            CA.pds_temperature(thp, hh, q, Φ, FT(300)),
            FT(285.3);
            rtol = 10eps(FT),
        )
        # In-shaft density: fixed point of ρq = P/(a_p v_t(ρq)).
        ρ = FT(1.1)
        for (vel, v_0) in (
            ((mp.precip.rain, mp.terminal_velocity.rain), FT(5)),
            ((mp.precip.snow, mp.terminal_velocity.snow), FT(1)),
        )
            P = FT(2e-4)
            x = CA.pds_shaft_density(vel, ρ, P, FT(0.1), v_0)
            v = CA.CM1.terminal_velocity(vel..., ρ, x / ρ)
            @test isapprox(x * FT(0.1) * v, P; rtol = 2e-2)
            @test CA.pds_shaft_density(vel, ρ, FT(0), FT(0.1), v_0) == 0
        end
        # 1M rates: evaporation and sublimation in subsaturated air, none in
        # saturated air; melting only above freezing.
        ρq_r, ρq_s = FT(1e-3), FT(1e-3)
        (e_r, e_s, m) = CA.pds_rates(mp, thp, ρ, FT(285), FT(5e-3), ρq_r, ρq_s)
        @test e_r > 0 && e_s > 0 && m > 0
        (e_r2, _, _) = CA.pds_rates(mp, thp, ρ, FT(285), FT(0.02), ρq_r, ρq_s)
        @test e_r2 == 0
        (_, _, m2) = CA.pds_rates(mp, thp, ρ, T_f - 5, FT(2e-3), ρq_r, ρq_s)
        @test m2 == 0
        # The sweep operator: isbits, zero allocations, inert without
        # precipitation.
        step = CA.PDSColumnStep(thp, mp, FT(0.3), FT(2e-4), FT(0))
        @test isbits(step)
        st0 = CA.pds_column_init(FT)
        inp = (FT(1200), FT(100), ρ, FT(8.8e4), FT(290), FT(0.012), FT(0.012),
            TD.enthalpy(thp, FT(290), FT(0.012)) + FT(9.81 * 1200), FT(9.81 * 1200),
            FT(1), FT(0), FT(0), FT(0.1), FT(CA.PDS_SRC + CA.PDS_WIN), FT(0), FT(0.1))
        alloc_st(st, s, i) = @allocated st(s, i)
        alloc_st(step, st0, inp)
        @test alloc_st(step, st0, inp) == 0
        @test all(iszero, step(st0, inp)[1:7])
        # With precipitation arriving from above: a downdraft starts at the
        # source, E < P, h_d < h.
        G_in = FT(1e-3) * (TD.internal_energy_liquid(thp, FT(289.5)) + FT(9.81 * 1300))
        st1 = Base.setindex(Base.setindex(st0, FT(1e-3), 1), G_in, 3)
        inp_dry = Base.setindex(Base.setindex(inp, FT(0.006), 6), FT(0.006), 7)
        inp_dry = Base.setindex(
            inp_dry, TD.enthalpy(thp, FT(290), FT(0.006)) + FT(9.81 * 1200), 8,
        )
        out = step(st1, inp_dry)
        @test out[4] > 0 && out[4] <= FT(0.3 * 0.1)
        @test 0 < out[1] < FT(1e-3)
        @test out[6] > FT(0.006)
        @test out[10] == 1
    end
end

# Synthetic column for the sweep operator (top down, centers 2950 … 50 m,
# Δz = 100 m): T = T_0 − 6.5 K/km, 70% relative humidity, rain (or snow)
# released above 2 km at 1e-6 kg m⁻³ s⁻¹ (P ≈ 1e-3 kg m⁻² s⁻¹ below),
# source and cloud base at 1450 m, z_d = 1350 m, a_p = 0.05 and the updraft
# mass flux `m_ref` at the source. Returns per level `(T, M, T_d, outputs)`
# with `T_d` the downdraft exit temperature.
function pds_synthetic_sweep(thp, mp, ::Type{FT}; m_ref, T_0 = 290, snow = false) where {FT}
    g = FT(9.81)
    zs = FT.(2950:-100:50)
    Δz = FT(100)
    col = map(zs) do z
        T = FT(T_0) - FT(6.5e-3) * z
        p = FT(1e5) * exp(-z / FT(8000))
        ρ = p / (FT(287) * T)
        q_v = FT(0.7) * CA.pds_q_sat_liquid(thp, T, p)
        (; z, T, p, ρ, q_v, Φ = g * z)
    end
    I_sub = FT(sum(c.ρ * Δz for c in col if c.z <= 1350))
    step = CA.PDSColumnStep(thp, mp, FT(0.3), FT(2e-4), FT(0))
    state = CA.pds_column_init(FT)
    res = map(col) do c
        rel = c.z > 2000 ? FT(1e-6) : FT(0)
        flag =
            CA.pds_level_flag(c.z, FT(1450), FT(1350), FT(1450), FT(50)) +
            (c.z == 1450 ? FT(CA.PDS_SRC) : FT(0))
        h = TD.enthalpy(thp, c.T, c.q_v) + c.Φ
        inp = (c.z, Δz, c.ρ, c.p, c.T, c.q_v, c.q_v, h, c.Φ, FT(0),
            snow ? FT(0) : rel, snow ? rel : FT(0), FT(m_ref), flag,
            c.z == 1350 ? I_sub : FT(0), FT(0.05))
        state = step(state, inp)
        out = CA.pds_column_outputs(state)
        T_d = out[4] > 0 ? CA.pds_temperature(thp, out[5], out[6], c.Φ, c.T) : c.T
        (; T = c.T, M = out[4], T_d, out)
    end
    return res
end

@testset "PDS downdraft energy bounded for any P/M" begin
    for FT in (Float64, Float32)
        (; p) = generate_test_simulation(pds_config(; FT = string(FT)))
        thp = CAP.thermodynamics_params(p.params)
        mp = CAP.microphysics_1m_params(p.params)
        T_f = FT(TD.Parameters.T_freeze(thp))
        m_refs = FT == Float64 ? 10.0 .^ (-1:-1:-12) : 10.0 .^ (-1:-3:-31)
        for (T_0, snow) in ((290, false), (276, true)), m in m_refs
            res = pds_synthetic_sweep(thp, mp, FT; m_ref = m, T_0, snow)
            @test all(r -> all(isfinite, r.out), res)
            dd = filter(r -> r.M > 0, res)
            @test !isempty(dd)
            # The downdraft is wet-bulb cooled and cannot be melted below
            # freezing: a few K from the grid, never the ~(P/M) K of before.
            @test all(r -> abs(r.T_d - r.T) < 15, dd)
            snow && @test all(r -> r.T_d > min(r.T, T_f) - 10, dd)
            @test all(r -> r.out[1] >= 0 && r.out[2] >= 0, res)
        end
        # Ordinary P/M: the downdraft starts colder than the grid
        # (evaporatively cooled toward the wet bulb).
        res = pds_synthetic_sweep(thp, mp, FT; m_ref = 0.1)
        dd = filter(r -> r.M > 0, res)
        @test dd[1].T_d < dd[1].T
        @info "PDS synthetic sweep ($FT), m_ref 0.1" [(r.T, r.T_d, r.M) for r in dd]
    end
end

@testset "PDS keys inert outside mode 2" begin
    a = run_case(; mode = 1.0, pds_keys = false)
    b = run_case(; mode = 1.0, γ = 0.7, λ = 0.5, D_s = 800.0)
    @test parent(a.Yₜ) == parent(b.Yₜ)
    c = run_case(; mode = 0.0, pds_keys = false)
    d = run_case(; mode = 0.0)
    @test parent(c.Yₜ) == parent(d.Yₜ)
    # The PDS cache only in mode 2; the shaft cache in modes 1 and 2.
    pds_fields(p) = filter(
        n -> occursin("pds_", string(n)),
        collect(propertynames(p.precomputed)),
    )
    @test !CA.updraft_precip_pds_on(a.p.atmos, a.p.params)
    @test isempty(pds_fields(a.p)) && isempty(pds_fields(b.p))
    @test hasproperty(a.p.precomputed, :shaft_W)
    @test isempty(pds_fields(c.p))
    @test !hasproperty(c.p.precomputed, :shaft_W)
    e = run_case()
    @test CA.updraft_precip_pds_on(e.p.atmos, e.p.params)
    @test all(
        n -> hasproperty(e.p.precomputed, n),
        (:ᶜpds_lv, :ᶠpds_out, :ᶜpds_st, :pds_col, :pds_E, :shaft_W),
    )
end

function check_pds(FT_name, rtol; w = 2, kw...)
    a = run_case(; FT = FT_name, mode = 1.0, w)
    b = run_case(; FT = FT_name, w, kw...)
    pc = b.p.precomputed
    z = column(Fields.coordinate_field(b.Y.c).z)
    ᶠz = column(Fields.coordinate_field(b.Y.f).z)
    W = Float64(scalar(pc.shaft_W))
    E = Float64(scalar(pc.pds_E))
    Psfc = Float64(scalar(pc.pds_Psfc))
    @test W > 0
    @test W == Float64(scalar(a.p.precomputed.shaft_W)) ||
          isapprox(W, scalar(a.p.precomputed.shaft_W); rtol = 10rtol)
    @test -10rtol * W <= E <= W * (1 + 10rtol)
    @test isapprox(Psfc + E, W; rtol = 10rtol)
    # Exact column conservation of mass, water and energy.
    @test abs(colint(b.Yₜ.c.ρ)) <= rtol * W
    @test abs(colint(b.Yₜ.c.ρq_tot)) <= rtol * W
    E_scale = colint(@. abs(b.Yₜ.c.ρe_tot))
    @test abs(colint(b.Yₜ.c.ρe_tot)) <= rtol * E_scale
    # Rain and snow: the release leaves, the surface residual arrives.
    @test isapprox(colint(b.Yₜ.c.ρq_rai) + colint(b.Yₜ.c.ρq_sno), Psfc - W;
        atol = 10rtol * W)
    # Face fluxes: P ≥ 0, M ≥ 0, M = 0 at the surface and above the source.
    out = Fields.field_values(pc.ᶠpds_out)
    ᶠP = column(@. getindex(pc.ᶠpds_out, 1) + getindex(pc.ᶠpds_out, 2))
    ᶠM = column(@. getindex(pc.ᶠpds_out, 4))
    @test all(>=(-10rtol * W), ᶠP)
    @test all(>=(0), ᶠM)
    @test ᶠM[1] == 0
    z_dd = Float64(scalar(pc.pds_zdd))
    @test all(iszero, ᶠM[ᶠz .> z_dd])
    # The updraft side and momentum are those of the shaft.
    for n in (:ρa, :mse, :q_tot, :q_rai, :q_sno)
        @test column(getproperty(b.Yₜ.c.sgsʲs.:(1), n)) ==
              column(getproperty(a.Yₜ.c.sgsʲs.:(1), n))
    end
    @test parent(b.Yₜ.c.uₕ) == parent(a.Yₜ.c.uₕ)
    @test parent(b.Yₜ.f) == parent(a.Yₜ.f)
    # Per-level evaporation (the diagnostic) is nonnegative and sums to E.
    ᶜE = CA.Diagnostics.compute_pdsevap3d(b.Y, b.p, 0)
    Ek = column(ᶜE)
    @test all(>=(-100rtol * W / 1000), Ek)
    @test isapprox(colint(Base.materialize(ᶜE)), E; atol = 10rtol * W)
    return (; a, b, z, ᶠz, W, E, Psfc, ᶠM, Ek, z_dd)
end

@testset "PDS on a TRMM column (Float64, Float32)" begin
    for (FT_name, rtol) in (("Float64", 1e-12), ("Float32", 2e-5))
        r = check_pds(FT_name, rtol)
        (; b, z, ᶠz, W, E, ᶠM, Ek, z_dd) = r
        pc = b.p.precomputed
        M_zd = Float64(scalar(pc.pds_Mzd))
        z_cb, z_d, z_s =
            map(x -> Float64(scalar(x)), (pc.shaft_zcb, pc.shaft_zd, pc.pds_zs))
        # A downdraft from the minimum h of the surface-anchored window.
        @test M_zd > 0 && 0 < E < W
        z_sfc = ᶠz[1]
        win = findall(zk -> z_cb <= zk <= max(z_cb, z_sfc + 1500), z)
        h = column(
            @. TD.enthalpy(
                CAP.thermodynamics_params(b.p.params), pc.ᶜT,
                max(CA.specific(b.Y.c.ρq_tot - b.Y.c.ρq_rai - b.Y.c.ρq_sno, b.Y.c.ρ), 0),
                max(CA.specific(b.Y.c.ρq_lcl, b.Y.c.ρ), 0),
                max(CA.specific(b.Y.c.ρq_icl, b.Y.c.ρ), 0),
            ) + b.p.core.ᶜΦ
        )
        @test z_s == z[win[argmin(h[win])]]
        @test z_dd < z_s && z_s - z_dd < 1000
        # Mass flux grows by entrainment down to the cloud base and is
        # largest there; λ = 0: no evaporation above the source cell.
        k_s = findfirst(==(z_s), z)
        @test maximum(abs, Ek[(k_s + 1):end]) <= 100rtol * W / 1000
        @test isapprox(maximum(ᶠM), M_zd; rtol = 10rtol)
        @test M_zd <= 0.3 * 2 * 0.05 * maximum(column(b.Y.c.ρ)) * 1.5
        # Sub-cloud layer: the downdraft brings low-MSE, drier air.
        a = r.a
        Δ(n) = column(getproperty(b.Yₜ.c, n)) .- column(getproperty(a.Yₜ.c, n))
        J = column(Fields.local_geometry_field(b.Y.c).J)
        sub = findall(<=(z_d), z)
        @test sum(Δ(:ρq_tot)[sub] .* J[sub]) != 0
        @info "PDS ($FT_name)" W E E / W M_zd z_cb z_d z_s z_dd
    end
end

@testset "PDS limits and options" begin
    rtol = 1e-12
    base = check_pds("Float64", rtol)
    # γ = 0: no downdraft; evaporation only below the cloud base (exposed).
    r0 = check_pds("Float64", rtol; γ = 0.0)
    pc0 = r0.b.p.precomputed
    @test scalar(pc0.pds_Mzd) == 0 && all(iszero, r0.ᶠM)
    z_d0 = Float64(scalar(pc0.shaft_zd))
    @test maximum(abs, r0.Ek[r0.z .> z_d0]) <= 100rtol * r0.W / 1000
    # Exposure λ = 1 above the cloud base: more evaporation.
    r1 = check_pds("Float64", rtol; λ = 1.0)
    @test r1.E > base.E
    # A shallower source window: conservative (checked in `check_pds`), and
    # the source is not higher.
    rd = check_pds("Float64", rtol; D_s = 800.0)
    @test scalar(rd.b.p.precomputed.pds_zs) <= scalar(base.b.p.precomputed.pds_zs)
    @info "PDS limits" base.E r0.E r1.E rd.E rd.z_dd
end

@testset "PDS on a TRMM column with a near-zero updraft velocity (P/M ≫ 1)" begin
    for (FT_name, rtol) in (("Float64", 1e-12), ("Float32", 2e-5))
        r = check_pds(FT_name, rtol; w = 1e-7)
        (; b, ᶠM, W) = r
        pc = b.p.precomputed
        M_zd = Float64(scalar(pc.pds_Mzd))
        @test 0 < M_zd < 1e-6
        @test all(isfinite, parent(b.Yₜ))
        # Downdraft moist static energy within ~15 K × c_p of the grid's.
        ᶜh = Base.materialize(@. getindex(pc.ᶜpds_st, 3))
        ᶠh_g = column(@. CA.ᶠinterp(ᶜh))
        ᶠh_d = column(@. getindex(pc.ᶠpds_out, 5))
        on = findall(>(0), ᶠM)
        @test !isempty(on)
        @test maximum(abs, ᶠh_d[on] .- ᶠh_g[on]) < 15 * 1005 + 2.5e6 * 0.005
        @info "PDS w = 1e-7 ($FT_name)" W M_zd maximum(ᶠM) W / M_zd
    end
end

@testset "PDS tendency allocations (CPU, informational)" begin
    b = run_case()
    Yₜ = zero(b.Y)
    tend!(Yₜ, b.Y, b.p)
    n = @allocated tend!(Yₜ, b.Y, b.p)
    @info "PDS tendency allocations after warm-up" n
    @test n < 10^7
end

@testset "PDS diagnostics" begin
    CAD = CA.Diagnostics
    b = run_case()
    pc = b.p.precomputed
    @test CAD.compute_prpdssfc(b.Y, b.p, 0.0) === pc.pds_Psfc
    @test CAD.compute_pdsevap(b.Y, b.p, 0.0) === pc.pds_E
    @test CAD.compute_pdsddmf(b.Y, b.p, 0.0) === pc.pds_Mzd
    @test CAD.compute_zpdslfs(b.Y, b.p, 0.0) === pc.pds_zdd
    @test all(>=(0), column(CAD.compute_pdsmf(b.Y, b.p, 0.0)))
    # The shaft diagnostics also work in mode 2.
    @test CAD.compute_prshaft(b.Y, b.p, 0.0) === pc.shaft_W
    a = run_case(; mode = 1.0)
    for f in (
        CAD.compute_prpdssfc, CAD.compute_pdsevap, CAD.compute_pdsddmf,
        CAD.compute_zpdslfs, CAD.compute_pdsmf, CAD.compute_pdsevap3d,
    )
        @test_throws ErrorException f(a.Y, a.p, 0.0)
    end
end

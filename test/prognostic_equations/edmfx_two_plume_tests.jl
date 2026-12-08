using Test
using LinearAlgebra
import ClimaComms
ClimaComms.@import_required_backends
import ClimaCore: Fields, Geometry, MatrixFields
import ClimaCore.MatrixFields: @name
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaParams as CP
import ForwardDiff

const FT = Float32

"""
    _build_two_plume_sim(;
        n_updrafts::Int,
        f_root::Real = FT(0),
        entr_inv_length = ...,
        entr_coeff = ...,
        alpha_d = ...,
        c_R = ...,
        R_max = ...,
        dt::String = "60secs",
        t_end::String = "60secs",
        float_type::String = "Float32",
        config_overrides::Dict{String, Any} = Dict{String, Any}(),
        output_dir::String = mktempdir(),
    )

Build a minimal `TRMM_LBA`-like 1-moment `PrognosticEDMFX{N}` single-column
simulation for fast unit testing of multi-plume mechanics.
"""
function _build_two_plume_sim(;
    n_updrafts::Int,
    f_root::Real = FT(0),
    entr_inv_length = n_updrafts == 1 ? FT(0) : FT[1 / 12000, 0],
    entr_coeff = n_updrafts == 1 ? FT(0.1) : FT[0.1, 0.1],
    alpha_d = n_updrafts == 1 ? FT(8) : FT[2, 8],
    c_R = n_updrafts == 1 ? FT(0.2) : FT[0.2, 0.2],
    R_max = n_updrafts == 1 ? FT(1000) : FT[1000, 1000],
    dt::String = "60secs",
    t_end::String = "60secs",
    float_type::String = "Float32",
    config_overrides::Dict{String, Any} = Dict{String, Any}(),
    output_dir::String = mktempdir(),
)
    toml_path = joinpath(output_dir, "override.toml")
    _fmt(x::AbstractVector) = "[" * join(string.(Float64.(x)), ", ") * "]"
    _fmt(x::Real) = string(Float64(x))
    open(toml_path, "w") do io
        println(io, "[EDMF_root_partition_fraction]")
        println(io, "value = ", Float64(f_root))
        println(io, "type = \"float\"")
        println(io, "[entr_inv_length]")
        println(io, "value = ", _fmt(entr_inv_length))
        println(io, "type = \"float\"")
        println(io, "[entr_coeff]")
        println(io, "value = ", _fmt(entr_coeff))
        println(io, "type = \"float\"")
        println(io, "[pressure_normalmode_drag_coeff]")
        println(io, "value = ", _fmt(alpha_d))
        println(io, "type = \"float\"")
        println(io, "[pressure_drag_plume_radius_slope]")
        println(io, "value = ", _fmt(c_R))
        println(io, "type = \"float\"")
        println(io, "[pressure_drag_plume_radius_max]")
        println(io, "value = ", _fmt(R_max))
        println(io, "type = \"float\"")
    end
    config_dict = CA.override_default_config(
        joinpath(
            pkgdir(CA),
            "config",
            "model_configs",
            "prognostic_edmfx_trmm_column.yml",
        ),
    )
    config_dict["FLOAT_TYPE"] = float_type
    config_dict["updraft_number"] = n_updrafts
    config_dict["dt"] = dt
    config_dict["t_end"] = t_end
    config_dict["diagnostics"] = Any[]
    config_dict["output_default_diagnostics"] = false
    config_dict["output_dir"] = output_dir
    config_dict["toml"] = [toml_path]
    merge!(config_dict, config_overrides)
    config = CA.AtmosConfig(config_dict)
    sim = CA.get_simulation(config)
    return sim, config
end

@testset "PrognosticEDMFX{2} Parameters & strict_params" begin
    # Non-positive updraft_number must throw ArgumentError
    @test_throws ArgumentError CA.PrognosticEDMFX{0, false}(FT(1e-5))
    @test_throws ArgumentError CA.PrognosticEDMFX{-1, false}(FT(1e-5))

    # Default scalar parameters stay isbits and preserve n=1 behavior
    p_default = CA.ClimaAtmosParameters(FT)
    tcp_default = CAP.turbconv_params(p_default)
    @test isbitstype(typeof(tcp_default))
    @test CAP.EDMF_root_partition_fraction(tcp_default) === FT(0.5)
    @test CAP.draft_param(CAP.pressure_normalmode_drag_coeff(tcp_default), 1) ===
          CAP.pressure_normalmode_drag_coeff(tcp_default)
    for acc in (
        CAP.pressure_normalmode_drag_coeff,
        CAP.entr_inv_length,
        CAP.entr_coeff,
        CAP.pressure_drag_plume_radius_slope,
        CAP.pressure_drag_plume_radius_max,
    )
        @test acc(tcp_default) isa FT
    end

    # Vector TOML keys produce isbits Tuple fields with single shared DP type
    tmpdir = mktempdir()
    toml_path = joinpath(tmpdir, "vec.toml")
    open(toml_path, "w") do io
        println(io, "[EDMF_root_partition_fraction]")
        println(io, "value = 0.4")
        println(io, "type = \"float\"")
        println(io, "[entr_inv_length]")
        println(io, "value = [8.333333333333333e-5, 0.0]")
        println(io, "type = \"float\"")
        println(io, "[entr_coeff]")
        println(io, "value = [0.1, 0.2]")
        println(io, "type = \"float\"")
        println(io, "[pressure_normalmode_drag_coeff]")
        println(io, "value = [2.0, 8.0]")
        println(io, "type = \"float\"")
        println(io, "[pressure_drag_plume_radius_slope]")
        println(io, "value = [0.2, 0.2]")
        println(io, "type = \"float\"")
        println(io, "[pressure_drag_plume_radius_max]")
        println(io, "value = [1000.0, 1000.0]")
        println(io, "type = \"float\"")
    end
    td = CA.create_toml_dict(FT; override_file = toml_path)
    params_vec = CA.ClimaAtmosParameters(td)
    tcp_vec = CAP.turbconv_params(params_vec)
    @test isbitstype(typeof(tcp_vec))
    @test CAP.EDMF_root_partition_fraction(tcp_vec) ≈ FT(0.4)
    for acc in (
        CAP.pressure_normalmode_drag_coeff,
        CAP.entr_inv_length,
        CAP.entr_coeff,
        CAP.pressure_drag_plume_radius_slope,
        CAP.pressure_drag_plume_radius_max,
    )
        @test acc(tcp_vec) isa NTuple{2, FT}
    end
    @test CAP.draft_param(CAP.pressure_normalmode_drag_coeff(tcp_vec), 1) == FT(2)
    @test CAP.draft_param(CAP.pressure_normalmode_drag_coeff(tcp_vec), 2) == FT(8)
    @test CAP.draft_param(CAP.entr_inv_length(tcp_vec), 1) ≈ FT(1 / 12000)
    @test CAP.draft_param(CAP.entr_inv_length(tcp_vec), 2) == FT(0)
    @test CAP.draft_param(CAP.entr_coeff(tcp_vec), 1) ≈ FT(0.1)
    @test CAP.draft_param(CAP.entr_coeff(tcp_vec), 2) ≈ FT(0.2)

    # Mixed scalar + single vector normalizes all 5 per-draft fields uniformly
    tcp_mixed = CA.TurbulenceConvectionParameters(FT, (; entr_coeff = FT[0.1, 0.2]))
    @test isbitstype(typeof(tcp_mixed))
    for acc in (
        CAP.pressure_normalmode_drag_coeff,
        CAP.entr_inv_length,
        CAP.entr_coeff,
        CAP.pressure_drag_plume_radius_slope,
        CAP.pressure_drag_plume_radius_max,
    )
        @test acc(tcp_mixed) isa NTuple{2, FT}
    end

    # Out-of-range f must throw ArgumentError
    @test_throws ArgumentError CA.TurbulenceConvectionParameters(
        FT,
        (; EDMF_root_partition_fraction = FT(-0.1)),
    )
    @test_throws ArgumentError CA.TurbulenceConvectionParameters(
        FT,
        (; EDMF_root_partition_fraction = FT(1.1)),
    )

    # Empty or conflicting per-draft vectors/tuples must throw ArgumentError
    @test_throws ArgumentError CA.TurbulenceConvectionParameters(
        FT,
        (; entr_coeff = FT[]),
    )
    @test_throws ArgumentError CA.TurbulenceConvectionParameters(
        FT,
        (; entr_coeff = FT[0.1, 0.2], entr_inv_length = FT[1.0f-4, 2.0f-4, 3.0f-4]),
    )
    @test_throws ArgumentError CA.TurbulenceConvectionParameters(
        FT,
        (;
            pressure_normalmode_drag_coeff = (FT(2), FT(4), FT(8)),
            entr_coeff = (FT(0.1), FT(0.2)),
        ),
    )

    # Length mismatch vs updraft_number (short, long, and Tuple) must throw ArgumentError
    @test_throws ArgumentError _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = FT(0.4),
        alpha_d = FT[2],
        entr_inv_length = FT[1 / 12000, 0],
        entr_coeff = FT[0.1, 0.2],
        c_R = FT[0.2, 0.2],
        R_max = FT[1000, 1000],
    )
    @test_throws ArgumentError _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = FT(0.4),
        alpha_d = FT[2, 4, 8],
        entr_inv_length = FT[1 / 12000, 0, 0],
        entr_coeff = FT[0.1, 0.2, 0.3],
        c_R = FT[0.2, 0.2, 0.2],
        R_max = FT[1000, 1000, 1000],
    )
    sim_n2_chk, _ = _build_two_plume_sim(; n_updrafts = 2)
    dp_keys = (
        :pressure_normalmode_drag_coeff,
        :entr_inv_length,
        :entr_coeff,
        :pressure_drag_plume_radius_slope,
        :pressure_drag_plume_radius_max,
    )
    tup3_fields = NamedTuple(
        k => begin
            v = getproperty(tcp_default, k)
            k == :pressure_normalmode_drag_coeff ? (FT(2), FT(4), FT(8)) :
            k in dp_keys ? (v, v, v) : v
        end for k in fieldnames(CAP.TurbulenceConvectionParameters)
    )
    tcp_raw_tup3 = CAP.TurbulenceConvectionParameters{
        FT,
        typeof(tcp_default.entr_param_vec),
        typeof(tcp_default.turb_entr_param_vec),
        typeof(tcp_default.cloud_fraction_param_vec),
        NTuple{3, FT},
    }(;
        tup3_fields...,
    )
    p_raw_tup3 = CAP.ClimaAtmosParameters(;
        NamedTuple(
            k => k == :turbconv_params ? tcp_raw_tup3 : getproperty(p_default, k) for
            k in fieldnames(CAP.ClimaAtmosParameters)
        )...,
    )
    @test_throws ArgumentError CA.build_cache(
        sim_n2_chk.integrator.u,
        sim_n2_chk.integrator.p.atmos,
        p_raw_tup3,
        FT(60),
        sim_n2_chk.start_date,
        nothing,
    )
end

@testset "PrognosticEDMFX{2} 1-step limit test (f ∈ {0, 1} vs n = 1)" begin
    tol = 10 * eps(FT)

    # Limit f = 0: draft 2 (entr_inv_length = 0, α_d = 8) matches the n = 1 run
    # with the same parameters
    sim_n1_m1, _ = _build_two_plume_sim(;
        n_updrafts = 1,
        entr_inv_length = FT(0),
        alpha_d = FT(8),
    )
    sim_n2_f0, _ = _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = FT(0),
        entr_inv_length = FT[1 / 12000, 0],
        alpha_d = FT[2, 8],
    )
    sol_n1_m1 = CA.solve_atmos!(sim_n1_m1)
    sol_n2_f0 = CA.solve_atmos!(sim_n2_f0)
    @test sol_n1_m1.ret_code == :success
    @test sol_n2_f0.ret_code == :success

    Y1 = sim_n1_m1.integrator.u
    Y2 = sim_n2_f0.integrator.u
    qt_scale = maximum(abs, parent(Y1.c.ρq_tot))
    for fname in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
        v1 = parent(getproperty(Y1.c, fname))
        v2 = parent(getproperty(Y2.c, fname))
        # Normalize trace incipient condensates (O(1e-5) at t = 60 s) against
        # total water mass scale so the intentional n>1 zero-area mask at t=0
        # does not inflate an O(1e-10) rounding diff.
        denom =
            fname in (:ρ, :ρe_tot, :ρq_tot) ?
            max(maximum(abs, v1), FT(1e-12)) :
            max(maximum(abs, v1), qt_scale)
        rel_err = maximum(abs.(v2 .- v1)) / denom
        @test rel_err <= tol
    end
    # Inactive draft 1 stays masked at zero area and velocity
    @test maximum(abs, parent(Y2.c.sgsʲs.:(1).ρa)) <= FT(1e-12)
    @test maximum(abs, parent(Y2.f.sgsʲs.:(1).u₃.components.data.:1)) <= FT(1e-12)

    # Limit f = 1: draft 1 (entr_inv_length = 1/12000, α_d = 2) matches the n = 1
    # run with the same parameters
    sim_n1_l12, _ = _build_two_plume_sim(;
        n_updrafts = 1,
        entr_inv_length = FT(1 / 12000),
        alpha_d = FT(2),
    )
    sim_n2_f1, _ = _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = FT(1),
        entr_inv_length = FT[1 / 12000, 0],
        alpha_d = FT[2, 8],
    )
    sol_n1_l12 = CA.solve_atmos!(sim_n1_l12)
    sol_n2_f1 = CA.solve_atmos!(sim_n2_f1)
    @test sol_n1_l12.ret_code == :success
    @test sol_n2_f1.ret_code == :success

    Y1b = sim_n1_l12.integrator.u
    Y2b = sim_n2_f1.integrator.u
    qt_scale_b = maximum(abs, parent(Y1b.c.ρq_tot))
    for fname in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
        v1 = parent(getproperty(Y1b.c, fname))
        v2 = parent(getproperty(Y2b.c, fname))
        denom =
            fname in (:ρ, :ρe_tot, :ρq_tot) ?
            max(maximum(abs, v1), FT(1e-12)) :
            max(maximum(abs, v1), qt_scale_b)
        rel_err = maximum(abs.(v2 .- v1)) / denom
        @test rel_err <= tol
    end
    # Inactive draft 2 stays masked at zero area and velocity
    @test maximum(abs, parent(Y2b.c.sgsʲs.:(2).ρa)) <= FT(1e-12)
    @test maximum(abs, parent(Y2b.f.sgsʲs.:(2).u₃.components.data.:1)) <= FT(1e-12)
end

@testset "PrognosticEDMFX{2} active 2-plume diagnostics & conservation" begin
    sim_n2, _ = _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = FT(0.4),
        entr_inv_length = FT[1 / 12000, 0],
        alpha_d = FT[2, 8],
        dt = "60secs",
        t_end = "600secs",
    )
    sol = CA.solve_atmos!(sim_n2)
    @test sol.ret_code == :success

    Y = sim_n2.integrator.u
    p = sim_n2.integrator.p
    t = sim_n2.integrator.t

    # Both drafts are active and finite
    @test all(isfinite, parent(Y.c.sgsʲs.:(1).ρa))
    @test all(isfinite, parent(Y.c.sgsʲs.:(2).ρa))
    @test maximum(parent(Y.c.sgsʲs.:(1).ρa)) > FT(0)
    @test maximum(parent(Y.c.sgsʲs.:(2).ρa)) > FT(0)

    _diag(name) = Array(
        parent(
            Fields.field_values(
                Base.materialize(
                    CA.Diagnostics.ALL_DIAGNOSTICS[name].compute(Y, p, t),
                ),
            ),
        ),
    )
    # The total updraft area equals the sum of the per-draft areas
    f_tot = _diag("arup")
    @test all(isfinite, f_tot)
    @test isapprox(
        f_tot,
        _diag("arup1") .+ _diag("arup2");
        rtol = FT(1e-6),
        atol = FT(1e-12),
    )
    # The unsuffixed draft state diagnostics describe the first draft
    for (name, name1, name2) in (
        ("waup", "waup1", "waup2"),
        ("taup", "taup1", "taup2"),
        ("husup", "husup1", "husup2"),
        ("clwup", "clwup1", "clwup2"),
        ("cliup", "cliup1", "cliup2"),
    )
        @test _diag(name) == _diag(name1)
        @test all(isfinite, _diag(name2))
    end
    @test maximum(abs, _diag("waup2")) > FT(0)
    @test maximum(abs, _diag("waup1") .- _diag("waup2")) > FT(0)
    @test maximum(abs, _diag("arup1") .- _diag("arup2")) > FT(0)

    # Requesting draft 2 diagnostic on n = 1 must throw
    sim_n1, _ = _build_two_plume_sim(; n_updrafts = 1)
    @test_throws Exception CA.Diagnostics.ALL_DIAGNOSTICS["arup2"].compute(
        sim_n1.integrator.u,
        sim_n1.integrator.p,
        sim_n1.integrator.t,
    )
end

@testset "Joint multi-draft clamping invariants (n = 2, n = 3) & n = 1 bitwise parity" begin
    # 1. Type stability & AD compatibility of scalar helpers
    for T in (Float32, Float64)
        @test @inferred(CA._joint_draft_scale(T(2), T(1), Val(2))) isa T
        @test @inferred(CA._joint_draft_scale(T(0.5), T(1), Val(2))) === one(T)
        @test @inferred(CA._joint_draft_scale(T(0), T(0), Val(3))) === one(T)
        @test @inferred(CA._joint_draft_scale(T(1e-18), T(0), Val(2))) === zero(T)
        @test @inferred(
            CA._ρa_joint_bounds_restoring_rate(T(0.6), T(1), T(1.2), T(1.2), T(1), T(0.9))
        ) isa T
        @test @inferred(
            CA._∂ρa_joint_bounds_restoring_rate_∂ρa(
                T(0.6),
                T(1),
                T(1.2),
                T(1.2),
                T(1),
                T(0.9),
            )
        ) isa T
    end
    d_val = ForwardDiff.Dual(1.5, 1.0)
    s_active = @inferred CA._joint_draft_scale(
        d_val,
        ForwardDiff.Dual(1.0, 0.0),
        Val(2),
    )
    @test s_active isa ForwardDiff.Dual
    @test ForwardDiff.value(s_active) < 1.0
    @test ForwardDiff.partials(s_active, 1) < 0.0
    s_inactive = @inferred CA._joint_draft_scale(
        ForwardDiff.Dual(0.5, 1.0),
        ForwardDiff.Dual(1.0, 0.0),
        Val(2),
    )
    @test s_inactive isa ForwardDiff.Dual
    @test ForwardDiff.value(s_inactive) === 1.0
    @test ForwardDiff.partials(s_inactive, 1) === 0.0
    @test @inferred(
        CA._joint_draft_scale(
            ForwardDiff.Dual(1.5f0, 1.0f0),
            ForwardDiff.Dual(1.0f0, 0.0f0),
            Val(2),
        )
    ) isa ForwardDiff.Dual
    s_small = @inferred CA._joint_draft_scale(FT(1.5e-3), FT(1.0e-3), Val(2))
    @test s_small * FT(1.5e-3) < FT(1.0e-3)
    w1_dual = @inferred CA._root_partition_weight(1, 2, ForwardDiff.Dual(0.4, 1.0))
    w2_dual = @inferred CA._root_partition_weight(2, 2, ForwardDiff.Dual(0.4, 1.0))
    w3_dual = @inferred CA._root_partition_weight(1, 3, ForwardDiff.Dual(0.4, 1.0))
    @test w1_dual isa ForwardDiff.Dual
    @test ForwardDiff.partials(w1_dual, 1) === 1.0
    @test ForwardDiff.partials(w2_dual, 1) === -1.0
    @test ForwardDiff.partials(w3_dual, 1) === 0.0
    @test CA._ρa_joint_bounds_restoring_rate(
        ForwardDiff.Dual(0.6, 1.0),
        ForwardDiff.Dual(1.0, 0.0),
        ForwardDiff.Dual(1.2, 1.0),
        ForwardDiff.Dual(1.2, 1.0),
        ForwardDiff.Dual(1.0, 0.0),
        0.9,
    ) isa ForwardDiff.Dual
    # The Jacobian derivative is the derivative of the term of draft j with
    # respect to its own ρaʲ, the totals including ρaʲ, beyond either bound and
    # inside both.
    for (ρaʲ, ρʲ, a_other, ρa_other, ρ) in (
        (0.3, 1.1, 0.4, 0.45, 1.0),   # area bound active
        (0.3, 0.8, 0.4, 0.45, 1.0),   # mass bound active
        (0.05, 1.0, 0.1, 0.1, 1.0),   # inside both bounds
    )
        rate(x) = CA._ρa_joint_bounds_restoring_rate(
            x, ρʲ, a_other + x / ρʲ, ρa_other + x, ρ, 0.5,
        )
        @test CA._∂ρa_joint_bounds_restoring_rate_∂ρa(
            ρaʲ, ρʲ, a_other + ρaʲ / ρʲ, ρa_other + ρaʲ, ρ, 0.5,
        ) ≈ ForwardDiff.derivative(rate, ρaʲ)
    end

    # 2. Exact bitwise n = 1 parity against the single-draft clamping algorithm
    sim_n1, _ = _build_two_plume_sim(; n_updrafts = 1)
    Y_n1 = deepcopy(sim_n1.integrator.u)
    p_n1 = sim_n1.integrator.p
    t_n1 = sim_n1.integrator.t
    FT_1 = eltype(p_n1.params)
    ϵ_1 = CA.ϵ_numerics(FT_1)
    a_max_1 = CAP.max_area(CAP.turbconv_params(p_n1.params))
    nlev_1 = length(parent(Y_n1.c.ρ))
    # Populate vertically varying adversarial state across all levels
    ρ_arr = parent(Y_n1.c.ρ)
    ρ1_arr = parent(p_n1.precomputed.ᶜρʲs.:(1))
    parent(Y_n1.c.ρq_tot) .= ρ_arr .* FT_1(0.015)
    parent(Y_n1.c.ρq_lcl) .= ρ_arr .* FT_1(0.002)
    parent(Y_n1.c.ρq_icl) .= ρ_arr .* FT_1(0.001)
    parent(Y_n1.c.ρq_rai) .= ρ_arr .* FT_1(0.0005)
    parent(Y_n1.c.ρq_sno) .= ρ_arr .* FT_1(0.0002)
    ρa1 = parent(Y_n1.c.sgsʲs.:(1).ρa)
    for k in 1:nlev_1
        ρa1[k] =
            k % 5 == 1 ? FT_1(-0.1) :
            k % 5 == 2 ? FT_1(0.5) * ϵ_1 :
            k % 5 == 3 ? FT_1(1.3) * a_max_1 * ρ1_arr[k] :
            FT_1(0.4) * ρ1_arr[k]
    end
    parent(Y_n1.c.sgsʲs.:(1).q_tot) .= FT_1(0.08)
    parent(Y_n1.c.sgsʲs.:(1).q_lcl) .= FT_1(0.03)
    parent(Y_n1.c.sgsʲs.:(1).q_icl) .= FT_1(0.02)
    parent(Y_n1.c.sgsʲs.:(1).q_rai) .= FT_1(0.01)
    parent(Y_n1.c.sgsʲs.:(1).q_sno) .= FT_1(-0.001)
    parent(Y_n1.f.sgsʲs.:(1).u₃.components.data.:1) .= FT_1(-2.0)

    # Reference single-draft clamping on Y_ref
    Y_ref = deepcopy(Y_n1)
    let
        Yc = Y_ref.c
        ᶜsgsʲ = Yc.sgsʲs.:(1)
        ᶠu₃ʲ = Y_ref.f.sgsʲs.:(1).u₃
        ᶜρʲ = p_n1.precomputed.ᶜρʲs.:(1)
        ᶜh_tot = p_n1.precomputed.ᶜh_tot
        ᶜK = p_n1.precomputed.ᶜK
        ᶜρa = @. clamp(ᶜsgsʲ.ρa, zero(FT_1), ᶜρʲ * a_max_1)
        @. ᶜsgsʲ.ρa = ᶜρa
        @. ᶠu₃ʲ = ifelse(
            CA.ᶠinterp(ᶜρa) < ϵ_1,
            CA.C3(zero(FT_1)),
            CA.C3(max(ᶠu₃ʲ.components.data.:1, zero(FT_1))),
        )
        ᶜnegligible = @. ᶜρa < ϵ_1
        @. ᶜsgsʲ.mse = ifelse(ᶜnegligible, ᶜh_tot - ᶜK, ᶜsgsʲ.mse)
        ᶜq_totʲ = @. ifelse(
            ᶜnegligible,
            CA.specific(Yc.ρq_tot, Yc.ρ),
            min(max(zero(FT_1), ᶜsgsʲ.q_tot), max(zero(FT_1), Yc.ρq_tot) / ᶜρa),
        )
        @. ᶜsgsʲ.q_tot = ᶜq_totʲ
        for (sym, gsym) in (
            (:q_lcl, :ρq_lcl),
            (:q_icl, :ρq_icl),
            (:q_rai, :ρq_rai),
            (:q_sno, :ρq_sno),
        )
            ᶜχʲ = getproperty(ᶜsgsʲ, sym)
            ᶜρχ = getproperty(Yc, gsym)
            @. ᶜχʲ = ifelse(
                ᶜnegligible,
                CA.specific(ᶜρχ, Yc.ρ),
                min(max(zero(FT_1), ᶜχʲ), max(zero(FT_1), ᶜρχ) / ᶜρa),
            )
        end
        ᶜq_cond = @. ᶜsgsʲ.q_lcl + ᶜsgsʲ.q_icl + ᶜsgsʲ.q_rai + ᶜsgsʲ.q_sno
        ᶜratio = @. CA.condensate_rescale_ratio(ᶜq_cond, ᶜq_totʲ, ϵ_1)
        @. ᶜsgsʲ.q_lcl *= ᶜratio
        @. ᶜsgsʲ.q_icl *= ᶜratio
        @. ᶜsgsʲ.q_rai *= ᶜratio
        @. ᶜsgsʲ.q_sno *= ᶜratio
    end
    CA.enforce_edmf_updraft_constraints!(Y_n1, p_n1, t_n1, p_n1.atmos.turbconv_model)
    for sym in (:ρa, :mse, :q_tot, :q_lcl, :q_icl, :q_rai, :q_sno)
        @test Array(parent(getproperty(Y_n1.c.sgsʲs.:(1), sym))) ==
              Array(parent(getproperty(Y_ref.c.sgsʲs.:(1), sym)))
    end
    @test Array(parent(Y_n1.f.sgsʲs.:(1).u₃.components.data.:1)) ==
          Array(parent(Y_ref.f.sgsʲs.:(1).u₃.components.data.:1))

    # 3. Adversarial multi-draft clamping invariants for n = 2 and n = 3
    for n_up in (2, 3)
        sim_n, _ = _build_two_plume_sim(;
            n_updrafts = n_up,
            f_root = FT(0.25),
            entr_inv_length = fill(FT(1 / 12000), n_up),
            entr_coeff = fill(FT(0.1), n_up),
            alpha_d = collect(FT.(range(2, 8; length = n_up))),
            c_R = fill(FT(0.2), n_up),
            R_max = fill(FT(1000), n_up),
        )
        Y = deepcopy(sim_n.integrator.u)
        p = sim_n.integrator.p
        t = sim_n.integrator.t
        tm = p.atmos.turbconv_model
        ϵ = CA.ϵ_numerics(FT)
        a_max = CAP.max_area(CAP.turbconv_params(p.params))
        ρ_c = Array(parent(Y.c.ρ))
        nlev = length(ρ_c)

        # Build vertically varying adversarial grid-mean and per-draft states:
        # - Case 0: every draft individually <= a_max but Σ aʲ > a_max and Σ ρaʲ χʲ > ρχ
        # - Case 1: draft 1 negligible (0 < ρa¹ < ϵ), remaining drafts oversaturated
        # - Case 2: dense cold draft (ρʲ = 1.25 ρ) where ρaʲ <= ρʲ a_max but ρaʲ > ρ a_max
        # - Case 3: zero condensate (ρq_lcl = 0) and tiny trace condensate (ρq_rai = 1e-18)
        # - Case 4: feasible state (must remain bitwise unchanged)
        # - Case 5: negative ρa, negative u₃, negative condensates, and q_condʲ > q_totʲ
        ρq_tot_v = parent(Y.c.ρq_tot)
        ρq_lcl_v = parent(Y.c.ρq_lcl)
        ρq_icl_v = parent(Y.c.ρq_icl)
        ρq_rai_v = parent(Y.c.ρq_rai)
        ρq_sno_v = parent(Y.c.ρq_sno)
        for k in 1:nlev
            c = mod(k - 1, 6)
            ρk = ρ_c[k]
            ρq_tot_v[k] = ρk * FT(0.012)
            ρq_lcl_v[k] = c == 3 ? FT(0) : ρk * FT(0.002)
            ρq_icl_v[k] = ρk * FT(0.001)
            ρq_rai_v[k] = c == 3 ? FT(1e-18) : ρk * FT(0.0008)
            ρq_sno_v[k] = ρk * FT(0.0004)
            for j in 1:n_up
                ρʲ_arr = parent(p.precomputed.ᶜρʲs.:($j))
                ρʲ_arr[k] = c == 2 ? FT(1.25) * ρk : ρk
                sgsʲ = Y.c.sgsʲs.:($j)
                if c == 0
                    parent(sgsʲ.ρa)[k] = FT(0.7) * ρʲ_arr[k]
                    parent(sgsʲ.q_tot)[k] = FT(0.015) * FT(j)
                    parent(sgsʲ.q_lcl)[k] = FT(0.003) * FT(j)
                    parent(sgsʲ.q_icl)[k] = FT(0.002) * FT(j)
                    parent(sgsʲ.q_rai)[k] = FT(0.002) * FT(j)
                    parent(sgsʲ.q_sno)[k] = FT(0.001) * FT(j)
                elseif c == 1
                    parent(sgsʲ.ρa)[k] = j == 1 ? FT(0.5) * ϵ : FT(0.3) * ρʲ_arr[k]
                    parent(sgsʲ.q_tot)[k] = FT(0.05)
                    parent(sgsʲ.q_lcl)[k] = FT(0.02)
                    parent(sgsʲ.q_icl)[k] = FT(0.01)
                    parent(sgsʲ.q_rai)[k] = FT(0.01)
                    parent(sgsʲ.q_sno)[k] = FT(0.01)
                elseif c == 2
                    parent(sgsʲ.ρa)[k] = FT(0.85) * a_max * ρʲ_arr[k]
                    parent(sgsʲ.q_tot)[k] = FT(0.02)
                    parent(sgsʲ.q_lcl)[k] = FT(0.005)
                    parent(sgsʲ.q_icl)[k] = FT(0.003)
                    parent(sgsʲ.q_rai)[k] = FT(0.003)
                    parent(sgsʲ.q_sno)[k] = FT(0.002)
                elseif c == 3
                    parent(sgsʲ.ρa)[k] = FT(0.2) * ρʲ_arr[k]
                    parent(sgsʲ.q_tot)[k] = FT(0.01)
                    parent(sgsʲ.q_lcl)[k] = FT(1e-3)
                    parent(sgsʲ.q_icl)[k] = FT(1e-4)
                    parent(sgsʲ.q_rai)[k] = FT(1e-10)
                    parent(sgsʲ.q_sno)[k] = FT(1e-4)
                elseif c == 4
                    parent(sgsʲ.ρa)[k] = FT(0.05) * ρʲ_arr[k]
                    parent(sgsʲ.q_tot)[k] = FT(0.01)
                    parent(sgsʲ.q_lcl)[k] = FT(0.001)
                    parent(sgsʲ.q_icl)[k] = FT(0.0005)
                    parent(sgsʲ.q_rai)[k] = FT(0.0002)
                    parent(sgsʲ.q_sno)[k] = FT(0.0001)
                else
                    parent(sgsʲ.ρa)[k] = j == 1 ? FT(-0.2) : FT(0.25) * ρʲ_arr[k]
                    parent(sgsʲ.q_tot)[k] = FT(0.005)
                    parent(sgsʲ.q_lcl)[k] = FT(0.004)
                    parent(sgsʲ.q_icl)[k] = FT(0.004)
                    parent(sgsʲ.q_rai)[k] = FT(-0.001)
                    parent(sgsʲ.q_sno)[k] = FT(0.004)
                end
            end
        end
        for j in 1:n_up
            u3_arr = parent(Y.f.sgsʲs.:($j).u₃.components.data.:1)
            u3_arr .= ifelse.(LinearIndices(u3_arr) .% 2 .== 0, FT(-3.0), FT(5.0))
        end

        # Snapshot feasible level (k = 5, c == 4) to verify bitwise preservation
        k_feas = 5
        feas_before = [
            (
                parent(Y.c.sgsʲs.:($j).ρa)[k_feas],
                parent(Y.c.sgsʲs.:($j).q_tot)[k_feas],
                parent(Y.c.sgsʲs.:($j).q_lcl)[k_feas],
                parent(Y.c.sgsʲs.:($j).q_icl)[k_feas],
                parent(Y.c.sgsʲs.:($j).q_rai)[k_feas],
                parent(Y.c.sgsʲs.:($j).q_sno)[k_feas],
            ) for j in 1:n_up
        ]

        CA.enforce_edmf_updraft_constraints!(Y, p, t, tm)

        # Check all finiteness, non-negativity, and joint conservation
        # invariants
        ρ_c_vec = vec(ρ_c)
        ρa_sum = zeros(FT, nlev)
        a_sum = zeros(FT, nlev)
        for j in 1:n_up
            sgsʲ = Y.c.sgsʲs.:($j)
            ρaʲ = vec(Array(parent(sgsʲ.ρa)))
            ρʲ = vec(Array(parent(p.precomputed.ᶜρʲs.:($j))))
            @test all(isfinite, ρaʲ)
            @test minimum(ρaʲ) >= FT(0)
            @test all(isfinite, Array(parent(Y.f.sgsʲs.:($j).u₃.components.data.:1)))
            @test minimum(Array(parent(Y.f.sgsʲs.:($j).u₃.components.data.:1))) >= FT(0)
            ρa_sum .+= ρaʲ
            a_sum .+= ρaʲ ./ ρʲ
            q_cond_j =
                vec(Array(parent(sgsʲ.q_lcl))) .+ vec(Array(parent(sgsʲ.q_icl))) .+
                vec(Array(parent(sgsʲ.q_rai))) .+ vec(Array(parent(sgsʲ.q_sno)))
            q_tot_j = vec(Array(parent(sgsʲ.q_tot)))
            @test all(isfinite, q_tot_j)
            @test all(isfinite, q_cond_j)
            @test minimum(q_tot_j) >= FT(0)
            @test all(q_cond_j .<= q_tot_j .+ FT(10) * eps(FT) .* max.(q_tot_j, eps(FT)))
        end
        # Joint area & density-area bounds -> ρa⁰ >= 0 and a⁰ >= 1 - a_max
        @test maximum(a_sum) <= a_max + FT(2) * eps(FT)
        @test minimum(ρ_c_vec .- ρa_sum) >= FT(0)
        @test minimum(Array(parent(Base.materialize(@. CA.ρa⁰(Y.c.ρ, Y.c.sgsʲs, tm))))) >=
              FT(0)

        # Joint tracer conservation: ρa⁰ χ⁰ = ρχ - Σⱼ ρaʲ χʲ >= 0 STRICTLY for
        # every species
        for (sym, gsym) in (
            (:q_tot, :ρq_tot),
            (:q_lcl, :ρq_lcl),
            (:q_icl, :ρq_icl),
            (:q_rai, :ρq_rai),
            (:q_sno, :ρq_sno),
        )
            gs_arr = vec(Array(parent(getproperty(Y.c, gsym))))
            up_sum = zeros(FT, nlev)
            for j in 1:n_up
                χʲ = vec(Array(parent(getproperty(Y.c.sgsʲs.:($j), sym))))
                @test all(isfinite, χʲ)
                @test minimum(χʲ) >= FT(0)
                up_sum .+= vec(Array(parent(Y.c.sgsʲs.:($j).ρa))) .* χʲ
            end
            @test minimum(gs_arr .- up_sum) >= FT(0)
        end

        # Proportionality preserved under joint rescaling on Case 0 (k = 1)
        @test Array(parent(Y.c.sgsʲs.:(1).ρa))[1] ≈ Array(parent(Y.c.sgsʲs.:(2).ρa))[1] rtol =
            FT(1e-5)
        @test Array(parent(Y.c.sgsʲs.:(2).q_tot))[1] ≈
              FT(2) * Array(parent(Y.c.sgsʲs.:(1).q_tot))[1] rtol = FT(1e-5)

        # Feasible state at k = 5 stays bitwise untouched
        for j in 1:n_up
            @test parent(Y.c.sgsʲs.:($j).ρa)[k_feas] === feas_before[j][1]
            @test parent(Y.c.sgsʲs.:($j).q_tot)[k_feas] === feas_before[j][2]
            @test parent(Y.c.sgsʲs.:($j).q_lcl)[k_feas] === feas_before[j][3]
            @test parent(Y.c.sgsʲs.:($j).q_icl)[k_feas] === feas_before[j][4]
            @test parent(Y.c.sgsʲs.:($j).q_rai)[k_feas] === feas_before[j][5]
            @test parent(Y.c.sgsʲs.:($j).q_sno)[k_feas] === feas_before[j][6]
        end

        # Zero-allocation CPU sentinel for enforce_edmf_updraft_constraints!
        if Base.JLOptions().check_bounds != 1
            @noinline _alloc_clamp!(Y_, p_, t_, tm_) =
                @allocated CA.enforce_edmf_updraft_constraints!(Y_, p_, t_, tm_)
            _alloc_clamp!(Y, p, t, tm) # warmup
            @test _alloc_clamp!(Y, p, t, tm) == 0
        end
    end
end

@testset "PrognosticEDMFX{2} multi-draft sedimentation residual, PiGroups, & 0-B alloc sentinels" begin
    sim_n2, _ = _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = FT(0.25),
        entr_inv_length = FT[1 / 10000, 1 / 24000],
        alpha_d = FT[2, 8],
        dt = "60secs",
        t_end = "60secs",
    )
    Y = sim_n2.integrator.u
    p = sim_n2.integrator.p
    t = sim_n2.integrator.t
    Yₜ = similar(Y)
    tm = p.atmos.turbconv_model

    # Multi-draft sedimentation residual test: When draft 1 and draft 2 each
    # carry 0.6 * w_gs * ρq_rai, their combined flux exceeds the grid-mean flux
    # (1.2x), so the true environment flux ρ⁰w⁰q⁰ must be 0 (not 0.4 * w_gs *
    # ρq_rai / (1 - a¹) as with single-draft subtraction).
    Y_sed = deepcopy(Y)
    parent(Y_sed.c.ρq_rai) .= parent(Y_sed.c.ρ) .* FT(1e-3)
    parent(p.precomputed.ᶜwᵣ) .= FT(4)
    for j in 1:2
        parent(Y_sed.c.sgsʲs.:($j).ρa) .= parent(Y_sed.c.ρ) .* FT(0.2)
        parent(Y_sed.c.sgsʲs.:($j).q_rai) .= FT(3e-3) # ρaʲ q_raiʲ = 0.6e-3 ρ -> sum = 1.2e-3 ρ > ρq_rai
        parent(p.precomputed.ᶜwᵣʲs.:($j)) .= FT(4)
    end
    CA.foreach_updraft_sedimentation(Y_sed, p, 1) do _, name, _, _, _, _, ᶜρ⁰w⁰χ⁰
        if name == CA.MatrixFields.@name(q_rai)
            @test maximum(abs, Array(parent(Base.materialize(ᶜρ⁰w⁰χ⁰)))) == FT(0)
        end
    end

    # Surface SGS precip energy flux scratch-alias test (n = 2): Matches
    # surface_temp.jl:167 where dest aliases p.scratch.ᶠtemp_field_level.
    # Verifies exact equality against a fresh separate dest_ref with nonzero
    # q_lcl/q_rai, wₗ/wᵣ, and distinct subdomain temperatures across both
    # drafts, plus 0 B CPU allocation.
    Y_sfc = deepcopy(Y)
    parent(Y_sfc.c.ρq_lcl) .= parent(Y_sfc.c.ρ) .* FT(4e-4)
    parent(Y_sfc.c.ρq_rai) .= parent(Y_sfc.c.ρ) .* FT(8e-4)
    parent(p.precomputed.ᶜwₗ) .= FT(0.2)
    parent(p.precomputed.ᶜwᵣ) .= FT(3.5)
    parent(p.precomputed.ᶜT⁰) .-= FT(1)
    for j in 1:2
        parent(Y_sfc.c.sgsʲs.:($j).ρa) .= parent(Y_sfc.c.ρ) .* FT(0.15)
        parent(Y_sfc.c.sgsʲs.:($j).q_lcl) .= FT(6e-4)
        parent(Y_sfc.c.sgsʲs.:($j).q_rai) .= FT(1.2e-3)
        parent(p.precomputed.ᶜwₗʲs.:($j)) .= FT(0.25)
        parent(p.precomputed.ᶜwᵣʲs.:($j)) .= FT(4.0)
        parent(p.precomputed.ᶜTʲs.:($j)) .+= FT(3 - j)
    end
    sfc_space = axes(Fields.level(Y_sfc.f, Fields.half))
    sfc_lev = f -> Fields.Field(
        Fields.field_values(Fields.level(f, 1)),
        sfc_space,
    )
    ᶜJ = Fields.local_geometry_field(axes(Y_sfc.c)).J
    ᶠJ = Fields.local_geometry_field(axes(Y_sfc.f)).J
    J_ratio = @. CA.lazy($(sfc_lev(ᶜJ)) / $(Fields.level(ᶠJ, Fields.half)))
    int_uvw = @. CA.lazy(Geometry.UVWVector($(sfc_lev(p.precomputed.ᶜu))))
    gm_sfc = (;
        sfc_lev,
        J_ratio,
        int_T = sfc_lev(p.precomputed.ᶜT),
        int_uvw,
        int_ρq_lcl = sfc_lev(Y_sfc.c.ρq_lcl),
        int_ρq_icl = sfc_lev(Y_sfc.c.ρq_icl),
        int_ρq_rai = sfc_lev(Y_sfc.c.ρq_rai),
        int_ρq_sno = sfc_lev(Y_sfc.c.ρq_sno),
        sfc_wₗ = sfc_lev(p.precomputed.ᶜwₗ),
        sfc_wᵢ = sfc_lev(p.precomputed.ᶜwᵢ),
        sfc_wᵣ = sfc_lev(p.precomputed.ᶜwᵣ),
        sfc_wₛ = sfc_lev(p.precomputed.ᶜwₛ),
    )
    dest_alias = Fields.Field(
        Fields.field_values(p.scratch.ᶠtemp_field_level),
        sfc_space,
    )
    dest_ref = Fields.Field(FT, sfc_space)
    CA.set_sfc_sgs_precip_energy_flux!(dest_alias, Y_sfc, p, tm, gm_sfc)
    CA.set_sfc_sgs_precip_energy_flux!(dest_ref, Y_sfc, p, tm, gm_sfc)
    @test all(isfinite, Array(parent(dest_alias)))
    @test Array(parent(dest_alias)) == Array(parent(dest_ref))
    @test maximum(abs, Array(parent(dest_alias))) > FT(0)
    if Base.JLOptions().check_bounds != 1
        @noinline _alloc_sfc_sgs_precip!(d_, Y_, p_, tm_, gm_) =
            @allocated CA.set_sfc_sgs_precip_energy_flux!(d_, Y_, p_, tm_, gm_)
        _alloc_sfc_sgs_precip!(dest_alias, Y_sfc, p, tm, gm_sfc)
        @test _alloc_sfc_sgs_precip!(dest_alias, Y_sfc, p, tm, gm_sfc) == 0
    end
    CA.set_precomputed_quantities!(Y, p, t)

    # Zero-allocation CPU sentinels on n = 2 hot-path kernels
    if Base.JLOptions().check_bounds != 1
        @noinline _alloc_vadv!(Yₜ_, Y_, p_, t_, tm_) =
            @allocated CA.edmfx_sgs_vertical_advection_tendency!(Yₜ_, Y_, p_, t_, tm_)
        @noinline _alloc_ρa!(Yₜ_, Y_, p_, t_, tm_) =
            @allocated CA.sgs_ρa_implicit_tendency!(Yₜ_, Y_, p_, t_, tm_)
        @noinline _alloc_u3!(Yₜ_, Y_, p_, t_, tm_) =
            @allocated CA.sgs_u₃_implicit_tendency!(Yₜ_, Y_, p_, t_, tm_)
        @noinline _alloc_pred_ρa!(Y_, p_, dtγ_) =
            @allocated CA.predict_sgs_ρa!(Y_, p_, dtγ_)
        @noinline _alloc_pred_u3!(Y_, p_, dtγ_) =
            @allocated CA.predict_sgs_u₃!(Y_, p_, dtγ_)
        @noinline _alloc_draft_closures!(Y_, p_) =
            @allocated CA.set_prognostic_edmf_draft_closures!(Y_, p_)
        @noinline _alloc_water_adv!(Yₜ_, Y_, p_, t_) =
            @allocated CA.vertical_advection_of_water_tendency!(Yₜ_, Y_, p_, t_)
        @noinline _alloc_sgs_mf!(Yₜ_, Y_, p_, t_, tm_) =
            @allocated CA.edmfx_sgs_mass_flux_tendency!(Yₜ_, Y_, p_, t_, tm_)

        Y_tmp = deepcopy(Y)
        fill!(Yₜ, FT(0))
        _alloc_vadv!(Yₜ, Y, p, t, tm)
        @test _alloc_vadv!(Yₜ, Y, p, t, tm) == 0
        _alloc_ρa!(Yₜ, Y, p, t, tm)
        @test _alloc_ρa!(Yₜ, Y, p, t, tm) == 0
        _alloc_u3!(Yₜ, Y, p, t, tm)
        @test _alloc_u3!(Yₜ, Y, p, t, tm) == 0
        _alloc_pred_ρa!(Y_tmp, p, FT(60))
        @test _alloc_pred_ρa!(Y_tmp, p, FT(60)) == 0
        _alloc_pred_u3!(Y_tmp, p, FT(60))
        @test _alloc_pred_u3!(Y_tmp, p, FT(60)) == 0
        _alloc_draft_closures!(Y, p)
        @test _alloc_draft_closures!(Y, p) == 0
        _alloc_water_adv!(Yₜ, Y, p, t)
        @test _alloc_water_adv!(Yₜ, Y, p, t) == 0
        _alloc_sgs_mf!(Yₜ, Y, p, t, tm)
        @test _alloc_sgs_mf!(Yₜ, Y, p, t, tm) == 0

        # Jacobian sub-updaters, full update/invert, and per-draft diagnostics
        J_n2 = sim_n2.integrator.sol.prob.f.T_imp!.jac_prototype
        mat_n2 = J_n2.cache.matrix
        diff_flag = J_n2.cache.derivative_flags.diffusion_flag
        dtγ_n2 = FT(p.dtγ)
        R_n2 = similar(Y)
        ΔY_n2 = similar(Y)
        CA.implicit_tendency!(R_n2, Y, p, t)
        @noinline _alloc_jac_vel!(Y_, p_, dtγ_) =
            @allocated CA.fill_jacobian_updraft_velocity!(Y_, p_, dtγ_)
        @noinline _alloc_jac_sadv!(m_, Y_, p_, dtγ_) =
            @allocated CA.update_sgs_advection_jacobian!(m_, Y_, p_, dtγ_)
        @noinline _alloc_jac_sdiff!(m_, Y_, p_, dtγ_, df_) =
            @allocated CA.update_sgs_diffusion_and_entr_detr_jacobian!(
                m_,
                Y_,
                p_,
                dtγ_,
                df_,
            )
        @noinline _alloc_jac_sbc!(m_, Y_, p_, dtγ_) =
            @allocated CA.update_sgs_boundary_condition_jacobian!(m_, Y_, p_, dtγ_)
        @noinline _alloc_jac_smf!(m_, Y_, p_, dtγ_) =
            @allocated CA.update_sgs_massflux_jacobian!(m_, Y_, p_, dtγ_)
        @noinline _alloc_jac_u3ra!(m_, Y_, p_, dtγ_) =
            @allocated CA.update_sgs_u₃_and_ρa_jacobian!(m_, Y_, p_, dtγ_)
        @noinline _alloc_jac_impmp!(m_, Y_, p_, dtγ_) =
            @allocated CA.update_implicit_microphysics_jacobian!(m_, Y_, p_, dtγ_)
        @noinline _alloc_jac_upd!(J_, Y_, p_, dtγ_, t_) =
            @allocated CA.update_jacobian!(J_, Y_, p_, dtγ_, t_)
        @noinline _alloc_jac_inv!(J_, ΔY_, R_) =
            @allocated LinearAlgebra.ldiv!(ΔY_, J_, R_)
        CA.update_jacobian!(J_n2, Y, p, dtγ_n2, t)
        _alloc_jac_vel!(Y, p, dtγ_n2)
        @test _alloc_jac_vel!(Y, p, dtγ_n2) == 0
        _alloc_jac_sadv!(mat_n2, Y, p, dtγ_n2)
        @test _alloc_jac_sadv!(mat_n2, Y, p, dtγ_n2) == 0
        _alloc_jac_sdiff!(mat_n2, Y, p, dtγ_n2, diff_flag)
        @test _alloc_jac_sdiff!(mat_n2, Y, p, dtγ_n2, diff_flag) == 0
        _alloc_jac_sbc!(mat_n2, Y, p, dtγ_n2)
        @test _alloc_jac_sbc!(mat_n2, Y, p, dtγ_n2) == 0
        _alloc_jac_smf!(mat_n2, Y, p, dtγ_n2)
        @test _alloc_jac_smf!(mat_n2, Y, p, dtγ_n2) == 0
        _alloc_jac_u3ra!(mat_n2, Y, p, dtγ_n2)
        @test _alloc_jac_u3ra!(mat_n2, Y, p, dtγ_n2) == 0
        _alloc_jac_impmp!(mat_n2, Y, p, dtγ_n2)
        @test _alloc_jac_impmp!(mat_n2, Y, p, dtγ_n2) == 0
        _alloc_jac_upd!(J_n2, Y, p, dtγ_n2, t)
        @test _alloc_jac_upd!(J_n2, Y, p, dtγ_n2, t) == 0
        _alloc_jac_inv!(J_n2, ΔY_n2, R_n2)
        @test _alloc_jac_inv!(J_n2, ΔY_n2, R_n2) == 0

        dest_diag = similar(Y.c.ρ)
        @noinline _alloc_diag!(d_, cfn, Y_, p_, t_) =
            @allocated copyto!(d_, cfn(Y_, p_, t_))
        for dname in (
            "arup1",
            "arup2",
            "waup1",
            "waup2",
            "taup1",
            "taup2",
            "husup1",
            "husup2",
            "clwup1",
            "clwup2",
            "cliup1",
            "cliup2",
        )
            cfn = CA.Diagnostics.ALL_DIAGNOSTICS[dname].compute
            _alloc_diag!(dest_diag, cfn, Y, p, t)
            @test _alloc_diag!(dest_diag, cfn, Y, p, t) == 0
        end
    end

    # Entrainment velocity scale arity & sensitivity check (PiGroups vs InvZ)
    let
        tp = CAP.thermodynamics_params(p.params)
        tcp = CAP.turbconv_params(p.params)
        pi_rate_a = @inferred CA.entrainment_velocity_scale(
            tp,
            tcp,
            FT(1000),
            FT(0),
            FT(90000),
            FT(1.0),
            FT(0.1),
            FT(4.0),
            FT(0.9),
            FT(0.02),
            FT(-0.2),
            FT(0.85),
            FT(0.0),
            FT(0.5),
            CA.PiGroupsEntrainment(),
            FT(1 / 12000),
            FT(0.1),
        )
        pi_rate_b = CA.entrainment_velocity_scale(
            tp,
            tcp,
            FT(1000),
            FT(0),
            FT(90000),
            FT(1.0),
            FT(0.1),
            FT(4.0),
            FT(0.9),
            FT(0.02),
            FT(-0.2),
            FT(0.85),
            FT(0.0),
            FT(0.5),
            CA.PiGroupsEntrainment(),
            FT(1 / 4000),
            FT(0.5),
        )
        @test isfinite(pi_rate_a)
        @test pi_rate_a === pi_rate_b
        invz_a = @inferred CA.entrainment_velocity_scale(
            tp,
            tcp,
            FT(1000),
            FT(0),
            FT(90000),
            FT(1.0),
            FT(0.1),
            FT(4.0),
            FT(0.9),
            FT(0.02),
            FT(-0.2),
            FT(0.85),
            FT(0.0),
            FT(0.5),
            CA.InvZEntrainment(),
            FT(1 / 12000),
            FT(0.1),
        )
        invz_b = CA.entrainment_velocity_scale(
            tp,
            tcp,
            FT(1000),
            FT(0),
            FT(90000),
            FT(1.0),
            FT(0.1),
            FT(4.0),
            FT(0.9),
            FT(0.02),
            FT(-0.2),
            FT(0.85),
            FT(0.0),
            FT(0.5),
            CA.InvZEntrainment(),
            FT(1 / 4000),
            FT(0.5),
        )
        @test isfinite(invz_a) && isfinite(invz_b)
        @test invz_b > invz_a
    end
end

@testset "PrognosticEDMFX{2} Jacobian FD accuracy, AutoSparse coloring, & permutation symmetry" begin
    _col_vec(f) = vec(Array(parent(Base.materialize(f))))
    function _dense_block(block)
        B = MatrixFields.column_field2array(Base.materialize(block))
        (data, l, u) = (getfield(B, :data), getfield(B, :l), getfield(B, :u))
        A = zeros(size(B))
        for i in axes(B, 1), j in axes(B, 2)
            -l <= j - i <= u || continue
            x = data[u + i - j + 1, j]
            A[i, j] = x isa Number ? x : x[1]
        end
        return A
    end
    function _fd_blocks(
        tend_fn!,
        Y,
        p,
        t,
        dtγ,
        row_names,
        col_name;
        refresh_imp = true,
    )
        function _eval_t(Y′)
            refresh_imp && CA.set_implicit_precomputed_quantities!(Y′, p, t)
            Yₜ = similar(Y′)
            Yₜ .= 0
            tend_fn!(Yₜ, Y′, p, t)
            return Yₜ
        end
        x = parent(MatrixFields.get_field(Y, col_name))
        ε = 1e-6 * max(maximum(abs, x), 1e-4)
        cols = map(eachindex(x)) do k
            Y⁺ = copy(Y)
            Y⁻ = copy(Y)
            parent(MatrixFields.get_field(Y⁺, col_name))[k] += ε
            parent(MatrixFields.get_field(Y⁻, col_name))[k] -= ε
            (_eval_t(Y⁺) .- _eval_t(Y⁻)) ./ (2ε)
        end
        refresh_imp && CA.set_implicit_precomputed_quantities!(Y, p, t)
        return map(row_names) do rn
            fd = dtγ .* hcat((_col_vec(MatrixFields.get_field(c, rn)) for c in cols)...)
            rn == col_name ? fd - I : fd
        end
    end

    # Use Float64 on a compact column for accurate central finite differences.
    # With first-order upwinding, the mass-flux Jacobian linearizes the residual
    # reconstruction exactly; higher-order schemes are linearized as first order.
    sim_fd, _ = _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = 0.4,
        entr_inv_length = [1 / 12000, 1 / 24000],
        entr_coeff = [0.1, 0.2],
        alpha_d = [2.0, 8.0],
        c_R = [0.2, 0.2],
        R_max = [1000.0, 1000.0],
        float_type = "Float64",
        config_overrides = Dict{String, Any}(
            "z_elem" => 15,
            "z_stretch" => false,
            "implicit_microphysics" => true,
            "grid_mean_upwinding" => "first_order",
            "edmfx_upwinding" => "first_order",
        ),
    )
    Y64 = sim_fd.integrator.u
    p64 = sim_fd.integrator.p
    t64 = sim_fd.integrator.t
    dtγ64 = Float64(p64.dtγ)
    ᶜz64 = Fields.coordinate_field(Y64.c).z
    ᶠz64 = Fields.coordinate_field(Y64.f).z
    ᶠlg64 = Fields.local_geometry_field(Y64.f)
    z_top64 = maximum(Array(parent(ᶠz64)))

    function _populate_distinct_n2!(Y, p, t)
        @. Y.c.ρq_lcl = Y.c.ρ * 8e-4 * sin(π * ᶜz64 / z_top64)
        @. Y.c.ρq_icl = Y.c.ρ * 3e-4 * sin(π * ᶜz64 / z_top64)
        @. Y.c.ρq_rai = Y.c.ρ * 5e-4 * sin(π * ᶜz64 / z_top64)
        @. Y.c.ρq_sno = Y.c.ρ * 2e-4 * sin(π * ᶜz64 / z_top64)
        @. Y.c.ρq_tot += Y.c.ρq_lcl + Y.c.ρq_icl + Y.c.ρq_rai + Y.c.ρq_sno
        s1, s2 = Y.c.sgsʲs.:(1), Y.c.sgsʲs.:(2)
        @. s1.ρa = Y.c.ρ * 0.08 * (1 + 0.3 * sin(π * ᶜz64 / z_top64))
        @. s2.ρa = Y.c.ρ * 0.22 * (1 + 0.2 * cos(π * ᶜz64 / z_top64))
        @. Y.f.sgsʲs.:(1).u₃ =
            CA.C3(CA.WVec(6.0 * sin(π * ᶠz64 / z_top64)^0.7), ᶠlg64)
        @. Y.f.sgsʲs.:(2).u₃ =
            CA.C3(CA.WVec(0.4 * sin(π * ᶠz64 / z_top64)^0.7), ᶠlg64)
        @. s1.mse += 1800.0 * (1 + ᶜz64 / z_top64)
        @. s2.mse -= 250.0 * (1 + ᶜz64 / z_top64)
        @. s1.q_tot += 2.5e-3
        @. s2.q_tot -= 3.0e-4
        @. s1.q_lcl = 1.5e-3 * sin(π * ᶜz64 / z_top64)
        @. s2.q_lcl = 1.0e-4 * sin(π * ᶜz64 / z_top64)
        @. s1.q_icl = 5e-4 * sin(π * ᶜz64 / z_top64)
        @. s2.q_icl = 5e-5 * sin(π * ᶜz64 / z_top64)
        @. s1.q_rai = 8e-4 * sin(π * ᶜz64 / z_top64)
        @. s2.q_rai = 5e-5 * sin(π * ᶜz64 / z_top64)
        @. s1.q_sno = 3e-4 * sin(π * ᶜz64 / z_top64)
        @. s2.q_sno = 2e-5 * sin(π * ᶜz64 / z_top64)
        CA.set_precomputed_quantities!(Y, p, t)
    end
    _populate_distinct_n2!(Y64, p64, t64)

    # 1. Mass-flux Jacobian blocks vs central FD of edmfx_sgs_mass_flux_tendency!
    alg64 = CA.ManualSparseJacobian(; approximate_solve_iters = 2)
    mf_cache = CA.jacobian_cache(alg64, Y64, p64.atmos)
    mf_mat = mf_cache.matrix.matrix
    for v in values(mf_mat)
        v isa Fields.Field && fill!(parent(v), 0.0)
    end
    CA.update_sgs_massflux_jacobian!(mf_mat, Y64, p64, dtγ64)
    mf_tend!(Yₜ, Y′, p′, t′) =
        CA.edmfx_sgs_mass_flux_tendency!(Yₜ, Y′, p′, t′, p′.atmos.turbconv_model)
    for j in 1:2
        vj = Val(j)
        mse_j = CA.sgs_state_name(@name(mse), vj)
        qt_j = CA.sgs_state_name(@name(q_tot), vj)
        ql_j = CA.sgs_state_name(@name(q_lcl), vj)
        u3_j = CA.sgs_u₃_name(vj)
        ra_j = CA.sgs_state_name(@name(ρa), vj)
        (fd_e_mse,) = _fd_blocks(mf_tend!, Y64, p64, t64, dtγ64, (@name(c.ρe_tot),), mse_j)
        (fd_q_qt,) = _fd_blocks(mf_tend!, Y64, p64, t64, dtγ64, (@name(c.ρq_tot),), qt_j)
        (fd_l_ql,) = _fd_blocks(mf_tend!, Y64, p64, t64, dtγ64, (@name(c.ρq_lcl),), ql_j)
        (fd_q_u3,) = _fd_blocks(mf_tend!, Y64, p64, t64, dtγ64, (@name(c.ρq_tot),), u3_j)
        (fd_q_ra,) = _fd_blocks(mf_tend!, Y64, p64, t64, dtγ64, (@name(c.ρq_tot),), ra_j)
        for (M, FD, max_rel) in (
            (_dense_block(mf_mat[@name(c.ρe_tot), mse_j]), fd_e_mse, 2e-2),
            (_dense_block(mf_mat[@name(c.ρq_tot), qt_j]), fd_q_qt, 2e-2),
            (_dense_block(mf_mat[@name(c.ρq_lcl), ql_j]), fd_l_ql, 2e-2),
            (_dense_block(mf_mat[@name(c.ρq_tot), u3_j]), fd_q_u3, 3e-2),
        )
            @test maximum(abs, M - FD) / max(maximum(abs, FD), eps(Float64)) < max_rel
            @test dot(M, FD) / (norm(M) * norm(FD)) > 0.999
        end
        # `update_sgs_massflux_jacobian!` omits the derivative of the
        # environment velocity ᶠu³⁰ with respect to ρaʲ.
        M_ra = _dense_block(mf_mat[@name(c.ρq_tot), ra_j])
        @test maximum(abs, M_ra - fd_q_ra) / max(maximum(abs, fd_q_ra), eps(Float64)) <
              0.15
        @test dot(M_ra, fd_q_ra) / (norm(M_ra) * norm(fd_q_ra)) > 0.99
    end

    # 2. Updraft u₃ tridiagonal Jacobian vs central FD of sgs_u₃_implicit_tendency!
    Y_u3 = copy(Y64)
    u3_cache = CA.jacobian_cache(alg64, Y_u3, p64.atmos)
    u3_mat = u3_cache.matrix.matrix
    CA.set_implicit_precomputed_quantities!(Y_u3, p64, t64)
    # Match ρʲ to ρ + ρ_ref_excess so buoyancy is non-negative and the Patankar
    # barrier does not obscure the linearization check on draft 2, and use
    # uniform mse so the stable-draft Schur complement (`ᶜmse_response`) absent
    # from isolated `sgs_u₃_implicit_tendency!` vanishes.
    for j in 1:2
        fill!(parent(Y_u3.c.sgsʲs.:($j).mse), 3.2e5)
        ᶜρʲ_j = p64.precomputed.ᶜρʲs.:($j)
        @. ᶜρʲ_j = Y_u3.c.ρ + p64.precomputed.ᶜρ_ref_excess
        ᶠu³ʲ = CA.compute_ᶠu³(Y_u3.c.uₕ, Y_u3.c.ρ, Y_u3.f.sgsʲs.:($j).u₃)
        wmax_j = p64.precomputed.ᶠwʲ_maxs.:($j)
        @. wmax_j = max(CA.get_physical_w(ᶠu³ʲ, ᶠlg64), 0.0)
    end
    CA.update_sgs_u₃_and_ρa_jacobian!(u3_mat, Y_u3, p64, dtγ64)
    u3_tend!(Yₜ, Y′, p′, t′) =
        CA.sgs_u₃_implicit_tendency!(Yₜ, Y′, p′, t′, p′.atmos.turbconv_model)
    for j in 1:2
        u3_j = CA.sgs_u₃_name(Val(j))
        (fd_u3,) =
            _fd_blocks(u3_tend!, Y_u3, p64, t64, dtγ64, (u3_j,), u3_j; refresh_imp = false)
        M_u3 = _dense_block(u3_mat[u3_j, u3_j])
        @test maximum(abs, M_u3 - fd_u3) / max(maximum(abs, fd_u3), eps(Float64)) < 1e-4
    end

    # 3. AutoSparseJacobian N=2 cross-draft coloring has 0 band-1 collisions
    function _check_no_band1_collisions(Y_col, atmos_col)
        as_cache = CA.jacobian_cache(
            CA.AutoSparseJacobian(alg64),
            CA.first_column_view(Y_col),
            atmos_col;
            verbose = false,
        )
        part = as_cache.I_matrix_partitions[1]
        _colors(nm) = [
            findfirst(!iszero, Tuple(ForwardDiff.partials(v))) for
            v in vec(Array(parent(MatrixFields.get_field(part, nm))))
        ]
        for (n1, n2) in (
            (
                @name(f.sgsʲs.:(1).u₃.components.data.:(1)),
                @name(f.sgsʲs.:(2).u₃.components.data.:(1))
            ),
            (@name(c.sgsʲs.:(1).ρa), @name(c.sgsʲs.:(2).ρa)),
            (@name(c.sgsʲs.:(1).mse), @name(c.sgsʲs.:(2).mse)),
            (@name(c.sgsʲs.:(1).q_tot), @name(c.sgsʲs.:(2).q_tot)),
            (@name(c.sgsʲs.:(1).q_lcl), @name(c.sgsʲs.:(2).q_lcl)),
        )
            c1, c2 = _colors(n1), _colors(n2)
            @test !any(
                k -> any(
                    dk ->
                        1 <= k + dk <= length(c2) &&
                        !isnothing(c1[k]) &&
                        c1[k] == c2[k + dk],
                    (-1, 0, 1),
                ),
                eachindex(c1),
            )
        end
    end
    _check_no_band1_collisions(Y64, p64.atmos)
    sim_nomf, _ = _build_two_plume_sim(;
        n_updrafts = 2,
        float_type = "Float64",
        config_overrides = Dict{String, Any}(
            "z_elem" => 15,
            "z_stretch" => false,
            "edmfx_sgs_mass_flux" => false,
        ),
    )
    _check_no_band1_collisions(sim_nomf.integrator.u, sim_nomf.integrator.p.atmos)

    # 4. Permutation symmetry of predict_sgs_u₃! and initialize_implicit_stage_problem!
    simA, _ = _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = 0.3,
        entr_inv_length = [1 / 12000, 0.0],
        entr_coeff = [0.1, 0.2],
        alpha_d = [2.0, 8.0],
        c_R = [0.2, 0.3],
        R_max = [800.0, 1200.0],
        float_type = "Float64",
        config_overrides = Dict{String, Any}("z_elem" => 15, "z_stretch" => false),
    )
    simB, _ = _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = 0.7,
        entr_inv_length = [0.0, 1 / 12000],
        entr_coeff = [0.2, 0.1],
        alpha_d = [8.0, 2.0],
        c_R = [0.3, 0.2],
        R_max = [1200.0, 800.0],
        float_type = "Float64",
        config_overrides = Dict{String, Any}("z_elem" => 15, "z_stretch" => false),
    )
    YA, pA, tA = simA.integrator.u, simA.integrator.p, simA.integrator.t
    YB, pB, tB = simB.integrator.u, simB.integrator.p, simB.integrator.t
    dtγA, dtγB = Float64(pA.dtγ), Float64(pB.dtγ)
    _populate_distinct_n2!(YA, pA, tA)
    YB .= YA
    for (ja, jb) in ((1, 2), (2, 1))
        sc_b, sc_a = YB.c.sgsʲs.:($jb), YA.c.sgsʲs.:($ja)
        sf_b, sf_a = YB.f.sgsʲs.:($jb), YA.f.sgsʲs.:($ja)
        @. sc_b = sc_a
        @. sf_b = sf_a
    end
    CA.set_precomputed_quantities!(YB, pB, tB)
    YA_init, YB_init = copy(YA), copy(YB)

    CA.predict_sgs_u₃!(YA, pA, dtγA)
    CA.predict_sgs_u₃!(YB, pB, dtγB)
    for (ja, jb) in ((1, 2), (2, 1))
        uA = Array(parent(YA.f.sgsʲs.:($ja).u₃))
        uB = Array(parent(YB.f.sgsʲs.:($jb).u₃))
        @test isapprox(uA, uB; rtol = 1e-13, atol = 1e-13)
    end

    YA .= YA_init
    YB .= YB_init
    CA.set_precomputed_quantities!(YA, pA, tA)
    CA.set_precomputed_quantities!(YB, pB, tB)
    CA.initialize_implicit_stage_problem!(YA, pA, dtγA)
    CA.initialize_implicit_stage_problem!(YB, pB, dtγB)
    for (ja, jb) in ((1, 2), (2, 1))
        for sym in (:ρa, :mse, :q_tot, :q_lcl, :q_icl, :q_rai, :q_sno)
            a = Array(parent(getproperty(YA.c.sgsʲs.:($ja), sym)))
            b = Array(parent(getproperty(YB.c.sgsʲs.:($jb), sym)))
            @test isapprox(a, b; rtol = 1e-13, atol = 1e-13)
        end
        uA = Array(parent(YA.f.sgsʲs.:($ja).u₃))
        uB = Array(parent(YB.f.sgsʲs.:($jb).u₃))
        @test isapprox(uA, uB; rtol = 1e-13, atol = 1e-13)
    end
end

@testset "PrognosticEDMFX{2, 3} SCM integration & strict env positivity (TRMM_LBA & Bomex)" begin
    # 1. Two-plume TRMM_LBA (30 min)
    sim_n2, _ = _build_two_plume_sim(;
        n_updrafts = 2,
        f_root = FT(0.25),
        entr_inv_length = FT[1 / 10000, 1 / 24000],
        alpha_d = FT[2, 8],
        dt = "60secs",
        t_end = "1800secs",
    )
    sol_n2 = CA.solve_atmos!(sim_n2)
    @test sol_n2.ret_code == :success
    Y_n2 = sim_n2.integrator.u
    @test all(isfinite, Array(parent(Y_n2.c)))
    @test all(isfinite, Array(parent(Y_n2.f)))
    ρa0_n2 = Array(
        parent(
            Base.materialize(
                @. CA.ρa⁰(Y_n2.c.ρ, Y_n2.c.sgsʲs, sim_n2.integrator.p.atmos.turbconv_model)
            ),
        ),
    )
    @test minimum(ρa0_n2) >= FT(0)
    for (sym, gsym) in (
        (:q_tot, :ρq_tot),
        (:q_lcl, :ρq_lcl),
        (:q_icl, :ρq_icl),
        (:q_rai, :ρq_rai),
        (:q_sno, :ρq_sno),
    )
        gs = Array(parent(getproperty(Y_n2.c, gsym)))
        up =
            Array(parent(Y_n2.c.sgsʲs.:(1).ρa)) .*
            Array(parent(getproperty(Y_n2.c.sgsʲs.:(1), sym))) .+
            Array(parent(Y_n2.c.sgsʲs.:(2).ρa)) .*
            Array(parent(getproperty(Y_n2.c.sgsʲs.:(2), sym)))
        @test minimum(gs .- up) >= FT(0)
    end

    # 2. Three-plume TRMM_LBA (10 min)
    sim_n3, _ = _build_two_plume_sim(;
        n_updrafts = 3,
        f_root = FT(0.25),
        entr_inv_length = FT[1 / 8000, 1 / 14000, 1 / 24000],
        entr_coeff = FT[0.1, 0.1, 0.1],
        alpha_d = FT[2, 5, 8],
        c_R = FT[0.2, 0.2, 0.2],
        R_max = FT[1000, 1000, 1000],
        dt = "60secs",
        t_end = "600secs",
    )
    sol_n3 = CA.solve_atmos!(sim_n3)
    @test sol_n3.ret_code == :success
    Y_n3 = sim_n3.integrator.u
    p_n3 = sim_n3.integrator.p
    @test all(isfinite, Array(parent(Y_n3.c)))
    @test all(isfinite, Array(parent(Y_n3.f)))
    for j in 1:3
        @test maximum(parent(Y_n3.c.sgsʲs.:($j).ρa)) > FT(0)
    end
    sfc_src_1 = Array(parent(p_n3.precomputed.sfc_mass_flux_sourceʲs.:(1)))
    for j in 2:3
        @test isapprox(
            Array(parent(p_n3.precomputed.sfc_mass_flux_sourceʲs.:($j))),
            sfc_src_1;
            rtol = FT(1e-6),
            atol = FT(1e-12),
        )
    end
    for (sym, gsym) in (
        (:q_tot, :ρq_tot),
        (:q_lcl, :ρq_lcl),
        (:q_icl, :ρq_icl),
        (:q_rai, :ρq_rai),
        (:q_sno, :ρq_sno),
    )
        gs = Array(parent(getproperty(Y_n3.c, gsym)))
        up = sum(
            j ->
                Array(parent(Y_n3.c.sgsʲs.:($j).ρa)) .*
                Array(parent(getproperty(Y_n3.c.sgsʲs.:($j), sym))),
            1:3,
        )
        @test minimum(gs .- up) >= FT(0)
    end
    ρa0_n3 = Array(
        parent(
            Base.materialize(
                @. CA.ρa⁰(Y_n3.c.ρ, Y_n3.c.sgsʲs, sim_n3.integrator.p.atmos.turbconv_model)
            ),
        ),
    )
    @test minimum(ρa0_n3) >= FT(0)

    # 3. Two-plume Bomex (10 min)
    tmpdir_bomex = mktempdir()
    toml_bomex = joinpath(tmpdir_bomex, "two_plume.toml")
    open(toml_bomex, "w") do io
        println(io, "[EDMF_root_partition_fraction]\nvalue = 0.25\ntype = \"float\"")
        println(
            io,
            "[entr_inv_length]\nvalue = [0.0001, 4.1666666666666665e-5]\ntype = \"float\"",
        )
        println(
            io,
            "[pressure_normalmode_drag_coeff]\nvalue = [2.0, 8.0]\ntype = \"float\"",
        )
    end
    cfg_bomex = CA.override_default_config(
        joinpath(
            pkgdir(CA),
            "config",
            "model_configs",
            "prognostic_edmfx_bomex_column.yml",
        ),
    )
    cfg_bomex["FLOAT_TYPE"] = "Float32"
    cfg_bomex["updraft_number"] = 2
    cfg_bomex["dt"] = "60secs"
    cfg_bomex["t_end"] = "600secs"
    cfg_bomex["diagnostics"] = Any[]
    cfg_bomex["output_default_diagnostics"] = false
    cfg_bomex["output_dir"] = tmpdir_bomex
    cfg_bomex["toml"] = [toml_bomex]
    sim_bomex = CA.get_simulation(CA.AtmosConfig(cfg_bomex))
    sol_bomex = CA.solve_atmos!(sim_bomex)
    @test sol_bomex.ret_code == :success
    Y_bomex = sim_bomex.integrator.u
    @test all(isfinite, Array(parent(Y_bomex.c)))
    @test all(isfinite, Array(parent(Y_bomex.f)))
    for j in 1:2
        @test maximum(parent(Y_bomex.c.sgsʲs.:($j).ρa)) > FT(0)
    end
    ρa0_bomex = Array(
        parent(
            Base.materialize(
                @. CA.ρa⁰(
                    Y_bomex.c.ρ,
                    Y_bomex.c.sgsʲs,
                    sim_bomex.integrator.p.atmos.turbconv_model,
                )
            ),
        ),
    )
    @test minimum(ρa0_bomex) >= FT(0)
    for (sym, gsym) in (
        (:q_tot, :ρq_tot),
        (:q_lcl, :ρq_lcl),
        (:q_icl, :ρq_icl),
        (:q_rai, :ρq_rai),
        (:q_sno, :ρq_sno),
    )
        hasproperty(Y_bomex.c, gsym) || continue
        gs = Array(parent(getproperty(Y_bomex.c, gsym)))
        up =
            Array(parent(Y_bomex.c.sgsʲs.:(1).ρa)) .*
            Array(parent(getproperty(Y_bomex.c.sgsʲs.:(1), sym))) .+
            Array(parent(Y_bomex.c.sgsʲs.:(2).ρa)) .*
            Array(parent(getproperty(Y_bomex.c.sgsʲs.:(2), sym)))
        @test minimum(gs .- up) >= FT(0)
    end
end

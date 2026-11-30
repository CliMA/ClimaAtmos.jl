#=
Unit tests for the implicit-microphysics parameter split, `vapor_relaxation`
forwarding, `_WaterCoupledSolve`, and the 1M vapor-coupling Jacobian blocks.

Covers:
- `_split_formation` sends the user's `cloud_liquid_formation`,
  `cloud_ice_formation`, `rain_condensation_evaporation`, and
  `snow_deposition_sublimation` to the bulk or implicit parameter set
  based on `implicit_microphysics`.
- The two 1M parameter sets `ClimaAtmosParameters` builds satisfy the
  contract: at most one of `(bulk, implicit)` carries each process, and
  `vapor_relaxation` is forwarded into `microphysics_1m_implicit_params`.
- `_WaterCoupledSolve` preserves sedimentation vapor invariance (`Δq_v = 0`)
  and solves coupled updraft and grid-mean water blocks accurately in
  `Float32` and `Float64`, reading only the `(μ, q_tot)` blocks and applying
  the `(μ, ν)` couplings `A[μ, ν] = -A[μ, q_tot]` of its matrix convention.
- Active 1M Jacobian vapor-coupling blocks (`(q_μʲ, q_totʲ)`,
  `(ρq_μ, q_totʲ)`, `(ρq_μ, q_νʲ)`, `(ρq_μ, ρq_tot)`) match centred finite
  differences, respect `not_quadrature` gating, and allocate `0 B` on CPU
  after warmup alongside `invert_jacobian!`; the matrix stores no `(μ, ν)`
  blocks within a water block.
=#

using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaParams as CP
import ClimaCore:
    Domains, Fields, Geometry, Meshes, MatrixFields, Spaces, Topologies
import ClimaCore.MatrixFields: @name, DiagonalMatrixRow, TridiagonalMatrixRow
import LinearAlgebra: I, ldiv!, norm
import CloudMicrophysics.Parameters as CMP
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaAtmos: _split_formation

include("../../test_helpers.jl")

# ClimaAtmosParameters is reexported from ClimaAtmos; use that path to pass
# the top-level kwargs the constructor accepts.

@testset "`_split_formation` contract" begin
    @test _split_formation(nothing, false) == (nothing, nothing)
    @test _split_formation(nothing, true) == (nothing, nothing)

    clf = CMP.CloudLiquidFormation()
    @test _split_formation(clf, false) == (clf, nothing)
    @test _split_formation(clf, true) == (nothing, clf)

    cif = CMP.TemperatureDependentIceNumber()
    @test _split_formation(cif, false) == (cif, nothing)
    @test _split_formation(cif, true) == (nothing, cif)

    # For every (opt, is_implicit), at most one of (bulk, implicit) is set.
    for opt in (nothing, CMP.CloudLiquidFormation(), CMP.ConstantTimescale())
        for is_implicit in (false, true)
            bulk, impl = _split_formation(opt, is_implicit)
            @test isnothing(bulk) || isnothing(impl)
        end
    end
end

@testset "`ClimaAtmosParameters` 1M params split" begin
    for FT in (Float32, Float64), is_implicit in (false, true)
        @testset "FT = $FT, implicit_microphysics = $is_implicit" begin
            toml_dict = CP.create_toml_dict(FT)
            mp_model = CA.NonEquilibriumMicrophysics1M()
            params = CA.ClimaAtmosParameters(
                toml_dict;
                microphysics_model = mp_model,
                implicit_microphysics = is_implicit,
            )
            bulk = CAP.microphysics_1m_params(params)
            impl = CAP.microphysics_1m_implicit_params(params)

            if is_implicit
                @test isnothing(bulk.processes.cloud_liquid_formation)
                @test isnothing(bulk.processes.cloud_ice_formation)
                @test isnothing(bulk.processes.rain_condensation_evaporation)
                @test isnothing(bulk.processes.snow_deposition_sublimation)
                @test !isnothing(impl.processes.cloud_liquid_formation)
                @test !isnothing(impl.processes.cloud_ice_formation)
                @test !isnothing(impl.processes.rain_condensation_evaporation)
                @test !isnothing(impl.processes.snow_deposition_sublimation)
            else
                @test !isnothing(bulk.processes.cloud_liquid_formation)
                @test !isnothing(bulk.processes.cloud_ice_formation)
                @test !isnothing(bulk.processes.rain_condensation_evaporation)
                @test !isnothing(bulk.processes.snow_deposition_sublimation)
                @test isnothing(impl.processes.cloud_liquid_formation)
                @test isnothing(impl.processes.cloud_ice_formation)
                @test isnothing(impl.processes.rain_condensation_evaporation)
                @test isnothing(impl.processes.snow_deposition_sublimation)
            end
            # The implicit set carries only the four implicit processes;
            # every other process is nulled so CM BMT returns only their
            # tendencies.  `vapor_relaxation` is a coupling mode (not a
            # process); it cannot be `nothing` and is inert when no
            # vapor-driven phase change process is active.
            for pn in propertynames(impl.processes)
                pn in (
                    :cloud_liquid_formation,
                    :cloud_ice_formation,
                    :rain_condensation_evaporation,
                    :snow_deposition_sublimation,
                    :vapor_relaxation,
                ) && continue
                @test isnothing(getproperty(impl.processes, pn))
            end
        end
    end
end

@testset "`vapor_relaxation` forwarding to implicit 1M params" begin
    for FT in (Float32, Float64)
        toml_dict = CP.create_toml_dict(FT)
        for vr in (CMP.PerProcessVaporRelaxation(), CMP.JointVaporRelaxation())
            mp_model = CA.NonEquilibriumMicrophysics1M(; vapor_relaxation = vr)
            params = CA.ClimaAtmosParameters(
                toml_dict;
                microphysics_model = mp_model,
                implicit_microphysics = true,
            )
            @test CAP.microphysics_1m_params(params).processes.vapor_relaxation ===
                  vr
            @test CAP.microphysics_1m_implicit_params(
                params,
            ).processes.vapor_relaxation === vr
        end
    end
end

@testset "`_WaterCoupledSolve` exactness and sedimentation vapor invariance" begin
    for FT in (Float32, Float64)
        @testset "FT = $FT" begin
            domain = Domains.IntervalDomain(
                Geometry.ZPoint(FT(0)),
                Geometry.ZPoint(FT(10_000));
                boundary_names = (:bottom, :top),
            )
            mesh = Meshes.IntervalMesh(domain; nelems = 16)
            space = Spaces.CenterFiniteDifferenceSpace(
                Topologies.IntervalTopology(
                    ClimaComms.CPUSingleThreaded(),
                    mesh,
                ),
            )
            snames = (
                @name(c.q_lcl),
                @name(c.q_icl),
                @name(c.q_rai),
                @name(c.q_sno),
            )
            qt = @name(c.q_tot)
            ρn = @name(c.ρ)

            z0 = zero(FT)
            o1 = one(FT)
            ᶜz = Fields.coordinate_field(space).z
            ᶜz0 = @. z0 * ᶜz
            A_adv = @. TridiagonalMatrixRow(
                FT(0.25) + ᶜz0,
                FT(-1.30) + ᶜz0,
                ᶜz0,
            )
            M_sno =
                @. TridiagonalMatrixRow(ᶜz0, FT(-0.20) + ᶜz0, FT(0.20) + ᶜz0)
            M_zero = @. TridiagonalMatrixRow(ᶜz0, ᶜz0, ᶜz0)
            γ_l = @. DiagonalMatrixRow(FT(0.15) + ᶜz0)
            γ_i = @. DiagonalMatrixRow(FT(0.40) + ᶜz0)
            γ_r = @. DiagonalMatrixRow(FT(0.05) + ᶜz0)
            γ_s = @. DiagonalMatrixRow(FT(2.50) + ᶜz0)
            δ_r = @. DiagonalMatrixRow(FT(0.30) + ᶜz0)
            # The solver reads the `(μ, q_tot)` blocks and applies the `(μ, ν)`
            # couplings `A[μ, ν] = -A[μ, q_tot]` (`ν ≠ μ`) of its matrix
            # convention, so the solved matrices hold no `(μ, ν)` blocks. The
            # residuals are evaluated with the matrices that include them.
            γs = (γ_l, γ_i, γ_r, γ_s)
            implied_blocks = [
                (snames[i], snames[j]) => @.(-γs[i]) for i in 1:4 for
                j in 1:4 if i != j
            ]
            with_implied_blocks(A) =
                MatrixFields.FieldMatrix(pairs(A)..., implied_blocks...)

            # 1) Updraft 5x5 water block
            A_up = MatrixFields.FieldMatrix(
                (snames[1], snames[1]) => @.(A_adv - γ_l),
                (snames[2], snames[2]) => @.(A_adv - γ_i),
                (snames[3], snames[3]) => @.(A_adv - δ_r - γ_r),
                (snames[4], snames[4]) => @.(A_adv + M_sno - γ_s),
                (qt, qt) => copy(A_adv),
                (qt, snames[1]) => copy(M_zero),
                (qt, snames[2]) => copy(M_zero),
                (qt, snames[3]) => copy(M_zero),
                (qt, snames[4]) => copy(M_sno),
                (snames[1], qt) => copy(γ_l),
                (snames[2], qt) => copy(γ_i),
                (snames[3], qt) => copy(γ_r),
                (snames[4], qt) => copy(γ_s),
            )
            # Pure snow sedimentation residual: b_sno == b_tot, others 0
            b_sed = Fields.FieldVector(
                c = (;
                    q_lcl = @.(z0 * ᶜz),
                    q_icl = @.(z0 * ᶜz),
                    q_rai = @.(z0 * ᶜz),
                    q_sno = @.(FT(-2.5e-4) * (o1 + ᶜz / FT(10_000))),
                    q_tot = @.(FT(-2.5e-4) * (o1 + ᶜz / FT(10_000))),
                ),
            )
            alg_up = CA._WaterCoupledSolve(snames, qt, 2)
            solver_up = MatrixFields.FieldMatrixWithSolver(A_up, b_sed, alg_up)
            x_sed = similar(b_sed)
            ldiv!(x_sed, solver_up, b_sed)
            # Exact sedimentation invariant: Δq_v = Δq_tot - Σ Δq_μ == 0
            Δqv =
                parent(x_sed.c.q_tot) .- (
                    parent(x_sed.c.q_lcl) .+ parent(x_sed.c.q_icl) .+
                    parent(x_sed.c.q_rai) .+ parent(x_sed.c.q_sno)
                )
            tol_sed = FT == Float32 ? FT(1e-5) : FT(1e-12)
            tol_2iter = FT(1e-4)
            @test norm(Δqv) / norm(parent(x_sed.c.q_tot)) < tol_sed
            @test norm(parent(x_sed.c.q_icl)) / norm(parent(x_sed.c.q_tot)) <
                  tol_sed

            # General residual with multi-species vapor competition + depletion
            b_gen = Fields.FieldVector(
                c = (;
                    q_lcl = @.(FT(1e-5) * (o1 + ᶜz / FT(10_000))),
                    q_icl = @.(FT(-2e-5) * (o1 + ᶜz / FT(10_000))),
                    q_rai = @.(FT(3e-5) * (o1 + ᶜz / FT(10_000))),
                    q_sno = @.(FT(-2e-4) * (o1 + ᶜz / FT(10_000))),
                    q_tot = @.(FT(-1e-4) * (o1 + ᶜz / FT(10_000))),
                ),
            )
            x_gen = similar(b_gen)
            ldiv!(x_gen, solver_up, b_gen)
            Ax = similar(b_gen)
            A_up_full = with_implied_blocks(A_up)
            @. Ax = A_up_full * x_gen
            @test norm(parent(Ax.c.q_icl) .- parent(b_gen.c.q_icl)) /
                  norm(parent(b_gen.c.q_icl)) < tol_2iter
            @test norm(parent(Ax.c.q_sno) .- parent(b_gen.c.q_sno)) /
                  norm(parent(b_gen.c.q_sno)) < tol_2iter
            @test norm(parent(Ax.c.q_tot) .- parent(b_gen.c.q_tot)) /
                  norm(parent(b_gen.c.q_tot)) < tol_sed

            # 2) Grid-mean water block followed by the ρ row, which reads the
            # condensate columns through its sedimentation derivatives
            A_gs = MatrixFields.FieldMatrix(
                (snames[1], snames[1]) => @.(A_adv - γ_l),
                (snames[2], snames[2]) => @.(A_adv - γ_i),
                (snames[3], snames[3]) => @.(A_adv - δ_r - γ_r),
                (snames[4], snames[4]) => @.(A_adv + M_sno - γ_s),
                (ρn, ρn) => FT(-1) * I,
                (ρn, snames[1]) => copy(M_zero),
                (ρn, snames[2]) => copy(M_zero),
                (ρn, snames[3]) => copy(M_zero),
                (ρn, snames[4]) => copy(M_sno),
                (qt, qt) => copy(A_adv),
                (qt, snames[1]) => copy(M_zero),
                (qt, snames[2]) => copy(M_zero),
                (qt, snames[3]) => copy(M_zero),
                (qt, snames[4]) => copy(M_sno),
                (snames[1], qt) => copy(γ_l),
                (snames[2], qt) => copy(γ_i),
                (snames[3], qt) => copy(γ_r),
                (snames[4], qt) => copy(γ_s),
            )
            b_gs = Fields.FieldVector(
                c = (;
                    q_lcl = @.(FT(1e-5) * (o1 + ᶜz / FT(10_000))),
                    q_icl = @.(FT(-2e-5) * (o1 + ᶜz / FT(10_000))),
                    q_rai = @.(FT(3e-5) * (o1 + ᶜz / FT(10_000))),
                    q_sno = @.(FT(-2e-4) * (o1 + ᶜz / FT(10_000))),
                    ρ = @.(FT(-2e-4) * (o1 + ᶜz / FT(10_000))),
                    q_tot = @.(FT(-1e-4) * (o1 + ᶜz / FT(10_000))),
                ),
            )
            alg_gs = MatrixFields.BlockLowerTriangularSolve(
                snames...,
                qt;
                alg₁ = CA._WaterCoupledSolve(snames, qt, 2),
            )
            solver_gs = MatrixFields.FieldMatrixWithSolver(A_gs, b_gs, alg_gs)
            x_gs = similar(b_gs)
            ldiv!(x_gs, solver_gs, b_gs)
            Ax_gs = similar(b_gs)
            A_gs_full = with_implied_blocks(A_gs)
            @. Ax_gs = A_gs_full * x_gs
            @test norm(parent(Ax_gs.c.q_sno) .- parent(b_gs.c.q_sno)) /
                  norm(parent(b_gs.c.q_sno)) < tol_2iter
            @test norm(parent(Ax_gs.c.ρ) .- parent(b_gs.c.ρ)) /
                  norm(parent(b_gs.c.ρ)) < tol_sed
            @test norm(parent(Ax_gs.c.q_tot) .- parent(b_gs.c.q_tot)) /
                  norm(parent(b_gs.c.q_tot)) < tol_sed
        end
    end
end

@testset "1M vapor-coupling Jacobian FD parity, quadrature gating, and 0 B allocs" begin
    function make_mp1m_column(; use_sgs_quadrature::Bool)
        config = CA.AtmosConfig(
            Dict{String, Any}(
                "initial_condition" => "Bomex",
                "FLOAT_TYPE" => "Float64",
                "config" => "column",
                "turbconv" => "prognostic_edmfx",
                "edmfx_entr_model" => "Generalized",
                "edmfx_detr_model" => "Generalized",
                "edmfx_sgs_mass_flux" => true,
                "edmfx_sgs_diffusive_flux" => false,
                "edmfx_nh_pressure" => false,
                "implicit_microphysics" => true,
                "microphysics_model" => "1M",
                "vapor_relaxation" => "PerProcess",
                "cloud_ice_formation" => "ConstantTimescale",
                "use_sgs_quadrature" => use_sgs_quadrature,
                "sgs_distribution" =>
                    use_sgs_quadrature ? "gaussian" : "mean",
                "z_max" => 9000.0,
                "z_elem" => 12,
                "z_stretch" => false,
                "dt" => "20secs",
                "t_end" => "20secs",
                "output_default_diagnostics" => false,
            );
            job_id =
            use_sgs_quadrature ? "mp1m_vc_quad_test" :
            "mp1m_vc_noquad_test",
        )
        (; Y, p, simulation) = generate_test_simulation(config)
        t = simulation.integrator.t
        FT = eltype(Y)
        thp = CAP.thermodynamics_params(p.params)
        g = CAP.grav(p.params)
        ᶜz = vec(Array(parent(Fields.coordinate_field(Y.c).z)))
        n = length(ᶜz)
        # Span warm lower levels (T ~ 285 K, liquid/rain active), cold mid
        # levels (cloud ice active), and cloud-free upper cold levels (snow
        # deposition active under `DepositionWithoutCloudCondensate`).
        ρ = vec(Array(parent(Y.c.ρ)))
        T_env = [FT(288) - FT(42) * (k - 1) / (n - 1) for k in 1:n]
        T_up = [T_env[k] + FT(1.5) for k in 1:n]
        q_lcl_0 = [T_env[k] > FT(270) ? FT(4e-4) : FT(0) for k in 1:n]
        q_rai_0 = [T_env[k] > FT(270) ? FT(2e-4) : FT(0) for k in 1:n]
        q_icl_0 =
            [FT(258) <= T_env[k] < FT(270) ? FT(3e-4) : FT(0) for k in 1:n]
        q_sno_0 = [T_env[k] < FT(258) ? FT(2.5e-4) : FT(0) for k in 1:n]
        q_lcl_j = [T_up[k] > FT(270) ? FT(6e-4) : FT(0) for k in 1:n]
        q_rai_j = [T_up[k] > FT(270) ? FT(1.5e-4) : FT(0) for k in 1:n]
        q_icl_j =
            [FT(258) <= T_up[k] < FT(270) ? FT(5e-4) : FT(0) for k in 1:n]
        q_sno_j = [T_up[k] < FT(258) ? FT(3e-4) : FT(0) for k in 1:n]

        # Set subsaturated warm levels (evaporation active) and supersaturated
        # cold levels (deposition active) while keeping vapor-limited regime.
        q_tot_0 = map(1:n) do k
            q_cond = q_lcl_0[k] + q_rai_0[k] + q_icl_0[k] + q_sno_0[k]
            if T_env[k] > FT(270)
                q_sat = CA.TD.q_vap_saturation(thp, T_env[k], ρ[k], CA.TD.Liquid())
                FT(0.92) * q_sat + q_cond
            else
                q_sat = CA.TD.q_vap_saturation(thp, T_env[k], ρ[k], CA.TD.Ice())
                FT(1.12) * q_sat + q_cond
            end
        end
        q_tot_j = map(1:n) do k
            q_cond = q_lcl_j[k] + q_rai_j[k] + q_icl_j[k] + q_sno_j[k]
            if T_up[k] > FT(270)
                q_sat = CA.TD.q_vap_saturation(thp, T_up[k], ρ[k], CA.TD.Liquid())
                FT(0.95) * q_sat + q_cond
            else
                q_sat = CA.TD.q_vap_saturation(thp, T_up[k], ρ[k], CA.TD.Ice())
                FT(1.18) * q_sat + q_cond
            end
        end

        a_j = fill(FT(0.12), n)
        ρa_j = a_j .* ρ
        ρa_0 = (FT(1) .- a_j) .* ρ
        q_tot_bar = (ρa_0 .* q_tot_0 .+ ρa_j .* q_tot_j) ./ ρ
        q_lcl_bar = (ρa_0 .* q_lcl_0 .+ ρa_j .* q_lcl_j) ./ ρ
        q_icl_bar = (ρa_0 .* q_icl_0 .+ ρa_j .* q_icl_j) ./ ρ
        q_rai_bar = (ρa_0 .* q_rai_0 .+ ρa_j .* q_rai_j) ./ ρ
        q_sno_bar = (ρa_0 .* q_sno_0 .+ ρa_j .* q_sno_j) ./ ρ
        q_liq_bar = q_lcl_bar .+ q_rai_bar
        q_ice_bar = q_icl_bar .+ q_sno_bar
        T_bar = (ρa_0 .* T_env .+ ρa_j .* T_up) ./ ρ
        e_int_bar = [
            CA.TD.internal_energy(
                thp, T_bar[k], q_tot_bar[k], q_liq_bar[k], q_ice_bar[k],
            ) for k in 1:n
        ]
        mse_j = [
            CA.TD.enthalpy(
                thp,
                T_up[k],
                q_tot_j[k],
                q_lcl_j[k] + q_rai_j[k],
                q_icl_j[k] + q_sno_j[k],
            ) + g * ᶜz[k] for k in 1:n
        ]

        parent(Y.c.ρe_tot) .= ρ .* (e_int_bar .+ g .* ᶜz)
        parent(Y.c.ρq_tot) .= ρ .* q_tot_bar
        parent(Y.c.ρq_lcl) .= ρ .* q_lcl_bar
        parent(Y.c.ρq_icl) .= ρ .* q_icl_bar
        parent(Y.c.ρq_rai) .= ρ .* q_rai_bar
        parent(Y.c.ρq_sno) .= ρ .* q_sno_bar
        sgsʲ = Y.c.sgsʲs.:(1)
        parent(sgsʲ.ρa) .= ρa_j
        parent(sgsʲ.mse) .= mse_j
        parent(sgsʲ.q_tot) .= q_tot_j
        parent(sgsʲ.q_lcl) .= q_lcl_j
        parent(sgsʲ.q_icl) .= q_icl_j
        parent(sgsʲ.q_rai) .= q_rai_j
        parent(sgsʲ.q_sno) .= q_sno_j
        CA.set_precomputed_quantities!(Y, p, t)
        CA.set_implicit_precomputed_quantities!(Y, p, t)
        return (; Y, p, t, dtγ = FT(p.dtγ))
    end

    diag_entries(block) = vec(Array(parent(block)))

    function fd_mp_diag(Y, p, t, dtγ, row_name, col_name; ε = 1e-8)
        function mp_tend(Y′)
            CA.set_implicit_precomputed_quantities!(Y′, p, t)
            CA.ensure_1m_tendencies!(Y′, p)
            Yₜ = zero(Y′)
            CA.microphysics_tendency!(
                Yₜ,
                Y′,
                p,
                t,
                p.atmos.microphysics_model,
                p.atmos.turbconv_model,
            )
            return vec(Array(parent(MatrixFields.get_field(Yₜ, row_name))))
        end
        n = length(parent(MatrixFields.get_field(Y, col_name)))
        out = zeros(n)
        for k in 1:n
            Y⁺ = copy(Y)
            Y⁻ = copy(Y)
            parent(MatrixFields.get_field(Y⁺, col_name))[k] += ε
            parent(MatrixFields.get_field(Y⁻, col_name))[k] -= ε
            out[k] = dtγ * (mp_tend(Y⁺)[k] - mp_tend(Y⁻)[k]) / (2ε)
        end
        CA.set_implicit_precomputed_quantities!(Y, p, t)
        return out
    end

    # Case 1: no SGS quadrature (`not_quadrature == true`) — all 4 grid-mean,
    # updraft, and A21 vapor-coupling blocks are active and match FD.
    (; Y, p, t, dtγ) = make_mp1m_column(; use_sgs_quadrature = false)
    alg = CA.ManualSparseJacobian(; approximate_solve_iters = 2)
    cache = CA.jacobian_cache(alg, Y, p.atmos)
    CA.update_jacobian!(alg, cache, Y, p, dtγ, t)
    matrix = cache.matrix.matrix

    qt_gs = @name(c.ρq_tot)
    qt_up = @name(c.sgsʲs.:(1).q_tot)
    gs_species = (
        @name(c.ρq_lcl),
        @name(c.ρq_icl),
        @name(c.ρq_rai),
        @name(c.ρq_sno),
    )
    up_species = (
        @name(c.sgsʲs.:(1).q_lcl),
        @name(c.sgsʲs.:(1).q_icl),
        @name(c.sgsʲs.:(1).q_rai),
        @name(c.sgsʲs.:(1).q_sno),
    )

    # Updraft `(q_μʲ, q_totʲ)` matches centred FD of the implicit 1M tendency
    # (holding `mseʲ` fixed matches CM's isobaric `Γ`). The `(q_μʲ, q_νʲ)`
    # couplings follow from the `_WaterCoupledSolve` matrix convention and
    # have no blocks.
    for (i, s_row) in enumerate(up_species)
        jac_qt = diag_entries(matrix[s_row, qt_up])
        fd_qt = fd_mp_diag(Y, p, t, dtγ, s_row, qt_up)
        @test maximum(abs, jac_qt) > 0
        # Exact sign and close magnitude (within psychrometric L_v vs L_s
        # difference for ice/snow and saturation curvature for rain).
        @test maximum(abs, jac_qt .- fd_qt) <= 0.15 * maximum(abs, fd_qt)
        for (j, s_col) in enumerate(up_species)
            i == j && continue
            @test !((s_row, s_col) in keys(matrix))
        end
    end

    # Grid-mean `(ρq_μ, ρq_tot)` active when `not_quadrature == true` (with
    # no `(ρq_μ, ρq_ν)` blocks), and lower-triangular A21 `(ρq_μ, q_totʲ)` /
    # `(ρq_μ, q_νʲ)` equal `±ρaʲ (c_μʲ - c_μ⁰)`.
    ρa_j = vec(Array(parent(Y.c.sgsʲs.:(1).ρa)))
    for (i, (gs_row, up_row)) in enumerate(zip(gs_species, up_species))
        jac_gs_qt = diag_entries(matrix[gs_row, qt_gs])
        fd_gs_qt = fd_mp_diag(Y, p, t, dtγ, gs_row, qt_gs)
        @test maximum(abs, jac_gs_qt) > 0
        # Grid-mean uses isobaric Γ vs fixed-ρ Γ_ρ (~15-25% factor at warm T).
        @test maximum(abs, jac_gs_qt .- fd_gs_qt) <= 0.30 * maximum(abs, fd_gs_qt)
        for (j, gs_col) in enumerate(gs_species)
            i == j && continue
            @test !((gs_row, gs_col) in keys(matrix))
        end
        jac_up_qt = diag_entries(matrix[up_row, qt_up])
        jac_a21_qt = diag_entries(matrix[gs_row, qt_up])
        @test jac_a21_qt ≈ ρa_j .* (jac_up_qt .- jac_gs_qt) rtol = 1e-12
        for (j, up_col) in enumerate(up_species)
            i == j && continue
            @test diag_entries(matrix[gs_row, up_col]) ≈ -jac_a21_qt atol = 1e-14
        end
    end

    # Warmup and 0 B CPU allocation check for Jacobian update + coupled solve
    # (skip strict 0 B check if `--check-bounds=no` invalidates pkgimages).
    function _check_allocs(alg, cache, matrix, Y, p, dtγ, ΔY, R)
        CA.update_implicit_microphysics_jacobian!(matrix, Y, p, dtγ)
        CA.invert_jacobian!(alg, cache, ΔY, R)
        alloc_upd = @allocated CA.update_implicit_microphysics_jacobian!(
            matrix, Y, p, dtγ,
        )
        alloc_inv = @allocated CA.invert_jacobian!(alg, cache, ΔY, R)
        return (alloc_upd, alloc_inv)
    end
    R = similar(Y)
    ΔY = similar(Y)
    CA.implicit_tendency!(R, Y, p, t)
    (alloc_upd, alloc_inv) = _check_allocs(alg, cache, matrix, Y, p, dtγ, ΔY, R)
    @test all(isfinite, parent(ΔY.c))
    @test all(isfinite, parent(ΔY.f))
    if Base.JLOptions().check_bounds == 0
        @test alloc_upd == 0
        @test alloc_inv == 0
    end

    # Case 2: SGS quadrature enabled (`not_quadrature == false`) — grid-mean
    # cloud/rain vapor-coupling blocks are zero while snow stays active, and
    # updraft + A21 blocks remain active (`c_μ⁰ = 0` for cloud/rain).
    (; Y, p, t, dtγ) = make_mp1m_column(; use_sgs_quadrature = true)
    cache_q = CA.jacobian_cache(alg, Y, p.atmos)
    CA.update_jacobian!(alg, cache_q, Y, p, dtγ, t)
    mat_q = cache_q.matrix.matrix
    for gs_row in (@name(c.ρq_lcl), @name(c.ρq_icl), @name(c.ρq_rai))
        @test all(iszero, diag_entries(mat_q[gs_row, qt_gs]))
    end
    @test maximum(abs, diag_entries(mat_q[@name(c.ρq_sno), qt_gs])) > 0
    for up_row in up_species
        @test maximum(abs, diag_entries(mat_q[up_row, qt_up])) > 0
    end
    ρa_jq = vec(Array(parent(Y.c.sgsʲs.:(1).ρa)))
    for (gs_row, up_row) in zip(
        (@name(c.ρq_lcl), @name(c.ρq_icl), @name(c.ρq_rai)),
        (
            @name(c.sgsʲs.:(1).q_lcl),
            @name(c.sgsʲs.:(1).q_icl),
            @name(c.sgsʲs.:(1).q_rai),
        ),
    )
        @test diag_entries(mat_q[gs_row, qt_up]) ≈
              ρa_jq .* diag_entries(mat_q[up_row, qt_up]) rtol = 1e-12
    end
end

@testset "`edmf_updraft_cloud_ice_number_max` updraft-only 1M ceiling" begin
    import CloudMicrophysics.MicrophysicsNonEq as CMNe

    for FT in (Float32, Float64)
        @testset "FT = $FT" begin
            # Validation: N_max_up must be finite and non-negative.
            @test CAP.edmf_updraft_cloud_ice_number_max(
                CA.TurbulenceConvectionParameters(FT),
            ) == zero(FT)
            for bad in (FT(-1), FT(-1e-6), FT(NaN), FT(Inf), FT(-Inf))
                @test_throws ArgumentError CA.TurbulenceConvectionParameters(
                    FT,
                    (; edmf_updraft_cloud_ice_number_max = bad),
                )
            end

            mp_temp = CA.NonEquilibriumMicrophysics1M(;
                cloud_ice_formation = CMP.TemperatureDependentIceNumber(),
            )
            mp_const = CA.NonEquilibriumMicrophysics1M(;
                cloud_ice_formation = CMP.ConstantTimescale(),
            )

            # Default-off (0): identical objects (0-ULP bypass).
            for is_implicit in (false, true)
                p_def = CA.ClimaAtmosParameters(
                    CP.create_toml_dict(FT);
                    microphysics_model = mp_temp,
                    implicit_microphysics = is_implicit,
                )
                @test CAP.microphysics_1m_updraft_params(p_def) ===
                      CAP.microphysics_1m_params(p_def)
                @test CAP.microphysics_1m_implicit_updraft_params(p_def) ===
                      CAP.microphysics_1m_implicit_params(p_def)
                @test CAP.cloud_formation_1m_updraft_params(p_def) ===
                      CAP.cloud_formation_1m_params(p_def)
            end

            # Non-TemperatureDependentIceNumber: unchanged even when > 0.
            toml_eq = tempname() * ".toml"
            write(
                toml_eq,
                """
                [cloud_ice_number_max]
                value = 2.4e5
                type = "float"

                [edmf_updraft_cloud_ice_number_max]
                value = 2.4e5
                type = "float"
                """,
            )
            try
                td_eq = CP.create_toml_dict(FT; override_file = toml_eq)
                for is_implicit in (false, true)
                    p_eq = CA.ClimaAtmosParameters(
                        td_eq;
                        microphysics_model = mp_temp,
                        implicit_microphysics = is_implicit,
                    )
                    @test CAP.microphysics_1m_updraft_params(p_eq) ===
                          CAP.microphysics_1m_params(p_eq)
                    @test CAP.microphysics_1m_implicit_updraft_params(p_eq) ===
                          CAP.microphysics_1m_implicit_params(p_eq)
                end
                p_const = CA.ClimaAtmosParameters(
                    td_eq;
                    microphysics_model = mp_const,
                    implicit_microphysics = true,
                )
                @test CAP.microphysics_1m_updraft_params(p_const) ===
                      CAP.microphysics_1m_params(p_const)
                @test CAP.microphysics_1m_implicit_updraft_params(p_const) ===
                      CAP.microphysics_1m_implicit_params(p_const)
            finally
                rm(toml_eq; force = true)
            end

            # Active N_max_up = 1e7 vs env N_max = 2.4e5 across implicit flag.
            toml_path = tempname() * ".toml"
            write(
                toml_path,
                """
                [cloud_ice_number_temperature_fit_prefactor]
                value = 3000.0
                type = "float"

                [cloud_ice_number_max]
                value = 2.4e5
                type = "float"

                [edmf_updraft_cloud_ice_number_max]
                value = 1.0e7
                type = "float"
                """,
            )
            try
                for is_implicit in (false, true)
                    td = CP.create_toml_dict(FT; override_file = toml_path)
                    ps = CA.ClimaAtmosParameters(
                        td;
                        microphysics_model = mp_temp,
                        implicit_microphysics = is_implicit,
                    )
                    @test CAP.edmf_updraft_cloud_ice_number_max(ps) == FT(1.0e7)

                    bulk_env = CAP.microphysics_1m_params(ps)
                    bulk_up = CAP.microphysics_1m_updraft_params(ps)
                    impl_env = CAP.microphysics_1m_implicit_params(ps)
                    impl_up = CAP.microphysics_1m_implicit_updraft_params(ps)
                    @test bulk_up isa CMP.Microphysics1MParams
                    @test impl_up isa CMP.Microphysics1MParams
                    @test isbitstype(typeof(bulk_up))
                    @test isbitstype(typeof(impl_up))
                    @test sizeof(bulk_up) == sizeof(bulk_env)
                    @test sizeof(impl_up) == sizeof(impl_env)

                    env_cf = CAP.cloud_formation_1m_params(ps)
                    up_cf = CAP.cloud_formation_1m_updraft_params(ps)
                    if is_implicit
                        @test bulk_up === bulk_env
                        @test up_cf === impl_up
                        @test env_cf === impl_env
                    else
                        @test impl_up === impl_env
                        @test up_cf === bulk_up
                        @test env_cf === bulk_env
                    end

                    fit_env = env_cf.process_params.cloud_ice_formation
                    fit_up = up_cf.process_params.cloud_ice_formation
                    @test fit_env.N_max == FT(2.4e5)
                    @test fit_up.N_max == FT(1.0e7)
                    @test fit_up.N_ref == fit_env.N_ref
                    @test fit_up.a == fit_env.a
                    @test fit_up.b == fit_env.b
                    @test fit_up.T_freeze == fit_env.T_freeze
                    @test fit_up.T_dep_max == fit_env.T_dep_max
                    @test fit_up.T_vap_nuc == fit_env.T_vap_nuc

                    thp = CAP.thermodynamics_params(ps)
                    micro = (;
                        q_tot = FT(3e-3),
                        q_lcl = FT(2e-4),
                        q_icl = FT(1e-4),
                        q_rai = FT(0),
                        q_sno = FT(0),
                    )
                    # Warm mixed-phase T = 255 K (N_ice < 2.4e5): 0-ULP parity.
                    τ_env_warm = @inferred CMNe.τ_vap_to_q_icl(
                        env_cf.processes.cloud_ice_formation,
                        env_cf,
                        thp,
                        micro,
                        (; ρ = FT(0.75), T = FT(255)),
                    )
                    τ_up_warm = @inferred CMNe.τ_vap_to_q_icl(
                        up_cf.processes.cloud_ice_formation,
                        up_cf,
                        thp,
                        micro,
                        (; ρ = FT(0.75), T = FT(255)),
                    )
                    @test τ_up_warm == τ_env_warm

                    # Cold cirrus T = 220 K: N_ice hits N_max;
                    # τ_up / τ_env = (1e7 / 2.4e5)^(-2/3).
                    τ_env_cold = @inferred CMNe.τ_vap_to_q_icl(
                        env_cf.processes.cloud_ice_formation,
                        env_cf,
                        thp,
                        micro,
                        (; ρ = FT(0.32), T = FT(220)),
                    )
                    τ_up_cold = @inferred CMNe.τ_vap_to_q_icl(
                        up_cf.processes.cloud_ice_formation,
                        up_cf,
                        thp,
                        micro,
                        (; ρ = FT(0.32), T = FT(220)),
                    )
                    ratio_expected = (FT(1.0e7) / FT(2.4e5))^(-FT(2) / FT(3))
                    @test τ_up_cold / τ_env_cold ≈ ratio_expected rtol =
                        10 * eps(FT)

                    # Track 5N vapor-coupling helper consistency: warm T = 255 K
                    # is 0-ULP identical; cold T = 220 K scales inversely with τ.
                    tend_dep = FT(1e-6)
                    c_env_warm = @inferred CA._implicit_mp_icl_vapor_coupling(
                        env_cf,
                        thp,
                        FT(0.75),
                        FT(255),
                        micro.q_tot,
                        micro.q_lcl,
                        micro.q_icl,
                        micro.q_rai,
                        micro.q_sno,
                        tend_dep,
                    )
                    c_up_warm = @inferred CA._implicit_mp_icl_vapor_coupling(
                        up_cf,
                        thp,
                        FT(0.75),
                        FT(255),
                        micro.q_tot,
                        micro.q_lcl,
                        micro.q_icl,
                        micro.q_rai,
                        micro.q_sno,
                        tend_dep,
                    )
                    @test c_up_warm == c_env_warm

                    c_env_cold = @inferred CA._implicit_mp_icl_vapor_coupling(
                        env_cf,
                        thp,
                        FT(0.32),
                        FT(220),
                        micro.q_tot,
                        micro.q_lcl,
                        micro.q_icl,
                        micro.q_rai,
                        micro.q_sno,
                        tend_dep,
                    )
                    c_up_cold = @inferred CA._implicit_mp_icl_vapor_coupling(
                        up_cf,
                        thp,
                        FT(0.32),
                        FT(220),
                        micro.q_tot,
                        micro.q_lcl,
                        micro.q_icl,
                        micro.q_rai,
                        micro.q_sno,
                        tend_dep,
                    )
                    @test c_up_cold < c_env_cold < zero(FT)
                    @test c_up_cold / c_env_cold ≈ inv(ratio_expected) rtol =
                        10 * eps(FT)
                end
            finally
                rm(toml_path; force = true)
            end
        end
    end
end

# Verify the reduced column solve against dense references and the complete
# ARK step against conservation, stability, and allocation constraints.
using Test
using LinearAlgebra
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: Fields, Geometry, MatrixFields, Operators, Spaces
import ClimaCore.MatrixFields: @name
import ClimaTimeSteppers as CTS
const TD = CA.TD

include("../test_helpers.jl")

# Simulation of `AtmosModel(grid; params, model_kwargs...)` with the wave-core
# solver `jacobian_algorithm`, without surface fluxes and default callbacks.
function wave_core_simulation(
    grid,
    params;
    dt,
    t_end = dt,
    jacobian_algorithm = :block_tridiagonal,
    ode_name = CTS.ARS343(),
    post_step_hook! = Returns(nothing),
    model_kwargs...,
)
    model = CA.AtmosModel(
        grid;
        params,
        numerics = CA.AtmosNumerics(; jacobian_algorithm),
        disable_surface_flux_tendency = true,
        model_kwargs...,
    )
    ode_config =
        CTS.IMEXAlgorithm(ode_name, CA.wave_core_newtons_method(), CTS.Unconstrained())
    return CA.AtmosSimulation(
        model;
        dt,
        t_end,
        ode_config,
        output_dir = mktempdir(),
        default_callbacks = false,
        post_step_hook!,
    )
end

# Keep the allocation measurement in a compiled call, after warmup.
@noinline update_bytes(jac, Y, p, dtγ, t) =
    @allocated CA.update_jacobian!(jac, Y, p, dtγ, t)
@noinline solve_bytes(jac, ΔY, R) = @allocated LinearAlgebra.ldiv!(ΔY, jac, R)

function check_jacobian_allocations(jac, Y, p, dtγ, t)
    Base.JLOptions().check_bounds == 1 && return
    R = similar(Y)
    fill!(R, one(eltype(Y)))
    ΔY = similar(Y)
    update_bytes(jac, Y, p, dtγ, t)
    @test update_bytes(jac, Y, p, dtγ, t) == 0
    solve_bytes(jac, ΔY, R)
    @test solve_bytes(jac, ΔY, R) == 0
end

function check_transport_matrix(P_t, J)
    @test minimum(diag(P_t)) >= 1 - 1e-12
    @test maximum(P_t - Diagonal(diag(P_t))) <= 1e-12
    @test minimum(inv(P_t)) >= -1e-12
    @test transpose(J) * P_t ≈ transpose(J) rtol = 1e-12
end

struct _CustomTestJacobian <: CA.JacobianAlgorithm end

@testset "AtmosNumerics defaults and bitwise manual-sparse parity" begin
    @test !CA.restores_pressure_work(_CustomTestJacobian())
    @test !CA.restores_pressure_work(CA.ManualSparseJacobian())
    @test CA.restores_pressure_work(CA.BlockTridiagonalJacobian())
    @test CA.AtmosNumerics().jacobian_algorithm === CA.BlockTridiagonalJacobian()
    @test CA.get_numerics(CA.default_config_dict(), Float32).jacobian_algorithm ===
          CA.BlockTridiagonalJacobian()
    @test CA.AtmosNumerics(; jacobian_algorithm = :manual_sparse).jacobian_algorithm ===
          CA.ManualSparseJacobian()
    @test CA.AtmosNumerics(;
        jacobian_algorithm = "block_tridiagonal",
    ).jacobian_algorithm === CA.BlockTridiagonalJacobian()
    @test CA.AtmosNumerics(;
        jacobian_algorithm = CA.BlockTridiagonalJacobian(),
    ).jacobian_algorithm === CA.BlockTridiagonalJacobian()
    @test_throws ErrorException CA.AtmosNumerics(; jacobian_algorithm = :unknown)

    @test CA.get_numerics(
        CA.override_default_config(Dict("jacobian_algorithm" => "manual_sparse")),
        Float32,
    ).jacobian_algorithm === CA.ManualSparseJacobian()
    @test CA.get_numerics(
        CA.override_default_config(Dict("jacobian_algorithm" => "block_tridiagonal")),
        Float32,
    ).jacobian_algorithm === CA.BlockTridiagonalJacobian()

    @test_throws ErrorException CA.get_numerics(
        CA.override_default_config(Dict("jacobian_algorithm" => nothing)),
        Float32,
    )

    # RosenbrockAlgorithm auto-selects `ManualSparseJacobian`
    # (`_reconstruct_rosenbrock_transport!` assumes `-I` scalar diagonals).
    let
        ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
        grid = CA.ColumnGrid(Float64; context = ctx, z_elem = 8, z_max = 10000.0)
        params = CA.ClimaAtmosParameters(Float64)
        model = CA.AtmosModel(
            grid;
            params,
            numerics = CA.AtmosNumerics(; jacobian_algorithm = :block_tridiagonal),
            disable_surface_flux_tendency = true,
        )
        Y_ros = CA.initial_state(model)
        ros_algo = CTS.RosenbrockAlgorithm(CTS.tableau(CTS.SSPKnoth()))
        @test CA.get_jacobian(ros_algo, Y_ros, model).alg === CA.ManualSparseJacobian()
    end

    # The symbol and algorithm instance must select identical solves.
    ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    for FT in (Float32, Float64)
        grid = CA.ColumnGrid(FT; context = ctx, z_elem = 16, z_max = 10000.0)
        params = CA.ClimaAtmosParameters(FT)
        s1 = wave_core_simulation(
            grid,
            params;
            dt = FT(20),
            t_end = FT(60),
            jacobian_algorithm = :manual_sparse,
            microphysics_model = CA.EquilibriumMicrophysics0M(),
        )
        s2 = wave_core_simulation(
            grid,
            params;
            dt = FT(20),
            t_end = FT(60),
            jacobian_algorithm = CA.ManualSparseJacobian(),
            microphysics_model = CA.EquilibriumMicrophysics0M(),
        )
        for s in (s1, s2)
            Y = s.integrator.u
            z_f = Fields.coordinate_field(Y.f).z
            z_c = Fields.coordinate_field(Y.c).z
            @. Y.f.u₃ = Geometry.Covariant3Vector(
                Geometry.WVector(FT(2.0) * sin(FT(π) * z_f / FT(10000))),
            )
            @. Y.c.ρq_tot = Y.c.ρ * FT(0.005) * exp(-z_c / FT(3000))
            CA.set_precomputed_quantities!(Y, s.integrator.p, s.integrator.t)
            CA.solve_atmos!(s)
        end
        @test all(
            Array(parent(s1.integrator.u.c.ρ)) .===
            Array(parent(s2.integrator.u.c.ρ)),
        )
        @test all(
            Array(parent(s1.integrator.u.c.ρe_tot)) .===
            Array(parent(s2.integrator.u.c.ρe_tot)),
        )
        @test all(
            Array(parent(s1.integrator.u.c.ρq_tot)) .===
            Array(parent(s2.integrator.u.c.ρq_tot)),
        )
        @test all(
            Array(parent(s1.integrator.u.f.u₃.components.data.:1)) .===
            Array(parent(s2.integrator.u.f.u₃.components.data.:1)),
        )
    end
end

@testset "Tridiagonal M-matrix P_t, high-CFL_z stability, and alloc checks" begin
    ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())
    velocity_name = @name(f.u₃.components.data.:1)
    (; a_imp, b_imp) = CTS.IMEXTableau(CTS.ARS343())

    for mp in (CA.EquilibriumMicrophysics0M(), CA.NonEquilibriumMicrophysics1M())
        FT = Float64
        nz = 32
        z_max = 18000.0
        dt = 360.0
        grid =
            CA.ColumnGrid(FT; context = ctx, z_elem = nz, z_max = z_max, z_stretch = false)
        params = CA.ClimaAtmosParameters(FT; microphysics_model = mp)
        sim = wave_core_simulation(grid, params; dt, microphysics_model = mp)
        Y = sim.integrator.u
        p = sim.integrator.p
        t = sim.integrator.t
        thermo_params = CAP.thermodynamics_params(p.params)

        z_c = vec(Array(parent(Fields.coordinate_field(Y.c).z)))
        z_f = vec(Array(parent(Fields.coordinate_field(Y.f).z)))
        Φ_vec = vec(Array(parent(p.core.ᶜΦ)))
        dz = z_max / nz

        # Set moist stratified profile with CFL_z = 5.0 updraft
        cfl_target = 5.0
        w_amp = cfl_target * dz / dt
        w_vals = @. w_amp * sinpi(z_f / z_max)^2
        g33 = vec(parent(CA.g³³_field(axes(Y.f))))
        u3_arr = parent(Y.f.u₃.components.data.:1)
        for k in eachindex(w_vals)
            u3_arr[k, 1, 1, 1] = w_vals[k] / sqrt(g33[k])
        end
        ρ_arr = parent(Y.c.ρ)
        ρq_arr = parent(Y.c.ρq_tot)
        ρe_arr = parent(Y.c.ρe_tot)
        for k in 1:nz
            zk = z_c[k]
            Tk = max(210.0, 298.0 - 6.5e-3 * zk)
            ρk = 1.18 * exp(-zk / 8200.0)
            q_sat = TD.q_vap_saturation(thermo_params, Tk, ρk)
            qk = (2000.0 < zk < 10000.0) ? (q_sat + 2e-4) : (0.6 * q_sat)
            e_int =
                mp isa CA.EquilibriumMicrophysics0M ?
                TD.internal_energy_sat(thermo_params, Tk, ρk, qk) :
                TD.internal_energy(thermo_params, Tk, qk, 0.0, 0.0)
            ρ_arr[k, 1, 1, 1] = ρk
            ρq_arr[k, 1, 1, 1] = ρk * qk
            ρe_arr[k, 1, 1, 1] = ρk * (e_int + Φ_vec[k])
        end
        CA.set_precomputed_quantities!(Y, p, t)
        CA.set_implicit_precomputed_quantities!(Y, p, t)

        jac = CA.dynamics_cache(sim.integrator).newtons_method_cache.j
        @test jac.alg === CA.BlockTridiagonalJacobian()
        dtγ = dt * a_imp[2, 2]
        CA.update_jacobian!(jac, Y, p, dtγ, t)

        check_jacobian_allocations(jac, Y, p, dtγ, t)

        # Build finite-difference wave-core Jacobian A_fd for spectral
        # stability tests and verify M-matrix + conservation of P_t
        Y_work = copy(Y)
        Yₜ_plus = zero(Y)
        Yₜ_minus = zero(Y)
        interior_faces = 2:nz
        nw = length(interior_faces)
        n_tot = 3 * nz + nw
        A_fd = zeros(FT, n_tot, n_tot)
        pack_tendency(Yt) = vcat(
            vec(parent(Yt.c.ρ)),
            vec(parent(Yt.c.ρe_tot)),
            vec(parent(Yt.c.ρq_tot)),
            vec(parent(Yt.f.u₃.components.data.:1))[interior_faces],
        )
        for (reference, perturbed, offset, indices, relative_step) in (
            (Y.c.ρ, Y_work.c.ρ, 0, 1:nz, 1e-6),
            (Y.c.ρe_tot, Y_work.c.ρe_tot, nz, 1:nz, 1e-6),
            (Y.c.ρq_tot, Y_work.c.ρq_tot, 2 * nz, 1:nz, 1e-6),
            (
                Y.f.u₃.components.data.:1,
                Y_work.f.u₃.components.data.:1,
                3 * nz,
                interior_faces,
                1e-5,
            ),
        )
            values = vec(parent(reference))
            work = vec(parent(perturbed))
            scale = max(maximum(abs, values), 1e-3)
            for (column, j) in enumerate(indices)
                base = values[j]
                h = relative_step * max(abs(base), scale)
                work[j] = base + h
                CA.set_implicit_precomputed_quantities!(Y_work, p, t)
                CA.implicit_tendency!(Yₜ_plus, Y_work, p, t)
                work[j] = base - h
                CA.set_implicit_precomputed_quantities!(Y_work, p, t)
                CA.implicit_tendency!(Yₜ_minus, Y_work, p, t)
                work[j] = base
                A_fd[:, offset + column] .=
                    (pack_tendency(Yₜ_plus) .- pack_tendency(Yₜ_minus)) ./ (2.0 * h)
            end
        end
        CA.set_implicit_precomputed_quantities!(Y, p, t)

        transport_matrix = MatrixFields.column_field2array(jac.cache.P_t)
        J_vec = vec(Array(parent(Fields.local_geometry_field(Y.c).J)))
        check_transport_matrix(transport_matrix, J_vec)

        # A diagnostic during an implicit stage must not mark it recorded.
        post_step = CA.post_step_context(p)
        mask = p.precomputed.stage_face_quantity_mask
        saved_idx, saved_mask = post_step.stage_imp_idx, mask[]
        @test !isnothing(CA.post_step_integrator_cache(p))
        @test 1 <= post_step.imp_stage_map[1] <= length(p.precomputed.ᶠstage_face_quantity)
        blocks = try
            post_step.stage_imp_idx = 1
            mask[] = UInt16(0)
            result = CA.first_column_block_arrays(jac.alg, Y, p, dtγ, t)
            @test iszero(mask[])
            result
        finally
            post_step.stage_imp_idx = saved_idx
            mask[] = saved_mask
        end

        # Verify ARS343 linearized spectral radius at CFL_z = 5.0:
        # ManualSparseJacobian blows up (ρ > 10), BlockTridiagonalJacobian stays
        # close to the finite-difference result on the (ρ, ρe, ρq_tot, u₃)
        # subsystem. Condensate perturbations are held fixed here.
        scalar_names = (@name(c.ρ), @name(c.ρe_tot), @name(c.ρq_tot))
        faces = (3 * nz + 1):n_tot
        J_ac = -Matrix{FT}(I, n_tot, n_tot)
        J_ac[faces, faces] .=
            blocks[(velocity_name, velocity_name)][interior_faces, interior_faces]
        for (i, name) in enumerate(scalar_names)
            rows = ((i - 1) * nz + 1):(i * nz)
            J_ac[rows, faces] .= blocks[(name, velocity_name)][:, interior_faces]
            J_ac[faces, rows] .= blocks[(velocity_name, name)][interior_faces, :]
        end
        J_block = copy(J_ac)
        for i in eachindex(scalar_names)
            rows = ((i - 1) * nz + 1):(i * nz)
            J_block[rows, rows] .= -transport_matrix
        end

        function ars343_spectral_radius(W)
            K = -dt .* (W \ A_fd)
            I_n = Matrix{Float64}(I, n_tot, n_tot)
            T2 = K
            T3 = K * (I_n + a_imp[3, 2] * T2)
            T4 = K * (I_n + a_imp[4, 2] * T2 + a_imp[4, 3] * T3)
            G = I_n + b_imp[2] * T2 + b_imp[3] * T3 + b_imp[4] * T4
            return maximum(abs, eigvals(G))
        end

        J_exact = dtγ .* A_fd .- Matrix{Float64}(I, n_tot, n_tot)
        ρ_base = ars343_spectral_radius(J_ac)
        ρ_exact = ars343_spectral_radius(J_exact)
        ρ_block = ars343_spectral_radius(J_block)
        @test ρ_base > 10.0
        @test ρ_block <= ρ_exact + 0.02

        # Direct linear-solve verification against dense J_block
        R_lin = zero(Y)
        ΔY_lin = zero(Y)
        CA.implicit_tendency!(R_lin, Y, p, t)
        @. R_lin *= dtγ
        LinearAlgebra.ldiv!(ΔY_lin, jac, R_lin)
        sol_ref = J_block \ pack_tendency(R_lin)
        @test norm(pack_tendency(ΔY_lin) .- sol_ref) / max(norm(sol_ref), 1e-12) < 1e-10

        # A negative stage reverses the donor. With the wrong donor the
        # IMKG343a stage has negative diagonals at the peak of this updraft.
        τ = dt * CTS.IMEXTableau(CTS.IMKG343a()).a_imp[2, 2]
        @test τ < 0
        CA.update_jacobian!(jac, Y, p, τ, t)
        P_negative = copy(MatrixFields.column_field2array(jac.cache.P_t))
        check_transport_matrix(P_negative, J_vec)
        LinearAlgebra.ldiv!(ΔY_lin, jac, R_lin)
        @test all(isfinite, parent(ΔY_lin))
        @. Y.f.u₃ = -(Y.f.u₃)
        CA.set_implicit_precomputed_quantities!(Y, p, t)
        CA.update_jacobian!(jac, Y, p, -τ, t)
        @test MatrixFields.column_field2array(jac.cache.P_t) == P_negative

        # A downdraft converging at the surface keeps the M-matrix property.
        for k in eachindex(z_f)
            zf = z_f[k]
            w_conv =
                -4.0 * exp(-((zf - 500.0) / 800.0)^2) *
                (1.0 - exp(-zf / 100.0)) *
                (1.0 - exp(-(z_max - zf) / 500.0))
            u3_arr[k, 1, 1, 1] = w_conv / sqrt(g33[k])
        end
        CA.set_implicit_precomputed_quantities!(Y, p, t)
        CA.update_jacobian!(jac, Y, p, dtγ, t)
        check_transport_matrix(MatrixFields.column_field2array(jac.cache.P_t), J_vec)
    end
end

@testset "Nonlinear high-CFL_z column survival, conservation, and 3D BoxGrid" begin
    ctx = ClimaComms.SingletonCommsContext(ClimaComms.CPUSingleThreaded())

    # 1. Nonlinear multi-step survival at CFL_z = 3.5 (gravity + moisture,
    #    z_elem = 64 so background Δt |∂_z w| ≈ 0.17 stays physically realizable
    #    while CFL_z > 2.38): BlockTridiagonalJacobian stays finite & conserved.
    let
        FT = Float64
        nz = 64
        z_max = 16000.0
        dt = 360.0
        dz = z_max / nz
        grid =
            CA.ColumnGrid(FT; context = ctx, z_elem = nz, z_max = z_max, z_stretch = false)
        params = CA.ClimaAtmosParameters(FT)
        sim = wave_core_simulation(
            grid,
            params;
            dt,
            t_end = 5 * dt,
            microphysics_model = CA.EquilibriumMicrophysics0M(),
            post_step_hook! = CA.step_vertical_scalar_transport!,
        )
        Y = sim.integrator.u
        p = sim.integrator.p
        z_f = Fields.coordinate_field(Y.f).z
        z_c = Fields.coordinate_field(Y.c).z
        w_amp = 3.5 * dz / dt
        @. Y.f.u₃ = Geometry.Covariant3Vector(
            Geometry.WVector(w_amp * sin(FT(π) * z_f / z_max)^2),
        )
        @. Y.c.ρq_tot = Y.c.ρ * FT(0.005) * exp(-z_c / FT(3000))
        CA.set_precomputed_quantities!(Y, p, sim.integrator.t)
        m0 = sum(Y.c.ρ)
        q0 = sum(Y.c.ρq_tot)
        e0 = sum(Y.c.ρe_tot)
        CA.solve_atmos!(sim)
        @test all(isfinite, Array(parent(Y.c.ρ)))
        @test all(>(0.0), Array(parent(Y.c.ρ)))
        @test all(isfinite, Array(parent(Y.c.ρe_tot)))
        @test all(isfinite, Array(parent(Y.f.u₃.components.data.:1)))
        @test isapprox(sum(Y.c.ρ), m0; rtol = 1e-12)
        @test isapprox(sum(Y.c.ρq_tot), q0; rtol = 1e-12)
        @test isapprox(sum(Y.c.ρe_tot), e0; rtol = 1e-12)
    end

    # 2. DryModel, 0M, 1M (Float32 & Float64) conservation + χ ≡ 1 preservation
    for (FT, mp, ode_name) in (
        (Float64, CA.DryModel(), CTS.ARS343()),
        (Float32, CA.EquilibriumMicrophysics0M(), CTS.SSP333()),
        (Float64, CA.NonEquilibriumMicrophysics1M(), CTS.ARS343()),
    )
        grid = CA.ColumnGrid(FT; context = ctx, z_elem = 20, z_max = 12000.0)
        params = CA.ClimaAtmosParameters(FT; microphysics_model = mp)
        sim = wave_core_simulation(
            grid,
            params;
            dt = FT(25),
            t_end = FT(75),
            microphysics_model = mp,
            ode_name,
            post_step_hook! = CA.step_vertical_scalar_transport!,
        )
        Y = sim.integrator.u
        p = sim.integrator.p
        z_f = Fields.coordinate_field(Y.f).z
        @. Y.f.u₃ = Geometry.Covariant3Vector(
            Geometry.WVector(FT(3.0) * sin(FT(π) * z_f / FT(12000))),
        )
        if !(mp isa CA.DryModel)
            @. Y.c.ρq_tot = FT(1e-5) * Y.c.ρ
        end
        if mp isa CA.NonEquilibriumMicrophysics1M
            # Populate nonzero condensates to exercise sedimenting_mass_names
            @. Y.c.ρq_lcl = FT(2e-6) * Y.c.ρ
            @. Y.c.ρq_icl = FT(1e-6) * Y.c.ρ
            @. Y.c.ρq_rai = FT(5e-7) * Y.c.ρ
            @. Y.c.ρq_sno = FT(5e-7) * Y.c.ρ
        end
        CA.set_precomputed_quantities!(Y, p, sim.integrator.t)
        m0 = sum(Y.c.ρ)
        e0 = sum(Y.c.ρe_tot)
        q0 = mp isa CA.DryModel ? zero(FT) : sum(Y.c.ρq_tot)
        ql0 = mp isa CA.NonEquilibriumMicrophysics1M ? sum(Y.c.ρq_lcl) : zero(FT)
        CA.solve_atmos!(sim)
        rtol = FT === Float32 ? FT(2e-5) : FT(1e-12)
        @test isapprox(sum(Y.c.ρ), m0; rtol)
        @test isapprox(sum(Y.c.ρe_tot), e0; rtol)
        if !(mp isa CA.DryModel)
            @test isapprox(sum(Y.c.ρq_tot), q0; rtol)
            # Uniform subsaturated q_tot stays uniform
            qt_ratio =
                vec(Array(parent(Y.c.ρq_tot))) ./
                (FT(1e-5) .* vec(Array(parent(Y.c.ρ))))
            @test maximum(abs, qt_ratio .- one(FT)) <= rtol
        end
        if mp isa CA.NonEquilibriumMicrophysics1M
            @test all(isfinite, Array(parent(Y.c.ρq_lcl)))
            @test isapprox(sum(Y.c.ρq_lcl), ql0; rtol)
        end
    end

    # 3. 3D BoxGrid with topography (`topography_flag = UseDerivative()`),
    #    covering both ARS343 (fused) and SSP333 (non-fused DSS fallback)
    for ode_name in (CTS.ARS343(), CTS.SSP333())
        FT = Float32
        grid = CA.BoxGrid(
            FT;
            context = ctx,
            x_elem = 2,
            y_elem = 2,
            x_max = 20e3,
            y_max = 20e3,
            z_elem = 10,
            z_max = 10e3,
            nh_poly = 2,
            topography = CA.CosineTopography{3, FT}(; h_max = 500.0, λ = 20e3),
        )
        params = CA.ClimaAtmosParameters(FT)
        sim = wave_core_simulation(
            grid,
            params;
            dt = FT(20),
            t_end = FT(40),
            microphysics_model = CA.EquilibriumMicrophysics0M(),
            ode_name,
        )
        Y = sim.integrator.u
        p = sim.integrator.p
        z_f = Fields.coordinate_field(Y.f).z
        @. Y.f.u₃ = Geometry.Covariant3Vector(
            Geometry.WVector(FT(1.5) * sin(FT(π) * z_f / FT(10e3))),
        )
        CA.set_precomputed_quantities!(Y, p, sim.integrator.t)
        m0 = sum(Y.c.ρ)
        e0 = sum(Y.c.ρe_tot)
        CA.solve_atmos!(sim)
        @test all(isfinite, Array(parent(Y.c.ρ)))
        @test all(isfinite, Array(parent(Y.c.ρe_tot)))
        @test isapprox(sum(Y.c.ρ), m0; rtol = FT(2e-5))
        @test isapprox(sum(Y.c.ρe_tot), e0; rtol = FT(2e-5))
    end

    # 4. advection_test = true (`zero_velocity_jacobian!` path)
    let
        FT = Float64
        grid = CA.ColumnGrid(FT; context = ctx, z_elem = 16, z_max = 10000.0)
        params = CA.ClimaAtmosParameters(FT)
        sim = wave_core_simulation(
            grid,
            params;
            dt = FT(20),
            t_end = FT(40),
            scm_setup = CA.SCMSetup(; advection_test = true),
        )
        CA.solve_atmos!(sim)
        @test all(isfinite, Array(parent(sim.integrator.u.c.ρ)))
        @test all(isfinite, Array(parent(sim.integrator.u.c.ρe_tot)))
    end

    # 5. Sharp 6 g/kg moisture-step post-ARK energy cancellation (C = 5.0):
    #    subtracting T_imp[i].c.ρe_tot in full and restoring the work
    #    flux limits spurious temperature changes at a moisture jump.
    let
        FT = Float64
        nz = 32
        z_max = 16000.0
        dz = z_max / nz
        dt = 360.0
        grid =
            CA.ColumnGrid(FT; context = ctx, z_elem = nz, z_max = z_max, z_stretch = false)
        params = CA.ClimaAtmosParameters(FT)
        max_dT = Dict{Symbol, Float64}()
        for alg in (:manual_sparse, :block_tridiagonal)
            sim = wave_core_simulation(
                grid,
                params;
                dt,
                t_end = 4 * dt,
                jacobian_algorithm = alg,
                microphysics_model = CA.EquilibriumMicrophysics0M(),
                post_step_hook! = CA.step_vertical_scalar_transport!,
            )
            Y = sim.integrator.u
            p = sim.integrator.p
            z_f = Fields.coordinate_field(Y.f).z
            z_c = Fields.coordinate_field(Y.c).z
            w_amp = 5.0 * dz / dt
            @. Y.f.u₃ = Geometry.Covariant3Vector(
                Geometry.WVector(w_amp * sin(FT(π) * z_f / z_max)^2),
            )
            @. Y.c.ρq_tot = Y.c.ρ * ifelse(z_c < 4000.0, FT(0.012), FT(0.006))
            CA.set_precomputed_quantities!(Y, p, sim.integrator.t)
            T0 = copy(Array(parent(p.precomputed.ᶜT)))
            e0 = sum(Y.c.ρe_tot)
            for _ in 1:4
                CTS.step!(sim.integrator)
                CA.set_precomputed_quantities!(Y, p, sim.integrator.t)
            end
            T1 = Array(parent(p.precomputed.ᶜT))
            max_dT[alg] = maximum(abs.(T1 .- T0))
            @test isapprox(sum(Y.c.ρe_tot), e0; rtol = 1e-12)
        end
        @test abs(max_dT[:block_tridiagonal] - max_dT[:manual_sparse]) < 0.2
    end

    # 6. Strong surface-converging downdraft (w = -2 m/s, stretched 79L 1M
    #    Float32, dt = 360 s): the state stays finite with positive density,
    #    and the downdraft decays.
    let
        FT = Float32
        nz = 79
        z_max = FT(60000.0)
        grid = CA.ColumnGrid(
            FT;
            context = ctx,
            z_elem = nz,
            z_max,
            dz_bottom = FT(28.0),
            dz_top = FT(3000.0),
            z_stretch = true,
        )
        mp = CA.NonEquilibriumMicrophysics1M()
        params = CA.ClimaAtmosParameters(FT; microphysics_model = mp)
        tp = CAP.thermodynamics_params(params)
        sim = wave_core_simulation(
            grid,
            params;
            dt = FT(360),
            t_end = FT(3600),
            microphysics_model = mp,
            post_step_hook! = CA.step_vertical_scalar_transport!,
        )
        Y = sim.integrator.u
        p = sim.integrator.p
        zf = vec(Array(parent(Fields.coordinate_field(Y.f).z)))
        zc = vec(Array(parent(Fields.coordinate_field(Y.c).z)))
        Φ = vec(Array(parent(p.core.ᶜΦ)))
        g33 =
            vec(Array(parent(Fields.local_geometry_field(Y.f).gⁱʲ.components.data.:9)))
        pr = Float64(101325.0)
        for k in 1:nz
            Tk = max(200.0, 300.0 - 6.5e-3 * Float64(zc[k]))
            qk = 0.01 * exp(-Float64(zc[k]) / 2500.0)
            Rm = TD.gas_constant_air(tp, FT(qk), FT(0), FT(0))
            if k > 1
                Tm = max(200.0, 300.0 - 6.5e-3 * Float64(zc[k - 1]))
                qm = 0.01 * exp(-Float64(zc[k - 1]) / 2500.0)
                Rmm = TD.gas_constant_air(tp, FT(qm), FT(0), FT(0))
                pr *= exp(
                    -0.5 *
                    (Float64(Φ[k]) - Float64(Φ[k - 1])) *
                    (1.0 / (Float64(Rmm) * Tm) + 1.0 / (Float64(Rm) * Tk)),
                )
            end
            ρk = FT(pr / (Float64(Rm) * Tk))
            ei = TD.internal_energy(tp, FT(Tk), FT(qk), FT(0), FT(0))
            parent(Y.c.ρ)[k, 1, 1, 1] = ρk
            parent(Y.c.ρq_tot)[k, 1, 1, 1] = ρk * FT(qk)
            parent(Y.c.ρe_tot)[k, 1, 1, 1] = ρk * (ei + Φ[k])
        end
        for k in 2:nz
            wk =
                -2.0f0 *
                exp(-((zf[k] - 1000.0f0) / 1200.0f0)^2) *
                (1.0f0 - exp(-zf[k] / 200.0f0)) *
                (1.0f0 - exp(-(z_max - zf[k]) / 1000.0f0))
            parent(Y.f.u₃.components.data.:1)[k, 1, 1, 1] = wk / sqrt(g33[k])
        end
        CA.set_precomputed_quantities!(Y, p, sim.integrator.t)
        CA.solve_atmos!(sim)
        @test all(isfinite, Array(parent(Y.c.ρ)))
        @test all(isfinite, Array(parent(Y.f.u₃.components.data.:1)))
        @test minimum(Array(parent(Y.c.ρ))) > 0
        w_end = abs.(vec(Array(parent(Y.f.u₃.components.data.:1)))) .* sqrt.(g33)
        @test maximum(w_end) < 0.05f0
    end

    # 7. Exact P_t = I parity vs ManualSparseJacobian on 1M with nonzero
    #    condensates (validates diagonal-P_t condensate Schur complement) and
    #    nonzero face-1 boundary RHS.
    let
        FT = Float64
        nz = 16
        grid = CA.ColumnGrid(FT; context = ctx, z_elem = nz, z_max = 10000.0)
        mp = CA.NonEquilibriumMicrophysics1M()
        params = CA.ClimaAtmosParameters(FT; microphysics_model = mp)
        sim = wave_core_simulation(grid, params; dt = 60.0, microphysics_model = mp)
        Y = sim.integrator.u
        p = sim.integrator.p
        t = sim.integrator.t
        fill!(Y.f.u₃, Geometry.Covariant3Vector(0.0))
        @. Y.c.ρq_tot = Y.c.ρ * 0.015
        @. Y.c.ρq_lcl = Y.c.ρ * 0.002
        @. Y.c.ρq_icl = Y.c.ρ * 0.001
        @. Y.c.ρq_rai = Y.c.ρ * 0.0015
        @. Y.c.ρq_sno = Y.c.ρ * 0.0005
        block_jacobian = CA.dynamics_cache(sim.integrator).newtons_method_cache.j
        manual_jacobian = CA.Jacobian(CA.ManualSparseJacobian(), Y, p.atmos)
        dtγ = 60.0 * CA.dynamics_cache(sim.integrator).tableau.a_imp[2, 2]
        R = zero(Y)
        z_c = Fields.coordinate_field(Y.c).z
        @. R.c.ρ = 1e-3 * (1.0 + 0.3 * sin(π * z_c / 10000.0))
        @. R.c.ρe_tot = 100.0 * (1.0 - 0.4 * cos(π * z_c / 10000.0))
        @. R.c.ρq_tot = 1e-5 * (1.0 + 0.2 * sin(2π * z_c / 10000.0))
        @. R.c.ρq_lcl = 1e-6 * (1.0 + 0.5 * z_c / 10000.0)
        @. R.c.ρq_icl = -5e-7 * (1.0 - 0.3 * z_c / 10000.0)
        @. R.c.ρq_rai = 8e-7 * sin(π * z_c / 10000.0)
        @. R.c.ρq_sno = -3e-7 * cos(π * z_c / 10000.0)
        @. Y.c.uₕ = Geometry.Covariant12Vector(10.0, -5.0)
        @. R.c.uₕ = Geometry.Covariant12Vector(0.2, -0.1)
        CA.set_precomputed_quantities!(Y, p, t)
        CA.set_implicit_precomputed_quantities!(Y, p, t)
        CA.update_jacobian!(block_jacobian, Y, p, dtγ, t)
        CA.update_jacobian!(manual_jacobian, Y, p, dtγ, t)
        parent(R.f.u₃.components.data.:1)[1, 1, 1, 1] = 0.25
        parent(R.f.u₃.components.data.:1)[end, 1, 1, 1] = -0.15
        ΔY_block = zero(Y)
        ΔY_manual = zero(Y)
        LinearAlgebra.ldiv!(ΔY_block, block_jacobian, R)
        LinearAlgebra.ldiv!(ΔY_manual, manual_jacobian, R)
        for fname in (:ρ, :ρe_tot, :ρq_tot, :ρq_lcl, :ρq_icl, :ρq_rai, :ρq_sno)
            f_block = getproperty(ΔY_block.c, fname)
            f_manual = getproperty(ΔY_manual.c, fname)
            @test norm(f_block .- f_manual) / max(norm(f_manual), 1e-12) < 1e-10
        end
        @test norm(ΔY_block.f.u₃ .- ΔY_manual.f.u₃) / norm(ΔY_manual.f.u₃) < 1e-10
        @test parent(ΔY_block.f.u₃.components.data.:1)[1, 1, 1, 1] ≈ -0.25 atol = 1e-12
        @test parent(ΔY_block.f.u₃.components.data.:1)[end, 1, 1, 1] ≈ 0.15 atol = 1e-12

        @testset "Finite-CFL dense 1M solve" begin
            # Keep both boundary rows and isolate the vertical system.
            fill!(R.c.uₕ, Geometry.Covariant12Vector(0.0, 0.0))
            z_f = Fields.coordinate_field(Y.f).z
            g33 = Fields.local_geometry_field(Y.f).gⁱʲ.components.data.:9
            @. Y.f.u₃ =
                Geometry.Covariant3Vector(10.0 * sinpi(z_f / 10000.0) / sqrt(g33))
            CA.set_precomputed_quantities!(Y, p, t)
            CA.set_implicit_precomputed_quantities!(Y, p, t)
            CA.update_jacobian!(block_jacobian, Y, p, dtγ, t)
            LinearAlgebra.ldiv!(ΔY_block, block_jacobian, R)

            blocks = CA.first_column_block_arrays(block_jacobian.alg, Y, p, dtγ, t)
            P_t = MatrixFields.column_field2array(block_jacobian.cache.P_t)
            @test maximum(diag(P_t)) > 1.2
            u = @name(f.u₃.components.data.:1)
            names = (
                @name(c.ρ),
                @name(c.ρe_tot),
                @name(c.ρq_tot),
                @name(c.ρq_lcl),
                @name(c.ρq_icl),
                @name(c.ρq_rai),
                @name(c.ρq_sno)
            )
            faces = (length(names) * nz + 1):((length(names) + 1) * nz + 1)
            J = zeros(FT, last(faces), last(faces))
            J[faces, faces] .= blocks[(u, u)]
            correction = zeros(FT, nz + 1, nz + 1)
            for (i, name) in enumerate(names)
                rows = ((i - 1) * nz + 1):(i * nz)
                J[rows, rows] .= -P_t
                J[rows, faces] .= blocks[(name, u)]
                J[faces, rows] .= blocks[(u, name)]
                if i > 3
                    # Only the velocity Schur term uses diag(P_t)⁻¹.
                    C = blocks[(name, u)]
                    correction .+=
                        blocks[(u, name)] * ((Diagonal(diag(P_t)) \ C) - (P_t \ C))
                end
            end
            pack(X) = vcat(
                map(name -> vec(parent(MatrixFields.get_field(X, name))), (names..., u))...,
            )
            rhs = pack(R)
            full = J \ rhs
            J[faces, faces] .+= correction
            approx = J \ rhs
            actual = pack(ΔY_block)
            # Compare fields separately so energy cannot mask tracer errors.
            # The diagonal Schur approximation differs most for snow
            # (1.92% here). The 3% bound is specific to this profile;
            # the implementation must match the reduced solve to roundoff.
            for (i, name) in enumerate((names..., u))
                rows = name == u ? faces : (((i - 1) * nz + 1):(i * nz))
                @test actual[rows] ≈ approx[rows] rtol = 1e-10
                @test actual[rows] ≈ full[rows] rtol = 0.03
            end
        end
    end

    # 8. DryModel (B = 3) parity at P_t = I and allocation check.
    let
        FT = Float64
        grid = CA.ColumnGrid(FT; context = ctx, z_elem = 16, z_max = 10000.0)
        params = CA.ClimaAtmosParameters(FT)
        sim = wave_core_simulation(
            grid,
            params;
            dt = 60.0,
            microphysics_model = CA.DryModel(),
        )
        Y = sim.integrator.u
        p = sim.integrator.p
        t = sim.integrator.t
        fill!(Y.f.u₃, Geometry.Covariant3Vector(0.0))
        CA.set_precomputed_quantities!(Y, p, t)
        CA.set_implicit_precomputed_quantities!(Y, p, t)
        block_jacobian = CA.dynamics_cache(sim.integrator).newtons_method_cache.j
        manual_jacobian = CA.Jacobian(CA.ManualSparseJacobian(), Y, p.atmos)
        dtγ = 25.0
        CA.update_jacobian!(block_jacobian, Y, p, dtγ, t)
        CA.update_jacobian!(manual_jacobian, Y, p, dtγ, t)
        R = zero(Y)
        @. R.c.ρ = 1e-3
        @. R.c.ρe_tot = 100.0
        ΔY_block = zero(Y)
        ΔY_manual = zero(Y)
        LinearAlgebra.ldiv!(ΔY_block, block_jacobian, R)
        LinearAlgebra.ldiv!(ΔY_manual, manual_jacobian, R)
        @test norm(ΔY_block.c.ρ .- ΔY_manual.c.ρ) / norm(ΔY_manual.c.ρ) < 1e-10
        @test norm(ΔY_block.c.ρe_tot .- ΔY_manual.c.ρe_tot) / norm(ΔY_manual.c.ρe_tot) <
              1e-10
        check_jacobian_allocations(block_jacobian, Y, p, dtγ, t)
    end

    # 9. PlaneGrid with topography exercises the four-component metric.
    let
        FT = Float64
        grid = CA.PlaneGrid(
            FT;
            context = ctx,
            x_elem = 2,
            x_max = 20e3,
            z_elem = 8,
            z_max = 10e3,
            nh_poly = 2,
            z_stretch = false,
            topography = CA.CosineTopography{2, FT}(; h_max = 300.0, λ = 20e3),
        )
        params = CA.ClimaAtmosParameters(FT)
        sim = wave_core_simulation(
            grid,
            params;
            dt = 20.0,
            microphysics_model = CA.EquilibriumMicrophysics0M(),
        )
        Y = sim.integrator.u
        p = sim.integrator.p
        t = sim.integrator.t
        fill!(Y.f.u₃, Geometry.Covariant3Vector(0.0))
        CA.set_precomputed_quantities!(Y, p, t)
        CA.set_implicit_precomputed_quantities!(Y, p, t)
        block_jacobian = CA.dynamics_cache(sim.integrator).newtons_method_cache.j
        manual_jacobian = CA.Jacobian(CA.ManualSparseJacobian(), Y, p.atmos)
        dtγ = 20.0 * CA.dynamics_cache(sim.integrator).tableau.a_imp[2, 2]
        CA.update_jacobian!(block_jacobian, Y, p, dtγ, t)
        CA.update_jacobian!(manual_jacobian, Y, p, dtγ, t)
        R = zero(Y)
        @. R.c.ρ = 1e-3
        @. R.c.ρe_tot = 100.0
        @. R.c.ρq_tot = 1e-5
        ΔY_block = zero(Y)
        ΔY_manual = zero(Y)
        LinearAlgebra.ldiv!(ΔY_block, block_jacobian, R)
        LinearAlgebra.ldiv!(ΔY_manual, manual_jacobian, R)
        @test all(isfinite, Array(parent(ΔY_block.c.ρ)))
        @test norm(ΔY_block.c.ρ .- ΔY_manual.c.ρ) / norm(ΔY_manual.c.ρ) < 1e-10
        @test norm(ΔY_block.c.ρe_tot .- ΔY_manual.c.ρe_tot) / norm(ΔY_manual.c.ρe_tot) <
              1e-10
        @test norm(ΔY_block.f.u₃ .- ΔY_manual.f.u₃) / norm(ΔY_manual.f.u₃) < 1e-10
    end
end

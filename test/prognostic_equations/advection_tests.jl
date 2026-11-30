#=
Advection operator tests for ClimaAtmos.jl

Impenetrable boundary condition: the state filter must ensure ᶠu³ = 0 at
both the surface and model top. Over sloped terrain-following coordinates
this is non-trivial because the horizontal wind projects onto the vertical
contravariant component (ᶠuₕ³ ≠ 0).

See set_boundary_velocities! in src/cache/precomputed_quantities.jl.
=#

using Test
import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: DataLayouts, Fields, Spaces, Geometry
const TD = CA.TD

include("../test_helpers.jl")

@testset "Updraft sedimentation mass and energy consistency" begin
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
            "edmfx_vertical_diffusion" => false,
            "edmfx_nh_pressure" => true,
            "implicit_diffusion" => false,
            "prognostic_tke" => false,
            "microphysics_model" => "1M",
            "z_max" => 3000.0,
            "z_elem" => 15,
            "z_stretch" => false,
            "dt" => "10secs",
            "t_end" => "10secs",
            "ode_algo" => "ARS343",
            "output_default_diagnostics" => false,
        );
        job_id = "advection_updraft_sed_mse_test",
    )
    (; Y, p) = generate_test_simulation(config)
    FT = eltype(Y)
    thp = CAP.thermodynamics_params(p.params)
    ᶜz = Fields.coordinate_field(Y.c).z
    sgsʲ = Y.c.sgsʲs.:(1)
    arr(field) = Array(parent(field))

    # With the updraft velocity, buoyancy anomaly, and the entrainment,
    # detrainment, and surface sources zeroed, sedimentation is the only
    # process in edmfx_sgs_vertical_advection_tendency!, in the analytic ρa
    # solve, and in the updraft scalar rows of the Jacobian.
    fill!(Y.f.sgsʲs.:(1).u₃, Geometry.Covariant3Vector(FT(0)))
    fill!(p.precomputed.ᶠu³ʲs.:(1), Geometry.Contravariant3Vector(FT(0)))
    # The Jacobian advects the updraft equations with `ᶠwʲ_maxs`, which
    # `update_jacobian!` fills and the tests below bypass.
    fill!(p.precomputed.ᶠwʲ_maxs.:(1), FT(0))
    for name in (
        :ᶜρ_diffʲs,
        :ᶜentr_vel_scaleʲs,
        :ᶜentr_nonvel_rateʲs,
        :ᶜturb_entrʲs,
        :sfc_mass_flux_sourceʲs,
    )
        fill!(getproperty(p.precomputed, name).:(1), FT(0))
    end
    @. sgsʲ.ρa = FT(0.1) * p.precomputed.ᶜρʲs.:(1)

    # Updraft and grid-mean terminal-velocity fields of each species.
    velocity_fields = (;
        q_lcl = (:ᶜwₗʲs, :ᶜwₗ),
        q_icl = (:ᶜwᵢʲs, :ᶜwᵢ),
        q_rai = (:ᶜwᵣʲs, :ᶜwᵣ),
        q_sno = (:ᶜwₛʲs, :ᶜwₛ),
    )
    liquid = (
        (;
            name = :q_lcl, state = CA.@name(c.sgsʲs.:(1).q_lcl),
            scale = FT(5e-4), depth = FT(800), w = FT(0.5),
        ),
        (;
            name = :q_rai, state = CA.@name(c.sgsʲs.:(1).q_rai),
            scale = FT(1e-3), depth = FT(1000), w = FT(4),
        ),
    )
    ice = (
        (;
            name = :q_icl, state = CA.@name(c.sgsʲs.:(1).q_icl),
            scale = FT(3e-4), depth = FT(900), w = FT(0.3),
        ),
        (;
            name = :q_sno, state = CA.@name(c.sgsʲs.:(1).q_sno),
            scale = FT(8e-4), depth = FT(1100), w = FT(1.5),
        ),
    )

    jac_cache = CA.jacobian_cache(CA.ManualSparseJacobian(), Y, p.atmos)
    matrix = jac_cache.matrix.matrix
    Yₜ = similar(Y)
    S = similar(sgsʲ.ρa)
    r = similar(sgsʲ.ρa)
    dtγ = FT(10)
    turbconv_model = p.atmos.turbconv_model

    # Sedimentation mass source S = Σ_μ vtt_μ of the updraft.
    function sedimentation_mass_source!(S)
        fill!(S, FT(0))
        CA.foreach_updraft_sedimentation(Y, p, 1) do vtt, _, _, _, _, _, _
            @. S += vtt
        end
        return S
    end
    # Tʲ from mse and the water partition, as
    # `set_prognostic_edmf_precomputed_quantities_draft_thermo!` diagnoses it,
    # with ρʲ held fixed.
    function diagnose_draft_temperature!()
        (; ᶜTʲs, ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs) = p.precomputed
        @. ᶜq_liqʲs.:(1) = max(0, sgsʲ.q_lcl + sgsʲ.q_rai)
        @. ᶜq_iceʲs.:(1) = max(0, sgsʲ.q_icl + sgsʲ.q_sno)
        @. ᶜq_tot_nonnegʲs.:(1) =
            max(ᶜq_liqʲs.:(1) + ᶜq_iceʲs.:(1), sgsʲ.q_tot)
        @. ᶜTʲs.:(1) = TD.air_temperature(
            thp,
            TD.ph(),
            sgsʲ.mse - p.core.ᶜΦ,
            ᶜq_tot_nonnegʲs.:(1),
            ᶜq_liqʲs.:(1),
            ᶜq_iceʲs.:(1),
        )
        return nothing
    end
    function mse_and_q_tot_tendencies()
        fill!(Yₜ, FT(0))
        CA.edmfx_sgs_vertical_advection_tendency!(Yₜ, Y, p, FT(0), turbconv_model)
        return (
            copy(arr(Yₜ.c.sgsʲs.:(1).mse)),
            copy(arr(Yₜ.c.sgsʲs.:(1).q_tot)),
        )
    end

    # The two `active` species of one phase have non-uniform updraft profiles
    # and positive terminal velocities, and the grid mean has the same
    # specific humidity, so the environment residual flux is positive; the
    # other two species are zero. The budgets use the phase enthalpy `h_cond`.
    S_h = similar(sgsʲ.ρa)
    function check_sedimentation_budgets(active, h_cond)
        for (name, (wʲ, w_gs)) in pairs(velocity_fields)
            fill!(getproperty(sgsʲ, name), FT(0))
            fill!(getproperty(Y.c, Symbol(:ρ, name)), FT(0))
            fill!(getproperty(p.precomputed, wʲ).:(1), FT(0))
            fill!(getproperty(p.precomputed, w_gs), FT(0))
        end
        for s in active
            q = getproperty(sgsʲ, s.name)
            @. q = s.scale * exp(-(ᶜz) / s.depth)
            ρq = getproperty(Y.c, Symbol(:ρ, s.name))
            @. ρq = Y.c.ρ * q
            (wʲ, w_gs) = velocity_fields[s.name]
            fill!(getproperty(p.precomputed, wʲ).:(1), s.w)
            fill!(getproperty(p.precomputed, w_gs), s.w)
        end

        fill!(Yₜ, FT(0))
        CA.edmfx_sgs_vertical_advection_tendency!(
            Yₜ,
            Y,
            p,
            FT(0),
            p.atmos.turbconv_model,
        )
        sedimentation_mass_source!(S)

        fill!(S_h, FT(0))
        ᶜh_condʲ = @. h_cond(thp, p.precomputed.ᶜTʲs.:(1)) + p.core.ᶜΦ
        ᶜh_cond⁰ = @. h_cond(thp, p.precomputed.ᶜT⁰) + p.core.ᶜΦ
        CA.foreach_updraft_sedimentation(
            Y,
            p,
            1,
        ) do vtt, _, ᶜqʲ, ᶜwʲ, ᶜa, ᶠJ, ᶜρ⁰w⁰χ⁰
            CA.updraft_sedimentation!(
                vtt,
                p.precomputed.ᶜρʲs.:(1),
                ᶜwʲ,
                ᶜa,
                (@. ᶜqʲ * ᶜh_condʲ),
                ᶠJ,
                (@. ᶜρ⁰w⁰χ⁰ * ᶜh_cond⁰),
            )
            @. S_h += vtt
        end

        ρa, q_tot, mse, S_arr = arr(sgsʲ.ρa), arr(sgsʲ.q_tot), arr(sgsʲ.mse), arr(S)
        q_cond = sum(arr(getproperty(sgsʲ, s.name)) for s in active)
        q_cond_tend =
            sum(arr(getproperty(Yₜ.c.sgsʲs.:(1), s.name)) for s in active)

        # Flux-form budgets with ∂ₜ(ρa) = S: ∂ₜ(ρa χ) = ρa ∂ₜχ + χ S equals
        # S for water and condensate and S_h for static energy.
        @test maximum(abs, S_arr) > 0
        @test ρa .* arr(Yₜ.c.sgsʲs.:(1).q_tot) .+ q_tot .* S_arr ≈ S_arr rtol =
            1e-10
        @test ρa .* q_cond_tend .+ q_cond .* S_arr ≈ S_arr rtol = 1e-10
        @test ρa .* arr(Yₜ.c.sgsʲs.:(1).mse) .+ mse .* S_arr ≈ arr(S_h) rtol =
            1e-10

        # The rate r = Σ_μ Δq_μ / dtγ takes one linearized backward-Euler step
        # of each species' sedimentation, so r = ρ̂⁻¹ S(q + r dtγ) species by
        # species, here at Courant numbers w dtγ / Δz of about 0.2 and 10.
        ᶜinv_ρ̂ = @. CA.specific(
            FT(1),
            sgsʲ.ρa,
            FT(0),
            p.precomputed.ᶜρʲs.:(1),
            turbconv_model,
        )
        # Zero terminal velocities isolate one species.
        function velocity(s)
            (wʲ, w_gs) = velocity_fields[s.name]
            return (
                getproperty(p.precomputed, wʲ).:(1),
                getproperty(p.precomputed, w_gs),
            )
        end
        for dtγ_test in (dtγ, FT(500))
            r_sum = zeros(FT, size(arr(r)))
            for s in active
                others = filter(o -> o.name != s.name, active)
                for o in others, w in velocity(o)
                    fill!(w, FT(0))
                end
                q = getproperty(sgsʲ, s.name)
                q_old = copy(q)
                CA.updraft_sedimentation_rate!(r, Y, p, 1, dtγ_test)
                @test maximum(abs, arr(r)) > 0
                r_sum .+= arr(r)
                @. q = q_old + r * dtγ_test
                @test minimum(arr(q)) >= 0
                sedimentation_mass_source!(S)
                @test arr(r) ≈ arr(S) .* arr(ᶜinv_ρ̂) rtol = 1e-10
                @. q = q_old
                for o in others, w in velocity(o)
                    fill!(w, o.w)
                end
            end
            CA.updraft_sedimentation_rate!(r, Y, p, 1, dtγ_test)
            @test arr(r) ≈ r_sum rtol = 1e-10
        end
        sedimentation_mass_source!(S)

        # With every other ρa process zeroed, the ρa tendency is the
        # sedimentation mass source r ρa over the stage window p.dtγ.
        CA.updraft_sedimentation_rate!(r, Y, p, 1, p.dtγ)
        fill!(Yₜ, FT(0))
        # The state and the velocities were set without the implicit cache,
        # which marks the rate that the ρa tendency reads out of date.
        p.scratch.updraft_sedimentation_rate_is_stale[] = true
        CA.sgs_ρa_implicit_tendency!(Yₜ, Y, p, FT(0), turbconv_model)
        @test maximum(abs, arr(r)) > 0
        @test arr(Yₜ.c.sgsʲs.:(1).ρa) ≈ arr(r) .* arr(sgsʲ.ρa) rtol = 1e-10

        # The (mse, mse), (mse, q_μ), and (q_tot, q_μ) blocks match central
        # differences of the tendencies in a smooth direction, with Tʲ
        # rediagnosed and ρʲ held fixed. The blocks contain dtγ ∂T/∂Y - I for
        # dtγ = 1 and omit the dilution diagonal -ρ̂⁻¹ S of the (mse, mse)
        # block.
        diagnose_draft_temperature!()
        CA.update_sgs_advection_jacobian!(matrix, Y, p, FT(1), CA.IgnoreDerivative())
        ᶜv = @. sin(ᶜz / FT(700)) + FT(0.5)
        mse_state = CA.@name(c.sgsʲs.:(1).mse)
        for (state, χ) in (
            (mse_state, sgsʲ.mse),
            map(s -> (s.state, getproperty(sgsʲ, s.name)), active)...,
        )
            χ_old = copy(χ)
            δ = FT(1e-6) * maximum(abs, arr(χ_old))
            @. χ = χ_old + δ * ᶜv
            diagnose_draft_temperature!()
            (mse_plus, q_tot_plus) = mse_and_q_tot_tendencies()
            @. χ = χ_old - δ * ᶜv
            diagnose_draft_temperature!()
            (mse_minus, q_tot_minus) = mse_and_q_tot_tendencies()
            @. χ = χ_old
            diagnose_draft_temperature!()
            ∂mse = matrix[mse_state, state]
            Jv = arr(@. ∂mse * ᶜv)
            if state == mse_state
                Jv .+= arr(ᶜv) .- arr(ᶜinv_ρ̂) .* arr(S) .* arr(ᶜv)
            end
            fd = (mse_plus .- mse_minus) ./ (2δ)
            @test maximum(abs, fd) > 0
            @test Jv ≈ fd rtol = 1e-6
            state == mse_state && continue
            ∂q_tot = matrix[CA.@name(c.sgsʲs.:(1).q_tot), state]
            fd_q_tot = (q_tot_plus .- q_tot_minus) ./ (2δ)
            @test maximum(abs, fd_q_tot) > 0
            @test arr(@. ∂q_tot * ᶜv) ≈ fd_q_tot rtol = 1e-6
        end
        return ᶜinv_ρ̂
    end

    check_sedimentation_budgets(liquid, TD.enthalpy_liquid)
    check_sedimentation_budgets(ice, TD.enthalpy_ice)

    # Lateral entrainment branch (∂_z a < 0, downward-widening updraft):
    # 1. When updraft and environment have identical uniform ρ, w, q_μ, and T,
    #    the vertical flux convergence and the lateral environment influx cancel
    #    at interior levels.
    ρ_orig = copy(Y.c.ρ)
    ρʲ_orig = copy(p.precomputed.ᶜρʲs.:(1))
    T⁰_orig = copy(p.precomputed.ᶜT⁰)
    fill!(Y.c.ρ, FT(1))
    fill!(p.precomputed.ᶜρʲs.:(1), FT(1))
    @. sgsʲ.ρa = (FT(0.25) - FT(0.15) * (ᶜz / FT(3000))) * p.precomputed.ᶜρʲs.:(1)
    for (name, (wʲ, w_gs)) in pairs(velocity_fields)
        fill!(getproperty(sgsʲ, name), FT(0))
        fill!(getproperty(Y.c, Symbol(:ρ, name)), FT(0))
        fill!(getproperty(p.precomputed, wʲ).:(1), FT(0))
        fill!(getproperty(p.precomputed, w_gs), FT(0))
    end
    fill!(sgsʲ.q_rai, FT(1e-3))
    @. Y.c.ρq_rai = Y.c.ρ * sgsʲ.q_rai
    fill!(p.precomputed.ᶜwᵣʲs.:(1), FT(4))
    fill!(p.precomputed.ᶜwᵣ, FT(4))
    CA.foreach_updraft_sedimentation(Y, p, 1) do vtt, name, _, _, _, _, _
        name == CA.@name(q_rai) &&
            @test maximum(abs, arr(vtt)[2:(end - 1)]) <= 100 * eps(FT)
    end
    sedimentation_mass_source!(S)
    @test maximum(abs, arr(S)[2:(end - 1)]) <= 100 * eps(FT)
    # Clamping of negative residual environment flux density: when ρq_gs = 0
    # while qʲ > 0 and ∂_z a < 0, the residual is negative everywhere and
    # ᶜρ⁰w⁰χ⁰ is clamped to 0.
    fill!(Y.c.ρq_rai, FT(0))
    CA.foreach_updraft_sedimentation(Y, p, 1) do _, name, _, _, _, _, ᶜρ⁰w⁰χ⁰
        name == CA.@name(q_rai) &&
            @test all(iszero, arr(Base.materialize(ᶜρ⁰w⁰χ⁰)))
    end

    # 2. With non-uniform profiles, ∂_z a < 0, and T⁰ ≠ Tʲ, the flux-form mass,
    #    condensate, and mse budgets hold and the mse tendency depends on T⁰.
    @. Y.c.ρ = ρ_orig
    @. p.precomputed.ᶜρʲs.:(1) = ρʲ_orig
    @. sgsʲ.ρa = (FT(0.25) - FT(0.15) * (ᶜz / FT(3000))) * p.precomputed.ᶜρʲs.:(1)
    @. p.precomputed.ᶜT⁰ = p.precomputed.ᶜTʲs.:(1) - FT(5)
    check_sedimentation_budgets(liquid, TD.enthalpy_liquid)
    mse_tend_cold_env = copy(arr(Yₜ.c.sgsʲs.:(1).mse))
    @. p.precomputed.ᶜT⁰ = p.precomputed.ᶜTʲs.:(1) + FT(5)
    check_sedimentation_budgets(liquid, TD.enthalpy_liquid)
    @test !(arr(Yₜ.c.sgsʲs.:(1).mse) ≈ mse_tend_cold_env)
    ᶜinv_ρ̂ = check_sedimentation_budgets(ice, TD.enthalpy_ice)

    # 3. The lateral Jacobian diagonal vanishes where the residual environment
    #    flux is clamped: zeroing the grid-mean snow removes exactly the
    #    unclamped lateral coefficient from the (q_tot, q_sno) block and leaves
    #    the off-diagonals unchanged.
    q_sno_state = CA.@name(c.sgsʲs.:(1).q_sno)
    CA.update_sgs_advection_jacobian!(matrix, Y, p, FT(1), CA.IgnoreDerivative())
    ∂q_tot_open = copy(matrix[CA.@name(c.sgsʲs.:(1).q_tot), q_sno_state])
    ᶜρʲ = p.precomputed.ᶜρʲs.:(1)
    ᶜa = @. sgsʲ.ρa / ᶜρʲ
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    ᶜ∂a∂z = @. CA.ᶜprecipdivᵥ(
        CA.CT3(
            p.core.ᶠ∂ξ³∂x³ *
            (CA.ᶠinterp(ᶜJ) / ᶠJ * CA.ᶠtop_bias(CA.draft_area(sgsʲ.ρa, ᶜρʲ))),
        ),
    )
    ᶜwʲ = p.precomputed.ᶜwₛʲs.:(1)
    ᶜlateral_open = @. ᶜinv_ρ̂ * (1 - sgsʲ.q_tot) *
       ifelse(
           ᶜ∂a∂z < 0,
           ᶜ∂a∂z * ᶜa * ᶜρʲ * ᶜwʲ / max(1 - ᶜa, eps(FT)),
           FT(0),
       )
    @test maximum(abs, arr(ᶜlateral_open)) > 0
    fill!(Y.c.ρq_sno, FT(0))
    CA.update_sgs_advection_jacobian!(matrix, Y, p, FT(1), CA.IgnoreDerivative())
    ∂q_tot_clamped = matrix[CA.@name(c.sgsʲs.:(1).q_tot), q_sno_state]
    expected_clamped =
        @. ∂q_tot_open - CA.DiagonalMatrixRow(ᶜlateral_open)
    @test arr(∂q_tot_clamped) ≈ arr(expected_clamped) rtol = 1e-10
    @. p.precomputed.ᶜT⁰ = T⁰_orig
end

@testset "Column-max velocity in sedimentation Jacobian super-diagonal" begin
    # Non-uniform rain shaft: `q_raiʲ` and `wᵣʲ` are nonzero only in the upper
    # half of the column. With a pointwise `-wʲ` super-diagonal the Jacobian
    # block collapses in the empty cells below the shaft; the running column
    # max keeps it nonzero so one Newton step can transport `q_rai` across
    # those cells at CFL > 1.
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
            "edmfx_vertical_diffusion" => false,
            "edmfx_nh_pressure" => true,
            "implicit_diffusion" => false,
            "prognostic_tke" => false,
            "microphysics_model" => "1M",
            # A cloud ice velocity that varies in space, which the Jacobian
            # replaces with its running column max (a `Fixed` one is uniform).
            "cloud_ice_terminal_velocity" => "Chen2022",
            "z_max" => 3000.0,
            "z_elem" => 15,
            "z_stretch" => false,
            "dt" => "10secs",
            "t_end" => "10secs",
            "ode_algo" => "SSP333",
            "edmfx_filter" => true,
            "output_default_diagnostics" => false,
        );
        job_id = "advection_column_max_test",
    )
    (; Y, p) = generate_test_simulation(config)
    FT = eltype(Y)
    sgsʲ = Y.c.sgsʲs.:(1)
    arr(field) = Array(parent(field))

    # Zero updraft velocity and entrainment/detrainment so only sedimentation
    # contributes to the (q_rai, q_rai) super-diagonal; set ρaʲ to 10% of ρʲ.
    fill!(Y.f.sgsʲs.:(1).u₃, Geometry.Covariant3Vector(FT(0)))
    fill!(p.precomputed.ᶠu³ʲs.:(1), Geometry.Contravariant3Vector(FT(0)))
    for name in (
        :ᶜρ_diffʲs,
        :ᶜentr_vel_scaleʲs,
        :ᶜentr_nonvel_rateʲs,
        :sfc_mass_flux_sourceʲs,
    )
        fill!(getproperty(p.precomputed, name).:(1), FT(0))
    end
    @. sgsʲ.ρa = FT(0.1) * p.precomputed.ᶜρʲs.:(1)

    # Build a shaft: non-zero only in the upper half.
    velocity_fields = (;
        q_lcl = (:ᶜwₗʲs, :ᶜwₗ),
        q_icl = (:ᶜwᵢʲs, :ᶜwᵢ),
        q_rai = (:ᶜwᵣʲs, :ᶜwᵣ),
        q_sno = (:ᶜwₛʲs, :ᶜwₛ),
    )
    for (name, (wʲ, w_gs)) in pairs(velocity_fields)
        fill!(getproperty(sgsʲ, name), FT(0))
        fill!(getproperty(Y.c, Symbol(:ρ, name)), FT(0))
        fill!(getproperty(p.precomputed, wʲ).:(1), FT(0))
        fill!(getproperty(p.precomputed, w_gs), FT(0))
    end
    n = size(arr(sgsʲ.q_rai), 1)
    shaft_start = n ÷ 2 + 1
    q_rai_vals = arr(sgsʲ.q_rai)
    q_rai_vals[shaft_start:n, :, :, :, :] .= FT(1e-3)
    parent(sgsʲ.q_rai) .= q_rai_vals
    @. Y.c.ρq_rai = Y.c.ρ * sgsʲ.q_rai
    w_vals = arr(p.precomputed.ᶜwᵣʲs.:(1))
    w_vals[shaft_start:n, :, :, :, :] .= FT(4)
    parent(p.precomputed.ᶜwᵣʲs.:(1)) .= w_vals
    parent(p.precomputed.ᶜwᵣ) .= w_vals

    # running_column_max: at each cell i, the value is max of w over cells ≥ i.
    w_max = similar(p.precomputed.ᶜwᵣʲs.:(1))
    DataLayouts.foreach_column(w_max, p.precomputed.ᶜwᵣʲs.:(1)) do w_max, w
        ᶜw_max = CA.running_column_max(w)
        @. w_max = ᶜw_max
    end
    w_max_vals = arr(w_max)
    for i in 1:n
        @test w_max_vals[i, 1, 1, 1, 1] ≈
              maximum(w_vals[i:n, 1, 1, 1, 1])
    end
    @test all(w_max_vals[1:(shaft_start - 1), 1, 1, 1, 1] .== FT(4))
    @test w_max_vals[n, 1, 1, 1, 1] == FT(4)

    # Build the SGS Jacobian with the column-max super-diagonal and extract
    # the (q_rai, q_rai) block's super-diagonal via a probe `v`: `(M v)[i] =
    # M[i, i+1]` when `v[i+1] = 1` and `v[k] = 0` otherwise. The empty cells
    # below the shaft must have nonzero super-diagonal.
    jac_cache = CA.jacobian_cache(CA.ManualSparseJacobian(), Y, p.atmos)
    matrix = jac_cache.matrix.matrix
    CA.update_sgs_advection_jacobian!(matrix, Y, p, FT(1), CA.IgnoreDerivative())
    q_rai_state = CA.@name(c.sgsʲs.:(1).q_rai)
    ∂q_rai = matrix[q_rai_state, q_rai_state]
    ᶜprobe = similar(sgsʲ.q_rai)
    ᶜMv = similar(sgsʲ.q_rai)
    for i in 1:(shaft_start - 1)
        fill!(ᶜprobe, FT(0))
        probe_vals = arr(ᶜprobe)
        probe_vals[i + 1, :, :, :, :] .= FT(1)
        parent(ᶜprobe) .= probe_vals
        @. ᶜMv = ∂q_rai * ᶜprobe
        @test arr(ᶜMv)[i, 1, 1, 1, 1] != FT(0)
    end

    # Updraft snow and cloud-ice shafts: same geometry, verify (q_sno, q_sno)
    # and (q_icl, q_icl) super-diagonals are nonzero in every empty cell below
    # the shaft.
    for (name, (wʲ, w_gs)) in pairs(velocity_fields)
        fill!(getproperty(sgsʲ, name), FT(0))
        fill!(getproperty(Y.c, Symbol(:ρ, name)), FT(0))
        fill!(getproperty(p.precomputed, wʲ).:(1), FT(0))
        fill!(getproperty(p.precomputed, w_gs), FT(0))
    end
    q_sno_vals = zeros(FT, size(arr(sgsʲ.q_sno)))
    q_sno_vals[shaft_start:n, :, :, :, :] .= FT(5e-4)
    parent(sgsʲ.q_sno) .= q_sno_vals
    @. Y.c.ρq_sno = Y.c.ρ * sgsʲ.q_sno
    ws_vals = zeros(FT, size(arr(p.precomputed.ᶜwₛʲs.:(1))))
    ws_vals[shaft_start:n, :, :, :, :] .= FT(1.5)
    parent(p.precomputed.ᶜwₛʲs.:(1)) .= ws_vals
    parent(p.precomputed.ᶜwₛ) .= ws_vals
    q_icl_vals = zeros(FT, size(arr(sgsʲ.q_icl)))
    q_icl_vals[shaft_start:n, :, :, :, :] .= FT(2e-4)
    parent(sgsʲ.q_icl) .= q_icl_vals
    @. Y.c.ρq_icl = Y.c.ρ * sgsʲ.q_icl
    wi_vals = zeros(FT, size(arr(p.precomputed.ᶜwᵢʲs.:(1))))
    wi_vals[shaft_start:n, :, :, :, :] .= FT(1.2)
    parent(p.precomputed.ᶜwᵢʲs.:(1)) .= wi_vals
    parent(p.precomputed.ᶜwᵢ) .= wi_vals
    CA.update_sgs_advection_jacobian!(matrix, Y, p, FT(1), CA.IgnoreDerivative())
    for q_state in (CA.@name(c.sgsʲs.:(1).q_sno), CA.@name(c.sgsʲs.:(1).q_icl))
        ∂q_sp = matrix[q_state, q_state]
        for i in 1:(shaft_start - 1)
            fill!(ᶜprobe, FT(0))
            probe_vals = arr(ᶜprobe)
            probe_vals[i + 1, :, :, :, :] .= FT(1)
            parent(ᶜprobe) .= probe_vals
            @. ᶜMv = ∂q_sp * ᶜprobe
            @test arr(ᶜMv)[i, 1, 1, 1, 1] != FT(0)
        end
    end

    # Grid-mean rain, snow, and cloud-ice shafts: verify
    # update_sedimentation_jacobian! gives a nonzero super-diagonal in every
    # empty cell below the shaft. The pointwise velocity collapses to zero
    # there; the column-max must not.
    for (name, (wʲ, w_gs)) in pairs(velocity_fields)
        fill!(getproperty(sgsʲ, name), FT(0))
        fill!(getproperty(Y.c, Symbol(:ρ, name)), FT(0))
        fill!(getproperty(p.precomputed, wʲ).:(1), FT(0))
        fill!(getproperty(p.precomputed, w_gs), FT(0))
    end
    wr_gm = zeros(FT, size(arr(p.precomputed.ᶜwᵣ)))
    wr_gm[shaft_start:n, :, :, :, :] .= FT(4)
    parent(p.precomputed.ᶜwᵣ) .= wr_gm
    q_rai_gm = zeros(FT, size(arr(Y.c.ρq_rai)))
    q_rai_gm[shaft_start:n, :, :, :, :] .= FT(1e-3)
    parent(Y.c.ρq_rai) .= q_rai_gm
    ws_gm = zeros(FT, size(arr(p.precomputed.ᶜwₛ)))
    ws_gm[shaft_start:n, :, :, :, :] .= FT(1.5)
    parent(p.precomputed.ᶜwₛ) .= ws_gm
    q_sno_gm = zeros(FT, size(arr(Y.c.ρq_sno)))
    q_sno_gm[shaft_start:n, :, :, :, :] .= FT(5e-4)
    parent(Y.c.ρq_sno) .= q_sno_gm
    wi_gm = zeros(FT, size(arr(p.precomputed.ᶜwᵢ)))
    wi_gm[shaft_start:n, :, :, :, :] .= FT(1.2)
    parent(p.precomputed.ᶜwᵢ) .= wi_gm
    q_icl_gm = zeros(FT, size(arr(Y.c.ρq_icl)))
    q_icl_gm[shaft_start:n, :, :, :, :] .= FT(2e-4)
    parent(Y.c.ρq_icl) .= q_icl_gm
    CA.update_sedimentation_jacobian!(matrix, Y, p, FT(1))
    ᶜprobe_gm = similar(Y.c.ρq_rai)
    ᶜMv_gm = similar(Y.c.ρq_rai)
    for ρq_state in (CA.@name(c.ρq_rai), CA.@name(c.ρq_sno), CA.@name(c.ρq_icl))
        ∂ρq_sp = matrix[ρq_state, ρq_state]
        for i in 1:(shaft_start - 1)
            fill!(ᶜprobe_gm, FT(0))
            probe_vals = arr(ᶜprobe_gm)
            probe_vals[i + 1, :, :, :, :] .= FT(1)
            parent(ᶜprobe_gm) .= probe_vals
            @. ᶜMv_gm = ∂ρq_sp * ᶜprobe_gm
            @test arr(ᶜMv_gm)[i, 1, 1, 1, 1] != FT(0)
        end
    end
end

@testset "Impenetrable boundary condition over topography" begin
    # Uniform 10 m/s wind over a Schar mountain with linear mesh warping, so
    # coordinate surfaces are sloped up to the model top and ᶠuₕ³ ≠ 0 there.
    config = CA.AtmosConfig(
        Dict(
            "config" => "plane",
            "z_stretch" => false,
            "initial_condition" => "ConstantBuoyancyFrequencyProfile",
            "topography" => "Schar",
            "mesh_warp_type" => "Linear",
            "FLOAT_TYPE" => "Float64",
            "x_max" => 100e3,
            "x_elem" => 8,
            "z_max" => 21e3,
            "z_elem" => 20,
            "dt" => "1secs",
            "t_end" => "10secs",
            "output_default_diagnostics" => false,
        );
        job_id = "advection_boundary_test",
    )
    (; Y, p, simulation) = generate_test_simulation(config)
    FT = eltype(Y)

    # The state filter must cancel the vertical contravariant projection of
    # the horizontal wind at both boundaries, so that the total contravariant
    # velocity ᶠu³ vanishes there even over sloped coordinate surfaces.
    (; ᶠu³) = p.precomputed
    ᶠuₕ³ = Base.materialize(CA.compute_ᶠuₕ³(Y.c.uₕ, Y.c.ρ))
    top_level = Spaces.nlevels(axes(Y.c)) + CA.half
    for level in (CA.half, top_level)
        u³_boundary = Fields.level(ᶠu³.components.data.:1, level)
        uₕ³_boundary = Fields.level(ᶠuₕ³.components.data.:1, level)
        max_uₕ³ = maximum(abs, parent(uₕ³_boundary))
        # Nonzero uₕ³ at the boundary is what makes this test non-vacuous.
        @test max_uₕ³ > 0
        @test maximum(abs, parent(u³_boundary)) <= 100 * eps(FT) * max_uₕ³
    end
end

# ----------------------------------------------------------------------------
# Level-parallel column kernels for the EDMF updraft Picard and scalar sweeps
# ----------------------------------------------------------------------------

# Numerical upper ceiling `1 - 10⁻⁴` on the draft mass fraction, combined with
# the physical draft area cap `a_max` via `rhoa_cap = min(a_max, _edmf_max_updraft_mass_fraction(FT))`
# so `ρa⁰ = ρ - ρa¹ ≥ (1 - rhoa_cap) ρ > 0` (entry clamp) and
# `ρa⁰ = ρ_adv - ρa¹ ≥ (1 - rhoa_cap) ρ_adv > 0` (post-flux clamp) remain
# strictly bounded away from zero even when `ρ¹ > ρ` or `a_max` approaches 1.
@inline _edmf_max_updraft_mass_fraction(::Type{FT}) where {FT} = one(FT) - FT(1e-4)

# Level-parallel initialization kernel: computes entry `ᶠuₕ³` and updraft
# kinetic energy `ᶜK1`, clamps entry `ρa¹` to `min(a_max, 1 - 10⁻⁴) * ρ`,
# computes grid-mean mass flux `ᶠJF_gm` and floored advected density `ᶜρ_adv`,
# records per-column `has_draft`, and applies the standalone downward surface
# moisture flux cap.
#
# Without an entry draft (`ρa¹_in == 0` everywhere) or a surface mass-flux
# source (`E_sfc ≤ 0`), every `ρa¹` solve returns `ρa¹ = 0`, and predictor
# rounds change only empty-draft scalars that enter grid-mean solves multiplied
# by `ρa¹`; setting `has_draft = 0` lets subsequent Picard rounds and predictor
# kernels exit early.
struct _EDMFUpdraftInitKernel{
    HasQ,
    GMSource <: _GridMeanFluxSource,
    AdvanceGM,
    TPS,
    FT,
}
    tps::TPS
    Δt::FT
    a_max::FT
    has_sfc::Bool
    is_standalone::Bool
    is_prescribed_sfc::Bool
end

@inline function (op::_EDMFUpdraftInitKernel{
    HasQ, GMSource, AdvanceGM, TPS, FT,
})(
    state,
    geom,
    out,
    lvl1,
) where {HasQ, GMSource, AdvanceGM, TPS, FT}
    z = zero(FT)
    Δt = op.Δt
    E_sfc, _, _ = _compute_edmf_surface_terms!(
        Val(HasQ),
        lvl1,
        Δt,
        op.tps,
        op.has_sfc,
        op.is_standalone,
        op.is_prescribed_sfc,
    )

    ᶜρ = state.ᶜρ
    ᶜρa1 = state.ᶜρa1
    ᶜuₕ = state.ᶜuₕ
    ᶠu₃1 = state.ᶠu₃1
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶠgm_src = geom.ᶠgm_src
    ᶜρa1_in = out.ρa1_in
    ᶜρa0_in = out.ρa0_in
    ᶜρ_adv = out.ᶜρ_adv
    ᶠJF_gm = out.ᶠJF_gm
    ᶠuₕ³ = out.ᶠuₕ³
    ᶜK1 = out.ᶜK1

    ᶠuₕ³ .= compute_ᶠuₕ³(ᶜuₕ, ᶜρ, ᶜJ)
    ᶜK1 .= compute_kinetic(ᶜuₕ, ᶠu₃1)

    rhoa_cap = min(op.a_max, _edmf_max_updraft_mass_fraction(FT))
    @. ᶜρa1_in = clamp(ᶜρa1, z, rhoa_cap * ᶜρ)
    @. ᶜρa1 = ᶜρa1_in
    @. ᶜρa0_in = ᶜρ - ᶜρa1_in

    ᶠset_zero = _zero_boundary_op(z)
    if GMSource === _GridMeanFluxFromMassFlux
        ext_flux = ColumnSolvers.extensive_face_flux
        @. ᶠJF_gm = ᶠset_zero(ext_flux(ᶠgm_src, ᶠlg))
    else
        @. ᶠJF_gm = ᶠset_zero(ᶠinterp(ᶜρ * ᶜJ) * _ct3_scalar(ᶠgm_src))
    end

    if AdvanceGM
        ᶜdiff = Operators.FaceDifferenceF2C()
        # Non-conservative crash guard (`_density_floor_fraction`, 1e-3 ρ):
        # prevents negative or near-zero substep density if vertical divergence
        # would empty a cell in one substep.
        ρ_floor_frac = _density_floor_fraction(FT)
        @. ᶜρ_adv = max(ρ_floor_frac * ᶜρ, ᶜρ - (Δt / ᶜJ) * ᶜdiff(ᶠJF_gm))
    else
        @. ᶜρ_adv = ᶜρ
    end

    s_draft = Operators.register_similar(lvl1.ᶜJ_1, Int32)
    Operators.column_reduce!(
        |, s_draft, (@. lazy(ifelse(ᶜρa1_in != z, Int32(1), Int32(0)))),
    )
    has_draft = (E_sfc > z) | (@inbounds(Fields.field_values(s_draft)[]) != Int32(0))
    has_draft_val = ifelse(has_draft, one(FT), z)
    has_draft_field = lvl1.has_draft
    @. has_draft_field = has_draft_val
end

# Level-parallel upward `u₃¹ ≥ 0` quadratic sweep kernel for one Picard round.
# Kept separate from `_EDMFRhoaFluxKernel` so the non-associative
# `column_accumulate!` scan and the two-pass `ρa¹` tridiagonal solve compile
# as two small kernels with lower register pressure and faster TTFX.
struct _EDMFU3SweepKernel{TurbParams, Sponge, FT}
    turbconv_params::TurbParams
    rayleigh_sponge::Sponge
    a_max::FT
    a_min::FT
    α_b::FT
    α_d::FT
    c_R::FT
    R_max::FT
    scale_height::FT
    Δt::FT
    z_max::FT
    advection_test::Bool
    has_nh_drag::Bool
    is_first_round::Bool
end

# Assemble face quadratic coefficients `SA.SVector(a, b, c_base, g33)` for
# `_EDMFU3SweepKernel` and `_EDMFU3SecantSweepKernel`.
@inline function _edmf_u3_quad_coeffs(
    op::_EDMFU3SweepKernel{TurbParams, Sponge, FT},
    state_u3,
    geom_vel,
    edmf_vel,
    lvl1_vel,
) where {TurbParams, Sponge, FT}
    z_sfc = @inbounds Fields.field_values(lvl1_vel.z_sfc)[]
    inv_Δt = inv(op.Δt)
    cell_op = _EDMFU3CellOp{TurbParams, FT}(
        op.turbconv_params,
        op.a_max,
        op.a_min,
        op.α_d,
        op.c_R,
        op.R_max,
        op.scale_height,
        z_sfc,
        op.has_nh_drag,
    )
    ᶜcell = @. cell_op(
        state_u3.ᶜρ,
        edmf_vel.ᶜρ1,
        state_u3.ᶜρa1,
        state_u3.ᶜρtke,
        geom_vel.ᶜz,
        edmf_vel.ᶜevs1,
        edmf_vel.ᶜenr1,
    )
    quad_op = _EDMFUpdraftU3QuadraticCoeffsC2F{Sponge, FT}(
        op.rayleigh_sponge, op.α_b, inv_Δt, op.z_max,
    )
    return @. quad_op(
        ᶜcell,
        edmf_vel.ᶜρ_diff1,
        state_u3.ᶠu31,
        geom_vel.ᶠdz,
        geom_vel.ᶠlg,
        geom_vel.ᶠgradΦ,
    )
end

# Run the upward `u₃¹` scan and store only the velocity component.
@inline _edmf_u3_scan!(step::F, ᶠu3_work, ᶠq, z) where {F} = Operators.column_accumulate!(
    step,
    ᶠu3_work,
    ᶠq;
    init = SA.SVector(z, z),
    transform = _GetComponent{1}(),
)

@inline function (op::_EDMFU3SweepKernel{TurbParams, Sponge, FT})(
    state_u3,
    geom_vel,
    edmf_vel,
    ᶠu3_work,
    lvl1_vel,
) where {TurbParams, Sponge, FT}
    z = zero(FT)
    has_draft = @inbounds(Fields.field_values(lvl1_vel.has_draft)[]) != z
    if !op.is_first_round && !has_draft
        return nothing
    end

    ᶠu31 = state_u3.ᶠu31
    if op.advection_test
        @. ᶠu3_work = _c3_scalar(ᶠu31)
        return nothing
    end

    ᶠq = _edmf_u3_quad_coeffs(op, state_u3, geom_vel, edmf_vel, lvl1_vel)
    _edmf_u3_scan!(_updraft_u3_quadratic_step, ᶠu3_work, ᶠq, z)
    return nothing
end

# Upward `u₃¹` sweep kernel for `picard ≥ 1` with two-point rational-secant
# history `(u, r, m)` stored on faces (`sec`). Specialized on `IsSeed` so round
# `1` (`IsSeed = true`, saving slot `A` and running the plain quadratic scan)
# does not pay the register or shared-memory footprint of the secant scan.
struct _EDMFU3SecantSweepKernel{IsSeed, TurbParams, Sponge, FT}
    base::_EDMFU3SweepKernel{TurbParams, Sponge, FT}
    is_shrink::Bool
end

@inline function (kernel::_EDMFU3SecantSweepKernel{IsSeed, TurbParams, Sponge, FT})(
    state_u3,
    geom_vel,
    edmf_vel,
    ᶠu3_work,
    lvl1_vel,
    sec,
    ᶜJ,
    ᶜρa1_in,
    ᶜε_tot,
    ᶠuh3,
) where {IsSeed, TurbParams, Sponge, FT}
    op = kernel.base
    z = zero(FT)
    ε = eps(FT)
    has_draft = @inbounds(Fields.field_values(lvl1_vel.has_draft)[]) != z
    has_draft || return nothing
    ᶠu31 = state_u3.ᶠu31
    if op.advection_test
        @. ᶠu3_work = _c3_scalar(ᶠu31)
        return nothing
    end

    inv_Δt = inv(op.Δt)
    ᶜρ = state_u3.ᶜρ
    ᶜρa1 = state_u3.ᶜρa1
    ᶜρ1 = edmf_vel.ᶜρ1
    ᶜρ_diff1 = edmf_vel.ᶜρ_diff1
    ᶠq = _edmf_u3_quad_coeffs(op, state_u3, geom_vel, edmf_vel, lvl1_vel)

    ᶠu_A, ᶠu_B, ᶠr_A, ᶠr_B, ᶠm_A, ᶠm_B = sec
    top_c2f = Operators.TopBiasedC2F(; top = Operators.SetValue(z))
    ᶜm0 = @. lazy(ᶜJ * (ᶜρa1_in * inv_Δt))
    ᶜm_new = @. ᶜm0 + ᶜJ * max(z, ᶜρa1) * max(z, ᶜε_tot)
    ᶠr_hi = @. top_c2f(ᶜρ_diff1)
    ᶠm_new = @. top_c2f(ᶜm_new)
    if IsSeed
        @. ᶠu_A = ᶠu3_work
        @. ᶠr_A = ᶠr_hi
        @. ᶠm_A = ᶠm_new
        _edmf_u3_scan!(_updraft_u3_quadratic_step, ᶠu3_work, ᶠq, z)
        return nothing
    end

    bot_c2f = Operators.BottomBiasedC2F(; bottom = Operators.SetValue(z))
    ᶠgradΦ = geom_vel.ᶠgradΦ
    half_buoy_fac = FT(0.5) * (one(FT) - op.α_b)
    ᶠhalf_buoy = @. lazy(half_buoy_fac * _c3_scalar(ᶠgradΦ))
    if !kernel.is_shrink
        @. ᶠu_B = ᶠu3_work
        @. ᶠr_B = ᶠr_hi
        @. ᶠm_B = ᶠm_new
    else
        comp1, comp2, comp3 = _GetComponent{1}(), _GetComponent{2}(), _GetComponent{3}()
        comp4, comp5, comp6 = _GetComponent{4}(), _GetComponent{5}(), _GetComponent{6}()
        bot_f2c = Operators.BottomBiasedF2C()
        ᶠK_old = @. lazy(max(comp4(ᶠq), z) * ᶠu3_work * ᶠu3_work / 2)
        ᶠK_prev = @. bot_c2f(bot_f2c(ᶠK_old))
        ᶠhist = @. _update_u3_secant_history(
            ᶠq,
            ᶠhalf_buoy,
            ᶠr_hi,
            ᶠK_prev,
            ᶠu_A,
            ᶠu_B,
            ᶠr_A,
            ᶠr_B,
            ᶠm_A,
            ᶠm_B,
            ᶠu3_work,
            ᶠm_new,
        )
        @. ᶠu_A = comp1(ᶠhist)
        @. ᶠu_B = comp2(ᶠhist)
        @. ᶠr_A = comp3(ᶠhist)
        @. ᶠr_B = comp4(ᶠhist)
        @. ᶠm_A = comp5(ᶠhist)
        @. ᶠm_B = comp6(ᶠhist)
    end

    ᶜρ1_safe = @. lazy(max(ᶜρ1, ε))
    ᶜJρ1 = @. ᶜJ * ᶜρ1_safe
    ᶜa1 = @. max(ᶜρa1, z) / ᶜρ1_safe
    ᶜm_def = @. max(z, (ε * ε) * ᶜJ * max(ᶜρ, ε) * inv_Δt - ᶜm0)
    ᶠq_sec = @. _pack_u3_secant_coeffs(
        ᶠq,
        ᶠhalf_buoy,
        ᶠr_hi,
        ᶠu_A,
        ᶠu_B,
        ᶠr_A,
        ᶠr_B,
        ᶠm_A,
        ᶠm_B,
        ᶠinterp(ᶜJρ1),
        bot_c2f(ᶜa1),
        ᶠuh3,
        top_c2f(ᶜm_def),
    )
    _edmf_u3_scan!(_updraft_u3_secant_step, ᶠu3_work, ᶠq_sec, z)
    return nothing
end

# Level-parallel 2-pass `ρa¹` M-matrix + `(ε_tot, b_work, tail_qt)` +
# two-stream face-flux kernel for one Picard round. Keeps a single lexical
# `MatrixFields.single_field_solve!` call. On draft-free columns (`!has_draft`),
# round 0 computes and writes the final zero-draft fluxes (`is_final_round || !has_draft`),
# and later rounds exit immediately.
struct _EDMFRhoaFluxKernel{AdvanceGM, TurbParams, ThermoParams, FT}
    turbconv_params::TurbParams
    thermo_params::ThermoParams
    a_max::FT
    a_min::FT
    c_R::FT
    R_max::FT
    f_tail::FT
    scale_height::FT
    detr_buoy_coeff::FT
    entr_detr_buoy_inv_tau_max::FT
    detr_massflux_vertdiv_coeff::FT
    Δt::FT
    advection_test::Bool
    has_sgs_mass_flux::Bool
    has_tail_entr::Bool
    is_first_round::Bool
    is_final_round::Bool
end

@inline function (op::_EDMFRhoaFluxKernel{
    AdvanceGM, TurbParams, ThermoParams, FT,
})(
    state_u3,
    geom_u3,
    edmf_u3,
    tail_args,
    scratch,
    wk_rhoa,
    lvl1_u3,
) where {AdvanceGM, TurbParams, ThermoParams, FT}
    z = zero(FT)
    ε = eps(FT)
    Δt = op.Δt
    inv_Δt = inv(Δt)

    has_draft = @inbounds(Fields.field_values(lvl1_u3.has_draft)[]) != z
    if !op.is_first_round && !has_draft
        return nothing
    end

    ᶜρ = state_u3.ᶜρ
    ᶜρtke = state_u3.ᶜρtke
    ᶜρa1 = state_u3.ᶜρa1
    ᶠu31 = state_u3.ᶠu31
    ᶜlg = geom_u3.ᶜlg
    ᶜJ = geom_u3.ᶜJ
    ᶠlg = geom_u3.ᶠlg
    ᶠdz = geom_u3.ᶠdz
    ᶠgradΦ = geom_u3.ᶠgradΦ
    ᶜgradΦ = geom_u3.ᶜgradΦ
    ᶠuh3 = geom_u3.ᶠuh3
    ᶜT0 = edmf_u3.ᶜT0
    ᶜρ1 = edmf_u3.ᶜρ1
    ᶜρ_diff1 = edmf_u3.ᶜρ_diff1
    ᶜρ_ref_excess = edmf_u3.ᶜρ_ref_excess
    ᶜevs = edmf_u3.ᶜevs1
    ᶜenr = edmf_u3.ᶜenr1
    ᶜρa1_in = scratch.ρa1_in
    ᶜε_tot = scratch.ε_tot
    ᶜb_work = scratch.b_work
    ᶜtail_qt = scratch.tail_qt
    ᶜρa0_new = scratch.ρa0_new
    ᶠF1_full = scratch.F1_full
    ᶠV1 = scratch.V1
    ᶠJF1_rel = scratch.JF1_rel
    ᶠJF0_rel = scratch.JF0_rel
    ᶜρ_adv = wk_rhoa.ᶜρ_adv
    ᶠu3_work = wk_rhoa.ᶠu3_work
    ᶠJF_gm = wk_rhoa.ᶠJF_gm
    ᶠc1 = wk_rhoa.ᶠc1

    z_sfc = @inbounds Fields.field_values(lvl1_u3.z_sfc)[]
    E_sfc = max(z, @inbounds Fields.field_values(lvl1_u3.sfc_mf_src)[])

    # 1) Draft mass-flux face conductances `ᶠc1`, cell velocities, and buoyancy timescale.
    cond_op = _EDMFDraftConductanceC2F()
    @. ᶠc1 = cond_op(ᶠu3_work, ᶠuh3, ᶠlg, ᶜρ1, ᶜJ)

    ᶜuw = @. ᶜinterp(SA.SVector(ᶠu3_work, ᶠu3_work / ᶠdz))
    comp1 = _GetComponent{1}()
    comp2 = _GetComponent{2}()
    ᶜentr_dyn = @. ᶜevs * abs(comp2(ᶜuw)) + ᶜenr

    ᶠset_zero = _zero_boundary_op(z)
    inv_tau_max = op.entr_detr_buoy_inv_tau_max
    ᶠbuoy = @. ᶠset_zero(
        detr_buoy_inv_time_scale(
            ᶠu3_work / ᶠdz,
            vertical_buoyancy_acceleration(ᶠinterp(ᶜρ_diff1), ᶠgradΦ, ᶠlg),
            inv_tau_max,
        ),
    )
    ᶜbuoy_c = @. ᶜinterp(ᶠbuoy)

    # 2) Two-pass `ρa¹` M-matrix solve plus a conditional third diagonal-cap
    # pass when any cell exceeds `ᶜρa_max` (single lexical `single_field_solve!`).
    # Scaling the diagonal of the pass-2 M-matrix by `max(1, x_k / ρa_max_k)`
    # guarantees `0 ≤ ρa¹ ≤ ρa_max` everywhere while keeping `A₂ ρa¹ ≤ r` so
    # implied detrainment remains non-negative in every cell, including cells
    # above a capped cell. `ᶜb_work` and `ᶜε_tot` are not written until step 3
    # and serve as the preallocated `ᶜx_rhoa` and `ᶜdiag_scale` scratch buffers.
    add_Esfc = _AddLevel1(E_sfc)
    ᶜr_rhoa = @. add_Esfc(ᶜρa1_in * inv_Δt)
    ᶜx_rhoa = ᶜb_work
    ᶜdiag_scale = ᶜε_tot
    o = one(FT)
    tiny = floatmin(FT)
    a_max = op.a_max
    rhoa_cap = min(a_max, _edmf_max_updraft_mass_fraction(FT))
    ᶜρa_max = @. lazy(max(z, min(a_max * max(ᶜρ1, ε), rhoa_cap * ᶜρ_adv)))
    s_cap = lvl1_u3.has_cap
    for _iter in 1:3
        # Pass 1 omits convergence detrainment so the predictor bounds pass 2
        # from above (`ρa_pass2 ≤ ρa_eff` in filling front cells). Pass 3 keeps
        # `ᶜρa1` from pass 1, so `ᶜρa_eff` matches pass 2 identically.
        ᶜρa_eff = @. lazy(max(ᶜρa1_in, ᶜρa1))
        mat_rhoa = _EDMFRhoaMatrixF2C{TurbParams, FT}(
            op.turbconv_params,
            op.detr_buoy_coeff,
            op.detr_massflux_vertdiv_coeff,
            inv_Δt,
            _iter > 1,
            _iter == 3,
        )
        ᶜA_rhoa = @. mat_rhoa(
            ᶠc1, ᶜρa_eff, ᶜJ, ᶜρ1, ᶜentr_dyn, ᶜbuoy_c, ᶜdiag_scale,
        )
        MatrixFields.single_field_solve!(ᶜx_rhoa, ᶜA_rhoa, ᶜr_rhoa)
        if _iter == 1
            @. ᶜρa1 = clamp(ᶜx_rhoa, z, ᶜρa_max)
        elseif _iter == 2
            Operators.column_reduce!(
                +,
                s_cap,
                (@. lazy(ifelse(ᶜx_rhoa > ᶜρa_max, o, z))),
            )
            has_cap = @inbounds(Fields.field_values(s_cap)[]) > z
            if !has_cap
                @. ᶜρa1 = max(z, ᶜx_rhoa)
                break
            end
            @. ᶜdiag_scale =
                ifelse(ᶜx_rhoa > ᶜρa_max, ᶜx_rhoa / max(ᶜρa_max, tiny), o)
        else
            @. ᶜρa1 = clamp(ᶜx_rhoa, z, ᶜρa_max)
        end
    end

    # 3) Total entrainment, buoyancy work, and optional tail-entrainment sources.
    eb_op = _EDMFEntrainmentAndBuoyancyWorkOp{TurbParams, FT}(
        op.turbconv_params,
        op.a_min,
        op.a_max,
        op.c_R,
        op.R_max,
        op.scale_height,
        z_sfc,
    )
    ᶜeb = @. eb_op(
        ᶜuw, ᶜρ, ᶜρ1, ᶜρa1, ᶜρtke, ᶜlg, ᶜentr_dyn, ᶜρ_diff1, ᶜρ_ref_excess, ᶜgradΦ,
    )
    @. ᶜε_tot = comp1(ᶜeb)
    @. ᶜb_work = comp2(ᶜeb)
    if !(tail_args isa Tuple{}) && op.has_tail_entr
        (ᶜqt0, ᶜql0, ᶜqi0, ᶜTT, ᶜqq, ᶜcorr) = tail_args
        tail_op = _EDMFTailEntrainmentOp{ThermoParams, FT}(
            op.thermo_params, op.f_tail, Δt,
        )
        ᶜtl = @. tail_op(
            ᶜT0, ᶜqt0, ᶜql0, ᶜqi0, ᶜTT, ᶜqq, ᶜcorr, ᶜρ, ᶜρa1, ᶜentr_dyn,
        )
        @. ᶜb_work += comp1(ᶜtl)
        @. ᶜtail_qt = comp2(ᶜtl)
    end

    # 4) Draft and two-stream face fluxes (and final `u₃¹`, `ρa⁰_new` on exit).
    flx_op = _EDMFTwoStreamFluxesC2F{AdvanceGM}(op.has_sgs_mass_flux)
    ᶠflx = @. flx_op(ᶠc1, ᶠu3_work, ᶠuh3, ᶠlg, ᶠJF_gm, ᶜρa1, ᶜρ)
    comp3 = _GetComponent{3}()
    comp4 = _GetComponent{4}()
    @. ᶠF1_full = comp1(ᶠflx)
    @. ᶠV1 = comp4(ᶠflx)
    if op.is_final_round || !has_draft
        @. ᶠJF1_rel = comp2(ᶠflx)
        @. ᶠJF0_rel = comp3(ᶠflx)
        @. ᶜρa0_new = ᶜρ_adv - ᶜρa1
        if !op.advection_test
            write_interior_u3 = _EDMFWriteInteriorU3F2F()
            @. ᶠu31 = write_interior_u3(ᶠu3_work, ᶠu31)
        end
    end
    return nothing
end

# Level-parallel Picard predictor kernel for primary updraft scalars (`mse¹`,
# and `q_tot¹` when `HasQ`), batched as `SA.SVector{2}` with one lexical
# `MatrixFields.single_field_solve!`. Updates `(ᶜT1, ᶜρ1, ᶜρ_diff1)` directly
# when `!HasNonEquil`.
struct _EDMFUpdraftPredictorPrimaryKernel{
    HasQ,
    HasNonEquil,
    UpwMode <: _UpwindMode,
    TPS,
    FT,
}
    tps::TPS
    a_min::FT
    updraft_kh_factor::FT
    T_min_sgs::FT
    Δt::FT
    has_sfc::Bool
    has_updraft_diff::Bool
    has_tail_entr::Bool
end

@inline function (op::_EDMFUpdraftPredictorPrimaryKernel{
    HasQ, HasNonEquil, UpwMode, TPS, FT,
})(
    state,
    geom,
    pre,
    edmf_p,
    scratch,
    predictor_work,
    lvl1,
) where {HasQ, HasNonEquil, UpwMode, TPS, FT}
    z = zero(FT)
    ε = eps(FT)
    Δt = op.Δt

    has_draft = @inbounds(Fields.field_values(lvl1.has_draft)[]) != z
    !has_draft && return nothing

    ᶜρ = state.ᶜρ
    ᶜρe = state.ᶜρe
    ᶜρa1 = state.ᶜρa1
    ᶜmse1 = state.ᶜmse1
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶜΦ = geom.ᶜΦ
    ᶜK = pre.ᶜK
    ᶜp = pre.ᶜp
    ᶠK_h = pre.ᶠK_h
    ᶜT1 = pre.ᶜT1
    ᶜρ1 = edmf_p.ᶜρ1
    ᶜρ_diff1 = edmf_p.ᶜρ_diff1
    ᶜρ_ref_excess = edmf_p.ᶜρ_ref_excess
    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜε_tot = scratch.ε_tot
    ᶜb_work = scratch.b_work
    ᶠV1 = scratch.V1
    ᶠF1 = scratch.F1_full

    E_sfc = max(z, @inbounds Fields.field_values(lvl1.sfc_mf_src)[])
    mse_buoy = @inbounds Fields.field_values(lvl1.sfc_mse_buoy)[]
    qt_buoy = HasQ ? @inbounds(Fields.field_values(lvl1.sfc_qt_buoy)[]) : z
    JF_sfc_h = z
    JF_sfc_q = z
    if op.has_sfc
        sfc_factor = surface_c3_flux_factor(@inbounds Fields.field_values(lvl1.ᶠlg_1)[])
        JF_sfc_h = sfc_factor * @inbounds _c3_scalar(Fields.field_values(lvl1.sfc_h)[])
        if HasQ
            JF_sfc_q = sfc_factor * @inbounds _c3_scalar(Fields.field_values(lvl1.sfc_q)[])
        end
    end

    ρ1_1 = max(@inbounds(Fields.field_values(lvl1.ᶜρ1_1)[]), ε)
    ρa1_in_1 = @inbounds Fields.field_values(lvl1.ρa1_in_1)[]
    r_sfc_p =
        op.has_sfc ? edmfx_sfc_relaxation_rate(E_sfc, ρa1_in_1, ρ1_1, op.a_min) : z

    g1_op = _EDMFUpdraftConductanceC2F(op.updraft_kh_factor, op.has_updraft_diff)
    ᶠG1 = @. g1_op(ᶠlg, ᶠK_h, ᶜρa1)

    mat_u = _EDMFUpdraftMatrixF2C{false, UpwMode, FT}(
        Δt, E_sfc, r_sfc_p, op.has_updraft_diff, op.has_sfc,
    )
    ᶜAs_u = @. mat_u(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ)
    ᶜA_u = ᶜAs_u.A
    ᶜs_u = ᶜAs_u.s

    ᶜmse1_in = @. identity(ᶜmse1)
    ᶜmse0_in = @. ((ᶜρe + ᶜp - ᶜρ * ᶜK) - ᶜρa1_in * ᶜmse1_in) / max(ᶜρa0_in, ε)
    rhs_e = _EDMFUpdraftRHSF2C{true, true, false, FT}(
        Δt, E_sfc, JF_sfc_h, r_sfc_p, ρ1_1, mse_buoy, false, op.has_sfc, true,
    )
    ᶜrhs_e = @. rhs_e(ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜmse1_in, ᶜmse0_in, ᶜb_work)

    if HasQ
        ᶜρqt = state.ᶜρqt
        ᶜqt1 = state.ᶜqt1
        ᶜtail_qt = scratch.tail_qt
        ᶜqt1_in = @. _entry_updraft_clamp(ᶜqt1, ᶜρqt, ᶜρa1_in)
        ᶜqt0_in = @. (ᶜρqt - ᶜρa1_in * ᶜqt1_in) / max(ᶜρa0_in, ε)
        rhs_q = _EDMFUpdraftRHSF2C{true, true, false, FT}(
            Δt, E_sfc, JF_sfc_q, r_sfc_p, ρ1_1, qt_buoy, true, op.has_sfc,
            op.has_tail_entr,
        )
        ᶜrhs_q = @. rhs_q(
            ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜqt1_in, ᶜqt0_in, ᶜtail_qt,
        )
        ᶜrhs_mq = @. SA.SVector(ᶜrhs_e, ᶜrhs_q)
        ᶜref_mq = @. SA.SVector(ᶜmse1_in, ᶜqt1_in)
        ᶜsol_mq = _solve_edmf_updraft_column(ᶜA_u, ᶜs_u, ᶜrhs_mq, ᶜref_mq)
        comp1 = _GetComponent{1}()
        comp2 = _GetComponent{2}()
        ᶜmse1_p = @. comp1(ᶜsol_mq)
        ᶜqt1_p = @. comp2(ᶜsol_mq)
        if HasNonEquil
            predictor_work.ᶜmse1_p .= ᶜmse1_p
            predictor_work.ᶜqt1_p .= ᶜqt1_p
        else
            th_op = _EDMFUpdraftThermoOp{true, false, TPS, FT}(op.tps, op.T_min_sgs)
            ᶜth = @. th_op(ᶜmse1_p, ᶜqt1_p, ᶜΦ, ᶜp, ᶜρ, ᶜρ_ref_excess)
            comp3 = _GetComponent{3}()
            @. ᶜT1 = comp1(ᶜth)
            @. ᶜρ1 = comp2(ᶜth)
            @. ᶜρ_diff1 = comp3(ᶜth)
        end
    else
        ᶜmse1_p = _solve_edmf_updraft_column(ᶜA_u, ᶜs_u, ᶜrhs_e, ᶜmse1_in)
        th_op = _EDMFUpdraftThermoOp{false, false, TPS, FT}(op.tps, op.T_min_sgs)
        ᶜth = @. th_op(ᶜmse1_p, ᶜΦ, ᶜp, ᶜρ, ᶜρ_ref_excess)
        comp1 = _GetComponent{1}()
        comp2 = _GetComponent{2}()
        comp3 = _GetComponent{3}()
        @. ᶜT1 = comp1(ᶜth)
        @. ᶜρ1 = comp2(ᶜth)
        @. ᶜρ_diff1 = comp3(ᶜth)
    end
    return nothing
end

# One 1M updraft phase-relaxation pass (`IsLiq = true` for `q_lcl`, `false`
# for `q_icl`) inside `_EDMFUpdraftPredictorMicrophysicsKernel`.
@inline function _relax_edmf_predictor_cloud!(
    ::Val{IsLiq},
    ᶜout_c,
    ᶜχ1_sgs,
    ᶜρχ_gs,
    ᶜr_rel,
    ᶜq_eq,
    mat_ur,
    rhs_ur,
    cmp,
    tps,
    T_min_sgs::FT,
    ᶜρ,
    ᶜρa1,
    ᶜρa1_in,
    ᶜρa0_in,
    ᶜε_tot,
    ᶠF1,
    ᶠV1,
    ᶠG1,
    ᶜJ,
    ᶜJ_1,
    ᶜΦ,
    ᶜp,
    ᶜmse1_p,
    ᶜqt1_p,
    ᶜql1_p,
    ᶜqi1_p,
    ᶜqr1_p,
    ᶜqs1_p,
) where {IsLiq, FT}
    z = zero(FT)
    ε = eps(FT)
    _evaluate_updraft_1m_cloud_relaxation!(
        Val(IsLiq), ᶜr_rel, ᶜq_eq, cmp, tps, T_min_sgs, false,
        ᶜρa1, ᶜmse1_p, ᶜqt1_p, ᶜql1_p, ᶜqi1_p, ᶜqr1_p, ᶜqs1_p, ᶜΦ, ᶜp,
    )
    s_rel = Operators.register_similar(ᶜJ_1, Int32)
    Operators.column_reduce!(
        |, s_rel, (@. lazy(ifelse(ᶜr_rel > z, Int32(1), Int32(0)))),
    )
    @inbounds(Fields.field_values(s_rel)[]) == Int32(0) && return nothing

    ᶜχ1_in = @. _entry_updraft_clamp(ᶜχ1_sgs, ᶜρχ_gs, ᶜρa1_in)
    ᶜχ0_in = @. (ᶜρχ_gs - ᶜρa1_in * ᶜχ1_in) / max(ᶜρa0_in, ε)
    ᶜAs_ur = @. mat_ur(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜr_rel)
    ᶜA_ur = ᶜAs_ur.A
    ᶜs_ur = ᶜAs_ur.s
    ᶜrhs_r = @. rhs_ur(
        ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in, ᶜχ0_in, ᶜr_rel, ᶜq_eq,
    )
    ᶜout_c .= _solve_edmf_updraft_column(ᶜA_ur, ᶜs_ur, ᶜrhs_r)
    return nothing
end

# Level-parallel Picard predictor kernel for 1M cloud & precipitation species,
# optional 1M updraft condensation coupling (`couple_cond`), and `(T¹, ρ¹, ρ_diff¹)`
# update: one batched species solve and one per relaxation phase.
struct _EDMFUpdraftPredictorMicrophysicsKernel{
    UpwMode <: _UpwindMode,
    TPS,
    MPParams,
    FT,
}
    tps::TPS
    cmp::MPParams
    updraft_kh_factor::FT
    T_min_sgs::FT
    Δt::FT
    couple_cond::Bool
    has_updraft_diff::Bool
end

@inline function (op::_EDMFUpdraftPredictorMicrophysicsKernel{
    UpwMode, TPS, MPParams, FT,
})(
    state,
    geom,
    pre,
    edmf_p,
    scratch,
    predictor_work,
    lvl1,
) where {UpwMode, TPS, MPParams, FT}
    z = zero(FT)
    ε = eps(FT)
    Δt = op.Δt

    has_draft = @inbounds(Fields.field_values(lvl1.has_draft)[]) != z
    !has_draft && return nothing

    ᶜρ = state.ᶜρ
    ᶜρa1 = state.ᶜρa1
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶜΦ = geom.ᶜΦ
    ᶜp = pre.ᶜp
    ᶠK_h = pre.ᶠK_h
    ᶜT1 = pre.ᶜT1
    ᶜρ1 = edmf_p.ᶜρ1
    ᶜρ_diff1 = edmf_p.ᶜρ_diff1
    ᶜρ_ref_excess = edmf_p.ᶜρ_ref_excess
    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜε_tot = scratch.ε_tot
    ᶠV1 = scratch.V1
    ᶠF1 = scratch.F1_full
    ᶜmse1_p = predictor_work.ᶜmse1_p
    ᶜqt1_p = predictor_work.ᶜqt1_p
    ᶜql1_p = predictor_work.ᶜql1_p
    ᶜqi1_p = predictor_work.ᶜqi1_p
    ᶜqr1_p = predictor_work.ᶜqr1_p
    ᶜqs1_p = predictor_work.ᶜqs1_p
    E_sfc = max(z, @inbounds Fields.field_values(lvl1.sfc_mf_src)[])

    g1_op = _EDMFUpdraftConductanceC2F(op.updraft_kh_factor, op.has_updraft_diff)
    ᶠG1 = @. g1_op(ᶠlg, ᶠK_h, ᶜρa1)

    comp1 = _GetComponent{1}()
    comp2 = _GetComponent{2}()
    comp3 = _GetComponent{3}()

    # 1) Unrelaxed `(q_lcl, q_icl)` and `(q_rai, q_sno)` solves (one `SVector{2}`
    # solve per pair).
    for grp in 1:2
        is_cloud = grp == 1
        ᶜχ1_a = is_cloud ? state.ᶜql1 : state.ᶜqr1
        ᶜρχ_a = is_cloud ? state.ᶜρql : state.ᶜρqr
        ᶜχ1_b = is_cloud ? state.ᶜqi1 : state.ᶜqs1
        ᶜρχ_b = is_cloud ? state.ᶜρqi : state.ᶜρqs
        ᶜout_a = is_cloud ? ᶜql1_p : ᶜqr1_p
        ᶜout_b = is_cloud ? ᶜqi1_p : ᶜqs1_p

        s_ab = Operators.register_similar(lvl1.ᶜJ_1, Int32)
        Operators.column_reduce!(
            |,
            s_ab,
            (@. lazy(
                ifelse((ᶜρχ_a != z) | (ᶜχ1_a > z), Int32(1), Int32(0)) |
                ifelse((ᶜρχ_b != z) | (ᶜχ1_b > z), Int32(2), Int32(0)),
            )),
        )
        ab_mask = @inbounds Fields.field_values(s_ab)[]
        has_a = (ab_mask & Int32(1)) != Int32(0)
        has_b = (ab_mask & Int32(2)) != Int32(0)
        if !has_a && !has_b
            @. ᶜout_a = z
            @. ᶜout_b = z
            continue
        end

        ᶜa1_in = @. _entry_updraft_clamp(ᶜχ1_a, ᶜρχ_a, ᶜρa1_in)
        ᶜb1_in = @. _entry_updraft_clamp(ᶜχ1_b, ᶜρχ_b, ᶜρa1_in)
        ᶜχ1_in_ab = @. SA.SVector(ᶜa1_in, ᶜb1_in)
        ᶜχ0_in_ab = @. SA.SVector(
            (ᶜρχ_a - ᶜρa1_in * ᶜa1_in) / max(ᶜρa0_in, ε),
            (ᶜρχ_b - ᶜρa1_in * ᶜb1_in) / max(ᶜρa0_in, ε),
        )
        mat_u = _EDMFUpdraftMatrixF2C{false, UpwMode, FT}(
            Δt, E_sfc, z, is_cloud && op.has_updraft_diff, false,
        )
        rhs_u = _EDMFUpdraftRHSF2C{false, false, false, FT}(
            Δt, E_sfc, z, z, one(FT), z, true,
        )
        ᶜAs_u = @. mat_u(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ)
        ᶜA_u = ᶜAs_u.A
        ᶜs_u = ᶜAs_u.s
        ᶜrhs_ab = @. rhs_u(ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in_ab, ᶜχ0_in_ab)
        ᶜsol_ab = _solve_edmf_updraft_column(ᶜA_u, ᶜs_u, ᶜrhs_ab)
        if has_a
            @. ᶜout_a = comp1(ᶜsol_ab)
        else
            @. ᶜout_a = z
        end
        if has_b
            @. ᶜout_b = comp2(ᶜsol_ab)
        else
            @. ᶜout_b = z
        end
    end

    # 2) Optional 1M updraft phase relaxation on `ql1_p` then `qi1_p`.
    if !(op.cmp === nothing) && op.couple_cond
        ᶜr_rel = predictor_work.ᶜr_rel
        ᶜq_eq = predictor_work.ᶜq_eq
        mat_ur = _EDMFUpdraftMatrixF2C{true, UpwMode, FT}(
            Δt, E_sfc, z, op.has_updraft_diff, false,
        )
        rhs_ur = _EDMFUpdraftRHSF2C{false, false, true, FT}(
            Δt, E_sfc, z, z, one(FT), z, true,
        )
        _relax_edmf_predictor_cloud!(
            Val(true), ᶜql1_p, state.ᶜql1, state.ᶜρql, ᶜr_rel, ᶜq_eq,
            mat_ur, rhs_ur, op.cmp, op.tps, op.T_min_sgs,
            ᶜρ, ᶜρa1, ᶜρa1_in, ᶜρa0_in, ᶜε_tot, ᶠF1, ᶠV1, ᶠG1, ᶜJ, lvl1.ᶜJ_1,
            ᶜΦ, ᶜp, ᶜmse1_p, ᶜqt1_p, ᶜql1_p, ᶜqi1_p, ᶜqr1_p, ᶜqs1_p,
        )
        _relax_edmf_predictor_cloud!(
            Val(false), ᶜqi1_p, state.ᶜqi1, state.ᶜρqi, ᶜr_rel, ᶜq_eq,
            mat_ur, rhs_ur, op.cmp, op.tps, op.T_min_sgs,
            ᶜρ, ᶜρa1, ᶜρa1_in, ᶜρa0_in, ᶜε_tot, ᶠF1, ᶠV1, ᶠG1, ᶜJ, lvl1.ᶜJ_1,
            ᶜΦ, ᶜp, ᶜmse1_p, ᶜqt1_p, ᶜql1_p, ᶜqi1_p, ᶜqr1_p, ᶜqs1_p,
        )
    end

    # 3) Update predictor `(T¹, ρ¹, ρ_diff¹)`.
    th_op = _EDMFUpdraftThermoOp{true, true, TPS, FT}(op.tps, op.T_min_sgs)
    ᶜth = @. th_op(
        ᶜmse1_p, ᶜqt1_p, ᶜql1_p, ᶜqi1_p, ᶜqr1_p, ᶜqs1_p,
        ᶜΦ, ᶜp, ᶜρ, ᶜρ_ref_excess,
    )
    @. ᶜT1 = comp1(ᶜth)
    @. ᶜρ1 = comp2(ᶜth)
    @. ᶜρ_diff1 = comp3(ᶜth)
    return nothing
end

# Surface source, moisture buoyancy value, and surface moisture flux
# `(E_sfc, qt_buoy, JF_sfc_q)` for level-parallel EDMF kernels. Every thread
# in the column computes identical scalars, evaluating the standalone downward
# moisture cap on thread-local `MVector{1}` copies via
# `_cap_standalone_surface_moisture_flux!`. When the cap binds, the column-uniform
# `fill!` write-back to the 0-D global `lvl1.sfc_q`/`lvl1.sfc_h` fields is
# synchronized before and after by ClimaCore's `synchronize_shared_points`
# barrier so no warp races with earlier reads.
@inline function _compute_edmf_surface_terms!(
    ::Val{HasQ},
    lvl1,
    Δt::FT,
    tps,
    has_sfc::Bool,
    is_standalone::Bool,
    is_prescribed_sfc::Bool,
) where {HasQ, FT}
    z = zero(FT)
    E_sfc = max(z, @inbounds Fields.field_values(lvl1.sfc_mf_src)[])
    qt_buoy = HasQ ? @inbounds(Fields.field_values(lvl1.sfc_qt_buoy)[]) : z
    JF_sfc_q = z
    if HasQ && has_sfc
        lg_sfc = @inbounds Fields.field_values(lvl1.ᶠlg_1)[]
        sfc_q_old = @inbounds Fields.field_values(lvl1.sfc_q)[]
        if is_standalone
            J_1 = @inbounds Fields.field_values(lvl1.ᶜJ_1)[]
            ρqt_eff_1 = if !(lvl1.ᶜρqr_1 isa Tuple{})
                @inbounds Fields.field_values(lvl1.ᶜρqt_1)[] - (
                    Fields.field_values(lvl1.ᶜρqr_1)[] +
                    Fields.field_values(lvl1.ᶜρqs_1)[]
                )
            else
                @inbounds Fields.field_values(lvl1.ᶜρqt_1)[]
            end
            sfc_h_old = @inbounds Fields.field_values(lvl1.sfc_h)[]
            sfc_q_buf = SA.MVector{1, typeof(sfc_q_old)}((sfc_q_old,))
            sfc_h_buf = SA.MVector{1, typeof(sfc_h_old)}((sfc_h_old,))
            JF_sfc_q = _cap_standalone_surface_moisture_flux!(
                sfc_q_buf,
                sfc_h_buf,
                Fields.field_values(lvl1.sfc_T),
                lg_sfc,
                J_1 * ρqt_eff_1,
                Δt,
                tps,
                is_prescribed_sfc,
            )
            sfc_q_new = @inbounds sfc_q_buf[]
            sfc_h_new = @inbounds sfc_h_buf[]
            if _c3_scalar(sfc_q_new) != _c3_scalar(sfc_q_old)
                fill!(lvl1.sfc_q, sfc_q_new)
                fill!(lvl1.sfc_h, sfc_h_new)
            end
        else
            JF_sfc_q = surface_c3_flux_factor(lg_sfc) * _c3_scalar(sfc_q_old)
        end
    end
    return (E_sfc, qt_buoy, JF_sfc_q)
end

# Conservative entry `q_tot_eff` projection for `NonEquilibriumMicrophysics`:
# returns `SA.SVector(ρqte, qte1_p, qte0_p)` at each cell.
@inline function _entry_effective_total_water_nonequilibrium(
    ρqt::FT,
    ρql::FT,
    ρqi::FT,
    ρqr::FT,
    ρqs::FT,
    qt1::FT,
    ql1::FT,
    qi1::FT,
    qr1::FT,
    qs1::FT,
    ρa1_in::FT,
    ρa0_in::FT,
) where {FT}
    z = zero(FT)
    ρa_min = negligible_updraft_ρa(FT)
    ρqv_gs = max(
        z,
        ρqt - (max(z, ρql) + max(z, ρqi) + max(z, ρqr) + max(z, ρqs)),
    )
    qv1_raw = max(
        z,
        qt1 - (max(z, ql1) + max(z, qi1) + max(z, qr1) + max(z, qs1)),
    )
    qv1_p = ifelse(ρa1_in > ρa_min, min(qv1_raw, ρqv_gs / ρa1_in), qv1_raw)
    ρqte = ρqt - (ρqr + ρqs)
    ql1_p = _entry_updraft_clamp(ql1, ρql, ρa1_in)
    qi1_p = _entry_updraft_clamp(qi1, ρqi, ρa1_in)
    qte1_p, qte0_p = _entry_updraft_env(qv1_p + ql1_p + qi1_p, ρqte, ρa1_in, ρa0_in)
    return SA.SVector(ρqte, qte1_p, qte0_p)
end

# Pointwise dry-vapor enthalpy difference `h_v(T) - h_d(T)` for `has_blend`.
struct _VaporDryEnthalpyDifferenceOp{TPS}
    tps::TPS
end
@inline (op::_VaporDryEnthalpyDifferenceOp)(T) =
    TD.enthalpy_vapor(op.tps, T) - TD.enthalpy_dry(op.tps, T)

# Pointwise condensate sum rescaling when `couple_cond` is active.
@inline function _rescale_pair_to_budget(q_a::FT, q_b::FT, budget::FT) where {FT}
    z = zero(FT)
    pa = max(z, q_a)
    pb = max(z, q_b)
    s = pa + pb
    b = max(z, budget)
    over = s > b
    sc = b / max(s, floatmin(FT))
    return SA.SVector(ifelse(over, pa * sc, q_a), ifelse(over, pb * sc, q_b))
end

# Assemble cell-1 surface relaxation rate, diffusive face conductances, and
# shared diffusive updraft/environment tridiagonal matrices for `_EDMFEffectiveTotalWaterKernel`
# and `_EDMFEnergyKernel`.
@inline function _build_edmf_primary_matrices(
    ::UpwMode,
    lvl1,
    E_sfc::FT,
    a_min::FT,
    updraft_kh_factor::FT,
    Δt::FT,
    has_sfc::Bool,
    has_env_diff::Bool,
    has_updraft_diff::Bool,
    ᶠlg,
    ᶠK_h,
    ᶠF1,
    ᶠV1,
    ᶠJF0_gm,
    ᶜε_tot,
    ᶜρ,
    ᶜρa1_in,
    ᶜρa1,
    ᶜρa0_new,
    ᶜJ,
) where {UpwMode <: _UpwindMode, FT}
    z = zero(FT)
    ε = eps(FT)
    ρ1_1 = max(@inbounds(Fields.field_values(lvl1.ᶜρ1_1)[]), ε)
    ρa1_in_1 = @inbounds Fields.field_values(lvl1.ρa1_in_1)[]
    r_sfc_1 = has_sfc ? edmfx_sfc_relaxation_rate(E_sfc, ρa1_in_1, ρ1_1, a_min) : z

    ᶠG0 = _edmf_env_conductance(ᶠlg, ᶠK_h, ᶜρa0_new, has_env_diff)
    g1_op = _EDMFUpdraftConductanceC2F(updraft_kh_factor, has_updraft_diff)
    ᶠG1 = @. g1_op(ᶠlg, ᶠK_h, ᶜρa1)

    mat_u1 = _EDMFUpdraftMatrixF2C{false, UpwMode, FT}(Δt, E_sfc, r_sfc_1, true, has_sfc)
    ᶜAs_u1 = @. mat_u1(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ)
    ᶜA_u1 = ᶜAs_u1.A
    ᶜs_u1 = ᶜAs_u1.s

    mat_e0 = _EDMFEnvMatrixF2C(Δt, true)
    ᶜA_e0 = @. mat_e0(ᶠJF0_gm, ᶠG0, ᶜρa0_new, ᶜJ)
    return (ρ1_1, ρa1_in_1, r_sfc_1, ᶠG0, ᶠG1, ᶜA_u1, ᶜs_u1, ᶜA_e0)
end

# Commit environment FCT flux `ᶠA0_qt` onto `(ᶜρqt, ᶜqt1)` and update total
# density `ᶜρ`. Any negative `ᶜρqt` is left for
# `repair_column_water_conservatively!`, which borrows strictly downward with
# exact dry-air, water, and vapor-energy conservation; `ᶜqt1` is bounded so
# `ρa¹ q_tot¹ <= max(0, ρq_tot)`.
#
# Under `AdvanceGM = false`, add realized SGS, diffusive, and surface
# `Δ(ρq_tot)` so dry-air density `ρ - ρq_tot` is conserved cell-wise. Under
# `AdvanceGM = true`, save low-order `qt_gm_L = ρq_tot / max(ρ_adv, ε)` before
# committing `ᶠA0_qt` and subtract a single-tracer resolved water flux
# `Φ_res = upw(F̃, qt_gm_L) + A_fct(F̃, qt_gm_L)` from `ρ_adv + Δ(ρq_tot)`,
# conserving column dry-air mass and matching `AdvanceGM = false` when `F̃ = 0`.
# Where no draft crosses a face (`ᶠJF1_gm == 0`), the environment stream
# carries the entire resolved mass flux (`ᶠJF0_gm == ᶠJF_gm`), so `ᶠA0_qt` is
# the exact antidiffusive water flux applied to `ᶜρqt`; reusing it returns
# `ᶜρ` to `ᶜρ_adv` (modulo diffusive/surface moisture fluxes) in draft-free
# columns and above plume tops for 0M, 1M, and 2M alike. When `has_borrow` is
# `true`, applies the accumulated downward condensate borrow shift `ᶜqt_borrow`
# to both `ᶜρqt` and `ᶜρ` so `q_vap` and cell-wise dry-air density remain
# invariant.
@inline function _commit_total_water_and_update_density!(
    ::Val{AdvanceGM},
    gm_order::_EnvOrder,
    ᶜρ,
    ᶜρqt,
    ᶜqt1,
    ᶜΔρ_save,
    ᶠA0_qt,
    ᶠA0_tmp,
    ᶜρa1,
    ᶜρ_adv,
    ᶠJF_gm,
    ᶠJF1_gm,
    ᶜJ,
    Δt::FT,
    ᶜqt_borrow = nothing,
    has_borrow::Bool = false,
) where {AdvanceGM, FT}
    z = zero(FT)
    ε = eps(FT)
    ρa_min = negligible_updraft_ρa(FT)
    ᶜdiff = Operators.FaceDifferenceF2C()
    if AdvanceGM
        ᶜqt_gm_L = @. ᶜρqt / max(ᶜρ_adv, ε)
        @. ᶜρqt -= (Δt / ᶜJ) * ᶜdiff(ᶠA0_qt)
        ᶜqt_gm_in = @. ᶜΔρ_save / max(ᶜρ, ε)
        _compute_edmf_environment_fct_flux!(
            ᶠA0_tmp,
            gm_order,
            Val(true),
            Val(false),
            ᶜqt_gm_L,
            ᶜqt_gm_in,
            ᶠJF_gm,
            ᶜρ_adv,
            ᶜJ,
            Δt,
        )
        upw_prod = _EDMFStreamFluxC2F{_FirstOrderUpwind}()
        ᶠΦ_res = @. upw_prod(ᶠJF_gm, ᶜqt_gm_L) +
                    ifelse(ᶠJF1_gm == z, ᶠA0_qt, ᶠA0_tmp)
        @. ᶜρ = ᶜρ_adv + (ᶜρqt - ᶜΔρ_save) + (Δt / ᶜJ) * ᶜdiff(ᶠΦ_res)
    else
        @. ᶜρqt -= (Δt / ᶜJ) * ᶜdiff(ᶠA0_qt)
        @. ᶜρ += ᶜρqt - ᶜΔρ_save
    end
    if has_borrow && !(ᶜqt_borrow === nothing)
        @. ᶜρqt += ᶜqt_borrow
        @. ᶜρ += ᶜqt_borrow
    end
    @. ᶜqt1 = ifelse(ᶜρa1 > ρa_min, min(max(z, ᶜqt1), max(z, ᶜρqt) / ᶜρa1), ᶜqt1)
    return nothing
end

# Level-parallel column kernel for `q_tot_eff` in the two-stream EDMF scalar
# sweep (launched when `HasQ`). Saves original `ρq_tot` in `inter.ᶜΔρ_save`,
# updated environment `q_tot_eff` in `inter.ᶜqte0`, and its Zalesak FCT flux in
# `inter.ᶠA0_qt` (plus `inter.ᶠA0_qv` when `has_blend`).
#
# Inter-kernel state contract (`HasNonEquil = true`): on exit, `state.ᶜρqt` and
# `state.ᶜqt1` hold low-order `q_tot_eff = q_tot - q_rai - q_sno` (without rain,
# snow, or the `ᶠA0_qt` FCT correction). `_EDMFEnergyKernel` and
# `_EDMFCloudSpeciesKernel` read `q_tot_eff` from those fields, and
# `_EDMFPostCloudPrecipitationDensityKernel` adds the updated rain and snow back before
# committing `q_tot` FCT and updating `ρ`.
struct _EDMFEffectiveTotalWaterKernel{
    HasNonEquil,
    UpwMode <: _UpwindMode,
    GMOrder <: _EnvOrder,
    TPS,
    FT,
}
    tps::TPS
    a_min::FT
    updraft_kh_factor::FT
    Δt::FT
    has_sfc::Bool
    is_standalone::Bool
    is_prescribed_sfc::Bool
    has_env_diff::Bool
    has_updraft_diff::Bool
    has_blend::Bool
    has_tail_entr::Bool
end

@inline function (op::_EDMFEffectiveTotalWaterKernel{
    HasNonEquil,
    UpwMode,
    GMOrder,
    TPS,
    FT,
})(
    state,
    geom,
    pre,
    scratch,
    inter,
    lvl1,
) where {HasNonEquil, UpwMode, GMOrder, TPS, FT}
    Δt = op.Δt
    z = zero(FT)
    ε = eps(FT)

    ᶜρ = state.ᶜρ
    ᶜρqt = state.ᶜρqt
    ᶜqt1 = state.ᶜqt1
    ᶜρa1 = state.ᶜρa1
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶠK_h = pre.ᶠK_h

    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜε_tot = scratch.ε_tot
    ᶜρa0_new = scratch.ρa0_new
    ᶜtail_qt = scratch.tail_qt
    ᶠV1 = scratch.V1
    ᶠJF1_gm = scratch.JF1_rel
    ᶠJF0_gm = scratch.JF0_rel
    ᶠF1 = scratch.F1_full

    E_sfc, qt_buoy, JF_sfc_q = _compute_edmf_surface_terms!(
        Val(true),
        lvl1,
        Δt,
        op.tps,
        op.has_sfc,
        op.is_standalone,
        op.is_prescribed_sfc,
    )

    ρ1_1, ρa1_in_1, r_sfc_1, ᶠG0, ᶠG1, ᶜA_u1, ᶜs_u1, ᶜA_e0 =
        _build_edmf_primary_matrices(
            UpwMode(),
            lvl1,
            E_sfc,
            op.a_min,
            op.updraft_kh_factor,
            Δt,
            op.has_sfc,
            op.has_env_diff,
            op.has_updraft_diff,
            ᶠlg,
            ᶠK_h,
            ᶠF1,
            ᶠV1,
            ᶠJF0_gm,
            ᶜε_tot,
            ᶜρ,
            ᶜρa1_in,
            ᶜρa1,
            ᶜρa0_new,
            ᶜJ,
        )

    # Save entry `ρq_tot` for the final `ρ` update. Keep `ᶜρqt_work` in
    # registers so `state.ᶜρqt` is written only after the PCR solves below
    # (`_solve_edmf_updraft_column` / `_solve_edmf_environment_and_grid_mean`), whose column
    # barriers ensure all threads have finished reading `lvl1.ᶜρqt_1`.
    inter.ᶜΔρ_save .= ᶜρqt
    ᶜρqt_work, ᶜqte1_in, ᶜqte0_in, qt_buoy_eff = if HasNonEquil
        ᶜρql = state.ᶜρql
        ᶜρqi = state.ᶜρqi
        ᶜρqr = state.ᶜρqr
        ᶜρqs = state.ᶜρqs
        ᶜql1 = state.ᶜql1
        ᶜqi1 = state.ᶜqi1
        ᶜqr1 = state.ᶜqr1
        ᶜqs1 = state.ᶜqs1
        ᶜqte_pack = @. _entry_effective_total_water_nonequilibrium(
            ᶜρqt, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs,
            ᶜqt1, ᶜql1, ᶜqi1, ᶜqr1, ᶜqs1,
            ᶜρa1_in, ᶜρa0_in,
        )
        comp1 = _GetComponent{1}()
        comp2 = _GetComponent{2}()
        comp3 = _GetComponent{3}()
        ᶜρqte_w = @. comp1(ᶜqte_pack)
        ᶜq1i = @. comp2(ᶜqte_pack)
        ᶜq0i = @. comp3(ᶜqte_pack)

        # Surface exchange acts on full `q_tot¹`: in mass-flux form the
        # rain/snow surface mass source uses environment cell-1 values
        # `(qr0_1, qs0_1)`, while in the empty-cell velocity fallback the draft
        # relaxes toward `qt_buoy` from `(qr1_1, qs1_1)`.
        J_1 = @inbounds Fields.field_values(lvl1.ᶜJ_1)[]
        ρ_1 = @inbounds Fields.field_values(lvl1.ᶜρ_1)[]
        F1_top_1 = @inbounds Fields.field_values(lvl1.F1_full_2)[]
        is_empty_1 = _updraft_cell_is_empty(
            J_1 * ρa1_in_1, z, max(z, -F1_top_1), J_1 * E_sfc, J_1, ρ_1, Δt,
        )
        ρa0_in_1 = @inbounds Fields.field_values(lvl1.ρa0_in_1)[]
        qr1_1_p, qr0_1_p = _entry_updraft_env(
            @inbounds(Fields.field_values(lvl1.ᶜqr1_1)[]),
            @inbounds(Fields.field_values(lvl1.ᶜρqr_1)[]),
            ρa1_in_1,
            ρa0_in_1,
        )
        qs1_1_p, qs0_1_p = _entry_updraft_env(
            @inbounds(Fields.field_values(lvl1.ᶜqs1_1)[]),
            @inbounds(Fields.field_values(lvl1.ᶜρqs_1)[]),
            ρa1_in_1,
            ρa0_in_1,
        )
        qtb =
            qt_buoy - (
                is_empty_1 ? (qr1_1_p + qs1_1_p) : (max(z, qr0_1_p) + max(z, qs0_1_p))
            )
        (ᶜρqte_w, ᶜq1i, ᶜq0i, qtb)
    else
        ᶜq1i = @. _entry_updraft_clamp(ᶜqt1, ᶜρqt, ᶜρa1_in)
        ᶜq0i = @. (ᶜρqt - ᶜρa1_in * ᶜq1i) / max(ᶜρa0_in, ε)
        (ᶜρqt, ᶜq1i, ᶜq0i, qt_buoy)
    end

    rhs_q_op = _EDMFUpdraftRHSF2C{true, true, false, FT}(
        Δt, E_sfc, JF_sfc_q, r_sfc_1, ρ1_1, qt_buoy_eff, true, op.has_sfc,
        op.has_tail_entr,
    )
    ᶜrhs_q1 = @. rhs_q_op(
        ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜqte1_in, ᶜqte0_in, ᶜtail_qt,
    )
    ᶜqt1 .= _solve_edmf_updraft_column(ᶜA_u1, ᶜs_u1, ᶜrhs_q1, ᶜqte1_in)

    ᶜq0_new, ᶜρqt_low = _solve_edmf_environment_and_grid_mean(
        UpwMode(),
        ᶜA_e0,
        ᶜρqt_work,
        ᶜqt1,
        nothing,
        ᶠJF1_gm,
        ᶠJF0_gm,
        ᶠG1,
        ᶠG0,
        nothing,
        ᶜρa1,
        ᶜρa0_new,
        ᶜJ,
        Δt,
        true,
        op.has_sfc ? JF_sfc_q : z,
        nothing,
        ᶜqte0_in,
    )
    ᶜρqt .= ᶜρqt_low
    inter.ᶜqte0 .= ᶜq0_new

    _compute_edmf_environment_fct_flux!(
        inter.ᶠA0_qt,
        GMOrder(),
        Val(true),
        Val(false),
        ᶜq0_new,
        ᶜqte0_in,
        ᶠJF0_gm,
        ᶜρa0_new,
        ᶜJ,
        Δt,
    )
    if op.has_blend
        ᶠdiff = Operators.CenterDifferenceC2F()
        ᶠset_zero = _zero_boundary_op(z)
        ᶠA0_qv = inter.ᶠA0_qv
        @. ᶠA0_qv = ᶠset_zero(-(ᶠG0) * ᶠdiff(ᶜq0_new))
    end
end


# Level-parallel column kernel for energy (`mse¹` and conservative `ρe_tot`)
# in the two-stream EDMF scalar sweep. When `!HasNonEquil`, also commits
# `inter.ᶠA0_qt` onto `ρq_tot` (if `HasQ`) and updates `ρ`, completing the
# scalar sweep.
struct _EDMFEnergyKernel{
    HasQ,
    HasNonEquil,
    AdvanceGM,
    UpwMode <: _UpwindMode,
    GMOrder <: _EnvOrder,
    TPS,
    FT,
}
    tps::TPS
    a_min::FT
    updraft_kh_factor::FT
    Δt::FT
    has_sfc::Bool
    has_env_diff::Bool
    has_updraft_diff::Bool
    has_blend::Bool
end

@inline function (op::_EDMFEnergyKernel{
    HasQ, HasNonEquil, AdvanceGM, UpwMode, GMOrder, TPS, FT,
})(
    state,
    geom,
    pre,
    edmf,
    scratch,
    inter,
    lvl1,
) where {HasQ, HasNonEquil, AdvanceGM, UpwMode, GMOrder, TPS, FT}
    Δt = op.Δt
    z = zero(FT)
    ε = eps(FT)
    ρa_min = negligible_updraft_ρa(FT)
    has_nonequil_water = HasQ && HasNonEquil
    has_env_diff = op.has_env_diff
    has_updraft_diff = op.has_updraft_diff

    ᶜρ = state.ᶜρ
    ᶜρe = state.ᶜρe
    ᶜρa1 = state.ᶜρa1
    ᶜmse1 = state.ᶜmse1
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶜΦ = geom.ᶜΦ
    ᶜK = pre.ᶜK
    ᶜp = pre.ᶜp
    ᶠK_h = pre.ᶠK_h
    ᶜT1 = pre.ᶜT1
    ᶜT0 = edmf.ᶜT0
    ᶜK0 = edmf.ᶜK0
    ᶜK1 = edmf.ᶜK1

    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜε_tot = scratch.ε_tot
    ᶜρa0_new = scratch.ρa0_new
    ᶜb_work = scratch.b_work
    ᶠV1 = scratch.V1
    ᶠJF1_gm = scratch.JF1_rel
    ᶠJF0_gm = scratch.JF0_rel
    ᶠF1 = scratch.F1_full

    E_sfc = max(z, @inbounds Fields.field_values(lvl1.sfc_mf_src)[])
    mse_buoy = @inbounds Fields.field_values(lvl1.sfc_mse_buoy)[]
    JF_sfc_h = if op.has_sfc
        lg_sfc = @inbounds Fields.field_values(lvl1.ᶠlg_1)[]
        surface_c3_flux_factor(lg_sfc) *
        @inbounds _c3_scalar(Fields.field_values(lvl1.sfc_h)[])
    else
        z
    end

    ρ1_1, _, r_sfc_1, ᶠG0, ᶠG1, ᶜA_u1, ᶜs_u1, ᶜA_e0 =
        _build_edmf_primary_matrices(
            UpwMode(),
            lvl1,
            E_sfc,
            op.a_min,
            op.updraft_kh_factor,
            Δt,
            op.has_sfc,
            has_env_diff,
            has_updraft_diff,
            ᶠlg,
            ᶠK_h,
            ᶠF1,
            ᶠV1,
            ᶠJF0_gm,
            ᶜε_tot,
            ᶜρ,
            ᶜρa1_in,
            ᶜρa1,
            ᶜρa0_new,
            ᶜJ,
        )

    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶠdiff = Operators.CenterDifferenceC2F()
    ᶠset_zero = _zero_boundary_op(z)

    ᶜqte0 = HasQ ? inter.ᶜqte0 : ᶜρ
    ᶜqr1_arg = has_nonequil_water ? state.ᶜqr1 : ᶜρ
    ᶜρqr_arg = has_nonequil_water ? state.ᶜρqr : ᶜρ
    ᶜqs1_arg = has_nonequil_water ? state.ᶜqs1 : ᶜρ
    ᶜρqs_arg = has_nonequil_water ? state.ᶜρqs : ᶜρ
    ᶜqt1_arg = HasQ ? state.ᶜqt1 : ᶜρ

    eh_cell_op = _EDMFEnthalpyCellOp{has_nonequil_water, TPS}(
        op.tps, has_env_diff, has_updraft_diff,
    )
    ᶜeh = @. eh_cell_op(
        ᶜT0, ᶜT1, ᶜΦ, ᶜqr1_arg, ᶜρqr_arg, ᶜqs1_arg, ᶜρqs_arg, ᶜρa1_in, ᶜρa0_in,
    )
    eh_cross_op = _EDMFEnthalpyCrossFluxC2F{HasQ, has_nonequil_water}(
        has_env_diff, has_updraft_diff,
    )
    ᶠeh_cross = @. eh_cross_op(
        ᶠG0, ᶠG1, ᶜeh, ᶜK0, ᶜqte0, ᶜqt1_arg, ᶜqr1_arg, ᶜqs1_arg,
    )
    comp1 = _GetComponent{1}()
    comp2 = _GetComponent{2}()
    comp3 = _GetComponent{3}()
    ᶠjf_p1 = @. comp1(ᶠeh_cross)
    ᶠjf_extra_base = @. comp2(ᶠeh_cross)

    ᶜmse1_in = @. identity(ᶜmse1)
    ᶜmse0_in = @. ((ᶜρe + ᶜp - ᶜρ * ᶜK) - ᶜρa1_in * ᶜmse1_in) / max(ᶜρa0_in, ε)
    ᶜextra_src1 = if has_nonequil_water
        @. ifelse(
            has_updraft_diff & (ᶜρa1 > ρa_min),
            ᶜb_work - ᶜdiff(ᶠjf_p1) / (ᶜJ * max(ᶜρa1, ρa_min)),
            ᶜb_work,
        )
    else
        ᶜb_work
    end

    rhs_e_op = _EDMFUpdraftRHSF2C{true, true, false, FT}(
        Δt, E_sfc, JF_sfc_h, r_sfc_1, ρ1_1, mse_buoy, false, op.has_sfc, true,
    )
    ᶜrhs_e1 = @. rhs_e_op(
        ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜmse1_in, ᶜmse0_in, ᶜextra_src1,
    )
    ᶜmse1 .= _solve_edmf_updraft_column(ᶜA_u1, ᶜs_u1, ᶜrhs_e1, ᶜmse1_in)

    # The environment total enthalpy is `η⁰ = mse⁰ + K⁰` with `K⁰` from `u⁰`.
    # Under `AdvanceGM = false`, the conserved variable is `ρ h_tot` with
    # storage offset `ρ K - ρa¹ K¹ - ρa⁰ K⁰`. Under `AdvanceGM = true`, the
    # conserved variable is `ρ (e_tot - Φ) = ρa¹ η¹ + ρa⁰ η⁰ + (ρ_adv K -
    # ρa¹ K¹ - ρa⁰ K⁰) - ρ_adv Φ - p`, and `-F̃ ψ_don(F̃)` with `ψ = Φ + p / ρ_adv`
    # is added to `ᶠjf_extra` so that `F¹ = 0` reduces identically to resolved
    # transport of `s⁰ = e_tot - Φ` while `F̃ = 0` preserves uniform `η`.
    ᶜη1 = @. ᶜmse1 + ᶜK1
    ᶜη0_in = @. ᶜmse0_in + ᶜK0
    ᶠA0_tmp = inter.ᶠA0_tmp
    if AdvanceGM
        ᶜρ_adv = @. ᶜρa1 + ᶜρa0_new
        ᶜd00 = @. ᶜρe - ᶜρ * ᶜΦ
        ᶜstorage_off = @. (ᶜρ_adv * ᶜK - ᶜρa1 * ᶜK1 - ᶜρa0_new * ᶜK0) - ᶜρ_adv * ᶜΦ - ᶜp
        ᶜpsi = @. ᶜΦ + ᶜp / max(ᶜρ_adv, ε)
        ᶜs0_in = @. ᶜη0_in - (ᶜΦ + ᶜp / max(ᶜρ, ε))
        ᶠJF_gm = @. ᶠJF1_gm + ᶠJF0_gm
        upw_prod = _EDMFStreamFluxC2F{_FirstOrderUpwind}()
        ᶠjf_extra = @. ᶠjf_extra_base - upw_prod(ᶠJF_gm, ᶜpsi)
        ᶜη0, ᶜρe_low = _solve_edmf_environment_and_grid_mean(
            UpwMode(),
            ᶜA_e0,
            ᶜd00,
            ᶜη1,
            ᶜmse1,
            ᶠJF1_gm,
            ᶠJF0_gm,
            ᶠG1,
            ᶠG0,
            ᶠjf_extra,
            ᶜρa1,
            ᶜρa0_new,
            ᶜJ,
            Δt,
            true,
            op.has_sfc ? JF_sfc_h : z,
            ᶜstorage_off,
            ᶜη0_in,
        )
        _compute_edmf_environment_fct_flux!(
            ᶠA0_tmp,
            GMOrder(),
            Val(false),
            Val(true),
            ᶜη0,
            ᶜs0_in,
            ᶠJF0_gm,
            ᶜρa0_new,
            ᶜJ,
            Δt,
            ᶜpsi,
            ᶠJF1_gm,
            ᶜη0_in,
        )
        @. ᶜρe = ᶜρe_low + ᶜρ_adv * ᶜΦ - (Δt / ᶜJ) * ᶜdiff(ᶠA0_tmp)
    else
        ᶜρ_adv = nothing
        ᶠJF_gm = nothing
        ᶜd00 = @. ᶜρe + ᶜp
        ᶜstorage_off = @. ᶜρ * ᶜK - ᶜρa1 * ᶜK1 - ᶜρa0_new * ᶜK0
        ᶜη0, ᶜρe_low = _solve_edmf_environment_and_grid_mean(
            UpwMode(),
            ᶜA_e0,
            ᶜd00,
            ᶜη1,
            ᶜmse1,
            ᶠJF1_gm,
            ᶠJF0_gm,
            ᶠG1,
            ᶠG0,
            ᶠjf_extra_base,
            ᶜρa1,
            ᶜρa0_new,
            ᶜJ,
            Δt,
            true,
            op.has_sfc ? JF_sfc_h : z,
            ᶜstorage_off,
            ᶜη0_in,
        )
        _compute_edmf_environment_fct_flux!(
            ᶠA0_tmp,
            GMOrder(),
            Val(false),
            Val(false),
            ᶜη0,
            ᶜη0_in,
            ᶠJF0_gm,
            ᶜρa0_new,
            ᶜJ,
            Δt,
        )
        @. ᶜρe = ᶜρe_low - ᶜp - (Δt / ᶜJ) * ᶜdiff(ᶠA0_tmp)
    end

    if op.has_blend
        hvd_op = _VaporDryEnthalpyDifferenceOp(op.tps)
        ᶜhvd0 = @. hvd_op(ᶜT0)
        ᶠqp_corr0 = @. comp3(ᶠeh_cross)
        ᶠA1_qv = inter.ᶠA1_qv
        add_precip_correction_env = has_env_diff & has_nonequil_water
        @. ᶠA1_qv = ᶠset_zero(
            -(ᶠG0) * (
                ᶠdiff(ᶜη0) - ᶠdiff(ᶜK0) - ᶠinterp(ᶜhvd0) * ᶠdiff(ᶜqte0) -
                ifelse(add_precip_correction_env, ᶠqp_corr0, z)
            ),
        )
    end

    # Without non-equilibrium cloud/precip species, commit `q_tot` and update `ρ` here.
    if !HasNonEquil
        if HasQ
            _commit_total_water_and_update_density!(
                Val(AdvanceGM),
                GMOrder(),
                ᶜρ,
                state.ᶜρqt,
                state.ᶜqt1,
                inter.ᶜΔρ_save,
                inter.ᶠA0_qt,
                ᶠA0_tmp,
                ᶜρa1,
                ᶜρ_adv,
                ᶠJF_gm,
                ᶠJF1_gm,
                ᶜJ,
                Δt,
            )
        elseif AdvanceGM
            @. ᶜρ = ᶜρ_adv
        end
    end
end


# Compute the environment FCT flux for one precipitation species, accumulate
# its low-order mass and FCT flux into `(ᶜρqt, ᶠA0_qt)`, commit the species
# with optional downward non-negativity repair, and add its updraft mixing
# ratio back into `ᶜqt1`.
@inline function commit_precipitation_fct!(
    gm_order::_EnvOrder,
    repair_mode,
    ᶜq1,
    ᶜρq,
    ᶜqt1,
    ᶜρqt,
    ᶠA0_qt,
    ᶠA0_tmp,
    ᶜx0_s,
    ᶜx0_in_s,
    ᶠJF0_gm,
    ᶜρa0_new,
    ᶜρa1,
    ᶜJ,
    ᶜJ_1,
    ᶜborrow_take,
    ᶜborrow_fill,
    ᶜqt_borrow,
    has_borrow::Bool,
    Δt::FT,
) where {FT}
    _compute_edmf_environment_fct_flux!(
        ᶠA0_tmp,
        gm_order,
        Val(true),
        Val(false),
        ᶜx0_s,
        ᶜx0_in_s,
        ᶠJF0_gm,
        ᶜρa0_new,
        ᶜJ,
        Δt,
    )
    @. ᶜρqt += ᶜρq
    @. ᶠA0_qt += ᶠA0_tmp
    has_borrow = _commit_fct_and_repair_nonnegativity!(
        repair_mode,
        ᶜρq,
        ᶜq1,
        ᶠA0_tmp,
        ᶜρa1,
        ᶜJ,
        ᶜJ_1,
        ᶜborrow_take,
        ᶜborrow_fill,
        Δt,
        ᶜqt_borrow,
        has_borrow,
    )
    @. ᶜqt1 += ᶜq1
    return has_borrow
end

# Unpack one precipitation species (`comp` = `_GetComponent{1}()` for rain or
# `_GetComponent{2}()` for snow) from the batched `SVector{2}` solve and commit
# it into `(ᶜq1, ᶜρq, ᶜqt1, ᶜρqt, ᶠA0_qt)`; clears `ᶜq1` when `!has_species`.
@inline function _commit_precipitation_species!(
    has_species::Bool,
    comp,
    gm_order::_EnvOrder,
    repair_mode,
    ᶜq1,
    ᶜρq,
    ᶜqt1,
    ᶜρqt,
    ᶠA0_qt,
    ᶠA0_tmp,
    ᶜχ1_p,
    ᶜρχ_low_p,
    ᶜx0_p,
    ᶜχ0_in_p,
    ᶠJF0_gm,
    ᶜρa0_new,
    ᶜρa1,
    ᶜJ,
    ᶜJ_1,
    ᶜborrow_take,
    ᶜborrow_fill,
    ᶜqt_borrow,
    has_borrow::Bool,
    Δt::FT,
) where {FT}
    z = zero(FT)
    if has_species
        @. ᶜq1 = comp(ᶜχ1_p)
        @. ᶜρq = comp(ᶜρχ_low_p)
        ᶜx0_s = @. comp(ᶜx0_p)
        ᶜx0_in_s = @. comp(ᶜχ0_in_p)
        has_borrow = commit_precipitation_fct!(
            gm_order,
            repair_mode,
            ᶜq1,
            ᶜρq,
            ᶜqt1,
            ᶜρqt,
            ᶠA0_qt,
            ᶠA0_tmp,
            ᶜx0_s,
            ᶜx0_in_s,
            ᶠJF0_gm,
            ᶜρa0_new,
            ᶜρa1,
            ᶜJ,
            ᶜJ_1,
            ᶜborrow_take,
            ᶜborrow_fill,
            ᶜqt_borrow,
            has_borrow,
            Δt,
        )
    else
        @. ᶜq1 = z
    end
    return has_borrow
end

# Non-diffusive `SVector{2}`-batched updraft and environment transport for rain
# and snow (`q_rai`, `q_sno`). Returns `(ᶜχ1_p, ᶜρχ_low_p, ᶜx0_p, ᶜχ0_in_p)`.
@inline function solve_edmf_precipitation_transport(
    upw_mode::UpwMode,
    ᶜqr1,
    ᶜqs1,
    ᶜρqr,
    ᶜρqs,
    ᶜρa1_in,
    ᶜρa0_in,
    ᶜε_tot,
    ᶜρ,
    ᶜρa1,
    ᶜρa0_new,
    ᶜJ,
    ᶠF1,
    ᶠV1,
    ᶠJF1_gm,
    ᶠJF0_gm,
    E_sfc::FT,
    Δt::FT,
) where {UpwMode <: _UpwindMode, FT}
    z = zero(FT)
    ε = eps(FT)
    ᶜqr1_in = @. _entry_updraft_clamp(ᶜqr1, ᶜρqr, ᶜρa1_in)
    ᶜqs1_in = @. _entry_updraft_clamp(ᶜqs1, ᶜρqs, ᶜρa1_in)
    ᶜχ1_in_p = @. SA.SVector(ᶜqr1_in, ᶜqs1_in)
    ᶜχ0_in_p = @. SA.SVector(
        (ᶜρqr - ᶜρa1_in * ᶜqr1_in) / max(ᶜρa0_in, ε),
        (ᶜρqs - ᶜρa1_in * ᶜqs1_in) / max(ᶜρa0_in, ε),
    )
    ᶜρχ_in_p = @. SA.SVector(ᶜρqr, ᶜρqs)

    mat_u3 = _EDMFUpdraftMatrixF2C{false, UpwMode, FT}(Δt, E_sfc, z, false, false)
    rhs_u3 = _EDMFUpdraftRHSF2C{false, false, false, FT}(
        Δt, E_sfc, z, z, one(FT), z, true,
    )
    ᶜAs_u3 = @. mat_u3(ᶠF1, ᶠV1, ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ)
    ᶜA_u3 = ᶜAs_u3.A
    ᶜs_u3 = ᶜAs_u3.s
    ᶜrhs_p1 = @. rhs_u3(ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in_p, ᶜχ0_in_p)
    ᶜχ1_p = _solve_edmf_updraft_column(ᶜA_u3, ᶜs_u3, ᶜrhs_p1)

    mat_e2 = _EDMFEnvMatrixF2C(Δt, false)
    ᶜA_e2 = @. mat_e2(ᶠJF0_gm, ᶠF1, ᶜρa0_new, ᶜJ)
    ᶜx0_p, ᶜρχ_low_p = _solve_edmf_environment_and_grid_mean(
        upw_mode,
        ᶜA_e2,
        ᶜρχ_in_p,
        ᶜχ1_p,
        nothing,
        ᶠJF1_gm,
        ᶠJF0_gm,
        ᶠF1,
        ᶠF1,
        nothing,
        ᶜρa1,
        ᶜρa0_new,
        ᶜJ,
        Δt,
        false,
        SA.SVector(z, z),
    )
    return (ᶜχ1_p, ᶜρχ_low_p, ᶜx0_p, ᶜχ0_in_p)
end

# Rain and snow of the updraft and the grid-mean after the coupled updraft
# conversion, from the transported `χ1_p = (q_rai, q_sno)` and `ρχ_low_p =
# (ρq_rai, ρq_sno)`. The increments `dq_r1` and `dq_s1` are bounded below by the
# precipitation available in both the updraft and the grid mean (so nonnegative
# `ρq` stays nonnegative without breaking grid-mean water conservation), and
# their positive parts are scaled so that their sum stays within the updraft
# vapor `qt1 - ql1 - qi1`.
# Returns `SA.SVector(q_rai, q_sno, ρq_rai, ρq_sno, Δq_p)`, where `Δq_p` is the
# water that the increments take from the updraft `q_tot`.
@inline function updraft_precipitation_handoff_cell(
    χ1_p::SA.SVector{2, FT},
    ρχ_low_p::SA.SVector{2, FT},
    qt1::FT,
    ql1::FT,
    qi1::FT,
    ρa1::FT,
    dq_r1::FT,
    dq_s1::FT,
) where {FT}
    z = zero(FT)
    o = one(FT)
    tiny = floatmin(FT)
    has_draft = ρa1 > ϵ_numerics(FT)
    ρa1_safe = ifelse(has_draft, ρa1, o)
    q_r_u, q_s_u = χ1_p[1], χ1_p[2]
    ρq_r_u, ρq_s_u = ρχ_low_p[1], ρχ_low_p[2]
    q_r_avail = ifelse(has_draft, max(z, min(q_r_u, max(z, ρq_r_u) / ρa1_safe)), z)
    q_s_avail = ifelse(has_draft, max(z, min(q_s_u, max(z, ρq_s_u) / ρa1_safe)), z)
    Δq_r0 = ifelse(has_draft, max(-q_r_avail, dq_r1), z)
    Δq_s0 = ifelse(has_draft, max(-q_s_avail, dq_s1), z)
    q_v_av = max(z, qt1 - ql1 - qi1)
    pos_p = max(z, Δq_r0) + max(z, Δq_s0)
    neg_p = min(z, Δq_r0) + min(z, Δq_s0)
    γ_p = ifelse(
        Δq_r0 + Δq_s0 > q_v_av,
        clamp((q_v_av - neg_p) / max(pos_p, tiny), z, o),
        o,
    )
    Δq_r = ifelse(Δq_r0 > z, γ_p * Δq_r0, Δq_r0)
    Δq_s = ifelse(Δq_s0 > z, γ_p * Δq_s0, Δq_s0)
    Δq_p = Δq_r + Δq_s
    qr_post = max(z, q_r_u + Δq_r)
    qs_post = max(z, q_s_u + Δq_s)
    ρqr_raw = ρq_r_u + ρa1 * Δq_r
    ρqs_raw = ρq_s_u + ρa1 * Δq_s
    # Clamp only roundoff below zero when `ρq` entered nonnegative; pre-existing
    # negatives pass through unchanged for conservative downward borrow later.
    ρqr_post = ifelse(ρq_r_u >= z, max(z, ρqr_raw), ρqr_raw)
    ρqs_post = ifelse(ρq_s_u >= z, max(z, ρqs_raw), ρqs_raw)
    return SA.SVector{5, FT}(qr_post, qs_post, ρqr_post, ρqs_post, Δq_p)
end

# Pack the five handoff outputs `(q_rai, q_sno, ρq_rai, ρq_sno, Δq_p)` and the
# four environment mixing ratios `(x0_r, x0_s, x0_in_r, x0_in_s)` into the
# 9-tuple of `ᶜuvwx.components.data` so the handoff writes directly into
# preallocated scratch without keeping column `SVector` registers live across
# the cloud FCT commit.
@inline function pack_handoff_and_env_to_uvwx(
    v::SA.SVector{5, FT},
    x0_p::SA.SVector{2, FT},
    χ0_in_p::SA.SVector{2, FT},
) where {FT}
    return (
        v[1], v[2], v[3], v[4], v[5],
        x0_p[1], x0_p[2], χ0_in_p[1], χ0_in_p[2],
    )
end

# Rescale cloud condensate to the effective total-water budget when updraft
# condensation is coupled, apply the vapor nonnegativity guard to the
# environment FCT fluxes `(ᶠA0_qt, ᶠA0_ql, ᶠA0_qi)`, and commit the cloud
# FCT corrections with optional downward nonnegativity repair.
@inline function commit_cloud_fct_and_vapor_guard!(
    couple_cond::Bool,
    repair_mode,
    ᶜρqt,
    ᶜqt1,
    ᶜρql,
    ᶜql1,
    ᶜρqi,
    ᶜqi1,
    ᶠA0_qt,
    ᶠA0_ql,
    ᶠA0_qi,
    ᶜρa1,
    ᶜJ,
    ᶜJ_1,
    ᶜborrow_take,
    ᶜborrow_fill,
    ᶜqt_borrow,
    Δt::FT,
) where {FT}
    z = zero(FT)
    if couple_cond
        comp1 = _GetComponent{1}()
        comp2 = _GetComponent{2}()
        ᶜq1_sc = @. _rescale_pair_to_budget(ᶜql1, ᶜqi1, ᶜqt1)
        @. ᶜql1 = comp1(ᶜq1_sc)
        @. ᶜqi1 = comp2(ᶜq1_sc)
        ᶜρq_sc = @. _rescale_pair_to_budget(ᶜρql, ᶜρqi, ᶜρqt)
        @. ᶜρql = comp1(ᶜρq_sc)
        @. ᶜρqi = comp2(ᶜρq_sc)
    end

    # Vapor nonnegativity guard on `A_qv = A0_qt_eff - A0_ql - A0_qi`.
    ᶠA0_qv = @. ᶠA0_qt - ᶠA0_ql - ᶠA0_qi
    ᶜρqv_L = @. max(z, ᶜρqt - ᶜρql - ᶜρqi)
    ᶠr_qv = _donor_scale(ᶠA0_qv, ᶜρqv_L, ᶜJ, Δt)
    @. ᶠA0_qt *= ᶠr_qv
    @. ᶠA0_ql *= ᶠr_qv
    @. ᶠA0_qi *= ᶠr_qv

    # Commit cloud FCT corrections (with downward-only nonnegativity repair
    # when `repair_mode` is `Val(true)`, accumulating any realized borrow shift
    # into `ᶜqt_borrow` for `ᶜρqt` and `ᶜρ`).
    has_borrow = _commit_fct_and_repair_nonnegativity!(
        repair_mode,
        ᶜρql,
        ᶜql1,
        ᶠA0_ql,
        ᶜρa1,
        ᶜJ,
        ᶜJ_1,
        ᶜborrow_take,
        ᶜborrow_fill,
        Δt,
        ᶜqt_borrow,
        false,
    )
    has_borrow = _commit_fct_and_repair_nonnegativity!(
        repair_mode,
        ᶜρqi,
        ᶜqi1,
        ᶠA0_qi,
        ᶜρa1,
        ᶜJ,
        ᶜJ_1,
        ᶜborrow_take,
        ᶜborrow_fill,
        Δt,
        ᶜqt_borrow,
        has_borrow,
    )
    return has_borrow
end

# Level-parallel column kernel completing the two-stream EDMF scalar sweep under
# `NonEquilibriumMicrophysics`: `SVector{2}`-batched non-diffusive rain & snow
# transport (with `updraft_precipitation_handoff_cell` updating `ᶜqt1`/`ᶜρqt`
# when coupled updraft conversion is active, where `ᶜuvwx` is its scratch field
# and `()` otherwise), optional condensate budget rescaling, vapor
# nonnegativity guard, cloud FCT commits, precipitation commits (reassembling
# full `q_tot` from `q_tot_eff` in `state.ᶜρqt`/`state.ᶜqt1` and
# `inter.ᶠA0_qt`), final `q_tot` commit, and `ρ` update.
struct _EDMFPostCloudPrecipitationDensityKernel{
    AdvanceGM,
    UpwMode <: _UpwindMode,
    GMOrder <: _EnvOrder,
    RepairMode <: ValTF,
    FT,
}
    Δt::FT
    repair_mode::RepairMode
end

@inline function (op::_EDMFPostCloudPrecipitationDensityKernel{
    AdvanceGM, UpwMode, GMOrder, RepairMode, FT,
})(
    state,
    ᶜJ,
    scratch,
    inter,
    ᶜuvwx,
    lvl1,
) where {AdvanceGM, UpwMode, GMOrder, RepairMode, FT}
    Δt = op.Δt
    z = zero(FT)

    ᶜρ = state.ᶜρ
    ᶜρqt = state.ᶜρqt
    ᶜqt1 = state.ᶜqt1
    ᶜρql = state.ᶜρql
    ᶜql1 = state.ᶜql1
    ᶜρqi = state.ᶜρqi
    ᶜqi1 = state.ᶜqi1
    ᶜρqr = state.ᶜρqr
    ᶜqr1 = state.ᶜqr1
    ᶜρqs = state.ᶜρqs
    ᶜqs1 = state.ᶜqs1
    ᶜρa1 = state.ᶜρa1

    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜε_tot = scratch.ε_tot
    ᶜρa0_new = scratch.ρa0_new
    ᶜborrow_take = scratch.b_work
    ᶜborrow_fill = scratch.tail_qt
    ᶠV1 = scratch.V1
    ᶠJF1_gm = scratch.JF1_rel
    ᶠJF0_gm = scratch.JF0_rel
    ᶠF1 = scratch.F1_full

    ᶜΔρ_save = inter.ᶜΔρ_save
    ᶜqt_borrow = inter.ᶜqte0
    ᶠA0_qt = inter.ᶠA0_qt
    ᶠA0_ql = inter.ᶠA0_ql
    ᶠA0_qi = inter.ᶠA0_qi
    ᶠA0_tmp = inter.ᶠA0_tmp

    E_sfc = max(z, @inbounds Fields.field_values(lvl1.sfc_mf_src)[])

    # Precipitation species (`q_rai`, `q_sno`), non-diffusive, solved as one
    # `SVector{2}` batch when either species is present in the column. When
    # coupled updraft conversion is active (`has_conversion`, a compile-time
    # constant), transport and `updraft_precipitation_handoff_cell` run first
    # and spill `(x0_p, χ0_in_p)` into `uvwx_d.:6..:9` so cloud-budget rescaling
    # and the vapor FCT guard see the post-conversion `(ᶜqt1, ᶜρqt)` without
    # duplicating the cloud commit or keeping `SVector{2}` registers live.
    has_conversion = !(ᶜuvwx isa Tuple{})
    s_rs = Operators.register_similar(lvl1.ᶜJ_1, Int32)
    if has_conversion
        uvwx_d = ᶜuvwx.components.data
        ᶜdq_r1 = uvwx_d.:1
        ᶜdq_s1 = uvwx_d.:2
        Operators.column_reduce!(
            |,
            s_rs,
            (@. lazy(
                ifelse(
                    (ᶜρqr != z) | (ᶜqr1 > z) | (ᶜdq_r1 != z),
                    Int32(1), Int32(0),
                ) |
                ifelse(
                    (ᶜρqs != z) | (ᶜqs1 > z) | (ᶜdq_s1 != z),
                    Int32(2), Int32(0),
                ),
            )),
        )
        rs_mask = @inbounds Fields.field_values(s_rs)[]
        has_qr = (rs_mask & Int32(1)) != Int32(0)
        has_qs = (rs_mask & Int32(2)) != Int32(0)

        if has_qr || has_qs
            ᶜχ1_p, ᶜρχ_low_p, ᶜx0_p, ᶜχ0_in_p =
                solve_edmf_precipitation_transport(
                    UpwMode(),
                    ᶜqr1,
                    ᶜqs1,
                    ᶜρqr,
                    ᶜρqs,
                    ᶜρa1_in,
                    ᶜρa0_in,
                    ᶜε_tot,
                    ᶜρ,
                    ᶜρa1,
                    ᶜρa0_new,
                    ᶜJ,
                    ᶠF1,
                    ᶠV1,
                    ᶠJF1_gm,
                    ᶠJF0_gm,
                    E_sfc,
                    Δt,
                )
            @. uvwx_d = pack_handoff_and_env_to_uvwx(
                updraft_precipitation_handoff_cell(
                    ᶜχ1_p, ᶜρχ_low_p, ᶜqt1, ᶜql1, ᶜqi1, ᶜρa1,
                    ᶜdq_r1, ᶜdq_s1,
                ),
                ᶜx0_p,
                ᶜχ0_in_p,
            )
            ᶜqr_ho = uvwx_d.:1
            ᶜqs_ho = uvwx_d.:2
            ᶜρqr_ho = uvwx_d.:3
            ᶜρqs_ho = uvwx_d.:4
            ᶜΔq_p = uvwx_d.:5
            if has_qr
                @. ᶜqr1 = ᶜqr_ho
                @. ᶜρqr = ᶜρqr_ho
            else
                @. ᶜqr1 = z
            end
            if has_qs
                @. ᶜqs1 = ᶜqs_ho
                @. ᶜρqs = ᶜρqs_ho
            else
                @. ᶜqs1 = z
            end
            @. ᶜqt1 -= ᶜΔq_p
            @. ᶜρqt -= ᶜρa1 * ᶜΔq_p
        else
            @. ᶜqr1 = z
            @. ᶜqs1 = z
        end
    end

    has_borrow = commit_cloud_fct_and_vapor_guard!(
        has_conversion,
        op.repair_mode,
        ᶜρqt,
        ᶜqt1,
        ᶜρql,
        ᶜql1,
        ᶜρqi,
        ᶜqi1,
        ᶠA0_qt,
        ᶠA0_ql,
        ᶠA0_qi,
        ᶜρa1,
        ᶜJ,
        lvl1.ᶜJ_1,
        ᶜborrow_take,
        ᶜborrow_fill,
        ᶜqt_borrow,
        Δt,
    )

    if has_conversion
        if has_qr
            has_borrow = commit_precipitation_fct!(
                GMOrder(),
                op.repair_mode,
                ᶜqr1,
                ᶜρqr,
                ᶜqt1,
                ᶜρqt,
                ᶠA0_qt,
                ᶠA0_tmp,
                uvwx_d.:6,
                uvwx_d.:8,
                ᶠJF0_gm,
                ᶜρa0_new,
                ᶜρa1,
                ᶜJ,
                lvl1.ᶜJ_1,
                ᶜborrow_take,
                ᶜborrow_fill,
                ᶜqt_borrow,
                has_borrow,
                Δt,
            )
        end
        if has_qs
            has_borrow = commit_precipitation_fct!(
                GMOrder(),
                op.repair_mode,
                ᶜqs1,
                ᶜρqs,
                ᶜqt1,
                ᶜρqt,
                ᶠA0_qt,
                ᶠA0_tmp,
                uvwx_d.:7,
                uvwx_d.:9,
                ᶠJF0_gm,
                ᶜρa0_new,
                ᶜρa1,
                ᶜJ,
                lvl1.ᶜJ_1,
                ᶜborrow_take,
                ᶜborrow_fill,
                ᶜqt_borrow,
                has_borrow,
                Δt,
            )
        end
    else
        Operators.column_reduce!(
            |,
            s_rs,
            (@. lazy(
                ifelse((ᶜρqr != z) | (ᶜqr1 > z), Int32(1), Int32(0)) |
                ifelse((ᶜρqs != z) | (ᶜqs1 > z), Int32(2), Int32(0)),
            )),
        )
        rs_mask = @inbounds Fields.field_values(s_rs)[]
        has_qr = (rs_mask & Int32(1)) != Int32(0)
        has_qs = (rs_mask & Int32(2)) != Int32(0)

        if has_qr || has_qs
            ᶜχ1_p, ᶜρχ_low_p, ᶜx0_p, ᶜχ0_in_p =
                solve_edmf_precipitation_transport(
                    UpwMode(),
                    ᶜqr1,
                    ᶜqs1,
                    ᶜρqr,
                    ᶜρqs,
                    ᶜρa1_in,
                    ᶜρa0_in,
                    ᶜε_tot,
                    ᶜρ,
                    ᶜρa1,
                    ᶜρa0_new,
                    ᶜJ,
                    ᶠF1,
                    ᶠV1,
                    ᶠJF1_gm,
                    ᶠJF0_gm,
                    E_sfc,
                    Δt,
                )
            has_borrow = _commit_precipitation_species!(
                has_qr,
                _GetComponent{1}(),
                GMOrder(),
                op.repair_mode,
                ᶜqr1,
                ᶜρqr,
                ᶜqt1,
                ᶜρqt,
                ᶠA0_qt,
                ᶠA0_tmp,
                ᶜχ1_p,
                ᶜρχ_low_p,
                ᶜx0_p,
                ᶜχ0_in_p,
                ᶠJF0_gm,
                ᶜρa0_new,
                ᶜρa1,
                ᶜJ,
                lvl1.ᶜJ_1,
                ᶜborrow_take,
                ᶜborrow_fill,
                ᶜqt_borrow,
                has_borrow,
                Δt,
            )
            has_borrow = _commit_precipitation_species!(
                has_qs,
                _GetComponent{2}(),
                GMOrder(),
                op.repair_mode,
                ᶜqs1,
                ᶜρqs,
                ᶜqt1,
                ᶜρqt,
                ᶠA0_qt,
                ᶠA0_tmp,
                ᶜχ1_p,
                ᶜρχ_low_p,
                ᶜx0_p,
                ᶜχ0_in_p,
                ᶠJF0_gm,
                ᶜρa0_new,
                ᶜρa1,
                ᶜJ,
                lvl1.ᶜJ_1,
                ᶜborrow_take,
                ᶜborrow_fill,
                ᶜqt_borrow,
                has_borrow,
                Δt,
            )
        else
            @. ᶜqr1 = z
            @. ᶜqs1 = z
        end
    end

    ᶜρ_adv = AdvanceGM ? @.(ᶜρa1 + ᶜρa0_new) : nothing
    ᶠJF_gm = AdvanceGM ? @.(ᶠJF1_gm + ᶠJF0_gm) : nothing
    _commit_total_water_and_update_density!(
        Val(AdvanceGM),
        GMOrder(),
        ᶜρ,
        ᶜρqt,
        ᶜqt1,
        ᶜΔρ_save,
        ᶠA0_qt,
        ᶠA0_tmp,
        ᶜρa1,
        ᶜρ_adv,
        ᶠJF_gm,
        ᶠJF1_gm,
        ᶜJ,
        Δt,
        ᶜqt_borrow,
        has_borrow,
    )
end

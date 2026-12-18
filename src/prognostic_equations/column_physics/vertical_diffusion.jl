# Physical horizontal velocity as an `SVector{2}` at a cell center: the
# covariant basis tilts with the terrain, so the `UV` components combine `uₕ`
# with the center-interpolated `u₃`, as in `ᶜu = C123(ᶜuₕ) + ᶜinterp(C123(ᶠu₃))`.
@inline function _cell_physical_uv_svector(uₕ, c_u₃, lg)
    uv = Geometry.UVVector(uₕ, lg) + Geometry.UVVector(c_u₃, lg)
    return SA.SVector(uv.components.data[1], uv.components.data[2])
end

@inline function _apply_uv_increment(uₕ, δu, lg)
    z = zero(eltype(δu))
    return ((δu[1] != z) | (δu[2] != z)) ?
           uₕ + C12(Geometry.UVVector(δu[1], δu[2]), lg) : uₕ
end

struct _UpdateRobinStress{FT}
    f_old_1::FT
    f_old_2::FT
    γ_drag::FT
end

@inline function (op::_UpdateRobinStress{FT})(τ_old, lg_c1, δu1) where {FT}
    f_new = C12(
        Geometry.UVVector(
            op.f_old_1 - op.γ_drag * δu1[1],
            op.f_old_2 - op.γ_drag * δu1[2],
        ),
        lg_c1,
    )
    return typeof(τ_old)(
        SA.SMatrix{1, 2, FT, 2}(
            f_new.components.data[1],
            f_new.components.data[2],
        ),
        axes(τ_old),
    )
end

# Level-parallel column kernel for backward-Euler horizontal momentum diffusion
# with optional Robin/Neumann surface drag and optional fused `ᶜK` refresh.
# When `HasRhoK` is `true`, `ᶠw_in` is `ᶠK_u` and the kernel multiplies by
# `ᶠinterp(ᶜρ)` in registers; otherwise `ᶠw_in` is already `ρK` (or `()` when
# diffusion is off and only surface drag acts).
struct _MomentumHorizontalDiffusionKernel{HasRhoK, HasDiff, HasSfc, FT}
    Δt::FT
end

@inline function (op::_MomentumHorizontalDiffusionKernel{
    HasRhoK, HasDiff, HasSfc, FT,
})(
    ᶜuₕ,
    ᶜρ,
    ᶠu₃,
    ᶜlg,
    ᶠlg,
    ᶠw_in,
    ᶜK_out,
    lvl1,
) where {HasRhoK, HasDiff, HasSfc, FT}
    Δt = op.Δt
    z = zero(FT)
    z2 = SA.SVector(z, z)
    ε = eps(FT)

    γ_drag = z
    diag_extra_1 = z
    f_old_sv = z2
    jf_bot_sv = z2
    if HasSfc
        lg_f1 = @inbounds Fields.field_values(lvl1.ᶠlg_1)[]
        lg_c1 = @inbounds Fields.field_values(lvl1.ᶜlg_1)[]
        sfc_factor = surface_c3_flux_factor(lg_f1)
        τ_old = @inbounds Fields.field_values(lvl1.sfc_τ)[]
        f_old = Geometry.UVVector(
            C12(τ_old.components.data[1], τ_old.components.data[2]),
            lg_c1,
        )
        f_old_sv = SA.SVector(f_old.components.data[1], f_old.components.data[2])
        uₕ1 = @inbounds Fields.field_values(lvl1.ᶜuₕ_1)[]
        u₃1 = @inbounds Fields.field_values(lvl1.ᶠu₃_1)[]
        u₃2 = @inbounds Fields.field_values(lvl1.ᶠu₃_2)[]
        uv1 = Geometry.UVVector(uₕ1, lg_c1) + Geometry.UVVector((u₃1 + u₃2) / 2, lg_c1)
        u1_old = uv1.components.data[1]
        u2_old = uv1.components.data[2]
        u_sq = u1_old * u1_old + u2_old * u2_old
        dot_fu = f_old_sv[1] * u1_old + f_old_sv[2] * u2_old
        # Column-level surface check (uniform across all levels in a column).
        if u_sq > ε && dot_fu < z
            γ_drag = -dot_fu / u_sq
            diag_extra_1 = Δt * sfc_factor * γ_drag
        end
        jf_bot_sv = sfc_factor * f_old_sv
    end

    ᶜuv = @. _cell_physical_uv_svector(ᶜuₕ, ᶜinterp(ᶠu₃), ᶜlg)
    ᶠset_zero = _zero_boundary_op(z)
    ᶠG = if !HasDiff
        @. zero(ᶠlg.J)
    elseif HasRhoK
        @. ᶠset_zero(vertical_face_conductance(ᶠlg, ᶠinterp(ᶜρ) * ᶠw_in))
    else
        @. ᶠset_zero(vertical_face_conductance(ᶠlg, ᶠw_in))
    end
    ᶜJ = ᶜlg.J
    add_extra = _AddLevel1(diag_extra_1)
    ᶜmass = @. add_extra(ᶜJ * ᶜρ)
    mat_op = _SymmetricDiffusionMatrixF2C(Δt)
    ᶜA = @. mat_op(ᶠG, ᶜmass)

    ᶠset_bcs = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(jf_bot_sv),
        top = Operators.SetValue(z2),
    )
    ᶠdiff = Operators.CenterDifferenceC2F()
    ᶠJF0 = @. ᶠset_bcs(-(ᶠG) * ᶠdiff(ᶜuv))
    ᶜδu = _solve_symmetric_diffusion_increment(ᶜA, ᶠG, ᶜmass, ᶠJF0, Δt, Val(HasDiff))

    @. ᶜuₕ = _apply_uv_increment(ᶜuₕ, ᶜδu, ᶜlg)
    if HasSfc && γ_drag > z
        δu_1 = Fields.level(ᶜδu, 1)
        upd_τ = _UpdateRobinStress(f_old_sv[1], f_old_sv[2], γ_drag)
        sfc_τ = lvl1.sfc_τ
        ᶜlg_1 = lvl1.ᶜlg_1
        @. sfc_τ = upd_τ(sfc_τ, ᶜlg_1, δu_1)
    end
    if !(ᶜK_out isa Tuple{})
        ᶜK_out .= compute_kinetic(ᶜuₕ, ᶠu₃)
    end
end

@noinline function _launch_momentum_horizontal_diffusion!(
    ::Val{HasRhoK},
    ::Val{HasDiff},
    ::Val{HasSfc},
    Y,
    ᶠw_in,
    ᶜK_out,
    sfc_τ,
    Δt_FT::FT,
) where {HasRhoK, HasDiff, HasSfc, FT}
    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶠlg = Fields.local_geometry_field(Y.f)
    lvl1 = (;
        ᶜlg_1 = Fields.level(ᶜlg, 1),
        ᶠlg_1 = Fields.level(ᶠlg, Fields.half),
        ᶜuₕ_1 = Fields.level(Y.c.uₕ, 1),
        ᶠu₃_1 = Fields.level(Y.f.u₃, Fields.half),
        ᶠu₃_2 = Fields.level(Y.f.u₃, 1 + Fields.half),
        sfc_τ,
    )
    op = _MomentumHorizontalDiffusionKernel{HasRhoK, HasDiff, HasSfc, FT}(Δt_FT)
    DataLayouts.foreach_column(
        op,
        Y.c.uₕ,
        Y.c.ρ,
        Y.f.u₃,
        ᶜlg,
        ᶠlg,
        ᶠw_in,
        ᶜK_out,
        lvl1;
        mask = Spaces.get_mask(axes(Y.c)),
    )
    return nothing
end

@inline function _dispatch_momentum_horizontal_diffusion!(
    has_rho_k::Val,
    has_diff::Val{HasDiff},
    has_sfc::Val{HasSfc},
    Y,
    p,
    ᶠw_in,
    Δt_FT,
    refresh_kinetic::Bool,
) where {HasDiff, HasSfc}
    w_arg = HasDiff ? ᶠw_in : ()
    τ_arg = HasSfc ? p.precomputed.sfc_conditions.ρ_flux_uₕ : ()
    if refresh_kinetic
        _launch_momentum_horizontal_diffusion!(
            has_rho_k, has_diff, has_sfc, Y, w_arg, p.precomputed.ᶜK, τ_arg, Δt_FT,
        )
    else
        _launch_momentum_horizontal_diffusion!(
            has_rho_k, has_diff, has_sfc, Y, w_arg, (), τ_arg, Δt_FT,
        )
    end
    return nothing
end

"""
    step_momentum_vertical_diffusion!(
        Y, p, ᶠw_in, Δt_FT, has_diff, has_sfc;
        has_rho_k = false, refresh_kinetic = false,
    )

Advance horizontal momentum `Y.c.uₕ` (and optionally refresh `p.precomputed.ᶜK`)
with a level-parallel `DataLayouts.foreach_column` backward-Euler tridiagonal
solve (`SVector{2}`-batched `single_field_solve!`—PCR across level threads on
GPUs, Thomas on one thread—plus one refinement step) and implicit Robin surface
drag whenever `has_sfc = true` (both standalone and coupled `PrescribedSurface`
runs), preventing lowest-level velocity sign reversal when `drag_cfl > 1`. Set
`has_rho_k = true` when `ᶠw_in` holds the bare diffusivity `ᶠK_u` (so the kernel
multiplies by `ᶠinterp(ᶜρ)`) and `false` when `ᶠw_in` already holds `ρ K_u`.
Whenever implicit Robin drag is active (`γ_drag > 0`), the kernel writes the
realized surface stress `τ_old - γ_drag δu₁` back to
`p.precomputed.sfc_conditions.ρ_flux_uₕ` (which
`accumulate_substep_mean_surface_fluxes!` averages across `PrognosticEDMFX`
substeps), keeping `γ_drag` consistent across substeps, matching the `tauu`/
`tauv` diagnostics to the momentum actually removed from the atmosphere, and
exposing the realized step-mean stress for coupled drivers.
"""
function step_momentum_vertical_diffusion!(
    Y,
    p,
    ᶠw_in,
    Δt_FT::FT,
    has_diff::Bool,
    has_sfc::Bool;
    has_rho_k::Bool = false,
    refresh_kinetic::Bool = false,
) where {FT}
    if has_diff
        if has_rho_k
            if has_sfc
                _dispatch_momentum_horizontal_diffusion!(
                    Val(true), Val(true), Val(true),
                    Y, p, ᶠw_in, Δt_FT, refresh_kinetic,
                )
            else
                _dispatch_momentum_horizontal_diffusion!(
                    Val(true), Val(true), Val(false),
                    Y, p, ᶠw_in, Δt_FT, refresh_kinetic,
                )
            end
        else
            if has_sfc
                _dispatch_momentum_horizontal_diffusion!(
                    Val(false), Val(true), Val(true),
                    Y, p, ᶠw_in, Δt_FT, refresh_kinetic,
                )
            else
                _dispatch_momentum_horizontal_diffusion!(
                    Val(false), Val(true), Val(false),
                    Y, p, ᶠw_in, Δt_FT, refresh_kinetic,
                )
            end
        end
    elseif has_sfc
        _dispatch_momentum_horizontal_diffusion!(
            Val(false), Val(false), Val(true),
            Y, p, ᶠw_in, Δt_FT, refresh_kinetic,
        )
    end
    return nothing
end

# Physical vertical velocity `w` from a face `u₃`.
@inline _face_physical_w(u₃, lg) = Geometry.WVector(u₃, lg).components.data[1]

# Symmetric face-space backward-Euler tridiagonal row for Smagorinsky vertical
# velocity (`w`) diffusion with fixed boundary `w` (`δw = 0` on boundary faces)
# and center conductances `ᶜG_w = 2 J g³³ ρ νₜ`, given face mass `ᶠJρ`.
struct _SmagorinskyWMatrixC2F{FT} <: Operators.FiniteDifferenceOperator
    Δt::FT
end
Operators.return_space(::_SmagorinskyWMatrixC2F, ᶜG_w, ᶠJρ) =
    Operators.check_centers(ᶜG_w) && Operators.check_faces(ᶠJρ) &&
    Fields.shared_space(ᶠJρ)
Operators.return_eltype(::_SmagorinskyWMatrixC2F{FT}, ᶜG_w, ᶠJρ) where {FT} =
    MatrixFields.TridiagonalMatrixRow{promote_type(FT, eltype(ᶜG_w), eltype(ᶠJρ))}
Operators.stencil_interior_width(::_SmagorinskyWMatrixC2F, ᶜG_w, ᶠJρ) =
    ((-Operators.half, Operators.half), (0, 0))
Operators.reads_without_branching(::_SmagorinskyWMatrixC2F) = true
Operators.reads_neighbors(::_SmagorinskyWMatrixC2F, ᶜG_w, ᶠJρ) = (Val(true), Val(false))
Base.@propagate_inbounds Operators.stencil_value(
    op::_SmagorinskyWMatrixC2F, space, idx, ᶜG_w, ᶠJρ,
) = Operators.stencil_interior(op, space, idx, ᶜG_w, ᶠJρ)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_SmagorinskyWMatrixC2F, space, idx, ᶜG_w, ᶠJρ,
)
    f_lo = Operators.left_face_boundary_idx(space)
    f_hi = Operators.right_face_boundary_idx(space)
    is_boundary = (idx == f_lo) | (idx == f_hi)
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    i_lo = clamp(idx - Operators.half, c_lo, c_hi)
    i_hi = clamp(idx + Operators.half, c_lo, c_hi)
    G_bot = Operators.column_value(ᶜG_w, space, i_lo)
    G_top = Operators.column_value(ᶜG_w, space, i_hi)
    Jρ_f = Operators.column_value(ᶠJρ, space, idx)
    Δt, G_bot, G_top, Jρ_f = promote(op.Δt, G_bot, G_top, Jρ_f)
    z = zero(Δt)
    sub = ifelse(is_boundary | (idx == f_lo + 1), z, -Δt * G_bot)
    diag = ifelse(is_boundary, one(Δt), muladd(Δt, G_top + G_bot, Jρ_f))
    sup = ifelse(is_boundary | (idx == f_hi - 1), z, -Δt * G_top)
    return MatrixFields.TridiagonalMatrixRow(sub, diag, sup)
end

# Level-parallel column kernel for vertical-velocity (`w`) diffusion with the
# Smagorinsky-Lilly vertical stress `τ₃₃ = -2 νₜ ∂w/∂z`, fixed boundary `w`, a
# compensating `C12` update to `ᶜuₕ` that keeps physical horizontal velocity
# fixed on sloped coordinates, and fused `ᶜK` refresh.
struct _VerticalVelocitySmagorinskyDiffusionKernel{FT}
    Δt::FT
end

@inline function (op::_VerticalVelocitySmagorinskyDiffusionKernel{FT})(
    ᶠu₃,
    ᶜuₕ,
    ᶜρ,
    ᶜνₜ_v,
    ᶜlg,
    ᶠlg,
    ᶜK_out,
) where {FT}
    Δt = op.Δt
    z = zero(FT)
    ᶜG_w = @. vertical_face_conductance(ᶜlg, 2 * ᶜρ * ᶜνₜ_v)
    ᶠset_zero = _zero_boundary_op(z)
    ᶠJρ = @. ᶠset_zero(ᶠlg.J * ᶠinterp(ᶜρ))
    mat_op = _SmagorinskyWMatrixC2F(Δt)
    ᶠA = @. mat_op(ᶜG_w, ᶠJρ)
    ᶠw = @. _face_physical_w(ᶠu₃, ᶠlg)
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶠdiff = Operators.CenterDifferenceC2F()
    ᶜF_w0 = @. -(ᶜG_w) * ᶜdiff(ᶠw)
    ᶠrhs = @. ᶠset_zero(-(Δt) * ᶠdiff(ᶜF_w0))
    ᶠδw = Operators.register_similar(ᶠrhs, FT)
    MatrixFields.single_field_solve!(ᶠδw, ᶠA, ᶠrhs)
    ᶜF_w = @. ᶜF_w0 - ᶜG_w * ᶜdiff(ᶠδw)
    ᶠres = @. ᶠset_zero(-(ᶠJρ) * ᶠδw - Δt * ᶠdiff(ᶜF_w))
    ᶠcorr = Operators.register_similar(ᶠrhs, FT)
    MatrixFields.single_field_solve!(ᶠcorr, ᶠA, ᶠres)
    @. ᶠδw += ᶠcorr

    ᶠΔu₃ = @. C3(Geometry.WVector(ᶠδw), ᶠlg)
    @. ᶠu₃ += ᶠΔu₃
    # `C12` of the `w` increment cancels the `UV` part of `C3(Δu₃)`, so the
    # physical horizontal velocity stays fixed; it is zero on flat coordinates.
    @. ᶜuₕ += C12(Geometry.WVector(ᶜinterp(ᶠΔu₃), ᶜlg), ᶜlg)
    ᶜK_out .= compute_kinetic(ᶜuₕ, ᶠu₃)
end

@noinline function _step_vertical_velocity_smagorinsky_diffusion!(
    Y,
    p,
    Δt_FT::FT,
) where {FT}
    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶠlg = Fields.local_geometry_field(Y.f)
    DataLayouts.foreach_column(
        _VerticalVelocitySmagorinskyDiffusionKernel(Δt_FT),
        Y.f.u₃,
        Y.c.uₕ,
        Y.c.ρ,
        p.precomputed.ᶜνₜ_v,
        ᶜlg,
        ᶠlg,
        p.precomputed.ᶜK;
        mask = Spaces.get_mask(axes(Y.c)),
    )
    return nothing
end

# Pointwise pre-step thermodynamics for vertical diffusion: populates the heat
# capacity, vapor/condensate enthalpies, and diffusing condensate scratch
# fields before `ρq_tot` and `ρ` advance, and optionally writes the diffusing
# water density `ρq_tot - (ρq_rai + ρq_sno)` for non-equilibrium models without
# precipitation diffusion.
struct _VerticalDiffusionThermoPrepOp{HasNonEquil, TP} <: ColumnSweep
    thermo_params::TP
    precipitation::Bool
end

@inline _write_optional_point!(::Tuple{}, _) = nothing
@inline function _write_optional_point!(pt, val)
    @inbounds pt[] = val
    return nothing
end

@inline function (op::_VerticalDiffusionThermoPrepOp{HasNonEquil})(
    ρ_pt,
    ρe_pt,
    ρqt_pt,
    nonequil_pt,
    Φ_pt,
    K_pt,
    uv_pt,
    ρq_eff_pt,
) where {HasNonEquil}
    tps = op.thermo_params
    @inbounds begin
        ρ_k = ρ_pt[]
        FT = typeof(ρ_k)
        ε = eps(FT)
        inv_ρ = inv(max(ρ_k, ε))
        ρqt_k = ρqt_pt[]
        qt_nn = max(zero(FT), ρqt_k * inv_ρ)
        ql_nn =
            HasNonEquil ? max(zero(FT), nonequil_pt.ρq_lcl[] * inv_ρ) : zero(FT)
        qi_nn =
            HasNonEquil ? max(zero(FT), nonequil_pt.ρq_icl[] * inv_ρ) : zero(FT)
        ρqr_k = HasNonEquil ? nonequil_pt.ρq_rai[] : zero(FT)
        ρqs_k = HasNonEquil ? nonequil_pt.ρq_sno[] : zero(FT)
        qr_nn = max(zero(FT), ρqr_k * inv_ρ)
        qs_nn = max(zero(FT), ρqs_k * inv_ρ)
        Φ_k = Φ_pt[]
        ts = cell_thermo_state(
            tps,
            Val(HasNonEquil),
            Val(true),
            ρ_k,
            ρe_pt[],
            Φ_k,
            K_pt[],
            qt_nn,
            ql_nn + qr_nn,
            qi_nn + qs_nn,
        )
        T_k = ts.T

        q_t_diff =
            (HasNonEquil && !op.precipitation) ?
            max(zero(FT), qt_nn - qr_nn - qs_nn) : qt_nn
        q_l_diff = if HasNonEquil
            op.precipitation ? (ql_nn + qr_nn) : ql_nn
        else
            ts.q_liq
        end
        q_i_diff = if HasNonEquil
            op.precipitation ? (qi_nn + qs_nn) : qi_nn
        else
            ts.q_ice
        end
        uv_pt.cp[] = TD.cp_m(tps, q_t_diff, q_l_diff, q_i_diff)
        uv_pt.hvp[] = TD.enthalpy_vapor(tps, T_k) + Φ_k
        uv_pt.hlv[] = TD.enthalpy_liquid(tps, T_k) - TD.enthalpy_vapor(tps, T_k)
        uv_pt.hiv[] = TD.enthalpy_ice(tps, T_k) - TD.enthalpy_vapor(tps, T_k)
        uv_pt.ql_diff[] = q_l_diff
        uv_pt.qi_diff[] = q_i_diff
        if HasNonEquil && !op.precipitation
            _write_optional_point!(ρq_eff_pt, ρqt_k - (ρqr_k + ρqs_k))
        end
    end
    return nothing
end

function _prepare_vertical_diffusion_thermo!(
    ::Val{HasNonEquil},
    uv_c,
    ᶜρq_eff,
    Y,
    p,
    thermo_params,
    precipitation::Bool,
) where {HasNonEquil}
    uv_data = uv_c.components.data
    uv_out = (;
        cp = Fields.field_values(uv_data.:1),
        hvp = Fields.field_values(uv_data.:2),
        hlv = Fields.field_values(uv_data.:3),
        hiv = Fields.field_values(uv_data.:4),
        ql_diff = Fields.field_values(uv_data.:5),
        qi_diff = Fields.field_values(uv_data.:6),
    )
    nonequil_in = if HasNonEquil
        (;
            ρq_lcl = Fields.field_values(Y.c.ρq_lcl),
            ρq_icl = Fields.field_values(Y.c.ρq_icl),
            ρq_rai = Fields.field_values(Y.c.ρq_rai),
            ρq_sno = Fields.field_values(Y.c.ρq_sno),
        )
    else
        ()
    end
    ρq_eff_out = isnothing(ᶜρq_eff) ? () : Fields.field_values(ᶜρq_eff)
    DataLayouts.foreach_point(
        _VerticalDiffusionThermoPrepOp{HasNonEquil, typeof(thermo_params)}(
            thermo_params, precipitation,
        ),
        Fields.field_values(Y.c.ρ),
        Fields.field_values(Y.c.ρe_tot),
        Fields.field_values(Y.c.ρq_tot),
        nonequil_in,
        Fields.field_values(p.core.ᶜΦ),
        Fields.field_values(p.precomputed.ᶜK),
        uv_out,
        ρq_eff_out;
        mask = Spaces.get_mask(axes(Y.c)),
    )
    return nothing
end

# 1-level pointwise functor capping downward standalone surface moisture flux
# against cell-1 available effective water mass.
struct _CapSurfaceMoistureFluxOp{TP, FT} <: ColumnSweep
    thermo_params::TP
    Δt::FT
    is_prescribed_sfc::Bool
end

@inline function (op::_CapSurfaceMoistureFluxOp)(
    sfc_q_pt,
    sfc_h_pt,
    sfc_T_pt,
    ᶠlg_bot_pt,
    ᶜJ_1_pt,
    ᶜρq_eff_1_pt,
)
    _cap_standalone_surface_moisture_flux!(
        sfc_q_pt,
        sfc_h_pt,
        sfc_T_pt,
        @inbounds(ᶠlg_bot_pt[]),
        @inbounds(ᶜJ_1_pt[] * ᶜρq_eff_1_pt[]),
        op.Δt,
        op.thermo_params,
        op.is_prescribed_sfc,
    )
    return nothing
end

# Cap downward standalone surface moisture flux, diffuse `ᶜρq_eff`, and update
# `ρ` (and `ρq_tot` when `ᶜρq_eff !== Y.c.ρq_tot`) in flux-divergence form.
# Concrete `ᶜρq_eff` avoids a `Union` between `p.scratch.ᶜtemp_scalar` and
# `Y.c.ρq_tot`.
@inline function _solve_effective_total_water_diffusion!(
    ᶜρq_eff,
    update_ρq_tot::Bool,
    Y,
    has_sfc::Bool,
    is_standalone::Bool,
    is_prescribed_sfc::Bool,
    thermo_params,
    Δt_FT,
    ᶜJ,
    ᶠlg,
    ᶠw_h,
    jf_qt,
    sfc_conditions,
)
    FT = typeof(Δt_FT)
    if has_sfc && is_standalone
        ᶠlg_bot = Fields.level(ᶠlg, Operators.left_face_boundary_idx(axes(Y.f)))
        DataLayouts.foreach_point(
            _CapSurfaceMoistureFluxOp(thermo_params, Δt_FT, is_prescribed_sfc),
            Fields.field_values(sfc_conditions.ρ_flux_q_tot),
            Fields.field_values(sfc_conditions.ρ_flux_h_tot),
            Fields.field_values(sfc_conditions.T_sfc),
            Fields.field_values(ᶠlg_bot),
            Fields.field_values(Fields.level(ᶜJ, 1)),
            Fields.field_values(Fields.level(ᶜρq_eff, 1));
            mask = Spaces.get_mask(axes(Y.c)),
        )
    end

    fill!(jf_qt, zero(FT))
    if has_sfc
        ColumnSolvers.implicit_vertical_diffusion!(
            (ᶜρq_eff,),
            Y.c.ρ,
            ᶠw_h,
            Δt_FT;
            bottom_flux = (sfc_conditions.ρ_flux_q_tot,),
            face_flux = (jf_qt,),
        )
    else
        ColumnSolvers.implicit_vertical_diffusion!(
            (ᶜρq_eff,),
            Y.c.ρ,
            ᶠw_h,
            Δt_FT;
            face_flux = (jf_qt,),
        )
    end

    ᶜdiff = Operators.FaceDifferenceF2C()
    if update_ρq_tot
        @. Y.c.ρq_tot -= (Δt_FT / ᶜJ) * ᶜdiff(jf_qt)
    end
    @. Y.c.ρ -= (Δt_FT / ᶜJ) * ᶜdiff(jf_qt)
    return nothing
end

# Prepare pre-step thermodynamic scratch fields, cap downward standalone
# surface moisture flux, diffuse effective total water via ClimaCore's
# `ColumnSolvers.implicit_vertical_diffusion!`, and update `ρ` (and `ρq_tot`
# when precipitation does not diffuse) in flux-divergence form.
function _diffuse_moisture_and_prepare_thermo!(
    Y,
    p,
    has_nonequil::Bool,
    precipitation::Bool,
    has_sfc::Bool,
    is_standalone::Bool,
    is_prescribed_sfc::Bool,
    thermo_params,
    Δt_FT,
    ᶜJ,
    ᶠlg,
    ᶠw_h,
    jf_qt,
    uv_c,
    sfc_conditions,
)
    if has_nonequil && !precipitation
        ᶜρq_eff = p.scratch.ᶜtemp_scalar
        _prepare_vertical_diffusion_thermo!(
            Val(true), uv_c, ᶜρq_eff, Y, p, thermo_params, false,
        )
        _solve_effective_total_water_diffusion!(
            ᶜρq_eff,
            true,
            Y,
            has_sfc,
            is_standalone,
            is_prescribed_sfc,
            thermo_params,
            Δt_FT,
            ᶜJ,
            ᶠlg,
            ᶠw_h,
            jf_qt,
            sfc_conditions,
        )
    else
        if has_nonequil
            _prepare_vertical_diffusion_thermo!(
                Val(true), uv_c, nothing, Y, p, thermo_params, true,
            )
        else
            _prepare_vertical_diffusion_thermo!(
                Val(false), uv_c, nothing, Y, p, thermo_params, precipitation,
            )
        end
        _solve_effective_total_water_diffusion!(
            Y.c.ρq_tot,
            false,
            Y,
            has_sfc,
            is_standalone,
            is_prescribed_sfc,
            thermo_params,
            Δt_FT,
            ᶜJ,
            ᶠlg,
            ᶠw_h,
            jf_qt,
            sfc_conditions,
        )
    end
    return nothing
end

# Pointwise mid-step temperature `T` and heat capacity `cv` for the enthalpy
# diffusion `δT` solve, holding the pre-step condensate partition fixed under
# equilibrium microphysics so a layer well mixed in `(s_l, q_t)` stays a fixed
# point at every diffusion number.
struct _EnthalpyMidThermoOp{HasQ, HasNonEquil, TP}
    tps::TP
end

@inline function (op::_EnthalpyMidThermoOp{false, false})(
    ρ::FT,
    ρe::FT,
    K::FT,
    Φ::FT,
) where {FT}
    ts = cell_thermo_state(
        op.tps, Val(false), Val(false), ρ, ρe, Φ, K, zero(FT), zero(FT), zero(FT),
    )
    return (; T = ts.T, cv = TD.Parameters.cv_d(op.tps))
end

@inline function (op::_EnthalpyMidThermoOp{true, false})(
    ρ::FT, ρe::FT, ρqt::FT, K::FT, Φ::FT, ql_diff::FT, qi_diff::FT,
) where {FT}
    inv_ρ = inv(max(ρ, eps(FT)))
    qt_nn = max(zero(FT), ρqt * inv_ρ)
    e_int = ρe * inv_ρ - K - Φ
    return (;
        T = TD.air_temperature(op.tps, e_int, qt_nn, ql_diff, qi_diff),
        cv = TD.cv_m(op.tps, qt_nn, ql_diff, qi_diff),
    )
end

@inline function (op::_EnthalpyMidThermoOp{true, true})(
    ρ::FT, ρe::FT, ρqt::FT, ρql::FT, ρqi::FT, ρqr::FT, ρqs::FT, K::FT, Φ::FT,
) where {FT}
    z = zero(FT)
    inv_ρ = inv(max(ρ, eps(FT)))
    qt_nn = max(z, ρqt * inv_ρ)
    ts = cell_thermo_state(
        op.tps,
        Val(true),
        Val(true),
        ρ,
        ρe,
        Φ,
        K,
        qt_nn,
        max(z, ρql * inv_ρ) + max(z, ρqr * inv_ρ),
        max(z, ρqi * inv_ρ) + max(z, ρqs * inv_ρ),
    )
    return (; T = ts.T, cv = TD.cv_m(op.tps, qt_nn, ts.q_liq, ts.q_ice))
end

# Level-parallel column kernel for vertical diffusion of energy following the
# moisture solve: applies the realized water-enthalpy flux to `ᶜρe`, solves the
# backward-Euler diffusion of liquid-ice static energy for `δT` via
# `single_field_solve!` (PCR across level threads on GPUs, Thomas on one
# thread) plus one refinement step, and updates `ᶜρe` in exact flux-divergence
# form.
#
# Inputs/outputs: `state` holds `(ᶜρ, ᶜρe)` (plus `ᶜρqt` when `HasQ`, and
# `ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs` when `HasNonEquil`), mutating `ᶜρe` in place;
# `geom` holds `(ᶜJ, ᶠlg, ᶜΦ, ᶜK)`; `thermo` holds
# `(ᶜcp, ᶜhvp, ᶜhlv, ᶜhiv, ᶜql_diff, ᶜqi_diff)` when `HasQ` (`()` otherwise);
# `fluxes` holds `ᶠw_h`, plus `ᶠjf_qt` (`ᶠtemp_UVW.:1`, upward-positive
# extensive total-water flux from the moisture solve) when `HasQ`, plus either
# `ᶠjf_sl` (`ᶠtemp_UVWxUVW.:1`, written with the interior upward-positive
# extensive liquid-ice static energy flux) when `Blend = true` or
# `(ᶠjf_ql, ᶠjf_qi)` (`ᶠtemp_UVWxUVW.:2`, `.:3`, read) when `HasNonEquil && !Blend`;
# `sfc` holds `(ᶠlg_1, sfc_h)` when `HasSfc = true` (`()` otherwise).
struct _EnthalpyVerticalDiffusionKernel{HasQ, HasNonEquil, Blend, HasSfc, TP, FT}
    thermo_params::TP
    Δt::FT
end

@inline function (op::_EnthalpyVerticalDiffusionKernel{
    HasQ,
    HasNonEquil,
    Blend,
    HasSfc,
    TP,
    FT,
})(
    state,
    geom,
    thermo,
    fluxes,
    sfc,
) where {HasQ, HasNonEquil, Blend, HasSfc, TP, FT}
    Δt = op.Δt
    z = zero(FT)
    tps = op.thermo_params
    cp_d = TD.Parameters.cp_d(tps)
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶠdiff = Operators.CenterDifferenceC2F()
    ᶠset_zero = _zero_boundary_op(z)

    ᶜρ = state.ᶜρ
    ᶜρe = state.ᶜρe
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    ᶜΦ = geom.ᶜΦ
    ᶜK = geom.ᶜK
    ᶠw_h = fluxes.ᶠw_h

    # Apply the realized vapor-enthalpy flux `hvp_f * jf_qt` (plus realized
    # condensate enthalpy fluxes for unblended non-equilibrium microphysics) to
    # `ᶜρe`. For equilibrium microphysics and the blended cloud-species flux,
    # the condensate gradient flux enters directly into the initial `δT` face
    # flux below, keeping `Δs_l = 0` exact without Float32 cancellation.
    if HasQ
        ᶜhvp = thermo.ᶜhvp
        ᶠjf_qt = fluxes.ᶠjf_qt
        ᶠjf_w = if HasNonEquil && !Blend
            ᶜhlv = thermo.ᶜhlv
            ᶜhiv = thermo.ᶜhiv
            ᶠjf_ql = fluxes.ᶠjf_ql
            ᶠjf_qi = fluxes.ᶠjf_qi
            @. ᶠset_zero(
                ᶠinterp(ᶜhvp) * ᶠjf_qt +
                ᶠinterp(ᶜhlv) * ᶠjf_ql +
                ᶠinterp(ᶜhiv) * ᶠjf_qi,
            )
        else
            @. ᶠset_zero(ᶠinterp(ᶜhvp) * ᶠjf_qt)
        end
        @. ᶜρe -= (Δt / ᶜJ) * ᶜdiff(ᶠjf_w)
    end

    mid_op = _EnthalpyMidThermoOp{HasQ, HasNonEquil, TP}(tps)
    ᶜT_cv = if !HasQ
        @. mid_op(ᶜρ, ᶜρe, ᶜK, ᶜΦ)
    elseif !HasNonEquil
        @. mid_op(
            ᶜρ, ᶜρe, state.ᶜρqt, ᶜK, ᶜΦ, thermo.ᶜql_diff, thermo.ᶜqi_diff,
        )
    else
        @. mid_op(
            ᶜρ, ᶜρe, state.ᶜρqt, state.ᶜρql, state.ᶜρqi, state.ᶜρqr, state.ᶜρqs,
            ᶜK, ᶜΦ,
        )
    end
    ᶜT_star = ᶜT_cv.T
    ᶜcv = ᶜT_cv.cv

    ᶠG = @. ᶠset_zero(vertical_face_conductance(ᶠlg, ᶠw_h))
    ᶠcp = HasQ ? (@. ᶠinterp(thermo.ᶜcp)) : cp_d
    ᶠGcp = @. ᶠG * ᶠcp
    ᶜmass = @. ᶜJ * ᶜρ * ᶜcv
    mat_op = _SymmetricDiffusionMatrixF2C(Δt)
    ᶜA = @. mat_op(ᶠGcp, ᶜmass)

    JF_sfc_h = if HasSfc
        Geometry.Jcontravariant3(
            @inbounds(Fields.field_values(sfc.sfc_h)[]),
            @inbounds(Fields.field_values(sfc.ᶠlg_1)[]),
        )
    else
        z
    end
    ᶠset_bcs = Operators.SetBoundaryOperator(;
        bottom = Operators.SetValue(JF_sfc_h),
        top = Operators.SetValue(z),
    )
    ᶠΔs_l = if HasQ && (!HasNonEquil || Blend)
        @. ᶠcp * ᶠdiff(ᶜT_star) +
           ᶠdiff(ᶜΦ) +
           ᶠinterp(thermo.ᶜhlv) * ᶠdiff(thermo.ᶜql_diff) +
           ᶠinterp(thermo.ᶜhiv) * ᶠdiff(thermo.ᶜqi_diff)
    else
        @. ᶠcp * ᶠdiff(ᶜT_star) + ᶠdiff(ᶜΦ)
    end
    ᶠjf_0 = @. ᶠset_bcs(-(ᶠG) * ᶠΔs_l)
    ᶠjf_final = _solve_symmetric_diffusion_flux(ᶜA, ᶠGcp, ᶜmass, ᶠjf_0, Δt)
    if HasNonEquil && Blend
        ᶠjf_sl = fluxes.ᶠjf_sl
        @. ᶠjf_sl = ᶠset_zero(ᶠjf_final)
    end
    @. ᶜρe -= (Δt / ᶜJ) * ᶜdiff(ᶠjf_final)
end

@noinline function _launch_enthalpy_vertical_diffusion!(
    ::Val{HasQ},
    ::Val{HasNonEquil},
    ::Val{Blend},
    ::Val{HasSfc},
    Y,
    p,
    thermo_params,
    Δt_FT::FT,
    ᶜJ,
    ᶠlg,
    ᶠw_h,
    jf_qt,
    uv_c,
    jf_sl,
    jf_ql,
    jf_qi,
    sfc_conditions,
) where {HasQ, HasNonEquil, Blend, HasSfc, FT}
    uv_data = uv_c.components.data
    state = if !HasQ
        (; ᶜρ = Y.c.ρ, ᶜρe = Y.c.ρe_tot)
    elseif !HasNonEquil
        (; ᶜρ = Y.c.ρ, ᶜρe = Y.c.ρe_tot, ᶜρqt = Y.c.ρq_tot)
    else
        (;
            ᶜρ = Y.c.ρ,
            ᶜρe = Y.c.ρe_tot,
            ᶜρqt = Y.c.ρq_tot,
            ᶜρql = Y.c.ρq_lcl,
            ᶜρqi = Y.c.ρq_icl,
            ᶜρqr = Y.c.ρq_rai,
            ᶜρqs = Y.c.ρq_sno,
        )
    end
    geom = (; ᶜJ, ᶠlg, ᶜΦ = p.core.ᶜΦ, ᶜK = p.precomputed.ᶜK)
    thermo = if HasQ
        (;
            ᶜcp = uv_data.:1,
            ᶜhvp = uv_data.:2,
            ᶜhlv = uv_data.:3,
            ᶜhiv = uv_data.:4,
            ᶜql_diff = uv_data.:5,
            ᶜqi_diff = uv_data.:6,
        )
    else
        ()
    end
    fluxes = if !HasQ
        (; ᶠw_h)
    elseif !HasNonEquil
        (; ᶠw_h, ᶠjf_qt = jf_qt)
    elseif Blend
        (; ᶠw_h, ᶠjf_qt = jf_qt, ᶠjf_sl = jf_sl)
    else
        (; ᶠw_h, ᶠjf_qt = jf_qt, ᶠjf_ql = jf_ql, ᶠjf_qi = jf_qi)
    end
    sfc = if HasSfc
        (; ᶠlg_1 = Fields.level(ᶠlg, Fields.half), sfc_h = sfc_conditions.ρ_flux_h_tot)
    else
        ()
    end
    op = _EnthalpyVerticalDiffusionKernel{
        HasQ, HasNonEquil, Blend, HasSfc, typeof(thermo_params), FT,
    }(
        thermo_params, Δt_FT,
    )
    DataLayouts.foreach_column(
        op, state, geom, thermo, fluxes, sfc; mask = Spaces.get_mask(axes(Y.c)),
    )
    return nothing
end

function _step_enthalpy_vertical_diffusion!(
    Y,
    p,
    has_q_tot::Bool,
    has_nonequil::Bool,
    blend::Bool,
    has_sfc::Bool,
    thermo_params,
    Δt_FT,
    ᶜJ,
    ᶠlg,
    ᶠw_h,
    jf_qt,
    uv_c,
    jf_sl,
    jf_ql,
    jf_qi,
    sfc_conditions,
)
    args = (
        Y, p, thermo_params, Δt_FT, ᶜJ, ᶠlg, ᶠw_h, jf_qt, uv_c, jf_sl, jf_ql,
        jf_qi, sfc_conditions,
    )
    if !has_q_tot
        has_sfc ?
        _launch_enthalpy_vertical_diffusion!(
            Val(false),
            Val(false),
            Val(false),
            Val(true),
            args...,
        ) :
        _launch_enthalpy_vertical_diffusion!(
            Val(false),
            Val(false),
            Val(false),
            Val(false),
            args...,
        )
    elseif !has_nonequil
        has_sfc ?
        _launch_enthalpy_vertical_diffusion!(
            Val(true),
            Val(false),
            Val(false),
            Val(true),
            args...,
        ) :
        _launch_enthalpy_vertical_diffusion!(
            Val(true),
            Val(false),
            Val(false),
            Val(false),
            args...,
        )
    elseif blend
        has_sfc ?
        _launch_enthalpy_vertical_diffusion!(
            Val(true),
            Val(true),
            Val(true),
            Val(true),
            args...,
        ) :
        _launch_enthalpy_vertical_diffusion!(
            Val(true),
            Val(true),
            Val(true),
            Val(false),
            args...,
        )
    else
        has_sfc ?
        _launch_enthalpy_vertical_diffusion!(
            Val(true),
            Val(true),
            Val(false),
            Val(true),
            args...,
        ) :
        _launch_enthalpy_vertical_diffusion!(
            Val(true),
            Val(true),
            Val(false),
            Val(false),
            args...,
        )
    end
    return nothing
end

# Blend weight `λ` (`cloud_species_flux_blend`) and equilibrium condensate
# sensitivities `(c_qt, c_sl)` (`equilibrium_condensate_sensitivities`) of the
# blended cloud-species flux of `phase` in one cell. The relaxation time is
# `τ_const` when `use_const_τ`.
@inline function _cloud_species_blend_coefficients(
    thermo_params,
    cmp,
    T,
    ρ_air,
    q_tot,
    q_liq,
    q_ice,
    l_mix,
    tke,
    sgs_moments,
    c_d,
    τ_const,
    use_const_τ::Bool,
    phase,
)
    τ_μ = if use_const_τ || isnothing(cmp)
        τ_const
    else
        cloud_species_relaxation_time(
            cmp, thermo_params, T, ρ_air, q_tot, q_liq, q_ice, phase,
        )
    end
    λ = cloud_species_flux_blend(l_mix, tke, c_d, τ_μ)
    c_qt, c_sl = equilibrium_condensate_sensitivities(
        thermo_params,
        T,
        ρ_air,
        q_tot,
        q_liq,
        q_ice,
        sgs_moments.sigma_S,
        sgs_moments.λ_eq,
        phase,
    )
    return (λ, c_qt, c_sl)
end

# Pointwise evaluation of both cloud phases' blend weights and equilibrium
# condensate sensitivities from the same pre-diffusion state, preserving
# mixed-phase partition symmetry (`χ_liq + χ_ice == 1`), returned as
# `(; c_l, c_i)` with each entry `SA.SVector(λ, c_qt, c_sl)`. Matches
# `diffusing_water_phases(..., Val(Precipitation))`: excludes rain and snow
# from `q_tot` when `Precipitation = false`, or adds them to liquid/ice when
# `Precipitation = true`.
struct _BlendedCloudCoefficientsOp{Precipitation, TP, CMP, FT}
    thermo_params::TP
    cmp::CMP
    c_d::FT
    τ_const_liq::FT
    τ_const_ice::FT
    use_const_τ::Bool
end

@inline function (op::_BlendedCloudCoefficientsOp{Precipitation, TP, CMP, FT})(
    ρ_k::FT,
    ρtke_k::FT,
    ρqt_k::FT,
    ρql_k::FT,
    ρqi_k::FT,
    ρqr_k::FT,
    ρqs_k::FT,
    T_k::FT,
    p_k::FT,
    l_mix_k::FT,
    mom_k,
) where {Precipitation, TP, CMP, FT}
    z = zero(FT)
    inv_ρ = inv(max(ρ_k, eps(FT)))
    if Precipitation
        qt_k = max(z, ρqt_k * inv_ρ)
        ql_k = max(z, (ρql_k + ρqr_k) * inv_ρ)
        qi_k = max(z, (ρqi_k + ρqs_k) * inv_ρ)
    else
        qt_k = max(z, (ρqt_k - ρqr_k - ρqs_k) * inv_ρ)
        ql_k = max(z, ρql_k * inv_ρ)
        qi_k = max(z, ρqi_k * inv_ρ)
    end
    ρ_air = TD.air_density(op.thermo_params, T_k, p_k, qt_k, ql_k, qi_k)
    tke_k = max(z, ρtke_k * inv_ρ)
    λ_l, cqt_l, csl_l = _cloud_species_blend_coefficients(
        op.thermo_params, op.cmp, T_k, ρ_air, qt_k, ql_k, qi_k,
        l_mix_k, tke_k, mom_k, op.c_d, op.τ_const_liq, op.use_const_τ,
        TD.Liquid(),
    )
    λ_i, cqt_i, csl_i = _cloud_species_blend_coefficients(
        op.thermo_params, op.cmp, T_k, ρ_air, qt_k, ql_k, qi_k,
        l_mix_k, tke_k, mom_k, op.c_d, op.τ_const_ice, op.use_const_τ,
        TD.Ice(),
    )
    return (;
        c_l = SA.SVector(λ_l, cqt_l, csl_l),
        c_i = SA.SVector(λ_i, cqt_i, csl_i),
    )
end

# Level-parallel blended diffusion solve for one cloud phase (`ᶜρχ`), combining
# a donor-limited equilibrium face flux (weight `λ`) with backward-Euler
# gradient diffusion (weight `1 - λ`), from packed blend vector `ᶜc = (λ, c_qt, c_sl)`.
@inline function _solve_blended_cloud_phase!(
    ᶜρχ,
    ᶜρ,
    ᶜmass,
    ᶜJ,
    ᶠG_h,
    ᶠjf_qt,
    ᶠjf_sl,
    ᶜc,
    Δt::FT,
) where {FT}
    z = zero(FT)
    ε = eps(FT)
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶠdiff = Operators.CenterDifferenceC2F()
    ᶠset_zero_sv2 = _zero_boundary_op(SA.SVector(z, z))
    ᶠbf = @. lazy(
        ᶠset_zero_sv2(
            _blend_face_flux_and_conductance(ᶠinterp(ᶜc), ᶠjf_qt, ᶠjf_sl, ᶠG_h),
        ),
    )
    comp1 = _GetComponent{1}()
    comp2 = _GetComponent{2}()
    ᶠjf_cg_raw = @. comp1(ᶠbf)
    ᶠr_don = _donor_scale(ᶠjf_cg_raw, ᶜρχ, ᶜJ, Δt)
    ᶠjf_cg = @. ᶠjf_cg_raw * ᶠr_don

    ᶠG_eff = @. comp2(ᶠbf)
    mat_op = _SymmetricDiffusionMatrixF2C(Δt)
    ᶜA = @. mat_op(ᶠG_eff, ᶜmass)
    ᶜχ0 = @. ᶜρχ / max(ᶜρ, ε)
    ᶠjf_0 = @. ᶠjf_cg - ᶠG_eff * ᶠdiff(ᶜχ0)
    ᶠjf_final = _solve_symmetric_diffusion_flux(ᶜA, ᶠG_eff, ᶜmass, ᶠjf_0, Δt)
    # Commit realized face fluxes `(1 - λ) (-G Δ(χ + δχ)) + jf_cg` in exact
    # flux-divergence form. The energy flux `F_sl + (h_v + Φ) F_qt` of
    # `_EnthalpyVerticalDiffusionKernel` is independent of the blend, so `ρe_tot` stays
    # unchanged here.
    @. ᶜρχ -= (Δt / ᶜJ) * ᶜdiff(ᶠjf_final)
end

# Level-parallel column kernel for blended vertical diffusion of cloud liquid
# (`ρq_lcl`) and cloud ice (`ρq_icl`).
#
# Inputs/outputs: `state` holds `(ᶜρ, ᶜρtke, ᶜρqt, ᶜρql, ᶜρqi, ᶜρqr, ᶜρqs)`
# (mutating `ᶜρql` and `ᶜρqi` in place after both phases' blend coefficients
# are evaluated); `geom` holds `(ᶜJ, ᶠlg)`; `pre` holds `(ᶜT, ᶜp, ᶜl_mix,
# ᶜsgs_moments)`; `fluxes` holds `(ᶠw_h, ᶠjf_qt, ᶠjf_sl)` where `ᶠjf_qt`
# (`ᶠtemp_UVW.:1`) and `ᶠjf_sl` (`ᶠtemp_UVWxUVW.:1`) are the upward-positive
# extensive moisture and liquid-ice static energy face fluxes left by the
# preceding moisture and enthalpy solves.
struct _BlendedCloudDiffusionKernel{Precipitation, TP, CMP, FT}
    coeff_op::_BlendedCloudCoefficientsOp{Precipitation, TP, CMP, FT}
    Δt::FT
end

@inline function (op::_BlendedCloudDiffusionKernel{Precipitation, TP, CMP, FT})(
    state,
    geom,
    pre,
    fluxes,
) where {Precipitation, TP, CMP, FT}
    ᶜρ = state.ᶜρ
    ᶜρql = state.ᶜρql
    ᶜρqi = state.ᶜρqi
    ᶜJ = geom.ᶜJ
    ᶠlg = geom.ᶠlg
    coeff_op = op.coeff_op
    ᶜbl = @. coeff_op(
        ᶜρ,
        state.ᶜρtke,
        state.ᶜρqt,
        ᶜρql,
        ᶜρqi,
        state.ᶜρqr,
        state.ᶜρqs,
        pre.ᶜT,
        pre.ᶜp,
        pre.ᶜl_mix,
        pre.ᶜsgs_moments,
    )
    ᶠset_zero = _zero_boundary_op(zero(FT))
    ᶠG_h = @. ᶠset_zero(vertical_face_conductance(ᶠlg, fluxes.ᶠw_h))
    ᶜmass = @. ᶜJ * ᶜρ
    _solve_blended_cloud_phase!(
        ᶜρql, ᶜρ, ᶜmass, ᶜJ, ᶠG_h, fluxes.ᶠjf_qt, fluxes.ᶠjf_sl, ᶜbl.c_l, op.Δt,
    )
    _solve_blended_cloud_phase!(
        ᶜρqi, ᶜρ, ᶜmass, ᶜJ, ᶠG_h, fluxes.ᶠjf_qt, fluxes.ᶠjf_sl, ᶜbl.c_i, op.Δt,
    )
end

@noinline function _launch_blended_cloud_diffusion!(
    coeff_op,
    Δt_FT,
    Y,
    p,
    ᶜJ,
    ᶠlg,
    ᶠw_h,
    ᶠjf_qt,
    ᶠjf_sl,
)
    state = (;
        ᶜρ = Y.c.ρ,
        ᶜρtke = Y.c.ρtke,
        ᶜρqt = Y.c.ρq_tot,
        ᶜρql = Y.c.ρq_lcl,
        ᶜρqi = Y.c.ρq_icl,
        ᶜρqr = Y.c.ρq_rai,
        ᶜρqs = Y.c.ρq_sno,
    )
    geom = (; ᶜJ, ᶠlg)
    pre = (;
        p.precomputed.ᶜT,
        p.precomputed.ᶜp,
        p.precomputed.ᶜl_mix,
        p.precomputed.ᶜsgs_moments,
    )
    fluxes = (; ᶠw_h, ᶠjf_qt, ᶠjf_sl)
    DataLayouts.foreach_column(
        _BlendedCloudDiffusionKernel(coeff_op, Δt_FT),
        state,
        geom,
        pre,
        fluxes;
        mask = Spaces.get_mask(axes(Y.c)),
    )
    return nothing
end

# Apply vertical diffusion to each entry in `diffused_water_species(Precipitation)`
# that `Y` has, batched with the passive grid-scale tracers (`passive_gs_tracer_names`).
function _diffuse_water_species!(
    Y,
    p,
    ::Val{Precipitation},
    blend::Bool,
    thermo_params,
    Δt_FT,
    ᶜJ,
    ᶠlg,
    ᶠw_h,
    jf_qt,
    jf_sl,
    jf_ql_tot,
    jf_qi_tot,
) where {Precipitation}
    species = diffused_water_species(Precipitation)
    present =
        unrolled_filter(((_, ρχ_name),) -> MatrixFields.has_field(Y.c, ρχ_name), species)
    get_ρχ = ((_, ρχ_name),) -> MatrixFields.get_field(Y.c, ρχ_name)
    passive_ρχs = unrolled_map(
        ρχ_name -> MatrixFields.get_field(Y.c, ρχ_name),
        passive_gs_tracer_names(Y),
    )
    if blend
        cmp = CAP.microphysics_1m_params(p.params)
        c_d = tke_dissipation_coefficient(CAP.turbconv_params(p.params))
        use_const_τ = CAP.sgs_cloud_species_constant_timescales(p.params) > 0
        # The cloud species take the blended flux; the other water species and
        # passive tracers diffuse down their own gradients and share one
        # batched solve.
        is_cloud = ((χ_name, _),) -> !isnothing(cloud_species_phase(χ_name))
        self_ρχs =
            (unrolled_map(get_ρχ, unrolled_filter(!is_cloud, present))..., passive_ρχs...)
        if !isempty(self_ρχs)
            ColumnSolvers.implicit_vertical_diffusion!(
                self_ρχs, Y.c.ρ, ᶠw_h, Δt_FT,
            )
        end
        if MatrixFields.has_field(Y.c, @name(ρq_lcl)) &&
           MatrixFields.has_field(Y.c, @name(ρq_icl))
            FT = typeof(Δt_FT)
            coeff_op = _BlendedCloudCoefficientsOp{
                Precipitation, typeof(thermo_params), typeof(cmp), FT,
            }(
                thermo_params,
                cmp,
                FT(c_d),
                FT(CAP.condensation_evaporation_timescale(p.params)),
                FT(CAP.sublimation_deposition_timescale(p.params)),
                use_const_τ,
            )
            _launch_blended_cloud_diffusion!(
                coeff_op, Δt_FT, Y, p, ᶜJ, ᶠlg, ᶠw_h, jf_qt, jf_sl,
            )
        end
    else
        # The water species and passive tracers diffuse down their own
        # gradients with the same weights and zero-flux boundaries in one
        # batched solve. The realized face fluxes of the liquid species add to
        # `jf_ql_tot` and those of the ice species to `jf_qi_tot`, the total
        # liquid and ice fluxes that the enthalpy solve reads.
        water_fluxes = unrolled_map(present) do (χ_name, _)
            if χ_name == @name(q_lcl) || χ_name == @name(q_rai)
                jf_ql_tot
            elseif χ_name == @name(q_icl) || χ_name == @name(q_sno)
                jf_qi_tot
            else
                nothing
            end
        end
        all_ρχs = (unrolled_map(get_ρχ, present)..., passive_ρχs...)
        face_flux = (water_fluxes..., unrolled_map(Returns(nothing), passive_ρχs)...)
        ColumnSolvers.implicit_vertical_diffusion!(
            all_ρχs,
            Y.c.ρ,
            ᶠw_h,
            Δt_FT;
            face_flux,
        )
    end
    return nothing
end

"""
    step_vertical_diffusion_and_surface!(Y, p, t, Δt)

Implicit column-local vertical diffusion of momentum, moisture, enthalpy,
suspended cloud species, and passive tracers, with surface boundary conditions.
Handles `VerticalDiffusion`, `DecayWithHeightDiffusion`, vertical
`SmagorinskyLilly`, `EDOnlyEDMFX`, and surface-only flux configurations when
no diffusion closure is active. Skips `PrognosticEDMFX`.
"""
function step_vertical_diffusion_and_surface!(Y, p, t, Δt)
    (; turbconv_model, vertical_diffusion, smagorinsky_lilly) = p.atmos
    turbconv_model isa PrognosticEDMFX && return nothing

    has_edonly =
        turbconv_model isa EDOnlyEDMFX && p.atmos.edmfx_model.sgs_diffusive_flux
    has_vdiff =
        vertical_diffusion isa Union{VerticalDiffusion, DecayWithHeightDiffusion}
    has_smag =
        smagorinsky_lilly isa SmagorinskyLilly &&
        is_smagorinsky_vertical(smagorinsky_lilly)
    has_diff = has_edonly || has_vdiff || has_smag
    has_sfc = !p.atmos.disable_surface_flux_tendency
    (has_diff || has_sfc) || return nothing

    FT = Spaces.undertype(axes(Y.c))
    ε_FT = eps(FT)
    Δt_FT = FT(Δt)
    Δt_FT <= zero(FT) && return nothing

    ᶠw_h = p.scratch.ᶠtemp_scalar
    ᶠw_u = p.scratch.ᶠtemp_scalar_2
    fill!(ᶠw_h, zero(FT))
    fill!(ᶠw_u, zero(FT))
    precipitation = false

    if has_edonly
        @. ᶠw_h += ᶠinterp(Y.c.ρ) * p.precomputed.ᶠK_h
        @. ᶠw_u += ᶠinterp(Y.c.ρ) * p.precomputed.ᶠK_u
    elseif has_vdiff
        ᶜK_h = p.scratch.ᶜtemp_scalar
        if vertical_diffusion isa DecayWithHeightDiffusion
            ᶜK_h .= ᶜcompute_eddy_diffusivity_coefficient(
                Y.c.ρ, vertical_diffusion,
            )
        else
            ᶜK_h .= ᶜcompute_eddy_diffusivity_coefficient(
                Y.c.uₕ, p.precomputed.ᶜp, vertical_diffusion,
            )
        end
        @. ᶠw_h += ᶠinterp(Y.c.ρ) / ᶠinterp(1 / max(ᶜK_h, ε_FT))
        if !disable_momentum_vertical_diffusion(vertical_diffusion)
            @. ᶠw_u += ᶠw_h
        end
    end

    if has_smag
        ᶜνₜ_v = p.precomputed.ᶜνₜ_v
        Pr_t = CAP.Prandtl_number_0(CAP.turbconv_params(p.params))
        @. ᶠw_u += ᶠinterp(Y.c.ρ) * ᶠinterp(ᶜνₜ_v)
        @. ᶠw_h += ᶠinterp(Y.c.ρ) * ᶠinterp(ᶜνₜ_v) / Pr_t
        precipitation = true
    end

    is_standalone = p.atmos.surface.flux_scheme !== nothing
    is_prescribed_sfc = _is_prescribed_surface_flux(p.atmos.surface.flux_scheme)
    sfc_conditions = p.precomputed.sfc_conditions

    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠlg = Fields.local_geometry_field(Y.f)

    # Momentum diffusion (level-parallel tridiagonal `single_field_solve!` +
    # Robin/Neumann BC). The vertical Smagorinsky-Lilly stress also diffuses
    # `w` on faces, and it acts on momentum also when the vertical diffusion
    # model diffuses scalars only.
    if !p.atmos.advection_test &&
       (has_smag || !disable_momentum_vertical_diffusion(vertical_diffusion))
        # The surface stress acts only where momentum vertical diffusion is on;
        # the Smagorinsky-Lilly stress alone has a zero-flux bottom boundary.
        has_sfc_mom =
            has_sfc && !disable_momentum_vertical_diffusion(vertical_diffusion)
        step_momentum_vertical_diffusion!(
            Y,
            p,
            ᶠw_u,
            Δt_FT,
            has_diff,
            has_sfc_mom;
            has_rho_k = false,
            refresh_kinetic = !has_smag,
        )
        if has_smag
            _step_vertical_velocity_smagorinsky_diffusion!(Y, p, Δt_FT)
        end
    end

    # Moisture and enthalpy sequential solve.
    thermo_params = CAP.thermodynamics_params(p.params)
    has_q_tot = MatrixFields.has_field(Y.c, @name(ρq_tot))
    has_nonequil =
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics &&
        MatrixFields.has_field(Y.c, @name(ρq_lcl))
    blend = has_diff && blended_cloud_species_flux(Y, p)

    jf_qt = p.scratch.ᶠtemp_UVW.components.data.:1
    uv_c = p.scratch.ᶜtemp_UVWxUVW
    if has_q_tot
        _diffuse_moisture_and_prepare_thermo!(
            Y,
            p,
            has_nonequil,
            precipitation,
            has_sfc,
            is_standalone,
            is_prescribed_sfc,
            thermo_params,
            Δt_FT,
            ᶜJ,
            ᶠlg,
            ᶠw_h,
            jf_qt,
            uv_c,
            sfc_conditions,
        )
    end

    jf_sl = p.scratch.ᶠtemp_UVWxUVW.components.data.:1
    jf_ql_tot = p.scratch.ᶠtemp_UVWxUVW.components.data.:2
    jf_qi_tot = p.scratch.ᶠtemp_UVWxUVW.components.data.:3
    if has_nonequil
        fill!(jf_ql_tot, zero(FT))
        fill!(jf_qi_tot, zero(FT))
    end
    # Without the blend, the water species and passive tracers diffuse before
    # the enthalpy solve so that the condensate fluxes enter jf_ql_tot/jf_qi_tot.
    if has_diff && has_q_tot && has_nonequil && !blend
        if precipitation
            _diffuse_water_species!(
                Y,
                p,
                Val(true),
                false,
                thermo_params,
                Δt_FT,
                ᶜJ,
                ᶠlg,
                ᶠw_h,
                jf_qt,
                jf_sl,
                jf_ql_tot,
                jf_qi_tot,
            )
        else
            _diffuse_water_species!(
                Y,
                p,
                Val(false),
                false,
                thermo_params,
                Δt_FT,
                ᶜJ,
                ᶠlg,
                ᶠw_h,
                jf_qt,
                jf_sl,
                jf_ql_tot,
                jf_qi_tot,
            )
        end
    end

    _step_enthalpy_vertical_diffusion!(
        Y,
        p,
        has_q_tot,
        has_nonequil,
        blend,
        has_sfc,
        thermo_params,
        Δt_FT,
        ᶜJ,
        ᶠlg,
        ᶠw_h,
        jf_qt,
        uv_c,
        jf_sl,
        jf_ql_tot,
        jf_qi_tot,
        sfc_conditions,
    )

    # The blended cloud-species flux uses the face fluxes `F_qt` and `F_sl` of
    # the moisture and enthalpy solves.
    if has_diff && has_q_tot && has_nonequil && blend
        if precipitation
            _diffuse_water_species!(
                Y,
                p,
                Val(true),
                true,
                thermo_params,
                Δt_FT,
                ᶜJ,
                ᶠlg,
                ᶠw_h,
                jf_qt,
                jf_sl,
                jf_ql_tot,
                jf_qi_tot,
            )
        else
            _diffuse_water_species!(
                Y,
                p,
                Val(false),
                true,
                thermo_params,
                Δt_FT,
                ᶜJ,
                ᶠlg,
                ᶠw_h,
                jf_qt,
                jf_sl,
                jf_ql_tot,
                jf_qi_tot,
            )
        end
    elseif has_diff && !(has_q_tot && has_nonequil)
        passive_names = passive_gs_tracer_names(Y)
        if !isempty(passive_names)
            ρχs = unrolled_map(
                ρχ_name -> MatrixFields.get_field(Y.c, ρχ_name),
                passive_names,
            )
            ColumnSolvers.implicit_vertical_diffusion!(ρχs, Y.c.ρ, ᶠw_h, Δt_FT)
        end
    end

    return nothing
end

# Upwind extensive draft mass flux `c * ρa¹_donor` on interior faces (`0` on
# boundary faces), matching the `ρa¹` solve in `edmf_updraft_dynamics.jl`.
struct _DraftMassFluxC2F <: Operators.FiniteDifferenceOperator end

Operators.return_space(::_DraftMassFluxC2F, ᶠuₕ³, ᶠlg, ᶠu₃1, ᶜρ1, ᶜJ, ᶜρa1) =
    Operators.check_faces(ᶠuₕ³, ᶠlg, ᶠu₃1) &&
    Operators.check_centers(ᶜρ1, ᶜJ, ᶜρa1) &&
    Fields.shared_space(ᶠlg)
Operators.return_eltype(::_DraftMassFluxC2F, ᶠuₕ³, ᶠlg, ᶠu₃1, ᶜρ1, ᶜJ, ᶜρa1) = eltype(ᶜJ)
Operators.stencil_interior_width(::_DraftMassFluxC2F, ᶠuₕ³, ᶠlg, ᶠu₃1, ᶜρ1, ᶜJ, ᶜρa1) =
    (
        (0, 0),
        (0, 0),
        (0, 0),
        (-Operators.half, Operators.half),
        (-Operators.half, Operators.half),
        (-Operators.half, Operators.half),
    )
Operators.reads_without_branching(::_DraftMassFluxC2F) = true
Operators.reads_neighbors(::_DraftMassFluxC2F, ᶠuₕ³, ᶠlg, ᶠu₃1, ᶜρ1, ᶜJ, ᶜρa1) =
    (Val(false), Val(false), Val(false), Val(true), Val(true), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_DraftMassFluxC2F, space, idx, ᶠuₕ³, ᶠlg, ᶠu₃1, ᶜρ1, ᶜJ, ᶜρa1,
) = Operators.stencil_interior(op, space, idx, ᶠuₕ³, ᶠlg, ᶠu₃1, ᶜρ1, ᶜJ, ᶜρa1)
Base.@propagate_inbounds function Operators.stencil_interior(
    ::_DraftMassFluxC2F, space, idx, ᶠuₕ³, ᶠlg, ᶠu₃1, ᶜρ1, ᶜJ, ᶜρa1,
)
    FT = eltype(ᶜJ)
    z = zero(FT)
    ε = eps(FT)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    i_lo = clamp(idx - Operators.half, c_lo, c_hi)
    i_hi = clamp(idx + Operators.half, c_lo, c_hi)
    u3_cont = _draft_face_u3_contravariant(
        Operators.column_value(ᶠuₕ³, space, idx),
        Operators.column_value(ᶠlg, space, idx),
        _c3_scalar(Operators.column_value(ᶠu₃1, space, idx)),
    )
    c_f = _draft_face_conductance(
        u3_cont,
        max(Operators.column_value(ᶜρ1, space, i_lo), ε),
        max(Operators.column_value(ᶜρ1, space, i_hi), ε),
        Operators.column_value(ᶜJ, space, i_lo),
        Operators.column_value(ᶜJ, space, i_hi),
    )
    ρa_don = ifelse(
        c_f >= z,
        Operators.column_value(ᶜρa1, space, i_lo),
        Operators.column_value(ᶜρa1, space, i_hi),
    )
    return ifelse(is_boundary, z, c_f * ρa_don)
end

# Single-updraft environment `u₃⁰` functor for zero-allocation broadcasts.
struct _EnvU3Single{TM}
    turbconv_model::TM
end
@inline (op::_EnvU3Single)(ρa1_f, u31_f, ρ_f, u3_f) =
    u₃⁰((ρa1_f,), (u31_f,), ρ_f, u3_f, op.turbconv_model)

# Pointwise EDMF TKE production from pressure drag work (when `HasNHDrag`) and
# detrainment of updraft kinetic energy.
struct _EDMFProductionOp{HasNHDrag, TurbParams, DetrModel, FT}
    turbconv_params::TurbParams
    detr_model::DetrModel
    α_d::FT
    c_R::FT
    R_max::FT
    scale_height::FT
    a_min::FT
    a_max::FT
    z_sfc_val::FT
end

@inline function (op::_EDMFProductionOp{HasNHDrag, TP, DM, FT})(
    ρa1_k,
    ρ1_k_raw,
    Δw_k,
    z_k,
    bit_k,
    div_mf_k,
    dbs_k,
    dnr_k,
) where {HasNHDrag, TP, DM, FT}
    z = zero(FT)
    ρa1_k > z || return z
    ε = eps(FT)
    ρ1_k = max(ρ1_k_raw, ε)
    a1_k = draft_area(ρa1_k, ρ1_k)
    a0_k = max(z, one(FT) - a1_k)
    prod_k = z
    if HasNHDrag
        drag_coeff = pressure_drag_coefficient(
            op.α_d,
            op.scale_height,
            a1_k,
            a0_k,
            op.a_min,
            op.a_max,
            z_k,
            op.z_sfc_val,
            op.c_R,
            op.R_max,
        )
        prod_k += ρa1_k * a0_k * drag_coeff * abs(Δw_k)^3
    end
    detr_k = compute_detrainment(
        op.turbconv_params,
        a1_k,
        ρa1_k,
        bit_k,
        div_mf_k,
        op.detr_model,
        dbs_k,
        dnr_k,
    )
    return prod_k + FT(0.5) * max(z, detr_k) * ρa1_k * (Δw_k * Δw_k)
end

# Pointwise functor computing the local-TKE-independent mixing-length
# invariants at each cell center for the implicit TKE dissipation solve.
struct _TKEInverseMixingLengthOp{TP, SFP, FT}
    turbconv_params::TP
    sf_params::SFP
    vkc::FT
    ustar::FT
    obukhov_length::FT
    z_sfc::FT
    sfc_tke::FT
    Δx_h::FT
end

@inline function (op::_TKEInverseMixingLengthOp{TP, SFP, FT})(
    z_k::FT,
    Δz_k::FT,
    N²_k::FT,
    srn_k::FT,
) where {TP, SFP, FT}
    Pr_k = turbulent_prandtl_number(op.turbconv_params, N²_k, srn_k)
    Δ_f_k = resolvability_filter_scale(op.Δx_h, Δz_k)
    return _mixing_length_invariants(
        op.turbconv_params,
        op.sf_params,
        op.vkc,
        op.ustar,
        z_k,
        op.z_sfc,
        Δ_f_k,
        op.sfc_tke,
        N²_k,
        op.obukhov_length,
        srn_k,
        Pr_k,
    )
end

# Pointwise TKE dissipation `ε(e) = c_d ρ e^(3/2) / max(l_mix(e), 1 m)` using
# the implicit mixing length `l_mix(e)`.
@inline function _tke_implicit_dissipation(
    turbconv_params,
    scale_blending_method,
    c_d::FT,
    ρ_k::FT,
    e_k::FT,
    inv_ml,
) where {FT}
    e_pos = max(e_k, zero(FT))
    l_k = _mixing_length_from_invariants(
        turbconv_params,
        scale_blending_method,
        inv_ml,
        e_pos,
    ).l_final
    return c_d * ρ_k * e_pos * sqrt(e_pos) / max(l_k, one(FT))
end

# Functor evaluating `ε(e)` at one cell center.
struct _TKEDissipationOp{TP, SBM, FT}
    turbconv_params::TP
    scale_blending_method::SBM
    c_d::FT
end

@inline (op::_TKEDissipationOp{TP, SBM, FT})(ρ_k::FT, e_k::FT, inv_ml) where {TP, SBM, FT} =
    _tke_implicit_dissipation(
        op.turbconv_params, op.scale_blending_method, op.c_d, ρ_k, e_k, inv_ml,
    )

# Functor evaluating the non-negative slope `∂ε/∂e` via forward difference from
# the already-evaluated `ε_k = ε(e_k)` (keeps the Newton Jacobian strictly SPD).
struct _TKEDissipationDerivativeOp{TP, SBM, FT}
    turbconv_params::TP
    scale_blending_method::SBM
    c_d::FT
end

@inline function (op::_TKEDissipationDerivativeOp{TP, SBM, FT})(
    ρ_k::FT,
    e_k::FT,
    ε_k::FT,
    inv_ml,
) where {TP, SBM, FT}
    z = zero(FT)
    e_pos = max(e_k, z)
    δ = sqrt(eps(FT))
    h = max(δ * e_pos, eps(FT))
    ε_hi = _tke_implicit_dissipation(
        op.turbconv_params, op.scale_blending_method, op.c_d, ρ_k, e_pos + h, inv_ml,
    )
    return max(z, (ε_hi - ε_k) / h)
end

# Face-to-center diagonal diffusion conductance `G_bot + G_top` and neighbor
# diffusion contribution `G_top e_{k+1} + G_bot e_{k-1}` for the local
# pre-bracket equation
# `(mass_base + Δt (G_top + G_bot)) e + Δt J ε(e) =`
# `rhs + Δt (G_top e_{k+1} + G_bot e_{k-1})`.
struct _TKENeighborDifferenceF2C <: Operators.FiniteDifferenceOperator end
Operators.return_space(::_TKENeighborDifferenceF2C, ᶠG, ᶜe) =
    Operators.check_faces(ᶠG) &&
    Operators.check_centers(ᶜe) &&
    Fields.shared_space(ᶜe)
Operators.return_eltype(::_TKENeighborDifferenceF2C, ᶠG, ᶜe) = SA.SVector{2, eltype(ᶜe)}
Operators.stencil_interior_width(::_TKENeighborDifferenceF2C, ᶠG, ᶜe) =
    ((-Operators.half, Operators.half), (-1, 1))
Operators.reads_without_branching(::_TKENeighborDifferenceF2C) = true
Operators.reads_neighbors(::_TKENeighborDifferenceF2C, ᶠG, ᶜe) = (Val(true), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_TKENeighborDifferenceF2C, space, idx, ᶠG, ᶜe,
) = Operators.stencil_interior(op, space, idx, ᶠG, ᶜe)
Base.@propagate_inbounds function Operators.stencil_interior(
    ::_TKENeighborDifferenceF2C, space, idx, ᶠG, ᶜe,
)
    FT = eltype(ᶜe)
    z = zero(FT)
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    not_bot = idx > c_lo
    not_top = idx < c_hi
    G_bot = ifelse(not_bot, Operators.column_value(ᶠG, space, idx - Operators.half), z)
    G_top = ifelse(not_top, Operators.column_value(ᶠG, space, idx + Operators.half), z)
    e_bot = Operators.column_value(ᶜe, space, clamp(idx - 1, c_lo, c_hi))
    e_top = Operators.column_value(ᶜe, space, clamp(idx + 1, c_lo, c_hi))
    return SA.SVector(G_bot + G_top, muladd(G_top, e_top, G_bot * e_bot))
end

# Two-sided pointwise pre-bracket for cells whose Patankar initial guess
# strongly overshoots or undershoots the local nonlinear balance
# `m_diag e + Δt J ε(e) = rhs_nbr` (with diagonal diffusion on the LHS so the
# root always lies in `[0, rhs_nbr / m_diag]`). Runs 6 register-local bisection
# steps only when `lhs > 1.5 rhs_nbr` or `1.5 lhs < rhs_nbr`, leaving already
# well-bracketed cells untouched.
struct _TKEPreBracketOp{TP, SBM, FT}
    turbconv_params::TP
    scale_blending_method::SBM
    c_d::FT
    Δt::FT
end

@inline function (op::_TKEPreBracketOp{TP, SBM, FT})(
    e_k::FT,
    ρ_k::FT,
    J_k::FT,
    mass_base_k::FT,
    rhs_k::FT,
    nbr_k::SA.SVector{2, FT},
    inv_ml,
) where {TP, SBM, FT}
    z = zero(FT)
    e_pos = max(e_k, z)
    m_diag = muladd(op.Δt, nbr_k[1], mass_base_k)
    rhs_nbr = muladd(op.Δt, nbr_k[2], rhs_k)
    # Early exits are warp-convergent on typical cells where the Patankar guess
    # is already inside the Newton basin; bisection runs only on strongly
    # mismatched cells. Propagate non-finite inputs rather than masking them as
    # zero TKE.
    (isnan(rhs_nbr) || isnan(m_diag)) && return FT(NaN)
    rhs_nbr <= z && return z
    ΔtJ = op.Δt * J_k
    lhs = muladd(
        ΔtJ,
        _tke_implicit_dissipation(
            op.turbconv_params, op.scale_blending_method, op.c_d, ρ_k, e_pos, inv_ml,
        ),
        m_diag * e_pos,
    )
    e_upper = rhs_nbr / max(m_diag, floatmin(FT))
    if lhs > FT(1.5) * rhs_nbr
        e_lo = z
        e_hi = min(e_pos, e_upper)
    elseif FT(1.5) * lhs < rhs_nbr
        e_lo = e_pos
        e_hi = max(e_pos, e_upper)
    else
        return e_pos
    end
    for _ in 1:6
        e_mid = FT(0.5) * (e_lo + e_hi)
        lhs_mid = muladd(
            ΔtJ,
            _tke_implicit_dissipation(
                op.turbconv_params, op.scale_blending_method, op.c_d, ρ_k, e_mid, inv_ml,
            ),
            m_diag * e_mid,
        )
        above = lhs_mid > rhs_nbr
        e_hi = ifelse(above, e_mid, e_hi)
        e_lo = ifelse(above, e_lo, e_mid)
    end
    return FT(0.5) * (e_lo + e_hi)
end

"""
    _TKEColumnKernel{HasEDMF, HasDiff, HasNHDrag, TurbModel, TurbParams, DetrModel, FT}

Level-parallel column kernel for the production assembly and Patankar-linearized
backward-Euler solve of the prognostic TKE equation: shear production from the
current velocity, buoyancy production/destruction, EDMF drag (when `HasNHDrag`)
and detrainment production (when `HasEDMF`), surface flux, vertical diffusion
with `ρ ᶠK_u` (when `HasDiff`), and Patankar-linearized dissipation using the
cached `ᶜl_mix`. When `HasDiff` is `false`, writes `ᶜρtke` directly; when
`HasDiff` is `true`, writes `(ᶜtke_init, ᶜmass_base, ᶜrhs, ᶠG)` into scratch
fields for `_TKENewtonDissipationKernel` to refine with implicit `l_mix(e^{n+1})`.
"""
struct _TKEColumnKernel{
    HasEDMF,
    HasDiff,
    HasNHDrag,
    TurbModel,
    TurbParams,
    DetrModel,
    FT,
}
    turbconv_model::TurbModel
    turbconv_params::TurbParams
    detr_model::DetrModel
    c_d::FT
    α_d::FT
    c_R::FT
    R_max::FT
    scale_height::FT
    a_min::FT
    a_max::FT
    entr_detr_buoy_inv_tau_max::FT
    Δt::FT
end

@inline function (op::_TKEColumnKernel{
    HasEDMF, HasDiff, HasNHDrag, TM, TP, DM, FT,
})(
    ᶜρ,
    ᶜρtke,
    ᶜuₕ,
    ᶠu₃,
    ᶜlg,
    ᶠlg,
    ᶠlg_1,
    z_sfc,
    ᶠK_u,
    ᶠK_h,
    ᶠbuoygrad,
    ᶜl_mix,
    ρtke_flux,
    out_args,
    edmf_args,
) where {HasEDMF, HasDiff, HasNHDrag, TM, TP, DM, FT}
    Δt = op.Δt
    z = zero(FT)
    ε = eps(FT)
    # TKE denominator floor [m² s⁻²] for stabilizing buoyancy sink Patankar term.
    ε_tke = FT(1e-6)
    ᶜJ = ᶜlg.J

    sfc_tke_rhs = if HasDiff
        sfc_factor = surface_c3_flux_factor(@inbounds Fields.field_values(ᶠlg_1)[])
        Δt * sfc_factor * max(z, _c3_scalar(@inbounds Fields.field_values(ρtke_flux)[]))
    else
        z
    end

    # Shear production from updated velocity, so it stays bounded by dissipated
    # mean kinetic energy.
    ᶜu_cur = @. Geometry.UVWVector(ᶜuₕ) + Geometry.UVWVector(ᶜinterp(ᶠu₃))
    ᶠstrain_rate = compute_strain_rate_face_vertical(ᶜu_cur)
    ᶠshear = @. 2 * ᶠK_u * vertical_shear_norm_sqr(ᶠstrain_rate)
    ᶜshear_prod = @. ᶜinterp(ᶠshear)

    # An unstable buoyancy gradient (`bg < 0`) produces TKE on the right-hand
    # side; a stable one (`bg > 0`) destroys it through a Patankar sink on the
    # diagonal.
    ᶠP_buoy = @. ᶠK_h * max(z, -(ᶠbuoygrad))
    ᶠD_buoy = @. ᶠK_h * max(z, ᶠbuoygrad)
    ᶜP_buoy = @. ᶜρ * ᶜinterp(ᶠP_buoy)
    ᶜD_buoy = @. ᶜρ * ᶜinterp(ᶠD_buoy)
    ᶜprod = @. ᶜρ * max(z, ᶜshear_prod) + ᶜP_buoy

    ᶠset_zero = _zero_boundary_op(z)
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶜz = ᶜlg.coordinates.z
    z_sfc_val = @inbounds Fields.field_values(z_sfc)[]
    if HasEDMF
        (ᶜρa1, ᶠu₃1, ᶜρ1, ᶜρ_diff1, ᶠgradᵥ_ᶜΦ, ᶜdbs1, ᶜdnr1) = edmf_args
        env_u3 = _EnvU3Single(op.turbconv_model)
        ᶠu₃0 = @. env_u3(ᶠinterp(ᶜρa1), ᶠu₃1, ᶠinterp(ᶜρ), ᶠu₃)
        ᶜΔw = @. get_physical_w(ᶜinterp(C123(ᶠu₃1 - ᶠu₃0)), ᶜlg)

        ᶠw1 = @. get_physical_w(ᶠu₃1, ᶠlg)
        ᶠvb = @. vertical_buoyancy_acceleration(ᶠinterp(ᶜρ_diff1), ᶠgradᵥ_ᶜΦ, ᶠlg)
        inv_tau_max = op.entr_detr_buoy_inv_tau_max
        ᶠbit = @. ᶠset_zero(detr_buoy_inv_time_scale(ᶠw1, ᶠvb, inv_tau_max))
        ᶜbit = @. ᶜinterp(ᶠbit)

        ᶠuₕ³ = Base.materialize(compute_ᶠuₕ³(ᶜuₕ, ᶜρ, ᶜJ))
        mf_op = _DraftMassFluxC2F()
        ᶠmf1 = @. mf_op(ᶠuₕ³, ᶠlg, ᶠu₃1, ᶜρ1, ᶜJ, ᶜρa1)
        ᶜdiv_mf = @. ᶜdiff(ᶠmf1) / ᶜJ

        prod_op = _EDMFProductionOp{
            HasNHDrag,
            typeof(op.turbconv_params),
            typeof(op.detr_model),
            FT,
        }(
            op.turbconv_params,
            op.detr_model,
            op.α_d,
            op.c_R,
            op.R_max,
            op.scale_height,
            op.a_min,
            op.a_max,
            z_sfc_val,
        )
        @. ᶜprod += prod_op(ᶜρa1, ᶜρ1, ᶜΔw, ᶜz, ᶜbit, ᶜdiv_mf, ᶜdbs1, ᶜdnr1)
    end

    ᶠG = if HasDiff
        @. ᶠset_zero(vertical_face_conductance(ᶠlg, ᶠinterp(ᶜρ) * ᶠK_u))
    else
        @. zero(ᶠlg.J)
    end
    ᶜρtke_pos = @. max(z, ᶜρtke)
    ᶜtke = @. ᶜρtke_pos / max(ᶜρ, ε)
    # 1 m lower bound [m] on mixing length avoids singular surface dissipation.
    l_min = one(FT)
    c_d = op.c_d
    ᶜsink_buoy = @. ᶜD_buoy / max(ᶜtke, ε_tke)
    ᶜmass_base = @. ᶜJ * muladd(Δt, ᶜsink_buoy, ᶜρ)
    ᶜmass_eff = if HasDiff
        @. ᶜmass_base + Δt * ᶜJ * c_d * ᶜρ * sqrt(ᶜtke) / max(ᶜl_mix, l_min)
    else
        ᶜmass_base
    end

    # Backward-Euler TKE row with Patankar-linearized sink as the initial solve.
    mat_op = _SymmetricDiffusionMatrixF2C(Δt)
    ᶜA = @. mat_op(ᶠG, ᶜmass_eff)
    add_l1 = _AddLevel1(sfc_tke_rhs)
    ᶜrhs = @. add_l1(ᶜJ * muladd(Δt, ᶜprod, ᶜρtke_pos))

    ᶜtke_new = Operators.register_similar(ᶜrhs, FT)
    MatrixFields.single_field_solve!(ᶜtke_new, ᶜA, ᶜrhs)
    if HasDiff
        (ᶜtke_out, ᶜmass_base_out, ᶜrhs_out, ᶠG_out) = out_args
        @. ᶜtke_out = max(z, ᶜtke_new)
        @. ᶜmass_base_out = ᶜmass_base
        @. ᶜrhs_out = ᶜrhs
        @. ᶠG_out = ᶠG
    else
        @. ᶜρtke = ᶜρ * max(z, ᶜtke_new)
    end
end

"""
    _TKENewtonDissipationKernel{TurbParams, SFParams, SBM, FT}

Level-parallel column kernel solving the coupled nonlinear backward-Euler TKE
equation with implicit mixing-length dissipation
`ε(e) = c_d ρ e^(3/2) / max(l_mix(e), 1 m)` starting from the Patankar initial
guess produced by `_TKEColumnKernel`. Runs a two-sided pointwise pre-bracket
(with diagonal diffusion on the LHS) for strongly mismatched cells, followed by
up to 6 damped Newton iterations (`single_field_solve!` with up to 8 step
halvings on the flux-form residual L2 norm, exiting early once the relative L2
residual falls below `100 eps(FT)`), and writes `ᶜρtke = ᶜρ * max(0, e^{n+1})`.
"""
struct _TKENewtonDissipationKernel{TP, SFP, SBM, FT}
    turbconv_params::TP
    sf_params::SFP
    scale_blending_method::SBM
    vkc::FT
    Δx_h::FT
    c_d::FT
    Δt::FT
end

@inline function (op::_TKENewtonDissipationKernel{TP, SFP, SBM, FT})(
    ᶜρ,
    ᶜρtke,
    ᶜlg,
    ᶠlg,
    z_sfc,
    ᶜbuoygrad,
    ᶜstrain_rate_norm,
    ustar_f,
    obukhov_f,
    ᶜρ_1,
    ᶜρtke_1,
    ᶜtke_in,
    ᶜmass_base,
    ᶜrhs,
    ᶠG,
    ᶜres,
    ᶜres_cand,
) where {TP, SFP, SBM, FT}
    Δt = op.Δt
    z = zero(FT)
    ε = eps(FT)
    c_d = op.c_d
    ᶜJ = ᶜlg.J
    ᶜz = ᶜlg.coordinates.z
    ᶜdiff = Operators.FaceDifferenceF2C()
    ᶠdiff = Operators.CenterDifferenceC2F()

    z_sfc_val = @inbounds Fields.field_values(z_sfc)[]
    ustar_val = @inbounds Fields.field_values(ustar_f)[]
    obukhov_val = @inbounds Fields.field_values(obukhov_f)[]
    ρ_1_val = max(@inbounds(Fields.field_values(ᶜρ_1)[]), ε)
    sfc_tke_val = max(z, @inbounds(Fields.field_values(ᶜρtke_1)[]) / ρ_1_val)
    ᶜΔz = @. ᶜdiff(ᶠlg.coordinates.z)
    inv_op = _TKEInverseMixingLengthOp{TP, SFP, FT}(
        op.turbconv_params,
        op.sf_params,
        op.vkc,
        ustar_val,
        obukhov_val,
        z_sfc_val,
        sfc_tke_val,
        op.Δx_h,
    )
    ᶜinv_ml = @. inv_op(ᶜz, ᶜΔz, ᶜbuoygrad, ᶜstrain_rate_norm)
    diss_op = _TKEDissipationOp{TP, SBM, FT}(
        op.turbconv_params, op.scale_blending_method, c_d,
    )
    dε_op = _TKEDissipationDerivativeOp{TP, SBM, FT}(
        op.turbconv_params, op.scale_blending_method, c_d,
    )
    pre_op = _TKEPreBracketOp{TP, SBM, FT}(
        op.turbconv_params, op.scale_blending_method, c_d, Δt,
    )
    mat_op = _SymmetricDiffusionMatrixF2C(Δt)

    nbr_op = _TKENeighborDifferenceF2C()
    ᶜnbr = @. nbr_op(ᶠG, ᶜtke_in)
    ᶜtke_new = @. pre_op(ᶜtke_in, ᶜρ, ᶜJ, ᶜmass_base, ᶜrhs, ᶜnbr, ᶜinv_ml)

    ᶜε = Operators.register_similar(ᶜrhs, FT)
    ᶜcorr = Operators.register_similar(ᶜrhs, FT)
    ᶜe_cand = Operators.register_similar(ᶜrhs, FT)
    ᶜε_cand = Operators.register_similar(ᶜrhs, FT)
    s_r2 = Operators.register_similar(z_sfc, FT)

    @. ᶜε = diss_op(ᶜρ, ᶜtke_new, ᶜinv_ml)
    ᶠJF = @. -(ᶠG) * ᶠdiff(ᶜtke_new)
    @. ᶜres = ᶜrhs - ᶜmass_base * ᶜtke_new - Δt * ᶜJ * ᶜε - Δt * ᶜdiff(ᶠJF)
    Operators.column_reduce!(+, s_r2, (@. lazy(ᶜrhs * ᶜrhs)))
    r2_rhs = @inbounds Fields.field_values(s_r2)[]
    tol_rel = FT(100) * eps(FT)
    r2_tol = (tol_rel * tol_rel) * r2_rhs
    Operators.column_reduce!(+, s_r2, (@. lazy(ᶜres * ᶜres)))
    r2_cur = @inbounds Fields.field_values(s_r2)[]

    for _ in 1:6
        r2_cur > r2_tol || break
        ᶜdε = @. dε_op(ᶜρ, ᶜtke_new, ᶜε, ᶜinv_ml)
        ᶜmass_jac = @. ᶜmass_base + Δt * ᶜJ * ᶜdε
        ᶜA_J = @. mat_op(ᶠG, ᶜmass_jac)
        MatrixFields.single_field_solve!(ᶜcorr, ᶜA_J, ᶜres)
        α = one(FT)
        accepted = false
        for _ in 1:8
            @. ᶜe_cand = max(z, muladd(α, ᶜcorr, ᶜtke_new))
            @. ᶜε_cand = diss_op(ᶜρ, ᶜe_cand, ᶜinv_ml)
            ᶠJF_c = @. -(ᶠG) * ᶠdiff(ᶜe_cand)
            @. ᶜres_cand =
                ᶜrhs - ᶜmass_base * ᶜe_cand - Δt * ᶜJ * ᶜε_cand - Δt * ᶜdiff(ᶠJF_c)
            Operators.column_reduce!(+, s_r2, (@. lazy(ᶜres_cand * ᶜres_cand)))
            r2_cand = @inbounds Fields.field_values(s_r2)[]
            if r2_cand <= r2_cur
                @. ᶜtke_new = ᶜe_cand
                @. ᶜε = ᶜε_cand
                @. ᶜres = ᶜres_cand
                r2_cur = r2_cand
                accepted = true
                break
            end
            α *= FT(0.5)
        end
        accepted || break
    end
    @. ᶜρtke = ᶜρ * max(z, ᶜtke_new)
end

@noinline function _launch_prognostic_tke!(
    ::Val{HasEDMF},
    ::Val{HasDiff},
    ::Val{HasNHDrag},
    Y,
    p,
    turbconv_model,
    turbconv_params,
    detr_model,
    scale_blending_method,
    Δt_FT::FT,
) where {HasEDMF, HasDiff, HasNHDrag, FT}
    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶠlg = Fields.local_geometry_field(Y.f)
    ᶠlg_1 = Fields.level(ᶠlg, Fields.half)
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    space_mask = Spaces.get_mask(axes(Y.c))

    op = _TKEColumnKernel{
        HasEDMF,
        HasDiff,
        HasNHDrag,
        typeof(turbconv_model),
        typeof(turbconv_params),
        typeof(detr_model),
        FT,
    }(
        turbconv_model,
        turbconv_params,
        detr_model,
        FT(tke_dissipation_coefficient(turbconv_params)),
        FT(CAP.pressure_normalmode_drag_coeff(turbconv_params)),
        FT(CAP.pressure_drag_plume_radius_slope(turbconv_params)),
        FT(CAP.pressure_drag_plume_radius_max(turbconv_params)),
        FT(CAP.R_d(p.params) * CAP.T_surf_ref(p.params) / CAP.grav(p.params)),
        FT(CAP.min_area(turbconv_params)),
        FT(CAP.max_area(turbconv_params)),
        FT(CAP.entr_detr_buoy_inv_tau_max(turbconv_params)),
        Δt_FT,
    )

    out_args = if HasDiff
        (
            p.scratch.ᶜtemp_scalar_3,
            p.scratch.ᶜtemp_scalar_4,
            p.scratch.ᶜtemp_scalar_5,
            p.scratch.ᶠtemp_scalar,
        )
    else
        ()
    end

    edmf_args = if HasEDMF
        (
            Y.c.sgsʲs.:(1).ρa,
            Y.f.sgsʲs.:(1).u₃,
            p.precomputed.ᶜρʲs.:(1),
            p.precomputed.ᶜρ_diffʲs.:(1),
            p.core.ᶠgradᵥ_ᶜΦ,
            p.precomputed.ᶜdetr_buoy_scaleʲs.:(1),
            p.precomputed.ᶜdetr_nonbuoy_rateʲs.:(1),
        )
    else
        ()
    end

    DataLayouts.foreach_column(
        op,
        Y.c.ρ,
        Y.c.ρtke,
        Y.c.uₕ,
        Y.f.u₃,
        ᶜlg,
        ᶠlg,
        ᶠlg_1,
        z_sfc,
        p.precomputed.ᶠK_u,
        p.precomputed.ᶠK_h,
        p.precomputed.ᶠbuoygrad,
        p.precomputed.ᶜl_mix,
        p.precomputed.ρtke_flux,
        out_args,
        edmf_args;
        mask = space_mask,
    )

    if HasDiff
        sf_params = CAP.surface_fluxes_params(p.params)
        vkc = FT(CAP.von_karman_const(p.params))
        Δx_h = FT(horizontal_filter_scale(axes(Y.c)))
        newton_op = _TKENewtonDissipationKernel{
            typeof(turbconv_params),
            typeof(sf_params),
            typeof(scale_blending_method),
            FT,
        }(
            turbconv_params,
            sf_params,
            scale_blending_method,
            vkc,
            Δx_h,
            FT(tke_dissipation_coefficient(turbconv_params)),
            Δt_FT,
        )
        DataLayouts.foreach_column(
            newton_op,
            Y.c.ρ,
            Y.c.ρtke,
            ᶜlg,
            ᶠlg,
            z_sfc,
            p.precomputed.ᶜbuoygrad,
            p.precomputed.ᶜstrain_rate_norm,
            p.precomputed.sfc_conditions.ustar,
            p.precomputed.sfc_conditions.obukhov_length,
            Fields.level(Y.c.ρ, 1),
            Fields.level(Y.c.ρtke, 1),
            p.scratch.ᶜtemp_scalar_3,
            p.scratch.ᶜtemp_scalar_4,
            p.scratch.ᶜtemp_scalar_5,
            p.scratch.ᶠtemp_scalar,
            p.scratch.ᶜtemp_scalar,
            p.scratch.ᶜtemp_scalar_2;
            mask = space_mask,
        )
    end
    return nothing
end

"""
    step_prognostic_tke!(Y, p, Δt; refresh_diffusivities = true)

Implicit tridiagonal diffusion of `ρtke` (`K_u`) with Patankar-linearized
buoyancy destruction and implicit mixing-length dissipation
`c_d ρ e^{3/2} / max(l_mix(e^{n+1}), 1 m)` over the realized `Δt`. Starting from
the Patankar initial guess and a two-sided pointwise pre-bracket (with diagonal
diffusion on the LHS), runs up to 6 damped Newton iterations with up to 8 step
halvings on the flux-form residual L2 norm (exiting early once the relative L2
residual falls below `100 eps(FT)`; any residual not eliminated within the cap
keeps the monotone residual-decreasing iterate). The right-hand side has the
shear production, the buoyancy production in unstable stratification, the
surface flux, and, with EDMF, the updraft drag and detrainment production.
When `!use_prognostic_tke(p.atmos.turbconv_model)` (prescribed fixed TKE),
leaves `Y.c.ρtke` unchanged. When `refresh_diffusivities` is `true`, refreshes
`ᶠK_h` and `ᶠK_u` via `set_face_diffusivities!`.
"""
function step_prognostic_tke!(Y, p, Δt; refresh_diffusivities::Bool = true)
    MatrixFields.has_field(Y, @name(c.ρtke)) || return nothing
    turbconv_model = p.atmos.turbconv_model
    if !use_prognostic_tke(turbconv_model)
        refresh_diffusivities && set_face_diffusivities!(Y, p)
        return nothing
    end

    FT = Spaces.undertype(axes(Y.c))
    Δt_FT = FT(Δt)
    Δt_FT <= zero(FT) && return nothing
    turbconv_params = CAP.turbconv_params(p.params)

    n_drafts =
        turbconv_model isa PrognosticEDMFX ?
        n_mass_flux_subdomains(turbconv_model) : 0
    has_edmf = n_drafts > 0
    !has_edmf || n_drafts == 1 || error("step_prognostic_tke! supports a single updraft")

    has_nh_drag = has_edmf && p.atmos.edmfx_model.nh_pressure
    has_diff = p.atmos.edmfx_model.sgs_diffusive_flux
    detr_model = has_edmf ? p.atmos.edmfx_model.detr_model : nothing
    scale_blending_method = p.atmos.edmfx_model.scale_blending_method

    if has_edmf
        if has_diff
            has_nh_drag ?
            _launch_prognostic_tke!(
                Val(true), Val(true), Val(true), Y, p, turbconv_model,
                turbconv_params, detr_model, scale_blending_method, Δt_FT,
            ) :
            _launch_prognostic_tke!(
                Val(true), Val(true), Val(false), Y, p, turbconv_model,
                turbconv_params, detr_model, scale_blending_method, Δt_FT,
            )
        else
            has_nh_drag ?
            _launch_prognostic_tke!(
                Val(true), Val(false), Val(true), Y, p, turbconv_model,
                turbconv_params, detr_model, scale_blending_method, Δt_FT,
            ) :
            _launch_prognostic_tke!(
                Val(true), Val(false), Val(false), Y, p, turbconv_model,
                turbconv_params, detr_model, scale_blending_method, Δt_FT,
            )
        end
    else
        if has_diff
            _launch_prognostic_tke!(
                Val(false), Val(true), Val(false), Y, p, turbconv_model,
                turbconv_params, detr_model, scale_blending_method, Δt_FT,
            )
        else
            _launch_prognostic_tke!(
                Val(false), Val(false), Val(false), Y, p, turbconv_model,
                turbconv_params, detr_model, scale_blending_method, Δt_FT,
            )
        end
    end

    # Refresh face diffusivities ᶠK_h, ᶠK_u from updated tke^{n+1}.
    refresh_diffusivities && set_face_diffusivities!(Y, p)

    return nothing
end

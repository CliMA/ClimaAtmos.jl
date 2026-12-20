# Contravariant draft velocity `u³¹ = uₕ³ + g³³ u₃¹` at face `f`, built from
# the same `uₕ³` as the grid-mean `u³`, so that `u³¹ - u³ = g³³ (u₃¹ - u₃)`
# holds over sloped terrain.
@inline _draft_face_u3_contravariant(ᶠuh3_f, ᶠlg_f, u3_f) =
    ᶠuh3_f.u³ + parent(ᶠlg_f.gⁱʲ)[end] * u3_f

# Extensive face conductance `c = ⟨J ρ¹⟩_f u³¹ / ρ¹_donor` of the draft mass
# flux `c ρa¹_donor` through face `f`, with the `J`-weighted face density
# `⟨J ρ¹⟩_f = (J ρ¹)_{f-1/2} / 2 + (J ρ¹)_{f+1/2} / 2`.
@inline function _draft_face_conductance(
    u3_cont_f,
    ρ1_lo,
    ρ1_hi,
    J_lo,
    J_hi,
)
    FT = typeof(u3_cont_f)
    Jρ1_f = (J_lo * ρ1_lo + J_hi * ρ1_hi) / 2
    ρ1_don = ifelse(u3_cont_f >= zero(FT), ρ1_lo, ρ1_hi)
    return Jρ1_f * u3_cont_f / ρ1_don
end

# Two-stream extensive face fluxes `(F1_full, F1_gm, F0_gm, V1)` at face `f`:
#   - `F1_full = c1_f * ρa1_don`: exact draft mass flux of the `ρa¹` solve,
#     shared by draft scalar advection.
#   - `V1 = ᶠJ_f * u3_cont_1`: contravariant draft volume flux (empty-cell
#     velocity-form fallback).
#   - When `advance_gm_flux` is `true`, the grid-mean two-stream solve carries
#     the full resolved mass flux `JF_gm` together with the draft mass flux:
#     `F1_gm = F1_full` and `F0_gm = JF_gm - F1_full`.
#   - When `advance_gm_flux` is `false` (the resolved transport of the
#     grid-mean scalars already ran in `step_vertical_scalar_transport!`), the
#     grid-mean solve carries only the relative
#     mass flux `F1_gm = F1_full - JF_gm * a1_gm_don` and `F0_gm = -F1_gm`.
@inline function _draft_two_stream_face_fluxes(
    c1_f,
    u3_cont_1,
    JF_gm,
    ρa1_lo,
    ρa1_hi,
    ρ_lo,
    ρ_hi,
    ᶠJ_f,
    has_sgs_mass_flux::Bool,
    advance_gm_flux::Bool,
)
    FT = typeof(c1_f)
    ε_num = ϵ_numerics(FT)
    F1_full = c1_f * ifelse(c1_f >= zero(FT), ρa1_lo, ρa1_hi)
    V1 = ᶠJ_f * u3_cont_1
    if !has_sgs_mass_flux
        return (F1_full, zero(FT), zero(FT), V1)
    elseif advance_gm_flux
        return (F1_full, F1_full, JF_gm - F1_full, V1)
    else
        gm_up = JF_gm >= zero(FT)
        a1_gm_don =
            ifelse(gm_up, ρa1_lo, ρa1_hi) / max(ifelse(gm_up, ρ_lo, ρ_hi), ε_num)
        F_rel = F1_full - JF_gm * a1_gm_don
        return (F1_full, F_rel, -F_rel, V1)
    end
end

# ----------------------------------------------------------------------------
# Level-parallel operators for the EDMF updraft Picard sweep
# ----------------------------------------------------------------------------

# Maximum physical updraft vertical speed [m/s] enforced in the upward
# `u₃¹` scan steps.
@inline _edmf_max_updraft_vertical_velocity(::Type{FT}) where {FT} = FT(50)

# Non-negative root of `a x² + b x + c = 0` (`a ≥ 0`, `c ≤ 0`), using the
# cancellation-free Citardauq form when `b ≥ 0`.
@inline function _pos_quad_root(a, b, c)
    FT = typeof(a)
    z = zero(FT)
    tiny = floatmin(FT)
    c_neg = min(z, c)
    disc = sqrt(max(z, b * b - 4 * a * c_neg))
    return if b >= z
        max(z, -2 * c_neg / max(b + disc, tiny))
    else
        max(z, (-b + disc) / max(2 * a, tiny))
    end
end

# Cap `u₃¹` at the coordinate-invariant vertical speed limit and pack `(u₃¹, Kᵥ)`.
@inline function _cap_updraft_u3_state(u3_f, g33_f)
    FT = typeof(u3_f)
    u3_max = _edmf_max_updraft_vertical_velocity(FT) / sqrt(max(g33_f, floatmin(FT)))
    u3 = min(u3_max, u3_f)
    return SA.SVector(u3, g33_f * u3 * u3 / 2)
end

# Non-associative upward scan step for `Operators.column_accumulate!` solving
# the implicit updraft velocity quadratic `a u² + b u + c_base - Kᵥ_prev = 0`
# (`u₃¹ ≥ 0`). `prev = (u₃¹, Kᵥ)` holds the face below's vertical velocity and
# vertical kinetic energy `Kᵥ = g³³ (u₃¹)² / 2` (which the explicit stage
# removes from its kinetic-energy gradient). Boundary faces have sentinel
# `g33 < 0` and reset `(u₃¹, Kᵥ) = (0, 0)`.
@inline function _updraft_u3_quadratic_step(
    prev::SA.SVector{2, FT},
    coeffs::SA.SVector{4, FT},
) where {FT}
    z = zero(FT)
    a_f, b_f, c_base_f, g33_f = coeffs[1], coeffs[2], coeffs[3], coeffs[4]
    g33_f < z && return SA.SVector(z, z)
    return _cap_updraft_u3_state(_pos_quad_root(a_f, b_f, c_base_f - prev[2]), g33_f)
end

# Pointwise center closure terms `SA.SVector(evs_drag, b_cell)` for the
# level-parallel `u₃¹` quadratic coefficients, where `evs_drag = evs / a⁰² +
# drag_coeff / a⁰` [1/m] is the combined entrainment-plus-drag
# velocity-proportional inverse length and `b_cell = (enr + te) / a⁰` [1/s] is
# the non-velocity plus turbulent entrainment rate over `a⁰`.
struct _EDMFU3CellOp{TurbParams, FT}
    turbconv_params::TurbParams
    a_max::FT
    a_min::FT
    α_d::FT
    c_R::FT
    R_max::FT
    scale_height::FT
    z_sfc::FT
    has_nh_drag::Bool
end

@inline function (op::_EDMFU3CellOp{<:Any, FT})(
    ρ_k::FT,
    ρ1_k::FT,
    ρa1_k::FT,
    ρtke_k::FT,
    z_k::FT,
    evs_k::FT,
    enr_k::FT,
) where {FT}
    z = zero(FT)
    ε = eps(FT)
    ρ1_safe = max(ρ1_k, ε)
    a1_cur = draft_area(ρa1_k, ρ1_safe)
    a0 = clamp(one(FT) - a1_cur, one(FT) - op.a_max, one(FT))
    a0_inv = inv(a0)
    tke_k = max(z, ρtke_k / max(ρ_k, ε))
    R_k = plume_radius(
        op.scale_height, a1_cur, op.a_min, op.a_max, z_k, op.z_sfc, op.c_R, op.R_max,
    )
    dc_k = if op.has_nh_drag
        pressure_drag_coefficient(
            op.α_d,
            op.scale_height,
            a1_cur,
            a0,
            op.a_min,
            op.a_max,
            z_k,
            op.z_sfc,
            op.c_R,
            op.R_max,
        )
    else
        z
    end
    te_k = turbulent_entrainment(
        op.turbconv_params, a1_cur, z_k, op.z_sfc, tke_k, R_k,
    )
    evs_drag_k = evs_k * a0_inv * a0_inv + dc_k * a0_inv
    b_k = (enr_k + te_k) * a0_inv
    return SA.SVector(evs_drag_k, b_k)
end

# Face quadratic coefficients `SA.SVector(a_f, b_f, c_base_f, g33_f)` for the
# backward-Euler upward `u₃¹` scan `a_f (u₃¹)² + b_f u₃¹ + c_base_f - Kᵥ_{f-1} = 0`
# at interior face `f`:
#   - `a_f = ½ (evs_drag_{lo} + evs_drag_{hi}) / Δz_f + ½ g³³_f` combines
#     velocity-scaled entrainment, nonhydrostatic pressure drag, and the upper
#     face of the vertical kinetic-energy gradient;
#   - `b_f = 1 / Δt + ½ (b_{lo} + b_{hi}) + β_rayleigh` combines temporal
#     inertia, non-velocity and turbulent entrainment, and optional Rayleigh
#     damping;
#   - `c_base_f = -u₃_in / Δt + (1 - α_b) ρ_diff_f ∂Φ/∂z_f` combines step-entry
#     inertia (from `ᶠu31` at entry) and buoyancy forcing (from the current
#     Picard iterate `ᶜρ_diff1`, as in `ᶜcell`), before `_updraft_u3_quadratic_step`
#     subtracts `Kᵥ_{f-1}`.
# Boundary faces return `(0, 1, 0, -1)` so `_updraft_u3_quadratic_step` sets `(u₃¹, Kᵥ) = (0, 0)`.
struct _EDMFUpdraftU3QuadraticCoeffsC2F{Sponge, FT} <: Operators.FiniteDifferenceOperator
    rayleigh_sponge::Sponge
    α_b::FT
    inv_Δt::FT
    z_max::FT
end
Operators.return_space(
    ::_EDMFUpdraftU3QuadraticCoeffsC2F, ᶜcell, ᶜρ_diff1, ᶠu31, ᶠdz, ᶠlg, ᶠgradΦ,
) =
    Operators.check_centers(ᶜcell, ᶜρ_diff1) &&
    Operators.check_faces(ᶠu31, ᶠdz, ᶠlg, ᶠgradΦ) &&
    Fields.shared_space(ᶠdz)
Operators.return_eltype(
    ::_EDMFUpdraftU3QuadraticCoeffsC2F{<:Any, FT}, ᶜcell, ᶜρ_diff1, ᶠu31, ᶠdz, ᶠlg, ᶠgradΦ,
) where {FT} = SA.SVector{4, FT}
Operators.stencil_interior_width(
    ::_EDMFUpdraftU3QuadraticCoeffsC2F, ᶜcell, ᶜρ_diff1, ᶠu31, ᶠdz, ᶠlg, ᶠgradΦ,
) = (
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
    (0, 0), (0, 0), (0, 0), (0, 0),
)
Operators.reads_without_branching(::_EDMFUpdraftU3QuadraticCoeffsC2F) = true
Operators.reads_neighbors(
    ::_EDMFUpdraftU3QuadraticCoeffsC2F, ᶜcell, ᶜρ_diff1, ᶠu31, ᶠdz, ᶠlg, ᶠgradΦ,
) = (Val(true), Val(true), Val(false), Val(false), Val(false), Val(false))
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFUpdraftU3QuadraticCoeffsC2F, space, idx, ᶜcell, ᶜρ_diff1, ᶠu31, ᶠdz, ᶠlg,
    ᶠgradΦ,
) = Operators.stencil_interior(op, space, idx, ᶜcell, ᶜρ_diff1, ᶠu31, ᶠdz, ᶠlg, ᶠgradΦ)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFUpdraftU3QuadraticCoeffsC2F{<:Any, FT},
    space,
    idx,
    ᶜcell,
    ᶜρ_diff1,
    ᶠu31,
    ᶠdz,
    ᶠlg,
    ᶠgradΦ,
) where {FT}
    z = zero(FT)
    o = one(FT)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    i_lo = clamp(idx - Operators.half, c_lo, c_hi)
    i_hi = clamp(idx + Operators.half, c_lo, c_hi)
    cell_lo = Operators.column_value(ᶜcell, space, i_lo)
    cell_hi = Operators.column_value(ᶜcell, space, i_hi)
    lg_f = Operators.column_value(ᶠlg, space, idx)
    inv_dz_f = inv(Operators.column_value(ᶠdz, space, idx))
    g33_f = parent(lg_f.gⁱʲ)[end]
    a_f = FT(0.5) * (cell_lo[1] + cell_hi[1]) * inv_dz_f + FT(0.5) * g33_f
    b_f = op.inv_Δt + (cell_lo[2] + cell_hi[2]) / 2
    if !(op.rayleigh_sponge === nothing)
        b_f += β_rayleigh_u₃(op.rayleigh_sponge, lg_f.coordinates.z, op.z_max)
    end
    ρ_diff_f =
        (
            Operators.column_value(ᶜρ_diff1, space, i_lo) +
            Operators.column_value(ᶜρ_diff1, space, i_hi)
        ) / 2
    gradΦ_f = _c3_scalar(Operators.column_value(ᶠgradΦ, space, idx))
    u3_in_f = _c3_scalar(Operators.column_value(ᶠu31, space, idx))
    c_base_f = -u3_in_f * op.inv_Δt + (o - op.α_b) * ρ_diff_f * gradΦ_f
    return ifelse(
        is_boundary,
        SA.SVector(z, o, z, -o),
        SA.SVector(a_f, b_f, c_base_f, g33_f),
    )
end

# ----------------------------------------------------------------------------
# Two-point bracketed rational-secant updraft Picard step
# ----------------------------------------------------------------------------

# Solve `a u² + b u + c(u) = 0` on `[u1, u2]` with `c(u)` linear in the shifted
# inflow fraction `θ(u) = (u + u_h0) / (u_s + u + u_h0)` (`us1 = u_s + u1 +
# u_h0 ≥ 0`, `c2 > c1`, `h(u1) < 0 < h(u2)`). Setting `t = (u - u1) / du ∈
# [0, 1]` and multiplying by `w0 + w1 * t` (`w0 = us1 / (us1 + du)`, `w1 =
# du / (us1 + du)`) yields a convex cubic with no `1 / du` division and no `c1`
# cancellation (`1 = w0 + w1`). Runs inside the single-lane serial scan of
# `Operators.column_accumulate!`, so early exit in `find_zero` does not cause
# warp divergence (narrow exception to SDP 19).
@inline function _rational_secant_root(a, b, c1, c2, u1, u2, us1)
    FT = typeof(a)
    z = zero(FT)
    o = one(FT)
    tiny = floatmin(FT)
    du = max(z, u2 - u1)
    du <= tiny && return FT(0.5) * (u1 + u2)
    us1 <= tiny && return clamp(_pos_quad_root(a, b, c2), u1, u2)
    dc = max(z, c2 - c1)
    q1 = (a * u1 + b) * u1
    b1 = 2 * a * u1 + b
    us2 = us1 + du
    fin_us2 = isfinite(us2)
    inv_us2 = ifelse(fin_us2, inv(us2), z)
    w0 = ifelse(fin_us2, us1 * inv_us2, o)
    w1 = ifelse(fin_us2, du * inv_us2, z)
    at = w1 * a * du * du
    bt = (w1 * b1 + w0 * a * du) * du
    ct = w1 * (q1 + c2) + w0 * (b1 * du + dc)
    rhs = max(z, -w0 * (q1 + c1))
    # Dropping `at * t³ ≥ 0` gives a strict upper bound on `t*` for monotone
    # Newton convergence from above.
    t0 = if bt > tiny
        min(o, _pos_quad_root(bt, ct, -rhs))
    elseif ct > z
        min(o, rhs / max(ct, tiny))
    else
        o
    end
    t0 = ifelse(isfinite(t0), t0, o)
    sol = RS.find_zero(
        t -> ((at * t + bt) * t + ct) * t - rhs,
        RS.NewtonsMethodAD,
        t0,
        RS.CompactSolution(),
        RS.RelativeSolutionTolerance(FT(4) * eps(FT)),
        10,
    )
    return clamp(u1 + clamp(sol.root, z, o) * du, u1, u2)
end

# Upward scan step for `Operators.column_accumulate!` paired with
# `_pack_u3_secant_coeffs`. `us1 < 0` marks faces ineligible for rational
# secant (no donor inflow, `u_2 ≤ u_1`, or `c_2 ≤ c_1`).
# `column_accumulate!` runs serially on one thread per column, so branching on
# active faces skips wasted solves without warp divergence (SDP 17 exception).
@inline function _updraft_u3_secant_step(
    prev::SA.SVector{2, FT},
    coeffs::SA.SVector{10, FT},
) where {FT}
    z = zero(FT)
    a_f, b_f, c_base_f, g33_f = coeffs[1], coeffs[2], coeffs[3], coeffs[4]
    g33_f < z && return SA.SVector(z, z)
    K_prev = prev[2]
    us1 = coeffs[9]
    if us1 >= z
        u_1, u_2, c_base1, c_base2 = coeffs[5], coeffs[6], coeffs[7], coeffs[8]
        c1, c2 = c_base1 - K_prev, c_base2 - K_prev
        h1 = (a_f * u_1 + b_f) * u_1 + c1
        h2 = (a_f * u_2 + b_f) * u_2 + c2
        if (h1 < z) & (h2 > z)
            u3_f = max(_rational_secant_root(a_f, b_f, c1, c2, u_1, u_2, us1), coeffs[10])
            return _cap_updraft_u3_state(u3_f, g33_f)
        end
    end
    return _cap_updraft_u3_state(_pos_quad_root(a_f, b_f, c_base_f - K_prev), g33_f)
end

# Sign-preserving bracket shrink for a face's two-point history `(u, r, m)`
# against the latest iterate `(u_new, r_new, m_new)`. Rolls `A ← B, B ← new`
# when the prior pair does not bracket `h(u) = 0` or `u_new` lies outside.
@inline function _update_u3_secant_history(
    q,
    half_buoy,
    r_new,
    K_prev,
    u_A,
    u_B,
    r_A,
    r_B,
    m_A,
    m_B,
    u_new,
    m_new,
)
    z = zero(eltype(q))
    a_f, b_f, c_base_f = q[1], q[2], q[3]
    swap = u_A > u_B
    u_1, r_1 = ifelse(swap, u_B, u_A), ifelse(swap, r_B, r_A)
    u_2, r_2 = ifelse(swap, u_A, u_B), ifelse(swap, r_A, r_B)
    c_new = c_base_f - K_prev
    h_1 = (a_f * u_1 + b_f) * u_1 + c_new + half_buoy * (r_1 - r_new)
    h_2 = (a_f * u_2 + b_f) * u_2 + c_new + half_buoy * (r_2 - r_new)
    h_new = (a_f * u_new + b_f) * u_new + c_new
    valid =
        (u_2 > u_1) & (r_2 > r_1) & (h_1 < z) & (h_2 > z) & (u_new > u_1) & (u_new < u_2)
    repl_1 = valid & (h_new < z) & (r_new < r_2)
    repl_2 = valid & (h_new > z) & (r_new > r_1)
    roll = !(repl_1 | repl_2)
    repl_A = ifelse(swap, repl_2, repl_1)
    repl_B = ifelse(swap, repl_1, repl_2)
    return SA.SVector(
        ifelse(roll, u_B, ifelse(repl_A, u_new, u_A)),
        ifelse(roll | repl_B, u_new, u_B),
        ifelse(roll, r_B, ifelse(repl_A, r_new, r_A)),
        ifelse(roll | repl_B, r_new, r_B),
        ifelse(roll, m_B, ifelse(repl_A, m_new, m_A)),
        ifelse(roll | repl_B, m_new, m_B),
    )
end

# Pack `(a, b, c_base, g33, u_1, u_2, c_base1, c_base2, us1, u_floor)` for
# `_updraft_u3_secant_step`, keeping `m_2` paired with `u_2` and precomputing
# the conservative `_updraft_cell_is_empty` floor (factor 2 on `δu = m_def / F'`
# so `-u_h0` is not doubled over sloped terrain). The upper cell receives no
# inflow through the face for `u ≤ -u_h0`, so `r_1` holds up to that onset and
# the packed `u_1` is the lower iterate raised to `max(u_1, -u_h0)`.
@inline function _pack_u3_secant_coeffs(
    q,
    half_buoy,
    r_hi,
    u_A,
    u_B,
    r_A,
    r_B,
    m_A,
    m_B,
    Jρ1_f,
    a1_lo,
    uh3_f,
    m_def_hi,
)
    FT = eltype(q)
    z = zero(FT)
    o = one(FT)
    tiny = floatmin(FT)
    a_f, b_f, c_base_f, g33_f = q[1], q[2], q[3], q[4]
    swap = u_A > u_B
    u_1, r_1 = ifelse(swap, u_B, u_A), ifelse(swap, r_B, r_A)
    u_2, r_2 = ifelse(swap, u_A, u_B), ifelse(swap, r_A, r_B)
    m_2 = ifelse(swap, m_A, m_B)
    c_base1 = c_base_f + half_buoy * (r_1 - r_hi)
    c_base2 = c_base_f + half_buoy * (r_2 - r_hi)
    flux_per_u3 = Jρ1_f * max(g33_f, z) * a1_lo
    uh0 = ifelse(g33_f > tiny, uh3_f.u³ / max(g33_f, tiny), z)
    has_flux = flux_per_u3 > tiny
    u_lo = max(u_1, -uh0)
    eligible = has_flux & (u_2 > u_lo) & (c_base2 > c_base1)
    us = min(max(m_2, z) / max(flux_per_u3, tiny), sqrt(floatmax(FT)))
    us1 = ifelse(eligible, us + (u_lo + uh0), -o)
    δu = m_def_hi / max(flux_per_u3, tiny)
    u_emp_thr = ifelse(has_flux & (m_def_hi > z), max(z, δu - uh0), -o)
    cross_empty = (u_emp_thr > z) & (u_lo <= u_emp_thr) & (u_emp_thr < u_2)
    u_emp_hi = min(u_2, max(FT(2) * δu - uh0, nextfloat(u_emp_thr)))
    u_floor = ifelse(cross_empty, u_emp_hi, u_lo)
    return SA.SVector(a_f, b_f, c_base_f, g33_f, u_lo, u_2, c_base1, c_base2, us1, u_floor)
end

# Draft mass-flux face conductance `c1 = ⟨J ρ¹⟩_f u³¹ / ρ¹_donor` on interior
# faces (`0` on boundaries).
struct _EDMFDraftConductanceC2F <: Operators.FiniteDifferenceOperator end
Operators.return_space(::_EDMFDraftConductanceC2F, ᶠu3, ᶠuh3, ᶠlg, ᶜρ1, ᶜJ) =
    Operators.check_faces(ᶠu3, ᶠuh3, ᶠlg) &&
    Operators.check_centers(ᶜρ1, ᶜJ) &&
    Fields.shared_space(ᶠu3)
Operators.return_eltype(::_EDMFDraftConductanceC2F, ᶠu3, ᶠuh3, ᶠlg, ᶜρ1, ᶜJ) = eltype(ᶠu3)
Operators.stencil_interior_width(::_EDMFDraftConductanceC2F, ᶠu3, ᶠuh3, ᶠlg, ᶜρ1, ᶜJ) = (
    (0, 0), (0, 0), (0, 0),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
)
Operators.reads_without_branching(::_EDMFDraftConductanceC2F) = true
Operators.reads_neighbors(::_EDMFDraftConductanceC2F, ᶠu3, ᶠuh3, ᶠlg, ᶜρ1, ᶜJ) =
    (Val(false), Val(false), Val(false), Val(true), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFDraftConductanceC2F, space, idx, ᶠu3, ᶠuh3, ᶠlg, ᶜρ1, ᶜJ,
) = Operators.stencil_interior(op, space, idx, ᶠu3, ᶠuh3, ᶠlg, ᶜρ1, ᶜJ)
Base.@propagate_inbounds function Operators.stencil_interior(
    ::_EDMFDraftConductanceC2F, space, idx, ᶠu3, ᶠuh3, ᶠlg, ᶜρ1, ᶜJ,
)
    FT = eltype(ᶠu3)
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
        Operators.column_value(ᶠuh3, space, idx),
        Operators.column_value(ᶠlg, space, idx),
        Operators.column_value(ᶠu3, space, idx),
    )
    c_f = _draft_face_conductance(
        u3_cont,
        max(Operators.column_value(ᶜρ1, space, i_lo), ε),
        max(Operators.column_value(ᶜρ1, space, i_hi), ε),
        Operators.column_value(ᶜJ, space, i_lo),
        Operators.column_value(ᶜJ, space, i_hi),
    )
    return ifelse(is_boundary, z, c_f)
end

# Tridiagonal M-matrix row (`TridiagonalMatrixRow{FT}`) for the backward-Euler
# `ρa¹` continuity pass, using the effective area density
# `ᶜρa_eff = max(ρa¹_in, ρa¹_iter)` to evaluate the lower/upper area limiters
# `(L_k, U_k)` and the upwind mass-flux divergence `div_eff`. Interior rows
# carry the full implicit upwind fluxes matching the draft scalar and grid-mean
# two-stream solves, and place convergence detrainment on the diagonal in
# Patankar form `δ_conv = (1 - ω_k) max(0, -div_eff) / ρa_eff` with
# `ω_k = clamp(U_k (1 - L_k c_δ∇), 0, 1)`. Pass 1 omits `δ_conv`
# (`use_conv_detr = false`) so the predictor bounds the pass-2 solution from
# above (`ρa_pass2 / ρa_eff ≤ 1` in filling front cells). Because `δ_conv ≥ 0`
# and `ᶜdiag_scale ≥ 1` (used on a conditional third pass when the upper area
# cap binds), the implied detrainment seen by the scalar and grid-mean solves is
# unconditionally non-negative for every Courant number and every `c_δ∇ ≥ 0`.
struct _EDMFRhoaMatrixF2C{TurbParams, FT} <: Operators.FiniteDifferenceOperator
    turbconv_params::TurbParams
    detr_buoy_coeff::FT
    detr_massflux_vertdiv_coeff::FT
    inv_Δt::FT
    use_conv_detr::Bool
    use_diag_scale::Bool
end
Operators.return_space(
    ::_EDMFRhoaMatrixF2C,
    ᶠc1,
    ᶜρa_eff,
    ᶜJ,
    ᶜρ1,
    ᶜentr_dyn,
    ᶜbuoy_c,
    ᶜdiag_scale,
    ᶜdetr_buoy_scale,
    ᶜdetr_nonbuoy_rate,
) =
    Operators.check_faces(ᶠc1) &&
    Operators.check_centers(
        ᶜρa_eff,
        ᶜJ,
        ᶜρ1,
        ᶜentr_dyn,
        ᶜbuoy_c,
        ᶜdiag_scale,
        ᶜdetr_buoy_scale,
        ᶜdetr_nonbuoy_rate,
    ) &&
    Fields.shared_space(ᶜJ)
Operators.return_eltype(
    ::_EDMFRhoaMatrixF2C{<:Any, FT},
    ᶠc1,
    ᶜρa_eff,
    ᶜJ,
    ᶜρ1,
    ᶜentr_dyn,
    ᶜbuoy_c,
    ᶜdiag_scale,
    ᶜdetr_buoy_scale,
    ᶜdetr_nonbuoy_rate,
) where {FT} = MatrixFields.TridiagonalMatrixRow{FT}
Operators.stencil_interior_width(
    ::_EDMFRhoaMatrixF2C,
    ᶠc1,
    ᶜρa_eff,
    ᶜJ,
    ᶜρ1,
    ᶜentr_dyn,
    ᶜbuoy_c,
    ᶜdiag_scale,
    ᶜdetr_buoy_scale,
    ᶜdetr_nonbuoy_rate,
) = (
    (-Operators.half, Operators.half),
    (-1, 1),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
)
Operators.reads_without_branching(::_EDMFRhoaMatrixF2C) = true
Operators.reads_neighbors(
    ::_EDMFRhoaMatrixF2C,
    ᶠc1,
    ᶜρa_eff,
    ᶜJ,
    ᶜρ1,
    ᶜentr_dyn,
    ᶜbuoy_c,
    ᶜdiag_scale,
    ᶜdetr_buoy_scale,
    ᶜdetr_nonbuoy_rate,
) = (
    Val(true), Val(true), Val(false), Val(false), Val(false), Val(false),
    Val(false), Val(false), Val(false),
)
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFRhoaMatrixF2C,
    space,
    idx,
    ᶠc1,
    ᶜρa_eff,
    ᶜJ,
    ᶜρ1,
    ᶜentr_dyn,
    ᶜbuoy_c,
    ᶜdiag_scale,
    ᶜdetr_buoy_scale,
    ᶜdetr_nonbuoy_rate,
) = Operators.stencil_interior(
    op,
    space,
    idx,
    ᶠc1,
    ᶜρa_eff,
    ᶜJ,
    ᶜρ1,
    ᶜentr_dyn,
    ᶜbuoy_c,
    ᶜdiag_scale,
    ᶜdetr_buoy_scale,
    ᶜdetr_nonbuoy_rate,
)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFRhoaMatrixF2C{<:Any, FT},
    space,
    idx,
    ᶠc1,
    ᶜρa_eff,
    ᶜJ,
    ᶜρ1,
    ᶜentr_dyn,
    ᶜbuoy_c,
    ᶜdiag_scale,
    ᶜdetr_buoy_scale,
    ᶜdetr_nonbuoy_rate,
) where {FT}
    z = zero(FT)
    o = one(FT)
    ε = eps(FT)
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    not_bot = idx > c_lo
    not_top = idx < c_hi
    c_bot = ifelse(not_bot, Operators.column_value(ᶠc1, space, idx - Operators.half), z)
    c_top = ifelse(not_top, Operators.column_value(ᶠc1, space, idx + Operators.half), z)
    ρa_eff_k = Operators.column_value(ᶜρa_eff, space, idx)
    ρa_eff_km = Operators.column_value(ᶜρa_eff, space, clamp(idx - 1, c_lo, c_hi))
    ρa_eff_kp = Operators.column_value(ᶜρa_eff, space, clamp(idx + 1, c_lo, c_hi))
    flux_bot_eff = ifelse(not_bot, c_bot * ifelse(c_bot >= z, ρa_eff_km, ρa_eff_k), z)
    flux_top_eff = ifelse(not_top, c_top * ifelse(c_top >= z, ρa_eff_k, ρa_eff_kp), z)
    inv_J_k = inv(Operators.column_value(ᶜJ, space, idx))
    div_eff = (flux_top_eff - flux_bot_eff) * inv_J_k
    ρ1_k = max(Operators.column_value(ᶜρ1, space, idx), ε)
    a_eff_k = draft_area(ρa_eff_k, ρ1_k)
    L_k = lower_area_limiter_factor(a_eff_k, op.turbconv_params)
    U_k = upper_area_limiter_factor(a_eff_k, op.turbconv_params)
    # Under converging effective mass flux (`div_eff < 0`) in occupied interior
    # cells, add Patankar convergence detrainment `δ_conv ≥ 0` on the diagonal
    # while retaining the full implicit upwind fluxes so the scalar and
    # grid-mean solves see unconditionally non-negative detrainment. At the
    # model top (`idx == c_hi`, where `c_top == 0`), drop the upward inflow
    # sub-diagonal so the top cell detrains its entire upward inflow.
    ω_k = clamp(U_k * (o - L_k * op.detr_massflux_vertdiv_coeff), z, o)
    δ_conv = ifelse(
        op.use_conv_detr & not_top & (a_eff_k > ε) & (div_eff < z),
        (o - ω_k) * (-div_eff) / max(ρa_eff_k, floatmin(FT)),
        z,
    )
    entr_k = Operators.column_value(ᶜentr_dyn, space, idx)
    detr_k =
        L_k * (
            op.detr_buoy_coeff *
            Operators.column_value(ᶜdetr_buoy_scale, space, idx) *
            Operators.column_value(ᶜbuoy_c, space, idx) +
            Operators.column_value(ᶜdetr_nonbuoy_rate, space, idx)
        )
    out_top = max(z, c_top)
    out_bot = max(z, -c_bot)
    u_k = -max(z, -c_top) * inv_J_k
    l_k = ifelse(not_top, -max(z, c_bot) * inv_J_k, z)
    # Tuned diagonal floor `0.1 / Δt`: bounds `ρa¹` growth by net entrainment
    # to a factor of 10 per step. `diag_scale_k ≥ 1` injects exact diagonal
    # detrainment on the conditional cap pass so `ρa¹ ≤ ρa_max` with `D ≥ 0`.
    d_base = max(
        FT(0.1) * op.inv_Δt,
        op.inv_Δt - (entr_k - (detr_k + δ_conv)) + (out_top + out_bot) * inv_J_k,
    )
    scale_k = ifelse(
        op.use_diag_scale,
        Operators.column_value(ᶜdiag_scale, space, idx),
        o,
    )
    d_k = scale_k * d_base
    return MatrixFields.TridiagonalMatrixRow(l_k, d_k, u_k)
end

# Pointwise total entrainment `ε_tot` and buoyancy work `b_work` for the
# level-parallel updraft Picard step.
struct _EDMFEntrainmentAndBuoyancyWorkOp{TurbParams, FT}
    turbconv_params::TurbParams
    a_min::FT
    a_max::FT
    c_R::FT
    R_max::FT
    scale_height::FT
    z_sfc::FT
end

@inline function (op::_EDMFEntrainmentAndBuoyancyWorkOp{<:Any, FT})(
    uw_k::SA.SVector{2, FT},
    ρ_k::FT,
    ρ1_k::FT,
    ρa1_k::FT,
    ρtke_k::FT,
    lg_k,
    entr_dyn_k::FT,
    ρ_diff1_k::FT,
    ρ_ref_excess_k::FT,
    gradΦ_k,
) where {FT}
    z = zero(FT)
    ε = eps(FT)
    ρ1_safe = max(ρ1_k, ε)
    a1_k = draft_area(ρa1_k, ρ1_safe)
    z_k = lg_k.coordinates.z
    tke_k = max(z, ρtke_k / max(ρ_k, ε))
    R_k = plume_radius(
        op.scale_height, a1_k, op.a_min, op.a_max, z_k, op.z_sfc, op.c_R, op.R_max,
    )
    te_k = turbulent_entrainment(
        op.turbconv_params, a1_k, z_k, op.z_sfc, tke_k, R_k,
    )
    ε_tot_k = entr_dyn_k + te_k
    b_work_k =
        (uw_k[1] * parent(lg_k.gⁱʲ)[end]) *
        (ρ_diff1_k + ρ_ref_excess_k / ρ1_safe) *
        _c3_scalar(gradΦ_k)
    return SA.SVector(ε_tot_k, b_work_k)
end

# Pointwise tail-entrainment source
# `SA.SVector(entr_dyn * tail.mse, entr_dyn * tail.q_tot)`.
struct _EDMFTailEntrainmentOp{ThermoParams, FT}
    thermo_params::ThermoParams
    f_tail::FT
    Δt::FT
end

@inline function (op::_EDMFTailEntrainmentOp{<:Any, FT})(
    T0_k::FT,
    qt0_k::FT,
    ql0_k::FT,
    qi0_k::FT,
    TT_k::FT,
    qq_k::FT,
    corr_k::FT,
    ρ_k::FT,
    ρa1_k::FT,
    entr_dyn_k::FT,
) where {FT}
    ρa0_k = max(ρ_k - ρa1_k, zero(FT))
    tail_k = tail_entrainment_increments(
        op.thermo_params,
        op.f_tail,
        T0_k,
        qt0_k,
        ql0_k,
        qi0_k,
        TT_k,
        qq_k,
        corr_k,
        ρa0_k,
        ρa1_k,
        entr_dyn_k,
        op.Δt,
    )
    return SA.SVector(entr_dyn_k * tail_k.mse, entr_dyn_k * tail_k.q_tot)
end

# Two-stream extensive face fluxes `SA.SVector(F1_full, F1_gm, F0_gm, V1)` on
# interior faces (`0` on boundaries), specialized on `AdvanceGM`.
struct _EDMFTwoStreamFluxesC2F{AdvanceGM} <: Operators.FiniteDifferenceOperator
    has_sgs_mass_flux::Bool
end
Operators.return_space(
    ::_EDMFTwoStreamFluxesC2F, ᶠc1, ᶠu3, ᶠuh3, ᶠlg, ᶠJF_gm, ᶜρa1, ᶜρ,
) =
    Operators.check_faces(ᶠc1, ᶠu3, ᶠuh3, ᶠlg, ᶠJF_gm) &&
    Operators.check_centers(ᶜρa1, ᶜρ) &&
    Fields.shared_space(ᶠc1)
Operators.return_eltype(
    ::_EDMFTwoStreamFluxesC2F, ᶠc1, ᶠu3, ᶠuh3, ᶠlg, ᶠJF_gm, ᶜρa1, ᶜρ,
) = SA.SVector{4, eltype(ᶠc1)}
Operators.stencil_interior_width(
    ::_EDMFTwoStreamFluxesC2F, ᶠc1, ᶠu3, ᶠuh3, ᶠlg, ᶠJF_gm, ᶜρa1, ᶜρ,
) = (
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
    (-Operators.half, Operators.half),
    (-Operators.half, Operators.half),
)
Operators.reads_without_branching(::_EDMFTwoStreamFluxesC2F) = true
Operators.reads_neighbors(
    ::_EDMFTwoStreamFluxesC2F, ᶠc1, ᶠu3, ᶠuh3, ᶠlg, ᶠJF_gm, ᶜρa1, ᶜρ,
) = (Val(false), Val(false), Val(false), Val(false), Val(false), Val(true), Val(true))
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFTwoStreamFluxesC2F, space, idx, ᶠc1, ᶠu3, ᶠuh3, ᶠlg, ᶠJF_gm, ᶜρa1, ᶜρ,
) = Operators.stencil_interior(op, space, idx, ᶠc1, ᶠu3, ᶠuh3, ᶠlg, ᶠJF_gm, ᶜρa1, ᶜρ)
Base.@propagate_inbounds function Operators.stencil_interior(
    op::_EDMFTwoStreamFluxesC2F{AdvanceGM},
    space,
    idx,
    ᶠc1,
    ᶠu3,
    ᶠuh3,
    ᶠlg,
    ᶠJF_gm,
    ᶜρa1,
    ᶜρ,
) where {AdvanceGM}
    FT = eltype(ᶠc1)
    z = zero(FT)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    c_lo = Operators.left_center_boundary_idx(space)
    c_hi = Operators.right_center_boundary_idx(space)
    i_lo = clamp(idx - Operators.half, c_lo, c_hi)
    i_hi = clamp(idx + Operators.half, c_lo, c_hi)
    lg_f = Operators.column_value(ᶠlg, space, idx)
    u3_cont_1 = _draft_face_u3_contravariant(
        Operators.column_value(ᶠuh3, space, idx),
        lg_f,
        Operators.column_value(ᶠu3, space, idx),
    )
    F1_full_f, F1_gm_f, F0_gm_f, V1_f = _draft_two_stream_face_fluxes(
        Operators.column_value(ᶠc1, space, idx),
        u3_cont_1,
        Operators.column_value(ᶠJF_gm, space, idx),
        Operators.column_value(ᶜρa1, space, i_lo),
        Operators.column_value(ᶜρa1, space, i_hi),
        Operators.column_value(ᶜρ, space, i_lo),
        Operators.column_value(ᶜρ, space, i_hi),
        lg_f.J,
        op.has_sgs_mass_flux,
        AdvanceGM,
    )
    return ifelse(
        is_boundary,
        SA.SVector(z, z, z, z),
        SA.SVector(F1_full_f, F1_gm_f, F0_gm_f, V1_f),
    )
end

# Write interior `C3(ᶠu3_work)` while preserving boundary faces of `ᶠu3_old`.
struct _EDMFWriteInteriorU3F2F <: Operators.FiniteDifferenceOperator end
Operators.return_space(::_EDMFWriteInteriorU3F2F, ᶠu3_work, ᶠu3_old) =
    Operators.check_faces(ᶠu3_work, ᶠu3_old) && Fields.shared_space(ᶠu3_old)
Operators.return_eltype(::_EDMFWriteInteriorU3F2F, ᶠu3_work, ᶠu3_old) = eltype(ᶠu3_old)
Operators.stencil_interior_width(::_EDMFWriteInteriorU3F2F, ᶠu3_work, ᶠu3_old) =
    ((0, 0), (0, 0))
Operators.reads_without_branching(::_EDMFWriteInteriorU3F2F) = true
Operators.reads_neighbors(::_EDMFWriteInteriorU3F2F, ᶠu3_work, ᶠu3_old) =
    (Val(false), Val(false))
Base.@propagate_inbounds Operators.stencil_value(
    op::_EDMFWriteInteriorU3F2F, space, idx, ᶠu3_work, ᶠu3_old,
) = Operators.stencil_interior(op, space, idx, ᶠu3_work, ᶠu3_old)
Base.@propagate_inbounds function Operators.stencil_interior(
    ::_EDMFWriteInteriorU3F2F, space, idx, ᶠu3_work, ᶠu3_old,
)
    is_boundary =
        (idx == Operators.left_face_boundary_idx(space)) |
        (idx == Operators.right_face_boundary_idx(space))
    return ifelse(
        is_boundary,
        Operators.column_value(ᶠu3_old, space, idx),
        C3(Operators.column_value(ᶠu3_work, space, idx)),
    )
end

# Predictor-only relative density bounds `[0.5 ρ, 2 ρ]` for the Picard updraft
# thermodynamic predictor (`_EDMFUpdraftThermoOp`, inactive when
# `edmfx_updraft_picard_rounds == 0`; `draft_thermo_state` and the cached
# `p.precomputed.ᶜρʲs` / `ᶜρ_diffʲs` hold the unclamped thermodynamic state).
@inline function _clamp_updraft_density(ρ1::FT, ρ_gm::FT) where {FT}
    ρ_lo = max(eps(FT), FT(0.5) * ρ_gm)
    ρ_hi = max(ρ_lo, FT(2) * ρ_gm)
    return clamp(ρ1, ρ_lo, ρ_hi)
end

# Pointwise updraft thermodynamic update `SA.SVector(T1, ρ1, ρ_diff1)` for
# dry (`HasQ = false`), equilibrium (`HasQ = true, HasNonEquil = false`), and
# non-equilibrium 1M (`HasQ = true, HasNonEquil = true`) Picard predictors.
# Uses `_clamp_updraft_density` (predictor-only, absent with zero Picard rounds)
# so extreme transient predictor scalars cannot produce unbounded `ρ_diff1`
# buoyancy spikes.
struct _EDMFUpdraftThermoOp{HasQ, HasNonEquil, TPS, FT}
    tps::TPS
    T_min_sgs::FT
end

@inline function (op::_EDMFUpdraftThermoOp{false, false, <:Any, FT})(
    mse1_k::FT,
    Φ_k::FT,
    p_k::FT,
    ρ_k::FT,
    ρ_ref_excess_k::FT,
) where {FT}
    h1_k = mse1_k - Φ_k
    T1 = max(op.T_min_sgs, TD.air_temperature(op.tps, TD.ph(), h1_k))
    ρ1 = _clamp_updraft_density(TD.air_density(op.tps, T1, p_k), ρ_k)
    return SA.SVector(T1, ρ1, (ρ1 - ρ_k - ρ_ref_excess_k) / ρ1)
end

@inline function (op::_EDMFUpdraftThermoOp{true, false, <:Any, FT})(
    mse1_k::FT,
    qt1_k::FT,
    Φ_k::FT,
    p_k::FT,
    ρ_k::FT,
    ρ_ref_excess_k::FT,
) where {FT}
    h1_k = mse1_k - Φ_k
    qt_nn = max(zero(FT), qt1_k)
    sa1 = TD.saturation_adjustment(op.tps, TD.ph(), p_k, h1_k, qt_nn; maxiter = 4)
    T1 = max(op.T_min_sgs, sa1.T)
    ρ1 = _clamp_updraft_density(
        TD.air_density(op.tps, T1, p_k, qt_nn, sa1.q_liq, sa1.q_ice),
        ρ_k,
    )
    return SA.SVector(T1, ρ1, (ρ1 - ρ_k - ρ_ref_excess_k) / ρ1)
end

@inline function (op::_EDMFUpdraftThermoOp{true, true, <:Any, FT})(
    mse1_k::FT,
    qt1_k::FT,
    ql1_k::FT,
    qi1_k::FT,
    qr1_k::FT,
    qs1_k::FT,
    Φ_k::FT,
    p_k::FT,
    ρ_k::FT,
    ρ_ref_excess_k::FT,
) where {FT}
    z = zero(FT)
    h1_k = mse1_k - Φ_k
    ql_tot = max(z, ql1_k) + max(z, qr1_k)
    qi_tot = max(z, qi1_k) + max(z, qs1_k)
    qt_nn = max(ql_tot + qi_tot, max(z, qt1_k))
    T1 = max(
        op.T_min_sgs,
        TD.air_temperature(op.tps, TD.ph(), h1_k, qt_nn, ql_tot, qi_tot),
    )
    ρ1 = _clamp_updraft_density(
        TD.air_density(op.tps, T1, p_k, qt_nn, ql_tot, qi_tot),
        ρ_k,
    )
    return SA.SVector(T1, ρ1, (ρ1 - ρ_k - ρ_ref_excess_k) / ρ1)
end

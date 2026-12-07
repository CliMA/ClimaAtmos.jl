# ============================================================================
# Post-ARK DSS-Consistent Mass-Flux Reconstruction and Vertical Scalar Transport
# ============================================================================
#
# Reconstructs the continuous step-mean vertical mass-flux divergence `D`,
# pre-transport density `ρ⁰`, face mass flux `ᶠF̃`, and pre-transport extensive
# scalars `(ρχ)⁰` and `(ρχ_e)⁰` from the ARK implicit stage tendencies `T_imp`,
# then advances grid-mean scalars with a single per-column tridiagonal M-matrix
# factorization and metric-aware third-order Zalesak flux-corrected transport.
# For `PrognosticEDMFX`, updraft states (`sgsʲs`) stay unchanged here and
# evolve under their full updraft velocity in `column_physics_step.jl`.

import ClimaCore: DataLayouts, Fields, Spaces
import ClimaCore.MatrixFields
import ClimaCore.MatrixFields: @name
import ClimaTimeSteppers as CTS
import UnrolledUtilities: unrolled_filter, unrolled_foreach, unrolled_map

@inline function _write_stage_entry_χ_e!(ᶠê, Y, ᶜΦ)
    @. ᶠê = ᶠinterp(specific(Y.c.ρe_tot, Y.c.ρ) - ᶜΦ)
    return nothing
end

"""
    record_implicit_stage_entry_energy!(Y, p)

Record the stage-entry face specific internal-plus-kinetic energy
`ê_i = ᶠinterp(e_{tot,i} - Φ)` on implicit stages with `a_imp[i, i] != 0`.

`_VTEnergyAndDensitySweep` (and the DSS fallback
`_reconstruct_pre_transport_energy!`) removes the stage energy transport as
`ᶠF̃_i ê_i`. That is the transport the stage applied when it takes one Newton
iteration with the `ManualSparseJacobian` evaluated at the stage-entry state,
whose `ρe_tot` row is linear in the velocity at fixed `ê_i`. With more Newton
iterations, a Jacobian kept from an earlier state, or an automatic-
differentiation Jacobian, the stage transports energy at a later iterate, and
the difference stays in `ρe_tot` as central transport.
"""
@inline function record_implicit_stage_entry_energy!(Y, p)
    p.atmos.numerics.energy_humidity_upwinding isa Val{:none} && return nothing
    isnothing(post_step_integrator_cache(p)) && return nothing
    stage_bufs = p.scratch.ᶠstage_entry_χ_e
    isempty(stage_bufs) && return nothing
    k_imp = advance_post_step_stage_index!(p)
    imp_map = post_step_context(p).imp_stage_map
    stage_i = (1 <= k_imp <= length(imp_map)) ? imp_map[k_imp] : 0
    if 1 <= stage_i <= length(stage_bufs)
        _write_stage_entry_χ_e!(stage_bufs[stage_i], Y, p.core.ᶜΦ)
        p.scratch.stage_entry_χ_e_mask[] |= UInt16(1) << (stage_i - 1)
    end
    return nothing
end

"""
    maybe_record_explicit_imp_stage_energy!(Yₜ, Y, p)

Record `ê_i = ᶠinterp(e_{tot,i} - Φ)` when `implicit_tendency!` evaluates an
explicit-diagonal IMEX stage (`a_imp[i, i] == 0`, identified by
`Yₜ === integrator_cache.T_imp[i]`).
"""
@inline function maybe_record_explicit_imp_stage_energy!(Yₜ, Y, p)
    p.atmos.numerics.energy_humidity_upwinding isa Val{:none} && return nothing
    explicit_stages = post_step_context(p).explicit_imp_stages.rc
    isempty(explicit_stages) && return nothing
    stage_bufs = p.scratch.ᶠstage_entry_χ_e
    isempty(stage_bufs) && return nothing
    for (i, T_imp_i) in explicit_stages
        if Yₜ === T_imp_i && 1 <= i <= length(stage_bufs)
            _write_stage_entry_χ_e!(stage_bufs[i], Y, p.core.ᶜΦ)
            p.scratch.stage_entry_χ_e_mask[] |= UInt16(1) << (i - 1)
        end
    end
    return nothing
end

# ----------------------------------------------------------------------------
# Stage tendency accumulation and mass-projected flux helpers
# ----------------------------------------------------------------------------

@inline function _weighted_dss_scalar!(ᶜfield, p)
    if do_dss(axes(ᶜfield))
        Spaces.weighted_dss!(ᶜfield, p.scratch.ᶜscalar_dss_buffer)
    end
    return ᶜfield
end

# Return `true` when any stage with `b_imp[i] != 0` has `a_imp[i, i] == 0`.
# Implicit-diagonal stages compute `T_imp[i] = (U - temp) / dtγ` from DSSed
# states and are continuous across spectral-element boundaries; explicit-
# diagonal stages evaluate `T_imp!` directly without DSS and require
# `weighted_dss!` on C⁰ spectral-element grids.
@inline function _has_explicit_b_imp_stage(integrator_cache)
    has_implicit_stage_tendencies(integrator_cache) || return false
    a_imp = integrator_cache.tableau.a_imp
    b_imp = integrator_cache.tableau.b_imp
    s = CTS.val_to_int(CTS.get_val_S(b_imp))
    @inbounds for i in 1:s
        if iszero(a_imp[i, i]) && !iszero(b_imp[i])
            return true
        end
    end
    return false
end

struct _StageScalarAccumulator{F, N, FT}
    ᶜdest::F
    field_name::N
    z_ft::FT
end

@inline function (acc::_StageScalarAccumulator)(_i, w_i, T_imp_i)
    w_ft = oftype(acc.z_ft, w_i)
    ᶜsrc = MatrixFields.get_field(T_imp_i.c, acc.field_name)
    @. acc.ᶜdest += w_ft * ᶜsrc
    return nothing
end

function _accumulate_stage_tendency!(ᶜdest, p, integrator_cache, field_name)
    FT = Spaces.undertype(axes(ᶜdest))
    z = zero(FT)
    fill!(ᶜdest, z)
    acc = _StageScalarAccumulator(ᶜdest, field_name, z)
    foreach_b_imp_stage(acc, integrator_cache)
    if _has_explicit_b_imp_stage(integrator_cache)
        _weighted_dss_scalar!(ᶜdest, p)
    end
    return ᶜdest
end

struct _StageScalarSubtractor{F, N, FT}
    ᶜdest::F
    field_name::N
    Δt::FT
end

@inline function (sub::_StageScalarSubtractor)(_i, w_i, T_imp_i)
    c = sub.Δt * oftype(sub.Δt, w_i)
    ᶜsrc = MatrixFields.get_field(T_imp_i.c, sub.field_name)
    @. sub.ᶜdest -= c * ᶜsrc
    return nothing
end

function _subtract_stage_tendency!(
    ᶜdest,
    p,
    Δt,
    integrator_cache,
    field_name,
    ᶜaccum,
)
    if _has_explicit_b_imp_stage(integrator_cache) && do_dss(axes(ᶜdest))
        _accumulate_stage_tendency!(ᶜaccum, p, integrator_cache, field_name)
        @. ᶜdest -= Δt * ᶜaccum
    else
        sub = _StageScalarSubtractor(ᶜdest, field_name, Δt)
        foreach_b_imp_stage(sub, integrator_cache)
    end
    return ᶜdest
end

# ----------------------------------------------------------------------------
# Compensated summation for Float32 mass-flux projection
# ----------------------------------------------------------------------------
#
# In `Float32`, error-free transformations (`_two_sum`, FMA `_two_prod`) keep
# ~48 bits of mantissa across the column sum and upward integral in pure FP32
# instructions (without `Float64` promotion). `Float64` stays single-limb and
# has 53 bits.

@inline function _two_sum(a::Float32, b::Float32)
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return (s, e)
end

@inline function _two_prod(a::Float32, b::Float32)
    p = a * b
    e = fma(a, b, -p)
    return (p, e)
end

@inline function _dd_add(
    a_hi::Float32,
    a_lo::Float32,
    b_hi::Float32,
    b_lo::Float32,
)
    s_hi, s_lo = _two_sum(a_hi, b_hi)
    s_lo += a_lo + b_lo
    return _two_sum(s_hi, s_lo)
end

@inline function _dd_muladd(
    a::Float32,
    b::Float32,
    c_hi::Float32,
    c_lo::Float32,
)
    p_hi, p_lo = _two_prod(a, b)
    return _dd_add(c_hi, c_lo, p_hi, p_lo)
end

@inline function _dd_div(
    a_hi::Float32,
    a_lo::Float32,
    b_hi::Float32,
    b_lo::Float32,
)
    q1 = a_hi / b_hi
    p_hi, p_lo = _two_prod(q1, b_hi)
    r_hi, r_lo = _dd_add(a_hi, a_lo, -p_hi, -p_lo)
    r_hi, r_lo = _dd_add(r_hi, r_lo, -q1 * b_lo, 0.0f0)
    q2 = (r_hi + r_lo) / b_hi
    return _two_sum(q1, q2)
end

@inline _cs_zero(::Type{Float32}) = (0.0f0, 0.0f0)
@inline _cs_zero(::Type{FT}) where {FT} = zero(FT)

@inline _cs_muladd(a::Float32, b::Float32, s::Tuple{Float32, Float32}) =
    _dd_muladd(a, b, s[1], s[2])
@inline _cs_muladd(a, b, s) = muladd(a, b, s)

@inline _cs_div(a::Tuple{Float32, Float32}, b::Tuple{Float32, Float32}) =
    _dd_div(a[1], a[2], b[1], b[2])
@inline _cs_div(a, b) = a / b

@inline function _cs_sub_projected(
    acc::Tuple{Float32, Float32},
    J::Float32,
    D::Float32,
    α::Tuple{Float32, Float32},
    ρ::Float32,
)
    p_hi, p_lo = _two_prod(-α[1], ρ)
    d_hi, d_lo = _dd_add(D, 0.0f0, p_hi, p_lo)
    d_hi, d_lo = _dd_add(d_hi, d_lo, -α[2] * ρ, 0.0f0)
    t_hi, t_lo = _two_prod(J, d_hi)
    t_hi, t_lo = _dd_add(t_hi, t_lo, J * d_lo, 0.0f0)
    return _dd_add(acc[1], acc[2], -t_hi, -t_lo)
end
@inline _cs_sub_projected(acc, J, D, α, ρ) = acc - J * muladd(-α, ρ, D)

@inline _cs_val(s::Tuple{Float32, Float32}) = s[1] + s[2]
@inline _cs_val(s) = s

@inline function _column_projection(
    D_fv,
    ρ_fv,
    ᶜJ_fv,
    nz::Int,
    ::Type{FT},
) where {FT}
    sum_JD = _cs_zero(FT)
    sum_Jρ = _cs_zero(FT)
    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        sum_JD = _cs_muladd(J_k, D_fv[k], sum_JD)
        sum_Jρ = _cs_muladd(J_k, ρ_fv[k], sum_Jρ)
    end
    return _cs_div(sum_JD, sum_Jρ)
end

"""
    _project_and_integrate_mass_flux_column_j!(
        ᶠF_col, ᶜD_raw_col, ᶜρ_new_col, ᶜJ_col, ᶠJ_col,
    )

Apply the mass-weighted column-sum projection to `ᶜD_raw_col` against
`ᶜρ_new_col` and integrate `∂_z F̃ = -D` upward from `F̃_{1/2} = 0` with
`F̃_{nz+1/2} = 0`. Accumulates column sums and partial integrals with
compensated `Float32` arithmetic (`Float64` stays single-limb) so `Float32`
columns retain full relative precision into low-density upper levels without
FP64 instructions.
"""
@inline function _project_and_integrate_mass_flux_column_j!(
    ᶠF_col,
    ᶜD_raw_col,
    ᶜρ_new_col,
    ᶜJ_col,
    ᶠJ_col,
)
    FT = Spaces.undertype(axes(ᶜρ_new_col))
    F_fv = Fields.field_values(ᶠF_col)
    D_raw_fv = Fields.field_values(ᶜD_raw_col)
    ρ_new_fv = Fields.field_values(ᶜρ_new_col)
    ᶜJ_fv = Fields.field_values(ᶜJ_col)
    ᶠJ_fv = Fields.field_values(ᶠJ_col)
    nz = Spaces.nlevels(axes(ᶜρ_new_col))

    α_proj = _column_projection(D_raw_fv, ρ_new_fv, ᶜJ_fv, nz, FT)

    @inbounds F_fv[1] = CT3(zero(FT))
    JF_curr = _cs_zero(FT)
    @inbounds for k in 1:(nz - 1)
        JF_curr =
            _cs_sub_projected(JF_curr, ᶜJ_fv[k], D_raw_fv[k], α_proj, ρ_new_fv[k])
        F_fv[k + 1] = CT3(_cs_val(JF_curr) / ᶠJ_fv[k + 1])
    end
    @inbounds F_fv[nz + 1] = CT3(zero(FT))
    return nothing
end

"""
    _StageEnergyFluxColumnAccum{FT}

Column sweep that mass-projects the density tendency of one implicit ARK
stage, integrates it to the stage mass flux, and adds the stage energy flux
(mass flux times the stage-entry face energy `ê`) to the accumulated flux with
the tableau weight of the stage. Used on the DSS fallback path for tableaus
with an explicit-diagonal `b_imp` stage on spectral-element grids.

# Fields

  - `w_i`: weight `b_imp[i]` of the stage
"""
struct _StageEnergyFluxColumnAccum{FT} <: ColumnSweep
    w_i::FT
end

@inline function (op::_StageEnergyFluxColumnAccum{FT})(
    ᶠF_χe_col,
    ᶜD_stage_col,
    ᶜρ_new_col,
    ᶠê_col,
    ᶜJ_col,
    ᶠJ_col,
) where {FT}
    F_χe_fv = Fields.field_values(ᶠF_χe_col)
    D_fv = Fields.field_values(ᶜD_stage_col)
    ρ_new_fv = Fields.field_values(ᶜρ_new_col)
    ê_fv = Fields.field_values(ᶠê_col)
    ᶜJ_fv = Fields.field_values(ᶜJ_col)
    ᶠJ_fv = Fields.field_values(ᶠJ_col)
    nz = Spaces.nlevels(axes(ᶜρ_new_col))

    α_i = _column_projection(D_fv, ρ_new_fv, ᶜJ_fv, nz, FT)

    JF_curr = _cs_zero(FT)
    w_i = op.w_i
    @inbounds for k in 1:(nz - 1)
        JF_curr = _cs_sub_projected(JF_curr, ᶜJ_fv[k], D_fv[k], α_i, ρ_new_fv[k])
        f = k + 1
        F_i_u3 = _cs_val(JF_curr) / ᶠJ_fv[f]
        F_χe_fv[f] = CT3(muladd(w_i * F_i_u3, ê_fv[f], F_χe_fv[f].u³))
    end
end

@generated function _vt_stage_indices(
    ::CTS.SparseContainer{SIM},
    ::Val{S},
) where {SIM, S}
    inds = Tuple(i for i in 1:S if i <= length(SIM) && SIM[i] > 0)
    return :($inds)
end
@inline _vt_stage_indices(::Tuple, ::Val{S}) where {S} =
    ntuple(identity, Val(S))
@inline _vt_stage_indices(_, ::Val) = nothing

"""
    _VTEnergyAndDensitySweep{FT, N}

Fused column sweep that accumulates `ᶜD_raw = Σ_i w_i T_imp[i].c.ρ`,
mass-projects each active `b_imp` stage's density tendency against `ρ^{n+1}`
(sharing one `sum_Jρ` column sum), integrates the stage mass fluxes in
compensated `FT` arithmetic, and reconstructs
`(ρχ_e)⁰ = (ρe_tot)^{n+1} - ρ^{n+1} Φ + Δt ᶜadvdivᵥ(Σ_i w_i ᶠF̃_i ê_i)` in
place without an intermediate face-flux buffer.
"""
struct _VTEnergyAndDensitySweep{FT, N} <: ColumnSweep
    Δt::FT
    weights::NTuple{N, FT}
end

@inline _vt_weighted_col_sum(::Tuple{}, ::Tuple{}, _k::Int, acc) = acc
@inline function _vt_weighted_col_sum(
    ws::Tuple,
    fvs::Tuple,
    k::Int,
    acc,
)
    w_s = first(ws)
    next_acc = iszero(w_s) ? acc : muladd(w_s, @inbounds(first(fvs)[k]), acc)
    return _vt_weighted_col_sum(Base.tail(ws), Base.tail(fvs), k, next_acc)
end

@inline _vt_weighted_col_sub(::Tuple{}, ::Tuple{}, _k::Int, acc) = acc
@inline function _vt_weighted_col_sub(
    cs::Tuple,
    fvs::Tuple,
    k::Int,
    acc,
)
    c_s = first(cs)
    next_acc = iszero(c_s) ? acc : muladd(-c_s, @inbounds(first(fvs)[k]), acc)
    return _vt_weighted_col_sub(Base.tail(cs), Base.tail(fvs), k, next_acc)
end

@inline _vt_accum_stage_sums(::Tuple{}, ::Tuple{}, ::Tuple{}, _J_k, _k::Int) = ()
@inline function _vt_accum_stage_sums(
    sums::Tuple,
    ws::Tuple,
    D_fvs::Tuple,
    J_k,
    k::Int,
)
    w_s = first(ws)
    s_next =
        iszero(w_s) ? first(sums) :
        _cs_muladd(J_k, @inbounds(first(D_fvs)[k]), first(sums))
    return (
        s_next,
        _vt_accum_stage_sums(
            Base.tail(sums), Base.tail(ws), Base.tail(D_fvs), J_k, k,
        )...,
    )
end

@inline _vt_stage_alphas(
    ::Tuple{}, ::Tuple{}, _sum_Jρ, ::Type{FT},
) where {FT} = ()
@inline function _vt_stage_alphas(
    sums::Tuple,
    ws::Tuple,
    sum_Jρ,
    ::Type{FT},
) where {FT}
    α_s = iszero(first(ws)) ? _cs_zero(FT) : _cs_div(first(sums), sum_Jρ)
    return (
        α_s,
        _vt_stage_alphas(Base.tail(sums), Base.tail(ws), sum_Jρ, FT)...,
    )
end

@inline _vt_step_stage_jfs(
    ::Tuple{}, ::Tuple{}, ::Tuple{}, ::Tuple{}, _J_k, _ρ_k, _k::Int,
) = ()
@inline function _vt_step_stage_jfs(
    JFs::Tuple,
    ws::Tuple,
    D_fvs::Tuple,
    αs::Tuple,
    J_k,
    ρ_k,
    k::Int,
)
    w_s = first(ws)
    jf_next =
        iszero(w_s) ? first(JFs) :
        _cs_sub_projected(
            first(JFs), J_k, @inbounds(first(D_fvs)[k]), first(αs), ρ_k,
        )
    return (
        jf_next,
        _vt_step_stage_jfs(
            Base.tail(JFs),
            Base.tail(ws),
            Base.tail(D_fvs),
            Base.tail(αs),
            J_k,
            ρ_k,
            k,
        )...,
    )
end

@inline _vt_weighted_jf_sum(::Tuple{}, ::Tuple{}, ::Tuple{}, _f::Int, acc) = acc
@inline function _vt_weighted_jf_sum(
    ws::Tuple,
    JFs::Tuple,
    ê_fvs::Tuple,
    f::Int,
    acc,
)
    w_s = first(ws)
    next_acc =
        iszero(w_s) ? acc :
        muladd(w_s * _cs_val(first(JFs)), @inbounds(first(ê_fvs)[f]), acc)
    return _vt_weighted_jf_sum(
        Base.tail(ws), Base.tail(JFs), Base.tail(ê_fvs), f, next_acc,
    )
end

@inline function (op::_VTEnergyAndDensitySweep{FT, N})(
    ρe_col,
    ρ_col,
    ᶜΦ_col,
    ᶜD_raw_col,
    ᶜJ_col,
    D_stage_cols,
    ê_stage_cols,
) where {FT, N}
    ρe_fv = Fields.field_values(ρe_col)
    ρ_fv = Fields.field_values(ρ_col)
    Φ_fv = Fields.field_values(ᶜΦ_col)
    D_raw_fv = Fields.field_values(ᶜD_raw_col)
    ᶜJ_fv = Fields.field_values(ᶜJ_col)
    D_fvs = unrolled_map(Fields.field_values, D_stage_cols)
    ê_fvs = unrolled_map(Fields.field_values, ê_stage_cols)
    ws = op.weights
    nz = Spaces.nlevels(axes(ρ_col))
    z = zero(FT)

    sum_Jρ = _cs_zero(FT)
    sum_JDs = ntuple(_ -> _cs_zero(FT), Val(N))
    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        sum_Jρ = _cs_muladd(J_k, ρ_fv[k], sum_Jρ)
        D_raw_fv[k] = _vt_weighted_col_sum(ws, D_fvs, k, z)
        sum_JDs = _vt_accum_stage_sums(sum_JDs, ws, D_fvs, J_k, k)
    end

    αs = _vt_stage_alphas(sum_JDs, ws, sum_Jρ, FT)

    JFs = ntuple(_ -> _cs_zero(FT), Val(N))
    JF_χe_bot = z
    Δt = op.Δt
    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        ρ_k = ρ_fv[k]
        JF_χe_top = z
        if k < nz
            JFs = _vt_step_stage_jfs(JFs, ws, D_fvs, αs, J_k, ρ_k, k)
            JF_χe_top = _vt_weighted_jf_sum(ws, JFs, ê_fvs, k + 1, z)
        end
        ρe_fv[k] = muladd(
            Δt / J_k,
            JF_χe_top - JF_χe_bot,
            muladd(-ρ_k, Φ_fv[k], ρe_fv[k]),
        )
        JF_χe_bot = JF_χe_top
    end
end

"""
    _VTDensityAccumSweep{FT, N}

Fused column sweep accumulating `ᶜD_raw = Σ_i w_i T_imp[i].c.ρ` in one pass
when `energy_humidity_upwinding == :none`.
"""
struct _VTDensityAccumSweep{FT, N} <: ColumnSweep
    weights::NTuple{N, FT}
end

@inline function (op::_VTDensityAccumSweep{FT, N})(
    ᶜD_raw_col,
    D_stage_cols,
) where {FT, N}
    D_raw_fv = Fields.field_values(ᶜD_raw_col)
    D_fvs = unrolled_map(Fields.field_values, D_stage_cols)
    ws = op.weights
    nz = Spaces.nlevels(axes(ᶜD_raw_col))
    z = zero(FT)
    @inbounds for k in 1:nz
        D_raw_fv[k] = _vt_weighted_col_sum(ws, D_fvs, k, z)
    end
end

"""
    _VTSubtractWaterSweep{FT, N}

Fused column sweep subtracting `Δt * Σ_i w_i T_imp[i].c.ρχ` from every
centrally advected water field (`ρq_tot` and condensate masses) in one launch.
"""
struct _VTSubtractWaterSweep{FT, N} <: ColumnSweep
    coeffs::NTuple{N, FT}
end

@inline _vt_subtract_water_cols!(
    ::Tuple{},
    ::Tuple{},
    _cs::NTuple{N, FT},
    _nz::Int,
) where {N, FT} = nothing
@inline function _vt_subtract_water_cols!(
    dest_cols::Tuple,
    stage_cols_tuple::Tuple,
    cs::NTuple{N, FT},
    nz::Int,
) where {N, FT}
    dest_fv = Fields.field_values(first(dest_cols))
    src_fvs = unrolled_map(Fields.field_values, first(stage_cols_tuple))
    @inbounds for k in 1:nz
        dest_fv[k] = _vt_weighted_col_sub(cs, src_fvs, k, dest_fv[k])
    end
    return _vt_subtract_water_cols!(
        Base.tail(dest_cols),
        Base.tail(stage_cols_tuple),
        cs,
        nz,
    )
end

@inline function (op::_VTSubtractWaterSweep{FT, N})(
    dest_cols,
    stage_cols_per_field,
) where {FT, N}
    nz = Spaces.nlevels(axes(first(dest_cols)))
    _vt_subtract_water_cols!(dest_cols, stage_cols_per_field, op.coeffs, nz)
end

struct _StageEnergyFluxAccumulator{FX, YV, PV, SB, FB, AC, AI, CJ, FJ, FT}
    ᶠF_χe_accum::FX
    Y::YV
    p::PV
    stage_bufs::SB
    ᶠê_fallback::FB
    ᶜD_dss::AC
    a_imp::AI
    ᶜJ::CJ
    ᶠJ::FJ
    mask::UInt16
    z_ft::FT
end

@inline function (acc::_StageEnergyFluxAccumulator)(i, w_i, T_imp_i)
    w_ft = oftype(acc.z_ft, w_i)
    has_recorded =
        (1 <= i <= length(acc.stage_bufs)) &&
        !iszero(acc.mask & (UInt16(1) << (i - 1)))
    ᶠê_i = has_recorded ? acc.stage_bufs[i] : acc.ᶠê_fallback
    col_op = _StageEnergyFluxColumnAccum(w_ft)
    if iszero(acc.a_imp[i, i]) && do_dss(axes(acc.ᶜD_dss))
        @. acc.ᶜD_dss = T_imp_i.c.ρ
        _weighted_dss_scalar!(acc.ᶜD_dss, acc.p)
        DataLayouts.foreach_column(
            col_op,
            acc.ᶠF_χe_accum,
            acc.ᶜD_dss,
            acc.Y.c.ρ,
            ᶠê_i,
            acc.ᶜJ,
            acc.ᶠJ;
            shmem = Val(:none),
        )
    else
        DataLayouts.foreach_column(
            col_op,
            acc.ᶠF_χe_accum,
            T_imp_i.c.ρ,
            acc.Y.c.ρ,
            ᶠê_i,
            acc.ᶜJ,
            acc.ᶠJ;
            shmem = Val(:none),
        )
    end
end

# Return `true` when a stage with `b_imp[i] != 0` has no entry energy recorded
# in the bit `i` of `mask` (or no buffer `i` among the `n_bufs` stage buffers).
@inline function _needs_stage_entry_fallback(mask::UInt16, n_bufs, integrator_cache)
    b_imp = integrator_cache.tableau.b_imp
    s = CTS.val_to_int(CTS.get_val_S(b_imp))
    @inbounds for i in 1:s
        recorded = (i <= n_bufs) && !iszero(mask & (UInt16(1) << (i - 1)))
        if !iszero(b_imp[i]) && !recorded
            return true
        end
    end
    return false
end

function _reconstruct_pre_transport_energy!(
    Y,
    p,
    Δt,
    integrator_cache,
    ᶜD_dss,
    ᶠF_χe_accum,
)
    FT = typeof(Δt)
    z = zero(FT)
    fill!(ᶠF_χe_accum, CT3(z))
    mask = p.scratch.stage_entry_χ_e_mask[]
    stage_bufs = p.scratch.ᶠstage_entry_χ_e
    ᶠê_fallback = p.scratch.ᶠtemp_scalar
    # Fallback face energy field for the stages without a recorded entry
    # energy, as when `step_vertical_scalar_transport!` is invoked directly on
    # synthetic `T_imp` buffers outside `CTS.step!`.
    if _needs_stage_entry_fallback(mask, length(stage_bufs), integrator_cache)
        _write_stage_entry_χ_e!(ᶠê_fallback, Y, p.core.ᶜΦ)
    end
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    acc = _StageEnergyFluxAccumulator(
        ᶠF_χe_accum,
        Y,
        p,
        stage_bufs,
        ᶠê_fallback,
        ᶜD_dss,
        integrator_cache.tableau.a_imp,
        ᶜJ,
        ᶠJ,
        mask,
        z,
    )
    foreach_b_imp_stage(acc, integrator_cache)
    @. Y.c.ρe_tot =
        Y.c.ρe_tot - Y.c.ρ * p.core.ᶜΦ + Δt * ᶜadvdivᵥ(ᶠF_χe_accum)
    return nothing
end

# ----------------------------------------------------------------------------
# Column M-matrix factorization and metric-aware Zalesak FCT kernels
# ----------------------------------------------------------------------------

# Integer upwinding mode tags (`isbits`).
const _UPW_NONE = Int8(0)
const _UPW_FIRST_ORDER = Int8(1)
const _UPW_VANLEER = Int8(2)
const _UPW_THIRD_ORDER = Int8(3)

@inline _vt_upw_code(::Val{:none}) = _UPW_NONE
@inline _vt_upw_code(::Val{:first_order}) = _UPW_FIRST_ORDER
@inline _vt_upw_code(::Val{:vanleer_limiter}) = _UPW_VANLEER
@inline _vt_upw_code(::Val{:third_order}) = _UPW_THIRD_ORDER
@inline _vt_upw_code(::Val{M}) where {M} =
    error("Unknown vertical transport upwinding mode: :$M")

"""
    _DonorSuperdiagonal(Δt, JF_fv, ᶜinvJ_fv)
    _DonorSubdiagonal(Δt, JF_fv, ᶜinvJ_fv)

Lazy off-diagonals of the implicit donor-cell transport matrix
`M = diag(ρ^{n+1}) + Δt ∂_z^{up}(F̃)`, for `tridiag_factor!` and
`tridiag_solve!`, from the cached extensive face fluxes `JF_fv` and inverse
cell volumes `ᶜinvJ_fv`. Row `k` couples to the cell above through the
downward flux at its top face, `-(Δt / J_k) max(-JF_{k+1}, 0)`, and to the cell
below through the upward flux at its bottom face, `-(Δt / J_k) max(JF_k, 0)`.
"""
struct _DonorSuperdiagonal{FT, A, B}
    Δt::FT
    JF::A
    invJ::B
end
struct _DonorSubdiagonal{FT, A, B}
    Δt::FT
    JF::A
    invJ::B
end
Base.@propagate_inbounds Base.getindex(u::_DonorSuperdiagonal, k::Int) =
    -(u.Δt * u.invJ[k]) * max(-u.JF[k + 1], zero(u.Δt))
# `tridiag_solve!` reads the subdiagonal of row `k` at index `k - 1`.
Base.@propagate_inbounds Base.getindex(l::_DonorSubdiagonal, i::Int) =
    -(l.Δt * l.invJ[i + 1]) * max(l.JF[i + 1], zero(l.Δt))

# Project `ᶜD_raw_col` onto `ᶠF̃_col`, cache face invariants
# `(JF, c_f, Δt * JF * w_C)` and pre-transport density `ρ⁰`, and factor the
# implicit donor-cell M-matrix `M = diag(ρ^{n+1}) + Δt ∂_z^{up}(F̃)` into the
# inverse pivots `inv_u_fv`. Each `J_k`-weighted column sum equals
# `J_k ρ^{n+1}_k > 0`, making `M` a strict nonsingular M-matrix with positive
# pivots.
@inline function _factor_column_invariants!(
    ᶠF̃_col,
    inv_u_fv,
    ρ0_fv,
    ᶜinvJ_fv,
    JF_fv,
    c_fv,
    dt_JF_wC_fv,
    ᶜD_raw_col,
    ᶜρ_new_col,
    ᶜJ_col,
    ᶠJ_col,
    Δt,
)
    FT = typeof(Δt)
    _project_and_integrate_mass_flux_column_j!(
        ᶠF̃_col,
        ᶜD_raw_col,
        ᶜρ_new_col,
        ᶜJ_col,
        ᶠJ_col,
    )
    F_fv = Fields.field_values(ᶠF̃_col)
    ρ_new_fv = Fields.field_values(ᶜρ_new_col)
    ᶜJ_fv = Fields.field_values(ᶜJ_col)
    ᶠJ_fv = Fields.field_values(ᶠJ_col)
    nz = Spaces.nlevels(axes(ᶜρ_new_col))
    z = zero(FT)
    o = one(FT)

    @inbounds begin
        JF_fv[1] = ᶠJ_fv[1] * F_fv[1].u³
        c_fv[1] = z
        dt_JF_wC_fv[1] = z
        M_lo = ᶜJ_fv[1] * ρ_new_fv[1]
        for f in 2:nz
            JF_f = ᶠJ_fv[f] * F_fv[f].u³
            JF_fv[f] = JF_f
            M_hi = ᶜJ_fv[f] * ρ_new_fv[f]
            M_min = max(min(M_lo, M_hi), floatmin(FT))
            c_f = (Δt * abs(JF_f)) / M_min
            c_fv[f] = c_f
            w_C_f = ifelse(c_f > o, inv(c_f), o)
            dt_JF_wC_fv[f] = Δt * JF_f * w_C_f
            M_lo = M_hi
        end
        JF_fv[nz + 1] = ᶠJ_fv[nz + 1] * F_fv[nz + 1].u³
        c_fv[nz + 1] = z
        dt_JF_wC_fv[nz + 1] = z

        JF_bot = JF_fv[1]
        for k in 1:nz
            ρ_new_k = ρ_new_fv[k]
            invJ_k = inv(ᶜJ_fv[k])
            ᶜinvJ_fv[k] = invJ_k
            s_k = Δt * invJ_k
            JF_top = JF_fv[k + 1]
            ρ0_fv[k] = ρ_new_k + s_k * (JF_top - JF_bot)
            # Diagonal of `M`, which `tridiag_factor!` replaces by the inverse
            # pivots.
            inv_u_fv[k] = ρ_new_k + s_k * (max(JF_top, z) + max(-JF_bot, z))
            JF_bot = JF_top
        end
    end
    tridiag_factor!(
        inv_u_fv,
        inv_u_fv,
        _DonorSuperdiagonal(Δt, JF_fv, ᶜinvJ_fv),
        _DonorSubdiagonal(Δt, JF_fv, ᶜinvJ_fv),
        nz,
    )
    return nothing
end

"""
    _solve_donor_transport!(χL_fv, ρχ0_fv, inv_u_fv, JF_fv, ᶜinvJ_fv, Δt, nz)

Solve `M χL = (ρχ)⁰` for the low-order (implicit donor-cell) specific quantity
`χL`, with the inverse pivots `inv_u_fv` of `M` that
`_factor_column_invariants!` cached and the off-diagonals from the cached face
fluxes.
"""
@inline function _solve_donor_transport!(
    χL_fv,
    ρχ0_fv,
    inv_u_fv,
    JF_fv,
    ᶜinvJ_fv,
    Δt,
    nz::Int,
)
    tridiag_solve!(
        χL_fv,
        ρχ0_fv,
        inv_u_fv,
        _DonorSuperdiagonal(Δt, JF_fv, ᶜinvJ_fv),
        _DonorSubdiagonal(Δt, JF_fv, ᶜinvJ_fv),
        nz,
    )
    return nothing
end

@inline function _compute_raw_antidiff_cached!(
    A_fv,
    χL_fv,
    JF_fv,
    dt_JF_wC_fv,
    ᶜJ_fv,
    nz::Int,
)
    FT = eltype(A_fv)
    z = zero(FT)
    @inbounds A_fv[1] = z
    @inbounds for f in 2:nz
        JF_f = JF_fv[f]
        Δχ_f = upwind3_face_increment(JF_f, f, nz, χL_fv, ᶜJ_fv)
        A_fv[f] = dt_JF_wC_fv[f] * Δχ_f
    end
    @inbounds A_fv[nz + 1] = z
    return nothing
end

"""
    _narrow_face_fct_limiter_cached!(
        α_fv, A_fv, χL_fv, ρχ0_fv, ρ0_fv, c_fv, ρ_new_fv, ᶜJ_fv, nz,
        is_specific_χ0, nonneg,
    )

Intersect `α_fv[2:nz]` in place with the Zalesak FCT face limiters of a scalar
whose low-order solution is `χL_fv` and whose pre-transport profile is either
extensive (`ρχ0_fv / ρ0_fv` when `is_specific_χ0 == Val(false)`) or already
specific (`ρχ0_fv` when `is_specific_χ0 == Val(true)`, as for `q_vap⁰`). When
`nonneg == Val(true)`, `χ_min` is clamped to `max(χ_min, 0)` after including
both low-order and sub-Courant pre-transport neighbors, so negative neighbors
cannot open room for antidiffusive fluxes to drive nonnegative cells below zero
beyond round-off (`≥ -O(eps(FT)) * max χ`).
"""
@inline function _narrow_face_fct_limiter_cached!(
    α_fv,
    A_fv,
    χL_fv,
    ρχ0_fv,
    ρ0_fv,
    c_fv,
    ρ_new_fv,
    ᶜJ_fv,
    nz::Int,
    ::Val{is_specific_χ0},
    ::Val{NonNeg},
) where {is_specific_χ0, NonNeg}
    FT = eltype(α_fv)
    z = zero(FT)
    o = one(FT)
    @inbounds begin
        c_bot = c_fv[1]
        A_bot = A_fv[1]
        χL_km = χL_fv[1]
        χL_k = χL_km
        prev_sub1 = false
        χ0_k = z
        χ0_kp = z
        for k in 1:nz
            χL_kp = k < nz ? χL_fv[k + 1] : χL_k
            χ_max = max(χL_km, χL_k, χL_kp)
            χ_min = min(χL_km, χL_k, χL_kp)

            c_top = c_fv[k + 1]
            if max(c_bot, c_top) <= o
                if is_specific_χ0
                    if prev_sub1
                        χ0_km = χ0_k
                        χ0_k = χ0_kp
                        χ0_kp = k < nz ? ρχ0_fv[k + 1] : χ0_k
                    else
                        km = max(1, k - 1)
                        χ0_km = ρχ0_fv[km]
                        χ0_k = k == km ? χ0_km : ρχ0_fv[k]
                        χ0_kp = k < nz ? ρχ0_fv[k + 1] : χ0_k
                        prev_sub1 = true
                    end
                else
                    if prev_sub1
                        χ0_km = χ0_k
                        χ0_k = χ0_kp
                        χ0_kp = k < nz ? (ρχ0_fv[k + 1] / ρ0_fv[k + 1]) : χ0_k
                    else
                        km = max(1, k - 1)
                        χ0_km = ρχ0_fv[km] / ρ0_fv[km]
                        χ0_k = k == km ? χ0_km : (ρχ0_fv[k] / ρ0_fv[k])
                        χ0_kp = k < nz ? (ρχ0_fv[k + 1] / ρ0_fv[k + 1]) : χ0_k
                        prev_sub1 = true
                    end
                end
                χ_max = max(χ_max, χ0_km, χ0_k, χ0_kp)
                χ_min = min(χ_min, χ0_km, χ0_k, χ0_kp)
            else
                prev_sub1 = false
            end

            if NonNeg
                χ_min = max(χ_min, z)
            end

            M_k = ᶜJ_fv[k] * ρ_new_fv[k]
            Q_plus = M_k * max(z, χ_max - χL_k)
            Q_minus = M_k * max(z, χL_k - χ_min)

            A_top = A_fv[k + 1]
            P_plus = max(z, A_bot) - min(z, A_top)
            P_minus = max(z, A_top) - min(z, A_bot)

            R_plus = zalesak_ratio(P_plus, Q_plus)
            R_minus = zalesak_ratio(P_minus, Q_minus)

            if k >= 2
                R_for_bot = ifelse(A_bot >= z, R_plus, R_minus)
                α_fv[k] = min(α_fv[k], R_for_bot)
            end
            if k <= nz - 1
                R_for_top = ifelse(A_top >= z, R_minus, R_plus)
                α_fv[k + 1] = min(α_fv[k + 1], R_for_top)
            end

            χL_km = χL_k
            χL_k = χL_kp
            c_bot = c_top
            A_bot = A_top
        end
    end
    return nothing
end

@inline function _apply_limited_antidiff_update_cached!(
    ρχ_fv,
    χL_fv,
    A_fv,
    α_fv,
    ρ_new_fv,
    ᶜinvJ_fv,
    nz::Int,
)
    @inbounds begin
        α_bot = α_fv[1]
        A_bot = A_fv[1]
        for k in 1:nz
            α_top = α_fv[k + 1]
            A_top = A_fv[k + 1]
            flux_diff = muladd(α_bot, A_bot, -α_top * A_top)
            ρχ_fv[k] = muladd(ρ_new_fv[k], χL_fv[k], flux_diff * ᶜinvJ_fv[k])
            α_bot = α_top
            A_bot = A_top
        end
    end
    return nothing
end

@inline function _apply_unlimited_antidiff_update_cached!(
    ρχ_fv,
    χL_fv,
    A_fv,
    ρ_new_fv,
    ᶜinvJ_fv,
    nz::Int,
)
    @inbounds begin
        A_bot = A_fv[1]
        for k in 1:nz
            A_top = A_fv[k + 1]
            flux_diff = A_bot - A_top
            ρχ_fv[k] = muladd(ρ_new_fv[k], χL_fv[k], flux_diff * ᶜinvJ_fv[k])
            A_bot = A_top
        end
    end
    return nothing
end

@inline function _transport_single_scalar_cached!(
    ρχ_fv,
    χL_fv,
    A_fv,
    α_fv,
    inv_u_fv,
    JF_fv,
    dt_JF_wC_fv,
    ρ0_fv,
    c_fv,
    ρ_new_fv,
    ᶜJ_fv,
    ᶜinvJ_fv,
    Δt,
    nz::Int,
    ::Val{C},
) where {C}
    FT = typeof(Δt)
    if C == _UPW_NONE
        # Central reconstruction `-Δt ᶜadvdivᵥ(ᶠF̃ * ᶠinterp(χ⁰))` on `(ρχ)⁰`,
        # preserving `χ ≡ 1` to round-off when
        # `ρ⁰ = ρ^{n+1} + Δt ᶜadvdivᵥ(ᶠF̃)`.
        z = zero(FT)
        @inbounds if nz >= 1
            F_bot = z
            χ0_lo = ρχ_fv[1] / ρ0_fv[1]
            for f in 2:nz
                χ0_hi = ρχ_fv[f] / ρ0_fv[f]
                F_top = Δt * JF_fv[f] * FT(0.5) * (χ0_lo + χ0_hi)
                ρχ_fv[f - 1] = ρχ_fv[f - 1] - (F_top - F_bot) * ᶜinvJ_fv[f - 1]
                F_bot = F_top
                χ0_lo = χ0_hi
            end
            ρχ_fv[nz] = ρχ_fv[nz] - (z - F_bot) * ᶜinvJ_fv[nz]
        end
        return nothing
    end

    _solve_donor_transport!(χL_fv, ρχ_fv, inv_u_fv, JF_fv, ᶜinvJ_fv, Δt, nz)

    if C == _UPW_FIRST_ORDER || nz < 2
        @inbounds for k in 1:nz
            ρχ_fv[k] = ρ_new_fv[k] * χL_fv[k]
        end
        return nothing
    end

    _compute_raw_antidiff_cached!(A_fv, χL_fv, JF_fv, dt_JF_wC_fv, ᶜJ_fv, nz)

    if C == _UPW_THIRD_ORDER
        _apply_unlimited_antidiff_update_cached!(
            ρχ_fv,
            χL_fv,
            A_fv,
            ρ_new_fv,
            ᶜinvJ_fv,
            nz,
        )
        return nothing
    end

    o = one(FT)
    @inbounds for f in 1:(nz + 1)
        α_fv[f] = o
    end
    # Every scalar reaching `_UPW_VANLEER` here (`ρtke`, number/rime species,
    # and passive tracers) is a nonnegative concentration.
    _narrow_face_fct_limiter_cached!(
        α_fv,
        A_fv,
        χL_fv,
        ρχ_fv,
        ρ0_fv,
        c_fv,
        ρ_new_fv,
        ᶜJ_fv,
        nz,
        Val(false),
        Val(true),
    )
    _apply_limited_antidiff_update_cached!(
        ρχ_fv,
        χL_fv,
        A_fv,
        α_fv,
        ρ_new_fv,
        ᶜinvJ_fv,
        nz,
    )
    return nothing
end

"""
    _unpack_vt_yc(Y)

Unpack composite center state `Y.c` into leaf scalar `Field`s and homogeneous
tuples of leaf `Field`s (`()` when a moisture, condensate, or TKE group is
absent, as under `DryModel`) so `DataLayouts.foreach_column` kernel arguments
stay flat and within GPU tuple-specialization limits on warped grids.
"""
@inline function _unpack_vt_yc(Y)
    Yc = Y.c
    cond_names = sedimenting_mass_names(Y)
    indiv_names = unrolled_filter(
        n -> !(n in gs_sedimenting_mass_candidates),
        sedimenting_tracer_names(Y),
    )
    passive_names = passive_gs_tracer_names(Y)
    return (;
        ρ = Yc.ρ,
        ρe_tot = Yc.ρe_tot,
        ρq_tot = MatrixFields.has_field(Yc, @name(ρq_tot)) ? Yc.ρq_tot : (),
        cond = unrolled_map(n -> MatrixFields.get_field(Yc, n), cond_names),
        indiv = unrolled_map(n -> MatrixFields.get_field(Yc, n), indiv_names),
        passive = unrolled_map(n -> MatrixFields.get_field(Yc, n), passive_names),
        ρtke = MatrixFields.has_field(Yc, @name(ρtke)) ? Yc.ρtke : (),
    )
end

@inline _vt_pass1_cond!(
    ::Tuple{},
    ::Tuple{},
    ::Tuple{},
    _α_fv,
    _inv_u_fv,
    _JF_fv,
    _dt_JF_wC_fv,
    _ρ0_fv,
    _c_fv,
    _ρ_new_fv,
    _ᶜJ_fv,
    _ᶜinvJ_fv,
    _q_vap_L_fv,
    _q_vap_0_fv,
    _Δt,
    _nz::Int,
    _has_q_tot::Bool,
) = nothing

@inline function _vt_pass1_cond!(
    cond_cols::Tuple,
    χL_cond_cols::Tuple,
    A_cond_cols::Tuple,
    α_fv,
    inv_u_fv,
    JF_fv,
    dt_JF_wC_fv,
    ρ0_fv,
    c_fv,
    ρ_new_fv,
    ᶜJ_fv,
    ᶜinvJ_fv,
    q_vap_L_fv,
    q_vap_0_fv,
    Δt,
    nz::Int,
    has_q_tot::Bool,
)
    ρqc_fv = Fields.field_values(first(cond_cols))
    χL_c_fv = first(χL_cond_cols)
    A_c_fv = first(A_cond_cols)

    _solve_donor_transport!(χL_c_fv, ρqc_fv, inv_u_fv, JF_fv, ᶜinvJ_fv, Δt, nz)
    _compute_raw_antidiff_cached!(
        A_c_fv,
        χL_c_fv,
        JF_fv,
        dt_JF_wC_fv,
        ᶜJ_fv,
        nz,
    )
    _narrow_face_fct_limiter_cached!(
        α_fv,
        A_c_fv,
        χL_c_fv,
        ρqc_fv,
        ρ0_fv,
        c_fv,
        ρ_new_fv,
        ᶜJ_fv,
        nz,
        Val(false),
        Val(true),
    )
    if has_q_tot
        @inbounds for k in 1:nz
            q_vap_L_fv[k] -= χL_c_fv[k]
            q_vap_0_fv[k] -= ρqc_fv[k]
        end
    end
    return _vt_pass1_cond!(
        Base.tail(cond_cols),
        Base.tail(χL_cond_cols),
        Base.tail(A_cond_cols),
        α_fv,
        inv_u_fv,
        JF_fv,
        dt_JF_wC_fv,
        ρ0_fv,
        c_fv,
        ρ_new_fv,
        ᶜJ_fv,
        ᶜinvJ_fv,
        q_vap_L_fv,
        q_vap_0_fv,
        Δt,
        nz,
        has_q_tot,
    )
end

@inline _vt_pass2_cond!(
    ::Tuple{},
    ::Tuple{},
    ::Tuple{},
    _α_fv,
    _ρ_new_fv,
    _ᶜinvJ_fv,
    _nz::Int,
) = nothing

@inline function _vt_pass2_cond!(
    cond_cols::Tuple,
    χL_cond_cols::Tuple,
    A_cond_cols::Tuple,
    α_fv,
    ρ_new_fv,
    ᶜinvJ_fv,
    nz::Int,
)
    ρqc_fv = Fields.field_values(first(cond_cols))
    χL_c_fv = first(χL_cond_cols)
    A_c_fv = first(A_cond_cols)
    _apply_limited_antidiff_update_cached!(
        ρqc_fv,
        χL_c_fv,
        A_c_fv,
        α_fv,
        ρ_new_fv,
        ᶜinvJ_fv,
        nz,
    )
    return _vt_pass2_cond!(
        Base.tail(cond_cols),
        Base.tail(χL_cond_cols),
        Base.tail(A_cond_cols),
        α_fv,
        ρ_new_fv,
        ᶜinvJ_fv,
        nz,
    )
end

"""
    _VTGmThermoSweep{FT, C, SaveInvariants}

Column sweep of the vertical scalar transport that projects `ᶜD_raw`,
integrates `ᶠF̃`, factors the transport matrix in thread-local column buffers,
advances the grid-mean `(ρχ_e, ρq_tot, cond)` with the static upwinding code `C`
(`_vt_upw_code`), and advances `ρtke` in the same column pass. When
`SaveInvariants` is `true`, the factored invariants are also written to
`inv_cols` for follow-on number, rime, or passive-tracer sweeps.

# Fields

  - `Δt`: realized step [s]
"""
struct _VTGmThermoSweep{FT, C, SaveInvariants} <: ColumnSweep
    Δt::FT
end

@inline function (op::_VTGmThermoSweep{FT, C, SaveInvariants})(
    ρ_col,
    ρe_col,
    ρqt_col,
    cond_cols,
    ρtke_col,
    geom_cols,
    ᶜΦ_col,
    ᶜD_raw_col,
    ᶠF̃_col,
    inv_cols,
) where {FT, C, SaveInvariants}
    Δt = op.Δt
    ᶜJ_col, ᶠJ_col = geom_cols
    g_ρ_new = Fields.field_values(ρ_col)
    g_ᶜJ = Fields.field_values(ᶜJ_col)
    nz = Spaces.nlevels(axes(ρ_col))

    inv_u_fv = _col_local_buf(FT, g_ρ_new)
    ρ0_fv = _col_local_buf(FT, g_ρ_new)
    ᶜinvJ_fv = _col_local_buf(FT, g_ρ_new)
    ρ_new_fv = _col_local_buf(FT, g_ρ_new)
    ᶜJ_fv = _col_local_buf(FT, g_ρ_new)
    JF_fv = _face_local_buf(FT, g_ρ_new)
    c_fv = _face_local_buf(FT, g_ρ_new)
    dt_JF_wC_fv = _face_local_buf(FT, g_ρ_new)

    @inbounds for k in 1:nz
        ρ_new_fv[k] = g_ρ_new[k]
        ᶜJ_fv[k] = g_ᶜJ[k]
    end

    _factor_column_invariants!(
        ᶠF̃_col,
        inv_u_fv,
        ρ0_fv,
        ᶜinvJ_fv,
        JF_fv,
        c_fv,
        dt_JF_wC_fv,
        ᶜD_raw_col,
        ρ_col,
        ᶜJ_col,
        ᶠJ_col,
        Δt,
    )

    if SaveInvariants
        ᶜinv_u_col, ᶜρ0_col, ᶜinvJ_col, ᶠJF_col, ᶠc_col, ᶠdt_JF_wC_col =
            inv_cols
        g_inv_u = Fields.field_values(ᶜinv_u_col)
        g_ρ0 = Fields.field_values(ᶜρ0_col)
        g_invJ = Fields.field_values(ᶜinvJ_col)
        g_JF = Fields.field_values(ᶠJF_col)
        g_c = Fields.field_values(ᶠc_col)
        g_dt_JF_wC = Fields.field_values(ᶠdt_JF_wC_col)
        @inbounds for k in 1:nz
            g_inv_u[k] = inv_u_fv[k]
            g_ρ0[k] = ρ0_fv[k]
            g_invJ[k] = ᶜinvJ_fv[k]
        end
        @inbounds for f in 1:(nz + 1)
            g_JF[f] = JF_fv[f]
            g_c[f] = c_fv[f]
            g_dt_JF_wC[f] = dt_JF_wC_fv[f]
        end
    end

    has_q_tot = !(ρqt_col isa Tuple{})
    has_cond = !isempty(cond_cols)
    has_tke = !(ρtke_col isa Tuple{})

    α_fv = _face_local_buf(FT, g_ρ_new)
    A_tmp_fv = _face_local_buf(FT, g_ρ_new)
    χL_e_fv = _col_local_buf(FT, g_ρ_new)

    if C != _UPW_NONE
        ρe_fv = Fields.field_values(ρe_col)
        Φ_grav_fv = Fields.field_values(ᶜΦ_col)

        if C == _UPW_FIRST_ORDER || C == _UPW_THIRD_ORDER || nz < 2
            mode =
                C == _UPW_THIRD_ORDER ? Val(_UPW_THIRD_ORDER) :
                Val(_UPW_FIRST_ORDER)
            _transport_single_scalar_cached!(
                ρe_fv,
                χL_e_fv,
                A_tmp_fv,
                α_fv,
                inv_u_fv,
                JF_fv,
                dt_JF_wC_fv,
                ρ0_fv,
                c_fv,
                ρ_new_fv,
                ᶜJ_fv,
                ᶜinvJ_fv,
                Δt,
                nz,
                mode,
            )
            @inbounds for k in 1:nz
                ρe_fv[k] = muladd(ρ_new_fv[k], Φ_grav_fv[k], ρe_fv[k])
            end
            if has_q_tot
                _transport_single_scalar_cached!(
                    Fields.field_values(ρqt_col),
                    χL_e_fv,
                    A_tmp_fv,
                    α_fv,
                    inv_u_fv,
                    JF_fv,
                    dt_JF_wC_fv,
                    ρ0_fv,
                    c_fv,
                    ρ_new_fv,
                    ᶜJ_fv,
                    ᶜinvJ_fv,
                    Δt,
                    nz,
                    mode,
                )
            end
            _vt_extensive_tuple!(
                cond_cols,
                χL_e_fv,
                A_tmp_fv,
                α_fv,
                inv_u_fv,
                JF_fv,
                dt_JF_wC_fv,
                ρ0_fv,
                c_fv,
                ρ_new_fv,
                ᶜJ_fv,
                ᶜinvJ_fv,
                Δt,
                nz,
                mode,
            )
        else
            # `_UPW_VANLEER`: cache `(χL, A)` per species in thread-local
            # buffers in pass 1 while narrowing `α_fv` across `{χ_e, q_tot,
            # q_c, q_vap}`, then apply in pass 2.
            A_e_fv = _face_local_buf(FT, g_ρ_new)
            χL_qt_fv = _col_local_buf(FT, g_ρ_new)
            A_qt_fv = _face_local_buf(FT, g_ρ_new)
            q_vap_L_fv = _col_local_buf(FT, g_ρ_new)
            q_vap_0_fv = _col_local_buf(FT, g_ρ_new)
            N_cond = length(cond_cols)
            ᶜχL_cond_cols = ntuple(_ -> _col_local_buf(FT, g_ρ_new), Val(N_cond))
            ᶠA_cond_cols = ntuple(_ -> _face_local_buf(FT, g_ρ_new), Val(N_cond))

            o = one(FT)
            @inbounds for f in 1:(nz + 1)
                α_fv[f] = o
            end

            _solve_donor_transport!(
                χL_e_fv,
                ρe_fv,
                inv_u_fv,
                JF_fv,
                ᶜinvJ_fv,
                Δt,
                nz,
            )
            _compute_raw_antidiff_cached!(
                A_e_fv,
                χL_e_fv,
                JF_fv,
                dt_JF_wC_fv,
                ᶜJ_fv,
                nz,
            )
            _narrow_face_fct_limiter_cached!(
                α_fv,
                A_e_fv,
                χL_e_fv,
                ρe_fv,
                ρ0_fv,
                c_fv,
                ρ_new_fv,
                ᶜJ_fv,
                nz,
                Val(false),
                Val(false),
            )

            if has_q_tot
                ρqt_fv = Fields.field_values(ρqt_col)
                _solve_donor_transport!(
                    χL_qt_fv,
                    ρqt_fv,
                    inv_u_fv,
                    JF_fv,
                    ᶜinvJ_fv,
                    Δt,
                    nz,
                )
                _compute_raw_antidiff_cached!(
                    A_qt_fv,
                    χL_qt_fv,
                    JF_fv,
                    dt_JF_wC_fv,
                    ᶜJ_fv,
                    nz,
                )
                _narrow_face_fct_limiter_cached!(
                    α_fv,
                    A_qt_fv,
                    χL_qt_fv,
                    ρqt_fv,
                    ρ0_fv,
                    c_fv,
                    ρ_new_fv,
                    ᶜJ_fv,
                    nz,
                    Val(false),
                    Val(true),
                )
                if has_cond
                    @inbounds for k in 1:nz
                        q_vap_L_fv[k] = χL_qt_fv[k]
                        q_vap_0_fv[k] = ρqt_fv[k]
                    end
                end
            end

            if has_cond
                _vt_pass1_cond!(
                    cond_cols,
                    ᶜχL_cond_cols,
                    ᶠA_cond_cols,
                    α_fv,
                    inv_u_fv,
                    JF_fv,
                    dt_JF_wC_fv,
                    ρ0_fv,
                    c_fv,
                    ρ_new_fv,
                    ᶜJ_fv,
                    ᶜinvJ_fv,
                    q_vap_L_fv,
                    q_vap_0_fv,
                    Δt,
                    nz,
                    has_q_tot,
                )
                if has_q_tot
                    @inbounds for k in 1:nz
                        q_vap_0_fv[k] /= ρ0_fv[k]
                    end
                    _compute_raw_antidiff_cached!(
                        A_tmp_fv,
                        q_vap_L_fv,
                        JF_fv,
                        dt_JF_wC_fv,
                        ᶜJ_fv,
                        nz,
                    )
                    _narrow_face_fct_limiter_cached!(
                        α_fv,
                        A_tmp_fv,
                        q_vap_L_fv,
                        q_vap_0_fv,
                        ρ0_fv,
                        c_fv,
                        ρ_new_fv,
                        ᶜJ_fv,
                        nz,
                        Val(true),
                        Val(true),
                    )
                end
            end

            # Pass 2: apply the shared face limiter `α_fv` to cached `(χL, A)`.
            _apply_limited_antidiff_update_cached!(
                ρe_fv,
                χL_e_fv,
                A_e_fv,
                α_fv,
                ρ_new_fv,
                ᶜinvJ_fv,
                nz,
            )
            @inbounds for k in 1:nz
                ρe_fv[k] = muladd(ρ_new_fv[k], Φ_grav_fv[k], ρe_fv[k])
            end

            if has_q_tot
                _apply_limited_antidiff_update_cached!(
                    Fields.field_values(ρqt_col),
                    χL_qt_fv,
                    A_qt_fv,
                    α_fv,
                    ρ_new_fv,
                    ᶜinvJ_fv,
                    nz,
                )
            end

            if has_cond
                _vt_pass2_cond!(
                    cond_cols,
                    ᶜχL_cond_cols,
                    ᶠA_cond_cols,
                    α_fv,
                    ρ_new_fv,
                    ᶜinvJ_fv,
                    nz,
                )
            end
        end
    end

    if has_tke
        tke_mode =
            C == _UPW_FIRST_ORDER ? Val(_UPW_FIRST_ORDER) : Val(_UPW_VANLEER)
        _transport_single_scalar_cached!(
            Fields.field_values(ρtke_col),
            χL_e_fv,
            A_tmp_fv,
            α_fv,
            inv_u_fv,
            JF_fv,
            dt_JF_wC_fv,
            ρ0_fv,
            c_fv,
            ρ_new_fv,
            ᶜJ_fv,
            ᶜinvJ_fv,
            Δt,
            nz,
            tke_mode,
        )
    end
end

"""
    _VTExtensiveBatchSweep{FT, C1, C2}

Column sweep of the vertical scalar transport that advances up to two tuples of
extensive scalars (number/rime species with upwinding code `C1` and passive
tracers with code `C2`, passing `()` for an unused group) in one launch,
reusing the cached face invariants and factored transport matrix.

# Fields

  - `Δt`: realized step [s]
"""
struct _VTExtensiveBatchSweep{FT, C1, C2} <: ColumnSweep
    Δt::FT
end

@inline _vt_extensive_tuple!(
    ::Tuple{},
    _χL_fv,
    _A_fv,
    _α_fv,
    _inv_u_fv,
    _JF_fv,
    _dt_JF_wC_fv,
    _ρ0_fv,
    _c_fv,
    _ρ_new_fv,
    _ᶜJ_fv,
    _ᶜinvJ_fv,
    _Δt,
    _nz::Int,
    ::Val{C},
) where {C} = nothing

@inline function _vt_extensive_tuple!(
    ρs_cols::Tuple,
    χL_fv,
    A_fv,
    α_fv,
    inv_u_fv,
    JF_fv,
    dt_JF_wC_fv,
    ρ0_fv,
    c_fv,
    ρ_new_fv,
    ᶜJ_fv,
    ᶜinvJ_fv,
    Δt,
    nz::Int,
    mode::Val{C},
) where {C}
    _transport_single_scalar_cached!(
        Fields.field_values(first(ρs_cols)),
        χL_fv,
        A_fv,
        α_fv,
        inv_u_fv,
        JF_fv,
        dt_JF_wC_fv,
        ρ0_fv,
        c_fv,
        ρ_new_fv,
        ᶜJ_fv,
        ᶜinvJ_fv,
        Δt,
        nz,
        mode,
    )
    return _vt_extensive_tuple!(
        Base.tail(ρs_cols),
        χL_fv,
        A_fv,
        α_fv,
        inv_u_fv,
        JF_fv,
        dt_JF_wC_fv,
        ρ0_fv,
        c_fv,
        ρ_new_fv,
        ᶜJ_fv,
        ᶜinvJ_fv,
        Δt,
        nz,
        mode,
    )
end

@inline function (op::_VTExtensiveBatchSweep{FT, C1, C2})(
    fields1_cols,
    fields2_cols,
    ρ_col,
    geom_cols,
    inv_cols,
) where {FT, C1, C2}
    ᶜJ_col, _ᶠJ_col = geom_cols
    ᶜinv_u_col, ᶜρ0_col, ᶜinvJ_col, ᶠJF_col, ᶠc_col, ᶠdt_JF_wC_col = inv_cols
    ρ_new_fv = Fields.field_values(ρ_col)
    χL_fv = _col_local_buf(FT, ρ_new_fv)
    A_fv = _face_local_buf(FT, ρ_new_fv)
    α_fv = _face_local_buf(FT, ρ_new_fv)
    inv_u_fv = Fields.field_values(ᶜinv_u_col)
    JF_fv = Fields.field_values(ᶠJF_col)
    dt_JF_wC_fv = Fields.field_values(ᶠdt_JF_wC_col)
    ρ0_fv = Fields.field_values(ᶜρ0_col)
    c_fv = Fields.field_values(ᶠc_col)
    ᶜJ_fv = Fields.field_values(ᶜJ_col)
    ᶜinvJ_fv = Fields.field_values(ᶜinvJ_col)
    nz = Spaces.nlevels(axes(ρ_col))
    _vt_extensive_tuple!(
        fields1_cols,
        χL_fv,
        A_fv,
        α_fv,
        inv_u_fv,
        JF_fv,
        dt_JF_wC_fv,
        ρ0_fv,
        c_fv,
        ρ_new_fv,
        ᶜJ_fv,
        ᶜinvJ_fv,
        op.Δt,
        nz,
        Val(C1),
    )
    _vt_extensive_tuple!(
        fields2_cols,
        χL_fv,
        A_fv,
        α_fv,
        inv_u_fv,
        JF_fv,
        dt_JF_wC_fv,
        ρ0_fv,
        c_fv,
        ρ_new_fv,
        ᶜJ_fv,
        ᶜinvJ_fv,
        op.Δt,
        nz,
        Val(C2),
    )
end

# Launch `_VTExtensiveBatchSweep` in chunks of at most 8 fields so arbitrarily
# large passive-tracer sets remain well below CUDA's 4 KiB parameter limit.
@inline _launch_vt_extensive_batches!(
    ::Tuple{},
    _sweep,
    _ρ,
    _geom,
    _invariants,
) = nothing

@inline function _launch_vt_extensive_batches!(
    fields::NTuple{M, Any},
    sweep,
    ρ,
    geom,
    invariants,
) where {M}
    if M <= 8
        DataLayouts.foreach_column(
            sweep,
            fields,
            (),
            ρ,
            geom,
            invariants;
            shmem = Val(:none),
        )
    else
        head = ntuple(i -> fields[i], Val(8))
        tail = ntuple(i -> fields[i + 8], Val(M - 8))
        DataLayouts.foreach_column(
            sweep,
            head,
            (),
            ρ,
            geom,
            invariants;
            shmem = Val(:none),
        )
        _launch_vt_extensive_batches!(tail, sweep, ρ, geom, invariants)
    end
    return nothing
end

"""
    step_vertical_scalar_transport!(Y, p, Δt[, integrator_cache])
    step_vertical_scalar_transport!(Y, p, t, Δt, integrator_cache)

Execute post-ARK DSS-consistent mass-flux reconstruction and vertical scalar
transport over the realized step `Δt` [s], mutating `Y.c` in place, writing the
resolved vertical mass flux `ᶠF̃` into `p.scratch.ᶠF̃`, and returning
`p.scratch.ᶠF̃`. When `integrator_cache` carries no implicit stage tendencies,
returns `p.scratch.ᶠF̃` immediately without modifying `Y.c` or `p.scratch.ᶠF̃`.

Steps:

 1. Accumulate `D_raw = Σ_i b_imp[i] T_imp[i].c.ρ` across all non-zero `b_imp`
    stages (including explicit-diagonal `dtγ == 0` stages), applying
    `weighted_dss!` on spectral-element grids only when the tableau has an
    explicit-diagonal stage with `b_imp[i] != 0` (implicit-diagonal `T_imp[i]`
    buffers are already continuous across element boundaries).
 2. When `energy_humidity_upwinding != :none`, recover pre-transport extensive
    scalars `(ρχ)⁰` by subtracting `Δt * Σ_i b_imp[i] T_imp[i].c.ρχ` for
    scalars advected centrally in `T_imp` (`ρq_tot` and condensate mass
    tracers), and recover
    `(ρχ_e)⁰ = (ρe_tot)^{n+1} - ρ^{n+1} Φ + Δt ᶜadvdivᵥ(Σ_i b_imp[i] ᶠF̃_i ê_i)`
    from the stage-paired face energies `ê_i` and mass-projected stage fluxes
    `ᶠF̃_i`.
 3. Mass-project `D` against `ρ^{n+1}`, integrate `ᶠF̃` (`ᶜadvdivᵥ(ᶠF̃) = -D` with
    zero boundary fluxes), and factor the tridiagonal M-matrix
    `diag(ρ^{n+1}) + Δt ∂_z^{up}(F̃)` and face Courant invariants once per
    column. Advance `{χ_e, q_tot, q_lcl, q_icl, q_rai, q_sno}` according to
    `energy_humidity_upwinding`: under `:vanleer_limiter`, apply monotone
    Zalesak FCT with a shared face factor (including `q_vap = q_tot - Σ q_c` in
    the bounds); under `:first_order` or `:third_order`, apply the donor-cell
    or unlimited third-order update per scalar; under `:none`, keep the central
    implicit transport from the wave core. Reconstruct
    `(ρe_tot)^{n+1} = ρ^{n+1} χ_e^{n+1} + ρ^{n+1} Φ`, advance `ρtke` in the
    same column sweep, and advance all active number concentrations, rime
    species, and passive tracers (under `tracer_upwinding`) reusing the cached
    column invariants.
 4. For `PrognosticEDMFX`, `sgsʲs` stays unchanged here and advances under
    `u₃ʲ` in `column_physics_step.jl`.
"""
function step_vertical_scalar_transport!(
    Y,
    p,
    Δt,
    integrator_cache = post_step_integrator_cache(p),
)
    !isnothing(integrator_cache) || error(
        "step_vertical_scalar_transport! requires a bound integrator_cache",
    )
    has_implicit_stage_tendencies(integrator_cache) || return p.scratch.ᶠF̃

    FT = Spaces.undertype(axes(Y.c))
    Δt_ft = FT(Δt)
    eh_upw = p.atmos.numerics.energy_humidity_upwinding
    tr_upw = p.atmos.numerics.tracer_upwinding
    eh_code = _vt_upw_code(eh_upw)
    tr_code = _vt_upw_code(tr_upw)

    cond_names = sedimenting_mass_names(Y)
    ᶜaccum = p.scratch.ᶜtemp_scalar_2
    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶠlg = Fields.local_geometry_field(Y.f)
    geom = (ᶜlg.J, ᶠlg.J)

    b_imp = integrator_cache.tableau.b_imp
    T_imp = integrator_cache.T_imp
    stage_inds = _vt_stage_indices(T_imp, CTS.get_val_S(b_imp))
    can_fuse_stages =
        !isnothing(stage_inds) &&
        !isempty(stage_inds) &&
        !(_has_explicit_b_imp_stage(integrator_cache) && do_dss(axes(Y.c)))

    # Recover `(ρχ)⁰` and `(ρχ_e)⁰` in `Y.c`, and accumulate `ᶜD_raw` into
    # `p.scratch.ᶜtemp_scalar_2` for the column sweep.
    if can_fuse_stages
        N_st = length(stage_inds)
        ws = ntuple(s -> FT(b_imp[stage_inds[s]]), Val(N_st))
        D_stages = ntuple(s -> T_imp[stage_inds[s]].c.ρ, Val(N_st))
        if eh_code != _UPW_NONE
            has_qt = MatrixFields.has_field(Y.c, @name(ρq_tot))
            water_names =
                has_qt ? (@name(ρq_tot), cond_names...) : cond_names
            if !isempty(water_names)
                cs = ntuple(s -> Δt_ft * ws[s], Val(N_st))
                dest_water =
                    unrolled_map(n -> MatrixFields.get_field(Y.c, n), water_names)
                src_water = unrolled_map(water_names) do n
                    ntuple(
                        s -> MatrixFields.get_field(T_imp[stage_inds[s]].c, n),
                        Val(N_st),
                    )
                end
                DataLayouts.foreach_column(
                    _VTSubtractWaterSweep{FT, N_st}(cs),
                    dest_water,
                    src_water;
                    shmem = Val(:none),
                )
            end
            mask = p.scratch.stage_entry_χ_e_mask[]
            stage_bufs = p.scratch.ᶠstage_entry_χ_e
            ᶠê_fallback = p.scratch.ᶠtemp_scalar
            if _needs_stage_entry_fallback(
                mask,
                length(stage_bufs),
                integrator_cache,
            )
                _write_stage_entry_χ_e!(ᶠê_fallback, Y, p.core.ᶜΦ)
            end
            ê_stages = ntuple(Val(N_st)) do s
                idx = stage_inds[s]
                has_rec =
                    (1 <= idx <= length(stage_bufs)) &&
                    !iszero(mask & (UInt16(1) << (idx - 1)))
                has_rec ? stage_bufs[idx] : ᶠê_fallback
            end
            DataLayouts.foreach_column(
                _VTEnergyAndDensitySweep{FT, N_st}(Δt_ft, ws),
                Y.c.ρe_tot,
                Y.c.ρ,
                p.core.ᶜΦ,
                ᶜaccum,
                ᶜlg.J,
                D_stages,
                ê_stages;
                shmem = Val(:none),
            )
        else
            DataLayouts.foreach_column(
                _VTDensityAccumSweep{FT, N_st}(ws),
                ᶜaccum,
                D_stages;
                shmem = Val(:none),
            )
        end
        p.scratch.stage_entry_χ_e_mask[] = UInt16(0)
    else
        if eh_code != _UPW_NONE
            if MatrixFields.has_field(Y.c, @name(ρq_tot))
                _subtract_stage_tendency!(
                    Y.c.ρq_tot,
                    p,
                    Δt_ft,
                    integrator_cache,
                    @name(ρq_tot),
                    ᶜaccum,
                )
            end
            unrolled_foreach(cond_names) do cname
                ᶜρqc = MatrixFields.get_field(Y.c, cname)
                _subtract_stage_tendency!(
                    ᶜρqc,
                    p,
                    Δt_ft,
                    integrator_cache,
                    cname,
                    ᶜaccum,
                )
            end
            _reconstruct_pre_transport_energy!(
                Y,
                p,
                Δt_ft,
                integrator_cache,
                ᶜaccum,
                p.scratch.ᶠtemp_CT3,
            )
        end
        p.scratch.stage_entry_χ_e_mask[] = UInt16(0)
        _accumulate_stage_tendency!(ᶜaccum, p, integrator_cache, @name(ρ))
    end

    ᶜD_raw = ᶜaccum
    unp = _unpack_vt_yc(Y)

    ᶠF̃ = p.scratch.ᶠF̃
    has_extra = !isempty(unp.indiv) || !isempty(unp.passive)
    if has_extra
        ᶠu_inv = p.scratch.ᶠtemp_UVW
        ᶜm_cache = p.scratch.ᶜtemp_UVWxUVW
        invariants = (
            p.scratch.ᶜtemp_scalar,
            p.scratch.ᶜtemp_scalar_6,
            ᶜm_cache.components.data.:7,
            ᶠu_inv.components.data.:1,
            ᶠu_inv.components.data.:2,
            ᶠu_inv.components.data.:3,
        )
        DataLayouts.foreach_column(
            _VTGmThermoSweep{FT, eh_code, true}(Δt_ft),
            unp.ρ,
            unp.ρe_tot,
            unp.ρq_tot,
            unp.cond,
            unp.ρtke,
            geom,
            p.core.ᶜΦ,
            ᶜD_raw,
            ᶠF̃,
            invariants;
            shmem = Val(:none),
        )

        # The wave core does not transport the number and rime species, so
        # `:none` has no central implicit transport to keep for them; they take
        # the limited scheme then.
        indiv_code = eh_code == _UPW_NONE ? _UPW_VANLEER : eh_code
        n_indiv = length(unp.indiv)
        n_passive = length(unp.passive)
        if n_indiv > 0 && n_passive > 0 && (n_indiv + n_passive <= 8)
            DataLayouts.foreach_column(
                _VTExtensiveBatchSweep{FT, indiv_code, tr_code}(Δt_ft),
                unp.indiv,
                unp.passive,
                unp.ρ,
                geom,
                invariants;
                shmem = Val(:none),
            )
        else
            _launch_vt_extensive_batches!(
                unp.indiv,
                _VTExtensiveBatchSweep{FT, indiv_code, indiv_code}(Δt_ft),
                unp.ρ,
                geom,
                invariants,
            )
            _launch_vt_extensive_batches!(
                unp.passive,
                _VTExtensiveBatchSweep{FT, tr_code, tr_code}(Δt_ft),
                unp.ρ,
                geom,
                invariants,
            )
        end
    else
        DataLayouts.foreach_column(
            _VTGmThermoSweep{FT, eh_code, false}(Δt_ft),
            unp.ρ,
            unp.ρe_tot,
            unp.ρq_tot,
            unp.cond,
            unp.ρtke,
            geom,
            p.core.ᶜΦ,
            ᶜD_raw,
            ᶠF̃,
            ();
            shmem = Val(:none),
        )
    end

    return ᶠF̃
end

@inline function step_vertical_scalar_transport!(
    Y,
    p,
    _t,
    Δt,
    integrator_cache,
)
    return step_vertical_scalar_transport!(Y, p, Δt, integrator_cache)
end

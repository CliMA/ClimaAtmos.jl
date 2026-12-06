import LinearAlgebra: I, Adjoint

using ClimaCore.MatrixFields
import ClimaCore.MatrixFields: @name
import UnrolledUtilities:
    unrolled_filter, unrolled_flatmap, unrolled_map
import CloudMicrophysics.Common as CMC
import CloudMicrophysics.MicrophysicsNonEq as CMNe
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.Utilities as CMU
import Thermodynamics as TD

"""
    DerivativeFlag

Whether a group of tendency derivatives is included in the manually computed
Jacobian.

Subtypes:

  - `UseDerivative`: include the derivatives.
  - `IgnoreDerivative`: omit the derivatives.

The flags are derived from the `AtmosModel` by `_derivative_flags`, and are
queried with `use_derivative`. Using a singleton type rather than a `Bool`
keeps the branches statically inferrable.
"""
abstract type DerivativeFlag end
struct UseDerivative <: DerivativeFlag end
struct IgnoreDerivative <: DerivativeFlag end

"""
    DerivativeFlag(value::Bool)
    DerivativeFlag(mode::AbstractTimesteppingMode)

Construct a `UseDerivative()` or `IgnoreDerivative()` flag from a `Bool`, or
from a timestepping mode (`UseDerivative()` for `Implicit()`).
"""
DerivativeFlag(value) = value ? UseDerivative() : IgnoreDerivative()
DerivativeFlag(mode::AbstractTimesteppingMode) =
    DerivativeFlag(mode == Implicit())

"""
    use_derivative(flag)

Return `true` for `UseDerivative()` and `false` for `IgnoreDerivative()`.
"""
use_derivative(::UseDerivative) = true
use_derivative(::IgnoreDerivative) = false

"""
    ManualSparseJacobian(; approximate_solve_iters = 2)

A [`JacobianAlgorithm`](@ref) that approximates the Jacobian using analytically
derived tendency derivatives and inverts it using a specialized nested linear
solver.

Which derivative blocks are computed is determined automatically from the
`AtmosModel` (topography, diffusion mode, and the prognostic variables in `Y`)
when the cache is built — users do not configure them directly. The blocks are
assembled from per-process builders and updated by per-process update
functions; see the implicit Jacobian section of [Implicit Solver](@ref).

# Keyword Arguments

  - `approximate_solve_iters = 2`: Number of iterations to take for the
    approximate linear solve required when grid-scale diffusion is treated
    implicitly, the configuration is moist, or prognostic `ρtke` is active [-].

# Fields

  - `approximate_solve_iters`: As above [-].
"""
struct ManualSparseJacobian <: SparseJacobian
    approximate_solve_iters::Int
end
ManualSparseJacobian(; approximate_solve_iters::Int = 2) =
    ManualSparseJacobian(approximate_solve_iters)

"""
    _derivative_flags(atmos, Y)

Return the `DerivativeFlag`s that specialize the manual Jacobian cache
at build time, as a `NamedTuple` with fields `topography_flag` (set from
`has_topography(axes(Y.c))`) and `diffusion_flag` (set from `atmos.diff_mode`).

The SGS modes (advection, entrainment/detrainment, mass flux, nonhydrostatic
pressure, and vertical diffusion) are always implicit, so they need no flags.
Called from `jacobian_cache`.
"""
function _derivative_flags(atmos, Y)
    return (;
        topography_flag = DerivativeFlag(has_topography(axes(Y.c))),
        diffusion_flag = DerivativeFlag(atmos.diff_mode),
    )
end

# ============================================================================
# Jacobian matrix structure
# ============================================================================
#
# The set of nonzero Jacobian blocks is assembled from per-process "builders"
# (advection, diffusion, sedimentation/moisture, SGS advection, SGS mass
# flux). Each builder returns `(row_name, col_name) => block` pairs for the
# tracers that participate in its process, based on the process-based tracer
# lists in `utils/tracer_processes.jl`. Blocks requested by multiple processes
# are de-duplicated, and every state variable that ends up without a diagonal
# block is given the identity block `-I` (i.e., only its explicit tendency
# contributes to its implicit error).

"""
    jacobian_row_types(FT)

Return a `NamedTuple` of the `MatrixFields` band-matrix row types used by the
manual Jacobian blocks, for a state with floating-point type `FT`.

The name of each row type encodes its bandwidth and the type of its entries:
`TridiagonalRow` has scalar entries, `BidiagonalRow_C3` has `C3` vector
entries, `TridiagonalRow_ACT12` has adjoint `CT12` entries, and so on. The
entry type of a block is the outer product of the row variable's type with the
adjoint of the column variable's type.
"""
function jacobian_row_types(FT)
    return (;
        TridiagonalRow = TridiagonalMatrixRow{FT},
        BidiagonalRow_C3 = BidiagonalMatrixRow{C3{FT}},
        TridiagonalRow_ACT12 = TridiagonalMatrixRow{typeof(CT12(FT(0), FT(0))')},
        BidiagonalRow_ACT3 = BidiagonalMatrixRow{typeof(CT3(FT(0))')},
        BidiagonalRow_C3xACT12 = BidiagonalMatrixRow{
            typeof(zero(C3{FT}) * zero(CT12{FT})'),
        },
        TridiagonalRow_C3xACT3 = TridiagonalMatrixRow{
            typeof(zero(C3{FT}) * zero(CT3{FT})'),
        },
    )
end

"""
    advection_jacobian_blocks(Y, atmos, topography_flag)

Allocate the Jacobian blocks for implicit vertical advection of the active
scalars (`ρ`, `ρe_tot`, and `ρq_tot`) and for the vertical momentum equation
(pressure gradient, buoyancy, and Rayleigh sponge), and the central velocity
blocks `(scalar, f.u₃)` (and `(scalar, c.uₕ)`) of the sedimenting microphysics
tracers (`ρtke` omits velocity blocks so sign reversals of `u³` cannot turn a
frozen-donor upwind flux downwind and break M-matrix positivity).

The `(f.u₃, condensate mass)` blocks hold the derivatives of the pressure
gradient with respect to the sedimenting condensate masses. The
`(scalar, c.uₕ)` blocks are allocated only when `topography_flag` is
`UseDerivative()`, since the horizontal velocity enters the vertical mass flux
only through the terrain-following metric terms.

# Returns

`Tuple` of `(row_name, col_name) => block` pairs, where each block is a
`Field` of the band-matrix row type from `jacobian_row_types`.
"""
function advection_jacobian_blocks(Y, atmos, topography_flag)
    FT = Spaces.undertype(axes(Y.c))
    (;
        TridiagonalRow_ACT12,
        BidiagonalRow_ACT3,
        BidiagonalRow_C3,
        BidiagonalRow_C3xACT12,
        TridiagonalRow_C3xACT3,
    ) = jacobian_row_types(FT)
    active_scalar_names =
        unrolled_map(center_state_name, advected_gs_scalar_names(Y))
    mass_names = unrolled_map(center_state_name, sedimenting_mass_names(Y))
    transported_names = (
        active_scalar_names...,
        unrolled_map(center_state_name, sedimenting_tracer_names(Y))...,
    )
    return (
        (
            use_derivative(topography_flag) ?
            map(
                name ->
                    (name, @name(c.uₕ)) =>
                        similar(Y.c, TridiagonalRow_ACT12),
                transported_names,
            ) : ()
        )...,
        map(
            name -> (name, @name(f.u₃)) => similar(Y.c, BidiagonalRow_ACT3),
            transported_names,
        )...,
        map(
            name -> (@name(f.u₃), name) => similar(Y.f, BidiagonalRow_C3),
            active_scalar_names,
        )...,
        map(
            name -> (@name(f.u₃), name) => similar(Y.f, BidiagonalRow_C3),
            mass_names,
        )...,
        (@name(f.u₃), @name(c.uₕ)) => similar(Y.f, BidiagonalRow_C3xACT12),
        (@name(f.u₃), @name(f.u₃)) => similar(Y.f, TridiagonalRow_C3xACT3),
    )
end

"""
    diffusion_jacobian_blocks(Y, atmos, diffusion_flag)

Allocate the Jacobian blocks for implicit vertical diffusion of the grid-scale
scalars (including `ρtke`) and of `uₕ`.

Returns `()` when `diffusion_flag` is `IgnoreDerivative()`, i.e. when diffusion
is treated explicitly; the affected variables then get their diagonal blocks
from `sedimentation_jacobian_blocks` or from the `-I` fallback in
`fallback_identity_blocks`. Only `ρtke` is given a `ρ` column; see the comment
in the body for why the other scalars carry none.

# Returns

`Tuple` of `(row_name, col_name) => block` pairs.
"""
function diffusion_jacobian_blocks(Y, atmos, diffusion_flag)
    use_derivative(diffusion_flag) || return ()
    FT = Spaces.undertype(axes(Y.c))
    (; TridiagonalRow) = jacobian_row_types(FT)
    is_in_Y(name) = MatrixFields.has_field(Y, name)
    diffused_scalar_names =
        unrolled_map(center_state_name, diffused_gs_scalar_names(Y))
    mass_names = unrolled_map(center_state_name, sedimenting_mass_names(Y))
    passive_names =
        unrolled_map(center_state_name, passive_gs_tracer_names(Y))
    ρtke_if_available =
        is_in_Y(@name(c.ρtke)) ? (@name(c.ρtke),) : ()
    return (
        # (·, ρ) blocks exist only where they receive values: (ρtke, ρ) holds
        # the dissipation derivative. The diffusive fluxes' own ρ-dependence —
        # through χ = ρχ/ρ and the ρ factor in ρ K ∇χ, and through the Yₜ.c.ρ
        # counterpart of the ρq_tot diffusion — is neglected everywhere (like
        # the other ∂K/∂state terms), and so is that of the SGS mass flux
        # (`update_sgs_massflux_jacobian!`), so ρe_tot and the water tracers
        # carry no (·, ρ) blocks. The condensate-mass rows must in any case
        # precede ρ in the scalar solve because the ρ row holds their
        # sedimentation derivatives (see `sedimentation_jacobian_blocks` and
        # `jacobian_solver_algorithm`).
        map(
            name -> (name, @name(c.ρ)) => similar(Y.c, TridiagonalRow),
            ρtke_if_available,
        )...,
        map(
            name -> (name, name) => similar(Y.c, TridiagonalRow),
            (
                diffused_scalar_names...,
                passive_names...,
                ρtke_if_available...,
            ),
        )...,
        (
            is_in_Y(@name(c.ρq_tot)) ?
            (
                (@name(c.ρe_tot), @name(c.ρq_tot)) =>
                    similar(Y.c, TridiagonalRow),
            ) : ()
        )...,
        map(
            name -> (@name(c.ρe_tot), name) => similar(Y.c, TridiagonalRow),
            mass_names,
        )...,
        # TODO should we check is_in_Y(@name(c.ρq_tot)) here
        map(
            name -> (@name(c.ρq_tot), name) => similar(Y.c, TridiagonalRow),
            mass_names,
        )...,
        (
            !isnothing(atmos.turbconv_model) ||
            !disable_momentum_vertical_diffusion(atmos.vertical_diffusion) ?
            ((@name(c.uₕ), @name(c.uₕ)) => similar(Y.c, TridiagonalRow),) : ()
        )...,
    )
end

"""
    sedimentation_jacobian_blocks(Y, atmos)

Allocate the Jacobian blocks for implicit sedimentation of the condensate
tracers (including the couplings of the sedimenting condensate masses to
`ρq_tot`, `ρe_tot`, and `ρ`) and the tridiagonal diagonal block of `ρtke`
(initialized to its first-order upwind vertical advection operator minus `I`
by `update_sedimentation_jacobian!`).

Also allocates the `ρe_tot` and `ρq_tot` diagonal blocks and the
`(ρe_tot, ρq_tot)` coupling in moist configurations, which
`update_sedimentation_jacobian!` initializes and which diffusion and SGS mass
flux accumulate into. For `DryModel`, returns the `(ρtke, ρtke)` block when
`c.ρtke` is present and `()` otherwise.

# Returns

`Tuple` of `(row_name, col_name) => block` pairs.
"""
function sedimentation_jacobian_blocks(Y, atmos)
    FT = Spaces.undertype(axes(Y.c))
    (; TridiagonalRow) = jacobian_row_types(FT)
    ρtke_block =
        MatrixFields.has_field(Y, @name(c.ρtke)) ?
        ((@name(c.ρtke), @name(c.ρtke)) => similar(Y.c, TridiagonalRow),) : ()
    atmos.microphysics_model isa DryModel && return ρtke_block
    sedimenting_names =
        unrolled_map(center_state_name, sedimenting_tracer_names(Y))
    mass_names = unrolled_map(center_state_name, sedimenting_mass_names(Y))
    return (
        ρtke_block...,
        (@name(c.ρe_tot), @name(c.ρe_tot)) => similar(Y.c, TridiagonalRow),
        (@name(c.ρq_tot), @name(c.ρq_tot)) => similar(Y.c, TridiagonalRow),
        (@name(c.ρe_tot), @name(c.ρq_tot)) => similar(Y.c, TridiagonalRow),
        map(
            name -> (name, name) => similar(Y.c, TridiagonalRow),
            sedimenting_names,
        )...,
        map(
            name -> (@name(c.ρq_tot), name) => similar(Y.c, TridiagonalRow),
            mass_names,
        )...,
        map(
            name -> (@name(c.ρe_tot), name) => similar(Y.c, TridiagonalRow),
            mass_names,
        )...,
        # Sedimentation moves mass: ∂(ρ tendency)/∂(ρq_x), matching the
        # identical vtt added to Yₜ.c.ρ and Yₜ.c.ρq_tot in
        # `vertical_advection_of_water_tendency!`.
        map(
            name -> (@name(c.ρ), name) => similar(Y.c, TridiagonalRow),
            mass_names,
        )...,
    )
end

_flatten_tuples(::Tuple{}) = ()
_flatten_tuples(t::Tuple{Any}) = t[1]
_flatten_tuples(t::Tuple) = (t[1]..., _flatten_tuples(Base.tail(t))...)

"""
    sgs_advection_jacobian_blocks(Y, atmos)

Allocate the diagonal Jacobian blocks of the advected updraft scalars, plus the
couplings of the sedimenting SGS condensate masses to the updraft `q_tot` and
`mse`, and, for `NonEquilibriumMicrophysics1M`, the zero-initialized
`(grid-mean condensate, updraft condensate)` blocks coupled by
`update_implicit_microphysics_jacobian!`.

These diagonals are shared by all of the implicit SGS processes: advection and
sedimentation (`update_sgs_advection_jacobian!`), diffusion and entrainment
(`update_sgs_diffusion_and_entr_detr_jacobian!`), and the surface boundary
condition (`update_sgs_boundary_condition_jacobian!`). Returns `()` unless
`atmos.turbconv_model` is a `PrognosticEDMFX`.

# Returns

`Tuple` of `(row_name, col_name) => block` pairs.
"""
function sgs_advection_jacobian_blocks(Y, atmos)
    atmos.turbconv_model isa PrognosticEDMFX || return ()
    FT = Spaces.undertype(axes(Y.c))
    (; TridiagonalRow, BidiagonalRow_ACT3) = jacobian_row_types(FT)
    n = n_mass_flux_subdomains(atmos.turbconv_model)
    adv_names = advected_sgs_scalar_names(Y)
    sed_mass_names = sedimenting_sgs_mass_names(Y)
    zero_tridiag(Yc) = begin
        f = similar(Yc, TridiagonalRow)
        fill!(parent(f), zero(FT))
        f
    end
    per_draft = unrolled_map(StaticOneTo(n)) do j
        @inline
        sgs_scalar_names = unrolled_map(nm -> sgs_state_name(nm, Val(j)), adv_names)
        sgs_mass_names = unrolled_map(nm -> sgs_state_name(nm, Val(j)), sed_mass_names)
        mp1m_mass_names =
            atmos.microphysics_model isa NonEquilibriumMicrophysics1M ?
            unrolled_filter(
                nm -> MatrixFields.has_field(Y, get_χʲ_name_from_ρχ_name(nm, Val(j))),
                unrolled_map(center_state_name, sedimenting_mass_names(Y)),
            ) : ()
        u₃_name = sgs_u₃_name(Val(j))
        q_tot_name = sgs_state_name(@name(q_tot), Val(j))
        mse_name = sgs_state_name(@name(mse), Val(j))
        has_u₃ʲ = MatrixFields.has_field(Y, u₃_name)
        return (
            map(
                name -> (name, name) => similar(Y.c, TridiagonalRow),
                sgs_scalar_names,
            )...,
            map(
                name -> (q_tot_name, name) => similar(Y.c, TridiagonalRow),
                sgs_mass_names,
            )...,
            map(
                name -> (mse_name, name) => similar(Y.c, TridiagonalRow),
                sgs_mass_names,
            )...,
            map(
                name ->
                    (name, get_χʲ_name_from_ρχ_name(name, Val(j))) => zero_tridiag(Y.c),
                mp1m_mass_names,
            )...,
            (
                has_u₃ʲ ?
                map(
                    name -> (name, u₃_name) => similar(Y.c, BidiagonalRow_ACT3),
                    sgs_scalar_names,
                ) : ()
            )...,
        )
    end
    return _flatten_tuples(per_draft)
end

"""
    sgs_u₃_and_ρa_jacobian_blocks(Y, atmos)

Allocate the diagonal Jacobian blocks for the updraft vertical velocity and
area-weighted density introduced by `sgs_u₃_implicit_tendency!` and
`sgs_ρa_implicit_tendency!`. Returns `()` unless `atmos.turbconv_model` is a
`PrognosticEDMFX` with updraft `f.sgsʲs.:(j).u₃` fields.
"""
function sgs_u₃_and_ρa_jacobian_blocks(Y, atmos)
    (
        atmos.turbconv_model isa PrognosticEDMFX &&
        MatrixFields.has_field(Y, @name(f.sgsʲs.:(1).u₃))
    ) || return ()
    FT = Spaces.undertype(axes(Y.c))
    (; TridiagonalRow, TridiagonalRow_C3xACT3, BidiagonalRow_ACT3) =
        jacobian_row_types(FT)
    n = n_mass_flux_subdomains(atmos.turbconv_model)
    per_draft = unrolled_map(StaticOneTo(n)) do j
        @inline
        u₃_name = sgs_u₃_name(Val(j))
        ρa_name = sgs_state_name(@name(ρa), Val(j))
        return (
            (u₃_name, u₃_name) => similar(Y.f, TridiagonalRow_C3xACT3),
            (ρa_name, ρa_name) => similar(Y.c, TridiagonalRow),
            (ρa_name, u₃_name) => similar(Y.c, BidiagonalRow_ACT3),
        )
    end
    return _flatten_tuples(per_draft)
end

"""
    sgs_massflux_jacobian_blocks(Y, atmos)

Allocate the Jacobian blocks for the contributions of the SGS mass flux to the
grid-mean scalars across all `n` updrafts.
"""
function sgs_massflux_jacobian_blocks(Y, atmos)
    (
        atmos.turbconv_model isa PrognosticEDMFX &&
        atmos.edmfx_model.sgs_mass_flux
    ) || return ()
    FT = Spaces.undertype(axes(Y.c))
    (; TridiagonalRow, BidiagonalRow_ACT3) = jacobian_row_types(FT)
    n = n_mass_flux_subdomains(atmos.turbconv_model)
    has_q_tot = MatrixFields.has_field(Y, @name(c.ρq_tot))
    per_draft = unrolled_map(StaticOneTo(n)) do j
        @inline
        tracer_names = unrolled_filter(
            name -> MatrixFields.has_field(Y, get_χʲ_name_from_ρχ_name(name, Val(j))),
            unrolled_map(center_state_name, microphysics_tracer_names(Y)),
        )
        u₃_name = sgs_u₃_name(Val(j))
        ρa_name = sgs_state_name(@name(ρa), Val(j))
        mse_name = sgs_state_name(@name(mse), Val(j))
        has_u₃ʲ = MatrixFields.has_field(Y, u₃_name)
        has_ρaʲ = MatrixFields.has_field(Y, ρa_name)
        return (
            map(
                name ->
                    (name, get_χʲ_name_from_ρχ_name(name, Val(j))) =>
                        similar(Y.c, TridiagonalRow),
                tracer_names,
            )...,
            (@name(c.ρe_tot), mse_name) => similar(Y.c, TridiagonalRow),
            (
                has_u₃ʲ ?
                (
                    (@name(c.ρe_tot), u₃_name) =>
                        similar(Y.c, BidiagonalRow_ACT3),
                    (
                        has_q_tot ?
                        (
                            (@name(c.ρq_tot), u₃_name) =>
                                similar(Y.c, BidiagonalRow_ACT3),
                        ) : ()
                    )...,
                    map(
                        name ->
                            (name, u₃_name) =>
                                similar(Y.c, BidiagonalRow_ACT3),
                        tracer_names,
                    )...,
                ) : ()
            )...,
            (
                has_ρaʲ ?
                (
                    (@name(c.ρe_tot), ρa_name) =>
                        similar(Y.c, TridiagonalRow),
                    (
                        has_q_tot ?
                        (
                            (@name(c.ρq_tot), ρa_name) =>
                                similar(Y.c, TridiagonalRow),
                        ) : ()
                    )...,
                    map(
                        name ->
                            (name, ρa_name) =>
                                similar(Y.c, TridiagonalRow),
                        tracer_names,
                    )...,
                ) : ()
            )...,
        )
    end
    return _flatten_tuples(per_draft)
end

"""
    merge_jacobian_blocks(block_pairs)

De-duplicate Jacobian block pairs requested by multiple process builders,
keeping the first occurrence of each `(row_name, col_name)` key.

Requesting the same block with two different band-matrix types throws an error.
In principle two different types are possible (for example a `DiagonalRow` from
thermodynamics and a `TridiagonalRow` from diffusion); there is no such case at
present, but if one arises the wider type should be used.
"""
function merge_jacobian_blocks(block_pairs)
    # Run once on the host during `jacobian_cache` setup; a plain `Dict` avoids
    # O(M²) compile-time tuple inference over 150–250+ blocks for `n ≥ 2`.
    seen = Dict{Any, DataType}()
    merged = Pair[]
    for pair in block_pairs
        key = pair.first
        BT = typeof(pair.second)
        if haskey(seen, key)
            seen[key] === BT ||
                error("Jacobian block requested with two different types")
        else
            seen[key] = BT
            push!(merged, pair)
        end
    end
    return Tuple(merged)
end

"""
    jacobian_diagonal_names(Y)

Return a `Tuple` of the state variable names that require a diagonal Jacobian
block: every top-level field of `Y.c` and `Y.f`, every field of each updraft
`Y.c.sgsʲs.:(j)` together with `f.sgsʲs.:(j).u₃`, and `sfc` when the state has
a surface field. Called from `fallback_identity_blocks`.
"""
function jacobian_diagonal_names(Y)
    center_names = unrolled_map(
        center_state_name,
        unrolled_filter(
            name -> name != @name(sgsʲs),
            MatrixFields.top_level_names(Y.c),
        ),
    )
    face_names = unrolled_map(
        name -> MatrixFields.append_internal_name(@name(f), name),
        unrolled_filter(
            name -> name != @name(sgsʲs),
            MatrixFields.top_level_names(Y.f),
        ),
    )
    sgs_names =
        hasproperty(Y.c, :sgsʲs) ?
        _flatten_tuples(
            unrolled_map(StaticOneTo(fieldcount(eltype(Y.c.sgsʲs)))) do j
                @inline
                (
                    unrolled_map(
                        nm -> sgs_state_name(nm, Val(j)),
                        MatrixFields.top_level_names(Y.c.sgsʲs.:($j)),
                    )...,
                    sgs_u₃_name(Val(j)),
                )
            end,
        ) : ()
    sfc_names = MatrixFields.has_field(Y, @name(sfc)) ? (@name(sfc),) : ()
    return (center_names..., face_names..., sgs_names..., sfc_names...)
end

"""
    fallback_identity_blocks(block_pairs, Y, FT)

Return `(name, name) => FT(-1) * I` pairs for all state variables that did not
receive a diagonal block from any process builder in `block_pairs`. For these
variables the implicit residual is `-ΔY`, so only the explicit tendency
contributes to the implicit error.

`FT(-1) * I` is used instead of `-I` because `inv(-1) == -1.0`, so multiplying
`inv(-1)` by a `Float32` would yield a `Float64`.
"""
function fallback_identity_blocks(block_pairs, Y, FT)
    present = Set{Any}(pair.first for pair in block_pairs)
    missing_blocks = Pair[]
    for name in jacobian_diagonal_names(Y)
        if !((name, name) in present)
            push!(missing_blocks, (name, name) => FT(-1) * I)
        end
    end
    return Tuple(missing_blocks)
end

@inline _wrap_draft_water_solves(
    ::Val{0},
    sed_sgs_local,
    inner_alg,
) = inner_alg
@inline function _wrap_draft_water_solves(
    ::Val{J},
    sed_sgs_local,
    inner_alg,
) where {J}
    sgs_sed_j = unrolled_map(nm -> sgs_state_name(nm, Val(J)), sed_sgs_local)
    q_tot_j = sgs_state_name(@name(q_tot), Val(J))
    wrapped = MatrixFields.BlockLowerTriangularSolve(
        sgs_sed_j...,
        q_tot_j;
        alg₁ = _WaterCoupledSolve(sgs_sed_j, q_tot_j, 2),
        alg₂ = inner_alg,
    )
    return _wrap_draft_water_solves(Val(J - 1), sed_sgs_local, wrapped)
end

@inline function _sgs_scalar_solver_algorithm(
    Y,
    atmos,
    gs_scalar_subalg,
    sed_sgs_local,
    ::Val{1},
)
    is_in_Y(name) = MatrixFields.has_field(Y, name)
    sgs_sed_1 = unrolled_map(nm -> sgs_state_name(nm, Val(1)), sed_sgs_local)
    q_tot_1 = sgs_state_name(@name(q_tot), Val(1))
    mse_1 = sgs_state_name(@name(mse), Val(1))
    ρa_1 =
        is_in_Y(sgs_state_name(@name(ρa), Val(1))) ?
        (sgs_state_name(@name(ρa), Val(1)),) : ()
    if atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
       !isempty(sgs_sed_1) &&
       is_in_Y(q_tot_1)
        return MatrixFields.BlockLowerTriangularSolve(
            sgs_sed_1...,
            q_tot_1;
            alg₁ = _WaterCoupledSolve(sgs_sed_1, q_tot_1, 2),
            alg₂ = MatrixFields.BlockLowerTriangularSolve(
                mse_1;
                alg₂ = MatrixFields.BlockLowerTriangularSolve(
                    ρa_1...;
                    alg₂ = gs_scalar_subalg,
                ),
            ),
        )
    else
        return MatrixFields.BlockLowerTriangularSolve(
            sgs_sed_1...;
            alg₂ = MatrixFields.BlockLowerTriangularSolve(
                q_tot_1,
                mse_1;
                alg₂ = MatrixFields.BlockLowerTriangularSolve(
                    ρa_1...;
                    alg₂ = gs_scalar_subalg,
                ),
            ),
        )
    end
end

@inline function _sgs_scalar_solver_algorithm(
    Y,
    atmos,
    gs_scalar_subalg,
    sed_sgs_local,
    ::Val{N},
) where {N}
    is_in_Y(name) = MatrixFields.has_field(Y, name)
    all_mse = unrolled_map(j -> sgs_state_name(@name(mse), Val(j)), StaticOneTo(N))
    all_ρa =
        is_in_Y(sgs_state_name(@name(ρa), Val(1))) ?
        unrolled_map(j -> sgs_state_name(@name(ρa), Val(j)), StaticOneTo(N)) : ()
    if atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
       !isempty(sed_sgs_local) &&
       is_in_Y(sgs_state_name(@name(q_tot), Val(1)))
        # All drafts' (mseʲ, ρaʲ) blocks are mutually diagonal and depend only
        # on their own draft's sedimenting condensates, so they share a single
        # BlockLowerTriangularSolve layer ahead of the grid-scale scalars.
        mse_ρa_alg = MatrixFields.BlockLowerTriangularSolve(
            all_mse...,
            all_ρa...;
            alg₂ = gs_scalar_subalg,
        )
        return _wrap_draft_water_solves(Val(N), sed_sgs_local, mse_ρa_alg)
    else
        all_sed = _flatten_tuples(
            unrolled_map(StaticOneTo(N)) do j
                @inline
                unrolled_map(nm -> sgs_state_name(nm, Val(j)), sed_sgs_local)
            end,
        )
        all_q_tot =
            is_in_Y(sgs_state_name(@name(q_tot), Val(1))) ?
            unrolled_map(j -> sgs_state_name(@name(q_tot), Val(j)), StaticOneTo(N)) : ()
        return MatrixFields.BlockLowerTriangularSolve(
            all_sed...;
            alg₂ = MatrixFields.BlockLowerTriangularSolve(
                all_q_tot...,
                all_mse...,
                all_ρa...;
                alg₂ = gs_scalar_subalg,
            ),
        )
    end
end

"""
    jacobian_solver_algorithm(Y, atmos, diffusion_flag, approximate_solve_iters)

Return the nested `MatrixFields` solver algorithm used to invert the sparse
Jacobian.

The velocities (`c.uₕ`, then the updrafts `f.sgsʲs.:(j).u₃`) are solved with a
`BlockLowerTriangularSolve`, and the scalars are eliminated first through a
sequence of nested `BlockLowerTriangularSolve`s whose ordering is dictated by
the nonzero blocks: sedimenting SGS tracers, then the updraft `q_tot` and
`mse`, then the updraft `ρa`, then the grid-scale condensate masses, then `ρ`
and `sfc`, then `ρq_tot`, and finally the remaining scalars including `ρe_tot`.
With `NonEquilibriumMicrophysics1M`, each draft's `(q_μʲ, q_totʲ)` block and
the grid-scale `(ρq_μ, ρq_tot)` water block are solved by `_WaterCoupledSolve` so
vapor-saturation coupling between condensates and total water is eliminated
together while preserving sedimentation vapor invariance, and `ρ` and `sfc`
follow the grid-scale water block. The condensate-mass, `ρq_tot`, and `ρe_tot`
rows have no `(·, ρ)` blocks while the `ρ` row holds the condensates'
sedimentation derivatives, making both orderings block lower triangular.

When diffusion is implicit, the configuration is moist, or prognostic `ρtke` is
active, the two groups are combined with an
`ApproximateBlockArrowheadIterativeSolve` that takes `approximate_solve_iters`
iterations with a main-diagonal preconditioner; otherwise the exact
`BlockArrowheadSolve` is used.
"""
function jacobian_solver_algorithm(
    Y,
    atmos,
    diffusion_flag,
    approximate_solve_iters,
)
    is_in_Y(name) = MatrixFields.has_field(Y, name)
    sfc_if_available = is_in_Y(@name(sfc)) ? (@name(sfc),) : ()
    ρtke_if_available = is_in_Y(@name(c.ρtke)) ? (@name(c.ρtke),) : ()
    n_sgs =
        atmos.turbconv_model isa PrognosticEDMFX ?
        n_mass_flux_subdomains(atmos.turbconv_model) : 0
    sgs_ρa_if_available =
        n_sgs > 0 && is_in_Y(@name(c.sgsʲs.:(1).ρa)) ?
        unrolled_map(j -> sgs_state_name(@name(ρa), Val(j)), StaticOneTo(n_sgs)) : ()
    sgs_u³_if_available =
        n_sgs > 0 && is_in_Y(@name(f.sgsʲs.:(1).u₃)) ?
        unrolled_map(j -> sgs_u₃_name(Val(j)), StaticOneTo(n_sgs)) : ()

    mass_names = unrolled_map(center_state_name, sedimenting_mass_names(Y))
    adv_sgs_local = n_sgs > 0 ? advected_sgs_scalar_names(Y) : ()
    sed_sgs_local = n_sgs > 0 ? sedimenting_sgs_tracer_names(Y) : ()
    sgs_scalar_names =
        n_sgs > 0 ?
        _flatten_tuples(
            unrolled_map(StaticOneTo(n_sgs)) do j
                @inline
                unrolled_map(nm -> sgs_state_name(nm, Val(j)), adv_sgs_local)
            end,
        ) : ()

    mass_and_surface_names = (@name(c.ρ), sfc_if_available...)
    available_scalar_names = (
        mass_and_surface_names...,
        unrolled_map(center_state_name, microphysics_tracer_names(Y))...,
        @name(c.ρe_tot),
        ρtke_if_available...,
        sgs_scalar_names...,
        sgs_ρa_if_available...,
    )

    velocity_alg = MatrixFields.BlockLowerTriangularSolve(
        @name(c.uₕ),
        sgs_u³_if_available...,
    )
    if use_derivative(diffusion_flag) ||
       !(atmos.microphysics_model isa DryModel) ||
       !isempty(ρtke_if_available)
        # Scalar solve order: gs condensate masses precede ρ because the ρ row
        # carries their sedimentation derivatives ∂(ρ tendency)/∂ρq_x; ρq_tot
        # precedes ρe_tot, whose row depends on the ρq_tot and condensate
        # columns (diffusion, SGS mass flux). The condensate-mass, ρq_tot, and
        # ρe_tot rows have no (·, ρ) blocks, so this order is block lower
        # triangular.
        # The grid-mean advection of ρe_tot, ρq_tot, and the condensates has no
        # Jacobian operator and is advanced by the Newton fixed-point iteration
        # (while ρtke uses a tridiagonal first-order upwind advection block),
        # so in 0-moment moist runs without prognostic ρtke the scalar
        # advection diagonals are `-I` and the main-diagonal preconditioner of
        # the Schur complement is exact when neither diffusion nor the SGS mass
        # flux is implicit.
        gs_scalar_subalg = if !(atmos.microphysics_model isa DryModel)
            if atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
               !isempty(mass_names) &&
               is_in_Y(@name(c.ρq_tot))
                MatrixFields.BlockLowerTriangularSolve(
                    mass_names...,
                    @name(c.ρq_tot);
                    alg₁ = _WaterCoupledSolve(mass_names, @name(c.ρq_tot), 2),
                    alg₂ = MatrixFields.BlockLowerTriangularSolve(
                        mass_and_surface_names...,
                    ),
                )
            else
                MatrixFields.BlockLowerTriangularSolve(
                    mass_names...,
                    alg₂ = MatrixFields.BlockLowerTriangularSolve(
                        mass_and_surface_names...;
                        alg₂ = MatrixFields.BlockLowerTriangularSolve(
                            @name(c.ρq_tot),
                        ),
                    ),
                )
            end
        else
            MatrixFields.BlockLowerTriangularSolve(mass_and_surface_names...)
        end
        scalar_alg =
            if atmos.turbconv_model isa PrognosticEDMFX
                _sgs_scalar_solver_algorithm(
                    Y,
                    atmos,
                    gs_scalar_subalg,
                    sed_sgs_local,
                    Val(n_sgs),
                )
            else
                gs_scalar_subalg
            end
        return MatrixFields.ApproximateBlockArrowheadIterativeSolve(
            available_scalar_names...;
            alg₁ = scalar_alg,
            alg₂ = velocity_alg,
            P_alg₁ = MatrixFields.MainDiagonalPreconditioner(),
            n_iters = approximate_solve_iters,
        )
    else
        # `BlockArrowheadSolve` needs every scalar diagonal block to be `-I` so
        # the Schur complement onto `f.u₃` is exact and tridiagonal. The
        # central `-I` scalar diagonal is an approximation; Newton iterations
        # correct the residual mismatch from the `grid_mean_upwinding`
        # reconstruction in the implicit residual.
        return MatrixFields.BlockArrowheadSolve(
            available_scalar_names...;
            alg₂ = velocity_alg,
        )
    end
end

"""
    jacobian_cache(alg::ManualSparseJacobian, Y, atmos)

Allocate the sparse `∂R/∂Y` matrix and its solver for a
[`ManualSparseJacobian`](@ref).

The nonzero blocks are collected from the per-process builders, de-duplicated
with `merge_jacobian_blocks`, and completed with `fallback_identity_blocks`;
the solver comes from `jacobian_solver_algorithm`.

# Returns

`NamedTuple` with fields `matrix` (a `MatrixFields.FieldMatrixWithSolver`) and
`derivative_flags` (the flags from `_derivative_flags`, which
`update_jacobian!` passes back to the process updates).
"""
function jacobian_cache(alg::ManualSparseJacobian, Y, atmos)
    derivative_flags = _derivative_flags(atmos, Y)
    (; topography_flag, diffusion_flag) = derivative_flags
    FT = Spaces.undertype(axes(Y.c))

    all_block_pairs = Pair[]
    for group in (
        sgs_advection_jacobian_blocks(Y, atmos),
        sgs_u₃_and_ρa_jacobian_blocks(Y, atmos),
        advection_jacobian_blocks(Y, atmos, topography_flag),
        diffusion_jacobian_blocks(Y, atmos, diffusion_flag),
        sedimentation_jacobian_blocks(Y, atmos),
        sgs_massflux_jacobian_blocks(Y, atmos),
        implicit_microphysics_jacobian_blocks(Y, atmos),
    )
        append!(all_block_pairs, group)
    end
    process_block_pairs = merge_jacobian_blocks(all_block_pairs)
    block_pairs = (
        process_block_pairs...,
        fallback_identity_blocks(process_block_pairs, Y, FT)...,
    )
    matrix = MatrixFields.FieldMatrix(block_pairs...)

    full_alg = jacobian_solver_algorithm(
        Y,
        atmos,
        diffusion_flag,
        alg.approximate_solve_iters,
    )

    return (;
        matrix = MatrixFields.FieldMatrixWithSolver(matrix, Y, full_alg),
        derivative_flags,
    )
end

# ============================================================================
# Jacobian matrix entries
# ============================================================================
#
# `update_jacobian!` delegates to one update function per process, mirroring
# the structure of `implicit_tendency!`. The update functions communicate
# through the matrix blocks and through `p.scratch`, so their relative order
# matters; see the ordering contract in `update_jacobian!`.
#
# TODO: There are a few for loops in these functions. This is because
# using unrolled_foreach allocates (breaks the flame tests)

"""
    update_advection_jacobian!(matrix, Y, p, dtγ, topography_flag)

Update the Jacobian blocks for implicit vertical advection of the active
scalars and sedimenting tracers with respect to velocity, and for the vertical
momentum equation (pressure gradient, buoyancy, and Rayleigh sponge).

All of these blocks are assigned, not accumulated, so this update must run
first. The velocity derivatives of `ρe_tot`, `ρq_tot`, and the sedimenting
tracers use central face values (`ᶠinterp`, with face energy flux per unit
contravariant velocity `ᶠρ ᶠinterp(ᶜe_tot) + ᶠinterp(ᶜp)` and `ᶜp` frozen,
omitting the `O(w²)` kinetic-energy derivative `∂p/∂u₃`), keeping their
velocity blocks independent of `sign(u³)` while preserving affine relations
among material scalars at fixed pressure and geopotential. (`ρtke` omits
velocity blocks entirely, and `ρe_tot`/`ρq_tot`/sedimenting tracers keep
central velocity blocks, because switching to upwinded face values would
introduce sign-dependent discontinuities. Their diagonal blocks, set in
`update_sedimentation_jacobian!`, carry no grid-mean advection operator: an
upwinded one would make the effective sound speed of the linear solve
inconsistent and can make the preconditioner singular. Newton iterations
correct the mismatch with the upwinded residual of `implicit_tendency!` as a
fixed-point iteration, which converges for grid-mean Courant numbers
`dtγ |w| / Δz < 1/2`; see `implicit_tendency!` for the stability and
positivity bounds.)
The `(ρ, uₕ)` and `(scalar, uₕ)` blocks are written
in a separate column loop when `topography_flag` is `UseDerivative()`, keeping
each GPU kernel within the 4 KiB parameter limit on multi-moment microphysics.
The `(f.u₃, f.u₃)` block includes the `-I` term of the residual, and the
Rayleigh sponge damping when `p.atmos.rayleigh_sponge` is a `RayleighSponge`.

The linearization of the Exner-form pressure gradient is exact: the reference
profile terms cancel identically, and the thermal and pressure buoyancy
contributions combine into a single term proportional to the thermodynamic
density derivative, which is nonzero only in the `ρ` column. Sound and gravity
waves are therefore both treated fully implicitly. See the comment in the body
for the algebra.

Runs in two column loops without topography (three with topography), mutates
`matrix`, and returns `nothing`.
"""
function update_advection_jacobian!(matrix, Y, p, dtγ, topography_flag)
    (; params) = p
    (; ᶜΦ) = p.core
    (; ᶜK, ᶜp, ᶜT) = p.precomputed
    (; ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    rs = p.atmos.rayleigh_sponge

    FT = Spaces.undertype(axes(Y.c))
    one_C3xACT3 = C3(FT(1)) * CT3(FT(1))'

    cv_d = FT(CAP.cv_d(params))
    Δcv_v = FT(CAP.cv_v(params)) - cv_d
    T_0 = FT(CAP.T_0(params))
    R_d = FT(CAP.R_d(params))
    R_v = FT(CAP.R_v(params))
    ΔR_v = R_v - R_d
    e_int_v0 = FT(CAP.e_int_v0(params))
    cp_d = FT(CAP.cp_d(params))
    thermo_params = CAP.thermodynamics_params(params)

    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    ᶜgⁱʲ = Fields.local_geometry_field(Y.c).gⁱʲ
    ᶠgⁱʲ = Fields.local_geometry_field(Y.f).gⁱʲ
    ᶠz = Fields.coordinate_field(Y.f).z
    zmax = Spaces.z_max(axes(Y.f))
    has_q_tot = MatrixFields.has_field(Y, @name(c.ρq_tot))

    # Scalar rows with respect to u₃ and, in a second loop when terrain is
    # active, to uₕ (through the terrain-following contravariant velocity).
    sedimenting_names = sedimenting_tracer_names(Y)
    central_tracer_names = (
        (has_q_tot ? (@name(c.ρq_tot),) : ())...,
        unrolled_map(center_state_name, sedimenting_names)...,
    )
    ∂ᶜρχ_err_∂ᶠu₃s =
        unrolled_map(n -> matrix[n, @name(f.u₃)], central_tracer_names)
    DataLayouts.foreach_column(
        matrix[@name(c.ρ), @name(f.u₃)],
        matrix[@name(c.ρe_tot), @name(f.u₃)],
        Y.c,
        ᶜp,
        ᶜJ,
        ᶠJ,
        ᶠgⁱʲ,
        ∂ᶜρχ_err_∂ᶠu₃s,
    ) do ∂ᶜρ_err_∂ᶠu₃,
    ∂ᶜρe_tot_err_∂ᶠu₃,
    Yc,
    ᶜp,
    ᶜJ,
    ᶠJ,
    ᶠgⁱʲ,
    u₃_blocks
        ᶜχs = (
            (
                MatrixFields.has_field(Yc, @name(ρq_tot)) ?
                ((@. lazy(specific(Yc.ρq_tot, Yc.ρ))),) : ()
            )...,
            unrolled_map(sedimenting_names) do n
                @inline
                return @. lazy(specific(MatrixFields.get_field(Yc, n), Yc.ρ))
            end...,
        )
        ᶠρ = @. lazy(ᶠinterp(Yc.ρ * ᶜJ) / ᶠJ)
        ᶜe_tot = @. lazy(specific(Yc.ρe_tot, Yc.ρ))
        ᶜadv_mat = @. -(ᶜadvdivᵥ_matrix()) * DiagonalMatrixRow(ᶠρ)
        @. ∂ᶜρ_err_∂ᶠu₃ = dtγ * ᶜadv_mat * DiagonalMatrixRow(g³³(ᶠgⁱʲ))
        @. ∂ᶜρe_tot_err_∂ᶠu₃ =
            dtγ *
            (-(ᶜadvdivᵥ_matrix())) *
            DiagonalMatrixRow((ᶠρ * ᶠinterp(ᶜe_tot) + ᶠinterp(ᶜp)) * g³³(ᶠgⁱʲ))
        MatrixFields.unrolled_foreach(u₃_blocks, ᶜχs) do ∂ᶜρχ_err_∂ᶠu₃, ᶜχ
            @inline
            @. ∂ᶜρχ_err_∂ᶠu₃ =
                dtγ * ᶜadv_mat * DiagonalMatrixRow(ᶠinterp(ᶜχ) * g³³(ᶠgⁱʲ))
            return nothing
        end
        return nothing
    end

    if use_derivative(topography_flag)
        ∂ᶜρχ_err_∂ᶜuₕs =
            unrolled_map(n -> matrix[n, @name(c.uₕ)], central_tracer_names)
        DataLayouts.foreach_column(
            matrix[@name(c.ρ), @name(c.uₕ)],
            matrix[@name(c.ρe_tot), @name(c.uₕ)],
            Y.c,
            ᶜp,
            ᶜJ,
            ᶠJ,
            ᶜgⁱʲ,
            ∂ᶜρχ_err_∂ᶜuₕs,
        ) do ∂ᶜρ_err_∂ᶜuₕ,
        ∂ᶜρe_tot_err_∂ᶜuₕ,
        Yc,
        ᶜp,
        ᶜJ,
        ᶠJ,
        ᶜgⁱʲ,
        uₕ_blocks
            ᶜχs = (
                (
                    MatrixFields.has_field(Yc, @name(ρq_tot)) ?
                    ((@. lazy(specific(Yc.ρq_tot, Yc.ρ))),) : ()
                )...,
                unrolled_map(sedimenting_names) do n
                    @inline
                    return @. lazy(
                        specific(MatrixFields.get_field(Yc, n), Yc.ρ),
                    )
                end...,
            )
            ᶠρ = @. lazy(ᶠinterp(Yc.ρ * ᶜJ) / ᶠJ)
            ᶜe_tot = @. lazy(specific(Yc.ρe_tot, Yc.ρ))
            ᶜadv_mat = @. -(ᶜadvdivᵥ_matrix()) * DiagonalMatrixRow(ᶠρ)
            ᶠwinterp_g³ʰ =
                @. ᶠwinterp_matrix(ᶜJ * Yc.ρ) * DiagonalMatrixRow(g³ʰ(ᶜgⁱʲ))
            @. ∂ᶜρ_err_∂ᶜuₕ = dtγ * ᶜadv_mat * ᶠwinterp_g³ʰ
            @. ∂ᶜρe_tot_err_∂ᶜuₕ =
                dtγ *
                (-(ᶜadvdivᵥ_matrix())) *
                DiagonalMatrixRow(ᶠρ * ᶠinterp(ᶜe_tot) + ᶠinterp(ᶜp)) *
                ᶠwinterp_g³ʰ
            MatrixFields.unrolled_foreach(uₕ_blocks, ᶜχs) do ∂ᶜρχ_err_∂ᶜuₕ, ᶜχ
                @inline
                @. ∂ᶜρχ_err_∂ᶜuₕ =
                    dtγ *
                    ᶜadv_mat *
                    DiagonalMatrixRow(ᶠinterp(ᶜχ)) *
                    ᶠwinterp_g³ʰ
                return nothing
            end
            return nothing
        end
    end

    # Loop 2: the u₃ row. Exner-form PGF tendency: grad(Φ) - grad(Φ_r) + cp_d
    # int(θ_v - θ_vr) grad(Π). The reference terms satisfy grad(Φ_r(p)) + cp_d
    # θ_vr(p) grad(Π(p)) ≡ 0 pointwise for ANY p field (Φ_r′ = -cp_d θ_vr Π′ by
    # construction), so their state derivative vanishes identically and the
    # exact linearization carries the full θ_v:
    #   d(PGF)·δχ = cp_d (∂θ_v/∂χ δχ) grad(Π)            [thermal buoyancy]
    #             + cp_d θ_v (κ_d Π / p) grad(∂p/∂χ δχ)  [acoustic]
    #             + cp_d θ_v grad(κ_d Π / p) ∂p/∂χ δχ.   [pressure buoyancy]
    # With grad(κ_d Π/p) = -(1 - κ_d) (κ_d Π/p) grad(p)/p and the equation
    # of state ρ = p^(1-κ_d) p₀^κ_d / (R_d θ_v), i.e.
    #   δρ/ρ = (1 - κ_d) δp/p - δθ_v/θ_v,
    # the two buoyancy terms combine into a single term proportional to the
    # thermodynamic density derivative:
    #   thermal + pressure buoyancy = -cp_d θ_v grad(Π) (∂ρ/∂χ δχ) / ρ.
    # It therefore vanishes identically in the columns perturbed at fixed ρ
    # (ρe_tot, the ρq's, and K through the velocities), where thermal and
    # pressure buoyancy are equal and opposite — cancelling them
    # analytically here avoids computing two large opposing terms — and it
    # reduces to grad(p) δρ/ρ² in the ρ column. Since cp_d θ_v κ_d Π/p =
    # R_m T/p = 1/ρ pointwise, the acoustic factor is the familiar
    # -grad(·)/ρ operator. Sound and gravity waves are thus both treated fully
    # implicitly: acoustics couple ᶠu₃ to every thermodynamic column through
    # ∂p/∂χ, and buoyancy couples it to the ρ column.
    mass_names =
        p.atmos.microphysics_model isa
        Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M} ?
        sedimenting_mass_names(Y) : ()
    ∂ᶠu₃_err_∂ᶜρq(phase) = unrolled_map(
        n -> matrix[@name(f.u₃), center_state_name(n)],
        unrolled_filter(n -> condensate_phase(n) == phase, mass_names),
    )
    phase_consts = unrolled_map((TD.Liquid(), TD.Ice())) do phase
        (condensate_e_int_offset(phase, params), condensate_cv_difference(phase, params))
    end
    I_u₃ = DiagonalMatrixRow(one_C3xACT3)
    ∂ᶠu₃_err_∂ᶜρq_tots =
        has_q_tot ? (matrix[@name(f.u₃), @name(c.ρq_tot)],) : ()

    DataLayouts.foreach_column(
        matrix[@name(f.u₃), @name(c.ρ)],
        matrix[@name(f.u₃), @name(c.ρe_tot)],
        matrix[@name(f.u₃), @name(c.uₕ)],
        matrix[@name(f.u₃), @name(f.u₃)],
        Y.c,
        Y.f.u₃,
        ᶜK,
        ᶜp,
        ᶜT,
        ᶜΦ,
        ᶜq_tot_nonneg,
        ᶜq_liq,
        ᶜq_ice,
        ᶠz,
        ᶜgⁱʲ,
        ∂ᶠu₃_err_∂ᶜρq_tots,
        (∂ᶠu₃_err_∂ᶜρq(TD.Liquid()), ∂ᶠu₃_err_∂ᶜρq(TD.Ice())),
    ) do ∂ᶠu₃_err_∂ᶜρ,
    ∂ᶠu₃_err_∂ᶜρe_tot,
    ∂ᶠu₃_err_∂ᶜuₕ,
    ∂ᶠu₃_err_∂ᶠu₃,
    Yc,
    ᶠu₃,
    ᶜK,
    ᶜp,
    ᶜT,
    ᶜΦ,
    ᶜq_tot_nonneg,
    ᶜq_liq,
    ᶜq_ice,
    ᶠz,
    ᶜgⁱʲ,
    q_tot_cols,
    phase_cols
        (ᶠu₃, ᶜK, ᶜp, ᶜT, ᶜΦ, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶠz, ᶜgⁱʲ) = register_copy((
            ᶠu₃, ᶜK, ᶜp, ᶜT, ᶜΦ, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶠz, ᶜgⁱʲ,
        ))
        ᶜkappa_m = @inline @. lazy(
            TD.gas_constant_air(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) /
            TD.cv_m(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice),
        )
        ᶠp_grad = @. DiagonalMatrixRow(-1 / ᶠinterp(Yc.ρ)) * ᶠgradᵥ_matrix()

        ᶜθ_v = @inline @. lazy(
            theta_v(thermo_params, ᶜT, ᶜp, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice),
        )
        ᶜΠ = @inline @. lazy(TD.exner_given_pressure(thermo_params, ᶜp))
        ᶜ∂p∂ρ = @inline @. lazy(
            ᶜkappa_m * (T_0 * cp_d - ᶜK - ᶜΦ) + (R_d - ᶜkappa_m * cv_d) * ᶜT,
        )
        @. ∂ᶠu₃_err_∂ᶜρ =
            dtγ * (
                ᶠp_grad * DiagonalMatrixRow(ᶜ∂p∂ρ) +
                DiagonalMatrixRow(
                    cp_d * ᶠinterp(ᶜθ_v) * ᶠgradᵥ(ᶜΠ) / ᶠinterp(Yc.ρ),
                ) * ᶠinterp_matrix()
            )
        @. ∂ᶠu₃_err_∂ᶜρe_tot = dtγ * ᶠp_grad * DiagonalMatrixRow(ᶜkappa_m)

        if !isempty(q_tot_cols)
            ᶜ∂p∂ρq_tot = @inline @. lazy(
                ᶜkappa_m * (-e_int_v0 - R_d * T_0 - Δcv_v * (ᶜT - T_0)) +
                ΔR_v * ᶜT,
            )
            ᶠblock_q_tot = @. dtγ * ᶠp_grad * DiagonalMatrixRow(ᶜ∂p∂ρq_tot)
            MatrixFields.unrolled_foreach(q_tot_cols) do ∂ᶠu₃_err_∂ᶜρq_tot
                @inline
                @. ∂ᶠu₃_err_∂ᶜρq_tot = ᶠblock_q_tot
            end
        end

        # The -R_v T term is ∂p/∂q_c at fixed q_tot: condensate replaces vapor,
        # ∂R_m/∂q_c = -R_v (R_m = (1 - q_tot) R_d + q_vap R_v). The species of a
        # phase share one block.
        MatrixFields.unrolled_foreach(
            map(tuple, phase_cols, phase_consts),
        ) do (cols, (e_int_q, ∂cv∂q))
            @inline
            isempty(cols) && return nothing
            ᶜ∂p∂ρq = @inline @. lazy(ᶜkappa_m * (e_int_q - ∂cv∂q * (ᶜT - T_0)) - R_v * ᶜT)
            ᶠblock = @. dtγ * ᶠp_grad * DiagonalMatrixRow(ᶜ∂p∂ρq)
            MatrixFields.unrolled_foreach(cols) do ∂ᶠu₃_err_∂ᶜρq
                @inline
                @. ∂ᶠu₃_err_∂ᶜρq = ᶠblock
            end
            return nothing
        end

        # ∂K/∂uₕ, with the terrain-following part of u³ with topography
        ᶜ∂K∂uₕ =
            use_derivative(topography_flag) ?
            (@inline @. lazy(adjoint(CT12(Yc.uₕ)) + adjoint(ᶜinterp(ᶠu₃)) * g³ʰ(ᶜgⁱʲ))) :
            (@inline @. lazy(adjoint(CT12(Yc.uₕ))))
        @. ∂ᶠu₃_err_∂ᶜuₕ =
            dtγ * ᶠp_grad * DiagonalMatrixRow(-(ᶜkappa_m) * Yc.ρ) *
            DiagonalMatrixRow(ᶜ∂K∂uₕ)
        ∂ᶜK_∂ᶠu₃ = @inline @. lazy(
            ᶜinterp_matrix() * DiagonalMatrixRow(adjoint(CT3(ᶠu₃))) +
            DiagonalMatrixRow(adjoint(CT3(Yc.uₕ))) * ᶜinterp_matrix(),
        )
        if rs isa RayleighSponge
            @. ∂ᶠu₃_err_∂ᶠu₃ =
                dtγ * (
                    ᶠp_grad *
                    DiagonalMatrixRow(-(ᶜkappa_m) * Yc.ρ) *
                    ∂ᶜK_∂ᶠu₃ + DiagonalMatrixRow(
                        -β_rayleigh_u₃(rs, ᶠz, zmax) * (one_C3xACT3,),
                    )
                ) - (I_u₃,)
        else
            @. ∂ᶠu₃_err_∂ᶠu₃ =
                dtγ *
                ᶠp_grad *
                DiagonalMatrixRow(-(ᶜkappa_m) * Yc.ρ) *
                ∂ᶜK_∂ᶠu₃ - (I_u₃,)
        end
    end
    return nothing
end

"""
    update_sedimentation_jacobian!(matrix, Y, p, dtγ)

Update the Jacobian blocks for implicit sedimentation of the condensate
tracers, including the couplings of the sedimenting condensate masses to
`ρq_tot`, `ρe_tot`, and `ρ`.

Each sedimenting tracer's diagonal is initialized to its downward-biased
`ᶜprecipdivᵥ` sedimentation operator minus `I`; Newton iterations correct the
mismatch when the residual uses upwind advection. Each condensate mass
additionally contributes the sedimentation operator to the `ρq_tot` and `ρ`
rows — sedimentation moves moist-air mass — and, weighted by the specific
energy `e_int + Φ + K`, to the `ρe_tot` row. The EDMFX subdomain corrections
to the sedimentation energy flux are treated explicitly and have no Jacobian
counterpart.

Also initializes the `ρtke` diagonal (when `c.ρtke` is present, in both dry
and moist configurations) to its first-order upwind vertical advection operator
minus `I`, and in moist configurations initializes the `ρe_tot` and `ρq_tot`
diagonal blocks to `-I` and the `(ρe_tot, ρq_tot)` block to zero (diffusion
and SGS mass flux accumulate into these). Mutates `matrix` and returns `nothing`.
"""
function update_sedimentation_jacobian!(matrix, Y, p, dtγ)
    ᶜρ = Y.c.ρ
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    FT = Spaces.undertype(axes(Y.c))
    # Zero boundary conditions for the upwind1 matrix: no flux through the top
    # and bottom faces. Used only by the ρtke diagonal block.
    ᶠset_upwind1_bcs = Operators.SetBoundaryOperator(;
        top = Operators.SetValue(zero(BidiagonalMatrixRow{CT3{FT}})),
        bottom = Operators.SetValue(zero(BidiagonalMatrixRow{CT3{FT}})),
    )
    (; ᶠu³) = p.precomputed

    if MatrixFields.has_field(Y, @name(c.ρtke))
        # Advection derivative with respect to `ρtke` at fixed `ρ`; the
        # `ρ`-dependence of `ᶠρ` and `tke = ρtke / ρ` is omitted from
        # `(ρtke, ρ)`, matching the frozen-`ρ` diffusion blocks.
        DataLayouts.foreach_column(
            matrix[@name(c.ρtke), @name(c.ρtke)],
            ᶜρ,
            ᶜJ,
            ᶠJ,
            ᶠu³,
        ) do ∂ᶜρtke_diag, ᶜρ_col, ᶜJ_col, ᶠJ_col, ᶠu³_col
            ᶠρ_col = @. ᶠinterp(ᶜρ_col * ᶜJ_col) / ᶠJ_col
            @. ∂ᶜρtke_diag =
                dtγ *
                (-(ᶜadvdivᵥ_matrix())) *
                (
                    DiagonalMatrixRow(ᶠρ_col) *
                    ᶠset_upwind1_bcs(ᶠupwind1_matrix(ᶠu³_col))
                ) *
                DiagonalMatrixRow(1 / ᶜρ_col) - (I,)
            return nothing
        end
    end

    p.atmos.microphysics_model isa DryModel && return nothing

    ∂ᶜρe_tot_err_∂ᶜρe_tot = matrix[@name(c.ρe_tot), @name(c.ρe_tot)]
    ∂ᶜρe_tot_err_∂ᶜρq_tot = matrix[@name(c.ρe_tot), @name(c.ρq_tot)]
    ∂ᶜρq_tot_err_∂ᶜρq_tot = matrix[@name(c.ρq_tot), @name(c.ρq_tot)]
    zero_row = zero(eltype(∂ᶜρe_tot_err_∂ᶜρe_tot))
    DataLayouts.foreach_column(
        ∂ᶜρe_tot_err_∂ᶜρe_tot,
        ∂ᶜρe_tot_err_∂ᶜρq_tot,
        ∂ᶜρq_tot_err_∂ᶜρq_tot,
    ) do ∂ᶜρe_tot_err_∂ᶜρe_tot,
    ∂ᶜρe_tot_err_∂ᶜρq_tot,
    ∂ᶜρq_tot_err_∂ᶜρq_tot
        @. ∂ᶜρe_tot_err_∂ᶜρe_tot = (zero_row,) - (I,)
        @. ∂ᶜρe_tot_err_∂ᶜρq_tot = (zero_row,)
        @. ∂ᶜρq_tot_err_∂ᶜρq_tot = (zero_row,) - (I,)
        return nothing
    end

    ρχ_names = sedimenting_tracer_names(Y)
    isempty(ρχ_names) && return nothing

    (; params) = p
    (; ᶜΦ, ᶠ∂ξ³∂x³) = p.core
    (; ᶜu, ᶜT) = p.precomputed
    thermo_params = CAP.thermodynamics_params(params)

    # Condensate masses carry their diagonal and their ρq_tot, ρ, and ρe_tot
    # columns into the loop; the other sedimenting tracers only their diagonal.
    # `ᶜwₚ_jac` is the running column max of `ᶜwₚ` for cloud ice (including P3
    # rime mass/volume and ice number), rain mass, snow mass, and rain number
    # (so the super-diagonal does not collapse where the species is empty or
    # negative under `Chen2022` / P3 fall speeds), and the pointwise `ᶜwₚ` for
    # cloud liquid and cloud-liquid number, which fall in the Stokes/fixed
    # regime (`CFL_sed ≪ 1`). The pointwise `ᶜwₚ` is passed separately for the
    # sedimentation kinetic energy carried into `ρe_tot`.
    mass_names = unrolled_filter(n -> !isnothing(condensate_phase(n)), ρχ_names)
    other_names = unrolled_filter(n -> isnothing(condensate_phase(n)), ρχ_names)
    ᶜw(ρχ_name) =
        MatrixFields.get_field(p.precomputed, sedimentation_velocity_name(ρχ_name))
    # Borrow `ᶜtemp_scalar_2`..`ᶜtemp_scalar_6` (all free until later
    # diffusion-Jacobian work) for the column maxes of `ᶜwᵣ`, `ᶜwₛ`, `ᶜwₙᵣ`,
    # `ᶜwᵢ`, and `ᶜwnᵢ`.
    ᶜwᵣ_max = p.scratch.ᶜtemp_scalar_3
    ᶜwₛ_max = p.scratch.ᶜtemp_scalar_4
    ᶜwₙᵣ_max = p.scratch.ᶜtemp_scalar_5
    ᶜwᵢ_max = p.scratch.ᶜtemp_scalar_6
    ᶜwnᵢ_max = p.scratch.ᶜtemp_scalar_2
    if MatrixFields.has_field(Y.c, @name(ρq_rai))
        fill_column_max!(ᶜwᵣ_max, p.precomputed.ᶜwᵣ)
    end
    if MatrixFields.has_field(Y.c, @name(ρq_sno))
        fill_column_max!(ᶜwₛ_max, p.precomputed.ᶜwₛ)
    end
    if MatrixFields.has_field(Y.c, @name(ρn_rai))
        fill_column_max!(ᶜwₙᵣ_max, p.precomputed.ᶜwₙᵣ)
    end
    if MatrixFields.has_field(Y.c, @name(ρq_icl))
        fill_column_max!(ᶜwᵢ_max, p.precomputed.ᶜwᵢ)
    end
    if MatrixFields.has_field(Y.c, @name(ρn_ice))
        fill_column_max!(ᶜwnᵢ_max, p.precomputed.ᶜwnᵢ)
    end
    ᶜw_jac(ρχ_name) =
        ρχ_name == @name(ρq_rai) ? ᶜwᵣ_max :
        ρχ_name == @name(ρq_sno) ? ᶜwₛ_max :
        ρχ_name == @name(ρn_rai) ? ᶜwₙᵣ_max :
        (
            ρχ_name == @name(ρq_icl) ||
            ρχ_name == @name(ρq_rim) ||
            ρχ_name == @name(ρb_rim)
        ) ? ᶜwᵢ_max :
        ρχ_name == @name(ρn_ice) ? ᶜwnᵢ_max : ᶜw(ρχ_name)
    mass_args = unrolled_map(mass_names) do ρχ_name
        s = center_state_name(ρχ_name)
        (
            matrix[s, s],
            matrix[@name(c.ρq_tot), s],
            matrix[@name(c.ρ), s],
            matrix[@name(c.ρe_tot), s],
            ᶜw(ρχ_name),
            ᶜw_jac(ρχ_name),
        )
    end
    other_args = unrolled_map(other_names) do ρχ_name
        s = center_state_name(ρχ_name)
        (matrix[s, s], ᶜw_jac(ρχ_name))
    end

    DataLayouts.foreach_column(
        ᶜρ,
        ᶜJ,
        ᶠJ,
        ᶜT,
        ᶜΦ,
        ᶜu,
        ᶠ∂ξ³∂x³,
        mass_args,
        other_args,
    ) do ᶜρ_col,
    ᶜJ_col,
    ᶠJ_col,
    ᶜT_col,
    ᶜΦ_col,
    ᶜu_col,
    ᶠ∂ξ³∂x³_col,
    mass_groups,
    other_groups
        (ᶜρ_col, ᶜJ_col, ᶠJ_col, ᶜT_col, ᶜΦ_col, ᶜu_col, ᶠ∂ξ³∂x³_col) = register_copy((
            ᶜρ_col, ᶜJ_col, ᶠJ_col, ᶜT_col, ᶜΦ_col, ᶜu_col, ᶠ∂ξ³∂x³_col,
        ))
        ᶠρ_col = @. ᶠinterp(ᶜρ_col * ᶜJ_col) / ᶠJ_col
        ᶜbidiag = @. dtγ * (-(ᶜprecipdivᵥ_matrix())) * DiagonalMatrixRow(ᶠρ_col)
        # Although the residual clamps the sedimentation flux of a negative cell
        # to zero (`specific_nonneg`, zero exact derivative), `ᶠband` keeps
        # `ᶜwₚ_jac` in empty and negative cells — including level 1, where
        # `dz_bottom` gives the largest sedimentation Courant number in the
        # column — so precipitation arriving from above at `CFL_sed > 1`
        # traverses them in the same stage rather than piling up. This matches
        # the operator `M_μ` of `updraft_sedimentation_rate!`.
        # TODO: Investigate using `w_base` at level 1 where `ρq_1^g > 0` and
        # `0` where `ρq_1^g ≤ 0` (matching `_precip_lin_nt`) so subcloud
        # evaporation cannot drive `F_sfc` upward, once multi-cell shaft arrival
        # into an empty bottom cell is verified on coupled 3D runs.
        @inline ᶠband(ᶜwₚ_jac) = @inline @. lazy(
            DiagonalMatrixRow(CT3(ᶠ∂ξ³∂x³_col)) *
            (ᶠtop_bias_matrix() * DiagonalMatrixRow(-(ᶜwₚ_jac) / ᶜρ_col)),
        )
        MatrixFields.unrolled_foreach(other_groups) do (∂ᶜρχ_diag, ᶜwₚ_jac)
            @inline
            ᶜwₚ_jac = register_copy(ᶜwₚ_jac)
            @. ∂ᶜρχ_diag = ᶜbidiag * $(ᶠband(ᶜwₚ_jac)) - (I,)
            return nothing
        end
        ᶜuvw = @. Geometry.UVWVector(ᶜu_col) # converted once for every species
        MatrixFields.unrolled_foreach(
            map(tuple, mass_names, mass_groups),
        ) do (
            ρχ_name,
            (∂ᶜρχ_diag, ∂ᶜρq_tot_col, ∂ᶜρ_col, ∂ᶜρe_tot_col, ᶜwₚ, ᶜwₚ_jac),
        )
            @inline
            ᶜwₚ_jac = register_copy(ᶜwₚ_jac)
            e_int_func = internal_energy_function(condensate_phase(ρχ_name))
            ᶜsed_op = @. ᶜbidiag * $(ᶠband(ᶜwₚ_jac))
            @. ∂ᶜρχ_diag = ᶜsed_op - (I,)
            # Sedimentation moves (moist air) mass: the same vtt is added to
            # Yₜ.c.ρ and Yₜ.c.ρq_tot in `vertical_advection_of_water_tendency!`.
            @. ∂ᶜρq_tot_col = ᶜsed_op
            @. ∂ᶜρ_col = ᶜsed_op
            # Only the grid-mean sedimentation energy flux (specific energy
            # e_int + Φ + Kin) is included here. The EDMFX subdomain corrections
            # to the sedimentation energy flux in
            # `vertical_advection_of_water_tendency!`, which replace the
            # grid-mean thermodynamic state with updraft/environment states, are
            # treated explicitly — a convergence-rate approximation in EDMF
            # columns with heavy sedimentation. `ᶜwₚ` (pointwise) multiplies
            # the specific kinetic energy of the falling condensate; the column-
            # max substitution is Jacobian-only and never enters the tendency.
            @. ∂ᶜρe_tot_col =
                ᶜsed_op * DiagonalMatrixRow(
                    e_int_func(thermo_params, ᶜT_col) + ᶜΦ_col + $(Kin(ᶜwₚ, ᶜuvw)),
                )
            return nothing
        end
    end
    return nothing
end

"""
    eddy_diffusivity_coefficients!(Y, p)

Return the center-space eddy diffusivity and viscosity used by the non-EDMF
implicit diffusion Jacobian, as a `NamedTuple` `(; ᶜK_u, ᶜK_h)` [m²/s].

May write to `p.scratch.ᶜtemp_scalar_3`. For the Smagorinsky closure it reads the
`ᶜνₜ_v` and `ᶜD_v` refreshed by `set_implicit_precomputed_quantities!` at the
current Newton iterate (this function only runs with `diff_mode == Implicit()`).
Both fields are `nothing` for `AbstractEDMF` configurations, whose grid-mean
diffusion Jacobian instead uses the face-native `ᶠK_h` and `ᶠK_u` from
`set_face_diffusivities!` (see `update_diffusion_jacobian!` and
`update_sgs_diffusion_and_entr_detr_jacobian!`).
"""
function eddy_diffusivity_coefficients!(Y, p)
    (; vertical_diffusion, smagorinsky_lilly) = p.atmos
    (; ᶜp) = p.precomputed
    ᶜK_u = ᶜK_h = nothing
    if vertical_diffusion isa DecayWithHeightDiffusion
        ᶜK_h = p.scratch.ᶜtemp_scalar_3
        ᶜK_h .= ᶜcompute_eddy_diffusivity_coefficient(Y.c.ρ, vertical_diffusion)
        ᶜK_u = ᶜK_h
    elseif vertical_diffusion isa VerticalDiffusion
        ᶜK_h = p.scratch.ᶜtemp_scalar_3
        ᶜK_h .= ᶜcompute_eddy_diffusivity_coefficient(Y.c.uₕ, ᶜp, vertical_diffusion)
        ᶜK_u = ᶜK_h
    elseif is_smagorinsky_vertical(smagorinsky_lilly)
        ᶜK_u = p.precomputed.ᶜνₜ_v
        ᶜK_h = p.precomputed.ᶜD_v
    end
    return (; ᶜK_u, ᶜK_h)
end

"""
    update_diffusion_jacobian!(matrix, Y, p, dtγ, diffusion_flag, eddy_diffusivities)

Update the Jacobian blocks for implicit vertical diffusion of the grid-scale
scalars (including TKE dissipation) and of `uₕ`.

No-op when `diffusion_flag` is `IgnoreDerivative()`. `eddy_diffusivities` is
the `NamedTuple` returned by `eddy_diffusivity_coefficients!`; its center
diffusivities are used only for the non-EDMF closures, since `AbstractEDMF`
configurations use the face-native `ᶠK_h` and `ᶠK_u`. The face
interpolation of the diffusivity matches the corresponding tendency in each
case (harmonic mean for `VerticalDiffusion` and `DecayWithHeightDiffusion`,
arithmetic for Smagorinsky, face-native for EDMF).

The blocks accumulate into the diagonals initialized by
`update_sedimentation_jacobian!` (including `(ρtke, ρtke)`), except for the
`(ρtke, ρ)` block, the passive tracer diagonals, the `(uₕ, uₕ)` block, and — in dry configurations —
the `ρe_tot` diagonal, which are assigned here. The diffusive enthalpy flux
`F_h = -ρ K_h [c_p ∇T + ∇Φ + (h_v + Φ) ∇q_t + (h_l - h_v) ∇q_l + (h_i - h_v) ∇q_i]`
(`add_sensible_heat_diffusionᵥ!`, `add_water_enthalpy_diffusionᵥ!`) is
differentiated with its heat-capacity and enthalpy coefficients frozen, holding
the rain and snow contributions to `q_t = q_tot_eff`, the equilibrium condensate
partition, and the diffusivities fixed; under the vertical LES closure, rain and
snow diffuse and enter as liquid and ice water. The
ρ-dependence of the diffusive fluxes and the `∂l_mix/∂tke` chain term in the
TKE dissipation derivative are likewise neglected; these are convergence-rate
approximations only, since the tendencies themselves are exact.

Runs in one column loop, mutates `matrix`, and returns `nothing`.
"""
function update_diffusion_jacobian!(
    matrix,
    Y,
    p,
    dtγ,
    diffusion_flag,
    eddy_diffusivities,
)
    use_derivative(diffusion_flag) || return nothing
    (; params, dt) = p
    (; ᶜΦ) = p.core
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    (; turbconv_model, microphysics_model, vertical_diffusion) = p.atmos
    (; ᶜK_u, ᶜK_h) = eddy_diffusivities
    FT = Spaces.undertype(axes(Y.c))
    T_0 = FT(CAP.T_0(params))
    Δcv_v = FT(CAP.cv_v(params)) - FT(CAP.cv_d(params))
    e_int_v0 = FT(CAP.e_int_v0(params))
    thermo_params = CAP.thermodynamics_params(params)
    c_d = tke_dissipation_coefficient(CAP.turbconv_params(params))
    is_in_Y(name) = MatrixFields.has_field(Y, name)
    # The vertical LES closure also diffuses precipitation, as liquid and ice
    # water in the enthalpy flux (see ᶜdiffusing_water_phases).
    precipitation = is_smagorinsky_vertical(p.atmos.smagorinsky_lilly)
    precipitation_val = Val(precipitation)

    # Face diffusivities, consistent with the diffusive tendencies:
    # - AbstractEDMF: the face-native ᶠK_h/ᶠK_u (see
    #   set_face_diffusivities! and edmfx_sgs_diffusive_flux_tendency!),
    #   treated as frozen coefficients (no ∂K/∂state terms). For
    #   PrognosticEDMFX, the grid-mean diffusive flux is the subdomain sum
    #   a⁰ F⁰ + Σⱼ aʲ Fʲ; since ∂χ⁰/∂(ρχ) = 1/ρa⁰ at fixed updraft state, the
    #   (1 - aʲ) factors in ᶠinterp(ρa⁰) and 1/ρa⁰ cancel when draft area is
    #   vertically uniform, so the grid-mean diagonal uses ᶠinterp(ρ) * ᶠK_h
    #   while omitting the (ρχ, χʲ) off-diagonal blocks (block-triangular
    #   solver structure).
    # - VerticalDiffusion/DecayWithHeightDiffusion: harmonic-mean face
    #   interpolation of the center K (see
    #   vertical_diffusion_boundary_layer_tendency!).
    # - Smagorinsky: arithmetic interpolation, matching its tendency.
    # ᶠK_h/ᶠK_u exist only for AbstractEDMF (see precomputed_quantities);
    # the other closures use the center ᶜK_h/ᶜK_u.
    ϵK = eps(FT)
    (K_h, K_u, ᶠρK) =
        if turbconv_model isa AbstractEDMF
            (
                p.precomputed.ᶠK_h,
                p.precomputed.ᶠK_u,
                @inline((ᶠρ, ᶠK) -> @inline @. lazy(ᶠρ * ᶠK)),
            )
        elseif precipitation
            (ᶜK_h, ᶜK_u, @inline((ᶠρ, ᶜK) -> @inline @. lazy(ᶠρ * ᶠinterp(ᶜK))))
        else
            (
                ᶜK_h,
                ᶜK_u,
                @inline((ᶠρ, ᶜK) -> @inline @. lazy(ᶠρ / ᶠinterp(1 / max(ᶜK, ϵK)))),
            )
        end

    # The cloud condensates enter ρe_tot through the temperature and the water
    # enthalpy; the diffusing water species and the passive tracers diffuse down
    # their own gradients.
    cond_names =
        microphysics_model isa NonEquilibriumMicrophysics ?
        unrolled_filter(
            n -> MatrixFields.has_field(Y.c, n),
            precipitation ? gs_sedimenting_mass_candidates :
            (@name(ρq_lcl), @name(ρq_icl)),
        ) : ()
    cond_cols = unrolled_map(
        n -> matrix[@name(c.ρe_tot), center_state_name(n)],
        cond_names,
    )
    cond_consts = unrolled_map(cond_names) do ρq_name
        phase = condensate_phase(ρq_name)
        (
            condensate_e_int_offset(phase, params),
            condensate_cv_difference(phase, params),
            enthalpy_function(phase),
        )
    end
    self_block(n) = matrix[center_state_name(n), center_state_name(n)]
    water_diags = unrolled_map(
        self_block,
        unrolled_filter(
            n -> MatrixFields.has_field(Y.c, n),
            (
                @name(ρq_tot),
                (
                    microphysics_model isa NonEquilibriumMicrophysics ?
                    unrolled_map(last, diffused_water_species(precipitation)) :
                    ()
                )...,
            ),
        ),
    )
    q_tot_blocks =
        is_in_Y(@name(c.ρq_tot)) ?
        (matrix[@name(c.ρe_tot), @name(c.ρq_tot)],) : ()
    tke_args =
        is_in_Y(@name(c.ρtke)) ?
        (
            matrix[@name(c.ρtke), @name(c.ρ)],
            matrix[@name(c.ρtke), @name(c.ρtke)],
            p.precomputed.ᶜl_mix,
        ) : ()
    uₕ_blocks =
        !isnothing(turbconv_model) ||
        !disable_momentum_vertical_diffusion(vertical_diffusion) ?
        (matrix[@name(c.uₕ), @name(c.uₕ)],) : ()

    DataLayouts.foreach_column(
        matrix[@name(c.ρe_tot), @name(c.ρe_tot)],
        q_tot_blocks,
        uₕ_blocks,
        Y.c,
        K_h,
        K_u,
        ᶜT,
        ᶜΦ,
        ᶜq_tot_nonneg,
        ᶜq_liq,
        ᶜq_ice,
        cond_cols,
        water_diags,
        unrolled_map(self_block, passive_gs_tracer_names(Y)),
        tke_args,
    ) do ∂ᶜρe_tot_err_∂ᶜρe_tot,
    q_tot_group,
    uₕ_group,
    Yc,
    K_h,
    K_u,
    ᶜT,
    ᶜΦ,
    ᶜq_tot_nonneg,
    ᶜq_liq,
    ᶜq_ice,
    cond_col_group,
    water_group,
    passive_group,
    tke_group
        ᶠρ = @. ᶠinterp(Yc.ρ)
        ᶠρK_h = ᶠρK(ᶠρ, K_h)
        ᶠdif_h = @inline @. lazy(DiagonalMatrixRow(ᶠρK_h) * ᶠgradᵥ_matrix())
        ᶜdif_h_mat = @. ᶜadvdivᵥ_matrix() * ᶠdif_h
        # The sensible-heat operator ∇·(ρ K_h c_p ∇·), with c_p the heat
        # capacity of the diffusing mixture (ᶜcp_diffusing!, the constant c_pd in
        # dry configurations) interpolated to faces as in
        # add_sensible_heat_diffusionᵥ!.
        ᶜcp = ᶜcp_diffusing!(
            nothing,
            thermo_params,
            diffusing_water_phases(
                Yc, ᶜq_liq, ᶜq_ice, microphysics_model, precipitation_val,
            ),
        )
        ᶠdif_T =
            ᶜcp isa Number ? (@inline @. lazy(ᶜcp * ᶠdif_h)) :
            (@inline @. lazy(DiagonalMatrixRow(ᶠinterp(ᶜcp)) * ᶠdif_h))
        ᶜdif_T_mat = @. ᶜadvdivᵥ_matrix() * ᶠdif_T
        ᶠρK_u = ᶠρK(ᶠρ, K_u)
        ᶠdif_u = @inline @. lazy(DiagonalMatrixRow(ᶠρK_u) * ᶠgradᵥ_matrix())
        ᶜdif_u_mat = @. ᶜadvdivᵥ_matrix() * ᶠdif_u
        ᶜcv_m = @inline @. lazy(
            TD.cv_m(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice),
        )

        # Jacobian of the diffusive enthalpy flux
        #   F_h = -ρ K_h [c_p ∇T + ∇Φ + (h_v + Φ) ∇q_tot_eff + (h_l - h_v) ∇q_lcl +
        #                 (h_i - h_v) ∇q_icl]
        # (see edmfx_sgs_diffusive_flux_tendency!,
        # vertical_diffusion_boundary_layer_tendency!, and
        # vertical_smagorinsky_lilly_tendency!). The Jacobian includes the
        # (ρe_tot, ρq_tot) and (ρe_tot, ρq_lcl / ρq_icl) cross-terms from both
        # the temperature sensitivity at fixed e_tot (through the sensible-heat
        # operator ᶜdif_T_mat) and the water-phase enthalpy transport, while
        # treating c_p and q_tot_eff's rain/snow terms as frozen. The SGS
        # mass-flux enthalpy Jacobian (update_sgs_massflux_jacobian!) is
        # separate and transports whole parcels at h_tot.
        #
        # The diffusive fluxes' own ρ-dependence — through χ = ρχ/ρ and the ρ
        # factor in ρ K ∇χ, and through the Yₜ.c.ρ counterpart of the ρq_tot
        # diffusion — is neglected, like the other frozen-coefficient
        # approximations in this Jacobian (convergence-rate impact only; the
        # tendencies are exact), so there are no (ρe_tot, ρ) or (ρq_tot, ρ)
        # blocks.
        # In dry configurations, the ρe_tot diagonal is initialized here (moist
        # configurations initialize it in update_sedimentation_jacobian!).
        if microphysics_model isa DryModel
            @. ∂ᶜρe_tot_err_∂ᶜρe_tot =
                dtγ * ᶜdif_T_mat * DiagonalMatrixRow(1 / (ᶜcv_m * Yc.ρ)) - (I,)
        else
            @. ∂ᶜρe_tot_err_∂ᶜρe_tot +=
                dtγ * ᶜdif_T_mat * DiagonalMatrixRow(1 / (ᶜcv_m * Yc.ρ))
        end
        ᶜh_vap = @inline @. lazy(TD.enthalpy_vapor(thermo_params, ᶜT))
        if !isempty(q_tot_group)
            (∂ᶜρe_tot_err_∂ᶜρq_tot,) = q_tot_group
            # ∂F/∂q_tot: T changes at fixed e_tot (through cv_m and e_int_v0),
            # and the vapor-gradient term carries h_tot,v = h_v + Φ.
            ᶜh_coeff_q_tot = @. (ᶜh_vap + ᶜΦ) / Yc.ρ
            ᶜT_coeff_q_tot = @. -(e_int_v0 + Δcv_v * (ᶜT - T_0)) / (ᶜcv_m * Yc.ρ)
            @. ∂ᶜρe_tot_err_∂ᶜρq_tot +=
                dtγ * (
                    ᶜdif_h_mat * DiagonalMatrixRow(ᶜh_coeff_q_tot) +
                    ᶜdif_T_mat * DiagonalMatrixRow(ᶜT_coeff_q_tot)
                )
        end
        # ρq_tot and the diffusing microphysics species diffuse down their own
        # gradients with ρ·K_h (see add_moisture_diffusionᵥ!); accumulate onto
        # the diagonals initialized by update_sedimentation_jacobian!. For the
        # blended cloud-species flux (add_cloud_species_diffusionᵥ!), whose
        # self-diagonal is (1 - λ) + λ C χ γ_μ / (1 + C γ) ≤ 1 times this one,
        # the self-diffusion diagonal is an upper bound of the same sign.
        ᶜdif_q_diag = @. dtγ * ᶜdif_h_mat * DiagonalMatrixRow(1 / Yc.ρ)
        MatrixFields.unrolled_foreach(water_group) do ∂ᶜρχ_err_∂ᶜρχ
            @inline
            @. ∂ᶜρχ_err_∂ᶜρχ += ᶜdif_q_diag
        end
        # Passive (non-water) grid-scale tracers are diffused with ρ·K_h under
        # both EDMF and non-EDMF vertical diffusion (see
        # edmfx_sgs_diffusive_flux_tendency! and
        # vertical_diffusion_boundary_layer_tendency!). Their diagonals receive
        # no other implicit contributions, so they are initialized here.
        MatrixFields.unrolled_foreach(passive_group) do ∂ᶜρχ_err_∂ᶜρχ
            @inline
            @. ∂ᶜρχ_err_∂ᶜρχ = ᶜdif_q_diag - (I,)
        end

        # ∂F/∂q_cond at fixed q_tot: vapor→condensate conversion changes T
        # (latent heating enters the sensible-heat flux) and moves
        # water-gradient enthalpy from h_tot,v to h_tot,cond (the Φ parts
        # cancel).
        MatrixFields.unrolled_foreach(
            map(tuple, cond_consts, cond_col_group),
        ) do ((e_int_q, ∂cv∂q, h_cond_func), ∂ᶜρe_tot_err_∂ᶜρq)
            @inline
            ᶜh_coeff = @. (h_cond_func(thermo_params, ᶜT) - ᶜh_vap) / Yc.ρ
            ᶜT_coeff = @. (e_int_q - ∂cv∂q * (ᶜT - T_0)) / (ᶜcv_m * Yc.ρ)
            @. ∂ᶜρe_tot_err_∂ᶜρq +=
                dtγ * (
                    ᶜdif_h_mat * DiagonalMatrixRow(ᶜh_coeff) +
                    ᶜdif_T_mat * DiagonalMatrixRow(ᶜT_coeff)
                )
        end

        if !isempty(tke_group)
            (∂ᶜρtke_err_∂ᶜρ, ∂ᶜρtke_err_∂ᶜρtke, ᶜl_mix) = tke_group
            ᶜtke = @inline @. lazy(specific(Yc.ρtke, Yc.ρ))
            # The dissipation derivative differentiates c_d √tke / l_mix with
            # respect to tke at the frozen master mixing length (see
            # set_precomputed_quantities!), although l_mix itself depends on
            # tke (through l_TKE and l_N). Like the frozen K_h/K_u
            # coefficients, this omits a ∂l_mix/∂tke chain term — a
            # convergence-rate approximation that is largest in the strongly
            # stable cells where l_N ∝ √tke dominates the mixing length.
            # The TKE dissipation rate c_d √tke / l_mix and its derivative with respect to
            # tke, as pointwise functions. `max(l_mix, 1)` matches `tke_dissipation` in `edmfx_tke.jl`: the
            # floor is applied at the point of division (dissipation only), not on the
            # master mixing length itself.
            tke_diss_rate =
                (tke, l_mix) ->
                    tke >= 0 ? c_d * sqrt(tke) / max(l_mix, one(l_mix)) :
                    1 / typeof(tke)(dt)
            ∂tke_diss_rate_∂tke =
                (tke, l_mix) ->
                    tke > 0 ? c_d / (2 * max(l_mix, one(l_mix)) * sqrt(tke)) : zero(tke)
            ᶜdiss_diag = @. Yc.ρtke * ∂tke_diss_rate_∂tke(ᶜtke, ᶜl_mix)
            @. ∂ᶜρtke_err_∂ᶜρ =
                dtγ *
                DiagonalMatrixRow(ᶜdiss_diag) *
                DiagonalMatrixRow(ᶜtke / Yc.ρ)
            @. ∂ᶜρtke_err_∂ᶜρtke +=
                dtγ * (
                    (ᶜdif_u_mat - DiagonalMatrixRow(ᶜdiss_diag)) *
                    DiagonalMatrixRow(1 / Yc.ρ) -
                    DiagonalMatrixRow(tke_diss_rate(ᶜtke, ᶜl_mix))
                )
        end
        MatrixFields.unrolled_foreach(uₕ_group) do ∂ᶜuₕ_err_∂ᶜuₕ
            @inline
            @. ∂ᶜuₕ_err_∂ᶜuₕ =
                dtγ * DiagonalMatrixRow(1 / Yc.ρ) * ᶜdif_u_mat - (I,)
        end
    end
    return nothing
end

"""
    sgs_upwinding_operators(FT, upwinding)

Return the first-order upwinding operator and its matrix counterpart for
implicit SGS vertical advection, as a `NamedTuple`
`(; ᶠupwind, ᶠset_upwind_bcs, ᶠupwind_matrix, ᶠset_upwind_matrix_bcs)`.

`upwinding` is `Val(:first_order)` or `Val(:none)`; the Jacobian uses
`ᶠupwind1` and a bidiagonal row for both, since the central reconstruction has
no monotone Jacobian counterpart in the updraft solve. The `ᶠset_*_bcs`
operators wrap the upwind operator and its matrix to give them well-defined
zero boundary values.

The `upwinding` argument comes from the `edmfx_upwinding` numerics option,
which `edmfx_sgs_vertical_advection_tendency!` uses for the reconstruction.
"""
function sgs_upwinding_operators(FT, upwinding)
    ᶠupwind = ᶠupwind1
    ᶠset_upwind_bcs = Operators.SetBoundaryOperator(;
        top = Operators.SetValue(zero(CT3{FT})),
        bottom = Operators.SetValue(zero(CT3{FT})),
    ) # Need to wrap ᶠupwind in this for well-defined boundaries.
    ᶠupwind_matrix = ᶠupwind1_matrix
    ᶠset_upwind_matrix_bcs = Operators.SetBoundaryOperator(;
        top = Operators.SetValue(zero(BidiagonalMatrixRow{CT3{FT}})),
        bottom = Operators.SetValue(zero(BidiagonalMatrixRow{CT3{FT}})),
    ) # Need to wrap ᶠupwind_matrix in this for well-defined boundaries.
    return (; ᶠupwind, ᶠset_upwind_bcs, ᶠupwind_matrix, ᶠset_upwind_matrix_bcs)
end

# Accumulator of `fill_jacobian_updraft_velocity!`: the predicted velocity `w` of
# a face, raised to the velocity that the face below carries into it in one
# implicit upwind step, `w_below C / (1 + C)` with `C = w_below / (Δz / dtγ)`,
# and zero where the predicted velocity vanishes (an updraft top).
@inline segmented_carried_velocity(w_below, (w, Δz_over_dtγ)) = ifelse(
    w > zero(w),
    max(w, w_below^2 / (w_below + Δz_over_dtγ)),
    zero(w),
)

"""
    fill_jacobian_updraft_velocity!(Y, p, dtγ)

Fill `p.precomputed.ᶠwʲ_maxs` with the velocity [m/s] that the implicit Jacobian
advects the updraft equations with, swept bottom-up from zero as

    w_jac[k] = max(w_pred[k], w_jac[k-1] C / (1 + C))   (w_pred[k] > 0),
    w_jac[k] = 0                                        (w_pred[k] = 0),
    C = w_jac[k-1] dtγ / Δz[k],

where `Δz[k]` is the spacing at face `k` and

    w_pred = w⁺ + dtγ b⁺ / (1 + dtγ (r_lin + 2 r_quad w⁺))

is the velocity after a Newton step of the `u₃` equation driven by buoyancy
alone: `w⁺ = max(w, 0)` is the updraft velocity of the Newton iterate from its
own `u₃ʲ`, `b⁺` the positive part of its buoyancy acceleration, and `r_lin` and
`r_quad w⁺` the linear and linearized quadratic drag rates of the `u₃` equation
(`u₃_linear_sink_rate` and `u₃_quadratic_sink_rate`). The horizontal wind's
component across sloping levels is left out, since the residual and the blocks
upwind it separately.

With first-order upwinding, a Jacobian velocity at least as large as the
residual's keeps each Newton step monotone at any Courant number, and
`w_jac ≥ w_pred ≥ w⁺`. The buoyancy term covers the acceleration within the
step: the `u₃` rows have no buoyancy blocks, so the step gives `u₃` the buoyancy
kick of the iterate, and the `(ρa, u₃)` block then moves `ρa` out of each cell
by `dtγ ρa Δu³`, which removes more than the cell holds once the Courant number
of the velocity increment exceeds `1 + dtγ u³_jac`. A Jacobian velocity at least
as large as the velocity after the step keeps that number below the bound.

The carried term covers an updraft that moves faster further down:
`w_jac[k-1] C / (1 + C)` is what a backward-Euler upwind step of the
kinetic-energy advection carries from the face below into a face at rest, about
`C w_jac[k-1]` at small Courant numbers and `w_jac[k-1]` at large ones. Nothing
is carried across a face where the predicted velocity vanishes, where the iterate
is at rest and the buoyancy is not positive (an updraft top): the residual
carries no updraft mass into the cells above it, so the Jacobian does not
couple them to the updraft below.

A whole-field sweep, outside any column loop: `column_accumulate!` launches its
own kernel. No-op unless `p.atmos.turbconv_model` is a `PrognosticEDMFX`.
Mutates `p.precomputed.ᶠwʲ_maxs` and returns `nothing`.
"""
function fill_jacobian_updraft_velocity!(Y, p, dtγ)
    (; turbconv_model) = p.atmos
    turbconv_model isa PrognosticEDMFX || return nothing
    (; params) = p
    (; ᶜρʲs, ᶠwʲ_maxs, ᶜρ_ref_excess) = p.precomputed
    (; ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs, ᶜturb_entrʲs) = p.precomputed
    (; ᶠgradᵥ_ᶜΦ) = p.core
    FT = Spaces.undertype(axes(Y.c))
    dtγ_FT = FT(dtγ)
    (zero_FT, one_FT) = (zero(FT), one(FT))
    turbconv_params = CAP.turbconv_params(params)
    α_b = CAP.pressure_normalmode_buoy_coeff1(turbconv_params)
    α_d_all = CAP.pressure_normalmode_drag_coeff(turbconv_params)
    a_min = CAP.min_area(turbconv_params)
    a_max = CAP.max_area(turbconv_params)
    c_R_all = CAP.pressure_drag_plume_radius_slope(turbconv_params)
    R_max_all = CAP.pressure_drag_plume_radius_max(turbconv_params)
    scale_height = CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params)
    nh_pressure = p.atmos.edmfx_model.nh_pressure
    ᶜz = Fields.coordinate_field(Y.c).z
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    ᶠlg = Fields.local_geometry_field(Y.f)
    ᶠdz = Fields.Δz_field(axes(Y.f))
    foreach_draft(turbconv_model) do val_j
        j = _val_int(val_j)
        α_d = CAP.draft_param(α_d_all, j)
        c_R = CAP.draft_param(c_R_all, j)
        R_max = CAP.draft_param(R_max_all, j)
        ᶠw_max = _draft_field(ᶠwʲ_maxs, val_j)
        ᶠu₃ʲ = _draft_field(Y.f.sgsʲs, val_j).u₃
        ᶜρʲ = _draft_field(ᶜρʲs, val_j)
        ᶜρaʲ = _draft_field(Y.c.sgsʲs, val_j).ρa
        ᶜentr_vel_scaleʲ = _draft_field(ᶜentr_vel_scaleʲs, val_j)
        ᶜentr_nonvel_rateʲ = _draft_field(ᶜentr_nonvel_rateʲs, val_j)
        ᶜturb_entrʲ = _draft_field(ᶜturb_entrʲs, val_j)
        if turbconv_model isa PrognosticEDMFX{1}
            let
                ᶜaʲ = @. lazy(draft_area(ᶜρaʲ, ᶜρʲ))
                ᶜa⁰ = @. lazy(
                    clamp(a⁰(Y.c.sgsʲs, ᶜρʲs, turbconv_model), 1 - a_max, one_FT),
                )
                ᶜa⁰_inv = @. lazy(one_FT / ᶜa⁰)
                ᶜlinear_rate = @. lazy(
                    u₃_linear_sink_rate(ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ, ᶜa⁰_inv),
                )
                ᶜquadratic_rate = @. lazy(
                    u₃_quadratic_sink_rate(
                        ᶜentr_vel_scaleʲ, ᶜaʲ, ᶜa⁰, ᶜa⁰_inv,
                        nh_pressure, α_d, scale_height, a_min, a_max, ᶜz, z_sfc, c_R,
                        R_max,
                    ),
                )
                # Buoyancy of the `u₃` equation (`sgs_u₃_implicit_tendency!`), in m/s².
                ᶜρ_diff = @. lazy((ᶜρʲ - Y.c.ρ - ᶜρ_ref_excess) / ᶜρʲ)
                ᶠb = @. lazy(
                    (1 - α_b) *
                    vertical_buoyancy_acceleration(ᶠinterp(ᶜρ_diff), ᶠgradᵥ_ᶜΦ, ᶠlg),
                )
                ᶠw = @. lazy(max(get_physical_w(ᶠu₃ʲ, ᶠlg), zero_FT))
                @. ᶠw_max =
                    ᶠw +
                    dtγ_FT * max(ᶠb, zero_FT) / (
                        1 +
                        dtγ_FT * (
                            ᶠinterp(ᶜlinear_rate) + 2 * ᶠinterp(ᶜquadratic_rate) * ᶠw
                        )
                    )
            end
        else
            DataLayouts.foreach_column(
                ᶠw_max, ᶠu₃ʲ, ᶜρaʲ, ᶜρʲ, Y.c.sgsʲs, ᶜρʲs, Y.c.ρ, ᶜρ_ref_excess,
                ᶜentr_vel_scaleʲ, ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ, ᶠgradᵥ_ᶜΦ,
                ᶜz, z_sfc, ᶠlg,
            ) do ᶠw_max_c, ᶠu₃ʲ_c, ᶜρaʲ_c, ᶜρʲ_c, ᶜsgsʲs_c, ᶜρʲs_c, ᶜρ_c,
            ᶜρ_ref_excess_c, ᶜentr_vel_scaleʲ_c, ᶜentr_nonvel_rateʲ_c,
            ᶜturb_entrʲ_c, ᶠgradᵥ_ᶜΦ_c, ᶜz_c, z_sfc_c, ᶠlg_c
                @inline
                ᶜaʲ_c = @. draft_area(ᶜρaʲ_c, ᶜρʲ_c)
                ᶜa⁰_c = @. clamp(
                    a⁰(ᶜsgsʲs_c, ᶜρʲs_c, turbconv_model),
                    one_FT - a_max,
                    one_FT,
                )
                ᶜa⁰_inv_c = @. one_FT / ᶜa⁰_c
                ᶜγʲ_c = @. _draft_rel_vel_factor(ᶜaʲ_c, ᶜa⁰_c, ᶜa⁰_inv_c, turbconv_model)
                ᶜlinear_rate_c = @. (ᶜentr_nonvel_rateʲ_c + ᶜturb_entrʲ_c) * ᶜγʲ_c
                ᶜdrag_coeff_c = @. ifelse(
                    nh_pressure,
                    pressure_drag_coefficient(
                        α_d, scale_height, ᶜaʲ_c, ᶜa⁰_c, a_min, a_max,
                        ᶜz_c, z_sfc_c, c_R, R_max,
                    ),
                    zero_FT,
                )
                ᶜquadratic_rate_c =
                    @. (ᶜentr_vel_scaleʲ_c + ᶜa⁰_c * ᶜdrag_coeff_c) * ᶜγʲ_c * ᶜγʲ_c
                ᶜρ_diff_c = @. (ᶜρʲ_c - ᶜρ_c - ᶜρ_ref_excess_c) / ᶜρʲ_c
                ᶠb_c = @. (one_FT - α_b) *
                   vertical_buoyancy_acceleration(
                    ᶠinterp(ᶜρ_diff_c), ᶠgradᵥ_ᶜΦ_c, ᶠlg_c,
                )
                ᶠw_c = @. max(get_physical_w(ᶠu₃ʲ_c, ᶠlg_c), zero_FT)
                @. ᶠw_max_c =
                    ᶠw_c +
                    dtγ_FT * max(ᶠb_c, zero_FT) / (
                        one_FT +
                        dtγ_FT * (
                            ᶠinterp(ᶜlinear_rate_c) +
                            2 * ᶠinterp(ᶜquadratic_rate_c) * ᶠw_c
                        )
                    )
            end
        end
        # A face inherits the velocity that the face below carries into it in
        # one implicit upwind step, and nothing across an updraft top, where
        # the predicted velocity vanishes. Sweeping in place is safe, since each
        # level is read before it is written.
        ᶠinput = @. lazy(tuple(ᶠw_max, ᶠdz / dtγ_FT))
        Operators.column_accumulate!(
            segmented_carried_velocity,
            ᶠw_max,
            ᶠinput;
            init = zero_FT,
        )
    end
    return nothing
end

"""
    jacobian_updraft_u³(ᶠwʲ_max, ᶠlg)

The contravariant updraft velocity the Jacobian advects the updraft equations
with: `ᶠwʲ_max` [m/s] from `fill_jacobian_updraft_velocity!`, converted with
the face local geometry `ᶠlg`. Only the diagonal advection blocks use it; the
derivatives with respect to `u₃ʲ` stay at the Newton iterate.
"""
@inline jacobian_updraft_u³(ᶠwʲ_max, ᶠlg) = CT3(WVec(ᶠwʲ_max), ᶠlg)

"""
    ᶜsgs_thermo_fields(Y, p, j)
    ᶜsgs_thermo_fields(Y, p, val_j::Val{J})

The fields from which `update_sgs_advection_jacobian!` evaluates the enthalpy of
the sedimenting condensate of draft `j` and its derivatives:
`(ᶜTʲ, ᶜT⁰, ᶜΦ, ᶜp)`, the cached temperature of the draft, the environment
temperature, the geopotential, and the grid-mean pressure, at which the draft
state is diagnosed (`draft_thermo_state`).
"""
ᶜsgs_thermo_fields(Y, p, j::Integer) = ᶜsgs_thermo_fields(Y, p, Val(Int(j)))
ᶜsgs_thermo_fields(Y, p, val_j::Val{J}) where {J} = (
    _draft_field(p.precomputed.ᶜTʲs, val_j), ᶜenv_thermo_fields(Y, p).ᶜT⁰,
    p.core.ᶜΦ, p.precomputed.ᶜp,
)

"""
    update_sgs_advection_jacobian!(matrix, Y, p, dtγ)

Update the Jacobian blocks for implicit vertical advection of the updraft
scalars with the updraft velocity, and for implicit sedimentation of the SGS
condensate tracers (including their couplings to the updraft `q_tot` and `mse`).

The advective-form derivative `∂ᵥ(u³ʲ) - ∂ᵥ(upwind(u³ʲ, ⋅))`, together with
the advection by the updraft mass flux of `updraft_mass_flux_advection` with
the same weights as the residual, uses the upwind
matrix from `sgs_upwinding_operators` with `edmfx_upwinding` for every draft
scalar, matching
`edmfx_sgs_vertical_advection_tendency!`. These diagonals are assigned
(including the `-I` residual term), so this update must run before the other
SGS updates, which accumulate into them.

The mass-flux advection divides by `ρaʲ`, but its `ρaʲ` columns are omitted.
Where the draft rises into nearly empty cells, `ρaʲ` grows by orders of
magnitude within a stage, and a correction linearized about the old `ρaʲ`
overshoots by the same factor; without these columns, each Newton update of
`χʲ` relaxes it toward the upwind value. For the same reason, the `u₃ʲ`
columns take the velocity form for all draft areas, without the factor
`ρaʲ` upwind over `ρaʲ` of the mass-flux form, and vanish on faces where
`u₃ʲ ≤ 0`, where the residual transports nothing.

The sedimentation derivative also carries the lateral-mixing correction that
the tendency applies where the draft area decreases with height,
`∂ᵥa (ρʲwʲχʲ - ρ⁰w⁰χ⁰)`, whose environment part contributes
`∂ᵥa a ρʲwʲ / (1 - a)` to the diagonal where the residual environment flux
`ρ⁰w⁰χ⁰` is positive and zero where its clamp at zero is active.

The sedimented mass is a source of `ρaʲ`, so an intensive updraft scalar `χ`
receives `(vtt_χ - χ Σ_μ vtt_μ) / ρaʲ`. The blocks keep the dependence of
each species' own flux on its tracer, with the weights `(1 - q_μ) / ρaʲ` on
the diagonal and `(1 - q_tot) / ρaʲ` for `q_tot`; for `mse`, the species
static energy `h_μ(Tʲ) + Φ` multiplies the within-updraft sedimentation
operator on the right (at the donor cell), `h_μ(T⁰) + Φ` multiplies the
lateral diagonal, and `-mse` multiplies the whole operator on the left (at the
receiver cell). The dilution diagonal `-Σ_μ vtt_μ / ρaʲ` and the cross-species
blocks `-χ ∂vtt_μ/∂q_μ / ρaʲ` are omitted as O(q) smaller.

The updraft temperature `Tʲ` is diagnosed from `mse` and the water partition,
so the within-updraft enthalpy flux of each species `μ` (its operator without
the lateral diagonal, applied to `q_μ c_μ ∂Tʲ/∂χ`) also enters the
`(mse, mse)` block, with `∂Tʲ/∂mse = 1/cp_m`, and the `(mse, q_ν)` block of
every condensate `ν`, with `∂Tʲ/∂q_ν = L_ν(Tʲ)/cp_m` at fixed `mse` and `q_tot`
(`condensate_heat_capacity` and `latent_heat_function`). The `(mse, q_ν)`
blocks are zeroed, accumulate the flux of their own species, and then receive
the enthalpy fluxes of all species, as the sum over the species of their
`(mse, mse)` parts times `L_ν(Tʲ)`.

No-op unless `p.atmos.turbconv_model` is a `PrognosticEDMFX`. Runs one column
loop that assigns the advection diagonal blocks, accumulates the sedimentation
of each species with the operator `M_μ` of `updraft_sedimentation_rate!`, and
completes the `(mse, q_ν)` blocks; the running column max of the cloud ice,
rain, and snow terminal velocities is written to scratch fields before that loop.
Mutates `matrix` and returns `nothing`.
"""
function update_sgs_advection_jacobian!(matrix, Y, p, dtγ)
    p.atmos.turbconv_model isa PrognosticEDMFX || return nothing
    (; ᶜρʲs, ᶠwʲ_maxs) = p.precomputed
    (; ᶠ∂ξ³∂x³) = p.core
    FT = Spaces.undertype(axes(Y.c))
    turbconv_model = p.atmos.turbconv_model
    thermo_params = CAP.thermodynamics_params(p.params)
    zero_FT = zero(FT)
    one_FT = one(FT)
    ε_area =
        turbconv_model isa PrognosticEDMFX{1} ? eps(FT) :
        max(one_FT - CAP.max_area(CAP.turbconv_params(p.params)), eps(FT))

    # The upwinding of every draft scalar
    (; ᶠupwind_matrix, ᶠset_upwind_matrix_bcs) =
        sgs_upwinding_operators(FT, p.atmos.numerics.edmfx_upwinding)

    n_sgs = n_mass_flux_subdomains(turbconv_model)
    val_n = Val(n_sgs)
    sediments =
        p.atmos.microphysics_model isa
        Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
    sed_names = sediments ? sedimenting_sgs_tracer_names(Y) : ()
    mass_names = sediments ? sedimenting_sgs_mass_names(Y) : ()
    sgs_joint =
        turbconv_model isa PrognosticEDMFX{1} ? () : (Y.c.sgsʲs, ᶜρʲs)
    draft_state = draft_thermo_state_function(p)
    # 1 / cp_m of the draft state `stateʲ` at one point
    inv_cp_m(stateʲ) =
        1 / TD.cp_m(thermo_params, stateʲ.q_tot_nonneg, stateʲ.q_liq, stateʲ.q_ice)

    foreach_draft(turbconv_model) do vj
        sgs_diag(χ_name) = matrix[sgs_state_name(χ_name, vj), sgs_state_name(χ_name, vj)]
        mse_name_j = sgs_state_name(@name(mse), vj)
        q_tot_name_j = sgs_state_name(@name(q_tot), vj)
        ∂ᶜmseʲ_∂ᶜχʲ(χ_name) = matrix[mse_name_j, sgs_state_name(χ_name, vj)]
        mse_cols = unrolled_map(∂ᶜmseʲ_∂ᶜχʲ, mass_names)
        ᶜsgsʲ_field = _draft_field(Y.c.sgsʲs, vj)
        species = unrolled_map(sed_names) do χ_name
            ᶜwʲs_all = MatrixFields.get_field(
                p.precomputed,
                sgs_sedimentation_velocities_name(χ_name),
            )
            ᶜwʲ = _draft_field(ᶜwʲs_all, vj)
            ᶜwʲ_max =
                χ_name == @name(q_icl) ? p.scratch.ᶜtemp_scalar_6 :
                χ_name == @name(q_rai) ? p.scratch.ᶜtemp_scalar_3 :
                χ_name == @name(q_sno) ? p.scratch.ᶜtemp_scalar_4 :
                χ_name == @name(n_rai) ? p.scratch.ᶜtemp_scalar_5 : nothing
            isnothing(ᶜwʲ_max) || fill_column_max!(ᶜwʲ_max, ᶜwʲ)
            ρχ_name = get_ρχ_name(χ_name)
            (
                sgs_diag(χ_name),
                MatrixFields.get_field(ᶜsgsʲ_field, χ_name),
                MatrixFields.get_field(Y.c, ρχ_name),
                ᶜwʲ,
                something(ᶜwʲ_max, ᶜwʲ),
                turbconv_model isa PrognosticEDMFX{1} ? () : ᶜwʲs_all,
                MatrixFields.get_field(p.precomputed, sedimentation_velocity_name(ρχ_name)),
                isnothing(condensate_phase(χ_name)) ? () :
                (
                    matrix[q_tot_name_j, sgs_state_name(χ_name, vj)],
                    ∂ᶜmseʲ_∂ᶜχʲ(χ_name),
                ),
            )
        end
        thermo_inputs = isempty(mass_names) ? () : ᶜsgs_thermo_fields(Y, p, vj)

        DataLayouts.foreach_column(
            sgs_diag(@name(mse)),
            sgs_diag(@name(q_tot)),
            Y.c.uₕ,
            Y.c.ρ,
            ᶜsgsʲ_field,
            _draft_field(ᶜρʲs, vj),
            sgs_joint,
            _draft_field(ᶠwʲ_maxs, vj),
            ᶠ∂ξ³∂x³,
            unrolled_map(sgs_diag, sed_names),
            unrolled_map(sgs_diag, passive_sgs_tracer_names(Y)),
            mse_cols,
            species,
            thermo_inputs,
        ) do ∂ᶜmseʲ_diag, ∂ᶜq_totʲ_diag, ᶜuₕ, ᶜρ, ᶜsgsʲ, ᶜρʲ, sgs_joint, ᶠwʲ_max, ᶠ∂ξ³∂x³,
        water_diags, passive_diags, mse_col_blocks, species, thermo_inputs
            # Advect with the Jacobian updraft velocity (`jacobian_updraft_u³`),
            # an upper bound on the residual's, so each Newton step stays
            # monotone when the updraft accelerates within the solve, plus the
            # horizontal wind's component across sloping levels, which the
            # residual upwinds separately (`updraft_vertical_advection`).
            ᶠlgʲ = Fields.local_geometry_field(axes(ᶠwʲ_max))
            ᶠu³ʲ_jac = @. lazy(jacobian_updraft_u³(ᶠwʲ_max, ᶠlgʲ))
            ᶠuₕ³ = compute_ᶠuₕ³(ᶜuₕ, ᶜρ)
            # With `updraft_mass_flux_advection`, the residual is the velocity
            # form weighted by `1 - w` plus the advection by the updraft mass
            # flux `F` times the regularized inverse mass `w / ρaʲ` of
            # `specific`.
            ᶜρaʲ = ᶜsgsʲ.ρa
            ᶜinv_ρ̃ = @. lazy(specific(one_FT, ᶜρaʲ, zero_FT, ᶜρʲ, turbconv_model))
            ᶜvelocity_weight = @. lazy(1 - ᶜρaʲ * ᶜinv_ρ̃)
            # The residual upwinds the non-negative part of ρaʲ.
            ᶜρaʲ⁺ = @. lazy(max(zero(ᶜρaʲ), ᶜρaʲ))
            ᶠρa_flux_jac = @. lazy(ᶠupwind1(ᶠu³ʲ_jac, ᶜρaʲ⁺))
            ᶠρa_flux_wind = @. lazy(ᶠupwind1(ᶠuₕ³, ᶜρaʲ⁺))
            ᶜadv_q_tot = @. dtγ * (
                DiagonalMatrixRow(ᶜvelocity_weight) * (
                    DiagonalMatrixRow(ᶜadvdivᵥ(ᶠu³ʲ_jac) + ᶜadvdivᵥ(ᶠuₕ³)) -
                    ᶜadvdivᵥ_matrix() * (
                        ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠu³ʲ_jac)) +
                        ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠuₕ³))
                    )
                ) +
                DiagonalMatrixRow(ᶜinv_ρ̃) * (
                    DiagonalMatrixRow(
                        ᶜadvdivᵥ(ᶠρa_flux_jac) + ᶜadvdivᵥ(ᶠρa_flux_wind),
                    ) -
                    ᶜadvdivᵥ_matrix() * (
                        ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠρa_flux_jac)) +
                        ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠρa_flux_wind))
                    )
                )
            ) - (I,)
            @. ∂ᶜq_totʲ_diag = ᶜadv_q_tot
            if isempty(mse_col_blocks)
                @. ∂ᶜmseʲ_diag = ᶜadv_q_tot
            else
                @. ∂ᶜmseʲ_diag = zero(∂ᶜmseʲ_diag)
            end
            MatrixFields.unrolled_foreach(water_diags) do ∂ᶜχʲ_diag
                @inline
                @. ∂ᶜχʲ_diag = ᶜadv_q_tot
            end
            MatrixFields.unrolled_foreach(passive_diags) do ∂ᶜχʲ_diag
                @inline
                @. ∂ᶜχʲ_diag = ᶜadv_q_tot
            end
            MatrixFields.unrolled_foreach(mse_col_blocks) do ∂ᶜmseʲ_∂ᶜqʲ
                @inline
                @. ∂ᶜmseʲ_∂ᶜqʲ = zero(∂ᶜmseʲ_∂ᶜqʲ)
            end
            isempty(species) && return nothing

            ᶜJ = Fields.local_geometry_field(axes(ᶜρʲ)).J
            ᶠJ = Fields.local_geometry_field(axes(ᶠ∂ξ³∂x³)).J
            ᶜa = @. draft_area(max(zero_FT, ᶜsgsʲ.ρa), ᶜρʲ)
            ᶜa_tot = if turbconv_model isa PrognosticEDMFX{1}
                ᶜa
            else
                _col_total_pos_draft_area(first(sgs_joint), last(sgs_joint), val_n)
            end
            ᶜ∂a∂z = @. ᶜprecipdivᵥ(CT3(ᶠ∂ξ³∂x³ * (ᶠinterp(ᶜJ) / ᶠJ * ᶠtop_bias(ᶜa))))
            ᶜinv_ρ̂ = @. specific(one_FT, ᶜsgsʲ.ρa, zero_FT, ᶜρʲ, turbconv_model)
            (ᶜTʲ, ᶜT⁰, ᶜΦ, ᶜp) =
                isempty(thermo_inputs) ? ntuple(Returns(nothing), 4) : thermo_inputs
            ᶜinv_cp_mʲ =
                isempty(thermo_inputs) ? nothing :
                (@. inv_cp_m(draft_state(ᶜsgsʲ, ᶜΦ, ᶜp)))

            MatrixFields.unrolled_foreach(
                map(tuple, sed_names, species),
            ) do (
                χ_name,
                (∂ᶜχʲ_diag, ᶜχʲ, ᶜρχ_gs, ᶜwʲ, ᶜwʲ_jac, ᶜwʲs_all, ᶜw_gs, mass_blocks),
            )
                @inline
                # The sedimentation operator `M_μ` of
                # `updraft_sedimentation_rate!`, with its lateral diagonal,
                # which vanishes where the residual environment flux is clamped
                # at zero.
                ᶜresidual = if turbconv_model isa PrognosticEDMFX{1}
                    @. ᶜw_gs * max(zero_FT, ᶜρχ_gs) - ᶜsgsʲ.ρa * ᶜwʲ * ᶜχʲ
                else
                    ᶜup_flux = _col_total_draft_sed_flux(
                        first(sgs_joint), ᶜwʲs_all, χ_name, zero_FT, val_n,
                    )
                    @. ᶜw_gs * max(zero_FT, ᶜρχ_gs) - ᶜup_flux
                end
                ᶜlateral_coeff = @. dtγ * ifelse(
                    (ᶜ∂a∂z < 0) &
                    (ᶜsgsʲ.ρa > 0) &
                    (ᶜχʲ > 0) &
                    (ᶜresidual > 0),
                    ᶜ∂a∂z * ᶜa * ᶜρʲ * ᶜwʲ / max(1 - ᶜa_tot, ε_area),
                    zero_FT,
                )
                ᶠsed = @inline @. lazy(
                    DiagonalMatrixRow(ᶠinterp(ᶜρʲ * ᶜJ) / ᶠJ) *
                    ᶠtop_bias_matrix() *
                    DiagonalMatrixRow(-(ᶜwʲ_jac)),
                )
                ᶠsed_ct3 = @inline @. lazy(DiagonalMatrixRow(CT3(ᶠ∂ξ³∂x³)) * ᶠsed)
                ᶜM = @. dtγ * ifelse(ᶜ∂a∂z < 0,
                    -(ᶜprecipdivᵥ_matrix()) * ᶠsed_ct3 * DiagonalMatrixRow(ᶜa),
                    -DiagonalMatrixRow(ᶜa) * ᶜprecipdivᵥ_matrix() * ᶠsed_ct3,
                ) + DiagonalMatrixRow(ᶜlateral_coeff)

                if isempty(mass_blocks)
                    @. ∂ᶜχʲ_diag += DiagonalMatrixRow(ᶜinv_ρ̂) * ᶜM
                    return nothing
                end
                (∂ᶜq_totʲ_∂ᶜχʲ, ∂ᶜmseʲ_∂ᶜχʲ_col) = mass_blocks
                @. ∂ᶜχʲ_diag += DiagonalMatrixRow(ᶜinv_ρ̂ * (1 - ᶜχʲ)) * ᶜM
                @. ∂ᶜq_totʲ_∂ᶜχʲ =
                    DiagonalMatrixRow(ᶜinv_ρ̂ * (1 - ᶜsgsʲ.q_tot)) * ᶜM

                # The within-updraft flux carries h_μ(Tʲ) + Φ from the donor
                # cell and the lateral influx carries h_μ(T⁰) + Φ; the dilution
                # by the sedimented mass enters with -mseʲ.
                phase = condensate_phase(χ_name)
                h_cond_func = enthalpy_function(phase)
                ᶜh_condʲ = @. h_cond_func(thermo_params, ᶜTʲ) + ᶜΦ
                ᶜh_cond⁰ = @. h_cond_func(thermo_params, ᶜT⁰) + ᶜΦ
                @. ∂ᶜmseʲ_∂ᶜχʲ_col +=
                    DiagonalMatrixRow(ᶜinv_ρ̂) * (
                        ᶜM * DiagonalMatrixRow(ᶜh_condʲ) +
                        DiagonalMatrixRow(ᶜlateral_coeff * (ᶜh_cond⁰ - ᶜh_condʲ)) -
                        DiagonalMatrixRow(ᶜsgsʲ.mse) * ᶜM
                    )
                # Through h_μ(Tʲ), the within-updraft flux (the operator without
                # the lateral diagonal) also depends on mse, with ∂Tʲ/∂mse =
                # 1/cp_m, and on each condensate q_ν at fixed mse and q_tot,
                # with ∂Tʲ/∂q_ν = L_ν(Tʲ)/cp_m (`(mse, q_tot)` is not allocated
                # in `sgs_advection_jacobian_blocks`, so ∂Tʲ/∂q_tot is omitted).
                # The latter is the former times L_ν(Tʲ), summed over the
                # species below.
                c_μ = condensate_heat_capacity(phase, thermo_params)
                @. ∂ᶜmseʲ_diag +=
                    DiagonalMatrixRow(ᶜinv_ρ̂) *
                    (ᶜM - DiagonalMatrixRow(ᶜlateral_coeff)) *
                    DiagonalMatrixRow(max(zero_FT, ᶜχʲ) * c_μ * ᶜinv_cp_mʲ)
            end
            isempty(mse_col_blocks) && return nothing

            # The dependence of the sedimentation fluxes of all species on each
            # condensate q_ν through h_μ(Tʲ) is their dependence on mse,
            # accumulated above into the mse diagonal, times L_ν(Tʲ); then the
            # advection part is added to the mse diagonal.
            MatrixFields.unrolled_foreach(
                map(tuple, mass_names, mse_col_blocks),
            ) do (ν_name, ∂ᶜmseʲ_∂ᶜq_νʲ)
                @inline
                L_ν = latent_heat_function(condensate_phase(ν_name))
                @. ∂ᶜmseʲ_∂ᶜq_νʲ +=
                    ∂ᶜmseʲ_diag * DiagonalMatrixRow(L_ν(thermo_params, ᶜTʲ))
            end
            @. ∂ᶜmseʲ_diag += ᶜadv_q_tot
        end
    end

    # ∂(χʲ)/∂(u₃ʲ): derivative of the updraft scalar advection residual with
    # respect to the updraft vertical velocity. The residual upwinds the draft's
    # own velocity apart from the horizontal wind (`updraft_vertical_advection`)
    # as its upward part `max(0, u₃ʲ)`, so the block vanishes on faces where
    # `u₃ʲ ≤ 0`, and the upwind face value is bottom-biased. The block is the
    # derivative of the velocity form, with
    # `B = DiagRow(χ) * divᵥ_m - divᵥ_m * DiagRow(ᶠbottom_bias(χ))`,
    #   dtγ * B * DiagRow(g³³ [u₃ʲ > 0]),
    # for all draft areas. The mass-flux form of the residual scales it by the
    # upwind `ρaʲ` over the cell's `ρaʲ`: from an iterate with no upward flow
    # into a nearly empty cell, Newton would extrapolate that sensitivity
    # linearly far past the bounded transport, while the diagonal, which keeps
    # the mass-flux coefficient, limits the update once the flow exists.
    MatrixFields.has_field(Y, @name(f.sgsʲs.:(1).u₃)) || return nothing
    ᶠgⁱʲ = Fields.local_geometry_field(Y.f).gⁱʲ
    u₃ʲ_names = advected_sgs_scalar_names(Y)
    foreach_draft(turbconv_model) do vj
        u₃_name_j = sgs_u₃_name(vj)
        sgs_u₃ʲ_col(χ_name) = matrix[sgs_state_name(χ_name, vj), u₃_name_j]
        DataLayouts.foreach_column(
            _draft_field(Y.c.sgsʲs, vj),
            _draft_field(Y.f.sgsʲs, vj).u₃,
            ᶠgⁱʲ,
            unrolled_map(sgs_u₃ʲ_col, u₃ʲ_names),
        ) do ᶜsgsʲ, ᶠu₃ʲ, ᶠgⁱʲ, u₃ʲ_cols
            ᶠupward_g³³ = @. lazy(upward_g³³(ᶠu₃ʲ, ᶠgⁱʲ))
            MatrixFields.unrolled_foreach(
                map(tuple, u₃ʲ_names, u₃ʲ_cols),
            ) do (χ_name, u₃ʲ_col)
                @inline
                ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
                @. u₃ʲ_col =
                    dtγ *
                    (
                        DiagonalMatrixRow(ᶜχʲ) * ᶜadvdivᵥ_matrix() -
                        ᶜadvdivᵥ_matrix() * DiagonalMatrixRow(ᶠbottom_bias(ᶜχʲ))
                    ) * DiagonalMatrixRow(ᶠupward_g³³)
            end
        end
    end

    return nothing
end

@inline function _update_sgs_diff_entr_column!(
    Y,
    ᶜlg,
    ᶜturb_entrʲs,
    ᶜentr_vel_scaleʲs,
    ᶜentr_nonvel_rateʲs,
    ∂ᶜχʲ_diags,
    diffusion_args,
    vj,
    dtγ,
    ϵ_FT,
    updraft_kh_factor,
    turbconv_model,
)
    DataLayouts.foreach_column(
        Y.c,
        _draft_field(Y.c.sgsʲs, vj).ρa,
        ᶜlg,
        _draft_field(ᶜturb_entrʲs, vj),
        _draft_field(ᶜentr_vel_scaleʲs, vj),
        _draft_field(ᶜentr_nonvel_rateʲs, vj),
        _draft_field(Y.f.sgsʲs, vj).u₃,
        ∂ᶜχʲ_diags,
        diffusion_args,
    ) do Yc,
    ᶜρaʲ,
    ᶜlg_col,
    ᶜturb_entrʲ,
    ᶜentr_vel_scaleʲ,
    ᶜentr_nonvel_rateʲ,
    ᶠu₃ʲ,
    ∂ᶜχʲ_diags_col,
    diffusion_args_col
        if !isempty(diffusion_args_col)
            (ᶠK_h, ∂ᶜχʲ_diff_diags) = diffusion_args_col
            ᶠwʲ_col = ᶠupdraft_diffusion_weight!(nothing, ᶜρaʲ, ᶠK_h, updraft_kh_factor)
            ᶠp_grad = @inline @. lazy(DiagonalMatrixRow(ᶠwʲ_col) * ᶠgradᵥ_matrix())
            ᶜsgs_diff_contrib = @. dtγ * (
                DiagonalMatrixRow(1 / max(ᶜρaʲ, ϵ_FT)) *
                (ᶜadvdivᵥ_matrix() * ᶠp_grad)
            )
            MatrixFields.unrolled_foreach(∂ᶜχʲ_diff_diags) do ∂ᶜχʲ_diag
                @inline
                @. ∂ᶜχʲ_diag += ᶜsgs_diff_contrib
            end
        end
        ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, ᶠu₃ʲ)
        ᶜentrʲ = @inline @. lazy(
            compute_entrainment(
                ᶜentr_vel_scaleʲ,
                ᶜentr_nonvel_rateʲ,
                get_physical_w(ᶜuʲ, ᶜlg_col),
            ),
        )
        ᶜrelax_row = @. DiagonalMatrixRow(
            dtγ * (
                (ᶜentrʲ + ᶜturb_entrʲ) * (
                    1 + env_relaxation_feedback(
                        ᶜρaʲ,
                        ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model),
                        Yc.ρ,
                        turbconv_model,
                    )
                )
            ),
        )
        MatrixFields.unrolled_foreach(∂ᶜχʲ_diags_col) do ∂ᶜχʲ_diag
            @inline
            @. ∂ᶜχʲ_diag -= ᶜrelax_row
        end
    end
    return nothing
end

"""
    update_sgs_diffusion_and_entr_detr_jacobian!(matrix, Y, p, dtγ, diffusion_flag)

Update the Jacobian blocks for the implicit vertical diffusion and the implicit
entrainment relaxation of the updraft scalars, in one column loop.

With `diffusion_flag` `UseDerivative()` and both `edmfx_model.sgs_diffusive_flux`
and `edmfx_model.vertical_diffusion` enabled (the gates of
`edmfx_sgs_diffusive_flux_tendency!`), each updraft scalar `χʲ` (`mse`, `q_tot`,
the `suspended_cloud_species` it carries, and passive SGS tracers) diffuses down
its own vertical gradient with the harmonic face weight of
`ᶠupdraft_diffusion_weight!` divided by `max(ρaʲ, ε)`, the same operator as the
tendency.

The tendency in `edmfx_entr_detr_tendency!` relaxes each advected updraft
scalar `χʲ` (`j ∈ 1:n_sgs`) toward the environment value at the rate
`ε + ε_turb`, so the diagonal receives `-dtγ (ε + ε_turb) (1 + env_relaxation_feedback)`:
the direct dependence plus the self-feedback through the relaxation target `χ⁰`.
For `n_sgs > 1`, cross-draft couplings `∂(χʲₜ)/∂(χᵏ) = -(ε + ε_turb) w ρaᵏ / ρa⁰`
(`k ≠ j`) through `χ⁰` are omitted from the preconditioner and resolved by the
outer Newton iteration. The entrainment rates themselves are treated explicitly
(frozen).

No-op unless `p.atmos.turbconv_model` is a `PrognosticEDMFX`. Accumulates into
the diagonals set by `update_sgs_advection_jacobian!`, the diffusion before the
entrainment, mutates `matrix`, and returns `nothing`.
"""
function update_sgs_diffusion_and_entr_detr_jacobian!(matrix, Y, p, dtγ, diffusion_flag)
    p.atmos.turbconv_model isa PrognosticEDMFX || return nothing
    ϵ_FT = eps(Spaces.undertype(axes(Y.c)))
    updraft_kh_factor =
        CAP.edmfx_updraft_kh_diffusion_factor(CAP.turbconv_params(p.params))
    (;
        ᶜturb_entrʲs,
        ᶜentr_vel_scaleʲs,
        ᶜentr_nonvel_rateʲs,
    ) = p.precomputed
    ᶜlg = Fields.local_geometry_field(Y.c)
    turbconv_model = p.atmos.turbconv_model
    scalar_names = advected_sgs_scalar_names(Y)
    do_diff =
        use_derivative(diffusion_flag) &&
        p.atmos.edmfx_model.sgs_diffusive_flux &&
        p.atmos.edmfx_model.vertical_diffusion
    diff_scalar_names = (
        @name(mse),
        unrolled_filter(
            χ_name -> MatrixFields.has_field(Y.c.sgsʲs.:(1), χ_name),
            (@name(q_tot), unrolled_map(first, suspended_cloud_species)...),
        )...,
        passive_sgs_tracer_names(Y)...,
    )
    foreach_draft(turbconv_model) do vj
        state_names = unrolled_map(nm -> sgs_state_name(nm, vj), scalar_names)
        ∂ᶜχʲ_diags = unrolled_map(s -> matrix[s, s], state_names)
        if do_diff
            diffusion_args = (
                p.precomputed.ᶠK_h,
                unrolled_map(
                    χ_name ->
                        matrix[sgs_state_name(χ_name, vj), sgs_state_name(χ_name, vj)],
                    diff_scalar_names,
                ),
            )
            _update_sgs_diff_entr_column!(
                Y, ᶜlg, ᶜturb_entrʲs, ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs,
                ∂ᶜχʲ_diags, diffusion_args, vj, dtγ, ϵ_FT, updraft_kh_factor,
                turbconv_model,
            )
        else
            _update_sgs_diff_entr_column!(
                Y, ᶜlg, ᶜturb_entrʲs, ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs,
                ∂ᶜχʲ_diags, (), vj, dtγ, ϵ_FT, updraft_kh_factor,
                turbconv_model,
            )
        end
    end
    return nothing
end

"""
    sfc_mass_source_barrier_rate(mass_flux_source, ρaʲ, ρʲ, a_min, a_max)

Rate [1/s] of the Jacobian-only Patankar barrier on the surface mass source
`S` of the updraft `ρa` in the first cell, `S / max(ρʲ a_max − ρaʲ, ρʲ a_min)`.
The residual keeps the source `S`, which is frozen at the last explicit cache
update and so does not see `ρa` grow during the Newton solve. With the barrier
on the `ρa` diagonal, the Newton step of a source-dominated cell is
`ρa → ρa + dtγ S (A − ρa) / (A − ρa + dtγ S)` with `A = ρʲ a_max`, which stays
below `A` for any `dtγ S`; at or above `A` the floor `ρʲ a_min` makes the rate
large and the step small. The `ρa` analogue of the Patankar barrier on `u₃`.
"""
@inline sfc_mass_source_barrier_rate(mass_flux_source, ρaʲ, ρʲ, a_min, a_max) =
    mass_flux_source / max(ρʲ * a_max - ρaʲ, ρʲ * a_min)

"""
    update_sgs_boundary_condition_jacobian!(matrix, Y, p, dtγ)

Update the Jacobian blocks for the surface mass-flux boundary condition at
the first interior level.

The boundary condition contributes
`∂F_BC/∂mse[1] = ∂F_BC/∂q_tot[1] = -mass_flux_source/ρa_floor`, where
`ρa_floor = max(ρa, ρʲ·a_min)` (`edmfx_sfc_relaxation_rate`). Subtracted directly
from the level-1 slices of the updraft `mse` and `q_tot` diagonals. The level-1
`ρa` diagonal gets the Patankar barrier `sfc_mass_source_barrier_rate`, which
keeps the Newton iterate below `ρʲ a_max` against the surface mass source; it
accumulates into the diagonal that `update_sgs_u₃_and_ρa_jacobian!` assigns, so
it must run after that update.

No-op unless `p.atmos.turbconv_model` is a `PrognosticEDMFX`. Mutates `matrix`
and returns `nothing`.
"""
function update_sgs_boundary_condition_jacobian!(matrix, Y, p, dtγ)
    p.atmos.turbconv_model isa PrognosticEDMFX || return nothing
    (; params) = p
    (; ᶜρʲs) = p.precomputed
    FT = Spaces.undertype(axes(Y.c))

    turbconv_params = CAP.turbconv_params(params)
    a_min = FT(CAP.min_area(turbconv_params))
    a_max = FT(CAP.max_area(turbconv_params))
    foreach_draft(p.atmos.turbconv_model) do vj
        ρʲ_int_val = Fields.field_values(Fields.level(_draft_field(ᶜρʲs, vj), 1))
        ρaʲ_int_val =
            Fields.field_values(Fields.level(_draft_field(Y.c.sgsʲs, vj).ρa, 1))
        mass_flux_source_val = Fields.field_values(
            Fields.level(_draft_field(p.precomputed.sfc_mass_flux_sourceʲs, vj), 1),
        )
        mse_j = sgs_state_name(@name(mse), vj)
        q_tot_j = sgs_state_name(@name(q_tot), vj)
        ρa_j = sgs_state_name(@name(ρa), vj)

        ∂ᶜmseʲ_lvl1 = Fields.field_values(Fields.level(matrix[mse_j, mse_j], 1))
        ∂ᶜq_totʲ_lvl1 = Fields.field_values(Fields.level(matrix[q_tot_j, q_tot_j], 1))
        @. ∂ᶜmseʲ_lvl1 -=
            dtγ * DiagonalMatrixRow(
                edmfx_sfc_relaxation_rate(
                    mass_flux_source_val, ρaʲ_int_val, ρʲ_int_val, a_min,
                ),
            )
        @. ∂ᶜq_totʲ_lvl1 -=
            dtγ * DiagonalMatrixRow(
                edmfx_sfc_relaxation_rate(
                    mass_flux_source_val, ρaʲ_int_val, ρʲ_int_val, a_min,
                ),
            )
        if MatrixFields.has_field(Y, ρa_j)
            ∂ᶜρaʲ_lvl1 = Fields.field_values(Fields.level(matrix[ρa_j, ρa_j], 1))
            @. ∂ᶜρaʲ_lvl1 -=
                dtγ * DiagonalMatrixRow(
                    sfc_mass_source_barrier_rate(
                        mass_flux_source_val, ρaʲ_int_val, ρʲ_int_val, a_min, a_max,
                    ),
                )
        end
    end
    return nothing
end

# The upward unit contravariant velocity, with which the Jacobian reconstructs
# the draft face values: as in the Jacobian of the draft advection, the draft is
# taken as upward.
@inline upward_unit_u³(ᶠu³) = @. lazy(CT3(one(u³_component(ᶠu³))))

# `g³³` where the draft velocity `u₃ʲ` is upward and zero elsewhere, pointwise:
# the derivative of the upward part `max(0, u³)` of `CT3(u₃ʲ)` with which the
# draft mass flux is upwinded (`updraft_ρa_fluxes`), taken as zero at `u₃ʲ = 0`.
@inline upward_g³³(u₃ʲ, gⁱʲ) =
    ifelse(u₃ʲ.components.data.:1 > 0, g³³(gⁱʲ), zero(g³³(gⁱʲ)))

# The face-value reconstruction with which the SGS mass-flux Jacobian
# linearizes `upwinding`: central for `Val(:none)`, first-order upwinding for
# every other scheme.
@inline jacobian_sgs_upwinding(::Val{:none}) = Val(:none)
@inline jacobian_sgs_upwinding(_) = Val(:first_order)

"""
    sgs_flux_matrix(ᶠmass_flux, ᶠu³, upwinding, ᶠset_upwind_matrix_bcs)

The face flux matrix `M B` of the SGS mass flux `M χ̂`, with `ᶠmass_flux` the
face mass flux `M` and `B` the face-value reconstruction that `sgs_face_value`
applies with the velocity `ᶠu³`: `ᶠinterp` for `Val(:none)`, and first-order
upwinding for every other scheme, which linearizes the higher-order ones.
Returns a lazy face matrix field.
"""
@inline sgs_flux_matrix(ᶠmass_flux, ᶠu³, ::Val{:none}, ᶠset_upwind_matrix_bcs) =
    @. lazy(DiagonalMatrixRow(ᶠmass_flux) * ᶠinterp_matrix())
@inline sgs_flux_matrix(ᶠmass_flux, ᶠu³, _, ᶠset_upwind_matrix_bcs) = @. lazy(
    DiagonalMatrixRow(u³_component(ᶠmass_flux) * u³_sign(ᶠu³)) *
    ᶠset_upwind_matrix_bcs(ᶠupwind1_matrix(unit_u³(ᶠu³))),
)

"""
    update_sgs_massflux_jacobian!(matrix, Y, p, dtγ)

Update the Jacobian blocks for the contributions of the SGS mass flux to the
grid-mean scalars.

The implicit mass flux is `-∂ᵥF`, with
`F = D (χ̂ʲ - χ̂⁰) + R (χ̂⁰ - χ̂)` (`edmfx_sgs_mass_flux_tendency!`), the draft
flux `D` of the draft continuity (`updraft_ρa_fluxes`), and the resolved
flux `R = ρ̂ u³` of the grid-mean advection. The face values are linearized
as first-order upwinding (`B_j`, `B_0`, and `B`, `sgs_flux_matrix`) unless the
scheme, which is `edmfx_upwinding` for the draft and
`grid_mean_upwinding` for the environment and the grid mean, is `none`,
for which they are central. The draft is taken as upward; the environment and
grid-mean values are upwinded with their own velocities `u³⁰` and `u³`, as in
the residual, so that the resolved-flux terms of `B_0` and `B` cancel as the
draft vanishes, where `χ⁰ = χ` and `u³⁰ = u³` make `R (χ̂⁰ - χ̂)` vanish
identically (`sgs_massflux_jacobian_fluxes`). With the environment scalar
`χ⁰ = (ρχ - ρaʲχʲ) / ρ⁰`, the first column loop assigns the derivatives with
respect to the updraft scalars `mseʲ`, `q_totʲ`, and the updraft tracers,
`-dtγ ∂ᵥ(D B_j + (D - R) B_0 ρaʲ/ρ⁰)`, and accumulates those with respect to the
grid-mean `ρe_tot`, `ρq_tot`, condensates, and tracers, through `χ⁰` (with `p`
and `h_tot`), `dtγ ∂ᵥ((D - R) B_0) / ρ⁰`, and through the grid-mean `χ`,
`dtγ ∂ᵥ(R B) / ρ`. For the energy, the subdomain scalars `h - Φ - p/ρ` are
differentiated as `h`. The environment mass is `ρ⁰ = ρ (1 - aʲ)`, with `1 - aʲ`
clamped to `[1 - a_max, 1]`, as in the `u₃` drag, which bounds the blocks of an
iterate above `a_max`. The second column loop accumulates the derivatives with
respect to `f.u₃`, `-dtγ ∂ᵥ(ρ̂ (χ̂⁰ - χ̂) g³³)`, and assigns those with respect to
`f.sgsʲs.:(1).u₃`, `-dtγ ∂ᵥ(ρ̂aʲ (χ̂ʲ - χ̂⁰) g³³)`, and to `c.sgsʲs.:(1).ρa`,
through the face value of `ρaʲ` in `D` and through `χ⁰`,
`-dtγ ∂ᵥ(u³ʲ (χ̂ʲ - χ̂⁰) U) - dtγ ∂ᵥ((D - R) B_0) (χʲ - χ⁰)/ρ⁰`, where `U` is the
first-order upwind matrix of `ρaʲ`.

With several drafts, `F = Σⱼ Dⱼ (χ̂ʲ - χ̂⁰) + R (χ̂⁰ - χ̂)`, with the
environment scalar `χ⁰ = (ρχ - Σⱼ ρaʲχʲ) / ρ⁰` and the environment area
`1 - Σⱼ aʲ`. The environment flux is then `D - R` with `D = Σⱼ Dⱼ`, so the
blocks of each draft `j` take its own `Dⱼ`, `aʲ`, `χʲ`, `u₃ʲ`, and `ρaʲ`
and the total `D` and environment area. The blocks of the grid-mean columns
(`ρe_tot`, `ρq_tot`, the tracers, and `f.u₃`), which do not depend on the
draft, are accumulated in the loops of the first draft.

The derivatives with respect to `ρ` (through `χ` and `h_tot` at fixed `ρχ` and
`ρe_tot`) are neglected, so there are no `(ρe_tot, ρ)` or `(ρq_tot, ρ)` blocks:
the `ρe_tot` one, with the coefficient `(-h_tot + ∂p/∂ρ) / ρ` of about 1e5
J/kg, changes the effective `∂p/∂ρ` of the acoustic solve by an order-one
factor once `aʲ/(1 - aʲ)` is of order one, and the Newton update of `ρ` and
`ρe_tot` blows up.

No-op unless `p.atmos.turbconv_model` is a `PrognosticEDMFX` with
`edmfx_model.sgs_mass_flux` enabled. Runs in two column loops per draft, mutates
`matrix`, and returns `nothing`.
"""
function update_sgs_massflux_jacobian!(matrix, Y, p, dtγ)
    (
        p.atmos.turbconv_model isa PrognosticEDMFX &&
        p.atmos.edmfx_model.sgs_mass_flux
    ) || return nothing
    (; params) = p
    (; ᶜρʲs) = p.precomputed
    (; ᶠu³, ᶠu³⁰, ᶜT, ᶜp) = p.precomputed
    (; ᶜΦ) = p.core
    sgs_flux_jacobian_upwinding = p.atmos.numerics.edmfx_upwinding
    # The environment and grid-mean values take the scheme of the grid-mean
    # advection of energy, total water, and the sedimenting species, and are
    # linearized as first-order upwind with their own velocities (central for
    # `Val(:none)`).
    env_jacobian_upwinding =
        jacobian_sgs_upwinding(p.atmos.numerics.grid_mean_upwinding)

    FT = Spaces.undertype(axes(Y.c))
    cv_d = FT(CAP.cv_d(params))
    Δcv_v = FT(CAP.cv_v(params)) - cv_d
    T_0 = FT(CAP.T_0(params))
    R_d = FT(CAP.R_d(params))
    R_v = FT(CAP.R_v(params))
    ΔR_v = R_v - R_d
    e_int_v0 = FT(CAP.e_int_v0(params))
    thermo_params = CAP.thermodynamics_params(params)
    a_max = CAP.max_area(CAP.turbconv_params(params))
    one_FT = one(FT)

    ᶠgⁱʲ = Fields.local_geometry_field(Y.f).gⁱʲ

    (; ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    turbconv_model = p.atmos.turbconv_model
    ∂ᶜρe_tot_err_∂ᶜρq_tot = matrix[@name(c.ρe_tot), @name(c.ρq_tot)]
    ∂ᶜρe_tot_err_∂ᶜρe_tot = matrix[@name(c.ρe_tot), @name(c.ρe_tot)]
    ∂ᶜρq_tot_err_∂ᶜρq_tot = matrix[@name(c.ρq_tot), @name(c.ρq_tot)]

    # The grid-mean tracers transported by the updraft flux: the sedimenting
    # tracers of the 1M and 2M schemes that the updraft also carries.
    has_tracers =
        p.atmos.microphysics_model isa
        Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
    ρχ_names =
        has_tracers ?
        unrolled_filter(
            n -> MatrixFields.has_field(
                Y,
                get_χʲ_name_from_ρχ_name(center_state_name(n)),
            ),
            sedimenting_tracer_names(Y),
        ) : ()
    # The condensate masses among them also enter ρe_tot through the pressure,
    # by phase.
    mass_names = has_tracers ? sedimenting_mass_names(Y) : ()
    ∂ᶜρe_tot_err_∂ᶜρq(phase) = unrolled_map(
        n -> matrix[@name(c.ρe_tot), center_state_name(n)],
        unrolled_filter(n -> condensate_phase(n) == phase, mass_names),
    )
    phase_consts = unrolled_map((TD.Liquid(), TD.Ice())) do phase
        (condensate_e_int_offset(phase, params), condensate_cv_difference(phase, params))
    end

    # The u₃ derivatives of the tracer fluxes are added to the (ρχ, u₃) blocks
    # that update_advection_jacobian! sets to the derivative of the grid-mean
    # advection -∇·(ρ u³ χ).
    tracer_state_names = unrolled_map(center_state_name, ρχ_names)
    χ_names = unrolled_map(specific_tracer_name, ρχ_names)
    ᶠset_upwind_matrix_bcs =
        sgs_upwinding_operators(FT, Val(:first_order)).ᶠset_upwind_matrix_bcs

    # First column loop of each draft: the blocks of the draft transport
    # operators, which are the same for every scalar that the draft flux
    # carries (the ρe_tot and ρq_tot rows and the grid-mean tracer columns).
    foreach_draft(turbconv_model) do vj
        with_grid_mean = vj isa Val{1}
        ∂ᶜρe_tot_err_∂ᶜmseʲ =
            matrix[@name(c.ρe_tot), sgs_state_name(@name(mse), vj)]
        ∂ᶜρq_tot_err_∂ᶜq_totʲ =
            matrix[@name(c.ρq_tot), sgs_state_name(@name(q_tot), vj)]
        DataLayouts.foreach_column(∂ᶜρe_tot_err_∂ᶜρq_tot,
            ∂ᶜρe_tot_err_∂ᶜρe_tot, ∂ᶜρe_tot_err_∂ᶜmseʲ, ∂ᶜρq_tot_err_∂ᶜρq_tot,
            ∂ᶜρq_tot_err_∂ᶜq_totʲ, Y.c, ᶜρʲs, Y.f.sgsʲs, ᶠu³, ᶠu³⁰, ᶜT,
            ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice,
            (∂ᶜρe_tot_err_∂ᶜρq(TD.Liquid()), ∂ᶜρe_tot_err_∂ᶜρq(TD.Ice())),
            unrolled_map(
                s -> (matrix[s, s], matrix[s, get_χʲ_name_from_ρχ_name(s, vj)]),
                tracer_state_names,
            ),
        ) do ∂ᶜρe_tot_err_∂ᶜρq_tot,
        ∂ᶜρe_tot_err_∂ᶜρe_tot,
        ∂ᶜρe_tot_err_∂ᶜmseʲ,
        ∂ᶜρq_tot_err_∂ᶜρq_tot,
        ∂ᶜρq_tot_err_∂ᶜq_totʲ,
        Yc,
        ᶜρʲs,
        ᶠsgsʲs,
        ᶠu³,
        ᶠu³⁰,
        ᶜT,
        ᶜq_tot_nonneg,
        ᶜq_liq,
        ᶜq_ice,
        phase_cols,
        tracer_groups
            ᶠuₕ³ = compute_ᶠuₕ³(Yc.uₕ, Yc.ρ)
            # The flux Dⱼ of the continuity of draft j (`updraft_ρa_fluxes`),
            # the resolved flux R = ρ̂ u³, and minus the environment flux,
            # D - R with D = Σⱼ Dⱼ, of F = Σⱼ Dⱼ (χ̂ʲ - χ̂⁰) + R (χ̂⁰ - χ̂); the
            # environment mass ρ⁰ = ρ a⁰ with a⁰ = 1 - Σⱼ aʲ clamped, and
            # ρaʲ/ρ⁰ ≈ aʲ/a⁰.
            (; ᶠflux_env, ᶠflux_draft, ᶠflux_gm, ᶜa⁰) =
                sgs_massflux_jacobian_fluxes(
                    Yc, ᶜρʲs, ᶠsgsʲs, vj, ᶠuₕ³, ᶠu³, ᶠu³⁰, a_max,
                    sgs_flux_jacobian_upwinding, env_jacobian_upwinding,
                    ᶠset_upwind_matrix_bcs, turbconv_model,
                )
            ᶜρaʲ = _draft_field(Yc.sgsʲs, vj).ρa
            ᶜρʲ = _draft_field(ᶜρʲs, vj)
            ᶜinv_ρ⁰ = @. lazy(1 / (Yc.ρ * ᶜa⁰))
            ᶜaʲ_env = @. lazy(draft_area(ᶜρaʲ, ᶜρʲ) / ᶜa⁰)
            # The environment energy `mse⁰ + K⁰ - p/ρ - Φ` depends on `p` through
            # `mse⁰`, with `ρ⁰ mse⁰ = ρe_tot + p - ...`, and through the grid-mean
            # `-p/ρ`, so a pressure derivative enters with `1/ρ⁰ - 1/ρ`, which
            # vanishes with the drafts.
            ᶜinv_ρ⁰_minus_inv_ρ = @. lazy(ᶜinv_ρ⁰ - 1 / Yc.ρ)
            # dtγ ∂ᵥ((D - R) B_0), acting on χ⁰; dtγ ∂ᵥ(D B_j) + the same times
            # ρaʲ/ρ⁰, minus the derivative with respect to χʲ at fixed ρχ; and
            # dtγ ∂ᵥ(R B), acting on the grid-mean χ.
            ᶜtridiag_env = @. dtγ * ᶜadvdivᵥ_matrix() * ᶠflux_env
            ᶜtridiag = @. dtγ * ᶜadvdivᵥ_matrix() * ᶠflux_draft +
               ᶜtridiag_env * DiagonalMatrixRow(ᶜaʲ_env)
            ᶜtridiag_gm = @. lazy(
                dtγ * ᶜadvdivᵥ_matrix() * ᶠflux_gm * DiagonalMatrixRow(1 / Yc.ρ),
            )

            ᶜkappa_m = @. TD.gas_constant_air(
                thermo_params,
                ᶜq_tot_nonneg,
                ᶜq_liq,
                ᶜq_ice,
            ) / TD.cv_m(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice)
            ᶜ∂p∂ρq_tot = @inline @. lazy(
                ᶜkappa_m * (-e_int_v0 - R_d * T_0 - Δcv_v * (ᶜT - T_0)) + ΔR_v * ᶜT,
            )

            if with_grid_mean
                @. ∂ᶜρe_tot_err_∂ᶜρq_tot +=
                    ᶜtridiag_env * DiagonalMatrixRow(ᶜ∂p∂ρq_tot * ᶜinv_ρ⁰_minus_inv_ρ)

                # The species of a phase share one block.
                MatrixFields.unrolled_foreach(
                    map(tuple, phase_cols, phase_consts),
                ) do (cols, (e_int_q, ∂cv∂q))
                    @inline
                    isempty(cols) && return nothing
                    ᶜ∂e_q = @. ᶜtridiag_env * DiagonalMatrixRow(
                        (ᶜkappa_m * (e_int_q - ∂cv∂q * (ᶜT - T_0)) - R_v * ᶜT) *
                        ᶜinv_ρ⁰_minus_inv_ρ,
                    )
                    MatrixFields.unrolled_foreach(cols) do ∂ᶜρe_tot_err_∂ᶜρq
                        @inline
                        @. ∂ᶜρe_tot_err_∂ᶜρq += ᶜ∂e_q
                    end
                end

                @. ∂ᶜρe_tot_err_∂ᶜρe_tot +=
                    ᶜtridiag_env *
                    DiagonalMatrixRow(ᶜinv_ρ⁰ + ᶜkappa_m * ᶜinv_ρ⁰_minus_inv_ρ) +
                    ᶜtridiag_gm
            end
            @. ∂ᶜρe_tot_err_∂ᶜmseʲ = -(ᶜtridiag)
            @. ∂ᶜρq_tot_err_∂ᶜq_totʲ = -(ᶜtridiag)
            if with_grid_mean
                @. ∂ᶜρq_tot_err_∂ᶜρq_tot +=
                    ᶜtridiag_env * DiagonalMatrixRow(ᶜinv_ρ⁰) + ᶜtridiag_gm
            end

            MatrixFields.unrolled_foreach(tracer_groups) do (∂ᶜρχ_diag, ∂ᶜρχ_sgs_col)
                @inline
                @. ∂ᶜρχ_sgs_col = -(ᶜtridiag)
                with_grid_mean || return nothing
                @. ∂ᶜρχ_diag +=
                    ᶜtridiag_env * DiagonalMatrixRow(ᶜinv_ρ⁰) + ᶜtridiag_gm
            end
        end
    end

    # Second column loop of each draft: the derivatives of the fluxes, with
    # respect to u₃ (through R, added to the grid-mean advection blocks in the
    # loop of the first draft), u₃ʲ (through Dⱼ), and ρaʲ, which enters both Dⱼ
    # and χ⁰ = (ρχ - Σⱼ ρaʲχʲ)/ρ⁰, with ∂χ⁰/∂ρaʲ = -(χʲ - χ⁰)/ρ⁰. Each
    # transported quantity is a tuple of its (row, u₃) block, its (row, u₃ʲ)
    # and (row, ρaʲ) blocks if present, and its draft, environment, and
    # grid-mean values; for the energy these are h - Φ - p/ρ in the subdomains
    # (h = mse + K) and e_tot - Φ in the grid mean.
    sgs_col(row, col) = MatrixFields.has_field(Y, col) ? (matrix[row, col],) : ()
    (; ᶜK⁰) = p.precomputed
    ᶜmse⁰ = ᶜspecific_env_mse(Y, p)
    ᶜp_over_ρ_plus_Φ = @. lazy(ᶜp / Y.c.ρ + ᶜΦ)
    ᶜs⁰ = @. lazy(ᶜmse⁰ + ᶜK⁰ - ᶜp_over_ρ_plus_Φ)
    ᶜs = @. lazy(specific(Y.c.ρe_tot, Y.c.ρ) - ᶜΦ)
    ᶜq_tot⁰ = ᶜspecific_env_value(@name(q_tot), Y, p)
    ᶜq_tot = @. lazy(specific(Y.c.ρq_tot, Y.c.ρ))
    tracer_env_gm_values = unrolled_map(tracer_state_names, χ_names) do s, χ_name
        # Bound before the broadcast, which would otherwise dot `get_field`
        # over `Y` and the name.
        ᶜρχ = MatrixFields.get_field(Y, s)
        (ᶜspecific_env_value(χ_name, Y, p), (@. lazy(specific(ᶜρχ, Y.c.ρ))))
    end
    draft_jacobian_upwinding = jacobian_sgs_upwinding(sgs_flux_jacobian_upwinding)

    foreach_draft(turbconv_model) do vj
        with_grid_mean = vj isa Val{1}
        flux_group(row, ᶜχʲ, ᶜχ⁰, ᶜχ) = (
            matrix[row, @name(f.u₃)],
            sgs_col(row, sgs_u₃_name(vj)),
            sgs_col(row, sgs_state_name(@name(ρa), vj)),
            ᶜχʲ,
            ᶜχ⁰,
            ᶜχ,
        )
        ᶜsgsʲ_field = _draft_field(Y.c.sgsʲs, vj)
        ᶜKʲ = compute_kinetic(Y.c.uₕ, _draft_field(Y.f.sgsʲs, vj).u₃)
        ᶜsʲ = @. lazy(ᶜsgsʲ_field.mse + ᶜKʲ - ᶜp_over_ρ_plus_Φ)
        flux_groups = (
            flux_group(@name(c.ρe_tot), ᶜsʲ, ᶜs⁰, ᶜs),
            (
                MatrixFields.has_field(Y, @name(c.ρq_tot)) ?
                (flux_group(@name(c.ρq_tot), ᶜsgsʲ_field.q_tot, ᶜq_tot⁰, ᶜq_tot),) :
                ()
            )...,
            unrolled_map(
                (s, χ_name, (ᶜχ⁰, ᶜχ)) -> flux_group(
                    s,
                    MatrixFields.get_field(ᶜsgsʲ_field, χ_name),
                    ᶜχ⁰,
                    ᶜχ,
                ),
                tracer_state_names,
                χ_names,
                tracer_env_gm_values,
            )...,
        )

        DataLayouts.foreach_column(
            Y.c, ᶜρʲs, Y.f.sgsʲs, ᶠu³, ᶠu³⁰, ᶠgⁱʲ, flux_groups,
        ) do Yc, ᶜρʲs, ᶠsgsʲs, ᶠu³, ᶠu³⁰, ᶠgⁱʲ, flux_groups
            ᶠuₕ³ = compute_ᶠuₕ³(Yc.uₕ, Yc.ρ)
            ᶠu₃ʲ = _draft_field(ᶠsgsʲs, vj).u₃
            (; ᶠρ, ᶠρaʲ, ᶠu³ʲ_up, ᶠflux_env, ᶜa⁰) =
                sgs_massflux_jacobian_fluxes(
                    Yc, ᶜρʲs, ᶠsgsʲs, vj, ᶠuₕ³, ᶠu³, ᶠu³⁰, a_max,
                    sgs_flux_jacobian_upwinding, env_jacobian_upwinding,
                    ᶠset_upwind_matrix_bcs, turbconv_model,
                )
            ᶜinv_ρ⁰ = @. lazy(1 / (Yc.ρ * ᶜa⁰))
            ᶜtridiag_env = @. lazy(dtγ * ᶜadvdivᵥ_matrix() * ᶠflux_env)
            ᶠupward_g³³ = @. lazy(upward_g³³(ᶠu₃ʲ, ᶠgⁱʲ))
            MatrixFields.unrolled_foreach(
                flux_groups,
            ) do (∂ᶜρχ_err_∂ᶠu₃, u₃ʲ_cols, ρaʲ_cols, ᶜχʲ, ᶜχ⁰, ᶜχ)
                @inline
                ᶠχʲ = sgs_face_value(ᶠu³ʲ_up, ᶜχʲ, draft_jacobian_upwinding)
                ᶠχʲ_wind = sgs_face_value(ᶠuₕ³, ᶜχʲ, draft_jacobian_upwinding)
                ᶠχ⁰ = sgs_face_value(ᶠu³⁰, ᶜχ⁰, env_jacobian_upwinding)
                # -dtγ ∂ᵥ(ρ̂ (χ̂⁰ - χ̂) ∂u³/∂u₃) from R, with g³³, and
                # -dtγ ∂ᵥ(ρ̂aʲ (χ̂ʲ - χ̂⁰) ∂u³ʲ/∂u₃ʲ) from the part of Dⱼ with
                # the draft's own velocity, with g³³ where u₃ʲ > 0
                # (`upward_g³³`)
                if with_grid_mean
                    ᶠχ = sgs_face_value(ᶠu³, ᶜχ, env_jacobian_upwinding)
                    @. ∂ᶜρχ_err_∂ᶠu₃ -=
                        dtγ * ᶜadvdivᵥ_matrix() *
                        DiagonalMatrixRow(ᶠρ * (ᶠχ⁰ - ᶠχ) * g³³(ᶠgⁱʲ))
                end
                MatrixFields.unrolled_foreach(u₃ʲ_cols) do ∂ᶜρχ_err_∂ᶠu₃ʲ
                    @inline
                    @. ∂ᶜρχ_err_∂ᶠu₃ʲ =
                        -dtγ * ᶜadvdivᵥ_matrix() *
                        DiagonalMatrixRow(ᶠρaʲ * (ᶠχʲ - ᶠχ⁰) * ᶠupward_g³³)
                end
                # Dⱼ depends on ρaʲ through the upwinded face values of its two
                # parts, linearized without the clipping at ρaʲ = 0
                ᶠcoefficient_draft = @. lazy(upward_u³(CT3(ᶠu₃ʲ)) * (ᶠχʲ - ᶠχ⁰))
                ᶠcoefficient_wind = @. lazy(ᶠuₕ³ * (ᶠχʲ_wind - ᶠχ⁰))
                ᶠflux_per_ρa_draft = sgs_flux_matrix(
                    ᶠcoefficient_draft,
                    ᶠu³ʲ_up,
                    Val(:first_order),
                    ᶠset_upwind_matrix_bcs,
                )
                ᶠflux_per_ρa_wind = sgs_flux_matrix(
                    ᶠcoefficient_wind,
                    ᶠuₕ³,
                    Val(:first_order),
                    ᶠset_upwind_matrix_bcs,
                )
                ᶠflux_per_ρa = @. lazy(ᶠflux_per_ρa_draft + ᶠflux_per_ρa_wind)
                MatrixFields.unrolled_foreach(ρaʲ_cols) do ∂ᶜρχ_err_∂ᶜρaʲ
                    @inline
                    @. ∂ᶜρχ_err_∂ᶜρaʲ =
                        -dtγ * ᶜadvdivᵥ_matrix() * ᶠflux_per_ρa -
                        ᶜtridiag_env * DiagonalMatrixRow((ᶜχʲ - ᶜχ⁰) * ᶜinv_ρ⁰)
                end
            end
        end
    end
    return nothing
end

"""
    sgs_massflux_jacobian_fluxes(
        Yc, ᶜρʲs, ᶠsgsʲs, val_j, ᶠuₕ³, ᶠu³, ᶠu³⁰, a_max, draft_upwinding,
        env_upwinding, ᶠset_upwind_matrix_bcs, turbconv_model,
    )

The face fluxes and flux matrices of the SGS mass-flux Jacobian of draft `j`
(`val_j = Val(j)`) in one column (`update_sgs_massflux_jacobian!`), as a
`NamedTuple` of lazy fields: the face density `ᶠρ` of the grid-mean advection,
the face `max(ρaʲ, 0)` upwinded from below, `ᶠρaʲ`, the upward unit velocity
`ᶠu³ʲ_up`, the flux `ᶠdraft_flux` of the continuity of draft `j`
(`updraft_ρa_fluxes`, with the draft velocity `ᶠsgsʲs.:(j).u₃` and the
component `ᶠuₕ³` of the horizontal wind across sloping levels), the resolved
flux `ᶠresolved_flux = ρ̂ u³`, the flux matrices `ᶠflux_draft` (`Dⱼ B_j`, with
the part of `Dⱼ` with the draft's own velocity reconstructed from below and the
wind part with `ᶠuₕ³`), `ᶠflux_env` (`(D - R) B_0`, with `D` the sum of the
fluxes of all drafts, upwinded with the environment velocity `ᶠu³⁰`), and
`ᶠflux_gm` (`R B`, upwinded with the grid-mean velocity `ᶠu³`), and the
environment area `ᶜa⁰ = 1 - Σⱼ aʲ`, clamped to `[1 - a_max, 1]`.
"""
@inline function sgs_massflux_jacobian_fluxes(
    Yc, ᶜρʲs, ᶠsgsʲs, val_j, ᶠuₕ³, ᶠu³, ᶠu³⁰, a_max, draft_upwinding,
    env_upwinding, ᶠset_upwind_matrix_bcs, turbconv_model,
)
    one_FT = one(eltype(Yc.ρ))
    ᶜJ = Fields.local_geometry_field(axes(Yc.ρ)).J
    ᶠJ = Fields.local_geometry_field(axes(ᶠu³)).J
    ᶜρaʲ = _draft_field(Yc.sgsʲs, val_j).ρa
    ᶠu₃ʲ = _draft_field(ᶠsgsʲs, val_j).u₃
    ᶠu³ʲ_up = upward_unit_u³(ᶠu³)
    ᶠρ = @. lazy(ᶠinterp(Yc.ρ * ᶜJ) / ᶠJ)
    ᶜρaʲ⁺ = @. lazy(max(zero(ᶜρaʲ), ᶜρaʲ))
    ᶠρaʲ = sgs_face_value(ᶠu³ʲ_up, ᶜρaʲ⁺, Val(:first_order))
    (ᶠmass_flux_draft, ᶠmass_flux_wind) = updraft_ρa_fluxes(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)
    ᶠdraft_flux = @. lazy(ᶠmass_flux_draft + ᶠmass_flux_wind)
    ᶠtotal_draft_flux = total_updraft_ρa_flux(
        Yc.sgsʲs, ᶠsgsʲs, ᶠuₕ³, Val(n_mass_flux_subdomains(turbconv_model)),
    )
    ᶠresolved_flux = @. lazy(ᶠρ * ᶠu³)
    ᶠminus_env_flux = @. lazy(ᶠtotal_draft_flux - ᶠresolved_flux)
    ᶠflux_draft_own = sgs_flux_matrix(
        ᶠmass_flux_draft, ᶠu³ʲ_up, draft_upwinding, ᶠset_upwind_matrix_bcs,
    )
    ᶠflux_draft_wind = sgs_flux_matrix(
        ᶠmass_flux_wind, ᶠuₕ³, draft_upwinding, ᶠset_upwind_matrix_bcs,
    )
    ᶠflux_draft = @. lazy(ᶠflux_draft_own + ᶠflux_draft_wind)
    ᶠflux_env = sgs_flux_matrix(
        ᶠminus_env_flux, ᶠu³⁰, env_upwinding, ᶠset_upwind_matrix_bcs,
    )
    ᶠflux_gm = sgs_flux_matrix(
        ᶠresolved_flux, ᶠu³, env_upwinding, ᶠset_upwind_matrix_bcs,
    )
    ᶜa⁰ = @. lazy(clamp(a⁰(Yc.sgsʲs, ᶜρʲs, turbconv_model), 1 - a_max, one_FT))
    return (;
        ᶠρ, ᶠρaʲ, ᶠu³ʲ_up, ᶠdraft_flux, ᶠresolved_flux,
        ᶠflux_draft, ᶠflux_env, ᶠflux_gm, ᶜa⁰,
    )
end

# The sum over the drafts `1:N` of the flux of the draft continuity
# (`updraft_ρa_flux`), with the draft velocities `ᶠsgsʲs.:(j).u₃`, as a lazy
# face field; the first draft's flux is the first term, so one draft gives its
# flux unchanged.
@inline total_updraft_ρa_flux(ᶜsgsʲs, ᶠsgsʲs, ᶠuₕ³, ::Val{1}) =
    updraft_ρa_flux(ᶠsgsʲs.:(1).u₃, ᶠuₕ³, ᶜsgsʲs.:(1).ρa)
@inline function total_updraft_ρa_flux(ᶜsgsʲs, ᶠsgsʲs, ᶠuₕ³, ::Val{N}) where {N}
    ᶠprevious = total_updraft_ρa_flux(ᶜsgsʲs, ᶠsgsʲs, ᶠuₕ³, Val(N - 1))
    ᶠflux = updraft_ρa_flux(ᶠsgsʲs.:($N).u₃, ᶠuₕ³, ᶜsgsʲs.:($N).ρa)
    return @. lazy(ᶠprevious + ᶠflux)
end

"""
    update_sgs_u₃_and_ρa_jacobian!(matrix, Y, p, dtγ)

Update the Jacobian blocks for the updraft vertical velocity `f.sgsʲs.:(j).u₃`
and area-weighted density `c.sgsʲs.:(j).ρa` (`j ∈ 1:n_sgs`), matching the
physical ODE RHS of `sgs_u₃_implicit_tendency!` and `sgs_ρa_implicit_tendency!`.
For `n_sgs > 1`, each draft's diagonal and self-coupling blocks use the exact
`n`-draft `w⁰` and zero-area mask, while cross-draft off-diagonal couplings
`∂(u₃ʲ)/∂(u₃ᵏ, ρaᵏ)` (`k ≠ j`) through `u₃_other` are omitted from the
preconditioner and resolved by the outer Newton iteration.

For `u₃`, the only nonzero block is the tridiagonal (`u₃, u₃`) block: KE
advection (`∂(w²/2)/∂z` via `ᶠbottom_bias ∘ ᶜgradᵥ`, at the Jacobian updraft
velocity of `fill_jacobian_updraft_velocity!`), linear entrainment drag,
linearized quadratic pressure drag, the `u₃ < 0` fixer, the Patankar barrier
against negative buoyancy, Rayleigh sponge damping when
`p.atmos.rayleigh_sponge` is set, and the stable-draft buoyancy feedback
(`stable_draft_mse_response`).

The `u₃` row has no buoyancy blocks with respect to the draft scalars
(`mseʲ`, `q_totʲ`, condensates): the buoyancy enters each Newton step at the
current iterate and responds to the scalars only at the next iteration. With
those blocks, the buoyancy (`∂u₃/∂χʲ`) and advection (`∂χʲ/∂u₃`) couplings
form a positive feedback loop (faster updraft → warmer air advected from
below → more buoyancy) whose linearization becomes singular, and then flips
the sign of the step, where an almost empty updraft cell sits above a much
warmer one. Lagging the buoyancy breaks the loop and makes the velocity block
of the linear system independent of the draft scalars; the stable-draft
feedback restores the part of the loop that damps, in stably stratified cells.

For `ρa` (at frozen rates), the (`ρa, ρa`) block holds the upwinded mass-flux
divergence at the Jacobian updraft velocity plus the horizontal wind across
sloping levels (with `ᶠupwind_matrix` from `sgs_upwinding_operators`), the net
entrainment minus detrainment, the Patankar barrier on the gross gain, and the
bounds-restoring term; the (`ρa, u₃`) block is the derivative of the
bottom-biased mass flux with respect to the draft velocity.

No-op unless `p.atmos.turbconv_model` is `PrognosticEDMFX` with an updraft
`f.sgsʲs.u₃` field. Runs one column loop per updraft, mutates `matrix`, returns
`nothing`.
"""
function update_sgs_u₃_and_ρa_jacobian!(matrix, Y, p, dtγ)
    p.atmos.turbconv_model isa PrognosticEDMFX || return nothing
    MatrixFields.has_field(Y, @name(f.sgsʲs.:(1).u₃)) || return nothing

    (; params) = p
    (; rayleigh_sponge) = p.atmos
    (; ᶜρʲs, ᶠwʲ_maxs) = p.precomputed
    (; ᶜρ_ref_excess) = p.precomputed
    (; microphysics_model) = p.atmos
    draft_state = draft_thermo_state_function(p)
    (;
        ᶜturb_entrʲs,
        ᶜentr_vel_scaleʲs,
        ᶜentr_nonvel_rateʲs,
        ᶜρ_diffʲs,
    ) = p.precomputed
    (; ᶠgradᵥ_ᶜΦ) = p.core

    FT = Spaces.undertype(axes(Y.c))
    one_C3xACT3 = C3(FT(1)) * CT3(FT(1))'
    I_u₃ = DiagonalMatrixRow(one_C3xACT3)
    turbconv_model = p.atmos.turbconv_model
    turbconv_params = CAP.turbconv_params(params)
    thermo_params = CAP.thermodynamics_params(params)
    α_b = CAP.pressure_normalmode_buoy_coeff1(turbconv_params)
    α_d_all = CAP.pressure_normalmode_drag_coeff(turbconv_params)
    a_min = CAP.min_area(turbconv_params)
    a_max = CAP.max_area(turbconv_params)
    c_R_all = CAP.pressure_drag_plume_radius_slope(turbconv_params)
    R_max_all = CAP.pressure_drag_plume_radius_max(turbconv_params)
    scale_height = CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params)
    nh_pressure = p.atmos.edmfx_model.nh_pressure
    zero_FT = zero(FT)
    one_FT = one(FT)
    two_FT = FT(2)
    # Velocity floor [m/s] of the Patankar barrier on u₃, a numerical scale
    # rather than a physical parameter: it only bounds how far below zero a
    # Newton step against negative buoyancy can take a draft at rest, about
    # -w_floor, and that undershoot does not survive. The `u₃ < 0` fixer in
    # the residual removes it within the next Newton iterations, and with
    # `edmfx_filter` `enforce_edmf_updraft_constraints!` clips u₃ at zero at
    # the stage boundary, so the converged solution does not depend on the
    # value. As a velocity times the face spacing (u₃ = w Δz), it is
    # independent of the precision and the grid.
    w_floor = FT(1e-6)
    detr_buoy_coeff = CAP.detr_buoy_coeff(turbconv_params)
    entr_detr_buoy_inv_tau_max = CAP.entr_detr_buoy_inv_tau_max(turbconv_params)
    detr_massflux_vertdiv_coeff = CAP.detr_massflux_vertdiv_coeff(turbconv_params)
    nonequilibrium_mp =
        p.atmos.microphysics_model isa
        Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
    implicit_0m_mp = p.atmos.microphysics_model isa EquilibriumMicrophysics0M
    ᶜmass_source_rate = p.scratch.ᶜtemp_scalar_5

    (sponge, ᶠz) =
        isnothing(rayleigh_sponge) ? ((), ()) :
        (
            (rayleigh_sponge, Spaces.z_max(axes(Y.f))),
            Fields.coordinate_field(Y.f).z,
        )
    ᶠdz = Fields.Δz_field(axes(Y.f))
    ᶜdz = Fields.Δz_field(axes(Y.c))
    ᶜz = Fields.coordinate_field(Y.c).z
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)

    ᶠbottom_bias_m = MatrixFields.operator_matrix(ᶠbottom_bias)
    ᶜgradᵥ_m = MatrixFields.operator_matrix(ᶜgradᵥ)
    ᶠgⁱʲ = Fields.local_geometry_field(Y.f).gⁱʲ
    ᶠg³³ = g³³_field(axes(Y.f))
    grav = CAP.grav(params)

    (; ᶠupwind_matrix, ᶠset_upwind_matrix_bcs) =
        sgs_upwinding_operators(FT, p.atmos.numerics.edmfx_upwinding)

    n_sgs = n_mass_flux_subdomains(turbconv_model)
    val_n = Val(n_sgs)
    zero_C3xACT3 = zero(one_C3xACT3)
    ᶠboundary_row = TridiagonalMatrixRow(zero_C3xACT3, -one_C3xACT3, zero_C3xACT3)
    foreach_draft(turbconv_model) do vj
        j = _val_int(vj)
        α_d = CAP.draft_param(α_d_all, j)
        c_R = CAP.draft_param(c_R_all, j)
        R_max = CAP.draft_param(R_max_all, j)
        rates = (
            _draft_field(ᶜentr_vel_scaleʲs, vj),
            _draft_field(ᶜentr_nonvel_rateʲs, vj),
            _draft_field(ᶜturb_entrʲs, vj),
        )
        nonequilibrium_mp &&
            updraft_sedimentation_rate!(ᶜmass_source_rate, Y, p, vj, dtγ)
        ᶜr_mass =
            nonequilibrium_mp ? ᶜmass_source_rate :
            implicit_0m_mp ? _draft_field(p.precomputed.ᶜmp_tendencyʲs, vj).dq_tot_dt : ()
        u₃_name_j = sgs_u₃_name(vj)
        ρa_name_j = sgs_state_name(@name(ρa), vj)
        ∂ᶠu₃ʲ_diag = matrix[u₃_name_j, u₃_name_j]
        ∂ᶜρaʲ_diag = matrix[ρa_name_j, ρa_name_j]
        ∂ᶜρaʲ_err_∂ᶠu₃ʲ = matrix[ρa_name_j, u₃_name_j]
        ᶜsgsʲ_field = _draft_field(Y.c.sgsʲs, vj)
        ᶠu₃ʲ_field = _draft_field(Y.f.sgsʲs, vj).u₃
        DataLayouts.foreach_column(
            ∂ᶠu₃ʲ_diag,
            ∂ᶜρaʲ_diag,
            ∂ᶜρaʲ_err_∂ᶠu₃ʲ,
            ᶜsgsʲ_field.ρa,
            Y.c.sgsʲs,
            Y.f.sgsʲs,
            ᶠu₃ʲ_field,
            Y.c.ρ,
            ᶜρ_ref_excess,
            _draft_field(ᶜρ_diffʲs, vj),
            ᶜr_mass,
            ᶜρʲs,
            _draft_field(ᶜρʲs, vj),
            _draft_field(ᶠwʲ_maxs, vj),
            ᶠdz,
            ᶜdz,
            Y.c.uₕ,
            ᶠz,
            ᶠgⁱʲ,
            ᶠg³³,
            rates,
            ᶠgradᵥ_ᶜΦ,
            ᶜz,
            z_sfc,
            ᶜsgsʲ_field,
            (p.core.ᶜΦ, p.precomputed.ᶜp),
            _draft_field(p.precomputed.ᶜTʲs, vj),
        ) do ∂ᶠu₃ʲ_diag,
        ∂ᶜρaʲ_diag,
        ∂ᶜρaʲ_err_∂ᶠu₃ʲ,
        ᶜρaʲ,
        ᶜsgsʲs,
        ᶠsgsʲs,
        ᶠu₃ʲ,
        ᶜρ,
        ᶜρ_ref_excess,
        ᶜρ_diffʲ,
        ᶜr_mass_column,
        ᶜρʲs_col,
        ᶜρʲ,
        ᶠwʲ_max,
        ᶠdz,
        ᶜdz,
        ᶜuₕ,
        ᶠz,
        ᶠgⁱʲ,
        ᶠg³³,
        rates,
        ᶠgradᵥ_ᶜΦ,
        ᶜz,
        z_sfc,
        ᶜsgsʲ,
        (ᶜΦ, ᶜp),
        ᶜTʲ
            @inline
            (ᶜentr_vel_scaleʲ, ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ) = rates
            ᶜmseʲ = ᶜsgsʲ.mse
            ᶜstateʲ = @inline @. lazy(draft_state(ᶜsgsʲ, ᶜΦ, ᶜp))
            (ᶜq_lclʲ, ᶜq_iclʲ) =
                updraft_cloud_condensate(ᶜsgsʲ, ᶜstateʲ, microphysics_model)
            ᶠu₃_data = @. ᶠu₃ʲ.components.data.:1
            ᶠlg = Fields.local_geometry_field(axes(ᶠu₃ʲ))
            ᶠw = @. get_physical_w(ᶠu₃ʲ, ᶠlg)
            ᶜaʲ = @. draft_area(ᶜρaʲ, ᶜρʲ)
            ᶜa⁰ = @. clamp(a⁰(ᶜsgsʲs, ᶜρʲs_col, turbconv_model), one_FT - a_max, one_FT)
            ᶜa⁰_inv = @. one_FT / ᶜa⁰
            ᶜγʲ = @. _draft_rel_vel_factor(ᶜaʲ, ᶜa⁰, ᶜa⁰_inv, turbconv_model)
            ᶜlower_limiter_factor =
                @. lower_area_limiter_factor(ᶜaʲ, turbconv_params)
            ᶜupper_limiter_factor =
                @. upper_area_limiter_factor(ᶜaʲ, turbconv_params)
            ᶜbuoy_inv_time_scale = @. ᶜinterp(
                detr_buoy_inv_time_scale(
                    ᶠw,
                    vertical_buoyancy_acceleration(ᶠinterp(ᶜρ_diffʲ), ᶠgradᵥ_ᶜΦ, ᶠlg),
                    entr_detr_buoy_inv_tau_max,
                ),
            )
            ᶠuₕ³ = compute_ᶠuₕ³(ᶜuₕ, ᶜρ)
            ᶠρa_flux = updraft_ρa_flux(ᶠu₃ʲ, ᶠuₕ³, ᶜρaʲ)
            ᶜone_minus_prefactor = @. ρa_mass_flux_detr_prefactor(
                ᶜadvdivᵥ(ᶠρa_flux), ᶜupper_limiter_factor, ᶜlower_limiter_factor,
                detr_massflux_vertdiv_coeff,
            )
            ᶜr_massʲ = ᶜr_mass_column === () ? zero_FT : ᶜr_mass_column

            ᶜρ_ref = @. lazy(ᶜρ + ᶜρ_ref_excess)
            ᶠbuoyancy = @. -(one_FT - α_b) * ᶠinterp((ᶜρʲ - ᶜρ_ref) / ᶜρʲ) *
               ᶠgradᵥ_ᶜΦ.components.data.:1
            ᶠlinear_drag = if turbconv_model isa PrognosticEDMFX{1}
                ᶜlinear_rate = @. u₃_linear_sink_rate(
                    ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ, ᶜa⁰_inv,
                )
                ᶜquadratic_rate = @. u₃_quadratic_sink_rate(
                    ᶜentr_vel_scaleʲ, ᶜaʲ, ᶜa⁰, ᶜa⁰_inv,
                    nh_pressure, α_d, scale_height, a_min, a_max, ᶜz, z_sfc, c_R,
                    R_max,
                )
                @. ᶠinterp(ᶜlinear_rate) +
                   two_FT * ᶠinterp(ᶜquadratic_rate) / ᶠdz * abs(ᶠu₃_data) +
                   ifelse(ᶠu₃_data < zero_FT, one_FT, zero_FT) +
                   ifelse(
                       ᶠbuoyancy < zero_FT,
                       -1 * ᶠbuoyancy / max(ᶠu₃_data, w_floor * ᶠdz),
                       zero_FT,
                   )
            else
                ᶜlinear_base = @. ᶜentr_nonvel_rateʲ + ᶜturb_entrʲ
                ᶜdrag_coeff = @. ifelse(
                    nh_pressure,
                    pressure_drag_coefficient(
                        α_d, scale_height, ᶜaʲ, ᶜa⁰, a_min, a_max, ᶜz, z_sfc, c_R,
                        R_max,
                    ),
                    zero_FT,
                )
                ᶜquad_base = @. ᶜentr_vel_scaleʲ + ᶜa⁰ * ᶜdrag_coeff
                ᶠu₃_other = _other_drafts_u₃_env(
                    ᶜsgsʲs, ᶠsgsʲs, ᶜρ, vj, a_max, turbconv_model,
                )
                ᶠγʲ = @. ᶠinterp(ᶜγʲ)
                ᶠu₃_rel = @. ᶠγʲ * ᶠu₃_data - ᶠu₃_other
                @. ᶠinterp(ᶜlinear_base) * ᶠγʲ +
                   two_FT * ᶠinterp(ᶜquad_base) * ᶠγʲ / ᶠdz * abs(ᶠu₃_rel) +
                   ifelse(ᶠu₃_data < zero_FT, one_FT, zero_FT) +
                   ifelse(
                       ᶠbuoyancy < zero_FT,
                       -1 * ᶠbuoyancy / max(ᶠu₃_data, w_floor * ᶠdz),
                       zero_FT,
                   )
            end
            # Jacobian updraft velocity (`jacobian_updraft_u³`) for
            # the diagonal advection of u₃ (KE) and ρa: an upper bound on the
            # velocity after the step keeps each Newton step monotone when the
            # updraft accelerates within the solve, and keeps the (ρa, u₃) block
            # from draining a cell of more ρa than it holds.
            ᶠu³ʲ_jac = @. lazy(jacobian_updraft_u³(ᶠwʲ_max, ᶠlg))
            # Buoyancy feedback of a stably stratified draft, which the omitted
            # buoyancy derivatives would otherwise leave to alternating Newton
            # iterates: the Schur complement of the omitted u₃–mse–buoyancy
            # coupling, `-∂(u₃ₜ)/∂mse · (mse block)⁻¹ · ∂(mseₜ)/∂u₃` with the mse
            # block replaced by its diagonal, entered in the u₃ block below as
            # `ᶠbuoyancy_to_u₃ₜ * ᶠinterp * ᶜmse_response * ᶜbottom_bias * ᶠJ g³³`:
            # - the face buoyancy is `ᶠinterp` of the cell buoyancies, and its
            #   u₃ tendency is `(1 - α_b) (∇Φ)₃ / g` per m/s² of buoyancy;
            # - the upwinded mse of a cell responds only to the velocity at its
            #   bottom face, through the face flux `J u³ = J g³³ u₃` divided by
            #   the cell's `J` (`stable_draft_mse_response`).
            # Each cell therefore enters half on the diagonal of the face below
            # it and half on the sub-diagonal of the face above it.
            ᶜJ = Fields.local_geometry_field(axes(ᶜρaʲ)).J
            ᶜmse_response = @. lazy(
                stable_draft_mse_response(
                    draft_buoyancy_per_mse(thermo_params, ᶜTʲ, ᶜρʲ, ᶜq_lclʲ, ᶜq_iclʲ),
                    ᶜbottom_bias(u³_component(ᶠgradᵥ(ᶜmseʲ))),
                    dtγ * ᶜbottom_bias(ᶠlg.J * u³_component(ᶠu³ʲ_jac)) / ᶜJ,
                    ᶜJ,
                    dtγ,
                ),
            )
            ᶠbuoyancy_to_u₃ₜ = @. lazy((1 - α_b) * ᶠgradᵥ_ᶜΦ.components.data.:1 / grav)
            # The horizontal wind's component across sloping levels, which the
            # ρa residual upwinds apart from the draft's own velocity
            # (`updraft_ρa_flux`); its boundary faces carry no flux.
            ᶠzero_boundary_faces = Operators.SetBoundaryOperator(
                bottom = Operators.SetValue(zero_FT),
                top = Operators.SetValue(zero_FT),
            )
            ᶠJuₕ³ = @. lazy(ᶠzero_boundary_faces(ᶠlg.J * u³_component(ᶠuₕ³)))
            # u₃ block: KE advection, drag, and the stable-draft buoyancy
            # feedback. Allocation form required: LazyOneArgFDOperatorMatrix
            # cannot left-multiply in @. in-place.
            ᶠu₃ʲ_pos_CT3 = @. adjoint(ᶠu³ʲ_jac)
            if !isempty(sponge)
                (sponge_model, zmax) = sponge
                ᶠu₃_diag = @. dtγ * (
                    -(
                        ᶠbottom_bias_m() *
                        (ᶜgradᵥ_m() * DiagonalMatrixRow(ᶠu₃ʲ_pos_CT3))
                    ) -
                    DiagonalMatrixRow(
                        (ᶠlinear_drag + β_rayleigh_u₃(sponge_model, ᶠz, zmax)) *
                        (one_C3xACT3,),
                    ) -
                    DiagonalMatrixRow(ᶠbuoyancy_to_u₃ₜ * (one_C3xACT3,)) * (
                        ᶠinterp_matrix() * (
                            DiagonalMatrixRow(ᶜmse_response) * (
                                ᶜbottom_bias_matrix() *
                                DiagonalMatrixRow(ᶠlg.J * ᶠg³³)
                            )
                        )
                    )
                ) - (I_u₃,)
                @. ∂ᶠu₃ʲ_diag = ᶠu₃_diag
            else
                ᶠu₃_diag = @. dtγ * (
                    -(
                        ᶠbottom_bias_m() *
                        (ᶜgradᵥ_m() * DiagonalMatrixRow(ᶠu₃ʲ_pos_CT3))
                    ) -
                    DiagonalMatrixRow(ᶠlinear_drag * (one_C3xACT3,)) -
                    DiagonalMatrixRow(ᶠbuoyancy_to_u₃ₜ * (one_C3xACT3,)) * (
                        ᶠinterp_matrix() * (
                            DiagonalMatrixRow(ᶜmse_response) * (
                                ᶜbottom_bias_matrix() *
                                DiagonalMatrixRow(ᶠlg.J * ᶠg³³)
                            )
                        )
                    )
                ) - (I_u₃,)
                @. ∂ᶠu₃ʲ_diag = ᶠu₃_diag
            end
            # Net (ε−δ) rate for the ρa diagonal: buoyancy-driven detrainment
            # and condensate mass source, frozen at the current iterate.
            ᶜentr_minus_detr = @. ρa_net_entr_detr_rate(
                ᶜentr_vel_scaleʲ, ᶜinterp(ᶠw), ᶜentr_nonvel_rateʲ,
                ᶜlower_limiter_factor, detr_buoy_coeff, ᶜbuoy_inv_time_scale,
            ) + ᶜr_massʲ
            # Patankar barrier on the gross gain G of ρa (entrainment,
            # condensate mass source, and inflow at the Jacobian velocity: from
            # below with the draft's velocity, and from whichever side the
            # horizontal wind's component across sloping levels comes from),
            # Jacobian only: −G / gap with gap = max(ρʲ a_min, ρʲ a_hard − ρa)
            # and a_hard = (1 + a_max)/2, so a step cannot carry a past a_hard
            # from any source, while decay near a_max keeps most of its step.
            # The barrier adds to the diagonal only; the inflow in G also enters
            # the advection matrix, but there as the off-diagonal coupling to
            # the neighbouring cells, so it is not counted twice.
            ᶜwind_inflow = @. lazy(
                (
                    ᶜbottom_bias(max(ᶠJuₕ³, zero_FT) * ᶠbottom_bias(ᶜρaʲ)) +
                    ᶜtop_bias(-min(ᶠJuₕ³, zero_FT) * ᶠtop_bias(ᶜρaʲ))
                ) / ᶜJ,
            )
            ᶜgross_gain = @. (
                   ᶜentr_vel_scaleʲ * abs(ᶜinterp(ᶠw)) + ᶜentr_nonvel_rateʲ +
                   max(ᶜr_massʲ, zero_FT)
               ) * ᶜρaʲ + ᶜbottom_bias(ᶠwʲ_max * ᶠbottom_bias(ᶜρaʲ)) / ᶜdz +
               ᶜwind_inflow
            ᶜentr_minus_detr = @. min(ᶜentr_minus_detr, zero_FT) -
               ᶜgross_gain / max(ᶜρʲ * a_min, ᶜρʲ * (one_FT + a_max) / two_FT - ᶜρaʲ)
            # Derivative of the bounds-restoring tendency: 1 s⁻¹ when ρa is
            # outside [0, ρʲ·a_max] (or outside the joint Σ aʲ ≤ a_max,
            # Σ ρaʲ ≤ ρ·a_max bound for n ≥ 2).
            if turbconv_model isa PrognosticEDMFX{1}
                ᶜentr_minus_detr = @. ᶜentr_minus_detr -
                   ∂ρa_bounds_restoring_rate_∂ρa(ᶜρaʲ, ᶜρʲ, a_max)
            else
                ᶜa_tot = _col_total_pos_draft_area(ᶜsgsʲs, ᶜρʲs_col, val_n)
                ᶜρa_tot = _col_total_pos_draft_ρa(ᶜsgsʲs, val_n)
                ᶜentr_minus_detr = @. ᶜentr_minus_detr -
                   _∂ρa_joint_bounds_restoring_rate_∂ρa(
                    ᶜρaʲ, ᶜρʲ, ᶜa_tot, ᶜρa_tot, ᶜρ, a_max,
                )
            end
            # ρa diagonal: prefactor-scaled mass-flux divergence + entr-detr
            # diagonal. ρa uses conservative div(ρa·u³); no extra divᵥ(u³)
            # dilution term (advective form only). The prefactor
            # ᶜone_minus_prefactor matches the residual's
            # convergence-detrainment scaling. Allocation form required:
            # ᶜadvdivᵥ_matrix() cannot left-multiply in @. in-place.
            ᶜρa_diag = @. dtγ * (
                DiagonalMatrixRow(ᶜentr_minus_detr) -
                DiagonalMatrixRow(ᶜone_minus_prefactor) * ᶜadvdivᵥ_matrix() *
                (
                    ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠu³ʲ_jac)) +
                    ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠuₕ³))
                )
            ) - (I,)
            @. ∂ᶜρaʲ_diag = ᶜρa_diag
            # ∂(ρaʲ)/∂(ᶠu₃ʲ): the residual upwinds the upward part of the
            # draft's own velocity from below, apart from the horizontal wind,
            # and carries the non-negative part of ρaʲ (`updraft_ρa_fluxes`),
            # so the block is max(ρaʲ, 0) of the cell below where u₃ʲ > 0, and
            # zero elsewhere.
            @. ∂ᶜρaʲ_err_∂ᶠu₃ʲ =
                dtγ * -(DiagonalMatrixRow(ᶜone_minus_prefactor) * ᶜadvdivᵥ_matrix()) *
                DiagonalMatrixRow(
                    max(zero_FT, ᶠbottom_bias(ᶜρaʲ)) * upward_g³³(ᶠu₃ʲ, ᶠgⁱʲ),
                )
        end
        Fields.level(∂ᶠu₃ʲ_diag, half) .= (ᶠboundary_row,)
        Fields.level(∂ᶠu₃ʲ_diag, Spaces.nlevels(axes(Y.c)) + half) .= (ᶠboundary_row,)
    end
    return nothing
end

"""
    update_jacobian!(alg::ManualSparseJacobian, cache, Y, p, dtγ, t)

Update all blocks of the sparse `∂R/∂Y = dtγ ∂Yₜ/∂Y - I` in `cache.matrix`.

Delegates to one update function per process, mirroring the structure of
`implicit_tendency!`. The update functions communicate through the matrix
blocks and through `p.scratch`, so their relative order matters; the ordering
contract is spelled out in the comment in the body. Reads the precomputed
quantities set by `set_implicit_precomputed_quantities!`, mutates
`cache.matrix` and `p.scratch`, and returns `nothing`.
"""
function update_jacobian!(alg::ManualSparseJacobian, cache, Y, p, dtγ, t)
    (; topography_flag, diffusion_flag) = cache.derivative_flags
    (; matrix) = cache

    # Ordering contract between the process updates:
    #   - The ρe_tot and ρq_tot diagonal blocks and their couplings to each
    #     other (moist) are initialized by update_sedimentation_jacobian!, and
    #     their couplings to ρ (both moist and dry) and the ρe_tot diagonal of
    #     dry configurations by update_diffusion_jacobian! (or by
    #     update_sgs_massflux_jacobian! when diffusion is explicit); all are
    #     accumulated into by the updates that follow.
    #   - The ρtke diagonal block is initialized to its first-order upwind
    #     advection operator minus `I` by update_sedimentation_jacobian! (and
    #     accumulated into, while `(ρtke, ρ)` is assigned, by
    #     update_diffusion_jacobian! when diffusion is implicit); velocity
    #     blocks are omitted to preserve M-matrix positivity when `u³` reverses
    #     sign.
    #   - The updraft mse and q_tot diagonal blocks are set by
    #     update_sgs_advection_jacobian! and accumulated into by the SGS
    #     diffusion, entrainment, and boundary condition updates.
    #   - fill_jacobian_updraft_velocity! sets the updraft advection velocity
    #     of update_sgs_advection_jacobian! and update_sgs_u₃_and_ρa_jacobian!.
    #   - The `(ρq_x, sgsʲs.:(j).q_x)` off-diagonal blocks are initialized by
    #     update_sgs_massflux_jacobian! when `sgs_mass_flux` is active and
    #     accumulated into by update_implicit_microphysics_jacobian! (which
    #     assigns them directly when `sgs_mass_flux` is inactive).
    #   - The eddy diffusivities are computed once and shared between the
    #     grid-scale and SGS diffusion updates.
    update_advection_jacobian!(matrix, Y, p, dtγ, topography_flag)
    update_sedimentation_jacobian!(matrix, Y, p, dtγ)
    eddy_diffusivities =
        use_derivative(diffusion_flag) ? eddy_diffusivity_coefficients!(Y, p) :
        nothing
    update_diffusion_jacobian!(
        matrix,
        Y,
        p,
        dtγ,
        diffusion_flag,
        eddy_diffusivities,
    )
    fill_jacobian_updraft_velocity!(Y, p, dtγ)
    update_sgs_advection_jacobian!(matrix, Y, p, dtγ)
    update_sgs_u₃_and_ρa_jacobian!(matrix, Y, p, dtγ)
    update_sgs_diffusion_and_entr_detr_jacobian!(matrix, Y, p, dtγ, diffusion_flag)
    update_sgs_boundary_condition_jacobian!(matrix, Y, p, dtγ)
    update_sgs_massflux_jacobian!(matrix, Y, p, dtγ)
    update_implicit_microphysics_jacobian!(matrix, Y, p, dtγ)

    # NOTE: All velocity tendency derivatives should be set BEFORE this call.
    zero_velocity_jacobian!(matrix, Y, p, t)
    return nothing
end

"""
    invert_jacobian!(alg::ManualSparseJacobian, cache, ΔY, R)

Solve `(∂R/∂Y) ΔY = R` for `ΔY` with the nested block solver from
`jacobian_solver_algorithm`. Mutates `ΔY`.
"""
invert_jacobian!(::ManualSparseJacobian, cache, ΔY, R) =
    LinearAlgebra.ldiv!(ΔY, cache.matrix, R)

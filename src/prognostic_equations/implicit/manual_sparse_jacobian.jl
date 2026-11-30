import LinearAlgebra: I, Adjoint

using ClimaCore.MatrixFields
import ClimaCore.MatrixFields: @name
import UnrolledUtilities:
    unrolled_any, unrolled_filter, unrolled_flatmap, unrolled_map, unrolled_unique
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
`ρq_tot`, `ρe_tot`, and `ρ`), the diagonal vapor-coupling blocks
`(ρq_μ, ρq_tot)` and `(ρq_μ, ρq_ν)` (`μ ≠ ν`) for
`NonEquilibriumMicrophysics1M`, and the tridiagonal diagonal block of `ρtke`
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
    zero_diag(Yc) = begin
        f = similar(Yc, DiagonalMatrixRow{FT})
        fill!(parent(f), zero(FT))
        f
    end
    gs_mp1m_vapor_blocks =
        atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
        !isempty(mass_names) &&
        MatrixFields.has_field(Y, @name(c.ρq_tot)) ?
        begin
            qt_name = @name(c.ρq_tot)
            qt_pairs =
                map(name -> (name, qt_name) => zero_diag(Y.c), mass_names)
            cross_pairs = reduce(
                (acc, row_n) -> (
                    acc...,
                    map(
                        col_n -> (row_n, col_n) => zero_diag(Y.c),
                        unrolled_filter(
                            col_n -> col_n !== row_n,
                            mass_names,
                        ),
                    )...,
                ),
                mass_names;
                init = (),
            )
            (qt_pairs..., cross_pairs...)
        end : ()
    return (
        ρtke_block...,
        (@name(c.ρe_tot), @name(c.ρe_tot)) => similar(Y.c, TridiagonalRow),
        (@name(c.ρq_tot), @name(c.ρq_tot)) => similar(Y.c, TridiagonalRow),
        (@name(c.ρe_tot), @name(c.ρq_tot)) => similar(Y.c, TridiagonalRow),
        map(
            name -> (name, name) => similar(Y.c, TridiagonalRow),
            sedimenting_names,
        )...,
        gs_mp1m_vapor_blocks...,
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

"""
    sgs_advection_jacobian_blocks(Y, atmos)

Allocate the diagonal Jacobian blocks of the advected updraft scalars, plus the
couplings of the sedimenting SGS condensate masses to the updraft `q_tot` and
`mse`, and, for `NonEquilibriumMicrophysics1M`, the zero-initialized updraft
vapor-coupling blocks `(q_μʲ, q_totʲ)` and `(q_μʲ, q_νʲ)` (`μ ≠ ν`) and the
lower-triangular `(ρq_μ, q_totʲ)` and `(ρq_μ, q_νʲ)` blocks populated by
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
    sgs_scalar_names =
        unrolled_map(sgs_state_name, advected_sgs_scalar_names(Y))
    sgs_mass_names =
        unrolled_map(sgs_state_name, sedimenting_sgs_mass_names(Y))
    mp1m_mass_names =
        atmos.microphysics_model isa NonEquilibriumMicrophysics1M ?
        unrolled_filter(
            n -> MatrixFields.has_field(Y, get_χʲ_name_from_ρχ_name(n)),
            unrolled_map(center_state_name, sedimenting_mass_names(Y)),
        ) : ()
    has_u₃ʲ = MatrixFields.has_field(Y, @name(f.sgsʲs.:(1).u₃))
    zero_tridiag(Yc) = begin
        f = similar(Yc, TridiagonalRow)
        fill!(parent(f), zero(FT))
        f
    end
    zero_diag(Yc) = begin
        f = similar(Yc, DiagonalMatrixRow{FT})
        fill!(parent(f), zero(FT))
        f
    end
    sgs_mp1m_vapor_blocks =
        atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
        !isempty(sgs_mass_names) &&
        MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_tot)) ?
        begin
            qt_name = @name(c.sgsʲs.:(1).q_tot)
            qt_pairs =
                map(name -> (name, qt_name) => zero_diag(Y.c), sgs_mass_names)
            cross_pairs = reduce(
                (acc, row_n) -> (
                    acc...,
                    map(
                        col_n -> (row_n, col_n) => zero_diag(Y.c),
                        unrolled_filter(
                            col_n -> col_n !== row_n,
                            sgs_mass_names,
                        ),
                    )...,
                ),
                sgs_mass_names;
                init = (),
            )
            gs_qt_pairs =
                map(name -> (name, qt_name) => zero_diag(Y.c), mp1m_mass_names)
            gs_cross_pairs = reduce(
                (acc, row_n) -> (
                    acc...,
                    map(
                        col_n -> (row_n, col_n) => zero_diag(Y.c),
                        unrolled_filter(
                            col_n -> col_n !== get_χʲ_name_from_ρχ_name(row_n),
                            sgs_mass_names,
                        ),
                    )...,
                ),
                mp1m_mass_names;
                init = (),
            )
            (qt_pairs..., cross_pairs..., gs_qt_pairs..., gs_cross_pairs...)
        end : ()
    return (
        map(
            name -> (name, name) => similar(Y.c, TridiagonalRow),
            sgs_scalar_names,
        )...,
        sgs_mp1m_vapor_blocks...,
        map(
            name ->
                (@name(c.sgsʲs.:(1).q_tot), name) =>
                    similar(Y.c, TridiagonalRow),
            sgs_mass_names,
        )...,
        map(
            name ->
                (@name(c.sgsʲs.:(1).mse), name) =>
                    similar(Y.c, TridiagonalRow),
            sgs_mass_names,
        )...,
        map(
            name ->
                (name, get_χʲ_name_from_ρχ_name(name)) => zero_tridiag(Y.c),
            mp1m_mass_names,
        )...,
        # ∂(χʲ)/∂(f.u₃ʲ): sensitivity of updraft scalar advection to updraft
        # vertical velocity. Set by `update_sgs_advection_jacobian!`.
        (
            has_u₃ʲ ?
            map(
                name ->
                    (name, @name(f.sgsʲs.:(1).u₃)) =>
                        similar(Y.c, BidiagonalRow_ACT3),
                sgs_scalar_names,
            ) : ()
        )...,
    )
end

"""
    sgs_u₃_and_ρa_jacobian_blocks(Y, atmos)

Allocate the diagonal Jacobian blocks for the updraft vertical velocity and
area-weighted density introduced by `sgs_u₃_implicit_tendency!` and
`sgs_ρa_implicit_tendency!`. Returns `()` unless `atmos.turbconv_model` is a
`PrognosticEDMFX` with an updraft `f.sgsʲs.:(1).u₃` field.
"""
function sgs_u₃_and_ρa_jacobian_blocks(Y, atmos)
    (
        atmos.turbconv_model isa PrognosticEDMFX &&
        MatrixFields.has_field(Y, @name(f.sgsʲs.:(1).u₃))
    ) || return ()
    FT = Spaces.undertype(axes(Y.c))
    (; TridiagonalRow, TridiagonalRow_C3xACT3, BidiagonalRow_ACT3) =
        jacobian_row_types(FT)
    return (
        (@name(f.sgsʲs.:(1).u₃), @name(f.sgsʲs.:(1).u₃)) =>
            similar(Y.f, TridiagonalRow_C3xACT3),
        (@name(c.sgsʲs.:(1).ρa), @name(c.sgsʲs.:(1).ρa)) =>
            similar(Y.c, TridiagonalRow),
        # ∂(ρaʲ)/∂(ᶠu₃ʲ): sensitivity of updraft area flux to updraft velocity.
        # Set by `update_sgs_u₃_and_ρa_jacobian!`.
        (@name(c.sgsʲs.:(1).ρa), @name(f.sgsʲs.:(1).u₃)) =>
            similar(Y.c, BidiagonalRow_ACT3),
    )
end

"""
    sgs_massflux_jacobian_blocks(Y, atmos)

Allocate the Jacobian blocks for the contributions of the SGS mass flux to the
grid-mean scalars.

These are the `(grid-mean tracer, updraft tracer)` blocks and the `ρe_tot`
coupling to the updraft `mse`; the SGS velocity derivatives with
respect to the grid-mean `f.u₃` accumulate into the `(sedimenting tracer, f.u₃)` blocks of `advection_jacobian_blocks`. Derivatives with respect to the
updraft `f.sgsʲs.:(1).u₃` and the updraft area `c.sgsʲs.:(1).ρa` are also
allocated here when the corresponding SGS state variables are present.

Returns `()` unless `atmos.turbconv_model` is a `PrognosticEDMFX` with
`edmfx_model.sgs_mass_flux` enabled.

# Returns

`Tuple` of `(row_name, col_name) => block` pairs.
"""
function sgs_massflux_jacobian_blocks(Y, atmos)
    (
        atmos.turbconv_model isa PrognosticEDMFX &&
        atmos.edmfx_model.sgs_mass_flux
    ) || return ()
    FT = Spaces.undertype(axes(Y.c))
    (; TridiagonalRow, BidiagonalRow_ACT3) = jacobian_row_types(FT)
    tracer_names = unrolled_filter(
        name -> MatrixFields.has_field(Y, get_χʲ_name_from_ρχ_name(name)),
        unrolled_map(center_state_name, microphysics_tracer_names(Y)),
    )
    has_u₃ʲ = MatrixFields.has_field(Y, @name(f.sgsʲs.:(1).u₃))
    has_ρaʲ = MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).ρa))
    has_q_tot = MatrixFields.has_field(Y, @name(c.ρq_tot))
    return (
        map(
            name ->
                (name, get_χʲ_name_from_ρχ_name(name)) =>
                    similar(Y.c, TridiagonalRow),
            tracer_names,
        )...,
        (@name(c.ρe_tot), @name(c.sgsʲs.:(1).mse)) =>
            similar(Y.c, TridiagonalRow),
        # ∂(grid-mean scalar)/∂(f.u₃ʲ): sensitivity of the mass-flux correction
        # to the updraft vertical velocity. Accumulated in
        # `update_sgs_massflux_jacobian!` on top of the grid-mean advection
        # derivative already set by `update_advection_jacobian!`.
        (
            has_u₃ʲ ?
            (
                (@name(c.ρe_tot), @name(f.sgsʲs.:(1).u₃)) =>
                    similar(Y.c, BidiagonalRow_ACT3),
                (
                    has_q_tot ?
                    (
                        (@name(c.ρq_tot), @name(f.sgsʲs.:(1).u₃)) =>
                            similar(Y.c, BidiagonalRow_ACT3),
                    ) : ()
                )...,
                map(
                    name ->
                        (name, @name(f.sgsʲs.:(1).u₃)) =>
                            similar(Y.c, BidiagonalRow_ACT3),
                    tracer_names,
                )...,
            ) : ()
        )...,
        # ∂(grid-mean scalar)/∂(c.ρaʲ): sensitivity of the mass-flux correction
        # to the updraft area. Accumulated in `update_sgs_massflux_jacobian!`.
        (
            has_ρaʲ ?
            (
                (@name(c.ρe_tot), @name(c.sgsʲs.:(1).ρa)) =>
                    similar(Y.c, TridiagonalRow),
                (
                    has_q_tot ?
                    (
                        (@name(c.ρq_tot), @name(c.sgsʲs.:(1).ρa)) =>
                            similar(Y.c, TridiagonalRow),
                    ) : ()
                )...,
                map(
                    name ->
                        (name, @name(c.sgsʲs.:(1).ρa)) =>
                            similar(Y.c, TridiagonalRow),
                    tracer_names,
                )...,
            ) : ()
        )...,
    )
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
    merged = unrolled_unique(pair -> pair.first, block_pairs)
    keys_and_types =
        unrolled_unique(pair -> (pair.first, typeof(pair.second)), block_pairs)
    length(keys_and_types) == length(merged) ||
        error("Jacobian block requested with two different types")
    return merged
end

"""
    jacobian_diagonal_names(Y)

Return a `Tuple` of the state variable names that require a diagonal Jacobian
block: every top-level field of `Y.c` and `Y.f`, every field of the first
updraft `Y.c.sgsʲs.:(1)` together with `f.sgsʲs.:(1).u₃`, and `sfc` when the
state has a surface field. Called from `fallback_identity_blocks`.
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
        (
            unrolled_map(
                sgs_state_name,
                MatrixFields.top_level_names(Y.c.sgsʲs.:(1)),
            )...,
            @name(f.sgsʲs.:(1).u₃),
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
    missing_names = unrolled_filter(jacobian_diagonal_names(Y)) do name
        !unrolled_any(pair -> pair.first == (name, name), block_pairs)
    end
    return unrolled_map(name -> (name, name) => FT(-1) * I, missing_names)
end

@inline _band_diag(row::TridiagonalMatrixRow) = row.entries[2]
@inline _band_diag(row::DiagonalMatrixRow) = row.entries[1]

"""
    _WaterCoupledSolve(species_names, qt_name, ρ_name, n_iters)

`MatrixFields.FieldMatrixSolverAlgorithm` for a coupled water block
`(q_lcl, q_icl, q_rai, q_sno, [ρ,] q_tot)` (updraft specific contents with
`ρ_name = nothing`, or grid-mean densities with `ρ_name = @name(c.ρ)`) under 1M
implicit microphysics.

Each condensate row `μ` has the form
`B_μ Δq_μ + γ_μ (Δq_tot - Σ_ν Δq_ν) = b_μ`, where `B_μ = A_μ + M_μ - δ_μ` is
tridiagonal (`A_μ` advection/entrainment/diffusion minus `I`, `M_μ`
sedimentation, `δ_μ ≥ 0` pool-depletion rate) and `γ_μ = dtγ c_μ ≥ 0` is the
vapor-saturation coupling stored in `A[μ, q_tot]` (with `A[μ, ν] = -A[μ, q_tot]`
for `ν ≠ μ`). When `ρ_name` is present, row `ρ` has
`A[ρ, ρ] Δρ + Σ_μ A[ρ, μ] Δq_μ = b_ρ` and row `q_tot` optionally couples to `ρ`
via `A[q_tot, ρ]`.

Eliminating `Δq_v = Δq_tot - Σ_μ Δq_μ` preserves the sedimentation invariant
`Δq_v = 0` when `b_t = Σ_μ b_μ` (so the vapor-coupling diagonal `-γ_μ` does not
attenuate sedimentation of `q_sno` relative to `q_tot`) while capturing joint
multi-species vapor competition in one pass, followed by `n_iters - 1`
defect-correction passes to handle `δ_μ > 0`, `A_μ ≠ A_t`, and `A[q_tot, ρ]`.
"""
struct _WaterCoupledSolve{
    N <: NTuple{<:Any, MatrixFields.FieldName},
    QT <: MatrixFields.FieldName,
    R <: Union{Nothing, MatrixFields.FieldName},
} <: MatrixFields.FieldMatrixSolverAlgorithm
    species_names::N
    qt_name::QT
    ρ_name::R
    n_iters::Int
end
Base.zero(alg::_WaterCoupledSolve) = alg

function _water_coupled_solve!(
    alg::_WaterCoupledSolve,
    x,
    A,
    b,
    ws,
    solve_single!::F,
) where {F}
    snames = alg.species_names
    qt = alg.qt_name
    ρ_n = alg.ρ_name
    has_qt_ρ = !isnothing(ρ_n) && ((qt, ρ_n) in keys(A))
    A_tt = A[qt, qt]
    FT = Spaces.undertype(axes(x[qt]))
    z_FT = zero(FT)
    one_FT = one(FT)
    eps_FT = eps(FT)

    @. ws.A_v = A_tt
    MatrixFields.unrolled_foreach(
        map(tuple, snames, ws.B_mats, ws.α_s),
    ) do (μ, B_μ, α_μ)
        @inline
        A_μμ = A[μ, μ]
        A_μt = A[μ, qt]
        A_tμ = A[qt, μ]
        @. B_μ = A_μμ + A_μt
        @. α_μ = clamp(
            max(z_FT, _band_diag(A_tt) + _band_diag(A_tμ) - _band_diag(B_μ)) /
            max(eps_FT, -_band_diag(B_μ)),
            z_FT,
            one_FT - eps_FT,
        )
        @. ws.A_v -= DiagonalMatrixRow((one_FT - α_μ) * _band_diag(A_μt))
        return nothing
    end

    # Pass 1: vapor-elimination solve
    @. ws.rhs_v = b[qt]
    if has_qt_ρ
        # Approximate x_ρ0 = A[ρ, ρ]⁻¹ b[ρ] contribution to b[qt]
        solve_single!(ws.dx_ρ, A[ρ_n, ρ_n], b[ρ_n], ws.A_ρ_cache)
        @. ws.rhs_v -= A[qt, ρ_n] * ws.dx_ρ
    end
    MatrixFields.unrolled_foreach(map(tuple, snames, ws.α_s)) do (μ, α_μ)
        @inline
        @. ws.rhs_v -= (one_FT - α_μ) * b[μ]
        return nothing
    end
    solve_single!(ws.x_v, ws.A_v, ws.rhs_v, ws.A_v_cache)
    @. ws.rhs_t = b[qt]
    isnothing(ρ_n) || (@. ws.rhs_ρ = b[ρ_n])
    MatrixFields.unrolled_foreach(
        map(tuple, snames, ws.B_mats, ws.B_caches, ws.rhs_μ),
    ) do (μ, B_μ, B_c, rhs_m)
        @inline
        @. rhs_m = b[μ] - A[μ, qt] * ws.x_v
        solve_single!(x[μ], B_μ, rhs_m, B_c)
        @. ws.rhs_t -= A[qt, μ] * x[μ]
        isnothing(ρ_n) || (@. ws.rhs_ρ -= A[ρ_n, μ] * x[μ])
        return nothing
    end
    if !isnothing(ρ_n)
        solve_single!(x[ρ_n], A[ρ_n, ρ_n], ws.rhs_ρ, ws.A_ρ_cache)
        has_qt_ρ && (@. ws.rhs_t -= A[qt, ρ_n] * x[ρ_n])
    end
    solve_single!(x[qt], A_tt, ws.rhs_t, ws.A_t_cache)

    # Defect-correction passes for pool depletion (δ_μ > 0), A_μ ≠ A_t, and
    # A[qt, ρ]
    for _ in 2:alg.n_iters
        @. ws.x_v = x[qt]
        MatrixFields.unrolled_foreach(snames) do μ
            @inline
            @. ws.x_v -= x[μ]
            return nothing
        end
        @. ws.r_t = b[qt] - A_tt * x[qt]
        has_qt_ρ && (@. ws.r_t -= A[qt, ρ_n] * x[ρ_n])
        MatrixFields.unrolled_foreach(
            map(tuple, snames, ws.B_mats, ws.r_μ),
        ) do (μ, B_μ, r_m)
            @inline
            @. r_m = b[μ] - B_μ * x[μ] - A[μ, qt] * ws.x_v
            @. ws.r_t -= A[qt, μ] * x[μ]
            return nothing
        end
        @. ws.rhs_v = ws.r_t
        MatrixFields.unrolled_foreach(
            map(tuple, ws.r_μ, ws.α_s),
        ) do (r_m, α_μ)
            @inline
            @. ws.rhs_v -= (one_FT - α_μ) * r_m
            return nothing
        end
        solve_single!(ws.x_v, ws.A_v, ws.rhs_v, ws.A_v_cache)
        @. ws.rhs_t = ws.r_t
        isnothing(ρ_n) || (@. ws.rhs_ρ = z_FT)
        MatrixFields.unrolled_foreach(
            map(
                tuple,
                snames,
                ws.B_mats,
                ws.B_caches,
                ws.r_μ,
                ws.rhs_μ,
                ws.dx_μ,
            ),
        ) do (μ, B_μ, B_c, r_m, rhs_m, dx_m)
            @inline
            @. rhs_m = r_m - A[μ, qt] * ws.x_v
            solve_single!(dx_m, B_μ, rhs_m, B_c)
            @. x[μ] += dx_m
            @. ws.rhs_t -= A[qt, μ] * dx_m
            isnothing(ρ_n) || (@. ws.rhs_ρ -= A[ρ_n, μ] * dx_m)
            return nothing
        end
        if !isnothing(ρ_n)
            solve_single!(ws.dx_ρ, A[ρ_n, ρ_n], ws.rhs_ρ, ws.A_ρ_cache)
            @. x[ρ_n] += ws.dx_ρ
            has_qt_ρ && (@. ws.rhs_t -= A[qt, ρ_n] * ws.dx_ρ)
        end
        solve_single!(ws.dx_t, A_tt, ws.rhs_t, ws.A_t_cache)
        @. x[qt] += ws.dx_t
    end
    return nothing
end

@static if isdefined(MatrixFields, :field_matrix_solver_cache)
    function MatrixFields.field_matrix_solver_cache(
        alg::_WaterCoupledSolve,
        A,
        b,
    )
        snames = alg.species_names
        qt = alg.qt_name
        ρ_n = alg.ρ_name
        B_mats = map(μ -> similar(A[μ, μ]), snames)
        B_caches = map(
            (B_μ, μ) -> MatrixFields.single_field_solver_cache(B_μ, b[μ]),
            B_mats,
            snames,
        )
        A_v = similar(A[qt, qt])
        A_v_cache = MatrixFields.single_field_solver_cache(A_v, b[qt])
        A_t_cache = MatrixFields.single_field_solver_cache(A[qt, qt], b[qt])
        A_ρ_cache =
            isnothing(ρ_n) ? nothing :
            MatrixFields.single_field_solver_cache(A[ρ_n, ρ_n], b[ρ_n])
        rhs_ρ = isnothing(ρ_n) ? nothing : similar(b[ρ_n])
        dx_ρ = isnothing(ρ_n) ? nothing : similar(b[ρ_n])
        α_s = map(μ -> similar(b[μ]), snames)
        rhs_μ = map(μ -> similar(b[μ]), snames)
        r_μ = map(μ -> similar(b[μ]), snames)
        dx_μ = map(μ -> similar(b[μ]), snames)
        return (;
            B_mats,
            B_caches,
            A_v,
            A_v_cache,
            A_t_cache,
            A_ρ_cache,
            rhs_ρ,
            dx_ρ,
            α_s,
            rhs_μ,
            r_μ,
            dx_μ,
            rhs_v = similar(b[qt]),
            x_v = similar(b[qt]),
            rhs_t = similar(b[qt]),
            r_t = similar(b[qt]),
            dx_t = similar(b[qt]),
        )
    end

    function MatrixFields.check_field_matrix_solver(
        alg::_WaterCoupledSolve,
        cache,
        A,
        b,
    )
        qt = alg.qt_name
        ρ_n = alg.ρ_name
        MatrixFields.check_single_field_solver(A[qt, qt], b[qt])
        MatrixFields.check_single_field_solver(cache.A_v, b[qt])
        isnothing(ρ_n) ||
            MatrixFields.check_single_field_solver(A[ρ_n, ρ_n], b[ρ_n])
        MatrixFields.unrolled_foreach(
            map(tuple, cache.B_mats, alg.species_names),
        ) do (B_μ, μ)
            @inline
            MatrixFields.check_single_field_solver(B_μ, b[μ])
            return nothing
        end
        return nothing
    end

    function MatrixFields.run_field_matrix_solver!(
        alg::_WaterCoupledSolve,
        cache,
        x,
        A,
        b,
    )
        _water_coupled_solve!(
            alg,
            x,
            A,
            b,
            cache,
            (dest, M, rhs, sc) ->
                MatrixFields.single_field_solve!(sc, dest, M, rhs),
        )
        return nothing
    end
else
    # ClimaCore >= 1.0.9 uses pooled temporaries outside fused column kernels.
    MatrixFields.is_debugging(::_WaterCoupledSolve) = true
    MatrixFields.band_solve_steps(::_WaterCoupledSolve, x, A, b) = ()

    function MatrixFields.check_field_matrix_solver(
        alg::_WaterCoupledSolve,
        A,
        b,
    )
        qt = alg.qt_name
        ρ_n = alg.ρ_name
        MatrixFields.check_single_field_solver(A[qt, qt], b[qt])
        isnothing(ρ_n) ||
            MatrixFields.check_single_field_solver(A[ρ_n, ρ_n], b[ρ_n])
        MatrixFields.unrolled_foreach(alg.species_names) do μ
            @inline
            MatrixFields.check_single_field_solver(A[μ, μ], b[μ])
            return nothing
        end
        return nothing
    end

    function MatrixFields.run_field_matrix_solver!(
        alg::_WaterCoupledSolve,
        x,
        A,
        b,
        _,
        pool,
    )
        snames = alg.species_names
        qt = alg.qt_name
        ρ_n = alg.ρ_name
        B_mats = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, A[μ, μ]),
            snames,
        )
        B_caches = MatrixFields.unrolled_map(_ -> nothing, snames)
        A_v = MatrixFields.pooled(similar, pool, A[qt, qt])
        rhs_ρ =
            isnothing(ρ_n) ? nothing :
            MatrixFields.pooled(similar, pool, x[ρ_n])
        dx_ρ =
            isnothing(ρ_n) ? nothing :
            MatrixFields.pooled(similar, pool, x[ρ_n])
        α_s = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, x[μ]),
            snames,
        )
        rhs_μ = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, x[μ]),
            snames,
        )
        r_μ = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, x[μ]),
            snames,
        )
        dx_μ = MatrixFields.unrolled_map(
            μ -> MatrixFields.pooled(similar, pool, x[μ]),
            snames,
        )
        ws = (;
            B_mats,
            B_caches,
            A_v,
            A_v_cache = nothing,
            A_t_cache = nothing,
            A_ρ_cache = nothing,
            rhs_ρ,
            dx_ρ,
            α_s,
            rhs_μ,
            r_μ,
            dx_μ,
            rhs_v = MatrixFields.pooled(similar, pool, x[qt]),
            x_v = MatrixFields.pooled(similar, pool, x[qt]),
            rhs_t = MatrixFields.pooled(similar, pool, x[qt]),
            r_t = MatrixFields.pooled(similar, pool, x[qt]),
            dx_t = MatrixFields.pooled(similar, pool, x[qt]),
        )
        _water_coupled_solve!(
            alg,
            x,
            A,
            b,
            ws,
            (dest, M, rhs, _) ->
                MatrixFields.single_field_solve!(dest, M, rhs, pool),
        )
        return x
    end
end

"""
    jacobian_solver_algorithm(Y, atmos, diffusion_flag, approximate_solve_iters)

Return the nested `MatrixFields` solver algorithm used to invert the sparse
Jacobian.

The velocities (`c.uₕ`, then the updraft `f.sgsʲs.:(1).u₃`) are solved with a
`BlockLowerTriangularSolve`, and the scalars are eliminated first through a
sequence of nested `BlockLowerTriangularSolve`s whose ordering is dictated by
the nonzero blocks: sedimenting SGS tracers, then the updraft `q_tot` and
`mse`, then the updraft `ρa`, then the grid-scale condensate masses, then `ρ`
and `sfc`, then `ρq_tot`, and finally the remaining scalars including `ρe_tot`.
With `NonEquilibriumMicrophysics1M`, the coupled `(q_μʲ, q_totʲ)` and
`(ρq_μ, ρ, ρq_tot)` water blocks are each solved by `_WaterCoupledSolve` so
vapor-saturation coupling between condensates and total water is eliminated
together while preserving sedimentation vapor invariance. The condensate-mass,
`ρq_tot`, and `ρe_tot` rows have no `(·, ρ)` blocks while the `ρ` row holds the
condensates' sedimentation derivatives, making this ordering block lower
triangular.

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
    sgs_ρa_if_available =
        is_in_Y(@name(c.sgsʲs.:(1).ρa)) ? (@name(c.sgsʲs.:(1).ρa),) : ()
    sgs_u³_if_available =
        is_in_Y(@name(f.sgsʲs.:(1).u₃)) ? (@name(f.sgsʲs.:(1).u₃),) : ()

    mass_names = unrolled_map(center_state_name, sedimenting_mass_names(Y))
    sgs_scalar_names =
        unrolled_map(sgs_state_name, advected_sgs_scalar_names(Y))
    sgs_sedimenting_names =
        unrolled_map(sgs_state_name, sedimenting_sgs_tracer_names(Y))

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
                    @name(c.ρ),
                    @name(c.ρq_tot);
                    alg₁ = _WaterCoupledSolve(
                        mass_names,
                        @name(c.ρq_tot),
                        @name(c.ρ),
                        2,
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
                # Solve order: sedimenting SGS tracers first (paired with q_tot
                # in `_WaterCoupledSolve` for 1M microphysics; their diagonals
                # hold the sedimentation operator and no ρa column); then mse,
                # which couples to the sedimenting tracers through enthalpy;
                # then ρa (no scalar columns but its own) before the grid-scale
                # scalars, whose ρa column blocks are nonzero from the SGS mass
                # flux.
                if atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
                   !isempty(sgs_sedimenting_names) &&
                   is_in_Y(@name(c.sgsʲs.:(1).q_tot))
                    MatrixFields.BlockLowerTriangularSolve(
                        sgs_sedimenting_names...,
                        @name(c.sgsʲs.:(1).q_tot);
                        alg₁ = _WaterCoupledSolve(
                            sgs_sedimenting_names,
                            @name(c.sgsʲs.:(1).q_tot),
                            nothing,
                            2,
                        ),
                        alg₂ = MatrixFields.BlockLowerTriangularSolve(
                            @name(c.sgsʲs.:(1).mse);
                            alg₂ = MatrixFields.BlockLowerTriangularSolve(
                                sgs_ρa_if_available...;
                                alg₂ = gs_scalar_subalg,
                            ),
                        ),
                    )
                else
                    MatrixFields.BlockLowerTriangularSolve(
                        sgs_sedimenting_names...;
                        alg₂ = MatrixFields.BlockLowerTriangularSolve(
                            @name(c.sgsʲs.:(1).q_tot),
                            @name(c.sgsʲs.:(1).mse);
                            alg₂ = MatrixFields.BlockLowerTriangularSolve(
                                sgs_ρa_if_available...;
                                alg₂ = gs_scalar_subalg,
                            ),
                        ),
                    )
                end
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
        # correct the residual mismatch from the `energy_humidity_upwinding`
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

    process_block_pairs = merge_jacobian_blocks((
        sgs_advection_jacobian_blocks(Y, atmos)...,
        sgs_u₃_and_ρa_jacobian_blocks(Y, atmos)...,
        advection_jacobian_blocks(Y, atmos, topography_flag)...,
        diffusion_jacobian_blocks(Y, atmos, diffusion_flag)...,
        sedimentation_jacobian_blocks(Y, atmos)...,
        sgs_massflux_jacobian_blocks(Y, atmos)...,
    ))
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

The `upwinding` argument comes from the `edmfx_mse_humidity_upwinding` and
`edmfx_tracer_upwinding` numerics options, which
`edmfx_sgs_vertical_advection_tendency!` uses for the reconstruction.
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
    dtγ = FT(dtγ)
    (zero_FT, one_FT) = (zero(FT), one(FT))
    turbconv_params = CAP.turbconv_params(params)
    α_b = CAP.pressure_normalmode_buoy_coeff1(turbconv_params)
    α_d = CAP.pressure_normalmode_drag_coeff(turbconv_params)
    a_min = CAP.min_area(turbconv_params)
    a_max = CAP.max_area(turbconv_params)
    c_R = CAP.pressure_drag_plume_radius_slope(turbconv_params)
    R_max = CAP.pressure_drag_plume_radius_max(turbconv_params)
    scale_height = CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params)
    nh_pressure = p.atmos.edmfx_model.nh_pressure
    ᶜz = Fields.coordinate_field(Y.c).z
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    ᶠlg = Fields.local_geometry_field(Y.f)
    ᶠdz = Fields.Δz_field(axes(Y.f))
    for j in 1:n_mass_flux_subdomains(turbconv_model)
        ᶠw_max = ᶠwʲ_maxs.:($j)
        ᶠu₃ʲ = Y.f.sgsʲs.:($j).u₃
        ᶜρʲ = ᶜρʲs.:($j)
        ᶜρaʲ = Y.c.sgsʲs.:($j).ρa
        ᶜentr_vel_scaleʲ = ᶜentr_vel_scaleʲs.:($j)
        ᶜentr_nonvel_rateʲ = ᶜentr_nonvel_rateʲs.:($j)
        ᶜturb_entrʲ = ᶜturb_entrʲs.:($j)
        # Same a⁰ clamp and drag rates as `sgs_u₃_implicit_tendency!`.
        ᶜa⁰ = @. lazy(
            clamp(a⁰(Y.c.sgsʲs, ᶜρʲs, turbconv_model), 1 - a_max, one_FT),
        )
        ᶜlinear_rate = @. lazy(
            u₃_linear_sink_rate(ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ, one_FT / ᶜa⁰),
        )
        ᶜquadratic_rate = @. lazy(
            u₃_quadratic_sink_rate(
                ᶜentr_vel_scaleʲ, draft_area(ᶜρaʲ, ᶜρʲ), ᶜa⁰, one_FT / ᶜa⁰,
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
            dtγ * max(ᶠb, zero_FT) / (
                1 +
                dtγ * (
                    ᶠinterp(ᶜlinear_rate) + 2 * ᶠinterp(ᶜquadratic_rate) * ᶠw
                )
            )
        # A face inherits the velocity that the face below carries into it in
        # one implicit upwind step, and nothing across an updraft top, where
        # the predicted velocity vanishes. Sweeping in place is safe, since each
        # level is read before it is written.
        ᶠinput = @. lazy(tuple(ᶠw_max, ᶠdz / dtγ))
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
    update_sgs_advection_jacobian!(matrix, Y, p, dtγ)

Update the Jacobian blocks for implicit vertical advection of the updraft
scalars with the updraft velocity, and for implicit sedimentation of the SGS
condensate tracers (including their couplings to the updraft `q_tot` and `mse`).

The advective-form derivative `∂ᵥ(u³ʲ) - ∂ᵥ(upwind(u³ʲ, ⋅))` uses the upwind
matrix from `sgs_upwinding_operators`, with `edmfx_mse_humidity_upwinding` for
`q_tot`, `mse`, and the sedimenting microphysics species, and
`edmfx_tracer_upwinding` for the passive SGS tracers, matching
`edmfx_sgs_vertical_advection_tendency!`. These diagonals are assigned
(including the `-I` residual term), so this update must run before the other
SGS updates, which accumulate into them.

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
    (; ᶜρʲs, ᶠu³ʲs, ᶠwʲ_maxs, ᶜTʲs, ᶜT⁰) = p.precomputed
    (; ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs) = p.precomputed
    (; ᶜΦ, ᶠ∂ξ³∂x³) = p.core
    FT = Spaces.undertype(axes(Y.c))
    turbconv_model = p.atmos.turbconv_model
    thermo_params = CAP.thermodynamics_params(p.params)
    (zero_FT, one_FT, ε_area) = (zero(FT), one(FT), eps(FT))

    # upwinding options for q_tot and mse
    (; ᶠupwind, ᶠset_upwind_bcs, ᶠupwind_matrix, ᶠset_upwind_matrix_bcs) =
        sgs_upwinding_operators(FT, p.atmos.numerics.edmfx_mse_humidity_upwinding)
    # upwinding options for other tracers
    tracer_upwinding_operators = sgs_upwinding_operators(
        FT,
        p.atmos.numerics.edmfx_tracer_upwinding,
    )
    ᶠtracer_upwind = tracer_upwinding_operators.ᶠupwind
    ᶠset_tracer_upwind_bcs = tracer_upwinding_operators.ᶠset_upwind_bcs
    ᶠtracer_upwind_matrix = tracer_upwinding_operators.ᶠupwind_matrix
    ᶠset_tracer_upwind_matrix_bcs =
        tracer_upwinding_operators.ᶠset_upwind_matrix_bcs

    sgs_diag(χ_name) = matrix[sgs_state_name(χ_name), sgs_state_name(χ_name)]
    ∂ᶜmseʲ_∂ᶜχʲ(χ_name) =
        matrix[@name(c.sgsʲs.:(1).mse), sgs_state_name(χ_name)]
    sediments =
        p.atmos.microphysics_model isa
        Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
    sed_names = sediments ? sedimenting_sgs_tracer_names(Y) : ()
    mass_names = sediments ? sedimenting_sgs_mass_names(Y) : ()
    mse_cols = unrolled_map(∂ᶜmseʲ_∂ᶜχʲ, mass_names)

    # The running column max of the terminal velocity of cloud ice, rain mass,
    # snow mass, and rain number, the face flux velocity of their sedimentation
    # operators, so that the super-diagonal does not collapse where the species
    # is empty; cloud liquid and cloud-liquid number, which stay in the
    # Stokes/fixed regime (`CFL_sed ≪ 1`), and the lateral diagonals use the
    # pointwise velocity. The scratch fields are free after
    # `update_diffusion_jacobian!`.
    # (diagonal, ᶜχʲ, ᶜρχ, ᶜwʲ, face flux velocity, ᶜw_gs, mass blocks) of each
    # sedimenting species, where the mass blocks of a condensate are its (q_tot,
    # χ) and (mse, χ) blocks
    species = unrolled_map(sed_names) do χ_name
        ᶜwʲ = MatrixFields.get_field(
            p.precomputed,
            sgs_sedimentation_velocity_name(χ_name),
        )
        ᶜwʲ_max =
            χ_name == @name(q_icl) ? p.scratch.ᶜtemp_scalar_6 :
            χ_name == @name(q_rai) ? p.scratch.ᶜtemp_scalar_3 :
            χ_name == @name(q_sno) ? p.scratch.ᶜtemp_scalar_4 :
            χ_name == @name(n_rai) ? p.scratch.ᶜtemp_scalar_5 : nothing
        isnothing(ᶜwʲ_max) || fill_column_max!(ᶜwʲ_max, ᶜwʲ)
        ρχ_name = get_ρχ_name(χ_name)
        (
            sgs_diag(χ_name),
            MatrixFields.get_field(Y.c.sgsʲs.:(1), χ_name),
            MatrixFields.get_field(Y.c, ρχ_name),
            ᶜwʲ,
            something(ᶜwʲ_max, ᶜwʲ),
            MatrixFields.get_field(p.precomputed, sedimentation_velocity_name(ρχ_name)),
            isnothing(condensate_phase(χ_name)) ? () :
            (
                matrix[@name(c.sgsʲs.:(1).q_tot), sgs_state_name(χ_name)],
                ∂ᶜmseʲ_∂ᶜχʲ(χ_name),
            ),
        )
    end
    thermo_inputs =
        isempty(mass_names) ? () :
        (
            ᶜTʲs.:(1), ᶜT⁰, ᶜΦ, ᶜq_tot_nonnegʲs.:(1), ᶜq_liqʲs.:(1),
            ᶜq_iceʲs.:(1),
        )

    # One column loop: the advection of every updraft scalar, then the
    # sedimentation of each microphysics tracer (in the order of
    # `sedimenting_sgs_tracer_names`), with the updraft area, its gradient, and
    # the regularized inverse density shared by the species, and then the
    # dependence of the sedimentation fluxes on the condensates through the
    # enthalpy. The advection part assigns the diagonals, which the
    # sedimentation part accumulates into, and zeroes the (mse, q_μ) blocks;
    # with sedimenting condensate, the mse diagonal starts from zero, so that it
    # holds the sedimentation part when the advection part is added at the end.
    DataLayouts.foreach_column(
        sgs_diag(@name(mse)),
        sgs_diag(@name(q_tot)),
        Y.c,
        ᶜρʲs.:(1),
        ᶠu³ʲs.:(1),
        ᶠwʲ_maxs.:(1),
        ᶠ∂ξ³∂x³,
        unrolled_map(sgs_diag, sed_names),
        unrolled_map(sgs_diag, passive_sgs_tracer_names(Y)),
        mse_cols,
        species,
        thermo_inputs,
    ) do ∂ᶜmseʲ_diag, ∂ᶜq_totʲ_diag, Yc, ᶜρʲ, ᶠu³ʲ, ᶠwʲ_max, ᶠ∂ξ³∂x³,
    water_diags, passive_diags, mse_col_blocks, species, thermo_inputs
        # Advect with the Jacobian updraft velocity (`jacobian_updraft_u³`),
        # an upper bound on the residual's, so each
        # Newton step stays monotone when the updraft accelerates within the
        # solve, plus the horizontal wind's component across sloping levels,
        # which the residual upwinds separately (`updraft_vertical_advection`).
        ᶠlgʲ = Fields.local_geometry_field(axes(ᶠwʲ_max))
        ᶠu³ʲ_jac = @. lazy(jacobian_updraft_u³(ᶠwʲ_max, ᶠlgʲ))
        ᶠuₕ³ = compute_ᶠuₕ³(Yc.uₕ, Yc.ρ)
        ᶜadv_q_tot = @. dtγ * (
            DiagonalMatrixRow(ᶜadvdivᵥ(ᶠu³ʲ_jac) + ᶜadvdivᵥ(ᶠuₕ³)) -
            ᶜadvdivᵥ_matrix() * (
                ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠu³ʲ_jac)) +
                ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠuₕ³))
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
        ᶜadv_tr = @. dtγ * (
            DiagonalMatrixRow(ᶜadvdivᵥ(ᶠu³ʲ_jac) + ᶜadvdivᵥ(ᶠuₕ³)) -
            ᶜadvdivᵥ_matrix() * (
                ᶠset_tracer_upwind_matrix_bcs(ᶠtracer_upwind_matrix(ᶠu³ʲ_jac)) +
                ᶠset_tracer_upwind_matrix_bcs(ᶠtracer_upwind_matrix(ᶠuₕ³))
            )
        ) - (I,)
        MatrixFields.unrolled_foreach(passive_diags) do ∂ᶜχʲ_diag
            @inline
            @. ∂ᶜχʲ_diag = ᶜadv_tr
        end
        MatrixFields.unrolled_foreach(mse_col_blocks) do ∂ᶜmseʲ_∂ᶜqʲ
            @inline
            @. ∂ᶜmseʲ_∂ᶜqʲ = zero(∂ᶜmseʲ_∂ᶜqʲ)
        end
        isempty(species) && return nothing

        ᶜJ = Fields.local_geometry_field(axes(ᶜρʲ)).J
        ᶠJ = Fields.local_geometry_field(axes(ᶠu³ʲ)).J
        ᶜsgsʲ = Yc.sgsʲs.:(1)
        ᶜa = @. draft_area(max(zero_FT, ᶜsgsʲ.ρa), ᶜρʲ)
        ᶜ∂a∂z = @. ᶜprecipdivᵥ(CT3(ᶠ∂ξ³∂x³ * (ᶠinterp(ᶜJ) / ᶠJ * ᶠtop_bias(ᶜa))))
        ᶜinv_ρ̂ = @. specific(one_FT, ᶜsgsʲ.ρa, zero_FT, ᶜρʲ, turbconv_model)
        (ᶜTʲ, ᶜT⁰_col, ᶜΦ_col, ᶜq_tot_nonnegʲ, ᶜq_liqʲ, ᶜq_iceʲ) =
            isempty(thermo_inputs) ? ntuple(Returns(nothing), 6) : thermo_inputs
        ᶜinv_cp_mʲ =
            isempty(thermo_inputs) ? nothing :
            (@. 1 / TD.cp_m(thermo_params, ᶜq_tot_nonnegʲ, ᶜq_liqʲ, ᶜq_iceʲ))

        MatrixFields.unrolled_foreach(
            map(tuple, sed_names, species),
        ) do (χ_name, (∂ᶜχʲ_diag, ᶜχʲ, ᶜρχ_gs, ᶜwʲ, ᶜwʲ_jac, ᶜw_gs, mass_blocks))
            @inline
            # The sedimentation operator `M_μ` of `updraft_sedimentation_rate!`,
            # with its lateral diagonal, which vanishes where the residual environment flux is
            # clamped at zero.
            ᶜlateral_coeff = @. dtγ * ifelse(
                (ᶜ∂a∂z < 0) &
                (ᶜsgsʲ.ρa > 0) &
                (ᶜχʲ > 0) &
                (ᶜw_gs * max(zero_FT, ᶜρχ_gs) - ᶜsgsʲ.ρa * ᶜwʲ * ᶜχʲ > 0),
                ᶜ∂a∂z * ᶜa * ᶜρʲ * ᶜwʲ / max(1 - ᶜa, ε_area),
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

            # The within-updraft flux carries h_μ(Tʲ) + Φ from the donor cell
            # and the lateral influx carries h_μ(T⁰) + Φ; the dilution by the
            # sedimented mass enters with -mseʲ.
            phase = condensate_phase(χ_name)
            h_cond_func = enthalpy_function(phase)
            ᶜh_condʲ = @. h_cond_func(thermo_params, ᶜTʲ) + ᶜΦ_col
            ᶜh_cond⁰ = @. h_cond_func(thermo_params, ᶜT⁰_col) + ᶜΦ_col
            @. ∂ᶜmseʲ_∂ᶜχʲ_col +=
                DiagonalMatrixRow(ᶜinv_ρ̂) * (
                    ᶜM * DiagonalMatrixRow(ᶜh_condʲ) +
                    DiagonalMatrixRow(ᶜlateral_coeff * (ᶜh_cond⁰ - ᶜh_condʲ)) -
                    DiagonalMatrixRow(ᶜsgsʲ.mse) * ᶜM
                )
            # Through h_μ(Tʲ), the within-updraft flux (the operator without the
            # lateral diagonal) also depends on mse, with ∂Tʲ/∂mse = 1/cp_m, and
            # on each condensate q_ν at fixed mse and q_tot, with
            # ∂Tʲ/∂q_ν = L_ν(Tʲ)/cp_m (`(mse, q_tot)` is not allocated in
            # `sgs_advection_jacobian_blocks`, so ∂Tʲ/∂q_tot is omitted). The
            # latter is the former times L_ν(Tʲ), summed over the species below.
            c_μ = condensate_heat_capacity(phase, thermo_params)
            @. ∂ᶜmseʲ_diag +=
                DiagonalMatrixRow(ᶜinv_ρ̂) *
                (ᶜM - DiagonalMatrixRow(ᶜlateral_coeff)) *
                DiagonalMatrixRow(max(zero_FT, ᶜχʲ) * c_μ * ᶜinv_cp_mʲ)
        end
        isempty(mse_col_blocks) && return nothing

        # The dependence of the sedimentation fluxes of all species on each
        # condensate q_ν through h_μ(Tʲ) is their dependence on mse, accumulated
        # above into the mse diagonal, times L_ν(Tʲ); then the advection part is
        # added to the mse diagonal.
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

    # ∂(χʲ)/∂(u₃ʲ): derivative of the updraft scalar advection residual with
    # respect to the updraft vertical velocity. The residual upwinds the draft's
    # own velocity apart from the horizontal wind (`updraft_vertical_advection`),
    # and the Patankar barrier in the u₃ diagonal keeps u₃ʲ ≥ 0, so the upwind
    # face value of that part is always bottom-biased:
    #   dtγ * [DiagRow(χ) * divᵥ_m - divᵥ_m * DiagRow(ᶠbottom_bias(χ))] * DiagRow(g³³)
    MatrixFields.has_field(Y, @name(f.sgsʲs.:(1).u₃)) || return nothing
    ᶠgⁱʲ = Fields.local_geometry_field(Y.f).gⁱʲ
    sgs_u₃ʲ_col(χ_name) = matrix[sgs_state_name(χ_name), @name(f.sgsʲs.:(1).u₃)]
    # All upwinded draft scalars share the same block form.
    u₃ʲ_names = advected_sgs_scalar_names(Y)
    DataLayouts.foreach_column(
        Y.c,
        ᶠgⁱʲ,
        unrolled_map(sgs_u₃ʲ_col, u₃ʲ_names),
    ) do Yc, ᶠgⁱʲ, u₃ʲ_cols
        ᶜsgsʲ = Yc.sgsʲs.:(1)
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
                ) * DiagonalMatrixRow(g³³(ᶠgⁱʲ))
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
scalar `χʲ` toward the environment value at the rate `ε + ε_turb`, so the
diagonal receives `-dtγ (ε + ε_turb) (1 + w ρaʲ/ρa⁰)`: the direct dependence
plus the feedback through the relaxation target, `∂χ⁰/∂χʲ = -w ρaʲ/ρa⁰`. The
entrainment rates themselves are treated explicitly (frozen).

No-op unless `p.atmos.turbconv_model` is a `PrognosticEDMFX`. Accumulates into
the diagonals set by `update_sgs_advection_jacobian!`, the diffusion before the
entrainment, mutates `matrix`, and returns `nothing`.
"""
function update_sgs_diffusion_and_entr_detr_jacobian!(matrix, Y, p, dtγ, diffusion_flag)
    p.atmos.turbconv_model isa PrognosticEDMFX || return nothing
    ϵ_FT = eps(Spaces.undertype(axes(Y.c)))
    updraft_kh_factor =
        CAP.edmfx_updraft_kh_diffusion_factor(CAP.turbconv_params(p.params))
    diffusion_args =
        use_derivative(diffusion_flag) && p.atmos.edmfx_model.sgs_diffusive_flux &&
        p.atmos.edmfx_model.vertical_diffusion ?
        (
            p.precomputed.ᶠK_h,
            unrolled_map(
                χ_name -> matrix[sgs_state_name(χ_name), sgs_state_name(χ_name)],
                (
                    @name(mse),
                    unrolled_filter(
                        χ_name -> MatrixFields.has_field(Y.c.sgsʲs.:(1), χ_name),
                        (@name(q_tot), unrolled_map(first, suspended_cloud_species)...),
                    )...,
                    passive_sgs_tracer_names(Y)...,
                ),
            ),
        ) : ()
    (;
        ᶜturb_entrʲs,
        ᶜentr_vel_scaleʲs,
        ᶜentr_nonvel_rateʲs,
        ᶜuʲs,
    ) = p.precomputed
    ᶜlg = Fields.local_geometry_field(Y.c)
    turbconv_model = p.atmos.turbconv_model

    # Entrainment relaxation of updraft scalars: the implicit tendency
    # (edmfx_entr_detr_tendency!) applies (ε + ε_turb) * (χ⁰ - χʲ) to each
    # updraft scalar χʲ. The diagonal includes both the direct dependence,
    # ∂/∂χʲ = -(ε + ε_turb), and the feedback through the relaxation target,
    # ∂χ⁰/∂χʲ = -w ρaʲ/ρa⁰ (the exact derivative of the regularized `specific`
    # that diagnoses χ⁰ from the domain decomposition), which scales the
    # diagonal by (1 + w ρaʲ/ρa⁰). Only the entrainment rates themselves are
    # treated explicitly.
    # All advected updraft scalars are entrained the same way: q_tot, mse,
    # sedimenting tracers (masses and number concentrations), and passive
    # tracers (e.g. chemistry tracers).
    scalar_names = advected_sgs_scalar_names(Y)
    state_names = unrolled_map(sgs_state_name, scalar_names)
    ∂ᶜχʲ_diags = unrolled_map(s -> matrix[s, s], state_names)
    DataLayouts.foreach_column(
        Y.c,
        ᶜlg,
        ᶜturb_entrʲs.:(1),
        ᶜentr_vel_scaleʲs.:(1),
        ᶜentr_nonvel_rateʲs.:(1),
        ᶜuʲs.:(1),
        ∂ᶜχʲ_diags,
        diffusion_args,
    ) do Yc,
    ᶜlg_col,
    ᶜturb_entrʲ,
    ᶜentr_vel_scaleʲ,
    ᶜentr_nonvel_rateʲ,
    ᶜuʲ,
    ∂ᶜχʲ_diags,
    diffusion_args
        if !isempty(diffusion_args)
            (ᶠK_h, ∂ᶜχʲ_diff_diags) = diffusion_args
            ᶜρaʲ = Yc.sgsʲs.:(1).ρa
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
                        Yc.sgsʲs.:(1).ρa,
                        ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model),
                        Yc.ρ,
                        turbconv_model,
                    )
                )
            ),
        )
        MatrixFields.unrolled_foreach(∂ᶜχʲ_diags) do ∂ᶜχʲ_diag
            @inline
            @. ∂ᶜχʲ_diag -= ᶜrelax_row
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
    ρʲ_int_val = Fields.field_values(Fields.level(ᶜρʲs.:(1), 1))
    ρaʲ_int_val = Fields.field_values(Fields.level(Y.c.sgsʲs.:(1).ρa, 1))
    mass_flux_source_val = Fields.field_values(
        Fields.level(p.precomputed.sfc_mass_flux_sourceʲs.:(1), 1),
    )

    ∂ᶜmseʲ_lvl1 = Fields.field_values(
        Fields.level(
            matrix[@name(c.sgsʲs.:(1).mse), @name(c.sgsʲs.:(1).mse)],
            1,
        ),
    )
    ∂ᶜq_totʲ_lvl1 = Fields.field_values(
        Fields.level(
            matrix[@name(c.sgsʲs.:(1).q_tot), @name(c.sgsʲs.:(1).q_tot)],
            1,
        ),
    )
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
    if MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).ρa))
        ∂ᶜρaʲ_lvl1 = Fields.field_values(
            Fields.level(
                matrix[@name(c.sgsʲs.:(1).ρa), @name(c.sgsʲs.:(1).ρa)],
                1,
            ),
        )
        @. ∂ᶜρaʲ_lvl1 -=
            dtγ * DiagonalMatrixRow(
                sfc_mass_source_barrier_rate(
                    mass_flux_source_val, ρaʲ_int_val, ρʲ_int_val, a_min, a_max,
                ),
            )
    end
    return nothing
end

"""
    update_implicit_microphysics_jacobian!(matrix, Y, p, dtγ)

Add Jacobian contributions for implicit 1M condensation, sublimation, rain
evaporation, and snow sublimation/deposition.

For cloud liquid/ice, adds `−dtγ / τ` to the `(ρq_lcl, ρq_lcl)` and
`(ρq_icl, ρq_icl)` diagonals (and the matching `sgsʲs.:(j).q_lcl` / `q_icl`
diagonals), using `τ` from CM's `τ_vap_to_q_lcl` / `τ_vap_to_q_icl` (unblocking
cell-mean `INP_limiter` / deposition timescales to `CMNe.τ_relax` when SGS
quadrature produces a nonzero ice tendency `tend_icl ≠ 0`).

For rain evaporation and snow sublimation/deposition, adds `dtγ · r` to the
`(ρq_rai, ρq_rai)` and `(ρq_sno, ρq_sno)` diagonals (and the matching updraft
diagonals) using the piecewise analytical linearization of
`rate = C(q, T, ρ) · S_rel` with `S_rel = (q_vap − q_sat) / q_sat` and the
isobaric psychrometric approximation `∂(q_vap − q_sat) / ∂q ≈ −Γ`
(`Γ = 1 + (L / cp_d) ∂q_sat / ∂T` from `CMNe.gamma_helper`, which bounds the
single-step phase change to `(q_sat − q_vap) / Γ`, within `Γ_ρ / Γ − 1 ≈ 15–20%`
of the fixed-`(ρ, ρe_tot, ρq_tot)` saturation point):

  - Rain (evaporation only, `tend < 0`; zero otherwise):
    `r = tend / max(q_rai, ϵ_numerics(FT)) − Γ_liq · C_rai / max(q_sat_liq, √floatmin(FT))`,
    combining pool depletion with vapor saturation and latent-cooling feedback
    (`_implicit_mp_evap_cond_rai`).

  - Snow (`_implicit_mp_subl_dep_sno`): when `tend < 0` (sublimation),
    `r = tend / max(q_sno, ϵ_numerics(FT)) − Γ_ice · C_sno / max(q_sat_ice, √floatmin(FT))`;
    when `tend > 0` (deposition), `r = −Γ_ice · C_sno / max(q_sat_ice, √floatmin(FT))`;
    zero when `tend == 0`. Denominators floor at `ϵ_numerics(FT)` (`q`) and
    `√floatmin(FT)` (`q_sat`) so cold `Float32` states (`q_sat_ice < eps(Float32)`
    below ~183 K) and trace condensates retain full damping without `Float32`
    overflow.

Under `PrognosticEDMFX`, the grid-mean tendency `ρa⁰ S⁰(q⁰) + Σⱼ ρaʲ Sʲ(qʲ)`
with `q⁰ = (ρq − Σⱼ ρaʲ qʲ) / ρa⁰` also couples each grid-mean condensate row
to the updraft column via `∂Yₜ_ρq / ∂qʲ = ρaʲ (rʲ − r⁰)`, accumulated into
`(c.ρq_x, c.sgsʲs.:(1).q_x)` so a stiff updraft rate `rʲ` with inactive
environment `r⁰ = 0` maps `Δρq_x = ρa¹ Δq_x¹` without perturbing `q_x⁰`.

Preconditioner caveats, intentional:

 1. Cell-mean state inputs are used for `τ`, `C`, and `Γ` without integrating
    their derivatives over the SGS quadrature nodes; the residual uses the full
    SGS-integrated rate from `update_implicit_1m_tendency!` (under
    `max_newton_iters_ode == 1`, evaluating `-Γ · C / q_sat` at the cell mean
    when only a fraction `f` of quadrature nodes evaporates or sublimates scales
    the stiff single-step increment by `~f`).

 2. Vapor-coupling cross-terms with `ρq_tot` / `q_totʲ` and across condensate
    species (plus lower-triangular `(ρq_μ, q_totʲ)` and `(ρq_μ, q_νʲ)` blocks
    under `PrognosticEDMFX`) are included; grid-mean `ρq_lcl`, `ρq_icl`, and
    `ρq_rai` vapor coupling is gated on `not_quadrature(p.atmos.sgs_quadrature)`
    while `ρq_sno` stays active. Cross-terms with `ρe_tot` and `mseʲ` are
    omitted (1M phase changes leave `ρ`, `ρq_tot`, and `ρe_tot` unchanged,
    while `Γ` uses the isobaric psychrometric approximation along the
    phase-change direction).
"""
function update_implicit_microphysics_jacobian!(matrix, Y, p, dtγ)
    MatrixFields.has_field(Y, @name(c.ρq_lcl)) || return nothing
    microphysics_model = p.atmos.microphysics_model
    microphysics_model isa NonEquilibriumMicrophysics1M || return nothing
    mp_i = CAP.microphysics_1m_implicit_params(p.params)
    procs = mp_i.processes
    has_cond = !isnothing(procs.cloud_liquid_formation)
    has_subl = !isnothing(procs.cloud_ice_formation)
    has_evap =
        !isnothing(procs.rain_condensation_evaporation) &&
        MatrixFields.has_field(Y, @name(c.ρq_rai))
    has_subl_sno =
        !isnothing(procs.snow_deposition_sublimation) &&
        MatrixFields.has_field(Y, @name(c.ρq_sno))
    FT = Spaces.undertype(axes(Y.c))
    z_FT = zero(FT)
    is_edmf = p.atmos.turbconv_model isa PrognosticEDMFX
    has_sgs_mf = is_edmf && p.atmos.edmfx_model.sgs_mass_flux
    if is_edmf && !has_sgs_mf
        MatrixFields.unrolled_foreach((
            (has_cond, @name(c.ρq_lcl), @name(c.sgsʲs.:(1).q_lcl)),
            (has_subl, @name(c.ρq_icl), @name(c.sgsʲs.:(1).q_icl)),
            (has_evap, @name(c.ρq_rai), @name(c.sgsʲs.:(1).q_rai)),
            (has_subl_sno, @name(c.ρq_sno), @name(c.sgsʲs.:(1).q_sno)),
        )) do (active, gs_n, sgs_n)
            if !active &&
               MatrixFields.has_field(Y, gs_n) &&
               MatrixFields.has_field(Y, sgs_n)
                off_b = matrix[gs_n, sgs_n]
                @. off_b = TridiagonalMatrixRow(z_FT, z_FT, z_FT)
            end
            return nothing
        end
    end
    gs_mass_names = unrolled_map(center_state_name, sedimenting_mass_names(Y))
    has_gs_qt = MatrixFields.has_field(Y, @name(c.ρq_tot))
    use_gs_cloud_vapor_coupling = not_quadrature(p.atmos.sgs_quadrature)
    if has_gs_qt && !isempty(gs_mass_names)
        gs_qt_name = @name(c.ρq_tot)
        MatrixFields.unrolled_foreach((
            (has_cond && use_gs_cloud_vapor_coupling, @name(c.ρq_lcl)),
            (has_subl && use_gs_cloud_vapor_coupling, @name(c.ρq_icl)),
            (has_evap && use_gs_cloud_vapor_coupling, @name(c.ρq_rai)),
            (has_subl_sno, @name(c.ρq_sno)),
        )) do (active, gs_n)
            if !active && MatrixFields.has_field(Y, gs_n)
                @. matrix[gs_n, gs_qt_name] = DiagonalMatrixRow(z_FT)
                MatrixFields.unrolled_foreach(gs_mass_names) do col_n
                    col_n === gs_n && return nothing
                    @. matrix[gs_n, col_n] = DiagonalMatrixRow(z_FT)
                    return nothing
                end
            end
            return nothing
        end
    end
    sgs_mass_names =
        is_edmf ? unrolled_map(sgs_state_name, sedimenting_sgs_mass_names(Y)) :
        ()
    has_sgs_qt = is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_tot))
    if has_sgs_qt && !isempty(sgs_mass_names)
        qt_name = @name(c.sgsʲs.:(1).q_tot)
        MatrixFields.unrolled_foreach((
            (has_cond, @name(c.ρq_lcl), @name(c.sgsʲs.:(1).q_lcl)),
            (has_subl, @name(c.ρq_icl), @name(c.sgsʲs.:(1).q_icl)),
            (has_evap, @name(c.ρq_rai), @name(c.sgsʲs.:(1).q_rai)),
            (has_subl_sno, @name(c.ρq_sno), @name(c.sgsʲs.:(1).q_sno)),
        )) do (active, gs_n, sgs_n)
            if !active && MatrixFields.has_field(Y, sgs_n)
                @. matrix[sgs_n, qt_name] = DiagonalMatrixRow(z_FT)
                MatrixFields.unrolled_foreach(sgs_mass_names) do col_n
                    col_n === sgs_n && return nothing
                    @. matrix[sgs_n, col_n] = DiagonalMatrixRow(z_FT)
                    return nothing
                end
                if MatrixFields.has_field(Y, gs_n)
                    @. matrix[gs_n, qt_name] = DiagonalMatrixRow(z_FT)
                    MatrixFields.unrolled_foreach(sgs_mass_names) do col_n
                        col_n === sgs_n && return nothing
                        @. matrix[gs_n, col_n] = DiagonalMatrixRow(z_FT)
                        return nothing
                    end
                end
            end
            return nothing
        end
    end
    (has_cond || has_subl || has_evap || has_subl_sno) || return nothing
    thp = CAP.thermodynamics_params(p.params)
    # TODO: Fuse the per-species scratch evaluations with the matrix block
    # updates and fold `mp_i` / `thp` via `_fold` to reduce kernel launches and
    # GPU parameter footprint.
    ᶜr⁰ = p.scratch.ᶜtemp_scalar
    ᶜrʲ = p.scratch.ᶜtemp_scalar_2
    ᶜcʲ = p.scratch.ᶜtemp_scalar_3
    ᶜc⁰ = p.scratch.ᶜtemp_scalar_4

    # State inputs for the grid-mean Jacobian blocks. Under PrognosticEDMFX the
    # grid-mean implicit tendency cache is never populated; use environment state
    # and the environment tendency instead.
    if is_edmf
        (; ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
        ᶜT = ᶜT⁰
        eps_FT = eps(FT)
        ᶜρ = @. lazy(
            max(
                eps_FT,
                TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
            ),
        )
        ᶜq_tot_nonneg = ᶜq_tot_nonneg⁰
        ᶜq_lcl = ᶜspecific_env_value(@name(q_lcl), Y, p)
        ᶜq_icl = ᶜspecific_env_value(@name(q_icl), Y, p)
        ᶜq_rai = ᶜspecific_env_value(@name(q_rai), Y, p)
        ᶜq_sno = ᶜspecific_env_value(@name(q_sno), Y, p)
        ᶜmp_tend = p.precomputed.ᶜmp_tendency_implicit⁰
    else
        (; ᶜT, ᶜq_tot_nonneg) = p.precomputed
        ᶜρ = Y.c.ρ
        ᶜq_lcl = @. lazy(specific(Y.c.ρq_lcl, Y.c.ρ))
        ᶜq_icl = @. lazy(specific(Y.c.ρq_icl, Y.c.ρ))
        ᶜq_rai = @. lazy(specific(Y.c.ρq_rai, Y.c.ρ))
        ᶜq_sno = @. lazy(specific(Y.c.ρq_sno, Y.c.ρ))
        ᶜmp_tend = p.precomputed.ᶜmp_tendency_implicit
    end

    if has_cond
        @. ᶜr⁰ =
            -inv(
                _implicit_mp_τ_lcl(
                    mp_i, thp, ᶜρ, ᶜT, ᶜq_tot_nonneg,
                    ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
                ),
            )
        ∂ᶜρq_lcl_err_∂ᶜρq_lcl = matrix[@name(c.ρq_lcl), @name(c.ρq_lcl)]
        @. ∂ᶜρq_lcl_err_∂ᶜρq_lcl += DiagonalMatrixRow(dtγ * ᶜr⁰)
        if use_gs_cloud_vapor_coupling
            @. ᶜc⁰ =
                -_implicit_mp_lcl_vapor_coupling(
                    mp_i, thp, ᶜρ, ᶜT, ᶜq_tot_nonneg,
                    ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno,
                )
            has_gs_qt && _set_vapor_coupling_blocks!(
                matrix, @name(c.ρq_lcl), @name(c.ρq_tot), gs_mass_names, ᶜc⁰, dtγ,
            )
        else
            @. ᶜc⁰ = z_FT
        end
        if is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_lcl))
            (; ᶜTʲs, ᶜρʲs, ᶜq_tot_nonnegʲs) = p.precomputed
            χ = @name(c.sgsʲs.:(1).q_lcl)
            sgsʲ = Y.c.sgsʲs.:(1)
            ᶜρʲ = ᶜρʲs.:(1)
            ᶜTʲ = ᶜTʲs.:(1)
            ᶜq_tot_nonnegʲ = ᶜq_tot_nonnegʲs.:(1)
            @. ᶜrʲ =
                -inv(
                    _implicit_mp_τ_lcl(
                        mp_i, thp, ᶜρʲ, ᶜTʲ, ᶜq_tot_nonnegʲ,
                        sgsʲ.q_lcl, sgsʲ.q_icl, sgsʲ.q_rai, sgsʲ.q_sno,
                    ),
                )
            ∂ᶜq_lclʲ_err_∂ᶜq_lclʲ = matrix[χ, χ]
            @. ∂ᶜq_lclʲ_err_∂ᶜq_lclʲ += DiagonalMatrixRow(dtγ * ᶜrʲ)
            _add_edmf_mp_offdiag!(
                matrix[@name(c.ρq_lcl), χ], sgsʲ.ρa, ᶜr⁰, ᶜrʲ,
                dtγ, FT, has_sgs_mf,
            )
            if has_sgs_qt
                @. ᶜcʲ =
                    -_implicit_mp_lcl_vapor_coupling(
                        mp_i, thp, ᶜρʲ, ᶜTʲ, ᶜq_tot_nonnegʲ,
                        sgsʲ.q_lcl, sgsʲ.q_icl, sgsʲ.q_rai, sgsʲ.q_sno,
                    )
                _set_edmf_vapor_coupling_blocks!(
                    matrix, χ, sgs_mass_names, ᶜcʲ, dtγ,
                )
                _set_edmf_gs_vapor_coupling_blocks!(
                    matrix, @name(c.ρq_lcl), χ, sgs_mass_names,
                    sgsʲ.ρa, ᶜcʲ, ᶜc⁰, dtγ,
                )
            end
        end
    end
    if has_subl
        @. ᶜr⁰ =
            -inv(
                _implicit_mp_τ_icl(
                    mp_i, thp, ᶜρ, ᶜT, ᶜq_tot_nonneg,
                    ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno, ᶜmp_tend.dq_icl_dt,
                ),
            )
        ∂ᶜρq_icl_err_∂ᶜρq_icl = matrix[@name(c.ρq_icl), @name(c.ρq_icl)]
        @. ∂ᶜρq_icl_err_∂ᶜρq_icl += DiagonalMatrixRow(dtγ * ᶜr⁰)
        if use_gs_cloud_vapor_coupling
            @. ᶜc⁰ =
                -_implicit_mp_icl_vapor_coupling(
                    mp_i, thp, ᶜρ, ᶜT, ᶜq_tot_nonneg,
                    ᶜq_lcl, ᶜq_icl, ᶜq_rai, ᶜq_sno, ᶜmp_tend.dq_icl_dt,
                )
            has_gs_qt && _set_vapor_coupling_blocks!(
                matrix, @name(c.ρq_icl), @name(c.ρq_tot), gs_mass_names, ᶜc⁰, dtγ,
            )
        else
            @. ᶜc⁰ = z_FT
        end
        if is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_icl))
            (; ᶜTʲs, ᶜρʲs, ᶜq_tot_nonnegʲs, ᶜmp_tendency_implicitʲs) =
                p.precomputed
            χ = @name(c.sgsʲs.:(1).q_icl)
            sgsʲ = Y.c.sgsʲs.:(1)
            ᶜρʲ = ᶜρʲs.:(1)
            ᶜTʲ = ᶜTʲs.:(1)
            ᶜq_tot_nonnegʲ = ᶜq_tot_nonnegʲs.:(1)
            ᶜtendʲ = ᶜmp_tendency_implicitʲs.:(1)
            @. ᶜrʲ =
                -inv(
                    _implicit_mp_τ_icl(
                        mp_i, thp, ᶜρʲ, ᶜTʲ, ᶜq_tot_nonnegʲ,
                        sgsʲ.q_lcl, sgsʲ.q_icl, sgsʲ.q_rai, sgsʲ.q_sno,
                        ᶜtendʲ.dq_icl_dt,
                    ),
                )
            ∂ᶜq_iclʲ_err_∂ᶜq_iclʲ = matrix[χ, χ]
            @. ∂ᶜq_iclʲ_err_∂ᶜq_iclʲ += DiagonalMatrixRow(dtγ * ᶜrʲ)
            _add_edmf_mp_offdiag!(
                matrix[@name(c.ρq_icl), χ], sgsʲ.ρa, ᶜr⁰, ᶜrʲ,
                dtγ, FT, has_sgs_mf,
            )
            if has_sgs_qt
                @. ᶜcʲ =
                    -_implicit_mp_icl_vapor_coupling(
                        mp_i, thp, ᶜρʲ, ᶜTʲ, ᶜq_tot_nonnegʲ,
                        sgsʲ.q_lcl, sgsʲ.q_icl, sgsʲ.q_rai, sgsʲ.q_sno,
                        ᶜtendʲ.dq_icl_dt,
                    )
                _set_edmf_vapor_coupling_blocks!(
                    matrix, χ, sgs_mass_names, ᶜcʲ, dtγ,
                )
                _set_edmf_gs_vapor_coupling_blocks!(
                    matrix, @name(c.ρq_icl), χ, sgs_mass_names,
                    sgsʲ.ρa, ᶜcʲ, ᶜc⁰, dtγ,
                )
            end
        end
    end
    if has_evap
        @. ᶜr⁰ = _implicit_mp_evap_cond_rai(
            mp_i, ᶜmp_tend.dq_rai_dt, ᶜq_rai, thp, ᶜρ, ᶜT,
        )
        ∂ᶜρq_rai_err_∂ᶜρq_rai = matrix[@name(c.ρq_rai), @name(c.ρq_rai)]
        @. ∂ᶜρq_rai_err_∂ᶜρq_rai += DiagonalMatrixRow(dtγ * ᶜr⁰)
        if use_gs_cloud_vapor_coupling
            @. ᶜc⁰ =
                -_implicit_mp_rai_vapor_coupling(
                    mp_i, ᶜmp_tend.dq_rai_dt, ᶜq_rai, thp, ᶜρ, ᶜT,
                )
            has_gs_qt && _set_vapor_coupling_blocks!(
                matrix, @name(c.ρq_rai), @name(c.ρq_tot), gs_mass_names, ᶜc⁰, dtγ,
            )
        else
            @. ᶜc⁰ = z_FT
        end
        if is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_rai))
            (; ᶜTʲs, ᶜρʲs, ᶜmp_tendency_implicitʲs) = p.precomputed
            χ = @name(c.sgsʲs.:(1).q_rai)
            sgsʲ = Y.c.sgsʲs.:(1)
            ᶜρʲ = ᶜρʲs.:(1)
            ᶜTʲ = ᶜTʲs.:(1)
            ᶜtendʲ = ᶜmp_tendency_implicitʲs.:(1)
            @. ᶜrʲ = _implicit_mp_evap_cond_rai(
                mp_i, ᶜtendʲ.dq_rai_dt, sgsʲ.q_rai,
                thp, ᶜρʲ, ᶜTʲ,
            )
            ∂ᶜq_raiʲ_err_∂ᶜq_raiʲ = matrix[χ, χ]
            @. ∂ᶜq_raiʲ_err_∂ᶜq_raiʲ += DiagonalMatrixRow(dtγ * ᶜrʲ)
            _add_edmf_mp_offdiag!(
                matrix[@name(c.ρq_rai), χ], sgsʲ.ρa, ᶜr⁰, ᶜrʲ,
                dtγ, FT, has_sgs_mf,
            )
            if has_sgs_qt
                @. ᶜcʲ =
                    -_implicit_mp_rai_vapor_coupling(
                        mp_i, ᶜtendʲ.dq_rai_dt, sgsʲ.q_rai,
                        thp, ᶜρʲ, ᶜTʲ,
                    )
                _set_edmf_vapor_coupling_blocks!(
                    matrix, χ, sgs_mass_names, ᶜcʲ, dtγ,
                )
                _set_edmf_gs_vapor_coupling_blocks!(
                    matrix, @name(c.ρq_rai), χ, sgs_mass_names,
                    sgsʲ.ρa, ᶜcʲ, ᶜc⁰, dtγ,
                )
            end
        end
    end
    if has_subl_sno
        @. ᶜr⁰ = _implicit_mp_subl_dep_sno(
            mp_i, ᶜmp_tend.dq_sno_dt, ᶜq_sno, thp, ᶜρ, ᶜT,
        )
        ∂ᶜρq_sno_err_∂ᶜρq_sno = matrix[@name(c.ρq_sno), @name(c.ρq_sno)]
        @. ∂ᶜρq_sno_err_∂ᶜρq_sno += DiagonalMatrixRow(dtγ * ᶜr⁰)
        @. ᶜc⁰ =
            -_implicit_mp_sno_vapor_coupling(
                mp_i, ᶜmp_tend.dq_sno_dt, ᶜq_sno, thp, ᶜρ, ᶜT,
            )
        has_gs_qt && _set_vapor_coupling_blocks!(
            matrix, @name(c.ρq_sno), @name(c.ρq_tot), gs_mass_names, ᶜc⁰, dtγ,
        )
        if is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_sno))
            (; ᶜTʲs, ᶜρʲs, ᶜmp_tendency_implicitʲs) = p.precomputed
            χ = @name(c.sgsʲs.:(1).q_sno)
            sgsʲ = Y.c.sgsʲs.:(1)
            ᶜρʲ = ᶜρʲs.:(1)
            ᶜTʲ = ᶜTʲs.:(1)
            ᶜtendʲ = ᶜmp_tendency_implicitʲs.:(1)
            @. ᶜrʲ = _implicit_mp_subl_dep_sno(
                mp_i, ᶜtendʲ.dq_sno_dt, sgsʲ.q_sno,
                thp, ᶜρʲ, ᶜTʲ,
            )
            ∂ᶜq_snoʲ_err_∂ᶜq_snoʲ = matrix[χ, χ]
            @. ∂ᶜq_snoʲ_err_∂ᶜq_snoʲ += DiagonalMatrixRow(dtγ * ᶜrʲ)
            _add_edmf_mp_offdiag!(
                matrix[@name(c.ρq_sno), χ], sgsʲ.ρa, ᶜr⁰, ᶜrʲ,
                dtγ, FT, has_sgs_mf,
            )
            if has_sgs_qt
                @. ᶜcʲ =
                    -_implicit_mp_sno_vapor_coupling(
                        mp_i, ᶜtendʲ.dq_sno_dt, sgsʲ.q_sno,
                        thp, ᶜρʲ, ᶜTʲ,
                    )
                _set_edmf_vapor_coupling_blocks!(
                    matrix, χ, sgs_mass_names, ᶜcʲ, dtγ,
                )
                _set_edmf_gs_vapor_coupling_blocks!(
                    matrix, @name(c.ρq_sno), χ, sgs_mass_names,
                    sgsʲ.ρa, ᶜcʲ, ᶜc⁰, dtγ,
                )
            end
        end
    end
    return nothing
end

@inline function _add_edmf_mp_offdiag!(
    off_block, ᶜρaʲ, ᶜr⁰, ᶜrʲ, dtγ, ::Type{FT}, has_sgs_mf::Bool,
) where {FT}
    z = zero(FT)
    if has_sgs_mf
        @. off_block += DiagonalMatrixRow(dtγ * ᶜρaʲ * (ᶜrʲ - ᶜr⁰))
    else
        @. off_block = TridiagonalMatrixRow(z, dtγ * ᶜρaʲ * (ᶜrʲ - ᶜr⁰), z)
    end
    return nothing
end

@inline function _set_vapor_coupling_blocks!(
    matrix, row_n, qt_name, species_names, ᶜc, dtγ,
)
    @. matrix[row_n, qt_name] = DiagonalMatrixRow(dtγ * ᶜc)
    MatrixFields.unrolled_foreach(species_names) do col_n
        @inline
        col_n === row_n && return nothing
        @. matrix[row_n, col_n] = DiagonalMatrixRow(-dtγ * ᶜc)
        return nothing
    end
    return nothing
end

@inline function _set_edmf_vapor_coupling_blocks!(
    matrix, row_n, sgs_mass_names, ᶜcʲ, dtγ,
)
    return _set_vapor_coupling_blocks!(
        matrix, row_n, @name(c.sgsʲs.:(1).q_tot), sgs_mass_names, ᶜcʲ, dtγ,
    )
end

@inline function _set_edmf_gs_vapor_coupling_blocks!(
    matrix, gs_n, sgs_n, sgs_mass_names, ᶜρaʲ, ᶜcʲ, ᶜc⁰, dtγ,
)
    qt_name = @name(c.sgsʲs.:(1).q_tot)
    @. matrix[gs_n, qt_name] = DiagonalMatrixRow(dtγ * ᶜρaʲ * (ᶜcʲ - ᶜc⁰))
    MatrixFields.unrolled_foreach(sgs_mass_names) do col_n
        @inline
        col_n === sgs_n && return nothing
        @. matrix[gs_n, col_n] = DiagonalMatrixRow(-dtγ * ᶜρaʲ * (ᶜcʲ - ᶜc⁰))
        return nothing
    end
    return nothing
end

"""
    _implicit_mp_τ_lcl(mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno)
    _implicit_mp_τ_icl(mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend_icl = zero(ρ))

Pack the microphysics / thermodynamic state into CM's `(micro, thermo)`
tuples and dispatch to the state-dependent relaxation timescale
`τ_vap_to_q_lcl` / `τ_vap_to_q_icl` on `mp.processes.cloud_liquid_formation` /
`mp.processes.cloud_ice_formation`. Returns `Inf` when the process is off.

When SGS quadrature produces a nonzero ice tendency (`tend_icl ≠ 0`) while the
cell-mean state is blocked by `TemperatureDependentIceNumber`'s `INP_limiter`
(`τ == Inf`) — either net deposition `tend_icl > 0` from colder quadrature nodes
or net sublimation `tend_icl < 0` from subsaturated nodes while the cell mean is
ice-supersaturated — or uses the sublimation branch of `TemperatureDependent`
during net deposition (`tend_icl > 0`), falls back to the unblocked relaxation
timescale `CMNe.τ_relax` (and conversely caps `TemperatureDependent` at
`τ_relax` during net sublimation `tend_icl < 0`).
"""
@inline function _implicit_mp_τ_lcl(mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno)
    FT = typeof(ρ)
    micro = (;
        q_tot,
        q_lcl = max(zero(FT), q_lcl),
        q_icl = max(zero(FT), q_icl),
        q_rai = max(zero(FT), q_rai),
        q_sno = max(zero(FT), q_sno),
    )
    thermo = (; ρ, T)
    return CMNe.τ_vap_to_q_lcl(
        mp.processes.cloud_liquid_formation, mp, thp, micro, thermo,
    )
end
@inline function _implicit_mp_τ_icl(
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend_icl = zero(ρ),
)
    FT = typeof(ρ)
    q_icl_pos = max(zero(FT), q_icl)
    ρ_safe = max(ρ, CMU.ϵ_numerics(FT))
    micro = (;
        q_tot,
        q_lcl = max(zero(FT), q_lcl),
        q_icl = q_icl_pos,
        q_rai = max(zero(FT), q_rai),
        q_sno = max(zero(FT), q_sno),
    )
    thermo = (; ρ = ρ_safe, T)
    opt = mp.processes.cloud_ice_formation
    τ = CMNe.τ_vap_to_q_icl(opt, mp, thp, micro, thermo)
    if opt isa CMP.TemperatureDependentIceNumber && isinf(τ) && !iszero(tend_icl)
        return CMNe.τ_relax(
            mp.cloud.ice,
            mp.air_properties,
            CMP.process_params(mp, opt),
            q_icl_pos,
            T,
            ρ_safe,
        )
    elseif opt isa CMP.TemperatureDependent && tend_icl > zero(FT)
        pp = CMP.process_params(mp, opt)
        τ_dep = CMNe.τ_relax(
            mp.cloud.ice, mp.air_properties, pp.frostenberg, q_icl_pos, T, ρ_safe,
        )
        return min(τ, τ_dep)
    elseif opt isa CMP.TemperatureDependent && tend_icl < zero(FT)
        pp = CMP.process_params(mp, opt)
        return min(τ, oftype(τ, pp.τ_relax))
    end
    return τ
end

# Ventilation-integral prefactor `C` for 1M rain evaporation (`rate = C · S_rel`
# when `S_rel < 0`), mirroring `CM1._snow_subl_dep_coeff`.
@inline function _rain_evap_coeff(mp, thp, q_rai, ρ, T)
    FT = typeof(ρ)
    q_rai > CMU.ϵ_numerics(FT) || return zero(FT)
    ρ_safe = max(ρ, CMU.ϵ_numerics(FT))
    (; pdf, mass, vent) = mp.precip.rain
    vel = mp.terminal_velocity.rain
    aps = mp.air_properties
    (; ν_air, D_vapor) = aps
    G = CMC.G_func_liquid(aps, thp, T)
    n0 = CM1.get_n0(pdf, q_rai, ρ_safe)
    v0 = CM1.get_v0(vel, ρ_safe)
    λ_inv = CM1.lambda_inverse(pdf, mass, q_rai, ρ_safe)
    (; r0) = mass
    (; χv, ve, Δv, gamma_vent) = vel
    Sc = ν_air / max(D_vapor, CMU.ϵ_numerics(FT))
    return 4 * FT(π) * n0 / ρ_safe * G * λ_inv^2 *
           (
               vent.a +
               vent.b *
               cbrt(Sc) /
               (r0 / λ_inv)^((ve + Δv) / 2) *
               sqrt(2 * v0 * χv / ν_air * λ_inv) *
               gamma_vent
           )
end

# TODO: Replace the isobaric factor `Γ = 1 + (L / cp_d) ∂q_sat/∂T` with the
# fixed-`(ρ, ρe_tot, ρq_tot)` factor `Γ_ρ = 1 + ((L - R_v T) / c_vm) ∂q_sat/∂T`
# on the grid-mean block (keeping isobaric `Γ` on the `mse`-based updraft
# block), and weight `-Γ · C / q_sat` by the subsaturated SGS quadrature
# fraction so single-iteration evaporation is unattenuated under partial cloud.
@inline function _psychrometric_gamma_liq(thp, T, q_sat_liq)
    R_v = TD.Parameters.R_v(thp)
    cp_d = TD.Parameters.cp_d(thp)
    L_v = TD.latent_heat_vapor(thp, T)
    return CMNe.gamma_helper(L_v, cp_d, CMNe.dqcld_dT(q_sat_liq, L_v, R_v, T))
end

@inline function _psychrometric_gamma_ice(thp, T, q_sat_ice)
    R_v = TD.Parameters.R_v(thp)
    cp_d = TD.Parameters.cp_d(thp)
    L_s = TD.latent_heat_sublim(thp, T)
    return CMNe.gamma_helper(L_s, cp_d, CMNe.dqcld_dT(q_sat_ice, L_s, R_v, T))
end

# Piecewise analytical Jacobian approximations for rain evaporation and snow
# sublimation/deposition. Both functions return a value ≤ 0, combining pool
# depletion (`tend / q`) with the vapor-saturation and isobaric psychrometric
# latent-heating derivative `−Γ · C / q_sat`.

# Rain: CM models evaporation (`tend < 0`) with no condensation branch.
@inline function _implicit_mp_evap_cond_rai(mp, tend, q_rai, thp, ρ, T)
    FT = typeof(tend)
    tend < zero(FT) || return zero(FT)
    ρ_safe = max(ρ, CMU.ϵ_numerics(FT))
    C = _rain_evap_coeff(mp, thp, q_rai, ρ_safe, T)
    q_sat_liq = TD.q_vap_saturation(thp, T, ρ_safe, TD.Liquid())
    Γ_liq = _psychrometric_gamma_liq(thp, T, q_sat_liq)
    return tend / max(q_rai, CMU.ϵ_numerics(FT)) -
           Γ_liq * C / max(q_sat_liq, sqrt(floatmin(FT)))
end

# Snow: sublimation (`tend < 0`) combines depletion `tend / q_sno` with
# `−Γ_ice · C / q_sat_ice`; deposition (`tend > 0`) uses the saturation term.
@inline function _implicit_mp_subl_dep_sno(mp, tend, q_sno, thp, ρ, T)
    FT = typeof(tend)
    iszero(tend) && return zero(FT)
    ρ_safe = max(ρ, CMU.ϵ_numerics(FT))
    C =
        q_sno > CMU.ϵ_numerics(FT) ?
        CM1._snow_subl_dep_coeff(mp, thp, q_sno, ρ_safe, T) : zero(FT)
    q_sat_ice = TD.q_vap_saturation(thp, T, ρ_safe, TD.Ice())
    Γ_ice = _psychrometric_gamma_ice(thp, T, q_sat_ice)
    sat_term = -Γ_ice * C / max(q_sat_ice, sqrt(floatmin(FT)))
    return tend < zero(FT) ? tend / max(q_sno, CMU.ϵ_numerics(FT)) + sat_term :
           sat_term
end

# Pointwise vapor-saturation coupling coefficients `-c_μ ≤ 0` (`∂S_μ/∂q_v = c_μ`
# at fixed energy, with `∂S_μ/∂q_tot = c_μ` and `∂S_μ/∂q_ν = -c_μ` for `ν ≠ μ`)
# used to assemble the coupled water Jacobian blocks solved by
# `_WaterCoupledSolve`.
@inline function _implicit_mp_icl_vapor_coupling(
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend_icl = zero(ρ),
)
    FT = typeof(ρ)
    τ = _implicit_mp_τ_icl(
        mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend_icl,
    )
    isinf(τ) && return zero(FT)
    ρ_safe = max(ρ, CMU.ϵ_numerics(FT))
    q_lcl_pos = max(zero(FT), q_lcl)
    q_icl_pos = max(zero(FT), q_icl)
    q_rai_pos = max(zero(FT), q_rai)
    q_sno_pos = max(zero(FT), q_sno)
    q_v = q_tot - (q_lcl_pos + q_rai_pos + q_icl_pos + q_sno_pos)
    q_sat_ice = TD.q_vap_saturation(thp, T, ρ_safe, TD.Ice())
    Γ_ice = _psychrometric_gamma_ice(thp, T, q_sat_ice)
    sat_excess = q_v - q_sat_ice
    vapor_limited =
        sat_excess >= zero(FT) || sat_excess + Γ_ice * q_icl_pos > zero(FT)
    return vapor_limited ? -inv(τ) : zero(FT)
end

@inline function _implicit_mp_sno_vapor_coupling(mp, tend, q_sno, thp, ρ, T)
    FT = typeof(tend)
    iszero(tend) && return zero(FT)
    q_sno > CMU.ϵ_numerics(FT) || return zero(FT)
    ρ_safe = max(ρ, CMU.ϵ_numerics(FT))
    C = CM1._snow_subl_dep_coeff(mp, thp, q_sno, ρ_safe, T)
    q_sat_ice = TD.q_vap_saturation(thp, T, ρ_safe, TD.Ice())
    Γ_ice = _psychrometric_gamma_ice(thp, T, q_sat_ice)
    return -Γ_ice * C / max(q_sat_ice, sqrt(floatmin(FT)))
end

@inline function _implicit_mp_lcl_vapor_coupling(
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno,
)
    FT = typeof(ρ)
    τ = _implicit_mp_τ_lcl(
        mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno,
    )
    isinf(τ) && return zero(FT)
    ρ_safe = max(ρ, CMU.ϵ_numerics(FT))
    q_lcl_pos = max(zero(FT), q_lcl)
    q_icl_pos = max(zero(FT), q_icl)
    q_rai_pos = max(zero(FT), q_rai)
    q_sno_pos = max(zero(FT), q_sno)
    q_v = q_tot - (q_lcl_pos + q_rai_pos + q_icl_pos + q_sno_pos)
    q_sat_liq = TD.q_vap_saturation(thp, T, ρ_safe, TD.Liquid())
    Γ_liq = _psychrometric_gamma_liq(thp, T, q_sat_liq)
    sat_excess = q_v - q_sat_liq
    opt = mp.processes.cloud_liquid_formation
    if opt isa CMP.CloudLiquidFormation &&
       T < CMP.process_params(mp, opt).T_hom &&
       sat_excess > zero(FT)
        return zero(FT)
    end
    vapor_limited =
        sat_excess >= zero(FT) || sat_excess + Γ_liq * q_lcl_pos > zero(FT)
    return vapor_limited ? -inv(τ) : zero(FT)
end

@inline function _implicit_mp_rai_vapor_coupling(mp, tend, q_rai, thp, ρ, T)
    FT = typeof(tend)
    tend < zero(FT) || return zero(FT)
    q_rai > CMU.ϵ_numerics(FT) || return zero(FT)
    ρ_safe = max(ρ, CMU.ϵ_numerics(FT))
    C = _rain_evap_coeff(mp, thp, q_rai, ρ_safe, T)
    q_sat_liq = TD.q_vap_saturation(thp, T, ρ_safe, TD.Liquid())
    Γ_liq = _psychrometric_gamma_liq(thp, T, q_sat_liq)
    return -Γ_liq * C / max(q_sat_liq, sqrt(floatmin(FT)))
end

"""
    update_sgs_massflux_jacobian!(matrix, Y, p, dtγ)

Update the Jacobian blocks for the contributions of the SGS mass flux to the
grid-mean scalars.

The implicit mass flux is the difference-form correction
`-∂ᵥ(ρʲaʲ(u³ʲ - u³)(χʲ - χ))`, so its derivatives with respect to the
grid-mean `ρe_tot`, `ρq_tot`, condensates, and tracers (through `χ`, `p`, and
`h_tot`), with respect to
the updraft scalars `mseʲ`, `q_totʲ`, and the updraft tracers, and with respect
to `f.u₃` are all accumulated here. The environment flux is folded into the
updraft one: eliminating the environment velocity and scalars with
`ρ⁰a⁰(u³⁰ - u³) ≈ -ρaʲ(u³ʲ - u³)` and `ρa⁰(χ⁰ - χ) ≈ -ρaʲ(χʲ - χ)` makes the
total flux `ρaʲ/(1 - aʲ)(u³ʲ - u³)(χʲ - χ)`, which both column loops linearize
with the central interpolant. The environment area `1 - aʲ` is clamped to
`[1 - a_max, 1]`, as in the `u₃` drag, which bounds the blocks of an iterate
above `a_max`.

The derivatives with respect to `ρ` (through `χ` and `h_tot` at fixed `ρχ` and
`ρe_tot`) are neglected, so there are no `(ρe_tot, ρ)` or `(ρq_tot, ρ)` blocks:
the `ρe_tot` one, with the coefficient `(-h_tot + ∂p/∂ρ) / ρ` of about 1e5
J/kg, changes the effective `∂p/∂ρ` of the acoustic solve by an order-one
factor once `aʲ/(1 - aʲ)` is of order one, and the Newton update of `ρ` and
`ρe_tot` blows up.

No-op unless `p.atmos.turbconv_model` is a `PrognosticEDMFX` with
`edmfx_model.sgs_mass_flux` enabled. Runs in two column loops (the second
only when `f.sgsʲs.:(1).u₃` or `c.sgsʲs.:(1).ρa` is present), mutates
`matrix`, and returns `nothing`.
"""
function update_sgs_massflux_jacobian!(matrix, Y, p, dtγ)
    (
        p.atmos.turbconv_model isa PrognosticEDMFX &&
        p.atmos.edmfx_model.sgs_mass_flux
    ) || return nothing
    (; params) = p
    (; ᶜρʲs, ᶠu³ʲs, ᶜKʲs) = p.precomputed
    (; ᶠu³, ᶜT, ᶜh_tot) = p.precomputed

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

    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    ᶠgⁱʲ = Fields.local_geometry_field(Y.f).gⁱʲ

    (; ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    ∂ᶜρe_tot_err_∂ᶜρq_tot = matrix[@name(c.ρe_tot), @name(c.ρq_tot)]
    ∂ᶜρe_tot_err_∂ᶜρe_tot = matrix[@name(c.ρe_tot), @name(c.ρe_tot)]
    ∂ᶜρe_tot_err_∂ᶜmseʲ = matrix[@name(c.ρe_tot), @name(c.sgsʲs.:(1).mse)]
    ∂ᶜρq_tot_err_∂ᶜρq_tot = matrix[@name(c.ρq_tot), @name(c.ρq_tot)]
    ∂ᶜρq_tot_err_∂ᶜq_totʲ = matrix[@name(c.ρq_tot), @name(c.sgsʲs.:(1).q_tot)]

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

    # The implicit SGS tracer fluxes are difference-form corrections
    # ρaʲ/(1 - aʲ)(u³ʲ - u³)(χʲ - χ) (updraft plus environment), whose u₃
    # derivatives are added to the (ρχ, u₃) blocks that
    # update_advection_jacobian! sets to the derivative of the grid-mean
    # advection -∇·(ρ u³ χ). As for mse and q_tot, the derivatives are
    # linearized with the central interpolant (exact for the default :none
    # upwinding).
    tracer_state_names = unrolled_map(center_state_name, ρχ_names)
    χ_names = unrolled_map(specific_tracer_name, ρχ_names)

    # One column loop: first the blocks of the updraft transport operator
    # ᶜtridiag, which is the same for every scalar that the updraft flux
    # carries (the ρe_tot and ρq_tot rows and the grid-mean tracer columns),
    # then the ∂/∂u₃ blocks.
    DataLayouts.foreach_column(∂ᶜρe_tot_err_∂ᶜρq_tot,
        ∂ᶜρe_tot_err_∂ᶜρe_tot, ∂ᶜρe_tot_err_∂ᶜmseʲ, ∂ᶜρq_tot_err_∂ᶜρq_tot,
        ∂ᶜρq_tot_err_∂ᶜq_totʲ, Y.c, ᶜρʲs.:(1), ᶠu³ʲs.:(1), ᶠu³, ᶜT, ᶜh_tot,
        ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice, ᶜJ, ᶠJ,
        (∂ᶜρe_tot_err_∂ᶜρq(TD.Liquid()), ∂ᶜρe_tot_err_∂ᶜρq(TD.Ice())),
        unrolled_map(
            s -> (matrix[s, s], matrix[s, get_χʲ_name_from_ρχ_name(s)]),
            tracer_state_names,
        ), matrix[@name(c.ρe_tot), @name(f.u₃)], matrix[@name(c.ρq_tot), @name(f.u₃)],
        ᶜKʲs.:(1), ᶠgⁱʲ, unrolled_map(s -> matrix[s, @name(f.u₃)], tracer_state_names),
    ) do ∂ᶜρe_tot_err_∂ᶜρq_tot,
    ∂ᶜρe_tot_err_∂ᶜρe_tot,
    ∂ᶜρe_tot_err_∂ᶜmseʲ,
    ∂ᶜρq_tot_err_∂ᶜρq_tot,
    ∂ᶜρq_tot_err_∂ᶜq_totʲ,
    Yc,
    ᶜρʲ,
    ᶠu³ʲ,
    ᶠu³,
    ᶜT,
    ᶜh_tot,
    ᶜq_tot_nonneg,
    ᶜq_liq,
    ᶜq_ice,
    ᶜJ,
    ᶠJ,
    phase_cols,
    tracer_groups,
    ∂ᶜρe_tot_err_∂ᶠu₃,
    ∂ᶜρq_tot_err_∂ᶠu₃,
    ᶜKʲ,
    ᶠgⁱʲ,
    tracer_u₃_cols
        # aʲ/(1 - aʲ): the updraft area with the environment flux folded in
        ᶜaʲ_env = @inline @. lazy(
            draft_area(Yc.sgsʲs.:(1).ρa, ᶜρʲ) /
            clamp(1 - draft_area(Yc.sgsʲs.:(1).ρa, ᶜρʲ), 1 - a_max, one_FT),
        )
        ᶠmf = @inline @. lazy(
            DiagonalMatrixRow((ᶠinterp(ᶜρʲ * ᶜJ) / ᶠJ) * (ᶠu³ʲ - ᶠu³)) *
            ᶠinterp_matrix() *
            DiagonalMatrixRow(ᶜaʲ_env),
        )
        ᶜtridiag = @. dtγ * ᶜadvdivᵥ_matrix() * ᶠmf

        ᶜkappa_m = @. TD.gas_constant_air(
            thermo_params,
            ᶜq_tot_nonneg,
            ᶜq_liq,
            ᶜq_ice,
        ) / TD.cv_m(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice)
        ᶜ∂p∂ρq_tot = @inline @. lazy(
            ᶜkappa_m * (-e_int_v0 - R_d * T_0 - Δcv_v * (ᶜT - T_0)) + ΔR_v * ᶜT,
        )

        @. ∂ᶜρe_tot_err_∂ᶜρq_tot +=
            ᶜtridiag * DiagonalMatrixRow(ᶜ∂p∂ρq_tot / Yc.ρ)

        # The species of a phase share one block.
        MatrixFields.unrolled_foreach(
            map(tuple, phase_cols, phase_consts),
        ) do (cols, (e_int_q, ∂cv∂q))
            @inline
            isempty(cols) && return nothing
            ᶜ∂e_q = @. ᶜtridiag * DiagonalMatrixRow(
                (ᶜkappa_m * (e_int_q - ∂cv∂q * (ᶜT - T_0)) - R_v * ᶜT) / Yc.ρ,
            )
            MatrixFields.unrolled_foreach(cols) do ∂ᶜρe_tot_err_∂ᶜρq
                @inline
                @. ∂ᶜρe_tot_err_∂ᶜρq += ᶜ∂e_q
            end
        end

        @. ∂ᶜρe_tot_err_∂ᶜρe_tot +=
            ᶜtridiag * DiagonalMatrixRow((1 + ᶜkappa_m) / Yc.ρ)
        @. ∂ᶜρe_tot_err_∂ᶜmseʲ = -(ᶜtridiag)

        @. ∂ᶜρq_tot_err_∂ᶜρq_tot += ᶜtridiag * DiagonalMatrixRow(1 / Yc.ρ)
        @. ∂ᶜρq_tot_err_∂ᶜq_totʲ = -(ᶜtridiag)

        ᶜinv_ρ = @. DiagonalMatrixRow(1 / Yc.ρ)
        MatrixFields.unrolled_foreach(tracer_groups) do (∂ᶜρχ_diag, ∂ᶜρχ_sgs_col)
            @inline
            @. ∂ᶜρχ_sgs_col = -(ᶜtridiag)
            @. ∂ᶜρχ_diag += ᶜtridiag * ᶜinv_ρ
        end
        ᶜsgsʲ = Yc.sgsʲs.:(1)
        # J ρaʲ/(1 - aʲ), the weight of every updraft flux, as in the second loop
        ᶜρʲaʲJ = @. ᶜJ * ᶜsgsʲ.ρa /
                    clamp(1 - draft_area(ᶜsgsʲ.ρa, ᶜρʲ), 1 - a_max, one_FT)
        @. ∂ᶜρe_tot_err_∂ᶠu₃ +=
            dtγ *
            ᶜadvdivᵥ_matrix() *
            DiagonalMatrixRow(
                ᶠinterp((ᶜsgsʲ.mse + ᶜKʲ - ᶜh_tot) * ᶜρʲaʲJ) / ᶠJ * g³³(ᶠgⁱʲ),
            )
        @. ∂ᶜρq_tot_err_∂ᶠu₃ +=
            dtγ *
            ᶜadvdivᵥ_matrix() *
            DiagonalMatrixRow(
                ᶠinterp((ᶜsgsʲ.q_tot - specific(Yc.ρq_tot, Yc.ρ)) * ᶜρʲaʲJ) /
                ᶠJ * g³³(ᶠgⁱʲ),
            )
        MatrixFields.unrolled_foreach(
            map(tuple, ρχ_names, χ_names, tracer_u₃_cols),
        ) do (ρχ_name, χ_name, ∂ᶜρχ_err_∂ᶠu₃)
            @inline
            ᶜρχ = MatrixFields.get_field(Yc, ρχ_name)
            ᶜχʲ = MatrixFields.get_field(ᶜsgsʲ, χ_name)
            @. ∂ᶜρχ_err_∂ᶠu₃ +=
                dtγ *
                ᶜadvdivᵥ_matrix() *
                DiagonalMatrixRow(
                    ᶠinterp((ᶜχʲ - specific(ᶜρχ, Yc.ρ)) * ᶜρʲaʲJ) / ᶠJ *
                    g³³(ᶠgⁱʲ),
                )
        end
    end

    # Second column loop: sensitivity of grid-mean scalars to the updraft
    # vertical velocity u₃ʲ and updraft area ρaʲ, from the SGS mass-flux
    # correction -∂ᵥ(ρaʲ/(1 - aʲ)(u³ʲ - u³)(χʲ - χ)). The updraft u₃ʲ block has
    # opposite sign to the grid-mean u₃ block: ∂(u³ʲ−u³)/∂u₃ʲ = +g³³ while
    # ∂(u³ʲ−u³)/∂u₃ = −g³³. The ρaʲ block uses ∂(ρaʲ/(1 - aʲ))/∂ρaʲ =
    # 1/(1 - aʲ)².
    has_u₃ʲ = MatrixFields.has_field(Y, @name(f.sgsʲs.:(1).u₃))
    has_ρaʲ = MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).ρa))
    (has_u₃ʲ || has_ρaʲ) || return nothing

    has_q_tot = MatrixFields.has_field(Y, @name(c.ρq_tot))
    u₃ʲ_col(n) = has_u₃ʲ ? (matrix[n, @name(f.sgsʲs.:(1).u₃)],) : ()
    ρaʲ_col(n) = has_ρaʲ ? (matrix[n, @name(c.sgsʲs.:(1).ρa)],) : ()
    ρe_tot_u₃ʲ_cols = u₃ʲ_col(@name(c.ρe_tot))
    ρe_tot_ρaʲ_cols = ρaʲ_col(@name(c.ρe_tot))
    ρq_tot_u₃ʲ_cols = has_q_tot ? u₃ʲ_col(@name(c.ρq_tot)) : ()
    ρq_tot_ρaʲ_cols = has_q_tot ? ρaʲ_col(@name(c.ρq_tot)) : ()
    tracer_u₃ʲ_groups = unrolled_map(tracer_state_names) do s
        u₃ʲ_col(s)
    end
    tracer_ρaʲ_groups = unrolled_map(tracer_state_names) do s
        ρaʲ_col(s)
    end

    DataLayouts.foreach_column(
        Y.c,
        ᶜρʲs.:(1),
        ᶠu³ʲs.:(1),
        ᶠu³,
        ᶜKʲs.:(1),
        ᶜh_tot,
        ᶜJ,
        ᶠJ,
        ᶠgⁱʲ,
        ρe_tot_u₃ʲ_cols,
        ρe_tot_ρaʲ_cols,
        ρq_tot_u₃ʲ_cols,
        ρq_tot_ρaʲ_cols,
        unrolled_map(
            (s, χ_name) -> (
                MatrixFields.get_field(Y, s),
                MatrixFields.get_field(Y.c.sgsʲs.:(1), χ_name),
            ),
            tracer_state_names,
            χ_names,
        ),
        tracer_u₃ʲ_groups,
        tracer_ρaʲ_groups,
    ) do Yc,
    ᶜρʲ,
    ᶠu³ʲ,
    ᶠu³,
    ᶜKʲ,
    ᶜh_tot,
    ᶜJ,
    ᶠJ,
    ᶠgⁱʲ,
    ρe_tot_u₃ʲ_cols,
    ρe_tot_ρaʲ_cols,
    ρq_tot_u₃ʲ_cols,
    ρq_tot_ρaʲ_cols,
    tracer_χ_pairs,
    tracer_u₃ʲ_groups,
    tracer_ρaʲ_groups
        ᶜsgsʲ = Yc.sgsʲs.:(1)
        ᶜa⁰ = @. clamp(1 - draft_area(ᶜsgsʲ.ρa, ᶜρʲ), 1 - a_max, one_FT)
        # Updraft flux weight includes 1/(1−aʲ) from the environment correction
        # to the SGS mass flux: F_SGS = ρaʲ/(1−aʲ)·(u³ʲ−u³)·(χʲ−χ).
        ᶜρʲaʲJ = @. ᶜJ * ᶜsgsʲ.ρa / ᶜa⁰
        # Derivative w.r.t. updraft u₃ʲ: opposite sign to the grid-mean u₃
        # block because u₃ʲ enters the mass-flux differential as +u³ʲ while
        # u₃ enters as −u³, so ∂(u³ʲ−u³)/∂u₃ʲ = +g³³ gives an extra minus
        # sign relative to ∂(u³ʲ−u³)/∂u₃ = −g³³.
        if !isempty(ρe_tot_u₃ʲ_cols)
            (∂ᶜρe_tot_err_∂ᶠu₃ʲ,) = ρe_tot_u₃ʲ_cols
            @. ∂ᶜρe_tot_err_∂ᶠu₃ʲ =
                -dtγ *
                ᶜadvdivᵥ_matrix() *
                DiagonalMatrixRow(
                    ᶠinterp((ᶜsgsʲ.mse + ᶜKʲ - ᶜh_tot) * ᶜρʲaʲJ) /
                    ᶠJ * g³³(ᶠgⁱʲ),
                )
        end
        if !isempty(ρq_tot_u₃ʲ_cols)
            (∂ᶜρq_tot_err_∂ᶠu₃ʲ,) = ρq_tot_u₃ʲ_cols
            ᶜq_tot = @. specific(Yc.ρq_tot, Yc.ρ)
            @. ∂ᶜρq_tot_err_∂ᶠu₃ʲ =
                -dtγ *
                ᶜadvdivᵥ_matrix() *
                DiagonalMatrixRow(
                    ᶠinterp((ᶜsgsʲ.q_tot - ᶜq_tot) * ᶜρʲaʲJ) /
                    ᶠJ * g³³(ᶠgⁱʲ),
                )
        end
        # ∂(ρχ_grid-mean)/∂u₃ʲ for each microphysics tracer
        MatrixFields.unrolled_foreach(
            map(tuple, tracer_χ_pairs, tracer_u₃ʲ_groups),
        ) do ((ᶜρχ, ᶜχʲ), u₃ʲ_col)
            @inline
            isempty(u₃ʲ_col) && return nothing
            (∂ᶜρχ_err_∂ᶠu₃ʲ,) = u₃ʲ_col
            @. ∂ᶜρχ_err_∂ᶠu₃ʲ =
                -dtγ *
                ᶜadvdivᵥ_matrix() *
                DiagonalMatrixRow(
                    ᶠinterp((ᶜχʲ - specific(ᶜρχ, Yc.ρ)) * ᶜρʲaʲJ) /
                    ᶠJ * g³³(ᶠgⁱʲ),
                )
        end
        # Derivative w.r.t. ρaʲ: d/d(ρaʲ)[ρaʲ/(1−aʲ)] = 1/(1−aʲ)².
        ᶠmf_per_ρa = @inline @. lazy(
            DiagonalMatrixRow((ᶠinterp(ᶜρʲ * ᶜJ) / ᶠJ) * (ᶠu³ʲ - ᶠu³)) *
            ᶠinterp_matrix() *
            DiagonalMatrixRow(1 / (ᶜρʲ * ᶜa⁰^2)),
        )
        ᶜtridiag_ρa = @. dtγ * ᶜadvdivᵥ_matrix() * ᶠmf_per_ρa
        if !isempty(ρe_tot_ρaʲ_cols)
            (∂ᶜρe_tot_err_∂ᶜρaʲ,) = ρe_tot_ρaʲ_cols
            @. ∂ᶜρe_tot_err_∂ᶜρaʲ =
                -(ᶜtridiag_ρa) *
                DiagonalMatrixRow(ᶜsgsʲ.mse + ᶜKʲ - ᶜh_tot)
        end
        if !isempty(ρq_tot_ρaʲ_cols)
            (∂ᶜρq_tot_err_∂ᶜρaʲ,) = ρq_tot_ρaʲ_cols
            ᶜq_tot = @. specific(Yc.ρq_tot, Yc.ρ)
            @. ∂ᶜρq_tot_err_∂ᶜρaʲ =
                -(ᶜtridiag_ρa) * DiagonalMatrixRow(ᶜsgsʲ.q_tot - ᶜq_tot)
        end
        MatrixFields.unrolled_foreach(
            map(tuple, tracer_χ_pairs, tracer_ρaʲ_groups),
        ) do ((ᶜρχ, ᶜχʲ), ρaʲ_col)
            @inline
            isempty(ρaʲ_col) && return nothing
            (∂ᶜρχ_err_∂ᶜρaʲ,) = ρaʲ_col
            @. ∂ᶜρχ_err_∂ᶜρaʲ =
                -(ᶜtridiag_ρa) *
                DiagonalMatrixRow(ᶜχʲ - specific(ᶜρχ, Yc.ρ))
        end
    end
    return nothing
end

"""
    update_sgs_u₃_and_ρa_jacobian!(matrix, Y, p, dtγ)

Update the Jacobian blocks for the updraft vertical velocity `f.sgsʲs.:(1).u₃`
and area-weighted density `c.sgsʲs.:(1).ρa`, matching the physical ODE RHS
tendencies in `sgs_u₃_implicit_tendency!` and `sgs_ρa_implicit_tendency!`.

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
`f.sgsʲs.u₃` field. Runs one column loop for the first updraft, mutates
`matrix`, returns `nothing`.
"""
function update_sgs_u₃_and_ρa_jacobian!(matrix, Y, p, dtγ)
    p.atmos.turbconv_model isa PrognosticEDMFX || return nothing
    MatrixFields.has_field(Y, @name(f.sgsʲs.:(1).u₃)) || return nothing

    (; params) = p
    (; rayleigh_sponge) = p.atmos
    (; ᶜρʲs, ᶠu³ʲs, ᶠwʲ_maxs) = p.precomputed
    (; ᶜρ_ref_excess) = p.precomputed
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
    α_d = CAP.pressure_normalmode_drag_coeff(turbconv_params)
    a_min = CAP.min_area(turbconv_params)
    a_max = CAP.max_area(turbconv_params)
    c_R = CAP.pressure_drag_plume_radius_slope(turbconv_params)
    R_max = CAP.pressure_drag_plume_radius_max(turbconv_params)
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
        sgs_upwinding_operators(FT, p.atmos.numerics.edmfx_mse_humidity_upwinding)

    rates = (
        ᶜentr_vel_scaleʲs.:(1),
        ᶜentr_nonvel_rateʲs.:(1), ᶜturb_entrʲs.:(1),
    )
    nonequilibrium_mp &&
        updraft_sedimentation_rate!(ᶜmass_source_rate, Y, p, 1, dtγ)
    ᶜr_mass =
        nonequilibrium_mp ? ᶜmass_source_rate :
        implicit_0m_mp ? p.precomputed.ᶜmp_tendencyʲs.:(1).dq_tot_dt : ()
    ∂ᶠu₃ʲ_diag =
        matrix[@name(f.sgsʲs.:(1).u₃), @name(f.sgsʲs.:(1).u₃)]
    ∂ᶜρaʲ_diag =
        matrix[@name(c.sgsʲs.:(1).ρa), @name(c.sgsʲs.:(1).ρa)]
    ∂ᶜρaʲ_err_∂ᶠu₃ʲ =
        matrix[@name(c.sgsʲs.:(1).ρa), @name(f.sgsʲs.:(1).u₃)]
    DataLayouts.foreach_column(
        ∂ᶠu₃ʲ_diag,
        ∂ᶜρaʲ_diag,
        ∂ᶜρaʲ_err_∂ᶠu₃ʲ,
        Y.c.sgsʲs.:(1).ρa,
        Y.f.sgsʲs.:(1).u₃,
        Y.c.ρ,
        ᶜρ_ref_excess,
        ᶜρ_diffʲs.:(1),
        ᶜr_mass,
        ᶜρʲs.:(1),
        ᶠu³ʲs.:(1),
        ᶠwʲ_maxs.:(1),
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
        Y.c.sgsʲs.:(1).mse,
        _updraft_cloud_condensate(Y, p, 1, p.atmos.microphysics_model),
        p.precomputed.ᶜTʲs.:(1),
    ) do ∂ᶠu₃ʲ_diag,
    ∂ᶜρaʲ_diag,
    ∂ᶜρaʲ_err_∂ᶠu₃ʲ,
    ᶜρaʲ,
    ᶠu₃ʲ,
    ᶜρ,
    ᶜρ_ref_excess,
    ᶜρ_diffʲ,
    ᶜr_mass_column,
    ᶜρʲ,
    ᶠu³ʲ,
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
    ᶜmseʲ,
    (ᶜq_lclʲ, ᶜq_iclʲ),
    ᶜTʲ
        @inline
        (ᶜentr_vel_scaleʲ, ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ) = rates
        ᶠu₃_data = @. ᶠu₃ʲ.components.data.:1
        ᶠlg = Fields.local_geometry_field(axes(ᶠu₃ʲ))
        ᶠw = @. get_physical_w(ᶠu₃ʲ, ᶠlg)
        ᶜaʲ = @. draft_area(ᶜρaʲ, ᶜρʲ)
        ᶜa⁰ = @. clamp(one_FT - ᶜaʲ, one_FT - a_max, one_FT)
        ᶜa⁰_inv = @. one_FT / ᶜa⁰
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
        ᶠρa_flux = @. ᶠupwind1(ᶠu³ʲ, ᶜρaʲ)
        ᶜone_minus_prefactor = @. ρa_mass_flux_detr_prefactor(
            ᶜadvdivᵥ(ᶠρa_flux), ᶜupper_limiter_factor, ᶜlower_limiter_factor,
            detr_massflux_vertdiv_coeff,
        )
        ᶜr_massʲ = ᶜr_mass_column === () ? zero_FT : ᶜr_mass_column

        # Frozen rates matching sgs_u₃_implicit_tendency! including 1/a⁰ scaling.
        ᶜlinear_rate = @. u₃_linear_sink_rate(
            ᶜentr_nonvel_rateʲ, ᶜturb_entrʲ, ᶜa⁰_inv,
        )
        ᶜquadratic_rate = @. u₃_quadratic_sink_rate(
            ᶜentr_vel_scaleʲ, ᶜaʲ, ᶜa⁰, ᶜa⁰_inv,
            nh_pressure, α_d, scale_height, a_min, a_max, ᶜz, z_sfc, c_R, R_max,
        )
        # Buoyancy at the current Newton iterate (negative = downward
        # acceleration), from the iterate's ρʲ and ρ rather than the cached
        # ᶜρ_diffʲ, with the reference density ρ + Δρ of `ᶜρ_diffʲs`.
        ᶜρ_ref = @. lazy(ᶜρ + ᶜρ_ref_excess)
        ᶠbuoyancy = @. -(one_FT - α_b) * ᶠinterp((ᶜρʲ - ᶜρ_ref) / ᶜρʲ) *
           ᶠgradᵥ_ᶜΦ.components.data.:1
        # Combined linear + linearized-quadratic face drag rate.
        # d(w·|w|)/dw = 2|w| for w > 0.
        # Two barrier terms:
        # 1. Patankar (B < 0): −B/max(u₃,ε), Jacobian only, with ε = w_floor Δz
        #    the floor velocity in covariant units (u₃ = w Δz). For u₃ > 0 the
        #    Newton step against negative buoyancy is u₃ → u₃²/(u₃ + dtγ|B|),
        #    which stays positive; for u₃ ≤ 0 (e.g. u₃ = 0 above the plume top)
        #    the rate is |B|/ε and the step vanishes, so negative buoyancy cannot
        #    push u₃ further below zero.
        # 2. Linear fixer (u₃ < 0): 1 s⁻¹ matching −min(u₃, 0) in the tendency.
        ᶠlinear_drag = @. ᶠinterp(ᶜlinear_rate) +
           two_FT * ᶠinterp(ᶜquadratic_rate) / ᶠdz * abs(ᶠu₃_data) +
           ifelse(ᶠu₃_data < zero_FT, one_FT, zero_FT) +
           ifelse(
               ᶠbuoyancy < zero_FT,
               -1 * ᶠbuoyancy / max(ᶠu₃_data, w_floor * ᶠdz),
               zero_FT,
           )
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
        # Each cell therefore enters half on the diagonal of the face below it
        # and half on the sub-diagonal of the face above it.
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
        # The horizontal wind's component across sloping levels, which the ρa
        # residual upwinds apart from the draft's own velocity
        # (`updraft_ρa_flux`); its boundary faces carry no flux.
        ᶠuₕ³ = compute_ᶠuₕ³(ᶜuₕ, ᶜρ)
        ᶠzero_boundary_faces = Operators.SetBoundaryOperator(
            bottom = Operators.SetValue(zero_FT),
            top = Operators.SetValue(zero_FT),
        )
        ᶠJuₕ³ = @. lazy(ᶠzero_boundary_faces(ᶠlg.J * u³_component(ᶠuₕ³)))
        # u₃ block: KE advection, drag, and the stable-draft buoyancy feedback.
        # Allocation form required: LazyOneArgFDOperatorMatrix cannot
        # left-multiply in @. in-place.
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
        # Net (ε−δ) rate for the ρa diagonal: buoyancy-driven detrainment and
        # condensate mass source, frozen at the current iterate.
        ᶜentr_minus_detr = @. ρa_net_entr_detr_rate(
            ᶜentr_vel_scaleʲ, ᶜinterp(ᶠw), ᶜentr_nonvel_rateʲ,
            ᶜlower_limiter_factor, detr_buoy_coeff, ᶜbuoy_inv_time_scale,
        ) + ᶜr_massʲ
        # Patankar barrier on the gross gain G of ρa (entrainment, condensate
        # mass source, and inflow at the Jacobian velocity: from below with the
        # draft's velocity, and from whichever side the horizontal wind's
        # component across sloping levels comes from), Jacobian only:
        # −G / gap with gap = max(ρʲ a_min, ρʲ a_hard − ρa) and
        # a_hard = (1 + a_max)/2, so a step cannot carry a past a_hard from any
        # source, while decay near a_max keeps most of its step. The barrier
        # adds to the diagonal only; the inflow in G also enters the advection
        # matrix, but there as the off-diagonal coupling to the neighbouring
        # cells, so it is not counted twice.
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
        # outside [0, ρʲ·a_max].
        ᶜentr_minus_detr = @. ᶜentr_minus_detr -
           ∂ρa_bounds_restoring_rate_∂ρa(ᶜρaʲ, ᶜρʲ, a_max)
        # ρa diagonal: prefactor-scaled mass-flux divergence + entr-detr diagonal.
        # ρa uses conservative div(ρa·u³); no extra divᵥ(u³) dilution term
        # (advective form only). The prefactor ᶜone_minus_prefactor matches
        # the residual's convergence-detrainment scaling.
        # Allocation form required: ᶜadvdivᵥ_matrix() cannot left-multiply in @. in-place.
        ᶜρa_diag = @. dtγ * (
            DiagonalMatrixRow(ᶜentr_minus_detr) -
            DiagonalMatrixRow(ᶜone_minus_prefactor) * ᶜadvdivᵥ_matrix() *
            (
                ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠu³ʲ_jac)) +
                ᶠset_upwind_matrix_bcs(ᶠupwind_matrix(ᶠuₕ³))
            )
        ) - (I,)
        @. ∂ᶜρaʲ_diag = ᶜρa_diag
        # ∂(ρaʲ)/∂(ᶠu₃ʲ): bottom-biased (upwind) reconstruction, exact since
        # the residual upwinds the draft's own velocity apart from the
        # horizontal wind (`updraft_ρa_flux`) and the Patankar barrier keeps
        # u₃ʲ ≥ 0, so that part is always upwinded from below.
        @. ∂ᶜρaʲ_err_∂ᶠu₃ʲ =
            dtγ * -(DiagonalMatrixRow(ᶜone_minus_prefactor) * ᶜadvdivᵥ_matrix()) *
            DiagonalMatrixRow(ᶠbottom_bias(ᶜρaʲ) * g³³(ᶠgⁱʲ))
    end
    # `sgs_u₃_implicit_tendency!` zeroes the tendency on the boundary faces,
    # where `cache_imp!` imposes the impenetrable velocity, so the boundary
    # rows are -I and decouple from the interior.
    zero_C3xACT3 = zero(one_C3xACT3)
    ᶠboundary_row = TridiagonalMatrixRow(zero_C3xACT3, -one_C3xACT3, zero_C3xACT3)
    Fields.level(∂ᶠu₃ʲ_diag, half) .= (ᶠboundary_row,)
    Fields.level(∂ᶠu₃ʲ_diag, Spaces.nlevels(axes(Y.c)) + half) .= (ᶠboundary_row,)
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
    #   - The `(ρq_x, sgsʲs.:(1).q_x)` off-diagonal blocks are initialized by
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

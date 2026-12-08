#####
##### Process-based tracer classification
#####
##### Central definitions of which tracers participate in which physical
##### process (sedimentation, diffusion, vertical advection, entrainment),
##### and of per-tracer process properties (sedimentation velocity names,
##### condensate phase). All name lists are filtered by the fields actually
##### present in the state `Y`, so a tracer that is added to the state
##### automatically opts into the processes that act on it.
#####
##### Grid-scale names are relative to `Y.c` (e.g. `@name(ρq_rai)`), matching
##### `gs_tracer_names`. SGS names are relative to the first updraft
##### `Y.c.sgsʲs.:(1)` (e.g. `@name(q_rai)`), matching `sgs_tracer_names`.
##### Sedimentation velocity names are relative to `p.precomputed`.
#####

import Thermodynamics as TD
import ClimaCore.MatrixFields
import ClimaCore.MatrixFields: @name
import UnrolledUtilities: unrolled_filter, unrolled_map

# ============================================================================
# Sedimentation
# ============================================================================

"""
    sedimentation_velocity_name(ρχ_name)

Return the `FieldName` (relative to `p.precomputed`) of the terminal velocity
associated with the grid-scale tracer `ρχ_name` (relative to `Y.c`), or
`nothing` if the tracer does not sediment.

This is the single place where the tracer-to-velocity mapping is written down;
adding an entry here, and to `gs_sedimenting_tracer_candidates`, is what makes a
new tracer sediment.
"""
sedimentation_velocity_name(ρχ_name) =
    ρχ_name == @name(ρq_lcl) ? @name(ᶜwₗ) :
    ρχ_name == @name(ρq_icl) ? @name(ᶜwᵢ) :
    ρχ_name == @name(ρq_rai) ? @name(ᶜwᵣ) :
    ρχ_name == @name(ρq_sno) ? @name(ᶜwₛ) :
    ρχ_name == @name(ρn_lcl) ? @name(ᶜwₙₗ) :
    ρχ_name == @name(ρn_rai) ? @name(ᶜwₙᵣ) :
    ρχ_name == @name(ρn_ice) ? @name(ᶜwnᵢ) :
    ρχ_name == @name(ρq_rim) ? @name(ᶜwᵢ) :
    ρχ_name == @name(ρb_rim) ? @name(ᶜwᵢ) : nothing

"""
    sgs_sedimentation_velocity_name(χ_name, ::Val{j} = Val(1))

Return the `FieldName` (relative to `p.precomputed`) of updraft `j`'s
terminal velocity associated with the SGS tracer `χ_name` (relative to
`Y.c.sgsʲs.:(j)`), or `nothing` if the tracer does not sediment. Defaults to
`j = 1`.

SGS counterpart of `sedimentation_velocity_name`. The returned names are
already indexed into the per-updraft tuple, e.g. `@name(ᶜwᵣʲs.:(1))`.
"""
sgs_sedimentation_velocity_name(χ_name, ::Val{j} = Val(1)) where {j} =
    χ_name == @name(q_lcl) ? MatrixFields.FieldName(:ᶜwₗʲs, j) :
    χ_name == @name(q_icl) ? MatrixFields.FieldName(:ᶜwᵢʲs, j) :
    χ_name == @name(q_rai) ? MatrixFields.FieldName(:ᶜwᵣʲs, j) :
    χ_name == @name(q_sno) ? MatrixFields.FieldName(:ᶜwₛʲs, j) :
    χ_name == @name(n_lcl) ? MatrixFields.FieldName(:ᶜwₙₗʲs, j) :
    χ_name == @name(n_rai) ? MatrixFields.FieldName(:ᶜwₙᵣʲs, j) : nothing

"""
    sgs_sedimentation_velocities_name(χ_name)

Return the `FieldName` (relative to `p.precomputed`) of the per-updraft tuple of
terminal velocities (e.g. `@name(ᶜwᵣʲs)`) associated with the SGS tracer `χ_name`,
or `nothing` if the tracer does not sediment.
"""
sgs_sedimentation_velocities_name(χ_name) =
    χ_name == @name(q_lcl) ? @name(ᶜwₗʲs) :
    χ_name == @name(q_icl) ? @name(ᶜwᵢʲs) :
    χ_name == @name(q_rai) ? @name(ᶜwᵣʲs) :
    χ_name == @name(q_sno) ? @name(ᶜwₛʲs) :
    χ_name == @name(n_lcl) ? @name(ᶜwₙₗʲs) :
    χ_name == @name(n_rai) ? @name(ᶜwₙᵣʲs) : nothing

# Candidate lists fix a deterministic order (masses, then number
# concentrations, then P3 rime quantities) for all process loops.
"""
    gs_sedimenting_tracer_candidates

Grid-scale `@name`s (relative to `Y.c`) of every tracer that can sediment,
in the canonical order used by all process loops: condensate masses, number
concentrations, then P3 rime quantities.

The list is a superset of what any one microphysics model carries; filtering
against the fields actually present in `Y` happens in
`sedimenting_tracer_names`. Membership is also used directly, e.g. in
`vertical_diffusion_boundary_layer.jl`, to decide which tracers get the
rescaled eddy diffusivity.
"""
const gs_sedimenting_tracer_candidates = (
    @name(ρq_lcl),
    @name(ρq_icl),
    @name(ρq_rai),
    @name(ρq_sno),
    @name(ρn_lcl),
    @name(ρn_rai),
    @name(ρn_ice),
    @name(ρq_rim),
    @name(ρb_rim),
)
"""
    gs_sedimenting_mass_candidates

Grid-scale `@name`s (relative to `Y.c`) of the sedimenting condensate *mass*
tracers, the subset of `gs_sedimenting_tracer_candidates` whose sedimentation
also transports total water and enthalpy.
"""
const gs_sedimenting_mass_candidates =
    (@name(ρq_lcl), @name(ρq_icl), @name(ρq_rai), @name(ρq_sno))

"""
    suspended_cloud_species
    precipitation_species

Pairs `(χ_name, ρχ_name)` of the specific (subdomain) and density-weighted
(grid-scale, relative to `Y.c`) names of the microphysics species that
second-order turbulent diffusion transports down their own gradients.

`suspended_cloud_species` are cloud liquid and cloud ice, their number
concentrations, and the P3 rime mass and rime volume, which are carried by cloud
ice; every second-order closure diffuses them. `precipitation_species` are
rain, snow, and rain number, which only the LES closures diffuse (see
`ᶜdiffusing_water_phases`).
"""
const suspended_cloud_species = (
    (@name(q_lcl), @name(ρq_lcl)),
    (@name(q_icl), @name(ρq_icl)),
    (@name(n_lcl), @name(ρn_lcl)),
    (@name(n_ice), @name(ρn_ice)),
    (@name(q_rim), @name(ρq_rim)),
    (@name(b_rim), @name(ρb_rim)),
)
const precipitation_species = (
    (@name(q_rai), @name(ρq_rai)),
    (@name(q_sno), @name(ρq_sno)),
    (@name(n_rai), @name(ρn_rai)),
)

"""
    sgs_sedimenting_tracer_candidates

SGS `@name`s (relative to `Y.c.sgsʲs.:(1)`) of every updraft tracer that can
sediment, in the same canonical order as
`gs_sedimenting_tracer_candidates`.
"""
const sgs_sedimenting_tracer_candidates = (
    @name(q_lcl),
    @name(q_icl),
    @name(q_rai),
    @name(q_sno),
    @name(n_lcl),
    @name(n_rai),
)
"""
    sgs_sedimenting_mass_candidates

SGS `@name`s (relative to `Y.c.sgsʲs.:(1)`) of the sedimenting condensate
*mass* tracers, whose sedimentation also transports the updraft `q_tot`.
"""
const sgs_sedimenting_mass_candidates =
    (@name(q_lcl), @name(q_icl), @name(q_rai), @name(q_sno))

"""
    sedimenting_tracer_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c`) of the grid-scale tracers
in `Y` that sediment with a precomputed terminal velocity.

Filters `gs_sedimenting_tracer_candidates` against the fields present in `Y.c`,
so the result adapts to the active microphysics model. See
`sedimentation_velocity_name` for the associated velocities.
"""
sedimenting_tracer_names(Y) =
    unrolled_filter(
        name -> MatrixFields.has_field(Y.c, name),
        gs_sedimenting_tracer_candidates,
    )

"""
    sedimenting_mass_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c`) of the sedimenting
condensate *mass* tracers in `Y`.

Their sedimentation also transports total water and enthalpy, so they couple to
`ρq_tot` and `ρe_tot`; number concentrations and rime quantities do not.
"""
sedimenting_mass_names(Y) =
    unrolled_filter(
        name -> MatrixFields.has_field(Y.c, name),
        gs_sedimenting_mass_candidates,
    )

"""
    sedimenting_sgs_tracer_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c.sgsʲs.:(1)`) of the SGS
tracers in the first updraft that sediment with a precomputed terminal velocity.

Returns `()` when prognostic EDMF is not active. See
`sgs_sedimentation_velocity_name` for the associated velocities.
"""
sedimenting_sgs_tracer_names(Y) =
    _sedimenting_sgs_names(
        Val(hasproperty(Y.c, :sgsʲs)),
        Y,
        sgs_sedimenting_tracer_candidates,
    )

"""
    sedimenting_sgs_mass_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c.sgsʲs.:(1)`) of the
sedimenting SGS condensate *mass* tracers, whose sedimentation couples to the
updraft `q_tot` and `mse`.

Returns `()` when prognostic EDMF is not active.
"""
sedimenting_sgs_mass_names(Y) =
    _sedimenting_sgs_names(
        Val(hasproperty(Y.c, :sgsʲs)),
        Y,
        sgs_sedimenting_mass_candidates,
    )

"""
    _sedimenting_sgs_names(::Val{has_sgs}, Y, candidates)

Filter `candidates` against the fields of the first updraft, dispatching on
whether `Y.c` has an `sgsʲs` field so that the empty case is resolved at compile
time.
"""
_sedimenting_sgs_names(::Val{false}, Y, candidates) = ()
_sedimenting_sgs_names(::Val{true}, Y, candidates) =
    unrolled_filter(
        name -> MatrixFields.has_field(Y.c.sgsʲs.:(1), name),
        candidates,
    )

# ============================================================================
# Condensate phase properties
# ============================================================================

"""
    condensate_phase(ρχ_name_or_χ_name)

Return the thermodynamic phase, `TD.Liquid()` or `TD.Ice()`, of a condensate
mass tracer.

Accepts either the grid-scale name (relative to `Y.c`, e.g. `@name(ρq_rai)`) or
the SGS/specific name (e.g. `@name(q_rai)`). Returns `nothing` for tracers that
are not condensate masses, such as number concentrations.
"""
condensate_phase(name) =
    (name == @name(ρq_lcl) || name == @name(ρq_rai)) ? TD.Liquid() :
    (name == @name(ρq_icl) || name == @name(ρq_sno)) ? TD.Ice() :
    (name == @name(q_lcl) || name == @name(q_rai)) ? TD.Liquid() :
    (name == @name(q_icl) || name == @name(q_sno)) ? TD.Ice() : nothing

"""
    internal_energy_function(phase)

Return the `Thermodynamics` function that computes the specific internal energy
[J/kg] of a condensate with the given phase, `TD.Liquid()` or `TD.Ice()`.
"""
internal_energy_function(::TD.Liquid) = TD.internal_energy_liquid
internal_energy_function(::TD.Ice) = TD.internal_energy_ice

"""
    enthalpy_function(phase)

Return the `Thermodynamics` function that computes the specific enthalpy [J/kg]
of a condensate with the given phase, `TD.Liquid()` or `TD.Ice()`.

Used by the water-enthalpy part of the diffusive
enthalpy flux and of its Jacobian.
"""
enthalpy_function(::TD.Liquid) = TD.enthalpy_liquid
enthalpy_function(::TD.Ice) = TD.enthalpy_ice

"""
    condensate_heat_capacity(phase, thermo_params)

Return the specific heat capacity [J/(kg K)] of a condensate with the given
phase, `TD.Liquid()` or `TD.Ice()`: the temperature derivative of
`enthalpy_function(phase)`.
"""
condensate_heat_capacity(::TD.Liquid, thermo_params) =
    TD.Parameters.cp_l(thermo_params)
condensate_heat_capacity(::TD.Ice, thermo_params) =
    TD.Parameters.cp_i(thermo_params)

"""
    latent_heat_function(phase)

Return the `Thermodynamics` function that computes the latent heat [J/kg] of
the transition from vapor to a condensate with the given phase,
`TD.latent_heat_vapor` for `TD.Liquid()` and `TD.latent_heat_sublim` for
`TD.Ice()`. Divided by `cp_m`, it is the temperature change per unit
condensate mass fraction at fixed enthalpy and `q_tot`.
"""
latent_heat_function(::TD.Liquid) = TD.latent_heat_vapor
latent_heat_function(::TD.Ice) = TD.latent_heat_sublim

"""
    condensate_e_int_offset(phase, params)

Return the reference internal-energy offset `e_int_χ0` of a condensate phase
[J/kg]: `e_int_v0` for liquid and `e_int_i0 + e_int_v0` for ice.

Enters the derivatives of pressure and internal energy with respect to
condensate mass.

# Arguments

  - `phase`: `TD.Liquid()` or `TD.Ice()`.
  - `params`: ClimaAtmos parameter set; also fixes the returned float type.
"""
condensate_e_int_offset(::TD.Liquid, params) = eltype(params)(CAP.e_int_v0(params))
condensate_e_int_offset(::TD.Ice, params) =
    eltype(params)(CAP.e_int_i0(params)) + eltype(params)(CAP.e_int_v0(params))

"""
    condensate_cv_difference(phase, params)

Return the difference between the isobaric specific heat of a condensate phase
and the isochoric specific heat of water vapor, `cp_χ - cv_v` [J/kg/K].

Enters the derivatives of pressure and internal energy with respect to
condensate mass.

# Arguments

  - `phase`: `TD.Liquid()` or `TD.Ice()`.
  - `params`: ClimaAtmos parameter set; also fixes the returned float type.
"""
condensate_cv_difference(::TD.Liquid, params) =
    eltype(params)(CAP.cp_l(params) - CAP.cv_v(params))
condensate_cv_difference(::TD.Ice, params) =
    eltype(params)(CAP.cp_i(params) - CAP.cv_v(params))

# ============================================================================
# Other processes
# ============================================================================

"""
    advected_gs_scalar_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c`) of the active thermodynamic
and mass grid-scale scalars advected implicitly with the grid-mean velocity:
`ρ`, `ρe_tot`, and `ρq_tot` when moisture is active. The sedimenting
microphysics species (`sedimenting_tracer_names`) and `ρtke` are also advected
implicitly with the grid-mean velocity.
"""
advected_gs_scalar_names(Y) = (
    @name(ρ),
    @name(ρe_tot),
    (MatrixFields.has_field(Y.c, @name(ρq_tot)) ? (@name(ρq_tot),) : ())...,
)

"""
    microphysics_tracer_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c`) of the grid-scale water
tracers: `ρq_tot` when moisture is active, followed by all sedimenting tracers.

These take part in the implicit moisture processes: sedimentation, vertical
diffusion, and the SGS mass flux.
"""
microphysics_tracer_names(Y) = (
    (MatrixFields.has_field(Y.c, @name(ρq_tot)) ? (@name(ρq_tot),) : ())...,
    sedimenting_tracer_names(Y)...,
)

"""
    diffused_gs_scalar_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c`) of the grid-scale scalars
that the vertical eddy diffusivity diffuses implicitly: `ρe_tot` plus the water
tracers.

`ρtke` is excluded, because it carries additional dissipation terms and is
treated separately.
"""
diffused_gs_scalar_names(Y) = (@name(ρe_tot), microphysics_tracer_names(Y)...)

"""
    passive_gs_tracer_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c`) of the grid-scale tracers
that are neither `ρq_tot` nor sedimenting microphysics species, e.g. passive
chemistry tracers such as `ρq_gas_A`.

These are diffused with the eddy diffusivity `K_h`, both in the tendencies and
in the implicit Jacobian. The sedimenting species are handled separately: the
`suspended_cloud_species` diffuse down their own specific gradients in
second-order diffusion and take a proportional share of the aggregate water
tendency in fourth-order hyperdiffusion, while the `precipitation_species`
diffuse only under the LES closures.
"""
passive_gs_tracer_names(Y) =
    unrolled_filter(
        name -> !(
            name == @name(ρq_tot) ||
            name in gs_sedimenting_tracer_candidates
        ),
        gs_tracer_names(Y),
    )

"""
    passive_sgs_tracer_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c.sgsʲs.:(1)`) of the SGS
tracers that do not sediment, e.g. passive chemistry tracers such as `q_gas_A`.

Returns `()` when prognostic EDMF is not active, because `sgs_tracer_names` does.
"""
passive_sgs_tracer_names(Y) =
    unrolled_filter(
        name -> isnothing(sgs_sedimentation_velocity_name(name)),
        sgs_tracer_names(Y),
    )

"""
    advected_sgs_scalar_names(Y)

Return a `Tuple` of the `@name`s (relative to `Y.c.sgsʲs.:(1)`) of all SGS
scalars whose vertical advection with the updraft velocity is treated
implicitly: sedimenting tracers, then `q_tot` and `mse`, then passive tracers.

Returns `()` when prognostic EDMF is not active.
"""
advected_sgs_scalar_names(Y) =
    hasproperty(Y.c, :sgsʲs) ?
    (
        sedimenting_sgs_tracer_names(Y)...,
        @name(q_tot),
        @name(mse),
        passive_sgs_tracer_names(Y)...,
    ) : ()

# ============================================================================
# Name lifting to full state names
# ============================================================================

"""
    center_state_name(name)

Lift a `@name` relative to `Y.c`, e.g. `@name(ρq_rai)`, to the corresponding
full state name `@name(c.ρq_rai)`, as used for `FieldMatrix` keys.
"""
center_state_name(name) = MatrixFields.append_internal_name(@name(c), name)

"""
    sgs_state_name(name, ::Val{j} = Val(1))

Lift a `@name` relative to `Y.c.sgsʲs.:(j)`, e.g. `@name(q_rai)`, to the
corresponding full state name `@name(c.sgsʲs.:(j).q_rai)`, as used for
`FieldMatrix` keys. Defaults to `j = 1`.
"""
sgs_state_name(name, ::Val{j} = Val(1)) where {j} =
    MatrixFields.append_internal_name(MatrixFields.FieldName(:c, :sgsʲs, j), name)

"""
    sgs_u₃_name(::Val{j} = Val(1))

Return the full state `FieldName` `@name(f.sgsʲs.:(j).u₃)` for updraft `j`'s
covariant vertical velocity, as used for `FieldMatrix` keys. Defaults to
`j = 1`.
"""
sgs_u₃_name(::Val{j} = Val(1)) where {j} = MatrixFields.FieldName(:f, :sgsʲs, j, :u₃)

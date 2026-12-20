#####
##### Precomputed quantities
#####
import NVTX
import Thermodynamics as TD
import ClimaCore: DataLayouts, Spaces, Fields
import UnrolledUtilities: StaticOneTo, unrolled_foreach, unrolled_map

"""
    saturation_adjustment_tuple(thermo_params, ::TD.ph, p, h, q_tot)

Return `(; T, q_liq, q_ice)` from a pressure-enthalpy saturation adjustment.

This wrapper keeps the SGS subdomain thermodynamics to a single
`TD.saturation_adjustment` call per grid point, and caps the Newton iteration at
`maxiter = 4`. The `TD.ρe` counterpart used for the grid mean lives in
`precomputed_quantities.jl`.

# Arguments

  - `thermo_params`: Thermodynamics parameter set.
  - `p`: Air pressure [Pa].
  - `h`: Specific enthalpy [J/kg].
  - `q_tot`: Total water specific humidity [kg/kg].
"""
function saturation_adjustment_tuple(thermo_params, ::TD.ph, p, h, q_tot)
    sa_result = TD.saturation_adjustment(
        thermo_params,
        TD.ph(),
        p,
        h,
        q_tot;
        maxiter = 4,
    )
    return (; T = sa_result.T, q_liq = sa_result.q_liq, q_ice = sa_result.q_ice)
end

"""
    env_thermo_state(
        microphysics_model, c, h_tot, K, Φ, p, turbconv_model, thermo_params, T_min_sgs,
    )

Return the thermodynamic state of the EDMFX environment at one point,
`(; T, q_tot_nonneg, q_liq, q_ice)`, from the grid-mean state `c` (a point of
`Y.c`, including the drafts `c.sgsʲs`), the grid-mean total specific enthalpy
`h_tot` and kinetic energy `K`, and the geopotential `Φ`. The environment values
are the grid mean minus the drafts (`specific_env_value`, `specific_env_mse`).

  - `NonEquilibriumMicrophysics1M`/`2M`: the condensate is the environment cloud
    plus precipitating species, `q_tot` is clamped to at least the condensate, and
    `T` follows from the environment enthalpy, floored at `T_min_sgs`; `p` is unused.
  - Other models, such as `EquilibriumMicrophysics0M`: `q_tot` is clamped to be
    non-negative, and `T` and the phase partition come from a pressure-enthalpy
    saturation adjustment at the grid-mean pressure `p`.
"""
@inline function env_thermo_state(
    ::Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M},
    c, h_tot, K, Φ, p, turbconv_model, thermo_params, T_min_sgs,
)
    ρa⁰_val = ρa⁰(c.ρ, c.sgsʲs, turbconv_model)
    weight⁰ = sgs_weight_function(ρa⁰_val / c.ρ, turbconv_model.a_half)
    χ⁰(name) = specific_env_value(
        name, MatrixFields.get_field(c, get_ρχ_name(name)), c.ρ, c.sgsʲs, ρa⁰_val,
        weight⁰,
    )
    q_liq = max(0, χ⁰(@name(q_lcl))) + max(0, χ⁰(@name(q_rai)))
    q_ice = max(0, χ⁰(@name(q_icl))) + max(0, χ⁰(@name(q_sno)))
    # Clamp q_tot ≥ q_cond to ensure non-negative vapor (q_vap = q_tot - q_cond)
    q_tot_nonneg = max(q_liq + q_ice, χ⁰(@name(q_tot)))
    h = specific_env_mse(c.ρ, c.sgsʲs, h_tot, K, ρa⁰_val, weight⁰) - Φ
    T = max(
        T_min_sgs,
        TD.air_temperature(thermo_params, TD.ph(), h, q_tot_nonneg, q_liq, q_ice),
    )
    return (; T, q_tot_nonneg, q_liq, q_ice)
end
@inline function env_thermo_state(
    _, c, h_tot, K, Φ, p, turbconv_model, thermo_params, T_min_sgs,
)
    ρa⁰_val = ρa⁰(c.ρ, c.sgsʲs, turbconv_model)
    q_tot = specific_env_value(
        @name(q_tot), c.ρq_tot, c.ρ, c.sgsʲs, ρa⁰_val, turbconv_model,
    )
    q_tot_nonneg = max(0, q_tot)
    h = specific_env_mse(c.ρ, c.sgsʲs, h_tot, K, ρa⁰_val, turbconv_model) - Φ
    (; T, q_liq, q_ice) =
        saturation_adjustment_tuple(thermo_params, TD.ph(), p, h, q_tot_nonneg)
    return (; T, q_tot_nonneg, q_liq, q_ice)
end

# Components of a thermodynamic state, for broadcasts over lazy states, where
# `@.` does not broadcast property access.
@inline thermo_q_tot_nonneg(state) = state.q_tot_nonneg
@inline thermo_q_liq(state) = state.q_liq
@inline thermo_q_ice(state) = state.q_ice

"""
    ᶜenv_thermo_fields(Y, p)

Return the precomputed EDMFX environment temperature and specific humidities,
`(; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰)`, which `set_environment_column!` sets
from `Y` and the grid-mean `ᶜh_tot`, `ᶜK`, and `ᶜp` (`env_thermo_state`).
Requires `PrognosticEDMFX`.
"""
function ᶜenv_thermo_fields(Y, p)
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = p.precomputed
    return (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰)
end

"""
    set_environment_column!(
        environment, Yc, Yf, ᶜΦ, ᶜK, ᶜh_tot, ᶜp,
        microphysics_model, turbconv_model, thermo_params, T_min_sgs,
    )

Column body of the EDMFX environment quantities, which writes into the column
fields `environment = (ᶜu⁰, ᶜK⁰, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰)`: the
environment velocity and kinetic energy, from its vertical velocity (a loop
temporary), and the environment thermodynamic state (`env_thermo_state`), from
the grid-mean `ᶜh_tot`, `ᶜK`, and `ᶜp`. Runs inside fused column loops, so it is
inlined.
"""
@inline function set_environment_column!(
    environment, Yc, Yf, ᶜΦ, ᶜK, ᶜh_tot, ᶜp,
    microphysics_model, turbconv_model, thermo_params, T_min_sgs,
)
    (ᶜu⁰, ᶜK⁰, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = environment
    ᶠu₃⁰ = Base.materialize(ᶠsgs_u₃(u₃⁰, Yc, Yf, turbconv_model))
    set_center_velocity_quantities!(ᶜu⁰, ᶜK⁰, ᶠu₃⁰, Yc.uₕ)
    ᶜstate⁰ = @. env_thermo_state(
        microphysics_model, Yc, ᶜh_tot, ᶜK, ᶜΦ, ᶜp, turbconv_model, thermo_params,
        T_min_sgs,
    )
    @. ᶜT⁰ = ᶜstate⁰.T
    @. ᶜq_tot_nonneg⁰ = ᶜstate⁰.q_tot_nonneg
    @. ᶜq_liq⁰ = ᶜstate⁰.q_liq
    @. ᶜq_ice⁰ = ᶜstate⁰.q_ice
    return nothing
end

"""
    set_prognostic_edmf_precomputed_quantities_environment!(Y, p)

Update the EDMFX environment velocity and kinetic energy (`ᶜu⁰`, `ᶜK⁰`) and
thermodynamic state (`ᶜT⁰`, `ᶜq_tot_nonneg⁰`, `ᶜq_liq⁰`, `ᶜq_ice⁰`) in one
column loop (`set_environment_column!`). Returns `nothing`.
"""
NVTX.@annotate function set_prognostic_edmf_precomputed_quantities_environment!(
    Y,
    p,
)
    pc = p.precomputed
    (; microphysics_model, turbconv_model) = p.atmos
    thermo_params = CAP.thermodynamics_params(p.params)
    T_min_sgs = CAP.T_min_sgs(p.params)
    environment =
        (pc.ᶜu⁰, pc.ᶜK⁰, pc.ᶜT⁰, pc.ᶜq_tot_nonneg⁰, pc.ᶜq_liq⁰, pc.ᶜq_ice⁰)
    DataLayouts.foreach_column(
        environment, Y.c, Y.f, p.core.ᶜΦ, pc.ᶜK, pc.ᶜh_tot, pc.ᶜp,
    ) do environment, Yc, Yf, ᶜΦ, ᶜK, ᶜh_tot, ᶜp
        set_environment_column!(
            environment, Yc, Yf, ᶜΦ, ᶜK, ᶜh_tot, ᶜp,
            microphysics_model, turbconv_model, thermo_params, T_min_sgs,
        )
    end
    return nothing
end

"""
    draft_thermo_state(microphysics_model, sgsʲ, Φ, p, thermo_params, T_min_sgs)

Return the thermodynamic state of an EDMFX draft at one point,
`(; T, q_tot_nonneg, q_liq, q_ice, ρ)`, from its prognostic variables `sgsʲ` (a
point of `Y.c.sgsʲs.:(j)`), the geopotential `Φ`, and the grid-mean pressure `p`,
at which the draft density is diagnosed.

  - `NonEquilibriumMicrophysics1M`/`2M`: the condensate is the draft cloud plus
    precipitating species, `q_tot` is clamped to at least the condensate, and `T`
    follows from the enthalpy `mse - Φ`, floored at `T_min_sgs`.
  - Other models, such as `EquilibriumMicrophysics0M`: `q_tot` is clamped to be
    non-negative, and `T` and the phase partition come from a pressure-enthalpy
    saturation adjustment.
"""
@inline function draft_thermo_state(
    ::Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M},
    sgsʲ, Φ, p, thermo_params, T_min_sgs,
)
    q_liq = max(0, sgsʲ.q_lcl) + max(0, sgsʲ.q_rai)
    q_ice = max(0, sgsʲ.q_icl) + max(0, sgsʲ.q_sno)
    # Clamp q_tot ≥ q_cond to keep q_vap = q_tot - q_cond non-negative.
    q_tot_nonneg = max(q_liq + q_ice, sgsʲ.q_tot)
    T = max(
        T_min_sgs,
        TD.air_temperature(
            thermo_params, TD.ph(), sgsʲ.mse - Φ, q_tot_nonneg, q_liq, q_ice,
        ),
    )
    ρ = TD.air_density(thermo_params, T, p, q_tot_nonneg, q_liq, q_ice)
    return (; T, q_tot_nonneg, q_liq, q_ice, ρ)
end
@inline function draft_thermo_state(_, sgsʲ, Φ, p, thermo_params, T_min_sgs)
    q_tot_nonneg = max(0, sgsʲ.q_tot)
    (; T, q_liq, q_ice) = saturation_adjustment_tuple(
        thermo_params, TD.ph(), p, sgsʲ.mse - Φ, q_tot_nonneg,
    )
    ρ = TD.air_density(thermo_params, T, p, q_tot_nonneg, q_liq, q_ice)
    return (; T, q_tot_nonneg, q_liq, q_ice, ρ)
end

"""
    set_draft_temperature_and_density!(
        ᶜTʲ, ᶜρʲ, ᶜsgsʲ, ᶜΦ, ᶜp, microphysics_model, thermo_params, T_min_sgs,
    )

Column body that writes the temperature and density of an EDMFX draft
(`draft_thermo_state`), evaluated once per point.
"""
@inline function set_draft_temperature_and_density!(
    ᶜTʲ,
    ᶜρʲ,
    ᶜsgsʲ,
    ᶜΦ,
    ᶜp,
    ::Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M},
    thermo_params,
    T_min_sgs,
)
    ᶜq_liq = @. lazy(max(0, ᶜsgsʲ.q_lcl) + max(0, ᶜsgsʲ.q_rai))
    ᶜq_ice = @. lazy(max(0, ᶜsgsʲ.q_icl) + max(0, ᶜsgsʲ.q_sno))
    ᶜq_tot_nonneg = @. lazy(max(ᶜq_liq + ᶜq_ice, ᶜsgsʲ.q_tot))
    @. ᶜTʲ = max(
        T_min_sgs,
        TD.air_temperature(
            thermo_params, TD.ph(), ᶜsgsʲ.mse - ᶜΦ,
            ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice,
        ),
    )
    @. ᶜρʲ = TD.air_density(
        thermo_params, ᶜTʲ, ᶜp, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice,
    )
    return nothing
end
@inline function set_draft_temperature_and_density!(
    ᶜTʲ, ᶜρʲ, ᶜsgsʲ, ᶜΦ, ᶜp, microphysics_model, thermo_params, T_min_sgs,
)
    ᶜstateʲ = @. draft_thermo_state(
        microphysics_model, ᶜsgsʲ, ᶜΦ, ᶜp, thermo_params, T_min_sgs,
    )
    @. ᶜTʲ = ᶜstateʲ.T
    @. ᶜρʲ = ᶜstateʲ.ρ
    return nothing
end

"""
    draft_thermo_state_function(p)

Return `draft_thermo_state` as a function `(sgsʲ, Φ, p_gm) -> state` of the draft
prognostic variables, the geopotential, and the grid-mean pressure, with the
microphysics model and the parameters of `p`. Fused loops capture it and evaluate
the draft state from their own inputs.
"""
function draft_thermo_state_function(p)
    microphysics_model = p.atmos.microphysics_model
    thermo_params = CAP.thermodynamics_params(p.params)
    T_min_sgs = CAP.T_min_sgs(p.params)
    return @inline (sgsʲ, Φ, p_gm) -> draft_thermo_state(
        microphysics_model, sgsʲ, Φ, p_gm, thermo_params, T_min_sgs,
    )
end

"""
    ᶜdraft_thermo_state(Y, p, j)

Return a lazy center field of the thermodynamic state of EDMFX draft `j`
(`draft_thermo_state`), from `Y.c.sgsʲs.:(j)` and the precomputed grid-mean `ᶜp`.
"""
function ᶜdraft_thermo_state(Y, p, j)
    draft_state = draft_thermo_state_function(p)
    ᶜsgsʲ = Y.c.sgsʲs.:($j)
    return @. lazy(draft_state(ᶜsgsʲ, p.core.ᶜΦ, p.precomputed.ᶜp))
end

"""
    ᶜdraft_thermo_states(Y, p)

Return a lazy center field of the thermodynamic states of all EDMFX drafts, a
tuple over the drafts of `draft_thermo_state` at each point, from `Y.c.sgsʲs` and
the precomputed grid-mean `ᶜp`.
"""
function ᶜdraft_thermo_states(Y, p)
    draft_state = draft_thermo_state_function(p)
    draft_states(sgsʲs, Φ, p_gm) = map(sgsʲ -> draft_state(sgsʲ, Φ, p_gm), sgsʲs)
    return @. lazy(draft_states(Y.c.sgsʲs, p.core.ᶜΦ, p.precomputed.ᶜp))
end

"""
    ᶜdraft_thermo_fields(Y, p, j)

Return the temperature and specific humidities of EDMFX draft `j`,
`(; ᶜTʲ, ᶜq_tot_nonnegʲ, ᶜq_liqʲ, ᶜq_iceʲ)`: the cached `ᶜTʲs`, and lazy center
fields of the humidities, evaluated pointwise (`ᶜdraft_thermo_state`). The draft
temperature and density stay cached (`ᶜTʲs`, `ᶜρʲs`): their readers run in the
heaviest kernels.
"""
function ᶜdraft_thermo_fields(Y, p, j)
    ᶜstateʲ = ᶜdraft_thermo_state(Y, p, j)
    return (;
        ᶜTʲ = p.precomputed.ᶜTʲs.:($j),
        ᶜq_tot_nonnegʲ = (@. lazy(thermo_q_tot_nonneg(ᶜstateʲ))),
        ᶜq_liqʲ = (@. lazy(thermo_q_liq(ᶜstateʲ))),
        ᶜq_iceʲ = (@. lazy(thermo_q_ice(ᶜstateʲ))),
    )
end

"""
    ᶜdraft_thermo_tuples(Y, p)

Return `(; ᶜTʲs, ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs)`, each a tuple over the
EDMFX drafts of the lazy fields of `ᶜdraft_thermo_fields`, so that `ᶜTʲs.:(j)`
selects draft `j` as for a field of tuples. Fused loops instead evaluate the
draft state from their own inputs (`draft_thermo_state_function`).
"""
function ᶜdraft_thermo_tuples(Y, p)
    n_val = Val(n_mass_flux_subdomains(p.atmos.turbconv_model))
    drafts = ntuple(j -> ᶜdraft_thermo_fields(Y, p, j), n_val)
    return (;
        ᶜTʲs = map(draft -> draft.ᶜTʲ, drafts),
        ᶜq_tot_nonnegʲs = map(draft -> draft.ᶜq_tot_nonnegʲ, drafts),
        ᶜq_liqʲs = map(draft -> draft.ᶜq_liqʲ, drafts),
        ᶜq_iceʲs = map(draft -> draft.ᶜq_iceʲ, drafts),
    )
end

"""
    ᶜdraft_velocity(ᶜuₕ, ᶠu₃ʲ)

Return a lazy center field of the velocity of an EDMFX draft, the horizontal
velocity `ᶜuₕ` plus the interpolated draft vertical velocity `ᶠu₃ʲ`. The
arguments are fields, or their columns inside column loops.
"""
@inline ᶜdraft_velocity(ᶜuₕ, ᶠu₃ʲ) = @. lazy(C123(ᶜuₕ) + ᶜinterp(C123(ᶠu₃ʲ)))

"""
    ᶜdraft_velocities(Y, p)

Return a tuple over the EDMFX drafts of lazy center fields of their velocities
(`ᶜdraft_velocity`), so that `ᶜuʲs.:(j)` selects draft `j` as for a field of
tuples. The horizontal operators of `horizontal_advection_tendency!` and
`prep_hyperdiffusion_tendency!` read them from `p.scratch.ᶜtemp_C123s`
(`set_draft_velocities!`).
"""
@inline function ᶜdraft_velocities(Y, p)
    n = n_mass_flux_subdomains(p.atmos.turbconv_model)
    return unrolled_map(StaticOneTo(n)) do j
        @inline
        ᶜdraft_velocity(Y.c.uₕ, Y.f.sgsʲs.:($j).u₃)
    end
end

"""
    set_draft_velocities!(ᶜuʲs, Y, p)

Evaluate the draft velocities (`ᶜdraft_velocities`) into the field of tuples
`ᶜuʲs`, for readers that apply horizontal operators to them. Returns `ᶜuʲs`.
"""
function set_draft_velocities!(ᶜuʲs, Y, p)
    MatrixFields.unrolled_foreach(
        StaticOneTo(n_mass_flux_subdomains(p.atmos.turbconv_model)),
    ) do j
        @inline
        ᶜuʲs.:($j) .= ᶜdraft_velocity(Y.c.uₕ, Y.f.sgsʲs.:($j).u₃)
    end
    return ᶜuʲs
end

"""
    ᶜenv_velocity(Y, p)

Return the precomputed EDMFX environment velocity `ᶜu⁰`, the horizontal velocity
plus the interpolated environment vertical velocity (`set_environment_column!`).
Requires `PrognosticEDMFX`.
"""
ᶜenv_velocity(Y, p) = p.precomputed.ᶜu⁰

"""
    set_prognostic_edmf_nonequilibrium_quantities!(Y, p)

Update, for `PrognosticEDMFX` with `NonEquilibriumMicrophysics1M`/`2M`, the
impenetrable boundary velocities, grid-mean velocity and thermodynamic
quantities, draft temperatures `ᶜTʲs` and densities `ᶜρʲs`, and environment
quantities in one column loop. Writes the same `p.precomputed` fields, with the
same values, as the grid-mean loop of `set_implicit_precomputed_quantities_core!`,
`set_prognostic_edmf_precomputed_quantities_draft!`, and
`set_prognostic_edmf_precomputed_quantities_environment!`. Returns `nothing`.
"""
NVTX.@annotate function set_prognostic_edmf_nonequilibrium_quantities!(Y, p)
    (; turbconv_model, prescribed_flow) = p.atmos
    thermo_params = CAP.thermodynamics_params(p.params)
    T_min_sgs = CAP.T_min_sgs(p.params)
    pc = p.precomputed
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠg³³ = g³³_field(axes(Y.f))
    # (outputs in containers: a loop over more than 31 arguments would not infer)
    grid_mean = (
        pc.ᶜu, pc.ᶠu³, pc.ᶜK, pc.ᶜT, pc.ᶜq_tot_nonneg, pc.ᶜq_liq, pc.ᶜq_ice,
        pc.ᶜh_tot, pc.ᶜp,
    )
    drafts = unrolled_map(StaticOneTo(n_mass_flux_subdomains(turbconv_model))) do j
        @inline
        (pc.ᶜTʲs.:($j), pc.ᶜρʲs.:($j), Y.c.sgsʲs.:($j))
    end
    environment =
        (pc.ᶜu⁰, pc.ᶜK⁰, pc.ᶜT⁰, pc.ᶜq_tot_nonneg⁰, pc.ᶜq_liq⁰, pc.ᶜq_ice⁰)
    mm = p.atmos.microphysics_model
    DataLayouts.foreach_column(
        grid_mean, drafts, environment, Y.c, Y.f, ᶜJ, ᶠg³³, p.core.ᶜΦ,
    ) do grid_mean, drafts, environment, Yc, Yf, ᶜJ, ᶠg³³, ᶜΦ
        ᶠu₃, ᶠuₕ³ = set_impenetrable_column_velocities!(
            Yf, Yc, ᶜJ, ᶠg³³, prescribed_flow, turbconv_model,
        )
        set_grid_mean_column!(
            grid_mean..., Yc, ᶠu₃, ᶠuₕ³, ᶜΦ, mm, thermo_params, T_min_sgs,
        )
        (_, _, ᶜK, _, _, _, _, ᶜh_tot, ᶜp) = grid_mean
        for (ᶜTʲ, ᶜρʲ, ᶜsgsʲ) in drafts
            set_draft_temperature_and_density!(
                ᶜTʲ, ᶜρʲ, ᶜsgsʲ, ᶜΦ, ᶜp, mm, thermo_params, T_min_sgs,
            )
        end
        set_environment_column!(
            environment, Yc, Yf, ᶜΦ, ᶜK, ᶜh_tot, ᶜp,
            mm, turbconv_model, thermo_params, T_min_sgs,
        )
    end
    return nothing
end

"""
    set_prognostic_edmf_precomputed_quantities_draft!(Y, p)

Set the temperature `ᶜTʲs` and density `ᶜρʲs` of each EDMFX draft from its
prognostic variables and the grid-mean pressure `ᶜp`
(`set_draft_temperature_and_density!`). The other draft quantities are not
stored: their readers evaluate them from `Y` (`ᶜdraft_thermo_fields`,
`ᶜdraft_velocity`). Returns `nothing`.
"""
NVTX.@annotate function set_prognostic_edmf_precomputed_quantities_draft!(Y, p)
    (; ᶜTʲs, ᶜρʲs, ᶜp) = p.precomputed
    mm = p.atmos.microphysics_model
    thermo_params = CAP.thermodynamics_params(p.params)
    T_min_sgs = CAP.T_min_sgs(p.params)
    drafts = unrolled_map(StaticOneTo(n_mass_flux_subdomains(p.atmos.turbconv_model))) do j
        @inline
        (ᶜTʲs.:($j), ᶜρʲs.:($j), Y.c.sgsʲs.:($j))
    end
    DataLayouts.foreach_column(drafts, p.core.ᶜΦ, ᶜp) do drafts, ᶜΦ, ᶜp
        for (ᶜTʲ, ᶜρʲ, ᶜsgsʲ) in drafts
            set_draft_temperature_and_density!(
                ᶜTʲ, ᶜρʲ, ᶜsgsʲ, ᶜΦ, ᶜp, mm, thermo_params, T_min_sgs,
            )
        end
    end
    return nothing
end

"""
    updraft_reference_density_excess(
        thermo_params, f_ev, cf⁰, T⁰, p, q_tot⁰, q_liq⁰, q_ice⁰, q_lcl⁰, q_icl⁰,
    )

Excess [kg/m³] of the clear-air reference density over the density of the
environment mean state `(T⁰, p, q_tot⁰, q_liq⁰, q_ice⁰)`, with the environment
cloud fraction `cf⁰` and cloud condensate `q_lcl⁰`, `q_icl⁰` (`q_liq⁰` and
`q_ice⁰` include rain and snow).

The environment mean holds the latent heat of its cloud condensate, which
resides in the cloudy part of the environment. At the same liquid-ice
temperature and total water, the clear part is cooler by
`(L_v q_lcl⁰ + L_s q_icl⁰) / c_pm` and holds no cloud condensate. The reference
blends the clear part with the environment mean by the clear fraction, weighted
by `f_ev`, and so removes the fraction `f = f_ev (1 − cf⁰)` of the condensate
and its latent heat at fixed pressure and total water:

    T → T⁰ − f (L_v(T⁰) q_lcl⁰ + L_s(T⁰) q_icl⁰) / c_pm,
    q_liq → q_liq⁰ − f q_lcl⁰,    q_ice → q_ice⁰ − f q_icl⁰.

`c_pm` is the moist isobaric specific heat of the environment mean. The excess
vanishes for a clear (`q_lcl⁰ = q_icl⁰ = 0`) or overcast (`cf⁰ = 1`)
environment and for `f_ev = 0`. Removing the condensate with its latent heat
cools the air, which raises its density more than the larger gas constant of
the added vapor lowers it, so the excess is positive otherwise, by about 0.7%
of the density per g/kg of liquid removed.
"""
@inline function updraft_reference_density_excess(
    thermo_params, f_ev, cf⁰, T⁰, p, q_tot⁰, q_liq⁰, q_ice⁰, q_lcl⁰, q_icl⁰,
)
    f = f_ev * (1 - clamp(cf⁰, 0, 1))
    q_l = f * max(0, q_lcl⁰)
    q_i = f * max(0, q_icl⁰)
    T_ref =
        T⁰ -
        (
            TD.latent_heat_vapor(thermo_params, T⁰) * q_l +
            TD.latent_heat_sublim(thermo_params, T⁰) * q_i
        ) / TD.cp_m(thermo_params, q_tot⁰, q_liq⁰, q_ice⁰)
    ρ_ref = TD.air_density(
        thermo_params, T_ref, p, q_tot⁰, max(0, q_liq⁰ - q_l), max(0, q_ice⁰ - q_i),
    )
    return ρ_ref - TD.air_density(thermo_params, T⁰, p, q_tot⁰, q_liq⁰, q_ice⁰)
end

"""
    uses_clear_env_buoyancy_reference(p)

Whether the updraft buoyancy is referenced to the clear-air density
(`updraft_reference_density_excess` in `set_prognostic_edmf_draft_closures!`):
`edmf_buoyancy_clear_env_weight > 0` under `PrognosticEDMFX` with 1M
microphysics. Other microphysics schemes ignore the weight.
"""
uses_clear_env_buoyancy_reference(p) =
    CAP.edmf_buoyancy_clear_env_weight(p.params) > 0 &&
    p.atmos.turbconv_model isa PrognosticEDMFX &&
    p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M

"""
    set_prognostic_edmf_precomputed_quantities_explicit_closures!(Y, p, t)

Update the precomputed quantities of the `PrognosticEDMFX` explicit closures.
Returns `nothing`.

Mutates in `p.precomputed` the squared norm of the vertical shear of the horizontal wind
`ᶜstrain_rate_norm` [1/s²], set by `set_strain_rate_norm!` and read by the covariance
closure. Via `set_edmfx_surface_conditions!`, it also mutates the surface TKE flux
`ρtke_flux` and the per-updraft surface payload at level 1. The draft closures, which read
the environment cloud fraction, follow the cloud-fraction update
(`set_prognostic_edmf_draft_closures!`).

Reads `ᶠu³` from `p.precomputed` and `ustar` from
`p.precomputed.sfc_conditions`, so it must run after
`set_prognostic_edmf_precomputed_quantities_draft!` and `..._environment!`.
"""
NVTX.@annotate function set_prognostic_edmf_precomputed_quantities_explicit_closures!(
    Y,
    p,
    t,
)
    set_strain_rate_norm!(Y, p)

    # Surface TKE flux and surface BC payload per updraft at level 1 (capped
    # mass flux + buoyant-air mse/q_tot values).
    set_edmfx_surface_conditions!(Y, p)

    return nothing
end

@inline _gp_updraft_cloud_condensate(
    ᶜsgsʲ,
    _,
    ::NonEquilibriumMicrophysics,
) = @inline @. lazy(
    max(zero(ᶜsgsʲ.q_lcl), ᶜsgsʲ.q_lcl) + max(zero(ᶜsgsʲ.q_icl), ᶜsgsʲ.q_icl),
)
@inline _gp_updraft_cloud_condensate(
    _,
    ᶜstateʲ,
    ::EquilibriumMicrophysics0M,
) = @inline @. lazy(
    max(zero(ᶜstateʲ.q_liq), ᶜstateʲ.q_liq) +
    max(zero(ᶜstateʲ.q_ice), ᶜstateʲ.q_ice),
)
@inline _gp_updraft_cloud_condensate(_, ᶜstateʲ, ::AbstractMicrophysicsModel) =
    @. lazy(zero(ᶜstateʲ.q_liq))

# Fused column kernel for `set_prognostic_edmf_draft_closures!`, isolated behind
# a function barrier so `ᶜcloud_fraction⁰` (a `Field` or `()`) specializes cleanly.
function _launch_prognostic_edmf_draft_closures!(
    drafts, Y, ᶜz, z_sfc, ᶜp, ᶜlg, ᶜgradᵥ_ᶠΦ, ᶜΦ, ᶜT⁰, ᶜq_tot_nonneg⁰,
    ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶜρ_ref_excess, ᶜcloud_fraction⁰,
    thermo_params, turbconv_params, turbconv_model, microphysics_model,
    draft_state, entr_model, detr_model, f_ev, H_sup, use_org_entr,
    scale_height, a_min, a_max, c_R, R_max, zero_FT,
)
    DataLayouts.foreach_column(
        drafts, Y.c, ᶜz, z_sfc, ᶜp, ᶜlg, ᶜgradᵥ_ᶠΦ, ᶜΦ, ᶜT⁰, ᶜq_tot_nonneg⁰,
        ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶜρ_ref_excess, ᶜcloud_fraction⁰,
    ) do drafts, Yc, ᶜz, z_sfc, ᶜp, ᶜlg, ᶜgradᵥ_ᶠΦ, ᶜΦ, ᶜT⁰, ᶜq_tot_nonneg⁰,
    ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶜρ_ref_excess, ᶜcloud_fraction⁰
        ᶜtke = @. lazy(specific(Yc.ρtke, Yc.ρ))
        if !(ᶜcloud_fraction⁰ isa Tuple{})
            ᶜρa⁰ = @. lazy(ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model))
            ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), Yc, ᶜρa⁰, turbconv_model)
            ᶜq_icl⁰ = ᶜspecific_env_value(@name(q_icl), Yc, ᶜρa⁰, turbconv_model)
            if H_sup > zero_FT
                ᶜf_ev = @. lazy(f_ev * gaussian_height_taper(ᶜz, z_sfc, H_sup))
                @. ᶜρ_ref_excess = updraft_reference_density_excess(
                    thermo_params, ᶜf_ev, ᶜcloud_fraction⁰, ᶜT⁰, ᶜp,
                    ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜq_lcl⁰, ᶜq_icl⁰,
                )
            else
                @. ᶜρ_ref_excess = updraft_reference_density_excess(
                    thermo_params, f_ev, ᶜcloud_fraction⁰, ᶜT⁰, ᶜp,
                    ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜq_lcl⁰, ᶜq_icl⁰,
                )
            end
        else
            @. ᶜρ_ref_excess = zero_FT
        end
        for (
                ᶜentr_vel_scaleʲ,
                ᶜentr_nonvel_rateʲ,
                ᶜturb_entrʲ,
                ᶜdetr_buoy_scaleʲ,
                ᶜdetr_nonbuoy_rateʲ,
                ᶜρ_diffʲ,
                ᶜsgsʲ,
                ᶠu₃ʲ,
                ᶜρʲ,
                ᶜTʲ,
            ) in drafts

            # The draft state, which the relative humidities below read
            ᶜstateʲ = @. draft_state(ᶜsgsʲ, ᶜΦ, ᶜp)
            ᶜaʲ = @. draft_area(ᶜsgsʲ.ρa, ᶜρʲ)
            ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, ᶠu₃ʲ)
            ᶜwʲ = @. get_physical_w(ᶜuʲ, ᶜlg)
            ᶜbuoyʲ = @. vertical_buoyancy_acceleration(
                Yc.ρ + ᶜρ_ref_excess, ᶜρʲ, ᶜgradᵥ_ᶠΦ, ᶜlg,
            )
            ᶜRʲ = @. plume_radius(scale_height, ᶜaʲ, a_min, a_max, ᶜz, z_sfc, c_R, R_max)
            if !(ᶜdetr_buoy_scaleʲ isa Tuple{})
                ᶜq_condʲ = _gp_updraft_cloud_condensate(
                    ᶜsgsʲ, ᶜstateʲ, microphysics_model,
                )
                ᶜgp_out = @. gp_entr_detr_closures(
                    thermo_params,
                    turbconv_params,
                    ᶜz,
                    z_sfc,
                    ᶜp,
                    Yc.ρ,
                    ᶜaʲ,
                    ᶜwʲ,
                    TD.relative_humidity(
                        thermo_params,
                        ᶜTʲ,
                        ᶜp,
                        ᶜstateʲ.q_tot_nonneg,
                        ᶜstateʲ.q_liq,
                        ᶜstateʲ.q_ice,
                    ),
                    ᶜbuoyʲ,
                    zero_FT,
                    entrainment_environment_relative_humidity(
                        thermo_params,
                        turbconv_params,
                        ᶜT⁰,
                        ᶜp,
                        ᶜq_tot_nonneg⁰,
                        ᶜq_liq⁰,
                        ᶜq_ice⁰,
                        ᶜstateʲ.q_liq,
                        ᶜstateʲ.q_ice,
                    ),
                    zero_FT,
                    max(ᶜtke, 0),
                    ᶜq_condʲ,
                    ᶜstateʲ.q_tot_nonneg,
                    entr_model,
                    detr_model,
                )
                @. ᶜentr_vel_scaleʲ = first(ᶜgp_out)
                @. ᶜdetr_buoy_scaleʲ = getindex(ᶜgp_out, 2)
                @. ᶜdetr_nonbuoy_rateʲ = getindex(ᶜgp_out, 3)
            else
                @. ᶜentr_vel_scaleʲ = entrainment_velocity_scale(
                    thermo_params,
                    turbconv_params,
                    ᶜz,
                    z_sfc,
                    ᶜp,
                    Yc.ρ,
                    ᶜaʲ,
                    ᶜwʲ,
                    TD.relative_humidity(
                        thermo_params,
                        ᶜTʲ,
                        ᶜp,
                        ᶜstateʲ.q_tot_nonneg,
                        ᶜstateʲ.q_liq,
                        ᶜstateʲ.q_ice,
                    ),
                    ᶜbuoyʲ,
                    zero_FT,
                    entrainment_environment_relative_humidity(
                        thermo_params,
                        turbconv_params,
                        ᶜT⁰,
                        ᶜp,
                        ᶜq_tot_nonneg⁰,
                        ᶜq_liq⁰,
                        ᶜq_ice⁰,
                        ᶜstateʲ.q_liq,
                        ᶜstateʲ.q_ice,
                    ),
                    zero_FT,
                    max(ᶜtke, 0),
                    entr_model,
                )
            end
            @. ᶜentr_nonvel_rateʲ = entrainment_nonvel_rate(
                turbconv_params,
                ᶜaʲ,
                ᶜwʲ,
                ᶜbuoyʲ,
                zero_FT,
                zero_FT,
                entr_model,
            )
            if use_org_entr
                ᶜw⁰ = @. get_physical_w(ᶜu⁰, ᶜlg)
                ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model)
                ᶜq_condʲ = _gp_updraft_cloud_condensate(
                    ᶜsgsʲ, ᶜstateʲ, microphysics_model,
                )
                @. ᶜentr_nonvel_rateʲ += organized_entrainment_rate(
                    turbconv_params,
                    ᶜaʲ,
                    ᶜsgsʲ.ρa,
                    Yc.ρ,
                    ᶜρa⁰,
                    ᶜwʲ,
                    ᶜw⁰,
                    ᶜq_condʲ,
                    ᶜbuoyʲ,
                    ᶜRʲ,
                )
            end
            @. ᶜturb_entrʲ = turbulent_entrainment(
                turbconv_params,
                ᶜaʲ,
                ᶜz,
                z_sfc,
                ᶜtke,
                ᶜRʲ,
            )

            @. ᶜρ_diffʲ = (ᶜρʲ - Yc.ρ - ᶜρ_ref_excess) / ᶜρʲ
        end
    end
    return nothing
end

"""
    set_prognostic_edmf_draft_closures!(Y, p)

In one fused column loop, write the excess `ᶜρ_ref_excess` [kg/m³] of the
updraft buoyancy reference density over the grid mean
(`updraft_reference_density_excess`, zero when
`!uses_clear_env_buoyancy_reference(p)`), the entrainment velocity scale
`ᶜentr_vel_scaleʲs` (`1/m`, multiplying a velocity to give a rate), the
non-velocity entrainment rate `ᶜentr_nonvel_rateʲs` [1/s], the turbulent
entrainment rate `ᶜturb_entrʲs` [1/s], and the relative density excess
`ᶜρ_diffʲs = (ρʲ − ρ − Δρ) / ρʲ` [-] of each draft, with the buoyancy taken
against `ρ + Δρ` (`Δρ` = `ᶜρ_ref_excess`). Returns `nothing`.

The reference density reads the environment cloud fraction, so this must run
after `set_covariance_cache_and_cloud_fraction!`, which keeps the inputs at the
current state and restarts reproducible. The total entrainment rate is computed
in each substep by `compute_entrainment` from `ᶜentr_vel_scaleʲs` and the
current updraft velocity. The environment velocity is passed to the coefficient
model as `w⁰ = 0`; see the comment at the call site for why. When
`edmf_organized_entr_weight > 0`, `organized_entrainment_rate` adds the inflow
of ascending environment air, from `p.precomputed.ᶜu⁰`, to `ᶜentr_nonvel_rateʲs`.

With `edmf_shallow_support_height_scale = H_sup > 0`, the clear-environment
weight `edmf_buoyancy_clear_env_weight` decays with height above the surface
as `exp(-((z - z_sfc) / H_sup)²)` (`gaussian_height_taper`), which confines
the clear-air reference to the lower troposphere.

Reads `ᶜp`, `ᶜρʲs`, `ᶜTʲs`, the environment state (`ᶜenv_thermo_fields`,
`p.precomputed.ᶜu⁰`), and the draft states and velocities of `Y`
(`draft_thermo_state`, `ᶜdraft_velocity`).
"""
NVTX.@annotate function set_prognostic_edmf_draft_closures!(Y, p)
    (; turbconv_model, microphysics_model) = p.atmos
    (; params) = p
    (; ᶜgradᵥ_ᶠΦ) = p.core
    thermo_params = CAP.thermodynamics_params(params)
    turbconv_params = CAP.turbconv_params(params)
    FT = eltype(params)
    n = n_mass_flux_subdomains(turbconv_model)
    use_ref_excess = uses_clear_env_buoyancy_reference(p)
    f_ev = FT(CAP.edmf_buoyancy_clear_env_weight(params))
    H_sup = FT(CAP.edmf_shallow_support_height_scale(turbconv_params))

    (; ᶜp, ᶜρ_ref_excess, ᶜu⁰) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
    draft_state = draft_thermo_state_function(p)
    (;
        ᶜρʲs,
        ᶜTʲs,
        ᶜentr_vel_scaleʲs,
        ᶜentr_nonvel_rateʲs,
        ᶜturb_entrʲs,
        ᶜdetr_buoy_scaleʲs,
        ᶜdetr_nonbuoy_rateʲs,
        ᶜρ_diffʲs,
    ) = p.precomputed

    ᶜz = Fields.coordinate_field(Y.c).z
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    ᶜlg = Fields.local_geometry_field(Y.c)
    # Updraft radius of the form drag, shared by the turbulent entrainment and
    # the organized inflow.
    (; scale_height, a_min, a_max, c_R, R_max) = updraft_closure_consts(params)

    entr_model = p.atmos.edmfx_model.entr_model
    detr_model = p.atmos.edmfx_model.detr_model
    zero_FT = FT(0)
    use_org_entr = CAP.edmf_organized_entr_weight(turbconv_params) > zero_FT
    use_gp =
        entr_model isa GPInvZEntrainment ||
        detr_model isa GPBuoyancyDetrainment
    drafts = unrolled_map(StaticOneTo(n)) do j
        @inline
        (
            ᶜentr_vel_scaleʲs.:($j),
            ᶜentr_nonvel_rateʲs.:($j),
            ᶜturb_entrʲs.:($j),
            use_gp ? ᶜdetr_buoy_scaleʲs.:($j) : (),
            use_gp ? ᶜdetr_nonbuoy_rateʲs.:($j) : (),
            ᶜρ_diffʲs.:($j),
            Y.c.sgsʲs.:($j),
            Y.f.sgsʲs.:($j).u₃,
            ᶜρʲs.:($j),
            ᶜTʲs.:($j),
        )
    end
    ᶜcf⁰_arg = use_ref_excess ? p.precomputed.ᶜcloud_fraction⁰ : ()
    _launch_prognostic_edmf_draft_closures!(
        drafts, Y, ᶜz, z_sfc, ᶜp, ᶜlg, ᶜgradᵥ_ᶠΦ, p.core.ᶜΦ, ᶜT⁰,
        ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶜρ_ref_excess,
        ᶜcf⁰_arg,
        thermo_params, turbconv_params, turbconv_model, microphysics_model,
        draft_state, entr_model, detr_model, f_ev, H_sup, use_org_entr,
        scale_height, a_min, a_max, c_R, R_max, zero_FT,
    )
    return nothing
end

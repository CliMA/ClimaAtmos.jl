#####
##### Precomputed quantities
#####
import NVTX
import Thermodynamics as TD
import ClimaCore: DataLayouts, Spaces, Fields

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
    set_prognostic_edmf_precomputed_quantities_environment!(Y, p, ᶠuₕ³, t)

Update the EDMFX environment precomputed quantities in `p` for `PrognosticEDMFX`.
Returns `nothing`.

Mutates in `p.precomputed`: the environment velocities and kinetic energy
(`ᶠu₃⁰`, `ᶜu⁰`, `ᶠu³⁰`, `ᶜK⁰`) and the environment thermodynamic state (`ᶜT⁰`,
`ᶜq_tot_nonneg⁰`, `ᶜq_liq⁰`, `ᶜq_ice⁰`); for `EquilibriumMicrophysics0M` it also
reuses the shared `ᶜsa_result` field as a saturation-adjustment workspace.

The environment values are reconstructed as the grid mean minus the updrafts
(`ᶜspecific_env_value`, `ᶜspecific_env_mse`). For
`NonEquilibriumMicrophysics1M`/`2M`, the condensate is taken directly from the
prognostic tracers and `ᶜT⁰` is obtained from the enthalpy, floored at
`T_min_sgs`; for `EquilibriumMicrophysics0M`, `ᶜT⁰` and the phase partition come
from a pressure-enthalpy saturation adjustment. Reads `ᶜΦ` from `p.core` and
`ᶜp` from `p.precomputed`.

# Arguments

  - `ᶠuₕ³`: Third contravariant component of the horizontal velocity, interpolated
    to faces [1/s].
"""
NVTX.@annotate function set_prognostic_edmf_precomputed_quantities_environment!(
    Y,
    p,
    ᶠuₕ³,
    t,
)

    thermo_params = CAP.thermodynamics_params(p.params)
    (; turbconv_model) = p.atmos
    (; ᶜΦ) = p.core
    (; ᶜp, ᶜK, ᶜh_tot) = p.precomputed
    (; ᶠu₃⁰, ᶜu⁰, ᶠu³⁰, ᶜK⁰, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) =
        p.precomputed

    T_min_sgs = CAP.T_min_sgs(p.params)

    if p.atmos.microphysics_model isa
       Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
        # One fused column loop: environment velocities and kinetic energy,
        # then the environment thermodynamic state from primitives.
        DataLayouts.foreach_column(
            ᶠu₃⁰, ᶜu⁰, ᶠu³⁰, ᶜK⁰, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰,
            Y.c, Y.f, ᶠuₕ³, ᶜΦ, ᶜK, ᶜh_tot,
        ) do ᶠu₃⁰, ᶜu⁰, ᶠu³⁰, ᶜK⁰, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰,
        Yc, Yf, ᶠuₕ³, ᶜΦ, ᶜK, ᶜh_tot
            set_sgs_ᶠu₃!(u₃⁰, ᶠu₃⁰, Yc, Yf, turbconv_model)
            set_velocity_quantities!(ᶜu⁰, ᶠu³⁰, ᶜK⁰, ᶠu₃⁰, Yc.uₕ, ᶠuₕ³)
            ᶜρa⁰ = @inline @. lazy(ρa⁰(Yc.ρ, Yc.sgsʲs, turbconv_model))
            @inline function ᶜχ⁰(name) # the environment value of a specific tracer
                ᶜρχ = MatrixFields.get_field(Yc, get_ρχ_name(name))
                return @inline @. lazy(
                    specific_env_value(name, ᶜρχ, Yc.ρ, Yc.sgsʲs, ᶜρa⁰, turbconv_model),
                )
            end
            @. ᶜq_liq⁰ =
                max(0, $(ᶜχ⁰(@name(q_lcl)))) + max(0, $(ᶜχ⁰(@name(q_rai))))
            @. ᶜq_ice⁰ =
                max(0, $(ᶜχ⁰(@name(q_icl)))) + max(0, $(ᶜχ⁰(@name(q_sno))))
            # Clamp q_tot ≥ q_cond to ensure non-negative vapor (q_vap = q_tot - q_cond)
            @. ᶜq_tot_nonneg⁰ = max(ᶜq_liq⁰ + ᶜq_ice⁰, $(ᶜχ⁰(@name(q_tot))))
            ᶜh⁰ = @inline @. lazy(
                specific_env_mse(Yc.ρ, Yc.sgsʲs, ᶜh_tot, ᶜK, ᶜρa⁰, turbconv_model) - ᶜΦ,
            )
            @. ᶜT⁰ = max(
                T_min_sgs,
                TD.air_temperature(
                    thermo_params,
                    TD.ph(),
                    ᶜh⁰,
                    ᶜq_tot_nonneg⁰,
                    ᶜq_liq⁰,
                    ᶜq_ice⁰,
                ),
            )
        end
    else
        ᶜq_tot⁰ = ᶜspecific_env_value(@name(q_tot), Y, p)
        ᶜmse⁰ = ᶜspecific_env_mse(Y, p)
        # EquilibriumMicrophysics0M: use saturation adjustment to get T and phase partition
        DataLayouts.foreach_column(
            ᶠu₃⁰, ᶜu⁰, ᶠu³⁰, ᶜK⁰, ᶜq_tot_nonneg⁰, Y.c, Y.f, ᶠuₕ³, ᶜq_tot⁰,
        ) do ᶠu₃⁰, ᶜu⁰, ᶠu³⁰, ᶜK⁰, ᶜq_tot_nonneg⁰, Yc, Yf, ᶠuₕ³, ᶜq_tot⁰
            set_sgs_ᶠu₃!(u₃⁰, ᶠu₃⁰, Yc, Yf, turbconv_model)
            set_velocity_quantities!(ᶜu⁰, ᶠu³⁰, ᶜK⁰, ᶠu₃⁰, Yc.uₕ, ᶠuₕ³)
            @. ᶜq_tot_nonneg⁰ = max(0, ᶜq_tot⁰)
            return nothing
        end
        (; ᶜsa_result) = p.precomputed
        h⁰ = @. lazy(ᶜmse⁰ - ᶜΦ)
        @. ᶜsa_result =
            saturation_adjustment_tuple(thermo_params, TD.ph(), ᶜp, h⁰, ᶜq_tot_nonneg⁰)
        @. ᶜT⁰ = ᶜsa_result.T
        @. ᶜq_liq⁰ = ᶜsa_result.q_liq
        @. ᶜq_ice⁰ = ᶜsa_result.q_ice
    end
    return nothing
end

"""
    set_prognostic_edmf_precomputed_quantities_draft!(Y, p, ᶠuₕ³, t)

Update the velocity and thermodynamic quantities of each SGS draft (updraft) for
`PrognosticEDMFX`. Returns `nothing`.

Mutates in `p.precomputed`, for every mass-flux subdomain `j`: `ᶜuʲs`, `ᶠu³ʲs`,
`ᶜKʲs`, `ᶠKᵥʲs`, `ᶜTʲs`, `ᶜq_tot_nonnegʲs`, `ᶜq_liqʲs`, `ᶜq_iceʲs`, and `ᶜρʲs`.

For `NonEquilibriumMicrophysics1M`/`2M`, the draft condensate is taken from the
prognostic subdomain tracers and `ᶜTʲ` follows from the enthalpy `mse - Φ`,
floored at `T_min_sgs`; for `EquilibriumMicrophysics0M`, `ᶜTʲ` and the phase
partition come from a pressure-enthalpy saturation adjustment. The draft density
`ᶜρʲ` is diagnosed at the grid-mean pressure `ᶜp`, which is shared across all
subdomains.

# Arguments

  - `ᶠuₕ³`: Third contravariant component of the horizontal velocity, interpolated
    to faces [1/s].
"""
NVTX.@annotate function set_prognostic_edmf_precomputed_quantities_draft!(
    Y,
    p,
    ᶠuₕ³,
    t,
)
    (; microphysics_model, turbconv_model) = p.atmos
    n = n_mass_flux_subdomains(turbconv_model)
    thermo_params = CAP.thermodynamics_params(p.params)

    (; ᶜΦ) = p.core
    (;
        ᶜp,
        ᶜuʲs,
        ᶠu³ʲs,
        ᶜKʲs,
        ᶠKᵥʲs,
        ᶜTʲs,
        ᶜq_tot_nonnegʲs,
        ᶜq_liqʲs,
        ᶜq_iceʲs,
        ᶜρʲs,
    ) = p.precomputed

    T_min_sgs = CAP.T_min_sgs(p.params)
    # One column loop per draft: velocities and kinetic energies, then the draft
    # thermodynamic state.
    for j in 1:n
        DataLayouts.foreach_column(
            ᶜuʲs.:($j), ᶠu³ʲs.:($j), ᶜKʲs.:($j), ᶠKᵥʲs.:($j),
            ᶜTʲs.:($j), ᶜq_tot_nonnegʲs.:($j), ᶜq_liqʲs.:($j), ᶜq_iceʲs.:($j),
            ᶜρʲs.:($j), Y.c.sgsʲs.:($j), Y.f.sgsʲs.:($j).u₃, Y.c.uₕ, ᶠuₕ³, ᶜΦ,
            ᶜp,
        ) do ᶜuʲ, ᶠu³ʲ, ᶜKʲ, ᶠKᵥʲ, ᶜTʲ, ᶜq_tot_nonnegʲ, ᶜq_liqʲ,
        ᶜq_iceʲ, ᶜρʲ, ᶜsgsʲ, ᶠu₃ʲ, ᶜuₕ, ᶠuₕ³, ᶜΦ, ᶜp
            set_velocity_quantities!(ᶜuʲ, ᶠu³ʲ, ᶜKʲ, ᶠu₃ʲ, ᶜuₕ, ᶠuₕ³)
            @. ᶠKᵥʲ = (adjoint(CT3(ᶠu₃ʲ)) * ᶠu₃ʲ) / 2
            set_draft_thermo_column!(
                ᶜTʲ, ᶜq_tot_nonnegʲ, ᶜq_liqʲ, ᶜq_iceʲ, ᶜρʲ, ᶜsgsʲ, ᶜΦ, ᶜp,
                microphysics_model, thermo_params, T_min_sgs,
            )
        end
    end
    return nothing
end

"""
    set_draft_thermo_column!(
        ᶜTʲ, ᶜq_tot_nonnegʲ, ᶜq_liqʲ, ᶜq_iceʲ, ᶜρʲ, ᶜsgsʲ, ᶜΦ, ᶜp,
        microphysics_model, thermo_params, T_min_sgs,
    )

Column body of the draft thermodynamic state. For `NonEquilibriumMicrophysics1M`/`2M`,
the condensate comes from the prognostic draft tracers, `q_tot` is clamped to at least
the condensate, and `T` follows from the enthalpy `mse - Φ`, floored at `T_min_sgs`;
otherwise, `T` and the phase partition come from a pressure-enthalpy saturation
adjustment. The density is diagnosed at the grid-mean pressure.
"""
@inline function set_draft_thermo_column!(
    ᶜTʲ, ᶜq_tot_nonnegʲ, ᶜq_liqʲ, ᶜq_iceʲ, ᶜρʲ, ᶜsgsʲ, ᶜΦ, ᶜp,
    microphysics_model, thermo_params, T_min_sgs,
)
    if microphysics_model isa
       Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}
        @. ᶜq_liqʲ = max(0, ᶜsgsʲ.q_lcl) + max(0, ᶜsgsʲ.q_rai)
        @. ᶜq_iceʲ = max(0, ᶜsgsʲ.q_icl) + max(0, ᶜsgsʲ.q_sno)
        # Clamp q_tot ≥ q_cond to keep q_vap = q_tot - q_cond non-negative.
        @. ᶜq_tot_nonnegʲ = max(ᶜq_liqʲ + ᶜq_iceʲ, ᶜsgsʲ.q_tot)
        ᶜhʲ = @inline @. lazy(ᶜsgsʲ.mse - ᶜΦ)
        @. ᶜTʲ = max(
            T_min_sgs,
            TD.air_temperature(
                thermo_params,
                TD.ph(),
                ᶜhʲ,
                ᶜq_tot_nonnegʲ,
                ᶜq_liqʲ,
                ᶜq_iceʲ,
            ),
        )
    else
        @. ᶜq_tot_nonnegʲ = max(0, ᶜsgsʲ.q_tot)
        ᶜsa_resultʲ = @. saturation_adjustment_tuple(
            thermo_params,
            TD.ph(),
            ᶜp,
            ᶜsgsʲ.mse - ᶜΦ,
            ᶜq_tot_nonnegʲ,
        )
        @. ᶜTʲ = ᶜsa_resultʲ.T
        @. ᶜq_liqʲ = ᶜsa_resultʲ.q_liq
        @. ᶜq_iceʲ = ᶜsa_resultʲ.q_ice
    end
    @. ᶜρʲ = TD.air_density(
        thermo_params,
        ᶜTʲ,
        ᶜp,
        ᶜq_tot_nonnegʲ,
        ᶜq_liqʲ,
        ᶜq_iceʲ,
    )
    return nothing
end

"""
    set_prognostic_edmf_precomputed_quantities_draft_thermo!(Y, p)

Update the per-updraft thermodynamic precomputed quantities — for every
subdomain `j`, `ᶜq_tot_nonnegʲs.:(j)`, `ᶜq_liqʲs.:(j)`, `ᶜq_iceʲs.:(j)`,
`ᶜTʲs.:(j)`, `ᶜρʲs.:(j)` — from `Y`, the cached pressure `ᶜp`, and the
geopotential `ᶜΦ`. Does not touch velocity, kinetic energy, or the
subdomain-density difference `ᶜρ_diffʲs`.

For `NonEquilibriumMicrophysics1M`/`2M`, draft condensate is taken from the
prognostic subdomain tracers and `ᶜTʲ` follows from the enthalpy `mse - Φ`,
floored at `T_min_sgs`; for `EquilibriumMicrophysics0M`, `ᶜTʲ` and the phase
partition come from a pressure-enthalpy saturation adjustment. `ᶜρʲ` is
diagnosed at the shared `ᶜp`.

`set_prognostic_edmf_precomputed_quantities_draft!` computes the same
thermodynamics (`set_draft_thermo_column!`) in its fused column loop.
"""
function set_prognostic_edmf_precomputed_quantities_draft_thermo!(Y, p)
    (; microphysics_model, turbconv_model) = p.atmos
    thermo_params = CAP.thermodynamics_params(p.params)
    (; ᶜΦ) = p.core
    (; ᶜp, ᶜTʲs, ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs, ᶜρʲs) = p.precomputed
    T_min_sgs = CAP.T_min_sgs(p.params)
    drafts = unrolled_map(StaticOneTo(n_mass_flux_subdomains(turbconv_model))) do j
        @inline
        (
            ᶜTʲs.:($j), ᶜq_tot_nonnegʲs.:($j), ᶜq_liqʲs.:($j), ᶜq_iceʲs.:($j),
            ᶜρʲs.:($j), Y.c.sgsʲs.:($j),
        )
    end
    DataLayouts.foreach_column(drafts, ᶜΦ, ᶜp) do drafts, ᶜΦ, ᶜp
        for (ᶜTʲ, ᶜq_tot_nonnegʲ, ᶜq_liqʲ, ᶜq_iceʲ, ᶜρʲ, ᶜsgsʲ) in drafts
            set_draft_thermo_column!(
                ᶜTʲ, ᶜq_tot_nonnegʲ, ᶜq_liqʲ, ᶜq_iceʲ, ᶜρʲ, ᶜsgsʲ, ᶜΦ, ᶜp,
                microphysics_model, thermo_params, T_min_sgs,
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
(`set_updraft_reference_density_excess!`): `edmf_buoyancy_clear_env_weight > 0`
under `PrognosticEDMFX` with 1M microphysics. Other microphysics schemes ignore
the weight.
"""
uses_clear_env_buoyancy_reference(p) =
    CAP.edmf_buoyancy_clear_env_weight(p.params) > 0 &&
    p.atmos.turbconv_model isa PrognosticEDMFX &&
    p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M

"""
    set_updraft_reference_density_excess!(Y, p)

With `uses_clear_env_buoyancy_reference`, write to
`p.precomputed.ᶜρ_ref_excess` the excess `Δρ` of the clear-air reference
density of the environment over its mean density
(`updraft_reference_density_excess`), from the environment state, the
environment cloud condensate of `Y`, and the environment cloud fraction
`ᶜcloud_fraction⁰` of the last `set_covariance_cache_and_cloud_fraction!`.
Otherwise, it sets `ᶜρ_ref_excess` to zero. Returns `nothing`.

With `edmf_shallow_support_height_scale = H_sup > 0`, the clear-environment
weight `edmf_buoyancy_clear_env_weight` decays with height above the surface
as `exp(-((z - z_sfc) / H_sup)²)` (`gaussian_height_taper`), which confines
the clear-air reference to the lower troposphere.

The updraft buoyancy is taken against `ρ_ref = ρ + Δρ`, in
`ᶜρ_diffʲs = (ρʲ − ρ − Δρ) / ρʲ`: updrafts rise through the clear part of the
environment, which is cooler and denser than the environment mean, whose
temperature includes the latent heat of the cloudy part. The reference enters
the buoyancy of the momentum and area solves and the entrainment closures; the
pressure work in the updraft `mse` equation adds `ᶜρ_ref_excess / ρʲ` back to
`ᶜρ_diffʲs`, so it uses the grid-mean density
(`edmfx_sgs_vertical_advection_tendency!`).
"""
function set_updraft_reference_density_excess!(Y, p)
    (; ᶜρ_ref_excess) = p.precomputed
    if !uses_clear_env_buoyancy_reference(p)
        @. ᶜρ_ref_excess = 0
        return nothing
    end
    thermo_params = CAP.thermodynamics_params(p.params)
    f_ev = CAP.edmf_buoyancy_clear_env_weight(p.params)
    H_sup = CAP.edmf_shallow_support_height_scale(p.params)
    (; ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜcloud_fraction⁰) = p.precomputed
    ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), Y, p)
    ᶜq_icl⁰ = ᶜspecific_env_value(@name(q_icl), Y, p)
    if H_sup > 0
        ᶜz = Fields.coordinate_field(Y.c).z
        z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
        ᶜf_ev = @. lazy(f_ev * gaussian_height_taper(ᶜz, z_sfc, H_sup))
        @. ᶜρ_ref_excess = updraft_reference_density_excess(
            thermo_params, ᶜf_ev, ᶜcloud_fraction⁰, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰,
            ᶜq_liq⁰, ᶜq_ice⁰, ᶜq_lcl⁰, ᶜq_icl⁰,
        )
    else
        @. ᶜρ_ref_excess = updraft_reference_density_excess(
            thermo_params, f_ev, ᶜcloud_fraction⁰, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰,
            ᶜq_liq⁰, ᶜq_ice⁰, ᶜq_lcl⁰, ᶜq_icl⁰,
        )
    end
    return nothing
end

"""
    set_prognostic_edmf_precomputed_quantities_explicit_closures!(Y, p, t)

Update the precomputed quantities of the `PrognosticEDMFX` explicit closures.
Returns `nothing`.

Mutates in `p.precomputed` the squared norm of the vertical shear of the
horizontal wind `ᶜstrain_rate_norm` [1/s²], set by `set_strain_rate_norm!` and
read by the covariance closure, the surface TKE flux `ρtke_flux`, and (via
`set_edmfx_surface_conditions!`) the per-updraft surface payload at level 1.
The draft closures, which read the environment cloud fraction, follow the
cloud-fraction update (`set_prognostic_edmf_draft_closures!`).

Reads `ᶠu³` from `p.precomputed` and `ustar` from
`p.precomputed.sfc_conditions`, so it must run after
`set_prognostic_edmf_precomputed_quantities_draft!` and `..._environment!`.
"""
NVTX.@annotate function set_prognostic_edmf_precomputed_quantities_explicit_closures!(
    Y,
    p,
    t,
)
    (; ustar) = p.precomputed.sfc_conditions
    (; ρtke_flux) = p.precomputed
    turbconv_params = CAP.turbconv_params(p.params)

    set_strain_rate_norm!(Y, p)

    # Surface BC payload per updraft at level 1 (capped mass flux +
    # buoyant-air mse/q_tot values).
    set_edmfx_surface_conditions!(Y, p)

    ρtke_flux_values = Fields.field_values(ρtke_flux)
    ρ_sfc_values = Fields.field_values(Fields.level(Y.c.ρ, 1)) # TODO: replace by surface value
    ustar_values = Fields.field_values(ustar)
    sfc_local_geometry_values = Fields.field_values(
        Fields.level(Fields.local_geometry_field(Y.f), half),
    )
    @. ρtke_flux_values = surface_flux_tke(
        turbconv_params,
        ρ_sfc_values,
        ustar_values,
        sfc_local_geometry_values,
    )

    return nothing
end

"""
    set_prognostic_edmf_draft_closures!(Y, p)

Write the excess `ᶜρ_ref_excess` of the updraft reference density over the grid
mean (`set_updraft_reference_density_excess!`), then, in one fused column loop,
the entrainment velocity scale `ᶜentr_vel_scaleʲs` [1/m], which multiplies a
velocity to give a rate, the non-velocity entrainment rate
`ᶜentr_nonvel_rateʲs` [1/s], the turbulent entrainment rate `ᶜturb_entrʲs`
[1/s], and the relative density excess
`ᶜρ_diffʲs = (ρʲ − ρ − Δρ) / ρʲ` [-] of each draft, with the buoyancy taken
against `ρ + Δρ` (`Δρ` = `ᶜρ_ref_excess`). Returns `nothing`.

The reference density reads the environment cloud fraction, so this must run
after `set_covariance_cache_and_cloud_fraction!`, which keeps the inputs at the
current state and restarts reproducible. The total entrainment rate is not
stored: it is assembled at each tendency call site by `compute_entrainment` from
`ᶜentr_vel_scaleʲs` and the then-current updraft velocity. The coefficient
models take the environment velocity as `w⁰ = 0` (see the comment at the call
site for why); when `edmf_organized_entr_weight > 0`,
`organized_entrainment_rate` adds the inflow of ascending environment air,
from `p.precomputed.ᶜu⁰`, to `ᶜentr_nonvel_rateʲs`.

Reads `ᶜp`, the environment state (`ᶜT⁰`, `ᶜq_tot_nonneg⁰`, `ᶜq_liq⁰`,
`ᶜq_ice⁰`, `ᶜu⁰`), and the draft state (`ᶜuʲs`, `ᶜTʲs`, `ᶜq_*ʲs`, `ᶜρʲs`).
"""
@inline _gp_updraft_cloud_condensate(
    ᶜsgsʲ,
    _,
    _,
    ::NonEquilibriumMicrophysics,
) = @inline @. lazy(
    max(zero(ᶜsgsʲ.q_lcl), ᶜsgsʲ.q_lcl) + max(zero(ᶜsgsʲ.q_icl), ᶜsgsʲ.q_icl),
)
@inline _gp_updraft_cloud_condensate(
    _,
    ᶜq_liqʲ,
    ᶜq_iceʲ,
    ::EquilibriumMicrophysics0M,
) = @inline @. lazy(max(zero(ᶜq_liqʲ), ᶜq_liqʲ) + max(zero(ᶜq_iceʲ), ᶜq_iceʲ))
@inline _gp_updraft_cloud_condensate(_, ᶜq_liqʲ, _, ::AbstractMicrophysicsModel) =
    zero(eltype(ᶜq_liqʲ))

NVTX.@annotate function set_prognostic_edmf_draft_closures!(Y, p)
    set_updraft_reference_density_excess!(Y, p)
    (; turbconv_model, microphysics_model) = p.atmos
    (; params) = p
    (; ᶜgradᵥ_ᶠΦ) = p.core
    thermo_params = CAP.thermodynamics_params(params)
    turbconv_params = CAP.turbconv_params(params)
    FT = eltype(params)
    n = n_mass_flux_subdomains(turbconv_model)

    (; ᶜp, ᶜρ_ref_excess) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰) = p.precomputed
    (;
        ᶜuʲs,
        ᶜTʲs,
        ᶜq_tot_nonnegʲs,
        ᶜq_liqʲs,
        ᶜq_iceʲs,
        ᶜρʲs,
        ᶜentr_vel_scaleʲs,
        ᶜentr_nonvel_rateʲs,
        ᶜturb_entrʲs,
        ᶜρ_diffʲs,
    ) = p.precomputed

    ᶜz = Fields.coordinate_field(Y.c).z
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶜtke = @. lazy(specific(Y.c.ρtke, Y.c.ρ))
    # Updraft radius of the form drag, shared by the turbulent entrainment and
    # the organized inflow.
    scale_height = CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params)
    a_min = CAP.min_area(turbconv_params)
    a_max = CAP.max_area(turbconv_params)
    c_R = CAP.pressure_drag_plume_radius_slope(turbconv_params)
    R_max = CAP.pressure_drag_plume_radius_max(turbconv_params)

    entr_model = p.atmos.edmfx_model.entr_model
    detr_model = p.atmos.edmfx_model.detr_model
    zero_FT = FT(0)
    use_org_entr = CAP.edmf_organized_entr_weight(turbconv_params) > zero_FT
    if entr_model isa GPInvZEntrainment || detr_model isa GPBuoyancyDetrainment
        (; ᶜdetr_buoy_scaleʲs, ᶜdetr_nonbuoy_rateʲs) = p.precomputed
        gp_drafts = unrolled_map(StaticOneTo(n)) do j
            @inline
            (
                ᶜentr_vel_scaleʲs.:($j),
                ᶜentr_nonvel_rateʲs.:($j),
                ᶜturb_entrʲs.:($j),
                ᶜdetr_buoy_scaleʲs.:($j),
                ᶜdetr_nonbuoy_rateʲs.:($j),
                ᶜρ_diffʲs.:($j),
                Y.c.sgsʲs.:($j),
                ᶜρʲs.:($j),
                ᶜuʲs.:($j),
                ᶜTʲs.:($j),
                ᶜq_tot_nonnegʲs.:($j),
                ᶜq_liqʲs.:($j),
                ᶜq_iceʲs.:($j),
            )
        end
        DataLayouts.foreach_column(
            gp_drafts, Y.c, ᶜz, z_sfc, ᶜp, ᶜlg, ᶜgradᵥ_ᶠΦ, ᶜT⁰, ᶜq_tot_nonneg⁰,
            ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶜtke, ᶜρ_ref_excess,
        ) do gp_drafts, Yc, ᶜz, z_sfc, ᶜp, ᶜlg, ᶜgradᵥ_ᶠΦ, ᶜT⁰, ᶜq_tot_nonneg⁰,
        ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶜtke, ᶜρ_ref_excess
            for (
                    ᶜentr_vel_scaleʲ,
                    ᶜentr_nonvel_rateʲ,
                    ᶜturb_entrʲ,
                    ᶜdetr_buoy_scaleʲ,
                    ᶜdetr_nonbuoy_rateʲ,
                    ᶜρ_diffʲ,
                    ᶜsgsʲ,
                    ᶜρʲ,
                    ᶜuʲ,
                    ᶜTʲ,
                    ᶜq_tot_nonnegʲ,
                    ᶜq_liqʲ,
                    ᶜq_iceʲ,
                ) in gp_drafts

                ᶜaʲ = @. draft_area(ᶜsgsʲ.ρa, ᶜρʲ)
                ᶜwʲ = @. get_physical_w(ᶜuʲ, ᶜlg)
                ᶜbuoyʲ = @. vertical_buoyancy_acceleration(
                    Yc.ρ + ᶜρ_ref_excess, ᶜρʲ, ᶜgradᵥ_ᶠΦ, ᶜlg,
                )
                ᶜq_condʲ = _gp_updraft_cloud_condensate(
                    ᶜsgsʲ, ᶜq_liqʲ, ᶜq_iceʲ, microphysics_model,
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
                        ᶜq_tot_nonnegʲ,
                        ᶜq_liqʲ,
                        ᶜq_iceʲ,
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
                        ᶜq_liqʲ,
                        ᶜq_iceʲ,
                    ),
                    zero_FT,
                    max(ᶜtke, 0),
                    ᶜq_condʲ,
                    ᶜq_tot_nonnegʲ,
                    entr_model,
                    detr_model,
                )
                ᶜRʲ = @. plume_radius(
                    scale_height,
                    ᶜaʲ,
                    a_min,
                    a_max,
                    ᶜz,
                    z_sfc,
                    c_R,
                    R_max,
                )
                @. ᶜentr_vel_scaleʲ = first(ᶜgp_out)
                @. ᶜdetr_buoy_scaleʲ = getindex(ᶜgp_out, 2)
                @. ᶜdetr_nonbuoy_rateʲ = getindex(ᶜgp_out, 3)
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

    drafts = unrolled_map(StaticOneTo(n)) do j
        @inline
        (
            ᶜentr_vel_scaleʲs.:($j), ᶜentr_nonvel_rateʲs.:($j), ᶜturb_entrʲs.:($j),
            ᶜρ_diffʲs.:($j), Y.c.sgsʲs.:($j),
            ᶜρʲs.:($j), ᶜuʲs.:($j), ᶜTʲs.:($j), ᶜq_tot_nonnegʲs.:($j),
            ᶜq_liqʲs.:($j), ᶜq_iceʲs.:($j),
        )
    end
    # The entrainment velocity scale, non-velocity entrainment rate, and
    # turbulent entrainment of each draft in one fused column loop.
    DataLayouts.foreach_column(
        drafts, Y.c, ᶜz, z_sfc, ᶜp, ᶜlg, ᶜgradᵥ_ᶠΦ, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰,
        ᶜq_ice⁰, ᶜu⁰, ᶜtke, ᶜρ_ref_excess,
    ) do drafts, Yc, ᶜz, z_sfc, ᶜp, ᶜlg, ᶜgradᵥ_ᶠΦ, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰,
    ᶜq_ice⁰, ᶜu⁰, ᶜtke, ᶜρ_ref_excess
        for (
                ᶜentr_vel_scaleʲ,
                ᶜentr_nonvel_rateʲ,
                ᶜturb_entrʲ,
                ᶜρ_diffʲ,
                ᶜsgsʲ,
                ᶜρʲ,
                ᶜuʲ,
                ᶜTʲ,
                ᶜq_tot_nonnegʲ,
                ᶜq_liqʲ,
                ᶜq_iceʲ,
            ) in drafts

            ᶜaʲ = @. draft_area(ᶜsgsʲ.ρa, ᶜρʲ)
            ᶜwʲ = @. get_physical_w(ᶜuʲ, ᶜlg)
            ᶜbuoyʲ = @. vertical_buoyancy_acceleration(
                Yc.ρ + ᶜρ_ref_excess, ᶜρʲ, ᶜgradᵥ_ᶠΦ, ᶜlg,
            )
            ᶜRʲ = @. plume_radius(scale_height, ᶜaʲ, a_min, a_max, ᶜz, z_sfc, c_R, R_max)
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
                    ᶜq_tot_nonnegʲ,
                    ᶜq_liqʲ,
                    ᶜq_iceʲ,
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
                    ᶜq_liqʲ,
                    ᶜq_iceʲ,
                ),
                zero_FT,
                max(ᶜtke, 0),
                entr_model,
            )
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
                    ᶜsgsʲ, ᶜq_liqʲ, ᶜq_iceʲ, microphysics_model,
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

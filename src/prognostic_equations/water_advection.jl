#####
##### Applies tendencies to density, total energy, and total specific humidity
##### due to the sedimentation/precipitation of water and its associated enthalpy
#####


import ClimaCore: DataLayouts, Fields

"""
    vertical_advection_of_water_tendency!(Yₜ, Y, p, t)

Add the grid-mean tendencies from sedimentation of the water species and the
energy they carry.

Increments `Yₜ.c.ρ`, `Yₜ.c.ρq_tot`, and `Yₜ.c.ρe_tot`. For each sedimenting
species present in `Y.c` (`ρq_lcl`, `ρq_icl`, `ρq_rai`, `ρq_sno`), the mass
tendency is the conservative flux convergence `-∇⋅F` of the downward flux
`ρ w q`, added to both density and total water, and the energy tendency carries
the specific energy `e_int(T) + Φ + Kin(w, u)`, with `e_int` the liquid or ice
internal energy, `w` the species terminal velocity, and `u` the air velocity.
Face fluxes are reconstructed with a first-order (right-biased) upwind scheme and
diverged with `ᶜprecipdivᵥ`. Species not carried by the state are skipped, so the
function is inactive for a `DryModel`.

For `PrognosticEDMFX`, the grid-mean energy flux is corrected so it equals the sum
of the subdomain (updraft and environment) fluxes: each correction is the
subdomain sedimentation mass flux times the difference between its specific energy
and the grid-mean one (`Φ` cancels, being identical across subdomains); see
`updraft_precip_energy_flux` and `environment_precip_energy_flux`, which the
surface-flux linearization shares. The environment mass flux is the nonnegative
residual `max(0, (max(0, ρq) w - max(0, ρaʲ) max(0, qʲ) wʲ) / ρ⁰)`, so the
subdomain mass fluxes sum to the grid-mean flux where that residual is
nonnegative and exceed it where the floor activates. With two or more updrafts,
the residual subtracts the mass fluxes of all of them
(`multi_draft_precip_energy_correction!`). The environment kinetic term uses
the grid-mean terminal velocity.

Reads the precomputed terminal velocities `ᶜwₗ`, `ᶜwᵢ`, `ᶜwᵣ`, `ᶜwₛ` (and their
updraft counterparts plus subdomain temperatures, densities, and velocities for
EDMFX), the temperature `ᶜT`, and the geopotential `ᶜΦ` from `p.core`; `t` is
unused. Called from `implicit_tendency!`, so these terms are part of the
implicitly treated vertical transport. See the "Microphysics" page of
the docs (`docs/src/microphysics.md`). Returns `nothing`.
"""
function vertical_advection_of_water_tendency!(Yₜ, Y, p, t)

    (; params) = p
    (; ᶜΦ, ᶠ∂ξ³∂x³) = p.core
    (; ᶜu, ᶜT) = p.precomputed
    thp = CAP.thermodynamics_params(params)

    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J

    microphysics_tracers = unrolled_filter(
        ((ρq_name, _),) -> MatrixFields.has_field(Y.c, ρq_name),
        (
            (@name(ρq_lcl), @name(ᶜwₗ)),
            (@name(ρq_icl), @name(ᶜwᵢ)),
            (@name(ρq_rai), @name(ᶜwᵣ)),
            (@name(ρq_sno), @name(ᶜwₛ)),
        ),
    )
    isempty(microphysics_tracers) && return nothing
    ρq_names = unrolled_map(first, microphysics_tracers)
    ᶜws = unrolled_map(
        ((_, w_name),) -> MatrixFields.get_field(p.precomputed, w_name),
        microphysics_tracers,
    )

    # One fused column loop for all species: the face density and the per-species
    # specific humidity and energy density are loop temporaries (registers on
    # GPUs) rather than scratch fields, and the five broadcasts per species run in
    # the same kernel.
    DataLayouts.foreach_column(
        Yₜ.c, Y.c, ᶜJ, ᶠJ, ᶜT, ᶜΦ, ᶜu, ᶠ∂ξ³∂x³, ᶜws,
    ) do Yₜc, Yc, ᶜJ, ᶠJ, ᶜT, ᶜΦ, ᶜu, ᶠ∂ξ³∂x³, ᶜws
        ᶠρ = @. ᶠinterp(Yc.ρ * ᶜJ) / ᶠJ
        ᶜuvw = @. Geometry.UVWVector(ᶜu) # converted once for every species
        MatrixFields.unrolled_foreach(map(tuple, ρq_names, ᶜws)) do (ρq_name, ᶜw)
            @inline
            ᶜρq = MatrixFields.get_field(Yc, ρq_name)
            e_int_func = internal_energy_func(ρq_name)
            ᶜq = @. specific_nonneg(ᶜρq, Yc.ρ)
            vtt = @. -1 * ᶜprecipdivᵥ(CT3(ᶠ∂ξ³∂x³ * (ᶠρ * ᶠtop_bias(-(ᶜw) * ᶜq))))
            @. Yₜc.ρ += vtt
            @. Yₜc.ρq_tot += vtt
            ᶜρwe = @. -(ᶜw) * ᶜq * (e_int_func(thp, ᶜT) + ᶜΦ + $(Kin(ᶜw, ᶜuvw)))
            @. Yₜc.ρe_tot -= ᶜprecipdivᵥ(CT3(ᶠ∂ξ³∂x³ * (ᶠρ * ᶠtop_bias(ᶜρwe))))
        end
    end

    # Recorded before the EDMF correction, whose early return skips the rest of
    # this function when the updrafts have no condensate.
    record_stage_precipitation_linearization!(Y, p)

    # For prognostic EDMF, the grid-mean energy flux applied above is corrected
    # so that it equals the sum of the updraft and environment energy fluxes;
    # see `updraft_precip_energy_flux` and `environment_precip_energy_flux`.
    if p.atmos.turbconv_model isa PrognosticEDMFX
        (; ᶜρʲs, ᶜTʲs, ᶜp) = p.precomputed
        (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
        ᶜu⁰ = ᶜenv_velocity(Y, p)

        if p.atmos.turbconv_model isa PrognosticEDMFX{1}
            sgs_microphysics_tracers = unrolled_filter(
                ((q_name, _, _),) -> MatrixFields.has_field(Y.c.sgsʲs.:(1), q_name),
                (
                    (@name(q_lcl), @name(ᶜwₗʲs.:(1)), @name(ᶜwₗ)),
                    (@name(q_icl), @name(ᶜwᵢʲs.:(1)), @name(ᶜwᵢ)),
                    (@name(q_rai), @name(ᶜwᵣʲs.:(1)), @name(ᶜwᵣ)),
                    (@name(q_sno), @name(ᶜwₛʲs.:(1)), @name(ᶜwₛ)),
                ),
            )
            isempty(sgs_microphysics_tracers) && return nothing
            q_names = unrolled_map(first, sgs_microphysics_tracers)
            # The updraft and grid-mean velocities of each species.
            ᶜw_pairs = unrolled_map(
                ((_, wʲ_name, w_name),) -> (
                    MatrixFields.get_field(p.precomputed, wʲ_name),
                    MatrixFields.get_field(p.precomputed, w_name),
                ),
                sgs_microphysics_tracers,
            )
            # One fused column loop for the updraft and environment corrections
            # of all species; the subdomain face densities and the converted
            # velocities are loop temporaries.
            eps_FT = eps(eltype(thp))
            DataLayouts.foreach_column(
                Yₜ.c, Y.c, ᶜJ, ᶠJ, ᶜT, ᶜu, ᶜρʲs.:(1), ᶜTʲs.:(1), Y.f.sgsʲs.:(1).u₃,
                ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶠ∂ξ³∂x³, ᶜw_pairs,
            ) do Yₜc, Yc, ᶜJ, ᶠJ, ᶜT, ᶜu, ᶜρʲ, ᶜTʲ, ᶠu₃ʲ,
            ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶠ∂ξ³∂x³, ᶜw_pairs
                ᶜρ⁰ = @. max(
                    eps_FT,
                    TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
                )
                ᶠρʲ = @. ᶠinterp(ᶜρʲ * ᶜJ) / ᶠJ
                ᶠρ⁰ = @. ᶠinterp(ᶜρ⁰ * ᶜJ) / ᶠJ
                ᶜρaʲ = Yc.sgsʲs.:(1).ρa
                # The velocities are converted once for every species.
                ᶜuvw = @. Geometry.UVWVector(ᶜu)
                ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, ᶠu₃ʲ)
                ᶜuvwʲ = @. Geometry.UVWVector(ᶜuʲ)
                ᶜuvw⁰ = @. Geometry.UVWVector(ᶜu⁰)
                MatrixFields.unrolled_foreach(
                    map(tuple, q_names, ᶜw_pairs),
                ) do (q_name, (ᶜwʲ, ᶜw))
                    @inline
                    ᶜqʲ = MatrixFields.get_field(Yc.sgsʲs.:(1), q_name)
                    ᶜρq = MatrixFields.get_field(Yc, get_ρχ_name(q_name))
                    # A function broadcasts through a heap `Ref` that this
                    # nested broadcast does not elide; the 1-tuple broadcasts as
                    # a scalar without one.
                    e_int_func = (internal_energy_func(get_ρχ_name(q_name)),)
                    @. Yₜc.ρe_tot -= ᶜprecipdivᵥ(
                        CT3(
                            ᶠ∂ξ³∂x³ * (
                                ᶠρʲ * ᶠtop_bias(
                                    updraft_precip_energy_flux(
                                        ᶜqʲ, ᶜwʲ, ᶜTʲ, ᶜuvwʲ, ᶜw, ᶜT, ᶜuvw,
                                        ᶜρaʲ, ᶜρʲ, e_int_func, thp,
                                    ),
                                ) +
                                ᶠρ⁰ * ᶠtop_bias(
                                    environment_precip_energy_flux(
                                        ᶜqʲ, ᶜwʲ, ᶜρq, ᶜw, ᶜT, ᶜuvw, ᶜT⁰, ᶜuvw⁰,
                                        ᶜρ⁰, ᶜρaʲ, e_int_func, thp,
                                    ),
                                )
                            ),
                        ),
                    )
                end
            end
        else
            multi_draft_precip_energy_correction!(
                Yₜ, Y, p, thp, ᶜJ, ᶠJ, ᶜT, ᶜu, ᶜρʲs, ᶜTʲs, ᶜT⁰, ᶜp,
                ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶠ∂ξ³∂x³,
            )
        end
    end

    return nothing
end

"""
    multi_draft_precip_energy_correction!(
        Yₜ, Y, p, thp, ᶜJ, ᶠJ, ᶜT, ᶜu, ᶜρʲs, ᶜTʲs, ᶜT⁰, ᶜp,
        ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶠ∂ξ³∂x³,
    )

Correction of the grid-mean sedimentation energy flux of
`vertical_advection_of_water_tendency!` for `PrognosticEDMFX` with two or more
updrafts: the sum of the updraft fluxes (`updraft_precip_energy_flux`) plus the
environment flux, whose mass flux is the nonnegative residual of the grid-mean
flux and the sedimentation mass fluxes of all updrafts
(`environment_precip_energy_flux_from_up_flux`). One column loop per
sedimenting species. Mutates `Yₜ.c.ρe_tot` and returns `nothing`.
"""
function multi_draft_precip_energy_correction!(
    Yₜ, Y, p, thp, ᶜJ, ᶠJ, ᶜT, ᶜu, ᶜρʲs, ᶜTʲs, ᶜT⁰, ᶜp,
    ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶠ∂ξ³∂x³,
)
    # `n ≥ 2`: one column kernel per sedimenting species, summing the
    # updraft fluxes over all drafts and subtracting their total mass
    # flux from the grid-mean flux to form the environment flux.
    n = n_mass_flux_subdomains(p.atmos.turbconv_model)
    draft_vals = ntuple(Val, Val(n))
    sgs_microphysics_tracers = unrolled_filter(
        ((q_name, _, _),) -> MatrixFields.has_field(Y.c.sgsʲs.:(1), q_name),
        (
            (@name(q_lcl), @name(ᶜwₗʲs), @name(ᶜwₗ)),
            (@name(q_icl), @name(ᶜwᵢʲs), @name(ᶜwᵢ)),
            (@name(q_rai), @name(ᶜwᵣʲs), @name(ᶜwᵣ)),
            (@name(q_sno), @name(ᶜwₛʲs), @name(ᶜwₛ)),
        ),
    )
    isempty(sgs_microphysics_tracers) && return nothing
    q_names = unrolled_map(first, sgs_microphysics_tracers)
    # The per-draft tuples and grid-mean velocities of each species.
    ᶜw_pairs = unrolled_map(
        ((_, wʲs_name, w_name),) -> (
            MatrixFields.get_field(p.precomputed, wʲs_name),
            MatrixFields.get_field(p.precomputed, w_name),
        ),
        sgs_microphysics_tracers,
    )
    eps_FT = eps(eltype(thp))
    zero_FT = zero(eltype(thp))
    MatrixFields.unrolled_foreach(
        map(tuple, q_names, ᶜw_pairs),
    ) do (q_name, (ᶜwʲs_field, ᶜw_field))
        ᶜρq_field = MatrixFields.get_field(Y.c, get_ρχ_name(q_name))
        e_int_func = (internal_energy_func(get_ρχ_name(q_name)),)
        DataLayouts.foreach_column(
            Yₜ.c, Y.c, Y.f, ᶜρq_field, ᶜwʲs_field, ᶜw_field,
            ᶜJ, ᶠJ, ᶜT, ᶜu, ᶜρʲs, ᶜTʲs,
            ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶠ∂ξ³∂x³,
        ) do Yₜc, Yc, Yf, ᶜρq, ᶜwʲs, ᶜw,
        ᶜJ, ᶠJ, ᶜT, ᶜu, ᶜρʲs, ᶜTʲs,
        ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜu⁰, ᶠ∂ξ³∂x³
            ᶜρ⁰ = @. max(
                eps_FT,
                TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
            )
            ᶠρ⁰ = @. ᶠinterp(ᶜρ⁰ * ᶜJ) / ᶠJ
            ᶜuvw = @. Geometry.UVWVector(ᶜu)
            ᶜuvw⁰ = @. Geometry.UVWVector(ᶜu⁰)
            # Total updraft sedimentation mass flux and energy flux
            # over all drafts.
            ᶜup_mass_flux = @. zero_FT * ᶜρq
            ᶠup_energy_flux = @. zero_FT * ᶠρ⁰
            MatrixFields.unrolled_foreach(draft_vals) do vj
                @inline
                j = _val_int(vj)
                ᶜρʲ = ᶜρʲs.:($j)
                ᶜTʲ = ᶜTʲs.:($j)
                ᶜuʲ = ᶜdraft_velocity(Yc.uₕ, Yf.sgsʲs.:($j).u₃)
                ᶜuvwʲ = @. Geometry.UVWVector(ᶜuʲ)
                ᶜρaʲ = Yc.sgsʲs.:($j).ρa
                ᶜqʲ = MatrixFields.get_field(Yc.sgsʲs.:($j), q_name)
                ᶜwʲ = ᶜwʲs.:($j)
                ᶠρʲ = @. ᶠinterp(ᶜρʲ * ᶜJ) / ᶠJ
                @. ᶜup_mass_flux +=
                    max(zero_FT, ᶜρaʲ) * max(zero_FT, ᶜqʲ) * ᶜwʲ
                @. ᶠup_energy_flux +=
                    ᶠρʲ * ᶠtop_bias(
                        updraft_precip_energy_flux(
                            ᶜqʲ, ᶜwʲ, ᶜTʲ, ᶜuvwʲ, ᶜw, ᶜT, ᶜuvw,
                            ᶜρaʲ, ᶜρʲ, e_int_func, thp,
                        ),
                    )
            end
            @. Yₜc.ρe_tot -= ᶜprecipdivᵥ(
                CT3(
                    ᶠ∂ξ³∂x³ * (
                        ᶠup_energy_flux +
                        ᶠρ⁰ * ᶠtop_bias(
                            environment_precip_energy_flux_from_up_flux(
                                ᶜup_mass_flux, ᶜρq, ᶜw, ᶜT, ᶜuvw, ᶜT⁰,
                                ᶜuvw⁰, ᶜρ⁰, e_int_func, thp,
                            ),
                        )
                    ),
                ),
            )
        end
    end
    return nothing
end

"""
    sedimentation_kinetic_energy(w, uvw)

Return the specific kinetic energy `|uvw - w ẑ|² / 2` [J/kg] of a species that
falls at terminal velocity `w` [m/s] through air moving with the `UVWVector`
`uvw` [m/s]. The scalar counterpart of the lazy broadcast `Kin`.
"""
@inline sedimentation_kinetic_energy(w, uvw) =
    norm_sqr(Geometry.UVWVector(0, 0, -w) + uvw) / 2

"""
    updraft_precip_energy_flux(qʲ, wʲ, Tʲ, uvwʲ, w, T, uvw, ρaʲ, ρʲ, e_int_func, thp)

Return the updraft correction to the downward sedimentation energy flux per unit
updraft density, `-wʲ aʲ max(0, qʲ) Δeʲ` [m/s · J/kg], where
`aʲ = max(0, ρaʲ / ρʲ)` and

    Δeʲ = e_int(Tʲ) + Kin(wʲ, uʲ) - e_int(T) - Kin(w, u)

is the excess of the updraft specific energy over the grid-mean specific energy
that the grid-mean flux already carries; `Φ` is the same in every subdomain at
a level and cancels. `e_int_func(thp, T)` is the liquid or ice internal energy
of the species. Multiplying by the updraft density and applying `ᶠtop_bias`
gives the face flux; multiplying by `ᶜρʲ ᶜJ / ᶠJ` at level 1 gives its value
through the surface face.
"""
@inline function updraft_precip_energy_flux(
    qʲ, wʲ, Tʲ, uvwʲ, w, T, uvw, ρaʲ, ρʲ, e_int_func, thp,
)
    zero_FT = zero(w)
    aʲ_pos = max(zero_FT, draft_area(ρaʲ, ρʲ))
    Δeʲ =
        e_int_func(thp, Tʲ) + sedimentation_kinetic_energy(wʲ, uvwʲ) -
        e_int_func(thp, T) - sedimentation_kinetic_energy(w, uvw)
    return -wʲ * aʲ_pos * max(zero_FT, qʲ) * Δeʲ
end

"""
    environment_precip_energy_flux(
        qʲ, wʲ, ρq, w, T, uvw, T⁰, uvw⁰, ρ⁰, ρaʲ, e_int_func, thp,
    )

Return the environment correction to the downward sedimentation energy flux per
unit environment density, `-(w a q)⁰ Δe⁰` [m/s · J/kg], where

    Δe⁰ = e_int(T⁰) + Kin(w, u⁰) - e_int(T) - Kin(w, u)

and the environment sedimentation mass flux is the residual of the grid mean
and the updraft, `(w a q)⁰ = max(0, (max(0, ρq) w - max(0, ρaʲ) max(0, qʲ) wʲ) / ρ⁰)`.
The environment falls at the grid-mean terminal velocity `w`, since no separate
environment velocity is stored. The clamp keeps the environment flux downward
where the updraft flux exceeds the grid-mean flux; there, the subdomain fluxes
sum to more than the grid-mean flux.
"""
@inline function environment_precip_energy_flux(
    qʲ, wʲ, ρq, w, T, uvw, T⁰, uvw⁰, ρ⁰, ρaʲ, e_int_func, thp,
)
    zero_FT = zero(w)
    up_mass_flux = max(zero_FT, ρaʲ) * max(zero_FT, qʲ) * wʲ
    return environment_precip_energy_flux_from_up_flux(
        up_mass_flux, ρq, w, T, uvw, T⁰, uvw⁰, ρ⁰, e_int_func, thp,
    )
end

"""
    environment_precip_energy_flux_from_up_flux(
        up_mass_flux, ρq, w, T, uvw, T⁰, uvw⁰, ρ⁰, e_int_func, thp,
    )

Environment correction of `environment_precip_energy_flux`, given the total
updraft sedimentation mass flux `up_mass_flux = Σⱼ max(0, ρaʲ) max(0, qʲ) wʲ`
summed over all drafts.
"""
@inline function environment_precip_energy_flux_from_up_flux(
    up_mass_flux, ρq, w, T, uvw, T⁰, uvw⁰, ρ⁰, e_int_func, thp,
)
    zero_FT = zero(w)
    Δe⁰ =
        e_int_func(thp, T⁰) + sedimentation_kinetic_energy(w, uvw⁰) -
        e_int_func(thp, T) - sedimentation_kinetic_energy(w, uvw)
    waq⁰ = max(zero_FT, (max(zero_FT, ρq) * w - up_mass_flux) / ρ⁰)
    return -waq⁰ * Δe⁰
end

@inline function _sfc_sgs_species_energy_flux(
    J_ratio,
    int_qʲ,
    sfc_wʲ,
    int_ρq,
    sfc_w,
    int_T,
    int_uvw,
    int_Tʲ,
    int_uvwʲ,
    int_ρʲ,
    int_T⁰,
    int_uvw⁰,
    int_ρ⁰,
    int_ρaʲ,
    e_int_func,
    thp,
)
    return J_ratio * (
        int_ρʲ * updraft_precip_energy_flux(
            int_qʲ, sfc_wʲ, int_Tʲ, int_uvwʲ, sfc_w, int_T, int_uvw,
            int_ρaʲ, int_ρʲ, e_int_func, thp,
        ) +
        int_ρ⁰ * environment_precip_energy_flux(
            int_qʲ, sfc_wʲ, int_ρq, sfc_w, int_T, int_uvw, int_T⁰,
            int_uvw⁰, int_ρ⁰, int_ρaʲ, e_int_func, thp,
        )
    )
end

"""
    _sfc_draft_uvw(dest, Y, p, ᶠu₃ʲ)

Level-1 `UVWVector` velocity of the draft with vertical velocity `ᶠu₃ʲ`
(`ᶜdraft_velocity`): the horizontal velocity plus the mean of the draft `u₃` on
the two faces around the cell, with all three level fields placed on the space
whose metric converts the result to UVW. Evaluated into `p.scratch.c_lev1_uvwʲ`
when that scratch field exists, and lazily on `axes(dest)` otherwise.
"""
function _sfc_draft_uvw(dest, Y, p, ᶠu₃ʲ)
    on_space(x, space) = Fields.Field(Fields.field_values(x), space)
    int_uₕ_and_u₃ʲ(space) = (
        on_space(Fields.level(Y.c.uₕ, 1), space),
        on_space(Fields.level(ᶠu₃ʲ, Fields.half), space),
        on_space(Fields.level(ᶠu₃ʲ, 1 + Fields.half), space),
    )
    return if hasproperty(p.scratch, :c_lev1_uvwʲ)
        (; c_lev1_uvwʲ) = p.scratch
        (int_uₕ, int_u₃ʲ⁻, int_u₃ʲ⁺) = int_uₕ_and_u₃ʲ(axes(c_lev1_uvwʲ))
        @. c_lev1_uvwʲ = Geometry.UVWVector(
            C123(int_uₕ) + (C123(int_u₃ʲ⁻) + C123(int_u₃ʲ⁺)) / 2,
        )
        on_space(c_lev1_uvwʲ, axes(dest))
    else
        (int_uₕ, int_u₃ʲ⁻, int_u₃ʲ⁺) = int_uₕ_and_u₃ʲ(axes(dest))
        @. lazy(
            Geometry.UVWVector(
                C123(int_uₕ) + (C123(int_u₃ʲ⁻) + C123(int_u₃ʲ⁺)) / 2,
            ),
        )
    end
end

@inline _sfc_updraft_precip_energy_flux(
    J_ratio, qʲ, wʲ, Tʲ, uvwʲ, w_gs, T_gs, uvw_gs, ρaʲ, ρʲ, e_int_func, thp,
) =
    J_ratio *
    ρʲ *
    updraft_precip_energy_flux(
        qʲ, wʲ, Tʲ, uvwʲ, w_gs, T_gs, uvw_gs, ρaʲ, ρʲ, e_int_func, thp,
    )

"""
    _accumulate_sfc_sgs_updraft_energy_flux!(::Val{J}, dest, up_mass_flux, Y, p,
        ᶜρʲs, ᶜTʲs, ᶜwʲs, q_name, sfc_lev, J_ratio, sfc_w, int_T, int_uvw,
        e_int_func, thp, zero_FT)

Add the updraft surface sedimentation energy fluxes of drafts `1:J` of species
`q_name` to `dest`, and their sedimentation mass fluxes to `up_mass_flux`,
recursing at compile time over the draft index.
"""
@inline _accumulate_sfc_sgs_updraft_energy_flux!(::Val{0}, args...) = nothing
@inline function _accumulate_sfc_sgs_updraft_energy_flux!(
    ::Val{J}, dest, up_mass_flux, Y, p, ᶜρʲs, ᶜTʲs, ᶜwʲs, q_name,
    sfc_lev::SL, J_ratio, sfc_w, int_T, int_uvw, e_int_func::EF, thp, zero_FT,
) where {J, SL, EF}
    _accumulate_sfc_sgs_updraft_energy_flux!(
        Val(J - 1), dest, up_mass_flux, Y, p, ᶜρʲs, ᶜTʲs, ᶜwʲs, q_name,
        sfc_lev, J_ratio, sfc_w, int_T, int_uvw, e_int_func, thp, zero_FT,
    )
    ᶜsgsʲ = Y.c.sgsʲs.:($J)
    int_ρʲ = sfc_lev(ᶜρʲs.:($J))
    int_Tʲ = sfc_lev(ᶜTʲs.:($J))
    int_uvwʲ = _sfc_draft_uvw(dest, Y, p, Y.f.sgsʲs.:($J).u₃)
    int_ρaʲ = sfc_lev(ᶜsgsʲ.ρa)
    int_qʲ = sfc_lev(MatrixFields.get_field(ᶜsgsʲ, q_name))
    sfc_wʲ = sfc_lev(ᶜwʲs.:($J))
    @. up_mass_flux += max(zero_FT, int_ρaʲ) * max(zero_FT, int_qʲ) * sfc_wʲ
    @. dest += _sfc_updraft_precip_energy_flux(
        J_ratio, int_qʲ, sfc_wʲ, int_Tʲ, int_uvwʲ, sfc_w, int_T, int_uvw,
        int_ρaʲ, int_ρʲ, e_int_func, thp,
    )
    return nothing
end

"""
    set_sfc_sgs_precip_energy_flux!(dest, Y, p, turbconv_model, gm)

Write into the surface-level field `dest` the subdomain correction to the
bottom-face sedimentation energy flux at the Newton linearization state, summed
over the four condensate species [W/m²]. `gm` holds the surface-level grid-mean
inputs (`sfc_lev`, `J_ratio`, `int_T`, `int_uvw`, and the species' `int_ρq_*`
and `sfc_w_*`). Each term is `J_ratio (Σⱼ ρʲ fʲ + ρ⁰ f⁰)`, with `fʲ` from
`updraft_precip_energy_flux` and `f⁰` from `environment_precip_energy_flux`
(single draft) or `environment_precip_energy_flux_from_up_flux` (from the
total updraft mass flux summed over all drafts), giving the value of the column
correction flux through the surface face. Zero for every turbulence-convection
model other than `PrognosticEDMFX`, and for a `PrognosticEDMFX` whose updrafts
carry no prognostic condensate species.

The environment density is first stored in `p.scratch.sfc_precip_env_density`;
for multiple drafts, level 1 of `p.scratch.ᶜtemp_scalar` accumulates the total
updraft surface sedimentation mass flux per species; and the species terms are
added in separate broadcasts so a single fused broadcast does not exceed the
4 KiB kernel parameter limit of some GPUs.
"""
set_sfc_sgs_precip_energy_flux!(dest, Y, p, _, gm) =
    fill!(dest, zero(eltype(p.params)))
function set_sfc_sgs_precip_energy_flux!(
    dest, Y, p, ::PrognosticEDMFX{N}, gm,
) where {N}
    FT = eltype(p.params)
    zero_FT = zero(FT)
    fill!(dest, zero_FT)
    sgs_species = unrolled_filter(
        ((q_name, _, _, _, _),) ->
            MatrixFields.has_field(Y.c.sgsʲs.:(1), q_name),
        (
            (
                @name(q_lcl), @name(ᶜwₗʲs),
                gm.int_ρq_lcl, gm.sfc_wₗ, TD.internal_energy_liquid,
            ),
            (
                @name(q_icl), @name(ᶜwᵢʲs),
                gm.int_ρq_icl, gm.sfc_wᵢ, TD.internal_energy_ice,
            ),
            (
                @name(q_rai), @name(ᶜwᵣʲs),
                gm.int_ρq_rai, gm.sfc_wᵣ, TD.internal_energy_liquid,
            ),
            (
                @name(q_sno), @name(ᶜwₛʲs),
                gm.int_ρq_sno, gm.sfc_wₛ, TD.internal_energy_ice,
            ),
        ),
    )
    isempty(sgs_species) && return nothing
    (; ᶜρʲs, ᶜTʲs, ᶜp) = p.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
    ᶜu⁰ = ᶜenv_velocity(Y, p)
    (; sfc_lev, J_ratio, int_T, int_uvw) = gm
    thp = CAP.thermodynamics_params(p.params)

    int_T⁰ = sfc_lev(ᶜT⁰)
    int_uvw⁰ = if hasproperty(p.scratch, :c_lev1_uvw⁰)
        @. p.scratch.c_lev1_uvw⁰ = Geometry.UVWVector($(Fields.level(ᶜu⁰, 1)))
        Fields.Field(Fields.field_values(p.scratch.c_lev1_uvw⁰), axes(dest))
    else
        @. lazy(Geometry.UVWVector($(sfc_lev(ᶜu⁰))))
    end
    int_ρ⁰ =
        hasproperty(p.scratch, :sfc_precip_env_density) ?
        p.scratch.sfc_precip_env_density :
        Fields.Field(Fields.field_values(p.scratch.temp_field_level), axes(dest))
    eps_FT = eps(FT)
    @. int_ρ⁰ = max(
        eps_FT,
        TD.air_density(
            thp,
            int_T⁰,
            $(sfc_lev(ᶜp)),
            $(sfc_lev(ᶜq_tot_nonneg⁰)),
            $(sfc_lev(ᶜq_liq⁰)),
            $(sfc_lev(ᶜq_ice⁰)),
        ),
    )

    if N == 1
        int_ρʲ = sfc_lev(ᶜρʲs.:(1))
        int_Tʲ = sfc_lev(ᶜTʲs.:(1))
        int_uvwʲ = _sfc_draft_uvw(dest, Y, p, Y.f.sgsʲs.:(1).u₃)
        int_ρaʲ = sfc_lev(Y.c.sgsʲs.:(1).ρa)
        MatrixFields.unrolled_foreach(
            sgs_species,
        ) do (q_name, wʲs_name, int_ρq, sfc_w, e_int)
            int_qʲ = sfc_lev(MatrixFields.get_field(Y.c.sgsʲs.:(1), q_name))
            sfc_wʲ = sfc_lev(MatrixFields.get_field(p.precomputed, wʲs_name).:(1))
            # The 1-tuple broadcasts the function as a scalar without a heap
            # `Ref`.
            e_int_func = (e_int,)
            @. dest += _sfc_sgs_species_energy_flux(
                J_ratio,
                int_qʲ,
                sfc_wʲ,
                int_ρq,
                sfc_w,
                int_T,
                int_uvw,
                int_Tʲ,
                int_uvwʲ,
                int_ρʲ,
                int_T⁰,
                int_uvw⁰,
                int_ρ⁰,
                int_ρaʲ,
                e_int_func,
                thp,
            )
        end
    else
        # The total updraft mass flux of a species is accumulated in level 1 of
        # `p.scratch.ᶜtemp_scalar`, which is disjoint from `dest` and from
        # `p.scratch.ᶠtemp_field_level` (passed as `dest` by `surface_temp.jl`).
        up_mass_flux = Fields.Field(
            Fields.field_values(Fields.level(p.scratch.ᶜtemp_scalar, 1)),
            axes(dest),
        )
        MatrixFields.unrolled_foreach(
            sgs_species,
        ) do (q_name, wʲs_name, int_ρq, sfc_w, e_int)
            e_int_func = (e_int,)
            ᶜwʲs = MatrixFields.get_field(p.precomputed, wʲs_name)
            fill!(up_mass_flux, zero_FT)
            _accumulate_sfc_sgs_updraft_energy_flux!(
                Val(N), dest, up_mass_flux, Y, p, ᶜρʲs, ᶜTʲs, ᶜwʲs, q_name,
                sfc_lev, J_ratio, sfc_w, int_T, int_uvw, e_int_func, thp,
                zero_FT,
            )
            @. dest +=
                J_ratio *
                int_ρ⁰ *
                environment_precip_energy_flux_from_up_flux(
                    up_mass_flux, int_ρq, sfc_w, int_T, int_uvw, int_T⁰,
                    int_uvw⁰, int_ρ⁰, e_int_func, thp,
                )
        end
    end
    return nothing
end

@inline function _precip_lin_nt(
    thp,
    int_J,
    sfc_J,
    int_T,
    int_Φ,
    int_uvw,
    ρq_lcl_guess,
    ρq_icl_guess,
    ρq_rai_guess,
    ρq_sno_guess,
    sfc_wₗ,
    sfc_wᵢ,
    sfc_wᵣ,
    sfc_wₛ,
    sfc_wᵢ_jac,
    sfc_wᵣ_jac,
    sfc_wₛ_jac,
)
    zero_FT = zero(int_T)
    J_ratio = int_J / sfc_J
    w_lcl_base = -sfc_wₗ * J_ratio
    w_icl_base = -sfc_wᵢ * J_ratio
    w_rai_base = -sfc_wᵣ * J_ratio
    w_sno_base = -sfc_wₛ * J_ratio
    w_lcl_jac = w_lcl_base
    w_icl_jac = -sfc_wᵢ_jac * J_ratio
    w_rai_jac = -sfc_wᵣ_jac * J_ratio
    w_sno_jac = -sfc_wₛ_jac * J_ratio
    f_guess_lcl = w_lcl_base * max(zero_FT, ρq_lcl_guess)
    f_guess_icl = w_icl_base * max(zero_FT, ρq_icl_guess)
    f_guess_rai = w_rai_base * max(zero_FT, ρq_rai_guess)
    f_guess_sno = w_sno_base * max(zero_FT, ρq_sno_guess)
    e_int_liq = TD.internal_energy_liquid(thp, int_T)
    e_int_ice = TD.internal_energy_ice(thp, int_T)
    e_lcl = e_int_liq + int_Φ + sedimentation_kinetic_energy(sfc_wₗ, int_uvw)
    e_icl = e_int_ice + int_Φ + sedimentation_kinetic_energy(sfc_wᵢ, int_uvw)
    e_rai = e_int_liq + int_Φ + sedimentation_kinetic_energy(sfc_wᵣ, int_uvw)
    e_sno = e_int_ice + int_Φ + sedimentation_kinetic_energy(sfc_wₛ, int_uvw)
    f_e_sgs = zero_FT
    return (;
        w_lcl_jac,
        w_icl_jac,
        w_rai_jac,
        w_sno_jac,
        f_guess_lcl,
        f_guess_icl,
        f_guess_rai,
        f_guess_sno,
        ρq_lcl_guess,
        ρq_icl_guess,
        ρq_rai_guess,
        ρq_sno_guess,
        e_lcl,
        e_icl,
        e_rai,
        e_sno,
        f_e_sgs,
    )
end

"""
    record_stage_precipitation_linearization!(Y, p)

Cache the level-1 condensate mass densities, the bottom-face sedimentation
fluxes, the Jacobian fall speeds, the species energies, and the SGS bottom
energy-flux correction at the state `Y` into `p.scratch.sfc_precip_lin_state`.
Called from every evaluation of the implicit residual, so after a Newton solve it
holds the last iterate `U^g`, where the Jacobian of the last Newton step is also
evaluated (`update_jacobian_every = "solve"`).

The atmosphere's implicit stage tendency is `T(U^g) + J Δ` with `Δ = U* − U^g`,
so its bottom cell loses the linearized flux

    F = w_base max(0, ρq^g) + w_jac (ρq* − ρq^g)

per species, with `w_base` the level-1 terminal velocity and `w_jac` the
Jacobian fall speed (`update_sedimentation_jacobian!`: `w_base` for cloud liquid
and the column maxima of the terminal velocity for cloud ice, rain, and snow),
both scaled by `ᶜJ₁ / ᶠJ_{1/2}`. The stage-weighted accumulator
(`accumulate_stage_precipitation_surface_fluxes!`) evaluates `F` at `U*` from
this record, so the accumulated surface fluxes equal what the atmosphere loses.
The SGS
correction comes from `set_sfc_sgs_precip_energy_flux!`, which dispatches on the
turbulence-convection model. A no-op when the accumulator is not active.
"""
function record_stage_precipitation_linearization!(Y, p)
    (
        eltype(Y) === eltype(p.params) &&
        has_precip_stage_accumulator(p) &&
        MatrixFields.has_field(Y.c, @name(ρq_lcl)) &&
        MatrixFields.has_field(Y.c, @name(ρq_icl)) &&
        MatrixFields.has_field(Y.c, @name(ρq_rai)) &&
        MatrixFields.has_field(Y.c, @name(ρq_sno))
    ) || return nothing
    # A Newton iterate follows, so a solved condensate recorded earlier is stale.
    p.scratch.precip_solved_condensate_recorded[] = false

    (; params) = p
    (; ᶜΦ) = p.core
    (; ᶜT, ᶜu, ᶜwₗ, ᶜwᵢ, ᶜwᵣ, ᶜwₛ) = p.precomputed
    (; sfc_precip_lin_state) = p.scratch
    thp = CAP.thermodynamics_params(params)
    sfc_space = axes(sfc_precip_lin_state)
    sfc_lev(x) =
        Fields.Field(Fields.field_values(Fields.level(x, 1)), sfc_space)

    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J
    int_J = sfc_lev(ᶜJ)
    sfc_J = Fields.level(ᶠJ, Fields.half)
    J_ratio = @. lazy(int_J / sfc_J)

    int_ρq_lcl = sfc_lev(Y.c.ρq_lcl)
    int_ρq_icl = sfc_lev(Y.c.ρq_icl)
    int_ρq_rai = sfc_lev(Y.c.ρq_rai)
    int_ρq_sno = sfc_lev(Y.c.ρq_sno)
    int_T = sfc_lev(ᶜT)
    int_Φ = sfc_lev(ᶜΦ)
    @. p.scratch.c_lev1_uvw = Geometry.UVWVector($(Fields.level(ᶜu, 1)))
    int_uvw = Fields.Field(Fields.field_values(p.scratch.c_lev1_uvw), sfc_space)
    sfc_wₗ = sfc_lev(ᶜwₗ)
    sfc_wᵢ = sfc_lev(ᶜwᵢ)
    sfc_wᵣ = sfc_lev(ᶜwᵣ)
    sfc_wₛ = sfc_lev(ᶜwₛ)

    # TODO: Replace the three 3D `fill_column_max!` scans with level-1
    # `Operators.column_reduce!(max, ...)` (skipping explicit-stage and
    # diagnostic calls), and reuse `sfc_precip_lin_state` in
    # `surface_precipitation_tendency!` for `SlabOceanTemperature`.
    fill_column_max!(p.scratch.ᶜtemp_scalar_3, ᶜwᵣ)
    sfc_wᵣ_jac = sfc_lev(p.scratch.ᶜtemp_scalar_3)
    fill_column_max!(p.scratch.ᶜtemp_scalar_4, ᶜwₛ)
    sfc_wₛ_jac = sfc_lev(p.scratch.ᶜtemp_scalar_4)
    fill_column_max!(p.scratch.ᶜtemp_scalar_5, ᶜwᵢ)
    sfc_wᵢ_jac = sfc_lev(p.scratch.ᶜtemp_scalar_5)

    # `_precip_lin_nt` computes the linearization fields from the pointwise
    # inputs so each input `Field` enters the broadcast kernel once (staying
    # within the 4 KiB CUDA kernel parameter limit).
    @. sfc_precip_lin_state = _precip_lin_nt(
        thp,
        int_J,
        sfc_J,
        int_T,
        int_Φ,
        int_uvw,
        int_ρq_lcl,
        int_ρq_icl,
        int_ρq_rai,
        int_ρq_sno,
        sfc_wₗ,
        sfc_wᵢ,
        sfc_wᵣ,
        sfc_wₛ,
        sfc_wᵢ_jac,
        sfc_wᵣ_jac,
        sfc_wₛ_jac,
    )
    gm = (;
        sfc_lev, J_ratio, int_T, int_uvw,
        int_ρq_lcl, int_ρq_icl, int_ρq_rai, int_ρq_sno,
        sfc_wₗ, sfc_wᵢ, sfc_wᵣ, sfc_wₛ,
    )
    set_sfc_sgs_precip_energy_flux!(
        sfc_precip_lin_state.f_e_sgs,
        Y,
        p,
        p.atmos.turbconv_model,
        gm,
    )
    return nothing
end

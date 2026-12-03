"""
    zero_diagonal_blocks(Y, row_names, col_names; exclude = Returns(false))

Zero-initialized `DiagonalMatrixRow` Jacobian blocks on the cell centers of `Y`
for the pairs of `row_names` and `col_names`, leaving out the pairs for which
`exclude(row_name, col_name)` is true.

# Returns

`Tuple` of `(row_name, col_name) => block` pairs.
"""
function zero_diagonal_blocks(Y, row_names, col_names; exclude = Returns(false))
    FT = Spaces.undertype(axes(Y.c))
    function zero_block()
        block = similar(Y.c, DiagonalMatrixRow{FT})
        fill!(parent(block), zero(FT))
        return block
    end
    return unrolled_flatmap(row_names) do row_name
        unrolled_map(
            col_name -> (row_name, col_name) => zero_block(),
            unrolled_filter(
                col_name -> !exclude(row_name, col_name),
                col_names,
            ),
        )
    end
end

"""
    implicit_microphysics_jacobian_blocks(Y, atmos)

Allocate the zero-initialized diagonal vapor-coupling blocks of implicit 1M
microphysics, which `update_implicit_microphysics_jacobian!` populates:

  - `(ρq_μ, ρq_tot)` for the grid-mean condensate masses `ρq_μ`;
  - under `PrognosticEDMFX`, `(q_μʲ, q_totʲ)` for the updraft condensates, and
    the lower-triangular `(ρq_μ, q_totʲ)` and `(ρq_μ, q_νʲ)` (`ν ≠ μ`) blocks
    that couple each grid-mean condensate row to the updraft water columns.

The couplings between the condensate species of one water block,
`(ρq_μ, ρq_ν)` and `(q_μʲ, q_νʲ)` with `ν ≠ μ`, are implied by the
`(·, q_tot)` blocks through the matrix convention of `_WaterCoupledSolve`,
which applies them without stored blocks. The tridiagonal `(ρq_μ, q_μʲ)` blocks
are allocated by `sgs_advection_jacobian_blocks`. Returns `()` unless
`atmos.microphysics_model` is a `NonEquilibriumMicrophysics1M`.

# Returns

`Tuple` of `(row_name, col_name) => block` pairs.
"""
function implicit_microphysics_jacobian_blocks(Y, atmos)
    atmos.microphysics_model isa NonEquilibriumMicrophysics1M || return ()
    gs_mass_names = unrolled_map(center_state_name, sedimenting_mass_names(Y))
    gs_qt_name = @name(c.ρq_tot)
    gs_blocks =
        MatrixFields.has_field(Y, gs_qt_name) ?
        zero_diagonal_blocks(Y, gs_mass_names, (gs_qt_name,)) : ()
    sgs_qt_name = @name(c.sgsʲs.:(1).q_tot)
    atmos.turbconv_model isa PrognosticEDMFX &&
    MatrixFields.has_field(Y, sgs_qt_name) || return gs_blocks
    sgs_mass_names =
        unrolled_map(sgs_state_name, sedimenting_sgs_mass_names(Y))
    gs_names_with_updraft = unrolled_filter(
        name -> MatrixFields.has_field(Y, get_χʲ_name_from_ρχ_name(name)),
        gs_mass_names,
    )
    return (
        gs_blocks...,
        zero_diagonal_blocks(Y, sgs_mass_names, (sgs_qt_name,))...,
        zero_diagonal_blocks(
            Y,
            gs_names_with_updraft,
            (sgs_qt_name, sgs_mass_names...);
            exclude = (gs_name, sgs_name) ->
                sgs_name === get_χʲ_name_from_ρχ_name(gs_name),
        )...,
    )
end

"""
    update_implicit_microphysics_jacobian!(matrix, Y, p, dtγ)

Add Jacobian contributions for implicit 1M condensation, sublimation, rain
evaporation, and snow sublimation/deposition.

For cloud liquid/ice, adds `−dtγ / τ` to the `(ρq_lcl, ρq_lcl)` and
`(ρq_icl, ρq_icl)` diagonals (and the matching `sgsʲs.:(1).q_lcl` / `q_icl`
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

 2. Vapor-coupling cross-terms with `ρq_tot` / `q_totʲ` (plus lower-triangular
    `(ρq_μ, q_totʲ)` and `(ρq_μ, q_νʲ)` blocks under `PrognosticEDMFX`) are
    included. The couplings across the condensate species of one water block,
    `A[μ, ν] = -A[μ, q_tot]` for `ν ≠ μ`, are applied by `_WaterCoupledSolve`
    through its matrix convention and have no blocks. Cross-terms with `ρe_tot`
    and `mseʲ` are omitted (1M phase changes leave `ρ`, `ρq_tot`, and `ρe_tot`
    unchanged, while `Γ` uses the isobaric psychrometric approximation along
    the phase-change direction).

 3. The grid-mean vapor coupling of `ρq_lcl`, `ρq_icl`, and `ρq_rai` is gated
    on `not_quadrature(p.atmos.sgs_quadrature)`, while that of `ρq_sno` and of
    the updraft species, whose rates are evaluated at the updraft mean, is
    always active. With SGS quadrature, cloud liquid and ice condense or
    evaporate, and rain evaporates, on the nodes on one side of saturation, so
    the integrated rates respond to `q_tot` in proportion to the fraction of
    those nodes, and the saturation test at the cell mean can place a partly
    cloudy cell in the wrong regime. The cell-mean coefficients `c_lcl`,
    `c_icl`, and `c_rai` then misstate the coupling, and these rows keep their
    diagonal damping alone. The snow rate `C · S_rel` has the same slope in
    deposition and sublimation, so the cell-mean `c_sno` applies on either side
    of ice saturation. The snow coupling also keeps vapor unchanged in the
    linear solve when snow sediments: sedimentation changes `ρq_sno` and
    `ρq_tot` by the same amount, and for such increments the
    `(ρq_sno, ρq_tot)` block cancels the vapor part `-dtγ c_sno` of the
    diagonal. A snow row without the block damps the sedimentation increment
    of `ρq_sno` relative to that of `ρq_tot`, by a factor that grows with
    `dtγ c_sno`, and the difference appears as a vapor change.
"""
function update_implicit_microphysics_jacobian!(matrix, Y, p, dtγ)
    MatrixFields.has_field(Y, @name(c.ρq_lcl)) || return nothing
    p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M || return nothing
    mp_i = CAP.microphysics_1m_implicit_params(p.params)
    thp = CAP.thermodynamics_params(p.params)
    procs = mp_i.processes
    tm = p.atmos.turbconv_model
    is_edmf = tm isa PrognosticEDMFX
    has_sgs_mf = is_edmf && p.atmos.edmfx_model.sgs_mass_flux
    q_names = (@name(q_lcl), @name(q_icl), @name(q_rai), @name(q_sno))
    (gs_qt_name, sgs_qt_name) = (@name(c.ρq_tot), @name(c.sgsʲs.:(1).q_tot))
    sgs_mass_names =
        is_edmf ? unrolled_map(sgs_state_name, sedimenting_sgs_mass_names(Y)) : ()
    ρχ_name(χ_name) = center_state_name(get_ρχ_name(χ_name))
    is_implicit((χ_name, process)) =
        !isnothing(process) && MatrixFields.has_field(Y, ρχ_name(χ_name))
    species = (
        (@name(q_lcl), procs.cloud_liquid_formation),
        (@name(q_icl), procs.cloud_ice_formation),
        (@name(q_rai), procs.rain_condensation_evaporation),
        (@name(q_sno), procs.snow_deposition_sublimation),
    )
    χ_names = unrolled_map(first, unrolled_filter(is_implicit, species))
    isempty(χ_names) && return nothing
    ∂ᶜρχ_diags =
        unrolled_map(χ_name -> matrix[ρχ_name(χ_name), ρχ_name(χ_name)], χ_names)
    # The grid-mean vapor-coupling block of each species, in a tuple that is
    # empty when the coupling is turned off.
    ∂ᶜρχ_∂ᶜρq_tots = unrolled_map(χ_names) do χ_name
        not_quadrature(p.atmos.sgs_quadrature) || χ_name === @name(q_sno) ?
        (matrix[ρχ_name(χ_name), gs_qt_name],) : ()
    end

    # Under PrognosticEDMFX the grid-mean implicit tendency cache is never
    # populated, so the grid-mean blocks use the environment state and the
    # environment tendency.
    if is_edmf
        (; ᶜp, ᶜTʲs, ᶜρʲs) = p.precomputed
        (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
        (; ᶜmp_tendency_implicit⁰, ᶜmp_tendency_implicitʲs) = p.precomputed
        draft_state = draft_thermo_state_function(p)
        ∂ᶜχʲ_diags = unrolled_map(χ_names) do χ_name
            matrix[sgs_state_name(χ_name), sgs_state_name(χ_name)]
        end
        ∂ᶜρχ_∂ᶜχʲs = unrolled_map(χ_names) do χ_name
            matrix[ρχ_name(χ_name), sgs_state_name(χ_name)]
        end
        ∂ᶜχʲ_∂ᶜq_totʲs = unrolled_map(χ_names) do χ_name
            matrix[sgs_state_name(χ_name), sgs_qt_name]
        end
        ∂ᶜρχ_∂ᶜq_totʲs = unrolled_map(χ_names) do χ_name
            matrix[ρχ_name(χ_name), sgs_qt_name]
        end
        # The couplings of each grid-mean row to the other updraft condensates.
        ∂ᶜρχ_∂ᶜqʲs = unrolled_map(χ_names) do χ_name
            unrolled_map(
                col_name -> matrix[ρχ_name(χ_name), col_name],
                unrolled_filter(
                    col_name -> col_name !== sgs_state_name(χ_name),
                    sgs_mass_names,
                ),
            )
        end
        DataLayouts.foreach_point(
            ∂ᶜρχ_diags, ∂ᶜχʲ_diags, ∂ᶜρχ_∂ᶜχʲs, ∂ᶜρχ_∂ᶜρq_tots, ∂ᶜχʲ_∂ᶜq_totʲs,
            ∂ᶜρχ_∂ᶜq_totʲs, ∂ᶜρχ_∂ᶜqʲs, Y.c,
            ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜmp_tendency_implicit⁰,
            ᶜTʲs.:(1), ᶜρʲs.:(1), ᶜmp_tendency_implicitʲs.:(1), p.core.ᶜΦ,
        ) do ∂ᶜρχ_diags, ∂ᶜχʲ_diags, ∂ᶜρχ_∂ᶜχʲs, ∂ᶜρχ_∂ᶜρq_tots, ∂ᶜχʲ_∂ᶜq_totʲs,
        ∂ᶜρχ_∂ᶜq_totʲs, ∂ᶜρχ_∂ᶜqʲs, Yc,
        ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰, ᶜmp_tendency⁰,
        ᶜTʲ, ᶜρʲ, ᶜmp_tendencyʲ, ᶜΦ
            (zero_FT, ϵ_FT) = (zero(eltype(ᶜp)), eps(eltype(ᶜp)))
            ᶜρ⁰ = @. max(
                ϵ_FT,
                TD.air_density(thp, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
            )
            ᶜρa⁰ = @. ρa⁰(Yc.ρ, Yc.sgsʲs, tm)
            ᶜsgsʲ = Yc.sgsʲs.:(1)
            ᶜq_tot_nonnegʲ = @. thermo_q_tot_nonneg(draft_state(ᶜsgsʲ, ᶜΦ, ᶜp))
            ᶜq⁰s = unrolled_map(q_names) do χ_name
                @inline
                ᶜρχ = MatrixFields.get_field(Yc, get_ρχ_name(χ_name))
                @. specific_env_value(χ_name, ᶜρχ, Yc.ρ, Yc.sgsʲs, ᶜρa⁰, tm)
            end
            ᶜqʲs = unrolled_map(χ_name -> MatrixFields.get_field(ᶜsgsʲ, χ_name), q_names)
            state⁰ = (ᶜρ⁰, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq⁰s..., ᶜmp_tendency⁰)
            stateʲ = (ᶜρʲ, ᶜTʲ, ᶜq_tot_nonnegʲ, ᶜqʲs..., ᶜmp_tendencyʲ)
            ᶜr⁰s = unrolled_map(χ_names) do χ_name
                @inline
                @. implicit_mp_rate(χ_name, mp_i, thp, state⁰...)
            end
            ᶜrʲs = unrolled_map(χ_names) do χ_name
                @inline
                @. implicit_mp_rate(χ_name, mp_i, thp, stateʲ...)
            end
            MatrixFields.unrolled_foreach(
                χ_names, ∂ᶜρχ_diags, ∂ᶜχʲ_diags, ∂ᶜρχ_∂ᶜχʲs, ∂ᶜρχ_∂ᶜρq_tots,
                ∂ᶜχʲ_∂ᶜq_totʲs, ∂ᶜρχ_∂ᶜq_totʲs, ∂ᶜρχ_∂ᶜqʲs, ᶜr⁰s, ᶜrʲs,
            ) do χ_name, ∂ᶜρχ, ∂ᶜχʲ, ∂ᶜρχ_∂ᶜχʲ, ∂ᶜρχ_∂ᶜρq_tot, ∂ᶜχʲ_∂ᶜq_totʲ,
            ∂ᶜρχ_∂ᶜq_totʲ, ∂ᶜρχ_∂ᶜqʲ_blocks, ᶜr⁰, ᶜrʲ
                @inline
                @. ∂ᶜρχ += DiagonalMatrixRow(dtγ * ᶜr⁰)
                @. ∂ᶜχʲ += DiagonalMatrixRow(dtγ * ᶜrʲ)
                if has_sgs_mf
                    @. ∂ᶜρχ_∂ᶜχʲ += DiagonalMatrixRow(dtγ * ᶜsgsʲ.ρa * (ᶜrʲ - ᶜr⁰))
                else
                    @. ∂ᶜρχ_∂ᶜχʲ = TridiagonalMatrixRow(
                        zero_FT, dtγ * ᶜsgsʲ.ρa * (ᶜrʲ - ᶜr⁰), zero_FT,
                    )
                end
                ᶜc⁰ =
                    isempty(∂ᶜρχ_∂ᶜρq_tot) ? (@. zero(ᶜr⁰)) :
                    (@. -implicit_mp_vapor_coupling(χ_name, mp_i, thp, state⁰...))
                MatrixFields.unrolled_foreach(∂ᶜρχ_∂ᶜρq_tot) do ∂ᶜρχ_∂ᶜρq_tot
                    @inline
                    @. ∂ᶜρχ_∂ᶜρq_tot = DiagonalMatrixRow(dtγ * ᶜc⁰)
                end
                ᶜcʲ = @. -implicit_mp_vapor_coupling(χ_name, mp_i, thp, stateʲ...)
                @. ∂ᶜχʲ_∂ᶜq_totʲ = DiagonalMatrixRow(dtγ * ᶜcʲ)
                @. ∂ᶜρχ_∂ᶜq_totʲ = DiagonalMatrixRow(dtγ * ᶜsgsʲ.ρa * (ᶜcʲ - ᶜc⁰))
                MatrixFields.unrolled_foreach(∂ᶜρχ_∂ᶜqʲ_blocks) do ∂ᶜρχ_∂ᶜqʲ
                    @inline
                    @. ∂ᶜρχ_∂ᶜqʲ = DiagonalMatrixRow(-dtγ * ᶜsgsʲ.ρa * (ᶜcʲ - ᶜc⁰))
                end
            end
        end
    else
        (; ᶜT, ᶜq_tot_nonneg, ᶜmp_tendency_implicit) = p.precomputed
        DataLayouts.foreach_point(
            ∂ᶜρχ_diags, ∂ᶜρχ_∂ᶜρq_tots, Y.c, ᶜT, ᶜq_tot_nonneg, ᶜmp_tendency_implicit,
        ) do ∂ᶜρχ_diags, ∂ᶜρχ_∂ᶜρq_tots, Yc, ᶜT, ᶜq_tot_nonneg, ᶜmp_tendency
            ᶜqs = unrolled_map(q_names) do χ_name
                @inline
                ᶜρχ = MatrixFields.get_field(Yc, get_ρχ_name(χ_name))
                @. specific(ᶜρχ, Yc.ρ)
            end
            state = (Yc.ρ, ᶜT, ᶜq_tot_nonneg, ᶜqs..., ᶜmp_tendency)
            MatrixFields.unrolled_foreach(
                χ_names, ∂ᶜρχ_diags, ∂ᶜρχ_∂ᶜρq_tots,
            ) do χ_name, ∂ᶜρχ, ∂ᶜρχ_∂ᶜρq_tot
                @inline
                ᶜr = @. implicit_mp_rate(χ_name, mp_i, thp, state...)
                @. ∂ᶜρχ += DiagonalMatrixRow(dtγ * ᶜr)
                MatrixFields.unrolled_foreach(∂ᶜρχ_∂ᶜρq_tot) do ∂ᶜρχ_∂ᶜρq_tot
                    @inline
                    ᶜc = @. -implicit_mp_vapor_coupling(χ_name, mp_i, thp, state...)
                    @. ∂ᶜρχ_∂ᶜρq_tot = DiagonalMatrixRow(dtγ * ᶜc)
                end
            end
        end
    end
    return nothing
end

"""
    implicit_mp_rate(χ_name, mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend)

Linearized rate `r` of the implicit 1M tendency of the species `χ_name`, as used
by `update_implicit_microphysics_jacobian!`, where `tend` holds the implicit 1M
tendencies at the same state.
"""
@inline implicit_mp_rate(
    ::MatrixFields.FieldName{(:q_lcl,)},
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend,
) = -inv(_implicit_mp_τ_lcl(mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno))
@inline implicit_mp_rate(
    ::MatrixFields.FieldName{(:q_icl,)},
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend,
) =
    -inv(
        _implicit_mp_τ_icl(
            mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend.dq_icl_dt,
        ),
    )
@inline implicit_mp_rate(
    ::MatrixFields.FieldName{(:q_rai,)},
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend,
) = _implicit_mp_evap_cond_rai(mp, tend.dq_rai_dt, q_rai, thp, ρ, T)
@inline implicit_mp_rate(
    ::MatrixFields.FieldName{(:q_sno,)},
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend,
) = _implicit_mp_subl_dep_sno(mp, tend.dq_sno_dt, q_sno, thp, ρ, T)

"""
    implicit_mp_vapor_coupling(χ_name, mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend)

Vapor-saturation coupling coefficient `-c ≤ 0` of the implicit 1M tendency of
the species `χ_name`, with the arguments of `implicit_mp_rate`.
"""
@inline implicit_mp_vapor_coupling(
    ::MatrixFields.FieldName{(:q_lcl,)},
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend,
) = _implicit_mp_lcl_vapor_coupling(mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno)
@inline implicit_mp_vapor_coupling(
    ::MatrixFields.FieldName{(:q_icl,)},
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend,
) = _implicit_mp_icl_vapor_coupling(
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend.dq_icl_dt,
)
@inline implicit_mp_vapor_coupling(
    ::MatrixFields.FieldName{(:q_rai,)},
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend,
) = _implicit_mp_rai_vapor_coupling(mp, tend.dq_rai_dt, q_rai, thp, ρ, T)
@inline implicit_mp_vapor_coupling(
    ::MatrixFields.FieldName{(:q_sno,)},
    mp, thp, ρ, T, q_tot, q_lcl, q_icl, q_rai, q_sno, tend,
) = _implicit_mp_sno_vapor_coupling(mp, tend.dq_sno_dt, q_sno, thp, ρ, T)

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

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
    atmos.turbconv_model isa PrognosticEDMFX &&
    MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_tot)) || return gs_blocks
    n_sgs = n_mass_flux_subdomains(atmos.turbconv_model)
    sed_sgs = sedimenting_sgs_mass_names(Y)
    per_draft = unrolled_map(StaticOneTo(n_sgs)) do j
        @inline
        vj = Val(j)
        sgs_qt_name = sgs_state_name(@name(q_tot), vj)
        sgs_mass_names = unrolled_map(nm -> sgs_state_name(nm, vj), sed_sgs)
        gs_names_with_updraft = unrolled_filter(
            name -> MatrixFields.has_field(Y, get_χʲ_name_from_ρχ_name(name, vj)),
            gs_mass_names,
        )
        return (
            zero_diagonal_blocks(Y, sgs_mass_names, (sgs_qt_name,))...,
            zero_diagonal_blocks(
                Y,
                gs_names_with_updraft,
                (sgs_qt_name, sgs_mass_names...);
                exclude = (gs_name, sgs_name) ->
                    sgs_name === get_χʲ_name_from_ρχ_name(gs_name, vj),
            )...,
        )
    end
    return (gs_blocks..., _flatten_tuples(per_draft)...)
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
to every updraft column `j ∈ 1:n` via `∂Yₜ_ρq / ∂qʲ = ρaʲ (rʲ − r⁰)`, accumulated
into `(c.ρq_x, c.sgsʲs.:(j).q_x)` so a stiff updraft rate `rʲ` with inactive
environment `r⁰ = 0` maps `Δρq_x = ρaʲ Δq_xʲ` without perturbing `q_x⁰`.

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
        foreach_draft(p.atmos.turbconv_model) do vj
            MatrixFields.unrolled_foreach((
                (has_cond, @name(c.ρq_lcl), sgs_state_name(@name(q_lcl), vj)),
                (has_subl, @name(c.ρq_icl), sgs_state_name(@name(q_icl), vj)),
                (has_evap, @name(c.ρq_rai), sgs_state_name(@name(q_rai), vj)),
                (has_subl_sno, @name(c.ρq_sno), sgs_state_name(@name(q_sno), vj)),
            )) do (active, gs_n, sgs_n)
                if !active &&
                   MatrixFields.has_field(Y, gs_n) &&
                   MatrixFields.has_field(Y, sgs_n)
                    off_b = matrix[gs_n, sgs_n]
                    @. off_b = TridiagonalMatrixRow(z_FT, z_FT, z_FT)
                end
            end
        end
    end
    gs_qt_name = @name(c.ρq_tot)
    has_gs_qt = MatrixFields.has_field(Y, gs_qt_name)
    use_gs_cloud_vapor_coupling = not_quadrature(p.atmos.sgs_quadrature)
    if has_gs_qt
        MatrixFields.unrolled_foreach((
            (has_cond && use_gs_cloud_vapor_coupling, @name(c.ρq_lcl)),
            (has_subl && use_gs_cloud_vapor_coupling, @name(c.ρq_icl)),
            (has_evap && use_gs_cloud_vapor_coupling, @name(c.ρq_rai)),
            (has_subl_sno, @name(c.ρq_sno)),
        )) do (active, gs_n)
            if !active && MatrixFields.has_field(Y, gs_n)
                @. matrix[gs_n, gs_qt_name] = DiagonalMatrixRow(z_FT)
            end
            return nothing
        end
    end
    sed_sgs_local = is_edmf ? sedimenting_sgs_mass_names(Y) : ()
    has_sgs_qt = is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_tot))
    if has_sgs_qt && !isempty(sed_sgs_local)
        foreach_draft(p.atmos.turbconv_model) do vj
            sgs_qt_name = sgs_state_name(@name(q_tot), vj)
            sgs_mass_names = unrolled_map(nm -> sgs_state_name(nm, vj), sed_sgs_local)
            MatrixFields.unrolled_foreach((
                (has_cond, @name(c.ρq_lcl), sgs_state_name(@name(q_lcl), vj)),
                (has_subl, @name(c.ρq_icl), sgs_state_name(@name(q_icl), vj)),
                (has_evap, @name(c.ρq_rai), sgs_state_name(@name(q_rai), vj)),
                (has_subl_sno, @name(c.ρq_sno), sgs_state_name(@name(q_sno), vj)),
            )) do (active, gs_n, sgs_n)
                if !active && MatrixFields.has_field(Y, sgs_n)
                    @. matrix[sgs_n, sgs_qt_name] = DiagonalMatrixRow(z_FT)
                    if MatrixFields.has_field(Y, gs_n)
                        @. matrix[gs_n, sgs_qt_name] = DiagonalMatrixRow(z_FT)
                        MatrixFields.unrolled_foreach(sgs_mass_names) do col_n
                            col_n === sgs_n && return nothing
                            @. matrix[gs_n, col_n] = DiagonalMatrixRow(z_FT)
                        end
                    end
                end
            end
        end
    end
    (has_cond || has_subl || has_evap || has_subl_sno) || return nothing
    thp = CAP.thermodynamics_params(p.params)
    # TODO: Fuse the per-species scratch evaluations with the matrix block
    # updates to reduce kernel launches.
    ᶜr⁰ = p.scratch.ᶜtemp_scalar
    ᶜrʲ = p.scratch.ᶜtemp_scalar_2
    ᶜcʲ = p.scratch.ᶜtemp_scalar_3
    ᶜc⁰ = p.scratch.ᶜtemp_scalar_4

    # State inputs for the grid-mean Jacobian blocks. Under PrognosticEDMFX the
    # grid-mean implicit tendency cache is never populated; use environment state
    # and the environment tendency instead.
    if is_edmf
        (; ᶜp) = p.precomputed
        (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(Y, p)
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
            if has_gs_qt
                ∂ᶜρq_lcl_err_∂ᶜρq_tot = matrix[@name(c.ρq_lcl), gs_qt_name]
                @. ∂ᶜρq_lcl_err_∂ᶜρq_tot = DiagonalMatrixRow(dtγ * ᶜc⁰)
            end
        else
            @. ᶜc⁰ = z_FT
        end
        if is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_lcl))
            let ᶜρʲs = p.precomputed.ᶜρʲs
                foreach_draft(p.atmos.turbconv_model) do vj
                    χ = sgs_state_name(@name(q_lcl), vj)
                    sgs_qt_name = sgs_state_name(@name(q_tot), vj)
                    sgs_mass_names =
                        unrolled_map(nm -> sgs_state_name(nm, vj), sed_sgs_local)
                    sgsʲ = _draft_field(Y.c.sgsʲs, vj)
                    ᶜρʲ = _draft_field(ᶜρʲs, vj)
                    (; ᶜTʲ, ᶜq_tot_nonnegʲ) = ᶜdraft_thermo_fields(Y, p, vj)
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
                        @. matrix[χ, sgs_qt_name] = DiagonalMatrixRow(dtγ * ᶜcʲ)
                        _set_edmf_gs_vapor_coupling_blocks!(
                            matrix, @name(c.ρq_lcl), χ, sgs_qt_name, sgs_mass_names,
                            sgsʲ.ρa, ᶜcʲ, ᶜc⁰, dtγ,
                        )
                    end
                end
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
            if has_gs_qt
                ∂ᶜρq_icl_err_∂ᶜρq_tot = matrix[@name(c.ρq_icl), gs_qt_name]
                @. ∂ᶜρq_icl_err_∂ᶜρq_tot = DiagonalMatrixRow(dtγ * ᶜc⁰)
            end
        else
            @. ᶜc⁰ = z_FT
        end
        if is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_icl))
            let ᶜρʲs = p.precomputed.ᶜρʲs,
                ᶜmp_tendency_implicitʲs = p.precomputed.ᶜmp_tendency_implicitʲs

                foreach_draft(p.atmos.turbconv_model) do vj
                    χ = sgs_state_name(@name(q_icl), vj)
                    sgs_qt_name = sgs_state_name(@name(q_tot), vj)
                    sgs_mass_names =
                        unrolled_map(nm -> sgs_state_name(nm, vj), sed_sgs_local)
                    sgsʲ = _draft_field(Y.c.sgsʲs, vj)
                    ᶜρʲ = _draft_field(ᶜρʲs, vj)
                    (; ᶜTʲ, ᶜq_tot_nonnegʲ) = ᶜdraft_thermo_fields(Y, p, vj)
                    ᶜtendʲ = _draft_field(ᶜmp_tendency_implicitʲs, vj)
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
                        @. matrix[χ, sgs_qt_name] = DiagonalMatrixRow(dtγ * ᶜcʲ)
                        _set_edmf_gs_vapor_coupling_blocks!(
                            matrix, @name(c.ρq_icl), χ, sgs_qt_name, sgs_mass_names,
                            sgsʲ.ρa, ᶜcʲ, ᶜc⁰, dtγ,
                        )
                    end
                end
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
            if has_gs_qt
                ∂ᶜρq_rai_err_∂ᶜρq_tot = matrix[@name(c.ρq_rai), gs_qt_name]
                @. ∂ᶜρq_rai_err_∂ᶜρq_tot = DiagonalMatrixRow(dtγ * ᶜc⁰)
            end
        else
            @. ᶜc⁰ = z_FT
        end
        if is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_rai))
            let ᶜTʲs = p.precomputed.ᶜTʲs, ᶜρʲs = p.precomputed.ᶜρʲs,
                ᶜmp_tendency_implicitʲs = p.precomputed.ᶜmp_tendency_implicitʲs

                foreach_draft(p.atmos.turbconv_model) do vj
                    χ = sgs_state_name(@name(q_rai), vj)
                    sgs_qt_name = sgs_state_name(@name(q_tot), vj)
                    sgs_mass_names =
                        unrolled_map(nm -> sgs_state_name(nm, vj), sed_sgs_local)
                    sgsʲ = _draft_field(Y.c.sgsʲs, vj)
                    ᶜρʲ = _draft_field(ᶜρʲs, vj)
                    ᶜTʲ = _draft_field(ᶜTʲs, vj)
                    ᶜtendʲ = _draft_field(ᶜmp_tendency_implicitʲs, vj)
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
                        @. matrix[χ, sgs_qt_name] = DiagonalMatrixRow(dtγ * ᶜcʲ)
                        _set_edmf_gs_vapor_coupling_blocks!(
                            matrix, @name(c.ρq_rai), χ, sgs_qt_name, sgs_mass_names,
                            sgsʲ.ρa, ᶜcʲ, ᶜc⁰, dtγ,
                        )
                    end
                end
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
        if has_gs_qt
            ∂ᶜρq_sno_err_∂ᶜρq_tot = matrix[@name(c.ρq_sno), gs_qt_name]
            @. ∂ᶜρq_sno_err_∂ᶜρq_tot = DiagonalMatrixRow(dtγ * ᶜc⁰)
        end
        if is_edmf && MatrixFields.has_field(Y, @name(c.sgsʲs.:(1).q_sno))
            let ᶜTʲs = p.precomputed.ᶜTʲs, ᶜρʲs = p.precomputed.ᶜρʲs,
                ᶜmp_tendency_implicitʲs = p.precomputed.ᶜmp_tendency_implicitʲs

                foreach_draft(p.atmos.turbconv_model) do vj
                    χ = sgs_state_name(@name(q_sno), vj)
                    sgs_qt_name = sgs_state_name(@name(q_tot), vj)
                    sgs_mass_names =
                        unrolled_map(nm -> sgs_state_name(nm, vj), sed_sgs_local)
                    sgsʲ = _draft_field(Y.c.sgsʲs, vj)
                    ᶜρʲ = _draft_field(ᶜρʲs, vj)
                    ᶜTʲ = _draft_field(ᶜTʲs, vj)
                    ᶜtendʲ = _draft_field(ᶜmp_tendency_implicitʲs, vj)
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
                        @. matrix[χ, sgs_qt_name] = DiagonalMatrixRow(dtγ * ᶜcʲ)
                        _set_edmf_gs_vapor_coupling_blocks!(
                            matrix, @name(c.ρq_sno), χ, sgs_qt_name, sgs_mass_names,
                            sgsʲ.ρa, ᶜcʲ, ᶜc⁰, dtγ,
                        )
                    end
                end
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

@inline function _set_edmf_gs_vapor_coupling_blocks!(
    matrix, gs_n, sgs_n, qt_name, sgs_mass_names, ᶜρaʲ, ᶜcʲ, ᶜc⁰, dtγ,
)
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

"""
    EDMFExtraScalarTwoStreamSweep{HasDiff, FT}

Column sweep that advances one or more scalars carried by the updraft in
addition to `mse`, `q_tot`, and the 1-moment species (number concentrations,
rime variables, passive tracers) and their grid-mean counterparts by the
two-stream transport, from the updraft area and relative mass fluxes that
`EDMFUpdraftPicardSweep` left in the scratch fields. Factors the shared updraft
and environment tridiagonal matrices once per column and reuses them across all
scalars in the batch. `HasDiff` selects vertical diffusion of the scalar;
precipitating species take `HasDiff = false`.

# Fields

  - `updraft_kh_factor`: updraft diffusivity as a fraction of `ᶠK_h`
  - `Δt`: (sub)step [s]
  - `has_env_diff`, `has_updraft_diff`: the environment and the updraft
    scalar diffuse vertically
  - `sgsflux_upw_mode`: upwinding code of the SGS flux (`_sgsflux_upw_mode`)
  - `updraft_upw_mode`: upwinding code of the updraft scalar
    (`_updraft_upw_mode`)
"""
struct EDMFExtraScalarTwoStreamSweep{HasDiff, FT} <: ColumnSweep
    updraft_kh_factor::FT
    Δt::FT
    has_env_diff::Bool
    has_updraft_diff::Bool
    sgsflux_upw_mode::Int8
    updraft_upw_mode::Int8
end

@inline _edmf_extra_batch_solve_cols!(
    ::Tuple{}, ::Tuple{}, ::Val, args...,
) = nothing
@inline function _edmf_extra_batch_solve_cols!(
    χ1_cols::Tuple{Any, Vararg{Any}},
    ρχ_cols::Tuple{Any, Vararg{Any}},
    ::Val{HasDiff},
    ᶜρa1_fv,
    ρa1_in,
    ρa0_in,
    ρa0_new,
    V1_fv,
    ε_tot_fv,
    JF1_rel_fv,
    JF0_rel_fv,
    G1_fv,
    G0_fv,
    jf_extra_fv,
    α_face_fv,
    A0_fv,
    ᶜJ_fv,
    ᶠz_fv,
    χ1_in,
    χ0_in,
    wk,
    factored_u,
    factored_e,
    Δt::FT,
    nz::Int,
    sgsflux_upw_mode::Int8,
    updraft_upw_mode::Int8,
) where {HasDiff, FT}
    ᶜχ1_fv = Fields.field_values(first(χ1_cols))
    ᶜρχ_fv = Fields.field_values(first(ρχ_cols))
    @inbounds for k in 1:nz
        χ1_p, χ0_p =
            _entry_updraft_env(ᶜχ1_fv[k], ᶜρχ_fv[k], ρa1_in[k], ρa0_in[k])
        χ1_in[k] = χ1_p
        χ0_in[k] = χ0_p
    end
    _solve_and_commit_edmf_var!(
        ᶜχ1_fv,
        ᶜρχ_fv,
        χ1_in,
        A0_fv,
        α_face_fv,
        ᶜρχ_fv,
        χ1_in,
        χ0_in,
        ᶜρa1_fv,
        ρa0_new,
        V1_fv,
        ε_tot_fv,
        JF1_rel_fv,
        JF0_rel_fv,
        G1_fv,
        G0_fv,
        jf_extra_fv,
        ᶜJ_fv,
        ᶠz_fv,
        wk,
        Δt,
        nz,
        (;
            apply_diff = HasDiff,
            apply_sfc = false,
            has_jf_extra = false,
            save_x0 = false,
            limit_pos = true,
        ),
        _no_surface_source(FT),
        sgsflux_upw_mode,
        updraft_upw_mode,
        false,
        χ1_in,
        factored_u,
        factored_e,
    )
    @inbounds for k in 1:nz
        J_k = ᶜJ_fv[k]
        ᶜρχ_fv[k] -= (Δt / J_k) * (A0_fv[k + 1] - A0_fv[k])
    end
    _repair_nonneg_col!(ᶜρχ_fv, ᶜχ1_fv, ᶜρa1_fv, ᶜJ_fv, nz)
    return _edmf_extra_batch_solve_cols!(
        Base.tail(χ1_cols),
        Base.tail(ρχ_cols),
        Val(HasDiff),
        ᶜρa1_fv,
        ρa1_in,
        ρa0_in,
        ρa0_new,
        V1_fv,
        ε_tot_fv,
        JF1_rel_fv,
        JF0_rel_fv,
        G1_fv,
        G0_fv,
        jf_extra_fv,
        α_face_fv,
        A0_fv,
        ᶜJ_fv,
        ᶠz_fv,
        χ1_in,
        χ0_in,
        wk,
        factored_u,
        factored_e,
        Δt,
        nz,
        sgsflux_upw_mode,
        updraft_upw_mode,
    )
end

@inline function (sw::EDMFExtraScalarTwoStreamSweep{HasDiff})(
    χ1_cols::Tuple,
    ρχ_cols::Tuple,
    Yc_col,
    geom_col,
    pre_col,
    scratch_s_col,
) where {HasDiff}
    FT = typeof(sw.Δt)
    Δt = sw.Δt

    ᶜρa1_fv = Fields.field_values(Yc_col.sgsʲs.:(1).ρa)
    ᶜJ_fv = Fields.field_values(geom_col.ᶜJ)
    ᶠlg_fv = Fields.field_values(geom_col.ᶠlg)
    ᶠz_fv = Fields.field_values(geom_col.ᶠz)
    ᶠK_h_fv = Fields.field_values(pre_col.ᶠK_h)

    ρa1_in = Fields.field_values(scratch_s_col.ρa1_in)
    ρa0_in = Fields.field_values(scratch_s_col.ρa0_in)
    ε_tot_fv = Fields.field_values(scratch_s_col.ρa1_prev)
    ρa0_new = Fields.field_values(scratch_s_col.ρa0_new)
    V1_fv = Fields.field_values(scratch_s_col.JF1)
    JF1_rel_fv = Fields.field_values(scratch_s_col.JF1_rel)
    JF0_rel_fv = Fields.field_values(scratch_s_col.JF0_rel)
    α_face_fv = Fields.field_values(scratch_s_col.α_face)

    Φ1_fv = _face_local_buf(FT, ᶜρa1_fv)
    G0_fv = _face_local_buf(FT, ᶜρa1_fv)
    G1_fv = _face_local_buf(FT, ᶜρa1_fv)
    A0_fv = _face_local_buf(FT, ᶜρa1_fv)
    jf_extra_fv = _face_local_buf(FT, ᶜρa1_fv)

    u1_inv_piv = _col_local_buf(FT, ᶜρa1_fv)
    u1_norm_upper = _col_local_buf(FT, ᶜρa1_fv)
    u1_lower = _col_local_buf(FT, ᶜρa1_fv)
    e0_inv_piv = _col_local_buf(FT, ᶜρa1_fv)
    e0_norm_upper = _col_local_buf(FT, ᶜρa1_fv)
    e0_lower = _col_local_buf(FT, ᶜρa1_fv)
    diag0_fv = _col_local_buf(FT, ᶜρa1_fv)
    upper0_fv = _col_local_buf(FT, ᶜρa1_fv)
    r1_blk = _col_local_buf(FT, ᶜρa1_fv)
    r0_blk = _col_local_buf(FT, ᶜρa1_fv)
    x0_blk = _col_local_buf(FT, ᶜρa1_fv)
    χ1_in = _col_local_buf(FT, ᶜρa1_fv)
    χ0_in = _col_local_buf(FT, ᶜρa1_fv)

    nz = Spaces.nlevels(axes(Yc_col.ρ))

    _compute_edmf_face_conductances!(
        G0_fv,
        G1_fv,
        ρa0_new,
        ᶜρa1_fv,
        ᶠlg_fv,
        ᶠK_h_fv,
        sw.updraft_kh_factor,
        nz,
        HasDiff,
        sw.has_env_diff,
        sw.has_updraft_diff,
    )

    _factor_edmf_updraft_matrix!(
        u1_inv_piv,
        u1_norm_upper,
        u1_lower,
        V1_fv,
        G1_fv,
        ε_tot_fv,
        ᶜρa1_fv,
        ᶜJ_fv,
        Δt,
        nz,
        HasDiff,
        false,
        zero(FT),
        sw.updraft_upw_mode,
    )
    _factor_edmf_env_matrix!(
        e0_inv_piv,
        e0_norm_upper,
        e0_lower,
        ρa0_new,
        JF0_rel_fv,
        G0_fv,
        ᶜJ_fv,
        Δt,
        nz,
        HasDiff,
    )

    wk = (;
        diag0 = diag0_fv,
        upper0 = upper0_fv,
        Φ1 = Φ1_fv,
        r1 = r1_blk,
        r0 = r0_blk,
        x0 = x0_blk,
    )
    factored_u = (u1_inv_piv, u1_norm_upper, u1_lower)
    factored_e = (e0_inv_piv, e0_norm_upper, e0_lower)
    _edmf_extra_batch_solve_cols!(
        χ1_cols,
        ρχ_cols,
        Val(HasDiff),
        ᶜρa1_fv,
        ρa1_in,
        ρa0_in,
        ρa0_new,
        V1_fv,
        ε_tot_fv,
        JF1_rel_fv,
        JF0_rel_fv,
        G1_fv,
        G0_fv,
        jf_extra_fv,
        α_face_fv,
        A0_fv,
        ᶜJ_fv,
        ᶠz_fv,
        χ1_in,
        χ0_in,
        wk,
        factored_u,
        factored_e,
        Δt,
        nz,
        sw.sgsflux_upw_mode,
        sw.updraft_upw_mode,
    )
    return nothing
end

@inline (sw::EDMFExtraScalarTwoStreamSweep)(
    ᶜχ1_col,
    ᶜρχ_col,
    Yc_col,
    geom_col,
    pre_col,
    scratch_s_col,
) = sw((ᶜχ1_col,), (ᶜρχ_col,), Yc_col, geom_col, pre_col, scratch_s_col)

# Launch extra SGS scalar two-stream solves for one `(HasDiff, updraft_upw_mode)`
# group, batching up to 4 scalar pairs per kernel launch to stay well below the
# GPU kernel parameter limit while sharing matrix factorizations.
@inline _launch_edmf_extra_scalar_group!(
    ::Tuple{}, ::Val, args...,
) = nothing
function _launch_edmf_extra_scalar_group!(
    names::Tuple{Any, Vararg{Any}},
    ::Val{HasDiff},
    Y,
    extra_geom,
    extra_pre,
    scratch_s,
    kh_fac::FT,
    Δt_FT::FT,
    has_env_diff::Bool,
    has_updraft_diff::Bool,
    sgsflux_upw_mode::Int8,
    updraft_upw_mode::Int8,
) where {HasDiff, FT}
    sw_batch = EDMFExtraScalarTwoStreamSweep{HasDiff, FT}(
        kh_fac,
        Δt_FT,
        has_env_diff,
        has_updraft_diff,
        sgsflux_upw_mode,
        updraft_upw_mode,
    )
    _launch_edmf_extra_scalar_chunks!(
        names, sw_batch, Y, extra_geom, extra_pre, scratch_s,
    )
    return nothing
end

@inline _launch_edmf_extra_scalar_chunks!(::Tuple{}, args...) = nothing
function _launch_edmf_extra_scalar_chunks!(
    names::Tuple{Any, Vararg{Any}},
    sw_batch,
    Y,
    extra_geom,
    extra_pre,
    scratch_s,
)
    if length(names) <= 4
        χ1_fields = unrolled_map(
            χ_name -> MatrixFields.get_field(Y.c.sgsʲs.:(1), χ_name), names,
        )
        ρχ_fields = unrolled_map(
            χ_name -> MatrixFields.get_field(Y.c, get_ρχ_name(χ_name)), names,
        )
        DataLayouts.foreach_column(
            sw_batch,
            χ1_fields,
            ρχ_fields,
            Y.c,
            extra_geom,
            extra_pre,
            scratch_s;
            shmem = Val(:none),
        )
    else
        c1, c2, c3, c4, rest... = names
        _launch_edmf_extra_scalar_chunks!(
            (c1, c2, c3, c4),
            sw_batch,
            Y,
            extra_geom,
            extra_pre,
            scratch_s,
        )
        _launch_edmf_extra_scalar_chunks!(
            rest, sw_batch, Y, extra_geom, extra_pre, scratch_s,
        )
    end
    return nothing
end

"""
    _run_edmf_twostream_sweeps!(
        Val(HasBlend), Val(HasTailEntr), Y, p, geom, pre, edmf, scratch, opts,
    )

Build the `EDMFUpdraftPicardSweep` and the `EDMFTwoStreamScalarSweep` of one
(sub)step and run each over all columns. `HasBlend` and `HasTailEntr` are the
run-time switches of `_launch_edmf_twostream!`; the remaining type parameters
of the sweeps follow from the types of the state `Y`, of the model `p.atmos`,
and of `pre` (which holds `ᶠF̃` when the mass flux of the vertical transport
defines the relative SGS flux).
"""
@noinline function _run_edmf_twostream_sweeps!(
    ::Val{HasBlend},
    ::Val{HasTailEntr},
    Y,
    p,
    geom,
    pre,
    edmf,
    scratch,
    opts,
) where {HasBlend, HasTailEntr}
    FT = typeof(opts.Δt_FT)
    (; turbconv_params, thermo_params, rayleigh_sponge, params) = opts
    (; microphysics_model, numerics) = p.atmos
    dev = ClimaComms.device(Y.c)

    HasQ = MatrixFields.has_field(Y.c, @name(ρq_tot))
    HasNonEquil =
        HasQ &&
        microphysics_model isa NonEquilibriumMicrophysics &&
        MatrixFields.has_field(Y.c.sgsʲs.:(1), @name(q_lcl))
    FtildeMode = hasproperty(pre, :ᶠF̃) ? :gm_flux : :none
    SgsUpwMode = _sgsflux_upw_mode(numerics.edmfx_sgsflux_upwinding)
    UpdUpwMode = _updraft_upw_mode(numerics.edmfx_mse_humidity_upwinding)

    vthermo = _fold(dev, thermo_params)
    cmp =
        microphysics_model isa NonEquilibriumMicrophysics1M ?
        _fold(dev, CAP.cloud_formation_1m_params(params)) : nothing
    a_min = FT(CAP.min_area(turbconv_params))
    updraft_kh_factor = FT(CAP.edmfx_updraft_kh_diffusion_factor(turbconv_params))
    T_min_sgs = FT(CAP.T_min_sgs(params))
    sw_picard = EDMFUpdraftPicardSweep{
        HasQ,
        HasNonEquil,
        FtildeMode,
        HasTailEntr,
        UpdUpwMode,
        typeof(turbconv_params),
        typeof(vthermo),
        typeof(cmp),
        typeof(rayleigh_sponge),
        FT,
    }(
        turbconv_params,
        vthermo,
        cmp,
        rayleigh_sponge,
        FT(CAP.max_area(turbconv_params)),
        a_min,
        FT(CAP.pressure_normalmode_buoy_coeff1(turbconv_params)),
        FT(CAP.pressure_normalmode_drag_coeff(turbconv_params)),
        FT(CAP.pressure_drag_plume_radius_slope(turbconv_params)),
        FT(CAP.pressure_drag_plume_radius_max(turbconv_params)),
        FT(opts.f_tail),
        FT(CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params)),
        FT(CAP.detr_buoy_coeff(turbconv_params)),
        FT(CAP.entr_detr_buoy_inv_tau_max(turbconv_params)),
        FT(CAP.detr_massflux_vertdiv_coeff(turbconv_params)),
        updraft_kh_factor,
        T_min_sgs,
        opts.Δt_FT,
        opts.z_max,
        opts.has_sfc,
        opts.is_standalone,
        opts.is_prescribed_sfc,
        opts.advection_test,
        opts.has_nh_drag,
        opts.has_sgs_mass_flux,
        opts.has_updraft_diff,
        opts.n_picard,
    )
    sw_scalar = EDMFTwoStreamScalarSweep{
        HasQ,
        HasNonEquil,
        HasBlend,
        HasTailEntr,
        SgsUpwMode,
        UpdUpwMode,
        typeof(vthermo),
        typeof(cmp),
        FT,
    }(
        vthermo,
        cmp,
        a_min,
        updraft_kh_factor,
        FT(tke_dissipation_coefficient(turbconv_params)),
        FT(CAP.condensation_evaporation_timescale(params)),
        FT(CAP.sublimation_deposition_timescale(params)),
        T_min_sgs,
        opts.Δt_FT,
        opts.has_sfc,
        opts.is_standalone,
        opts.is_prescribed_sfc,
        opts.has_env_diff,
        opts.has_updraft_diff,
        opts.use_const_tau,
        opts.couple_updraft_cond,
    )
    # Each launch passes only the fields its sweep reads, so that the kernel
    # arguments stay within the 4 KiB parameter limit of sm_60 GPUs.
    geom_picard = (;
        geom.ᶠdz,
        geom.ᶠuₕ³,
        geom.ᶜΦ,
        geom.ᶠgradᵥ_ᶜΦ,
        geom.ᶜgradᵥ_ᶠΦ,
    )
    pre_picard = if FtildeMode === :gm_flux
        (; pre.ᶜK, pre.ᶜp, pre.ᶠK_h, pre.ᶜT1, pre.sfc, pre.ᶠF̃)
    else
        (; pre.ᶜK, pre.ᶜp, pre.ᶠK_h, pre.ᶜT1, pre.sfc, pre.ᶠu3_gm)
    end
    edmf_picard_base = (;
        edmf.ᶜT0,
        edmf.ᶜρ1,
        edmf.ᶜρ_diff1,
        edmf.ᶜρ_ref_excess,
        edmf.ᶜevs1,
        edmf.ᶜenr1,
        edmf.sfc_mf_src,
        edmf.sfc_mse_buoy,
        edmf.sfc_qt_buoy,
    )
    edmf_picard = if HasTailEntr
        merge(
            edmf_picard_base,
            (;
                edmf.ᶜqt0,
                edmf.ᶜql0,
                edmf.ᶜqi0,
                edmf.ᶜTT,
                edmf.ᶜqq,
                edmf.ᶜcorr,
            ),
        )
    else
        edmf_picard_base
    end
    DataLayouts.foreach_column(
        sw_picard,
        Y.c,
        Y.f,
        geom_picard,
        pre_picard,
        edmf_picard,
        scratch;
        shmem = Val(:none),
    )
    geom_scalar = (; geom.ᶠlg, geom.ᶜΦ)
    pre_scalar = (; pre.ᶜK, pre.ᶜp, pre.ᶠK_h, pre.ᶜT1, pre.sfc)
    edmf_scalar_base = (;
        edmf.ᶜK1,
        edmf.ᶜK0,
        edmf.ᶜT0,
        edmf.ᶜρ1,
        edmf.sfc_mf_src,
        edmf.sfc_mse_buoy,
        edmf.sfc_qt_buoy,
    )
    edmf_scalar = if HasBlend
        merge(edmf_scalar_base, (; edmf.ᶜl_mix, edmf.ᶜsgs_moments))
    else
        edmf_scalar_base
    end
    DataLayouts.foreach_column(
        sw_scalar,
        Y.c,
        geom_scalar,
        pre_scalar,
        edmf_scalar,
        scratch;
        shmem = Val(:none),
        maxregs = Val(128),
    )
    return nothing
end

"""
    _launch_edmf_twostream!(
        Val(HasBlend), Y, p, geom, pre, edmf, scratch, opts,
    )

Run the EDMF two-stream sweeps (`_run_edmf_twostream_sweeps!`) for the two
switches that depend on run-time values: the blended cloud-species flux
(`HasBlend`, on when `edmfx_model.sgs_diffusive_flux`, non-equilibrium cloud
species, and `blended_cloud_species_flux(Y, p)` are all active) and the tail
entrainment (on when `tail_entrainment_fields` returns fields, which follows
the parameter `f_tail`). Each branch passes the fields its switch reads and a
literal `Val`, so the sweeps specialize on the switches without dynamic
dispatch.
"""
function _launch_edmf_twostream!(
    has_blend::Val,
    Y,
    p,
    geom,
    pre,
    edmf,
    scratch,
    opts,
)
    tail_fields = tail_entrainment_fields(p, opts.f_tail)
    if isempty(tail_fields)
        _run_edmf_twostream_sweeps!(
            has_blend, Val(false), Y, p, geom, pre, edmf, scratch, opts,
        )
    else
        edmf_tail = (;
            ᶜqt0 = tail_fields[2],
            ᶜql0 = tail_fields[3],
            ᶜqi0 = tail_fields[4],
            ᶜTT = tail_fields[5],
            ᶜqq = tail_fields[6],
            ᶜcorr = tail_fields[7],
        )
        _run_edmf_twostream_sweeps!(
            has_blend, Val(true), Y, p, geom, pre, merge(edmf, edmf_tail),
            scratch, opts,
        )
    end
    return nothing
end

"""
    step_edmf_and_env_turbulence!(
        Y,
        p,
        t,
        Δt;
        ᶠF̃ = nothing,
        couple_updraft_condensation = false,
    )

Advance `PrognosticEDMFX` updraft momentum and area (`u₃ʲ ≥ 0`,
`ρaʲ ∈ [0, a_max ρʲ]`), intensive updraft scalars (`mseʲ`, `q_totʲ`,
condensates, and extra SGS tracers) in advective form, and grid-mean scalars in
conservative flux-divergence form with shared-limiter Zalesak FCT. When
`couple_updraft_condensation` is `true` under `NonEquilibriumMicrophysics1M`,
updraft cloud liquid and ice phase relaxation is coupled into the implicit
updraft scalar solve. Remaining updraft microphysics and sedimentation run in
`step_coupled_microphysics_sedimentation!`.

No-op when `turbconv_model` is not `PrognosticEDMFX`.
"""
function step_edmf_and_env_turbulence!(
    Y,
    p,
    t,
    Δt;
    ᶠF̃ = nothing,
    couple_updraft_condensation::Bool = false,
)
    p.atmos.turbconv_model isa PrognosticEDMFX || return nothing

    (; turbconv_model, edmfx_model) = p.atmos
    n = n_mass_flux_subdomains(turbconv_model)
    n == 0 && return nothing
    n == 1 || error("step_edmf_and_env_turbulence! supports a single updraft")

    FT = Spaces.undertype(axes(Y.c))
    Δt_FT = FT(Δt)
    turbconv_params = CAP.turbconv_params(p.params)
    thermo_params = CAP.thermodynamics_params(p.params)

    has_q_tot = MatrixFields.has_field(Y.c, @name(ρq_tot))
    has_nonequil =
        has_q_tot &&
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics &&
        MatrixFields.has_field(Y.c.sgsʲs.:(1), @name(q_lcl))
    has_sfc = !p.atmos.disable_surface_flux_tendency
    is_standalone = p.atmos.surface.flux_scheme !== nothing
    is_prescribed_sfc = _is_prescribed_sfc_flux(p.atmos.surface.flux_scheme)
    has_nh_drag = edmfx_model.nh_pressure
    has_sgs_mass_flux = edmfx_model.sgs_mass_flux
    rayleigh_sponge = p.atmos.rayleigh_sponge
    has_env_diff = edmfx_model.sgs_diffusive_flux
    has_updraft_diff = edmfx_model.sgs_diffusive_flux && edmfx_model.vertical_diffusion
    has_blend = has_env_diff && has_nonequil && blended_cloud_species_flux(Y, p)
    use_const_tau = CAP.sgs_cloud_species_constant_timescales(p.params) > 0

    ᶜlg = Fields.local_geometry_field(Y.c)
    ᶜJ = ᶜlg.J
    ᶠlg = Fields.local_geometry_field(Y.f)
    ᶠdz = Fields.Δz_field(axes(Y.f))
    ᶠz = Fields.coordinate_field(Y.f).z
    z_max = !isnothing(rayleigh_sponge) ? FT(Spaces.z_max(axes(ᶠz))) : zero(FT)
    ᶠuₕ³ = p.scratch.ᶠtemp_CT3
    @. ᶠuₕ³ = $compute_ᶠuₕ³(Y.c.uₕ, Y.c.ρ)

    geom = (;
        ᶠlg,
        ᶠdz,
        ᶠuₕ³,
        p.core.ᶜΦ,
        p.core.ᶠgradᵥ_ᶜΦ,
        p.core.ᶜgradᵥ_ᶠΦ,
    )
    pre_gm = (;
        p.precomputed.ᶜK,
        p.precomputed.ᶜp,
        p.precomputed.ᶠK_h,
        ᶜT1 = p.precomputed.ᶜTʲs.:(1),
        ᶠu3_gm = p.precomputed.ᶠu³,
        sfc = Fields.field_values(p.precomputed.sfc_conditions),
    )
    pre = isnothing(ᶠF̃) ? pre_gm : merge(pre_gm, (; ᶠF̃))
    # The draft kinetic energy at the start of the step, which the scalar sweep
    # reads after the velocity sweep has updated the draft velocity.
    ᶜK1 = Fields.Field(p.scratch.temp_data, axes(Y.c))
    ᶜK1 .= compute_kinetic(Y.c.uₕ, Y.f.sgsʲs.:(1).u₃)
    edmf = (;
        ᶜK1,
        ᶜK0 = p.precomputed.ᶜK⁰,
        ᶜT0 = p.precomputed.ᶜT⁰,
        ᶜρ1 = p.precomputed.ᶜρʲs.:(1),
        ᶜρ_diff1 = p.precomputed.ᶜρ_diffʲs.:(1),
        p.precomputed.ᶜρ_ref_excess,
        ᶜevs1 = p.precomputed.ᶜentr_vel_scaleʲs.:(1),
        ᶜenr1 = p.precomputed.ᶜentr_nonvel_rateʲs.:(1),
        sfc_mf_src = Fields.field_values(
            Fields.level(p.precomputed.sfc_mass_flux_sourceʲs.:(1), 1),
        ),
        sfc_mse_buoy = Fields.field_values(
            Fields.level(p.precomputed.sfc_mse_buoyantʲs.:(1), 1),
        ),
        sfc_qt_buoy = Fields.field_values(
            Fields.level(p.precomputed.sfc_q_tot_buoyantʲs.:(1), 1),
        ),
    )

    # Inter-sweep scratch passed from `EDMFUpdraftPicardSweep` to
    # `EDMFTwoStreamScalarSweep` and `EDMFExtraScalarTwoStreamSweep`.
    scratch_edmf = (;
        ρa1_in = p.scratch.ᶜtemp_scalar,
        ρa0_in = p.scratch.ᶜtemp_scalar_2,
        ρa1_prev = p.scratch.ᶜtemp_scalar_3,     # holds `ε_tot`
        ρa0_new = p.scratch.ᶜtemp_scalar_4,
        E_col = p.scratch.ᶜtemp_scalar_5,        # holds updraft buoyancy work
        empty_reg = p.scratch.ᶜtemp_scalar_7,    # holds tail-entrainment `q_tot` source
        # `JF1` holds contravariant draft volume flux `V1`.
        JF1 = p.scratch.ᶠtemp_scalar,
        JF1_rel = p.scratch.ᶠtemp_scalar_2,
        JF0_rel = p.scratch.ᶠtemp_UVW.components.data.:1,
        # `α_face` holds SGS flux weight `W1`.
        α_face = p.scratch.ᶠtemp_UVWxUVW.components.data.:1,
    )
    sgsflux_upw_mode =
        _sgsflux_upw_mode(p.atmos.numerics.edmfx_sgsflux_upwinding)
    updraft_upw_mode =
        _updraft_upw_mode(p.atmos.numerics.edmfx_mse_humidity_upwinding)
    updraft_tr_upw_mode =
        _updraft_upw_mode(p.atmos.numerics.edmfx_tracer_upwinding)
    n_picard = Int8(p.atmos.edmfx_model.updraft_picard_rounds)
    couple_updraft_cond =
        couple_updraft_condensation &&
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M
    f_tail = FT(CAP.edmf_tail_entr_fraction(p.params))
    opts = (;
        turbconv_params,
        thermo_params,
        rayleigh_sponge,
        params = p.params,
        Δt_FT,
        f_tail,
        z_max,
        has_sfc,
        is_standalone,
        is_prescribed_sfc,
        advection_test = p.atmos.advection_test,
        has_nh_drag,
        has_sgs_mass_flux,
        has_env_diff,
        has_updraft_diff,
        use_const_tau,
        couple_updraft_cond,
        n_picard,
    )

    # Updraft velocity and area, then updraft and grid-mean scalars. The
    # blended cloud-species flux reads the mixing length and the SGS moments.
    if has_blend
        edmf_blend =
            merge(edmf, (; p.precomputed.ᶜl_mix, p.precomputed.ᶜsgs_moments))
        _launch_edmf_twostream!(
            Val(true), Y, p, geom, pre, edmf_blend, scratch_edmf, opts,
        )
    else
        _launch_edmf_twostream!(
            Val(false), Y, p, geom, pre, edmf, scratch_edmf, opts,
        )
    end

    # Extra SGS tracers carried by sgsʲs.:(1) (2M/P3 number/rime and passive
    # chemistry tracers, before MomentumVDiff overwrites `ᶠtemp_scalar`).
    extra_names = unrolled_filter(sgs_tracer_names(Y)) do χ_name
        !(
            χ_name == @name(q_lcl) ||
            χ_name == @name(q_icl) ||
            χ_name == @name(q_rai) ||
            χ_name == @name(q_sno)
        ) && MatrixFields.has_field(Y.c, get_ρχ_name(χ_name))
    end
    if !isempty(extra_names)
        extra_geom = (; ᶜJ, ᶠlg, ᶠz)
        extra_pre = (; p.precomputed.ᶠK_h)
        kh_fac = FT(CAP.edmfx_updraft_kh_diffusion_factor(turbconv_params))
        is_water_num = χ_name -> (χ_name == @name(n_lcl) || χ_name == @name(n_rai))
        is_precip_name =
            χ_name -> (χ_name, get_ρχ_name(χ_name)) in precipitation_species
        water_diff =
            unrolled_filter(n -> is_water_num(n) && !is_precip_name(n), extra_names)
        water_nodiff =
            unrolled_filter(n -> is_water_num(n) && is_precip_name(n), extra_names)
        tr_diff =
            unrolled_filter(n -> !is_water_num(n) && !is_precip_name(n), extra_names)
        tr_nodiff =
            unrolled_filter(n -> !is_water_num(n) && is_precip_name(n), extra_names)
        _launch_edmf_extra_scalar_group!(
            water_diff,
            Val(true),
            Y,
            extra_geom,
            extra_pre,
            scratch_edmf,
            kh_fac,
            Δt_FT,
            has_env_diff,
            has_updraft_diff,
            sgsflux_upw_mode,
            updraft_upw_mode,
        )
        _launch_edmf_extra_scalar_group!(
            water_nodiff,
            Val(false),
            Y,
            extra_geom,
            extra_pre,
            scratch_edmf,
            kh_fac,
            Δt_FT,
            false,
            false,
            sgsflux_upw_mode,
            updraft_upw_mode,
        )
        _launch_edmf_extra_scalar_group!(
            tr_diff,
            Val(true),
            Y,
            extra_geom,
            extra_pre,
            scratch_edmf,
            kh_fac,
            Δt_FT,
            has_env_diff,
            has_updraft_diff,
            sgsflux_upw_mode,
            updraft_tr_upw_mode,
        )
        _launch_edmf_extra_scalar_group!(
            tr_nodiff,
            Val(false),
            Y,
            extra_geom,
            extra_pre,
            scratch_edmf,
            kh_fac,
            Δt_FT,
            false,
            false,
            sgsflux_upw_mode,
            updraft_tr_upw_mode,
        )
    end

    # Momentum diffusion (`uₕ`) and Robin/Neumann surface drag.
    if !p.atmos.advection_test &&
       (has_env_diff || has_sfc) &&
       !disable_momentum_vertical_diffusion(p.atmos.vertical_diffusion)
        ᶠw_u = p.scratch.ᶠtemp_scalar
        if has_env_diff
            @. ᶠw_u = ᶠinterp(Y.c.ρ) * p.precomputed.ᶠK_u
        else
            fill!(ᶠw_u, zero(FT))
        end
        is_standalone = p.atmos.surface.flux_scheme !== nothing
        mom_geom = (; ᶜlg = Fields.local_geometry_field(Y.c), ᶠlg)
        mom_weights = (; ᶠw_u)
        sw_mom = MomentumVDiffColumnSweep{false, FT}(
            Δt_FT, has_sfc, is_standalone,
        )
        DataLayouts.foreach_column(
            sw_mom,
            Y.c,
            Y.f,
            mom_geom,
            mom_weights,
            p.precomputed.sfc_conditions;
            shmem = Val(:none),
        )
    end

    # Diffuse scalars absent from `sgsʲs` (such as grid-scale P3 rime/number
    # or passive tracers) down their grid-mean gradients with `ᶠinterp(ρ) ᶠK_h`.
    # They share one factored matrix.
    is_gm_only =
        ((χ_name, ρχ_name),) ->
            !MatrixFields.has_field(Y.c.sgsʲs.:(1), χ_name) &&
            MatrixFields.has_field(Y.c, ρχ_name)
    if has_env_diff && unrolled_any(is_gm_only, edmfx_diffused_scalars(Y))
        passive_geom = (; ᶜJ, ᶠlg)
        passive_scratch = (;
            inv_pivot = p.scratch.ᶜtemp_scalar_3,
            offdiag = p.scratch.ᶜtemp_scalar_4,
        )
        ᶠw_env = p.scratch.ᶠtemp_scalar
        @. ᶠw_env = ᶠinterp(Y.c.ρ) * p.precomputed.ᶠK_h
        env_weights = (; ᶠw_h = ᶠw_env)
        DataLayouts.foreach_column(
            DiffusionFactorColumnSweep{FT}(Δt_FT),
            Y.c,
            passive_geom,
            env_weights,
            passive_scratch;
            shmem = Val(:none),
        )
        sw_passive = PassiveScalarVDiffColumnSweep{false, FT}(Δt_FT)
        MatrixFields.unrolled_foreach(edmfx_diffused_scalars(Y)) do names
            is_gm_only(names) || return nothing
            ᶜρχ = MatrixFields.get_field(Y.c, names[2])
            DataLayouts.foreach_column(
                sw_passive,
                ᶜρχ,
                passive_geom,
                env_weights,
                passive_scratch;
                shmem = Val(:none),
            )
        end
    end

    # Refresh grid-mean, draft, and environment velocities and thermodynamics.
    set_implicit_precomputed_quantities_core!(Y, p, t)

    return nothing
end

"""
    EDMFExtraScalarTwoStreamSweep{HasDiff, UpwMode, GMOrder, FT}

Column sweep that advances one or more updraft scalars in addition to `mse`,
`q_tot`, and the 1-moment species (number concentrations, rime variables,
passive tracers) and their grid-mean counterparts by the two-stream transport,
from the updraft area and relative mass fluxes that `EDMFUpdraftPicardSweep`
left in the scratch fields. Factors the shared updraft and environment
tridiagonal matrices once per column and reuses them across all scalars in the
batch. `HasDiff` selects vertical diffusion of the scalar;
precipitating species take `HasDiff = false`. `UpwMode` is the upwinding code
of the updraft scalar and the SGS flux (`_edmfx_upw_mode`), and `GMOrder` the
environment reconstruction order (`_gm_env_order`), as in
`EDMFTwoStreamScalarSweep`.

# Fields

  - `updraft_kh_factor`: updraft diffusivity as a fraction of `ᶠK_h`
  - `Δt`: (sub)step [s]
  - `has_env_diff`, `has_updraft_diff`: the environment and the updraft
    scalar diffuse vertically
"""
struct EDMFExtraScalarTwoStreamSweep{HasDiff, UpwMode, GMOrder, FT} <:
       ColumnSweep
    updraft_kh_factor::FT
    Δt::FT
    has_env_diff::Bool
    has_updraft_diff::Bool
end

# The `(HasQ, HasNonEquil, UpwMode, GMOrder)` type parameters of the EDMF sweeps
# from the `modes` entry of the launch options, which carries them in the type
# domain.
@inline _edmf_sweep_modes(::Val{Modes}) where {Modes} = Modes

@inline _edmf_extra_batch_solve_cols!(::Tuple{}, ::Tuple{}, ::Val, ctx) = nothing
@inline function _edmf_extra_batch_solve_cols!(
    χ1_cols::Tuple{Any, Vararg{Any}},
    ρχ_cols::Tuple{Any, Vararg{Any}},
    ::Val{HasDiff},
    ctx,
) where {HasDiff}
    (; ᶜρa1_fv, A0_fv, ᶜJ_fv, Δt, nz) = ctx
    ᶜχ1_fv = first(χ1_cols)
    ᶜρχ_fv = first(ρχ_cols)
    _edmf_species_entry!(ᶜχ1_fv, ᶜρχ_fv, ctx)
    _solve_edmf_passive_species!(ᶜχ1_fv, ᶜρχ_fv, A0_fv, ctx, HasDiff)
    _commit_fct_and_repair_nonneg!(ᶜρχ_fv, ᶜχ1_fv, A0_fv, ᶜρa1_fv, ᶜJ_fv, Δt, nz)
    return _edmf_extra_batch_solve_cols!(
        Base.tail(χ1_cols), Base.tail(ρχ_cols), Val(HasDiff), ctx,
    )
end

@inline function (sw::EDMFExtraScalarTwoStreamSweep{HasDiff, UpwMode, GMOrder})(
    χ1_cols::Tuple,
    ρχ_cols::Tuple,
    Yc_col,
    geom_col,
    pre_col,
    scratch_s_col,
) where {HasDiff, UpwMode, GMOrder}
    FT = typeof(sw.Δt)
    Δt = sw.Δt

    ᶜρ_fv = Yc_col.ρ
    ᶜρa1_fv = Yc_col.sgsʲs.:(1).ρa
    ᶜJ_fv = geom_col.ᶜJ
    ᶠlg_fv = geom_col.ᶠlg
    ᶠK_h_fv = pre_col.ᶠK_h
    E_sfc = @inbounds max(zero(FT), pre_col.sfc_mf_src[])

    ρa1_in = scratch_s_col.ρa1_in
    ρa0_in = scratch_s_col.ρa0_in
    ε_tot_fv = scratch_s_col.ε_tot
    ρa0_new = scratch_s_col.ρa0_new
    V1_fv = scratch_s_col.V1
    JF1_gm_fv = scratch_s_col.JF1_rel
    JF0_gm_fv = scratch_s_col.JF0_rel
    F1_full_fv = scratch_s_col.F1_full

    Φ1_fv = face_buffer(FT, ᶜρa1_fv)
    G0_fv = face_buffer(FT, ᶜρa1_fv)
    G1_fv = face_buffer(FT, ᶜρa1_fv)
    A0_fv = face_buffer(FT, ᶜρa1_fv)

    u1_inv_piv = column_buffer(FT, ᶜρa1_fv)
    u1_lower = column_buffer(FT, ᶜρa1_fv)
    u1_upper = column_buffer(FT, ᶜρa1_fv)
    e0_inv_piv = column_buffer(FT, ᶜρa1_fv)
    e0_lower = column_buffer(FT, ᶜρa1_fv)
    e0_upper = column_buffer(FT, ᶜρa1_fv)
    r1_blk = column_buffer(FT, ᶜρa1_fv)
    r0_blk = column_buffer(FT, ᶜρa1_fv)
    x0_blk = column_buffer(FT, ᶜρa1_fv)
    χ1_in = column_buffer(FT, ᶜρa1_fv)
    χ0_in = column_buffer(FT, ᶜρa1_fv)

    nz = column_length(Yc_col.ρ)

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

    ctx = (;
        ᶜρ_fv,
        ᶜρa1_fv,
        ρa1_in,
        ρa0_in,
        ρa0_new,
        F1_fv = F1_full_fv,
        V1_fv,
        ε_tot_fv,
        JF1_gm_fv,
        JF0_gm_fv,
        G1_fv,
        G0_fv,
        A0_fv,
        ᶜJ_fv,
        χ1_in,
        χ0_in,
        wk = (; Φ1 = Φ1_fv, r1 = r1_blk, r0 = r0_blk, x0 = x0_blk),
        factored_u = (u1_inv_piv, u1_lower, u1_upper),
        factored_e = (e0_inv_piv, e0_lower, e0_upper),
        E_sfc,
        Δt,
        nz,
        upw_mode = Val(UpwMode),
        gm_order = Val(GMOrder),
    )
    _factor_edmf_updraft_matrix!(ctx, HasDiff, false, zero(FT))
    _factor_edmf_env_matrix!(ctx, G0_fv, HasDiff)
    _edmf_extra_batch_solve_cols!(χ1_cols, ρχ_cols, Val(HasDiff), ctx)
    return nothing
end

# Launch the extra SGS scalar two-stream solves of one `HasDiff` group in
# batches of up to 4 scalar pairs per kernel launch. Each batch stays within the
# GPU kernel parameter limit and shares the matrix factorizations.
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
    updraft_kh_factor::FT,
    Δt_FT::FT,
    has_env_diff::Bool,
    has_updraft_diff::Bool,
    ::Val{UpwMode},
    ::Val{GMOrder},
) where {HasDiff, FT, UpwMode, GMOrder}
    sw_batch = EDMFExtraScalarTwoStreamSweep{HasDiff, UpwMode, GMOrder, FT}(
        updraft_kh_factor, Δt_FT, has_env_diff, has_updraft_diff,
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
        foreach_column_sweep(
            sw_batch,
            χ1_fields,
            ρχ_fields,
            Y.c,
            extra_geom,
            extra_pre,
            scratch_s,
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
        Val(HasBlend), Val(HasTailEntr), Val(AdvanceGM), Y, p, geom, pre,
        edmf, scratch, opts,
    )

Build the `EDMFUpdraftPicardSweep` and the `EDMFTwoStreamScalarSweep` of one
(sub)step and run each over all columns. `HasBlend`, `HasTailEntr`, and
`AdvanceGM` are the run-time switches of `_launch_edmf_twostream!`; the
remaining type parameters of the sweeps follow from `opts.modes`
(`_edmf_sweep_modes`) and from the type of `pre` (which holds `ᶠF̃` when the
mass flux of the vertical transport defines the relative SGS flux).
"""
@noinline function _run_edmf_twostream_sweeps!(
    ::Val{HasBlend},
    ::Val{HasTailEntr},
    ::Val{AdvanceGM},
    Y,
    p,
    geom,
    pre,
    edmf,
    scratch,
    opts,
) where {HasBlend, HasTailEntr, AdvanceGM}
    FT = typeof(opts.Δt_FT)
    (; turbconv_params, thermo_params, rayleigh_sponge, params) = opts
    HasQ, HasNonEquil, UpwMode, GMOrder = _edmf_sweep_modes(opts.modes)
    FtildeMode = hasproperty(pre, :ᶠF̃) ? :gm_flux : :none

    cmp =
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M ?
        CAP.microphysics_1m_params(params) : nothing
    a_min = FT(CAP.min_area(turbconv_params))
    (; updraft_kh_factor) = opts
    T_min_sgs = FT(CAP.T_min_sgs(params))
    sw_picard = EDMFUpdraftPicardSweep{
        HasQ,
        HasNonEquil,
        FtildeMode,
        HasTailEntr,
        UpwMode,
        AdvanceGM,
        typeof(turbconv_params),
        typeof(thermo_params),
        typeof(cmp),
        typeof(rayleigh_sponge),
        FT,
    }(
        turbconv_params,
        thermo_params,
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
        opts.couple_updraft_cond,
        opts.n_picard,
    )
    sw_scalar = EDMFTwoStreamScalarSweep{
        HasQ,
        HasNonEquil,
        HasBlend,
        HasTailEntr,
        UpwMode,
        GMOrder,
        AdvanceGM,
        typeof(thermo_params),
        typeof(cmp),
        FT,
    }(
        thermo_params,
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
    # arguments stay within the 4 KiB parameter limit of sm_60 GPUs. The
    # velocity sweep reads all of `geom` and `pre`.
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
    foreach_column_sweep(
        sw_picard, Y.c, Y.f, geom, pre, edmf_picard, scratch,
    )
    geom_scalar = (; ᶜJ = geom.ᶜlg.J, geom.ᶠlg, geom.ᶜΦ)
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
    foreach_column_sweep(
        sw_scalar, Y.c, geom_scalar, pre_scalar, edmf_scalar, scratch;
        maxregs = Val(128),
    )
    return nothing
end

"""
    _launch_edmf_twostream!(
        has_blend::Val, advance_gm::Val, Y, p, geom, pre, edmf, scratch, opts,
    )

Run the EDMF two-stream sweeps (`_run_edmf_twostream_sweeps!`) for the three
switches that depend on run-time values: the blended cloud-species flux
(`has_blend`, on when `edmfx_model.sgs_diffusive_flux`, non-equilibrium cloud
species, and `blended_cloud_species_flux(Y, p)` are all active), the unified
resolved plus SGS grid-mean transport (`advance_gm`, on when
`advance_gm_flux`, `ᶠF̃`, and `edmfx_model.sgs_mass_flux` are all active), and
the tail entrainment (`HasTailEntr`, on when `tail_entrainment_fields` returns
fields, which follows the parameter `f_tail`). Each branch passes the fields
its switch reads and a literal `Val`, so the sweeps specialize on the switches
without dynamic dispatch.
"""
function _launch_edmf_twostream!(
    has_blend::Val,
    advance_gm::Val,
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
            has_blend, Val(false), advance_gm, Y, p, geom, pre, edmf, scratch,
            opts,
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
            has_blend, Val(true), advance_gm, Y, p, geom, pre,
            merge(edmf, edmf_tail), scratch, opts,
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
        advance_gm_flux = false,
    )

Advance `PrognosticEDMFX` updraft momentum and area (`u₃ʲ ≥ 0`,
`ρaʲ ∈ [0, a_max ρʲ]`), updraft scalars (`mseʲ`, `q_totʲ`, condensates, and
extra SGS tracers) in mass-flux form consistent with `ρaʲ` continuity, and
grid-mean scalars in conservative flux-divergence form with Zalesak FCT on the
environment stream (`grid_mean_upwinding`) and a vapor limiter on the `q_tot`,
`q_lcl`, `q_icl` corrections. When `advance_gm_flux` is `true` (with `ᶠF̃`
provided and `edmfx_model.sgs_mass_flux` enabled), the two-stream solve carries
the full resolved mass flux `ᶠF̃` together with the draft mass flux `F¹`
(`F⁰ = ᶠF̃ - F¹`) and advances `Y.c.ρ` by `-(Δt / J) ΔᶠF̃` plus the SGS,
diffusive, and surface moisture mass flux. When `couple_updraft_condensation`
is `true` under `NonEquilibriumMicrophysics1M`, updraft cloud liquid and ice
phase relaxation is coupled into the implicit updraft scalar solve. Remaining
updraft microphysics and sedimentation run in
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
    advance_gm_flux::Bool = false,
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
        ᶜlg,
        ᶠlg,
        ᶠdz,
        ᶠuₕ³,
        p.core.ᶜΦ,
        p.core.ᶠgradᵥ_ᶜΦ,
        p.core.ᶜgradᵥ_ᶠΦ,
    )
    # The last field defines the grid-mean mass flux of the velocity sweep:
    # `ᶠF̃` of the vertical transport when given, the cached `ᶠu³` otherwise.
    pre = (;
        p.precomputed.ᶜK,
        p.precomputed.ᶜp,
        p.precomputed.ᶠK_h,
        ᶜT1 = p.precomputed.ᶜTʲs.:(1),
        sfc = p.precomputed.sfc_conditions,
        (isnothing(ᶠF̃) ? (; ᶠu3_gm = p.precomputed.ᶠu³) : (; ᶠF̃))...,
    )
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
        sfc_mf_src = Fields.level(p.precomputed.sfc_mass_flux_sourceʲs.:(1), 1),
        sfc_mse_buoy = Fields.level(p.precomputed.sfc_mse_buoyantʲs.:(1), 1),
        sfc_qt_buoy = Fields.level(p.precomputed.sfc_q_tot_buoyantʲs.:(1), 1),
    )

    # Inter-sweep scratch passed from `EDMFUpdraftPicardSweep` to
    # `EDMFTwoStreamScalarSweep` and `EDMFExtraScalarTwoStreamSweep`.
    scratch_edmf = (;
        ρa1_in = p.scratch.ᶜtemp_scalar,
        ρa0_in = p.scratch.ᶜtemp_scalar_2,
        ε_tot = p.scratch.ᶜtemp_scalar_3,
        ρa0_new = p.scratch.ᶜtemp_scalar_4,
        b_work = p.scratch.ᶜtemp_scalar_5,
        tail_qt = p.scratch.ᶜtemp_scalar_7,
        V1 = p.scratch.ᶠtemp_scalar,
        JF1_rel = p.scratch.ᶠtemp_scalar_2,
        JF0_rel = p.scratch.ᶠtemp_UVW.components.data.:1,
        F1_full = p.scratch.ᶠtemp_UVWxUVW.components.data.:1,
    )
    upw_mode = _edmfx_upw_mode(p.atmos.numerics.edmfx_upwinding)
    gm_order = _gm_env_order(p.atmos.numerics.grid_mean_upwinding)
    do_advance_gm = advance_gm_flux && !isnothing(ᶠF̃) && has_sgs_mass_flux
    updraft_kh_factor =
        FT(CAP.edmfx_updraft_kh_diffusion_factor(turbconv_params))
    n_picard = Int(p.atmos.edmfx_model.updraft_picard_rounds)
    couple_updraft_cond =
        couple_updraft_condensation &&
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M
    f_tail = FT(CAP.edmf_tail_entr_fraction(p.params))
    # `modes` holds switches that follow from the types of `Y` and `p.atmos`,
    # so that it is a compile-time constant.
    opts = (;
        modes = Val((has_q_tot, has_nonequil, upw_mode, gm_order)),
        turbconv_params,
        thermo_params,
        rayleigh_sponge,
        params = p.params,
        Δt_FT,
        f_tail,
        updraft_kh_factor,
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
        if do_advance_gm
            _launch_edmf_twostream!(
                Val(true), Val(true), Y, p, geom, pre, edmf_blend,
                scratch_edmf, opts,
            )
        else
            _launch_edmf_twostream!(
                Val(true), Val(false), Y, p, geom, pre, edmf_blend,
                scratch_edmf, opts,
            )
        end
    else
        if do_advance_gm
            _launch_edmf_twostream!(
                Val(false), Val(true), Y, p, geom, pre, edmf, scratch_edmf,
                opts,
            )
        else
            _launch_edmf_twostream!(
                Val(false), Val(false), Y, p, geom, pre, edmf, scratch_edmf,
                opts,
            )
        end
    end

    # Extra SGS tracers of `sgsʲs.:(1)` (2M/P3 number/rime and passive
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
        extra_geom = (; ᶜJ, ᶠlg)
        extra_pre = (; p.precomputed.ᶠK_h, edmf.sfc_mf_src)
        is_precip_name =
            χ_name -> (χ_name, get_ρχ_name(χ_name)) in precipitation_species
        diff_names = unrolled_filter(n -> !is_precip_name(n), extra_names)
        nodiff_names = unrolled_filter(is_precip_name, extra_names)
        _launch_edmf_extra_scalar_group!(
            diff_names,
            Val(true),
            Y,
            extra_geom,
            extra_pre,
            scratch_edmf,
            updraft_kh_factor,
            Δt_FT,
            has_env_diff,
            has_updraft_diff,
            Val(upw_mode),
            Val(gm_order),
        )
        _launch_edmf_extra_scalar_group!(
            nodiff_names,
            Val(false),
            Y,
            extra_geom,
            extra_pre,
            scratch_edmf,
            updraft_kh_factor,
            Δt_FT,
            false,
            false,
            Val(upw_mode),
            Val(gm_order),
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
        mom_geom = (; ᶜlg, ᶠlg)
        mom_weights = (; ᶠw_u)
        sw_mom = MomentumVDiffColumnSweep{false, FT}(
            Δt_FT, has_sfc, is_standalone,
        )
        foreach_column_sweep(
            sw_mom,
            Y.c,
            Y.f,
            mom_geom,
            mom_weights,
            p.precomputed.sfc_conditions,
        )
    end

    # Diffuse scalars absent from `sgsʲs` (such as grid-scale P3 rime/number
    # or passive tracers) down their grid-mean gradients with `ᶠinterp(ρ) ᶠK_h`.
    # They share one factored matrix.
    is_gm_only =
        ((χ_name, ρχ_name),) ->
            !MatrixFields.has_field(Y.c.sgsʲs.:(1), χ_name) &&
            MatrixFields.has_field(Y.c, ρχ_name)
    gm_only_names = unrolled_filter(is_gm_only, edmfx_diffused_scalars(Y))
    if has_env_diff && !isempty(gm_only_names)
        ᶠw_env = p.scratch.ᶠtemp_scalar
        @. ᶠw_env = ᶠinterp(Y.c.ρ) * p.precomputed.ᶠK_h
        ρχs = unrolled_map(
            ((_, ρχ_name),) -> MatrixFields.get_field(Y.c, ρχ_name),
            gm_only_names,
        )
        ColumnSolvers.implicit_vertical_diffusion!(ρχs, Y.c.ρ, ᶠw_env, Δt_FT)
    end

    # Refresh grid-mean, draft, and environment velocities and thermodynamics.
    set_implicit_precomputed_quantities_core!(Y, p, t)

    return nothing
end

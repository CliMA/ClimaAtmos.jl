"""
    EDMFExtraScalarTwoStreamSweep{HasDiff, UpwMode, GMOrder, RepairMode, FT}

Level-parallel column kernel that advances one or more updraft scalars in
addition to `mse`, `q_tot`, and the 1-moment species (2-moment number
concentrations, passive tracers) and their grid-mean counterparts by the
two-stream transport, from the updraft area and relative mass fluxes that
the updraft Picard sweep (`_EDMFRhoaFluxKernel`) left in the scratch fields.
Assembles the shared updraft and environment tridiagonal matrices once per
column and solves up to 4 scalars simultaneously as an `SVector` batch via
`single_field_solve!` (PCR across level threads on GPUs, Thomas on one thread)
plus one refinement step. `HasDiff` selects vertical diffusion of the scalar;
precipitating species take `HasDiff = false`. `UpwMode <: _UpwindMode`
selects the updraft/SGS upwinding (`_edmfx_upwind_mode`),
`GMOrder <: _EnvOrder` selects the environment reconstruction order
(`_grid_mean_environment_order`), and `RepairMode <: ValTF`
selects post-FCT non-negativity borrowing.

# Fields

  - `updraft_kh_factor`: updraft diffusivity as a fraction of `ᶠK_h`
  - `Δt`: (sub)step [s]
  - `has_env_diff`, `has_updraft_diff`: the environment and the updraft
    scalar diffuse vertically
  - `repair_mode`: `Val(true)` or `Val(false)`
"""
struct EDMFExtraScalarTwoStreamSweep{
    HasDiff,
    UpwMode <: _UpwindMode,
    GMOrder <: _EnvOrder,
    RepairMode <: ValTF,
    FT,
}
    updraft_kh_factor::FT
    Δt::FT
    has_env_diff::Bool
    has_updraft_diff::Bool
    repair_mode::RepairMode
end

struct _EntryUpdraftClampWithRhoa{FT} <: Function
    ρa1::FT
end
@inline (f::_EntryUpdraftClampWithRhoa{FT})(c1::FT, rc::FT) where {FT} =
    _entry_updraft_clamp(c1, rc, f.ρa1)

@inline _entry_updraft_clamp_svector(
    χ1::SA.SVector{K, FT},
    ρχ::SA.SVector{K, FT},
    ρa1::FT,
) where {K, FT} = map(_EntryUpdraftClampWithRhoa(ρa1), χ1, ρχ)

@inline _commit_extra_svector_components!(
    ::Val, ::Tuple{}, ::Tuple{}, args...,
) = nothing
@inline function _commit_extra_svector_components!(
    ::Val{I},
    χ1_fields::Tuple{Any, Vararg{Any}},
    ρχ_fields::Tuple{Any, Vararg{Any}},
    ᶠA0_tmp,
    gm_order::_EnvOrder,
    repair_mode,
    ᶜχ1_sv,
    ᶜρχ_low_sv,
    ᶜx0_sv,
    ᶜχ0_in_sv,
    ᶠJF0_gm,
    ᶜρa1,
    ᶜρa0_new,
    ᶜJ,
    ᶜJ_1,
    ᶜborrow_take,
    ᶜborrow_fill,
    Δt,
) where {I}
    comp = _GetComponent{I}()
    ᶜχ1 = first(χ1_fields)
    ᶜρχ = first(ρχ_fields)
    @. ᶜχ1 = comp(ᶜχ1_sv)
    @. ᶜρχ = comp(ᶜρχ_low_sv)
    ᶜx0_i = @. comp(ᶜx0_sv)
    ᶜx0_in_i = @. comp(ᶜχ0_in_sv)
    _compute_edmf_environment_fct_flux!(
        ᶠA0_tmp,
        gm_order,
        Val(true),
        Val(false),
        ᶜx0_i,
        ᶜx0_in_i,
        ᶠJF0_gm,
        ᶜρa0_new,
        ᶜJ,
        Δt,
    )
    _commit_fct_and_repair_nonnegativity!(
        repair_mode,
        ᶜρχ,
        ᶜχ1,
        ᶠA0_tmp,
        ᶜρa1,
        ᶜJ,
        ᶜJ_1,
        ᶜborrow_take,
        ᶜborrow_fill,
        Δt,
    )
    return _commit_extra_svector_components!(
        Val(I + 1),
        Base.tail(χ1_fields),
        Base.tail(ρχ_fields),
        ᶠA0_tmp,
        gm_order,
        repair_mode,
        ᶜχ1_sv,
        ᶜρχ_low_sv,
        ᶜx0_sv,
        ᶜχ0_in_sv,
        ᶠJF0_gm,
        ᶜρa1,
        ᶜρa0_new,
        ᶜJ,
        ᶜJ_1,
        ᶜborrow_take,
        ᶜborrow_fill,
        Δt,
    )
end

@inline function (sw::EDMFExtraScalarTwoStreamSweep{
    HasDiff, UpwMode, GMOrder, RepairMode, FT,
})(
    χ1_fields::Tuple{Vararg{Any, K}},
    ρχ_fields::Tuple{Vararg{Any, K}},
    ᶜρ,
    ᶜρa1,
    ᶜJ,
    ᶠlg,
    ᶠK_h,
    sfc_mf_src,
    scratch,
    ᶠA0_tmp,
    ᶜJ_1,
) where {HasDiff, UpwMode, GMOrder, RepairMode, FT, K}
    Δt = sw.Δt
    z = zero(FT)
    ε = eps(FT)
    E_sfc = max(z, @inbounds Fields.field_values(sfc_mf_src)[])

    ᶜρa1_in = scratch.ρa1_in
    ᶜρa0_in = scratch.ρa0_in
    ᶜε_tot = scratch.ε_tot
    ᶜρa0_new = scratch.ρa0_new
    ᶜborrow_take = scratch.b_work
    ᶜborrow_fill = scratch.tail_qt
    ᶠV1 = scratch.V1
    ᶠJF1_gm = scratch.JF1_rel
    ᶠJF0_gm = scratch.JF0_rel
    ᶠF1 = scratch.F1_full

    ᶠG0, ᶠG1 = if HasDiff
        g1_op = _EDMFUpdraftConductanceC2F(sw.updraft_kh_factor, sw.has_updraft_diff)
        (
            _edmf_env_conductance(ᶠlg, ᶠK_h, ᶜρa0_new, sw.has_env_diff),
            @.(g1_op(ᶠlg, ᶠK_h, ᶜρa1)),
        )
    else
        (ᶠF1, ᶠF1)
    end

    mat_u = _EDMFUpdraftMatrixF2C{false, UpwMode, FT}(Δt, E_sfc, z, HasDiff, false)
    rhs_u = _EDMFUpdraftRHSF2C{false, false, false, FT}(
        Δt, E_sfc, z, z, one(FT), z, true,
    )
    ᶜAs_u = @. mat_u(ᶠF1, ᶠV1, ᶠG1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ)
    ᶜA_u = ᶜAs_u.A
    ᶜs_u = ᶜAs_u.s

    mat_e = _EDMFEnvMatrixF2C(Δt, HasDiff)
    ᶜA_e0 = @. mat_e(ᶠJF0_gm, ᶠG0, ᶜρa0_new, ᶜJ)

    if K == 1
        ᶜχ1 = first(χ1_fields)
        ᶜρχ = first(ρχ_fields)
        ᶜχ1_in = @. _entry_updraft_clamp(ᶜχ1, ᶜρχ, ᶜρa1_in)
        ᶜχ0_in = @. (ᶜρχ - ᶜρa1_in * ᶜχ1_in) / max(ᶜρa0_in, ε)
        ᶜrhs1 = @. rhs_u(ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in, ᶜχ0_in)
        ᶜχ1 .= _solve_edmf_updraft_column(ᶜA_u, ᶜs_u, ᶜrhs1)
        ᶜx0, ᶜρχ_low = _solve_edmf_environment_and_grid_mean(
            UpwMode(),
            ᶜA_e0,
            ᶜρχ,
            ᶜχ1,
            nothing,
            ᶠJF1_gm,
            ᶠJF0_gm,
            ᶠG1,
            ᶠG0,
            nothing,
            ᶜρa1,
            ᶜρa0_new,
            ᶜJ,
            Δt,
            HasDiff,
            z,
        )
        ᶜρχ .= ᶜρχ_low
        _compute_edmf_environment_fct_flux!(
            ᶠA0_tmp,
            GMOrder(),
            Val(true),
            Val(false),
            ᶜx0,
            ᶜχ0_in,
            ᶠJF0_gm,
            ᶜρa0_new,
            ᶜJ,
            Δt,
        )
        _commit_fct_and_repair_nonnegativity!(
            sw.repair_mode,
            ᶜρχ,
            ᶜχ1,
            ᶠA0_tmp,
            ᶜρa1,
            ᶜJ,
            ᶜJ_1,
            ᶜborrow_take,
            ᶜborrow_fill,
            Δt,
        )
    else
        ᶜχ1_sv = @. _pack_svector(χ1_fields...)
        ᶜρχ_sv = @. _pack_svector(ρχ_fields...)
        ᶜχ1_in_sv = @. _entry_updraft_clamp_svector(ᶜχ1_sv, ᶜρχ_sv, ᶜρa1_in)
        ᶜχ0_in_sv = @. (ᶜρχ_sv - ᶜρa1_in * ᶜχ1_in_sv) / max(ᶜρa0_in, ε)
        ᶜrhs1_sv = @. rhs_u(ᶠF1, ᶜε_tot, ᶜρ, ᶜρa1_in, ᶜρa1, ᶜJ, ᶜχ1_in_sv, ᶜχ0_in_sv)
        ᶜχ1_sol_sv = _solve_edmf_updraft_column(ᶜA_u, ᶜs_u, ᶜrhs1_sv)
        ᶜx0_sv, ᶜρχ_low_sv = _solve_edmf_environment_and_grid_mean(
            UpwMode(),
            ᶜA_e0,
            ᶜρχ_sv,
            ᶜχ1_sol_sv,
            nothing,
            ᶠJF1_gm,
            ᶠJF0_gm,
            ᶠG1,
            ᶠG0,
            nothing,
            ᶜρa1,
            ᶜρa0_new,
            ᶜJ,
            Δt,
            HasDiff,
            zero(SA.SVector{K, FT}),
        )
        _commit_extra_svector_components!(
            Val(1),
            χ1_fields,
            ρχ_fields,
            ᶠA0_tmp,
            GMOrder(),
            sw.repair_mode,
            ᶜχ1_sol_sv,
            ᶜρχ_low_sv,
            ᶜx0_sv,
            ᶜχ0_in_sv,
            ᶠJF0_gm,
            ᶜρa1,
            ᶜρa0_new,
            ᶜJ,
            ᶜJ_1,
            ᶜborrow_take,
            ᶜborrow_fill,
            Δt,
        )
    end
end

# Launch the extra SGS scalar two-stream solves of one `HasDiff` group in
# `SVector`-batched chunks of up to 4 scalar pairs per kernel launch, sharing
# one matrix assembly and PCR solve per chunk.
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
    ᶠA0_tmp,
    updraft_kh_factor::FT,
    Δt_FT::FT,
    has_env_diff::Bool,
    has_updraft_diff::Bool,
    ::UpwMode,
    ::GMOrder,
    repair_mode::RepairMode,
) where {
    HasDiff,
    FT,
    UpwMode <: _UpwindMode,
    GMOrder <: _EnvOrder,
    RepairMode <: ValTF,
}
    sw_batch = EDMFExtraScalarTwoStreamSweep{
        HasDiff, UpwMode, GMOrder, RepairMode, FT,
    }(
        updraft_kh_factor, Δt_FT, has_env_diff, has_updraft_diff, repair_mode,
    )
    _launch_edmf_extra_scalar_chunks!(
        names, sw_batch, Y, extra_geom, extra_pre, scratch_s, ᶠA0_tmp,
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
    ᶠA0_tmp,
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
            Y.c.ρ,
            Y.c.sgsʲs.:(1).ρa,
            extra_geom.ᶜJ,
            extra_geom.ᶠlg,
            extra_pre.ᶠK_h,
            extra_pre.sfc_mf_src,
            scratch_s,
            ᶠA0_tmp,
            Fields.level(extra_geom.ᶜJ, 1);
            mask = Spaces.get_mask(axes(Y.c)),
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
            ᶠA0_tmp,
        )
        _launch_edmf_extra_scalar_chunks!(
            rest, sw_batch, Y, extra_geom, extra_pre, scratch_s, ᶠA0_tmp,
        )
    end
    return nothing
end

# Separate `@noinline` host boundary per `DataLayouts.foreach_column` launch
# keeps LLVM from merging multiple multi-field column kernels into a single
# compilation unit (avoiding quadratic host DSE compile times on CPU and CUDA).
@noinline function _launch_column_kernel!(
    f::F,
    mask::M,
    args::Vararg{Any, N},
) where {F, M, N}
    DataLayouts.foreach_column(f, args...; mask)
    return nothing
end

# Level-1 and surface views shared across the EDMF Picard and scalar kernels.
# `pre.sfc` always provides `ρ_flux_q_tot`, `ρ_flux_h_tot`, and `T_sfc`.
@inline function _build_edmf_level1_views(
    ::Val{HasQ},
    ::Val{HasNonEquil},
    Y,
    p,
    geom,
    pre,
    edmf,
    scratch,
) where {HasQ, HasNonEquil}
    sgs1 = Y.c.sgsʲs.:(1)
    ᶜJ = geom.ᶜlg.J
    lvl1_base = (;
        ᶜJ_1 = Fields.level(ᶜJ, 1),
        ᶠlg_1 = Fields.level(geom.ᶠlg, Fields.half),
        ᶜρ_1 = Fields.level(Y.c.ρ, 1),
        ᶜρ1_1 = Fields.level(edmf.ᶜρ1, 1),
        ρa1_in_1 = Fields.level(scratch.ρa1_in, 1),
        ρa0_in_1 = Fields.level(scratch.ρa0_in, 1),
        edmf.sfc_mf_src,
        edmf.sfc_mse_buoy,
        edmf.sfc_qt_buoy,
        sfc_q = pre.sfc.ρ_flux_q_tot,
        sfc_h = pre.sfc.ρ_flux_h_tot,
        sfc_T = pre.sfc.T_sfc,
        has_draft = p.scratch.ᶠtemp_field_level,
    )
    lvl1_primary = if HasQ && HasNonEquil
        merge(
            lvl1_base,
            (;
                ᶜρqt_1 = Fields.level(Y.c.ρq_tot, 1),
                ᶜρqr_1 = Fields.level(Y.c.ρq_rai, 1),
                ᶜqr1_1 = Fields.level(sgs1.q_rai, 1),
                ᶜρqs_1 = Fields.level(Y.c.ρq_sno, 1),
                ᶜqs1_1 = Fields.level(sgs1.q_sno, 1),
                F1_full_2 = Fields.level(scratch.F1_full, 1 + Fields.half),
            ),
        )
    elseif HasQ
        merge(lvl1_base, (; ᶜρqt_1 = Fields.level(Y.c.ρq_tot, 1), ᶜρqr_1 = ()))
    else
        merge(lvl1_base, (; ᶜρqr_1 = ()))
    end
    return (lvl1_base, lvl1_primary)
end

# Run the level-parallel EDMF updraft initialization and `0:n_picard` Picard
# rounds (`_EDMFUpdraftInitKernel`, `_EDMFU3SweepKernel`,
# `_EDMFRhoaFluxKernel`, and predictor kernels), passing each kernel only the
# scratch fields it accesses.
#
# Scratch aliasing lifetimes across phases (launch order guarantees disjointness):
#   - `ᶜtemp_scalar_1..4`: `scratch_edmf.(ρa1_in, ρa0_in, ε_tot, ρa0_new)`
#     (Init/RhoaFlux -> scalar phase & unified non-draft transport).
#   - `ᶜtemp_scalar_5`: `ᶜx_rhoa` (RhoaFlux step 2), then `b_work`
#     (RhoaFlux step 3 -> Energy); reused as downward-borrow `take` buffer in
#     PostCloudPrecipDensity and ExtraScalarTwoStreamSweep.
#   - `ᶜtemp_scalar_6`: `ᶜρ_adv` (Init -> RhoaFlux); reused as `inter.ᶜΔρ_save`
#     after Picard finishes (Energy/Post reconstruct `ᶜρ_adv = ᶜρa1 + ᶜρa0_new`)
#     and again as `ᶜρ_adv` for unified non-draft scalar transport.
#   - `ᶜtemp_scalar_7`: `tail_qt` (RhoaFlux -> Qte); reused as downward-borrow
#     `fill` buffer in PostCloudPrecipDensity and ExtraScalarTwoStreamSweep.
#   - `ᶜtemp_UVW.:1,:2`: `wk_pred_m.(ᶜr_rel, ᶜq_eq)` (PredMicro); `:1` is
#     reused as the grid-mean source of the coupled updraft cloud sources
#     (cloud phase, `conversion_scratch`).
#   - `ᶜtemp_UVW.:3`: entry `χ1` of the coupled updraft cloud sources (cloud
#     phase, `conversion_scratch`), between its uses as `inter.ᶜqte0` and
#     `ᶜqt_borrow`.
#   - `ᶜtemp_UVWxUVW.:1..:6`: `wk_pred_p/m` predictor scalars (Picard); `:1..:3`
#     are reused for the increments of the coupled updraft cloud sources
#     (cloud phase, `conversion_increments`), and `:1..:9` for the
#     precipitation handoff (PostCloudPrecipDensity, `handoff_scratch`).
#   - `ᶠtemp_scalar_1..2`, `ᶠtemp_UVW.:1`, `ᶠtemp_UVWxUVW.:1`:
#     `scratch_edmf.(V1, JF1_rel, JF0_rel, F1_full)` (RhoaFlux -> scalar phase);
#     `ᶠtemp_scalar` is reused as `ᶠw_env` for grid-mean-only diffusion after
#     all two-stream sweeps finish.
#   - `ᶠtemp_UVW.:2`: `ᶠu3_work` (U3Sweep -> RhoaFlux); reused as `inter.ᶠA0_qt`
#     after Picard finishes.
#   - `ᶠtemp_UVW.:3`: `ᶠJF_gm` (Init -> RhoaFlux); reused as `inter.ᶠA0_qv`
#     after Picard finishes.
#   - `ᶠtemp_UVWxUVW.:2..:5,:7..:8`: rational-secant `(ᶠu_A, ᶠu_B, ᶠr_A, ᶠr_B,
#     ᶠm_A, ᶠm_B)` (Picard only); `:2..:5` are reused as
#     `inter.(ᶠA1_qv, ᶠA0_ql, ᶠA0_qi, ᶠA0_tmp)` in the scalar phase.
#   - `ᶠtemp_UVWxUVW.:6`: `ᶠc1` (local to RhoaFlux).
#   - `ᶠtemp_CT3`: `ᶠuₕ³` (Init -> RhoaFlux).
#   - `temp_data`: `ᶜK1` (Init -> Energy).
#   - `temp_field_level`: `has_cap` (local to RhoaFlux).
#   - `ᶠtemp_field_level`: `has_draft` (Init -> Picard rounds).
@noinline function _run_edmf_updraft_picard!(
    ::Val{HasQ},
    ::Val{HasNonEquil},
    ::GMSource,
    ::UpwMode,
    ::Val{AdvanceGM},
    Y,
    p,
    geom,
    pre,
    edmf,
    scratch,
    state_base,
    geom_scalar,
    pre_scalar,
    lvl1_base,
    lvl1_primary,
    cmp,
    opts,
    a_min::FT,
    T_min_sgs::FT,
    has_tail_entr::Bool,
    couple_condensation::Bool,
) where {
    HasQ,
    HasNonEquil,
    GMSource <: _GridMeanFluxSource,
    UpwMode <: _UpwindMode,
    AdvanceGM,
    FT,
}
    (; turbconv_params, thermo_params, rayleigh_sponge, params, updraft_kh_factor) = opts
    sgs1 = Y.c.sgsʲs.:(1)
    has_nonequil_water = HasQ && HasNonEquil
    ᶜJ = geom.ᶜlg.J
    mask = Spaces.get_mask(axes(Y.c))

    ᶜρ_adv = p.scratch.ᶜtemp_scalar_6
    ᶠu3_work = p.scratch.ᶠtemp_UVW.components.data.:2
    ᶠJF_gm = p.scratch.ᶠtemp_UVW.components.data.:3
    wk_rhoa = (;
        ᶜρ_adv,
        ᶠu3_work,
        ᶠJF_gm,
        ᶠc1 = p.scratch.ᶠtemp_UVWxUVW.components.data.:6,
    )
    wk_pred_p = (;
        ᶜmse1_p = p.scratch.ᶜtemp_UVWxUVW.components.data.:1,
        ᶜqt1_p = p.scratch.ᶜtemp_UVWxUVW.components.data.:2,
    )
    wk_pred_m = (;
        ᶜr_rel = p.scratch.ᶜtemp_UVW.components.data.:1,
        ᶜq_eq = p.scratch.ᶜtemp_UVW.components.data.:2,
        ᶜmse1_p = wk_pred_p.ᶜmse1_p,
        ᶜqt1_p = wk_pred_p.ᶜqt1_p,
        ᶜql1_p = p.scratch.ᶜtemp_UVWxUVW.components.data.:3,
        ᶜqi1_p = p.scratch.ᶜtemp_UVWxUVW.components.data.:4,
        ᶜqr1_p = p.scratch.ᶜtemp_UVWxUVW.components.data.:5,
        ᶜqs1_p = p.scratch.ᶜtemp_UVWxUVW.components.data.:6,
    )
    scratch_rhoa = (;
        scratch.ρa1_in,
        scratch.ε_tot,
        scratch.b_work,
        scratch.tail_qt,
        scratch.ρa0_new,
        scratch.F1_full,
        scratch.V1,
        scratch.JF1_rel,
        scratch.JF0_rel,
    )
    scratch_pred_p_base = (;
        scratch.ρa1_in,
        scratch.ρa0_in,
        scratch.ε_tot,
        scratch.b_work,
        scratch.V1,
        scratch.F1_full,
    )
    scratch_pred_p =
        HasQ ? merge(scratch_pred_p_base, (; scratch.tail_qt)) : scratch_pred_p_base

    ᶠgm_src = GMSource === _GridMeanFluxFromMassFlux ? pre.ᶠF̃ : pre.ᶠu3_gm
    state_init = (;
        ᶜρ = Y.c.ρ,
        ᶜρa1 = sgs1.ρa,
        ᶜuₕ = Y.c.uₕ,
        ᶠu₃1 = Y.f.sgsʲs.:(1).u₃,
    )
    geom_init = (; ᶜJ, geom.ᶠlg, ᶠgm_src)
    out_init = (;
        scratch.ρa1_in,
        scratch.ρa0_in,
        ᶜρ_adv,
        ᶠJF_gm,
        geom.ᶠuₕ³,
        edmf.ᶜK1,
    )
    a_max = FT(CAP.max_area(turbconv_params))
    init_kernel = _EDMFUpdraftInitKernel{
        HasQ, GMSource, AdvanceGM, typeof(thermo_params), FT,
    }(
        thermo_params,
        opts.Δt_FT,
        a_max,
        opts.has_sfc,
        opts.is_standalone,
        opts.is_prescribed_sfc,
    )
    _launch_column_kernel!(
        init_kernel,
        mask,
        state_init,
        geom_init,
        out_init,
        lvl1_primary,
    )

    state_u3 = (;
        ᶜρ = Y.c.ρ,
        ᶜρtke = Y.c.ρtke,
        ᶜρa1 = sgs1.ρa,
        ᶠu31 = Y.f.sgsʲs.:(1).u₃,
    )
    geom_u3_vel = (;
        ᶜz = geom.ᶜlg.coordinates.z,
        geom.ᶠlg,
        geom.ᶠdz,
        ᶠgradΦ = geom.ᶠgradᵥ_ᶜΦ,
    )
    edmf_u3_vel = (;
        edmf.ᶜρ1,
        edmf.ᶜρ_diff1,
        edmf.ᶜevs1,
        edmf.ᶜenr1,
        edmf.ᶜdetr_buoy_scale1,
        edmf.ᶜdetr_nonbuoy_rate1,
    )
    geom_u3 = (;
        geom.ᶜlg,
        ᶜJ,
        geom.ᶠlg,
        geom.ᶠdz,
        ᶠgradΦ = geom.ᶠgradᵥ_ᶜΦ,
        ᶜgradΦ = geom.ᶜgradᵥ_ᶠΦ,
        ᶠuh3 = geom.ᶠuₕ³,
    )
    edmf_u3 = (;
        edmf.ᶜT0,
        edmf.ᶜρ1,
        edmf.ᶜρ_diff1,
        edmf.ᶜρ_ref_excess,
        edmf.ᶜevs1,
        edmf.ᶜenr1,
        edmf.ᶜdetr_buoy_scale1,
        edmf.ᶜdetr_nonbuoy_rate1,
    )
    tail_args = if hasproperty(p.precomputed, :ᶜT′T′)
        (
            p.precomputed.ᶜq_tot_nonneg⁰,
            p.precomputed.ᶜq_liq⁰,
            p.precomputed.ᶜq_ice⁰,
            p.precomputed.ᶜT′T′,
            p.precomputed.ᶜq′q′,
            p.precomputed.ᶜcorr_Tq,
        )
    else
        ()
    end
    z_sfc_lvl = Fields.level(geom.ᶠlg.coordinates.z, Fields.half)
    lvl1_u3_vel = (; z_sfc = z_sfc_lvl, has_draft = p.scratch.ᶠtemp_field_level)
    lvl1_u3 = (;
        z_sfc = z_sfc_lvl,
        edmf.sfc_mf_src,
        has_draft = p.scratch.ᶠtemp_field_level,
        has_cap = p.scratch.temp_field_level,
    )
    edmf_p = (; edmf.ᶜρ1, edmf.ᶜρ_diff1, edmf.ᶜρ_ref_excess)

    α_b = FT(CAP.pressure_normalmode_buoy_coeff1(turbconv_params))
    α_d = FT(CAP.pressure_normalmode_drag_coeff(turbconv_params))
    c_R = FT(CAP.pressure_drag_plume_radius_slope(turbconv_params))
    R_max = FT(CAP.pressure_drag_plume_radius_max(turbconv_params))
    scale_height = FT(CAP.R_d(params) * CAP.T_surf_ref(params) / CAP.grav(params))
    detr_buoy_coeff = FT(CAP.detr_buoy_coeff(turbconv_params))
    entr_detr_buoy_inv_tau_max = FT(CAP.entr_detr_buoy_inv_tau_max(turbconv_params))
    detr_massflux_vertdiv_coeff = FT(CAP.detr_massflux_vertdiv_coeff(turbconv_params))

    # Predictor arguments and kernel structs are invariant across Picard rounds.
    state_pred_p =
        HasQ ? merge(state_base, (; ᶜρqt = Y.c.ρq_tot, ᶜqt1 = sgs1.q_tot)) : state_base
    lvl1_pred_p = (;
        lvl1_base.ᶠlg_1,
        lvl1_base.ᶜρ1_1,
        lvl1_base.ρa1_in_1,
        lvl1_base.sfc_mf_src,
        lvl1_base.sfc_mse_buoy,
        lvl1_base.sfc_qt_buoy,
        lvl1_base.sfc_q,
        lvl1_base.sfc_h,
        lvl1_base.has_draft,
    )
    predictor_primary_kernel = _EDMFUpdraftPredictorPrimaryKernel{
        HasQ, HasNonEquil, UpwMode, typeof(thermo_params), FT,
    }(
        thermo_params,
        a_min,
        updraft_kh_factor,
        T_min_sgs,
        opts.Δt_FT,
        opts.has_sfc,
        opts.has_updraft_diff,
        has_tail_entr,
    )
    if has_nonequil_water
        state_pred_m = (;
            ᶜρ = Y.c.ρ,
            ᶜρa1 = sgs1.ρa,
            ᶜρql = Y.c.ρq_lcl,
            ᶜql1 = sgs1.q_lcl,
            ᶜρqi = Y.c.ρq_icl,
            ᶜqi1 = sgs1.q_icl,
            ᶜρqr = Y.c.ρq_rai,
            ᶜqr1 = sgs1.q_rai,
            ᶜρqs = Y.c.ρq_sno,
            ᶜqs1 = sgs1.q_sno,
        )
        pre_pred_m = (; pre.ᶜp, pre.ᶠK_h, pre.ᶜT1)
        scratch_pred_m = (;
            scratch.ρa1_in,
            scratch.ρa0_in,
            scratch.ε_tot,
            scratch.V1,
            scratch.F1_full,
        )
        lvl1_pred_m = (; lvl1_base.ᶜJ_1, lvl1_base.sfc_mf_src, lvl1_base.has_draft)
        predictor_microphysics_kernel = _EDMFUpdraftPredictorMicrophysicsKernel{
            UpwMode, typeof(thermo_params), typeof(cmp), FT,
        }(
            thermo_params,
            cmp,
            updraft_kh_factor,
            T_min_sgs,
            opts.Δt_FT,
            couple_condensation,
            opts.has_updraft_diff,
        )
    end

    sec_u3 = (;
        ᶠu_A = p.scratch.ᶠtemp_UVWxUVW.components.data.:2,
        ᶠu_B = p.scratch.ᶠtemp_UVWxUVW.components.data.:3,
        ᶠr_A = p.scratch.ᶠtemp_UVWxUVW.components.data.:4,
        ᶠr_B = p.scratch.ᶠtemp_UVWxUVW.components.data.:5,
        ᶠm_A = p.scratch.ᶠtemp_UVWxUVW.components.data.:7,
        ᶠm_B = p.scratch.ᶠtemp_UVWxUVW.components.data.:8,
    )
    n_picard = Int(opts.n_picard)
    for picard in 0:n_picard
        u3_sweep_kernel = _EDMFU3SweepKernel{
            typeof(turbconv_params),
            typeof(rayleigh_sponge),
            FT,
        }(
            turbconv_params,
            rayleigh_sponge,
            a_max,
            a_min,
            α_b,
            α_d,
            c_R,
            R_max,
            scale_height,
            opts.Δt_FT,
            opts.z_max,
            opts.advection_test,
            opts.has_nh_drag,
            picard == 0,
        )
        if picard == 0 || n_picard < 2
            _launch_column_kernel!(
                u3_sweep_kernel,
                mask,
                state_u3,
                geom_u3_vel,
                edmf_u3_vel,
                ᶠu3_work,
                lvl1_u3_vel,
            )
        elseif picard == 1
            _launch_column_kernel!(
                _EDMFU3SecantSweepKernel{
                    true, typeof(turbconv_params), typeof(rayleigh_sponge), FT,
                }(
                    u3_sweep_kernel,
                    false,
                ),
                mask,
                state_u3, geom_u3_vel, edmf_u3_vel, ᶠu3_work, lvl1_u3_vel,
                sec_u3, ᶜJ, scratch.ρa1_in, scratch.ε_tot, geom.ᶠuₕ³,
            )
        else
            _launch_column_kernel!(
                _EDMFU3SecantSweepKernel{
                    false, typeof(turbconv_params), typeof(rayleigh_sponge), FT,
                }(
                    u3_sweep_kernel,
                    picard >= 3,
                ),
                mask,
                state_u3, geom_u3_vel, edmf_u3_vel, ᶠu3_work, lvl1_u3_vel,
                sec_u3, ᶜJ, scratch.ρa1_in, scratch.ε_tot, geom.ᶠuₕ³,
            )
        end
        rhoa_flux_kernel = _EDMFRhoaFluxKernel{
            AdvanceGM,
            typeof(turbconv_params),
            typeof(thermo_params),
            FT,
        }(
            turbconv_params,
            thermo_params,
            a_max,
            a_min,
            c_R,
            R_max,
            FT(opts.f_tail),
            scale_height,
            detr_buoy_coeff,
            entr_detr_buoy_inv_tau_max,
            detr_massflux_vertdiv_coeff,
            opts.Δt_FT,
            opts.advection_test,
            opts.has_sgs_mass_flux,
            has_tail_entr,
            picard == 0,
            picard == n_picard,
        )
        _launch_column_kernel!(
            rhoa_flux_kernel,
            mask,
            state_u3,
            geom_u3,
            edmf_u3,
            tail_args,
            scratch_rhoa,
            wk_rhoa,
            lvl1_u3,
        )
        picard == n_picard && break

        _launch_column_kernel!(
            predictor_primary_kernel,
            mask,
            state_pred_p,
            geom_scalar,
            pre_scalar,
            edmf_p,
            scratch_pred_p,
            wk_pred_p,
            lvl1_pred_p,
        )
        if has_nonequil_water
            _launch_column_kernel!(
                predictor_microphysics_kernel,
                mask,
                state_pred_m,
                geom_scalar,
                pre_pred_m,
                edmf_p,
                scratch_pred_m,
                wk_pred_m,
                lvl1_pred_m,
            )
        end
    end
    return nothing
end

# Launch the primary water (`_EDMFEffectiveTotalWaterKernel`, when `HasQ`) and energy
# (`_EDMFEnergyKernel`) kernels of the level-parallel two-stream scalar sweep.
@noinline function _launch_edmf_water_and_energy!(
    ::Val{HasQ},
    ::Val{HasNonEquil},
    ::UpwMode,
    ::GMOrder,
    ::Val{AdvanceGM},
    Y,
    state_base,
    geom_scalar,
    pre_scalar,
    edmf_primary,
    scratch,
    scratch_core,
    inter,
    lvl1_base,
    lvl1_primary,
    opts,
    a_min::FT,
    has_tail_entr::Bool,
) where {
    HasQ,
    HasNonEquil,
    UpwMode <: _UpwindMode,
    GMOrder <: _EnvOrder,
    AdvanceGM,
    FT,
}
    (; thermo_params, updraft_kh_factor) = opts
    sgs1 = Y.c.sgsʲs.:(1)
    has_nonequil_water = HasQ && HasNonEquil
    mask = Spaces.get_mask(axes(Y.c))

    if HasQ
        water_state = if has_nonequil_water
            (;
                ᶜρ = Y.c.ρ,
                ᶜρa1 = sgs1.ρa,
                ᶜρqt = Y.c.ρq_tot,
                ᶜqt1 = sgs1.q_tot,
                ᶜρql = Y.c.ρq_lcl,
                ᶜql1 = sgs1.q_lcl,
                ᶜρqi = Y.c.ρq_icl,
                ᶜqi1 = sgs1.q_icl,
                ᶜρqr = Y.c.ρq_rai,
                ᶜqr1 = sgs1.q_rai,
                ᶜρqs = Y.c.ρq_sno,
                ᶜqs1 = sgs1.q_sno,
            )
        else
            (; ᶜρ = Y.c.ρ, ᶜρa1 = sgs1.ρa, ᶜρqt = Y.c.ρq_tot, ᶜqt1 = sgs1.q_tot)
        end
        geom_qte = (; geom_scalar.ᶜJ, geom_scalar.ᶠlg)
        pre_qte = (; pre_scalar.ᶠK_h)
        scratch_qte = merge(scratch_core, (; scratch.tail_qt))
        inter_qte = (; inter.ᶜΔρ_save, inter.ᶜqte0, inter.ᶠA0_qt, inter.ᶠA0_qv)
        water_kernel = _EDMFEffectiveTotalWaterKernel{
            HasNonEquil, UpwMode, GMOrder, typeof(thermo_params), FT,
        }(
            thermo_params,
            a_min,
            updraft_kh_factor,
            opts.Δt_FT,
            opts.has_sfc,
            opts.is_standalone,
            opts.is_prescribed_sfc,
            opts.has_env_diff,
            opts.has_updraft_diff,
            opts.has_blend,
            has_tail_entr,
        )
        _launch_column_kernel!(
            water_kernel,
            mask,
            water_state,
            geom_qte,
            pre_qte,
            scratch_qte,
            inter_qte,
            lvl1_primary,
        )
    end

    state_energy = if has_nonequil_water
        merge(
            state_base,
            (;
                ᶜρqt = Y.c.ρq_tot,
                ᶜqt1 = sgs1.q_tot,
                ᶜρqr = Y.c.ρq_rai,
                ᶜqr1 = sgs1.q_rai,
                ᶜρqs = Y.c.ρq_sno,
                ᶜqs1 = sgs1.q_sno,
            ),
        )
    elseif HasQ
        merge(state_base, (; ᶜρqt = Y.c.ρq_tot, ᶜqt1 = sgs1.q_tot))
    else
        state_base
    end
    scratch_energy = merge(scratch_core, (; scratch.b_work))
    inter_energy = (;
        inter.ᶜΔρ_save,
        inter.ᶜqte0,
        inter.ᶠA0_qt,
        inter.ᶠA1_qv,
        inter.ᶠA0_tmp,
    )
    lvl1_energy = (;
        lvl1_base.ᶜJ_1,
        lvl1_base.ᶠlg_1,
        lvl1_base.ᶜρ1_1,
        lvl1_base.ρa1_in_1,
        lvl1_base.sfc_mf_src,
        lvl1_base.sfc_mse_buoy,
        lvl1_base.sfc_h,
    )
    energy_kernel = _EDMFEnergyKernel{
        HasQ, HasNonEquil, AdvanceGM, UpwMode, GMOrder, typeof(thermo_params), FT,
    }(
        thermo_params,
        a_min,
        updraft_kh_factor,
        opts.Δt_FT,
        opts.has_sfc,
        opts.has_env_diff,
        opts.has_updraft_diff,
        opts.has_blend,
    )
    _launch_column_kernel!(
        energy_kernel,
        mask,
        state_energy,
        geom_scalar,
        pre_scalar,
        edmf_primary,
        scratch_energy,
        inter_energy,
        lvl1_energy,
    )
    return nothing
end

# Advance one cloud species (`IsLiq = true` for `q_lcl`). `conversion` selects
# the solve at compile time: `()` for passive transport, or the 1-moment
# parameters `mp` of the coupled sources with their scratch fields.
@inline function launch_cloud_species!(
    ::Val{IsLiq},
    ::UpwMode,
    ::GMOrder,
    ᶜχ1,
    ᶜρχ,
    ᶠA0_out,
    τ_c::FT,
    Y,
    geom_scalar,
    pre_cloud,
    edmf_cloud,
    scratch_core,
    blend_args,
    conversion,
    lvl1_cloud,
    cmp,
    opts,
    c_d::FT,
    T_min_sgs::FT,
) where {IsLiq, UpwMode <: _UpwindMode, GMOrder <: _EnvOrder, FT}
    (; thermo_params, updraft_kh_factor, has_updraft_diff) = opts
    (; ᶜp, ᶠK_h) = pre_cloud
    (; ᶜJ_1) = lvl1_cloud
    Δt = opts.Δt_FT
    sgs1 = Y.c.sgsʲs.:(1)
    ᶜρ = Y.c.ρ
    ᶜρa1 = sgs1.ρa
    mask = Spaces.get_mask(axes(Y.c))
    geom_updraft = (; geom_scalar.ᶜJ, geom_scalar.ᶠlg)
    coupled = !(conversion isa Tuple{})
    if coupled
        (; mp, ᶜuvw, ᶜuvwx, ᶜcoefficients, ᶜinactive) = conversion
        scratch_updraft = (;
            scratch_core.ρa1_in,
            scratch_core.ρa0_in,
            scratch_core.ε_tot,
            scratch_core.V1,
            scratch_core.F1_full,
        )

        transport_kernel =
            _EDMFCloudPass1Kernel{UpwMode, FT}(updraft_kh_factor, Δt, has_updraft_diff)
        _launch_column_kernel!(
            transport_kernel, mask, ᶜχ1, ᶜρχ, ᶜρ, ᶜρa1, ᶜuvw,
            geom_updraft, ᶠK_h, scratch_updraft, lvl1_cloud,
        )

        state_conversion = (;
            ᶜρa1,
            ᶜmse1 = sgs1.mse,
            ᶜqt1 = sgs1.q_tot,
            ᶜql1 = sgs1.q_lcl,
            ᶜqi1 = sgs1.q_icl,
            ᶜqr1 = sgs1.q_rai,
            ᶜqs1 = sgs1.q_sno,
            ᶠu31 = Y.f.sgsʲs.:(1).u₃,
        )
        geom_conversion = (; ᶜlg = Fields.local_geometry_field(Y.c), geom_scalar.ᶜΦ)
        conversion_kernel = _EDMFUpdraftConversionEvalKernel{
            IsLiq, typeof(thermo_params), typeof(mp), FT,
        }(
            mp, thermo_params, T_min_sgs, Δt,
        )
        _launch_column_kernel!(
            conversion_kernel, mask, state_conversion, geom_conversion, ᶜp, ᶜuvwx,
            ᶜcoefficients,
        )

        updraft_kernel = _EDMFCloudPass2UpdraftKernel{IsLiq, UpwMode, FT}(
            updraft_kh_factor, Δt, has_updraft_diff,
        )
        ctrl_updraft = (; ᶜcoefficients, ᶜinactive, ᶜJ_1, lvl1_cloud.sfc_mf_src)
        state_realize = IsLiq ? () : (; ᶜqt1 = sgs1.q_tot, ᶜql1 = sgs1.q_lcl)
        _launch_column_kernel!(
            updraft_kernel, mask, ᶜχ1, ᶜρχ, ᶜρ, ᶜρa1, geom_updraft,
            ᶠK_h, scratch_updraft, ᶜuvw, ᶜuvwx, ctrl_updraft, state_realize,
        )
        coupled_source = (; ᶜuvw, ᶜcoefficients)
    else
        coupled_source = ()
    end

    state_env = (;
        ᶜρ,
        ᶜρa1,
        ᶜρqt = Y.c.ρq_tot,
        ᶜqt1 = sgs1.q_tot,
        ᶜρql = Y.c.ρq_lcl,
        ᶜql1 = sgs1.q_lcl,
        ᶜρqi = Y.c.ρq_icl,
        ᶜqi1 = sgs1.q_icl,
    )
    env_kernel = _EDMFCloudSpeciesKernel{
        IsLiq, UpwMode, GMOrder, typeof(thermo_params), typeof(cmp), FT,
    }(
        thermo_params, cmp, updraft_kh_factor, c_d, τ_c, Δt,
        opts.has_env_diff, has_updraft_diff, opts.has_blend, opts.use_const_tau,
    )
    _launch_column_kernel!(
        env_kernel, mask, ᶜχ1, ᶜρχ, ᶠA0_out, state_env, geom_updraft, pre_cloud,
        edmf_cloud, scratch_core, blend_args, coupled_source, lvl1_cloud,
    )
    return nothing
end

# Launch the cloud-species (`IsLiq = true`, then `IsLiq = false`) and
# post-cloud precipitation/density kernels of the level-parallel two-stream
# scalar sweep (`HasQ && HasNonEquil`). `conversion` holds the 1-moment
# parameters and scratch fields of the coupled updraft cloud sources, or is
# `()` without them.
@noinline function _launch_edmf_cloud_and_precipitation!(
    ::UpwMode,
    ::GMOrder,
    ::Val{AdvanceGM},
    Y,
    p,
    geom_scalar,
    geom_shed,
    pre_scalar,
    edmf_cloud,
    edmf_shed,
    scratch_core,
    inter,
    blend_args,
    lvl1_cloud,
    cmp,
    opts,
    T_min_sgs::FT,
    conversion,
) where {UpwMode <: _UpwindMode, GMOrder <: _EnvOrder, AdvanceGM, FT}
    (; thermo_params, turbconv_params, params) = opts
    sgs1 = Y.c.sgsʲs.:(1)
    c_d = FT(tke_dissipation_coefficient(turbconv_params))
    mask = Spaces.get_mask(axes(Y.c))

    pre_cloud = (; pre_scalar.ᶜp, pre_scalar.ᶠK_h)
    launch_cloud_species!(
        Val(true), UpwMode(), GMOrder(), sgs1.q_lcl, Y.c.ρq_lcl, inter.ᶠA0_ql,
        FT(CAP.condensation_evaporation_timescale(params)), Y, geom_scalar,
        pre_cloud, edmf_cloud, scratch_core, blend_args, conversion,
        lvl1_cloud, cmp, opts, c_d, T_min_sgs,
    )
    launch_cloud_species!(
        Val(false), UpwMode(), GMOrder(), sgs1.q_icl, Y.c.ρq_icl, inter.ᶠA0_qi,
        FT(CAP.sublimation_deposition_timescale(params)), Y, geom_scalar,
        pre_cloud, edmf_cloud, scratch_core, blend_args, conversion,
        lvl1_cloud, cmp, opts, c_d, T_min_sgs,
    )

    state_post = (;
        ᶜρ = Y.c.ρ,
        ᶜρa1 = sgs1.ρa,
        ᶜρqt = Y.c.ρq_tot,
        ᶜqt1 = sgs1.q_tot,
        ᶜρql = Y.c.ρq_lcl,
        ᶜql1 = sgs1.q_lcl,
        ᶜρqi = Y.c.ρq_icl,
        ᶜqi1 = sgs1.q_icl,
        ᶜρqr = Y.c.ρq_rai,
        ᶜqr1 = sgs1.q_rai,
        ᶜρqs = Y.c.ρq_sno,
        ᶜqs1 = sgs1.q_sno,
    )
    inter_post = (;
        inter.ᶜΔρ_save,
        inter.ᶜqte0,
        inter.ᶠA0_qt,
        inter.ᶠA0_ql,
        inter.ᶠA0_qi,
        inter.ᶠA0_tmp,
    )
    scratch_post = merge(
        scratch_core,
        (; b_work = p.scratch.ᶜtemp_scalar_5, tail_qt = p.scratch.ᶜtemp_scalar_7),
    )
    repair_mode = opts.modes.repair_mode
    post_cloud_kernel = _EDMFPostCloudPrecipitationDensityKernel{
        AdvanceGM, !(conversion isa Tuple{}), UpwMode, GMOrder, typeof(repair_mode), FT,
    }(
        opts.Δt_FT, repair_mode,
    )
    _launch_column_kernel!(
        post_cloud_kernel,
        mask,
        state_post,
        geom_scalar.ᶜJ,
        scratch_post,
        inter_post,
        p.scratch.ᶜtemp_UVWxUVW,
        lvl1_cloud,
    )
    c_detr_cond = FT(CAP.edmf_condensate_detr_coeff(turbconv_params))
    c_detr_prec = FT(CAP.edmf_precip_detr_coeff(turbconv_params))
    if c_detr_cond > zero(FT) || c_detr_prec > zero(FT)
        detr_model = p.atmos.edmfx_model.detr_model
        inv_tau_max = FT(CAP.entr_detr_buoy_inv_tau_max(turbconv_params))
        state_shed = (;
            ᶜρ = Y.c.ρ,
            ᶜρa1 = sgs1.ρa,
            ᶜmse1 = sgs1.mse,
            ᶜqt1 = sgs1.q_tot,
            ᶜρql = Y.c.ρq_lcl,
            ᶜql1 = sgs1.q_lcl,
            ᶜρqi = Y.c.ρq_icl,
            ᶜqi1 = sgs1.q_icl,
            ᶜρqr = Y.c.ρq_rai,
            ᶜqr1 = sgs1.q_rai,
            ᶜρqs = Y.c.ρq_sno,
            ᶜqs1 = sgs1.q_sno,
            ᶠu₃1 = Y.f.sgsʲs.:(1).u₃,
        )
        k_shed = _EDMFHydrometeorSheddingKernel{
            typeof(thermo_params),
            typeof(turbconv_params),
            typeof(detr_model),
            FT,
        }(
            thermo_params,
            turbconv_params,
            detr_model,
            c_detr_cond,
            c_detr_prec,
            inv_tau_max,
            T_min_sgs,
            opts.Δt_FT,
        )
        _launch_column_kernel!(k_shed, mask, state_shed, geom_shed, edmf_shed)
    end
    return nothing
end

"""
    _run_edmf_twostream_sweeps!(Val(AdvanceGM), Y, p, geom, pre, edmf, scratch, opts)

Run the level-parallel EDMF updraft Picard and two-stream scalar kernels of
one (sub)step over all columns. Static kernel type parameters follow from
`AdvanceGM`, `opts.modes`, `typeof(pre)`, and `typeof(p.precomputed)`;
`has_blend`, `has_tail_entr`, and `couple_condensation` are run-time kernel
fields, while the cloud kernels specialize on the type of their `conversion`
argument.
"""
@noinline function _run_edmf_twostream_sweeps!(
    ::Val{AdvanceGM},
    Y,
    p,
    geom,
    pre,
    edmf,
    scratch,
    opts,
) where {AdvanceGM}
    FT = typeof(opts.Δt_FT)
    (; turbconv_params, params) = opts
    (; has_q, has_nonequil, upw_mode, gm_order) = opts.modes
    gm_source =
        hasproperty(pre, :ᶠF̃) ? _GridMeanFluxFromMassFlux() : _GridMeanFluxFromVelocity()

    cmp =
        p.atmos.microphysics_model isa NonEquilibriumMicrophysics1M ?
        CAP.microphysics_1m_updraft_params(params) : nothing
    a_min = FT(CAP.min_area(turbconv_params))
    T_min_sgs = FT(CAP.T_min_sgs(params))
    has_tail_entr = hasproperty(p.precomputed, :ᶜT′T′) && opts.f_tail < one(FT)
    couple_condensation = opts.couple_updraft_condensation

    sgs1 = Y.c.sgsʲs.:(1)
    ᶜJ = geom.ᶜlg.J
    geom_scalar = (; ᶜJ, geom.ᶠlg, geom.ᶜΦ)
    pre_scalar = (; pre.ᶜK, pre.ᶜp, pre.ᶠK_h, pre.ᶜT1)
    edmf_primary = (; edmf.ᶜK1, edmf.ᶜK0, edmf.ᶜT0)
    state_base = (; ᶜρ = Y.c.ρ, ᶜρe = Y.c.ρe_tot, ᶜρa1 = sgs1.ρa, ᶜmse1 = sgs1.mse)

    lvl1_base, lvl1_primary = _build_edmf_level1_views(
        has_q, has_nonequil, Y, p, geom, pre, edmf, scratch,
    )

    _run_edmf_updraft_picard!(
        has_q,
        has_nonequil,
        gm_source,
        upw_mode,
        Val(AdvanceGM),
        Y,
        p,
        geom,
        pre,
        edmf,
        scratch,
        state_base,
        geom_scalar,
        pre_scalar,
        lvl1_base,
        lvl1_primary,
        cmp,
        opts,
        a_min,
        T_min_sgs,
        has_tail_entr,
        couple_condensation,
    )

    # Inter-kernel scalar scratch (aliases dead Picard work buffers; see
    # `_run_edmf_updraft_picard!` for the full phase lifetime map).
    inter = (;
        ᶜΔρ_save = p.scratch.ᶜtemp_scalar_6,
        ᶜqte0 = p.scratch.ᶜtemp_UVW.components.data.:3,
        ᶠA0_qt = p.scratch.ᶠtemp_UVW.components.data.:2,
        ᶠA0_qv = p.scratch.ᶠtemp_UVW.components.data.:3,
        ᶠA1_qv = p.scratch.ᶠtemp_UVWxUVW.components.data.:2,
        ᶠA0_ql = p.scratch.ᶠtemp_UVWxUVW.components.data.:3,
        ᶠA0_qi = p.scratch.ᶠtemp_UVWxUVW.components.data.:4,
        ᶠA0_tmp = p.scratch.ᶠtemp_UVWxUVW.components.data.:5,
    )
    scratch_core = (;
        scratch.ρa1_in,
        scratch.ρa0_in,
        scratch.ε_tot,
        scratch.ρa0_new,
        scratch.V1,
        scratch.JF1_rel,
        scratch.JF0_rel,
        scratch.F1_full,
    )

    _launch_edmf_water_and_energy!(
        has_q,
        has_nonequil,
        upw_mode,
        gm_order,
        Val(AdvanceGM),
        Y,
        state_base,
        geom_scalar,
        pre_scalar,
        edmf_primary,
        scratch,
        scratch_core,
        inter,
        lvl1_base,
        lvl1_primary,
        opts,
        a_min,
        has_tail_entr,
    )

    if has_q === Val(true) && has_nonequil === Val(true)
        edmf_cloud = (; edmf.ᶜT0)
        edmf_shed = (;
            edmf.ᶜρ1,
            edmf.ᶜρ_diff1,
            edmf.ᶜdetr_buoy_scale1,
            edmf.ᶜdetr_nonbuoy_rate1,
        )
        geom_shed = (; ᶜJ, geom.ᶜΦ, geom.ᶠlg, geom.ᶠuₕ³, geom.ᶠgradᵥ_ᶜΦ)
        has_blend_fields =
            hasproperty(p.precomputed, :ᶜl_mix) &&
            hasproperty(p.precomputed, :ᶜsgs_moments)
        blend_args =
            has_blend_fields ?
            (
                Y.c.ρtke,
                p.precomputed.ᶜl_mix,
                p.precomputed.ᶜsgs_moments,
                inter.ᶠA0_qv,
                inter.ᶠA1_qv,
            ) : ()
        lvl1_cloud = (; lvl1_base.ᶜJ_1, edmf.sfc_mf_src)
        # The calls differ in the type of their last argument, so each
        # dispatches statically. The coupled solve takes the full 1-moment
        # parameters, or only cloud formation;
        # `_step_coupled_microphysics_sedimentation!` removes the same
        # processes from the updraft sweep.
        if couple_condensation
            conversion_fields = (;
                ᶜuvw = p.scratch.ᶜtemp_UVW,
                ᶜuvwx = p.scratch.ᶜtemp_UVWxUVW,
                ᶜcoefficients = p.scratch.ᶜedmf_cloud_conversion,
                ᶜinactive = p.scratch.ᶜedmf_autoconversion_inactive,
            )
            if opts.couple_updraft_conversion
                _launch_edmf_cloud_and_precipitation!(
                    upw_mode, gm_order, Val(AdvanceGM), Y, p, geom_scalar,
                    geom_shed, pre_scalar, edmf_cloud, edmf_shed, scratch_core,
                    inter, blend_args, lvl1_cloud, cmp, opts, T_min_sgs,
                    (; mp = cmp, conversion_fields...),
                )
            else
                mp = MS.cloud_formation_only(cmp)
                _launch_edmf_cloud_and_precipitation!(
                    upw_mode, gm_order, Val(AdvanceGM), Y, p, geom_scalar,
                    geom_shed, pre_scalar, edmf_cloud, edmf_shed, scratch_core,
                    inter, blend_args, lvl1_cloud, cmp, opts, T_min_sgs,
                    (; mp, conversion_fields...),
                )
            end
        else
            _launch_edmf_cloud_and_precipitation!(
                upw_mode, gm_order, Val(AdvanceGM), Y, p, geom_scalar,
                geom_shed, pre_scalar, edmf_cloud, edmf_shed, scratch_core,
                inter, blend_args, lvl1_cloud, cmp, opts, T_min_sgs, (),
            )
        end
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
`ρaʲ ∈ [0, min(a_max ρʲ, min(a_max, 1 - 1e-4) ρ_adv)]`), updraft scalars
(`mseʲ`, `q_totʲ`, condensates, and extra SGS tracers) in mass-flux form
consistent with `ρaʲ` continuity, and grid-mean scalars in conservative
flux-divergence form with Zalesak FCT on the environment stream
(`grid_mean_upwinding`) and a vapor limiter on the `q_tot`, `q_lcl`, `q_icl`
corrections; any residual negative `ρq_tot` is left for
`repair_column_water_conservatively!`, while condensate and extra SGS tracer
non-negativity borrowing follows `p.atmos.numerics.column_water_repair`. When
`advance_gm_flux` is `true` (with `ᶠF̃` provided and `edmfx_model.sgs_mass_flux`
enabled), the two-stream solve carries the full resolved mass flux `ᶠF̃`
together with the draft mass flux `F¹` (`F⁰ = ᶠF̃ - F¹`), advances `Y.c.ρ` by
`-(Δt / J) ΔᶠF̃` plus the SGS, diffusive, and surface moisture mass flux, and
also transports prognostic `ρtke` (when `use_prognostic_tke` is `true`) and
non-draft grid-mean tracers over `Δt` at consistent density. When
`couple_updraft_condensation` is `true` under `NonEquilibriumMicrophysics1M`,
the implicit updraft scalar solve includes cloud liquid and ice phase
relaxation. With first-order updraft upwinding and an infinite latent-heating
cap (`couples_updraft_conversion`), it also includes autoconversion,
same-phase accretion, cloud liquid freezing, and precipitation-vapor exchange.
Remaining updraft microphysics and sedimentation run in
`step_coupled_microphysics_sedimentation!` (with
`skip_coupled_updraft_sources = true`). Ends by refreshing core velocities
and thermodynamics via `set_implicit_precomputed_quantities_core!`, so `ᶜK`,
`ᶜh_tot`, and `ᶜρʲs` are current for the subsequent TKE, water-repair, and
draft-filter steps.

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
    is_prescribed_sfc = _is_prescribed_surface_flux(p.atmos.surface.flux_scheme)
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
    ᶜρ = Y.c.ρ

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
    # Populated by `_EDMFUpdraftInitKernel` alongside `ᶠuₕ³` at step entry,
    # before the velocity sweep updates the draft velocity.
    ᶜK1 = Fields.Field(p.scratch.temp_data, axes(Y.c))
    edmf = (;
        ᶜK1,
        ᶜK0 = p.precomputed.ᶜK⁰,
        ᶜT0 = p.precomputed.ᶜT⁰,
        ᶜρ1 = p.precomputed.ᶜρʲs.:(1),
        ᶜρ_diff1 = p.precomputed.ᶜρ_diffʲs.:(1),
        p.precomputed.ᶜρ_ref_excess,
        ᶜevs1 = p.precomputed.ᶜentr_vel_scaleʲs.:(1),
        ᶜenr1 = p.precomputed.ᶜentr_nonvel_rateʲs.:(1),
        ᶜdetr_buoy_scale1 = p.precomputed.ᶜdetr_buoy_scaleʲs.:(1),
        ᶜdetr_nonbuoy_rate1 = p.precomputed.ᶜdetr_nonbuoy_rateʲs.:(1),
        sfc_mf_src = Fields.level(p.precomputed.sfc_mass_flux_sourceʲs.:(1), 1),
        sfc_mse_buoy = Fields.level(p.precomputed.sfc_mse_buoyantʲs.:(1), 1),
        sfc_qt_buoy = Fields.level(p.precomputed.sfc_q_tot_buoyantʲs.:(1), 1),
    )

    # Inter-sweep scratch shared between the updraft Picard kernels and the
    # two-stream scalar and extra-scalar kernels (disjoint from the per-phase
    # buffers documented in `_run_edmf_updraft_picard!`).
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
    upw_mode = _edmfx_upwind_mode(p.atmos.numerics.edmfx_upwinding)
    gm_order = _grid_mean_environment_order(p.atmos.numerics.grid_mean_upwinding)
    repair_mode = p.atmos.numerics.column_water_repair
    do_advance_gm = advance_gm_flux && !isnothing(ᶠF̃) && has_sgs_mass_flux
    updraft_kh_factor =
        FT(CAP.edmfx_updraft_kh_diffusion_factor(turbconv_params))
    n_picard = Int(p.atmos.edmfx_model.updraft_picard_rounds)
    couple_condensation =
        couple_updraft_condensation && couples_updraft_condensation(p.atmos)
    couple_updraft_conversion =
        couple_condensation && couples_updraft_conversion(p.atmos, p.params)
    f_tail = FT(CAP.edmf_tail_entr_fraction(p.params))
    # `modes` holds switches that follow from the types of `Y` and `p.atmos`,
    # so that it is a compile-time constant.
    opts = (;
        modes = (;
            has_q = Val(has_q_tot),
            has_nonequil = Val(has_nonequil),
            upw_mode,
            gm_order,
            repair_mode,
        ),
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
        has_blend,
        use_const_tau,
        couple_updraft_condensation = couple_condensation,
        couple_updraft_conversion,
        n_picard,
    )

    if do_advance_gm
        _run_edmf_twostream_sweeps!(
            Val(true), Y, p, geom, pre, edmf, scratch_edmf, opts,
        )
    else
        _run_edmf_twostream_sweeps!(
            Val(false), Y, p, geom, pre, edmf, scratch_edmf, opts,
        )
    end

    # Extra SGS tracers of `sgsʲs.:(1)` (2M number concentrations and passive
    # chemistry tracers, before grid-mean-only diffusion overwrites
    # `ᶠtemp_scalar`).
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
        extra_scratch = (;
            scratch_edmf.ρa1_in,
            scratch_edmf.ρa0_in,
            scratch_edmf.ε_tot,
            scratch_edmf.ρa0_new,
            scratch_edmf.b_work,
            scratch_edmf.tail_qt,
            scratch_edmf.V1,
            scratch_edmf.JF1_rel,
            scratch_edmf.JF0_rel,
            scratch_edmf.F1_full,
        )
        is_precip_name =
            χ_name -> (χ_name, get_ρχ_name(χ_name)) in precipitation_species
        diff_names = unrolled_filter(n -> !is_precip_name(n), extra_names)
        nodiff_names = unrolled_filter(is_precip_name, extra_names)
        ᶠA0_tmp = p.scratch.ᶠtemp_UVWxUVW.components.data.:5
        _launch_edmf_extra_scalar_group!(
            diff_names,
            Val(true),
            Y,
            extra_geom,
            extra_pre,
            extra_scratch,
            ᶠA0_tmp,
            updraft_kh_factor,
            Δt_FT,
            has_env_diff,
            has_updraft_diff,
            upw_mode,
            gm_order,
            repair_mode,
        )
        _launch_edmf_extra_scalar_group!(
            nodiff_names,
            Val(false),
            Y,
            extra_geom,
            extra_pre,
            extra_scratch,
            ᶠA0_tmp,
            updraft_kh_factor,
            Δt_FT,
            false,
            false,
            upw_mode,
            gm_order,
            repair_mode,
        )
    end

    # Momentum diffusion (`uₕ`) and Robin/Neumann surface drag (`ᶠinterp(ρ) * ᶠK_u`
    # fused into the column kernel; `set_implicit_precomputed_quantities_core!`
    # below refreshes `ᶜK`).
    if !p.atmos.advection_test &&
       (has_env_diff || has_sfc) &&
       !disable_momentum_vertical_diffusion(p.atmos.vertical_diffusion)
        step_momentum_vertical_diffusion!(
            Y,
            p,
            p.precomputed.ᶠK_u,
            Δt_FT,
            has_env_diff,
            has_sfc;
            has_rho_k = true,
            refresh_kinetic = false,
        )
    end

    # Under unified transport (`do_advance_gm`), advance `ρtke` and any
    # grid-mean-only tracers absent from `sgsʲs.:(1)` over `Δt_FT` using the
    # substep's advected density `ᶜρ_adv = ᶜρa1 + ᶜρa0_new` before diffusing
    # them or stepping TKE, keeping every `ρχ / ρ` consistent with `ᶜρ` across
    # substeps.
    if do_advance_gm
        ᶜρ_adv = p.scratch.ᶜtemp_scalar_6
        ᶜρa1 = Y.c.sgsʲs.:(1).ρa
        ᶜρa0_new = scratch_edmf.ρa0_new
        @. ᶜρ_adv = ᶜρa1 + ᶜρa0_new
        eh_mode = _vertical_transport_mode(p.atmos.numerics.grid_mean_upwinding)
        non_edmf_fields = _unpack_non_edmf_vertical_transport_fields(
            Y,
            ᶜρ_adv;
            include_tke = use_prognostic_tke(p.atmos.turbconv_model),
        )
        _advance_vertical_transport_scalars!(non_edmf_fields, p.core.ᶜΦ, ᶠF̃, Δt_FT, eh_mode)
    end

    # Diffuse scalars absent from `sgsʲs` (such as grid-scale 2M number or
    # passive tracers) down their grid-mean gradients with `ᶠinterp(ρ) ᶠK_h`.
    # They share one batched solve.
    is_gm_only =
        ((χ_name, ρχ_name),) ->
            !MatrixFields.has_field(Y.c.sgsʲs.:(1), χ_name) &&
            MatrixFields.has_field(Y.c, ρχ_name)
    gm_only_names = unrolled_filter(is_gm_only, edmfx_diffused_scalars(Y))
    if has_env_diff && !isempty(gm_only_names)
        ᶠw_env = p.scratch.ᶠtemp_scalar
        ᶠK_h = p.precomputed.ᶠK_h
        @. ᶠw_env = ᶠinterp(ᶜρ) * ᶠK_h
        ρχs = unrolled_map(
            ((_, ρχ_name),) -> MatrixFields.get_field(Y.c, ρχ_name),
            gm_only_names,
        )
        ColumnSolvers.implicit_vertical_diffusion!(ρχs, ᶜρ, ᶠw_env, Δt_FT)
    end

    # Refresh grid-mean, draft, and environment velocities and thermodynamics.
    set_implicit_precomputed_quantities_core!(Y, p, t)

    return nothing
end

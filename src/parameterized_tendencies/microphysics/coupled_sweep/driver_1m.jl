# Cache fields of the precipitation fraction and of the SGS quadrature that the
# cell step of the grid mean or the environment reads, matching the flags
# `HasPrecipFrac` and `HasSGS` of the sweep. `with_sgs_moments` adds
# `ᶜsgs_moments` for sweeps that read it without the quadrature.
@inline function _sweep_1m_sgs_fields(
    precomputed,
    ::Val{HasSGS},
    ::Val{HasPrecipFrac},
    ::Val{with_sgs_moments},
) where {HasSGS, HasPrecipFrac, with_sgs_moments}
    precip_frac = if HasPrecipFrac
        (; ᶜcf = precomputed.ᶜcloud_fraction, precomputed.ᶜprecip_frac)
    else
        (;)
    end
    moments = if HasSGS
        (;
            precomputed.ᶜT′T′,
            precomputed.ᶜq′q′,
            precomputed.ᶜcorr_Tq,
            precomputed.ᶜsgs_moments,
            precomputed.ᶜα,
        )
    elseif with_sgs_moments
        (; precomputed.ᶜsgs_moments)
    else
        (;)
    end
    return (; precip_frac..., moments...)
end

# Settings that the grid-mean and EDMFX sweeps share, with the static flags
# `has_sgs` and `has_precip_frac` of `Coupled1MColumnSweep`.
@inline function _sweep_1m_settings(p, ::Type{FT}) where {FT}
    sgs_quad = p.atmos.sgs_quadrature
    has_sgs = !not_quadrature(sgs_quad)
    has_precip_frac = hasproperty(p.precomputed, :ᶜprecip_frac)
    thp = CAP.thermodynamics_params(p.params)
    sgs_opts =
        has_sgs ? sgs_microphysics_options(p.params) :
        SGSMicrophysicsOptions(zero(FT), zero(FT), zero(FT), zero(FT))
    f_decay =
        has_precip_frac ?
        clamp(FT(CAP.sgs_precip_overlap_decay(p.params)), zero(FT), one(FT)) :
        zero(FT)
    # Without a cloud fraction in the cache, cloud condensate sediments spread
    # over the cell (`cf_floor = 1`), and the sweep does not read `ᶜcf_sed`.
    cf_floor =
        hasproperty(p.precomputed, :ᶜcloud_fraction) ?
        FT(CAP.sgs_cloud_sedimentation_cf_floor(p.params)) : one(FT)
    return (;
        has_sgs,
        has_precip_frac,
        tps = thp,
        sgs_quad,
        sgs_opts,
        f_decay,
        q_precip_min = FT(TD.Parameters.q_min(thp)),
        cf_floor,
    )
end

# The device workspace `name` of `p.scratch`, or `nothing` in a cache without
# one.
scratch_workspace(p, name::Symbol) =
    hasproperty(p, :scratch) && hasproperty(p.scratch, name) ?
    getproperty(p.scratch, name) : nothing

function _launch_coupled_1m_sweep!(Y, p, dt::FT, turbconv_model, mp, _) where {FT}
    s = _sweep_1m_settings(p, FT)
    vc = VelocityConfig1M(p.atmos.water, p.params, mp)
    sw = Coupled1MColumnSweep{false, s.has_sgs, s.has_precip_frac, false, false}(
        mp,
        s.tps,
        vc,
        s.sgs_quad,
        s.sgs_opts,
        nothing,
        dt,
        s.f_decay,
        s.q_precip_min,
        s.cf_floor,
    )

    (; precomputed) = p
    ᶜcf_sed =
        hasproperty(precomputed, :ᶜcloud_fraction) ?
        precomputed.ᶜcloud_fraction : precomputed.ᶜwᵣ
    pre = (;
        precomputed.ᶜu,
        precomputed.ᶜwₗ,
        precomputed.ᶜwᵢ,
        precomputed.ᶜwᵣ,
        precomputed.ᶜwₛ,
        ᶜcf_sed,
        _sweep_1m_sgs_fields(
            precomputed,
            Val(s.has_sgs),
            Val(s.has_precip_frac),
            Val(false),
        )...,
    )
    geom = _sweep_geometry(Y, p)
    sfc = _sweep_surface(p)

    ws = scratch_workspace(p, :coupled_1m_compact)
    if isnothing(ws)
        foreach_column_sweep(sw, Y.c, geom, pre, sfc)
    else
        _run_coupled_1m_gridmean_compacted!(ws, sw, Y.c, geom, pre, sfc)
    end
    return nothing
end

function _launch_coupled_1m_edmfx_sweep!(
    ::Val{HasEnvAcnvVel},
    ::Val{HasProtectedShaft},
    Y,
    p,
    dt::FT,
    turbconv_model::PrognosticEDMFX,
    mp,
    mp_up,
) where {HasEnvAcnvVel, HasProtectedShaft, FT}
    s = _sweep_1m_settings(p, FT)
    (; precomputed) = p
    vc = VelocityConfig1M(p.atmos.water, p.params, mp)
    tcp = CAP.turbconv_params(p.params)
    shaft_opts = if HasProtectedShaft
        rc = updraft_closure_consts(p.params)
        (;
            τ_sh = FT(CAP.edmf_rain_shaft_export_timescale(tcp)),
            c_w_sh = FT(CAP.edmf_rain_shaft_velocity_weight(tcp)),
            ε_sh = FT(CAP.edmf_rain_shaft_exposure(tcp)),
            τ_sno_sh = FT(CAP.edmf_snow_shaft_export_timescale(tcp)),
            ε_sno_sh = FT(CAP.edmf_snow_shaft_exposure(tcp)),
            asp_lo = FT(CAP.edmf_snow_shaft_asp_lo(tcp)),
            asp_width = FT(CAP.edmf_snow_shaft_asp_width(tcp)),
            Δ_eff = FT(CAP.edmf_snow_shaft_scale_c_op(tcp)) *
                    FT(horizontal_filter_scale(axes(Y.c))),
            rc_scale_height = FT(rc.scale_height),
            rc_a_max = FT(rc.a_max),
            rc_c_R = FT(rc.c_R),
            rc_R_max = FT(rc.R_max),
        )
    else
        (;)
    end
    updraft = (;
        mp_up,
        passive_names = passive_sgs_tracer_names(Y),
        turbconv_model,
        c_w = FT(CAP.sgs_env_autoconversion_updraft_velocity_weight(p.params)),
        w_d = FT(CAP.sgs_env_autoconversion_detrained_velocity(p.params)),
        a_min = FT(CAP.min_area(tcp)),
        shaft_opts...,
    )
    sw = Coupled1MColumnSweep{
        true, s.has_sgs, s.has_precip_frac, HasEnvAcnvVel, HasProtectedShaft,
    }(
        mp,
        s.tps,
        vc,
        s.sgs_quad,
        s.sgs_opts,
        updraft,
        dt,
        s.f_decay,
        s.q_precip_min,
        s.cf_floor,
    )

    ᶜcf_sed = if hasproperty(precomputed, :ᶜcloud_fraction⁰)
        precomputed.ᶜcloud_fraction⁰
    elseif hasproperty(precomputed, :ᶜcloud_fraction)
        precomputed.ᶜcloud_fraction
    else
        precomputed.ᶜwᵣ
    end
    pre = (;
        precomputed.ᶜwₗ,
        precomputed.ᶜwᵢ,
        precomputed.ᶜwᵣ,
        precomputed.ᶜwₛ,
        ᶜcf_sed,
        _sweep_1m_sgs_fields(
            precomputed,
            Val(s.has_sgs),
            Val(s.has_precip_frac),
            Val(HasEnvAcnvVel),
        )...,
    )
    shaft_edmf_fields = if HasProtectedShaft
        # `ᶜH_cld` holds the connected cloud depth for the sweep; only the snow
        # export reads it.
        ᶜH_cld = p.scratch.ᶜtemp_scalar_5
        if sw.updraft.τ_sno_sh > zero(FT)
            set_connected_cloud_depth!(ᶜH_cld, Y, p)
        end
        fill!(parent(precomputed.ᶜP_sno_sh), zero(FT))
        (;
            precomputed.ᶜρq_rai_sh,
            precomputed.ᶜρq_sno_sh,
            precomputed.ᶜP_sno_sh,
            ᶜH_cld,
        )
    else
        (;)
    end
    edmf = (;
        ᶜρ¹ = precomputed.ᶜρʲs.:(1),
        ᶜT¹ = precomputed.ᶜTʲs.:(1),
        ᶠu₃¹ = Y.f.sgsʲs.:(1).u₃,
        ᶜwₗ¹ = precomputed.ᶜwₗʲs.:(1),
        ᶜwᵢ¹ = precomputed.ᶜwᵢʲs.:(1),
        ᶜwᵣ¹ = precomputed.ᶜwᵣʲs.:(1),
        ᶜwₛ¹ = precomputed.ᶜwₛʲs.:(1),
        precomputed.ᶜT⁰,
        precomputed.ᶜp,
        precomputed.ᶜu⁰,
        shaft_edmf_fields...,
    )
    geom = _sweep_geometry(Y, p)
    sfc = _sweep_surface_1m(p)
    zero_empty_w = _has_zero_empty_fall_speeds(sw.vc)
    if zero_empty_w
        z = zero(FT)
        unrolled_foreach((
            pre.ᶜwₗ, pre.ᶜwᵢ, pre.ᶜwᵣ, pre.ᶜwₛ,
            edmf.ᶜwₗ¹, edmf.ᶜwᵢ¹, edmf.ᶜwᵣ¹, edmf.ᶜwₛ¹,
            sfc.rain, sfc.snow, sfc.energy,
        )) do field
            fill!(parent(field), z)
        end
        if s.has_precip_frac
            fill!(parent(pre.ᶜprecip_frac), z)
        end
    end
    z0 = zero(FT)
    sfc.up_precip isa Fields.Field && fill!(parent(sfc.up_precip), z0)
    sfc.env_precip isa Fields.Field && fill!(parent(sfc.env_precip), z0)
    sfc.shaft_precip isa Fields.Field && fill!(parent(sfc.shaft_precip), z0)
    ws = scratch_workspace(p, :coupled_1m_compact)
    worklist = scratch_workspace(p, :coupled_1m_worklist)
    # The cache builds `worklist` only for sweeps with an updraft and SGS
    # quadrature; the type of `sw` is checked for the dispatch, and for caches
    # that are put together by hand.
    if !isnothing(worklist) &&
       !isnothing(ws) &&
       zero_empty_w &&
       sw isa Coupled1MColumnSweep{true, true}
        run_coupled_1m_edmfx_worklist!(worklist, ws, sw, Y.c, geom, pre, edmf, sfc)
    elseif !isnothing(ws) && zero_empty_w
        _run_coupled_1m_edmfx_compacted!(ws, sw, Y.c, geom, pre, edmf, sfc)
    else
        foreach_column_sweep(
            sw,
            Y.c,
            geom,
            pre,
            edmf,
            sfc,
        )
    end
    return nothing
end

function _launch_coupled_1m_sweep!(
    Y,
    p,
    dt::FT,
    turbconv_model::PrognosticEDMFX,
    mp,
    mp_up,
) where {FT}
    n_mass_flux_subdomains(turbconv_model) == 1 ||
        error("Coupled EDMFX microphysics sweep supports a single updraft")
    has_env_acnv_velocity =
        hasproperty(p.precomputed, :ᶜsgs_moments) &&
        uses_env_autoconversion_velocity(mp, p.params)
    has_shaft = has_protected_precip_shaft(p.params)
    args = (Y, p, dt, turbconv_model, mp, mp_up)
    # The branches make each call a static dispatch.
    if has_env_acnv_velocity && has_shaft
        _launch_coupled_1m_edmfx_sweep!(Val(true), Val(true), args...)
    elseif has_env_acnv_velocity
        _launch_coupled_1m_edmfx_sweep!(Val(true), Val(false), args...)
    elseif has_shaft
        _launch_coupled_1m_edmfx_sweep!(Val(false), Val(true), args...)
    else
        _launch_coupled_1m_edmfx_sweep!(Val(false), Val(false), args...)
    end
    return nothing
end

"""
    _step_coupled_microphysics_sedimentation!(
        Y, p, dt, ::NonEquilibriumMicrophysics1M, turbconv_model, options,
    )

Build the 1-moment `Coupled1MColumnSweep` of the configuration (`HasUpdraft`
set for `PrognosticEDMFX`) and run it over the columns of `Y`. The static flags
of the sweep follow from the types of the cache and the model, so the sweep
type is inferred. With `options.skip_coupled_updraft_sources`, the updraft
step takes the parameters without the processes of the coupled EDMF solve:
`MS.without_cloud_conversion` where `couples_updraft_conversion` holds, and
`MS.without_cloud_formation` otherwise. Melting and the collisions across
phases stay in the sweep in either case, where they share its melt budget.
"""
function _step_coupled_microphysics_sedimentation!(
    Y,
    p,
    dt,
    ::NonEquilibriumMicrophysics1M,
    turbconv_model,
    options,
)
    cmp = CAP.microphysics_1m_params(p.params)
    # Each branch passes updraft parameters of one concrete type, so that the
    # sweep type is inferred. The masks are the complements of the parameters
    # that `_run_edmf_twostream_sweeps!` passes to the coupled solve.
    if !(options.skip_coupled_updraft_sources && couples_updraft_condensation(p.atmos))
        _launch_coupled_1m_sweep!(Y, p, dt, turbconv_model, cmp, cmp)
    elseif couples_updraft_conversion(p.atmos, p.params)
        mp_up = MS.without_cloud_conversion(cmp)
        _launch_coupled_1m_sweep!(Y, p, dt, turbconv_model, cmp, mp_up)
    else
        mp_up = MS.without_cloud_formation(cmp)
        _launch_coupled_1m_sweep!(Y, p, dt, turbconv_model, cmp, mp_up)
    end
    return nothing
end

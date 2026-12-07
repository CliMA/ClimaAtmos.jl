"""
    _without_cloud_formation(mp)

The 1-moment parameters `mp` with the formation of cloud liquid and cloud ice
from the vapor disabled. The updraft step of the coupled sweep uses them where
the EDMF updraft equations have already condensed the updraft
(`skip_updraft_cloud_formation`).
"""
function _without_cloud_formation(mp::CMP.Microphysics1MParams)
    procs = mp.processes
    P = typeof(procs)
    options = NamedTuple{fieldnames(P)}(
        ntuple(i -> getfield(procs, i), Val(fieldcount(P))),
    )
    processes = CMP.Microphysics1MOptions(;
        options...,
        cloud_liquid_formation = nothing,
        cloud_ice_formation = nothing,
    )
    process_params = merge(
        mp.process_params,
        (; cloud_liquid_formation = nothing, cloud_ice_formation = nothing),
    )
    return CMP.Microphysics1MParams(;
        processes,
        process_params,
        mp.cloud,
        mp.precip,
        mp.air_properties,
        mp.terminal_velocity,
        mp.max_latent_heating_rate,
        mp.temperature_rain_collision_snow,
    )
end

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
# `has_sgs` and `has_precip_frac` of `Coupled1MSweep`.
@inline function _sweep_1m_settings(p, dev, ::Type{FT}) where {FT}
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
        tps = _fold(dev, thp),
        sgs_quad,
        sgs_opts,
        f_decay,
        q_precip_min = FT(TD.Parameters.q_min(thp)),
        cf_floor,
    )
end

@inline _sweep_1m_geometry(Y, p) = (;
    ᶜlg = Fields.local_geometry_field(Y.c),
    ᶠlg = Fields.local_geometry_field(Y.f),
    p.core.ᶠ∂ξ³∂x³,
    p.core.ᶜΦ,
)
@inline _sweep_1m_surface(p) = (;
    rain = p.precomputed.surface_rain_flux,
    snow = p.precomputed.surface_snow_flux,
    energy = p.precomputed.col_integrated_precip_energy_tendency,
)

function _launch_coupled_1m_sweep!(Y, p, dt::FT, turbconv_model, mp, _) where {FT}
    dev = ClimaComms.device(Y.c)
    s = _sweep_1m_settings(p, dev, FT)
    vc = VelocityConfig1M(p.atmos.water, p.params, dev, _unwrapped(mp))
    sw = Coupled1MGridMeanSweep{
        s.has_sgs,
        s.has_precip_frac,
        typeof(mp),
        typeof(s.tps),
        typeof(vc),
        typeof(s.sgs_quad),
        typeof(s.sgs_opts),
        FT,
    }(
        mp,
        s.tps,
        vc,
        s.sgs_quad,
        s.sgs_opts,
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
    geom = _sweep_1m_geometry(Y, p)
    sfc = _sweep_1m_surface(p)

    ws =
        hasproperty(p, :scratch) &&
        hasproperty(p.scratch, :coupled_1m_compact) ?
        p.scratch.coupled_1m_compact : nothing
    if isnothing(ws)
        DataLayouts.foreach_column(sw, Y.c, geom, pre, sfc; shmem = Val(:none))
    else
        _run_coupled_1m_gridmean_compacted!(ws, sw, Y.c, geom, pre, sfc)
    end
    return nothing
end

function _launch_coupled_1m_edmfx_sweep!(
    ::Val{HasEnvAcnvVel},
    Y,
    p,
    dt::FT,
    turbconv_model::PrognosticEDMFX,
    mp,
    mp_up,
) where {HasEnvAcnvVel, FT}
    dev = ClimaComms.device(Y.c)
    s = _sweep_1m_settings(p, dev, FT)
    (; precomputed) = p
    vc = VelocityConfig1M(p.atmos.water, p.params, dev, _unwrapped(mp))
    passive_names = passive_sgs_tracer_names(Y)
    sw = Coupled1MEDMFXColumnSweep{
        s.has_sgs,
        s.has_precip_frac,
        HasEnvAcnvVel,
        typeof(mp_up),
        typeof(mp),
        typeof(s.tps),
        typeof(vc),
        typeof(s.sgs_quad),
        typeof(s.sgs_opts),
        typeof(passive_names),
        typeof(turbconv_model),
        FT,
    }(
        mp_up,
        mp,
        s.tps,
        vc,
        s.sgs_quad,
        s.sgs_opts,
        passive_names,
        turbconv_model,
        dt,
        s.f_decay,
        s.q_precip_min,
        s.cf_floor,
        FT(CAP.sgs_env_autoconversion_updraft_velocity_weight(p.params)),
        FT(CAP.sgs_env_autoconversion_detrained_velocity(p.params)),
        FT(CAP.min_area(CAP.turbconv_params(p.params))),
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
    edmf = (;
        ᶜρ¹ = precomputed.ᶜρʲs.:(1),
        ᶜT¹ = precomputed.ᶜTʲs.:(1),
        ᶜu¹ = set_first_draft_velocity!(Y, p),
        ᶜwₗ¹ = precomputed.ᶜwₗʲs.:(1),
        ᶜwᵢ¹ = precomputed.ᶜwᵢʲs.:(1),
        ᶜwᵣ¹ = precomputed.ᶜwᵣʲs.:(1),
        ᶜwₛ¹ = precomputed.ᶜwₛʲs.:(1),
        precomputed.ᶜT⁰,
        precomputed.ᶜp,
        precomputed.ᶜu⁰,
    )
    geom = _sweep_1m_geometry(Y, p)
    sfc = _sweep_1m_surface(p)
    if _has_zero_empty_fall_speeds(sw.vc)
        z = zero(FT)
        fill!(parent(pre.ᶜwₗ), z)
        fill!(parent(pre.ᶜwᵢ), z)
        fill!(parent(pre.ᶜwᵣ), z)
        fill!(parent(pre.ᶜwₛ), z)
        fill!(parent(edmf.ᶜwₗ¹), z)
        fill!(parent(edmf.ᶜwᵢ¹), z)
        fill!(parent(edmf.ᶜwᵣ¹), z)
        fill!(parent(edmf.ᶜwₛ¹), z)
        if s.has_precip_frac
            fill!(parent(pre.ᶜprecip_frac), z)
        end
        fill!(parent(sfc.rain), z)
        fill!(parent(sfc.snow), z)
        fill!(parent(sfc.energy), z)
    end
    DataLayouts.foreach_column(
        sw,
        Y.c,
        geom,
        pre,
        edmf,
        sfc;
        shmem = Val(:none),
    )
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
        uses_env_autoconversion_velocity(_unwrapped(mp), p.params)
    if has_env_acnv_velocity
        _launch_coupled_1m_edmfx_sweep!(
            Val(true), Y, p, dt, turbconv_model, mp, mp_up,
        )
    else
        _launch_coupled_1m_edmfx_sweep!(
            Val(false), Y, p, dt, turbconv_model, mp, mp_up,
        )
    end
    return nothing
end

"""
    _step_coupled_microphysics_sedimentation!(
        Y, p, dt, ::NonEquilibriumMicrophysics1M, turbconv_model, options,
    )

Build the 1-moment column sweep of the configuration
([`Coupled1MGridMeanSweep`](@ref), or [`Coupled1MEDMFXColumnSweep`](@ref) for
`PrognosticEDMFX`) and run it over the columns of `Y`. The static flags of the
sweep follow from the types of the cache and the model, so the sweep type is
inferred. With `options.skip_updraft_cloud_formation`, the EDMFX updraft step
takes the parameters of `_without_cloud_formation`.
"""
function _step_coupled_microphysics_sedimentation!(
    Y,
    p,
    dt,
    ::NonEquilibriumMicrophysics1M,
    turbconv_model,
    options,
)
    dev = ClimaComms.device(Y.c)
    cmp = CAP.microphysics_1m_params(p.params)
    mp = _fold(dev, cmp)
    if options.skip_updraft_cloud_formation &&
       (turbconv_model isa PrognosticEDMFX)
        mp_up = _fold(dev, _without_cloud_formation(cmp))
        _launch_coupled_1m_sweep!(Y, p, dt, turbconv_model, mp, mp_up)
    else
        _launch_coupled_1m_sweep!(Y, p, dt, turbconv_model, mp, mp)
    end
    return nothing
end

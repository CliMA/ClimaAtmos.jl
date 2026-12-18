# This file is included in Diagnostics.jl

# EDMFX diagnostics

###
# Updraft area fraction (3d)
###
compute_arup(state, cache, time) =
    compute_arup(state, cache, time, cache.atmos.turbconv_model)
compute_arup(_, _, _, turbconv_model) = error_diagnostic_variable("arup", turbconv_model)

function compute_arup(state, cache, _, ::PrognosticEDMFX)
    ᶜρaʲ = (state.c.sgsʲs.:1).ρa
    ᶜρʲ = cache.precomputed.ᶜρʲs.:1
    return @. lazy(draft_area(ᶜρaʲ, ᶜρʲ))
end

add_diagnostic_variable!(short_name = "arup", units = "",
    long_name = "Updraft Area Fraction",
    comments = "Area fraction of the first updraft",
    compute = compute_arup,
)

###
# Updraft density (3d)
###
compute_rhoaup(state, cache, time) =
    compute_rhoaup(state, cache, time, cache.atmos.turbconv_model)
compute_rhoaup(_, _, _, turbconv_model) =
    error_diagnostic_variable("rhoaup", turbconv_model)

compute_rhoaup(_, cache, _, ::PrognosticEDMFX) =
    cache.precomputed.ᶜρʲs.:1

add_diagnostic_variable!(short_name = "rhoaup", units = "kg m^-3",
    long_name = "Updraft Air Density",
    comments = "Density of the first updraft",
    compute = compute_rhoaup,
)

###
# Updraft w velocity (3d)
###
compute_waup(state, cache, time) =
    compute_waup(state, cache, time, cache.atmos.turbconv_model)
compute_waup(_, _, _, turbconv_model) = error_diagnostic_variable("waup", turbconv_model)

compute_waup(state, cache, _, ::PrognosticEDMFX) =
    @. lazy(w_component(WVec($(ᶜdraft_velocities(state, cache)[1]))))

add_diagnostic_variable!(short_name = "waup", units = "m s^-1",
    long_name = "Updraft Upward Air Velocity",
    comments = "Vertical wind component of the first updraft",
    compute = compute_waup,
)

###
# Updraft temperature (3d)
###
compute_taup(state, cache, time) =
    compute_taup(state, cache, time, cache.atmos.turbconv_model)
compute_taup(_, _, _, turbconv_model) = error_diagnostic_variable("taup", turbconv_model)

compute_taup(state, cache, _, ::PrognosticEDMFX) =
    ᶜdraft_thermo_tuples(state, cache).ᶜTʲs.:1

add_diagnostic_variable!(short_name = "taup", units = "K",
    long_name = "Updraft Air Temperature",
    comments = "Temperature of the first updraft",
    compute = compute_taup,
)

###
# Updraft potential temperature (3d)
###
compute_thetaaup(state, cache, time) =
    compute_thetaaup(state, cache, time, cache.atmos.turbconv_model)
compute_thetaaup(_, _, _, turbconv_model) =
    error_diagnostic_variable("thetaaup", turbconv_model)

function compute_thetaaup(state, cache, _, ::PrognosticEDMFX)
    thermo_params = CAP.thermodynamics_params(cache.params)
    (; ᶜρʲs) = cache.precomputed
    (; ᶜTʲs, ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs) = ᶜdraft_thermo_tuples(state, cache)
    return @. lazy(
        TD.potential_temperature(
            thermo_params,
            ᶜTʲs.:1, ᶜρʲs.:1, ᶜq_tot_nonnegʲs.:1, ᶜq_liqʲs.:1, ᶜq_iceʲs.:1,
        ),
    )
end

add_diagnostic_variable!(short_name = "thetaaup", units = "K",
    long_name = "Updraft Air Potential Temperature",
    comments = "Potential Temperature of the first updraft",
    compute = compute_thetaaup,
)

###
# Updraft specific enthalpy (3d)
###
compute_haup(state, cache, time) =
    compute_haup(state, cache, time, cache.atmos.turbconv_model)
compute_haup(_, _, _, turbconv_model) = error_diagnostic_variable("haup", turbconv_model)

function compute_haup(state, cache, _, ::PrognosticEDMFX)
    thermo_params = CAP.thermodynamics_params(cache.params)
    (; ᶜTʲs, ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs) = ᶜdraft_thermo_tuples(state, cache)
    return @. lazy(
        TD.enthalpy(
            thermo_params, ᶜTʲs.:1, ᶜq_tot_nonnegʲs.:1, ᶜq_liqʲs.:1,
            ᶜq_iceʲs.:1,
        ),
    )
end

add_diagnostic_variable!(short_name = "haup", units = "m^2 s^-2",
    long_name = "Updraft Air Specific Enthalpy",
    comments = "Specific enthalpy of the first updraft",
    compute = compute_haup,
)

###
# Updraft total specific humidity (3d)
###
compute_husup(state, cache, time) = compute_husup(
    state, cache, time, cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_husup(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute updraft specific humidity \
                               with a moist model and with EDMFX")

# TODO: use the actual q_tot
compute_husup(state, cache, _, ::MoistMicrophysics, ::PrognosticEDMFX) =
    ᶜdraft_thermo_tuples(state, cache).ᶜq_tot_nonnegʲs.:1

add_diagnostic_variable!(short_name = "husup", units = "kg kg^-1",
    long_name = "Updraft Specific Humidity",
    comments = "Specific humidity of the first updraft",
    compute = compute_husup,
)

###
# Updraft relative humidity (3d)
###
compute_hurup(state, cache, time) = compute_hurup(
    state, cache, time, cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_hurup(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute updraft relative humidity \
                               and with a moist model and with EDMFX")

function compute_hurup(state, cache, _,
    ::MoistMicrophysics, ::PrognosticEDMFX,
)
    thermo_params = CAP.thermodynamics_params(cache.params)
    (; ᶜp) = cache.precomputed
    (; ᶜTʲs, ᶜq_tot_nonnegʲs, ᶜq_liqʲs, ᶜq_iceʲs) = ᶜdraft_thermo_tuples(state, cache)
    return @. lazy(
        TD.relative_humidity(
            thermo_params, ᶜTʲs.:1, ᶜp, ᶜq_tot_nonnegʲs.:1, ᶜq_liqʲs.:1,
            ᶜq_iceʲs.:1,
        ),
    )
end

add_diagnostic_variable!(short_name = "hurup", units = "",
    long_name = "Updraft Relative Humidity",
    comments = "Relative humidity of the first updraft",
    compute = compute_hurup,
)

###
# Updraft liquid water specific humidity and number mixing ratio (3d)
###
compute_clwup(state, cache, time) = compute_clwup(
    state, cache, time, cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_clwup(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute updraft liquid water specific humidity \
                               and with a moist model and with EDMFX")

compute_clwup(state, cache, _,
    ::EquilibriumMicrophysics0M, ::PrognosticEDMFX,
) = ᶜdraft_thermo_tuples(state, cache).ᶜq_liqʲs.:1

compute_clwup(state, _, _, ::NonEquilibriumMicrophysics, ::PrognosticEDMFX) =
    (state.c.sgsʲs.:1).q_lcl

add_diagnostic_variable!(
    short_name = "clwup", units = "kg kg^-1",
    long_name = "Updraft Mass Fraction of Cloud Liquid Water",
    comments = """
    This is calculated as the mass of cloud liquid water in the first updraft divided by
    the mass of air (including the water in all phases) in the first updraft.
    """,
    compute = compute_clwup,
)

compute_cdncup(state, cache, time) = compute_cdncup(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_cdncup(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute updraft rain number mixing ratio \
                               with a 2M precip model and with EDMFX")

compute_cdncup(state, _, _, ::NonEquilibriumMicrophysics2M, ::PrognosticEDMFX) =
    (state.c.sgsʲs.:1).n_lcl

add_diagnostic_variable!(short_name = "cdncup", units = "kg^-1",
    long_name = "Updraft Number Mixing Ratio of Cloud Liquid Water",
    comments = """
    This is calculated as the number of cloud water droplets in the updraft divided by
    the mass of air (including the water in all phases) in the updraft.
    """,
    compute = compute_cdncup,
)

###
# Updraft ice water specific humidity (3d)
###
compute_cliup(state, cache, time) = compute_cliup(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_cliup(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute updraft ice water specific humidity \
                               with a moist model and with EDMFX")

compute_cliup(state, cache, _,
    ::EquilibriumMicrophysics0M, ::PrognosticEDMFX,
) = ᶜdraft_thermo_tuples(state, cache).ᶜq_iceʲs.:1

compute_cliup(state, _, _, ::NonEquilibriumMicrophysics, ::PrognosticEDMFX) =
    (state.c.sgsʲs.:1).q_icl

add_diagnostic_variable!(short_name = "cliup", units = "kg kg^-1",
    long_name = "Updraft Mass Fraction of Cloud Ice",
    comments = """
    This is calculated as the mass of cloud ice in the first updraft divided by
    the mass of air (including the water in all phases) in the first updraft.
    """,
    compute = compute_cliup,
)

###
# Updraft (convective) precipitation (2d)
###
compute_prup(state, cache, time) = compute_prup(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_prup(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute updraft precipitation \
                               with 0M microphysics and with PrognosticEDMFX")

compute_prup(_, cache, _, ::EquilibriumMicrophysics0M, ::PrognosticEDMFX) =
    cache.precomputed.col_integrated_updraft_precip

add_diagnostic_variable!(short_name = "prup", units = "kg m^-2 s^-1",
    long_name = "Updraft Precipitation",
    comments = """
    Column integral of the 0-moment precipitation sink of the updraft,
    ρa¹ dq_tot¹/dt, averaged over the substeps of the column physics step: the
    gross updraft (convective) production, before below-cloud evaporation.
    Same sign convention as `pr` (upward-positive, so negative when it
    precipitates). `pr` is net of below-cloud evaporation, so the gross
    environment (stratiform) production is `pr - prevap - prup` with
    `precipitation_evaporation_0m` on and `pr - prup` with it off.
    """,
    compute = compute_prup,
)

###
# Updraft rain water specific humidity and number mixing ratio (3d)
###
compute_husraup(state, cache, time) = compute_husraup(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_husraup(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute updraft rain water specific humidity
                               with a 1M or 2M precip model and with EDMFX")

compute_husraup(state, _, _,
    ::Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}, ::PrognosticEDMFX,
) = (state.c.sgsʲs.:1).q_rai

add_diagnostic_variable!(short_name = "husraup", units = "kg kg^-1",
    long_name = "Updraft Mass Fraction of Rain",
    comments = """
    This is calculated as the mass of rain in the first updraft divided by
    the mass of air (including the water in all phases) in the first updraft.
    """,
    compute = compute_husraup,
)

compute_ncraup(state, cache, time) = compute_ncraup(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_ncraup(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute updraft rain number mixing ratio
                               with a 2M precip model and with EDMFX")

compute_ncraup(state, _, _, ::NonEquilibriumMicrophysics2M, ::PrognosticEDMFX) =
    (state.c.sgsʲs.:1).n_rai

add_diagnostic_variable!(short_name = "ncraup", units = "kg^-1",
    long_name = "Updraft Number Mixing Ratio of Rain",
    comments = """
    This is calculated as the number of raindrops in the updraft divided by
    the mass of air (including the water in all phases) in the updraft.
    """,
    compute = compute_ncraup,
)

###
# Updraft snow specific humidity (3d)
###
compute_hussnup(state, cache, time) = compute_hussnup(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_hussnup(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute updraft snow specific humidity
                               with a 1M or 2M precip model and with EDMFX")

compute_hussnup(state, _, _,
    ::Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}, ::PrognosticEDMFX,
) = (state.c.sgsʲs.:1).q_sno

add_diagnostic_variable!(short_name = "hussnup", units = "kg kg^-1",
    long_name = "Updraft Mass Fraction of Snow",
    comments = """
    This is calculated as the mass of snow in the first updraft divided by
    the mass of air (including the water in all phases) in the first updraft.
    """,
    compute = compute_hussnup,
)

###
# Entrainment (3d)
###
compute_entr(state, cache, time) =
    compute_entr(state, cache, time, cache.atmos.turbconv_model)
compute_entr(_, _, _, turbconv_model) = error_diagnostic_variable("entr", turbconv_model)

function compute_entr(state, cache, _, ::PrognosticEDMFX)
    (; ᶜentr_vel_scaleʲs, ᶜentr_nonvel_rateʲs) = cache.precomputed
    ᶜuʲs = ᶜdraft_velocities(state, cache)
    ᶜlg = Fields.local_geometry_field(state.c)
    return @. lazy(
        compute_entrainment(
            ᶜentr_vel_scaleʲs.:1,
            ᶜentr_nonvel_rateʲs.:1,
            get_physical_w(ᶜuʲs.:1, ᶜlg),
        ),
    )
end

add_diagnostic_variable!(short_name = "entr", units = "s^-1",
    long_name = "Entrainment rate",
    comments = "Entrainment rate of the first updraft",
    compute = compute_entr,
)

compute_turbentr(state, cache, time) =
    compute_turbentr(state, cache, time, cache.atmos.turbconv_model)
compute_turbentr(_, _, _, turbconv_model) =
    error_diagnostic_variable("turbentr", turbconv_model)

compute_turbentr(_, cache, _, ::PrognosticEDMFX) =
    cache.precomputed.ᶜturb_entrʲs.:1

add_diagnostic_variable!(short_name = "turbentr", units = "s^-1",
    long_name = "Turbulent entrainment rate",
    comments = "Turbulent entrainment rate of the first updraft",
    compute = compute_turbentr,
)

###
# Detrainment (3d)
###
compute_detr(state, cache, time) =
    compute_detr(state, cache, time, cache.atmos.turbconv_model)
compute_detr(_, _, _, turbconv_model) = error_diagnostic_variable("detr", turbconv_model)

function compute_detr(state, cache, _, ::PrognosticEDMFX)
    (; ᶜρ_diffʲs, ᶜρʲs) = cache.precomputed
    (; ᶠgradᵥ_ᶜΦ) = cache.core
    turbconv_params = CAP.turbconv_params(cache.params)
    entr_detr_buoy_inv_tau_max = CAP.entr_detr_buoy_inv_tau_max(turbconv_params)
    detr_model = cache.atmos.edmfx_model.detr_model
    ᶠlg = Fields.local_geometry_field(state.f)
    ᶠdz = Fields.Δz_field(axes(state.f))
    ρaʲ = state.c.sgsʲs.:(1).ρa
    u₃ʲ = state.f.sgsʲs.:(1).u₃
    # Use ᶠbottom_bias_zero_bot so that detrainment diagnostics are not NaN at the first cell
    ᶠbottom_bias_zero_bot = Operators.BottomBiasedC2F(bottom = Operators.SetValue(0))
    # Evaluate the buoyancy inverse time scale at faces (where w and grad_Φ are
    # naturally defined) and interpolate to centers for smoother behaviour.
    ᶜbuoy_inv_time_scale = @. lazy(
        ᶜinterp(
            detr_buoy_inv_time_scale(
                u₃ʲ.components.data.:1 / ᶠdz,
                vertical_buoyancy_acceleration(
                    ᶠinterp(ᶜρ_diffʲs.:1),
                    ᶠgradᵥ_ᶜΦ,
                    ᶠlg,
                ),
                entr_detr_buoy_inv_tau_max,
            ),
        ),
    )
    return @. lazy(
        compute_detrainment(
            turbconv_params,
            draft_area(ρaʲ, ᶜρʲs.:1),
            ρaʲ,
            ᶜbuoy_inv_time_scale,
            ᶜdivᵥ(ᶠbottom_bias_zero_bot(ρaʲ) * u₃ʲ),
            detr_model,
        ),
    )
end

add_diagnostic_variable!(short_name = "detr", units = "s^-1",
    long_name = "Detrainment rate",
    comments = "Detrainment rate of the first updraft",
    compute = compute_detr,
)

###
# Environment area fraction (3d)
###
compute_aren(state, cache, time) =
    compute_aren(state, cache, time, cache.atmos.turbconv_model)
compute_aren(_, _, _, turbconv_model) = error_diagnostic_variable("aren", turbconv_model)

function compute_aren(state, cache, _, turbconv_model::PrognosticEDMFX)
    thermo_params = CAP.thermodynamics_params(cache.params)
    ᶜρa⁰ = @. lazy(ρa⁰(state.c.ρ, state.c.sgsʲs, turbconv_model))
    (; ᶜp) = cache.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(state, cache)
    ᶜρ⁰ = @. lazy(
        TD.air_density(
            thermo_params,
            ᶜT⁰,
            ᶜp,
            ᶜq_tot_nonneg⁰,
            ᶜq_liq⁰,
            ᶜq_ice⁰,
        ),
    )
    return @. lazy(draft_area(ᶜρa⁰, ᶜρ⁰))
end

add_diagnostic_variable!(short_name = "aren", units = "",
    long_name = "Environment Area Fraction",
    compute = compute_aren,
)

###
# Environment density (3d)
###
compute_rhoaen(state, cache, time) =
    compute_rhoaen(state, cache, time, cache.atmos.turbconv_model)
compute_rhoaen(_, _, _, turbconv_model) =
    error_diagnostic_variable("rhoaen", turbconv_model)

function compute_rhoaen(state, cache, _, ::PrognosticEDMFX)
    thermo_params = CAP.thermodynamics_params(cache.params)
    (; ᶜp) = cache.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(state, cache)
    return @. lazy(
        TD.air_density(
            thermo_params,
            ᶜT⁰,
            ᶜp,
            ᶜq_tot_nonneg⁰,
            ᶜq_liq⁰,
            ᶜq_ice⁰,
        ),
    )
end

add_diagnostic_variable!(short_name = "rhoaen", units = "kg m^-3",
    long_name = "Environment Air Density",
    compute = compute_rhoaen,
)

###
# Environment w velocity (3d)
###
compute_waen(state, cache, time) =
    compute_waen(state, cache, time, cache.atmos.turbconv_model)
compute_waen(_, _, _, turbconv_model) = error_diagnostic_variable("waen", turbconv_model)

compute_waen(state, cache, _, ::PrognosticEDMFX) =
    @. lazy(w_component(WVec($(ᶜenv_velocity(state, cache)))))

add_diagnostic_variable!(short_name = "waen", units = "m s^-1",
    long_name = "Environment Upward Air Velocity",
    comments = "Vertical wind component of the environment",
    compute = compute_waen,
)

###
# Environment temperature (3d)
###
compute_taen(state, cache, time) =
    compute_taen(state, cache, time, cache.atmos.turbconv_model)
compute_taen(_, _, _, turbconv_model) = error_diagnostic_variable("taen", turbconv_model)

compute_taen(state, cache, _, ::PrognosticEDMFX) = ᶜenv_thermo_fields(state, cache).ᶜT⁰

add_diagnostic_variable!(short_name = "taen", units = "K",
    long_name = "Environment Air Temperature",
    compute = compute_taen,
)

###
# Environment potential temperature (3d)
###
compute_thetaaen(state, cache, time) =
    compute_thetaaen(state, cache, time, cache.atmos.turbconv_model)
compute_thetaaen(_, _, _, turbconv_model) =
    error_diagnostic_variable("thetaaen", turbconv_model)

function compute_thetaaen(state, cache, _, ::PrognosticEDMFX)
    thermo_params = CAP.thermodynamics_params(cache.params)
    (; ᶜp) = cache.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(state, cache)
    ᶜρ⁰ = @. lazy(
        TD.air_density(
            thermo_params,
            ᶜT⁰,
            ᶜp,
            ᶜq_tot_nonneg⁰,
            ᶜq_liq⁰,
            ᶜq_ice⁰,
        ),
    )
    return @. lazy(
        TD.potential_temperature(
            thermo_params, ᶜT⁰, ᶜρ⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰,
        ),
    )
end

add_diagnostic_variable!(short_name = "thetaaen", units = "K",
    long_name = "Environment Air Potential Temperature",
    compute = compute_thetaaen,
)

###
# Environment specific enthalpy (3d)
###
compute_haen(state, cache, time) =
    compute_haen(state, cache, time, cache.atmos.turbconv_model)
compute_haen(_, _, _, turbconv_model) = error_diagnostic_variable("haen", turbconv_model)

function compute_haen(state, cache, _, ::PrognosticEDMFX)
    thermo_params = CAP.thermodynamics_params(cache.params)
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(state, cache)
    return @. lazy(
        TD.enthalpy(thermo_params, ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰),
    )
end

add_diagnostic_variable!(short_name = "haen", units = "K",
    long_name = "Environment Air Specific Enthalpy",
    compute = compute_haen,
)

###
# Environment total specific humidity (3d)
###
compute_husen(state, cache, time) = compute_husen(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_husen(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute environment specific humidity \
                               with a moist model and with PrognosticEDMFX")

compute_husen(state, cache, _, ::MoistMicrophysics, ::PrognosticEDMFX) =
    ᶜenv_thermo_fields(state, cache).ᶜq_tot_nonneg⁰

add_diagnostic_variable!(short_name = "husen", units = "kg kg^-1",
    long_name = "Environment Specific Humidity",
    compute = compute_husen,
)

###
# Environment relative humidity (3d)
###
compute_huren(state, cache, time) = compute_huren(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_huren(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute environment relative humidity \
                               with a moist model and with PrognosticEDMFX")

function compute_huren(state, cache, _, ::MoistMicrophysics, ::PrognosticEDMFX)
    thermo_params = CAP.thermodynamics_params(cache.params)
    (; ᶜp) = cache.precomputed
    (; ᶜT⁰, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰) = ᶜenv_thermo_fields(state, cache)
    return @. lazy(
        TD.relative_humidity(
            thermo_params, ᶜT⁰, ᶜp, ᶜq_tot_nonneg⁰, ᶜq_liq⁰, ᶜq_ice⁰,
        ),
    )
end

add_diagnostic_variable!(short_name = "huren", units = "",
    long_name = "Environment Relative Humidity",
    compute = compute_huren,
)

###
# Environment liquid water specific humidity and number mixing ratio (3d)
###
compute_clwen(state, cache, time) = compute_clwen(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_clwen(_, _, _, _, _) =
    error_diagnostic_variable(
        "Can only compute environment liquid water specific humidity \
         with a moist model and with PrognosticEDMFX",
    )

compute_clwen(state, cache, _, ::EquilibriumMicrophysics0M, ::PrognosticEDMFX) =
    ᶜenv_thermo_fields(state, cache).ᶜq_liq⁰

compute_clwen(state, cache, _, ::NonEquilibriumMicrophysics, ::PrognosticEDMFX) =
    ᶜspecific_env_value(@name(q_lcl), state, cache)

add_diagnostic_variable!(short_name = "clwen", units = "kg kg^-1",
    long_name = "Envrionment Mass Fraction of Cloud Liquid Water",
    comments = """
    This is calculated as the mass of cloud liquid water in the environment divided by
    the mass of air (including the water in all phases) in the environment.
    """,
    compute = compute_clwen,
)

compute_cdncen(state, cache, time) = compute_cdncen(state, cache, time,
    cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_cdncen(_, _, _, _, _) =
    error_diagnostic_variable(
        "Can only compute environment cloud liquid water \
         number mixing ratio with a 2M model and with PrognosticEDMFX",
    )

compute_cdncen(state, cache, _, ::NonEquilibriumMicrophysics2M, ::PrognosticEDMFX) =
    ᶜspecific_env_value(@name(n_lcl), state, cache)

add_diagnostic_variable!(short_name = "cdncen", units = "kg^-1",
    long_name = "Environment Number Mixing Ratio of Cloud Liquid Water",
    comments = """
    This is calculated as the number of cloud liquid droplets in the environment divided by
    the mass of air (including the water in all phases) in the environment.
    """,
    compute = compute_cdncen,
)

###
# Environment ice water specific humidity (3d)
###
compute_clien(state, cache, time) = compute_clien(
    state, cache, time, cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_clien(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute environment ice water specific humidity \
                               with a moist model and with PrognosticEDMFX")

compute_clien(state, cache, _, ::EquilibriumMicrophysics0M, ::PrognosticEDMFX) =
    ᶜenv_thermo_fields(state, cache).ᶜq_ice⁰

compute_clien(state, cache, _, ::NonEquilibriumMicrophysics, ::PrognosticEDMFX) =
    ᶜspecific_env_value(@name(q_icl), state, cache)

add_diagnostic_variable!(short_name = "clien", units = "kg kg^-1",
    long_name = "Environment Mass Fraction of Cloud Ice",
    comments = """
    This is calculated as the mass of cloud ice in the environment divided by
    the mass of air (including the water in all phases) in the environment.
    """,
    compute = compute_clien,
)

###
# Environment rain water specific humidity and number mixing ratio (3d)
###
compute_husraen(state, cache, time) = compute_husraen(
    state, cache, time, cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_husraen(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute environment rain specific humidity \
                               with a 1M or 2M model and with PrognosticEDMFX")

compute_husraen(state, cache, _,
    ::Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}, ::PrognosticEDMFX,
) = ᶜspecific_env_value(@name(q_rai), state, cache)

add_diagnostic_variable!(short_name = "husraen", units = "kg kg^-1",
    long_name = "Environment Mass Fraction of Rain",
    comments = """
    This is calculated as the mass of rain in the environment divided by
    the mass of air (including the water in all phases) in the environment.
    """,
    compute = compute_husraen,
)

compute_ncraen(state, cache, time) = compute_ncraen(
    state, cache, time, cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_ncraen(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute environment rain number mixing ratio \
                               with a 2M model and with PrognosticEDMFX")

compute_ncraen(state, cache, _, ::NonEquilibriumMicrophysics2M, ::PrognosticEDMFX) =
    ᶜspecific_env_value(@name(n_rai), state, cache)

add_diagnostic_variable!(short_name = "ncraen", units = "kg^-1",
    long_name = "Environment Number Mixing Ratio of Rain",
    comments = """
    This is calculated as the number of raindrops in the environment divided by
    the mass of air (including the water in all phases) in the environment.
    """,
    compute = compute_ncraen,
)

###
# Environment snow water specific humidity (3d)
###
compute_hussnen(state, cache, time) = compute_hussnen(
    state, cache, time, cache.atmos.microphysics_model, cache.atmos.turbconv_model,
)
compute_hussnen(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute environment snow specific humidity \
                               with a 1M or 2M model and with PrognosticEDMFX")

compute_hussnen(state, cache, _,
    ::Union{NonEquilibriumMicrophysics1M, NonEquilibriumMicrophysics2M}, ::PrognosticEDMFX,
) = ᶜspecific_env_value(@name(q_sno), state, cache)

add_diagnostic_variable!(short_name = "hussnen", units = "kg kg^-1",
    long_name = "Environment Mass Fraction of Snow",
    comments = """
    This is calculated as the mass of snow in the environment divided by
    the mass of air (including the water in all phases) in the environment.
    """,
    compute = compute_hussnen,
)

###
# Turbulent kinetic energy (3d)
###
compute_tke(state, cache, time) =
    compute_tke(state, cache, time, cache.atmos.turbconv_model)
compute_tke(_, _, _, turbconv_model) = error_diagnostic_variable("tke", turbconv_model)

compute_tke(state, _, _, ::Union{EDOnlyEDMFX, PrognosticEDMFX}) =
    @. lazy(specific(state.c.ρtke, state.c.ρ))

add_diagnostic_variable!(short_name = "tke", units = "m^2 s^-2",
    long_name = "Environment Turbulent Kinetic Energy",
    compute = compute_tke,
)

###
# Environment Wall Constrained Mixing Length (3d)
###
compute_lmixw(state, cache, time) =
    compute_lmixw(state, cache, time, cache.atmos.turbconv_model)
compute_lmixw(_, _, _, turbconv_model) = error_diagnostic_variable("lmixw", turbconv_model)
compute_lmixw(state, cache, _, ::PrognosticEDMFX) =
    ᶜmixing_length(state, cache, Val(:wall))

add_diagnostic_variable!(short_name = "lmixw", units = "m",
    long_name = "Environment Wall Constrained Mixing Length",
    compute = compute_lmixw,
)

###
# Environment TKE Balanced Mixing Length (3d)
###
compute_lmixtke(state, cache, time) =
    compute_lmixtke(state, cache, time, cache.atmos.turbconv_model)
compute_lmixtke(_, _, _, turbconv_model) =
    error_diagnostic_variable("lmixtke", turbconv_model)

compute_lmixtke(state, cache, _, ::PrognosticEDMFX) =
    ᶜmixing_length(state, cache, Val(:tke))

add_diagnostic_variable!(short_name = "lmixtke", units = "m",
    long_name = "Environment TKE Balanced Mixing Length",
    compute = compute_lmixtke,
)

###
# Environment Stability Mixing Length (3d)
###
compute_lmixb(state, cache, time) =
    compute_lmixb(state, cache, time, cache.atmos.turbconv_model)
compute_lmixb(_, _, _, turbconv_model) = error_diagnostic_variable("lmixb", turbconv_model)

compute_lmixb(state, cache, _, ::PrognosticEDMFX) =
    ᶜmixing_length(state, cache, Val(:buoy))

add_diagnostic_variable!(short_name = "lmixb", units = "m",
    long_name = "Environment Static Stability Mixing Length",
    compute = compute_lmixb,
)

###
# Diffusivity of heat (3d)
###
"""
    compute_edt(state, cache, time)

Compute the effective vertical eddy diffusivity for scalars, `edt`.

Dispatches on the pair `(cache.atmos.vertical_diffusion, cache.atmos.turbconv_model)`,
because the two are mutually exclusive: the standalone `VerticalDiffusion` and
`DecayWithHeightDiffusion` schemes require `turbconv_model === nothing`, whereas the EDMFX
methods require `vertical_diffusion === nothing`. Any other combination errors.
"""
compute_edt(state, cache, time) = compute_edt(
    state, cache, time, cache.atmos.vertical_diffusion, cache.atmos.turbconv_model,
)
compute_edt(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute heat diffusivity with \
                               vertical diffusion or EDMFX")

compute_edt(state, cache, _, model::VerticalDiffusion, ::Nothing) =
    ᶜcompute_eddy_diffusivity_coefficient(state.c.uₕ, cache.precomputed.ᶜp, model)
compute_edt(state, _, _, model::DecayWithHeightDiffusion, ::Nothing) =
    ᶜcompute_eddy_diffusivity_coefficient(state.c.ρ, model)

function compute_edt(state, cache, _,
    ::Nothing, ::Union{PrognosticEDMFX, EDOnlyEDMFX},
)
    # The effective scalar diffusivity the model applies to the grid-mean
    # fluxes: the face-native ᶠK_h (see set_face_diffusivities! and
    # step_edmf_and_env_turbulence!), interpolated to centers for output.
    (; ᶠK_h) = cache.precomputed
    return @. lazy(ᶜinterp(ᶠK_h))
end

add_diagnostic_variable!(short_name = "edt", units = "m^2 s^-1",
    long_name = "Eddy Diffusivity Coefficient for Temperature",
    standard_name = "atmosphere_heat_diffusivity",
    comments = "Effective vertical diffusion coefficient for scalars due to parameterized eddies (for EDMFX, the face-native coefficient applied to the grid-mean fluxes, interpolated to cell centers)",
    compute = compute_edt,
)

###
# Diffusivity of momentum (3d)
###
"""
    compute_evu(state, cache, time)

Compute the effective vertical eddy viscosity for momentum, `evu`.

Dispatches on the pair `(cache.atmos.vertical_diffusion, cache.atmos.turbconv_model)` in
the same mutually exclusive way as `compute_edt`. The standalone vertical-diffusion
schemes assume `K_u = K_h`, so those methods return the same coefficient as `edt`.
"""
compute_evu(state, cache, time) = compute_evu(
    state, cache, time, cache.atmos.vertical_diffusion, cache.atmos.turbconv_model,
)
compute_evu(_, _, _, _, _) =
    error_diagnostic_variable("Can only compute momentum diffusivity with \
                               vertical diffusion or EDMFX")

# this setup assumes ᶜK_u = ᶜK_h
compute_evu(state, cache, _, model::VerticalDiffusion, ::Nothing) =
    ᶜcompute_eddy_diffusivity_coefficient(state.c.uₕ, cache.precomputed.ᶜp, model)
compute_evu(state, _, _, model::DecayWithHeightDiffusion, ::Nothing) =
    ᶜcompute_eddy_diffusivity_coefficient(state.c.ρ, model)

function compute_evu(
    state,
    cache,
    _,
    ::Nothing,
    ::Union{PrognosticEDMFX, EDOnlyEDMFX},
)
    # The effective viscosity the model applies to the grid-mean momentum
    # flux: the face-native ᶠK_u, interpolated to centers for output.
    (; ᶠK_u) = cache.precomputed
    return @. lazy(ᶜinterp(ᶠK_u))
end

add_diagnostic_variable!(short_name = "evu", units = "m^2 s^-1",
    long_name = "Eddy Viscosity Coefficient for Momentum",
    standard_name = "atmosphere_momentum_diffusivity",
    comments = "Effective vertical diffusion coefficient for momentum due to parameterized eddies (for EDMFX, the face-native coefficient applied to the grid-mean momentum flux, interpolated to cell centers)",
    compute = compute_evu,
)

###
# Horizontal mixing length (3d)
###
compute_lmixh(state, cache, time) =
    compute_lmixh(state, cache, time, cache.atmos.turbconv_model)
compute_lmixh(_, _, _, turbconv_model) =
    error_diagnostic_variable("lmixh", turbconv_model)

function compute_lmixh(state, cache, _, ::Union{EDOnlyEDMFX, PrognosticEDMFX})
    Δx_h = horizontal_filter_scale(axes(state.c))
    return ᶜmixing_length(state, cache; grid_scale = Δx_h)
end

add_diagnostic_variable!(short_name = "lmixh", units = "m",
    long_name = "Environment Horizontal Mixing Length",
    comments = "Mixing length with the grid-scale limit set by the horizontal \
                node spacing rather than the resolvability filter scale",
    compute = compute_lmixh,
)

###
# Horizontal diffusivity of heat (3d)
###
compute_edth(state, cache, time) =
    compute_edth(state, cache, time, cache.atmos.turbconv_model)
compute_edth(_, _, _, turbconv_model) =
    error_diagnostic_variable("edth", turbconv_model)

function compute_edth(state, cache, _, ::Union{EDOnlyEDMFX, PrognosticEDMFX})
    hasproperty(cache.precomputed, :ᶜK_h_h) || error_diagnostic_variable(
        "Can only compute the horizontal eddy diffusivity when \
         `edmfx_sgs_horizontal_diffusive_flux` is enabled",
    )
    return cache.precomputed.ᶜK_h_h
end

add_diagnostic_variable!(short_name = "edth", units = "m^2 s^-1",
    long_name = "Horizontal Eddy Diffusivity Coefficient for Temperature",
    comments = "Horizontal diffusion coefficient for scalars in the EDMFX \
                horizontal SGS diffusive flux, reported from the cached \
                `ᶜK_h_h` applied by the tendency",
    compute = compute_edth,
)

###
# Horizontal diffusivity of momentum (3d)
###
compute_evuh(state, cache, time) =
    compute_evuh(state, cache, time, cache.atmos.turbconv_model)
compute_evuh(_, _, _, turbconv_model) =
    error_diagnostic_variable("evuh", turbconv_model)

function compute_evuh(state, cache, _, ::Union{EDOnlyEDMFX, PrognosticEDMFX})
    hasproperty(cache.precomputed, :ᶜK_u_h) || error_diagnostic_variable(
        "Can only compute the horizontal eddy viscosity when \
         `edmfx_sgs_horizontal_diffusive_flux` is enabled",
    )
    return cache.precomputed.ᶜK_u_h
end

add_diagnostic_variable!(short_name = "evuh", units = "m^2 s^-1",
    long_name = "Horizontal Eddy Viscosity Coefficient for Momentum",
    comments = "Horizontal eddy viscosity from the TKE-based closure with the \
                mixing length limited by the horizontal node spacing, reported \
                from the cached `ᶜK_u_h` applied by the tendency",
    compute = compute_evuh,
)

###
# Updraft passive gas tracer A (3d)
###
compute_q_gas_Aup(state, cache, time) =
    compute_q_gas_Aup(
        state, cache, time,
        cache.atmos.turbconv_model, cache.atmos.chemistry_model,
    )
compute_q_gas_Aup(_, _, _, turbconv_model, chemistry_model) =
    error_diagnostic_variable("q_gas_Aup", (turbconv_model, chemistry_model))

compute_q_gas_Aup(state, _, _, ::PrognosticEDMFX, ::GasPhaseChem) =
    (state.c.sgsʲs.:1).q_gas_A

add_diagnostic_variable!(
    short_name = "q_gas_Aup",
    units = "kg kg^-1",
    long_name = "Updraft Passive Gas Tracer A Concentration",
    comments = "Concentration of passive gas tracer A in the first updraft",
    compute = compute_q_gas_Aup,
)

###
# Updraft precipitation fallout and shaft (`edmfx_precip_fallout.jl`; 1M with
# `edmf_updraft_precip_fallout_timescale > 0`)
#
# The shaft diagnostics below read caches written by the last call of
# `additional_tendency!`, normally the last ARK stage of the step. When
# tendency diagnostics are output, `_additional_wrap!` (`tendency_diagnostics.jl`)
# calls it again on the output state and rewrites these caches, so the shaft
# diagnostics show that state or the last stage depending on whether they are
# computed after or before the tendency diagnostics (both are within the same
# step).
###
function compute_edmfprecipfo(state, cache, time)
    k = updraft_precip_fallout_rate(cache)
    (
        cache.atmos.turbconv_model isa PrognosticEDMFX &&
        cache.atmos.microphysics_model isa NonEquilibriumMicrophysics1M &&
        k > 0
    ) || error_diagnostic_variable(
        "edmfprecipfo requires prognostic_edmfx, 1M microphysics and \
         edmf_updraft_precip_fallout_timescale > 0",
    )
    sgsʲ = state.c.sgsʲs.:(1)
    (ᶜf_r, ᶜf_s) = ᶜupdraft_precip_fallout_rates(state, cache, k)
    return @. lazy(max(sgsʲ.ρa, 0) * (ᶜf_r + ᶜf_s))
end

add_diagnostic_variable!(short_name = "edmfprecipfo", units = "kg m^-3 s^-1",
    long_name = "Updraft Precipitation Fallout",
    comments = "Rain and snow mass leaving the first updraft per unit volume, \
                rho a (k_r q_rai + k_s q_sno) with k_x = k (1 - beta + beta \
                clamp(1 - w/v_x, 0, 1)), k = \
                min(1/edmf_updraft_precip_fallout_timescale, 1/(2 dt)) and \
                beta = edmf_updraft_precip_fallout_velocity_weight, before \
                the masking and depth gate of the precipitation shaft",
    compute = compute_edmfprecipfo,
)

function updraft_precip_shaft_cache(cache, short_name)
    (
        hasproperty(cache.precomputed, :shaft_W) &&
        CAP.edmf_updraft_precip_shaft(cache.params) > 0 &&
        updraft_precip_fallout_rate(cache) > 0
    ) || error_diagnostic_variable(
        "$short_name requires prognostic_edmfx, 1M microphysics, \
         edmf_updraft_precip_shaft = 1 or 2 and \
         edmf_updraft_precip_fallout_timescale > 0",
    )
    return cache.precomputed
end

compute_prshaft(state, cache, time) =
    updraft_precip_shaft_cache(cache, "prshaft").shaft_W

add_diagnostic_variable!(short_name = "prshaft", units = "kg m^-2 s^-1",
    long_name = "Updraft Precipitation Shaft Flux",
    comments = "Rain and snow released from the first updraft above its \
                cloud base and moved down the precipitation shaft to the \
                level just below the updraft cloud base (column integral of \
                rho a (k_r q_rai + k_s q_sno) on the release levels), at the \
                last tendency evaluation",
    compute = compute_prshaft,
)

function compute_zshaftd(state, cache, time)
    pc = updraft_precip_shaft_cache(cache, "zshaftd")
    o = zero(eltype(pc.shaft_W))
    return @. lazy(ifelse(pc.shaft_W > 0, pc.shaft_zd, o))
end

add_diagnostic_variable!(short_name = "zshaftd", units = "m",
    long_name = "Updraft Precipitation Shaft Deposit Altitude",
    comments = "Altitude of the cell center just below the first updraft's \
                cloud base, where the shaft precipitation is deposited \
                (edmf_updraft_precip_shaft = 1; with 2, the top of the \
                sub-cloud layer of the precipitating shaft); 0 where nothing \
                is released, at the last tendency evaluation",
    compute = compute_zshaftd,
)

###
# Precipitating shaft + diagnostic downdraft (PDS, `edmf_updraft_precip_shaft
# = 2`; `edmfx_precip_fallout.jl`): 2d and model levels
###
function pds_cache(cache, short_name)
    (
        hasproperty(cache.precomputed, :pds_E) &&
        CAP.edmf_updraft_precip_shaft(cache.params) == 2 &&
        updraft_precip_fallout_rate(cache) > 0
    ) || error_diagnostic_variable(
        "$short_name requires prognostic_edmfx, 1M microphysics, \
         edmf_updraft_precip_shaft = 2 and \
         edmf_updraft_precip_fallout_timescale > 0",
    )
    return cache.precomputed
end

compute_prpdssfc(state, cache, time) = pds_cache(cache, "prpdssfc").pds_Psfc

add_diagnostic_variable!(short_name = "prpdssfc", units = "kg m^-2 s^-1",
    long_name = "Precipitating Shaft Surface Precipitation",
    comments = "Updraft rain and snow released into the precipitating shaft \
                that reach the surface (deposited in the lowest cell), at \
                the last tendency evaluation",
    compute = compute_prpdssfc,
)

compute_pdsevap(state, cache, time) = pds_cache(cache, "pdsevap").pds_E

add_diagnostic_variable!(short_name = "pdsevap", units = "kg m^-2 s^-1",
    long_name = "Precipitating Shaft Evaporation",
    comments = "Column evaporation and sublimation of the precipitating \
                shaft (in the downdraft and in exposed air), prshaft - \
                prpdssfc, at the last tendency evaluation",
    compute = compute_pdsevap,
)

compute_pdsddmf(state, cache, time) = pds_cache(cache, "pdsddmf").pds_Mzd

add_diagnostic_variable!(short_name = "pdsddmf", units = "kg m^-2 s^-1",
    long_name = "Precipitating Shaft Downdraft Mass Flux",
    comments = "Column maximum of the downward grid-mean mass flux of the \
                precipitating-shaft downdraft (its value at the updraft \
                cloud base), at the last tendency evaluation; 0 without a \
                downdraft",
    compute = compute_pdsddmf,
)

compute_zpdslfs(state, cache, time) = pds_cache(cache, "zpdslfs").pds_zdd

add_diagnostic_variable!(short_name = "zpdslfs", units = "m",
    long_name = "Precipitating Shaft Downdraft Source Altitude",
    comments = "Altitude of the highest face with a precipitating-shaft \
                downdraft (the bottom face of its source cell), at the last \
                tendency evaluation; 0 without a downdraft",
    compute = compute_zpdslfs,
)

function compute_pdsmf(state, cache, time)
    pc = pds_cache(cache, "pdsmf")
    return @. lazy(ᶜinterp(getindex(pc.ᶠpds_out, 4)))
end

add_diagnostic_variable!(short_name = "pdsmf", units = "kg m^-2 s^-1",
    long_name = "Precipitating Shaft Downdraft Mass Flux Profile",
    comments = "Downward grid-mean mass flux of the precipitating-shaft \
                downdraft interpolated to cell centers, at the last tendency \
                evaluation (model levels only)",
    compute = compute_pdsmf,
)

function compute_pdsevap3d(state, cache, time)
    pc = pds_cache(cache, "pdsevap3d")
    ᶠo = pc.ᶠpds_out
    ᶜlv = pc.ᶜpds_lv
    return @. lazy(
        ᶜdivᵥ(Geometry.WVector(getindex(ᶠo, 1) + getindex(ᶠo, 2))) +
        getindex(ᶜlv, 1) +
        getindex(ᶜlv, 2),
    )
end

add_diagnostic_variable!(short_name = "pdsevap3d", units = "kg m^-3 s^-1",
    long_name = "Precipitating Shaft Evaporation Rate",
    comments = "Evaporation and sublimation of the precipitating-shaft \
                rain and snow per unit volume (in the downdraft and in \
                exposed air), at the last tendency evaluation (model levels \
                only)",
    compute = compute_pdsevap3d,
)

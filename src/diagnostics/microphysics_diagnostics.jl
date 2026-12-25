# This file is included in Diagnostics.jl

# ---------------------------------------------------------------------------
# Column unrepaired water deficit (2d)
# ---------------------------------------------------------------------------
compute_uwdef(state, cache, time) =
    compute_uwdef(state, cache, time, cache.atmos.microphysics_model)
compute_uwdef(_, _, _, model) = error_diagnostic_variable("uwdef", model)
compute_uwdef(_, cache, _, ::MoistMicrophysics) =
    cache.precomputed.col_unrepaired_water_deficit

add_diagnostic_variable!(;
    short_name = "uwdef",
    long_name = "Column Unrepaired Water Deficit",
    units = "kg m^-2",
    comments = "Column-integrated water deficit left unrepaired after the " *
               "two-stage conservative column water repair (vapor and " *
               "condensate donors). Zero whenever column water is sufficient " *
               "to restore non-negative vapor, or when `column_water_repair` " *
               "is disabled.",
    compute = compute_uwdef,
)

# ---------------------------------------------------------------------------
# Environment detrained-condensate non-equilibrium fraction (3d)
# ---------------------------------------------------------------------------
"""
    compute_fneq(state, cache, time)

Return a lazy 3D field of `f_neq = env_detrained_condensate_fraction(q_lcl⁰, q_icl⁰, σ_S, λ_eq) ∈ [0, 1]`,
measuring the fraction of environment cloud condensate above the SGS-quadrature
equilibrium expectation (`f_neq ≈ 0` in equilibrium stratiform decks; `f_neq ≈ 1`
in subsaturated convective detrainment layers). Default-off (`0-ULP` when
unrequested); requires 1M microphysics with `PrognosticEDMFX` and cached SGS
quadrature moments (`ᶜsgs_moments`).
"""
compute_fneq(state, cache, time) = compute_fneq(
    state,
    cache,
    time,
    cache.atmos.microphysics_model,
    cache.atmos.turbconv_model,
)
compute_fneq(_, _, _, mp_model, tc_model) =
    error_diagnostic_variable("fneq", (mp_model, tc_model))
function compute_fneq(
    state,
    cache,
    _,
    ::NonEquilibriumMicrophysics1M,
    ::PrognosticEDMFX,
)
    hasproperty(cache.precomputed, :ᶜsgs_moments) || error_diagnostic_variable(
        "fneq",
        (cache.atmos.microphysics_model, cache.atmos.turbconv_model),
    )
    ᶜq_lcl⁰ = ᶜspecific_env_value(@name(q_lcl), state, cache)
    ᶜq_icl⁰ = ᶜspecific_env_value(@name(q_icl), state, cache)
    (; ᶜsgs_moments) = cache.precomputed
    ᶜσ_S = ᶜsgs_moments.sigma_S
    ᶜλ_eq = ᶜsgs_moments.λ_eq
    return @. lazy(
        env_detrained_condensate_fraction(ᶜq_lcl⁰, ᶜq_icl⁰, ᶜσ_S, ᶜλ_eq),
    )
end

add_diagnostic_variable!(;
    short_name = "fneq",
    long_name = "Environment Detrained Condensate Fraction",
    units = "1",
    comments = "Fraction f_neq = clamp((q_c - q_c_eq) / q_c, 0, 1) of " *
               "environment cloud condensate (q_lcl^0 + q_icl^0) in excess of " *
               "the SGS-quadrature equilibrium condensate expectation.",
    compute = compute_fneq,
)

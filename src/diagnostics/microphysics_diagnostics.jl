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
# End-of-step S1 / SGS variance-fidelity diagnostics (2D: pilts, ginv;
# 3D: wup, fh, wst, s1fac). All populate even when c_h == c_neq == 0.
# ---------------------------------------------------------------------------
compute_pilts!(out, state, cache, time) =
    compute_pilts!(out, state, cache, time, cache.atmos.microphysics_model)
compute_pilts!(_, _, _, _, model) = error_diagnostic_variable("pilts", model)
function compute_pilts!(out, state, cache, _, ::MoistMicrophysics)
    FT = eltype(state.c.ρ)
    buf = isnothing(out) ? Fields.zeros(FT, Spaces.horizontal_space(axes(state.c))) : out
    return _compute_sgs_pilts_diag!(buf, state, cache)
end

add_diagnostic_variable!(;
    short_name = "pilts",
    long_name = "Normalized Lower-Tropospheric Stability",
    units = "1",
    comments = "End-of-step normalized lower-tropospheric stability Pi_LTS = " *
               "(theta_li(z_sfc + 0.35 H_sfc) - theta_li_1) / theta_li_1.",
    compute! = compute_pilts!,
)

compute_ginv!(out, state, cache, time) =
    compute_ginv!(out, state, cache, time, cache.atmos.microphysics_model)
compute_ginv!(_, _, _, _, model) = error_diagnostic_variable("ginv", model)
function compute_ginv!(out, state, cache, _, ::MoistMicrophysics)
    FT = eltype(state.c.ρ)
    buf = isnothing(out) ? Fields.zeros(FT, Spaces.horizontal_space(axes(state.c))) : out
    return _compute_sgs_ginv_diag!(buf, state, cache)
end

add_diagnostic_variable!(;
    short_name = "ginv",
    long_name = "S1 Lower-Tropospheric Stability Gate",
    units = "1",
    comments = "End-of-step S1 stability smoothstep gate G_inv(Pi_LTS) in [0, 1].",
    compute! = compute_ginv!,
)

for (sname, kind, longname, desc) in (
    (
        "wup",
        :wup,
        "Updraft Fidelity Blend Weight",
        "End-of-step realized W_up = (sum a*f*L / sum a) * lambda_env in [0, 1].",
    ),
    (
        "fh",
        :fh,
        "Horizontal Saturation-Excess Variance Share",
        "End-of-step realized horizontal variance share " *
        "f_h = sigma_h^2 / sigma_S^2 in [0, 1].",
    ),
    (
        "wst",
        :wst,
        "Stratiform Condensate Share Weight",
        "End-of-step realized stratiform condensate share weight w_st_share in [0, 1].",
    ),
    (
        "s1fac",
        :s1fac,
        "S1 Equilibrium Fidelity Attenuation Factor",
        "End-of-step realized alpha_eq_eff / alpha_eq in [1 - c_h, 1].",
    ),
)
    fn = Symbol("compute_$(sname)!")
    @eval begin
        function $(fn)(out, state, cache, time)
            return $(fn)(
                out, state, cache, time,
                cache.atmos.microphysics_model, cache.atmos.turbconv_model,
            )
        end
        $(fn)(_, _, _, _, mp_model, tc_model) =
            error_diagnostic_variable($sname, (mp_model, tc_model))
        function $(fn)(
            out,
            state,
            cache,
            _,
            ::NonEquilibriumMicrophysics1M,
            ::PrognosticEDMFX,
        )
            buf = isnothing(out) ? similar(state.c.ρ) : out
            return _compute_sgs_diag_3d!(
                Val($(QuoteNode(kind))),
                buf,
                state,
                cache,
            )
        end
        add_diagnostic_variable!(;
            short_name = $sname,
            long_name = $longname,
            units = "1",
            comments = $desc,
            compute! = $(fn),
        )
    end
end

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

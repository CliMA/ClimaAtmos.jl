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

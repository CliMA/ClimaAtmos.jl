# post_processing/edmf_scm_intercomparison.jl
#
# General EDMF intercomparison: profiles + timeseries comparing ClimaAtmos
# (blue) against PyCLES reference (orange). Variables absent from PyCLES are
# silently skipped on that side; the plot still shows ClimaAtmos data.
#
# All dependencies live in the shared .buildkite environment; always use
# --project=.buildkite (the CI Initialize step pre-installs it).
#
# Layout (12-column grid):
#   Row 1 profiles : θ_l | q_t | q_l | q_r | q_i | q_s
#   Row 2 profiles : a_up [1:2] | w_up [3:4] | TKE [5:6] | CF [7:8] | u & v [9:12]
#   Row 3 timeseries: LWP [1:3] | RWP [4:6] | IWP [7:9] | SWP [10:12]
#
# Usage:
#   julia --project=.buildkite post_processing/edmf_scm_intercomparison.jl \
#       --case BOMEX --sim_dir <nc_files_dir> \
#       [--ref_nc <PyCLES.nc>]  # omit to use the pycles_<case> artifact
#       [--output <out.pdf>]
#
# When --ref_nc is omitted the script looks for a single artifact named
# "pycles_scm_les_data" (populated from the root Artifacts.toml) and
# expects the reference NC file at <artifact_dir>/<case>.nc.

import ArgParse: ArgParseSettings, @add_arg_table!, parse_args
import NCDatasets: NCDataset
import CairoMakie
import ClimaAtmos as CA
import CloudMicrophysics.Microphysics1M as CM1
import Statistics: mean, std

include(joinpath(@__DIR__, "scm_literature_references.jl"))

# ── CLI ───────────────────────────────────────────────────────────────────────
s = ArgParseSettings()
#! format: off
@add_arg_table! s begin
    "--sim_dir"
        help = "Path to ClimaAtmos nc_files directory"
        default = ""
    "--ref_nc"
        help = "Path to PyCLES reference NetCDF file (omit to use Julia artifact)"
        default = ""
    "--output"
        help = "Output PDF path (defaults to <case>_intercomparison.pdf in cwd)"
        default = ""
    "--case"
        help = "Case name, e.g. Bomex, GABLS, DYCOMS_RF01 (required)"
        required = true
end
#! format: on
args = parse_args(s)

sim_dir_path = args["sim_dir"]
ref_nc_path = args["ref_nc"]
out_path = args["output"]
case_name = args["case"]

# ── Default output path ───────────────────────────────────────────────────────
if isempty(out_path)
    out_path = "$(lowercase(case_name))_intercomparison.pdf"
end



# ── Resolve reference NC via artifact if --ref_nc not given ──────────────────
lit_ref = literature_reference(case_name)
if isempty(ref_nc_path) && isnothing(lit_ref)
    artifact_name = "pycles_scm_les_data"
    try
        # Use find_artifacts_toml to walk up to the repo-root Artifacts.toml,
        # matching the same convention used by @clima_artifact / @artifact_str.
        import Pkg.Artifacts: ensure_artifact_installed, artifact_meta
        import Artifacts: find_artifacts_toml
        toml_path = find_artifacts_toml(dirname(@__DIR__))
        isnothing(toml_path) && error("No Artifacts.toml found above $(@__DIR__)")
        meta = artifact_meta(artifact_name, toml_path)
        isnothing(meta) && error("No artifact '$artifact_name' found in $toml_path")
        adir = ensure_artifact_installed(artifact_name, meta, toml_path)
        global ref_nc_path = joinpath(adir, "$(case_name).nc")
    catch e
        @warn "No --ref_nc supplied and artifact lookup for '$artifact_name' failed: $e\n" *
              "Plotting without PyCLES reference data."
    end
end

# ── Reference data ────────────────────────────────────────────────────────────
has_nc_ref = !isempty(ref_nc_path) && isfile(ref_nc_path)
has_lit_ref = !has_nc_ref && !isnothing(lit_ref)
has_ref = has_nc_ref || has_lit_ref
ref_label = has_lit_ref ? lit_ref.label : "PyCLES"
ref_nsigma = has_lit_ref ? lit_ref.nsigma : 2.0
combine_ice_snow = has_lit_ref && lit_ref.combine_ice_snow
combine_liq_ice =
    has_lit_ref && hasproperty(lit_ref, :combine_liq_ice) && lit_ref.combine_liq_ice
plot_rh_liq = has_lit_ref && hasproperty(lit_ref, :plot_rh_liq) && lit_ref.plot_rh_liq
plot_precip_flux =
    has_lit_ref && hasproperty(lit_ref, :plot_precip_flux) && lit_ref.plot_precip_flux

# Initialise ref variables to nothing so downstream code can check has_ref
ref_t = nothing
ref_z = nothing
ref_rho = nothing
ref_thetali = nothing;
ref_thetali_s = nothing
ref_qt = nothing;
ref_qt_s = nothing
ref_rh = nothing;
ref_rh_s = nothing
ref_ql = nothing;
ref_ql_s = nothing
ref_q_tot_cond = nothing;
ref_q_tot_cond_s = nothing
ref_q_tot_ice = nothing;
ref_q_tot_ice_s = nothing
ref_aup = nothing;
ref_aup_s = nothing
ref_wup = nothing;
ref_wup_s = nothing
ref_tke = nothing;
ref_tke_s = nothing
ref_cf = nothing;
ref_cf_s = nothing
ref_qr = nothing;
ref_qr_s = nothing
ref_qi = nothing;
ref_qi_s = nothing
ref_qs = nothing;
ref_qs_s = nothing
ref_prflux = nothing;
ref_prflux_s = nothing
ref_umean = nothing;
ref_umean_s = nothing
ref_vmean = nothing;
ref_vmean_s = nothing
ref_lwp = nothing
ref_lwp_s = nothing
ref_lwp_lo = nothing
ref_lwp_hi = nothing
ref_rwp = nothing
ref_iwp_ts = nothing
ref_iwp_s = nothing
ref_iwp_lo = nothing
ref_iwp_hi = nothing
ref_swp_ts = nothing
ref_tot_iwp = nothing
ref_tot_iwp_s = nothing
ref_tot_iwp_lo = nothing
ref_tot_iwp_hi = nothing
ref_tot_cwp = nothing
ref_tot_cwp_s = nothing
ref_tot_cwp_lo = nothing
ref_tot_cwp_hi = nothing
ref_prec = nothing
ref_prec_s = nothing
ref_prec_lo = nothing
ref_prec_hi = nothing
ref_t_h = nothing
ref_t_avg_end = nothing
ref_t_start_avg = nothing

LAST_N_HOURS = 3.0

function _diag_period_seconds(s::AbstractString)
    m = match(r"^(\d+(?:\.\d+)?)(w|M|y|Y)$", s)
    if !isnothing(m)
        val = parse(Float64, m.captures[1])
        u = m.captures[2]
        return val * (u == "w" ? 7 * 86400.0 : u == "M" ? 30 * 86400.0 : 365 * 86400.0)
    end
    return CA.time_to_seconds(String(s))
end

# Detect the instantaneous diagnostic period (`10m`, `6h`, etc.) in `sim_dir`.
function _detect_inst_period(sim_dir)
    (isempty(sim_dir) || !isdir(sim_dir)) && return "10m"
    periods = String[]
    for f in readdir(sim_dir)
        m = match(r"^(?:thetaa|hus|ta|wa|ua)_([^_]+)_inst\.nc$", f)
        !isnothing(m) && push!(periods, String(m.captures[1]))
    end
    isempty(periods) && return "10m"
    return periods[argmin(_diag_period_seconds.(periods))]
end

# Sniff ClimaAtmos t_end from any available profile file (before opening ref).
function _sim_t_end(sim_dir)
    isempty(sim_dir) && return nothing
    !isdir(sim_dir) && return nothing
    per = _detect_inst_period(sim_dir)
    # Try a handful of common profile names to find the first available file.
    for sn in ("thetaa", "hus", "ta", "wa", "ua")
        p = joinpath(sim_dir, "$(sn)_$(per)_inst.nc")
        if isfile(p)
            try
                ds = NCDataset(p)
                # `.var` reads seconds since the start date instead of decoded dates
                t = ds["time"].var[end]
                close(ds)
                return Float64(t)
            catch
            end
        end
    end
    return nothing
end

if has_nc_ref
    println("Loading reference: $ref_nc_path")
    ref_ds = NCDataset(ref_nc_path)
    prof = ref_ds.group["profiles"]
    ts_grp = ref_ds.group["timeseries"]

    # Auto-detect PyCLES export format:
    #   Old format: t and z_half are top-level; density is prof["rho"].
    #   New format (Stats.*.nc): t and z_half live inside the profiles group;
    #   density is in the reference group as rho0; water paths are direct
    #   timeseries variables (lwp, rwp, iwp, swp).
    ref_fmt_new = !haskey(ref_ds, "t")
    ref_t = (ref_fmt_new ? prof["t"] : ref_ds["t"])[:]           # seconds
    ref_z = (ref_fmt_new ? prof["z_half"] : ref_ds["z_half"])[:]  # metres
    ref_rho = ref_fmt_new ? ref_ds.group["reference"]["rho0"][:] : prof["rho"][:]

    # Averaging window: last LAST_N_HOURS of the run, anchored at the ClimaAtmos
    # t_end when sim data is available.  This ensures both sides average the same
    # absolute time period even when PyCLES ran longer than ClimaAtmos.
    _atmos_t_end = _sim_t_end(sim_dir_path)

    # Anchor the PyCLES window at the ClimaAtmos t_end (if known and earlier than
    # the PyCLES run end), so profiles are time-matched between the two models.
    ref_t_end = ref_t[end]
    ref_t_avg_end = isnothing(_atmos_t_end) ? ref_t_end : min(ref_t_end, _atmos_t_end)
    ref_t_start_avg = ref_t_avg_end - LAST_N_HOURS * 3600.0
    ref_mask = (ref_t .>= ref_t_start_avg) .& (ref_t .<= ref_t_avg_end)
    if sum(ref_mask) == 0
        ref_mask = ref_t .>= ref_t[end] / 2
        @warn "Last-$(LAST_N_HOURS)h window empty; using last half of run."
    end
    println("Reference: averaging last $(LAST_N_HOURS)h (",
        round(ref_t_start_avg / 3600, digits = 1), "–",
        round(ref_t_avg_end / 3600, digits = 1), "h)")

    # NCDatasets returns (z, t) for profile groups → transpose to (t, z)
    function load_prof(varname)
        return permutedims(prof[varname][:, :])
    end

    function ref_stats(field_tz; scale = 1.0)
        w = field_tz[ref_mask, :]
        mu = mean(w, dims = 1)[1, :] .* scale
        sig = std(w, dims = 1)[1, :] .* scale
        return mu, sig
    end

    # Graceful loader: returns (nothing, nothing) when variable absent
    function try_ref_stats(varname; scale = 1.0)
        haskey(prof, varname) || return nothing, nothing
        return ref_stats(load_prof(varname); scale)
    end

    # Core profiles (always present in PyCLES output)
    ref_thetali, ref_thetali_s = ref_stats(load_prof("thetali_mean"))
    ref_qt, ref_qt_s = ref_stats(load_prof("qt_mean"); scale = 1e3)
    ref_ql, ref_ql_s = ref_stats(load_prof("ql_mean"); scale = 1e3)
    ref_aup, ref_aup_s = ref_stats(load_prof("updraft_fraction"))
    ref_wup, ref_wup_s = ref_stats(load_prof("updraft_w"))
    ref_tke, ref_tke_s = ref_stats(load_prof("tke_mean"))

    # Optional profiles (case dependent; GABLS has no cloud_fraction etc.)
    ref_cf, ref_cf_s = try_ref_stats("cloud_fraction")
    ref_qr, ref_qr_s = try_ref_stats("qr_mean"; scale = 1e3)
    ref_qi, ref_qi_s = try_ref_stats("qi_mean"; scale = 1e3)
    ref_qs, ref_qs_s = try_ref_stats("qs_mean"; scale = 1e3)
    # u_translational_mean / v_translational_mean are the absolute-frame horizontal
    # velocities (same frame as ClimaAtmos ua/va), available in all PyCLES cases.
    ref_umean, ref_umean_s = try_ref_stats("u_translational_mean")
    ref_vmean, ref_vmean_s = try_ref_stats("v_translational_mean")

    # Reference timeseries
    ref_t_h = ref_t ./ 3600.0

    # LWP: old format uses 'lwp_mean', new format uses 'lwp'
    ref_lwp = if haskey(ts_grp, "lwp_mean")
        ts_grp["lwp_mean"][:] .* 1e3   # g/m²
    elseif haskey(ts_grp, "lwp")
        ts_grp["lwp"][:] .* 1e3        # g/m²
    else
        zeros(length(ref_t))
    end

    # Rain water path: read directly from new-format timeseries, or integrate profile
    ref_rwp = if haskey(ts_grp, "rwp")
        ts_grp["rwp"][:] .* 1e3        # g/m² (new format)
    elseif !isnothing(ref_qr)
        dz = diff(ref_z)
        dz = vcat(dz[1:1], (dz[1:(end - 1)] .+ dz[2:end]) ./ 2, dz[end:end])
        clamp.(load_prof("qr_mean") * (ref_rho .* dz), 0.0, Inf) .* 1e3   # g/m²
    else
        nothing
    end

    # Ice and snow water paths (available in new-format timeseries)
    ref_iwp_ts = haskey(ts_grp, "iwp") ? ts_grp["iwp"][:] .* 1e3 : nothing  # g/m²
    ref_swp_ts = haskey(ts_grp, "swp") ? ts_grp["swp"][:] .* 1e3 : nothing  # g/m²

    close(ref_ds)
elseif has_lit_ref
    println("Loading digitized literature reference for $case_name: $(lit_ref.label)")
    ref_t = lit_ref.t
    ref_z = lit_ref.z
    ref_t_h = lit_ref.t_h
    _atmos_t_end = _sim_t_end(sim_dir_path)
    t_win_start, t_win_end = lit_ref.t_avg_window .* 3600.0
    ref_t_avg_end = isnothing(_atmos_t_end) ? t_win_end : min(t_win_end, _atmos_t_end)
    ref_t_start_avg =
        ref_t_avg_end > t_win_start ? t_win_start : ref_t_avg_end / 2
    println(
        "Reference: averaging over literature window (",
        round(ref_t_start_avg / 3600, digits = 1), "–",
        round(ref_t_avg_end / 3600, digits = 1), "h)",
    )

    ref_thetali = lit_ref.thetali
    ref_thetali_s = lit_ref.thetali_s
    ref_qt = lit_ref.qt
    ref_qt_s = lit_ref.qt_s
    ref_rh = hasproperty(lit_ref, :rh) ? lit_ref.rh : nothing
    ref_rh_s = hasproperty(lit_ref, :rh_s) ? lit_ref.rh_s : nothing
    ref_ql = lit_ref.ql
    ref_ql_s = lit_ref.ql_s
    ref_q_tot_cond = hasproperty(lit_ref, :q_tot_cond) ? lit_ref.q_tot_cond : nothing
    ref_q_tot_cond_s =
        hasproperty(lit_ref, :q_tot_cond_s) ? lit_ref.q_tot_cond_s : nothing
    ref_q_tot_ice = lit_ref.q_tot_ice
    ref_q_tot_ice_s = lit_ref.q_tot_ice_s
    ref_aup = lit_ref.aup
    ref_aup_s = lit_ref.aup_s
    ref_wup = lit_ref.wup
    ref_wup_s = lit_ref.wup_s
    ref_tke = lit_ref.tke
    ref_tke_s = lit_ref.tke_s
    ref_cf = lit_ref.cf
    ref_cf_s = lit_ref.cf_s
    ref_qr = lit_ref.qr
    ref_qr_s = lit_ref.qr_s
    ref_qi = lit_ref.qi
    ref_qi_s = lit_ref.qi_s
    ref_qs = lit_ref.qs
    ref_qs_s = lit_ref.qs_s
    ref_prflux = hasproperty(lit_ref, :prflux) ? lit_ref.prflux : nothing
    ref_prflux_s = hasproperty(lit_ref, :prflux_s) ? lit_ref.prflux_s : nothing
    ref_umean = lit_ref.umean
    ref_umean_s = lit_ref.umean_s
    ref_vmean = lit_ref.vmean
    ref_vmean_s = lit_ref.vmean_s
    ref_lwp = lit_ref.lwp
    ref_lwp_s = lit_ref.lwp_s
    ref_lwp_lo = lit_ref.lwp_lo
    ref_lwp_hi = lit_ref.lwp_hi
    ref_rwp = lit_ref.rwp
    ref_iwp_ts = lit_ref.iwp_ts
    ref_iwp_s = hasproperty(lit_ref, :iwp_s) ? lit_ref.iwp_s : nothing
    ref_iwp_lo = hasproperty(lit_ref, :iwp_lo) ? lit_ref.iwp_lo : nothing
    ref_iwp_hi = hasproperty(lit_ref, :iwp_hi) ? lit_ref.iwp_hi : nothing
    ref_swp_ts = lit_ref.swp_ts
    ref_tot_iwp = lit_ref.tot_iwp
    ref_tot_iwp_s = lit_ref.tot_iwp_s
    ref_tot_iwp_lo = lit_ref.tot_iwp_lo
    ref_tot_iwp_hi = lit_ref.tot_iwp_hi
    ref_tot_cwp = hasproperty(lit_ref, :tot_cwp) ? lit_ref.tot_cwp : nothing
    ref_tot_cwp_s = hasproperty(lit_ref, :tot_cwp_s) ? lit_ref.tot_cwp_s : nothing
    ref_tot_cwp_lo = hasproperty(lit_ref, :tot_cwp_lo) ? lit_ref.tot_cwp_lo : nothing
    ref_tot_cwp_hi = hasproperty(lit_ref, :tot_cwp_hi) ? lit_ref.tot_cwp_hi : nothing
    ref_prec = hasproperty(lit_ref, :prec) ? lit_ref.prec : nothing
    ref_prec_s = hasproperty(lit_ref, :prec_s) ? lit_ref.prec_s : nothing
    ref_prec_lo = hasproperty(lit_ref, :prec_lo) ? lit_ref.prec_lo : nothing
    ref_prec_hi = hasproperty(lit_ref, :prec_hi) ? lit_ref.prec_hi : nothing
else
    @warn "No reference data available; plotting ClimaAtmos data only."
end

# ── ClimaAtmos simulation ─────────────────────────────────────────────────────
has_sim = !isempty(sim_dir_path) && isdir(sim_dir_path)

if !has_sim && !has_ref
    error(
        "Neither simulation data nor reference data available for $case_name — nothing to plot.",
    )
end

const SIM_INST_PERIOD = _detect_inst_period(sim_dir_path)

# When only sim data is available and ref didn't set the averaging window,
# derive t_end from the sim data so load_and_avg has a valid anchor.
if !has_ref && has_sim
    # Sniff ClimaAtmos t_end from any available profile file.
    for sn in ("thetaa", "hus", "ta", "wa", "ua")
        p = joinpath(sim_dir_path, "$(sn)_$(SIM_INST_PERIOD)_inst.nc")
        if isfile(p)
            try
                ds = NCDataset(p)
                global ref_t_avg_end = Float64(ds["time"].var[end])
                global ref_t_start_avg = ref_t_avg_end - LAST_N_HOURS * 3600.0
                close(ds)
                break
            catch
            end
        end
    end
    if isnothing(ref_t_avg_end)
        error("Cannot determine simulation time range for $case_name.")
    end
end

function sim_nc_path(short_name; reduction = "inst", period = SIM_INST_PERIOD)
    joinpath(sim_dir_path, "$(short_name)_$(period)_$(reduction).nc")
end

const SIM_PROF_CACHE = Dict{Tuple{String, String, Float64}, Tuple{Any, Any, Any}}()

# Returns (z_m, mean, std) averaged over [ref_t_start_avg, ref_t_avg_end];
# nothing-tuple if unavailable. Cached so plotting and xlims reuse one read.
function load_and_avg(short_name; scale = 1.0)
    return get!(SIM_PROF_CACHE, (String(short_name), "", Float64(scale))) do
        path = sim_nc_path(short_name)
        isfile(path) || return nothing, nothing, nothing
        try
            ds = NCDataset(path)
            t_ax = ds["time"].var[:]
            z_ax = ds["z"][:]
            data = ds[short_name][:, :] .* scale
            close(ds)
            t0 = ref_t_start_avg
            mask = (t_ax .>= t0) .& (t_ax .<= ref_t_avg_end)
            sum(mask) == 0 && (mask = t_ax .>= t_ax[end] / 2)
            w = data[mask, :]
            return z_ax, mean(w, dims = 1)[1, :], std(w, dims = 1)[1, :]
        catch e
            @warn "Could not load profile $short_name: $e"
            return nothing, nothing, nothing
        end
    end
end

# Returns (z_m, mean, std) of the sum of two profiles averaged over
# [ref_t_start_avg, ref_t_avg_end]. Cached so plotting and xlims reuse one read.
function load_and_avg_sum(sn1, sn2; scale = 1.0)
    return get!(SIM_PROF_CACHE, (String(sn1), String(sn2), Float64(scale))) do
        p1 = sim_nc_path(sn1)
        p2 = sim_nc_path(sn2)
        if !isfile(p1) && !isfile(p2)
            return nothing, nothing, nothing
        elseif !isfile(p2)
            return load_and_avg(sn1; scale)
        elseif !isfile(p1)
            return load_and_avg(sn2; scale)
        end
        try
            ds1 = NCDataset(p1)
            t_ax = ds1["time"].var[:]
            z_ax = ds1["z"][:]
            d1 = ds1[sn1][:, :] .* scale
            close(ds1)
            ds2 = NCDataset(p2)
            d2 = ds2[sn2][:, :] .* scale
            close(ds2)
            data = d1 .+ d2
            t0 = ref_t_start_avg
            mask = (t_ax .>= t0) .& (t_ax .<= ref_t_avg_end)
            sum(mask) == 0 && (mask = t_ax .>= t_ax[end] / 2)
            w = data[mask, :]
            return z_ax, mean(w, dims = 1)[1, :], std(w, dims = 1)[1, :]
        catch e
            @warn "Could not load summed profile $sn1 + $sn2: $e"
            return nothing, nothing, nothing
        end
    end
end

# Returns (z_m, mean, std) of relative humidity wrt liquid water (%) averaged
# over [ref_t_start_avg, ref_t_avg_end]. Uses `ssatl` (`RH_liq - 1`) when
# available, falling back to `ta` + `pfull` + `hus` or `hur`.
function load_rh_liq_profile()
    return get!(SIM_PROF_CACHE, ("__rh_liq_pct__", "", 1.0)) do
        p_ssat = sim_nc_path("ssatl")
        if isfile(p_ssat)
            try
                ds = NCDataset(p_ssat)
                t_ax = ds["time"].var[:]
                z_ax = ds["z"][:]
                data = (ds["ssatl"][:, :] .+ 1.0) .* 100.0
                close(ds)
                mask = (t_ax .>= ref_t_start_avg) .& (t_ax .<= ref_t_avg_end)
                sum(mask) == 0 && (mask = t_ax .>= t_ax[end] / 2)
                w = data[mask, :]
                return z_ax, mean(w, dims = 1)[1, :], std(w, dims = 1)[1, :]
            catch e
                @warn "Could not load ssatl for RH_liq: $e"
            end
        end
        p_ta = sim_nc_path("ta")
        p_pf = sim_nc_path("pfull")
        p_qt = sim_nc_path("hus")
        if isfile(p_ta) && isfile(p_pf) && isfile(p_qt)
            try
                ds_t = NCDataset(p_ta)
                t_ax = ds_t["time"].var[:]
                z_ax = ds_t["z"][:]
                ta = Float64.(ds_t["ta"][:, :])
                close(ds_t)
                ds_p = NCDataset(p_pf)
                pf = Float64.(ds_p["pfull"][:, :])
                close(ds_p)
                ds_q = NCDataset(p_qt)
                qt = Float64.(ds_q["hus"][:, :])
                close(ds_q)
                ql = zeros(Float64, size(qt))
                pc_l = sim_nc_path("clw")
                if isfile(pc_l)
                    dsc = NCDataset(pc_l)
                    ql .= max.(0.0, Float64.(dsc["clw"][:, :]))
                    close(dsc)
                end
                qi = zeros(Float64, size(qt))
                pc_i = sim_nc_path("cli")
                if isfile(pc_i)
                    dsc = NCDataset(pc_i)
                    qi .= max.(0.0, Float64.(dsc["cli"][:, :]))
                    close(dsc)
                end
                tps = CA.Parameters.thermodynamics_params(
                    CA.ClimaAtmosParameters(Float64),
                )
                rh_pct = [
                    begin
                        qti = max(0.0, qt[it, iz])
                        qli = ql[it, iz]
                        qii = qi[it, iz]
                        qvi = max(0.0, qti - qli - qii)
                        ρi = TD.air_density(tps, ta[it, iz], pf[it, iz], qti, qli, qii)
                        100.0 *
                        (1.0 + TD.supersaturation(tps, qvi, ρi, ta[it, iz], TD.Liquid()))
                    end for it in axes(ta, 1), iz in axes(ta, 2)
                ]
                mask = (t_ax .>= ref_t_start_avg) .& (t_ax .<= ref_t_avg_end)
                sum(mask) == 0 && (mask = t_ax .>= t_ax[end] / 2)
                w = rh_pct[mask, :]
                return z_ax, mean(w, dims = 1)[1, :], std(w, dims = 1)[1, :]
            catch e
                @warn "Could not reconstruct RH_liq from ta/pfull/hus: $e"
            end
        end
        return load_and_avg("hur"; scale = 100.0)
    end
end

# Returns (z_m, mean, std) of downward precipitation sedimentation flux
# (mm/day) averaged over [ref_t_start_avg, ref_t_avg_end]. Prefers the native
# `prflux` diagnostic and falls back to offline 1M Chen2022 terminal velocities
# evaluated on `rhoa`, `husra`, and `hussn` when `prflux` is absent.
function load_precip_flux_profile()
    z_p, mu_p, sig_p = load_and_avg("prflux"; scale = -86400.0)
    !isnothing(z_p) && return z_p, mu_p, sig_p
    return get!(SIM_PROF_CACHE, ("__prflux_fallback__", "", 86400.0)) do
        p_rho = sim_nc_path("rhoa")
        p_qr = sim_nc_path("husra")
        p_qs = sim_nc_path("hussn")
        (isfile(p_rho) && (isfile(p_qr) || isfile(p_qs))) ||
            return nothing, nothing, nothing
        try
            ds_rho = NCDataset(p_rho)
            t_ax = ds_rho["time"].var[:]
            z_ax = ds_rho["z"][:]
            rho = Float64.(ds_rho["rhoa"][:, :])
            close(ds_rho)
            qr = zeros(Float64, size(rho))
            if isfile(p_qr)
                ds_r = NCDataset(p_qr)
                qr .= max.(0.0, Float64.(ds_r["husra"][:, :]))
                close(ds_r)
            end
            qs = zeros(Float64, size(rho))
            if isfile(p_qs)
                ds_s = NCDataset(p_qs)
                qs .= max.(0.0, Float64.(ds_s["hussn"][:, :]))
                close(ds_s)
            end
            params = CA.ClimaAtmosParameters(Float64)
            cmc = CA.Parameters.microphysics_cloud_params(params)
            cmp = CA.Parameters.microphysics_1m_params(params)
            flx = zeros(Float64, size(rho))
            for idx in eachindex(rho)
                ρi = max(rho[idx], eps(Float64))
                qri = qr[idx]
                qsi = qs[idx]
                wr =
                    qri > 0 ?
                    CM1.terminal_velocity(
                        cmp.precip.rain,
                        cmc.Ch2022.rain,
                        ρi,
                        max(qri, 1e-8),
                    ) : 0.0
                ws =
                    qsi > 0 ?
                    CM1.terminal_velocity(cmp.precip.snow, cmc.Ch2022.large_ice, ρi, qsi) :
                    0.0
                flx[idx] = 86400.0 * ρi * (qri * wr + qsi * ws)
            end
            mask = (t_ax .>= ref_t_start_avg) .& (t_ax .<= ref_t_avg_end)
            sum(mask) == 0 && (mask = t_ax .>= t_ax[end] / 2)
            w = flx[mask, :]
            return z_ax, mean(w, dims = 1)[1, :], std(w, dims = 1)[1, :]
        catch e
            @warn "Could not compute fallback precipitation flux profile: $e"
            return nothing, nothing, nothing
        end
    end
end

const TS_IN_DAYS = (ref_t_avg_end / 3600.0) >= 240.0
const TS_H_SCALE = TS_IN_DAYS ? (1.0 / 24.0) : 1.0
const TS_XLABEL = TS_IN_DAYS ? "time (days)" : "time (h)"

# Returns (t_plot, values) for a scalar timeseries clipped to ref_t_avg_end;
# nothing-tuple if unavailable.
function load_ts(short_name; scale = 1.0)
    path = sim_nc_path(short_name)
    isfile(path) || return nothing, nothing
    try
        ds = NCDataset(path)
        t = ds["time"].var[:]
        data = ds[short_name][:] .* scale
        close(ds)
        mask = t .<= ref_t_avg_end
        return (t[mask] ./ 3600.0) .* TS_H_SCALE, data[mask]
    catch e
        @warn "Could not load timeseries $short_name: $e"
        return nothing, nothing
    end
end

function load_ts_sum(sn1, sn2; scale = 1.0)
    t1, y1 = load_ts(sn1; scale)
    t2, y2 = load_ts(sn2; scale)
    if isnothing(t1) && isnothing(t2)
        return nothing, nothing
    elseif isnothing(t2)
        return t1, y1
    elseif isnothing(t1)
        return t2, y2
    end
    n = min(length(t1), length(t2))
    return t1[1:n], y1[1:n] .+ y2[1:n]
end

# Running mean + std over a centred ±WINDOW_H/2 window
WINDOW_H = 1.0
function running_stats(t_h, y; window_h = WINDOW_H)
    n = length(t_h)
    mu = similar(y, Float64)
    sig = similar(y, Float64)
    for i in 1:n
        mask = abs.(t_h .- t_h[i]) .<= window_h / 2
        pts = y[mask]
        mu[i] = mean(pts)
        sig[i] = length(pts) > 1 ? std(pts) : 0.0
    end
    return mu, sig
end

# ── Figure ─────────────────────────────────────────────────────────────────────
# 12-column grid: Row 1 profile panels (×6) each span 2 cols; Row 2 has 5
# panels (first 4 × 2 cols, u/v panel spans remaining 4 cols); Row 3
# timeseries panels (×4) each span 3 cols.

const REF_COLOR = "#e07b39"   # orange – Reference (PyCLES or Literature)
const V_REF_COLOR = "#c0392b"   # red    – Reference v
const SIM_COLOR = "#2e6da4"   # blue   – ClimaAtmos
const V_SIM_COLOR = "#27ae60"   # green  – ClimaAtmos v (and q_s / SWP in combined-ice mode)
const LWIDTH = 2.5

# Determine subtitle for the figure header
_subtitle = if has_sim && has_ref
    "ClimaAtmos (blue) vs $ref_label (orange)"
elseif has_sim
    "ClimaAtmos only (no reference)"
else
    "$ref_label reference only"
end

_avg_label = if has_lit_ref
    if TS_IN_DAYS
        "$(round(ref_t_start_avg / 86400, digits = 1))–$(round(ref_t_avg_end / 86400, digits = 1))d average"
    else
        "$(round(ref_t_start_avg / 3600, digits = 1))–$(round(ref_t_avg_end / 3600, digits = 1))h average"
    end
else
    "last $(Int(LAST_N_HOURS))h average"
end

fig = CairoMakie.Figure(size = (1900, 1050))
fig[0, 1:12] = CairoMakie.Label(
    fig,
    "$case_name intercomparison  ·  $_avg_label  ·  " * _subtitle,
    fontsize = 14, tellwidth = false,
)

# Tropospheric altitude ceilings (km) for deep-column cases plotted without
# reference profiles, so 60 km stratospheric levels do not dominate panel axes.
const CASE_PLOT_ZMAX_KM = Dict(
    "GATE_III" => 20.0,
    "RCEMIP" => 20.0,
)

# Determine z range for profile ylims: prefer ref, fall back to sim
z_km = if has_ref
    ref_z ./ 1e3
else
    # Get z from the first available sim variable
    let _z_ax = nothing
        for sn in ("thetaa", "hus", "clw")
            path = sim_nc_path(sn)
            isfile(path) || continue
            try
                ds = NCDataset(path)
                _z_ax = ds["z"][:] ./ 1e3
                close(ds)
                break
            catch
            end
        end
        z_cap = get(CASE_PLOT_ZMAX_KM, uppercase(strip(case_name)), nothing)
        if isnothing(_z_ax)
            [0.0, 3.0] # fallback range
        elseif !isnothing(z_cap)
            [0.0, min(maximum(_z_ax), z_cap)]
        else
            _z_ax
        end
    end
end

function make_profile_ax(pos, xlabel, title)
    ax = CairoMakie.Axis(pos;
        ylabel = "z (km)", xlabel = xlabel, title = title,
        titlesize = 11, xlabelsize = 10, ylabelsize = 10)
    CairoMakie.ylims!(ax, 0, maximum(z_km))
    CairoMakie.hidespines!(ax, :t, :r)
    return ax
end

function make_ts_ax(pos, ylabel, title)
    ax = CairoMakie.Axis(pos;
        xlabel = TS_XLABEL, ylabel = ylabel, title = title,
        titlesize = 11, xlabelsize = 10, ylabelsize = 10)
    CairoMakie.xlims!(ax, 0, (ref_t_avg_end / 3600) * TS_H_SCALE)   # clip to shared run end
    CairoMakie.hidespines!(ax, :t, :r)
    return ax
end

# Row 1: thermodynamic + water species profiles (2 cols each)
ax1 = make_profile_ax(fig[1, 1:2], "θ_l (K)", "Liq-ice pot. temperature")
ax2 = if plot_rh_liq
    make_profile_ax(fig[1, 3:4], "RH_l (%)", "Rel. humidity (wrt liquid)")
else
    make_profile_ax(fig[1, 3:4], "q_t (g/kg)", "Total water")
end
if combine_liq_ice
    ax3 = make_profile_ax(fig[1, 5:6], "q_l, q_i (g/kg)", "Cloud liquid & ice")
    ax4 = make_profile_ax(
        fig[1, 7:8],
        "q_l + q_i (g/kg)",
        "Total condensate (q_l + q_i)",
    )
    if plot_precip_flux
        ax5 = make_profile_ax(fig[1, 9:10], "q_r, q_s (g/kg)", "Rain & snow")
        ax6 = make_profile_ax(fig[1, 11:12], "P (mm/day)", "Precipitation flux")
    else
        ax5 = make_profile_ax(fig[1, 9:10], "q_r (g/kg)", "Rain water")
        ax6 = make_profile_ax(fig[1, 11:12], "q_s (g/kg)", "Snow")
    end
elseif combine_ice_snow
    ax3 = make_profile_ax(fig[1, 5:6], "q_l (g/kg)", "Liquid cloud water")
    ax4 = make_profile_ax(fig[1, 7:8], "q_r (g/kg)", "Rain water")
    ax5 = make_profile_ax(fig[1, 9:10], "q_i, q_s (g/kg)", "Cloud ice & snow")
    ax6 = make_profile_ax(fig[1, 11:12], "q_i + q_s (g/kg)", "Total ice (q_i + q_s)")
else
    ax3 = make_profile_ax(fig[1, 5:6], "q_l (g/kg)", "Liquid cloud water")
    ax4 = make_profile_ax(fig[1, 7:8], "q_r (g/kg)", "Rain water")
    ax5 = make_profile_ax(fig[1, 9:10], "q_i (g/kg)", "Cloud ice")
    ax6 = make_profile_ax(fig[1, 11:12], "q_s (g/kg)", "Snow")
end

# Row 2: dynamics + turbulence (first 4 panels × 2 cols; u/v panel × 4 cols)
ax7 = make_profile_ax(fig[2, 1:2], "a_up (–)", "Updraft area fraction")
ax8 = make_profile_ax(fig[2, 3:4], "w_up (m/s)", "Updraft velocity")
ax9 = make_profile_ax(fig[2, 5:6], "TKE (m²/s²)", "Turbulent kinetic energy")
ax10 = make_profile_ax(fig[2, 7:8], "cloud fraction (–)", "Cloud fraction")
ax12 = make_profile_ax(fig[2, 9:12], "u, v (m/s)", "Horiz. translational velocity")

# Row 3: water path and precipitation timeseries (3 cols each)
if combine_liq_ice
    ax13 = make_ts_ax(fig[3, 1:3], "LWP, IWP (g/m²)", "Liquid & ice water paths")
    ax14 = make_ts_ax(fig[3, 4:6], "LWP + IWP (g/m²)", "Total cloud water path")
    ax15 = make_ts_ax(fig[3, 7:9], "RWP, SWP (g/m²)", "Rain & snow water paths")
    ax16 = make_ts_ax(fig[3, 10:12], "PREC (mm/day)", "Surface precipitation")
elseif combine_ice_snow
    ax13 = make_ts_ax(fig[3, 1:3], "LWP (g/m²)", "Liquid water path")
    ax14 = make_ts_ax(fig[3, 4:6], "RWP (g/m²)", "Rain water path")
    ax15 = make_ts_ax(fig[3, 7:9], "IWP, SWP (g/m²)", "Ice & snow water paths")
    ax16 = make_ts_ax(fig[3, 10:12], "IWP + SWP (g/m²)", "Total ice water path")
else
    ax13 = make_ts_ax(fig[3, 1:3], "LWP (g/m²)", "Liquid water path")
    ax14 = make_ts_ax(fig[3, 4:6], "RWP (g/m²)", "Rain water path")
    ax15 = make_ts_ax(fig[3, 7:9], "IWP (g/m²)", "Ice water path")
    ax16 = make_ts_ax(fig[3, 10:12], "SWP (g/m²)", "Snow water path")
end

# ── Drawing helpers ───────────────────────────────────────────────────────────
# Profile shading band (polygon, horizontal at each z level)
function profile_band!(ax, mu, sig, z, color; nsigma = 2, alpha = 0.25)
    (isnothing(mu) || isnothing(sig)) && return
    lo = mu .- nsigma .* sig
    hi = mu .+ nsigma .* sig
    xs = vcat(lo, reverse(hi))
    ys = vcat(z, reverse(z))
    CairoMakie.poly!(ax, [CairoMakie.Point2f(x, y) for (x, y) in zip(xs, ys)];
        color = (color, alpha), strokewidth = 0)
end

# Timeseries shading band (symmetric ± nsigma*σ, skipping NaNs)
function ts_band!(ax, t, mu, sig, color; nsigma = 2, alpha = 0.25)
    (isnothing(mu) || isnothing(sig) || isempty(t)) && return
    valid = isfinite.(mu) .& isfinite.(sig)
    any(valid) || return
    CairoMakie.band!(
        ax,
        t[valid],
        mu[valid] .- nsigma .* sig[valid],
        mu[valid] .+ nsigma .* sig[valid];
        color = (color, alpha),
    )
end

# Timeseries shading band from explicit [lo, hi] bounds (e.g. asymmetric quartiles)
function ts_bounds_band!(ax, t, lo, hi, color; alpha = 0.25)
    (isnothing(lo) || isnothing(hi) || isempty(t)) && return
    valid = isfinite.(lo) .& isfinite.(hi)
    any(valid) || return
    CairoMakie.band!(ax, t[valid], lo[valid], hi[valid]; color = (color, alpha))
end

function ref_line!(ax, x, z; label = ref_label, color = REF_COLOR, kw...)
    CairoMakie.lines!(ax, x, z; color, linewidth = LWIDTH, label, kw...)
end
function sim_line!(ax, x, z; label = "ClimaAtmos", color = SIM_COLOR, kw...)
    CairoMakie.lines!(ax, x, z; color, linewidth = LWIDTH, label, kw...)
end
function ref_ts_line!(ax, t, y; label = ref_label)
    (isempty(t) || !any(isfinite, y)) && return
    CairoMakie.lines!(ax, t, y; color = REF_COLOR, linewidth = LWIDTH, label)
end
function sim_ts_line!(ax, t, y; label = "ClimaAtmos", color = SIM_COLOR)
    isempty(t) && return
    CairoMakie.lines!(ax, t, y; color, linewidth = LWIDTH, label)
end
function plot_ref_ts!(ax, t, mu, sig = nothing, lo = nothing, hi = nothing)
    (isnothing(mu) || isempty(t)) && return
    if !isnothing(lo) && !isnothing(hi)
        ts_bounds_band!(ax, t, lo, hi, REF_COLOR)
    elseif !isnothing(sig)
        ts_band!(ax, t, mu, sig, REF_COLOR; nsigma = ref_nsigma)
    end
    ref_ts_line!(ax, t, mu)
end

# ── Reference profiles & timeseries ───────────────────────────────────────────
if has_ref
    for (ax, mu, sig) in [
        (ax1, ref_thetali, ref_thetali_s),
        (ax2, plot_rh_liq ? ref_rh : ref_qt, plot_rh_liq ? ref_rh_s : ref_qt_s),
        (ax7, ref_aup, ref_aup_s),
        (ax8, ref_wup, ref_wup_s),
        (ax9, ref_tke, ref_tke_s),
        (ax10, ref_cf, ref_cf_s),
    ]
        isnothing(mu) && continue
        profile_band!(ax, mu, sig, z_km, REF_COLOR; nsigma = ref_nsigma)
        ref_line!(ax, mu, z_km)
    end

    if combine_liq_ice
        for (ax, mu, sig) in (
            plot_precip_flux ?
            [
                (ax4, ref_q_tot_cond, ref_q_tot_cond_s),
                (ax6, ref_prflux, ref_prflux_s),
            ] :
            [
                (ax4, ref_q_tot_cond, ref_q_tot_cond_s),
                (ax5, ref_qr, ref_qr_s),
                (ax6, ref_qs, ref_qs_s),
            ]
        )
            isnothing(mu) && continue
            profile_band!(ax, mu, sig, z_km, REF_COLOR; nsigma = ref_nsigma)
            ref_line!(ax, mu, z_km)
        end
    elseif combine_ice_snow
        for (ax, mu, sig) in [
            (ax3, ref_ql, ref_ql_s),
            (ax4, ref_qr, ref_qr_s),
            (ax6, ref_q_tot_ice, ref_q_tot_ice_s),
        ]
            isnothing(mu) && continue
            profile_band!(ax, mu, sig, z_km, REF_COLOR; nsigma = ref_nsigma)
            ref_line!(ax, mu, z_km)
        end
    else
        for (ax, mu, sig) in [
            (ax3, ref_ql, ref_ql_s),
            (ax4, ref_qr, ref_qr_s),
            (ax5, ref_qi, ref_qi_s),
            (ax6, ref_qs, ref_qs_s),
        ]
            isnothing(mu) && continue
            profile_band!(ax, mu, sig, z_km, REF_COLOR; nsigma = ref_nsigma)
            ref_line!(ax, mu, z_km)
        end
    end

    # u & v: separate solid lines with distinct colors per component
    if !isnothing(ref_umean)
        profile_band!(ax12, ref_umean, ref_umean_s, z_km, REF_COLOR; nsigma = ref_nsigma)
        ref_line!(ax12, ref_umean, z_km; label = "u  $ref_label")
    end
    if !isnothing(ref_vmean)
        profile_band!(ax12, ref_vmean, ref_vmean_s, z_km, V_REF_COLOR; nsigma = ref_nsigma)
        ref_line!(ax12, ref_vmean, z_km; label = "v  $ref_label", color = V_REF_COLOR)
    end

    # Reference timeseries — clipped to the shared run-end anchor
    ref_ts_mask = ref_t .<= ref_t_avg_end
    ref_t_h_plot = ref_t_h[ref_ts_mask] .* TS_H_SCALE
    _mask_ts(v) = isnothing(v) ? nothing : v[ref_ts_mask]
    if !isempty(ref_t_h_plot)
        if combine_liq_ice
            plot_ref_ts!(
                ax14,
                ref_t_h_plot,
                _mask_ts(ref_tot_cwp),
                _mask_ts(ref_tot_cwp_s),
                _mask_ts(ref_tot_cwp_lo),
                _mask_ts(ref_tot_cwp_hi),
            )
            plot_ref_ts!(
                ax16,
                ref_t_h_plot,
                _mask_ts(ref_prec),
                _mask_ts(ref_prec_s),
                _mask_ts(ref_prec_lo),
                _mask_ts(ref_prec_hi),
            )
        elseif combine_ice_snow
            plot_ref_ts!(
                ax13,
                ref_t_h_plot,
                _mask_ts(ref_lwp),
                _mask_ts(ref_lwp_s),
                _mask_ts(ref_lwp_lo),
                _mask_ts(ref_lwp_hi),
            )
            plot_ref_ts!(ax14, ref_t_h_plot, _mask_ts(ref_rwp))
            plot_ref_ts!(
                ax16,
                ref_t_h_plot,
                _mask_ts(ref_tot_iwp),
                _mask_ts(ref_tot_iwp_s),
                _mask_ts(ref_tot_iwp_lo),
                _mask_ts(ref_tot_iwp_hi),
            )
        else
            plot_ref_ts!(
                ax13,
                ref_t_h_plot,
                _mask_ts(ref_lwp),
                _mask_ts(ref_lwp_s),
                _mask_ts(ref_lwp_lo),
                _mask_ts(ref_lwp_hi),
            )
            plot_ref_ts!(ax14, ref_t_h_plot, _mask_ts(ref_rwp))
            plot_ref_ts!(
                ax15,
                ref_t_h_plot,
                _mask_ts(ref_iwp_ts),
                _mask_ts(ref_iwp_s),
                _mask_ts(ref_iwp_lo),
                _mask_ts(ref_iwp_hi),
            )
            plot_ref_ts!(ax16, ref_t_h_plot, _mask_ts(ref_swp_ts))
        end
    end
end

# ── ClimaAtmos profiles ───────────────────────────────────────────────────────
if has_sim
    for (ax, sn, scale) in [
        (ax1, "thetaa", 1.0),
        (ax7, "arup", 1.0),
        (ax8, "waup", 1.0),
        (ax9, "tke", 1.0),
    ]
        z_s, mu_s, sig_s = load_and_avg(sn; scale)
        isnothing(z_s) && continue
        profile_band!(ax, mu_s, sig_s, z_s ./ 1e3, SIM_COLOR)
        sim_line!(ax, mu_s, z_s ./ 1e3)
    end
    let (z_ax2, mu_ax2, sig_ax2) =
            plot_rh_liq ? load_rh_liq_profile() : load_and_avg("hus"; scale = 1e3)
        if !isnothing(z_ax2)
            profile_band!(ax2, mu_ax2, sig_ax2, z_ax2 ./ 1e3, SIM_COLOR)
            sim_line!(ax2, mu_ax2, z_ax2 ./ 1e3)
        end
    end

    if combine_liq_ice
        # ax3: two lines from ClimaAtmos (q_l and q_i)
        _z_ql, _mu_ql, _sig_ql = load_and_avg("clw"; scale = 1e3)
        if !isnothing(_z_ql)
            profile_band!(ax3, _mu_ql, _sig_ql, _z_ql ./ 1e3, SIM_COLOR)
            sim_line!(
                ax3,
                _mu_ql,
                _z_ql ./ 1e3;
                label = "q_l  ClimaAtmos",
                color = SIM_COLOR,
            )
        end
        _z_qi, _mu_qi, _sig_qi = load_and_avg("cli"; scale = 1e3)
        if !isnothing(_z_qi)
            profile_band!(ax3, _mu_qi, _sig_qi, _z_qi ./ 1e3, V_SIM_COLOR)
            sim_line!(
                ax3,
                _mu_qi,
                _z_qi ./ 1e3;
                label = "q_i  ClimaAtmos",
                color = V_SIM_COLOR,
            )
        end
        # ax4: sum q_l + q_i from ClimaAtmos compared against paper reference
        _z_qli, _mu_qli, _sig_qli = load_and_avg_sum("clw", "cli"; scale = 1e3)
        if !isnothing(_z_qli)
            profile_band!(ax4, _mu_qli, _sig_qli, _z_qli ./ 1e3, SIM_COLOR)
            sim_line!(ax4, _mu_qli, _z_qli ./ 1e3)
        end
        if plot_precip_flux
            _z_qr, _mu_qr, _sig_qr = load_and_avg("husra"; scale = 1e3)
            if !isnothing(_z_qr)
                profile_band!(ax5, _mu_qr, _sig_qr, _z_qr ./ 1e3, SIM_COLOR)
                sim_line!(
                    ax5,
                    _mu_qr,
                    _z_qr ./ 1e3;
                    label = "q_r  ClimaAtmos",
                    color = SIM_COLOR,
                )
            end
            _z_qs, _mu_qs, _sig_qs = load_and_avg("hussn"; scale = 1e3)
            if !isnothing(_z_qs)
                profile_band!(ax5, _mu_qs, _sig_qs, _z_qs ./ 1e3, V_SIM_COLOR)
                sim_line!(
                    ax5,
                    _mu_qs,
                    _z_qs ./ 1e3;
                    label = "q_s  ClimaAtmos",
                    color = V_SIM_COLOR,
                )
            end
            _z_pf, _mu_pf, _sig_pf = load_precip_flux_profile()
            if !isnothing(_z_pf)
                profile_band!(ax6, _mu_pf, _sig_pf, _z_pf ./ 1e3, SIM_COLOR)
                sim_line!(ax6, _mu_pf, _z_pf ./ 1e3)
            end
        else
            for (ax, sn, scale) in [
                (ax5, "husra", 1e3),
                (ax6, "hussn", 1e3),
            ]
                z_s, mu_s, sig_s = load_and_avg(sn; scale)
                isnothing(z_s) && continue
                profile_band!(ax, mu_s, sig_s, z_s ./ 1e3, SIM_COLOR)
                sim_line!(ax, mu_s, z_s ./ 1e3)
            end
        end
    elseif combine_ice_snow
        for (ax, sn, scale) in [
            (ax3, "clw", 1e3),
            (ax4, "husra", 1e3),
        ]
            z_s, mu_s, sig_s = load_and_avg(sn; scale)
            isnothing(z_s) && continue
            profile_band!(ax, mu_s, sig_s, z_s ./ 1e3, SIM_COLOR)
            sim_line!(ax, mu_s, z_s ./ 1e3)
        end
        # ax5: two lines from ClimaAtmos (q_i and q_s)
        _z_qi, _mu_qi, _sig_qi = load_and_avg("cli"; scale = 1e3)
        if !isnothing(_z_qi)
            profile_band!(ax5, _mu_qi, _sig_qi, _z_qi ./ 1e3, SIM_COLOR)
            sim_line!(
                ax5,
                _mu_qi,
                _z_qi ./ 1e3;
                label = "q_i  ClimaAtmos",
                color = SIM_COLOR,
            )
        end
        _z_qs, _mu_qs, _sig_qs = load_and_avg("hussn"; scale = 1e3)
        if !isnothing(_z_qs)
            profile_band!(ax5, _mu_qs, _sig_qs, _z_qs ./ 1e3, V_SIM_COLOR)
            sim_line!(
                ax5,
                _mu_qs,
                _z_qs ./ 1e3;
                label = "q_s  ClimaAtmos",
                color = V_SIM_COLOR,
            )
        end
        # ax6: sum q_i + q_s from ClimaAtmos compared against paper reference
        _z_qis, _mu_qis, _sig_qis = load_and_avg_sum("cli", "hussn"; scale = 1e3)
        if !isnothing(_z_qis)
            profile_band!(ax6, _mu_qis, _sig_qis, _z_qis ./ 1e3, SIM_COLOR)
            sim_line!(ax6, _mu_qis, _z_qis ./ 1e3)
        end
    else
        for (ax, sn, scale) in [
            (ax3, "clw", 1e3),
            (ax4, "husra", 1e3),
            (ax5, "cli", 1e3),
            (ax6, "hussn", 1e3),
        ]
            z_s, mu_s, sig_s = load_and_avg(sn; scale)
            isnothing(z_s) && continue
            profile_band!(ax, mu_s, sig_s, z_s ./ 1e3, SIM_COLOR)
            sim_line!(ax, mu_s, z_s ./ 1e3)
        end
    end

    # Cloud fraction: ClimaAtmos outputs % → convert to 0–1 fraction
    _z_cl, _mu_cl, _sig_cl = load_and_avg("cl")
    if !isnothing(_z_cl)
        profile_band!(ax10, _mu_cl ./ 100, _sig_cl ./ 100, _z_cl ./ 1e3, SIM_COLOR)
        sim_line!(ax10, _mu_cl ./ 100, _z_cl ./ 1e3)
    end

    # u/v: both models now in the absolute (Earth) frame — no offset needed.
    # PyCLES uses u_translational_mean / v_translational_mean; ClimaAtmos ua / va.
    _z_u, _mu_u, _sig_u = load_and_avg("ua")
    if !isnothing(_z_u)
        profile_band!(ax12, _mu_u, _sig_u, _z_u ./ 1e3, SIM_COLOR)
        sim_line!(ax12, _mu_u, _z_u ./ 1e3; label = "u  ClimaAtmos")
    end
    _z_v, _mu_v, _sig_v = load_and_avg("va")
    if !isnothing(_z_v)
        profile_band!(ax12, _mu_v, _sig_v, _z_v ./ 1e3, V_SIM_COLOR)
        sim_line!(ax12, _mu_v, _z_v ./ 1e3; label = "v  ClimaAtmos", color = V_SIM_COLOR)
    end

    # Timeseries (raw, no smoothing — noise is intentionally visible)
    if combine_liq_ice
        t_l, y_l = load_ts("lwp"; scale = 1e3)
        !isnothing(t_l) &&
            sim_ts_line!(ax13, t_l, y_l; label = "LWP  ClimaAtmos", color = SIM_COLOR)
        t_i, y_i = load_ts("iwp"; scale = 1e3)
        !isnothing(t_i) &&
            sim_ts_line!(ax13, t_i, y_i; label = "IWP  ClimaAtmos", color = V_SIM_COLOR)
        t_cwp, y_cwp = load_ts_sum("lwp", "iwp"; scale = 1e3)
        !isnothing(t_cwp) && sim_ts_line!(ax14, t_cwp, y_cwp)
        t_r, y_r = load_ts("rwp"; scale = 1e3)
        !isnothing(t_r) &&
            sim_ts_line!(ax15, t_r, y_r; label = "RWP  ClimaAtmos", color = SIM_COLOR)
        t_sn, y_sn = load_ts("swp"; scale = 1e3)
        !isnothing(t_sn) &&
            sim_ts_line!(ax15, t_sn, y_sn; label = "SWP  ClimaAtmos", color = V_SIM_COLOR)
        # ClimaAtmos `pr` is upward-positive [kg/m²/s]; negate and scale to mm/day.
        t_pr, y_pr = load_ts("pr"; scale = -86400.0)
        !isnothing(t_pr) && sim_ts_line!(ax16, t_pr, y_pr)
    elseif combine_ice_snow
        for (ax, sn) in [
            (ax13, "lwp"),
            (ax14, "rwp"),
        ]
            t_s, y_s = load_ts(sn; scale = 1e3)
            isnothing(t_s) && continue
            sim_ts_line!(ax, t_s, y_s)
        end
        t_i, y_i = load_ts("iwp"; scale = 1e3)
        !isnothing(t_i) &&
            sim_ts_line!(ax15, t_i, y_i; label = "IWP  ClimaAtmos", color = SIM_COLOR)
        t_sn, y_sn = load_ts("swp"; scale = 1e3)
        !isnothing(t_sn) &&
            sim_ts_line!(ax15, t_sn, y_sn; label = "SWP  ClimaAtmos", color = V_SIM_COLOR)
        t_tot, y_tot = load_ts_sum("iwp", "swp"; scale = 1e3)
        !isnothing(t_tot) && sim_ts_line!(ax16, t_tot, y_tot)
    else
        for (ax, sn) in [
            (ax13, "lwp"),
            (ax14, "rwp"),
            (ax15, "iwp"),
            (ax16, "swp"),
        ]
            t_s, y_s = load_ts(sn; scale = 1e3)
            isnothing(t_s) && continue
            sim_ts_line!(ax, t_s, y_s)
        end
    end
end

# ── X-axis limits ─────────────────────────────────────────────────────────────
# Restrict simulation profiles to the plotted altitude window [0, maximum(z_km)]
# when computing xlims so deep-column runs (e.g. 60 km AMIP-grid SCMs) do not
# stretch boundary-layer profile axes to stratospheric values.
function clip_to_zmax(z_m, mu, sig, z_max_km = maximum(z_km))
    (isnothing(z_m) || isnothing(mu)) && return nothing, nothing
    mask = (z_m ./ 1e3) .<= z_max_km
    any(mask) || return mu, sig
    return mu[mask], isnothing(sig) ? nothing : sig[mask]
end

# Helper: set xlims from a dataset's mean ± nsigma*σ with a margin
function set_xlims_from!(ax, mu, sig; nsigma = 2, margin_frac = 0.05)
    (isnothing(mu) || isempty(mu)) && return
    lo = isnothing(sig) ? minimum(mu) : minimum(mu .- nsigma .* sig)
    hi = isnothing(sig) ? maximum(mu) : maximum(mu .+ nsigma .* sig)
    m = max(margin_frac * (hi - lo), 1e-6)
    CairoMakie.xlims!(ax, lo - m, hi + m)
end

function set_xlims_union!(ax, series_list; margin_frac = 0.05, min_margin = 1e-6)
    valid = [
        (mu, sig, nsig) for
        (mu, sig, nsig) in series_list if !isnothing(mu) && !isempty(mu)
    ]
    isempty(valid) && return
    lo = minimum(
        isnothing(sig) ? minimum(mu) : minimum(mu .- nsig .* sig) for
        (mu, sig, nsig) in valid
    )
    hi = maximum(
        isnothing(sig) ? maximum(mu) : maximum(mu .+ nsig .* sig) for
        (mu, sig, nsig) in valid
    )
    m = max(margin_frac * (hi - lo), min_margin)
    CairoMakie.xlims!(ax, lo - m, hi + m)
end

# Core axes: PyCLES-limited when PyCLES NC is used; union of ref and ClimaAtmos
# when digitized literature reference is used.
if has_nc_ref
    for (ax, mu, sig) in [
        (ax1, ref_thetali, ref_thetali_s),
        (ax2, ref_qt, ref_qt_s),
        (ax3, ref_ql, ref_ql_s),
        (ax7, ref_aup, ref_aup_s),
        (ax8, ref_wup, ref_wup_s),
        (ax9, ref_tke, ref_tke_s),
    ]
        set_xlims_from!(ax, mu, sig)
    end

    if !isnothing(ref_cf)
        set_xlims_from!(ax10, ref_cf, ref_cf_s)
    end
elseif has_lit_ref
    for (ax, mu_r, sig_r, sn, scale) in [
        (ax1, ref_thetali, ref_thetali_s, "thetaa", 1.0),
        (ax7, ref_aup, ref_aup_s, "arup", 1.0),
        (ax8, ref_wup, ref_wup_s, "waup", 1.0),
        (ax9, ref_tke, ref_tke_s, "tke", 1.0),
        (ax10, ref_cf, ref_cf_s, "cl", 1e-2),
    ]
        z_s, mu_s, sig_s = has_sim ? load_and_avg(sn; scale) : (nothing, nothing, nothing)
        mu_s, sig_s = clip_to_zmax(z_s, mu_s, sig_s)
        set_xlims_union!(ax, [(mu_r, sig_r, ref_nsigma), (mu_s, sig_s, 2.0)])
    end
    let (z_s, mu_s, sig_s) = if !has_sim
            (nothing, nothing, nothing)
        elseif plot_rh_liq
            load_rh_liq_profile()
        else
            load_and_avg("hus"; scale = 1e3)
        end
        mu_s, sig_s = clip_to_zmax(z_s, mu_s, sig_s)
        mu_r = plot_rh_liq ? ref_rh : ref_qt
        sig_r = plot_rh_liq ? ref_rh_s : ref_qt_s
        set_xlims_union!(ax2, [(mu_r, sig_r, ref_nsigma), (mu_s, sig_s, 2.0)])
    end
    if !combine_liq_ice
        let (z_s, mu_s, sig_s) =
                has_sim ? load_and_avg("clw"; scale = 1e3) : (nothing, nothing, nothing)
            mu_s, sig_s = clip_to_zmax(z_s, mu_s, sig_s)
            set_xlims_union!(ax3, [(ref_ql, ref_ql_s, ref_nsigma), (mu_s, sig_s, 2.0)])
        end
    end
elseif has_sim
    for (ax, sn, scale) in [
        (ax1, "thetaa", 1.0),
        (ax2, "hus", 1e3),
        (ax3, "clw", 1e3),
        (ax7, "arup", 1.0),
        (ax8, "waup", 1.0),
        (ax9, "tke", 1.0),
        (ax10, "cl", 1e-2),
    ]
        z_s, mu_s, sig_s = load_and_avg(sn; scale)
        mu_s, sig_s = clip_to_zmax(z_s, mu_s, sig_s)
        isnothing(mu_s) || set_xlims_from!(ax, mu_s, sig_s)
    end
end

# Optional axes (condensate/rain/ice/snow)
if combine_liq_ice
    if has_sim
        z_ql, mu_ql, sig_ql = load_and_avg("clw"; scale = 1e3)
        mu_ql, sig_ql = clip_to_zmax(z_ql, mu_ql, sig_ql)
        z_qi, mu_qi, sig_qi = load_and_avg("cli"; scale = 1e3)
        mu_qi, sig_qi = clip_to_zmax(z_qi, mu_qi, sig_qi)
        set_xlims_union!(ax3, [(mu_ql, sig_ql, 2.0), (mu_qi, sig_qi, 2.0)])
        z_qli, mu_qli, sig_qli = load_and_avg_sum("clw", "cli"; scale = 1e3)
        mu_qli, sig_qli = clip_to_zmax(z_qli, mu_qli, sig_qli)
        set_xlims_union!(
            ax4,
            [(ref_q_tot_cond, ref_q_tot_cond_s, ref_nsigma), (mu_qli, sig_qli, 2.0)],
        )
        if plot_precip_flux
            z_qr, mu_qr, sig_qr = load_and_avg("husra"; scale = 1e3)
            mu_qr, sig_qr = clip_to_zmax(z_qr, mu_qr, sig_qr)
            z_qs, mu_qs, sig_qs = load_and_avg("hussn"; scale = 1e3)
            mu_qs, sig_qs = clip_to_zmax(z_qs, mu_qs, sig_qs)
            set_xlims_union!(ax5, [(mu_qr, sig_qr, 2.0), (mu_qs, sig_qs, 2.0)])
            z_pf, mu_pf, sig_pf = load_precip_flux_profile()
            mu_pf, sig_pf = clip_to_zmax(z_pf, mu_pf, sig_pf)
            set_xlims_union!(
                ax6,
                [(ref_prflux, ref_prflux_s, ref_nsigma), (mu_pf, sig_pf, 2.0)],
            )
        else
            for (ax, sn, scale) in [
                (ax5, "husra", 1e3),
                (ax6, "hussn", 1e3),
            ]
                z_s, mu_s, sig_s = load_and_avg(sn; scale)
                mu_s, sig_s = clip_to_zmax(z_s, mu_s, sig_s)
                isnothing(mu_s) || set_xlims_from!(ax, mu_s, sig_s)
            end
        end
    elseif has_ref
        set_xlims_from!(ax4, ref_q_tot_cond, ref_q_tot_cond_s; nsigma = ref_nsigma)
        plot_precip_flux &&
            set_xlims_from!(ax6, ref_prflux, ref_prflux_s; nsigma = ref_nsigma)
    end
elseif combine_ice_snow
    if has_sim
        z_r, mu_r, sig_r = load_and_avg("husra"; scale = 1e3)
        mu_r, sig_r = clip_to_zmax(z_r, mu_r, sig_r)
        isnothing(mu_r) || set_xlims_from!(ax4, mu_r, sig_r)
        z_qi, mu_qi, sig_qi = load_and_avg("cli"; scale = 1e3)
        mu_qi, sig_qi = clip_to_zmax(z_qi, mu_qi, sig_qi)
        z_qs, mu_qs, sig_qs = load_and_avg("hussn"; scale = 1e3)
        mu_qs, sig_qs = clip_to_zmax(z_qs, mu_qs, sig_qs)
        set_xlims_union!(ax5, [(mu_qi, sig_qi, 2.0), (mu_qs, sig_qs, 2.0)])
        z_qis, mu_qis, sig_qis = load_and_avg_sum("cli", "hussn"; scale = 1e3)
        mu_qis, sig_qis = clip_to_zmax(z_qis, mu_qis, sig_qis)
        set_xlims_union!(
            ax6,
            [(ref_q_tot_ice, ref_q_tot_ice_s, ref_nsigma), (mu_qis, sig_qis, 2.0)],
        )
    elseif has_ref
        set_xlims_from!(ax6, ref_q_tot_ice, ref_q_tot_ice_s; nsigma = ref_nsigma)
    end
elseif has_sim
    for (ax, sn, scale) in [
        (ax4, "husra", 1e3),
        (ax5, "cli", 1e3),
        (ax6, "hussn", 1e3),
    ]
        z_s, mu_s, sig_s = load_and_avg(sn; scale)
        mu_s, sig_s = clip_to_zmax(z_s, mu_s, sig_s)
        isnothing(mu_s) || set_xlims_from!(ax, mu_s, sig_s)
    end
end

# u/v axis: union of reference and ClimaAtmos ranges (both in absolute frame).
let uv_data = Tuple{Vector{Float64}, Union{Vector{Float64}, Nothing}, Float64}[]
    !isnothing(ref_umean) && push!(uv_data, (ref_umean, ref_umean_s, ref_nsigma))
    !isnothing(ref_vmean) && push!(uv_data, (ref_vmean, ref_vmean_s, ref_nsigma))
    if has_sim
        z_u, mu_u, sig_u = load_and_avg("ua")
        mu_u, sig_u = clip_to_zmax(z_u, mu_u, sig_u)
        z_v, mu_v, sig_v = load_and_avg("va")
        mu_v, sig_v = clip_to_zmax(z_v, mu_v, sig_v)
        !isnothing(mu_u) && push!(uv_data, (mu_u, sig_u, 2.0))
        !isnothing(mu_v) && push!(uv_data, (mu_v, sig_v, 2.0))
    end
    set_xlims_union!(ax12, uv_data; min_margin = 1.0)
end

# ── Legend ────────────────────────────────────────────────────────────────────
# Only add legends to axes that have labelled content
for (ax, pos, lsize) in [
    (ax1, combine_liq_ice ? :rb : :rt, 8),
    (ax3, :rt, 8),
    (ax5, :rt, 8),
    (ax12, :lt, 8),
    (ax13, :rt, 8),
    (ax15, :rt, 8),
]
    if (ax === ax3 || ax === ax13) && !combine_liq_ice
        continue
    end
    if ax === ax5 && !(combine_ice_snow || plot_precip_flux)
        continue
    end
    if ax === ax15 && !(combine_ice_snow || combine_liq_ice)
        continue
    end
    try
        CairoMakie.axislegend(ax; position = pos, labelsize = lsize)
    catch
    end
end

CairoMakie.save(out_path, fig)
println("Saved → $out_path")

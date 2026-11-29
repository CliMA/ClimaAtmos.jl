# Plot the cloud models against LES, one figure per cfSite: time-mean profiles on
# top and time-mean scalars below.
#   julia +1.13 --project=.buildkite plot_evaluation.jl

import ClimaAnalysis: SimDir, get, window, average_time
import CairoMakie as MK
import NCDatasets as NC
import Statistics: mean
import YAML

experiment_config = YAML.load_file(joinpath(@__DIR__, "experiment_config.yml"))
output_dir = joinpath(@__DIR__, experiment_config["output_dir"])
cloud_models = experiment_config["cloud_models"]
les_name = experiment_config["les_name"]

# (SCM short name, SCM scale, LES name, LES scale, label); the scales convert to
# the units of the label
profiles = [
    ("ta", 1, "temperature_mean", 1, "T (K)"),
    ("hus", 1e3, "qt_mean", 1e3, "q_t (g/kg)"),
    ("clw", 1e3, "ql_mean", 1e3, "q_l (g/kg)"),
    ("cli", 1e3, "qi_mean", 1e3, "q_i (g/kg)"),
    ("cl", 1, "cloud_fraction", 100, "cloud fraction (%)"),
]
# `pr` is an upward flux, and the LES statistics hold no surface precipitation
scalars = [
    ("pr", -86400, nothing, 1, "precipitation (mm/day)"),
    ("lwp", 1e3, "lwp", 1e3, "LWP (g/m²)"),
    ("rsut", 1, "toa_sw_flux_up", 1, "TOA SW up (W/m²)"),
    ("rlut", 1, "toa_lw_flux_up", 1, "TOA LW up (W/m²)"),
]

les_color = :black
cloud_model_colors = ["#2a78d6", "#eb6834", "#1baf7a"]

"""
    scm_mean(simdir, short_name)

Mean of `short_name` over the SCM averaging window. The hourly means are stamped
with the start of their hour.
"""
function scm_mean(simdir, short_name)
    var = get(simdir; short_name, reduction = "average", period = "1h")
    left = experiment_config["g_t_start_sec"]
    right = experiment_config["g_t_end_sec"]
    return average_time(window(var, "time"; left, right))
end

"""
    les_mean(les_path, group, name, forcing_type)

Mean of the variable `name` in the `group` (`"profiles"` or `"timeseries"`) of
the LES statistics file over the LES averaging window of the `forcing_type`, as
a vector over height (of length 1 for a time series).
"""
function les_mean(les_path, group, name, forcing_type)
    NC.NCDataset(les_path) do ds
        t = ds.group[group]["t"][:]
        in_window =
            experiment_config["y_t_start_sec"][forcing_type] .<=
            t .<=
            experiment_config["y_t_end_sec"][forcing_type]
        data = Array(ds.group[group][name])
        time_dim = ndims(data)
        return vec(mean(selectdim(data, time_dim, in_window); dims = time_dim))
    end
end

for (forcing_type, cfsite_numbers) in experiment_config["cfsite_numbers"],
    cfsite_number in cfsite_numbers

    les_path = joinpath(
        experiment_config["les_dir"],
        "Output.cfsite$(cfsite_number)_$les_name.4x",
        "stats",
        "Stats.cfsite$(cfsite_number)_$les_name.nc",
    )
    z_les = NC.NCDataset(ds -> ds.group["profiles"]["z_half"][:], les_path)
    simdirs = map(cloud_models) do cloud_model
        SimDir(
            joinpath(
                output_dir,
                "site$cfsite_number",
                cloud_model,
                "output_active",
            ),
        )
    end

    scm_day = Int(experiment_config["g_t_end_sec"] / 86400)
    les_day = Int(experiment_config["y_t_end_sec"][forcing_type] / 86400)
    fig = MK.Figure(size = (1500, 850))
    MK.Label(
        fig[0, 1],
        "cfSite $cfsite_number ($forcing_type): SCM day $scm_day mean and LES day $les_day mean";
        fontsize = 18,
        tellwidth = false,
    )

    profile_grid = fig[1, 1] = MK.GridLayout()
    for (i, (short_name, scm_scale, name, les_scale, label)) in
        enumerate(profiles)
        ax = MK.Axis(
            profile_grid[1, i];
            xlabel = label,
            ylabel = "z (km)",
            ylabelvisible = i == 1,
            yticklabelsvisible = i == 1,
        )
        MK.lines!(
            ax,
            les_scale .* les_mean(les_path, "profiles", name, forcing_type),
            z_les ./ 1e3;
            color = les_color,
            linewidth = 2,
            label = "LES",
        )
        for (simdir, cloud_model, color) in
            zip(simdirs, cloud_models, cloud_model_colors)
            # only the LES domain, so that the axis limits follow it
            var = window(scm_mean(simdir, short_name), "z"; right = z_les[end])
            MK.lines!(
                ax,
                scm_scale .* var.data,
                var.dims["z"] ./ 1e3;
                color,
                linewidth = 2,
                label = cloud_model,
            )
        end
        i == 1 && MK.Legend(profile_grid[1, length(profiles) + 1], ax)
    end

    scalar_grid = fig[2, 1] = MK.GridLayout()
    for (i, (short_name, scm_scale, name, les_scale, label)) in
        enumerate(scalars)
        les_value =
            isnothing(name) ? NaN :
            les_scale * only(les_mean(les_path, "timeseries", name, forcing_type))
        scm_values = map(simdirs) do simdir
            scm_scale * only(scm_mean(simdir, short_name).data)
        end
        ax = MK.Axis(
            scalar_grid[1, i];
            ylabel = label,
            xticks = (0:length(cloud_models), ["LES"; cloud_models]),
            yautolimitmargin = (0, 0.15), # room for the bar labels
        )
        MK.barplot!(
            ax,
            0:length(cloud_models),
            [les_value; scm_values];
            color = [les_color; cloud_model_colors],
            bar_labels = :y,
            label_formatter = value -> string(round(value; sigdigits = 3)),
        )
    end
    MK.rowsize!(fig.layout, 2, MK.Relative(0.35))

    MK.save(joinpath(output_dir, "evaluation_site$cfsite_number.png"), fig)
end

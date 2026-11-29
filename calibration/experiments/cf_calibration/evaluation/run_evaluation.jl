# Run the GCM-driven single column for one cloud model at one cfSite:
#   julia +1.13 --project=.buildkite run_evaluation.jl <cloud_model> <cfsite_number>

import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos as CA
import Flux # needed for MLCloud
import YAML

cloud_model, cfsite_number = ARGS

experiment_config = YAML.load_file(joinpath(@__DIR__, "experiment_config.yml"))
output_dir = joinpath(@__DIR__, experiment_config["output_dir"])

config_dict =
    YAML.load_file(joinpath(@__DIR__, "configs", "gcmdriven_$cloud_model.yml"))
config_dict["cfsite_number"] = "site$cfsite_number"
config_dict["output_dir"] =
    joinpath(output_dir, "site$cfsite_number", cloud_model)

forcing_type = only(
    forcing_type for
    (forcing_type, cfsite_numbers) in experiment_config["cfsite_numbers"] if
    parse(Int, cfsite_number) in cfsite_numbers
)
push!(
    config_dict["toml"],
    experiment_config["forcing_toml_files"][forcing_type],
)

atmos_config = CA.AtmosConfig(
    config_dict;
    job_id = "gcmdriven_$(cloud_model)_site$cfsite_number",
)
simulation = CA.get_simulation(atmos_config)
sol_res = CA.solve_atmos!(simulation)
sol_res.ret_code == :simulation_crashed &&
    error("The ClimaAtmos simulation has crashed.")

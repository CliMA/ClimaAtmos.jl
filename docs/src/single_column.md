# Running Single-Column Cases

## Idealized cases

`ClimaAtmos.jl` supports several canonical test cases, run in a single-column
model, that check how well [PROPHET](prophet.md) reproduces each convective
regime. They include variants of `bomex`, `dycoms`, `rico`, `soares`, `gabls`,
and `trmm`, and live in the `config/model_configs` directory. The table below
summarizes what each one probes:

| Abbreviation | Long Name                                            | Cloud Regime                     | Reference                                                                                                                   |
|:------------ |:---------------------------------------------------- |:-------------------------------- |:--------------------------------------------------------------------------------------------------------------------------- |
| BOMEX        | Barbados Oceanographic and Meteorological Experiment | Marine Cumulus                   | [Siebesma et al. (2003)](https://doi.org/10.1175/1520-0469(2003)60%3C1201:ALESIS%3E2.0.CO%3B2)                              |
| DYCOMS       | Dynamics and Chemistry of Marine Stratocumulus       | Marine Stratocumulus             | [Stevens et al. (2005)](https://doi.org/10.1175/MWR2930.1), [Ackerman et al. (2009)](https://doi.org/10.1175/2008MWR2582.1) |
| RICO         | Rain in Cumulus over the Ocean                       | Rainy Cumulus                    | [Rauber et al. (2007)](https://doi.org/10.1175/BAMS-88-12-1912)                                                             |
| SOARES       | Shallow Cumulus Convection                           | Shallow Cumulus                  | [Soares et al. (2004)](https://doi.org/10.1256/qj.03.223)                                                                   |
| GABLS        | GEWEX Atmospheric Boundary Layer Study               | Stable Boundary Layer            | [Beare et al. (2006)](https://doi.org/10.1007/s10546-004-2820-6)                                                            |
| TRMM         | Tropical Rainfall Measuring Mission                  | Deep Convection                  | [Grabowski et al. (2006)](https://doi.org/10.1256/qj.04.147)                                                                |
| GATE-III     | GARP Atlantic Tropical Experiment (Phase III)        | Maritime Deep Convection         | [Khairoutdinov et al. (2009)](https://doi.org/10.3894/JAMES.2009.1.15)                                                      |
| RCEMIP       | Radiative-Convective Equilibrium MIP                 | Radiative-Convective Equilibrium | [Wing et al. (2018)](https://doi.org/10.5194/gmd-11-793-2018)                                                               |

These are the canonical intercomparison cases; the [Setups](setups.md)
reference page lists all available setups, including further idealized
columns.

To run the BOMEX test case from the configuration file, start Julia in the
project root (`julia --project`) and execute the following:

```julia
import ClimaAtmos as CA

# get the configuration arguments
config = CA.AtmosConfig(
    "config/model_configs/prognostic_edmfx_bomex_column.yml";
    job_id = "bomex",
)
simulation = CA.AtmosSimulation(config)
sol_res = CA.solve_atmos!(simulation) # run the simulation
```

These lines run each case on this page; only the configuration
file changes. CI runs these cases with a common diagnostics file prepended
(e.g. `config/common_configs/diagnostics_column_progedmf_1M.yml`); see
[Creating custom configurations](configuration.md) for combining
configuration files.

## Externally driven single-column models

`ClimaAtmos.jl` currently supports several externally driven single-column
setups: `GCM` driven, `ReanalysisTimeVarying`,
`ReanalysisMonthlyAveragedDiurnal`, and ARM VARANAL. Externally driven means
that the model is initialized and forced with data from a different simulation
or analysis product, rather than from steady or prescribed functional forcing
as in BOMEX or SOARES. These setups were developed for model calibration and
testing, by recreating statistics close to either LES (for the `GCM` driven
case only) or observations.

### GCM-driven case

For the `GCM` driven case, run the configuration file
[`config/model_configs/prognostic_edmfx_gcmdriven_column.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/prognostic_edmfx_gcmdriven_column.yml). In the config,
the following settings are important:

```yaml
initial_condition: "GCM"
external_forcing_file: artifact"cfsite_gcm_forcing"/HadGEM2-A_amip.2004-2008.07.nc
cfsite_number : "site23"
```

Setting `initial_condition` to `GCM` selects the GCM-driven setup, which takes
the external forcing, surface treatment, and insolation from the external file.
The `external_forcing_file` and `cfsite_number` together determine the
temperature, specific humidity, and wind, as well as the horizontal and
vertical advection profiles that drive the simulation; `external_forcing_file`
can point to a local file instead of the artifact. Radiation and surface
temperature are specified there too. The forcing file, an example of which is
stored in the artifact, holds one group per `cfsite`. See [Shen et al.
2022](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2021MS002631)
for more information.

### ARM VARANAL case (SGP)

The ARM VARANAL setup drives a single column at the SGP Central Facility with
time-varying profiles and tendencies from the
[ARM Variational Analysis product](https://www.arm.gov/data/science-data-products/vaps/varanal)
(`sgp60varanarucC1.c1`). Forcing includes horizontal advection, large-scale
subsidence (from `omega`), nudging toward observed temperatures, humidities, and
winds, prescribed surface latent and sensible heat fluxes, and time-varying skin
temperature. Monthly files are available
from the [ARM Data Center](https://adc.arm.gov/discovery/). Run the
configuration file [`config/model_configs/prognostic_edmfx_armvaranal_column.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/prognostic_edmfx_armvaranal_column.yml).

Key config entries (edit `external_forcing_file`, `start_date`, and `t_end` to
pick a sub-period within the monthly file):

```yaml
initial_condition: "ARMVARANAL"
external_forcing_file: artifact"arm_sgp_varanal_forcing"/sgp60varanarucC1.c1.20100901.000000.cdf
start_date: "20100918"
t_end: "4days"
```

The VARANAL file is converted to the ClimaColumn schema and run through the
generic `ForcingFromFile` path (see [Column Datasets](column_datasets_reference.md));
the forcing, prescribed surface fluxes, and insolation come from the setup,
so `external_forcing` is left unset.

The default period (Sep 18–22, 2010) spans a clear-to-convective transition
with a cold-front passage, a good diurnal-cycle test. To run another period,
set `external_forcing_file` to that month's VARANAL `.cdf` file.

### Reanalysis-driven case

#### Matched ERA5 trajectory

The `ReanalysisTimeVarying` case extends the `GCM` driven case to single-column
simulations that resolve the diurnal cycle, can be run at any site on the
globe, and are driven by reanalysis. That makes it possible to calibrate
PROPHET against Earth system observations in the single-column setting. A set
of configuration arguments can be:

```yaml
initial_condition: "ReanalysisTimeVarying"
start_date: "20070701"
site_latitude: 17.0
site_longitude: -149.0
```

The case runs the configuration file
[`config/model_configs/prognostic_edmfx_tv_era5driven_column.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/prognostic_edmfx_tv_era5driven_column.yml). The
`ReanalysisTimeVarying` initial condition generates a column forcing file for
the requested site and dates (regridded from the global ERA5 archive, stored
through `ClimaArtifacts` for reproducibility) and hands it to the generic
`ForcingFromFile` setup, which takes the
initial condition, external forcing, surface skin temperature, and insolation
from that one file (surface fluxes are computed interactively by Monin–Obukhov similarity theory). You give the site and dates directly
rather than a file path because the file is generated on demand:
`start_date` is YYYYMMDD, `site_latitude` in degrees (-90...90), and
`site_longitude` in (-180...180). Artifact-backed ERA5 data is currently
available only for the tropical Pacific in the first 5 days of July 2007,
and only on the `clima` and Caltech HPC servers.

!!! note

    Depending on the amount of smoothing and the data resolution, points near
    the boundaries can throw index errors. With default settings, stay at least
    5 points away from the poles (1° for ERA5 data): 4 points for smoothing and
    one more for gradients.

#### Monthly averaged forcing

Following a matched ERA5 trajectory is data intensive, since it needs a
download for each simulated day. A second dispatch avoids that by cycling a
single day of forcing indefinitely.

The day it cycles is not a calendar day. ERA5 is averaged over the month
separately at each hour of the day, which gives one composite day carrying that
month's mean diurnal cycle; the file stores that day, and a periodic calendar
repeats it for as long as the simulation runs. Forcing the column with it
therefore drives the month's mean conditions and mean diurnal cycle without
following any particular day's weather, which makes it suited to
calibrating against monthly statistics.

The configuration is as above, with `external_forcing` set to request the
composite day:

```yaml
initial_condition: "ReanalysisTimeVarying"
external_forcing: "ReanalysisMonthlyAveragedDiurnal"
start_date: "20070701"
site_latitude: 17.0
site_longitude: -149.0
```

The corresponding configuration file is
[`config/model_configs/prognostic_edmfx_diurnal_scm_imp.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/prognostic_edmfx_diurnal_scm_imp.yml).

Running the reanalysis-driven cases at other times and locations requires
downloading and naming the raw ERA5 files for the processing script; see
[Generating ERA5 forcing data](@ref) in the Developer Guide.

### Column forcing datasets

To drive a case from a custom forcing file, see the
[Column Datasets](column_datasets_reference.md) reference page. To define
nonstandard forcing in a runscript, generate ERA5 forcing files, or write
your own datasets, see
[Adding a Column Dataset](extending_column_datasets.md) in the Developer
Guide.

## Multiple independent columns

A column configuration can run several independent columns in one simulation,
for example an ensemble of columns. Set `n_columns` (default 1):

```yaml
config: "column"
n_columns: 3
```

In a script, use `AtmosModel(MultiColumnGrid(FT; n_columns = 3); ...)`.

With `initial_condition: "ForcingFromFile"`, `external_forcing_file` can list
one file per column; column `h` is then initialized and forced from file `h`:

```yaml
config: "column"
n_columns: 2
initial_condition: "ForcingFromFile"
external_forcing_file: [/path/to/site_a.nc, /path/to/site_b.nc]
```

Likewise, the ERA5 cases (`ReanalysisTimeVarying` and
`ReanalysisMonthlyAveragedDiurnal`) take lists of `site_latitude` and
`site_longitude`, one site per column, and the `GCM` case takes a list of
`cfsite_number`s or of `external_forcing_file`s. A key given as a single value
instead of a list applies to every column.

A multi-column run reproduces the single-column run of the same configuration,
except for:

  - all-sky radiation once clouds form, since RRTMGP samples cloud overlap with
    random numbers drawn per column,
  - inputs and initial states read from gridded files, which a single column reads
    at the file's middle grid point and a multi-column run interpolates at (0°,
    0°),
  - random initial perturbations, such as ISDAC's `perturb_initstate`.

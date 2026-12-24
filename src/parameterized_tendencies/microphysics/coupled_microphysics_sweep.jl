# ============================================================================
# Coupled Microphysics and Sedimentation Top-Down Column Sweep
# ============================================================================
#
# Advances cloud and precipitation condensates, water vapor, air density, and
# total energy over one step `dt` by a single top-down level-by-level sweep per
# column. Within each cell, the microphysical processes and the vertical
# sedimentation act together on the species of the cell and the flux that
# enters from the cell above.

import Atomix
import StaticArrays as SA
import Thermodynamics as TD
import ClimaCore: DataLayouts, Fields, Geometry
import ClimaCore.MatrixFields
import UnrolledUtilities: unrolled_foreach, unrolled_map
import CloudMicrophysics.Parameters as CMP
import CloudMicrophysics.Microphysics1M as CM1
import CloudMicrophysics.Microphysics2M as CM2
import CloudMicrophysics.MicrophysicsSolvers as MS
import CloudMicrophysics.ExponentialIntegrators as EI

include(joinpath("coupled_sweep", "sweep_column_helpers.jl"))
include(joinpath("coupled_sweep", "sweep_edmfx_helpers.jl"))
include(joinpath("coupled_sweep", "fall_speeds_1m.jl"))
include(joinpath("coupled_sweep", "node_projection_1m.jl"))
include(joinpath("coupled_sweep", "cell_step_1m.jl"))
include(joinpath("coupled_sweep", "sweep_1m.jl"))
include(joinpath("coupled_sweep", "precip_shaft_1m.jl"))
include(joinpath("coupled_sweep", "compaction_1m.jl"))
include(joinpath("coupled_sweep", "worklist_1m.jl"))
include(joinpath("coupled_sweep", "sweep_0m.jl"))
include(joinpath("coupled_sweep", "sweep_2m.jl"))
include(joinpath("coupled_sweep", "driver_1m.jl"))

"""
    step_coupled_microphysics_sedimentation!(
        Y,
        p,
        dt;
        dt_sub_2m = 30,
        skip_coupled_updraft_sources = false,
        diag_weight = 1,
        diag_reset = true,
    )

Advance cloud microphysics and hydrometeor sedimentation jointly over `dt` by a
single top-down sweep per column across `DryModel`, `EquilibriumMicrophysics0M`,
`NonEquilibriumMicrophysics1M`, and `NonEquilibriumMicrophysics2M` (with and
without `PrognosticEDMFX`; SGS quadrature with `0M` and `1M`).

Updates `Y.c` (and `Y.c.sgsʲs` under `PrognosticEDMFX`) in place, requiring
cached pressure `ᶜp` and velocities (`ᶜu` or `ᶜu⁰`/`ᶜuʲs`), preserving dry-air
mass cell-wise and column-integrated total water and total energy up to the
bottom-face surface fluxes written to `p.precomputed.surface_rain_flux`,
`p.precomputed.surface_snow_flux`, and
`p.precomputed.col_integrated_precip_energy_tendency`. Also updates cached fall
speeds (`ᶜwₗ..ᶜwₛ`, and `ᶜwₙₗ, ᶜwₙᵣ` for `2M`), `ᶜprecip_frac` (`1M`), and
subdomain thermodynamic caches (`ᶜT⁰`, `ᶜTʲs`, `ᶜρʲs` under `PrognosticEDMFX`).

Under `NonEquilibriumMicrophysics2M`, the sweep takes equal substeps of at most
`dt_sub_2m` [s]. Each substep advances cloud liquid and rain of a cell with
`coupled_step` of `CloudMicrophysics.MicrophysicsSolvers`, in which
the warm-rain microphysics and the sedimentation through the cell act
together. The step integrates the relaxation of cloud liquid toward saturation
in time and is stable for every substep. Its process rates are those of the
mean cell content over the substep with the inflow from above, so rain
collects cloud liquid and evaporates in the cell that it enters. The rates are
evaluated once per substep, so `dt_sub_2m` bounds the time after which rain
that forms in a cell collects cloud liquid there.

With `PrognosticEDMFX` and `NonEquilibriumMicrophysics1M`, set
`skip_coupled_updraft_sources` when `step_edmf_and_env_turbulence!` has run
with `couple_updraft_condensation = true`. The updraft step then omits the
sources of that solve: the formation of cloud liquid and ice, and, where
`couples_updraft_conversion` holds, also autoconversion, liquid–rain and
ice–snow accretion, cloud liquid freezing, and precipitation–vapor exchange.
The sweep retains melting and cross-phase collisions.

Under `EquilibriumMicrophysics0M`, the below-cloud evaporation diagnostics
(`p.precomputed.ᶜprecip_evap`, `col_integrated_precip_evap_rai` and `_sno`)
and the column-integrated updraft precipitation
(`p.precomputed.col_integrated_updraft_precip`) accumulate with weight
`diag_weight`, restarting when `diag_reset`, so substeps of one step give
their step mean.

Under `PrognosticEDMFX`, a single updraft subdomain (`n_updrafts == 1`) is
supported on `0M`, `1M`, and `2M`; multi-updraft configurations raise an error.
`NonEquilibriumMicrophysics2MP3` throws an `ArgumentError`: the sweep has no P3
ice step.
"""
function step_coupled_microphysics_sedimentation!(
    Y,
    p,
    dt;
    dt_sub_2m::Real = 30,
    skip_coupled_updraft_sources::Bool = false,
    diag_weight::Real = 1,
    diag_reset::Bool = true,
)
    FT = eltype(p.params)
    dt_ft = FT(dt)
    dt_ft <= zero(FT) && return nothing
    options = (;
        dt_sub_2m = FT(dt_sub_2m),
        skip_coupled_updraft_sources,
        diag_weight = FT(diag_weight),
        diag_reset,
    )
    _step_coupled_microphysics_sedimentation!(
        Y,
        p,
        dt_ft,
        p.atmos.microphysics_model,
        p.atmos.turbconv_model,
        options,
    )
    return nothing
end

# The sweep of each microphysics model is a method of
# `_step_coupled_microphysics_sedimentation!(Y, p, dt, microphysics_model,
# turbconv_model, options)`, where `options` holds the keyword arguments of
# `step_coupled_microphysics_sedimentation!` converted to the float type of
# the model.

function _step_coupled_microphysics_sedimentation!(
    Y,
    p,
    dt,
    ::DryModel,
    _,
    _,
)
    return nothing
end

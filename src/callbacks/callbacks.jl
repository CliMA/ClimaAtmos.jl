# A callback calls a function of the integrator after a time step.
# This file defines most of the functions that the default callbacks call,
# such as `rrtmgp_solver_callback!`.
# `callback_helpers.jl` builds a callback from such a function and an interval,
# and `get_callbacks.jl` selects the default callbacks of a simulation.
# The section "Callbacks" in `docs/src/scripting_simulations.md` explains how to add a user callback.

import ClimaCore.DataLayouts as DL
import .RRTMGPInterface as RRTMGPI
import Thermodynamics as TD
import LinearAlgebra
import ClimaCore.Fields
import ClimaComms
import ClimaCore as CC
import ClimaCore.Spaces
import .Parameters as CAP
import ClimaCore: InputOutput
import Logging
using Dates

import ClimaUtilities.TimeVaryingInputs: evaluate!
import UnrolledUtilities: unrolled_foreach, unrolled_any


include("callback_helpers.jl")

"""
    flux_accumulation!(integrator)

Accumulate the time-integrated net radiative energy flux through the model boundaries.

Adds `Δt` times the horizontally integrated `ᶠradiation_flux` at the top of the atmosphere
into `p.net_energy_flux_toa`, and likewise at the surface into `p.net_energy_flux_sfc`.
The surface term is skipped for a slab ocean, which carries its own energy budget. Does
nothing when radiation is disabled.

Mutates the `Ref`s in `integrator.p` and returns `nothing`. Installed by
`conservation_checking_callback` and read back by the conservation-check diagnostics.
"""
function flux_accumulation!(integrator)
    Y = integrator.u
    p = integrator.p
    Δt = integrator.dt
    FT = eltype(p.params)
    if !isnothing(p.atmos.radiation_mode)
        (; ᶠradiation_flux) = p.radiation
        (; net_energy_flux_toa, net_energy_flux_sfc) = p
        nlevels = Spaces.nlevels(axes(Y.c))
        net_energy_flux_toa[] +=
            horizontal_integral_at_boundary(ᶠradiation_flux, nlevels + half) *
            FT(Δt)
        if !(p.atmos.surface.temperature isa SurfaceConditions.SlabOceanTemperature)
            net_energy_flux_sfc[] +=
                horizontal_integral_at_boundary(ᶠradiation_flux, half) *
                FT(Δt)
        end
    end
    return nothing
end

"""
    external_driven_single_column!(integrator)

Refresh the external time-varying forcing of a single-column simulation.

Calls `update_forcing_term!` on each term in `p.external_forcing.forcing_terms`, which
evaluates that term's time-varying inputs at the current time and writes them into its
working cache fields. Depending on the configured terms, this covers temperature and
specific-humidity tendencies, nudging targets for temperature, humidity, and horizontal
wind, and large-scale subsidence.

Mutates the term caches in `integrator.p` and returns `nothing`. Nothing is added to the
state here: the refreshed terms are applied later, in `remaining_tendency!`.

# Arguments

  - `integrator`: The ODE integrator, holding the state (`u`), cache (`p`), and time (`t`).
"""
function external_driven_single_column!(integrator)
    p = integrator.p
    t = integrator.t
    (; forcing_terms, term_caches) = p.external_forcing
    unrolled_foreach(forcing_terms, term_caches) do term, cache
        update_forcing_term!(cache, term, t)
    end
    return nothing
end

import RRTMGP

"""
    rrtmgp_solver_callback!(integrator)

Run the RRTMGP radiative transfer solve and store the resulting net flux.

Diagnoses the shortwave subgrid inhomogeneity factor of the in-cloud water paths
(`set_sw_cloud_optical_depth_factor!`), pushes the current atmospheric state into the
solver, refreshes the insolation (`set_insolation_variables!`) and the surface albedo
(`set_surface_albedo!`), solves both bands (`RRTMGPI.solve_fluxes!`), and copies the
net flux into `p.radiation.ᶠradiation_flux`. That field is then held fixed and
reused by the tendencies until the next radiation call, which is why the `dt_rad` cadence
is much longer than the timestep.

Mutates the solver and `p.radiation` in `integrator.p`, and returns `nothing`. Installed
by `radiation_callback` for RRTMGP radiation modes only.
"""
NVTX.@annotate function rrtmgp_solver_callback!(integrator)
    Y = integrator.u
    p = integrator.p
    t = integrator.t
    (; ᶠradiation_flux, rrtmgp_solver) = p.radiation

    set_sw_cloud_optical_depth_factor!(Y, p)
    RRTMGPI.update_atmospheric_state!(integrator)

    set_insolation_variables!(Y, p, t, p.atmos.insolation)
    set_surface_albedo!(Y, p, t, p.atmos.surface_albedo)

    RRTMGPI.solve_fluxes!(integrator)
    Fields.field2array(ᶠradiation_flux) .= RRTMGP.net_flux(rrtmgp_solver)
    return nothing
end

NVTX.@annotate function nogw_model_callback!(integrator)
    Y = integrator.u
    p = integrator.p

    non_orographic_gravity_wave_compute_tendency!(
        Y,
        p,
        p.atmos.non_orographic_gravity_wave,
    )
    return nothing
end

"""
    ogw_model_callback!(integrator)

Recompute the orographic gravity-wave drag tendency.

Mutates the forcing fields in `integrator.p.orographic_gravity_wave` and returns
`nothing`. Installed by `ogw_callback` on the `dt_ogw` cadence.
"""
NVTX.@annotate function ogw_model_callback!(integrator)
    Y = integrator.u
    p = integrator.p

    orographic_gravity_wave_compute_tendency!(
        Y,
        p,
        p.atmos.orographic_gravity_wave,
    )
    return nothing
end

#Uniform insolation, magnitudes from Wing et al. (2018)
#Note that the TOA downward shortwave fluxes won't be the same as the values in the paper if add_isothermal_boundary_layer is true
"""
    set_insolation_variables!(Y, p, t, insolation)

Write the cosine of the solar zenith angle and the TOA flux into the RRTMGP solver.

Called from `rrtmgp_solver_callback!` before each radiation solve, so the insolation is
refreshed on the `dt_rad` cadence rather than every step. Mutates
`RRTMGP.cos_zenith(p.radiation.rrtmgp_solver)` and `RRTMGP.toa_sw_flux_dn(...)`; the return
value is unused.

Dispatches on `p.atmos.insolation`:

  - `RCEMIPIIInsolation`: uniform values prescribed by the RCEMIP-II protocol
    [Wing2018](@cite).
  - `IdealizedInsolation`: annual-mean insolation with no diurnal cycle, as a function of
    latitude only [OGorman2008](@cite).
  - `Larcform1Insolation`: perpetual polar night, with zero TOA flux.
  - `TimeVaryingInsolation`: the full orbital calculation, via `Insolation.insolation` at
    the current date. Uses the explicit `latitude`/`longitude` override when set, otherwise
    the column coordinates, falling back to the equator on a flat space.
  - `ExternalTVInsolation`: values read from the external forcing, with the TOA flux
    reconstructed as `rsdt / coszen`.
"""
function set_insolation_variables!(Y, p, t, ::RCEMIPIIInsolation)
    FT = Spaces.undertype(axes(Y.c))
    (; rrtmgp_solver) = p.radiation
    RRTMGP.cos_zenith(rrtmgp_solver) .= cosd(FT(42.05))
    RRTMGP.toa_sw_flux_dn(rrtmgp_solver) .= FT(551.58)
end

function set_insolation_variables!(Y, p, t, ::ExternalTVInsolation)
    # unpack objects with time varying data
    (; rrtmgp_solver) = p.radiation
    (; coszen, rsdt) = p.external_forcing.surface_fields
    coszen_tv = p.external_forcing.surface_timevaryinginputs.coszen
    rsdt_tv = p.external_forcing.surface_timevaryinginputs.rsdt
    # evaluate time varying data onto temporary fields
    evaluate!(coszen, coszen_tv, t)
    evaluate!(rsdt, rsdt_tv, t)

    # set insolation variables from the values within the fields
    RRTMGP.cos_zenith(rrtmgp_solver) .= Fields.field2array(coszen)
    RRTMGP.toa_sw_flux_dn(rrtmgp_solver) .= Fields.field2array(rsdt ./ coszen)
end

function set_insolation_variables!(Y, p, t, ::IdealizedInsolation)
    FT = Spaces.undertype(axes(Y.c))
    bottom_coords = Fields.coordinate_field(Spaces.level(Y.c, 1))
    if issphere(axes(Y.c))
        latitude = Fields.field2array(bottom_coords.lat)
    else
        latitude = Fields.field2array(zero(bottom_coords.z)) # flat space is on Equator
    end
    (; rrtmgp_solver) = p.radiation
    # Approximate annual mean insolation without diurnal cycle
    # Reference: O'Gorman and Schneider (2008), J. Climate, 21, 3815-3832
    RRTMGP.toa_sw_flux_dn(rrtmgp_solver) .= 680
    Δs = FT(1.2)  # equator-to-pole insolation contrast [-]
    cos_zenith_mean = FT(0.5)
    cos_zenith = RRTMGP.cos_zenith(rrtmgp_solver)
    @. cos_zenith =
        (1 + Δs / 4 * (1 - 3 * sind(latitude)^2)) * cos_zenith_mean
end

function set_insolation_variables!(Y, p, t, ::Larcform1Insolation)
    FT = Spaces.undertype(axes(Y.c))
    (; rrtmgp_solver) = p.radiation
    RRTMGP.cos_zenith(rrtmgp_solver) .= FT(0) # polar night
    RRTMGP.toa_sw_flux_dn(rrtmgp_solver) .= FT(0)
end

function set_insolation_variables!(Y, p, t, tvi::TimeVaryingInsolation)
    FT = Spaces.undertype(axes(Y.c))
    params = p.params
    insolation_params = CAP.insolation_params(params)
    (; insolation_tuple, rrtmgp_solver) = p.radiation

    current_datetime = if !(t isa ITime) && !isnothing(tvi.start_date)
        tvi.start_date + Dates.Second(round(Int, t))
    else
        ClimaUtilities.TimeManager.date(t)
    end

    bottom_coords = Fields.coordinate_field(Spaces.level(Y.c, 1))
    cos_zenith =
        Fields.array2field(RRTMGP.cos_zenith(rrtmgp_solver), axes(bottom_coords))
    toa_flux = Fields.array2field(
        RRTMGP.toa_sw_flux_dn(rrtmgp_solver),
        axes(bottom_coords),
    )

    # Use Insolation API: insolate_tuple = insolation(datetime, lat, lon, params)
    # Insolation.jl clamps μ to [0, 1], so night-side columns get μ = 0.
    if !isnothing(tvi.latitude) && !isnothing(tvi.longitude)
        # Explicit lat/lon override (e.g. single-column setups whose coordinate
        # system doesn't carry lat/lon).
        insolation_tuple .= Ref(
            Insolation.insolation(
                current_datetime,
                tvi.latitude,
                tvi.longitude,
                insolation_params,
            ),
        )
    elseif issphere(axes(Y.c))
        @. insolation_tuple = Insolation.insolation(
            current_datetime,
            bottom_coords.lat,
            bottom_coords.long,
            insolation_params,
        )
    else
        # assume that the latitude and longitude are both 0 for flat space
        insolation_tuple .= Ref(Insolation.insolation(
            current_datetime,
            FT(0),
            FT(0),
            insolation_params,
        ))
    end
    @. cos_zenith = insolation_tuple.μ
    @. toa_flux = insolation_tuple.S
end

"""
    save_state_to_disk_func(integrator, output_dir)

Write a checkpoint of the prognostic state to an HDF5 file.

The file is named `day\$day.\$sec.hdf5` from the elapsed simulation time, and the state is
written under the field name `"Y"`. Two attributes are attached: `"time"`, the simulation
time in seconds, and `"atmos_model_hash"`, a hash of `p.atmos` that a restart checks
against so a checkpoint is not silently loaded into a different model configuration.

Returns `nothing`. Installed by `checkpoint_callback` when `checkpoint_frequency` is
finite.
"""
NVTX.@annotate function save_state_to_disk_func(integrator, output_dir)
    (; t, u, p) = integrator
    Y = u
    FT = eltype(p.params)

    # TODO: Use ITime here
    t = FT(t)
    day = floor(Int, t / (60 * 60 * 24))
    sec = floor(Int, t % (60 * 60 * 24))
    @info "Saving state to HDF5 file on day $day second $sec"
    output_file = joinpath(output_dir, "day$day.$sec.hdf5")
    comms_ctx = ClimaComms.context(integrator.u.c)
    hdfwriter = InputOutput.HDF5Writer(output_file, comms_ctx)
    # TODO: a better way to write metadata
    InputOutput.HDF5.write_attribute(hdfwriter.file, "time", t)
    InputOutput.HDF5.write_attribute(
        hdfwriter.file,
        "atmos_model_hash",
        hash_physics(p.atmos),
    )
    InputOutput.write!(hdfwriter, Y, "Y")
    Base.close(hdfwriter)
    return nothing
end

"""
    gc_func(integrator)

Run an incremental garbage collection and log what it reclaimed.

Emits a `@debug` record with the allocation since the previous collection, the live bytes
before and after, the time spent, and the cumulative pause and full-sweep counts, all in
MB, seconds, and counts. Returns `nothing`.

Installed by `gc_callback`, which only adds it on distributed runs: uncoordinated
collections across ranks stall the whole job at the next communication, so GC is instead
forced on a fixed step cadence. See `gc_callback` for the cadence and how to change it.
"""
function gc_func(integrator)
    num_pre = Base.gc_num()
    alloc_since_last = (num_pre.allocd + num_pre.deferred_alloc) / 2^20
    live_pre = Base.gc_live_bytes() / 2^20
    GC.gc(false)
    live_post = Base.gc_live_bytes() / 2^20
    num_post = Base.gc_num()
    gc_time = (num_post.total_time - num_pre.total_time) / 10^9 # count in ns
    @debug(
        "GC",
        t = integrator.t,
        "alloc since last GC (MB)" = alloc_since_last,
        "live mem pre (MB)" = live_pre,
        "live mem post (MB)" = live_post,
        "GC time (s)" = gc_time,
        "# pause" = num_post.pause,
        "# full_sweep" = num_post.full_sweep,
    )
    return nothing
end

"""
    maybe_graceful_exit(output_dir, integrator)

Return whether the user has asked the running simulation to stop.

To request a stop, edit `{output_dir}/graceful_exit.dat` and change its contents from
`0` to `1`; the simulation then terminates through the integrator, so the final state and
diagnostics are still written. Only the root process reads the file
(`read_graceful_exit_request`) and broadcasts the answer, so all MPI ranks stop at the
same step and the shared filesystem sees one read per check.

Used as the condition of the callback built by `graceful_exit_callback`, which sets how
often it is checked.
"""
function maybe_graceful_exit(output_dir, integrator)
    comms_ctx = ClimaComms.context(integrator.u.c)
    requested =
        ClimaComms.iamroot(comms_ctx) && read_graceful_exit_request(output_dir)
    return ClimaComms.bcast(comms_ctx, requested)
end

"""
    read_graceful_exit_request(output_dir)

Return whether `{output_dir}/graceful_exit.dat` holds a nonzero digit. The file is
created, holding `0`, if it does not exist, and reset to `0` if its contents cannot be
parsed. See `maybe_graceful_exit`.
"""
function read_graceful_exit_request(output_dir)
    file = joinpath(output_dir, "graceful_exit.dat")
    if isfile(file)
        open(file, "r") do io
            while !eof(io)
                try
                    code = parse(Int, read(io, Char))
                    return code != 0
                catch
                    open(io -> print(io, 0), file, "w")
                    return false
                end
            end
            return false
        end
    else
        ispath(output_dir) || mkpath(output_dir)
        open(io -> print(io, 0), file, "w")
        return false
    end
end
"""
    reset_graceful_exit(output_dir)

Write `0` to `{output_dir}/graceful_exit.dat`, creating the directory if needed.

Clears any stop request left over from a previous run, so that a restart writing into the
same output directory does not exit immediately. See `maybe_graceful_exit`.
"""
function reset_graceful_exit(output_dir)
    file = joinpath(output_dir, "graceful_exit.dat")
    ispath(output_dir) || mkpath(output_dir)
    open(io -> print(io, 0), file, "w")
end

"""
    check_nans(integrator)

Abort the simulation if any prognostic variable has gone to `NaN` on any rank.

Scans each top-level field of `integrator.u` locally and logs every
`Y.<subfield>.<variable>` (and `sgsʲs` subfield) that holds a `NaN`, with
element counts. Non-root MPI ranks under `OnlyRootLogger` have a `NullLogger`,
so the report falls back to `ConsoleLogger(stderr)`. The local flag is combined
with `ClimaComms.allreduce` before the report, and every rank throws
`error("Found NaN")` together, so no rank hangs in a later collective.

Returns `nothing` when no field holds a `NaN`. Installed by
`nan_checking_callback`, whose `check_nan_every` cadence sets how often the
state is scanned and so how soon a `NaN` is detected.
"""
function check_nans(integrator)
    Y = integrator.u
    # Scan the top-level Fields with an unrolled loop over the FieldVector's
    # value tuple: `parent(Y)` allocates a FieldVectorView wrapper on every
    # call, and `getproperty(Y, ::Symbol)` with a runtime name is not inferable.
    local_has_nan = unrolled_any(Tuple(Fields.field_vector_values(Y))) do field
        any(isnan, parent(field))
    end
    # The collective comes before the local report, so an exception while
    # logging on one rank cannot leave the other ranks waiting in it.
    comms_ctx = ClimaComms.context(Y.c)
    any_has_nan = ClimaComms.allreduce(comms_ctx, Int(local_has_nan), +) > 0
    if local_has_nan
        rank = ClimaComms.mypid(comms_ctx)
        t = integrator.t
        logger =
            Logging.current_logger() isa Logging.NullLogger ?
            Logging.ConsoleLogger(stderr) : Logging.current_logger()
        Logging.with_logger(logger) do
            for pn in propertynames(Y)
                sub = getproperty(Y, pn)
                for fn in propertynames(sub)
                    field = getproperty(sub, fn)
                    if any(isnan, parent(field))
                        n_nan = count(isnan, parent(field))
                        n_tot = length(parent(field))
                        @error(
                            "NaN found on rank $rank in Y.$pn.$fn: " *
                            "$n_nan / $n_tot elements (t = $t)"
                        )
                        if fn == :sgsʲs
                            for j in propertynames(field)
                                sgsʲ = getproperty(field, j)
                                for sfn in propertynames(sgsʲ)
                                    subfield = getproperty(sgsʲ, sfn)
                                    if any(isnan, parent(subfield))
                                        n_sub_nan =
                                            count(isnan, parent(subfield))
                                        n_sub_tot = length(parent(subfield))
                                        @error(
                                            "NaN found on rank $rank in " *
                                            "Y.$pn.sgsʲs.:($j).$sfn: " *
                                            "$n_sub_nan / $n_sub_tot " *
                                            "elements (t = $t)"
                                        )
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
        flush(stderr)
    end
    any_has_nan && error("Found NaN")
    return nothing
end

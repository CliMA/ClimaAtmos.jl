#####
##### Non-orographic gravity wave parameterization
#####
using UnrolledUtilities
import ClimaCore.DataLayouts
import ClimaCore.Domains
import ClimaCore.Meshes
import ClimaCore.Spaces as Spaces
import ClimaCore.Fields as Fields
import ClimaCore.Geometry as Geometry
import ClimaCore.Operators as Operator
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

"""
    _beres_latent_heating(mp_bulk, mp_imp, thp, ρ, T, w, q_tot, q_lcl, q_icl, q_rai, q_sno)

Return Beres' transport-free latent heating rate for one updraft [K/s]:

    Q_lat = (1/cp⁽ʲ⁾) Σ_p L_p R_p⁽ʲ⁾

where `p` runs over the microphysical phase-change processes (e.g., condensation,
evaporation), `L_p` is the latent heat released or absorbed by process `p` [J/kg], and
`R_p⁽ʲ⁾` is the mass-mixing-ratio tendency [kg/kg/s], built from the CloudMicrophysics
1-moment aggregated phase-change tendencies `dq_{lcl,icl,rai,sno}_dt`. `cp⁽ʲ⁾` is the
subdomain moist heat capacity `TD.cp_m(thp, q_tot, q_lcl, q_icl)`.

Relative to a vapor reference, the liquid reservoir (`lcl + rai`) is weighted by `L_v` and
the ice reservoir (`icl + sno`) by `L_s`. Within the reservoir sums, same-phase mass
transfers cancel, and liquid↔ice transfers become `L_f = L_s − L_v`, so

    Q_lat = (1/cp⁽ʲ⁾) [ L_v·(dq_lcl_dt + dq_rai_dt) + L_s·(dq_icl_dt + dq_sno_dt) ]

with reference-`T₀` constants `L_v` and `L_s`. The 1M species tendencies are the sum of
two CM BMT calls — one on the bulk parameter set (every explicit process) and one on the
isolated implicit set (`cloud_liquid_formation` / `cloud_ice_formation` only) — so the
latent heating reflects every active 1M process regardless of which stage integrates each.
Condensate inputs are floored at zero and `q_tot` at the condensate sum before evaluating
`cp_m` and the tendencies. Called from `compute_beres_convective_heating!` when
`heating_latent` is enabled.
"""
@inline function _beres_latent_heating(
    mp_bulk,
    mp_imp,
    thp,
    ρ,
    T,
    w,
    q_tot,
    q_lcl,
    q_icl,
    q_rai,
    q_sno,
)
    FT = typeof(ρ)
    q_lcl = max(zero(FT), q_lcl)
    q_icl = max(zero(FT), q_icl)
    q_rai = max(zero(FT), q_rai)
    q_sno = max(zero(FT), q_sno)
    q_tot = max(zero(FT), q_tot, q_lcl + q_icl + q_rai + q_sno)
    src_bulk = BMT.bulk_microphysics_tendencies(
        BMT.InstantaneousVerbose(),
        BMT.Microphysics1Moment(),
        mp_bulk,
        thp,
        ρ,
        T,
        w,
        q_tot,
        q_lcl,
        q_icl,
        q_rai,
        q_sno,
    )
    src_imp = BMT.bulk_microphysics_tendencies(
        BMT.InstantaneousVerbose(),
        BMT.Microphysics1Moment(),
        mp_imp,
        thp,
        ρ,
        T,
        w,
        q_tot,
        q_lcl,
        q_icl,
        q_rai,
        q_sno,
    )
    Lv = TD.Parameters.LH_v0(thp)
    Ls = TD.Parameters.LH_s0(thp)
    cpʲ = TD.cp_m(thp, q_tot, q_lcl, q_icl)
    dq_lcl_dt = src_bulk.dq_lcl_dt + src_imp.dq_lcl_dt
    dq_icl_dt = src_bulk.dq_icl_dt + src_imp.dq_icl_dt
    dq_rai_dt = src_bulk.dq_rai_dt + src_imp.dq_rai_dt
    dq_sno_dt = src_bulk.dq_sno_dt + src_imp.dq_sno_dt
    return (Lv * (dq_lcl_dt + dq_rai_dt) + Ls * (dq_icl_dt + dq_sno_dt)) / cpʲ
end

"""
    non_orographic_gravity_wave_cache(Y, atmos::AtmosModel)
    non_orographic_gravity_wave_cache(Y, ::Nothing)
    non_orographic_gravity_wave_cache(Y, gw::NonOrographicGravityWave)

Allocate the non-orographic gravity wave (NOGW) cache for the state `Y`.

Returns an empty `NamedTuple` when the model is disabled. Otherwise the cache holds the
phase-speed grid `gw_c` (`nc = floor(2·cmax/dc + 1)` bins spanning `[-cmax, cmax]`), the
latitude-dependent AD99 source amplitude and band widths, per-column source/damp level
buffers, the working fields for the upward-marching kernel, and the accumulated forcings
`uforcing`/`vforcing` [m/s²]. Beres source-property fields are appended only when
`gw.beres_source` is a `BeresSourceParams` (see `_beres_cache_fields`).

The column and sphere branches differ in how the AD99 launch level is set: a column uses
the height `source_height` and damps from the model top down, a sphere uses
`source_pressure` and `damp_pressure`. Any other horizontal space is an error.

See also `non_orographic_gravity_wave_compute_tendency!`. The scheme is documented
on the *Non-orographic Gravity Waves* page.
"""
non_orographic_gravity_wave_cache(Y, atmos::AtmosModel) =
    non_orographic_gravity_wave_cache(Y, atmos.non_orographic_gravity_wave)

non_orographic_gravity_wave_cache(Y, ::Nothing) = (;)

"""
    _beres_cache_fields(Y, ::Nothing)
    _beres_cache_fields(Y, ::BeresSourceParams)

Allocate the Beres convective-source fields of the NOGW cache.

Returns `(;)` for an AD99-only run, so those fields are absent from the cache and the Beres
branches are never entered. Otherwise returns the per-column source properties (`gw_Q0`,
`gw_h_heat`, `gw_u_heat`, `gw_v_heat`, `gw_N_source`, `gw_a_cover`, `gw_zbot`, `gw_ztop`,
`gw_beres_active`), the two heating profiles (`gw_Q_conv`, `gw_Q_conv_ic`), the shared
seven-slot column-reduction buffer `gw_reduce_result`, the Beres launch-level state
`beres_source_ρ_z_u_v_level`, and the diagnostic fields `gw_halfsine`, `gw_launch_flux`,
`gw_c_centroid`.

Called from `non_orographic_gravity_wave_cache`.
"""
_beres_cache_fields(Y, ::Nothing) = (;)
function _beres_cache_fields(Y, ::BeresSourceParams)
    FT = Spaces.undertype(axes(Y.c))
    return (;
        gw_Q0 = similar(Fields.level(Y.c.ρ, 1)),
        gw_h_heat = similar(Fields.level(Y.c.ρ, 1)),
        gw_u_heat = similar(Fields.level(Y.c.ρ, 1)),
        gw_v_heat = similar(Fields.level(Y.c.ρ, 1)),
        gw_N_source = similar(Fields.level(Y.c.ρ, 1)),
        gw_beres_active = similar(Fields.level(Y.c.ρ, 1)),
        gw_zbot = similar(Fields.level(Y.c.ρ, 1)),
        gw_ztop = similar(Fields.level(Y.c.ρ, 1)),
        gw_Q_conv = similar(Y.c.ρ),
        gw_Q_conv_ic = similar(Y.c.ρ),
        # Containers for diagnostics
        gw_halfsine = zero(Y.c.ρ),
        gw_launch_flux = zero(Fields.level(Y.c.ρ, 1)),
        gw_c_centroid = zero(Fields.level(Y.c.ρ, 1)),
        gw_a_cover = similar(Fields.level(Y.c.ρ, 1)),
        gw_reduce_result = similar(
            Fields.level(Y.c.ρ, 1),
            Tuple{FT, FT, FT, FT, FT, FT, FT},
        ),
        # Beres launch-level state
        beres_source_ρ_z_u_v_level =
        similar(Fields.level(Y.c.ρ, 1), Tuple{FT, FT, FT, FT, FT}),
    )
end

function non_orographic_gravity_wave_cache(Y, gw::NonOrographicGravityWave)
    # Each run checks its own damping layer once (see `NOGW_DAMP_LAYER_CHECKED`).
    NOGW_DAMP_LAYER_CHECKED[] = false
    if iscolumn(axes(Y.c))
        FT = Spaces.undertype(axes(Y.c))
        (; source_height, Bw, Bn, Bt_0, dc, cmax, c0, nk, cw, cn) = gw

        nc = Int(floor(FT(2 * cmax / dc + 1)))
        c = ntuple(n -> FT((n - 1) * dc - cmax), Val(nc))
        c_grid = _as_c_grid(c, (; gw_cmax = cmax, gw_dc = dc), Val(nc), FT)
        source_ρ_z_u_v_level =
            similar(Fields.level(Y.c.ρ, 1), Tuple{FT, FT, FT, FT, FT})
        ᶜlevel = similar(Y.c.ρ, FT)
        for i in 1:Spaces.nlevels(axes(Y.c.ρ))
            fill!(Fields.level(ᶜlevel, i), i)
        end

        return (;
            gw_source_height = source_height,
            gw_source_ampl = Bt_0 .* ones(FT, axes(Fields.level(Y.c.ρ, 1))),
            gw_Bw = Bw .* ones(FT, axes(Fields.level(Y.c.ρ, 1))),
            gw_Bn = Bn .* ones(FT, axes(Fields.level(Y.c.ρ, 1))),
            gw_c = c,
            gw_c_grid = c_grid,
            gw_dc = dc,
            gw_cmax = cmax,
            gw_cw = cw .* ones(FT, axes(Fields.level(Y.c.ρ, 1))),
            gw_cn = cn .* ones(FT, axes(Fields.level(Y.c.ρ, 1))),
            gw_c0 = c0,
            gw_flag = ones(FT, axes(Fields.level(Y.c.ρ, 1))),
            gw_nk = Int(nk),
            ᶜbuoyancy_frequency = similar(Y.c.ρ),
            ᶜuv_temp = similar(Y.c, Geometry.UVVector{FT}),
            gw_temp_surface = similar(Fields.level(Y.c.ρ, 1)),
            source_ρ_z_u_v_level,
            damp_level = similar(Fields.level(Y.c.ρ, 1)),
            ᶜlevel,
            u_waveforcing = similar(Y.c.ρ),
            v_waveforcing = similar(Y.c.ρ),
            uforcing = zero(Y.c.ρ),
            vforcing = zero(Y.c.ρ),
            gw_ncval = Val(nc),
            # The source-property fields are allocated only when the source is configured (see `_beres_cache_fields`).
            gw_beres_source = gw.beres_source,
            _beres_cache_fields(Y, gw.beres_source)...,
        )
    elseif issphere(axes(Y.c))

        FT = Spaces.undertype(axes(Y.c))
        (; source_pressure, damp_pressure, Bw, Bn, Bt_0, Bt_n, Bt_s, Bt_eq) = gw
        (; ϕ0_s, ϕ0_n, dϕ_n, dϕ_s, dc, cmax, c0, nk, cw, cw_tropics, cn) = gw

        nc = Int(floor(FT(2 * cmax / dc + 1)))
        c = ntuple(n -> FT((n - 1) * dc - cmax), Val(nc))
        c_grid = _as_c_grid(c, (; gw_cmax = cmax, gw_dc = dc), Val(nc), FT)

        ᶜlocal_geometry = Fields.local_geometry_field(Fields.level(Y.c, 1))
        lat = ᶜlocal_geometry.coordinates.lat

        gw_Bn = @. ifelse(dϕ_s <= lat <= dϕ_n, FT(0), Bn)
        gw_cw = @. ifelse(dϕ_s <= lat <= dϕ_n, cw_tropics, cw)
        gw_flag = @. ifelse(dϕ_s <= lat <= dϕ_n, FT(0), FT(1))
        gw_Bw = ones(FT, axes(lat)) .* Bw
        gw_cn = ones(FT, axes(lat)) .* cn

        source_p_ρ_z_u_v_level =
            similar(Fields.level(Y.c.ρ, 1), Tuple{FT, FT, FT, FT, FT, FT})
        ᶜlevel = similar(Y.c.ρ, FT)
        for i in 1:Spaces.nlevels(axes(Y.c.ρ))
            fill!(Fields.level(ᶜlevel, i), i)
        end

        # This is GFDL source specs -> a smooth function
        # source_ampl = @. Bt_0 +
        #     Bt_n * FT(0.5) * (FT(1) + tanh((lat - ϕ0_n) / dϕ_n)) +
        #     Bt_s * FT(0.5) * (FT(1) + tanh((lat - ϕ0_s) / dϕ_s))

        # This latitude depend source follows MiMA specs
        source_ampl = @. ifelse(
            (lat > ϕ0_n) | (lat < ϕ0_s),
            Bt_0 +
            Bt_n * FT(0.5) * (FT(1) + tanh((lat - ϕ0_n) / dϕ_n)) +
            Bt_s * FT(0.5) * (FT(1) + tanh((lat - ϕ0_s) / dϕ_s)),
            ifelse(
                dϕ_s <= lat <= dϕ_n,
                Bt_eq,
                ifelse(
                    dϕ_n <= lat <= ϕ0_n,
                    Bt_0 + (Bt_eq - Bt_0) / (ϕ0_n - dϕ_n) * (ϕ0_n - lat),
                    Bt_0 + (Bt_eq - Bt_0) / (ϕ0_s - dϕ_s) * (ϕ0_s - lat),
                ),
            ),
        )

        return (;
            gw_source_pressure = source_pressure,
            gw_damp_pressure = damp_pressure,
            gw_source_ampl = source_ampl,
            gw_Bw = gw_Bw,
            gw_Bn = gw_Bn,
            gw_c = c,
            gw_c_grid = c_grid,
            gw_cw = gw_cw,
            gw_cn = gw_cn,
            gw_dc = dc,
            gw_cmax = cmax,
            gw_c0 = c0,
            gw_flag = gw_flag,
            gw_nk = Int(nk),
            ᶜbuoyancy_frequency = similar(Y.c.ρ),
            ᶜuv_temp = similar(Y.c, Geometry.UVVector{FT}),
            gw_temp_surface = similar(Fields.level(Y.c.ρ, 1)),
            source_p_ρ_z_u_v_level,
            damp_level = similar(Fields.level(Y.c.ρ, 1)),
            ᶜlevel,
            u_waveforcing = similar(Y.c.ρ),
            v_waveforcing = similar(Y.c.ρ),
            uforcing = zero(Y.c.ρ),
            vforcing = zero(Y.c.ρ),
            gw_ncval = Val(nc),
            # The source-property fields are allocated only when the source is configured (see `_beres_cache_fields`).
            gw_beres_source = gw.beres_source,
            _beres_cache_fields(Y, gw.beres_source)...,
        )
    else
        error("Only sphere and columns are supported")
    end
end

"""
    non_orographic_gravity_wave_compute_tendency!(Y, p, ::Nothing)
    non_orographic_gravity_wave_compute_tendency!(Y, p, ::NonOrographicGravityWave)

Compute the non-orographic gravity wave forcing and store it in the NOGW cache.

Mutates `p.non_orographic_gravity_wave` (in particular `uforcing` and `vforcing`
[m/s²], which are zeroed and then re-accumulated) and returns `nothing`; `Y` is read
only. This is the expensive half of the parameterization and runs on the `dt_nogw`
callback `nogw_model_callback!`; the cheap half,
`non_orographic_gravity_wave_apply_tendency!`, applies the cached forcing every
integrator step. The `::Nothing` method is a no-op.

Steps, in order:

 1. Compute the buoyancy frequency `N = sqrt(g/T · (dT/dz + g/c_pm))` at cell centers from
    `p.precomputed.ᶜT` and the moist heat capacity, floored at `sqrt(2.5e-5)` s⁻¹. `dT/dz`
    is the difference of the interpolated face temperatures across each cell, one-sided
    in the bottom and top cells. The
    cache field `ᶜbuoyancy_frequency` holds `N`, not `N²`, once this step completes.
 2. Locate the AD99 launch level per column and record `(ρ, u, v)` there: on a column, the
    level closest to `source_height`; on a sphere, the highest level with
    `p > source_pressure`. On a sphere the damp level is the lowest level with
    `p < damp_pressure`, lowered if needed so the damping layer spans at least
    `NOGW_MIN_DAMP_CELLS` top cells; on a column it is the top `NOGW_MIN_DAMP_CELLS` cells.
 3. When a Beres source is configured, call `compute_beres_convective_heating!` and
    then locate the Beres launch level, the first level (going up) with `z ≥ gw_ztop`.
 4. Loop over the `gw_nk` horizontal wavenumber bands and, for each, run the shared
    upward-marching kernel `waveforcing_column_accumulate!` for the AD99 source and
    (when configured) again for the Beres source, accumulating both into `uforcing` and
    `vforcing` via `postprocess_and_accumulate!`.
 5. Sanitize the forcing with `limit_gravity_wave_forcing!`.

Reads `p.precomputed.ᶜT`, `ᶜq_tot_nonneg`, `ᶜq_liq`, `ᶜq_ice`, and (on a sphere)
`ᶜp`, and clobbers `p.scratch.ᶜtemp_scalar` through `ᶜtemp_scalar_3`,
`ᶜtemp_scalar_6`, and `temp_field_level`.
Described in [alexander1999](@cite) and [beres2004](@cite); see the
*Non-orographic Gravity Waves* page for the derivations.
"""
non_orographic_gravity_wave_compute_tendency!(Y, p, ::Nothing) = nothing

function non_orographic_gravity_wave_compute_tendency!(
    Y,
    p,
    ::NonOrographicGravityWave,
)
    #unpack
    (; ᶜT, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice) = p.precomputed
    (; params) = p
    (;
        ᶜbuoyancy_frequency,
        ᶜuv_temp,
        damp_level,
        u_waveforcing,
        v_waveforcing,
        uforcing,
        vforcing,
        ᶜlevel,
        gw_ncval,
    ) = p.non_orographic_gravity_wave

    ᶜρ = Y.c.ρ
    ᶜz = Fields.coordinate_field(Y.c).z
    FT = Spaces.undertype(axes(Y.c))
    # parameters
    thermo_params = CAP.thermodynamics_params(params)
    grav = CAP.grav(params)

    # compute the buoyancy frequency N = sqrt(|N²|) [1/s], or sqrt(2.5e-5) s⁻¹ where
    # N² < 2.5e-5 s⁻², to avoid small numbers
    # Inside the column, dT/dz is computed as the difference of the interpolated face
    # temperatures across each cell. However, because ᶠinterp copies the end-cell value
    # to the boundary face, the bottom and top cells would get only about half the
    # gradient there. Therefore, a one-sided difference is taken across the face to
    # their only neighbouring cell instead.
    n_levels = Spaces.nlevels(axes(Y.c))
    ᶜface_above = Operators.TopBiasedF2C()
    ᶜface_below = Operators.BottomBiasedF2C()
    ᶠdTdz = @. lazy(w_component(Geometry.WVector(ᶠgradᵥ(ᶜT))))
    ᶜdTdz = @. lazy(
        ifelse(
            ᶜlevel == 1,
            ᶜface_above(ᶠdTdz),
            ifelse(
                ᶜlevel == n_levels,
                ᶜface_below(ᶠdTdz),
                w_component(Geometry.WVector(ᶜgradᵥ(ᶠinterp(ᶜT)))),
            ),
        ),
    )
    ᶜcp_m = @. lazy(TD.cp_m(thermo_params, ᶜq_tot_nonneg, ᶜq_liq, ᶜq_ice))
    ᶜN² = @. lazy((grav / ᶜT) * (ᶜdTdz + grav / ᶜcp_m))
    @. ᶜbuoyancy_frequency = ifelse(ᶜN² < FT(2.5e-5), FT(sqrt(2.5e-5)), sqrt(abs(ᶜN²)))

    # prepare physical uv input variables for gravity_wave_forcing()
    @. ᶜuv_temp = Geometry.UVVector(Y.c.uₕ)
    ᶜu = ᶜuv_temp.components.data.:1
    ᶜv = ᶜuv_temp.components.data.:2

    if iscolumn(axes(Y.c))
        # source level: the index of the level that is closest to the source height,
        # the upper of the two when two levels are equally close
        (; gw_source_height, source_ρ_z_u_v_level) =
            p.non_orographic_gravity_wave

        input = Base.Broadcast.broadcasted(tuple, ᶜρ, ᶜz, ᶜu, ᶜv, ᶜlevel)
        Operators.column_reduce!(
            source_ρ_z_u_v_level,
            input;
        ) do (ρ_prev, z_prev, u_prev, v_prev, level_prev), (ρ, z, u, v, level)
            if abs(z_prev - gw_source_height) >= abs(z - gw_source_height)
                return (ρ, z, u, v, level)
            else
                return (ρ_prev, z_prev, u_prev, v_prev, level_prev)
            end
        end

        ᶜρ_source = source_ρ_z_u_v_level.:1
        ᶜu_source = source_ρ_z_u_v_level.:3
        ᶜv_source = source_ρ_z_u_v_level.:4
        source_level = source_ρ_z_u_v_level.:5
        # get the ρ,u,v value on the source level

        # A column has no damp pressure; the damping layer is the top cells.
        fill!(damp_level, highest_damp_level(Spaces.nlevels(axes(ᶜz))))

    elseif issphere(axes(Y.c))
        (; ᶜp) = p.precomputed
        (; gw_source_pressure, gw_damp_pressure, source_p_ρ_z_u_v_level) =
            p.non_orographic_gravity_wave
        # source level: the index of the highest level whose pressure is higher than source pressure

        input = Base.Broadcast.broadcasted(tuple, ᶜp, ᶜρ, ᶜz, ᶜu, ᶜv, ᶜlevel)
        Operators.column_reduce!(
            source_p_ρ_z_u_v_level,
            input,
        ) do (p_prev, ρ_prev, z_prev, u_prev, v_prev, level_prev),
        (p, ρ, z, u, v, level)
            if (p - gw_source_pressure) <= 0
                return (p_prev, ρ_prev, z_prev, u_prev, v_prev, level_prev)
            else
                return (p, ρ, z, u, v, level)
            end
        end

        ᶜρ_source = source_p_ρ_z_u_v_level.:2
        ᶜu_source = source_p_ρ_z_u_v_level.:4
        ᶜv_source = source_p_ρ_z_u_v_level.:5
        source_level = source_p_ρ_z_u_v_level.:6
        # get the ρ,u,v value on the source level

        # damp level: the index of the lowest level whose pressure is lower than the damp pressure
        input = Base.Broadcast.broadcasted(tuple, ᶜlevel, ᶜp)
        Operators.column_reduce!(
            damp_level,
            input;
            transform = first,
        ) do (level_prev, p_prev), (level, p)
            if (p_prev - gw_damp_pressure) >= 0
                return (level, p)
            else
                return (level_prev, p_prev)
            end
        end
        # The damping layer spans at least `NOGW_MIN_DAMP_CELLS` top cells. The warning
        # check reduces over all columns and MPI ranks, so it runs at each run's first call.
        damp_level_max = highest_damp_level(Spaces.nlevels(axes(ᶜz)))
        if !NOGW_DAMP_LAYER_CHECKED[]
            NOGW_DAMP_LAYER_CHECKED[] = true
            maximum(damp_level) > damp_level_max &&
                @warn "Fewer than $NOGW_MIN_DAMP_CELLS levels lie above nogw_damp_pressure ($gw_damp_pressure Pa) in some columns; the non-orographic gravity-wave momentum that escapes the model top is spread over the top $NOGW_MIN_DAMP_CELLS cells there instead."
        end
        @. damp_level = min(damp_level, damp_level_max)
    else
        error("Only sphere and columns are supported")
    end

    # Compute Beres convective heating if enabled.
    if !isnothing(p.non_orographic_gravity_wave.gw_beres_source)
        compute_beres_convective_heating!(Y, p, ᶜbuoyancy_frequency)

        (; gw_ztop, beres_source_ρ_z_u_v_level) = p.non_orographic_gravity_wave
        set_beres_launch_state!(
            beres_source_ρ_z_u_v_level, ᶜρ, ᶜz, ᶜu, ᶜv, ᶜlevel, gw_ztop,
        )
    end

    uforcing .= 0
    vforcing .= 0

    non_orographic_gravity_wave_forcing(
        ᶜu,
        ᶜv,
        ᶜbuoyancy_frequency,
        ᶜρ,
        ᶜz,
        ᶜlevel,
        source_level,
        damp_level,
        ᶜρ_source,
        ᶜu_source,
        ᶜv_source,
        uforcing,
        vforcing,
        gw_ncval,
        u_waveforcing,
        v_waveforcing,
        p,
    )

    # Sanitize the forcing here, once per callback, rather than at every stage that
    # applies it.
    limit_gravity_wave_forcing!(uforcing, vforcing, p.scratch.ᶜtemp_scalar)
end

"""
    limit_gravity_wave_forcing!(uforcing, vforcing, ᶜdrag_scale)

Set non-finite components of the drag `(uforcing, vforcing)` [m/s²] to zero, then scale the
vector by `min(1, F_max/|F|)` with `F_max = 3e-3·√2` m/s², as in the orographic scheme. The
drag keeps its direction. `ᶜdrag_scale` is scratch.
"""
function limit_gravity_wave_forcing!(uforcing, vforcing, ᶜdrag_scale)
    FT = eltype(uforcing)
    @debug begin
        if any(!isfinite, uforcing) || any(!isfinite, vforcing)
            @error(
                "Non-finite NOGW forcing, set to zero before the magnitude limit",
                has_nan_u = any(isnan, uforcing),
                has_nan_v = any(isnan, vforcing),
                has_inf_u = any(isinf, uforcing),
                has_inf_v = any(isinf, vforcing),
            )
        end
    end
    @. uforcing = ifelse(isfinite(uforcing), uforcing, zero(uforcing))
    @. vforcing = ifelse(isfinite(vforcing), vforcing, zero(vforcing))
    F_max = FT(3e-3) * sqrt(FT(2))
    # Materialized first, so scaling `uforcing` does not change the |F| seen by `vforcing`.
    @. ᶜdrag_scale = min(FT(1), F_max / hypot(uforcing, vforcing))
    @. uforcing *= ᶜdrag_scale
    @. vforcing *= ᶜdrag_scale
    return nothing
end

"""
    set_beres_launch_state!(beres_source_ρ_z_u_v_level, ᶜρ, ᶜz, ᶜu, ᶜv, ᶜlevel, gw_ztop)

Set the per-column Beres launch state: the density, height, winds, and level index of the
first level (going up) whose height meets or exceeds the convective envelope top `gw_ztop`.

Mutates `beres_source_ρ_z_u_v_level`, a level field of `(ρ, z, u, v, level)` tuples that
`non_orographic_gravity_wave_forcing` reads as the Beres launch level. Called from
`non_orographic_gravity_wave_compute_tendency!` after `compute_beres_convective_heating!`
has set `gw_ztop`.
"""
function set_beres_launch_state!(
    beres_source_ρ_z_u_v_level, ᶜρ, ᶜz, ᶜu, ᶜv, ᶜlevel, gw_ztop,
)
    FT = eltype(ᶜρ)
    beres_input = Base.Broadcast.broadcasted(
        tuple, ᶜρ, ᶜz, ᶜu, ᶜv, ᶜlevel, gw_ztop,
    )
    Operators.column_reduce!(
        beres_source_ρ_z_u_v_level,
        beres_input;
        init = (FT(0), FT(-Inf), FT(0), FT(0), FT(0)),
    ) do (ρ_prev, z_prev, u_prev, v_prev, level_prev),
    (ρ, z, u, v, level, ztop)
        # Take the first level (going up) whose z meets/exceeds ztop.
        if (z_prev < ztop) && (z >= ztop)
            return (ρ, z, u, v, level)
        else
            return (ρ_prev, z_prev, u_prev, v_prev, level_prev)
        end
    end
end

"""
    compute_beres_convective_heating!(Y, p, ᶜN)

Extract the per-column convective source properties that the Beres spectrum needs.

Mutates the Beres fields of `p.non_orographic_gravity_wave`; the return value is unused.
The outputs are the half-sine amplitude `gw_Q0` [K/s], the heating depth `gw_h_heat` [m], the
envelope bounds `gw_zbot`/`gw_ztop` [m], the mass-weighted envelope means `gw_u_heat`,
`gw_v_heat` [m/s] and `gw_N_source` [1/s], the deposition factor `gw_a_cover` [-], and the
activation flag `gw_beres_active` (1 or 0). Called from
`non_orographic_gravity_wave_compute_tendency!`; requires a mass-flux EDMF with at least
one updraft.

Two heating profiles are built from the mass-flux divergence of dry-static-energy
anomalies, `s = c_pd·T + g·z` (the `g·z` terms cancel in the anomaly, leaving
`c_pd·(Tʲ − T̄)`):

  - `gw_Q_conv` — the grid-mean Yanai heat source Q₁, i.e. the draft anomalies weighted by
    area fraction `aʲ`. Used for the activation gate and nowhere else, because
    `Q0_threshold` is calibrated to grid-mean magnitudes.
  - `gw_Q_conv_ic` — the ρaʲ-weighted in-cloud (conditional-mean) heating, with no area
    factor. This is the local amplitude convention Beres' linear theory expects: it sets
    the envelope and `gw_Q0`, and the deposited flux is later diluted by `gw_a_cover` in
    `waveforcing_column_accumulate!`, giving a grid-mean flux ∝ ā·Q_ic². When
    `heating_latent` is set, `gw_Q_conv_ic` is instead the ρaʲ-weighted in-cloud mean of
    the transport-free latent heating `_beres_latent_heating`; `gw_Q_conv` is untouched.

The envelope `[z_bot, z_top]` is obtained by moment matching over `z ≥ z_bot_floor` (2 km
by default, which excludes the EDMF boundary-layer and dry-thermal signal): a half-sine of
depth `h` has variance `h²(π²−8)/(4π²)`, so `h = σ/√((π²−8)/(4π²))` with `σ` the spread of
`max(gw_Q_conv_ic, 0)` about its centroid `z_c`, and `z_bot, z_top = z_c ∓ h/2` (`z_top`
clamped to the domain top, `z_bot` to `[0, z_top]`). The amplitude follows from inverting
the half-sine mean, `Q0 = (π/2)·∫ max(Q_ic, 0) dz / h`, with the same integral. Activation
requires the grid-mean counterpart of that amplitude to exceed `Q0_threshold` and
`h > h_heat_min`.

# Arguments

  - `Y`: Prognostic state; read only.
  - `p`: Cache. Reads `p.precomputed` draft fields and the horizontal wind `ᶜuv_temp`,
    which `non_orographic_gravity_wave_compute_tendency!` sets before calling this
    function.
  - `ᶜN`: Buoyancy frequency at cell centers [1/s], passed explicitly rather than read from
    the cache so the units are unambiguous at the call site.

# Notes

When `detailed_diagnostics` is set, the function additionally fills `gw_halfsine`,
`gw_launch_flux`, and `gw_c_centroid`; otherwise it returns before that block.

Described in [beres2004](@cite); see the *Non-orographic Gravity Waves* page.
"""
function compute_beres_convective_heating!(Y, p, ᶜN)
    (; turbconv_model) = p.atmos
    # `n_updrafts ≥ 1` is guaranteed here
    n_updrafts = n_mass_flux_subdomains(turbconv_model)
    draft_indices = StaticOneTo(n_updrafts)

    (; ᶜρʲs, ᶜTʲs, ᶜT) = p.precomputed
    ᶜuʲs = ᶜdraft_velocities(Y, p)
    (; ᶠu³) = p.precomputed
    (;
        gw_Q0,
        gw_h_heat,
        gw_u_heat,
        gw_v_heat,
        gw_N_source,
        gw_beres_active,
        gw_beres_source,
        gw_zbot,
        gw_ztop,
        gw_Q_conv,
        gw_Q_conv_ic,
        gw_a_cover,
        gw_reduce_result,
        gw_ncval,
        gw_halfsine,
        gw_launch_flux,
        gw_c_centroid,
        ᶜuv_temp,
    ) = p.non_orographic_gravity_wave

    FT = Spaces.undertype(axes(Y.c))
    ϵ = eps(FT)
    _zero = FT(0)
    ᶜρ = Y.c.ρ
    ᶜz = Fields.coordinate_field(Y.c).z
    ᶜJ = Fields.local_geometry_field(Y.c).J
    ᶠJ = Fields.local_geometry_field(Y.f).J

    # Compute DSE-based mass-flux Q₁ (Yanai apparent heat source):
    #   ρ·Q₁ ≈ -∂/∂z [Mᶜ·(s_c − s̄)]  where s = cp_d·T + g·z
    # Note 1: Beres activation is always determined by Q₁, regardless of whether we use 0M or 1M microphysics. Only latent heating computation differs between microphysics schemes.
    # Note 2: MSE (h = cp·T + gz + Lv·q) is conserved under condensation, so its mass-flux divergence gives Q₁−Q₂, masking the latent-heating signal. DSE works because Tʲ is saturation-adjusted: the warming from condensation along the parcel trajectory is already encoded in Tʲ, so cp_d·(Tʲ − T̄) weighs the cumulative latent heat release.
    #
    # The g·z terms cancel in (sʲ − s̄), leaving cp_d·(Tʲ − T̄).
    cp_d = FT(CAP.cp_d(p.params))

    # Compute Q_conv (grid-mean) and Q_conv_ic (in-cloud) in one fused column loop.
    DataLayouts.foreach_column(
        gw_Q_conv, gw_Q_conv_ic, Y.c, Y.f, ᶜJ, ᶠJ, ᶠu³, ᶜρʲs, ᶜTʲs, ᶜT,
    ) do ᶜQ_conv, ᶜQ_conv_ic, Yc, Yf, ᶜJ, ᶠJ, ᶠu³, ᶜρʲs, ᶜTʲs, ᶜT
        @inline
        ᶜQ_conv_sum = @. zero(Yc.ρ)
        ᶜQ_conv_ic_sum = @. zero(Yc.ρ)
        ᶜρa_sum = @. zero(Yc.ρ)
        MatrixFields.unrolled_foreach(draft_indices) do j
            @inline
            ᶜρaʲ = Yc.sgsʲs.:($j).ρa
            ᶜρʲ = ᶜρʲs.:($j)
            ᶜTʲ = ᶜTʲs.:($j)
            ᶠu³ʲ = compute_ᶠu³(Yc.uₕ, Yc.ρ, Yf.sgsʲs.:($j).u₃)

            # In-cloud DSE anomaly: cp_d·(Tʲ − T̄), no area factor
            # ᶜρʲs is a physical air density (~1 kg/m³), so this guard almost never
            # fires -- except at the domain top, where in Float32 ρʲ = p/(R·T) can
            # approach eps(FT). Kept for consistency with the `/ ᶜρʲ` divisions below
            # (which genuinely need it there) so all draft terms zero out together.
            ᶜa_scalar_ic = @. ifelse(ᶜρʲ > ϵ, cp_d * (ᶜTʲ - ᶜT), _zero)

            # DSE anomaly × area fraction: cp_d·(Tʲ − T̄) · (ρaʲ/ρʲ)
            ᶜa_scalar = @. ifelse(ᶜρʲ > ϵ, ᶜa_scalar_ic * (ᶜρaʲ / ᶜρʲ), _zero)

            # Face mass flux ρʲ·(u³ʲ − u³) of the velocity anomaly, shared by the centered
            # divergences -∂(ρʲ·u³_diff·χ)/∂z of both heatings (`vertical_transport` with
            # `Val(:none)`)
            ᶠρu³_diff = @. ᶠinterp(ᶜρʲ * ᶜJ) / ᶠJ * (ᶠu³ʲ - ᶠu³)

            # Convert from W/m³ to heating rate K/s (grid-mean Q₁)
            @. ᶜQ_conv_sum +=
                -(ᶜadvdivᵥ(ᶠρu³_diff * ᶠinterp(ᶜa_scalar))) / (Yc.ρ * cp_d)

            # In-cloud heating of draft j normalized by the draft density:
            #   Q_icʲ = −(1/(ρʲ)) ∂z[ρʲ·(wʲ−w̄)·(Tʲ−T̄)]
            # Accumulated ρaʲ-weighted so that for M>1 drafts the result is the
            # conditional mean over the total draft area,
            #   gw_Q_conv_ic = Σⱼ (ρaʲ · Q_icʲ) / Σⱼ ρaʲ
            @. ᶜQ_conv_ic_sum += ifelse(
                ᶜρʲ > ϵ,
                max(ᶜρaʲ, _zero) *
                -(ᶜadvdivᵥ(ᶠρu³_diff * ᶠinterp(ᶜa_scalar_ic))) / (ᶜρʲ * cp_d),
                _zero,
            )
            @. ᶜρa_sum += max(ᶜρaʲ, _zero)
        end
        @. ᶜQ_conv = ᶜQ_conv_sum
        # Finalize the ρa-weighted in-cloud mean over drafts
        @. ᶜQ_conv_ic = ifelse(ᶜρa_sum > ϵ, ᶜQ_conv_ic_sum / ᶜρa_sum, _zero)
    end

    # When enabled, replace the in-cloud DSE flux-divergence Q₁
    # just computed in gw_Q_conv_ic with Q_lat = (1/cp⁽ʲ⁾) Σ_p L_p R_p⁽ʲ⁾, the
    # ρaʲ-weighted in-cloud mean of the per-draft latent heating.
    # The grid-mean gw_Q_conv (Q₁) above is left untouched, as it still drives activation criteria and the z_bot threshold, which are calibrated to grid-mean Q₁ magnitudes.
    # The heating_latent flag requires 1M + PrognosticEDMFX at construction.
    if gw_beres_source.heating_latent
        # Run CM BMT on both 1M parameter sets and sum: the bulk set carries
        # every explicit process; the implicit set carries only
        # `cloud_liquid_formation` and `cloud_ice_formation` (nulled when
        # `implicit_microphysics: false`). The sum is the full latent heating
        # regardless of which stage integrates cond/subl, without double-
        # counting (the two sets are process-disjoint by construction).
        mp_bulk = CAP.microphysics_1m_params(p.params)
        mp_imp = CAP.microphysics_1m_implicit_params(p.params)
        thp = CAP.thermodynamics_params(p.params)
        (; ᶜq_tot_nonnegʲs) = ᶜdraft_thermo_tuples(Y, p)
        gw_Q_conv_ic .= FT(0)
        foreach_draft(Val(n_updrafts)) do val_j
            ᶜsgsʲ = _draft_field(Y.c.sgsʲs, val_j)
            ᶜρaʲ = ᶜsgsʲ.ρa
            ᶜρʲ = _draft_field(ᶜρʲs, val_j)
            ᶜTʲ = _draft_field(ᶜTʲs, val_j)
            ᶜuʲ = _draft_field(ᶜuʲs, val_j)
            ᶜq_totʲ = _draft_field(ᶜq_tot_nonnegʲs, val_j)
            ᶜq_lclʲ = ᶜsgsʲ.q_lcl
            ᶜq_iclʲ = ᶜsgsʲ.q_icl
            ᶜq_raiʲ = ᶜsgsʲ.q_rai
            ᶜq_snoʲ = ᶜsgsʲ.q_sno
            # physical draft vertical velocity [m/s] for the velocity-dependent autoconversion
            ᶜwʲ_air = @. lazy(w_component(WVec(ᶜuʲ)))
            @. gw_Q_conv_ic += ifelse(
                ᶜρʲ > eps(FT),
                max(ᶜρaʲ, FT(0)) * _beres_latent_heating(
                    mp_bulk,
                    mp_imp,
                    thp,
                    ᶜρʲ,
                    ᶜTʲ,
                    ᶜwʲ_air,
                    ᶜq_totʲ,
                    ᶜq_lclʲ,
                    ᶜq_iclʲ,
                    ᶜq_raiʲ,
                    ᶜq_snoʲ,
                ),
                FT(0),
            )
        end
        # The draft weights of the in-cloud heating are the non-negative draft
        # densities max(ρaʲ, 0) [kg/m³].
        positive_draft_mass = sgsʲ -> max(sgsʲ.ρa, zero(sgsʲ.ρa))
        ᶜdraft_mass = @. lazy(draft_sum(positive_draft_mass, Y.c.sgsʲs))
        @. gw_Q_conv_ic =
            ifelse(ᶜdraft_mass > eps(FT), gw_Q_conv_ic / ᶜdraft_mass, FT(0))
    end

    # `ᶜuv_temp` holds UVVector(uₕ), which `non_orographic_gravity_wave_compute_tendency!`
    # sets before this call.
    ᶜu = ᶜuv_temp.components.data.:1
    ᶜv = ᶜuv_temp.components.data.:2

    # Pass 1: set the convective envelope [z_bot, z_top] and depth h.
    # We construct the envelope by moment matching: fit a half-sine to the in-cloud
    # heating Q_conv_ic by its centroid z_c and spread σ. A half-sine of depth h has
    # variance h²·(π²−8)/(4π²), so h = σ/√(variance), z_bot = z_c − h/2,
    # z_top = z_c + h/2, and the amplitude Q0 = (π/2)·∫max(Q_ic,0)dz / h. This sits the
    # envelope on the actual heating.
    result_field = gw_reduce_result
    ᶜΔz_m = Fields.Δz_field(axes(Y.c))
    input1 = Base.Broadcast.broadcasted(tuple, ᶜz, gw_Q_conv_ic, ᶜΔz_m)
    # `result_field` (gw_reduce_result) is a single 7-slot tuple field reused for
    # both passes. Pass 1 fills only slots 1-3 with the heating moments
    # (∫Q⁺dz, ∫z·Q⁺dz, ∫z²·Q⁺dz) and carries slots 4-7 through untouched, i.e., the
    # `_4..._7` placeholders in the reducer below. Pass 2 then reuses all 7 slots as
    # (Q_integral, u_sum, v_sum, N_sum, mass_sum, Qic_integral, a_sum); see the
    # `reduce_init2` accumulator there.
    reduce_init = (FT(0), FT(0), FT(0), FT(0), FT(0), FT(0), FT(0))
    let _z_floor = gw_beres_source.z_bot_floor, _zero = FT(0)
        # Accumulate (∫Q⁺dz, ∫z·Q⁺dz, ∫z²·Q⁺dz) over z ≥ z_bot_floor into slots 1-3.
        Operators.column_reduce!(
            result_field,
            input1;
            init = reduce_init,
        ) do (I0p, I1p, I2p, _4, _5, _6, _7), (z, Q_ic, dz)
            qpdz = ifelse(z >= _z_floor, max(Q_ic, _zero) * dz, _zero)
            return (
                I0p + qpdz,
                I1p + z * qpdz,
                I2p + z * z * qpdz,
                _4,
                _5,
                _6,
                _7,
            )
        end
    end
    h_coef = FT(1) / sqrt((FT(π)^2 - FT(8)) / (FT(4) * FT(π)^2))  # ≈ 4.595
    half_π = FT(π) / FT(2)
    z_dom_top = maximum(ᶜz)
    # The envelope and amplitude of every column in one loop.
    DataLayouts.foreach_column(
        gw_zbot, gw_ztop, gw_h_heat, gw_Q0, result_field,
    ) do gw_zbot, gw_ztop, gw_h_heat, gw_Q0, moments
        @inline
        (Q⁺_integral, zQ⁺_integral, z²Q⁺_integral) =
            (moments.:1, moments.:2, moments.:3)
        # z_c
        ᶜz_c = @. ifelse(Q⁺_integral > ϵ, zQ⁺_integral / Q⁺_integral, _zero)
        # h = h_coef · σ,   σ² = ∫z²Q⁺/∫Q⁺ − z_c²
        ᶜh = @. ifelse(
            Q⁺_integral > ϵ,
            h_coef * sqrt(max(z²Q⁺_integral / Q⁺_integral - ᶜz_c^2, _zero)),
            _zero,
        )
        # z_top = z_c + h/2 and z_bot = z_c − h/2, with z_top clamped to the domain top
        # and z_bot to [0, z_top].
        @. gw_ztop = min(ᶜz_c + ᶜh / 2, z_dom_top)
        @. gw_zbot = min(max(ᶜz_c - ᶜh / 2, _zero), gw_ztop)
        # Matched-half-sine amplitude Q0 = (π/2)·∫max(Q_ic,0)dz / h
        ᶜQ0 = @. ifelse(
            (ᶜh > ϵ) & (Q⁺_integral > _zero),
            max(half_π * Q⁺_integral / ᶜh, _zero),
            _zero,
        )
        @. gw_Q0 = ifelse(isnan(ᶜQ0) | isinf(ᶜQ0), _zero, ᶜQ0)
        @. gw_h_heat = ifelse(isnan(ᶜh) | isinf(ᶜh), _zero, ᶜh)
    end

    # Pass 2: within [z_bot, z_top], compute:
    #   - Q₀ integrals: Σ(Q · Δz) for the grid-mean (gating) and in-cloud
    #     (spectrum amplitude) heatings
    #   - Mass-weighted mean wind (u, v), buoyancy frequency (N), and
    #     updraft area fraction (a_cover, the Beres deposition factor)
    # All quantities drawn from the same convective envelope.

    ᶜΔz = Fields.Δz_field(axes(Y.c))
    # 3D envelope mask (2D z_bot/z_top broadcast over column) and total updraft area
    # fraction, evaluated in the column reduction
    ᶜin_env = @. lazy(ifelse((ᶜz >= gw_zbot) & (ᶜz <= gw_ztop), FT(1), FT(0)))
    # (Σⱼ ρaʲ/ρʲ without the drafts whose density is at most ϵ)
    draft_area = (sgsʲ, ρʲ) -> ifelse(ρʲ > ϵ, sgsʲ.ρa / ρʲ, zero(ρʲ))
    ᶜa_up = @. lazy(mapreduce_with_init(draft_area, +, Y.c.sgsʲs, ᶜρʲs))
    input2 = Base.Broadcast.broadcasted(
        tuple,
        gw_Q_conv,
        ᶜu,
        ᶜv,
        ᶜN,
        ᶜρ,
        ᶜΔz,
        ᶜin_env,
        gw_Q_conv_ic,
        ᶜa_up,
    )
    # Accumulator: (Q_integral, u_sum, v_sum, N_sum, mass_sum, Qic_integral, a_sum).
    # Same 7-slot `result_field` as Pass 1, which used only slots 1-3 for the
    # heating moments. Slot 6 (Qic_integral) is accumulated but currently unread:
    # the amplitude Q0 comes from the Pass 1 moments instead.
    _half = FT(0.5)
    reduce_init2 = (_zero, _zero, _zero, _zero, _zero, _zero, _zero)
    Operators.column_reduce!(
        result_field,
        input2;
        init = reduce_init2,
    ) do (
        Q_int_prev,
        u_sum_prev,
        v_sum_prev,
        N_sum_prev,
        m_sum_prev,
        Qic_int_prev,
        a_sum_prev,
    ),
    (Q, u, v, N, ρ, dz, env, Q_ic, a_up)
        active = env > _half
        ρdz = ρ * dz
        Q_int = ifelse(active, Q_int_prev + Q * dz, Q_int_prev)
        u_sum = ifelse(active, u_sum_prev + u * ρdz, u_sum_prev)
        v_sum = ifelse(active, v_sum_prev + v * ρdz, v_sum_prev)
        N_sum = ifelse(active, N_sum_prev + N * ρdz, N_sum_prev)
        m_sum = ifelse(active, m_sum_prev + ρdz, m_sum_prev)
        Qic_int = ifelse(active, Qic_int_prev + Q_ic * dz, Qic_int_prev)
        a_sum = ifelse(active, a_sum_prev + a_up * ρdz, a_sum_prev)
        return (Q_int, u_sum, v_sum, N_sum, m_sum, Qic_int, a_sum)
    end

    # Unpack Pass 2 results, and set the beres_active flag: GRID-MEAN amplitude above
    # threshold AND heating depth above minimum. The activation trigger always uses
    # grid-mean Q₁ (slot 1) to ensure the same activation criteria between 0M and 1M
    # microphysics.
    Q0_threshold = gw_beres_source.Q0_threshold
    h_heat_min = gw_beres_source.h_heat_min
    _one = FT(1)
    N_source_default = FT(0.01)
    DataLayouts.foreach_column(
        gw_u_heat, gw_v_heat, gw_N_source, gw_a_cover, gw_beres_active, gw_h_heat,
        result_field,
    ) do gw_u_heat, gw_v_heat, gw_N_source, gw_a_cover, gw_beres_active, gw_h_heat,
    sums
        @inline
        (Q_integral, u_sum, v_sum, N_sum, mass_sum, a_sum) =
            (sums.:1, sums.:2, sums.:3, sums.:4, sums.:5, sums.:7)
        @. gw_u_heat = ifelse(mass_sum > ϵ, u_sum / mass_sum, _zero)
        @. gw_v_heat = ifelse(mass_sum > ϵ, v_sum / mass_sum, _zero)
        @. gw_N_source =
            ifelse(mass_sum > ϵ, N_sum / mass_sum, N_source_default)
        # Coverage: mass-weighted envelope mean of the updraft area fraction,
        # clamped to [0, 1]. Used as the Beres deposition (intermittency) factor.
        @. gw_a_cover = ifelse(
            mass_sum > ϵ,
            min(max(a_sum / mass_sum, _zero), _one),
            _zero,
        )
        @. gw_beres_active = ifelse(
            (max(half_π * Q_integral / max(gw_h_heat, ϵ), _zero) > Q0_threshold) &
            (gw_h_heat > h_heat_min),
            _one,
            _zero,
        )
    end

    # --- Diagnostics for source-shape & launched-spectrum ---
    gw_beres_source.detailed_diagnostics || return

    # Build the launched half-sine Q0·sin(π(z−z_bot)/h) natively, IN the column
    # where (Q0, z_bot, h) are mutually consistent, so the offline comparison to
    # Q_conv_ic is a single linear remap rather than a nonlinear reconstruction
    # from three independently-remapped 2D fields.
    @. gw_halfsine = ifelse(
        (ᶜz >= gw_zbot) & (ᶜz <= gw_zbot + gw_h_heat),
        gw_beres_active *
        gw_Q0 *
        sin(FT(π) * (ᶜz - gw_zbot) / max(gw_h_heat, eps(FT))),
        FT(0),
    )

    # Launched-spectrum summaries from the same per-column source state the
    # forcing kernel uses:
    # - total launched flux magnitude Σ|B0| (× a_cover deposition factor),
    # - the flux-weighted phase-speed centroid ⟨c⟩ = Σ c|B0| / Σ|B0|,
    # both in the zonal (gw_u_heat) direction. The launched spectrum is the same
    # for every horizontal wavenumber (the `ink` loop in the kernel), so one
    # evaluation captures it — no `ink` sum needed here.
    cgrid = _resolve_c_grid(p.non_orographic_gravity_wave, gw_ncval, FT)
    _compute_beres_launch_diagnostics!(
        gw_launch_flux,
        gw_c_centroid,
        gw_beres_active,
        gw_a_cover,
        gw_u_heat,
        gw_Q0,
        gw_h_heat,
        gw_N_source,
        gw_beres_source,
        cgrid,
        gw_ncval,
    )
end

function _compute_beres_launch_diagnostics!(
    gw_launch_flux,
    gw_c_centroid,
    gw_beres_active,
    gw_a_cover,
    gw_u_heat,
    gw_Q0,
    gw_h_heat,
    gw_N_source,
    beres,
    cgrid,
    ncv,
)
    FT = eltype(gw_launch_flux)
    flux_mag(active, u_src, Q0, h, N) =
        _beres_launch_summary(beres, active, cgrid, u_src, Q0, h, N, ncv)[1]
    centroid(active, u_src, Q0, h, N) = begin
        (s0, s1) =
            _beres_launch_summary(beres, active, cgrid, u_src, Q0, h, N, ncv)
        ifelse(s0 > eps(typeof(s0)), s1 / s0, zero(s0))
    end
    @. gw_launch_flux = ifelse(
        gw_beres_active > FT(0.5),
        gw_a_cover *
        flux_mag(gw_beres_active, gw_u_heat, gw_Q0, gw_h_heat, gw_N_source),
        FT(0),
    )
    @. gw_c_centroid = ifelse(
        gw_beres_active > FT(0.5),
        centroid(gw_beres_active, gw_u_heat, gw_Q0, gw_h_heat, gw_N_source),
        FT(0),
    )
    return nothing
end

"""
    non_orographic_gravity_wave_apply_tendency!(Yₜ, Y, p, t, ::Nothing)
    non_orographic_gravity_wave_apply_tendency!(Yₜ, Y, p, t, ::NonOrographicGravityWave)

Add the cached non-orographic gravity wave drag to the horizontal momentum tendency.

Mutates `Yₜ.c.uₕ`. The `::Nothing` method is a no-op.

This runs every integrator step, while the forcing itself is refreshed only on the
`dt_nogw` callback by `non_orographic_gravity_wave_compute_tendency!`, which also clamps
it to ±3e-3 m/s² and replaces any `NaN`/`Inf` by zero; between callbacks the same forcing
is reapplied.
"""
non_orographic_gravity_wave_apply_tendency!(Yₜ, Y, p, t, ::Nothing) = nothing

function non_orographic_gravity_wave_apply_tendency!(
    Yₜ,
    Y,
    p,
    t,
    ::NonOrographicGravityWave,
)
    (; uforcing, vforcing) = p.non_orographic_gravity_wave
    @. Yₜ.c.uₕ += Geometry.Covariant12Vector(Geometry.UVVector(uforcing, vforcing))
end

"""
    non_orographic_gravity_wave_forcing(ᶜu, ᶜv, ᶜbf, ᶜρ, ᶜz, ᶜlevel,
                                        source_level, damp_level, ᶜρ_source,
                                        ᶜu_source, ᶜv_source, uforcing,
                                        vforcing, gw_ncval, u_waveforcing,
                                        v_waveforcing, p)

Accumulate the gravity wave drag from every source and wavenumber band into the
forcings.

Adds the drag [m/s²] to `uforcing`/`vforcing` (callers zero them first),
overwrites `u_waveforcing`/`v_waveforcing`, and returns `nothing`. Called from
`non_orographic_gravity_wave_compute_tendency!`.

Per horizontal wavenumber band `ink` (`gw_nk` bands, one by default), a shared
column preparation pass (`NOGWColumnPrepSweep`) evaluates the reflection
frequency `ω_r` and breaking-threshold factors `fac` from adjacent levels `k`
and `k + 1`, using geometric extrapolation at the top for `ρ`
(`ρ_end²/ρ_end₋₁`), linear extrapolation for `z`, and a copy of the top level
for `N` (winds are extrapolated linearly inside the propagation sweep). The AD99
background source is marched upward for the zonal and meridional directions via
`waveforcing_column_accumulate!` and deposited by `postprocess_and_accumulate!`;
when a Beres source is configured, the same pair of calls runs for it. Both
sources share `_march_nogw_bin!` and differ only in the launch spectrum, launch
level, and intermittency factor.

Requires at least two vertical levels (`level_end >= 2`), throwing an
`ArgumentError` otherwise.

# Arguments

  - `ᶜu`, `ᶜv`: Physical horizontal wind components at cell centers [m/s].
  - `ᶜbf`: Buoyancy frequency `N` at cell centers [1/s].
  - `ᶜρ`, `ᶜz`, `ᶜlevel`: Density [kg/m³], height [m], and 1-based level
    index [-].
  - `source_level`, `damp_level`: AD99 launch and damping level indices [-].
  - `ᶜρ_source`, `ᶜu_source`, `ᶜv_source`: AD99 launch-level density and winds.
  - `gw_ncval`: `Val(nc)` with `nc` the number of phase-speed bins.
  - `p`: Cache; the NOGW cache supplies the source parameters and
    `p.scratch.ᶜtemp_scalar` through `ᶜtemp_scalar_3`, `ᶜtemp_scalar_6`, and
    `temp_field_level` are clobbered.
"""
function non_orographic_gravity_wave_forcing(
    ᶜu,
    ᶜv,
    ᶜbf,
    ᶜρ,
    ᶜz,
    ᶜlevel,
    source_level,
    damp_level,
    ᶜρ_source,
    ᶜu_source,
    ᶜv_source,
    uforcing,
    vforcing,
    gw_ncval::Val{nc},
    u_waveforcing,
    v_waveforcing,
    p,
) where {nc}
    p_nogw = p.non_orographic_gravity_wave
    (;
        gw_source_ampl,
        gw_Bw,
        gw_Bn,
        gw_cw,
        gw_cn,
        gw_flag,
        gw_c0,
        gw_nk,
        gw_temp_surface,
        gw_beres_source,
    ) = p_nogw

    FT = eltype(ᶜρ)
    c_grid = _resolve_c_grid(p_nogw, gw_ncval, FT)
    level_end = Spaces.nlevels(axes(ᶜρ))
    _check_min_levels(level_end)

    # Shared per-band column scratch for reflection frequency `ω_r` and breaking
    # factors `fac` (computed once per `ink` across both azimuths and sources).
    ᶜω_r = p.scratch.ᶜtemp_scalar
    ᶜfac_ad99 = p.scratch.ᶜtemp_scalar_2
    ᶜfac_beres = p.scratch.ᶜtemp_scalar_3

    # The kernel returns the flux each layer loses. It is turned into a drag by dividing by
    # the mean mass of the two cells on either side of the layer, `m = ρ·J/ΔA` (`ΔA`: the
    # area at the bottom of the column). Half of each cell lies inside the layer, so the drag
    # given to the two cells then adds up exactly to the flux the layer lost, on any grid.
    # `u_waveforcing` is not written until the kernel runs, so it serves as scratch here.
    ᶜlayer_ratio = p.scratch.ᶜtemp_scalar_6
    ᶜρJ_p1 = u_waveforcing
    ᶜJ = Fields.local_geometry_field(axes(ᶜρ)).J
    @. ᶜlayer_ratio = ᶜρ * ᶜJ
    field_shiftlevel_up!(ᶜlayer_ratio, ᶜρJ_p1, FT(0))
    @. ᶜlayer_ratio = 2 / (ᶜlayer_ratio + ᶜρJ_p1)
    ᶠspace = Spaces.face_space(axes(ᶜρ))
    Fields.field_values(gw_temp_surface) .=
        Fields.field_values(
            Fields.level(Fields.local_geometry_field(ᶠspace).J, half),
        ) ./ Fields.field_values(Fields.level(Fields.Δz_field(ᶠspace), half))
    DataLayouts.foreach_column(ᶜlayer_ratio, gw_temp_surface) do ᶜratio, ΔA_bottom
        @inline
        @. ᶜratio *= ΔA_bottom
    end

    # The escaped flux is spread over the damping layer as a uniform acceleration, so it is
    # divided by the layer's mass `M_R`, measured as in the column integrals.
    gw_deposit_scale = p.scratch.temp_field_level
    ᶜmasked_ρ = @. lazy(ifelse(ᶜlevel >= damp_level, ᶜρ, FT(0)))
    Operators.column_integral_definite!(gw_deposit_scale, ᶜmasked_ρ)
    Fields.field_values(gw_deposit_scale) .=
        inv.(Fields.field_values(gw_deposit_scale))

    ad99_fields_common = (;
        ρ_source = _field_or_empty(ᶜρ_source),
        source_level = _field_or_empty(source_level),
        Bw = _field_or_empty(gw_Bw),
        Bn = _field_or_empty(gw_Bn),
        cw = _field_or_empty(gw_cw),
        cn = _field_or_empty(gw_cn),
        flag = _field_or_empty(gw_flag),
        source_ampl = _field_or_empty(gw_source_ampl),
    )
    ad99_scalars = (;
        ρ_source = _scalar_or_nothing(ᶜρ_source, FT),
        source_level = _level_scalar_or_nothing(source_level),
        Bw = _scalar_or_nothing(gw_Bw, FT),
        Bn = _scalar_or_nothing(gw_Bn, FT),
        cw = _scalar_or_nothing(gw_cw, FT),
        cn = _scalar_or_nothing(gw_cn, FT),
        flag = _scalar_or_nothing(gw_flag, FT),
        source_ampl = _scalar_or_nothing(gw_source_ampl, FT),
    )
    ad99_src_u = (; u_source = Fields.field_values(ᶜu_source), ad99_fields_common...)
    ad99_src_v = (; u_source = Fields.field_values(ᶜv_source), ad99_fields_common...)

    for ink in 1:gw_nk
        kwv = 2 * FT(π) / (30 * FT(10)^ink * 1000)

        _launch_nogw_prep!(
            ᶜω_r,
            ᶜfac_ad99,
            ᶜfac_beres,
            ᶜρ,
            ᶜz,
            ᶜbf,
            ᶜρ_source,
            kwv,
            level_end,
            gw_beres_source,
            p_nogw,
        )

        # --- AD99 background source (always active) ---
        waveforcing_column_accumulate!(
            u_waveforcing,
            ᶜu,
            ᶜω_r,
            ᶜfac_ad99,
            ad99_src_u,
            ad99_scalars,
            c_grid,
            FT(gw_c0),
            kwv,
            gw_nk,
            level_end,
            gw_ncval,
        )
        waveforcing_column_accumulate!(
            v_waveforcing,
            ᶜv,
            ᶜω_r,
            ᶜfac_ad99,
            ad99_src_v,
            ad99_scalars,
            c_grid,
            FT(gw_c0),
            kwv,
            gw_nk,
            level_end,
            gw_ncval,
        )
        postprocess_and_accumulate!(
            uforcing, vforcing, u_waveforcing, v_waveforcing,
            damp_level, ᶜlevel, level_end, gw_deposit_scale,
            ᶜlayer_ratio,
        )

        # --- Beres convective source (when configured) ---
        _launch_beres_waveforcing!(
            uforcing,
            vforcing,
            u_waveforcing,
            v_waveforcing,
            ᶜu,
            ᶜv,
            ᶜω_r,
            ᶜfac_beres,
            damp_level,
            ᶜlevel,
            level_end,
            gw_deposit_scale,
            ᶜlayer_ratio,
            c_grid,
            kwv,
            gw_nk,
            gw_ncval,
            gw_beres_source,
            p_nogw,
        )
    end
    return nothing
end

"""
    postprocess_and_accumulate!(uforcing, vforcing, u_waveforcing, v_waveforcing,
                                damp_level, ᶜlevel, level_end, deposit_scale,
                                ᶜlayer_ratio)

Redistribute the escaped flux of one source and add its drag to the forcing fields.

Mutates `uforcing`/`vforcing`, which are incremented, in one column loop. Called once per
wavenumber band and source from `non_orographic_gravity_wave_forcing`, after the pair of
`waveforcing_column_accumulate!` calls that set `u_waveforcing`/`v_waveforcing`.

The top level of the half-level flux left by the upward march holds the momentum flux that
escaped through the model top. The rest, the flux each layer gives up, is multiplied by
`ᶜlayer_ratio` (set in `non_orographic_gravity_wave_forcing`) and moved to full levels by
averaging adjacent half-levels, `½(X[k-1/2] + X[k+1/2])`, with zero below the bottom level
and at the top level. The escaped flux is spread over the levels at and above `damp_level` by
`gw_deposit`, scaled by the per-column `deposit_scale`. The drag from waves breaking
inside the column and the redistributed escaped flux each conserve momentum exactly; the
*Non-orographic Gravity Waves* docs page explains why. On a sphere
`damp_level` is a field of level indices; single-column tests pass one level index.
"""
function postprocess_and_accumulate!(
    uforcing, vforcing, u_waveforcing, v_waveforcing,
    damp_level, ᶜlevel, level_end, deposit_scale, ᶜlayer_ratio,
)
    FT = eltype(uforcing)
    # The drag at the half level below each full level, zero below the bottom level
    ᶠbelow = Operators.BottomBiasedC2F(; bottom = Operators.SetValue(FT(0)))
    ᶜbelow = Operators.BottomBiasedF2C()
    (_zero, _half, top_level) = (FT(0), FT(0.5), FT(level_end))
    # A level index is captured by the loop, while a field of them is a loop argument.
    (damp_level_fields, damp_level_index) =
        damp_level isa Fields.Field ? ((damp_level,), nothing) : ((), damp_level)
    DataLayouts.foreach_column(
        uforcing, vforcing, u_waveforcing, v_waveforcing, ᶜlevel, deposit_scale,
        ᶜlayer_ratio, damp_level_fields,
    ) do ᶜuforcing, ᶜvforcing, ᶜu_waveforcing, ᶜv_waveforcing, ᶜlevel,
    ᶜdeposit_scale, ᶜlayer_ratio, damp_level_fields
        @inline
        ᶜdamp_level =
            isnothing(damp_level_index) ? damp_level_fields[1] : damp_level_index
        unrolled_foreach((
            (ᶜuforcing, ᶜu_waveforcing),
            (ᶜvforcing, ᶜv_waveforcing),
        )) do (ᶜforcing, ᶜwaveforcing)
            @inline
            # The momentum flux that escaped through the model top
            ᶜescaped_flux = Fields.level(ᶜwaveforcing, level_end)
            # The flux each layer loses, divided by the mean mass of the two cells it spans
            ᶜlayer_drag = @. lazy(ᶜwaveforcing * ᶜlayer_ratio)
            @. ᶜforcing += gw_deposit(
                ᶜescaped_flux,
                _half * (
                    ifelse(ᶜlevel == top_level, _zero, ᶜlayer_drag) +
                    ᶜbelow(ᶠbelow(ᶜlayer_drag))
                ),
                ᶜdamp_level,
                ᶜlevel,
                ᶜdeposit_scale,
            )
        end
    end
end

"""
    _beres_launch_summary(beres, active, c, u_heat, Q0, h, N, gw_ncval) -> (s0, s1)

Summarize the launched Beres spectrum of one column into two scalars.

Returns the total launched flux magnitude `s0 = Σₙ |B₀(cₙ)|` and the phase-speed first
moment `s1 = Σₙ cₙ·|B₀(cₙ)|`, whose ratio `s1/s0` is the flux-weighted spectral centroid
`⟨c⟩` [m/s]. The launched Beres spectrum does not depend on the horizontal wavenumber band
(the `ink` loop of the kernel), only on phase speed, so this single evaluation captures the
whole launched spectrum.

Called from `compute_beres_convective_heating!` to fill the `gw_launch_flux` and
`gw_c_centroid` diagnostics.
"""
@inline function _beres_launch_summary(
    beres::BeresSourceParams,
    active,
    c,
    u_heat,
    Q0,
    h,
    N,
    gw_ncval::Val{nc},
) where {nc}
    FT1 = typeof(Q0)
    if !(active > FT1(0.5))
        return (zero(FT1), zero(FT1))
    end
    bc = _beres_column_constants(c, u_heat, Q0, h, N, beres, gw_ncval)
    s0 = zero(FT1)
    s1 = zero(FT1)
    @inbounds for n in 1:nc
        c_n = c[n]
        b = abs(_beres_spectrum_bin(c_n, n, u_heat, h, N, bc))
        s0 += b
        s1 += c_n * b
    end
    return (s0, s1)
end

@inline _field_or_empty(x::Fields.Field) = Fields.field_values(x)
@inline _field_or_empty(_) = ()

@inline _scalar_or_nothing(::Fields.Field, ::Type) = nothing
@inline _scalar_or_nothing(x, ::Type{FT}) where {FT} = FT(x)

@inline _level_scalar_or_nothing(::Fields.Field) = nothing
@inline _level_scalar_or_nothing(x) = x

@inline _col_scalar(col_val, ::Nothing) = @inbounds col_val[]
@inline _col_scalar(_, s) = s

"""
    UniformPhaseSpeeds{nc, FT}

Compact `isbits` representation of a uniform `nc`-bin phase-speed grid whose
entries are computed on the fly as `c[n] = FT(n - 1) * dc - cmax`.
"""
struct UniformPhaseSpeeds{nc, FT}
    cmax::FT
    dc::FT
end

@inline Base.length(::UniformPhaseSpeeds{nc}) where {nc} = nc
@inline Base.getindex(g::UniformPhaseSpeeds{nc, FT}, n::Int) where {nc, FT} =
    FT(n - 1) * g.dc - g.cmax

@inline _as_c_tuple(c::NTuple{nc, FT}, ::Val{nc}, ::Type{FT}) where {nc, FT} = c
@inline _as_c_tuple(c, ::Val{nc}, ::Type{FT}) where {nc, FT} =
    ntuple(i -> FT(c[i]), Val(nc))

"""
    _try_uniform_phase_speeds(c, cmax::FT, dc::FT, ::Val{nc})

Return `UniformPhaseSpeeds{nc, FT}(cmax, dc)` when every bin `n in 1:nc`
matches `FT(c[n])` bitwise (`===`), or `nothing` otherwise.
"""
@inline function _try_uniform_phase_speeds(
    c,
    cmax::FT,
    dc::FT,
    ::Val{nc},
) where {nc, FT}
    g = UniformPhaseSpeeds{nc, FT}(cmax, dc)
    @inbounds for n in 1:nc
        g[n] === FT(c[n]) || return nothing
    end
    return g
end

"""
    _as_c_grid(c, p_nogw, ::Val{nc}, ::Type{FT})

Convert phase-speed grid `c` into `UniformPhaseSpeeds{nc, FT}` when its bins
match a uniform grid bitwise (checking `(p_nogw.gw_cmax, p_nogw.gw_dc)` first
when present, then inferring `(cmax, dc)` from the endpoints), or an
`NTuple{nc, FT}` otherwise.
"""
@inline function _as_c_grid(c, p_nogw, ::Val{nc}, ::Type{FT}) where {nc, FT}
    if nc >= 2
        if hasproperty(p_nogw, :gw_cmax) && hasproperty(p_nogw, :gw_dc)
            g = _try_uniform_phase_speeds(
                c,
                FT(p_nogw.gw_cmax),
                FT(p_nogw.gw_dc),
                Val(nc),
            )
            !isnothing(g) && return g
        end
        cmax = -FT(c[1])
        dc = (FT(c[nc]) - FT(c[1])) / FT(nc - 1)
        g = _try_uniform_phase_speeds(c, cmax, dc, Val(nc))
        !isnothing(g) && return g
    end
    return _as_c_tuple(c, Val(nc), FT)
end

"""
    _resolve_c_grid(p_nogw, ::Val{nc}, ::Type{FT})

Return the pre-resolved phase-speed grid `p_nogw.gw_c_grid` when present on
the cache, falling back to `_as_c_grid` for custom caches that supply only
`gw_c`.
"""
@inline function _resolve_c_grid(p_nogw, ::Val{nc}, ::Type{FT}) where {nc, FT}
    if hasproperty(p_nogw, :gw_c_grid)
        return p_nogw.gw_c_grid
    end
    return _as_c_grid(p_nogw.gw_c, p_nogw, Val(nc), FT)
end

@inline function _check_min_levels(level_end::Int)
    level_end >= 2 || throw(
        ArgumentError(
            "NOGW column sweeps require at least 2 vertical levels, " *
            "got level_end = $level_end",
        ),
    )
    return nothing
end

# Convert a launch-level index (integer or float) to the first integer level k
# in 1:nz with FT(k) >= source_level_eff; NaN and values above nz return nz + 1
# (no launch).
@inline _nogw_k_start(source_level_eff::Integer, nz::Int) =
    max(1, Int(source_level_eff))
@inline function _nogw_k_start(
    source_level_eff::FT,
    nz::Int,
) where {FT <: AbstractFloat}
    if !(source_level_eff <= FT(nz))
        return nz + 1
    elseif source_level_eff <= one(FT)
        return 1
    else
        return unsafe_trunc(Int, ceil(source_level_eff))
    end
end

"""
    NOGWColumnPrepSweep{HasBeres, FT, R1} <: ColumnSweep

Column sweep that precomputes the per-level reflection frequency `ω_r` and
breaking-threshold factors `fac` for one horizontal wavenumber `kwv` from
adjacent levels `k` and `k + 1` with top-level extrapolation.
"""
struct NOGWColumnPrepSweep{HasBeres, FT, R1} <: ColumnSweep
    kwv::FT
    nz::Int
    ρ_src_ad99_s::R1
end

@inline function (sw::NOGWColumnPrepSweep{HasBeres, FT})(
    out,
    cols,
    src,
) where {HasBeres, FT}
    nz = sw.nz
    kwv = sw.kwv
    k2 = kwv * kwv
    ρ_col = cols.ρ
    z_col = cols.z
    bf_col = cols.bf
    ω_r_col = out.ω_r
    fac_ad99_col = out.fac_ad99
    ρ_src_ad99 = _col_scalar(src.ρ_src_ad99, sw.ρ_src_ad99_s)
    beres_is_active =
        HasBeres ? (@inbounds src.beres_active[] > FT(0.5)) : false
    ρ_src_beres = HasBeres ? (@inbounds src.ρ_src_beres[]) : zero(FT)
    @inbounds begin
        ρ_k = ρ_col[1]
        z_k = z_col[1]
        for k in 1:nz
            if k < nz
                ρ_kp1 = ρ_col[k + 1]
                z_kp1 = z_col[k + 1]
                bf_kp1 = bf_col[k + 1]
            else
                ρ_nzm1 = ρ_col[nz - 1]
                z_nzm1 = z_col[nz - 1]
                ρ_kp1 = (ρ_k * ρ_k) / ρ_nzm1
                z_kp1 = FT(2) * z_k - z_nzm1
                bf_kp1 = bf_col[nz]
            end
            Hb = (z_kp1 - z_k) / log(ρ_k / ρ_kp1)
            alp2 = FT(0.25) / (Hb * Hb)
            ω_r_col[k] = sqrt((bf_kp1 * bf_kp1 * k2) / (k2 + alp2))
            fac_ad99_col[k] = FT(0.5) * (ρ_kp1 / ρ_src_ad99) * kwv / bf_kp1
            if HasBeres && beres_is_active
                out.fac_beres[k] =
                    FT(0.5) * (ρ_kp1 / ρ_src_beres) * kwv / bf_kp1
            end
            ρ_k = ρ_kp1
            z_k = z_kp1
        end
    end
end

@inline _beres_prep_out(::Nothing, _) = ()
@inline _beres_prep_out(::BeresSourceParams, ᶜfac_beres) =
    Fields.field_values(ᶜfac_beres)

@inline _beres_prep_src(::Nothing, _) = (; ρ_src_beres = (), beres_active = ())
@inline _beres_prep_src(::BeresSourceParams, p_nogw) = (;
    ρ_src_beres = Fields.field_values(p_nogw.beres_source_ρ_z_u_v_level.:1),
    beres_active = Fields.field_values(p_nogw.gw_beres_active),
)

"""
    _launch_nogw_prep!(ᶜω_r, ᶜfac_ad99, ᶜfac_beres, ᶜρ, ᶜz, ᶜbf, ᶜρ_source,
                       kwv, level_end, beres_source, p_nogw)

Launch `NOGWColumnPrepSweep` over columns to populate `ᶜω_r`, `ᶜfac_ad99`, and
(when `beres_source isa BeresSourceParams`) `ᶜfac_beres` for wavenumber `kwv`.
"""
# `where {FT}` binds `kwv` and the sweep struct to one float type so Float32
# kernels cannot silently promote scalars to Float64.
function _launch_nogw_prep!(
    ᶜω_r,
    ᶜfac_ad99,
    ᶜfac_beres,
    ᶜρ,
    ᶜz,
    ᶜbf,
    ᶜρ_source,
    kwv::FT,
    level_end::Int,
    beres_source,
    p_nogw,
) where {FT}
    _check_min_levels(level_end)
    has_beres = beres_source isa BeresSourceParams
    ρ_src_s = _scalar_or_nothing(ᶜρ_source, FT)
    sw = NOGWColumnPrepSweep{has_beres, FT, typeof(ρ_src_s)}(
        kwv,
        level_end,
        ρ_src_s,
    )
    out = (;
        ω_r = Fields.field_values(ᶜω_r),
        fac_ad99 = Fields.field_values(ᶜfac_ad99),
        fac_beres = _beres_prep_out(beres_source, ᶜfac_beres),
    )
    cols = (;
        ρ = Fields.field_values(ᶜρ),
        z = Fields.field_values(ᶜz),
        bf = Fields.field_values(ᶜbf),
    )
    src = (;
        ρ_src_ad99 = _field_or_empty(ᶜρ_source),
        _beres_prep_src(beres_source, p_nogw)...,
    )
    DataLayouts.foreach_column(sw, out, cols, src; shmem = Val(:none))
    return nothing
end

# March one phase-speed bin `c_n` with launch flux `B0_n` upward from `k_start`
# to `nz`, depositing `B0_n` into `wf_col[k]` at its critical, breaking, or top
# escape level, or dropping it without deposit on total internal reflection.
# `where {FT}` binds scalar inputs to one float type as a Float64-promotion
# guard. Data-dependent `break` exits stop tracing a bin once it absorbs,
# reflects, or breaks, avoiding wasted upper-column reads.
@inline function _march_nogw_bin!(
    wf_col,
    u_col,
    ω_r_col,
    fac_col,
    u_top_extrap::FT,
    u_source_eff::FT,
    c_n::FT,
    B0_n::FT,
    kwv::FT,
    k_start::Int,
    nz::Int,
) where {FT}
    c_hat0 = c_n - u_source_eff
    @inbounds for k in k_start:nz
        u_kp1 = k < nz ? u_col[k + 1] : u_top_extrap
        c_hat = c_n - u_kp1
        # The phase speed matches the wind at this level: this is the wave's
        # critical level, so it is absorbed in the layer below and deposits its
        # flux there, like the sign-change test below (which is skipped here
        # because the reflection test needs `c_hat ≠ 0`).
        if c_hat == zero(FT)
            wf_col[k] += B0_n
            break
        else
            # Criterion for total internal reflection: wave is removed without
            # depositing flux.
            test = abs(c_hat) * kwv - ω_r_col[k]
            if test >= zero(FT)
                break
            else
                if k == nz
                    # All momentum flux escaping across the model top is stored
                    # at the top level so `gw_deposit` conserves momentum.
                    wf_col[k] += B0_n
                    break
                else
                    # Check saturation breaking (`Foc >= 0`) or sign change of
                    # intrinsic phase speed (`c_hat0 * c_hat <= 0`).
                    Foc = B0_n / (c_hat)^3 - fac_col[k]
                    if Foc >= zero(FT) || (c_hat0 * c_hat <= zero(FT))
                        wf_col[k] += B0_n
                        break
                    end
                end
            end
        end
    end
end

"""
    NOGWAD99WaveforcingSweep{nc, FT, C, ...} <: ColumnSweep

Column sweep that marches the AD99 non-orographic gravity wave spectrum upward
one phase-speed bin at a time (`n = 1:nc`, `k = k_start:nz`); deposits into
each level accumulate in ascending `n`.
"""
struct NOGWAD99WaveforcingSweep{nc, FT, C, RS, SL, BW, BN, CW, CN, FL, SA} <:
       ColumnSweep
    c::C
    c0::FT
    kwv::FT
    nk::Int
    nz::Int
    ρ_source_s::RS
    source_level_s::SL
    Bw_s::BW
    Bn_s::BN
    cw_s::CW
    cn_s::CN
    flag_s::FL
    source_ampl_s::SA
end

@inline function (sw::NOGWAD99WaveforcingSweep{nc, FT})(
    wf_col,
    u_col,
    ω_r_col,
    fac_col,
    src,
) where {nc, FT}
    nz = sw.nz
    @inbounds for k in 1:nz
        wf_col[k] = zero(FT)
    end
    source_level_eff = _col_scalar(src.source_level, sw.source_level_s)
    k_start = _nogw_k_start(source_level_eff, nz)
    if k_start <= nz
        u_source_eff = @inbounds src.u_source[]
        ρ_source_eff = _col_scalar(src.ρ_source, sw.ρ_source_s)
        Bw = _col_scalar(src.Bw, sw.Bw_s)
        Bn = _col_scalar(src.Bn, sw.Bn_s)
        cw = _col_scalar(src.cw, sw.cw_s)
        cn = _col_scalar(src.cn, sw.cn_s)
        flag = _col_scalar(src.flag, sw.flag_s)
        source_ampl = _col_scalar(src.source_ampl, sw.source_ampl_s)
        u_top_extrap = @inbounds FT(2) * u_col[nz] - u_col[nz - 1]

        Bsum = zero(FT)
        @inbounds for n in 1:nc
            c_n = sw.c[n]
            B0_n = _ad99_spectrum_bin(
                c_n,
                u_source_eff,
                Bw,
                Bn,
                cw,
                cn,
                sw.c0,
                flag,
            )
            Bsum += abs(B0_n)
            # Skip zero-amplitude bins to avoid marching empty bins upward.
            B0_n == zero(FT) && continue
            _march_nogw_bin!(
                wf_col,
                u_col,
                ω_r_col,
                fac_col,
                u_top_extrap,
                u_source_eff,
                c_n,
                B0_n,
                sw.kwv,
                k_start,
                nz,
            )
        end

        intermittency = calc_intermitency(ρ_source_eff, source_ampl, sw.nk, Bsum)
        @inbounds for k in k_start:nz
            wf_col[k] = (ρ_source_eff * wf_col[k]) * intermittency
        end
    end
end

"""
    NOGWBeresWaveforcingSweep{nc, FT, C, BS} <: ColumnSweep

Column sweep that marches the Beres convective gravity wave spectrum upward one
phase-speed bin at a time (`n = 1:nc`, `k = k_start:nz`). Non-convecting
columns (`!(beres_active > 0.5)`) zero `wf_col` and return.
"""
struct NOGWBeresWaveforcingSweep{nc, FT, C, BS} <: ColumnSweep
    c::C
    beres_source::BS
    kwv::FT
    nk::Int
    nz::Int
end

@inline function (sw::NOGWBeresWaveforcingSweep{nc, FT})(
    wf_col,
    u_col,
    ω_r_col,
    fac_col,
    src,
) where {nc, FT}
    nz = sw.nz
    @inbounds for k in 1:nz
        wf_col[k] = zero(FT)
    end
    beres_active = @inbounds src.beres_active[]
    ρ_source_eff = @inbounds src.ρ_source[]
    # Skip non-convecting columns, and columns with no launch level
    if !(beres_active > FT(0.5)) || !(ρ_source_eff > zero(FT))
        return
    end
    source_level_eff = @inbounds src.source_level[]
    k_start = _nogw_k_start(source_level_eff, nz)
    if k_start <= nz
        Q0 = @inbounds src.Q0[]
        h = @inbounds src.h_heat[]
        u_heat = @inbounds src.u_heat[]
        N_source = @inbounds src.N_source[]
        u_source_eff = @inbounds src.u_source[]
        a_cover = @inbounds src.a_cover[]
        u_top_extrap = @inbounds FT(2) * u_col[nz] - u_col[nz - 1]

        bc = _beres_column_constants(
            sw.c,
            u_heat,
            Q0,
            h,
            N_source,
            sw.beres_source,
            Val(nc),
        )
        @inbounds for n in 1:nc
            c_n = sw.c[n]
            B0_n = _beres_spectrum_bin(c_n, n, u_heat, h, N_source, bc)
            # Skip zero-amplitude bins to avoid marching empty bins upward.
            B0_n == zero(FT) && continue
            _march_nogw_bin!(
                wf_col,
                u_col,
                ω_r_col,
                fac_col,
                u_top_extrap,
                u_source_eff,
                c_n,
                B0_n,
                sw.kwv,
                k_start,
                nz,
            )
        end

        intermittency = a_cover / (ρ_source_eff * FT(sw.nk))
        @inbounds for k in k_start:nz
            wf_col[k] = (ρ_source_eff * wf_col[k]) * intermittency
        end
    end
end

"""
    waveforcing_column_accumulate!(waveforcing, ᶜu, ᶜω_r, ᶜfac, src_fields,
                                   src_scalars, c, c0, kwv, nk, level_end,
                                   gw_ncval)
    waveforcing_column_accumulate!(waveforcing, ᶜu, ᶜω_r, ᶜfac, src_fields,
                                   c, beres_source, kwv, nk, level_end,
                                   gw_ncval)

March one source spectrum up each column and write the momentum flux each layer
gives up.

Mutates `waveforcing` [Pa]; the return value is unused. Each phase-speed bin
`c[n]` (`n = 1:nc`) is evaluated as a scalar `B₀(cₙ)` and marched upward from
`k_start` (first level `k ≥ source_level`) to `level_end` via
`_march_nogw_bin!`, testing at each level in order:

 1. Critical level, `ĉ = c[n] - u = 0`.
 2. Total internal reflection, `|ĉ|·k ≥ ω_r` with
    `ω_r² = N²k²/(k² + 1/(4Hb²))` and `Hb` the local density scale height.
 3. Breaking, `B₀[n]/ĉ³ ≥ ½(ρ_{k+1}/ρ_source)·k/N`, or a sign change of `ĉ`
    relative to its launch-level value (critical-level absorption).

A bin removed by test 1 or 3 adds its `B₀[n]` to `waveforcing[k]` in ascending
`n` order; a reflected bin (test 2) is removed without depositing flux, which
is the only way the kernel discards launched flux. At the top level every
surviving bin is deposited there, so the flux escaping the model top is
available to `gw_deposit`.

No test is applied at the launch level itself: the first test uses the level
above it, so a bin already unstable at launch deposits into the layer between
the launch level and the next level. This departs from [alexander1999](@cite),
whose Eq. (22) removes such waves from the launch spectrum; the
*Non-orographic Gravity Waves* page gives the reasons.

The flux each layer gives up is `ρ_source·waveforcing[k]·ε`, zero below the
launch level, where the intermittency `ε` is `calc_intermitency` for AD99 and
the convective coverage `a_cover/(ρ_source·nk)` for Beres. Inactive Beres
columns (`!(beres_active > 0.5)`) zero `waveforcing` and exit before evaluating
the spectrum.

# Arguments

  - `waveforcing`: Output 3D center field overwritten with per-layer flux [Pa].
  - `ᶜu`: Physical horizontal wind component along this azimuth [m/s].
  - `ᶜω_r`: Precomputed reflection frequency `ω_r` [1/s].
  - `ᶜfac`: Precomputed breaking-threshold factor `fac` [s/m²].
  - `src_fields`: `NamedTuple` of 2D field data layouts (or `()` where the
    matching `src_scalars` entry gives a uniform scalar). For AD99, `u_source`
    is a 2D field data layout and every other key pairs with `src_scalars`; for
    Beres, every key (`u_heat`, `u_source`, `beres_active`, `Q0`, `h_heat`,
    `N_source`, `source_level`, `ρ_source`, `a_cover`) is a 2D field data
    layout.
  - `src_scalars`: AD99 `NamedTuple` pairing each optional source parameter
    with `nothing` (read from `src_fields`) or a uniform scalar.
  - `c`: Phase-speed grid (`UniformPhaseSpeeds{nc, FT}` or `NTuple{nc, FT}`)
    [m/s].
  - `c0`, `beres_source`: AD99 peak phase speed [m/s] or `BeresSourceParams`.
  - `kwv`: Horizontal wavenumber [1/m].
  - `nk`: Number of horizontal wavenumber bands [-].
  - `level_end`: Number of vertical levels (`>= 2`; throws `ArgumentError`
    otherwise).
  - `gw_ncval`: `Val(nc)` with `nc` the number of phase-speed bins.

Described in [alexander1999](@cite) and [beres2004](@cite); see the
*Non-orographic Gravity Waves* page.
"""
# `where {FT}` binds scalar inputs to one float type as a Float64-promotion
# guard in Float32 kernels.
function waveforcing_column_accumulate!(
    waveforcing,
    ᶜu,
    ᶜω_r,
    ᶜfac,
    src_fields,
    src_scalars,
    c::C,
    c0::FT,
    kwv::FT,
    nk::Int,
    level_end::Int,
    ::Val{nc},
) where {nc, FT, C}
    _check_min_levels(level_end)
    sw = NOGWAD99WaveforcingSweep{
        nc,
        FT,
        C,
        typeof(src_scalars.ρ_source),
        typeof(src_scalars.source_level),
        typeof(src_scalars.Bw),
        typeof(src_scalars.Bn),
        typeof(src_scalars.cw),
        typeof(src_scalars.cn),
        typeof(src_scalars.flag),
        typeof(src_scalars.source_ampl),
    }(
        c,
        c0,
        kwv,
        nk,
        level_end,
        src_scalars.ρ_source,
        src_scalars.source_level,
        src_scalars.Bw,
        src_scalars.Bn,
        src_scalars.cw,
        src_scalars.cn,
        src_scalars.flag,
        src_scalars.source_ampl,
    )
    DataLayouts.foreach_column(
        sw,
        Fields.field_values(waveforcing),
        Fields.field_values(ᶜu),
        Fields.field_values(ᶜω_r),
        Fields.field_values(ᶜfac),
        src_fields;
        shmem = Val(:none),
    )
    return nothing
end

# `where {FT}` binds `kwv` and the sweep struct to one float type as a
# Float64-promotion guard in Float32 kernels.
function waveforcing_column_accumulate!(
    waveforcing,
    ᶜu,
    ᶜω_r,
    ᶜfac,
    src_fields,
    c::C,
    beres_source::BeresSourceParams,
    kwv::FT,
    nk::Int,
    level_end::Int,
    ::Val{nc},
) where {nc, FT, C}
    _check_min_levels(level_end)
    sw = NOGWBeresWaveforcingSweep{nc, FT, C, typeof(beres_source)}(
        c,
        beres_source,
        kwv,
        nk,
        level_end,
    )
    DataLayouts.foreach_column(
        sw,
        Fields.field_values(waveforcing),
        Fields.field_values(ᶜu),
        Fields.field_values(ᶜω_r),
        Fields.field_values(ᶜfac),
        src_fields;
        shmem = Val(:none),
    )
    return nothing
end

"""
    _launch_beres_waveforcing!(uforcing, vforcing, u_waveforcing, v_waveforcing,
                               ᶜu, ᶜv, ᶜω_r, ᶜfac_beres, damp_level, ᶜlevel,
                               level_end, gw_deposit_scale, ᶜlayer_ratio,
                               c_grid, kwv, gw_nk, gw_ncval, beres_source,
                               p_nogw)

Run the zonal and meridional Beres waveforcing sweeps and accumulate their drag
into `uforcing` and `vforcing` via `postprocess_and_accumulate!`. The
`::Nothing` method is a no-op.
"""
_launch_beres_waveforcing!(
    uforcing,
    vforcing,
    u_waveforcing,
    v_waveforcing,
    ᶜu,
    ᶜv,
    ᶜω_r,
    ᶜfac_beres,
    damp_level,
    ᶜlevel,
    level_end,
    gw_deposit_scale,
    ᶜlayer_ratio,
    c_grid,
    kwv,
    gw_nk,
    gw_ncval,
    ::Nothing,
    p_nogw,
) = nothing

function _launch_beres_waveforcing!(
    uforcing,
    vforcing,
    u_waveforcing,
    v_waveforcing,
    ᶜu,
    ᶜv,
    ᶜω_r,
    ᶜfac_beres,
    damp_level,
    ᶜlevel,
    level_end,
    gw_deposit_scale,
    ᶜlayer_ratio,
    c_grid,
    kwv,
    gw_nk,
    gw_ncval,
    beres_source::BeresSourceParams,
    p_nogw,
)
    (;
        gw_beres_active,
        gw_Q0,
        gw_h_heat,
        gw_u_heat,
        gw_v_heat,
        gw_N_source,
        gw_a_cover,
        beres_source_ρ_z_u_v_level,
    ) = p_nogw
    beres_common = (;
        beres_active = Fields.field_values(gw_beres_active),
        Q0 = Fields.field_values(gw_Q0),
        h_heat = Fields.field_values(gw_h_heat),
        N_source = Fields.field_values(gw_N_source),
        source_level = Fields.field_values(beres_source_ρ_z_u_v_level.:5),
        ρ_source = Fields.field_values(beres_source_ρ_z_u_v_level.:1),
        a_cover = Fields.field_values(gw_a_cover),
    )
    beres_src_u = (;
        u_heat = Fields.field_values(gw_u_heat),
        u_source = Fields.field_values(beres_source_ρ_z_u_v_level.:3),
        beres_common...,
    )
    beres_src_v = (;
        u_heat = Fields.field_values(gw_v_heat),
        u_source = Fields.field_values(beres_source_ρ_z_u_v_level.:4),
        beres_common...,
    )
    waveforcing_column_accumulate!(
        u_waveforcing,
        ᶜu,
        ᶜω_r,
        ᶜfac_beres,
        beres_src_u,
        c_grid,
        beres_source,
        kwv,
        gw_nk,
        level_end,
        gw_ncval,
    )
    waveforcing_column_accumulate!(
        v_waveforcing,
        ᶜv,
        ᶜω_r,
        ᶜfac_beres,
        beres_src_v,
        c_grid,
        beres_source,
        kwv,
        gw_nk,
        level_end,
        gw_ncval,
    )
    postprocess_and_accumulate!(
        uforcing,
        vforcing,
        u_waveforcing,
        v_waveforcing,
        damp_level,
        ᶜlevel,
        level_end,
        gw_deposit_scale,
        ᶜlayer_ratio,
    )
    return nothing
end

"""
    calc_intermitency(ρ_source_level, source_ampl, nk, Bsum)

Return the AD99 wave intermittency factor `ε = F_S0/(ρ₀·nk·Σ|B₀|)` [-].

The launched spectrum is the flux of a wave train that is present only a fraction of the
time; `ε` rescales it so the long-term mean flux matches the prescribed, latitude-dependent
source amplitude `source_ampl` [kg/m/s²]. Assumes a constant phase-speed spacing `Δc`, so
the spacing cancels between `source_ampl` and `Bsum` and does not appear here.

Called from `NOGWAD99WaveforcingSweep`; the Beres sweep uses the convective
coverage.
"""
function calc_intermitency(ρ_source_level, source_ampl, nk, Bsum)
    return (source_ampl / ρ_source_level / nk) / Bsum
end

"""
    NOGW_MIN_DAMP_CELLS

Number of top cells the non-orographic gravity-wave damping layer always spans [-].

The damping layer receives the momentum flux that escapes through the model top. On a
sphere it starts at the lowest level above `nogw_damp_pressure`; when fewer than
`NOGW_MIN_DAMP_CELLS` levels lie above that pressure (a model top near or below it), it
would otherwise shrink to one or two top cells, which then take all the escaped flux.
"""
const NOGW_MIN_DAMP_CELLS = 3

# Whether the damping layer has been checked for fewer than `NOGW_MIN_DAMP_CELLS` levels
# above `nogw_damp_pressure`. Reset when the NOGW cache is built, so each run checks once.
const NOGW_DAMP_LAYER_CHECKED = Ref(false)

"""
    highest_damp_level(nlevels)

Return the highest level index at which the damping layer may start, so that it spans at
least `NOGW_MIN_DAMP_CELLS` top cells of a column with `nlevels` levels.
"""
highest_damp_level(nlevels) = nlevels - NOGW_MIN_DAMP_CELLS + 1

"""
    gw_deposit(wave_forcing_top, wave_forcing, damp_level, level, deposit_scale)

Add the momentum flux that escaped through the model top back into the sponge layer.

Returns `wave_forcing` unchanged below `damp_level`, and
`wave_forcing + wave_forcing_top * deposit_scale` at and above it, so the escaped flux
is deposited as a uniform acceleration over the damping layer and column momentum is
conserved. Applied pointwise by `postprocess_and_accumulate!`.

# Arguments

  - `wave_forcing_top`: Momentum flux carried by the waves that reached the model top [Pa].
  - `wave_forcing`: Drag already accumulated at this level [m/s²].
  - `damp_level`: Index of the lowest damping level [-].
  - `level`: Index of the current level [-].
  - `deposit_scale`: Per column, one over the mass of the damping layer [m²/kg].
"""
function gw_deposit(
    wave_forcing_top,
    wave_forcing,
    damp_level,
    level,
    deposit_scale,
)
    # `deposit_scale` turns the escaped flux into the uniform acceleration it gives the
    # damping layer's combined mass.
    if level >= damp_level
        wave_forcing = wave_forcing + wave_forcing_top * deposit_scale
    end
    return wave_forcing
end

"""
    field_shiftlevel_up!(ᶜexample_field, ᶜshifted_field, Boundary_value)

Shift a center-valued field down one level so that level `k` holds the level `k+1` value.

Mutates `ᶜshifted_field`, setting `ᶜshifted_field[k] = ᶜexample_field[k+1]` for
interior levels and `Boundary_value` at the topmost level. Used by
`non_orographic_gravity_wave_forcing` for `ᶜlayer_ratio`; the shift is a round
trip to the faces using top-biased interpolation in both directions.
"""
function field_shiftlevel_up!(ᶜexample_field, ᶜshifted_field, Boundary_value)
    T1 = Operators.TopBiasedC2F(; top = Operators.SetValue(Boundary_value))
    T2 = Operators.TopBiasedF2C(;)
    ᶜshifted_field .= T2.(T1.(ᶜexample_field))
end

"""
    _ad99_spectrum_bin(c_n, u_source, Bw, Bn, cw, cn, c0, flag)

Return one bin `B₀(c_n)` [m²/s²] of the AD99 launch spectrum.

Evaluates the wide and narrow Gaussians in either the ground-relative
(`flag = 1`) or wind-relative (`flag = 0`) frame, signed by
`sign(c_n - u_source)`. Skips the narrow-Gaussian `exp` when `Bn == 0`,
requiring `cn != 0 && isfinite(cn)` so singular or non-finite `cn` values
evaluate the full expression.
"""
@inline function _ad99_spectrum_bin(c_n, u_source, Bw, Bn, cw, cn, c0, flag)
    FT = typeof(c_n)
    c_rel = c_n * flag + (c_n - u_source) * (1 - flag) - c0
    wide = Bw * exp(-log(2.0f0) * (c_rel / cw)^2)
    # Skip the narrow-Gaussian `exp` in the tropics (`Bn == 0`) while keeping
    # singular/non-finite `cn` semantics identical to the full product.
    narrow =
        (Bn == zero(FT) && cn != zero(FT) && isfinite(cn)) ? zero(FT) :
        Bn * exp(-log(2.0f0) * (c_rel / cn)^2)
    return sign(c_n - u_source) * (wide + narrow)
end

"""
    wave_source(c, u_source, Bw, Bn, cw, cn, c0, flag, gw_ncval)

Return the AD99 launch spectrum `B₀(c)` as an `NTuple{nc}` [m²/s²].

Used for diagnostics and unit tests; the column sweep evaluates
`_ad99_spectrum_bin` one bin at a time.

The spectrum is the sum of a wide and a narrow Gaussian in phase speed, each of half-width
at half-maximum `cw` and `cn` and peak amplitude `Bw` and `Bn` at `c0`, multiplied by
`sgn(c - u_source)` so that waves faster and slower than the launch-level wind carry
momentum of opposite sign.

`flag` selects the reference frame of the Gaussians: `1` measures phase speed relative to
the ground (extratropics), `0` relative to the launch-level wind `u_source` (tropics). The
sign factor always uses the wind-relative speed.

# Notes

The launch spectrum is symmetric about its peak, so in the tropical frame it carries no net
momentum at launch; the atmosphere filters one side out aloft.

Described in [alexander1999](@cite) Eq. 17; see the *Non-orographic Gravity Waves* page.
"""
function wave_source(
    c,
    u_source,
    Bw,
    Bn,
    cw,
    cn,
    c0,
    flag,
    gw_ncval::Val{nc},
) where {nc}
    ntuple(
        n -> _ad99_spectrum_bin(c[n], u_source, Bw, Bn, cw, cn, c0, flag),
        Val(nc),
    )
end

"""
    V_hs_sq(m, h)

Return the squared vertical shape factor of a half-sine heating profile.

For a heating layer of depth `h` [m] and vertical wavenumber `m` [1/m],

    V_hs_sq = (π/h)² · sin²(m·h) / (m² − (π/h)²)²    [m²]

evaluated in `sinc` form with `δ = m·h − π`, which stays finite at the resonance
`m = π/h` (vertical wavelength `2h`), where it takes the value `h²/4`.

Shared by both Beres source paths: the transient integrand in
`_beres_spectrum_single_h` and the steady wave in `_beres_steady_flux`. Both build the
squared response `R² = V_hs_sq·m²/(N² − ν̂²)²` from it.

# Notes

`sinc` here is the unnormalized `sin(x)/x`, inlined deliberately; `Base.sinc` is the
normalized `sin(πx)/(πx)` and would be wrong.
"""
@inline function V_hs_sq(m, h)
    FT = typeof(m)
    δ = m * h - FT(π)
    sinc_δ = abs(δ) < FT(1e-10) ? FT(1) : sin(δ) / δ
    return FT(π)^2 * h^2 * sinc_δ^2 / (m * h + FT(π))^2
end

"""
    _beres_spectrum_single_h(c_n, h, u_heat, N2, N_source, Q0_half_σx2, σ_x_sq,
                             inv_sqrt2pi, ν_min, dν, n_ν, w_end, w_odd, w_mid)

Return the unsigned launched momentum flux of one phase-speed bin and one
heating depth.

The Beres spectral density is integrated over ground-relative frequency
`ν ∈ [ν_min, ν_max]` at fixed phase speed `c_n`, using composite Boole's rule
over the `n_ν` unique quadrature nodes with pre-scaled panel weights
`(w_end, w_odd, w_mid)` and spacing `dν`. Shared interior panel boundaries are
evaluated once and accumulated with `w_end` once per adjoining panel. The caller
applies the sign and the scale factor.

Each node contributes the product of

  - the horizontal heating spectrum `Q0²·G_k² = Q0²·(σ_x²/2)·exp(−k²σ_x²/2)`,
    with `k = ν/c_n`;
  - the squared vertical half-sine response
    `R² = V_hs_sq(m, h)·m²/(N² − ν̂²)²`, with `m` from `m² = k²(N²/ν̂² − 1)`;
  - the propagation factor `√(N² − ν̂²)/|ν̂|` and the normalization `1/√(2π)`;
    and
  - the `ν → c` Jacobian `ν/c_n²`,

where `ν̂ = ν − k·u_heat` is the intrinsic frequency. Nodes that are evanescent
or singular (`|ν̂| < 1e-4·N_source`, `|ν̂| ≥ N_source`, or `m² ≤ 0`) contribute
zero. Because `BeresSourceParams` enforces `0 ≤ ν_min < ν_max`, `|ν̂|` is
monotone increasing in `ν`, so the loop exits once `|ν̂| ≥ N_source`.

Described in [beres2004](@cite) Eqs. 23 and 29-30; see the *Non-orographic
Gravity Waves* page.
"""
@inline function _beres_spectrum_single_h(
    c_n,
    h,
    u_heat,
    N2,
    N_source,
    Q0_half_σx2,
    σ_x_sq,
    inv_sqrt2pi,
    ν_min,
    dν,
    n_ν,
    w_end,
    w_odd,
    w_mid,
)
    FT = typeof(c_n)
    integral = zero(FT)
    ν_hat_min = FT(1e-4) * N_source
    c_n_sq = c_n^2

    for idx in 1:n_ν
        ν_j = ν_min + FT(idx - 1) * dν

        k = ν_j / c_n
        ν_hat = ν_j - k * u_heat
        abs_ν_hat = abs(ν_hat)

        if abs_ν_hat < ν_hat_min
            continue
        end
        # `0 <= ν_min < ν_max` makes `|ν̂| = ν * |1 - u_heat / c_n|` monotone
        # increasing, so all remaining nodes are evanescent.
        if abs_ν_hat >= N_source
            break
        end

        m_sq = k^2 * (N2 / ν_hat^2 - one(FT))
        if m_sq <= zero(FT)
            continue
        end

        m = sqrt(m_sq)
        N2_minus_νhat2 = N2 - ν_hat^2

        # Squared half-sine vertical shape factor, shared with the steady
        # path via V_hs_sq: R² = V_hs_sq·m²/(N²−ν̂²)². Only R² is needed (the
        # sign of R is squared away in B_sq).
        R_sq = V_hs_sq(m, h) * m^2 / N2_minus_νhat2^2

        Q0Gk_sq = Q0_half_σx2 * exp(-k^2 * σ_x_sq / FT(2))
        B_sq = Q0Gk_sq * R_sq

        propagation_factor = sqrt(N2_minus_νhat2) / abs_ν_hat
        F_kν = inv_sqrt2pi * propagation_factor * B_sq

        jacobian = ν_j / c_n_sq
        f_val = F_kν * jacobian

        rem4 = (idx - 1) & 3
        if idx == 1 || idx == n_ν
            integral = integral + w_end * f_val
        elseif rem4 == 0
            term = w_end * f_val
            integral = (integral + term) + term
        elseif rem4 == 2
            integral = integral + w_mid * f_val
        else
            integral = integral + w_odd * f_val
        end
    end
    return integral
end

"""
    _beres_steady_horizontal_const(σ_x, L_system)

Return the horizontal-scale factor `H` of the steady source amplitude [m²].

`H` measures how strongly a convective cell of half-width `σ_x` [m] projects onto gravity
waves, summed over all horizontal scales down to the largest system size `L_system` [m]:

    H = (σ_x²/4) · E₁(x),   x = k_min²·σ_x²/2,   k_min = 2π/L_system

The exponential integral is evaluated from its small-argument series
`E₁(x) ≈ −γ_E − ln(x) + x`, which is accurate for the intended `x ≪ 1` and needs only a
`log`, so it is GPU-safe. Outside that regime (`x ≥ 1`) `H` is set to zero rather than
extrapolated.

Called from `_beres_steady_flux`; this is the only place `L_system` enters. Described in
[beres2004](@cite) Eq. 32.
"""
@inline function _beres_steady_horizontal_const(σ_x, L_system)
    FT = typeof(σ_x)
    γ = FT(0.5772156649015329)
    a = σ_x^2 / FT(2)
    k_min = FT(2) * FT(π) / L_system
    x = a * k_min^2
    E1 = x < FT(1) ? (-γ - log(x) + x) : FT(0)
    return a / FT(2) * E1
end

"""
    _beres_steady_flux(U, N_source, h, Q0, scale_factor, n_h_avg, Δh_frac, σ_x,
                       L_system, dc_frac, ν_min)

Return the launch flux of the steady (ν = 0) convective wave for one azimuth.

The time-mean convective heating acts like a fixed hill in the mean wind `U` [m/s] and
radiates a single ground-stationary wave of vertical wavenumber `m₀ = N/|U|`:

    F_steady = −sign(U) · scale_factor · (1/√(2π)) · Q0² · Q_t(0)² · V_hs_sq(m₀,h) · H
               / (N·|U|³)

The sign opposes `U`, so the wave decelerates the flow like mountain-wave drag. The caller
deposits this into the `c ≈ 0` phase-speed bin, which the transient spectrum leaves empty,
so nothing is double-counted; the two components carry orthogonal frequencies.

Everything except two pieces is shared with the transient path: `H` is the horizontal
constant from `_beres_steady_horizontal_const`, and `Q_t(0)² = dc_frac·ν_min` is the
zero-frequency temporal weight, with `dc_frac` a tuning knob (default 1). When
`n_h_avg > 1` the half-sine factor is averaged over `n_h_avg` depths in
`h ± Δh_frac·h`, the same resonance smoothing the transient path applies.

Returns exactly zero for `|U| < 1e-6` m/s, where `m₀ → ∞`, the stationary wave vanishes,
and the `1/|U|³` factor would otherwise blow up.

Described in [beres2004](@cite) Eqs. 31-34; see the *Non-orographic Gravity Waves* page.
"""
@inline function _beres_steady_flux(
    U,
    N_source,
    h,
    Q0,
    scale_factor,
    n_h_avg,
    Δh_frac,
    σ_x,
    L_system,
    dc_frac,
    ν_min,
)
    FT = typeof(U)
    # U → 0 guard: m₀ = N/|U| → ∞, the stationary wave vanishes; also protects
    # the 1/U³ below from blowing up.
    if abs(U) < FT(1e-6)
        return FT(0)
    end
    Uabs = abs(U)
    m0 = N_source / Uabs

    # Half-sine shape, optionally h-averaged to smooth the m₀ ≈ π/h resonance
    # (identical mechanism to the transient `n_h_avg` loop).
    Vbar = if n_h_avg <= 1
        V_hs_sq(m0, h)
    else
        Δh = Δh_frac * h
        h_min = h - Δh
        dh = FT(2) * Δh / FT(n_h_avg - 1)
        acc = FT(0)
        for ih in 1:n_h_avg
            acc += V_hs_sq(m0, h_min + FT(ih - 1) * dh)
        end
        acc / FT(n_h_avg)
    end

    H = _beres_steady_horizontal_const(σ_x, L_system)
    Qt0_sq = dc_frac * ν_min

    amp =
        scale_factor * (FT(1) / sqrt(FT(2) * FT(π))) * Q0^2 * Qt0_sq * Vbar * H /
        (N_source * Uabs^3)

    # Sign: oppose U (β < 0 ⇒ decelerating mountain-wave-like drag).
    return -sign(U) * amp
end

"""
    _beres_column_constants(c, u_heat, Q0, h, N_source, beres, ::Val{nc})

Precompute the phase-speed-independent quadrature weights, heating-amplitude
factors, and steady (ν = 0) flux used across all `nc` bins of one column by
`_beres_spectrum_bin`.
"""
@inline function _beres_column_constants(
    c,
    u_heat,
    Q0,
    h,
    N_source,
    beres::BeresSourceParams,
    ::Val{nc},
) where {nc}
    (;
        σ_x,
        ν_min,
        ν_max,
        n_ν,
        beres_scale_factor,
        n_h_avg,
        Δh_frac,
        beres_steady_source,
        beres_steady_dc_frac,
        beres_L_system,
    ) = beres
    FT = typeof(u_heat)
    scale_factor = FT(beres_scale_factor)

    dν = (ν_max - ν_min) / FT(n_ν - 1)
    w_end = FT(7) * FT(2) * dν / FT(45)
    w_odd = FT(32) * FT(2) * dν / FT(45)
    w_mid = FT(12) * FT(2) * dν / FT(45)
    inv_sqrt2pi = FT(1) / sqrt(FT(2) * FT(π))

    N2 = N_source^2
    σ_x_sq = σ_x^2
    Q0_sq = Q0^2
    Q0_half_σx2 = Q0_sq * σ_x_sq / FT(2)

    # Steady (ν = 0) contribution: a ground-stationary wave that lands in the
    # c ≈ 0 bin (kept empty by the transient spectrum, so no double-counting).
    # It deposits only when enabled and an exact c = 0 bin exists.
    dc = c[2] - c[1]
    cmax = -c[1]
    n_zero = clamp(round(Int, cmax / dc) + 1, 1, nc)
    # On a GPU, rounding can leave c[n_zero] slightly off 0 (1.5e-6 in Float32), so
    # anything within 1/1000 of a bin width counts as the c = 0 bin.
    has_c0_bin = abs(c[n_zero]) < dc / FT(1000)
    steady_flux =
        (beres_steady_source && has_c0_bin) ?
        _beres_steady_flux(
            u_heat,
            N_source,
            h,
            Q0,
            scale_factor,
            n_h_avg,
            Δh_frac,
            σ_x,
            FT(beres_L_system),
            FT(beres_steady_dc_frac),
            ν_min,
        ) : zero(FT)

    return (;
        scale_factor,
        ν_min,
        dν,
        n_ν,
        w_end,
        w_odd,
        w_mid,
        inv_sqrt2pi,
        N2,
        σ_x_sq,
        Q0_half_σx2,
        n_h_avg,
        Δh_frac,
        n_zero,
        has_c0_bin,
        steady_flux,
    )
end

"""
    _beres_spectrum_bin(c_n, n, u_heat, h, N_source, bc)

Return one bin `B₀(c_n)` [m³/s³] of the Beres convective launch spectrum from
the precomputed column constants `bc`, optionally averaging over `bc.n_h_avg`
heating depths and adding the steady (ν = 0) flux at `n == bc.n_zero`.
"""
@inline function _beres_spectrum_bin(c_n, n, u_heat, h, N_source, bc)
    FT = typeof(c_n)
    c_hat = c_n - u_heat

    # The c = 0 bin is found by its number: on a GPU, `c_n` can be a rounding step > 1e-6.
    val = if abs(c_hat) < FT(1e-6) || (bc.has_c0_bin && n == bc.n_zero)
        zero(FT)
    else
        if bc.n_h_avg <= 1
            # Single h value (no averaging)
            result = _beres_spectrum_single_h(
                c_n,
                h,
                u_heat,
                bc.N2,
                N_source,
                bc.Q0_half_σx2,
                bc.σ_x_sq,
                bc.inv_sqrt2pi,
                bc.ν_min,
                bc.dν,
                bc.n_ν,
                bc.w_end,
                bc.w_odd,
                bc.w_mid,
            )
        else
            # Average over n_h_avg values of h in [h - Δh, h + Δh]
            # per Beres (2004) Section 2, Figure 4
            Δh = bc.Δh_frac * h
            h_min = h - Δh
            h_max = h + Δh
            dh = (h_max - h_min) / FT(bc.n_h_avg - 1)
            result = zero(FT)
            for ih in 1:(bc.n_h_avg)
                h_i = h_min + FT(ih - 1) * dh
                result += _beres_spectrum_single_h(
                    c_n,
                    h_i,
                    u_heat,
                    bc.N2,
                    N_source,
                    bc.Q0_half_σx2,
                    bc.σ_x_sq,
                    bc.inv_sqrt2pi,
                    bc.ν_min,
                    bc.dν,
                    bc.n_ν,
                    bc.w_end,
                    bc.w_odd,
                    bc.w_mid,
                )
            end
            result = result / FT(bc.n_h_avg)
        end

        sign(c_hat) * bc.scale_factor * result
    end

    # Deposit the steady (ν=0) flux into the c≈0 bin only.
    return val + bc.steady_flux * FT(n == bc.n_zero)
end

"""
    wave_source(c, u_heat, Q0, h, N_source, beres::BeresSourceParams, gw_ncval)

Return the Beres convective launch spectrum `B₀(c)` as an `NTuple{nc}` [m³/s³].

Used for diagnostics and unit tests; the column sweep evaluates
`_beres_spectrum_bin` one bin at a time. Dispatch on `BeresSourceParams`
distinguishes this from the AD99 Gaussian method above; both return a spectrum
in the same units, so the propagation kernel treats them alike.

For each phase-speed bin, `_beres_spectrum_single_h` integrates the spectral
density over frequency, and the result is signed by `sgn(ĉ)` with
`ĉ = c - u_heat` the intrinsic phase speed, then multiplied by
`beres_scale_factor`. Bins with `|ĉ| < 1e-6` m/s and the `c = 0` bin are set to
zero, the latter because the `ν → c` change of variables is singular there.
When `n_h_avg > 1`, the integral is averaged over `n_h_avg` heating depths
spanning `h ± Δh_frac·h`, which smooths the `mh = π` resonance.

The steady (ν = 0) component from `_beres_steady_flux` is added to the `c ≈ 0`
bin, which the transient spectrum leaves empty. It is included only when
`beres_steady_source` is set and the phase-speed grid has an exact `c ≈ 0` bin;
on a grid without one, adding it would corrupt a nonzero bin, so it is dropped.

# Arguments

  - `c`: Phase-speed grid [m/s].
  - `u_heat`: Mass-weighted mean wind in the heating layer, for this azimuth
    [m/s].
  - `Q0`: Half-sine heating amplitude [K/s].
  - `h`: Heating depth [m].
  - `N_source`: Mean buoyancy frequency in the heating layer [1/s].
  - `beres`: Source parameters.
  - `gw_ncval`: `Val(nc)` with `nc` the number of phase-speed bins.

Described in [beres2004](@cite) Eqs. 23 and 29-30; see the *Non-orographic
Gravity Waves* page.
"""
function wave_source(
    c,
    u_heat,
    Q0,
    h,
    N_source,
    beres::BeresSourceParams,
    gw_ncval::Val{nc},
) where {nc}
    bc = _beres_column_constants(c, u_heat, Q0, h, N_source, beres, gw_ncval)
    return ntuple(
        n -> _beres_spectrum_bin(c[n], n, u_heat, h, N_source, bc),
        Val(nc),
    )
end

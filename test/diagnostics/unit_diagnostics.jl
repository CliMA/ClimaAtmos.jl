#=
Unit tests for diagnostic compute functions defined in:
  - conservation_diagnostics.jl
  - core_diagnostics.jl
  - cosp_diagnostics.jl
  - edmfx_diagnostics.jl
  - gravitywave_diagnostics.jl
  - radiation_diagnostics.jl

Design
======
Tests are driven by two tables:

  VALID_CASES  — each entry is case(name, key) or case(name, (key1, key2, ...))
                 where each key identifies a fixture in the `states` dict.
                 The test loop runs the diagnostic against every listed fixture
                 and asserts the result is all-finite. Multi-key entries exercise
                 different model-dispatch paths for the same diagnostic.

  SKIP_CASES   — Set of names from out-of-scope files (tracer_diagnostics.jl,
                 negative_scalars_diagnostics.jl). These are excluded from the
                 exhaustiveness check; their own test files should cover them.

An exhaustiveness @testset verifies every registered diagnostic name appears in
exactly one of the two tables. The check fails if a new diagnostic is added to a
source file without a corresponding entry here.

Additional spot-checks for model-dispatch error paths (variables that must throw
on unsupported models) are in the "Model dispatch error paths" @testset below.
These are not subject to exhaustiveness.

Adding a new diagnostic
=======================
1. Identify which existing fixture key(s) cover the compute path(s). Prefer
   reusing an existing key from `states` over adding a new fixture — most
   model combinations are already present.

2. Add case(name, key) or case(name, (key1, key2, ...)) to VALID_CASES, grouped
   with related variables and annotated with the dispatch rationale.

3. If no existing fixture covers the required model combination, add a new
   fixture at the end of the fixture section and register it in `states` with a
   descriptive key. Keep fixtures minimal: use the smallest grid (column unless
   a sphere is required) and only enable the model components the diagnostic
   actually needs.

4. If the diagnostic must error on unsupported models, add a @test_throws case
   to the "Model dispatch error paths" @testset.

Fixtures
========
All fixtures are built once at module load time and shared across all cases.
The `states` dict maps symbol keys to (Y, p) tuples. Available keys:

  :dry            — DryModel + SlabOceanSST, column
  :multicolumn    — DryModel + SlabOceanSST, multicolumn (three columns)
  :dry_mo         — DryModel + SlabOceanSST + MoninObukhov, column (tas)
  :sphere         — DryModel + SlabOceanSST, sphere (also used for rv, orog, energyo)
  :ssv            — DryModel + steady-state velocity, plane grid
  :plane_topo     — DryModel, plane grid with a 2 km mountain (mslp)
  :m0             — EquilibriumMicrophysics0M, column
  :m1             — NonEquilibriumMicrophysics1M, column
  :m1_cosp        — NonEquilibriumMicrophysics1M + COSP, column
  :m2             — DISABLED  NonEquilibriumMicrophysics2M, column
  :nogw           — 0M + NonOrographicGravityWave, column
  :nogw_beres     — 0M + NonOrographicGravityWave + BeresSourceParams, column
  :m0_slab_sphere — 0M + SlabOceanSST, sphere (watero)
  :smag           — SmagorinskyLilly, sphere
  :m0_pedmfx      — 0M + PrognosticEDMFX, column
  :m0_pedmfx_h    — 0M + PrognosticEDMFX + horizontal SGS diffusive flux, plane
  :m1_pedmfx      — 1M + PrognosticEDMFX, column
  :m2_pedmfx      — DISABLED 2M + PrognosticEDMFX, column
  :vd             — VerticalDiffusion, column
  :dwh            — DecayWithHeightDiffusion, column
  :allsky         — AllSkyRadiationWithClearSkyDiagnostics + aerosol_radiation=true, column

Pattern: Arrange – Act – Assert.
=#

using Test
using Dates

import ClimaComms
ClimaComms.@import_required_backends
import ClimaAtmos: ClimaAtmos
import ClimaAtmos as CA
import ClimaAtmos.Parameters as CAP
import ClimaCore: Fields, Operators, Spaces
import CloudMicrophysics.BulkMicrophysicsTendencies as BMT

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

"""
    build_state_cache(FT, model_options; grid, kwargs...) -> (Y, p)

Build an `AtmosModel` on `grid` from the `model_options` NamedTuple, then a
minimal state vector `Y` and cache `p` for it. All keyword arguments have
sensible defaults; override only what the diagnostic under test actually
requires (e.g. `aerosol_names` for aerosol diagnostics,
`set_steady_state_velocity = true` for steady-state error diagnostics).
"""
function build_state_cache(FT, model_options; grid,
    params = CA.ClimaAtmosParameters(FT),
    ic = CA.Setups.DecayingProfile(; params),
    dt = FT(1.0), start_date = DateTime(2010, 1, 1),
    aerosol_names = (), time_varying_trace_gas_names = (),
    set_steady_state_velocity = false,
)
    model = CA.AtmosModel(
        grid;
        params,
        setup = ic,
        aerosol_names = Tuple(aerosol_names),
        time_varying_trace_gases = Tuple(time_varying_trace_gas_names),
        model_options...,
    )
    Y = CA.initial_state(model)
    # steady state velocity is only needed for some diagnostics
    steady_state_velocity =
        set_steady_state_velocity ?
        CA.get_steady_state_velocity(
            params, Y, CA.NoTopography(), "ConstantBuoyancyFrequencyProfile", "Linear",
        ) : nothing
    p = CA.build_cache(Y, model, params, dt, start_date, steady_state_velocity)
    return Y, p
end

"""
    compute_diag(diag, Y, p, t = 0)

Invoke the compute function of a `DiagnosticVariable`, dispatching to either
`diag.compute(Y, p, t)` or `diag.compute!(nothing, Y, p, t)` as appropriate.
Also tests that exactly one of `compute` / `compute!` is defined.
"""
function compute_diag(diag, Y, p, t = 0)
    has_compute = !isnothing(diag.compute)
    has_compute! = !isnothing(diag.compute!)
    # Exactly one of compute / compute! must be defined
    @test has_compute != has_compute!
    return has_compute ? diag.compute(Y, p, t) : diag.compute!(nothing, Y, p, t)
end

"""
    field_data(result) -> AbstractArray

Materialise a (possibly lazy) diagnostic result and return a flat numeric array
suitable for `all(isfinite, ...)` checks.
"""
field_data(r) = parent(Base.materialize(r))

# Look up a registered DiagnosticVariable by short name.
getdiag(name) = CA.Diagnostics.get_diagnostic_variable(name)

# ---------------------------------------------------------------------------
# Fixtures — built once, shared across all test cases
# ---------------------------------------------------------------------------

FT = Float32
params = CA.ClimaAtmosParameters(FT)

sphere = CA.SphereGrid(FT; h_elem = 2)
column = CA.ColumnGrid(FT)
multicolumn = CA.MultiColumnGrid(FT; n_columns = 3)

# Model configurations, state, cache

## Dry model, also tests slab ocean
model_dry = (;
    microphysics_model = CA.DryModel(),
    temperature = CA.SurfaceConditions.SlabOceanTemperature{FT}(),
)
(Y_dry, p_dry) = build_state_cache(FT, model_dry; grid = column);

## The column fixture on independent columns
(Y_multicolumn, p_multicolumn) = build_state_cache(FT, model_dry; grid = multicolumn);

## Dry model with a Monin-Obukhov surface flux scheme, for the screen-level
## temperature (`tas`) reconstructed from the flux solve; `model_dry` uses
## `ExchangeCoefficients`, for which `tas` is the bottom cell center temperature
model_dry_mo = (;
    microphysics_model = CA.DryModel(),
    temperature = CA.SurfaceConditions.SlabOceanTemperature{FT}(),
    flux_scheme = CA.SurfaceConditions.MoninObukhov(; z0 = FT(0.05)),
)
(Y_dry_mo, p_dry_mo) = build_state_cache(FT, model_dry_mo; grid = column);

## Sphere with dry model
(Y_sphere, p_sphere) = build_state_cache(FT, model_dry; grid = sphere);

## Model with steady-state velocity
# Mirrors the plane_no_topography_float64_test.yml config:
#   PlaneGrid + LinearWarp (the default for PlaneGrid) + NoTopography
#   + ConstantBuoyancyFrequencyProfile initial condition.
plane = CA.PlaneGrid(FT; x_elem = 4, z_elem = 5, z_stretch = false)
(Y_ssv, p_ssv) = build_state_cache(FT, model_dry; grid = plane,
    ic = CA.Setups.ConstantBuoyancyFrequencyProfile(),
    set_steady_state_velocity = true,
);

## Plane with a mountain, for diagnostics that depend on the surface altitude
plane_topo = CA.PlaneGrid(FT; x_elem = 4, z_elem = 20, z_stretch = true,
    dz_bottom = 30.0, dz_top = 6000.0,
    topography = CA.AgnesiTopography{FT}(; h_max = 2000, x_center = 150e3, a = 30e3),
)
(Y_plane_topo, p_plane_topo) = build_state_cache(FT, model_dry; grid = plane_topo);

## Microphysics-specific models
model_0m = (; microphysics_model = CA.EquilibriumMicrophysics0M())
model_1m = (; microphysics_model = CA.NonEquilibriumMicrophysics1M())
# model_2m = (; microphysics_model = CA.NonEquilibriumMicrophysics2M())
(Y_0m, p_0m) = build_state_cache(FT, model_0m; grid = column);
(Y_1m, p_1m) = build_state_cache(FT, model_1m; grid = column);
# (Y_2m, p_2m) = build_state_cache(FT, model_2m; grid = column);

## COSP with supported CloudSat microphysics
model_1m_cosp = (;
    microphysics_model = CA.NonEquilibriumMicrophysics1M(),
    cosp = CA.COSPModel(),
)
(Y_1m_cosp, p_1m_cosp) = build_state_cache(FT, model_1m_cosp; grid = column);
p_1m_cosp.precomputed.cloudsat_tcc .= FT(25)
p_1m_cosp.precomputed.cloudsat_tcc2 .= FT(12.5)

## Non-orographic gravity wave
nogw_params = CA.NonOrographicGravityWaveParameters(FT)
non_orographic_gravity_wave = CA.NonOrographicGravityWave(;
    (f => getproperty(nogw_params, f) for f in fieldnames(typeof(nogw_params)))...,
)
microphysics_model = CA.EquilibriumMicrophysics0M()
model_nogw = (; microphysics_model, non_orographic_gravity_wave)
(Y_nogw, p_nogw) = build_state_cache(FT, model_nogw; grid = column);

## Non-orographic gravity wave with Beres source
beres_source = CA.BeresSourceParams{FT}(;
    Q0_threshold = FT(1e-4), beres_scale_factor = FT(1),
    σ_x = FT(12_000), ν_min = FT(8.7e-5), ν_max = FT(1.05e-2), n_ν = 5,
    detailed_diagnostics = true,  # unlock the nogw_* source-internal diagnostics
)
nogw_beres = CA.NonOrographicGravityWave(;
    (f => getproperty(nogw_params, f) for f in fieldnames(typeof(nogw_params)))...,
    beres_source,
)
model_nogw_beres = (;
    microphysics_model = CA.EquilibriumMicrophysics0M(),
    non_orographic_gravity_wave = nogw_beres,
)
(Y_nogw_beres, p_nogw_beres) = build_state_cache(FT, model_nogw_beres; grid = column);
# Zero-initialize uninitialized Beres cache fields so diagnostics return finite values
let c = p_nogw_beres.non_orographic_gravity_wave
    c.gw_beres_active .= 0
    c.gw_Q0 .= 0
    c.gw_h_heat .= 0
    c.gw_zbot .= 0
    c.gw_ztop .= 0
    c.gw_Q_conv .= 0
    c.gw_Q_conv_ic .= 0
end

## Sphere with moist model + slab ocean (watero needs MoistMicrophysics + SpectralElementSpace2D)
model_0m_slab = (;
    microphysics_model = CA.EquilibriumMicrophysics0M(),
    temperature = CA.SurfaceConditions.SlabOceanTemperature{FT}(),
)
(Y_0m_slab_sphere, p_0m_slab_sphere) = build_state_cache(FT, model_0m_slab; grid = sphere);

## Smagorinsky-Lilly LES model
model_smag = (; smagorinsky_lilly = CA.SmagorinskyLilly(; axes = :UV_W))
(Y_smag, p_smag) = build_state_cache(FT, model_smag; grid = sphere);

## Radiation models
radiation_mode = CA.RRTMGPI.AllSkyRadiationWithClearSkyDiagnostics(;
    aerosol_radiation = true,
)
model_allsky = (; radiation_mode)
(Y_allsky, p_allsky) = build_state_cache(FT, model_allsky; grid = column,
    aerosol_names = ("DST01",),
);
import RRTMGP
# RRTMGP allocates its flux and cloud-cover buffers with `undef` and fills them only
# when the solver runs; these diagnostics are exercised without a time step. Zero the
# output buffers a radiation diagnostic reads, and scrub any NaN from the kwarg-seeded
# cloud/aerosol inputs, so every diagnostic returns finite values.
let rrtm = p_allsky.radiation.rrtmgp_solver
    for getter in (
        RRTMGP.net_flux,
        RRTMGP.lw_flux_net,
        RRTMGP.lw_flux_up,
        RRTMGP.lw_flux_dn,
        RRTMGP.sw_flux_net,
        RRTMGP.sw_flux_up,
        RRTMGP.sw_flux_dn,
        RRTMGP.sw_direct_flux_dn,
        RRTMGP.clear_net_flux,
        RRTMGP.clear_lw_flux_net,
        RRTMGP.clear_lw_flux_up,
        RRTMGP.clear_lw_flux_dn,
        RRTMGP.clear_sw_flux_net,
        RRTMGP.clear_sw_flux_up,
        RRTMGP.clear_sw_flux_dn,
        RRTMGP.clear_sw_direct_flux_dn,
        RRTMGP.sw_cloud_cover,
        RRTMGP.lw_cloud_cover,
    )
        fill!(getter(rrtm), 0)
    end
    for getter in (
        RRTMGP.cloud_liquid_effective_radius,
        RRTMGP.cloud_ice_effective_radius,
        RRTMGP.aod_sw_extinction,
        RRTMGP.aod_sw_scattering,
    )
        a = getter(rrtm)
        @. a = ifelse(isnan(a), 0, a)
    end
end

## EDMFX models
# Shared EDMF configuration — minimal (no SGS fluxes)
tcp = CAP.turbconv_params(params)
edmfx_model = CA.EDMFXModel(;
    entr_model = CA.InvZEntrainment(),
    detr_model = CA.BuoyancyVelocityDetrainment(),
    scale_blending_method = CA.SmoothMinimumBlending(),
)
pedmfx = CA.PrognosticEDMFX{1, false}(tcp.min_area)

model_0m_pedmfx = (; microphysics_model = CA.EquilibriumMicrophysics0M(),
    turbconv_model = pedmfx, edmfx_model)
model_1m_pedmfx = (; microphysics_model = CA.NonEquilibriumMicrophysics1M(),
    turbconv_model = pedmfx, edmfx_model)
# model_2m_pedmfx = (; microphysics_model = CA.NonEquilibriumMicrophysics2M(),
#     turbconv_model = pedmfx, edmfx_model)
(Y_0m_pedmfx, p_0m_pedmfx) = build_state_cache(FT, model_0m_pedmfx; grid = column);
(Y_1m_pedmfx, p_1m_pedmfx) = build_state_cache(FT, model_1m_pedmfx; grid = column);
# (Y_2m_pedmfx, p_2m_pedmfx) = build_state_cache(FT, model_2m_pedmfx; grid = column);

## Chemistry (passive tracer A) + PrognosticEDMFX
model_chem_pedmfx = (;
    microphysics_model = CA.EquilibriumMicrophysics0M(),
    turbconv_model = pedmfx, edmfx_model,
    chemistry_model = CA.GasPhaseChem(),
)
(Y_chem_pedmfx, p_chem_pedmfx) = build_state_cache(FT, model_chem_pedmfx; grid = column);

## PrognosticEDMFX with the horizontal SGS diffusive flux (plane, so a
## horizontal discretization exists for the ᶜK_h_h/ᶜK_u_h cache)
edmfx_model_h = CA.EDMFXModel(;
    entr_model = CA.InvZEntrainment(),
    detr_model = CA.BuoyancyVelocityDetrainment(),
    scale_blending_method = CA.SmoothMinimumBlending(),
    sgs_diffusive_flux_horizontal = true,
)
model_0m_pedmfx_h = (;
    microphysics_model = CA.EquilibriumMicrophysics0M(),
    turbconv_model = pedmfx, edmfx_model = edmfx_model_h,
)
(Y_0m_pedmfx_h, p_0m_pedmfx_h) = build_state_cache(FT, model_0m_pedmfx_h; grid = plane);

## VerticalDiffusion and DecayWithHeightDiffusion (no EDMF)
vdp = CAP.vert_diff_params(params)
model_vd = (;
    vertical_diffusion = CA.VerticalDiffusion{FT}(;
        disable_momentum_vertical_diffusion = false, C_E = vdp.C_E))
model_dwh = (;
    vertical_diffusion = CA.DecayWithHeightDiffusion{FT}(;
        disable_momentum_vertical_diffusion = false, H = vdp.H, D₀ = vdp.D₀))
(Y_vd, p_vd) = build_state_cache(FT, model_vd; grid = column)
(Y_dwh, p_dwh) = build_state_cache(FT, model_dwh; grid = column)

# ---------------------------------------------------------------------------
# Case tables
# ---------------------------------------------------------------------------

# All fixtures indexed by symbol — used by the `case` constructor below.
#! format: off
states = Dict(
    :dry            => (Y_dry,            p_dry),
    :multicolumn    => (Y_multicolumn,    p_multicolumn),
    :dry_mo         => (Y_dry_mo,         p_dry_mo),
    :sphere         => (Y_sphere,         p_sphere),
    :ssv            => (Y_ssv,            p_ssv),
    :plane_topo     => (Y_plane_topo,     p_plane_topo),
    :m0             => (Y_0m,             p_0m),
    :m1             => (Y_1m,             p_1m),
    :m1_cosp        => (Y_1m_cosp,        p_1m_cosp),
    # :m2 and :m2_pedmfx DISABLED (CloudMicrophysics 0.37 compat): 2-moment
    # microphysics is temporarily blocked by an `@assert` in
    # `precomputed_quantities` (src/cache/precomputed_quantities.jl), so
    # `model_2m`/`model_2m_pedmfx` (and their `build_state_cache` calls) are
    # commented out above. Re-enable once 2M/2M+P3 compatibility with
    # CloudMicrophysics 0.37 is restored.
    # :m2             => (Y_2m,             p_2m),
    :nogw           => (Y_nogw,           p_nogw),
    :nogw_beres     => (Y_nogw_beres,     p_nogw_beres),
    :m0_slab_sphere => (Y_0m_slab_sphere, p_0m_slab_sphere),
    :smag           => (Y_smag,           p_smag),
    :m0_pedmfx      => (Y_0m_pedmfx,      p_0m_pedmfx),
    :m0_pedmfx_h    => (Y_0m_pedmfx_h,    p_0m_pedmfx_h),
    :m1_pedmfx      => (Y_1m_pedmfx,      p_1m_pedmfx),
    # :m2_pedmfx      => (Y_2m_pedmfx,      p_2m_pedmfx),
    :chem_pedmfx    => (Y_chem_pedmfx,    p_chem_pedmfx),
    :vd             => (Y_vd,             p_vd),
    :dwh            => (Y_dwh,            p_dwh),
    :allsky         => (Y_allsky,         p_allsky),
)

# case(name, key)  or  case(name, (key1, key2, ...))
# Each key refers to an entry in `states`; the test loop runs the diagnostic
# against every listed fixture, producing one test per (name, key) pair.
case(name, key::Symbol) = (; name, keys = (key,))
case(name, keys::Tuple) = (; name, keys)
# Helper function to create multiple cases with the same name but different keys
cases(names, keys) = map(n -> case(n, keys), names)

#
# VALID_CASES — diagnostic must compute without error; result must be all-finite
# Each entry lists all fixture keys for which the diagnostic should be tested.
# Multi-key entries exercise different model-dispatch paths.
#
VALID_CASES = [
    # ---------------------------------------------------------------------------
    # conservation_diagnostics.jl
    # ---------------------------------------------------------------------------
    case("massa",   (:dry, :multicolumn)),
    case("energya", (:dry, :multicolumn)),
    case("watera",  :m0),             # MoistMicrophysics only
    case("energyo", :sphere),         # SlabOceanSST + SpectralElementSpace2D
    case("watero",  :m0_slab_sphere), # MoistMicrophysics + SlabOceanSST + sphere

    # ---------------------------------------------------------------------------
    # core_diagnostics.jl
    # ---------------------------------------------------------------------------
    # no dispatch (universal)
    cases((
        "rhoa", "ua", "va", "wa", "ta", "thetaa", "ha", "msea", "pfull", "zg",
        "bgrad", "strain", "cl", "ke", "ts", "tas", "uas", "vas", "tauu", "tauv",
        "hfes", "dsevi", "env_q_tot_variance", "env_temperature_variance",
        "env_q_tot_temperature_covariance", "env_q_tot_temperature_correlation",
    ), (:dry, :multicolumn))...,
    # tas from the Monin-Obukhov flux solve (`:dry` uses ExchangeCoefficients)
    case("tas", :dry_mo),
    # sphere-only (DSS / hypsography)
    cases(("rv", "orog"), :sphere)...,
    # no dispatch; :plane_topo reduces from terrain above sea level
    case("mslp", (:dry, :multicolumn, :plane_topo)),
    # MoistMicrophysics, single path
    cases((
        "hus", "hur", "husv", "hussfc", "evspsbl", "hfls",
        "clivi", "clwvi", "clvi", "prw", "hurvi", "cape"
    ), :m0)...,
    # Union{DryModel, MoistMicrophysics}: single method
    cases(("pr", "prra", "prsn"), (:dry, :multicolumn))...,
    # EquilibriumMicrophysics0M (precomputed cache), NonEquilibriumMicrophysics (state)
    cases(("clw", "cli", "lwp", "iwp", "ssatl", "ssati"), (:m0, :m1))...,
    # DryModel, MoistMicrophysics (different flux computation)
    case("hfss",  (:dry, :multicolumn, :m0)),
    # Non-EDMF (Smagorinsky formula), EDMF (mixing-length closure)
    case("lmix",  (:dry, :multicolumn, :m0_pedmfx)),
    # 1M / 2M microphysics
    cases(("husra", "hussn", "rwp", "swp"), :m1)...,  # Union{1M, 2M}, single method
    # "cdnc", "ncra" (2M only) DISABLED (CloudMicrophysics 0.37 compat) and
    # moved to SKIP_CASES below - see the `:m2` note near `states` above.
    # cases(("cdnc", "ncra"), :m2)...,  # 2M only
    # Smagorinsky-Lilly
    cases(("Dh_smag", "Dv_smag", "strainh_smag", "strainv_smag"), :smag)...,
    # steady-state velocity
    cases(("uapredicted", "vapredicted", "wapredicted", "uaerror", "vaerror", "waerror"), :ssv)...,

    # ---------------------------------------------------------------------------
    # cosp_diagnostics.jl
    # ---------------------------------------------------------------------------
    cases(("cloudsat_tcc", "cloudsat_tcc2"), :m1_cosp)...,

    # ---------------------------------------------------------------------------
    # gravitywave_diagnostics.jl
    # ---------------------------------------------------------------------------
    cases(("utendnogw", "vtendnogw"), :nogw)...,
    # Beres source diagnostics (require NonOrographicGravityWave with BeresSourceParams)
    cases(("nogw_beres_active", "nogw_Q0", "nogw_h_heat", "nogw_zbot",
           "nogw_ztop", "nogw_Q_conv", "nogw_Q_conv_ic", "nogw_c_centroid",
           "nogw_halfsine", "nogw_launch_flux", "nogw_a_cover"), :nogw_beres)...,

    # ---------------------------------------------------------------------------
    # radiation_diagnostics.jl
    # All paths covered by :allsky (AllSkyRadiationWithClearSkyDiagnostics +
    # aerosol_radiation = true), the most featureful radiation mode.
    # ---------------------------------------------------------------------------
    cases(("rsd", "rsdt", "rsds", "rsu", "rsut", "rsus"), :allsky)...,
    cases(("rld", "rlds", "rlu", "rlut", "rlus"), :allsky)...,
    cases(("rsdcs", "rsdscs", "rsucs", "rsutcs"), :allsky)...,
    cases(("rsuscs", "rldcs", "rldscs", "rlucs", "rlutcs"), :allsky)...,
    cases(("clt", "cltl"), :allsky)...,
    cases(("reffclw", "reffcli", "swcldchi", "nd_liq", "od550aer", "odsc550aer"), :allsky)...,

    # ---------------------
    # edmfx_diagnostics.jl
    # ---------------------
    # PrognosticEDMFX
    cases(("rhoaup", "waup", "taup", "thetaaup", "haup", "husup"), :m0_pedmfx)...,
    cases(("hurup", "entr", "turbentr", "detr", "waen", "tke", "lmixw", "lmixtke", "lmixb"), :m0_pedmfx)...,
    cases(("rhoaen", "taen", "thetaaen", "haen", "husen", "huren"), :m0_pedmfx)...,
    cases(("arup", "aren"), :m0_pedmfx)...,
    # 0M+PrognosticEDMFX, NonEq+PrognosticEDMFX
    cases(("clwup", "cliup", "detr_q_tot", "detr_q_lcl", "detr_q_icl"), (:m0_pedmfx, :m1_pedmfx))...,
    cases(("detr_q_rai", "detr_q_sno"), (:m1_pedmfx,))...,
    # 0M+PrognosticEDMFX
    case("prup", :m0_pedmfx),
    # 0M (grid mean), 0M+PrognosticEDMFX: below-cloud evaporation cache
    cases(("prevap", "tnhusevp"), (:m0, :m0_pedmfx))...,
    # Union{1M,2M}+PrognosticEDMFX
    cases(("husraup", "hussnup"), :m1_pedmfx)...,
    # 0M+PrognosticEDMFX, NonEq+PrognosticEDMFX
    cases(("clwen", "clien"), (:m0_pedmfx, :m1_pedmfx))...,
    # 1M+PrognosticEDMFX
    cases(("husraen", "hussnen"), :m1_pedmfx)...,
    # "cdncup", "cdncen", "ncraup", "ncraen" (2M + PrognosticEDMFX) DISABLED
    # (CloudMicrophysics 0.37 compat) and moved to SKIP_CASES below.
    # cases(("cdncup", "cdncen", "ncraup", "ncraen"), :m2_pedmfx)...,
    # VerticalDiffusion, DecayWithHeightDiffusion, EDMF
    cases(("edt", "evu"), (:vd, :dwh, :m0_pedmfx))...,
    # Horizontal SGS-flux coefficients (EDMF only)
    cases(("lmixh", "edth", "evuh"), :m0_pedmfx_h)...,
    # GasPhaseChem + PrognosticEDMFX
    case("q_gas_A",   :chem_pedmfx),
    case("q_gas_Aup", :chem_pedmfx),

    # Mass-flux-weighted EDMF accumulations
    # (PrognosticEDMFX; default-off, 0 ULP perturbation when disabled)
    cases(
        (
            "rhoaaup", "mfaup", "mfaentr", "mfadetr", "mfataup",
            "mfadetrbuoy", "mfadetrbuoy0", "mfadetrmix", "mfadetrdiv",
            "mfaturbentr", "mfanegb", "mfabuoyup",
        ),
        :m0_pedmfx,
    )...,
    cases(("mfahusup", "mfahuslup", "mfahusiup"), (:m0_pedmfx, :m1_pedmfx))...,
    # 1M convective vs grid-scale surface precipitation & column production
    cases(("pr1mup", "pr1men", "prprod1mup", "prprod1men"), :m1_pedmfx)...,

    # ---------------------------------------------------------------------------
    # microphysics_diagnostics.jl
    # Grid-mean (mp1m_) needs 1M; updraft/environment need 1M + PrognosticEDMFX
    # ---------------------------------------------------------------------------
    cases(vec("mp1m_" .* string.(first.(CA.Diagnostics.MP1M_SOURCE_TERMS))), :m1)...,
    cases(vec("mp1mup_" .* string.(first.(CA.Diagnostics.MP1M_SOURCE_TERMS))), :m1_pedmfx)...,
    cases(vec("mp1men_" .* string.(first.(CA.Diagnostics.MP1M_SOURCE_TERMS))), :m1_pedmfx)...,
    cases(vec("mp1m_la_" .* string.(first.(CA.Diagnostics.MP1M_SOURCE_TERMS))), :m1)...,
    cases(vec("mp1mup_la_" .* string.(first.(CA.Diagnostics.MP1M_SOURCE_TERMS))), :m1_pedmfx)...,
    cases(vec("mp1men_la_" .* string.(first.(CA.Diagnostics.MP1M_SOURCE_TERMS))), :m1_pedmfx)...,
    cases(vec("mp1m_" .* string.(first.(CA.Diagnostics.MP1M_SPECIES_TENDENCIES))), (:m1, :m1_pedmfx))...,
    cases(vec("mp1mup_" .* string.(first.(CA.Diagnostics.MP1M_SPECIES_TENDENCIES))), :m1_pedmfx)...,
    cases(vec("mp1men_" .* string.(first.(CA.Diagnostics.MP1M_SPECIES_TENDENCIES))), :m1_pedmfx)...,
    case("uwdef", (:m0, :m1)),
    case("fneq", :m1_pedmfx),
]
#! format: on
#
# SKIP_CASES — out-of-scope diagnostic files:
#   - tracer_diagnostics.jl  : require tracer model (o3, mmr*, loadss)
#   - negative_scalars_diagnostics.jl : budget monitoring (hus_neg_sum, etc.)
# These are skipped here; their own test files should cover them.
#
# Also temporarily includes 2M-only diagnostics ("cdnc", "ncra", "cdncup",
# "cdncen", "ncraup", "ncraen") - DISABLED (CloudMicrophysics 0.37 compat):
# 2-moment microphysics is blocked by an `@assert` in `precomputed_quantities`
# (src/cache/precomputed_quantities.jl), so their `:m2`/`:m2_pedmfx` fixtures
# are unavailable. Move these back to VALID_CASES once 2M/2M+P3 compatibility
# with CloudMicrophysics 0.37 is restored.
#
SKIP_CASES = Set([
    # tracer_diagnostics.jl
    "loadss", "mmrbcpi", "mmrbcpo", "mmrdust", "mmrocpi", "mmrocpo",
    "mmrso4", "mmrss", "o3",
    # 2M-only (temporarily disabled, see note above)
    "cdnc", "ncra", "cdncup", "cdncen", "ncraup", "ncraen",
    # negative_scalars_diagnostics.jl
    "cli_max", "cli_min", "cli_neg_frac", "cli_neg_mean", "cli_neg_sum",
    "cli_pos_frac", "cli_pos_mean", "cli_pos_sum",
    "clw_max", "clw_min", "clw_neg_frac", "clw_neg_mean", "clw_neg_sum",
    "clw_pos_frac", "clw_pos_mean", "clw_pos_sum",
    "hus_max", "hus_min", "hus_neg_frac", "hus_neg_mean", "hus_neg_sum",
    "hus_pos_frac", "hus_pos_mean", "hus_pos_sum",
    "husra_max", "husra_min", "husra_neg_frac", "husra_neg_mean", "husra_neg_sum",
    "husra_pos_frac", "husra_pos_mean", "husra_pos_sum",
    "hussn_max", "hussn_min", "hussn_neg_frac", "hussn_neg_mean", "hussn_neg_sum",
    "hussn_pos_frac", "hussn_pos_mean", "hussn_pos_sum",
    # tendency_diagnostics.jl — debug-only, expensive per-sample (each runs a
    # full tendency evaluation). Exercised in single-column runs when the
    # `debug_tendency_diagnostics` config flag is enabled.
    CA.Diagnostics.tendency_debug_short_names()...,
])

# ---------------------------------------------------------------------------
# Exhaustiveness check
# — every name in ALL_DIAGNOSTICS must appear in exactly one table
# ---------------------------------------------------------------------------

@testset "All diagnostic variables are accounted for" begin
    all_names = Set(keys(CA.Diagnostics.ALL_DIAGNOSTICS))
    covered = Set(c.name for c in VALID_CASES) ∪ SKIP_CASES
    missing_ = setdiff(all_names, covered)
    unexpected_ = setdiff(covered, all_names)
    @test isempty(missing_)    # new diagnostic added without a test entry
    @test isempty(unexpected_) # stale entry (diagnostic was removed)
end

@testset "MP1M_SOURCE_TERMS lists every 1M process rate" begin
    rates = BMT.bulk_microphysics_tendencies(
        BMT.InstantaneousVerbose(), BMT.Microphysics1Moment(),
        CAP.microphysics_1m_params(params), CAP.thermodynamics_params(params),
        FT(1), FT(250), FT(0), FT(0.01), FT(1e-3), FT(1e-4), FT(1e-4), FT(1e-4),
    )
    rate_names = filter(name -> startswith(string(name), "S_"), collect(keys(rates)))
    @test sort(first.(CA.Diagnostics.MP1M_SOURCE_TERMS)) == sort(rate_names)
end

# ---------------------------------------------------------------------------
# Main test loop
# Each (name, key) pair becomes one @testset — key identifies the fixture.
# ---------------------------------------------------------------------------

@testset "$(c.name) [$(key)]" for c in VALID_CASES, key in c.keys
    (Y, p) = states[key]
    diag = getdiag(c.name)
    result = compute_diag(diag, Y, p)
    @test all(isfinite, field_data(result))
end

# The `:multicolumn` fixture repeats the `:dry` column, so each of its columns gives the
# single-column result
@testset "$(c.name) [multicolumn columns match dry]" for c in filter(
    c -> :dry in c.keys && :multicolumn in c.keys,
    VALID_CASES,
)
    diag = getdiag(c.name)
    single = Base.materialize(compute_diag(diag, states[:dry]...))
    multi = Base.materialize(compute_diag(diag, states[:multicolumn]...))
    n_columns = Spaces.ncolumns(axes(states[:multicolumn][1].c))
    if multi isa Fields.Field
        for h in 1:n_columns
            @test vec(parent(Fields.column(multi, 1, 1, h))) == vec(parent(single))
        end
    end
end

# ---------------------------------------------------------------------------
# Spot-checks for model-dispatch error paths
# (not subject to exhaustiveness — these are additional regression guards)
# ---------------------------------------------------------------------------

@testset "Model dispatch error paths" begin
    for name in ("hus", "hur", "husv", "clw", "cli", "hussfc",
        "evspsbl", "hfls", "lwp", "iwp", "clivi", "clwvi", "clvi",
        "prw", "hurvi", "husra", "hussn", "rwp",
        "cdnc", "ncra", "utendnogw", "vtendnogw", "fneq")
        @testset "$name errors on dry model" begin
            @test_throws Exception compute_diag(getdiag(name), Y_dry, p_dry)
        end
    end

    # Beres diagnostics error on dry model (no NOGW) and on NOGW without Beres source
    for name in ("nogw_beres_active", "nogw_Q0", "nogw_h_heat",
        "nogw_zbot", "nogw_ztop", "nogw_Q_conv")
        @testset "$name errors on dry model" begin
            @test_throws Exception compute_diag(getdiag(name), Y_dry, p_dry)
        end
        @testset "$name errors on NOGW without Beres" begin
            @test_throws Exception compute_diag(getdiag(name), Y_nogw, p_nogw)
        end
    end

    @testset "orog errors on column grid (no hypsography field)" begin
        @test_throws Exception compute_diag(getdiag("orog"), Y_dry, p_dry)
    end

    for name in ("cloudsat_tcc", "cloudsat_tcc2")
        @testset "$name requires enabled COSP" begin
            @test_throws ErrorException compute_diag(getdiag(name), Y_1m, p_1m)
        end
    end

    for name in ("lmixh", "edth", "evuh")
        @testset "$name errors on dry model" begin
            @test_throws Exception compute_diag(getdiag(name), Y_dry, p_dry)
        end
    end
    for name in ("edth", "evuh")
        @testset "$name errors without the horizontal-diffusivity cache" begin
            @test_throws Exception compute_diag(
                getdiag(name), Y_0m_pedmfx, p_0m_pedmfx,
            )
        end
    end

    for name in (
        "rhoaaup", "mfaup", "mfaentr", "mfadetr", "mfataup",
        "mfahusup", "mfahuslup", "mfahusiup",
        "pr1mup", "pr1men", "prprod1mup", "prprod1men",
    )
        @testset "$name errors on dry model" begin
            @test_throws Exception compute_diag(getdiag(name), Y_dry, p_dry)
        end
    end

    for name in ("pr1mup", "pr1men", "prprod1mup", "prprod1men")
        @testset "$name errors on 0M microphysics" begin
            @test_throws Exception compute_diag(
                getdiag(name), Y_0m_pedmfx, p_0m_pedmfx,
            )
        end
    end
end

@testset "COSP diagnostics expose persistent callback outputs" begin
    @test compute_diag(getdiag("cloudsat_tcc"), Y_1m_cosp, p_1m_cosp) ===
          p_1m_cosp.precomputed.cloudsat_tcc
    @test compute_diag(getdiag("cloudsat_tcc2"), Y_1m_cosp, p_1m_cosp) ===
          p_1m_cosp.precomputed.cloudsat_tcc2
end

@testset "mslp: reduction to mean sea level" begin
    mslp = CA.Diagnostics.mean_sea_level_pressure
    grav = CAP.grav(params)
    R_d = CAP.R_d(params)
    Γ = FT(6.5e-3)
    # p_L = p_sfc, so that T_sfc = T_L; the IFS series matches the closed-form
    # hypsometric equation for each lapse rate to within rtol = 1e-4
    p_sfc = FT(80_000)
    hypsometric(T_sfc, z_sfc, Γ) = p_sfc * (1 + Γ * z_sfc / T_sfc)^(grav / (R_d * Γ))
    @test mslp(p_sfc, p_sfc, FT(280), FT(0), grav, R_d) === p_sfc
    # standard lapse rate
    @test mslp(p_sfc, p_sfc, FT(270), FT(1500), grav, R_d) ≈
          hypsometric(FT(270), FT(1500), Γ) rtol = 1e-4
    # cold: T_sfc = 235 K is raised to 245 K
    @test mslp(p_sfc, p_sfc, FT(235), FT(3000), grav, R_d) ≈
          hypsometric(FT(245), FT(3000), Γ) rtol = 1e-4
    # warm: T_msl is capped at 290.5 K
    @test mslp(p_sfc, p_sfc, FT(285), FT(4500), grav, R_d) ≈
          hypsometric(FT(285), FT(4500), FT(5.5) / 4500) rtol = 1e-4
    # warm: T_sfc = 310 K is lowered to 300.25 K, and the column is isothermal
    @test mslp(p_sfc, p_sfc, FT(310), FT(500), grav, R_d) ≈
          p_sfc * exp(grav * 500 / (R_d * FT(300.25))) rtol = 1e-4

    # The :plane_topo atmosphere is horizontally uniform in altitude, so every
    # column, with surfaces between 80 m and 2 km, reduces to about the pressure
    # of the profile at z = 0. The profile's lapse rate below 2 km is not 6.5 K/km,
    # which allows a few hPa.
    (Y, p) = states[:plane_topo]
    result = Base.materialize(compute_diag(getdiag("mslp"), Y, p))
    z_sfc = Fields.level(Fields.coordinate_field(Y.f).z, Fields.half)
    @test maximum(parent(z_sfc)) > 1900
    profile = CA.Setups.DecayingTemperatureProfile{FT}(
        CAP.thermodynamics_params(params), FT(290), FT(220), FT(8e3),
    )
    p_sea_level = profile(CAP.thermodynamics_params(params), FT(0))[2]
    @test all(x -> isapprox(x, p_sea_level; rtol = 5e-3), parent(result))
end

# ---------------------------------------------------------------------------
# Pure-Julia helper: geometric_scaling (radiation_diagnostics.jl)
# Not a DiagnosticVariable, so not in ALL_DIAGNOSTICS.
# ---------------------------------------------------------------------------

@testset "geometric_scaling" begin
    gs = CA.Diagnostics.geometric_scaling
    R = FT(CAP.planet_radius(params))
    @test gs(FT(0), R) ≈ FT(1)   # scaling = 1 at surface
    @test gs(R, R) ≈ FT(4)   # (2R/R)² = 4
    @test gs(FT(10_000), R) > FT(1)
    @test isfinite(gs(FT(30_000), R))
end

@testset "tas: screen-level temperature of the surface flux solve" begin
    SC = CA.SurfaceConditions
    params = p_dry_mo.params
    thermo_params = CAP.thermodynamics_params(params)
    sf_params = CAP.surface_fluxes_params(params)
    surface_temp_params = CAP.surface_temp_params(params)
    grav = SC.SFP.grav(sf_params)
    cp_d = SC.TD.Parameters.cp_d(thermo_params)
    z_screen = FT(SC.SCREEN_HEIGHT)

    # The dry static energy s = cp_d T + g z (relative to the surface) at the
    # screen level, z0 + z_screen above the surface, lies between its surface
    # and first interior level values, at the fraction
    # r = (s_2m - s_sfc) / (s_int - s_sfc) ∈ [0, 1] of the heat profile.
    r(T_2m, T_sfc, T_int, z_int, z0) =
        (cp_d * (T_2m - T_sfc) + grav * (z0 + z_screen)) /
        (cp_d * (T_int - T_sfc) + grav * z_int)

    # On the full state, `tas` is the stored screen-level temperature
    (; sfc_conditions, ᶜT) = p_dry_mo.precomputed
    tas = vec(field_data(compute_diag(getdiag("tas"), Y_dry_mo, p_dry_mo)))
    @test tas == vec(parent(sfc_conditions.T_2m))
    T_sfc = vec(parent(sfc_conditions.T_sfc))
    T_int = vec(parent(Fields.level(ᶜT, 1)))
    z_int = vec(parent(Fields.level(Fields.coordinate_field(Y_dry_mo.c).z, 1)))
    @test all(0 .<= r.(tas, T_sfc, T_int, z_int, FT(0.05)) .<= 1)

    # Single surface points: which closures define a profile (its shape is
    # tested in SurfaceFluxes)
    sfc_local_geometry = Fields.field_values(
        Fields.local_geometry_field(Fields.level(Y_dry_mo.f, Fields.half)),
    )[]
    T_2m(scheme) =
        SC.surface_state_to_conditions(
            SC.SurfaceBoundaryOverrides(), scheme, FT(290), sfc_local_geometry,
            FT(285), FT(1.2), FT(0), FT(0), FT(0), FT(5), FT(0), FT(20),
            thermo_params, sf_params, surface_temp_params, CA.DryModel(), FT(0),
        ).T_2m
    T_2m_mo = T_2m(SC.MoninObukhov(; z0 = FT(0.05)))
    @test 0 < r(T_2m_mo, FT(290), FT(285), FT(20), FT(0.05)) < 1
    # Exchange coefficients and prescribed fluxes define no profile: the first
    # interior level temperature
    @test T_2m(SC.ExchangeCoefficients(; Cd = FT(1e-3), Ch = FT(1e-3))) == FT(285)
    @test T_2m(SC.MoninObukhov(; z0 = FT(0.05), shf = FT(10), ustar = FT(0.28))) ==
          FT(285)
    @test T_2m(SC.MoninObukhov(; z0 = FT(0.05), θ_flux = FT(8e-3), ustar = FT(0.28))) ==
          FT(285)
end

@testset "Zero-allocation 3D process-tendency diagnostics" begin
    out_c = copy(p_1m_pedmfx.precomputed.ᶜT)
    mat_into!(out, bc) = (Base.materialize!(out, bc); nothing)
    mp_terms = (
        "S_phase_change_vap_lcl",
        "S_phase_change_vap_icl",
        "S_acnv_lcl_rai",
        "S_acnv_icl_sno",
        "S_accr_lcl_rai",
        "S_accr_icl_sno",
        "S_accr_rai_sno_cold",
        "S_phase_change_vap_rai",
        "S_phase_change_vap_sno",
        "S_freeze_lcl_icl",
    )
    sp_terms = ("dq_lcl_dt", "dq_icl_dt", "dq_rai_dt", "dq_sno_dt")
    process_names = (
        "detr_q_tot",
        "detr_q_lcl",
        "detr_q_icl",
        ("mp1m_" .* mp_terms)...,
        ("mp1mup_" .* mp_terms)...,
        ("mp1men_" .* mp_terms)...,
        ("mp1m_la_" .* mp_terms)...,
        ("mp1mup_la_" .* mp_terms)...,
        ("mp1men_la_" .* mp_terms)...,
        ("mp1m_" .* sp_terms)...,
        ("mp1mup_" .* sp_terms)...,
        ("mp1men_" .* sp_terms)...,
    )
    for name in process_names
        f = getdiag(name).compute
        bc = f(Y_1m_pedmfx, p_1m_pedmfx, 0)
        mat_into!(out_c, bc)
        allocs = @allocated mat_into!(out_c, bc)
        @test allocs == 0
    end
    # Verify grid-mean mass weighting: detr_q_* == (ρa¹ * detr¹ * q_*¹) / ρ
    detr_1 = copy(out_c)
    mat_into!(detr_1, getdiag("detr").compute(Y_1m_pedmfx, p_1m_pedmfx, 0))
    ρa_1 = Y_1m_pedmfx.c.sgsʲs.:(1).ρa
    ρ_gm = Y_1m_pedmfx.c.ρ
    for (diag_name, q_1) in (
        (
            "detr_q_tot",
            CA.ᶜdraft_thermo_tuples(Y_1m_pedmfx, p_1m_pedmfx).ᶜq_tot_nonnegʲs.:(1),
        ),
        ("detr_q_lcl", Y_1m_pedmfx.c.sgsʲs.:(1).q_lcl),
        ("detr_q_icl", Y_1m_pedmfx.c.sgsʲs.:(1).q_icl),
    )
        mat_into!(out_c, getdiag(diag_name).compute(Y_1m_pedmfx, p_1m_pedmfx, 0))
        expected = copy(out_c)
        @. expected = ρa_1 * detr_1 * q_1 / ρ_gm
        @test parent(out_c) ≈ parent(expected)
    end
    # Verify applied species tendencies:
    # 1. Grid-mean mp1m_dq_*_dt ==
    #    (ρa⁰ * mp1men_dq_*_dt + ρa¹ * mp1mup_dq_*_dt) / ρ
    tm = p_1m_pedmfx.atmos.turbconv_model
    gm_sp = copy(out_c)
    en_sp = copy(out_c)
    up_sp = copy(out_c)
    expected_gm = copy(out_c)
    for sp in sp_terms
        mat_into!(gm_sp, getdiag("mp1m_$(sp)").compute(Y_1m_pedmfx, p_1m_pedmfx, 0))
        mat_into!(en_sp, getdiag("mp1men_$(sp)").compute(Y_1m_pedmfx, p_1m_pedmfx, 0))
        mat_into!(up_sp, getdiag("mp1mup_$(sp)").compute(Y_1m_pedmfx, p_1m_pedmfx, 0))
        @. expected_gm =
            (CA.ρa⁰(ρ_gm, Y_1m_pedmfx.c.sgsʲs, tm) * en_sp + ρa_1 * up_sp) / ρ_gm
        @test parent(gm_sp) ≈ parent(expected_gm)
    end
    # 2. Updraft LinearizedAverageVerbose sum matches applied mp1mup_dq_*_dt
    eval_up_la(term) = begin
        tmp = copy(out_c)
        mat_into!(tmp, getdiag("mp1mup_la_$(term)").compute(Y_1m_pedmfx, p_1m_pedmfx, 0))
        vec(Array(parent(tmp)))
    end
    eval_up_sp(sp) = begin
        tmp = copy(out_c)
        mat_into!(tmp, getdiag("mp1mup_$(sp)").compute(Y_1m_pedmfx, p_1m_pedmfx, 0))
        vec(Array(parent(tmp)))
    end
    dql_la =
        eval_up_la("S_phase_change_vap_lcl") .- eval_up_la("S_acnv_lcl_rai") .-
        eval_up_la("S_accr_lcl_rai") .- eval_up_la("S_accr_lcl_sno_cold") .-
        eval_up_la("S_accr_lcl_sno_warm") .+ eval_up_la("S_melt_icl_lcl") .-
        eval_up_la("S_freeze_lcl_icl")
    dqi_la =
        eval_up_la("S_phase_change_vap_icl") .- eval_up_la("S_acnv_icl_sno") .-
        eval_up_la("S_accr_icl_rai") .- eval_up_la("S_accr_melt_icl_rai") .-
        eval_up_la("S_accr_icl_sno") .- eval_up_la("S_melt_icl_lcl") .+
        eval_up_la("S_freeze_lcl_icl")
    dqr_la =
        eval_up_la("S_acnv_lcl_rai") .+ eval_up_la("S_accr_lcl_rai") .+
        eval_up_la("S_accr_lcl_sno_warm") .+ eval_up_la("S_accr_melt_lcl_sno") .-
        eval_up_la("S_accr_freeze_icl_rai") .- eval_up_la("S_accr_rai_sno_cold") .+
        eval_up_la("S_accr_melt_icl_rai") .+ eval_up_la("S_accr_melt_rai_sno") .+
        eval_up_la("S_phase_change_vap_rai") .+ eval_up_la("S_melt_sno_rai")
    dqs_la =
        eval_up_la("S_acnv_icl_sno") .+ eval_up_la("S_accr_lcl_sno_cold") .-
        eval_up_la("S_accr_melt_lcl_sno") .+ eval_up_la("S_accr_icl_rai") .+
        eval_up_la("S_accr_freeze_icl_rai") .+ eval_up_la("S_accr_icl_sno") .+
        eval_up_la("S_accr_rai_sno_cold") .- eval_up_la("S_accr_melt_rai_sno") .+
        eval_up_la("S_phase_change_vap_sno") .- eval_up_la("S_melt_sno_rai")
    @test isapprox(dql_la, eval_up_sp("dq_lcl_dt"); atol = 1e-14, rtol = 1e-12)
    @test isapprox(dqi_la, eval_up_sp("dq_icl_dt"); atol = 1e-14, rtol = 1e-12)
    @test isapprox(dqr_la, eval_up_sp("dq_rai_dt"); atol = 1e-14, rtol = 1e-12)
    @test isapprox(dqs_la, eval_up_sp("dq_sno_dt"); atol = 1e-14, rtol = 1e-12)
end

@testset "Initial temperature perturbation (SplitMix64 Rademacher)" begin
    ᶜT_base = copy(p_sphere.precomputed.ᶜT)
    ᶜT_work = copy(ᶜT_base)

    # 1. A = 0 leaves T bitwise unchanged and returns nothing
    res_zero = CA.Setups.apply_initial_temperature_perturbation!(ᶜT_work, FT(0), 1)
    @test isnothing(res_zero)
    @test parent(ᶜT_work) == parent(ᶜT_base)

    # 2. A > 0 gives |δT| == A at every node before DSS
    A = FT(1e-4)
    ᶜT_work .= ᶜT_base
    ᶜT_unpert = CA.Setups.apply_initial_temperature_perturbation!(
        ᶜT_work,
        A,
        1;
        apply_dss = false,
    )
    @test parent(ᶜT_unpert) == parent(ᶜT_base)
    δT_nodss = Array(parent(ᶜT_work) .- parent(ᶜT_unpert))
    ulp_T = eps(maximum(abs, parent(ᶜT_unpert)))
    @test all(x -> isapprox(abs(x), A; atol = ulp_T), δT_nodss)
    @test any(>(0), δT_nodss) && any(<(0), δT_nodss)

    # 3. Sign field matches for identical coordinates and differs across seeds
    coord_a = (; lat = FT(23.4567), long = FT(-145.6789))
    coord_b = (; lat = FT(23.4567), long = FT(-145.6789))
    for lvl in 1:5, seed in 1:3
        @test CA.Setups._rademacher_δT(coord_a, lvl, seed, A) ==
              CA.Setups._rademacher_δT(coord_b, lvl, seed, A)
    end
    ᶜT_m1 = copy(ᶜT_base)
    ᶜT_m2 = copy(ᶜT_base)
    ᶜT_m1_dup = copy(ᶜT_base)
    CA.Setups.apply_initial_temperature_perturbation!(ᶜT_m1, A, 1)
    CA.Setups.apply_initial_temperature_perturbation!(ᶜT_m2, A, 2)
    CA.Setups.apply_initial_temperature_perturbation!(ᶜT_m1_dup, A, 1)
    @test parent(ᶜT_m1) == parent(ᶜT_m1_dup)
    @test parent(ᶜT_m1) != parent(ᶜT_m2)
end

@noinline function _mf_mat_alloc!(out, bc)
    Base.materialize!(out, bc)
    return @allocated Base.materialize!(out, bc)
end

@noinline function _mf_call_alloc!(f::F, Y, p) where {F}
    f(Y, p, 0)
    return @allocated f(Y, p, 0)
end

@testset "EDMF mass-flux diagnostics: allocs, identities, default-off" begin
    # Scalar kernel helpers remain Float32/Float64 type-stable.
    for T in (Float32, Float64)
        @test @inferred(
            CA.Diagnostics._sfc_updraft_precip_pair(
                T(1), T(0.1), T(1e-4), T(4), T(1e-4), T(1),
            )
        ) isa T
        @test @inferred(
            CA.Diagnostics._sfc_env_precip_pair(
                T(1), T(0.1), T(3e-4), T(4), T(1e-4), T(4),
                T(2e-4), T(1), T(1e-4), T(1),
            )
        ) isa T
    end

    out_c = copy(p_1m_pedmfx.precomputed.ᶜT)

    # 1. 0 B CPU allocations for lazy 3D mass-flux-weighted EDMF diagnostics
    #    and `fneq`.
    for name in (
        "rhoaaup", "mfaup", "mfaentr", "mfadetr", "mfataup",
        "mfahusup", "mfahuslup", "mfahusiup", "fneq",
    )
        f = getdiag(name).compute
        bc = f(Y_1m_pedmfx, p_1m_pedmfx, 0)
        @test _mf_mat_alloc!(out_c, bc) == 0
    end
    fneq_vals = Array(
        parent(Base.materialize(getdiag("fneq").compute(Y_1m_pedmfx, p_1m_pedmfx, 0))),
    )
    @test all(isfinite, fneq_vals)
    @test all(x -> zero(FT) <= x <= one(FT), fneq_vals)

    # 2. 0 B CPU allocations for 1M precipitation diagnostics after warmup.
    for name in ("pr1mup", "pr1men", "prprod1mup", "prprod1men")
        f = getdiag(name).compute
        @test _mf_call_alloc!(f, Y_1m_pedmfx, p_1m_pedmfx) == 0
    end

    # 3. Algebraic identities on :m1_pedmfx and :m0_pedmfx
    ρa_1 = (Y_1m_pedmfx.c.sgsʲs.:1).ρa
    @test getdiag("rhoaaup").compute(Y_1m_pedmfx, p_1m_pedmfx, 0) === ρa_1
    for (mfa_name, raw_name) in (
        ("mfaup", "waup"),
        ("mfaentr", "entr"),
        ("mfadetr", "detr"),
        ("mfataup", "taup"),
        ("mfahusup", "husup"),
        ("mfahuslup", "clwup"),
        ("mfahusiup", "cliup"),
    )
        mfa_val = Array(
            parent(
                Base.materialize(
                    getdiag(mfa_name).compute(Y_1m_pedmfx, p_1m_pedmfx, 0),
                ),
            ),
        )
        raw_val = Array(
            parent(
                Base.materialize(
                    getdiag(raw_name).compute(Y_1m_pedmfx, p_1m_pedmfx, 0),
                ),
            ),
        )
        @test mfa_val ≈ Array(parent(ρa_1)) .* raw_val
    end
    for (mfa_name, raw_name) in (("mfahuslup", "clwup"), ("mfahusiup", "cliup"))
        mfa_val = Array(
            parent(
                Base.materialize(
                    getdiag(mfa_name).compute(Y_0m_pedmfx, p_0m_pedmfx, 0),
                ),
            ),
        )
        raw_val = Array(
            parent(
                Base.materialize(
                    getdiag(raw_name).compute(Y_0m_pedmfx, p_0m_pedmfx, 0),
                ),
            ),
        )
        @test mfa_val ≈ Array(parent((Y_0m_pedmfx.c.sgsʲs.:1).ρa)) .* raw_val
    end

    # 4. Non-zero 1M convective vs environment precipitation decomposition
    (Y_pr, p_pr) = build_state_cache(FT, model_1m_pedmfx; grid = column)
    @. (Y_pr.c.sgsʲs.:1).ρa = FT(0.1)
    @. (Y_pr.c.sgsʲs.:1).q_rai = FT(2e-4)
    @. (Y_pr.c.sgsʲs.:1).q_sno = FT(1e-4)
    @. (Y_pr.c.sgsʲs.:1).q_lcl = FT(3e-4)
    @. (Y_pr.c.sgsʲs.:1).q_icl = FT(1e-4)
    @. Y_pr.c.ρq_rai = FT(5e-4)
    @. Y_pr.c.ρq_sno = FT(3e-4)
    @. Y_pr.c.ρq_lcl = FT(6e-4)
    @. Y_pr.c.ρq_icl = FT(2e-4)
    CA.set_precomputed_quantities!(
        Y_pr, p_pr, FT(0); update_precip_velocities = true,
    )

    pr_up = copy(getdiag("pr1mup").compute(Y_pr, p_pr, 0))
    pr_en = copy(getdiag("pr1men").compute(Y_pr, p_pr, 0))
    @test all(<(0), parent(pr_up))
    @test all(<(0), parent(pr_en))
    sfc_space = axes(pr_up)
    _sfc_lev = CA.Diagnostics._sfc_lev
    int_J = _sfc_lev(Fields.local_geometry_field(Y_pr.c).J, sfc_space)
    sfc_J = Fields.level(Fields.local_geometry_field(Y_pr.f).J, Fields.half)
    (; ᶜwᵣ, ᶜwₛ, ᶜwₗ, ᶜwᵢ) = p_pr.precomputed
    pr_gm_expected = @. -(int_J / sfc_J) * (
        max(zero(FT), $(_sfc_lev(Y_pr.c.ρq_rai, sfc_space))) * $(_sfc_lev(ᶜwᵣ, sfc_space)) +
        max(zero(FT), $(_sfc_lev(Y_pr.c.ρq_sno, sfc_space))) * $(_sfc_lev(ᶜwₛ, sfc_space)) +
        max(zero(FT), $(_sfc_lev(Y_pr.c.ρq_lcl, sfc_space))) * $(_sfc_lev(ᶜwₗ, sfc_space)) +
        max(zero(FT), $(_sfc_lev(Y_pr.c.ρq_icl, sfc_space))) * $(_sfc_lev(ᶜwᵢ, sfc_space))
    )
    @test Array(parent(pr_up) .+ parent(pr_en)) ≈ Array(parent(pr_gm_expected))

    prprod_up = copy(getdiag("prprod1mup").compute(Y_pr, p_pr, 0))
    prprod_en = copy(getdiag("prprod1men").compute(Y_pr, p_pr, 0))
    ᶜdq_rai_gm = getdiag("mp1m_dq_rai_dt").compute(Y_pr, p_pr, 0)
    ᶜdq_sno_gm = getdiag("mp1m_dq_sno_dt").compute(Y_pr, p_pr, 0)
    ᶜsum_prod = p_pr.scratch.ᶜtemp_scalar
    @. ᶜsum_prod = -(Y_pr.c.ρ) * (ᶜdq_rai_gm + ᶜdq_sno_gm)
    expected_prod = copy(p_pr.scratch.ᶠtemp_field_level)
    Operators.column_integral_definite!(expected_prod, ᶜsum_prod)
    @test Array(parent(prprod_up) .+ parent(prprod_en)) ≈
          Array(parent(expected_prod))

    # 5. Default-off: the mass-flux diagnostics stay out of defaults, and
    #    stepping with defaults on matches diagnostics=false at 0 ULP.
    mf_names = Set((
        "rhoaaup", "mfaup", "mfaentr", "mfadetr", "mfataup",
        "mfahusup", "mfahuslup", "mfahusiup",
        "pr1mup", "pr1men", "prprod1mup", "prprod1men", "fneq",
    ))
    model_mf = CA.AtmosModel(column; model_1m_pedmfx...)
    defaults_1m = CA.Diagnostics.default_diagnostics(
        model_mf, 86400 * 10, DateTime(2010, 1, 1), 0;
        output_writer = CA.Diagnostics.DictWriter(), topography = false,
    )
    default_short_names = Set(d.variable.short_name for d in defaults_1m)
    @test isempty(intersect(mf_names, default_short_names))

    mktempdir() do tmpdir
        sim_nodef = CA.AtmosSimulation(
            model_mf; dt = FT(20), t_end = FT(40),
            output_dir = joinpath(tmpdir, "nodef"), default_callbacks = false,
            diagnostics = CA.DiagnosticsConfig(; default = false),
        )
        sim_def = CA.AtmosSimulation(
            model_mf; dt = FT(20), t_end = FT(40),
            output_dir = joinpath(tmpdir, "def"), default_callbacks = false,
            diagnostics = CA.DiagnosticsConfig(; default = true),
        )
        CA.solve_atmos!(sim_nodef)
        CA.solve_atmos!(sim_def)
        @test parent(sim_nodef.integrator.u) == parent(sim_def.integrator.u)
    end
end

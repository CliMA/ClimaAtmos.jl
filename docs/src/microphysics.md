# Microphysics

## Source terms

Sources from cloud microphysics ``\mathcal{S}`` represent the transfer of mass
between different water categories such as cloud water, cloud ice or precipitation,
as well as the latent heat release due to phase changes.
The model supports three active cloud microphysics and precipitation
representations:

  - equilibrium cloud formation coupled with a 0-moment microphysics scheme,
  - nonequilibrium cloud formation coupled with a 1-moment microphysics scheme
    representing both liquid and ice phase precipitation,
  - nonequilibrium cloud formation coupled with a 2-moment microphysics scheme
    representing liquid phase precipitation.

The 2-moment warm-rain plus P3 ice scheme (`microphysics_model: "2MP3"`) is
currently not supported by the coupled microphysics sweep and raises an
`ArgumentError`.

The equilibrium 0-moment option does not introduce any microphysics variables beyond ``\rho q_{tot}``.
The cloud condensate and phase partitioning are diagnosed using saturation adjustment
and the 0-moment microphysics provides a sink on total water due to precipitation.
Precipitation is immediately removed from the computational domain, except for the part
that evaporates or sublimates below cloud. This evaporation is a model option, set
in the YAML config with `precipitation_evaporation_0m: "Kessler"` (default `~`, off;
the option is only valid with `microphysics_model: "0M"`). When it is on, the
`precipitation_evaporation_*` parameters are read (their ClimaParams defaults, e.g.
`precipitation_evaporation_coefficient = 1.36e-4` [1/s], unless they are set in the
parameter TOML; the run errors if the coefficient is not positive). The 0-moment sweep
of `step_coupled_microphysics_sedimentation!` then scans each column top-down: each
cell removes its condensate excess into the falling flux and takes up the evaporation
of the flux from above, limited by that flux and by wet-bulb cooling. The excess decays
with the timescale `precipitation_timescale` ``\tau``, so a step ``\Delta t`` removes
the fraction ``1 - e^{-\Delta t / \tau}`` of it, bounded by a third of the total
water. The evaporation goes to the grid mean, and with `PrognosticEDMFX` it is computed
from the environment state, so the environment takes it up. The scan also tracks the
energy the falling precipitation was removed from the air with; evaporated water returns
the flux-mean specific energy of its phase, so precipitation that evaporates entirely
leaves no energy flux at the surface, and the surface water and energy fluxes are the
column integrals of the removal less the evaporation.
With `PrognosticEDMFX`, updraft condensate precipitates on its own timescale,
`precipitation_timescale_updraft_ratio` times `precipitation_timescale`
(the default ratio is 1).
The nonequilibrium 1-moment option expands the state vector by four microphysics tracers:
cloud liquid water, cloud ice, rain and snow ``(q_{liq}, q_{ice}, q_{rai}, q_{sno})``;
in the state vector these are `ρq_lcl`, `ρq_icl`, `ρq_rai`, and `ρq_sno`.
The nonequilibrium 2-moment option expands the state vector by six microphysics tracers:
cloud liquid and cloud ice mass, rain and snow mass, and cloud droplet and rain drop
number concentrations ``(q_{liq}, q_{ice}, q_{rai}, q_{sno}, N_{liq}, N_{rai})``,
the last two carried as `ρn_lcl` and `ρn_rai`.
Ice and snow are carried but their 2-moment microphysical sources are currently zero;
only warm-rain processes are active. Two-moment microphysics does not use SGS
quadrature and requires `use_sgs_quadrature: false` (or `sgs_distribution: "mean"`
in direct model construction).

All microphysics mass tracers are part of the working fluid
and are defined as a ratio of the tracer mass over the mass of the working fluid.
The different cloud and precipitation source terms are provided by
[CloudMicrophysics.jl](https://github.com/CliMA/CloudMicrophysics.jl) library
and are defined as the change of mass normalized by the mass of the working fluid.
See the [CloudMicrophysics.jl docs](https://clima.github.io/CloudMicrophysics.jl/dev/)
for more details.

Consider the transition ``x \rightarrow y``, where ``x`` and ``y`` can be any
of the microphysics tracers:

```math
\mathcal{S}_{x \rightarrow y} := \frac{\frac{dm_x}{dt}}{m_{dry} + m_{vap} + m_{liq} + m_{ice} + m_{rai} + m_{sno}}
```

If ``\mathcal{S}_{x \rightarrow y}`` is a sink of ``q_{tot}`` from the 0-moment scheme,
it has a corresponding sink on density and energy:

```math
\frac{d}{dt} \rho =
\frac{d}{dt} \rho q_{tot} =
\rho \mathcal{S}_{x \rightarrow y}
```

```math
\frac{d}{dt} \rho e = \rho \mathcal{S}_{x \rightarrow y} (I_{y} + \Phi)
```

where ``I_{y}`` is the internal energy of the ``y`` phase.

In nonequilibrium cloud formation and the 1-moment and 2-moment schemes,
since all microphysics tracers are part of the working fluid,
microphysics sources do not introduce corresponding sources/sinks of
total water, density or total energy.

!!! note

    In the above derivations, we assume that the volume
    of the working fluid is constant (not the pressure).

### Autoconversion velocity of the PROPHET environment

The `Kessler1M` rain autoconversion blends its threshold and timescale between
quiescent (stratiform) and convective values with the factor
``w_+^2 / (w_+^2 + w_0^2)``, where ``w_+ = \max(w, 0)`` is the upward velocity
of the subdomain for which the rate is evaluated. With `PrognosticEDMFX`, each
updraft takes its own velocity ``w^j`` and the environment its velocity
``w^0``. The environment descends where updrafts rise, so cloud liquid that
updrafts detrain into it converts to rain at the quiescent values. Two
provisional parameters let it convert at convective values: the environment
autoconversion is evaluated at

```math
w^0_{mp} = \max\!\left( w^0, \; f_{neq} \left( c_w w_{up} + w_d \right) \right),
\qquad
w_{up} = \frac{\sum_j a^j \max(w^j, 0)}{\max\!\left( \sum_j a^j, \, a_{\min} \right)},
\qquad
f_{neq} = \frac{\left( q_c^0 - q_{c,eq}^0 \right)_+}{q_c^0} .
```

Here, ``w_{up}`` is the area-weighted mean updraft velocity of the cell, and
``f_{neq}`` is the fraction of the environment cloud condensate
``q_c^0 = q_{liq}^0 + q_{ice}^0`` in excess of the equilibrium condensate
``q_{c,eq}^0`` of the subgrid saturation-excess distribution (see
[PROPHET: Closures](prophet_closures.md)). Cloud liquid relaxes to equilibrium
within its condensation timescale, so an excess persists where detrainment
supplies it: ``f_{neq} \approx 0`` in a stratocumulus deck, and
``f_{neq} \approx 1`` for condensate detrained into a subsaturated cumulus
layer. The weight ``c_w`` (`sgs_env_autoconversion_updraft_velocity_weight`)
scales the updraft velocity, and ``w_d``
(`sgs_env_autoconversion_detrained_velocity`) is the velocity of detrained
condensate that has outlived its drafts. Both are zero by default, which
recovers ``w^0``.

The excess ``q_c^0 - q_{c,eq}^0`` is the vapor deficit of the environment; for
a narrow distribution with a saturated mean, it equals
``q_{sat}^0 - q_{vap}^0``. It is independent of the phase partition of the
condensate, so cloud ice, which relaxes more slowly than cloud liquid, enters
``f_{neq}`` through the total ``q_c^0``. Where the excess is positive, the
vapor is subsaturated with respect to liquid, and cloud liquid evaporates
within its condensation timescale unless detrainment supplies it.

In a descending environment, the blending factor of the autoconversion is
``x^2 / (1 + x^2)`` with ``x = f_{neq} (c_w w_{up} + w_d) / w_0``. It is
quadratic in ``f_{neq}`` for ``x \ll 1`` and reaches one half at
``f_{neq} = w_0 / (c_w w_{up} + w_d)``. The parameters ``c_w`` and ``w_d``
hence act relative to the velocity scale ``w_0``
(`rain_autoconversion_velocity_scale`): values that take
``c_w w_{up} + w_d`` far above ``w_0`` turn the blending into a switch at
small ``f_{neq}``.

## Sedimentation

All microphysics tracers sediment with a bulk (group) sedimentation velocity.
The sedimentation velocity can be parameterized via CloudMicrophysics.jl or
specified as a fixed value for each tracer.

Cloud condensate that fills only part of a cell is more concentrated within the
cloud than in the cell mean, and its particles are larger and fall faster: the
1-moment velocities of cloud liquid (Stokes) and cloud ice (Chen et al., 2022)
take the mean particle size from the specific humidity and the prescribed
number concentration of cloudy air. With the parameter `sgs_cloud_sedimentation_cf_floor` set below
its default of 1, these velocities are evaluated at the in-cloud specific
humidity `q / clamp(CF, c_min, 1)`, where `CF` is the cloud fraction and
`c_min` is the value of the parameter. The velocity multiplies the mean
condensate, so the sedimentation flux is the in-cloud flux weighted by the
cloud fraction. With `PrognosticEDMFX`, `q` and `CF` are those of the
environment; the updrafts sediment cloud condensate at their own mean specific
humidity.

Under SGS quadrature, the one-moment microphysics places a fraction of the rain
and snow on a subgrid precipitation shaft (`sgs_precip_incloud_fraction`,
`sgs_precip_fraction_floor`), and the two species sediment at the mass-weighted
mean of the terminal velocities in the shaft and in the rest of the cell
(`_placed_terminal_velocity_1m`). Because the terminal velocity increases
with the specific humidity of the species, precipitation concentrated in the
shaft falls faster than the same mass spread over the cell.

Sedimentation is integrated per column in the post-ARK coupled
microphysics-sedimentation sweep (`step_coupled_microphysics_sedimentation!`),
from the top cell down. Each cell loses its content by sedimentation as a decay
at the rate ``w / \Delta z``, which the 1-moment sweep integrates over the step
and the 2-moment sweep over each of its substeps, so both are positive at any
sedimentation Courant number. Because all tracers are part of
the working fluid, their sedimentation produces corresponding mass and
total-energy fluxes, surface precipitation diagnostics (`surface_rain_flux`,
`surface_snow_flux`, `col_integrated_precip_energy_tendency`), and precipitation
energy and mass exchange for `SlabOceanTemperature`.

!!! note

    We assume that all microphysics tracers are at ambient air temperature.
    A more accurate treatment would assume that sedimenting condensate is
    at the wet-bulb temperature.

## Stability and positivity

Microphysics tracers and water vapor should remain non-negative throughout the
simulation. The model numerics, however, may produce small negative undershoots
from:

  - dispersive oscillations in high-order horizontal spectral-element transport,
  - unlimited vertical transport (`grid_mean_upwinding` set to `third_order`),
  - fourth-order hyperdiffusion,
  - large downward surface moisture fluxes (dew) over a single column substep.

ClimaAtmos keeps water non-negative with conservative mechanisms that run after
the ARK stages of each step:

### Vertical scalar transport

Post-ARK vertical scalar transport (`step_vertical_scalar_transport!`; see
[Implicit Solver](implicit_solver.md#Post-ARK-Lie-split-column-physics)) keeps
water non-negative under `vanleer_limiter` (the default) and `first_order`. When
prognostic condensates are present, water vapor
``\rho q_{vap} = \rho q_{tot} - \sum_c \rho q_c`` and each condensate
``\rho q_c`` advance with independent Zalesak FCT face limiters and recombine as
``\rho q_{tot} = \rho q_{vap} + \sum_c \rho q_c``, guaranteeing
``q_{vap} \ge 0``, ``q_c \ge 0``, and ``\sum_c q_c \le q_{tot}``. For every
non-negative species, the Zalesak lower bound is clamped to
``\chi_{\min} = \max(\chi_{\min}, 0)``, so incoming negative undershoots stay
bounded without letting antidiffusive fluxes drive non-negative cells below
zero. Under `PrognosticEDMFX` with an SGS mass flux, the two-stream column sweep
limits ``q_t - q_r - q_s``, ``q_l``, and ``q_i`` separately and then limits the
inferred vapor correction (see
[Discretization and Time Stepping](prophet_numerics.md)).

Selecting `grid_mean_upwinding` as `third_order` disables the Zalesak
limiter. For moist models, `args_integrator` emits a warning when it is
selected;
prefer `vanleer_limiter` or `first_order` for positive, monotone vertical
transport.

### Standalone surface-moisture sink capping

In standalone simulations (where surface fluxes are not supplied by an external
coupler), downward surface moisture sinks in the lowest model level are capped
against the available first-level effective total water mass over the column
substep, with a consistent adjustment to the surface enthalpy flux so
atmosphere and slab-ocean energy conservation remain exact. In coupled runs
(`ClimaCoupler.jl`), the coupler's surface moisture flux is left unmodified to
preserve atmosphere–surface flux conservation, and any undershoot is absorbed
conservatively by column water repair.

### Conservative column water repair

`repair_column_water_conservatively!` (`water_repair.jl`) is controlled by the
type-parameterized `AtmosNumerics.column_water_repair` switch (YAML key
`column_water_repair`: `true` by default, or `false` to disable both column
water repair and post-FCT downward borrowing in the EDMF scalar sweeps at
compile time). When enabled, it
runs once after turbulence/diffusion on every substep and once again after
coupled microphysics and sedimentation on every substep where microphysics runs
(`if run_micro`), reusing the already-current cached kinetic energy
(`refresh_kinetic = false`) at both sites.

Repair proceeds in two steps:

 1. *Downward ``\rho q_{tot}`` borrowing*: any cells with negative total water
    (``\rho q_{tot} < 0``) borrow from the nearest positive-``\rho q_{tot}``
    donor cells below (search downward only, `donor < receiver`), drawing
    donor vapor first and donor condensate only when vapor is exhausted. The
    update adjusts ``\rho`` so dry-air density ``\rho_d`` is unchanged in every
    cell and transfers the matching donor water energy so
    ``\int \rho_d\,dz``, ``\int \rho q_{tot}\,dz``, and
    ``\int \rho e_{tot}\,dz`` are conserved. Levels strictly above the highest
    ``\rho q_{tot} < 0`` cell remain untouched.
 2. *Local phase change*: for non-equilibrium microphysics, negative condensate
    densities (and 2M number densities) are clamped to zero and condensates
    (and 2M numbers) are rescaled locally wherever
    ``\sum \rho q_c > \max(0, \rho q_{tot})`` at fixed
    ``(\rho, \rho q_{tot}, \rho e_{tot})``, enforcing ``\rho q_c \ge 0`` and
    ``\rho q_{vap} \ge 0`` in every cell with ``\rho q_{tot} \ge 0`` without
    moving mass between levels.

Because the donor search is strictly downward, a ``\rho q_{tot} < 0`` deficit
at the bottom cell (``k = 1``, e.g., from unmodified coupled surface fluxes or
horizontal transport) or any deficit with no positive donor below it cannot be
filled; covered deficits can also retain ``O(\mathrm{eps})`` rounding residuals
in `Float32`. Any remaining post-repair column-integrated deficit per unit
surface area [kg m⁻²] is written to `p.precomputed.col_unrepaired_water_deficit`
(diagnostic short name `uwdef`); the repair creates no water. Each repair call
overwrites the field (under `column_water_repair: false`, the repair is a no-op and
`uwdef` stays zero), so an output sample holds the deficit of the last repair of
the step.

### Exponential integration of microphysics sinks

Microphysical processes can produce large negative tendencies (sinks) for
tracer variables. The coupled sweep writes each sink as a decay of its donor
species and integrates the decays together with sedimentation, so a sink
removes at most what its donor holds. The cell step is `coupled_step` of
`CloudMicrophysics.MicrophysicsSolvers`, at fixed density and energy for
the grid mean and EDMF environment and at fixed pressure and enthalpy for the
EDMF updraft: with `Microphysics1Moment()` for the 1-moment species and with
`Microphysics2Moment()` for cloud liquid and rain of the 2-moment scheme. Both cell
steps enforce the cell vapor budget (including floating-point rounding guards),
keeping post-step condensate, sedimentation outflow, and water vapor
non-negative at arbitrary sedimentation Courant numbers.

### Coupled microphysics and sedimentation

In `step_coupled_microphysics_sedimentation!`
(`coupled_microphysics_sweep.jl`), microphysical phase changes and
sedimentation are solved jointly per column in a top-down sweep. For 1-moment
microphysics, cloud condensation, sublimation, and precipitation formation
solve together with sedimentation in one cell step. Under `PrognosticEDMFX`,
the updraft cell step omits the formation of cloud liquid and ice from vapor,
which the updraft scalar transport of the EDMF step integrates.

For 1-moment subgrid-scale quadrature (`SGSQuadrature`),
`_CompactConditionalRule` (`conditional_nodes.jl`) specifies up to eight
saturation-excess nodes, two per conditional interval. The scheme skips
zero-weight nodes and splits each node whose temperature range spans freezing
into a warm and a cold node. It then adjusts the nodes to conserve cell water
and energy (see [Projected quadrature nodes](@ref)) and evaluates the
microphysics at each active node.

If rounding leaves a condensate excess in the quadrature mean, the scheme
returns it to vapor by reducing cloud condensate, snow, rain, and sedimentation
outflow, in that order. Under `PrognosticEDMFX`,
`_sweep_grid_mean_update` combines the environment and updraft microphysics
updates and returns any grid-mean condensate excess above
``\max(0, \rho q_{tot}^{n+1})`` to vapor, keeping grid-mean vapor non-negative
while conserving column water and total energy. On GPUs, both the grid-mean and
`PrognosticEDMFX` 1-moment sweeps (`coupled_sweep/compaction_1m.jl`) pre-scan
each column with a binary active-column flag (and per-column highest active
level `k_top` under `PrognosticEDMFX` to skip dry upper levels), compacting the
active columns via `DataLayouts.IJHMask` whenever fewer than ``7/8`` of the
columns are active and running uncompacted in near-dense regimes. With
`PrognosticEDMFX`, subgrid-scale quadrature, and fall speeds that vanish in
empty cells (no `FixedTerminalVelocity`), the GPU sweep instead advances
all columns one level at a time (`coupled_sweep/worklist_1m.jl`): after one
kernel has prepared the quadrature nodes of a level, the microphysics steps of
its active nodes run with one thread each, so that no thread waits for the
steps of another column, and a last kernel commits the level; the results agree
with those of the column sweep to rounding error. For 2-moment
microphysics, the sweep takes equal
substeps of at most `dt_sub_2m = 30 s`. The cell step integrates the relaxation
of cloud liquid toward saturation in time, so it is stable for every substep,
and it evaluates the process rates at the mean cell content over the substep
with the inflow from above, so rain collects cloud liquid and evaporates in the
cell that it enters. The substep length bounds the time after which rain that
forms in a cell collects cloud liquid there.

### Projected quadrature nodes

A quadrature node can have less water than the condensate assigned to it.
The implied vapor mass fraction is then negative. Setting it to zero adds
water to the cell unless other nodes lose an equal amount in the weighted
mean. Before microphysics, `project_sgs_nodes!` adjusts the nodes jointly
to conserve water and energy. The weights ``w_n`` sum to one after the
freezing split.

**Condensate and inflow.** For each species (cloud liquid, cloud ice, rain,
and snow), the scheme scales the node mass fractions and sedimentation
inflows so that their weighted means match the corresponding cell values.

**Vapor.** Let ``x_n`` be the vapor mass fraction inferred from the water
and condensate at node ``n``, and ``q_v`` the cell mean. The projection
chooses the smallest weighted squared change that preserves ``q_v``:

```math
\min_{\{v_n\}} \frac{1}{2} \sum_n w_n (v_n - x_n)^2
\quad \text{subject to} \quad
\sum_n w_n v_n = q_v, \qquad 0 \le v_n \le U_n .
```

The upper bound ``U_n = 1 - \sum_s q_{s,n} - 4\epsilon`` reserves a positive
mass fraction for dry air. Here ``q_{s,n}`` is the mass fraction of condensed
species ``s`` and ``\epsilon`` is machine precision. The solution applies a
common shift ``\lambda`` to all nodes and clips the result to these bounds:

```math
v_n = \min\{U_n, \max(0, x_n - \lambda)\} .
```

The scheme chooses ``\lambda`` so that the weighted mean equals ``q_v``.

**Temperature.** At fixed composition, internal energy and enthalpy are
affine functions of temperature. Since the species means match the cell
values, energy conservation requires

```math
\sum_n w_n c_n (T_n - T_0) = 0 ,
```

where ``T_0`` is the cell temperature and ``c_n`` is the specific heat of the
mixture at node ``n`` (``c_v`` at fixed density or ``c_p`` at fixed pressure).
The scheme shifts all temperatures by the same amount to satisfy this
condition. If the coldest node falls below ``T_{\min}``, the scheme reduces
all deviations from ``T_0`` by the same factor until the coldest node reaches
``T_{\min}``. This preserves the energy constraint.

**Fallback.** If the nodes cannot represent a valid cell, the scheme evaluates
microphysics once at the cell mean. For example, clipping total water at
``q_{\max}`` can leave no node with a positive saturation excess even when
the cell contains cloud condensate. Invalid weights, nonfinite node values,
or insufficient capacity for vapor also trigger this fallback. A cell colder
than ``T_{\min}`` takes its single step at ``T_{\min}``. Total water below the
condensate of a cell, such as a negative value that the column water repair
leaves, counts as no vapor. A cell state that is not finite, has a density or
temperature that is not positive, or leaves no room for dry air stops the
simulation.

### Enforcing physical constraints

Additional corrections are applied through the state-constraint hook
`constrain_state!`, which runs once per step, after post-ARK vertical
transport, column physics, and `dss!`. Its
microphysics and updraft part is

```julia
enforce_physical_constraints!(Y, p, t, atmos)
```

This function applies local corrective updates to keep prognostic variables
in a physically admissible range.

Currently, this includes:

  - enforcing non-negative condensate masses,
  - rescaling condensate when the total condensate exceeds total moisture,
  - clamping the updraft area fraction to ``[0, a_{\max}]``, clipping negative updraft
    vertical velocities, and resetting the updraft scalars to the grid mean
    where the updraft area is negligible (the `edmfx_filter` option),
  - ensuring subdomain consistency ``\rho a^j \chi^j \le \rho \chi``.

These corrections are intended to prevent nonphysical states such as negative
tracer values or condensate mass exceeding the available total moisture.

### Hyperdiffusion

Hyperdiffusion (``\nabla^4`` operator) is a tendency applied
to remove noise buildup at the small scales and improve model stability.
It is more selective than the second-order diffusion operator of
[Diffusion](diffusion.md), damping only the smallest scales of the simulation
while preserving the sharp features of the modeled tracers.

Hyperdiffusion is a higher order derivative operator, and as a result does not guarantee positivity.
Total water (`q_tot_eff = q_tot - q_rai - q_sno` for the 1M and 2M schemes;
the full `q_tot` for 0M) and passive tracers are
hyperdiffused at full strength; the resulting `ρq_tot` mass tendency is
distributed proportionally to the cloud species (`ρq_lcl`, `ρq_icl`, and their
number densities). Rain, snow, and rain number density receive no
hyperdiffusion.

### Diffusion

Physical diffusion smooths tracer gradients, so it also reduces the negative
values and spurious oscillations discussed above. The available schemes, which
species each one diffuses, and how the terms run in the post-ARK column step and
explicit ARK stages are described in
[Diffusion](diffusion.md).

### Non-negativity constraints

Often, diffusion and the limiters described above are not enough to ensure
positivity of the microphysics tracers.
ClimaAtmos supports four additional constraints that can be used to enforce non-negativity of the microphysics tracers.
This is controlled by the `tracer_nonnegativity_method` in the `AtmosWater` struct.
`elementwise_constraint` also comes in a `_qtot` variant that includes `ρq_tot`
itself among the constrained tracers and adds the water it creates to the air
mass and total energy as vapor, so that the three budgets stay consistent.
`vapor_constraint_qtot` is accepted but leaves `ρq_tot` unchanged, since a
negative total water has no vapor to borrow from; `vapor_tendency` and
`vertical_water_borrowing` ignore the suffix with a warning.
The available options are:

  - `TracerNonnegativityElementConstraint`:
    This option enforces non-negativity while conserving the tracer mass within the element.
    It uses the `Limiters.compute_bounds!` and `Limiters.apply_limiter!` functions to redistribute the mass of the tracer within the element
    such that the tracer concentration is non-negative and bounded by the maximum value in the element.
    This method borrows mass from the neighboring nodes within the element to fill the negative holes.
    This method is conservative and does not introduce any source/sink of total water mass.

  - `TracerNonnegativityVaporConstraint`:
    This option enforces non-negativity by borrowing mass from the water vapor.
    If a microphysics tracer ``q_x`` becomes negative at a given node, it is set to zero.
    Since the total water content ``q_{tot}`` is conserved during this operation, and ``q_{tot} = q_{vap} + \sum q_x``,
    setting a negative ``q_x`` to zero implicitly decreases ``q_{vap}``.

    ```math
    q_x = \max(0, q_x) \quad \text{where } q_{tot} > 0
    ```

    (nodes with ``q_{tot} \le 0`` are left unchanged).
    This method is applied instantaneously at the end of each time step (or stage).
    It preserves the total water mass but redistributes it between phases.
    It should be used with caution as it can lead to negative water vapor if the negative hole in ``q_x`` is large, although
    usually the negative values are small and there is plenty of water vapor available.

  - `TracerNonnegativityVaporTendency`:
    This option is similar to `TracerNonnegativityVaporConstraint` in that it borrows mass from water vapor,
    but it does so via a tendency term rather than an instantaneous adjustment.
    It computes a tendency that tends to restore the tracer to zero over the timestep ``\Delta t``.
    The tendency is limited by the available water vapor ``q_{vap}`` to avoid creating negative vapor.

    ```math
    \frac{\partial q_x}{\partial t} = \dots + \mathcal{S}_{fixer}
    ```

    where ``\mathcal{S}_{fixer}`` is positive if ``q_x < 0``.
    This method is less aggressive than the instantaneous constraint and integrates the correction into the time stepping scheme.

  - `TracerNonnegativityVerticalWaterBorrowing`:
    This option redistributes tracer mass vertically within each column using a
    vertical mass-borrowing limiter, filling negative values from levels above
    or below. The species it applies to are set by the
    `vertical_water_borrowing_species` configuration argument; when total water
    is limited, density and total energy are corrected for consistency. This one acts in the timestepper's limiter stage; the other three run from the state-constraint hook.

## Aerosol activation for 2-moment microphysics

Aerosol activation uses functions from the
[CloudMicrophysics.jl](https://github.com/CliMA/CloudMicrophysics.jl) library,
based on the Abdul-Razzak and Ghan (ARG) parameterization
[AbdulRazzakGhan2000](@cite). ARG predicts the number of activated cloud
droplets in a parcel of clear air rising adiabatically. It is traditionally
applied only at cloud base, where the maximum supersaturation typically occurs.

To use ARG locally, without explicitly identifying cloud base,
CloudMicrophysics.jl implements a modified equation for the maximum
supersaturation that accounts for pre-existing liquid and ice particles.
Activation can then be applied inside clouds. So that it occurs only where it
is physically appropriate, we add clipping logic:

  - If the predicted maximum supersaturation is less than the local supersaturation (i.e., supersaturation is decreasing), aerosol activation is not applied.
  - If the predicted number of activated droplets is less than the existing local cloud droplet number concentration, activation is also suppressed.

Droplet activation therefore occurs only in physically meaningful regions —
typically near cloud base — even though the activation routine can be applied
throughout the domain.

### Protected convective precipitation shafts

With `PrognosticEDMFX` and 1-moment microphysics, rain and snow from cloudy
updrafts enter protected shafts (`coupled_sweep/precip_shaft_1m.jl`) that fall
next to the updraft shielded from environment microphysics and join the
environment below cloud. Their masses `Y.c.shaft_ρq_rai` and `Y.c.shaft_ρq_sno`
are prognostic parts of ``\rho q_r`` and ``\rho q_s`` modified only by the
microphysics step (limited to the cell's environment rain or snow). Setting both
export timescales to zero skips the cloud-depth prepass and returns any resident
shaft mass to the environment.

**Cloud support and export gates.** From the projected updraft entry state
(`set_connected_cloud_depth!`), let
``q_\sigma = \min(q_{\mathrm{sat,l}}, q_{\mathrm{sat,i}})``
(`shaft_saturation_reference`) and define

```math
C(q_x, q_v) = S\!\left(\frac{\max(q_x, 0)}{\eta_q q_\sigma}\right)
S\!\left(\frac{q_v - (1 - \eta_h) q_\sigma}{\eta_h q_\sigma}\right),
```

with ``S(t) = 3 t^2 - 2 t^3`` on ``t \in [0, 1]``. The cloud support is
``b = C(q_l^1 + q_i^1 + \max(q_s^1, 0), q_v^1)`` (`shaft_cloud_support`), and
the diluted liquid-cloud rain-shaft support is

```math
b_r = C(q_l^1, q_v^1)\,
S\!\left(\frac{R q_l^1}{R q_l^1 + \tau_{\mathrm{sh}} \sigma D_{\mathrm{env}}}\right),
```

where ``R`` is the draft radius (`plume_radius`; see
[PROPHET: Closures](prophet_closures.md)),
``\sigma = \sqrt{2 \max(\rho e_{\mathrm{tke}} / \rho, 0) / 3}``, and
``D_{\mathrm{env}}`` is the pre-shaft isochoric liquid vapor demand
(`isochoric_vapor_demand`). With ``\tau_{\mathrm{sh}} = 0`` and
``\tau_{\mathrm{sno,sh}} > 0``, ``b_r = C(q_l^1, q_v^1)`` carries melted snow
where ``q_l^1 > 0`` (otherwise melt enters the environment). Exported mass
``\Delta m \propto \rho^1 a^1 q^1`` vanishes smoothly as ``a^1 \to 0``.

The export gates are

```math
g_{\mathrm{rai}} = b_r f_\Delta,
\qquad
g_{\mathrm{sno}} = b\, A\, f_\Delta\, \chi,
\qquad
f_\Delta = \frac{1}{1 + (2R / \Delta_{\mathrm{eff}})^2},
```

where ``A = S((H_{\mathrm{cld}} / 2R - \Pi_{\mathrm{lo}}) / \Delta\Pi)``,
``f_\Delta`` is the unresolved plume fraction (`shaft_unresolved_fraction`) at
``\Delta_{\mathrm{eff}} = c_{\mathrm{op}} \Delta_h``, and
``\chi_k = S(J_k / \max(J_k, J_k^-, G_k))`` is the snow-supply coherence
(`connected_snow_supply_coherence!`) for upward flux
``J_k = \rho_k^1 a_k^1 \max(w_k^1 - w_k^0, 0) q_{s,k}^1``, connected predecessor
peak ``J_k^- = \max_{j < k} J_j \min_{j \le m < k} b_m``, and gravitational
reference ``G_k = \rho_k^1 a_k^1 q_{s,k}^1 v_{s,k}``. The connected cloud depth
is ``H_{\mathrm{cld},k} = \sum_j \Delta z_j \min_{m \in [k, j]} b_m``.

**Export from the updraft.** Where ``b > 0`` or ``b_r > 0``, the fractions

```math
f_r = 1 - \exp\!\left(-g_{\mathrm{rai}}\,
\frac{\Delta t}{\tau_{\mathrm{sh}}}\,
\frac{v_r}{v_r + c_{w,\mathrm{sh}} w^{1+}}\right),
\qquad
f_s = 1 - \exp\!\left(-g_{\mathrm{sno}}\,
\frac{\Delta t}{\tau_{\mathrm{sno,sh}}}\,
\frac{v_s}{v_s + c_{w,\mathrm{sh}} w^{1+}}\right)
```

enter the shafts over ``\Delta t``, with ``w^{1+} = \max(w^1, 0)``. Multiplying
by ``\chi`` makes snow export an active-updraft bandpass (suppressed in both
decaying tops and strongly lofted cores, peaking near
``w^{1+} / v_s \approx 0.906`` at ``\approx 0.512`` for ``J_k^- \le J_k``,
``w^0 = 0``, ``c_{w,\mathrm{sh}} = 1``, and ``b = A = f_\Delta = 1``). Export
removes mass and static energy at ``T^1`` (bounded by total updraft water),
conserving dry air, cloud condensate, and passive tracers at fixed ``T^1``.

**Shaft step.** Each shaft sediments exponentially over area
``a_{\mathrm{sh}} = \min(\max(a^1, a_{p,\min}), 1)``
(`sgs_precip_fraction_floor > 0`). Rain evaporates into shaft vapor
``q_{\mathrm{sat}} - \varepsilon_{\mathrm{sh}} (q_{\mathrm{sat}} - q_v^0)``,
capped at the isochoric environment saturation mass

```math
\Delta q_{\max} = \frac{q_{\mathrm{sat}} - q_v^0}
{1 + (\Delta I / c_v^0)\, \partial q_{\mathrm{sat}} / \partial T}.
```

Snow sublimates identically over ice at or below freezing (with
``\varepsilon_{\mathrm{sno,sh}}``) and melts into the rain shaft above
freezing, capped at ``c_v^0 (T^0 - T_{\mathrm{freeze}}) / (I_l - I_i)``. Snow,
rain, and environment microphysics update ``(T^0, q_v^0)`` sequentially.
Resident shaft mass leaves ``q_r^0``, ``q_s^0``, and ``q_t^0`` before the SGS
nodes are set; the grid-mean balance carries shaft precipitation enthalpy,
potential energy, and kinetic energy at ``T^0``.

**Below and outside the cloud.** At partial support ``b_p \in (0, 1)``, shafts
release mass continuously at rate ``k_u = (1 - b_p) w / (b_p R)``
(`shaft_unprotect_step`): local release joins ``q_r^0`` or ``q_s^0`` and inflow
release joins the environment sedimentation inflow with flux-share blended fall
speed (`shaft_blend_inflow_speed`), returning post-unprotect
``x_{\mathrm{mean}}`` to the precipitation-fraction diagnostic. Where
``b_p = 0`` or the draft is absent, shaft mass and inflow return directly to the
environment.

**Restarts and diagnostic.** Restart files store `shaft_ρq_rai` and
`shaft_ρq_sno`. The diagnostic `psnsh` is the downward shaft snow flux through
the bottom face of a cell in the last microphysics step [kg m⁻² s⁻¹].

| Parameter                          | Symbol                            | Default | Units | Meaning                                                           |
|:---------------------------------- |:--------------------------------- |:------- |:----- |:----------------------------------------------------------------- |
| `edmf_rain_shaft_export_timescale` | ``\tau_{\mathrm{sh}}``            | `900`   | s     | Rain export and ``b_r`` dilution timescale (`0` = export off)     |
| `edmf_rain_shaft_velocity_weight`  | ``c_{w,\mathrm{sh}}``             | `1`     | —     | Weight of the updraft velocity in the export rates                |
| `edmf_rain_shaft_exposure`         | ``\varepsilon_{\mathrm{sh}}``     | `0.1`   | —     | Fraction of the environment saturation deficit in the rain shaft  |
| `edmf_snow_shaft_export_timescale` | ``\tau_{\mathrm{sno,sh}}``        | `600`   | s     | Snow export timescale (`0` = off)                                 |
| `edmf_snow_shaft_exposure`         | ``\varepsilon_{\mathrm{sno,sh}}`` | `0`     | —     | Fraction of the environment saturation deficit in the snow shaft  |
| `edmf_snow_shaft_asp_lo`           | ``\Pi_{\mathrm{lo}}``             | `1`     | —     | Aspect ratio at which the snow export opens                       |
| `edmf_snow_shaft_asp_width`        | ``\Delta\Pi``                     | `1`     | —     | Width of the aspect-ratio ramp (``> 0``)                          |
| `edmf_precip_shaft_scale_c_op`     | ``c_{\mathrm{op}}``               | `1`     | —     | Ratio of the filter scale to the grid scale (``> 0``)             |
| `edmf_precip_shaft_eta_q`          | ``\eta_q``                        | `0.01`  | —     | Condensate support width relative to ``q_\sigma`` (``> 0``)       |
| `edmf_precip_shaft_eta_h`          | ``\eta_h``                        | `0.05`  | —     | Vapor-deficit support width relative to ``q_\sigma`` in ``(0,1)`` |

## Symbols

| Symbol                            | Meaning                                                                                                   | Units         |
|:--------------------------------- |:--------------------------------------------------------------------------------------------------------- |:------------- |
| ``\mathcal{S}_{x \rightarrow y}`` | Microphysical transfer from category ``x`` to category ``y``, normalized by the mass of the working fluid | s⁻¹           |
| ``\mathcal{S}_{fixer}``           | Restoring tendency of the non-negativity fixer                                                            | s⁻¹           |
| ``m_x``                           | Mass of category ``x``, with ``x`` one of dry air, vapor, liquid, ice, rain, snow                         | kg            |
| ``q_{tot}``, ``q_{vap}``          | Total water and water vapor specific humidity                                                             | kg kg⁻¹       |
| ``q_{liq}``, ``q_{ice}``          | Cloud liquid and cloud ice specific humidity, carried as `ρq_lcl` and `ρq_icl`                            | kg kg⁻¹       |
| ``q_{rai}``, ``q_{sno}``          | Rain and snow specific content, carried as `ρq_rai` and `ρq_sno`                                          | kg kg⁻¹       |
| ``q_x``                           | Any one of the microphysics tracers                                                                       | kg kg⁻¹       |
| ``N_{liq}``, ``N_{rai}``          | Cloud droplet and rain drop number per unit mass of working fluid, carried as `ρn_lcl` and `ρn_rai`       | kg⁻¹          |
| ``I_y``                           | Specific internal energy of phase ``y``                                                                   | J kg⁻¹        |
| ``\Phi``                          | Geopotential                                                                                              | m² s⁻²        |
| ``\rho``, ``\rho e``              | Density and volumetric total energy of moist air                                                          | kg m⁻³, J m⁻³ |
| ``a^j``, ``\chi^j``               | Area fraction and tracer of updraft subdomain ``j``                                                       | varies        |
| ``w^j``, ``w^0``                  | Vertical velocity of updraft ``j`` and of the environment                                                 | m s⁻¹         |
| ``\Delta t``                      | Model timestep                                                                                            | s             |

[Notation and Symbols](notation.md) maps these onto the field names in the code;
there the water species are written ``q_l^{cl}``, ``q_i^{cl}``, ``q_r``, ``q_s``,
``n_l``, and ``n_r``, following the dycore paper.

## Where this is implemented

| Concept                                                    | Source                                                                                                                                                                                                                                                                                             |
|:---------------------------------------------------------- |:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Post-ARK vertical scalar transport                         | [vertical_transport_step.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/vertical_transport_step.jl)                                                                                                                                                                 |
| Conservative column water repair                           | [water_repair.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/column_physics/water_repair.jl)                                                                                                                                                                        |
| Coupled microphysics and sedimentation sweeps              | [coupled_microphysics_sweep.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/microphysics/coupled_microphysics_sweep.jl), [conditional_nodes.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/microphysics/conditional_nodes.jl) |
| CloudMicrophysics.jl wrappers and subgrid-scale quadrature | [microphysics_wrappers.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/microphysics/microphysics_wrappers.jl), [sgs_quadrature.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/microphysics/sgs_quadrature.jl)                 |
| Kinetic energy of sedimenting water                        | [sweep_column_helpers.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/microphysics/coupled_sweep/sweep_column_helpers.jl)                                                                                                                                        |
| State-constraint hook                                      | [src/prognostic_equations/constrain_state.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/constrain_state.jl)                                                                                                                                                        |
| Vapor-borrowing tendency fixer                             | [src/parameterized_tendencies/microphysics/moisture_fixers.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/microphysics/moisture_fixers.jl)                                                                                                                      |
| Element and vertical-borrowing limiters                    | [src/prognostic_equations/limited_tendencies.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/limited_tendencies.jl)                                                                                                                                                  |
| Tracer hyperdiffusion                                      | [src/prognostic_equations/hyperdiffusion.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/hyperdiffusion.jl)                                                                                                                                                          |
| Model types                                                | [`ClimaAtmos.EquilibriumMicrophysics0M`](@ref), [`ClimaAtmos.NonEquilibriumMicrophysics1M`](@ref), [`ClimaAtmos.NonEquilibriumMicrophysics2M`](@ref), [`ClimaAtmos.TracerNonnegativityMethod`](@ref)                                                                                               |

The scheme is selected with the `microphysics_model` configuration key; see
[Configuration Options](configuration_options.md).

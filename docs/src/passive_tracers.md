# Passive Tracers

ClimaAtmos provides automatic treatment of conserved scalar tracers at two
levels: **grid-scale** (resolved) and **sub-grid scale** (SGS, inside
PROPHET updrafts). Both levels use an auto-discovery mechanism: any
field that follows the naming convention is automatically picked up for
transport, diffusion, and other generic operations; no
additional code changes are required.

## Grid-scale tracers

Grid-scale tracers are density-weighted scalars ``\rho \chi`` stored at cell
centers in the prognostic state `Y.c`.

### Naming convention

A grid-scale tracer is identified by a name that starts with `ρ` followed
by the scalar name, e.g. `ρq_tot`, `ρq_lcl`, `ρn_rai`. The utility function
`gs_tracer_names(Y)` discovers all such tracers automatically by keeping only
top-level `ρ`-prefixed names in `Y.c` (the `is_ρ_weighted_name` predicate,
which already excludes `uₕ` and `sgsʲs`) and then excluding `ρ`, `ρe_tot`,
and `ρtke`.

### Automatically handled operations

| Operation            | Description                                            |
|:-------------------- |:------------------------------------------------------ |
| Horizontal advection | Flux-form divergence of ``\rho \chi \boldsymbol{u}_h`` |
| Vertical advection   | Upwinded vertical transport                            |
| Vertical diffusion   | Eddy-diffusivity-based mixing                          |
| Hyperdiffusion       | 4th-order ``\nabla^4`` stabilization with DSS          |

The iteration utility `foreach_gs_tracer(f, Y...)` applies a function `f` to
each discovered tracer.

## SGS tracers (PROPHET)

When PROPHET is enabled, each updraft carries its own set of scalar
fields inside `Y.c.sgsʲs.:(j)`. The utility function `sgs_tracer_names(Y)`
discovers all scalars in the first updraft (`Y.c.sgsʲs.:(1)`) and excludes
the core PROPHET variables `ρa`, `mse`, and `q_tot`, which receive
physics-specific treatment.

### Naming convention

An SGS tracer `χ` in `Y.c.sgsʲs.:(j)` maps to a grid-scale
density-weighted counterpart `ρχ` in `Y.c`. For example:

| SGS field (in `sgsʲs.:(j)`) | Grid-scale field (in `Y.c`) |
|:--------------------------- |:--------------------------- |
| `q_lcl`                     | `ρq_lcl`                    |
| `q_rai`                     | `ρq_rai`                    |
| `n_rai`                     | `ρn_rai`                    |
| `A` (user-defined)          | `ρA`                        |

This pairing is enforced by `get_ρχ_name(χ_name)`, which constructs
`ρχ` from `χ`.

### Automatically handled operations

The following operations are auto-discovered for all SGS tracers. No code
changes are needed when adding a new tracer:

| Operation                                       | File                          | Pattern                                                                                                                  |
|:----------------------------------------------- |:----------------------------- |:------------------------------------------------------------------------------------------------------------------------ |
| Horizontal advection                            | `advection.jl`                | `unrolled_foreach` over `(@name(q_tot), sgs_tracer_names(Y)...)`                                                         |
| Vertical advection (mass-flux form)             | `column_physics/edmf_step.jl` | `EDMFTwoStreamScalarSweep` (core 1M/2M species); `unrolled_filter` predicate + `EDMFExtraScalarTwoStreamSweep` (extra)   |
| Entrainment/detrainment mixing                  | `column_physics/edmf_step.jl` | `EDMFTwoStreamScalarSweep` (core 1M/2M species); `unrolled_filter` predicate + `EDMFExtraScalarTwoStreamSweep` (extra)   |
| SGS mass flux (draft + environment → grid mean) | `column_physics/edmf_step.jl` | `EDMFTwoStreamScalarSweep` (core 1M/2M species); `unrolled_filter` predicate + `EDMFExtraScalarTwoStreamSweep` (extra)   |
| SGS diffusive flux (grid mean)                  | `column_physics/edmf_step.jl` | `EDMFTwoStreamScalarSweep` (core 1M/2M species); `unrolled_filter` predicate + `EDMFExtraScalarTwoStreamSweep` (extra)   |
| Grid-mean vertical transport                    | `vertical_transport_step.jl`  | `_unpack_vt_yc(Y)`                                                                                                       |
| SGS hyperdiffusion                              | `hyperdiffusion.jl`           | `unrolled_foreach(hyperdiffused_sgs_tracer_names(Y))`                                                                    |
| Updraft constraint enforcement                  | `mass_flux_closures.jl`       | `unrolled_foreach` over `unrolled_filter(..., sgs_tracer_names(Y))`                                                      |
| Rayleigh sponge damping                         | `remaining_tendency.jl`       | `unrolled_foreach` over `sgs_tracer_names(Y)`                                                                            |

Rain and snow (`ρq_rai`, `ρq_sno`, `ρn_rai`) diffuse only under the LES
closures. Suspended cloud species (`ρq_lcl`, `ρq_icl`, `ρn_lcl`; the P3 ice
scheme `2MP3` with `ρn_ice`, `ρq_rim`, and `ρb_rim` is not supported by the
split column step) diffuse down their own specific gradients in
second-order diffusion ([Diffusion](diffusion.md)) and
take a proportional share of the aggregate `ρq_tot` tendency in fourth-order
[hyperdiffusion](hyperdiffusion.md). Passive tracers diffuse independently with
the full `K_h`.

## Adding a new passive tracer

Adding a tracer is a developer task; see
[Adding a Passive Tracer](extending_tracers.md) in the Developer Guide.

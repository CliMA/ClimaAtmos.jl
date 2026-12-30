# Large-Eddy Simulation Closures

When the grid resolves the energy-containing turbulent eddies, the subgrid-scale
flux can be carried by a local eddy-viscosity closure rather than by
[PROPHET](prophet.md). ClimaAtmos provides three such closures: Smagorinsky–Lilly
[Smagorinsky1963, Lilly1962, Sridhar2022](@cite), anisotropic minimum
dissipation [Rozema2015, Akbar2016](@cite), and a constant horizontal
diffusivity. They are used in box and plane configurations — large-eddy
simulation, cloud-resolving radiative-convective equilibrium, density-current
tests — and they act on the grid-mean variables only.

The horizontal tendencies are explicit. The vertical Smagorinsky–Lilly tendency
is integrated implicitly in the post-ARK column physics step, like the
prescribed vertical diffusion; the vertical AMD tendency currently is
explicit.

## The eddy-viscosity form

Each closure supplies an eddy viscosity ``\nu_t`` and an eddy diffusivity
``D``. The momentum flux is proportional to the resolved strain rate,

```math
\boldsymbol{\mathcal{T}} = -2 \nu_t \boldsymbol{S} , \qquad
\boldsymbol{S} = \tfrac{1}{2} \left[ \nabla \boldsymbol{u} + (\nabla \boldsymbol{u})^{T} \right] ,
```

and the scalar flux is down-gradient,

```math
\boldsymbol{\mathcal{F}}_\psi = -\rho D \nabla \psi .
```

The strain rate is assembled on both centers and faces,
from the full three-dimensional velocity gradient.
Its norm is ``|\boldsymbol{S}| = \sqrt{2 \boldsymbol{S} : \boldsymbol{S}}``,
over the components that the closure uses for each direction.

The energy flux uses the sensible-heat and water-enthalpy decomposition of
[Diffusion](diffusion.md), shared with the prescribed vertical diffusion and
the [PROPHET](prophet.md) diffusive fluxes,

```math
\boldsymbol{\mathcal{F}}_h = -\rho D \left[ c_{pm} \nabla T + \nabla \Phi
  + (h_v + \Phi) \nabla q_t
  + (h_l - h_v) \nabla q_l
  + (h_i - h_v) \nabla q_i \right] ,
```

with ``q_t`` the total water and ``q_l = q_l^{\mathrm{cl}} + q_{\mathrm{rai}}``,
``q_i = q_i^{\mathrm{cl}} + q_{\mathrm{sno}}`` the liquid and ice water,
precipitation included: the subgrid eddies of an LES carry falling precipitation
as they carry cloud, so every microphysics species diffuses, and the sensible
heat carries the heat capacity ``c_{pm}`` of the full moist mixture. The
decomposition is invariant to the reference temperature ``T_0``, matches the
enthalpy carried by each diffusing water phase to the phase flux itself, and
vanishes in a layer that is well mixed in moist static energy and total water,
so a moist adiabat is a fixed point of the closure (see
[Diffusion](diffusion.md) and
[Thermodynamics and the Working Fluid](thermodynamics.md)). Smagorinsky–Lilly
and the constant horizontal diffusion use a single scalar diffusivity ``D`` for
the sensible heat, all water-enthalpy terms, and all diffusing tracers:
Smagorinsky–Lilly divides its eddy viscosity by the turbulent Prandtl number
(below), and the constant horizontal diffusion prescribes the diffusivity
outright. Anisotropic minimum dissipation forms a diffusivity per scalar, using
``D_T`` for the sensible-heat and geopotential terms and ``D_{q_t}`` for all
three water-enthalpy terms
and the microphysics species so that each species flux and its enthalpy share
the same diffusivity. Because total water is part of the working fluid, the
``q_t`` diffusive tendency is also added to the density tendency. In the active
non-equilibrium schemes (`1M` and `2M`), the cloud species (`ρq_lcl`, `ρq_icl`,
`ρn_lcl`) and the precipitation species (`ρq_rai`, `ρq_sno`, `ρn_rai`) diffuse
down their own gradients with ``\rho D`` (`step_vertical_diffusion_and_surface!`
for vertical Smagorinsky–Lilly, `amd_tendency!` for AMD, and
`add_scalar_diffusionₕ!` with `precipitation = true` for horizontal
Smagorinsky–Lilly and constant horizontal diffusion; the P3 ice scheme `2MP3` is
not supported by the split column step).

## Smagorinsky–Lilly

The closure represents the mixing by eddies that the grid does not resolve.
The strain rate of the resolved flow produces these eddies,
and stable stratification suppresses them.
The components of the strain rate are

```math
\boldsymbol{S} =
\begin{pmatrix}
S_{11} & S_{12} & S_{13} \\
S_{12} & S_{22} & S_{23} \\
S_{13} & S_{23} & S_{33}
\end{pmatrix}
=
\begin{pmatrix}
\partial_x u & \tfrac{1}{2} (\partial_y u + \partial_x v) & \tfrac{1}{2} (\partial_z u + \partial_x w) \\
\cdot & \partial_y v & \tfrac{1}{2} (\partial_z v + \partial_y w) \\
\cdot & \cdot & \partial_z w
\end{pmatrix} .
```

The first two columns give the horizontal fluxes of momentum,
and the last column gives the vertical fluxes.

### One viscosity for all directions

The original closure is made for a grid with similar spacing in all directions.
It makes two assumptions:

  - The largest unresolved eddies have one size,
    the grid scale ``\Delta = (\Delta x \Delta y \Delta z)^{1/3}``.
  - Every component of the strain rate contributes to producing these eddies.

One viscosity then acts on all fluxes,

```math
\nu_t = L^2 |\boldsymbol{S}| , \qquad L = c_s \Delta f_b , \qquad D = \frac{\nu_t}{Pr_t} ,
```

with the Smagorinsky coefficient ``c_s`` and a constant turbulent Prandtl number ``Pr_t``.
In stable stratification,
the correction of Lilly [Lilly1962](@cite) reduces the mixing length by the factor ``f_b``,

```math
f_b = \left( 1 - \frac{Ri}{Pr_t} \right)^{1/4} , \qquad
Ri = \frac{N^2}{|\boldsymbol{S}|^2} .
```

In unstable air (``Ri \le 0``), ``f_b = 1``.
In very stable air (``Ri \ge Pr_t``), ``f_b = 0``, and the closure does not mix at all.
The section [Buoyancy frequency](@ref) defines ``N``.

!!! details "Derivation from the energy balance"

    In the energy balance of the unresolved eddies,
    shear production equals the sum of buoyancy destruction and dissipation ``\epsilon``,

    ```math
    \nu_t |\boldsymbol{S}|^2 = \frac{\nu_t}{Pr_t} N^2 + \epsilon , \qquad
    \epsilon = \frac{\nu_t^3}{(c_s \Delta)^4} .
    ```

    The solution is ``\nu_t = (c_s \Delta f_b)^2 |\boldsymbol{S}|``.
    The Richardson number must therefore contain the same norm as the viscosity.

### Separate horizontal and vertical viscosities

Simulations of convection often use a horizontal spacing much larger than the layer thickness.
With ``\Delta x = \Delta y = 2`` km, ``\Delta z = 100`` m and ``c_s = 0.2``, for example,
both assumptions fail:

  - The unresolved eddies do not have one size.
    The length ``c_s \Delta`` is about 150 m, which suits neither direction.
    It exceeds the layer thickness,
    so the closure would smooth vertical differences that the grid resolves.
    It is also much shorter than the horizontal length ``c_s \Delta x`` of 400 m.
  - Not every component of the strain rate contributes to the mixing in every direction.
    Vertical gradients are usually larger than horizontal gradients,
    so the vertical shear would largely determine the horizontal mixing as well.
    However, vertical shear produces eddies only about as large as the depth of the sheared layer,
    and they do not mix over 400 m horizontally.

The closure can therefore use two viscosities,
``\nu_h`` for the horizontal fluxes and ``\nu_v`` for the vertical fluxes.
Each has the length and the strain rate components of its own direction,

```math
\nu_h = (c_s \Delta x)^2 |\boldsymbol{S}_h| , \qquad
\nu_v = (c_s \Delta z f_b)^2 |\boldsymbol{S}_v| , \qquad
Ri = \frac{N^2}{|\boldsymbol{S}_v|^2} ,
```

```math
\begin{aligned}
|\boldsymbol{S}_h|^2 &= 2 \left( S_{11}^2 + S_{22}^2 + 2 S_{12}^2 \right) , \\
|\boldsymbol{S}_v|^2 &= 2 \left( S_{33}^2 + 2 S_{13}^2 + 2 S_{23}^2 \right) .
\end{aligned}
```

The two squared norms add up to ``|\boldsymbol{S}|^2``.
In a sheared wind ``u = s z``, the vertical norm equals the shear ``|s|``, and ``Ri = N^2 / s^2``.
The correction for stable stratification applies to the vertical length only.

Each norm contains the components that its viscosity multiplies in the fluxes of momentum.
Only then do the two viscosities follow from the energy balance.
The vertical norm therefore contains

  - the components ``S_{13}`` and ``S_{23}``,
    which give the vertical fluxes of ``u`` and ``v`` and contain the vertical shear,
  - the component ``S_{33}``, which gives the vertical flux of ``w``.

In the horizontal norm, ``S_{13}`` and ``S_{23}`` would cause strong mixing
in a wind that does not vary horizontally.
In the example, a vertical shear of 0.005 s⁻¹ alone would give ``\nu_h = 800`` m²/s.

This division follows Bryan and Rotunno [BryanRotunno2009](@cite),
who derive the two viscosities from separate energy balances for horizontal and vertical turbulence.

### Buoyancy frequency

The buoyancy frequency depends on whether the air is saturated.
In saturated cloud, a displaced parcel condenses or evaporates water,
and the latent heat offsets a large part of the stratification [DurranKlemp1982](@cite).
With the virtual potential temperature ``\theta_v`` alone, most clouds would appear stable,
and the correction would switch the closure off.
At each face,

```math
N^2 = \begin{cases}
C_\theta \dfrac{\partial \theta_{li}}{\partial z} + C_q \dfrac{\partial q}{\partial z}
& \text{between two saturated cells,} \\[2ex]
\dfrac{g}{\theta_v} \dfrac{\partial \theta_v}{\partial z} & \text{elsewhere,}
\end{cases}
```

where ``q`` is the cloud water, vapor plus cloud condensate, and

```math
C_\theta = \frac{g}{\theta_v}
\frac{1 + \frac{R_v}{R_d} \left( 1 + \frac{L}{R_v T} \right) q_{sat} - q}
{1 + \frac{L^2 q_{sat}}{c_{pm} R_v T^2}} , \qquad
C_q = \theta \left( \frac{L}{c_{pm} T} C_\theta - \frac{g}{\theta_v} \right) .
```

The first form is that of [PROPHET](@ref "Mixing-length scales") for a cloud fraction of one.
The second form contains the weight of all water through ``\theta_v``.

The cloud condensate is that of the cloud fraction,
the cloud liquid and cloud ice of the microphysics scheme.
Rain and snow are not part of it,
because they evaporate too slowly to keep a displaced parcel saturated.
A scheme with a single category for cloud and precipitation
defines its cloud condensate once, for both uses.

A cell is saturated if it contains cloud condensate,
and if ``q`` reaches the saturation specific humidity ``q_{sat}``.
This criterion is similar to that of Shi et al. [Shi2019](@cite).
Condensate alone is not sufficient, because it also exists in subsaturated air,
for example where ice falls into drier air below a cloud.
A parcel that is displaced there does not release latent heat.

### Modeling choices and limitations

The closure is simpler than the complete energy balance in some points,
and other models make different choices.

**Horizontal fluxes of ``w``.**
The components ``S_{13}`` and ``S_{23}`` give the vertical fluxes of ``u`` and ``v``,
but also the horizontal fluxes of ``w``.
Both fluxes represent the same covariance, for example ``\overline{u'w'}``, so they should be equal.
Bryan and Rotunno use the vertical viscosity ``\nu_v`` for both, and the energy balance is exact.
ClimaAtmos uses the horizontal viscosity ``\nu_h`` for the fluxes of ``w``, so the two fluxes differ.
One term then remains in the energy balance, which vanishes where ``w`` does not vary horizontally.
At the edge of an updraft in a sheared wind, it can exceed the other horizontal production,
and it can have either sign.
With ``\nu_v``, the horizontal mixing of ``w`` would be much weaker,
because ``\nu_v`` is usually much smaller than ``\nu_h``.

!!! details "Energy balance with two viscosities"

    The fluxes of momentum remove kinetic energy from the resolved flow,
    and the unresolved eddies receive it.
    With ``\nu_v`` for the horizontal fluxes of ``w``, this production is

    ```math
    P = \nu_h |\boldsymbol{S}_h|^2 + \nu_v |\boldsymbol{S}_v|^2 .
    ```

    With ``\nu_h`` for these fluxes, as in ClimaAtmos with `"UV_W"`, it is

    ```math
    P = \nu_h |\boldsymbol{S}_h|^2 + \nu_v |\boldsymbol{S}_v|^2
    + 2 (\nu_h - \nu_v) \left( S_{13} \, \partial_x w + S_{23} \, \partial_y w \right) .
    ```

    The two viscosities follow from the first form, so they do not account for the last term.

**Other divisions of the components.**
Some models divide the components differently.
CM1 uses the horizontal viscosity for the vertical flux of ``w``,
and accordingly has ``S_{33}`` in the horizontal norm.
The three-dimensional Smagorinsky option of WRF uses the norm of the full tensor for both viscosities.

**Unstable air.**
Where ``Ri < 0``, buoyancy produces eddies in addition to the shear,
and the energy balance gives ``f_b > 1``.
The closure keeps ``f_b = 1``, so it mixes less in unstable layers than models without this limit.

**Saturated air.**
The saturated form of ``N^2`` is an approximation, which is too low where a cloud contains much condensate.
On a moist adiabat, for which ``N^2 = 0``,
it is about ``-6 \times 10^{-6}`` s⁻² at 2.5 g/kg of cloud liquid,
and ``-2 \times 10^{-5}`` s⁻² at 4 g/kg of cloud ice.

**Cloud edges.**
The faces at the edge of a cloud have the form for unsaturated air.
The saturated form can be negative there although a warm and dry layer lies above the cloud,
and the closure would mix across the inversion.
Such mixing reduces the cloud water of stratocumulus [Stevens2005](@cite).

**Eddies between the two grid scales.**
The vertical length ``c_s \Delta z`` represents only eddies that are about as large as a layer.
With a horizontal spacing of a few kilometers,
the eddies of the boundary layer are larger than a layer, but too small for the horizontal grid.
They are neither resolved nor represented by the closure.

### Values at cell centers

At centers, ``N^2`` and the vertical gradients of the horizontal wind
are means over the two faces of the cell.
In the lowest and highest cells, they are the values at the interior face,
because the vertical gradients at the boundary faces are set to zero.

### Axes and parameters

The `smagorinsky_lilly` configuration key selects the axes on which the closure acts,
and thus the mixing lengths:

| Value    | Acts on                                                   | Mixing lengths                                             |
|:-------- |:--------------------------------------------------------- |:---------------------------------------------------------- |
| `"UVW"`  | Horizontal and vertical, treated as one isotropic closure | ``L_h = L_v = c_s (\Delta x \Delta y \Delta z)^{1/3} f_b`` |
| `"UV"`   | Horizontal only                                           | ``L_h = c_s \Delta x``                                     |
| `"W"`    | Vertical only                                             | ``L_v = c_s \Delta z f_b``                                 |
| `"UV_W"` | Both, with separate horizontal and vertical coefficients  | ``L_h = c_s \Delta x``, ``L_v = c_s \Delta z f_b``         |

Here, ``\Delta x`` is the horizontal node spacing and ``\Delta z`` the local layer thickness.
The value `"UVW"` suits grids with similar spacing in all directions.
The value `"UV_W"` suits grids with a horizontal spacing much larger than the layer thickness.

| Parameter | ClimaParams name                 | Default | Meaning                          |
|:--------- |:-------------------------------- |:------- |:-------------------------------- |
| ``c_s``   | `c_smag`                         | 0.2     | Smagorinsky coefficient          |
| ``Pr_t``  | `mixing_length_Prandtl_number_0` | 0.74    | Neutral turbulent Prandtl number |

!!! note "A second Smagorinsky length, for cloud fraction"

    When no EDMF is active, the grid-mean closure for the cloud fraction needs its own mixing length.
    The function `smagorinsky_lilly_length` in `gm_sgs_closures.jl` computes it.
    It has the form of ``L_v`` in the table, ``c_s \Delta z (1 - Ri / Pr)^{1/4}``,
    with three different inputs:

      - The Prandtl number ``Pr`` depends on ``Ri``. It is not the neutral constant ``Pr_t``.
      - The stratification ``N^2`` is the moist buoyancy gradient weighted by the cloud fraction,
        not that of either saturated or unsaturated air.
      - The strain rate norm is that of the vertical shear of the horizontal wind alone,
        without the gradients of ``w``.

    This length sets the subgrid-scale variances.
    It never forms an eddy viscosity ``L^2 |\boldsymbol{S}|``.

## Anisotropic minimum dissipation

The minimum-dissipation closure chooses the smallest eddy viscosity that keeps
the resolved kinetic energy from growing at the grid scale, which makes it
sensitive to grid anisotropy without an explicit filter-width prescription.
Writing ``\hat{\partial}_i = \Delta_i \partial_i`` for the grid-scaled
derivative, the viscosity is

```math
\nu_t = \max \left[ 0, \, -c_{amd} \frac{(\hat{\partial}_k u_i)(\hat{\partial}_k u_j) S_{ij}}{(\partial_l u_m)(\partial_l u_m)} \right] ,
```

and each scalar gets its own diffusivity,

```math
D_\psi = \max \left[ 0, \, -c_{amd} \frac{(\hat{\partial}_k u_i)(\hat{\partial}_k \psi)(\partial_i \psi)}{(\partial_l \psi)(\partial_l \psi)} \right] ,
```

in which the scalar derivatives ``\partial_i \psi`` are the horizontal ones in
the horizontal tendency and the vertical one in the vertical tendency, so each
scalar has a separate horizontal and vertical diffusivity. The velocity
gradients in the viscosity are the full three-dimensional ones. The numerators
use the grid-scaled derivatives and the denominators do not, so the ratio has
the dimensions of a diffusivity. Clipping at zero removes backscatter. There is
no Prandtl number: momentum and each scalar are treated separately.

The closure has a single switch: `amd_les: true` applies both the horizontal and the vertical tendency.

The coefficient ``c_{amd}`` is set by the `c_amd` configuration key, default
0.29. It is the one coefficient among these closures that is read from the YAML
configuration rather than from ClimaParams; the default configuration has a
TODO to move it to `parameters.toml`.

## Constant horizontal diffusion

The simplest option applies a fixed horizontal diffusivity to the scalars —
the split energy flux and the grid-scale tracers — and leaves momentum alone.
It is switched on with `constant_horizontal_diffusion: true`, and the
diffusivity comes from the `D_horizontal_diffusion` parameter, default
``5 \times 10^5`` m² s⁻¹. No configuration in the repository currently enables
it.

## Boundary conditions and surface fluxes

The vertical scalar fluxes vanish at the surface and at the model top: the
divergence operator applied to energy and the tracers imposes a zero-flux
boundary condition at both ends. Momentum is handled differently. The face
strain rate is built with a zero vertical velocity gradient at the boundaries,
but the horizontal gradients still contribute to the boundary stress, and the
horizontal-momentum divergence applies that stress as computed; the
vertical-momentum operator imposes zero divergence at the boundaries rather than
zero flux. Either way the closure supplies no wall-layer stress of its own.
Surface fluxes do not enter through these boundary conditions. They are the
bottom boundary fluxes of the implicit column solve in
`step_vertical_diffusion_and_surface!`, so surface drag and the surface enthalpy
and moisture fluxes are applied whether or not an LES closure is active; see
[Surface Conditions](surface_conditions.md).

## Relation to the other diffusion schemes

**Prescribed vertical diffusion** (`vert_diff`) is a boundary-layer closure with
a prescribed diffusivity profile. It uses the same water-enthalpy decomposition
and suspended-species diffusion as the LES closures, and interpolates the
diffusivity to faces by the harmonic mean. See
[Diffusion](diffusion.md).

**PROPHET.** The LES closures and the PROPHET horizontal diffusive flux both
apply horizontal subgrid-scale diffusion to the same fields, so combining
`edmfx_sgs_horizontal_diffusive_flux` with `smagorinsky_lilly` or `amd_les` is
rejected at configuration time; see
[PROPHET Horizontal Diffusion](prophet_horizontal_diffusion.md).

**Hyperdiffusion** is a numerical filter rather than a turbulence closure, and
nothing in the code couples the two: whether it runs alongside an LES closure is
left to the configuration. The Smagorinsky and AMD configurations set
`hyperdiff: ~`, since the closure already damps the grid scale. See
[Hyperdiffusion](hyperdiffusion.md).

**Implicit vertical diffusion.** The vertical Smagorinsky–Lilly fluxes of
enthalpy, total water, microphysics species, passive tracers, and horizontal
momentum, and the vertical stress ``-2 \nu_t \partial_z w`` of ``u_3``, are
solved implicitly, column by column, in the post-ARK column physics step
(`step_vertical_diffusion_and_surface!`), with the eddy viscosity of the state
at the start of the step. The remaining strain terms of the vertical stress,
including ``\partial_z (\rho \nu_t \nabla_h w)``, are explicit
(`vertical_smagorinsky_lilly_explicit_tendency!`). The AMD closure stays
explicit. See
[Implicit Solver](implicit_solver.md#Post-ARK-Lie-split-column-physics).

## Configuration and diagnostics

| Key                             | Default | Values                                |
|:------------------------------- |:------- |:------------------------------------- |
| `smagorinsky_lilly`             | `~`     | `~`, `"UVW"`, `"UV"`, `"W"`, `"UV_W"` |
| `amd_les`                       | `false` | Boolean                               |
| `c_amd`                         | 0.29    | Float                                 |
| `constant_horizontal_diffusion` | `false` | Boolean                               |

Worked examples:
[`les_isdac_box.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/les_isdac_box.yml)
and
[`box_density_current_test.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/box_density_current_test.yml)
use `"UVW"`,
[`rcemipii_box_CRM_1M.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/rcemipii_box_CRM_1M.yml)
uses `"UV_W"`, and
[`plane_density_current_test_amd.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/plane_density_current_test_amd.yml)
and
[`baroclinic_wave_equil_amd.yml`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/config/model_configs/baroclinic_wave_equil_amd.yml)
use AMD.

The Smagorinsky closure exposes its diffusivities and strain-rate norms as the
`Dh_smag`, `Dv_smag`, `strainh_smag`, and `strainv_smag` diagnostics. AMD
exposes none.

## Symbols

| Symbol                                   | Meaning                                                      | Units  |
|:---------------------------------------- |:------------------------------------------------------------ |:------ |
| ``c_s``, ``c_{amd}``                     | Smagorinsky and minimum-dissipation coefficients             |        |
| ``D``, ``D_\psi``                        | Eddy diffusivity, of scalar ``\psi``                         | m² s⁻¹ |
| ``f_b``                                  | Stratification correction to the mixing length               |        |
| ``L_h``, ``L_v``                         | Horizontal and vertical mixing length                        | m      |
| ``N``                                    | Buoyancy frequency, of unsaturated air or of saturated cloud | s⁻¹    |
| ``Pr_t``                                 | Neutral turbulent Prandtl number                             |        |
| ``Ri``                                   | Gradient Richardson number                                   |        |
| ``\boldsymbol{S}``, ``\boldsymbol{S}_v`` | Resolved strain-rate tensor and its vertical part            | s⁻¹    |
| ``\Delta x``, ``\Delta y``, ``\Delta z`` | Horizontal node spacing and layer thickness                  | m      |
| ``\nu_t``                                | Eddy viscosity                                               | m² s⁻¹ |

## Where this is implemented

| Concept                                                            | Source                                                                                                                                                                                            |
|:------------------------------------------------------------------ |:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Smagorinsky–Lilly viscosity, stratification correction, tendencies | [`smagorinsky_lilly.jl`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/les_sgs_models/smagorinsky_lilly.jl)                                                       |
| Anisotropic minimum dissipation                                    | [`anisotropic_minimum_dissipation.jl`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/les_sgs_models/anisotropic_minimum_dissipation.jl)                           |
| Constant horizontal diffusion                                      | [`constant_horizontal_diffusion.jl`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/les_sgs_models/constant_horizontal_diffusion.jl)                               |
| Strain rate and its norm                                           | [`src/utils/utilities.jl`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/utils/utilities.jl)                                                                                               |
| Prescribed vertical diffusion, for contrast                        | [Diffusion](diffusion.md)                                                                                                                                                                         |
| Surface fluxes                                                     | [`column_physics/vertical_diffusion.jl`](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/column_physics/vertical_diffusion.jl) (`step_vertical_diffusion_and_surface!`) |
| Model types                                                        | [`ClimaAtmos.EddyViscosityModel`](@ref), [`ClimaAtmos.SmagorinskyLilly`](@ref), [`ClimaAtmos.AnisotropicMinimumDissipation`](@ref), [`ClimaAtmos.ConstantHorizontalDiffusion`](@ref)              |

See [Configuration Options](configuration_options.md) for the keys named here.

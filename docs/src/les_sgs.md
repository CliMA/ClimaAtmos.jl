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

The viscosity ``\nu_t`` and the diffusivity ``D`` can have different values
for different components of the fluxes:
Smagorinsky–Lilly has an option with two viscosities,
and anisotropic minimum dissipation has separate horizontal and vertical diffusivities.
The strain rate is assembled on both centers and faces,
from the full three-dimensional velocity gradient.
Its norm is ``|\boldsymbol{S}| = \sqrt{2 \boldsymbol{S} : \boldsymbol{S}}``.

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
and the constant horizontal diffusion use the same diffusivity ``D`` for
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

The momentum flux ``\boldsymbol{\mathcal{T}}`` consists of the covariances
of the eddy velocities ``u'``, ``v'`` and ``w'``.
Apart from their isotropic part, which it neglects,
the closure sets each covariance proportional to the strain rate component with the same indices,

```math
\overline{u_i' u_j'} = -2 \nu S_{ij} , \qquad
\text{for example} \quad \overline{u'w'} = -2 \nu S_{13} ,
```

where ``\nu`` is the viscosity of the eddies that cause the covariance.
The covariance ``\overline{u'w'}`` is the vertical flux of ``u``,
and it is also the horizontal flux of ``w``.

Through these covariances, the eddies receive kinetic energy from the resolved flow at the rate

```math
P = - \sum_{i,j} \overline{u_i' u_j'} \, S_{ij} .
```

The closure assumes that the eddies lose this energy as fast as they receive it,
by dissipation and by work against the stratification.
The viscosity follows from this energy balance and two further assumptions:
one about the size of the eddies, and one about the covariances that they cause.

### One viscosity for all directions

The original closure is made for a grid with similar spacing in all directions.
The configuration key `smagorinsky_lilly` selects it with the value `"UVW"`.
Its assumptions are:

  - The largest unresolved eddies have one size,
    the grid scale ``\Delta = (\Delta x \Delta y \Delta z)^{1/3}``.
  - These eddies move air in all directions and cause all covariances.
    They receive energy through every component of the strain rate.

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
The buoyancy frequency ``N`` is that of the virtual potential temperature ``\theta_v``.

!!! details "Derivation from the energy balance"

    With one viscosity, the eddies receive energy at the rate ``P = \nu_t |\boldsymbol{S}|^2``.
    This production equals the sum of buoyancy destruction and dissipation ``\epsilon``,
    which depends on the size of the eddies,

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
  - The same eddies do not cause all covariances.
    Vertical shear produces eddies whose size depends on the depth of the sheared layer.
    They add little to the horizontal fluxes of ``u`` and ``v``,
    which come mainly from eddies as large as the horizontal spacing.
    With one viscosity, however, the vertical shear would largely determine these fluxes as well,
    because vertical gradients are usually larger than horizontal gradients.

With the value `"UV_W"`, the closure therefore makes two other assumptions:

  - The largest unresolved eddies have two sizes.
    Horizontal eddies have the size ``\Delta x``, and vertical eddies have the size ``\Delta z``.
  - Horizontal eddies are wide and flat, whereas vertical eddies move air in all directions.
    Because of mass conservation, the vertical motion of a flat eddy
    is much slower than its horizontal motion.
    The closure neglects it and assumes that horizontal eddies have no vertical velocity ``w'``.
    Vertical eddies therefore cause every covariance that contains ``w'``.
    Horizontal eddies cause the other covariances,
    where the closure neglects the much smaller vertical eddies.

The strain rate divides in the same way, ``\boldsymbol{S} = \boldsymbol{S}_h + \boldsymbol{S}_v``, with

```math
\boldsymbol{S}_h =
\begin{pmatrix}
S_{11} & S_{12} & 0 \\
S_{12} & S_{22} & 0 \\
0 & 0 & 0
\end{pmatrix} , \qquad
\boldsymbol{S}_v =
\begin{pmatrix}
0 & 0 & S_{13} \\
0 & 0 & S_{23} \\
S_{13} & S_{23} & S_{33}
\end{pmatrix} ,
```

and each kind of eddy has its own viscosity,

```math
\boldsymbol{\mathcal{T}} = -2 \nu_h \boldsymbol{S}_h - 2 \nu_v \boldsymbol{S}_v .
```

The vertical viscosity ``\nu_v`` thus belongs to both fluxes that ``\overline{u'w'}`` represents,
the vertical flux of ``u`` and the horizontal flux of ``w``.

Each kind of eddy receives energy only through the covariances that it causes,
and therefore only from its own part of the strain rate.
Only the vertical eddies do work against the stratification, because this work requires ``w'``.
The energy balance of each kind then gives its viscosity,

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

In a sheared wind ``u = s z``, the vertical norm equals the shear ``|s|``, and ``Ri = N^2 / s^2``.

!!! details "Derivation from the energy balance"

    The horizontal eddies receive energy at the rate ``\nu_h |\boldsymbol{S}_h|^2``,
    and the vertical eddies at the rate ``\nu_v |\boldsymbol{S}_v|^2``,

    ```math
    \begin{aligned}
    \nu_h |\boldsymbol{S}_h|^2 &= \epsilon_h , &
    \epsilon_h &= \frac{\nu_h^3}{(c_s \Delta x)^4} , \\
    \nu_v |\boldsymbol{S}_v|^2 &= \frac{\nu_v}{Pr_t} N^2 + \epsilon_v , &
    \epsilon_v &= \frac{\nu_v^3}{(c_s \Delta z)^4} .
    \end{aligned}
    ```

    The resolved flow loses the sum, ``P = \nu_h |\boldsymbol{S}_h|^2 + \nu_v |\boldsymbol{S}_v|^2``,
    which is never negative.

    Bryan and Rotunno [BryanRotunno2009](@cite) derive two viscosities in the same way,
    from an energy balance whose dissipation they split into a horizontal and a vertical part.

Scalars follow the same division.
Their horizontal fluxes do not contain ``w'`` and use the diffusivity ``D_h = \nu_h / Pr_t``.
Their vertical flux contains ``w'`` and uses ``D_v = \nu_v / Pr_t``.

ClimaAtmos departs from this division in one place:
the horizontal fluxes of ``w`` use ``\nu_h``, although they contain ``w'``.
All horizontal fluxes therefore use ``\nu_h`` or ``D_h``, and all vertical fluxes use ``\nu_v`` or ``D_v``.
[Modeling choices and limitations](#Modeling-choices-and-limitations) describes the consequences.

### Modeling choices and limitations

**Horizontal fluxes of ``w``.**
The energy balance gives ``\nu_v`` for these fluxes, because they contain ``w'``.
Bryan and Rotunno, [CM1](https://github.com/NCAR/CM1/blob/21.1/src/turb.F)
and the three-dimensional Smagorinsky option of
[WRF](https://github.com/wrf-model/WRF/blob/v4.8.1/dyn_em/module_diffusion_em.F) use it there.
ClimaAtmos uses ``\nu_h`` instead, so the two fluxes that ``\overline{u'w'}`` represents differ,
and the resolved flow loses energy at the rate

```math
\nu_h |\boldsymbol{S}_h|^2 + \nu_v |\boldsymbol{S}_v|^2
+ 2 (\nu_h - \nu_v) \left( S_{13} \, \partial_x w + S_{23} \, \partial_y w \right) .
```

The energy balance does not contain the last term, which can have either sign.
At the edge of an updraft in a sheared wind,
it can be negative and larger in magnitude than the sum of the other terms.
The closure then adds kinetic energy to the resolved flow.

In convective clouds, however, ``\nu_v`` would mix ``w`` too weakly in the horizontal.
Eddies smaller than ``\Delta x`` have strong vertical velocities there,
contrary to the assumption that horizontal eddies have no ``w'``,
and ``\nu_v`` is usually much smaller than ``\nu_h`` on grids with ``\Delta x \gg \Delta z``.

On grids with ``\Delta x > \Delta z``, two other models also mix ``w`` more strongly than ``\nu_v`` would.
[SAM](https://github.com/E3SM-Project/E3SM/blob/v3.2.0/components/eam/src/physics/crm/sam/SGS_TKE/diffuse_mom3D.F90)
multiplies ``S_{13}`` by a larger viscosity in the horizontal flux of ``w`` than in the vertical flux of ``u``.
[MPAS-Atmosphere](https://github.com/MPAS-Dev/MPAS-Model/blob/v8.4.2/src/core_atmosphere/dynamics/mpas_atm_dissipation_models.F)
mixes ``w`` like a scalar, with the horizontal flux ``-\nu_h \partial_x w``.
In both, the two fluxes that ``\overline{u'w'}`` represents differ.

**Vertical flux of ``w``.**
The closure with two viscosities uses ``\nu_v`` for ``\overline{w'w'}``.
CM1 and the three-dimensional Smagorinsky option of WRF use the horizontal viscosity for it.
CM1 accordingly has ``S_{33}`` in the horizontal norm,
and WRF uses the norm of the full tensor for both viscosities.
One viscosity for all three normal components has an advantage:
without their isotropic part, the three normal covariances must add up to zero.
With ``\nu_v`` for ``S_{33}``, their sum is ``2 (\nu_h - \nu_v) S_{33}`` in nearly incompressible flow.

**Closures in one direction only.**
The value `"UV"` applies only the horizontal fluxes, including those of ``w``, with ``\nu_h``.
The value `"W"` applies only the vertical fluxes, with ``\nu_v``.
Either value includes ``\overline{u'w'}`` in only one of the two fluxes that it represents,
so the resolved flow does not lose energy at the rate that the energy balance assumes.
The closure can then add kinetic energy to the resolved flow,
for example at the edge of an updraft in a sheared wind.

**Sloped terrain.**
Over terrain, the layers slope,
so the flux through them also contains covariances without ``w'``.
With `"UV_W"`, the closure uses ``\nu_v`` for these as well,
which is another departure from its energy balance.

**Unstable air.**
Where ``Ri < 0``, buoyancy produces eddies in addition to the shear,
and the energy balance gives ``f_b > 1``.
The closure keeps ``f_b = 1``, so it mixes less in unstable layers than models without this limit.

**Saturated air.**
The buoyancy frequency is that of unsaturated air, also in cloud.
In saturated air, latent heat offsets a large part of the stratification,
so the closure mixes too little there.

**Eddies between the two grid scales.**
The vertical length ``c_s \Delta z`` represents only eddies that are about as large as a layer.
With a horizontal spacing of a few kilometers,
the eddies of the boundary layer and of convective clouds are larger than a layer,
but too small for the horizontal grid.
They are neither resolved nor represented by the closure.

### Values at cell centers

At centers, the vertical gradients of the horizontal wind and of ``\theta_v``
are means over the two faces of the cell.
In the lowest and highest cells, they are the values at the interior face,
because the gradient at the boundary face is set to zero and left out of the mean.

### Axes and parameters

The `smagorinsky_lilly` configuration key selects the fluxes that the closure applies,
and the mixing lengths ``L_h`` of ``\nu_h`` and ``L_v`` of ``\nu_v``:

| Value    | Acts on                                            | Mixing lengths                                             |
|:-------- |:-------------------------------------------------- |:---------------------------------------------------------- |
| `"UVW"`  | Horizontal and vertical, with one viscosity        | ``L_h = L_v = c_s (\Delta x \Delta y \Delta z)^{1/3} f_b`` |
| `"UV"`   | Horizontal only                                    | ``L_h = c_s \Delta x``                                     |
| `"W"`    | Vertical only                                      | ``L_v = c_s \Delta z f_b``                                 |
| `"UV_W"` | Horizontal and vertical, with separate viscosities | ``L_h = c_s \Delta x``, ``L_v = c_s \Delta z f_b``         |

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
        not the vertical gradient of ``\theta_v``.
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
left to the configuration.
The Smagorinsky and AMD configurations set `hyperdiff: ~`,
because the closure already damps the grid scale.
See [Hyperdiffusion](hyperdiffusion.md).

**Implicit vertical diffusion.** The vertical Smagorinsky–Lilly fluxes of
enthalpy, total water, microphysics species, passive tracers, and horizontal
momentum, and the vertical stress ``-2 \nu_v \partial_z w`` of ``u_3``
(with `"UVW"`, ``\nu_v = \nu_t``), are
solved implicitly, column by column, in the post-ARK column physics step
(`step_vertical_diffusion_and_surface!`), with the eddy viscosity of the state
at the start of the step. The remaining strain terms of the vertical stress,
including ``\partial_z (\rho \nu_v \nabla_h w)``, are explicit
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

| Symbol                                     | Meaning                                                   | Units  |
|:------------------------------------------ |:--------------------------------------------------------- |:------ |
| ``c_s``, ``c_{amd}``                       | Smagorinsky and minimum-dissipation coefficients          |        |
| ``D``, ``D_\psi``                          | Eddy diffusivity, of scalar ``\psi``                      | m² s⁻¹ |
| ``D_h``, ``D_v``                           | Horizontal and vertical eddy diffusivity                  | m² s⁻¹ |
| ``f_b``                                    | Stratification correction to the mixing length            |        |
| ``L_h``, ``L_v``                           | Horizontal and vertical mixing length                     | m      |
| ``N``                                      | Buoyancy frequency from the virtual potential temperature | s⁻¹    |
| ``Pr_t``                                   | Neutral turbulent Prandtl number                          |        |
| ``Ri``                                     | Gradient Richardson number                                |        |
| ``\boldsymbol{S}``                         | Resolved strain-rate tensor                               | s⁻¹    |
| ``\boldsymbol{S}_h``, ``\boldsymbol{S}_v`` | Parts of ``\boldsymbol{S}`` without and with the index 3  | s⁻¹    |
| ``\Delta x``, ``\Delta y``, ``\Delta z``   | Horizontal node spacing and layer thickness               | m      |
| ``\nu_t``                                  | Eddy viscosity                                            | m² s⁻¹ |
| ``\nu_h``, ``\nu_v``                       | Viscosity of the horizontal and of the vertical eddies    | m² s⁻¹ |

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

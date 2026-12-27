# PROPHET: Discretization and Time Stepping

The [PROPHET equations](prophet.md) are continuous. This page gives their
discrete form: the spatial discretization, the split between the ARK stages and
the post-ARK column physics, and the implicit column sweeps that let the scheme
run at the dynamical core's timestep. It also collects the regularizations that
keep the scheme well behaved where the drafts are nearly empty or nearly fill
the cell.

Two things make the draft equations harder to time-step than the resolved ones.
Updraft vertical velocities are large, ``O(10)`` m s⁻¹, while the vertical grid
spacing near the surface is small, ``O(10)`` m, so an explicit treatment of the
vertical draft advection would cap the timestep at a few seconds. The draft mass
variable ``\hat{\rho}^j`` can also approach zero, and the equations divide by
it. Both are handled at the time-discretization level.

## Spatial discretization

PROPHET uses the same discretization as the dynamical core: a horizontal
spectral-element method and vertical finite differences on a Lorenz staggered
grid, with the draft vertical velocity ``u_3^j`` on faces and everything else at
cell centers. The operators, the strong/weak/split-form choices, and the
notation used below are defined once in
[Discretization and Operators](discretization.md); this page uses them without
restating them.

Two reconstructed velocities appear, as in the resolved equations:

```math
\tilde{\boldsymbol{u}}^j = WI^f(\rho J, \boldsymbol{u}_h) + \boldsymbol{u}_v^j ,
\qquad
\bar{\boldsymbol{u}}^j = \boldsymbol{u}_h + I^c(\boldsymbol{u}_v^j) .
```

Note the weight in the face reconstruction. Mass conservation for the draft
would call for ``\hat{\rho}^j J``, but that weight vanishes with the draft area;
the code uses the grid-mean weight ``\rho J``, the same weighted interpolation
as for the resolved velocity. The horizontal part of the face velocity is
therefore shared with the grid mean, and only the vertical covariant component
is draft-specific.

The draft kinetic energy at centers is built the same way as the resolved one,

```math
\kappa^j = \tfrac{1}{2} \left( \boldsymbol{u}_h \cdot \boldsymbol{u}_h
  + 2 \boldsymbol{u}_h \cdot I^c(\boldsymbol{u}_v^j)
  + I^c(\boldsymbol{u}_v^j \cdot \boldsymbol{u}_v^j) \right) ,
```

and the purely vertical part

```math
\kappa_v^j = \tfrac{1}{2} \, \boldsymbol{u}_v^j \cdot \boldsymbol{u}_v^j
```

is evaluated separately at faces: the post-ARK column sweep integrates the
vertical advection it generates, so the explicit kinetic-energy gradient
excludes it.

No-flux boundary conditions are imposed exactly as for the resolved velocity.
The third contravariant component of the face velocity is required to vanish at
the surface and at the model top, which fixes the covariant component there:

```math
u_3^j = - \frac{g^{31} u_1 + g^{32} u_2}{g^{33}} .
```

### Draft mass

Horizontally, the flux-form continuity equation uses the weak divergence
`split_divₕ(ρa ᶜuʲ, 1)`. Vertically, the draft continuity, momentum, and scalar
equations run per column in `step_edmf_and_env_turbulence!`
(level-parallel column kernels in `column_physics/edmf_*.jl`). Each substep
runs `edmfx_updraft_picard_rounds` (default 2) predictor rounds, each solving
``u_3^j``, then ``\hat{\rho}^j`` (two passes), then provisional draft scalars
(with one-moment phase relaxation) from the entry state, which give the draft
temperature, density, and density excess the next round reads. A final pass
solves ``u_3^j`` and ``\hat{\rho}^j`` once more, and the two-stream scalar
kernels then solve the draft and grid-mean scalars with the final fluxes.
Columns without draft mass and without a surface mass source skip the predictor
rounds. The ``\hat{\rho}^j`` solve is tridiagonal:

```math
\left(\frac{1}{\Delta t} - (\varepsilon_{\mathrm{dyn}} - \delta_{\mathrm{buoy}} - \delta_{\mathrm{conv}})
+ \frac{\mathrm{out}_{\mathrm{top}} + \mathrm{out}_{\mathrm{bot}}}{J_k}\right)
\hat{\rho}^j_{\mathrm{new},k} + \cdots
= \frac{\hat{\rho}^j_{\mathrm{in},k}}{\Delta t} + \delta_{k,1} E_{\mathrm{sfc}} .
```

Here ``\varepsilon_{\mathrm{dyn}}`` is the dynamical entrainment rate;
turbulent entrainment exchanges mass in both directions and is absent from the
``\hat{\rho}^j`` row. Interior rows retain the full implicit upwind fluxes
matching the draft scalar and grid-mean solves, and place convergence
detrainment on the diagonal in Patankar form: under converging effective mass
flux (``D^c F_{\mathrm{eff}} < 0`` in occupied cells, built from
``\hat{\rho}_{\mathrm{eff}} = \max(\hat{\rho}_{\mathrm{in}}, \hat{\rho}_{\mathrm{iter}})``),
``\delta_{\mathrm{conv}} = (1 - \omega_k)\max(0, -D^c F_{\mathrm{eff}}) / \hat{\rho}_{\mathrm{eff}} \ge 0``
with ``\omega_k = \mathrm{clamp}(U_k (1 - L_k c_{\delta\nabla}), 0, 1)``
using the upper and lower area limiters ``(U_k, L_k)``. Pass 1 omits
``\delta_{\mathrm{conv}}`` so the predictor bounds the pass-2 solution from
above in filling front cells (``\hat{\rho}^j_{\mathrm{pass2}} \le \hat{\rho}_{\mathrm{eff}}``).
The diagonal is floored
at ``0.1/\Delta t`` for positivity, and the top cell detrains its inflow
completely (dropping the upward sub-diagonal). After pass 2, if any cell
exceeds the upper cap
``\hat{\rho}^j_{\max} = \min(a_{\max}\rho^j, \min(a_{\max}, 1 - 10^{-4})\rho_{\mathrm{adv}})``,
a conditional third pass scales the pass-2 diagonal by
``\max(1, \hat{\rho}^j_{\mathrm{pass2}} / \hat{\rho}^j_{\max})``, enforcing
``0 \le \hat{\rho}^j \le \hat{\rho}^j_{\max}`` while keeping the implied
detrainment non-negative in every cell (including cells above a capped cell).
Over terrain, the vertical flux of ``\hat{\rho}^j`` and of every draft
scalar uses the full contravariant draft velocity ``u^{3j} = u_h^3 + g^{33} u_3^j``, with the same face value of ``u_h^3`` as the grid-mean ``u^3``, so the
draft velocity relative to the grid mean is ``u^{3j} - u^3 = g^{33} (u_3^j - u_3)``.

### Draft scalars

Horizontally, all draft scalars are advected in advective form. The code uses
the split, skew-symmetric divergence in the combination that makes the advective
form exact,

```math
- \mathcal{D}^{split}_h(\bar{\boldsymbol{u}}^j, \psi^j)
+ \psi^j \, \mathcal{D}^{split}_h(\bar{\boldsymbol{u}}^j, 1) ,
```

so that a uniform ``\psi^j`` produces no tendency regardless of the divergence
of the draft velocity. Vertically, the post-ARK column step advances each draft
scalar ``\chi^j`` in mass-flux form (`_EDMFUpdraftMatrixF2C` and
`_EDMFUpdraftRHSF2C`) sharing the exact draft mass flux
``F^1_f = c^1_f \hat{\rho}^1_{\mathrm{new,don}}`` of the ``\hat{\rho}^1``
continuity solve (``c^1_f = \langle J \rho^1 \rangle_f u^{31}_f / \rho^1_{\mathrm{don}}``,
with ``\langle J \rho^1 \rangle_f`` the arithmetic face mean and the donor cell
taken on the sign of ``u^{31}_f``), coupling vertical advection, eddy diffusion
at diffusivity ``f_j K_h`` (``f_j =`` `edmfx_updraft_kh_diffusion_factor`),
total entrainment relaxation
``\varepsilon = \varepsilon_{\mathrm{dyn}} + \varepsilon_{\mathrm{turb}}`` toward
``\chi^0_{\mathrm{in}}``, the surface mass-flux source ``E_{\mathrm{sfc}}``
(entering at the buoyant surface value ``\chi_b`` for ``h_s`` and ``q_t`` and
at ``\chi^0_{\mathrm{in},1}`` for other scalars), and one-moment
cloud-condensate phase relaxation ``r_{\mathrm{rel}}`` when enabled.
Subtracting ``\chi^1_{\mathrm{new},k}`` times the discrete ``\hat{\rho}^1``
continuity balance eliminates detrainment identically and yields a monotone
M-matrix tridiagonal system for `edmfx_upwinding: first_order`:

```math
\left[J_k \hat{\rho}^1_{\mathrm{in},k}
  + \Delta t \left(F^{1,+}_{k-1/2} + F^{1,-}_{k+1/2}
    + J_k \hat{\rho}^1_{\mathrm{new},k} (\varepsilon_k + r_{\mathrm{rel},k})
    + \delta_{k,1} J_1 E_{\mathrm{sfc}}
    + G^1_{k+1/2} + G^1_{k-1/2}\right)\right] \chi^1_{\mathrm{new},k}
- \Delta t (\cdots)
= J_k \hat{\rho}^1_{\mathrm{in},k} \chi^1_{\mathrm{in},k} + \cdots .
```

Because the row uses the exact discrete draft continuity balance, a draft
advancing into an empty cell (``\hat{\rho}^1_{\mathrm{in},k} = 0``,
``F^{1,+}_{k-1/2} > 0``) carries the upwind draft scalar without dilution, and
in pure advection the draft content changes by exactly
``-(\Delta t / J_k) \Delta(F^1 \hat{\chi}^1)``. On cells whose entry mass plus
inflow and surface source over the substep is at most
``\mathrm{eps}^2 J_k \rho_k`` (`_updraft_cell_is_empty`), the row uses the
velocity form with contravariant volume flux ``V^1 = J^f u^{31}``. The
discretization of the advective terms is selected by `edmfx_upwinding`:
`first_order` (default) uses upwind face fluxes, while `none` uses centered
face values in every row whose centered diagonal is at least 0.1 times the
first-order diagonal and the `first_order` row elsewhere (strongly divergent
draft mass flux). The resolvability argument of
[the high-resolution limit](prophet.md#The-high-resolution-limit) bears on the
choice of `edmfx_upwinding`: upwinding adds numerical diffusion to the draft
variables, which acts like a residual subgrid flux and competes with the
physical closure as the grid is refined.

The buoyancy source in the energy equation is evaluated at centers from the
face-interpolated draft velocity and the normalized density excess,

```math
\left[ \frac{\partial h_s^j}{\partial t} \right]_{\mathrm{buoy}}
= I^c(\boldsymbol{u}_v^j) \cdot \frac{\rho^j - \rho}{\rho^j} \, G^c[\Phi] .
```

Under non-equilibrium microphysics, `step_coupled_microphysics_sedimentation!`
integrates draft condensate sedimentation and microphysical phase changes
top-down per column. For each sedimenting draft condensate or precipitation
species ``q_\mu^{\sigma j}``, sedimentation exchanges mass with the
environment where ``\partial_z a^j \ne 0``, and each intensive draft scalar
``\chi^j`` receives ``(S_\chi - \chi^j S) / \hat{\rho}^j``, with ``S = \sum_\mu S_\mu``
the draft-mass sedimentation source, ``S_\chi`` its own sedimentation tendency
(``S_\mu`` for ``q_\mu^{\sigma j}``, ``S`` for ``q_t^j``, and the condensate
enthalpy sedimentation source for ``h_s^j``), and zero for the other draft
tracers.

### Draft vertical momentum

Breaking the curl and cross-product terms into horizontal and vertical
contributions and dropping the terms that vanish
(``\nabla_v \times \boldsymbol{u}_v = 0``) leaves, for the explicit part,

```math
\frac{\partial \boldsymbol{u}_v^j}{\partial t}
= - \left( C^f[\boldsymbol{u}_h]
    + \mathcal{C}_h[\boldsymbol{u}_v^j] \right) \times I^f(\boldsymbol{u}_h)
  - G^f \left[ \kappa^j - I^c(\kappa_v^j) \right]
  + \text{hyperdiffusion} .
```

Subtracting ``I^c(\kappa_v^j)`` removes the purely vertical kinetic-energy
gradient, the ``\partial_z(w^2/2)`` advection, which the post-ARK column sweep
integrates together with buoyancy, pressure drag, Rayleigh damping, and
entrainment in an upward face-by-face quadratic scan (`_EDMFU3SweepKernel`,
`_EDMFUpdraftU3QuadraticCoeffsC2F`, `_updraft_u3_quadratic_step` in `column_physics/edmf_updraft_dynamics.jl`).
Eliminating the environment velocity in favor of ``u_3^1`` introduces factors of
``1 / a^0`` (with ``a^0 = \mathrm{clamp}(1 - a^1, 1 - a_{\max}, 1)``) into the
entrainment and pressure-drag coefficients, yielding at each interior face ``f``
the backward-Euler quadratic

```math
a_f (u_{3,f}^1)^2 + b_f u_{3,f}^1 + c_{\mathrm{base},f} - \kappa_{v,f-1}^1 = 0,
```

where ``a_f = \frac{1}{2}\overline{(\varepsilon_{v}/(a^0)^2 + d_c/a^0)}_f / \Delta z_f + \frac{1}{2} g^{33}_f``,
``b_f = 1/\Delta t + \frac{1}{2}\overline{((\varepsilon_{\mathrm{nv}} + \varepsilon_{\mathrm{turb}})/a^0)}_f + \beta_{\mathrm{Rayleigh},f}``,
``c_{\mathrm{base},f} = -u_{3,\mathrm{in},f}^1 / \Delta t + (1 - \alpha_b)\overline{\rho_{\mathrm{diff}}^1}_f (\partial \Phi / \partial z)_f``,
and ``\kappa_{v,f-1}^1 = \frac{1}{2} g^{33}_{f-1} (u_{3,f-1}^1)^2`` is carried upward
from the face below. The scan takes the non-negative root
``u_{3,f}^1 = \min\bigl(w_{\max} / \sqrt{g^{33}_f},\, \max(0, -2 c_{\mathrm{neg}} / (b_f + \sqrt{b_f^2 - 4 a_f c_{\mathrm{neg}}}))\bigr)``
with ``c_{\mathrm{neg}} = \min(0, c_{\mathrm{base},f} - \kappa_{v,f-1}^1)``,
capping the physical vertical speed at ``w_{\max} = 50\ \mathrm{m\,s^{-1}}``
before advancing ``\kappa_{v,f}^1`` to the next face, and setting ``u_3^1 = 0``
on boundaries.

Across sharp cloud-top inversions, where an updraft entering an empty or nearly
empty capping cell turns negatively buoyant (``\rho_{\mathrm{diff}}^1`` rises
sharply with ``u_3^1``), repeated plain quadratic sweeps can lock onto a
two-cycle. For `edmfx_updraft_picard_rounds >= 2`, rounds `0` and `1` run the
plain quadratic scan and seed two face-stored iterates ``(u_A, r_A, m_A)`` and
``(u_B, r_B, m_B)`` in `ᶠtemp_UVWxUVW` (`:2..:5`, `:7..:8`), where
``r = \rho_{\mathrm{diff}}^1`` in the upper cell ``k = f + 1/2`` and
``m = J_k (\hat{\rho}^1_{\mathrm{in},k} / \Delta t + \max(0, \hat{\rho}^1_k)\max(0, \varepsilon_{\mathrm{tot},k}))``
is the paired non-upward cell mass supply rate. From round `2` onward,
`_pack_u3_secant_coeffs` orders the pair to ``u_1 < u_2`` (keeping ``m_2``
paired with ``u_2``). The upward draft mass flux through the face is
``F'_f \max(0, u + u_{h,0})`` with
``F'_f = \langle J \rho^1 \rangle_f g_f^{33} \hat{\rho}^1_{k-1} / \rho^1_{k-1}``
and ``u_{h,0} = u_{h,f}^3 / g_f^{33}``, so over sloped terrain with
``u_{h,0} < 0`` the upper cell receives no inflow for ``u \le -u_{h,0}`` and
``r_1`` holds up to that onset; the lower point is raised to
``u_1 \leftarrow \max(u_1, -u_{h,0})``. Faces are eligible when
``F'_f > \mathrm{tiny}``, ``u_2 > u_1``, and
``c_{\mathrm{base},2} > c_{\mathrm{base},1}`` (negative buoyancy feedback).
Whenever the ordered pair strictly brackets a root of the face quadratic
(``h(u_1) < 0 < h(u_2)``), `_rational_secant_root` interpolates
``c_{\mathrm{base},f}(u)`` linearly in the shifted inflow fraction
``\theta(u) = (u + u_{h,0}) / (u_s + u + u_{h,0})`` (with ``u_s = m_2 / F'_f``),
rescales to ``t = (u - u_1) / (u_2 - u_1) \in [0, 1]``, and solves the
resulting strictly convex cubic using `RootSolvers.NewtonsMethodAD` initialized
from the quadratic upper bound (falling back to the plain quadratic root where
no bracket exists). Rounds `3` and above update the stored pair in place via
sign-preserving bracket shrinking (`_update_u3_secant_history`, rolling
``A \leftarrow B, B \leftarrow \mathrm{new}`` outside the bracket). When a
bracket straddles the conservative empty-cell threshold
``u_{\mathrm{emp}} = \max(0, \delta u - u_{h,0})`` for `_updraft_cell_is_empty`
(with ``\delta u = m_{\mathrm{def}} / F'_f`` and
``m_{\mathrm{def}} = \max(0, \epsilon^2 J_k \rho_k / \Delta t - J_k \hat{\rho}^1_{\mathrm{in},k} / \Delta t)``,
omitting non-negative downward inflow and the surface source), the trial is
floored at
``\min\bigl(u_2, \max(2 \delta u - u_{h,0}, \mathrm{nextfloat}(u_{\mathrm{emp}}))\bigr)``
so only the inflow deficit is doubled over sloped terrain. With the default
`edmfx_updraft_picard_rounds = 2`, the final ``u_3^1`` solve is the first
rational-secant step, which closes the two-cycle at cloud-top faces. Each
further round adds one predictor pass and one bracket-shrinking step.

### Subgrid-scale fluxes onto the grid mean

Vertically, when `edmfx_sgs_mass_flux` is active (with a single draft, a prognostic flow, and an IMEX or Rosenbrock
integrator), `step_post_ark_physics!` unifies the resolved vertical scalar
transport and the two-stream EDMF mass-flux transport: `step_vertical_scalar_transport!`
reconstructs the resolved mass flux ``\tilde{F}`` and pre-transport extensive
scalars, defers vertical transport of all grid-mean scalars (including
prognostic `ρtke` and non-draft tracers), and rewinds ``\rho`` to its
pre-transport profile ``\rho^0`` (floored by the non-conservative
``10^{-3}\rho`` crash guard). Each subcycled `step_edmf_and_env_turbulence!`
substep then advances ``\rho`` by ``-(\Delta t_{\mathrm{sub}} / J_k) \Delta \tilde{F}``
(also floored at ``10^{-3}\rho``) together with the two-stream draft and
environment fluxes, and transports prognostic `ρtke` (when `use_prognostic_tke`
is `true`) and non-draft tracers over the substep at consistent density.

```math
F^1 = c^1 \hat{\rho}^1_{\mathrm{new,don}} ,
\qquad
F^0 = \tilde{F} - F^1 ,
```

so that the total grid-mean advective flux is the exact sum
``F^1 \hat{\chi}^1 + (\tilde{F} - F^1) \hat{\chi}^0`` of the draft and
environment fluxes (without unified transport,
``F^1_{\mathrm{rel}} = F^1 - a^1_{\mathrm{don}} \tilde{F}`` and
``F^0_{\mathrm{rel}} = -F^1_{\mathrm{rel}}``, with the donor cell of
``a^1_{\mathrm{don}}`` taken on the sign of ``\tilde{F}``).
`_solve_edmf_environment_and_grid_mean` solves a monotone M-matrix tridiagonal system
for the diagnostic environment ``\chi^0_{\mathrm{new}}`` using ``F^1 \hat{\chi}^1``
(with `edmfx_upwinding`), first-order upwind ``F^0 \hat{\chi}^0``, and draft
and environment vertical diffusion. Under `edmfx_upwinding: first_order`, the
draft flux matches the mass-flux draft scalar equation, so that the environment
right-hand side of a scalar carried exclusively by the drafts
(``\chi^0_{\mathrm{in}} \equiv 0``) is the amount the drafts detrain. Without
detrainment, it is zero, and the scalar stays out of the environment for every
``\tilde{F}``. Under `edmfx_upwinding: none`, the draft flux onto the grid mean
is centered at every face and matches the draft row only where that row is
centered.

`_compute_edmf_environment_fct_flux!` then applies the high-order anti-diffusive correction
of `grid_mean_upwinding` (stretched-grid third-order upwind with Zalesak FCT
for `vanleer_limiter`, unlimited third-order for `third_order`, zero for
`first_order`) strictly to the environment stream ``F^0``. For `q_tot`,
`q_lcl`, and `q_icl`, the inferred vapor correction
``A_{q_v} = A_{q_t} - A_{q_l} - A_{q_i}`` is additionally limited to keep
grid-mean vapor non-negative. In draft-free columns (``\hat{\rho}^1 \equiv 0``,
``F^0 = \tilde{F}``), this reduces to donor-cell transport by ``\tilde{F}``
with a limited third-order correction per scalar, as in the grid-mean scheme
(which transports vapor as a scalar of its own, where this sweep limits the
inferred vapor correction); in a dry
environment (``\chi^0 \equiv 0``), the correction vanishes identically. For
energy, the environment solve advances ``\eta^0 = h_s^0 + \kappa^0`` with
``-\tilde{F} \hat{\psi}`` (``\psi = \Phi + p / \rho_{\mathrm{adv}}``, taken
from the donor cell of ``\tilde{F}``) and
reconstructs the environment FCT correction on ``s^0 = \eta^0 - \psi``,
preserving both isothermal hydrostatic balance (``s^0 = \mathrm{const}`` when
``F^1 = 0``) and uniform total enthalpy (``\eta^1 = \eta^0 = \mathrm{const}``
when ``\tilde{F} = 0``). The realized subgrid, diffusive, and surface moisture
flux (total moisture flux minus the resolved water flux ``\tilde{F} \hat{q}_t``
already carried by ``\tilde{F}``) also increments ``\rho``, conserving column
dry-air mass.

The diffusive fluxes are evaluated at faces from the face-native diffusivities
``K_h``, ``K_u`` (see
[Closures](prophet_closures.md#Unresolved-inversions)):

  - The turbulent-mixing component ``K_h`` acts on the suspended water
    ``q_{t,\mathrm{eff}} = q_t - q_{\mathrm{rai}} - q_{\mathrm{sno}}`` and on
    the suspended cloud species (`ρq_lcl`, `ρq_icl`, `ρn_lcl`), which
    diffuse down their own gradients (species the drafts do not carry diffuse
    down their grid-mean gradients; the P3 ice scheme `2MP3` and its `ρn_ice`
    and rime species are not supported by the split column step); rain and snow
    receive no turbulent
    transport, so that rain shafts dominated by sedimentation are not smeared.
    Energy diffuses through the bracket of [Diffusion](diffusion.md),
    ``\mathcal{B} = c_p \nabla T + \nabla \Phi + (h_v + \Phi) \nabla q_{t,\mathrm{eff}} + (h_l - h_v) \nabla q_l^{\mathrm{cl}} + (h_i - h_v) \nabla q_i^{\mathrm{cl}}``,
    with ``c_p`` the heat capacity of the diffusing mixture and each
    thermodynamic coefficient evaluated at centers and interpolated to faces.
  - For `PrognosticEDMFX`, the grid-mean diffusive flux sums the environment and
    draft contributions with face weights ``w^0 = I^f(\hat{\rho}^0) K_h`` and
    ``w^j = f_j K_h / I^f(1/\max(\hat{\rho}^j, \epsilon))``
    (``f_j =`` `edmfx_updraft_kh_diffusion_factor`), and when
    `edmfx_sgs_diffusive_flux` and `edmfx_vertical_diffusion` are both enabled
    each draft scalar
    ``\chi^j \in \{h_s^j, q_t^j, q_l^{\mathrm{cl},j}, q_i^{\mathrm{cl},j}, n_l^{\mathrm{cl},j}\}``
    (with `2MP3` unsupported)
    receives ``-\max(\hat{\rho}^j, \epsilon)^{-1} D^c[-w^j G^f[\chi_{\mathrm{eff}}^j]]``,
    where ``q_{t,\mathrm{eff}}^j = q_t^j - q_r^j - q_s^j`` and
    ``h_{s,\mathrm{eff}}^j`` excludes non-diffusing rain and snow enthalpy. The
    harmonic face mean in ``w^j`` is the series conductance of the adjacent
    cells, so ``w^j / \hat{\rho}^j_c \le 2 f_j K_h`` and the intensive tendency
    is a bounded three-point diffusion of ``\chi^j`` for every value of
    ``\hat{\rho}^j_c`` (see [PROPHET](prophet.md)).
    When `edmfx_vertical_diffusion` is `false`, `PrognosticEDMFX` reduces to the
    environment diffusive flux ``-D^c[-w^0 G^f[\chi^0]]``.

### Hyperdiffusion

Draft variables are hyperdiffused for numerical stability, along
terrain-following coordinate surfaces, using the decomposed and unweighted
subdomain fields, with the energy and moisture contributions split into
sensible-heat, geopotential, and water terms as in the grid mean. See
[Hyperdiffusion](hyperdiffusion.md) for the operator and the reference-state
subtraction.

## The split between ARK stages and column physics

PROPHET terms are distributed between the explicit ARK stages and the post-ARK
column physics (see [Implicit Solver](implicit_solver.md)) like this. The
implicit ARK stage (`implicit_tendency!`) leaves the draft variables unchanged.
In the post-ARK step (`step_post_ark_physics!`), when `edmfx_sgs_mass_flux` is
active (with a single draft, a
prognostic flow, and an IMEX or Rosenbrock integrator),
`step_vertical_scalar_transport!` rewinds ``\rho`` and hands the resolved mass
flux ``\tilde{F}`` and pre-transport state (including prognostic `ρtke` and
non-draft tracers) to `step_column_physics!`, where the two-stream EDMF solver
advances the draft scalars, grid-mean scalars, and non-draft tracers together
on each substep at consistent density.

**Post-ARK column physics** (`post_ark_step!`):

  - vertical advection of the draft mass, velocity, and mass-flux-consistent
    draft scalars together with the grid-mean two-stream transport
    ``F^1 \hat{\chi}^1 + (\tilde{F} - F^1) \hat{\chi}^0`` (with environment
    FCT), buoyancy, entrainment/detrainment, surface mass-source relaxation,
    vertical diffusion, and prognostic TKE, subcycled at
    ``\Delta t_{\mathrm{sub}} \le`` `dt_physics_substep`
    (`step_edmf_and_env_turbulence!` and `step_prognostic_tke!` inside
    `step_column_physics!`);
  - microphysics and grid-mean and draft sedimentation
    (`step_coupled_microphysics_sedimentation!`).

**Explicit ARK stage** (`remaining_tendency!`):

  - horizontal advection of all draft variables
    (`horizontal_dynamics_tendency!` for ``\hat{\rho}^j`` and ``h_s^j``,
    `horizontal_tracer_advection_tendency!` for ``q_t^j`` and the draft
    tracers);
  - the explicit part of the draft vertical momentum equation (vorticity terms
    and the horizontal/cross kinetic-energy gradient), in
    `explicit_vertical_advection_tendency!`;
  - hyperdiffusion, the Rayleigh sponge relaxation of the draft scalars toward
    the grid mean, and the optional horizontal diffusive fluxes.

## Split column integration

Under `PrognosticEDMFX`, `step_column_physics!` (`column_physics_step.jl`)
subcycles in
``n_{\mathrm{sub}} = \max(1, \lceil \Delta t / \Delta t_{\max} \rceil)`` equal
substeps ``\Delta t_{\mathrm{sub}} = \Delta t / n_{\mathrm{sub}}``, with
``\Delta t_{\max}`` set by `dt_physics_substep` (`90secs` by default). Each
substep advances the PROPHET column state before the shared post-ARK steps:

 1. `step_edmf_and_env_turbulence!`: solves draft vertical velocity, advances
    ``\hat{\rho}^j`` with entrainment, detrainment, and the surface area source
    (bounded to ``[0, \min(a_{\max}\rho^j, \min(a_{\max}, 1 - 10^{-4})\rho_{\mathrm{adv}})]``
    with a conditional diagonal-cap pass so implied detrainment stays
    non-negative), solves the two-stream scalar system as successive tridiagonal
    solves (mass-flux draft scalars first, then conservative grid-mean transport
    and diffusion in ``\chi^0``, plus the environment correction of
    `grid_mean_upwinding`), and under unified transport also advances prognostic
    `ρtke` and non-draft tracers at the substep density.
 2. `step_prognostic_tke!`: when `use_prognostic_tke` is `true`, updates
    ``\rho e_{\mathrm{tke}}`` with vertical diffusion, shear and buoyancy
    production, and dissipation using implicit
    ``l_{\mathrm{mix}}(e_{\mathrm{tke}}^{n+1})`` via a Patankar initial guess,
    a two-sided pointwise pre-bracket (with diagonal diffusion on the LHS), and
    up to 6 damped Newton iterations with up to 8 step halvings on the
    flux-form tridiagonal residual L2 norm (exiting early below relative
    residual ``100\,\mathrm{eps}`` and keeping the monotone residual-decreasing
    iterate if the iteration cap is reached). When `prognostic_tke: false`,
    `Y.c.ρtke` is left unchanged.
 3. Post-turbulence updates: `_step_slab_ocean_turbulent!`,
    `repair_column_water_conservatively!`, `enforce_edmf_updraft_constraints!`
    (with `edmfx_filter: true`), and—every `microphysics_substep_stride`
    substeps (and on the last substep) for moist models, controlled by
    `dt_microphysics_substep` (`180secs` by default; `null` runs on every
    substep)—
    `refresh_pre_microphysics_thermo!`,
    `step_coupled_microphysics_sedimentation!`, `_step_slab_ocean_precipitation!`, and
    a second `repair_column_water_conservatively!`. With
    `column_physics_splitting: "strang"` (the default), the
    microphysics-sedimentation calls are split symmetrically around the
    turbulence–convection substeps: for microphysics intervals of durations
    ``h_1, \dots, h_K``, a call over ``h_1 / 2`` precedes substep 1, a call over
    ``(h_j + h_{j+1}) / 2`` follows interval ``j < K``, and a call over
    ``h_K / 2`` follows substep ``n_{\mathrm{sub}}``. With
    `column_physics_splitting: "lie"`, a call over ``h_j`` follows interval
    ``j``. With first-order updraft transport and 1-moment microphysics, the
    implicit updraft solve includes cloud formation, autoconversion, liquid–rain
    and ice–snow accretion, cloud liquid freezing, snow deposition and
    sublimation, and rain evaporation. The sweep retains ice melting and
    liquid–snow and ice–rain collisions to enforce a common melt-energy bound.
    For `Kessler1M` and `NoSupersaturation`, autoconversion acts above a hard
    threshold `q_threshold` in place of the logistic onset. The solve starts
    with every candidate active and removes cells below threshold until the
    active set stabilizes. Other options linearize the rate in the donor
    (`q_threshold = 0`). The sweep skips the coupled processes in the updraft.
    Their increments appear in the `:turb` tendency diagnostics. With centered
    transport or a finite latent-heating cap, the solve includes cloud
    formation only, and the sweep handles the other sources. Both
    `refresh_pre_microphysics_thermo!` and `refresh_closures_between_substeps!`
    reuse the start-of-step DSSed horizontal-gradient invariants stored by
    `set_precomputed_quantities!` in `step_post_ark_physics!`.

See [Implicit Solver](implicit_solver.md#Post-ARK-Lie-split-column-physics) for
the full post-ARK step sequence and inter-substep refreshes.

## Jacobian

Both [wave-core solvers](implicit_solver.md#Jacobian-algorithms) assign `-I`
diagonal blocks to `sgsʲs` and `ρtke` because `implicit_tendency!` leaves
those tendencies zero. Only the resolved fields enter the coupled solve.

## Regularizations and state filters

Several devices keep the scheme well behaved at the edges of its validity. Each
introduces a small inconsistency so that the scheme does not break down there,
and each shows up in the code and in the diagnostics, so it helps to know which
is which.

### Environment reconstruction

Recovering a specific environment scalar from the residual requires dividing by
``\hat{\rho}^0``, which vanishes as the drafts fill the cell. `specific` blends
the residual quotient with the grid-mean quotient,

```math
\psi^0 = \mathcal{W} \, \frac{\rho \psi
    - \sum_{j} \hat{\rho}^j \psi^j}{\hat{\rho}^0}
  + (1 - \mathcal{W}) \, \psi ,
```

and returns the grid-mean value outright when ``\hat{\rho}^0`` falls below
machine epsilon, where even a zero weight would leave a ``0/0`` that automatic
differentiation turns into `NaN`s. The weight ``\mathcal{W}`` is a sigmoid in
the environment area fraction ``\hat{\rho}^0/\rho`` that is zero at zero area,
one half at ``a_{1/2}``, one above ``42 a_{1/2}``, and continuously
differentiable with vanishing endpoint derivatives, so the blend introduces no
kinks. Where the area fraction is small, the subdomains then sum to the grid
mean only approximately. ``a_{1/2}`` is the `a_half` field of
[`PrognosticEDMFX`](@ref ClimaAtmos.PrognosticEDMFX), which `get_turbconv_model`
sets to the minimum draft area `EDMF_min_area`.

### State filters

With `edmfx_filter: true`, `enforce_edmf_updraft_constraints!` runs after every
timestepper stage and at the end of the step (from `constrain_state!`) and in
every column-physics substep, and, for each draft:

  - clips ``\hat{\rho}^j`` to ``[0, \rho^j a_{\max}]`` and ``u_3^j`` to
    non-negative values, and zeroes ``u_3^j`` where the face-interpolated
    ``\hat{\rho}^j`` is negligible;
  - sets ``h_s^j``, ``q_t^j``, and every draft tracer to the grid-mean value
    where ``\hat{\rho}^j`` is negligible, and otherwise bounds ``q_t^j`` and
    each draft tracer so
    that ``\hat{\rho}^j \chi^j \le \rho \chi``. A draft is negligible where
    ``\hat{\rho}^j`` is below `negligible_updraft_ρa`, about
    ``2.3 \times 10^{-13}\,\mathrm{kg\,m^{-3}}`` in every float type, so that
    single- and double-precision runs reset the same cells;
  - rescales the draft condensate species so that their sum does not exceed
    ``q_t^j``, mirroring the grid-mean constraint.

These are *filters*, not conservative corrections; the clipping of
``\hat{\rho}^j`` from above and the scalar bounds are mass-conserving in the
sense that the environment absorbs the difference, but the reset to the
grid mean is not. `edmfx_filter` is enabled in all PROPHET configurations in
`config/model_configs/` except the advection test.

### Other limiters

  - The entrainment and detrainment area limiters, described in
    [Closures](prophet_closures.md#Entrainment-and-detrainment).
  - The implicit upward `u₃¹` quadratic scan (`_updraft_u3_quadratic_step`) caps physical
    updraft vertical speed at ``50\ \mathrm{m\,s^{-1}}`` before advancing
    vertical kinetic energy ``\kappa_v^1``.
  - The Picard thermodynamic predictor (`_EDMFUpdraftThermoOp`, inactive when
    `edmfx_updraft_picard_rounds == 0`) clamps the predicted draft density
    ``\rho^1`` to ``[\max(\mathrm{eps}, 0.5\rho), 2\rho]`` so transient
    predictor outliers cannot generate unbounded buoyancy spikes;
    `draft_thermo_state` and the cached `ᶜρʲs` / `ᶜρ_diffʲs` hold the unclamped
    thermodynamic state.
  - The ``\hat{\rho}^1`` continuity solve floors its diagonal at
    ``0.1 / \Delta t`` (limiting net-entrainment growth to a factor of 10 per
    substep) and bounds ``\hat{\rho}^1 \le \min(a_{\max}\rho^1, \min(a_{\max}, 1 - 10^{-4})\rho_{\mathrm{adv}})``
    so the residual environment mass fraction stays at least ``10^{-4}``.
  - A non-conservative crash guard (`_density_floor_fraction = 1e-3`) floors the
    rewound density ``\rho^0`` (`vertical_transport_step.jl`) and substep
    advected density ``\rho_{\mathrm{adv}}`` (`edmf_updraft_sweep.jl`) at
    ``10^{-3}\rho``; it binds only if vertical divergence would remove more
    than 99.9% of a cell's mass in one (sub)step, injecting unrecorded mass and
    geopotential energy ``\delta\rho\,\Phi`` rather than dividing by zero.
  - A floor of 1 m on the mixing length, which prevents division by zero in the
    TKE dissipation.
  - The implicit TKE solve clips its solution at zero, in
    `step_prognostic_tke!` (`column_physics/tke.jl`).
  - The subgrid standard deviation of cloud water is bounded by
    ``\sigma_q \le r_{\max} \bar q`` (`sgs_variance_max_rel_std`, default 0.5),
    with ``\bar q`` the mean cloud water of the subdomain on which the
    quadrature is centred, before the quadrature, in `set_covariance_cache!`; see
    [Closures](prophet_closures.md#Variances-and-cloud-fraction).
  - Draft entrainment prefactors return zero at or below the surface, where
    ``1/(z - z_s)`` is singular.

## Update order within a timestep

The precomputed quantities the tendencies and the column physics read are set
in two passes, and the order matters because the closures depend on each other:

 1. `set_implicit_precomputed_quantities_core!`: grid-mean velocities,
    thermodynamics and pressure, then the draft temperatures and densities
    (`set_prognostic_edmf_precomputed_quantities_draft!`) and the environment
    residuals (`..._environment!`); with non-equilibrium 1M/2M microphysics, all
    of these are evaluated in one column loop
    (`set_prognostic_edmf_nonequilibrium_quantities!`). The draft velocities and
    humidities are not stored: their readers evaluate them from the state
    (`ᶜdraft_velocities`, `ᶜdraft_thermo_tuples`). The wave-core Newton solve
    refreshes only the grid-mean part (`set_implicit_precomputed_quantities!`),
    since the implicit tendency reads no draft quantity.
 2. `set_explicit_precomputed_quantities!`: surface conditions, then the
    PROPHET explicit closures (the strain-rate norm, the surface TKE flux, and
    the surface mass-source terms), then the coupled covariance/cloud-fraction
    Picard iteration, then the draft closures
    (`set_prognostic_edmf_draft_closures!`: the entrainment rates and the draft
    density excess, whose buoyancy reference reads the environment cloud
    fraction; detrainment itself is assembled at each call site), then the face
    diffusivities (which need the final cloud fraction), then the center mixing
    length.

Both passes run in full before the column physics and at the end of the step
(`finish_post_ark_step!`); the end-of-step pass keeps the surface fluxes that the
column physics realized. On the intermediate ARK stages, the second pass
updates only the horizontal diffusivities that `remaining_tendency!` reads.
Within the column physics, the passes are repeated between substeps, except
for the surface conditions, which keep their start-of-step values. The
terminal velocities are set by the coupled microphysics sweep and by
`set_precipitation_velocities!` when `set_precomputed_quantities!` runs with
its default `update_precip_velocities` (at initialization and in callbacks);
the refreshes before the column physics and at the end of the step keep the
velocities of the sweep.

The face diffusivities are computed *after* the cloud fraction because the
buoyancy gradient that enters ``N_e^2`` depends on it; the
mixing length is materialized inside the Picard iteration when the configuration
uses covariances, and separately otherwise, with `uses_covariances` as the
shared predicate that keeps the two paths from disagreeing.

## Where this is implemented

| Component                                         | Source                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
|:------------------------------------------------- |:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ARK stages and post-ARK sequence                  | [remaining_tendency.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/remaining_tendency.jl), [post_step_physics.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/post_step_physics.jl)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Column sweeps for the drafts, SGS fluxes, and TKE | [column_physics_step.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/column_physics_step.jl), [column_physics/edmf_step.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/column_physics/edmf_step.jl), [column_physics/edmf_updraft_dynamics.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/column_physics/edmf_updraft_dynamics.jl), [column_physics/edmf_updraft_sweep.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/column_physics/edmf_updraft_sweep.jl), [column_physics/edmf_scalar_solves.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/column_physics/edmf_scalar_solves.jl), [column_physics/edmf_species_picard.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/column_physics/edmf_species_picard.jl), [column_physics/tke.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/column_physics/tke.jl) |
| Horizontal advection of draft variables           | [advection.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/advection.jl)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Draft microphysics and sedimentation              | [coupled_microphysics_sweep.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/parameterized_tendencies/microphysics/coupled_microphysics_sweep.jl)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Horizontal subgrid-scale fluxes                   | [edmfx_sgs_flux.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/edmfx_sgs_flux.jl)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Draft hyperdiffusion                              | [hyperdiffusion.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/hyperdiffusion.jl)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| Jacobian blocks                                   | [implicit/manual_sparse_jacobian.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/implicit/manual_sparse_jacobian.jl)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| State filters                                     | [mass_flux_closures.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/mass_flux_closures.jl), [constrain_state.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/prognostic_equations/constrain_state.jl)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| Environment reconstruction and the blend weight   | [utils/variable_manipulations.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/utils/variable_manipulations.jl)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| Precomputed-quantity ordering                     | [cache/precomputed_quantities.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/cache/precomputed_quantities.jl), [cache/prognostic_edmf_precomputed_quantities.jl](https://github.com/CliMA/ClimaAtmos.jl/blob/main/src/cache/prognostic_edmf_precomputed_quantities.jl)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
